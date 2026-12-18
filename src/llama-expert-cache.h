#pragma once

// Expert cache (docs/DECISIONS.md 72): the expert weights of the MoE layers stay in host memory (repacked for the CPU, and
// in the original format for the device), and a device cache keeps the most used experts of each layer. In generation a
// MoE layer runs its cached experts on the device and the others on the CPU at the same time, the two sums are added at
// the end of the layer. The cache content follows decaying usage counters, updated every window of generated tokens.

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

struct llama_model;

// settings (environment, read once per cache)
struct llama_expert_cache_params {
    uint32_t    window    = 32;    // LLAMA_EXPERT_CACHE_WINDOW: generated tokens per window
    float       decay     = 0.5f;  // LLAMA_EXPERT_CACHE_DECAY: counter factor per window (0..1, 1 = no forgetting)
    uint32_t    max_swaps = 2;     // LLAMA_EXPERT_CACHE_SWAPS: experts replaced per layer and window
    bool        adapt     = true;  // LLAMA_EXPERT_CACHE_ADAPT: 0 = a fixed set (the saved profile)
    std::string dir;               // LLAMA_EXPERT_CACHE_DIR: where the usage statistics are saved ("" = not saved)
    int         save_s    = 300;   // LLAMA_EXPERT_CACHE_SAVE_S: save at most this often while generating (0 = only park/exit)
    uint32_t    timing    = 8;     // LLAMA_EXPERT_CACHE_TIMING: one token of every N windows timed per layer (0 = never)
    size_t      max_bytes = 0;     // LLAMA_EXPERT_CACHE_MAX_MIB: upper limit of the device cache (0 = none)
    size_t      step_bytes = (size_t) 256 << 20; // LLAMA_EXPERT_CACHE_STEP_MIB: a resize grows only by this much or more, a shrink frees at least this much
    int         log_every = 1;     // LLAMA_EXPERT_CACHE_LOG: a window line every N windows (0 = none)
    bool        overlap   = true;  // LLAMA_EXPERT_CACHE_OVERLAP: the device side in a split of its own, queued before the CPU side
    bool        prefill   = true;  // LLAMA_EXPERT_CACHE_PREFILL: large batches take the mixed path too ...
    float       prefill_min_hit = 0.8f; // LLAMA_EXPERT_CACHE_PREFILL_MIN_HIT: ... when the counters' expected hit share is this or more

    static llama_expert_cache_params from_env();
    // LLAMA_EXPERT_CACHE: on unless "0" (the old whole-layer placement)
    static bool enabled();
};

// what the graph of a MoE layer uses on the mixed path
struct llama_expert_cache_layer {
    int il = -1;
    int k  = 0; // cached experts (slots)

    // device: the slot of each expert (0 for the uncached ones, their result is masked), 1/0 per expert, and the expert
    // id for the CPU side (-1 for the cached ones: skipped there)
    ggml_tensor * slot_of = nullptr; // I32 [1, n_expert]
    ggml_tensor * mask    = nullptr; // F32 [1, n_expert]
    ggml_tensor * cpu_id  = nullptr; // I32 [1, n_expert]

    // device banks of the cached experts, by model tensor (gate, up, down, gate_up), [ne0, ne1, k]
    std::map<const ggml_tensor *, ggml_tensor *> bank;
    // per-expert tensors (biases) on each side: the device and the host instance of a model tensor
    std::map<const ggml_tensor *, ggml_tensor *> dev;
    std::map<const ggml_tensor *, ggml_tensor *> host;

    // the counts of the selections (generation), on the device: cnt += the column sums of onehot[ids]
    ggml_tensor * cnt    = nullptr; // F32 [1, n_expert]
    ggml_tensor * onehot = nullptr; // F32 [n_expert, n_expert], the identity

    int n_expert = 0;
    ggml_backend_t backend = nullptr; // the device side
};

class llama_expert_cache {
public:
    // dev_backend: the device backend the non-expert part runs on; model_id: the trace model id (statistics file name)
    llama_expert_cache(const llama_model & model, ggml_backend_t dev_backend, const std::string & model_id,
            const llama_expert_cache_params & params);
    ~llama_expert_cache();

    // false if no layer can be cached (the reason is logged)
    bool usable() const;

    // the layer's mixed-path data for an ubatch of n_tokens, nullptr if the layer runs the old way
    const llama_expert_cache_layer * graph_layer(int il, int64_t n_tokens) const;

    // a layer the graph runs the old way although it is cached: the reason, once per layer
    void warn_once(int il, const char * why) const;

    // ubatches of up to this many tokens take the mixed path (op offload starts above it)
    static int64_t max_batch();

    // the mixed path overlaps the two sides (LLAMA_EXPERT_CACHE_OVERLAP, on): the device side in a split of its own
    bool overlap() const;
    // a cached layer with some of its experts on the device and some not (a layer with a CPU and a device side)
    bool has_mixed() const;

    // the CPU side of a layer's ubatch, from the skip callback: its selections and those not cached (0: skipped)
    void note_cpu_side(int il, bool generation, int64_t n_sel, int64_t n_cpu);

    // the time of a timed token: the splits outside the pairs, its whole time; and the time of an overlapped token
    void set_breakdown(const ggml_backend_sched_breakdown & bd, int64_t wall_us);
    void set_token_wall(int64_t wall_us);
    void timed_begin(); // a timed token starts: its pair times from zero

    // the graph changes when the banks were reallocated
    uint64_t generation() const;

    // device memory: now, with every expert of every cached layer, per expert step
    size_t bytes() const;
    size_t max_bytes() const;
    size_t table_bytes() const;
    size_t min_step() const;
    size_t step() const; // the hysteresis of the resizes (LLAMA_EXPERT_CACHE_STEP_MIB)
    ggml_backend_dev_t device() const;

    // resize to at most `target` bytes of banks (the best experts by the counters); the caller synchronized the device;
    // returns the bytes now
    size_t resize(size_t target, const char * why);

    // park / move: free every device allocation (banks, tables, device biases, the copy backend); restore on a backend
    // (the same device, or the new one after a move), empty banks: the zones grow them again
    void release();
    bool restore(ggml_backend_t dev_backend);
    bool released() const;

    // after the compute of an ubatch: generated tokens count toward the window; at its end the counters decay, the swaps
    // are queued, the window is logged; returns true if the cache content changed (placement line of the trace)
    bool after_ubatch(int64_t n_tokens, bool generation);

    // the scheduler's timing request for the next graph (one token per timed window), and the times it measured
    bool want_timing() const;
    void add_timing(int il, int64_t cpu_us, int64_t gpu_us, int64_t copy_us, bool skipped);
    void set_graph_info(int n_splits, int n_pairs);

    // the experts of a host weight (or of its host copy) that are in the cache, from expert e up to last, copied to dst
    // on the device (the op offload of a prompt); returns the number copied from e on, 0 if e is not cached
    int64_t copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last);

    // the cached experts of a layer (trace placement lines), empty if none
    std::vector<int> cached(int il) const;

    // the end of a request: per-layer lines (hit share, swaps, CPU and device time) since the last report
    void report(int slot, int task);

    // save the statistics now (park, exit)
    void save(const char * why);

    // one line for zones_state
    std::string state() const;

private:
    struct impl;
    std::unique_ptr<impl> pimpl;
};

using llama_expert_cache_ptr = std::unique_ptr<llama_expert_cache>;
