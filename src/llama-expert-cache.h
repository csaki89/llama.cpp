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
    bool        prefill   = false; // LLAMA_EXPERT_CACHE_PREFILL: large batches take the mixed path too ...
    float       prefill_min_hit = 0.8f; // LLAMA_EXPERT_CACHE_PREFILL_MIN_HIT: ... when the counters' expected hit share is this or more
    bool        stream    = false; // LLAMA_EXPERT_CACHE_EXEC: split (the scheduler's splits, the default) or stream (the device
                                   // runs the token in its queue, a host thread computes the CPU side, the device waits in memory)
    bool        prompt_banks = true; // LLAMA_EXPERT_CACHE_PROMPT_BANKS: the old path of the prompt reads the cached experts from
                                     // the banks and uploads the others only (0: copies the cached ones into the upload)
    bool        prompt_stage = true; // LLAMA_EXPERT_CACHE_PROMPT_STAGE: a large prompt batch reads the uncached experts from a
                                     // device staging area the copy stream fills one layer ahead (0: the op offload)
    float       stage_cover  = 4.0f; // LLAMA_EXPERT_CACHE_STAGE_COVER: ... when tokens x used experts >= this x the experts
    int         stage_slots  = 2;  // LLAMA_EXPERT_CACHE_STAGE_SLOTS: layers the staging area holds (2..4)
    int         cpu_threads = 0;   // LLAMA_EXPERT_CACHE_CPU_THREADS: the threads of the CPU side in generation (0: the context's)
    size_t      reserve_bytes = 0; // LLAMA_EXPERT_CACHE_RESERVE_MIB: device memory the cache leaves free for other users of the
                                   // device, on top of the zones' margin

    static llama_expert_cache_params from_env();
    // LLAMA_EXPERT_CACHE: on unless "0" (the old whole-layer placement)
    static bool enabled();
};

// what the graph of a MoE layer uses on the mixed path
struct llama_expert_cache_layer {
    int il = -1;
    int k  = 0; // cached experts (slots)
    bool full = false; // every expert of the layer cached (the graph reads the banks only); not while its slots fill in the background

    // device: the slot of each expert (0 for the uncached ones, their result is masked), 1/0 per expert, and the expert
    // id for the CPU side (-1 for the cached ones: skipped there)
    ggml_tensor * slot_of = nullptr; // I32 [1, n_expert]
    ggml_tensor * mask    = nullptr; // F32 [1, n_expert]
    ggml_tensor * cpu_id  = nullptr; // I32 [1, n_expert]
    // the prompt's old path: the slot of a cached expert, -1 for the others; the expert id of a cached expert, -1 for the
    // others (its biases)
    ggml_tensor * slot_neg  = nullptr; // I32 [1, n_expert]
    ggml_tensor * id_cached = nullptr; // I32 [1, n_expert]

    // the stream path (generation): the layer's exchange with the cache's helper thread (send, receive)
    ggml_host_xchg xsend = {};
    ggml_host_xchg xrecv = {};
    int64_t x_embd = 0, x_used = 0; // what an exchange area holds per token (0: no exchange)

    // device banks of the cached experts, by model tensor (gate, up, down, gate_up), [ne0, ne1, k]
    std::map<const ggml_tensor *, ggml_tensor *> bank;
    // per-expert tensors (biases) on each side: the device and the host instance of a model tensor
    std::map<const ggml_tensor *, ggml_tensor *> dev;
    std::map<const ggml_tensor *, ggml_tensor *> host;

    // the prompt's staging (a large batch, docs/DECISIONS.md 77): the model tensor -> its view in the layer's staging slot
    // (every expert of the layer in the original layout; only the uncached ones are uploaded there)
    std::map<const ggml_tensor *, ggml_tensor *> stage;

    // the counts of the selections (generation), on the device: cnt += the column sums of onehot[ids]
    ggml_tensor * cnt    = nullptr; // F32 [1, n_expert]
    ggml_tensor * onehot = nullptr; // F32 [n_expert, n_expert], the identity

    int n_expert = 0;
    ggml_backend_t backend = nullptr; // the device side
};

struct llama_ec_stream_graph;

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

    // the layer's banks for the prompt's old path (a large batch: the cached experts read from the banks, the others uploaded),
    // nullptr if none (no cached expert, LLAMA_EXPERT_CACHE_PROMPT_BANKS=0, or the mixed path takes the batch)
    const llama_expert_cache_layer * prompt_layer(int il, int64_t n_tokens) const;

    // the prompt's staging (docs/DECISIONS.md 77): a batch of n_tokens reads the layer's uncached experts from the staging
    // area (they are uploaded once per ubatch, one layer ahead on the copy stream, no id readback); nullptr: the op offload
    const llama_expert_cache_layer * stage_layer(int il, int64_t n_tokens) const;
    // a batch of n_tokens would use the staging (its size covers the experts), whether it is allocated or not
    bool stage_wanted(int64_t n_tokens) const;
    // the device memory the staging area needs, and what it holds now
    size_t stage_need() const;
    size_t stage_bytes() const;
    // allocate / free the staging area (the caller made room for it in the budget); false: no memory, the op offload stays
    bool stage_alloc();
    void stage_free();
    // before the compute of a graph: its staged layers in order (the uploads of the first ones start now)
    void stage_begin(const std::vector<int> & order);
    // the scheduler's split callback: the split's staged layers wait for their uploads, the next ones are queued
    void stage_split(ggml_backend_t backend, ggml_cgraph * graph);

    // the stream path takes an ubatch of n_tokens (generation): the device runs the CPU side's exchange
    bool stream(int64_t n_tokens) const;
    // why the stream path is off ("" when on)
    const char * stream_off() const;
    // before the compute of a graph with stream layers: the helper's previous token done, the CPU graph allocated, the next
    // number, the helper started; n_threads: the context's threads
    void stream_begin(llama_ec_stream_graph & sg, int n_threads);
    // wait until the helper is idle (before a graph is rebuilt, a sync)
    void stream_wait();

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
    size_t all_bytes() const; // every expert of every cached layer, without the limit (what a prompt's ubatch uploads, less the cache)
    size_t table_bytes() const;
    size_t min_step() const;
    size_t step() const; // the hysteresis of the resizes (LLAMA_EXPERT_CACHE_STEP_MIB)
    size_t reserve() const; // the device memory left free for other users (LLAMA_EXPERT_CACHE_RESERVE_MIB)
    ggml_backend_dev_t device() const;

    // resize to at most `target` bytes of banks (the best experts by the counters); the caller synchronized the device;
    // returns the bytes now. whole: a shrink drops whole layers (the least used per byte), so nothing is uploaded again
    // (a prompt: its batches upload the experts anyway, only the cache's bytes count there)
    size_t resize(size_t target, const char * why, bool whole = false);

    // the background upload of a growth (docs/DECISIONS.md 83): the layers whose uploads are done become cached (their tables
    // written before the next graph); true once, when the last one is done (the caller may grow the cache again)
    bool bg_step();
    bool bg_active() const;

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

// the stream path (docs/DECISIONS.md 75): the CPU side of the mixed layers, built with the graph into a graph of its own (in
// the graph's context); the cache's helper thread computes a layer's nodes when the device has written its inputs
#define LLAMA_EC_STREAM_NODES 256 // the nodes of a layer's CPU side at most
struct llama_ec_stream_layer {
    int il = -1;
    ggml_cgraph * gf = nullptr; // its CPU nodes
    ggml_tensor * x = nullptr, * ids = nullptr, * w = nullptr, * out = nullptr;
};

struct llama_ec_stream_graph {
    ggml_cgraph * gf = nullptr; // the CPU nodes of every stream layer (their allocation)
    std::vector<llama_ec_stream_layer> layers;
    std::shared_ptr<void> alloc; // the CPU allocation of its nodes (made by the cache before the first compute)

    void clear() {
        gf = nullptr;
        layers.clear();
        alloc.reset();
    }
};
