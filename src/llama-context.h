#pragma once

#include "llama.h"
#include "llama-ext.h"
#include "llama-cparams.h"
#include "llama-graph.h"
#include "llama-adapter.h"
#include "llama-impl.h"
#include "llama-memory.h"
#include "llama-moe-cache.h"
#include "llama-moe-stats.h"
#include "llama-moe-trace.h"
#include "llama-expert-cache.h"

#include "ggml-cpp.h"
#include "ggml-opt.h"

#include <array>
#include <map>
#include <vector>

struct llama_model;
class llama_batch_allocr;
class llama_moe_cache;
class llama_kv_cache;

class llama_io_read_i;
class llama_io_write_i;

// "memory" as in abstract memory for the context
struct llama_memory_i;
struct llama_memory_context_i;

// stores copy of the memory in device buffer. used for fast state save/load
struct llama_memory_buffer {
    int n_tensors = 0;
    size_t total_size = 0;

    ggml_backend_buffer_ptr buf;

    ggml_context_ptr ctx;

    std::vector<ggml_tensor *> org;
    std::vector<ggml_tensor *> cpy;
};

using llama_memory_buffers = std::map<ggml_backend_buffer_type_t, llama_memory_buffer>;

struct llama_context {
    // init scheduler and compute buffers, reserve worst-case graphs
    llama_context(
            const llama_model & model,
                  llama_context_params params);

    ~llama_context();

    // reserve a new backend scheduler (if needed)
    // for example, when:
    //   - changing loras
    //   - changing samplers
    //   - changing attention type
    //   - etc.
    void sched_reserve();

    void synchronize();

    const llama_model   & get_model()   const;
    const llama_cparams & get_cparams() const;

    ggml_backend_sched_t get_sched() const;

    uint32_t n_ctx()     const;
    uint32_t n_ctx_seq() const;
    uint32_t n_batch()   const;
    uint32_t n_ubatch()  const;
    uint32_t n_seq_max() const;

    uint32_t n_threads()       const;
    uint32_t n_threads_batch() const;

    llama_memory_t get_memory() const;

    // return true if the memory was updated
    bool memory_update(bool optimize);

    enum llama_pooling_type pooling_type() const;

    float * get_logits();
    float * get_logits_ith(int32_t i);

    float * get_embeddings();
    float * get_embeddings_ith(int32_t i);
    float * get_embeddings_seq(llama_seq_id seq_id);

    float * get_embeddings_nextn();
    float * get_embeddings_nextn_ith(int32_t i);

    float * get_embeddings_layer_inp(uint32_t lid);

    ggml_tensor * get_layer_inp_dev() const { return layer_inp_dev; }

    llama_token * get_sampled_tokens() const;
    llama_token   get_sampled_token_ith(int32_t idx);

    float * get_sampled_logits_ith(int32_t idx);
    size_t  get_sampled_logits_count(int32_t idx);

    float * get_sampled_probs_ith(int32_t idx);
    size_t  get_sampled_probs_count(int32_t idx);

    const llama_token * get_sampled_candidates_ith(int32_t idx);
    size_t get_sampled_candidates_count(int32_t idx);

    bool get_causal_attn() const;

    void attach_threadpool(
            ggml_threadpool_t threadpool,
            ggml_threadpool_t threadpool_batch);

    void detach_threadpool();

    void set_n_threads(int32_t n_threads, int32_t n_threads_batch);

    void set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data);

    void set_embeddings (bool value);
    void set_embeddings_nextn(bool value, bool masked);
    void set_embeddings_layer_inp(uint32_t lid, bool enable);
    void set_embeddings_layer_inp_dev(bool value);

    // whether decode accepts entries whose embd is a row of ctx_other's layer input device buffer
    bool supports_embd_row() const;
    void set_nextn_layer_offset(int32_t offset);
    void set_causal_attn(bool value);
    void set_warmup(bool value);

    void set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales);

    bool set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end);

    // process a single ubatch with a specific graph type
    // if memory_context is provided, it will be applied first to the context's memory
    // ret contains the status of the graph computation
    // returns nullptr only if ret != GGML_STATUS_SUCCESS
    llm_graph_result * process_ubatch(
                const llama_ubatch & ubatch,
                    llm_graph_type   gtype,
            llama_memory_context_i * mctx,
                       ggml_status & ret);

    int encode(const llama_batch_ext & batch_inp);
    int decode(const llama_batch_ext & batch_inp);

    // compat version
    int encode(const llama_batch & batch_inp);
    int decode(const llama_batch & batch_inp);

    //
    // state save/load
    //

    size_t state_get_size();
    size_t state_get_data(      uint8_t * dst, size_t size);
    size_t state_set_data(const uint8_t * src, size_t size);

    size_t state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags);

    size_t state_seq_get_data(llama_seq_id seq_id,       uint8_t * dst, size_t size, llama_state_seq_flags flags);
    size_t state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags);

    bool state_load_file(
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    bool state_save_file(
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    size_t state_seq_load_file(
          llama_seq_id   seq_id,
            const char * filepath,
           llama_token * tokens_out,
                size_t   n_token_capacity,
                size_t * n_token_count_out);

    size_t state_seq_save_file(
          llama_seq_id   seq_id,
            const char * filepath,
     const llama_token * tokens,
                size_t   n_token_count);

    //
    // perf
    //

    llama_perf_context_data perf_get_data() const;
    void perf_reset();

    llama_memory_breakdown memory_breakdown() const;

    //
    // training
    //

    void opt_init(struct llama_model * model, struct llama_opt_params lopt_params);

    // TODO: more flexible combinations of logical/physical batch size and context size
    void opt_epoch(
            ggml_opt_dataset_t      dataset,
            ggml_opt_result_t       result_train,
            ggml_opt_result_t       result_eval,
            int64_t                 idata_split,
            ggml_opt_epoch_callback callback_train,
            ggml_opt_epoch_callback callback_eval);

    void opt_epoch_iter(
            ggml_opt_dataset_t               dataset,
            ggml_opt_result_t                result,
            const std::vector<llama_token> & tokens,
            const std::vector<llama_token> & labels_sparse,
            llama_batch                    & batch,
            ggml_opt_epoch_callback          callback,
            bool                             train,
            int64_t                          idata_in_loop,
            int64_t                          ndata_in_loop,
            int64_t                          t_loop_start);

private:
    //
    // output
    //

    // Make sure enough space is available for outputs.
    // Returns max number of outputs for which space was reserved.
    uint32_t output_reserve(int32_t n_outputs);

    void output_reorder();

    // map the output row index `i` to batch index
    int64_t output_resolve_row(int32_t i) const;

    // async-copy enabled layer-input tensors (per cparams.output_layer_inp)
    // from backend into host-side embd_layer_inp buffers
    bool extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens);

    // (re)allocate the device buffer for cparams.embeddings_layer_inp_dev
    void layer_inp_dev_alloc();

    ggml_backend_t backend_from_dev(ggml_backend_dev_t dev) const;

    //
    // graph
    //

public:
    uint32_t graph_max_nodes(uint32_t n_tokens) const;

    // can reuse the llm_graph_result instance of the context (for example to update a memory module)
    llm_graph_result * get_gf_res_reserve() const;

    // returns the result of ggml_backend_sched_graph_compute_async execution
    ggml_status graph_compute(ggml_cgraph * gf, bool batched);

    // reserve a graph with a dummy ubatch of the specified size
    ggml_cgraph * graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only = false, size_t * sizes = nullptr);

    bool set_sampler(llama_seq_id seq_id, llama_sampler * sampler);

private:
    llm_graph_result * get_gf_res_prev();

    llm_graph_params graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const;

    llm_graph_cb graph_get_cb() const;

    // create a new backend scheduler for a graph of the specified size and register the callbacks below
    void sched_new(size_t max_nodes, bool parallel);

    // ggml_backend_sched copy callback, copies only the experts used by MUL_MAT_ID and updates the MoE cache
    static bool sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data);
    // the expert cache: a CPU side with no selection to compute is skipped (docs/DECISIONS.md 74)
    static bool sched_skip_cpu(ggml_cgraph * graph, void * user_data);
    // the expert cache's prompt staging: a split's staged layers wait for their uploads, the next ones are queued (77)
    static void sched_split_stage(ggml_backend_t backend, ggml_cgraph * graph, int split_id, void * user_data);

    // ggml_backend_sched realloc callback, counts and traces the graph reallocations of this context
    static void sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data);

    // disable auto fused ops (Flash Attention, Gated Delta Net) whose op lands on a device
    // that differs from the layer it belongs to (usually due to missing backend support)
    void resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs);

    // TODO: read/write lora adapters and cvec
    size_t state_write_data(llama_io_write_i & io);
    size_t state_read_data (llama_io_read_i  & io);

    size_t state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags);
    size_t state_seq_read_data (llama_io_read_i  & io, llama_seq_id seq_id, llama_state_seq_flags flags);

    //
    // members
    //

    const llama_model & model;

    llama_cparams cparams;

    llama_adapter_cvec_ptr  cvec;
    llama_adapter_loras_ptr loras;

    llama_cross cross; // TODO: tmp for handling cross-attention - need something better probably

    llama_memory_ptr memory;
    llama_moe_cache_ptr moe_cache;

    // expert cache (docs/DECISIONS.md 72): the experts in host memory, the most used ones cached on the device
    llama_expert_cache_ptr ecache;
    ggml_backend_t ecache_backend() const;  // the device backend of the cache (the first GPU)
    void   ecache_init();
    void   ecache_restore();                 // after an unpark (or a move): tables and copy stream again, empty banks
    size_t ecache_fit(int64_t room, const char * why, bool exact = false); // grow by up to room bytes (the budget), or shrink by -room
    bool   ecache_below_max() const;         // the cache could take more device memory
    void   ecache_static_step();             // without the zones' budget: the cache follows the free device memory
    bool   ecache_static_done = false;
    int64_t zones_ecache_keep = 0;           // the K/V growth of the batch about to run, kept from the cache's growth
    bool   ecache_ubatch_gen  = false;       // the ubatch computed now is generation (the skip callback's statistics)
    bool   ecache_wall_next   = false;       // the next generated token is timed as a whole (overlapped)
    int    ecache_overlap_warned = 0;

    // the time of a generated token (also without the expert cache, docs/DECISIONS.md 75): the first of a request split by
    // split (timed), the next as a whole with its op counts; reported at the end of the request
    bool    tok_timing_next = true;
    bool    tok_wall_next   = false;
    bool    tok_have_bd     = false;
    ggml_backend_sched_breakdown tok_bd = {};
    int64_t tok_bd_wall_us = 0, tok_wall_us = 0;
    int     tok_splits = 0, tok_dev_ops = 0, tok_cpu_ops = 0;
    int64_t tok_ops[3] = { -1, 0, 0 };   // the device's ops, host launches, graph launches in the last wall token (-1: none)
    void  (*tok_op_counts_fn)(ggml_backend_t, int64_t *) = nullptr;
    ggml_backend_t tok_op_backend = nullptr;
    bool    tok_op_checked = false;
    bool    tok_op_counts(int64_t * out);

    // the prompt's op offload since the last report: bytes uploaded, copied on the device, the readbacks of the ids
    uint64_t pp_up_bytes = 0, pp_d2d_bytes = 0, pp_readbacks = 0;
    int64_t  pp_readback_us = 0;

    // decode output (2-dimensional array: [n_outputs][n_vocab])
    buffer_view<float> logits = {nullptr, 0};

    // embeddings output (2-dimensional array: [n_outputs][n_embd])
    // populated only when pooling_type == LLAMA_POOLING_TYPE_NONE
    buffer_view<float> embd = {nullptr, 0};

    // hidden state required by the nextn layers (2-dimensional array: [n_outputs][n_embd])
    // populated only when cparams.embeddings_nextn is enabled and the model graph
    // sets llm_graph_result::t_h_nextn
    buffer_view<float> embd_nextn = {nullptr, 0};

    // host buffers for output layer input embeddings, per layer
    // populated when cparams.output_layer_inp[il] is true
    std::vector<buffer_view<float>> embd_layer_inp;
    std::vector<int32_t> embd_batch_idxs; // extracted index -> original batch index

    struct sampling_info {
        // !samplers.empty() to check if any samplers are active
        std::map<llama_seq_id, llama_sampler *> samplers;

        buffer_view<float>       logits     = {nullptr, 0};
        buffer_view<llama_token> sampled    = {nullptr, 0};
        buffer_view<float>       probs      = {nullptr, 0};
        buffer_view<llama_token> candidates = {nullptr, 0};

        std::vector<uint32_t> logits_count;
        std::vector<uint32_t> probs_count;
        std::vector<uint32_t> candidates_count;

        // optimization
        std::vector<llama_token> token_ids_full_vocab;
    };

    sampling_info sampling;

    // sequence embeddings output (map of [n_embd] vectors)
    // populated only when pooling_type != LLAMA_POOLING_TYPE_NONE
    std::map<llama_seq_id, std::vector<float>> embd_seq;

    // reuse the batch_allocr to avoid unnecessary memory allocations
    std::unique_ptr<llama_batch_allocr> balloc;

    uint32_t n_input_tensors = 0; // number of tensors marked as input during the last graph reserve
    uint32_t n_outputs = 0; // number of actually-used outputs in the current ubatch or last logical batch

    std::vector<int32_t> output_ids; // map batch token positions to ids of the logits and embd buffers

    struct swap_info {
        uint32_t i0;
        uint32_t i1;
    };

    std::vector<swap_info> output_swaps;

    ggml_backend_sched_ptr sched;

    bool sched_need_reserve = true;

    // debug: LLAMA_FLEX_TEST="<tokens>:<take|put>:<layer>,..." moves a flex layer once that many tokens were decoded
    struct flex_test_step {
        uint64_t at;
        bool     to_gpu;
        int      layer;
        bool     done;
    };
    std::vector<flex_test_step> flex_test;
    uint64_t flex_test_tokens  = 0;
    bool     flex_test_reserve = false; // LLAMA_FLEX_TEST_RESERVE=1: also re-reserve the scheduler after a move
    bool     flex_test_kv      = true;  // LLAMA_FLEX_TEST_KV=0: keep the K/V in place when a layer moves
    bool     flex_use_host     = true;  // LLAMA_FLEX_TEST_HOST=0: no op offload from the host copies of the layers that are off
    bool     flex_test_file    = false; // LLAMA_FLEX_TEST_FILE=1: put back from the model file instead of the host copy
    bool     flex_test_copy_legacy = false; // LLAMA_FLEX_TEST_COPY_LEGACY=1: synchronous copies, K/V in the CPU buffer, all cells (first implementation)

    // register (layer off) or remove (layer on the GPU) the host copies of a flex layer with the scheduler
    void flex_set_alts(int il);

    // move a flex layer (weights, host copies in the scheduler, K/V) at a batch boundary
    // part: LLAMA_FLEX_ALL (0, the whole layer), LLAMA_FLEX_EXPS (its experts), LLAMA_FLEX_REST (the rest, with the K/V)
    bool flex_move_layer(int il, bool to_gpu, int part = 0);

public:
    // llama_park: free every device allocation (weights to their pinned copies, K/V to the host, compute buffers), or load it back
    bool park(bool to_park);
    bool is_parked() const { return parked; }
    // logs the MoE expert usage since the last report and starts again (LLAMA_MOE_STATS, docs/DECISIONS.md 68)
    void moe_stats_report(const char * label);
    // the MoE expert trace (LLAMA_MOE_TRACE=<file>, docs/DECISIONS.md 70): the counts of the request (one line per phase) and
    // starts again; the placement line, written if it changed since the last one
    void moe_trace_report(int slot, int task);
    void ecache_report(int slot, int task);
    bool ecache_active() const;
    size_t ecache_resize(size_t bytes);
    void moe_trace_placement(const char * reason);
    size_t park_drop_demoted();
    // llama_move_device: the model's GPU part to another GPU device of the process (parked first, back unparked there)
    bool move_device(ggml_backend_dev_t to);
    ggml_backend_dev_t active_device() const; // the model's GPU (parked from it while parked), NULL = none
    // why the last move (or unpark) failed, "" after a success (docs/DECISIONS.md 57)
    const std::string & last_move_error() const { return move_error.empty() ? park_error : move_error; }
    void move_refused(const std::string & why) { move_error = why; park_error.clear(); } // a move refused before it started

private:
    // the backends of a move: the new device's backend takes the old one's place (the old one is handed back, not freed), the
    // buffer types, the output buffer and the scheduler follow
    ggml_backend_t move_backends(ggml_backend_dev_t from, ggml_backend_dev_t to, ggml_backend_t backend_to);
    // the device bytes the model needs on a device right after an unpark there: the weights put back at once, the K/V of the
    // layers on the device, the compute buffers (as reserved now) and the zones margin
    size_t move_need() const;
    // test aid: LLAMA_PARK_TEST_FAIL=weights|kv|reserve makes that step of every unpark fail, move-weights|move-kv|move-reserve
    // only of the unpark of a move on its new device, room the room check of a move (the rollback paths)
    bool park_test_fail(const char * step) const;

    size_t park_compute = 0; // the device compute buffers before the park
    std::string park_error; // why the last unpark failed
    std::string move_error; // why the last move failed
    bool park_from_file  = false; // the unpark of a move reads the GPU weights from the model file
    bool parked          = false;
    bool park_op_offload = true; // cparams.op_offload before the park
    bool park_demote_tried = false; // the demote of this park was tried (once, at the first decode while parked)

    // the placement check after an unpark (docs/DECISIONS.md 54): every weight of a group on the device in a device buffer of
    // its buffer type, its data inside that buffer and (CUDA/HIP) in device memory per the runtime, no host offload source
    // left for it in the scheduler, the K/V on the device in device memory; logs one line, a WARN with the first problem
    void placement_check(const char * when);
    // a placement change (flex move, park, unpark, move) counts here; the graph records the count it was built at, a reused
    // graph from before a change is built again
    uint64_t placement_gen       = 1;
    uint64_t graph_placement_gen = 0;
    bool     placement_checked   = false; // the check before the first park (at the first single-token decode) was done
    // the synchronous split profile of the next single-token graphs (LLAMA_PARK_PROFILE, default 3: the warmup or the first one is not typical): after the load (the
    // reference) and after each unpark
    int         park_profile_n    = 3;
    int         park_profile_left = 0;
    const char * park_profile_tag = "";

    // the MoE expert usage counters (LLAMA_MOE_STATS=1, logging only, docs/DECISIONS.md 68): the eval callback reads the
    // router's choice (ffn_moe_topk-<il>) of every layer; moe_stats_report logs them and starts again (the server: at the end
    // of a request); off, nothing changes (no callback)
    static bool moe_stats_cb(struct ggml_tensor * t, bool ask, void * user_data);
    bool        moe_stats_on  = false;
    bool        moe_stats_gen = false; // the ubatch being computed is generation (one token per sequence; a speculative
                                       // check of several draft tokens counts as prompt processing)
    llama_moe_counts moe_stats_cur[2]; // [0] prompt processing, [1] generation; since the last report
    llama_moe_counts moe_stats_run[2]; // the reports before
    ggml_backend_sched_eval_callback moe_stats_user_cb = nullptr;
    void *                           moe_stats_user_ud = nullptr;
    std::vector<int32_t>             moe_stats_buf;

    // the MoE expert trace (LLAMA_MOE_TRACE=<file>, measuring only, docs/DECISIONS.md 70): its own counters (the same callback),
    // the file (-1: off; off, nothing changes), the placement written last and the placements each phase ran under
    void moe_trace_open(const char * path);
    void moe_trace_close();
    void moe_trace_write(const std::string & line);
    int                         moe_trace_fd = -1;
    llama_moe_counts            moe_trace_cur[2];
    std::set<uint64_t>          moe_trace_pl[2];
    std::vector<uint32_t>       moe_trace_k; // the experts per token of each layer, as the router's top-k had it
    std::vector<int>            moe_trace_layers; // the layers with expert tensors
    llama_moe_trace_model       moe_trace_model;
    llama_moe_trace_ids         moe_trace_ids;
    std::string                 moe_trace_last;
    uint64_t                    moe_trace_seq   = 0;
    uint64_t                    moe_trace_epoch = 0;
    // the generation in windows of moe_trace_win_size tokens (LLAMA_MOE_TRACE_WINDOW, default 32, 0: none): the counters of the
    // open window, and the closed ones of the request, written with the phase lines at the report
    struct moe_trace_window {
        int64_t t0_ms = 0, t1_ms = 0;
        std::set<uint64_t> pl;
        std::vector<uint64_t> tok;
        std::vector<std::vector<uint64_t>> sel;
    };
    void moe_trace_window_close();
    int                           moe_trace_win_size = 32;
    llama_moe_counts              moe_trace_win;
    moe_trace_window              moe_trace_win_cur;
    std::vector<moe_trace_window> moe_trace_wins;

    // the runtime state against the fresh load (docs/DECISIONS.md 55): the context, the backends (streams, pool, CUDA graphs),
    // the GPU (amdgpu power profile and clocks, KFD queues and evictions) and the CPU, as key/value pairs. An idle snapshot
    // with the placement check, and a generation window of park_watch_n single-token graphs after the profile (time per
    // graph, the backend and CPU activity per graph); the ones after the load are the reference, after an unpark the
    // differences are logged
    using state_kv = std::vector<std::pair<std::string, std::string>>;
    state_kv state_snapshot(int n_graphs);
    void     state_check(const char * when, bool gen, bool ref, int n_graphs = 0, double ms_per_graph = 0.0);
    void     park_watch_step(uint32_t n_tokens);
    state_kv state_ref_idle;
    state_kv state_ref_gen;
    int      park_watch_n      = 16;
    int      park_watch_phase  = 0; // 1: the profile runs, 2: the window counts graphs
    int      park_watch_count  = 0;
    int64_t  park_watch_t0     = 0;
    int64_t  park_watch_tlast  = 0;
    bool     park_watch_ref    = false; // this window is the reference (after the load)
    std::string park_watch_tag;
    int64_t  state_cpu_us      = 0; // the process CPU time, involuntary context switches, KFD eviction time at the last snapshot
    int64_t  state_nivcsw      = 0;
    int64_t  state_evicted_ms  = -1;
    std::string state_runlist_why; // the KFD runlist of the GPU is oversubscribed: the counts (empty: it fits, or unknown)

    // the GPU self-check (DECISIONS.md 56): work still queued on this process's streams, and an oversubscribed KFD runlist
    // (the queues of all processes on the GPU above its hardware queue slots), WARN with the cause; after the park also how
    // busy the GPU is while this process has nothing queued
    void gpu_check(const char * when, const state_kv & cur);
    void park_gpu_check();
    void gpu_hold_log(const char * when); // what this process holds on its GPU (docs/DECISIONS.md 61)
    // DECISIONS 63: at the park the runtime state of the GPU backends goes (graph instances, pools, BLAS handles); after the
    // unpark it comes back at its first use, and the log shows what that cost in the first graphs
    void park_release_runtime();
    void park_rebuild_log();
    static constexpr int park_rebuild_graphs = 4;
    int  park_rebuild_left = 0;
    std::map<std::string, double> park_rebuild_ref;

    // DECISIONS 64: the park handles every device buffer of the runner, whatever it is for
    struct park_mem_stats {
        size_t kv_bytes = 0;
        size_t rs_bytes = 0; // the recurrent state
        size_t other_bytes = 0; // other memory buffers (the general buffer park)
        double kv_ms = 0, rs_ms = 0, rs_host_ms = 0, rs_copy_ms = 0, other_ms = 0;
        bool   has_rs = false;
        std::string kernel; // the kernel's memory counters around the copies into host memory (park)
    };
    // this context's memory (every part: the K/V, the recurrent state, any other memory buffer) to the host or back; all or
    // nothing: false leaves it as it was (err: why)
    bool park_memory(bool to_park, const std::function<bool(uint32_t il)> & stay_host, park_mem_stats & st, std::string & err);
public:
    // the park of a context made on the same model as the one parked (an MTP draft context, ...): its own parts only (the
    // weights are the model's, the parked context moves them): memory, compute buffers, runtime state; all or nothing
    bool park_own(bool to_park, std::string & err);
    const char * owner_name() const; // the owner of this context's buffers in the list of what a park leaves ("context", "MTP context")
private:
    // after a park: every live buffer still on the device (not the runtime: streams, kernel code, scratch), a WARN each with its
    // owner, role and size; returns their count
    int  park_leftover_check(const char * when);
    uint64_t graph_model_epoch = 0; // the model's placement epoch the current graph was built at

public:
    // dynamic KV: room for n_tokens new tokens after the cells in use, in one step (llama_memory_reserve)
    bool     zones_reserve(uint32_t n_tokens);

private:
    // auto zones (DESIGN-3zone.md 6): dynamic KV and the zone switching rule, at a batch boundary before the next batch
    void     zones_step(uint32_t n_tokens);
    uint32_t zones_reserved      = 0; // cells reserved by zones_reserve (0 = none): the shrink does not go below them
    uint32_t zones_reserved_from = 0; // the cells in use then: fewer (cells removed) or reaching zones_reserved ends it
    uint32_t zones_kv_init     = 0; // initial (and minimum) KV cells, 0 = no dynamic KV
    uint64_t zones_kv_gen      = 0; // the KV generation the graph was built for
    size_t   zones_vram_margin = 0;
    int64_t  zones_headroom    = 0;     // device memory budget left, booked with the moves and resizes
    bool     zones_headroom_set = false;
    uint32_t zones_kv_size     = 0;     // the KV size booked in the budget
    bool     zones_fa_logged   = false;
    bool     zones_at_start    = false; // in zones_reserve (the start of a request): the flex steps that are off are tried again
    bool     zones_shrink      = true;  // LLAMA_ZONES_SHRINK=0: the KV never shrinks
    int64_t  zones_shrink_idle_us = 0;  // LLAMA_ZONES_SHRINK_IDLE=<s>: a shrink only after that long without a batch
    int64_t  zones_t_batch_us  = 0;     // the start of the last batch
    int64_t  zones_t_shrink_us = 0;     // the last check whether a shrink lets flex steps back
    size_t   zones_compute_bytes = 0;   // the compute buffer on the device, booked in the budget
    size_t   zones_internal_bytes = 0;  // the backend's own device buffers outside the ggml buffers, booked in the budget
    bool     zones_retry_put_back = false; // the compute buffer got smaller: try the flex steps that are off after the reservation

    // the expert cache in generation (docs/DECISIONS.md 75): the compute buffer reserved for small batches only, its room to
    // the cache; a large batch books and reserves the large one again (LLAMA_EXPERT_CACHE_GEN_BUFFER=0: always the large one)
    bool     gen_small        = false;
    int      gen_small_count  = 0;      // small batches in a row
    bool     ecache_prompt    = false;  // the batch about to run is large (a prompt): a cache shrink drops whole layers
    size_t   gen_big_bytes    = 0;      // the device compute buffer of the large reservation
    void     ecache_compute_mode(uint32_t n_tokens);
    size_t   zones_device_compute_bytes() const;

    // the prompt's staging area of the expert cache (docs/DECISIONS.md 77): allocated (its room taken from the cache) for a
    // large batch that covers the experts, freed at the second small batch in a row (its room back to the cache)
    int      stage_small_count = 0;
    bool     stage_warned      = false;
    void     ecache_stage_step(uint32_t n_tokens);

    // the device's runtime temporaries (docs/DECISIONS.md 78, 80): what the backend takes from its pool while a graph runs,
    // outside the compute buffer (the quantized activations of the matmuls, the BLAS conversions, the flash attention
    // partials). The backend bounds every node (ggml_backend_dev_op_pool_bytes); the largest node of the reserved graph is the
    // arena, reserved at that size before a batch (ggml_backend_pool_reserve), every pool allocation comes from it; with a fixed
    // part for the BLAS handles and the runtime (LLAMA_RT_RESERVE_MIB) that is the booking (a backend with pools: CUDA/HIP)
    size_t   rt_est      = 0;   // the booking: the arena and the fixed part
    size_t   rt_arena    = 0;   // the arena the booking wants (the largest node's bound, with the learned factor)
    size_t   rt_arena_now = 0;  // the arena reserved now
    std::string rt_op;          // the largest node (the log)
    double   rt_factor   = 1.0; // grows when an allocation needed more than its node's bound (ggml_backend_dev_pool_overflow)
    size_t   rt_bound    = 0;   // the largest node's bound of the reserved (or planned) graph
    size_t   gen_big_bound = 0; // the large reservation's (the prompt's) bound and op, booked again when a prompt comes
    std::string gen_big_op;
    size_t   rt_fixed() const;
    void     rt_set(size_t bound, const std::string & op); // a new booking (the plan of the next reservation), booked now
    size_t   rt_estimate(ggml_cgraph * gf, std::string * op = nullptr) const;
    size_t   rt_pool_now(ggml_backend_dev_t dev) const;      // what the pools hold now (0 without the query)
    bool     rt_has_pool(ggml_backend_dev_t dev) const;
    size_t   zones_internal_now(ggml_backend_dev_t dev) const; // the internal memory with the runtime temporaries
    int64_t  rt_pending() const;   // the booked temporaries the pools do not hold yet (the measured free memory still has them)
    bool     rt_reserve();         // the arena at the booking now (the device synchronized); false if the device refused it
    void     rt_overflow_check();  // an allocation beyond its bound since the last check: the factor grows
    void     rt_trim();            // the pools free their cached buffers (a safe point: the device synchronized), booked

    // the compute buffer planned for the next reservation (docs/DECISIONS.md 80): booked before it is allocated, so the admission
    // sees it; what of it is not allocated yet is not free in a measurement
    size_t   comp_plan = 0;
    size_t   comp_grow = 0;        // the growth of the planned buffer over the reserved one (the admission's line)
    int64_t  comp_pending() const;
    bool     ub_plan(uint32_t ub); // the ubatch's compute buffer and temporaries measured and booked (no allocation)

    // the admission of a batch (docs/DECISIONS.md 79, 80): before the compute buffer is reserved and the batch runs, every
    // device allocation of the batch is booked (the compute buffer of its ubatch, the temporaries' arena, the staging area); it
    // starts only with the budget at zero or above, measured; below zero the expert cache gives, then a smaller ubatch, then the
    // prompt's staging area, then the flex steps; with nothing left the batch is not run (decode returns 1). Then the compute
    // buffer is reserved and the arena made, both within the booking
    int      zones_admit_n = 0;
    bool     zones_admit(uint32_t n_tokens);
    std::string zones_admit_items(uint32_t n_tokens) const; // the booked items of the batch (the admission's line)

    // the prompt's ubatch with the expert cache (docs/DECISIONS.md 78): the whole prompt in one ubatch when its compute buffer
    // and temporaries fit with the cache shrunk for them (each uncached expert is then uploaded once per prompt), else the
    // largest that fits; up to the batch size (LLAMA_EXPERT_CACHE_PROMPT_UBATCH: a lower limit)
    uint32_t ub_cur = 0;      // the ubatch the compute buffer is reserved for (0: n_ubatch)
    uint32_t ub_last_logged = 0;
    uint32_t ub_split() const { return ub_cur > 0 ? ub_cur : cparams.n_ubatch; }
    bool     ub_measure(uint32_t n_tokens, size_t & comp, size_t & rt, std::string * op = nullptr);
    void     ecache_prompt_ubatch(uint32_t n_tokens);
    // every device allocation whose size follows the ubatch, under one rule (docs/DECISIONS.md 82): what an ubatch of n tokens
    // needs of each (the compute buffer and the temporaries measured, the memory's ubatch part, the staging area) and what
    // each holds now; the plan and the admission book them from the same budget
    struct ub_cost {
        size_t comp  = 0; // the compute buffer on the zones' device
        size_t rt    = 0; // the temporaries' bound (the largest op)
        size_t arena = 0; // the arena booked for that bound, with the fixed part (0: no device pool)
        size_t mem   = 0; // the memory's ubatch part: bytes to add
        size_t stage = 0; // the prompt's staging area: bytes to add
        size_t need() const { return comp + arena + mem + stage; }
    };
    bool     ub_cost_of(uint32_t n_tokens, ub_cost & c, std::string * op = nullptr);
    int64_t  ub_held() const;     // what they hold now (the compute buffer, the temporaries, the staging area)
    bool     ub_mem_grow(uint32_t n_tokens); // the memory's ubatch part grown for n_tokens, booked first (the room made)
    void     ub_mem_trim();       // back to n_ubatch when the generation runs, as far as the cells in use allow
    size_t   ub_mem_grown = 0;    // the memory's ubatch part grew since it was made

    // op timing (measuring mode, LLAMA_OP_PROFILE=gen,prompt; docs/DECISIONS.md 77): the next generated token and the next
    // large prompt batch of a request, each op timed on the device; logged per op type, name, split
    bool     op_prof_gen = false, op_prof_prompt = false; // what is profiled
    bool     op_prof_gen_next = false, op_prof_prompt_next = false;
    int      op_prof_skip = 0;  // LLAMA_OP_PROFILE_SKIP: qualifying ubatches left out first (a benchmark's warmup)
    void     op_profile_report(const char * what, uint32_t n_tokens, int64_t wall_us);

    // the budget never above the measured free device memory minus the margin (the compute pools and buffers, and memory the
    // runtime holds back, are not booked); up: also raised to it (after a shrink, when the memory is back); returns the measured free bytes
    // rest: the KV is empty at its initial size, the budget is measured again (no check against the booking)
    size_t   zones_clamp(bool up = false, bool rest = false);
    // whether the device's free memory is measured (else the booking: the device total minus what the model and context hold on it)
    bool     zones_mem_measured(ggml_backend_dev_t dev);
    size_t   zones_booked_free(ggml_backend_dev_t dev) const;
    static size_t zones_internal_query(ggml_backend_dev_t dev);
    void     zones_internal_booked();
    int      zones_measured = -1; // -1 = not asked yet
    // one summary line after a change of the zone state: weights on the GPU/CPU, flex layers, KV size, measured free memory
    void     zones_log_state(const char * what);
    ggml_backend_dev_t zones_dev() const; // the device the budget is for
    // the K/V the dynamic KV resizes: the cache itself, the non-SWA part of an iswa cache, the attention part of a hybrid memory
    llama_kv_cache * zones_kv() const;
    // the K/V bytes of a layer in every K/V part of the memory (the SWA part moves with the layer too; the recurrent state stays)
    size_t   zones_layer_kv_bytes(int il) const;
    // with no dynamic KV: the flex layers off for the device K/V above the initial size the zones were placed for
    void     zones_static(size_t extra);
    // a flex step (a layer, or the experts of a whole layer): its device bytes; take the next one off; put back while the budget allows
    int64_t  zones_step_cost(int il, bool exps) const;
    bool     zones_take(int64_t want = 0); // want: the bytes wanted (the expert cache shrinks by that much)
    int      zones_put_back();
    bool     zones_measure(int64_t & real); // the measured free device memory minus the margin (driver / sysfs, the lower)
    // the KV size to shrink to: the largest one, not below n_min, that lets the most flex steps that are off come back (the size: none)
    uint32_t zones_shrink_target(uint32_t n_min) const;
    // after a scheduler reservation: the change of the device compute buffer is booked
    void     zones_compute_booked();

    // whether the reserve graph has a logits tensor, set in sched_reserve()
    // true until then, because the first output_reserve() runs before any graph is reserved
    bool graph_has_logits = true;

    // state of sched_copy_experts, reset before each graph compute
    struct copy_experts_info {
        const ggml_tensor *  ids = nullptr;
        std::vector<int32_t> ids_data;
        std::vector<bool>    used;

        void reset() {
            ids = nullptr;
            ids_data.clear();
            used.clear();
        }
    };

    copy_experts_info copy_experts;

    // graph reallocations during inference where the backend assignments did not change, split by whether the
    // graph size is the same as the previously scheduled one (unexpected) or different
    int32_t n_reallocs_same = 0;
    int32_t n_reallocs_diff = 0;

    ggml_backend_t backend_cpu = nullptr;
    std::vector<ggml_backend_ptr> backends;

    // training
    ggml_opt_context_t opt_ctx = nullptr;

    ggml_threadpool_t threadpool       = nullptr;
    ggml_threadpool_t threadpool_batch = nullptr;

    ggml_abort_callback abort_callback      = nullptr;
    void *              abort_callback_data = nullptr;

    std::vector<std::pair<ggml_backend_t, ggml_backend_set_n_threads_t>> set_n_threads_fns;

    // pointers and buffer types used for the compute buffer of each backend
    std::vector<ggml_backend_t>             backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> backend_buft;
    std::vector<size_t>                     backend_buf_exp_size; // expected buffer sizes

    // Separate arenas give batches with and without outputs distinct CUDA graph cache keys.
    std::array<llm_graph_result_ptr, 2> gf_res_prev;
    llm_graph_result_ptr gf_res_reserve;

    llm_graph_result * gf_res_prev_active = nullptr;

    // host buffer for the model output (logits and embeddings)
    ggml_backend_buffer_ptr buf_output;

    // device buffer with enabled layer inputs, [n_layer_inp*n_embd, n_batch], row = batch index
    ggml_context_ptr        ctx_layer_inp_dev;
    ggml_backend_buffer_ptr buf_layer_inp_dev;
    ggml_tensor *           layer_inp_dev = nullptr;
    ggml_backend_dev_t      layer_inp_dev_dev = nullptr;
    ggml_backend_t          layer_inp_backend = nullptr;

    // ordering with the reader context (no host sync):
    //   written - recorded by this context after the batch, waited on by the reader
    //   read    - recorded by the reader after it consumed the rows, waited on by this context
    ggml_backend_event_ptr ev_layer_inp_written;
    ggml_backend_event_ptr ev_layer_inp_read;
    bool ev_layer_inp_read_recorded = false;

    // keep copies of the per-sequence memory on the device
    std::map<llama_seq_id, llama_memory_buffers> mem_storage;

    bool has_evaluated_once = false;

    // env: LLAMA_GRAPH_REUSE_DISABLE
    bool graph_reuse_disable = false;

    // true after the prism.hadamard coverage check passes on a reserved graph
    bool hadamard_verified = false;

    // perf
    mutable int64_t t_start_us  = 0;
    mutable int64_t t_load_us   = 0;
    mutable int64_t t_p_eval_us = 0;
    mutable int64_t t_eval_us   = 0;

    mutable int64_t t_compute_start_us = 0;
    mutable int64_t n_queued_tokens    = 0;

    mutable int32_t n_p_eval = 0; // number of tokens in eval calls for the prompt (with batch size > 1)
    mutable int32_t n_eval   = 0; // number of eval calls

    mutable int32_t n_reused = 0; // number of times the previous graph was reused
};
