#include "llama-expert-cache.h"
#include "llama-expert-policy.h"

#include "llama-impl.h"
#include "llama-model.h"

#include "ggml-alloc.h"
#include "ggml-cpp.h"

#include <algorithm>
#include <functional>
#include <atomic>
#include <thread>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <queue>
#include <thread>

#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#define EC_PAUSE() _mm_pause()
#else
#define EC_PAUSE() std::this_thread::yield()
#endif

// docs/DECISIONS.md 72

static const char * ec_env(const char * name) {
    const char * v = getenv(name);
    return v && *v ? v : nullptr;
}

llama_expert_cache_params llama_expert_cache_params::from_env() {
    llama_expert_cache_params p;
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_WINDOW")) { p.window    = (uint32_t) std::max(1, atoi(v)); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_DECAY"))  { p.decay     = std::min(1.0f, std::max(0.0f, (float) atof(v))); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_SWAPS"))  { p.max_swaps = (uint32_t) std::max(0, atoi(v)); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_ADAPT"))  { p.adapt     = strcmp(v, "0") != 0; }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_DIR"))    { p.dir       = v; }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_SAVE_S")) { p.save_s    = std::max(0, atoi(v)); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_TIMING")) { p.timing    = (uint32_t) std::max(0, atoi(v)); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_MAX_MIB")) { p.max_bytes = (size_t) std::max(0.0, atof(v)*1048576.0); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_LOG"))    { p.log_every = std::max(0, atoi(v)); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_STEP_MIB")) { p.step_bytes = (size_t) std::max(0.0, atof(v)*1048576.0); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_OVERLAP"))  { p.overlap  = strcmp(v, "0") != 0; }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_PREFILL"))  { p.prefill  = strcmp(v, "0") != 0; }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_PREFILL_MIN_HIT")) { p.prefill_min_hit = (float) atof(v); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_EXEC"))     { p.stream   = strcmp(v, "stream") == 0; }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_RESERVE_MIB")) { p.reserve_bytes = (size_t) std::max(0.0, atof(v)*1048576.0); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_PROMPT_BANKS")) { p.prompt_banks = strcmp(v, "0") != 0; }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_CPU_THREADS"))  { p.cpu_threads  = std::max(0, atoi(v)); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_PROMPT_STAGE")) { p.prompt_stage = strcmp(v, "0") != 0; }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_STAGE_COVER"))  { p.stage_cover  = std::max(0.0f, (float) atof(v)); }
    if (const char * v = ec_env("LLAMA_EXPERT_CACHE_STAGE_SLOTS"))  { p.stage_slots  = std::min(4, std::max(2, atoi(v))); }
    return p;
}

bool llama_expert_cache_params::enabled() {
    const char * v = getenv("LLAMA_EXPERT_CACHE");
    return !(v && strcmp(v, "0") == 0);
}

static int64_t ec_now_ms() {
    return (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
}

static constexpr size_t EC_PAD  = 512;             // read past the last expert (CUDA MMQ), zeroed
// the device allocation unit the budget books (2 MiB; LLAMA_EXPERT_CACHE_GRAN_KIB, a test aid for tiny models)
static size_t ec_gran() {
    static size_t g = 0;
    if (g == 0) {
        const char * v = getenv("LLAMA_EXPERT_CACHE_GRAN_KIB");
        g = v && atoi(v) > 0 ? (size_t) atoi(v) * 1024 : (size_t) 2 << 20;
    }
    return g;
}
static constexpr int    EC_MIN_DROP = 8;          // a layer that shrinks drops at most this many slots at a time

// n experts (slots) of a [ne0, ne1, n_expert] tensor from slot s on, as a tensor of its own layout (for the copies)
static ggml_tensor ec_slots_view(const ggml_tensor * t, int64_t s, int64_t n) {
    ggml_tensor v = *t;
    v.ne[2]    = n;
    v.ne[3]    = 1;
    v.nb[3]    = v.nb[2]*n;
    v.data     = (uint8_t *) t->data + s*t->nb[2];
    v.view_src = nullptr;
    v.view_offs = 0;
    return v;
}

// the expert weights of a layer in a fixed order, and its per-expert tensors (biases)
static std::vector<ggml_tensor *> ec_layer_weights(const llama_layer & l) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { l.ffn_gate_exps, l.ffn_up_exps, l.ffn_gate_up_exps, l.ffn_down_exps }) {
        if (t) {
            res.push_back(t);
        }
    }
    return res;
}

static std::vector<ggml_tensor *> ec_layer_per_expert(const llama_layer & l) {
    std::vector<ggml_tensor *> res;
    for (ggml_tensor * t : { l.ffn_gate_exps_b, l.ffn_up_exps_b, l.ffn_gate_up_exps_b, l.ffn_down_exps_b }) {
        if (t) {
            res.push_back(t);
        }
    }
    return res;
}

static bool ec_is_host(const ggml_tensor * t) {
    return t && t->buffer && ggml_backend_buffer_is_host(t->buffer);
}

// on the CPU side: a host buffer, or a CPU extra buffer (repacked)
static bool ec_on_cpu(const ggml_tensor * t) {
    if (!t || !t->buffer) {
        return false;
    }
    ggml_backend_dev_t d = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer));
    return ggml_backend_buffer_is_host(t->buffer) || (d && ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU);
}

static bool ec_on_dev(const ggml_tensor * t, ggml_backend_dev_t dev) {
    return t && t->buffer && !ggml_backend_buffer_is_host(t->buffer) &&
        ggml_backend_buft_get_device(ggml_backend_buffer_get_type(t->buffer)) == dev;
}

struct llama_expert_cache::impl {
    struct layer {
        int il = -1;
        bool ok = false;
        int n_expert = 0;
        std::vector<ggml_tensor *> w;          // model expert weights
        std::vector<const ggml_tensor *> src;  // their original-format host instance (the upload source)
        std::vector<ggml_tensor *> pe;         // per-expert tensors (biases)
        size_t expert_bytes = 0;

        // banks
        ggml_context_ptr bctx;
        ggml_backend_buffer_ptr bbuf;
        std::vector<ggml_tensor *> bank; // per w
        int k = 0;
        std::vector<int> slot_expert; // [k], -1 = free
        std::vector<int> expert_slot; // [n_expert], -1 = not cached (or uploading)
        std::vector<int> pending;     // [n_expert], the slot an expert is being uploaded to, -1 = none

        // tables: host mirrors of the device tensors
        std::vector<int32_t> h_slot, h_cpu, h_slot_neg, h_id_cached;
        std::vector<float>   h_mask;
        bool tables_dirty = true;

        // counters
        std::vector<double>   c;       // decaying
        std::vector<uint32_t> win_sel; // this window (the counting op)
        uint64_t win_total = 0, win_hit = 0;

        // since the last report
        uint64_t r_total = 0, r_hit = 0, r_swaps = 0, r_swap_bytes = 0, r_timed = 0;
        double   r_cpu_us = 0, r_gpu_us = 0, r_copy_us = 0;
        uint64_t r_cpu_runs = 0, r_cpu_skips = 0;       // generation: the CPU side computed / skipped (every selection cached)
        uint64_t r_pp_sel = 0, r_pp_cpu = 0;            // prompt (the mixed path): selections, those on the CPU
        uint64_t r_timed_skips = 0;
        double   r_helper_us = 0;                       // the stream path: the helper's CPU time
        uint64_t t_total = 0, t_hit = 0, t_swaps = 0; // since the start (exit line)

        llama_expert_cache_layer g;
    };

    const llama_model & model;
    llama_expert_cache_params params;
    std::string model_id;

    ggml_backend_t     dev_backend = nullptr;
    ggml_backend_dev_t dev         = nullptr;
    ggml_backend_buffer_type_t dev_buft = nullptr;

    ggml_backend_t       copy_backend = nullptr; // the uploads of the swaps, apart from the compute stream
    ggml_backend_event_t ev_compute   = nullptr;
    ggml_backend_event_t ev_copy      = nullptr;
    bool swaps_pending = false;

    std::vector<layer> layers;     // by il
    std::vector<int>   cached_il;  // the layers that can be cached
    int n_layers_moe = 0;

    // tables and the device copies of the per-expert tensors
    ggml_context_ptr tctx;
    ggml_backend_buffer_ptr tbuf;
    // host copies of the per-expert tensors that are on the device
    ggml_context_ptr hctx;
    ggml_backend_buffer_ptr hbuf;

    bool released = true;
    uint64_t gen = 1;

    // window
    uint64_t win_tokens = 0;
    uint64_t n_windows = 0;      // closed in this process
    uint64_t n_windows_loaded = 0;
    uint64_t r_tokens = 0, r_windows = 0;
    bool timing_next = true;   // the next generated ubatch is timed (the first of a request, then every few windows)
    bool prefill_on  = false;  // large batches on the mixed path now (the counters' expected hit share)
    double exp_hit   = 0.0;
    ggml_backend_sched_breakdown bd = {};
    int64_t bd_wall_us = 0, tok_wall_us = 0;
    int64_t pair_cpu_us = 0, pair_dev_us = 0, pair_copy_us = 0; // the pairs of the timed token, over the layers
    int  g_splits = 0, g_pairs = 0; // the last timed generation graph: its splits and its overlapped pairs
    int64_t t_last_save = 0;
    bool stats_loaded = false;
    std::string stats_path;
    size_t last_logged_bytes = 0;

    mutable std::vector<bool> warned;

    // the prompt's ubatches since the last report: tokens on the old path, on the mixed path
    uint64_t r_pp_old = 0, r_pp_mixed = 0;
    // the resizes since the last report: their count, time and uploads (a shrink of a layer uploads its kept experts)
    uint64_t r_resizes = 0;
    int64_t  r_resize_us = 0;
    size_t   r_resize_up = 0;

    // the stream path (docs/DECISIONS.md 75): one exchange area per cached layer in host memory the device addresses
    struct xarea {
        size_t hdr = 0, x = 0, ids = 0, w = 0, res = 0; // offsets: the flags (ready, done, err), then the data
    };
    std::vector<xarea> xa;          // by il
    uint8_t * xbase = nullptr;      // the exchange memory, its first word the epoch
    size_t    xsize = 0;
    int64_t   xtok  = 0;            // tokens an area holds
    void   (*xfree)(void *) = nullptr;
    std::vector<uint8_t> xown;      // the CPU as the device (test aid): our own memory
    ggml_backend_buffer_ptr xbuf;   // a CPU buffer over it: the CPU graph's inputs live there
    bool stream_ok = false;
    std::string stream_why;
    uint32_t epoch = 0;

    // the helper thread: computes the CPU side of the stream layers of the current token, layer by layer
    struct hlayer {
        int il;
        ggml_cgraph * gf;
        const ggml_tensor * out;
        size_t ready, done, res;
    };
    std::thread helper;
    std::mutex  hmu;
    std::condition_variable hcv;
    bool h_quit = false, h_busy = false, h_has_job = false;
    std::vector<hlayer> h_job;
    uint32_t h_epoch = 0;
    ggml_backend_t hcpu = nullptr;
    void (*hset_threads)(ggml_backend_t, int) = nullptr;
    int  h_threads = 0;
    // the helper's own thread pool, kept: without one the CPU backend starts and joins its threads at every graph (a layer)
    ggml_threadpool_t hpool = nullptr;
    void (*hpool_free)(ggml_threadpool_t) = nullptr;
    // the helper's counts since the last report (read with the helper idle)
    std::vector<uint64_t> h_runs, h_skips;
    std::vector<double>   h_us;
    uint64_t h_timeouts = 0;
    bool     h_failed   = false;

    // copy_experts lookups: the model tensor or its host instance -> (layer, index)
    std::map<const ggml_tensor *, std::pair<int, int>> by_tensor;

    // the prompt's staging (docs/DECISIONS.md 77): slots of a layer's experts in the original layout on the device; a large
    // prompt batch reads a layer's uncached experts from its slot, the copy stream fills the slots one layer ahead
    ggml_context_ptr        sctx;
    ggml_backend_buffer_ptr sbuf;
    int                     s_n = 0;                // slots
    size_t                  s_slot = 0;             // bytes of a slot
    std::vector<int>        s_slot_of;              // by il: the layer's slot
    std::map<const ggml_tensor *, int> s_view_il;   // a staging view -> its layer
    std::map<std::string, int> s_view_name;         // its name -> its layer (an input copy of it on another backend)
    std::vector<ggml_backend_event_t> s_ev_up, s_ev_free; // per slot: its upload done; its last reader done
    std::vector<int>        s_user;                 // per slot: the position that uses it now (-1: none in this graph)
    std::vector<bool>       s_freed;                // per slot: its free event recorded after its reader was queued
    std::vector<int>        s_order;                // the staged layers of the current graph, in order
    std::vector<int>        s_pos;                  // by il: its position in s_order, -1
    size_t                  s_next = 0;             // the next position to upload
    bool                    s_active = false;       // the current graph has staged layers
    // since the last report: staged ubatches, their tokens, layer uploads, bytes; the uncached bytes of the layers once
    uint64_t r_st_ubatches = 0, r_pp_staged = 0, r_st_layers = 0;
    size_t   r_st_bytes = 0, r_st_once = 0;

    impl(const llama_model & model, ggml_backend_t dev_backend, const std::string & model_id, const llama_expert_cache_params & params) :
            model(model), params(params), model_id(model_id) {
        const auto & hp = model.hparams;
        layers.resize(model.layers.size());

        std::map<const ggml_tensor *, const ggml_tensor *> host_of;
        for (const auto & [w, h] : model.dual_weights) {
            host_of[w] = h;
        }

        this->dev_backend = dev_backend;
        dev = ggml_backend_get_device(dev_backend);
        dev_buft = ggml_backend_dev_buffer_type(dev);
        // the test aid LLAMA_EXPERT_CACHE_TEST_DEVICE=cpu: the CPU backend plays the device (both sides on the CPU)
        const bool dev_is_cpu = ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU;

        std::vector<std::pair<int, std::string>> skipped;
        for (size_t il = 0; il < model.layers.size(); ++il) {
            layer & L = layers[il];
            L.il = (int) il;
            const llama_layer & ml = model.layers[il];
            L.w = ec_layer_weights(ml);
            if (L.w.empty() || hp.n_expert == 0) {
                continue;
            }
            n_layers_moe++;
            L.n_expert = (int) L.w[0]->ne[2];
            L.pe = ec_layer_per_expert(ml);

            std::string why;
            if (ml.ffn_up_exps_s || ml.ffn_gate_exps_s || ml.ffn_down_exps_s) {
                why = "per-expert scales";
            } else if (!ml.ffn_gate_inp || (!dev_is_cpu && !ec_on_dev(ml.ffn_gate_inp, dev))) {
                why = "its router is not on the device";
            }
            for (ggml_tensor * t : L.w) {
                if (!why.empty()) {
                    break;
                }
                if (t->ne[2] != L.n_expert) {
                    why = "expert tensors of different expert counts";
                } else if (!ec_on_cpu(t)) {
                    why = std::string(t->name) + " is not in host memory";
                } else {
                    // the upload source: the dual-buffer copy of a repacked weight, or the weight itself in a host buffer
                    auto it = host_of.find(t);
                    const ggml_tensor * s = it != host_of.end() ? it->second : (ec_is_host(t) ? t : nullptr);
                    if (!s || !s->data) {
                        why = std::string(t->name) + " has no original-format host copy (dual-buffer)";
                    } else if (s->type != t->type || s->ne[2] != t->ne[2] || !ggml_is_contiguous(s)) {
                        why = std::string(t->name) + ": its host copy has another layout";
                    } else {
                        L.src.push_back(s);
                        L.expert_bytes += s->nb[2];
                    }
                }
            }
            if (!why.empty()) {
                skipped.emplace_back((int) il, why);
                continue;
            }
            L.ok = true;
            cached_il.push_back((int) il);
            for (size_t i = 0; i < L.w.size(); ++i) {
                by_tensor[L.w[i]]   = { (int) il, (int) i };
                by_tensor[L.src[i]] = { (int) il, (int) i };
            }
            L.c.assign(L.n_expert, 0.0);
            L.win_sel.assign(L.n_expert, 0);
            L.expert_slot.assign(L.n_expert, -1);
            L.pending.assign(L.n_expert, -1);
            L.h_slot.assign(L.n_expert, 0);
            L.h_slot_neg.assign(L.n_expert, -1);
            L.h_id_cached.assign(L.n_expert, -1);
            L.h_cpu.resize(L.n_expert);
            L.h_mask.assign(L.n_expert, 0.0f);
            for (int e = 0; e < L.n_expert; ++e) {
                L.h_cpu[e] = e;
            }
        }
        // a model on the CPU (no router on the device): one line from the caller; else each layer left out is a WARN
        const bool cpu_model = cached_il.empty() && std::all_of(skipped.begin(), skipped.end(),
            [](const std::pair<int, std::string> & x) { return x.second == "its router is not on the device"; });
        for (const auto & [il, why] : skipped) {
            if (!cpu_model) {
                LLAMA_LOG_WARN("%s: expert cache: layer %d is not cached (%s): its experts run on the CPU only\n", __func__, il, why.c_str());
            }
        }
        if (cached_il.empty()) {
            return;
        }

        // the host copies of the per-expert tensors that are on the device (the CPU side reads them)
        {
            std::vector<ggml_tensor *> need;
            for (int il : cached_il) {
                for (ggml_tensor * t : layers[il].pe) {
                    if (!ec_is_host(t)) {
                        need.push_back(t);
                    }
                }
            }
            if (!need.empty()) {
                ggml_init_params ip = { need.size()*ggml_tensor_overhead(), nullptr, true };
                hctx.reset(ggml_init(ip));
                std::map<const ggml_tensor *, ggml_tensor *> made;
                for (ggml_tensor * t : need) {
                    ggml_tensor * h = ggml_dup_tensor(hctx.get(), t);
                    ggml_format_name(h, "%s.ecache_host", t->name);
                    made[t] = h;
                }
                hbuf.reset(ggml_backend_alloc_ctx_tensors_from_buft(hctx.get(), ggml_backend_cpu_buffer_type()));
                if (!hbuf) {
                    throw std::runtime_error("expert cache: failed to allocate the host copies of the expert biases");
                }
                ggml_backend_buffer_set_label(hbuf.get(), "expert cache host biases");
                for (const auto & [t, h] : made) {
                    ggml_backend_tensor_get(t, h->data, 0, ggml_nbytes(t));
                    layers[by_layer_of(t)].g.host[t] = h;
                }
            }
        }

        stats_load();

        if (!restore_tables()) {
            throw std::runtime_error("expert cache: failed to allocate its device tables");
        }

        size_t max_b = 0;
        for (int il : cached_il) {
            max_b += layers[il].expert_bytes*layers[il].n_expert;
        }
        LLAMA_LOG_INFO("%s: expert cache: %zu of %d MoE layers, %d experts each, %.2f MiB per expert, all experts %.0f MiB; window %u tokens, "
            "decay %.2f, %u swaps per layer and window, adapt %s, swaps %s; statistics %s\n", __func__,
            cached_il.size(), n_layers_moe, layers[cached_il[0]].n_expert, layers[cached_il[0]].expert_bytes / 1048576.0,
            max_b / 1048576.0, params.window, params.decay, params.max_swaps, params.adapt ? "on" : "off (a fixed set)",
            copy_backend ? "on a copy stream" : "on the compute stream",
            params.dir.empty() ? "not saved (LLAMA_EXPERT_CACHE_DIR unset)" :
                (stats_path + (stats_loaded ? " (loaded, " + std::to_string(n_windows_loaded) + " windows)" : " (none yet)")).c_str());
    }

    int by_layer_of(const ggml_tensor * t) const {
        for (int il : cached_il) {
            for (ggml_tensor * p : layers[il].pe) {
                if (p == t) {
                    return il;
                }
            }
        }
        GGML_ABORT("expert cache: unknown per-expert tensor");
    }

    ~impl() {
        stream_stop();
        if (!cached_il.empty()) {
            save("exit");
            uint64_t tot = 0, hit = 0, sw = 0;
            for (int il : cached_il) {
                tot += layers[il].t_total;
                hit += layers[il].t_hit;
                sw  += layers[il].t_swaps;
            }
            if (tot > 0) {
                LLAMA_LOG_INFO("%s: expert cache: %llu windows, hit %.1f%% of %llu selections, %llu swaps\n", __func__,
                    (unsigned long long) n_windows, 100.0*hit/tot, (unsigned long long) tot, (unsigned long long) sw);
            }
        }
        release_device();
        if (xfree && xbase) {
            xfree(xbase);
        }
        xbase = nullptr;
    }

    void release_device() {
        stream_wait();
        bg_finish();
        stage_free();
        if (copy_backend) {
            ggml_backend_synchronize(copy_backend);
        }
        for (layer & L : layers) {
            L.bank.clear();
            L.bbuf.reset();
            L.bctx.reset();
            L.k = 0;
            L.slot_expert.clear();
            std::fill(L.expert_slot.begin(), L.expert_slot.end(), -1);
            std::fill(L.pending.begin(), L.pending.end(), -1);
            L.g.bank.clear();
            L.g.dev.clear();
            L.g.slot_of = L.g.mask = L.g.cpu_id = L.g.cnt = L.g.onehot = L.g.slot_neg = L.g.id_cached = nullptr;
            L.g.k = 0;
        }
        swaps_pending = false;
        tbuf.reset();
        tctx.reset();
        if (ev_compute) { ggml_backend_event_free(ev_compute); ev_compute = nullptr; }
        if (ev_copy)    { ggml_backend_event_free(ev_copy);    ev_copy    = nullptr; }
        if (copy_backend) { ggml_backend_free(copy_backend); copy_backend = nullptr; }
        released = true;
        gen++;
    }

    // the tables and the device copies of the per-expert tensors that are in host memory, the copy stream
    bool restore_tables() {
        size_t n = 1;
        for (int il : cached_il) {
            n += 6 + layers[il].pe.size();
        }
        ggml_init_params ip = { n*ggml_tensor_overhead(), nullptr, true };
        tctx.reset(ggml_init(ip));
        for (int il : cached_il) {
            layer & L = layers[il];
            L.g.il = il;
            L.g.slot_of = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_I32, 1, L.n_expert);
            L.g.mask    = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_F32, 1, L.n_expert);
            L.g.cpu_id  = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_I32, 1, L.n_expert);
            ggml_format_name(L.g.slot_of, "ecache.slot_of-%d", il);
            ggml_format_name(L.g.mask,    "ecache.mask-%d", il);
            ggml_format_name(L.g.cpu_id,  "ecache.cpu_id-%d", il);
            L.g.slot_neg  = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_I32, 1, L.n_expert);
            L.g.id_cached = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_I32, 1, L.n_expert);
            ggml_format_name(L.g.slot_neg,  "ecache.slot_neg-%d", il);
            ggml_format_name(L.g.id_cached, "ecache.id_cached-%d", il);
            L.g.cnt = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_F32, 1, L.n_expert);
            ggml_format_name(L.g.cnt, "ecache.cnt-%d", il);
            L.g.n_expert = L.n_expert;
            L.g.dev.clear();
            for (ggml_tensor * t : L.pe) {
                if (ec_on_dev(t, dev)) {
                    continue; // the model's own device tensor
                }
                ggml_tensor * d = ggml_dup_tensor(tctx.get(), t);
                ggml_format_name(d, "%s.ecache_dev", t->name);
                L.g.dev[t] = d;
            }
            L.g.backend  = dev_backend;
        }
        const int ne = layers[cached_il[0]].n_expert;
        ggml_tensor * onehot = ggml_new_tensor_2d(tctx.get(), GGML_TYPE_F32, ne, ne);
        ggml_set_name(onehot, "ecache.onehot");
        tbuf.reset(ggml_backend_alloc_ctx_tensors_from_buft(tctx.get(), dev_buft));
        if (!tbuf) {
            tctx.reset();
            return false;
        }
        {
            std::vector<float> id((size_t) ne*ne, 0.0f);
            for (int e = 0; e < ne; ++e) {
                id[(size_t) e*ne + e] = 1.0f;
            }
            ggml_backend_tensor_set(onehot, id.data(), 0, ggml_nbytes(onehot));
        }
        ggml_backend_buffer_set_label(tbuf.get(), "expert cache tables");
        // as weights: the lookups run on the device
        ggml_backend_buffer_set_usage(tbuf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int il : cached_il) {
            layer & L = layers[il];
            for (const auto & [t, d] : L.g.dev) {
                const ggml_tensor * s = L.g.host.count(t) ? L.g.host.at(t) : t;
                ggml_backend_tensor_set(d, s->data, 0, ggml_nbytes(t));
            }
            L.g.onehot = L.n_expert == ne ? onehot : nullptr;
            std::vector<float> zero(L.n_expert, 0.0f);
            ggml_backend_tensor_set(L.g.cnt, zero.data(), 0, ggml_nbytes(L.g.cnt));
            L.tables_dirty = true;
            write_tables(L, false);
        }

        // the uploads of the swaps on their own stream, ordered with the compute by events
        const char * cs = getenv("LLAMA_EXPERT_CACHE_COPY_STREAM");
        if (!(cs && strcmp(cs, "0") == 0)) {
            copy_backend = ggml_backend_dev_init(dev, nullptr);
            ev_compute   = copy_backend ? ggml_backend_event_new(dev) : nullptr;
            ev_copy      = copy_backend ? ggml_backend_event_new(dev) : nullptr;
            if (!copy_backend || !ev_compute || !ev_copy) {
                LLAMA_LOG_WARN("%s: expert cache: no copy stream with events on %s, the swaps are uploaded on the compute stream\n",
                    __func__, ggml_backend_dev_name(dev));
                if (ev_compute) { ggml_backend_event_free(ev_compute); ev_compute = nullptr; }
                if (ev_copy)    { ggml_backend_event_free(ev_copy);    ev_copy    = nullptr; }
                if (copy_backend) { ggml_backend_free(copy_backend); copy_backend = nullptr; }
            }
        }
        released = false;
        gen++;
        stream_setup();
        return true;
    }

    // the host mirrors from the slot assignment, and the device tables (async on the compute stream unless sync)
    void write_tables(layer & L, bool async) {
        int n_cached = 0;
        for (int e = 0; e < L.n_expert; ++e) {
            const int s = L.expert_slot[e];
            L.h_slot[e] = s >= 0 ? s : 0;
            L.h_mask[e] = s >= 0 ? 1.0f : 0.0f;
            L.h_cpu[e]  = s >= 0 ? -1 : e;
            L.h_slot_neg[e]  = s >= 0 ? s : -1;
            L.h_id_cached[e] = s >= 0 ? e : -1;
            n_cached += s >= 0;
        }
        // every expert cached: the graph reads the banks only (a layer filling in the background is not, until its last upload)
        const bool full = L.n_expert > 0 && n_cached == L.n_expert;
        if (L.g.full != full) {
            L.g.full = full;
            gen++;
        }
        if (!L.g.slot_of) {
            return;
        }
        if (async) {
            ggml_backend_tensor_set_async(dev_backend, L.g.slot_of, L.h_slot.data(), 0, ggml_nbytes(L.g.slot_of));
            ggml_backend_tensor_set_async(dev_backend, L.g.mask,    L.h_mask.data(), 0, ggml_nbytes(L.g.mask));
            ggml_backend_tensor_set_async(dev_backend, L.g.cpu_id,  L.h_cpu.data(),  0, ggml_nbytes(L.g.cpu_id));
            ggml_backend_tensor_set_async(dev_backend, L.g.slot_neg,  L.h_slot_neg.data(),  0, ggml_nbytes(L.g.slot_neg));
            ggml_backend_tensor_set_async(dev_backend, L.g.id_cached, L.h_id_cached.data(), 0, ggml_nbytes(L.g.id_cached));
        } else {
            ggml_backend_tensor_set(L.g.slot_of, L.h_slot.data(), 0, ggml_nbytes(L.g.slot_of));
            ggml_backend_tensor_set(L.g.mask,    L.h_mask.data(), 0, ggml_nbytes(L.g.mask));
            ggml_backend_tensor_set(L.g.cpu_id,  L.h_cpu.data(),  0, ggml_nbytes(L.g.cpu_id));
            ggml_backend_tensor_set(L.g.slot_neg,  L.h_slot_neg.data(),  0, ggml_nbytes(L.g.slot_neg));
            ggml_backend_tensor_set(L.g.id_cached, L.h_id_cached.data(), 0, ggml_nbytes(L.g.id_cached));
        }
        L.tables_dirty = false;
    }

    // a layer's buffer: the banks one after the other, then one free slot of the largest expert tensor (CUDA MMQ reads past
    // the last expert of a bank: it reads the next bank or this slot, never unmapped memory), rounded to the driver's
    // allocation unit (2 MiB) so the budget books what the device gives
    size_t layer_bank_bytes(const layer & L, int k) const {
        if (k <= 0) {
            return 0;
        }
        const size_t align = ggml_backend_buft_get_alignment(dev_buft);
        size_t res = 0, tail = 0;
        for (const ggml_tensor * s : L.src) {
            res  += GGML_PAD(s->nb[2]*k, align);
            tail  = std::max(tail, (size_t) s->nb[2]);
        }
        return GGML_PAD(res + tail + EC_PAD, ec_gran());
    }

    size_t bytes() const {
        size_t res = 0;
        for (int il : cached_il) {
            if (layers[il].bbuf) {
                res += ggml_backend_buffer_get_size(layers[il].bbuf.get());
            }
        }
        return res;
    }

    size_t all_bytes() const {
        size_t res = 0;
        for (int il : cached_il) {
            res += layer_bank_bytes(layers[il], layers[il].n_expert);
        }
        return res;
    }

    // every expert of every cached layer, or the limit (LLAMA_EXPERT_CACHE_MAX_MIB) if lower
    size_t max_bytes() const {
        size_t res = 0;
        for (int il : cached_il) {
            res += layer_bank_bytes(layers[il], layers[il].n_expert);
        }
        return params.max_bytes > 0 ? std::min(res, params.max_bytes) : res;
    }

    std::vector<bool> cached_flags(const layer & L) const {
        std::vector<bool> res(L.n_expert);
        for (int e = 0; e < L.n_expert; ++e) {
            res[e] = L.expert_slot[e] >= 0;
        }
        return res;
    }

    // wait for the uploads in flight and make them part of the cache (resize, release)
    void finish_pending(bool sync) {
        if (!swaps_pending) {
            return;
        }
        if (ev_copy) {
            if (sync) {
                ggml_backend_event_synchronize(ev_copy);
            } else {
                ggml_backend_event_wait(dev_backend, ev_copy);
            }
        }
        for (int il : cached_il) {
            layer & L = layers[il];
            for (int e = 0; e < L.n_expert; ++e) {
                if (L.pending[e] >= 0) {
                    L.expert_slot[e] = L.pending[e];
                    L.slot_expert[L.pending[e]] = e;
                    L.pending[e] = -1;
                    L.tables_dirty = true;
                }
            }
        }
        swaps_pending = false;
    }

    // the layers a whole-layer shrink (a prompt's room) dropped, with their slot count (0: none): a growth gives them back first
    std::vector<int> dropped_k;

    // the background upload of a growth (docs/DECISIONS.md 83): a growth allocates the layers' new slots at once and queues the
    // uploads of the experts that were not cached on the copy stream, one event per layer; a waiter thread waits for the
    // events in order, the main thread makes each layer's experts cached once its event is done (bg_step, before a graph).
    // Until then they are not cached: the generation computes them on the CPU side as before the growth, nothing waits.
    // LLAMA_EXPERT_CACHE_BG_UPLOAD=0: the uploads wait in the resize (the A/B)
    struct bg_layer {
        int il = -1;
        std::vector<std::pair<int, int>> es; // (expert, slot)
        ggml_backend_event_t ev = nullptr;
        size_t bytes = 0;
    };
    std::vector<bg_layer> bg;
    size_t              bg_committed = 0;
    std::atomic<size_t> bg_done{0};
    std::thread         bg_thread;
    int64_t             bg_t0 = 0;
    size_t              bg_total = 0;
    uint64_t            bg_tokens = 0;
    bool                bg_finished = false;

    bool bg_allowed() const {
        const char * env = getenv("LLAMA_EXPERT_CACHE_BG_UPLOAD");
        const bool on = !(env && strcmp(env, "0") == 0);
        return on && copy_backend != nullptr && !released;
    }

    // the queued layers' uploads on the copy stream and the waiter; the new banks are fresh (nothing reads their slots)
    void bg_start(std::vector<bg_layer> && jobs) {
        for (auto & j : jobs) {
            layer & L = layers[j.il];
            for (const auto & [e, sl] : j.es) {
                for (size_t i = 0; i < L.src.size(); ++i) {
                    const size_t eb = L.src[i]->nb[2];
                    ggml_backend_tensor_set_async(copy_backend, L.bank[i], (const uint8_t *) L.src[i]->data + e*eb, sl*eb, eb);
                }
            }
            j.ev = ggml_backend_event_new(dev);
            if (j.ev) {
                ggml_backend_event_record(j.ev, copy_backend);
            }
        }
        bg = std::move(jobs);
        bg_committed = 0;
        bg_done.store(0);
        bg_t0 = ggml_time_us();
        bg_total = 0;
        for (const auto & j : bg) {
            bg_total += j.bytes;
        }
        bg_tokens = 0;
        bg_thread = std::thread([this]() {
            for (size_t i = 0; i < bg.size(); ++i) {
                if (bg[i].ev) {
                    ggml_backend_event_synchronize(bg[i].ev);
                } else {
                    ggml_backend_synchronize(copy_backend);
                }
                bg_done.store(i + 1);
            }
        });
    }

    // the layers done since the last call become cached; true when the last one is done
    bool bg_poll() {
        if (bg.empty()) {
            return false;
        }
        const size_t done = bg_done.load();
        for (; bg_committed < done; ++bg_committed) {
            bg_layer & j = bg[bg_committed];
            layer & L = layers[j.il];
            for (const auto & [e, sl] : j.es) {
                L.expert_slot[e]  = sl;
                L.slot_expert[sl] = e;
            }
            write_tables(L, true);
        }
        if (bg_committed < bg.size()) {
            return false;
        }
        if (bg_thread.joinable()) {
            bg_thread.join();
        }
        for (auto & j : bg) {
            if (j.ev) {
                ggml_backend_event_free(j.ev);
            }
        }
        LLAMA_LOG_INFO("%s: expert cache: the background upload done: %zu layers, %.0f MiB in %.1f ms, %llu tokens generated meanwhile\n",
            __func__, bg.size(), bg_total / 1048576.0, (ggml_time_us() - bg_t0) / 1000.0, (unsigned long long) bg_tokens);
        bg.clear();
        bg_committed = 0;
        return true;
    }

    // wait for the background upload and make it cached (a shrink, a park, the exit)
    void bg_finish() {
        if (bg.empty()) {
            return;
        }
        if (bg_thread.joinable()) {
            bg_thread.join();
        }
        bg_poll();
    }

    // the dropped layers back at their slot counts, the most used per byte first, within the target; false if there is none
    // to restore (the growth then adds slots by value)
    template <typename F>
    bool restore_dropped(F lbytes, const std::vector<int> & cur, size_t target, std::vector<int> & nk) {
        if (dropped_k.size() != layers.size()) {
            dropped_k.assign(layers.size(), 0);
        }
        std::vector<std::pair<double, int>> by_value;
        for (int il : cached_il) {
            if (dropped_k[il] > 0 && cur[il] == 0) {
                const layer & L = layers[il];
                std::vector<double> c(L.c.begin(), L.c.end());
                std::sort(c.begin(), c.end(), std::greater<double>());
                double v = 0;
                for (int i = 0; i < dropped_k[il] && i < (int) c.size(); ++i) {
                    v += c[i];
                }
                by_value.emplace_back(-v / (double) std::max<size_t>(1, lbytes(il, dropped_k[il])), il);
            } else {
                dropped_k[il] = 0; // it changed since (a growth or a shrink by value gave it slots)
            }
        }
        if (by_value.empty()) {
            return false;
        }
        std::sort(by_value.begin(), by_value.end());
        nk = cur;
        size_t now = bytes();
        bool any = false;
        for (const auto & [v, il] : by_value) {
            const size_t add = lbytes(il, dropped_k[il]);
            if (now + add > target) {
                continue;
            }
            now += add;
            nk[il] = dropped_k[il];
            dropped_k[il] = 0;
            any = true;
        }
        return any;
    }

    size_t resize(size_t target, const char * why, bool whole = false) {
        if (released || cached_il.empty()) {
            return 0;
        }
        if (params.max_bytes > 0) {
            target = std::min(target, params.max_bytes);
        }
        if (!bg.empty()) {
            // a growth waits for the background upload (bg_step tells the caller when it is done); a shrink needs the room now
            if (target >= bytes()) {
                return bytes();
            }
            bg_finish();
        }
        finish_pending(true);
        // the uploads that finished are cached now: the device tables of every layer say so before the next graph (a layer
        // that is not reallocated below too; stale tables sent cached experts to the prompt's upload, copied on the device)
        for (int il : cached_il) {
            if (layers[il].tables_dirty) {
                write_tables(layers[il], false);
            }
        }

        // the new slot counts from the current ones: a growth adds the best other experts, a shrink drops the worst cached
        // ones (at least EC_MIN_DROP from a layer that shrinks: fewer layers to reallocate); the content is the swaps' job
        std::vector<std::vector<int>> order(layers.size());
        std::vector<std::vector<double>> vals(layers.size());
        std::vector<size_t> eb(layers.size(), 0);
        std::vector<int> cur(layers.size(), 0);
        for (int il : cached_il) {
            const layer & L = layers[il];
            order[il] = llama_ec::keep_order(L.c, cached_flags(L));
            for (int e : order[il]) {
                vals[il].push_back(L.c[e]);
            }
            eb[il]  = L.expert_bytes;
            cur[il] = L.k;
        }
        auto lbytes = [&](int il, int k) { return layers[il].ok ? layer_bank_bytes(layers[il], k) : (size_t) 0; };
        const bool grow = target >= bytes();
        if (dropped_k.size() != layers.size()) {
            dropped_k.assign(layers.size(), 0);
        }
        // a layer that shrinks gives a sixteenth of its experts at least (1..8): fewer layers reallocated
        const int min_drop = std::max(1, std::min(EC_MIN_DROP, layers[cached_il[0]].n_expert/16));
        std::vector<int> nk;
        if (!grow && whole) {
            // whole layers, the least used per byte first, until the target is reached: their buffers are freed, the others
            // are not touched (a shrink of a layer uploads its kept experts again)
            std::vector<std::pair<double, int>> by_value;
            for (int il : cached_il) {
                if (cur[il] > 0) {
                    double v = 0;
                    for (int e = 0; e < layers[il].n_expert; ++e) {
                        v += layers[il].expert_slot[e] >= 0 ? layers[il].c[e] : 0.0;
                    }
                    by_value.emplace_back(v / (double) std::max<size_t>(1, lbytes(il, cur[il])), il);
                }
            }
            std::sort(by_value.begin(), by_value.end());
            nk = cur;
            size_t now = bytes();
            for (const auto & [v, il] : by_value) {
                if (now <= target) {
                    break;
                }
                now -= std::min(now, lbytes(il, cur[il]));
                nk[il] = 0;
                dropped_k[il] = cur[il]; // restored first by the next growth (docs/DECISIONS.md 81)
            }
        } else if (grow && restore_dropped(lbytes, cur, target, nk)) {
            // the layers a prompt dropped whole come back as they were, the others are not touched (no reallocation, no copy)
        } else {
            nk = llama_ec::adjust(vals, eb, lbytes, cur, target, grow ? 1 : min_drop);
        }
        if (grow) {
            // a layer that grows has its old and its new buffer at once while the kept experts are copied: the largest one
            // is booked too (a shrink frees first, it needs no more)
            size_t transient = 0, used = 0;
            for (int il : cached_il) {
                used += lbytes(il, nk[il]);
                if (nk[il] > cur[il]) {
                    transient = std::max(transient, lbytes(il, cur[il]));
                }
            }
            if (used + transient > target) {
                nk = llama_ec::adjust(vals, eb, lbytes, cur, target > transient ? target - transient : 0, 1);
            }
        }

        const int64_t t0 = ggml_time_us();
        const size_t before = bytes();
        int n_changed = 0;
        size_t uploaded = 0, n_copied = 0;
        const bool bg_up = grow && bg_allowed();
        std::vector<bg_layer> jobs;
        for (int il : cached_il) {
            layer & L = layers[il];
            if (nk[il] == L.k) {
                continue;
            }
            bg_layer job;
            job.il = il;
            if (!realloc_layer(L, nk[il], order[il], uploaded, n_copied, bg_up && nk[il] > L.k ? &job : nullptr)) {
                LLAMA_LOG_WARN("%s: expert cache: layer %d: allocating %d slots failed, the layer keeps %d\n", __func__, il, nk[il], L.k);
                continue;
            }
            n_changed++;
            if (!job.es.empty()) {
                jobs.push_back(std::move(job));
            }
        }
        size_t bg_bytes = 0;
        for (const auto & j : jobs) {
            bg_bytes += j.bytes;
        }
        if (!jobs.empty()) {
            bg_start(std::move(jobs));
        }
        if (n_changed > 0) {
            gen++;
            update_prefill();
            int kmin = INT32_MAX, kmax = 0, slots = 0;
            for (int il : cached_il) {
                kmin = std::min(kmin, layers[il].k);
                kmax = std::max(kmax, layers[il].k);
                slots += layers[il].k;
            }
            LLAMA_LOG_INFO("%s: expert cache: %s: %.0f -> %.0f MiB (target %.0f MiB), %d slots (%d..%d per layer), %d layers %s, "
                "%.0f MiB uploaded, %.0f MiB copied on the device, %.1f ms%s\n", __func__, why, before / 1048576.0, bytes() / 1048576.0,
                target / 1048576.0, slots, kmin, kmax, n_changed, !grow && whole ? "dropped whole" : "reallocated", uploaded / 1048576.0,
                n_copied / 1048576.0, (ggml_time_us() - t0) / 1000.0, bg_bytes > 0 ?
                format("; %.0f MiB uploading in the background (%zu layers, their experts on the CPU side until done)",
                    bg_bytes / 1048576.0, bg.size()).c_str() : "");
            r_resize_us += ggml_time_us() - t0;
            r_resize_up += uploaded + bg_bytes;
            r_resizes++;
        }
        return bytes();
    }

    bool realloc_layer(layer & L, int k, const std::vector<int> & order, size_t & uploaded, size_t & copied, bg_layer * bgj = nullptr) {
        // the experts to keep, in keep order (a shrink keeps cached ones only, a growth keeps every cached one)
        std::vector<int> keep(order.begin(), order.begin() + k);
        // a shrink frees the old buffer first and uploads the kept experts from host memory: no second buffer on a full device
        const bool shrink = k < L.k;
        if (shrink) {
            L.g.bank.clear();
            L.bank.clear();
            L.bbuf.reset();
            L.bctx.reset();
            std::fill(L.expert_slot.begin(), L.expert_slot.end(), -1);
        }

        ggml_context_ptr nctx;
        ggml_backend_buffer_ptr nbuf;
        std::vector<ggml_tensor *> nbank;
        if (k > 0) {
            ggml_init_params ip = { L.src.size()*ggml_tensor_overhead(), nullptr, true };
            nctx.reset(ggml_init(ip));
            const size_t align = ggml_backend_buft_get_alignment(dev_buft);
            nbuf.reset(ggml_backend_buft_alloc_buffer(dev_buft, layer_bank_bytes(L, k)));
            if (!nbuf) {
                if (shrink) {
                    // the layer lost its banks: it has no cached expert now
                    L.k = 0; L.g.k = 0; L.slot_expert.clear();
                    std::fill(L.pending.begin(), L.pending.end(), -1);
                    write_tables(L, false);
                }
                return false;
            }
            ggml_backend_buffer_set_label(nbuf.get(), "expert cache");
            ggml_backend_buffer_set_usage(nbuf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            ggml_backend_buffer_clear(nbuf.get(), 0);
            uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(nbuf.get());
            size_t off = 0;
            for (size_t i = 0; i < L.src.size(); ++i) {
                const ggml_tensor * s = L.src[i];
                ggml_tensor * b = ggml_new_tensor_3d(nctx.get(), s->type, s->ne[0], s->ne[1], k);
                GGML_ASSERT(b->nb[2] == s->nb[2]);
                ggml_format_name(b, "ecache.%s", L.w[i]->name);
                if (ggml_backend_tensor_alloc(nbuf.get(), b, base + off) != GGML_STATUS_SUCCESS) {
                    return false;
                }
                off += GGML_PAD(s->nb[2]*k, align);
                nbank.push_back(b);
            }
        }

        // fill: device copies of the kept cached ones, uploads of the rest; queued on the device's stream, one wait for the
        // layer (docs/DECISIONS.md 81: a wait per expert made a resize of a few GB take most of a second)
        std::vector<int> nslot_expert(k, -1);
        std::vector<int> nexpert_slot(L.n_expert, -1);
        bool queued = false;
        for (int s = 0; s < k; ++s) {
            const int e = keep[s];
            nslot_expert[s] = e;
            nexpert_slot[e] = s;
            for (size_t i = 0; i < L.src.size(); ++i) {
                const size_t eb = L.src[i]->nb[2];
                if (L.expert_slot[e] >= 0) {
                    // one expert as a 1-slot view of each bank
                    ggml_tensor tv_src = ec_slots_view(L.bank[i], L.expert_slot[e], 1);
                    ggml_tensor tv_dst = ec_slots_view(nbank[i], s, 1);
                    ggml_backend_tensor_copy_async(dev_backend, dev_backend, &tv_src, &tv_dst);
                    copied += eb;
                } else if (bgj) {
                    // the background upload (bg_start): the slot is the expert's, not cached until its upload is done
                    if (i == 0) {
                        bgj->es.emplace_back(e, s);
                        nslot_expert[s] = -1;
                        nexpert_slot[e] = -1;
                    }
                    bgj->bytes += eb;
                    continue;
                } else {
                    ggml_backend_tensor_set_async(dev_backend, nbank[i], (const uint8_t *) L.src[i]->data + e*eb, s*eb, eb);
                    uploaded += eb;
                }
                queued = true;
            }
        }
        if (queued) {
            ggml_backend_synchronize(dev_backend); // the old banks are freed below
        }
        L.bank = nbank;
        L.bbuf = std::move(nbuf);
        L.bctx = std::move(nctx);
        L.k = k;
        L.slot_expert = nslot_expert;
        L.expert_slot = nexpert_slot;
        std::fill(L.pending.begin(), L.pending.end(), -1);
        L.g.k = k;
        L.g.bank.clear();
        for (size_t i = 0; i < L.w.size() && k > 0; ++i) {
            L.g.bank[L.w[i]] = nbank[i];
        }
        write_tables(L, false);
        return true;
    }

    // the device counters into the window (a wait for the device: once a window, and at a report), zeroed again; the hit
    // share from the experts cached during the window (an upload in flight is not cached yet)
    void read_counts() {
        if (released) {
            return;
        }
        ggml_backend_synchronize(dev_backend);
        std::vector<float> v;
        for (int il : cached_il) {
            layer & L = layers[il];
            if (!L.g.cnt) {
                continue;
            }
            v.resize(L.n_expert);
            ggml_backend_tensor_get(L.g.cnt, v.data(), 0, ggml_nbytes(L.g.cnt));
            bool any = false;
            for (int e = 0; e < L.n_expert; ++e) {
                const uint32_t n = (uint32_t) (v[e] + 0.5f);
                if (n == 0) {
                    continue;
                }
                any = true;
                L.win_sel[e] += n;
                L.win_total  += n;
                L.win_hit    += L.expert_slot[e] >= 0 ? n : 0;
            }
            if (any) {
                std::fill(v.begin(), v.end(), 0.0f);
                ggml_backend_tensor_set(L.g.cnt, v.data(), 0, ggml_nbytes(L.g.cnt));
            }
        }
    }

    // the stream path (docs/DECISIONS.md 75): the device runs the exchange ops; the exchange memory once (host memory, it
    // stays across a park and a move: pinned portable, or ours with the CPU as the device)
    void stream_setup() {
        stream_ok = false;
        if (!params.stream) {
            stream_why = "the default; LLAMA_EXPERT_CACHE_EXEC=stream turns the stream path on";
            return;
        }
        if (cached_il.empty()) {
            return;
        }
        {
            ggml_init_params ip = { 8*ggml_tensor_overhead(), nullptr, true };
            ggml_context_ptr c(ggml_init(ip));
            ggml_tensor * a = ggml_new_tensor_1d(c.get(), GGML_TYPE_F32, 4);
            ggml_tensor * w = ggml_new_tensor_1d(c.get(), GGML_TYPE_F32, 1);
            ggml_host_xchg x = {};
            ggml_tensor * s = ggml_host_send(c.get(), a, nullptr, nullptr, w, &x);
            ggml_tensor * r = ggml_host_recv(c.get(), s, nullptr, 4, 1, &x);
            if (!ggml_backend_supports_op(dev_backend, s) || !ggml_backend_supports_op(dev_backend, r)) {
                stream_why = std::string(ggml_backend_dev_name(dev)) + " has no host exchange ops";
                return;
            }
        }
        const auto & hp = model.hparams;
        const int64_t n_embd = hp.n_embd;
        const int64_t n_used = hp.n_expert_used_max();
        if (!xbase) {
            xtok = llama_expert_cache::max_batch();
            size_t off = 256; // the epoch first
            xa.assign(layers.size(), {});
            auto take = [&](size_t n) { const size_t o = off; off += GGML_PAD(n, 256); return o; };
            for (int il : cached_il) {
                xarea & a = xa[il];
                a.hdr = take(64);
                a.x   = take(n_embd*xtok*sizeof(float));
                a.ids = take(n_used*xtok*sizeof(int32_t));
                a.w   = take(n_used*xtok*sizeof(float));
                a.res = take(n_embd*xtok*sizeof(float));
            }
            xsize = off;
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                xown.assign(xsize + 4096, 0);
                xbase = (uint8_t *) GGML_PAD((uintptr_t) xown.data(), 4096);
            } else {
                ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
                auto * alloc_fn = (void * (*)(ggml_backend_dev_t, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_xchg_alloc");
                auto * free_fn  = (void (*)(void *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_host_xchg_free");
                xbase = alloc_fn && free_fn ? (uint8_t *) alloc_fn(dev, xsize) : nullptr;
                xfree = free_fn;
                if (!xbase) {
                    stream_why = std::string(ggml_backend_dev_name(dev)) + " gives no exchange memory";
                    return;
                }
            }
            memset(xbase, 0, xsize);
            xbuf.reset(ggml_backend_cpu_buffer_from_ptr(xbase, xsize));
            h_runs.assign(layers.size(), 0);
            h_skips.assign(layers.size(), 0);
            h_us.assign(layers.size(), 0.0);
        }
        for (int il : cached_il) {
            const xarea & a = xa[il];
            ggml_host_xchg & s = layers[il].g.xsend;
            ggml_host_xchg & r = layers[il].g.xrecv;
            s = {};
            r = {};
            s.base   = r.base  = xbase;
            s.epoch  = r.epoch = (const uint32_t *) xbase;
            s.off[0] = (int32_t) a.x;
            s.off[1] = (int32_t) a.ids;
            s.off[2] = (int32_t) a.w;
            s.flag   = (int32_t) a.hdr;
            r.off[0] = (int32_t) a.res;
            r.flag   = (int32_t) a.hdr + 4;
            s.err    = r.err = (int32_t) a.hdr + 8;
            layers[il].g.x_embd = n_embd;
            layers[il].g.x_used = n_used;
        }
        stream_ok = true;
        stream_why.clear();
    }

    void stream_stop() {
        if (helper.joinable()) {
            {
                std::lock_guard<std::mutex> lk(hmu);
                h_quit = true;
            }
            hcv.notify_all();
            helper.join();
        }
        if (hcpu) {
            ggml_backend_free(hcpu);
            hcpu = nullptr;
        }
        if (hpool && hpool_free) {
            hpool_free(hpool);
        }
        hpool = nullptr;
        h_threads = 0;
    }

    void stream_wait() {
        if (!helper.joinable()) {
            return;
        }
        std::unique_lock<std::mutex> lk(hmu);
        hcv.wait(lk, [&] { return !h_busy; });
    }

    // the helper: for each stream layer of the token in order, wait for the device's inputs (the ready flag of this number),
    // compute the layer's CPU nodes when a selection is not cached, write the result and the done flag
    void helper_main() {
        for (;;) {
            std::vector<hlayer> job;
            uint32_t ep = 0;
            {
                std::unique_lock<std::mutex> lk(hmu);
                hcv.wait(lk, [&] { return h_quit || h_has_job; });
                if (h_quit) {
                    return;
                }
                job.swap(h_job);
                ep = h_epoch;
                h_has_job = false;
            }
            bool timeout = false;
            for (hlayer & l : job) {
                const volatile uint32_t * rf = (const volatile uint32_t *) (xbase + l.ready);
                uint32_t v = 0;
                const int64_t t0 = ggml_time_us();
                for (uint64_t n = 1; ; ++n) {
                    v = *rf;
                    if ((v >> 1) == ep) {
                        break;
                    }
                    if ((n & 255) == 0) {
                        if (n > (1u << 16)) {
                            std::this_thread::yield();
                        }
                        if (ggml_time_us() - t0 > 30000000) {
                            timeout = true;
                            break;
                        }
                    }
                    EC_PAUSE();
                }
                if (timeout) {
                    break;
                }
                std::atomic_thread_fence(std::memory_order_acquire);
                if (v & 1) {
                    const int64_t t1 = ggml_time_us();
                    ggml_backend_graph_compute(hcpu, l.gf);
                    memcpy(xbase + l.res, l.out->data, ggml_nbytes(l.out));
                    std::atomic_thread_fence(std::memory_order_release);
                    *(volatile uint32_t *) (xbase + l.done) = ep;
                    h_runs[l.il]++;
                    h_us[l.il] += (double) (ggml_time_us() - t1);
                } else {
                    h_skips[l.il]++;
                }
            }
            {
                std::lock_guard<std::mutex> lk(hmu);
                h_timeouts += timeout;
                h_busy = false;
            }
            hcv.notify_all();
        }
    }

    void stream_begin(llama_ec_stream_graph & sg, int n_threads) {
        if (sg.layers.empty() || !xbase) {
            return;
        }
        stream_wait();
        // a wait of the device that timed out (its layer's CPU side was zero), or the helper's: the split path from the next
        // graph on
        int n_err = 0;
        for (int il : cached_il) {
            volatile uint32_t * err = (volatile uint32_t *) (xbase + xa[il].hdr + 8);
            if (*err) {
                n_err++;
                *err = 0;
            }
        }
        if ((n_err > 0 || h_timeouts > 0) && !h_failed) {
            h_failed = true;
            gen++;
            LLAMA_LOG_ERROR("%s: expert cache: the stream path failed (%d device waits and %llu helper waits timed out): the split path "
                "from now on; the tokens computed meanwhile lack the CPU part of their MoE layers\n", __func__, n_err,
                (unsigned long long) h_timeouts);
        }
        if (!sg.alloc) {
            for (const llama_ec_stream_layer & l : sg.layers) {
                const xarea & a = xa[l.il];
                GGML_ASSERT(ggml_backend_tensor_alloc(xbuf.get(), l.x,   xbase + a.x)   == GGML_STATUS_SUCCESS);
                GGML_ASSERT(ggml_backend_tensor_alloc(xbuf.get(), l.ids, xbase + a.ids) == GGML_STATUS_SUCCESS);
                GGML_ASSERT(ggml_backend_tensor_alloc(xbuf.get(), l.w,   xbase + a.w)   == GGML_STATUS_SUCCESS);
            }
            ggml_gallocr_t ga = ggml_gallocr_new(ggml_backend_cpu_buffer_type());
            if (!ga || !ggml_gallocr_alloc_graph(ga, sg.gf)) {
                GGML_ABORT("expert cache: allocating the CPU side of the stream path failed");
            }
            sg.alloc = std::shared_ptr<void>(ga, [](void * p) { ggml_gallocr_free((ggml_gallocr_t) p); });
        }
        if (!hcpu) {
            ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            hcpu = cpu ? ggml_backend_dev_init(cpu, nullptr) : nullptr;
            GGML_ASSERT(hcpu && "expert cache: no CPU backend for the helper");
            hset_threads = (void (*)(ggml_backend_t, int)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(cpu), "ggml_backend_set_n_threads");
        }
        // the context's thread count (the split path's CPU side uses it too), a pool of that many threads kept by the helper
        const int nt = params.cpu_threads > 0 ? params.cpu_threads : std::max(1, n_threads);
        if (nt != h_threads) {
            ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(hcpu));
            auto * pool_new = (ggml_threadpool_t (*)(ggml_threadpool_params *)) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_new");
            auto * pool_set = (void (*)(ggml_backend_t, ggml_threadpool_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
            hpool_free = (void (*)(ggml_threadpool_t)) ggml_backend_reg_get_proc_address(reg, "ggml_threadpool_free");
            if (hset_threads) {
                hset_threads(hcpu, nt);
            }
            ggml_threadpool_t np = nullptr;
            if (pool_new && pool_set && hpool_free) {
                ggml_threadpool_params tpp = ggml_threadpool_params_default(nt);
                np = pool_new(&tpp);
                pool_set(hcpu, np); // nullptr: a pool per graph, as before
            }
            if (hpool && hpool_free) {
                hpool_free(hpool);
            }
            hpool = np;
            h_threads = nt;
            LLAMA_LOG_INFO("%s: expert cache: the stream path's helper computes with %d threads (%s)\n", __func__, nt,
                np ? "a pool of its own" : "no pool: threads started per layer");
        }
        if (!helper.joinable()) {
            helper = std::thread([this] { helper_main(); });
        }
        epoch = epoch % 0x7fffffffu + 1;
        std::atomic_thread_fence(std::memory_order_release);
        *(volatile uint32_t *) xbase = epoch;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        std::vector<hlayer> job;
        job.reserve(sg.layers.size());
        for (const llama_ec_stream_layer & l : sg.layers) {
            const xarea & a = xa[l.il];
            job.push_back({ l.il, l.gf, l.out, a.hdr, a.hdr + 4, a.res });
        }
        {
            std::lock_guard<std::mutex> lk(hmu);
            h_job.swap(job);
            h_epoch   = epoch;
            h_has_job = true;
            h_busy    = true;
        }
        hcv.notify_all();
    }

    // the prompt's staging (docs/DECISIONS.md 77)

    // a slot: every expert of the largest cached layer in the original layout (each weight padded to the alignment), then
    // the largest expert of it and the MMQ read-past pad
    size_t stage_slot_bytes() const {
        const size_t align = ggml_backend_buft_get_alignment(dev_buft);
        size_t res = 0;
        for (int il : cached_il) {
            const layer & L = layers[il];
            size_t b = 0, tail = 0;
            for (const ggml_tensor * s : L.src) {
                b   += GGML_PAD(s->nb[2]*L.n_expert, align);
                tail = std::max(tail, (size_t) s->nb[2]);
            }
            res = std::max(res, GGML_PAD(b + tail + EC_PAD, align));
        }
        return res;
    }

    int stage_n_slots() const {
        return std::max(2, std::min(4, params.stage_slots));
    }

    size_t stage_need() const {
        if (cached_il.empty()) {
            return 0;
        }
        return GGML_PAD(stage_slot_bytes()*stage_n_slots(), ec_gran());
    }

    bool stage_wanted(int64_t n_tokens) const {
        if (!params.prompt_stage || released || cached_il.empty() || n_tokens <= llama_expert_cache::max_batch() || prefill_on) {
            return false;
        }
        // nearly every expert is selected: n_tokens x n_used selections over n_expert leave about exp(-cover) of them out
        const double n_used = (double) model.hparams.n_expert_used_max();
        return (double) n_tokens*n_used >= (double) params.stage_cover*layers[cached_il[0]].n_expert;
    }

    bool stage_alloc() {
        if (sbuf) {
            return true;
        }
        if (released || cached_il.empty() || !params.prompt_stage) {
            return false;
        }
        const int    n    = stage_n_slots();
        const size_t slot = stage_slot_bytes();
        ggml_backend_buffer_ptr buf(ggml_backend_buft_alloc_buffer(dev_buft, stage_need()));
        if (!buf) {
            LLAMA_LOG_WARN("%s: expert cache: allocating the prompt's staging area (%.0f MiB) failed: the prompt uploads by op offload\n",
                __func__, stage_need() / 1048576.0);
            return false;
        }
        ggml_backend_buffer_set_label(buf.get(), "expert cache staging");
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        // zeroed once: a slot only ever holds expert data (finite), what the MMQ reads past an expert is never a NaN
        ggml_backend_buffer_clear(buf.get(), 0);
        size_t n_t = 0;
        for (int il : cached_il) {
            n_t += layers[il].src.size();
        }
        ggml_init_params ip = { n_t*ggml_tensor_overhead(), nullptr, true };
        ggml_context_ptr ctx(ggml_init(ip));
        uint8_t * base = (uint8_t *) ggml_backend_buffer_get_base(buf.get());
        const size_t align = ggml_backend_buft_get_alignment(dev_buft);
        s_slot_of.assign(layers.size(), -1);
        s_view_il.clear();
        for (size_t idx = 0; idx < cached_il.size(); ++idx) {
            layer & L = layers[cached_il[idx]];
            const int s = (int) (idx % n);
            s_slot_of[L.il] = s;
            size_t off = 0;
            L.g.stage.clear();
            for (size_t i = 0; i < L.src.size(); ++i) {
                const ggml_tensor * src = L.src[i];
                ggml_tensor * t = ggml_new_tensor_3d(ctx.get(), src->type, src->ne[0], src->ne[1], L.n_expert);
                GGML_ASSERT(t->nb[2] == src->nb[2]);
                ggml_format_name(t, "ecache.stage.%s", L.w[i]->name);
                if (ggml_backend_tensor_alloc(buf.get(), t, base + (size_t) s*slot + off) != GGML_STATUS_SUCCESS) {
                    for (int jl : cached_il) {
                        layers[jl].g.stage.clear();
                    }
                    s_view_il.clear();
                    return false;
                }
                off += GGML_PAD(src->nb[2]*L.n_expert, align);
                L.g.stage[L.w[i]] = t;
                s_view_il[t] = L.il;
                s_view_name[t->name] = L.il;
            }
        }
        s_ev_up.assign(n, nullptr);
        s_ev_free.assign(n, nullptr);
        bool events = copy_backend != nullptr;
        for (int s = 0; s < n && events; ++s) {
            s_ev_up[s]   = ggml_backend_event_new(dev);
            s_ev_free[s] = ggml_backend_event_new(dev);
            events = s_ev_up[s] && s_ev_free[s];
        }
        if (!events) {
            stage_free_events();
        }
        s_n    = n;
        s_slot = slot;
        s_user.assign(n, -1);
        s_freed.assign(n, true);
        sbuf = std::move(buf);
        sctx = std::move(ctx);
        gen++; // the graphs of the large batches read the slots now
        LLAMA_LOG_INFO("%s: expert cache: the prompt's staging area: %d slots of %.0f MiB (%.0f MiB) on %s; a batch of %.0f or more tokens "
            "reads the uncached experts from it, uploaded %s, one layer ahead\n", __func__, n, slot / 1048576.0,
            ggml_backend_buffer_get_size(sbuf.get()) / 1048576.0, ggml_backend_dev_name(dev),
            std::ceil(params.stage_cover*layers[cached_il[0]].n_expert / std::max<double>(1.0, model.hparams.n_expert_used_max())),
            !s_ev_up.empty() && s_ev_up[0] ? "on the copy stream" : "on the compute stream");
        return true;
    }

    void stage_free_events() {
        for (auto * v : { &s_ev_up, &s_ev_free }) {
            for (ggml_backend_event_t & e : *v) {
                if (e) {
                    ggml_backend_event_free(e);
                    e = nullptr;
                }
            }
        }
    }

    size_t stage_bytes() const {
        return sbuf ? ggml_backend_buffer_get_size(sbuf.get()) : 0;
    }

    void stage_free() {
        if (!sbuf) {
            return;
        }
        if (copy_backend) {
            ggml_backend_synchronize(copy_backend);
        }
        ggml_backend_synchronize(dev_backend);
        stage_free_events();
        s_ev_up.clear();
        s_ev_free.clear();
        for (int il : cached_il) {
            layers[il].g.stage.clear();
        }
        s_view_il.clear();
        s_view_name.clear();
        s_order.clear();
        s_next = 0;
        sbuf.reset();
        sctx.reset();
        gen++;
    }

    bool stage_events() const {
        return copy_backend && !s_ev_up.empty() && s_ev_up[0];
    }

    // the uncached experts of the layer at position q into its slot (on the copy stream after the slot's last reader, else
    // on the compute stream in order), grouped into runs of consecutive experts
    void stage_issue(size_t q) {
        layer & L = layers[s_order[q]];
        const int s = s_slot_of[L.il];
        const bool ev = stage_events();
        ggml_backend_t up = ev ? copy_backend : dev_backend;
        if (ev) {
            ggml_backend_event_wait(copy_backend, s_ev_free[s]);
        }
        size_t bytes = 0;
        for (int first = 0; first < L.n_expert; ) {
            if (L.h_cpu[first] < 0) {
                first++;
                continue;
            }
            int last = first;
            while (last + 1 < L.n_expert && L.h_cpu[last + 1] >= 0) {
                last++;
            }
            for (size_t i = 0; i < L.src.size(); ++i) {
                const size_t eb = L.src[i]->nb[2];
                ggml_backend_tensor_set_async(up, L.g.stage.at(L.w[i]), (const uint8_t *) L.src[i]->data + first*eb, first*eb,
                    (size_t) (last + 1 - first)*eb);
                bytes += (size_t) (last + 1 - first)*eb;
            }
            first = last + 1;
        }
        if (ev) {
            ggml_backend_event_record(s_ev_up[s], copy_backend);
        }
        s_user[s]  = (int) q;
        s_freed[s] = false;
        r_st_layers++;
        r_st_bytes += bytes;
    }

    // the uploads that can start: in order, each into a slot whose last reader is queued and marked free, at most s_n ahead
    void stage_issue_ready(size_t pos) {
        while (s_next < s_order.size() && s_next < pos + (size_t) s_n) {
            const int s = s_slot_of[s_order[s_next]];
            if (!s_freed[s]) {
                break;
            }
            stage_issue(s_next++);
        }
    }

    void stage_begin(const std::vector<int> & order) {
        s_order.clear();
        s_next   = 0;
        s_active = false;
        if (!sbuf || order.empty() || released) {
            return;
        }
        s_active = true;
        s_order  = order;
        s_pos.assign(layers.size(), -1);
        for (size_t q = 0; q < s_order.size(); ++q) {
            s_pos[s_order[q]] = (int) q;
        }
        // every slot is free once the work queued so far is done (the previous graphs read them)
        for (int s = 0; s < s_n; ++s) {
            if (stage_events()) {
                ggml_backend_event_record(s_ev_free[s], dev_backend);
            }
            s_user[s]  = -1;
            s_freed[s] = true;
        }
        r_st_ubatches++;
        size_t once = 0; // the uncached experts of the staged layers: what one upload of each is
        for (int il : s_order) {
            for (int e = 0; e < layers[il].n_expert; ++e) {
                once += layers[il].h_cpu[e] >= 0 ? layers[il].expert_bytes : 0;
            }
        }
        r_st_once = std::max(r_st_once, once);
        // the first layers' uploads overlap the graph's start (embeddings, the first attention)
        stage_issue_ready(0);
    }

    // the layer of a staging view read by a node: the view itself, or its input copy on another backend (the scheduler
    // names it "<backend>#<name>#<n>": the CPU as the device, whose host views a GPU's op offload copies)
    int stage_view_layer(const ggml_tensor * w) const {
        const auto it = s_view_il.find(w);
        if (it != s_view_il.end()) {
            return it->second;
        }
        const char * h = strchr(w->name, '#');
        const char * e = h ? strrchr(w->name, '#') : nullptr;
        if (!h || e <= h) {
            return -1;
        }
        const auto in = s_view_name.find(std::string(h + 1, e));
        return in != s_view_name.end() ? in->second : -1;
    }

    void stage_split(ggml_backend_t backend, ggml_cgraph * graph) {
        if (s_order.empty() || !sbuf) {
            return;
        }
        int found[8];
        int n_found = 0;
        for (int i = 0; i < ggml_graph_n_nodes(graph) && n_found < 8; ++i) {
            const ggml_tensor * t = ggml_graph_node(graph, i);
            if (t->op != GGML_OP_MUL_MAT_ID || !t->src[0]) {
                continue;
            }
            const int il = stage_view_layer(t->src[0]);
            if (il < 0 || s_pos[il] < 0) {
                continue;
            }
            const int p = s_pos[il];
            if (n_found == 0 || found[n_found - 1] != p) {
                found[n_found++] = p;
            }
        }
        if (n_found > 0 && backend != dev_backend) {
            // another backend copies the slots as its inputs: its earlier copies are done before a slot is filled again
            ggml_backend_synchronize(backend);
        }
        for (int k = 0; k < n_found; ++k) {
            const size_t p = (size_t) found[k];
            // the readers of the slots before this position are queued: their slots are free once the device gets here
            for (int s = 0; s < s_n; ++s) {
                if (!s_freed[s] && s_user[s] >= 0 && (size_t) s_user[s] < p) {
                    if (stage_events()) {
                        ggml_backend_event_record(s_ev_free[s], dev_backend);
                    }
                    s_freed[s] = true;
                }
            }
            // this layer's upload (queued ahead, or now), the next ones, then the device waits for this layer's
            if (s_next <= p) {
                stage_issue_ready(p);
            }
            GGML_ASSERT(s_next > p && "expert cache: a staged layer without its upload");
            stage_issue_ready(p + 1);
            if (backend == dev_backend) {
                if (stage_events()) {
                    ggml_backend_event_wait(dev_backend, s_ev_up[s_slot_of[s_order[p]]]);
                }
            } else {
                // another backend reads the slot (the CPU as the device: a GPU's op offload copies it as an input next)
                ggml_backend_synchronize(stage_events() ? copy_backend : dev_backend);
            }
        }
    }

    // the counters' expected hit share (the cached experts' part of all), and the prompt's mixed path by it
    bool update_prefill() {
        double hit = 0, all = 0;
        for (int il : cached_il) {
            const layer & L = layers[il];
            for (int e = 0; e < L.n_expert; ++e) {
                all += L.c[e];
                hit += L.expert_slot[e] >= 0 || L.pending[e] >= 0 ? L.c[e] : 0;
            }
        }
        exp_hit = all > 0 ? hit/all : 0.0;
        const bool on = params.prefill && !released && bytes() > 0 && exp_hit >= params.prefill_min_hit;
        if (on != prefill_on) {
            prefill_on = on;
            gen++; // another graph for the large batches
            LLAMA_LOG_INFO("%s: expert cache: the prompt's large batches take the %s (expected hit share %.1f%%, the limit %.0f%%)\n", __func__,
                on ? "mixed path, the cached experts from the banks" : "old path (op offload)", 100.0*exp_hit, 100.0*params.prefill_min_hit);
            return true;
        }
        return false;
    }

    // the end of a window: decay, the swaps for the next one, the log line
    bool close_window() {
        read_counts();
        n_windows++;
        r_windows++;
        bool changed = false;

        // the uploads of the last window are done by now (or the compute stream waits for them): they become cached
        if (swaps_pending) {
            finish_pending(false);
            changed = true;
        }

        uint64_t tot = 0, hit = 0, sw = 0;
        size_t sw_bytes = 0;
        double hmin = 2.0, hmax = -1.0;
        int lmin = -1, lmax = -1;
        std::vector<std::pair<int, std::vector<std::pair<int, int>>>> swaps; // il -> (expert, slot)

        for (int il : cached_il) {
            layer & L = layers[il];
            llama_ec::decay_add(L.c, L.win_sel, params.decay);
            tot += L.win_total;
            hit += L.win_hit;
            L.r_total += L.win_total;
            L.r_hit   += L.win_hit;
            L.t_total += L.win_total;
            L.t_hit   += L.win_hit;
            if (L.win_total > 0) {
                const double h = (double) L.win_hit / L.win_total;
                if (h < hmin) { hmin = h; lmin = il; }
                if (h > hmax) { hmax = h; lmax = il; }
            }
            L.win_total = L.win_hit = 0;

            // no swap while the background upload fills slots (its experts are taken already)
            if (!params.adapt || L.k == 0 || params.max_swaps == 0 || released || !bg.empty()) {
                continue;
            }
            // the best not cached against the worst cached: a swap if the counter is higher by at least one selection
            std::vector<std::pair<int, int>> ls;
            for (const auto & [e_out, e_in] : llama_ec::choose_swaps(L.c, cached_flags(L), params.max_swaps)) {
                const int s = L.expert_slot[e_out];
                L.expert_slot[e_out] = -1;
                L.slot_expert[s] = -1;
                L.pending[e_in] = s;
                ls.emplace_back(e_in, s);
            }
            if (!ls.empty()) {
                L.tables_dirty = true;
                L.r_swaps += ls.size();
                L.t_swaps += ls.size();
                L.r_swap_bytes += ls.size()*L.expert_bytes;
                sw += ls.size();
                sw_bytes += ls.size()*L.expert_bytes;
                swaps.emplace_back(il, std::move(ls));
            }
        }

        // the tables: the uploads that finished are cached, the victims are not (the compute stream, before the next graph)
        for (int il : cached_il) {
            if (layers[il].tables_dirty && !released) {
                write_tables(layers[il], true);
            }
        }
        if (!swaps.empty()) {
            changed = true;
            // the victims' slots are free once the graphs queued before this point are done
            ggml_backend_t up = copy_backend ? copy_backend : dev_backend;
            if (copy_backend) {
                ggml_backend_event_record(ev_compute, dev_backend);
                ggml_backend_event_wait(copy_backend, ev_compute);
            }
            for (const auto & [il, ls] : swaps) {
                layer & L = layers[il];
                for (const auto & [e, s] : ls) {
                    for (size_t i = 0; i < L.src.size(); ++i) {
                        const size_t eb = L.src[i]->nb[2];
                        ggml_backend_tensor_set_async(up, L.bank[i], (const uint8_t *) L.src[i]->data + e*eb, s*eb, eb);
                    }
                }
            }
            if (copy_backend) {
                ggml_backend_event_record(ev_copy, copy_backend);
                swaps_pending = true;
            } else {
                // the same stream: the uploads are done before the next graph, cached right away
                swaps_pending = true;
                finish_pending(false);
                for (const auto & [il, ls] : swaps) {
                    write_tables(layers[il], true);
                }
            }
        }

        if (params.timing > 0 && n_windows % params.timing == 0) {
            timing_next = true;
        }

        const size_t b = bytes();
        if (params.log_every > 0 && (n_windows % params.log_every == 0 || b != last_logged_bytes) && tot > 0) {
            LLAMA_LOG_INFO("%s: expert cache: window %llu (%llu tokens): hit %.1f%% (layers %.0f%% at %d .. %.0f%% at %d), %llu swaps (%.1f MiB)%s, "
                "cache %.0f MiB\n", __func__, (unsigned long long) n_windows, (unsigned long long) win_tokens, 100.0*hit/tot,
                100.0*hmin, lmin, 100.0*hmax, lmax, (unsigned long long) sw, sw_bytes / 1048576.0,
                copy_backend && sw > 0 ? " queued" : "", b / 1048576.0);
            last_logged_bytes = b;
        }

        if (params.save_s > 0 && !params.dir.empty() && ec_now_ms() - t_last_save >= (int64_t) params.save_s*1000) {
            save("periodic");
        }
        return changed;
    }

    // the counting op of a layer, on the CPU side of the mixed path: a = the selected experts, b = their CPU ids (-1 = cached)
    // statistics file (llama_ec::stats_write): the decayed counters of every cached layer
    void stats_load() {
        if (params.dir.empty() || model_id.empty()) {
            return;
        }
        stats_path = params.dir + "/" + model_id + ".expert-stats";
        FILE * f = fopen(stats_path.c_str(), "rb");
        if (!f) {
            return;
        }
        std::string text;
        char buf[4096];
        size_t n;
        while ((n = fread(buf, 1, sizeof(buf), f)) > 0) {
            text.append(buf, n);
        }
        fclose(f);
        uint64_t nw = 0;
        std::map<int, std::vector<double>> st;
        bool ok = llama_ec::stats_read(text, (int) layers.size(), layers[cached_il[0]].n_expert, nw, st);
        for (const auto & [il, c] : st) {
            ok = ok && layers[il].ok && (int) c.size() == layers[il].n_expert;
        }
        if (!ok) {
            LLAMA_LOG_WARN("%s: expert cache: %s does not fit this model, the counters start from zero\n", __func__, stats_path.c_str());
            return;
        }
        for (const auto & [il, c] : st) {
            layers[il].c = c;
        }
        stats_loaded = true;
        n_windows_loaded = nw;
    }

    void save(const char * why) {
        if (params.dir.empty() || stats_path.empty() || cached_il.empty() || n_windows == 0) {
            return;
        }
        t_last_save = ec_now_ms();
        read_counts(); // the open window's counts on the device
        std::map<int, std::vector<double>> st;
        for (int il : cached_il) {
            // the counters with the open window added (not decayed yet: nothing is lost at a park or the exit)
            std::vector<double> c = layers[il].c;
            for (size_t e = 0; e < c.size() && e < layers[il].win_sel.size(); ++e) {
                c[e] += layers[il].win_sel[e];
            }
            st[il] = std::move(c);
        }
        const std::string text = llama_ec::stats_write(n_windows_loaded + n_windows, (int) layers.size(), layers[cached_il[0]].n_expert, st);
        const std::string tmp = stats_path + ".tmp";
        FILE * f = fopen(tmp.c_str(), "wb");
        if (!f) {
            LLAMA_LOG_WARN("%s: expert cache: cannot write %s: %s\n", __func__, tmp.c_str(), strerror(errno));
            return;
        }
        const bool ok = fwrite(text.data(), 1, text.size(), f) == text.size() && fflush(f) == 0;
        fclose(f);
        if (!ok) {
            remove(tmp.c_str());
            return;
        }
#ifdef _WIN32
        remove(stats_path.c_str());
#endif
        if (rename(tmp.c_str(), stats_path.c_str()) != 0) {
            LLAMA_LOG_WARN("%s: expert cache: cannot rename %s: %s\n", __func__, tmp.c_str(), strerror(errno));
            return;
        }
        LLAMA_LOG_INFO("%s: expert cache: statistics saved (%s): %s\n", __func__, why, stats_path.c_str());
    }
};


llama_expert_cache::llama_expert_cache(const llama_model & model, ggml_backend_t dev_backend, const std::string & model_id,
        const llama_expert_cache_params & params) : pimpl(new impl(model, dev_backend, model_id, params)) {
}

llama_expert_cache::~llama_expert_cache() = default;

bool llama_expert_cache::usable() const {
    return !pimpl->cached_il.empty();
}

int64_t llama_expert_cache::max_batch() {
    // the op offload of the prompt starts at this batch size (GGML_OP_OFFLOAD_MIN_BATCH, default 32)
    static int64_t v = -1;
    if (v < 0) {
        const char * e = getenv("GGML_OP_OFFLOAD_MIN_BATCH");
        v = e ? std::max(1, atoi(e)) - 1 : 31;
    }
    return v;
}

const llama_expert_cache_layer * llama_expert_cache::graph_layer(int il, int64_t n_tokens) const {
    if (pimpl->released || il < 0 || il >= (int) pimpl->layers.size() || !pimpl->layers[il].ok || n_tokens <= 0) {
        return nullptr;
    }
    // a large batch (the prompt) only while the counters expect enough hits (else the op offload of the old path)
    if (n_tokens > max_batch() && !pimpl->prefill_on) {
        return nullptr;
    }
    return &pimpl->layers[il].g;
}

const llama_expert_cache_layer * llama_expert_cache::prompt_layer(int il, int64_t n_tokens) const {
    const auto & P = *pimpl;
    if (P.released || !P.params.prompt_banks || il < 0 || il >= (int) P.layers.size() || !P.layers[il].ok ||
            P.layers[il].k == 0 || n_tokens <= max_batch() || P.prefill_on) {
        return nullptr;
    }
    return &P.layers[il].g;
}

bool llama_expert_cache::stream(int64_t n_tokens) const {
    const auto & P = *pimpl;
    return P.stream_ok && !P.h_failed && !P.released && n_tokens > 0 && n_tokens <= P.xtok && n_tokens <= max_batch();
}

const char * llama_expert_cache::stream_off() const {
    const auto & P = *pimpl;
    if (P.stream_ok && !P.h_failed) {
        return "";
    }
    return P.h_failed ? "it failed (a wait timed out)" : P.stream_why.c_str();
}

void llama_expert_cache::stream_begin(llama_ec_stream_graph & sg, int n_threads) {
    pimpl->stream_begin(sg, n_threads);
}

void llama_expert_cache::stream_wait() {
    pimpl->stream_wait();
}

uint64_t llama_expert_cache::generation() const { return pimpl->gen; }
size_t llama_expert_cache::bytes() const { return pimpl->bytes(); }
size_t llama_expert_cache::max_bytes() const { return pimpl->max_bytes(); }
size_t llama_expert_cache::all_bytes() const { return pimpl->all_bytes(); }

size_t llama_expert_cache::table_bytes() const {
    return pimpl->tbuf ? ggml_backend_buffer_get_size(pimpl->tbuf.get()) : 0;
}

size_t llama_expert_cache::min_step() const {
    size_t res = SIZE_MAX;
    for (int il : pimpl->cached_il) {
        res = std::min(res, pimpl->layers[il].expert_bytes);
    }
    return res == SIZE_MAX ? 0 : res;
}

ggml_backend_dev_t llama_expert_cache::device() const { return pimpl->dev; }

size_t llama_expert_cache::step() const { return pimpl->params.step_bytes; }
size_t llama_expert_cache::reserve() const { return pimpl->params.reserve_bytes; }

bool llama_expert_cache::overlap() const { return pimpl->params.overlap; }

bool llama_expert_cache::has_mixed() const {
    for (int il : pimpl->cached_il) {
        const auto & L = pimpl->layers[il];
        if (L.k > 0 && L.k < L.n_expert) {
            return true;
        }
    }
    return false;
}

void llama_expert_cache::warn_once(int il, const char * why) const {
    auto & w = pimpl->warned;
    if (il < 0) {
        return;
    }
    if ((size_t) il >= w.size()) {
        w.resize(il + 1, false);
    }
    if (!w[il]) {
        w[il] = true;
        LLAMA_LOG_WARN("%s: expert cache: layer %d runs the old way (%s): its experts on the CPU only, not mixed\n", __func__, il, why);
    }
}

size_t llama_expert_cache::resize(size_t target, const char * why, bool whole) {
    return pimpl->resize(target, why, whole);
}

void llama_expert_cache::release() {
    pimpl->finish_pending(true);
    pimpl->release_device();
}

bool llama_expert_cache::restore(ggml_backend_t dev_backend) {
    if (!pimpl->released) {
        return true;
    }
    pimpl->dev_backend = dev_backend;
    pimpl->dev = ggml_backend_get_device(dev_backend);
    pimpl->dev_buft = ggml_backend_dev_buffer_type(pimpl->dev);
    return pimpl->restore_tables();
}

bool llama_expert_cache::released() const { return pimpl->released; }

bool llama_expert_cache::after_ubatch(int64_t n_tokens, bool generation) {
    if (pimpl->cached_il.empty()) {
        return false;
    }
    if (!generation) {
        // the prompt: its large batches staged or on the old path unless the mixed path takes them, the small ones (its tail)
        // mixed
        if (n_tokens > max_batch() && !pimpl->prefill_on) {
            (pimpl->s_active ? pimpl->r_pp_staged : pimpl->r_pp_old) += n_tokens;
        } else {
            pimpl->r_pp_mixed += n_tokens;
        }
        pimpl->s_active = false;
        return false;
    }
    pimpl->win_tokens += n_tokens;
    pimpl->r_tokens   += n_tokens;
    if (!pimpl->bg.empty()) {
        pimpl->bg_tokens += n_tokens;
    }
    pimpl->timing_next = false; // the next timed token: every few windows, and the first of the next request (report)
    if (pimpl->win_tokens < pimpl->params.window) {
        return false;
    }
    bool changed = pimpl->close_window();
    pimpl->win_tokens = 0;
    changed = pimpl->update_prefill() || changed;
    return changed;
}

bool llama_expert_cache::bg_step() {
    return pimpl->bg_poll();
}

bool llama_expert_cache::bg_active() const {
    return !pimpl->bg.empty();
}

bool llama_expert_cache::want_timing() const {
    return pimpl->timing_next && !pimpl->released;
}

void llama_expert_cache::set_graph_info(int n_splits, int n_pairs) {
    pimpl->g_splits = n_splits;
    pimpl->g_pairs  = n_pairs;
}

void llama_expert_cache::add_timing(int il, int64_t cpu_us, int64_t gpu_us, int64_t copy_us, bool skipped) {
    if (il < 0 || il >= (int) pimpl->layers.size() || !pimpl->layers[il].ok) {
        return;
    }
    auto & L = pimpl->layers[il];
    L.r_timed++;
    L.r_timed_skips += skipped;
    L.r_cpu_us  += cpu_us;
    L.r_gpu_us  += gpu_us > 0 ? gpu_us : 0;
    L.r_copy_us += copy_us;
    pimpl->pair_cpu_us  += cpu_us;
    pimpl->pair_dev_us  += gpu_us > 0 ? gpu_us : 0;
    pimpl->pair_copy_us += copy_us;
}

void llama_expert_cache::note_cpu_side(int il, bool generation, int64_t n_sel, int64_t n_cpu) {
    if (il < 0 || il >= (int) pimpl->layers.size() || !pimpl->layers[il].ok) {
        return;
    }
    auto & L = pimpl->layers[il];
    if (generation) {
        (n_cpu == 0 ? L.r_cpu_skips : L.r_cpu_runs)++;
    } else {
        L.r_pp_sel += n_sel;
        L.r_pp_cpu += n_cpu;
    }
}

void llama_expert_cache::set_breakdown(const ggml_backend_sched_breakdown & bd, int64_t wall_us) {
    pimpl->bd = bd;
    pimpl->bd_wall_us = wall_us;
}

void llama_expert_cache::timed_begin() {
    pimpl->pair_cpu_us = pimpl->pair_dev_us = pimpl->pair_copy_us = 0;
}

void llama_expert_cache::set_token_wall(int64_t wall_us) {
    pimpl->tok_wall_us = wall_us;
}

const llama_expert_cache_layer * llama_expert_cache::stage_layer(int il, int64_t n_tokens) const {
    const auto & P = *pimpl;
    if (!P.sbuf || il < 0 || il >= (int) P.layers.size() || !P.layers[il].ok || !P.stage_wanted(n_tokens)) {
        return nullptr;
    }
    const auto & L = P.layers[il];
    // a layer with every expert cached reads the banks only (the prompt's old path takes it, nothing to upload)
    if (L.g.full || L.g.stage.empty()) {
        return nullptr;
    }
    return &L.g;
}

bool   llama_expert_cache::stage_wanted(int64_t n_tokens) const { return pimpl->stage_wanted(n_tokens); }
size_t llama_expert_cache::stage_need() const { return pimpl->stage_need(); }
size_t llama_expert_cache::stage_bytes() const { return pimpl->stage_bytes(); }
bool   llama_expert_cache::stage_alloc() { return pimpl->stage_alloc(); }
void   llama_expert_cache::stage_free() { pimpl->stage_free(); }
void   llama_expert_cache::stage_begin(const std::vector<int> & order) { pimpl->stage_begin(order); }
void   llama_expert_cache::stage_split(ggml_backend_t backend, ggml_cgraph * graph) { pimpl->stage_split(backend, graph); }

int64_t llama_expert_cache::copy_experts(ggml_backend_t backend, const ggml_tensor * w, ggml_tensor * dst, int64_t e, int64_t last) {
    if (pimpl->released || backend != pimpl->dev_backend) {
        return 0;
    }
    const auto it = pimpl->by_tensor.find(w);
    if (it == pimpl->by_tensor.end()) {
        return 0;
    }
    const auto & L = pimpl->layers[it->second.first];
    const int ip = it->second.second;
    // by the device tables (what the graph's ids were made from), not by the host's slot assignment
    if (L.k == 0 || e < 0 || e >= L.n_expert || L.h_slot_neg[e] < 0) {
        return 0;
    }
    int64_t n = 1;
    while (e + n <= last && L.h_slot_neg[e + n] == L.h_slot_neg[e] + n) {
        n++;
    }
    ggml_tensor src_v = ec_slots_view(L.bank[ip], L.h_slot_neg[e], n);
    ggml_tensor dst_v = ec_slots_view(dst, e, n);
    ggml_backend_tensor_copy_async(backend, backend, &src_v, &dst_v);
    return n;
}

std::vector<int> llama_expert_cache::cached(int il) const {
    std::vector<int> res;
    if (il < 0 || il >= (int) pimpl->layers.size() || !pimpl->layers[il].ok) {
        return res;
    }
    const auto & L = pimpl->layers[il];
    for (int e = 0; e < L.n_expert; ++e) {
        if (L.expert_slot[e] >= 0) {
            res.push_back(e);
        }
    }
    return res;
}

void llama_expert_cache::report(int slot, int task) {
    auto & P = *pimpl;
    if (P.cached_il.empty() || (P.r_tokens == 0 && P.r_pp_old == 0 && P.r_pp_mixed == 0 && P.r_pp_staged == 0 && P.r_resizes == 0)) {
        return;
    }
    P.read_counts(); // the window still open
    // the helper's counts (the stream path), with the helper idle
    P.stream_wait();
    for (int il : P.cached_il) {
        if ((size_t) il < P.h_runs.size()) {
            auto & L = P.layers[il];
            L.r_cpu_runs  += P.h_runs[il];
            L.r_cpu_skips += P.h_skips[il];
            L.r_helper_us += P.h_us[il];
            P.h_runs[il] = P.h_skips[il] = 0;
            P.h_us[il] = 0.0;
        }
    }
    uint64_t tot = 0, hit = 0, sw = 0, swb = 0, runs = 0, skips = 0, pp_sel = 0, pp_cpu = 0;
    double helper_us = 0;
    double cpu = 0, gpu = 0, cpy = 0;
    uint64_t timed = 0;
    for (int il : P.cached_il) {
        auto & L = P.layers[il];
        const uint64_t lt = L.r_total + L.win_total, lh = L.r_hit + L.win_hit;
        tot += lt; hit += lh; sw += L.r_swaps; swb += L.r_swap_bytes;
        runs += L.r_cpu_runs; skips += L.r_cpu_skips; pp_sel += L.r_pp_sel; pp_cpu += L.r_pp_cpu; helper_us += L.r_helper_us;
        if (L.r_timed > 0) {
            cpu += L.r_cpu_us / L.r_timed; gpu += L.r_gpu_us / L.r_timed; cpy += L.r_copy_us / L.r_timed;
            timed = std::max(timed, L.r_timed);
        }
        const uint64_t ls = L.r_cpu_runs + L.r_cpu_skips;
        LLAMA_LOG_INFO("expert_cache: slot %d, task %d: layer %d: %d slots, hit %.1f%% of %llu, %llu swaps (%.1f MiB), CPU side %s%s\n",
            slot, task, il, L.k, lt ? 100.0*lh/lt : 0.0, (unsigned long long) lt, (unsigned long long) L.r_swaps, L.r_swap_bytes / 1048576.0,
            L.g.full ? "none (every expert cached)" : ls ? format("skipped in %.0f%% of the tokens", 100.0*L.r_cpu_skips/ls).c_str() : "-",
            L.r_timed ? format(", per token: CPU %.3f ms, device %.3f ms, readback %.3f ms (%llu timed)", L.r_cpu_us / L.r_timed / 1000.0,
                L.r_gpu_us / L.r_timed / 1000.0, L.r_copy_us / L.r_timed / 1000.0, (unsigned long long) L.r_timed).c_str() : "");
        L.r_total = L.r_hit = L.r_swaps = L.r_swap_bytes = L.r_timed = L.r_timed_skips = 0;
        L.r_cpu_us = L.r_gpu_us = L.r_copy_us = 0;
        L.r_cpu_runs = L.r_cpu_skips = L.r_pp_sel = L.r_pp_cpu = 0;
        L.r_helper_us = 0;
        L.t_total += L.win_total; L.t_hit += L.win_hit;
        L.win_total = L.win_hit = 0; // the open window's counts stay in win_sel for its decay, its hit share is reported here
    }
    // the prompt: the tokens of its large batches on the old path (op offload) and of the batches on the mixed path
    std::string pp;
    if (P.r_pp_staged > 0) {
        // each uncached expert once per staged ubatch: a prompt in one ubatch uploads it once (docs/DECISIONS.md 77)
        pp = format("%llu tokens staged in %llu ubatches (the cached experts from the banks, each uncached one uploaded once per "
            "ubatch: %.0f MiB = %.2f x the uncached experts' %.0f MiB, %llu layer uploads, no id readback)",
            (unsigned long long) P.r_pp_staged, (unsigned long long) P.r_st_ubatches, P.r_st_bytes / 1048576.0,
            P.r_st_once ? (double) P.r_st_bytes / P.r_st_once : 0.0, P.r_st_once / 1048576.0, (unsigned long long) P.r_st_layers);
    }
    if (P.r_pp_old > 0) {
        pp += pp.empty() ? "" : ", ";
        pp += format("%llu tokens on the old path (op offload; %s)", (unsigned long long) P.r_pp_old,
            P.params.prompt_banks ? "the cached experts read from the banks, the others uploaded" : "the cached experts copied into the upload");
    }
    if (P.r_pp_mixed > 0) {
        pp += format("%s%llu tokens on the mixed path (%s)%s", pp.empty() ? "" : ", ", (unsigned long long) P.r_pp_mixed,
            P.prefill_on ? "the expected hit" : "batches of up to 31 tokens",
            pp_sel ? format(", hit %.1f%% of %llu selections", 100.0*(pp_sel - pp_cpu)/pp_sel, (unsigned long long) pp_sel).c_str() : "");
    }
    if (pp.empty()) {
        pp = "none";
    }
    const bool stream = P.stream_ok && !P.h_failed;
    LLAMA_LOG_INFO("expert_cache: slot %d, task %d: summary: %llu tokens in %llu windows, hit %.1f%% of %llu selections, %llu swaps (%.1f MiB), "
        "cache %.0f MiB; generation on the %s path%s, the CPU side skipped in %.1f%% of the mixed layer tokens (%llu of %llu)%s; prompt: %s "
        "(the mixed path above an expected hit of %.0f%%: %s, now %.1f%%)\n", slot, task,
        (unsigned long long) P.r_tokens, (unsigned long long) P.r_windows, tot ? 100.0*hit/tot : 0.0, (unsigned long long) tot,
        (unsigned long long) sw, swb / 1048576.0, P.bytes() / 1048576.0, stream ? "stream" : "split",
        stream ? "" : format(" (%s)", P.h_failed ? "the stream path failed" : P.stream_why.c_str()).c_str(),
        runs + skips ? 100.0*skips/(runs + skips) : 0.0, (unsigned long long) skips, (unsigned long long) (runs + skips),
        helper_us > 0 && P.r_tokens > 0 ? format(", the helper %.2f ms per token on the CPU", helper_us / 1000.0 / P.r_tokens).c_str() : "",
        pp.c_str(), 100.0*P.params.prefill_min_hit, P.params.prefill ? "on" : "off (LLAMA_EXPERT_CACHE_PREFILL)", 100.0*P.exp_hit);
    if (P.r_resizes > 0 || P.params.reserve_bytes > 0) {
        LLAMA_LOG_INFO("expert_cache: slot %d, task %d: resizes: %llu in %.1f ms, %.0f MiB uploaded; %.0f MiB left free for other users of "
            "the device (LLAMA_EXPERT_CACHE_RESERVE_MIB)\n", slot, task, (unsigned long long) P.r_resizes, P.r_resize_us / 1000.0,
            P.r_resize_up / 1048576.0, P.params.reserve_bytes / 1048576.0);
    }
    P.r_resizes = 0;
    P.r_resize_us = 0;
    P.r_resize_up = 0;
    if (timed) {
        // the timed token (each split on its own, synchronously): where its time goes
        const auto & bd = P.bd;
        const double wall = P.bd_wall_us / 1000.0;
        const double pairs = (P.pair_cpu_us + P.pair_dev_us + P.pair_copy_us) / 1000.0;
        const double other = (bd.dev_us + bd.dev_copy_us + bd.cpu_us + bd.cpu_copy_us) / 1000.0;
        LLAMA_LOG_INFO("expert_cache: slot %d, task %d: a token, every split on its own: %.2f ms = the MoE pairs %.2f ms (CPU %.2f, device %.2f, "
            "readback %.2f) + the device splits outside the pairs %.2f ms in %d splits (attention, the rest of the layers, the sums; %.3f ms "
            "per split) + their input copies %.2f ms + CPU splits outside the pairs %.2f ms in %d + the rest %.2f ms (the host side between "
            "the splits); %d splits, %d pairs; an overlapped token: %.2f ms\n", slot, task, wall, pairs, P.pair_cpu_us / 1000.0,
            P.pair_dev_us / 1000.0, P.pair_copy_us / 1000.0, bd.dev_us / 1000.0, bd.n_dev, bd.n_dev ? bd.dev_us / 1000.0 / bd.n_dev : 0.0,
            bd.dev_copy_us / 1000.0, (bd.cpu_us + bd.cpu_copy_us) / 1000.0, bd.n_cpu, std::max(0.0, wall - pairs - other), P.g_splits,
            P.g_pairs, P.tok_wall_us / 1000.0);
    }
    P.r_tokens = P.r_windows = 0;
    P.r_pp_old = P.r_pp_mixed = P.r_pp_staged = 0;
    P.r_st_ubatches = P.r_st_layers = 0;
    P.r_st_bytes = P.r_st_once = 0;
    P.timing_next = true; // the first generated token of the next request
    P.pair_cpu_us = P.pair_dev_us = P.pair_copy_us = 0;
}

void llama_expert_cache::save(const char * why) {
    pimpl->save(why);
}

std::string llama_expert_cache::state() const {
    const auto & P = *pimpl;
    int slots = 0;
    for (int il : P.cached_il) {
        slots += P.layers[il].k;
    }
    return format("expert cache %.0f MiB (%d slots of %zu layers)%s", P.bytes() / 1048576.0, slots, P.cached_il.size(),
        P.released ? ", released" : "");
}
