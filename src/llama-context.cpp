#include "llama-context.h"

#include "ggml.h"
#include "llama-arch.h"
#include "llama-graph.h"
#include "llama-impl.h"
#include "llama-batch.h"
#include "llama-io.h"
#include "llama-memory.h"
#include "llama-mmap.h"
#include "llama-model.h"
#include "llama-kv-cache.h"
#include "llama-kv-cache-iswa.h"
#include "llama-kv-cache-dsa.h"
#include "llama-kv-cache-dsa-iswa.h"
#include "llama-memory-hybrid.h"
#include "llama-memory-hybrid-idx.h"
#include "llama-memory-hybrid-iswa.h"
#include "llama-memory-recurrent.h"
#include "llama-moe-cache.h"
#include "llama-ext.h"
#include "llama-park-state.h"
#include "llama-sampler.h"
#include "llama.h"

#if defined(__linux__)
#include <dirent.h>
#include <sched.h>
#include <sys/resource.h>
#include <unistd.h>
#endif

#ifdef _WIN32
#include <io.h>
#include <process.h>
#include <sys/stat.h>
#else
#include <unistd.h>
#endif
#include <fcntl.h>

#include <cctype>
#include <cerrno>
#include <chrono>
#include <map>
#include <set>

#include <algorithm>
#include <cinttypes>
#include <typeinfo>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <unordered_map>

//
// llama_context
//

// the wall clock of the MoE expert trace lines (docs/DECISIONS.md 70)
static int64_t moe_trace_now_ms() {
    return (int64_t) std::chrono::duration_cast<std::chrono::milliseconds>(
        std::chrono::system_clock::now().time_since_epoch()).count();
}

// the model identity of the MoE trace and the expert cache statistics: the same id after a reload (docs/DECISIONS.md 70, 72)
static llama_moe_trace_model llama_moe_model_ident(const llama_model & model) {
    llama_moe_trace_model m;
    char buf[256];
    m.name = llama_model_meta_val_str(&model, "general.name", buf, sizeof(buf)) >= 0 ? buf : "";
    m.arch = llm_arch_name(model.arch);
    llama_model_desc(&model, buf, sizeof(buf));
    m.desc   = buf;
    m.params = model.n_elements();
    m.bytes  = model.size();
    m.make_id();
    return m;
}

// check that each folded weight in the graph gets its Hadamard transform, and each latent lookup gets the inverse
// without this check, an arch that skips the transform helpers loads and computes wrong results
static void llama_verify_hadamard_graph(
        ggml_cgraph * gf,
        const llama_hadamard_rotations & rotations,
        const llama_hadamard_rotations & inverses,
        const llama_moe_cache * moe_cache) {
    // the MoE cache gives the matmul a copy of the expert weights, so the copy also needs the transform of its source
    llama_hadamard_rotations forward = rotations;
    for (const auto & [w, t] : rotations) {
        if (const ggml_tensor * cached = moe_cache ? moe_cache->get_experts(w) : nullptr) {
            forward.emplace(cached, t);
        }
    }

    auto unwrap = [](const ggml_tensor * t) {
        while (t && (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW)) {
            t = t->src[0];
        }
        return t;
    };

    std::map<const ggml_tensor *, bool> lookups; // get_rows results of latent tables

    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        const ggml_tensor * node = ggml_graph_node(gf, i);

        if (node->op == GGML_OP_GET_ROWS && inverses.count(node->src[0])) {
            lookups.emplace(node, false);
            continue;
        }

        if (node->op != GGML_OP_MUL_MAT && node->op != GGML_OP_MUL_MAT_ID) {
            continue;
        }

        if (node->op == GGML_OP_MUL_MAT && ((const int32_t *) node->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD) {
            const auto lk = lookups.find(unwrap(node->src[1]));
            if (lk != lookups.end()) {
                lk->second = true;
            }
            continue;
        }

        const auto it = forward.find(node->src[0]);
        if (it == forward.end()) {
            if (inverses.count(node->src[0])) {
                throw std::runtime_error(format(
                    "Hadamard-latent table '%s' is used as a head without a forward transform", node->src[0]->name));
            }
            continue;
        }
        const ggml_tensor * src = unwrap(node->src[1]);
        const bool transformed = src && src->op == GGML_OP_MUL_MAT &&
            ((const int32_t *) src->op_params)[1] == GGML_HINT_SRC0_IS_HADAMARD &&
            src->src[0] == it->second.rot;
        if (!transformed) {
            throw std::runtime_error(format(
                "Hadamard-folded weight '%s' is consumed without its activation transform; "
                "this graph's matmul path does not support prism.hadamard folding",
                node->src[0]->name));
        }
    }

    for (const auto & [node, ok] : lookups) {
        if (!ok) {
            for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
                const ggml_tensor * n2 = ggml_graph_node(gf, i);
                for (int s = 0; s < GGML_MAX_SRC && n2->src[s]; ++s) {
                    if (unwrap(n2->src[s]) == node) {
                        LLAMA_LOG_WARN("%s: latent lookup '%s' consumed by op=%s name='%s' src%d hint=%d\n",
                                __func__, node->name, ggml_op_name(n2->op), n2->name, s,
                                ((const int32_t *) n2->op_params)[1]);
                    }
                }
            }
            throw std::runtime_error(format(
                "Hadamard-latent table '%s' is read without the inverse transform",
                node->src[0]->name));
        }
    }
}

static llm_graph_type ctx_type_to_graph_type(llama_context_type ctx_type) {
    switch (ctx_type) {
        case LLAMA_CONTEXT_TYPE_DEFAULT: return LLM_GRAPH_TYPE_DEFAULT;
        case LLAMA_CONTEXT_TYPE_MTP    : return LLM_GRAPH_TYPE_DECODER_MTP;
    }
    throw std::runtime_error("Unsupported ctx type");
}

struct llm_fused_op_probe {
    llm_fused_op op;
    const char * name;
    uint32_t n_tokens_per_seq;
};

static const llm_fused_op_probe llm_fused_op_flash_attn_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN,
    /*.name             =*/ "Flash Attention",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_flash_attn_kv_rows_probe = {
    /*.op               =*/ LLM_FUSED_OP_FLASH_ATTN_KV_ROWS,
    /*.name             =*/ "Flash Attention over K/V rows",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ar_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_AR,
    /*.name             =*/ "fused Gated Delta Net (autoregressive)",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_gdn_ch_probe = {
    /*.op               =*/ LLM_FUSED_OP_GDN_CH,
    /*.name             =*/ "fused Gated Delta Net (chunked)",
    /*.n_tokens_per_seq =*/ 16,
};

static const llm_fused_op_probe llm_fused_op_lid_probe = {
    /*.op               =*/ LLM_FUSED_OP_LIGHTNING_INDEXER,
    /*.name             =*/ "Lightning Indexer",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_pre_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_PRE,
    /*.name             =*/ "fused DeepSeek V4 HC pre",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_comb_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_COMB,
    /*.name             =*/ "fused DeepSeek V4 HC comb",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_dsv4_hc_post_probe = {
    /*.op               =*/ LLM_FUSED_OP_DSV4_HC_POST,
    /*.name             =*/ "fused DeepSeek V4 HC post",
    /*.n_tokens_per_seq =*/ 1,
};

static const llm_fused_op_probe llm_fused_op_top_k_mask_probe = {
    /*.op               =*/ LLM_FUSED_OP_TOP_K_MASK,
    /*.name             =*/ "fused top-k mask",
    /*.n_tokens_per_seq =*/ 1,
};

// the parts of the memory for the dynamic KV and the zones: the K/V that is resized (a plain cache, the non-SWA part of an
// iswa cache, the attention part of a hybrid memory) and the parts with a fixed size next to it (SWA K/V, recurrent state)
struct zones_mem_parts {
    llama_kv_cache * kv = nullptr;
    std::vector<std::pair<const char *, llama_memory_i *>> fixed;
};

static bool strcasecmp_ascii(const char * a, const char * b) {
    for (; *a && *b; ++a, ++b) {
        if (std::tolower((unsigned char) *a) != std::tolower((unsigned char) *b)) {
            return false;
        }
    }
    return *a == *b;
}

// the kernel's free VRAM of the card (amdgpu sysfs), below
static bool zones_sysfs_free(size_t total, size_t & free_out);

static zones_mem_parts zones_parts(llama_memory_i * mem) {
    zones_mem_parts res;
    if (auto * kv = dynamic_cast<llama_kv_cache *>(mem)) {
        res.kv = kv;
    } else if (auto * iswa = dynamic_cast<llama_kv_cache_iswa *>(mem)) {
        res.kv = iswa->get_base();
        res.fixed.push_back({ "SWA KV", iswa->get_swa() });
    } else if (dynamic_cast<llama_memory_hybrid_idx *>(mem)) {
        // the indexer cache has one entry per cell: not resized
    } else if (auto * hyb = dynamic_cast<llama_memory_hybrid *>(mem)) {
        res.kv = hyb->get_mem_attn();
        res.fixed.push_back({ "recurrent state", hyb->get_mem_recr() });
    } else if (auto * hi = dynamic_cast<llama_memory_hybrid_iswa *>(mem)) {
        res.kv = hi->get_mem_attn()->get_base();
        res.fixed.push_back({ "SWA KV", hi->get_mem_attn()->get_swa() });
        res.fixed.push_back({ "recurrent state", hi->get_mem_recr() });
    }
    return res;
}

// the bytes of a memory (part) in device buffers
static size_t zones_dev_bytes(const llama_memory_i * mem) {
    size_t res = 0;
    for (const auto & [buft, size] : mem->memory_breakdown()) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(buft)) {
            res += size;
        }
    }
    return res;
}

// dual-buffer fork (docs/DECISIONS.md 64): the buffers made inside a scope belong to its owner (the list of what a park leaves)
struct llama_owner_scope {
    const char * prev;
    explicit llama_owner_scope(const char * owner) : prev(ggml_backend_buffer_owner_scope(owner)) {}
    ~llama_owner_scope() { ggml_backend_buffer_owner_scope(prev); }
};

static const char * llama_ctx_owner(llama_context_type t) {
    return t == LLAMA_CONTEXT_TYPE_MTP ? "MTP context" : "context";
}

llama_context::llama_context(
        const llama_model & model,
              llama_context_params params) :
    model(model),
    cvec(std::make_unique<llama_adapter_cvec>()),
    loras(std::make_unique<llama_adapter_loras>()),
    // MTP uses the embd input for the hidden state
    balloc(std::make_unique<llama_batch_allocr>(model.hparams.n_pos_per_embd(),
                llm_arch_supports_mixed_batch(model.arch) && params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT)) {
    // TODO warning when creating llama_context with awkward ctx size that is not a power of 2,
    //     may need to be backend-dependent
    LLAMA_LOG_INFO("%s: constructing llama_context\n", __func__);

    llama_owner_scope owner_scope(llama_ctx_owner(params.ctx_type));

    t_start_us = model.t_start_us;
    t_load_us  = model.t_load_us;

    if (const char * env = getenv("LLAMA_FLEX_TEST")) {
        const std::string spec = env;
        for (size_t pos = 0; pos < spec.size(); ) {
            size_t end = spec.find(',', pos);
            if (end == std::string::npos) {
                end = spec.size();
            }
            const std::string item = spec.substr(pos, end - pos);
            pos = end + 1;
            unsigned long long at = 0;
            char op[8] = {};
            int layer = -1;
            // "<tokens>:<take|put>" moves the next layer in the band order, "<tokens>:<take|put>:<layer>" a given one
            const int n_read = sscanf(item.c_str(), "%llu:%7[a-z]:%d", &at, op, &layer);
            if (n_read >= 2 && (strcmp(op, "take") == 0 || strcmp(op, "put") == 0)) {
                flex_test.push_back({ (uint64_t) at, strcmp(op, "put") == 0, layer, false });
            } else {
                LLAMA_LOG_WARN("%s: LLAMA_FLEX_TEST: ignoring '%s'\n", __func__, item.c_str());
            }
        }
        const char * env_res = getenv("LLAMA_FLEX_TEST_RESERVE");
        flex_test_reserve = env_res && atoi(env_res) != 0;
        const char * env_kv = getenv("LLAMA_FLEX_TEST_KV");
        flex_test_kv = !env_kv || atoi(env_kv) != 0;
        const char * env_host = getenv("LLAMA_FLEX_TEST_HOST");
        flex_use_host = !env_host || atoi(env_host) != 0;
        const char * env_file = getenv("LLAMA_FLEX_TEST_FILE");
        flex_test_file = env_file && atoi(env_file) != 0;
        const char * env_legacy = getenv("LLAMA_FLEX_TEST_COPY_LEGACY");
        flex_test_copy_legacy = env_legacy && atoi(env_legacy) != 0;
    }
    // op timing (docs/DECISIONS.md 77): LLAMA_OP_PROFILE=gen,prompt (or 1: both): the first generated token and the first
    // large prompt batch of each request, every op timed on the device; LLAMA_OP_PROFILE_SKIP=N leaves out the first N
    if (const char * env = getenv("LLAMA_OP_PROFILE")) {
        const std::string v = env;
        op_prof_gen    = v == "1" || v.find("gen") != std::string::npos;
        op_prof_prompt = v == "1" || v.find("prompt") != std::string::npos;
        op_prof_gen_next    = op_prof_gen;
        op_prof_prompt_next = op_prof_prompt;
        if (const char * sk = getenv("LLAMA_OP_PROFILE_SKIP")) {
            op_prof_skip = std::max(0, atoi(sk));
        }
    }
    // the split profile of the first single-token graphs after the load and after each unpark (a parkable model only)
    if (const char * env = getenv("LLAMA_PARK_PROFILE")) {
        park_profile_n = std::max(0, atoi(env));
    }
    // the generation window of the state check (LLAMA_PARK_WATCH graphs, 0: off)
    if (const char * env = getenv("LLAMA_PARK_WATCH")) {
        park_watch_n = std::max(0, atoi(env));
    }
    if (model.park_available()) {
        park_profile_left = park_profile_n;
        park_profile_tag  = "after the load: ";
        park_watch_phase  = park_watch_n > 0 ? 1 : 0;
        park_watch_ref    = true;
        park_watch_tag    = "after the load";
    }

    const auto & hparams = model.hparams;

    cparams.n_seq_max = std::max(1u, params.n_seq_max);
    if (cparams.n_seq_max > LLAMA_MAX_SEQ) {
        throw std::runtime_error("n_seq_max must be <= " + std::to_string(LLAMA_MAX_SEQ));
    }

    cparams.n_rs_seq = params.n_rs_seq;
    if (cparams.n_rs_seq > 0 && (!llm_arch_supports_rs_rollback(model.arch) || !hparams.causal_attn)) {
        LLAMA_LOG_DEBUG("%s: n_rs_seq=%u requested but model does not support recurrent partial rollback; clamping to 0\n",
                        __func__, cparams.n_rs_seq);
        cparams.n_rs_seq = 0;
    }

    cparams.n_threads               = params.n_threads;
    cparams.n_threads_batch         = params.n_threads_batch;
    cparams.yarn_ext_factor         = params.yarn_ext_factor  >= 0.0f ? params.yarn_ext_factor  : hparams.yarn_ext_factor;
    cparams.yarn_attn_factor        = params.yarn_attn_factor >= 0.0f ? params.yarn_attn_factor : hparams.yarn_attn_factor;
    cparams.yarn_beta_fast          = params.yarn_beta_fast   >= 0.0f ? params.yarn_beta_fast   : hparams.yarn_beta_fast;
    cparams.yarn_beta_slow          = params.yarn_beta_slow   >= 0.0f ? params.yarn_beta_slow   : hparams.yarn_beta_slow;
    cparams.embeddings              = params.embeddings;
    cparams.embeddings_nextn        = false;
    cparams.embeddings_nextn_masked = false;
    cparams.offload_kqv             = params.offload_kqv;
    cparams.no_perf                 = params.no_perf;
    cparams.warmup                  = false;

    // +1: id n_layer() taps the output of the last layer ("input" of the head)
    cparams.embeddings_layer_inp.resize(hparams.n_layer() + 1, false);
    cparams.embeddings_layer_inp_dev = false;
    embd_layer_inp.resize(hparams.n_layer() + 1);

    cparams.ctx_type          = params.ctx_type;
    cparams.rope_scaling_type = params.rope_scaling_type;
    cparams.pooling_type      = params.pooling_type;

    cparams.n_ctx            = params.n_ctx           == 0    ? hparams.n_ctx_train           : params.n_ctx;
    cparams.rope_freq_base   = params.rope_freq_base  == 0.0f ? hparams.rope_freq_base_train  : params.rope_freq_base;
    cparams.rope_freq_scale  = params.rope_freq_scale == 0.0f ? hparams.rope_freq_scale_train : params.rope_freq_scale;

    cparams.n_ctx_orig_yarn  = params.yarn_orig_ctx    != 0 ? params.yarn_orig_ctx    :
                               hparams.n_ctx_orig_yarn != 0 ? hparams.n_ctx_orig_yarn :
                                                              hparams.n_ctx_train;

    cparams.cb_eval           = params.cb_eval;
    cparams.cb_eval_user_data = params.cb_eval_user_data;

    // the MoE expert usage counters (docs/DECISIONS.md 68): the main context of a MoE model only; the callback asks for the
    // router's choice of every layer and hands everything else to the caller's callback
    if (const char * env = getenv("LLAMA_MOE_STATS")) {
        if (atoi(env) != 0 && hparams.n_expert > 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
            moe_stats_on      = true;
            for (auto & c : moe_stats_cur) {
                c.resize((int) hparams.n_layer(), (int) hparams.n_expert);
            }
            for (auto & c : moe_stats_run) {
                c.resize((int) hparams.n_layer(), (int) hparams.n_expert);
            }
            LLAMA_LOG_INFO("%s: moe_stats: counting the router's expert choices (%u layers, %u experts, %u used per token); "
                "the eval callback syncs after every MoE layer, the speed is not the usual one\n",
                __func__, hparams.n_layer(), hparams.n_expert, hparams.n_expert_used_max());
        }
    }
    // the MoE expert trace (docs/DECISIONS.md 70): the same callback, the raw counts to a file (JSON lines)
    if (const char * env = getenv("LLAMA_MOE_TRACE")) {
        if (env[0] != '\0' && strcmp(env, "0") != 0 && hparams.n_expert > 0 && cparams.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT &&
                !model.no_alloc()) { // not the fit probes
            moe_trace_open(env);
        }
    }
    if (moe_stats_on || moe_trace_fd >= 0) {
        moe_stats_user_cb = cparams.cb_eval;
        moe_stats_user_ud = cparams.cb_eval_user_data;
        cparams.cb_eval           = moe_stats_cb;
        cparams.cb_eval_user_data = this;
    }

    cparams.ctx_other = nullptr;

    // TODO: more generic
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        if (params.ctx_other == nullptr) {
            // TODO: change from runtime_error to llama_exception to avoid printing error message
            throw std::runtime_error("Gemma4Assistant requires ctx_other to be set (this warning is normal during memory fitting)");
        }

        cparams.ctx_other = params.ctx_other;
    }

    if (model.arch == LLM_ARCH_EAGLE3 || model.arch == LLM_ARCH_DFLASH) {
        if (model.tok_embd == nullptr || model.output == nullptr) {
            if (params.ctx_other == nullptr) {
                throw std::runtime_error(model.arch_name() + " requires ctx_other to be set (this warning is normal during memory fitting)");
            }
            cparams.ctx_other = params.ctx_other;
        } else if (model.arch == LLM_ARCH_DFLASH) {
            // used to read the target's layer input device buffer
            cparams.ctx_other = params.ctx_other;
        }
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED) {
        cparams.rope_scaling_type = hparams.rope_scaling_type_train;
    }

    if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_NONE) {
        cparams.rope_freq_scale = 1.0f; // never scale if scaling type is none
    }

    if (cparams.yarn_ext_factor < 0.0f) { // negative indicates 'not set'
        cparams.yarn_ext_factor = cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN ? 1.0f : 0.0f;
    }

    if (cparams.yarn_ext_factor != 0) {
        static auto get_mscale = [](float scale, float mscale) {
            return scale <= 1.0f ? 1.0f : (0.1f * mscale * logf(scale) + 1.0f);
        };

        const float factor = 1.0f / cparams.rope_freq_scale;

        // ref: https://github.com/huggingface/transformers/blob/6d00f6b0a5679c36510f203e4226e36f517c3032/src/transformers/modeling_rope_utils.py#L336-L348
        if (hparams.rope_yarn_log_mul != 0.0f) {
            // note: here we assume `mscale == 1.0f`
            // TODO: start reading the actual value of mscale and handle the case where it is not 1.0f
                  float mscale          = 1.0f;
            const float mscale_all_dims = hparams.rope_yarn_log_mul;

            // [TAG_DEEPSEEK2_YARN_LOG_MUL_FIX]
            // special-case DEEPSEEK v2:
            // https://huggingface.co/deepseek-ai/DeepSeek-V2-Lite-Chat/blob/main/config.json#L42-L43
            if (model.arch == LLM_ARCH_DEEPSEEK2 && mscale_all_dims != 1.0f) {
                mscale = mscale_all_dims;
            }

            cparams.yarn_attn_factor = get_mscale(factor, mscale) / get_mscale(factor, mscale_all_dims);

            LLAMA_LOG_WARN("%s: setting new yarn_attn_factor = %.4f (mscale == %.1f, mscale_all_dim = %.1f)\n",
                    __func__, cparams.yarn_attn_factor, mscale, mscale_all_dims);
        } else {
            cparams.yarn_attn_factor = get_mscale(factor, 1.0f);
        }

        // when YARN is applied with yarn_ext_factor != 0.0f, we need to cancel this factor:
        // https://github.com/ggml-org/llama.cpp/blob/a81a569577cc38b32558958b048228150be63eae/ggml/src/ggml-cpu/ops.cpp#L5541-L5544
        //
        // ref: https://github.com/ggml-org/llama.cpp/discussions/7416
        //      https://github.com/ggml-org/llama.cpp/pull/17945
        cparams.yarn_attn_factor *= 1.0f / (1.0f + 0.1f * logf(factor));
    }

    cparams.yarn_attn_factor *= hparams.rope_attn_factor;

    if (cparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
        if (hparams.pooling_type == LLAMA_POOLING_TYPE_UNSPECIFIED) {
            cparams.pooling_type = LLAMA_POOLING_TYPE_NONE;
        } else {
            cparams.pooling_type = hparams.pooling_type;
        }
    }

    if (params.attention_type == LLAMA_ATTENTION_TYPE_UNSPECIFIED) {
        cparams.causal_attn = hparams.causal_attn;
    } else {
        cparams.causal_attn = params.attention_type == LLAMA_ATTENTION_TYPE_CAUSAL;
    }

    cparams.flash_attn = params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cparams.auto_fa    = params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO;

    // the KV cache is shared with ctx_other, so follow its flash attention setting instead of resolving it here:
    // the probe disables it when the layers and the shared KV are on different devices, which breaks a quantized V cache
    if (model.arch == LLM_ARCH_GEMMA4_ASSISTANT) {
        const bool flash_attn_other = cparams.ctx_other->get_cparams().flash_attn;
        if (!cparams.auto_fa && cparams.flash_attn != flash_attn_other) {
            LLAMA_LOG_WARN("%s: flash_attn = %d does not match the context the KV cache is shared with, using %d\n",
                    __func__, cparams.flash_attn, flash_attn_other);
        }
        cparams.flash_attn = flash_attn_other;
        cparams.auto_fa    = false;
    }

    cparams.fused_gdn_ar = true;
    cparams.fused_gdn_ch = true;
    cparams.auto_fgdn    = false;

    cparams.fused_lid = true;
    cparams.auto_flid = false;

    cparams.fused_dsv4_hc_pre  = true;
    cparams.fused_dsv4_hc_comb = true;
    cparams.fused_dsv4_hc_post = true;
    cparams.auto_fhc           = true;

    // only the indexer models build this mask, skip the probe for the others
    cparams.fused_top_k_mask = true;
    cparams.auto_ftkm        = hparams.indexer_top_k > 0;

    // with causal attention, the batch size is limited by the context size
    cparams.n_batch = cparams.causal_attn ? std::min(cparams.n_ctx, params.n_batch) : params.n_batch;

    cparams.n_ubatch = std::min(cparams.n_batch, params.n_ubatch == 0 ? params.n_batch : params.n_ubatch);

    cparams.n_outputs_max = params.n_outputs_max == 0 || llama_model_has_encoder(&model) ? cparams.n_batch : params.n_outputs_max;
    cparams.n_outputs_max_per_seq = params.n_outputs_max_per_seq == 0 ?
            cparams.n_outputs_max : std::min(params.n_outputs_max_per_seq, cparams.n_outputs_max);

    // Initialize backend samplers here so they are part of the sampling graph
    // before the reserve passes run later in this function. This avoids a later
    // re-reserve when graph nodes change.
    if (params.samplers != nullptr && params.n_samplers > 0) {
        for (size_t i = 0; i < params.n_samplers; ++i) {
            const auto & config = params.samplers[i];

            if (llama_sampler_chain_get(config.sampler, -1) == nullptr) {
                throw std::runtime_error("the backend samplers must be of type llama_sampler_chain");
            }

            if (set_sampler(config.seq_id, config.sampler)) {
                const int n_samplers = llama_sampler_chain_n(config.sampler);

                LLAMA_LOG_INFO("%s: setting backend sampler for seq_id %d (n = %d)\n", __func__, config.seq_id, n_samplers);
            }
        }
    }

    cparams.op_offload     = params.op_offload;
    cparams.kv_unified     = params.kv_unified;
    cparams.moe_cache_size = params.moe_cache_size;

    // resolved after flash attention, see resolve_fused_ops()
    {
        cparams.fused_kv_rows = false;

        const char * LLAMA_KV_ROWS_DISABLE = getenv("LLAMA_KV_ROWS_DISABLE");
        if (!LLAMA_KV_ROWS_DISABLE) {
            cparams.auto_fkvr = cparams.kv_unified;
        } else {
            LLAMA_LOG_INFO("%s: LLAMA_KV_ROWS_DISABLE set, disabling kv_rows\n", __func__);
            cparams.auto_fkvr = false;
        }
    }

    // initialized later
    cparams.pipeline_parallel = false;
    cparams.training = false;

    {
        const char * LLAMA_GRAPH_REUSE_DISABLE = getenv("LLAMA_GRAPH_REUSE_DISABLE");
        graph_reuse_disable = LLAMA_GRAPH_REUSE_DISABLE ? (atoi(LLAMA_GRAPH_REUSE_DISABLE) != 0) : graph_reuse_disable;

        if (graph_reuse_disable) {
            LLAMA_LOG_WARN("%s: graph reuse disabled\n", __func__);
        }
    }

    // ref: https://github.com/ggml-org/llama.cpp/pull/17046#discussion_r2503085732
    cparams.n_ctx = GGML_PAD(cparams.n_ctx, 256);

    if (cparams.kv_unified) {
        cparams.n_ctx_seq = cparams.n_ctx;
    } else {
        cparams.n_ctx_seq = cparams.n_ctx / cparams.n_seq_max;
        cparams.n_ctx_seq = GGML_PAD(cparams.n_ctx_seq, 256);

        if (cparams.n_ctx_seq == 0) {
            throw std::runtime_error("n_ctx_seq == 0");
        }

        if (cparams.n_ctx != cparams.n_ctx_seq * cparams.n_seq_max) {
            cparams.n_ctx =  cparams.n_ctx_seq * cparams.n_seq_max;
            LLAMA_LOG_WARN("%s: n_ctx is not divisible by n_seq_max - rounding down to %u\n", __func__, cparams.n_ctx);
        }
    }

    LLAMA_LOG_INFO("%s: n_seq_max             = %u\n",   __func__, cparams.n_seq_max);
    LLAMA_LOG_INFO("%s: n_ctx                 = %u\n",   __func__, cparams.n_ctx);
    LLAMA_LOG_INFO("%s: n_ctx_seq             = %u\n",   __func__, cparams.n_ctx_seq);
    LLAMA_LOG_INFO("%s: n_batch               = %u\n",   __func__, cparams.n_batch);
    LLAMA_LOG_INFO("%s: n_ubatch              = %u\n",   __func__, cparams.n_ubatch);
    LLAMA_LOG_INFO("%s: causal_attn           = %d\n",   __func__, cparams.causal_attn);
    LLAMA_LOG_INFO("%s: flash_attn            = %s\n",   __func__, llama_flash_attn_type_name(params.flash_attn_type));
    LLAMA_LOG_INFO("%s: kv_unified            = %s\n",   __func__, cparams.kv_unified ? "true" : "false");
    LLAMA_LOG_INFO("%s: freq_base             = %.1f\n", __func__, cparams.rope_freq_base);
    LLAMA_LOG_INFO("%s: freq_scale            = %g\n",   __func__, cparams.rope_freq_scale);
    LLAMA_LOG_INFO("%s: n_rs_seq              = %u\n",   __func__, cparams.n_rs_seq);
    LLAMA_LOG_INFO("%s: n_outputs_max         = %u\n",   __func__, cparams.n_outputs_max);
    LLAMA_LOG_INFO("%s: n_outputs_max_per_seq = %u\n",   __func__, cparams.n_outputs_max_per_seq);

    if (cparams.n_ctx_seq < hparams.n_ctx_train) {
        LLAMA_LOG_INFO("%s: n_ctx_seq (%u) < n_ctx_train (%u) -- the full capacity of the model will not be utilized\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (cparams.n_ctx_seq > hparams.n_ctx_train) {
        LLAMA_LOG_WARN("%s: n_ctx_seq (%u) > n_ctx_train (%u) -- possible training context overflow\n",
                __func__, cparams.n_ctx_seq, hparams.n_ctx_train);
    }

    if (!hparams.vocab_only) {
        // GPU backends
        for (const auto & dev : model.devices) {
            ggml_backend_t backend = ggml_backend_dev_init(dev.dev, nullptr);
            if (backend == nullptr) {
                throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev.dev)));
            }
            backends.emplace_back(backend);
        }

        // tensors of ctx_other (e.g. a shared KV cache) can be on devices that this model does not use
        if (cparams.ctx_other) {
            for (const auto & dev_other : llama_get_model(cparams.ctx_other)->devices) {
                const bool found = std::any_of(model.devices.begin(), model.devices.end(),
                        [&](const llama_device & dev) { return dev.dev == dev_other.dev; });
                if (found) {
                    continue;
                }
                ggml_backend_t backend = ggml_backend_dev_init(dev_other.dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev_other.dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add ACCEL backends (such as BLAS)
        for (size_t i = 0; i < ggml_backend_dev_count(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_dev_get(i);
            if (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL) {
                ggml_backend_t backend = ggml_backend_dev_init(dev, nullptr);
                if (backend == nullptr) {
                    throw std::runtime_error(format("failed to initialize %s backend", ggml_backend_dev_name(dev)));
                }
                backends.emplace_back(backend);
            }
        }

        // add CPU backend
        backend_cpu = ggml_backend_init_by_type(GGML_BACKEND_DEVICE_TYPE_CPU, nullptr);
        if (backend_cpu == nullptr) {
            throw std::runtime_error("failed to initialize CPU backend");
        }
        backends.emplace_back(backend_cpu);

        // create a list of the set_n_threads functions in the backends
        for (auto & backend : backends) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
            ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
            if (reg) {
                auto ggml_backend_set_n_threads_fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
                if (ggml_backend_set_n_threads_fn) {
                    set_n_threads_fns.emplace_back(backend.get(), ggml_backend_set_n_threads_fn);
                }
            }
        }

        llama_set_abort_callback(this, params.abort_callback, params.abort_callback_data);

        // graph outputs buffer
        {
            if (output_reserve(params.n_seq_max) < params.n_seq_max) {
                throw std::runtime_error("failed to reserve initial output buffer");
            }

            LLAMA_LOG_INFO("%s: %10s  output buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buffer_name    (buf_output.get()),
                    ggml_backend_buffer_get_size(buf_output.get()) / 1024.0 / 1024.0);
        }
    }

    // init the memory module
    zones_vram_margin = params.zone_vram_margin;
    if (!hparams.vocab_only) {
        llama_memory_params params_mem = {
            /*.type_k    =*/ params.type_k,
            /*.type_v    =*/ params.type_v,
            /*.swa_full  =*/ params.swa_full,
            /*.ctx_type  =*/ cparams.ctx_type,
            /*.mem_other =*/ llama_get_memory(cparams.ctx_other),
            /*.no_alloc  =*/ model.no_alloc(),
        };

        // the memory is made for n_ubatch; a part of it whose size follows the ubatch (a SWA K/V) grows for a larger prompt
        // ubatch when the zones book it, with the ubatch's other allocations (docs/DECISIONS.md 82)
        const llama_cparams & cparams_m = cparams;

        // dynamic KV (DESIGN-3zone.md 6.2): start with n_ctx_init cells, grow up to n_ctx_seq
        const uint32_t n_init = GGML_PAD(params.n_ctx_init, 256);
        const bool     dyn    = params.n_ctx_init > 0 && n_init < cparams.n_ctx_seq && !model.no_alloc();
        if (dyn) {
            llama_cparams cparams_mem = cparams_m;
            cparams_mem.n_ctx_seq = n_init;
            memory.reset(model.create_memory(params_mem, cparams_mem));
            const auto parts = zones_parts(memory.get());
            auto * kv = parts.kv;
            // the SWA part keeps its size: only if it is below the initial size (not full-size SWA, not capped by the initial size)
            const char * why = kv ? nullptr : "this memory type";
            for (const auto & [name, part] : parts.fixed) {
                const auto * swa = dynamic_cast<const llama_kv_cache *>(part);
                if (kv && swa && swa->get_size() >= kv->get_size()) {
                    why = "a SWA cache as large as the initial KV (full-size SWA, or a window above the initial size)";
                }
            }
            if (!why && kv->set_dynamic(cparams.n_ctx_seq, (size_t) 64*1024*1024)) {
                zones_kv_init = n_init;
                // a state load (prompt cache) that grows the KV goes through the zone rule too
                kv->set_grow_hook([this](uint32_t n_tokens) { zones_step(n_tokens); });
                for (const auto & [name, part] : parts.fixed) {
                    LLAMA_LOG_INFO("%s: dynamic KV: the %s keeps its size (%.2f MiB on the device)\n", __func__, name, zones_dev_bytes(part) / 1048576.0);
                }
                // LLAMA_ZONES_SHRINK=0: the KV never shrinks; LLAMA_ZONES_SHRINK_IDLE=<s>: only after that long without a batch
                if (const char * env = getenv("LLAMA_ZONES_SHRINK")) {
                    zones_shrink = atoi(env) != 0;
                }
                if (const char * env = getenv("LLAMA_ZONES_SHRINK_IDLE")) {
                    zones_shrink_idle_us = (int64_t) (std::max(0.0, atof(env))*1e6);
                }
                LLAMA_LOG_INFO("%s: dynamic KV: shrink %s, idle time before a shrink %.0f s\n", __func__,
                    zones_shrink ? "on" : "off (LLAMA_ZONES_SHRINK=0)", zones_shrink_idle_us / 1e6);
            } else {
                LLAMA_LOG_WARN("%s: dynamic KV is not supported for %s, allocating %u cells\n", __func__,
                    why ? why : "this memory (a transposed V cache, or K/V shared with another cache)", cparams.n_ctx_seq);
                const size_t dev_init = zones_dev_bytes(memory.get());
                memory.reset();
                memory.reset(model.create_memory(params_mem, cparams_m));
                // the zones placed the flex band for the initial size: the K/V above it takes flex layers off
                const size_t dev_full = zones_dev_bytes(memory.get());
                zones_static(dev_full > dev_init ? dev_full - dev_init : 0);
            }
        } else {
            memory.reset(model.create_memory(params_mem, cparams_m));
        }
    }

    // init backends
    if (!hparams.vocab_only) {
        LLAMA_LOG_DEBUG("%s: enumerating backends\n", __func__);

        backend_buft.clear();
        backend_ptrs.clear();
        backend_buf_exp_size.clear();

        for (auto & backend : backends) {
            auto * buft = ggml_backend_get_default_buffer_type(backend.get());
            auto backend_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));

            if (backend_type == GGML_BACKEND_DEVICE_TYPE_CPU && !model.devices.empty()) {
                // use the host buffer of the first device CPU for faster transfer of the intermediate state
                const auto & dev = model.devices[0];
                auto * host_buft = ggml_backend_dev_host_buffer_type(dev.dev);
                if (host_buft) {
                    buft = host_buft;
                }
            }

            backend_buft.push_back(buft);
            backend_ptrs.push_back(backend.get());
            backend_buf_exp_size.push_back(0);
        }

        LLAMA_LOG_DEBUG("%s: backend_ptrs.size() = %zu\n", __func__, backend_ptrs.size());

        // TODO: move these checks to ggml_backend_sched
        // enabling pipeline parallelism in the scheduler increases memory usage, so it is only done when necessary
        bool pipeline_parallel =
            model.n_devices() > 1 &&
            model.n_gpu_layers() > model.hparams.n_layer_all &&
            model.split_mode() == LLAMA_SPLIT_MODE_LAYER &&
            cparams.offload_kqv &&
            !model.has_tensor_overrides() &&
            cparams.moe_cache_size == 0; // not supported by the MoE cache

        // pipeline parallelism requires support for async compute and events in all devices
        if (pipeline_parallel) {
            for (auto & backend : backends) {
                auto dev_type = ggml_backend_dev_type(ggml_backend_get_device(backend.get()));
                if (dev_type == GGML_BACKEND_DEVICE_TYPE_CPU) {
                    // ignore CPU backend
                    // TODO: should we ignore ACCEL types too?
                    continue;
                }
                auto * dev = ggml_backend_get_device(backend.get());
                ggml_backend_dev_props props;
                ggml_backend_dev_get_props(dev, &props);
                if (!props.caps.async || !props.caps.events) {
                    // device does not support async compute or events
                    pipeline_parallel = false;
                    break;
                }
            }
        }

        cparams.pipeline_parallel = pipeline_parallel;

        if (cparams.pipeline_parallel) {
            LLAMA_LOG_INFO("%s: pipeline parallelism enabled\n", __func__);
        }

        if (cparams.moe_cache_size > 0) {
            moe_cache = std::make_unique<llama_moe_cache>(model, model.no_alloc(), backend_ptrs, backend_buft, cparams.moe_cache_size);
        }

        if (params.ctx_type == LLAMA_CONTEXT_TYPE_DEFAULT) {
            ecache_init();
        }

        sched_reserve();

        if (!cparams.flash_attn) {
            if (ggml_is_quantized(params.type_v)) {
                throw std::runtime_error("quantized V cache was requested, but this requires Flash Attention");
            }
        }

        // the device memory right after the load (the weights of the groups, the K/V, the compute buffers): the server that
        // runs the model reads it from this line, not only from the buffer sizes of the load (docs/DECISIONS.md 57)
        if (zones_dev()) {
            zones_log_state("loaded");
        }
    }

    // Initialize the full vocabulary token ids for backend samplers.
    {
        const int n_vocab = model.vocab.n_tokens();

        sampling.token_ids_full_vocab.resize(n_vocab);
        for (int i = 0; i < n_vocab; ++i) {
            sampling.token_ids_full_vocab[i] = i;
        }
    }

    // a park of another context on this model parks this one's own parts too (docs/DECISIONS.md 64)
    model.ctx_register(this);
    graph_model_epoch = model.placement_epoch();

    moe_trace_placement("load");
}

llama_context::~llama_context() {
    model.ctx_unregister(this);
    moe_trace_close();
    // the expert cache saves its statistics and frees its device memory while the backends are still there
    if (ecache) {
        if (sched) {
            ggml_backend_sched_synchronize(sched.get());
        }
        ecache.reset();
    }

    // wait for any pending asynchronous copies into the output buffers before they are freed
    synchronize();

    // when training, ggml_opt allocates extra buffers through the scheduler, so the sizes no longer match the expectation
    if (!model.no_alloc() && !opt_ctx) {
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_t             backend = backend_ptrs[i];
            ggml_backend_buffer_type_t buft    = backend_buft[i];

            const size_t size_exp = backend_buf_exp_size[i];
            const size_t size_act = ggml_backend_sched_get_buffer_size(sched.get(), backend);
            if (size_exp == size_act) {
                LLAMA_LOG_DEBUG("%s: %10s compute buffer size is %8.4f MiB, matches expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            } else {
                LLAMA_LOG_WARN("%s: %10s compute buffer size of %8.4f MiB, does not match expectation of %8.4f MiB\n",
                    __func__, ggml_backend_buft_name(buft), size_act / (1024.0*1024.0), size_exp / (1024.0*1024.0));
            }
        }
    }
    ggml_opt_free(opt_ctx);
}

void llama_context::resolve_fused_ops(const llama_memory_context_i * mctx, uint32_t n_seqs) {
    const char * func = __func__;
    auto resolve = [&](const llm_fused_op_probe & probe, bool & enabled) {
        if (!enabled) {
            return;
        }

        const uint32_t n_tokens_probe = probe.n_tokens_per_seq*n_seqs;

        auto * gf = graph_reserve(n_tokens_probe, n_seqs, n_tokens_probe, mctx, true);
        if (!gf) {
            throw std::runtime_error(std::string("failed to reserve graph for ") + probe.name + " check");
        }

        bool device_mismatch = false;
        for (const auto & node : get_gf_res_reserve()->get_fused_nodes()) {
            if (node.op != probe.op) {
                continue;
            }

            GGML_ASSERT(node.il >= 0);

            ggml_backend_t backend_fused = ggml_backend_sched_get_tensor_backend(sched.get(), node.tensor);
            ggml_backend_dev_t device_fused = backend_fused ? ggml_backend_get_device(backend_fused) : nullptr;

            // TODO: make this descriptor-specific; model.dev_layer() preserves the current behavior,
            // but is still wrong for cases like --no-kv-offload.
            ggml_backend_dev_t device_layer = model.dev_layer(node.il);

            if (device_fused != device_layer) {
                LLAMA_LOG_WARN("%s: layer %d is assigned to device %s but %s "
                        "is assigned to device %s (usually due to missing support)\n",
                        func, node.il,
                        device_layer ? ggml_backend_dev_name(device_layer) : "none",
                        probe.name,
                        device_fused ? ggml_backend_dev_name(device_fused) : "none");
                device_mismatch = true;
                break;
            }
        }

        if (device_mismatch) {
            enabled = false;
            LLAMA_LOG_WARN("%s: %s not supported, set to disabled\n", func, probe.name);
        } else {
            enabled = true;
            LLAMA_LOG_INFO("%s: %s enabled\n", func, probe.name);
        }
    };

    if (cparams.auto_fa) {
        resolve(llm_fused_op_flash_attn_probe, cparams.flash_attn);
        cparams.auto_fa = false;
    }

    // the fallback attends to the whole unified cache with a dense mask
    if (cparams.auto_fkvr) {
        cparams.fused_kv_rows = cparams.flash_attn;
        resolve(llm_fused_op_flash_attn_kv_rows_probe, cparams.fused_kv_rows);
        cparams.auto_fkvr = false;
    }

    if (cparams.auto_fgdn) {
        LLAMA_LOG_INFO("%s: resolving fused Gated Delta Net support:\n", func);
        resolve(llm_fused_op_gdn_ar_probe, cparams.fused_gdn_ar);
        resolve(llm_fused_op_gdn_ch_probe, cparams.fused_gdn_ch);
        cparams.auto_fgdn = false;
    }

    if (cparams.auto_flid) {
        LLAMA_LOG_INFO("%s: resolving fused Lightning Indexer support:\n", func);
        resolve(llm_fused_op_lid_probe, cparams.fused_lid);
        cparams.auto_flid = false;
    }

    if (cparams.auto_fhc) {
        LLAMA_LOG_INFO("%s: resolving fused DeepSeek V4 HC support:\n", func);
        resolve(llm_fused_op_dsv4_hc_pre_probe,  cparams.fused_dsv4_hc_pre);
        resolve(llm_fused_op_dsv4_hc_comb_probe, cparams.fused_dsv4_hc_comb);
        resolve(llm_fused_op_dsv4_hc_post_probe, cparams.fused_dsv4_hc_post);
        cparams.auto_fhc = false;
    }

    if (cparams.auto_ftkm) {
        LLAMA_LOG_INFO("%s: resolving fused top-k mask support:\n", func);
        resolve(llm_fused_op_top_k_mask_probe, cparams.fused_top_k_mask);
        cparams.auto_ftkm = false;
    }
}

static int llama_graph_n_input_tensors(ggml_cgraph * gf) {
    std::unordered_map<const ggml_tensor *, std::vector<ggml_tensor *>> users;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * node = ggml_graph_node(gf, i);
        if (node->flags & GGML_TENSOR_FLAG_INPUT) {
            users[node].push_back(node);
        }
        for (int j = 0; j < GGML_MAX_SRC; ++j) {
            ggml_tensor * src = node->src[j];
            if (!src) {
                break;
            }
            if (src->flags & GGML_TENSOR_FLAG_INPUT) {
                users[src].push_back(node);
            }
        }
    }

    for (const auto & [tensor, nodes] : users) {
        GGML_ASSERT(tensor->op == GGML_OP_NONE);
        for (const ggml_tensor * node : nodes) {
            LLAMA_LOG_DEBUG("%s: input tensor '%32s' [%s, ne = { %5" PRId64 ", %5" PRId64 ", %5" PRId64 ", %5" PRId64 " }] is used by node '%s' (%s)\n",
                    __func__, tensor->name, ggml_type_name(tensor->type),
                    tensor->ne[0], tensor->ne[1], tensor->ne[2], tensor->ne[3],
                    node->name, ggml_op_name(node->op));
        }
    }

    return (int) users.size();
}

void llama_context::sched_new(size_t max_nodes, bool parallel) {
    // parked (docs/DECISIONS.md 64): every weight and the memory are in host memory, so the scheduler gets the host backends
    // only and plans nothing on a device (no compute buffer stays there). Not with a MoE cache: its slots are device tensors
    std::vector<ggml_backend_t>             ptrs  = backend_ptrs;
    std::vector<ggml_backend_buffer_type_t> bufts = backend_buft;
    if (parked && !moe_cache) {
        ptrs.clear();
        bufts.clear();
        for (size_t i = 0; i < backend_ptrs.size(); ++i) {
            ggml_backend_dev_t dev = ggml_backend_get_device(backend_ptrs[i]);
            const bool host = !dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU ||
                ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_ACCEL;
            if (host) {
                ptrs.push_back(backend_ptrs[i]);
                bufts.push_back(backend_buft[i]);
            }
        }
        parallel = false;
    }
    sched.reset(ggml_backend_sched_new(ptrs.data(), bufts.data(), ptrs.size(), max_nodes, parallel, cparams.op_offload));

    for (const auto & [w, copy] : model.dual_weights) {
        ggml_backend_sched_set_weight_alt(sched.get(), w, copy);
    }
    for (int il : model.flex_layers()) {
        flex_set_alts(il);
    }

    ggml_backend_sched_set_copy_callback(sched.get(), sched_copy_experts, this);
    ggml_backend_sched_set_realloc_callback(sched.get(), sched_graph_realloc, this);
    // the mixed MoE layers: the device side is queued before the CPU side computes (docs/DECISIONS.md 72); a CPU side with
    // nothing to compute is skipped (docs/DECISIONS.md 74)
    ggml_backend_sched_set_overlap(sched.get(), ecache != nullptr, false);
    ggml_backend_sched_set_skip_callback(sched.get(), ecache ? sched_skip_cpu : nullptr, this);
    ggml_backend_sched_set_split_callback(sched.get(), ecache ? sched_split_stage : nullptr, this);
}

bool llama_context::zones_reserve(uint32_t n_tokens) {
    llama_owner_scope owner_scope(owner_name()); // the buffers it makes (docs/DECISIONS.md 64)
    auto * kv = zones_kv_init > 0 ? zones_kv() : nullptr;
    if (!kv || !kv->is_dynamic()) {
        ecache_static_step();
        return true;
    }
    // the zone step with the whole remaining prompt: the shrink or growth and the flex moves happen once, here
    // (the start of a request: the flex layers that are off are tried again with the measured free memory)
    const uint32_t used = kv->used_cells();
    const uint32_t size = kv->get_size();
    zones_reserved = 0;
    zones_at_start = true;
    zones_step(n_tokens);
    zones_at_start = false;
    zones_reserved      = used + n_tokens;
    zones_reserved_from = used;
    const bool ok = kv->get_size() >= std::min(used + n_tokens, kv->dyn_max_size());
    LLAMA_LOG_INFO("%s: KV reserved for %u + %u tokens: %u -> %u cells%s\n", __func__, used, n_tokens, size, kv->get_size(),
        ok ? "" : " (not enough, it grows by steps)");
    return ok;
}

int64_t llama_context::zones_step_cost(int il, bool exps) const {
    // the weights of the step, and the K/V of the layer when the whole layer moves (not with its experts only)
    return (int64_t) (model.flex_layer_bytes(il, exps ? LLAMA_FLEX_EXPS : LLAMA_FLEX_REST) +
        (!exps && model.flex_whole(il) ? zones_layer_kv_bytes(il) : 0));
}

bool llama_context::zones_take(int64_t want) {
    if (parked) {
        return false; // parked: nothing is on the device, the zone rule waits for the unpark
    }
    // the expert cache first, by what is wanted (docs/DECISIONS.md 72)
    if (ecache && !ecache->released() && ecache->bytes() > 0) {
        const size_t before = ecache->bytes();
        const size_t after  = ecache_fit(-std::max<int64_t>(want, (int64_t) ecache->min_step()), "the KV or another allocation needs room");
        if (after < before) {
            zones_headroom += (int64_t) (before - after);
            return true;
        }
    }
    bool exps = false;
    const int il = model.flex_next(false, &exps);
    if (il < 0) {
        return false;
    }
    const int64_t freed = zones_step_cost(il, exps);
    if (!flex_move_layer(il, false, exps ? LLAMA_FLEX_EXPS : LLAMA_FLEX_REST)) {
        return false;
    }
    zones_headroom += freed;
    return true;
}

int llama_context::zones_put_back() {
    if (parked) {
        return 0;
    }
    int n = 0;
    bool exps = false;
    // the device as the driver (and the kernel) measures it before each step: a step that takes more than its booked cost
    // (allocation granularity, driver overhead) lowers the budget, so the steps do not eat the margin (docs/DECISIONS.md 54)
    int64_t real = 0, shortfall = 0;
    for (int il = model.flex_next(true, &exps); il >= 0; il = model.flex_next(true, &exps)) {
        const int64_t cost = zones_step_cost(il, exps);
        if (zones_measure(real) && real < zones_headroom) {
            shortfall += zones_headroom - real;
            zones_headroom = real;
        }
        if (cost > zones_headroom || !flex_move_layer(il, true, exps ? LLAMA_FLEX_EXPS : LLAMA_FLEX_REST)) {
            break;
        }
        zones_headroom -= cost;
        n++;
    }
    // the expert cache takes what is left (docs/DECISIONS.md 72)
    if (ecache && !ecache->released()) {
        if (zones_measure(real) && real < zones_headroom) {
            shortfall += zones_headroom - real;
            zones_headroom = real;
        }
        // the K/V of the batch about to run (a request's prompt) first: the cache does not take what it needs right after
        const size_t before = ecache->bytes();
        const int64_t room  = zones_headroom - zones_ecache_keep - (int64_t) ecache->reserve();
        const size_t after  = room > 0 ? ecache_fit(room, "the budget allows") : before;
        if (after != before) {
            zones_headroom -= (int64_t) after - (int64_t) before;
            n += after > before ? 1 : 0;
        }
    }
    // the last step may still take the device below the margin: it goes off again
    int n_off = 0;
    while (n > 0 && zones_measure(real) && real < 0) {
        shortfall += std::max<int64_t>(0, zones_headroom - real);
        zones_headroom = std::min(zones_headroom, real);
        if (!zones_take(-real)) {
            break;
        }
        n--;
        n_off++;
    }
    if (n_off > 0 || shortfall >= ((int64_t) 1 << 20)) {
        LLAMA_LOG_INFO("%s: zones: the steps took %.0f MiB more device memory than booked (measured free memory); %d steps off again for the margin, budget %.0f MiB\n",
            __func__, shortfall / 1048576.0, n_off, zones_headroom / 1048576.0);
    }
    return n;
}

bool llama_context::zones_measure(int64_t & real) {
    // the free device memory minus the margin, the lower of the driver and the kernel figure; false when nothing measures it
    // (or the test aid fixes the budget)
    ggml_backend_dev_t dev = zones_dev();
    if (!dev || getenv("LLAMA_ZONES_HEADROOM_MIB")) {
        return false;
    }
    size_t dev_free = 0, dev_total = 0;
    ggml_backend_dev_memory(dev, &dev_free, &dev_total);
    size_t sys_free = 0;
    const bool sys = zones_sysfs_free(dev_total, sys_free);
    const bool drv = zones_mem_measured(dev);
    if (!drv && !sys) {
        return false;
    }
    const size_t free_real = sys ? (drv ? std::min(dev_free, sys_free) : sys_free) : dev_free;
    // the runtime temporaries booked for the reserved ubatch that the pools do not hold yet are not free (docs/DECISIONS.md 79),
    // nor the planned compute buffer not reserved yet (80)
    real = (int64_t) free_real - (int64_t) zones_vram_margin - rt_pending() - comp_pending();
    return true;
}

uint32_t llama_context::zones_shrink_target(uint32_t n_min) const {
    // the steps that are off, in put-back order: each one needs its weights, a whole layer also its K/V at the new size n;
    // the shrink frees (size - n) cells of the device K/V. The largest n that lets the most steps back, not below n_min.
    auto * kv = zones_kv();
    const uint32_t size = kv->get_size();
    const int64_t cb = (int64_t) kv->cell_bytes(true);
    int64_t w = 0, k = 0, s = 0; // weights, K/V bytes per cell of the whole layers, fixed K/V bytes (SWA part)
    uint32_t res = size;
    const auto order = model.flex_order();
    for (auto it = order.rbegin(); it != order.rend(); ++it) {
        const int  il   = it->first;
        const bool exps = it->second;
        if (exps ? !model.flex_exps_off(il) : model.flex_on_gpu(il)) {
            continue;
        }
        w += (int64_t) model.flex_layer_bytes(il, exps ? LLAMA_FLEX_EXPS : LLAMA_FLEX_REST);
        if (!exps && model.flex_whole(il)) {
            const size_t own = kv->layer_bytes(il);
            k += (int64_t) (own / size);
            s += (int64_t) (zones_layer_kv_bytes(il) - own);
        }
        // room at n: headroom + (size - n)*cb >= w + n*k + s
        const int64_t num = zones_headroom + (int64_t) size*cb - w - s;
        const int64_t den = cb + k;
        if (num < 0 || den <= 0) {
            break;
        }
        const int64_t bound = num/den;
        if (bound >= (int64_t) size) {
            continue; // this step fits without a shrink
        }
        if (bound < (int64_t) n_min) {
            break;
        }
        res = kv->dyn_round_down((uint32_t) bound);
    }
    return res;
}

void llama_context::zones_step(uint32_t n_tokens) {
    auto * kv = zones_kv_init > 0 ? zones_kv() : nullptr;
    if (!kv || !kv->is_dynamic()) {
        ecache_static_step();
        return;
    }
    // the previous batch must be done before buffers change; not synchronize(), that would account the queued batch in the perf stats
    auto sync = [&]() {
        if (sched) {
            ggml_backend_sched_synchronize(sched.get());
        }
    };

    // the flash attention probe has run by now: the dynamic KV needs a non-transposed V cache, not flash attention itself
    if (!zones_fa_logged) {
        zones_fa_logged = true;
        if (cparams.flash_attn) {
            LLAMA_LOG_INFO("%s: zones: flash attention on, dynamic KV on\n", __func__);
        } else {
            LLAMA_LOG_WARN("%s: zones: flash attention is not available on this device (auto resolved it to off): the dynamic KV stays on "
                "(the V cache was created non-transposed), the attention runs without flash attention\n", __func__);
        }
    }

    // zone rule (DESIGN-3zone.md 6.3): device memory budget, booked from the first step on; the expert cache is the first
    // elastic part (docs/DECISIONS.md 72)
    const bool rule = !model.flex_layers().empty() || (ecache && !ecache->released());
    if (rule) {
        zones_internal_booked(); // the backend's own buffers grew or shrank in the last graphs
    }
    if (rule && !zones_headroom_set) {
        zones_headroom_set = true;
        size_t dev_free = 0, dev_total = 0;
        ggml_backend_dev_t zdev = zones_dev();
        ggml_backend_dev_memory(zdev, &dev_free, &dev_total);
        if (!zones_mem_measured(zdev)) {
            // not measured by the backend: the kernel's figure if there is one, else the booking
            size_t sys_free = 0;
            dev_free = zones_sysfs_free(dev_total, sys_free) ? sys_free : zones_booked_free(zdev);
        }
        zones_headroom = (int64_t) dev_free - (int64_t) zones_vram_margin;
        if (const char * env = getenv("LLAMA_ZONES_HEADROOM_MIB")) { // test aid
            zones_headroom = (int64_t) atoll(env) * 1024 * 1024;
        }
        // what is booked and not allocated yet (the temporaries' arena, a planned compute buffer) is not free (docs/DECISIONS.md 80)
        zones_headroom -= rt_pending() + comp_pending();
        LLAMA_LOG_INFO("%s: zones: device memory budget %.0f MiB (free %.0f MiB, margin %.0f MiB%s)\n", __func__,
            zones_headroom / 1048576.0, dev_free / 1048576.0, zones_vram_margin / 1048576.0, ecache && ecache->reserve() > 0 ?
            format("; the expert cache leaves %.0f MiB more free", ecache->reserve() / 1048576.0).c_str() : "");
    } else if (rule && kv->used_cells() == 0 && kv->get_size() == zones_kv_init && zones_kv_size == zones_kv_init) {
        // at rest (empty KV at the initial size) the budget is measured again: memory taken or freed outside the zones since
        // the first step counts from here on (the multimodal projector is loaded after the warmup run)
        zones_clamp(true, true);
    }

    // a resize outside this step (state load) is booked too; over the budget, flex layers go off first
    const uint32_t size_in = zones_kv_size != 0 ? zones_kv_size : kv->get_size();
    int n_off = 0, n_on = 0;
    if (rule && zones_kv_size != 0 && kv->get_size() != zones_kv_size) {
        zones_headroom -= ((int64_t) kv->get_size() - (int64_t) zones_kv_size)*(int64_t) kv->cell_bytes(true);
    }
    while (rule && zones_headroom < 0 && zones_take(-zones_headroom)) {
        n_off++;
    }
    // the expert cache leaves its reserve free for the device's other users (LLAMA_EXPERT_CACHE_RESERVE_MIB): below it the
    // cache gives memory back
    if (rule && ecache && !ecache->released() && !parked && ecache->bytes() > 0 && zones_headroom < (int64_t) ecache->reserve()) {
        const size_t before = ecache->bytes();
        const size_t after  = ecache_fit(-((int64_t) ecache->reserve() - zones_headroom), "the reserve for the device's other users");
        zones_headroom += (int64_t) before - (int64_t) after;
    }

    const uint32_t size = kv->get_size();
    const uint32_t used = kv->used_cells();
    bool shrunk = false;

    // a reservation holds while the prompt fills it; it ends when reached, or when cells were removed (a new conversation)
    if (zones_reserved > 0 && (used >= zones_reserved || used < zones_reserved_from)) {
        zones_reserved = 0;
    }

    // shrink when the KV is empty or mostly unused (new conversation, removed sequences), not below a reservation;
    // with flex layers only as far as the ones that are off can come back (none: no shrink), after the idle time
    const int64_t t_now = ggml_time_us();
    if (zones_shrink && size > zones_kv_init && (used == 0 || used < size/4)) {
        const uint32_t n_min = std::max(zones_kv_init, kv->dyn_round(std::max(used + n_tokens, zones_reserved)));
        const double idle = zones_t_batch_us > 0 ? (t_now - zones_t_batch_us) / 1e6 : 1e9;
        uint32_t n = n_min;
        std::string why;
        if (zones_shrink_idle_us > 0 && idle*1e6 < zones_shrink_idle_us) {
            n = size;
            why = format("idle %.0f s < %.0f s", idle, zones_shrink_idle_us / 1e6);
        } else if (rule && n_min < size && model.flex_next(true) < 0 && !ecache_below_max()) {
            n = size;
            why = "no flex layer is off";
        } else if (rule && n_min < size && !zones_at_start && used != 0 && t_now - zones_t_shrink_us < 1000000) {
            n = size; // between the checks (at most one a second while the KV is mostly unused)
        } else if (rule && n_min < size) {
            zones_t_shrink_us = t_now;
            sync();
            zones_clamp(true);
            // the expert cache takes any room the shrink makes
            n = ecache_below_max() ? n_min : zones_shrink_target(n_min);
            why = "a shrink lets no more flex steps back";
        }
        if (n < size) {
            sync();
            const size_t per_cell = kv->cell_bytes(true);
            if (kv->resize(n)) {
                zones_headroom += (int64_t) ((size - n)*per_cell);
                shrunk = true;
            }
        } else if (zones_at_start && n_min < size) {
            LLAMA_LOG_INFO("%s: zones: the KV keeps %u cells (%u needed): %s\n", __func__, size, n_min, why.c_str());
        }
    }

    // the K/V growth this batch needs (the expert cache leaves it free when it grows)
    zones_ecache_keep = 0;
    if (ecache && used + n_tokens > kv->get_size() && kv->get_size() < kv->dyn_max_size()) {
        const uint32_t n = kv->dyn_round(used + n_tokens);
        zones_ecache_keep = (int64_t) ((n - kv->get_size())*kv->cell_bytes(true) + kv->resize_peak(n));
    }

    // put the flex steps back, in reverse order, while the budget allows (weights, a whole layer also its K/V at the current size);
    // the budget is first set to what the device really has free (both ways: the freed memory is back by now)
    if (rule && (shrunk || used == 0 || zones_at_start) && (model.flex_next(true) >= 0 || ecache_below_max())) {
        sync();
        zones_clamp(true);
        n_on += zones_put_back();
    }

    // grow in chunks when the next batch does not fit; take flex steps off (experts first, closest to the CPU first) to make room
    if (used + n_tokens > kv->get_size() && kv->get_size() < kv->dyn_max_size()) {
        sync();
        if (rule) {
            zones_clamp();
        }
        const uint32_t n = kv->dyn_round(used + n_tokens);
        // the copy path also needs the old and the new K/V of a layer at the same time (resize_peak), the VMM path does not
        auto need = [&]() { return (int64_t) ((n - kv->get_size())*kv->cell_bytes(true) + kv->resize_peak(n)); };
        while (rule && need() > zones_headroom && zones_take(need() - zones_headroom)) {
            n_off++;
        }
        if (rule && need() > zones_headroom) {
            LLAMA_LOG_WARN("%s: zones: the KV grows beyond the device memory budget (%.0f MiB over), no flex layer left\n", __func__,
                (need() - zones_headroom) / 1048576.0);
        }
        // the budget books the final growth (the transient peak is gone after the resize)
        const int64_t growth = (int64_t) ((n - kv->get_size())*kv->cell_bytes(true));
        if (kv->resize(n)) {
            zones_headroom -= growth;
        }
    }
    zones_kv_size = kv->get_size();

    // the K/V tensors were reallocated (here or in a state load): new graph and scheduler reservation
    if (kv->generation() != zones_kv_gen) {
        zones_kv_gen       = kv->generation();
        gf_res_prev_active = nullptr;
        sched_need_reserve = true;
    }

    if (size_in != zones_kv_size || n_off > 0 || n_on > 0) {
        char what[96];
        snprintf(what, sizeof(what), "KV %u -> %u cells, %d flex steps off, %d back", size_in, zones_kv_size, n_off, n_on);
        zones_log_state(what);
    }
}

size_t llama_context::zones_device_compute_bytes() const {
    ggml_backend_dev_t dev = zones_dev();
    size_t bytes = 0;
    for (size_t i = 0; i < backend_ptrs.size() && dev; ++i) {
        if (ggml_backend_buft_get_device(backend_buft[i]) == dev && !ggml_backend_buft_is_host(backend_buft[i])) {
            bytes += backend_buf_exp_size[i];
        }
    }
    return bytes;
}

void llama_context::ecache_compute_mode(uint32_t n_tokens) {
    static const bool on = !(getenv("LLAMA_EXPERT_CACHE_GEN_BUFFER") && strcmp(getenv("LLAMA_EXPERT_CACHE_GEN_BUFFER"), "0") == 0);
    const bool active = on && ecache && !ecache->released() && !parked && zones_headroom_set && !model.no_alloc() &&
        cparams.n_ubatch > (uint32_t) llama_expert_cache::max_batch() && !cparams.training;
    const bool small = active && (int64_t) n_tokens <= llama_expert_cache::max_batch();
    gen_small_count = small ? gen_small_count + 1 : 0;
    if (!gen_small && small && gen_small_count >= 2) {
        // the second small batch in a row (generation): the reserve books the smaller buffer, the cache takes the room
        gen_small = true;
        sched_need_reserve = true;
        // the prompt's temporaries the pools still cache go back (to the cache, through the booking)
        rt_trim();
        LLAMA_LOG_INFO("%s: expert cache: generation: the compute buffer for batches of up to %lld tokens only, its room to the cache%s",
            __func__, (long long) llama_expert_cache::max_batch(), "\n");
    } else if (gen_small && !small) {
        // a large batch (a prompt): its buffer booked now, so the zone step takes the room from the cache before it is allocated
        const int64_t delta = (int64_t) gen_big_bytes - (int64_t) zones_compute_bytes;
        if (active && delta > 0) {
            zones_headroom -= delta;
            zones_compute_bytes = gen_big_bytes;
        }
        gen_small = false;
        sched_need_reserve = true;
        // and its temporaries; both planned, the admission sees them before they are allocated (docs/DECISIONS.md 80)
        comp_plan = gen_big_bytes;
        comp_grow = gen_big_bytes > zones_device_compute_bytes() ? gen_big_bytes - zones_device_compute_bytes() : 0;
        if (gen_big_bound > 0) {
            rt_set(gen_big_bound, gen_big_op);
        }
    }
}

void llama_context::ecache_stage_step(uint32_t n_tokens) {
    if (!ecache || ecache->released() || parked || model.no_alloc() || cparams.training) {
        return;
    }
    // the first ubatch of the batch decides (a prompt's batches are full ubatches but its last), at the ubatch planned last;
    // the prompt's plan then counts the area with the ubatch's other allocations (docs/DECISIONS.md 82)
    const int64_t n_ub = std::min<int64_t>(n_tokens, ub_split());
    if (ecache->stage_wanted(n_ub)) {
        stage_small_count = 0;
        if (ecache->stage_bytes() > 0) {
            return;
        }
        const int64_t need = (int64_t) ecache->stage_need();
        // booked before it is allocated, against the measured device (docs/DECISIONS.md 80)
        if (sched) {
            ggml_backend_sched_synchronize(sched.get());
        }
        if (zones_headroom_set) {
            zones_clamp(false);
        } else {
            // without the zones' budget: the cache gives what the area needs beyond the measured free memory
            int64_t real = 0;
            if (zones_measure(real) && real < need) {
                ecache_fit(real - need, "the prompt's staging area needs room");
                if (zones_measure(real) && real < need) {
                    if (!stage_warned) {
                        stage_warned = true;
                        LLAMA_LOG_WARN("%s: expert cache: no room for the prompt's staging area (%.0f MiB, %.0f MiB free): the prompt "
                            "uploads by op offload\n", __func__, need / 1048576.0, std::max<int64_t>(0, real) / 1048576.0);
                    }
                    return;
                }
            }
        }
        if (zones_headroom_set) {
            // the room from the cache (a prompt: whole layers, nothing uploaded again), then from the flex steps
            for (int i = 0; i < 8 && zones_headroom - (int64_t) ecache->reserve() < need; ++i) {
                if (!zones_take(need - (zones_headroom - (int64_t) ecache->reserve()))) {
                    break;
                }
            }
            if (zones_headroom - (int64_t) ecache->reserve() < need) {
                if (!stage_warned) {
                    stage_warned = true;
                    LLAMA_LOG_WARN("%s: expert cache: no room for the prompt's staging area (%.0f MiB, the budget %.0f MiB): the prompt "
                        "uploads by op offload\n", __func__, need / 1048576.0, zones_headroom / 1048576.0);
                }
                return;
            }
        }
        if (sched) {
            ggml_backend_sched_synchronize(sched.get());
        }
        if (ecache->stage_alloc()) {
            if (zones_headroom_set) {
                zones_headroom -= (int64_t) ecache->stage_bytes();
            }
            gf_res_prev_active = nullptr;
        }
        return;
    }
    // generation (the second small batch in a row): the staging area's room goes back to the cache; without the zones'
    // budget nothing else takes it, it stays for the next prompt
    if (zones_headroom_set && ecache->stage_bytes() > 0 && (int64_t) n_tokens <= llama_expert_cache::max_batch() &&
            ++stage_small_count >= 2) {
        const size_t b = ecache->stage_bytes();
        if (sched) {
            ggml_backend_sched_synchronize(sched.get());
        }
        ecache->stage_free();
        zones_headroom += (int64_t) b;
        zones_retry_put_back = true;
        gf_res_prev_active = nullptr;
        LLAMA_LOG_INFO("%s: expert cache: generation: the prompt's staging area freed (%.0f MiB), its room to the cache\n", __func__,
            b / 1048576.0);
    }
}

// a test aid (LLAMA_RT_TEST_KIB_PER_TOKEN=<n>): a device pool simulated on any backend, each node's bound n KiB per token of the
// graph's ubatch, the arena "reserved" when the admission asks; the admission's booking and its line as with CUDA/HIP
static size_t llama_rt_test_kib() {
    const char * env = getenv("LLAMA_RT_TEST_KIB_PER_TOKEN");
    return env ? (size_t) std::max(0, atoi(env)) : 0;
}

bool llama_context::rt_has_pool(ggml_backend_dev_t dev) const {
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    if (reg && llama_rt_test_kib() > 0) {
        return true;
    }
    return reg && ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_pool_memory") != nullptr &&
        ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_op_pool_bytes") != nullptr;
}

size_t llama_context::rt_pool_now(ggml_backend_dev_t dev) const {
    if (llama_rt_test_kib() > 0) {
        return rt_arena_now;
    }
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto fn = reg ? (size_t (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_pool_memory") : nullptr;
    return fn ? fn(dev) : 0;
}

size_t llama_context::zones_internal_now(ggml_backend_dev_t dev) const {
    return zones_internal_query(dev) + (rt_has_pool(dev) ? std::max(rt_pool_now(dev), rt_est) : 0);
}

// the BLAS handles' workspaces and the runtime's own device memory, outside the pool (LLAMA_RT_RESERVE_MIB, 256)
size_t llama_context::rt_fixed() const {
    const char * env = getenv("LLAMA_RT_RESERVE_MIB");
    return (size_t) (env ? std::max(0, atoi(env)) : 256) << 20;
}

// the largest bound of a node of the graph on the zones' device (docs/DECISIONS.md 80): the backend bounds each node along its
// own dispatch (ggml_backend_dev_op_pool_bytes); an op frees its pool allocations when it ends, so the largest node is the
// most the pool holds at once. The graph's nodes must have their backends (split, not reset)
size_t llama_context::rt_estimate(ggml_cgraph * gf, std::string * op) const {
    ggml_backend_dev_t dev = zones_dev();
    if (!gf || !dev || !rt_has_pool(dev) || !sched) {
        return 0;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto bound = (size_t (*)(ggml_backend_dev_t, const ggml_tensor *)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_op_pool_bytes");
    const size_t test_kib = llama_rt_test_kib();
    size_t m = 0;
    for (int i = 0; i < ggml_graph_n_nodes(gf); ++i) {
        ggml_tensor * t = ggml_graph_node(gf, i);
        if (test_kib > 0) {
            // the test aid: the matmuls' token count
            const size_t s = (t->op == GGML_OP_MUL_MAT || t->op == GGML_OP_MUL_MAT_ID) ? (size_t) t->ne[t->op == GGML_OP_MUL_MAT ? 1 : 2]*test_kib*1024 : 0;
            if (s > m) {
                m = s;
                if (op) {
                    *op = format("%s %s", ggml_op_desc(t), t->name);
                }
            }
            continue;
        }
        ggml_backend_t b = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        if (!b || ggml_backend_get_device(b) != dev || !bound) {
            continue;
        }
        const size_t s = bound(dev, t);
        if (s > m) {
            m = s;
            if (op) {
                *op = format("%s %s", ggml_op_desc(t), t->name);
            }
        }
    }
    return m;
}

// a new booking of the runtime temporaries (the next reservation's): the arena for the largest node's bound (with the factor
// learned from an allocation beyond a bound, a sixteenth and 4 MiB for the alignments), and the fixed part
void llama_context::rt_set(size_t bound, const std::string & op) {
    if (!rt_has_pool(zones_dev())) {
        return;
    }
    rt_bound = bound;
    rt_op    = op;
    const size_t a = (size_t) ((double) bound*rt_factor) + bound/16 + ((size_t) 4 << 20);
    rt_arena = GGML_PAD(a, (size_t) 1 << 20);
    rt_est   = rt_arena + rt_fixed();
    zones_internal_booked();
}

// the arena booked and not reserved yet (docs/DECISIONS.md 81): only that is not free in a measurement. The fixed part (the
// BLAS handles, the runtime) is memory the runtime holds already, which the measurement sees: counted again it made a budget
// below zero out of nothing (without the expert cache every batch was refused)
int64_t llama_context::rt_pending() const {
    ggml_backend_dev_t dev = zones_dev();
    if (!rt_has_pool(dev)) {
        return 0;
    }
    return std::max<int64_t>(0, (int64_t) rt_arena - (int64_t) rt_arena_now);
}

int64_t llama_context::comp_pending() const {
    if (!sched_need_reserve || comp_plan == 0) {
        return 0;
    }
    return std::max<int64_t>(0, (int64_t) comp_plan - (int64_t) zones_device_compute_bytes());
}

// the arena at the booking (docs/DECISIONS.md 80): made now, outside any graph (the device synchronized), so no pool allocation
// happens while a batch runs; false if the device refused it (the pool then has no arena)
bool llama_context::rt_reserve() {
    ggml_backend_dev_t dev = zones_dev();
    // made already (and still there: a park frees the pools)
    if (!rt_has_pool(dev) || (rt_arena == rt_arena_now && rt_pool_now(dev) >= rt_arena_now)) {
        return true;
    }
    if (llama_rt_test_kib() > 0) {
        rt_arena_now = rt_arena;
        zones_internal_booked();
        return true;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    auto fn = (bool (*)(ggml_backend_t, size_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_pool_reserve");
    if (!fn) {
        return true;
    }
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    bool ok = true;
    for (const auto & b : backends) {
        if (ggml_backend_get_device(b.get()) == dev) {
            ok = fn(b.get(), rt_arena) && ok;
            break; // the context's backend on the device (its main stream's pool)
        }
    }
    LLAMA_LOG_DEBUG("%s: zones: the runtime temporaries' arena %.0f -> %.0f MiB%s\n", __func__, rt_arena_now / 1048576.0,
        rt_arena / 1048576.0, ok ? "" : " refused by the device");
    rt_arena_now = ok ? rt_arena : 0;
    zones_internal_booked();
    return ok;
}

// an allocation that needed more than the arena since the last check (the backend logged it): the bounds grow by that much from
// now on (and the arena with them, at the next reservation)
void llama_context::rt_overflow_check() {
    ggml_backend_dev_t dev = zones_dev();
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto fn = reg ? (size_t (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_pool_overflow") : nullptr;
    const size_t need = fn ? fn(dev) : 0;
    if (need == 0 || rt_arena_now == 0 || rt_bound == 0) {
        return;
    }
    const double f = rt_factor;
    rt_factor = std::max(rt_factor, rt_factor*(double) need/(double) rt_arena_now*1.125);
    LLAMA_LOG_WARN("%s: zones: an allocation of the runtime temporaries needed %.0f MiB, the arena held %.0f MiB (the largest op %s): "
        "the bounds grow by %.2f -> %.2f from now on\n", __func__, need / 1048576.0, rt_arena_now / 1048576.0, rt_op.c_str(), f, rt_factor);
    rt_set(rt_bound, rt_op);
}

void llama_context::rt_trim() {
    ggml_backend_dev_t dev = zones_dev();
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto fn = reg ? (size_t (*)(ggml_backend_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_pool_trim") : nullptr;
    if (!fn) {
        return;
    }
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    size_t freed = 0;
    for (const auto & b : backends) {
        if (ggml_backend_get_device(b.get()) == dev) {
            freed += fn(b.get());
        }
    }
    if (freed > 0) {
        LLAMA_LOG_DEBUG("%s: zones: the pools freed %.0f MiB of cached temporaries\n", __func__, freed / 1048576.0);
    }
    zones_internal_booked();
}

// the booked items of a batch (docs/DECISIONS.md 80): the admission's line
std::string llama_context::zones_admit_items(uint32_t n_tokens) const {
    ggml_backend_dev_t dev = zones_dev();
    const uint32_t ub = std::min(ub_split(), n_tokens);
    std::string s = format("ubatches of %u tokens (%u); booked for it: the compute buffer %.0f MiB", ub, (n_tokens + ub_split() - 1)/ub_split(),
        zones_device_compute_bytes() / 1048576.0);
    if (comp_grow > 0) {
        s += format(" (%.0f MiB more for this ubatch)", comp_grow / 1048576.0);
    }
    if (rt_has_pool(dev)) {
        s += format(", the runtime temporaries %.0f MiB (an arena of %.0f MiB reserved before the batch for the largest op, %s; "
            "%.0f MiB fixed)", rt_est / 1048576.0, rt_arena_now / 1048576.0, rt_op.empty() ? "-" : rt_op.c_str(), rt_fixed() / 1048576.0);
    }
    s += format(", the staging area %.0f MiB, the memory's ubatch part %.1f MiB (up to %u tokens), the expert cache %.0f MiB",
        ecache ? ecache->stage_bytes() / 1048576.0 : 0.0, memory ? memory->ubatch_held() / 1048576.0 : 0.0,
        memory ? std::min(memory->ubatch_cap(), cparams.n_ctx) : 0u, ecache ? ecache->bytes() / 1048576.0 : 0.0);
    return s;
}

bool llama_context::zones_admit(uint32_t n_tokens) {
    ggml_backend_dev_t dev = zones_dev();
    const bool rule = zones_headroom_set || (ecache && !ecache->released());
    if (!rule || !dev || parked || model.no_alloc() || cparams.training) {
        return true;
    }
    const bool large = (int64_t) n_tokens > llama_expert_cache::max_batch();
    // a prompt measures the device every time, the generation every 64 batches (the booking in between)
    const bool measure = large || (++zones_admit_n % 64) == 0;
    if (large) {
        rt_trim(); // what the pools cache beyond the arena goes first
    }
    rt_overflow_check();
    std::string steps;
    int64_t refused = 0; // a reservation the device refused within the booking: that much more room
    int64_t margin  = 0; // what the margin gives (the last step, docs/DECISIONS.md 83)
    for (int round = 0; round < 64; ++round) {
        int64_t room = 0;
        if (zones_headroom_set) {
            if (measure || refused > 0) {
                if (sched) {
                    ggml_backend_sched_synchronize(sched.get());
                }
                zones_clamp(false);
            }
            room = zones_headroom;
        } else if (!zones_measure(room)) {
            // nothing measures the device and there is no budget: the reservations as they come
            sched_reserve();
            rt_reserve();
            return true;
        }
        room -= refused;
        room += margin;
        // the room the expert cache leaves for the device's other users (LLAMA_EXPERT_CACHE_RESERVE_MIB) the batch leaves too while
        // the cache can give for it: another model's load measures it (docs/DECISIONS.md 80)
        if (ecache && !ecache->released() && ecache->bytes() > 0) {
            room -= (int64_t) ecache->reserve();
        }
        if (large || round > 0) {
            LLAMA_LOG_DEBUG("%s: zones: round %d: room %.2f MiB (the budget %.2f, refused %.2f; the compute buffer booked %.2f, "
                "reserved %.2f, planned %.2f; the temporaries %.2f, the arena %.2f; the staging area %.2f)\n", __func__, round,
                room / 1048576.0, zones_headroom / 1048576.0, refused / 1048576.0, zones_compute_bytes / 1048576.0,
                zones_device_compute_bytes() / 1048576.0, comp_plan / 1048576.0, rt_est / 1048576.0, rt_arena_now / 1048576.0,
                ecache ? ecache->stage_bytes() / 1048576.0 : 0.0);
        }
        if (room >= 0) {
            // every allocation of the batch is booked: the compute buffer is reserved, then the arena made; what the
            // reservation allocated is booked again before the batch is let in
            if (sched_need_reserve) {
                bool ok = true;
                try {
                    sched_reserve();
                } catch (const std::exception & e) {
                    LLAMA_LOG_WARN("%s: zones: the compute buffer could not be reserved within the booking (%s)\n", __func__, e.what());
                    sched_need_reserve = true;
                    ok = false;
                }
                if (!ok) {
                    refused = std::max<int64_t>(refused + ((int64_t) 64 << 20), (int64_t) comp_plan);
                } else {
                    refused = 0;
                }
                continue;
            }
            if (!rt_reserve()) {
                refused = (int64_t) rt_arena;
                continue;
            }
            // every large batch (a prompt): the budget it starts with and every booked item (docs/DECISIONS.md 79, 80)
            if (large || !steps.empty()) {
                LLAMA_LOG_INFO("%s: zones: a batch of %u tokens starts with the budget at %.0f MiB: %s%s%s\n", __func__, n_tokens,
                    room / 1048576.0, zones_admit_items(n_tokens).c_str(), steps.empty() ? "" : "; after ", steps.c_str());
            }
            comp_grow = 0;
            return true;
        }
        const int64_t deficit = -room;
        // 1. the expert cache: whole layers, also before a generated token (docs/DECISIONS.md 80): their buffers are freed and
        // nothing is uploaded again (a sixteenth of many layers would reallocate them and upload their kept experts first, on the
        // batch's time); the zone step gives the room back to the cache later
        if (ecache && !ecache->released() && ecache->bytes() > 0) {
            const size_t before = ecache->bytes();
            const bool prompt_was = ecache_prompt;
            ecache_prompt = true;
            const size_t after  = ecache_fit(-deficit, "a batch needs room (the budget is below zero)");
            ecache_prompt = prompt_was;
            if (after < before) {
                if (zones_headroom_set) {
                    zones_headroom += (int64_t) (before - after);
                }
                refused = std::max<int64_t>(0, refused - (int64_t) (before - after));
                steps += format("%sthe expert cache %.0f -> %.0f MiB", steps.empty() ? "" : ", ", before / 1048576.0, after / 1048576.0);
                continue;
            }
        }
        // 2. a smaller ubatch (the prompt's: its compute buffer and temporaries, measured and booked; reserved at the admission)
        if (large && ub_split() > std::min(cparams.n_ubatch, n_tokens)) {
            const uint32_t from = ub_split();
            uint32_t to = std::max(std::min(cparams.n_ubatch, n_tokens), GGML_PAD(from/2, 256u));
            if (to >= from) {
                to = std::min(cparams.n_ubatch, n_tokens);
            }
            if (ub_plan(to)) {
                refused = 0;
                steps += format("%sthe ubatch %u -> %u tokens", steps.empty() ? "" : ", ", from, ub_split());
                LLAMA_LOG_INFO("%s: expert cache: the prompt of %u tokens in ubatches of %u tokens (%u ubatches; the zones' budget allows "
                    "no more)\n", __func__, n_tokens, ub_split(), (n_tokens + ub_split() - 1)/ub_split());
                continue;
            }
        }
        // 3. the prompt's staging area (the op offload instead: the compute buffer measured again for it)
        if (ecache && ecache->stage_bytes() > 0) {
            const size_t b = ecache->stage_bytes();
            if (sched) {
                ggml_backend_sched_synchronize(sched.get());
            }
            ecache->stage_free();
            if (zones_headroom_set) {
                zones_headroom += (int64_t) b;
            }
            gf_res_prev_active = nullptr;
            refused = 0;
            ub_plan(ub_split());
            steps += format("%sthe staging area freed (%.0f MiB)", steps.empty() ? "" : ", ", b / 1048576.0);
            continue;
        }
        // 4. the flex steps
        if (zones_headroom_set && zones_take(deficit)) {
            refused = 0;
            steps += format("%sa flex step off", steps.empty() ? "" : ", ");
            continue;
        }
        // 5. the margin (docs/DECISIONS.md 83): the device memory the fit target keeps free beside the placement. The load's
        // placement fills the device up to it, so a batch's own growth (the K/V, its compute buffer and temporaries) beyond the
        // flex band has nowhere else to go; the base let it into the margin. Here as far as the device really has it free
        // (measured: the free memory less what is booked and not allocated), never beyond the margin
        if (zones_vram_margin > 0) {
            int64_t real = 0;
            const int64_t m   = (int64_t) zones_vram_margin;
            const int64_t can = zones_measure(real) ? std::min(m, real + m) : m;
            if (can >= deficit && margin + deficit <= m) {
                margin += deficit;
                steps += format("%sthe margin gives %.0f MiB (of %.0f MiB the fit target keeps free; %.0f MiB free on the device beyond "
                    "the budget)", steps.empty() ? "" : ", ", deficit / 1048576.0, m / 1048576.0, can / 1048576.0);
                continue;
            }
        }
        LLAMA_LOG_ERROR("%s: zones: no room for a batch of %u tokens: the budget is %.0f MiB below zero with nothing left to give (%s): "
            "the batch is not run\n", __func__, n_tokens, deficit / 1048576.0, steps.empty() ? "the expert cache empty, the smallest "
            "ubatch, no staging area, no flex step" : steps.c_str());
        return false;
    }
    LLAMA_LOG_ERROR("%s: zones: no admission for a batch of %u tokens after 64 rounds: the batch is not run\n", __func__, n_tokens);
    return false;
}

bool llama_context::ub_measure(uint32_t n_tokens, size_t & comp, size_t & rt, std::string * op) {
    ggml_backend_dev_t dev = zones_dev();
    if (!dev || !memory || !sched) {
        return false;
    }
    ggml_backend_sched_synchronize(sched.get());
    auto mctx = memory->init_full();
    if (!mctx) {
        return false;
    }
    sched_need_reserve = true; // the measure resets the scheduler
    std::vector<size_t> sizes(backend_ptrs.size(), 0);
    const uint32_t n_seqs = cparams.n_seq_max;
    const uint32_t n_tok  = std::max(n_tokens, n_seqs);
    ggml_cgraph * gf = graph_reserve(n_tok, n_seqs, std::min(n_tok, cparams.n_outputs_max), mctx.get(), true, sizes.data());
    if (!gf) {
        return false;
    }
    comp = 0;
    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        if (ggml_backend_buft_get_device(backend_buft[i]) == dev && !ggml_backend_buft_is_host(backend_buft[i])) {
            comp += sizes[i];
        }
    }
    rt = rt_estimate(gf, op);
    return true;
}

// the ubatch planned (docs/DECISIONS.md 80, 82): the memory's ubatch part grown for it first (booked, then made: the compute
// buffer reads the memory as it will be), then its compute buffer and its temporaries measured and booked, reserved at the
// admission
bool llama_context::ub_plan(uint32_t ub) {
    if (!ub_mem_grow(ub)) {
        return false;
    }
    size_t c = 0, r = 0;
    std::string op;
    if (!ub_measure(ub, c, r, &op)) {
        return false;
    }
    ub_cur = ub;
    sched_need_reserve = true;
    const size_t now = zones_device_compute_bytes();
    if (zones_headroom_set) {
        zones_headroom -= (int64_t) c - (int64_t) zones_compute_bytes;
        zones_compute_bytes = c;
    }
    comp_plan = c;
    comp_grow = c > now ? c - now : 0;
    gen_big_bytes = c;
    gen_big_bound = r;
    gen_big_op    = op;
    rt_set(r, op);
    return true;
}

// what an ubatch of n tokens needs of every device allocation whose size follows the ubatch (docs/DECISIONS.md 82): the
// compute buffer and the temporaries' bound measured on its graph (the arena booked for it as rt_set does, with the fixed
// part), the memory's ubatch part (what each part says it adds: a SWA K/V its window and the ubatch, the others nothing),
// the prompt's staging area if an ubatch this large uses it. One rule for all: no part is capped on its own
bool llama_context::ub_cost_of(uint32_t n_tokens, ub_cost & c, std::string * op) {
    ggml_backend_dev_t dev = zones_dev();
    c = ub_cost();
    if (!memory) {
        return false;
    }
    c.mem = memory->ubatch_need(n_tokens);
    if (c.mem == SIZE_MAX) {
        return false; // the memory cannot take an ubatch this large (a part made at the load that does not grow)
    }
    if (!ub_measure(n_tokens, c.comp, c.rt, op)) {
        return false;
    }
    if (rt_has_pool(dev)) {
        c.arena = (size_t) ((double) c.rt*rt_factor) + c.rt/16 + ((size_t) 4 << 20) + rt_fixed();
    }
    if (ecache && !ecache->released() && ecache->stage_wanted(n_tokens)) {
        c.stage = ecache->stage_need();
    }
    return true;
}

// what those allocations hold now (the compute buffer, the temporaries, the staging area): an ubatch's need replaces it
int64_t llama_context::ub_held() const {
    ggml_backend_dev_t dev = zones_dev();
    const int64_t comp  = zones_headroom_set ? (int64_t) zones_compute_bytes : (int64_t) zones_device_compute_bytes();
    const int64_t rt    = rt_has_pool(dev) ? (int64_t) std::max(rt_pool_now(dev), rt_est) : 0;
    const int64_t stage = ecache ? (int64_t) ecache->stage_bytes() : 0;
    return comp + rt + stage;
}

// the memory's ubatch part grown for an ubatch of n tokens (docs/DECISIONS.md 82): booked before it is made, the room from
// the expert cache (whole layers) and the flex steps as for any allocation; false if there is no room or it cannot grow
bool llama_context::ub_mem_grow(uint32_t n_tokens) {
    if (!memory) {
        return true;
    }
    const size_t need = memory->ubatch_need(n_tokens);
    if (need == 0) {
        return true;
    }
    if (need == SIZE_MAX || parked || model.no_alloc()) {
        return false;
    }
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    const int64_t keep = ecache && !ecache->released() && ecache->bytes() > 0 ? (int64_t) ecache->reserve() : 0;
    if (zones_headroom_set) {
        zones_clamp(false);
        for (int i = 0; i < 8 && zones_headroom - keep < (int64_t) need; ++i) {
            if (!zones_take((int64_t) need - (zones_headroom - keep))) {
                break;
            }
        }
        if (zones_headroom - keep < (int64_t) need) {
            LLAMA_LOG_WARN("%s: zones: no room for the memory's ubatch part of %u tokens (%.0f MiB, the budget %.0f MiB)\n", __func__,
                n_tokens, need / 1048576.0, (zones_headroom - keep) / 1048576.0);
            return false;
        }
    } else {
        int64_t real = 0;
        if (zones_measure(real) && real - keep < (int64_t) need && ecache && !ecache->released()) {
            ecache_fit(real - keep - (int64_t) need, "the memory's ubatch part needs room");
        }
        if (zones_measure(real) && real - keep < (int64_t) need) {
            LLAMA_LOG_WARN("%s: zones: no room for the memory's ubatch part of %u tokens (%.0f MiB, %.0f MiB free)\n", __func__,
                n_tokens, need / 1048576.0, std::max<int64_t>(0, real - keep) / 1048576.0);
            return false;
        }
    }
    const size_t held = memory->ubatch_held();
    if (!memory->ubatch_grow(n_tokens)) {
        return false;
    }
    const size_t grown = memory->ubatch_held() > held ? memory->ubatch_held() - held : 0;
    if (zones_headroom_set) {
        zones_headroom -= (int64_t) grown;
    }
    ub_mem_grown += grown;
    gf_res_prev_active = nullptr;
    sched_need_reserve = true;
    return true;
}

// the generation: the memory's ubatch part back to n_ubatch once the cells in use allow it (a SWA K/V: when the window has
// moved past the prompt's last ubatch), its room to the expert cache (docs/DECISIONS.md 82)
void llama_context::ub_mem_trim() {
    if (ub_mem_grown == 0 || !memory || parked || model.no_alloc()) {
        return;
    }
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    const size_t freed = memory->ubatch_trim(cparams.n_ubatch);
    if (freed == 0) {
        return;
    }
    ub_mem_grown = 0;
    if (zones_headroom_set) {
        zones_headroom += (int64_t) freed;
        zones_retry_put_back = true;
    }
    gf_res_prev_active = nullptr;
    sched_need_reserve = true;
}

// a prompt batch (docs/DECISIONS.md 78, 80, 82): the ubatch its device allocations are booked for. Each candidate (the whole
// batch, then halves, multiples of 256, down to the current one) costs what ub_cost_of measures; it fits the budget as it is,
// or with some of the expert cache. The cache's bytes a prompt takes are not free: every ubatch uploads the experts the
// device does not hold (the staging area, the op offload), so a taken byte is uploaded once per ubatch and once more when
// the cache grows back in the generation; a larger ubatch uploads the uncached experts fewer times. Both go over the same
// bus, so the plan uploading the fewest bytes is the fastest: n_ub*(uncached + taken) + taken, the least wins (a tie: the
// larger ubatch). No ratio and no cap of its own: LLAMA_EXPERT_CACHE_PROMPT_UBATCH caps the ubatch for an A/B only.
// Planned and booked here: the memory's part grows now, the admission makes the rest of the room and reserves it
void llama_context::ecache_prompt_ubatch(uint32_t n_tokens) {
    // LLAMA_EXPERT_CACHE_PROMPT_ADAPT=0: the ubatch as given (the A/B)
    const char * adapt = getenv("LLAMA_EXPERT_CACHE_PROMPT_ADAPT");
    if (!ecache || ecache->released() || parked || model.no_alloc() || cparams.training || !memory ||
            (int64_t) n_tokens <= llama_expert_cache::max_batch() || (adapt && strcmp(adapt, "0") == 0)) {
        return;
    }
    const uint32_t cap_env = getenv("LLAMA_EXPERT_CACHE_PROMPT_UBATCH") ?
        (uint32_t) std::max(0, atoi(getenv("LLAMA_EXPERT_CACHE_PROMPT_UBATCH"))) : 0;
    uint32_t cap = std::min(cparams.n_batch, cparams.n_ctx);
    if (cap_env > 0) {
        cap = std::min(cap, std::max(cap_env, cparams.n_ubatch));
    }
    const uint32_t base = std::min(cparams.n_ubatch, cap);
    const uint32_t cur  = ub_split();
    const uint32_t want = std::max(base, std::min<uint32_t>(cap, GGML_PAD(std::min(n_tokens, cap), 256)));
    ggml_backend_dev_t dev = zones_dev();
    if (!dev) {
        return;
    }
    // the room the ubatch's allocations have without the cache: the free budget (less the reserve the cache keeps for the
    // device's other users) and what they hold now
    int64_t free_now = 0;
    if (zones_headroom_set) {
        free_now = zones_headroom;
    } else if (!zones_measure(free_now)) {
        // nothing measures the device (or the test aid fixes the budget): the device's figure, the test aid's budget
        size_t f = 0, t = 0;
        ggml_backend_dev_memory(dev, &f, &t);
        free_now = (int64_t) f - (int64_t) zones_vram_margin - rt_pending() - comp_pending();
        if (const char * env = getenv("LLAMA_ZONES_HEADROOM_MIB")) {
            free_now = (int64_t) atoll(env)*1024*1024;
        }
    }
    const int64_t avail0 = free_now - (int64_t) ecache->reserve() + ub_held();
    const int64_t cache  = (int64_t) ecache->bytes();
    const int64_t unc    = std::max<int64_t>(0, (int64_t) ecache->all_bytes() - cache);
    auto n_ub_of = [&](uint32_t n) { return (int64_t) ((n_tokens + n - 1)/n); };

    std::string why;
    uint32_t chosen = cur;
    ub_cost cc;
    int64_t take = 0, best_up = INT64_MAX, up0 = -1;
    uint32_t n0 = 0;
    if (want > cur || (want < cur/2 && want >= base)) {
        for (uint32_t n = want; ; ) {
            ub_cost c;
            if (ub_cost_of(n, c)) {
                const int64_t need = (int64_t) c.need();
                const int64_t b    = std::max<int64_t>(0, need - avail0);
                if (b <= cache || n <= cur) {
                    const int64_t up = n_ub_of(n)*(unc + b) + b;
                    if (up < best_up) {
                        best_up = up;
                        chosen  = n;
                        take    = b;
                        cc      = c;
                    }
                    if (b == 0) {
                        // fits without the cache: a smaller ubatch uploads more, the search ends
                        n0  = n;
                        up0 = up;
                        break;
                    }
                } else if (why.empty()) {
                    why = format("; no room for %u: %.0f MiB needed (the compute buffer %.0f, the temporaries %.0f, the memory's "
                        "ubatch part %.1f, the staging area %.0f MiB), %.0f MiB with all %.0f MiB of the expert cache", n,
                        need / 1048576.0, c.comp / 1048576.0, c.arena / 1048576.0, c.mem / 1048576.0, c.stage / 1048576.0,
                        (avail0 + cache) / 1048576.0, cache / 1048576.0);
                }
            } else if (why.empty()) {
                why = format("; no ubatch of %u: the memory cannot take it", n);
            }
            if (n <= cur && want > cur) {
                break;
            }
            const uint32_t next = std::max(GGML_PAD(n/2, 256), want > cur ? cur : base);
            if (next >= n) {
                break;
            }
            n = next;
        }
    }
    std::string plan;
    if (take > 0) {
        plan = format("; the expert cache gives %.0f MiB for it: %.0f MiB uploaded for the prompt and the cache's growth back", take / 1048576.0,
            best_up / 1048576.0);
        plan += n0 > 0 ? format(" against %.0f MiB in ubatches of %u without it", up0 / 1048576.0, n0) : " (no ubatch fits without it)";
    } else if (n0 > 0 && n0 < want && chosen == n0) {
        plan = format("; the expert cache keeps its experts: a larger ubatch would upload more");
    }
    if (chosen != cur && !ub_plan(chosen)) {
        why += format("; the ubatch of %u not planned (the memory's ubatch part did not grow)", chosen);
        cc = ub_cost();
    }
    const uint32_t ub = ub_split();
    const uint32_t n_ub = (n_tokens + ub - 1)/ub;
    if (n_ub > 1 || ub != ub_last_logged || !why.empty()) {
        ub_last_logged = ub;
        LLAMA_LOG_INFO("%s: expert cache: the prompt of %u tokens in ubatches of %u tokens (%u ubatches; the compute buffer %.0f MiB, "
            "the runtime temporaries %.0f MiB booked, the memory's ubatch part %.1f MiB, the staging area %.0f MiB%s%s)\n", __func__,
            n_tokens, ub, n_ub, (comp_plan > 0 && sched_need_reserve ? comp_plan : zones_device_compute_bytes()) / 1048576.0,
            rt_est / 1048576.0, memory->ubatch_held() / 1048576.0, std::max(ecache->stage_bytes(), cc.stage) / 1048576.0,
            plan.c_str(), why.c_str());
    }
}

void llama_context::sched_split_stage(ggml_backend_t backend, ggml_cgraph * graph, int split_id, void * user_data) {
    GGML_UNUSED(split_id);
    auto * lctx = static_cast<llama_context *>(user_data);
    if (lctx->ecache) {
        lctx->ecache->stage_split(backend, graph);
    }
}

// the op profile of one ubatch (LLAMA_OP_PROFILE): every split on its own, each op timed on the device where the backend can
// (CUDA/HIP: events around each op, no graphs), else each node alone on the host; per op type, per node name (the layer
// index left out), per split. A split's time outside its ops: the launches, the waits (an upload, the CPU helper's result)
void llama_context::op_profile_report(const char * what, uint32_t n_tokens, int64_t wall_us) {
    const ggml_backend_sched_op_time    * ops    = nullptr;
    const ggml_backend_sched_split_time * splits = nullptr;
    int n_splits = 0;
    const int n_ops = ggml_backend_sched_get_op_times(sched.get(), &ops, &splits, &n_splits);
    if (n_ops == 0 && n_splits == 0) {
        return;
    }
    const int n_b = ggml_backend_sched_get_n_backends(sched.get());
    auto bname = [&](int id) {
        return id >= 0 && id < n_b ? ggml_backend_name(ggml_backend_sched_get_backend(sched.get(), id)) : "?";
    };
    struct agg { double ms = 0, gap = 0; int n = 0, nodes = 0; bool dev = false; };
    std::map<std::string, agg> by_op, by_name;
    double dev_ms = 0, host_ms = 0, gap_ms = 0;
    for (int i = 0; i < n_ops; ++i) {
        const auto & r = ops[i];
        const std::string be = bname(r.backend_id);
        std::string op = std::string(ggml_op_name((ggml_op) r.op)) + (r.n_nodes > 1 ? format(" (fused %d)", r.n_nodes) : "") + " @" + be;
        // the name without the layer index (attn_norm-12 -> attn_norm)
        std::string nm = r.name;
        const size_t dash = nm.find_last_of('-');
        if (dash != std::string::npos && dash + 1 < nm.size() && nm.find_first_not_of("0123456789", dash + 1) == std::string::npos) {
            nm.resize(dash);
        }
        nm += " @" + be;
        for (auto * a : { &by_op[op], &by_name[nm] }) {
            a->ms += r.ms; a->gap += r.gap_ms; a->n++; a->nodes += r.n_nodes; a->dev = r.on_device != 0;
        }
        (r.on_device ? dev_ms : host_ms) += r.ms;
        gap_ms += r.gap_ms;
    }
    double s_copy = 0, s_wall = 0, s_ops = 0;
    for (int i = 0; i < n_splits; ++i) {
        s_copy += splits[i].copy_ms;
        s_wall += splits[i].wall_ms;
        s_ops  += splits[i].op_ms;
    }
    LLAMA_LOG_INFO("op_profile: %s (%u tokens): %.2f ms with every split on its own; %d splits: compute %.2f ms (the ops %.2f ms: "
        "device-timed %.2f ms, the device idle between them %.2f ms; host-timed %.2f ms), outside the ops %.2f ms (launches, waits), "
        "input copies %.2f ms; %d op records\n", what, n_tokens, wall_us / 1000.0, n_splits, s_wall, s_ops, dev_ms, gap_ms, host_ms,
        std::max(0.0, s_wall - s_ops), s_copy, n_ops);
    auto top = [&](const std::map<std::string, agg> & m, const char * title, size_t n_max) {
        std::vector<std::pair<std::string, agg>> v(m.begin(), m.end());
        std::sort(v.begin(), v.end(), [](const auto & a, const auto & b) { return a.second.ms > b.second.ms; });
        for (size_t i = 0; i < v.size() && i < n_max; ++i) {
            const auto & a = v[i].second;
            LLAMA_LOG_INFO("op_profile: %s: %s %-48s %8.3f ms %5.1f%% in %4d (%.3f ms each, %d nodes)%s\n", what, title, v[i].first.c_str(),
                a.ms, s_ops > 0 ? 100.0*a.ms/s_ops : 0.0, a.n, a.ms / std::max(1, a.n), a.nodes,
                a.dev ? format(", device idle before them %.3f ms", a.gap).c_str() : " (host-timed)");
        }
        if (v.size() > n_max) {
            double rest = 0;
            int n_rest = 0;
            for (size_t i = n_max; i < v.size(); ++i) {
                rest += v[i].second.ms;
                n_rest += v[i].second.n;
            }
            LLAMA_LOG_INFO("op_profile: %s: %s %-48s %8.3f ms %5.1f%% in %4d\n", what, title, "(the rest)", rest,
                s_ops > 0 ? 100.0*rest/s_ops : 0.0, n_rest);
        }
    };
    top(by_op, "by op:  ", 24);
    top(by_name, "by name:", 32);
    // the splits: every one if few, else the slowest; their sum per backend
    std::vector<int> idx(n_splits);
    for (int i = 0; i < n_splits; ++i) {
        idx[i] = i;
    }
    if (n_splits > 24) {
        std::sort(idx.begin(), idx.end(), [&](int a, int b) { return splits[a].wall_ms + splits[a].copy_ms > splits[b].wall_ms + splits[b].copy_ms; });
        idx.resize(16);
        std::sort(idx.begin(), idx.end());
    }
    for (int i : idx) {
        const auto & st = splits[i];
        LLAMA_LOG_INFO("op_profile: %s: split %3d on %-8s %4d nodes from %-28s compute %7.3f ms (ops %7.3f, outside %6.3f), input copies "
            "%6.3f ms (%d inputs)\n", what, st.split_id, bname(st.backend_id), st.n_nodes, st.first, st.wall_ms, st.op_ms,
            std::max(0.0f, st.wall_ms - st.op_ms), st.copy_ms, st.n_inputs);
    }
    for (int b = 0; b < n_b; ++b) {
        int n = 0;
        double w = 0, o = 0, c = 0;
        for (int i = 0; i < n_splits; ++i) {
            if (splits[i].backend_id == b) {
                n++; w += splits[i].wall_ms; o += splits[i].op_ms; c += splits[i].copy_ms;
            }
        }
        if (n > 0) {
            LLAMA_LOG_INFO("op_profile: %s: %s: %d splits, compute %.3f ms (ops %.3f, outside the ops %.3f: %.3f ms per split), input "
                "copies %.3f ms%s\n", what, bname(b), n, w, o, std::max(0.0, w - o), std::max(0.0, w - o) / n, c,
                n_splits > 24 && b == 0 ? format("; the %d slowest of %d splits above", (int) idx.size(), n_splits).c_str() : "");
        }
    }
}

void llama_context::zones_compute_booked() {
    // the compute buffer on the device is reserved again for the current KV size: the budget books the change; a smaller
    // one is memory back, the flex steps that are off are tried again after the reservation
    const size_t bytes = zones_device_compute_bytes();
    if (!gen_small) {
        gen_big_bytes = bytes; // the large reservation (the one a prompt needs)
    }
    if (zones_headroom_set && bytes != zones_compute_bytes) {
        const int64_t delta = (int64_t) bytes - (int64_t) zones_compute_bytes;
        zones_headroom -= delta;
        if (std::llabs(delta) >= ((int64_t) 16 << 20)) {
            LLAMA_LOG_INFO("%s: zones: compute buffer %.0f -> %.0f MiB, budget %.0f MiB\n", __func__,
                zones_compute_bytes / 1048576.0, bytes / 1048576.0, zones_headroom / 1048576.0);
        }
        zones_retry_put_back = delta < 0;
    }
    zones_compute_bytes = bytes;
    zones_internal_booked();
}

// the free VRAM by the kernel driver (amdgpu sysfs: mem_info_vram_total - mem_info_vram_used) of the card whose total is closest
// to total (within 1/16); false if there is none (not Linux, not amdgpu)
static bool zones_sysfs_free(size_t total, size_t & free_out) {
#if defined(__linux__)
    size_t best = SIZE_MAX;
    for (int c = 0; c < 16; ++c) {
        unsigned long long t = 0, u = 0;
        const std::string base = "/sys/class/drm/card" + std::to_string(c) + "/device/mem_info_vram_";
        FILE * ft = fopen((base + "total").c_str(), "r");
        FILE * fu = ft ? fopen((base + "used").c_str(), "r") : nullptr;
        const bool ok = ft && fu && fscanf(ft, "%llu", &t) == 1 && fscanf(fu, "%llu", &u) == 1 && u <= t;
        if (fu) { fclose(fu); }
        if (ft) { fclose(ft); }
        const size_t diff = (size_t) (t > total ? t - total : total - t);
        if (ok && diff <= total/16 && diff < best) {
            best     = diff;
            free_out = (size_t) (t - u);
        }
    }
    return best != SIZE_MAX;
#else
    GGML_UNUSED(total);
    GGML_UNUSED(free_out);
    return false;
#endif
}

ggml_backend_dev_t llama_context::zones_dev() const {
    const auto flex = model.flex_layers();
    if (!flex.empty()) {
        return model.flex_gpu_dev(flex.front());
    }
    for (const auto & b : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
        if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            return dev;
        }
    }
    return nullptr;
}

size_t llama_context::zones_clamp(bool up, bool rest) {
    ggml_backend_dev_t dev = zones_dev();
    if (!dev) {
        return 0;
    }
    size_t dev_free = 0, dev_total = 0;
    ggml_backend_dev_memory(dev, &dev_free, &dev_total);
    // the kernel's own figure where there is one: the booked free memory is checked against it, the lower one counts
    size_t sys_free = 0;
    const bool sys = zones_sysfs_free(dev_total, sys_free);
    // a backend that does not measure (the free memory it reports is the total): the driver figure does not count
    const bool drv = zones_mem_measured(dev);
    if (!drv && !sys) {
        // nothing measures the device: the budget follows the booking only
        return zones_booked_free(dev);
    }
    const int64_t booked = zones_headroom + (int64_t) zones_vram_margin;
    if (!rest && sys && std::llabs(booked - (int64_t) sys_free) > (int64_t) zones_vram_margin/2) {
        LLAMA_LOG_WARN("%s: zones: the booked free memory (%.0f MiB) is off from the device: driver %.0f MiB, sysfs %.0f MiB\n", __func__,
            booked / 1048576.0, dev_free / 1048576.0, sys_free / 1048576.0);
    }
    const size_t free_real = sys ? (drv ? std::min(dev_free, sys_free) : sys_free) : dev_free;
    const int64_t real = (int64_t) free_real - (int64_t) zones_vram_margin - rt_pending() - comp_pending();
    if ((real < zones_headroom || (up && real > zones_headroom)) && !getenv("LLAMA_ZONES_HEADROOM_MIB")) {
        // at rest only a change of 64 MiB or more is logged
        if (!rest || std::llabs(real - zones_headroom) >= ((int64_t) 64 << 20)) {
            LLAMA_LOG_INFO("%s: zones: budget %.0f -> %.0f MiB (measured free %.0f MiB: driver %.0f, sysfs %s; margin %.0f MiB%s)\n", __func__,
                zones_headroom / 1048576.0, real / 1048576.0, free_real / 1048576.0, dev_free / 1048576.0,
                sys ? std::to_string(sys_free >> 20).c_str() : "-", zones_vram_margin / 1048576.0, rest ? ", at rest" : "");
        }
        zones_headroom = real;
    }
    return free_real;
}

llama_kv_cache * llama_context::zones_kv() const {
    return zones_parts(memory.get()).kv;
}

bool llama_context::zones_mem_measured(ggml_backend_dev_t dev) {
    if (zones_measured >= 0) {
        return zones_measured != 0;
    }
    // a backend tells whether ggml_backend_dev_memory measures (Vulkan without VK_EXT_memory_budget reports the heap size);
    // without the query it is a measurement (CUDA/HIP)
    bool measured = true;
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto fn = reg ? (bool (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_memory_measured") : nullptr;
    if (fn) {
        measured = fn(dev);
    }
    zones_measured = measured ? 1 : 0;
    if (!measured) {
        size_t sys_free = 0, dev_free = 0, dev_total = 0;
        ggml_backend_dev_memory(dev, &dev_free, &dev_total);
        const bool sys = zones_sysfs_free(dev_total, sys_free);
        LLAMA_LOG_WARN("%s: zones: %s does not measure its free memory (no memory budget): the budget follows %s\n", __func__,
            ggml_backend_dev_name(dev), sys ? "the kernel's sysfs figure" : "the booking only (the device total minus the model weights, the K/V and the compute buffers on it)");
    }
    return measured;
}

size_t llama_context::zones_booked_free(ggml_backend_dev_t dev) const {
    size_t dev_free = 0, dev_total = 0;
    ggml_backend_dev_memory(dev, &dev_free, &dev_total);
    size_t used = 0;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        if (ggml_backend_buft_get_device(buft) == dev && !ggml_backend_buft_is_host(buft)) {
            used += size;
        }
    }
    const auto parts = zones_parts(memory.get());
    std::vector<const llama_kv_cache *> kvs;
    if (parts.kv) {
        kvs.push_back(parts.kv);
    }
    for (const auto & [name, part] : parts.fixed) {
        if (const auto * kv = dynamic_cast<const llama_kv_cache *>(part)) {
            kvs.push_back(kv);
        }
    }
    for (const auto * kv : kvs) {
        used += (size_t) kv->get_size() * kv->cell_bytes(true);
    }
    if (sched) {
        for (const auto & b : backends) {
            if (ggml_backend_get_device(b.get()) == dev) {
                used += ggml_backend_sched_get_buffer_size(sched.get(), b.get());
            }
        }
    }
    used += zones_internal_now(dev);
    return dev_total > used ? dev_total - used : 0;
}

// device memory the backend holds outside the ggml buffers' sizes (ggml_backend_dev_internal_memory: Vulkan's own graph
// buffers and the sparse chunk rounding); 0 without the query (CUDA/HIP)
size_t llama_context::zones_internal_query(ggml_backend_dev_t dev) {
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto fn = reg ? (size_t (*)(ggml_backend_dev_t)) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_internal_memory") : nullptr;
    return fn ? fn(dev) : 0;
}

// the change of that memory is booked like the compute buffer (a smaller one is memory back: the flex steps are tried again)
void llama_context::zones_internal_booked() {
    ggml_backend_dev_t zdev = zones_dev();
    const size_t bytes = zones_internal_now(zdev);
    if (zones_headroom_set && bytes != zones_internal_bytes) {
        const int64_t delta = (int64_t) bytes - (int64_t) zones_internal_bytes;
        zones_headroom -= delta;
        if (std::llabs(delta) >= ((int64_t) 16 << 20)) {
            LLAMA_LOG_INFO("%s: zones: backend buffers outside the ggml buffers %.0f -> %.0f MiB, budget %.0f MiB%s\n", __func__,
                zones_internal_bytes / 1048576.0, bytes / 1048576.0, zones_headroom / 1048576.0, rt_has_pool(zdev) ?
                format(" (the runtime temporaries: the pools hold %.0f MiB, the estimate for the ubatch %.0f MiB)",
                    rt_pool_now(zdev) / 1048576.0, rt_est / 1048576.0).c_str() : "");
        }
        if (delta < 0) {
            zones_retry_put_back = true;
        }
    }
    zones_internal_bytes = bytes;
}

size_t llama_context::zones_layer_kv_bytes(int il) const {
    const auto parts = zones_parts(memory.get());
    size_t res = parts.kv ? parts.kv->layer_bytes(il) : 0;
    for (const auto & [name, part] : parts.fixed) {
        if (const auto * kv = dynamic_cast<const llama_kv_cache *>(part)) {
            res += kv->layer_bytes(il);
        }
    }
    return res;
}

//
// expert cache (docs/DECISIONS.md 72)
//

ggml_backend_t llama_context::ecache_backend() const {
    // test aid: the CPU backend plays the device, so the mixed path runs (both sides one after the other) without a GPU
    const char * test = getenv("LLAMA_EXPERT_CACHE_TEST_DEVICE");
    if (test && strcmp(test, "cpu") == 0) {
        return backend_cpu;
    }
    for (const auto & b : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
        if (dev && (ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_GPU || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_IGPU)) {
            return b.get();
        }
    }
    return nullptr;
}

void llama_context::ecache_init() {
    if (!llama_expert_cache_params::enabled()) {
        if (model.hparams.n_expert > 0) {
            LLAMA_LOG_INFO("%s: expert cache: off (LLAMA_EXPERT_CACHE=0): the whole-layer placement\n", __func__);
        }
        return;
    }
    if (model.hparams.n_expert == 0 || model.no_alloc() || moe_cache) {
        return;
    }
    ggml_backend_t dev = ecache_backend();
    if (!dev) {
        return;
    }
    auto ec = std::make_unique<llama_expert_cache>(model, dev, llama_moe_model_ident(model).id, llama_expert_cache_params::from_env());
    if (!ec->usable()) {
        LLAMA_LOG_INFO("%s: expert cache: no MoE layer keeps its experts in host memory, the cache is off\n", __func__);
        return;
    }
    ecache = std::move(ec);
}

void llama_context::ecache_restore() {
    if (!ecache || !ecache->released()) {
        return;
    }
    ggml_backend_t dev = ecache_backend();
    if (!dev || !ecache->restore(dev)) {
        LLAMA_LOG_WARN("%s: expert cache: its tables did not fit the device, the experts run on the CPU until the next unpark\n", __func__);
        return;
    }
    ecache_static_done = false;
    gf_res_prev_active = nullptr;
}

bool llama_context::ecache_below_max() const {
    return ecache && !ecache->released() && ecache->bytes() + ecache->min_step() <= ecache->max_bytes() &&
        (ecache->bytes() == 0 || ecache->min_step() > 0);
}

size_t llama_context::ecache_fit(int64_t room, const char * why, bool exact) {
    if (!ecache || ecache->released()) {
        return 0;
    }
    const size_t cur = ecache->bytes();
    const size_t max = ecache->max_bytes();
    if (room > 0 && (cur >= max || (size_t) room < ecache->min_step())) {
        return cur; // full, or not one more expert
    }
    // hysteresis (docs/DECISIONS.md 73): a growth leaves a step free (the K/V takes it first) and comes only with a step or more
    // on top (or to fill the cache); a shrink frees at least a step. A small change reallocates nothing, and the room a shrink
    // makes is not taken back by the next growth
    const int64_t step = (int64_t) ecache->step();
    // exact: the room as it is (the generation's smaller compute buffer: it comes back for the next prompt, no hysteresis)
    if (room > 0 && !exact) {
        const bool fills = cur + (size_t) room >= max;
        if (!fills && room < 2*step) {
            return cur;
        }
        room = fills ? room : room - step;
    }
    const int64_t target = room >= 0 ? (int64_t) cur + room :
        std::max<int64_t>(0, (int64_t) cur - std::max<int64_t>(-room, step));
    // the banks change: nothing may still read them
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    // a large batch (a prompt): a shrink drops whole layers, nothing is uploaded again (its batches upload the experts anyway)
    const size_t now = ecache->resize((size_t) target, why, ecache_prompt);
    if (now != cur) {
        gf_res_prev_active = nullptr;
        moe_trace_placement("cache"); // the trace: the counts after this go with the new content
    }
    return now;
}

void llama_context::ecache_static_step() {
    // without the zones' budget (no dynamic KV) the cache takes the free device memory minus the margin, at the first batch
    // and at the start of a request when it shrank or after an unpark
    if (!ecache || ecache->released() || parked || ecache_static_done) {
        return;
    }
    ecache_static_done = true;
    int64_t real = 0;
    if (!zones_measure(real)) {
        // nothing measures the device (or the test aid fixes it): the test aid's budget, else the whole cache
        const char * env = getenv("LLAMA_ZONES_HEADROOM_MIB");
        real = env ? (int64_t) atoll(env) * 1024 * 1024 - (int64_t) ecache->bytes() : (int64_t) ecache->max_bytes();
    }
    // the measure leaves out the runtime temporaries of the reserved ubatch the pools do not hold yet (docs/DECISIONS.md 79)
    ecache_fit(real - (int64_t) ecache->reserve(), "the free device memory");
}

size_t llama_context::ecache_resize(size_t bytes) {
    if (!ecache || ecache->released()) {
        return 0;
    }
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    const size_t cur = ecache->bytes();
    const size_t now = ecache->resize(bytes, "requested");
    if (now != cur) {
        gf_res_prev_active = nullptr;
        moe_trace_placement("cache");
    }
    ecache_static_done = true; // the request stands until the zone rule or an unpark sizes it again
    return now;
}

void llama_context::ecache_report(int slot, int task) {
    if (ecache) {
        ecache->report(slot, task);
    }
    // the old placement (or a context without the expert cache): the timed token split by split (the cache prints its own)
    if (tok_have_bd && (!ecache || ecache->released())) {
        const auto & bd = tok_bd;
        const double wall  = tok_bd_wall_us / 1000.0;
        const double other = (bd.dev_us + bd.dev_copy_us + bd.cpu_us + bd.cpu_copy_us) / 1000.0;
        LLAMA_LOG_INFO("llama_context: slot %d, task %d: a token, every split on its own: %.2f ms = the device splits %.2f ms in %d splits "
            "(%.3f ms per split) + their input copies %.2f ms + the CPU splits %.2f ms in %d + the rest %.2f ms (the host side between the "
            "splits); %d splits; an overlapped token: %.2f ms%s", slot, task, wall, bd.dev_us / 1000.0, bd.n_dev,
            bd.n_dev ? bd.dev_us / 1000.0 / bd.n_dev : 0.0, bd.dev_copy_us / 1000.0, (bd.cpu_us + bd.cpu_copy_us) / 1000.0, bd.n_cpu,
            std::max(0.0, wall - other), tok_splits, tok_wall_us / 1000.0, "\n");
    }
    // the prompt's op offload: the experts uploaded, copied on the device (the cached ones, LLAMA_EXPERT_CACHE_PROMPT_BANKS=0),
    // the waits for the ids
    if (pp_readbacks > 0) {
        LLAMA_LOG_INFO("llama_context: slot %d, task %d: the prompt's op offload: %.0f MiB of experts uploaded, %.0f MiB copied on the device, "
            "%llu id readbacks (%.1f ms)\n", slot, task, pp_up_bytes / 1048576.0, pp_d2d_bytes / 1048576.0,
            (unsigned long long) pp_readbacks, pp_readback_us / 1000.0);
    }
    pp_up_bytes = pp_d2d_bytes = pp_readbacks = 0;
    pp_readback_us = 0;
    if (tok_dev_ops > 0 || tok_cpu_ops > 0) {
        LLAMA_LOG_INFO("llama_context: slot %d, task %d: a token: %d splits, %d device ops, %d CPU ops%s%s", slot, task, tok_splits,
            tok_dev_ops, tok_cpu_ops, tok_ops[0] >= 0 ? format("; the device ran %lld ops in %lld host launches (%lld graph launches, "
            "%lld ops launched alone)", (long long) tok_ops[0], (long long) tok_ops[1], (long long) tok_ops[2],
            (long long) (tok_ops[1] - tok_ops[2])).c_str() : "", "\n");
    }
    tok_have_bd     = false;
    tok_timing_next = true; // the first generated token of the next request
    op_prof_gen_next    = op_prof_gen; // and its op timing
    op_prof_prompt_next = op_prof_prompt;
    tok_dev_ops = tok_cpu_ops = 0;
    tok_ops[0] = -1;
}

bool llama_context::tok_op_counts(int64_t * out) {
    if (!tok_op_checked) {
        tok_op_checked = true;
        for (const auto & b : backends) {
            ggml_backend_dev_t d = ggml_backend_get_device(b.get());
            if (!d || ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) {
                continue;
            }
            auto * fn = (void (*)(ggml_backend_t, int64_t *)) ggml_backend_reg_get_proc_address(ggml_backend_dev_backend_reg(d),
                "ggml_backend_get_op_counts");
            if (fn) {
                tok_op_counts_fn = fn;
                tok_op_backend   = b.get();
                break;
            }
        }
    }
    if (!tok_op_counts_fn) {
        return false;
    }
    tok_op_counts_fn(tok_op_backend, out);
    return true;
}

void llama_context::zones_static(size_t extra) {
    // the flex band was sized from the K/V of the initial size; the static K/V needs extra more device memory: the same
    // order as the zone rule (experts first, closest to the CPU first), until it is freed (no budget yet, it is not booked)
    const int64_t h0 = zones_headroom;
    size_t freed = 0;
    int n_off = 0;
    while (freed < extra && zones_take()) {
        freed = (size_t) (zones_headroom - h0);
        n_off++;
    }
    zones_headroom = h0;
    if (extra > 0 && !model.flex_layers().empty()) {
        LLAMA_LOG_INFO("%s: zones: static KV, %.0f MiB more on the device than at the initial size: %d flex steps off (%.0f MiB)%s\n", __func__,
            extra / 1048576.0, n_off, freed / 1048576.0, freed < extra ? ", no flex layer left" : "");
        zones_log_state("static KV");
    }
}

void llama_context::zones_log_state(const char * what) {
    const auto parts = zones_parts(memory.get());
    auto * kv = parts.kv;
    // the parts that keep their size, on the device
    std::string fixed;
    for (const auto & [name, part] : parts.fixed) {
        char buf[96];
        snprintf(buf, sizeof(buf), "%s%s %.0f MiB", fixed.empty() ? "; fixed on the device: " : ", ", name, zones_dev_bytes(part) / 1048576.0);
        fixed += buf;
    }
    size_t w_gpu = 0;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        if (dev && ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU && !ggml_backend_buft_is_host(buft)) {
            w_gpu += size;
        }
    }
    const size_t w_all = std::max(model.size(), w_gpu);

    // the flex layers that are off, and the whole layers with only their experts off, as ranges
    const auto flex = model.flex_layers();
    auto ranges = [&](auto pred) {
        std::string res;
        for (size_t i = 0; i < flex.size(); ++i) {
            if (!pred(flex[i])) {
                continue;
            }
            size_t j = i;
            while (j + 1 < flex.size() && pred(flex[j + 1]) && flex[j + 1] == flex[j] + 1) {
                j++;
            }
            res += (res.empty() ? "" : ",") + std::to_string(flex[i]) + (j > i ? "-" + std::to_string(flex[j]) : "");
            i = j;
        }
        return res;
    };
    const std::string off  = ranges([&](int il) { return !model.flex_on_gpu(il); });
    const std::string exps = ranges([&](int il) { return model.flex_on_gpu(il) && model.flex_exps_off(il); });
    int n_flex_on = 0;
    for (int il : flex) {
        n_flex_on += model.flex_on_gpu(il) && !model.flex_exps_off(il);
    }

    size_t dev_free = 0, dev_total = 0;
    bool drv = true;
    if (ggml_backend_dev_t dev = zones_dev()) {
        ggml_backend_dev_memory(dev, &dev_free, &dev_total);
        drv = zones_mem_measured(dev);
    }
    size_t sys_free = 0;
    const bool sys = zones_sysfs_free(dev_total, sys_free);
    // no budget yet (static KV): booked and budget are not known; a driver that does not measure: "-"
    const std::string booked = zones_headroom_set ? std::to_string((zones_headroom + (int64_t) zones_vram_margin) >> 20) : "-";
    const std::string budget = zones_headroom_set ? std::to_string(zones_headroom / 1048576) : "-";
    const std::string drv_free = drv ? format("%.0f", dev_free / 1048576.0) : "-";
    LLAMA_LOG_INFO("%s: zones_state (%s): weights GPU %.0f MiB (%.0f%%), CPU %.0f MiB; flex %d/%zu layers on the GPU%s%s%s%s; "
        "KV %u cells (%u used, %.0f MiB on the device)%s%s; device free: booked %s, driver %s, sysfs %s MiB (budget %s MiB, margin %.0f MiB)\n",
        __func__, what,
        w_gpu / 1048576.0, w_all > 0 ? 100.0*w_gpu/w_all : 0.0, (w_all - w_gpu) / 1048576.0, n_flex_on, flex.size(),
        off.empty() ? "" : ", off: ", off.c_str(), exps.empty() ? "" : ", experts off: ", exps.c_str(), kv ? kv->get_size() : 0, kv ? kv->used_cells() : 0,
        kv ? kv->get_size()*kv->cell_bytes(true) / 1048576.0 : 0.0, fixed.c_str(),
        ecache ? ("; " + ecache->state()).c_str() : "", booked.c_str(),
        drv_free.c_str(), sys ? std::to_string(sys_free >> 20).c_str() : "-", budget.c_str(),
        zones_vram_margin / 1048576.0);
}

bool llama_context::flex_move_layer(int il, bool to_gpu, int part) {
    // the previous batch must be done; not synchronize(), that would account the queued batch in the perf stats
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    // the GPU backend of the layer, for asynchronous (DMA) copies
    ggml_backend_t backend_gpu = nullptr;
    if (!flex_test_copy_legacy) {
        for (auto & b : backends) {
            if (ggml_backend_get_device(b.get()) == model.flex_gpu_dev(il)) {
                backend_gpu = b.get();
            }
        }
    }
    // (the unpark of a move to another device: the GPU weights from the model file, the host copies are for the old one)
    if (!model.flex_move(il, to_gpu, flex_test_file || (to_gpu && park_from_file), part)) {
        return false;
    }
    placement_gen++;
    if (sched) {
        flex_set_alts(il);
    }
    // the layer's K/V follows the weights (LLAMA_FLEX_TEST_KV=0 keeps it in place, for comparison)
    // (the SWA K/V too; a recurrent state stays where it is, it is small and does not grow; not with the experts only)
    if (flex_test_kv && model.flex_whole(il) && part != LLAMA_FLEX_EXPS) {
        const auto parts = zones_parts(memory.get());
        if (parts.kv) {
            parts.kv->flex_move(il, to_gpu, backend_gpu, flex_test_copy_legacy);
            for (const auto & [name, part] : parts.fixed) {
                if (auto * kv = dynamic_cast<llama_kv_cache *>(part)) {
                    kv->flex_move(il, to_gpu, backend_gpu, flex_test_copy_legacy);
                }
            }
        } else {
            LLAMA_LOG_WARN("%s: flex: this memory type does not support moving the K/V, it stays in place\n", __func__);
        }
    }
    // the weight placement changed: build the next graph again
    gf_res_prev_active = nullptr;
    return true;
}

void llama_context::flex_set_alts(int il) {
    // a flex layer (or its experts) that is off uses its host copies for op offload, like a dual-buffer CPU layer
    for (const auto & [w, host] : model.flex_host_alts(il)) {
        ggml_backend_sched_set_weight_alt(sched.get(), w, flex_use_host ? host : nullptr);
    }
}

void llama_context::sched_reserve() {
    llama_owner_scope owner_scope(owner_name()); // the buffers it makes (docs/DECISIONS.md 64)
    if (!sched_need_reserve) {
        return;
    }

    sched_need_reserve = false;

    LLAMA_LOG_INFO("%s: reserving ...\n", __func__);

    synchronize();

    const int64_t t_start_us = ggml_time_us();

    const uint32_t n_seqs = cparams.n_seq_max;
    // generation with the expert cache: batches of up to its small batch size only (ecache_compute_mode)
    // the prompt's ubatch with the expert cache: the one chosen for the prompts (docs/DECISIONS.md 78)
    const uint32_t n_tokens = gen_small ? std::min({ cparams.n_ctx, ub_split(), std::max<uint32_t>(n_seqs, (uint32_t) llama_expert_cache::max_batch()) }) :
        std::min(cparams.n_ctx, ub_split());

    const size_t max_nodes = this->graph_max_nodes(std::min(cparams.n_ctx, cparams.n_ubatch));

    LLAMA_LOG_DEBUG("%s: max_nodes = %zu\n", __func__, max_nodes);

    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_reserve.reset(new llm_graph_result(max_nodes));
    gf_res_prev_active = nullptr;

    sched_new(max_nodes, cparams.pipeline_parallel);

    llama_memory_context_ptr mctx;
    if (memory) {
        LLAMA_LOG_DEBUG("%s: reserving full memory module\n", __func__);
        mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory module");
        }
    }

    // avoid reserving graphs with zero outputs - assume one output per sequence
    const int n_outputs = n_seqs;

    LLAMA_LOG_DEBUG("%s: worst-case: n_tokens = %d, n_seqs = %d, n_outputs = %d\n", __func__, n_tokens, n_seqs, n_outputs);

    resolve_fused_ops(mctx.get(), n_seqs);

    // reserve worst-case graph
    int n_splits_pp        = -1;
    int n_nodes_pp         = -1;
    int n_inputs_pp        = -1;
    int n_input_tensors_pp = -1;

    int n_splits_tg        = -1;
    int n_nodes_tg         = -1;
    int n_inputs_tg        = -1;
    int n_input_tensors_tg = -1;

    const uint32_t n_outputs_pp = std::min(n_tokens, cparams.n_outputs_max);

    // reserve pp (prompt processing) graph first so that buffers are only allocated once
    {
        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(),
                model.no_alloc(), model.no_alloc() ? backend_buf_exp_size.data() : nullptr);
        if (!gf) {
            if (cparams.pipeline_parallel) {
                LLAMA_LOG_WARN("%s: compute buffer allocation failed, retrying without pipeline parallelism\n", __func__);
                cparams.pipeline_parallel = false;
                sched_new(max_nodes, false);
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get());
            }
            if (!gf) {
                throw std::runtime_error("failed to allocate compute pp buffers");
            }
        }

        n_splits_pp        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_pp         = ggml_graph_n_nodes(gf);
        n_inputs_pp        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_pp = this->n_input_tensors;

        graph_has_logits = get_gf_res_reserve()->get_logits() != nullptr;
    }

    // reserve with tg (token generation) graph to get the number of splits and nodes
    if (cparams.training) {
        // no tg graph for training
        n_splits_tg = n_splits_pp;
        n_nodes_tg  = n_nodes_pp;
    } else {
        auto * gf = graph_reserve(n_seqs, n_seqs, n_seqs, mctx.get(), model.no_alloc());
        if (!gf) {
            throw std::runtime_error("failed to allocate compute tg buffers");
        }

        n_splits_tg        = ggml_backend_sched_get_n_splits(sched.get());
        n_nodes_tg         = ggml_graph_n_nodes(gf);
        n_inputs_tg        = get_gf_res_reserve()->inputs.size();
        n_input_tensors_tg = this->n_input_tensors;
    }

    // reserve again with pp graph to avoid ggml-alloc reallocations during inference
    {
        // TODO: the worst case graph is not always reached for `n_seqs > 1`
        //       need to implement a more robust mechanism that tries a few different inputs and analyzes the results
        ggml_cgraph * gf = nullptr;
        switch (model.arch) {
            case LLM_ARCH_KIMI_LINEAR:
            case LLM_ARCH_MINIMAX_01:
                // [TAG_RESERVE_DIAG_DECAY]
                // the `inp_diag_decay` tensor size scales with `n_seq_tokens^2` which
                // makes `n_seqs == 1` use more memory for the compute graph compared to `n_seqs > 1`
                gf = graph_reserve(n_tokens, 1,      n_outputs_pp, mctx.get(), model.no_alloc());
                break;
            default:
                gf = graph_reserve(n_tokens, n_seqs, n_outputs_pp, mctx.get(), model.no_alloc());
        };

        if (!gf) {
            throw std::runtime_error("failed to allocate compute pp buffers");
        }
        // the runtime temporaries of this ubatch, booked with the backend's internal memory (docs/DECISIONS.md 78, 80): the
        // reserve above reset the nodes' backends, the graph is split again for the bound
        if (!model.no_alloc() && rt_has_pool(zones_dev())) {
            ggml_backend_sched_split_graph(sched.get(), gf);
            std::string op;
            const size_t bound = rt_estimate(gf, &op);
            ggml_backend_sched_reset(sched.get());
            rt_set(bound, op);
            if (!gen_small) {
                gen_big_bound = bound;
                gen_big_op    = op;
            }
        }
    }

    for (size_t i = 0; i < backend_ptrs.size(); ++i) {
        ggml_backend_t             backend = backend_ptrs[i];
        ggml_backend_buffer_type_t buft    = backend_buft[i];
        if (!model.no_alloc()) {
            backend_buf_exp_size[i] = ggml_backend_sched_get_buffer_size(sched.get(), backend);
        }
        if (backend_buf_exp_size[i] > 1) {
            LLAMA_LOG_INFO("%s: %10s compute buffer size = %8.2f MiB\n", __func__,
                    ggml_backend_buft_name(buft),
                    backend_buf_exp_size[i] / 1024.0 / 1024.0);
        }
    }

    {
        const bool diff = n_nodes_pp != n_nodes_tg || n_splits_pp != n_splits_tg ||
                          n_inputs_pp != n_inputs_tg || n_input_tensors_pp != n_input_tensors_tg;

        const auto val = [diff](int v_pp, int v_tg) -> std::string {
            return diff ? format("%d / %d", v_pp, v_tg) : format("%d", v_pp);
        };

        LLAMA_LOG_INFO("%s: graph%s: nodes = %s, splits = %s, input objects = %s, input tensors = %s\n",
                __func__,
                diff ? format(" (pp bs=%d, tg bs=%d)", n_tokens, n_seqs).c_str() : "",
                val(n_nodes_pp, n_nodes_tg).c_str(),
                val(n_splits_pp, n_splits_tg).c_str(),
                val(n_inputs_pp, n_inputs_tg).c_str(),
                val(n_input_tensors_pp, n_input_tensors_tg).c_str());
    }

    const int64_t t_end_us = ggml_time_us();

    LLAMA_LOG_INFO("%s: reserve took %.2f ms, sched copies = %d\n",
            __func__, (t_end_us - t_start_us)/1000.0, ggml_backend_sched_get_n_copies(sched.get()));

    comp_plan = 0; // the plan is reserved now (docs/DECISIONS.md 80)
    zones_compute_booked();
}

void llama_context::synchronize() {
    if (!sched) {
        return;
    }

    ggml_backend_sched_synchronize(sched.get());
    if (ecache) {
        ecache->stream_wait(); // the stream path's helper is done with the token too
    }

    // FIXME: if multiple single tokens are evaluated without a synchronization,
    // the stats will be added to the prompt evaluation stats
    // this should only happen when using batch size 1 to evaluate a batch

    // add the evaluation to the stats
    if (n_queued_tokens == 1) {
        if (!cparams.no_perf) {
            t_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_eval++;
    } else if (n_queued_tokens > 1) {
        if (!cparams.no_perf) {
            t_p_eval_us += ggml_time_us() - t_compute_start_us;
        }
        n_p_eval += n_queued_tokens;
    }

    // get a more accurate load time, upon first eval
    if (n_queued_tokens > 0 && !has_evaluated_once) {
        t_load_us = ggml_time_us() - t_start_us;
        has_evaluated_once = true;
    }

    n_queued_tokens = 0;
    t_compute_start_us = 0;
}

const llama_model & llama_context::get_model() const {
    return model;
}

const llama_cparams & llama_context::get_cparams() const {
    return cparams;
}

ggml_backend_sched_t llama_context::get_sched() const {
    return sched.get();
}

uint32_t llama_context::n_ctx() const {
    return cparams.n_ctx;
}

uint32_t llama_context::n_ctx_seq() const {
    return cparams.n_ctx_seq;
}

uint32_t llama_context::n_batch() const {
    return cparams.n_batch;
}

uint32_t llama_context::n_ubatch() const {
    return cparams.n_ubatch;
}

uint32_t llama_context::n_seq_max() const {
    return cparams.n_seq_max;
}

uint32_t llama_context::n_threads() const {
    return cparams.n_threads;
}

uint32_t llama_context::n_threads_batch() const {
    return cparams.n_threads_batch;
}

llama_memory_t llama_context::get_memory() const {
    return memory.get();
}

bool llama_context::memory_update(bool optimize) {
    if (!memory) {
        return false;
    }

    {
        const auto mctx = memory->init_update(this, optimize);
        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                    // noop
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    // no updates need to be performed
                    return false;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: failed to prepare memory update\n", __func__);
                    return false;
                }
        }

        // reset the previous graph results to make sure that they won't be reused
        // TODO: make mctx->apply() report if a graph reserve is needed, then reset graph results only if the memory module reset the scheduler
        for (auto & res : gf_res_prev) {
            if (res) {
                res->reset();
            }
        }
        gf_res_prev_active = nullptr;

        if (!mctx->apply()) {
            LLAMA_LOG_ERROR("%s: failed to apply memory update\n", __func__);
        }
    }

    // if the memory module did any computation, we have to reserve a new worst-case graph
    {
        const auto mctx = memory->init_full();
        if (!mctx) {
            throw std::runtime_error("failed to initialize memory context");
        }

        const uint32_t n_seqs = cparams.n_seq_max;
        const uint32_t n_tokens = std::min(cparams.n_ctx, cparams.n_ubatch);

        const uint32_t n_outputs_max = std::min(n_tokens, cparams.n_outputs_max);

        auto * gf = graph_reserve(n_tokens, n_seqs, n_outputs_max, mctx.get());
        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to reserve graph after the memory update\n", __func__);
        }
    }

    return true;
}

enum llama_pooling_type llama_context::pooling_type() const {
    return cparams.pooling_type;
}

float * llama_context::get_logits() {
    output_reorder();

    return logits.data;
}

int64_t llama_context::output_resolve_row(int32_t i) const {
    int64_t j = -1;

    // support negative indices (last output row)
    if (i < 0) {
        j = n_outputs + i;
        if (j < 0) {
            throw std::runtime_error(format("negative index out of range [0, %d)", n_outputs));
        }
    } else if ((size_t) i >= output_ids.size()) {
        throw std::runtime_error(format("out of range [0, %zu)", output_ids.size()));
    } else {
        // use output_ids to translate the batch token index into a row number
        // that holds this token's data.
        j = output_ids[i];
    }

    if (j < 0) {
        // the batch token was not configured to output anything
        throw std::runtime_error(format("batch.logits[%d] != true", i));
    }

    if (j >= n_outputs) {
        throw std::runtime_error(format("corrupt output buffer (j=%" PRId64 ", n_outputs=%d)", j, n_outputs));
    }

    return j;
}

float * llama_context::get_logits_ith(int32_t i) {
    output_reorder();

    try {
        if (logits.data == nullptr) {
            throw std::runtime_error("no logits");
        }

        const int64_t j = output_resolve_row(i);
        return logits.data + j*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid logits id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings() {
    output_reorder();

    return embd.data;
}

llama_token * llama_context::get_sampled_tokens()  const{
    return sampling.sampled.data;
}

float * llama_context::get_embeddings_ith(int32_t i) {
    output_reorder();

    try {
        if (embd.data == nullptr) {
            throw std::runtime_error("no embeddings");
        }

        const int64_t j = output_resolve_row(i);
        const uint32_t n_embd_out = model.hparams.n_embd_out();
        return embd.data + j*n_embd_out;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_seq(llama_seq_id seq_id) {
    auto it = embd_seq.find(seq_id);
    if (it == embd_seq.end()) {
        return nullptr;
    }

    return it->second.data();
}

float * llama_context::get_embeddings_nextn() {
    output_reorder();

    return embd_nextn.data;
}

float * llama_context::get_embeddings_nextn_ith(int32_t i) {
    output_reorder();

    try {
        if (embd_nextn.data == nullptr) {
            throw std::runtime_error("no nextn embeddings");
        }

        const uint32_t n_embd = model.hparams.n_embd_out();

        if (!cparams.embeddings_nextn_masked) {
            // unmasked: nextn rows are stored densely, indexed by raw token position.
            if (i < 0 || (size_t)(i + 1) * n_embd > embd_nextn.size) {
                throw std::runtime_error(format("out of range [0, %zu)", embd_nextn.size / n_embd));
            }
            return embd_nextn.data + (size_t) i * n_embd;
        }

        const int64_t j = output_resolve_row(i);
        return embd_nextn.data + j*n_embd;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid nextn embeddings id %d, reason: %s\n", __func__, i, err.what());
#ifndef NDEBUG
        GGML_ABORT("fatal error");
#else
        return nullptr;
#endif
    }
}

float * llama_context::get_embeddings_layer_inp(uint32_t lid) {
    output_reorder();

    GGML_ASSERT(lid < embd_layer_inp.size() && embd_layer_inp[lid].has_data());

    return embd_layer_inp[lid].data;
}

llama_token llama_context::get_sampled_token_ith(int32_t idx) {
    output_reorder();

    if (!sampling.sampled.has_data()) {
        return LLAMA_TOKEN_NULL;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        GGML_ASSERT(row < (int64_t) sampling.sampled.size);
        return sampling.sampled.data[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled token id %d, reason: %s\n", __func__, idx, err.what());
        return LLAMA_TOKEN_NULL;
    }
}

float * llama_context::get_sampled_probs_ith(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size() || sampling.probs_count[row] == 0) {
            return nullptr;
        }
        return sampling.probs.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

float * llama_context::get_sampled_logits_ith(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return nullptr;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size() || sampling.logits_count[row] == 0) {
            return nullptr;
        }
        return sampling.logits.data + row*model.vocab.n_tokens();
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits id %d, reason: %s\n", __func__, idx, err.what());
        return nullptr;
    }
}

const llama_token * llama_context::get_sampled_candidates_ith(int32_t idx) {
    output_reorder();

    try {
        const int64_t row = output_resolve_row(idx);
        if (sampling.candidates.has_data() &&
            (size_t) row < sampling.candidates_count.size() &&
            sampling.candidates_count[row] > 0) {
            return sampling.candidates.data + row*model.vocab.n_tokens();
        }
    } catch (const std::exception & err) {
        // fallback to full vocab list
        GGML_UNUSED(err);
    }

    return sampling.token_ids_full_vocab.data();
}

size_t llama_context::get_sampled_candidates_count(int32_t idx) {
    output_reorder();

    if (!sampling.candidates.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.candidates_count.size()) {
            return 0;
        }
        return sampling.candidates_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled candidates count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_logits_count(int32_t idx) {
    output_reorder();

    if (!sampling.logits.has_data()) {
        return model.vocab.n_tokens();
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.logits_count.size()) {
            return 0;
        }
        return sampling.logits_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled logits count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}

size_t llama_context::get_sampled_probs_count(int32_t idx) {
    output_reorder();

    if (!sampling.probs.has_data()) {
        return 0;
    }

    try {
        const int64_t row = output_resolve_row(idx);
        if ((size_t) row >= sampling.probs_count.size()) {
            return 0;
        }
        return sampling.probs_count[row];
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: invalid backend sampled probs count id %d, reason: %s\n", __func__, idx, err.what());
        return 0;
    }
}


void llama_context::attach_threadpool(
           ggml_threadpool_t threadpool,
           ggml_threadpool_t threadpool_batch) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = threadpool;
    this->threadpool_batch = threadpool_batch ? threadpool_batch : threadpool;
}

void llama_context::detach_threadpool() {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->threadpool       = nullptr;
    this->threadpool_batch = nullptr;
}

void llama_context::set_n_threads(int32_t n_threads, int32_t n_threads_batch) {
    LLAMA_LOG_DEBUG("%s: n_threads = %d, n_threads_batch = %d\n", __func__, n_threads, n_threads_batch);

    cparams.n_threads       = n_threads;
    cparams.n_threads_batch = n_threads_batch;
}

void llama_context::set_abort_callback(bool (*abort_callback)(void * data), void * abort_callback_data) {
    LLAMA_LOG_DEBUG("%s: call\n", __func__);

    this->abort_callback      = abort_callback;
    this->abort_callback_data = abort_callback_data;

    for (auto & backend : backends) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend.get()));
        if (reg) {
            auto * set_abort_callback_fn = (ggml_backend_set_abort_callback_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_abort_callback");
            if (set_abort_callback_fn) {
                set_abort_callback_fn(backend.get(), this->abort_callback, this->abort_callback_data);
            }
        }
    }
}

void llama_context::set_embeddings(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // the toggle changes the graph shape (pooled: logits only; pooling NONE: the reserve graph outputs all tokens,
    // which crashed ggml_gallocr on the first /completion), so re-reserve on every toggle
    if (cparams.embeddings != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings = value;
}

void llama_context::set_embeddings_nextn(bool value, bool masked) {
    LLAMA_LOG_DEBUG("%s: value = %d, masked = %d\n", __func__, value, masked);

    if (cparams.embeddings_nextn != value || cparams.embeddings_nextn_masked != masked) {
        // these flags change the graph shape
        sched_need_reserve = true;
    }

    cparams.embeddings_nextn        = value;
    cparams.embeddings_nextn_masked = masked;
}

void llama_context::set_embeddings_layer_inp(uint32_t lid, bool enable) {
    LLAMA_LOG_DEBUG("%s: lid = %d, enable = %d\n", __func__, lid, enable);

    GGML_ASSERT(lid <= model.hparams.n_layer());

    cparams.embeddings_layer_inp[lid] = enable;

    // note: without this reserve, the draft acceptance drops to zero. not sure why - this is unexpected
    sched_need_reserve = true;

    if (cparams.embeddings_layer_inp_dev) {
        layer_inp_dev_alloc();
    }
}

void llama_context::set_embeddings_layer_inp_dev(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    if (cparams.embeddings_layer_inp_dev != value) {
        sched_need_reserve = true;
    }

    cparams.embeddings_layer_inp_dev = value;

    layer_inp_dev_alloc();
}

bool llama_context::supports_embd_row() const {
    // the DFlash/DSpark decoder graphs read the device buffer
    if (model.arch != LLM_ARCH_DFLASH) {
        return false;
    }

    const ggml_tensor * src = cparams.ctx_other ? cparams.ctx_other->get_layer_inp_dev() : nullptr;
    if (src == nullptr) {
        return false;
    }

    // one of our backends must be able to read the buffer, e.g. not a draft on another GPU than the target output
    ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(src->buffer);
    for (const auto & backend : backends) {
        if (ggml_backend_supports_buft(backend.get(), buft)) {
            return true;
        }
    }

    return false;
}

ggml_backend_t llama_context::backend_from_dev(ggml_backend_dev_t dev) const {
    for (const auto & backend : backends) {
        if (ggml_backend_get_device(backend.get()) == dev) {
            return backend.get();
        }
    }
    return nullptr;
}

void llama_context::layer_inp_dev_alloc() {
    synchronize();

    layer_inp_dev     = nullptr;
    layer_inp_dev_dev = nullptr;
    layer_inp_backend = nullptr;
    buf_layer_inp_dev.reset();
    ctx_layer_inp_dev.reset();

    if (!cparams.embeddings_layer_inp_dev) {
        return;
    }

    int64_t n_layer_inp = 0;
    for (bool enabled : cparams.embeddings_layer_inp) {
        n_layer_inp += enabled ? 1 : 0;
    }
    if (n_layer_inp == 0) {
        return;
    }

    ggml_init_params params = {
        /*.mem_size   =*/ ggml_tensor_overhead(),
        /*.mem_buffer =*/ nullptr,
        /*.no_alloc   =*/ true,
    };
    ctx_layer_inp_dev.reset(ggml_init(params));

    layer_inp_dev = ggml_new_tensor_2d(ctx_layer_inp_dev.get(), GGML_TYPE_F32, n_layer_inp*model.hparams.n_embd, cparams.n_batch);
    ggml_set_name(layer_inp_dev, "layer_inp_dev");

    layer_inp_dev_dev = model.dev_output();
    auto * buft = layer_inp_dev_dev ? ggml_backend_dev_buffer_type(layer_inp_dev_dev) : ggml_backend_cpu_buffer_type();

    buf_layer_inp_dev.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx_layer_inp_dev.get(), buft));
    if (!buf_layer_inp_dev) {
        // e.g. a large n_batch that does not fit next to the model, keep the host copies
        LLAMA_LOG_WARN("%s: failed to allocate the layer input device buffer, using host copies\n", __func__);
        cparams.embeddings_layer_inp_dev = false;
        layer_inp_dev     = nullptr;
        layer_inp_dev_dev = nullptr;
        ctx_layer_inp_dev.reset();
        return;
    }

    LLAMA_LOG_INFO("%s: %10s layer input buffer size = %8.2f MiB (%d layers)\n", __func__,
            ggml_backend_buffer_name(buf_layer_inp_dev.get()), ggml_backend_buffer_get_size(buf_layer_inp_dev.get())/1024.0/1024.0, (int) n_layer_inp);

    layer_inp_backend = layer_inp_dev_dev ? backend_from_dev(layer_inp_dev_dev) : nullptr;
    if (layer_inp_backend && !ev_layer_inp_written) {
        ev_layer_inp_written.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read.reset(ggml_backend_event_new(layer_inp_dev_dev));
        ev_layer_inp_read_recorded = false;
    }
}

void llama_context::set_nextn_layer_offset(int32_t offset) {
    cparams.nextn_layer_offset = offset;
}

void llama_context::set_causal_attn(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph

    cparams.causal_attn = value;
}

bool llama_context::get_causal_attn() const {
    return cparams.causal_attn;
}

void llama_context::set_warmup(bool value) {
    LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);

    // no scheduler reserve needed because warmups are usually with small batches

    cparams.warmup = value;
}

bool llama_context::set_sampler(llama_seq_id seq_id, llama_sampler * sampler) {
    if (!sampler && sampling.samplers.count(seq_id) == 0) {
        return true;
    }

    LLAMA_LOG_DEBUG("%s: seq_id = %d, sampler = %p\n", __func__, (int) seq_id, (void *) sampler);

    if (sampler && model.split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        static bool warned = false;
        if (!warned) {
            LLAMA_LOG_WARN("%s: backend sampling not supported with SPLIT_MODE_TENSOR; using CPU\n", __func__);
            warned = true;
        }
        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }
        sampling.samplers.erase(seq_id);
        return false;
    }

    const bool can_offload =
        sampler &&
        sampler->iface->backend_init &&
        sampler->iface->backend_apply &&
        llama_sampler_chain_n(sampler) > 0;

    if (sampler && can_offload) {
        auto * buft = ggml_backend_dev_buffer_type(model.dev_output());

        sampler->iface->backend_init(sampler, buft, cparams.n_outputs_max_per_seq);

        sampling.samplers[seq_id] = sampler;

        sched_need_reserve = true;

        return true;
    }

    if (sampler && !can_offload) {
        LLAMA_LOG_WARN("%s: sampler '%s' for seq_id = %d, cannot be offloaded to the backend\n", __func__, llama_sampler_name(sampler), seq_id);

        if (sampling.samplers.count(seq_id) > 0) {
            sched_need_reserve = true;
        }

        sampling.samplers.erase(seq_id);

        return false;
    }

    sampling.samplers.erase(seq_id);

    sched_need_reserve = true;

    return true;
}

void llama_context::set_adapters_lora(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    if (adapters_lora_are_same(adapters, n_adapters, scales)) {
        return;
    }

    loras.reset(new llama_adapter_loras());

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] != 0.0f) {
            loras->insert({adapters[i], scales[i]});
        }
    }

    sched_need_reserve = true;
}

bool llama_context::adapters_lora_are_same(llama_adapter_lora ** adapters, size_t n_adapters, float * scales) {
    LLAMA_LOG_DEBUG("%s: adapters = %p\n", __func__, (void *) adapters);

    // Adapters with a zero scale are never added to `loras`, so also ignore them for the comparison.
    size_t n_non_zero = 0;

    for (size_t i = 0; i < n_adapters; i ++) {
        if (scales[i] == 0.0f) {
            continue;
        }
        n_non_zero++;

        auto it = loras->find(adapters[i]);

        if (it == loras->end() || it->second != scales[i]) {
            return false;
        }
    }

    if (n_non_zero != loras->size()) {
        return false;
    }

    return true;
}

bool llama_context::set_adapter_cvec(
            const float * data,
                 size_t   len,
                int32_t   n_embd,
                int32_t   il_start,
                int32_t   il_end) {
    LLAMA_LOG_DEBUG("%s: il_start = %d, il_end = %d\n", __func__, il_start, il_end);

    bool res = cvec->apply(model, data, len, n_embd, il_start, il_end);

    sched_need_reserve = true;

    return res;
}

llm_graph_result * llama_context::process_ubatch(const llama_ubatch & ubatch, llm_graph_type gtype, llama_memory_context_i * mctx, ggml_status & ret) {
    if (mctx && !mctx->apply()) {
        LLAMA_LOG_ERROR("%s: failed to apply memory context\n", __func__);
        ret = GGML_STATUS_FAILED;
        return nullptr;
    }

    // the stream path's helper is done with the previous token before its CPU graph is reused or rebuilt
    if (ecache) {
        ecache->stream_wait();
    }

    auto * res = get_gf_res_prev();
    auto * gf  = res->get_gf();

    // the new graph parameters
    // in order to correctly reuse a graph, it's full topology has to be uniquely determined by these parameters
    const auto gparams = graph_params(res, ubatch, mctx, gtype);

    // a graph from before a placement change (flex move, park, unpark) is not reused: its splits were planned for the old
    // placement (the moves reset gf_res_prev_active; this is the check that they did)
    // a weight move by another context of the model (its park, a flex move: the model's placement epoch) counts as a placement
    // change of this one too: the host copies of the flex layers follow in this scheduler, the graph is built again
    // (docs/DECISIONS.md 64)
    const uint64_t model_epoch = model.placement_epoch();
    if (model_epoch != graph_model_epoch) {
        graph_model_epoch = model_epoch;
        placement_gen++;
        gf_res_prev_active = nullptr;
        if (sched) {
            for (int il : model.flex_layers()) {
                flex_set_alts(il);
            }
        }
    }
    const bool reuse = !graph_reuse_disable && gf_res_prev_active == res && res->can_reuse(gparams);
    if (reuse && graph_placement_gen != placement_gen) {
        LLAMA_LOG_WARN("%s: the previous graph was built before the last placement change (placement %" PRIu64 ", graph %" PRIu64 "), it is built again\n",
            __func__, placement_gen, graph_placement_gen);
    }
    if (reuse && graph_placement_gen == placement_gen) {
        //LLAMA_LOG_DEBUG("%s: reusing previous graph\n", __func__);

        // with pipeline parallelism, the previous graph_compute_async may still be running
        // on the GPU. we must synchronize before set_inputs to avoid overwriting input tensors
        // that the previous compute is still reading.
        if (cparams.pipeline_parallel) {
            ggml_backend_sched_synchronize(sched.get());
        }

        n_reused++;
    } else {
        gf_res_prev_active = nullptr;
        res->reset();

        ggml_backend_sched_reset(sched.get());
        ggml_backend_sched_set_eval_callback(sched.get(), cparams.cb_eval, cparams.cb_eval_user_data);

        //const auto t_start_us = ggml_time_us();

        gf = model.build_graph(gparams);

        //LLAMA_LOG_INFO("graph build time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);

        if (!gf) {
            LLAMA_LOG_ERROR("%s: failed to initialize graph\n", __func__);
            ret = GGML_STATUS_FAILED;
            return nullptr;
        }

        if (!ggml_backend_sched_alloc_graph(sched.get(), gf)) {
            LLAMA_LOG_ERROR("%s: failed to allocate graph\n", __func__);
            ret = GGML_STATUS_ALLOC_FAILED;
            return nullptr;
        }

        gf_res_prev_active  = res;
        graph_placement_gen = placement_gen;
    }

    // the placement check once before the first park (the reference for the one after each unpark), then the split profile
    // of the first single-token graphs after the load and after an unpark
    if (!placement_checked && ubatch.n_tokens == 1 && !parked && model.park_available()) {
        placement_checked = true;
        placement_check("before the first park");
        state_check("before the first park", false, true);
    }
    const bool profiled = park_profile_left > 0 && ubatch.n_tokens == 1; // each split timed alone: no overlap
    if (profiled) {
        park_profile_left--;
        ggml_backend_sched_set_profile(sched.get(), 1, park_profile_tag);
    }

    // set the input data for the input tensors
    {
        //const auto t_start_us = ggml_time_us();

        // FIXME this call causes a crash if any model inputs were not used in the graph and were therefore not allocated
        res->set_inputs(&ubatch);

        //LLAMA_LOG_INFO("graph set inputs time: %.3f ms\n", (ggml_time_us() - t_start_us)/1000.0);
    }

    moe_stats_gen = ubatch.n_tokens <= std::max<uint32_t>(1, ubatch.n_seqs_unq); // one token per sequence
    if (moe_trace_fd >= 0) {
        // a placement change since the last ubatch (flex move, demote, ...) is written before the counts made under it
        if (model.placement_epoch() != moe_trace_epoch) {
            moe_trace_placement(parked ? "parked" : "change");
        }
        moe_trace_pl[moe_stats_gen ? 1 : 0].insert(moe_trace_seq);
        if (moe_stats_gen && moe_trace_win_size > 0) {
            if (moe_trace_win.max_tokens() == 0) {
                moe_trace_win_cur.t0_ms = moe_trace_now_ms();
            }
            moe_trace_win_cur.pl.insert(moe_trace_seq);
        }
    }

    // the expert cache: one generated token of every few windows is timed per layer (the two sides one after the other);
    // without it the first generated token of each request (docs/DECISIONS.md 75); the token after a timed one is timed
    // as a whole, its ops counted
    const bool ecache_mixed = ecache && !ecache->released() && !parked;
    const bool ecache_small = ecache_mixed && (int64_t) ubatch.n_tokens <= llama_expert_cache::max_batch();
    const bool tok_small    = moe_stats_gen && !parked && (int64_t) ubatch.n_tokens <= llama_expert_cache::max_batch();
    // op timing (LLAMA_OP_PROFILE): this generated token or this large prompt batch, every op timed; it takes the place of
    // the token's other timings (they come with the next token)
    bool op_prof = false;
    {
        const bool large = (int64_t) ubatch.n_tokens > llama_expert_cache::max_batch() && !parked;
        if ((tok_small && op_prof_gen_next) || (large && op_prof_prompt_next)) {
            if (op_prof_skip > 0) {
                op_prof_skip--;
            } else {
                op_prof = true;
                (tok_small ? op_prof_gen_next : op_prof_prompt_next) = false;
                ggml_backend_sched_set_op_timing(sched.get(), 1);
            }
        }
    }
    const bool ecache_timed = ecache_small && moe_stats_gen && ecache->want_timing() && !op_prof; // a generated token
    const bool plain_timed  = !ecache_mixed && tok_small && tok_timing_next && !op_prof;
    const bool any_timed    = ecache_timed || plain_timed;
    const bool ecache_wall  = ecache_small && moe_stats_gen && !ecache_timed && ecache_wall_next && !op_prof;
    const bool plain_wall   = !ecache_mixed && tok_small && !plain_timed && tok_wall_next && !op_prof;
    if (any_timed) {
        ggml_backend_sched_set_overlap(sched.get(), ecache != nullptr, true);
    }
    if (ecache_timed) {
        ecache->timed_begin();
    }
    ecache_ubatch_gen = moe_stats_gen;

    // the stream path: the helper computes the CPU side of this graph's mixed layers while the device runs it
    if (ecache_mixed && !res->ec_stream.layers.empty()) {
        ecache->stream_begin(res->ec_stream, cparams.n_threads);
    }
    // the prompt's staging: the staged layers of this graph (none: the split callback does nothing), the first uploads
    if (ecache) {
        static const std::vector<int> no_stage;
        ecache->stage_begin(ecache_mixed ? res->ec_stage : no_stage);
    }

    int64_t ops0[3] = { 0, 0, 0 };
    const bool count_ops = (ecache_wall || plain_wall) && tok_op_counts(ops0);
    const int64_t t_graph0 = any_timed || ecache_wall || plain_wall || op_prof ? ggml_time_us() : 0;
    const auto status = graph_compute(res->get_gf(), ubatch.n_tokens > 1);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: failed to compute graph, compute status: %d\n", __func__, status);
        ret = status;
        return nullptr;
    }
    if (op_prof) {
        ggml_backend_sched_synchronize(sched.get());
        op_profile_report(tok_small ? "a generated token" : "a prompt batch", ubatch.n_tokens, ggml_time_us() - t_graph0);
    }
    if (ecache_wall || plain_wall) {
        // an overlapped token as a whole (the wait is the one the logits need anyway), its ops
        ggml_backend_sched_synchronize(sched.get());
        const int64_t wall = ggml_time_us() - t_graph0;
        if (ecache_wall) {
            ecache->set_token_wall(wall);
            ecache_wall_next = false;
        }
        tok_wall_us   = wall;
        tok_wall_next = false;
        tok_splits    = ggml_backend_sched_get_n_splits(sched.get());
        tok_dev_ops   = tok_op_backend ? ggml_backend_sched_get_n_ops(sched.get(), tok_op_backend) : 0;
        tok_cpu_ops   = backend_cpu ? ggml_backend_sched_get_n_ops(sched.get(), backend_cpu) : 0;
        if (!tok_op_backend) {
            for (const auto & b : backends) {
                if (b.get() != backend_cpu) {
                    tok_dev_ops += ggml_backend_sched_get_n_ops(sched.get(), b.get());
                }
            }
        }
        int64_t ops1[3] = { 0, 0, 0 };
        if (count_ops && tok_op_counts(ops1)) {
            for (int i = 0; i < 3; ++i) {
                tok_ops[i] = ops1[i] - ops0[i];
            }
        }
    }
    if (plain_timed) {
        ggml_backend_sched_synchronize(sched.get());
        tok_bd_wall_us = ggml_time_us() - t_graph0;
        ggml_backend_sched_set_overlap(sched.get(), ecache != nullptr, false);
        ggml_backend_sched_get_breakdown(sched.get(), &tok_bd);
        tok_splits      = ggml_backend_sched_get_n_splits(sched.get());
        tok_have_bd     = true;
        tok_timing_next = false;
        tok_wall_next   = true;
    }

    if (ecache_mixed) {
        const ggml_backend_sched_overlap_time * ot = nullptr;
        const int n_ot = ggml_backend_sched_get_overlap_times(sched.get(), &ot);
        if (ecache_timed) {
            ggml_backend_sched_synchronize(sched.get());
            const int64_t wall = ggml_time_us() - t_graph0;
            ggml_backend_sched_set_overlap(sched.get(), true, false);
            tok_wall_next = true;
            ecache->set_graph_info(ggml_backend_sched_get_n_splits(sched.get()), n_ot);
            for (int i = 0; i < n_ot; ++i) {
                const char * name = ot[i].cpu_node ? ggml_get_name(ot[i].cpu_node) : "";
                const char * dash = strrchr(name, '-');
                if (dash) {
                    ecache->add_timing(atoi(dash + 1), ot[i].cpu_us, ot[i].dev_us, ot[i].copy_us, ot[i].skipped != 0);
                }
            }
            ggml_backend_sched_breakdown bd = {};
            ggml_backend_sched_get_breakdown(sched.get(), &bd);
            ecache->set_breakdown(bd, wall);
            ecache_wall_next = true;
        }
        // the mixed layers ran their two sides one after the other: no silent fallback
        if (ecache_small && ecache->overlap() && ecache->has_mixed() && n_ot == 0 && !profiled && !op_prof && ecache_overlap_warned < 1 &&
                res->ec_stream.layers.empty()) {
            ecache_overlap_warned++;
            LLAMA_LOG_WARN("%s: expert cache: the scheduler did not overlap the device and the CPU side of the MoE layers%s\n", __func__,
                cparams.cb_eval ? " (an eval callback is set: LLAMA_MOE_STATS or LLAMA_MOE_TRACE, measuring mode)" : "");
        }
        if (ecache->after_ubatch(ubatch.n_tokens, moe_stats_gen) && moe_trace_fd >= 0) {
            moe_trace_placement("cache");
        }
    }

    // a full generation window closes after its ubatch (the counts are on the host already: the callback read them, no sync
    // more; docs/DECISIONS.md 70)
    if (moe_trace_fd >= 0 && moe_stats_gen && moe_trace_win_size > 0) {
        moe_trace_win_cur.t1_ms = moe_trace_now_ms();
        if (moe_trace_win.max_tokens() >= (uint64_t) moe_trace_win_size) {
            moe_trace_window_close();
        }
    }

    park_watch_step(ubatch.n_tokens);
    if (park_rebuild_left > 0 && --park_rebuild_left == 0) {
        park_rebuild_log();
    }

    ret = GGML_STATUS_SUCCESS;

    return res;
}

int llama_context::encode(const llama_batch_ext & batch_inp) {
    llama_owner_scope owner_scope(owner_name()); // the buffers it makes (docs/DECISIONS.md 64)
    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    const auto & hparams = model.hparams;

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != hparams.n_embd_inp_enc()) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the encoder input %u\n",
                __func__, batch_inp.n_embd, hparams.n_embd_inp_enc());
        return -1;
    }

    if (!batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0) {
        LLAMA_LOG_ERROR("%s: embd row batches are not supported by encode\n", __func__);
        return -1;
    }

    // eagle3/DFlash: features as encoder input, and non-draft paths fall back to model's input dim
    const int64_t n_vocab = model.vocab.n_tokens();

    // note: during encode, we skip position continuity checks and output all tokens
    //       a decoder without memory (see decode()) outputs the marked tokens, unless it extracts embeddings
    if (!balloc->init(batch_inp, model.vocab, memory || cparams.embeddings)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens = balloc->get_n_tokens();

    // [TAG_NO_CACHE_PAD]
    // TODO: add new split mode where we pad the input sequences so that ubatch.equal_seqs == true
    const llama_ubatch ubatch = balloc->split_simple(n_tokens);

    // micro-batching is not possible for non-causal encoding, so we process the batch in a single shot
    GGML_ASSERT(cparams.n_ubatch >= n_tokens && "encoder requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }

    sched_reserve();

    n_queued_tokens += n_tokens;

    const uint32_t n_outputs_all = balloc->get_n_outputs();

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %u outputs\n", __func__, n_outputs_all);
        return -2;
    };

    const auto & out_ids = balloc->get_out_ids();
    for (uint32_t i = 0; i < n_outputs_all; ++i) {
        output_ids[out_ids[i]] = i;
    }

    n_outputs = n_outputs_all;

    const auto causal_attn_org = cparams.causal_attn;

    // always use non-causal attention for encoder graphs
    // TODO: this is a tmp solution until we have a proper way to support enc-dec models
    //       ref: https://github.com/ggml-org/llama.cpp/pull/12181#issuecomment-2730451223
    cparams.causal_attn = false;

    ggml_status status;
    const auto * res = process_ubatch(ubatch, LLM_GRAPH_TYPE_ENCODER, nullptr, status);

    cparams.causal_attn = causal_attn_org;

    if (!res) {
        switch (status) {
            case GGML_STATUS_ABORTED:      return  2;
            case GGML_STATUS_ALLOC_FAILED: return -2;
            case GGML_STATUS_FAILED:       return -3;
            case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
        }
    }

    auto * t_logits  = res->get_logits();
    auto * t_embd    = res->get_embd_pooled() ? res->get_embd_pooled() : res->get_embd();
    auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn() : nullptr;

    // extract logits
    if (logits.data && t_logits) {
        ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
        GGML_ASSERT(backend_res != nullptr);
        GGML_ASSERT(logits.data != nullptr);

        ggml_backend_tensor_get_async(backend_res, t_logits, logits.data, 0, n_outputs*n_vocab*sizeof(float));
    }

    // extract embeddings
    if (embd.data && t_embd) {
        ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
        GGML_ASSERT(backend_embd != nullptr);

        switch (cparams.pooling_type) {
            case LLAMA_POOLING_TYPE_NONE:
                {
                    // extract token embeddings
                    GGML_ASSERT(embd.data != nullptr);
                    const uint32_t n_embd_out = hparams.n_embd_out();

                    GGML_ASSERT(n_outputs*n_embd_out <= (int64_t) embd.size);
                    ggml_backend_tensor_get_async(backend_embd, t_embd, embd.data, 0, n_outputs*n_embd_out*sizeof(float));
                } break;
            case LLAMA_POOLING_TYPE_MEAN:
            case LLAMA_POOLING_TYPE_CLS:
            case LLAMA_POOLING_TYPE_LAST:
                {
                    // extract sequence embeddings
                    auto & embd_seq_out = embd_seq;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        embd_seq_out[seq_id].resize(n_embd_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_RANK:
                {
                    // extract the rerank score - n_cls_out floats per sequence
                    auto & embd_seq_out = embd_seq;

                    const uint32_t n_cls_out = hparams.n_cls_out;

                    for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                        const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                        const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                        embd_seq_out[seq_id].resize(n_cls_out);
                        ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                    }
                } break;
            case LLAMA_POOLING_TYPE_UNSPECIFIED:
                {
                    GGML_ABORT("unknown pooling type");
                }
        }
    }

    // extract nextn embeddings (hidden state before the final output norm)
    if (embd_nextn.data && t_h_nextn && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
        ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
        GGML_ASSERT(backend_h != nullptr);

        const uint32_t n_embd = hparams.n_embd_out();
        GGML_ASSERT(n_outputs*n_embd <= (int64_t) embd_nextn.size);
        ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn.data, 0, n_outputs*n_embd*sizeof(float));
    }

    // TODO: hacky solution
    if (model.arch == LLM_ARCH_T5 && t_embd) {
        //cross.t_embd = t_embd;

        synchronize();

        cross.n_embd = t_embd->ne[0];
        cross.n_enc  = t_embd->ne[1];
        cross.v_embd.resize(cross.n_embd*cross.n_enc);
        memcpy(cross.v_embd.data(), embd.data, ggml_nbytes(t_embd));

        const auto & batch = balloc->get_batch();

        // remember the sequence ids used during the encoding - needed for cross attention later
        cross.seq_ids_enc.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; i++) {
            cross.seq_ids_enc[i].clear();

            for (int s = 0; s < batch.n_seq_id[i]; s++) {
                const llama_seq_id seq_id = batch.seq_id[i][s];

                cross.seq_ids_enc[i].insert(seq_id);
            }
        }
    }

    return 0;
}

template<typename T>
static void copy_tensor_async_rows(
    const std::vector<ggml_tensor *> & tensors,
    const buffer_view<T> & dst,
    size_t stride,
    uint32_t row_offset,
    ggml_backend_sched_t sched,
    std::vector<uint32_t> * counts = nullptr) {
    if (!dst.has_data()) {
        return;
    }

    for (size_t i = 0; i < tensors.size(); ++i) {
        auto * tensor = tensors[i];
        if (tensor == nullptr) {
            continue;
        }

        const uint32_t row = row_offset + i;
        const size_t n_elements = ggml_nelements(tensor);
        GGML_ASSERT(ggml_is_contiguous(tensor) && "sampling tensor must be contiguous for async copy");
        GGML_ASSERT(n_elements <= stride);
        GGML_ASSERT((size_t) row * stride + n_elements <= dst.size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched, tensor);
        T * row_ptr = dst.data + (size_t) row * stride;
        ggml_backend_tensor_get_async(backend, tensor, row_ptr, 0, ggml_nbytes(tensor));

        if (counts) {
            GGML_ASSERT(row < counts->size());
            (*counts)[row] = n_elements;
        }
    }
}

static bool needs_raw_logits(const llama_ubatch & ubatch, const std::map<llama_seq_id, llama_sampler *> & samplers) {
    for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
        if (!ubatch.output[i]) {
            continue;
        }

        // Check if the output token has at least one sequence without a backend sampler.
        for (int32_t j = 0; j < ubatch.n_seq_id[i]; ++j) {
            llama_seq_id seq_id = ubatch.seq_id[i][j];
            if (samplers.find(seq_id) == samplers.end()) {
                return true;
            }
        }
    }
    return false; // all sequences use backend sampling
}

int llama_context::decode(const llama_batch_ext & batch_inp) {
    llama_owner_scope owner_scope(owner_name()); // the buffers it makes (docs/DECISIONS.md 64)
    if (!memory) {
        LLAMA_LOG_DEBUG("%s: cannot decode batches with this context (calling encode() instead)\n", __func__);
        return encode(batch_inp);
    }

    // parked and running on the CPU: once per park, the park copies are repacked for the CPU (a demote, if the RAM allows)
    if (parked && !park_demote_tried) {
        park_demote_tried = true;
        if (model.park_demote() > 0) {
            sched_need_reserve = true;
            gf_res_prev_active = nullptr;
        }
    }

    if (batch_inp.tokens.empty()) {
        LLAMA_LOG_ERROR("%s: n_tokens == 0\n", __func__);
        return -1;
    }

    if (batch_inp.n_embd > 0 && batch_inp.n_embd != batch_inp.n_embd_inp) {
        LLAMA_LOG_ERROR("%s: embd row width %zu does not match the decoder input %zu\n",
                __func__, batch_inp.n_embd, batch_inp.n_embd_inp);
        return -1;
    }

    const bool has_embd_row = !batch_inp.tokens.empty() && batch_inp.tokens[0].embd_row >= 0;
    if (has_embd_row && !supports_embd_row()) {
        LLAMA_LOG_ERROR("%s: this context cannot read embd rows (needs a DFlash/DSpark decoder and a layer input device buffer in ctx_other)\n", __func__);
        return -1;
    }

    const auto & vocab   = model.vocab;
    const auto & hparams = model.hparams;

    const int64_t n_vocab = vocab.n_tokens();

    // when computing embeddings, all tokens are output
    const bool output_all   = cparams.embeddings;
    // non-causal attention needs the whole sequence in one ubatch
    const bool embd_all     = output_all || !cparams.causal_attn;
    const bool has_samplers = !sampling.samplers.empty();

    const uint32_t n_seq_max = cparams.kv_unified ? LLAMA_MAX_SEQ : cparams.n_seq_max;

    // TODO: avoid this workaround in the future
    // embedding contexts output every token even when no token is explicitly marked as output
    if (has_samplers) {
        std::vector<int32_t> seq_output_count(n_seq_max, 0);

        for (const auto & tok : batch_inp.tokens) {
            if (!output_all && !tok.output) {
                continue;
            }

            for (auto seq_id : tok.seq_ids) {
                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    continue;
                }

                seq_output_count[seq_id]++;
                auto sampler = sampling.samplers.find(seq_id);
                if (sampler != sampling.samplers.end() &&
                        seq_output_count[seq_id] > (int32_t) cparams.n_outputs_max_per_seq) {
                    LLAMA_LOG_ERROR("%s: backend sampling supports at most %u outputs per sequence "
                            "(seq_id %d had %d)\n", __func__, cparams.n_outputs_max_per_seq,
                            seq_id, seq_output_count[seq_id]);
                    return -1;
                }
            }
        }
    }

    if (!balloc->init(batch_inp, vocab, output_all)) {
        LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
        return -1;
    }

    const uint32_t n_tokens_all  = balloc->get_n_tokens();
    const uint32_t n_outputs_all = balloc->get_n_outputs();

    if (output_all) {
        // require that all tokens are output
        if (n_outputs_all != n_tokens_all) {
            LLAMA_LOG_ERROR("%s: pooled embedding requires that all tokens are output (n_outputs_all = %d, n_tokens_all = %d)\n",
                    __func__, n_outputs_all, n_tokens_all);
            return -1;
        }
    }

    GGML_ASSERT(n_tokens_all <= cparams.n_batch);

    GGML_ASSERT((cparams.causal_attn || cparams.n_ubatch >= n_tokens_all) && "non-causal attention requires n_ubatch >= n_tokens");

    // TODO: this clear of the buffer can easily be forgotten - need something better
    // sync first so any in-flight async copies into embd_seq complete before it is freed
    if (!embd_seq.empty()) {
        synchronize();
    }
    embd_seq.clear();

    // batch boundary: the zone rule and the debug moves run before this batch is queued (and accounted in the perf stats);
    // first the compute buffer of the expert cache's generation (a large batch books the large one: the zone step makes room)
    ecache_prompt = ecache && (int64_t) n_tokens_all > llama_expert_cache::max_batch();
    // the cache's background upload (docs/DECISIONS.md 83): the layers done are cached from this batch on; when the last one is
    // done the cache may grow again (a growth waits while it runs)
    if (ecache && !ecache->released() && ecache->bg_step()) {
        zones_retry_put_back = true;
    }
    ecache_compute_mode(n_tokens_all);
    if (!ecache_prompt && n_tokens_all <= cparams.n_ubatch) {
        ub_mem_trim(); // the memory's ubatch part back once the generation's cells allow (docs/DECISIONS.md 82)
    }
    ecache_stage_step(n_tokens_all);
    zones_step(n_tokens_all);
    ecache_prompt_ubatch(n_tokens_all); // the K/V grown for the batch by now (docs/DECISIONS.md 78)
    zones_t_batch_us = ggml_time_us(); // the idle time before a shrink counts from here

    for (auto & s : flex_test) {
        if (!s.done && flex_test_tokens >= s.at) {
            s.done = true;
            if (s.layer < 0) {
                s.layer = model.flex_next(s.to_gpu);
            }
            if (s.layer >= 0 && flex_move_layer(s.layer, s.to_gpu) && flex_test_reserve) {
                sched_need_reserve = true;
            }
        }
    }
    flex_test_tokens += n_tokens_all;

    // the memory takes the ubatch (docs/DECISIONS.md 82): a part of it that follows the ubatch was grown by the plan; one that
    // was not (no plan: the ubatch as given) grows here under the same booking, else the ubatch is the one it was made for
    {
        const uint32_t ub_now = std::min(ub_split(), n_tokens_all);
        if (memory->ubatch_cap() < ub_now && !ub_mem_grow(ub_now)) {
            LLAMA_LOG_WARN("%s: the memory takes ubatches of up to %u tokens, not %u: the batch runs in ubatches of %u\n", __func__,
                memory->ubatch_cap(), ub_now, cparams.n_ubatch);
            ub_plan(cparams.n_ubatch);
        }
    }

    // the zones' rule (docs/DECISIONS.md 79, 80): the batch's device allocations booked before they are made (the compute
    // buffer, the temporaries' arena), no batch starts below a zero budget
    if (!zones_admit(n_tokens_all)) {
        return 1;
    }

    sched_reserve();

    // the compute buffer got smaller (the KV shrank): measure again and put flex steps back
    if (zones_retry_put_back) {
        zones_retry_put_back = false;
        if (!model.flex_layers().empty() && model.flex_next(true) >= 0) {
            zones_clamp(true);
            if (const int n_on = zones_put_back()) {
                zones_log_state(format("compute buffer smaller, %d flex steps back", n_on).c_str());
            }
        } else if (ecache_below_max()) {
            // the expert cache takes the room (the generation's smaller compute buffer, docs/DECISIONS.md 75), all of it
            ggml_backend_sched_synchronize(sched.get());
            zones_clamp(true);
            const int64_t room   = zones_headroom - zones_ecache_keep - (int64_t) ecache->reserve();
            const size_t  before = ecache->bytes();
            const size_t  after  = room > 0 ? ecache_fit(room, "the generation's compute buffer is smaller", true) : before;
            zones_headroom -= (int64_t) after - (int64_t) before;
        }
    }

    if (t_compute_start_us == 0) {
        t_compute_start_us = ggml_time_us();
    }
    n_queued_tokens += n_tokens_all;

    output_swaps.clear();
    embd_batch_idxs.clear();

    bool did_optimize = false;

    // handle any pending shifts/copies
    memory_update(false);

    llama_memory_context_ptr mctx;

    while (true) {
        mctx = memory->init_batch(*balloc, ub_split(), embd_all);
        if (!mctx) {
            return -2;
        }

        switch (mctx->get_status()) {
            case LLAMA_MEMORY_STATUS_SUCCESS:
                {
                } break;
            case LLAMA_MEMORY_STATUS_NO_UPDATE:
                {
                    LLAMA_LOG_ERROR("%s: unexpected memory context status: %d\n", __func__, mctx->get_status());

                    return -2;
                }
            case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
                {
                    if (!did_optimize) {
                        did_optimize = true;

                        if (memory_update(true)) {
                            LLAMA_LOG_DEBUG("%s: retrying batch size %d after cache optimization\n", __func__, balloc->get_n_tokens());

                            continue;
                        }
                    }

                    LLAMA_LOG_WARN("%s: failed to find a memory slot for batch of size %d\n", __func__, balloc->get_n_tokens());

                    return 1;
                }
            case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
                {
                    LLAMA_LOG_ERROR("%s: compute failed while preparing batch of size %d\n", __func__, balloc->get_n_tokens());

                    return -2;
                }
        }

        break;
    }

    // reserve output buffer
    if (output_reserve(n_outputs_all) < n_outputs_all) {
        LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
        return -2;
    };

    // start a new sampling transaction for this logical batch
    for (const auto & entry : sampling.samplers) {
        llama_sampler_backend_begin(entry.second);
    }

    int64_t n_outputs_prev = 0;
    int64_t n_tokens_prev  = 0;

    // ordering for the layer input device buffer
    llama_context * inject_src     = has_embd_row ? cparams.ctx_other : nullptr;
    ggml_backend_t  inject_backend = nullptr;
    if (inject_src) {
        inject_backend = inject_src->ev_layer_inp_written ? backend_from_dev(inject_src->layer_inp_dev_dev) : nullptr;
        if (inject_backend) {
            // wait on the host: a device-side wait would stall our queue for the whole target batch,
            // which trips the Metal command buffer timeout on long prompts
            ggml_backend_event_synchronize(inject_src->ev_layer_inp_written.get());
        } else {
            inject_src->synchronize();
        }
    }
    if (layer_inp_dev && ev_layer_inp_read && ev_layer_inp_read_recorded) {
        // do not overwrite rows the reader has not consumed yet
        ggml_backend_event_wait(layer_inp_backend, ev_layer_inp_read.get());
    }

    do {
        const auto & ubatch = mctx->get_ubatch();

        // count the outputs in this ubatch
        {
            int32_t n_outputs_new = 0;

            if (n_outputs_all == n_tokens_all) {
                n_outputs_new = ubatch.n_tokens;
            } else {
                for (uint32_t i = 0; i < ubatch.n_tokens; i++) {
                    n_outputs_new += (int32_t) (ubatch.output[i] != 0);
                }
            }

            // needs to happen before the graph is built
            n_outputs = n_outputs_new;
        }

        ggml_status status;

        const auto * res = process_ubatch(ubatch, ctx_type_to_graph_type(cparams.ctx_type), mctx.get(), status);

        if (!res) {
            // the last ubatch failed or was aborted -> remove all positions of that ubatch from the memory module
            llama_pos pos_min[LLAMA_MAX_SEQ];
            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                pos_min[s] = std::numeric_limits<llama_pos>::max();
            }

            for (uint32_t i = 0; i < ubatch.n_tokens; ++i) {
                const auto & seq_id = ubatch.seq_id[i][0];

                pos_min[seq_id] = std::min(pos_min[seq_id], ubatch.pos[i]);
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (pos_min[s] == std::numeric_limits<llama_pos>::max()) {
                    continue;
                }

                LLAMA_LOG_WARN("%s: removing memory module entries for seq_id = %d, pos = [%d, +inf)\n", __func__, s, pos_min[s]);

                memory->seq_rm(s, pos_min[s], -1);
            }

            switch (status) {
                case GGML_STATUS_ABORTED:      return  2;
                case GGML_STATUS_ALLOC_FAILED: return -2;
                case GGML_STATUS_FAILED:       return -3;
                case GGML_STATUS_SUCCESS:      GGML_ABORT("should not happen");
            }
        }

        // plot the computation graph in dot format (for debugging purposes)
        //if (n_past%100 == 0) {
        //    ggml_graph_dump_dot(gf, NULL, "llama.dot");
        //}

        auto * t_logits  = res->get_logits();
        auto * t_embd    = cparams.embeddings       ? res->get_embd()     : nullptr;
        auto * t_h_nextn = cparams.embeddings_nextn ? res->get_h_nextn()  : nullptr;

        if (t_embd && res->get_embd_pooled()) {
            t_embd = res->get_embd_pooled();
        }

        // extract logits
        if (logits.data && t_logits && n_outputs > 0 && needs_raw_logits(ubatch, sampling.samplers)) {
            ggml_backend_t backend_res = ggml_backend_sched_get_tensor_backend(sched.get(), t_logits);
            GGML_ASSERT(backend_res != nullptr);
            GGML_ASSERT(logits.data != nullptr);

            float * logits_out = logits.data + n_outputs_prev*n_vocab;

            if (n_outputs) {
                GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                GGML_ASSERT((n_outputs_prev + n_outputs)*n_vocab <= (int64_t) logits.size);
                ggml_backend_tensor_get_async(backend_res, t_logits, logits_out, 0, n_outputs*n_vocab*sizeof(float));
            }
        }

        // extract embeddings
        if (embd.data && t_embd && n_outputs > 0) {
            ggml_backend_t backend_embd = ggml_backend_sched_get_tensor_backend(sched.get(), t_embd);
            GGML_ASSERT(backend_embd != nullptr);

            switch (cparams.pooling_type) {
                case LLAMA_POOLING_TYPE_NONE:
                    {
                        // extract token embeddings
                        GGML_ASSERT(embd.data != nullptr);
                        const uint32_t n_embd_out = hparams.n_embd_out();
                        float * embd_out = embd.data + n_outputs_prev*n_embd_out;

                        if (n_outputs) {
                            GGML_ASSERT( n_outputs_prev + n_outputs <= n_outputs_all);
                            GGML_ASSERT((n_outputs_prev + n_outputs)*n_embd_out <= (int64_t) embd.size);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_out, 0, n_outputs*n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_MEAN:
                case LLAMA_POOLING_TYPE_CLS:
                case LLAMA_POOLING_TYPE_LAST:
                    {
                        // extract sequence embeddings (cleared before processing each batch)
                        auto & embd_seq_out = embd_seq;

                        // use n_embd_out (not n_embd_inp) - the pooled embedding has the model's
                        // output dimension, which differs from input dimension for deepstack models (e.g. qwen3vl)
                        const uint32_t n_embd_out = hparams.n_embd_out();

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_embd_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_embd_out*seq_idx)*sizeof(float), n_embd_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_RANK:
                    {
                        // extract the rerank score - n_cls_out floats per sequence
                        auto & embd_seq_out = embd_seq;

                        const uint32_t n_cls_out = hparams.n_cls_out;

                        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
                            const llama_seq_id seq_id  = ubatch.seq_id_unq[s];
                            const int32_t      seq_idx = ubatch.seq_idx[seq_id];

                            embd_seq_out[seq_id].resize(n_cls_out);
                            ggml_backend_tensor_get_async(backend_embd, t_embd, embd_seq_out[seq_id].data(), (n_cls_out*seq_idx)*sizeof(float), n_cls_out*sizeof(float));
                        }
                    } break;
                case LLAMA_POOLING_TYPE_UNSPECIFIED:
                    {
                        GGML_ABORT("unknown pooling type");
                    }
            }
        }

        // [TAG_EXTRACT_TARGET_EMBEDDINGS]
        bool extract_all_idxs = extract_layer_inputs(res, n_tokens_prev, ubatch.n_tokens);

        // extract nextn embeddings before
        // only meaningful in LLAMA_POOLING_TYPE_NONE (per-token); other pooling modes are ignored.
        {
            const bool masked    = cparams.embeddings_nextn_masked;
            const int64_t n_rows = masked ? n_outputs       : (int64_t) ubatch.n_tokens;
            const int64_t offset = masked ? n_outputs_prev  : n_tokens_prev;

            if (embd_nextn.data && t_h_nextn && n_rows > 0 && cparams.pooling_type == LLAMA_POOLING_TYPE_NONE) {
                ggml_backend_t backend_h = ggml_backend_sched_get_tensor_backend(sched.get(), t_h_nextn);
                GGML_ASSERT(backend_h != nullptr);

                const uint32_t n_embd  = hparams.n_embd_out();
                float * embd_nextn_out = embd_nextn.data + offset*n_embd;

                GGML_ASSERT((offset + n_rows)*n_embd <= (int64_t) embd_nextn.size);
                ggml_backend_tensor_get_async(backend_h, t_h_nextn, embd_nextn_out, 0, n_rows*n_embd*sizeof(float));
                extract_all_idxs = extract_all_idxs || !masked;
            }
        }

        if (extract_all_idxs) {
            GGML_ASSERT(ubatch.data && ubatch.data->batch_idxs.size() == ubatch.n_tokens);
            GGML_ASSERT(embd_batch_idxs.size() == (size_t) n_tokens_prev);
            const auto & batch_idxs = ubatch.data->batch_idxs;
            embd_batch_idxs.insert(embd_batch_idxs.end(), batch_idxs.begin(), batch_idxs.end());
        }

        if (has_samplers) {
            const auto stride = n_vocab;

            // async copy the sampling data from the backend to the host
            copy_tensor_async_rows(res->t_sampled,        sampling.sampled,    1,      n_outputs_prev, sched.get());
            copy_tensor_async_rows(res->t_sampled_logits, sampling.logits,     stride, n_outputs_prev, sched.get(), &sampling.logits_count);
            copy_tensor_async_rows(res->t_sampled_probs,  sampling.probs,      stride, n_outputs_prev, sched.get(), &sampling.probs_count);
            copy_tensor_async_rows(res->t_candidates,     sampling.candidates, stride, n_outputs_prev, sched.get(), &sampling.candidates_count);
        }

        n_outputs_prev += n_outputs;
        n_tokens_prev  += ubatch.n_tokens;
    } while (mctx->next());

    if (layer_inp_dev && ev_layer_inp_written) {
        ggml_backend_event_record(ev_layer_inp_written.get(), layer_inp_backend);
    }
    if (inject_src) {
        if (inject_backend) {
            ggml_backend_event_record(inject_src->ev_layer_inp_read.get(), inject_backend);
            inject_src->ev_layer_inp_read_recorded = true;
        } else {
            synchronize();
        }
    }

    // set to total number of outputs in the batch, for use in llama_get_logits_ith
    n_outputs = n_outputs_all;

    // set output mappings
    if (n_outputs > 0) {
        bool sorted_output = true;

        auto & out_ids = balloc->get_out_ids();

        GGML_ASSERT(out_ids.size() == (size_t) n_outputs);

        for (int64_t i = 0; i < n_outputs; ++i) {
            int64_t out_id = out_ids[i];
            output_ids[out_id] = i;
            if (out_id != i) {
                sorted_output = false;
            }
        }

        // make the outputs have the same order they had in the user-provided batch
        // note: this is mostly relevant for recurrent models atm
        if (!sorted_output && n_outputs > 1) {
            GGML_ASSERT((size_t) n_outputs == out_ids.size());

            // TODO: is there something more efficient which also minimizes swaps?
            // selection sort, to minimize swaps (from https://en.wikipedia.org/wiki/Selection_sort)
            for (uint32_t i = 0; i < n_outputs - 1; ++i) {
                uint32_t j_min = i;
                for (uint32_t j = i + 1; j < n_outputs; ++j) {
                    if (out_ids[j] < out_ids[j_min]) {
                        j_min = j;
                    }
                }
                if (j_min == i) {
                    continue;
                }
                std::swap(out_ids[i], out_ids[j_min]);

                // remember the swaps and apply them lazily upon logits/embeddings access
                output_swaps.push_back({ i, j_min });
            }

            std::fill(output_ids.begin(), output_ids.end(), -1);

            for (uint32_t i = 0; i < n_outputs; ++i) {
                output_ids[out_ids[i]] = i;
            }
        }
    }

    // wait for the computation to finish (automatically done when obtaining the model output)
    //synchronize();

    return 0;
}

//
// output
//

uint32_t llama_context::output_reserve(int32_t n_outputs) {
    const auto & hparams = model.hparams;
    const auto & vocab   = model.vocab;

    const int64_t n_outputs_max = std::max<int64_t>(n_outputs, n_seq_max());

    const auto n_batch    = cparams.n_batch;
    const auto n_vocab    = vocab.n_tokens();
    const auto n_embd     = hparams.n_embd;
    const auto n_embd_out = hparams.n_embd_out();

    bool has_logits     = !cparams.embeddings || graph_has_logits;
    bool has_embd       = cparams.embeddings;
    bool has_embd_nextn = cparams.embeddings_nextn;

    // TODO: hacky enc-dec support
    if (model.arch == LLM_ARCH_T5) {
        has_logits = true;
        has_embd   = true;
    }

    size_t backend_float_count = 0;
    size_t backend_token_count = 0;
    size_t embd_layer_inp_float_count = 0;

    logits.size     = has_logits     ? n_vocab*n_outputs_max     : 0;
    embd.size       = has_embd       ? n_embd_out*n_outputs_max  : 0;
    embd_nextn.size = has_embd_nextn ? n_embd_out*n_outputs_max  : 0;

    if (has_embd_nextn && !cparams.embeddings_nextn_masked) {
        // unmasked: nextn row exists for every token in the batch, not just
        // those flagged via batch.logits[i] -> size by token count instead.
        embd_nextn.size = (size_t) n_embd_out * n_batch;
    }

    for (bool enabled : cparams.embeddings_layer_inp) {
        if (enabled && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp_float_count += (size_t) n_embd * n_batch;
        }
    }

    // Allocate backend sampling output buffers if there are backend samplers configured.
    const bool has_sampling = !sampling.samplers.empty();
    if (has_sampling) {
        backend_float_count = 2 * n_vocab * n_outputs_max;      // logits + probs
        backend_token_count = (1 + n_vocab) * n_outputs_max;    // sampled + candidates
    }

    if (output_ids.empty()) {
        // init, never resized afterwards
        output_ids.resize(n_batch);
    }

    const size_t prev_size = buf_output ? ggml_backend_buffer_get_size(buf_output.get()) : 0;
    const size_t new_size  =
        (logits.size + embd.size + embd_nextn.size + embd_layer_inp_float_count + backend_float_count) * sizeof(float) +
        (                                                                         backend_token_count) * sizeof(llama_token);

    // alloc only when more than the current capacity is required
    // TODO: also consider shrinking the buffer
    if (!buf_output || prev_size < new_size) {
        if (buf_output) {
#ifndef NDEBUG
            // This doesn't happen often, but may be annoying in some cases (like the HellaSwag benchmark)
            LLAMA_LOG_DEBUG("%s: reallocating output buffer from size %.02f MiB to %.02f MiB\n", __func__, prev_size / 1024.0 / 1024.0, new_size / 1024.0 / 1024.0);
#endif
            synchronize();

            // TODO: not needed?
            buf_output = nullptr;
            logits.data = nullptr;
            embd.data = nullptr;
            embd_nextn.data = nullptr;
            for (auto & layer_inp : embd_layer_inp) {
                layer_inp = {nullptr, 0};
            }
        }

        auto * buft = ggml_backend_cpu_buffer_type();
        // try to use the host buffer of the device where the output tensor is allocated for faster transfer to system memory
        auto * output_dev = model.dev_output();
        auto * output_dev_host_buft = output_dev ? ggml_backend_dev_host_buffer_type(output_dev) : nullptr;
        if (output_dev_host_buft) {
            buft = output_dev_host_buft;
        }
        buf_output.reset(ggml_backend_buft_alloc_buffer(buft, new_size));
        if (buf_output == nullptr) {
            LLAMA_LOG_ERROR("%s: failed to allocate output buffer of size %.2f MiB\n", __func__, new_size / (1024.0 * 1024.0));
            return 0;
        }
        ggml_backend_buffer_clear(buf_output.get(), 0);
    }

    float * output_base = (float *) ggml_backend_buffer_get_base(buf_output.get());

    size_t offset = 0;
    uint8_t * base = (uint8_t *) output_base;

    logits = has_logits ? buffer_view<float>{output_base, logits.size} : buffer_view<float>{nullptr, 0};
    offset += logits.size * sizeof(float);

    embd = has_embd ? buffer_view<float>{(float *) (base + offset), embd.size} : buffer_view<float>{nullptr, 0};
    offset += embd.size * sizeof(float);

    embd_nextn = has_embd_nextn ? buffer_view<float>{(float *) (base + offset), embd_nextn.size} : buffer_view<float>{nullptr, 0};
    offset += embd_nextn.size * sizeof(float);

    for (uint32_t il = 0; il < embd_layer_inp.size(); ++il) {
        if (cparams.embeddings_layer_inp[il] && !cparams.embeddings_layer_inp_dev) {
            embd_layer_inp[il] = buffer_view<float>{(float *) (base + offset), (size_t) n_embd * n_batch};
            offset += embd_layer_inp[il].size * sizeof(float);
        } else {
            embd_layer_inp[il] = buffer_view<float>{nullptr, 0};
        }
    }

    if (has_sampling) {
        sampling.logits = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.logits.size * sizeof(float);

        sampling.probs = {(float *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.probs.size * sizeof(float);

        sampling.sampled = {(llama_token *) (base + offset), (size_t)n_outputs_max};
        offset += sampling.sampled.size * sizeof(llama_token);

        sampling.candidates = {(llama_token *) (base + offset), (size_t)(n_vocab*n_outputs_max)};
        offset += sampling.candidates.size * sizeof(llama_token);

        // The count vectors keep track of the actual number of logits/probs/candidates
        // copied from the backend for each output row.

        sampling.logits_count.resize(n_outputs_max);
        sampling.probs_count.resize(n_outputs_max);
        sampling.candidates_count.resize(n_outputs_max);

        std::fill(sampling.logits_count.begin(),     sampling.logits_count.end(),     0);
        std::fill(sampling.probs_count.begin(),      sampling.probs_count.end(),      0);
        std::fill(sampling.candidates_count.begin(), sampling.candidates_count.end(), 0);

        std::fill_n(sampling.sampled.data, sampling.sampled.size, LLAMA_TOKEN_NULL);
    } else {
        sampling.logits     = {nullptr, 0};
        sampling.probs      = {nullptr, 0};
        sampling.sampled    = {nullptr, 0};
        sampling.candidates = {nullptr, 0};

        sampling.logits_count.clear();
        sampling.probs_count.clear();
        sampling.candidates_count.clear();
    }

    // set all ids as invalid (negative)
    std::fill(output_ids.begin(), output_ids.end(), -1);

    this->n_outputs = 0;

    GGML_ASSERT(n_outputs_max <= cparams.n_outputs_max);

    return n_outputs_max;
}

bool llama_context::extract_layer_inputs(const llm_graph_result * res, size_t token_offset, size_t n_tokens) {
    bool extracted = false;
    if (cparams.embeddings_layer_inp_dev) {
        return extracted;
    }
    for (uint32_t il = 0; il < cparams.embeddings_layer_inp.size(); ++il) {
        if (!cparams.embeddings_layer_inp[il]) {
            continue;
        }
        if (!embd_layer_inp[il].has_data()) {
            GGML_ABORT("output layer input buffer not allocated");
        }
        ggml_tensor * t = res->get_layer_inp((int) il);
        if (!t) {
            GGML_ABORT("layer input tensor not found");
        }

        const size_t nbytes = ggml_nbytes(t);
        const size_t nfloats = nbytes / sizeof(float);
        GGML_ASSERT(n_tokens > 0);
        GGML_ASSERT(nfloats % n_tokens == 0);

        const size_t row_floats = nfloats / n_tokens;
        GGML_ASSERT(row_floats == model.hparams.n_embd);
        const size_t dst_offset = token_offset * row_floats;
        GGML_ASSERT(dst_offset + nfloats <= embd_layer_inp[il].size);

        ggml_backend_t backend = ggml_backend_sched_get_tensor_backend(sched.get(), t);
        GGML_ASSERT(backend != nullptr);
        // Tensor-split backends require a zero source offset.
        ggml_backend_tensor_get_async(backend, t, embd_layer_inp[il].data + dst_offset, 0, nbytes);
        extracted = true;
    }
    return extracted;
}

void llama_context::output_reorder() {
    const uint64_t n_vocab     = model.vocab.n_tokens();
    const uint64_t n_embd      = model.hparams.n_embd;
    const uint64_t n_embd_out  = model.hparams.n_embd_out();

    for (size_t s = 0; s < output_swaps.size(); ++s) {
        const uint64_t i0 = output_swaps[s].i0;
        const uint64_t i1 = output_swaps[s].i1;

        if (logits.size > 0) {
            for (uint64_t k = 0; k < n_vocab; k++) {
                std::swap(logits.data[i0*n_vocab + k], logits.data[i1*n_vocab + k]);
            }
        }

        if (embd.size > 0) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd.data[i0*n_embd_out + k], embd.data[i1*n_embd_out + k]);
            }
        }

        if (embd_nextn.size > 0 && cparams.embeddings_nextn_masked) {
            for (uint64_t k = 0; k < n_embd_out; k++) {
                std::swap(embd_nextn.data[i0*n_embd_out + k], embd_nextn.data[i1*n_embd_out + k]);
            }
        }

        if (!sampling.samplers.empty()) {
            assert(sampling.logits.size > 0);
            assert(sampling.probs.size > 0);
            assert(sampling.candidates.size > 0);
            assert(sampling.sampled.size > 0);
            assert(sampling.logits_count.size() > 0);
            assert(sampling.probs_count.size() > 0);
            assert(sampling.candidates_count.size() > 0);

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.logits.data[i0*n_vocab + k], sampling.logits.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.probs.data[i0*n_vocab + k], sampling.probs.data[i1*n_vocab + k]);
            }

            for (uint64_t k = 0; k < n_vocab; ++k) {
                std::swap(sampling.candidates.data[i0*n_vocab + k], sampling.candidates.data[i1*n_vocab + k]);
            }

            std::swap(sampling.sampled.data[i0],     sampling.sampled.data[i1]);
            std::swap(sampling.logits_count[i0],     sampling.logits_count[i1]);
            std::swap(sampling.probs_count[i0],      sampling.probs_count[i1]);
            std::swap(sampling.candidates_count[i0], sampling.candidates_count[i1]);
        }
    }

    output_swaps.clear();

    // [TAG_EXTRACT_TARGET_EMBEDDINGS]
    // Layer inputs and unmasked NextN embeddings contain all token rows, independent of logits selection.
    for (size_t i = 0; i < embd_batch_idxs.size(); ++i) {
        while (embd_batch_idxs[i] != (int32_t) i) {
            const int32_t j = embd_batch_idxs[i];
            GGML_ASSERT(j >= 0 && (size_t) j < embd_batch_idxs.size());
            if (embd_nextn.has_data() && !cparams.embeddings_nextn_masked) {
                for (size_t k = 0; k < n_embd_out; ++k) {
                    std::swap(embd_nextn.data[i*n_embd_out + k], embd_nextn.data[j*n_embd_out + k]);
                }
            }
            for (auto & layer : embd_layer_inp) {
                if (layer.has_data()) {
                    for (size_t k = 0; k < n_embd; ++k) {
                        std::swap(layer.data[i*n_embd + k], layer.data[j*n_embd + k]);
                    }
                }
            }
            std::swap(embd_batch_idxs[i], embd_batch_idxs[j]);
        }
    }
    embd_batch_idxs.clear();
}

//
// graph
//

uint32_t llama_context::graph_max_nodes(uint32_t n_tokens) const {
    uint32_t res;
    if (model.arch == LLM_ARCH_KIMI_K3 || model.arch == LLM_ARCH_GLM5_NEXT) {
        // the n_tokens*40 budget below is exhausted at ubatch 3840
        res = std::max<uint32_t>(n_tokens * 160, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_HRM_TEXT) {
        // the 128-slot looped graph needs roughly one stack per token budget
        res = std::max<uint32_t>(n_tokens * 80, 64u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_QWEN3NEXT ||
        model.arch == LLM_ARCH_KIMI_LINEAR ||
        model.arch == LLM_ARCH_METIS16 ||
        model.arch == LLM_ARCH_BAILINGMOE3 ||
        model.arch == LLM_ARCH_QWEN35 ||
        model.arch == LLM_ARCH_QWEN35MOE ||
        model.arch == LLM_ARCH_CLEF ||
        model.arch == LLM_ARCH_CLOVER_MOE ||
        model.arch == LLM_ARCH_QWEN4EXP ||
        model.arch == LLM_ARCH_DEEPSEEK4 ||
        model.arch == LLM_ARCH_DEEPSEEK41 ||
        model.arch == LLM_ARCH_XING4_0 ||
        (model.arch == LLM_ARCH_DFLASH && model.hparams.dsv4_hc_mult > 0) ||
        model.arch == LLM_ARCH_NANBEIGE ||
        model.arch == LLM_ARCH_MINIMAX_01 ||
        model.arch == LLM_ARCH_MINIMAX_M3 ||
        model.arch == LLM_ARCH_HY_V4) {
        res = std::max<uint32_t>(n_tokens * 40, 32u * model.n_tensors());
    } else if (model.arch == LLM_ARCH_DFLASH && model.hparams.dflash_selector_rank > 0) {
        // DFlash2's convolutions and selector are shape work rather than matmuls,
        // so they cost ~8.6 nodes per tensor against ~5.9 for a plain DFlash draft
        res = std::max<uint32_t>(1024u, 12u*model.n_tensors());
    } else {
        res = std::max<uint32_t>(1024u, 8u*model.n_tensors());
        for (const auto & lora : model.loras) {
            res += lora->get_n_nodes();
        }
    }

    // the mixed MoE layers of the expert cache: two sides of the expert part, the lookups and the count (docs/DECISIONS.md 72)
    if (model.hparams.n_expert > 0 && llama_expert_cache_params::enabled()) {
        res += model.hparams.n_layer()*(6*model.hparams.n_expert_used_max() + 96);
        // the stream path: the CPU side in graphs of their own (their tensors and graph objects, docs/DECISIONS.md 75)
        res += model.hparams.n_layer()*(4*model.hparams.n_expert_used_max() + 160) + 256;
    }

    // every sampler builds n_outputs_max_per_seq chains, see llm_graph_context::build_sampling
    for (const auto & [seq_id, sampler] : sampling.samplers) {
        res += llama_sampler_backend_n_nodes(sampler) * cparams.n_outputs_max_per_seq;
    }

    if (cparams.training) {
        res *= 4;
    }

    return res;
}

llm_graph_result * llama_context::get_gf_res_reserve() const {
    return static_cast<llm_graph_result *>(gf_res_reserve.get());
}

llm_graph_result * llama_context::get_gf_res_prev() {
    auto & res = gf_res_prev[n_outputs > 0];
    if (!res) {
        res.reset(new llm_graph_result(gf_res_reserve->get_max_nodes()));
    }
    return res.get();
}

// pack sampler outputs into as few sequences as possible before using sequences without samplers
static void ubatch_prepare_reserve(
              llama_ubatch                            & ubatch,
              uint32_t                                  n_outputs,
        const std::map<llama_seq_id, llama_sampler *> & samplers,
              uint32_t                                  n_outputs_max_per_seq) {
    const uint32_t n_seqs       = ubatch.n_seqs;
    const uint32_t n_seq_tokens = ubatch.n_seq_tokens;

    for (uint32_t s = 0; s < n_seqs; ++s) {
        for (uint32_t t = 0; t < n_seq_tokens; ++t) {
            const uint32_t i = s * n_seq_tokens + t;
            ubatch.n_seq_id[i] = 1;
            ubatch.seq_id[i] = &ubatch.seq_id_unq[s];
        }
    }

    // sequences with a sampler that fit in this ubatch
    std::vector<uint32_t> sampler_seqs;
    std::vector<bool> has_sampler(n_seqs, false);
    for (const auto & entry : samplers) {
        const llama_seq_id seq_id = entry.first;
        if (seq_id < 0 || (uint32_t) seq_id >= n_seqs) {
            continue;
        }

        sampler_seqs.push_back(seq_id);
        has_sampler[seq_id] = true;
    }

    uint32_t n_outputs_set = 0;

    const uint32_t n_outputs_per_seq = std::min(n_seq_tokens, n_outputs_max_per_seq);
    for (uint32_t s : sampler_seqs) {
        if (n_outputs_set >= n_outputs) {
            break;
        }

        for (uint32_t t = 0; t < n_outputs_per_seq && n_outputs_set < n_outputs; ++t) {
            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }

    // use sequences without samplers for any remaining outputs
    for (uint32_t t = 0; t < n_seq_tokens && n_outputs_set < n_outputs; ++t) {
        for (uint32_t s = 0; s < n_seqs && n_outputs_set < n_outputs; ++s) {
            if (has_sampler[s]) {
                continue;
            }

            ubatch.output[s * n_seq_tokens + t] = true;
            ++n_outputs_set;
        }
    }
}

ggml_cgraph * llama_context::graph_reserve(
        uint32_t n_tokens, uint32_t n_seqs, uint32_t n_outputs, const llama_memory_context_i * mctx, bool split_only, size_t * sizes) {
    LLAMA_LOG_DEBUG("%s: reserving a graph for ubatch with n_tokens = %4u, n_seqs = %2u, n_outputs = %4u\n", __func__, n_tokens, n_seqs, n_outputs);
    GGML_ASSERT(n_outputs >= 1);

    if (n_tokens % n_seqs != 0) {
        n_tokens = ((n_tokens + (n_seqs - 1)) / n_seqs) * n_seqs; // round to next multiple of n_seqs
        LLAMA_LOG_DEBUG("%s: making n_tokens a multiple of n_seqs - n_tokens = %u, n_seqs = %u, n_outputs = %u\n", __func__, n_tokens, n_seqs, n_outputs);
    }

    ggml_backend_sched_reset(sched.get());

    // when the scheduler is reset, we cannot reuse old graphs, so we reset the previous graph results
    for (auto & res : gf_res_prev) {
        if (res) {
            res->reset();
        }
    }
    gf_res_prev_active = nullptr;

    // store the n_outputs as it is, and restore it afterwards
    // TODO: not sure if needed, might simplify in the future by removing this
    const auto save_n_outputs = this->n_outputs;

    this->n_outputs = n_outputs;

    llama_batch_allocr balloc(model.hparams.n_pos_per_embd());
    llama_ubatch ubatch = balloc.ubatch_reserve(n_tokens/n_seqs, n_seqs);

    ubatch_prepare_reserve(ubatch, n_outputs, sampling.samplers, cparams.n_outputs_max_per_seq);

    auto * res = gf_res_reserve.get();

    const auto gparams = graph_params(res, ubatch, mctx, ctx_type_to_graph_type(cparams.ctx_type));

    res->reset();

    auto * gf = model.build_graph(gparams);

    // check the graph before scheduling: cross-backend copies break the producer chain that the check follows
    if (!hadamard_verified && gf && (!model.hdmd.rot.empty() || !model.hdmd.inv.empty())) {
        llama_verify_hadamard_graph(gf, model.hdmd.rot, model.hdmd.inv, moe_cache.get());
        hadamard_verified = true;
    }

    this->n_input_tensors = llama_graph_n_input_tensors(gf);
    this->n_outputs = save_n_outputs;

    // initialize scheduler with the specified graph
    if (split_only) {
        if (sizes) {
            ggml_backend_sched_reserve_size(sched.get(), gf, sizes);
        } else {
            ggml_backend_sched_split_graph(sched.get(), gf);
        }
    } else if (!ggml_backend_sched_reserve(sched.get(), gf)) {
        GGML_ASSERT(!sizes);
        LLAMA_LOG_ERROR("%s: failed to allocate compute buffers\n", __func__);
        return nullptr;
    }

    return gf;
}

llm_graph_params llama_context::graph_params(
                        llm_graph_result * res,
                      const llama_ubatch & ubatch,
            const llama_memory_context_i * mctx,
                          llm_graph_type   gtype) const {
    return {
        /*.model       =*/ &model,
        /*.hparams     =*/ model.hparams,
        /*.cparams     =*/ cparams,
        /*.ubatch      =*/ ubatch,
        /*.gtype       =*/ gtype,
        /*.sched       =*/ sched.get(),
        /*.backend_cpu =*/ backend_cpu,
        /*.cvec        =*/ cvec.get(),
        /*.loras       =*/ loras.get(),
        /*.mctx        =*/ mctx,
        /*.cross       =*/ &cross,
        /*.moe_cache   =*/ moe_cache.get(),
        /*.ecache      =*/ ecache.get(),
        /*.ecache_gen  =*/ ecache ? ecache->generation() : 0,
        /*.prec_policy =*/ &model.prec_policy,
        /*.hdmd        =*/ model.hdmd.rot.empty() ? nullptr : &model.hdmd,
        /*.layer_inp_dev =*/ layer_inp_dev,
        /*.layer_inp_src =*/ supports_embd_row() ? cparams.ctx_other->get_layer_inp_dev() : nullptr,
        /*.samplers    =*/ sampling.samplers,
        /*.n_outputs   =*/ n_outputs,
        /*.cb          =*/ graph_get_cb(),
        /*.res         =*/ res,
    };
}

void llama_context::sched_graph_realloc(ggml_backend_sched_t sched, ggml_cgraph * gf, bool backend_ids_changed, bool graph_size_changed, void * user_data) {
    // reallocating after the backend assignments changed is expected, trace only the unexpected ones
    if (backend_ids_changed) {
        return;
    }

    auto * lctx = static_cast<llama_context *>(user_data);

    if (graph_size_changed) {
        lctx->n_reallocs_diff++;
    } else {
        lctx->n_reallocs_same++;
    }

    LLAMA_LOG_INFO("%s: graph reallocation: nodes = %d (changed = %d), splits = %d, n_same = %d, n_diff = %d\n",
            __func__, ggml_graph_n_nodes(gf), graph_size_changed, ggml_backend_sched_get_n_splits(sched),
            lctx->n_reallocs_same, lctx->n_reallocs_diff);
}

ggml_status llama_context::graph_compute(
            ggml_cgraph * gf,
                   bool   batched) {
    int n_threads        = batched ? cparams.n_threads_batch : cparams.n_threads;
    ggml_threadpool_t tp = batched ? threadpool_batch        : threadpool;

    if (backend_cpu != nullptr) {
        auto * reg = ggml_backend_dev_backend_reg(ggml_backend_get_device(backend_cpu));
        auto * set_threadpool_fn = (decltype(ggml_backend_cpu_set_threadpool) *) ggml_backend_reg_get_proc_address(reg, "ggml_backend_cpu_set_threadpool");
        if (set_threadpool_fn) {
            set_threadpool_fn(backend_cpu, tp);
        }
    }

    // set the number of threads for all the backends
    for (const auto & set_n_threads_fn : set_n_threads_fns) {
        // the expert cache: the CPU side of a mixed generation graph with fewer threads (LLAMA_EXPERT_CACHE_CPU_THREADS, 0: all)
        static const int ec_threads = getenv("LLAMA_EXPERT_CACHE_CPU_THREADS") ? atoi(getenv("LLAMA_EXPERT_CACHE_CPU_THREADS")) : 0;
        const int nt = ecache && !batched && ec_threads > 0 && set_n_threads_fn.first == backend_cpu ? std::min(n_threads, ec_threads) : n_threads;
        set_n_threads_fn.second(set_n_threads_fn.first, nt);
    }

    copy_experts.reset();

    auto status = ggml_backend_sched_graph_compute_async(sched.get(), gf);
    if (status != GGML_STATUS_SUCCESS) {
        LLAMA_LOG_ERROR("%s: ggml_backend_sched_graph_compute_async failed with error %d\n", __func__, status);
    }

    // fprintf(stderr, "splits: %d\n", ggml_backend_sched_get_n_splits(sched));

    return status;
}

bool llama_context::sched_skip_cpu(ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);
    if (!lctx->ecache) {
        return false;
    }
    // the CPU side of a mixed MoE layer: its result (ffn_moe_cpu_out-<il>) and the CPU ids of its selections (-1: cached),
    // read back by now with the other inputs of the split
    ggml_tensor * out = nullptr;
    const ggml_tensor * ids = nullptr;
    int il = -1;
    static const char pfx_out[] = "ffn_moe_cpu_out-";
    static const char pfx_cpu[] = "ffn_moe_cpu_";
    for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
        ggml_tensor * t = ggml_graph_node(graph, i);
        if (strncmp(t->name, pfx_out, sizeof(pfx_out) - 1) == 0) {
            out = t;
            il  = atoi(t->name + sizeof(pfx_out) - 1);
        } else if (!ids && t->op == GGML_OP_MUL_MAT_ID && strncmp(t->name, pfx_cpu, sizeof(pfx_cpu) - 1) == 0) {
            ids = t->src[2];
        }
    }
    if (!out || !ids || !ids->data || !out->data || !ggml_is_contiguous(ids) || ids->type != GGML_TYPE_I32 ||
        (ids->buffer && !ggml_backend_buffer_is_host(ids->buffer)) || (out->buffer && !ggml_backend_buffer_is_host(out->buffer))) {
        return false;
    }
    // only a split that is the CPU side and nothing else: every node of it feeds the result (with the CPU as the device, or
    // without the overlap, a split holds more)
    {
        std::set<const ggml_tensor *> in_split;
        for (int i = 0; i < ggml_graph_n_nodes(graph); ++i) {
            in_split.insert(ggml_graph_node(graph, i));
        }
        std::set<const ggml_tensor *> feeds;
        std::vector<const ggml_tensor *> todo = { out };
        while (!todo.empty()) {
            const ggml_tensor * t = todo.back();
            todo.pop_back();
            if (!in_split.count(t) || !feeds.insert(t).second) {
                continue;
            }
            for (int j = 0; j < GGML_MAX_SRC; ++j) {
                if (t->src[j]) {
                    todo.push_back(t->src[j]);
                }
            }
            if (t->view_src) {
                todo.push_back(t->view_src);
            }
        }
        if (feeds.size() != in_split.size()) {
            return false;
        }
    }
    const int64_t n = ggml_nelements(ids);
    const int32_t * id = (const int32_t *) ids->data;
    int64_t n_cpu = 0;
    for (int64_t i = 0; i < n; ++i) {
        n_cpu += id[i] != -1;
    }
    lctx->ecache->note_cpu_side(il, lctx->ecache_ubatch_gen, n, n_cpu);
    if (n_cpu > 0) {
        return false;
    }
    // every selection cached: no CPU sum, a zero one goes to the device
    memset(out->data, 0, ggml_nbytes(out));
    return true;
}

bool llama_context::sched_copy_experts(ggml_backend_t backend, const ggml_tensor * src, ggml_tensor * dst, ggml_cgraph * graph, void * user_data) {
    auto * lctx = static_cast<llama_context *>(user_data);

    // the slot maps of the MoE cache
    if (lctx->moe_cache && lctx->moe_cache->copy(backend, src, dst, graph)) {
        return true;
    }

    auto & st = lctx->copy_experts;

    // the ids must be computed before the split starts, so only the first node of the split is considered
    if (ggml_graph_n_nodes(graph) == 0) {
        return false;
    }
    const ggml_tensor * node = ggml_graph_node(graph, 0);
    if (node->op != GGML_OP_MUL_MAT_ID || node->src[0] != dst) {
        return false;
    }

    const ggml_tensor * ids = node->src[2];
    if (ggml_nelements(ids) == 0) {
        return true;
    }

    const int64_t n_expert    = src->ne[2];
    const size_t  expert_size = src->nb[2];

    if (ids != st.ids || (int64_t) st.used.size() != n_expert) {
        st.ids_data.resize(ggml_nbytes(ids)/sizeof(int32_t));
        const int64_t t0 = ggml_time_us();
        ggml_backend_tensor_get_async(backend, ids, st.ids_data.data(), 0, ggml_nbytes(ids));
        ggml_backend_synchronize(backend);
        lctx->pp_readbacks++;
        lctx->pp_readback_us += ggml_time_us() - t0;

        st.used.assign(n_expert, false);
        for (int64_t i1 = 0; i1 < ids->ne[1]; i1++) {
            for (int64_t i0 = 0; i0 < ids->ne[0]; i0++) {
                const int32_t id = st.ids_data[i1*ids->nb[1]/sizeof(int32_t) + i0*ids->nb[0]/sizeof(int32_t)];
                // -1: a skipped slot (the cached experts of the prompt's old path are read from the banks)
                if (id < 0) {
                    continue;
                }
                GGML_ASSERT(id < n_expert);
                st.used[id] = true;
            }
        }

        st.ids = ids;
    }

    // group consecutive experts and copy them together
    for (int64_t first = 0; first < n_expert; ) {
        if (!st.used[first]) {
            first++;
            continue;
        }
        int64_t last = first;
        while (last + 1 < n_expert && st.used[last + 1]) {
            last++;
        }

        // the experts in the MoE cache (or the expert cache, docs/DECISIONS.md 72) are copied from device memory, the others
        // are uploaded
        int64_t next = first;
        for (int64_t e = first; e <= last && (lctx->moe_cache || lctx->ecache); ) {
            const int64_t n = lctx->moe_cache ? lctx->moe_cache->copy_experts(backend, src, dst, e, last) :
                lctx->ecache->copy_experts(backend, src, dst, e, last);
            if (n == 0) {
                e++;
                continue;
            }
            lctx->pp_d2d_bytes += n*expert_size;
            if (next < e) {
                ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + next*expert_size, next*expert_size, (e - next)*expert_size);
                lctx->pp_up_bytes += (e - next)*expert_size;
            }
            e   += n;
            next = e;
        }

        // copy a bit extra to ensure there are no NaNs in the padding of the last expert, this is necessary for MMQ in the CUDA backend
        const size_t offset  = next*expert_size;
        const size_t padding = last < n_expert - 1 ? std::min<size_t>(expert_size, 512) : 0;
        const size_t size    = (last + 1 - next)*expert_size + padding;
        if (size > 0) {
            ggml_backend_tensor_set_async(backend, dst, (const uint8_t *) src->data + offset, offset, size);
            lctx->pp_up_bytes += size;
        }

        first = last + 1;
    }

    return true;
}

llm_graph_cb llama_context::graph_get_cb() const {
    return [&](const llama_ubatch & ubatch, ggml_tensor * cur, const char * name, int il) {
        if (il >= 0) {
            ggml_format_name(cur, "%s-%d", name, il);
        } else {
            ggml_set_name(cur, name);
        }

        // - norm may be automatically assigned to the backend of the previous layer, increasing data transfer between backends
        // - force the last op of the layer on the specified backend to avoid running it on the backend of the next layer due to scheduling
        // FIXME: fix in ggml_backend_sched
        const bool full_offload = model.n_gpu_layers() > model.hparams.n_layer_all;
        // parked: every weight and the memory are in host memory, the device gets no op (its compute buffer stays empty:
        // docs/DECISIONS.md 64)
        if (!parked && (ubatch.n_tokens < 32 || full_offload)) {
            if (il != -1 && (strcmp(name, "norm") == 0 || strcmp(name, "l_last") == 0)) {
                const auto & dev_layer = model.dev_layer(il);
                for (const auto & backend : backends) {
                    if (ggml_backend_get_device(backend.get()) == dev_layer) {
                        if (ggml_backend_supports_op(backend.get(), cur)) {
                            ggml_backend_sched_set_tensor_backend(sched.get(), cur, backend.get());
                        }
                    }
                }
            }
        }
    };
}

//
// state save/load
//

class llama_io_write_dummy : public llama_io_write_i {
public:
    llama_io_write_dummy(bool skip_tensors) : skip_tensors(skip_tensors) {}

    void write(const void * /* src */, size_t size) override {
        size_written += size;
    }

    void write_tensor(ggml_tensor * /* tensor */, size_t /* offset */, size_t size) override {
        if (skip_tensors) {
            return;
        }

        size_written += size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    const bool skip_tensors;

    size_t size_written = 0;
};

class llama_io_write_host : public llama_io_write_i {
public:
    llama_io_write_host(
            uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_write_host() {
        if (winfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(winfos.size());
        offsets.reserve(winfos.size());
        sizes.reserve(winfos.size());
        data_offsets.reserve(winfos.size());

        for (const auto & winfo : winfos) {
            tensors.push_back(winfo.tensor);
            offsets.push_back(winfo.offset);
            sizes.push_back(winfo.size);
            data_offsets.push_back(winfo.data_offset);
        }

        std::vector<const ggml_tensor *> const_tensors(tensors.begin(), tensors.end());
        ggml_backend_tensor_get_n(const_tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), winfos.size());
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save the write for later during destruction
        winfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;
};

class llama_io_read_host : public llama_io_read_i {
public:
    llama_io_read_host(const uint8_t * p, size_t len) : ptr(p), base_ptr(p), buf_size(len) {}

    ~llama_io_read_host() {
        if (rinfos.empty()) {
            return;
        }

        std::vector<ggml_tensor *> tensors;
        std::vector<size_t> offsets;
        std::vector<size_t> sizes;
        std::vector<size_t> data_offsets;
        tensors.reserve(rinfos.size());
        offsets.reserve(rinfos.size());
        sizes.reserve(rinfos.size());
        data_offsets.reserve(rinfos.size());

        for (const auto & rinfo : rinfos) {
            tensors.push_back(rinfo.tensor);
            offsets.push_back(rinfo.offset);
            sizes.push_back(rinfo.size);
            data_offsets.push_back(rinfo.data_offset);
        }

        ggml_backend_tensor_set_n(tensors.data(), base_ptr, offsets.data(), sizes.data(), data_offsets.data(), rinfos.size());
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }

        // save for later during destruction
        rinfos.push_back({tensor, (size_t) (ptr - base_ptr), size, offset});

        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void discard() override {
        rinfos.clear();
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    const uint8_t * base_ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        size_t data_offset;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;
};

class llama_io_write_file : public llama_io_write_i {
public:
    llama_io_write_file(llama_file * f) : file(f) {}

    void write(const void * src, size_t size) override {
        file->write_raw(src, size);
        size_written += size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        ggml_backend_tensor_get(tensor, temp_buffer.data(), offset, size);
        write(temp_buffer.data(), temp_buffer.size());
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    llama_file * file;
    size_t size_written = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_read_file : public llama_io_read_i {
public:
    llama_io_read_file(llama_file * f) : file(f) {}

    void read(void * dst, size_t size) override {
        file->read_raw(dst, size);
        size_read += size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        temp_buffer.resize(size);
        read(temp_buffer.data(), size);
        ggml_backend_tensor_set(tensor, temp_buffer.data(), offset, size);
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    llama_file * file;
    size_t size_read = 0;
    std::vector<uint8_t> temp_buffer;
};

class llama_io_write_device : public llama_io_write_i {
public:
    llama_io_write_device(uint8_t * p, size_t len, llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs)  {
    }

    ~llama_io_write_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += winfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ 2*mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
            mbuf.cpy.reserve(mbuf.n_tensors);
        }

        for (const auto & winfo : winfos) {
            auto * buft = ggml_backend_buffer_get_type(winfo.tensor->buffer);

            GGML_ASSERT(winfo.size % ggml_type_size(winfo.tensor->type) == 0);
            const int64_t n = winfo.size/ggml_type_size(winfo.tensor->type)*ggml_blck_size(winfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d      (mbuf.ctx.get(), winfo.tensor, n, winfo.offset));
            mbuf.cpy.push_back(ggml_new_tensor_1d(mbuf.ctx.get(), winfo.tensor->type, n));
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            auto & mbuf_cur = mbufs[buft];

            bool need_alloc = false;

            need_alloc = need_alloc || (!mbuf_cur.buf);
            need_alloc = need_alloc || (mbuf_cur.org.size() != mbuf.org.size());
            need_alloc = need_alloc || (mbuf_cur.total_size != mbuf.total_size);

            if (!need_alloc) {
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    auto * org0 = mbuf_cur.org[i];
                    auto * org1 = mbuf.org[i];

                    if (!ggml_are_same_shape(org0, org1)) {
                        need_alloc = true;
                        break;
                    }

                    if (org0->view_src != org1->view_src || org0->view_offs != org1->view_offs) {
                        need_alloc = true;
                        break;
                    }
                }
            }

            if (need_alloc) {
                if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                    mbuf_cur = std::move(mbuf);

                    mbuf_cur.buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(mbuf_cur.ctx.get(), buft));

                    LLAMA_LOG_INFO("%s: allocated '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);
                } else {
                    //LLAMA_LOG_INFO("%s: reallocating tensors in '%s' buffer %.3f MiB\n", __func__, ggml_backend_buft_name(buft), mbuf.total_size/1024.0/1024.0);

                    // save the old buffer and allocate the new tensors in it
                    auto buf = std::move(mbuf_cur.buf);

                    mbuf_cur = std::move(mbuf);

                    ggml_tallocr talloc = ggml_tallocr_new(buf.get());

                    for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                        ggml_backend_view_init(mbuf_cur.org[i]);
                        ggml_tallocr_alloc(&talloc, mbuf_cur.cpy[i]);
                    }

                    mbuf_cur.buf = std::move(buf);
                }
            }

            std::vector<const ggml_tensor *> srcs(mbuf_cur.org.begin(), mbuf_cur.org.end());
            std::vector<ggml_tensor *> dsts(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
            ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.org.size());
        }
    }

    void write(const void * src, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(ptr, src, size);
        ptr += size;
        size_written += size;
        buf_size -= size;
    }

    void write_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save the write for later during destruction
        winfos.push_back({tensor, ptr, size, offset});
    }

    size_t n_bytes() override {
        return size_written;
    }

private:
    uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_written = 0;

    struct write_info {
        ggml_tensor * tensor;
        uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<write_info> winfos;

    llama_memory_buffers & mbufs;
};

class llama_io_read_device : public llama_io_read_i {
public:
    llama_io_read_device(const uint8_t * p, size_t len, const llama_memory_buffers & mbufs) : ptr(p), buf_size(len), mbufs(mbufs) {
    }

    ~llama_io_read_device() {
        llama_memory_buffers mbufs_new;

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            mbufs_new[buft].n_tensors++;
            mbufs_new[buft].total_size += rinfo.size;
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            ggml_init_params params = {
                /*.mem_size   =*/ mbuf.n_tensors*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            mbuf.ctx.reset(ggml_init(params));

            mbuf.org.reserve(mbuf.n_tensors);
        }

        for (const auto & rinfo : rinfos) {
            auto * buft = ggml_backend_buffer_get_type(rinfo.tensor->buffer);

            GGML_ASSERT(rinfo.size % ggml_type_size(rinfo.tensor->type) == 0);
            const int64_t n = rinfo.size/ggml_type_size(rinfo.tensor->type)*ggml_blck_size(rinfo.tensor->type);

            auto & mbuf = mbufs_new[buft];

            mbuf.org.push_back(ggml_view_1d(mbuf.ctx.get(), rinfo.tensor, n, rinfo.offset));

            ggml_backend_view_init(mbuf.org.back());
        }

        for (auto & [buft, mbuf] : mbufs_new) {
            const auto & mbuf_cur = mbufs.at(buft);

            if (!mbuf_cur.buf || mbuf_cur.total_size != mbuf.total_size) {
                GGML_ABORT("%s: memory buffer mismatch\n", __func__);
            }

            if (mbuf_cur.n_tensors == mbuf.n_tensors) {
                // an equal tensor count does not imply the same chunking, e.g. save ranges [2,1] vs restore runs [1,2]
                bool same_chunking = true;
                for (size_t i = 0; i < mbuf_cur.org.size(); ++i) {
                    if (ggml_nbytes(mbuf_cur.cpy[i]) != ggml_nbytes(mbuf.org[i])) {
                        same_chunking = false;
                        break;
                    }
                }

                if (same_chunking) {
                    // same chunking: copy 1:1 by index
                    std::vector<const ggml_tensor *> srcs(mbuf_cur.cpy.begin(), mbuf_cur.cpy.end());
                    std::vector<ggml_tensor *> dsts(mbuf.org.begin(), mbuf.org.end());
                    ggml_backend_tensor_copy_n(srcs.data(), dsts.data(), mbuf_cur.cpy.size());
                    continue;
                }
            }

            // different chunking: copy the write-side data (mbuf_cur.cpy) into the read-side targets (mbuf.org)
            // with a byte cursor. Write and read enumerate the same logical data in the same order but may chunk
            // it differently (even with an equal number of tensors), so copy across tensor boundaries rather than
            // 1:1 by index.
            const size_t total = mbuf_cur.total_size;

            ggml_init_params params_scratch = {
                /*.mem_size   =*/ 2*(mbuf_cur.cpy.size() + mbuf.org.size())*ggml_tensor_overhead(),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ggml_context * ctx_scratch = ggml_init(params_scratch);

            size_t src_pos  = 0;
            size_t dst_pos  = 0;
            size_t src_j    = 0;
            size_t dst_i    = 0;
            size_t src_base = 0;
            size_t dst_base = 0;

            std::vector<const ggml_tensor *> chunk_srcs;
            std::vector<ggml_tensor *> chunk_dsts;
            chunk_srcs.reserve(mbuf_cur.cpy.size() + mbuf.org.size());
            chunk_dsts.reserve(mbuf_cur.cpy.size() + mbuf.org.size());

            while (src_pos < total) {
                const auto & src_t = mbuf_cur.cpy[src_j];
                const auto & dst_t = mbuf.org[dst_i];

                const size_t src_size = ggml_nbytes(src_t);
                const size_t dst_size = ggml_nbytes(dst_t);

                const size_t src_off  = src_pos - src_base;
                const size_t dst_off  = dst_pos - dst_base;

                const size_t n_copy = std::min(src_size - src_off, dst_size - dst_off);

                GGML_ASSERT(n_copy % ggml_type_size(src_t->type) == 0);
                const int64_t n_el = n_copy / ggml_type_size(src_t->type) * ggml_blck_size(src_t->type);

                auto * src_v = ggml_view_1d(ctx_scratch, src_t, n_el, src_off);
                ggml_backend_view_init(src_v);
                auto * dst_v = ggml_view_1d(ctx_scratch, dst_t, n_el, dst_off);
                ggml_backend_view_init(dst_v);

                chunk_srcs.push_back(src_v);
                chunk_dsts.push_back(dst_v);

                src_pos += n_copy;
                dst_pos += n_copy;

                if (src_pos - src_base == src_size) {
                    src_base = src_pos;
                    ++src_j;
                }
                if (dst_pos - dst_base == dst_size) {
                    dst_base = dst_pos;
                    ++dst_i;
                }
            }

            GGML_ASSERT(src_pos == total && dst_pos == total);
            // any tensors left unvisited hold no data
            for (size_t i = src_j; i < mbuf_cur.cpy.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf_cur.cpy[i]) == 0);
            }
            for (size_t i = dst_i; i < mbuf.org.size(); ++i) {
                GGML_ASSERT(ggml_nbytes(mbuf.org[i]) == 0);
            }

            ggml_backend_tensor_copy_n(chunk_srcs.data(), chunk_dsts.data(), chunk_srcs.size());

            ggml_free(ctx_scratch);
        }

        GGML_ASSERT(buf_size == 0);
    }

    void read(void * dst, size_t size) override {
        if (size > buf_size) {
            throw std::runtime_error("unexpectedly reached end of buffer");
        }
        memcpy(dst, ptr, size);
        ptr += size;
        size_read += size;
        buf_size -= size;
    }

    void read_tensor(ggml_tensor * tensor, size_t offset, size_t size) override {
        // save for later during destruction
        rinfos.push_back({tensor, ptr, size, offset});
    }

    void discard() override {
        rinfos.clear();
        buf_size = 0;
    }

    size_t n_bytes() override {
        return size_read;
    }

private:
    const uint8_t * ptr;
    size_t buf_size = 0;
    size_t size_read = 0;

    struct read_info {
        ggml_tensor * tensor;
        const uint8_t * ptr;
        size_t size;
        size_t offset;
    };
    std::vector<read_info> rinfos;

    const llama_memory_buffers & mbufs;
};

size_t llama_context::state_get_size() {
    llama_io_write_dummy io(false);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_get_data(uint8_t * dst, size_t size) {
    llama_io_write_host io(dst, size);
    try {
        return state_write_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_set_data(const uint8_t * src, size_t size) {
    llama_io_read_host io(src, size);
    try {
        return state_read_data(io);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io.discard();
        return 0;
    }
}

static constexpr uint32_t io_magic = 0xaf143cd8;

size_t llama_context::state_seq_get_size(llama_seq_id seq_id, llama_state_seq_flags flags) {
    llama_io_write_dummy io(flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE);
    try {
        io.write(&io_magic, sizeof(io_magic));
        io.write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error getting state size: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_get_data(llama_seq_id seq_id, uint8_t * dst, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_write_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        io = std::make_unique<llama_io_write_device>(dst, size, mem_storage[seq_id]);
    } else {
        io = std::make_unique<llama_io_write_host>(dst, size);
    }

    try {
        io->write(&io_magic, sizeof(io_magic));
        io->write(&seq_id, sizeof(seq_id));

        return state_seq_write_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving state: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_context::state_seq_set_data(llama_seq_id seq_id, const uint8_t * src, size_t size, llama_state_seq_flags flags) {
    std::unique_ptr<llama_io_read_i> io;
    if (flags & LLAMA_STATE_SEQ_FLAGS_ON_DEVICE) {
        // create a temporary io to read the magic and the src seq_id
        io = std::make_unique<llama_io_read_host>(src, size);

        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        GGML_ASSERT(mem_storage.find(seq_id_read) != mem_storage.end());

        io = std::make_unique<llama_io_read_device>(src, size, mem_storage[seq_id_read]);
    } else {
        io = std::make_unique<llama_io_read_host>(src, size);
    }

    try {
        uint32_t magic_read;
        io->read(&magic_read, sizeof(magic_read));
        if (io_magic != magic_read) {
            throw std::runtime_error("wrong sequence state magic");
        }

        llama_seq_id seq_id_read;
        io->read(&seq_id_read, sizeof(seq_id_read));

        return state_seq_read_data(*io, seq_id, flags);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading state: %s\n", __func__, err.what());
        io->discard();
        return 0;
    }
}

bool llama_context::state_load_file(const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // sanity checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_SESSION_MAGIC || version != LLAMA_SESSION_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for session file: %08x, %08x\n", __func__, magic, version);
            return false;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in session file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return false;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t n_state_size_cur = file.size() - file.tell();

        llama_io_read_file io( &file);
        const size_t n_read = state_read_data(io);

        if (n_read != n_state_size_cur) {
            LLAMA_LOG_ERROR("%s: did not read all of the session file data! size %zu, got %zu\n", __func__, n_state_size_cur, n_read);
            return false;
        }
    }

    return true;
}

bool llama_context::state_save_file(const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_SESSION_MAGIC);
    file.write_u32(LLAMA_SESSION_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_write_data(io);

    return true;
}

size_t llama_context::state_seq_load_file(llama_seq_id seq_id, const char * filepath, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    llama_file file(filepath, "rb");

    // version checks
    {
        const uint32_t magic   = file.read_u32();
        const uint32_t version = file.read_u32();

        if (magic != LLAMA_STATE_SEQ_MAGIC || version != LLAMA_STATE_SEQ_VERSION) {
            LLAMA_LOG_ERROR("%s: unknown (magic, version) for sequence state file: %08x, %08x\n", __func__, magic, version);
            return 0;
        }
    }

    // load the prompt
    {
        const uint32_t n_token_count = file.read_u32();

        if (tokens_out == nullptr) {
            const size_t n_token_max = (file.size() - file.tell()) / sizeof(llama_token);
            if (n_token_count > n_token_max) {
                LLAMA_LOG_ERROR("%s: token count in sequence state file exceeds the file size! %u > %zu\n", __func__, n_token_count, n_token_max);
                return 0;
            }

            *n_token_count_out = n_token_count;
            return file.tell();
        }

        if (n_token_count > n_token_capacity) {
            LLAMA_LOG_ERROR("%s: token count in sequence state file exceeded capacity! %u > %zu\n", __func__, n_token_count, n_token_capacity);
            return 0;
        }

        file.read_raw(tokens_out, sizeof(llama_token) * n_token_count);
        *n_token_count_out = n_token_count;
    }

    // restore the context state
    {
        const size_t state_size = file.size() - file.tell();
        llama_io_read_file io(&file);
        const size_t nread = state_seq_read_data(io, seq_id, 0);
        if (!nread) {
            LLAMA_LOG_ERROR("%s: failed to restore sequence state\n", __func__);
            return 0;
        }
        GGML_ASSERT(nread <= state_size);
        GGML_ASSERT(nread + sizeof(uint32_t) * 3 + sizeof(llama_token) * *n_token_count_out == file.tell());
    }

    return file.tell();
}

size_t llama_context::state_seq_save_file(llama_seq_id seq_id, const char * filepath, const llama_token * tokens, size_t n_token_count) {
    llama_file file(filepath, "wb");

    file.write_u32(LLAMA_STATE_SEQ_MAGIC);
    file.write_u32(LLAMA_STATE_SEQ_VERSION);

    // save the prompt
    file.write_u32((uint32_t) n_token_count);
    file.write_raw(tokens, sizeof(llama_token) * n_token_count);

    // save the context state using stream saving
    llama_io_write_file io(&file);
    state_seq_write_data(io, seq_id, 0);

    const size_t res = file.tell();
    GGML_ASSERT(res == sizeof(uint32_t) * 3 + sizeof(llama_token) * n_token_count + io.n_bytes());

    return res;
}

size_t llama_context::state_write_data(llama_io_write_i & io) {
    LLAMA_LOG_DEBUG("%s: writing state\n", __func__);

    // write model info
    {
        LLAMA_LOG_DEBUG("%s: - writing model info\n", __func__);

        const std::string arch_str = llm_arch_name(model.arch);
        io.write_string(arch_str);
        // TODO: add more model-specific info which should prevent loading the session file if not identical
    }

    if (memory != nullptr) {
        LLAMA_LOG_DEBUG("%s: - writing memory module\n", __func__);
        memory->state_write(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_read_data(llama_io_read_i & io) {
    LLAMA_LOG_DEBUG("%s: reading state\n", __func__);

    // read model info
    {
        LLAMA_LOG_DEBUG("%s: - reading model info\n", __func__);

        const std::string cur_arch_str = llm_arch_name(model.arch);

        std::string arch_str;
        io.read_string(arch_str);
        if (cur_arch_str != arch_str) {
            throw std::runtime_error(format("wrong model arch: '%s' instead of '%s'", arch_str.c_str(), cur_arch_str.c_str()));
        }
        // TODO: add more info which needs to be identical but which is not verified otherwise
    }

    if (memory) {
        LLAMA_LOG_DEBUG("%s: - reading memory module\n", __func__);

        memory->state_read(io);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_write_data(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_write(io, seq_id, flags);
    }

    return io.n_bytes();
}

size_t llama_context::state_seq_read_data(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    if (memory) {
        memory->state_read(io, seq_id, flags);
    }

    return io.n_bytes();
}

//
// perf
//

llama_perf_context_data llama_context::perf_get_data() const {
    llama_perf_context_data data = {};

    data.t_start_ms  = 1e-3 * t_start_us;
    data.t_load_ms   = 1e-3 * t_load_us;
    data.t_p_eval_ms = 1e-3 * t_p_eval_us;
    data.t_eval_ms   = 1e-3 * t_eval_us;
    data.n_p_eval    = std::max(1, n_p_eval);
    data.n_eval      = std::max(1, n_eval);
    data.n_reused    = std::max(0, n_reused);

    data.n_reallocs_same = n_reallocs_same;
    data.n_reallocs_diff = n_reallocs_diff;

    return data;
}

void llama_context::perf_reset() {
    t_start_us  = ggml_time_us();
    t_eval_us   = n_eval = 0;
    t_p_eval_us = n_p_eval = 0;
    n_reused    = 0;

    // note: the reallocation counters are not reset - they track the lifetime totals for this context
}

llama_memory_breakdown llama_context::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, llama_memory_breakdown_data> ret;
    for (const auto & [buft, size] : model.memory_breakdown()) {
        ret[buft].model += size;
    }
    if (memory) {
        for (const auto & [buft, size] : memory->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (moe_cache) {
        for (const auto & [buft, size] : moe_cache->memory_breakdown()) {
            ret[buft].context += size;
        }
    }
    if (ecache && !ecache->released()) {
        ret[ggml_backend_dev_buffer_type(ecache->device())].context += ecache->bytes() + ecache->table_bytes();
    }
    if (model.no_alloc()) {
        for (size_t i = 0; i < backends.size(); ++i) {
            ggml_backend_t             backend = backends[i].get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            if (buft) {
                ret[buft].compute += backend_buf_exp_size[i];
            }
        }
    } else {
        for (const auto & backend_ptr : backends) {
            ggml_backend_t             backend = backend_ptr.get();
            ggml_backend_buffer_type_t buft    = ggml_backend_sched_get_buffer_type(sched.get(), backend);
            if (buft) { // a parked scheduler has the host backends only
                ret[buft].compute += ggml_backend_sched_get_buffer_size(sched.get(), backend);
            }
        }
    }
    return ret;
}

//
// training
//

static void llama_set_param(struct ggml_tensor * tensor, llama_opt_param_filter param_filter, void * userdata) {
    if (!tensor || tensor->type != GGML_TYPE_F32) {
        return;
    }
    if (!param_filter(tensor, userdata)) {
        return;
    }
    if (strcmp(tensor->name, "token_embd.weight") == 0) {
        return; // FIXME
    }
    if (strcmp(tensor->name, "rope_freqs.weight") == 0) {
        return; // FIXME
    }
    ggml_set_param(tensor);
}

void llama_context::opt_init(struct llama_model * model, struct llama_opt_params lopt_params) {
    GGML_ASSERT(!opt_ctx);
    model->hparams.n_ctx_train = lopt_params.n_ctx_train > 0 ? lopt_params.n_ctx_train : n_ctx();
    const uint32_t n_batch     = std::min(this->n_batch(),  model->hparams.n_ctx_train);
    const uint32_t n_ubatch    = std::min(this->n_ubatch(), n_batch);
    GGML_ASSERT(model->hparams.n_ctx_train % n_batch  == 0);
    GGML_ASSERT(n_batch                    % n_ubatch == 0);

    if (cparams.flash_attn) {
        LLAMA_LOG_INFO("%s: disabling flash attention, FLASH_ATTN_EXT has no backward pass\n", __func__);
        cparams.flash_attn = false;
    }

    // gradients cannot flow through the KV cache, so the attention reads the K and V of the current ubatch directly
    if (n_ubatch == cparams.n_ctx) {
        cparams.training = true;
    } else {
        LLAMA_LOG_WARN("%s: n_ubatch (%u) != n_ctx (%u), the K and V projections will not receive gradients\n", __func__, n_ubatch, cparams.n_ctx);
    }

    // the training graph is different, need to reserve again
    sched_need_reserve = true;
    sched_reserve();

    ggml_opt_params opt_params = ggml_opt_default_params(sched.get(), GGML_OPT_LOSS_TYPE_CROSS_ENTROPY);
    opt_params.opt_period      = n_batch / n_ubatch;
    opt_params.get_opt_pars    = lopt_params.get_opt_pars;
    opt_params.get_opt_pars_ud = lopt_params.get_opt_pars_ud;
    opt_params.optimizer       = lopt_params.optimizer_type;
    opt_ctx = ggml_opt_init(opt_params);

    llama_opt_param_filter param_filter = lopt_params.param_filter;
    void * param_filter_ud              = lopt_params.param_filter_ud;

  //llama_set_param(model->tok_embd,        param_filter, param_filter_ud); // FIXME
    llama_set_param(model->type_embd,       param_filter, param_filter_ud);
    llama_set_param(model->pos_embd,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm,        param_filter, param_filter_ud);
    llama_set_param(model->tok_norm_b,      param_filter, param_filter_ud);
    llama_set_param(model->output_norm,     param_filter, param_filter_ud);
    llama_set_param(model->output_norm_b,   param_filter, param_filter_ud);
    llama_set_param(model->output,          param_filter, param_filter_ud);
    llama_set_param(model->output_b,        param_filter, param_filter_ud);
    llama_set_param(model->output_norm_enc, param_filter, param_filter_ud);
    llama_set_param(model->cls,             param_filter, param_filter_ud);
    llama_set_param(model->cls_b,           param_filter, param_filter_ud);
    llama_set_param(model->cls_out,         param_filter, param_filter_ud);
    llama_set_param(model->cls_out_b,       param_filter, param_filter_ud);
    llama_set_param(model->cls_norm,        param_filter, param_filter_ud);

    for (struct llama_layer & layer : model->layers) {
        for (size_t i = 0; i < sizeof(layer)/sizeof(struct ggml_tensor *); ++i) {
            llama_set_param(reinterpret_cast<struct ggml_tensor **>(&layer)[i], param_filter, param_filter_ud);
        }
    }
}

void llama_context::opt_epoch_iter(
        ggml_opt_dataset_t               dataset,
        ggml_opt_result_t                result,
        const std::vector<llama_token> & tokens,
        const std::vector<llama_token> & labels_sparse,
        llama_batch                    & batch,
        ggml_opt_epoch_callback          callback,
        bool                             train,
        int64_t                          idata_in_loop,
        int64_t                          ndata_in_loop,
        int64_t                          t_loop_start) {
    GGML_ASSERT(opt_ctx);
    const uint32_t n_ctx    = llama_model_n_ctx_train(&model);
    const uint32_t n_batch  = std::min(this->n_batch(),  n_ctx);
    const uint32_t n_ubatch = std::min(this->n_ubatch(), n_batch);

    memory->clear(true);

    for (uint32_t pos_ctx = 0; pos_ctx < n_ctx; pos_ctx += n_batch) {
        batch.n_tokens = n_batch;
        for (uint32_t pos_batch = 0; pos_batch < n_batch; ++pos_batch) {
            batch.token   [pos_batch]    = tokens[pos_ctx + pos_batch];
            batch.pos     [pos_batch]    = pos_ctx + pos_batch;
            batch.n_seq_id[pos_batch]    = 1;
            batch.seq_id  [pos_batch][0] = 0;
            batch.logits  [pos_batch]    = true;
        }

        // TODO: use llama_batch_ext here
        {
            llama_batch_compat compat(this, batch);
            if (!balloc->init(*compat.batch_ext, model.vocab, true)) {
                LLAMA_LOG_ERROR("%s: failed to initialize batch\n", __func__);
                return;
            }
        }

        const uint32_t n_tokens_all = balloc->get_n_tokens();

        n_queued_tokens += n_tokens_all;

        embd_seq.clear();

        uint32_t n_outputs_all = n_tokens_all;

        auto mctx = memory->init_batch(*balloc, cparams.n_ubatch, true);
        if (!mctx || mctx->get_status() != LLAMA_MEMORY_STATUS_SUCCESS) {
            LLAMA_LOG_ERROR("%s: could not initialize batch\n", __func__);
            break;
        }

        // reserve output buffer
        if (output_reserve(n_outputs_all) < n_outputs_all) {
            LLAMA_LOG_ERROR("%s: could not reserve space for batch with %d outputs\n", __func__, n_outputs_all);
            GGML_ABORT("TODO: handle this error");
        };

        uint32_t pos_batch = 0;
        do {
            const auto & ubatch = mctx->get_ubatch();

            n_outputs = ubatch.n_tokens;

            if (!mctx->apply()) {
                LLAMA_LOG_ERROR("%s: failed to update the memory context\n", __func__);
                break;
            }

            auto * res = get_gf_res_prev();

            const auto gparams = graph_params(res, ubatch, mctx.get(), ctx_type_to_graph_type(cparams.ctx_type));

            // the optimizer graph is allocated outside sched, so the next decode must rebuild
            gf_res_prev_active = nullptr;
            res->reset();

            auto * gf = model.build_graph(gparams);

            struct ggml_context * ctx_compute_opt;
            {
                const size_t size_gf = ggml_graph_size(gf);
                const size_t size_meta = 4*size_gf*ggml_tensor_overhead() + 2*ggml_graph_overhead_custom(size_gf, /*grads = */ true);
                struct ggml_init_params params = {
                    /*.mem_size   =*/ size_meta,
                    /*.mem_buffer =*/ nullptr,
                    /*.no_alloc   =*/ true,
                };
                ctx_compute_opt = ggml_init(params);
            }
            ggml_opt_prepare_alloc(opt_ctx, ctx_compute_opt, gf, res->get_inp_tokens(), res->get_logits());
            ggml_opt_alloc(opt_ctx, train);

            res->set_inputs(&ubatch);
            {
                struct ggml_tensor * labels = ggml_opt_labels(opt_ctx);
                GGML_ASSERT(labels->ne[1] == n_ubatch);
                ggml_set_zero(labels);
                const float onef = 1.0f;
                for (uint32_t pos_ubatch = 0; pos_ubatch < n_ubatch; ++pos_ubatch) {
                    const uint32_t ilabel = pos_ctx + pos_batch + pos_ubatch;
                    GGML_ASSERT(labels_sparse[ilabel] < labels->ne[0]);
                    ggml_backend_tensor_set(labels, &onef, (pos_ubatch*labels->ne[0] + labels_sparse[ilabel])*sizeof(float), sizeof(float));
                }
            }
            copy_experts.reset();
            ggml_opt_eval(opt_ctx, result);
            if (callback) {
                callback(train, opt_ctx, dataset, result, idata_in_loop + (pos_ctx + pos_batch)/n_ubatch + 1, ndata_in_loop, t_loop_start);
            }
            ggml_free(ctx_compute_opt);

            pos_batch += ubatch.n_tokens;
        } while (mctx->next());
    }
}

void llama_context::opt_epoch(
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    const uint32_t n_ctx    = this->n_ctx();
    const uint32_t n_batch  = std::min(cparams.n_batch,  n_ctx);
    const uint32_t n_ubatch = std::min(cparams.n_ubatch, n_batch);
    const  int64_t ndata    = ggml_opt_dataset_ndata(dataset);

    GGML_ASSERT(idata_split >= 0);
    GGML_ASSERT(idata_split <= ndata);

    const uint32_t ubatch_per_ctx = n_ctx / n_ubatch;

    struct llama_batch batch = llama_batch_init(n_batch, 0, 1);
    std::vector<llama_token>        tokens(n_ctx);
    std::vector<llama_token> labels_sparse(n_ctx);

    int64_t idata = 0;

    int64_t t_loop_start = ggml_time_us();
    int64_t ndata_in_loop = idata_split*ubatch_per_ctx;
    for (; idata < idata_split; ++idata) {
        constexpr bool train = true;
        const int64_t idata_in_loop = idata*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_train, tokens, labels_sparse, batch,
            callback_train, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    t_loop_start = ggml_time_us();
    ndata_in_loop = (ndata - idata_split)*ubatch_per_ctx;
    for (; idata < ndata; ++idata) {
        constexpr bool train = false;
        const int64_t idata_in_loop = (idata - idata_split)*ubatch_per_ctx;

        ggml_opt_dataset_get_batch_host(dataset, tokens.data(), n_ctx*sizeof(llama_token), labels_sparse.data(), idata);
        opt_epoch_iter(dataset, result_eval, tokens, labels_sparse, batch,
            callback_eval, train, idata_in_loop, ndata_in_loop, t_loop_start);
    }

    llama_batch_free(batch);
}

//
// interface implementation
//

llama_context_params llama_context_default_params() {
    llama_context_params result = {
        /*.n_ctx                       =*/ 512,
        /*.n_batch                     =*/ 2048,
        /*.n_ubatch                    =*/ 512,
        /*.n_seq_max                   =*/ 1,
        /*.n_rs_seq                    =*/ 0,
        /*.n_outputs_max               =*/ 0,
        /*.n_outputs_max_per_seq       =*/ 1,
        /*.n_threads                   =*/ GGML_DEFAULT_N_THREADS, // TODO: better default
        /*.n_threads_batch             =*/ GGML_DEFAULT_N_THREADS,
        /*.ctx_type                    =*/ LLAMA_CONTEXT_TYPE_DEFAULT,
        /*.rope_scaling_type           =*/ LLAMA_ROPE_SCALING_TYPE_UNSPECIFIED,
        /*.pooling_type                =*/ LLAMA_POOLING_TYPE_UNSPECIFIED,
        /*.attention_type              =*/ LLAMA_ATTENTION_TYPE_UNSPECIFIED,
        /*.flash_attn_type             =*/ LLAMA_FLASH_ATTN_TYPE_AUTO,
        /*.rope_freq_base              =*/ 0.0f,
        /*.rope_freq_scale             =*/ 0.0f,
        /*.yarn_ext_factor             =*/ -1.0f,
        /*.yarn_attn_factor            =*/ -1.0f,
        /*.yarn_beta_fast              =*/ -1.0f,
        /*.yarn_beta_slow              =*/ -1.0f,
        /*.yarn_orig_ctx               =*/ 0,
        /*.defrag_thold                =*/ -1.0f,
        /*.cb_eval                     =*/ nullptr,
        /*.cb_eval_user_data           =*/ nullptr,
        /*.type_k                      =*/ GGML_TYPE_F16,
        /*.type_v                      =*/ GGML_TYPE_F16,
        /*.moe_cache_size              =*/ 0,
        /*.n_ctx_init                  =*/ 0,
        /*.zone_vram_margin            =*/ 0,
        /*.abort_callback              =*/ nullptr,
        /*.abort_callback_data         =*/ nullptr,
        /*.embeddings                  =*/ false,
        /*.offload_kqv                 =*/ true,
        /*.no_perf                     =*/ true,
        /*.op_offload                  =*/ true,
        /*.swa_full                    =*/ true,
        /*.kv_unified                  =*/ false,
        /*.sampler                     =*/ nullptr,
        /*.n_sampler                   =*/ 0,
        /*.ctx_other                   =*/ nullptr,
    };

    return result;
}

llama_context * llama_init_from_model(
                 llama_model * model,
        llama_context_params   params) {
    if (!model) {
        LLAMA_LOG_ERROR("%s: model cannot be NULL\n", __func__);
        return nullptr;
    }

    if (params.n_batch == 0 && params.n_ubatch == 0) {
        LLAMA_LOG_ERROR("%s: n_batch and n_ubatch cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.n_ctx == 0 && model->hparams.n_ctx_train == 0) {
        LLAMA_LOG_ERROR("%s: n_ctx and model->hparams.n_ctx_train cannot both be zero\n", __func__);
        return nullptr;
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && model->arch == LLM_ARCH_GROK) {
        LLAMA_LOG_WARN("%s: flash_attn is not compatible with Grok - forcing off\n", __func__);
        params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }

    if (model->split_mode() == LLAMA_SPLIT_MODE_TENSOR) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for SPLIT_MODE_TENSOR\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
            LLAMA_LOG_ERROR("%s: SPLIT_MODE_TENSOR requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
        if (model->get_split_state_ud.n_devices == 1) {
            LLAMA_LOG_WARN("%s: SPLIT_MODE_TENSOR being used for a single device is not recommended\n", __func__);
        }
    }

    if ((model->hparams.is_mla() || model->arch == LLM_ARCH_DEEPSEEK4 || model->arch == LLM_ARCH_DEEPSEEK41) && params.type_k != params.type_v) {
        LLAMA_LOG_ERROR("%s: model does not support different K (%s) and V (%s) cache types\n", __func__, ggml_type_name(params.type_k), ggml_type_name(params.type_v));
        return nullptr;
    }

    if (ggml_is_quantized(params.type_v) && params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_ENABLED) {
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_AUTO) {
            LLAMA_LOG_INFO("%s: enabling flash_attn since it is required for quantized V cache\n", __func__);
            params.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
        }
        if (params.flash_attn_type == LLAMA_FLASH_ATTN_TYPE_DISABLED) {
            LLAMA_LOG_ERROR("%s: quantized V cache requires flash_attn to be enabled\n", __func__);
            return nullptr;
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_k)) {
        const uint32_t blck_size = ggml_blck_size(params.type_k);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_k(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: K cache type %s with block size %u does not divide n_embd_head_k=%u\n",
                    __func__, ggml_type_name(params.type_k), blck_size, model->hparams.n_embd_head_k(il));
                return nullptr;
            }
        }
    }

    if (params.flash_attn_type != LLAMA_FLASH_ATTN_TYPE_DISABLED && ggml_is_quantized(params.type_v)) {
        const uint32_t blck_size = ggml_blck_size(params.type_v);
        for (uint32_t il = 0; il < model->hparams.n_layer(); ++il) {
            if (model->hparams.n_embd_head_v(il) % blck_size != 0) {
                LLAMA_LOG_ERROR("%s: V cache type %s with block size %u does not divide n_embd_head_v=%u\n",
                    __func__, ggml_type_name(params.type_v), blck_size, model->hparams.n_embd_head_v(il));
                return nullptr;
            }
        }
    }

    if (params.pooling_type != LLAMA_POOLING_TYPE_UNSPECIFIED &&
        params.pooling_type != model->hparams.pooling_type) {
        //user-specified pooling-type is different from the model default
        LLAMA_LOG_WARN("%s: model default pooling_type is [%d], but [%d] was specified\n", __func__,
                       model->hparams.pooling_type, params.pooling_type);
    }

    // router_layer >= 0 means n_layer_nextn is repurposed for a router layer, not real MTP
    if (params.ctx_type == LLAMA_CONTEXT_TYPE_MTP &&
        (model->hparams.n_layer_nextn == 0 || model->hparams.router_layer >= 0)) {
        LLAMA_LOG_WARN("%s: context type MTP requested but model doesn't contain MTP layers\n", __func__);
        return nullptr;
    }

    try {
        auto * ctx = new llama_context(*model, params);
        const auto & cparams = ctx->get_cparams();

        if (cparams.rope_scaling_type == LLAMA_ROPE_SCALING_TYPE_YARN && cparams.rope_freq_scale != model->hparams.rope_freq_scale_train) {
            LLAMA_LOG_INFO("%s: custom YaRN scaling detected, re-adjusting n_ctx_train(%u)...\n", __func__, model->hparams.n_ctx_train);
            model->hparams.n_ctx_train = cparams.n_ctx_orig_yarn / cparams.rope_freq_scale;
            LLAMA_LOG_INFO("%s: n_ctx_train adjusted to %u\n", __func__, model->hparams.n_ctx_train);
        }

        return ctx;
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: failed to initialize the context: %s\n", __func__, err.what());
    }

    return nullptr;
}

// deprecated
llama_context * llama_new_context_with_model(
                 llama_model * model,
        llama_context_params   params) {
    return llama_init_from_model(model, params);
}

void llama_free(llama_context * ctx) {
    delete ctx;
}

uint32_t llama_n_ctx(const llama_context * ctx) {
    return ctx->n_ctx();
}

uint32_t llama_n_ctx_seq(const llama_context * ctx) {
    return ctx->n_ctx_seq();
}

uint32_t llama_n_batch(const llama_context * ctx) {
    return ctx->n_batch();
}

uint32_t llama_n_ubatch(const llama_context * ctx) {
    return ctx->n_ubatch();
}

uint32_t llama_n_seq_max(const llama_context * ctx) {
    return ctx->n_seq_max();
}

uint32_t llama_n_rs_seq(const llama_context * ctx) {
    return ctx->get_cparams().n_rs_seq;
}

const llama_model * llama_get_model(const llama_context * ctx) {
    return &ctx->get_model();
}

enum llama_pooling_type llama_pooling_type(const llama_context * ctx) {
    return ctx->pooling_type();
}

void llama_attach_threadpool(
            llama_context * ctx,
        ggml_threadpool_t   threadpool,
        ggml_threadpool_t   threadpool_batch) {
    ctx->attach_threadpool(threadpool, threadpool_batch);
}

void llama_detach_threadpool(llama_context * ctx) {
    ctx->detach_threadpool();
}

void llama_set_n_threads(llama_context * ctx, int32_t n_threads, int32_t n_threads_batch) {
    ctx->set_n_threads(n_threads, n_threads_batch);
}

int32_t llama_n_threads(llama_context * ctx) {
    return ctx->n_threads();
}

int32_t llama_n_threads_batch(llama_context * ctx) {
    return ctx->n_threads_batch();
}

void llama_set_abort_callback(llama_context * ctx, bool (*abort_callback)(void * data), void * abort_callback_data) {
    ctx->set_abort_callback(abort_callback, abort_callback_data);
}

void llama_set_embeddings(llama_context * ctx, bool embeddings) {
    ctx->set_embeddings(embeddings);
}

void llama_set_causal_attn(llama_context * ctx, bool causal_attn) {
    ctx->set_causal_attn(causal_attn);
}

bool llama_get_causal_attn(const llama_context * ctx) {
    return ctx->get_causal_attn();
}

void llama_set_warmup(llama_context * ctx, bool warmup) {
    ctx->set_warmup(warmup);
}

void llama_synchronize(llama_context * ctx) {
    ctx->synchronize();
}

float * llama_get_logits(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_logits();
}

float * llama_get_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    float * res = nullptr;

    res = ctx->get_sampled_logits_ith(i);

    if (!res) {
        res = ctx->get_logits_ith(i);
    }

    return res;
}

float * llama_get_embeddings(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings();
}

float * llama_get_embeddings_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_ith(i);
}

float * llama_get_embeddings_seq(llama_context * ctx, llama_seq_id seq_id) {
    ctx->synchronize();

    return ctx->get_embeddings_seq(seq_id);
}

void llama_set_embeddings_nextn(llama_context * ctx, bool value, bool masked) {
    ctx->set_embeddings_nextn(value, masked);
}

void llama_set_embeddings_layer_inp_dev(llama_context * ctx, bool value) {
    ctx->set_embeddings_layer_inp_dev(value);
}

bool llama_supports_embd_row(const llama_context * ctx) {
    return ctx->supports_embd_row();
}

void llama_set_embeddings_layer_inp(llama_context * ctx, uint32_t lid, bool value) {
    ctx->set_embeddings_layer_inp(lid, value);
}

void llama_set_nextn_layer_offset(llama_context * ctx, int32_t offset) {
    ctx->set_nextn_layer_offset(offset);
}

llama_memory_t llama_get_memory(const struct llama_context * ctx) {
    if (!ctx) {
        return nullptr;
    }

    return ctx->get_memory();
}

float * llama_get_embeddings_nextn(llama_context * ctx) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn();
}

float * llama_get_embeddings_nextn_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_embeddings_nextn_ith(i);
}

float * llama_get_embeddings_layer_inp(llama_context * ctx, uint32_t lid) {
    ctx->synchronize();

    return ctx->get_embeddings_layer_inp(lid);
}

bool llama_set_sampler(llama_context * ctx, llama_seq_id seq_id, llama_sampler * smpl) {
    return ctx->set_sampler(seq_id, smpl);
}

llama_token llama_get_sampled_token_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_token_ith(i);
}

float * llama_get_sampled_probs_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_probs_ith(i);
}

float * llama_get_sampled_logits_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return ctx->get_sampled_logits_ith(i);
}

llama_token * llama_get_sampled_candidates_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return const_cast<llama_token *>(ctx->get_sampled_candidates_ith(i));
}

uint32_t llama_get_sampled_candidates_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_candidates_count(i));
}

uint32_t llama_get_sampled_logits_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_logits_count(i));
}

uint32_t llama_get_sampled_probs_count_ith(llama_context * ctx, int32_t i) {
    ctx->synchronize();

    return static_cast<uint32_t>(ctx->get_sampled_probs_count(i));
}

struct ggml_cgraph * llama_graph_reserve(
        struct llama_context * ctx,
        uint32_t n_tokens,
        uint32_t n_seqs,
        uint32_t n_outputs) {
    auto memory = ctx->get_memory();
    llama_memory_context_ptr mctx;
    if (memory) {
        mctx = memory->init_full();
    }
    return ctx->graph_reserve(n_tokens, n_seqs, n_outputs, mctx.get());
}

// llama adapter API

int32_t llama_set_adapters_lora(
            llama_context * ctx,
            llama_adapter_lora ** adapters,
            size_t n_adapters,
            float * scales) {
    if (adapters == nullptr || scales == nullptr) {
        GGML_ASSERT(n_adapters == 0 && "invalid llama_set_adapters_lora call");
    }

    ctx->set_adapters_lora(adapters, n_adapters, scales);

    return 0;
}

int32_t llama_set_adapter_cvec(
        llama_context * ctx,
          const float * data,
               size_t   len,
              int32_t   n_embd,
              int32_t   il_start,
              int32_t   il_end) {
    bool res = ctx->set_adapter_cvec(data, len, n_embd, il_start, il_end);

    return res ? 0 : -1;
}

//
// memory
//

void llama_memory_clear(llama_memory_t mem, bool data) {
    if (!mem) {
        return;
    }

    mem->clear(data);
}

bool llama_memory_seq_rm(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return true;
    }

    return mem->seq_rm(seq_id, p0, p1);
}

void llama_memory_seq_cp(
        llama_memory_t mem,
          llama_seq_id seq_id_src,
          llama_seq_id seq_id_dst,
             llama_pos p0,
             llama_pos p1) {
    if (!mem) {
        return;
    }

    mem->seq_cp(seq_id_src, seq_id_dst, p0, p1);
}

void llama_memory_seq_keep(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return;
    }

    mem->seq_keep(seq_id);
}

void llama_memory_seq_add(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
             llama_pos delta) {
    if (!mem) {
        return;
    }

    mem->seq_add(seq_id, p0, p1, delta);
}

void llama_memory_seq_div(
        llama_memory_t mem,
          llama_seq_id seq_id,
             llama_pos p0,
             llama_pos p1,
                   int d) {
    if (!mem) {
        return;
    }

    mem->seq_div(seq_id, p0, p1, d);
}

llama_pos llama_memory_seq_pos_min(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_min(seq_id);
}

llama_pos llama_memory_seq_pos_max(
        llama_memory_t mem,
          llama_seq_id seq_id) {
    if (!mem) {
        return -1;
    }

    return mem->seq_pos_max(seq_id);
}

bool llama_memory_can_shift(llama_memory_t mem) {
    if (!mem) {
        return false;
    }

    return mem->get_can_shift();
}

bool llama_memory_reserve(llama_context * ctx, uint32_t n_tokens) {
    return ctx ? ctx->zones_reserve(n_tokens) : false;
}

bool llama_park(llama_context * ctx, bool park) {
    if (!ctx) {
        return false;
    }
    const bool ok = ctx->park(park);
    ctx->moe_trace_placement(park ? "park" : "unpark"); // written if it changed (docs/DECISIONS.md 70)
    return ok;
}

bool llama_move_device(llama_context * ctx, const char * device) {
    if (!ctx || !device) {
        return false;
    }
    // a device name (e.g. "Vulkan1") or a PCI bus id ("0000:03:00.0", ggml_backend_dev_props.device_id)
    ggml_backend_dev_t dev = ggml_backend_dev_by_name(device);
    for (size_t i = 0; !dev && i < ggml_backend_dev_count(); ++i) {
        ggml_backend_dev_t d = ggml_backend_dev_get(i);
        if (ggml_backend_dev_type(d) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        ggml_backend_dev_props props;
        ggml_backend_dev_get_props(d, &props);
        if (props.device_id && strcasecmp_ascii(props.device_id, device)) {
            dev = d;
        }
    }
    if (!dev) {
        LLAMA_LOG_ERROR("%s: no device %s\n", __func__, device);
        ctx->move_refused(std::string("no device ") + device);
        return false;
    }
    const bool ok = ctx->move_device(dev);
    ctx->moe_trace_placement("move"); // written if it changed (docs/DECISIONS.md 70)
    return ok;
}

const char * llama_move_device_error(const llama_context * ctx) {
    return ctx ? ctx->last_move_error().c_str() : "";
}

const char * llama_active_device(const llama_context * ctx) {
    ggml_backend_dev_t dev = ctx ? ctx->active_device() : nullptr;
    return dev ? ggml_backend_dev_name(dev) : nullptr;
}

bool llama_is_parked(const llama_context * ctx) {
    return ctx ? ctx->is_parked() : false;
}

// the MoE expert usage counters (docs/DECISIONS.md 68)
bool llama_context::moe_stats_cb(struct ggml_tensor * t, bool ask, void * user_data) {
    auto * ctx = (llama_context *) user_data;
    static const char   pfx[] = "ffn_moe_topk-";
    static const size_t npfx  = sizeof(pfx) - 1;
    if (t->type == GGML_TYPE_I32 && strncmp(t->name, pfx, npfx) == 0) {
        if (ask) {
            return true;
        }
        const int     p  = ctx->moe_stats_gen ? 1 : 0;
        const int     il = atoi(t->name + npfx);
        const int64_t k  = t->ne[0];
        const int64_t n  = t->ne[1];
        if (il >= 0 && il < (int) ctx->model.hparams.n_layer() && t->nb[0] == sizeof(int32_t) && t->ne[2] == 1 &&
                t->ne[3] == 1 && n > 0) {
            // the top-k view of the argsort: k ids per token, the rows nb[1] apart; one read of the whole span
            const size_t row = t->nb[1] / sizeof(int32_t);
            ctx->moe_stats_buf.resize((size_t) (n - 1) * row + (size_t) k);
            ggml_backend_tensor_get(t, ctx->moe_stats_buf.data(), 0, ctx->moe_stats_buf.size() * sizeof(int32_t));
            // the LLAMA_MOE_STATS counters and the trace's own (docs/DECISIONS.md 68, 70)
            // and the open generation window of the trace (the same ids, no read more)
            llama_moe_counts * cs[3] = { ctx->moe_stats_on ? &ctx->moe_stats_cur[p] : nullptr,
                                         ctx->moe_trace_fd >= 0 ? &ctx->moe_trace_cur[p] : nullptr,
                                         ctx->moe_trace_fd >= 0 && p == 1 && ctx->moe_trace_win_size > 0 ? &ctx->moe_trace_win : nullptr };
            for (auto * c : cs) {
                if (!c || il >= (int) c->sel.size()) {
                    continue;
                }
                auto & sel = c->sel[il];
                for (int64_t j = 0; j < n; j++) {
                    const int32_t * ids = ctx->moe_stats_buf.data() + (size_t) j * row;
                    for (int64_t e = 0; e < k; e++) {
                        if (ids[e] >= 0 && (size_t) ids[e] < sel.size()) {
                            sel[ids[e]]++;
                        }
                    }
                }
                c->tokens[il] += (uint64_t) n;
                if (c == cs[1] && (size_t) il < ctx->moe_trace_k.size()) {
                    ctx->moe_trace_k[il] = (uint32_t) k;
                }
            }
        }
        return true;
    }
    if (ctx->moe_stats_user_cb) {
        return ctx->moe_stats_user_cb(t, ask, ctx->moe_stats_user_ud);
    }
    return !ask; // not asked for; a computed tensor goes on
}

void llama_context::moe_stats_report(const char * label) {
    if (!moe_stats_on) {
        return;
    }
    static const char * phase[2] = { "prompt processing", "generation" };
    for (int p = 0; p < 2; p++) {
        auto & c   = moe_stats_cur[p];
        auto & run = moe_stats_run[p];
        if (c.max_tokens() == 0) {
            continue;
        }
        for (size_t il = 0; il < c.sel.size(); il++) {
            if (c.tokens[il] > 0) {
                LLAMA_LOG_INFO("moe_stats: %s: %s: %s\n", label, phase[p], llama_moe_layer_line((int) il, c).c_str());
            }
        }
        LLAMA_LOG_INFO("moe_stats: %s: %s, summary: %s\n", label, phase[p],
            llama_moe_summary_line(c, run.max_tokens() > 0 ? &run : nullptr).c_str());
        run.add(c);
        c.clear();
    }
}

void llama_moe_stats_report(llama_context * ctx, const char * label) {
    if (ctx) {
        ctx->moe_stats_report(label ? label : "");
    }
}

// the MoE expert trace (docs/DECISIONS.md 70)
static int moe_trace_ctx_n = 0; // the contexts of the process with a trace, the "ctx" of the lines

void llama_context::moe_trace_open(const char * path) {
#ifdef _WIN32
    moe_trace_fd = _open(path, _O_WRONLY | _O_APPEND | _O_CREAT | _O_BINARY, _S_IREAD | _S_IWRITE);
#else
    moe_trace_fd = open(path, O_WRONLY | O_APPEND | O_CREAT | O_CLOEXEC, 0644);
#endif
    if (moe_trace_fd < 0) {
        LLAMA_LOG_WARN("%s: moe_trace: the trace file cannot be opened (%s), no trace\n", __func__, strerror(errno));
        return;
    }
    const auto & hparams = model.hparams;
    for (auto & c : moe_trace_cur) {
        c.resize((int) hparams.n_layer(), (int) hparams.n_expert);
    }
    moe_trace_k.assign(hparams.n_layer(), 0);
    // the generation windows (LLAMA_MOE_TRACE_WINDOW tokens, default 32; 0: no window lines)
    if (const char * w = getenv("LLAMA_MOE_TRACE_WINDOW")) {
        moe_trace_win_size = std::max(0, atoi(w));
    }
    moe_trace_win.resize((int) hparams.n_layer(), (int) hparams.n_expert);
    moe_trace_ids.ctx = ++moe_trace_ctx_n;
#ifdef _WIN32
    moe_trace_ids.pid = (int64_t) _getpid();
#else
    moe_trace_ids.pid = (int64_t) getpid();
#endif
    moe_trace_model = llama_moe_model_ident(model);
    // the MoE layers: the ones with expert tensors
    for (uint32_t il = 0; il < hparams.n_layer(); il++) {
        const std::string pfx = "blk." + std::to_string(il) + ".";
        for (const auto & [name, t] : model.tensors_by_name) {
            if (name.compare(0, pfx.size(), pfx) == 0 && name.find("_exps", pfx.size()) != std::string::npos) {
                moe_trace_layers.push_back((int) il);
                break;
            }
        }
    }
    LLAMA_LOG_INFO("%s: moe_trace: the router's expert choices of every request and phase and the expert placement go to the "
        "trace file as JSON lines (model %s, %zu MoE layers, %u experts, generation windows of %d tokens); the eval callback syncs after every MoE layer, the "
        "speed is not the usual one\n", __func__, moe_trace_model.id.c_str(), moe_trace_layers.size(), hparams.n_expert, moe_trace_win_size);
}

void llama_context::moe_trace_close() {
    if (moe_trace_fd >= 0) {
#ifdef _WIN32
        _close(moe_trace_fd);
#else
        close(moe_trace_fd);
#endif
        moe_trace_fd = -1;
    }
}

void llama_context::moe_trace_write(const std::string & line) {
    // one write per line (O_APPEND): the lines of several processes on one file do not mix
    const char * p = line.data();
    size_t left = line.size();
    while (left > 0 && moe_trace_fd >= 0) {
#ifdef _WIN32
        const int n = _write(moe_trace_fd, p, (unsigned) std::min<size_t>(left, 1u << 30));
#else
        const ssize_t n = write(moe_trace_fd, p, left);
#endif
        if (n <= 0) {
            if (n < 0 && errno == EINTR) {
                continue;
            }
            LLAMA_LOG_WARN("%s: moe_trace: write failed (%s), the trace stops\n", __func__, strerror(errno));
            moe_trace_close();
            return;
        }
        p += n;
        left -= (size_t) n;
    }
}

void llama_context::moe_trace_placement(const char * reason) {
    if (moe_trace_fd < 0) {
        return;
    }
    moe_trace_epoch = model.placement_epoch();
    const auto & hparams = model.hparams;

    // where a weight is: its buffer's type; "gpu" for a device buffer, "cpu" for any host-side one (plain, pinned, repacked)
    auto add = [](llama_moe_trace_where & w, const ggml_tensor * t) {
        const size_t nbytes = ggml_nbytes(t);
        if (!t->buffer) {
            w.add("none", false, nbytes);
            return;
        }
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(t->buffer);
        ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
        const bool gpu = !ggml_backend_buffer_is_host(t->buffer) && dev &&
            ggml_backend_dev_type(dev) != GGML_BACKEND_DEVICE_TYPE_CPU;
        w.add(ggml_backend_buft_name(buft), gpu, nbytes);
    };
    // the original-format host copies (op offload): the dual-buffer copies, and the ones of the flex layers that are off
    std::map<const ggml_tensor *, const ggml_tensor *> host;
    for (const auto & [w, h] : model.dual_weights) {
        host[w] = h;
    }
    std::set<int> flex;
    for (int il : model.flex_layers()) {
        flex.insert(il);
        for (const auto & [w, h] : model.flex_host_alts(il)) {
            if (h) {
                host[w] = h;
            }
        }
    }

    llama_moe_trace_placement pl;
    pl.model         = moe_trace_model;
    pl.parked        = parked;
    pl.cache_on      = ecache != nullptr;
    pl.cache_bytes   = ecache ? ecache->bytes() : 0;
    pl.n_layer       = hparams.n_layer();
    pl.n_expert      = hparams.n_expert;
    pl.n_expert_used = hparams.n_expert_used_max();
    pl.layers.resize(hparams.n_layer());
    for (uint32_t il = 0; il < hparams.n_layer(); il++) {
        auto & l = pl.layers[il];
        l.il       = (int) il;
        l.n_expert = hparams.n_expert;
        l.n_used   = hparams.n_expert_used(il);
        l.flex     = flex.count((int) il) ? (model.flex_whole((int) il) ? "layer" : "exps") : "none";
        if (ecache) {
            l.cache = ecache->cached((int) il);
        }
    }
    for (const auto & [name, t] : model.tensors_by_name) {
        int il = -1;
        if (sscanf(name.c_str(), "blk.%d.", &il) != 1 || il < 0 || il >= (int) hparams.n_layer()) {
            add(pl.other, t);
            continue;
        }
        auto & l = pl.layers[il];
        if (name.find("_exps") != std::string::npos) {
            l.moe = true;
            add(l.exps, t);
            auto it = host.find(t);
            if (it != host.end() && it->second->buffer) {
                l.host_copy.insert(ggml_backend_buft_name(ggml_backend_buffer_get_type(it->second->buffer)));
            }
        } else {
            add(l.rest, t);
        }
    }

    std::string body = pl.body();
    if (body == moe_trace_last) {
        return;
    }
    moe_trace_last = std::move(body);
    moe_trace_seq++;
    moe_trace_ids.t_ms = moe_trace_now_ms();
    moe_trace_write(llama_moe_trace_placement_line(moe_trace_ids, moe_trace_seq, reason, moe_trace_last));
}

void llama_context::moe_trace_report(int slot, int task) {
    if (moe_trace_fd < 0) {
        return;
    }
    // the generation windows first (the last one cut short), then the phase lines
    if (moe_trace_win.max_tokens() > 0) {
        moe_trace_window_close();
    }
    for (size_t w = 0; w < moe_trace_wins.size(); w++) {
        const auto & win = moe_trace_wins[w];
        std::vector<uint32_t> k;
        for (int l : moe_trace_layers) {
            k.push_back(moe_trace_k[l] ? moe_trace_k[l] : model.hparams.n_expert_used(l));
        }
        moe_trace_write(llama_moe_trace_window_line(moe_trace_ids, moe_trace_model.id, slot, task, (int) w, moe_trace_win_size,
            win.t0_ms, win.t1_ms, win.pl, moe_trace_layers, win.tok, k, win.sel));
    }
    moe_trace_wins.clear();
    static const char * phase[2] = { "prompt", "generation" };
    for (int p = 0; p < 2; p++) {
        auto & c = moe_trace_cur[p];
        if (c.max_tokens() > 0) {
            std::vector<int>                   il;
            std::vector<uint64_t>              tok;
            std::vector<uint32_t>              k;
            std::vector<std::vector<uint64_t>> sel;
            for (int l : moe_trace_layers) {
                il.push_back(l);
                tok.push_back(c.tokens[l]);
                k.push_back(moe_trace_k[l] ? moe_trace_k[l] : model.hparams.n_expert_used(l));
                sel.push_back(c.sel[l]);
            }
            moe_trace_ids.t_ms = moe_trace_now_ms();
            moe_trace_write(llama_moe_trace_phase_line(moe_trace_ids, moe_trace_model.id, slot, task, phase[p],
                moe_trace_pl[p], il, tok, k, sel));
        }
        c.clear();
        moe_trace_pl[p].clear();
    }
}

void llama_context::moe_trace_window_close() {
    // the MoE layers only, as the phase lines
    auto & win = moe_trace_win_cur;
    for (int l : moe_trace_layers) {
        win.tok.push_back(moe_trace_win.tokens[l]);
        win.sel.push_back(moe_trace_win.sel[l]);
    }
    moe_trace_wins.push_back(std::move(win));
    moe_trace_win_cur = moe_trace_window();
    moe_trace_win.clear();
}

void llama_expert_cache_report(llama_context * ctx, int32_t slot, int32_t task) {
    ctx->ecache_report(slot, task);
}

bool llama_context::ecache_active() const {
    return ecache != nullptr && ecache->usable();
}

bool llama_expert_cache_active(const llama_context * ctx) {
    return ctx != nullptr && ctx->ecache_active();
}

size_t llama_expert_cache_resize(llama_context * ctx, size_t bytes) {
    return ctx->ecache_resize(bytes);
}

void llama_moe_trace_report(llama_context * ctx, int32_t slot, int32_t task) {
    if (ctx) {
        ctx->moe_trace_report(slot, task);
    }
}

bool llama_park_available(const llama_context * ctx) {
    return ctx ? ctx->get_model().park_available() : false;
}

size_t llama_park_drop_demoted(llama_context * ctx) {
    return ctx ? ctx->park_drop_demoted() : 0;
}

size_t llama_park_demoted_bytes(const llama_context * ctx) {
    return ctx ? ctx->get_model().park_demoted_bytes() : 0;
}

size_t llama_context::park_drop_demoted() {
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    const size_t freed = model.park_drop_demoted();
    if (freed > 0) {
        sched_need_reserve = true;
        gf_res_prev_active = nullptr;
        placement_gen++;
    }
    return freed;
}

// the hold figures of a backend by key (below)
static std::map<std::string, std::string> llama_hold_query(ggml_backend_t b);

// the leaves of a memory (docs/DECISIONS.md 64): every K/V cache and recurrent state in it, whatever composite holds them. A memory
// type without a park path that has device bytes goes to `unknown`: the park then fails instead of leaving it on the device
static void llama_park_leaves(llama_memory_i * m, std::vector<llama_kv_cache *> & kvs, std::vector<llama_memory_recurrent *> & rss,
        std::vector<std::string> & unknown) {
    if (!m) {
        return;
    }
    if (auto * kv = dynamic_cast<llama_kv_cache *>(m)) {
        kvs.push_back(kv);
    } else if (auto * rs = dynamic_cast<llama_memory_recurrent *>(m)) {
        rss.push_back(rs);
    } else if (auto * x = dynamic_cast<llama_kv_cache_iswa *>(m)) {
        llama_park_leaves(x->get_base(), kvs, rss, unknown);
        llama_park_leaves(x->get_swa(), kvs, rss, unknown);
    } else if (auto * x = dynamic_cast<llama_memory_hybrid_iswa *>(m)) {
        llama_park_leaves(x->get_mem_attn(), kvs, rss, unknown);
        llama_park_leaves(x->get_mem_recr(), kvs, rss, unknown);
    } else if (auto * x = dynamic_cast<llama_memory_hybrid_idx *>(m)) {
        llama_park_leaves(x->get_mem_attn(), kvs, rss, unknown);
        llama_park_leaves(x->get_mem_recr(), kvs, rss, unknown);
        llama_park_leaves(x->get_mem_idx(), kvs, rss, unknown);
    } else if (auto * x = dynamic_cast<llama_memory_hybrid *>(m)) {
        llama_park_leaves(x->get_mem_attn(), kvs, rss, unknown);
        llama_park_leaves(x->get_mem_recr(), kvs, rss, unknown);
    } else if (auto * x = dynamic_cast<llama_kv_cache_dsa_iswa *>(m)) {
        llama_park_leaves(x->get_dsa(), kvs, rss, unknown);
        llama_park_leaves(x->get_swa(), kvs, rss, unknown);
    } else if (auto * x = dynamic_cast<llama_kv_cache_dsa *>(m)) {
        llama_park_leaves(x->get_mla(), kvs, rss, unknown);
        llama_park_leaves(x->get_lid(), kvs, rss, unknown);
    } else if (zones_dev_bytes(m) > 0) {
        unknown.push_back(typeid(*m).name());
    }
}

bool llama_context::park_memory(bool to_park, const std::function<bool(uint32_t il)> & stay_host, park_mem_stats & st,
        std::string & err) {
    st = park_mem_stats();
    std::vector<llama_kv_cache *> kvs;
    std::vector<llama_memory_recurrent *> rss;
    std::vector<std::string> unknown;
    llama_park_leaves(memory.get(), kvs, rss, unknown);
    st.has_rs = !rss.empty();
    if (!unknown.empty()) {
        err = "a memory part without a park path is on the device:";
        for (const auto & u : unknown) {
            err += " " + u;
        }
        return false;
    }
    // the K/V's size before the park (the park keeps only its used cells), after the unpark
    auto kv_size = [&]() {
        size_t res = 0;
        for (auto * kv : kvs) {
            res += (size_t) kv->get_size() * kv->cell_bytes(true);
        }
        return res;
    };
    if (to_park) {
        st.kv_bytes = kv_size();
    }
    llama_vmstat ks0;
    if (to_park) {
        ks0.read();
    }
    const int64_t t0 = ggml_time_us();
    std::vector<llama_kv_cache *> kvs_done;
    std::vector<llama_memory_recurrent *> rss_done;
    bool ok = true;
    for (auto * kv : kvs) {
        ok = kv->park_kv(to_park, to_park ? nullptr : stay_host);
        if (!ok) {
            err = format("the K/V did not fit %s", to_park ? "host memory" : "the device");
            break;
        }
        kvs_done.push_back(kv);
    }
    const int64_t t1 = ggml_time_us();
    for (auto * rs : rss) {
        if (!ok) {
            break;
        }
        size_t b = 0;
        llama_memory_bufs::park_stats ps;
        ok = rs->park_rs(to_park, &b, &ps);
        if (!ok) {
            err = format("the recurrent state did not fit %s", to_park ? "host memory" : "the device");
            break;
        }
        rss_done.push_back(rs);
        st.rs_bytes   += b;
        st.rs_host_ms += ps.host_ms;
        st.rs_copy_ms += ps.copy_ms;
    }
    const int64_t t2 = ggml_time_us();
    if (!ok) {
        // all or nothing: what moved goes back
        for (auto * rs : rss_done) {
            rs->park_rs(!to_park);
        }
        for (auto * kv : kvs_done) {
            kv->park_kv(!to_park);
        }
        return false;
    }
    if (!to_park) {
        st.kv_bytes = kv_size();
    }
    st.kv_ms = (t1 - t0) / 1000.0;
    st.rs_ms = (t2 - t1) / 1000.0;
    if (to_park) {
        llama_vmstat ks1;
        ks1.read();
        st.kernel = ks1.since(ks0);
    }
    return true;
}

const char * llama_context::owner_name() const {
    return llama_ctx_owner(cparams.ctx_type);
}

bool llama_context::park_own(bool to_park, std::string & err) {
    if (to_park == parked) {
        return true;
    }
    llama_owner_scope owner_scope(owner_name());
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    const int64_t t0 = ggml_time_us();
    park_mem_stats mst;
    if (!park_memory(to_park, nullptr, mst, err)) {
        return false;
    }
    const int64_t t1 = ggml_time_us();
    auto set_parked = [&](bool p) {
        if (p) {
            park_op_offload    = cparams.op_offload;
            cparams.op_offload = false;
        } else {
            cparams.op_offload = park_op_offload;
        }
        parked = p;
    };
    set_parked(to_park);
    sched_need_reserve = true;
    try {
        sched_reserve();
    } catch (const std::exception & e) {
        err = format("the compute buffers did not fit (%s)", e.what());
        park_mem_stats back;
        std::string err_back;
        park_memory(!to_park, nullptr, back, err_back);
        set_parked(!to_park);
        sched_need_reserve = true;
        try {
            sched_reserve();
        } catch (const std::exception &) {
        }
        return false;
    }
    gf_res_prev_active = nullptr;
    placement_gen++;
    if (to_park) {
        park_release_runtime();
    }
    LLAMA_LOG_INFO("%s: %s: %s: K/V %.2f MiB%s in %.1f ms, scheduler %.1f ms\n", __func__, owner_name(), to_park ? "parked" : "unparked",
        mst.kv_bytes / 1048576.0, mst.has_rs ? format(" and recurrent state %.2f MiB", mst.rs_bytes / 1048576.0).c_str() : "",
        (t1 - t0) / 1000.0, (ggml_time_us() - t1) / 1000.0);
    return true;
}

bool llama_context::park(bool to_park) {
    if (to_park == parked) {
        return true;
    }
    if (!model.park_available()) {
        LLAMA_LOG_WARN("%s: the model has no park copies (load it with --park / llama_model_params.park), not %s\n", __func__, to_park ? "parked" : "unparked");
        return false;
    }
    llama_owner_scope owner_scope(owner_name());
    // the device: the measured free memory before and after (driver, and the kernel's sysfs figure where there is one)
    ggml_backend_dev_t dev = zones_dev();
    auto measure = [&](size_t & drv, size_t & sys) {
        drv = 0;
        sys = 0;
        if (dev) {
            size_t total = 0;
            ggml_backend_dev_memory(dev, &drv, &total);
            if (!zones_sysfs_free(total, sys)) {
                sys = 0;
            }
        }
    };
    if (sched) {
        ggml_backend_sched_synchronize(sched.get());
    }
    // the other contexts made on the model (an MTP draft context, ...): their own device parts go with this park and come back
    // with this unpark, all or nothing (docs/DECISIONS.md 64)
    std::vector<llama_context *> others;
    for (llama_context * c : model.ctx_list()) {
        if (c != this && c->is_parked() != to_park) {
            others.push_back(c);
        }
    }
    std::vector<llama_context *> others_done;
    auto others_back = [&]() {
        for (llama_context * c : others_done) {
            std::string e;
            if (!c->park_own(!to_park, e)) {
                LLAMA_LOG_WARN("%s: rollback: the %s did not go back (%s)\n", __func__, c->owner_name(), e.c_str());
            }
        }
        others_done.clear();
    };
    auto others_move = [&](std::string & err) {
        for (llama_context * c : others) {
            std::string e;
            if (!c->park_own(to_park, e)) {
                err = format("the %s: %s", c->owner_name(), e.c_str());
                return false;
            }
            others_done.push_back(c);
        }
        return true;
    };

    size_t drv0 = 0, sys0 = 0;
    measure(drv0, sys0);
    const int64_t t0 = ggml_time_us();
    size_t w_bytes = 0;
    double w_ms = 0.0; // the weights' moves
    bool ok = true;
    park_error.clear();
    park_mem_stats mst;
    bool mem_moved = false; // unpark: this context's memory is on the device (a rollback takes it back)
    bool by_budget = false; // unpark: the flex layers come back with the zone rule
    int64_t t_others = 0;
    if (to_park) {
        // the compute buffers on the device now: what a move or an unpark needs there again (move_need)
        park_compute = 0;
        for (size_t i = 0; i < backend_ptrs.size() && dev; ++i) {
            if (ggml_backend_buft_get_device(backend_buft[i]) == dev && !ggml_backend_buft_is_host(backend_buft[i])) {
                park_compute += backend_buf_exp_size[i];
            }
        }
        // the expert cache goes first: its statistics are saved, its device memory freed (docs/DECISIONS.md 72)
        if (ecache && !ecache->released()) {
            ggml_backend_sched_synchronize(sched.get());
            ecache->save("park");
            const size_t freed = ecache->bytes() + ecache->table_bytes();
            ecache->release();
            zones_headroom += (int64_t) freed; // booked back (the unpark measures again where it can)
        }
        // all or nothing (docs/DECISIONS.md 64): each failure puts back what moved: this context's memory (K/V, recurrent state,
        // any other memory buffer), the weights, then the other contexts' parts (their schedulers plan on the host, so the
        // weights are there before)
        std::string err;
        ok = park_memory(true, nullptr, mst, err);
        mem_moved = ok;
        bool w_moved = false;
        const int64_t tw = ggml_time_us();
        if (ok) {
            // weights: every group switches to its host storage (park copy, or the CPU twin of a flex layer) and its device
            // buffer is freed
            ok = model.park_move(false, &w_bytes);
            w_moved = true;
            if (!ok) {
                err = "the weights did not go to their host copies";
            }
        }
        w_ms = (ggml_time_us() - tw) / 1000.0;
        if (ok) {
            const int64_t to0 = ggml_time_us();
            ok = others_move(err);
            t_others = ggml_time_us() - to0;
        }
        if (!ok) {
            // the weights first: the other contexts' schedulers plan with them where they are
            if (w_moved) {
                model.park_move(true, nullptr, false, true);
            }
            if (mem_moved) {
                park_mem_stats back;
                std::string e;
                park_memory(false, nullptr, back, e);
            }
            others_back();
            park_error = err;
            ecache_restore(); // empty: the zone rule fills it again
            sched_need_reserve = true;
            sched_reserve();
            gf_res_prev_active = nullptr;
            placement_gen++;
            LLAMA_LOG_WARN("%s: the park failed: %s; rolled back: the model stays on the device as it was\n", __func__, err.c_str());
            return false;
        }
        // no op offload while parked: the device is not used at all
        park_op_offload    = cparams.op_offload;
        cparams.op_offload = false;
        parked = true;
        park_demote_tried = false;
    } else {
        // weights back from the pinned copies (DMA; after a move to another device: from the model file). With the zones only
        // the park groups (zone 1, the output) and the K/V of the layers on the device come back here; the flex layers stay off
        // and the zone rule brings them back below, as far as the measured free memory minus the margin allows (as at the load).
        // Without the zones the flex layers go back to their placement before the park.
        // all or nothing (docs/DECISIONS.md 57): the weights, the K/V and the compute buffers all go on the device, or the model
        // stays parked as it was (what came up goes back to the host); the K/V is never lost
        by_budget = zones_kv_init > 0 && !model.flex_order().empty();
        ok = model.park_move(true, &w_bytes, park_from_file, !by_budget) && !park_test_fail("weights");
        if (!ok) {
            park_error = format("the weights (%.0f MiB at once) did not fit %s", model.park_need(!by_budget, true) / 1048576.0,
                dev ? ggml_backend_dev_name(dev) : "the device");
        }
        w_ms = (ggml_time_us() - t0) / 1000.0;
        auto stay_host = [&](uint32_t il) { return model.flex_whole((int) il) && !model.flex_on_gpu((int) il); };
        if (ok) {
            std::string err;
            ok = park_memory(false, by_budget ? std::function<bool(uint32_t)>(stay_host) : nullptr, mst, err);
            if (ok) {
                mem_moved = true;
            } else {
                park_error = err + format(" (%s)", dev ? ggml_backend_dev_name(dev) : "the device");
            }
        }
        if (ok && park_test_fail("kv")) {
            ok = false;
            park_error = "test: LLAMA_PARK_TEST_FAIL=kv";
        }
        const int64_t t2 = ggml_time_us();
        if (ok) {
            // the other contexts' parts (their memory and compute buffers) before this context's compute buffers and the flex
            // layers take the free memory
            std::string err;
            ok = others_move(err);
            if (!ok) {
                park_error = err;
            }
            t_others = ggml_time_us() - t2;
        }
        if (ok) {
            cparams.op_offload = park_op_offload;
            parked = false;
        }
    }
    // the scheduler is built again: the device compute buffer of the old one is freed; parked, the new one plans nothing on the device
    const int64_t t_sched0 = ggml_time_us();
    sched_need_reserve = true;
    if (!to_park && ok) {
        try {
            if (park_test_fail("reserve")) {
                throw std::runtime_error("test: LLAMA_PARK_TEST_FAIL=reserve");
            }
            sched_reserve();
        } catch (const std::exception & e) {
            ok = false;
            park_error = format("the compute buffers did not fit %s (%s)", dev ? ggml_backend_dev_name(dev) : "the device", e.what());
            cparams.op_offload = false;
            parked = true;
            sched_need_reserve = true;
        }
    }
    if (!to_park && !ok) {
        // the rollback: the other contexts and the memory that came up go back to the host, then every weight group (the
        // placement before the park stays recorded for the next unpark); the parked scheduler plans nothing on the device
        if (mem_moved) {
            park_mem_stats back;
            std::string e;
            if (!park_memory(true, nullptr, back, e)) {
                LLAMA_LOG_WARN("%s: rollback: the memory did not go back to the host (%s)\n", __func__, e.c_str());
            }
        }
        model.park_move(false, nullptr, false, true, true);
        others_back(); // after the weights: their parked schedulers plan on the host
        sched_need_reserve = true;
    }
    if (sched_need_reserve) {
        sched_reserve();
    }
    gf_res_prev_active = nullptr;
    placement_gen++;
    zones_kv_gen = 0;
    const int64_t t3 = ggml_time_us();
    std::string flex_back;
    if (!to_park && ok) {
        ecache_restore(); // tables and copy stream on the device of the model now, the banks fill with the budget below
    }
    if (!to_park && ok && zones_kv_init > 0) {
        // the zones are measured again: the budget follows the free device memory now (the compute buffer of the new
        // scheduler is in it); the flex steps come back while their cost fits the budget, the rest stays on the CPU
        zones_clamp(true, true);
        int n_off = 0;
        for (const auto & [il, exps] : model.flex_order()) {
            n_off += (exps ? model.flex_exps_off(il) : !model.flex_on_gpu(il)) ? 1 : 0;
        }
        const int64_t h0 = zones_headroom;
        const int n_back = zones_put_back();
        if (by_budget) {
            char buf[256];
            snprintf(buf, sizeof(buf), ", flex steps back %d of %d (%.0f MiB) in %.1f ms, budget %.0f MiB left", n_back, n_off,
                (h0 - zones_headroom) / 1048576.0, (ggml_time_us() - t3) / 1000.0, zones_headroom / 1048576.0);
            flex_back = buf;
        }
    }
    size_t drv1 = 0, sys1 = 0;
    measure(drv1, sys1);
    if (!to_park && !ok) {
        LLAMA_LOG_WARN("%s: the unpark failed: %s; rolled back: the model stays parked (its weights and K/V in host memory, it runs on the CPU); device free: driver %.0f -> %.0f MiB, sysfs %s -> %s MiB\n",
            __func__, park_error.c_str(), drv0 / 1048576.0, drv1 / 1048576.0,
            sys0 ? std::to_string(sys0 >> 20).c_str() : "-", sys1 ? std::to_string(sys1 >> 20).c_str() : "-");
        zones_log_state("unpark rolled back");
        return false;
    }
    // the memory apart (docs/DECISIONS.md 64): the K/V and the recurrent state with their own times (the recurrent state's fresh
    // host memory or new device buffers, and its copies), the other contexts, and for a park the kernel's memory counters
    std::string mem = format("K/V %.2f MiB in %.1f ms", mst.kv_bytes / 1048576.0, mst.kv_ms);
    if (mst.has_rs) {
        mem += format(", recurrent state %.2f MiB in %.1f ms (%s %.1f, copies %.1f)", mst.rs_bytes / 1048576.0, mst.rs_ms,
            to_park ? "host memory" : "device buffers", mst.rs_host_ms, mst.rs_copy_ms);
    }
    if (!others.empty()) {
        mem += format(", other contexts of the model: %zu in %.1f ms", others.size(), t_others / 1000.0);
    }
    LLAMA_LOG_INFO("%s: %s%s: weights %.2f MiB in %.1f ms (%.2f GB/s), %s, scheduler %.1f ms%s; device free: driver %.0f -> %.0f MiB, sysfs %s -> %s MiB%s%s\n",
        __func__, to_park ? "parked" : "unparked", ok ? "" : " (with errors)",
        w_bytes / 1048576.0, w_ms, w_ms > 0.0 ? w_bytes / 1e6 / w_ms : 0.0,
        mem.c_str(), (t3 - t_sched0) / 1000.0, flex_back.c_str(), drv0 / 1048576.0, drv1 / 1048576.0,
        sys0 ? std::to_string(sys0 >> 20).c_str() : "-", sys1 ? std::to_string(sys1 >> 20).c_str() : "-",
        to_park ? " | memory copies: " : "", to_park ? mst.kernel.c_str() : "");
    zones_log_state(to_park ? "parked" : "unparked");
    if (to_park) {
        park_release_runtime();
        park_rebuild_left = 0;
        park_gpu_check();
        park_leftover_check("after the park");
    }
    if (!to_park) {
        // the cost of the runtime state made again comes from the counters of the first graphs (park_rebuild_log)
        park_rebuild_ref.clear();
        for (const auto & b : backends) {
            for (const auto & [k, v] : llama_hold_query(b.get())) {
                if (k.rfind("rb_", 0) == 0) {
                    park_rebuild_ref[std::string(ggml_backend_name(b.get())) + "/" + k] = atof(v.c_str());
                }
            }
        }
        park_rebuild_left = park_rebuild_graphs;
        placement_check("after the unpark");
        state_check("after the unpark", false, false);
        gpu_hold_log("after the unpark");
        park_profile_left = park_profile_n;
        park_profile_tag  = "after the unpark: ";
        park_watch_phase  = park_watch_n > 0 ? 1 : 0;
        park_watch_ref    = false;
        park_watch_tag    = "after the unpark";
    }
    return ok;
}

int llama_context::park_leftover_check(const char * when) {
    // the GPU devices of the model
    std::vector<ggml_backend_dev_t> devs;
    for (const auto & d : model.devices) {
        if (d.dev && ggml_backend_dev_type(d.dev) != GGML_BACKEND_DEVICE_TYPE_CPU &&
                std::find(devs.begin(), devs.end(), d.dev) == devs.end()) {
            devs.push_back(d.dev);
        }
    }
    struct left_t {
        ggml_backend_dev_t dev;
        std::string owner, role;
        size_t size;
    };
    struct visit_t {
        const std::vector<ggml_backend_dev_t> * devs;
        std::vector<left_t> left;
    } v { &devs, {} };
    ggml_backend_buffer_visit_live([](ggml_backend_buffer_t b, void * user) {
        auto * vv = (visit_t *) user;
        const size_t size = ggml_backend_buffer_get_size(b);
        if (size == 0 || ggml_backend_buffer_is_host(b)) {
            return;
        }
        ggml_backend_dev_t d = ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b));
        if (!d || std::find(vv->devs->begin(), vv->devs->end(), d) == vv->devs->end()) {
            return;
        }
        const char * label = ggml_backend_buffer_get_label(b);
        const enum ggml_backend_buffer_usage u = ggml_backend_buffer_get_usage(b);
        std::string role = label[0] ? label : u == GGML_BACKEND_BUFFER_USAGE_WEIGHTS ? "weights"
                                            : u == GGML_BACKEND_BUFFER_USAGE_COMPUTE ? "compute buffer" : "buffer";
        const char * owner = ggml_backend_buffer_get_owner(b);
        vv->left.push_back({ d, owner[0] ? owner : "unknown owner", role, size });
    }, &v);
    // the pool and the BLAS workspaces of the GPU backends (CUDA/HIP): runtime memory of ours, not buffers
    for (const auto & b : backends) {
        const auto q = llama_hold_query(b.get());
        for (const char * k : { "pool_mib", "blas_ws_mib" }) {
            const auto it = q.find(k);
            const double mib = it != q.end() ? atof(it->second.c_str()) : 0.0;
            if (mib >= 0.5) {
                v.left.push_back({ ggml_backend_get_device(b.get()), owner_name(), strcmp(k, "pool_mib") == 0 ? "memory pool" : "BLAS workspace",
                    (size_t) (mib * 1048576.0) });
            }
        }
    }
    if (v.left.empty()) {
        for (ggml_backend_dev_t d : devs) {
            LLAMA_LOG_INFO("%s: %s: nothing of this process is left on %s (no buffer, pool or BLAS workspace; the runtime only: "
                "streams, kernel code, scratch)\n", __func__, when, ggml_backend_dev_name(d));
        }
        return 0;
    }
    size_t total = 0;
    for (const auto & l : v.left) {
        total += l.size;
        LLAMA_LOG_WARN("%s: %s: %s still holds a buffer of this process: %s, %s, %.2f MiB\n", __func__, when,
            ggml_backend_dev_name(l.dev), l.owner.c_str(), l.role.c_str(), l.size / 1048576.0);
    }
    LLAMA_LOG_WARN("%s: %s: %zu buffers, %.2f MiB left on the device besides the runtime\n", __func__, when, v.left.size(), total / 1048576.0);
    return (int) v.left.size();
}

void llama_context::placement_check(const char * when) {
    const int64_t t0 = ggml_time_us();
    typedef int (*ptr_on_device_t)(ggml_backend_dev_t, const void *);
    // the runtime's view of an address (CUDA/HIP): 1 device memory, 0 elsewhere, -1 unknown or no such query
    auto ptr_kind = [](ggml_backend_buffer_t buf, const void * ptr) {
        ggml_backend_dev_t dev = buf ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) : nullptr;
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        auto fn = reg ? (ptr_on_device_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_dev_ptr_on_device") : nullptr;
        return fn ? fn(dev, ptr) : -1;
    };
    // the data inside its buffer (a buffer without a base, e.g. a multi buffer, has no single range)
    auto in_buffer = [](const ggml_tensor * t) {
        const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(t->buffer);
        const uint8_t * d    = (const uint8_t *) t->data;
        return !base || (d >= base && d + ggml_nbytes(t) <= base + ggml_backend_buffer_get_size(t->buffer));
    };
    int n_dev = 0, n_off = 0, n_bad = 0, n_rt_dev = 0, n_rt_unknown = 0, n_kv = 0;
    size_t dev_bytes = 0;
    std::string first;
    auto bad = [&](const ggml_tensor * t, const std::string & why) {
        if (n_bad++ == 0) {
            first = std::string(t->name) + ": " + why;
        }
    };
    auto check_device = [&](const ggml_tensor * t) {
        if (!t->buffer || !t->data) {
            bad(t, "no storage");
            return false;
        }
        if (ggml_backend_buffer_is_host(t->buffer)) {
            bad(t, std::string("in the host buffer ") + ggml_backend_buffer_name(t->buffer));
            return false;
        }
        if (!in_buffer(t)) {
            bad(t, "the data outside its buffer");
            return false;
        }
        const int k = ptr_kind(t->buffer, t->data);
        if (k == 0) {
            bad(t, "the runtime places its data outside the device memory");
            return false;
        }
        (k > 0 ? n_rt_dev : n_rt_unknown)++;
        return true;
    };
    for (const auto & fw : model.flex_weights()) {
        const ggml_tensor * w = fw.w;
        if (!fw.on_gpu) {
            n_off++;
            // a problem only in a buffer of a GPU: a CPU buffer that is not host-addressable as is (CPU_REPACK, the
            // repacked copy the zones keep on purpose) is the CPU's
            ggml_backend_dev_t wdev = w->buffer ? ggml_backend_buft_get_device(ggml_backend_buffer_get_type(w->buffer)) : nullptr;
            if (w->buffer && !ggml_backend_buffer_is_host(w->buffer) && wdev && ggml_backend_dev_type(wdev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
                bad(w, std::string("off the device, but in the device buffer ") + ggml_backend_buffer_name(w->buffer));
            }
            continue;
        }
        n_dev++;
        dev_bytes += ggml_nbytes(w);
        if (!check_device(w)) {
            continue;
        }
        if (ggml_backend_buffer_get_type(w->buffer) != fw.buft) {
            bad(w, std::string("in the buffer type ") + ggml_backend_buft_name(ggml_backend_buffer_get_type(w->buffer)) + ", not " +
                ggml_backend_buft_name(fw.buft));
        } else if ((fw.twin && fw.twin->data == w->data) || (fw.host && fw.host->data == w->data)) {
            bad(w, "the data is its host copy");
        } else if (sched && ggml_backend_sched_get_weight_alt(sched.get(), w) != nullptr) {
            bad(w, "the scheduler still has its host copy as the offload source");
        }
    }
    const auto parts = zones_parts(memory.get());
    std::vector<llama_kv_cache *> kvs;
    if (parts.kv) {
        kvs.push_back(parts.kv);
    }
    for (const auto & [name, part] : parts.fixed) {
        if (auto * kv = dynamic_cast<llama_kv_cache *>(part)) {
            kvs.push_back(kv);
        }
    }
    for (auto * kv : kvs) {
        for (const auto & [il, t] : kv->layer_tensors()) {
            if (t->buffer && !ggml_backend_buffer_is_host(t->buffer)) {
                n_kv++;
                check_device(t);
            }
        }
    }
    const bool graph_old = gf_res_prev_active != nullptr && graph_placement_gen != placement_gen;
    // the device round trip: a 4-byte read of a device weight (a copy and the wait for its completion), 9 times; a slow
    // completion wait costs this at every device-to-CPU change of a graph
    std::string rt = "-";
    for (const auto & fw : model.flex_weights()) {
        if (!fw.on_gpu || !fw.w->buffer || ggml_backend_buffer_is_host(fw.w->buffer)) {
            continue;
        }
        std::vector<int64_t> us;
        uint8_t tmp[4];
        for (int i = 0; i < 9; ++i) {
            const int64_t r0 = ggml_time_us();
            ggml_backend_tensor_get(fw.w, tmp, 0, std::min<size_t>(sizeof(tmp), ggml_nbytes(fw.w)));
            us.push_back(ggml_time_us() - r0);
        }
        std::sort(us.begin(), us.end());
        rt = format("median %.3f ms, max %.3f ms", us[4] / 1000.0, us.back() / 1000.0);
        break;
    }
    const std::string summary = format("%d weights of the groups on the device (%.0f MiB), %d off; %d K/V tensors on the device; "
        "runtime pointer check: %d in device memory, %d unknown; graph %s; device round trip (4-byte read) %s; %.1f ms", n_dev,
        dev_bytes / 1048576.0, n_off, n_kv, n_rt_dev, n_rt_unknown,
        graph_old ? "from before the change (it is built again)" : "built at the next decode", rt.c_str(),
        (ggml_time_us() - t0) / 1000.0);
    if (n_bad > 0) {
        LLAMA_LOG_WARN("%s: placement check %s: %d problems, first: %s; %s\n", __func__, when, n_bad, first.c_str(), summary.c_str());
    } else {
        LLAMA_LOG_INFO("%s: placement check %s: OK: %s\n", __func__, when, summary.c_str());
    }
}

// a small text file (sysfs, procfs); empty if it cannot be read
static std::string state_read(const std::string & path) {
    std::string res;
#if defined(__linux__)
    FILE * f = fopen(path.c_str(), "r");
    if (!f) {
        return res;
    }
    char buf[4096];
    size_t n = 0;
    while ((n = fread(buf, 1, sizeof(buf), f)) > 0 && res.size() < 65536) {
        res.append(buf, n);
    }
    fclose(f);
#else
    GGML_UNUSED(path);
#endif
    return res;
}

#if defined(__linux__)
// the numeric entries of a directory (KFD process ids, queue ids, topology nodes)
static std::vector<std::string> state_list_dir(const std::string & path) {
    std::vector<std::string> res;
    if (DIR * d = opendir(path.c_str())) {
        while (const dirent * e = readdir(d)) {
            if (e->d_name[0] >= '0' && e->d_name[0] <= '9') {
                res.emplace_back(e->d_name);
            }
        }
        closedir(d);
    }
    return res;
}
#endif

#if defined(__linux__)
// the KFD node of a GPU by its PCI bus id: its gpu_id (empty: none) and its hardware queue slots (0: not known)
static void state_kfd_gpu(const char * device_id, std::string & gpu_id, unsigned long long & n_hw) {
    gpu_id.clear();
    n_hw = 0;
    unsigned domain = 0, location = 0;
    if (!device_id || !llama_state_pci_location(device_id, domain, location)) {
        return;
    }
    const std::string topo = "/sys/class/kfd/kfd/topology/nodes/";
    for (const auto & n : state_list_dir(topo)) {
        const std::string p = state_read(topo + n + "/properties");
        unsigned long long loc = 0, dom = 0;
        if (llama_state_prop(p, "location_id", loc) && loc == location && (!llama_state_prop(p, "domain", dom) || dom == domain)) {
            gpu_id = llama_state_trim(state_read(topo + n + "/gpu_id"));
            if (!llama_state_prop(p, "num_cp_queues", n_hw)) {
                n_hw = 0;
            }
            return;
        }
    }
}
#endif

void llama_context::gpu_hold_log(const char * when) {
    // what this process holds on its GPU (docs/DECISIONS.md 61), for the log only: by the backend (the process's device memory
    // as the driver counts it, our allocations, and what came with each kind of runtime object at its creation) and by the KFD
    // (its entry in /sys/class/kfd/kfd/proc, found by the pasid, so also inside a PID namespace: VRAM and hardware queues)
    typedef int (*get_hold_t)(ggml_backend_t, char *, size_t);
    ggml_backend_dev_t gdev = active_device();
    for (const auto & b : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
        if (!dev || dev != gdev) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto fn = reg ? (get_hold_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_hold") : nullptr;
        char buf[2048];
        if (!fn || fn(b.get(), buf, sizeof(buf)) <= 0) {
            continue;
        }
        std::map<std::string, double> h;
        std::string buf_top = "-";
        for (const auto & [k, v] : llama_state_parse(buf, "")) {
            h[k] = atof(v.c_str());
            if (k == "buf_top") {
                buf_top = v;
            }
        }
        auto g = [&](const char * k) { return h.count(k) ? h[k] : 0.0; };
        const double self = h.count("self_mib") ? h["self_mib"] : -1.0;
        std::string kfd = "no KFD entry";
#if defined(__linux__)
        ggml_backend_dev_props props = {};
        ggml_backend_dev_get_props(dev, &props);
        std::string gpu_id;
        unsigned long long n_hw = 0;
        state_kfd_gpu(props.device_id, gpu_id, n_hw);
        const long long pasid = (long long) g("pasid");
        if (!gpu_id.empty() && gpu_id != "0" && pasid > 0) {
            const std::string procs = "/sys/class/kfd/kfd/proc/";
            for (const auto & pid : state_list_dir(procs)) {
                if (atoll(llama_state_trim(state_read(procs + pid + "/pasid")).c_str()) != pasid) {
                    continue;
                }
                int c = 0, s = 0;
                for (const auto & q : state_list_dir(procs + pid + "/queues/")) {
                    const std::string qd = procs + pid + "/queues/" + q + "/";
                    if (llama_state_trim(state_read(qd + "gpuid")) != gpu_id) {
                        continue;
                    }
                    const std::string t = llama_state_trim(state_read(qd + "type"));
                    (t == "0" || t == "compute" ? c : s)++;
                }
                const long long vram = atoll(state_read(procs + pid + "/vram_" + gpu_id).c_str());
                kfd = format("KFD: %lld MiB, queues compute %d, sdma %d (of %llu hardware queue slots)", vram >> 20, c, s, n_hw);
                break;
            }
        }
#endif
        const double ours     = g("buffers_mib") + g("vmm_mib") + g("pool_mib") + g("blas_ws_mib");
        const double runtime  = std::max(0.0, g("base_mib")) + g("streams_mib") + g("blas_mib") + g("graphs_mib") + g("first_mib");
        // DECISIONS 63: the buffers (and the VMM mappings) by what the model knows of them on this device; the rest is not the
        // model's (a projector, another context of the process, ...)
        auto dev_bytes = [&](const std::map<ggml_backend_buffer_type_t, size_t> & m) {
            size_t res = 0;
            for (const auto & [buft, size] : m) {
                if (ggml_backend_buft_get_device(buft) == dev && !ggml_backend_buft_is_host(buft)) {
                    res += size;
                }
            }
            return res / 1048576.0;
        };
        const double m_weights = dev_bytes(model.memory_breakdown());
        const double m_memory  = memory ? dev_bytes(memory->memory_breakdown()) : 0.0;
        double m_compute = 0.0;
        for (const auto & bb : backends) {
            if (sched && ggml_backend_get_device(bb.get()) == dev) {
                m_compute += ggml_backend_sched_get_buffer_size(sched.get(), bb.get()) / 1048576.0;
            }
        }
        double m_other = 0.0; // the layer input and the output buffers where they are on the device
        for (ggml_backend_buffer_t ob : { buf_layer_inp_dev.get(), buf_output.get() }) {
            if (ob && !ggml_backend_buffer_is_host(ob) && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(ob)) == dev) {
                m_other += ggml_backend_buffer_get_size(ob) / 1048576.0;
            }
        }
        const double m_known = m_weights + m_memory + m_compute + m_other;
        const std::string bufs = format("buffers %.0f (%d: weights %.0f, compute %.0f, other %.0f; largest %s MiB; the model's: weights %.0f, "
            "K/V and recurrent state %.0f, compute %.0f, layer input and output %.0f; not the model's (with VMM): %.0f)",
            g("buffers_mib"), (int) g("buf_n"), g("buf_weights_mib"), g("buf_compute_mib"), g("buf_other_mib"), buf_top.c_str(),
            m_weights, m_memory, m_compute, m_other, std::max(0.0, g("buffers_mib") + g("vmm_mib") - m_known));
        LLAMA_LOG_INFO("%s: %s: %s holds %s on the device (driver, pasid %lld); %s; ours %.0f MiB: %s, VMM %.0f (all devices), "
            "pool %.0f, BLAS workspaces %.0f; the runtime, measured where it was set up: %.0f MiB: init %.0f, streams %.0f (%d now), "
            "BLAS handles %.0f (%d now), graph instances %.0f (%d now, %d evicted by the limit), first compute (kernel code, scratch) %.0f; other %s\n",
            __func__, when, ggml_backend_name(b.get()), self >= 0 ? format("%.0f MiB", self).c_str() : "an unknown amount",
            (long long) g("pasid"), kfd.c_str(), ours, bufs.c_str(), g("vmm_mib"), g("pool_mib"), g("blas_ws_mib"), runtime,
            g("base_mib"), g("streams_mib"), (int) g("streams"), g("blas_mib"), (int) g("blas_handles"), g("graphs_mib"),
            (int) g("graph_instances"), (int) g("graph_evicted"), g("first_mib"),
            self >= 0 ? format("%.0f MiB (later runtime state: lazily loaded kernels, SDMA queue, scratch growth, ...)", self - ours - runtime).c_str() : "-");
    }
}

// the hold figures of a backend (ggml_backend_get_hold) by key; empty where the backend has none
static std::map<std::string, std::string> llama_hold_query(ggml_backend_t b) {
    std::map<std::string, std::string> res;
    typedef int (*get_hold_t)(ggml_backend_t, char *, size_t);
    ggml_backend_dev_t dev = ggml_backend_get_device(b);
    ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
    auto fn = reg ? (get_hold_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_hold") : nullptr;
    char buf[2048];
    if (fn && fn(b, buf, sizeof(buf)) > 0) {
        for (const auto & [k, v] : llama_state_parse(buf, "")) {
            res[k] = v;
        }
    }
    return res;
}

void llama_context::park_release_runtime() {
    typedef int (*release_t)(ggml_backend_t, char *, size_t);
    for (const auto & b : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
        if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto fn = reg ? (release_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_release") : nullptr;
        char buf[256];
        if (!fn || fn(b.get(), buf, sizeof(buf)) <= 0) {
            continue;
        }
        std::map<std::string, double> r;
        for (const auto & [k, v] : llama_state_parse(buf, "")) {
            r[k] = atof(v.c_str());
        }
        LLAMA_LOG_INFO("%s: park: %s: the runtime state released (it comes back at its first use after the unpark): graph instances %.0f, "
            "pool %.0f MiB, BLAS handles %.0f, in %.1f ms\n", __func__, ggml_backend_name(b.get()), r["graph_instances"], r["pool_mib"],
            r["blas_handles"], r["us"] / 1000.0);
    }
}

void llama_context::park_rebuild_log() {
    for (const auto & b : backends) {
        const auto q = llama_hold_query(b.get());
        if (q.empty()) {
            continue;
        }
        const std::string name = ggml_backend_name(b.get());
        auto d = [&](const char * k) {
            const auto it = q.find(k);
            const double now = it != q.end() ? atof(it->second.c_str()) : 0.0;
            const auto ref = park_rebuild_ref.find(name + "/" + k);
            return now - (ref != park_rebuild_ref.end() ? ref->second : 0.0);
        };
        LLAMA_LOG_INFO("%s: unpark: %s: the runtime state the park released, made again in the first %d graphs after the unpark: "
            "graph instances %.0f (%.1f ms), pool growth %.0f (%.0f MiB, %.1f ms), BLAS handles %.0f (%.1f ms); a BLAS handle comes "
            "with the first BLAS call (a prompt)\n", __func__, name.c_str(), park_rebuild_graphs,
            d("rb_inst_n"), d("rb_inst_us") / 1000.0, d("rb_pool_n"), d("rb_pool_bytes") / 1048576.0, d("rb_pool_us") / 1000.0,
            d("rb_blas_n"), d("rb_blas_us") / 1000.0);
    }
}

llama_context::state_kv llama_context::state_snapshot(int n_graphs) {
    // n_graphs > 0: the counts since the last snapshot per graph (a generation window); 0: an idle snapshot, the counts are
    // only reset
    state_kv res;
    auto add = [&](const std::string & k, const std::string & v) {
        if (!v.empty()) {
            res.emplace_back(k, v);
        }
    };
    auto per_graph = [&](double v) {
        return format("%.2f", n_graphs > 0 ? v / n_graphs : v);
    };
    state_runlist_why.clear();

    // the context
    add("threads", format("%d/%d", cparams.n_threads, cparams.n_threads_batch));
    add("op_offload", cparams.op_offload ? "on" : "off");
    if (sched) {
        add("sched_copies", std::to_string(ggml_backend_sched_get_n_copies(sched.get())));
        add("splits", std::to_string(ggml_backend_sched_get_n_splits(sched.get())));
    }
    size_t flex_on = 0, flex_off = 0;
    for (const auto & fw : model.flex_weights()) {
        (fw.on_gpu ? flex_on : flex_off) += ggml_nbytes(fw.w);
    }
    if (flex_on + flex_off > 0) {
        add("groups_gpu_mib", format("%.0f", flex_on / 1048576.0));
        add("groups_off_mib", format("%.0f", flex_off / 1048576.0));
    }
    if (memory) {
        add("kv_dev_mib", format("%.0f", zones_dev_bytes(memory.get()) / 1048576.0));
    }

    // the HIP runtime's cap of hardware queues per process (unset: the runtime's own number)
    if (const char * env = getenv("GPU_MAX_HW_QUEUES")) {
        add("env.GPU_MAX_HW_QUEUES", env);
    }

    // the backends: streams, pool, CUDA graphs, and what they did since the last snapshot
    typedef int (*get_state_t)(ggml_backend_t, char *, size_t);
    for (const auto & b : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(b.get());
        if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            continue;
        }
        ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
        auto fn = reg ? (get_state_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_get_state") : nullptr;
        char buf[1024];
        if (!fn || fn(b.get(), buf, sizeof(buf)) <= 0) {
            continue;
        }
        const std::string prefix = std::string(ggml_backend_name(b.get())) + ".";
        for (const auto & [k, v] : llama_state_parse(buf, prefix)) {
            const bool count = k.compare(prefix.size(), 2, "n_") == 0;
            if (!count) {
                add(k, v);
            } else if (n_graphs > 0) {
                add(k, per_graph(atof(v.c_str())));
            }
        }
    }

#if defined(__linux__)
    // the GPU: amdgpu power profile, clock levels, link, and the KFD processes and queues on it (read only, absent files skipped)
    ggml_backend_dev_t gdev = active_device();
    ggml_backend_dev_props props = {};
    if (gdev) {
        ggml_backend_dev_get_props(gdev, &props);
    }
    if (props.device_id && props.device_id[0]) {
        const std::string d = std::string("/sys/bus/pci/devices/") + props.device_id + "/";
        add("gpu.profile", llama_state_star_line(state_read(d + "pp_power_profile_mode"), true));
        add("gpu.sclk", llama_state_star_line(state_read(d + "pp_dpm_sclk"), false));
        add("gpu.mclk", llama_state_star_line(state_read(d + "pp_dpm_mclk"), false));
        add("gpu.perf_level", llama_state_trim(state_read(d + "power_dpm_force_performance_level")));
        const std::string speed = llama_state_trim(state_read(d + "current_link_speed"));
        if (!speed.empty()) {
            add("gpu.link", speed + " x" + llama_state_trim(state_read(d + "current_link_width")));
        }
        add("gpu.busy", llama_state_trim(state_read(d + "gpu_busy_percent")));

        std::string gpu_id;
        unsigned long long n_hw = 0; // the hardware queue slots the KFD has on the GPU
        state_kfd_gpu(props.device_id, gpu_id, n_hw);
        if (!gpu_id.empty() && gpu_id != "0") {
            // every KFD process with queues or memory on this GPU (the queues of all of them share the GPU's scheduler);
            // the process ids are the host's, so "self" is known only without a PID namespace
            const std::string procs = "/sys/class/kfd/kfd/proc/";
            int n_procs = 0, n_compute = 0, n_sdma = 0;
            long long evicted = 0;
            std::string self = "-", list;
            for (const auto & pid : state_list_dir(procs)) {
                int c = 0, s = 0;
                for (const auto & q : state_list_dir(procs + pid + "/queues/")) {
                    const std::string qd = procs + pid + "/queues/" + q + "/";
                    if (llama_state_trim(state_read(qd + "gpuid")) != gpu_id) {
                        continue;
                    }
                    const std::string t = llama_state_trim(state_read(qd + "type"));
                    (t == "0" || t == "compute" ? c : s)++;
                }
                const long long vram = atoll(state_read(procs + pid + "/vram_" + gpu_id).c_str());
                const std::string ev = llama_state_trim(state_read(procs + pid + "/stats_" + gpu_id + "/evicted_ms"));
                if (c + s == 0 && vram == 0) {
                    continue;
                }
                n_procs++;
                n_compute += c;
                n_sdma    += s;
                evicted   += atoll(ev.c_str());
                const std::string item = format("%d/%d/%lld/%s", c, s, vram >> 20, ev.empty() ? "-" : ev.c_str());
                list += (list.empty() ? "" : " ") + pid + ":" + item;
                if (atoll(pid.c_str()) == (long long) getpid()) {
                    self = item;
                }
            }
            add("kfd.processes", std::to_string(n_procs));
            add("kfd.queues", format("compute %d, sdma %d", n_compute, n_sdma));
            add("kfd.self", self);
            add("kfd.procs", list); // pid:compute/sdma queues/VRAM MiB/evicted ms
            if (n_hw > 0) {
                add("kfd.hw_queues", std::to_string(n_hw));
            }
            state_runlist_why = llama_state_runlist(n_compute, (long long) n_hw, n_procs);
            add("kfd.runlist", n_hw == 0 ? "" : state_runlist_why.empty() ? "fits" : "oversubscribed");
            if (n_graphs > 0 && state_evicted_ms >= 0) {
                add("kfd.n_evicted_ms", per_graph((double) (evicted - state_evicted_ms)));
            }
            state_evicted_ms = evicted;
        }
    }

    // the CPU: runnable tasks, NUMA balancing, the CPUs the process may use, its CPU time and involuntary switches
    {
        const std::string la = state_read("/proc/loadavg");
        char run[64] = {};
        if (sscanf(la.c_str(), "%*s %*s %*s %63s", run) == 1) {
            add("cpu.runnable", run);
        }
        add("cpu.numa_balancing", llama_state_trim(state_read("/proc/sys/kernel/numa_balancing")));
        cpu_set_t set;
        CPU_ZERO(&set);
        if (sched_getaffinity(0, sizeof(set), &set) == 0) {
            add("cpu.affinity", std::to_string(CPU_COUNT(&set)));
        }
        rusage ru = {};
        if (getrusage(RUSAGE_SELF, &ru) == 0) {
            const int64_t cpu_us = (int64_t) ru.ru_utime.tv_sec * 1000000 + ru.ru_utime.tv_usec + (int64_t) ru.ru_stime.tv_sec * 1000000 + ru.ru_stime.tv_usec;
            if (n_graphs > 0) {
                add("cpu.n_cpu_ms", per_graph((cpu_us - state_cpu_us) / 1000.0));
                add("cpu.n_nivcsw", per_graph((double) (ru.ru_nivcsw - state_nivcsw)));
            }
            state_cpu_us = cpu_us;
            state_nivcsw = ru.ru_nivcsw;
        }
    }
#endif
    return res;
}

void llama_context::state_check(const char * when, bool gen, bool ref, int n_graphs, double ms_per_graph) {
    state_kv cur;
    if (gen) {
        cur.emplace_back("graphs", std::to_string(n_graphs));
        cur.emplace_back("ms_per_graph", format("%.2f", ms_per_graph));
    }
    for (auto & kv : state_snapshot(gen ? n_graphs : 0)) {
        cur.push_back(std::move(kv));
    }
    const char * kind = gen ? "generation" : "idle";
    LLAMA_LOG_INFO("%s: state %s (%s%s): %s\n", __func__, when, kind, gen ? ", counts per graph" : "", llama_state_join(cur).c_str());
    gpu_check(when, cur);
    state_kv & r = gen ? state_ref_gen : state_ref_idle;
    if (ref) {
        r = cur;
        return;
    }
    if (r.empty()) {
        return;
    }
    int n_diff = 0;
    const std::string diff = llama_state_diff(r, cur, &n_diff);
    LLAMA_LOG_INFO("%s: state %s (%s) against the load: %s\n", __func__, when, kind, n_diff > 0 ? diff.c_str() : "no difference");
    if (gen) {
        double ms_ref = 0.0;
        for (const auto & [k, v] : r) {
            if (k == "ms_per_graph") {
                ms_ref = atof(v.c_str());
            }
        }
        if (ms_ref > 0.0 && ms_per_graph > 1.5 * ms_ref) {
            LLAMA_LOG_WARN("%s: the generation %s takes %.2f ms per graph, %.2f ms after the load (%.1fx); the differences are above\n",
                __func__, when, ms_per_graph, ms_ref, ms_per_graph / ms_ref);
        }
    }
}

void llama_context::park_watch_step(uint32_t n_tokens) {
    // after each graph of a decode: the window of park_watch_n single-token graphs starts after the profiled ones; a batch of
    // several tokens or a pause of more than a second between graphs (a new request) starts it again
    if (park_watch_phase == 0 || !sched) {
        return;
    }
    if (parked) {
        park_watch_phase = 1; // a request on the parked (CPU) instance is not the state compared
        return;
    }
    const int64_t now = ggml_time_us();
    if (n_tokens != 1 || (park_watch_phase == 2 && now - park_watch_tlast > 1000000)) {
        park_watch_phase = 1;
        if (n_tokens != 1) {
            return;
        }
    }
    park_watch_tlast = now;
    if (park_watch_phase == 1) {
        if (park_profile_left > 0) {
            return;
        }
        ggml_backend_sched_synchronize(sched.get());
        (void) state_snapshot(0); // the counts start here
        park_watch_t0    = ggml_time_us();
        park_watch_tlast = park_watch_t0;
        park_watch_count = 0;
        park_watch_phase = 2;
        return;
    }
    if (++park_watch_count < park_watch_n) {
        return;
    }
    ggml_backend_sched_synchronize(sched.get());
    const double ms = (ggml_time_us() - park_watch_t0) / 1000.0 / park_watch_count;
    park_watch_phase = 0;
    state_check(park_watch_tag.c_str(), true, park_watch_ref, park_watch_count, ms);
}

void llama_context::gpu_check(const char * when, const state_kv & cur) {
    auto get = [&](const std::string & key) -> std::string {
        for (const auto & [k, v] : cur) {
            if (k == key) {
                return v;
            }
        }
        return "";
    };
    // work still queued on this process's streams (a park synchronizes first, so this is work nothing waits for)
    int n_pending = 0;
    for (const auto & [k, v] : cur) {
        const size_t dot = k.find('.');
        if (dot != std::string::npos && k.compare(dot + 1, std::string::npos, "pending_streams") == 0) {
            n_pending += atoi(v.c_str());
        }
    }
    if (n_pending > 0) {
        LLAMA_LOG_WARN("%s: %s: work is still queued on %d stream(s) of this process: it keeps the GPU busy and its queues active\n",
            __func__, when, n_pending);
    }
    // an oversubscribed KFD runlist: the queues of all processes on the GPU above its hardware queue slots
    if (!state_runlist_why.empty()) {
        const std::string cap = get("env.GPU_MAX_HW_QUEUES");
        LLAMA_LOG_WARN("%s: %s: the KFD runlist of the GPU is oversubscribed (%s; queues per process: %s): the hardware scheduler "
            "maps the queues in turns, the GPU stays busy with no work queued and a process whose queues are out waits for a time "
            "slice at every submission; %s. Fewer hardware queues per process (GPU_MAX_HW_QUEUES%s) or fewer processes on the GPU\n",
            __func__, when, state_runlist_why.c_str(), get("kfd.procs").c_str(),
            parked ? "this parked process keeps its queues there" : "this process may be the one that waits",
            cap.empty() ? ", unset now" : (", now " + cap).c_str());
    }
}

void llama_context::park_gpu_check() {
    // after the park: the device is not used by this process any more; what it still has there, and how busy the GPU is
    const state_kv cur = state_snapshot(0);
    state_kv shown;
    for (const auto & [k, v] : cur) {
        if (k.find("pending_streams") != std::string::npos || k.compare(0, 4, "kfd.") == 0 || k == "gpu.busy" ||
            k.compare(0, 4, "env.") == 0) {
            shown.emplace_back(k, v);
        }
    }
    LLAMA_LOG_INFO("%s: after the park: %s\n", __func__, shown.empty() ? "no device state" : llama_state_join(shown).c_str());
    gpu_check("after the park", cur);
    gpu_hold_log("after the park");
}

ggml_backend_dev_t llama_context::active_device() const {
    for (const auto & d : model.devices) {
        if (d.dev && ggml_backend_dev_type(d.dev) != GGML_BACKEND_DEVICE_TYPE_CPU) {
            return d.dev;
        }
    }
    return nullptr;
}

bool llama_context::park_test_fail(const char * step) const {
    // "<step>": every unpark (and move) fails there; "move-<step>": only the unpark of a move on its new device
    const char * v = getenv("LLAMA_PARK_TEST_FAIL");
    if (!v) {
        return false;
    }
    if (strncmp(v, "move-", 5) == 0) {
        return park_from_file && strcmp(v + 5, step) == 0;
    }
    return strcmp(v, step) == 0;
}

size_t llama_context::move_need() const {
    // the minimum an unpark puts on the device at once (the flex layers come back later within the measured budget)
    const bool by_budget = zones_kv_init > 0 && !model.flex_order().empty();
    size_t need = model.park_need(!by_budget, parked);
    const auto parts = zones_parts(memory.get());
    std::vector<llama_kv_cache *> kvs;
    if (parts.kv) {
        kvs.push_back(parts.kv);
    }
    for (const auto & [name, part] : parts.fixed) {
        if (auto * kv = dynamic_cast<llama_kv_cache *>(part)) {
            kvs.push_back(kv);
        }
    }
    auto stay_host = [&](uint32_t il) { return by_budget && model.flex_whole((int) il); };
    for (auto * kv : kvs) {
        need += kv->park_device_bytes(parked, stay_host);
    }
    for (const auto & [name, part] : parts.fixed) {
        if (const auto * rs = dynamic_cast<const llama_memory_recurrent *>(part)) {
            need += rs->park_device_bytes();
        }
    }
    if (parked) {
        need += park_compute;
    } else {
        ggml_backend_dev_t dev = active_device();
        for (size_t i = 0; i < backend_ptrs.size() && dev; ++i) {
            if (ggml_backend_buft_get_device(backend_buft[i]) == dev && !ggml_backend_buft_is_host(backend_buft[i])) {
                need += backend_buf_exp_size[i];
            }
        }
    }
    return need + zones_vram_margin;
}

ggml_backend_t llama_context::move_backends(ggml_backend_dev_t from, ggml_backend_dev_t to, ggml_backend_t backend_to) {
    // the scheduler that uses the old backend goes first
    synchronize();
    sched.reset();
    for (auto & res : gf_res_prev) {
        res.reset();
    }
    gf_res_prev_active = nullptr;
    ggml_backend_t old = nullptr;
    for (auto & b : backends) {
        if (ggml_backend_get_device(b.get()) == from) {
            old = b.release();
            b.reset(backend_to);
            backend_to = nullptr;
            break;
        }
    }
    if (backend_to) {
        backends.emplace_back(backend_to);
    }
    set_n_threads_fns.clear();
    for (auto & backend : backends) {
        ggml_backend_dev_t dev = ggml_backend_get_device(backend.get());
        ggml_backend_reg_t reg = dev ? ggml_backend_dev_backend_reg(dev) : nullptr;
        if (reg) {
            auto fn = (ggml_backend_set_n_threads_t) ggml_backend_reg_get_proc_address(reg, "ggml_backend_set_n_threads");
            if (fn) {
                set_n_threads_fns.emplace_back(backend.get(), fn);
            }
        }
    }
    set_abort_callback(abort_callback, abort_callback_data);
    // the CPU backend's buffer (the intermediate state) and the output buffer use the device's host buffer
    backend_buft.clear();
    backend_ptrs.clear();
    backend_buf_exp_size.clear();
    for (auto & backend : backends) {
        auto * buft = ggml_backend_get_default_buffer_type(backend.get());
        if (ggml_backend_dev_type(ggml_backend_get_device(backend.get())) == GGML_BACKEND_DEVICE_TYPE_CPU) {
            if (auto * host_buft = ggml_backend_dev_host_buffer_type(to)) {
                buft = host_buft;
            }
        }
        backend_buft.push_back(buft);
        backend_ptrs.push_back(backend.get());
        backend_buf_exp_size.push_back(0);
    }
    buf_output.reset();
    logits.data = nullptr;
    embd.data   = nullptr;
    embd_nextn.data = nullptr;
    output_reserve(n_seq_max());
    sched_need_reserve = true;
    return old;
}

bool llama_context::move_device(ggml_backend_dev_t to) {
    move_error.clear();
    park_error.clear();
    auto refuse = [&](const std::string & why) {
        move_error = why;
        return false;
    };
    if (!to || ggml_backend_dev_type(to) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        LLAMA_LOG_ERROR("%s: the target is not a GPU device\n", __func__);
        return refuse("the target is not a GPU device");
    }
    ggml_backend_dev_t from = active_device();
    if (model.devices.size() != 1 || !from) {
        LLAMA_LOG_WARN("%s: the model is on %zu devices, only a model on one GPU moves\n", __func__, model.devices.size());
        return refuse(format("the model is on %zu devices, only a model on one GPU moves", model.devices.size()));
    }
    if (from == to) {
        return park(false);
    }
    if (!model.park_available()) {
        LLAMA_LOG_WARN("%s: the model has no park copies (load it with --park / llama_model_params.park), it does not move\n", __func__);
        return refuse("the model has no park copies");
    }
    const auto parts = zones_parts(memory.get());
    std::vector<llama_kv_cache *> kvs;
    if (parts.kv) {
        kvs.push_back(parts.kv);
    }
    const char * why = nullptr;
    for (const auto & [name, part] : parts.fixed) {
        if (auto * kv = dynamic_cast<llama_kv_cache *>(part)) {
            kvs.push_back(kv);
        } else {
            why = name;
        }
    }
    if (cparams.ctx_other) {
        why = "the memory shared with another context";
    } else if (model.ctx_list().size() > 1) {
        why = "another context of the model (its backends stay on this device)";
    } else if (moe_cache) {
        why = "the MoE cache";
    } else if (buf_layer_inp_dev) {
        why = "the layer input device buffer";
    } else if (!sampling.samplers.empty()) {
        why = "the backend samplers";
    } else if (memory && !parts.kv && parts.fixed.empty()) {
        why = "this memory type";
    }
    if (why) {
        LLAMA_LOG_WARN("%s: %s cannot move to another device, the model stays on %s\n", __func__, why, ggml_backend_dev_name(from));
        return refuse(format("%s cannot move to another device", why));
    }

    // the room on the target first (docs/DECISIONS.md 57): the weights put back at once, the K/V, the compute buffers and the
    // margin must fit its measured free memory, else nothing is touched
    const size_t need = move_need();
    size_t free_to = 0, total_to = 0;
    ggml_backend_dev_memory(to, &free_to, &total_to);
    if (park_test_fail("room")) {
        free_to = 0;
    }
    if (need > free_to) {
        LLAMA_LOG_WARN("%s: %s has %.0f MiB free, the model needs %.0f MiB there (weights, K/V, compute buffers, margin %.0f MiB): no move, the model stays on %s\n",
            __func__, ggml_backend_dev_name(to), free_to / 1048576.0, need / 1048576.0, zones_vram_margin / 1048576.0, ggml_backend_dev_name(from));
        return refuse(format("%s has %.0f MiB free, the model needs %.0f MiB there", ggml_backend_dev_name(to), free_to / 1048576.0, need / 1048576.0));
    }
    ggml_backend_t backend_to = ggml_backend_dev_init(to, nullptr);
    if (!backend_to) {
        LLAMA_LOG_ERROR("%s: failed to initialize the %s backend\n", __func__, ggml_backend_dev_name(to));
        return refuse(format("failed to initialize the %s backend", ggml_backend_dev_name(to)));
    }

    const int64_t t0 = ggml_time_us();
    const bool was_parked = parked;
    // off the old device: the weights to their host copies, the K/V to the host
    if (!parked && !park(true)) {
        ggml_backend_free(backend_to);
        return refuse(format("the park on %s failed", ggml_backend_dev_name(from)));
    }
    const int64_t t1 = ggml_time_us();
    for (auto * kv : kvs) {
        if (!kv->move_device(from, to)) {
            for (auto * k : kvs) {
                k->move_device(to, from);
            }
            ggml_backend_free(backend_to);
            if (!was_parked) {
                park(false);
            }
            return refuse("the K/V could not be retargeted");
        }
    }
    // the model is shared read-only with the context; its placement changes here, under the parked state
    if (!const_cast<llama_model &>(model).move_device(from, to)) {
        for (auto * kv : kvs) {
            kv->move_device(to, from);
        }
        ggml_backend_free(backend_to);
        if (!was_parked) {
            park(false);
        }
        return refuse("the weights could not be retargeted");
    }

    // the new device's backend takes the old one's place; the old one is kept until the unpark there succeeded
    ggml_backend_t backend_from = move_backends(from, to, backend_to);
    const int64_t t2 = ggml_time_us();

    // back on the new device: the GPU weights from the model file, the K/V from the host (the zones are measured there again);
    // all or nothing (park): a failure leaves the model parked, nothing of it on the new device
    park_from_file = true;
    const bool ok = park(false);
    park_from_file = false;
    if (ok) {
        ggml_backend_free(backend_from);
        LLAMA_LOG_INFO("%s: %s -> %s: %s %.1f ms, retarget %.1f ms, unpark %.1f ms (the GPU weights from the model file)\n", __func__,
            ggml_backend_dev_name(from), ggml_backend_dev_name(to), was_parked ? "was parked," : "park", (t1 - t0) / 1000.0,
            (t2 - t1) / 1000.0, (ggml_time_us() - t2) / 1000.0);
        return true;
    }

    // the rollback: the model goes back to the old device as it was (parked there if it was parked, else unparked with its K/V)
    move_error = format("the unpark on %s failed: %s", ggml_backend_dev_name(to), park_error.c_str());
    for (auto * kv : kvs) {
        kv->move_device(to, from);
    }
    const bool back = const_cast<llama_model &>(model).move_device(to, from);
    ggml_backend_t backend_failed = move_backends(to, from, backend_from);
    ggml_backend_free(backend_failed);
    bool restored = back;
    if (back && !was_parked) {
        restored = park(false);
    } else {
        sched_reserve();
    }
    LLAMA_LOG_WARN("%s: %s -> %s failed (%s); rolled back: the model is on %s again (%s), its K/V with it\n", __func__,
        ggml_backend_dev_name(from), ggml_backend_dev_name(to), move_error.c_str(), ggml_backend_dev_name(from),
        !back ? "its weights could not be retargeted back: parked" : restored ? (was_parked ? "parked, as before" : "unparked") :
        "parked: the unpark there failed too, it runs on the CPU");
    if (!restored && !was_parked) {
        move_error += format("; the unpark back on %s failed too (%s): the model stays parked there", ggml_backend_dev_name(from), park_error.c_str());
    }
    return false;
}

// llama state API

// deprecated
size_t llama_get_state_size(llama_context * ctx) {
    return llama_state_get_size(ctx);
}

// deprecated
size_t llama_copy_state_data(llama_context * ctx, uint8_t * dst) {
    return llama_state_get_data(ctx, dst, -1);
}

// deprecated
size_t llama_set_state_data(llama_context * ctx, const uint8_t * src) {
    return llama_state_set_data(ctx, src, -1);
}

// deprecated
bool llama_load_session_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    return llama_state_load_file(ctx, path_session, tokens_out, n_token_capacity, n_token_count_out);
}

// deprecated
bool llama_save_session_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    return llama_state_save_file(ctx, path_session, tokens, n_token_count);
}

// Returns the *actual* size of the state.
// Intended to be used when saving to state to a buffer.
size_t llama_state_get_size(llama_context * ctx) {
    return ctx->state_get_size();
}

size_t llama_state_get_data(llama_context * ctx, uint8_t * dst, size_t size) {
    ctx->synchronize();

    return ctx->state_get_data(dst, size);
}

// Sets the state reading from the specified source address
size_t llama_state_set_data(llama_context * ctx, const uint8_t * src, size_t size) {
    ctx->synchronize();

    return ctx->state_set_data(src, size);
}

bool llama_state_load_file(llama_context * ctx, const char * path_session, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_load_file(path_session, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading session file: %s\n", __func__, err.what());
        return false;
    }
}

bool llama_state_save_file(llama_context * ctx, const char * path_session, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_save_file(path_session, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving session file: %s\n", __func__, err.what());
        return false;
    }
}

size_t llama_state_seq_get_size(llama_context * ctx, llama_seq_id seq_id) {
    return llama_state_seq_get_size_ext(ctx, seq_id, 0);
}

size_t llama_state_seq_get_data(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_get_data_ext(ctx, dst, size, seq_id, 0);
}

size_t llama_state_seq_set_data(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id) {
    return llama_state_seq_set_data_ext(ctx, src, size, seq_id, 0);
}

size_t llama_state_seq_get_size_ext(llama_context * ctx, llama_seq_id seq_id, llama_state_seq_flags flags) {
    return ctx->state_seq_get_size(seq_id, flags);
}

size_t llama_state_seq_get_data_ext(llama_context * ctx, uint8_t * dst, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_get_data(seq_id, dst, size, flags);
}
size_t llama_state_seq_set_data_ext(llama_context * ctx, const uint8_t * src, size_t size, llama_seq_id seq_id, llama_state_seq_flags flags) {
    ctx->synchronize();

    return ctx->state_seq_set_data(seq_id, src, size, flags);
}

size_t llama_state_seq_save_file(llama_context * ctx, const char * filepath, llama_seq_id seq_id, const llama_token * tokens, size_t n_token_count) {
    ctx->synchronize();

    try {
        return ctx->state_seq_save_file(seq_id, filepath, tokens, n_token_count);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error saving sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

size_t llama_state_seq_load_file(llama_context * ctx, const char * filepath, llama_seq_id dest_seq_id, llama_token * tokens_out, size_t n_token_capacity, size_t * n_token_count_out) {
    ctx->synchronize();

    try {
        return ctx->state_seq_load_file(dest_seq_id, filepath, tokens_out, n_token_capacity, n_token_count_out);
    } catch (const std::exception & err) {
        LLAMA_LOG_ERROR("%s: error loading sequence state file: %s\n", __func__, err.what());
        return 0;
    }
}

// compat: llama_batch -> llama_batch_ext -> encode/decode

int llama_context::encode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp, model.hparams.n_embd_inp_enc());
    return encode(*compat.batch_ext);
}

int llama_context::decode(const llama_batch & batch_inp) {
    llama_batch_compat compat(this, batch_inp);
    return decode(*compat.batch_ext);
}

///

int32_t llama_encode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->encode(batch);
    if (ret != 0) {
        LLAMA_LOG_ERROR("%s: failed to encode, ret = %d\n", __func__, ret);
    }

    return ret;
}

int32_t llama_decode(
        llama_context * ctx,
          llama_batch   batch) {
    const int ret = ctx->decode(batch);
    if (ret != 0 && ret != 1) {
        LLAMA_LOG_ERROR("%s: failed to decode, ret = %d\n", __func__, ret);
    }

    return ret;
}

//
// perf
//

llama_perf_context_data llama_perf_context(const llama_context * ctx) {
    llama_perf_context_data data = {};

    if (ctx == nullptr) {
        return data;
    }

    data = ctx->perf_get_data();

    return data;
}

void llama_perf_context_print(const llama_context * ctx) {
    const auto data = llama_perf_context(ctx);

    const double t_end_ms = 1e-3 * ggml_time_us();

    LLAMA_LOG_INFO("%s:        load time = %10.2f ms\n", __func__, data.t_load_ms);
    LLAMA_LOG_INFO("%s: prompt eval time = %10.2f ms / %5d tokens (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_p_eval_ms, data.n_p_eval, data.t_p_eval_ms / data.n_p_eval, 1e3 / data.t_p_eval_ms * data.n_p_eval);
    LLAMA_LOG_INFO("%s:        eval time = %10.2f ms / %5d runs   (%8.2f ms per token, %8.2f tokens per second)\n",
            __func__, data.t_eval_ms, data.n_eval, data.t_eval_ms / data.n_eval, 1e3 / data.t_eval_ms * data.n_eval);
    LLAMA_LOG_INFO("%s:       total time = %10.2f ms / %5d tokens\n", __func__, (t_end_ms - data.t_start_ms), (data.n_p_eval + data.n_eval));
    LLAMA_LOG_INFO("%s:    graphs reused = %10d\n", __func__, data.n_reused);
    LLAMA_LOG_INFO("%s:   graph reallocs = %10d    / %5d        (same size) / (changed size)\n", __func__, data.n_reallocs_same, data.n_reallocs_diff);
}

void llama_perf_context_reset(llama_context * ctx) {
    ctx->perf_reset();
}

//
// training
//

bool llama_opt_param_filter_all(const struct ggml_tensor * tensor, void * userdata) {
    GGML_UNUSED(tensor);
    GGML_UNUSED(userdata);
    return true;
}

void llama_opt_init(struct llama_context * ctx, struct llama_model * model, struct llama_opt_params lopt_params) {
    ctx->opt_init(model, lopt_params);
}

void llama_opt_epoch(
        struct llama_context    * ctx,
        ggml_opt_dataset_t        dataset,
        ggml_opt_result_t         result_train,
        ggml_opt_result_t         result_eval,
        int64_t                   idata_split,
        ggml_opt_epoch_callback   callback_train,
        ggml_opt_epoch_callback   callback_eval) {
    ctx->opt_epoch(
        dataset,
        result_train,
        result_eval,
        idata_split,
        callback_train,
        callback_eval);
}

int32_t llama_process(llama_context * ctx, llama_process_type type, llama_batch_ext * batch) {
    switch (type) {
        case LLAMA_PROCESS_TYPE_ENCODE: return ctx->encode(*batch);
        case LLAMA_PROCESS_TYPE_DECODE: return ctx->decode(*batch);
    }
    return -1;
}

//
// ext
//

llama_memory_breakdown llama_get_memory_breakdown(const struct llama_context * ctx) {
    return ctx->memory_breakdown();
}

llama_context * llama_get_ctx_other(struct llama_context * ctx) {
    return ctx->get_cparams().ctx_other;
}
