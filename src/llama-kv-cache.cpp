#include "llama-kv-cache.h"

#include "llama-impl.h"
#include "llama-io.h"
#include "llama-model.h"
#include "llama-context.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstring>
#include <limits>
#include <map>
#include <stdexcept>
#include <thread>
#include <unordered_map>

static bool ggml_is_power_of_2(int n) {
    return (n & (n - 1)) == 0;
}

// orthonormal Walsh-Hadamard rotation matrix
// note: res^2 == I
static void ggml_gen_hadamard(ggml_tensor * tensor) {
    assert(tensor->type == GGML_TYPE_F32);

    const int n = tensor->ne[0];

    assert(ggml_is_power_of_2(n));
    assert(tensor->ne[1] == n);
    assert(tensor->ne[2] == 1);
    assert(tensor->ne[3] == 1);

    std::vector<float> data_f32;

    float * data = (float *) tensor->data;

    if (tensor->type != GGML_TYPE_F32) {
        data_f32.resize(n*n);
        data = data_f32.data();
    }

    data[0*n + 0] = 1.0 / sqrtf(n);

    for (int s = 1; s < n; s *= 2) {
        for (int i = 0; i < s; i++) {
            for (int j = 0; j < s; j++) {
                const float val = data[i*n + j];

                data[(i + s)*n + (j    )] =  val;
                data[(i    )*n + (j + s)] =  val;
                data[(i + s)*n + (j + s)] = -val;
            }
        }
    }

    if (tensor->type != GGML_TYPE_F32) {
        ggml_quantize_chunk(tensor->type, data, tensor->data, 0, 1, n*n, nullptr);
    }
}

//
// llama_kv_cache
//

llama_kv_cache::llama_kv_cache(
        const llama_model & model,
                     bool   no_alloc,
      const llama_hparams & hparams,
                ggml_type   type_k,
                ggml_type   type_v,
                     bool   v_trans,
                     bool   offload,
                     bool   unified,
                 uint32_t   kv_size,
                 uint32_t   n_seq_max,
                 uint32_t   n_swa,
           llama_swa_type   swa_type,
           llama_memory_t   mem_other,
    const layer_filter_cb & filter,
    const  layer_reuse_cb & reuse,
    const  layer_share_cb & share,
               const char * name_tag,
                     bool   is_indexer) :
    model(model), hparams(hparams), v_trans(v_trans),
    n_seq_max(n_seq_max), n_stream(unified ? 1 : n_seq_max), n_swa(n_swa), is_indexer(is_indexer),
    attn_rot_bufs(no_alloc), swa_type(swa_type), ctxs_bufs(no_alloc),
    other(static_cast<llama_kv_cache *>(mem_other)),
    v_cells_impl(other ? other->v_cells_impl : std::make_shared<llama_kv_cells_vec>()),
    v_cells(*v_cells_impl) {

    // shared cells view the source cache's K/V tensors, so the cell count
    // follows the source allocation: a fitted target can be smaller than the
    // draft default and oversized views would overflow the source tensors
    if (other) {
        const uint32_t size_other = other->get_size();
        if (kv_size != size_other) {
            LLAMA_LOG_WARN("%s: kv_size = %u overridden to %u to match the shared source cache\n", __func__, kv_size, size_other);
            kv_size = size_other;
        }
    }

    const uint32_t n_layer = hparams.n_layer_all;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };
    std::map<ggml_backend_buffer_type_t, ggml_context_ptr, ggml_backend_buft_comparator> ctx_map;

    // flex layers: layer -> (GPU buffer type, own context)
    std::map<uint32_t, std::pair<ggml_backend_buffer_type_t, ggml_context_ptr>> ctx_flex;

    // create a context for each buffer type
    auto ctx_for_buft = [&](ggml_backend_buffer_type_t buft) -> ggml_context * {
        auto it = ctx_map.find(buft);
        if (it == ctx_map.end()) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*n_layer*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };

            ggml_context * ctx = ggml_init(params);
            if (!ctx) {
                return nullptr;
            }

            ctx_map.emplace(buft, ctx);

            return ctx;
        }

        return it->second.get();
    };

    GGML_ASSERT(n_stream == 1 || n_stream == n_seq_max);

    v_heads.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_heads[s] = 0;
    }

    v_cells.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize(kv_size);
    }

    // by default, all sequence ids are mapped to the 0th stream
    seq_to_stream.resize(LLAMA_MAX_SEQ, 0);

    if (n_stream > 1) {
        seq_to_stream.resize(n_stream, 0);
        for (uint32_t s = 0; s < n_stream; ++s) {
            seq_to_stream[s] = s;
        }
    }

    // [TAG_V_CACHE_VARIABLE]
    if (v_trans && hparams.is_n_embd_v_gqa_variable()) {
        LLAMA_LOG_WARN("%s: the V embeddings have different sizes across layers and FA is not enabled - padding V cache to %d\n",
                __func__, hparams.n_embd_v_gqa_max());
    }

    const bool is_mla = hparams.is_mla();

    for (uint32_t il = 0; il < n_layer; il++) {
        if (!hparams.has_kv(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: does not have KV cache\n", __func__, il);
            continue;
        }

        if (filter && !filter(il)) {
            LLAMA_LOG_DEBUG("%s: layer %3d: filtered\n", __func__, il);
            continue;
        }

        if (share && other) {
            const int32_t il_share = share(il);

            if (il_share >= 0) {
                const auto & layer_share = other->layers[other->map_layer_ids[il_share]];

                LLAMA_LOG_WARN("%s: layer %3d: sharing with layer %d. k = %p, v = %p\n", __func__, il, il_share,
                        layer_share.k->data, layer_share.v->data);

                map_layer_ids[il] = layers.size();

                layers.push_back(layer_share);
                layers.back().il = il;

                continue;
            }
        }

        if (n_embd_head_k_all == 0) {
            n_embd_head_k_all = (int32_t) hparams.n_embd_head_k(il);
        } else if (n_embd_head_k_all > 0 && n_embd_head_k_all != (int32_t) hparams.n_embd_head_k(il)) {
            n_embd_head_k_all = -1;
        }

        if (!is_mla) {
            if (n_embd_head_v_all == 0) {
                n_embd_head_v_all = (int32_t) hparams.n_embd_head_v(il);
            } else if (n_embd_head_v_all > 0 && n_embd_head_v_all != (int32_t) hparams.n_embd_head_v(il)) {
                n_embd_head_v_all = -1;
            }
        }

        // [TAG_V_CACHE_VARIABLE]
        const uint32_t n_embd_k_gqa =            hparams.n_embd_k_gqa(il);
        const uint32_t n_embd_v_gqa = !v_trans ? hparams.n_embd_v_gqa(il) : hparams.n_embd_v_gqa_max();

        const char * dev_name = "CPU";

        ggml_backend_buffer_type_t buft = ggml_backend_cpu_buffer_type();

        if (offload) {
            auto * dev = model.dev_layer(il);
            buft = ggml_backend_dev_buffer_type(dev);

            dev_name = ggml_backend_dev_name(dev);
        }

        LLAMA_LOG_DEBUG("%s: layer %3d: dev = %s\n", __func__, il, dev_name);

        // flex layers: own context (and buffer) per layer, so the K/V can move with the layer
        const bool flex = offload && model.flex_whole(il);
        if (flex) {
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(2u*(1 + n_stream)*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            ctx_flex.emplace(il, std::make_pair(buft, ggml_context_ptr(ggml_init(params))));
        }

        ggml_context * ctx = flex ? ctx_flex.at(il).second.get() : ctx_for_buft(buft);
        if (!ctx) {
            throw std::runtime_error("failed to create ggml context for kv cache");
        }

        const bool has_k = true;
        const bool has_v = !is_mla;

        ggml_tensor * k = has_k ? ggml_new_tensor_3d(ctx, type_k, n_embd_k_gqa, kv_size, n_stream) : nullptr;
        ggml_tensor * v = has_v ? ggml_new_tensor_3d(ctx, type_v, n_embd_v_gqa, kv_size, n_stream) : nullptr;

        has_k && ggml_format_name(k, "cache_%sk_l%d", name_tag, il);
        has_v && ggml_format_name(v, "cache_%sv_l%d", name_tag, il);

        std::vector<ggml_tensor *> k_stream;
        std::vector<ggml_tensor *> v_stream;

        for (uint32_t s = 0; s < n_stream; ++s) {
            k_stream.push_back(has_k ? ggml_view_2d(ctx, k, n_embd_k_gqa, kv_size, k->nb[1], s*k->nb[2]) : nullptr);
            v_stream.push_back(has_v ? ggml_view_2d(ctx, v, n_embd_v_gqa, kv_size, v->nb[1], s*v->nb[2]) : nullptr);
        }

        map_layer_ids[il] = layers.size();

        layers.push_back({ il, k, v, k_stream, v_stream, });
    }

    if (reuse) {
        LLAMA_LOG_DEBUG("%s: reusing layers:\n", __func__);

        for (uint32_t il = 0; il < n_layer; il++) {
            const int32_t il_reuse = reuse(il);

            if (il_reuse < 0) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: no reuse\n", __func__, il);
                continue;
            }

            if (filter && !filter(il)) {
                LLAMA_LOG_DEBUG("%s: - layer %3d: filtered\n", __func__, il);
                continue;
            }

            GGML_ASSERT(map_layer_ids.find(il_reuse) != map_layer_ids.end());

            map_layer_ids[il] = map_layer_ids[il_reuse];

            LLAMA_LOG_DEBUG("%s: - layer %3d: reuse layer %d, is_swa = %d\n", __func__, il, il_reuse, hparams.is_swa(il));
        }
    }

    // allocate the tensors and initialize the buffers to avoid NaNs in the padding
    for (auto & [buft, ctx] : ctx_map) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(ctx), buft, "kv cache");

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }
    for (auto & [il, bc] : ctx_flex) {
        ggml_backend_buffer_t buf = ctxs_bufs.emplace(std::move(bc.second), bc.first, "kv cache");
        // the layer may already be taken off when the context is created
        ggml_backend_buffer_type_t buft_gpu = ggml_backend_dev_buffer_type(model.flex_gpu_dev(il));
        flex_kv_layers[il] = { ctxs_bufs.bufs.size() - 1, buft_gpu, bc.first == buft_gpu };

        LLAMA_LOG_INFO("%s: %10s KV buffer size = %8.2f MiB (flex layer %u)\n", __func__, ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0, il);
    }

    {
        const size_t memory_size_k = size_k_bytes();
        const size_t memory_size_v = size_v_bytes();

        LLAMA_LOG_INFO("%s: size = %7.2f MiB (%6u cells, %3d layers, %2u/%u seqs), K (%s): %7.2f MiB, V (%s): %7.2f MiB\n", __func__,
                (float)(memory_size_k + memory_size_v) / (1024.0f * 1024.0f), kv_size, (int) layers.size(), n_seq_max, n_stream,
                ggml_type_name(type_k), (float)memory_size_k / (1024.0f * 1024.0f),
                ggml_type_name(type_v), (float)memory_size_v / (1024.0f * 1024.0f));
    }

    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        n_embd_head_k_all = other->n_embd_head_k_all;
        n_embd_head_v_all = other->n_embd_head_v_all;

        n_rot_k = other->n_rot_k;
        n_rot_v = other->n_rot_v;
    } else {
        // two knobs turn the same thing off: the environment variable, for the whole process, and
        //   the model setting, for the contexts of one model - see llama_model_set_attn_rot
        const char * env_rot_disable = getenv("LLAMA_ATTN_ROT_DISABLE");

        const bool attn_rot_disable = !model.attn_rot || (env_rot_disable != nullptr && atoi(env_rot_disable) != 0);
        if (attn_rot_disable) {
            LLAMA_LOG_INFO("%s: attention rotation force disabled (%s)\n", __func__,
                    model.attn_rot ? "LLAMA_ATTN_ROT_DISABLE" : "llama_model_set_attn_rot");
        }

        bool attn_rot_k =
            !attn_rot_disable &&
            n_embd_head_k_all > 0 &&
            ggml_is_quantized(type_k) &&
            hparams.n_embd_head_k() % 64 == 0;

        // always create Hadamard rotation tensors for DeepSeek lightning indexers
        if ((model.arch == LLM_ARCH_DEEPSEEK32 || model.arch == LLM_ARCH_DEEPSEEK4 ||
                model.arch == LLM_ARCH_GLM_DSA || model.arch == LLM_ARCH_DOTS3NOTE ||
                model.arch == LLM_ARCH_MISTRAL_LARGE4) &&
                hparams.n_embd_head_k_full == hparams.indexer_head_size) {
            attn_rot_k = true;
        }

        const bool attn_rot_v =
            !attn_rot_disable &&
            n_embd_head_v_all > 0 &&
            ggml_is_quantized(type_v) &&
            hparams.n_embd_head_v() % 64 == 0;

        if (attn_rot_k) {
            n_rot_k = 64;

            // TODO: investigate if using the smallest rotation matrix is beneficial also for K (similar as for V)
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4141323088
            while (n_embd_head_k_all % (2*n_rot_k) == 0) {
                n_rot_k *= 2;
            }
        }
        if (attn_rot_v) {
            n_rot_v = 64;
            // using smaller rotation matrices for V seems beneficial
            // ref: https://github.com/ggml-org/llama.cpp/pull/21038#issuecomment-4146397570
            //while (hparams.n_embd_head_v() % (2*n_rot_v) == 0) {
            //    n_rot_v *= 2;
            //}
        }
    }

    LLAMA_LOG_INFO("%s: n_rot_k = %u, n_embd_head_k_all = %d\n", __func__, n_rot_k, n_embd_head_k_all);
    LLAMA_LOG_INFO("%s: n_rot_v = %u, n_embd_head_k_all = %d\n", __func__, n_rot_v, n_embd_head_v_all);

    // pre-compute the haramard matrices and keep them in host memory
    if (n_rot_k || n_rot_v) {
        for (int64_t n = 64; n <= std::max(n_embd_head_k_all, n_embd_head_v_all); n *= 2) {
            attn_rot_hadamard[n] = std::vector<float>(n*n);

            ggml_init_params params = {
                /* .mem_size   = */ 1*ggml_tensor_overhead(),
                /* .mem_buffer = */ nullptr,
                /* .no_alloc   = */ true,
            };

            ggml_context_ptr ctx { ggml_init(params) };

            ggml_tensor * tmp = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n, n);
            tmp->data = attn_rot_hadamard[n].data();

            ggml_gen_hadamard(tmp);
        }
    }

    init_rotation(name_tag);

    const char * LLAMA_KV_CACHE_DEBUG = getenv("LLAMA_KV_CACHE_DEBUG");
    debug = LLAMA_KV_CACHE_DEBUG ? atoi(LLAMA_KV_CACHE_DEBUG) : 0;
}

void llama_kv_cache::init_rotation(const char * name_tag) {
    if (!(n_rot_k || n_rot_v) || layers.empty()) {
        return;
    }

    std::map<ggml_backend_buffer_type_t, ggml_context_ptr> ctx_map;
    for (auto & layer : layers) {
        for (bool is_k : { true, false }) {
            const uint32_t n_rot = is_k ? n_rot_k : n_rot_v;
            auto * cache = is_k ? layer.k : layer.v;
            if (!n_rot || !cache) {
                continue;
            }

            const auto buft = ggml_backend_buffer_get_type(cache->buffer);
            auto & ctx = ctx_map[buft];
            if (!ctx) {
                ggml_init_params params = { 2*layers.size()*ggml_tensor_overhead(), nullptr, true };
                ctx.reset(ggml_init(params));
                if (!ctx) {
                    throw std::runtime_error("failed to create ggml context for rotation matrices");
                }
            }

            auto * rot = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, n_rot, n_rot);
            ggml_format_name(rot, "cache_%s%s_rot_l%d", name_tag, is_k ? "k" : "v", layer.il);
            (is_k ? layer.k_rot : layer.v_rot) = rot;
        }
    }

    for (auto & [buft, ctx] : ctx_map) {
        auto * buf = attn_rot_bufs.emplace(std::move(ctx), buft, "rotation matrices");
        ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        LLAMA_LOG_INFO("%s: %10s rotation buffer size = %8.2f MiB\n", __func__,
                ggml_backend_buffer_name(buf), ggml_backend_buffer_get_size(buf)/1024.0/1024.0);
    }

    if (!attn_rot_bufs.no_alloc) {
        for (const auto & layer : layers) {
            for (auto * t : { layer.k_rot, layer.v_rot }) {
                if (t) {
                    ggml_backend_tensor_set(t, attn_rot_hadamard.at(t->ne[0]).data(), 0, ggml_nbytes(t));
                }
            }
        }
    }
}

void llama_kv_cache::clear(bool data) {
    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].reset();
        v_heads[s] = 0;
    }

    if (data) {
        for (auto & [_, buf] : ctxs_bufs) {
            // a host reservation for the max size (docs/DECISIONS.md 58): only its tensor, the rest is uncommitted address space
            if (kv_buffer_in_use(buf.get()) < ggml_backend_buffer_get_size(buf.get())) {
                for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
                    for (ggml_tensor * t : { layers[ikv].k, layers[ikv].v }) {
                        if (t && t->buffer == buf.get()) {
                            ggml_backend_tensor_memset(t, 0, 0, ggml_nbytes(t));
                        }
                    }
                }
                continue;
            }
            ggml_backend_buffer_clear(buf.get(), 0);
        }
    }
}

bool llama_kv_cache::seq_rm(llama_seq_id seq_id, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    if (seq_id >= 0) {
        auto & cells = v_cells[seq_to_stream[seq_id]];
        auto & head  = v_heads[seq_to_stream[seq_id]];

        uint32_t new_head = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id) && cells.seq_rm(i, seq_id)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }

        // If we freed up a slot, set head to it so searching can start there.
        if (new_head != cells.size() && new_head < head) {
            head = new_head;
        }
    } else {
        // match any sequence
        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];
            auto & head  = v_heads[s];

            uint32_t new_head = cells.size();

            for (uint32_t i = 0; i < cells.size(); ++i) {
                if (!cells.pos_in(i, p0, p1)) {
                    continue;
                }

                cells.rm(i);

                if (new_head == cells.size()) {
                    new_head = i;
                }
            }

            // If we freed up a slot, set head to it so searching can start there.
            if (new_head != cells.size() && new_head < head) {
                head = new_head;
            }
        }
    }

    return true;
}

void llama_kv_cache::seq_cp(llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id_src >= 0 && (size_t) seq_id_src < seq_to_stream.size());
    GGML_ASSERT(seq_id_dst >= 0 && (size_t) seq_id_dst < seq_to_stream.size());

    const auto s0 = seq_to_stream[seq_id_src];
    const auto s1 = seq_to_stream[seq_id_dst];

    if (s0 == s1) {
        // since both sequences are in the same stream, no data copy is necessary
        // we just have to update the cells meta data

        auto & cells = v_cells[s0];

        if (seq_id_src == seq_id_dst) {
            return;
        }

        if (p0 < 0) {
            p0 = 0;
        }

        if (p1 < 0) {
            p1 = std::numeric_limits<llama_pos>::max();
        }

        for (uint32_t i = 0; i < cells.size(); ++i) {
            if (!cells.pos_in(i, p0, p1)) {
                continue;
            }

            if (cells.seq_has(i, seq_id_src)) {
                cells.seq_add(i, seq_id_dst);
            }
        }

        return;
    }

    // cross-stream sequence copies require to copy the actual buffer data

    bool is_full = true;

    if (p0 > 0 && p0 + 1 < (int) get_size()) {
        is_full = false;
    }

    if (p1 > 0 && p1 + 1 < (int) get_size()) {
        is_full = false;
    }

    GGML_ASSERT(is_full && "seq_cp() is only supported for full KV buffers");

    // enqueue the copy operation - the buffer copy will be performed during the next update
    sc_info.ssrc.push_back(s0);
    sc_info.sdst.push_back(s1);

    v_cells[s1].reset();
    for (uint32_t i = 0; i < v_cells[s0].size(); ++i) {
        if (v_cells[s0].seq_has(i, seq_id_src)) {
            llama_pos pos   = v_cells[s0].pos_get(i);
            llama_pos shift = v_cells[s0].get_shift(i);

            llama_kv_cell_ext ext = v_cells[s0].ext_get(i);

            if (shift != 0) {
                pos -= shift;
                assert(pos >= 0);
            }

            v_cells[s1].pos_set(i, pos);
            v_cells[s1].seq_add(i, seq_id_dst);

            if (shift != 0) {
                v_cells[s1].pos_add(i, shift);
            }

            v_cells[s1].ext_set(i, ext);
        }
    }

    v_heads[s1] = v_heads[s0];

    //for (uint32_t s = 0; s < n_stream; ++s) {
    //    LLAMA_LOG_WARN("%s: seq %d: min = %d, max = %d\n", __func__, s, v_cells[s].seq_pos_min(s), v_cells[s].seq_pos_max(s));
    //}
}

void llama_kv_cache::seq_keep(llama_seq_id seq_id) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    uint32_t new_head = cells.size();

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_keep(i, seq_id)) {
            if (new_head == cells.size()) {
                new_head = i;
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    if (new_head != cells.size() && new_head < head) {
        head = new_head;
    }
}

void llama_kv_cache::seq_add(llama_seq_id seq_id, llama_pos p0, llama_pos p1, llama_pos shift) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_add() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];
    auto & head  = v_heads[seq_to_stream[seq_id]];

    if (shift == 0) {
        return;
    }

    uint32_t new_head = cells.size();

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over all cells.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            if (cells.pos_add(i, shift)) {
                if (new_head == cells.size()) {
                    new_head = i;
                }
            }
        }
    }

    // If we freed up a slot, set head to it so searching can start there.
    // Otherwise we just start the next search from the beginning.
    head = new_head != cells.size() ? new_head : 0;
}

void llama_kv_cache::seq_div(llama_seq_id seq_id, llama_pos p0, llama_pos p1, int d) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());
    GGML_ASSERT(hparams.n_pos_per_embd() == 1 && "seq_div() is only supported for n_pos_per_embd() == 1");

    auto & cells = v_cells[seq_to_stream[seq_id]];

    if (d == 1) {
        return;
    }

    if (p0 < 0) {
        p0 = 0;
    }

    if (p1 < 0) {
        p1 = std::numeric_limits<llama_pos>::max();
    }

    // If there is no range then return early to avoid looping over the cache.
    if (p0 == p1) {
        return;
    }

    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (!cells.pos_in(i, p0, p1)) {
            continue;
        }

        if (cells.seq_has(i, seq_id)) {
            cells.pos_div(i, d);
        }
    }
}

llama_pos llama_kv_cache::seq_pos_min(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_min(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_min(seq_id);
}

llama_pos llama_kv_cache::seq_pos_max(llama_seq_id seq_id) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return other->seq_pos_max(seq_id);
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const auto & cells = v_cells[seq_to_stream[seq_id]];

    return cells.seq_pos_max(seq_id);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_kv_cache::memory_breakdown() const {
    auto ret = ctxs_bufs.memory_breakdown();
    // a host reservation for the max size (docs/DECISIONS.md 58): its tensor is what is in use, the rest is address space
    if (!ctxs_bufs.no_alloc) {
        for (const auto & [ctx, buf] : ctxs_bufs) {
            if (buf) {
                auto & r = ret[ggml_backend_buffer_get_type(buf.get())];
                r -= std::min(r, ggml_backend_buffer_get_size(buf.get()) - kv_buffer_in_use(buf.get()));
            }
        }
    }

    for (const auto & [buft, size] : attn_rot_bufs.memory_breakdown()) {
        ret[buft] += size;
    }

    return ret;
}

size_t llama_kv_cache::kv_buffer_in_use(ggml_backend_buffer_t buf) const {
    // a host reservation for the max size (docs/DECISIONS.md 58): its tensor is what is in use, the rest is address space
    for (size_t ikv = 0; ikv < layers.size() && ikv < dyn_host.size(); ++ikv) {
        if (!dyn_host[ikv]) {
            continue;
        }
        for (const ggml_tensor * t : { layers[ikv].k, layers[ikv].v }) {
            if (t && t->buffer == buf) {
                return ggml_nbytes(t);
            }
        }
    }
    return ggml_backend_buffer_get_size(buf);
}

llama_memory_context_ptr llama_kv_cache::init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) {
    do {
        balloc.split_reset();

        std::vector<llama_ubatch> ubatches;
        while (true) {
            auto ubatch = n_stream == 1 ? balloc.split_simple(n_ubatch) : embd_all ? balloc.split_seq(n_ubatch) : balloc.split_equal(n_ubatch, true, 0);

            if (ubatch.n_tokens == 0) {
                break;
            }

            ubatches.push_back(std::move(ubatch)); // NOLINT
        }

        if (balloc.get_n_used() < balloc.get_n_tokens()) {
            // failed to find a suitable split
            break;
        }

        auto sinfos = prepare(ubatches);
        if (sinfos.empty()) {
            break;
        }

        return std::make_unique<llama_kv_cache_context>(
                this, std::move(sinfos), std::move(ubatches));
    } while (false);

    return std::make_unique<llama_kv_cache_context>(LLAMA_MEMORY_STATUS_FAILED_PREPARE);
}

llama_memory_context_ptr llama_kv_cache::init_full() {
    return std::make_unique<llama_kv_cache_context>(this);
}

llama_memory_context_ptr llama_kv_cache::init_update(llama_context * lctx, bool optimize) {
    GGML_UNUSED(optimize);

    bool do_shift = get_has_shift();

    return std::make_unique<llama_kv_cache_context>(this, lctx, do_shift, std::move(sc_info));
}

llama_kv_cache::slot_info_vec_t llama_kv_cache::prepare(const std::vector<llama_ubatch> & ubatches) {
    llama_kv_cache::slot_info_vec_t res;

    struct state_t {
        slot_info sinfo; // slot info for the ubatch

        std::vector<uint32_t> v_heads_old; // old positions of the heads, before placing the ubatch

        std::vector<llama_kv_cells> v_cells; // copy of the old cells, before placing the ubatch
    };

    // remember the old state of the cells so we can restore it in the end
    std::vector<state_t> states;

    bool success = true;

    for (const auto & ubatch : ubatches) {
        // only find a suitable slot for the ubatch. don't modify the cells yet
        const auto sinfo_new = find_slot(ubatch, false);
        if (sinfo_new.empty()) {
            success = false;
            break;
        }

        // remember the position that we found
        res.push_back(sinfo_new);

        // store the old state of the cells in the recovery stack
        {
            state_t state = { sinfo_new, v_heads, {} };

            for (uint32_t s = 0; s < sinfo_new.n_stream(); ++s) {
                auto & cells = v_cells[sinfo_new.strm[s]];

                state.v_cells.push_back(cells.cp(sinfo_new.idxs[s]));
            }

            states.push_back(std::move(state));
        }

        // now emplace the ubatch
        apply_ubatch(sinfo_new, ubatch);
    }

    GGML_ASSERT(!states.empty() || !success);

    // iterate backwards and restore the cells to their original state
    for (auto it = states.rbegin(); it != states.rend(); ++it) {
        const auto & sinfo = it->sinfo;

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            auto & cells = v_cells[sinfo.strm[s]];
            auto & head  = v_heads[sinfo.strm[s]];

            cells.set(sinfo.idxs[s], it->v_cells[s]);
            head = it->v_heads_old[s];
        }
    }

    if (!success) {
        return {};
    }

    return res;
}

bool llama_kv_cache::update(llama_context * lctx, bool do_shift, const stream_copy_info & sc_info) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return true;
    }

    bool updated = false;

    auto * sched = lctx->get_sched();

    if (!sc_info.empty()) {
        assert(n_stream > 1 && "stream copy should never happen with a single stream");

        llama_synchronize(lctx);

        const size_t n_copy = sc_info.ssrc.size();

        for (size_t i = 0; i < n_copy; ++i) {
            const auto ssrc = sc_info.ssrc[i];
            const auto sdst = sc_info.sdst[i];

            assert(ssrc < n_stream);
            assert(sdst < n_stream);

            LLAMA_LOG_DEBUG("%s: copying KV buffer: stream %d to stream %d\n", __func__, ssrc, sdst);

            assert(ssrc != sdst);

            for (uint32_t il = 0; il < layers.size(); ++il) {
                const auto & layer = layers[il];

                ggml_backend_tensor_copy(layer.k_stream[ssrc], layer.k_stream[sdst]);

                if (layer.v_stream[ssrc]) {
                    ggml_backend_tensor_copy(layer.v_stream[ssrc], layer.v_stream[sdst]);
                }
            }
        }
    }

    if (do_shift) {
        if (!get_can_shift()) {
            GGML_ABORT("The current KV cache / model configuration does not support K-shift");
        }

        LLAMA_LOG_DEBUG("%s: applying K-shift\n", __func__);

        // apply K-shift if needed
        if (hparams.rope_type != LLAMA_ROPE_TYPE_NONE &&
                std::any_of(layers.begin(), layers.end(), [&](const auto & layer) {
                    return hparams.has_rope(layer.il);
                })) {
            ggml_backend_sched_reset(sched);

            auto * res = lctx->get_gf_res_reserve();

            res->reset();

            auto * gf = build_graph_shift(res, lctx);
            if (!ggml_backend_sched_alloc_graph(sched, gf)) {
                LLAMA_LOG_ERROR("%s: failed to allocate compute graph for K-shift\n", __func__);
                return updated;
            }

            res->set_inputs(nullptr);

            if (lctx->graph_compute(gf, false) != GGML_STATUS_SUCCESS) {
                LLAMA_LOG_ERROR("%s: failed to compute K-shift\n", __func__);
                return updated;
            }

            updated = true;
        }

        for (uint32_t s = 0; s < n_stream; ++s) {
            auto & cells = v_cells[s];

            cells.reset_shift();
        }
    }

    return updated;
}

llama_kv_cache::slot_info llama_kv_cache::find_slot(const llama_ubatch & ubatch, bool cont) const {

    if (debug > 0) {
        for (uint32_t s = 0; s < ubatch.n_seqs_unq; ++s) {
            const auto seq_id = ubatch.seq_id_unq[s];
            const auto stream_id = seq_to_stream[seq_id];
            const auto & cells = v_cells[stream_id];
            const uint32_t head_cur = v_heads[stream_id];

            LLAMA_LOG_DEBUG("%s: stream[%d], n = %5d, used = %5d, head = %5d, size = %5d, n_swa = %5d\n",
                    __func__, stream_id, cells.used_max_p1(), cells.get_used(), head_cur, get_size(), n_swa);

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    if (cells.is_empty(i)) {
                        ss += '.';
                    } else {
                        assert(cells.seq_count(i) >= 1);

                        if (cells.seq_count(i) == 1) {
                            ss += std::to_string(cells.seq_get(i));
                        } else {
                            ss += 'M';
                        }
                    }
                    if (i%256 == 255) {
                        ss += " *";
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            if ((debug == 2 && n_swa > 0) || debug > 2) {
                std::string ss;
                for (uint32_t i = 0; i < cells.size(); ++i) {
                    std::string cur;
                    if (cells.is_empty(i)) {
                        cur = '.';
                    } else {
                        cur = std::to_string(cells.pos_get(i));
                    }
                    const int n = cur.size();
                    for (int j = 0; j < 5 - n; ++j) {
                        cur += ' ';
                    }
                    ss += cur;
                    if (i%256 == 255) {
                        ss += " *";
                    }
                    if (i%64 == 63) {
                        ss += '\n';
                    }
                }
                LLAMA_LOG_DEBUG("\n%s\n", ss.c_str());
            }

            for (int s = 0; s < LLAMA_MAX_SEQ; ++s) {
                if (cells.seq_pos_min(s) < 0) {
                    continue;
                }

                LLAMA_LOG_DEBUG("%s: stream[%d] min[%d] = %5d, max[%d] = %5d\n", __func__, stream_id, s, cells.seq_pos_min(s), s, cells.seq_pos_max(s));
            }
        }
    }

    uint32_t n_tokens = ubatch.n_tokens;
    uint32_t n_seqs   = 1;

    if (n_stream > 1) {
        GGML_ASSERT(n_tokens % ubatch.n_seqs_unq == 0);

        n_seqs   = ubatch.n_seqs_unq;
        n_tokens = n_tokens / n_seqs;
    }

    slot_info res = {
        /*.s0   =*/ LLAMA_MAX_SEQ,
        /*.s1   =*/ 0,
        /*.strm =*/ { },
        /*.idxs =*/ { },
    };

    res.resize(n_seqs);

    for (uint32_t s = 0; s < n_seqs; ++s) {
        const auto seq_id = ubatch.seq_id_unq[s];

        if (n_stream > 1) {
            GGML_ASSERT(ubatch.n_seq_id[s*n_tokens]    == 1);
            GGML_ASSERT(ubatch.seq_id  [s*n_tokens][0] == seq_id);
        }

        res.s0 = std::min<uint32_t>(res.s0, seq_to_stream[seq_id]);
        res.s1 = std::max<uint32_t>(res.s1, seq_to_stream[seq_id]);

        res.strm[s] = seq_to_stream[seq_id];
        res.idxs[s].reserve(n_tokens);

        const auto & cells = v_cells[seq_to_stream[seq_id]];

        uint32_t head_cur = v_heads[seq_to_stream[seq_id]];

        // if we have enough unused cells before the current head ->
        //   better to start searching from the beginning of the cache, hoping to fill it
        if (head_cur > cells.get_used() + 2*n_tokens) {
            head_cur = 0;
        }

        if (n_tokens > cells.size()) {
            LLAMA_LOG_ERROR("%s: n_tokens = %d > size = %u\n", __func__, n_tokens, cells.size());
            return { };
        }

        uint32_t n_tested = 0;

        // for continuous slots, we test that all tokens in the ubatch fit, starting from the current head
        // for non-continuous slots, we test the tokens one by one
        const uint32_t n_test = cont ? n_tokens : 1;

        while (true) {
            if (head_cur + n_test > cells.size()) {
                n_tested += cells.size() - head_cur;
                head_cur = 0;
                continue;
            }

            for (uint32_t i = 0; i < n_test; i++) {
                const auto idx = head_cur;

                head_cur++;
                n_tested++;

                //const llama_pos    pos    = ubatch.pos[i];
                //const llama_seq_id seq_id = ubatch.seq_id[i][0];

                // can we use this cell? either:
                //  - the cell is empty
                //  - the cell is occupied only by one sequence:
                //    - (disabled) mask causally, if the sequence is the same as the one we are inserting
                //    - mask SWA, using current max pos for that sequence in the cache
                //                always insert in the cell with minimum pos
                bool can_use = cells.is_empty(idx);

                if (!can_use && cells.seq_count(idx) == 1) {
                    const llama_pos pos_cell = cells.pos_get(idx);

                    // (disabled) causal mask
                    // note: it's better to purge any "future" tokens beforehand
                    //if (cells.seq_has(idx, seq_id)) {
                    //    can_use = pos_cell >= pos;
                    //}

                    if (!can_use) {
                        const llama_seq_id seq_id_cell = cells.seq_get(idx);

                        // SWA mask
                        if (llama_hparams::is_masked_swa(n_swa, swa_type, pos_cell, cells.seq_pos_max(seq_id_cell) + 1)) {
                            can_use = true;
                        }
                    }
                }

                if (can_use) {
                    res.idxs[s].push_back(idx);
                } else {
                    if (cont) {
                        break;
                    }
                }
            }

            if (res.idxs[s].size() == n_tokens) {
                break;
            }

            if (cont) {
                res.idxs[s].clear();
            }

            if (n_tested >= cells.size()) {
                //LLAMA_LOG_ERROR("%s: failed to find a slot for %d tokens\n", __func__, n_tokens);
                return { };
            }
        }

        // we didn't find a suitable slot - return empty result
        if (res.idxs[s].size() < n_tokens) {
            return { };
        }
    }

    assert(res.s1 >= res.s0);

    return res;
}

void llama_kv_cache::apply_ubatch(const slot_info & sinfo, const llama_ubatch & ubatch) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    // keep track of the max sequence position that we would overwrite with this ubatch
    // for non-SWA cache, this would be always empty
    llama_seq_id seq_pos_max_rm[LLAMA_MAX_SEQ];
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        seq_pos_max_rm[s] = -1;
    }

    assert(ubatch.n_tokens == sinfo.n_stream()*sinfo.size());

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        for (uint32_t ii = 0; ii < sinfo.size(); ++ii) {
            const uint32_t i = s*sinfo.size() + ii;

            auto & cells = v_cells[sinfo.strm[s]];

            const auto idx = sinfo.idxs[s][ii];

            if (!cells.is_empty(idx)) {
                assert(cells.seq_count(idx) == 1);

                const llama_seq_id seq_id = cells.seq_get(idx);
                const llama_pos    pos    = cells.pos_get(idx);

                seq_pos_max_rm[seq_id] = std::max(seq_pos_max_rm[seq_id], pos);

                cells.rm(idx);
            }

            cells.pos_set(idx, ubatch.pos[i]);

            if (ubatch.is_pos_2d() || ubatch.token || hparams.ple_n_heads > 0) {
                llama_kv_cell_ext ext;

                if (ubatch.is_pos_2d()) {
                    ext.x = ubatch.pos[i + ubatch.n_tokens*2];
                    ext.y = ubatch.pos[i + ubatch.n_tokens];
                }

                const bool is_embd = !ubatch.token || (ubatch.is_mixed() && ubatch.type[i]);

                if (!is_embd) {
                    ext.tok = ubatch.token[i];
                } else if (hparams.ple_n_heads > 0) {
                    // embd batch (multimodal input) has no token ids, need to pad it with the correct ID for PLE layers
                    // TODO @ngxson : check if we can do the same as gemma 3n / gemma 4
                    ext.tok = hparams.ple_embd_token;
                }

                cells.ext_set(idx, ext);
            }

            for (int32_t s = 0; s < ubatch.n_seq_id[i]; s++) {
                cells.seq_add(idx, ubatch.seq_id[i][s]);
            }
        }
    }

    // note: we want to preserve the invariant that all positions between [pos_min, pos_max] for each sequence
    //       will be present in the cache. so we have to purge any position which is less than those we would overwrite
    //       ref: https://github.com/ggml-org/llama.cpp/pull/13746#issuecomment-2916057092
    for (uint32_t s = 0; s < LLAMA_MAX_SEQ; ++s) {
        if (seq_pos_max_rm[s] == -1) {
            continue;
        }

        GGML_ASSERT(s < seq_to_stream.size());

        auto & cells = v_cells[seq_to_stream[s]];

        if (cells.seq_pos_min(s) <= seq_pos_max_rm[s]) {
            LLAMA_LOG_DEBUG("%s: purging positions [%d, %d] of sequence %d from KV cache\n",
                    __func__, cells.seq_pos_min(s), seq_pos_max_rm[s], s);

            seq_rm(s, cells.seq_pos_min(s), seq_pos_max_rm[s] + 1);
        }
    }

    // move the head at the end of the slot
    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        auto & head = v_heads[sinfo.strm[s]];

        head = sinfo.idxs[s].back() + 1;
    }
}

bool llama_kv_cache::get_can_shift() const {
    // Step35 uses per-layer RoPE dims; K-shift assumes a single global n_rot.
    if (model.arch == LLM_ARCH_STEP35) {
        return false;
    }
    if (hparams.n_pos_per_embd() > 1) {
        return false;
    }
    return true;
}

uint32_t llama_kv_cache::get_size() const {
    const auto & cells = v_cells[seq_to_stream[0]];

    return cells.size();
}

uint32_t llama_kv_cache::get_n_seq_max() const {
    return n_seq_max;
}

uint32_t llama_kv_cache::get_n_stream() const {
    return n_stream;
}

bool llama_kv_cache::get_has_shift() const {
    bool result = false;

    for (uint32_t s = 0; s < n_stream; ++s) {
        result |= v_cells[s].get_has_shift();
    }

    return result;
}

ggml_type llama_kv_cache::type_k() const {
    return layers[0].k->type;
}

ggml_type llama_kv_cache::type_v() const {
    return layers[0].v->type;
}

std::vector<uint32_t> llama_kv_cache::get_layer_ids() const {
    std::vector<uint32_t> res;
    res.reserve(layers.size());

    for (const auto & layer : layers) {
        res.push_back(layer.il);
    }

    return res;
}

ggml_tensor * llama_kv_cache::get_k_storage(int32_t il) const {
    const int32_t ikv = map_layer_ids.at(il);

    return layers[ikv].k;
}

const llama_kv_cells & llama_kv_cache::get_cells(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return v_cells[seq_to_stream[seq_id]];
}

uint32_t llama_kv_cache::get_stream(llama_seq_id seq_id) const {
    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    return seq_to_stream[seq_id];
}

uint32_t llama_kv_cache::get_n_kv(const slot_info & sinfo) const {
    uint32_t result = 0;

    // pad the n_kv value so that the graph remains constant across batches and can be reused
    // note: this also helps some backends with performance (f.ex https://github.com/ggml-org/llama.cpp/pull/16812#issuecomment-3455112220)
    const uint32_t n_pad = 256;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const auto & cells = v_cells[sinfo.strm[s]];

        result = std::max(std::min(cells.size(), std::max(n_pad, GGML_PAD(cells.used_max_p1(), n_pad))), result);
    }

    return result;
}

uint32_t llama_kv_cache::get_n_kv_slices(const llama_ubatch & ubatch) {
    if (ubatch.n_seqs_unq == 1) {
        return 1;
    }

    // each sequence set of an equal split is a single sequence
    if (ubatch.equal_seqs() && ubatch.n_seqs == ubatch.n_seqs_unq) {
        return ubatch.n_seqs;
    }

    // runs of equal length with a single sequence each, f.ex. one token per sequence or the drafts of several slots
    // there are n_seqs_unq runs, so each run has a different sequence
    if (ubatch.n_tokens % ubatch.n_seqs_unq == 0) {
        const uint32_t n_tps = ubatch.n_tokens/ubatch.n_seqs_unq;

        bool is_runs = true;
        for (uint32_t i = 0; i < ubatch.n_tokens && is_runs; ++i) {
            is_runs = ubatch.n_seq_id[i] == 1 && ubatch.seq_id[i][0] == ubatch.seq_id[i - i%n_tps][0];
        }

        if (is_runs) {
            return ubatch.n_seqs_unq;
        }
    }

    // cannot split into per-sequence slices - a single slice over the cells of all the sequences of the ubatch
    return 1;
}

// per slice: the sequences whose cells form the list of the slice and the min position of the cells that are not masked by the SWA
static std::vector<llama_kv_rows_slice> get_kv_rows_slices(const llama_ubatch & ubatch, uint32_t n_slices, uint32_t n_swa, llama_swa_type swa_type) {
    std::vector<llama_kv_rows_slice> res(n_slices);

    if (n_slices == 1) {
        res[0].seq_ids.assign(ubatch.seq_id_unq, ubatch.seq_id_unq + ubatch.n_seqs_unq);
    } else {
        const uint32_t n_tps = ubatch.n_tokens/n_slices;

        for (uint32_t s = 0; s < n_slices; ++s) {
            res[s].seq_ids = { ubatch.seq_id[s*n_tps][0] };
        }
    }

    // the cells below these positions are masked by the SWA for all tokens of the slice
    // only for SWA types that mask more cells as the token position grows
    if (n_swa == 0 || (swa_type != LLAMA_SWA_TYPE_STANDARD && swa_type != LLAMA_SWA_TYPE_CHUNKED)) {
        return res;
    }

    const uint32_t n_tps = ubatch.n_tokens/n_slices;

    for (uint32_t s = 0; s < n_slices; ++s) {
        llama_pos p = ubatch.pos[s*n_tps];
        for (uint32_t i = 1; i < n_tps; ++i) {
            p = std::min(p, ubatch.pos[s*n_tps + i]);
        }

        res[s].p_min = swa_type == LLAMA_SWA_TYPE_STANDARD ? p - (llama_pos) n_swa + 1 : (p/(llama_pos) n_swa)*(llama_pos) n_swa;
    }

    return res;
}

uint32_t llama_kv_cache::get_n_kv_rows(const llama_ubatch & ubatch) const {
    if (n_stream != 1) {
        return 0;
    }

    const uint32_t n_slices = get_n_kv_slices(ubatch);

    const auto & cells = v_cells[0];

    const uint32_t n_pad_cur = 256;

    uint32_t n_max = 0;

    const auto slices = get_kv_rows_slices(ubatch, n_slices, n_swa, swa_type);

    for (uint32_t s = 0; s < n_slices; ++s) {
        // a cell shared by several sequences of the slice is counted once per sequence, an upper bound is enough
        uint32_t n = 0;
        for (const llama_seq_id seq_id : slices[s].seq_ids) {
            n += slices[s].p_min < 0 ? cells.seq_n_cells(seq_id) : cells.seq_n_cells(seq_id, slices[s].p_min);
        }

        n_max = std::max(n_max, std::min(n, cells.used_max_p1()));
    }

    // pad like n_kv so that the graph can be reused
    // never 0, it means that kv_rows are not used (f.ex. the sequences have no cells yet in a cache that shares the cells of another one)
    return std::min(std::max(n_pad_cur, GGML_PAD(n_max, n_pad_cur)), get_size());
}

ggml_tensor * llama_kv_cache::get_k(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * k = layers[ikv].k;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_k_gqa = k->ne[0];

    assert(n_embd_k_gqa == hparams.n_embd_k_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    return ggml_view_4d(ctx, k,
            hparams.n_embd_head_k(il), hparams.n_head_kv(il), n_kv, ns,
            ggml_row_size(k->type, hparams.n_embd_head_k(il)),
            ggml_row_size(k->type, n_embd_k_gqa),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size),
            ggml_row_size(k->type, n_embd_k_gqa*kv_size)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::get_v(ggml_context * ctx, int32_t il, uint32_t n_kv, const slot_info & sinfo) const {
    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const uint64_t kv_size      = get_size();
    const uint64_t n_embd_v_gqa = v->ne[0];

    // [TAG_V_CACHE_VARIABLE]
    assert(n_embd_v_gqa >= hparams.n_embd_v_gqa(il));

    const uint32_t ns = sinfo.s1 - sinfo.s0 + 1;

    if (!v_trans) {
        // note: v->nb[1] <= v->nb[2]
        return ggml_view_4d(ctx, v,
                hparams.n_embd_head_v(il), hparams.n_head_kv(il), n_kv, ns,
                ggml_row_size(v->type, hparams.n_embd_head_v(il)),          // v->nb[1]
                ggml_row_size(v->type, n_embd_v_gqa),                   // v->nb[2]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size),           // v->nb[3]
                ggml_row_size(v->type, n_embd_v_gqa*kv_size)*sinfo.s0);
    }

    // note: v->nb[1] > v->nb[2]
    return ggml_view_4d(ctx, v,
            n_kv, hparams.n_head_kv(il), hparams.n_embd_head_v(il), ns,
            ggml_row_size(v->type, kv_size*hparams.n_embd_head_v(il)),  // v->nb[1]
            ggml_row_size(v->type, kv_size),                        // v->nb[2]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa),           // v->nb[3]
            ggml_row_size(v->type, kv_size*n_embd_v_gqa)*sinfo.s0);
}

ggml_tensor * llama_kv_cache::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    ggml_tensor * k = layers[ikv].k;

    const int64_t n_embd_head = k_cur->ne[0];
    const int64_t n_head      = k_cur->ne[1];
    const int64_t n_tokens    = k_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    // TODO: add ggml helper function for this?
    GGML_ASSERT(ggml_row_size(k_cur->type, n_embd_head) == k_cur->nb[1]);

    k_cur = ggml_view_2d(ctx, k_cur, n_embd_gqa, n_tokens, k_cur->nb[2], 0);

    const int64_t n_stream = k->ne[2];

    if (n_stream > 1) {
        const int64_t kv_size = get_size();

        assert(n_embd_gqa == k->ne[0]);
        assert(kv_size    == k->ne[1]);

        // merge the buffer across all streams because the idxs are global
        k = ggml_reshape_2d(ctx, k, n_embd_gqa, kv_size*n_stream);
    }

    // store the current K values into the cache
    return ggml_set_rows(ctx, k, k_cur, k_idxs);
}

ggml_tensor * llama_kv_cache::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il, const slot_info & sinfo) const {
    GGML_UNUSED(sinfo);

    const int32_t ikv = map_layer_ids.at(il);

    auto * v = layers[ikv].v;

    const int64_t n_embd_head = v_cur->ne[0];
    const int64_t n_head      = v_cur->ne[1];
    const int64_t n_tokens    = v_cur->ne[2];

    const int64_t n_embd_gqa = n_embd_head*n_head;

    // we can merge dims 0 and 1
    GGML_ASSERT(ggml_row_size(v_cur->type, n_embd_head) == v_cur->nb[1]);

    const int64_t n_stream = v->ne[2];

    // take this branch when FA is enabled (the V cache is not transposed)
    if (!v_trans) {
        v_cur = ggml_view_2d(ctx, v_cur, n_embd_gqa, n_tokens, v_cur->nb[2], 0);

        if (n_stream > 1) {
            const int64_t kv_size = get_size();

            assert(n_embd_gqa == v->ne[0]);
            assert(kv_size    == v->ne[1]);

            // merge the buffer across all streams because the idxs are global
            v = ggml_reshape_2d(ctx, v, n_embd_gqa, kv_size*n_stream);
        }

        return ggml_set_rows(ctx, v, v_cur, v_idxs);
    }

    if (ggml_row_size(v_cur->type, n_embd_gqa) == v_cur->nb[2]) {
        // we can merge dims 0, 1 and 2
        v_cur = ggml_reshape_2d(ctx, v_cur, n_embd_gqa, n_tokens);
    } else {
        // otherwise -> make a copy to get contiguous data
        v_cur = ggml_cont_2d   (ctx, v_cur, n_embd_gqa, n_tokens);
    }

    // [TAG_V_CACHE_VARIABLE]
    if (n_embd_gqa < v->ne[0]) {
        v_cur = ggml_pad(ctx, v_cur, v->ne[0] - n_embd_gqa, 0, 0, 0);
    }

    // in this branch the v_idxs are constructed in such a way that each row is a single head element
    ggml_tensor * v_view = ggml_reshape_2d(ctx, v, 1, ggml_nelements(v));

    v_cur = ggml_reshape_2d(ctx, v_cur, 1, ggml_nelements(v_cur));

    return ggml_set_rows(ctx, v_view, v_cur, v_idxs);
}

ggml_tensor * llama_kv_cache::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * k_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);

    ggml_set_input(k_idxs);
    ggml_set_name(k_idxs, "attn_inp_k_idxs");

    return k_idxs;
}

ggml_tensor * llama_kv_cache::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    ggml_tensor * v_idxs;

    if (!v_trans) {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens);
    } else {
        v_idxs = ggml_new_tensor_1d(ctx, GGML_TYPE_I64, n_tokens*hparams.n_embd_v_gqa_max());
    }

    ggml_set_input(v_idxs);
    ggml_set_name(v_idxs, "attn_inp_v_idxs");

    return v_idxs;
}

std::vector<ggml_tensor *> llama_kv_cache::get_k_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].k_rot;
    }
    return res;
}

std::vector<ggml_tensor *> llama_kv_cache::get_v_rot() const {
    std::vector<ggml_tensor *> res(hparams.n_layer_all, nullptr);
    for (const auto & [il, idx] : map_layer_ids) {
        res[il] = layers[idx].v_rot;
    }
    return res;
}

void llama_kv_cache::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
        const int64_t offs = sinfo.strm[s]*get_size();

        for (uint32_t i = 0; i < sinfo.size(); ++i) {
            data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
        }
    }
}

void llama_kv_cache::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch, const slot_info & sinfo) const {
    const uint32_t n_tokens = ubatch->n_tokens;
    GGML_ASSERT(n_tokens == (int64_t) sinfo.size()*sinfo.n_stream());

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    int64_t * data = (int64_t *) dst->data;

    if (!v_trans) {
        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*get_size();

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                data[s*sinfo.size() + i] = offs + sinfo.idxs[s][i];
            }
        }
    } else {
        // note: the V cache is transposed when not using flash attention
        const int64_t kv_size = get_size();

        const int64_t n_embd_v_gqa = hparams.n_embd_v_gqa_max();

        for (uint32_t s = 0; s < sinfo.n_stream(); ++s) {
            const int64_t offs = sinfo.strm[s]*kv_size*n_embd_v_gqa;

            for (uint32_t i = 0; i < sinfo.size(); ++i) {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    data[s*sinfo.size()*n_embd_v_gqa + i*n_embd_v_gqa + j] = offs + j*kv_size + sinfo.idxs[s][i];
                }
            }
        }
    }
}

void llama_kv_cache::set_input_k_shift(ggml_tensor * dst) const {
    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

    int32_t * data = (int32_t *) dst->data;

    for (uint32_t s = 0; s < n_stream; ++s) {
        const auto & cells = v_cells[s];

        for (uint32_t i = 0; i < cells.size(); ++i) {
            data[s*cells.size() + i] = cells.is_empty(i) ? 0 : cells.get_shift(i);
        }
    }
}

struct args_set_input_attn_mask {
    const llama_hparams & hparams;
    const llama_ubatch  * ubatch;

    const std::vector<llama_kv_cells> & v_cells;
    const std::vector<uint32_t>       & seq_to_stream;

    uint32_t       n_swa;
    llama_swa_type swa_type;

    int64_t n_kv;
    int64_t n_stream;
    int64_t n_tps;

    // cell of each mask column per stream, nullptr if the columns are the cells
    const int32_t * rows;

    // every token of a sequence reuses the mask row of the first one (dspark draft blocks)
    bool block_uniform;
};

template<typename T, bool causal, bool swa, bool is_2d, bool alibi>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
  //const auto & hparams = args.hparams;
    const auto & ubatch  = args.ubatch;

    const auto & v_cells       = args.v_cells;
    const auto & seq_to_stream = args.seq_to_stream;

    const uint32_t       n_swa    = args.n_swa;
    const llama_swa_type swa_type = args.swa_type;

    const int64_t n_kv     = args.n_kv;
    const int64_t n_stream = args.n_stream;
    const int64_t n_tps    = args.n_tps;

    const int32_t * rows_all = args.rows;

    const T mask_keep = llama_cast<T>(0.0f);
    const T mask_drop = llama_cast<T>(-INFINITY);

    // the min position in the batch for each sequence
    llama_pos seq_pos_min[LLAMA_MAX_SEQ];
    std::fill(seq_pos_min, seq_pos_min + LLAMA_MAX_SEQ, INT32_MAX);

    // first token of each sequence, used when the mask rows are shared within a sequence
    uint32_t seq_first[LLAMA_MAX_SEQ];
    std::fill(seq_first, seq_first + LLAMA_MAX_SEQ, ubatch->n_tokens);

    for (uint32_t i = 0; i < ubatch->n_tokens; ++i) {
        const llama_seq_id seq_id = ubatch->seq_id[i][0];

        seq_pos_min[seq_id] = std::min(seq_pos_min[seq_id], ubatch->pos[i]);
        seq_first[seq_id]   = std::min(seq_first[seq_id],   i);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        // bookkeeping of the KQ mask cells that could change for other tokens of the same sequence
        std::unordered_map<llama_seq_id, uint32_t>              seq_srct;
        std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idxs;

        const int32_t * rows = rows_all ? rows_all + s*n_kv : nullptr;

        for (uint32_t ii = 0; ii < n_tps; ++ii) {
            const uint32_t i = s*n_tps + ii;

            const llama_seq_id seq_id = ubatch->seq_id[i][0];

            const auto & cells = v_cells.at(seq_to_stream[seq_id]);

            // shared mask rows: every query of the sequence uses the row of its first token
            const uint32_t iq = args.block_uniform ? seq_first[seq_id] : i;

                  llama_pos p0 = -1;
            const llama_pos p1 = ubatch->pos[iq];

            // for M-RoPE
            const llama_pos p1_x = is_2d ? ubatch->pos[iq + ubatch->n_tokens*2] : 0;
            const llama_pos p1_y = is_2d ? ubatch->pos[iq + ubatch->n_tokens]   : 0;

            const uint64_t idst = n_kv*i;

            // for tokens of the same sequence, the mask is mostly the same, so we can reuse it
            // the only cells that could change are the ones that are with similar positions as the
            //   ones in the batch (i.e. due to causal masking, SWA, etc.)
            // keep track of those cells and shortcut the loop to save time
            // note: this optimization is not compatible with Alibi position encoding
            // ref:  https://github.com/ggml-org/llama.cpp/pull/18842
            bool prev = false;

            auto & idxs = seq_idxs[seq_id];

            if (!alibi) {
                if (seq_srct.find(seq_id) != seq_srct.end()) {
                    const uint32_t srct = seq_srct[seq_id];

                    const uint64_t idst_prev = n_kv*srct;

                    std::copy(data + idst_prev, data + idst_prev + n_kv, data + idst);

                    prev = true;
                } else {
                    idxs.clear();
                    idxs.reserve(ubatch->n_tokens + n_swa + 32);

                    seq_srct[seq_id] = i;
                }
            }

            for (uint32_t jj = 0; jj < n_kv; ++jj) {
                // column of the mask
                uint32_t c = jj;

                // we have an exiting mask for this sequence -> update just seq_idxs
                if (!alibi) {
                    if (prev) {
                        if (jj >= idxs.size()) {
                            break;
                        }

                        c = idxs[jj];
                    }
                }

                // cell of the column, negative for padding
                const int32_t j = rows ? rows[c] : (int32_t) c;

                if (j < 0 || cells.is_empty(j)) {
                    goto skip;
                }

                // mask the token if not the same sequence
                if (!cells.seq_has(j, seq_id)) {
                    goto skip;
                }

                p0 = cells.pos_get(j);

                if (!alibi) {
                    if (!prev) {
                        // record all cells for which: p0 >= seq_pos_min[seq_id] - n_swa - 32
                        if (p0 + (int32_t) (n_swa + 32) >= seq_pos_min[seq_id]) {
                            idxs.push_back(c);
                        }
                    }
                }

                if (causal) {
                    // mask future tokens
                    if (p0 > p1) {
                        goto skip;
                    }

                    // M-RoPE causal mask
                    if (is_2d) {
                        if (p0 == p1) {
                            const auto & p0_ext = cells.ext_get(j);

                            if (p0_ext.is_2d_gt(p1_x, p1_y)) {
                                goto skip;
                            }
                        }
                    }
                }

                // apply SWA if any
                if (swa) {
                    // see llama_non_causal_type
                    const bool in_span = !causal && args.hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_FULL && p0 >= seq_pos_min[seq_id];
                    if (!in_span && llama_hparams::is_masked_swa(n_swa, swa_type, p0, p1)) {
                        goto skip;
                    }
                }

                if (alibi) {
                    data[idst + c] = llama_cast<T>(static_cast<float>(-std::abs(p0 - p1)));
                } else {
                    data[idst + c] = mask_keep;
                }

                continue;
skip:
                data[idst + c] = mask_drop;
            }
        }
    }
}

template<typename T, bool causal, bool swa, bool is_2d>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool alibi = args.hparams.use_alibi;
    if (alibi) {
        set_input_attn_mask_impl<T, causal, swa, is_2d, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, is_2d, false>(args, data);
    }
}

template<typename T, bool causal, bool swa>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool is_2d = args.ubatch->is_pos_2d();
    if (is_2d) {
        set_input_attn_mask_impl<T, causal, swa, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, swa, false>(args, data);
    }
}

template<typename T, bool causal>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data) {
    const bool swa = args.swa_type != LLAMA_SWA_TYPE_NONE;
    if (swa) {
        set_input_attn_mask_impl<T, causal, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, causal, false>(args, data);
    }
}

template<typename T>
static void set_input_attn_mask_impl(const args_set_input_attn_mask & args, T * data, bool causal_attn) {
    if (causal_attn) {
        set_input_attn_mask_impl<T, true> (args, data);
    } else {
        set_input_attn_mask_impl<T, false>(args, data);
    }
}

void llama_kv_cache::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    // fill the cell rows of each slice
    if (attn_mask.rows && attn_mask.rows->buffer) {
        GGML_ASSERT(ggml_backend_buffer_is_host(attn_mask.rows->buffer));
        GGML_ASSERT(n_stream == 1);

        const int64_t n_rows   = attn_mask.rows->ne[0];
        const int64_t n_slices = attn_mask.rows->ne[1];

        const auto & cells = v_cells[0];
        int32_t * data = (int32_t *) attn_mask.rows->data;

        cells.get_seq_cells(get_kv_rows_slices(*ubatch, n_slices, n_swa, swa_type), data, n_rows);
    }

    // the mask is left unallocated when the graph only stores K/V without attending
    if (attn_mask.raw && attn_mask.raw->buffer) {
        ggml_tensor * dst = attn_mask.raw;
        const int32_t * rows = attn_mask.rows && attn_mask.rows->buffer ? (const int32_t *) attn_mask.rows->data : nullptr;

        const uint32_t n_tokens = ubatch->n_tokens;

        const int64_t n_kv     = dst->ne[0];
        const int64_t n_stream = dst->ne[3]; // num streams in the current ubatch

        GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));

        if (rows) {
            GGML_ASSERT(attn_mask.rows->ne[0] == n_kv && attn_mask.rows->ne[1] == n_stream);
        }

        GGML_ASSERT(n_tokens%n_stream == 0);

        // n_tps == n_tokens_per_stream
        const int64_t n_tps = n_tokens/n_stream;

        // see llama_non_causal_type
        // only the SWA cache (or the SWA layers of a single cache) become non-causal
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_SWA_ONLY) {
            causal_attn = swa_type == LLAMA_SWA_TYPE_NONE;
        }
        if (!causal_attn && hparams.non_causal_type == LLAMA_NON_CAUSAL_TYPE_DENSE_ONLY) {
            causal_attn = swa_type != LLAMA_SWA_TYPE_NONE;
        }

        //const int64_t t_start = ggml_time_us();

        const args_set_input_attn_mask args = {
            /*.hparams          =*/ hparams,
            /*.ubatch           =*/ ubatch,
            /*.v_cells          =*/ v_cells,
            /*.seq_to_stream    =*/ seq_to_stream,
            /*.n_swa            =*/ n_swa,
            /*.swa_type         =*/ swa_type,
            /*.n_kv             =*/ n_kv,
            /*.n_stream         =*/ n_stream,
            /*.n_tps            =*/ n_tps,
            /*.rows             =*/ rows,
            /*.block_uniform    =*/ attn_mask.block_uniform,
        };

        if (dst->type == GGML_TYPE_F16) {
            set_input_attn_mask_impl<ggml_fp16_t>(args, (ggml_fp16_t *) dst->data, causal_attn);
        } else {
            set_input_attn_mask_impl<float>(args, (float *) dst->data, causal_attn);
        }

        //const int64_t t_end = ggml_time_us();

        //LLAMA_LOG_ERROR("%s: kq mask time: %0.3f ms\n", __func__, (t_end - t_start)/1000.0);
    }
}

void llama_kv_cache::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    const int64_t n_tokens = ubatch->n_tokens;

    GGML_ASSERT(n_stream == 1 && "TODO: support multiple streams");
    const auto & cells = v_cells[0];

    GGML_ASSERT(ggml_backend_buffer_is_host(dst->buffer));
    GGML_ASSERT(!ubatch->equal_seqs()); // TODO: use ubatch->n_seqs instead of failing

    int32_t * data = (int32_t *) dst->data;

    const int32_t n_kv = dst->ne[0];

    for (int h = 0; h < 1; ++h) {
        for (int i = 0; i < n_tokens; ++i) {
            for (int j = 0; j < n_kv; ++j) {
                // the position when the cells is empty is irrelevant - it will be masked out later in the attention
                const llama_pos p0 = cells.is_empty(j) ? -1 : cells.pos_get(j);

                data[h*(n_kv*n_tokens) + i*n_kv + j] = llama_relative_position_bucket(p0, ubatch->pos[i], hparams.n_rel_attn_bkts, false);
            }
        }
    }
}

bool llama_kv_cache::has_cell_ext() const {
    // M-RoPE needs the 2D position, the PLE / Engram n-gram hashes need the token id
    return hparams.n_pos_per_embd() > 1 || hparams.ple_n_heads > 0;
}

void llama_kv_cache::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    const uint32_t n_tokens = ubatch.n_tokens;

    res.clear();
    res.resize(n_tokens*n, LLAMA_TOKEN_NULL);

    if (n == 0) {
        return;
    }

    // note: apply_ubatch() has already stored the current ubatch, so the cells cover the tokens
    //       of this very ubatch as well, which is what we want
    // the nearest cell at or before a position also resolves M-RoPE gaps, where multiple tokens
    // share the same temporal pos

    // an embd (multimodal) ubatch can repeat one position for a whole image, so positions
    // do not encode the token order; resolve its predecessors by ubatch order instead
    // same for a mixed ubatch
    const bool by_order = !ubatch.token || ubatch.is_mixed();

    std::vector<uint32_t> ord; // index among the ubatch tokens of the same seq
    std::unordered_map<llama_seq_id, std::vector<uint32_t>> seq_idx;

    if (by_order) {
        ord.resize(n_tokens);
        for (uint32_t i = 0; i < n_tokens; ++i) {
            auto & v = seq_idx[ubatch.seq_id[i][0]];
            ord[i] = v.size();
            v.push_back(i);
        }
    }

    for (uint32_t i = 0; i < n_tokens; ++i) {
        // TODO: a token that belongs to more than one sequence has an ambiguous history.
        //       the n-gram architectures have to reject such batches
        const llama_seq_id seq_id = ubatch.seq_id[i][0];

        for (uint32_t j = 0; j < n; ++j) {
            const llama_pos d = (llama_pos) (n - j);

            llama_pos p;
            if (by_order) {
                const auto & v = seq_idx[seq_id];
                const int64_t k = (int64_t) ord[i] - d;
                // k >= 0: an earlier token of this very ubatch; k < 0: before the chunk
                p = k >= 0 ? ubatch.pos[v[k]] : ubatch.pos[v[0]] + (llama_pos) k;
            } else {
                p = ubatch.pos[i] - d;
            }

            if (p < 0) {
                continue;
            }

            res[i*n + j] = v_cells[seq_to_stream[seq_id]].seq_pos_tok_le(seq_id, p);
        }
    }
}

size_t llama_kv_cache::total_size() const {
    size_t size = 0;

    for (const auto & [_, buf] : ctxs_bufs) {
        size += buf ? kv_buffer_in_use(buf.get()) : 0;
    }

    return size;
}

size_t llama_kv_cache::size_k_bytes() const {
    size_t size_k_bytes = 0;

    for (const auto & layer : layers) {
        size_k_bytes += ggml_nbytes(layer.k);
    }

    return size_k_bytes;
}

size_t llama_kv_cache::size_v_bytes() const {
    size_t size_v_bytes = 0;

    for (const auto & layer : layers) {
        size_v_bytes += layer.v ? ggml_nbytes(layer.v) : 0;
    }

    return size_v_bytes;
}

ggml_tensor * llama_kv_cache::build_rope_shift(
        const llama_cparams & cparams,
               ggml_context * ctx,
                ggml_tensor * k,
                ggml_tensor * shift,
                ggml_tensor * rot,
                   uint32_t   il) const {
    const llama_rope_params rp = is_indexer ? model.get_rope_params_indexer(cparams, il) : model.get_rope_params(cparams, il);

    const auto rope_type = rp.type == LLAMA_ROPE_TYPE_MROPE || rp.type == LLAMA_ROPE_TYPE_IMROPE
                                // @ngxson : this is a workaround
                                // for M-RoPE, we want to rotate the whole vector when doing KV shift
                                // a normal RoPE should work, we just need to use the correct ordering
                                // ref: https://github.com/ggml-org/llama.cpp/pull/13870
                                ? LLAMA_ROPE_TYPE_NEOX
                                : rp.type;

    const int64_t n_head_kv     = hparams.n_head_kv(il);
    const int64_t n_embd_k_gqa  = hparams.n_embd_k_gqa(il);
    const int64_t n_embd_head_k = hparams.n_embd_head_k(il);
    const int64_t n_cells       = ggml_nelements(k)/n_embd_k_gqa;

    if (!ggml_is_quantized(k->type) && !rot && !rp.k_norm) {
        // we rotate only the n_rot dimensions
        ggml_tensor * k_rope =
            ggml_view_3d(ctx, k,
                rp.n_rot, n_head_kv, n_cells,
                ggml_row_size(k->type, n_embd_head_k),
                ggml_row_size(k->type, n_embd_k_gqa),
                ggml_row_size(k->type, rp.n_offs));

        return ggml_rope_ext_inplace(ctx, k_rope,
                shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
                rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    }

    // convert to f32 -> RoPE -> convert back, on whole rows as a head is not always a multiple of the block size
    ggml_tensor * tmp = ggml_reshape_3d(ctx, ggml_cast(ctx, k, GGML_TYPE_F32), n_embd_head_k, n_head_kv, n_cells);

    // rotate back
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    // the RMS norm commutes with RoPE, but the weight does not
    if (rp.k_norm) {
        tmp = ggml_div(ctx, tmp, rp.k_norm);
    }

    tmp = ggml_rope_ext(ctx, tmp,
            shift, rp.factors, rp.n_rot, rope_type, rp.n_ctx_orig, rp.freq_base, rp.freq_scale,
            rp.ext_factor, rp.attn_factor, rp.beta_fast, rp.beta_slow);
    if (rp.n_offs > 0) {
        tmp = ggml_rope_set_offset(tmp, rp.n_offs);
    }

    if (rp.k_norm) {
        tmp = ggml_mul(ctx, tmp, rp.k_norm);
    }

    // rotate fwd
    if (rot) {
        tmp = llama_mul_mat_hadamard(ctx, tmp, rot);
    }

    return ggml_cpy(ctx, tmp, k);
}

class llm_graph_input_k_shift : public llm_graph_input_i {
public:
    llm_graph_input_k_shift(const llama_kv_cache * kv_self) : kv_self(kv_self) {}
    virtual ~llm_graph_input_k_shift() = default;

    void set_input(const llama_ubatch * ubatch) override;

    ggml_tensor * k_shift; // I32 [kv_size*n_stream]

    const llama_kv_cache * kv_self;
};

void llm_graph_input_k_shift::set_input(const llama_ubatch * ubatch) {
    GGML_UNUSED(ubatch);

    if (k_shift && k_shift->buffer) {
        kv_self->set_input_k_shift(k_shift);
    }
}

ggml_cgraph * llama_kv_cache::build_graph_shift(llm_graph_result * res, llama_context * lctx) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    GGML_ASSERT(!other);

    auto * ctx = res->get_ctx();
    auto * gf  = res->get_gf();

    auto inp = std::make_unique<llm_graph_input_k_shift>(this);

    inp->k_shift = ggml_new_tensor_1d(ctx, GGML_TYPE_I32, (int64_t) get_size()*n_stream);
    ggml_set_input(inp->k_shift);

    const auto & cparams = lctx->get_cparams();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        if (!hparams.has_rope(il)) {
            continue;
        }

        ggml_tensor * cur = build_rope_shift(cparams, ctx, layer.k, inp->k_shift, layer.k_rot, il);

        ggml_build_forward_expand(gf, cur);
    }

    res->add_input(std::move(inp));

    return gf;
}

void llama_kv_cache::state_write(llama_io_write_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) const {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    io.write(&n_stream, sizeof(n_stream));

    for (uint32_t s = 0; s < n_stream; ++s) {
        cell_ranges_t cr { s, {} };

        uint32_t cell_count = 0;

        const auto & cells = v_cells[s];

        // Count the number of cells with the specified seq_id
        // Find all the ranges of cells with this seq id (or all, when -1)
        uint32_t cell_range_begin = cells.size();

        for (uint32_t i = 0; i < cells.size(); ++i) {
            bool add_cell = true;

            add_cell = add_cell && !cells.is_empty(i);
            add_cell = add_cell && (seq_id == -1 || cells.seq_has(i, seq_id));

            // check the cell is not SWA-masked
            if (add_cell && seq_id != -1) {
                const bool is_masked = llama_hparams::is_masked_swa(n_swa, swa_type, cells.pos_get(i), cells.seq_pos_max(seq_id));

                add_cell = !is_masked;
            }

            if (add_cell) {
                ++cell_count;
                if (cell_range_begin == cells.size()) {
                    cell_range_begin = i;
                }
            } else {
                if (cell_range_begin != cells.size()) {
                    cr.data.emplace_back(cell_range_begin, i);
                    cell_range_begin = cells.size();
                }
            }
        }

        if (cell_range_begin != cells.size()) {
            cr.data.emplace_back(cell_range_begin, cells.size());
        }

        // DEBUG CHECK: Sum of cell counts in ranges should equal the total cell count
        uint32_t cell_count_check = 0;
        for (const auto & range : cr.data) {
            cell_count_check += range.second - range.first;
        }
        GGML_ASSERT(cell_count == cell_count_check);

        io.write(&cell_count, sizeof(cell_count));

        // skip empty streams
        if (cell_count == 0) {
            continue;
        }

        state_write_meta(io, cr, seq_id);
        state_write_data(io, cr);
    }
}

void llama_kv_cache::state_read(llama_io_read_i & io, llama_seq_id seq_id, llama_state_seq_flags flags) {
    state_read_sinfo(io, seq_id, flags, nullptr, nullptr);
}

void llama_kv_cache::state_read_sinfo(
        llama_io_read_i & io,
           llama_seq_id   seq_id,
  llama_state_seq_flags   flags,
      slot_info_vec_t *   sinfos_out,
const slot_info_vec_t *   sinfos_in) {
    // TODO: refactor [TAG_KV_CACHE_SHARE_CELLS]
    if (other) {
        return;
    }

    if ((flags & LLAMA_STATE_SEQ_FLAGS_PARTIAL_ONLY) && swa_type == LLAMA_SWA_TYPE_NONE) {
        return;
    }

    // TODO: fix incosistent handling of `seq_id < 0` and `seq_id == -1` in the codebase [TAG_LLAMA_SEQ_ID_NEG]
    GGML_ASSERT(seq_id == -1 || (seq_id >= 0 && (size_t) seq_id < seq_to_stream.size()));

    if (sinfos_out) {
        sinfos_out->assign(n_stream, slot_info{});
    }

    if (sinfos_in && sinfos_in->size() != n_stream) {
        throw std::runtime_error("failed to restore kv cache: mirrored slot layout has the wrong stream count");
    }

    uint32_t n_stream_cur;
    io.read(&n_stream_cur, sizeof(n_stream_cur));
    if (n_stream_cur != n_stream) {
        throw std::runtime_error("n_stream mismatch");
    }

    // a whole-context restore replaces every stream, so the cache is emptied once here
    // clear() resets all streams at once, so doing it per stream below would keep only the last one
    if (seq_id == -1) {
        clear(true);
    }

    for (uint32_t s = 0; s < n_stream; ++s) {
        uint32_t cell_count;
        io.read(&cell_count, sizeof(cell_count));

        if (cell_count == 0) {
            // a mirrored cache must be empty here as well, or the two no longer agree cell for cell
            if (sinfos_in && !(*sinfos_in)[s].empty()) {
                throw std::runtime_error("failed to restore kv cache: mirrored cache holds cells this one does not");
            }
            continue;
        }

        const uint32_t strm = seq_id == -1 ? s : seq_to_stream[seq_id];

        // dynamic KV: make room for the restored cells first
        if (is_dynamic()) {
            // the restored sequence replaces its cells (state_read_meta removes them too): they do not count as used
            if (seq_id != -1) {
                seq_rm(seq_id, -1, -1);
            }
            const uint32_t used = seq_id == -1 ? 0 : used_cells();
            const uint32_t need = used + cell_count;
            // the zone rule first, as before a batch: room from the flex layers, then the growth
            if (need > get_size() && grow_hook) {
                grow_hook(need - used);
            }
            if (need > get_size() && !resize(dyn_round(need))) {
                throw std::runtime_error("failed to restore kv cache: the dynamic KV cannot grow to the restored cells");
            }
        }

        slot_info sinfo;

        bool res = true;
        res = res && state_read_meta(io, strm, cell_count, sinfo, seq_id, sinfos_in ? &(*sinfos_in)[s] : nullptr);

        try {
            res = res && state_read_data(io, strm, cell_count, sinfo);
        } catch (...) {
            res = false;
        }

        if (!res) {
            state_clear(seq_id, strm, sinfo);
            throw std::runtime_error("failed to restore kv cache");
        }

        if (sinfos_out) {
            (*sinfos_out)[s] = sinfo;
        }
    }
}

void llama_kv_cache::state_write_meta(llama_io_write_i & io, const cell_ranges_t & cr, llama_seq_id seq_id) const {
    const auto & cells = v_cells[cr.strm];

    for (const auto & range : cr.data) {
        for (uint32_t i = range.first; i < range.second; ++i) {
            std::vector<llama_seq_id> seq_ids;

            for (llama_seq_id cur = 0; cur < (int) n_seq_max; ++cur) {
                if (cur == seq_id || seq_id == -1) {
                    if (cells.seq_has(i, cur)) {
                        seq_ids.push_back(cur);
                    }
                }
            }

            const llama_pos pos     = cells.pos_get(i);
            const uint32_t n_seq_id = seq_ids.size();

            io.write(&pos,      sizeof(pos));
            io.write(&n_seq_id, sizeof(n_seq_id));

            if (has_cell_ext()) {
                const llama_kv_cell_ext ext = cells.ext_get(i);
                io.write(&ext, sizeof(ext));
            }

            for (const auto & seq_id : seq_ids) {
                io.write(&seq_id, sizeof(seq_id));
            }
        }
    }
}

void llama_kv_cache::state_write_data(llama_io_write_i & io, const cell_ranges_t & cr) const {
    const auto & cells = v_cells[cr.strm];

    const uint32_t v_trans = this->v_trans ? 1 : 0;
    const uint32_t n_layer = layers.size();

    io.write(&v_trans, sizeof(v_trans));
    io.write(&n_layer, sizeof(n_layer));
    io.write(&n_rot_k, sizeof(n_rot_k));
    io.write(&n_rot_v, sizeof(n_rot_v));

    // Iterate and write all the keys first, each row is a cell
    // Get whole range at a time
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[cr.strm];

        // Write key type
        const int32_t k_type_i = (int32_t) k->type;
        io.write(&k_type_i, sizeof(k_type_i));

        // Write row size of key
        const uint64_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        io.write(&k_size_row, sizeof(k_size_row));

        // Read each range of cells of k_size length and write out
        for (const auto & range : cr.data) {
            const size_t range_size = range.second - range.first;
            const size_t buf_size = range_size * k_size_row;
            io.write_tensor(k, range.first * k_size_row, buf_size);
        }
    }

    if (!v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write row size of value
            const uint64_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            io.write(&v_size_row, sizeof(v_size_row));

            // Read each range of cells of v_size length and write out
            for (const auto & range : cr.data) {
                const size_t range_size = range.second - range.first;
                const size_t buf_size = range_size * v_size_row;
                io.write_tensor(v, range.first * v_size_row, buf_size);
            }
        }
    } else {
        // When v is transposed, we also need the element size and get the element ranges from each row
        const uint32_t kv_size = cells.size();

        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[cr.strm];
            if (!v) {
                continue;
            }

            // Write value type
            const int32_t v_type_i = (int32_t) v->type;
            io.write(&v_type_i, sizeof(v_type_i));

            // Write element size
            const uint32_t v_size_el = ggml_type_size(v->type);
            io.write(&v_size_el, sizeof(v_size_el));

            // Write GQA embedding size
            io.write(&n_embd_v_gqa, sizeof(n_embd_v_gqa));

            // For each row, we get the element values of each cell
            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                // Read each range of cells of v_size_el length and write out
                for (const auto & range : cr.data) {
                    const size_t range_size = range.second - range.first;
                    const size_t src_offset = (range.first + j * kv_size) * v_size_el;
                    const size_t buf_size = range_size * v_size_el;
                    io.write_tensor(v, src_offset, buf_size);
                }
            }
        }
    }
}

bool llama_kv_cache::state_read_meta(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, slot_info & sinfo, llama_seq_id dest_seq_id, const slot_info * sinfo_in) {
    auto & cells = v_cells[strm];
    auto & head  = v_heads[strm];

    if (dest_seq_id != -1) {
        // single sequence
        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        seq_rm(dest_seq_id, -1, -1);

        llama_batch_allocr balloc(hparams.n_pos_per_embd());

        llama_ubatch ubatch = balloc.ubatch_reserve(cell_count, 1);

        ubatch.seq_id_unq[0] = dest_seq_id;

        // the ext as it was saved, to put back after apply_ubatch()
        std::vector<llama_kv_cell_ext> exts;
        if (has_cell_ext()) {
            exts.resize(cell_count);
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            if (n_seq_id != 1) {
                LLAMA_LOG_ERROR("%s: invalid seq_id-agnostic kv cell\n", __func__);
                return false;
            }

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));

                if (hparams.n_pos_per_embd() > 1) {
                    ubatch.pos[i + ubatch.n_tokens]   = ext.y;
                    ubatch.pos[i + ubatch.n_tokens*2] = ext.x;
                }

                // apply_ubatch() below restores ext.tok from the ubatch tokens
                ubatch.token[i] = ext.tok;

                exts[i] = ext;
            }

            // read the sequence id, but directly discard it - we will use dest_seq_id instead
            {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));
            }

            ubatch.pos[i]      = pos;
            ubatch.n_seq_id[i] = n_seq_id;
            ubatch.seq_id[i]   = &dest_seq_id;
        }

        if (sinfo_in) {
            // this cache mirrors another one, so it takes that cache's layout instead of searching for its own cells
            if (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count) {
                LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                        sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
                return false;
            }

            sinfo = *sinfo_in;

            // the layout is cell indices, so it means the same in both caches only while their streams line up
            sinfo.s0 = strm;
            sinfo.s1 = strm;
            sinfo.strm[0] = strm;

            // seq_rm above freed exactly the cells this sequence held
            // anything else in the way is a cache that had already drifted, which this restore must not hide
            for (uint32_t i = 0; i < cell_count; ++i) {
                const uint32_t idx = sinfo.idxs[0][i];

                if (idx >= cells.size() || !cells.is_empty(idx)) {
                    LLAMA_LOG_ERROR("%s: cell %u of the mirrored slot layout is not free\n", __func__, idx);
                    return false;
                }
            }
        } else {
            sinfo = find_slot(ubatch, false);
            if (sinfo.empty()) {
                LLAMA_LOG_ERROR("%s: failed to find %d available cells in kv cache\n", __func__,  cell_count);
                return false;
            }
        }

        // note: apply_ubatch() rebuilds llama_kv_cell_ext from the ubatch
        //       only ext.tok and the M-RoPE 2D position round-trip through it
        //       see: https://github.com/ggml-org/llama.cpp/pull/16825#issuecomment-3460868350
        apply_ubatch(sinfo, ubatch);

        // apply_ubatch() takes the 2D position from the ubatch, and that ubatch is built with this
        // cache's own n_pos_per_embd. a cache that does not use M-RoPE itself but mirrors one that
        // does (the qwen4exp QSA indexer) would drop x and y. put the saved ext back instead, which
        // is what the whole-context path below already does.
        for (uint32_t i = 0; i < (uint32_t) exts.size(); ++i) {
            cells.ext_set(sinfo.idxs[0][i], exts[i]);
        }

        LLAMA_LOG_DEBUG("%s: cell_count = %d, dest_seq_id = %d\n", __func__, cell_count, dest_seq_id);

        // DEBUG CHECK: verify that all cells were allocated and have correct seq_id and pos values
        GGML_ASSERT(sinfo.n_stream() == 1);
        GGML_ASSERT(sinfo.idxs[0].size() == cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            const uint32_t idx = sinfo.idxs[0][i];
            GGML_ASSERT(cells.pos_get(idx) == ubatch.pos[i]);
            GGML_ASSERT(cells.seq_has(idx, dest_seq_id));
        }
    } else {
        // whole KV cache restore

        if (cell_count > cells.size()) {
            LLAMA_LOG_ERROR("%s: not enough cells in kv cache\n", __func__);
            return false;
        }

        // the cells go in from 0, so a mirrored cache lands on the same ones as long as it restores the same count. the layout itself carries no more information here
        if (sinfo_in && (sinfo_in->empty() || sinfo_in->n_stream() != 1 || sinfo_in->idxs[0].size() != cell_count)) {
            LLAMA_LOG_ERROR("%s: mirrored slot layout holds %d cells, this cache restores %d\n", __func__,
                    sinfo_in->empty() ? 0 : (int) sinfo_in->idxs[0].size(), cell_count);
            return false;
        }

        for (uint32_t i = 0; i < cell_count; ++i) {
            llama_pos pos;
            uint32_t  n_seq_id;

            io.read(&pos,      sizeof(pos));
            io.read(&n_seq_id, sizeof(n_seq_id));

            cells.pos_set(i, pos);

            if (has_cell_ext()) {
                llama_kv_cell_ext ext;
                io.read(&ext, sizeof(ext));
                cells.ext_set(i, ext);
            }

            for (uint32_t j = 0; j < n_seq_id; ++j) {
                llama_seq_id seq_id;
                io.read(&seq_id, sizeof(seq_id));

                if (seq_id < 0 || (uint32_t) seq_id >= n_seq_max) {
                    LLAMA_LOG_ERROR("%s: invalid seq_id, %d is out of range [0, %u)\n", __func__, seq_id, n_seq_max);
                    return false;
                }

                cells.seq_add(i, seq_id);
            }
        }

        // Create contiguous slot_info for whole cache restore
        sinfo.s0 = strm;
        sinfo.s1 = strm;
        sinfo.resize(1);
        sinfo.strm[0] = strm;
        sinfo.idxs[0].resize(cell_count);
        for (uint32_t i = 0; i < cell_count; ++i) {
            sinfo.idxs[0][i] = i;
        }

        head = 0;
    }

    return true;
}

bool llama_kv_cache::state_read_data(llama_io_read_i & io, uint32_t strm, uint32_t cell_count, const slot_info & sinfo) {
    auto & cells = v_cells[strm];

    // batch the scatter reads per contiguous run of destination indices
    // from inclusive, to exclusive - same convention as cell_ranges_t
    // contiguous cells yield a single run covering the whole block
    struct cell_run { uint32_t from; uint32_t to; };
    std::vector<cell_run> runs;
    if (cell_count > 0) {
        const auto & idxs = sinfo.idxs[0];
        uint32_t i0 = 0;
        while (i0 < cell_count) {
            uint32_t i1 = i0 + 1;
            while (i1 < cell_count && idxs[i1] == idxs[i1 - 1] + 1) {
                ++i1;
            }
            runs.push_back({idxs[i0], idxs[i1 - 1] + 1});
            i0 = i1;
        }
    }

    uint32_t v_trans;
    uint32_t n_layer;
    uint32_t n_rot_k_ref;
    uint32_t n_rot_v_ref;

    io.read(&v_trans, sizeof(v_trans));
    io.read(&n_layer, sizeof(n_layer));
    io.read(&n_rot_k_ref, sizeof(n_rot_k_ref));
    io.read(&n_rot_v_ref, sizeof(n_rot_v_ref));

    if (n_layer != layers.size()) {
        LLAMA_LOG_ERROR("%s: mismatched layer count (%u instead of %u)\n", __func__, n_layer, (uint32_t) layers.size());
        return false;
    }

    if (cell_count > cells.size()) {
        LLAMA_LOG_ERROR("%s: not enough cells in kv cache to restore state (%u > %u)\n", __func__, cell_count, cells.size());
        return false;
    }

    if (this->v_trans != (bool) v_trans) {
        LLAMA_LOG_ERROR("%s: incompatible V transposition\n", __func__);
        return false;
    }

    if (n_rot_k_ref != n_rot_k) {
        LLAMA_LOG_ERROR("%s: incompatible key rotation (%u instead of %u)\n", __func__, n_rot_k_ref, n_rot_k);
        return false;
    }

    if (n_rot_v_ref != n_rot_v) {
        LLAMA_LOG_ERROR("%s: incompatible value rotation (%u instead of %u)\n", __func__, n_rot_v_ref, n_rot_v);
        return false;
    }

    // For each layer, read the keys for each cell, one row is one cell, read as one contiguous block
    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        // Read type of key
        int32_t k_type_i_ref;
        io.read(&k_type_i_ref, sizeof(k_type_i_ref));
        const int32_t k_type_i = (int32_t) k->type;
        if (k_type_i != k_type_i_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key type (%d != %d, layer %d)\n", __func__, k_type_i, k_type_i_ref, il);
            return false;
        }

        // Read row size of key
        uint64_t k_size_row_ref;
        io.read(&k_size_row_ref, sizeof(k_size_row_ref));
        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);
        if (k_size_row != k_size_row_ref) {
            LLAMA_LOG_ERROR("%s: mismatched key row size (%zu != %zu, layer %d)\n", __func__, k_size_row, (size_t) k_size_row_ref, il);
            return false;
        }

        for (const auto & r : runs) {
            io.read_tensor(k, (size_t) r.from * k_size_row, (size_t) (r.to - r.from) * k_size_row);
        }
    }

    if (!this->v_trans) {
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read row size of value
            uint64_t v_size_row_ref;
            io.read(&v_size_row_ref, sizeof(v_size_row_ref));
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);
            if (v_size_row != v_size_row_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value row size (%zu != %zu, layer %d)\n", __func__, v_size_row, (size_t) v_size_row_ref, il);
                return false;
            }

            for (const auto & r : runs) {
                io.read_tensor(v, (size_t) r.from * v_size_row, (size_t) (r.to - r.from) * v_size_row);
            }
        }
    } else {
        // For each layer, read the values for each cell (transposed)
        for (const auto & layer : layers) {
            const uint32_t il = layer.il;

            const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

            auto * v = layer.v_stream[strm];
            if (!v) {
                continue;
            }

            // Read type of value
            int32_t v_type_i_ref;
            io.read(&v_type_i_ref, sizeof(v_type_i_ref));
            const int32_t v_type_i = (int32_t) v->type;
            if (v_type_i != v_type_i_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value type (%d != %d, layer %d)\n", __func__, v_type_i, v_type_i_ref, il);
                return false;
            }

            // Read element size of value
            uint32_t v_size_el_ref;
            io.read(&v_size_el_ref, sizeof(v_size_el_ref));
            const size_t v_size_el = ggml_type_size(v->type);
            if (v_size_el != v_size_el_ref) {
                LLAMA_LOG_ERROR("%s: mismatched value element size (%zu != %zu, layer %d)\n", __func__, v_size_el, (size_t) v_size_el_ref, il);
                return false;
            }

            // Read GQA embedding size
            uint32_t n_embd_v_gqa_ref;
            io.read(&n_embd_v_gqa_ref, sizeof(n_embd_v_gqa_ref));
            if (n_embd_v_gqa != n_embd_v_gqa_ref) {
                LLAMA_LOG_ERROR("%s: mismatched GQA embedding size (%u != %u, layer %d)\n", __func__, n_embd_v_gqa, n_embd_v_gqa_ref, il);
                return false;
            }

            for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                for (const auto & r : runs) {
                    const size_t dst_offset = ((size_t) r.from + j * cells.size()) * v_size_el;
                    io.read_tensor(v, dst_offset, (size_t) (r.to - r.from) * v_size_el);
                }
            }
        }
    }

    return true;
}

void llama_kv_cache::state_clear(llama_seq_id seq_id) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    GGML_ASSERT(seq_id >= 0 && (size_t) seq_id < seq_to_stream.size());

    const uint32_t strm = seq_to_stream[seq_id];

    const auto & cells = v_cells[strm];

    slot_info sinfo;
    sinfo.s0 = strm;
    sinfo.s1 = strm;
    sinfo.resize(1);
    sinfo.strm[0] = strm;

    // a cell that another sequence still uses keeps its data
    for (uint32_t i = 0; i < cells.size(); ++i) {
        if (cells.seq_has(i, seq_id) && cells.seq_count(i) == 1) {
            sinfo.idxs[0].push_back(i);
        }
    }

    state_clear(seq_id, strm, sinfo);
}

// the cleared ranges mirror the write pattern of state_read_data() - keep both in sync
void llama_kv_cache::state_clear(llama_seq_id seq_id, uint32_t strm, const slot_info & sinfo) {
    if (seq_id == -1) {
        clear(true);
        return;
    }

    seq_rm(seq_id, -1, -1);

    // zero the K/V data of the failed restore attempt - the attention can still read the data of free cells
    if (sinfo.empty() || sinfo.size() == 0) {
        return;
    }

    const auto & cells = v_cells[strm];

    const uint32_t cell_count = sinfo.size();

    const bool is_contiguous = sinfo.is_contiguous();

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_k_gqa = hparams.n_embd_k_gqa(il);

        auto * k = layer.k_stream[strm];

        const size_t k_size_row = ggml_row_size(k->type, n_embd_k_gqa);

        if (is_contiguous) {
            llama_clear_tensor_data(k, sinfo.head() * k_size_row, cell_count * k_size_row);
        } else {
            for (uint32_t i = 0; i < cell_count; ++i) {
                llama_clear_tensor_data(k, sinfo.idxs[0][i] * k_size_row, k_size_row);
            }
        }
    }

    for (const auto & layer : layers) {
        const uint32_t il = layer.il;

        const uint32_t n_embd_v_gqa = hparams.n_embd_v_gqa(il);

        auto * v = layer.v_stream[strm];
        if (!v) {
            continue;
        }

        if (!v_trans) {
            const size_t v_size_row = ggml_row_size(v->type, n_embd_v_gqa);

            if (is_contiguous) {
                llama_clear_tensor_data(v, sinfo.head() * v_size_row, cell_count * v_size_row);
            } else {
                for (uint32_t i = 0; i < cell_count; ++i) {
                    llama_clear_tensor_data(v, sinfo.idxs[0][i] * v_size_row, v_size_row);
                }
            }
        } else {
            const size_t v_size_el = ggml_type_size(v->type);

            if (is_contiguous) {
                const uint32_t h = sinfo.head();

                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    llama_clear_tensor_data(v, (h + j * cells.size()) * v_size_el, cell_count * v_size_el);
                }
            } else {
                for (uint32_t j = 0; j < n_embd_v_gqa; ++j) {
                    for (uint32_t i = 0; i < cell_count; ++i) {
                        llama_clear_tensor_data(v, (sinfo.idxs[0][i] + j * cells.size()) * v_size_el, v_size_el);
                    }
                }
            }
        }
    }
}

bool llama_kv_cache::flex_move(int32_t il, bool to_gpu, ggml_backend_t backend, bool legacy) {
    auto it = flex_kv_layers.find(il);
    if (it == flex_kv_layers.end()) {
        return false;
    }
    auto & fk = it->second;
    if (fk.on_gpu == to_gpu) {
        return true;
    }

    // a dynamic KV: through relayout (docs/DECISIONS.md 58), so the layer's K/V grows in place where it lands (on the device
    // a VMM arena of its own, freed with it when the layer goes off; in host memory a reservation for the max size), and the
    // move is all or nothing (a failure leaves the K/V where it was)
    if (!legacy && dyn_max > 0) {
        const auto itl = map_layer_ids.find(il);
        if (itl == map_layer_ids.end()) {
            return false;
        }
        ggml_backend_buffer_type_t target = fk.buft_gpu;
        if (!to_gpu) {
            ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            target = cpu ? ggml_backend_dev_buffer_type(cpu) : nullptr;
            if (!target) {
                return false;
            }
        }
        const int64_t t0 = ggml_time_us();
        relayout_target.assign(layers.size(), nullptr);
        relayout_target[itl->second] = target;
        relayout_targets_only = true;
        const bool ok = relayout(get_size(), true);
        relayout_targets_only = false;
        relayout_target.clear();
        if (!ok) {
            LLAMA_LOG_WARN("%s: layer %d: its K/V could not go to %s, it stays where it was\n", __func__, il, ggml_backend_buft_name(target));
            return false;
        }
        fk.on_gpu = to_gpu;
        fk.spare.reset();
        const size_t ikv = itl->second;
        LLAMA_LOG_INFO("%s: layer %d K/V moved to %s (%.2f MiB, %u cells, %s, %.1f ms)\n", __func__, il, ggml_backend_buft_name(target),
            ggml_nbytes(layers[ikv].k) / 1048576.0 + (layers[ikv].v ? ggml_nbytes(layers[ikv].v) / 1048576.0 : 0.0), get_size(),
            dyn_vmm[ikv] ? "grows in place (VMM)" : dyn_host[ikv] ? "grows in place (host reservation)" : "grows by copy",
            (ggml_time_us() - t0) / 1000.0);
        return true;
    }

    const int64_t t0 = ggml_time_us();

    // parked (its K/V in the park area with the other layers): this path swaps the layer's buffer, which is not its own here
    const size_t ikv_fk = map_layer_ids.at(il);
    if (ggml_backend_buffer_is_cpu_reserve(layers[ikv_fk].k->buffer) && !(ikv_fk < dyn_host.size() && dyn_host[ikv_fk])) {
        LLAMA_LOG_ERROR("%s: layer %d: its K/V is parked (the model must be unparked first)\n", __func__, il);
        return false;
    }

    // CPU side: the device host buffer (pinned memory, the backend copies it with DMA), else the CPU buffer
    // legacy (test): the CPU buffer, a full synchronous copy
    ggml_backend_buffer_type_t buft = fk.buft_gpu;
    if (!to_gpu) {
        buft = legacy ? nullptr : ggml_backend_dev_host_buffer_type(ggml_backend_buft_get_device(fk.buft_gpu));
        if (!buft) {
            auto * cpu_dev = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
            if (!cpu_dev) {
                return false;
            }
            buft = ggml_backend_dev_buffer_type(cpu_dev);
        }
    }
    if (legacy) {
        backend = nullptr;
    }

    auto & layer = layers[map_layer_ids.at(il)];
    std::vector<ggml_tensor *> tensors;
    for (ggml_tensor * t : { layer.k, layer.v }) {
        if (t) {
            tensors.push_back(t);
        }
    }

    const size_t align = ggml_backend_buft_get_alignment(buft);
    size_t size = 0;
    for (ggml_tensor * t : tensors) {
        size += GGML_PAD(ggml_backend_buft_get_alloc_size(buft, t), align);
    }
    // reuse the host buffer kept from the last time the layer was off (the allocation of pinned memory is the slow part)
    ggml_backend_buffer_t buf = nullptr;
    const bool reused = !to_gpu && fk.spare && ggml_backend_buffer_get_type(fk.spare.get()) == buft && ggml_backend_buffer_get_size(fk.spare.get()) >= size;
    if (reused) {
        buf = fk.spare.release();
    } else {
        fk.spare.reset();
        buf = ggml_backend_buft_alloc_buffer(buft, size);
    }
    if (!buf) {
        LLAMA_LOG_ERROR("%s: layer %d: failed to allocate %zu bytes in %s\n", __func__, il, size, ggml_backend_buft_name(buft));
        return false;
    }
    const int64_t t1 = ggml_time_us();
    ggml_backend_buffer_clear(buf, 0);
    const int64_t t2 = ggml_time_us();

    // only the used cells hold data: rows [0, n_used) of each stream (all of V if it is transposed)
    uint32_t n_used = 0;
    for (const auto & cells : v_cells) {
        n_used = std::max(n_used, cells.used_max_p1());
    }
    if (legacy) {
        n_used = get_size();
    }

    // allocate the K/V in the new buffer and copy the content from the old one
    ggml_tallocr talloc = ggml_tallocr_new(buf);
    size_t n_copied = 0;
    std::vector<uint8_t> tmp;
    for (ggml_tensor * t : tensors) {
        ggml_tensor old = *t;
        t->buffer = nullptr;
        t->data   = nullptr;
        ggml_tallocr_alloc(&talloc, t);

        const bool rows = !(t == layer.v && v_trans);
        const size_t n_rows = rows ? n_used : t->ne[1];
        for (int64_t s = 0; s < t->ne[2] && n_rows > 0; ++s) {
            const size_t off = s*t->nb[2];
            const size_t len = n_rows*t->nb[1];
            const bool src_host = ggml_backend_buffer_is_host(old.buffer);
            const bool dst_host = ggml_backend_buffer_is_host(t->buffer);
            // to the GPU: a synchronous set (the backend picks DMA from pinned memory or a direct write on UMA)
            // from the GPU: asynchronous into pinned memory, a synchronous read can be a slow CPU read of device memory (DECISIONS.md 19)
            if (src_host) {
                ggml_backend_tensor_set(t, (const char *) old.data + off, off, len);
            } else if (dst_host) {
                if (backend) {
                    ggml_backend_tensor_get_async(backend, &old, (char *) t->data + off, off, len);
                } else {
                    ggml_backend_tensor_get(&old, (char *) t->data + off, off, len);
                }
            } else {
                tmp.resize(len);
                ggml_backend_tensor_get(&old, tmp.data(), off, len);
                ggml_backend_tensor_set(t, tmp.data(), off, len);
            }
            n_copied += len;
        }
    }
    if (backend) {
        ggml_backend_synchronize(backend);
    }
    const int64_t t3 = ggml_time_us();

    // the per-stream views point into the K/V
    for (auto * views : { &layer.k_stream, &layer.v_stream }) {
        for (ggml_tensor * v : *views) {
            if (v && v->view_src) {
                v->buffer = v->view_src->buffer;
                v->data   = (char *) v->view_src->data + v->view_offs;
            }
        }
    }

    // frees the old buffer; a host buffer is kept for the next time the layer goes off (not in legacy mode)
    ggml_backend_buffer_ptr old(ctxs_bufs.bufs[fk.buf_idx].second.release());
    ctxs_bufs.bufs[fk.buf_idx].second.reset(buf);
    if (to_gpu && !legacy && old && ggml_backend_buffer_is_host(old.get())) {
        fk.spare = std::move(old);
    }
    old.reset();
    fk.on_gpu = to_gpu;
    const int64_t t4 = ggml_time_us();

    LLAMA_LOG_INFO("%s: layer %d K/V moved to %s (%.2f MiB, %u cells, %.2f MiB copied, %.1f ms: alloc %.1f%s, clear %.1f, copy+sync %.1f, free %.1f%s)\n",
        __func__, il, ggml_backend_buft_name(buft), size / 1024.0 / 1024.0, n_used, n_copied / 1024.0 / 1024.0, (t4 - t0) / 1000.0,
        (t1 - t0) / 1000.0, reused ? " (reused)" : "", (t2 - t1) / 1000.0, (t3 - t2) / 1000.0, (t4 - t3) / 1000.0, legacy ? ", legacy" : "");
    return true;
}

static size_t kv_vmm_chunk(ggml_backend_buffer_t buffer); // the VMM chunk of a growable K/V buffer, 0 otherwise (below)

bool llama_kv_cache::set_dynamic(uint32_t max_size, size_t chunk_bytes) {
    // every layer must own its K/V or reuse one of this cache (no sharing with another cache), V not transposed (its rows depend on the size), real buffers
    if (v_trans) {
        LLAMA_LOG_WARN("%s: dynamic KV disabled: the V cache is transposed because flash attention is off (-fa off, OLLAMA_FLASH_ATTENTION=0)\n", __func__);
        return false;
    }
    if (other || ctxs_bufs.no_alloc || swa_type != LLAMA_SWA_TYPE_NONE || max_size <= get_size()) {
        return false;
    }
    const size_t per_cell = cell_bytes(false);
    if (per_cell == 0) {
        return false;
    }
    dyn_max   = max_size;
    dyn_chunk = GGML_PAD(std::max<size_t>(1, chunk_bytes / per_cell), 256);
    dyn_base  = get_size();
    const char * env = getenv("LLAMA_KV_NO_VMM");
    dyn_vmm_off = env && atoi(env) != 0;
    dyn_vmm.assign(layers.size(), 0);

    // one buffer per layer from now on; on a device with virtual memory the K and V get growable buffers
    if (!relayout(get_size(), true)) {
        dyn_max = 0;
        return false;
    }
    size_t n_vmm = 0, n_dev = 0;
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        n_vmm += dyn_vmm[ikv];
        n_dev += layers[ikv].k->buffer && !ggml_backend_buffer_is_host(layers[ikv].k->buffer);
    }
    // VMM: one step maps one chunk of every section: the cells of a chunk of the largest section row (K or V of a layer),
    // a multiple of 256 cells (the KV size stays padded); the copy path keeps the steps of chunk_bytes
    size_t vmm_chunk = 0, vmm_row = 0;
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        for (const ggml_tensor * t : { layers[ikv].k, layers[ikv].v }) {
            if (dyn_vmm[ikv] && t) {
                const size_t c = kv_vmm_chunk(t->buffer);
                vmm_chunk = vmm_chunk == 0 ? c : std::min(vmm_chunk, c);
                vmm_row   = std::max(vmm_row, (size_t) (t->nb[1]*t->ne[2]));
            }
        }
    }
    if (vmm_chunk > 0 && vmm_row > 0) {
        const uint32_t cells = (uint32_t) std::min<size_t>(vmm_chunk / vmm_row, dyn_max);
        dyn_chunk = std::max<uint32_t>(256, cells - cells % 256);
    }
    size_t n_host = 0, n_flex = 0;
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        n_host += dyn_host[ikv];
        n_flex += flex_kv_layers.count(layers[ikv].il) > 0;
    }
    // every layer grows in place (docs/DECISIONS.md 58); one that cannot has its own WARN from relayout (where, and why)
    const size_t n_copy = layers.size() - n_vmm - n_host;
    LLAMA_LOG_INFO("%s: dynamic KV: %u -> %u cells, chunk %u cells (%.2f MiB%s); growth in place: %zu/%zu layers (%zu on the device in VMM sections, "
        "%zu in host reservations; %zu flex layers among all), %zu by copy%s\n",
        __func__, get_size(), dyn_max, dyn_chunk, dyn_chunk * per_cell / 1024.0 / 1024.0, vmm_chunk > 0 ? ", one VMM chunk per section" : "",
        n_vmm + n_host, layers.size(), n_vmm, n_host, n_flex, n_copy, dyn_vmm_off ? " (LLAMA_KV_NO_VMM)" : "");
    (void) n_dev;
    return true;
}

// growable device buffers (ggml-cuda/HIP VMM), looked up through the backend registry; NULL if the backend has none:
// one arena (a reserved address range) per device and relayout, a section in it for every K and V, grown in place
typedef void *                (*ggml_backend_vmm_arena_new_t)(ggml_backend_buffer_type_t buft, size_t size);
typedef size_t                (*ggml_backend_vmm_arena_alignment_t)(void * arena);
typedef ggml_backend_buffer_t (*ggml_backend_vmm_arena_buffer_t)(void * arena, size_t offset, size_t size, size_t max_size);
typedef void                  (*ggml_backend_vmm_arena_free_t)(void * arena);
typedef bool                  (*ggml_backend_buffer_grow_t)(ggml_backend_buffer_t buffer, size_t size);
// unmaps the whole chunks above size (the content below stays)
typedef bool                  (*ggml_backend_buffer_shrink_t)(ggml_backend_buffer_t buffer, size_t size);
// the size of every mapping of a growable buffer (0 if it is not one)
typedef size_t                (*ggml_backend_buffer_vmm_chunk_t)(ggml_backend_buffer_t buffer);
// new mappings must not be accessed before a commit: it waits until they are valid and zeroes them
typedef bool                  (*ggml_backend_vmm_arena_commit_t)(void * arena);
typedef bool                  (*ggml_backend_buffer_grow_commit_t)(ggml_backend_buffer_t buffer);
// true if the unmapped chunks of a growable buffer keep their memory until its arena is freed (HIP with one address
// reservation per arena): a shrink then frees the arena instead; false with a reservation per chunk (an in-place shrink frees it)
typedef bool                  (*ggml_backend_vmm_unmap_keeps_memory_t)(ggml_backend_buffer_t buffer);

// test aid (LLAMA_KV_VMM_SIM=1): growable buffers simulated with a buffer of the section size, to test the in-place path without VMM;
// LLAMA_KV_VMM_SIM=2: every commit fails, 3: only the growth commits fail (the fallbacks to a copy, as when the HIP barrier allocation fails),
// 4: the unmapped memory is kept (HIP), a shrink frees the arenas and goes through the host
static int kv_sim_level() {
    static const int level = getenv("LLAMA_KV_VMM_SIM") ? atoi(getenv("LLAMA_KV_VMM_SIM")) : 0;
    return level;
}
struct kv_sim_arena {
    ggml_backend_buffer_type_t buft;
};
static void * kv_sim_arena_new(ggml_backend_buffer_type_t buft, size_t size) {
    GGML_UNUSED(size);
    return new kv_sim_arena { buft };
}
static size_t kv_sim_arena_alignment(void * arena) {
    GGML_UNUSED(arena);
    return 2u << 20;
}
static ggml_backend_buffer_t kv_sim_arena_buffer(void * arena, size_t offset, size_t size, size_t max_size) {
    GGML_UNUSED(offset);
    ggml_backend_buffer_t b = ggml_backend_buft_alloc_buffer(((kv_sim_arena *) arena)->buft, std::max(size, max_size));
    if (b) {
        ggml_backend_buffer_clear(b, 0); // a real section is zeroed by its commit
    }
    return b;
}
static void kv_sim_arena_free(void * arena) {
    delete (kv_sim_arena *) arena;
}
static bool kv_sim_grow(ggml_backend_buffer_t buffer, size_t size) {
    return size <= ggml_backend_buffer_get_size(buffer);
}
static bool kv_sim_shrink(ggml_backend_buffer_t buffer, size_t size) {
    GGML_UNUSED(buffer);
    GGML_UNUSED(size);
    return true;
}
static size_t kv_sim_vmm_chunk(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return 1u << 20;
}

static bool kv_sim_arena_commit(void * arena) {
    GGML_UNUSED(arena);
    return kv_sim_level() != 2;
}
static bool kv_sim_grow_commit(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return kv_sim_level() != 2 && kv_sim_level() != 3;
}
static bool kv_sim_unmap_keeps_memory(ggml_backend_buffer_t buffer) {
    GGML_UNUSED(buffer);
    return kv_sim_level() == 4;
}

static void * kv_growable_fn(ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
    if (!dev || ggml_backend_dev_type(dev) == GGML_BACKEND_DEVICE_TYPE_CPU) {
        return nullptr;
    }
    if (kv_sim_level() != 0) {
        if (strcmp(name, "ggml_backend_vmm_arena_new")       == 0) { return (void *) kv_sim_arena_new; }
        if (strcmp(name, "ggml_backend_vmm_arena_alignment") == 0) { return (void *) kv_sim_arena_alignment; }
        if (strcmp(name, "ggml_backend_vmm_arena_buffer")    == 0) { return (void *) kv_sim_arena_buffer; }
        if (strcmp(name, "ggml_backend_vmm_arena_free")      == 0) { return (void *) kv_sim_arena_free; }
        if (strcmp(name, "ggml_backend_buffer_grow")         == 0) { return (void *) kv_sim_grow; }
        if (strcmp(name, "ggml_backend_buffer_shrink")       == 0) { return (void *) kv_sim_shrink; }
        if (strcmp(name, "ggml_backend_buffer_vmm_chunk")    == 0) { return (void *) kv_sim_vmm_chunk; }
        if (strcmp(name, "ggml_backend_vmm_arena_commit")    == 0) { return (void *) kv_sim_arena_commit; }
        if (strcmp(name, "ggml_backend_buffer_grow_commit")  == 0) { return (void *) kv_sim_grow_commit; }
        if (strcmp(name, "ggml_backend_vmm_unmap_keeps_memory") == 0) { return (void *) kv_sim_unmap_keeps_memory; }
        return nullptr;
    }
    ggml_backend_reg_t reg = ggml_backend_dev_backend_reg(dev);
    return reg ? ggml_backend_reg_get_proc_address(reg, name) : nullptr;
}

static size_t kv_vmm_chunk(ggml_backend_buffer_t buffer) {
    auto fn = (ggml_backend_buffer_vmm_chunk_t) kv_growable_fn(ggml_backend_buffer_get_type(buffer), "ggml_backend_buffer_vmm_chunk");
    return fn ? fn(buffer) : 0;
}

// the backend's cumulative VMM call times (us) and chunk counts, in this order (ggml-cuda GGML_CUDA_VT_*); docs/DECISIONS.md 59
enum { KV_VT_RESERVE, KV_VT_CREATE, KV_VT_MAP, KV_VT_ACCESS, KV_VT_BARRIER, KV_VT_WAIT, KV_VT_ZERO, KV_VT_SYNC, KV_VT_BARRIER_FREE,
       KV_VT_SYNC_FREE, KV_VT_UNMAP, KV_VT_RELEASE, KV_VT_ADDR_FREE, KV_VT_N_MAP, KV_VT_N_UNMAP, KV_VT_COUNT };
typedef int (*kv_vmm_times_t)(int64_t * times, int n);

// the alloc time of a relayout by step (us), device and host apart
struct kv_alloc_times {
    int64_t arena     = 0; // device: VMM arenas (address ranges)
    int64_t sections  = 0; // device: VMM sections with their first mappings
    int64_t grow      = 0; // device: more VMM memory mapped for a growth in place
    int64_t commit    = 0; // device: the commits of new mappings (barrier, zeroing, sync)
    int64_t dev_buf   = 0; // device: ordinary buffers
    int64_t dev_zero  = 0; // device: zeroing (new rows of a growth, ordinary buffers)
    int64_t host_map  = 0; // host: areas mapped (fresh, zero-filled, committed on the first write)
    int64_t host_buf  = 0; // host: ordinary buffers
    int64_t host_zero = 0; // host: zeroing (new rows of a growth, ordinary buffers)
    int64_t host_wait = 0; // host: the copy waiting for the prefault of the pages it writes
    size_t  host_zero_bytes  = 0; // host: bytes zeroed for a growth (rows of a reservation written before)
    size_t  host_fresh_bytes = 0; // host: new rows of a growth left as they are (never written since mapped: zero)
    int64_t sum() const { return arena + sections + grow + commit + dev_buf + dev_zero + host_map + host_buf + host_zero + host_wait; }
};

// the copies of a relayout (docs/DECISIONS.md 60): how many, their sizes, the slowest one
struct kv_copy_stats {
    size_t  n       = 0;
    size_t  n_host  = 0; // into host memory
    size_t  bytes   = 0;
    size_t  min_b   = SIZE_MAX;
    size_t  max_b   = 0;
    int64_t us      = 0;
    int64_t slow_us = 0;
    size_t  slow_b  = 0;
    void add(size_t b, int64_t t, bool host) {
        n++;
        n_host += host;
        bytes  += b;
        min_b   = std::min(min_b, b);
        max_b   = std::max(max_b, b);
        us     += t;
        if (t > slow_us) {
            slow_us = t;
            slow_b  = b;
        }
    }
};

// the kernel's memory counters (Linux /proc/vmstat, system-wide) around a relayout: what the host memory cost apart from the
// copy itself (huge page faults and their fallbacks, direct compaction and reclaim, page migration, swap); docs/DECISIONS.md 60
struct kv_vmstat {
    enum { THP_FAULT, THP_FALLBACK, COMPACT_STALL, COMPACT_OK, MIGRATED, ALLOCSTALL, SCAN_DIRECT, PSWPIN, PSWPOUT, MAJFAULT, COUNT };
    int64_t v[COUNT] = {};
    bool ok = false;
    void read() {
#if defined(__linux__)
        FILE * f = fopen("/proc/vmstat", "r");
        if (!f) {
            return;
        }
        char name[128];
        long long x = 0;
        while (fscanf(f, "%127s %lld", name, &x) == 2) {
            const std::string s = name;
            int i = -1;
            if      (s == "thp_fault_alloc")    i = THP_FAULT;
            else if (s == "thp_fault_fallback") i = THP_FALLBACK;
            else if (s == "compact_stall")      i = COMPACT_STALL;
            else if (s == "compact_success")    i = COMPACT_OK;
            else if (s == "pgmigrate_success")  i = MIGRATED;
            else if (s.rfind("allocstall", 0) == 0) i = ALLOCSTALL;
            else if (s == "pgscan_direct")      i = SCAN_DIRECT;
            else if (s == "pswpin")             i = PSWPIN;
            else if (s == "pswpout")            i = PSWPOUT;
            else if (s == "pgmajfault")         i = MAJFAULT;
            if (i >= 0) {
                v[i] += x;
            }
        }
        fclose(f);
        ok = true;
#endif
    }
    // the difference since `a` as one log clause
    std::string since(const kv_vmstat & a) const {
        if (!ok || !a.ok) {
            return "no kernel memory counters";
        }
        int64_t d[COUNT];
        for (int i = 0; i < COUNT; ++i) {
            d[i] = v[i] - a.v[i];
        }
        return format("kernel, system-wide: huge page faults %lld (fallback to small pages %lld), direct compaction %lld (%lld succeeded), "
            "pages migrated %lld, direct reclaim %lld stalls (%lld pages scanned), swap in %lld out %lld, major faults %lld",
            (long long) d[THP_FAULT], (long long) d[THP_FALLBACK], (long long) d[COMPACT_STALL], (long long) d[COMPACT_OK],
            (long long) d[MIGRATED], (long long) d[ALLOCSTALL], (long long) d[SCAN_DIRECT], (long long) d[PSWPIN], (long long) d[PSWPOUT],
            (long long) d[MAJFAULT]);
    }
};

// the pages of fresh host areas a copy is about to write, faulted in by a few threads ahead of it: the kernel zeroes a page on
// its first write, and one thread copying and faulting page by page was most of a park (docs/DECISIONS.md 59). Blocks of 32 MiB
// in the order the copy goes; the copy of a range waits until its blocks are done, so no thread writes where the copy does.
// LLAMA_KV_PREFAULT_THREADS: the threads (0: none, the copy faults its pages itself)
struct kv_host_prefault {
    struct block {
        uint8_t * p;
        size_t    n;
    };
    std::vector<block> blocks;
    std::unique_ptr<std::atomic<uint8_t>[]> done;
    std::atomic<size_t> next { 0 };
    std::vector<std::thread> threads;
    int64_t t_start = 0;
    std::atomic<int64_t> t_end { 0 };
    size_t bytes = 0;
    int n_threads = 0;

    static int threads_wanted() {
        if (const char * env = getenv("LLAMA_KV_PREFAULT_THREADS")) {
            return std::max(0, atoi(env));
        }
        return (int) std::min<unsigned>(8, std::max<unsigned>(1, std::thread::hardware_concurrency() / 2));
    }
    void add(void * p, size_t n) {
        const size_t blk = 32u << 20;
        for (size_t o = 0; o < n; o += blk) {
            blocks.push_back({ (uint8_t *) p + o, std::min(blk, n - o) });
        }
        bytes += n;
    }
    void worker() {
        for (size_t i = next++; i < blocks.size(); i = next++) {
            volatile uint8_t * q = blocks[i].p;
            for (size_t o = 0; o < blocks[i].n; o += 4096) {
                q[o] = 0; // a fresh page is zero: this only faults it in
            }
            done[i].store(1, std::memory_order_release);
        }
        const int64_t t = ggml_time_us();
        int64_t prev = t_end.load();
        while (prev < t && !t_end.compare_exchange_weak(prev, t)) {}
    }
    void start() {
        done.reset(new std::atomic<uint8_t>[blocks.size()]);
        n_threads = blocks.empty() ? 0 : threads_wanted();
        for (size_t i = 0; i < blocks.size(); ++i) {
            done[i].store(n_threads == 0 ? 1 : 0);
        }
        t_start = ggml_time_us();
        for (int i = 0; i < n_threads; ++i) {
            threads.emplace_back([this]() { worker(); });
        }
    }
    // before the copy writes [p, p + n): its blocks are faulted in
    void wait(const void * p, size_t n) {
        const uint8_t * a = (const uint8_t *) p;
        for (size_t i = 0; i < blocks.size(); ++i) {
            if (blocks[i].p < a + n && a < blocks[i].p + blocks[i].n) {
                while (!done[i].load(std::memory_order_acquire)) {
                    std::this_thread::yield();
                }
            }
        }
    }
    void join() {
        for (auto & t : threads) {
            t.join();
        }
        threads.clear();
    }
    double ms() const { return t_end > t_start ? (t_end - t_start) / 1000.0 : 0.0; }
    ~kv_host_prefault() { join(); }
};

size_t llama_kv_cache::resize_peak(uint32_t n) const {
    // the copy path allocates a layer's new K/V before it frees the old one: the largest old device layer is the transient extra
    size_t res = 0;
    if (n <= get_size()) {
        return 0;
    }
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        const auto & layer = layers[ikv];
        const bool dev = layer.k->buffer && !ggml_backend_buffer_is_host(layer.k->buffer);
        if (dev && (dyn_vmm.size() <= ikv || !dyn_vmm[ikv])) {
            res = std::max(res, ggml_nbytes(layer.k) + (layer.v ? ggml_nbytes(layer.v) : 0));
        }
    }
    return res;
}

uint32_t llama_kv_cache::dyn_round(uint32_t n) const {
    if (dyn_chunk == 0) {
        return n;
    }
    // steps of dyn_chunk from the starting size (rounding to multiples of the chunk made 4096 -> 4608 with a 768 cell chunk)
    if (n <= dyn_base) {
        return dyn_base;
    }
    return std::min<uint32_t>(dyn_max, dyn_base + ((n - dyn_base + dyn_chunk - 1)/dyn_chunk)*dyn_chunk);
}

uint32_t llama_kv_cache::dyn_round_down(uint32_t n) const {
    if (n <= dyn_base) {
        return dyn_base;
    }
    if (dyn_chunk == 0) {
        return std::min(n, dyn_max);
    }
    return std::min<uint32_t>(dyn_max, dyn_base + ((n - dyn_base)/dyn_chunk)*dyn_chunk);
}

uint32_t llama_kv_cache::used_cells() const {
    uint32_t n = 0;
    for (const auto & cells : v_cells) {
        n = std::max(n, cells.used_max_p1());
    }
    return n;
}

size_t llama_kv_cache::cell_bytes(bool device_only) const {
    size_t res = 0;
    for (const auto & layer : layers) {
        for (const ggml_tensor * t : { layer.k, layer.v }) {
            if (t && (!device_only || (t->buffer && !ggml_backend_buffer_is_host(t->buffer)))) {
                res += t->nb[1]*t->ne[2];
            }
        }
    }
    return res;
}

size_t llama_kv_cache::layer_bytes(int32_t il) const {
    auto it = map_layer_ids.find(il);
    if (it == map_layer_ids.end()) {
        return 0;
    }
    const auto & layer = layers[it->second];
    if (layer.il != (uint32_t) il) {
        return 0; // the K/V of another layer (reuse): it belongs to that one
    }
    return (layer.k ? ggml_nbytes(layer.k) : 0) + (layer.v ? ggml_nbytes(layer.v) : 0);
}

std::vector<std::pair<int32_t, const ggml_tensor *>> llama_kv_cache::layer_tensors() const {
    std::vector<std::pair<int32_t, const ggml_tensor *>> res;
    for (const auto & layer : layers) {
        for (const ggml_tensor * t : { layer.k, layer.v }) {
            if (t) {
                res.emplace_back((int32_t) layer.il, t);
            }
        }
    }
    return res;
}

bool llama_kv_cache::resize(uint32_t n) {
    return relayout(n, false);
}

bool llama_kv_cache::relayout(uint32_t n, bool force) {
    const uint32_t n_old  = get_size();
    const uint32_t n_used = used_cells();
    if (n == n_old && !force) {
        return true;
    }
    if (n < n_used || layers.empty()) {
        return false;
    }

    const int64_t t0 = ggml_time_us();
    int64_t t_alloc = 0, t_copy = 0, t_free = 0;
    size_t n_grow = 0, n_vmm_new = 0, n_host_new = 0, n_copy = 0;
    // the alloc time by step (docs/DECISIONS.md 59), device and host apart; the backend's own VMM call times come on top (kv_vmm_times)
    kv_alloc_times ta;
    int64_t ht0[4] = {};
    ggml_backend_cpu_reserve_times(ht0);
    kv_vmstat ks0;
    ks0.read();
    kv_copy_stats cs;
    // park_kv and flex_move (park, unpark, move, a flex layer on or off): all or nothing (docs/DECISIONS.md 57): every new
    // buffer is allocated before the first copy, a failure frees them and leaves the K/V where and as it was; a growable
    // buffer that should be there but cannot be made fails it too, with no copy fallback
    const bool atomic = !relayout_target.empty();
    // flex_move: only the layers with a target change, the others keep their buffers as they are
    const bool only_targets = atomic && relayout_targets_only;

    // the buffers of each layer (K and V are separate in a growable layout); a buffer shared by several layers is freed at the end
    std::vector<size_t> owner(ctxs_bufs.bufs.size(), SIZE_MAX);
    std::vector<size_t> n_owners(ctxs_bufs.bufs.size(), 0);
    for (size_t ib = 0; ib < ctxs_bufs.bufs.size(); ++ib) {
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            const auto * b = ctxs_bufs.bufs[ib].second.get();
            if (b && (layers[ikv].k->buffer == b || (layers[ikv].v && layers[ikv].v->buffer == b))) {
                owner[ib] = ikv;
                n_owners[ib]++;
            }
        }
    }
    if (dyn_vmm.size() != layers.size()) {
        dyn_vmm.assign(layers.size(), 0);
    }
    if (dyn_host.size() != layers.size()) {
        dyn_host.assign(layers.size(), 0);
    }
    if (dyn_host_written.size() != 2*layers.size()) {
        dyn_host_written.assign(2*layers.size(), SIZE_MAX); // not known: a growth zeroes all its new rows
    }
    // the buffer type of each layer, read before a shrink frees buffers early
    std::vector<ggml_backend_buffer_type_t> buft_of(layers.size());
    std::vector<uint8_t> on_host(layers.size());
    std::vector<uint8_t> keep(layers.size(), 0); // only_targets: the layer is not touched
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        buft_of[ikv] = ggml_backend_buffer_get_type(layers[ikv].k->buffer);
        on_host[ikv] = ggml_backend_buffer_is_host(layers[ikv].k->buffer);
        // llama_park / flex_move: another buffer type for the layer (the host, or back to the device)
        if (ikv < relayout_target.size() && relayout_target[ikv]) {
            buft_of[ikv] = relayout_target[ikv];
            on_host[ikv] = ggml_backend_buft_is_host(relayout_target[ikv]);
        } else if (only_targets) {
            keep[ikv] = 1;
        }
    }
    // the backend's VMM call times (a device of a layer now or after): a snapshot, the difference goes to the breakdown
    kv_vmm_times_t vmm_times = nullptr;
    for (size_t ikv = 0; ikv < layers.size() && !vmm_times; ++ikv) {
        for (ggml_backend_buffer_type_t b : { buft_of[ikv], ggml_backend_buffer_get_type(layers[ikv].k->buffer) }) {
            if (!vmm_times && b && !ggml_backend_buft_is_host(b)) {
                vmm_times = (kv_vmm_times_t) kv_growable_fn(b, "ggml_backend_vmm_times");
            }
        }
    }
    int64_t vt0[KV_VT_COUNT] = {};
    if (vmm_times) {
        vmm_times(vt0, KV_VT_COUNT);
    }

    // growth in place (docs/DECISIONS.md 58): every layer of a dynamic KV with one stream; on a device a VMM section (the
    // shared arena of the device, a flex layer its own arena so that its VRAM goes with it when it goes off), in host
    // memory a reservation for the max size in pageable memory (the pages are committed as the rows are written)
    const bool growable = dyn_max > 0 && n_stream == 1 && !dyn_vmm_off;
    auto no_growth_why = [&]() -> std::string {
        return dyn_vmm_off ? "LLAMA_KV_NO_VMM is set" : n_stream != 1 ? "the cache has several streams (a stream's rows are not at the end of its buffer)" : "";
    };
    // a layer that ends with an ordinary buffer although its K/V grows: why (logged per layer at the end)
    std::vector<std::string> copy_why(layers.size());
    auto by_copy = [&](size_t ikv, const std::string & why) {
        if (copy_why[ikv].empty()) {
            copy_why[ikv] = why;
        }
    };
    auto is_flex = [&](size_t ikv) { return flex_kv_layers.count(layers[ikv].il) > 0; };
    ggml_backend_buffer_type_t buft_cpu = nullptr;
    if (ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU)) {
        buft_cpu = ggml_backend_dev_buffer_type(cpu);
    }
    // the room of a host reservation for the K or V of a layer at n cells
    auto host_room = [](const ggml_tensor * t, uint32_t cells) {
        const size_t need = t->nb[1]*cells*t->ne[2];
        const uint8_t * base = (const uint8_t *) ggml_backend_buffer_get_base(t->buffer);
        return base && (const uint8_t *) t->data == base && ggml_backend_buffer_get_size(t->buffer) >= need;
    };

    // growable K/V: map more memory at the end first (a host reservation has it already), then the commits (the mappings
    // are not valid before them)
    std::vector<uint8_t> grown(layers.size(), 0);
    if (n > n_old && !force) {
        const int64_t t1 = ggml_time_us();
        std::vector<size_t> vmm_grown;
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            auto & layer = layers[ikv];
            if (dyn_host[ikv]) {
                bool ok = true;
                for (const ggml_tensor * t : { layer.k, layer.v }) {
                    ok = ok && (!t || host_room(t, n));
                }
                if (ok) {
                    grown[ikv] = 1;
                } else {
                    dyn_host[ikv] = 0;
                    by_copy(ikv, "its host reservation is smaller than the new size");
                }
                continue;
            }
            if (!dyn_vmm[ikv]) {
                continue;
            }
            ggml_backend_buffer_type_t buft = buft_of[ikv];
            auto grow = (ggml_backend_buffer_grow_t) kv_growable_fn(buft, "ggml_backend_buffer_grow");
            bool ok = grow != nullptr;
            for (ggml_tensor * t : { layer.k, layer.v }) {
                if (ok && t) {
                    ok = grow(t->buffer, t->nb[1]*n*t->ne[2]);
                }
            }
            if (ok) {
                grown[ikv] = 1;
                vmm_grown.push_back(ikv);
            } else {
                by_copy(ikv, "mapping more VMM memory failed (device memory full?)");
                dyn_vmm[ikv] = 0;
            }
        }
        const int64_t t_mapped = ggml_time_us();
        ta.grow += t_mapped - t1;
        // a commit per grown layer: the first one of an arena commits it, the next ones find nothing pending; a failed commit:
        // the new mappings of that arena are never accessed, its layers grow by copy (the old buffers go at the end)
        for (size_t ikv : vmm_grown) {
            auto commit = (ggml_backend_buffer_grow_commit_t) kv_growable_fn(buft_of[ikv], "ggml_backend_buffer_grow_commit");
            if (commit && commit(layers[ikv].k->buffer)) {
                continue;
            }
            grown[ikv]   = 0;
            dyn_vmm[ikv] = 0;
            by_copy(ikv, "the new VMM mappings could not be committed");
        }
        ta.commit += ggml_time_us() - t_mapped;
        t_alloc += ggml_time_us() - t1;
    }

    // park, unpark (forced, every layer is laid out again): a layer that stays in its host reservation only changes its shape
    // (the park shrinks the K/V to its used cells, the unpark grows it back), nothing is allocated or copied
    if (force && atomic && !only_targets) {
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            if (ikv < relayout_target.size() && relayout_target[ikv]) {
                continue;
            }
            // the same size and not in the park area (which an unpark empties): it stays as it is
            const ggml_backend_buffer_t b = layers[ikv].k->buffer;
            if (n == n_old && !(ggml_backend_buffer_is_cpu_reserve(b) && !dyn_host[ikv])) {
                grown[ikv] = 1;
                continue;
            }
            if (!dyn_host[ikv] || !on_host[ikv]) {
                continue;
            }
            bool ok = true;
            for (const ggml_tensor * t : { layers[ikv].k, layers[ikv].v }) {
                ok = ok && (!t || host_room(t, n));
            }
            grown[ikv] = ok;
        }
    }

    // growable K/V shrinking: the used cells are below n, only the whole free chunks at the top are unmapped (no allocation, no copy);
    // where unmapped chunks keep their memory (HIP), the used rows go to the host and the arena is freed (its VRAM comes back),
    // the layer gets a new section below; a host reservation keeps its address range (only the shape changes)
    std::vector<std::vector<uint8_t>> staged(2*layers.size());
    std::vector<uint8_t> via_host(layers.size(), 0);
    size_t n_via_host = 0;
    size_t n_lost_vmm = 0, n_on_cpu = 0; // of those: no new section, an ordinary device buffer / the CPU instead
    if (n < n_old && !force) {
        const int64_t t1 = ggml_time_us();
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            if (dyn_host[ikv]) {
                grown[ikv] = 1;
                continue;
            }
            if (!dyn_vmm[ikv]) {
                continue;
            }
            auto & layer = layers[ikv];
            auto keeps = (ggml_backend_vmm_unmap_keeps_memory_t) kv_growable_fn(buft_of[ikv], "ggml_backend_vmm_unmap_keeps_memory");
            if (keeps && keeps(layer.k->buffer)) {
                int i = 0;
                for (ggml_tensor * t : { layer.k, layer.v }) {
                    auto & h = staged[2*ikv + i++];
                    if (t && n_used > 0) {
                        h.resize(t->nb[1]*n_used*t->ne[2]);
                        ggml_backend_tensor_get(t, h.data(), 0, h.size());
                    }
                }
                via_host[ikv] = 1;
                n_via_host++;
                continue;
            }
            auto shrink = (ggml_backend_buffer_shrink_t) kv_growable_fn(buft_of[ikv], "ggml_backend_buffer_shrink");
            bool ok = shrink != nullptr;
            for (ggml_tensor * t : { layer.k, layer.v }) {
                if (ok && t) {
                    ok = shrink(t->buffer, t->nb[1]*n*t->ne[2]);
                }
            }
            if (ok) {
                grown[ikv] = 1;
            } else {
                by_copy(ikv, "unmapping the VMM chunks above the new size failed");
                dyn_vmm[ikv] = 0;
            }
        }
        // their buffers go before the new sections are made: the arena and its VRAM go with its last section
        for (size_t ib = 0; ib < ctxs_bufs.bufs.size(); ++ib) {
            if (owner[ib] != SIZE_MAX && via_host[owner[ib]] && n_owners[ib] == 1) {
                ctxs_bufs.bufs[ib].second.reset();
            }
        }
        t_free += ggml_time_us() - t1;
    }

    // the layers that get new buffers here
    auto rebuilt = [&](size_t ikv) { return !grown[ikv] && !keep[ikv]; };

    // growable layout on a device: one arena for the non-flex layers of a device and one for each flex layer (the tested
    // VMM pattern); the address space is virtual, so it is reserved with room for any chunk alignment (64 MiB per section)
    struct vmm_arena {
        ggml_backend_buffer_type_t buft = nullptr;
        void * arena = nullptr;
        size_t align = 0;
        size_t next  = 0;
    };
    std::vector<vmm_arena> arenas;
    std::vector<size_t> arena_of(layers.size(), SIZE_MAX);
    // the creator reference of the arenas, also on the early returns; they live on with their buffers (the address range and
    // its VRAM go with the last one)
    struct arenas_guard {
        std::vector<vmm_arena> & arenas;
        ~arenas_guard() {
            for (auto & ar : arenas) {
                auto arena_free = (ggml_backend_vmm_arena_free_t) kv_growable_fn(ar.buft, "ggml_backend_vmm_arena_free");
                if (arena_free && ar.arena) {
                    arena_free(ar.arena);
                }
            }
        }
    } arenas_release { arenas };
    const int64_t t_arena0 = ggml_time_us();
    if (growable) {
        // the arena key: the buffer type, and the layer for a flex layer (SIZE_MAX: the shared one)
        typedef std::pair<ggml_backend_buffer_type_t, size_t> arena_key;
        std::map<arena_key, size_t> want;
        std::vector<arena_key> key_of(layers.size());
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            const auto & layer = layers[ikv];
            if (on_host[ikv] || !rebuilt(ikv)) {
                continue;
            }
            key_of[ikv] = { buft_of[ikv], is_flex(ikv) ? ikv : SIZE_MAX };
            for (const ggml_tensor * t : { layer.k, layer.v }) {
                if (t) {
                    want[key_of[ikv]] += t->nb[1]*dyn_max*t->ne[2] + (64u << 20);
                }
            }
        }
        std::map<arena_key, size_t> idx;
        for (const auto & [key, size] : want) {
            ggml_backend_buffer_type_t buft = key.first;
            auto arena_new   = (ggml_backend_vmm_arena_new_t)       kv_growable_fn(buft, "ggml_backend_vmm_arena_new");
            auto arena_align = (ggml_backend_vmm_arena_alignment_t) kv_growable_fn(buft, "ggml_backend_vmm_arena_alignment");
            void * arena = arena_new && arena_align ? arena_new(buft, size) : nullptr;
            if (arena) {
                idx[key] = arenas.size();
                arenas.push_back({ buft, arena, arena_align(arena), 0 });
                continue;
            }
            const std::string why = arena_new && arena_align
                ? format("the VMM address range of %.0f MiB on %s could not be reserved", size / 1048576.0, ggml_backend_buft_name(buft))
                : format("%s has no growable (VMM) buffers", ggml_backend_buft_name(buft));
            if (atomic && arena_new && arena_align) {
                LLAMA_LOG_ERROR("%s: %s: the K/V does not go there (no copy fallback for a park, unpark, move or flex move)\n", __func__, why.c_str());
                return false;
            }
            for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
                if (!on_host[ikv] && rebuilt(ikv) && key_of[ikv] == key) {
                    by_copy(ikv, why);
                }
            }
        }
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            if (!on_host[ikv] && rebuilt(ikv)) {
                auto it = idx.find(key_of[ikv]);
                arena_of[ikv] = it != idx.end() ? it->second : SIZE_MAX;
            }
        }
    }
    ta.arena += ggml_time_us() - t_arena0;
    t_alloc  += ggml_time_us() - t_arena0;

    // the sections of the layers that get a new growable buffer, then one commit per arena: no access before it
    std::vector<std::vector<ggml_backend_buffer_ptr>> bufs_section(layers.size());
    {
        const int64_t t1 = ggml_time_us();
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            const auto & layer = layers[ikv];
            if (arena_of[ikv] == SIZE_MAX) {
                continue;
            }
            auto & ar = arenas[arena_of[ikv]];
            auto arena_buffer = (ggml_backend_vmm_arena_buffer_t) kv_growable_fn(ar.buft, "ggml_backend_vmm_arena_buffer");
            for (const ggml_tensor * t : { layer.k, layer.v }) {
                if (!t) {
                    continue;
                }
                const size_t max_bytes = t->nb[1]*dyn_max*t->ne[2];
                ggml_backend_buffer_ptr b(arena_buffer ? arena_buffer(ar.arena, ar.next, t->nb[1]*n*t->ne[2], max_bytes) : nullptr);
                ar.next += ar.align*((max_bytes + ar.align - 1)/ar.align);
                if (!b) {
                    bufs_section[ikv].clear();
                    if (atomic) {
                        LLAMA_LOG_ERROR("%s: layer %u: no growable (VMM) buffer on %s: the K/V does not go there (no copy fallback for a park, unpark, move or flex move)\n",
                            __func__, layer.il, ggml_backend_buft_name(ar.buft));
                        return false;
                    }
                    by_copy(ikv, format("no VMM section on %s (device memory full?)", ggml_backend_buft_name(ar.buft)));
                    break;
                }
                bufs_section[ikv].push_back(std::move(b));
            }
        }
        const int64_t t_sections = ggml_time_us();
        ta.sections += t_sections - t1;
        // a failed commit: the sections of that arena are freed unaccessed, its layers get ordinary buffers and a copy
        for (size_t ia = 0; ia < arenas.size(); ++ia) {
            auto & ar = arenas[ia];
            auto commit = (ggml_backend_vmm_arena_commit_t) kv_growable_fn(ar.buft, "ggml_backend_vmm_arena_commit");
            if (commit && commit(ar.arena)) {
                continue;
            }
            if (atomic) {
                LLAMA_LOG_ERROR("%s: the new K/V sections on %s could not be committed: the K/V does not go there (no copy fallback for a park, unpark, move or flex move)\n",
                    __func__, ggml_backend_buft_name(ar.buft));
                return false;
            }
            for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
                if (arena_of[ikv] == ia && !bufs_section[ikv].empty()) {
                    bufs_section[ikv].clear();
                    by_copy(ikv, format("the new VMM sections on %s could not be committed", ggml_backend_buft_name(ar.buft)));
                }
            }
        }
        ta.commit += ggml_time_us() - t_sections;
        t_alloc += ggml_time_us() - t1;
    }

    // park (docs/DECISIONS.md 59): the K/V of the layers that go to the host does not grow there, its size is known now: one
    // fresh host area of exactly that size for all of them (no reservation for the max size per layer), one context for their
    // tensors; only the used rows are copied into it (the rest of it is zero as mapped)
    const bool park_area = atomic && relayout_park;
    std::vector<size_t> area_off(2*layers.size(), SIZE_MAX);
    ggml_context_ptr area_ctx;
    ggml_backend_buffer_ptr area_buf;
    size_t n_area_layers = 0;
    size_t area_bytes = 0;
    if (park_area) {
        size_t size = 0;
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            if (!rebuilt(ikv) || !on_host[ikv] || ikv >= relayout_target.size() || !relayout_target[ikv]) {
                continue;
            }
            int i = 0;
            for (const ggml_tensor * t : { layers[ikv].k, layers[ikv].v }) {
                if (t) {
                    area_off[2*ikv + i] = size;
                    size += GGML_PAD(t->nb[1]*n*t->ne[2], 256);
                }
                i++;
            }
            n_area_layers++;
        }
        if (n_area_layers > 0) {
            area_bytes = size;
            const int64_t t1 = ggml_time_us();
            ggml_init_params params = {
                /*.mem_size   =*/ size_t(n_area_layers*2u*(1 + n_stream)*ggml_tensor_overhead()),
                /*.mem_buffer =*/ NULL,
                /*.no_alloc   =*/ true,
            };
            area_ctx.reset(ggml_init(params));
            area_buf.reset(area_ctx ? ggml_backend_cpu_buffer_reserve(size) : nullptr);
            ta.host_map += ggml_time_us() - t1;
            t_alloc     += ggml_time_us() - t1;
            if (!area_buf) {
                LLAMA_LOG_ERROR("%s: the host area of %.0f MiB for the parked K/V could not be mapped: nothing moved\n", __func__, size / 1048576.0);
                return false;
            }
        }
    }
    // the pages the copy writes into fresh host memory, faulted in alongside it (kv_host_prefault)
    kv_host_prefault prefault;

    const uint32_t n_rows = std::min(n_used, n);

    // the copy fallback (no arena on the device) from a device buffer shared by several layers (the K/V as loaded): the used
    // rows of its layers go to the host and the shared buffer is freed before the new buffers, so the device holds one layer's
    // new K/V at a time on top of the rest instead of the whole old and the whole new K/V (the arena path is unchanged)
    std::vector<uint8_t> staged_shared(layers.size(), 0);
    size_t n_staged_bufs = 0;
    if (n_stream == 1 && !atomic) {
        for (size_t ib = 0; ib < ctxs_bufs.bufs.size(); ++ib) {
            const ggml_backend_buffer_t b = ctxs_bufs.bufs[ib].second.get();
            if (!b || n_owners[ib] <= 1 || ggml_backend_buffer_is_host(b)) {
                continue;
            }
            std::vector<size_t> own;
            bool all = true;
            for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
                if (layers[ikv].k->buffer != b && !(layers[ikv].v && layers[ikv].v->buffer == b)) {
                    continue;
                }
                own.push_back(ikv);
                if (!rebuilt(ikv) || !bufs_section[ikv].empty() || arena_of[ikv] != SIZE_MAX || via_host[ikv] || on_host[ikv]) {
                    all = false;
                }
            }
            if (!all || own.empty()) {
                continue;
            }
            for (size_t ikv : own) {
                int i = 0;
                for (ggml_tensor * t : { layers[ikv].k, layers[ikv].v }) {
                    auto & h = staged[2*ikv + i++];
                    if (t && n_rows > 0) {
                        h.resize(t->nb[1]*n_rows);
                        ggml_backend_tensor_get(t, h.data(), 0, h.size());
                    }
                }
                staged_shared[ikv] = 1;
            }
            ctxs_bufs.bufs[ib].second.reset();
            n_staged_bufs++;
        }
        if (n_staged_bufs > 0) {
            LLAMA_LOG_INFO("%s: copy fallback: %zu shared K/V buffers freed first (%u used rows of their layers through the host)\n", __func__,
                n_staged_bufs, n_rows);
        }
    }

    // the new buffers of a layer that is not grown in place: allocated (prepare), then the used rows are copied and the old
    // buffers freed (commit); null if they cannot be allocated
    struct layer_new {
        ggml_context_ptr ctx;
        kv_layer nl;
        std::vector<ggml_backend_buffer_ptr> bufs;
        bool vmm  = false;
        bool host = false; // a host reservation for the max size
        bool area = false; // in the park area (its context and buffer are area_ctx, area_buf)
    };
    // the rows the copy writes into a fresh host tensor, for the prefault (only where every layer is prepared before the copy)
    auto prefault_rows = [&](const ggml_tensor * t, bool trans) {
        if (!atomic || n_rows == 0) {
            return;
        }
        for (uint32_t s = 0; s < n_stream; ++s) {
            prefault.add((uint8_t *) t->data + s*t->nb[2], trans ? t->nb[2] : t->nb[1]*n_rows);
        }
    };
    auto prepare = [&](size_t ikv) -> std::unique_ptr<layer_new> {
        const auto & layer = layers[ikv];
        ggml_backend_buffer_type_t buft = buft_of[ikv];
        const int64_t t1 = ggml_time_us();
        ggml_init_params params = {
            /*.mem_size   =*/ size_t(2u*(1 + n_stream)*ggml_tensor_overhead()),
            /*.mem_buffer =*/ NULL,
            /*.no_alloc   =*/ true,
        };
        auto p = std::make_unique<layer_new>();
        p->area = area_buf && area_off[2*ikv] != SIZE_MAX;
        if (!p->area) {
            p->ctx.reset(ggml_init(params));
            if (!p->ctx) {
                return nullptr;
            }
        }
        ggml_context * ctx = p->area ? area_ctx.get() : p->ctx.get();
        kv_layer & nl = p->nl;
        nl = layer;
        nl.k_stream.clear();
        nl.v_stream.clear();
        for (ggml_tensor ** pt : { &nl.k, &nl.v }) {
            ggml_tensor * t = *pt;
            if (!t) {
                continue;
            }
            *pt = ggml_new_tensor_3d(ctx, t->type, t->ne[0], n, t->ne[2]);
            ggml_set_name(*pt, t->name);
        }
        for (uint32_t s = 0; s < n_stream; ++s) {
            nl.k_stream.push_back(nl.k ? ggml_view_2d(ctx, nl.k, nl.k->ne[0], n, nl.k->nb[1], s*nl.k->nb[2]) : nullptr);
            nl.v_stream.push_back(nl.v ? ggml_view_2d(ctx, nl.v, nl.v->ne[0], n, nl.v->nb[1], s*nl.v->nb[2]) : nullptr);
        }
        auto views_init = [&]() {
            for (uint32_t s = 0; s < n_stream; ++s) {
                ggml_backend_view_init(nl.k_stream[s]);
                if (nl.v_stream[s]) {
                    ggml_backend_view_init(nl.v_stream[s]);
                }
            }
        };
        auto unalloc = [&]() {
            for (ggml_tensor * t : { nl.k, nl.v }) {
                if (t) {
                    t->buffer = nullptr;
                    t->data   = nullptr;
                }
            }
        };

        // park: K and V in the park area, the size they have now (the area is fresh: zero, faulted in by the prefault)
        if (p->area) {
            int i = 0;
            for (ggml_tensor * t : { nl.k, nl.v }) {
                const size_t off = area_off[2*ikv + i++];
                if (t && ggml_backend_tensor_alloc(area_buf.get(), t, (char *) ggml_backend_buffer_get_base(area_buf.get()) + off) != GGML_STATUS_SUCCESS) {
                    LLAMA_LOG_ERROR("%s: layer %u: its K/V does not fit the park area: nothing moved\n", __func__, layer.il);
                    return nullptr;
                }
            }
            views_init();
            prefault_rows(nl.k, false);
            if (nl.v) {
                prefault_rows(nl.v, v_trans);
            }
            t_alloc += ggml_time_us() - t1;
            return p;
        }

        // on a device with growable buffers: K and V each in a section of its arena, sized for the max context
        std::vector<ggml_backend_buffer_ptr> & bufs_layer = p->bufs;
        if (!bufs_section[ikv].empty()) {
            size_t ib = 0;
            for (ggml_tensor * t : { nl.k, nl.v }) {
                if (!t) {
                    continue;
                }
                ggml_backend_buffer_ptr b(std::move(bufs_section[ikv][ib++]));
                if (ggml_backend_tensor_alloc(b.get(), t, ggml_backend_buffer_get_base(b.get())) != GGML_STATUS_SUCCESS) {
                    bufs_layer.clear();
                    break;
                }
                // no clear: the commit zeroed every new mapping of the section (its first access)
                bufs_layer.push_back(std::move(b));
            }
            if (bufs_layer.empty() && atomic) {
                LLAMA_LOG_ERROR("%s: layer %u: no growable (VMM) buffer on %s: the K/V does not go there (no copy fallback for a park, unpark, move or flex move)\n",
                    __func__, layer.il, ggml_backend_buft_name(buft));
                return nullptr;
            }
            if (bufs_layer.empty()) {
                unalloc(); // a failed growable allocation leaves the tensors unallocated
                by_copy(ikv, "its K/V tensor does not fit its VMM section");
            } else {
                views_init();
            }
        }
        p->vmm = !bufs_layer.empty();

        // in host memory: K and V each in a reservation for the max context, fresh from the OS (pageable, zero, committed as
        // written: nothing is cleared, the copy faults in only the used rows); a growth then only changes their shape
        if (bufs_layer.empty() && on_host[ikv] && growable && buft_cpu) {
            for (ggml_tensor * t : { nl.k, nl.v }) {
                if (!t) {
                    continue;
                }
                const size_t max_bytes = t->nb[1]*dyn_max*t->ne[2];
                const int64_t tm = ggml_time_us();
                ggml_backend_buffer_ptr b(ggml_backend_cpu_buffer_reserve(max_bytes));
                ta.host_map += ggml_time_us() - tm;
                if (!b || ggml_backend_tensor_alloc(b.get(), t, ggml_backend_buffer_get_base(b.get())) != GGML_STATUS_SUCCESS) {
                    bufs_layer.clear();
                    unalloc();
                    if (atomic) {
                        LLAMA_LOG_ERROR("%s: layer %u: the host reservation of %.0f MiB for its K/V failed: nothing moved\n", __func__, layer.il, max_bytes / 1048576.0);
                        return nullptr;
                    }
                    by_copy(ikv, format("the host reservation of %.0f MiB failed", max_bytes / 1048576.0));
                    break;
                }
                bufs_layer.push_back(std::move(b));
            }
            if (!bufs_layer.empty()) {
                views_init();
                p->host = true;
                prefault_rows(nl.k, false);
                if (nl.v) {
                    prefault_rows(nl.v, v_trans);
                }
            }
        }

        if (bufs_layer.empty()) {
            if (dyn_max > 0) {
                // it grows by copy from now on: why (the WARN per layer at the end)
                if (!growable) {
                    by_copy(ikv, no_growth_why());
                } else if (on_host[ikv] && !buft_cpu) {
                    by_copy(ikv, "no CPU buffer type for a host reservation");
                } else if (!on_host[ikv] && arena_of[ikv] == SIZE_MAX) {
                    by_copy(ikv, format("%s has no growable (VMM) buffers", ggml_backend_buft_name(buft)));
                }
            }
            const int64_t tb = ggml_time_us();
            ggml_backend_buffer_ptr b(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft));
            (on_host[ikv] ? ta.host_buf : ta.dev_buf) += ggml_time_us() - tb;
            if (via_host[ikv] || staged_shared[ikv]) {
                // the old K/V is gone (its range or the shared buffer was freed): an ordinary device buffer, else the CPU; stop
                // only if both fail
                if (b) {
                    n_lost_vmm += via_host[ikv];
                } else {
                    b.reset(buft_cpu ? ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft_cpu) : nullptr);
                    if (!b) {
                        GGML_ABORT("layer %u: the K/V was freed for the shrink and no buffer for %u cells could be allocated, "
                            "neither on %s nor on the CPU", layer.il, n, ggml_backend_buft_name(buft));
                    }
                    n_on_cpu++;
                }
            }
            if (!b) {
                LLAMA_LOG_ERROR("%s: layer %u: failed to allocate %s for %u cells\n", __func__, layer.il, ggml_backend_buft_name(buft), n);
                return nullptr;
            }
            const int64_t tz = ggml_time_us();
            ggml_backend_buffer_clear(b.get(), 0);
            (ggml_backend_buffer_is_host(b.get()) ? ta.host_zero : ta.dev_zero) += ggml_time_us() - tz;
            bufs_layer.push_back(std::move(b));
        }
        t_alloc += ggml_time_us() - t1;
        return p;
    };

    // all or nothing (park_kv, flex_move): the new buffers of every layer first; a failure frees them, the K/V stays as it was
    std::vector<std::unique_ptr<layer_new>> prepared(layers.size());
    if (atomic) {
        for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
            if (!rebuilt(ikv)) {
                continue;
            }
            prepared[ikv] = prepare(ikv);
            if (!prepared[ikv]) {
                LLAMA_LOG_ERROR("%s: the K/V of layer %u does not fit %s: nothing moved, the K/V stays where it is\n", __func__,
                    layers[ikv].il, ggml_backend_buft_name(buft_of[ikv]));
                return false;
            }
        }
    }
    // every new buffer is there: the prefault of the fresh host pages runs alongside the copy below
    prefault.start();
    std::vector<uint8_t> in_area(layers.size(), 0);
    size_t n_area = 0;

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs_new;
    bufs_new.reserve(2*layers.size());
    size_t n_copied = 0;
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        auto & layer = layers[ikv];
        if (keep[ikv]) {
            continue; // its buffers are carried over below
        }

        // grown or shrunk in place above: the tensors keep their address and content (no transient copy), only their shape changes
        if (grown[ikv]) {
            const int64_t t1 = ggml_time_us();
            int iw = 0;
            for (ggml_tensor * t : { layer.k, layer.v }) {
                const int i = iw++;
                if (!t) {
                    continue;
                }
                const size_t old_bytes = ggml_nbytes(t);
                t->ne[1] = n;
                t->nb[2] = t->nb[1]*n;
                t->nb[3] = t->nb[2]*t->ne[2];
                const size_t new_bytes = ggml_nbytes(t);
                if (new_bytes <= old_bytes) {
                    continue;
                }
                // a host reservation is zero as mapped: only the new rows it held before (a shrink in place left them as they
                // were) are zeroed, the rest is fresh (docs/DECISIONS.md 60)
                size_t zero_end = new_bytes;
                if (dyn_host[ikv]) {
                    size_t & written = dyn_host_written[2*ikv + i];
                    zero_end = std::min(new_bytes, std::max(written, old_bytes));
                    ta.host_fresh_bytes += new_bytes - zero_end;
                    written = std::max(written, new_bytes);
                }
                if (zero_end > old_bytes) {
                    const int64_t tz = ggml_time_us();
                    ggml_backend_tensor_memset(t, 0, old_bytes, zero_end - old_bytes);
                    if (ggml_backend_buffer_is_host(t->buffer)) {
                        ta.host_zero += ggml_time_us() - tz;
                        ta.host_zero_bytes += zero_end - old_bytes;
                    } else {
                        ta.dev_zero += ggml_time_us() - tz;
                    }
                }
            }
            for (auto * views : { &layer.k_stream, &layer.v_stream }) {
                for (ggml_tensor * v : *views) {
                    if (v) {
                        v->ne[1] = n;
                        v->nb[2] = v->nb[1]*n;
                        v->nb[3] = v->nb[2];
                    }
                }
            }
            t_alloc += ggml_time_us() - t1;
            n_grow++;
            continue; // its buffers are carried over below
        }

        std::unique_ptr<layer_new> p = atomic ? std::move(prepared[ikv]) : prepare(ikv);
        if (!p) {
            return false;
        }
        kv_layer & nl = p->nl;
        dyn_vmm[ikv]  = p->vmm;
        dyn_host[ikv] = p->host;
        in_area[ikv] = p->area;
        if (p->host) {
            // a fresh reservation: only its tensor can be written from now on, above it the pages stay zero as mapped
            dyn_host_written[2*ikv + 0] = nl.k ? ggml_nbytes(nl.k) : 0;
            dyn_host_written[2*ikv + 1] = nl.v ? ggml_nbytes(nl.v) : 0;
        }
        if (p->area) {
            n_area++;
        } else if (p->vmm) {
            n_vmm_new++;
        } else if (p->host) {
            n_host_new++;
        } else {
            n_copy++;
        }

        // the used rows of each stream, through the backend (device-internal copy on the same GPU, memcpy on the host)
        const int64_t t2 = ggml_time_us();
        const int64_t host_wait0 = ta.host_wait;
        for (int i = 0; i < 2 && n_rows > 0; ++i) {
            ggml_tensor * src = i == 0 ? layer.k : layer.v;
            ggml_tensor * dst = i == 0 ? nl.k : nl.v;
            if (!src) {
                continue;
            }
            // a transposed V (flash attention off) has a cell in every row: all of it (its size does not change then)
            const uint32_t rows = i == 1 && v_trans ? (uint32_t) src->ne[1] : n_rows;
            GGML_ASSERT(rows <= dst->ne[1]);
            // the arena was freed above: the used rows come back from the host
            if (via_host[ikv] || staged_shared[ikv]) {
                const auto & h = staged[2*ikv + i];
                if (!h.empty()) {
                    const int64_t tc = ggml_time_us();
                    ggml_backend_tensor_set(dst, h.data(), 0, h.size());
                    cs.add(h.size(), ggml_time_us() - tc, ggml_backend_buffer_is_host(dst->buffer));
                    n_copied += h.size();
                }
                continue;
            }
            for (uint32_t s = 0; s < n_stream; ++s) {
                ggml_tensor vs = *src;
                ggml_tensor vd = *dst;
                for (ggml_tensor * v : { &vs, &vd }) {
                    v->ne[1] = rows;
                    v->ne[2] = 1;
                    v->nb[2] = v->nb[1]*rows;
                    v->nb[3] = v->nb[2];
                    v->view_src  = nullptr;
                    v->view_offs = 0;
                }
                vs.data = (char *) src->data + s*src->nb[2];
                vd.data = (char *) dst->data + s*dst->nb[2];
                if (ggml_backend_buffer_is_host(dst->buffer)) {
                    const int64_t tw = ggml_time_us();
                    prefault.wait(vd.data, ggml_nbytes(&vd));
                    ta.host_wait += ggml_time_us() - tw;
                }
                const int64_t tc = ggml_time_us();
                ggml_backend_tensor_copy(&vs, &vd);
                cs.add(ggml_nbytes(&vs), ggml_time_us() - tc, ggml_backend_buffer_is_host(dst->buffer));
                n_copied += ggml_nbytes(&vs);
            }
        }
        t_copy += ggml_time_us() - t2 - (ta.host_wait - host_wait0);

        const int64_t t3 = ggml_time_us();
        for (size_t ib = 0; ib < ctxs_bufs.bufs.size(); ++ib) {
            if (owner[ib] == ikv && n_owners[ib] == 1) {
                ctxs_bufs.bufs[ib].second.reset();
            }
        }
        t_free += ggml_time_us() - t3;

        layer = nl;
        if (p->area) {
            continue; // the park area and its context go over once, below
        }
        bufs_new.emplace_back(std::move(p->ctx), std::move(p->bufs[0]));
        for (size_t i = 1; i < p->bufs.size(); ++i) {
            bufs_new.emplace_back(nullptr, std::move(p->bufs[i]));
        }
    }

    const int64_t tj = ggml_time_us();
    prefault.join();
    ta.host_wait += ggml_time_us() - tj;
    t_alloc += ta.host_wait;
    if (area_buf && n_area > 0) {
        bufs_new.emplace_back(std::move(area_ctx), std::move(area_buf));
    }

    const int64_t t4 = ggml_time_us();
    // the buffers the layers still use (grown in place, not touched) go over with their contexts; the rest (the old buffers
    // of the rebuilt layers, a shared buffer none of them uses any more) are freed here
    for (auto & cb : ctxs_bufs.bufs) {
        if (!cb.second) {
            continue;
        }
        bool used = false;
        for (const auto & layer : layers) {
            used = used || layer.k->buffer == cb.second.get() || (layer.v && layer.v->buffer == cb.second.get());
        }
        if (used) {
            bufs_new.emplace_back(std::move(cb.first), std::move(cb.second));
        }
    }
    ctxs_bufs.bufs = std::move(bufs_new);
    // where each flex layer's K buffer is now
    for (auto & [il, fk] : flex_kv_layers) {
        const auto it = map_layer_ids.find(il);
        if (it == map_layer_ids.end()) {
            continue;
        }
        for (size_t ib = 0; ib < ctxs_bufs.bufs.size(); ++ib) {
            if (ctxs_bufs.bufs[ib].second.get() == layers[it->second].k->buffer) {
                fk.buf_idx = ib;
                break;
            }
        }
    }

    t_free += ggml_time_us() - t4;

    for (uint32_t s = 0; s < n_stream; ++s) {
        v_cells[s].resize_keep(n);
        if (v_heads[s] >= n) {
            v_heads[s] = 0;
        }
    }
    if (!only_targets) {
        n_resize++; // a flex move: the context handles it as before (its placement changed), no new reservation
    }

    if (n_lost_vmm > 0 || n_on_cpu > 0) {
        LLAMA_LOG_ERROR("%s: the VMM range was freed for the shrink, but %zu of %zu layers got no new section: %zu restored by copy into "
            "ordinary device buffers, %zu kept on the CPU (no device memory; they stay there)\n", __func__,
            n_lost_vmm + n_on_cpu, n_via_host, n_lost_vmm, n_on_cpu);
    }
    // a layer whose K/V grows but cannot grow in place: a WARN per layer with where its K/V is and why (no silent copy path)
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        if (dyn_max == 0 || dyn_vmm[ikv] || dyn_host[ikv] || keep[ikv] || in_area[ikv]) { // parked: its K/V does not grow
            continue;
        }
        const ggml_backend_buffer_t b = layers[ikv].k->buffer;
        LLAMA_LOG_WARN("%s: layer %u: its K/V (%s, %s%s) cannot grow in place, it grows by copy: %s\n", __func__, layers[ikv].il,
            b ? ggml_backend_buffer_name(b) : "-", b && ggml_backend_buffer_is_host(b) ? "host memory" : "device memory",
            is_flex(ikv) ? ", a flex layer" : "", copy_why[ikv].empty() ? "no growable buffer was made for it" : copy_why[ikv].c_str());
    }
    if (only_targets) {
        return true;
    }
    const std::string parked = n_area > 0 ? format("; %zu parked in one host area of %.0f MiB", n_area, area_bytes / 1048576.0) : std::string();
    LLAMA_LOG_INFO("%s: KV %u -> %u cells (%u used, %.2f MiB copied in %zu copies; layers: %zu %s in place, %zu new growable (%zu device, %zu host), %zu new by copy%s; %zu with the VMM range freed), %.1f ms: alloc %.1f, copy %.1f, free %.1f\n",
        __func__, n_old, n, n_used, n_copied / 1024.0 / 1024.0, cs.n, n_grow, n < n_old ? "shrunk" : "grown", n_vmm_new + n_host_new, n_vmm_new, n_host_new,
        n_copy, parked.c_str(), n_via_host, (ggml_time_us() - t0) / 1000.0, t_alloc / 1000.0, t_copy / 1000.0, t_free / 1000.0);

    // the alloc and free times by step (docs/DECISIONS.md 59): what this relayout spent them on, device and host apart, and the
    // backend's VMM calls inside them (a backend without those times: only the steps)
    int64_t ht1[4] = {};
    ggml_backend_cpu_reserve_times(ht1);
    auto ms = [](int64_t us) { return us / 1000.0; };
    std::string vmm = "no per-call times from the backend";
    if (vmm_times) {
        int64_t vt1[KV_VT_COUNT] = {};
        vmm_times(vt1, KV_VT_COUNT);
        int64_t d[KV_VT_COUNT];
        for (int i = 0; i < KV_VT_COUNT; ++i) {
            d[i] = vt1[i] - vt0[i];
        }
        vmm = format("reserve %.1f, create %.1f, map %.1f, access %.1f (%lld chunks), barrier %.1f, wait %.1f, zero %.1f, sync %.1f, "
            "barrier free %.1f; freeing: sync %.1f, unmap %.1f, release %.1f, address free %.1f (%lld chunks)",
            ms(d[KV_VT_RESERVE]), ms(d[KV_VT_CREATE]), ms(d[KV_VT_MAP]), ms(d[KV_VT_ACCESS]), (long long) d[KV_VT_N_MAP], ms(d[KV_VT_BARRIER]),
            ms(d[KV_VT_WAIT]), ms(d[KV_VT_ZERO]), ms(d[KV_VT_SYNC]), ms(d[KV_VT_BARRIER_FREE]), ms(d[KV_VT_SYNC_FREE]), ms(d[KV_VT_UNMAP]),
            ms(d[KV_VT_RELEASE]), ms(d[KV_VT_ADDR_FREE]), (long long) d[KV_VT_N_UNMAP]);
    }
    LLAMA_LOG_INFO("%s: alloc %.1f ms: device: arenas %.1f, sections %.1f, growth %.1f, commits %.1f, ordinary buffers %.1f, zeroing %.1f; "
        "host: areas mapped %.1f (%lld), ordinary buffers %.1f, zeroing %.1f (%.0f MiB; %.0f MiB of new rows fresh, not zeroed), copy waiting for the prefault %.1f (%.0f MiB by %d threads, "
        "%.1f ms alongside the copy); other %.1f | VMM calls (ms): %s | host areas unmapped: %.1f ms (%lld)\n", __func__,
        ms(t_alloc), ms(ta.arena), ms(ta.sections), ms(ta.grow), ms(ta.commit), ms(ta.dev_buf), ms(ta.dev_zero),
        ms(ta.host_map), (long long) (ht1[2] - ht0[2]), ms(ta.host_buf), ms(ta.host_zero), ta.host_zero_bytes / 1048576.0, ta.host_fresh_bytes / 1048576.0, ms(ta.host_wait), prefault.bytes / 1048576.0,
        prefault.n_threads, prefault.ms(), ms(std::max<int64_t>(0, t_alloc - ta.sum())), vmm.c_str(), ms(ht1[1] - ht0[1]), (long long) (ht1[3] - ht0[3]));

    // the copies (docs/DECISIONS.md 60): how many the K/V went in, their sizes and speed, the slowest one, and what the kernel
    // did with memory meanwhile (a slow copy into host memory next to page faults, compaction, reclaim or swap shows here)
    kv_vmstat ks1;
    ks1.read();
    auto gbs = [](size_t b, int64_t us) { return us > 0 ? b / (us * 1e3) : 0.0; };
    LLAMA_LOG_INFO("%s: copy %.1f ms: %zu copies (%zu into host memory) of %.2f-%.2f MiB, %.0f MiB at %.2f GB/s, the slowest %.1f ms "
        "(%.2f MiB, %.2f GB/s); prefault %.0f MiB at %.2f GB/s | %s\n", __func__,
        ms(cs.us), cs.n, cs.n_host, cs.n ? cs.min_b / 1048576.0 : 0.0, cs.max_b / 1048576.0, cs.bytes / 1048576.0, gbs(cs.bytes, cs.us),
        ms(cs.slow_us), cs.slow_b / 1048576.0, gbs(cs.slow_b, cs.slow_us), prefault.bytes / 1048576.0,
        gbs(prefault.bytes, (int64_t) (prefault.ms() * 1000.0)), ks1.since(ks0).c_str());
    return true;
}

//
// llama_kv_cache_context
//

llama_kv_cache_context::llama_kv_cache_context(llama_memory_status status) : status(status) {}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv) {
    n_kv = kv->get_size();

    // worst case for graph reservation, only a unified cache splits into per-sequence lists
    n_kv_rows = kv->get_n_stream() == 1 ? n_kv : 0;

    const uint32_t n_stream = kv->get_n_stream();

    // create a dummy slot info - the actual data is irrelevant. we just need to build the graph
    sinfos.resize(1);
    sinfos[0].s0 = 0;
    sinfos[0].s1 = n_stream - 1;
    sinfos[0].idxs.resize(n_stream);
    for (uint32_t s = 0; s < n_stream; ++s) {
        sinfos[0].strm.push_back(s);
        sinfos[0].idxs[s].resize(1, 0);
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_context * lctx,
        bool do_shift,
        stream_copy_info sc_info) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), lctx(lctx), do_shift(do_shift), sc_info(std::move(sc_info)) {
    if (!do_shift && this->sc_info.empty()) {
        status = LLAMA_MEMORY_STATUS_NO_UPDATE;
    }
}

llama_kv_cache_context::llama_kv_cache_context(
        llama_kv_cache * kv,
        llama_kv_cache::slot_info_vec_t sinfos,
        std::vector<llama_ubatch> ubatches) : status(LLAMA_MEMORY_STATUS_SUCCESS), kv(kv), sinfos(std::move(sinfos)), ubatches(std::move(ubatches)) {
}

llama_kv_cache_context::~llama_kv_cache_context() = default;

bool llama_kv_cache_context::next() {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    if (++i_cur >= ubatches.size()) {
        return false;
    }

    return true;
}

bool llama_kv_cache_context::apply() {
    assert(!llama_memory_status_is_fail(status));

    // no ubatches -> this is a KV cache update
    if (ubatches.empty()) {
        kv->update(lctx, do_shift, sc_info);

        return true;
    }

    kv->apply_ubatch(sinfos[i_cur], ubatches[i_cur]);
    n_kv      = kv->get_n_kv(sinfos[i_cur]);
    n_kv_rows = kv->get_n_kv_rows(ubatches[i_cur]);

    return true;
}

llama_memory_status llama_kv_cache_context::get_status() const {
    return status;
}

const llama_ubatch & llama_kv_cache_context::get_ubatch() const {
    assert(status == LLAMA_MEMORY_STATUS_SUCCESS);

    return ubatches[i_cur];
}

uint32_t llama_kv_cache_context::get_n_kv() const {
    return n_kv;
}

uint32_t llama_kv_cache_context::get_n_kv_rows() const {
    return n_kv_rows;
}

ggml_type llama_kv_cache_context::type_k() const {
    return kv->type_k();
}

ggml_type llama_kv_cache_context::type_v() const {
    return kv->type_v();
}

ggml_tensor * llama_kv_cache_context::get_k(ggml_context * ctx, int32_t il) const {
    return kv->get_k(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::get_v(ggml_context * ctx, int32_t il) const {
    return kv->get_v(ctx, il, n_kv, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_k(ggml_context * ctx, ggml_tensor * k_cur, ggml_tensor * k_idxs, int32_t il) const {
    return kv->cpy_k(ctx, k_cur, k_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::cpy_v(ggml_context * ctx, ggml_tensor * v_cur, ggml_tensor * v_idxs, int32_t il) const {
    return kv->cpy_v(ctx, v_cur, v_idxs, il, sinfos[i_cur]);
}

ggml_tensor * llama_kv_cache_context::build_input_k_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_k_idxs(ctx, ubatch);
}

ggml_tensor * llama_kv_cache_context::build_input_v_idxs(ggml_context * ctx, const llama_ubatch & ubatch) const {
    return kv->build_input_v_idxs(ctx, ubatch);
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_k_rot() const {
    return kv->get_k_rot();
}

std::vector<ggml_tensor *> llama_kv_cache_context::get_v_rot() const {
    return kv->get_v_rot();
}

void llama_kv_cache_context::set_input_k_shift(ggml_tensor * dst) const {
    kv->set_input_k_shift(dst);
}

void llama_kv_cache_context::set_input_k_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_k_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_v_idxs(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_v_idxs(dst, ubatch, sinfos[i_cur]);
}

void llama_kv_cache_context::set_input_attn_mask(const llm_attn_mask & attn_mask, const llama_ubatch * ubatch, bool causal_attn) const {
    kv->set_input_attn_mask(attn_mask, ubatch, causal_attn);
}

void llama_kv_cache_context::set_input_pos_bucket(ggml_tensor * dst, const llama_ubatch * ubatch) const {
    kv->set_input_pos_bucket(dst, ubatch);
}

void llama_kv_cache_context::get_prev_tokens(const llama_ubatch & ubatch, uint32_t n, std::vector<llama_token> & res) const {
    kv->get_prev_tokens(ubatch, n, res);
}

bool llama_kv_cache::move_device(ggml_backend_dev_t from, ggml_backend_dev_t to) {
    for (const auto & layer : layers) {
        ggml_backend_buffer_t buf = layer.k->buffer;
        if (buf && !ggml_backend_buffer_is_host(buf) && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(buf)) == from) {
            LLAMA_LOG_ERROR("%s: the K/V of layer %u is on %s: the model must be parked first\n", __func__, layer.il, ggml_backend_dev_name(from));
            return false;
        }
    }
    ggml_backend_buffer_type_t buft_to = ggml_backend_dev_buffer_type(to);
    for (auto & b : park_bufts) {
        if (b && ggml_backend_buft_get_device(b) == from) {
            b = buft_to;
        }
    }
    for (auto & [il, fk] : flex_kv_layers) {
        if (fk.buft_gpu && ggml_backend_buft_get_device(fk.buft_gpu) == from) {
            fk.buft_gpu = buft_to;
            fk.spare.reset(); // the old device's host buffer
        }
    }
    return true;
}

size_t llama_kv_cache::park_device_bytes(bool parked, const std::function<bool(uint32_t il)> & stay_host) const {
    size_t res = 0;
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        const auto & layer = layers[ikv];
        const bool dev = parked ? ikv < park_bufts.size() && park_bufts[ikv] != nullptr
                                : layer.k->buffer && !ggml_backend_buffer_is_host(layer.k->buffer);
        if (!dev || (stay_host && stay_host(layer.il))) {
            continue;
        }
        for (const ggml_tensor * t : { layer.k, layer.v }) {
            // parked: the K/V comes back at the size it had before the park (the park keeps only its used cells)
            res += !t ? 0 : parked && park_n > (uint32_t) t->ne[1] ? t->nb[1]*park_n*t->ne[2] : ggml_nbytes(t);
        }
    }
    return res;
}

bool llama_kv_cache::park_kv(bool to_host, const std::function<bool(uint32_t il)> & stay_host) {
    if (layers.empty()) {
        return true;
    }
    relayout_target.assign(layers.size(), nullptr);
    if (to_host) {
        park_bufts.assign(layers.size(), nullptr);
    }
    size_t n_moved = 0;
    for (size_t ikv = 0; ikv < layers.size(); ++ikv) {
        ggml_backend_buffer_t buf = layers[ikv].k->buffer;
        if (to_host) {
            if (!buf || ggml_backend_buffer_is_host(buf)) {
                continue;
            }
            ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf);
            ggml_backend_dev_t dev = ggml_backend_buft_get_device(buft);
            ggml_backend_buffer_type_t host = dev ? ggml_backend_dev_host_buffer_type(dev) : nullptr;
            if (!host) {
                ggml_backend_dev_t cpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
                host = cpu ? ggml_backend_dev_buffer_type(cpu) : nullptr;
            }
            if (!host) {
                relayout_target.clear();
                return false;
            }
            park_bufts[ikv]      = buft;
            relayout_target[ikv] = host;
            n_moved++;
        } else if (ikv < park_bufts.size() && park_bufts[ikv] && !(stay_host && stay_host(layers[ikv].il))) {
            relayout_target[ikv] = park_bufts[ikv];
            n_moved++;
        }
    }
    // park (docs/DECISIONS.md 59): the parked K/V does not grow, so it keeps only its used cells, in one host area of exactly
    // that size (a dynamic KV with one stream; else its size stays); the unpark brings it back at the size it had
    uint32_t n = get_size();
    if (to_host) {
        park_n = n_moved > 0 ? n : 0;
        if (n_moved > 0 && dyn_max > 0 && n_stream == 1 && !v_trans) {
            n = std::min(n, std::max(used_cells(), std::min<uint32_t>(n, 256)));
        }
    } else if (park_n > 0) {
        n = std::max(park_n, n); // used while parked (on the CPU), it may have grown since
    }
    bool ok = true;
    if (n_moved > 0 || n != get_size()) {
        relayout_park = to_host;
        ok = relayout(n, true);
        relayout_park = false;
    }
    relayout_target.clear();
    if (!ok) {
        return false;
    }
    // the flex layers' K/V follows the weights in their own moves: record where it is now
    for (auto & [il, fk] : flex_kv_layers) {
        const auto it = map_layer_ids.find(il);
        if (it != map_layer_ids.end()) {
            fk.on_gpu = !ggml_backend_buffer_is_host(layers[it->second].k->buffer);
        }
    }
    if (!to_host) {
        park_bufts.clear();
        park_n = 0;
    }
    return true;
}
