// dual-buffer fork, llama_park (docs/DECISIONS.md 63): the recurrent state of a hybrid model parks with its K/V. A small
// LFM2-type model (short-convolution layers with a recurrent state, attention layers with a K/V) is written to a temporary
// gguf with the tokenizer of the model given with -m, and loaded on the GPU with park copies.
//   reference:        prompt A, then prompt B, on the device
//   park and unpark:  prompt A, park, unpark, prompt B: the logits are the reference ones (the state came back)
//   parked:           prompt A, park, prompt B on the CPU: close to the reference
// and the park line of the log has the recurrent state in it, no "stays on the device".
// Without -m or without a GPU the test is skipped.

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

static int n_fail = 0;

#define CHECK(cond, ...)                                         \
    do {                                                         \
        if (!(cond)) {                                           \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__); \
            fprintf(stderr, __VA_ARGS__);                        \
            fprintf(stderr, "\n");                               \
            n_fail++;                                            \
        }                                                        \
    } while (0)

static float test_val(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return ((float) ((s >> 8) & 0xffff) / 65535.0f - 0.5f) * 0.2f;
}

static bool write_hybrid(const std::string & donor, const std::string & path) {
    gguf_init_params gp = { true, nullptr };
    gguf_context * src = gguf_init_from_file(donor.c_str(), gp);
    if (!src) {
        return false;
    }
    const int64_t tok_id = gguf_find_key(src, "tokenizer.ggml.tokens");
    if (tok_id < 0) {
        gguf_free(src);
        return false;
    }
    const int64_t n_vocab = (int64_t) gguf_get_arr_n(src, tok_id);

    const int n_embd = 512, n_ff = 1024, n_head = 8, n_layer = 6, l_cache = 3;
    const int32_t head_kv[n_layer] = { 0, 0, 2, 0, 0, 2 }; // 0: a short-convolution layer (recurrent state)
    const int n_head_dim = n_embd / n_head;

    gguf_context * dst = gguf_init_empty();
    gguf_set_kv(dst, src); // the tokenizer (the donor's other keys are not read for this architecture)
    gguf_free(src);
    gguf_set_val_str(dst, "general.architecture", "lfm2");
    gguf_set_val_str(dst, "general.name", "test-park-hybrid");
    gguf_set_val_u32(dst, "lfm2.block_count", n_layer);
    gguf_set_val_u32(dst, "lfm2.context_length", 4096);
    gguf_set_val_u32(dst, "lfm2.embedding_length", n_embd);
    gguf_set_val_u32(dst, "lfm2.feed_forward_length", n_ff);
    gguf_set_val_u32(dst, "lfm2.attention.head_count", n_head);
    gguf_set_arr_data(dst, "lfm2.attention.head_count_kv", GGUF_TYPE_INT32, head_kv, n_layer);
    gguf_set_val_f32(dst, "lfm2.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_f32(dst, "lfm2.rope.freq_base", 1000000.0f);
    gguf_set_val_u32(dst, "lfm2.shortconv.l_cache", l_cache);
    gguf_set_val_u32(dst, "lfm2.vocab_size", (uint32_t) n_vocab);

    ggml_init_params ip = { (size_t) n_vocab * n_embd * 2 + (64u << 20), nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    uint32_t seed = 4321;
    auto add = [&](const std::string & name, ggml_type type, std::vector<int64_t> ne, float fill = NAN) {
        ggml_tensor * t = ggml_new_tensor(ctx, type, (int) ne.size(), ne.data());
        ggml_set_name(t, name.c_str());
        const int64_t n = ggml_nelements(t);
        for (int64_t i = 0; i < n; i++) {
            const float v = std::isnan(fill) ? test_val(seed) : fill;
            if (type == GGML_TYPE_F16) {
                ((ggml_fp16_t *) t->data)[i] = ggml_fp32_to_fp16(v);
            } else {
                ((float *) t->data)[i] = v;
            }
        }
        gguf_add_tensor(dst, t);
    };
    add("token_embd.weight", GGML_TYPE_F16, { n_embd, n_vocab });
    add("token_embd_norm.weight", GGML_TYPE_F32, { n_embd }, 1.0f);
    for (int il = 0; il < n_layer; il++) {
        const std::string p = "blk." + std::to_string(il) + ".";
        add(p + "attn_norm.weight", GGML_TYPE_F32, { n_embd }, 1.0f);
        add(p + "ffn_norm.weight",  GGML_TYPE_F32, { n_embd }, 1.0f);
        add(p + "ffn_gate.weight",  GGML_TYPE_F16, { n_embd, n_ff });
        add(p + "ffn_up.weight",    GGML_TYPE_F16, { n_embd, n_ff });
        add(p + "ffn_down.weight",  GGML_TYPE_F16, { n_ff, n_embd });
        if (head_kv[il] == 0) {
            add(p + "shortconv.conv.weight",     GGML_TYPE_F32, { l_cache, n_embd });
            add(p + "shortconv.in_proj.weight",  GGML_TYPE_F16, { n_embd, 3 * n_embd });
            add(p + "shortconv.out_proj.weight", GGML_TYPE_F16, { n_embd, n_embd });
        } else {
            add(p + "attn_q_norm.weight", GGML_TYPE_F32, { n_head_dim }, 1.0f);
            add(p + "attn_k_norm.weight", GGML_TYPE_F32, { n_head_dim }, 1.0f);
            add(p + "attn_q.weight",      GGML_TYPE_F16, { n_embd, n_embd });
            add(p + "attn_k.weight",      GGML_TYPE_F16, { n_embd, head_kv[il] * n_head_dim });
            add(p + "attn_v.weight",      GGML_TYPE_F16, { n_embd, head_kv[il] * n_head_dim });
            add(p + "attn_output.weight", GGML_TYPE_F16, { n_embd, n_embd });
        }
    }
    const bool ok = gguf_write_to_file(dst, path.c_str(), false);
    gguf_free(dst);
    ggml_free(ctx);
    return ok;
}

// the log lines of the park (the test reads what moved)
static std::string g_park_log;
static void log_cb(ggml_log_level level, const char * text, void * /*user*/) {
    if (strstr(text, "park: parked") || strstr(text, "park: unparked") || strstr(text, "recurrent state") ||
        strstr(text, "zones_state (parked)")) {
        g_park_log += text;
    }
    if (level >= GGML_LOG_LEVEL_WARN) {
        fputs(text, stderr);
    }
}

static std::vector<llama_token> tokenize(const llama_vocab * vocab, const std::string & s) {
    std::vector<llama_token> res(s.size() + 8);
    const int n = llama_tokenize(vocab, s.c_str(), (int32_t) s.size(), res.data(), (int32_t) res.size(), false, true);
    res.resize(std::max(0, n));
    return res;
}

static bool decode(llama_context * ctx, const std::vector<llama_token> & toks, int pos0) {
    llama_batch b = llama_batch_init((int32_t) toks.size(), 0, 1);
    for (size_t i = 0; i < toks.size(); i++) {
        b.token[i]     = toks[i];
        b.pos[i]       = pos0 + (int) i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = i + 1 == toks.size();
    }
    b.n_tokens = (int32_t) toks.size();
    const bool ok = llama_decode(ctx, b) == 0;
    llama_batch_free(b);
    return ok;
}

static std::vector<float> last_logits(llama_context * ctx, int n_vocab) {
    const float * l = llama_get_logits_ith(ctx, -1);
    return l ? std::vector<float>(l, l + n_vocab) : std::vector<float>();
}

static double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    if (a.empty() || a.size() != b.size()) {
        return INFINITY;
    }
    double d = 0.0;
    for (size_t i = 0; i < a.size(); i++) {
        d = std::max(d, (double) std::fabs(a[i] - b[i]));
    }
    return d;
}

int main(int argc, char ** argv) {
    std::string donor;
    for (int i = 1; i + 1 < argc; i++) {
        if (std::strcmp(argv[i], "-m") == 0) {
            donor = argv[i + 1];
        }
    }
    if (donor.empty()) {
        printf("test-park-hybrid: skipped (no tokenizer model, -m)\n");
        return 0;
    }
    ggml_backend_load_all();
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    gpu = gpu ? gpu : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (!gpu) {
        printf("test-park-hybrid: skipped (no GPU)\n");
        return 0;
    }
    const std::string path = (std::filesystem::temp_directory_path() / "test-park-hybrid.gguf").string();
    if (!write_hybrid(donor, path)) {
        fprintf(stderr, "FAIL: the hybrid model was not written\n");
        return 1;
    }
    llama_log_set(log_cb, nullptr);
    llama_backend_init();
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.load_mode    = LLAMA_LOAD_MODE_NONE; // the park copies need the weights read, not mapped
    mp.park         = true;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    CHECK(model != nullptr, "the hybrid model did not load");
    if (model) {
        llama_context_params cp = llama_context_default_params();
        cp.n_ctx     = 4096;
        cp.n_batch   = 128;
        cp.n_ubatch  = 128;
        cp.n_seq_max = 64; // the recurrent state has a row per sequence: a few MiB on the device
        llama_context * ctx = llama_init_from_model(model, cp);
        CHECK(ctx != nullptr, "no context");
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const auto a = tokenize(vocab, "The green frog sits on the old stone bridge and looks at the river below.");
        const auto b = tokenize(vocab, " Then it jumps into the water.");
        CHECK(!a.empty() && !b.empty(), "no tokens");
        if (ctx && !a.empty() && !b.empty()) {
            llama_memory_t mem = llama_get_memory(ctx);
            auto run = [&](int mode) {
                // 0: on the device; 1: park and unpark between the prompts; 2: parked for the second prompt
                llama_memory_clear(mem, true);
                CHECK(decode(ctx, a, 0), "decode A (mode %d)", mode);
                if (mode >= 1) {
                    CHECK(llama_park(ctx, true), "park (mode %d)", mode);
                }
                if (mode == 1) {
                    CHECK(llama_park(ctx, false), "unpark (mode %d)", mode);
                }
                CHECK(decode(ctx, b, (int) a.size()), "decode B (mode %d)", mode);
                auto res = last_logits(ctx, n_vocab);
                if (mode == 2) {
                    CHECK(llama_park(ctx, false), "unpark after the parked run");
                }
                return res;
            };
            const auto ref     = run(0);
            g_park_log.clear();
            const auto rounded = run(1);
            const std::string log1 = g_park_log;
            const auto parked  = run(2);
            const auto again   = run(0);
            double m = 0.0;
            for (float v : ref) {
                m = std::max(m, (double) std::fabs(v));
            }
            const double d_round  = max_diff(ref, rounded);
            const double d_parked = max_diff(ref, parked);
            const double d_again  = max_diff(ref, again);
            printf("test-park-hybrid: logits max %.3f; park and unpark diff %g, parked (CPU) diff %g, device again diff %g\n",
                m, d_round, d_parked, d_again);
            CHECK(d_round <= 1e-4 * std::max(1.0, m), "the state did not come back with the unpark: %g", d_round);
            CHECK(d_parked <= 2e-2 * std::max(1.0, m), "parked (CPU) logits differ: %g", d_parked);
            CHECK(d_again <= 1e-4 * std::max(1.0, m), "after the park the device run differs: %g", d_again);
            CHECK(log1.find("and recurrent state") != std::string::npos, "the park line has no recurrent state:\n%s", log1.c_str());
            CHECK(log1.find("stays on the device") == std::string::npos && log1.find("stays where it is") == std::string::npos,
                "the recurrent state stayed on the device:\n%s", log1.c_str());
            // the zones lines: unparked the recurrent state is on the device (a few MiB), parked none of it
            const size_t pu = log1.find("zones_state (unparked)");
            const size_t rs = pu == std::string::npos ? std::string::npos : log1.find("recurrent state ", pu);
            const int rs_mib = rs == std::string::npos ? -1 : atoi(log1.c_str() + rs + strlen("recurrent state "));
            CHECK(rs_mib >= 1, "unparked, the zones line does not show the recurrent state on the device (%d MiB)", rs_mib);
            CHECK(log1.find("recurrent state 0 MiB") != std::string::npos, "parked, the zones line shows the recurrent state on the device:\n%s", log1.c_str());
            printf("%s", log1.c_str());
            llama_free(ctx);
        }
        llama_model_free(model);
    }
    llama_backend_free();
    std::filesystem::remove(path);
    if (n_fail > 0) {
        printf("test-park-hybrid: %d FAILED\n", n_fail);
        return 1;
    }
    printf("test-park-hybrid: OK\n");
    return 0;
}
