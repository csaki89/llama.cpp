// dual-buffer fork, llama_park (docs/DECISIONS.md 64): the park handles every device buffer of the process, whatever it is for.
// A small LFM2-type hybrid model (short-convolution layers with a recurrent state, attention layers with a K/V) is written to a
// temporary gguf with the tokenizer of the model given with -m and loaded on the GPU with park copies. Two contexts are made on
// it, as a target and its MTP draft context are in the server:
//   - a park through the first one parks the second one's parts too (its K/V, its recurrent state, its compute buffers), and
//     afterwards no buffer of the process is left on the device (the leftover check of the park finds none);
//   - the unpark brings both back: the logits of both are the reference ones, also for a graph of the same shape as before the park;
//   - a failed unpark (LLAMA_PARK_TEST_FAIL=reserve) leaves both parked, and the next unpark brings both back.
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
    gguf_set_kv(dst, src);
    gguf_free(src);
    gguf_set_val_str(dst, "general.architecture", "lfm2");
    gguf_set_val_str(dst, "general.name", "test-park-all");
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
    uint32_t seed = 1234;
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

// the park's log lines (the test reads what moved and what was left)
static std::string g_log;
static void log_cb(ggml_log_level level, const char * text, void * /*user*/) {
    if (strstr(text, "park") || strstr(text, "leftover") || strstr(text, "context")) {
        g_log += text;
    }
    static const bool verbose = getenv("TEST_PARK_VERBOSE") != nullptr;
    if (level >= GGML_LOG_LEVEL_WARN || verbose) {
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

static void set_env(const char * k, const char * v) {
#ifdef _WIN32
    _putenv_s(k, v ? v : "");
#else
    if (v) {
        setenv(k, v, 1);
    } else {
        unsetenv(k);
    }
#endif
}

// the live buffers of the process on a device (the registry of ggml-backend)
static size_t device_bytes(ggml_backend_dev_t dev) {
    struct acc_t {
        ggml_backend_dev_t dev;
        size_t bytes;
    } acc { dev, 0 };
    ggml_backend_buffer_visit_live([](ggml_backend_buffer_t b, void * user) {
        auto * a = (acc_t *) user;
        if (!ggml_backend_buffer_is_host(b) && ggml_backend_buft_get_device(ggml_backend_buffer_get_type(b)) == a->dev) {
            a->bytes += ggml_backend_buffer_get_size(b);
        }
    }, &acc);
    return acc.bytes;
}

int main(int argc, char ** argv) {
    std::string donor;
    for (int i = 1; i + 1 < argc; i++) {
        if (std::strcmp(argv[i], "-m") == 0) {
            donor = argv[i + 1];
        }
    }
    if (donor.empty()) {
        printf("test-park-all: skipped (no tokenizer model, -m)\n");
        return 0;
    }
    ggml_backend_load_all();
    ggml_backend_dev_t gpu = ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    gpu = gpu ? gpu : ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_IGPU);
    if (!gpu) {
        printf("test-park-all: skipped (no GPU)\n");
        return 0;
    }
    const std::string path = (std::filesystem::temp_directory_path() / "test-park-all.gguf").string();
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
        llama_context * ctx_a = llama_init_from_model(model, cp); // the target
        cp.n_seq_max = 8;
        llama_context * ctx_b = llama_init_from_model(model, cp); // a second context on the same model (as an MTP draft context)
        CHECK(ctx_a && ctx_b, "no contexts");
        const llama_vocab * vocab = llama_model_get_vocab(model);
        const int n_vocab = llama_vocab_n_tokens(vocab);
        const auto a  = tokenize(vocab, "The green frog sits on the old stone bridge and looks at the river below.");
        const auto b  = tokenize(vocab, " Then it jumps into the water.");
        const auto c  = tokenize(vocab, "A small boat drifts slowly down the river past the mill.");
        const auto d1 = tokenize(vocab, " It");
        const auto d2 = tokenize(vocab, " The");
        CHECK(!a.empty() && !b.empty() && !c.empty() && d1.size() == 1 && d2.size() == 1, "no tokens");
        if (ctx_a && ctx_b && !a.empty() && !b.empty() && !c.empty() && d1.size() == 1 && d2.size() == 1) {
            // mode 0: on the device; 1: park and unpark (through ctx_a) between the prompts. ctx_b decodes a token of the same
            // shape before and after, so its graph of before the park would be reused without the park of its own parts
            struct res_t {
                std::vector<float> a, b;
            };
            auto run = [&](int mode, bool fail_once) {
                llama_memory_clear(llama_get_memory(ctx_a), true);
                llama_memory_clear(llama_get_memory(ctx_b), true);
                CHECK(decode(ctx_a, a, 0), "decode a (mode %d)", mode);
                CHECK(decode(ctx_b, c, 0), "decode c (mode %d)", mode);
                CHECK(decode(ctx_b, d1, (int) c.size()), "decode d1 (mode %d)", mode);
                if (mode == 1) {
                    g_log.clear();
                    CHECK(llama_park(ctx_a, true), "park");
                    CHECK(llama_is_parked(ctx_a) && llama_is_parked(ctx_b), "the park did not park both contexts (%d %d)",
                        (int) llama_is_parked(ctx_a), (int) llama_is_parked(ctx_b));
                    const size_t left = device_bytes(gpu);
                    CHECK(left == 0, "parked, %zu bytes of buffers are left on the device", left);
                    CHECK(g_log.find("nothing of this process is left on") != std::string::npos,
                        "the leftover check did not report an empty device:\n%s", g_log.c_str());
                    CHECK(g_log.find("other contexts of the model: 1") != std::string::npos, "the park line has no other context:\n%s", g_log.c_str());
                    CHECK(g_log.find("recurrent state") != std::string::npos && g_log.find("(host memory") != std::string::npos,
                        "the park line has no recurrent state with its times:\n%s", g_log.c_str());
                    if (fail_once) {
                        set_env("LLAMA_PARK_TEST_FAIL", "reserve");
                        CHECK(!llama_park(ctx_a, false), "the unpark should fail (LLAMA_PARK_TEST_FAIL=reserve)");
                        set_env("LLAMA_PARK_TEST_FAIL", nullptr);
                        CHECK(llama_is_parked(ctx_a) && llama_is_parked(ctx_b), "after the failed unpark both should be parked (%d %d)",
                            (int) llama_is_parked(ctx_a), (int) llama_is_parked(ctx_b));
                        const size_t left2 = device_bytes(gpu);
                        CHECK(left2 == 0, "after the failed unpark %zu bytes of buffers are on the device", left2);
                    }
                    CHECK(llama_park(ctx_a, false), "unpark");
                    CHECK(!llama_is_parked(ctx_a) && !llama_is_parked(ctx_b), "the unpark did not unpark both contexts (%d %d)",
                        (int) llama_is_parked(ctx_a), (int) llama_is_parked(ctx_b));
                }
                res_t r;
                CHECK(decode(ctx_a, b, (int) a.size()), "decode b (mode %d)", mode);
                r.a = last_logits(ctx_a, n_vocab);
                CHECK(decode(ctx_b, d2, (int) c.size() + 1), "decode d2 (mode %d)", mode);
                r.b = last_logits(ctx_b, n_vocab);
                return r;
            };
            const size_t dev0 = device_bytes(gpu);
            const auto ref    = run(0, false);
            const auto round1 = run(1, false);
            const auto round2 = run(1, true);
            const auto again  = run(0, false);
            const size_t dev1 = device_bytes(gpu);
            double m = 0.0;
            for (float v : ref.a) {
                m = std::max(m, (double) std::fabs(v));
            }
            const double tol = 1e-4 * std::max(1.0, m);
            printf("test-park-all: logits max %.3f; park and unpark: target diff %g, second context diff %g; with a failed unpark first: "
                "%g, %g; on the device again: %g, %g; device buffers %.1f MiB before, %.1f MiB after\n", m,
                max_diff(ref.a, round1.a), max_diff(ref.b, round1.b), max_diff(ref.a, round2.a), max_diff(ref.b, round2.b),
                max_diff(ref.a, again.a), max_diff(ref.b, again.b), dev0 / 1048576.0, dev1 / 1048576.0);
            CHECK(max_diff(ref.a, round1.a) <= tol, "the target's logits differ after the unpark");
            CHECK(max_diff(ref.b, round1.b) <= tol, "the second context's logits differ after the unpark");
            CHECK(max_diff(ref.a, round2.a) <= tol, "the target's logits differ after the failed and the good unpark");
            CHECK(max_diff(ref.b, round2.b) <= tol, "the second context's logits differ after the failed and the good unpark");
            CHECK(max_diff(ref.a, again.a) <= tol && max_diff(ref.b, again.b) <= tol, "the device run differs after the parks");
            printf("%s", g_log.c_str());
        }
        llama_free(ctx_b);
        llama_free(ctx_a);
        llama_model_free(model);
    }
    llama_backend_free();
    std::filesystem::remove(path);
    if (n_fail > 0) {
        printf("test-park-all: %d FAILED\n", n_fail);
        return 1;
    }
    printf("test-park-all: OK\n");
    return 0;
}
