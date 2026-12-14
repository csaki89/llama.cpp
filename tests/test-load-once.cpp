// dual-buffer fork, the single-read load (docs/DECISIONS.md 69): the loaded weights are bit-identical to the old load (every
// instance read from the file) in every buffer type. A small llama-type model with repackable and other types (Q4_0, Q4_K,
// IQ4_NL, Q8_0, Q6_K, F16, F32) is written to a temporary gguf and loaded on the CPU:
//   - without copies: the repacked weights come from a read buffer, on the worker threads;
//   - with the dual-buffer copies (LLAMA_TEST_DUAL_CPU_HOST: the copies in the CPU buffer, as the pinned ones on a GPU build):
//     the copy is read from the file, the repacked instance is made from it; the host buffers are allocated in the background;
// each with the plain reads and with direct I/O, with one worker thread and with several. The digest (a hash of every
// instance's bytes per buffer) of each load must be that of the old load (LLAMA_LOAD_ONCE=0).

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-ext.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <map>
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

static void set_env(const char * name, const char * value) {
#ifdef _WIN32
    _putenv_s(name, value ? value : "");
#else
    if (value) {
        setenv(name, value, 1);
    } else {
        unsetenv(name);
    }
#endif
}

static float test_val(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return ((float) ((s >> 8) & 0xffff) / 65535.0f - 0.5f) * 0.2f;
}

static bool write_model(const std::string & path) {
    const int n_embd = 256, n_ff = 512, n_head = 4, n_layer = 2, n_vocab = 256;

    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_u32(g, "llama.context_length", 256);
    gguf_set_val_u32(g, "llama.embedding_length", n_embd);
    gguf_set_val_u32(g, "llama.feed_forward_length", n_ff);
    gguf_set_val_u32(g, "llama.block_count", n_layer);
    gguf_set_val_u32(g, "llama.attention.head_count", n_head);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", n_head);
    gguf_set_val_f32(g, "llama.attention.layer_norm_rms_epsilon", 1e-5f);
    gguf_set_val_str(g, "tokenizer.ggml.model", "test");
    std::vector<std::string> toks(n_vocab);
    std::vector<const char *> tok_ptrs(n_vocab);
    std::vector<float> scores(n_vocab, 0.0f);
    for (int i = 0; i < n_vocab; ++i) {
        toks[i]     = "tok_" + std::to_string(i);
        tok_ptrs[i] = toks[i].c_str();
    }
    gguf_set_arr_str(g, "tokenizer.ggml.tokens", tok_ptrs.data(), n_vocab);
    gguf_set_arr_data(g, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), n_vocab);

    struct spec {
        std::string name;
        ggml_type   type;
        int64_t     ne0, ne1;
    };
    std::vector<spec> specs = {
        { "token_embd.weight",  GGML_TYPE_Q8_0, n_embd, n_vocab },
        { "output_norm.weight", GGML_TYPE_F32,  n_embd, 1       },
        { "output.weight",      GGML_TYPE_Q4_0, n_embd, n_vocab },
    };
    const ggml_type layer_types[n_layer][7] = {
        { GGML_TYPE_Q4_0,   GGML_TYPE_Q4_K, GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0, GGML_TYPE_Q4_K, GGML_TYPE_Q4_0, GGML_TYPE_Q6_K },
        { GGML_TYPE_IQ4_NL, GGML_TYPE_Q8_0, GGML_TYPE_Q4_0,   GGML_TYPE_F16,  GGML_TYPE_Q4_0, GGML_TYPE_Q4_K, GGML_TYPE_Q4_K },
    };
    for (int il = 0; il < n_layer; ++il) {
        const auto * lt = layer_types[il];
        const std::string p = "blk." + std::to_string(il) + ".";
        specs.push_back({ p + "attn_norm.weight",   GGML_TYPE_F32, n_embd, 1 });
        specs.push_back({ p + "attn_q.weight",      lt[0], n_embd, n_embd });
        specs.push_back({ p + "attn_k.weight",      lt[1], n_embd, n_embd });
        specs.push_back({ p + "attn_v.weight",      lt[2], n_embd, n_embd });
        specs.push_back({ p + "attn_output.weight", lt[3], n_embd, n_embd });
        specs.push_back({ p + "ffn_norm.weight",    GGML_TYPE_F32, n_embd, 1 });
        specs.push_back({ p + "ffn_gate.weight",    lt[4], n_embd, n_ff });
        specs.push_back({ p + "ffn_up.weight",      lt[5], n_embd, n_ff });
        specs.push_back({ p + "ffn_down.weight",    lt[6], n_ff,   n_embd });
    }

    size_t mem = ggml_tensor_overhead() * (specs.size() + 4);
    for (const auto & s : specs) {
        mem += ggml_row_size(s.type, s.ne0) * s.ne1 + 64;
    }
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    uint32_t seed = 42;
    for (const auto & s : specs) {
        ggml_tensor * t = s.ne1 == 1 ? ggml_new_tensor_1d(ctx, s.type, s.ne0) : ggml_new_tensor_2d(ctx, s.type, s.ne0, s.ne1);
        ggml_set_name(t, s.name.c_str());
        std::vector<float> f(s.ne0 * s.ne1);
        for (auto & v : f) {
            v = test_val(seed);
        }
        if (s.name.find("norm") != std::string::npos) {
            for (auto & v : f) {
                v += 1.0f;
            }
        }
        if (s.type == GGML_TYPE_F32) {
            memcpy(t->data, f.data(), f.size() * sizeof(float));
        } else {
            ggml_quantize_chunk(s.type, f.data(), t->data, 0, s.ne1, s.ne0, nullptr);
        }
        gguf_add_tensor(g, t);
    }
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

using digest_t = std::map<std::string, std::pair<size_t, uint64_t>>;

static bool load(const std::string & path, bool dual, llama_load_mode mode, digest_t & out) {
    llama_model_params mp = llama_model_default_params();
    mp.load_mode       = mode;
    mp.use_extra_bufts = true;
    mp.dual_buffer     = dual;
    mp.n_gpu_layers    = 0;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        return false;
    }
    out = llama_model_weights_digest(model);
    llama_model_free(model);
    return true;
}

static std::string show(const digest_t & d) {
    std::string s;
    for (const auto & [name, v] : d) {
        char buf[128];
        snprintf(buf, sizeof(buf), "%s%s: %zu tensors %016llx", s.empty() ? "" : ", ", name.c_str(), v.first, (unsigned long long) v.second);
        s += buf;
    }
    return s;
}

int main() {
    llama_backend_init();

    const std::string path = (std::filesystem::temp_directory_path() / "test-load-once.gguf").string();
    if (!write_model(path)) {
        fprintf(stderr, "FAIL: cannot write %s\n", path.c_str());
        return 1;
    }

    set_env("LLAMA_TEST_DUAL_CPU_HOST", "1");
    for (bool dual : { false, true }) {
        for (llama_load_mode mode : { LLAMA_LOAD_MODE_NONE, LLAMA_LOAD_MODE_DIRECT_IO }) {
            const char * what = dual ? "copies" : "no copies";
            const char * how  = mode == LLAMA_LOAD_MODE_NONE ? "plain reads" : "direct I/O";

            digest_t ref;
            set_env("LLAMA_LOAD_ONCE", "0");
            set_env("LLAMA_LOAD_THREADS", nullptr);
            CHECK(load(path, dual, mode, ref), "%s, %s: the old load failed", what, how);
            set_env("LLAMA_LOAD_ONCE", nullptr);
            printf("%s, %s, the old load: %s\n", what, how, show(ref).c_str());

            // the instances: a repack buffer always (the test types are repackable on every CPU with a repack); with the copies
            // the CPU buffer has one instance more per repacked weight
            size_t n_repack = 0;
            for (const auto & [name, v] : ref) {
                if (name.find("REPACK") != std::string::npos) {
                    n_repack += v.first;
                }
            }
            if (dual) {
                CHECK(n_repack == 0 || ref.count("CPU") == 1, "%s, %s: the copies are in the CPU buffer", what, how);
            }

            for (const char * threads : { "1", "3", (const char *) nullptr }) {
                set_env("LLAMA_LOAD_THREADS", threads);
                digest_t got;
                CHECK(load(path, dual, mode, got), "%s, %s, %s threads: the single-read load failed", what, how, threads ? threads : "all");
                CHECK(got == ref, "%s, %s, %s threads: the loaded weights differ from the old load:\n  old:  %s\n  once: %s",
                    what, how, threads ? threads : "all", show(ref).c_str(), show(got).c_str());
            }
        }
    }
    set_env("LLAMA_LOAD_THREADS", nullptr);
    set_env("LLAMA_TEST_DUAL_CPU_HOST", nullptr);

    // the copies really are there with the test hook: more instances than without them (if the CPU repacks at all)
    {
        digest_t plain, copies;
        CHECK(load(path, false, LLAMA_LOAD_MODE_NONE, plain), "load without copies");
        set_env("LLAMA_TEST_DUAL_CPU_HOST", "1");
        CHECK(load(path, true, LLAMA_LOAD_MODE_NONE, copies), "load with copies");
        set_env("LLAMA_TEST_DUAL_CPU_HOST", nullptr);
        size_t n_plain = 0, n_copies = 0, n_repack = 0;
        for (const auto & [name, v] : plain) {
            n_plain += v.first;
            n_repack += name.find("REPACK") != std::string::npos ? v.first : 0;
        }
        for (const auto & [name, v] : copies) {
            n_copies += v.first;
        }
        CHECK(n_copies == n_plain + n_repack, "the copies: %zu instances, want %zu + %zu", n_copies, n_plain, n_repack);
        printf("instances: %zu without copies (%zu repacked), %zu with copies\n", n_plain, n_repack, n_copies);
    }

    std::filesystem::remove(path);
    llama_backend_free();

    if (n_fail > 0) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }
    printf("test-load-once: OK\n");
    return 0;
}
