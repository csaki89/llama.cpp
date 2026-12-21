// dual-buffer fork, the expert cache (docs/DECISIONS.md 72):
//   - the policy (src/llama-expert-policy.h): the decaying counters, the swap limit and margin, the split of a device budget
//     among the layers (a growth adds the best experts, a shrink drops the worst, the layers evenly without statistics), the
//     statistics file round trip and its checks;
//   - the mixed path: a small llama-type MoE model (experts in host memory, dual-buffer copies) runs with a cache of none,
//     part and all of its experts, with swaps every window; its logits are within a tolerance of the old path's (the cache
//     off, the same placement). On the CPU playing the device (LLAMA_EXPERT_CACHE_TEST_DEVICE=cpu: both sides one after the
//     other) and, if the build has a GPU, on the GPU (the two sides overlapped, one token per window timed);
//   - the statistics are saved at exit (LLAMA_EXPERT_CACHE_DIR) and the next load reads them;
//   - the banks reallocated between requests (shrink and growth, llama_expert_cache_resize), then single-token and 16-token
//     ubatches on the mixed path: the logits as without the cache (nothing reads the freed banks).

#include "ggml.h"
#include "ggml-backend.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-expert-policy.h"
#include "../ggml/src/ggml-cuda/pool-arena.h"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <sstream>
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

//
// the policy
//

static void test_policy() {
    // decay: c = c*d + window, the window cleared
    {
        std::vector<double> c = { 4, 0, 1 };
        std::vector<uint32_t> w = { 0, 2, 1 };
        llama_ec::decay_add(c, w, 0.5f);
        CHECK(c[0] == 2 && c[1] == 2 && c[2] == 1.5, "decay: %g %g %g", c[0], c[1], c[2]);
        CHECK(w[0] == 0 && w[1] == 0 && w[2] == 0, "decay: the window is cleared");
        llama_ec::decay_add(c, w, 0.5f);
        CHECK(c[0] == 1 && c[1] == 1 && c[2] == 0.75, "decay, an empty window: %g %g %g", c[0], c[1], c[2]);
        llama_ec::decay_add(c, w, 1.0f);
        CHECK(c[0] == 1, "decay 1: no forgetting");
    }
    // swaps: the best not cached against the worst cached, at most max_swaps, a margin of one selection
    {
        //                         0  1  2  3  4  5
        std::vector<double> c   = { 9, 1, 5, 0, 7, 3 };
        std::vector<bool> cached = { 1, 1, 0, 1, 0, 0 };
        auto s = llama_ec::choose_swaps(c, cached, 2);
        CHECK(s.size() == 2, "swaps: %zu", s.size());
        CHECK(s.size() == 2 && s[0].first == 3 && s[0].second == 4, "swaps: the first is 3 -> 4");
        CHECK(s.size() == 2 && s[1].first == 1 && s[1].second == 2, "swaps: the second is 1 -> 2");
        CHECK(llama_ec::choose_swaps(c, cached, 1).size() == 1, "swaps: the limit");
        CHECK(llama_ec::choose_swaps(c, cached, 0).empty(), "swaps: none with limit 0");
        std::vector<double> tie = { 2, 2.5, 0, 0 };
        std::vector<bool> tc = { 1, 0, 0, 0 };
        CHECK(llama_ec::choose_swaps(tie, tc, 4).empty(), "swaps: less than one selection more is no swap");
        std::vector<double> ok = { 2, 3, 0, 0 };
        CHECK(llama_ec::choose_swaps(ok, tc, 4).size() == 1, "swaps: one selection more is a swap");
        // nothing to swap when every expert is cached
        std::vector<bool> all = { 1, 1, 1, 1, 1, 1 };
        CHECK(llama_ec::choose_swaps(c, all, 4).empty(), "swaps: all cached");
    }
    // rank: the counter, then the cached ones, then the lower id
    {
        std::vector<double> c = { 1, 3, 1, 1 };
        std::vector<bool> cached = { 0, 0, 1, 0 };
        auto r = llama_ec::rank(c, cached);
        CHECK(r == std::vector<int>({ 1, 2, 0, 3 }), "rank: %d %d %d %d", r[0], r[1], r[2], r[3]);
    }
    // allocation: the budget, the best experts first, even without statistics, a shrink keeps the best
    {
        auto bytes = [](int, int k) { return (size_t) (k > 0 ? k*100 + 10 : 0); };
        std::vector<size_t> eb = { 100, 100, 100 };
        std::vector<std::vector<double>> zero = { { 0, 0, 0, 0 }, { 0, 0, 0, 0 }, { 0, 0, 0, 0 } };
        auto k = llama_ec::allocate(zero, eb, bytes, 650);
        CHECK(k[0] == 2 && k[1] == 2 && k[2] == 2, "allocate, no statistics: even: %d %d %d", k[0], k[1], k[2]);
        size_t used = bytes(0, k[0]) + bytes(1, k[1]) + bytes(2, k[2]);
        CHECK(used <= 650, "allocate: within the budget (%zu)", used);
        // layer 1 is hot: its experts first
        std::vector<std::vector<double>> hot = { { 3, 1, 0, 0 }, { 9, 8, 7, 6 }, { 2, 0, 0, 0 } };
        k = llama_ec::allocate(hot, eb, bytes, 650);
        CHECK(k[1] == 4 && k[0] == 1 && k[2] == 1, "allocate, hot layer: %d %d %d", k[0], k[1], k[2]);
        // growth: everything; shrink to nothing
        k = llama_ec::allocate(hot, eb, bytes, 100000);
        CHECK(k[0] == 4 && k[1] == 4 && k[2] == 4, "allocate, all: %d %d %d", k[0], k[1], k[2]);
        k = llama_ec::allocate(hot, eb, bytes, 0);
        CHECK(k[0] == 0 && k[1] == 0 && k[2] == 0, "allocate, none: %d %d %d", k[0], k[1], k[2]);
        // a shrink takes the worst: from the budget for 6 slots down to 3, the three best stay
        k = llama_ec::allocate(hot, eb, bytes, 330);
        CHECK(k[1] == 3 && k[0] == 0 && k[2] == 0, "allocate, shrink: %d %d %d", k[0], k[1], k[2]);
        // a layer whose next slot does not fit leaves room for a smaller one
        std::vector<size_t> eb2 = { 1000, 100 };
        auto bytes2 = [&](int il, int kk) { return (size_t) (kk*eb2[il]); };
        std::vector<std::vector<double>> v2 = { { 100, 100 }, { 1, 1 } };
        k = llama_ec::allocate(v2, eb2, bytes2, 1150);
        CHECK(k[0] == 1 && k[1] == 1, "allocate, mixed sizes: %d %d", k[0], k[1]);
    }
    // a resize from the current counts: a shrink drops the worst kept slots until within the target (several from a layer,
    // at least min_drop at a time), a growth adds the best others; the keep order: the cached ones first
    {
        auto bytes = [](int, int k) { return (size_t) (k*100); };
        std::vector<size_t> eb = { 100, 100 };
        std::vector<std::vector<double>> v = { { 9, 8, 7, 6, 5, 4, 3, 2, 1, 0 }, { 19, 18, 17, 16, 15, 14, 13, 12, 11, 10 } };
        auto k = llama_ec::adjust(v, eb, bytes, { 10, 10 }, 1000);
        CHECK(k[0] == 0 && k[1] == 10, "adjust, shrink: the worst go first: %d %d", k[0], k[1]);
        k = llama_ec::adjust(v, eb, bytes, { 10, 10 }, 1500, 4);
        CHECK(k[0] + k[1] <= 15 && k[0] % 4 == 2 && k[1] == 10, "adjust, shrink by 4: %d %d", k[0], k[1]);
        k = llama_ec::adjust(v, eb, bytes, { 2, 3 }, 1000);
        CHECK(k[0] == 2 && k[1] == 8, "adjust, growth from the current counts: %d %d", k[0], k[1]);
        k = llama_ec::adjust(v, eb, bytes, { 2, 3 }, 500);
        CHECK(k[0] == 2 && k[1] == 3, "adjust: at the target nothing changes: %d %d", k[0], k[1]);
        std::vector<double> c = { 5, 1, 9, 3 };
        std::vector<bool> cached = { 0, 1, 0, 1 };
        auto o = llama_ec::keep_order(c, cached);
        CHECK(o == std::vector<int>({ 3, 1, 2, 0 }), "keep order: the cached first: %d %d %d %d", o[0], o[1], o[2], o[3]);
    }

    // statistics file: the round trip, and what does not fit
    {
        std::map<int, std::vector<double>> st = { { 0, { 1.5, 0, 2e-7 } }, { 2, { 3, 4, 5 } } };
        const std::string text = llama_ec::stats_write(17, 3, 3, st);
        uint64_t w = 0;
        std::map<int, std::vector<double>> back;
        CHECK(llama_ec::stats_read(text, 3, 3, w, back), "stats: read back");
        CHECK(w == 17 && back.size() == 2, "stats: windows %llu, layers %zu", (unsigned long long) w, back.size());
        CHECK(back.count(0) && std::fabs(back[0][0] - 1.5) < 1e-9 && std::fabs(back[0][2] - 2e-7) < 1e-12, "stats: values");
        CHECK(back.count(2) && back[2][2] == 5, "stats: layer 2");
        CHECK(!llama_ec::stats_read(text, 4, 3, w, back), "stats: another layer count");
        CHECK(!llama_ec::stats_read(text, 3, 4, w, back), "stats: another expert count");
        CHECK(!llama_ec::stats_read("nonsense", 3, 3, w, back), "stats: not a statistics file");
        CHECK(!llama_ec::stats_read("llama-expert-stats 1\nwindows 1 layers 3 experts 3\nL 0 1 -2 3\n", 3, 3, w, back), "stats: negative");
        CHECK(!llama_ec::stats_read("llama-expert-stats 1\nwindows 1 layers 3 experts 3\nL 5 1 2 3\n", 3, 3, w, back), "stats: layer out of range");
        CHECK(!llama_ec::stats_read("llama-expert-stats 1\nwindows 1 layers 3 experts 3\nL 0 1 2\n", 3, 3, w, back), "stats: short line");
    }
}

//
// the mixed path on a small model
//

static const int n_embd = 128, n_ff = 128, n_head = 4, n_layer = 2, n_vocab = 64, n_expert = 8, n_expert_used = 2;

static float test_val(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return ((float) ((s >> 8) & 0xffff) / 65535.0f - 0.5f) * 0.5f;
}

// the memory kinds of the ubatch rule's test (docs/DECISIONS.md 82): a K/V of the whole context (llama), a K/V with a SWA part
// beside it (gpt-oss: every other layer SWA), a hybrid of a recurrent state and a K/V (lfm2moe: every other layer a short
// convolution); all MoE, the same expert tensors
enum test_arch { ARCH_LLAMA, ARCH_ISWA, ARCH_RECURRENT };
static const int test_n_swa = 32;

static bool write_model(const std::string & path, int n_layer = ::n_layer, test_arch arch = ARCH_LLAMA) {
    const char * an = arch == ARCH_ISWA ? "gpt-oss" : arch == ARCH_RECURRENT ? "lfm2moe" : "llama";
    auto key = [&](const char * k) { return std::string(an) + "." + k; };
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", an);
    gguf_set_val_str(g, "general.name", "expert cache test");
    gguf_set_val_u32(g, key("context_length").c_str(), 256);
    gguf_set_val_u32(g, key("embedding_length").c_str(), n_embd);
    gguf_set_val_u32(g, key("feed_forward_length").c_str(), n_ff);
    gguf_set_val_u32(g, key("block_count").c_str(), n_layer);
    gguf_set_val_u32(g, key("attention.head_count").c_str(), n_head);
    if (arch == ARCH_RECURRENT) {
        std::vector<uint32_t> kv(n_layer);
        for (int il = 0; il < n_layer; ++il) {
            kv[il] = il % 2 == 0 ? 0 : n_head; // 0: a short convolution layer (the recurrent state)
        }
        gguf_set_arr_data(g, key("attention.head_count_kv").c_str(), GGUF_TYPE_UINT32, kv.data(), n_layer);
        gguf_set_val_u32(g, key("shortconv.l_cache").c_str(), 3);
        gguf_set_val_u32(g, key("expert_feed_forward_length").c_str(), n_ff);
        gguf_set_val_u32(g, key("expert_gating_func").c_str(), 2); // sigmoid
    } else {
        gguf_set_val_u32(g, key("attention.head_count_kv").c_str(), n_head);
    }
    if (arch == ARCH_ISWA) {
        gguf_set_val_u32(g, key("expert_feed_forward_length").c_str(), n_ff);
        gguf_set_val_u32(g, key("attention.sliding_window").c_str(), test_n_swa);
    }
    gguf_set_val_u32(g, key("expert_count").c_str(), n_expert);
    gguf_set_val_u32(g, key("expert_used_count").c_str(), n_expert_used);
    gguf_set_val_f32(g, key("attention.layer_norm_rms_epsilon").c_str(), 1e-5f);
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
        int64_t     ne0, ne1, ne2;
    };
    std::vector<spec> specs = {
        { "token_embd.weight",  GGML_TYPE_Q8_0, n_embd, n_vocab, 1 },
        { arch == ARCH_RECURRENT ? "token_embd_norm.weight" : "output_norm.weight", GGML_TYPE_F32, n_embd, 1, 1 },
        { "output.weight",      GGML_TYPE_Q8_0, n_embd, n_vocab, 1 },
    };
    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        const bool conv = arch == ARCH_RECURRENT && il % 2 == 0;
        specs.push_back({ p + "attn_norm.weight",     GGML_TYPE_F32,  n_embd, 1,      1 });
        if (conv) {
            specs.push_back({ p + "shortconv.conv.weight",     GGML_TYPE_F32,  3,      n_embd,   1 });
            specs.push_back({ p + "shortconv.in_proj.weight",  GGML_TYPE_Q8_0, n_embd, 3*n_embd, 1 });
            specs.push_back({ p + "shortconv.out_proj.weight", GGML_TYPE_Q8_0, n_embd, n_embd,   1 });
        } else {
            specs.push_back({ p + "attn_q.weight",        GGML_TYPE_Q8_0, n_embd, n_embd, 1 });
            specs.push_back({ p + "attn_k.weight",        GGML_TYPE_Q8_0, n_embd, n_embd, 1 });
            specs.push_back({ p + "attn_v.weight",        GGML_TYPE_Q8_0, n_embd, n_embd, 1 });
            specs.push_back({ p + "attn_output.weight",   GGML_TYPE_Q8_0, n_embd, n_embd, 1 });
        }
        if (arch == ARCH_RECURRENT && !conv) {
            specs.push_back({ p + "attn_q_norm.weight", GGML_TYPE_F32, n_embd/n_head, 1, 1 });
            specs.push_back({ p + "attn_k_norm.weight", GGML_TYPE_F32, n_embd/n_head, 1, 1 });
        }
        if (arch == ARCH_ISWA) {
            specs.push_back({ p + "post_attention_norm.weight", GGML_TYPE_F32, n_embd,   1, 1 });
            specs.push_back({ p + "attn_output.bias",           GGML_TYPE_F32, n_embd,   1, 1 });
            specs.push_back({ p + "attn_sinks.weight",          GGML_TYPE_F32, n_head,   1, 1 });
            specs.push_back({ p + "ffn_gate_inp.bias",          GGML_TYPE_F32, n_expert, 1, 1 });
            specs.push_back({ p + "ffn_gate_exps.bias",         GGML_TYPE_F32, n_ff,   n_expert, 1 });
            specs.push_back({ p + "ffn_up_exps.bias",           GGML_TYPE_F32, n_ff,   n_expert, 1 });
            specs.push_back({ p + "ffn_down_exps.bias",         GGML_TYPE_F32, n_embd, n_expert, 1 });
        } else {
            specs.push_back({ p + "ffn_norm.weight",      GGML_TYPE_F32,  n_embd, 1,      1 });
        }
        if (arch == ARCH_RECURRENT) {
            specs.push_back({ p + "exp_probs_b.bias", GGML_TYPE_F32, n_expert, 1, 1 });
        }
        specs.push_back({ p + "ffn_gate_inp.weight",  GGML_TYPE_F32,  n_embd, n_expert, 1 });
        specs.push_back({ p + "ffn_gate_exps.weight", GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert });
        specs.push_back({ p + "ffn_up_exps.weight",   GGML_TYPE_Q4_0, n_embd, n_ff,   n_expert });
        specs.push_back({ p + "ffn_down_exps.weight", GGML_TYPE_Q4_0, n_ff,   n_embd, n_expert });
    }

    size_t mem = ggml_tensor_overhead() * (specs.size() + 4);
    for (const auto & s : specs) {
        mem += ggml_row_size(s.type, s.ne0) * s.ne1 * s.ne2 + 64;
    }
    ggml_init_params ip = { mem, nullptr, false };
    ggml_context * ctx = ggml_init(ip);
    uint32_t seed = 11;
    for (const auto & s : specs) {
        ggml_tensor * t = s.ne2 > 1 ? ggml_new_tensor_3d(ctx, s.type, s.ne0, s.ne1, s.ne2) :
                          s.ne1 > 1 ? ggml_new_tensor_2d(ctx, s.type, s.ne0, s.ne1) : ggml_new_tensor_1d(ctx, s.type, s.ne0);
        ggml_set_name(t, s.name.c_str());
        std::vector<float> f(s.ne0 * s.ne1 * s.ne2);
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
            ggml_quantize_chunk(s.type, f.data(), t->data, 0, s.ne1 * s.ne2, s.ne0, nullptr);
        }
        gguf_add_tensor(g, t);
    }
    const bool ok = gguf_write_to_file(g, path.c_str(), false);
    gguf_free(g);
    ggml_free(ctx);
    return ok;
}

// the log lines of the library, to check what the cache did
static std::mutex log_mutex;
static std::string log_text;

static void log_cb(ggml_log_level level, const char * text, void *) {
    std::lock_guard<std::mutex> lock(log_mutex);
    log_text += text;
    static const bool verbose = getenv("TEST_EXPERT_CACHE_VERBOSE") != nullptr; // every log line to stderr
    if (level == GGML_LOG_LEVEL_ERROR || verbose) {
        fputs(text, stderr);
    }
}

static int count_of(const std::string & s, const std::string & what) {
    int n = 0;
    for (size_t p = s.find(what); p != std::string::npos; p = s.find(what, p + 1)) {
        n++;
    }
    return n;
}

// a prompt of n_prompt tokens, then n_gen single-token decodes; the logits of the prompt's last token and of every decode
static bool run_request(llama_context * ctx, int n_prompt, int n_gen, int pos0, std::vector<float> & out) {
    llama_batch b = llama_batch_init(n_prompt, 0, 1);
    for (int i = 0; i < n_prompt; i++) {
        b.token[i]     = (i * 7 + 3 + pos0) % n_vocab;
        b.pos[i]       = pos0 + i;
        b.n_seq_id[i]  = 1;
        b.seq_id[i][0] = 0;
        b.logits[i]    = i == n_prompt - 1;
    }
    b.n_tokens = n_prompt;
    bool ok = llama_decode(ctx, b) == 0;
    const float * l = ok ? llama_get_logits_ith(ctx, -1) : nullptr;
    if (l) {
        out.insert(out.end(), l, l + n_vocab);
    }
    for (int i = 0; ok && i < n_gen; i++) {
        b.n_tokens     = 1;
        b.token[0]     = (i * 5 + 1) % n_vocab;
        b.pos[0]       = pos0 + n_prompt + i;
        b.n_seq_id[0]  = 1;
        b.seq_id[0][0] = 0;
        b.logits[0]    = true;
        ok = llama_decode(ctx, b) == 0;
        l = ok ? llama_get_logits_ith(ctx, -1) : nullptr;
        if (l) {
            out.insert(out.end(), l, l + n_vocab);
        }
    }
    llama_batch_free(b);
    return ok;
}

// the model with its experts in host memory (dual-buffer copies) and the rest on the GPU (gpu) or the CPU; two requests;
// exps_gpu: the old placement with every expert on the GPU too (the reference of the device's own numbers)
// dyn: a dynamic KV (256 cells growing to 1024) and a long prompt: the KV growth takes room from a filled cache
static bool run(const std::string & path, bool gpu, std::vector<float> & logits, bool exps_gpu = false, bool dyn = false,
        bool prompt = false) {
    llama_model_params mp = llama_model_default_params();
    static const llama_model_tensor_buft_override ovr[] = {
        { "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    mp.n_gpu_layers          = gpu ? 99 : 0;
    mp.tensor_buft_overrides = gpu && !exps_gpu ? ovr : nullptr;
    mp.use_extra_bufts       = true;
    mp.dual_buffer           = true;
    mp.load_mode             = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        return false;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx      = 128;
    cp.n_batch    = 64;
    cp.n_ubatch   = 64;
    cp.n_threads  = 2;
    cp.op_offload = false; // the prompt on the CPU too: the comparison is about the generation
    if (prompt) {
        cp.op_offload = true; // the prompt's old path: the experts uploaded (the cached ones read from the banks)
    }
    if (dyn) {
        cp.n_ctx           = 1024;
        cp.n_ctx_init      = 256;
        cp.n_batch         = 512;
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED; // the dynamic KV needs a V cache that is not transposed
    }
    llama_context * ctx = llama_init_from_model(model, cp);
    bool ok = ctx != nullptr;
    if (dyn) {
        // a short request fills the cache, the long prompt after it needs room for its K/V
        ok = ok && run_request(ctx, 9, 4, 0, logits);
        ok = ok && run_request(ctx, 300, 12, 13, logits);
        llama_free(ctx);
        llama_model_free(model);
        return ok;
    }
    if (prompt) {
        // two 48-token prompts (large batches: the op offload) with a few tokens each
        ok = ok && run_request(ctx, 48, 3, 0, logits);
        ok = ok && run_request(ctx, 48, 3, 51, logits);
        if (ok) {
            llama_expert_cache_report(ctx, 0, 1);
        }
        llama_free(ctx);
        llama_model_free(model);
        return ok;
    }
    ok = ok && run_request(ctx, 9, 12, 0, logits);
    if (ok) {
        llama_expert_cache_report(ctx, 0, 1);
    }
    ok = ok && run_request(ctx, 5, 9, 21, logits);
    if (ok) {
        llama_expert_cache_report(ctx, 0, 2);
    }
    llama_free(ctx);
    llama_model_free(model);
    return ok;
}

// requests with the cache resized between them (down, up, down, up), each a 16-token prompt (a mixed-path ubatch of several
// tokens) and single tokens
static bool run_resizes(const std::string & path, bool gpu, std::vector<float> & logits, bool exps_gpu = false) {
    llama_model_params mp = llama_model_default_params();
    static const llama_model_tensor_buft_override ovr[] = {
        { "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    mp.n_gpu_layers          = gpu ? 99 : 0;
    mp.tensor_buft_overrides = gpu && !exps_gpu ? ovr : nullptr;
    mp.use_extra_bufts       = true;
    mp.dual_buffer           = true;
    mp.load_mode             = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        return false;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx      = 256;
    cp.n_batch    = 64;
    cp.n_ubatch   = 64;
    cp.n_threads  = 2;
    cp.op_offload = false;
    llama_context * ctx = llama_init_from_model(model, cp);
    bool ok = ctx != nullptr;
    // as loaded (every expert), part, all, part, less, all; the 48-token prompts (odd) with a cache
    const size_t sizes[] = { 0, 150u << 10, 4u << 20, 300u << 10, 70u << 10, 4u << 20 };
    static_assert(16 + 4 + 48 + 4 + 16 + 4 + 48 + 4 + 16 + 4 + 48 + 4 <= 256, "the context");
    int pos = 0;
    for (size_t i = 0; ok && i < sizeof(sizes)/sizeof(sizes[0]); i++) {
        if (i > 0) {
            llama_expert_cache_resize(ctx, sizes[i]);
        }
        const int n_prompt = i % 2 ? 48 : 16; // a large batch (the prompt's mixed path) and a small one
        ok = run_request(ctx, n_prompt, 4, pos, logits);
        llama_expert_cache_report(ctx, 0, (int) i);
        pos += n_prompt + 4;
    }
    llama_free(ctx);
    llama_model_free(model);
    return ok;
}

static double max_abs(const std::vector<float> & v) {
    double m = 0;
    for (float x : v) {
        m = std::max(m, (double) std::fabs(x));
    }
    return m;
}

static double max_diff(const std::vector<float> & a, const std::vector<float> & b) {
    double m = a.size() == b.size() ? 0 : INFINITY;
    for (size_t i = 0; i < a.size() && i < b.size(); i++) {
        m = std::max(m, (double) std::fabs(a[i] - b[i]));
    }
    return m;
}

static void test_mixed(const std::string & path, const std::string & dir, bool gpu) {
    const char * where = gpu ? "GPU" : "CPU as the device";
    set_env("LLAMA_EXPERT_CACHE_TEST_DEVICE", gpu ? nullptr : "cpu");
    set_env("LLAMA_EXPERT_CACHE_WINDOW", "2");
    set_env("LLAMA_EXPERT_CACHE_SWAPS", "1");
    set_env("LLAMA_EXPERT_CACHE_DECAY", "0.5");
    set_env("LLAMA_EXPERT_CACHE_TIMING", "1");
    set_env("LLAMA_EXPERT_CACHE_DIR", nullptr);
    set_env("LLAMA_EXPERT_CACHE_PREFILL", "1");
    set_env("LLAMA_EXPERT_CACHE_PREFILL_MIN_HIT", "0"); // the large batches (48 tokens) on the mixed path too
    set_env("LLAMA_EXPERT_CACHE_EXEC", "stream");      // the stream path where the device has the exchange (the default: split)

    // the old path: the cache off, the same placement
    std::vector<float> ref;
    set_env("LLAMA_EXPERT_CACHE", "0");
    log_text.clear();
    CHECK(run(path, gpu, ref), "%s: the run without the cache", where);
    CHECK(log_text.find("expert cache: off") != std::string::npos, "%s: the cache is off", where);
    // the old placement's token, split by split, and its ops (docs/DECISIONS.md 75)
    CHECK(log_text.find("llama_context: slot 0, task 1: a token, every split on its own:") != std::string::npos,
        "%s: the time of a token without the cache", where);
    CHECK(log_text.find(" device ops, ") != std::string::npos, "%s: the ops of a token without the cache", where);
    // on a GPU the experts' own numbers: the old path with every expert on the GPU; the mixed path lies between the two
    std::vector<float> ref_dev;
    double d_dev = 0;
    if (gpu) {
        CHECK(run(path, gpu, ref_dev, true), "%s: the run with the experts on the GPU", where);
        d_dev = max_diff(ref, ref_dev);
        printf("%s: the old path, experts on the GPU against the CPU: max |logit difference| %.3g\n", where, d_dev);
    }
    set_env("LLAMA_EXPERT_CACHE", nullptr);
    const double scale = std::max(1.0, max_abs(ref));
    // the device side of the CPU computes from the original format, the CPU side from the repacked one: the dot products
    // are the same integers, the sums in another order. A GPU computes in its own way: the bound is its own difference from
    // the CPU (and every expert cached gives the GPU's own numbers)
    const double tol = gpu ? 1.25*d_dev + 1e-3*scale : 1e-3*scale;

    // an expert is 3 x 9216 bytes: a few slots, about half, every expert; and a cache with no slot (the CPU side only)
    const char * sizes[] = { "0.000001", "0.07", "0.2", "4" };
    for (const char * mib : sizes) {
        set_env("LLAMA_EXPERT_CACHE_MAX_MIB", mib);
        std::vector<float> got;
        log_text.clear();
        CHECK(run(path, gpu, got), "%s, %s MiB: the run with the cache", where, mib);
        const double d = max_diff(ref, got);
        printf("%s, cache %s MiB: max |logit difference| %.3g (scale %.3g, tolerance %.3g)\n", where, mib, d, scale, tol);
        CHECK(d <= tol, "%s, %s MiB: the logits differ by %.3g > %.3g", where, mib, d, tol);
        if (gpu && strcmp(mib, "4") == 0) {
            const double dd = max_diff(ref_dev, got);
            printf("%s, every expert cached against the old path with the experts on the GPU: %.3g\n", where, dd);
            // the device side runs one expert per row (no duplicate id per token): another kernel of the GPU than the old path's
            CHECK(dd <= tol, "%s: every expert cached is within the GPU's own difference (%.3g)", where, dd);
        }
        CHECK(log_text.find("expert cache: 2 of 2 MoE layers") != std::string::npos, "%s, %s MiB: both layers cached", where, mib);
        CHECK(log_text.find("runs the old way") == std::string::npos, "%s, %s MiB: no layer runs the old way", where, mib);
        const bool part = strcmp(mib, "0.07") == 0 || strcmp(mib, "0.2") == 0;
        const bool none = strcmp(mib, "0.000001") == 0;
        if (!none) {
            CHECK(log_text.find("the CPU side skipped in") != std::string::npos, "%s, %s MiB: the share of the skipped CPU sides", where, mib);
        }
        if (strcmp(mib, "4") == 0) {
            CHECK(log_text.find("CPU side none (every expert cached)") != std::string::npos, "%s: every expert cached: the device only", where);
        }
        if (part) {
            // the window lines, and swaps queued (window 2, one swap per layer and window)
            CHECK(count_of(log_text, "expert cache: window ") >= 5, "%s, %s MiB: the window lines", where, mib);
            CHECK(log_text.find(" swaps (0.0 MiB)") == std::string::npos || count_of(log_text, " 0 swaps") < count_of(log_text, "expert cache: window "),
                "%s, %s MiB: some window has swaps", where, mib);
        }
        if (!none) {
            CHECK(log_text.find("resize: expert cache:") != std::string::npos || log_text.find("expert cache: the free device memory") != std::string::npos,
                "%s, %s MiB: the cache was sized", where, mib);
        }
        CHECK(count_of(log_text, "summary:") >= 2, "%s, %s MiB: a report per request", where, mib);
        // the stream path where the device runs the exchange (the CPU as the device), else the split path
        if (part) {
            const bool stream = log_text.find("generation on the stream path") != std::string::npos;
            CHECK(stream == !gpu || (gpu && log_text.find("generation on the split path") != std::string::npos),
                "%s, %s MiB: generation on the %s path", where, mib, gpu ? "split (Vulkan has no exchange)" : "stream");
            if (!gpu) {
                CHECK(log_text.find(", the helper ") != std::string::npos, "%s, %s MiB: the helper computed the CPU side", where, mib);
                CHECK(log_text.find("the stream path's helper computes with ") != std::string::npos &&
                    log_text.find("(a pool of its own)") != std::string::npos, "%s, %s MiB: the helper's thread pool", where, mib);
                CHECK(log_text.find("the stream path failed") == std::string::npos, "%s, %s MiB: no wait timed out", where, mib);
            }
        }
        if (gpu && part) {
            CHECK(log_text.find("did not overlap") == std::string::npos, "%s, %s MiB: the two sides overlapped", where, mib);
            CHECK(log_text.find("per token: CPU") != std::string::npos, "%s, %s MiB: the timed tokens per layer", where, mib);
            CHECK(log_text.find("a token, every split on its own:") != std::string::npos, "%s, %s MiB: the time of a token", where, mib);
        }
    }

    // the banks reallocated between requests, then computed on (single tokens and 16-token ubatches)
    {
        set_env("LLAMA_EXPERT_CACHE_MAX_MIB", nullptr);
        std::vector<float> ref_rs, got_rs;
        set_env("LLAMA_EXPERT_CACHE", "0");
        CHECK(run_resizes(path, gpu, ref_rs), "%s: the requests without the cache", where);
        std::vector<float> ref_rs_dev;
        double tol_rs = tol;
        if (gpu) {
            CHECK(run_resizes(path, gpu, ref_rs_dev, true), "%s: the requests with the experts on the GPU", where);
            tol_rs = 1.25*max_diff(ref_rs, ref_rs_dev) + 1e-3*scale;
        }
        set_env("LLAMA_EXPERT_CACHE", nullptr);
        log_text.clear();
        CHECK(run_resizes(path, gpu, got_rs), "%s: the requests with the cache resized between them", where);
        const int n_down = count_of(log_text, "requested: ");
        const double d = max_diff(ref_rs, got_rs);
        printf("%s, the cache resized between requests (%d resizes): max |logit difference| %.3g (tolerance %.3g)\n", where, n_down, d, tol_rs);
        CHECK(d <= tol_rs, "%s, resized between requests: the logits differ by %.3g > %.3g", where, d, tol_rs);
        CHECK(n_down >= 4, "%s: the resizes between the requests (%d)", where, n_down);
        CHECK(log_text.find("MiB copied on the device") != std::string::npos, "%s: the resize lines", where);
        if (gpu) { // with the CPU as the device the whole graph is one split: its statistics are not kept
            CHECK(log_text.find("tokens on the mixed path (the expected hit), hit") != std::string::npos, "%s: the prompt's large batches on the mixed path", where);
        }
    }

    // the split path, the default, against the stream path (the CPU as the device: the same numbers); a reserve for the
    // device's other users (LLAMA_EXPERT_CACHE_RESERVE_MIB) on the way
    if (!gpu) {
        set_env("LLAMA_EXPERT_CACHE_MAX_MIB", "0.07");
        set_env("LLAMA_EXPERT_CACHE_EXEC", nullptr);
        set_env("LLAMA_EXPERT_CACHE_RESERVE_MIB", "0.01");
        std::vector<float> got_split;
        log_text.clear();
        CHECK(run(path, gpu, got_split), "%s: the split path", where);
        const double d = max_diff(ref, got_split);
        printf("%s, the split path (the default): max |logit difference| %.3g\n", where, d);
        CHECK(d <= tol, "%s, the split path: the logits differ by %.3g > %.3g", where, d, tol);
        CHECK(log_text.find("generation on the split path (the default; LLAMA_EXPERT_CACHE_EXEC=stream turns the stream path on)") !=
            std::string::npos, "%s: the split path is the default", where);
        CHECK(log_text.find("MiB left free for other users of the device") != std::string::npos, "%s: the reserve's line", where);
        set_env("LLAMA_EXPERT_CACHE_RESERVE_MIB", nullptr);
        set_env("LLAMA_EXPERT_CACHE_EXEC", "stream");
        set_env("LLAMA_EXPERT_CACHE_MAX_MIB", nullptr);
    }

    // the prompt's old path (op offload): the cached experts read from the banks, the others uploaded (their ids -1 on the
    // other side); against the old placement, and the copies of LLAMA_EXPERT_CACHE_PROMPT_BANKS=0
    {
        set_env("LLAMA_EXPERT_CACHE_PREFILL", nullptr);
        std::vector<float> ref_pp, ref_pp_dev, got_pp, got_pp_copy;
        set_env("LLAMA_EXPERT_CACHE", "0");
        CHECK(run(path, gpu, ref_pp, false, false, true), "%s: the prompts without the cache", where);
        double tol_pp = tol;
        if (gpu) {
            CHECK(run(path, gpu, ref_pp_dev, true, false, true), "%s: the prompts with the experts on the GPU", where);
            tol_pp = 1.25*max_diff(ref_pp, ref_pp_dev) + 1e-3*scale;
        }
        set_env("LLAMA_EXPERT_CACHE", nullptr);
        set_env("LLAMA_EXPERT_CACHE_MAX_MIB", "0.07");

        // the default: the staging (docs/DECISIONS.md 77), the uncached experts uploaded once per ubatch into the staging
        // slots, one layer ahead; with the op profile of a prompt batch and a generated token
        std::vector<float> got_st;
        set_env("LLAMA_OP_PROFILE", "gen,prompt");
        log_text.clear();
        CHECK(run(path, gpu, got_st, false, false, true), "%s: the prompts staged", where);
        set_env("LLAMA_OP_PROFILE", nullptr);
        double d = max_diff(ref_pp, got_st);
        printf("%s, the prompt staged: max |logit difference| %.3g (tolerance %.3g)\n", where, d, tol_pp);
        CHECK(d <= tol_pp, "%s, the prompt staged: the logits differ by %.3g > %.3g", where, d, tol_pp);
        CHECK(log_text.find("the prompt's staging area: 2 slots of") != std::string::npos, "%s: the staging area", where);
        // two requests in the report: two ubatches, each uncached expert uploaded once in each (the swaps between the requests
        // change which are uncached: up to 2 x the larger set); the last layer computes the output token only (not staged)
        {
            const size_t p0 = log_text.find("96 tokens staged in 2 ubatches (the cached experts from the banks, each uncached one uploaded once per ubatch");
            const size_t p1 = p0 == std::string::npos ? p0 : log_text.find(" = ", p0);
            const double x  = p1 == std::string::npos ? -1.0 : atof(log_text.c_str() + p1 + 3);
            CHECK(x >= 1.0 && x <= 2.0 + 1e-9 && log_text.find("2 layer uploads, no id readback", p0) != std::string::npos,
                "%s: the prompt staged, the uncached experts once per ubatch (%.2f x)", where, x);
        }
        CHECK(log_text.find("tokens on the old path") == std::string::npos, "%s: no prompt batch on the old path", where);
        if (gpu) { // the CPU as the device: its bank and staging views are host memory, the GPU's op offload reads them
            CHECK(log_text.find("id readbacks") == std::string::npos || log_text.find(" 0 id readbacks") != std::string::npos,
                "%s: no id readback in the staged prompt", where);
        }
        CHECK(log_text.find("op_profile: a prompt batch (48 tokens):") != std::string::npos, "%s: the op profile of a prompt batch", where);
        CHECK(log_text.find("op_profile: a generated token (1 tokens):") != std::string::npos, "%s: the op profile of a token", where);
        CHECK(log_text.find("op_profile: a prompt batch: by op:   MUL_MAT_ID") != std::string::npos, "%s: the op profile by op", where);
        CHECK(log_text.find("op_profile: a prompt batch: by name: ffn_moe_stage_") != std::string::npos ||
            log_text.find("ffn_moe_stage_") != std::string::npos, "%s: the staged products in the op profile", where);
        if (getenv("TEST_EXPERT_CACHE_PROFILE")) {
            for (size_t p0 = log_text.find("op_profile:"); p0 != std::string::npos; p0 = log_text.find("op_profile:", p0 + 1)) {
                const size_t e = log_text.find('\n', p0);
                printf("  %s\n", log_text.substr(p0, e - p0).c_str());
            }
        }

        // the old path (LLAMA_EXPERT_CACHE_PROMPT_STAGE=0): the op offload, the cached experts from the banks
        set_env("LLAMA_EXPERT_CACHE_PROMPT_STAGE", "0");
        log_text.clear();
        CHECK(run(path, gpu, got_pp, false, false, true), "%s: the prompts with the cache", where);
        d = max_diff(ref_pp, got_pp);
        printf("%s, the prompt's old path from the banks: max |logit difference| %.3g (tolerance %.3g)\n", where, d, tol_pp);
        CHECK(d <= tol_pp, "%s, the prompt from the banks: the logits differ by %.3g > %.3g", where, d, tol_pp);
        CHECK(log_text.find("tokens on the old path (op offload; the cached experts read from the banks") != std::string::npos,
            "%s: the prompt's old path from the banks", where);
        if (gpu) {
            CHECK(log_text.find("MiB of experts uploaded, 0 MiB copied on the device") != std::string::npos,
                "%s: the prompt uploads without copies on the device", where);
        }
        set_env("LLAMA_EXPERT_CACHE_PROMPT_BANKS", "0");
        log_text.clear();
        CHECK(run(path, gpu, got_pp_copy, false, false, true), "%s: the prompts with the copies", where);
        d = max_diff(ref_pp, got_pp_copy);
        printf("%s, the prompt's old path with the copies (LLAMA_EXPERT_CACHE_PROMPT_BANKS=0): max |logit difference| %.3g\n", where, d);
        CHECK(d <= tol_pp, "%s, the prompt with the copies: the logits differ by %.3g > %.3g", where, d, tol_pp);
        CHECK(log_text.find("the cached experts copied into the upload") != std::string::npos, "%s: the copies' line", where);
        set_env("LLAMA_EXPERT_CACHE_PROMPT_BANKS", nullptr);
        set_env("LLAMA_EXPERT_CACHE_PROMPT_STAGE", nullptr);
        set_env("LLAMA_EXPERT_CACHE_MAX_MIB", nullptr);
        set_env("LLAMA_EXPERT_CACHE_PREFILL", "1");
    }

    // a filled cache gives room to the KV (dynamic, a fixed budget of 1 MiB): the experts it keeps are copied on the device
    if (gpu) {
        set_env("LLAMA_ZONES_HEADROOM_MIB", "1");
        set_env("LLAMA_EXPERT_CACHE_MAX_MIB", nullptr);
        set_env("LLAMA_EXPERT_CACHE_STEP_MIB", "0.01"); // a partial shrink (the default step would free the whole small cache)
        std::vector<float> ref_dyn, ref_dyn_dev, got_dyn;
        set_env("LLAMA_EXPERT_CACHE", "0");
        CHECK(run(path, gpu, ref_dyn, false, true), "%s: the dynamic KV run without the cache", where);
        CHECK(run(path, gpu, ref_dyn_dev, true, true), "%s: the dynamic KV run with the experts on the GPU", where);
        set_env("LLAMA_EXPERT_CACHE", nullptr);
        const double tol_dyn = 1.25*max_diff(ref_dyn, ref_dyn_dev) + 1e-3*scale;
        log_text.clear();
        CHECK(run(path, gpu, got_dyn, false, true), "%s: the dynamic KV run with the cache", where);
        const double d = max_diff(ref_dyn, got_dyn);
        printf("%s, dynamic KV, the cache shrinks for it: max |logit difference| %.3g (tolerance %.3g)\n", where, d, tol_dyn);
        CHECK(d <= tol_dyn, "%s, dynamic KV: the logits differ by %.3g > %.3g", where, d, tol_dyn);
        CHECK(log_text.find("the KV or another allocation needs room") != std::string::npos, "%s, dynamic KV: the cache shrank", where);
        // a shrink while a prompt runs drops whole layers (nothing uploaded again), in generation it trims the layers
        printf("%s, dynamic KV: %d shrinks by whole layers, %d resizes that reallocate\n", where, count_of(log_text, "layers dropped whole"),
            count_of(log_text, "layers reallocated"));
        CHECK(log_text.find("layers dropped whole, 0 MiB uploaded") != std::string::npos, "%s, dynamic KV: a prompt's shrink drops whole layers", where);
        // generation: the compute buffer for small batches only, the large one back for the next prompt
        CHECK(log_text.find("the compute buffer for batches of up to") != std::string::npos, "%s, dynamic KV: the small compute buffer", where);
        set_env("LLAMA_ZONES_HEADROOM_MIB", nullptr);
        set_env("LLAMA_EXPERT_CACHE_STEP_MIB", nullptr);
    }

    // the statistics: saved at exit, read by the next load
    set_env("LLAMA_EXPERT_CACHE_MAX_MIB", "0.07");
    set_env("LLAMA_EXPERT_CACHE_DIR", dir.c_str());
    set_env("LLAMA_EXPERT_CACHE_DECAY", "1"); // the counters are the counts
    std::vector<float> got;
    log_text.clear();
    CHECK(run(path, gpu, got), "%s: the run with statistics", where);
    CHECK(log_text.find("statistics saved (exit)") != std::string::npos, "%s: saved at exit", where);
    std::string file;
    for (const auto & e : std::filesystem::directory_iterator(dir)) {
        if (e.path().extension() == ".expert-stats") {
            file = e.path().string();
        }
    }
    CHECK(!file.empty(), "%s: the statistics file", where);
    if (!file.empty()) {
        std::ifstream in(file, std::ios::binary);
        std::stringstream ss;
        ss << in.rdbuf();
        uint64_t w = 0;
        std::map<int, std::vector<double>> st;
        CHECK(llama_ec::stats_read(ss.str(), n_layer, n_expert, w, st), "%s: the statistics file reads back", where);
        const int n_win = count_of(log_text, "expert cache: window ");
        CHECK((int) w == n_win && st.size() == (size_t) n_layer, "%s: %llu windows saved, %d logged, %zu layers", where,
            (unsigned long long) w, n_win, st.size());
        // the device counts: every layer, the experts per token times the generated tokens (12 + 9)
        for (const auto & [il, c] : st) {
            double sum = 0;
            for (double v : c) {
                sum += v;
            }
            CHECK(std::fabs(sum - n_expert_used*21.0) < 1e-6, "%s: layer %d counts %g selections, want %d", where, il, sum, n_expert_used*21);
        }
    }
    log_text.clear();
    got.clear();
    CHECK(run(path, gpu, got), "%s: the run that loads the statistics", where);
    CHECK(log_text.find("(loaded, ") != std::string::npos, "%s: the statistics loaded", where);
    set_env("LLAMA_EXPERT_CACHE_DECAY", "0.5");
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    set_env("LLAMA_EXPERT_CACHE_DIR", nullptr);
    set_env("LLAMA_EXPERT_CACHE_MAX_MIB", nullptr);
    set_env("LLAMA_EXPERT_CACHE_TEST_DEVICE", nullptr);
    set_env("LLAMA_EXPERT_CACHE_PREFILL", nullptr);
}

// the prompt's staging with more staged layers than slots (docs/DECISIONS.md 77): a deeper model (the last layer computes the
// output token only, it is not staged), two requests with 48-token prompts, 2 and 3 slots; the logits against the old
// placement, every staged layer uploaded once per ubatch
static void test_stage(const std::string & path, bool gpu, int n_layer_model) {
    const char * where = gpu ? "GPU" : "CPU as the device";
    set_env("LLAMA_EXPERT_CACHE_TEST_DEVICE", gpu ? nullptr : "cpu");
    set_env("LLAMA_EXPERT_CACHE_DIR", nullptr);
    std::vector<float> ref, ref_dev;
    set_env("LLAMA_EXPERT_CACHE", "0");
    CHECK(run(path, gpu, ref, false, false, true), "%s, staging: the prompts without the cache", where);
    double tol = 1e-3*std::max(1.0, max_abs(ref));
    if (gpu) {
        CHECK(run(path, gpu, ref_dev, true, false, true), "%s, staging: the prompts with the experts on the GPU", where);
        tol += 1.25*max_diff(ref, ref_dev);
    }
    set_env("LLAMA_EXPERT_CACHE", nullptr);
    for (const char * slots : { "2", "3" }) {
        for (const char * mib : { "0.000001", "0.3" }) { // no expert cached (every one staged), and part of them
            set_env("LLAMA_EXPERT_CACHE_STAGE_SLOTS", slots);
            set_env("LLAMA_EXPERT_CACHE_MAX_MIB", mib);
            std::vector<float> got;
            log_text.clear();
            CHECK(run(path, gpu, got, false, false, true), "%s, staging, %s slots, %s MiB: the prompts", where, slots, mib);
            const double d = max_diff(ref, got);
            printf("%s, staging, %d layers, %s slots, cache %s MiB: max |logit difference| %.3g (tolerance %.3g)\n", where,
                n_layer_model, slots, mib, d, tol);
            CHECK(d <= tol, "%s, staging, %s slots, %s MiB: the logits differ by %.3g > %.3g", where, slots, mib, d, tol);
            const std::string area = std::string("the prompt's staging area: ") + slots + " slots of";
            CHECK(log_text.find(area) != std::string::npos, "%s, staging, %s slots: the area", where, slots);
            const std::string ups = std::to_string(2*(n_layer_model - 1)) + " layer uploads, no id readback";
            CHECK(log_text.find("96 tokens staged in 2 ubatches") != std::string::npos && log_text.find(ups) != std::string::npos,
                "%s, staging, %s slots, %s MiB: every staged layer once per ubatch (%s)", where, slots, mib, ups.c_str());
            CHECK(log_text.find("runs the old way") == std::string::npos, "%s, staging: no layer runs the old way", where);
        }
    }
    set_env("LLAMA_EXPERT_CACHE_STAGE_SLOTS", nullptr);
    set_env("LLAMA_EXPERT_CACHE_MAX_MIB", nullptr);
    set_env("LLAMA_EXPERT_CACHE_TEST_DEVICE", nullptr);
}

// the prompt's ubatch (docs/DECISIONS.md 78): a 600-token prompt in one batch with n_ubatch 64; with room it runs in one
// ubatch of 768, with LLAMA_EXPERT_CACHE_PROMPT_UBATCH=128 in five, with a tight budget in smaller ones (a line says why);
// the logits against the old placement (the same prompt, the cache off)
// where: 0 the experts in host memory (the cache's placement), 1 every weight on the GPU, 2 every weight on the CPU
static size_t   test_margin = 0; // the context's zone_vram_margin (the fit target's free memory) in run_ubatch
static uint32_t test_flex   = 0; // flex layers in run_ubatch (the zones' rule without the cache)

static bool run_ubatch(const std::string & path, std::vector<float> & logits, int where = 0) {
    llama_model_params mp = llama_model_default_params();
    static const llama_model_tensor_buft_override ovr[] = {
        { "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    mp.n_gpu_layers          = where == 2 ? 0 : 99;
    mp.tensor_buft_overrides = where == 0 ? ovr : nullptr;
    mp.use_extra_bufts       = true;
    mp.dual_buffer           = true;
    mp.load_mode             = LLAMA_LOAD_MODE_NONE;
    mp.flex_layers           = test_flex;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        return false;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 1024;
    cp.n_ctx_init      = 256;  // a dynamic KV: the zones' budget
    cp.n_batch         = 1024;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.zone_vram_margin = test_margin;
    llama_context * ctx = llama_init_from_model(model, cp);
    bool ok = ctx != nullptr && run_request(ctx, 600, 3, 0, logits);
    if (ok) {
        llama_expert_cache_report(ctx, 0, 1);
    }
    llama_free(ctx);
    llama_model_free(model);
    return ok;
}

static void test_prompt_ubatch(const std::string & path) {
    std::vector<float> ref, ref_dev;
    set_env("LLAMA_EXPERT_CACHE", "0");
    CHECK(run_ubatch(path, ref), "ubatch: the run without the cache");
    std::vector<float> ref_cpu;
    CHECK(run_ubatch(path, ref_dev, 1), "ubatch: the run with the experts on the GPU");
    CHECK(run_ubatch(path, ref_cpu, 2), "ubatch: the run on the CPU");
    set_env("LLAMA_EXPERT_CACHE", nullptr);
    // the GPU's own difference: the cached experts and the prompt run on it; with a tight budget the zones move layers and
    // the K/V to the CPU too: the difference of the CPU's numbers
    const double tol       = 1e-3*std::max(1.0, max_abs(ref)) + 1.25*max_diff(ref, ref_dev);
    const double tol_tight = tol + 1.25*max_diff(ref, ref_cpu);
    struct c { const char * headroom; const char * cap; const char * want; };
    const c cases[] = {
        { "64", nullptr, "the prompt of 600 tokens in ubatches of 768 tokens (1 ubatches" },
        { "64", "128",   "the prompt of 600 tokens in ubatches of 128 tokens (5 ubatches" },
        { "3",  nullptr, "; no room for 768: " }, // the K/V's growth to the prompt takes most of it
    };
    for (const auto & k : cases) {
        set_env("LLAMA_ZONES_HEADROOM_MIB", k.headroom);
        set_env("LLAMA_EXPERT_CACHE_PROMPT_UBATCH", k.cap);
        std::vector<float> got;
        log_text.clear();
        CHECK(run_ubatch(path, got), "ubatch, budget %s MiB, cap %s: the run", k.headroom, k.cap ? k.cap : "-");
        const double d = max_diff(ref, got);
        const size_t p0 = log_text.find("the prompt of 600 tokens");
        const std::string line = p0 == std::string::npos ? "" : log_text.substr(p0, log_text.find('\n', p0) - p0);
        printf("ubatch, budget %s MiB, cap %s: max |logit difference| %.3g (tolerance %.3g); %s\n", k.headroom, k.cap ? k.cap : "-", d,
            tol, line.c_str());
        if (strcmp(k.headroom, "3") == 0) {
            // no room: the prompt as before (the same ubatches and path as the reference: its logits), the generated tokens
            // with every expert cached on the device (that path's own numbers, test_mixed); against the same budget with the
            // adaptive ubatch off: the same numbers
            const std::vector<float> pr(got.begin(), got.begin() + std::min<size_t>(got.size(), n_vocab));
            const std::vector<float> pr_ref(ref.begin(), ref.begin() + std::min<size_t>(ref.size(), n_vocab));
            const double dp = max_diff(pr_ref, pr);
            set_env("LLAMA_EXPERT_CACHE_PROMPT_ADAPT", "0");
            std::vector<float> ab;
            CHECK(run_ubatch(path, ab), "ubatch, no room: the run with the adaptive ubatch off");
            set_env("LLAMA_EXPERT_CACHE_PROMPT_ADAPT", nullptr);
            const double dab = max_diff(ab, got);
            printf("ubatch, no room: the prompt's logits %.3g from the reference (tolerance %.3g), all %.3g from the adaptive ubatch off\n",
                dp, tol_tight, dab);
            CHECK(dp <= tol_tight, "ubatch, no room: the prompt's logits differ by %.3g > %.3g", dp, tol_tight);
            CHECK(dab <= 1e-3*std::max(1.0, max_abs(ref)), "ubatch, no room: %.3g from the adaptive ubatch off", dab);
        } else {
            CHECK(d <= tol, "ubatch, budget %s MiB: the logits differ by %.3g > %.3g", k.headroom, d, tol);
        }
        CHECK(log_text.find(k.want) != std::string::npos, "ubatch, budget %s MiB, cap %s: %s", k.headroom, k.cap ? k.cap : "-", k.want);
        // the prompt starts with the budget at zero or above, the ubatch the zones allowed in the line (docs/DECISIONS.md 79)
        {
            const char * key = "a batch of 600 tokens starts with the budget at ";
            const size_t q = log_text.find(key);
            const double b = q == std::string::npos ? -1.0 : atof(log_text.c_str() + q + strlen(key));
            CHECK(q != std::string::npos && b >= 0.0, "ubatch, budget %s MiB: the prompt's admission line, the budget %.0f MiB", k.headroom, b);
        }
    }
    // a budget below zero that nothing can make up (the test aid's fixed budget, -8 MiB): the batch is not run (decode returns
    // 1), nothing crashes (docs/DECISIONS.md 79)
    {
        set_env("LLAMA_ZONES_HEADROOM_MIB", "-8");
        set_env("LLAMA_EXPERT_CACHE_PROMPT_UBATCH", nullptr);
        std::vector<float> got;
        log_text.clear();
        const bool ran = run_ubatch(path, got);
        printf("ubatch, budget -8 MiB: the prompt %s\n", ran ? "ran" : "was not run");
        CHECK(!ran, "ubatch, budget -8 MiB: a batch below a zero budget is not run");
        CHECK(log_text.find("the batch is not run") != std::string::npos, "ubatch, budget -8 MiB: the line of the refused batch");
    }
    // the margin (docs/DECISIONS.md 83): without the cache and with no flex step, a budget below zero (the test aid's -8 MiB)
    // that the margin the fit target keeps free covers: the batch runs (the admission's line says the margin gave), the logits
    // as the reference's; a margin smaller than the deficit: the batch is not run
    {
        set_env("LLAMA_EXPERT_CACHE", "0");
        set_env("LLAMA_ZONES_HEADROOM_MIB", "-8");
        set_env("LLAMA_EXPERT_CACHE_PROMPT_UBATCH", nullptr);
        test_flex = 2;
        for (const size_t mib : { (size_t) 64, (size_t) 4 }) {
            test_margin = mib << 20;
            std::vector<float> got;
            log_text.clear();
            const bool ran = run_ubatch(path, got);
            const std::string line = log_text.find("the margin gives") == std::string::npos ? "" :
                log_text.substr(log_text.find("the margin gives"), 120);
            printf("no cache, budget -8 MiB, margin %zu MiB: %s; %s\n", mib, ran ? "ran" : "not run", line.c_str());
            if (mib == 64) {
                CHECK(ran && !line.empty(), "margin 64 MiB: the batch runs, the margin gives");
                CHECK(!ran || max_diff(ref, got) <= tol_tight, "margin 64 MiB: the logits differ by %.3g > %.3g (the flex layers on the CPU)", max_diff(ref, got), tol_tight);
            } else {
                CHECK(!ran && log_text.find("the batch is not run") != std::string::npos, "margin 4 MiB: the batch is not run");
            }
        }
        test_margin = 0;
        test_flex   = 0;
        set_env("LLAMA_EXPERT_CACHE", nullptr);
    }
    // the runtime temporaries in the admission (docs/DECISIONS.md 80): a device pool simulated on this backend (the test aid,
    // KiB per token of the ubatch for the largest node, no fixed part): the booking is the arena for the planned ubatch, made
    // before the batch; the line shows it; with the bound above the budget the ubatch gets smaller (the logits as before), and
    // with nothing that fits the batch is not run
    {
        set_env("LLAMA_RT_RESERVE_MIB", "0");
        set_env("LLAMA_EXPERT_CACHE_PROMPT_UBATCH", nullptr);
        struct r { const char * kib; const char * headroom; bool runs; };
        const r rcases[] = {
            { "16",      "64", true  },  // 768 tokens: 12 MiB, it fits
            { "256",     "64", true  },  // 768 tokens: 192 MiB, a smaller ubatch
            { "1000000", "64", false },  // not even the smallest ubatch
        };
        for (const auto & k : rcases) {
            set_env("LLAMA_RT_TEST_KIB_PER_TOKEN", k.kib);
            set_env("LLAMA_ZONES_HEADROOM_MIB", k.headroom);
            std::vector<float> got;
            log_text.clear();
            const bool ran = run_ubatch(path, got);
            const char * key = "a batch of 600 tokens starts with the budget at ";
            const size_t q = log_text.find(key);
            const std::string line = q == std::string::npos ? "" : log_text.substr(q, log_text.find('\n', q) - q);
            printf("temporaries, %s KiB per token, budget %s MiB: %s; %s\n", k.kib, k.headroom, ran ? "ran" : "not run", line.c_str());
            if (!k.runs) {
                CHECK(!ran, "temporaries, %s KiB per token: the batch is not run", k.kib);
                CHECK(log_text.find("the batch is not run") != std::string::npos, "temporaries, %s KiB per token: the refusal's line", k.kib);
                continue;
            }
            CHECK(ran, "temporaries, %s KiB per token: the run", k.kib);
            const double d = max_diff(ref, got);
            CHECK(d <= tol, "temporaries, %s KiB per token: the logits differ by %.3g > %.3g", k.kib, d, tol);
            const double b = q == std::string::npos ? -1.0 : atof(log_text.c_str() + q + strlen(key));
            CHECK(q != std::string::npos && b >= 0.0, "temporaries, %s KiB per token: the admission line, the budget %.0f MiB", k.kib, b);
            // the ubatch of the line, the booking and the arena reserved before the batch: both at least the ubatch's bound
            const size_t pu = line.find("ubatches of ");
            const size_t pr = line.find("the runtime temporaries ");
            const size_t pa = line.find("(an arena of ");
            CHECK(pu != std::string::npos && pr != std::string::npos && pa != std::string::npos,
                "temporaries, %s KiB per token: the line has the ubatch, the booking and the arena", k.kib);
            if (pu != std::string::npos && pr != std::string::npos && pa != std::string::npos) {
                const double ub    = atof(line.c_str() + pu + strlen("ubatches of "));
                const double rt    = atof(line.c_str() + pr + strlen("the runtime temporaries "));
                const double arena = atof(line.c_str() + pa + strlen("(an arena of "));
                const double bound = ub*atof(k.kib)/1024.0;
                printf("temporaries, %s KiB per token: ubatch %.0f, bound %.1f MiB, booked %.0f MiB, arena %.0f MiB\n", k.kib, ub, bound, rt, arena);
                CHECK(rt >= bound && arena >= bound && arena <= rt, "temporaries, %s KiB per token: booked %.0f, arena %.0f, bound %.1f MiB",
                    k.kib, rt, arena, bound);
                if (strcmp(k.kib, "256") == 0) {
                    CHECK(ub < 768, "temporaries, 256 KiB per token: a smaller ubatch than 768 (%.0f)", ub);
                }
            }
        }
        set_env("LLAMA_RT_TEST_KIB_PER_TOKEN", nullptr);
        set_env("LLAMA_RT_RESERVE_MIB", nullptr);
    }
    // the fixed part of the temporaries (the BLAS handles, the runtime) is memory a measurement sees once it exists: it is not
    // booked as pending again (docs/DECISIONS.md 81). Without the expert cache, a fixed part far above the budget: the batch
    // runs (it was refused: the budget below zero by the fixed part alone)
    {
        set_env("LLAMA_EXPERT_CACHE", "0");
        set_env("LLAMA_RT_TEST_KIB_PER_TOKEN", "1");
        set_env("LLAMA_RT_RESERVE_MIB", "256");
        set_env("LLAMA_ZONES_HEADROOM_MIB", "64");
        std::vector<float> got;
        log_text.clear();
        const bool ran = run_ubatch(path, got);
        printf("no cache, fixed part 256 MiB, budget 64 MiB: %s\n", ran ? "ran" : "not run");
        CHECK(ran && log_text.find("the batch is not run") == std::string::npos, "no cache: the batches run with the fixed part booked");
        if (ran) {
            const double d = max_diff(ref, got);
            CHECK(d <= tol, "no cache: the logits differ by %.3g > %.3g", d, tol);
        }
        set_env("LLAMA_EXPERT_CACHE", nullptr);
        set_env("LLAMA_RT_TEST_KIB_PER_TOKEN", nullptr);
        set_env("LLAMA_RT_RESERVE_MIB", nullptr);
    }
    set_env("LLAMA_ZONES_HEADROOM_MIB", nullptr);
    set_env("LLAMA_EXPERT_CACHE_PROMPT_UBATCH", nullptr);
}

// the background upload of a growth (docs/DECISIONS.md 83): the cache's growth allocates the slots at once and uploads the
// experts on the copy stream, the generation goes on meanwhile with those experts on the CPU side; each queued upload is done
// and made cached (the lines in pairs), the logits as the reference's (the cache off) within the device's difference; with
// LLAMA_EXPERT_CACHE_BG_UPLOAD=0 the uploads wait in the resize (no such line), the same logits
static void test_bg_upload(const std::string & path) {
    std::vector<float> ref, ref_dev;
    set_env("LLAMA_EXPERT_CACHE", "0");
    CHECK(run_ubatch(path, ref), "background: the run without the cache");
    CHECK(run_ubatch(path, ref_dev, 1), "background: the run with the experts on the GPU");
    set_env("LLAMA_EXPERT_CACHE", nullptr);
    const double tol = 1e-3*std::max(1.0, max_abs(ref)) + 1.25*max_diff(ref, ref_dev);
    set_env("LLAMA_ZONES_HEADROOM_MIB", "64");
    for (const char * bg : { (const char *) nullptr, "0" }) {
        set_env("LLAMA_EXPERT_CACHE_BG_UPLOAD", bg);
        std::vector<float> got;
        log_text.clear();
        const bool ran = run_ubatch(path, got);
        const int n_q = count_of(log_text, "uploading in the background");
        const int n_d = count_of(log_text, "the background upload done");
        const double d = max_diff(ref, got);
        printf("background %s: %d queued, %d done; max |logit difference| %.3g (tolerance %.3g)\n", bg ? "off" : "on", n_q, n_d, d, tol);
        CHECK(ran && d <= tol, "background %s: the logits differ by %.3g > %.3g", bg ? "off" : "on", d, tol);
        if (bg) {
            CHECK(n_q == 0 && n_d == 0, "background off: no background upload (%d, %d)", n_q, n_d);
        } else {
            CHECK(n_q >= 1 && n_q == n_d, "background on: every queued upload done (%d queued, %d done)", n_q, n_d);
        }
    }
    set_env("LLAMA_EXPERT_CACHE_BG_UPLOAD", nullptr);
    set_env("LLAMA_ZONES_HEADROOM_MIB", nullptr);
}

// one rule for every device allocation whose size follows the ubatch (docs/DECISIONS.md 82): the same prompt (600 tokens in
// one batch, n_ubatch 64) and 300 generated tokens on three memories, the same code and the same checks, no branch by kind: a
// K/V of the whole context (llama), a K/V with a SWA part made for n_ubatch (gpt-oss), a recurrent state beside a K/V
// (lfm2moe). Each: the prompt's ubatch from the budget (here all of it, 768), the memory takes it (the admission's line: the
// memory's part and the tokens it takes, at least the ubatch), the logits as with the cache off (n_ubatch, the memory as
// made), no failed slot; a memory part that grew for the prompt is back at its made size once the generation's window
// allows it (the grown and the trimmed lines in pairs). A tight budget: the candidates' costs name the memory's part with
// the others, the batch starts with the budget at zero or above
static bool run_rule(const std::string & path, std::vector<float> & logits, int where = 0) {
    llama_model_params mp = llama_model_default_params();
    static const llama_model_tensor_buft_override ovr[] = {
        { "\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type() },
        { nullptr, nullptr },
    };
    mp.n_gpu_layers          = where == 2 ? 0 : 99;
    mp.tensor_buft_overrides = where == 0 ? ovr : nullptr;
    mp.use_extra_bufts       = true;
    mp.dual_buffer           = true;
    mp.load_mode             = LLAMA_LOAD_MODE_NONE;
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        return false;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx           = 1024;
    cp.n_ctx_init      = 512;  // a dynamic KV (the SWA part made for n_ubatch is smaller)
    cp.n_batch         = 1024;
    cp.n_ubatch        = 64;
    cp.n_threads       = 2;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    cp.swa_full        = false; // as the server makes it: the SWA part holds the window and an ubatch
    llama_context * ctx = llama_init_from_model(model, cp);
    bool ok = ctx != nullptr && run_request(ctx, 600, 300, 0, logits);
    llama_free(ctx);
    llama_model_free(model);
    return ok;
}

static std::string line_of(const std::string & text, const char * key) {
    const size_t p = text.find(key);
    return p == std::string::npos ? "" : text.substr(p, text.find('\n', p) - p);
}

static void test_ubatch_rule(const std::string & dir) {
    struct m { test_arch arch; const char * name; };
    const m models[] = {
        { ARCH_LLAMA,     "the whole-context K/V" },
        { ARCH_ISWA,      "the K/V with a SWA part" },
        { ARCH_RECURRENT, "the recurrent state and a K/V" },
    };
    for (const auto & md : models) {
        const std::string path = (std::filesystem::path(dir) / ("rule-" + std::to_string((int) md.arch) + ".gguf")).string();
        CHECK(write_model(path, 4, md.arch), "rule, %s: the model written", md.name);
        std::vector<float> ref, ref_dev;
        set_env("LLAMA_EXPERT_CACHE", "0");
        log_text.clear();
        const bool ran_ref = run_rule(path, ref);
        CHECK(ran_ref, "rule, %s: the run without the cache", md.name);
        CHECK(log_text.find(" > size = ") == std::string::npos, "rule, %s: no slot beyond the memory without the cache", md.name);
        CHECK(run_rule(path, ref_dev, 1), "rule, %s: the run with the experts on the GPU", md.name);
        set_env("LLAMA_EXPERT_CACHE", nullptr);
        const double tol = 1e-3*std::max(1.0, max_abs(ref)) + 1.25*max_diff(ref, ref_dev);

        set_env("LLAMA_ZONES_HEADROOM_MIB", "64");
        std::vector<float> got;
        log_text.clear();
        const bool ran = run_rule(path, got);
        CHECK(ran, "rule, %s: the run", md.name);
        const double d = max_diff(ref, got);
        const std::string pl = line_of(log_text, "the prompt of 600 tokens in ubatches of ");
        const std::string al = line_of(log_text, "a batch of 600 tokens starts with the budget at ");
        printf("rule, %s: max |logit difference| %.3g (tolerance %.3g)\n  %s\n  %s\n", md.name, d, tol, pl.c_str(), al.c_str());
        CHECK(ran && d <= tol, "rule, %s: the logits differ by %.3g > %.3g", md.name, d, tol);
        // the prompt's own logits (one ubatch of 768 against ten of 64, the memory grown or not), within the device's difference
        auto head = [](const std::vector<float> & v) { return std::vector<float>(v.begin(), v.begin() + std::min<size_t>(v.size(), n_vocab)); };
        const double tol_p = 1e-3*std::max(1.0, max_abs(head(ref))) + 1.25*max_diff(head(ref), head(ref_dev));
        const double dp = max_diff(head(ref), head(got));
        printf("rule, %s: the prompt's logits %.3g (tolerance %.3g)\n", md.name, dp, tol_p);
        CHECK(ran && dp <= tol_p, "rule, %s: the prompt's logits differ by %.3g > %.3g", md.name, dp, tol_p);
        const double ub = pl.empty() ? 0 : atof(pl.c_str() + strlen("the prompt of 600 tokens in ubatches of "));
        CHECK(ub == 768, "rule, %s: the prompt in one ubatch of 768 (%.0f)", md.name, ub);
        const size_t pu = al.find("the memory's ubatch part ");
        const size_t pt = al.find(" MiB (up to ", pu == std::string::npos ? 0 : pu);
        const double takes = pt == std::string::npos ? 0 : atof(al.c_str() + pt + strlen(" MiB (up to "));
        const double b = al.empty() ? -1 : atof(al.c_str() + strlen("a batch of 600 tokens starts with the budget at "));
        CHECK(pu != std::string::npos && takes >= ub, "rule, %s: the memory takes the ubatch (%.0f tokens, the ubatch %.0f)",
            md.name, takes, ub);
        CHECK(b >= 0, "rule, %s: the batch starts with the budget at zero or above (%.0f)", md.name, b);
        CHECK(log_text.find(" > size = ") == std::string::npos && log_text.find("failed to find a memory slot") == std::string::npos,
            "rule, %s: no slot beyond the memory", md.name);
        const int n_grown = count_of(log_text, "cells for an ubatch of ");
        const int n_back  = count_of(log_text, "cells, back to an ubatch of ");
        printf("rule, %s: the memory's part grown %d, back %d\n", md.name, n_grown, n_back);
        CHECK(n_grown == n_back, "rule, %s: a grown memory part goes back (%d grown, %d back)", md.name, n_grown, n_back);
        if (md.arch == ARCH_ISWA) {
            // the one model whose memory has such a part: it did grow (the rule is not idle here)
            CHECK(n_grown == 1, "rule, %s: the SWA part grew for the prompt's ubatch (%d)", md.name, n_grown);
        }

        // a tight budget: whatever the ubatch, the costs of the candidates name every part, the batch is admitted at zero or above
        set_env("LLAMA_ZONES_HEADROOM_MIB", "3");
        got.clear();
        log_text.clear();
        CHECK(run_rule(path, got), "rule, %s, tight: the run", md.name);
        const std::string tl = line_of(log_text, "the prompt of 600 tokens in ubatches of ");
        const std::string ta = line_of(log_text, "a batch of 600 tokens starts with the budget at ");
        printf("rule, %s, tight:\n  %s\n  %s\n", md.name, tl.c_str(), ta.c_str());
        CHECK(tl.find("the memory's ubatch part") != std::string::npos, "rule, %s, tight: the plan's line names the memory's part", md.name);
        const double bt = ta.empty() ? -1 : atof(ta.c_str() + strlen("a batch of 600 tokens starts with the budget at "));
        CHECK(bt >= 0, "rule, %s, tight: the batch starts with the budget at zero or above (%.0f)", md.name, bt);
        CHECK(log_text.find(" > size = ") == std::string::npos, "rule, %s, tight: no slot beyond the memory", md.name);
        set_env("LLAMA_ZONES_HEADROOM_MIB", nullptr);
        std::filesystem::remove(path);
    }
}

// the arena of a device pool (docs/DECISIONS.md 80, ggml_pool_arena): the blocks come from the reserved size only; one beyond it
// is refused (and recorded: the pool logs it), blocks freed in any order are reused, nothing overlaps
static void test_pool_arena() {
    ggml_pool_arena a;
    a.reset(1024*1024);
    size_t got = 0;
    const size_t o1 = a.alloc(300*1024, &got);
    CHECK(o1 == 0 && got == 300*1024, "arena: the first block at 0 (%zu, %zu)", o1, got);
    const size_t o2 = a.alloc(100, &got);
    CHECK(o2 == 300*1024 && got == 256, "arena: the second block after it, rounded to 256 (%zu, %zu)", o2, got);
    const size_t o3 = a.alloc(800*1024, &got);
    CHECK(o3 == ggml_pool_arena::npos, "arena: a block beyond the reserved size is refused");
    CHECK(a.over == 300*1024 + 256 + 800*1024, "arena: the refused block recorded (%zu)", a.over);
    CHECK(a.live == 300*1024 + 256, "arena: nothing allocated for the refused block (%zu live)", a.live);
    CHECK(a.release(o1), "arena: the first block freed");
    const size_t o4 = a.alloc(200*1024, &got);
    CHECK(o4 == 0, "arena: the freed room reused first (%zu)", o4);
    const size_t o5 = a.alloc(200*1024, &got);
    CHECK(o5 != ggml_pool_arena::npos && o5 >= 300*1024 + 256, "arena: a block that does not fit the gap goes after (%zu)", o5);
    CHECK(!a.release(12345), "arena: an unknown block is not freed");
    CHECK(a.release(o2) && a.release(o4) && a.release(o5) && a.live == 0 && a.blocks.empty(), "arena: all freed");
    CHECK(a.peak <= a.size, "arena: the peak within the size (%zu)", a.peak);
    // an op's pattern, many rounds: never more than the size, never overlapping
    for (int round = 0; round < 100; ++round) {
        std::vector<std::pair<size_t, size_t>> live;
        for (int i = 0; i < 6; ++i) {
            const size_t n = (size_t) ((round*7 + i*13) % 97 + 1)*1024;
            const size_t o = a.alloc(n, &got);
            if (o == ggml_pool_arena::npos) {
                continue;
            }
            for (const auto & [lo, ln] : live) {
                CHECK(o + got <= lo || lo + ln <= o, "arena: blocks overlap (%zu+%zu, %zu+%zu)", o, got, lo, ln);
            }
            CHECK(o + got <= a.size, "arena: a block beyond the size (%zu + %zu)", o, got);
            live.push_back({ o, got });
        }
        for (size_t i = 0; i < live.size(); ++i) {
            const size_t j = (i*5 + round) % live.size();
            if (live[j].second > 0) {
                CHECK(a.release(live[j].first), "arena: a live block freed");
                live[j].second = 0;
            }
        }
        for (const auto & [lo, ln] : live) {
            if (ln > 0) {
                a.release(lo);
            }
        }
    }
    CHECK(a.live == 0, "arena: nothing live after the rounds (%zu)", a.live);
    printf("arena: OK\n");
}

int main() {
    test_policy();
    test_pool_arena();

    const auto tmp  = std::filesystem::temp_directory_path();
    const std::string path = (tmp / "test-expert-cache.gguf").string();
    const std::string dir  = (tmp / "test-expert-cache-stats").string();
    std::filesystem::remove_all(dir);
    std::filesystem::create_directories(dir);
    if (!write_model(path)) {
        fprintf(stderr, "cannot write %s\n", path.c_str());
        return 1;
    }

    set_env("LLAMA_EXPERT_CACHE_GRAN_KIB", "4"); // the 2 MiB device unit is larger than this model's experts
    llama_log_set(log_cb, nullptr);
    llama_backend_init();

    // the CPU playing the device: the host copies of the dual buffer in the CPU buffer
    const std::string path_deep = (tmp / "test-expert-cache-deep.gguf").string();
    const int n_layer_deep = 6;
    if (!write_model(path_deep, n_layer_deep)) {
        fprintf(stderr, "cannot write %s\n", path_deep.c_str());
        return 1;
    }

    // TEST_EXPERT_CACHE_ONLY=ubatch: the prompt ubatch part only (a test aid)
    if (getenv("TEST_EXPERT_CACHE_ONLY") && strcmp(getenv("TEST_EXPERT_CACHE_ONLY"), "ubatch") == 0) {
        test_prompt_ubatch(path_deep);
        test_ubatch_rule(dir);
        llama_backend_free();
        return n_fail > 0 ? 1 : 0;
    }
    if (getenv("TEST_EXPERT_CACHE_ONLY") && strcmp(getenv("TEST_EXPERT_CACHE_ONLY"), "bg") == 0) {
        test_bg_upload(path_deep);
        llama_backend_free();
        return n_fail > 0 ? 1 : 0;
    }
    if (getenv("TEST_EXPERT_CACHE_ONLY") && strcmp(getenv("TEST_EXPERT_CACHE_ONLY"), "rule") == 0) {
        test_ubatch_rule(dir);
        llama_backend_free();
        return n_fail > 0 ? 1 : 0;
    }
    set_env("LLAMA_TEST_DUAL_CPU_HOST", "1");
    test_mixed(path, dir, false);
    test_stage(path_deep, false, n_layer_deep);
    set_env("LLAMA_TEST_DUAL_CPU_HOST", nullptr);

    bool has_gpu = false;
    for (size_t i = 0; i < ggml_backend_dev_count(); i++) {
        const auto t = ggml_backend_dev_type(ggml_backend_dev_get(i));
        has_gpu = has_gpu || t == GGML_BACKEND_DEVICE_TYPE_GPU || t == GGML_BACKEND_DEVICE_TYPE_IGPU;
    }
    if (has_gpu) {
        test_mixed(path, dir, true);
        test_stage(path_deep, true, n_layer_deep);
        test_prompt_ubatch(path_deep);
        test_ubatch_rule(dir);
        test_bg_upload(path_deep);
    } else {
        printf("no GPU in this build: the GPU part is skipped\n");
    }

    llama_backend_free();
    std::filesystem::remove(path);
    std::filesystem::remove(path_deep);
    std::filesystem::remove_all(dir);

    if (n_fail > 0) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }
    printf("test-expert-cache: OK\n");
    return 0;
}
