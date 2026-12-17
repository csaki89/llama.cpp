// dual-buffer fork, the MoE expert trace (LLAMA_MOE_TRACE=<file>, docs/DECISIONS.md 70):
//   - the line builders of src/llama-moe-trace.h give the documented lines (exact strings);
//   - a small llama-type MoE model (2 layers, 8 experts, 2 per token) is written to a temporary gguf and run on the CPU with the
//     trace: a placement line after the load, one line per phase of a request, the counts of every layer add up to the routed
//     tokens times the experts per token, a report without tokens writes nothing, a second request starts from zero;
//   - the generation windows (LLAMA_MOE_TRACE_WINDOW: the default 32, 2, and 0 for none): per request numbered from 0, the
//     last one cut short to its real token count, linked as the phase lines, and per layer and expert they add up to the
//     generation phase line;
//   - the logits are the same with and without the trace (with each window size), and without LLAMA_MOE_TRACE no file is
//     written.

#include "ggml.h"
#include "gguf.h"
#include "llama.h"
#include "../src/llama-moe-trace.h"

#include <nlohmann/json.hpp>

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

using json = nlohmann::json;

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

static const int n_embd = 128, n_ff = 128, n_head = 4, n_layer = 2, n_vocab = 64, n_expert = 8, n_expert_used = 2;

static float test_val(uint32_t & s) {
    s = s * 1664525u + 1013904223u;
    return ((float) ((s >> 8) & 0xffff) / 65535.0f - 0.5f) * 0.5f;
}

static bool write_model(const std::string & path) {
    gguf_context * g = gguf_init_empty();
    gguf_set_val_str(g, "general.architecture", "llama");
    gguf_set_val_str(g, "general.name", "moe \"trace\" test");
    gguf_set_val_u32(g, "llama.context_length", 256);
    gguf_set_val_u32(g, "llama.embedding_length", n_embd);
    gguf_set_val_u32(g, "llama.feed_forward_length", n_ff);
    gguf_set_val_u32(g, "llama.block_count", n_layer);
    gguf_set_val_u32(g, "llama.attention.head_count", n_head);
    gguf_set_val_u32(g, "llama.attention.head_count_kv", n_head);
    gguf_set_val_u32(g, "llama.expert_count", n_expert);
    gguf_set_val_u32(g, "llama.expert_used_count", n_expert_used);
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
        int64_t     ne0, ne1, ne2;
    };
    std::vector<spec> specs = {
        { "token_embd.weight",  GGML_TYPE_Q8_0, n_embd, n_vocab, 1 },
        { "output_norm.weight", GGML_TYPE_F32,  n_embd, 1,       1 },
        { "output.weight",      GGML_TYPE_Q8_0, n_embd, n_vocab, 1 },
    };
    for (int il = 0; il < n_layer; ++il) {
        const std::string p = "blk." + std::to_string(il) + ".";
        specs.push_back({ p + "attn_norm.weight",     GGML_TYPE_F32,  n_embd, 1,      1 });
        specs.push_back({ p + "attn_q.weight",        GGML_TYPE_Q8_0, n_embd, n_embd, 1 });
        specs.push_back({ p + "attn_k.weight",        GGML_TYPE_Q8_0, n_embd, n_embd, 1 });
        specs.push_back({ p + "attn_v.weight",        GGML_TYPE_Q8_0, n_embd, n_embd, 1 });
        specs.push_back({ p + "attn_output.weight",   GGML_TYPE_Q8_0, n_embd, n_embd, 1 });
        specs.push_back({ p + "ffn_norm.weight",      GGML_TYPE_F32,  n_embd, 1,      1 });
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
    uint32_t seed = 7;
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

// one request: a prompt of n_prompt tokens (logits for the last one), then n_gen single-token decodes; the logits of every
// decode appended to out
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

// two requests (slot 0, tasks 1 and 2) on a model loaded with the dual-buffer copies in the CPU buffer (the host copies of
// the experts show in the placement); the logits of both
static bool run(const std::string & path, std::vector<float> & logits) {
    llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers    = 0;
    mp.use_extra_bufts = true;
    mp.dual_buffer     = true;
    mp.load_mode       = LLAMA_LOAD_MODE_NONE; // no mmap, as the Ollama runner loads
    llama_model * model = llama_model_load_from_file(path.c_str(), mp);
    if (!model) {
        return false;
    }
    llama_context_params cp = llama_context_default_params();
    cp.n_ctx     = 128;
    cp.n_batch   = 64;
    cp.n_ubatch  = 64;
    cp.n_threads = 2;
    llama_context * ctx = llama_init_from_model(model, cp);
    bool ok = ctx != nullptr;
    ok = ok && run_request(ctx, 9, 3, 0, logits);
    if (ok) {
        llama_moe_trace_report(ctx, 0, 1);
        llama_moe_trace_report(ctx, 0, 1); // nothing since the last one: no line
    }
    ok = ok && run_request(ctx, 5, 2, 12, logits);
    if (ok) {
        llama_moe_trace_report(ctx, 0, 2);
    }
    llama_free(ctx);
    llama_model_free(model);
    return ok;
}

static void test_lines() {
    llama_moe_trace_ids ids;
    ids.t_ms = 1000;
    ids.pid  = 42;
    ids.ctx  = 1;
    const std::set<uint64_t> pl = { 1, 2 };
    const std::string got = llama_moe_trace_phase_line(ids, "00000000000000ab", 0, 7, "prompt", pl, { 0, 3 }, { 4, 1 },
        { 2, 2 }, { { 3, 1, 4, 0 }, { 0, 2, 0, 0 } });
    const std::string want = "{\"type\":\"phase\",\"v\":1,\"t\":1000,\"pid\":42,\"ctx\":1,\"model\":\"00000000000000ab\",\"slot\":0,"
        "\"task\":7,\"phase\":\"prompt\",\"tokens\":4,\"placements\":[1,2],\"layers\":[0,3],\"layer_tokens\":[4,1],\"n_used\":[2,2],"
        "\"sel\":[[3,1,4,0],[0,2,0,0]]}\n";
    CHECK(got == want, "phase line:\n got  %s want %s", got.c_str(), want.c_str());

    llama_moe_trace_placement p;
    p.model.name   = "a\"b";
    p.model.arch   = "llama";
    p.model.desc   = "d";
    p.model.params = 10;
    p.model.bytes  = 20;
    p.model.make_id();
    CHECK(p.model.id.size() == 16, "the model id is 16 hex digits: %s", p.model.id.c_str());
    p.n_layer = 1;
    p.n_expert = 4;
    p.n_expert_used = 2;
    p.other.add("CPU", false, 100);
    p.layers.resize(1);
    auto & l = p.layers[0];
    l.moe = true;
    l.n_used = 2;
    l.n_expert = 4;
    l.exps.add("ROCm0", true, 400);
    l.exps.add("CPU_REPACK", false, 400);
    l.rest.add("ROCm0", true, 50);
    l.host_copy.insert("ROCm_Host");
    l.flex = "exps";
    const std::string line = llama_moe_trace_placement_line(ids, 3, "unpark", p.body());
    const std::string want_p = "{\"type\":\"placement\",\"v\":1,\"t\":1000,\"pid\":42,\"ctx\":1,\"seq\":3,\"reason\":\"unpark\","
        "\"parked\":false,\"model\":{\"id\":\"" + p.model.id + "\",\"name\":\"a\\\"b\",\"arch\":\"llama\",\"desc\":\"d\",\"params\":10,"
        "\"bytes\":20},\"n_layer\":1,\"n_expert\":4,\"n_expert_used\":2,\"moe_layers\":1,\"other\":{\"bytes\":100,\"on\":\"cpu\","
        "\"buft\":[\"CPU\"]},\"layers\":[{\"il\":0,\"moe\":true,\"n_used\":2,\"exps_on\":\"mixed\",\"exps_buft\":[\"CPU_REPACK\","
        "\"ROCm0\"],\"host_copy\":[\"ROCm_Host\"],\"flex\":\"exps\",\"n_expert\":4,\"expert_bytes\":200,\"exps_bytes\":800,"
        "\"rest_on\":\"gpu\",\"rest_buft\":[\"ROCm0\"],\"rest_bytes\":50}]}\n";
    CHECK(line == want_p, "placement line:\n got  %s want %s", line.c_str(), want_p.c_str());
    CHECK(json::parse(line).is_object() && json::parse(got).is_object(), "the lines are JSON");

    const std::string w = llama_moe_trace_window_line(ids, "00000000000000ab", 0, 7, 1, 32, 900, 950, { 2 }, { 0, 3 }, { 5, 5 },
        { 2, 2 }, { { 6, 4, 0, 0 }, { 0, 0, 9, 1 } });
    const std::string want_w = "{\"type\":\"window\",\"v\":1,\"t\":950,\"t0\":900,\"pid\":42,\"ctx\":1,\"model\":\"00000000000000ab\","
        "\"slot\":0,\"task\":7,\"phase\":\"generation\",\"window\":1,\"size\":32,\"tokens\":5,\"placements\":[2],\"layers\":[0,3],"
        "\"layer_tokens\":[5,5],\"n_used\":[2,2],\"sel\":[[6,4,0,0],[0,0,9,1]]}\n";
    CHECK(w == want_w, "window line:\n got  %s want %s", w.c_str(), want_w.c_str());
    CHECK(json::parse(w).is_object(), "the window line is JSON");
}

static std::vector<json> read_lines(const std::string & path) {
    std::vector<json> lines;
    std::ifstream f(path, std::ios::binary);
    std::string s;
    while (std::getline(f, s)) {
        try {
            lines.push_back(json::parse(s));
        } catch (const std::exception & e) {
            CHECK(false, "not JSON: %s (%s)", s.c_str(), e.what());
        }
    }
    return lines;
}

// per layer the counts add up to the routed tokens times the experts per token
static void check_sums(const json & r, const char * what) {
    CHECK(r["layers"] == json::array({ 0, 1 }), "%s: the MoE layers", what);
    for (size_t j = 0; j < r["layers"].size(); j++) {
        uint64_t sum = 0;
        for (uint64_t v : r["sel"][j]) {
            sum += v;
        }
        const uint64_t lt = r["layer_tokens"][j], k = r["n_used"][j];
        CHECK(r["sel"][j].size() == (size_t) n_expert && k == (uint64_t) n_expert_used, "%s, layer %zu: the shape", what, j);
        CHECK(sum == lt * k, "%s, layer %zu: %llu selections, want %llu tokens x %llu", what, j, (unsigned long long) sum,
            (unsigned long long) lt, (unsigned long long) k);
    }
}

// the lines of one traced run (two requests: 9 + 3 and 5 + 2 tokens) with the window size win (0: no window lines)
static void check_trace(const std::vector<json> & lines, int win) {
    std::vector<json> pls, phases, wins;
    for (const auto & j : lines) {
        (j["type"] == "placement" ? pls : j["type"] == "phase" ? phases : wins).push_back(j);
    }
    CHECK(lines.size() > 0 && lines[0]["type"] == "placement", "win %d: the first line is the placement", win);
    CHECK(pls.size() == 1 && phases.size() == 4, "win %d: %zu placement and %zu phase lines, want 1 and 4", win, pls.size(), phases.size());
    // the windows of a request: generation tokens 3 and 2, in windows of win tokens, the last one cut short
    const int gen[2] = { 3, 2 };
    std::vector<int> want_tok[2];
    for (int r = 0; r < 2 && win > 0; r++) {
        for (int left = gen[r]; left > 0; left -= win) {
            want_tok[r].push_back(std::min(left, win));
        }
    }
    CHECK(wins.size() == want_tok[0].size() + want_tok[1].size(), "win %d: %zu window lines, want %zu", win, wins.size(),
        want_tok[0].size() + want_tok[1].size());
    if (pls.size() != 1 || phases.size() != 4 || wins.size() != want_tok[0].size() + want_tok[1].size()) {
        return;
    }
    const json & p = pls[0];
    CHECK(p["reason"] == "load" && p["seq"] == 1 && p["v"] == 1, "win %d: the load placement", win);
    CHECK(p["model"]["name"] == "moe \"trace\" test" && p["model"]["arch"] == "llama" &&
          p["model"]["id"].get<std::string>().size() == 16, "the model");
    CHECK(p["n_layer"] == n_layer && p["n_expert"] == n_expert && p["n_expert_used"] == n_expert_used &&
          p["moe_layers"] == n_layer, "the counts of the placement");
    CHECK(p["layers"].size() == (size_t) n_layer, "a placement entry per layer");
    for (const auto & l : p["layers"]) {
        const uint64_t eb = l["exps_bytes"], one = l["expert_bytes"];
        const uint64_t want = 3 * ggml_row_size(GGML_TYPE_Q4_0, n_embd) * n_ff; // gate, up, down of one expert
        CHECK(l["moe"] == true && l["exps_on"] == "cpu" && l["flex"] == "none", "layer %d: the experts on the CPU", (int) l["il"]);
        CHECK(one == want && eb == want * n_expert, "layer %d: %llu bytes per expert, want %llu", (int) l["il"],
            (unsigned long long) one, (unsigned long long) want);
        CHECK(l["rest_bytes"].get<uint64_t>() > 0 && l["rest_on"] == "cpu", "layer %d: the rest", (int) l["il"]);
        if (l["exps_buft"] == json::array({ "CPU_REPACK" })) {
            // the CPU buffer (the test aid) in a CPU-only build, the device's host buffer in a GPU build
            CHECK(l["host_copy"].size() == 1, "layer %d: the dual-buffer copies of the repacked experts: %s",
                (int) l["il"], l["host_copy"].dump().c_str());
        }
    }
    CHECK(p["other"]["bytes"].get<uint64_t>() > 0, "the tensors outside the layers");

    const int    task[4]  = { 1, 1, 2, 2 };
    const char * phase[4] = { "prompt", "generation", "prompt", "generation" };
    const int    tok[4]   = { 9, 3, 5, 2 };
    for (int i = 0; i < 4; i++) {
        const json & r = phases[i];
        CHECK(r["task"] == task[i] && r["slot"] == 0 && r["phase"] == phase[i] && r["tokens"] == tok[i], "phase %d: %s", i,
            r.dump().c_str());
        CHECK(r["model"] == p["model"]["id"] && r["pid"] == p["pid"] && r["ctx"] == p["ctx"], "phase %d: the ids", i);
        CHECK(r["placements"] == json::array({ 1 }), "phase %d: under placement 1", i);
        check_sums(r, "phase");
        // every layer runs for every token, but the last one of a prompt for its output token only
        const bool prompt = i % 2 == 0;
        CHECK(r["layer_tokens"][0] == tok[i] && r["layer_tokens"][1] == (prompt ? 1 : tok[i]), "phase %d: the routed tokens %s",
            i, r["layer_tokens"].dump().c_str());
    }

    // the windows: per request in order from 0, the sizes as wanted, linked as the phase lines, and per layer and expert they
    // add up to the generation phase line
    size_t wi = 0;
    for (int r = 0; r < 2; r++) {
        const json & g = phases[2 * r + 1];
        std::vector<std::vector<uint64_t>> sum(2, std::vector<uint64_t>(n_expert, 0));
        uint64_t lt_sum[2] = { 0, 0 };
        for (size_t n = 0; n < want_tok[r].size(); n++, wi++) {
            const json & w = wins[wi];
            CHECK(w["task"] == task[2 * r] && w["slot"] == 0 && w["phase"] == "generation" && w["window"] == (int) n &&
                  w["size"] == win && w["tokens"] == want_tok[r][n], "window %zu of request %d: %s", n, r, w.dump().c_str());
            CHECK(w["model"] == g["model"] && w["pid"] == g["pid"] && w["ctx"] == g["ctx"] && w["placements"] == json::array({ 1 }),
                "window %zu of request %d: the ids", n, r);
            CHECK(w["t0"].get<int64_t>() <= w["t"].get<int64_t>() && w["t"].get<int64_t>() <= g["t"].get<int64_t>(),
                "window %zu of request %d: the times", n, r);
            check_sums(w, "window");
            for (int j = 0; j < 2; j++) {
                lt_sum[j] += w["layer_tokens"][j].get<uint64_t>();
                for (int e = 0; e < n_expert; e++) {
                    sum[j][e] += w["sel"][j][e].get<uint64_t>();
                }
            }
        }
        for (int j = 0; j < 2 && win > 0; j++) {
            CHECK(lt_sum[j] == g["layer_tokens"][j].get<uint64_t>(), "request %d, layer %d: the window tokens add up", r, j);
            CHECK(json(sum[j]) == g["sel"][j], "request %d, layer %d: the windows add up to the phase line: %s vs %s", r, j,
                json(sum[j]).dump().c_str(), g["sel"][j].dump().c_str());
        }
    }
}

int main() {
    test_lines();

    llama_backend_init();
    const auto tmp = std::filesystem::temp_directory_path();
    const std::string path  = (tmp / "test-moe-trace.gguf").string();
    const std::string trace = (tmp / "test-moe-trace.jsonl").string();
    if (!write_model(path)) {
        fprintf(stderr, "FAIL: cannot write %s\n", path.c_str());
        return 1;
    }
    std::filesystem::remove(trace);
    set_env("LLAMA_TEST_DUAL_CPU_HOST", "1");

    std::vector<float> ref;
    set_env("LLAMA_MOE_TRACE", nullptr);
    CHECK(run(path, ref), "the run without the trace failed");
    CHECK(!std::filesystem::exists(trace), "no trace file without LLAMA_MOE_TRACE");

    // the default window (32: one window per request, cut short), windows of 2 tokens (3 = 2 + 1, 2 = 2), and none
    size_t n_lines = 0;
    for (const char * win : { (const char *) nullptr, "2", "0" }) {
        std::filesystem::remove(trace);
        set_env("LLAMA_MOE_TRACE", trace.c_str());
        set_env("LLAMA_MOE_TRACE_WINDOW", win);
        std::vector<float> got;
        CHECK(run(path, got), "the run with the trace failed (window %s)", win ? win : "default");
        set_env("LLAMA_MOE_TRACE", nullptr);
        set_env("LLAMA_MOE_TRACE_WINDOW", nullptr);
        CHECK(ref == got, "the logits differ with the trace (window %s; %zu vs %zu values)", win ? win : "default", ref.size(),
            got.size());
        const std::vector<json> lines = read_lines(trace);
        check_trace(lines, win ? atoi(win) : 32);
        if (!win && lines.size() > 2) {
            printf("placement: %s\n", lines[0].dump().c_str());
            for (const auto & l : lines) {
                if (l["type"] != "placement") {
                    printf("%s: %s\n", l["type"].get<std::string>().c_str(), l.dump().c_str());
                    break;
                }
            }
        }
        n_lines += lines.size();
    }
    set_env("LLAMA_TEST_DUAL_CPU_HOST", nullptr);

    std::filesystem::remove(trace);
    std::filesystem::remove(path);
    llama_backend_free();

    if (n_fail > 0) {
        fprintf(stderr, "%d checks failed\n", n_fail);
        return 1;
    }
    printf("test-moe-trace: OK (%zu lines in 3 runs)\n", n_lines);
    return 0;
}
