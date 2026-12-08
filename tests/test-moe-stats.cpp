// dual-buffer fork: the MoE expert usage counters and their log lines (src/llama-moe-stats.h, DECISIONS.md 68)

#include "../src/llama-moe-stats.h"

#include <cmath>
#include <cstdio>
#include <string>

static int n_fail = 0;

static void check(bool ok, const char * what) {
    if (!ok) {
        fprintf(stderr, "FAIL: %s\n", what);
        n_fail++;
    }
}

static void check_eq(const std::string & got, const std::string & want, const char * what) {
    if (got != want) {
        fprintf(stderr, "FAIL: %s: got '%s', want '%s'\n", what, got.c_str(), want.c_str());
        n_fail++;
    }
}

static bool near(double a, double b) {
    return std::fabs(a - b) < 1e-9;
}

int main() {
    // 10 experts: the most used one has 50 of 100 selections, the next two 20 and 10, the rest 20 in all
    const std::vector<uint64_t> skew = { 2, 20, 2, 50, 3, 10, 3, 4, 3, 3 };
    check(near(llama_moe_top_share(skew, 0.1), 0.50), "top 10% (1 expert)");
    check(near(llama_moe_top_share(skew, 0.2), 0.70), "top 20% (2 experts)");
    check(near(llama_moe_top_share(skew, 0.3), 0.80), "top 30% (3 experts)");
    check(near(llama_moe_top_share(std::vector<uint64_t>(10, 7), 0.3), 0.30), "uniform: the share is the part");
    check(near(llama_moe_top_share(std::vector<uint64_t>(10, 0), 0.3), 0.0), "no selections");
    // 32 experts (gpt-oss): 10% is 3 experts, at least one always
    std::vector<uint64_t> g(32, 1);
    g[5] = 29;
    check(near(llama_moe_top_share(g, 0.1), 31.0 / 60.0), "32 experts: top 10% is 3 experts");
    check(near(llama_moe_top_share({ 4, 1 }, 0.1), 0.8), "two experts: at least one");
    check(llama_moe_used(skew) == 10 && llama_moe_used({ 0, 3, 0 }) == 1, "used experts");

    // the top set (ties to the lower id) and the hit share of another request on it
    const std::vector<int> top = llama_moe_top_set(skew, 0.3);
    check(top.size() == 3 && top[0] == 1 && top[1] == 3 && top[2] == 5, "top set");
    check(near(llama_moe_hit_share({ 1, 1, 1, 1, 1, 1, 1, 1, 1, 1 }, skew, 0.3), 0.3), "hit share: uniform request");
    check(near(llama_moe_hit_share({ 0, 5, 0, 5, 0, 0, 0, 0, 0, 0 }, skew, 0.2), 1.0), "hit share: all on the hot set");

    // counters: two layers, the second without a router (a dense layer), 4 experts
    llama_moe_counts c;
    c.resize(2, 4);
    c.sel[0] = { 6, 1, 0, 1 };
    c.tokens[0] = 4; // 4 tokens, 2 experts each
    check(c.max_tokens() == 4, "tokens");
    check_eq(llama_moe_layer_line(0, c), "layer 0: 4 tokens, 3/4 experts used, top 10/20/30%: 75.0/75.0/75.0% | 6 1 0 1", "layer line");
    check_eq(llama_moe_summary_line(c, nullptr),
        "4 tokens, 1 MoE layers, 4 experts each; the share of the selections on the most used 10/20/30% of the experts of a layer: "
        "mean 75.0/75.0/75.0%, lowest 75.0/75.0/75.0%, highest 75.0/75.0/75.0%", "summary");

    llama_moe_counts run;
    run.resize(2, 4);
    run.sel[0] = { 0, 9, 0, 1 };
    run.tokens[0] = 5;
    check_eq(llama_moe_summary_line(c, &run),
        "4 tokens, 1 MoE layers, 4 experts each; the share of the selections on the most used 10/20/30% of the experts of a layer: "
        "mean 75.0/75.0/75.0%, lowest 75.0/75.0/75.0%, highest 75.0/75.0/75.0%; on the top 10/20/30% of the run before it: 12.5/12.5/12.5%",
        "summary with the run before");

    // a prompt: the last layer ran for the output token only, it stays out of the summary
    llama_moe_counts pp;
    pp.resize(3, 4);
    pp.sel[0] = { 6, 1, 0, 1 };
    pp.tokens[0] = 4;
    pp.sel[1] = { 6, 1, 0, 1 };
    pp.tokens[1] = 4;
    pp.sel[2] = { 0, 1, 1, 0 };
    pp.tokens[2] = 1;
    check_eq(llama_moe_summary_line(pp, nullptr),
        "4 tokens, 2 MoE layers, 4 experts each; the share of the selections on the most used 10/20/30% of the experts of a layer: "
        "mean 75.0/75.0/75.0%, lowest 75.0/75.0/75.0%, highest 75.0/75.0/75.0%; left out: 1 layer(s) with fewer tokens (the output tokens only)",
        "summary without the output-only layer");

    run.add(c);
    check(run.sel[0][0] == 6 && run.sel[0][1] == 10 && run.tokens[0] == 9, "add");
    c.clear();
    check(c.max_tokens() == 0 && c.sel[0][0] == 0, "clear");
    check_eq(llama_moe_summary_line(c, nullptr), "no MoE layer ran", "nothing ran");

    if (n_fail == 0) {
        printf("test-moe-stats: OK\n");
    }
    return n_fail == 0 ? 0 : 1;
}
