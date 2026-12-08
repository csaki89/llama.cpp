#pragma once

// dual-buffer fork: the MoE expert usage counters (LLAMA_MOE_STATS=1, logging only, docs/DECISIONS.md 68): how many times the
// router of each layer selects each expert, apart for prompt processing and generation; header only, so the unit test
// (tests/test-moe-stats.cpp) needs no exported symbols

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>

struct llama_moe_counts {
    // [layer][expert], and the tokens routed per layer
    std::vector<std::vector<uint64_t>> sel;
    std::vector<uint64_t>              tokens;

    void resize(int n_layer, int n_expert) {
        sel.assign(n_layer, std::vector<uint64_t>(n_expert, 0));
        tokens.assign(n_layer, 0);
    }

    void clear() {
        for (auto & l : sel) {
            std::fill(l.begin(), l.end(), 0);
        }
        std::fill(tokens.begin(), tokens.end(), 0);
    }

    uint64_t max_tokens() const {
        uint64_t m = 0;
        for (uint64_t t : tokens) {
            m = std::max(m, t);
        }
        return m;
    }

    void add(const llama_moe_counts & o) {
        for (size_t il = 0; il < sel.size() && il < o.sel.size(); il++) {
            for (size_t e = 0; e < sel[il].size() && e < o.sel[il].size(); e++) {
                sel[il][e] += o.sel[il][e];
            }
            tokens[il] += o.tokens[il];
        }
    }
};

// the share of the selections that falls on the most used frac part of the experts (at least one expert); 0 without selections
inline double llama_moe_top_share(const std::vector<uint64_t> & counts, double frac) {
    std::vector<uint64_t> c(counts);
    std::sort(c.begin(), c.end(), [](uint64_t a, uint64_t b) { return a > b; });
    uint64_t total = 0;
    for (uint64_t v : c) {
        total += v;
    }
    if (total == 0 || c.empty()) {
        return 0.0;
    }
    size_t k = (size_t) (frac * (double) c.size() + 0.5);
    k = std::max<size_t>(1, std::min(k, c.size()));
    uint64_t top = 0;
    for (size_t i = 0; i < k; i++) {
        top += c[i];
    }
    return (double) top / (double) total;
}

// the experts with any selection
inline int llama_moe_used(const std::vector<uint64_t> & counts) {
    int n = 0;
    for (uint64_t v : counts) {
        n += v > 0;
    }
    return n;
}

// the most used frac part of the experts (the ids, ties to the lower id)
inline std::vector<int> llama_moe_top_set(const std::vector<uint64_t> & counts, double frac) {
    std::vector<int> ids(counts.size());
    for (size_t i = 0; i < ids.size(); i++) {
        ids[i] = (int) i;
    }
    std::stable_sort(ids.begin(), ids.end(), [&](int a, int b) { return counts[a] > counts[b]; });
    size_t k = (size_t) (frac * (double) counts.size() + 0.5);
    k = std::max<size_t>(1, std::min(k, counts.size()));
    ids.resize(k);
    std::sort(ids.begin(), ids.end());
    return ids;
}

// the share of a's selections that falls on the top frac set of b: how well a hot set chosen from b (the run so far) would
// have served a (this request); 0 without selections in a
inline double llama_moe_hit_share(const std::vector<uint64_t> & a, const std::vector<uint64_t> & b, double frac) {
    uint64_t total = 0;
    for (uint64_t v : a) {
        total += v;
    }
    if (total == 0) {
        return 0.0;
    }
    uint64_t hit = 0;
    for (int e : llama_moe_top_set(b, frac)) {
        if ((size_t) e < a.size()) {
            hit += a[e];
        }
    }
    return (double) hit / (double) total;
}

inline std::string llama_moe_fmt(const char * fmt, double a, double b, double c) {
    char buf[128];
    snprintf(buf, sizeof(buf), fmt, a, b, c);
    return buf;
}

// the per layer line: "layer 12: 300 tokens, 120/128 experts used, top 10/20/30%: 31.0/48.2/61.5% | 5 0 17 ..." (the counts
// in expert order)
inline std::string llama_moe_layer_line(int il, const llama_moe_counts & c) {
    const auto & s = c.sel[il];
    std::string line = "layer " + std::to_string(il) + ": " + std::to_string(c.tokens[il]) + " tokens, " +
        std::to_string(llama_moe_used(s)) + "/" + std::to_string(s.size()) + " experts used, top 10/20/30%: " +
        llama_moe_fmt("%.1f/%.1f/%.1f%%", 100.0 * llama_moe_top_share(s, 0.1), 100.0 * llama_moe_top_share(s, 0.2),
            100.0 * llama_moe_top_share(s, 0.3)) + " |";
    for (uint64_t v : s) {
        line += " " + std::to_string(v);
    }
    return line;
}

// the summary over the MoE layers that ran for every token (the last layer of a prompt runs for its output tokens only, it is
// left out and counted): the mean, the lowest and the highest top 10/20/30% share; with a run
// (the counts before this request, or nullptr) also the mean share of this request on the top 10/20/30% set of the run
inline std::string llama_moe_summary_line(const llama_moe_counts & c, const llama_moe_counts * run) {
    const double fr[3] = { 0.1, 0.2, 0.3 };
    double sum[3] = { 0, 0, 0 }, lo[3] = { 1, 1, 1 }, hi[3] = { 0, 0, 0 }, hit[3] = { 0, 0, 0 };
    int n = 0, n_run = 0, n_short = 0;
    const uint64_t n_tok = c.max_tokens();
    for (size_t il = 0; il < c.sel.size(); il++) {
        if (c.tokens[il] == 0) {
            continue;
        }
        if (c.tokens[il] < n_tok) {
            n_short++;
            continue;
        }
        n++;
        for (int i = 0; i < 3; i++) {
            const double s = llama_moe_top_share(c.sel[il], fr[i]);
            sum[i] += s;
            lo[i] = std::min(lo[i], s);
            hi[i] = std::max(hi[i], s);
        }
        if (run && il < run->sel.size() && run->tokens[il] > 0) {
            n_run++;
            for (int i = 0; i < 3; i++) {
                hit[i] += llama_moe_hit_share(c.sel[il], run->sel[il], fr[i]);
            }
        }
    }
    if (n == 0) {
        return "no MoE layer ran";
    }
    std::string line = std::to_string(n_tok) + " tokens, " + std::to_string(n) + " MoE layers, " +
        std::to_string(c.sel[0].size()) + " experts each; the share of the selections on the most used 10/20/30% of the experts of a layer: mean " +
        llama_moe_fmt("%.1f/%.1f/%.1f%%", 100.0 * sum[0] / n, 100.0 * sum[1] / n, 100.0 * sum[2] / n) + ", lowest " +
        llama_moe_fmt("%.1f/%.1f/%.1f%%", 100.0 * lo[0], 100.0 * lo[1], 100.0 * lo[2]) + ", highest " +
        llama_moe_fmt("%.1f/%.1f/%.1f%%", 100.0 * hi[0], 100.0 * hi[1], 100.0 * hi[2]);
    if (n_run > 0) {
        line += "; on the top 10/20/30% of the run before it: " +
            llama_moe_fmt("%.1f/%.1f/%.1f%%", 100.0 * hit[0] / n_run, 100.0 * hit[1] / n_run, 100.0 * hit[2] / n_run);
    }
    if (n_short > 0) {
        line += "; left out: " + std::to_string(n_short) + " layer(s) with fewer tokens (the output tokens only)";
    }
    return line;
}
