#pragma once

// The pure parts of the expert cache (docs/DECISIONS.md 72): the decaying counters, the choice of the swaps, the split of a
// device budget among the layers, and the statistics file. No device, no model: tests/test-expert-cache.cpp runs them.

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <queue>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace llama_ec {

// the end of a window: every counter decays, then the window's selections add
inline void decay_add(std::vector<double> & c, std::vector<uint32_t> & win, float decay) {
    for (size_t e = 0; e < c.size(); ++e) {
        c[e] = c[e]*decay + (e < win.size() ? win[e] : 0);
    }
    std::fill(win.begin(), win.end(), 0);
}

// the experts of a layer from the best to the worst: the counter, then the cached ones first, then the lower id
inline std::vector<int> rank(const std::vector<double> & c, const std::vector<bool> & cached) {
    std::vector<int> o(c.size());
    for (size_t e = 0; e < c.size(); ++e) {
        o[e] = (int) e;
    }
    std::sort(o.begin(), o.end(), [&](int a, int b) {
        if (c[a] != c[b]) {
            return c[a] > c[b];
        }
        if (cached[a] != cached[b]) {
            return (bool) cached[a];
        }
        return a < b;
    });
    return o;
}

// the swaps of a layer for the next window: the best experts not cached against the worst cached ones, at most max_swaps,
// each only if its counter is higher by at least `margin` selections (no churn on ties); pairs of (out, in)
inline std::vector<std::pair<int, int>> choose_swaps(const std::vector<double> & c, const std::vector<bool> & cached,
        uint32_t max_swaps, double margin = 1.0) {
    std::vector<int> in, out;
    for (size_t e = 0; e < c.size(); ++e) {
        (cached[e] ? in : out).push_back((int) e);
    }
    // the worst cached first, the best not cached first
    std::sort(in.begin(), in.end(), [&](int a, int b) { return c[a] < c[b] || (c[a] == c[b] && a > b); });
    std::sort(out.begin(), out.end(), [&](int a, int b) { return c[a] > c[b] || (c[a] == c[b] && a < b); });
    std::vector<std::pair<int, int>> res;
    for (size_t i = 0; i < in.size() && i < out.size() && res.size() < max_swaps; ++i) {
        if (c[out[i]] < c[in[i]] + margin) {
            break;
        }
        res.emplace_back(in[i], out[i]);
    }
    return res;
}

// the slots of every layer for a device budget: the best experts over all layers by counter per byte (the counters of a
// layer in rank order: vals[il]), as long as bytes(il, k) of all layers stays within the target; on ties the layers with
// fewer slots first, so a cache without statistics is even. Layers with no values get 0.
inline std::vector<int> allocate(const std::vector<std::vector<double>> & vals, const std::vector<size_t> & expert_bytes,
        const std::function<size_t(int il, int k)> & bytes, size_t target) {
    const int n = (int) vals.size();
    std::vector<int> k(n, 0);
    struct cand { double v; int k; int il; };
    auto worse = [](const cand & a, const cand & b) {
        if (a.v != b.v) { return a.v < b.v; }
        if (a.k != b.k) { return a.k > b.k; }
        return a.il > b.il;
    };
    std::priority_queue<cand, std::vector<cand>, decltype(worse)> pq(worse);
    auto push = [&](int il) {
        if (k[il] < (int) vals[il].size()) {
            pq.push({ vals[il][k[il]] / (double) std::max<size_t>(1, expert_bytes[il]), k[il], il });
        }
    };
    for (int il = 0; il < n; ++il) {
        push(il);
    }
    size_t used = 0;
    while (!pq.empty()) {
        const cand c = pq.top();
        pq.pop();
        const size_t add = bytes(c.il, k[c.il] + 1) - bytes(c.il, k[c.il]);
        if (used + add > target) {
            continue; // this layer's next slot does not fit, another layer's smaller one may
        }
        used += add;
        k[c.il]++;
        push(c.il);
    }
    return k;
}

// statistics file (text): "llama-expert-stats 1", "windows W layers L experts E", then "L <il> <counter> ..." per layer
inline std::string stats_write(uint64_t windows, int n_layer, int n_expert, const std::map<int, std::vector<double>> & layers) {
    std::string r = "llama-expert-stats 1\nwindows " + std::to_string(windows) + " layers " + std::to_string(n_layer) +
        " experts " + std::to_string(n_expert) + "\n";
    char buf[32];
    for (const auto & [il, c] : layers) {
        r += "L " + std::to_string(il);
        for (double v : c) {
            snprintf(buf, sizeof(buf), " %.6g", v);
            r += buf;
        }
        r += "\n";
    }
    return r;
}

// false if the text is not a statistics file of a model with these layers and experts (every counter finite, >= 0)
inline bool stats_read(const std::string & text, int n_layer, int n_expert, uint64_t & windows,
        std::map<int, std::vector<double>> & layers) {
    std::istringstream in(text);
    std::string magic, w, l, e;
    int ver = 0, nl = 0, ne = 0;
    unsigned long long nw = 0;
    if (!(in >> magic >> ver) || magic != "llama-expert-stats" || ver != 1 ||
        !(in >> w >> nw >> l >> nl >> e >> ne) || w != "windows" || l != "layers" || e != "experts" || nl != n_layer || ne != n_expert) {
        return false;
    }
    std::map<int, std::vector<double>> res;
    std::string tag;
    while (in >> tag) {
        int il = -1;
        if (tag != "L" || !(in >> il) || il < 0 || il >= n_layer || res.count(il)) {
            return false;
        }
        std::vector<double> c(n_expert);
        for (int i = 0; i < n_expert; ++i) {
            if (!(in >> c[i]) || !std::isfinite(c[i]) || c[i] < 0) {
                return false;
            }
        }
        res[il] = std::move(c);
    }
    if (res.empty()) {
        return false;
    }
    windows = nw;
    layers  = std::move(res);
    return true;
}

} // namespace llama_ec
