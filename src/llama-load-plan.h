#pragma once

// dual-buffer fork (docs/DECISIONS.md 69): the plan of the single-read load. A weight can have several instances (the dual-buffer
// original-format copy, the repacked twin, the GPU copy, the flex host copy, the park copy), all with the same name and the same
// bytes in the file. Every weight is read from the file once: into a host instance in the original format if it has one (the
// pinned copy, a CPU twin), else into a read buffer; its other instances are made from that memory (a copy, the repack, an
// upload). Header-only, so the plan can be tested without a model.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <map>
#include <string>
#include <tuple>
#include <vector>

enum llama_load_kind {
    LLAMA_LOAD_HOST = 0, // a host buffer in the original format: the file is read into it, or it is copied from memory
    LLAMA_LOAD_CPU  = 1, // a CPU buffer that is not host-readable (repack): set from memory on a worker thread
    LLAMA_LOAD_GPU  = 2, // a device buffer: uploaded from memory, or streamed from the file
};

struct llama_load_inst {
    std::string     name;
    int             type   = 0;  // ggml type
    size_t          nbytes = 0;
    llama_load_kind kind   = LLAMA_LOAD_HOST;
    int             rank   = 0;  // host instances: the order their buffers are ready in (allocated in the background)
    int             file   = 0;  // file index and data offset of the weight
    size_t          offs   = 0;
    bool            stream = false; // a GPU instance with async uploads: alone, it is streamed from the file in chunks
};

struct llama_load_group {
    int              src    = -1;    // the host instance the file is read into, -1: a read buffer
    std::vector<int> deps;           // the instances made from memory (from src, or from the read buffer)
    bool             stream = false; // a single streamed GPU instance: no read buffer, chunks through the upload buffers
    bool             again  = false; // the name was read already with another type or size: this read is a second one
};

// groups the instances by weight (name, type, size): one file read per group
inline std::vector<llama_load_group> llama_load_plan_make(const std::vector<llama_load_inst> & in) {
    std::vector<llama_load_group> groups;
    std::map<std::tuple<std::string, int, size_t>, size_t> by_key;
    std::map<std::string, int> n_keys; // groups per name
    for (size_t i = 0; i < in.size(); ++i) {
        const auto key = std::make_tuple(in[i].name, in[i].type, in[i].nbytes);
        auto it = by_key.find(key);
        if (it == by_key.end()) {
            it = by_key.emplace(key, groups.size()).first;
            groups.emplace_back();
            groups.back().again = n_keys[in[i].name]++ > 0;
        }
        groups[it->second].deps.push_back((int) i);
    }
    for (auto & g : groups) {
        // the source: the host instance that is ready first (the lowest rank, then the first one)
        int src = -1;
        for (int i : g.deps) {
            if (in[i].kind == LLAMA_LOAD_HOST && (src < 0 || in[i].rank < in[src].rank)) {
                src = i;
            }
        }
        if (src >= 0) {
            g.src = src;
            g.deps.erase(std::find(g.deps.begin(), g.deps.end(), src));
        } else if (g.deps.size() == 1 && in[g.deps[0]].kind == LLAMA_LOAD_GPU && in[g.deps[0]].stream) {
            g.stream = true;
        }
    }
    return groups;
}

// the execution order: first the groups without a host instance (biggest first: the read buffer is largest while the fewest
// weights are in), then the host sources by the rank of their buffer and their place in the file
inline std::vector<size_t> llama_load_plan_order(const std::vector<llama_load_inst> & in, const std::vector<llama_load_group> & groups) {
    std::vector<size_t> order(groups.size());
    for (size_t i = 0; i < order.size(); ++i) {
        order[i] = i;
    }
    auto first = [&](const llama_load_group & g) -> const llama_load_inst & { return in[g.src >= 0 ? g.src : g.deps[0]]; };
    std::stable_sort(order.begin(), order.end(), [&](size_t a, size_t b) {
        const auto & ga = groups[a];
        const auto & gb = groups[b];
        if ((ga.src >= 0) != (gb.src >= 0)) {
            return ga.src < 0;
        }
        const auto & ia = first(ga);
        const auto & ib = first(gb);
        if (ga.src < 0) {
            return ia.nbytes > ib.nbytes;
        }
        return std::make_tuple(ia.rank, ia.file, ia.offs) < std::make_tuple(ib.rank, ib.file, ib.offs);
    });
    return order;
}

struct llama_load_plan_stats {
    size_t n_read     = 0; // file reads (one per group)
    size_t bytes_read = 0;
    size_t n_mem      = 0; // instances made from memory
    size_t bytes_mem  = 0;
    size_t n_mem_buf  = 0; // of them: from a read buffer (no host instance in the original format)
    size_t bytes_mem_buf = 0;
    size_t n_again    = 0; // second reads of a name (another type or size)
    size_t bytes_again = 0;
};

inline llama_load_plan_stats llama_load_plan_count(const std::vector<llama_load_inst> & in, const std::vector<llama_load_group> & groups) {
    llama_load_plan_stats s;
    for (const auto & g : groups) {
        const size_t n = in[g.src >= 0 ? g.src : g.deps[0]].nbytes;
        s.n_read++;
        s.bytes_read += n;
        if (g.again) {
            s.n_again++;
            s.bytes_again += n;
        }
        // without a source the first instance takes the read, the others are made from the read buffer
        const size_t n_mem = g.src >= 0 ? g.deps.size() : g.deps.size() - 1;
        s.n_mem     += n_mem;
        s.bytes_mem += n_mem * n;
        if (g.src < 0) {
            s.n_mem_buf     += n_mem;
            s.bytes_mem_buf += n_mem * n;
        }
    }
    return s;
}
