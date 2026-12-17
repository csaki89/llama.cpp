#pragma once

// dual-buffer fork: the MoE expert trace (LLAMA_MOE_TRACE=<file>, measuring only, docs/DECISIONS.md 70): the raw counts of the
// router's choices, one JSON line per request and phase, and the placement of the expert weights, one JSON line after the
// load and after every change of it; for an analysis afterwards (is it worth keeping the hot experts on the GPU). Header only,
// so the unit test (tests/test-moe-trace.cpp) checks the lines without exported symbols.
//
// The lines (format version 1; every line one JSON object, appended, one write per line):
//   {"type":"placement","v":1,"t":<unix ms>,"pid":..,"ctx":..,"seq":<n>,"reason":"load|park|unpark|move|change|parked","parked":..,
//    "model":{"id":"<16 hex>","name":..,"arch":..,"desc":..,"params":..,"bytes":..},
//    "n_layer":..,"n_expert":..,"n_expert_used":..,"moe_layers":..,"other":{"bytes":..,"on":..,"buft":[..]},
//    "layers":[{"il":..,"moe":true,"n_used":..,"exps_on":"gpu|cpu|mixed|none","exps_buft":[..],"host_copy":[..],
//               "flex":"none|layer|exps","n_expert":..,"expert_bytes":..,"exps_bytes":..,
//               "rest_on":..,"rest_buft":[..],"rest_bytes":..}, ..]}
//   {"type":"phase","v":1,"t":..,"pid":..,"ctx":..,"model":"<id>","slot":..,"task":..,"phase":"prompt|generation",
//    "tokens":<n>,"placements":[<seq>..],"layers":[<il>..],"layer_tokens":[..],"n_used":[..],"sel":[[<count per expert>..]..]}
//   {"type":"window","v":1,"t":<ms, last ubatch>,"t0":<ms, first ubatch>,"pid":..,"ctx":..,"model":"<id>","slot":..,"task":..,
//    "phase":"generation","window":<n from 0>,"size":<LLAMA_MOE_TRACE_WINDOW>,"tokens":<n>,"placements":[..],"layers":[..],
//    "layer_tokens":[..],"n_used":[..],"sel":[[..]..]}  (the generation in windows of size tokens, the last one cut short;
//    written before the phase lines of the request; per layer the windows add up to the generation phase line)
// For every listed layer: sum(sel[i]) == layer_tokens[i] * n_used[i].

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <set>
#include <string>
#include <vector>

inline std::string llama_moe_json_str(const std::string & s) {
    std::string r = "\"";
    for (unsigned char c : s) {
        switch (c) {
            case '"':  r += "\\\""; break;
            case '\\': r += "\\\\"; break;
            case '\n': r += "\\n";  break;
            case '\r': r += "\\r";  break;
            case '\t': r += "\\t";  break;
            default:
                if (c < 0x20) {
                    char buf[8];
                    snprintf(buf, sizeof(buf), "\\u%04x", c);
                    r += buf;
                } else {
                    r += (char) c;
                }
        }
    }
    return r + "\"";
}

inline std::string llama_moe_json_strs(const std::vector<std::string> & v) {
    std::string r = "[";
    for (size_t i = 0; i < v.size(); i++) {
        r += (i ? "," : "") + llama_moe_json_str(v[i]);
    }
    return r + "]";
}

template <typename T> inline std::string llama_moe_json_nums(const std::vector<T> & v) {
    std::string r = "[";
    for (size_t i = 0; i < v.size(); i++) {
        r += (i ? "," : "") + std::to_string(v[i]);
    }
    return r + "]";
}

// FNV-1a 64, the model id
inline uint64_t llama_moe_fnv(const std::string & s, uint64_t h = 1469598103934665603ull) {
    for (unsigned char c : s) {
        h ^= c;
        h *= 1099511628211ull;
    }
    return h;
}

struct llama_moe_trace_model {
    std::string id; // 16 hex digits of the FNV-1a 64 of name, arch, desc, params and bytes
    std::string name; // general.name
    std::string arch;
    std::string desc;
    uint64_t    params = 0;
    uint64_t    bytes  = 0;

    void make_id() {
        const std::string key = name + "\n" + arch + "\n" + desc + "\n" + std::to_string(params) + "\n" + std::to_string(bytes);
        char buf[20];
        snprintf(buf, sizeof(buf), "%016llx", (unsigned long long) llama_moe_fnv(key));
        id = buf;
    }
};

// where a group of weights is: "gpu" (every one in a device buffer), "cpu" (every one in a host-side buffer: plain, pinned or
// repacked), "mixed", "none" (no weight)
struct llama_moe_trace_where {
    std::set<std::string> buft;
    int n_gpu = 0, n_cpu = 0;
    uint64_t bytes = 0;

    void add(const std::string & buft_name, bool gpu, uint64_t nbytes) {
        buft.insert(buft_name);
        (gpu ? n_gpu : n_cpu)++;
        bytes += nbytes;
    }
    const char * on() const {
        return n_gpu + n_cpu == 0 ? "none" : n_cpu == 0 ? "gpu" : n_gpu == 0 ? "cpu" : "mixed";
    }
    std::string bufts() const {
        return llama_moe_json_strs(std::vector<std::string>(buft.begin(), buft.end()));
    }
};

struct llama_moe_trace_layer {
    int il = 0;
    bool moe = false;
    uint32_t n_used = 0;   // the experts per token
    uint32_t n_expert = 0;
    llama_moe_trace_where exps; // the expert tensors (*_exps*)
    llama_moe_trace_where rest; // the other tensors of the layer (attention, norms, router, shared experts)
    std::set<std::string> host_copy; // the buffer types of the original-format host copies of the expert tensors (op offload)
    std::string flex = "none"; // "layer": the whole layer moves; "exps": its experts move apart; "none"
    std::vector<int> cache;    // the experts in the device cache (with the expert cache only, docs/DECISIONS.md 72)
};

struct llama_moe_trace_placement {
    llama_moe_trace_model model;
    uint32_t n_layer = 0, n_expert = 0, n_expert_used = 0;
    llama_moe_trace_where other; // the tensors outside the layers (embeddings, output)
    std::vector<llama_moe_trace_layer> layers;
    bool parked = false;
    bool cache_on = false;     // the expert cache: its bytes and slots, and per MoE layer its experts
    uint64_t cache_bytes = 0;

    // the part that tells a change (not the time, the sequence or the reason)
    std::string body() const {
        int n_moe = 0;
        for (const auto & l : layers) {
            n_moe += l.moe;
        }
        std::string r = "\"parked\":" + std::string(parked ? "true" : "false") + ",\"model\":{\"id\":" + llama_moe_json_str(model.id) +
            ",\"name\":" + llama_moe_json_str(model.name) + ",\"arch\":" + llama_moe_json_str(model.arch) +
            ",\"desc\":" + llama_moe_json_str(model.desc) + ",\"params\":" + std::to_string(model.params) +
            ",\"bytes\":" + std::to_string(model.bytes) + "},\"n_layer\":" + std::to_string(n_layer) +
            ",\"n_expert\":" + std::to_string(n_expert) + ",\"n_expert_used\":" + std::to_string(n_expert_used) +
            ",\"moe_layers\":" + std::to_string(n_moe) + ",\"other\":{\"bytes\":" + std::to_string(other.bytes) +
            ",\"on\":\"" + other.on() + "\",\"buft\":" + other.bufts() + "}";
        if (cache_on) {
            size_t slots = 0;
            for (const auto & l : layers) {
                slots += l.cache.size();
            }
            r += ",\"expert_cache\":{\"bytes\":" + std::to_string(cache_bytes) + ",\"slots\":" + std::to_string(slots) + "}";
        }
        r += ",\"layers\":[";
        for (size_t i = 0; i < layers.size(); i++) {
            const auto & l = layers[i];
            r += i ? "," : "";
            r += "{\"il\":" + std::to_string(l.il) + ",\"moe\":" + (l.moe ? "true" : "false");
            if (l.moe) {
                r += ",\"n_used\":" + std::to_string(l.n_used) + ",\"exps_on\":\"" + l.exps.on() + "\",\"exps_buft\":" +
                    l.exps.bufts() + ",\"host_copy\":" +
                    llama_moe_json_strs(std::vector<std::string>(l.host_copy.begin(), l.host_copy.end())) +
                    ",\"flex\":" + llama_moe_json_str(l.flex) + ",\"n_expert\":" + std::to_string(l.n_expert) +
                    ",\"expert_bytes\":" + std::to_string(l.n_expert ? l.exps.bytes / l.n_expert : 0) +
                    ",\"exps_bytes\":" + std::to_string(l.exps.bytes);
                if (cache_on) {
                    r += ",\"cache\":" + llama_moe_json_nums(l.cache);
                }
            } else {
                r += ",\"flex\":" + llama_moe_json_str(l.flex);
            }
            r += ",\"rest_on\":\"" + std::string(l.rest.on()) + "\",\"rest_buft\":" + l.rest.bufts() +
                ",\"rest_bytes\":" + std::to_string(l.rest.bytes) + "}";
        }
        return r + "]";
    }
};

struct llama_moe_trace_ids {
    int64_t t_ms = 0;
    int64_t pid  = 0;
    int     ctx  = 0;
};

inline std::string llama_moe_trace_placement_line(const llama_moe_trace_ids & ids, uint64_t seq, const char * reason,
        const std::string & body) {
    return "{\"type\":\"placement\",\"v\":1,\"t\":" + std::to_string(ids.t_ms) + ",\"pid\":" + std::to_string(ids.pid) +
        ",\"ctx\":" + std::to_string(ids.ctx) + ",\"seq\":" + std::to_string(seq) + ",\"reason\":" + llama_moe_json_str(reason) +
        "," + body + "}\n";
}

// a phase of a request: the MoE layers (il), the tokens routed in each (the last layer of a prompt runs for its output tokens
// only), the experts per token, and the selections of every expert; "tokens" is the most of layer_tokens
inline std::string llama_moe_trace_phase_line(const llama_moe_trace_ids & ids, const std::string & model_id, int slot, int task,
        const char * phase, const std::set<uint64_t> & placements, const std::vector<int> & il,
        const std::vector<uint64_t> & layer_tokens, const std::vector<uint32_t> & n_used,
        const std::vector<std::vector<uint64_t>> & sel) {
    uint64_t tokens = 0;
    for (uint64_t t : layer_tokens) {
        tokens = std::max(tokens, t);
    }
    std::string r = "{\"type\":\"phase\",\"v\":1,\"t\":" + std::to_string(ids.t_ms) + ",\"pid\":" + std::to_string(ids.pid) +
        ",\"ctx\":" + std::to_string(ids.ctx) + ",\"model\":" + llama_moe_json_str(model_id) + ",\"slot\":" +
        std::to_string(slot) + ",\"task\":" + std::to_string(task) + ",\"phase\":" + llama_moe_json_str(phase) +
        ",\"tokens\":" + std::to_string(tokens) + ",\"placements\":" +
        llama_moe_json_nums(std::vector<uint64_t>(placements.begin(), placements.end())) + ",\"layers\":" +
        llama_moe_json_nums(il) + ",\"layer_tokens\":" + llama_moe_json_nums(layer_tokens) + ",\"n_used\":" +
        llama_moe_json_nums(n_used) + ",\"sel\":[";
    for (size_t i = 0; i < sel.size(); i++) {
        r += (i ? "," : "") + llama_moe_json_nums(sel[i]);
    }
    return r + "]}\n";
}

// a window of the generation of a request (LLAMA_MOE_TRACE_WINDOW tokens, the last one cut short at the end of the request):
// "window" its number in the request from 0, "size" the window size set, "t0" and "t" (unix ms) the first and the last
// generation ubatch of it, "tokens" the most of layer_tokens; the windows of a request add up to its generation phase line
inline std::string llama_moe_trace_window_line(const llama_moe_trace_ids & ids, const std::string & model_id, int slot, int task,
        int window, int size, int64_t t0_ms, int64_t t1_ms, const std::set<uint64_t> & placements, const std::vector<int> & il,
        const std::vector<uint64_t> & layer_tokens, const std::vector<uint32_t> & n_used,
        const std::vector<std::vector<uint64_t>> & sel) {
    uint64_t tokens = 0;
    for (uint64_t t : layer_tokens) {
        tokens = std::max(tokens, t);
    }
    std::string r = "{\"type\":\"window\",\"v\":1,\"t\":" + std::to_string(t1_ms) + ",\"t0\":" + std::to_string(t0_ms) +
        ",\"pid\":" + std::to_string(ids.pid) + ",\"ctx\":" + std::to_string(ids.ctx) + ",\"model\":" +
        llama_moe_json_str(model_id) + ",\"slot\":" + std::to_string(slot) + ",\"task\":" + std::to_string(task) +
        ",\"phase\":\"generation\",\"window\":" + std::to_string(window) + ",\"size\":" + std::to_string(size) +
        ",\"tokens\":" + std::to_string(tokens) + ",\"placements\":" +
        llama_moe_json_nums(std::vector<uint64_t>(placements.begin(), placements.end())) + ",\"layers\":" +
        llama_moe_json_nums(il) + ",\"layer_tokens\":" + llama_moe_json_nums(layer_tokens) + ",\"n_used\":" +
        llama_moe_json_nums(n_used) + ",\"sel\":[";
    for (size_t i = 0; i < sel.size(); i++) {
        r += (i ? "," : "") + llama_moe_json_nums(sel[i]);
    }
    return r + "]}\n";
}
