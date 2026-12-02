#pragma once

// dual-buffer fork: the text helpers of the runtime state snapshot (llama_context::state_snapshot, docs/DECISIONS.md 55);
// header only, so the unit test (tests/test-park-state.cpp) needs no exported symbols

#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <utility>
#include <vector>

using llama_state_kv = std::vector<std::pair<std::string, std::string>>;

inline std::string llama_state_trim(const std::string & s) {
    size_t b = 0, e = s.size();
    while (b < e && (s[b] == ' ' || s[b] == '\t' || s[b] == '\n' || s[b] == '\r')) {
        b++;
    }
    while (e > b && (s[e - 1] == ' ' || s[e - 1] == '\t' || s[e - 1] == '\n' || s[e - 1] == '\r')) {
        e--;
    }
    return s.substr(b, e - b);
}

// the line of a sysfs table marked with '*' (amdgpu: the current level of pp_dpm_sclk/mclk, "1: 1800Mhz *"; the active
// profile of pp_power_profile_mode, " 5 COMPUTE*:"), without the mark; name_only: its first word that is not a number
// ("COMPUTE"); empty when no line is marked
inline std::string llama_state_star_line(const std::string & text, bool name_only) {
    size_t pos = 0;
    while (pos < text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string::npos) {
            end = text.size();
        }
        std::string line = text.substr(pos, end - pos);
        pos = end + 1;
        if (line.find('*') == std::string::npos) {
            continue;
        }
        std::string clean;
        for (char c : line) {
            if (c != '*') {
                clean += c;
            }
        }
        if (!name_only) {
            return llama_state_trim(clean);
        }
        size_t i = 0;
        while (i < clean.size()) {
            while (i < clean.size() && (clean[i] == ' ' || clean[i] == '\t')) {
                i++;
            }
            size_t j = i;
            while (j < clean.size() && clean[j] != ' ' && clean[j] != '\t') {
                j++;
            }
            std::string word = clean.substr(i, j - i);
            while (!word.empty() && (word.back() == ':' || word.back() == ',')) {
                word.pop_back();
            }
            bool number = !word.empty();
            for (char c : word) {
                number = number && ((c >= '0' && c <= '9') || c == '(' || c == ')');
            }
            if (!word.empty() && !number) {
                return word;
            }
            i = j;
        }
        return "";
    }
    return "";
}

// "key=value;key=value" (ggml_backend_get_state) as pairs, each key with a prefix
inline llama_state_kv llama_state_parse(const std::string & s, const std::string & prefix) {
    llama_state_kv res;
    size_t pos = 0;
    while (pos < s.size()) {
        size_t end = s.find(';', pos);
        if (end == std::string::npos) {
            end = s.size();
        }
        const std::string item = s.substr(pos, end - pos);
        pos = end + 1;
        const size_t eq = item.find('=');
        if (eq != std::string::npos && eq > 0) {
            res.emplace_back(prefix + item.substr(0, eq), item.substr(eq + 1));
        }
    }
    return res;
}

// the value of "key value" in a KFD topology properties file
inline bool llama_state_prop(const std::string & text, const std::string & key, unsigned long long & out) {
    size_t pos = 0;
    while (pos < text.size()) {
        size_t end = text.find('\n', pos);
        if (end == std::string::npos) {
            end = text.size();
        }
        const std::string line = text.substr(pos, end - pos);
        pos = end + 1;
        if (line.size() > key.size() && line.compare(0, key.size(), key) == 0 && line[key.size()] == ' ') {
            out = strtoull(line.c_str() + key.size() + 1, nullptr, 10);
            return true;
        }
    }
    return false;
}

// a PCI bus id ("0000:86:00.0") as the KFD topology has it: the domain and location_id (bus << 8 | device << 3 | function)
inline bool llama_state_pci_location(const std::string & bus_id, unsigned & domain, unsigned & location) {
    unsigned d = 0, b = 0, dev = 0, fn = 0;
    if (sscanf(bus_id.c_str(), "%x:%x:%x.%x", &d, &b, &dev, &fn) != 4) {
        return false;
    }
    domain   = d;
    location = (b << 8) | (dev << 3) | fn;
    return true;
}

// the keys of cur whose value differs from ref ("key: a -> b; ..."), a key missing on one side as "-"
inline std::string llama_state_diff(const llama_state_kv & ref, const llama_state_kv & cur, int * n_diff = nullptr) {
    std::string res;
    int n = 0;
    auto find = [](const llama_state_kv & kv, const std::string & key) -> const std::string * {
        for (const auto & p : kv) {
            if (p.first == key) {
                return &p.second;
            }
        }
        return nullptr;
    };
    auto add = [&](const std::string & key, const std::string * a, const std::string * b) {
        res += (n++ > 0 ? "; " : "") + key + ": " + (a ? *a : "-") + " -> " + (b ? *b : "-");
    };
    for (const auto & [key, value] : cur) {
        const std::string * a = find(ref, key);
        if (!a || *a != value) {
            add(key, a, &value);
        }
    }
    for (const auto & [key, value] : ref) {
        if (!find(cur, key)) {
            add(key, &value, nullptr);
        }
    }
    if (n_diff) {
        *n_diff = n;
    }
    return res;
}

// the KFD runlist of a GPU (DECISIONS.md 56): with the hardware scheduler every user-mode compute queue of every process
// needs a hardware queue slot; when the queues of all processes on the GPU are more than the slots the KFD has
// (topology num_cp_queues), the runlist is oversubscribed ("Runlist is getting oversubscribed" in the kernel log) and the
// scheduler maps the queues in turns: the GPU stays busy with no work queued, and a process whose queues are out waits
// for a time slice at every submission. Empty when the counts are unknown or fit; else the cause in words.
inline std::string llama_state_runlist(int n_compute, long long n_hw, int n_procs) {
    if (n_hw <= 0 || n_compute <= n_hw) {
        return "";
    }
    char buf[256];
    snprintf(buf, sizeof(buf), "%d compute queues of %d processes on the GPU, the KFD has %lld hardware queues for them", n_compute,
        n_procs, n_hw);
    return buf;
}

inline std::string llama_state_join(const llama_state_kv & kv) {
    std::string res;
    for (const auto & [key, value] : kv) {
        res += (res.empty() ? "" : ", ") + key + "=" + value;
    }
    return res;
}
