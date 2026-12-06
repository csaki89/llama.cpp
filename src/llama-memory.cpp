#include "llama-memory.h"

#include "llama-ext.h"
#include "llama-impl.h"
#include "llama-io.h"

#include "ggml-backend.h"

#include <cstdio>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1) {
    bool has_update = false;

    switch (s0) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s0;
            }
    }

    switch (s1) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
            {
                has_update = true;
                break;
            }
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                break;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return s1;
            }
    }

    // if either status has an update, then the combined status has an update
    return has_update ? LLAMA_MEMORY_STATUS_SUCCESS : LLAMA_MEMORY_STATUS_NO_UPDATE;
}

bool llama_memory_status_is_fail(llama_memory_status status) {
    switch (status) {
        case LLAMA_MEMORY_STATUS_SUCCESS:
        case LLAMA_MEMORY_STATUS_NO_UPDATE:
            {
                return false;
            }
        case LLAMA_MEMORY_STATUS_FAILED_PREPARE:
        case LLAMA_MEMORY_STATUS_FAILED_COMPUTE:
            {
                return true;
            }
    }

    return false;
}

//
// llama_memory_bufs
//

ggml_backend_buffer_ptr llama_memory_bufs::alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name) {
    ggml_backend_buffer_ptr buf;
    if (no_alloc) {
        buf.reset(ggml_backend_buft_alloc_buffer(buft, /*size =*/ 0)); // dummy buffer
        for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
            t->buffer = buf.get(); // set dummy buffer so that the backend scheduler won't try to allocate the tensors
        }
    } else {
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx, buft)); // real buffer
    }
    if (!buf) {
        throw std::runtime_error(std::string("failed to allocate buffer for ") + name);
    }
    return buf;
}

ggml_backend_buffer_t llama_memory_bufs::emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name) {
    ggml_backend_buffer_ptr buf = alloc_buf(ctx.get(), buft, no_alloc, name);

    // initialize the buffer to avoid NaNs in the padding
    ggml_backend_buffer_clear(buf.get(), 0);
    ggml_backend_buffer_set_label(buf.get(), name); // its role, in the list of what a park leaves on a device

    bufs.emplace_back(std::move(ctx), std::move(buf));

    return bufs.back().second.get();
}

// the tensors of a buffer's context with their offsets in it
static std::vector<std::pair<ggml_tensor *, size_t>> llama_park_tensors(ggml_context * ctx, ggml_backend_buffer_t buf) {
    std::vector<std::pair<ggml_tensor *, size_t>> res;
    const char * base = (const char *) ggml_backend_buffer_get_base(buf);
    for (ggml_tensor * t = ggml_get_first_tensor(ctx); t != nullptr; t = ggml_get_next_tensor(ctx, t)) {
        if (t->data != nullptr && t->buffer == buf && t->view_src == nullptr) {
            res.emplace_back(t, (size_t) ((const char *) t->data - base));
        }
    }
    return res;
}

bool llama_memory_bufs::park(bool to_park, park_stats * st) {
    park_stats s;
    if (st) {
        *st = s;
    }
    if (to_park == is_parked() || no_alloc) {
        return true;
    }
    const size_t n = bufs.size();
    // every new buffer first (all or nothing), then the copies, then the switch
    const int64_t t0 = ggml_time_us();
    std::vector<ggml_backend_buffer_ptr> fresh(n);
    for (size_t i = 0; i < n; ++i) {
        ggml_backend_buffer_t buf = bufs[i].second.get();
        if (to_park) {
            if (!buf || ggml_backend_buffer_is_host(buf) || ggml_backend_buffer_get_size(buf) == 0) {
                continue;
            }
            // fresh host pages from the OS (zero, pageable), as the parked K/V
            fresh[i].reset(ggml_backend_cpu_buffer_reserve(ggml_backend_buffer_get_size(buf)));
        } else {
            if (i >= park_bufts.size() || park_bufts[i] == nullptr) {
                continue;
            }
            fresh[i].reset(ggml_backend_buft_alloc_buffer(park_bufts[i], park_sizes[i]));
            if (fresh[i]) {
                ggml_backend_buffer_clear(fresh[i].get(), 0); // the padding between the tensors, as at the load
            }
        }
        if (!fresh[i]) {
            LLAMA_LOG_WARN("%s: no %s memory for the %.2f MiB of the %s\n", __func__, to_park ? "host" : "device",
                (to_park ? ggml_backend_buffer_get_size(buf) : park_sizes[i]) / 1048576.0, ggml_backend_buffer_get_label(buf));
            return false;
        }
        ggml_backend_buffer_set_label(fresh[i].get(), ggml_backend_buffer_get_label(buf));
        s.n_bufs++;
    }
    const int64_t t1 = ggml_time_us();
    std::vector<ggml_backend_buffer_type_t> bufts(to_park ? n : 0, nullptr);
    std::vector<size_t>                     sizes(to_park ? n : 0, 0);
    for (size_t i = 0; i < n; ++i) {
        if (!fresh[i]) {
            continue;
        }
        auto & [ctx, buf] = bufs[i];
        char * base = (char *) ggml_backend_buffer_get_base(fresh[i].get());
        const char * old_base = (const char *) ggml_backend_buffer_get_base(buf.get());
        for (auto & [t, off] : llama_park_tensors(ctx.get(), buf.get())) {
            const size_t nb = ggml_nbytes(t);
            if (to_park) {
                ggml_backend_tensor_get(t, base + off, 0, nb);
                t->buffer = fresh[i].get();
                t->data   = base + off;
            } else {
                t->buffer = nullptr;
                t->data   = nullptr;
                ggml_backend_tensor_alloc(fresh[i].get(), t, base + off);
                ggml_backend_tensor_set(t, old_base + off, 0, nb);
            }
            s.bytes += nb;
        }
        if (to_park) {
            bufts[i] = ggml_backend_buffer_get_type(buf.get());
            sizes[i] = ggml_backend_buffer_get_size(buf.get());
        }
        ggml_backend_buffer_set_usage(fresh[i].get(), ggml_backend_buffer_get_usage(buf.get()));
        buf = std::move(fresh[i]); // the old buffer is freed (after the synchronous copies)
    }
    park_bufts = std::move(bufts);
    park_sizes = std::move(sizes);
    s.host_ms = (t1 - t0) / 1000.0;
    s.copy_ms = (ggml_time_us() - t1) / 1000.0;
    if (st) {
        *st = s;
    }
    return true;
}

size_t llama_memory_bufs::park_device_bytes() const {
    size_t res = 0;
    if (is_parked()) {
        for (size_t i = 0; i < park_bufts.size(); ++i) {
            res += park_bufts[i] ? park_sizes[i] : 0;
        }
        return res;
    }
    for (const auto & [_, buf] : bufs) {
        if (buf && !ggml_backend_buffer_is_host(buf.get())) {
            res += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return res;
}

//
// llama_vmstat
//

void llama_vmstat::read() {
#if defined(__linux__)
    FILE * f = fopen("/proc/vmstat", "r");
    if (!f) {
        return;
    }
    char name[128];
    long long x = 0;
    while (fscanf(f, "%127s %lld", name, &x) == 2) {
        const std::string s = name;
        int i = -1;
        if      (s == "thp_fault_alloc")    i = THP_FAULT;
        else if (s == "thp_fault_fallback") i = THP_FALLBACK;
        else if (s == "compact_stall")      i = COMPACT_STALL;
        else if (s == "compact_success")    i = COMPACT_OK;
        else if (s == "pgmigrate_success")  i = MIGRATED;
        else if (s.rfind("allocstall", 0) == 0) i = ALLOCSTALL;
        else if (s == "pgscan_direct")      i = SCAN_DIRECT;
        else if (s == "pswpin")             i = PSWPIN;
        else if (s == "pswpout")            i = PSWPOUT;
        else if (s == "pgmajfault")         i = MAJFAULT;
        if (i >= 0) {
            v[i] += x;
        }
    }
    fclose(f);
    ok = true;
#endif
}

std::string llama_vmstat::since(const llama_vmstat & a) const {
    if (!ok || !a.ok) {
        return "no kernel memory counters";
    }
    int64_t d[COUNT];
    for (int i = 0; i < COUNT; ++i) {
        d[i] = v[i] - a.v[i];
    }
    return format("kernel, system-wide: huge page faults %lld (fallback to small pages %lld), direct compaction %lld (%lld succeeded), "
        "pages migrated %lld, direct reclaim %lld stalls (%lld pages scanned), swap in %lld out %lld, major faults %lld",
        (long long) d[THP_FAULT], (long long) d[THP_FALLBACK], (long long) d[COMPACT_STALL], (long long) d[COMPACT_OK],
        (long long) d[MIGRATED], (long long) d[ALLOCSTALL], (long long) d[SCAN_DIRECT], (long long) d[PSWPIN], (long long) d[PSWPOUT],
        (long long) d[MAJFAULT]);
}

std::map<ggml_backend_buffer_type_t, size_t> llama_memory_bufs::memory_breakdown() const {
    std::map<ggml_backend_buffer_type_t, size_t> ret;
    for (const auto & [ctx, buf] : bufs) {
        ggml_backend_buffer_type_t buft = ggml_backend_buffer_get_type(buf.get());

        if (no_alloc) {
            GGML_ASSERT(ggml_backend_buffer_get_base(buf.get()) == nullptr);
            ret[buft] += ggml_backend_alloc_ctx_tensors_from_buft_size(ctx.get(), buft);
        } else {
            ret[buft] += ggml_backend_buffer_get_size(buf.get());
        }
    }
    return ret;
}

// collects the buffers of the tensors that a state write visits, without keeping the data
struct llama_memory_buffers_writer : public llama_io_write_i {
    std::set<ggml_backend_buffer_t> buffers;
    size_t size = 0;

    void write(const void *, size_t n) override {
        size += n;
    }

    void write_tensor(ggml_tensor * tensor, size_t, size_t n) override {
        buffers.insert(tensor->buffer);
        size += n;
    }

    size_t n_bytes() override {
        return size;
    }
};

std::vector<ggml_backend_buffer_t> llama_memory_get_buffers(const llama_memory_t mem) {
    if (mem == nullptr) {
        return {};
    }

    llama_memory_buffers_writer writer;

    mem->state_write(writer);

    return std::vector<ggml_backend_buffer_t>(writer.buffers.begin(), writer.buffers.end());
}
