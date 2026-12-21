#pragma once

#include "llama.h"
#include "llama-graph.h"

#include <map>
#include <memory>
#include <functional>
#include <string>
#include <vector>

struct llama_ubatch;

class llama_batch_allocr;

class llama_io_write_i;
class llama_io_read_i;

struct llama_memory_params {
    // kv cache
    ggml_type type_k;
    ggml_type type_v;

    // use full-size SWA cache
    bool swa_full;

    llama_context_type ctx_type;

    llama_memory_t mem_other;

    // only simulate the memory allocations
    bool no_alloc;
};

// the tensor contexts and backend buffers of a memory instance
// with no_alloc, dummy buffers are attached instead of allocating the tensor data, so the memory use can still be measured
struct llama_memory_bufs {
    explicit llama_memory_bufs(bool no_alloc) : no_alloc(no_alloc) {}

    // allocate the tensors of ctx on buft, or attach a dummy buffer if no_alloc is set
    // returns the buffer, for logging
    ggml_backend_buffer_t emplace(ggml_context_ptr ctx, ggml_backend_buffer_type_t buft, const char * name);

    // the memory used by the tensors: the buffer sizes, or the simulated sizes if no_alloc is set
    std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const;

    // allocate a single ctx buffer - for the memory instances that keep their own buffer layout
    static ggml_backend_buffer_ptr alloc_buf(ggml_context * ctx, ggml_backend_buffer_type_t buft, bool no_alloc, const char * name);

    bool empty() const { return bufs.empty(); }

    auto begin()       { return bufs.begin(); }
    auto end()         { return bufs.end();   }
    auto begin() const { return bufs.begin(); }
    auto end()   const { return bufs.end();   }

    std::vector<std::pair<ggml_context_ptr, ggml_backend_buffer_ptr>> bufs;

    const bool no_alloc;

    // dual-buffer fork, llama_park (docs/DECISIONS.md 63, 64): park = every device buffer goes whole to fresh host memory (the
    // tensors keep their offsets in it), the device buffers are freed; unpark = back into new buffers of the same types. It works
    // on any memory whose tensors live in these buffers, whatever they are for. All or nothing: false leaves everything as it was
    struct park_stats {
        size_t bytes   = 0; // copied
        size_t n_bufs  = 0; // buffers moved
        double host_ms = 0; // the fresh host memory (park) or the new device buffers (unpark)
        double copy_ms = 0; // the copies
    };
    bool   park(bool to_park, park_stats * st = nullptr);
    bool   is_parked() const { return !park_bufts.empty(); }
    // the device bytes: now, or parked what the unpark puts back
    size_t park_device_bytes() const;

    std::vector<ggml_backend_buffer_type_t> park_bufts; // parked: per entry of bufs the device type it came from (nullptr: not moved)
    std::vector<size_t>                     park_sizes;
};

// dual-buffer fork: the kernel's memory counters (Linux /proc/vmstat, system-wide) around a copy into host memory: what the host
// memory cost apart from the copy itself (huge page faults and their fallbacks, direct compaction and reclaim, page migration,
// swap); docs/DECISIONS.md 60, 64
struct llama_vmstat {
    enum { THP_FAULT, THP_FALLBACK, COMPACT_STALL, COMPACT_OK, MIGRATED, ALLOCSTALL, SCAN_DIRECT, PSWPIN, PSWPOUT, MAJFAULT, COUNT };
    int64_t v[COUNT] = {};
    bool ok = false;
    void read();
    // the difference since `a` as one log clause
    std::string since(const llama_vmstat & a) const;
};

enum llama_memory_status {
    LLAMA_MEMORY_STATUS_SUCCESS = 0,
    LLAMA_MEMORY_STATUS_NO_UPDATE,
    LLAMA_MEMORY_STATUS_FAILED_PREPARE,
    LLAMA_MEMORY_STATUS_FAILED_COMPUTE,
};

// helper function for combining the status of two memory contexts
// useful for implementing hybrid memory types (e.g. iSWA)
llama_memory_status llama_memory_status_combine(llama_memory_status s0, llama_memory_status s1);

// helper function for checking if a memory status indicates a failure
bool llama_memory_status_is_fail(llama_memory_status status);

// the interface for managing the memory context during batch processing
// this interface is implemented per memory type. see:
//   - llama_kv_cache_context
//   - llama_kv_cache_iswa_context
//   ...
//
// the only method that should mutate the memory and the memory context is llama_memory_i::apply()
struct llama_memory_context_i {
    virtual ~llama_memory_context_i() = default;

    // consume the current ubatch from the context and proceed to the next one
    // return false if we are done
    virtual bool next() = 0;

    // apply the memory state for the current ubatch to the memory object
    // return false on failure
    virtual bool apply() = 0;

    // get the current ubatch
    virtual const llama_ubatch & get_ubatch() const = 0;

    // get the status of the memory context - used for error handling and checking if any updates would be applied
    virtual llama_memory_status get_status() const = 0;
};

using llama_memory_context_ptr = std::unique_ptr<llama_memory_context_i>;

// general concept of LLM memory
// the KV cache is a type of LLM memory, but there can be other types
struct llama_memory_i {
    // this callback is used to filter out layers that should not be included in the cache
    using layer_filter_cb = std::function<bool(int32_t il)>;

    // this callback is used to specify which layers should reuse memory from other layers
    // return negative value to indicate that the layer il should not reuse memory
    using layer_reuse_cb = std::function<int32_t(int32_t il)>;

    using layer_share_cb = std::function<int32_t(int32_t il)>;

    virtual ~llama_memory_i() = default;

    // split the input batch into a set of ubatches and verify that they can fit into the cache
    // return a context object containing the ubatches and memory state required to process them
    // check the llama_memory_context_i::get_status() for the result
    // embd_all: keep all the tokens of a sequence in one ubatch (all tokens are output, or the attention is non-causal)
    virtual llama_memory_context_ptr init_batch(
            llama_batch_allocr & balloc,
            uint32_t n_ubatch,
            bool embd_all) = 0;

    // simulate full cache, used for allocating worst-case compute buffers
    virtual llama_memory_context_ptr init_full() = 0;

    // prepare for any pending memory updates, such as shifts, copies, etc.
    // status == LLAMA_MEMORY_STATUS_NO_UPDATE if there is nothing to update
    virtual llama_memory_context_ptr init_update(llama_context * lctx, bool optimize) = 0;

    // getters
    virtual bool get_can_shift() const = 0;

    //
    // ops
    //

    // if data == true, the data buffers will also be cleared together with the metadata
    virtual void clear(bool data) = 0;

    virtual bool seq_rm  (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1) = 0;
    virtual void seq_cp  (llama_seq_id seq_id_src, llama_seq_id seq_id_dst, llama_pos p0, llama_pos p1) = 0;
    virtual void seq_keep(llama_seq_id seq_id) = 0;
    virtual void seq_add (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, llama_pos shift) = 0;
    virtual void seq_div (llama_seq_id seq_id,                              llama_pos p0, llama_pos p1, int d) = 0;

    virtual llama_pos seq_pos_min(llama_seq_id seq_id) const = 0;
    virtual llama_pos seq_pos_max(llama_seq_id seq_id) const = 0;

    virtual std::map<ggml_backend_buffer_type_t, size_t> memory_breakdown() const = 0;

    //
    // the part whose size follows the ubatch (dual-buffer fork, docs/DECISIONS.md 82): a memory that holds an ubatch's tokens
    // beside what it keeps (a SWA K/V: the window and the ubatch) says so here, the context books it with the ubatch's other
    // device allocations under one rule. A memory without such a part (a K/V of the whole context, a recurrent state of
    // n_seq_max cells) keeps the defaults: nothing held, nothing to add
    //

    // device bytes the part holds now
    virtual size_t ubatch_held() const { return 0; }
    // device bytes to add (the transient peak of the growth with them) for an ubatch of n_tokens; SIZE_MAX: it cannot take one
    virtual size_t ubatch_need(uint32_t n_tokens) const { (void) n_tokens; return 0; }
    // grow to take an ubatch of n_tokens (the caller booked ubatch_need); false: not grown
    virtual bool ubatch_grow(uint32_t n_tokens) { (void) n_tokens; return true; }
    // back to the size for an ubatch of n_tokens as far as the cells in use allow; the device bytes freed
    virtual size_t ubatch_trim(uint32_t n_tokens) { (void) n_tokens; return 0; }
    // the tokens the part takes in one ubatch now (UINT32_MAX: no limit)
    virtual uint32_t ubatch_cap() const { return UINT32_MAX; }

    //
    // state write/read
    //

    virtual void state_write(llama_io_write_i & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) const = 0;
    virtual void state_read (llama_io_read_i  & io, llama_seq_id seq_id = -1, llama_state_seq_flags flags = 0) = 0;
};

using llama_memory_ptr = std::unique_ptr<llama_memory_i>;
