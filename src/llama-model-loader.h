#pragma once

#include "llama.h"

#include "llama-impl.h"
#include "llama-arch.h"
#include "llama-hparams.h"
#include "llama-mmap.h"

#include "ggml-cpp.h"

#include <cstddef>
#include <cstring>
#include <functional>
#include <map>
#include <regex>
#include <set>
#include <stdexcept>
#include <unordered_map>

// lists of buffer types used for each layer
using buft_list_t = std::vector<std::pair<ggml_backend_dev_t, ggml_backend_buffer_type_t>>;

enum llama_fver {
    GGUF_FILE_VERSION_V1 = 1,
    GGUF_FILE_VERSION_V2 = 2,
    GGUF_FILE_VERSION_V3 = 3,
};

const char * llama_file_version_name(llama_fver version);

struct llama_model_loader {
    // Holds information on a model weight
    struct llama_tensor_weight {
        uint16_t  idx; // source file index
        size_t   offs; // tensor data offset in the original file

        ggml_tensor * tensor;

        llama_tensor_weight(const llama_file * file, uint16_t idx, const struct gguf_context * gguf_ctx, ggml_tensor * tensor) : idx(idx), tensor(tensor) {
            const int tensor_idx = gguf_find_tensor(gguf_ctx,  ggml_get_name(tensor));
            if (tensor_idx < 0) {
                throw std::runtime_error(format("tensor '%s' not found in the model", ggml_get_name(tensor)));
            }

            offs = gguf_get_data_offset(gguf_ctx) + gguf_get_tensor_offset(gguf_ctx, tensor_idx);
            if (offs + ggml_nbytes(tensor) < offs || offs + ggml_nbytes(tensor) > file->size()) {
                throw std::runtime_error(format("tensor '%s' data is not within the file bounds, model is corrupted or incomplete", ggml_get_name(tensor)));
            }
        }
    };

    // custom comparator to sort weights more nicely by layer
    struct weight_name_comparer {
        bool operator()(const std::string & a, const std::string & b) const {
            int a_layer = -1;
            int b_layer = -1;
            sscanf(a.c_str(), "blk.%d.", &a_layer);
            sscanf(b.c_str(), "blk.%d.", &b_layer);
            if (a_layer != b_layer) {
                return a_layer < b_layer;
            }
            return a < b;
        }
    };

    static const int TENSOR_NOT_REQUIRED    = 1 << 0;
    static const int TENSOR_DUPLICATED      = 1 << 1;
    static const int TENSOR_SKIP            = 1 << 2;
    static const int TENSOR_SKIP_IF_VIRTUAL = 1 << 3;
    static const int TENSOR_ALLOW_RESHAPE   = 1 << 4;
    static const int TENSOR_READ_LAZY       = 1 << 5; // read rows on demand instead of loading whole tensor; requires mmap for now

    int n_kv      = 0;
    int n_tensors = 0;
    int n_created = 0;

    uint64_t n_elements = 0;
    size_t   n_bytes    = 0;

    bool use_mmap = false;
    bool use_direct_io = false;
    bool check_tensors;
    bool no_alloc;
    bool load_mtp;

    // handle TENSOR_READ_LAZY
    // use case: keep PLE / engrams embd tensors on disk, read them on demand
    struct lazy_read {
        // set by the caller before the create_tensor() calls
        enum llama_lazy_mode mode = LLAMA_LAZY_MODE_OFF;

        // decide whether this tensor is read lazily
        // pass w to also record it, or nullptr to only ask
        bool add(const std::string & name, const ggml_tensor * t, const llama_tensor_weight * w);

        bool any() const {
            return !ranges.empty();
        }

        bool has(const ggml_tensor * t) const {
            return tensors.count(ggml_get_name(t)) > 0;
        }

        const llama_mmap::ranges & for_file(uint32_t idx) const {
            static const llama_mmap::ranges none;

            const auto it = ranges.find(idx);
            return it == ranges.end() ? none : it->second;
        }

        // lazy tensors are gathered on the host, so no offload setting applies to them
        static ggml_backend_buffer_type_t buft();

    private:
        std::map<uint32_t, llama_mmap::ranges> ranges;
        std::set<std::string>                  tensors;
    } lazy;

    llama_files files;
    llama_ftype ftype;
    llama_fver  fver;

    llama_mmaps mappings;

    std::map<std::string, llama_tensor_weight, weight_name_comparer> weights_map;
    std::unordered_map<std::string, llama_model_kv_override> kv_overrides;
    const llama_model_tensor_buft_override * tensor_buft_overrides;

    gguf_context_ptr metadata_ptr;
    struct gguf_context * metadata; // either metadata_ptr.get() or externally set
    llama_model_set_tensor_data_t set_tensor_data;
    void * set_tensor_data_ud;
    std::vector<ggml_context_ptr> contexts;

    std::string arch_name;
    LLM_KV      llm_kv    = LLM_KV(LLM_ARCH_UNKNOWN);

    size_t size_done = 0;
    size_t size_data = 0;
    std::vector<std::pair<size_t, size_t>> mmaps_used;

    // define a comparator for the buft -> ctx map to ensure that the order is well-defined:
    struct ggml_backend_buft_comparator {
        bool operator()(const ggml_backend_buffer_type_t & lhs, const ggml_backend_buffer_type_t & rhs) const {
            return strcmp(ggml_backend_buft_name(lhs), ggml_backend_buft_name(rhs)) < 0;
        }
    };

    // lazy tensors need dedicated context
    struct ctx_key {
        ggml_backend_buffer_type_t buft;
        bool lazy;
        int  flex; // flex layer number (own context and buffer), -1 = none
        bool exps; // the expert tensors of a whole flex layer (own context and buffer, they move before the rest)
    };

    struct ctx_key_comparator {
        bool operator()(const ctx_key & lhs, const ctx_key & rhs) const {
            if (lhs.lazy != rhs.lazy) {
                return lhs.lazy < rhs.lazy;
            }
            if (lhs.flex != rhs.flex) {
                return lhs.flex < rhs.flex;
            }
            if (lhs.exps != rhs.exps) {
                return lhs.exps < rhs.exps;
            }
            return strcmp(ggml_backend_buft_name(lhs.buft), ggml_backend_buft_name(rhs.buft)) < 0;
        }
    };

    std::map<ctx_key, ggml_context_ptr, ctx_key_comparator> ctx_map;

    // dual-buffer: a weight placed in an extra (e.g. repack) buffer also gets an original-format copy in this host buffer
    ggml_backend_buffer_type_t dual_host_buft = nullptr;
    ggml_backend_dev_t         dual_host_dev  = nullptr;
    std::vector<std::pair<ggml_tensor *, ggml_tensor *>> dual_pairs; // (weight, copy)
    std::string dual_pattern;     // only duplicate tensors with a matching name (empty = all)
    size_t      dual_max_bytes = SIZE_MAX; // limit for the total size of the copies
    size_t      dual_bytes     = 0;

    // flex layers: GPU weights of layers in [flex_lo, flex_hi] get a per-layer buffer and a CPU twin (repacked reserve)
    struct flex_pair {
        ggml_tensor * gpu;  // the model tensor
        ggml_tensor * cpu;  // twin in the CPU buffer
        ggml_tensor * host; // original-format copy in the device host buffer (only for a repacked twin), or NULL
        int           layer;
        ggml_backend_buffer_type_t buft; // GPU buffer type
        uint16_t      file_idx;
        size_t        offs;
        bool          exps; // an expert tensor of a whole flex layer (own buffer, it moves without the rest of the layer)
        bool          park = false; // a park copy (cpu = GPU-format copy in the pinned host buffer), only llama_park moves it
        ggml_backend_buffer_type_t demote_buft = nullptr; // park copy: the CPU (repack) buffer type of a demote, null = not repackable
    };
    // park copies (llama_model_params.park): every GPU weight outside the flex band gets a pinned GPU-format copy; their groups
    // are keyed from FLEX_PARK_BASE (+ layer), the tensors of no layer (output) at FLEX_PARK_BASE + FLEX_PARK_NOLAYER
    static constexpr int FLEX_PARK_BASE    = 1 << 20;
    static constexpr int FLEX_PARK_NOLAYER = (1 << 20) - 1;
    bool park_copies = false;
    int flex_lo = -1;
    int flex_hi = -1;
    bool flex_no_host = false; // RAM guard: no host copies (the layers go back from the model file)
    std::vector<std::regex> flex_ovr; // partial flex layers: GPU tensors matching these (zone 1 puts them on the CPU, e.g. MoE experts)
    std::vector<flex_pair> flex_pairs;

    // load timing per buffer (type) name, filled by load_all_data and logged by load_tensors (only logging, DECISIONS 67):
    // bytes loaded, time in the file reads, in setting the data (a host copy, the repack, an upload issued), waiting for the
    // async uploads, and the whole
    // the single-read load (DECISIONS 69) also counts where the data came from: the file, or memory (a host instance or a read
    // buffer of the same weight), by ggml type; its set time is summed over the worker threads, its total is the span from the
    // first to the last tensor of the buffer (the buffers overlap)
    struct load_timing {
        size_t  bytes      = 0;
        size_t  n_tensors  = 0;
        size_t  bytes_file = 0;
        size_t  n_file     = 0;
        size_t  bytes_mem  = 0;
        size_t  n_mem      = 0;
        int64_t t_read_us  = 0;
        int64_t t_set_us   = 0;
        int64_t t_wait_us  = 0;
        int64_t t_total_us = 0;
        int64_t t_first_us = 0; // single-read load: the span
        int64_t t_last_us  = 0;
        std::map<int, std::pair<size_t, size_t>> mem_by_type; // ggml type -> instances, bytes made from memory
    };
    std::map<std::string, load_timing> load_timings;
    // the single-read load: the worker threads, the summary of its plan, the instances loaded by the old path (lazy contexts)
    int    load_threads   = 0;
    size_t load_n_again   = 0;
    size_t load_bytes_again = 0;
    size_t load_n_mem_buf = 0;
    size_t load_bytes_mem_buf = 0;
    size_t load_staging_peak = 0; // the most bytes in read buffers at once

    // track tensors that had to be moved for debugging:
    size_t n_tensors_moved = 0;
    std::string first_tensor_moved_name;
    std::string first_tensor_moved_type_name;
    ggml_backend_buffer_type_t first_moved_from_buft = nullptr;
    ggml_backend_buffer_type_t first_moved_to_buft = nullptr;

    llama_model_loader(
        struct gguf_context * metadata,
        llama_model_set_tensor_data_t set_tensor_data,
        void * set_tensor_data_ud,
        const std::string & fname,
        std::vector<std::string> & splits, // optional, only need if the split does not follow naming scheme
        FILE * file,
        llama_load_mode load_mode,
        bool check_tensors,
        bool no_alloc,
        bool load_mtp,
        const llama_model_kv_override * param_overrides_p,
        const llama_model_tensor_buft_override * param_tensor_buft_overrides_p);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(const std::string & key, T & result, bool required = true);

    template<typename T>
    typename std::enable_if<std::is_integral<T>::value, bool>::type
    get_arr_n(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_arr(const std::string & key, std::vector<T> & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_arr(const std::string & key, std::array<T, N_MAX> & result, bool required = true);

    template<typename T>
    bool get_arr(enum llm_kv kid, T & result, bool required = true);

    template<typename T>
    bool get_key(const std::string & key, T & result, bool required = true);

    template<typename T>
    bool get_key(enum llm_kv kid, T & result, bool required = true);

    template<typename T, size_t N_MAX>
    bool get_key_or_arr(const std::string & key, std::array<T, N_MAX> & result, uint32_t n, bool required = true);

    template<typename T>
    bool get_key_or_arr(enum llm_kv kid, T & result, uint32_t n, bool required = true);

    bool get_key_or_arr(enum llm_kv kid, uint32_t & result, bool required = true);

    std::string get_arch_name() const;

    enum llm_arch get_arch() const;

    const llama_tensor_weight * get_weight(const char * name) const;

    const llama_tensor_weight & require_weight(const char * name) const;

    struct ggml_tensor * get_tensor_meta(const char * name) const;

    struct ggml_tensor * require_tensor_meta(const std::string & name) const;

    const struct ggml_tensor * check_tensor_dims(
            const std::string & name,
            const std::vector<int64_t> & ne,
            bool required,
            bool allow_reshape) const;

    struct ggml_tensor * create_tensor(
        const llama_hparams & hparams, const buft_list_t * buft_list_cpu, const buft_list_t * buft_list_input, const buft_list_t * buft_list_output,
        const buft_list_t * buft_list_layer, const LLM_TN_IMPL & tn, const std::initializer_list<int64_t> & ne, int flags);

    void done_getting_tensors(bool partial = false) const;

    void init_mappings(bool prefetch = true, llama_mlocks * mlock_mmaps = nullptr);

    // byte range within a mapped file
    struct mapping_range {
        size_t first; // inclusive
        size_t last;  // exclusive
    };

    // sorted, non-overlapping ranges of file 'idx' that back the tensors of 'ctx'
    // ranges owned by other contexts are excluded, so that a buffer wrapping them won't pin
    // data that this context never reads (lazy tensors, -cmoe tensors, ...)
    std::vector<mapping_range> get_mapping_ranges(uint32_t idx, ggml_context * ctx) const;

    // release a weight's mmap pages
    void unmap_weight(const llama_tensor_weight & w) const;

    // read a byte range of a weight's data
    // with mmap, returns a pointer into the mapping, otherwise reads into buf and returns buf
    const void * load_data_range(const llama_tensor_weight & w, size_t offs, size_t size, void * buf) const;

    // Returns false if cancelled by progress_callback
    bool load_all_data(
            struct ggml_context * ctx,
            std::vector<ggml_backend_buffer_t> & bufs,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);

    // a weight whose bytes are not the file's: writes them into t (t->buffer null: into t->data) and returns true. The fork has
    // none; ollama-dualbuf's patch 005 hooks its compat layer's load ops here (the old path calls that layer itself)
    bool load_data_override(ggml_tensor * t, size_t offs);

    // the single-read load of all contexts (no mmap, no tensor check; DECISIONS 69): every weight is read from the file once,
    // its other instances are made from memory (copies and the repack on worker threads, uploads from the host instance).
    // ready_rank[i] >= 0: the buffer of context i is allocated in the background, part by part; its j-th tensor has the
    // background rank ready_rank[i] + j (the ranks of all background contexts follow each other in the order they are
    // allocated in), and wait_ready(i, j) blocks until that tensor is in a part (it throws if the allocation failed). The caller
    // attaches the whole buffers afterwards. Contexts with lazy tensors take the old path.
    bool load_all_data_once(
            std::vector<std::pair<ggml_context *, std::vector<ggml_backend_buffer_t>>> & ctx_bufs,
            const std::vector<int> & ready_rank,
            const std::function<void(size_t, size_t)> & wait_ready,
            llama_mlocks * lmlocks,
            llama_progress_callback progress_callback,
            void * progress_callback_user_data);

    std::string ftype_name() const;

    void print_info() const;
};
