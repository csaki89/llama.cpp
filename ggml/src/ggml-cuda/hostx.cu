#include "hostx.cuh"

#include <cstdlib>

// The host exchange (dual-buffer fork): the device writes tensors into fine-grained host memory and raises a flag there
// (send); a host thread computes and raises another flag; a later kernel of the same queue polls that flag and reads the
// result (recv). The wait is an ordinary kernel: it needs no stream wait-value support, it is captured in a CUDA/HIP graph
// like any other kernel, and it gives up after a timeout (the result is zero then and the err word is set).

#if defined(GGML_USE_HIP)
static __device__ __forceinline__ uint32_t hx_load(const uint32_t * p) {
    return __hip_atomic_load((uint32_t *) p, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
static __device__ __forceinline__ void hx_store(uint32_t * p, uint32_t v) {
    __hip_atomic_store(p, v, __ATOMIC_RELAXED, __HIP_MEMORY_SCOPE_SYSTEM);
}
static __device__ __forceinline__ uint64_t hx_now() {
    return wall_clock64();
}
static __device__ __forceinline__ void hx_pause() {
    __builtin_amdgcn_s_sleep(127); // the longest sleep of one instruction (~8k clocks), the wave gives up its issue slots
}
#else
static __device__ __forceinline__ uint32_t hx_load(const uint32_t * p) {
    return *(const volatile uint32_t *) p;
}
static __device__ __forceinline__ void hx_store(uint32_t * p, uint32_t v) {
    *(volatile uint32_t *) p = v;
}
static __device__ __forceinline__ uint64_t hx_now() {
#if defined(GGML_USE_MUSA)
    return clock64();
#else
    uint64_t t;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
    return t;
#endif
}
static __device__ __forceinline__ void hx_pause() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= GGML_CUDA_CC_VOLTA
    __nanosleep(2000);
#endif
}
#endif

struct hx_send_args {
    const int32_t * src[3];
    int32_t       * dst[3];
    int             n[3];   // 32-bit words
    const float   * work;   // nullptr: work
    int32_t       * out;    // the device's copy of the work flag
    uint32_t      * flag;
    const uint32_t * epoch;
};

struct hx_recv_args {
    const int32_t  * work;
    const uint32_t * flag;
    const uint32_t * epoch;
    uint32_t       * err;
    const float    * res;
    float          * dst;
    int              n;
    uint64_t         timeout; // in hx_now ticks
};

static __global__ void k_host_send(const hx_send_args a) {
    for (int i = 0; i < 3; ++i) {
        for (int j = threadIdx.x; j < a.n[i]; j += blockDim.x) {
            a.dst[i][j] = a.src[i][j];
        }
    }
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const int32_t w = a.work ? (*a.work > 0.5f ? 1 : 0) : 1;
        *a.out = w;
        const uint32_t ep = hx_load(a.epoch);
        __threadfence_system();
        hx_store(a.flag, 2u*ep + (uint32_t) w);
        __threadfence_system();
    }
}

// the wait: one wave, one thread polls the flag and sleeps between the reads (the device stays free for other work and
// other processes); the outcome goes to the send's work word, the copy kernel after it reads that
static __global__ void k_host_wait(const hx_recv_args a) {
    if (threadIdx.x != 0) {
        return;
    }
    int r = 0;
    if (*a.work) {
        const uint32_t ep = hx_load(a.epoch);
        const uint64_t t0 = hx_now();
        for (;;) {
            if (hx_load(a.flag) == ep) {
                r = 1;
                break;
            }
            if (hx_now() - t0 > a.timeout) {
                hx_store(a.err, 1u);
                break;
            }
            hx_pause();
        }
        __threadfence_system();
    }
    *(int32_t *) a.work = r;
}

// the result (or zero) into the device tensor
static __global__ void k_host_copy(const hx_recv_args a) {
    const int ok = *a.work;
    const int stride = blockDim.x*gridDim.x;
    for (int j = blockIdx.x*blockDim.x + threadIdx.x; j < a.n; j += stride) {
        a.dst[j] = ok ? a.res[j] : 0.0f;
    }
}

static uint64_t hx_timeout_ticks(int device) {
    static int64_t ms = -1;
    if (ms < 0) {
        const char * e = getenv("GGML_HOST_XCHG_TIMEOUT_MS");
        ms = e && atoll(e) > 0 ? atoll(e) : 5000;
    }
#if defined(GGML_USE_HIP)
    static int khz[GGML_CUDA_MAX_DEVICES] = {0};
    if (khz[device] == 0) {
        int v = 0;
        if (hipDeviceGetAttribute(&v, hipDeviceAttributeWallClockRate, device) != hipSuccess || v <= 0) {
            (void) hipGetLastError();
            v = 100000; // 100 MHz, the usual rate
        }
        khz[device] = v;
    }
    return (uint64_t) ms * (uint64_t) khz[device];
#elif defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    return (uint64_t) ms * 2000000ull; // clock cycles at ~2 GHz
#else
    GGML_UNUSED(device);
    return (uint64_t) ms * 1000000ull; // ns
#endif
}

void ggml_cuda_op_host_send(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_host_xchg x;
    memcpy(&x, dst->op_params, sizeof(x));
    hx_send_args a = {};
    for (int i = 0; i < 3; ++i) {
        const ggml_tensor * s = dst->src[i];
        if (s) {
            GGML_ASSERT(ggml_is_contiguous(s) && ggml_nbytes(s) % 4 == 0);
            a.src[i] = (const int32_t *) s->data;
            a.dst[i] = (int32_t *) ((char *) x.base + x.off[i]);
            a.n[i]   = (int) (ggml_nbytes(s)/4);
        }
    }
    a.work  = dst->src[3] ? (const float *) dst->src[3]->data : nullptr;
    a.out   = (int32_t *) dst->data;
    a.flag  = (uint32_t *) ((char *) x.base + x.flag);
    a.epoch = x.epoch;
    k_host_send<<<1, 256, 0, ctx.stream()>>>(a);
}

void ggml_cuda_op_host_recv(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    ggml_host_xchg x;
    memcpy(&x, dst->op_params, sizeof(x));
    GGML_ASSERT(dst->type == GGML_TYPE_F32 && ggml_is_contiguous(dst));
    hx_recv_args a = {};
    a.work    = (const int32_t *) dst->src[0]->data;
    a.flag    = (const uint32_t *) ((const char *) x.base + x.flag);
    a.epoch   = x.epoch;
    a.err     = (uint32_t *) ((char *) x.base + x.err);
    a.res     = (const float *) ((const char *) x.base + x.off[0]);
    a.dst     = (float *) dst->data;
    a.n       = (int) ggml_nelements(dst);
    a.timeout = hx_timeout_ticks(ctx.device);
    k_host_wait<<<1, 32, 0, ctx.stream()>>>(a);
    const int nblocks = std::max(1, std::min(64, (a.n + 255)/256));
    k_host_copy<<<nblocks, 256, 0, ctx.stream()>>>(a);
}

void * ggml_cuda_host_xchg_alloc(int device, size_t size) {
    ggml_cuda_set_device(device);
    void * ptr = nullptr;
#if defined(GGML_USE_HIP)
    // fine-grained: a running kernel sees the host's writes and the host sees the kernel's
    hipError_t err = hipHostMalloc(&ptr, size, hipHostMallocMapped | hipHostMallocCoherent | hipHostMallocPortable);
#else
    cudaError_t err = cudaHostAlloc(&ptr, size, cudaHostAllocMapped | cudaHostAllocPortable);
#endif
    if (err != cudaSuccess || ptr == nullptr) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: no exchange memory of %.1f MiB: %s\n", __func__, size / 1048576.0, cudaGetErrorString(err));
        return nullptr;
    }
    void * dptr = nullptr;
    if (cudaHostGetDevicePointer(&dptr, ptr, 0) != cudaSuccess || dptr != ptr) {
        (void) cudaGetLastError();
        GGML_LOG_WARN("%s: the device addresses the exchange memory with another pointer, not used\n", __func__);
        CUDA_CHECK(cudaFreeHost(ptr));
        return nullptr;
    }
    memset(ptr, 0, size);
    return ptr;
}

void ggml_cuda_host_xchg_free(void * ptr) {
    if (ptr) {
        CUDA_CHECK(cudaFreeHost(ptr));
    }
}
