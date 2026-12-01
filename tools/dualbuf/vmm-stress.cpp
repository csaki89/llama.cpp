// VMM stress test for ROCm (HIP, one source file), the bare pattern without our code. A GPU page fault kills the process,
// so every run is a separate process (vmm-stress.sh).
//   vmm-stress <case> [--sync none|wait|barrier|both] [--wait-ms N] [--chunk-mib N] [--batch N] [--target-gib N] [--barrier-mib N]
//              [--steps] [--timeout S]
// --steps logs every runtime call before and after it (create, reserve, map, set access, first access, unmap, release);
// --timeout S stops the run after S seconds (exit 124) and prints the step it is in and the system call the main thread waits in.
// At the start: the HIP runtime version and its VMM path (rocm7: HIP before 7.14, ROCr maps without a wait; rocm10: HIP 7.14
// or later, libhsakmt maps and waits for a GEM_VA timeline point), the VMM attribute, the granularities, the amdgpu DRM
// interface version, and whether the ROCr checks it before the timeline wait (ROCm/rocm-systems#9820, fix #9821).
// rocm10: hipMemAddressReserve ignores the alignment, an unaligned range is reserved again larger and aligned by hand.
// Every growth step maps --batch chunks (like vmm-stress-impl: one chunk per section, 4 sections), syncs once, and the first GPU
// access right after it is one word per 4 KiB page of the new chunks only (everything prepared before the mapping). Then one word
// per page of every chunk (old and new) is checked on the GPU. The mapping end -> first access time is measured.
// Cases (as in vmm-stress-impl):
//   a  one 9 GiB address range, growth up to --target-gib
//   b  growth, shrink (unmap the upper half), growth again on the same addresses; then the range freed and a new one grown
//   c  the VRAM almost filled with hipMalloc first, then growth
//   d  96 separate address ranges of 32 MiB, one chunk each
//   p  probe: one chunk of the granularity mapped, accessed, unmapped (the smallest repro); then two chunk reservations asked
//      side by side (does the second one land where asked)
// Sync after mapping and before the first access:
//   none     nothing
//   wait     sleep --wait-ms
//   barrier  map a fresh allocation of --barrier-mib through KFD (hipMalloc + hipFree), which waits for the page table updates queued before it
//   both     barrier, then wait
// Build: hipcc -O2 --offload-arch=gfx1030 -o vmm-stress vmm-stress.cpp

#include <hip/hip_runtime.h>

#include <algorithm>
#include <atomic>
#include <cctype>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <dirent.h>
#include <elf.h>
#include <fcntl.h>
#include <link.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#include <unistd.h>

typedef std::chrono::steady_clock clk;

// --steps: every runtime call logged before and after it; the watchdog reports the step the run is in
static bool g_steps = false;
static std::atomic<const char *> g_step{"start"};
static clk::time_point g_step_t0;
static void step_begin(const char * what) {
    g_step = what;
    if (g_steps) {
        g_step_t0 = clk::now();
        printf("    %s ...", what);
        fflush(stdout);
    }
}
static void step_end(hipError_t e) {
    if (g_steps) {
        printf(" %d (%.3f ms)\n", (int) e, std::chrono::duration<double, std::milli>(clk::now() - g_step_t0).count());
        fflush(stdout);
    }
}
#define CHECK(x) do { step_begin(#x); hipError_t e_ = (x); step_end(e_); if (e_ != hipSuccess) { printf("FAIL %s: %s (%d) at line %d\n", #x, hipGetErrorString(e_), (int) e_, __LINE__); fflush(stdout); exit(1); } } while (0)

// --timeout: after S seconds the step, and the system call the main thread is in (an ioctl: its descriptor and request)
static void start_watchdog(int seconds) {
    const long tid = syscall(SYS_gettid);
    std::thread([seconds, tid]() {
        std::this_thread::sleep_for(std::chrono::seconds(seconds));
        printf("\nTIMEOUT after %d s, in the step: %s\n", seconds, g_step.load());
        const std::string task = "/proc/self/task/" + std::to_string(tid);
        std::string wchan, sc;
        std::getline(std::ifstream(task + "/wchan"), wchan);
        std::getline(std::ifstream(task + "/syscall"), sc);
        printf("  main thread: wait channel \"%s\", system call \"%s\"\n", wchan.c_str(), sc.c_str());
        std::istringstream is(sc);
        long nr = -1;
        std::string fd_s, req_s;
        if ((is >> nr >> fd_s >> req_s) && nr == SYS_ioctl) {
            const long fd = strtol(fd_s.c_str(), nullptr, 16);
            const unsigned long req = strtoul(req_s.c_str(), nullptr, 16);
            char link[256] = {};
            const ssize_t n = readlink(("/proc/self/fd/" + std::to_string(fd)).c_str(), link, sizeof(link) - 1);
            printf("  ioctl on fd %ld (%s), request 0x%lx%s\n", fd, n > 0 ? link : "?", req,
                (req & 0xffff) == 0x64ca ? ": DRM_IOCTL_SYNCOBJ_TIMELINE_WAIT (ROCm/rocm-systems#9820)" : "");
        }
        fflush(stdout);
        _exit(124);
    }).detach();
}

// struct drm_version of the kernel uapi (drm.h); only the version numbers are read
struct drm_version_s {
    int    major, minor, patchlevel;
    size_t name_len;
    char * name;
    size_t date_len;
    char * date;
    size_t desc_len;
    char * desc;
};

// the DRM interface version of the render node of a PCI device (or of a descriptor of it the runtime has open); false if unknown
static bool drm_version_of(const std::string & pci, int & major, int & minor) {
    std::string node;
    if (DIR * d = opendir(("/sys/bus/pci/devices/" + pci + "/drm").c_str())) {
        while (const dirent * e = readdir(d)) {
            if (strncmp(e->d_name, "renderD", 7) == 0) {
                node = e->d_name;
                break;
            }
        }
        closedir(d);
    }
    if (node.empty()) {
        return false;
    }
    auto query = [&](int fd) {
        drm_version_s v = {};
        if (ioctl(fd, _IOWR('d', 0x00, drm_version_s), &v) != 0) {
            return false;
        }
        major = v.major;
        minor = v.minor;
        return true;
    };
    const std::string path = "/dev/dri/" + node;
    const int fd = open(path.c_str(), O_RDWR | O_CLOEXEC);
    if (fd >= 0) {
        const bool ok = query(fd);
        close(fd);
        return ok;
    }
    bool ok = false;
    if (DIR * d = opendir("/proc/self/fd")) {
        while (const dirent * e = readdir(d)) {
            char link[256];
            const ssize_t n = readlink(("/proc/self/fd/" + std::string(e->d_name)).c_str(), link, sizeof(link) - 1);
            if (n > 0 && path == std::string(link, n) && query(atoi(e->d_name))) {
                ok = true;
                break;
            }
        }
        closedir(d);
    }
    return ok;
}

// 1 if the loaded libhsa-runtime64 imports drmGetVersion (the fix #9821 is its only user), 0 if not, -1 if unknown; its path
static int rocr_timeline_gate(std::string & path) {
    dl_iterate_phdr([](dl_phdr_info * info, size_t, void * data) -> int {
        if (info->dlpi_name && strstr(info->dlpi_name, "libhsa-runtime64")) {
            *(std::string *) data = info->dlpi_name;
            return 1;
        }
        return 0;
    }, &path);
    FILE * f = path.empty() ? nullptr : fopen(path.c_str(), "rb");
    if (!f) {
        return -1;
    }
    auto read_at = [&](void * dst, size_t size, uint64_t off) {
        return fseek(f, (long) off, SEEK_SET) == 0 && fread(dst, 1, size, f) == size;
    };
    int res = -1;
    Elf64_Ehdr eh;
    if (read_at(&eh, sizeof(eh), 0) && memcmp(eh.e_ident, ELFMAG, SELFMAG) == 0 && eh.e_ident[EI_CLASS] == ELFCLASS64 &&
        eh.e_shentsize == sizeof(Elf64_Shdr)) {
        std::vector<Elf64_Shdr> sh(eh.e_shnum);
        if (read_at(sh.data(), sh.size()*sizeof(Elf64_Shdr), eh.e_shoff)) {
            for (const Elf64_Shdr & s : sh) {
                if (s.sh_type != SHT_DYNSYM || s.sh_link >= sh.size() || s.sh_entsize != sizeof(Elf64_Sym)) {
                    continue;
                }
                std::vector<Elf64_Sym> syms(s.sh_size / sizeof(Elf64_Sym));
                std::vector<char> str(sh[s.sh_link].sh_size + 1, 0);
                if (!read_at(syms.data(), syms.size()*sizeof(Elf64_Sym), s.sh_offset) ||
                    !read_at(str.data(), str.size() - 1, sh[s.sh_link].sh_offset)) {
                    break;
                }
                res = 0;
                for (const Elf64_Sym & y : syms) {
                    if (y.st_name < str.size() - 1 && strcmp(str.data() + y.st_name, "drmGetVersion") == 0) {
                        res = y.st_shndx == SHN_UNDEF ? 1 : -1;
                        break;
                    }
                }
                break;
            }
        }
    }
    fclose(f);
    return res;
}

static const size_t MiB  = 1ull << 20;
static const size_t PAGE = 4096;

// one word per page: word = page index ^ seed
__global__ void k_mark(char * base, size_t n_pages, uint32_t seed) {
    for (size_t i = blockIdx.x*(size_t) blockDim.x + threadIdx.x; i < n_pages; i += (size_t) gridDim.x*blockDim.x) {
        *(uint32_t *) (base + i*PAGE) = (uint32_t) i ^ seed;
    }
}

__global__ void k_check(const char * base, size_t n_pages, uint32_t seed, unsigned long long * bad) {
    for (size_t i = blockIdx.x*(size_t) blockDim.x + threadIdx.x; i < n_pages; i += (size_t) gridDim.x*blockDim.x) {
        if (*(const uint32_t *) (base + i*PAGE) != ((uint32_t) i ^ seed)) {
            atomicAdd(bad, 1ull);
        }
    }
}

struct chunk {
    char * ptr;
    size_t size;
    hipMemGenericAllocationHandle_t handle;
    uint32_t seed;
};

static std::string sync_mode = "both";
static int    wait_ms      = 5;
static size_t barrier_size = 4*MiB;
static size_t align_       = 2*MiB;
static int    dev          = 0;
static unsigned long long * bad_counter = nullptr;
static double gap_max   = 0; // mapping end -> first access (ms)
static double sync_max  = 0; // of which the sync
static double other_max = 0; // the rest (must be ~0)
static bool   rocm10    = false; // HIP 7.14 or later (TheRock 7.14, ROCm 10.x): the rocm10 path
static std::map<char *, std::pair<void *, size_t>> realigned; // rocm10: aligned base -> the larger reservation it is in

// VRAM in use, from sysfs (the card with the most VRAM); 0 if not readable
static size_t vram_used() {
    size_t best_total = 0, used = 0;
    for (int c = 0; c < 16; ++c) {
        const std::string base = "/sys/class/drm/card" + std::to_string(c) + "/device/";
        std::ifstream ft(base + "mem_info_vram_total"), fu(base + "mem_info_vram_used");
        size_t t = 0, u = 0;
        if ((ft >> t) && (fu >> u) && t > best_total) {
            best_total = t;
            used = u;
        }
    }
    return used;
}

static void report_vram(const char * what) {
    size_t free_b = 0, total_b = 0;
    CHECK(hipMemGetInfo(&free_b, &total_b));
    printf("  VRAM %-36s used(sysfs) %6zu MiB, hipMemGetInfo free %6zu of %6zu MiB\n", what, vram_used()/MiB, free_b/MiB, total_b/MiB);
    fflush(stdout);
}

// poll the sysfs VRAM until it is at most limit; the time it took in ms, -1 if not within 3 s
static int wait_vram_below(size_t limit) {
    const auto t0 = clk::now();
    for (;;) {
        const int ms = (int) std::chrono::duration_cast<std::chrono::milliseconds>(clk::now() - t0).count();
        if (vram_used() <= limit) {
            return ms;
        }
        if (ms > 3000) {
            return -1;
        }
        std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
}

static void wait_mapped() {
    if (sync_mode == "barrier" || sync_mode == "both") {
        void * p = nullptr;
        step_begin("barrier hipMalloc");
        const hipError_t e = hipMalloc(&p, barrier_size);
        step_end(e);
        if (e == hipSuccess) {
            step_begin("barrier hipFree");
            step_end(hipFree(p));
        } else {
            (void) hipGetLastError();
        }
    }
    if (sync_mode == "wait" || sync_mode == "both") {
        std::this_thread::sleep_for(std::chrono::milliseconds(wait_ms));
    }
}

static chunk map_chunk(char * ptr, size_t size, uint32_t seed) {
    hipMemAllocationProp prop = {};
    prop.type          = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id   = dev;
    hipMemGenericAllocationHandle_t h;
    CHECK(hipMemCreate(&h, size, &prop, 0));
    CHECK(hipMemMap(ptr, size, 0, h, 0));
    hipMemAccessDesc access = {};
    access.location.type = hipMemLocationTypeDevice;
    access.location.id   = dev;
    access.flags         = hipMemAccessFlagsProtReadWrite;
    CHECK(hipMemSetAccess(ptr, size, &access, 1));
    return { ptr, size, h, seed };
}

static void unmap_chunk(const chunk & c) {
    CHECK(hipMemUnmap(c.ptr, c.size));
    CHECK(hipMemRelease(c.handle));
}

// one word per page of every chunk, on the GPU
static void check_all(const std::vector<chunk> & chunks, const char * what) {
    CHECK(hipMemset(bad_counter, 0, sizeof(*bad_counter)));
    for (const auto & c : chunks) {
        k_check<<<256, 256>>>(c.ptr, c.size/PAGE, c.seed, bad_counter);
    }
    CHECK(hipGetLastError());
    CHECK(hipDeviceSynchronize());
    unsigned long long bad = 0;
    CHECK(hipMemcpy(&bad, bad_counter, sizeof(bad), hipMemcpyDeviceToHost));
    if (bad != 0) {
        printf("FAIL: %llu wrong page words (%s)\n", bad, what);
        fflush(stdout);
        exit(1);
    }
}

// map the chunks at the given addresses, sync once, then immediately mark their pages (the first access), then check everything
static void map_batch(std::vector<chunk> & chunks, const std::vector<char *> & ptrs, size_t chunk_size, uint32_t seed) {
    const size_t first = chunks.size();
    chunks.reserve(chunks.size() + ptrs.size());
    for (char * p : ptrs) {
        chunks.push_back(map_chunk(p, chunk_size, seed));
    }
    const auto t_mapped = clk::now();
    wait_mapped();
    const auto t_synced = clk::now();
    step_begin("first access (k_mark launches)");
    for (size_t i = first; i < chunks.size(); ++i) {
        k_mark<<<256, 256>>>(chunks[i].ptr, chunk_size/PAGE, seed);
    }
    const auto t_access = clk::now();
    step_end(hipSuccess);
    // the launch time of the first kernel is counted with the rest: the bound is conservative
    const double gap   = std::chrono::duration<double, std::milli>(t_access - t_mapped).count();
    const double syncd = std::chrono::duration<double, std::milli>(t_synced - t_mapped).count();
    gap_max   = std::max(gap_max, gap);
    sync_max  = std::max(sync_max, syncd);
    other_max = std::max(other_max, gap - syncd);
    CHECK(hipGetLastError());
    check_all(chunks, "after a growth");
}

// grow a contiguous range from offset to total, batch chunks per step
static void grow(std::vector<chunk> & chunks, char * base, size_t & offset, size_t total, size_t chunk_size, int batch, uint32_t seed) {
    std::vector<char *> ptrs;
    while (offset < total) {
        ptrs.clear();
        for (int b = 0; b < batch && offset < total; ++b) {
            ptrs.push_back(base + offset);
            offset += chunk_size;
        }
        map_batch(chunks, ptrs, chunk_size, seed++);
    }
}

static void * reserve(size_t size) {
    void * base = nullptr;
    CHECK(hipMemAddressReserve(&base, size, align_, nullptr, 0));
    if (rocm10 && (uintptr_t) base % align_ != 0) {
        // the runtime ignores the alignment: a larger range, aligned inside
        CHECK(hipMemAddressFree(base, size));
        void * big = nullptr;
        CHECK(hipMemAddressReserve(&big, size + align_, align_, nullptr, 0));
        base = (void *) (((uintptr_t) big + align_ - 1) / align_ * align_);
        realigned[(char *) base] = { big, size + align_ };
        printf("  the reservation was not aligned to %zu: aligned inside a larger one (%p -> %p)\n", align_, big, base);
    }
    return base;
}

static void release_range(void * base, size_t size) {
    auto it = realigned.find((char *) base);
    if (it != realigned.end()) {
        CHECK(hipMemAddressFree(it->second.first, it->second.second));
        realigned.erase(it);
        return;
    }
    CHECK(hipMemAddressFree(base, size));
}

static void unmap_all(std::vector<chunk> & chunks) {
    CHECK(hipDeviceSynchronize());
    for (const auto & c : chunks) {
        unmap_chunk(c);
    }
    chunks.clear();
}

int main(int argc, char ** argv) {
    if (argc < 2 || strlen(argv[1]) != 1 || ((argv[1][0] < 'a' || argv[1][0] > 'd') && argv[1][0] != 'p')) {
        printf("usage: %s <a|b|c|d|p> [--sync none|wait|barrier|both] [--wait-ms N] [--chunk-mib N] [--batch N] [--target-gib N] [--barrier-mib N] [--steps] [--timeout S]\n", argv[0]);
        return 2;
    }
    const char cs = argv[1][0];
    size_t chunk_mib = 64;
    int    batch     = 4;
    size_t target    = 6ull << 30;
    int    timeout_s = 0;
    for (int i = 2; i < argc; ++i) {
        const std::string a = argv[i];
        if (a == "--steps") { g_steps = true; continue; }
        if (i + 1 >= argc) { printf("option %s needs a value\n", a.c_str()); return 2; }
        const char * v = argv[++i];
        if (a == "--sync") { sync_mode = v; }
        else if (a == "--wait-ms") { wait_ms = atoi(v); }
        else if (a == "--chunk-mib") { chunk_mib = (size_t) atoi(v); }
        else if (a == "--batch") { batch = std::max(1, atoi(v)); }
        else if (a == "--target-gib") { target = (size_t) atoi(v) << 30; }
        else if (a == "--barrier-mib") { barrier_size = (size_t) atoi(v)*MiB; }
        else if (a == "--timeout") { timeout_s = atoi(v); }
        else { printf("unknown option %s\n", a.c_str()); return 2; }
    }
    if (timeout_s > 0) {
        start_watchdog(timeout_s);
    }
    CHECK(hipSetDevice(dev));
    hipMemAllocationProp prop = {};
    prop.type          = hipMemAllocationTypePinned;
    prop.location.type = hipMemLocationTypeDevice;
    prop.location.id   = dev;
    size_t gran_rec = 0, gran_min = 0;
    CHECK(hipMemGetAllocationGranularity(&gran_rec, &prop, hipMemAllocationGranularityRecommended));
    CHECK(hipMemGetAllocationGranularity(&gran_min, &prop, hipMemAllocationGranularityMinimum));
    align_ = std::max<size_t>(align_, gran_rec);
    {
        int hip_ver = 0, vmm = 0, drm_major = -1, drm_minor = -1;
        CHECK(hipRuntimeGetVersion(&hip_ver));
        CHECK(hipDeviceGetAttribute(&vmm, hipDeviceAttributeVirtualMemoryManagementSupported, dev));
        rocm10 = hip_ver >= 71400000;
        char pci[32] = {};
        if (hipDeviceGetPCIBusId(pci, sizeof(pci), dev) == hipSuccess) {
            std::string id(pci);
            std::transform(id.begin(), id.end(), id.begin(), [](unsigned char c) { return (char) tolower(c); });
            (void) drm_version_of(id, drm_major, drm_minor);
        }
        std::string rocr;
        const int gate = rocr_timeline_gate(rocr);
        printf("runtime: HIP %d.%d.%d, VMM attribute %d, granularity minimum %zu, recommended %zu; path %s\n", hip_ver / 10000000,
            (hip_ver / 100000) % 100, hip_ver % 100000, vmm, gran_min, gran_rec,
            rocm10 ? "rocm10 (HIP 7.14 or later: libhsakmt maps and waits for a GEM_VA timeline point)" : "rocm7 (HIP before 7.14: ROCr maps without a wait)");
        printf("runtime: amdgpu DRM interface %s; %s: %s\n",
            drm_major >= 0 ? (std::to_string(drm_major) + "." + std::to_string(drm_minor)).c_str() : "unknown", rocr.empty() ? "libhsa-runtime64 not found" : rocr.c_str(),
            gate == 1 ? "imports drmGetVersion (the timeline wait is gated on DRM 3.64, fix #9821)" :
            gate == 0 ? "no drmGetVersion import (no fix #9821)" : "unknown whether it has the fix #9821");
        if (rocm10 && gate == 0 && drm_major >= 0 && (drm_major < 3 || (drm_major == 3 && drm_minor < 64))) {
            printf("WARNING: this ROCr waits for a VM timeline point the DRM interface %d.%d (before 3.64) does not signal: hipMemSetAccess is expected to hang (ROCm/rocm-systems#9820)\n",
                drm_major, drm_minor);
        }
        fflush(stdout);
    }
    const size_t chunk_size = chunk_mib*MiB;
    CHECK(hipMalloc(&bad_counter, sizeof(*bad_counter)));
    // load the kernels before the first mapping
    k_mark<<<1, 1>>>((char *) bad_counter, 0, 0);
    k_check<<<1, 1>>>((const char *) bad_counter, 0, 0, bad_counter);
    CHECK(hipDeviceSynchronize());

    size_t free_b = 0, total_b = 0;
    CHECK(hipMemGetInfo(&free_b, &total_b));
    target = std::min<size_t>(target, free_b > (1ull << 30) ? free_b - (1ull << 30) : free_b/2);
    target -= target % (chunk_size*batch);
    printf("case %c: sync %s, wait %d ms, barrier %zu MiB, chunk %zu MiB, batch %d, target %zu MiB (granularity %zu)\n",
        cs, sync_mode.c_str(), wait_ms, barrier_size/MiB, chunk_mib, batch, target/MiB, gran_rec);
    report_vram("at start");
    const size_t vram0 = vram_used();
    const auto t_start = clk::now();

    std::vector<chunk> chunks;
    size_t offset = 0;
    if (cs == 'a') {
        const size_t range = 9ull << 30;
        char * base = (char *) reserve(range);
        grow(chunks, base, offset, target, chunk_size, batch, 0x1000u);
        report_vram("grown");
        unmap_all(chunks);
        release_range(base, range);
    } else if (cs == 'b') {
        const size_t range = 9ull << 30;
        const size_t full  = std::min<size_t>(target, 3ull << 30) / chunk_size * chunk_size;
        char * base = (char *) reserve(range);
        grow(chunks, base, offset, full, chunk_size, batch, 0x2000u);
        report_vram("grown");
        // shrink: unmap the upper half, the lower half keeps its data
        const size_t keep = chunks.size()/2;
        CHECK(hipDeviceSynchronize());
        for (size_t i = keep; i < chunks.size(); ++i) {
            unmap_chunk(chunks[i]);
        }
        chunks.resize(keep);
        report_vram("shrunk (same address range)");
        check_all(chunks, "the kept half after the shrink");
        // grow again on the same addresses
        offset = keep*chunk_size;
        grow(chunks, base, offset, full, chunk_size, batch, 0x3000u);
        report_vram("grown again on the same addresses");
        const size_t vram_grown = vram_used();
        unmap_all(chunks);
        release_range(base, range);
        const int ms = vram0 ? wait_vram_below(vram_grown - (vram_grown - std::min(vram_grown, vram0))/2) : 0;
        if (ms < 0) {
            report_vram("whole range freed");
            printf("FAIL: the VRAM of the freed range did not come back within 3 s\n");
            return 1;
        }
        printf("  the VRAM of the freed range came back in %d ms\n", ms);
        // the way the KV shrinks: a new address range
        char * base2 = (char *) reserve(range);
        offset = 0;
        grow(chunks, base2, offset, full/2 - (full/2) % chunk_size, chunk_size, batch, 0x4000u);
        report_vram("new range grown");
        unmap_all(chunks);
        release_range(base2, range);
    } else if (cs == 'p') {
        // the smallest repro: one chunk mapped, accessed (written and checked), unmapped, released
        const size_t c = align_;
        char * base = (char *) reserve(c);
        map_batch(chunks, { base }, c, 0x7000u);
        unmap_all(chunks);
        release_range(base, c);
        // two chunk reservations side by side, at a free place (the per-chunk layout of the rocm7 path)
        char * at = (char *) reserve(2*c);
        release_range(at, 2*c);
        void * r0 = nullptr;
        void * r1 = nullptr;
        CHECK(hipMemAddressReserve(&r0, c, 0, at, 0));
        CHECK(hipMemAddressReserve(&r1, c, 0, at + c, 0));
        const char * guard = getenv("HSA_SVM_GUARD_PAGES");
        printf("  side by side: asked %p and %p, got %p and %p: %s (HSA_SVM_GUARD_PAGES %s)\n", (void *) at, (void *) (at + c), r0, r1,
            r0 == at && r1 == at + c ? "both where asked" : "not where asked", guard ? guard : "unset");
        CHECK(hipMemAddressFree(r1, c));
        CHECK(hipMemAddressFree(r0, c));
    } else if (cs == 'c') {
        // fill the VRAM with hipMalloc, leaving room for the growth and a margin
        const size_t grow_size = std::min<size_t>(1ull << 30, target) / chunk_size * chunk_size;
        std::vector<void *> filler;
        size_t filled = 0;
        for (;;) {
            CHECK(hipMemGetInfo(&free_b, &total_b));
            if (free_b < grow_size + 512*MiB + 256*MiB) {
                break;
            }
            void * p = nullptr;
            if (hipMalloc(&p, 256*MiB) != hipSuccess) {
                (void) hipGetLastError();
                break;
            }
            CHECK(hipMemset(p, 1, 256*MiB));
            filler.push_back(p);
            filled += 256*MiB;
        }
        CHECK(hipDeviceSynchronize());
        printf("  filler: %zu MiB with hipMalloc\n", filled/MiB);
        report_vram("after the filler");
        const size_t range = 9ull << 30;
        char * base = (char *) reserve(range);
        grow(chunks, base, offset, grow_size, chunk_size, batch, 0x5000u);
        report_vram("grown");
        unmap_all(chunks);
        release_range(base, range);
        for (void * p : filler) {
            CHECK(hipFree(p));
        }
    } else {
        // separate address ranges, batch of them per step
        const size_t per_size = 32*MiB;
        const size_t chunk_d  = std::min<size_t>(chunk_size, per_size);
        std::vector<char *> ranges;
        for (int s = 0; s < 96; ++s) {
            ranges.push_back((char *) reserve(per_size));
        }
        std::vector<char *> ptrs;
        for (size_t s = 0; s < ranges.size(); s += batch) {
            ptrs.assign(ranges.begin() + s, ranges.begin() + std::min(ranges.size(), s + batch));
            map_batch(chunks, ptrs, chunk_d, 0x6000u + (uint32_t) s);
        }
        report_vram("grown");
        unmap_all(chunks);
        for (char * r : ranges) {
            release_range(r, per_size);
        }
    }
    const double run_s = std::chrono::duration<double>(clk::now() - t_start).count();
    printf("  mapping end -> first access: max %.2f ms, of which the sync %.2f ms, anything else at most %.3f ms\n", gap_max, sync_max, other_max);
    CHECK(hipDeviceSynchronize());
    const int ms = vram0 ? wait_vram_below(vram0 + 128*MiB) : 0;
    report_vram("after freeing everything");
    if (ms < 0) {
        printf("FAIL: the VRAM did not come back within 3 s (%zu -> %zu MiB)\n", vram0/MiB, vram_used()/MiB);
        return 1;
    }
    printf("  freed: the VRAM came back in %d ms; run time %.1f s\n", ms, run_s);
    printf("case %c: OK\n", cs);
    return 0;
}
