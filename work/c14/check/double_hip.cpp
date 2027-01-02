// Offline HIP runtime double. Never shipped.
//
// It rejects the defect classes the shared page-descriptor test must not have:
//   * a copy or a descriptor extent that leaves its allocation,
//   * a host read or write of a device pointer (PROT_NONE mappings plus a
//     SIGSEGV handler that names the fault),
//   * a device read before hipDeviceSynchronize,
//   * a launch whose device_error was never read,
//   * a free of an unknown, interior or already freed pointer,
// and it reports leaks and call counts at exit.
#include "hip/hip_runtime_api.h"
#include "double_api.h"

#include <csignal>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <unordered_map>
#include <vector>

#include <sys/mman.h>

namespace {

enum Kind { kMalloc, kFree, kMemcpy, kSync, kCount, kLast, kKinds };

struct Alloc {
    void *base = nullptr;
    size_t bytes = 0;
    std::vector<uint8_t> shadow;
    bool dirty = false;
};

std::unordered_map<void *, Alloc> g_allocs;
unsigned long g_calls[kKinds] = {};
unsigned long g_launches = 0, g_unread = 0, g_error_reads = 0;
const void *g_error_ptr = nullptr;
bool g_synced_since_read = false;
const char *g_fault = nullptr;
unsigned long g_fault_at = 0;
unsigned long g_faults = 0;

[[noreturn]] void violation(const std::string &what) {
    std::fprintf(stderr, "DOUBLE-VIOLATION: %s\n", what.c_str());
    std::fflush(stderr);
    std::_Exit(41);
}

[[noreturn]] void host_touched_device(const void *addr) {
    std::fprintf(stderr, "DOUBLE-VIOLATION: host read or write of device pointer %p\n", addr);
    std::fflush(stderr);
    std::_Exit(42);
}

bool inject(Kind kind, const char *name) {
    unsigned long index = g_calls[kind]++;
    if (!g_fault || std::strcmp(g_fault, name) || index != g_fault_at) return false;
    ++g_faults;
    std::fprintf(stderr, "DOUBLE-FAULT: injected %s at occurrence %lu\n", name, index);
    return true;
}

Alloc *find(const void *p, size_t bytes, const char *what, size_t *offset) {
    const uintptr_t x = reinterpret_cast<uintptr_t>(p);
    for (auto &entry : g_allocs) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(entry.first);
        if (x < base || x >= base + entry.second.bytes) continue;
        const size_t off = x - base;
        if (off + bytes > entry.second.bytes)
            violation(std::string(what) + ": " + std::to_string(bytes) + " bytes at offset " +
                      std::to_string(off) + " leave a " + std::to_string(entry.second.bytes) +
                      " byte allocation");
        *offset = off;
        return &entry.second;
    }
    violation(std::string(what) + ": " + std::to_string(bytes) +
              " bytes at " + std::to_string(x) + " are not inside a live device allocation");
}

bool is_device(const void *p) {
    const uintptr_t x = reinterpret_cast<uintptr_t>(p);
    for (auto &entry : g_allocs) {
        const uintptr_t base = reinterpret_cast<uintptr_t>(entry.first);
        if (x >= base && x < base + entry.second.bytes) return true;
    }
    return false;
}

void segv(int, siginfo_t *info, void *) {
    if (info && is_device(info->si_addr)) host_touched_device(info->si_addr);
    struct sigaction dfl {};
    dfl.sa_handler = SIG_DFL;
    sigaction(SIGSEGV, &dfl, nullptr);
    raise(SIGSEGV);
}

struct Install {
    Install() {
        struct sigaction sa {};
        sa.sa_sigaction = segv;
        sa.sa_flags = SA_SIGINFO;
        sigaction(SIGSEGV, &sa, nullptr);
        if (const char *fault = std::getenv("HM_DOUBLE_FAULT")) {
            // <kind>@<occurrence>
            const char *at = std::strchr(fault, '@');
            static std::string kind = at ? std::string(fault, at - fault) : std::string(fault);
            g_fault = kind.c_str();
            g_fault_at = at ? std::strtoul(at + 1, nullptr, 10) : 0;
        }
    }
} g_install;

struct Audit {
    ~Audit() {
        unsigned long leaks = 0;
        for (auto &entry : g_allocs) leaks += entry.second.bytes ? 1 : 0;
        std::fprintf(stderr,
                     "DOUBLE-AUDIT: calls malloc=%lu free=%lu memcpy=%lu sync=%lu count=%lu\n",
                     g_calls[kMalloc], g_calls[kFree], g_calls[kMemcpy], g_calls[kSync],
                     g_calls[kCount]);
        std::fprintf(stderr, "DOUBLE-AUDIT: launches=%lu error_reads=%lu unread=%lu leaks=%lu\n",
                     g_launches, g_error_reads, g_unread, leaks);
        std::fprintf(stderr, "DOUBLE-AUDIT: faults=%lu\n", g_faults);
    }
} g_audit;

} // namespace

namespace hm_double {

uint8_t *launch_write(const void *device, size_t bytes, const char *what) {
    size_t off = 0;
    Alloc *a = find(device, bytes, what, &off);
    a->dirty = true;
    return a->shadow.data() + off;
}

const uint8_t *launch_read(const void *device, size_t bytes, const char *what) {
    size_t off = 0;
    return find(device, bytes, what, &off)->shadow.data() + off;
}

void note_launch() {
    if (g_synced_since_read && g_unread)
        violation("a launch started before the previous batch's device_error was read");
    ++g_launches;
    ++g_unread;
}

void note_error_pointer(const void *device) { g_error_ptr = device; }

bool mutate(const char *name) {
    static const std::string all =
        std::getenv("HM_DOUBLE_MUTATE") ? std::getenv("HM_DOUBLE_MUTATE") : "";
    return all.find(name) != std::string::npos;
}

} // namespace hm_double

extern "C" {

hipError_t hipMalloc(void **ptr, size_t size) {
    if (inject(kMalloc, "malloc")) return hipErrorOutOfMemory;
    if (!ptr || !size) return hipErrorInvalidValue;
    void *p = mmap(nullptr, size, PROT_NONE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return hipErrorOutOfMemory;
    Alloc a;
    a.base = p;
    a.bytes = size;
    a.shadow.assign(size, 0xa5);
    g_allocs[p] = a;
    *ptr = p;
    return hipSuccess;
}

hipError_t hipFree(void *ptr) {
    // An injected failure deliberately leaves the allocation live so a
    // swallowed status shows up as a leak at exit.
    if (inject(kFree, "free")) return hipErrorUnknown;
    auto it = g_allocs.find(ptr);
    if (it == g_allocs.end()) violation("hipFree of a pointer that is not a live allocation base");
    // A freed mapping can be reused, so drop a stale device_error pointer.
    if (g_error_ptr && is_device(g_error_ptr) && is_device(ptr) &&
        reinterpret_cast<uintptr_t>(g_error_ptr) >= reinterpret_cast<uintptr_t>(ptr) &&
        reinterpret_cast<uintptr_t>(g_error_ptr) <
            reinterpret_cast<uintptr_t>(ptr) + it->second.bytes)
        g_error_ptr = nullptr;
    munmap(it->second.base, it->second.bytes);
    g_allocs.erase(it);
    return hipSuccess;
}

hipError_t hipMemcpy(void *dst, const void *src, size_t sizeBytes, hipMemcpyKind kind) {
    if (inject(kMemcpy, "memcpy")) return hipErrorUnknown;
    size_t off = 0;
    if (kind == hipMemcpyHostToDevice) {
        if (is_device(src)) violation("hipMemcpy host-to-device source is device memory");
        Alloc *a = find(dst, sizeBytes, "hipMemcpy to device", &off);
        if (a->dirty) violation("hipMemcpy to device overwrote a launch that is not synchronized");
        std::memcpy(a->shadow.data() + off, src, sizeBytes);
        return hipSuccess;
    }
    if (kind == hipMemcpyDeviceToHost) {
        if (is_device(dst)) violation("hipMemcpy device-to-host destination is device memory");
        Alloc *a = find(src, sizeBytes, "hipMemcpy to host", &off);
        if (a->dirty) violation("hipMemcpy to host read a buffer before hipDeviceSynchronize");
        if (g_error_ptr && is_device(src) && src == g_error_ptr) {
            ++g_error_reads;
            g_unread = 0;
            g_synced_since_read = false;
        }
        std::memcpy(dst, a->shadow.data() + off, sizeBytes);
        return hipSuccess;
    }
    return hipErrorInvalidValue;
}

hipError_t hipDeviceSynchronize(void) {
    if (inject(kSync, "sync")) return hipErrorUnknown;
    for (auto &entry : g_allocs) entry.second.dirty = false;
    if (g_unread) g_synced_since_read = true;
    return hipSuccess;
}

hipError_t hipGetDeviceCount(int *count) {
    if (inject(kCount, "count")) return hipErrorUnknown;
    if (!count) return hipErrorInvalidValue;
    *count = std::getenv("HM_DOUBLE_NO_DEVICE") ? 0 : 1;
    return hipSuccess;
}

hipError_t hipGetLastError(void) { return hipSuccess; }

const char *hipGetErrorString(hipError_t status) {
    switch (status) {
    case hipSuccess: return "no error";
    case hipErrorInvalidValue: return "invalid argument";
    case hipErrorOutOfMemory: return "out of memory";
    default: return "unknown error";
    }
}

} // extern "C"
