// Link with the runtime objects and HIP shared library. Interpose HIP storage
// with host allocations so teardown can be checked without opening a device.
#include "runtime_internal.hpp"
#include <hip/hip_runtime.h>

#include <cstdio>
#include <cstdlib>

using namespace hmrt;
#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::abort(); } } while (0)

namespace {
struct Allocation {
    std::vector<uint8_t> bytes;
    bool freed = false;
    explicit Allocation(size_t size) : bytes(size, 0x5a) {}
};
std::vector<Allocation> allocations;
bool pending;
void *storage(size_t bytes) {
    return allocations.emplace_back(bytes).bytes.data();
}
}

extern "C" hipError_t hipMemsetAsync(void *ptr, int value, size_t n, hipStream_t) {
    CHECK(value == 0);
    std::memset(ptr, value, n);
    pending = true;
    return hipSuccess;
}
extern "C" hipError_t hipStreamSynchronize(hipStream_t) {
    pending = false;
    return hipSuccess;
}
extern "C" hipError_t hipFree(void *ptr) {
    CHECK(!pending);
    for (auto &a : allocations) {
        if (a.bytes.data() != ptr) continue;
        CHECK(!a.freed);
        CHECK(std::all_of(a.bytes.begin(), a.bytes.end(), [](auto byte) { return !byte; }));
        a.freed = true;
        return hipSuccess;
    }
    std::abort();
}
extern "C" hipError_t hipHostFree(void *ptr) { return hipFree(ptr); }

int main() {
    for (unsigned rank = 0; rank < 3; ++rank) {
        hm_engine e;
        e.cfg.rank = rank;
        e.ws = static_cast<uint8_t *>(storage(size_t(kMaxRows)*kHidden*2));
        e.img_embed = reinterpret_cast<uint16_t *>(e.ws);
        e.vision_scratch_bytes = 4096;
        e.vision_scratch = storage(e.vision_scratch_bytes);
        e.vision_cache.capacity = 2;
        e.vision_cache.data = static_cast<uint16_t *>(storage(2*kVisionSlotBytes));
        e.vision_upload = storage(kVisionUploadBytes);
        e.gather_buf = static_cast<uint8_t *>(storage(kGatherBytes));
        e.pending_images[9].emplace_back().bytes = {1,2,3};
        workspace_free(e);
        CHECK(!e.img_embed && !e.vision_scratch && !e.vision_scratch_bytes);
        CHECK(e.pending_images.empty());
        CHECK(std::all_of(allocations.begin(), allocations.end(), [](auto &a) { return a.freed; }));
        workspace_free(e);
        allocations.clear();
    }
    std::puts("vision lifecycle passed on all ranks");
}
