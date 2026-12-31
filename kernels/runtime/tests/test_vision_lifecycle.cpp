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
void *reject_wipe;
unsigned fence_number, reject_fence;
unsigned stream_destroys;
int mock_stream;
void *storage(size_t bytes) {
    return allocations.emplace_back(bytes).bytes.data();
}
}

extern "C" hipError_t hipMemsetAsync(void *ptr, int value, size_t n, hipStream_t) {
    CHECK(value == 0);
    if (ptr == reject_wipe) return hipErrorInvalidValue;
    std::memset(ptr, value, n);
    pending = true;
    return hipSuccess;
}
extern "C" hipError_t hipStreamQuery(hipStream_t) { return hipSuccess; }
extern "C" hipError_t hipStreamDestroy(hipStream_t) { ++stream_destroys; return hipSuccess; }
extern "C" hipError_t hipStreamSynchronize(hipStream_t) {
    if (++fence_number == reject_fence) return hipErrorInvalidValue;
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

static void teardown_failures() {
    enum Failure { Vision, Workspace, Pages, VisionFence, FinalFence, MissingStream,
                   MissingWorkspaceSize, MissingPageCount, TooManyPages, MissingVisionSize };
    for (auto fail : {Vision, Workspace, Pages, VisionFence, FinalFence, MissingStream,
                      MissingWorkspaceSize, MissingPageCount, TooManyPages, MissingVisionSize}) {
        hm_engine e;
        e.stream = &mock_stream;
        e.ws_bytes = 128;
        e.ws = static_cast<uint8_t *>(storage(e.ws_bytes));
        e.hip_graphs = true;
        e.kv_page_slot_count = 2;
        e.kv_pages = static_cast<uint8_t *>(storage(3 * size_t(HM_KV_PAGE_BYTES)));
        e.vision_scratch_bytes = 512;
        e.vision_scratch = storage(e.vision_scratch_bytes);
        e.pending_images[7].emplace_back().bytes = {1,2};
        fence_number = stream_destroys = 0;
        switch (fail) {
            case Vision: reject_wipe = e.vision_scratch; break;
            case Workspace: reject_wipe = e.ws; break;
            case Pages: reject_wipe = e.kv_pages; break;
            case VisionFence: reject_fence = 2; break;
            case FinalFence: reject_fence = 3; break;
            case MissingStream: e.stream = nullptr; break;
            case MissingWorkspaceSize: e.ws_bytes = 0; break;
            case MissingPageCount: e.kv_page_slot_count = 0; break;
            case TooManyPages: e.kv_page_slot_count = HM_KV_PAGE_SLOTS + 1; break;
            case MissingVisionSize: e.vision_scratch_bytes = 0; break;
        }
        CHECK(!engine_release_fabric(e));
        CHECK(e.ws && e.kv_pages && e.vision_scratch && !stream_destroys);
        CHECK(std::none_of(allocations.begin(), allocations.end(), [](auto &a) { return a.freed; }));
        CHECK(e.pending_images.empty());
        if (fail == Vision || fail == Workspace || fail == Pages) {
            CHECK(!pending && fence_number == 3);
            for (auto &a : allocations)
                CHECK(std::all_of(a.bytes.begin(), a.bytes.end(),
                    [&](auto b) { return b == (a.bytes.data() == reject_wipe ? 0x5a : 0); }));
        }
        // Test fixture owns the retained bytes. Verify full cleanup with valid metadata.
        reject_fence = 0;
        reject_wipe = nullptr;
        e.stream = &mock_stream;
        e.ws_bytes = 128;
        e.kv_page_slot_count = 2;
        e.vision_scratch_bytes = 512;
        CHECK(workspace_free(e));
        CHECK(stream_destroys == 1);
        CHECK(std::all_of(allocations.begin(), allocations.end(), [](auto &a) { return a.freed; }));
        allocations.clear();
    }
}

int main() {
    teardown_failures();
    for (unsigned rank = 0; rank < 3; ++rank) {
        hm_engine e;
        e.cfg.rank = rank;
        e.stream = &mock_stream;
        e.ws_bytes = size_t(kMaxRows)*kHidden*2;
        e.ws = static_cast<uint8_t *>(storage(e.ws_bytes));
        e.img_embed = reinterpret_cast<uint16_t *>(e.ws);
        e.vision_scratch_bytes = 4096;
        e.vision_scratch = storage(e.vision_scratch_bytes);
        e.vision_cache.capacity = 2;
        e.vision_cache.data = static_cast<uint16_t *>(storage(2*kVisionSlotBytes));
        e.vision_upload = storage(kVisionUploadBytes);
        e.gather_buf = static_cast<uint8_t *>(storage(kGatherBytes));
        e.pending_images[9].emplace_back().bytes = {1,2,3};
        CHECK(workspace_free(e));
        CHECK(!e.img_embed && !e.vision_scratch && !e.vision_scratch_bytes);
        CHECK(e.pending_images.empty());
        CHECK(std::all_of(allocations.begin(), allocations.end(), [](auto &a) { return a.freed; }));
        CHECK(workspace_free(e));
        allocations.clear();
    }
    std::puts("vision lifecycle passed on all ranks");
}
