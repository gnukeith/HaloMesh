#pragma once

// CPU-only HIP boundary for vision dispatch tests. Kernel launches are recorded,
// not executed. Copies, scrubs and failure ordering use real host bytes.
#include "runtime_internal.hpp"
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>

#define CHECK(x) do { if (!(x)) { std::fprintf(stderr, "%d: %s\n", __LINE__, #x); std::abort(); } } while (0)

namespace {
unsigned launches, uploads, copies;
bool pending, fail_copy, fail_sync;
void *fail_wipe;
std::vector<const void *> kernels;
const uint8_t png[] = {
    137,80,78,71,13,10,26,10,0,0,0,13,73,72,68,82,0,0,0,1,0,0,0,1,8,2,0,0,0,144,119,83,
    222,0,0,0,15,73,68,65,84,120,1,1,4,0,251,255,0,0,0,0,0,4,0,1,101,
    73,195,96,0,0,0,0,73,69,78,68,174,66,96,130
};

struct Fixture {
    hm_engine e;
    uint32_t error = 0;
    std::vector<uint8_t> scratch, upload;
    std::vector<uint16_t> cache, rows;
    Fixture() : scratch(hmrt::kVisionScratchBytes), upload(hmrt::kVisionUploadBytes),
                cache(hmrt::kVisionSlotBytes/2, 0xfeed), rows(size_t(hmrt::kMaxRows)*hmrt::kHidden, 7) {
        e.device_error_mapped = true;
        e.device_error_host = e.device_error = &error;
        e.vision_upload = upload.data();
        e.vision_scratch = scratch.data();
        e.vision_scratch_bytes = scratch.size();
        e.vision_cache.capacity = 1;
        e.vision_cache.data = cache.data();
        e.img_embed = rows.data();
        auto &w = e.w;
        w.vision_blocks.resize(32);
        w.patch_w_padded = w.vision_full_dev = scratch.data();
        for (auto *v : {&w.patch_b, &w.norm_w, &w.aligner_w1, &w.aligner_w1_b,
                        &w.aligner_w2, &w.aligner_w2_b}) v->full_dev = scratch.data();
        for (auto &b : w.vision_blocks)
            for (auto *v : {&b.wqkv_w, &b.wqkv_b, &b.wo_w, &b.wo_b, &b.mlp_w1, &b.mlp_w2,
                            &b.norm1, &b.norm2}) v->full_dev = scratch.data();
        hm_runtime_image_t im{png, sizeof(png), "image/png", 7, 0};
        CHECK(hm_engine_set_seq_images_scoped(&e, 7, 12, &im, 1) == HM_ENGINE_OK);
    }
};
}

extern "C" hipError_t __hipPushCallConfiguration(dim3, dim3, size_t, hipStream_t) {
    return hipSuccess;
}
extern "C" hipError_t __hipPopCallConfiguration(dim3 *grid, dim3 *block, size_t *mem, hipStream_t *s) {
    *grid = *block = dim3(1);
    *mem = 0;
    *s = nullptr;
    return hipSuccess;
}
extern "C" hipError_t hipLaunchKernel(const void *fn, dim3, dim3, void **, size_t, hipStream_t) {
    ++launches;
    kernels.push_back(fn);
    pending = true;
    return hipSuccess;
}
extern "C" hipError_t hipGetLastError() { return hipSuccess; }
extern "C" hipError_t hipMemsetAsync(void *ptr, int value, size_t n, hipStream_t) {
    CHECK(ptr && !value);
    if (ptr == fail_wipe) return hipErrorInvalidValue;
    std::memset(ptr, value, n);
    pending = true;
    return hipSuccess;
}
extern "C" hipError_t hipStreamSynchronize(hipStream_t) {
    if (fail_sync) return hipErrorInvalidValue;
    pending = false;
    return hipSuccess;
}
extern "C" hipError_t hipMemcpyAsync(void *dst, const void *src, size_t n, hipMemcpyKind kind, hipStream_t) {
    if (kind == hipMemcpyHostToDevice) ++uploads;
    else {
        CHECK(kind == hipMemcpyDeviceToDevice);
        ++copies;
        if (fail_copy) {
            std::memcpy(dst, src, n/2);
            return hipErrorInvalidValue;
        }
    }
    std::memcpy(dst, src, n);
    pending = true;
    return hipSuccess;
}
