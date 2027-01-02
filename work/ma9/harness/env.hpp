// env.hpp - host-only environment for the ma9 real-caller tests.
//
// Values below are copied from the pinned y15 tree (include/halomesh_engine.h:29-42,
// transport/include/halomesh_transport.h:73,186, runtime/src/runtime_internal.hpp:33-99,142)
// so the real headers under test compile against the same constants and status codes.
// Nothing here is executed from the engine; only declarations and the mock device/fabric.
#pragma once

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <deque>
#include <mutex>
#include <string>
#include <vector>

typedef enum {
    HM_ENGINE_OK = 0,
    HM_ENGINE_E_INVALID = 1,
    HM_ENGINE_E_HIP = 2,
    HM_ENGINE_E_ABI = 3,
    HM_ENGINE_E_RDMA = 4,
    HM_ENGINE_E_LOAD = 5,
    HM_ENGINE_E_BUDGET = 6,
    HM_ENGINE_E_CAPACITY = 7,
    HM_ENGINE_E_TOKENIZER = 8,
    HM_ENGINE_E_PROTOCOL = 9,
    HM_ENGINE_E_NONFINITE = 10
} hm_engine_status_t;

typedef enum { HM_TRANSPORT_OK = 0, HM_TRANSPORT_E_INVALID = 1, HM_TRANSPORT_E_CAPACITY = 2,
               HM_TRANSPORT_E_RDMA = 3 } hm_transport_status_t;

#define HM_RDMA_WORLD_SIZE 3
#define HM_RDMA_LINKS 2
#define HM_RDMA_INLINE_MAX_BYTES 96u
#define HM_RDMA_MODE_ONE_ROUND_FP32 1u
#define HM_RDMA_MODE_TWO_ROUND_FP32 2u
#define HM_RDMA_DTYPE_FP32 4u

typedef struct hm_rdma_collective {
    uint32_t slot, payload_bytes, protocol, mode;
    uint64_t seq;
    uint32_t tail_cols, rows, cols, input_dtype, output_dtype, reserved;
    uint64_t input_bytes, output_bytes;
    void *tx;
    const void *result;
    void *result_storage;
} hm_rdma_collective_t;

typedef struct {
    uint32_t length;
    uint8_t local[HM_RDMA_INLINE_MAX_BYTES];
    uint8_t peer[HM_RDMA_LINKS][HM_RDMA_INLINE_MAX_BYTES];
} hm_rdma_inline_exchange_t;

typedef void *hipStream_t;
typedef int hipError_t;
enum { hipSuccess = 0, hipMemcpyHostToDevice = 1, hipMemcpyDeviceToHost = 2 };

namespace hmrt {
constexpr int kVocab = 129280;
constexpr uint32_t kDspine2Block = 8;
constexpr uint32_t kDspine2Slots = 16;
constexpr uint32_t kDspine2Pass1TopK = 1024;
constexpr size_t kDspine2MaxScores = size_t(kDspine2Slots) * kDspine2Pass1TopK;
constexpr size_t kDspine2MaxTail = size_t(kDspine2Slots) * (kDspine2Block - 1u) * kDspine2Pass1TopK;
constexpr size_t kDspine2ScoresBytes = kDspine2MaxScores * sizeof(float);
constexpr size_t kRdmaMaxPayload = size_t(4096) * 5120 * sizeof(float);
constexpr uint32_t kChunkElems = uint32_t(kRdmaMaxPayload / 4);
constexpr size_t kPrefillModeBytes = 65536;
constexpr uint32_t kDspine2HybridMaxDrafts = 32;
}  // namespace hmrt
