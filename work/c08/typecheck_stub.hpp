// Host typecheck stubs. NOT a HIP build: no device code, no ROCm runtime, no
// kernel compilation. These declarations exist only so the patched
// index_queries_dist body from reference-v8 forward.cpp can be parsed and
// typechecked by a host compiler. Signatures are copied verbatim from
// /usr/include/hip/hip_runtime_api.h (HIP 7.2.53211).
#pragma once
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <vector>

using hipStream_t = void *;
using hipError_t = int;
constexpr hipError_t hipSuccess = 0;
enum hipMemcpyKind { hipMemcpyHostToHost, hipMemcpyHostToDevice, hipMemcpyDeviceToHost,
                     hipMemcpyDeviceToDevice, hipMemcpyDefault };
hipError_t hipMemcpyAsync(void *dst, const void *src, size_t n, hipMemcpyKind k, hipStream_t s);
hipError_t hipMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch, size_t width,
                            size_t height, hipMemcpyKind kind, hipStream_t stream);
hipError_t hipStreamSynchronize(hipStream_t s);

enum hm_engine_status_t { HM_ENGINE_OK = 0, HM_ENGINE_E_CAPACITY, HM_ENGINE_E_PROTOCOL,
                          HM_ENGINE_E_HIP, HM_ENGINE_E_RDMA, HM_ENGINE_E_LOAD,
                          HM_ENGINE_E_INVALID };

namespace hmrt {
constexpr unsigned kMaxRows = 8192;
constexpr unsigned kMaxSeqSlots = 8;
constexpr int kIndexTopK = 512;
constexpr int kCandidateBlocks = 2048;
constexpr size_t kGatherBytes = size_t(kMaxRows) * 1280u * 2u;
constexpr uint32_t HM_CONTEXT_MAX = 1048576u;

struct hm_context { void *stream; uint32_t *device_error; };
struct RowPlan { uint32_t abs_pos; };
struct Plan { std::vector<RowPlan> rows; };
struct Config { unsigned world_size = 3, rank = 0; };
struct SeqState { std::vector<uint32_t> pages; };
struct BatchEntry { uint32_t row, count, slot; };
struct AttentionBatch { unsigned size = 0; BatchEntry entries[8]{}; };

struct Engine {
    Engine *owner = nullptr;
    Plan plan;
    Config cfg;
    uint8_t *gather_buf = nullptr;
    uint32_t *device_error = nullptr;
    void *stream = nullptr;
    uint32_t *topk_pos = nullptr;
    uint32_t *cand_ids = nullptr;
    std::vector<SeqState *> slot_seq;
    uint32_t kv_page_slot_count = 0;
    std::vector<uint32_t> dist_idx_buf;
    std::atomic<bool> fabric_fatal{false};
};

hm_engine_status_t index_queries_chunk(Engine &e, hm_context ctx, unsigned layer, unsigned base,
                                       unsigned row_first, unsigned count, unsigned n,
                                       unsigned stride, bool compact, bool candidates,
                                       unsigned cap, const AttentionBatch *batch, unsigned slot);
hm_engine_status_t allgather_index_chunk(Engine &lane, const size_t offsets[3],
                                        const size_t bytes[3], uint8_t *wire_buf);
static inline hm_context ctx_of(Engine &e) { return hm_context{e.stream, e.device_error}; }
} // namespace hmrt
