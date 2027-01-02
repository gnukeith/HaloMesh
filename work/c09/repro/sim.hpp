#pragma once
// Host CPU stub for the HaloMesh dist-index path. NOT a HIP build: no device code,
// no ROCm runtime, no kernel compilation. Hand-declared HIP entry points only.
// The extracted production text is compiled verbatim against these declarations.
#include <algorithm>
#include <array>
#include <atomic>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <string>
#include <utility>
#include <vector>

using hipStream_t = void *;
using hipError_t = int;
constexpr hipError_t hipSuccess = 0;
enum hipMemcpyKind { hipMemcpyHostToHost, hipMemcpyHostToDevice, hipMemcpyDeviceToHost,
                     hipMemcpyDeviceToDevice, hipMemcpyDefault };
hipError_t hipMemcpyAsync(void *dst, const void *src, size_t n, hipMemcpyKind k, hipStream_t s);
hipError_t hipMemcpy2DAsync(void *dst, size_t dpitch, const void *src, size_t spitch,
                            size_t width, size_t height, hipMemcpyKind kind, hipStream_t s);
hipError_t hipStreamSynchronize(hipStream_t s);

enum hm_engine_status_t { HM_ENGINE_OK = 0, HM_ENGINE_E_CAPACITY, HM_ENGINE_E_PROTOCOL,
                          HM_ENGINE_E_HIP, HM_ENGINE_E_RDMA, HM_ENGINE_E_LOAD,
                          HM_ENGINE_E_INVALID };

constexpr unsigned HM_RDMA_WORLD_SIZE = 3;
#define HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS 1u

// Reduced plan types: only the fields the extracted production text reads.
// StepPlan/SlotMeta/RowPlan are NOT the real ones (see REPORT.md limits).
struct RowPlan { uint32_t abs_pos = 0; uint32_t kind = 0; uint32_t flags = 0; };
struct SlotMeta { uint32_t kind = 0; uint32_t total_prompt_tokens = 0; uint32_t late_flags = 0; };
struct StepPlan {
    uint32_t n_image_rows = 0, spec_verify = 0;
    std::vector<SlotMeta> slots;
    std::vector<RowPlan> rows;
};
using PrefixCuts = std::array<uint32_t, 7>;

struct hm_context { void *stream; uint32_t *device_error; };
struct Config { unsigned world_size = 3, rank = 0; };
struct SeqState { std::vector<uint32_t> pages; };
struct BatchEntry { uint32_t row, count, slot; };
struct AttentionBatch { unsigned size = 0; BatchEntry entries[8]{}; };

struct Engine {
    Engine *owner = nullptr;
    StepPlan plan;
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
    bool fabric_ok = true;  // harness-only: stands in for fabric.connected/rdma
};

namespace hmrt {
constexpr unsigned kMaxRows = 8192;
constexpr unsigned kMaxSeqSlots = 8;
constexpr int kIndexTopK = 512;
constexpr int kCandidateBlocks = 2048;
constexpr int kLayers = 40;
constexpr int kWindow = 128;
constexpr unsigned kPrefixTargets = 8;
constexpr int kCandidateLayer = 20;
// Harness wire cap. Smaller than production 10 MiB so a 601-row step still needs
// several chunks in both wire modes. dist_index.hpp's own static_asserts use
// kDefaultWireCapBytes and are unaffected.
constexpr size_t kGatherBytes = 1232000;
constexpr uint32_t HM_CONTEXT_MAX = 1048576u;

hm_engine_status_t index_queries_chunk(Engine &e, hm_context ctx, unsigned layer, unsigned base,
                                       unsigned row_first, unsigned count, unsigned n,
                                       unsigned stride, bool compact, bool candidates,
                                       unsigned cap, const AttentionBatch *batch, unsigned slot);
hm_engine_status_t allgather_index_chunk(Engine &lane, const size_t offsets[HM_RDMA_WORLD_SIZE],
                                         const size_t bytes[HM_RDMA_WORLD_SIZE],
                                         uint8_t *wire_buf);
static inline hm_context ctx_of(Engine &e) { return hm_context{e.stream, e.device_error}; }
} // namespace hmrt

// Per-variant entry points, emitted by extract.py.
struct VariantFns {
    const char *name;
    hm_engine_status_t (*run)(Engine &, unsigned, unsigned, unsigned, unsigned, unsigned,
                              unsigned, unsigned, bool, unsigned, const AttentionBatch *,
                              unsigned, const void *);
    void *(*make_plan)(const StepPlan &, unsigned, unsigned, bool);
    bool (*late_dead)(const void *, unsigned, unsigned);
    size_t (*kHostScratchWords)();
    uint32_t (*kPad)();
    uint32_t (*boundary)(uint32_t, uint32_t);
};
