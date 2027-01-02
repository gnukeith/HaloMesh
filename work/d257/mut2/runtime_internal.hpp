#ifndef HM_RUNTIME_INTERNAL_HPP
#define HM_RUNTIME_INTERNAL_HPP

#include "halomesh_runtime.h"
#include "halomesh_kernels.h"
#include "halomesh_kernels_internal.h"
#include "halomesh_hmidx.h"
#include "halomesh_transport.h"
#include "pipeline.hpp"
#include "multirun_ffn_graph.hpp"
#include "../../hip/packed.hpp"

#include <algorithm>
#include <array>
#include <bitset>
#include <atomic>
#include <chrono>
#include <climits>
#include <condition_variable>
#include <cstdint>
#include <cmath>
#include <cstring>
#include <string.h>
#include <memory>
#include <type_traits>
#include <mutex>
#include <span>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

namespace hmrt {

/* Fixed DeepSeek-V4.1-Flash-1214 geometry shared by the reference Python
 * implementation and ops/shard_model.py. */
constexpr int kHidden = 5120;
constexpr int kVocab = 129280;
// Outside all vocabulary shards. Never send this device error marker to a peer.
constexpr uint32_t kPickError = kVocab;
constexpr int kLayers = 40;
constexpr int kHeads = 64;
constexpr int kHeadDim = 512;
constexpr int kRopeDim = 64;
constexpr int kQLora = 1280;
constexpr int kKVDim = 512;
constexpr int kOGroups = 8;
constexpr int kHeadsPerGroup = 8;
constexpr int kGroupRows = 4096;
constexpr int kOLora = 1024;
constexpr int kMoeInter = 2304;
constexpr int kExperts = 384;
constexpr int kTopK = 6;
constexpr int kSharedExperts = 1;
constexpr int kHcMult = 4;
constexpr int kHcDim = kHcMult * kHidden;
constexpr int kWindow = 128;
constexpr int kIndexHeads = 32;
constexpr int kIndexDim = 128;
constexpr int kIndexTopK = 512;
constexpr int kCandidateLayer = 20;
constexpr int kCandidateBlocks = 2048;
constexpr int kCandidateBlock = 8;
constexpr int kEngramLayers[2] = {1, 14};
constexpr int kKvSources[4] = {2, 8, 14, 20};
constexpr int kIndexSources[8] = {2, 8, 14, 20, 24, 28, 32, 36};
constexpr int kMtpLayers = 3;
constexpr int kMtpExperts = 128;
constexpr int kMtpTopK = 3;
constexpr int kMtpBlock = 5;
constexpr unsigned kDflyRows = 6;
constexpr int kDspine2Block = 8;
constexpr unsigned kDspine2Rows = 8;
constexpr uint32_t kDspine2AuxLayers = 4;
constexpr uint32_t kDspine2AuxRank = 1024;
constexpr uint32_t kDspine2CtxRank = 512;
constexpr uint32_t kDspine2CoreK = 8192;
constexpr uint32_t kDspine2TopM = 16;
constexpr uint32_t kDspine2TransRank = 512;
constexpr uint32_t kDspine2SpineDim = 512;
constexpr uint32_t kDspine2SpineHeads = 8;
constexpr uint32_t kDspine2TailInter = 5120;
constexpr uint32_t kDspine2SparseTopK = 768;
constexpr uint32_t kDspine2Pass1TopK = 1024;
constexpr uint32_t kDspine2MaskToken = 128799;
constexpr uint32_t kDspine2Slots = 16;
constexpr uint32_t kDspine2HybridMaxRows = 16;
constexpr uint32_t kDspine2HybridMaxDrafts = kDspine2HybridMaxRows - 1;
constexpr size_t kDspine2MaxP1 = size_t(kDspine2Slots) * kDspine2Block * kDspine2Pass1TopK;
constexpr size_t kDspine2MaxTail = size_t(kDspine2Slots) * (kDspine2Block - 1u) * kDspine2Pass1TopK;
constexpr size_t kDspine2MaxScores = size_t(kDspine2Slots) * kDspine2Pass1TopK;
constexpr size_t kDspine2PktBytes = kDspine2MaxP1 * (sizeof(uint32_t) + sizeof(float));
constexpr size_t kDspine2IdsBytes = kDspine2MaxP1 * sizeof(uint32_t);
constexpr size_t kDspine2ValsBytes = kDspine2MaxP1 * sizeof(float);
constexpr size_t kDspine2TailIdsBytes = kDspine2MaxTail * sizeof(uint32_t);
constexpr size_t kDspine2ScoresBytes = kDspine2MaxScores * sizeof(float);
constexpr size_t kDspine2HostStageBytes =
    kDspine2PktBytes + kDspine2IdsBytes + kDspine2ValsBytes +
    2u * kDspine2TailIdsBytes + kDspine2ScoresBytes;
static_assert(kDspine2HostStageBytes % 4096u == 0u);
constexpr uint32_t kDspine2ContextWidth = kWindow + kDspine2SparseTopK + kDspine2Block;
constexpr float kDspine2BridgeEps = 1e-6f;
constexpr uint32_t kMaxDraftBlock = 8;
constexpr uint32_t kHmidxSections = 5;
constexpr uint32_t kNoiseToken = 128799;
constexpr uint32_t kImageToken = 129264;
constexpr uint32_t kBosId = 0, kEosId = 1, kPadId = 2;
constexpr int kMaxRows = HM_STEP_PREFILL_RING_TOKENS;
constexpr int kMaxSeqSlots = HM_STEP_MAX_SLOTS;
constexpr uint32_t kAttnBatchRows = kMaxRows / 2; // largest collective is 4096 x 5120 FP32
constexpr uint32_t kSpecBatchRows = 576;
/* arg_host_buf holds kMaxRows * 2 uint32_t (65,536 B):
 *   [0, 128)         DecodeState H2D staging
 *   [0, 4,608)       greedy head readback for <= kSpecBatchRows (8 B/row)
 *   [8,192, 65,536)  pinned row metadata for <= kAttnBatchRows (14 B/row)
 *   [32,768, 65,536) post-sync sharded verify h_in/h_out (disjoint for <= 1,755 rows) */
constexpr size_t kDecodeMetaOff = 8192u;
static_assert(kDecodeMetaOff >= size_t(kSpecBatchRows) * 8u);
static_assert(kDecodeMetaOff % alignof(uint32_t) == 0u);
static_assert(kDecodeMetaOff + size_t(kSpecBatchRows) * 14u <=
              size_t(kMaxRows) * sizeof(uint32_t));
static_assert(kDecodeMetaOff + size_t(kAttnBatchRows) * 14u <=
              size_t(kMaxRows) * 2u * sizeof(uint32_t));
constexpr uint32_t kSpecMaxDrafts = 512;
constexpr uint32_t kSpecMaxRows = kSpecMaxDrafts + 1;
/* Adaptive multi-sequence drafting throttles on accepted drafts, not emitted
 * tokens (ema_accept includes the always-emitted bonus token). */
constexpr float kDraftBackoffEma = 1.25f;
constexpr unsigned kDraftBackoffRejects = 3;
constexpr uint16_t kDraftProbeSteps = 4;
constexpr uint32_t kSpecCompMaxRows = kSpecBatchRows;
constexpr uint32_t kDsparkSlots = 64;
constexpr uint32_t kDflySlots = 16;
constexpr uint32_t kSpecQMaxHeadRows = 43104;
constexpr uint32_t kSpecQSlabRows = 64;
constexpr size_t kSpecQLogitsBytes = size_t(kSpecQSlabRows) * kSpecQMaxHeadRows * sizeof(float);
constexpr int kPageTableStride = HM_CONTEXT_MAX / HM_PAGE_TOKENS; /* 8192 */
constexpr int kWindowBytes = HM_WINDOW_BYTES;
constexpr int kMtpStages = 3;
constexpr size_t kGatherBytes = size_t(kAttnBatchRows)*kQLora*2;
// Full-vocabulary FP32 rows that fit one gather buffer and one allgather.
constexpr uint32_t kMaxBatchLogitsRows = uint32_t(kGatherBytes/(size_t(kVocab)*sizeof(float)));
constexpr size_t kRdmaMaxPayload = size_t(kAttnBatchRows) * kHidden * sizeof(float);
static_assert(kRdmaMaxPayload <= HM_RDMA_MAX_PAYLOAD_BYTES && !(kRdmaMaxPayload % 4096));
inline uint32_t bf16_mode(uint32_t n, bool fp32) {
    if (size_t(n) * (fp32 ? 4u : 2u) >= 65536u)
        return fp32 ? HM_RDMA_MODE_PREFILL_RS_BF16_AG : HM_RDMA_MODE_PREFILL_BF16_RS_AG;
    return fp32 ? HM_RDMA_MODE_ONE_ROUND_FP32_TO_BF16 : HM_RDMA_MODE_ONE_ROUND_BF16_TO_BF16;
}
// RDMA registers the host address. The direct producer can use it only if the
// GPU maps the very same range, with transport page alignment.
template<class Allocate, class Map, class Release>
void *coherent_pool(size_t bytes, Allocate allocate, Map map, Release release) {
    if (!bytes) return nullptr;
    void *host = allocate(bytes);
    if (!host) return nullptr;
    if ((uintptr_t(host) % 4096) || map(host) != host) {
        release(host);
        return nullptr;
    }
    return host;
}

// Descending radix order for local vocabulary IDs, breaking ties by lower ID.
#ifndef HM_TIER1_EAGER_FUSIONS
#define HM_TIER1_EAGER_FUSIONS 0
#endif
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline uint64_t shortlist_key(float v, unsigned id) {
    unsigned u = v == 0.f ? 0u : __builtin_bit_cast(uint32_t, v);
    unsigned ordered = u & 0x80000000u ? ~u : u ^ 0x80000000u;
    return (uint64_t(ordered) << 16) | (65535u - id);
}
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline void decode_shortlist_key(uint64_t key, uint32_t col_off, uint32_t &token, float &val) {
    if (key == 0ULL) {
        token = UINT32_MAX;
        val = -INFINITY;
        return;
    }
    const uint32_t local_id = 65535u - static_cast<uint32_t>(key & 0xffffu);
    const uint32_t ordered = static_cast<uint32_t>(key >> 16);
    const uint32_t raw_bits = (ordered & 0x80000000u) ? (ordered ^ 0x80000000u) : ~ordered;
    val = __builtin_bit_cast(float, raw_bits);
    token = col_off + local_id;
}
constexpr uint32_t kSpecSlots = HM_STEP_MAX_SLOTS;
// A run shares its window span. After top-k saturation each query can
// select different keys, so reserve a private 512-entry slice per query.
constexpr uint32_t kAttnBatchWidth = kSpecSlots*(kWindow-1) + kSpecBatchRows*(1+kIndexTopK);
// DualPipe lanes partition the existing attention arena. Only a single
// unsplit multi-sequence batch may use the entire arena at once.
constexpr uint32_t kSoloKvWidth = kAttnBatchWidth/2;
struct UnpackedRows {
    unsigned layer = kLayers, slot = 0, start = 0, count = 0;
    bool update(unsigned next, unsigned seq, unsigned pos, unsigned rows);
};
constexpr uint32_t kAttnLongRowBatch = 64;
// Unselected 64-row chunks keep one rolling window bank: 127 retained rows +
// up to 64 new rows, then private picks. Window slots are absolute pos % 191.
constexpr uint32_t kRollKvRows = kWindow + kAttnLongRowBatch - 1;
inline uint32_t long_attention_rows(uint32_t pos, uint32_t remaining, uint32_t cr) {
    // Preserve the original per-row width while the window or top-k is growing.
    // MLA changes the reduction tile below 16 rows and the prefill kernel above 16.
    uint32_t rows = std::min(remaining, kAttnLongRowBatch);
    if (rows > 32 && (rows <= 48 || pos + 32 < std::max(uint32_t(kWindow), cr * kIndexTopK)))
        return 32;
    return rows;
}
struct LongKvBatch {
    uint32_t pos, cr, rows, window_start, span, max_picks, stride;
    LongKvBatch(uint32_t first, uint32_t remaining, uint32_t ratio)
        : pos(first), cr(ratio), rows(long_attention_rows(pos, remaining, cr)),
          window_start(pos + 1 - std::min<uint32_t>(pos + 1, kWindow)),
          span(pos + rows - window_start),
          max_picks(cr ? std::min<uint32_t>((pos + rows) / cr, kIndexTopK) : 0),
          stride(std::min<uint32_t>(pos + rows, kWindow) + max_picks) {}
    uint32_t slots() const { return span + rows * max_picks; }
    struct Row {
        uint32_t window, windows, selected, picks;
    };
#if defined(__HIP__)
    __attribute__((host, device))
#endif
    Row row(uint32_t i) const {
        uint32_t end = pos + i + 1;
        uint32_t groups = cr == 2 ? end / 2 : (cr ? end : 0);
        uint32_t windows = end < kWindow ? end : kWindow;
        return {end - windows - window_start, windows, span + i * max_picks,
                groups < kIndexTopK ? groups : kIndexTopK};
    }
};
inline uint32_t roll_kv_slots(const LongKvBatch &batch) {
    return kRollKvRows + batch.rows * batch.max_picks;
}
constexpr uint32_t kApplyWoAChunkRows = 2048;
constexpr uint32_t kSeqPageTableTmpRows = 64;
constexpr uint32_t kEngramChunkRows = 256;
constexpr uint32_t kMoeGroupedMaxRows = kAttnBatchRows;
constexpr uint32_t kDedupChunkRows = 64;
constexpr size_t kTmpF32Bytes = 32u * 1024u * 1024u;
constexpr size_t kTmpBf16Bytes = 64u << 20;
constexpr size_t kSeqPageTableTmpBytes = size_t(kSeqPageTableTmpRows) * kPageTableStride * 4u;
constexpr size_t kEngramLayerBytes = size_t(kMaxRows)*8u*HM_ENGRAM_ROW_SLOT_BYTES;
constexpr size_t kEngramLandingBytes = 2u*2u*kEngramLayerBytes; // two jobs, two layers
constexpr size_t kEngramReserve = 256u << 20;
constexpr size_t kTier1BytesPerRow = 384;
constexpr size_t kEngramEmbedBytes = size_t(kEngramChunkRows) * 2048u * 2u;
constexpr size_t kEngramEmbedAllBytes = 3u * kEngramEmbedBytes;
constexpr size_t kEngramKvBytes = size_t(kEngramChunkRows) * 25600u * 2u;
constexpr size_t kEngramPartialF32Bytes = size_t(kEngramChunkRows) * 25600u * sizeof(float);
constexpr size_t kAttnKvBytes =
    size_t(std::max(kAttnBatchWidth,kSpecSlots*(kWindow+kMtpBlock))) * kHeadDim * 2u;
constexpr size_t kAttnIdxBytes = size_t(kAttnBatchWidth) * 4u;
constexpr size_t kAttnIdxBatchBytes = size_t(kAttnBatchRows) * (kWindow + kIndexTopK) * 4u;
static_assert(2*kEngramKvBytes <= kTmpF32Bytes && 2*kEngramKvBytes <= kRdmaMaxPayload,
              "Engram FP32 chunk must fit both tmp_f32 and one RDMA collective");
static_assert(kEngramEmbedAllBytes <= kGatherBytes && kEngramPartialF32Bytes <= kTmpF32Bytes,
              "Engram allgather scratch must fit gather_buf and tmp_f32");
static_assert(size_t(kAttnLongRowBatch) * uint32_t(kWindow + kIndexTopK) * kHeadDim * 2u <=
                  kTmpBf16Bytes,
              "long-context attention KV batch must fit tmp_bf16");
static_assert(size_t(kApplyWoAChunkRows) * (4096u + 1024u) * 2u <= kTmpBf16Bytes,
              "apply_wo_a staging must fit tmp_bf16");
static_assert(size_t(kAttnBatchRows) + uint32_t(kWindow - 1 + kIndexTopK) <=
                  size_t(kAttnBatchWidth),
              "attention batch index width");
constexpr uint32_t kPrefillRing = 2u;
constexpr uint32_t kPlanHeaderWords = 18;
constexpr uint32_t kPlanSlotWords = 27;
constexpr uint32_t kMaxPlanWords = kPlanHeaderWords + kPlanSlotWords*HM_STEP_MAX_SLOTS + 7*kMaxRows;
constexpr unsigned kHeadChunkRows = 256;
constexpr size_t kIndexLogitsBytes = 128u << 20;
static_assert(size_t(kDsparkSlots)*kMtpBlock*43104*4 <= kIndexLogitsBytes);
constexpr size_t kIndexScratchBytes = 36u << 20;
static_assert(kIndexScratchBytes <= kTmpBf16Bytes);
// Pack the live page-table prefix of each row, not an 8192-entry table
// for a 4K prompt. Dense logits bound the maxima and byte mask to 20 MiB.
inline unsigned index_stride(unsigned groups, unsigned cr) {
    return (groups*cr+HM_PAGE_TOKENS-1)/HM_PAGE_TOKENS;
}
inline uint32_t index_chunk_rows(uint32_t n, bool compact, unsigned cr = 1) {
    if (!n || (cr != 1 && cr != 2) || n > HM_CONTEXT_MAX/cr) return 0;
    const uint32_t width = compact ? std::min(n, uint32_t(HM_CANDIDATE_KEYS)) : n;
    const size_t scratch = hm_select_scratch_bytes(1,n,compact);
    if (!scratch) return 0;
    return uint32_t(std::min<size_t>({kAttnBatchRows,kSeqPageTableTmpBytes/(4*index_stride(n,cr)),
                                      kIndexLogitsBytes/(width*4),kIndexScratchBytes/scratch}));
}
inline unsigned index_chunk_step(unsigned count, unsigned cap) {
    if (!count || !cap) return 0;
    const unsigned n_chunks = 1u + (count - 1u) / cap;
    return 1u + (count - 1u) / n_chunks;
}
constexpr size_t kSpecSnapWinBytes = size_t(kLayers) * kWindow * kWindowBytes;
constexpr size_t kJournalBytes = size_t(kLayers) * kSpecBatchRows * kWindowBytes;
constexpr size_t kSpecSnapCompBytes = size_t(3) * 4 * kKVDim * 4;
constexpr size_t kSpecSnapCompSaveOff =
    (kJournalBytes + HM_STEP_MAX_SLOTS*kSpecSnapCompBytes + 255) & ~size_t(255);
constexpr size_t kSpecSnapBytes =
    kSpecSnapCompSaveOff + size_t(3) * 2 * kSpecCompMaxRows * kKVDim * 4;
static_assert(kSpecSnapBytes <= size_t(25) * 1024 * 1024, "spec_snap workspace capacity");
inline float *spec_comp_save_kv(uint8_t *snap, uint32_t cidx) {
    float *base = reinterpret_cast<float *>(snap + kSpecSnapCompSaveOff);
    return base + size_t(cidx) * kSpecCompMaxRows * kKVDim;
}
inline float *spec_comp_save_gate(uint8_t *snap, uint32_t cidx) {
    float *base = reinterpret_cast<float *>(snap + kSpecSnapCompSaveOff) +
                  size_t(3) * kSpecCompMaxRows * kKVDim;
    return base + size_t(cidx) * kSpecCompMaxRows * kKVDim;
}

enum class DType : uint8_t { BF16 = 0, F32 = 1, F8 = 2, I8 = 3, E8M0 = 4, I64 = 5, OTHER = 6 };

struct TensorRef {
    const uint8_t *ptr = nullptr;
    uint64_t bytes = 0;
    DType dtype = DType::OTHER;
    int axis = 0; /* 0 full, 1 row, 2 col, 3 flat */
    uint32_t rows = 0, cols = 0;       /* local 2-D shape (flat: rows=elements) */
    uint32_t glob_rows = 0, glob_cols = 0;
    uint32_t row_off = 0, col_off = 0;
    bool replicated = false;
    bool scale = false;
    bool is_zip3 = false;
    hm_zip3 zip3{};
    hm_scales2 scales2{};
};

inline int compress_ratio(int layer) {
    if (layer < 2 || layer >= kLayers) return 0;
    return layer < 20 ? 2 : 1;
}
inline bool is_kv_source(int layer) { return layer == 2 || layer == 8 || layer == 14 || layer == 20; }
inline bool is_index_source(int layer) {
    return layer == 2 || layer == 8 || layer == 14 || layer == 20 || layer == 24 || layer == 28 ||
           layer == 32 || layer == 36;
}
inline int index_owner(int layer) {
    if (layer < 8) return 2;
    if (layer < 14) return 8;
    if (layer < 20) return 14;
    if (layer < 24) return 20;
    if (layer < 28) return 24;
    if (layer < 32) return 28;
    if (layer < 36) return 32;
    return 36;
}
inline int kv_owner(int layer) {
    if (layer < 8) return 2;
    if (layer < 14) return 8;
    if (layer < 20) return 14;
    return 20;
}
inline bool is_engram_layer(int layer) { return layer == 1 || layer == 14; }

/* Split helpers mirroring ops/shard_model.py. */
void split32_extents(int dim, int out[3]);
int split32_offset(int dim, int rank);
int split_rows_any_offset(int rows, int rank);
void group_alloc(int layer_index, int rank, int *first_group, int *count);
void flat_extents(uint64_t total, uint64_t out[3]);

/* Smallest and cheapest host math helpers, also used by unit tests. */
uint16_t f32_to_bf16(float x);
float bf16_to_f32(uint16_t b);
float yarn_frequency(int layer, int pair);
void rope_freq_batch(int layer, uint32_t pos, float *cos_out, float *sin_out);
float sqrtsoftplus(float x);
void route_topk_ref(const float *logits, const float *bias, int experts, int topk,
                    uint32_t *ids, float *weights);
int plan_image_grid(int width, int height, int *n_llm_h, int *n_llm_w, int *n_vit_h, int *n_vit_w);
void engram_primes_offsets(int layer_idx, uint64_t primes[24], uint64_t offsets[24]);
void engram_hash_row(int layer_idx, const int64_t tokens[4], uint32_t rows_out[24],
                     int64_t pad_id = 2);

/* Deterministic PRNG + sampler used by host tests and distributed collection. */
struct Rng {
    uint64_t state;
    explicit Rng(uint64_t seed) : state(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next();
    double uniform01();
    double exponential();
};
uint32_t sample_logits(const float *logits, int n, float temperature, uint32_t top_k, float top_p,
                       Rng &rng, uint32_t *tie_token = nullptr);
void build_distribution(const float *logits, int n, float temperature, uint32_t top_k,
                        float top_p, std::vector<double> &probs);
uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng);

struct SampleParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0;
    uint64_t seed = 0;
    uint32_t max_tokens = 0;
    uint32_t eos_token_id = kEosId;
    uint32_t flags = 0;
};

struct Tok;

// Zero full retained vector/string capacity without out-of-size UB.
template<class T>
inline void scrub_host_vec(std::vector<T> &v, bool preserve_size = true) {
    static_assert(std::is_trivially_copyable_v<T> && std::is_default_constructible_v<T>);
    const size_t saved = v.size();
    const size_t cap = v.capacity();
    if (cap > 0) {
        v.resize(cap);
        explicit_bzero(v.data(), cap * sizeof(T));
        v.resize(preserve_size ? saved : 0);
    }
}
inline void scrub_host_string(std::string &s) {
    const size_t cap = s.capacity();
    if (cap > 0) {
        s.resize(cap, '\0');
        explicit_bzero(s.data(), cap);
        s.clear();
    }
}

struct ImageStore {
    ImageStore() = default;
    ImageStore(const ImageStore &) = default;
    ImageStore(ImageStore &&) noexcept = default;
    ImageStore &operator=(ImageStore &&) noexcept = default;
    ~ImageStore() {
        scrub_host_vec(bytes, false);
        scrub_host_string(media_type);
        explicit_bzero(vision_key.data(), vision_key.size());
        scope_hash = 0;
        vision_policy = 0;
        has_vision_key = false;
        encoded = false;
        n_llm_h = n_llm_w = n_vit_h = n_vit_w = 0;
        n_llm = 0;
    }

    uint64_t scope_hash = 0;
    std::vector<uint8_t> bytes;
    std::string media_type;
    uint32_t seq_id = 0, image_index = 0;
    bool encoded = false;
    bool has_vision_key = false;
    uint32_t vision_policy = 0;
    std::array<uint8_t, 32> vision_key{};
    int n_llm_h = 0, n_llm_w = 0, n_vit_h = 0, n_vit_w = 0;
    uint32_t embed_row_base = 0;
    int n_llm = 0;
    /* device BF16 aligner output [n_llm, 5120] when encoded */
    void *encoded_dev = nullptr;
    size_t encoded_bytes = 0;
};

// Use the complement on the upper half. Rounding a uniform to float
// before taking log would lose the upper tail or round all the way to one.
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline float gumbel_noise(uint64_t h) {
    if (h >> 63) {
        float v = (float(~h)+.5f)*0x1p-64f;
        float u = 1.f-v;
        // Correct cancellation in 1-v without HIP log1pf's FP64 range reduction.
        return -logf(u == 1.f ? v : -logf(u)*(v/(1.f-u)));
    }
    return -logf(-logf((float(h)+.5f)*0x1p-64f));
}
Rng filtered_rng(uint64_t seed, uint64_t step, uint32_t sequence, uint32_t position);
struct TokenHistory {
    static constexpr uint32_t capacity = 65536;
    std::vector<uint32_t> tokens, previous, latest;
    uint32_t end = 0, begin = 0;
    uint32_t at(uint32_t pos) const { return tokens[pos % capacity]; }
    void append(uint32_t token, bool index = true);
    void scrub() {
        scrub_host_vec(tokens, false);
        scrub_host_vec(previous, false);
        scrub_host_vec(latest, false);
        end = begin = 0;
        explicit_bzero(&key, sizeof(key));
    }
private:
    uint64_t key = 0;
    void grow(uint32_t slot, bool index);
};

constexpr uint32_t kPrefixSlots = 128;
constexpr unsigned kPrefixTargets = 8;
using PrefixPins = std::array<uint64_t,2>;
using PrefixCuts = std::array<uint32_t,kPrefixTargets-1>;
struct Capture { uint32_t end, id; };
constexpr uint32_t kNoPrefix = kPrefixSlots;
constexpr size_t kPrefixDraftOffset = kSpecSnapWinBytes+kSpecSnapCompBytes;
constexpr size_t kPrefixMtpBytes = size_t(kMtpStages)*kWindow*kKVDim*2;
constexpr size_t kDflyWindowBytes = size_t(3)*kWindow*kKVDim*sizeof(uint16_t);
constexpr size_t kPrefixDflyWindow = kPrefixDraftOffset + kHidden*2 + 3*kIndexTopK*4;
constexpr size_t kPrefixDflyBytes = kPrefixDflyWindow - kPrefixDraftOffset + kDflyWindowBytes;
constexpr size_t prefix_bytes(bool dfly) {
    return kPrefixDraftOffset + (dfly ? kPrefixDflyBytes : kPrefixMtpBytes);
}
using PrefixDigest = std::array<uint8_t, 32>;
constexpr unsigned kVisionChunk = 2048;
constexpr size_t kVisionSlotBytes = 1024*kHidden*2;
constexpr size_t kVisionUploadBytes = 10240*608*2;
constexpr size_t kVisionScratchBytes = 13504*10240+18432*1024+39424*kVisionChunk+4096;
constexpr unsigned kVisionLayers = 32;
// step_mu protects this continuation. Never retain a pointer into a sequence
// across a yield. Purge can destroy the owning image at any boundary.
struct VisionStage {
    uint64_t cursor = 0;
    uint32_t seq_id = 0, next = 0, policy = 0;
    int h = 0, w = 0, vh = 0, vw = 0;
    bool has_key = false;
    PrefixDigest key{};
};
struct VisionCache {
    struct Entry {
        PrefixDigest digest{};
        uint64_t used = 0;
        int h = 0, w = 0;
        uint64_t scope_hash = 0;
    };
    std::array<Entry,64> entries{};
    // All readers, producers and purges serialize under step_mu.
    std::array<uint32_t,64> pins{};
    uint64_t epoch = 0;
    uint64_t revoke_seq = 0;
    std::array<uint64_t,64> revoke_scopes{};
    uint32_t capacity = 32;
    uint64_t clock = 0;
    uint16_t *data = nullptr;
    void record_revoke(uint64_t scope) {
        if (!scope) {
            ++epoch;
            return;
        }
        revoke_scopes[revoke_seq % revoke_scopes.size()] = scope;
        ++revoke_seq;
    }
    bool revoked_since(uint64_t since, uint64_t scope) const {
        if (revoke_seq == since) return false;
        if (!scope || revoke_seq < since || revoke_seq - since > revoke_scopes.size())
            return true;
        for (uint64_t s = since; s < revoke_seq; ++s)
            if (revoke_scopes[s % revoke_scopes.size()] == scope) return true;
        return false;
    }
    bool enabled(const ImageStore &img) const { return capacity && img.scope_hash; }
    Entry *lookup(uint64_t scope, const PrefixDigest &digest);
    Entry *victim(uint64_t scope);
    uint16_t *rows(const Entry *slot) const {
        return data + size_t(slot-entries.data())*(kVisionSlotBytes/2);
    }
};
bool vision_key(const ImageStore &image, const PrefixDigest &manifest, unsigned policy, PrefixDigest &key);
struct PrefixKey {
    uint64_t scope = 0;
    PrefixDigest digest{};
    bool operator==(const PrefixKey &) const = default;
};
struct PrefixCheckpoint {
    PrefixKey key;
    uint64_t used = 0;
    std::vector<uint32_t> pages;
    int64_t eng_hist[3] = {-1, -1, -1};
    uint32_t token_end = 0;
    std::vector<uint32_t> tail;
};
struct PromptBaseline {
    uint64_t scope = 0;
    std::vector<PrefixDigest> pages;
};
struct PrefixRequest {
    uint64_t scope = 0;
    uint32_t target = 0, id = kNoPrefix;
    PrefixCuts cuts{};
    bool valid() const;
};
inline uint32_t prefix_target(uint32_t count) {
    return count > 1 ? ((count - 1) / kWindow) * kWindow : 0;
}
PrefixCuts select_cuts(uint32_t count, uint32_t matched, std::span<const uint32_t> boundaries,
                       double budget);
struct Captures {
    std::array<Capture,kPrefixTargets> entries{};
    unsigned size = 0;
    const Capture *begin() const { return entries.data(); }
    const Capture *end() const { return begin()+size; }
};

struct SeqState {
    uint32_t seq_id = 0;
    int slot = -1;
    bool active = false;
    uint32_t processed = 0;
    uint32_t pruned_target = 0;
    PrefixKey prefix;
    uint32_t prefix_start = 0;
    uint32_t prefix_end = 0;
    PrefixCuts cuts{};
    Captures captures;
    bool target(uint32_t pos) const {
        return pos == prefix_end || std::find(cuts.begin(),cuts.end(),pos) != cuts.end();
    }
    uint32_t emitted = 0;
    SampleParams sp;
    bool has_sample = false;
    float *sample_params_host = nullptr;
    /* Host mirror of the paged KV table [kPageTableStride]. */
    std::vector<uint32_t> pages;
    /* Engram n-gram history: last three compressed ids, -1 = DEAD. */
    int64_t eng_hist[3] = {-1, -1, -1};
    uint32_t eng_pos = 0;
    Rng rng{0};
    TokenHistory history;
    std::vector<ImageStore> images;
    std::vector<int> pending_image_order;
    uint32_t next_image = 0;
    bool finished = false;
    uint32_t gen_index = 0;
    uint32_t gen_tokens = 0;
    uint16_t *dfly_prev_x_norm = nullptr;
    int32_t *dfly_prev_topk = nullptr;
    uint32_t dfly_prev_pos = 0;
    bool dfly_prev_valid = false;
    float ema_accept = 3.f;
    bool suffix_hit = false;
    uint16_t reject_streak = 0;
    uint16_t backoff_steps = 0;
    bool backed_off() const {
        // A caller-supplied low EMA with no observed rejection still gets one
        // exploratory draft; real streams always carry rejection evidence.
        return reject_streak >= kDraftBackoffRejects ||
               (reject_streak && ema_accept < kDraftBackoffEma);
    }
    void observe(unsigned rows, unsigned emitted) {
        if (rows <= 1) {
            // Zero-draft steps advance the probe clock while backed off.
            if (backed_off() && backoff_steps < UINT16_MAX) ++backoff_steps;
            return;
        }
        const bool accepted_any = emitted > 1;
        if (accepted_any) {
            reject_streak = 0;
            backoff_steps = 0;
        } else {
            if (reject_streak < UINT16_MAX) ++reject_streak;
            backoff_steps = 0;
        }
        // With one draft, perfect acceptance is censored at two. Counting it
        // as a decline would disable drafting even on a perfect streak.
        if (rows == 2 && emitted == rows && ema_accept > 2.f) return;
        ema_accept += 0.25f*(float(emitted)-ema_accept);
        // One accepted probe is enough evidence to leave full backoff.
        if (accepted_any && ema_accept < kDraftBackoffEma) ema_accept = kDraftBackoffEma;
    }
    uint32_t draft_cap(unsigned active, bool adaptive,
                       unsigned max_active = 3, unsigned multi_k = 2) const {
        if (!adaptive || active <= 1) return kSpecMaxDrafts;
        const bool probe_due = backoff_steps % kDraftProbeSteps == kDraftProbeSteps - 1;
        if (suffix_hit) {
            if (backed_off()) return probe_due ? 1u : 0u;
            return active <= max_active ? kSpecMaxDrafts : 16u;
        }
        if (active > max_active) return 0u;
        unsigned limit = std::min(unsigned(kMaxDraftBlock), multi_k);
        if (!limit) return 0u;
        if (backed_off()) {
            // Probe with one draft every kDraftProbeSteps so a stream that
            // turns repetitive (prose -> code) recovers without guessing.
            return probe_due ? 1u : 0u;
        }
        // ema_accept counts the always-emitted bonus token (1.0 == zero
        // accepted drafts). The batch allocator shares remaining rows by EMA.
        if (ema_accept < 1.75f) return std::min(limit, 1u);
        if (ema_accept <= 2.3f) return std::min(limit, 2u);
        return std::min(limit, std::max(2u, unsigned(ema_accept * 2.f)));
    }
    uint32_t external_source = 0;
    // An offer reserves verification width, but has no token IDs or q yet.
    struct Offer {
        uint64_t step;
        unsigned anchor, count;
        SampleParams sp;
    } offer{};
    unsigned available_drafts() const { return offer.count ? offer.count : pending_draft_count; }
    uint32_t pending_draft_count = 0;
    uint32_t pending_drafts[kSpecCompMaxRows] = {};
    bool pending_q_deterministic = false;
    std::vector<double> pending_q_probs; /* K * kVocab draft distributions */
    struct ShardedQDraft {
        uint16_t slab_row = UINT16_MAX;
        float max_q = 0.f;
        double sum_q = 0.0;
        double q_d = 0.0;
    };
    bool pending_q_sharded = false;
    float pending_q_temp = 0.f;
    uint32_t pending_q_sharded_count = 0;
    ShardedQDraft pending_q_sharded_rows[kMaxDraftBlock]{};
    struct SparseQRow {
        uint32_t count = 0;
        uint32_t ids[kDspine2Pass1TopK]{};
        double probs[kDspine2Pass1TopK]{};
    };
    std::vector<SparseQRow> pending_q_sparse;
    uint32_t sharded_q_count() const { return pending_q_sharded ? pending_q_sharded_count : 0u; }
    std::string pending_utf8;
};

struct DraftRequest {
    SeqState *seq;
    uint32_t anchor;
};
struct DraftQuota {
    unsigned limit = 0, granted = 0;
    float weight = 1.f;
    DraftQuota() = default;
    DraftQuota(const SeqState &s, unsigned k, bool adaptive) : limit(k) {
        if (adaptive) weight = std::max(1.f,s.suffix_hit ? float(k) : s.ema_accept);
    }
};
void allocate_drafts(std::span<DraftQuota> slots, unsigned budget);

template<unsigned N> struct DraftGroup {
    struct Slot {
        unsigned base, count, anchor, slot, pos;
#if defined(__HIP__)
        __attribute__((host, device))
#endif
        unsigned window() const { return pos < kWindow ? pos : kWindow; }
#if defined(__HIP__)
        __attribute__((host, device))
#endif
        unsigned key(unsigned column) const {
            unsigned n = window();
            if (column < n) return (pos-n+column)%kWindow;
            return column < n+count ? kWindow+column-n : UINT32_MAX;
        }
    } slots[N]{};
    unsigned size = 0, rows = 0, width = 0;
};
using DraftBatch = DraftGroup<kSpecSlots>;
using DsparkBatch = DraftGroup<kDsparkSlots>;
static_assert(sizeof(DsparkBatch)+256 <= 4096);

// Depths 0 and 1 are always live. One byte per remaining depth
// identifies the prefix of the sorted batch that needs correction.
struct CorrectionRows {
    static_assert(kDflyRows == 6 && kDflySlots < 256);
    uint32_t live = UINT32_MAX;
#if defined(__HIP__)
    __attribute__((host, device))
#endif
    bool keep(unsigned slot, unsigned depth) const {
        return depth < 2 || slot < ((live >> (8*(depth-2))) & 255u);
    }
};

// Sort by decreasing depth once. The live sequences at every correction
// depth form a prefix. Backbone rows remain six contiguous rows per slot.
struct DflyBatch {
    struct Slot {
        unsigned count, anchor, slot, pos;
        const uint16_t *previous;
        const int32_t *picks;
    } slots[kDflySlots]{};
    unsigned size = 0, noise_rows = 0;
    unsigned rows() const { return size*kDflyRows; }
    bool add(const DraftBatch::Slot &s, const uint16_t *previous, const int32_t *picks) {
        if (size == kDflySlots || !s.count || s.count >= kDflyRows) return false;
        unsigned i = size++;
        while (i && slots[i-1].count < s.count) {
            slots[i] = slots[i-1];
            --i;
        }
        slots[i] = {s.count,s.anchor,s.slot,s.pos,previous,picks};
        noise_rows += s.count;
        return true;
    }
    unsigned live(unsigned depth) const {
        unsigned n = size;
        while (n && slots[n-1].count < depth) --n;
        return n;
    }
    CorrectionRows correction_rows() const {
        if (size && slots[size-1].count == kDflyRows-1) return {};
        CorrectionRows out{0};
        for (unsigned j = 2; j < kDflyRows; ++j)
            out.live |= live(j) << (8*(j-2));
        return out;
    }
    unsigned noise_row(unsigned index) const {
        for (unsigned j = 1; j < kDflyRows; ++j) {
            auto n = live(j);
            if (index < n) return index*kDflyRows+j;
            index -= n;
        }
        return UINT32_MAX;
    }
};
static_assert(sizeof(DflyBatch)+256 <= 4096);
struct Dspine2Batch {
    struct Slot {
        unsigned count, anchor, slot, pos;
        const uint16_t *previous;
        const int32_t *picks;
    } slots[kDspine2Slots]{};
    unsigned size = 0;
    unsigned rows() const { return size * kDspine2Rows; }
    bool add(const DraftBatch::Slot &s, const uint16_t *previous, const int32_t *picks) {
        if (size == kDspine2Slots || !s.count || s.count > kDspine2Block) return false;
        slots[size++] = {s.count, s.anchor, s.slot, s.pos, previous, picks};
        return true;
    }
};
static_assert(sizeof(Dspine2Batch)+256 <= 4096);
struct Dspine2PrevToks {
    uint32_t tok[kDspine2Slots]{};
};
constexpr size_t dfly_partial_bytes(unsigned sequences, unsigned width) {
    return size_t(sequences)*kDflyRows*width*32*4*sizeof(float);
}
struct RowPlan {
    uint32_t seq_id = 0;
    uint32_t abs_pos = 0;
    uint32_t token_id = 0;
    uint32_t kind = 0; /* 0 text, 1 start, 2 image, 3 newline, 4 end */
    uint32_t slot_index = 0;
    uint32_t image_embed_row = UINT32_MAX;
    uint32_t flags = 0; /* bit0 engram valid, bit1 emit logits, bit2 spec verify */
};

struct SlotMeta {
    uint32_t seq_id = 0;
    uint32_t pos = 0;
    uint32_t token_count = 0;
    uint8_t kind = 0;
    uint8_t flags = 0;
    PrefixRequest prefix;
    SampleParams sp;
    uint32_t total_prompt_tokens = 0, late_flags = 0, draft_source = 0, prefix_start = 0;
    bool deferred = false;
};
struct StepPlan {
    uint64_t step_id = 0;
    uint64_t kv_generation = 0;
    PrefixPins prefix_pins{};
    bool pinned(unsigned id) const { return prefix_pins[id/64] & (uint64_t(1) << (id%64)); }
    void pin(unsigned id) { prefix_pins[id/64] |= uint64_t(1) << (id%64); }
    uint32_t flags = 0;
    uint32_t tree_lo = 0, tree_hi = 0;
    uint32_t n_image_rows = 0;
    uint32_t spec_verify = 0;
    uint32_t spec_replay = 0;
    // Each slot owns token_count - 1 drafts at its first row offset. The bonus row is unused.
    uint32_t spec_drafts[kSpecCompMaxRows] = {};
    std::vector<SlotMeta> slots;
    std::vector<RowPlan> rows;
    void clear() {
        rows.clear();
        slots.clear();
        prefix_pins = {};
        step_id = kv_generation = flags = tree_lo = tree_hi = 0;
        n_image_rows = spec_verify = spec_replay = 0;
        std::fill_n(spec_drafts,kSpecCompMaxRows,0);
    }
};

// Project only emitting rows. The prefill can precede, split or follow the decodes.
struct HeadRows {
    unsigned source[kMaxRows], offset[HM_STEP_MAX_SLOTS], size = 0;
    bool greedy = false;
    bool all_greedy = false;
    bool build(const StepPlan &plan) {
        size = 0;
        greedy = false;
        all_greedy = true;
        std::fill_n(offset,HM_STEP_MAX_SLOTS,UINT32_MAX);
        if (plan.slots.size() > HM_STEP_MAX_SLOTS || plan.rows.size() > kMaxRows) return false;
        for (unsigned r = 0; r < plan.rows.size(); ++r) {
            auto &row = plan.rows[r];
            if (!(row.flags & 2u)) continue;
            unsigned i = row.slot_index;
            if (i >= plan.slots.size()) return false;
            if (offset[i] == UINT32_MAX) offset[i] = size;
            else if (!plan.spec_verify) return false;
            source[size++] = r;
            const bool row_greedy = !(plan.slots[i].sp.temperature > 0.f);
            greedy |= row_greedy;
            all_greedy &= row_greedy;
        }
        all_greedy &= size > 0;
        return true;
    }
};

struct HeadChunk { unsigned first = 0, count = 0; };
inline HeadChunk head_chunk(unsigned row, unsigned total, unsigned width) {
    if (row >= total || !width || total > kMaxRows) return {};
    const auto cap = std::min<size_t>(kHeadChunkRows,kIndexLogitsBytes/(size_t(width)*sizeof(float)));
    if (!cap) return {};
    // Balance the last tile so a 1..16 row tail cannot change the GEMM
    // accumulation order from WMMA to the small-row GEMV implementation.
    unsigned chunks = (total+cap-1)/cap, rows = (total+chunks-1)/chunks;
    unsigned first = row/rows*rows;
    return {first,std::min(rows,total-first)};
}

struct Engine;
struct SnapshotFiles;
struct SnapshotStore;
enum class ScopeOp : uint8_t { Purge = 0, Revoke = 1 };
hm_engine_status_t purge_prefixes(Engine &e, uint64_t scope, ScopeOp op = ScopeOp::Purge,
                                  bool lane_b_synced = true, unsigned live_img_rows = 0,
                                  bool snapshot_drained = true,
                                  bool *out_stream_synced = nullptr);
void scrub_host_staging(Engine &e, bool dma_safe);
hm_engine_status_t snapshot_start(Engine &, const hm_runtime_fabric_config_t &);
hm_engine_status_t snapshot_publish(Engine &);
bool snapshot_retire(Engine &, unsigned id);
hm_engine_status_t snapshot_purge_drain(Engine &e, uint64_t scope);
bool snapshot_shutdown(Engine &e, bool skip_wait = false);

struct Fabric {
    hm_rdma_engine_t *rdma = nullptr;
    bool connected = false;
    uint32_t node_id = 0;
    int peer_link[3] = {-1, -1, -1};
};

struct ModelWeights {
    bool loaded = false;
    bool vision_full = false;
    uint64_t vision_full_bytes = 0;
    /* device-accessible base of shards (host registered mapped arena) */
    uint8_t *arena_host = nullptr;
    uint8_t *arena_dev = nullptr;
    size_t arena_bytes = 0;
    bool arena_host_malloc = false;
    bool arena_registered = false;
    uint8_t *side_host = nullptr;
    uint8_t *side_dev = nullptr;
    size_t side_bytes = 0;
    bool side_host_malloc = false;
    bool side_registered = false;
    std::unordered_map<std::string, TensorRef> tensors;

    /* Replicated/split metadata resolved during load. */
    struct VisionTensor {
        TensorRef local;
        const uint8_t *full_dev = nullptr; /* set after gather on rank 0 */
    };
    struct VisionBlock {
        VisionTensor wqkv_w, wqkv_b, wo_w, wo_b, mlp_w1, mlp_w2, norm1, norm2;
    };
    VisionTensor patch_w, patch_b, norm_w, aligner_w1, aligner_w1_b, aligner_w2, aligner_w2_b;
    std::vector<VisionBlock> vision_blocks;
    VisionTensor image_start, image_end, image_newline;
    uint8_t *vision_full_dev = nullptr;
    uint8_t *patch_w_padded = nullptr;
    const uint16_t *image_start_full = nullptr;
    const uint16_t *image_end_full = nullptr;
    const uint16_t *image_newline_full = nullptr;

    struct LayerW {
        /* attention */
        TensorRef wq_a, wq_a_scale, q_norm, wq_b, wq_b_scale, sink, wkv, wkv_scale, kv_norm,
            wo_a, wo_a_scale, wo_b, wo_b_scale;
        bool wq_a_fp8 = false, wq_b_fp8 = false, wkv_fp8 = false, wo_a_fp8 = false,
             wo_b_fp8 = false;
        uint32_t wq_a_off = 0, wkv_off = 0;
        int first_group = 0, n_groups = 0;
        uint32_t local_heads = 0;
        /* compressor + indexer */
        TensorRef comp_wkv, comp_wgate, comp_norm;
        bool comp_wkv_fp8 = false, comp_wgate_fp8 = false;
        uint32_t comp_wkv_off = 0, comp_wgate_off = 0;
        TensorRef idx_wq_b, idx_wq_b_scale, idx_wk, idx_k_norm, idx_wproj;
        bool idx_wk_fp8 = false;
        /* ffn */
        TensorRef gate_w, gate_bias, gate_bias_vl;
        const float *gate_bias_all = nullptr;
        const float *gate_bias_vl_all = nullptr;
        bool gate_fp8 = false;
        uint32_t gate_off = 0, gate_rows = 0;
        TensorRef sh_w1, sh_w3, sh_w2, sh_s1, sh_s3, sh_s2;
        std::vector<hm_expert> experts; /* routed, then FP8 shared when present */
        const hm_expert *experts_dev = nullptr;
        std::vector<hm_expert_u2> experts_u2;
        const hm_expert_u2 *experts_u2_dev = nullptr;
        /* hyper-connections */
        TensorRef attn_norm, ffn_norm, hc_attn_fn, hc_attn_base, hc_attn_scale, hc_ffn_fn,
            hc_ffn_base, hc_ffn_scale;
        uint32_t hc_off = 0;
        uint32_t experts_count = 0;
        uint32_t moe_topk = 0;
        /* engram */
        bool has_engram = false;
        int engram_idx = -1;
        TensorRef engram_wkv, engram_wkv_scale, engram_q, engram_k;
    };
    std::vector<LayerW> layers;
    struct DflyW {
        TensorRef enorm, hnorm, gate, eh_proj, final_norm;
        LayerW layers[3], correction;
        TensorRef hidden_norm, embed_norm, gate_proj, up_proj, down_proj;
        TensorRef block_gate, block_sink, rel_bias, gate_bias;
    };
    struct Dspine2W {
        TensorRef aux_norms[kDspine2AuxLayers], aux_l40_norm;
        TensorRef aux_down, aux_gate, aux_gate_bias, aux_up;
        LayerW layers[3];
        TensorRef swa_in_norm[3], swa_wkv[3], swa_kv_norm[3], swa_gate[3];
        TensorRef enorm, hnorm, gate, eh_proj;
        TensorRef slot_embed;
        TensorRef ctx_enorm, ctx_hnorm, ctx_down, ctx_up[kDspine2Block - 1];
        TensorRef final_norm;
        TensorRef core_ids;
        TensorRef raw_inv_temp, read_res_scales, write_scales, tail_scales, rec_gate_biases;
        TensorRef emb_norms[2], read_norms[2], state_norms[2];
        TensorRef read_down[2], read_gate[2], read_up[2], write_projs[2];
        TensorRef spine_pfx_q, spine_pfx_k, spine_pfx_v;
        TensorRef tail_h_norm, tail_embed_norm;
        TensorRef tail_gate_proj, tail_up_proj, tail_down_proj;
        /* Load-time precomputed lossless fast-path tables (allocated on device/host). */
        uint16_t *tail_gu_e_cache = nullptr;  /* [kVocab, 2 * tail_gate_proj.rows] bf16 */
        uint16_t *tail_gu_h = nullptr;        /* [2 * tail_gate_proj.rows, kHidden] bf16 */
        uint16_t *core_head_bal = nullptr;    /* [core_local_rows, kHidden] bf16 */
        uint32_t core_local_rows = 0;
        uint32_t core_local_off = 0;
        uint16_t *core_embed_rep = nullptr;   /* [kDspine2CoreK, kHidden] bf16 */
        std::array<uint16_t, kVocab> core_tok_to_idx{}; /* [kVocab] -> Core index (0xffff if absent) */
        uint16_t mask_core_idx = 0xffffu;     /* Core index of kDspine2MaskToken if present */
        float *fp32_controls_dev = nullptr;   /* resolved rec_gate sigmoid [kDspine2SpineDim] */
        float ctrl_read_res[2] = {0.25f, 0.25f};
        float ctrl_beta[2] = {2.0f, 2.0f};
        float ctrl_write_scale[2] = {0.1f, 0.1f};
        float ctrl_tail_scale1 = 0.1f;
    };
    std::unique_ptr<DflyW> dfly;
    std::unique_ptr<Dspine2W> dspine2;
    bool has_ext_draft() const { return bool(dfly) || bool(dspine2); }
    struct Arena {
        uint8_t *host = nullptr, *dev = nullptr;
        size_t bytes = 0;
        bool host_malloc = false, registered = false;
        void release();
    } dfly_arena, dfly_side, vision_arena;
    TensorRef embed, head, norm, markov_embed, markov_head, mtp_main_proj, mtp_main_proj_scale,
        mtp_main_norm, mtp_norm, confidence_proj;
    uint32_t head_rows = 0, head_off = 0;
    uint32_t engram_cols[2][8] = {};
    uint64_t engram_col_starts[2][8] = {};
    uint64_t engram_total_rows[2] = {0, 0};
    bool engram_cols_loaded[2] = {false, false};
    bool engram_sliced[2]{};

    struct Meta {
        uint64_t resident_bytes = 0;
        uint64_t nvme_read_bytes = 0;
    } meta;
};

struct DeviceWorkspace {
    void *base = nullptr;
    size_t bytes = 0;
};

struct EngramPolicy {
    hm_engram_tier0_config_t pin{};
    uint32_t tier1_rows = 0;
};
EngramPolicy engram_policy(const ModelWeights &w, unsigned rank, uint64_t budget);

struct EngramPrefetch {
    struct Job {
        std::vector<uint64_t> ids[2];
        std::span<uint8_t> payloads[2];
        uint8_t *mapped[2]{};
        std::atomic<int> ready[2]{};
        bool wait(unsigned layer, unsigned end);
    };
    using Gather = decltype(&hm_engram_gather_8col_progressive_flat);
    hm_engine_status_t start(Engine &e, Gather gather = hm_engram_gather_8col_progressive_flat,
                             std::span<uint8_t> test_landing = {});
    Job &next();
    void post(uint32_t rows);
    void request_cancel() {
        __atomic_store_n(&cancel, 1u, __ATOMIC_RELEASE);
        for (auto &job : jobs) {
            for (auto &r : job.ready) {
                r.fetch_or(INT_MIN, std::memory_order_acq_rel);
                r.notify_all();
            }
        }
    }
    bool stop_bounded(std::chrono::steady_clock::time_point deadline, bool dma_safe = true) {
        request_cancel();
        if (!worker.joinable()) {
            scrub_job_ids(0, false);
            scrub_job_ids(1, false);
            if (dma_safe) stop();
            return true;
        }
        stop_requested.store(true, std::memory_order_seq_cst);
        uint32_t idle = 0;
        if (request.compare_exchange_strong(idle, UINT32_MAX, std::memory_order_seq_cst))
            request.notify_all();
        bool done = false;
        {
            std::unique_lock<std::mutex> lk(exit_mu);
            done = exit_cv.wait_until(lk, deadline, [&] {
                return exited.load(std::memory_order_acquire);
            });
        }
        if (!done) {
            const uint32_t cur = current.load(std::memory_order_acquire);
            scrub_job_ids(cur ^ 1u, false);
            if (dma_safe) scrub_landing_on_exit.store(true, std::memory_order_release);
            const uint8_t prev = cleanup_state.exchange(kWorkerScrubs, std::memory_order_acq_rel);
            if (prev == kWorkerExited) {
                worker.join();
                request.store(0, std::memory_order_release);
                scrub_job_ids(current.load(std::memory_order_acquire), false);
                if (dma_safe) stop();
                return true;
            }
            return false;
        }
        worker.join();
        request.store(0, std::memory_order_release);
        scrub_job_ids(0, false);
        scrub_job_ids(1, false);
        if (dma_safe) stop();
        return true;
    }
    void stop();
    bool has_dma_buffers() const {
        if (landing) return true;
        for (const auto &job : jobs)
            for (const auto &payload : job.payloads)
                if (!payload.empty()) return true;
        return false;
    }
    bool scrub(bool dma_safe = true) {
        if (worker.joinable()) {
            if (auto rows = request.load(std::memory_order_acquire))
                request.wait(rows);
        } else if (request.load(std::memory_order_acquire) != 0) {
            return false;
        }
        const uintptr_t lbase = reinterpret_cast<uintptr_t>(landing);
        if (dma_safe && landing) explicit_bzero(landing, kEngramLandingBytes);
        for (auto &job : jobs) {
            for (auto &ids : job.ids) scrub_host_vec(ids, true);
            if (!dma_safe) continue;
            for (auto &payload : job.payloads) {
                if (payload.empty()) continue;
                const uintptr_t pbase = reinterpret_cast<uintptr_t>(payload.data());
                const bool inside = landing && pbase >= lbase && pbase < lbase + kEngramLandingBytes;
                if (!inside) explicit_bzero(payload.data(), payload.size());
            }
        }
        return true;
    }
    ~EngramPrefetch() { stop(); }
private:
    enum CleanupState : uint8_t { kMainOwns = 0, kWorkerExited = 1, kWorkerScrubs = 2 };
    void scrub_job_ids(unsigned slot, bool preserve_size = false) {
        for (auto &ids : jobs[slot & 1u].ids) scrub_host_vec(ids, preserve_size);
    }
    void scrub_payloads_in_place() {
        const uintptr_t lbase = reinterpret_cast<uintptr_t>(landing);
        if (landing) explicit_bzero(landing, kEngramLandingBytes);
        for (auto &job : jobs) {
            for (auto &payload : job.payloads) {
                if (payload.empty()) continue;
                const uintptr_t pbase = reinterpret_cast<uintptr_t>(payload.data());
                const bool inside = lbase && pbase >= lbase && pbase < lbase + kEngramLandingBytes;
                if (!inside) explicit_bzero(payload.data(), payload.size());
            }
        }
    }

    std::thread worker;
    uint8_t *landing = nullptr;
    uint32_t cancel = 0;
    Job jobs[2];
    std::atomic<uint32_t> current{0};
    // One producer (the serialized step), one reader. Zero means idle.
    std::atomic<uint32_t> request{0};
    std::atomic<bool> stop_requested{false};
    std::atomic<bool> exited{false};
    std::atomic<uint8_t> cleanup_state{kMainOwns};
    std::atomic<bool> scrub_landing_on_exit{false};
    std::mutex exit_mu;
    std::condition_variable exit_cv;
};

inline constexpr unsigned kDecodeRows[] = {1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16};
inline int decode_row_shape(unsigned rows) {
    return rows && rows <= std::size(kDecodeRows) ? int(rows-1) : -1;
}
inline int decode_shape(unsigned rows, unsigned pos) {
    return uint64_t(pos)+rows <= kIndexTopK ? decode_row_shape(rows) : -1;
}
inline unsigned decode_width(unsigned cr) { return kWindow + (cr ? kIndexTopK/cr : 0); }
inline unsigned decode_sparse_width(unsigned cr) { return kWindow + (cr ? kIndexTopK : 0); }
static_assert(size_t(kWindow - 1) + 16u * size_t(1 + kIndexTopK) <= size_t(kSoloKvWidth));
static_assert(16u * size_t(kWindow + kIndexTopK) * 4u <= kAttnIdxBatchBytes);

// One serialized stream owns the descriptor. Slot pointers and pair parity
// change between steps, while the address read by graph nodes stays fixed.
struct DecodeState {
    uint32_t p0, rows, start, span;
    uint8_t *ring = nullptr;
    const uint32_t *table = nullptr;
    float *state = nullptr;
    int32_t *picks = nullptr;
    const uint8_t *engram[2]{};
    DecodeState(unsigned p = 0, unsigned m = 0)
        : p0(p), rows(m), start(p >= kWindow ? p+1-kWindow : 0), span(p+m-start) {}
#if defined(__HIP__)
    __attribute__((host, device))
#endif
    unsigned groups(unsigned cr) const { return cr ? (p0+rows)/cr : 0; }
};
struct DecodeGraph {
    void *exec = nullptr, *tx = nullptr;
    hm_engine_status_t begin(void *stream);
    hm_engine_status_t end(void *stream, hm_engine_status_t status);
    hm_engine_status_t replay(void *stream);
    void reset();
    hm_engine_status_t reset_checked();
};

// Each captured position has its own HSA signals. They are reset only after
// the prior step has finished, and are shared by the five graph shapes.
inline constexpr unsigned kCpOps = 1+2*kLayers+2*std::size(kEngramLayers);
struct CpBuffers {
    void *tx;
    const void *result;
};
struct CpCall {
    unsigned cols = 0;
    bool fp32 = false;
    int engram = -1;
    uint64_t *acquired = nullptr, *ready = nullptr, *done = nullptr;
};
struct CpProgram {
    struct MemoryOps;
    std::unique_ptr<MemoryOps> memops;
    std::array<CpCall,kCpOps> calls{};
    std::array<DecodeGraph,std::size(kDecodeRows)> graphs{};
    void *context = nullptr;
    CpBuffers *slots = nullptr;
    EngramPrefetch::Job *prefetch = nullptr;
    std::atomic<bool> aborted{false};
    unsigned rows = 0, cursor = 0;
    bool capturing = false;

    CpProgram();
    ~CpProgram();
    hm_engine_status_t init();
    hm_engine_status_t reduce(Engine &e, const void *input, uint16_t *output, unsigned count, bool fp32);
    hm_engine_status_t wait_engram(Engine &e, int layer, const uint64_t **guard);
    bool wait_node(void *stream, unsigned index, bool acquire);
    hm_engine_status_t replay(Engine &e, unsigned shape, EngramPrefetch::Job &job);
    hm_engine_status_t progress(Engine &e);
};
bool wait_ready(const uint64_t *signal, uint64_t ticket, const std::atomic<bool> *abort = nullptr,
                const std::atomic<bool> *abort2 = nullptr);

struct AttentionBatch;
struct Engine {
    hm_engine_config_t cfg{};
    std::string index_path_str;
    std::string tokenizer_path_str;
    std::unordered_map<uint32_t, std::vector<ImageStore>> pending_images;
    std::unordered_map<uint32_t, SampleParams> pending_sp;
    struct Seed {
        uint32_t source;
        std::vector<uint32_t> tokens;
    };
    std::unordered_map<uint32_t, Seed> seeds;
    bool omit_text = false;
    AttentionBatch *attention_batches = nullptr;
    uint64_t engram_hot_bytes = 0;
    Fabric fabric;
    void *consumed = nullptr, *produced = nullptr;
    void *slot_consumed[HM_RDMA_MAX_SLOTS]{};
    uint64_t slot_consume_gen[HM_RDMA_MAX_SLOTS]{};
    uint64_t consume_gen = 0, retired_consume_gen = 0;
    uint32_t last_acquired_slot = UINT32_MAX;
    bool consuming = false;
    struct PrefillWorker {
        enum State { Idle, Acquire, Posted, Async, Graph, Complete, Stop };
        std::atomic<State> state{Idle};
        std::thread thread;
        hm_rdma_collective_t collective{};
        PipeJob job{};
        uint16_t *dest = nullptr;
        hm_engine_status_t status = HM_ENGINE_OK;
        std::atomic<bool> stop_requested{false};
        std::atomic<bool> exited{false};
    } worker;
    std::unique_ptr<Engine> lane_b;
    ComputeLane compute_lane;
    unsigned fabric_slots = 0;
    void *cache_evt[kLayers]{}, *split_start = nullptr, *split_done = nullptr;
    PipeState *pipe = nullptr;
    PipeSignals *signals = nullptr;
    uint64_t ticket = 0;
    bool synced_cache = false, last_span = false;
    uint8_t *gather_buf = nullptr;
    ModelWeights w;
    Engine *owner = nullptr; // A second compute stream shares the rank's immutable weights.
    ModelWeights &weights() { return owner ? owner->w : w; }
    bool fabric_ready = false;
    std::atomic<bool> fabric_fatal{false};
    bool load_done = false;
    std::mutex step_mu;
    std::mutex fabric_mu;
    std::atomic<bool> hb_stop{false};
    std::thread hb_thread;
    bool hb_started = false;

    /* tokenizer (rank 0) */
    Tok *tok = nullptr;

    /* KV paged pool */
    uint8_t *kv_pages = nullptr;
    uint16_t *dfly_global_kv = nullptr;
    uint32_t dfly_kv_page_cap = 2048;
    uint32_t kv_page_slot_count = 0;
    std::vector<uint32_t> kv_free_pages, kv_page_refcount;
    std::array<PrefixCheckpoint, kPrefixSlots> prefixes;
    std::shared_ptr<SnapshotFiles> snapshot_files;
    std::shared_ptr<SnapshotStore> snapshots;
    PrefixPins captured{};
    uint64_t preload_bytes = 512ull<<20;
    uint32_t preload_files = 64;
    std::unordered_map<uint32_t, PrefixRequest> pending_prefix;
    uint64_t prefix_clock = 0;
    double prefix_budget = 0.08;
    std::array<PromptBaseline,32> baselines;
    unsigned baseline_next = 0;
    uint32_t divergence(uint64_t scope, std::span<const uint32_t> tokens);
    uint8_t *prefix_storage = nullptr;
    uint8_t *prefix_data(uint32_t id) { return prefix_storage + id*prefix_bytes(weights().has_ext_draft()); }

    /* sequence slots */
    std::unordered_map<uint32_t, SeqState *> seqs;
    std::vector<SeqState *> slot_seq;
    uint8_t *window_ring = nullptr; /* [slots][kLayers][kWindow][kWindowBytes] */
    uint8_t *mtp_ring = nullptr;    /* [slots][kMtpStages][kWindow][512] bf16 */
    uint32_t *page_table_dev = nullptr; /* [slots][kPageTableStride] */
    float *comp_state = nullptr; /* [slots][3][2][512] kv, then gate: [slots][3][2][2][512] */
    void *stream = nullptr;
    uint32_t *device_error = nullptr;
    uint32_t *device_error_host = nullptr;
    bool device_error_mapped = false;
    hm_expert *experts_dev = nullptr;
    hm_expert_u2 *experts_u2_dev = nullptr;
    uint32_t moe_coop_blocks = 32;
    void *moe_groups = nullptr;
    void *moe_dedup_scratch = nullptr;
    size_t moe_dedup_bytes = 0;
    void *moe_grouped_scratch = nullptr;
    size_t moe_grouped_scratch_bytes = 0;
    // Each 4,096-row physical half owns a full single-read grouped MoE
    // scratch, so dual lanes never alias the grouped kernel arena.
    size_t grouped_bytes() const { return moe_grouped_scratch_bytes; }
    uint32_t *moe_counts = nullptr;
    uint32_t *moe_offsets = nullptr;
    uint32_t *moe_jobs = nullptr;
    uint8_t *ws = nullptr;
    size_t ws_bytes = 0;
    float *coll_f32 = nullptr;
    /* Pinned host staging for async H2D/D2H copies on hot paths. */
    uint32_t *host_gate_ids = nullptr;    /* [kMaxRows*kTopK] */
    float *host_gate_routes = nullptr;    /* [kMaxRows*kTopK] */
    uint32_t *host_job_rows = nullptr;    /* [kMaxRows*kTopK] */
    float *host_job_routes = nullptr;     /* [kMaxRows*kTopK] */
    uint32_t *arg_host_buf = nullptr;     /* [tokens][FP32 scores], or draft inputs */
    std::vector<uint32_t> plan_words_buf, emitted_buf;
    std::vector<float> p_raw_buf;
    std::vector<float> p_raw_batch_buf;
    std::vector<float> gather_stage_buf;
    std::vector<uint32_t> dist_idx_buf;
    std::vector<double> p_probs_buf, residual_buf;
    /* Pre-allocated host scratch for zero-alloc DSpine2 Top-K & tail exchanges. */
    std::vector<uint8_t> dspine2_pkt_all;
    std::vector<uint32_t> dspine2_rank_ids;
    std::vector<float> dspine2_rank_vals;
    /* Single page-aligned pinned coherent slab backing all DSpine2 H2D/D2H transfers. */
    uint8_t *dspine2_host_stage = nullptr;
    size_t dspine2_host_stage_bytes = 0;
    uint8_t *dspine2_pkt_local_pin = nullptr;
    uint32_t *dspine2_merged_ids_pin = nullptr;
    float *dspine2_merged_vals_pin = nullptr;
    uint32_t *dspine2_step_ids_pin = nullptr;
    uint32_t *dspine2_compact_ids_pin = nullptr;
    float *dspine2_step_scores_pin = nullptr;
    uint16_t *h_bf16_b = nullptr;
    uint16_t *kv_full = nullptr;
    uint16_t *qr_full = nullptr;
    uint16_t *q_buf = nullptr;
    uint8_t *attn_packed = nullptr;
    uint32_t *row_pos_dev = nullptr;
    uint32_t *row_token_dev = nullptr;
    uint8_t *row_kind_dev = nullptr;
    uint32_t *row_embed_row_dev = nullptr;
    uint8_t *row_mask_dev = nullptr;
    float *hc_attn24 = nullptr;
    float *hc_ffn24 = nullptr;
    float *pre_mix = nullptr;
    uint32_t *gate_ids = nullptr;
    float *gate_routes = nullptr;
    float *gate_logits = nullptr;
    float *moe_f32 = nullptr;
    uint16_t *eng_kv_bf16 = nullptr;
    uint32_t *index_q_packed = nullptr;
    float *index_weights = nullptr;
    uint32_t *index_lengths = nullptr;
    float *index_logits = nullptr;
    static constexpr size_t index_logits_bytes = kIndexLogitsBytes;
    uint32_t *index_scratch = nullptr;
    static constexpr size_t index_scratch_bytes = kIndexScratchBytes;
    float *gate_bias_buf = nullptr;
    float *gate_bias_vl_buf = nullptr;
    uint16_t *index_q_bf16 = nullptr;

    /* per-step / per-layer workspace */
    uint16_t *h_bf16 = nullptr;      /* [kMaxRows*kHcDim] */
    uint16_t *x_norm = nullptr;      /* [kMaxRows*kHidden] */
    uint16_t *attn_out_x = nullptr;  /* [kMaxRows*kHidden] */
    uint16_t *ffn_out_x = nullptr;   /* [kMaxRows*kHidden] */
    float *tmp_f32 = nullptr;        /* generic FP32 scratch [kTmpF32Bytes] */
    size_t tmp_f32_bytes = 0;
    uint32_t *tmp_u32 = nullptr;
    size_t tmp_u32_bytes = 0;
    uint16_t *tmp_bf16 = nullptr;    /* generic BF16 scratch [kTmpBf16Bytes] */
    size_t tmp_bf16_bytes = 0;
    float *hc_mix = nullptr;       /* [kMaxRows*24] */
    uint32_t *topk_pos = nullptr;  /* [kMaxRows*512] */
    uint32_t *cand_ids = nullptr;  /* [kMaxRows*2048] */
    uint16_t *main_hidden = nullptr; /* [kMaxRows*15360] bf16 */
    uint16_t *img_embed = nullptr; /* broadcast aligner output [1024*5120] */
    uint8_t *packed_qkv = nullptr; /* window packed [kMaxRows*528] */
    uint8_t *window_tmp = nullptr; /* packed temp window [ (kMaxRows+128)*528 ] */
    uint16_t *attn_kv = nullptr;   /* target KV union or DSpark window + drafts per slot */
    uint32_t kv_unpack_reuse = 1;
    UnpackedRows unpacked, serial_second;
    int32_t *attn_idx = nullptr;   /* [kAttnBatchWidth] */
    int32_t *attn_idx_batch = nullptr; /* [kAttnBatchRows*(kWindow+kIndexTopK)] */
    uint32_t *seq_page_table_tmp = nullptr; /* [kSeqPageTableTmpRows] replicated tables */
    uint16_t *comp_latent = nullptr;
    uint16_t *comp_in = nullptr;
    uint16_t *comp_key = nullptr;
    float *comp_kv_f32 = nullptr;
    float *comp_gate_f32 = nullptr;
    float *comp_kv_pairs = nullptr;
    float *comp_gate_pairs = nullptr;
    uint32_t *group_start_dev = nullptr;
    uint32_t *group_last_dev = nullptr;
    float *hc_partial = nullptr;   /* aliases tmp_f32, [rows][25][8] or [24][8][2][8] */
    uint32_t *hc_counters = nullptr; /* split-K arrival counters [24] */
    uint8_t *spec_snap = nullptr;
    float *spec_q_logits = nullptr; /* [kSpecQSlabRows][kSpecQMaxHeadRows] FP32 local shard q */
    uint64_t spec_q_slab_mask = 0;
    int32_t *dfly_topk_save = nullptr, *dfly_picks = nullptr;
    uint16_t *dfly_hidden = nullptr;
    uint16_t *dfly_window = nullptr, *dfly_staged = nullptr;
    /* DSpine2 per-step scratch buffers (allocated only when w.dspine2 is loaded). */
    float *dspine2_u_state = nullptr;      /* [kDspine2Slots * kDspine2Block * kDspine2SpineDim] */
    uint32_t *dspine2_cand_ids = nullptr;  /* [kDspine2Slots * kDspine2Block * kDspine2Pass1TopK] */
    float *dspine2_cand_vals = nullptr;    /* [kDspine2Slots * kDspine2Block * kDspine2Pass1TopK] */
    uint16_t *dspine2_tail_gh = nullptr;   /* [kDspine2Slots * (kDspine2Block - 1) * local_inter] */
    uint16_t *dspine2_tail_uh = nullptr;   /* [kDspine2Slots * (kDspine2Block - 1) * local_inter] */
    float *dspine2_tail_rms = nullptr;     /* [kDspine2Slots * (kDspine2Block - 1)] */
    uint16_t *dspine2_swa_tmp = nullptr;   /* [3 * kWindow * kKVDim] for Hybrid SWA projection */
    PrefixDigest manifest{}, index_digest{}, draft_digest{};
    VisionCache vision_cache;
    VisionStage vision_stage;
    uint64_t vision_serial = 0;
    uint32_t vision_wmma = 0, vision_slice = 0;
    void *vision_upload = nullptr;
    void *vision_scratch = nullptr;
    size_t vision_scratch_bytes = 0;

    StepPlan plan;
    uint64_t mixed_plain_steps = 0;

    /* engram */
    EngramPrefetch prefetch;
    uint32_t *engram_token_map = nullptr;
    uint32_t reader_flags[2]{};
    hm_engram_reader_t *eng_reader[2] = {nullptr, nullptr};
    hm_engram_tier0_t *eng_tier0[2] = {nullptr, nullptr};
    hm_engram_cache_t *eng_tier1[2] = {nullptr, nullptr};
    uint16_t *eng_embed = nullptr;  /* [kEngramChunkRows*2048] bf16 */
    uint16_t *eng_embed_all = nullptr; /* [3*kEngramChunkRows*2048] bf16 when opt-in enabled */
    float *eng_partial_f32 = nullptr;  /* [kEngramChunkRows*25600] fp32 when opt-in enabled */
    uint8_t *eng_wkv_peer_w[2][2] = {}; /* replicated peer FP8 wkv weights (root only) */
    uint8_t *eng_wkv_peer_s[2][2] = {}; /* replicated peer UE8M0 wkv scales (root only) */

    /* token ring staging */
    std::vector<uint32_t> token_ring[4];
    uint64_t last_step_id = 0;
    uint64_t step_counter = 0;
    uint32_t seq_slot_count = 0;
    uint64_t kv_generation = 0;
    uint32_t suffix_limit = 128, suffix_min = 4;
    uint32_t dspark_k = kMtpBlock;
    uint32_t dspine2_k = kDspine2Block;
    float dspine2_min_cum_prob = 0.30f;
    bool dspine2_batch_save = false;
    uint32_t spec_max_active = 3, spec_multi_k = 2;
    uint32_t shortlist = 4096, grouped_min = 65;
    uint32_t pingpong_min = 256;
    bool yoco_skip = true, pair_qkv = true, cp_graph = false, tier1_fusions = false;
    bool dist_index = false;
    bool engram_allgather_embed = false;
    uint32_t engram_allgather_min_rows = 64u;
    bool pingpong = true, rdma_zero_copy = true;
    std::unique_ptr<CpProgram> cp;
    bool cp_capture() const { return cp && cp->capturing; }
    bool hip_graphs = true, adaptive = true, gpu_spin_sync = true;
    uint64_t *gpu_sync_flag = nullptr;
    uint32_t *device_error_mirror = nullptr;
    uint64_t gpu_sync_seq = 0, gpu_sync_timeouts = 0;
    DecodeState *decode = nullptr;
    std::vector<DecodeGraph> graphs;
    std::vector<DecodeGraph> long_attn_graphs;
    bool warmed[std::size(kDecodeRows)]{};
    bool ffn_warmed[std::size(kDecodeRows)]{};
    bool long_attn_warmed[std::size(kDecodeRows)]{};
    uint32_t multirun_ffn_graphs = 0;
    bool decode_telemetry = false;
    uint64_t mr_ffn_epoch = 0;
    std::unique_ptr<MrFfnTable<DecodeGraph>> mr_ffn_graphs;
    uint64_t last_rng_seq = 0;
    uint64_t boot_ns = 0;
};

static_assert(kMrFfnLayers == kLayers);
static_assert(kMrFfnMaxRowShapes <= 32u);
static_assert(kMrFfnMaxFabricSlots == HM_RDMA_MAX_SLOTS);
static_assert(kMrFfnMaxSeqSlots == kMaxSeqSlots);
static_assert(kMrFfnContextMax == HM_CONTEXT_MAX);
static_assert(kMrFfnMaxRows == kDedupChunkRows);
static_assert(kMrFfnMaxRows <= kSpecBatchRows && kMrFfnMaxRows <= kAttnBatchRows &&
              kMrFfnMaxRows <= kMaxRows);
static_assert(kMrFfnExperts == kExperts && kMrFfnTopK == kTopK);
static_assert(size_t(kMrFfnMaxRows) * kHidden * sizeof(float) <= kRdmaMaxPayload);

struct IndexTensor {
    std::string name;
    DType dtype = DType::OTHER;
    int axis = 0;
    uint32_t glob_rows = 0, glob_cols = 0, local_rows = 0, local_cols = 0;
    uint32_t row_off = 0, col_off = 0;
    uint64_t dest_off = 0, stored_len = 0, logical_len = 0;
    uint32_t section = 0, storage = 0;
    int layer = -1, expert = -1;
    bool replicated = false, scale = false;
    uint8_t sha[32] = {};
    bool has_sha = false;
    std::vector<uint32_t> slice_origins;
};
struct IndexFile {
    PrefixDigest manifest{}, digest{};
    bool binary = false;
    uint32_t rank = 0;
    uint32_t digest_alg = HM_HMIDX_DIGEST_SHA256;
    std::vector<IndexTensor> tensors;
    uint64_t section_sizes[kHmidxSections] = {0, 0, 0, 0, 0};
    uint8_t section_sha[kHmidxSections][32] = {};
    bool section_has_sha[kHmidxSections] = {false, false, false, false, false};
};
hm_engine_status_t parse_index_file(const char *path, uint32_t rank, IndexFile *out);
hm_engine_status_t build_model_table(Engine &e);
using EngramSizes = std::array<uint64_t,2>;
bool resolve_engram_files(ModelWeights &w, const EngramSizes &bytes);
bool bind_engram_layout(ModelWeights &w, const IndexFile &idx, unsigned rank);
bool routed_u2(const IndexTensor &t);
using LayerU2Table = std::array<std::array<bool, kLayers>, kHmidxSections>;
LayerU2Table compute_layer_u2_ok(std::span<const IndexTensor> tensors);
bool layer_allows_u2(const LayerU2Table &ok, const IndexTensor &t);
size_t tensor_side_bytes(const IndexTensor &t, bool allow_u2 = true);
struct TensorSide {
    uint8_t *host;
    const uint8_t *device;
    size_t remaining;
    bool bind(const IndexTensor &t, const uint8_t *src, const uint8_t *dev,
              std::vector<uint8_t> &raw, TensorRef &tr, bool allow_u2 = true);
};
bool scales2_view(const uint8_t *host, const uint8_t *dev, size_t len, uint64_t logical,
                  hm_scales2 &view);
bool zip3_view(const uint8_t *host, const uint8_t *dev, size_t len, uint64_t logical, hm_zip3 &view);
bool bind_dfly(ModelWeights &w, uint32_t rank);
bool bind_dspine2(ModelWeights &w, uint32_t rank);
uint8_t storage_unpack(uint32_t storage, const uint8_t *src, uint64_t stored, uint64_t logical,
                       std::vector<uint8_t> &out);
void blake3_digest(const uint8_t *data, size_t n, uint8_t out[32]);

/* Pure host helpers (unit-tested). */
struct MoeBucket {
    std::vector<uint32_t> job_rows;   /* token row per (expert, slot), ascending expert */
    std::vector<float> job_routes;    /* route weight parallel to job_rows */
    std::vector<uint32_t> offsets;    /* experts + 1 prefix counts */
};
void moe_bucket_fill(const uint32_t *ids, const float *routes, uint32_t rows, uint32_t topk,
                     uint32_t experts, uint32_t *offsets, uint32_t *cursor,
                     uint32_t *job_rows, float *job_routes);
MoeBucket moe_bucket_experts(const uint32_t *ids, const float *routes, uint32_t rows,
                             uint32_t topk, uint32_t experts);
bool spec_greedy(const SampleParams &sp);
inline bool spec_unfiltered(const SampleParams &sp) {
    return sp.temperature > 0.f && sp.top_k == 0u && !(sp.top_p > 0.f && sp.top_p < 1.f);
}
inline float spec_inv_temp(float temperature) {
    return 1.f / std::max(temperature, 1e-5f);
}
void spec_q_release(Engine &e, SeqState &s);
int spec_q_alloc_row(Engine &e);
enum class SpecVerifyMode { Greedy, OneHot, Lossless, Missing };
SpecVerifyMode spec_verify_mode(const SampleParams &sp, bool pending_deterministic,
                                size_t q_probs_size, uint32_t rows,
                                uint32_t q_sharded_count = 0, uint32_t q_sparse_count = 0);
// A one-hot proposal d needs just one draw y from the target. It accepts
// with probability p(d). Conditioned on rejection, y has law p with d removed.
template<class Sample>
hm_engine_status_t verify_one_hot(std::span<const uint32_t> drafts, unsigned remaining,
                                  unsigned eos, std::vector<uint32_t> &out, Sample sample) {
    out.clear();
    for (unsigned i = 0; i <= drafts.size() && i < remaining; ++i) {
        uint32_t token;
        auto status = sample(i,&token);
        if (status != HM_ENGINE_OK) return status;
        out.push_back(token);
        if (i == drafts.size() || token != drafts[i] || (eos && token == eos)) break;
    }
    return HM_ENGINE_OK;
}

struct TokenSink {
    Engine &engine;
    hm_token_cb_t callback;
    void *context;
    hm_engine_status_t status = HM_ENGINE_OK;
    void emit(SeqState &s, unsigned slot, uint32_t token);
};

struct SpecVerifyPlan {
    uint32_t rows = 0;   /* V: verify rows including the bonus row */
    uint32_t drafts = 0; /* V - 1 draft tokens verified against rows 0..V-2 */
    std::span<const uint32_t> draft_tokens;
};
SpecVerifyPlan spec_verify_plan(uint32_t pending_draft_count, const uint32_t *pending_drafts,
                                uint32_t start_pos, uint32_t emitted, uint32_t max_tokens);
inline uint32_t greedy_commit_count(const uint32_t *target, const uint32_t *drafts, uint32_t rows,
                                    uint32_t remaining, uint32_t eos) {
    const auto limit = std::min(rows, remaining);
    for (uint32_t r = 0; r < limit; ++r)
        if ((eos && target[r] == eos) || (r+1 < rows && target[r] != drafts[r])) return r+1;
    return limit;
}
inline uint32_t spec_valid_rows(uint32_t rows, uint32_t emitted) {
    uint32_t v = emitted;
    if (v == 0) v = 1;
    if (v > rows) v = rows;
    return v;
}
int64_t engram_comp_id(uint32_t token, bool valid, const uint32_t *engram_token_map);
void eng_hist_step(int64_t hist[3], int64_t comp);
void eng_hist_rollback(int64_t hist[3], const int64_t snap[3], const uint32_t *tokens,
                       const uint8_t *valid, uint32_t rows, const uint32_t *engram_token_map);
/* Engine-wide / module functions. */
void report_cleanup(int status);
bool runtime_options(Engine &e);
hm_engine_status_t init_gpu_sync(Engine &e);
bool sync_producer(Engine &e, unsigned count);
void start_prefill_worker(Engine &e);
void stop_prefill_worker(Engine &e);
hm_engine_status_t drain_reduction(Engine &e);
hm_engine_status_t record_consumed(Engine &e, uint32_t slot = UINT32_MAX);
hm_engine_status_t retire_all_consumed(Engine &e);
static_assert(kWindow == HM_PAGE_TOKENS);
// The first rejected write to each ring position displaced its last accepted
// value. Later wraps are irrelevant. Rows are addressed in step order.
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline unsigned journal_restore_count(unsigned rejected) {
    return rejected < kWindow ? rejected : kWindow;
}
void init_pages(Engine &e);
uint32_t acquire_page(Engine &e);
void release_page(Engine &e, uint32_t page);
bool chain_page(PrefixDigest &digest, const uint32_t *tokens);
uint32_t find_prefix(const Engine &e, uint64_t scope, const uint32_t *tokens, uint32_t count);
uint32_t reserve_prefix(Engine &e, const SeqState &s);
void pin_prefix(Engine &e, const SeqState &s, uint32_t id);
void share_prefix(Engine &e, SeqState &s, uint32_t id);
hm_engine_status_t restore_prefix(Engine &e, SeqState &s, const SlotMeta &slot);
hm_engine_status_t capture_prefix(Engine &e, SeqState &s, uint32_t id, uint32_t row);
struct SpecPages {
    uint32_t start, last;
    std::array<uint32_t,1+(kSpecMaxDrafts+kWindow-1)/kWindow> original{};
    SpecPages(const std::vector<uint32_t> &pages, uint32_t pos, uint32_t rows)
        : start(pos), last((pos + rows - 1) / kWindow) {
        std::copy_n(pages.data()+start/kWindow, last-start/kWindow+1, original.begin());
    }
    bool rollback(std::vector<uint32_t> &pages, Engine &e, uint32_t keep) const {
        bool changed = false;
        for (unsigned p = (start+keep-1)/kWindow+1; p <= last; ++p) {
            if (original[p-start/kWindow] != UINT32_MAX || pages[p] == UINT32_MAX) continue;
            release_page(e,pages[p]);
            pages[p] = UINT32_MAX;
            changed = true;
        }
        return changed;
    }
};

hm_engine_status_t apply_engram(Engine &e, int layer_idx, const TensorRef &wkv,
                                const TensorRef &wkv_scale, const TensorRef &qw,
                                const TensorRef &kw, uint32_t rows,
                                const uint16_t *x_in, uint16_t *y_out,
                                EngramPrefetch::Job &prefetch, uint32_t base);

inline bool split_prefill(const Engine &e, unsigned rows) {
    return e.pingpong && rows >= 2*kWindow && rows >= e.pingpong_min && e.plan.slots.size() == 1 &&
           e.plan.slots[0].kind == 1 && !e.plan.n_image_rows && !e.plan.spec_verify &&
           std::all_of(e.plan.rows.begin(), e.plan.rows.end(), [](auto &r) { return r.kind == 0; });
}

// Endpoints are exclusive absolute sequence positions. Returned spans are
// local to the step, including on prefix hits and the second microbatch.
struct YocoPlan {
    struct Span { unsigned first, count; bool kv_only; };
    struct Spans {
        Span parts[2*(kPrefixTargets+2)]{};
        unsigned used = 0;
        const Span *begin() const { return parts; }
        const Span *end() const { return parts+used; }
        unsigned size() const { return used; }
        void add(unsigned first, unsigned stop, bool kv_only);
    };
    YocoPlan(const StepPlan &plan, unsigned start, unsigned prefix, bool enabled, const PrefixCuts &cuts = {});
    bool active() const { return size != 0; }
    static constexpr unsigned begin(unsigned layer, unsigned end) {
        unsigned distance = (kLayers-layer)*kWindow;
        unsigned page = end/kWindow*kWindow;
        return page > distance ? page-distance : 0;
    }
    Spans spans(unsigned layer, unsigned base, unsigned count) const;
    Spans seeds(unsigned rows) const;
    Spans seed_padding(Span block) const;
private:
    unsigned p0, endpoints[kPrefixTargets+2]{}, size = 0;
};

struct PrefillSchedule {
    uint32_t rows, batches;
    uint32_t begin(uint32_t b) const {
        if (!b) return 0;
        // Choose the nearest whole page to half the rows. Rounding up unconditionally
        // would turn a 257-row prefill into a GEMV tail on the second lane.
        return ((rows+kWindow)/(2*kWindow))*kWindow;
    }
    uint32_t count(uint32_t b) const {
        if (batches == 1) return rows;
        return b ? rows-begin(1) : begin(1);
    }
    template<class F> hm_engine_status_t execute(F stage) const {
        for (int layer = 0; layer < kLayers; ++layer)
            for (bool ffn : {false, true})
                for (uint32_t b = 0; b < batches; ++b) {
                    auto st = stage(layer, ffn, b);
                    if (st != HM_ENGINE_OK) return st;
                }
        return HM_ENGINE_OK;
    }
};
struct OutputReduction {
    hm_rdma_collective_t slot{};
    hm_engine_status_t begin(Engine &e, uint32_t count, bool fp32, bool overlap = false);
    template<class T> T *dest(T *scratch) const {
        return mapped ? static_cast<T *>(slot.tx) : scratch;
    }
    hm_engine_status_t finish(Engine &e, const void *input, uint16_t *output, const uint16_t **direct);
private:
    hm_engine_status_t reserve(Engine &e, uint32_t count, bool fp32, bool overlap);
    uint32_t deferred_count = 0;
    bool deferred_fp32 = false;
    bool mapped = false;
};
struct Run {
    uint32_t slot_index;
    uint32_t row0;
    uint32_t count;
    uint32_t p0;
    int seqslot;
};

struct AttentionBatch {
    struct Entry {
        unsigned row, count, pos, slot, offset, start, span, groups;
        unsigned prefix_end, first_group;
        bool save, selected, dense;
        unsigned window_offset;
        uint8_t *prefix;
    } entries[HM_STEP_MAX_SLOTS];
    unsigned size = 0, keys = 0, width = 0, rows = 0, completed = 0, max_groups = 0, windows = 0;
    unsigned reserved = 0;
    bool same_layout(const AttentionBatch &prior) const {
        if (size != prior.size || keys != prior.keys) return false;
        for (unsigned i = 0; i < size; ++i) {
            const auto &a = entries[i], &b = prior.entries[i];
            if (a.slot != b.slot || a.pos != b.pos || a.count != b.count ||
                a.offset != b.offset || a.selected != b.selected || a.dense != b.dense) return false;
        }
        return true;
    }
    bool append(const Run &r, unsigned cr) {
        if (cr > 2 || r.count > kAttnBatchRows || r.p0 >= HM_CONTEXT_MAX || r.count > HM_CONTEXT_MAX-r.p0 ||
            unsigned(r.seqslot) >= kMaxSeqSlots) return false;
        unsigned end = r.p0+r.count, start = r.p0 >= kWindow ? r.p0+1-kWindow : 0;
        unsigned groups = cr ? end/cr : 0;
        bool selected = groups > kIndexTopK;
        unsigned limit = std::min(groups,unsigned(kIndexTopK));
        unsigned needed = end-start + limit*(selected ? r.count : 1);
        // Preserve the previous joint/per-run dispatch and MLA reduction
        // geometry. Within a joint launch, store the smaller exact union.
        if (size >= HM_STEP_MAX_SLOTS || r.row0 != rows || !r.count ||
            rows+r.count > kAttnBatchRows || needed > kAttnBatchWidth-reserved) return false;
        reserved += needed;
        bool dense = selected && groups < limit*r.count;
        if (dense) needed = end-start+groups;
        entries[size++] = {r.row0,r.count,r.p0,unsigned(r.seqslot),keys,start,end-start,limit,
                           0,completed,false,selected && !dense,dense,windows,nullptr};
        windows += end-start;
        if (cr) {
            completed += end/cr-r.p0/cr;
            max_groups = std::max(max_groups,end/cr);
        }
        keys += needed;
        rows += r.count;
        width = std::max(width,std::min(end,unsigned(kWindow))+std::min(groups,unsigned(kIndexTopK)));
        return true;
    }
};

// Keep the original reduction order when YOCO or a second stream clips a
// matrix. BF16 changes from row dots to WMMA at 17. FP8 has split-K tiles
// through 64. The original tile boundary also matters for grouped WO and MoE.
struct ProjectionSlice {
    unsigned original = 0, offset = 0;
    constexpr unsigned launch(unsigned live, bool fp8) const {
        unsigned limit = fp8 ? 64 : 16;
        if (!live || live >= original || live > limit || (!fp8 && original <= limit)) return live;
        return std::min(original,limit+1);
    }
    constexpr ProjectionSlice tile(unsigned begin, unsigned width) const {
        unsigned pos = offset+begin;
        return {std::min(width,original-pos/width*width),pos%width};
    }
};

// Physical cuts stay on the absolute 4096 grid, including after a cache hit.
// A single unaligned ring can straddle two boundaries.
inline ProjectionSlice prompt_block(const SlotMeta &slot, unsigned pos) {
    if (slot.kind != 1 || pos >= slot.total_prompt_tokens) return {};
    const unsigned offset = pos%kAttnBatchRows;
    return {std::min(kAttnBatchRows,slot.total_prompt_tokens-(pos-offset)),offset};
}

// Restoring a prefix trims cached rows out of the first touched 4096 block
// across both the initial restored step and any subsequent steps inside that
// block, while preserving the exact absolute 4096 slice on uncached blocks.
inline ProjectionSlice prompt_slice(const SlotMeta &slot, unsigned pos) {
    const auto slice = prompt_block(slot,pos);
    const unsigned base = slot.prefix.id != kNoPrefix ? slot.pos : slot.prefix_start;
    if (!slice.original || !base) return slice;
    const unsigned block = pos - slice.offset;
    if (base <= block) return slice;
    if (pos < base) return {};
    const unsigned trim = base - block;
    return {slice.original - trim, slice.offset - trim};
}

inline ProjectionSlice prompt_projection(const Engine &e, unsigned pos) {
    const auto &plan = (e.owner ? e.owner : &e)->plan;
    if (pos >= plan.rows.size()) return {};
    const auto &item = plan.rows[pos];
    if (item.slot_index >= plan.slots.size()) return {};
    return prompt_slice(plan.slots[item.slot_index],item.abs_pos);
}

inline ProjectionSlice prompt_shape(const Engine &e, unsigned base, unsigned rows,
                                    ProjectionSlice fallback) {
    const auto &plan = (e.owner ? e.owner : &e)->plan;
    if (base >= plan.rows.size()) return fallback;
    const auto &item = plan.rows[base];
    if (item.slot_index >= plan.slots.size()) return fallback;
    const auto slice = prompt_slice(plan.slots[item.slot_index],item.abs_pos);
    if (slice.original && rows <= slice.original-slice.offset) return slice;
    if (e.pipe && plan.rows.size() <= kAttnBatchRows) return {unsigned(plan.rows.size()),base};
    return fallback;
}

struct PromptPartition {
    unsigned cut;
    bool ordered;
};

inline PromptPartition prompt_partition(const StepPlan &plan, std::span<const Run> runs,
                                        unsigned rows, bool dual) {
    if (runs.size() == 1) {
        const auto &lead = runs.front();
        const auto slice = prompt_block(plan.slots[lead.slot_index],lead.p0);
        const unsigned left = slice.original-slice.offset;
        // An unaligned physical ring can touch three absolute slices.
        if (left && left < rows) return {left,rows-left > kAttnBatchRows};
    } else if (std::any_of(runs.begin(),runs.end(),[&](const Run &r) {
                   return plan.slots[r.slot_index].kind == 1;
               })) {
        return {rows,true};
    }
    const bool split = dual || rows > kAttnBatchRows;
    return {PrefillSchedule{rows,split ? 2u : 1u}.count(0),false};
}

inline unsigned prompt_tile_end(const StepPlan &plan, unsigned first) {
    const auto &row = plan.rows[first];
    const auto &slot = plan.slots[row.slot_index];
    unsigned stop = first+1;
    while (stop < plan.rows.size()) {
        const auto next = plan.rows[stop].slot_index;
        if (slot.kind == 1 ? next != row.slot_index : plan.slots[next].kind == 1) break;
        ++stop;
    }
    const auto part = prompt_block(slot,row.abs_pos);
    if (part.original) return std::min(stop,first+part.original-part.offset);
    if (stop-first > kAttnBatchRows) return first+PrefillSchedule{stop-first,2}.begin(1);
    return stop;
}

hm_engine_status_t do_attention_layer(Engine &e, ModelWeights::LayerW &L, int layer,
                                      uint32_t rows, const uint16_t *x_norm,
                                      std::span<const Run> runs,
                                      uint32_t base, const uint16_t **direct,
                                      OutputReduction *reserved, ProjectionSlice slice = {}, bool second = false,
                                      bool long_attn = false);

hm_engine_status_t engine_connect_fabric(Engine &e, const hm_runtime_fabric_config_t &cfg);
bool engine_release_fabric(Engine &e);
hm_engine_status_t load_shards(Engine &e, const hm_load_shards_req_t &req, hm_load_shards_out_t *out);
void release_vision_shard(ModelWeights &w);
bool replicated_decode(const ModelWeights &w);
struct WorkspaceBytes {
    size_t arena = 0, private_lane = 0, grouped = 0, staging = 0, pages = 0;
    size_t experts = 0, signals = 0;
    size_t device_total() const { return arena+pages+experts+signals+sizeof(uint32_t); }
    size_t total() const { return device_total()+staging; }
};
WorkspaceBytes workspace_layout(Engine &e);
hm_engine_status_t workspace_init(Engine &e);
bool workspace_free(Engine &e);
bool valid_spec_batch(const StepPlan &plan);
hm_engine_status_t step_plan_build(Engine &e, const hm_step_batch_t &batch, StepPlan &plan);
hm_engine_status_t step_plan_broadcast(Engine &e, StepPlan &plan, bool is_rank0);
hm_engine_status_t plan_build_words(const StepPlan &plan, std::vector<uint32_t> &words);
void plan_parse_words(const std::vector<uint32_t> &words, StepPlan &plan);
hm_engine_status_t forward_execute(Engine &e, const StepPlan &plan, hm_token_cb_t cb, void *ctx);
hm_engine_status_t sample_row(Engine &e, const float *local_logits, uint32_t n_local,
                              uint32_t col_off, const SampleParams &sp, uint64_t step_id,
                              uint32_t seq_id, uint32_t emit_index, uint32_t *token_out);
hm_engine_status_t project_hc(Engine &e, const uint16_t *cur, const TensorRef &fn, unsigned rows,
                              unsigned original = 0);
hm_engine_status_t linear_bf16_to_bf16(Engine &e, const uint16_t *x, const TensorRef &w,
                                       const TensorRef *scale, uint32_t rows, uint16_t *out,
                                       unsigned original = 0);
hm_engine_status_t linear_bf16_to_f32(Engine &e, const uint16_t *x, const TensorRef &w,
                                      uint32_t rows, float *out, unsigned original = 0);
hm_engine_status_t linear_bf16_to_f32_cached(Engine &e, const uint16_t *x, const TensorRef &w,
                                             uint32_t rows, float *out);
hm_engine_status_t apply_wo_a(Engine &e, const ModelWeights::LayerW &L, uint32_t rows,
                              const uint16_t *x_bf16, uint16_t *y_bf16, bool preserve_rows = false,
                              ProjectionSlice slice = {});
constexpr uint32_t kPickBytes = sizeof(float)+sizeof(uint16_t);
constexpr uint32_t kInlinePicks = HM_RDMA_INLINE_MAX_BYTES/kPickBytes;
static_assert(kInlinePicks >= kDflySlots && (kVocab/32+2)/3*32 <= UINT16_MAX);
hm_engine_status_t agree_token(Engine &e, uint32_t token);
hm_engine_status_t inline_pick_batch(Engine &e, const float *scores, const uint32_t *tokens,
                                     uint32_t count, uint32_t *chosen);
struct ShardedSoftmaxGlobal {
    float max_v = 0.f;
    double sum_v = 0.0;
    double w[3] = {0.0, 0.0, 0.0};
    float local_max[3] = {0.f, 0.f, 0.f};
    float local_sum[3] = {0.f, 0.f, 0.f};
    float draft_logit = -INFINITY;
    bool has_draft = false;
};
bool combine_sharded_softmax_stats(const float local_max[3], const float local_sum[3],
                                   ShardedSoftmaxGlobal &out);
void select_sharded_owner(const double w[3], const float local_sum[3], double u_unit,
                          int &owner, float &local_target);
hm_engine_status_t exchange_softmax_stats(Engine &e, const float *local_max,
                                          const float *local_sum,
                                          const float *local_draft_logit,
                                          const uint32_t *draft_tokens, uint32_t count,
                                          ShardedSoftmaxGlobal *out);
hm_engine_status_t exchange_sharded_samples(Engine &e, const int *owners,
                                            const uint32_t *local_tokens,
                                            const float *local_logits, bool with_logits,
                                            uint32_t count, uint32_t *out_tokens,
                                            float *out_logits);
hm_engine_status_t exchange_residual_sums(Engine &e, const float *local_sums, uint32_t count,
                                          float (*out_sums)[3]);
hm_engine_status_t readback_pick(Engine &e, uint32_t *chosen);
hm_engine_status_t save_predecessor(Engine &e, SeqState &seq, uint32_t first, uint32_t count);
hm_engine_status_t dspine2_init_caches(Engine &e);
struct Dspine2SaveRequest {
    SeqState *seq = nullptr;
    uint32_t first = 0;
    uint32_t count = 0;
};
hm_engine_status_t dspine2_save_predecessor(Engine &e, SeqState &seq, uint32_t first, uint32_t count);
hm_engine_status_t dspine2_save_predecessor_batch(Engine &e,
                                                  std::span<const Dspine2SaveRequest> requests);
hm_engine_status_t greedy_verify_picks(Engine &e, const StepPlan &plan, uint32_t remaining,
                                       uint32_t eos);
hm_engine_status_t mtp_seed(Engine &e, uint32_t rows, std::span<const int> row_seqslot,
                            uint32_t first = 0, bool committed_only = false);
hm_engine_status_t readback_args(Engine &e, uint32_t rows);
bool apply_external_seed(Engine &e, SeqState &seq, unsigned limit);
hm_engine_status_t plan_drafts(Engine &e, std::span<const DraftRequest> requests,
                               unsigned active, DraftBatch &batch, uint64_t defer_step = 0);
struct Dspine2HybridBudget {
    uint32_t global_room = kSpecBatchRows;
    uint32_t hybrid_room = kDspine2HybridMaxRows;
    uint32_t slot_max_drafts[kDspine2Slots]{};
    bool has_slot_max_drafts = false;
};
struct Dspine2DraftBudget {
    uint32_t global_room = kSpecBatchRows;
    uint32_t hybrid_used = 0;
    uint32_t hybrid_reserved = 0;
    uint32_t active_streams = 0;
    uint32_t slot_max_drafts[kMaxSeqSlots]{};
    bool has_slot_limits = false;
};
using DraftRunner = hm_engine_status_t(Engine &, const DraftBatch &, uint64_t);
DraftRunner run_drafts;
hm_engine_status_t run_drafts_budgeted(Engine &e, const DraftBatch &batch, uint64_t step,
                                       Dspine2DraftBudget &budget);
DsparkBatch dspark_backbone(const Engine &e, const DsparkBatch &head, unsigned *indices);
hm_engine_status_t resolve_drafts(Engine &e, StepPlan &plan, DraftRunner &run = run_drafts);
hm_engine_status_t dfly_draft_batch(Engine &e, const DflyBatch &batch, bool greedy, uint64_t step);
hm_engine_status_t dspine2_draft_batch(Engine &e, const Dspine2Batch &batch, bool greedy,
                                       uint64_t step, uint32_t active_streams = 0,
                                       Dspine2DraftBudget *budget = nullptr);
hm_engine_status_t dspine2_select_token(Engine &e, SeqState &seq, const uint32_t *cand_ids,
                                        const float *cand_scores, uint32_t k_cand, bool greedy,
                                        uint64_t step_id, uint32_t depth,
                                        SeqState::SparseQRow *out_sparse, uint32_t *out_tok,
                                        double *out_prob = nullptr);
hm_engine_status_t dspine2_pass1_prefix_lengths(Engine &e, const Dspine2Batch &batch,
                                                const uint32_t *merged_ids,
                                                const float *merged_vals, uint32_t k_cand,
                                                double min_cum_prob, uint8_t *out_k);
void dspine2_update_greedy_active(uint32_t bs, const Dspine2Batch &batch, uint32_t j,
                                  const double *step_probs, double min_cum_prob, double *cum_prob,
                                  uint32_t &active_mask);
double dspine2_stream_min_cum_prob(double base_min_cum_prob, uint32_t active_streams);
hm_engine_status_t dspine2_hybrid_suffix_extend(Engine &e, const Dspine2Batch &batch, bool greedy,
                                                const Dspine2HybridBudget *budget = nullptr);
hm_engine_status_t dspine2_agree_error_and_payload(Engine &e, hm_engine_status_t local_st,
                                                   const void *local_payload,
                                                   uint32_t payload_bytes, void *owner_payload,
                                                   uint32_t owner_rank = 0u);
void dspine2_merge_topk(const uint32_t *rank_ids, const float *rank_vals, uint32_t rows,
                        uint32_t k_per_rank, uint32_t k_out, uint32_t *out_ids, float *out_vals,
                        bool ordered = true);
hm_engine_status_t propose_batch(Engine &e, std::span<const DraftRequest> requests,
                                 unsigned active, uint64_t step);
uint32_t ngram_draft(const TokenHistory &h, uint32_t *drafts, uint32_t limit, uint32_t minimum);
uint32_t ngram_draft_extended(const TokenHistory &h, uint32_t anchor, const uint32_t *drafts,
                              uint32_t k_ds, uint32_t *out_ext, uint32_t max_ext, uint32_t minimum);
hm_engine_status_t run_step(Engine &e, const hm_step_batch_t &batch, hm_token_cb_t cb, void *ctx);
hm_engine_status_t run_worker(Engine &e);
void seq_reset(Engine &e, SeqState &s);
SeqState *seq_lookup(Engine &e, uint32_t seq_id, bool create);

/* Device glue kernel wrappers (runtime_ops.hip). All buffers are device pointers. */
namespace ops {
void set_ctx(void *stream, uint32_t *device_error);
void dfly_norm(const uint16_t *x, const uint16_t *w, uint16_t *out, uint32_t rows,
               CorrectionRows limits = {});
void dfly_prepare(Engine &e, const DflyBatch &batch);
void dfly_anchors(Engine &e, const DflyBatch &batch);
void dfly_fuse(Engine &e, const DflyBatch &batch, const uint16_t *projection);
void dfly_combine(Engine &e, const uint16_t *result, unsigned live, unsigned slot);
hm_engine_status_t dense_rows(const TensorRef &w, const uint16_t *x, unsigned rows, void *out,
                              hm_dtype_t dtype, const unsigned *ids = nullptr, unsigned count = 0);
template<class T>
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline T *dfly_global_row(T *pool, uint32_t cap, uint32_t page, uint32_t pos) {
    return page < cap ? pool + (size_t(page)*kWindow + pos%kWindow)*kKVDim : nullptr;
}
void dfly_global_kv_store(Engine &e, uint32_t slot, uint32_t rows, bool decode = false);
void dfly_context(Engine &e, const SeqState &s, uint32_t stage, uint32_t pos);
void dfly_context(Engine &e, const DflyBatch &batch, unsigned stage);
// HMZ3 escape prefixes are indexed in the original, unsliced matrix.
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline hm::ZipStrip correction_weights(const uint16_t *raw, hm_zip3 packed, unsigned row,
                                        unsigned col, bool embedding) {
    size_t i = size_t(row)*2*kHidden + (embedding ? kHidden : 0) + col;
    if (packed.sign_mantissa) return hm::unzip8(packed, hm::zip_block(packed, i/32), i);
    hm::ZipStrip v;
    __builtin_memcpy(&v, raw+i, sizeof(v));
    return v;
}
// A negative slot starts the live hidden projections. A nonnegative slot completes one embedding.
hm_engine_status_t dfly_project(Engine &e, const uint16_t *input, int slot,
                                unsigned live = 1, unsigned sequences = 1,
                                CorrectionRows limits = {});
void dfly_attention(Engine &e, const ModelWeights::LayerW &l, uint32_t pos, unsigned sequences = 1);
void dfly_correction(Engine &e, uint32_t slot, uint32_t pos, const uint16_t *gate,
                     unsigned live = 1, unsigned sequences = 1);
void dfly_shortlist(const float *logits, uint32_t n, uint32_t k, uint32_t *ids, unsigned rows = 5);
/* DSpine2 device kernels (runtime_ops.hip). */
void dspine2_union_l32_l36(const int32_t *l36, const int32_t *l32, int32_t *out, uint32_t count = 1);
void dspine2_aux_norm_cat(const uint16_t *aux, const uint16_t *w0, const uint16_t *w1,
                          const uint16_t *w2, const uint16_t *w3, uint16_t *out, uint32_t rows);
void dspine2_silu_sigmoid_mul(const uint16_t *a_in, const uint16_t *g_in, const uint16_t *g_bias,
                              uint16_t *out, uint32_t rows, uint32_t cols);
void dspine2_swa_residual_scatter(uint16_t *ring, const uint8_t *target_win_ring,
                                  const uint16_t *swa_kv, const uint16_t *swa_kv_norm,
                                  const uint16_t *swa_gate, const uint32_t *positions, uint32_t rows);
void dspine2_prepare(Engine &e, const Dspine2Batch &batch);
void dspine2_embed_from_core(const uint16_t *core_embed_rep, Dspine2PrevToks anchor_core_idx,
                             uint32_t mask_core_idx, uint32_t bs, uint16_t *x_blocks,
                             uint16_t *anchor_embeds);
void dspine2_scatter_bf16_rows(const uint16_t *src_chunk, const uint32_t *src_dst_pairs,
                               uint32_t count, uint16_t *dst_table);
void dspine2_entry_norm_cat(const Dspine2Batch &batch, const uint16_t *x_blocks,
                            const uint16_t *mtp_enorm, const uint16_t *mtp_hnorm,
                            const uint16_t *ctx_enorm, const uint16_t *ctx_hnorm,
                            uint16_t *mtp_eh_out, uint16_t *ctx_eh_out, float *raw_slot0_rms);
void dspine2_entry_finish(const Dspine2Batch &batch, uint16_t *x_blocks,
                          const uint16_t *mtp_delta, const uint16_t *mtp_gate,
                          const uint16_t *slot_embed, const uint16_t *ctx_deltas,
                          const float *raw_slot0_rms, uint16_t *hc_out);
void dspine2_context(Engine &e, const Dspine2Batch &batch, unsigned stage);
void dspine2_attention(Engine &e, const ModelWeights::LayerW &l, const Dspine2Batch &batch);
void dspine2_hc_collapse(const uint16_t *streams, const float *hc24, uint16_t *out, uint32_t rows);
void dspine2_silu_mul_unclipped(const uint16_t *gate, const uint16_t *up, uint16_t *out,
                                uint32_t rows, uint32_t cols);
void dspine2_silu_bf16(const uint16_t *in, uint16_t *out, size_t n);
void dspine2_spine_res_add(const uint16_t *hn_s, const uint16_t *up_out, float res_scale,
                           uint16_t *h_q, uint32_t rows);
void dspine2_topk_local(const float *logits, uint32_t rows, uint32_t n_local, uint32_t col_off,
                        uint32_t k, uint32_t *ids_out, float *vals_out);
void dspine2_spine_soft_embed(const uint32_t *top16_core_idx, const float *top16_vals,
                              const uint16_t *core_embed_rep, const uint16_t *anchor_embeds,
                              float beta, const uint16_t *emb_norm_w, uint16_t *en_out,
                              uint32_t bs);
void dspine2_spine_alibi_recur(const uint16_t *q, const uint16_t *k, const uint16_t *v,
                               float *u_state, const float *rec_gate_sig, uint32_t bs,
                               uint32_t hop, uint16_t *u_write_bf16);
void dspine2_spine_write_lift(uint16_t *streams, const uint16_t *h_pre, const float *hc24,
                              const uint16_t *w_out, float write_scale, uint32_t bs);
void dspine2_tail_hoist_norm(const uint16_t *h_base, const uint16_t *tail_h_norm_w,
                             uint16_t *hn_out, float *rms_base_out, uint32_t bs);
void dspine2_tail_step_act(const uint16_t *tail_gu_e_cache, Dspine2PrevToks prev_tokens,
                           const uint16_t *gh_all, const uint16_t *uh_all, uint32_t slot,
                           uint32_t local_inter, uint16_t *act_out, uint32_t bs);
void dspine2_tail_rms_align(const uint16_t *h_base, const uint16_t *down_out,
                            float tail_scale1, const float *rms_all, uint32_t slot,
                            uint16_t *h_corr_out, uint32_t bs);
void dspine2_gather_head_rows(const TensorRef &w, const uint32_t *global_ids, uint32_t count,
                              uint32_t row_off, uint16_t *out);
void dspine2_unzip_cols(const TensorRef &w, uint32_t col_start, uint32_t cols_out, uint16_t *out);
void dspine2_interleave_gu(const uint16_t *g_in, const uint16_t *u_in, uint16_t *dst,
                           uint32_t rows, uint32_t inter);
hm_engine_status_t dspine2_cand_score_shard(const TensorRef &head, const uint16_t *h_corr,
                                            const uint32_t *cand_ids, uint32_t bs, uint32_t k_cand,
                                            uint32_t head_off, uint32_t head_rows, float *scores_out);
hm_engine_status_t dspine2_cand_score_shard_compact(const TensorRef &head, const uint16_t *h_corr,
                                                    const uint32_t *entries, uint32_t entry_count,
                                                    uint32_t k_cand, uint32_t head_rows,
                                                    float *scores_out);
void embed_gather(const TensorRef &weight, uint32_t rows, const uint32_t *tokens,
                  uint16_t *out, uint32_t out_cols, uint32_t token = 0);
void pack_group_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t src_stride,
                          uint32_t col_off, uint32_t cols, uint16_t *dst);
void scatter_group_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                             uint32_t dst_stride, uint16_t *dst);
void cast_f32_bf16(const float *src, uint16_t *dst, size_t n);
void cast_bf16_f32(const uint16_t *src, float *dst, size_t n);
void fill_zero(void *dst, size_t bytes);
bool signal_seq(void *stream, uint64_t *flag, uint64_t seq,
                const uint32_t *device_error = nullptr,
                uint32_t *device_error_mirror = nullptr);
bool wait_flag(void *stream, const uint64_t *flag, uint64_t seq, uint32_t *device_error);
void hc_proj(const uint16_t *x, const float *fn, uint32_t local_rows, uint32_t n_rows,
             uint32_t col_off, uint32_t out_cols, float *out, float *partial,
             uint32_t *counters, unsigned original = 0);
hm_engine_status_t hc_proj_sinkhorn(const uint16_t *x, const float *fn, uint32_t n_rows,
                                    const float *scale, const float *base, float *hc_mix_out,
                                    float *sinkhorn_out, float *partial, uint32_t *counters);
hm_engine_status_t pack_window_fused(uint16_t *kv_full, const uint16_t *kv_norm,
                                     const uint32_t *positions, uint32_t rows, int layer,
                                     uint8_t *packed_out, uint16_t *dfly_dst = nullptr);
hm_engine_status_t qnorm_and_pack_window(uint16_t *qr_full, const uint16_t *q_norm,
                                         uint16_t *kv_full, const uint16_t *kv_norm,
                                         const uint32_t *positions, uint32_t rows, int layer,
                                         uint8_t *packed_out, uint16_t *dfly_dst = nullptr,
                                         bool write_unpacked = false);
hm_engine_status_t head_gemv_local_argmax(const TensorRef &w, const uint16_t *x, uint32_t rows,
                                          uint32_t col_off, uint32_t *tokens, float *vals,
                                          uint32_t *scratch_counters,
                                          const float *main_logits = nullptr,
                                          const uint32_t *indices = nullptr);
// Match the four multiply-adds in the unfused gfx11 mix before squaring for RMSNorm.
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline uint16_t hc_pre_value(const float *p, uint16_t a, uint16_t b, uint16_t c, uint16_t d) {
    float v = fmaf(p[0], hm::expand(a), p[1]*hm::expand(b));
    v = fmaf(p[2], hm::expand(c), v);
    return hm::bf16(fmaf(p[3], hm::expand(d), v));
}
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline uint16_t hc_norm_value(uint16_t mixed, float inv, uint16_t weight) {
    return hm::bf16(hm::expand(mixed) * inv * hm::expand(weight));
}
hm_engine_status_t hc_pre_rmsnorm(const uint16_t *x, const float *pre, uint32_t pre_stride,
                                 const uint16_t *weight, uint32_t rows, uint16_t *y);
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline uint16_t dfly_norm_value(uint16_t x, float inv, uint16_t weight) {
    return hm::bf16(hm::expand(weight) * hm::expand(hm::bf16(hm::expand(x) * inv)));
}
void dfly_pre_norm(const uint16_t *x, const float *pre, const uint16_t *weight, uint16_t *out,
                   unsigned rows = kDflyRows);
void hc_post(const uint16_t *x, const uint16_t *resid, const float *out24, uint32_t rows,
             uint16_t *y);
void rope_apply_heads(uint16_t *x, const uint32_t *positions, uint32_t rows, uint32_t heads,
                      uint32_t head_dim, uint32_t last_dims, int layer);
void rope_apply(uint16_t *x, const uint32_t *positions, uint32_t rows, uint32_t width,
                uint32_t last_dims, int layer, int inverse);
void hc_mean(const uint16_t *h, uint32_t rows, uint16_t *out, uint32_t out_off,
             uint32_t out_stride);
void swiglu_bf16(const uint16_t *gate, const uint16_t *up, const float *route, uint32_t rows,
                 uint32_t inter, uint16_t *out);
void mul_cast_bf16(const float *x, float scale, uint16_t *y, size_t n);
void scale_round_bf16_to_f32(const uint16_t *x, float scale, float *y, size_t n);
void bias_cast_bf16(const float *x, const uint16_t *bias, uint16_t *y, uint32_t rows,
                    uint32_t cols);
void copy_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                    uint32_t total_cols, uint16_t *dst);
void copy_cols_f32(const float *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                   uint32_t total_cols, float *dst);
void dequant_engram_rows(const uint8_t *payload, uint16_t *out, uint32_t rows,
                         const DecodeState *decode = nullptr, unsigned layer = 0,
                         const uint64_t *guard = nullptr);
bool cp_transfer(const CpBuffers *slot, const uint64_t *guard, const void *src, void *dst,
                 unsigned bytes);
void engram_gate(const uint16_t *x, const uint16_t *kv, const uint16_t *qw, const uint16_t *kw,
                 const uint8_t *mask, uint32_t rows, uint16_t *out);
void engram_accum_f32(float *y01, const float *y2, uint32_t n);
void engram_sum_to_bf16(const float *y01, const float *y2, uint16_t *out, uint32_t n);
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline unsigned pair_end(unsigned start, unsigned group) { return 2*group+1-(start&1u); }
inline unsigned used_pages(unsigned tokens) { return (tokens+HM_PAGE_TOKENS-1)/HM_PAGE_TOKENS; }
void compression_step(const float *kv_cur, const float *gate_cur, uint32_t rows,
                      uint32_t start_pos, float *state_kv, float *state_gate, float *kv_pairs,
                      float *gate_pairs, const DecodeState *decode = nullptr, unsigned compressor = 0);
constexpr unsigned kDecodePages = kIndexTopK/kWindow;
static_assert(std::size(kDecodeRows)*kDecodePages <= 64); // k_decode_groups launch
constexpr int32_t kInvalidScale = -2;
#if defined(__HIP__)
__attribute__((host,device))
#endif
constexpr bool valid_latent_scale(unsigned code) { return code > 0 && code < 127; }
void decode_groups(Engine &e, unsigned cr, unsigned groups);
void decode_gather(Engine &e, unsigned layer, unsigned source, unsigned rows, int stage,
                   bool reuse = false, bool sparse = false);
void pack_q_index(const uint16_t *q, uint8_t *out, uint32_t rows);
void table_fill_rows(uint32_t *dst, const uint32_t *src, uint32_t rows, uint32_t stride, unsigned used);
void fill_index_lengths(const uint32_t *positions, uint32_t cr, uint32_t rows, uint32_t *lengths);
void fill_identity_topk(const uint32_t *positions, uint32_t cr, uint32_t rows, uint32_t *topk_pos,
                        uint32_t *cand_ids);
void fill_group_bounds(uint32_t p0, uint32_t cr, uint32_t gcount, uint32_t *last,
                       uint32_t *start);
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline int32_t shared_kv_index(uint32_t pos, uint32_t col, uint32_t w_start, uint32_t win_span,
                               uint32_t cr, const uint32_t *picks, const int32_t *unpacked) {
    uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0;
    uint32_t count = pos + 1 - lo;
    if (col < count) return int32_t(lo - w_start + col);
    uint32_t t = col - count;
    uint32_t available = cr ? (pos + 1) / cr : 0;
    if (t >= kIndexTopK || t >= available) return -1;
    uint32_t group = picks ? picks[t] : t;
    // A missing physical page was masked by the unpacker. Never turn it into a zero key.
    return group < available ? unpacked[win_span + group] : -1;
}
void shared_kv_indices(int32_t *out, const uint32_t *positions, uint32_t rows, uint32_t width,
                       uint32_t w_start, uint32_t win_span, uint32_t cr,
                       const uint32_t *picks, const int32_t *unpacked);
/* A ratio-two lane whose dense latent history outgrew the shared bank keeps
 * the window plus as much history as fits in the lane bank and moves only the
 * tail into tmp_bf16, which aliases the index scratch and therefore never
 * survives a layer. Slots stay lane-global: [0,win_span) window,
 * [win_span,split) dense, [split,slots) tail. Only a genuine overflow with a
 * strict row saving may take this route; see split_kv_plan. Nothing is reused
 * across layers, so no stale bank row can be read. */
struct SplitKv {
    uint32_t win_span = 0, dense = 0, overflow = 0, split = 0, slots = 0;
    bool usable() const { return overflow != 0; }
};
// Structural gate, not a speed claim. The split adds one index-remap launch
// per participating layer and a uniform address select, and neither cost is
// measured here, so require the materialized row count to at least halve.
constexpr uint32_t kSplitMinGain = 2;
inline SplitKv split_kv_layout(uint32_t win_span, uint32_t n_run) {
    SplitKv s{};
    if (!win_span || win_span > kSoloKvWidth || n_run > UINT32_MAX - win_span) return s;
    s.win_span = win_span;
    s.slots = win_span + n_run;
    s.dense = std::min(n_run, kSoloKvWidth - win_span);
    s.overflow = n_run - s.dense;
    s.split = win_span + s.dense;
    // The tail carries its own signed map behind the expanded rows.
    if (size_t(s.overflow) * (size_t(kHeadDim) * 2u + sizeof(int32_t)) > kTmpBf16Bytes) return {};
    return s;
}
// Rows written by the untouched per-batch route on one layer.
inline uint64_t split_kv_batch_rows(uint32_t p0, uint32_t count, uint32_t cr) {
    uint64_t rows = 0;
    for (uint32_t off = 0; off < count;) {
        const LongKvBatch batch(p0 + off, count - off, cr);
        rows += uint64_t(batch.rows) * batch.max_picks + batch.span;
        off += batch.rows;
    }
    return rows;
}
struct SplitKvPlan {
    SplitKv layout{};
    bool use = false;
};
struct SplitKvRequest {
    uint32_t p0 = 0, count = 0, cr = 0;
    bool prefill = false, selected = false, distributed = false;
    bool scratch_aligned = false;
};
/* Pure host predicate, total for every input. distributed must reflect whether
 * index_queries sends this run through distributed scoring (including the root
 * engine); callers derive it with the same dist_idx::eligible predicate.
 * window_tmp is built for every accepted shape because defer_window_shared
 * requires total_width <= kSoloKvWidth, which is exactly the zero-overflow case
 * this route rejects. */
inline SplitKvPlan split_kv_plan(const SplitKvRequest &q) {
    SplitKvPlan plan{};
    if (q.distributed || q.selected || !q.prefill || !q.scratch_aligned) return plan;
    if (q.cr != 2 || q.count < 2 || q.count > kAttnBatchRows || q.p0 > HM_CONTEXT_MAX - q.count)
        return plan;
    const uint32_t w_end = q.p0 + q.count - 1;
    const uint32_t w_start = q.p0 >= uint32_t(kWindow - 1) ? q.p0 - uint32_t(kWindow - 1) : 0;
    const uint32_t win_span = w_end - w_start + 1;
    const uint32_t n_run = (w_end + 1) / 2;
    plan.layout = split_kv_layout(win_span, n_run);
    if (!plan.layout.usable()) return plan;
    const uint64_t batch_rows = split_kv_batch_rows(q.p0, q.count, q.cr);
    const uint64_t split_rows = uint64_t(win_span) + n_run;
    plan.use = split_rows * kSplitMinGain <= batch_rows;
    return plan;
}
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline int32_t split_kv_index(uint32_t pos, uint32_t col, uint32_t w_start, uint32_t win_span,
                              uint32_t cr, uint32_t dense, const uint32_t *picks,
                              const int32_t *unpacked, const int32_t *overflow_map) {
    uint32_t lo = pos >= kWindow - 1u ? pos - (kWindow - 1u) : 0;
    uint32_t count = pos + 1 - lo;
    if (col < count) return int32_t(lo - w_start + col);
    uint32_t t = col - count;
    uint32_t available = cr ? (pos + 1) / cr : 0;
    if (t >= kIndexTopK || t >= available) return -1;
    uint32_t group = picks ? picks[t] : t;
    // Same masking as shared_kv_index. The per-batch route trusts the picker
    // instead, so the two agree on every causal pick and differ only on a
    // pick the selector can never emit.
    if (group >= available) return -1;
    return group <= dense ? unpacked[win_span + group] : overflow_map[group - dense];
}
hm_engine_status_t attention_kv_build_split(const uint8_t *window_packed, uint32_t win_span,
                                            const uint8_t *pages, const uint32_t *table,
                                            uint32_t page_count, uint32_t source, uint32_t dense,
                                            uint32_t overflow, uint16_t *kv_out, int32_t *idx_out,
                                            uint16_t *kv_hi, int32_t *idx_hi);
hm_engine_status_t split_kv_indices(int32_t *out, LongKvBatch batch, const uint32_t *positions,
                                    uint32_t w_start, uint32_t win_span, uint32_t cr,
                                    uint32_t dense, const uint32_t *picks, const int32_t *unpacked,
                                    const int32_t *overflow_map);
/* Host sequence for one accepted split run. Every chunk remap is staged in a
 * disjoint slice of attn_idx_batch (capacity bounds count*stride) and checked
 * before the first attention consumer launches, so a failed build or remap
 * never exposes stale indices to a consumer. */
struct SplitKvRun {
    hm_context ctx{};
    SplitKv layout{};
    uint32_t p0 = 0, count = 0, cr = 0, w_start = 0, layer = 0, source = 0;
    uint32_t base = 0, r0 = 0, local_heads = 0;
    const uint8_t *window_tmp = nullptr, *pages = nullptr;
    const uint32_t *table = nullptr;
    uint32_t page_count = 0;
    uint16_t *bank = nullptr;
    int32_t *map = nullptr, *attn_idx_batch = nullptr;
    uint16_t *tmp_bf16 = nullptr;
    const uint32_t *row_pos_dev = nullptr, *topk_pos = nullptr;
    const uint16_t *q_buf = nullptr;
    const float *sink = nullptr;
    uint8_t *attn_packed = nullptr;
    hm_engine_status_t run() const {
        if (!layout.usable() || !layout.slots || !count || count > kAttnBatchRows)
            return HM_ENGINE_E_INVALID;
        auto *kv_hi = tmp_bf16;
        auto *idx_hi = reinterpret_cast<int32_t *>(tmp_bf16 + size_t(layout.overflow) * kHeadDim);
        hm_engine_status_t st = attention_kv_build_split(
            window_tmp, layout.win_span, pages, table, page_count, source, layout.dense,
            layout.overflow, bank, map, kv_hi, idx_hi);
        if (st != HM_ENGINE_OK) return st;
        uint32_t staged = 0;
        for (uint32_t off = 0; off < count;) {
            const LongKvBatch batch(p0 + off, count - off, cr);
            st = split_kv_indices(attn_idx_batch + staged, batch, row_pos_dev + base + r0 + off,
                                  w_start, layout.win_span, cr, layout.dense,
                                  topk_pos + size_t(base + r0 + off) * kIndexTopK, map, idx_hi);
            if (st != HM_ENGINE_OK) return st;
            off += batch.rows;
            staged += batch.rows * batch.stride;
        }
        staged = 0;
        for (uint32_t off = 0; off < count;) {
            const LongKvBatch batch(p0 + off, count - off, cr);
            hm_attention pa{};
            pa.q = reinterpret_cast<const hm_bf16 *>(
                q_buf + size_t(r0 + off) * local_heads * kHeadDim);
            pa.kv = reinterpret_cast<const hm_bf16 *>(bank);
            pa.indices = attn_idx_batch + staged;
            pa.positions = row_pos_dev + base + r0 + off;
            pa.sink = sink;
            pa.tree = nullptr;
            pa.output = attn_packed + size_t(r0 + off) * local_heads * kWindowBytes;
            pa.m = batch.rows;
            pa.heads = local_heads;
            pa.width = batch.stride;
            pa.n = layout.slots;
            pa.layer = layer;
            pa.tree_start = 0;
            const hm::attention_split side{reinterpret_cast<const hm_bf16 *>(kv_hi),
                                           layout.split};
            if (hm::hm_sparse_mla_split(ctx, pa, side) != HM_OK) return HM_ENGINE_E_HIP;
            off += batch.rows;
            staged += batch.rows * batch.stride;
        }
        return HM_ENGINE_OK;
    }
};
void store_u32(uint32_t *dst, uint32_t value);
void gather_rows_bf16(const uint16_t *src, uint32_t src_cols, const uint32_t *rows,
                      uint32_t count, uint16_t *dst);
void scatter_add_rows_bf16_to_f32(const uint16_t *src, uint32_t cols, const uint32_t *rows,
                                  uint32_t count, float *dst);
void window_build_temp(uint8_t *packed_window, const uint8_t *ring, const uint8_t *cur_packed,
                       uint32_t w_start, uint32_t p0, uint32_t rows, uint8_t *save);
void window_ring_update(uint8_t *ring, const uint8_t *cur_packed, uint32_t p0, uint32_t rows);
void window_restore_span(uint8_t *ring, const uint8_t *snap, uint32_t p0, uint32_t row_start,
                         uint32_t rows, uint32_t packed_start);
void spec_comp_save(float *save_kv, float *save_gate, const float *kv_cur, const float *gate_cur,
                    uint32_t row0, uint32_t rows);
void unpack_fp8_rows(const uint8_t *src, uint16_t *dst, uint32_t rows);
void compress_multi(Engine &e, const AttentionBatch *batch, unsigned compressor, const uint16_t *norm);
void multi_tables(Engine &e, const AttentionBatch *batch, unsigned first, unsigned count,
                  unsigned stride, bool groups, bool store_dfly = false);
void multi_picks(Engine &e, const AttentionBatch *batch, unsigned stage, unsigned base);
void attention_kv_build_multi(Engine &e, const AttentionBatch &batch, unsigned layer,
                              unsigned source, unsigned cr, unsigned base, bool reuse = false);
void attention_kv_build(const uint8_t *window_packed, uint32_t win_count, const uint8_t *pages,
                        const uint32_t *table, uint32_t page_count, uint32_t source,
                        const int32_t *topk_pos, uint32_t topk_n, uint16_t *kv_out,
                        int32_t *idx_out, bool reuse = false);
hm_engine_status_t decode_kv_prep_m1(uint8_t *ring, const uint8_t *cur_packed, uint32_t w_start,
                                     uint32_t p0, const uint8_t *pages, const uint32_t *table,
                                     uint32_t page_count, uint32_t source, const int32_t *topk_pos,
                                     uint32_t topk_n, uint16_t *kv_out, int32_t *idx_out,
                                     bool reuse = false);
hm_engine_status_t attention_kv_build_direct(const uint8_t *ring, const uint8_t *cur_packed,
                                             uint32_t w_start, uint32_t p0, uint32_t cnt,
                                             uint8_t *save, const uint8_t *pages,
                                             const uint32_t *table, uint32_t page_count,
                                             uint32_t source, uint32_t n_run, uint16_t *kv_out,
                                             int32_t *idx_out, bool reuse = false);
hm_engine_status_t ring_update_and_shared_indices(uint8_t *ring, const uint8_t *cur_packed,
                                                  uint32_t p0, uint32_t cnt, int32_t *out,
                                                  const uint32_t *positions, uint32_t width,
                                                  uint32_t w_start, uint32_t win_span, uint32_t cr,
                                                  const uint32_t *picks, const int32_t *unpacked);
inline bool can_fuse_multi_kv_window(const AttentionBatch &batch, unsigned cr, bool reuse) {
    if (!batch.size || (cr != 0u && !reuse)) return false;
    for (unsigned i = 0; i < batch.size; ++i) {
        if (batch.entries[i].count != 1u || batch.entries[i].prefix != nullptr) return false;
    }
    return true;
}
struct Tier1LaunchCuts {
    uint32_t f1a = 0;
    uint32_t f1b = 0;
    uint32_t f2_f3 = 0;
    uint32_t f4 = 0;
    uint32_t f5 = 0;
    uint32_t f6 = 0;
    uint32_t dfly_d2d_copies = 0;
    constexpr uint32_t kernel_cuts() const { return f1a + f1b + f2_f3 + f4 + f5 + f6; }
    constexpr uint32_t total_cuts() const { return kernel_cuts() + dfly_d2d_copies; }
};
inline Tier1LaunchCuts tier1_eligible_launch_cuts(
    uint32_t rows, bool multi_seq, bool u2_shards, bool pair_qkv, bool kv_unpack_reuse,
    bool all_greedy, bool has_dfly = true, bool eager_non_graph = true,
    bool has_image_rows = false, bool replicated_dense = true) {
    Tier1LaunchCuts c{};
    if (!rows) return c;
    // F1a: 40 attn + 38 non-Engram ffn transitions (skips L0->L1 and L13->L14).
    for (int layer = 0; layer < kLayers; ++layer) {
        c.f1a += 1u;
        if (!is_engram_layer(layer + 1)) c.f1a += 1u;
    }
    // F1b: replicated 24-row HC projection + Sinkhorn for n <= 8.
    if (replicated_dense && rows <= 8u) c.f1b = uint32_t(kLayers) * 2u;
    // F2+F3: paired Q-norm + KV-norm + RoPE + FP8 window quant (or KV-only when unpaired).
    const bool paired = pair_qkv && rows <= 16u && replicated_dense;
    c.f2_f3 = uint32_t(kLayers) * (paired ? 3u : 2u);
    if (has_dfly) c.dfly_d2d_copies = 3u;
    // F4: eager non-graph KV prep / direct build / multi-seq window fusion.
    if (eager_non_graph) {
        if (!multi_seq && rows == 1u) {
            c.f4 = uint32_t(kLayers) * 2u;
        } else if (!multi_seq && rows > 1u && rows <= kAttnBatchRows) {
            c.f4 = uint32_t(kLayers) * 2u;
        } else if (multi_seq && rows > 1u) {
            for (int layer = 0; layer < kLayers; ++layer) {
                const bool cr0 = compress_ratio(layer) == 0;
                const bool reuse = kv_unpack_reuse && layer > 2 && !is_index_source(layer);
                if (cr0 || reuse) c.f4 += 1u;
            }
        }
    }
    // F5: MoE route + schedule/quant on text-only decode (M=1..8).
    if (!has_image_rows) {
        if (rows == 1u) c.f5 = uint32_t(kLayers);
        else if (rows >= 2u && rows <= 8u) c.f5 = uint32_t(kLayers) * (u2_shards ? 2u : 1u);
    }
    // F6: fused head GEMV + local argmax for all-greedy M <= 16.
    if (all_greedy && rows <= 16u) c.f6 = 1u;
    return c;
}
void attention_kv_build_batch(const uint8_t *window_packed, LongKvBatch batch,
                              const uint8_t *pages, const uint32_t *table, uint32_t page_count,
                              uint32_t source, const int32_t *topk_pos, uint16_t *kv_out,
                              int32_t *idx_out, bool reuse = false, bool roll = false,
                              bool roll_first = false);
void moe_route(const float *logits, const float *bias, const float *bias_vl,
               const uint8_t *image_mask, uint32_t rows, uint32_t experts, uint32_t topk,
               uint32_t *ids, float *weights, bool round_bf16 = false);
bool moe_bucket_jobs(const uint32_t *ids, uint32_t *counts, uint32_t *offsets, uint32_t *jobs,
                     uint32_t rows, uint32_t topk, uint32_t experts);
void logits_local_argmax(const float *logits, uint32_t rows, uint32_t n_local, uint32_t col_off,
                         uint32_t *tokens, float *vals, const uint32_t *ids = nullptr);
void logits_local_gumbel(const float *logits, uint32_t rows, uint32_t n_local, uint32_t col_off,
                         float inv_temp, uint64_t seed, uint64_t step, uint32_t rank,
                         uint32_t *tokens, float *scores);
struct SoftmaxStatsParams {
    uint32_t src_row;
    uint32_t save_row;
    uint32_t draft_tok;
    float inv_t;
};
struct SampleShardParams {
    uint32_t src_row;
    float inv_t;
    float local_max;
    float local_target;
};
struct ResidualRowParams {
    uint32_t p_row;
    uint32_t q_row;
    float inv_t_p;
    float max_p;
    float inv_z_p;
    float inv_t_q;
    float max_q;
    float inv_z_q;
    float local_target;
    uint32_t pad;
};
void logits_softmax_stats(const float *logits, const SoftmaxStatsParams *params, uint32_t count,
                          uint32_t n_local, float *out_max, float *out_sum,
                          float *save_dst = nullptr, uint32_t save_stride = 0);
void logits_verify_stats(const float *logits, const SoftmaxStatsParams *params, uint32_t count,
                         uint32_t n_local, uint32_t col_off, float *out_max, float *out_sum,
                         float *out_draft_logit);
void logits_sample_shard(const float *logits, const SampleShardParams *params, uint32_t count,
                         uint32_t n_local, uint32_t col_off, uint32_t *out_tokens,
                         float *out_logits);
void logits_residual_sum(const float *p_logits, const float *q_logits,
                         const ResidualRowParams *params, uint32_t count, uint32_t n_local,
                         uint32_t q_stride, float *out_sums);
void logits_sample_residual(const float *p_logits, const float *q_logits,
                            const ResidualRowParams *params, uint32_t count, uint32_t n_local,
                            uint32_t q_stride, uint32_t col_off, uint32_t *out_tokens);
void draft_metadata(Engine &e, const DsparkBatch &batch);
void draft_context(Engine &e, const DsparkBatch &batch, unsigned stage);
void head_add_markov(const float *main_logits, const float *markov_bias, uint32_t rows,
                     uint32_t n_local, const uint32_t *indices, float *out);
void image_merge(uint16_t *emb, const uint8_t *kinds, const uint32_t *embed_rows,
                 uint32_t rows, const uint16_t *img_start, const uint16_t *img_end,
                 const uint16_t *img_newline, const uint16_t *img_embeds);
void slice_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t src_cols, uint32_t col_off,
                     uint32_t cols, uint16_t *dst);
void ring_scatter_bf16(uint16_t *ring, const uint16_t *values, const uint32_t *positions,
                       uint32_t rows);
void add_f32_inplace(float *dst, const float *src, size_t n);
void vision_rope(uint16_t *x, uint32_t n_h, uint32_t n_w, uint32_t heads, uint32_t head_dim);
enum class VisionAttention { Reference, Strict, Wmma };
void vision_attention(const uint16_t *qkv, uint16_t *out, uint32_t n_tokens, VisionAttention mode);
void vision_silu_mul(const uint16_t *w1out, uint16_t *y, uint32_t rows, uint32_t inter);
void vision_gelu_bf16(const float *x, uint16_t *y, size_t n);
void vision_aligner_grid(const uint16_t *x, uint16_t *out, uint32_t n_h, uint32_t n_w,
                         uint32_t dim, uint32_t ratio);
void rms_norm_f32_bf16(const float *x, const uint16_t *w, uint16_t *y, uint32_t rows,
                       uint32_t width, float eps);
void add_bias_bf16(const uint16_t *x, const uint16_t *bias, uint16_t *y, uint32_t rows,
                   uint32_t cols);
void add_bf16(const uint16_t *a, const uint16_t *b, uint16_t *y, size_t n);
void expand_hc(const uint16_t *src, uint16_t *dst, uint32_t rows);
void pad_rows_bf16(const uint16_t *src, uint16_t *dst, uint32_t rows, uint32_t cols,
                   uint32_t out_cols);
void bias_gelu_bf16(const float *x, const uint16_t *bias, uint16_t *y, uint32_t rows,
                    uint32_t cols);
} // namespace ops

/* Host helpers shared across modules. */
hm_engine_status_t tokenizer_load(Engine &e, const char *path);
void tokenizer_free(Engine &e);
hm_engine_status_t tokenizer_encode(Engine &e, const hm_tokenize_req_t &req, hm_tokenize_out_t *out);
std::string tokenizer_decode(const Tok &tok, uint32_t token_id, bool *special);
std::string tokenizer_decode_id(const Engine &e, uint32_t token_id, bool *special);
void tokenizer_text(Engine &e, SeqState &seq, uint32_t token_id, std::string *out);
/* Image decode + preprocessing on rank 0; returns BF16 patches [n_vit, 588] in
 * a host malloc'ed buffer owned by the caller. */
bool image_decode_plan(const uint8_t *bytes, size_t len, const char *media_type, int *n_llm_h,
                       int *n_llm_w, int *n_vit_h, int *n_vit_w, uint16_t **patches_host);
hm_engine_status_t vision_gather_weights(Engine &e);
hm_engine_status_t dispatch_vision_slice(Engine &e, unsigned layer);
hm_engine_status_t vision_embed(Engine &e, ImageStore &img, unsigned offset, unsigned remaining,
                                int &h, int &w, VisionStage *stage = nullptr);
hm_engine_status_t vision_forward(Engine &e, int n_llm_h, int n_llm_w, int n_vit_h, int n_vit_w,
                                  const uint16_t *patches_host, uint16_t *out_embed_dev);

/* Fabric collectives over RDMA. */
hm_engine_status_t allreduce_f32(Engine &e, float *dev, uint32_t count);
struct F32HostReduction {
    hm_rdma_collective_t slot{};
    uint32_t count = 0;
    uint32_t pad = 0;
    hm_engine_status_t begin(Engine &e, uint32_t n);
    float *dest(float *fallback) const { return slot.tx ? static_cast<float *>(slot.tx) : fallback; }
    hm_engine_status_t finish(Engine &e, float *fallback, float *host_out);
};
hm_engine_status_t allreduce_f32_to_bf16(Engine &e, const float *dev, uint16_t *out_bf16,
                                         uint32_t count);
hm_engine_status_t allreduce_bf16_inplace(Engine &e, uint16_t *dev, uint32_t count,
                                             uint16_t *out = nullptr);
hm_engine_status_t drain_pipe(Engine &e);
hm_engine_status_t allgather_columns(Engine &e, const uint16_t *local, uint32_t rows,
        uint32_t cols, uint32_t offset, uint32_t total, uint16_t *full, ShardSplit split);
hm_engine_status_t allgather_columns(Engine &e, const float *local, uint32_t rows,
        uint32_t cols, uint32_t offset, uint32_t total, float *full, ShardSplit split);
hm_engine_status_t allgather_rows_f32(Engine &e, const float *local, uint32_t local_rows,
                                      uint32_t cols, uint32_t row_off, uint32_t total_rows,
                                      float *full);
hm_engine_status_t allgather_equal_bytes(Engine &e, const void *local_src, size_t per_rank_bytes,
                                         void *dst_3x);
hm_engine_status_t allgather_index_chunk(Engine &lane,
                                         const size_t offsets[HM_RDMA_WORLD_SIZE],
                                         const size_t bytes[HM_RDMA_WORLD_SIZE],
                                         uint8_t *wire_buf);
hm_engine_status_t allgather_engram_embed(Engine &e, const uint16_t *local_dev, uint32_t rows,
                                          uint16_t *full_dev);
hm_engine_status_t gather_engram_wkv_chunk(Engine &e, size_t len);
hm_engine_status_t broadcast_words(Engine &e, uint32_t *words, uint32_t n_words, bool is_rank0);
hm_engine_status_t broadcast_bf16(Engine &e, uint16_t *dev_vals, uint32_t count);
hm_engine_status_t gather_full_logits(Engine &e, const float *local_dev, uint32_t n_local,
                                      uint32_t col_off, float *host_full);
/* Gather n_rows contiguous local rows in one D2H copy and one allgather, then
 * transpose the rank-major wire layout into n_rows row-major kVocab rows. */
hm_engine_status_t gather_full_logits_batch(Engine &e, const float *local_dev, uint32_t n_rows,
                                            uint32_t n_local, uint32_t col_off, float *host_full);
hm_engine_status_t gather_full_logits_batch_owned(Engine &e, const float *local_dev,
                                                  uint32_t n_rows, uint32_t n_local,
                                                  uint32_t col_off, uint32_t owner_rank,
                                                  uint32_t world, float *host_full);
hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex, uint64_t timeout_ns);

inline bool use_cyclic_spec_verify(const Engine &e, uint32_t g) {
    const unsigned me = e.cfg.rank;
    return g >= 1u && g <= 18u && e.fabric.connected && e.fabric.rdma &&
           me < HM_RDMA_WORLD_SIZE &&
           unsigned(e.fabric.peer_link[(me + 1) % 3]) < HM_RDMA_LINKS &&
           unsigned(e.fabric.peer_link[(me + 2) % 3]) < HM_RDMA_LINKS &&
           e.fabric.peer_link[(me + 1) % 3] != e.fabric.peer_link[(me + 2) % 3];
}

template <class VerifyFn>
hm_engine_status_t cyclic_verify_exchange(Engine &e, uint32_t r0, uint32_t g, uint32_t count,
                                          uint32_t remaining, uint32_t eos_token_id,
                                          VerifyFn &&verify_one_row,
                                          std::vector<uint32_t> &emitted_tokens, bool &stop) {
    struct RowDecision {
        uint32_t tok;
        uint32_t flags; // bit 0: accepted, bit 1: error
    };
    static_assert(sizeof(RowDecision) == 8);
    RowDecision local_dec[6]{};
    static_assert(sizeof(local_dec) <= HM_RDMA_INLINE_MAX_BYTES);
    static_assert(HM_RDMA_WORLD_SIZE * (sizeof(local_dec) / sizeof(RowDecision)) >= 18u);
    static_assert(kDspine2HybridMaxRows <= 18u);
    static_assert(18u <= kMaxBatchLogitsRows);
    if (!g || g > 18u) return HM_ENGINE_E_PROTOCOL;
    const unsigned me = e.cfg.rank;
    const uint32_t max_owned = (g + 2u) / 3u;
    const uint32_t first_j = (me + 3u - (r0 % 3u)) % 3u;
    for (uint32_t j = first_j; j < g; j += 3u) {
        uint32_t tok = 0;
        bool acc = false;
        auto rst = verify_one_row(j, tok, acc);
        const uint32_t idx = j / 3u;
        if (rst != HM_ENGINE_OK || tok >= uint32_t(kVocab)) {
            local_dec[idx] = {0u, 2u};
        } else {
            local_dec[idx] = {tok, acc ? 1u : 0u};
        }
    }
    hm_rdma_inline_exchange_t ex{};
    ex.length = max_owned * uint32_t(sizeof(RowDecision));
    std::memcpy(ex.local, local_dec, ex.length);
    auto st = exchange_inline(e, ex, 0);
    if (st != HM_ENGINE_OK) return st;
    for (uint32_t j = 0; j < g; ++j) {
        const uint32_t r = r0 + j;
        if (emitted_tokens.size() >= remaining) {
            stop = true;
            break;
        }
        const unsigned owner = r % 3u;
        const uint32_t idx = j / 3u;
        RowDecision dec{};
        if (owner == me) {
            dec = local_dec[idx];
        } else {
            const int link = e.fabric.peer_link[owner];
            std::memcpy(&dec, ex.peer[link] + idx * sizeof(RowDecision), sizeof(RowDecision));
        }
        if ((dec.flags & 2u) || dec.tok >= uint32_t(kVocab)) return HM_ENGINE_E_PROTOCOL;
        emitted_tokens.push_back(dec.tok);
        if (r + 1 < count) {
            if (dec.flags & 1u) {
                if (eos_token_id != 0 && dec.tok == eos_token_id) {
                    stop = true;
                    break;
                }
                continue;
            }
            stop = true;
            break;
        }
    }
    return HM_ENGINE_OK;
}
hm_engine_status_t exchange_idle_worker(Engine &e, hm_rdma_inline_exchange_t &ex,
                                        uint64_t timeout_ns, uint32_t step_cmd);
hm_engine_status_t check_device_error(Engine &e);
void clear_device_error(Engine &e);

double mono_ns();

} // namespace hmrt

struct hm_engine : hmrt::Engine {};
#endif
