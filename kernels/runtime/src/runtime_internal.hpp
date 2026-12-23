#ifndef HM_RUNTIME_INTERNAL_HPP
#define HM_RUNTIME_INTERNAL_HPP

#include "halomesh_runtime.h"
#include "halomesh_kernels.h"
#include "halomesh_hmidx.h"
#include "halomesh_transport.h"
#include "../../hip/packed.hpp"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <memory>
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
constexpr uint32_t kNoiseToken = 128799;
constexpr uint32_t kImageToken = 129264;
constexpr uint32_t kBosId = 0, kEosId = 1, kPadId = 2;
constexpr int kMaxRows = 4096;
constexpr int kMaxSeqSlots = 64;
constexpr int kPageTableStride = HM_CONTEXT_MAX / HM_PAGE_TOKENS; /* 8192 */
constexpr int kWindowBytes = HM_WINDOW_BYTES;
constexpr int kMtpStages = 3;
constexpr size_t kRdmaMaxPayload = size_t(kMaxRows) * kHidden * sizeof(float);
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
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline uint64_t shortlist_key(float v, unsigned id) {
    unsigned u = v == 0.f ? 0u : __builtin_bit_cast(uint32_t, v);
    unsigned ordered = u & 0x80000000u ? ~u : u ^ 0x80000000u;
    return (uint64_t(ordered) << 16) | (65535u - id);
}
constexpr uint32_t kAttnBatchRows = kMaxRows;  /* maximum attention microbatch */
constexpr uint32_t kSpecSlots = HM_STEP_MAX_SLOTS;
constexpr uint32_t kAttnBatchWidth = 2*kAttnBatchRows; /* unpacked KV union, not per-query stride */
constexpr uint32_t kAttnLongRowBatch = 64;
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
constexpr uint32_t kApplyWoAChunkRows = 2048;
constexpr uint32_t kSeqPageTableTmpRows = 64;
constexpr uint32_t kEngramChunkRows = 256;
constexpr uint32_t kMoeGroupedMaxRows = kMaxRows;
constexpr uint32_t kDedupChunkRows = 64;
constexpr size_t kTmpF32Bytes = 32u * 1024u * 1024u;
constexpr size_t kTmpBf16Bytes = 64u << 20;
constexpr size_t kSeqPageTableTmpBytes = size_t(kSeqPageTableTmpRows) * kPageTableStride * 4u;
constexpr size_t kEngramPayloadBytes = size_t(kEngramChunkRows) * 8u * HM_ENGRAM_ROW_SLOT_BYTES;
constexpr size_t kEngramEmbedBytes = size_t(kEngramChunkRows) * 2048u * 2u;
constexpr size_t kEngramKvBytes = size_t(kEngramChunkRows) * 25600u * 2u;
constexpr size_t kAttnKvBytes =
    size_t(std::max(kAttnBatchWidth,kSpecSlots*(kWindow+kMtpBlock))) * kHeadDim * 2u;
constexpr size_t kAttnIdxBytes = size_t(kAttnBatchWidth) * 4u;
constexpr size_t kAttnIdxBatchBytes = size_t(kAttnBatchRows) * (kWindow + kIndexTopK) * 4u;
static_assert(2*kEngramKvBytes <= kTmpF32Bytes && 2*kEngramKvBytes <= kRdmaMaxPayload,
              "Engram FP32 chunk must fit both tmp_f32 and one RDMA collective");
static_assert(size_t(kAttnLongRowBatch) * uint32_t(kWindow + kIndexTopK) * kHeadDim * 2u <=
                  kTmpBf16Bytes,
              "long-context attention KV batch must fit tmp_bf16");
static_assert(size_t(kApplyWoAChunkRows) * (4096u + 1024u) * 2u <= kTmpBf16Bytes,
              "apply_wo_a staging must fit tmp_bf16");
static_assert(size_t(kAttnBatchRows) + uint32_t(kWindow - 1 + kIndexTopK) <=
                  size_t(kAttnBatchWidth),
              "attention batch index width");
constexpr uint32_t kPrefillRing = 2u;
constexpr uint32_t kSpecBatchRows = 128;
static_assert(kSpecBatchRows <= kWindow);
constexpr uint32_t kSpecMaxDrafts = 128;
constexpr uint32_t kSpecMaxRows = kSpecMaxDrafts + 1;
constexpr uint32_t kSpecCompMaxRows = kSpecMaxRows;
constexpr uint32_t kPlanHeaderWords = 16 + kSpecCompMaxRows;
constexpr uint32_t kPlanSlotWords = 16;
constexpr uint32_t kMaxPlanWords = kPlanHeaderWords + kPlanSlotWords*HM_STEP_MAX_SLOTS + 7*kMaxRows;
constexpr size_t kLogitBytes = size_t(kSpecCompMaxRows) * 43104 * sizeof(float);
constexpr size_t kIndexLogitsBytes = std::max<size_t>(kLogitBytes, 128u << 20);
constexpr size_t kIndexScratchBytes = 36u << 20;
static_assert(kIndexScratchBytes <= kTmpBf16Bytes);
inline uint32_t index_chunk_rows(uint32_t n, bool compact) {
    const uint32_t width = compact ? std::min(n, uint32_t(HM_CANDIDATE_KEYS)) : n;
    const size_t scratch = hm_select_scratch_bytes(1, n, compact);
    if (!scratch) return 0;
    return uint32_t(std::min<size_t>({kSeqPageTableTmpRows, kIndexLogitsBytes / (width * sizeof(float)),
                                      kIndexScratchBytes / scratch}));
}
constexpr size_t kSpecSnapWinBytes = size_t(kLayers) * kWindow * kWindowBytes;
constexpr size_t kSpecSnapCompBytes = size_t(3) * 4 * kKVDim * 4;
constexpr size_t kSpecSnapCompSaveOff =
    (kSpecSnapWinBytes + HM_STEP_MAX_SLOTS*kSpecSnapCompBytes + 255) & ~size_t(255);
constexpr size_t kSpecSnapBytes =
    kSpecSnapCompSaveOff + size_t(3) * 2 * kSpecCompMaxRows * kKVDim * 4;
static_assert(kSpecSnapBytes <= size_t(6) * 1024 * 1024, "spec_snap workspace capacity");
inline float *spec_comp_save_kv(uint8_t *snap, uint32_t cidx) {
    float *base = reinterpret_cast<float *>(snap + kSpecSnapCompSaveOff);
    return base + size_t(cidx) * kSpecCompMaxRows * kKVDim;
}
inline float *spec_comp_save_gate(uint8_t *snap, uint32_t cidx) {
    float *base = reinterpret_cast<float *>(snap + kSpecSnapCompSaveOff) +
                  size_t(3) * kSpecCompMaxRows * kKVDim;
    return base + size_t(cidx) * kSpecCompMaxRows * kKVDim;
}

enum class DType : uint8_t { BF16 = 0, F32 = 1, F8 = 2, I8 = 3, E8M0 = 4, OTHER = 5 };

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

struct ImageStore {
    std::vector<uint8_t> bytes;
    std::string media_type;
    uint32_t seq_id = 0, image_index = 0;
    bool encoded = false;
    int n_llm_h = 0, n_llm_w = 0, n_vit_h = 0, n_vit_w = 0;
    uint32_t embed_row_base = 0;
    int n_llm = 0;
    /* device BF16 aligner output [n_llm, 5120] when encoded */
    void *encoded_dev = nullptr;
    size_t encoded_bytes = 0;
};

struct TokenHistory {
    static constexpr uint32_t capacity = 65536;
    std::vector<uint32_t> tokens, previous, latest;
    uint32_t end = 0;
    uint32_t at(uint32_t pos) const { return tokens[pos % capacity]; }
    void append(uint32_t token);
};

constexpr uint32_t kPrefixSlots = 64;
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
    TokenHistory history;
};
struct PrefixRequest {
    uint64_t scope = 0;
    uint32_t target = 0, id = kNoPrefix;
};

struct SeqState {
    uint32_t seq_id = 0;
    int slot = -1;
    bool active = false;
    uint32_t processed = 0;
    PrefixKey prefix;
    uint32_t prefix_end = 0, capture = kNoPrefix;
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
    void observe(unsigned rows, unsigned emitted) {
        // With one draft, perfect acceptance is censored at two. Counting it
        // as a decline would disable drafting even on a perfect streak.
        if (rows <= 1 || (rows == 2 && emitted == rows && ema_accept > 2.f)) return;
        ema_accept += 0.25f*(float(emitted)-ema_accept);
    }
    uint32_t draft_cap(unsigned active, bool adaptive) const {
        if (!adaptive || active <= 1) return kSpecMaxDrafts;
        if (active == 2) return 3;
        if (active == 3) return 2;
        if (active >= 8) return suffix_hit ? 16 : 0;
        return ema_accept >= 2.2f ? 1 : 0;
    }
    uint32_t pending_draft_count = 0;
    uint32_t pending_drafts[kSpecCompMaxRows] = {};
    bool pending_q_deterministic = false;
    std::vector<double> pending_q_probs; /* K * kVocab draft distributions */
    std::string pending_utf8;
};

struct DraftRequest {
    SeqState *seq;
    uint32_t anchor;
};
struct DraftBatch {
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
    } slots[kSpecSlots]{};
    unsigned size = 0, rows = 0, width = 0;
};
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
};
struct StepPlan {
    uint64_t step_id = 0;
    uint64_t kv_generation = 0;
    uint64_t prefix_pins = 0;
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
        step_id = kv_generation = prefix_pins = flags = tree_lo = tree_hi = 0;
        n_image_rows = spec_verify = spec_replay = 0;
        std::fill_n(spec_drafts,kSpecCompMaxRows,0);
    }
};

// Project only emitting rows. The prefill can precede, split or follow the decodes.
struct HeadRows {
    unsigned source[kSpecMaxRows], offset[HM_STEP_MAX_SLOTS], size = 0;
    bool greedy = false;
    bool build(const StepPlan &plan) {
        size = 0;
        greedy = false;
        std::fill_n(offset,HM_STEP_MAX_SLOTS,UINT32_MAX);
        if (plan.slots.size() > HM_STEP_MAX_SLOTS) return false;
        for (unsigned r = 0; r < plan.rows.size(); ++r) {
            auto &row = plan.rows[r];
            if (!(row.flags & 2u)) continue;
            unsigned i = row.slot_index;
            if (size == kSpecMaxRows || i >= plan.slots.size()) return false;
            if (offset[i] == UINT32_MAX) offset[i] = size;
            else if (!plan.spec_verify) return false;
            source[size++] = r;
            greedy |= !(plan.slots[i].sp.temperature > 0.f);
        }
        return true;
    }
};

struct Engine;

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
    std::unique_ptr<DflyW> dfly;
    struct Arena {
        uint8_t *host = nullptr, *dev = nullptr;
        size_t bytes = 0;
        bool host_malloc = false, registered = false;
        void release();
    } dfly_arena, dfly_side;
    TensorRef embed, head, norm, markov_embed, markov_head, mtp_main_proj, mtp_main_proj_scale,
        mtp_main_norm, mtp_norm, confidence_proj;
    uint32_t head_rows = 0, head_off = 0;
    uint32_t engram_cols[2][8] = {};
    uint64_t engram_col_starts[2][8] = {};
    uint64_t engram_total_rows[2] = {0, 0};
    bool engram_cols_loaded[2] = {false, false};

    struct Meta {
        uint64_t resident_bytes = 0;
        uint64_t nvme_read_bytes = 0;
    } meta;
};

struct DeviceWorkspace {
    void *base = nullptr;
    size_t bytes = 0;
};

struct EngramPrefetch {
    struct Job {
        std::vector<uint64_t> ids[2];
        std::vector<uint8_t> payloads[2];
        std::atomic<int> ready[2]{};
        bool wait(unsigned layer);
    };
    using Gather = decltype(&hm_engram_gather_8col);
    void start(Engine &e, Gather gather = hm_engram_gather_8col);
    Job &next();
    void post(uint32_t rows);
    void stop();
    ~EngramPrefetch() { stop(); }
private:
    std::thread worker;
    std::vector<hm_engram_row_t> gathered;
    Job jobs[2];
    uint32_t current = 0;
    // One producer (the serialized step), one reader. Zero means idle.
    std::atomic<uint32_t> request{0};
};

inline constexpr unsigned kDecodeRows[] = {1,6,8,12,16};
inline int decode_shape(unsigned rows, unsigned pos) {
    if (uint64_t(pos)+rows <= kIndexTopK)
        for (unsigned i = 0; i < std::size(kDecodeRows); ++i)
            if (rows == kDecodeRows[i]) return int(i);
    return -1;
}
inline unsigned decode_width(unsigned cr) { return kWindow + (cr ? kIndexTopK/cr : 0); }

// One serialized stream owns the descriptor. Slot pointers and pair parity
// change between steps, while the address read by graph nodes stays fixed.
struct DecodeState {
    uint32_t p0, rows, start, span;
    uint8_t *ring = nullptr;
    const uint32_t *table = nullptr;
    float *state = nullptr;
    int32_t *picks = nullptr;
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
};

struct Engine {
    hm_engine_config_t cfg{};
    std::string index_path_str;
    std::string tokenizer_path_str;
    std::unordered_map<uint32_t, std::vector<ImageStore>> pending_images;
    std::unordered_map<uint32_t, SampleParams> pending_sp;
    uint64_t engram_hot_bytes = 0;
    Fabric fabric;
    void *consumed = nullptr, *produced = nullptr;
    bool consuming = false;
    struct PrefillWorker {
        enum State { Idle, Acquire, Posted, Complete, Stop };
        std::atomic<State> state{Idle};
        std::thread thread;
        hm_rdma_collective_t collective{};
        uint16_t *dest = nullptr;
        hm_engine_status_t status = HM_ENGINE_OK;
    } worker;
    ModelWeights w;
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
    std::unordered_map<uint32_t, PrefixRequest> pending_prefix;
    uint64_t prefix_clock = 0;
    uint8_t *prefix_storage = nullptr;
    uint8_t *prefix_data(uint32_t id) { return prefix_storage + id*prefix_bytes(bool(w.dfly)); }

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
    uint32_t moe_coop_blocks = 32;
    void *moe_groups = nullptr;
    void *moe_dedup_scratch = nullptr;
    size_t moe_dedup_bytes = 0;
    void *moe_grouped_scratch = nullptr;
    size_t moe_grouped_scratch_bytes = 0;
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
    std::vector<double> p_probs_buf, residual_buf;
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
    uint8_t *eng_payload_dev = nullptr;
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
    int32_t *dfly_topk_save = nullptr, *dfly_picks = nullptr;
    uint16_t *dfly_hidden = nullptr;
    uint16_t *dfly_window = nullptr, *dfly_staged = nullptr;
    void *vision_scratch = nullptr;
    size_t vision_scratch_bytes = 0;

    StepPlan plan;
    uint64_t mixed_plain_steps = 0;

    /* engram */
    EngramPrefetch prefetch;
    uint32_t *engram_token_map = nullptr;
    hm_engram_reader_t *eng_reader[2] = {nullptr, nullptr};
    hm_engram_tier0_t *eng_tier0[2] = {nullptr, nullptr};
    hm_engram_cache_t *eng_tier1[2] = {nullptr, nullptr};
    uint16_t *eng_embed = nullptr;  /* [kEngramChunkRows*2048] bf16 */

    /* token ring staging */
    std::vector<uint32_t> token_ring[4];
    uint64_t last_step_id = 0;
    uint64_t step_counter = 0;
    uint32_t seq_slot_count = 0;
    uint64_t kv_generation = 0;
    uint32_t suffix_limit = 32, suffix_min = 4;
    uint32_t dspark_k = kMtpBlock;
    uint32_t shortlist = 4096, grouped_min = 65;
    uint32_t pingpong_min = 1024;
    bool pingpong = true, rdma_zero_copy = true;
    bool hip_graphs = true, adaptive = true, gpu_spin_sync = true;
    uint64_t *gpu_sync_flag = nullptr;
    uint64_t gpu_sync_seq = 0, gpu_sync_timeouts = 0;
    DecodeState *decode = nullptr;
    std::vector<DecodeGraph> graphs;
    bool warmed[std::size(kDecodeRows)]{};
    uint64_t last_rng_seq = 0;
    uint64_t boot_ns = 0;
};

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
    bool binary = false;
    uint32_t rank = 0;
    uint32_t digest_alg = HM_HMIDX_DIGEST_SHA256;
    std::vector<IndexTensor> tensors;
    uint64_t section_sizes[4] = {0, 0, 0, 0};
    uint8_t section_sha[4][32] = {};
    bool section_has_sha[4] = {false, false, false, false};
};
hm_engine_status_t parse_index_file(const char *path, uint32_t rank, IndexFile *out);
hm_engine_status_t build_model_table(Engine &e);
bool zip3_view(const uint8_t *host, const uint8_t *dev, size_t len, uint64_t logical, hm_zip3 &view);
bool bind_dfly(ModelWeights &w, uint32_t rank);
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
enum class SpecVerifyMode { Greedy, Lossless, Missing };
SpecVerifyMode spec_verify_mode(const SampleParams &sp, bool pending_deterministic,
                                size_t q_probs_size, uint32_t rows);
struct SpecVerifyPlan {
    uint32_t rows = 0;   /* V: verify rows including the bonus row */
    uint32_t drafts = 0; /* V - 1 draft tokens verified against rows 0..V-2 */
    uint32_t draft_tokens[kSpecCompMaxRows] = {};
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
bool runtime_options(Engine &e);
hm_engine_status_t init_gpu_sync(Engine &e);
bool sync_producer(Engine &e, unsigned count);
void start_prefill_worker(Engine &e);
void stop_prefill_worker(Engine &e);
hm_engine_status_t drain_reduction(Engine &e);
hm_engine_status_t record_consumed(Engine &e);
// A verification always commits the anchor, so at most the next page can be released.
static_assert(kSpecMaxDrafts <= kWindow && kWindow == HM_PAGE_TOKENS);
// The last draft can evict the anchor. Since the anchor always commits, its
// rollback value is the newly packed row, never the stale pre-step ring entry.
inline uint8_t *spec_window_anchor(uint8_t *snap, unsigned layer, unsigned pos, unsigned rows) {
    if (rows <= kWindow) return nullptr;
    return snap + (size_t(layer)*kWindow + pos%kWindow)*kWindowBytes;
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
hm_engine_status_t capture_prefix(Engine &e, SeqState &s, uint32_t row);
struct SpecPages {
    uint32_t start, last, original;
    SpecPages(const std::vector<uint32_t> &pages, uint32_t pos, uint32_t rows)
        : start(pos), last((pos + rows - 1) / kWindow), original(pages[last]) {}
    bool rollback(std::vector<uint32_t> &pages, Engine &e, uint32_t keep) const {
        if ((start + keep - 1) / kWindow == last || original != UINT32_MAX ||
            pages[last] == UINT32_MAX) return false;
        release_page(e, pages[last]);
        pages[last] = original;
        return true;
    }
};

hm_engine_status_t apply_engram(Engine &e, int layer_idx, const TensorRef &wkv,
                                const TensorRef &wkv_scale, const TensorRef &qw,
                                const TensorRef &kw, uint32_t rows,
                                const uint16_t *x_in, uint16_t *y_out,
                                EngramPrefetch::Job &prefetch, uint32_t base);

inline bool split_prefill(const Engine &e, unsigned rows) {
    return e.pingpong && rows > 1 && rows >= e.pingpong_min && e.plan.slots.size() == 1 &&
           e.plan.slots[0].kind == 1 && !e.plan.n_image_rows && !e.plan.spec_verify &&
           std::all_of(e.plan.rows.begin(), e.plan.rows.end(), [](auto &r) { return r.kind == 0; });
}

struct PrefillSchedule {
    uint32_t rows, batches;
    uint32_t begin(uint32_t b) const { return b ? (rows + 1) / 2 : 0; }
    uint32_t count(uint32_t b) const { return batches == 1 ? rows : (rows + 1 - b) / 2; }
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
        unsigned prefix_end;
        bool save;
        uint8_t *prefix;
    } entries[HM_STEP_MAX_SLOTS];
    unsigned size = 0, keys = 0, width = 0, rows = 0;
    bool append(const Run &r, unsigned cr) {
        unsigned end = r.p0+r.count, start = r.p0 >= kWindow ? r.p0+1-kWindow : 0;
        unsigned groups = cr ? end/cr : 0;
        if (size >= HM_STEP_MAX_SLOTS || r.row0 != rows || !r.count ||
            rows+r.count > kAttnBatchRows || keys+end-start+groups > kAttnBatchWidth)
            return false;
        entries[size++] = {r.row0,r.count,r.p0,unsigned(r.seqslot),keys,start,end-start,groups,
                           0,false,nullptr};
        keys += end-start+groups;
        rows += r.count;
        width = std::max(width,std::min(end,unsigned(kWindow))+std::min(groups,unsigned(kIndexTopK)));
        return true;
    }
};
static_assert(sizeof(AttentionBatch) + 256 <= 4096, "multi-slot HIP kernel arguments");
hm_engine_status_t do_attention_layer(Engine &e, ModelWeights::LayerW &L, int layer,
                                      uint32_t rows, const uint16_t *x_norm,
                                      std::span<const Run> runs,
                                      uint32_t base, const uint16_t **direct,
                                      OutputReduction *reserved);

hm_engine_status_t engine_connect_fabric(Engine &e, const hm_runtime_fabric_config_t &cfg);
void engine_release_fabric(Engine &e);
hm_engine_status_t load_shards(Engine &e, const hm_load_shards_req_t &req, hm_load_shards_out_t *out);
hm_engine_status_t workspace_init(Engine &e);
void workspace_free(Engine &e);
bool valid_spec_batch(const StepPlan &plan);
hm_engine_status_t step_plan_build(Engine &e, const hm_step_batch_t &batch, StepPlan &plan);
hm_engine_status_t step_plan_broadcast(Engine &e, StepPlan &plan, bool is_rank0);
hm_engine_status_t plan_build_words(const StepPlan &plan, std::vector<uint32_t> &words);
void plan_parse_words(const std::vector<uint32_t> &words, StepPlan &plan);
hm_engine_status_t forward_execute(Engine &e, const StepPlan &plan, hm_token_cb_t cb, void *ctx);
hm_engine_status_t sample_row(Engine &e, const float *local_logits, uint32_t n_local,
                              uint32_t col_off, const SampleParams &sp, uint64_t step_id,
                              uint32_t seq_id, uint32_t emit_index, uint32_t *token_out);
hm_engine_status_t linear_bf16_to_bf16(Engine &e, const uint16_t *x, const TensorRef &w,
                                       const TensorRef *scale, uint32_t rows, uint16_t *out);
hm_engine_status_t linear_bf16_to_f32(Engine &e, const uint16_t *x, const TensorRef &w,
                                      uint32_t rows, float *out);
hm_engine_status_t apply_wo_a(Engine &e, const ModelWeights::LayerW &L, uint32_t rows,
                              const uint16_t *x_bf16, uint16_t *y_bf16);
constexpr uint32_t kInlinePicks = HM_RDMA_INLINE_MAX_BYTES / HM_RDMA_SAMPLE12_BYTES;
hm_engine_status_t inline_pick_batch(Engine &e, const float *scores, const uint32_t *tokens,
                                     uint32_t count, uint32_t *chosen);
hm_engine_status_t readback_pick(Engine &e, uint32_t *chosen);
hm_engine_status_t save_predecessor(Engine &e, SeqState &seq, uint32_t first, uint32_t count);
hm_engine_status_t greedy_verify_picks(Engine &e, const StepPlan &plan, uint32_t remaining,
                                       uint32_t eos);
hm_engine_status_t mtp_seed(Engine &e, uint32_t rows, std::span<const int> row_seqslot,
                            uint32_t first = 0, bool committed_only = false);
hm_engine_status_t readback_args(Engine &e, uint32_t rows);
hm_engine_status_t plan_drafts(Engine &e, std::span<const DraftRequest> requests,
                               unsigned active, DraftBatch &batch);
hm_engine_status_t propose_batch(Engine &e, std::span<const DraftRequest> requests,
                                 unsigned active, uint64_t step);
uint32_t ngram_draft(const TokenHistory &h, uint32_t *drafts, uint32_t limit, uint32_t minimum);
hm_engine_status_t run_step(Engine &e, const hm_step_batch_t &batch, hm_token_cb_t cb, void *ctx);
hm_engine_status_t run_worker(Engine &e);
void seq_reset(Engine &e, SeqState &s);
SeqState *seq_lookup(Engine &e, uint32_t seq_id, bool create);

/* Device glue kernel wrappers (runtime_ops.hip). All buffers are device pointers. */
namespace ops {
void set_ctx(void *stream, uint32_t *device_error);
void dfly_norm(const uint16_t *x, const uint16_t *w, uint16_t *out, uint32_t rows);
void dfly_fuse(uint16_t *anchor, const uint16_t *gate, const uint16_t *projection);
template<class T>
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline T *dfly_global_row(T *pool, uint32_t cap, uint32_t page, uint32_t pos) {
    return page < cap ? pool + (size_t(page)*kWindow + pos%kWindow)*kKVDim : nullptr;
}
void dfly_global_kv_store(Engine &e, uint32_t slot, uint32_t rows, bool decode = false);
void dfly_context(Engine &e, const SeqState &s, uint32_t stage, uint32_t pos);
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
// A negative slot starts all hidden projections. A nonnegative slot completes one embedding.
hm_engine_status_t dfly_project(Engine &e, const uint16_t *input, int slot);
void dfly_attention(Engine &e, const ModelWeights::LayerW &l, uint32_t pos);
void dfly_correction(Engine &e, uint32_t slot, uint32_t pos, const uint16_t *gate);
void dfly_shortlist(const float *logits, uint32_t n, uint32_t k, uint32_t *ids);
void embed_gather(const TensorRef &weight, uint32_t rows, const uint32_t *tokens,
                  uint16_t *out, uint32_t out_cols, uint32_t token = 0);
void pack_group_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t src_stride,
                          uint32_t col_off, uint32_t cols, uint16_t *dst);
void scatter_group_cols_bf16(const uint16_t *src, uint32_t rows, uint32_t cols, uint32_t col_off,
                             uint32_t dst_stride, uint16_t *dst);
void cast_f32_bf16(const float *src, uint16_t *dst, size_t n);
void cast_bf16_f32(const uint16_t *src, float *dst, size_t n);
void fill_zero(void *dst, size_t bytes);
bool signal_seq(void *stream, uint64_t *flag, uint64_t seq);
void hc_proj(const uint16_t *x, const float *fn, uint32_t local_rows, uint32_t n_rows,
             uint32_t col_off, uint32_t out_cols, float *out, float *partial,
             uint32_t *counters);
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
void dfly_pre_norm(const uint16_t *x, const float *pre, const uint16_t *weight, uint16_t *out);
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
void dequant_engram_rows(const uint8_t *payload, uint16_t *out, uint32_t rows);
void engram_gate(const uint16_t *x, const uint16_t *kv, const uint16_t *qw, const uint16_t *kw,
                 const uint8_t *mask, uint32_t rows, uint16_t *out);
#if defined(__HIP__)
__attribute__((host, device))
#endif
inline unsigned pair_end(unsigned start, unsigned group) { return 2*group+1-(start&1u); }
inline unsigned used_pages(unsigned tokens) { return (tokens+HM_PAGE_TOKENS-1)/HM_PAGE_TOKENS; }
void compression_step(const float *kv_cur, const float *gate_cur, uint32_t rows,
                      uint32_t start_pos, float *state_kv, float *state_gate, float *kv_pairs,
                      float *gate_pairs, const DecodeState *decode = nullptr, unsigned compressor = 0);
constexpr unsigned kDecodePages = kIndexTopK/kWindow;
void decode_groups(Engine &e, unsigned cr, unsigned groups);
void decode_gather(Engine &e, unsigned layer, unsigned source, unsigned rows, int stage);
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
void store_u32(uint32_t *dst, uint32_t value);
void gather_rows_bf16(const uint16_t *src, uint32_t src_cols, const uint32_t *rows,
                      uint32_t count, uint16_t *dst);
void scatter_add_rows_bf16_to_f32(const uint16_t *src, uint32_t cols, const uint32_t *rows,
                                  uint32_t count, float *dst);
void window_build_temp(uint8_t *packed_window, const uint8_t *ring, const uint8_t *cur_packed,
                       uint32_t w_start, uint32_t p0, uint32_t rows, uint8_t *anchor, uint8_t *save);
void window_ring_update(uint8_t *ring, const uint8_t *cur_packed, uint32_t p0, uint32_t rows);
void window_snapshot(uint8_t *snap, uint8_t *ring, uint32_t p0, uint32_t rows, int save);
void window_restore_span(uint8_t *ring, const uint8_t *snap, uint32_t p0, uint32_t row_start,
                         uint32_t rows, uint32_t packed_start);
void spec_comp_save(float *save_kv, float *save_gate, const float *kv_cur, const float *gate_cur,
                    uint32_t row0, uint32_t rows);
void unpack_fp8_rows(const uint8_t *src, uint16_t *dst, uint32_t rows);
void attention_kv_build_multi(Engine &e, const AttentionBatch &batch, unsigned layer,
                              unsigned source, unsigned cr, unsigned base);
void attention_kv_build(const uint8_t *window_packed, uint32_t win_count, const uint8_t *pages,
                        const uint32_t *table, uint32_t page_count, uint32_t source,
                        const int32_t *topk_pos, uint32_t topk_n, uint16_t *kv_out,
                        int32_t *idx_out);
void attention_kv_build_batch(const uint8_t *window_packed, LongKvBatch batch,
                              const uint8_t *pages, const uint32_t *table, uint32_t page_count,
                              uint32_t source, const int32_t *topk_pos, uint16_t *kv_out,
                              int32_t *idx_out);
void moe_route(const float *logits, const float *bias, const float *bias_vl,
               const uint8_t *image_mask, uint32_t rows, uint32_t experts, uint32_t topk,
               uint32_t *ids, float *weights, bool round_bf16 = false);
void logits_local_argmax(const float *logits, uint32_t rows, uint32_t n_local, uint32_t col_off,
                         uint32_t *tokens, float *vals, const uint32_t *ids = nullptr);
void logits_local_gumbel(const float *logits, uint32_t rows, uint32_t n_local, uint32_t col_off,
                         float inv_temp, uint64_t seed, uint64_t step, uint32_t rank,
                         uint32_t *tokens, float *scores);
void draft_metadata(Engine &e, const DraftBatch &batch);
void draft_context(Engine &e, const DraftBatch &batch, unsigned stage);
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
void vision_attention(const uint16_t *qkv, uint16_t *out, uint32_t n_tokens, uint32_t heads,
                      uint32_t head_dim);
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
hm_engine_status_t vision_forward(Engine &e, int n_llm_h, int n_llm_w, int n_vit_h, int n_vit_w,
                                  const uint16_t *patches_host, uint16_t *out_embed_dev);

/* Fabric collectives over RDMA. */
hm_engine_status_t allreduce_f32(Engine &e, float *dev, uint32_t count);
hm_engine_status_t allreduce_f32_to_bf16(Engine &e, const float *dev, uint16_t *out_bf16,
                                         uint32_t count);
hm_engine_status_t allreduce_bf16_to_f32(Engine &e, const uint16_t *dev, float *out_dev,
                                         uint32_t count);
hm_engine_status_t allreduce_bf16_inplace(Engine &e, uint16_t *dev, uint32_t count,
                                             uint16_t *out = nullptr);
hm_engine_status_t allgather_rows_f32(Engine &e, const float *local, uint32_t local_rows,
                                      uint32_t cols, uint32_t row_off, uint32_t total_rows,
                                      float *full);
hm_engine_status_t allgather_bf16_from_slice(Engine &e, const uint16_t *local, uint32_t local_elems,
                                             uint32_t elem_off, uint32_t total_elems, uint16_t *full);
hm_engine_status_t broadcast_words(Engine &e, uint32_t *words, uint32_t n_words, bool is_rank0);
hm_engine_status_t broadcast_bf16(Engine &e, uint16_t *dev_vals, uint32_t count);
hm_engine_status_t broadcast_f32(Engine &e, float *dev_vals, uint32_t count);
hm_engine_status_t gather_full_logits(Engine &e, const float *local_dev, uint32_t n_local,
                                      uint32_t col_off, float *host_full);
hm_engine_status_t exchange_inline(Engine &e, hm_rdma_inline_exchange_t &ex, uint64_t timeout_ns);
hm_engine_status_t check_device_error(Engine &e);
void clear_device_error(Engine &e);

double mono_ns();

} // namespace hmrt

struct hm_engine : hmrt::Engine {};
#endif
