#ifndef HM_RUNTIME_INTERNAL_HPP
#define HM_RUNTIME_INTERNAL_HPP
#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <memory>
#include <span>
#include <vector>
#define HM_RDMA_WORLD_SIZE 3u
#define HM_RDMA_INLINE_MAX_BYTES 96u
#define HM_RDMA_MAX_PAYLOAD_BYTES (64u * 1024u * 1024u)
namespace hmrt {
constexpr int kVocab = 129280;
constexpr uint32_t kDspine2Slots = 16;
constexpr uint32_t kDspine2Block = 8;
constexpr uint32_t kDspine2HybridMaxDrafts = 16;
constexpr int kMaxSeqSlots = 256;
constexpr uint32_t kMaxDraftBlock = 8;
constexpr uint32_t kSpecSlots = 256;
constexpr uint32_t kSpecMaxDrafts = 512;
enum hm_engine_status_t {
    HM_ENGINE_OK = 0, HM_ENGINE_E_INVALID = 1, HM_ENGINE_E_HIP = 2, HM_ENGINE_E_ABI = 3,
    HM_ENGINE_E_RDMA = 4, HM_ENGINE_E_LOAD = 5, HM_ENGINE_E_BUDGET = 6,
    HM_ENGINE_E_CAPACITY = 7, HM_ENGINE_E_TOKENIZER = 8, HM_ENGINE_E_PROTOCOL = 9,
    HM_ENGINE_E_NONFINITE = 10
};
struct SampleParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0;
    uint64_t seed = 0;
    uint32_t max_tokens = 0;
    uint32_t eos_token_id = 1;
    uint32_t flags = 0;
};
struct SeqState {
    uint32_t seq_id = 0;
    int slot = -1;
    bool active = false;
    uint32_t processed = 0;
    uint32_t emitted = 0;
    SampleParams sp;
    uint32_t pending_draft_count = 0;
    bool suffix_hit = false;
    uint16_t reject_streak = 0;
    float ema_accept = 3.0f;
    bool finished = false;
    uint32_t dfly_prev_pos = 0;
    bool dfly_prev_valid = false;
    bool backed_off() const {
        return reject_streak >= 3 || (reject_streak && ema_accept < 1.25f);
    }
};
struct Dspine2Batch {
    struct Slot { unsigned count, anchor, slot, pos; const uint16_t *previous; const int32_t *picks; } slots[kDspine2Slots]{};
    unsigned size = 0;
    unsigned rows() const { return size * 8u; }
};
struct DraftBatch {
    struct Slot { unsigned base, count, anchor, slot, pos; } slots[kMaxSeqSlots]{};
    unsigned size = 0;
};
struct Dspine2DraftBudget {
    uint32_t global_room = 576;
    uint32_t hybrid_used = 0;
    uint32_t hybrid_reserved = 0;
    uint32_t active_streams = 0;
    uint32_t slot_max_drafts[kMaxSeqSlots]{};
    bool has_slot_limits = false;
};
struct ExplicitBool {
    bool v = true;
    ExplicitBool() = default;
    ExplicitBool(bool b) : v(b) {}
    explicit operator bool() const { return v; }
    ExplicitBool &operator=(bool b) { v = b; return *this; }
};
struct Engine {
    struct Cfg { unsigned rank = 0; } cfg;
    struct W { bool dfly = false; ExplicitBool dspine2{}; uint32_t head_rows = 43093, head_off = 0; } w;
    struct Fabric { bool connected = true; void *rdma = reinterpret_cast<void *>(uintptr_t(1)); } fabric;
    uint32_t suffix_limit = 128, suffix_min = 4;
    float dspine2_min_cum_prob = 0.30f;
    bool adaptive = true, rdma_zero_copy = true, tier1_fusions = false;
    void *pipe = nullptr;
    uint32_t dspine2_k = 8, spec_multi_k = 2, spec_max_active = 3;
    std::vector<SeqState *> slot_seq;
};
hm_engine_status_t allgather_equal_bytes(Engine &e, const void *local_src, size_t per_rank_bytes, void *dst_3x);
} // namespace hmrt
#endif
