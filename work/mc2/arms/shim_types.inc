constexpr unsigned HM_STEP_MAX_SLOTS = 256;
constexpr unsigned HM_STEP_PREFILL_RING_TOKENS = 8192;
constexpr uint32_t HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS = 1;
constexpr int HM_CONTEXT_MAX = 1048576;
constexpr int HM_PAGE_TOKENS = 128;
using PrefixPins = std::array<uint64_t,2>;
constexpr int kQLora = 1280;  // constexpr int kQLora = 1280;
constexpr int kLayers = 40;  // constexpr int kLayers = 40;
constexpr int kWindow = 128;  // constexpr int kWindow = 128;
constexpr int kIndexTopK = 512;  // constexpr int kIndexTopK = 512;
constexpr int kCandidateLayer = 20;  // constexpr int kCandidateLayer = 20;
constexpr int kCandidateBlocks = 2048;  // constexpr int kCandidateBlocks = 2048;
constexpr uint32_t kSpecBatchRows = 576;  // constexpr uint32_t kSpecBatchRows = 576;
constexpr uint32_t kSpecCompMaxRows = kSpecBatchRows;  // constexpr uint32_t kSpecCompMaxRows = kSpecBatchRows;
constexpr int kMaxRows = HM_STEP_PREFILL_RING_TOKENS;  // constexpr int kMaxRows = HM_STEP_PREFILL_RING_TOKENS;
constexpr int kMaxSeqSlots = HM_STEP_MAX_SLOTS;  // constexpr int kMaxSeqSlots = HM_STEP_MAX_SLOTS;
constexpr uint32_t kAttnBatchRows = kMaxRows / 2;  // constexpr uint32_t kAttnBatchRows = kMaxRows / 2; // largest collective is 4096 x 5120 FP32
constexpr size_t kGatherBytes = size_t(kAttnBatchRows)*kQLora*2;  // constexpr size_t kGatherBytes = size_t(kAttnBatchRows)*kQLora*2;
constexpr unsigned kPrefixTargets = 8;  // constexpr unsigned kPrefixTargets = 8;
using PrefixCuts = std::array<uint32_t,kPrefixTargets-1>;
constexpr uint32_t kEosId = 1;
constexpr uint32_t kPrefixSlots = 128;
constexpr uint32_t kNoPrefix = kPrefixSlots;
inline int compress_ratio(int layer) {
    if (layer < 2 || layer >= kLayers) return 0;
    return layer < 20 ? 2 : 1;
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
struct SampleParams {
    float temperature = 1.0f;
    float top_p = 1.0f;
    uint32_t top_k = 0;
    uint64_t seed = 0;
    uint32_t max_tokens = 0;
    uint32_t eos_token_id = kEosId;
    uint32_t flags = 0;
};
struct PrefixRequest {
    uint64_t scope = 0;
    uint32_t target = 0, id = kNoPrefix;
    PrefixCuts cuts{};
    bool valid() const;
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
