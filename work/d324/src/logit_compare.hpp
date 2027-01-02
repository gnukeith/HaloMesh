#ifndef D289_LOGIT_COMPARE_HPP
#define D289_LOGIT_COMPARE_HPP

// D289 stand-alone synthetic CPU comparator for complete pre-sampling logits.
// No production dependencies, no capture hooks, no digests, no floating compare.
// Source anchors (V = reference-v8/kernels, read-only):
//   runtime_internal.hpp:37   kVocab = 129280
//   math.cpp:19-22            split32_extents -> 43104 / 43104 / 43072
//   collectives.cpp:866-868   shard offsets {0, 43104, 86208}
//   runtime_internal.hpp:133  kSpecQMaxHeadRows = 43104 (rank-2 row tail padding 32)
//   forward.cpp:2910/2917     active mask valid[r] = kind == 0 ? 1 : 0 uploaded
//   forward.cpp:556, runtime_internal.hpp:889  greedy = !(temperature > 0.f)
//   forward.cpp:2296-2332     pre-argmax point (logits_local_argmax at 2318)
//   forward.cpp:550-577       pre-draw point (logits_local_argmax/gumbel/sample)
//   D266 history identity: state/owner/begin/end + full ordered [0,end) words
//   D272 rank evidence: affirmative 3-rank mask; payload bytes never prove presence

#include <algorithm>
#include <cstdint>

namespace d289 {

constexpr uint32_t kRanks = 3;
constexpr uint32_t kVocab = 129280;
constexpr uint32_t kShardWords[kRanks] = {43104u, 43104u, 43072u};
constexpr uint32_t kShardOffsets[kRanks] = {0u, 43104u, 86208u};
constexpr uint32_t kSpecQMaxHeadRows = 43104u;
constexpr uint32_t kChunkWords = 1024u; // fixed comparison chunk, 4 KiB per buffer
constexpr int32_t kNone = -1;

struct RowMeta {
    uint32_t seq_id = 0;
    uint32_t abs_pos = 0;
    uint32_t token_id = 0;
    uint32_t kind = 0;
    uint32_t flags = 0;
    uint32_t slot_index = 0;
    uint32_t image_embed_row = 0;
};
constexpr uint32_t kRowFields = 7;

inline uint32_t row_field(const RowMeta &r, uint32_t f) {
    switch (f) {
    case 0: return r.seq_id;
    case 1: return r.abs_pos;
    case 2: return r.token_id;
    case 3: return r.kind;
    case 4: return r.flags;
    case 5: return r.slot_index;
    default: return r.image_embed_row;
    }
}

// Epoch fields: 0 step_id, 1 kv_generation, 2 prefix_scope, 3 prefix_start,
// 4 prefix_end, 5 token_end, 6..12 prefix cuts[0..6].
struct Epoch {
    uint64_t step_id = 0;
    uint64_t kv_generation = 0;
    uint64_t prefix_scope = 0;
    uint32_t prefix_start = 0;
    uint32_t prefix_end = 0;
    uint32_t token_end = 0;
    uint32_t cuts[7] = {};
};
constexpr uint32_t kEpochFields = 13;

inline uint64_t epoch_field(const Epoch &e, uint32_t f) {
    switch (f) {
    case 0: return e.step_id;
    case 1: return e.kv_generation;
    case 2: return e.prefix_scope;
    case 3: return e.prefix_start;
    case 4: return e.prefix_end;
    case 5: return e.token_end;
    default: return e.cuts[f - 6u];
    }
}

// History evidence flattened as uint32 words:
// local 0 chain_state, 1 begin, 2 end, 3 owner_lo, 4 owner_hi, 5+i token i.
struct History {
    uint8_t chain_state = 0;
    uint32_t begin = 0;
    uint32_t end = 0;
    uint64_t chain_owner = 0;
    const uint32_t *tokens = nullptr;
    uint32_t tokens_len = 0; // number of ordered words available at tokens
};
constexpr uint32_t kHistoryHeaderWords = 5u;

struct ShardSource {
    void *ctx = nullptr;
    // Fetch up to want words starting at local coordinate for (ordinal, rank).
    // Must return the number of words written (0..want); short return = incomplete.
    uint32_t (*fetch)(void *ctx, uint32_t ordinal, uint32_t rank, uint32_t local,
                      uint32_t want, uint32_t *out) = nullptr;
};

struct Observation {
    uint32_t rows = 0; // derived from ordered metadata length
    const RowMeta *row_meta = nullptr;
    const uint8_t *active_mask = nullptr; // uploaded row_mask_dev valid[]
    const uint8_t *mode = nullptr;        // 0 greedy !(temp>0), 1 sampled temp>0
    const Epoch *epoch = nullptr;
    const History *history = nullptr;
    uint8_t rank_evidence = 0; // bit r = rank r affirmatively present
    uint32_t shard_words[kRanks] = {kShardWords[0], kShardWords[1], kShardWords[2]};
    uint32_t stride_words = kSpecQMaxHeadRows; // rank-2 padding [width..stride) ignored
    ShardSource source{};
};

enum class Stage : uint8_t {
    None = 0,
    OrderedInputs,
    ActiveMask,
    Epoch,
    History,
    SamplingMode,
    RankEvidence,
    Logits,
};

enum class Verdict : uint8_t { Equal = 0, Mismatch = 1, Unknown = 2 };

struct Result {
    Verdict verdict = Verdict::Unknown;
    Stage stage = Stage::None;
    int32_t ordinal = kNone;
    int32_t rank = kNone;
    int32_t local = kNone;
    uint64_t words_compared = 0;
};

inline Result equal_result(uint64_t words) {
    Result r;
    r.verdict = Verdict::Equal;
    r.words_compared = words;
    return r;
}

inline Result issue_result(Verdict v, Stage s, int32_t o, int32_t r, int32_t l) {
    Result out;
    out.verdict = v;
    out.stage = s;
    out.ordinal = o;
    out.rank = r;
    out.local = l;
    return out;
}

inline const char *verdict_name(Verdict v) {
    switch (v) {
    case Verdict::Equal: return "EQUAL";
    case Verdict::Mismatch: return "MISMATCH";
    default: return "UNKNOWN";
    }
}

inline const char *stage_name(Stage s) {
    switch (s) {
    case Stage::OrderedInputs: return "ordered_inputs";
    case Stage::ActiveMask: return "active_mask";
    case Stage::Epoch: return "epoch";
    case Stage::History: return "history";
    case Stage::SamplingMode: return "sampling_mode";
    case Stage::RankEvidence: return "rank_evidence";
    case Stage::Logits: return "logits";
    default: return nullptr;
    }
}

// Compare two arms at the exact point before any argmax or draw.
// Stage order and first-issue rule:
//   ordered_inputs -> active_mask -> epoch -> history -> sampling_mode ->
//   rank_evidence (completeness/evidence) -> logits (bitwise chunks).
// Incomplete evidence yields UNKNOWN at its earliest coordinate.
// All logits are compared as uint32 bit patterns; no digest and no float compare.
inline Result compare_arms(const Observation &a, const Observation &b) {
    // 1. ordered inputs
    if (a.rows != b.rows) {
        return issue_result(Verdict::Unknown, Stage::OrderedInputs,
                            int32_t(std::min(a.rows, b.rows)), kNone, kNone);
    }
    const uint32_t rows = a.rows;
    if (rows > 0 && (!a.row_meta || !b.row_meta)) {
        return issue_result(Verdict::Unknown, Stage::OrderedInputs, 0, kNone, kNone);
    }
    for (uint32_t o = 0; o < rows; ++o) {
        for (uint32_t f = 0; f < kRowFields; ++f) {
            if (row_field(a.row_meta[o], f) != row_field(b.row_meta[o], f)) {
                return issue_result(Verdict::Mismatch, Stage::OrderedInputs,
                                    int32_t(o), kNone, int32_t(f));
            }
        }
    }

    // 2. active mask (uploaded valid[] bytes)
    if (rows > 0 && (!a.active_mask || !b.active_mask)) {
        return issue_result(Verdict::Unknown, Stage::ActiveMask, 0, kNone, 0);
    }
    for (uint32_t o = 0; o < rows; ++o) {
        if (a.active_mask[o] != b.active_mask[o]) {
            return issue_result(Verdict::Mismatch, Stage::ActiveMask,
                                int32_t(o), kNone, 0);
        }
    }

    // 3. epoch
    if (!a.epoch || !b.epoch) {
        return issue_result(Verdict::Unknown, Stage::Epoch, 0, kNone, 0);
    }
    for (uint32_t f = 0; f < kEpochFields; ++f) {
        if (epoch_field(*a.epoch, f) != epoch_field(*b.epoch, f)) {
            return issue_result(Verdict::Mismatch, Stage::Epoch, 0, kNone, int32_t(f));
        }
    }

    // 4. history (ordered full [0,end) words; chain digest is never used)
    if (!a.history || !b.history) {
        return issue_result(Verdict::Unknown, Stage::History, 0, kNone, 0);
    }
    const History &ha = *a.history;
    const History &hb = *b.history;
    if (ha.tokens_len < ha.end || hb.tokens_len < hb.end) {
        const uint32_t miss_a = ha.tokens_len < ha.end ? ha.tokens_len : UINT32_MAX;
        const uint32_t miss_b = hb.tokens_len < hb.end ? hb.tokens_len : UINT32_MAX;
        const uint32_t miss = std::min(miss_a, miss_b);
        return issue_result(Verdict::Unknown, Stage::History, 0, kNone,
                            int32_t(kHistoryHeaderWords + miss));
    }
    if ((ha.end > 0 && !ha.tokens) || (hb.end > 0 && !hb.tokens)) {
        return issue_result(Verdict::Unknown, Stage::History, 0, kNone,
                            int32_t(kHistoryHeaderWords));
    }
    const uint32_t ha_hdr[kHistoryHeaderWords] = {
        uint32_t(ha.chain_state), ha.begin, ha.end, uint32_t(ha.chain_owner),
        uint32_t(ha.chain_owner >> 32)};
    const uint32_t hb_hdr[kHistoryHeaderWords] = {
        uint32_t(hb.chain_state), hb.begin, hb.end, uint32_t(hb.chain_owner),
        uint32_t(hb.chain_owner >> 32)};
    for (uint32_t i = 0; i < kHistoryHeaderWords; ++i) {
        if (ha_hdr[i] != hb_hdr[i]) {
            return issue_result(Verdict::Mismatch, Stage::History, 0, kNone, int32_t(i));
        }
    }
    for (uint32_t i = 0; i < ha.end; ++i) {
        if (ha.tokens[i] != hb.tokens[i]) {
            return issue_result(Verdict::Mismatch, Stage::History, 0, kNone,
                                int32_t(kHistoryHeaderWords + i));
        }
    }

    // 5. sampling mode (changed greedy vs sampled)
    if (rows > 0 && (!a.mode || !b.mode)) {
        return issue_result(Verdict::Unknown, Stage::SamplingMode, 0, kNone, 0);
    }
    for (uint32_t o = 0; o < rows; ++o) {
        if (a.mode[o] != b.mode[o]) {
            return issue_result(Verdict::Mismatch, Stage::SamplingMode,
                                int32_t(o), kNone, 0);
        }
    }

    // Empty emitting-row set: source skips head exchange/argmax/draw.
    if (rows == 0) return equal_result(0);

    // 6. rank evidence + exact source split + stride contract
    for (uint32_t r = 0; r < kRanks; ++r) {
        if (a.shard_words[r] != kShardWords[r] || b.shard_words[r] != kShardWords[r] ||
            a.stride_words < kShardWords[r] || b.stride_words < kShardWords[r]) {
            return issue_result(Verdict::Unknown, Stage::RankEvidence, 0, int32_t(r), 0);
        }
    }
    for (uint32_t r = 0; r < kRanks; ++r) {
        const uint8_t bit = uint8_t(1u << r);
        if ((a.rank_evidence & bit) == 0 || (b.rank_evidence & bit) == 0) {
            return issue_result(Verdict::Unknown, Stage::RankEvidence, 0, int32_t(r), 0);
        }
    }
    if (!a.source.fetch || !b.source.fetch) {
        return issue_result(Verdict::Unknown, Stage::Logits, 0, 0, 0);
    }

    // 7. bitwise compare all three shard rows in fixed chunks
    uint32_t buf_a[kChunkWords];
    uint32_t buf_b[kChunkWords];
    uint64_t words = 0;
    for (uint32_t o = 0; o < rows; ++o) {
        for (uint32_t r = 0; r < kRanks; ++r) {
            const uint32_t width = kShardWords[r];
            for (uint32_t pos = 0; pos < width; pos += kChunkWords) {
                const uint32_t want = std::min(kChunkWords, width - pos);
                const uint32_t ga = a.source.fetch(a.source.ctx, o, r, pos, want, buf_a);
                const uint32_t gb = b.source.fetch(b.source.ctx, o, r, pos, want, buf_b);
                if (ga > want || gb > want) {
                    return issue_result(Verdict::Unknown, Stage::Logits,
                                        int32_t(o), int32_t(r), int32_t(pos));
                }
                if (ga < want || gb < want) {
                    const uint32_t miss_a = ga < want ? pos + ga : UINT32_MAX;
                    const uint32_t miss_b = gb < want ? pos + gb : UINT32_MAX;
                    return issue_result(Verdict::Unknown, Stage::Logits,
                                        int32_t(o), int32_t(r),
                                        int32_t(std::min(miss_a, miss_b)));
                }
                for (uint32_t i = 0; i < want; ++i) {
                    if (buf_a[i] != buf_b[i]) {
                        return issue_result(Verdict::Mismatch, Stage::Logits,
                                            int32_t(o), int32_t(r), int32_t(pos + i));
                    }
                }
                words += want;
            }
        }
    }
    return equal_result(words);
}

inline constexpr uint32_t fixed_workspace_bytes() {
    return 2u * kChunkWords * uint32_t(sizeof(uint32_t));
}

} // namespace d289

#endif
