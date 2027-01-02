#ifndef HM_DECISION_CAPTURE_HPP
#define HM_DECISION_CAPTURE_HPP

// Development-only per-ordinal decision capture (D222 delta).
// Reuses the existing HALOMESH_SPEC_TELEMETRY fd; off unless telemetry enabled.
// No raw prompt/text: 128-bit history chain + page-map fold + prefix digest.
// Fields mirror runtime_internal.hpp StepPlan/RowPlan/SlotMeta/SampleParams,
// collectives.cpp inline_pick_batch (6 B/pick exchange) and H ffi.rs caller.

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstring>

namespace hmrt::dec_cap {

inline constexpr uint32_t kRanks = 3u;
inline constexpr uint32_t kCuts = 7u; // kPrefixTargets - 1
inline constexpr uint32_t kMaxDecisions = 576u; // kSpecBatchRows
inline constexpr uint32_t kPickBytes = 6u; // float score + uint16 local over wire
inline constexpr uint32_t kTierABytes = 0u; // extra wire bytes, see record
// Upper bound for one complete record JSON, excluding the NUL terminator
// (all-fields-max width measured 1060 B by controls/max_one).
inline constexpr size_t kMaxDecisionJsonBytes = 1088u;

inline uint64_t mix64(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline void chain_step(uint64_t &lo, uint64_t &hi, uint32_t token, uint32_t pos) {
    lo = mix64(lo ^ (uint64_t(token) | (uint64_t(pos) << 32)) ^ 0x243f6a8885a308d3ULL);
    hi = mix64(hi ^ (uint64_t(token) * 0x9e3779b97f4a7c15ULL) ^ uint64_t(pos) ^ lo);
}

inline void fold_pages(uint64_t &lo, uint64_t &hi, const uint32_t *pages, uint32_t count) {
    for (uint32_t i = 0; i < count; ++i) {
        lo = mix64(lo ^ (uint64_t(i) << 32) ^ pages[i]);
        hi = mix64(hi ^ (uint64_t(pages[i]) + 0x9e3779b97f4a7c15ULL) ^ lo);
    }
}

inline uint32_t fbits(float f) {
    uint32_t u;
    std::memcpy(&u, &f, sizeof(u));
    return u;
}

// Exact exchange-inline merge rule from collectives.cpp inline_pick_batch.
struct PickTrace {
    uint32_t tok[kRanks]{};
    uint32_t score_bits[kRanks]{};
    uint32_t shard_chk[kRanks]{}; // Tier B: xor of exact FP32 shard bits (0 = absent)
    uint32_t winner = 0;
    uint8_t winner_rank = 0;
    uint8_t ranks_present = 0;
    uint16_t pad = 0;
};

inline uint32_t rank_offset(uint32_t rank, uint32_t vocab) {
    const uint32_t a = (vocab / 32 + 2) / 3 * 32; // split32_extents shape
    const uint32_t b = ((vocab - a) / 32 + 1) / 2 * 32;
    return rank == 0 ? 0 : rank == 1 ? a : a + b;
}

inline void merge_pick(PickTrace &t, uint32_t me) {
    t.ranks_present = 0;
    float best = 0.f;
    bool have = false;
    uint32_t winner = 0;
    uint8_t winner_rank = 0;
    for (uint32_t r = 0; r < kRanks; ++r) {
        if (t.tok[r] == UINT32_MAX) continue; // absent rank marker
        t.ranks_present |= uint8_t(1u << r);
        float s;
        std::memcpy(&s, &t.score_bits[r], sizeof(s));
        if (!have || s > best || (s == best && t.tok[r] < winner)) {
            best = s;
            winner = t.tok[r];
            winner_rank = uint8_t(r);
            have = true;
        }
    }
    t.winner = winner;
    t.winner_rank = winner_rank;
    (void)me;
}

struct DecisionRecord {
    // order / identity
    uint64_t run = 0;
    uint64_t step_id = 0;
    uint32_t step_seq = 0;
    uint32_t rank = 0;
    uint32_t seq_id = 0;
    uint32_t slot = UINT32_MAX;       // public plan slot
    uint32_t engine_slot = UINT32_MAX; // KV pool slot (SeqState::slot)
    uint64_t alloc_gen = 0;
    uint32_t emitted = 0;             // s->emitted before emit = event.index
    uint8_t emitted_in_run = 0;
    uint8_t tier = 1;
    uint16_t pad0 = 0;
    // input history / row state (SeqState + RowPlan + device mask)
    uint32_t prior_len = 0;
    uint64_t prior_lo = 0, prior_hi = 0;
    uint32_t abs_pos = 0, in_token = 0, kind = 0, row_flags = 0, mask = 0;
    uint32_t row_index = 0, rows = 0, slot_index = 0, nslots = 0;
    uint32_t token_offset = 0, token_count = 0, plan_flags = 0, spec_cell = 0;
    // cache pages + prefix attachment
    uint32_t pages_used = 0, page_last = 0;
    uint64_t pages_lo = 0, pages_hi = 0;
    uint64_t prefix_scope = 0;
    uint32_t prefix_target = 0, prefix_id = UINT32_MAX, prefix_start = 0, prefix_end = 0;
    uint32_t prefix_cuts[kCuts]{};
    uint64_t prefix_digest_lo = 0, prefix_digest_hi = 0;
    // sampler + EOS + draft source
    uint32_t temp_bits = 0, top_p_bits = 0, top_k = 0, max_tokens = 0, eos_id = 0;
    uint32_t sp_flags = 0, draft_source = 0, external_source = 0;
    uint64_t seed = 0;
    // target vector + decision
    PickTrace pick{};
    uint32_t out_token = 0;
    uint32_t event_flags = 0;
    uint32_t eos_hit = 0;
    uint32_t pad1 = 0;
};

static_assert(sizeof(DecisionRecord) <= 384u);

// Compact single-line JSON: ~1 field group per line is avoided; keys are 1-4 chars.
// out == nullptr returns the required byte count. Otherwise returns 0 and leaves
// out untouched if cap cannot hold the complete object plus its terminator.
inline size_t render_json(char *out, size_t cap, const DecisionRecord &d) {
    auto format = [&](char *dst, size_t dst_cap) -> size_t {
        size_t n = 0;
        bool failed = false;
        auto put = [&](const char *fmt, auto... args) {
            if (failed) return;
            if (!dst) {
                const int r = std::snprintf(nullptr, 0, fmt, args...);
                if (r < 0) { failed = true; return; }
                n += size_t(r);
                return;
            }
            if (n >= dst_cap) { failed = true; return; }
            const size_t rem = dst_cap - n;
            const int r = std::snprintf(dst + n, rem, fmt, args...);
            if (r < 0 || size_t(r) >= rem) { failed = true; return; }
            n += size_t(r);
        };
        put("{\"o\":%u,\"r\":%u,\"s\":%u,\"g\":%llu,\"sl\":%u,\"es\":%u,"
            "\"seq\":%u,\"st\":%llu,\"ss\":%u,"
            "\"run\":\"%016llx\",\"emitted_in_run\":%u,",
            d.emitted, d.rank, d.slot, (unsigned long long)d.alloc_gen, d.slot_index,
            d.engine_slot, d.seq_id, (unsigned long long)d.step_id, d.step_seq,
            (unsigned long long)d.run, unsigned(d.emitted_in_run));
        put("\"in\":{\"pl\":%u,\"ph\":[\"%016llx\",\"%016llx\"],\"pos\":%u,\"tok\":%u,"
            "\"k\":%u,\"fl\":%u,\"msk\":%u,\"row\":%u,\"rows\":%u,\"off\":%u,\"cnt\":%u,",
            d.prior_len, (unsigned long long)d.prior_lo, (unsigned long long)d.prior_hi,
            d.abs_pos, d.in_token, d.kind, d.row_flags, d.mask, d.row_index, d.rows,
            d.token_offset, d.token_count);
        put("\"pf\":%u,\"cell\":%u,\"ns\":%u,"
            "\"pg\":[%u,%u,\"%016llx\",\"%016llx\"],"
            "\"pr\":[\"%016llx\",%u,%u,%u,%u,[",
            d.plan_flags, d.spec_cell, d.nslots, d.pages_used, d.page_last,
            (unsigned long long)d.pages_lo, (unsigned long long)d.pages_hi,
            (unsigned long long)d.prefix_scope, d.prefix_target, d.prefix_id,
            d.prefix_start, d.prefix_end);
        for (uint32_t i = 0; i < kCuts; ++i) put("%s%u", i ? "," : "", d.prefix_cuts[i]);
        put("]],\"pd\":[\"%016llx\",\"%016llx\"]},",
            (unsigned long long)d.prefix_digest_lo, (unsigned long long)d.prefix_digest_hi);
        put("\"sp\":[%u,%u,%u,%u,%u,%u,%u,\"%016llx\"],\"ds\":[%u,%u],",
            d.temp_bits, d.top_p_bits, d.top_k, d.max_tokens, d.eos_id, d.sp_flags,
            d.external_source, (unsigned long long)d.seed, d.draft_source, d.eos_hit);
        put("%s", "\"pk\":[");
        for (uint32_t r = 0; r < kRanks; ++r)
            put("%s[%u,%u,%u]", r ? "," : "", d.pick.tok[r], d.pick.score_bits[r],
                d.pick.shard_chk[r]);
        put("],\"win\":[%u,%u,%u],\"prs\":%u,\"out\":%u,\"ev\":%u,\"t\":%u}",
            d.pick.winner, d.pick.winner_rank, d.pick.ranks_present, d.pick.ranks_present,
            d.out_token, d.event_flags, d.tier);
        return failed ? 0u : n;
    };
    const size_t need = format(nullptr, 0u);
    if (!out) return need;
    if (!need || need >= cap) return 0u;
    const size_t wrote = format(out, cap);
    return wrote == need ? wrote : 0u;
}

} // namespace hmrt::dec_cap

#endif
