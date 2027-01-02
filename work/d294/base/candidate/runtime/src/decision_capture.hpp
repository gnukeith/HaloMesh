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
#include <cmath>

namespace hmrt::dec_cap {

inline constexpr uint32_t kRanks = 3u;
inline constexpr uint32_t kCuts = 7u; // kPrefixTargets - 1
inline constexpr uint32_t kMaxDecisions = 576u; // kSpecBatchRows
inline constexpr uint32_t kPickBytes = 6u; // float score + uint16 local over wire
inline constexpr uint32_t kTierABytes = 0u; // extra wire bytes, see record
// Upper bound for one complete record JSON, excluding the NUL terminator
// (all-fields-max width incl D278 smp group measured by controls/max_one).
inline constexpr size_t kMaxDecisionJsonBytes = 1280u;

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

// D278 sampling-origin evidence, kept separate from PickTrace (diagnostic
// argmax). No raw sampler state or seed is stored: draw_id is the exact first
// 64-bit draw/tag under the unchanged forward.cpp/math.cpp/kernel formulas.
enum : uint8_t { kOriginUnknown = 0, kOriginGreedy = 1, kOriginSample = 2 };
enum : uint8_t {
    kPathUnknown = 0,
    kPathGreedyPick = 1,      // plain/prefill greedy pick
    kPathGreedyAccept = 2,    // spec draft matched greedy target
    kPathGreedyCorrect = 3,   // spec mismatch correction token
    kPathGreedyBonus = 4,     // last spec verify row (bonus)
    kPathSampleDirect = 5,    // sample_row filtered path
    kPathSampleGumbel = 6,    // sample_row unfiltered gumbel path
    kPathSampleAccept = 7,    // sampled draft accepted
    kPathSampleCorrect = 8,   // one-hot verify rejection/correction draw
    kPathSampleResidual = 9,  // lossless residual correction (second draw)
    kPathSampleBonus = 10,    // pure target bonus sample
    kPathSampleSharded = 11,  // sharded kernel sample (draw not host-visible)
};
enum : uint8_t {
    kRelUnknown = 0,
    kRelEqual = 1,     // complete pick, result == diagnostic winner
    kRelUnequal = 2,   // complete pick, result != diagnostic winner
    kRelNoPick = 3,    // no diagnostic pick at all (all-sampled)
    kRelPartial = 4,   // incomplete/ambiguous pick: never claim equality
};
enum : uint16_t {
    kSmpExplicit = 1u << 0, // origin/path set by call site (not default)
    kSmpPrefill = 1u << 1,
    kSmpForced = 1u << 2,   // synthetic test override only
    kSmpRejected = 1u << 3, // a draft/proposal was rejected before result
};

struct SampleTrace {
    uint64_t draw_id = 0;          // 0 = no draw/unknown; else exact first draw tag
    uint32_t chosen_row = UINT32_MAX;
    uint32_t sampled = UINT32_MAX; // actual emitted result token
    uint8_t origin = 0;            // kOrigin*
    uint8_t path = 0;              // kPath*
    uint8_t relation = 0;          // kRel*
    uint8_t draws = 0;             // 0 greedy/sharded, 1 first, 2 residual correction
    uint16_t accepted_before = 0;  // drafts accepted before this outcome
    uint16_t flags = 0;            // kSmp*
};
static_assert(sizeof(SampleTrace) == 24u);

inline uint64_t rng_next_tag(uint64_t state) {
    // Exact Rng::next(): state is the already-initialized seed (0 mapped below).
    uint64_t z = state + 0x9e3779b97f4a7c15ULL;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}
inline uint64_t rng_init_tag(uint64_t seed) {
    return seed ? seed : 0x9e3779b97f4a7c15ULL;
}
inline uint64_t draw_tag_filtered(uint64_t seed, uint64_t step, uint32_t seq, uint32_t pos) {
    // filtered_rng(): Rng(mix64(mix64(seed ^ step) ^ (seq<<32) ^ pos)).
    const uint64_t s = mix64(mix64(seed ^ step) ^ (uint64_t(seq) << 32) ^ pos);
    return rng_next_tag(rng_init_tag(s));
}
inline uint64_t draw_tag_spec_vrng(uint64_t seed, uint64_t step, uint32_t seq,
                                   uint32_t emit) {
    // forward.cpp verify_one_row vrng(): Rng(mix64(seed ^ step*gamma ^ seq<<32 ^ emit
    // ^ 0xD1B54A32D192ED03)); first uniform01 consumes one next().
    const uint64_t s = mix64(seed ^ (step * 0x9e3779b97f4a7c15ULL) ^
                             (uint64_t(seq) << 32) ^ uint64_t(emit) ^ 0xD1B54A32D192ED03ULL);
    return rng_next_tag(rng_init_tag(s));
}
inline uint64_t draw_tag_sample_row(uint64_t seed, uint64_t step, uint32_t seq,
                                    uint32_t emit, uint32_t rank, uint32_t result,
                                    bool filtered) {
    if (filtered) return draw_tag_filtered(seed, step, seq, emit);
    // sample_row(): local seed -> counter; k_logits_gumbel h for result at r=0.
    const uint64_t s = mix64(seed ^ (step * 0x9e3779b97f4a7c15ULL) ^
                             (uint64_t(seq) << 32) ^ uint64_t(emit));
    const uint64_t counter = s ^ (uint64_t(emit) * 0x517cc1b727220a95ULL);
    return mix64(seed ^ (counter * 0x9e3779b97f4a7c15ULL) ^
                 (uint64_t(rank) << 48) ^ uint64_t(result));
}
inline SampleTrace trace_greedy(uint32_t row, uint32_t result, uint8_t path,
                                uint16_t extra_flags = 0, uint16_t accepted_before = 0) {
    SampleTrace t;
    t.chosen_row = row;
    t.sampled = result;
    t.origin = kOriginGreedy;
    t.path = path;
    t.draws = 0;
    t.accepted_before = accepted_before;
    t.flags = uint16_t(kSmpExplicit | extra_flags);
    return t;
}
inline SampleTrace trace_sample_row(uint32_t row, uint32_t result, uint64_t seed,
                                    uint32_t top_k, float top_p, uint64_t step,
                                    uint32_t seq, uint32_t emit, uint32_t rank,
                                    uint8_t forced_path = 0, uint16_t extra_flags = 0,
                                    uint16_t accepted_before = 0) {
    const bool filtered = top_k > 0u || (top_p > 0.f && top_p < 1.f);
    SampleTrace t;
    t.chosen_row = row;
    t.sampled = result;
    t.origin = kOriginSample;
    t.path = forced_path ? forced_path
                         : uint8_t(filtered ? kPathSampleDirect : kPathSampleGumbel);
    t.draws = 1;
    t.draw_id = draw_tag_sample_row(seed, step, seq, emit, rank, result, filtered);
    t.accepted_before = accepted_before;
    t.flags = uint16_t(kSmpExplicit | extra_flags);
    return t;
}
inline SampleTrace trace_spec_draw(uint32_t row, uint32_t result, uint64_t seed,
                                   uint64_t step, uint32_t seq, uint32_t emit,
                                   uint8_t path, uint8_t draws, uint16_t extra_flags = 0,
                                   uint16_t accepted_before = 0) {
    SampleTrace t;
    t.chosen_row = row;
    t.sampled = result;
    t.origin = kOriginSample;
    t.path = path;
    t.draws = draws;
    t.draw_id = draw_tag_spec_vrng(seed, step, seq, emit);
    t.accepted_before = accepted_before;
    t.flags = uint16_t(kSmpExplicit | extra_flags);
    return t;
}
inline SampleTrace trace_sample_sharded(uint32_t row, uint32_t result,
                                        uint16_t extra_flags = 0,
                                        uint16_t accepted_before = 0) {
    SampleTrace t;
    t.chosen_row = row;
    t.sampled = result;
    t.origin = kOriginSample;
    t.path = kPathSampleSharded;
    t.draws = 0;
    t.draw_id = 0;
    t.accepted_before = accepted_before;
    t.flags = uint16_t(kSmpExplicit | extra_flags);
    return t;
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

inline uint8_t pick_relation(const PickTrace &p, uint32_t result) {
    bool any_tok = false;
    for (uint32_t r = 0; r < kRanks; ++r) any_tok |= p.tok[r] != UINT32_MAX;
    if (!p.ranks_present && !any_tok && p.winner == UINT32_MAX) return kRelNoPick;
    bool complete = p.ranks_present == uint8_t((1u << kRanks) - 1u);
    if (complete) {
        bool have = false;
        float best = 0.f;
        uint32_t winner = UINT32_MAX;
        uint8_t wrank = 0xffu;
        for (uint32_t r = 0; r < kRanks; ++r) {
            if (p.tok[r] == UINT32_MAX) { complete = false; break; }
            float s;
            std::memcpy(&s, &p.score_bits[r], sizeof(s));
            if (!std::isfinite(s)) { complete = false; break; }
            if (!have || s > best || (s == best && p.tok[r] < winner)) {
                best = s; winner = p.tok[r]; wrank = uint8_t(r); have = true;
            }
        }
        if (!complete || !have || p.winner != winner || p.winner_rank != wrank)
            complete = false;
    }
    if (complete) return result == p.winner ? kRelEqual : kRelUnequal;
    return kRelPartial;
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
    // D278 sampling origin / outcome evidence (separate from diagnostic pick).
    SampleTrace smp{};
};

static_assert(sizeof(DecisionRecord) <= 384u);

// Legacy records constructed without D278 evidence keep D263 byte width/JSON.
inline bool has_smp(const SampleTrace &s) {
    return s.draw_id != 0u || s.chosen_row != UINT32_MAX || s.sampled != UINT32_MAX ||
           s.origin != 0u || s.path != 0u || s.relation != 0u || s.draws != 0u ||
           s.accepted_before != 0u || s.flags != 0u;
}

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
        put("],\"win\":[%u,%u,%u],\"prs\":%u,\"out\":%u,\"ev\":%u,\"t\":%u",
            d.pick.winner, d.pick.winner_rank, d.pick.ranks_present, d.pick.ranks_present,
            d.out_token, d.event_flags, d.tier);
        if (has_smp(d.smp))
            put(",\"smp\":[%u,%u,%u,%u,\"%016llx\",%u,%u,%u,%u]",
                d.smp.origin, d.smp.path, d.smp.chosen_row, d.smp.sampled,
                (unsigned long long)d.smp.draw_id, d.smp.draws, d.smp.relation,
                d.smp.accepted_before, d.smp.flags);
        put("}");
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
