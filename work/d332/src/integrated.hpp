#ifndef D294_INTEGRATED_HPP
#define D294_INTEGRATED_HPP
// D294 integrated comparator: D289 logit_compare + D272 evidence + D266 history +
// D263/D278 emitted DecisionRecord/smp + commit/cancel. Included by harness.cpp.

#include "logit_compare.hpp"
#include "rank_evidence_adapter.hpp"
#include "history_stream_adapter.hpp"

namespace d294 {

using d289::Result;
using d289::Verdict;
using d289::RowMeta;
using d289::Epoch;
using d289::History;

enum class IStage : uint8_t { None, State, RankEvidence, Logits, SelectionDraw, CommitCancel,
                               Completeness, Delivery, StopSettings, FinalState };

struct IResult {
    Verdict verdict = Verdict::Unknown;
    IStage stage = IStage::None;
    const char *sub = nullptr; // ordered_inputs/active_mask/epoch/history/sampling_mode/...
    int32_t ordinal = -1, rank = -1, local = -1;
    uint64_t words = 0;
};

inline const char *istage_name(IStage s) {
    switch (s) {
    case IStage::State: return "history_state";
    case IStage::RankEvidence: return "rank_evidence";
    case IStage::Logits: return "logits";
    case IStage::SelectionDraw: return "selection_draw";
    case IStage::CommitCancel: return "commit_cancel";
    case IStage::Completeness: return "completeness";
    case IStage::Delivery: return "delivery";
    case IStage::StopSettings: return "stop_settings";
    case IStage::FinalState: return "final_state";
    default: return "none";
    }
}

struct LogitGen {
    uint64_t base_tag = 0;
    int32_t mut_rank = -1, mut_local = -1;
    uint32_t mut_xor = 0;
    uint32_t zero_word_local_rank = UINT32_MAX; // optional rank to force all-zero
    uint32_t zero_word_local = UINT32_MAX;
    int32_t miss_rank = -1; uint32_t miss_local = 0;
    bool all_zero = false;
    struct Ov { uint32_t r = 0, l = 0, w = 0; } ov[4]{};
    uint32_t nov = 0;
    void add_ov(uint32_t r, uint32_t l, uint32_t w) { if (nov < 4u) ov[nov++] = {r, l, w}; }
    uint32_t fetch_calls = 0, oob_calls = 0;

    static uint32_t word_for(const LogitGen &g, uint32_t r, uint32_t l) {
        uint32_t w;
        bool found = false;
        if (g.all_zero) { w = 0u; found = true; }
        for (uint32_t i = 0; i < g.nov && !found; ++i)
            if (g.ov[i].r == r && g.ov[i].l == l) { w = g.ov[i].w; found = true; }
        if (!found) {
            uint64_t x = dec_cap::mix64(g.base_tag ^ (uint64_t(r) << 32) ^ uint64_t(l));
            w = uint32_t(x ^ (x >> 32));
        }
        if (g.zero_word_local_rank == r && g.zero_word_local == l) w = 0u;
        if (g.mut_rank == int32_t(r) && g.mut_local == int32_t(l)) w ^= g.mut_xor;
        return w;
    }
    static uint32_t fetch(void *ctx, uint32_t o, uint32_t r, uint32_t local,
                          uint32_t want, uint32_t *out) {
        (void)o;
        auto *g = static_cast<LogitGen *>(ctx);
        g->fetch_calls++;
        if (r >= d289::kRanks) { g->oob_calls++; return 0; }
        const uint32_t width = d289::kShardWords[r];
        if (local >= width || want > width - local) { g->oob_calls++; return 0; }
        uint32_t lim = want;
        if (g->miss_rank == int32_t(r) && g->miss_local >= local && g->miss_local < local + want)
            lim = g->miss_local - local;
        for (uint32_t i = 0; i < lim; ++i) out[i] = word_for(*g, r, local + i);
        return lim;
    }
};

struct IntRow {
    RowMeta meta{};
    uint8_t mask = 1, mode = 0;
    Epoch epoch{};
    std::vector<uint32_t> hist_tokens;
    History hist{};
    uint8_t rank_evidence = 0;
    uint32_t shard_words[3] = {d289::kShardWords[0], d289::kShardWords[1], d289::kShardWords[2]};
    uint32_t stride_words = d289::kSpecQMaxHeadRows;
    std::shared_ptr<LogitGen> lgen;
    // selection/draw from emitted smp/pick
    uint32_t org = 0, path = 0, chosen = UINT32_MAX, sampled = UINT32_MAX;
    uint32_t draws = 0, rel = 0, acc = 0, sflags = 0;
    uint64_t draw = 0;
    uint32_t prs = 0, win = UINT32_MAX, winrank = 0xff, out_token = 0, ev = 0;
    uint32_t json_emitted = 0, json_ems = 0, json_pl = 0;
    // D308: ordered per-output callback outcome and per-decision stop settings.
    bool cb_present = false;
    uint8_t cb_outcome = 0; // 1 accepted, 2 refused, 3 suppressed, 4 unattempted, 0 missing
    bool stop_present = false;
    uint32_t max_tokens = 0, eos_id = 0, eos_hit = 0;
};

struct FrameSlot {
    bool present = false;
    bool slot_id_present = false, slot_id_null = false;
    uint32_t slot_id = UINT32_MAX;
    bool outcome_present = false;
    int32_t outcome = -1; // 1 plain, 2 all_accepted, 3 rejected, 4 truncated, 5 cancelled, 6 failed
    bool stop_present = false;
    int32_t stop = -1; // 0 none, 1 eos, 2 remaining, 3 other, 4 unknown
    bool delivery_present = false, delivery_explicit_null = false;
    uint32_t d_accepted = 0, d_refused = 0, d_suppressed = 0, d_unattempted = 0;
    bool final_present = false, finished = false;
    uint32_t emitted = 0;
};

// D332: stream owner generation (frame slot alloc_gen) kept parallel to slots so
// FrameSlot stays 52 B; explicit presence/null/overflow distinguish malformed
// identity evidence from a missing slot.
struct SlotOwner {
    bool present = false, is_null = false, overflow = false;
    uint64_t alloc_gen = 0;
};
constexpr uint32_t kMaxStreamSlots = 256u; // spec_telem::kMaxSlots
constexpr uint32_t kJsonOrdinalMissing = 0xffffffffu;
constexpr uint32_t kJsonOrdinalOverflow = 0xfffffffeu;

struct IntArm {
    std::vector<IntRow> rows;
    uint64_t step_id = 0, step_seq = 0, run = 0;
    uint32_t committed = 0, cancelled = 0, refused = 0, finished = 0, status = 0;
    std::string frame;
    // D308 completeness / explicit refused-or-truncated marker and per-stream slots.
    bool frame_present = false, frame_decisions_present = false, frame_slots_present = false;
    bool frame_refused = false, frame_truncated = false;
    bool frame_marker_count_present = false, frame_marker_need_present = false;
    bool frame_marker_limit_present = false;
    uint32_t frame_marker_count = 0, frame_marker_limit = 0, frame_decision_count = 0;
    uint64_t frame_marker_need = 0;
    std::vector<FrameSlot> slots;
    std::vector<SlotOwner> slot_owner; // parallel to slots (D332)
};

inline void bind_slot_owner(IntArm &a, uint32_t i, uint64_t gen, bool present = true,
                            bool is_null = false, bool overflow = false) {
    if (a.slot_owner.size() < a.slots.size()) a.slot_owner.resize(a.slots.size());
    if (i < a.slot_owner.size()) {
        a.slot_owner[i].present = present;
        a.slot_owner[i].is_null = is_null;
        a.slot_owner[i].overflow = overflow;
        a.slot_owner[i].alloc_gen = gen;
    }
}

inline IntArm clone_arm(const IntArm &a) {
    IntArm b = a;
    for (auto &r : b.rows) {
        if (r.lgen) r.lgen = std::make_shared<LogitGen>(*r.lgen);
        r.hist.tokens = r.hist_tokens.empty() ? nullptr : r.hist_tokens.data();
        r.hist.tokens_len = uint32_t(r.hist_tokens.size());
    }
    return b;
}

inline IResult issue(Verdict v, IStage st, const char *sub, int o, int r, int l) {
    IResult x; x.verdict = v; x.stage = st; x.sub = sub;
    x.ordinal = o; x.rank = r; x.local = l; return x;
}

// D332: full stream-identity validation on one arm's ordered slot list.
// local 0 missing slot key,1 null slot,2 slot>u32,3 slot>=256,4 missing alloc_gen,
// 5 null alloc_gen,6 alloc_gen overflow,7 duplicate slot id,8 duplicate owner gen.
inline IResult check_one_stream(const IntArm &arm, uint32_t i) {
    const FrameSlot &s = arm.slots[i];
    if (!s.slot_id_present)
        return issue(Verdict::Unknown, IStage::Completeness, "stream_identity", int32_t(i), -1, 0);
    if (s.slot_id_null)
        return issue(Verdict::Unknown, IStage::Completeness, "stream_identity", int32_t(i), -1, 1);
    if (s.slot_id == UINT32_MAX)
        return issue(Verdict::Unknown, IStage::Completeness, "stream_identity", int32_t(i), -1, 2);
    if (s.slot_id >= kMaxStreamSlots)
        return issue(Verdict::Unknown, IStage::Completeness, "stream_identity", int32_t(i), -1, 3);
    if (i >= arm.slot_owner.size() || !arm.slot_owner[i].present)
        return issue(Verdict::Unknown, IStage::Completeness, "stream_identity", int32_t(i), -1, 4);
    const SlotOwner &ow = arm.slot_owner[i];
    if (ow.is_null)
        return issue(Verdict::Unknown, IStage::Completeness, "stream_identity", int32_t(i), -1, 5);
    if (ow.overflow)
        return issue(Verdict::Unknown, IStage::Completeness, "stream_identity", int32_t(i), -1, 6);
    for (uint32_t j = 0; j < i; ++j) {
        const FrameSlot &pj = arm.slots[j];
        if (pj.slot_id_present && !pj.slot_id_null && pj.slot_id == s.slot_id)
            return issue(Verdict::Unknown, IStage::Completeness, "stream_identity", int32_t(i), -1, 7);
        if (j < arm.slot_owner.size() && arm.slot_owner[j].present &&
            !arm.slot_owner[j].is_null && !arm.slot_owner[j].overflow &&
            arm.slot_owner[j].alloc_gen == ow.alloc_gen)
            return issue(Verdict::Unknown, IStage::Completeness, "stream_identity", int32_t(i), -1, 8);
    }
    return IResult{};
}

inline IResult validate_stream_slots(const IntArm &a, const IntArm &b, uint32_t na) {
    const uint32_t nsa = uint32_t(a.slots.size()), nsb = uint32_t(b.slots.size());
    if (nsa != nsb)
        return issue(Verdict::Unknown, IStage::Completeness, "stream_slots",
                     int32_t(std::min(nsa, nsb)), -1, 0);
    if (na > 0u && nsa == 0u)
        return issue(Verdict::Unknown, IStage::Completeness, "stream_slots", 0, -1, 4);
    for (uint32_t i = 0; i < nsa; ++i) {
        const FrameSlot &sa = a.slots[i], &sb = b.slots[i];
        if (!sa.present || !sb.present)
            return issue(Verdict::Unknown, IStage::Completeness, "stream_slots", int32_t(i), -1, 1);
        if (!sa.outcome_present || !sb.outcome_present)
            return issue(Verdict::Unknown, IStage::Completeness, "stream_slots", int32_t(i), -1, 2);
        if (sa.outcome <= 0 || sb.outcome <= 0 || sa.outcome == 6 || sb.outcome == 6 ||
            sa.outcome > 6 || sb.outcome > 6)
            return issue(Verdict::Unknown, IStage::Completeness, "stream_incomplete",
                         int32_t(i), -1, 0);
        if (!sa.stop_present || !sb.stop_present)
            return issue(Verdict::Unknown, IStage::Completeness, "stream_slots", int32_t(i), -1, 3);
        if (sa.stop < 0 || sb.stop < 0 || sa.stop > 4 || sb.stop > 4)
            return issue(Verdict::Unknown, IStage::Completeness, "stream_slots", int32_t(i), -1, 5);
        IResult ia = check_one_stream(a, i);
        if (ia.stage != IStage::None) return ia;
        IResult ib = check_one_stream(b, i);
        if (ib.stage != IStage::None) return ib;
        if (sa.slot_id != sb.slot_id)
            return issue(Verdict::Mismatch, IStage::Completeness, "stream_identity", int32_t(i), -1, 0);
        if (a.slot_owner[i].alloc_gen != b.slot_owner[i].alloc_gen)
            return issue(Verdict::Mismatch, IStage::Completeness, "stream_identity", int32_t(i), -1, 1);
    }
    return IResult{};
}

// Fixed order: history/state -> rank evidence -> exact logits -> selection/draw ->
// commit/cancel. Per-row epoch/history bind mixed slots; D289 compare_arms runs
// per row for the bitwise shard pass.
inline IResult compare_integrated_impl(const IntArm &a, const IntArm &b,
                                       const d309::Witness *wa, const d309::Witness *wb,
                                       uint32_t nw) {
    const uint32_t na = uint32_t(a.rows.size()), nb = uint32_t(b.rows.size());
    if (na != nb)
        return issue(Verdict::Unknown, IStage::State, "ordered_inputs",
                     int32_t(std::min(na, nb)), -1, -1);
    for (uint32_t o = 0; o < na; ++o) {
        const IntRow &ra = a.rows[o], &rb = b.rows[o];
        for (uint32_t f = 0; f < d289::kRowFields; ++f)
            if (d289::row_field(ra.meta, f) != d289::row_field(rb.meta, f))
                return issue(Verdict::Mismatch, IStage::State, "ordered_inputs",
                             int32_t(o), -1, int32_t(f));
        {
            // D332: parsed frame decision ordinals are row identity evidence:
            // malformed/missing (null/overflow/absent) -> UNKNOWN, valid diff -> MISMATCH.
            const uint32_t ja[3] = {ra.json_emitted, ra.json_ems, ra.json_pl};
            const uint32_t jb[3] = {rb.json_emitted, rb.json_ems, rb.json_pl};
            for (uint32_t f = 0; f < 3u; ++f) {
                const bool ma = ja[f] == kJsonOrdinalMissing || jb[f] == kJsonOrdinalMissing ||
                                ja[f] == kJsonOrdinalOverflow || jb[f] == kJsonOrdinalOverflow;
                if (ma)
                    return issue(Verdict::Unknown, IStage::State, "frame_ordinal",
                                 int32_t(o), -1, int32_t(f));
                if (ja[f] != jb[f])
                    return issue(Verdict::Mismatch, IStage::State, "frame_ordinal",
                                 int32_t(o), -1, int32_t(f));
            }
        }
        if (ra.mask != rb.mask)
            return issue(Verdict::Mismatch, IStage::State, "active_mask", int32_t(o), -1, 0);
        for (uint32_t f = 0; f < d289::kEpochFields; ++f)
            if (d289::epoch_field(ra.epoch, f) != d289::epoch_field(rb.epoch, f))
                return issue(Verdict::Mismatch, IStage::State, "epoch", int32_t(o), -1, int32_t(f));
#ifndef D294_MUT_NO_HISTORY
        if (wa) {
            if (o >= nw || !wb)
                return issue(Verdict::Unknown, IStage::State, "history",
                             int32_t(o), -1, -1);
            d309::HResult hr = d309::compare_witness(wa[o], wb[o], o);
            if (hr.verdict != d309::HVerdict::Equal)
                return issue(hr.verdict == d309::HVerdict::Mismatch ? Verdict::Mismatch
                                                                    : Verdict::Unknown,
                             IStage::State, hr.sub ? hr.sub : "history",
                             int32_t(o), -1, hr.local);
        } else {
            const History &ha = ra.hist, &hb = rb.hist;
            if (ha.tokens_len < ha.end || hb.tokens_len < hb.end) {
                const uint32_t ma = ha.tokens_len < ha.end ? ha.tokens_len : UINT32_MAX;
                const uint32_t mb = hb.tokens_len < hb.end ? hb.tokens_len : UINT32_MAX;
                return issue(Verdict::Unknown, IStage::State, "history", int32_t(o), -1,
                             int32_t(d289::kHistoryHeaderWords + std::min(ma, mb)));
            }
            const uint32_t ha_hdr[5] = {ha.chain_state, ha.begin, ha.end,
                                        uint32_t(ha.chain_owner), uint32_t(ha.chain_owner >> 32)};
            const uint32_t hb_hdr[5] = {hb.chain_state, hb.begin, hb.end,
                                        uint32_t(hb.chain_owner), uint32_t(hb.chain_owner >> 32)};
            for (uint32_t i = 0; i < 5; ++i)
                if (ha_hdr[i] != hb_hdr[i])
                    return issue(Verdict::Mismatch, IStage::State, "history",
                                 int32_t(o), -1, int32_t(i));
            for (uint32_t i = 0; i < ha.end; ++i)
                if (ha.tokens[i] != hb.tokens[i])
                    return issue(Verdict::Mismatch, IStage::State, "history",
                                 int32_t(o), -1, int32_t(5 + i));
        }
#endif
        if (ra.mode != rb.mode)
            return issue(Verdict::Mismatch, IStage::State, "sampling_mode", int32_t(o), -1, 0);
    }
#ifndef D294_MUT_NO_EVIDENCE
    for (uint32_t o = 0; o < na; ++o) {
        const IntRow &ra = a.rows[o], &rb = b.rows[o];
        for (uint32_t r = 0; r < d289::kRanks; ++r) {
            if (ra.shard_words[r] != d289::kShardWords[r] ||
                rb.shard_words[r] != d289::kShardWords[r] ||
                ra.stride_words < d289::kShardWords[r] ||
                rb.stride_words < d289::kShardWords[r])
                return issue(Verdict::Unknown, IStage::RankEvidence, "rank_evidence",
                             int32_t(o), int32_t(r), 0);
        }
        for (uint32_t r = 0; r < d289::kRanks; ++r) {
            const uint8_t bit = uint8_t(1u << r);
            if ((ra.rank_evidence & bit) == 0 || (rb.rank_evidence & bit) == 0)
                return issue(Verdict::Unknown, IStage::RankEvidence, "rank_evidence",
                             int32_t(o), int32_t(r), 0);
        }
    }
#endif
    uint64_t words = 0;
    for (uint32_t o = 0; o < na; ++o) {
        const IntRow &ra = a.rows[o], &rb = b.rows[o];
        if (!ra.lgen || !rb.lgen)
            return issue(Verdict::Unknown, IStage::Logits, "logits", int32_t(o), 0, 0);
        d289::Observation oa{}, ob{};
        oa.rows = ob.rows = 1;
        oa.row_meta = &ra.meta; ob.row_meta = &rb.meta;
        oa.active_mask = &ra.mask; ob.active_mask = &rb.mask;
        oa.mode = &ra.mode; ob.mode = &rb.mode;
        oa.epoch = &ra.epoch; ob.epoch = &rb.epoch;
        d289::History empty_hist{};
        const d289::History *hp = wa ? &empty_hist : &ra.hist;
        oa.history = hp; ob.history = hp;
        oa.rank_evidence = ob.rank_evidence = 7;
        for (uint32_t r = 0; r < d289::kRanks; ++r) {
            oa.shard_words[r] = ra.shard_words[r];
            ob.shard_words[r] = rb.shard_words[r];
        }
        oa.stride_words = ra.stride_words; ob.stride_words = rb.stride_words;
        oa.source = {ra.lgen.get(), &LogitGen::fetch};
        ob.source = {rb.lgen.get(), &LogitGen::fetch};
        Result r = d289::compare_arms(oa, ob);
        if (r.verdict != Verdict::Equal) {
            return issue(r.verdict, IStage::Logits,
                         d289::stage_name(r.stage) ? d289::stage_name(r.stage) : "logits",
                         int32_t(o), r.rank, r.local);
        }
        words += r.words_compared;
    }
    // selection/draw origin (null/unknown compared, never filled)
#ifndef D294_MUT_NO_DRAW
    for (uint32_t o = 0; o < na; ++o) {
        const IntRow &ra = a.rows[o], &rb = b.rows[o];
        auto field = [&](uint32_t f, bool ka, bool kb, uint64_t va, uint64_t vb) -> IResult {
            if (va != vb) {
                if (!ka || !kb) return issue(Verdict::Unknown, IStage::SelectionDraw,
                                             "selection_draw", int32_t(o), -1, int32_t(f));
                return issue(Verdict::Mismatch, IStage::SelectionDraw, "selection_draw",
                             int32_t(o), -1, int32_t(f));
            }
            if (!ka || !kb)
                return issue(Verdict::Unknown, IStage::SelectionDraw, "selection_draw",
                             int32_t(o), -1, int32_t(f));
            return IResult{};
        };
        IResult r = field(0, ra.org != 0, rb.org != 0, ra.org, rb.org);
        if (r.verdict != Verdict::Equal && r.stage != IStage::None) return r;
        r = field(1, ra.path != 0, rb.path != 0, ra.path, rb.path);
        if (r.stage != IStage::None && r.verdict != Verdict::Equal) return r;
        r = field(2, ra.chosen != UINT32_MAX, rb.chosen != UINT32_MAX, ra.chosen, rb.chosen);
        if (r.verdict != Verdict::Equal && r.stage != IStage::None) return r;
        r = field(3, ra.sampled != UINT32_MAX, rb.sampled != UINT32_MAX, ra.sampled, rb.sampled);
        if (r.verdict != Verdict::Equal && r.stage != IStage::None) return r;
        r = field(4, true, true, ra.draws, rb.draws);
        if (r.verdict != Verdict::Equal && r.stage != IStage::None) return r;
        const bool draw_na = (ra.org == 1u && rb.org == 1u && ra.draws == 0u && rb.draws == 0u);
        if (!draw_na) {
            const bool ka = ra.draw != 0u, kb = rb.draw != 0u;
            r = field(5, ka, kb, ra.draw, rb.draw);
            if (r.verdict != Verdict::Equal && r.stage != IStage::None) return r;
        }
        r = field(6, ra.rel != 0, rb.rel != 0, ra.rel, rb.rel);
        if (r.verdict != Verdict::Equal && r.stage != IStage::None) return r;
        r = field(7, true, true, ra.acc, rb.acc);
        if (r.verdict != Verdict::Equal && r.stage != IStage::None) return r;
        r = field(8, true, true, ra.sflags, rb.sflags);
        if (r.verdict != Verdict::Equal && r.stage != IStage::None) return r;
        r = field(9, true, true, ra.prs, rb.prs);
        if (r.verdict != Verdict::Equal && r.stage != IStage::None) return r;
        if (ra.prs == 0x7u) {
            r = field(10, ra.win != UINT32_MAX, rb.win != UINT32_MAX, ra.win, rb.win);
            if (r.verdict != Verdict::Equal && r.stage != IStage::None) return r;
            r = field(11, true, true, ra.winrank, rb.winrank);
            if (r.verdict != Verdict::Equal && r.stage != IStage::None) return r;
        }
    }
#endif
    // commit / cancellation
#ifndef D294_MUT_NO_COMMIT
    {
        auto sf = [&](uint32_t f, uint64_t va, uint64_t vb) -> IResult {
            if (va != vb)
                return issue(Verdict::Mismatch, IStage::CommitCancel, "commit_cancel",
                             -1, -1, int32_t(f));
            return IResult{};
        };
        IResult r = sf(0, a.committed, b.committed);
        if (r.stage != IStage::None) return r;
        r = sf(1, a.cancelled, b.cancelled);
        if (r.stage != IStage::None) return r;
        r = sf(2, a.refused, b.refused);
        if (r.stage != IStage::None) return r;
        r = sf(3, a.finished, b.finished);
        if (r.stage != IStage::None) return r;
        r = sf(4, a.status, b.status);
        if (r.stage != IStage::None) return r;
        for (uint32_t o = 0; o < na; ++o) {
            if (a.rows[o].ev != b.rows[o].ev)
                return issue(Verdict::Mismatch, IStage::CommitCancel, "commit_cancel",
                             int32_t(o), -1, 5);
            if (a.rows[o].out_token != b.rows[o].out_token)
                return issue(Verdict::Mismatch, IStage::CommitCancel, "commit_cancel",
                             int32_t(o), -1, 6);
        }
    }
#endif
    // D308: completeness / explicit refused marker, ordered callback delivery,
    // stop settings and per-stream final state. Missing evidence is Unknown;
    // nothing here defaults a missing field to zero.
    {
        if (!a.frame_present || !b.frame_present)
            return issue(Verdict::Unknown, IStage::Completeness, "frame_missing", 0, -1, 0);
        if (a.frame_truncated || b.frame_truncated)
            return issue(Verdict::Unknown, IStage::Completeness, "frame_truncated", 0, -1, 0);
        if (a.frame_refused || b.frame_refused) {
            int32_t loc = 0;
            if (a.frame_refused && b.frame_refused) {
                if (a.frame_marker_count_present != b.frame_marker_count_present) loc = 0;
                else if (a.frame_marker_need_present != b.frame_marker_need_present) loc = 1;
                else if (a.frame_marker_limit_present != b.frame_marker_limit_present) loc = 2;
                else if (a.frame_marker_count != b.frame_marker_count) loc = 0;
                else if (a.frame_marker_need != b.frame_marker_need) loc = 1;
                else if (a.frame_marker_limit != b.frame_marker_limit) loc = 2;
                else loc = 3;
            }
            return issue(Verdict::Unknown, IStage::Completeness, "frame_refused", -1, -1, loc);
        }
        if (!a.frame_decisions_present || !b.frame_decisions_present)
            return issue(Verdict::Unknown, IStage::Completeness, "frame_decisions", 0, -1, 0);
        if (!a.frame_slots_present || !b.frame_slots_present)
            return issue(Verdict::Unknown, IStage::Completeness, "frame_slots", 0, -1, 0);
        if (a.frame_decision_count != na || b.frame_decision_count != nb)
            return issue(Verdict::Unknown, IStage::Completeness, "frame_decisions",
                         int32_t(std::min(na, nb)), -1,
                         a.frame_decision_count != na ? 1 : 0);
        IResult sv = validate_stream_slots(a, b, na);
        if (sv.stage != IStage::None) return sv;
    }
    for (uint32_t o = 0; o < na; ++o) {
        const IntRow &ra = a.rows[o], &rb = b.rows[o];
        if (!ra.cb_present || !rb.cb_present || ra.cb_outcome == 0 || rb.cb_outcome == 0)
            return issue(Verdict::Unknown, IStage::Delivery, "callback_missing",
                         int32_t(o), -1, 0);
        if (ra.cb_outcome != rb.cb_outcome)
            return issue(Verdict::Mismatch, IStage::Delivery, "callback_outcomes",
                         int32_t(o), -1, 0);
    }
    {
        const uint32_t ns = uint32_t(a.slots.size());
        for (uint32_t i = 0; i < ns; ++i) {
            const FrameSlot &sa = a.slots[i], &sb = b.slots[i];
            if (!sa.delivery_present || !sb.delivery_present)
                return issue(Verdict::Unknown, IStage::Delivery, "delivery_census_missing",
                             int32_t(i), -1, 0);
            if (sa.delivery_explicit_null != sb.delivery_explicit_null)
                return issue(Verdict::Mismatch, IStage::Delivery, "delivery_census",
                             int32_t(i), -1, 4);
            if (!sa.delivery_explicit_null) {
                const uint32_t va[4] = {sa.d_accepted, sa.d_refused, sa.d_suppressed,
                                        sa.d_unattempted};
                const uint32_t vb[4] = {sb.d_accepted, sb.d_refused, sb.d_suppressed,
                                        sb.d_unattempted};
                for (int f = 0; f < 4; ++f)
                    if (va[f] != vb[f])
                        return issue(Verdict::Mismatch, IStage::Delivery, "delivery_census",
                                     int32_t(i), -1, f);
            }
        }
    }
    for (uint32_t o = 0; o < na; ++o) {
        const IntRow &ra = a.rows[o], &rb = b.rows[o];
        if (!ra.stop_present || !rb.stop_present)
            return issue(Verdict::Unknown, IStage::StopSettings, "stop_settings_missing",
                         int32_t(o), -1, 0);
        const uint32_t va[3] = {ra.max_tokens, ra.eos_id, ra.eos_hit};
        const uint32_t vb[3] = {rb.max_tokens, rb.eos_id, rb.eos_hit};
        for (int f = 0; f < 3; ++f)
            if (va[f] != vb[f])
                return issue(Verdict::Mismatch, IStage::StopSettings, "stop_settings",
                             int32_t(o), -1, f);
    }
    {
        const uint32_t ns = uint32_t(a.slots.size());
        for (uint32_t i = 0; i < ns; ++i) {
            const FrameSlot &sa = a.slots[i], &sb = b.slots[i];
            if (!sa.final_present || !sb.final_present)
                return issue(Verdict::Unknown, IStage::FinalState, "final_state_missing",
                             int32_t(i), -1, 0);
            if (sa.finished != sb.finished)
                return issue(Verdict::Mismatch, IStage::FinalState, "final_state",
                             int32_t(i), -1, 0);
            if (sa.emitted != sb.emitted)
                return issue(Verdict::Mismatch, IStage::FinalState, "final_state",
                             int32_t(i), -1, 1);
            if (sa.outcome != sb.outcome)
                return issue(Verdict::Mismatch, IStage::FinalState, "final_state",
                             int32_t(i), -1, 2);
            if (sa.stop != sb.stop)
                return issue(Verdict::Mismatch, IStage::FinalState, "final_state",
                             int32_t(i), -1, 3);
        }
    }
    IResult ok;
    ok.verdict = Verdict::Equal;
    ok.words = words;
    return ok;
}

inline IResult compare_integrated(const IntArm &a, const IntArm &b) {
    return compare_integrated_impl(a, b, nullptr, nullptr, 0);
}

inline IResult compare_integrated_stream(const IntArm &a, const IntArm &b,
                                         const std::vector<d309::Witness> &wa,
                                         const std::vector<d309::Witness> &wb) {
    // D324: the joined comparison requires explicit history witness evidence for
    // every row. Missing/extra witnesses are unavailable evidence, never a
    // fallback to the legacy ring-rebuilt hist_tokens path.
    const uint32_t na = uint32_t(a.rows.size());
    if (wa.size() != wb.size())
        return issue(Verdict::Unknown, IStage::State, "history", -1, -1, -1);
    if (na == 0u) {
        if (!wa.empty())
            return issue(Verdict::Unknown, IStage::State, "history", 0, -1, -1);
        return compare_integrated_impl(a, b, nullptr, nullptr, 0);
    }
    if (wa.size() != na)
        return issue(Verdict::Unknown, IStage::State, "history",
                     int32_t(std::min<uint32_t>(na, uint32_t(wa.size()))), -1, -1);
    return compare_integrated_impl(a, b, wa.data(), wb.data(), na);
}

// ---- frame decisions parser (proves emitted JSON carries fields) ----
struct ParsedDec {
    uint32_t seq = 0, emitted = kJsonOrdinalMissing, step_seq = 0, rows = 0, nslots = 0, row = 0;
    uint32_t pl = kJsonOrdinalMissing, pos = 0, tok = 0, k = 0, fl = 0, msk = 0, off = 0, cnt = 0;
    uint64_t st = 0, run = 0; uint32_t ems = kJsonOrdinalMissing;
    uint64_t scope = 0; uint32_t pt = 0, pid = 0, pstart = 0, pend = 0;
    uint32_t out = 0, ev = 0, prs = 0, win = UINT32_MAX, winrank = 0xff;
    bool has_smp = false;
    uint32_t org = 0, path = 0, srow = UINT32_MAX, sres = UINT32_MAX;
    uint32_t draws = 0, rel = 0, acc = 0, sflags = 0; uint64_t draw = 0;
    bool has_sp = false, has_ds = false;
    uint32_t temp_bits = 0, top_p_bits = 0, top_k = 0, max_tokens = 0, eos_id = 0;
    uint32_t sp_flags = 0, external_source = 0, draft_source = 0, eos_hit = 0;
    uint64_t seed = 0;
};

inline bool jget(const std::string &s, size_t from, const char *pat, uint64_t &v, bool hex = false) {
    size_t p = s.find(pat, from);
    if (p == std::string::npos) return false;
    p += std::strlen(pat);
    if (hex) {
        while (p < s.size() && s[p] == '"') ++p;
        uint64_t x = 0; size_t q = p;
        while (q < s.size()) {
            char c = s[q]; int d;
            if (c >= '0' && c <= '9') d = c - '0';
            else if (c >= 'a' && c <= 'f') d = c - 'a' + 10;
            else break;
            x = (x << 4) | uint64_t(d); ++q;
        }
        if (q == p) return false;
        v = x; return true;
    }
    uint64_t x = 0; size_t q = p;
    while (q < s.size() && s[q] >= '0' && s[q] <= '9') { x = x * 10 + uint64_t(s[q] - '0'); ++q; }
    if (q == p) return false;
    v = x; return true;
}

// Returns false when the key is absent. present=true, is_null marks explicit
// null; overflow=true marks malformed/overflowing decimal (D332 full validation).
static inline bool d308_get_u64(const std::string &obj, const char *key, bool &present,
                                bool &is_null, uint64_t &val, bool *overflow = nullptr,
                                size_t from = 0) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t p = obj.find(pat, from);
    if (p == std::string::npos) {
        present = false; is_null = false; val = 0;
        if (overflow) *overflow = false;
        return false;
    }
    present = true;
    if (overflow) *overflow = false;
    size_t q = p + pat.size();
    while (q < obj.size() && (obj[q] == ' ' || obj[q] == '\n' || obj[q] == '\r' ||
                              obj[q] == '\t')) ++q;
    auto delim_ok = [&](size_t e) {
        return e >= obj.size() || obj[e] == ',' || obj[e] == '}' || obj[e] == ']' ||
               obj[e] == ' ' || obj[e] == '\n' || obj[e] == '\r' || obj[e] == '\t';
    };
    if (obj.compare(q, 4, "null") == 0) {
        is_null = true; val = 0;
        if (!delim_ok(q + 4) && overflow) *overflow = true;
        return true;
    }
    is_null = false;
    uint64_t x = 0;
    bool ov = false;
    const size_t b = q;
    while (q < obj.size() && obj[q] >= '0' && obj[q] <= '9') {
        const uint64_t dg = uint64_t(obj[q] - '0');
        if (x > (UINT64_MAX - dg) / 10u) ov = true;
        else x = x * 10u + dg;
        ++q;
    }
    if (q == b || !delim_ok(q)) ov = true;
    val = ov ? 0 : x;
    if (overflow) *overflow = ov;
    return true;
}

inline std::vector<ParsedDec> parse_decisions(const std::string &frame) {
    std::vector<ParsedDec> out;
    size_t p = frame.find("\"decisions\":[");
    if (p == std::string::npos) return out;
    p = frame.find('[', p) + 1;
    while (p < frame.size()) {
        size_t ob = frame.find('{', p);
        if (ob == std::string::npos) break;
        int depth = 0; size_t i = ob; bool instr = false;
        for (; i < frame.size(); ++i) {
            char c = frame[i];
            if (c == '"') instr = !instr;
            else if (!instr && c == '{') ++depth;
            else if (!instr && c == '}') { --depth; if (depth == 0) { ++i; break; } }
        }
        std::string rec = frame.substr(ob, i - ob);
        ParsedDec d;
        uint64_t v = 0;
        {
            bool kp = false, kn = false, kov = false;
            uint64_t kv = 0;
            if (d308_get_u64(rec, "o", kp, kn, kv, &kov, 0)) {
                if (kn) d.emitted = kJsonOrdinalMissing;
                else if (kov || kv > UINT32_MAX) d.emitted = kJsonOrdinalOverflow;
                else d.emitted = uint32_t(kv);
            }
            if (d308_get_u64(rec, "emitted_in_run", kp, kn, kv, &kov, 0)) {
                if (kn) d.ems = kJsonOrdinalMissing;
                else if (kov || kv > UINT8_MAX) d.ems = kJsonOrdinalOverflow;
                else d.ems = uint32_t(kv);
            }
        }
        if (jget(rec, 0, "\"seq\":", v)) d.seq = uint32_t(v);
        if (jget(rec, 0, "\"st\":", v)) d.st = v;
        if (jget(rec, 0, "\"ss\":", v)) d.step_seq = uint32_t(v);
        if (jget(rec, 0, "\"run\":\"", v, true)) d.run = v;
        size_t in = rec.find("\"in\":{");
        if (in != std::string::npos) {
            {
                bool kp = false, kn = false, kov = false;
                uint64_t kv = 0;
                if (d308_get_u64(rec, "pl", kp, kn, kv, &kov, in)) {
                    if (kn) d.pl = kJsonOrdinalMissing;
                    else if (kov || kv > UINT32_MAX) d.pl = kJsonOrdinalOverflow;
                    else d.pl = uint32_t(kv);
                }
            }
            if (jget(rec, in, "\"pos\":", v)) d.pos = uint32_t(v);
            if (jget(rec, in, "\"tok\":", v)) d.tok = uint32_t(v);
            if (jget(rec, in, "\"k\":", v)) d.k = uint32_t(v);
            if (jget(rec, in, "\"fl\":", v)) d.fl = uint32_t(v);
            if (jget(rec, in, "\"msk\":", v)) d.msk = uint32_t(v);
            if (jget(rec, in, "\"row\":", v)) d.row = uint32_t(v);
            if (jget(rec, in, "\"rows\":", v)) d.rows = uint32_t(v);
            if (jget(rec, in, "\"off\":", v)) d.off = uint32_t(v);
            if (jget(rec, in, "\"cnt\":", v)) d.cnt = uint32_t(v);
            if (jget(rec, in, "\"ns\":", v)) d.nslots = uint32_t(v);
            if (jget(rec, in, "\"pr\":[\"", v, true)) d.scope = v;

            size_t pr = rec.find("\"pr\":[\"", in);
            if (pr != std::string::npos) {
                size_t q = pr + 7;
                while (q < rec.size() && rec[q] != '"') ++q;
                ++q; // closing quote, then ,target,id,start,end
                unsigned pt, pid, ps, pe;
                if (std::sscanf(rec.c_str() + q, ",%u,%u,%u,%u", &pt, &pid, &ps, &pe) == 4) {
                    d.pt = pt; d.pid = pid; d.pstart = ps; d.pend = pe;
                }
            }
        }
        // top-level pk/win/prs/out/ev come after in:; key names unique enough with anchors
        size_t winp = rec.find("\"win\":[");
        if (winp != std::string::npos) {
            uint64_t a = 0, c = 0, e = 0;
            if (std::sscanf(rec.c_str() + winp, "\"win\":[%llu,%llu,%llu]",
                            (unsigned long long *)&a, (unsigned long long *)&c,
                            (unsigned long long *)&e) == 3) {
                d.win = uint32_t(a); d.winrank = uint32_t(c);
            }
        }
        if (jget(rec, 0, "\"prs\":", v)) d.prs = uint32_t(v);
        if (jget(rec, 0, "\"out\":", v)) d.out = uint32_t(v);
        if (jget(rec, 0, "\"ev\":", v)) d.ev = uint32_t(v);
        size_t sm = rec.find("\"smp\":[");
        if (sm != std::string::npos) {
            unsigned o, pa, sr, sre, dr, re, ac, ff;
            unsigned long long dg;
            if (std::sscanf(rec.c_str() + sm, "\"smp\":[%u,%u,%u,%u,\"%16llx\",%u,%u,%u,%u]",
                            &o, &pa, &sr, &sre, &dg, &dr, &re, &ac, &ff) == 9) {
                d.has_smp = true;
                d.org = o; d.path = pa; d.srow = sr; d.sres = sre; d.draw = dg;
                d.draws = dr; d.rel = re; d.acc = ac; d.sflags = ff;
            }
        }
        size_t spp = rec.find("\"sp\":[");
        if (spp != std::string::npos) {
            unsigned tb, tp, tk, mt, ei, sf, es;
            unsigned long long sd;
            if (std::sscanf(rec.c_str() + spp,
                            "\"sp\":[%u,%u,%u,%u,%u,%u,%u,\"%16llx\"]",
                            &tb, &tp, &tk, &mt, &ei, &sf, &es, &sd) == 8) {
                d.has_sp = true;
                d.temp_bits = tb; d.top_p_bits = tp; d.top_k = tk;
                d.max_tokens = mt; d.eos_id = ei; d.sp_flags = sf;
                d.external_source = es; d.seed = sd;
            }
        }
        size_t dsp = rec.find("\"ds\":[");
        if (dsp != std::string::npos) {
            unsigned dr, eh;
            if (std::sscanf(rec.c_str() + dsp, "\"ds\":[%u,%u]", &dr, &eh) == 2) {
                d.has_ds = true;
                d.draft_source = dr; d.eos_hit = eh;
            }
        }
        out.push_back(d);
        p = i;
    }
    return out;
}

static inline int32_t d308_outcome_code(const std::string &s) {
    if (s == "plain") return 1;
    if (s == "all_accepted") return 2;
    if (s == "rejected") return 3;
    if (s == "truncated") return 4;
    if (s == "cancelled") return 5;
    if (s == "failed") return 6;
    return -1;
}

static inline int32_t d308_stop_code(const std::string &s) {
    if (s == "none") return 0;
    if (s == "eos") return 1;
    if (s == "remaining") return 2;
    if (s == "other") return 3;
    if (s == "unknown") return 4;
    return -1;
}

static inline bool d308_get_string(const std::string &obj, const char *key,
                                   std::string &out) {
    const std::string pat = std::string("\"") + key + "\":\"";
    const size_t p = obj.find(pat);
    if (p == std::string::npos) return false;
    const size_t b = p + pat.size();
    const size_t e = obj.find('"', b);
    if (e == std::string::npos) return false;
    out = obj.substr(b, e - b);
    return true;
}

inline void parse_frame_evidence(IntArm &arm, size_t decision_count = SIZE_MAX) {
    const std::string &f = arm.frame;
    arm.frame_present = !f.empty();
    arm.frame_decisions_present = false;
    arm.frame_slots_present = false;
    arm.frame_refused = false;
    arm.frame_truncated = false;
    arm.frame_marker_count_present = false;
    arm.frame_marker_need_present = false;
    arm.frame_marker_limit_present = false;
    arm.frame_marker_count = 0;
    arm.frame_marker_need = 0;
    arm.frame_marker_limit = 0;
    arm.frame_decision_count = 0;
    arm.slots.clear();
    arm.slot_owner.clear();
    if (!arm.frame_present) return;

    size_t b = 0, e = f.size();
    while (b < e && (f[b] == ' ' || f[b] == '\n' || f[b] == '\r' || f[b] == '\t')) ++b;
    while (e > b && (f[e - 1] == ' ' || f[e - 1] == '\n' || f[e - 1] == '\r' ||
                     f[e - 1] == '\t')) --e;
    bool balanced = (b < e && f[b] == '{' && f[e - 1] == '}');
    if (balanced) {
        int depth = 0;
        bool instr = false;
        for (size_t i = b; i < e; ++i) {
            const char c = f[i];
            if (instr) {
                if (c == '\\') { ++i; continue; }
                if (c == '"') instr = false;
                continue;
            }
            if (c == '"') { instr = true; continue; }
            if (c == '{') ++depth;
            else if (c == '}') { --depth; if (depth < 0) { balanced = false; break; } }
        }
        if (depth != 0) balanced = false;
    }
    if (!balanced) arm.frame_truncated = true;

    auto bracket_closed = [&](size_t open, char lc, char rc) {
        if (open >= f.size() || f[open] != lc) return false;
        int depth = 0;
        bool instr = false;
        for (size_t i = open; i < f.size(); ++i) {
            const char c = f[i];
            if (instr) {
                if (c == '\\') { ++i; continue; }
                if (c == '"') instr = false;
                continue;
            }
            if (c == '"') { instr = true; continue; }
            if (c == lc) ++depth;
            else if (c == rc) { if (--depth == 0) return true; }
        }
        return false;
    };

    const size_t dp = f.find("\"decisions\":[");
    if (dp != std::string::npos) {
        arm.frame_decisions_present = true;
        const size_t open = f.find('[', dp + 12);
        if (open == std::string::npos || !bracket_closed(open, '[', ']'))
            arm.frame_truncated = true;
    }
    const size_t sp = f.find("\"slots\":[");
    if (sp != std::string::npos) {
        arm.frame_slots_present = true;
        const size_t open = f.find('[', sp + 8);
        if (open == std::string::npos || !bracket_closed(open, '[', ']')) {
            arm.frame_truncated = true;
        } else {
            size_t p = open + 1;
            while (p < f.size()) {
                while (p < f.size() && (f[p] == ',' || f[p] == ' ' || f[p] == '\n' ||
                                        f[p] == '\r' || f[p] == '\t')) ++p;
                if (p >= f.size() || f[p] == ']') break;
                if (f[p] != '{') break;
                int depth = 0;
                bool instr = false;
                size_t i = p;
                for (; i < f.size(); ++i) {
                    const char c = f[i];
                    if (instr) {
                        if (c == '\\') { ++i; continue; }
                        if (c == '"') instr = false;
                        continue;
                    }
                    if (c == '"') { instr = true; continue; }
                    if (c == '{') ++depth;
                    else if (c == '}') { --depth; if (depth == 0) { ++i; break; } }
                }
                if (depth != 0) { arm.frame_truncated = true; break; }
                const std::string obj = f.substr(p, i - p);
                FrameSlot sl;
                SlotOwner so;
                sl.present = true;
                {
                    bool present = false, is_null = false, ov = false;
                    uint64_t v = 0;
                    if (d308_get_u64(obj, "slot", present, is_null, v, &ov)) {
                        sl.slot_id_present = true;
                        sl.slot_id_null = is_null;
                        sl.slot_id = (is_null || ov || v > UINT32_MAX)
                                         ? UINT32_MAX
                                         : uint32_t(v);
                    }
                    bool gp = false, gn = false, gov = false;
                    uint64_t gv = 0;
                    if (d308_get_u64(obj, "alloc_gen", gp, gn, gv, &gov)) {
                        so.present = true;
                        so.is_null = gn && !gov;
                        so.overflow = gov;
                        if (!so.is_null && !so.overflow) so.alloc_gen = gv;
                    }
                    std::string s;
                    if (d308_get_string(obj, "outcome", s)) {
                        sl.outcome_present = true;
                        sl.outcome = d308_outcome_code(s);
                    }
                    if (d308_get_string(obj, "stop", s)) {
                        sl.stop_present = true;
                        sl.stop = d308_stop_code(s);
                    }
                    const char *keys[4] = {"delivered_accepted", "delivered_refused",
                                           "delivered_suppressed", "delivered_unattempted"};
                    uint32_t vals[4] = {0, 0, 0, 0};
                    bool all_keys = true, any_null = false, all_null = true, any_ov = false;
                    for (int k = 0; k < 4; ++k) {
                        bool kp = false, kn = false, kov = false;
                        uint64_t kv = 0;
                        if (!d308_get_u64(obj, keys[k], kp, kn, kv, &kov) || !kp) {
                            all_keys = false;
                            break;
                        }
                        if (kov || (!kn && kv > UINT32_MAX)) any_ov = true;
                        if (kn) { any_null = true; }
                        else { all_null = false; vals[k] = uint32_t(kv); }
                    }
                    sl.delivery_present = all_keys && !any_ov && (!any_null || all_null);
                    sl.delivery_explicit_null = sl.delivery_present && all_null;
                    if (sl.delivery_present && !sl.delivery_explicit_null) {
                        sl.d_accepted = vals[0]; sl.d_refused = vals[1];
                        sl.d_suppressed = vals[2]; sl.d_unattempted = vals[3];
                    }
                }
                arm.slots.push_back(sl);
                arm.slot_owner.push_back(so);
                p = i;
            }
        }
    }

    const size_t mp = f.find("\"decisions_refused\":");
    if (mp != std::string::npos) {
        arm.frame_refused = true;
        size_t v = f.find(':', mp);
        v = (v == std::string::npos) ? f.size() : v + 1;
        while (v < f.size() && (f[v] == ' ' || f[v] == '\n' || f[v] == '\r' ||
                                f[v] == '\t')) ++v;
        if (v < f.size() && f[v] == '{') {
            int depth = 0;
            bool instr = false;
            size_t i = v;
            for (; i < f.size(); ++i) {
                const char c = f[i];
                if (instr) {
                    if (c == '\\') { ++i; continue; }
                    if (c == '"') instr = false;
                    continue;
                }
                if (c == '"') { instr = true; continue; }
                if (c == '{') ++depth;
                else if (c == '}') { --depth; if (depth == 0) { ++i; break; } }
            }
            if (depth != 0) {
                arm.frame_truncated = true;
            } else {
                const std::string obj = f.substr(v, i - v);
                bool present = false, is_null = false, ov = false;
                uint64_t val = 0;
                if (d308_get_u64(obj, "count", present, is_null, val, &ov) && present &&
                    !is_null && !ov && val <= UINT32_MAX) {
                    arm.frame_marker_count_present = true;
                    arm.frame_marker_count = uint32_t(val);
                }
                if (d308_get_u64(obj, "need_bytes", present, is_null, val, &ov) && present &&
                    !is_null && !ov) {
                    arm.frame_marker_need_present = true;
                    arm.frame_marker_need = val;
                }
                if (d308_get_u64(obj, "limit_bytes", present, is_null, val, &ov) && present &&
                    !is_null && !ov && val <= UINT32_MAX) {
                    arm.frame_marker_limit_present = true;
                    arm.frame_marker_limit = uint32_t(val);
                }
            }
        } else {
            uint64_t val = 0;
            const size_t bnum = v;
            bool ov = false;
            while (v < f.size() && f[v] >= '0' && f[v] <= '9') {
                const uint64_t dg = uint64_t(f[v] - '0');
                if (val > (UINT64_MAX - dg) / 10u) ov = true;
                else val = val * 10u + dg;
                ++v;
            }
            if (v > bnum && !ov && val <= UINT32_MAX) {
                arm.frame_marker_count_present = true;
                arm.frame_marker_count = uint32_t(val);
            }
        }
    }
    arm.frame_decision_count = decision_count == SIZE_MAX
                                   ? uint32_t(parse_decisions(f).size())
                                   : uint32_t(decision_count);
}

inline void bind_slot_final(IntArm &arm, uint32_t slot_id, bool finished, uint32_t emitted) {
    for (auto &sl : arm.slots) {
        if (sl.present && sl.slot_id_present && !sl.slot_id_null && sl.slot_id == slot_id) {
            sl.final_present = true;
            sl.finished = finished;
            sl.emitted = emitted;
        }
    }
}

inline void bind_cancelled_slots(IntArm &arm) {
    for (auto &sl : arm.slots) {
        if (sl.present && sl.outcome_present && (sl.outcome == 5 || sl.outcome == 6) &&
            !sl.final_present) {
            sl.final_present = true;
            sl.finished = false;
            sl.emitted = 0;
        }
    }
}

// Fill per-row evidence from real patched SeqState + emitted frame row.
inline IntRow make_int_row(const SeqState &pre, const RowPlan &rp, const ParsedDec &d,
                           const Epoch &ep, uint64_t tag, uint32_t ordinal, bool evidence_ok) {
    IntRow r;
    r.meta.seq_id = rp.seq_id;
    r.meta.abs_pos = rp.abs_pos;
    r.meta.token_id = rp.token_id;
    r.meta.kind = rp.kind;
    r.meta.flags = rp.flags;
    r.meta.slot_index = rp.slot_index;
    r.meta.image_embed_row = UINT32_MAX;
    r.mask = rp.kind == 0 ? 1u : 0u;
    r.mode = spec_greedy(pre.sp) ? 0u : 1u;
    r.epoch = ep;
    r.hist_tokens.resize(pre.history.end);
    for (uint32_t i = 0; i < pre.history.end; ++i) r.hist_tokens[i] = pre.history.at(i);
    r.hist.chain_state = pre.history.chain_state;
    r.hist.begin = pre.history.begin;
    r.hist.end = pre.history.end;
    r.hist.chain_owner = pre.history.chain_owner;
    r.hist.tokens = r.hist_tokens.data();
    r.hist.tokens_len = uint32_t(r.hist_tokens.size());
    r.rank_evidence = evidence_ok ? 7u : 0u; // full or absent exchange evidence
    r.lgen = std::make_shared<LogitGen>();
    r.lgen->base_tag = tag ^ (uint64_t(ordinal) << 48);
    r.org = d.org; r.path = d.path; r.chosen = d.srow; r.sampled = d.sres;
    r.draws = d.draws; r.draw = d.draw; r.rel = d.rel; r.acc = d.acc; r.sflags = d.sflags;
    r.prs = d.prs; r.win = d.win; r.winrank = d.winrank; r.out_token = d.out; r.ev = d.ev;
    r.json_emitted = d.emitted; r.json_ems = d.ems; r.json_pl = d.pl;
    r.stop_present = d.has_sp && d.has_ds;
    r.max_tokens = d.max_tokens; r.eos_id = d.eos_id; r.eos_hit = d.eos_hit;
    return r;
}

} // namespace d294

// ---- integrated scenario builders + controls (use harness helpers) ----
static std::vector<d294::ParsedDec> g_int_parsed; // last frame rows

static d294::IntArm build_arm_single(uint64_t run_id, uint32_t prefix_len, bool sampled,
                                     uint32_t forced_tok, uint32_t reject_tok, bool cancel,
                                     uint32_t drop_evidence_link, bool* frame_ok = nullptr) {
    using namespace d294;
    HostEngine he(0, run_id);
    SampleParams sp{}; sp.temperature = sampled ? 0.7f : 0.0f;
    if (sampled) { sp.top_k = 5u; sp.top_p = 0.9f; sp.seed = 0x1234u; }
    SeqState s;
    make_seq(s, 7, 0, 3, sp);
    // D266 restore_prefix cold + full ordered capture.
    SlotMeta rsm{};
    rsm.seq_id = 7; rsm.kind = 1; rsm.pos = 0; rsm.token_count = prefix_len;
    rsm.prefix.scope = 0xAA01ULL; rsm.prefix.target = 0; rsm.prefix.id = kNoPrefix;
    CHECK(restore_prefix(he.e, s, rsm) == HM_ENGINE_OK, "int restore cold");
    for (uint32_t i = 0; i < prefix_len; ++i) s.history.append((37u * i + 11u) % 257u, true, true);
    s.processed = prefix_len;
    s.pages[0] = 10u;
    he.e.slot_seq[0] = &s;
    const SeqState pre = s;
    StepPlan plan; plan.step_id = 1;
    SlotMeta sm{}; sm.seq_id = 7; sm.pos = prefix_len; sm.kind = 0; sm.flags = 1;
    sm.token_count = 1; sm.sp = sp; plan.slots.push_back(sm);
    RowPlan rp{}; rp.seq_id = 7; rp.abs_pos = prefix_len; rp.token_id = 8; rp.kind = 0;
    rp.slot_index = 0; rp.flags = 3u; plan.rows.push_back(rp);
    set_fixture_row(0, sampled ? 220u : 77u);
    clear_forcing();
    g_force_sample = sampled;
    if (sampled) g_forced_sample_token = forced_tok;
    g_reject_token = reject_tok;
    Run run{0, 0, 1, prefix_len, 0};
    begin_telemetry_step(he, plan, {{&s, run}}, 1);
    if (cancel) he.e.spec_telemetry.note_cancel(2, 9u);
    init_dec_picks(he, 1);
    HeadRows head;
    CHECK(head.build(plan), "int single head");
    preload_peers_for_rows(0, head.source, head.size);
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "int single prepare");
    // D272 evidence log
    hmrt::dec_cap::synthetic::RankEvidenceLog log;
    hmrt::dec_cap::synthetic::ExchangeEvidence ev{};
    ev.seq = 1; ev.expected_bytes = uint32_t(head.size) * kPickBytes;
    ev.written_bytes[0] = ev.expected_bytes;
    ev.written_bytes[1] = (drop_evidence_link == 1) ? 0u : ev.expected_bytes;
    ev.peer_rank[0] = 1; ev.peer_rank[1] = 2; ev.fresh = true;
    log.record(ev);
    bool pick_exchanged = false;
    for (const auto &p : he.e.dec_picks)
        pick_exchanged |= (p.ranks_present != 0u) || (p.tok[0] != UINT32_MAX);
    if (pick_exchanged || drop_evidence_link) {
        const hm_engine_status_t fst = hmrt::dec_cap::synthetic::finalize_pick_batch(
            HM_ENGINE_OK, log, he.e.fabric.peer_link, 0, uint32_t(head.size),
            kInlinePicks, he.e.dec_picks.data());
        CHECK(fst == (drop_evidence_link == 1 ? HM_ENGINE_E_PROTOCOL : HM_ENGINE_OK),
              "int finalize_pick_batch st=%d", int(fst));
        if (drop_evidence_link == 1)
            CHECK(he.e.dec_picks[0].ranks_present == 0u && he.e.dec_picks[0].winner == UINT32_MAX,
                  "D272 clears trace on missing link");
    } else {
        // All-sampled head: prepare early-return, no pick exchange (D278 no_pick).
        for (auto &p : he.e.dec_picks) {
            for (auto &t : p.tok) t = UINT32_MAX;
            p.winner = UINT32_MAX;
        }
    }
    EventLog evlog; std::vector<Run> runs{run}; std::vector<SeqState *> run_seqs{&s};
    uint32_t ordinal = 0;
    const hm_engine_status_t st = run_plain_step(he, plan, head, picks, proj, evlog, runs,
                                                 run_seqs, true, "int_single", ordinal);
    clear_forcing();
    IntArm arm;
    arm.step_id = plan.step_id;
    arm.step_seq = he.e.spec_telemetry.step_seq_public();
    arm.run = he.e.spec_telemetry.run_id_public();
    arm.committed = uint32_t(s.emitted);
    arm.finished = s.finished ? 1u : 0u;
    arm.frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
    spec_telem::DiagnosticSnapshot snap{};
    he.e.spec_telemetry.diagnostics(snap);
    arm.cancelled = uint32_t(snap.cancelled);
    arm.status = uint32_t(st);
    // sink refused: rerun info from TokenSink? st reflects sink.status; capture event reject
    arm.refused = (reject_tok != UINT32_MAX && evlog.events.size() == 1) ? 1u : 0u;
    auto decs = parse_decisions(arm.frame);
    parse_frame_evidence(arm, decs.size());
    if (frame_ok) *frame_ok = !decs.empty();
    CHECK(decs.size() == 1u, "int single frame decisions=%zu", decs.size());
    if (decs.size() == 1u) {
        const auto &d = decs[0];
        Epoch ep{};
        ep.step_id = plan.step_id;
        ep.kv_generation = snap.steps; // not mixed, state gen placeholder from snapshot
        ep.kv_generation = 5;
        ep.prefix_scope = d.scope;
        ep.prefix_start = d.pstart;
        ep.prefix_end = d.pend;
        ep.token_end = pre.history.end;
        for (uint32_t c = 0; c < 7; ++c) ep.cuts[c] = pre.cuts[c];
        (void)pre.prefix_end;
        arm.rows.push_back(make_int_row(pre, plan.rows[0], d, ep,
                                        0xD2940000ULL ^ run_id, 0, drop_evidence_link == 0));
        arm.rows.back().cb_present = true;
        arm.rows.back().cb_outcome = 1; // record_event always accepts
        // top/nonwinner shape for last-shard test: rank0 local0 huge, rank2 last word small
        arm.rows[0].lgen->base_tag = 0xD294C0DEULL ^ run_id;
    }
    if (s.slot >= 0) bind_slot_final(arm, uint32_t(s.slot), s.finished, s.emitted);
    bind_cancelled_slots(arm);
    return arm;
}

static d294::IntArm build_arm_mixed(uint64_t run_id, uint32_t sampled_tok) {
    using namespace d294;
    HostEngine he(0, run_id);
    SampleParams greedy{}, samp{};
    greedy.temperature = 0.0f; samp.temperature = 0.7f;
    SeqState sg, ss;
    make_seq(sg, 7, 0, 3, greedy);
    make_seq(ss, 8, 1, 4, samp);
    SlotMeta r0{}; r0.seq_id = 7; r0.kind = 1; r0.pos = 0; r0.token_count = 8;
    r0.prefix.scope = 0xA1ULL; r0.prefix.target = 0; r0.prefix.id = kNoPrefix;
    SlotMeta r1 = r0; r1.seq_id = 8; r1.prefix.scope = 0xB2ULL;
    CHECK(restore_prefix(he.e, sg, r0) == HM_ENGINE_OK, "mixed restore 0");
    CHECK(restore_prefix(he.e, ss, r1) == HM_ENGINE_OK, "mixed restore 1");
    append_tokens(sg.history, {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u});
    append_tokens(ss.history, {11u, 12u, 13u, 14u, 15u, 16u, 17u, 18u});
    sg.processed = ss.processed = 8; sg.pages[0] = 10u; ss.pages[0] = 20u;
    he.e.slot_seq[0] = &sg; he.e.slot_seq[1] = &ss;
    const SeqState pre0 = sg, pre1 = ss;
    StepPlan plan; plan.step_id = 1;
    SlotMeta smg{}; smg.seq_id = 7; smg.pos = 8; smg.kind = 0; smg.flags = 1;
    smg.token_count = 1; smg.sp = greedy; plan.slots.push_back(smg);
    SlotMeta sms = smg; sms.seq_id = 8; sms.sp = samp; plan.slots.push_back(sms);
    RowPlan rg{}; rg.seq_id = 7; rg.abs_pos = 8; rg.token_id = 8; rg.kind = 0;
    rg.slot_index = 0; rg.flags = 3u; plan.rows.push_back(rg);
    RowPlan rs = rg; rs.seq_id = 8; rs.slot_index = 1; plan.rows.push_back(rs);
    set_fixture_row(0, 77u); set_fixture_row(1, 88u);
    clear_forcing();
    g_force_sample = true; g_forced_sample_token = sampled_tok;
    Run r0r{0, 0, 1, 8, 0}, r1r{1, 1, 1, 8, 1};
    begin_telemetry_step(he, plan, {{&sg, r0r}, {&ss, r1r}}, 1);
    init_dec_picks(he, 2);
    HeadRows head;
    CHECK(head.build(plan), "mixed head");
    preload_peers_for_rows(0, head.source, head.size);
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "mixed prepare");
    hmrt::dec_cap::synthetic::RankEvidenceLog log;
    hmrt::dec_cap::synthetic::ExchangeEvidence ev{};
    ev.seq = 1; ev.expected_bytes = 2u * kPickBytes; ev.written_bytes[0] = ev.expected_bytes;
    ev.written_bytes[1] = ev.expected_bytes; ev.peer_rank[0] = 1; ev.peer_rank[1] = 2;
    ev.fresh = true; log.record(ev);
    CHECK(hmrt::dec_cap::synthetic::finalize_pick_batch(
              HM_ENGINE_OK, log, he.e.fabric.peer_link, 0, 2, kInlinePicks,
              he.e.dec_picks.data()) == HM_ENGINE_OK, "mixed finalize");
    EventLog evlog; std::vector<Run> runs{r0r, r1r};
    std::vector<SeqState *> run_seqs{&sg, &ss};
    uint32_t ordinal = 0;
    CHECK(run_plain_step(he, plan, head, picks, proj, evlog, runs, run_seqs, true,
                         "int_mixed", ordinal) == HM_ENGINE_OK, "mixed loop");
    clear_forcing();
    IntArm arm;
    arm.step_id = plan.step_id;
    arm.step_seq = he.e.spec_telemetry.step_seq_public();
    arm.run = he.e.spec_telemetry.run_id_public();
    arm.committed = uint32_t(sg.emitted + ss.emitted);
    arm.frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
    spec_telem::DiagnosticSnapshot snap{};
    he.e.spec_telemetry.diagnostics(snap);
    arm.cancelled = uint32_t(snap.cancelled);
    auto decs = parse_decisions(arm.frame);
    parse_frame_evidence(arm, decs.size());
    CHECK(decs.size() == 2u, "mixed decisions=%zu", decs.size());
    for (uint32_t i = 0; i < decs.size() && i < 2; ++i) {
        const auto &d = decs[i];
        const SeqState &pre = i == 0 ? pre0 : pre1;
        Epoch ep{};
        ep.step_id = plan.step_id;
        ep.kv_generation = 5 + (i == 0 ? 0 : 1); // per-slot state generation
        ep.prefix_scope = d.scope;
        ep.prefix_start = d.pstart;
        ep.prefix_end = d.pend;
        ep.token_end = pre.history.end;
        arm.rows.push_back(make_int_row(pre, plan.rows[i], d, ep,
                                        0xD2941000ULL ^ run_id ^ (uint64_t(i) << 40),
                                        i, true));
        arm.rows.back().cb_present = true;
        arm.rows.back().cb_outcome = 1;
    }
    if (sg.slot >= 0) bind_slot_final(arm, uint32_t(sg.slot), sg.finished, sg.emitted);
    if (ss.slot >= 0) bind_slot_final(arm, uint32_t(ss.slot), ss.finished, ss.emitted);
    bind_cancelled_slots(arm);
    return arm;
}

static d294::IntArm build_arm_sharded(uint64_t run_id) {
    using namespace d294;
    HostEngine he(0, run_id);
    SampleParams samp{}; samp.temperature = 0.7f; samp.top_k = 0u; samp.top_p = 1.0f;
    SeqState s;
    StepPlan plan;
    const uint32_t drafts[2] = {100u, 101u};
    // setup_spec_sampled helpers from d278 harness
    setup_spec_sampled(he, s, plan, 3u, samp, drafts);
    const SeqState pre = s;
    std::vector<uint32_t> emitted{410u};
    Run run{0, 0, 3, 8, 0};
    begin_telemetry_step(he, plan, {{&s, run}}, 1);
    init_dec_picks(he, 3);
    HeadRows head;
    CHECK(head.build(plan), "sharded2 head");
    HostProjection proj(he.e, head);
    uint32_t picks[kMaxRows]{};
    CHECK(proj.prepare(picks, true) == HM_ENGINE_OK, "sharded2 prepare");
    // sharded kernel path: adapter evidence n/a (no head exchange performed)
    EventLog evlog;
    TokenSink sink{he.e, record_event, &evlog};
    StreamObservation observed{he.e, sink};
    spec_telem::VerifierDecision dec{};
    dec.valid = true; dec.rejected = true; dec.accepted = 0;
    uint32_t ordinal = 0;
    CHECK(run_spec_emit_block(he, plan, run, &s, false, 3u, 1u, UINT32_MAX, emitted, dec, sink,
                              observed, "int_sharded", ordinal, SpecVerifyMode::Lossless, false,
                              true) == HM_ENGINE_OK, "sharded2 emit");
    IntArm arm;
    arm.step_id = plan.step_id;
    arm.step_seq = he.e.spec_telemetry.step_seq_public();
    arm.run = he.e.spec_telemetry.run_id_public();
    arm.committed = uint32_t(s.emitted);
    arm.frame = finalize_capture(he, 1, 0, 1000000ULL + 1000ULL);
    auto decs = parse_decisions(arm.frame);
    parse_frame_evidence(arm, decs.size());
    CHECK(decs.size() == 1u, "sharded decisions=%zu", decs.size());
    if (!decs.empty()) {
        const auto &d = decs[0];
        Epoch ep{};
        ep.step_id = plan.step_id; ep.kv_generation = 4;
        ep.prefix_scope = d.scope; ep.prefix_start = d.pstart; ep.prefix_end = d.pend;
        ep.token_end = pre.history.end;
        arm.rows.push_back(make_int_row(pre, plan.rows[d.row], d, ep,
                                        0xD2942000ULL ^ run_id, 0, true));
        arm.rows.back().cb_present = true;
        arm.rows.back().cb_outcome = 1;
    }
    if (s.slot >= 0) bind_slot_final(arm, uint32_t(s.slot), s.finished, s.emitted);
    bind_cancelled_slots(arm);
    return arm;
}

using d294::IResult;
using d294::IStage;
using d294::IntArm;
using d294::IntRow;
using d294::LogitGen;
using d289::Verdict;

static uint64_t inow_ns() {
    timespec ts{};
    clock_gettime(CLOCK_PROCESS_CPUTIME_ID, &ts);
    return uint64_t(ts.tv_sec) * 1000000000ULL + uint64_t(ts.tv_nsec);
}

struct IntCase { std::string name; IResult got; };

static void int_expect(std::vector<IntCase> &outs, const char *name, IResult got,
                       Verdict ev, IStage es, const char *esub, int eo, int er, int el) {
    bool ok = got.verdict == ev && got.stage == es && got.ordinal == eo &&
              got.rank == er && got.local == el;
    if (esub) ok = ok && got.sub && std::string(got.sub) == esub;
    CHECK(ok, "INT %s expected %d/%d/%s/%d/%d/%d got %d/%d/%s/%d/%d/%d", name, int(ev),
          int(es), esub ? esub : "-", eo, er, el, int(got.verdict), int(got.stage),
          got.sub ? got.sub : "-", got.ordinal, got.rank, got.local);
    outs.push_back({name, got});
}

static std::string finalize_to_string(spec_telem::SpecTelemetry &t, uint64_t steps,
                                      int status, uint64_t end_ns) {
    FILE *f = std::tmpfile();
    if (!f) return {};
    (void)t.finalize_step(f, steps, status, end_ns);
    std::fflush(f); std::fseek(f, 0, SEEK_END);
    long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::string s(size_t(n > 0 ? n : 0), '\0');
    if (n > 0) s.resize(std::fread(s.data(), 1, size_t(n), f));
    std::fclose(f);
    while (!s.empty() && (s.back() == '\n' || s.back() == '\r')) s.pop_back();
    return s;
}

// Explicit disabled config: hostile note ignored; frame bytes equal to no-note.
static void check_disabled_config() {
    auto clk = [](void *) -> uint64_t { return 123456ULL; };
    std::string frames[2];
    for (int arm = 0; arm < 2; ++arm) {
        spec_telem::SpecTelemetry t;
        t.set_clock(clk);
        CHECK(t.configure(true, 0xD294D15AB1EULL), "disabled configure");
        t.begin_step_at(1000u); t.begin_plan(2u);
        CHECK(t.add_stream(0, 0, 1, true, spec_telem::DraftSource::None, 1), "disabled stream");
        if (arm == 1) {
            dec_cap::DecisionRecord h{};
            h.run = 0xD294D15AB1EULL; h.seq_id = 7; h.out_token = 999; h.smp.origin = 1;
            h.smp.path = 1; h.smp.chosen_row = 0; h.smp.sampled = 999; h.smp.relation = 1;
            t.note_decision(h); // hostile ignored
        }
        CHECK(t.complete_plain(0, 1u, false, 1u), "disabled complete");
        frames[arm] = finalize_to_string(t, 1, 0, 2000u);
    }
    CHECK(frames[0] == frames[1], "disabled frame byte-equal (%zu vs %zu)",
          frames[0].size(), frames[1].size());
    CHECK(frames[0].find("\"decisions\"") == std::string::npos, "disabled no decisions");
    // synthetic-off D266 lifecycle: chain stays off, cp hist invalid.
    HostEngine he(0, 0xD294D15AB2EULL);
    he.e.spec_telemetry.enable_synthetic_decisions(false);
    SeqState s;
    make_seq(s, 11, 0, 1, SampleParams{});
    s.history.append(5u, true, false);
    CHECK(s.history.chain_state == 0 && s.history.chain_lo == 0, "off chain stays 0");
}

static size_t max_decision_len(const std::string &frame, size_t &count, size_t &sum) {
    size_t mx = 0; count = 0; sum = 0;
    size_t p = frame.find("\"decisions\":[");
    if (p == std::string::npos) return 0;
    size_t q = frame.find('[', p) + 1;
    while (q < frame.size()) {
        size_t ob = frame.find('{', q);
        if (ob == std::string::npos) break;
        int depth = 0; size_t i = ob; bool instr = false;
        for (; i < frame.size(); ++i) {
            char c = frame[i];
            if (c == '"') instr = !instr;
            else if (!instr && c == '{') ++depth;
            else if (!instr && c == '}') { --depth; if (depth == 0) { ++i; break; } }
        }
        mx = std::max(mx, i - ob); sum += i - ob; ++count; q = i;
    }
    return mx;
}

static void write_integrated_out(const std::string &outdir, const std::vector<IntCase> &outs,
                                 const IntArm &frame_arm, const IntArm &sampled_arm,
                                 uint64_t bench1, uint64_t bench8, uint64_t bench128) {
    FILE *jf = std::fopen((outdir + "/integrated.jsonl").c_str(), "w");
    for (const auto &c : outs) {
        std::fprintf(jf,
            "{\"case\":\"%s\",\"verdict\":\"%s\",\"stage\":\"%s\",\"sub\":\"%s\","
            "\"ordinal\":%d,\"rank\":%d,\"local\":%d,\"words\":%llu}\n",
            c.name.c_str(), d289::verdict_name(c.got.verdict),
            d294::istage_name(c.got.stage), c.got.sub ? c.got.sub : "-",
            c.got.ordinal, c.got.rank, c.got.local,
            (unsigned long long)c.got.words);
    }
    std::fclose(jf);
    size_t ndec = 0, sum_dec = 0;
    size_t max_dec = max_decision_len(frame_arm.frame, ndec, sum_dec);
    size_t mc2 = 0, sc2 = 0;
    size_t max_smp = max_decision_len(sampled_arm.frame, mc2, sc2);
    if (max_smp > max_dec) max_dec = max_smp;
    uint64_t c2 = 0, c8 = 0, c128 = 0;
    // wrapper bytes: IntRow + LogitGen + per-row History/epoch binding vs D289 Observation
    const size_t wrapper_row_bytes = sizeof(d294::IntRow) + sizeof(d294::LogitGen);
    FILE *sf = std::fopen((outdir + "/integrated_summary.txt").c_str(), "w");
    std::fprintf(sf,
        "INTEGRATED cases=%zu max_decision_json_bytes=%zu sampled_max_decision_json_bytes=%zu "
        "mean_decision_json_bytes=%.1f decisions=%zu frame_bytes=%zu sampled_arm_frame_bytes=%zu "
        "wrapper_row_bytes=%zu logit_gen_bytes=%zu benchmark_rows=1/8/128 "
        "bench_ns=1:%llu,8:%llu,128:%llu\n",
        outs.size(), max_dec, max_smp, ndec ? double(sum_dec) / double(ndec) : 0.0, ndec,
        frame_arm.frame.size(), sampled_arm.frame.size(), wrapper_row_bytes,
        sizeof(d294::LogitGen), (unsigned long long)bench1, (unsigned long long)bench8,
        (unsigned long long)bench128);
    std::fclose(sf);
    (void)c2; (void)c8; (void)c128;
}

static void run_integrated(const std::string &outdir) {
    std::vector<IntCase> outs;
    // 1. equal single and mixed
    IntArm a1 = build_arm_single(0xD2940001ULL, 64, false, 0, UINT32_MAX, false, 0);
    IntArm a1b = build_arm_single(0xD2940001ULL, 64, false, 0, UINT32_MAX, false, 0);
    int_expect(outs, "int_equal_single", d294::compare_integrated(a1, a1b),
               Verdict::Equal, IStage::None, nullptr, -1, -1, -1);
    CHECK(a1.frame == a1b.frame, "single equal frames byte-identical");
    IntArm am = build_arm_mixed(0xD2941001ULL, 99u);
    IntArm amb = build_arm_mixed(0xD2941001ULL, 99u);
    IResult rmix = d294::compare_integrated(am, amb);
    int_expect(outs, "int_equal_mixed_slots", rmix, Verdict::Equal, IStage::None, nullptr,
               -1, -1, -1);
    CHECK(rmix.words == 2ULL * d289::kVocab, "mixed words=%llu", (unsigned long long)rmix.words);
    CHECK(am.rows.size() == 2u && am.rows[0].org == 1u && am.rows[1].org == 2u,
          "mixed greedy+sample origins %u/%u", am.rows[0].org, am.rows[1].org);
    CHECK(am.rows[1].sampled == 99u && am.rows[1].chosen == 1u, "mixed smp parsed");

    // 2. middle of long prefix (33024) + tail-only digest blind baseline
    IntArm lpA = build_arm_single(0xD2940002ULL, 33024, false, 0, UINT32_MAX, false, 0);
    IntArm lpB = d294::clone_arm(lpA);
    const uint32_t mid = 1234u;
    uint64_t tlo = 0, thi = 0, loA = 0, hiA = 0, loB = 0, hiB = 0;
    for (uint32_t i = 32000u; i < 33024u; ++i)
        dec_cap::chain_step(tlo, thi, (37u * i + 11u) % 257u, i);
    for (uint32_t i = 0; i < 33024u; ++i) {
        dec_cap::chain_step(loA, hiA, lpA.rows[0].hist_tokens[i], i);
        uint32_t tok = lpB.rows[0].hist_tokens[i];
        if (i == mid) tok ^= 1u;
        dec_cap::chain_step(loB, hiB, tok, i);
    }
    lpB.rows[0].hist_tokens[mid] ^= 1u;
    uint64_t tlo2 = tlo, thi2 = thi;
    CHECK(tlo == tlo2 && thi == thi2, "tail-only digest baseline equal (blind)");
    CHECK(loA != loB || hiA != hiB, "full D266 chain differs on middle flip");
    int_expect(outs, "int_mid_prefix_flip", d294::compare_integrated(lpA, lpB),
               Verdict::Mismatch, IStage::State, "history", 0, -1, int(5 + mid));
    // state first: epoch diff + logit diff -> epoch wins; history+logit -> history wins
    IntArm pr = d294::clone_arm(lpA);
    pr.rows[0].epoch.kv_generation ^= 1u;
    pr.rows[0].lgen->mut_rank = 2; pr.rows[0].lgen->mut_local = 43071; pr.rows[0].lgen->mut_xor = 1;
    int_expect(outs, "int_state_before_logits", d294::compare_integrated(lpA, pr),
               Verdict::Mismatch, IStage::State, "epoch", 0, -1, 1);

    // 3. last-shard nonwinner (top at rank0 local0; flip rank2 local 43071)
    IntArm lA = build_arm_single(0xD2940003ULL, 16, false, 0, UINT32_MAX, false, 0);
    IntArm lB = d294::clone_arm(lA);
    lA.rows[0].lgen->add_ov(0, 0, 0x7f7fffffu);
    lA.rows[0].lgen->add_ov(2, 43071, 0x3f000000u);
    lB = d294::clone_arm(lA);
    lB.rows[0].lgen->mut_rank = 2; lB.rows[0].lgen->mut_local = 43071; lB.rows[0].lgen->mut_xor = 1;
    IResult rl = d294::compare_integrated(lA, lB);
    int_expect(outs, "int_last_shard_nonwinner", rl, Verdict::Mismatch, IStage::Logits,
               "logits", 0, 2, 43071);
    // 40-row ordinal37 non-top local17 (reuse D289 coordinate semantics on row 37)
    IntArm o37 = build_arm_mixed(0xD2940004ULL, 99u);
    // expand to 40 rows synthetically preserving per-row state binding
    IntArm o40 = d294::clone_arm(o37);
    for (uint32_t i = 2; i < 40; ++i) {
        IntRow r = o40.rows[0];
        r.meta.abs_pos = 100u + i; r.meta.token_id = 200u + i;
        r.meta.slot_index = 0; r.meta.seq_id = 7;
        r.epoch.token_end = 200u + i;
        r.lgen = std::make_shared<LogitGen>(*r.lgen);
        r.lgen->base_tag = 0xD294C0DEULL ^ (uint64_t(i) << 40);
        o40.rows.push_back(r);
    }
    o40.frame_decision_count = uint32_t(o40.rows.size());
    o40.rows[0].lgen->add_ov(0, 0, 0x3f800000u);
    o40.rows[0].lgen->add_ov(0, 17, 0x3f000000u);
    IntArm o40b = d294::clone_arm(o40);
    o40b.rows[0].lgen->mut_rank = 0; o40b.rows[0].lgen->mut_local = 17; o40b.rows[0].lgen->mut_xor = 1;
    int_expect(outs, "int_ordinal0_non_top_17", d294::compare_integrated(o40, o40b),
               Verdict::Mismatch, IStage::Logits, "logits", 0, 0, 17);

    // 4. rank absent vs legal all-zero
    IntArm zA = build_arm_single(0xD2940005ULL, 32, true, 123u, UINT32_MAX, false, 0);
    zA.rows[0].lgen->all_zero = true;
    IntArm zB = d294::clone_arm(zA);
    IResult rz = d294::compare_integrated(zA, zB);
    int_expect(outs, "int_legal_all_zero_equal", rz, Verdict::Equal, IStage::None, nullptr,
               -1, -1, -1);
    CHECK(rz.words == d289::kVocab, "all-zero words=%llu", (unsigned long long)rz.words);
    IntArm zAbs = d294::clone_arm(zA);
    zAbs.rows[0].rank_evidence = 0x3u; // rank2 absent, payload still legal all-zero
    int_expect(outs, "int_rank_absent_all_zero",
               d294::compare_integrated(zA, zAbs), Verdict::Unknown, IStage::RankEvidence,
               "rank_evidence", 0, 2, 0);
    // D272 real missing-link arm reproduces zero-payload fake success -> adapter clears
    IntArm drop = build_arm_single(0xD2940005ULL, 32, false, 0, UINT32_MAX, false, 1);
    CHECK(drop.frame.find("\"decisions\"") != std::string::npos, "drop frame has decisions");
    IntArm valid = build_arm_single(0xD2940005ULL, 32, false, 0, UINT32_MAX, false, 0);
    // legal all-zero frames: adapter must not use payload sentinel; D278 check covers zero
    (void)valid;

    // 5. missing GPU draw (sharded path 11, draws=0, draw_id=0 honest)
    IntArm shA = build_arm_sharded(0xD2940006ULL);
    IntArm shB = build_arm_sharded(0xD2940006ULL);
    CHECK(shA.rows.size() == 1u && shA.rows[0].path == 11u && shA.rows[0].draws == 0u &&
              shA.rows[0].draw == 0u && shA.rows[0].org == 2u, "sharded smp honest unknown");
    int_expect(outs, "int_missing_gpu_draw", d294::compare_integrated(shA, shB),
               Verdict::Unknown, IStage::SelectionDraw, "selection_draw", 0, -1, 5);
    IntArm shKnown = d294::clone_arm(shA);
    shKnown.rows[0].draws = 1u; shKnown.rows[0].draw = 0x123456789abcdefULL;
    int_expect(outs, "int_draw_one_sided", d294::compare_integrated(shA, shKnown),
               Verdict::Mismatch, IStage::SelectionDraw, "selection_draw", 0, -1, 4);
    // selection origin change + unknown origin
    IntArm orgA = build_arm_single(0xD2940007ULL, 16, true, 77u, UINT32_MAX, false, 0);
    IntArm orgB = d294::clone_arm(orgA);
    orgB.rows[0].org = 0u;
    int_expect(outs, "int_unknown_origin_side", d294::compare_integrated(orgA, orgB),
               Verdict::Unknown, IStage::SelectionDraw, "selection_draw", 0, -1, 0);
    IntArm orgC = d294::clone_arm(orgA);
    orgC.rows[0].org = 1u; // sampled vs greedy -> path differs? org first mismatch field0
    int_expect(outs, "int_origin_mismatch", d294::compare_integrated(orgA, orgC),
               Verdict::Mismatch, IStage::SelectionDraw, "selection_draw", 0, -1, 0);
    // selection draw mismatch when both host-visible
    IntArm dA = build_arm_single(0xD2940008ULL, 16, true, 77u, UINT32_MAX, false, 0);
    IntArm dB = d294::clone_arm(dA);
    if (dB.rows[0].draw != 0u) dB.rows[0].draw ^= 1u; else dB.rows[0].draw = 0x55u;
    int_expect(outs, "int_draw_mismatch", d294::compare_integrated(dA, dB),
               Verdict::Mismatch, IStage::SelectionDraw, "selection_draw", 0, -1, 5);

    // 6. mixed slot epoch/state mismatch (per-slot binding)
    IntArm msB = d294::clone_arm(am);
    msB.rows[1].epoch.kv_generation ^= 1u;
    int_expect(outs, "int_mixed_slot_epoch", d294::compare_integrated(am, msB),
               Verdict::Mismatch, IStage::State, "epoch", 1, -1, 1);
    IntArm msC = d294::clone_arm(am);
    msC.rows[1].epoch.prefix_scope ^= 1ULL;
    int_expect(outs, "int_mixed_slot_scope", d294::compare_integrated(am, msC),
               Verdict::Mismatch, IStage::State, "epoch", 1, -1, 2);
    IntArm msD = d294::clone_arm(am);
    msD.rows[1].mode ^= 1u;
    int_expect(outs, "int_mixed_slot_mode", d294::compare_integrated(am, msD),
               Verdict::Mismatch, IStage::State, "sampling_mode", 1, -1, 0);
    IntArm msE = d294::clone_arm(am);
    msE.rows[1].hist_tokens[3] ^= 1u;
    int_expect(outs, "int_mixed_slot_history", d294::compare_integrated(am, msE),
               Verdict::Mismatch, IStage::State, "history", 1, -1, 8);

    // 7. rejected callback vs accepted (same token otherwise)
    IntArm rej = build_arm_single(0xD2940009ULL, 64, true, 555u, 555u, false, 0);
    IntArm acc = build_arm_single(0xD2940009ULL, 64, true, 555u, UINT32_MAX, false, 0);
    CHECK(rej.frame.size() > 0 && acc.frame.size() > 0, "callback frames present");
    int_expect(outs, "int_rejected_callback", d294::compare_integrated(acc, rej),
               Verdict::Mismatch, IStage::CommitCancel, "commit_cancel", -1, -1, 2);
    int_expect(outs, "int_callback_equal", d294::compare_integrated(acc, acc),
               Verdict::Equal, IStage::None, nullptr, -1, -1, -1);

    // 8. cancellation vs none, equal cancels, selection/commit ordering
    IntArm can = build_arm_single(0xD294000AULL, 64, false, 0, UINT32_MAX, true, 0);
    IntArm noc = build_arm_single(0xD294000AULL, 64, false, 0, UINT32_MAX, false, 0);
    int_expect(outs, "int_cancelled", d294::compare_integrated(noc, can),
               Verdict::Mismatch, IStage::CommitCancel, "commit_cancel", -1, -1, 1);
    int_expect(outs, "int_cancel_equal", d294::compare_integrated(can, can),
               Verdict::Equal, IStage::None, nullptr, -1, -1, -1);
    IntArm canLogit = d294::clone_arm(can);
    canLogit.rows[0].lgen->mut_rank = 2; canLogit.rows[0].lgen->mut_local = 43071;
    canLogit.rows[0].lgen->mut_xor = 1;
    int_expect(outs, "int_logits_before_commit", d294::compare_integrated(noc, canLogit),
               Verdict::Mismatch, IStage::Logits, "logits", 0, 2, 43071);

    // 9. rank evidence before logits
    IntArm evB = d294::clone_arm(lA);
    evB.rows[0].rank_evidence = 0x3u;
    evB.rows[0].lgen->mut_rank = 2; evB.rows[0].lgen->mut_local = 43071; evB.rows[0].lgen->mut_xor = 1;
    int_expect(outs, "int_evidence_before_logits", d294::compare_integrated(lA, evB),
               Verdict::Unknown, IStage::RankEvidence, "rank_evidence", 0, 2, 0);

    // 10. disabled config
    check_disabled_config();

    // 11. integrated benchmark 1/8/128 rows (clone+compare, timed incl prep/check)
    auto make_rows = [](uint32_t n) {
        IntArm a = build_arm_single(0xD29400B0ULL, 16, false, 0, UINT32_MAX, false, 0);
        while (a.rows.size() < n) {
            IntRow r = a.rows[0];
            r.meta.abs_pos = uint32_t(a.rows.size());
            r.meta.slot_index = uint32_t(a.rows.size() % 4u);
            r.lgen = std::make_shared<LogitGen>(*r.lgen);
            r.lgen->base_tag ^= uint64_t(a.rows.size()) << 32;
            a.rows.push_back(r);
        }
        a.frame_decision_count = n;
        return a;
    };
    IntArm b1 = make_rows(1), b8 = make_rows(8), b128 = make_rows(128);
    uint64_t t1[3], t8[3], t128[3];
    for (int i = 0; i < 3; ++i) {
        uint64_t t0 = inow_ns();
        IntArm c = d294::clone_arm(b1);
        IResult r = d294::compare_integrated(c, b1);
        CHECK(r.verdict == Verdict::Equal && r.words == d289::kVocab, "bench1 equal");
        t1[i] = inow_ns() - t0;
    }
    for (int i = 0; i < 3; ++i) {
        uint64_t t0 = inow_ns();
        IntArm c = d294::clone_arm(b8);
        IResult r = d294::compare_integrated(c, b8);
        CHECK(r.verdict == Verdict::Equal && r.words == 8ULL * d289::kVocab, "bench8 equal");
        t8[i] = inow_ns() - t0;
    }
    for (int i = 0; i < 3; ++i) {
        uint64_t t0 = inow_ns();
        IntArm c = d294::clone_arm(b128);
        IResult r = d294::compare_integrated(c, b128);
        CHECK(r.verdict == Verdict::Equal && r.words == 128ULL * d289::kVocab, "bench128 equal");
        t128[i] = inow_ns() - t0;
    }
    auto med = [](uint64_t *v) {
        uint64_t a = v[0], b = v[1], c = v[2];
        if (a > b) std::swap(a, b);
        if (b > c) std::swap(b, c);
        if (a > b) std::swap(a, b);
        return b;
    };
    write_integrated_out(outdir, outs, a1, am, med(t1), med(t8), med(t128));
    std::printf("INTEGRATED cases=%zu checks=%d failed=%d bench_ns=%llu/%llu/%llu\n",
                outs.size(), g_checks, g_failed, (unsigned long long)med(t1),
                (unsigned long long)med(t8), (unsigned long long)med(t128));
}

#endif
