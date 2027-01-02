// mb2.cpp - one-miss / seven-success scheduler comparison on the pinned y10 candidate.
//
// Build and run (one core, one job, no cargo, no HIP, no service):
//   see run.sh in this directory.
//
// What is real here: plan_drafts, allocate_drafts, pack_drafts, propose_batch,
// batch_draft_counts, the slot/row plan builder, resolve_drafts,
// dspine2_update_greedy_active, dspine2_stream_min_cum_prob, spec_verify_plan,
// greedy_commit_count, spec_valid_rows and SeqState::draft_cap/observe/backed_off
// are the unchanged production functions, extracted by line range from
// cycle/pinned/y10/candidate (see extract.py) and compiled against the real
// runtime_internal.hpp. Nothing in any input is edited.
//
// What is a boundary stub: the DSpine2 drafter body (re-hosted exactly as the
// quotas lane re-hosted it, with synthetic draft tokens and synthetic step
// probabilities), the target picks (injected, greedy only) and the KV rollback
// after a rejection. No model, no weights, no device, no network, no clock.
//
// Counts only. No service time is modeled and no speed is claimed.
#include "runtime_internal.hpp"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <string>
#include <vector>

#define REQUIRE(c) do { if (!(c)) { std::fprintf(stderr, "check %d: %s\n", __LINE__, #c); std::abort(); } } while(0)

namespace hmrt {
#define run_drafts run_fixture_drafts

struct Packet {
    unsigned slots = 0, max_k = 0;
    uint32_t rows = 0, live_rows = 0;
    bool live_trim = false;
    size_t old_bytes = 0, bytes = 0;
    uint32_t draft_len[kDspine2Slots]{};
    uint32_t active = 0, global_room = 0, hybrid_reserved = 0;
    double threshold = 0.0;
};

struct Fixture {
    struct { unsigned rank = 0; } cfg;
    struct { bool dfly = false, dspine2 = true; } w;
    bool adaptive = true;
    uint64_t spec_q_slab_mask = 0;
    std::vector<SeqState *> slot_seq;
    Packet packet;
    // Draft-stage injection: a synthetic step probability for one slot at depth 0.
    double inject_prob[kMaxSeqSlots]{};
    bool inject_set[kMaxSeqSlots]{};
    #include "types.inc"
};

using FixtureRunner = hm_engine_status_t(Fixture &, const DraftBatch &, uint64_t);
FixtureRunner run_drafts;
hm_engine_status_t run_drafts_budgeted(Fixture &, const DraftBatch &, uint64_t, Dspine2DraftBudget &);
hm_engine_status_t dspine2_draft_batch(Fixture &, const Dspine2Batch &, bool, uint64_t, uint32_t,
                                       Dspine2DraftBudget *);

SeqState *seq_lookup(Fixture &e, uint32_t id, bool create) {
    REQUIRE(!create && id && id <= e.slot_seq.size());
    return e.slot_seq[id - 1];
}
bool apply_external_seed(Fixture &, SeqState &, unsigned) { return false; }
hm_engine_status_t run_drafts(Fixture &, const DraftBatch &, uint64_t) { std::abort(); }

#include "logic.inc"

size_t packet_length(uint32_t rows, uint32_t k) {
    #include "length.inc"
    return per_rank_bytes;
}

// Boundary stub for the DSpine2 drafter. The row/packet arithmetic, the stopping
// rule and the threshold scaling are the production ones; only the tokens and
// the step probabilities are synthetic.
hm_engine_status_t dspine2_draft_batch(Fixture &e, const Dspine2Batch &batch, bool greedy,
                                       uint64_t step, uint32_t active,
                                       Dspine2DraftBudget *budget) {
    REQUIRE(greedy && step && budget);
    #include "payload.inc"
    e.packet.slots = bs;
    e.packet.max_k = max_count;
    e.packet.rows = rows;
    e.packet.live_rows = live_rows;
    e.packet.live_trim = live_trim;
    e.packet.old_bytes = packet_length(rows, k_cand);
    e.packet.bytes = packet_length(live_rows, k_cand);
    e.packet.threshold = dspine2_stream_min_cum_prob(e.dspine2_min_cum_prob, active);
    e.packet.active = active;
    e.packet.global_room = budget->global_room;
    e.packet.hybrid_reserved = budget->hybrid_reserved;
    uint32_t mask = (1u << bs) - 1u;
    double prob[kDspine2Slots]{}, cum[kDspine2Slots]{};
    std::fill_n(prob, bs, 1.0);
    std::fill_n(cum, bs, 1.0);
    for (unsigned j = 0; j < max_count; ++j) {
        for (unsigned b = 0; b < bs; ++b) {
            if (!(mask & (1u << b))) continue;
            auto &seq = *e.slot_seq[batch.slots[b].slot];
            seq.pending_drafts[j] = 1000u + unsigned(step) * 16u + j + b * 4096u;
            seq.pending_q_deterministic = true;
            seq.pending_draft_count = j + 1u;
        }
        for (unsigned b = 0; b < bs; ++b) {
            const unsigned slot = batch.slots[b].slot;
            prob[b] = (j == 0u && slot < kMaxSeqSlots && e.inject_set[slot]) ? e.inject_prob[slot] : 1.0;
        }
        dspine2_update_greedy_active(bs, batch, j, prob, e.packet.threshold, cum, mask);
    }
    REQUIRE(mask == 0u);
    for (unsigned b = 0; b < bs; ++b)
        e.packet.draft_len[batch.slots[b].slot] = e.slot_seq[batch.slots[b].slot]->pending_draft_count;
    return HM_ENGINE_OK;
}

// Production plan builder, with the cancel slot skipped exactly where forward.cpp
// skips it (kind == 3 never produces rows).
hm_engine_status_t make_plan(Fixture &e, const hm_step_batch_t &batch, StepPlan &plan) {
    bool batch_verify = false;
    uint32_t counts[HM_STEP_MAX_SLOTS]{};
    auto st = batch_draft_counts(e, batch, counts, batch_verify);
    if (st != HM_ENGINE_OK) return st;
    plan = {};
    plan.step_id = batch.step_id + 1;
    for (unsigned si = 0; si < batch.n_slots; ++si) {
        const auto &slot = batch.slots[si];
        if (slot.kind == 3) continue;
        auto *s = seq_lookup(e, slot.seq_id, false);
        unsigned start_pos = s->processed, slot_index = unsigned(plan.slots.size());
        SlotMeta meta{};
        meta.seq_id = slot.seq_id;
        meta.sp = s->sp;
        meta.flags = 1;
        meta.pos = start_pos;
        meta.token_count = 1;
        const auto *tokens = batch.inline_tokens;
        #include "slotplan.inc"
        } else {
            plan.rows.push_back({s->seq_id, s->processed, tokens[slot.token_offset], 0u, slot_index,
                                 UINT32_MAX, 3u});
        }
    }
    return HM_ENGINE_OK;
}

// ---------------------------------------------------------------------------------
// Scenario machinery
// ---------------------------------------------------------------------------------

constexpr unsigned kStreams = 8;
constexpr uint32_t kContext = 409600;      // primary history per session
constexpr uint32_t kHeadroom = 8192;       // generation headroom (max_tokens)
constexpr unsigned kBaseSteps = 12;

enum PatternKind { ALL_HIT, ALL_MISS, ALT_DEPTH, ONE_MISS, ONE_MISS_ALT };

struct Pattern {
    PatternKind kind = ALL_HIT;
    int miss_stream = -1;
    int miss_step = -1;
    // The injected first-position miss exists only at the named step and only for
    // the named stream; every other position and step follows the depth pattern.
    bool hit(int stream, unsigned step, unsigned j) const {
        const bool at_miss = (miss_stream >= 0 && int(step) == miss_step &&
                              stream == miss_stream && j == 0u);
        switch (kind) {
        case ALL_HIT: return true;
        case ALL_MISS: return false;
        case ALT_DEPTH: return (j % 2u) == 0u;
        case ONE_MISS: return !at_miss;
        case ONE_MISS_ALT: return (j % 2u) == 0u && !at_miss;
        }
        return true;
    }
};

struct Scenario {
    std::string name;
    int miss_step = 5;
    int miss_stream = 0;
    PatternKind pattern = ONE_MISS;
    bool draft_stop = false;      // inject the miss at the draft stage instead
    int cancel_stream = -1;
    int cancel_step = -1;
    bool staggered = false;
    uint32_t suffix_limit = 0;
    uint32_t max_active = 8;
    uint32_t multi_k = 2;
    float threshold = 0.30f;
};

struct Cohort {
    std::vector<SeqState> seqs;
    std::vector<uint32_t> anchor;
    std::vector<int> arrive;
    std::vector<bool> cancelled;
    Fixture e;
    uint64_t step_id = 0;
    int draft_stop_stream = -1;
    bool draft_stop_now = false;
    bool hide_now = false;   // negative control: hide the failing stream from here on

    void rebind() {
        e.slot_seq.clear();
        for (auto &s : seqs) e.slot_seq.push_back(&s);
    }
    bool eligible(int i, unsigned base_index) const {
        return !cancelled[i] && base_index >= unsigned(arrive[i]);
    }
};

Cohort make_pristine() {
    Cohort c;
    c.seqs.resize(kStreams);
    c.anchor.assign(kStreams, 0u);
    c.arrive.assign(kStreams, 0);
    c.cancelled.assign(kStreams, false);
    for (unsigned i = 0; i < kStreams; ++i) {
        auto &s = c.seqs[i];
        s.slot = int(i);
        s.seq_id = i + 1u;
        s.active = true;
        s.sp.flags = 1u;
        s.sp.temperature = 0.f;      // greedy only: exact integer commit arithmetic
        s.sp.max_tokens = kHeadroom;
        s.processed = kContext;
        s.emitted = 1;
        for (uint32_t t = 0; t < s.processed; ++t)
            s.history.append(50000u + (t + i * 97u) % 70000u, true);
        c.anchor[i] = 60000u + i;
        s.history.append(c.anchor[i], true);
    }
    c.rebind();
    return c;
}

struct Member { int stream; uint8_t kind; };

struct SlotRec {
    int stream = -1;
    uint8_t kind = 0;
    uint32_t rows = 0;        // verify rows this slot occupied
    uint32_t offered = 0;     // drafts the plan verified
    uint32_t accepted = 0;    // drafts the target accepted
    uint32_t rejected = 0;    // drafts the target rejected
    uint32_t committed = 0;   // committed target tokens (accepted + correction/bonus)
    uint32_t draft_len = 0;   // drafts the drafter actually produced
    uint32_t draft_rows = 0;  // drafter rows charged to this slot
};

struct StepRec {
    bool repair = false;
    int base_index = -1;
    unsigned n_slots = 0, active = 0;
    std::vector<SlotRec> slots;
    size_t packet_old = 0, packet_bytes = 0;
    unsigned packet_slots = 0, packet_max_k = 0;
    uint32_t packet_rows = 0, packet_live_rows = 0;
    bool live_trim = false;
    double threshold = 0.0;
    // resolve_drafts plan repair: rows before/after and slots whose width changed.
    uint32_t plan_rows_pre = 0, plan_rows_post = 0, slots_resized = 0;
};

void run_step(Cohort &c, const std::vector<Member> &members, const Pattern &pat,
              unsigned base_index, bool repair, StepRec &rec) {
    Fixture &e = c.e;
    e.packet = {};
    for (unsigned i = 0; i < kMaxSeqSlots; ++i) e.inject_set[i] = false;
    if (c.draft_stop_now && c.draft_stop_stream >= 0) {
        e.inject_set[c.draft_stop_stream] = true;
        e.inject_prob[c.draft_stop_stream] = 0.01;   // below any threshold this lane uses
    }
    hm_step_batch_t batch{};
    batch.step_id = ++c.step_id;
    batch.n_slots = unsigned(members.size());
    batch.n_inline_tokens = batch.n_slots;
    std::vector<DraftRequest> requests;
    unsigned active = 0;
    for (unsigned i = 0; i < members.size(); ++i) {
        auto &s = c.seqs[members[i].stream];
        auto &slot = batch.slots[i];
        slot.seq_id = s.seq_id;
        slot.pos = s.processed;
        slot.token_offset = uint16_t(i);
        slot.token_count = 1;
        slot.kind = members[i].kind;
        slot.flags = 1;
        slot.kv_page_cur = UINT32_MAX;
        for (auto &p : slot.new_pages) p = UINT32_MAX;
        batch.inline_tokens[i] = c.anchor[members[i].stream];
        if (members[i].kind == 0) {
            requests.push_back({&s, c.anchor[members[i].stream]});
            ++active;
        }
    }
    // Production calls propose_batch with the number of streams in the step being
    // planned (forward.cpp: next_active = decodes + prefill_ready).
    auto st = propose_batch(e, requests, active, batch.step_id);
    REQUIRE(st == HM_ENGINE_OK);
    StepPlan plan;
    st = make_plan(e, batch, plan);
    REQUIRE(st == HM_ENGINE_OK);
    rec.plan_rows_pre = uint32_t(plan.rows.size());
    std::vector<uint32_t> pre_counts;
    for (const auto &sl : plan.slots) pre_counts.push_back(sl.token_count);
    st = resolve_drafts(e, plan, run_drafts);
    REQUIRE(st == HM_ENGINE_OK);
    rec.plan_rows_post = uint32_t(plan.rows.size());
    for (unsigned i = 0; i < plan.slots.size() && i < pre_counts.size(); ++i)
        if (plan.slots[i].token_count != pre_counts[i]) ++rec.slots_resized;

    rec.repair = repair;
    rec.base_index = int(base_index);
    rec.n_slots = unsigned(members.size());
    rec.active = active;
    rec.slots.clear();
    rec.packet_old = e.packet.old_bytes;
    rec.packet_bytes = e.packet.bytes;
    rec.packet_slots = e.packet.slots;
    rec.packet_max_k = e.packet.max_k;
    rec.packet_rows = e.packet.rows;
    rec.packet_live_rows = e.packet.live_rows;
    rec.live_trim = e.packet.live_trim;
    rec.threshold = e.packet.threshold;

    unsigned plan_i = 0;
    for (unsigned i = 0; i < members.size(); ++i) {
        SlotRec sr;
        sr.stream = members[i].stream;
        sr.kind = members[i].kind;
        if (members[i].kind == 3) {
            // Production: forward.cpp seq_reset()s a cancelled slot and emits no row.
            c.cancelled[members[i].stream] = true;
            rec.slots.push_back(sr);
            continue;
        }
        REQUIRE(plan_i < plan.slots.size());
        auto &slot = plan.slots[plan_i];
        auto &s = c.seqs[members[i].stream];
        REQUIRE(slot.seq_id == s.seq_id);
        const uint32_t rows = slot.token_count;
        REQUIRE(rows >= 1u && rows <= kSpecMaxRows);
        uint32_t targets[kSpecMaxRows]{};
        // A repair step is a new step: the injected one-shot miss does not re-fire.
        const unsigned pat_step = repair ? UINT32_MAX : base_index;
        for (uint32_t j = 0; j + 1u < rows; ++j)
            targets[j] = pat.hit(members[i].stream, pat_step, j) ? s.pending_drafts[j]
                                                                 : (40000u + j);
        targets[rows - 1u] = 50000u + base_index;   // bonus row: never compared
        const uint32_t rem = s.sp.max_tokens > s.emitted ? s.sp.max_tokens - s.emitted : 0u;
        const uint32_t n = spec_valid_rows(
            rows, greedy_commit_count(targets, s.pending_drafts, rows, rem, s.sp.eos_token_id));
        REQUIRE(n >= 1u && n <= rows);
        sr.rows = rows;
        sr.offered = rows - 1u;
        sr.accepted = n - 1u;
        sr.rejected = rows - n;
        sr.committed = n;
        // Charge drafter rows only to slots the drafter actually drafted for.
        sr.draft_len = e.packet.draft_len[s.slot];
        sr.draft_rows = sr.draft_len ? (e.packet.live_trim ? e.packet.max_k : kDspine2Rows) : 0u;
        for (uint32_t k = 0; k < n; ++k) s.history.append(targets[k], e.suffix_limit != 0);
        s.observe(rows, n);
        s.processed += n;
        s.emitted += n;
        s.pending_draft_count = 0;
        s.pending_q_deterministic = false;
        c.anchor[members[i].stream] = targets[n - 1u];
        rec.slots.push_back(sr);
        ++plan_i;
    }
    REQUIRE(plan_i == plan.slots.size());
}

enum Arm { NO_RETRY, SYNC_REPAIR, ISOLATED_REPAIR };
const char *arm_name(Arm a) {
    return a == NO_RETRY ? "no-retry" : (a == SYNC_REPAIR ? "sync-repair" : "isolated-repair");
}

struct ArmResult {
    std::vector<StepRec> log;
    // Counters maintained by the arm itself (a hidden stream is not counted here).
    std::vector<uint32_t> steps_in, rows, committed, stalls, offered, accepted, rejected, draft_rows;
    uint64_t rep_steps = 0, rep_rows = 0, rep_tokens = 0, rep_stalls = 0;
    unsigned repair_steps = 0;
    bool hidden = false;
    int hidden_stream = -1;
};

ArmResult run_arm(const Cohort &pristine, const Scenario &sc, Arm arm, bool hide_failing) {
    Cohort c = pristine;
    c.rebind();
    c.e.suffix_limit = sc.suffix_limit;
    c.e.suffix_min = 4;
    c.e.spec_max_active = sc.max_active;
    c.e.spec_multi_k = sc.multi_k;
    c.e.dspine2_min_cum_prob = sc.threshold;
    c.e.adaptive = true;
    if (sc.staggered)
        for (unsigned i = 0; i < kStreams; ++i) c.arrive[i] = int(i);

    ArmResult r;
    r.steps_in.assign(kStreams, 0u);
    r.rows.assign(kStreams, 0u);
    r.committed.assign(kStreams, 0u);
    r.stalls.assign(kStreams, 0u);
    r.offered.assign(kStreams, 0u);
    r.accepted.assign(kStreams, 0u);
    r.rejected.assign(kStreams, 0u);
    r.draft_rows.assign(kStreams, 0u);
    r.hidden = hide_failing;
    r.hidden_stream = hide_failing ? sc.miss_stream : -1;

    Pattern pat{sc.pattern, sc.miss_stream, sc.miss_step};
    auto account = [&](const StepRec &rec) {
        for (const auto &sr : rec.slots) {
            if (sr.kind == 3) continue;
            if (c.hide_now && sr.stream == r.hidden_stream) continue;   // the hidden stream
            r.steps_in[sr.stream] += 1u;
            r.rows[sr.stream] += sr.rows;
            r.committed[sr.stream] += sr.committed;
            r.offered[sr.stream] += sr.offered;
            r.accepted[sr.stream] += sr.accepted;
            r.rejected[sr.stream] += sr.rejected;
            r.draft_rows[sr.stream] += sr.draft_rows;
        }
        for (unsigned i = 0; i < kStreams; ++i) {
            if (!c.eligible(int(i), unsigned(rec.base_index))) continue;
            bool present = false;
            for (const auto &sr : rec.slots)
                if (sr.stream == int(i) && sr.kind != 3) present = true;
            if (!present && !(c.hide_now && int(i) == r.hidden_stream)) r.stalls[i] += 1u;
        }
    };

    auto compose = [&](unsigned base_index, bool repair, bool only_miss) {
        std::vector<Member> m;
        for (unsigned i = 0; i < kStreams; ++i) {
            if (!c.eligible(int(i), base_index)) continue;
            if (c.hide_now && int(i) == r.hidden_stream) continue;
            if (only_miss && int(i) != sc.miss_stream) continue;
            const bool cancel_now = !repair && sc.cancel_stream >= 0 &&
                                    int(i) == sc.cancel_stream && int(base_index) == sc.cancel_step;
            m.push_back({int(i), uint8_t(cancel_now ? 3 : 0)});
        }
        return m;
    };

    for (unsigned t = 0; t < kBaseSteps; ++t) {
        const bool miss_now = (int(t) == sc.miss_step);
        c.draft_stop_now = sc.draft_stop && miss_now;
        c.draft_stop_stream = sc.miss_stream;
        StepRec rec;
        run_step(c, compose(t, false, false), pat, t, false, rec);
        account(rec);
        r.log.push_back(rec);
        if (miss_now && arm != NO_RETRY) {
            const auto members = compose(t, true, arm == ISOLATED_REPAIR);
            if (!members.empty()) {
                StepRec rep;
                c.draft_stop_now = false;
                run_step(c, members, pat, t, true, rep);
                account(rep);
                r.log.push_back(rep);
                ++r.repair_steps;
            }
        }
        if (r.hidden && miss_now) {
            // The control hides the failing stream from every later batch and from
            // the reported aggregate, exactly as a silent drop would.
            c.hide_now = true;
        }
    }
    for (unsigned i = 0; i < kStreams; ++i) {
        if (r.hidden && int(i) == r.hidden_stream) continue;
        r.rep_steps += r.steps_in[i];
        r.rep_rows += r.rows[i];
        r.rep_tokens += r.committed[i];
        r.rep_stalls += r.stalls[i];
    }
    return r;
}

// Independent audit: recompute every per-stream total from the step log and check
// eligibility coverage. It never reads the arm's own counters except to compare.
int audit(const ArmResult &r, const Scenario &sc, std::string &why) {
    std::vector<uint32_t> rows(kStreams, 0u), tokens(kStreams, 0u), steps(kStreams, 0u);
    uint64_t log_rows = 0, log_tokens = 0, log_steps = 0;
    for (const auto &rec : r.log) {
        for (const auto &sr : rec.slots) {
            if (sr.kind == 3) continue;
            rows[sr.stream] += sr.rows;
            tokens[sr.stream] += sr.committed;
            steps[sr.stream] += 1u;
            log_rows += sr.rows;
            log_tokens += sr.committed;
            log_steps += 1u;
            if (sr.committed < 1u || sr.committed > sr.rows) {
                why = "committed outside [1,rows]";
                return 1;
            }
        }
    }
    // Every eligible stream must appear in every base step. Eligibility is derived
    // from the scenario, not from the arm, so a hidden stream cannot excuse itself.
    for (unsigned t = 0; t < kBaseSteps; ++t) {
        for (unsigned i = 0; i < kStreams; ++i) {
            if (sc.staggered && t < i) continue;
            if (int(i) == sc.cancel_stream && int(t) >= sc.cancel_step) continue;
            bool present = false;
            for (const auto &rec : r.log) {
                if (rec.repair || rec.base_index != int(t)) continue;
                for (const auto &sr : rec.slots)
                    if (sr.stream == int(i) && sr.kind != 3) present = true;
            }
            if (!present) {
                char buf[160];
                std::snprintf(buf, sizeof buf, "eligible stream %u absent from base step %u", i, t);
                why = buf;
                return 2;
            }
        }
    }
    uint64_t rep_rows = 0, rep_tokens = 0, rep_steps = 0;
    for (unsigned i = 0; i < kStreams; ++i) {
        if (r.hidden && int(i) == r.hidden_stream) continue;
        rep_rows += rows[i];
        rep_tokens += tokens[i];
        rep_steps += steps[i];
        if (r.rows[i] != rows[i] || r.committed[i] != tokens[i] || r.steps_in[i] != steps[i]) {
            why = "arm counters disagree with the step log";
            return 3;
        }
    }
    if (rep_rows != r.rep_rows || rep_tokens != r.rep_tokens || rep_steps != r.rep_steps) {
        why = "reported aggregate disagrees with the step log";
        return 4;
    }
    (void)log_rows; (void)log_tokens; (void)log_steps;
    return 0;
}

struct Summary {
    uint64_t steps = 0, rows = 0, drows = 0, tokens = 0, stalls = 0;
    // Failing (repaired) stream.
    uint32_t f_steps = 0, f_rows = 0, f_drows = 0, f_tokens = 0, f_stalls = 0;
    uint32_t f_offered = 0, f_accepted = 0;
    // Every peer, summed, plus the peer count so per-peer values are exact.
    uint64_t p_steps = 0, p_rows = 0, p_drows = 0, p_tokens = 0, p_stalls = 0;
    unsigned n_peers = 0;
    uint32_t worst_peer_tokens = UINT32_MAX;
    unsigned repair_steps = 0;
    int audit_code = 0;
    std::string audit_why;
    // Collective packet at the injected-miss step and at the repair step.
    size_t miss_pkt_old = 0, miss_pkt_new = 0, rep_pkt_old = 0, rep_pkt_new = 0;
    unsigned miss_pkt_slots = 0, rep_pkt_slots = 0, miss_pkt_maxk = 0, rep_pkt_maxk = 0;
    bool rep_pkt_trim = false, miss_pkt_trim = false;
    uint32_t max_resized = 0, resized_steps = 0, resize_rows_pre = 0, resize_rows_post = 0;
};

Summary summarize(const ArmResult &r, const Scenario &sc) {
    Summary s;
    s.repair_steps = r.repair_steps;
    for (unsigned i = 0; i < kStreams; ++i) {
        if (r.hidden && int(i) == r.hidden_stream) continue;
        s.steps += r.steps_in[i];
        s.rows += r.rows[i];
        s.drows += r.draft_rows[i];
        s.tokens += r.committed[i];
        s.stalls += r.stalls[i];
        if (int(i) == sc.miss_stream) {
            s.f_steps = r.steps_in[i];
            s.f_rows = r.rows[i];
            s.f_drows = r.draft_rows[i];
            s.f_tokens = r.committed[i];
            s.f_stalls = r.stalls[i];
            s.f_offered = r.offered[i];
            s.f_accepted = r.accepted[i];
        } else {
            s.p_steps += r.steps_in[i];
            s.p_rows += r.rows[i];
            s.p_drows += r.draft_rows[i];
            s.p_tokens += r.committed[i];
            s.p_stalls += r.stalls[i];
            ++s.n_peers;
            s.worst_peer_tokens = std::min(s.worst_peer_tokens, r.committed[i]);
        }
    }
    for (const auto &rec : r.log) {
        if (rec.slots_resized) {
            ++s.resized_steps;
            s.max_resized = std::max(s.max_resized, rec.slots_resized);
            s.resize_rows_pre = rec.plan_rows_pre;
            s.resize_rows_post = rec.plan_rows_post;
        }
        if (rec.repair) {
            s.rep_pkt_old = rec.packet_old;
            s.rep_pkt_new = rec.packet_bytes;
            s.rep_pkt_slots = rec.packet_slots;
            s.rep_pkt_maxk = rec.packet_max_k;
            s.rep_pkt_trim = rec.live_trim;
        } else if (rec.base_index == sc.miss_step) {
            s.miss_pkt_old = rec.packet_old;
            s.miss_pkt_new = rec.packet_bytes;
            s.miss_pkt_slots = rec.packet_slots;
            s.miss_pkt_maxk = rec.packet_max_k;
            s.miss_pkt_trim = rec.live_trim;
        }
    }
    return s;
}

}  // namespace hmrt

int main(int argc, char **argv) {
    using namespace hmrt;
    const bool negctl = (argc > 1 && std::strcmp(argv[1], "--negctl") == 0);
    const Cohort pristine = make_pristine();

    std::vector<Scenario> scenarios;
    for (int m = 0; m < int(kStreams); ++m) {
        Scenario s;
        s.name = "one-miss/rotate-m" + std::to_string(m);
        s.miss_stream = m;
        s.pattern = ONE_MISS;
        scenarios.push_back(s);
    }
    {
        // Depth-pattern scenarios inject no single-stream miss; stream 3 is only the
        // repair target so the isolated arm has a defined subject.
        Scenario s; s.name = "all-hit"; s.pattern = ALL_HIT; s.miss_stream = 3; scenarios.push_back(s);
        s = Scenario(); s.name = "all-miss"; s.pattern = ALL_MISS; s.miss_stream = 3; scenarios.push_back(s);
        s = Scenario(); s.name = "alternating-depth"; s.pattern = ALT_DEPTH; s.miss_stream = 3; scenarios.push_back(s);
        s = Scenario(); s.name = "one-miss+alternating"; s.pattern = ONE_MISS_ALT; s.miss_stream = 3; scenarios.push_back(s);
        s = Scenario(); s.name = "staggered-arrivals"; s.pattern = ONE_MISS; s.miss_stream = 7;
        s.miss_step = 8; s.staggered = true; scenarios.push_back(s);
        s = Scenario(); s.name = "cancellation"; s.pattern = ONE_MISS; s.miss_stream = 5; s.cancel_stream = 2; s.cancel_step = 4; scenarios.push_back(s);
        s = Scenario(); s.name = "draft-stage-first-position-stop"; s.pattern = ALL_HIT; s.miss_stream = 3; s.draft_stop = true; scenarios.push_back(s);
        s = Scenario(); s.name = "default-cap3-one-miss"; s.pattern = ONE_MISS; s.miss_stream = 4; s.max_active = 3; scenarios.push_back(s);
        s = Scenario(); s.name = "suffix128-one-miss"; s.pattern = ONE_MISS; s.miss_stream = 6; s.suffix_limit = 128; scenarios.push_back(s);
        // Deferred offers plus a draft-stage stop: the realized width is below the
        // granted width, so resolve_drafts must repair the plan it was given.
        s = Scenario(); s.name = "suffix128+draft-stop"; s.pattern = ALL_HIT; s.miss_stream = 3;
        s.draft_stop = true; s.suffix_limit = 128; scenarios.push_back(s);
    }

    const Arm arms[3] = {NO_RETRY, SYNC_REPAIR, ISOLATED_REPAIR};

    std::printf("# mb2 one-miss/seven-success scheduler comparison (pinned y10 candidate)\n");
    std::printf("# streams=%u context=%u headroom=%u base_steps=%u greedy-only\n",
                kStreams, kContext, kHeadroom, kBaseSteps);
    std::printf("# counts only: steps/rows/tokens/stalls. No service time is modeled.\n");
    std::printf("%-32s %-16s %6s %6s %7s %7s %7s %7s | %6s %6s %6s %6s %6s | %6s %6s %6s %6s %6s\n",
                "scenario", "arm", "steps", "vrows", "drows", "tokens", "stalls", "repair",
                "f_step", "f_rows", "f_drow", "f_tok", "f_stall",
                "p_step", "p_rows", "p_tok", "p_stall", "audit");

    bool all_ok = true;
    std::vector<std::vector<Summary>> sums(scenarios.size(), std::vector<Summary>(3));
    for (size_t si = 0; si < scenarios.size(); ++si) {
        const auto &sc = scenarios[si];
        for (int ai = 0; ai < 3; ++ai) {
            ArmResult r = run_arm(pristine, sc, arms[ai], false);
            Summary s = summarize(r, sc);
            s.audit_code = audit(r, sc, s.audit_why);
            if (s.audit_code != 0) all_ok = false;
            sums[si][ai] = s;
            std::printf("%-32s %-16s %6llu %6llu %7llu %7llu %7llu %7u | %6u %6u %6u %6u %6u | %6llu %6llu %6llu %6llu %6d\n",
                        sc.name.c_str(), arm_name(arms[ai]),
                        (unsigned long long)s.steps, (unsigned long long)s.rows,
                        (unsigned long long)s.drows, (unsigned long long)s.tokens,
                        (unsigned long long)s.stalls, s.repair_steps,
                        s.f_steps, s.f_rows, s.f_drows, s.f_tokens, s.f_stalls,
                        (unsigned long long)s.p_steps, (unsigned long long)s.p_rows,
                        (unsigned long long)s.p_tokens, (unsigned long long)s.p_stalls,
                        s.audit_code);
        }
    }

    // Delta against the already-supported no-retry baseline, split by role.
    std::printf("\n# delta vs no-retry baseline (f = failing stream, p = per peer, n_peers varies)\n");
    std::printf("%-32s %-16s | %7s %7s %7s %7s %7s | %7s %7s %7s %7s %7s\n",
                "scenario", "arm", "f_step", "f_rows", "f_drow", "f_tok", "f_stall",
                "p_step", "p_rows", "p_drow", "p_tok", "p_stall");
    for (size_t si = 0; si < scenarios.size(); ++si) {
        const auto &sc = scenarios[si];
        const Summary &b = sums[si][0];
        const double np = b.n_peers ? double(b.n_peers) : 1.0;
        for (int ai = 1; ai < 3; ++ai) {
            const Summary &c = sums[si][ai];
            std::printf("%-32s %-16s | %7d %7d %7d %7d %7d | %7.2f %7.2f %7.2f %7.2f %7.2f\n",
                        sc.name.c_str(), arm_name(arms[ai]),
                        int(c.f_steps) - int(b.f_steps), int(c.f_rows) - int(b.f_rows),
                        int(c.f_drows) - int(b.f_drows), int(c.f_tokens) - int(b.f_tokens),
                        int(c.f_stalls) - int(b.f_stalls),
                        (double(c.p_steps) - double(b.p_steps)) / np,
                        (double(c.p_rows) - double(b.p_rows)) / np,
                        (double(c.p_drows) - double(b.p_drows)) / np,
                        (double(c.p_tokens) - double(b.p_tokens)) / np,
                        (double(c.p_stalls) - double(b.p_stalls)) / np);
        }
    }

    // Collective packet actually formed at the miss step and at the repair step.
    std::printf("\n# resolve_drafts plan repair (production): slots resized and plan rows before/after\n");
    for (size_t si = 0; si < scenarios.size(); ++si) {
        for (int ai = 0; ai < 3; ++ai) {
            const Summary &c = sums[si][ai];
            if (!c.resized_steps) continue;
            std::printf("%-32s %-16s steps_resized=%u max_slots_resized=%u rows %u->%u\n",
                        scenarios[si].name.c_str(), arm_name(arms[ai]), c.resized_steps,
                        c.max_resized, c.resize_rows_pre, c.resize_rows_post);
        }
    }

    std::printf("\n# DSpine2 Pass-1 packet per rank (bytes), at the miss step and at the repair step\n");
    std::printf("%-32s %-16s %8s %10s %10s %6s %6s | %8s %10s %10s %6s %6s\n",
                "scenario", "arm", "slots", "old_bytes", "packed", "max_k", "trim",
                "r_slots", "r_old", "r_packed", "r_maxk", "r_trim");
    for (size_t si = 0; si < scenarios.size(); ++si) {
        const auto &sc = scenarios[si];
        for (int ai = 0; ai < 3; ++ai) {
            const Summary &c = sums[si][ai];
            std::printf("%-32s %-16s %8u %10zu %10zu %6u %6d | %8u %10zu %10zu %6u %6d\n",
                        sc.name.c_str(), arm_name(arms[ai]),
                        c.miss_pkt_slots, c.miss_pkt_old, c.miss_pkt_new, c.miss_pkt_maxk,
                        int(c.miss_pkt_trim), c.rep_pkt_slots, c.rep_pkt_old, c.rep_pkt_new,
                        c.rep_pkt_maxk, int(c.rep_pkt_trim));
        }
    }

    // Discriminating assertions on the shipped decisions.
    {
        Scenario sc; sc.name = "assert-one-miss"; sc.miss_stream = 3; sc.pattern = ONE_MISS;
        ArmResult base = run_arm(pristine, sc, NO_RETRY, false);
        // The injected first-position miss commits exactly one target token.
        uint32_t at_miss = 0;
        for (const auto &rec : base.log)
            if (!rec.repair && rec.base_index == sc.miss_step)
                for (const auto &sr : rec.slots)
                    if (sr.stream == sc.miss_stream) at_miss = sr.committed;
        REQUIRE(at_miss == 1u);
        for (Arm arm : {SYNC_REPAIR, ISOLATED_REPAIR}) {
            ArmResult r = run_arm(pristine, sc, arm, false);
            REQUIRE(r.repair_steps == 1u);
            for (const auto &rec : r.log) {
                if (!rec.repair) continue;
                if (arm == ISOLATED_REPAIR) REQUIRE(rec.n_slots == 1u);
                else REQUIRE(rec.n_slots == kStreams);
            }
        }
        // The shipped draft_cap returns kSpecMaxDrafts when active <= 1, so an
        // isolated repair step is wider than any in-batch step for the same stream.
        ArmResult sync = run_arm(pristine, sc, SYNC_REPAIR, false);
        ArmResult iso = run_arm(pristine, sc, ISOLATED_REPAIR, false);
        uint32_t sync_w = 0, iso_w = 0;
        for (const auto &rec : sync.log)
            if (rec.repair)
                for (const auto &sr : rec.slots)
                    if (sr.stream == sc.miss_stream) sync_w = sr.rows;
        for (const auto &rec : iso.log)
            if (rec.repair)
                for (const auto &sr : rec.slots)
                    if (sr.stream == sc.miss_stream) iso_w = sr.rows;
        REQUIRE(iso_w > sync_w);
        // Every peer either progresses (synchronized) or stalls (isolated); it never
        // silently disappears from the accounting.
        for (unsigned i = 0; i < kStreams; ++i) {
            if (int(i) == sc.miss_stream) continue;
            REQUIRE(sync.committed[i] > base.committed[i]);
            REQUIRE(iso.committed[i] == base.committed[i]);
            REQUIRE(iso.stalls[i] == base.stalls[i] + 1u);
            REQUIRE(sync.stalls[i] == base.stalls[i]);
        }
        // Rotation invariance: which slot misses must not change any count.
        for (int m = 0; m < int(kStreams); ++m) {
            Scenario rot = sc;
            rot.miss_stream = m;
            ArmResult a = run_arm(pristine, rot, NO_RETRY, false);
            // The multiset of per-stream counts must be identical; which slot holds
            // the failure may move, the totals may not.
            auto ra = a.rows, rb = base.rows, ca = a.committed, cb = base.committed;
            std::sort(ra.begin(), ra.end());
            std::sort(rb.begin(), rb.end());
            std::sort(ca.begin(), ca.end());
            std::sort(cb.begin(), cb.end());
            REQUIRE(ra == rb);
            REQUIRE(ca == cb);
        }
        // With the default spec_max_active = 3 an eight-stream batch drafts nothing,
        // yet the isolated repair step still drafts because active drops to one.
        Scenario cap3;
        cap3.name = "assert-cap3";
        cap3.miss_stream = 3;
        cap3.pattern = ONE_MISS;
        cap3.max_active = 3;
        ArmResult c3 = run_arm(pristine, cap3, NO_RETRY, false);
        for (unsigned i = 0; i < kStreams; ++i) {
            REQUIRE(c3.rows[i] == c3.steps_in[i]);     // one verify row per step
            REQUIRE(c3.draft_rows[i] == 0u);           // no drafter work at all
        }
        ArmResult c3i = run_arm(pristine, cap3, ISOLATED_REPAIR, false);
        REQUIRE(c3i.draft_rows[3] > c3.draft_rows[3]);
    }

    // Negative control: the same scenario with the failing stream hidden.
    {
        Scenario sc; sc.name = "negative-control-hidden"; sc.miss_stream = 3; sc.pattern = ONE_MISS;
        int detected = 0;
        for (Arm arm : arms) {
            ArmResult r = run_arm(pristine, sc, arm, true);
            std::string why;
            int code = audit(r, sc, why);
            std::printf("NEGCTL %-16s audit=%d (%s)\n", arm_name(arm), code, why.c_str());
            if (code != 0) ++detected;
        }
        if (!negctl) {
            if (detected != 3) {
                std::printf("NEGATIVE CONTROL BROKEN: hidden stream detected in %d/3 arms\n", detected);
                all_ok = false;
            } else {
                std::printf("negative control: hidden failing stream detected in 3/3 arms\n");
            }
        } else {
            if (detected != 3) {
                std::printf("NEGATIVE CONTROL BROKEN\n");
                return 1;
            }
            std::printf("negative control PASS: the audit rejects the hidden failing stream\n");
            return 0;
        }
    }

    std::printf("%s\n", all_ok ? "PASS mb2 scheduler comparison" : "FAIL mb2 scheduler comparison");
    return all_ok ? 0 : 1;
}
