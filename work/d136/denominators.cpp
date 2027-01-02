// A2 / D136 - exact depth-conditioned survival denominators for HaloMesh speculative
// decode, step-accounting against the actual count contract, censored rolling-window
// checks, pooled-source counterexamples, and the conditional 3x/5x solve.
//
// Host-only, single core, bounded, deterministic. No upstream code is compiled or
// executed: every rule below is transcribed from the pinned sources and cited as
// file:line. This program re-implements the *accounting*, not the engine.
//
// Sources (read-only):
//   V = review/reference-v8/kernels
//       runtime_internal.hpp: greedy_commit_count/spec_valid_rows (:1635-1676),
//       draft_cap (:657-673), defaults (:1515-1530), constants (:102-124)
//       spec.cpp: spec_verify_plan (:202-217), allocate_drafts (:1096-1117),
//       plan_drafts (:1134-1199), resolve_drafts (:1228-1429)
//       engine.cpp: batch_draft_counts (:1688-1726)
//       forward.cpp: greedy_verify_picks (:527-548), verify loop (:3086-3099)
//   a110 = review/cycle/compare-v1/a110 (actual count contract: PLAN.md, REPORT.md,
//          counts.cpp, examples.csv; 53 CSV records at width 3)
//   ma2 = review/cycle/compare-v1/ma2 (predecessor accounting; B1/B2 pinned fixture
//         expectations are retained as a regression cross-check)

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <string>
#include <utility>
#include <vector>

namespace {

// ---------------------------------------------------------------------------
// Pinned constants (V/runtime/src/runtime_internal.hpp)
// ---------------------------------------------------------------------------
constexpr uint32_t kMaxK = 16;                 // telemetry by_pos depth array size
constexpr uint32_t kMaxSlots = 256;            // :kMaxSeqSlots / kSpecSlots
constexpr uint32_t kMaxSlotGens = 256;         // telemetry slot-generation cap
constexpr uint32_t kSpecMaxDrafts = 512;       // :123
constexpr uint32_t kSpecMaxRows = 513;         // :124
constexpr uint32_t kSpecBatchRows = 576;       // :110
constexpr uint32_t kMtpBlock = 5;              // :69   (dspark_k default :1516)
constexpr uint32_t kDspine2Block = 8;          // :71   (dspine2_k default :1517)
constexpr uint32_t kDspine2HybridMaxRows = 16; // :86
constexpr uint32_t kMaxDraftBlock = 8;         // :102
constexpr uint32_t kSuffixLimit = 128;         // :1515
constexpr uint32_t kSpecMaxActive = 3;         // :1520
constexpr uint32_t kSpecMultiK = 2;            // :1520
constexpr float kDspine2MinCumProb = 0.30f;    // :1518
constexpr uint32_t kDepths = kMaxK;

enum class Outcome : uint8_t { Plain = 0, AllAccepted = 1, Rejected = 2, Truncated = 3,
                               Cancelled = 4, Failed = 5 };
enum class Stop : uint8_t { None = 0, Eos = 1, Budget = 2 };
enum class Source : uint8_t { None = 0, Suffix = 1, External = 2, DSpark = 3, DFly = 4,
                             DSpine2 = 5 };
enum class Delivery : uint8_t { Ack = 0, RefuseAt = 1, NoCallback = 2, Worker = 3 };

const char *source_name(Source s) {
    switch (s) {
    case Source::None: return "none";
    case Source::Suffix: return "suffix";
    case Source::External: return "external";
    case Source::DSpark: return "dspark";
    case Source::DFly: return "dfly";
    case Source::DSpine2: return "dspine2";
    }
    return "?";
}


// ---------------------------------------------------------------------------
// Raw stream-step facts. Proposal chain fields use the a110 contract:
//   offer -> eligible (local limits) -> grant (sharing) -> realized (supplied IDs;
//   deferred growth may exceed grant and offer) -> k = min(realized, plan_cap),
//   cut = realized - k, suppressed = max(grant - realized, 0).
// A cancelled slot and a zero-dispatch capacity error have zero rows, never a
// one-token anchor. A live nonterminal decode plans rows = k + 1 (anchor + drafts).
// ---------------------------------------------------------------------------
struct Raw {
    uint32_t slot = 0;
    uint64_t gen = 1;
    Source source = Source::None;
    bool greedy = true;

    uint32_t offer = 0;     // available width before live limits
    uint32_t eligible = 0;  // width after local limits before sharing
    uint32_t grant = 0;     // reserved width after sharing
    uint32_t realized = 0;  // actual supplied draft IDs (may exceed grant)
    uint32_t plan_cap = kSpecMaxDrafts; // live cap on resolved drafts k (rows/ctx/out)

    uint32_t accepted = 0;  // accepted draft prefix
    bool rejected = false;  // first failed proposal is verified (correction token)
    bool stopped = false;   // censored before all k drafts resolved (EOS / budget)
    Stop stop = Stop::None;
    bool cancelled = false;
    bool failed = false;
    bool planned_known = true; // failed: false == zero dispatched rows (capacity error)

    Delivery delivery = Delivery::Ack; // rank-zero callback accounting; workers unattempted
    uint32_t refuse_at = UINT32_MAX;   // used with Delivery::RefuseAt
};

struct Rec {
    uint32_t slot = 0;
    uint64_t gen = 0;
    Source source = Source::None;
    bool greedy = false;

    uint32_t offer = 0, eligible = 0, grant = 0, realized = 0;
    uint32_t cut = 0, suppressed = 0;
    uint32_t K = 0;         // resolved drafts passed to the verifier
    uint32_t M = 0;         // planned rows (K + 1) for a live run; 0 for zero-dispatch

    uint32_t reached = 0;   // draft rows actually reached (accepted + rejected at depth)
    uint32_t accepted = 0;  // accepted draft rows
    uint32_t rejected_count = 0; // 0 or 1 first rejection stream count
    uint32_t correction = 0;
    uint32_t bonus = 0;
    uint32_t direct = 0;
    uint32_t discarded = 0; // K - accepted - rejected_count
    uint32_t committed = 0; // commits in tokens
    uint32_t unused = 0;    // rows - valid_rows = rows - committed for successful runs
    uint32_t reject_depth = 0;
    Outcome outcome = Outcome::Plain;
    Stop stop = Stop::None;
};

Rec derive(const Raw &r) {
    Rec d;
    d.slot = r.slot;
    d.gen = r.gen;
    d.source = r.source;
    d.greedy = r.greedy;
    d.offer = r.offer;
    d.eligible = r.eligible;
    d.grant = r.grant;
    d.realized = r.realized;

    if (r.cancelled) {
        d.outcome = Outcome::Cancelled;
        d.K = d.M = 0;
        d.cut = r.realized;
        d.suppressed = r.grant > r.realized ? r.grant - r.realized : 0u;
        return d;
    }
    if (r.failed && !r.planned_known) {
        d.outcome = Outcome::Failed;
        d.K = d.M = 0;
        d.cut = 0;
        d.suppressed = 0;
        return d;
    }
    const uint32_t K = std::min(r.realized, r.plan_cap);
    d.K = K;
    d.M = K + 1u;
    d.cut = r.realized - K;
    d.suppressed = r.grant > r.realized ? r.grant - r.realized : 0u;
    if (r.failed) {
        d.outcome = Outcome::Failed;
        return d;
    }
    if (K == 0u) {
        d.outcome = Outcome::Plain;
        d.reached = 0;
        d.accepted = 0;
        d.rejected_count = 0;
        d.correction = 0;
        d.bonus = 0;
        d.direct = 1;
        d.discarded = 0;
        d.committed = 1;
        d.unused = 0;
        d.reject_depth = 0;
        d.stop = Stop::None;
        return d;
    }
    if (r.rejected) {
        const uint32_t a = std::min(r.accepted, K - 1u);
        d.accepted = a;
        d.rejected_count = 1;
        d.correction = 1;
        d.bonus = 0;
        d.direct = 0;
        d.reached = a + 1u;
        d.committed = a + 1u;
        d.discarded = K - a - 1u;
        d.reject_depth = a;
        d.outcome = Outcome::Rejected;
        d.stop = r.stop;
        d.unused = d.M - d.committed;
        return d;
    }
    if (r.stopped) {
        const uint32_t a = std::min(r.accepted, K);
        d.accepted = a;
        d.rejected_count = 0;
        d.correction = 0;
        d.bonus = 0;
        d.direct = 0;
        d.reached = a;
        d.committed = a;
        d.discarded = K - a;
        d.reject_depth = 0;
        d.outcome = Outcome::Truncated;
        d.stop = r.stop == Stop::None ? Stop::Budget : r.stop;
        d.unused = d.M - d.committed;
        return d;
    }
    d.accepted = K;
    d.rejected_count = 0;
    d.correction = 0;
    d.bonus = 1;
    d.direct = 0;
    d.reached = K;
    d.committed = K + 1u;
    d.discarded = 0;
    d.reject_depth = 0;
    d.outcome = Outcome::AllAccepted;
    d.stop = r.stop == Stop::Eos ? Stop::Eos : Stop::None;
    d.unused = 0;
    return d;
}

// ---------------------------------------------------------------------------
// Exact denominators per depth and per source. Row classes are a direct census;
// no per-row heap vector is needed.
// ---------------------------------------------------------------------------
struct Denominators {
    std::array<uint64_t, kDepths> offered{}, eligible{}, granted{}, realized{}, cut{};
    std::array<uint64_t, kDepths> planned{}, verified{}, accepted{};
    uint64_t ovf_offered = 0, ovf_eligible = 0, ovf_granted = 0, ovf_realized = 0,
             ovf_cut = 0, ovf_planned = 0, ovf_verified = 0, ovf_accepted = 0;

    uint64_t rows_accepted = 0, rows_correction = 0, rows_early_stop = 0,
             rows_bonus = 0, rows_discarded = 0;
    uint64_t rows_ineligible = 0; // cut rows: realized - k (precomputed IDs excluded)
    uint64_t rows_suppressed = 0; // granted but not supplied: max(grant - realized, 0)
    uint64_t rows_growth = 0;     // deferred growth: max(realized - grant, 0)
    uint64_t chain_offer_loss = 0; // sum(offer - eligible), local limits
    uint64_t chain_share_loss = 0; // sum(eligible - grant), sharing

    // Strata: keys are created for every completed stream with K > 0, including
    // sources with zero accepted or zero reached depths.
    std::map<int, std::array<uint64_t, kDepths>> planned_by_src, verified_by_src,
        accepted_by_src;
    std::map<int, uint64_t> ovf_planned_by_src, ovf_verified_by_src,
        ovf_accepted_by_src;
};

void add_at(std::array<uint64_t, kDepths> &a, uint64_t &ovf, uint32_t depth) {
    if (depth < kDepths) ++a[depth];
    else ++ovf;
}

uint64_t sum_depth(const std::array<uint64_t, kDepths> &a) {
    uint64_t s = 0;
    for (uint64_t v : a) s += v;
    return s;
}

void accumulate(Denominators &dn, const Rec &d) {
    if (d.outcome == Outcome::Cancelled || d.outcome == Outcome::Failed) return;
    for (uint32_t p = 0; p < d.offer; ++p) add_at(dn.offered, dn.ovf_offered, p);
    for (uint32_t p = 0; p < d.eligible; ++p) add_at(dn.eligible, dn.ovf_eligible, p);
    for (uint32_t p = 0; p < d.grant; ++p) add_at(dn.granted, dn.ovf_granted, p);
    for (uint32_t p = 0; p < d.realized; ++p) {
        add_at(dn.realized, dn.ovf_realized, p);
        if (p >= d.K) {
            add_at(dn.cut, dn.ovf_cut, p);
        } else {
            add_at(dn.planned, dn.ovf_planned, p);
            if (p < d.reached) add_at(dn.verified, dn.ovf_verified, p);
            if (p < d.accepted) add_at(dn.accepted, dn.ovf_accepted, p);
        }
    }
    if (d.K > 0u) {
        const int sk = static_cast<int>(d.source);
        auto &pp = dn.planned_by_src[sk];
        auto &vv = dn.verified_by_src[sk];
        auto &aa = dn.accepted_by_src[sk];
        auto &opp = dn.ovf_planned_by_src[sk];
        auto &ovv = dn.ovf_verified_by_src[sk];
        auto &oaa = dn.ovf_accepted_by_src[sk];
        for (uint32_t p = 0; p < d.K; ++p) add_at(pp, opp, p);
        for (uint32_t p = 0; p < d.reached; ++p) add_at(vv, ovv, p);
        for (uint32_t p = 0; p < d.accepted; ++p) add_at(aa, oaa, p);
    }
    dn.rows_accepted += d.accepted;
    dn.rows_correction += d.correction;
    dn.rows_early_stop += d.K - d.accepted - d.rejected_count;
    // Proposal-free committed row: bonus for AllAccepted, direct anchor for Plain.
    dn.rows_bonus += d.bonus + d.direct;
    dn.rows_discarded +=
        (d.outcome == Outcome::Rejected || d.outcome == Outcome::Truncated) ? 1u : 0u;
    dn.rows_ineligible += d.cut;
    dn.rows_suppressed += d.suppressed;
    dn.rows_growth += d.realized > d.grant ? d.realized - d.grant : 0u;
    dn.chain_offer_loss += d.offer - d.eligible;
    dn.chain_share_loss += d.eligible - d.grant;
}

// ---------------------------------------------------------------------------
// Aggregate fold and canonical serialization of every emitted count field.
// ---------------------------------------------------------------------------
struct Counts {
    uint64_t steps = 0, decode_steps = 0, decode_streams = 0, spec_streams = 0,
             plain_streams = 0, proposed = 0, reached = 0, accepted = 0, committed = 0,
             verify_rows = 0, wasted_verify_rows = 0, all_accepted = 0, rejected = 0,
             truncated = 0, plain = 0, cancelled = 0, failed_streams = 0, failed_steps = 0;
    void add(const Counts &o) {
        steps += o.steps;
        decode_steps += o.decode_steps;
        decode_streams += o.decode_streams;
        spec_streams += o.spec_streams;
        plain_streams += o.plain_streams;
        proposed += o.proposed;
        reached += o.reached;
        accepted += o.accepted;
        committed += o.committed;
        verify_rows += o.verify_rows;
        wasted_verify_rows += o.wasted_verify_rows;
        all_accepted += o.all_accepted;
        rejected += o.rejected;
        truncated += o.truncated;
        plain += o.plain;
        cancelled += o.cancelled;
        failed_streams += o.failed_streams;
        failed_steps += o.failed_steps;
    }
};

struct SlotStats {
    uint64_t steps = 0, spec_streams = 0, plain_streams = 0, proposed = 0, reached = 0,
             accepted = 0, committed = 0, verify_rows = 0, wasted_verify_rows = 0,
             all_accepted = 0, rejected = 0, truncated = 0, plain = 0, cancelled = 0,
             failed_streams = 0;
};

uint32_t concurrency_bucket(uint32_t s) {
    if (s <= 1u) return 0u;
    if (s == 2u) return 1u;
    if (s <= 4u) return 2u;
    if (s <= 8u) return 3u;
    return 4u;
}

struct Step {
    std::vector<Raw> streams;
    int status = 0;
};

struct DeliverySplit {
    uint64_t ack = 0, refused = 0, suppressed = 0, unattempted = 0;
};

DeliverySplit delivery_split(const Raw &r, uint32_t commits, bool &sink_refused) {
    DeliverySplit s;
    if (!commits) return s;
    if (r.delivery == Delivery::NoCallback || r.delivery == Delivery::Worker) {
        s.unattempted = commits;
        return s;
    }
    if (sink_refused) {
        s.suppressed = commits;
        return s;
    }
    if (r.delivery == Delivery::Ack || r.refuse_at >= commits) {
        s.ack = commits;
        return s;
    }
    // RefuseAt: calls are made until the callback at refuse_at returns failure.
    s.ack = r.refuse_at;
    s.refused = 1;
    s.suppressed = uint64_t(commits) - r.refuse_at - 1u;
    sink_refused = true;
    return s;
}

struct Aggregate {
    Counts total;
    std::array<uint64_t, kDepths> proposed_by_pos{}, reached_by_pos{}, accepted_by_pos{},
        rejection_depth_hist{};
    uint64_t pos_overflow_proposed = 0, pos_overflow_reached = 0,
             pos_overflow_accepted = 0, rejection_depth_overflow = 0;
    uint32_t max_proposed_seen = 0;
    uint64_t unv_failed_streams = 0, unv_failed_proposed = 0, unv_failed_rows = 0;
    uint64_t unv_cancelled_streams = 0, unv_cancelled_unknown = 0;
    uint64_t unv_partial_streams = 0, unv_partial_unreached = 0;
    uint64_t del_acc = 0, del_ref = 0, del_sup = 0, del_una = 0, del_streams = 0,
             del_incomplete = 0;
    std::map<uint32_t, Counts> by_s;
    std::array<Counts, 5> buckets{};
    std::map<uint32_t, SlotStats> slots;
    std::map<std::pair<uint32_t, uint64_t>, SlotStats> gens;
    uint64_t slot_gen_overflow = 0;
};

void apply_stream_stats(SlotStats &sl, const Rec &d, uint64_t waste) {
    ++sl.steps;
    if (d.K > 0u) ++sl.spec_streams;
    else if (d.outcome == Outcome::Plain) ++sl.plain_streams;
    sl.proposed += d.K;
    sl.reached += d.reached;
    sl.accepted += d.accepted;
    sl.committed += d.committed;
    sl.verify_rows += d.M;
    sl.wasted_verify_rows += waste;
    switch (d.outcome) {
    case Outcome::AllAccepted: ++sl.all_accepted; break;
    case Outcome::Rejected: ++sl.rejected; break;
    case Outcome::Truncated: ++sl.truncated; break;
    case Outcome::Plain: ++sl.plain; break;
    default: break;
    }
}

Aggregate fold(const std::vector<Step> &run) {
    Aggregate a;
    for (const Step &step : run) {
        Counts sc;
        sc.steps = 1;
        uint32_t decode_count = 0;
        for (const Raw &r : step.streams)
            if (!r.cancelled) ++decode_count;
        sc.decode_steps = decode_count > 0u ? 1u : 0u;
        sc.failed_steps = step.status == 0 ? 0u : 1u;
        uint32_t max_pos = 0;
        bool sink_refused = false;
        for (const Raw &r : step.streams) {
            const Rec d = derive(r);
            const bool valid_slot = d.slot < kMaxSlots;
            SlotStats *gen = nullptr;
            if (valid_slot) {
                auto key = std::make_pair(d.slot, d.gen);
                auto it = a.gens.find(key);
                if (it == a.gens.end()) {
                    if (a.gens.size() >= kMaxSlotGens) {
                        ++a.slot_gen_overflow;
                    } else {
                        gen = &a.gens[key];
                    }
                } else {
                    gen = &it->second;
                }
            }
            if (d.outcome == Outcome::Cancelled) {
                ++sc.cancelled;
                ++a.unv_cancelled_streams;
                if (!r.planned_known) ++a.unv_cancelled_unknown;
                if (valid_slot) ++a.slots[d.slot].cancelled;
                if (gen) ++gen->cancelled;
                continue;
            }
            if (d.outcome == Outcome::Failed) {
                ++sc.decode_streams;
                ++sc.failed_streams;
                ++a.unv_failed_streams;
                a.unv_failed_proposed += d.K;
                a.unv_failed_rows += d.M;
                if (valid_slot) {
                    ++a.slots[d.slot].steps;
                    ++a.slots[d.slot].failed_streams;
                }
                if (gen) {
                    ++gen->steps;
                    ++gen->failed_streams;
                }
                continue;
            }
            ++sc.decode_streams;
            sc.proposed += d.K;
            sc.reached += d.reached;
            sc.accepted += d.accepted;
            sc.committed += d.committed;
            sc.verify_rows += d.M;
            const uint64_t waste = d.M >= d.committed ? uint64_t(d.M - d.committed) : 0u;
            sc.wasted_verify_rows += waste;
            if (d.K > 0u) ++sc.spec_streams;
            else if (d.outcome == Outcome::Plain) ++sc.plain_streams;
            switch (d.outcome) {
            case Outcome::AllAccepted: ++sc.all_accepted; break;
            case Outcome::Rejected: ++sc.rejected; break;
            case Outcome::Truncated: ++sc.truncated; break;
            case Outcome::Plain: ++sc.plain; break;
            default: break;
            }
            if (d.K > d.reached) {
                ++a.unv_partial_streams;
                a.unv_partial_unreached += (d.K - d.reached);
            }
            const uint32_t plen = std::min(d.K, kMaxK);
            for (uint32_t p = 0; p < plen; ++p) {
                ++a.proposed_by_pos[p];
                if (p < d.reached) ++a.reached_by_pos[p];
                if (p < d.accepted) ++a.accepted_by_pos[p];
            }
            if (d.K > kMaxK) a.pos_overflow_proposed += (d.K - kMaxK);
            if (d.reached > kMaxK) a.pos_overflow_reached += (d.reached - kMaxK);
            if (d.accepted > kMaxK) a.pos_overflow_accepted += (d.accepted - kMaxK);
            if (d.K > max_pos) max_pos = d.K;
            if (d.outcome == Outcome::Rejected) {
                if (d.reject_depth < kMaxK) ++a.rejection_depth_hist[d.reject_depth];
                else ++a.rejection_depth_overflow;
            }
            if (valid_slot) apply_stream_stats(a.slots[d.slot], d, waste);
            if (gen) apply_stream_stats(*gen, d, waste);
            const DeliverySplit ds = delivery_split(r, d.committed, sink_refused);
            a.del_acc += ds.ack;
            a.del_ref += ds.refused;
            a.del_sup += ds.suppressed;
            a.del_una += ds.unattempted;
            ++a.del_streams;
            if (ds.refused || ds.suppressed || ds.unattempted) ++a.del_incomplete;
        }
        if (max_pos > a.max_proposed_seen) a.max_proposed_seen = max_pos;
        const uint32_t s_count = std::min(decode_count, kMaxSlots);
        if (s_count > 0u) {
            a.by_s[s_count].add(sc);
            a.buckets[concurrency_bucket(s_count)].add(sc);
        }
        a.total.add(sc);
    }
    return a;
}

void append_counts(std::string &s, const Counts &c) {
    char buf[512];
    std::snprintf(buf, sizeof buf,
                  "steps=%llu dsteps=%llu dstreams=%llu spec=%llu plain=%llu prop=%llu "
                  "reach=%llu acc=%llu comm=%llu vrows=%llu waste=%llu all=%llu rej=%llu "
                  "trunc=%llu pl=%llu canc=%llu failstr=%llu failstep=%llu",
                  (unsigned long long)c.steps, (unsigned long long)c.decode_steps,
                  (unsigned long long)c.decode_streams, (unsigned long long)c.spec_streams,
                  (unsigned long long)c.plain_streams, (unsigned long long)c.proposed,
                  (unsigned long long)c.reached, (unsigned long long)c.accepted,
                  (unsigned long long)c.committed, (unsigned long long)c.verify_rows,
                  (unsigned long long)c.wasted_verify_rows, (unsigned long long)c.all_accepted,
                  (unsigned long long)c.rejected, (unsigned long long)c.truncated,
                  (unsigned long long)c.plain, (unsigned long long)c.cancelled,
                  (unsigned long long)c.failed_streams, (unsigned long long)c.failed_steps);
    s += buf;
}

void append_slot(std::string &s, const SlotStats &c) {
    char buf[384];
    std::snprintf(buf, sizeof buf,
                  "steps=%llu spec=%llu plain=%llu prop=%llu reach=%llu acc=%llu comm=%llu "
                  "vrows=%llu waste=%llu all=%llu rej=%llu trunc=%llu pl=%llu canc=%llu "
                  "fail=%llu",
                  (unsigned long long)c.steps, (unsigned long long)c.spec_streams,
                  (unsigned long long)c.plain_streams, (unsigned long long)c.proposed,
                  (unsigned long long)c.reached, (unsigned long long)c.accepted,
                  (unsigned long long)c.committed, (unsigned long long)c.verify_rows,
                  (unsigned long long)c.wasted_verify_rows, (unsigned long long)c.all_accepted,
                  (unsigned long long)c.rejected, (unsigned long long)c.truncated,
                  (unsigned long long)c.plain, (unsigned long long)c.cancelled,
                  (unsigned long long)c.failed_streams);
    s += buf;
}

std::string canonical(const Aggregate &a) {
    std::string s;
    s += "TOTAL{";
    append_counts(s, a.total);
    s += "}\n";
    char buf[256];
    for (uint32_t i = 0; i < kDepths; ++i) {
        std::snprintf(buf, sizeof buf, "pos%u:prop=%llu,reach=%llu,acc=%llu,hist=%llu\n", i,
                      (unsigned long long)a.proposed_by_pos[i],
                      (unsigned long long)a.reached_by_pos[i],
                      (unsigned long long)a.accepted_by_pos[i],
                      (unsigned long long)a.rejection_depth_hist[i]);
        s += buf;
    }
    std::snprintf(buf, sizeof buf,
                  "ovf:prop=%llu,reach=%llu,acc=%llu,hist=%llu maxpos=%u\n",
                  (unsigned long long)a.pos_overflow_proposed,
                  (unsigned long long)a.pos_overflow_reached,
                  (unsigned long long)a.pos_overflow_accepted,
                  (unsigned long long)a.rejection_depth_overflow, a.max_proposed_seen);
    s += buf;
    std::snprintf(buf, sizeof buf,
                  "unverified:failed=%llu/%llu/%llu cancelled=%llu unknown=%llu partial=%llu/%llu\n",
                  (unsigned long long)a.unv_failed_streams,
                  (unsigned long long)a.unv_failed_proposed,
                  (unsigned long long)a.unv_failed_rows,
                  (unsigned long long)a.unv_cancelled_streams,
                  (unsigned long long)a.unv_cancelled_unknown,
                  (unsigned long long)a.unv_partial_streams,
                  (unsigned long long)a.unv_partial_unreached);
    s += buf;
    std::snprintf(buf, sizeof buf,
                  "delivery:ack=%llu refused=%llu suppressed=%llu unattempted=%llu streams=%llu "
                  "incomplete=%llu\n",
                  (unsigned long long)a.del_acc, (unsigned long long)a.del_ref,
                  (unsigned long long)a.del_sup, (unsigned long long)a.del_una,
                  (unsigned long long)a.del_streams, (unsigned long long)a.del_incomplete);
    s += buf;
    for (const auto &kv : a.by_s) {
        std::snprintf(buf, sizeof buf, "byS[%u]{", kv.first);
        s += buf;
        append_counts(s, kv.second);
        s += "}\n";
    }
    for (uint32_t b = 0; b < 5; ++b) {
        std::snprintf(buf, sizeof buf, "bucket[%u]{", b);
        s += buf;
        append_counts(s, a.buckets[b]);
        s += "}\n";
    }
    for (const auto &kv : a.slots) {
        std::snprintf(buf, sizeof buf, "slot[%u]{", kv.first);
        s += buf;
        append_slot(s, kv.second);
        s += "}\n";
    }
    for (const auto &kv : a.gens) {
        std::snprintf(buf, sizeof buf, "gen[%u,%llu]{", kv.first.first,
                      (unsigned long long)kv.first.second);
        s += buf;
        append_slot(s, kv.second);
        s += "}\n";
    }
    std::snprintf(buf, sizeof buf, "gen_overflow=%llu\n",
                  (unsigned long long)a.slot_gen_overflow);
    s += buf;
    return s;
}

// ---------------------------------------------------------------------------
// Checks
// ---------------------------------------------------------------------------
int g_checks = 0, g_failed = 0;
const char *g_section = "";

void section(const char *name) {
    g_section = name;
    std::printf("\n== %s ==\n", name);
}

void check(bool ok, const char *what) {
    ++g_checks;
    if (!ok) {
        ++g_failed;
        std::printf("  FAIL [%s] %s\n", g_section, what);
    }
}

void check_rec_contract(const Rec &d, const char *tag) {
    char buf[320];
    auto ck = [&](bool ok, const char *what) {
        std::snprintf(buf, sizeof buf, "%s contract: %s", tag, what);
        check(ok, buf);
    };
    ck(d.offer >= d.eligible && d.eligible >= d.grant, "offer >= eligible >= grant");
    ck(d.K <= d.realized, "k <= realized");
    ck(d.cut == d.realized - d.K, "cut == realized - k");
    ck(d.suppressed == (d.grant > d.realized ? d.grant - d.realized : 0u),
       "suppressed == max(grant - realized, 0)");
    if (d.outcome == Outcome::Cancelled) {
        ck(d.K == 0 && d.M == 0, "cancelled slot has k = 0 and zero rows");
        ck(d.committed == 0 && d.accepted == 0 && d.rejected_count == 0 &&
               d.correction == 0 && d.bonus == 0 && d.direct == 0 && d.discarded == 0 &&
               d.unused == 0 && d.reached == 0,
           "cancelled slot has no anchor and no commit");
        ck(d.cut == d.realized, "cancelled realized drafts are cut");
        return;
    }
    if (d.outcome == Outcome::Failed) {
        ck(d.committed == 0 && d.accepted == 0 && d.rejected_count == 0 &&
               d.correction == 0 && d.bonus == 0 && d.direct == 0 && d.discarded == 0 &&
               d.unused == 0 && d.reached == 0,
           "failed stream has no commit and no anchor");
        ck(d.M == 0 || d.M == d.K + 1, "failed stream rows are zero or planned k + 1");
        return;
    }
    ck(d.M == d.K + 1, "live run rows == k + 1");
    ck(d.accepted + d.rejected_count + d.discarded == d.K,
       "accepted + rejected + discarded == k");
    ck(d.rejected_count <= 1 && d.rejected_count == d.correction,
       "rejected == correction <= 1");
    ck(d.correction + d.bonus + d.direct <= 1, "correction + bonus + direct <= 1");
    ck(!d.bonus || (d.K > 0u && d.accepted == d.K && d.rejected_count == 0 &&
                    d.outcome == Outcome::AllAccepted),
       "bonus implies k > 0 and all k drafts accepted");
    ck(d.direct == (d.K == 0u ? 1u : 0u), "direct == (k == 0)");
    ck(d.committed >= 1u, "successful nonempty decode commits at least one token");
    ck(d.committed == d.accepted + d.correction + d.bonus + d.direct,
       "commits == accepted + correction + bonus + direct");
    ck(d.committed + d.unused == d.K + 1u, "commits + unused == k + 1");
    ck(d.unused == d.M - d.committed, "unused == rows - valid_rows");
    ck(d.discarded == d.K - d.accepted - d.rejected_count,
       "discarded == k - accepted - rejected");
    switch (d.outcome) {
    case Outcome::Plain:
        ck(d.reached == 0 && d.accepted == 0, "plain direct reached/accept zero");
        ck(d.committed == 1u && d.unused == 0 && d.bonus == 0 && d.direct == 1u,
           "plain direct commits 1 token in 1 row");
        break;
    case Outcome::AllAccepted:
        ck(d.bonus == 1u && d.accepted == d.K && d.reached == d.K &&
               d.committed == d.K + 1u && d.unused == 0,
           "all-accepted commits k + bonus and uses all rows");
        break;
    case Outcome::Rejected:
        ck(d.accepted < d.K && d.rejected_count == 1u && d.correction == 1u &&
               d.bonus == 0 && d.reached == d.accepted + 1u &&
               d.committed == d.accepted + 1u &&
               d.discarded == d.K - d.accepted - 1u && d.unused == d.K - d.accepted,
           "rejected commits accepted prefix + first correction");
        break;
    case Outcome::Truncated:
        ck(d.rejected_count == 0u && d.correction == 0u && d.bonus == 0u &&
               d.reached == d.accepted && d.committed == d.accepted &&
               d.discarded == d.K - d.accepted && d.unused == d.K + 1u - d.accepted,
           "censored stream commits accepted prefix only");
        break;
    default:
        break;
    }
}

// Exact identities that must hold for every well-formed run.
void check_identities(const Aggregate &a, const Denominators &dn, const char *tag) {
    char buf[320];
    auto ck = [&](bool ok, const char *what) {
        std::snprintf(buf, sizeof buf, "%s %s", tag, what);
        check(ok, buf);
    };
    ck(a.total.verify_rows == a.total.proposed + a.total.spec_streams + a.total.plain_streams,
       "I1 verify_rows == proposed + spec_streams + plain_streams");
    ck(a.total.committed == a.total.accepted + a.total.rejected + a.total.all_accepted +
                                  a.total.plain_streams,
       "I2 committed == accepted + rejected + all_accepted + plain");
    ck(a.total.wasted_verify_rows == a.total.verify_rows - a.total.committed,
       "I3 wasted == verify_rows - committed");
    ck(a.total.proposed - a.total.reached == a.unv_partial_unreached,
       "I4 proposed - reached == partial_unreached");
    bool i5 = true;
    for (uint32_t d = 0; d < kDepths; ++d)
        if (a.reached_by_pos[d] - a.accepted_by_pos[d] != a.rejection_depth_hist[d])
            i5 = false;
    ck(i5, "I5 reached - accepted == rejection_depth_hist per depth");
    uint64_t sp = 0, sr = 0, sa = 0, sh = 0;
    for (uint32_t d = 0; d < kDepths; ++d) {
        sp += a.proposed_by_pos[d];
        sr += a.reached_by_pos[d];
        sa += a.accepted_by_pos[d];
        sh += a.rejection_depth_hist[d];
    }
    ck(sp + a.pos_overflow_proposed == a.total.proposed &&
           sr + a.pos_overflow_reached == a.total.reached &&
           sa + a.pos_overflow_accepted == a.total.accepted &&
           sh + a.rejection_depth_overflow == a.total.rejected,
       "I6 by_pos sums + overflow == totals");
    bool i7 = true;
    for (uint32_t d = 1; d < kDepths; ++d) {
        if (a.proposed_by_pos[d] > a.proposed_by_pos[d - 1]) i7 = false;
        if (a.reached_by_pos[d] > a.reached_by_pos[d - 1]) i7 = false;
        if (a.accepted_by_pos[d] > a.accepted_by_pos[d - 1]) i7 = false;
    }
    ck(i7, "I7 by_pos arrays are non-increasing in depth");
    bool i8 = true;
    for (uint32_t d = 0; d < kDepths; ++d) {
        if (dn.planned[d] != a.proposed_by_pos[d]) i8 = false;
        if (dn.verified[d] != a.reached_by_pos[d]) i8 = false;
        if (dn.accepted[d] != a.accepted_by_pos[d]) i8 = false;
    }
    ck(i8, "I8 ledger == telemetry by_pos denominators");
    ck(dn.rows_accepted + dn.rows_correction + dn.rows_bonus + dn.rows_early_stop +
               dn.rows_discarded == a.total.verify_rows,
       "I9 verification row classes sum to verify_rows");
    ck(dn.rows_accepted + dn.rows_correction + dn.rows_bonus == a.total.committed,
       "I10 committed rows == accepted + correction + bonus/direct rows");
    bool i11 = true;
    for (uint32_t d = 0; d < kDepths; ++d) {
        if (dn.offered[d] < dn.eligible[d] || dn.eligible[d] < dn.granted[d]) i11 = false;
        if (dn.realized[d] < dn.planned[d] || dn.planned[d] < dn.verified[d] ||
            dn.verified[d] < dn.accepted[d])
            i11 = false;
        if (dn.cut[d] != dn.realized[d] - dn.planned[d]) i11 = false;
    }
    ck(i11, "I11 offer >= eligible >= grant; realized >= planned >= verified >= accepted; "
            "realized == planned + cut");
    ck(dn.rows_accepted + dn.rows_correction + dn.rows_early_stop == a.total.proposed,
       "I12 accepted + correction + early_stop drafts == proposed (k)");
    const uint64_t s_off = sum_depth(dn.offered) + dn.ovf_offered;
    const uint64_t s_elig = sum_depth(dn.eligible) + dn.ovf_eligible;
    const uint64_t s_grant = sum_depth(dn.granted) + dn.ovf_granted;
    const uint64_t s_real = sum_depth(dn.realized) + dn.ovf_realized;
    const uint64_t s_cut = sum_depth(dn.cut) + dn.ovf_cut;
    ck(s_real >= a.total.proposed && dn.rows_ineligible == s_real - a.total.proposed &&
           dn.rows_ineligible == s_cut,
       "I13 cut/ineligible rows == realized - proposed (not in verification denominators)");
    ck(s_off == s_elig + dn.chain_offer_loss &&
           s_elig == s_grant + dn.chain_share_loss,
       "I14 offer -> eligible -> grant chain losses partition the widths");
    ck(s_grant + dn.rows_growth == s_real + dn.rows_suppressed &&
           dn.ovf_realized == dn.ovf_planned + dn.ovf_cut,
       "I15 deferred growth / suppression reconcile granted and realized; overflow partition");
    bool i16 = true;
    {
        std::array<uint64_t, kDepths> pv{}, pa{}, pp{};
        uint64_t opv = 0, opa = 0, opp = 0;
        for (const auto &kv : dn.planned_by_src) {
            for (uint32_t d = 0; d < kDepths; ++d) pp[d] += kv.second[d];
            opp += dn.ovf_planned_by_src.at(kv.first);
        }
        for (const auto &kv : dn.verified_by_src) {
            for (uint32_t d = 0; d < kDepths; ++d) pv[d] += kv.second[d];
            opv += dn.ovf_verified_by_src.at(kv.first);
        }
        for (const auto &kv : dn.accepted_by_src) {
            for (uint32_t d = 0; d < kDepths; ++d) pa[d] += kv.second[d];
            opa += dn.ovf_accepted_by_src.at(kv.first);
        }
        i16 = (pp == dn.planned && opp == dn.ovf_planned && pv == dn.verified &&
               opv == dn.ovf_verified && pa == dn.accepted && opa == dn.ovf_accepted);
    }
    ck(i16, "I16 per-source planned/verified/accepted strata partition the pooled denominators");
    ck(a.del_acc + a.del_ref + a.del_sup + a.del_una == a.total.committed,
       "I17 delivery split partitions committed tokens");
    ck(a.del_streams == a.total.spec_streams + a.total.plain_streams &&
           a.del_ref <= a.del_streams && a.del_incomplete <= a.del_streams,
       "I18 delivery stream counts and refusal bound follow completed streams");
    ck(a.del_sup == 0 || a.del_ref > 0, "I19 suppressed callbacks require a refusal in the sink");
}

Denominators denominators_of(const std::vector<Step> &run) {
    Denominators dn;
    for (const Step &s : run)
        for (const Raw &r : s.streams) accumulate(dn, derive(r));
    return dn;
}

// ---------------------------------------------------------------------------
// Deterministic bounded PRNG (used only by the synthetic selection-bias fixture)
// ---------------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return s;
    }
    double uniform() { return (double)(next() >> 11) / 9007199254740992.0; }
};

// ---------------------------------------------------------------------------
// Rolling-window floor with exact integer-ns boundary/right-limit tests and
// explicit censoring (events.md: [start,start+10s), actual delivery times,
// initial/final silence, p99 gap, maximum stall, completion).
// ---------------------------------------------------------------------------
struct Timeline {
    int64_t start_ns = 0; // active decode interval start (admission/first active)
    int64_t end_ns = 0;   // completion / active decode end
    std::vector<int64_t> t;     // delivery times, nondecreasing, inside [start,end]
    std::vector<uint32_t> tok;  // committed tokens delivered at that time
    bool completion_known = true;
};

struct WindowResult {
    bool has_complete = false;
    bool censored = false;
    bool floor_met = false;
    uint64_t min_complete = 0;
    uint64_t candidates_checked = 0;
    int64_t worst_start_ns = 0;
    bool worst_right_limit = false;
    int64_t duration_ns = 0;
    int64_t initial_silence_ns = 0;
    int64_t final_silence_ns = 0;
    int64_t max_stall_ns = 0;
    int64_t p99_gap_ns = 0;
};

WindowResult rolling_min(const Timeline &tl, int64_t window_ns) {
    WindowResult w;
    const int64_t W = window_ns;
    const size_t n = tl.t.size();
    w.duration_ns = tl.end_ns - tl.start_ns;
    w.censored = !tl.completion_known || w.duration_ns < W;
    if (n) {
        w.initial_silence_ns = tl.t.front() - tl.start_ns;
        w.final_silence_ns = tl.end_ns - tl.t.back();
    } else {
        w.initial_silence_ns = w.duration_ns;
        w.final_silence_ns = w.duration_ns;
    }
    std::vector<int64_t> gaps;
    if (n == 0) {
        gaps.push_back(w.duration_ns);
    } else {
        gaps.push_back(w.initial_silence_ns);
        for (size_t i = 1; i < n; ++i) gaps.push_back(tl.t[i] - tl.t[i - 1]);
        gaps.push_back(w.final_silence_ns);
    }
    for (int64_t g : gaps)
        if (g > w.max_stall_ns) w.max_stall_ns = g;
    {
        std::vector<int64_t> sorted = gaps;
        std::sort(sorted.begin(), sorted.end());
        const uint64_t N = sorted.size();
        uint64_t rank = (99ull * N + 99ull) / 100ull; // ceil(0.99 N), nearest-rank
        if (rank < 1ull) rank = 1ull;
        if (rank > N) rank = N;
        w.p99_gap_ns = sorted[rank - 1];
    }
    if (W > 0 && tl.end_ns >= tl.start_ns && w.duration_ns >= W) {
        w.has_complete = true;
        std::vector<std::pair<int64_t, bool>> cand; // (start_ns, is_right_limit)
        auto add_candidate = [&](int64_t s, bool right_limit) {
            if (s < tl.start_ns) return;
            if (s > tl.end_ns) return;
            const int64_t room = tl.end_ns - s;
            if (right_limit) {
                // window [s+eps, s+W+eps) lies inside active interval iff s+W < end
                if (room <= W) return;
            } else {
                // window [s, s+W) lies inside active interval iff s+W <= end
                if (room < W) return;
            }
            cand.push_back({s, right_limit});
        };
        add_candidate(tl.start_ns, false);
        add_candidate(tl.end_ns - W, false);
        for (size_t j = 0; j < n; ++j) {
            const int64_t tj = tl.t[j];
            if (tj < tl.start_ns || tj > tl.end_ns) continue;
            add_candidate(tj, false);
            add_candidate(tj, true);
        }
        std::sort(cand.begin(), cand.end());
        cand.erase(std::unique(cand.begin(), cand.end()), cand.end());
        bool first = true;
        uint64_t best = 0;
        for (const auto &c : cand) {
            const int64_t s = c.first;
            const bool right = c.second;
            uint64_t acc = 0;
            for (size_t i = 0; i < n; ++i) {
                const int64_t ti = tl.t[i];
                if (right) {
                    if (ti > s && ti - s <= W) acc += tl.tok[i];
                } else {
                    if (ti >= s && ti - s < W) acc += tl.tok[i];
                }
            }
            ++w.candidates_checked;
            if (first || acc < best) {
                first = false;
                best = acc;
                w.min_complete = acc;
                w.worst_start_ns = s;
                w.worst_right_limit = right;
            }
        }
    }
    w.floor_met = w.has_complete && !w.censored && w.min_complete >= 400;
    return w;
}

// ---------------------------------------------------------------------------
// Solver: commits c >= X*b*r; constant depth survival expected commits
// 1 + s + s^2 + ... + s^K; phase-only speedup 1/(1-f+f/s+h).
// ---------------------------------------------------------------------------
double expected_commits(const std::vector<double> &s) {
    double prod = 1.0, sum = 0.0;
    for (double sd : s) {
        prod *= sd;
        sum += prod;
    }
    return 1.0 + sum;
}

double s_min_constant(uint32_t K, double c_req) {
    if (c_req <= 1.0) return 0.0;
    if (c_req >= double(K) + 1.0) return 1.0;
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        std::vector<double> prof(K, mid);
        if (expected_commits(prof) < c_req) lo = mid;
        else hi = mid;
    }
    return hi;
}

double phase_speedup(double f, double s, double h) {
    return 1.0 / (1.0 - f + f / s + h);
}

// Returns required phase speed s (or -1 if infeasible for any finite s).
double phase_required_s(double f, double X, double h) {
    const double denom = 1.0 / X - 1.0 + f - h;
    if (denom <= 0.0) return -1.0;
    return f / denom;
}

// ---------------------------------------------------------------------------
// Report helpers
// ---------------------------------------------------------------------------

void print_source_strata(const Denominators &dn, const char *tag) {
    std::printf("  per-source depth-conditioned survival %s:\n", tag);
    std::printf("    %-9s %-4s %9s %9s %10s\n", "source", "d", "planned", "verified",
                "accepted");
    const std::array<uint64_t, kDepths> zeros{};
    for (const auto &kv : dn.planned_by_src) {
        const auto vi = dn.verified_by_src.find(kv.first);
        const auto ai = dn.accepted_by_src.find(kv.first);
        const auto &ver = vi == dn.verified_by_src.end() ? zeros : vi->second;
        const auto &acc = ai == dn.accepted_by_src.end() ? zeros : ai->second;
        const char *nm = source_name(static_cast<Source>(kv.first));
        bool any = false;
        for (uint32_t d = 0; d < kDepths; ++d) {
            if (kv.second[d] || ver[d] || acc[d]) {
                any = true;
                std::printf("    %-9s %-4u %9llu %9llu %9llu %s\n", nm, d,
                            (unsigned long long)kv.second[d],
                            (unsigned long long)ver[d], (unsigned long long)acc[d],
                            ver[d] ? "" : "(no verified denominator)");
            }
        }
        const uint64_t op = dn.ovf_planned_by_src.at(kv.first);
        const uint64_t ov = dn.ovf_verified_by_src.at(kv.first);
        const uint64_t oa = dn.ovf_accepted_by_src.at(kv.first);
        if (op || ov || oa) {
            any = true;
            std::printf("    %-9s %-4s %9llu %9llu %9llu overflow\n", nm, ">=16",
                        (unsigned long long)op, (unsigned long long)ov,
                        (unsigned long long)oa);
        }
        if (!any) std::printf("    %-9s (no rows)\n", nm);
    }
}

// ---------------------------------------------------------------------------
// Independent contract oracle (a110 rules; synthetic tape decisions)
// ---------------------------------------------------------------------------
struct Expect {
    Outcome outcome = Outcome::Plain;
    Stop stop = Stop::None;
    uint32_t K = 0, M = 0, reached = 0, accepted = 0, rejected = 0, correction = 0,
             bonus = 0, direct = 0, discarded = 0, commits = 0, unused = 0,
             cut = 0, suppressed = 0;
};

Expect oracle_counts(uint32_t k, uint32_t a, bool rejected, bool stopped, Stop stop) {
    Expect e;
    e.K = k;
    e.M = k + 1u;
    if (k == 0) {
        e.outcome = Outcome::Plain;
        e.direct = 1;
        e.commits = 1;
        e.unused = 0;
        e.stop = Stop::None;
        return e;
    }
    if (rejected) {
        e.outcome = Outcome::Rejected;
        e.accepted = a;
        e.rejected = 1;
        e.correction = 1;
        e.reached = a + 1u;
        e.commits = a + 1u;
        e.discarded = k - a - 1u;
        e.unused = k - a;
        e.stop = stop;
        return e;
    }
    if (stopped) {
        e.outcome = Outcome::Truncated;
        e.accepted = a;
        e.reached = a;
        e.commits = a;
        e.discarded = k - a;
        e.unused = k + 1u - a;
        e.stop = stop == Stop::None ? Stop::Budget : stop;
        return e;
    }
    e.outcome = Outcome::AllAccepted;
    e.accepted = k;
    e.reached = k;
    e.bonus = 1;
    e.commits = k + 1u;
    e.discarded = 0;
    e.unused = 0;
    e.stop = stop == Stop::Eos ? Stop::Eos : Stop::None;
    return e;
}

void check_expect(const Raw &r, const Expect &e, const char *tag) {
    const Rec d = derive(r);
    char buf[320];
    auto eq = [&](bool ok, const char *what) {
        std::snprintf(buf, sizeof buf, "%s %s", tag, what);
        check(ok, buf);
    };
    eq(d.outcome == e.outcome, "outcome");
    eq(d.stop == e.stop, "stop");
    eq(d.K == e.K && d.M == e.M, "K/M");
    eq(d.reached == e.reached, "reached");
    eq(d.accepted == e.accepted, "accepted");
    eq(d.rejected_count == e.rejected, "rejected");
    eq(d.correction == e.correction, "correction");
    eq(d.bonus == e.bonus, "bonus");
    eq(d.direct == e.direct, "direct");
    eq(d.discarded == e.discarded, "discarded");
    eq(d.committed == e.commits, "commits");
    eq(d.unused == e.unused, "unused");
    eq(d.cut == e.cut, "cut");
    eq(d.suppressed == e.suppressed, "suppressed");
    check_rec_contract(d, tag);
    std::vector<Step> run(1);
    run[0].streams.push_back(r);
    const Aggregate ag = fold(run);
    const Denominators dn = denominators_of(run);
    check_identities(ag, dn, tag);
}

} // namespace

// ===========================================================================
int main(int argc, char **argv) {
    const char *outdir = ".";
    bool mutant_mode = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--mutant") == 0) mutant_mode = true;
        else outdir = argv[i];
    }
    if (mutant_mode) {
        section("MUTANT negative control");
        // Deliberate bug: double-count the EOS bonus token in a bonus-EOS case.
        Raw r;
        r.slot = 0;
        r.gen = 1;
        r.source = Source::Suffix;
        r.offer = r.eligible = r.grant = r.realized = 3;
        r.plan_cap = 3;
        r.accepted = 3;
        r.stop = Stop::Eos; // all accepted, bonus token is EOS
        Rec d = derive(r);
        d.committed += 1; // double count
        check_rec_contract(d, "bonus-EOS-mutant");
        return g_failed == 0 ? 0 : 1;
    }

    std::printf("A2/D136 exact depth-conditioned survival denominators + count contract\n");
    std::printf("no upstream code executed; rules transcribed from pinned sources\n");
    std::printf("pinned constants: kMaxK=%u kMaxSlots=%u kMaxSlotGens=%u kSpecMaxDrafts=%u "
                "kSpecMaxRows=%u kSpecBatchRows=%u\n",
                kMaxK, kMaxSlots, kMaxSlotGens, kSpecMaxDrafts, kSpecMaxRows, kSpecBatchRows);
    std::printf("  kMtpBlock=%u kDspine2Block=%u kDspine2HybridMaxRows=%u kMaxDraftBlock=%u "
                "kSuffixLimit=%u spec_max_active=%u spec_multi_k=%u min_cum_prob=%.2f\n",
                kMtpBlock, kDspine2Block, kDspine2HybridMaxRows, kMaxDraftBlock, kSuffixLimit,
                kSpecMaxActive, kSpecMultiK, double(kDspine2MinCumProb));

    struct SolveRow {
        double X, b, r, c_req, s_min, r_max_at_max;
        uint32_t K;
        bool feasible;
    };
    struct GroundRow {
        std::string label;
        double rate, target, x_req;
    };
    std::vector<SolveRow> solve_rows;
    std::vector<GroundRow> ground_rows;
    double c2_steady_min = 0.0, c2_bursty_min = 0.0;
    double floor_c_rate = 0.0, floor_c_window = 0.0;
    uint64_t c1_suppressed = 0, c1_ineligible = 0, c1b_suppressed = 0;
    uint64_t c7_pooled_depth0_verified = 0, c7_pooled_depth0_accepted = 0;
    uint64_t c7_dspark_depth0_verified = 0, c7_dspark_depth0_accepted = 0;
    uint64_t contract_prefix_cases = 0, contract_stop_cases = 0;

    // ---------------------------------------------------------------- A ----
    section("A. actual count contract: prefixes, EOS, censoring, mixed eligibility, delivery");
    {
        uint64_t cases = 0;
        for (uint32_t k = 0; k <= kMaxK; ++k) {
            for (uint32_t a = 0; a <= k; ++a) {
                char tag[160];
                Raw base;
                base.slot = 0;
                base.gen = 1;
                base.greedy = true;
                base.source = Source::DSpine2;
                base.offer = base.eligible = base.grant = base.realized = k;
                base.plan_cap = k;

                // Normal prefix a: rejection at a if a<k, else all accepted + bonus.
                {
                    Raw r = base;
                    r.accepted = a;
                    r.rejected = (a < k);
                    const Expect e = oracle_counts(k, a, a < k, false, Stop::None);
                    std::snprintf(tag, sizeof tag, "A normal k=%u a=%u", k, a);
                    check_expect(r, e, tag);
                    ++cases;
                    ++contract_prefix_cases;
                }
                // EOS as the rejecting correction at depth a (a < k): counted once.
                if (a < k) {
                    Raw r = base;
                    r.accepted = a;
                    r.rejected = true;
                    r.stop = Stop::Eos;
                    const Expect e = oracle_counts(k, a, true, false, Stop::Eos);
                    std::snprintf(tag, sizeof tag, "A correction-eos k=%u a=%u", k, a);
                    check_expect(r, e, tag);
                    ++cases;
                    ++contract_stop_cases;
                }
                // EOS as the bonus token when all k accepted (a == k); k=0 is direct.
                if (a == k) {
                    Raw r = base;
                    r.accepted = k;
                    r.rejected = false;
                    r.stop = Stop::Eos;
                    const Expect e = oracle_counts(k, k, false, false, Stop::Eos);
                    std::snprintf(tag, sizeof tag, "A bonus-eos k=%u a=%u", k, a);
                    check_expect(r, e, tag);
                    ++cases;
                    ++contract_stop_cases;
                }
                // EOS on an accepted draft at depth a (a >= 1): no bonus, no rejection.
                if (a >= 1) {
                    Raw r = base;
                    r.accepted = a;
                    r.stopped = true;
                    r.stop = Stop::Eos;
                    const Expect e = oracle_counts(k, a, false, true, Stop::Eos);
                    std::snprintf(tag, sizeof tag, "A accept-eos k=%u a=%u", k, a);
                    check_expect(r, e, tag);
                    ++cases;
                    ++contract_stop_cases;

                    // Budget-boundary censor: same unobserved depths, no rejection.
                    Raw b = base;
                    b.accepted = a;
                    b.stopped = true;
                    b.stop = Stop::Budget;
                    const Expect eb = oracle_counts(k, a, false, true, Stop::Budget);
                    std::snprintf(tag, sizeof tag, "A budget-censor k=%u a=%u", k, a);
                    check_expect(b, eb, tag);
                    ++cases;
                    ++contract_stop_cases;
                }
            }
        }
        std::printf("  exhaustive prefix/stop contract cases: %llu (prefix=%llu, eos/censor=%llu), "
                    "all against a110 formulas\n",
                    (unsigned long long)cases, (unsigned long long)contract_prefix_cases,
                    (unsigned long long)contract_stop_cases);
        check(cases == 578, "A exhaustive contract case count");
    }
    {
        // a110 CSV budget-cut rows: offer 512, left = 1..4 -> rows=left, k=left-1,
        // realized=512, cut=512-k; all k drafts accepted including the bonus row.
        uint64_t cut_checks = 0;
        for (uint32_t k = 0; k <= 8; ++k) {
            for (uint32_t cut = 1; cut <= 4; ++cut) {
                Raw r;
                r.slot = 0;
                r.gen = 1;
                r.source = Source::DSpine2;
                r.greedy = true;
                r.offer = r.eligible = r.grant = r.realized = k + cut;
                r.plan_cap = k;
                r.accepted = k;
                Expect e = oracle_counts(k, k, false, false, Stop::None);
                e.cut = cut;
                char tag[160];
                std::snprintf(tag, sizeof tag, "A budget-cut k=%u cut=%u", k, cut);
                check_expect(r, e, tag);
                ++cut_checks;
            }
        }
        std::printf("  budget-cut (realized - k) cases: %llu\n", (unsigned long long)cut_checks);
    }
    {
        // a110 deferred row 45: offer=3, eligible=3, grant=3, realized=5 (growth > grant).
        Raw r;
        r.slot = 0;
        r.gen = 1;
        r.source = Source::DSpine2;
        r.greedy = true;
        r.offer = r.eligible = r.grant = 3;
        r.realized = 5;
        r.plan_cap = 5;
        r.accepted = 5;
        Expect e = oracle_counts(5, 5, false, false, Stop::None);
        check_expect(r, e, "A deferred-growth offer3-realized5");
        std::vector<Step> run(1);
        run[0].streams.push_back(r);
        const Denominators dn = denominators_of(run);
        check(dn.rows_growth == 2 && dn.rows_suppressed == 0 && dn.rows_ineligible == 0,
              "A deferred growth 2 rows exceeds grant without suppression/cut");
        std::printf("  deferred growth: offer=3 eligible=3 grant=3 realized=5 -> k=5 rows=6, "
                    "growth=2, suppressed=0\n");
    }
    {
        // Drafter early stop, quota share, and plan cut all emit the same aggregate.
        auto build = [](int variant) {
            Raw x;
            x.slot = 0;
            x.gen = 1;
            x.source = Source::DSpine2;
            x.greedy = true;
            x.offer = 8;
            x.eligible = 8;
            x.grant = 8;
            x.realized = 8;
            x.plan_cap = 8;
            x.accepted = 4;
            if (variant == 0) x.realized = 4;                 // suppressed 4
            else if (variant == 1) { x.grant = 4; x.realized = 4; } // share loss 4
            else { x.plan_cap = 4; }                          // cut 4
            return x;
        };
        const auto r0 = build(0), r1 = build(1), r2 = build(2);
        std::vector<Step> s0(1), s1(1), s2(1);
        s0[0].streams.push_back(r0);
        s1[0].streams.push_back(r1);
        s2[0].streams.push_back(r2);
        const Denominators d0 = denominators_of(s0), d1 = denominators_of(s1), d2 = denominators_of(s2);
        check(canonical(fold(s0)) == canonical(fold(s1)) &&
                  canonical(fold(s1)) == canonical(fold(s2)),
              "A early-stop/share/cut variants have byte-identical aggregate");
        check(d0.rows_suppressed == 4 && d0.chain_share_loss == 0 && d0.rows_ineligible == 0,
              "A early stop shows 4 suppressed rows");
        check(d1.rows_suppressed == 0 && d1.chain_share_loss == 4 && d1.rows_ineligible == 0,
              "A quota sharing shows 4 share-loss rows");
        check(d2.rows_suppressed == 0 && d2.rows_ineligible == 4 && d2.cut[4] == 1 &&
                  d2.granted[4] == 1,
              "A plan cut shows 4 cut rows at depth >=4");
        std::printf("  early-stop/share/cut: identical aggregate; chain rows "
                    "suppressed=%llu share_loss=%llu ineligible=%llu\n",
                    (unsigned long long)d0.rows_suppressed,
                    (unsigned long long)d1.chain_share_loss,
                    (unsigned long long)d2.rows_ineligible);
    }
    {
        // Cancellation row from a110 CSV: zero rows, no one-token anchor; unknown
        // cancellation is counted separately rather than turned into a commit.
        auto build = [](bool known) {
            Raw r;
            r.slot = 0;
            r.gen = 1;
            r.source = Source::DSpine2;
            r.offer = 3;
            r.eligible = 0;
            r.grant = 0;
            r.realized = 3;
            r.plan_cap = kSpecMaxDrafts;
            r.cancelled = true;
            r.planned_known = known;
            return r;
        };
        const Raw cr = build(true);
        Expect ce;
        ce.outcome = Outcome::Cancelled;
        ce.K = 0; ce.M = 0; ce.cut = 3;
        check_expect(cr, ce, "A cancellation CSV row");
        const Raw cu = build(false);
        check_expect(cu, ce, "A cancellation unknown evidence");
        std::vector<Step> run;
        Step st;
        st.streams.push_back(cr);
        st.streams.push_back(cu);
        run.push_back(st);
        const Aggregate ag = fold(run);
        const Denominators dn = denominators_of(run);
        check(ag.total.cancelled == 2 && ag.total.verify_rows == 0 && ag.total.committed == 0 &&
                  ag.total.proposed == 0 && ag.unv_cancelled_streams == 2 &&
                  ag.unv_cancelled_unknown == 1 && ag.total.decode_steps == 0,
              "A cancelled slots have zero rows/commits and unknown flagged separately");
        check(dn.planned[0] == 0 && dn.verified[0] == 0 && dn.accepted[0] == 0 &&
                  dn.rows_ineligible == 0,
              "A cancelled slots contribute no verification denominators");
        check_identities(ag, dn, "A cancel-step");
        std::printf("  cancellation: offer=3 eligible=0 grant=0 realized=3 -> k=0 rows=0 "
                    "commits=0 cut=3 (no anchor); unknown=%llu\n",
                    (unsigned long long)ag.unv_cancelled_unknown);
    }
    {
        // Mixed eligibility in one step: eligible learned/suffix/plain, cancelled,
        // failed capacity error (zero rows), budget cut, deferred growth/early stop,
        // EOS kinds and refusal latching across slots in one sink.
        Step st;
        auto mk = [&](uint32_t slot, Source src, uint32_t offer, uint32_t eligible,
                      uint32_t grant, uint32_t realized, uint32_t cap) {
            Raw r;
            r.slot = slot;
            r.gen = 1;
            r.source = src;
            r.greedy = true;
            r.offer = offer;
            r.eligible = eligible;
            r.grant = grant;
            r.realized = realized;
            r.plan_cap = cap;
            return r;
        };
        Raw r0 = mk(0, Source::DSpine2, 8, 8, 8, 8, 8);
        r0.accepted = 2; r0.rejected = true; r0.delivery = Delivery::Ack;
        Raw r1 = mk(1, Source::DSpine2, 8, 8, 8, 8, 8);
        r1.accepted = 5; r1.stopped = true; r1.stop = Stop::Eos;
        r1.delivery = Delivery::RefuseAt; r1.refuse_at = 2;
        Raw r2 = mk(2, Source::Suffix, 16, 8, 4, 8, 4);
        r2.accepted = 4; // budget cut by plan_cap=4; all accepted
        r2.delivery = Delivery::Ack;
        Raw r3 = mk(3, Source::None, 0, 0, 0, 0, kSpecMaxDrafts);
        r3.accepted = 0; r3.delivery = Delivery::NoCallback;
        Raw r4 = mk(4, Source::DSpine2, 8, 8, 8, 8, 8);
        r4.accepted = 1; r4.stopped = true; r4.stop = Stop::Budget;
        r4.delivery = Delivery::Worker;
        Raw r5 = mk(5, Source::DSpine2, 3, 0, 0, 3, kSpecMaxDrafts);
        r5.cancelled = true; r5.delivery = Delivery::Ack;
        Raw r6 = mk(6, Source::DFly, 5, 5, 3, 2, 5);
        r6.accepted = 2; r6.stopped = true; r6.stop = Stop::Eos;
        r6.delivery = Delivery::RefuseAt; r6.refuse_at = 0;
        Raw r7 = mk(7, Source::Suffix, 16, 16, 16, 16, 16);
        r7.accepted = 3; r7.rejected = true; r7.stop = Stop::Eos;
        r7.delivery = Delivery::Ack;
        st.streams = {r0, r1, r2, r3, r4, r5, r6, r7};
        std::vector<Step> run(1);
        run[0] = st;
        const Aggregate ag = fold(run);
        const Denominators dn = denominators_of(run);
        check_identities(ag, dn, "A mixed");
        check(ag.total.decode_streams == 7 && ag.total.spec_streams == 6 &&
                  ag.total.plain_streams == 1 && ag.total.verify_rows == 53 &&
                  ag.total.proposed == 46 && ag.total.reached == 19 &&
                  ag.total.accepted == 17 && ag.total.committed == 21 &&
                  ag.total.all_accepted == 1 && ag.total.rejected == 2 &&
                  ag.total.truncated == 3 && ag.total.plain == 1 &&
                  ag.total.cancelled == 1 && ag.total.failed_streams == 0,
              "A mixed eligibility totals");
        check(ag.total.wasted_verify_rows == 32, "A mixed wasted rows == 53 - 21");
        check(dn.rows_accepted + dn.rows_correction + dn.rows_early_stop == 46 &&
                  dn.rows_ineligible == 4 && dn.rows_suppressed == 1 &&
                  dn.rows_growth == 4 && dn.chain_offer_loss == 8 &&
                  dn.chain_share_loss == 6,
              "A mixed offer-chain ledger");
        check(ag.del_acc == 5 && ag.del_ref == 1 && ag.del_sup == 13 && ag.del_una == 2 &&
                  ag.del_streams == 7 && ag.del_incomplete == 6,
              "A mixed delivery split with refusal latch across slots");
        check(ag.by_s.count(7) == 1 && ag.by_s.at(7).decode_streams == 7 &&
                  ag.buckets[3].decode_streams == 7 && ag.slots.at(5).cancelled == 1,
              "A mixed concurrency bucket/slot stats");
        for (const Raw &r : st.streams) {
            char tag[160];
            std::snprintf(tag, sizeof tag, "A mixed slot %u", r.slot);
            check_rec_contract(derive(r), tag);
        }
        std::printf("  mixed eligibility: streams=7 spec=6 plain=1 rows=53 commits=21 cut=4 "
                    "suppressed=1 growth=4 cancels=1\n");
        std::printf("  delivery: ack=%llu refused=%llu suppressed=%llu unattempted=%llu "
                    "(refusal latched across later slots)\n",
                    (unsigned long long)ag.del_acc, (unsigned long long)ag.del_ref,
                    (unsigned long long)ag.del_sup, (unsigned long long)ag.del_una);

        // A zero-budget capacity error dispatches zero rows and is not an anchor.
        Raw cap_err = mk(8, Source::DSpine2, 512, 0, 0, 0, 0);
        cap_err.failed = true;
        cap_err.planned_known = false;
        std::vector<Step> crun(1);
        crun[0].streams.push_back(cap_err);
        crun[0].status = 1;
        const Aggregate cag = fold(crun);
        const Denominators cdn = denominators_of(crun);
        check(cag.total.failed_streams == 1 && cag.total.failed_steps == 1 &&
                  cag.total.verify_rows == 0 && cag.total.committed == 0 &&
                  cag.unv_failed_streams == 1 && cag.unv_failed_proposed == 0 &&
                  cag.unv_failed_rows == 0 && cag.slots.at(8).failed_streams == 1,
              "A capacity error dispatches zero rows and is not a one-token anchor");
        check_rec_contract(derive(cap_err), "A capacity-error");
        check_identities(cag, cdn, "A capacity-error");

        // A planned failed stream is kept out of verify_rows but its planned rows are
        // reported as unverified, not as a commit.
        Raw pf = mk(0, Source::DFly, 8, 8, 8, 8, 8);
        pf.failed = true;
        pf.planned_known = true;
        std::vector<Step> frun(1);
        frun[0].streams.push_back(pf);
        frun[0].status = 1;
        const Aggregate fag = fold(frun);
        const Denominators fdn = denominators_of(frun);
        check(fag.total.failed_streams == 1 && fag.total.verify_rows == 0 &&
                  fag.total.committed == 0 && fag.total.failed_steps == 1 &&
                  fag.unv_failed_streams == 1 && fag.unv_failed_proposed == 8 &&
                  fag.unv_failed_rows == 9 && fdn.planned[0] == 0,
              "A planned-failure stream is unverified, not a denominator or anchor");
        check_rec_contract(derive(pf), "A planned-fail");
        check_identities(fag, fdn, "A planned-fail");
    }
    {
        // Slot-generation cap boundary remains live (telemetry contract).
        std::vector<Step> run;
        for (uint64_t g = 1; g <= kMaxSlotGens + 1; ++g) {
            Step st;
            Raw r;
            r.slot = 0;
            r.gen = g;
            r.source = Source::DSpine2;
            r.greedy = true;
            r.offer = r.eligible = r.grant = r.realized = 0;
            r.plan_cap = 0;
            st.streams.push_back(r);
            run.push_back(st);
        }
        const Aggregate ag = fold(run);
        const Denominators dn = denominators_of(run);
        check(ag.gens.size() == kMaxSlotGens && ag.slot_gen_overflow == 1,
              "A slot-generation cap overflows by one at 257 generations");
        check_identities(ag, dn, "A gen-overflow");
    }

    // ---------------------------------------------------------------- B ----
    section("B. regression cross-checks from predecessor pinned fixtures (ma2 transcription)");
    {
        // B1: K=512 rejected at depth 500.
        Raw r;
        r.slot = 7;
        r.gen = 1;
        r.source = Source::DSpine2;
        r.greedy = true;
        r.offer = r.eligible = r.grant = r.realized = 512;
        r.plan_cap = 512;
        r.accepted = 500;
        r.rejected = true;
        std::vector<Step> run(1);
        run[0].streams.push_back(r);
        const Aggregate a = fold(run);
        const Denominators dn = denominators_of(run);
        check_identities(a, dn, "B1");
        check(a.total.proposed == 512 && a.total.reached == 501 && a.total.accepted == 500 &&
                  a.total.committed == 501 && a.total.verify_rows == 513 &&
                  a.total.wasted_verify_rows == 12 && a.max_proposed_seen == 512,
              "B1 K=512 reject@500 totals");
        check(a.pos_overflow_proposed == 496 && a.pos_overflow_reached == 485 &&
                  a.pos_overflow_accepted == 484 && a.rejection_depth_overflow == 1,
              "B1 overflow counters");
        uint64_t p16 = 0, r16 = 0, ac16 = 0;
        for (uint32_t d = 0; d < kDepths; ++d) {
            p16 += a.proposed_by_pos[d];
            r16 += a.reached_by_pos[d];
            ac16 += a.accepted_by_pos[d];
        }
        check(p16 == 16 && r16 == 16 && ac16 == 16,
              "B1 by_pos holds 16 depths; depth >=16 is countable not depth-conditioned");
        std::printf("  B1 K=512 rejected@500: proposed=%llu reached=%llu accepted=%llu "
                    "committed=%llu rows=%llu overflow=%llu/%llu/%llu\n",
                    (unsigned long long)a.total.proposed, (unsigned long long)a.total.reached,
                    (unsigned long long)a.total.accepted, (unsigned long long)a.total.committed,
                    (unsigned long long)a.total.verify_rows,
                    (unsigned long long)a.pos_overflow_proposed,
                    (unsigned long long)a.pos_overflow_reached,
                    (unsigned long long)a.pos_overflow_accepted);
    }
    {
        // B2: S=8, K=576/8 - 1 = 71 rows per stream; mixed outcomes.
        Step st;
        for (uint32_t i = 0; i < 8; ++i) {
            Raw r;
            r.slot = i;
            r.gen = 1 + (i % 4);
            r.greedy = (i % 2) == 0;
            r.source = (i % 2) ? Source::DSpine2 : Source::Suffix;
            r.offer = r.eligible = r.grant = r.realized = 71;
            r.plan_cap = 71;
            switch (i % 4) {
            case 0: r.accepted = 71; break;
            case 1: r.accepted = 70; r.rejected = true; break;
            case 2: r.accepted = 8; r.stopped = true; r.stop = Stop::Eos; break;
            default: r.accepted = 35; r.stopped = true; r.stop = Stop::Budget; break;
            }
            st.streams.push_back(r);
        }
        std::vector<Step> run(1);
        run[0] = st;
        const Aggregate a = fold(run);
        const Denominators dn = denominators_of(run);
        check_identities(a, dn, "B2");
        check(a.total.decode_streams == 8 && a.total.spec_streams == 8 &&
                  a.total.plain_streams == 0 && a.total.proposed == 568 &&
                  a.total.reached == 370 && a.total.accepted == 368 &&
                  a.total.committed == 372 && a.total.verify_rows == 8 * 72 &&
                  a.total.wasted_verify_rows == 204,
              "B2 S=8 K=71 stream/row totals");
        check(a.by_s.count(8) == 1 && a.by_s.at(8).decode_streams == 8 &&
                  a.buckets[3].decode_streams == 8,
              "B2 by_S[8] and bucket[3]");
        for (const Raw &r : st.streams) {
            char tag[160];
            std::snprintf(tag, sizeof tag, "B2 slot %u", r.slot);
            check_rec_contract(derive(r), tag);
        }
        std::printf("  B2 S=8 K=71: rows=%llu proposed=%llu reached=%llu accepted=%llu "
                    "committed=%llu wasted=%llu\n",
                    (unsigned long long)a.total.verify_rows,
                    (unsigned long long)a.total.proposed, (unsigned long long)a.total.reached,
                    (unsigned long long)a.total.accepted, (unsigned long long)a.total.committed,
                    (unsigned long long)a.total.wasted_verify_rows);
    }

    // ---------------------------------------------------------------- C ----
    section("C. counterexamples, pooled-source tests, censoring and per-source strata");
    {
        // C1: cause-blind aggregate (early stop vs quota share vs plan cut). The ledger
        // distinguishes suppressed, share-loss and cut rows; aggregate is identical.
        auto build = [](int variant) {
            Step st;
            for (uint32_t i = 0; i < 8; ++i) {
                Raw r;
                r.slot = i;
                r.gen = 1;
                r.greedy = true;
                r.source = Source::DSpine2;
                r.offer = 8;
                r.eligible = 8;
                r.grant = 8;
                r.realized = 8;
                r.plan_cap = 8;
                r.accepted = 4;
                if (variant == 0) r.realized = 4;
                else if (variant == 1) { r.grant = 4; r.realized = 4; }
                else r.plan_cap = 4;
                st.streams.push_back(r);
            }
            return st;
        };
        std::vector<Step> r0(1), r1(1), r2(1);
        r0[0] = build(0); r1[0] = build(1); r2[0] = build(2);
        const Aggregate a0 = fold(r0), a1 = fold(r1), a2 = fold(r2);
        check(canonical(a0) == canonical(a1) && canonical(a1) == canonical(a2),
              "C1 three causes have byte-identical aggregate");
        const Denominators d0 = denominators_of(r0), d1 = denominators_of(r1),
                            d2 = denominators_of(r2);
        check(d0.rows_suppressed == 32 && d1.rows_suppressed == 0 &&
                  d1.chain_share_loss == 32 && d2.rows_ineligible == 32,
              "C1 ledger separates suppressed/share/cut rows");
        c1_suppressed = d0.rows_suppressed;
        c1_ineligible = d2.rows_ineligible;
        check_identities(a0, d0, "C1-v0");
        check_identities(a1, d1, "C1-v1");
        check_identities(a2, d2, "C1-v2");
        std::printf("  cause-blind: identical aggregate; early stop suppressed=%llu, quota share "
                    "loss=%llu, plan cut ineligible=%llu\n",
                    (unsigned long long)d0.rows_suppressed,
                    (unsigned long long)d1.chain_share_loss,
                    (unsigned long long)d2.rows_ineligible);
    }
    {
        // C1b: proposed=0 is byte-identical for a policy cap (offer=0) and drafter backoff
        // (granted rows but zero produced), yet only the ledger sees 64 suppressed rows.
        auto build = [](bool policy) {
            Step st;
            for (uint32_t i = 0; i < 8; ++i) {
                Raw r;
                r.slot = i;
                r.gen = 1;
                r.greedy = true;
                r.source = Source::None;
                r.offer = policy ? 0u : 8u;
                r.eligible = policy ? 0u : 8u;
                r.grant = policy ? 0u : 8u;
                r.realized = 0;
                r.plan_cap = 8;
                st.streams.push_back(r);
            }
            return st;
        };
        std::vector<Step> ra(1), rb(1);
        ra[0] = build(true); rb[0] = build(false);
        check(canonical(fold(ra)) == canonical(fold(rb)),
              "C1b policy cap and drafter backoff aggregates are byte-identical");
        const Denominators da = denominators_of(ra), db = denominators_of(rb);
        check(da.rows_suppressed == 0 && db.rows_suppressed == 64,
              "C1b backoff suppresses 64 granted rows invisibly");
        check_identities(fold(ra), da, "C1b-policy");
        check_identities(fold(rb), db, "C1b-backoff");
        c1b_suppressed = db.rows_suppressed;
        std::printf("  no-offer blindness: identical aggregate; suppressed rows invisible=%llu "
                    "(policy cap=%llu)\n",
                    (unsigned long long)db.rows_suppressed,
                    (unsigned long long)da.rows_suppressed);
    }
    {
        // C2: temporal blindness and exact rolling-window floor with censoring.
        const uint32_t steps = 256, stall = 128;
        auto build = [&](bool bursty) {
            std::vector<Step> run;
            for (uint32_t t = 0; t < steps; ++t) {
                Step s;
                Raw r;
                r.slot = 3;
                r.gen = 1;
                r.greedy = true;
                bool fast = bursty ? (t >= stall) : ((t % 2) == 1);
                if (fast) {
                    r.source = Source::Suffix;
                    r.offer = r.eligible = r.grant = r.realized = 16;
                    r.plan_cap = 16;
                    r.accepted = 16; // all accepted + bonus
                } else {
                    r.source = Source::None;
                    r.offer = r.eligible = r.grant = r.realized = 0;
                    r.plan_cap = 16;
                    r.accepted = 0; // plain direct anchor
                }
                s.streams.push_back(r);
                run.push_back(s);
            }
            return run;
        };
        const auto steady = build(false), burst = build(true);
        check(canonical(fold(steady)) == canonical(fold(burst)),
              "C2 aggregate is invariant under per-slot time permutation");
        auto timeline = [&](const std::vector<Step> &run, int64_t step_ns) {
            Timeline tl;
            tl.start_ns = 0;
            tl.end_ns = int64_t(run.size()) * step_ns;
            for (size_t t = 0; t < run.size(); ++t) {
                tl.t.push_back(int64_t(t) * step_ns);
                uint32_t tok = 0;
                for (const Raw &r : run[t].streams)
                    if (r.slot == 3) tok += derive(r).committed;
                tl.tok.push_back(tok);
            }
            return tl;
        };
        const int64_t step_ns = 100'000'000;      // 0.1 s parameter, not a measurement
        const int64_t window_ns = 10'000'000'000; // 10 s
        const double T = double(step_ns) / 1e9;
        const Timeline ts = timeline(steady, step_ns);
        const Timeline tb = timeline(burst, step_ns);
        const WindowResult ws = rolling_min(ts, window_ns);
        const WindowResult wb = rolling_min(tb, window_ns);
        std::printf("  C2 steady min=%.0f bursty min=%.0f (floor 400); initial=%lld ns "
                    "final=%lld ns max_stall=%lld ns p99=%lld ns\n",
                    double(ws.min_complete), double(wb.min_complete),
                    (long long)ws.initial_silence_ns, (long long)ws.final_silence_ns,
                    (long long)ws.max_stall_ns, (long long)ws.p99_gap_ns);
        c2_steady_min = double(ws.min_complete);
        c2_bursty_min = double(wb.min_complete);
        check(ws.has_complete && ws.floor_met && ws.min_complete == 900,
              "C2 steady run meets floor with 900 tokens/window");
        check(wb.has_complete && !wb.floor_met && wb.min_complete == 100,
              "C2 bursty run violates floor with 100 tokens/window");
        check(ws.initial_silence_ns == 0 && ws.final_silence_ns == step_ns &&
                  ws.max_stall_ns == step_ns && ws.p99_gap_ns == step_ns &&
                  ws.duration_ns == int64_t(steps) * step_ns && !ws.censored,
              "C2 steady timeline silence/stall/p99/censoring");
        check(wb.candidates_checked > 0 && ws.candidates_checked > 0,
              "C2 complete window candidates checked");
        // Same mean delivery rate in both runs; only the temporal floor differs.
        uint64_t mean_s = 0, mean_b = 0;
        for (const Step &st : steady) for (const Raw &r : st.streams) mean_s += derive(r).committed;
        for (const Step &st : burst) for (const Raw &r : st.streams) mean_b += derive(r).committed;
        check(mean_s == mean_b &&
                  std::fabs(double(mean_s) / (double(steps) * T) - 90.0) < 1e-9,
              "C2 both runs have identical 90 tok/s mean but differ on window floor");
        std::printf("  C2 mean=%.1f tok/s both runs; bursty worst_start=%lld right=%d\n",
                    double(mean_s) / (double(steps) * T), (long long)wb.worst_start_ns,
                    int(wb.worst_right_limit));

        // Exact boundary/right-limit test, including right edge exclusion.
        Timeline t;
        t.start_ns = 0;
        t.end_ns = 20'000'000'001LL;
        t.t = {0, 10'000'000'000LL, 20'000'000'000LL};
        t.tok = {5, 7, 400};
        const WindowResult wr = rolling_min(t, window_ns);
        check(wr.has_complete && wr.min_complete == 5 && wr.worst_start_ns == 0 &&
                  !wr.worst_right_limit,
              "C2 boundary [0,10s) excludes token at 10s and yields 5");
        check(wr.initial_silence_ns == 0 && wr.final_silence_ns == 1 &&
                  wr.max_stall_ns == 10'000'000'000LL &&
                  wr.p99_gap_ns == 10'000'000'000LL,
              "C2 exact boundary stall/p99/silence");
        std::printf("  C2 exact [start,start+10s): boundary@0=5, right-limit@0=7, "
                    "boundary@10s=7, right-limit@10s=400; min=%llu\n",
                    (unsigned long long)wr.min_complete);

        // Initial silence inside a complete window fails the floor.
        Timeline ti;
        ti.start_ns = 0;
        ti.end_ns = 11'000'000'000LL;
        ti.t = {10'000'000'000LL};
        ti.tok = {500};
        const WindowResult wi = rolling_min(ti, window_ns);
        check(wi.has_complete && wi.initial_silence_ns == 10'000'000'000LL &&
                  wi.min_complete == 0 && !wi.floor_met,
              "C2 initial silence is inside complete window and fails floor");
        // Final silence inside a complete window fails the floor.
        Timeline tf;
        tf.start_ns = 0;
        tf.end_ns = 11'000'000'000LL;
        tf.t = {0};
        tf.tok = {500};
        const WindowResult wf = rolling_min(tf, window_ns);
        check(wf.has_complete && wf.final_silence_ns == 11'000'000'000LL &&
                  wf.min_complete == 0 && !wf.floor_met,
              "C2 final silence is inside complete window and fails floor");
        // Sessions shorter than 10 s are censored, not passes, even above 400 tokens.
        Timeline tc;
        tc.start_ns = 0;
        tc.end_ns = 5'000'000'000LL;
        tc.t = {0, 2'000'000'000LL, 5'000'000'000LL};
        tc.tok = {200, 200, 200};
        const WindowResult wc = rolling_min(tc, window_ns);
        check(!wc.has_complete && wc.censored && !wc.floor_met && wc.min_complete == 0 &&
                  wc.duration_ns == 5'000'000'000LL,
              "C2 short session is censored and cannot establish the rolling floor");
        // Unknown completion is censored even with a long active interval.
        Timeline tu;
        tu.start_ns = 0;
        tu.end_ns = 20'000'000'000LL;
        tu.t = {0, 10'000'000'000LL};
        tu.tok = {500, 500};
        tu.completion_known = false;
        const WindowResult wu = rolling_min(tu, window_ns);
        check(wu.censored && !wu.floor_met, "C2 unknown completion is censored");
        // Empty delivery timeline reports full silence and zero tokens.
        Timeline tn;
        tn.start_ns = 0;
        tn.end_ns = 10'000'000'000LL;
        const WindowResult wn = rolling_min(tn, window_ns);
        check(wn.has_complete && wn.initial_silence_ns == 10'000'000'000LL &&
                  wn.final_silence_ns == 10'000'000'000LL && wn.min_complete == 0 &&
                  wn.max_stall_ns == 10'000'000'000LL && !wn.floor_met,
              "C2 no-delivery timeline reports full silence and fails floor");
        std::printf("  C2 censoring: initial-silence min=%llu, final-silence min=%llu, "
                    "short-censored=%d, unknown-completion-censored=%d\n",
                    (unsigned long long)wi.min_complete,
                    (unsigned long long)wf.min_complete, int(wc.censored), int(wu.censored));
    }
    {
        // C3: identical headline totals, different depth structure -> different projections.
        auto build = [](int variant) {
            Step st;
            for (uint32_t i = 0; i < 4; ++i) {
                Raw r;
                r.slot = i;
                r.gen = 1;
                r.greedy = true;
                r.source = Source::DSpine2;
                r.offer = r.eligible = r.grant = r.realized = 3;
                r.plan_cap = 3;
                if (i < 2) {
                    r.accepted = 3;
                } else {
                    r.rejected = true;
                    r.accepted = (variant == 0) ? (i == 2 ? 0u : 2u) : 1u;
                }
                st.streams.push_back(r);
            }
            return st;
        };
        std::vector<Step> x(1), y(1);
        x[0] = build(0); y[0] = build(1);
        const Aggregate ax = fold(x), ay = fold(y);
        const Counts &tx = ax.total, &ty = ay.total;
        check(tx.proposed == ty.proposed && tx.reached == ty.reached &&
                  tx.accepted == ty.accepted && tx.committed == ty.committed &&
                  tx.verify_rows == ty.verify_rows &&
                  tx.wasted_verify_rows == ty.wasted_verify_rows &&
                  tx.all_accepted == ty.all_accepted && tx.rejected == ty.rejected &&
                  tx.truncated == ty.truncated && tx.plain == ty.plain &&
                  tx.decode_streams == ty.decode_streams,
              "C3 headline totals identical");
        bool differs = false;
        for (uint32_t d = 0; d < kDepths; ++d)
            if (ax.accepted_by_pos[d] != ay.accepted_by_pos[d] ||
                ax.reached_by_pos[d] != ay.reached_by_pos[d])
                differs = true;
        check(differs, "C3 by_pos denominators differ");
        std::vector<double> px, py;
        for (uint32_t d = 0; d < 3; ++d) {
            px.push_back(ax.reached_by_pos[d] ? double(ax.accepted_by_pos[d]) /
                                                    double(ax.reached_by_pos[d]) : 0.0);
            py.push_back(ay.reached_by_pos[d] ? double(ay.accepted_by_pos[d]) /
                                                    double(ay.reached_by_pos[d]) : 0.0);
        }
        std::vector<double> p1x(px.begin(), px.begin() + 1), p1y(py.begin(), py.begin() + 1);
        check(std::fabs(expected_commits(px) - expected_commits(py)) < 1e-9 &&
                  std::fabs(expected_commits(p1x) - expected_commits(p1y)) > 0.1 &&
                  ax.reached_by_pos[3] == 0 && ay.reached_by_pos[3] == 0,
              "C3 observed-depth projections agree, depth-1 projections differ, depth 3 "
              "unidentified");
        check_identities(ax, denominators_of(x), "C3-x");
        check_identities(ay, denominators_of(y), "C3-y");
        std::printf("  C3 pooled accepted/proposed=%.6f accepted/reached=%.6f; profiles "
                    "X=%.4f %.4f %.4f Y=%.4f %.4f %.4f; depth-1 projections %.4f vs %.4f\n",
                    double(tx.accepted) / double(tx.proposed),
                    double(tx.accepted) / double(tx.reached), px[0], px[1], px[2],
                    py[0], py[1], py[2], expected_commits(p1x), expected_commits(p1y));
    }
    {
        // C4: greedy and sampled streams are indistinguishable in the emitted aggregate.
        auto build = [](bool greedy) {
            Step st;
            for (uint32_t i = 0; i < 4; ++i) {
                Raw r;
                r.slot = i;
                r.gen = 1;
                r.greedy = greedy;
                r.source = Source::DSpine2;
                r.offer = r.eligible = r.grant = r.realized = 4;
                r.plan_cap = 4;
                r.accepted = 2;
                r.rejected = true;
                st.streams.push_back(r);
            }
            return st;
        };
        std::vector<Step> g(1), sm(1);
        g[0] = build(true); sm[0] = build(false);
        check(canonical(fold(g)) == canonical(fold(sm)),
              "C4 greedy and sampled aggregates are byte-identical");
        const Rec gd = derive(g[0].streams[0]);
        const Rec sd = derive(sm[0].streams[0]);
        check(gd.greedy && !sd.greedy && gd.committed == sd.committed &&
                  gd.accepted == sd.accepted && gd.M == sd.M,
              "C4 greedy flag is carried per stream but absent from every emitted count field");
        check_identities(fold(g), denominators_of(g), "C4-greedy");
        check_identities(fold(sm), denominators_of(sm), "C4-sampled");
        std::printf("  C4 greedy/sampled split is absent from every emitted count field\n");
    }
    {
        // C5: selection bias from the drafter's own early stop.
        const uint32_t streams = 64, kmax = 8;
        Rng rng(0xA2A2A2ULL);
        std::vector<double> q(streams);
        for (uint32_t i = 0; i < streams; ++i)
            q[i] = 0.30 + 0.69 * double(i) / double(streams - 1);
        Step st;
        for (uint32_t i = 0; i < streams; ++i) {
            uint32_t k = 1;
            double cum = 1.0;
            for (uint32_t j = 0; j < kmax; ++j) {
                cum *= q[i];
                if (cum < double(kDspine2MinCumProb)) break;
                k = j + 1;
            }
            Raw r;
            r.slot = i;
            r.gen = 1;
            r.greedy = true;
            r.source = Source::DSpine2;
            r.offer = r.eligible = r.grant = kmax;
            r.realized = k;
            r.plan_cap = kmax;
            uint32_t acc = 0;
            bool rejected = false;
            for (uint32_t j = 0; j < k; ++j) {
                if (rng.uniform() < q[i]) ++acc;
                else {
                    rejected = true;
                    break;
                }
            }
            r.accepted = acc;
            r.rejected = rejected;
            st.streams.push_back(r);
        }
        std::vector<Step> run(1);
        run[0] = st;
        const Aggregate a = fold(run);
        const Denominators dn = denominators_of(run);
        check_identities(a, dn, "C5");
        double true_mean_q = 0.0;
        for (double v : q) true_mean_q += v;
        true_mean_q /= double(streams);
        const double s1 = a.reached_by_pos[1] ? double(a.accepted_by_pos[1]) /
                                                    double(a.reached_by_pos[1]) : 0.0;
        const double s4 = a.reached_by_pos[4] ? double(a.accepted_by_pos[4]) /
                                                    double(a.reached_by_pos[4]) : 0.0;
        check(s1 > true_mean_q && s4 > true_mean_q + 0.05,
              "C5 survivors-only depth survival exceeds unconditional mean");
        check(dn.rows_suppressed > 0, "C5 early-stop suppression is visible only in the ledger");
        std::printf("  C5 unconditional mean=%.4f; survivor depth-1=%.4f depth-4=%.4f; "
                    "suppressed rows=%llu\n",
                    true_mean_q, s1, s4, (unsigned long long)dn.rows_suppressed);
    }
    {
        // C6: pooled-source counterexample. Swapping the drafting source leaves the
        // emitted aggregate byte-identical, yet the per-source truth and remediation
        // are opposite. Pooled depth-0 survival (0.5) hides a 0.0 source.
        auto build = [](bool swap_sources) {
            Step st;
            for (uint32_t i = 0; i < 4; ++i) {
                Raw r;
                r.slot = i;
                r.gen = 1;
                r.greedy = true;
                const bool deep = i < 2;
                r.source = (deep != swap_sources) ? Source::DSpine2 : Source::Suffix;
                r.offer = r.eligible = r.grant = r.realized = 4;
                r.plan_cap = 4;
                if (deep) r.accepted = 4;
                else {
                    r.accepted = 0;
                    r.rejected = true;
                }
                st.streams.push_back(r);
            }
            return st;
        };
        std::vector<Step> rx(1), ry(1);
        rx[0] = build(false); ry[0] = build(true);
        const Aggregate ax = fold(rx), ay = fold(ry);
        check(canonical(ax) == canonical(ay),
              "C6 swapping sources leaves aggregate byte-identical");
        check(ax.proposed_by_pos == ay.proposed_by_pos &&
                  ax.reached_by_pos == ay.reached_by_pos &&
                  ax.accepted_by_pos == ay.accepted_by_pos &&
                  ax.reached_by_pos[0] == 4 && ax.accepted_by_pos[0] == 2,
              "C6 pooled by_pos identical with depth-0 survival 0.5");
        const Denominators dx = denominators_of(rx), dy = denominators_of(ry);
        const int kd = static_cast<int>(Source::DSpine2), ks = static_cast<int>(Source::Suffix);
        check(dx.verified_by_src.at(kd)[3] == 2 && dx.accepted_by_src.at(kd)[3] == 2 &&
                  dx.verified_by_src.at(ks)[0] == 2 && dx.accepted_by_src.at(ks)[0] == 0 &&
                  dx.verified_by_src.at(ks)[1] == 0,
              "C6 run X: dspine2 survives to depth 3, suffix fails at depth 0");
        check(dy.verified_by_src.at(ks)[3] == 2 && dy.accepted_by_src.at(ks)[3] == 2 &&
                  dy.verified_by_src.at(kd)[0] == 2 && dy.accepted_by_src.at(kd)[0] == 0 &&
                  dy.verified_by_src.at(kd)[1] == 0,
              "C6 run Y: suffix survives to depth 3, dspine2 fails at depth 0");
        check_identities(ax, dx, "C6-X");
        check_identities(ay, dy, "C6-Y");
        double pooled_s0 = double(ax.accepted_by_pos[0]) / double(ax.reached_by_pos[0]);
        double src_x_ds = double(dx.accepted_by_src.at(kd)[0]) / double(dx.verified_by_src.at(kd)[0]);
        double src_x_suf = double(dx.accepted_by_src.at(ks)[0]) / double(dx.verified_by_src.at(ks)[0]);
        check(std::fabs(pooled_s0 - 0.5) < 1e-12 && src_x_ds == 1.0 && src_x_suf == 0.0,
              "C6 pooled depth-0 0.5 hides per-source 1.0 and 0.0");
        std::printf("  C6 pooled-source counterexample: byte-identical aggregate; pooled depth-0 "
                    "s=%.3f vs source s=%.1f/%.0f; remediation differs\n",
                    pooled_s0, src_x_ds, src_x_suf);
        print_source_strata(dx, "(C6 run X)");
        print_source_strata(dy, "(C6 run Y)");
    }
    {
        // C7: exhaustive per-source strata across all draft sources, mixed outcomes,
        // censoring, cuts, deferred growth, per-source overflow, plus a cancelled slot.
        Step st;
        auto add = [&](Raw r) { st.streams.push_back(r); };
        auto mk = [](uint32_t slot, Source src, uint32_t offer, uint32_t eligible,
                     uint32_t grant, uint32_t realized, uint32_t cap) {
            Raw r;
            r.slot = slot;
            r.gen = 1;
            r.greedy = true;
            r.source = src;
            r.offer = offer;
            r.eligible = eligible;
            r.grant = grant;
            r.realized = realized;
            r.plan_cap = cap;
            return r;
        };
        // DSpine2: K=8 all accepted, K=8 reject@2.
        Raw a = mk(0, Source::DSpine2, 8, 8, 8, 8, 8);
        a.accepted = 8;
        add(a);
        Raw b = mk(1, Source::DSpine2, 8, 8, 8, 8, 8);
        b.accepted = 2; b.rejected = true;
        add(b);
        // Suffix: deferred growth 5 with accepted EOS at 3; budget cut 16 -> k=4;
        // overflow K=18 all accepted.
        Raw c = mk(2, Source::Suffix, 3, 3, 3, 5, 5);
        c.accepted = 3; c.stopped = true; c.stop = Stop::Eos;
        add(c);
        Raw d = mk(3, Source::Suffix, 16, 16, 16, 16, 4);
        d.accepted = 4;
        add(d);
        Raw e = mk(9, Source::Suffix, 18, 18, 18, 18, 18);
        e.accepted = 18;
        add(e);
        // DSpark: reject@0 with correction EOS; accepted strata is all zero.
        Raw f = mk(4, Source::DSpark, 5, 5, 5, 5, 5);
        f.accepted = 0; f.rejected = true; f.stop = Stop::Eos;
        add(f);
        // DFly: early stop grant 3 realized 2, accepted EOS at 2; overflow K=20 reject@17.
        Raw g = mk(5, Source::DFly, 5, 5, 3, 2, 5);
        g.accepted = 2; g.stopped = true; g.stop = Stop::Eos;
        add(g);
        Raw h = mk(8, Source::DFly, 20, 18, 15, 20, 20);
        h.accepted = 17; h.rejected = true;
        add(h);
        // External: K=3 reject@2.
        Raw i = mk(6, Source::External, 3, 3, 3, 3, 3);
        i.accepted = 2; i.rejected = true;
        add(i);
        // Plain direct.
        Raw j = mk(7, Source::None, 0, 0, 0, 0, kSpecMaxDrafts);
        add(j);
        // Cancelled slot contributes no denominators.
        Raw k = mk(10, Source::DSpine2, 3, 0, 0, 3, kSpecMaxDrafts);
        k.cancelled = true;
        add(k);
        std::vector<Step> run(1);
        run[0] = st;
        const Aggregate ag = fold(run);
        const Denominators dn = denominators_of(run);
        check_identities(ag, dn, "C7");
        check(ag.total.decode_streams == 10 && ag.total.spec_streams == 9 &&
                  ag.total.plain_streams == 1 && ag.total.verify_rows == 83 &&
                  ag.total.proposed == 73 && ag.total.committed == 64 &&
                  ag.total.cancelled == 1 &&
                  dn.rows_ineligible == 12 && dn.rows_suppressed == 1 &&
                  dn.rows_growth == 7,
              "C7 totals/chain across sources");
        auto check_source = [&](Source src, const std::array<uint64_t, kDepths> &ep,
                                uint64_t epo, const std::array<uint64_t, kDepths> &ev,
                                uint64_t evo, const std::array<uint64_t, kDepths> &ea,
                                uint64_t eao, const char *label) {
            const int key = static_cast<int>(src);
            char buf[160];
            std::snprintf(buf, sizeof buf, "C7 %s planned array", label);
            check(dn.planned_by_src.count(key) == 1 && dn.planned_by_src.at(key) == ep &&
                      dn.ovf_planned_by_src.at(key) == epo, buf);
            std::snprintf(buf, sizeof buf, "C7 %s verified array", label);
            check(dn.verified_by_src.count(key) == 1 && dn.verified_by_src.at(key) == ev &&
                      dn.ovf_verified_by_src.at(key) == evo, buf);
            std::snprintf(buf, sizeof buf, "C7 %s accepted array", label);
            check(dn.accepted_by_src.count(key) == 1 && dn.accepted_by_src.at(key) == ea &&
                      dn.ovf_accepted_by_src.at(key) == eao, buf);
        };
        const std::array<uint64_t, kDepths> ds_p = {2,2,2,2,2,2,2,2,0,0,0,0,0,0,0,0};
        const std::array<uint64_t, kDepths> ds_v = {2,2,2,1,1,1,1,1,0,0,0,0,0,0,0,0};
        const std::array<uint64_t, kDepths> ds_a = {2,2,1,1,1,1,1,1,0,0,0,0,0,0,0,0};
        check_source(Source::DSpine2, ds_p, 0, ds_v, 0, ds_a, 0, "dspine2");
        const std::array<uint64_t, kDepths> su_p = {3,3,3,3,2,1,1,1,1,1,1,1,1,1,1,1};
        const std::array<uint64_t, kDepths> su_v = {3,3,3,2,1,1,1,1,1,1,1,1,1,1,1,1};
        check_source(Source::Suffix, su_p, 2, su_v, 2, su_v, 2, "suffix");
        const std::array<uint64_t, kDepths> dk_p = {1,1,1,1,1,0,0,0,0,0,0,0,0,0,0,0};
        const std::array<uint64_t, kDepths> dk_v = {1,0,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        const std::array<uint64_t, kDepths> zero{};
        check_source(Source::DSpark, dk_p, 0, dk_v, 0, zero, 0, "dspark");
        const std::array<uint64_t, kDepths> df_p = {2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        const std::array<uint64_t, kDepths> df_v = {2,2,1,1,1,1,1,1,1,1,1,1,1,1,1,1};
        check_source(Source::DFly, df_p, 4, df_v, 2, df_v, 1, "dfly");
        const std::array<uint64_t, kDepths> ex_p = {1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0};
        const std::array<uint64_t, kDepths> ex_v = {1,1,1,0,0,0,0,0,0,0,0,0,0,0,0,0};
        const std::array<uint64_t, kDepths> ex_a = {1,1,0,0,0,0,0,0,0,0,0,0,0,0,0,0};
        check_source(Source::External, ex_p, 0, ex_v, 0, ex_a, 0, "external");
        check(dn.planned_by_src.count(static_cast<int>(Source::None)) == 0 &&
                  dn.planned_by_src.size() == 5,
              "C7 plain source has no draft strata; cancelled slot excluded");
        // Pooled-only view hides the DSpark 0% acceptance at depth 0.
        c7_pooled_depth0_verified = ag.reached_by_pos[0];
        c7_pooled_depth0_accepted = ag.accepted_by_pos[0];
        c7_dspark_depth0_verified = dn.verified_by_src.at(static_cast<int>(Source::DSpark))[0];
        c7_dspark_depth0_accepted = dn.accepted_by_src.at(static_cast<int>(Source::DSpark))[0];
        check(c7_pooled_depth0_verified == 9 && c7_pooled_depth0_accepted == 8 &&
                  c7_dspark_depth0_verified == 1 && c7_dspark_depth0_accepted == 0,
              "C7 pooled depth-0 survival 8/9 hides DSpark 0/1");
        std::printf("  C7 per-source strata: dspine2/suffix/dspark/dfly/external checked against "
                    "explicit arrays; pooled depth0=%llu/%llu hides dspark=%llu/%llu\n",
                    (unsigned long long)c7_pooled_depth0_accepted,
                    (unsigned long long)c7_pooled_depth0_verified,
                    (unsigned long long)c7_dspark_depth0_accepted,
                    (unsigned long long)c7_dspark_depth0_verified);
        print_source_strata(dn, "(C7 all sources)");
    }

    // ---------------------------------------------------------------- D ----
    section("D. 3x and 5x: commits, verification time, phase fraction and survival");
    {
        // Solver sanity: independent geometric sum and closed-form checks.
        std::vector<double> const4(4, 0.5);
        double geom = 1.0;
        {
            double p = 1.0;
            for (int i = 0; i < 4; ++i) { p *= 0.5; geom += p; }
        }
        check(std::fabs(expected_commits(const4) - geom) < 1e-15,
              "D expected_commits matches independent geometric sum");
        double s1 = s_min_constant(4, 3.0);
        check(std::fabs(s1 - 0.741270910566) < 1e-9,
              "D s_min(K=4,c=3) matches high-precision value");
        double s2 = s_min_constant(8, 5.0);
        check(std::fabs(s2 - 0.843001777701) < 1e-9,
              "D s_min(K=8,c=5) matches high-precision value");
        double s3 = s_min_constant(2, 2.4);
        check(std::fabs(s3 - 0.784523257867) < 1e-9,
              "D s_min(K=2,c=2.4) matches high-precision value");
        // K=1 closed form: 1+s=c -> s=c-1.
        double sK1 = s_min_constant(1, 1.75);
        check(std::fabs(sK1 - 0.75) < 1e-9, "D s_min(K=1) matches closed form");
        // Residual inversion and monotonicity.
        for (uint32_t K : {2u, 4u, 8u, 16u}) {
            for (double c : {1.5, 2.4, 3.0, 4.0, 5.0, 6.0}) {
                if (c > double(K) + 1.0) continue;
                const double sreq = s_min_constant(K, c);
                std::vector<double> prof(K, sreq);
                const double achieved = expected_commits(prof);
                check(std::fabs(achieved - c) < 1e-8 && sreq >= 0.0 && sreq <= 1.0,
                      "D s_min inverts expected commits for feasible K/c");
            }
        }
        check(s_min_constant(4, 1.0) == 0.0 && s_min_constant(4, 5.0) == 1.0 &&
                  s_min_constant(4, 3.0) <= s_min_constant(4, 4.0),
              "D s_min boundaries and monotonicity");
        // Commit/time condition and phase-only condition.
        auto max_r = [](double c, double X, double b) { return c / (X * b); };
        auto speedup = [](double c, double b, double r) { return c / (b * r); };
        auto tv_max = [&](double Tb, double Tother, double c, double X, double b) {
            return Tb * max_r(c, X, b) - Tother;
        };
        check(std::fabs(speedup(4.8, 2.0, 0.8) - 3.0) < 1e-12 &&
                  std::fabs(max_r(4.8, 3.0, 2.0) - 0.8) < 1e-12 &&
                  std::fabs(speedup(5.0, 2.0, 0.8) - 3.125) < 1e-12,
              "D speedup c/(b*r) and required c=X*b*r");
        check(std::fabs(max_r(3.0, 3.0, 2.0) - 0.5) < 1e-12 &&
                  max_r(5.0, 3.0, 2.0) >= 0.8,
              "D K=2 max commits 3 makes r=0.8 infeasible at b=2; K=4 allows it");
        check(std::fabs(tv_max(1.0, 0.25, 5.0, 3.0, 2.0) - 0.5833333333333334) < 1e-12 &&
                  tv_max(1.0, 0.9, 5.0, 3.0, 2.0) < 0.0,
              "D verification time budget T_v <= T_b*c/(X*b) - T_other");
        double ph3 = phase_speedup(0.7, 21.0, 0.0);
        double req_s = phase_required_s(0.7, 3.0, 0.0);
        check(std::fabs(ph3 - 3.0) < 1e-12 && std::fabs(req_s - 21.0) < 1e-12,
              "D phase f=0.7,h=0,X=3 needs s=21");
        check(phase_required_s(0.5, 3.0, 0.0) < 0.0 &&
                  phase_required_s(0.7, 3.0, 0.05) < 0.0 &&
                  phase_speedup(0.5, 1e12, 2e-3) < 3.0,
              "D phase denominator <= 0 means infeasible for any finite speed");
        double req_s2 = phase_required_s(0.8, 3.0, 0.02);
        check(req_s2 > 0.0 && std::fabs(phase_speedup(0.8, req_s2, 0.02) - 3.0) < 1e-12,
              "D phase f=0.8,h=0.02,X=3 needs s>=7.0588");
    }
    {
        // No phase fraction is assumed: solve in units of baseline step time T_b.
        std::printf("  speedup X = c/(b*r): c candidate commits/step, b baseline commits/step,\n");
        std::printf("  r = candidate step time / baseline step time. No phase fraction assumed.\n");
        std::printf("  X-fold requires c >= X*b*r; r_max(c)=c/(X*b); max commits = K+1;\n");
        std::printf("  total verification time T_v <= T_b*c/(X*b) - T_other (T_other outside "
                    "verification).\n");
        std::printf("  phase-only: 1/(1-f+f/s+h) >= X  <=>  s >= f/(1/X - 1 + f - h), "
                    "denominator > 0.\n\n");
        std::printf("  %-4s %-6s %-6s %-9s %-4s %-12s %-9s %-14s\n", "X", "b", "r", "c_req",
                    "K", "max_commits", "s_min", "r_max@c=K+1");
        for (int xi = 0; xi < 2; ++xi) {
            const double X = xi == 0 ? 3.0 : 5.0;
            for (double b : {1.0, 2.0, 3.0, 5.0, 9.0, 17.0}) {
                for (double r : {1.0, 0.8}) {
                    for (uint32_t K : {2u, 4u, 8u}) {
                        const double c_req = X * b * r;
                        const bool feasible = c_req <= double(K) + 1.0;
                        const double sm = feasible ? s_min_constant(K, c_req) : 0.0;
                        const double r_at_max = (double(K) + 1.0) / (X * b);
                        solve_rows.push_back(
                            SolveRow{X, b, r, c_req, feasible ? sm : 0.0, r_at_max, K,
                                     feasible});
                        char smtxt[16];
                        if (feasible) std::snprintf(smtxt, sizeof smtxt, "%.5f", sm);
                        else std::snprintf(smtxt, sizeof smtxt, "infeas");
                        std::printf("  %-4.0f %-6.1f %-6.1f %-9.3f %-4u %-12u %-9s %-14.3f\n",
                                    X, b, r, c_req, K, K + 1u, smtxt, r_at_max);
                    }
                }
            }
        }
        // Verify every emitted solve row against the conditional equations.
        for (const SolveRow &s : solve_rows) {
            const double c_req = s.X * s.b * s.r;
            const bool should = c_req <= double(s.K) + 1.0;
            check(std::fabs(s.c_req - c_req) < 1e-12 && s.feasible == should &&
                      std::fabs(s.r_max_at_max - (double(s.K) + 1.0) / (s.X * s.b)) < 1e-12,
                  "D solve row satisfies c=X*b*r and feasibility K+1");
            if (s.feasible) {
                std::vector<double> prof(s.K, s.s_min);
                check(std::fabs(expected_commits(prof) - s.c_req) < 1e-8,
                      "D feasible solve row s_min inverts expected commits");
            } else {
                check(s.s_min == 0.0, "D infeasible row stores zero s_min");
            }
        }
        std::printf("\n  per-stratum baseline commitments b must be measured, not assumed 1:\n");
        std::printf("    %-26s %-10s %-12s %-16s\n", "stratum", "S", "K_b cap", "b range");
        std::printf("    %-26s %-10s %-12s %-16s\n", "dspine2 learned", "1", "8", "1..9");
        std::printf("    %-26s %-10s %-12s %-16s\n", "dspark learned", "1", "5", "1..6");
        std::printf("    %-26s %-10s %-12s %-16s\n", "learned", "2..3", "2", "1..3");
        std::printf("    %-26s %-10s %-12s %-16s\n", "learned", ">=4", "0", "1..1");
        std::printf("    %-26s %-10s %-12s %-16s\n", "suffix", "1..3", "min(n,128)", "1..129");
        std::printf("    %-26s %-10s %-12s %-16s\n", "suffix", ">=4", "16", "1..17");
        std::printf("    %-26s %-10s %-12s %-16s\n", "backed off", "any", "0 or 1 probe", "1 or 2");
        std::printf("  citations: draft_cap V/runtime_internal.hpp:657-673; defaults :1515-1530; "
                    "spec_verify_plan V/spec.cpp:202-217\n");
        std::printf("  baseline b never assumed 1: at S=8 non-suffix source cap is 0, so b=1 only "
                    "under that baseline configuration; measured b must be supplied.\n");

        std::printf("\n  required speedup for the per-session floor, from archived unqualified "
                    "client rates (not a measured win here)\n");
        struct Grounding { const char *label; double rate; double target; };
        const Grounding g[] = {
            {"solo prose (short)", 39.37, 100.0},
            {"solo repetitive edit", 90.43, 100.0},
            {"S=2 slowest prose", 22.16, 40.0},
            {"S=2 slowest edit", 16.33, 40.0},
            {"S=4 slowest prose", 13.89, 40.0},
            {"S=4 slowest edit", 10.11, 40.0},
            {"S=8 slowest prose", 8.64, 40.0},
            {"S=8 slowest edit", 6.53, 40.0},
        };
        for (const Grounding &gr : g) {
            const double xreq = gr.target / gr.rate;
            ground_rows.push_back(GroundRow{gr.label, gr.rate, gr.target, xreq});
            std::printf("    %-24s rate=%6.2f target=%5.1f  required X=%5.3f  %s\n", gr.label,
                        gr.rate, gr.target, xreq,
                        xreq > 5.0 ? "5x is NOT enough" : (xreq > 3.0 ? "3x is NOT enough" : "3x suffices"));
        }
        check(40.0 / 8.64 > 3.0 && 40.0 / 6.53 > 5.0,
              "D S=8 prose needs >3x, S=8 edit needs >5x from archived observations");
        check(std::fabs(40.0 / 8.64 - 4.6296) < 1e-3, "D grounding ratio check");
        std::printf("  at S=8 non-suffix b=1 under baseline source defaults, the floor needs "
                    "c >= %.3f (prose) and %.3f (edit) commits/step at r=1\n",
                    40.0 / 8.64, 40.0 / 6.53);

        std::printf("\n  per-stream floor (events.md): every eligible session needs >=40 "
                    "committed tok/s and >=400 tokens in every complete rolling 10 s\n");
        const double Tc = 0.1; // candidate step time parameter, not a measurement
        const uint32_t wsteps = uint32_t(std::floor(10.0 / Tc));
        const double c_rate = 40.0 * Tc;
        const double c_window = 400.0 / double(wsteps);
        floor_c_rate = c_rate;
        floor_c_window = c_window;
        check(wsteps == 100 && std::fabs(c_rate - 4.0) < 1e-9 &&
                  std::fabs(c_window - 4.0) < 1e-9 && c_window >= c_rate,
              "D per-session floor at 0.1 s step parameter");
        const uint32_t cs[8] = {5, 5, 5, 5, 5, 5, 5, 1};
        double mean = 0.0;
        for (uint32_t v : cs) mean += double(v);
        mean /= 8.0;
        check(mean >= c_window && double(cs[7]) < c_window,
              "D aggregate-feasible mix still violates per-session floor");
        std::printf("    step time %.3f s -> %u steps/window; floor needs c_i >= %.2f (rate) "
                    "and >= %.2f (window)\n", Tc, wsteps, c_rate, c_window);
        std::printf("    eight sessions c={5,5,5,5,5,5,5,1}: mean=%.3f clears aggregate target, "
                    "min=1 violates per-session floor\n", mean);
        std::printf("    binding S=8 non-suffix stratum (b=1, r=1): X=3 needs c>=3 (K>=2); "
                    "X=5 needs c>=5 (K>=4)\n");
        check(1.0 + 2.0 >= 3.0 && 1.0 + 2.0 < 5.0 && 1.0 + 4.0 >= 5.0,
              "D binding K floor for 3x/5x at b=r=1");
    }

    // ---------------------------------------------------------------- E ----
    section("E. negative controls");
    {
        // Wrong denominator 1: proposed instead of reached.
        Step st;
        for (uint32_t i = 0; i < 8; ++i) {
            Raw r;
            r.slot = i;
            r.gen = 1;
            r.greedy = true;
            r.source = Source::DSpine2;
            r.offer = r.eligible = r.grant = r.realized = 8;
            r.plan_cap = 8;
            r.accepted = (i % 2) ? 3u : 0u;
            r.rejected = true;
            st.streams.push_back(r);
        }
        std::vector<Step> run(1);
        run[0] = st;
        const Aggregate a = fold(run);
        const Denominators dn = denominators_of(run);
        check_identities(a, dn, "E1");
        double wrong1 = 0.0, right = 0.0;
        for (uint32_t d = 0; d < 8; ++d) {
            if (a.proposed_by_pos[d])
                wrong1 += double(a.accepted_by_pos[d]) / double(a.proposed_by_pos[d]);
            if (a.reached_by_pos[d])
                right += double(a.accepted_by_pos[d]) / double(a.reached_by_pos[d]);
        }
        check(std::fabs(right - wrong1) > 0.5,
              "E1 proposed-denominator changes depth survival estimate");
        std::printf("  proposed vs reached denominators: exact=%.4f wrong=%.4f\n", right, wrong1);
    }
    {
        // Wrong denominator 2: count the proposal-free bonus row as a draft position.
        Step st;
        for (uint32_t i = 0; i < 8; ++i) {
            Raw r;
            r.slot = i;
            r.gen = 1;
            r.greedy = true;
            r.source = Source::DSpine2;
            r.offer = r.eligible = r.grant = r.realized = 4;
            r.plan_cap = 4;
            r.accepted = 4;
            st.streams.push_back(r);
        }
        std::vector<Step> run(1);
        run[0] = st;
        const Aggregate aa = fold(run);
        const Denominators dan = denominators_of(run);
        check_identities(aa, dan, "E2");
        check(aa.proposed_by_pos[4] == 0 && aa.reached_by_pos[4] == 0 &&
                  aa.accepted_by_pos[4] == 0 && aa.total.verify_rows == 40 &&
                  aa.total.committed == 40,
              "E2 bonus row is excluded from every by_pos denominator");
        std::vector<double> exact4(4, 1.0), phantom5(5, 1.0);
        check(expected_commits(phantom5) > expected_commits(exact4) + 0.9,
              "E2 counting bonus as draft inflates projection");
        std::printf("  projected commits depth-4 policy: exact=%.4f bonus-counted=%.4f\n",
                    expected_commits(exact4), expected_commits(phantom5));
    }
    {
        // Wrong denominator 3: ignore the kMaxK truncation (lossless depth >=16).
        Raw deep;
        deep.slot = 0;
        deep.gen = 1;
        deep.greedy = true;
        deep.source = Source::Suffix;
        deep.offer = deep.eligible = deep.grant = deep.realized = 128;
        deep.plan_cap = 128;
        deep.accepted = 100;
        deep.rejected = true;
        std::vector<Step> run(1);
        run[0].streams.push_back(deep);
        const Aggregate ad = fold(run);
        const Denominators ddeep = denominators_of(run);
        check_identities(ad, ddeep, "E3");
        check(ad.pos_overflow_proposed == 112 && ad.pos_overflow_reached == 85 &&
                  ad.pos_overflow_accepted == 84,
              "E3 overflow counters for K=128");
        check(ddeep.ovf_offered == 112 && ddeep.ovf_eligible == 112 &&
                  ddeep.ovf_granted == 112 && ddeep.ovf_realized == 112 &&
                  ddeep.ovf_cut == 0 && ddeep.ovf_planned == 112 &&
                  ddeep.ovf_verified == 85 && ddeep.ovf_accepted == 84,
              "E3 offer/verification overflow counters match");
        std::printf("  K=128 suffix overflow: planned=%llu verified=%llu accepted=%llu "
                    "granted=%llu realized=%llu\n",
                    (unsigned long long)ad.pos_overflow_proposed,
                    (unsigned long long)ad.pos_overflow_reached,
                    (unsigned long long)ad.pos_overflow_accepted,
                    (unsigned long long)ddeep.ovf_granted,
                    (unsigned long long)ddeep.ovf_realized);
    }
    {
        // Negative control on the identity checker and on double-counting bonus EOS.
        Step st;
        Raw r;
        r.slot = 0;
        r.gen = 1;
        r.source = Source::Suffix;
        r.greedy = true;
        r.offer = r.eligible = r.grant = r.realized = 3;
        r.plan_cap = 3;
        r.accepted = 3;
        r.stop = Stop::Eos; // bonus EOS
        st.streams.push_back(r);
        std::vector<Step> run(1);
        run[0] = st;
        Aggregate broken = fold(run);
        broken.reached_by_pos[2] += 1;
        bool i5 = true;
        for (uint32_t d = 0; d < kDepths; ++d)
            if (broken.reached_by_pos[d] - broken.accepted_by_pos[d] !=
                broken.rejection_depth_hist[d])
                i5 = false;
        check(!i5, "E4 identity checker detects corrupted reached denominator");
        Rec mutant = derive(r);
        mutant.committed += 1; // double-count bonus EOS
        const bool bad_commit =
            mutant.committed == mutant.accepted + mutant.correction + mutant.bonus + mutant.direct;
        check(!bad_commit, "E4 double-counted bonus EOS is rejected by count contract");
        const Rec good = derive(r);
        check(good.bonus == 1 && good.committed == 4 && good.accepted == 3 &&
                  good.unused == 0 && good.stop == Stop::Eos,
              "E4 bonus EOS counted exactly once (k accepted + one EOS bonus)");
        // Corrected EOS at depth a<k: exactly one correction token, no bonus.
        Raw ce = r;
        ce.accepted = 1;
        ce.rejected = true;
        ce.stop = Stop::Eos;
        const Rec cd = derive(ce);
        check(cd.correction == 1 && cd.bonus == 0 && cd.committed == 2 &&
                  cd.unused == 2 && cd.outcome == Outcome::Rejected,
              "E4 correction EOS counted exactly once, no bonus");
        // Accepted EOS on last draft: k commits, no bonus, bonus row unused.
        Raw ae = r;
        ae.accepted = 3;
        ae.stopped = true;
        ae.stop = Stop::Eos;
        const Rec ader = derive(ae);
        check(ader.bonus == 0 && ader.committed == 3 && ader.accepted == 3 &&
                  ader.unused == 1 && ader.outcome == Outcome::Truncated,
              "E4 accepted EOS on last draft emits no bonus and leaves one unused row");
        std::printf("  bonus/correction/accepted EOS: commits 4/2/3; bonus 1/0/0; "
                    "unused 0/2/1; double-count mutant rejected\n");
    }

    // ---------------------------------------------------------------- F ----
    section("F. summary");
    std::printf("  checks run: %d, failed: %d\n", g_checks, g_failed);
    {
        char path[512];
        std::snprintf(path, sizeof path, "%s/summary.json", outdir);
        FILE *f = std::fopen(path, "w");
        if (!f) {
            std::printf("  FAIL could not write %s\n", path);
            return 1;
        }
        std::fprintf(f, "{\n");
        std::fprintf(f, "  \"artifact\": \"d136-denominators\",\n");
        std::fprintf(f, "  \"evidence_level\": \"L1 math + L2 synthetic fixtures\",\n");
        std::fprintf(f, "  \"upstream_code_executed\": false,\n");
        std::fprintf(f, "  \"checks\": %d,\n", g_checks);
        std::fprintf(f, "  \"failed\": %d,\n", g_failed);
        std::fprintf(f, "  \"contract_prefix_cases\": %llu,\n",
                     (unsigned long long)contract_prefix_cases);
        std::fprintf(f, "  \"contract_stop_cases\": %llu,\n",
                     (unsigned long long)contract_stop_cases);
        std::fprintf(f, "  \"invisible_to_aggregate\": [\"offer\", \"eligible\", \"grant\", "
                        "\"realized\", \"cut\", \"suppressed\", \"deferred_growth\", "
                        "\"greedy_vs_sampled\", \"per_source_by_pos\", \"depth_ge_16\", "
                        "\"initial_final_silence\", \"censoring\", \"client_receipt\"],\n");
        std::fprintf(f, "  \"c1_cause_blind\": {\"identical_aggregate\": true, "
                        "\"suppressed_rows\": %llu, \"ineligible_rows\": %llu},\n",
                     (unsigned long long)c1_suppressed, (unsigned long long)c1_ineligible);
        std::fprintf(f, "  \"c1b_no_offer\": {\"identical_aggregate\": true, "
                        "\"suppressed_rows_invisible\": %llu},\n",
                     (unsigned long long)c1b_suppressed);
        std::fprintf(f, "  \"c2_rolling_window\": {\"identical_aggregate\": true, "
                        "\"steady_min_tokens\": %.0f, \"bursty_min_tokens\": %.0f, "
                        "\"floor_tokens\": 400, \"window_ns\": 10000000000},\n",
                     c2_steady_min, c2_bursty_min);
        std::fprintf(f, "  \"c7_pooled_source\": {\"pooled_depth0_verified\": %llu, "
                        "\"pooled_depth0_accepted\": %llu, \"dspark_depth0_verified\": %llu, "
                        "\"dspark_depth0_accepted\": %llu, "
                        "\"per_source_strata\": [\"suffix\",\"external\",\"dspark\",\"dfly\","
                        "\"dspine2\"]},\n",
                     (unsigned long long)c7_pooled_depth0_verified,
                     (unsigned long long)c7_pooled_depth0_accepted,
                     (unsigned long long)c7_dspark_depth0_verified,
                     (unsigned long long)c7_dspark_depth0_accepted);
        std::fprintf(f, "  \"per_stream_floor\": {\"c_min_rate\": %.2f, "
                        "\"c_min_window\": %.2f, \"step_time_s\": 0.1},\n",
                     floor_c_rate, floor_c_window);
        std::fprintf(f, "  \"step_accounting\": {\n");
        std::fprintf(f, "    \"k_relation\": \"k = accepted + rejected + discarded\",\n");
        std::fprintf(f, "    \"commit_relation\": \"commits = accepted + correction + bonus + direct\",\n");
        std::fprintf(f, "    \"row_relation\": \"commits + unused = k + 1 for live runs; cancelled/capacity-error dispatch 0 rows and 0 commits\",\n");
        std::fprintf(f, "    \"eos_rules\": \"accepted EOS emits no bonus; correction EOS and bonus EOS count once; first mismatch is correction and later drafts are discarded\",\n");
        std::fprintf(f, "    \"offer_chain\": \"offer >= eligible >= grant; k <= realized; cut = realized - k; deferred realized may exceed grant; suppressed = max(grant - realized, 0)\",\n");
        std::fprintf(f, "    \"delivery_relation\": \"commits = ack + refused + suppressed + unattempted per rank-zero sink; refusal latches across later callbacks/slots; client receipt unknown\",\n");
        std::fprintf(f, "    \"depth_denominator\": \"reached at depth j = accepted + rejected at j; censored/unreached depths have no denominator and are never rejections\",\n");
        std::fprintf(f, "    \"per_source\": \"planned, verified, accepted by source and depth; overflow >=16 kept separately\"\n");
        std::fprintf(f, "  },\n");
        std::fprintf(f, "  \"conditional_requirements\": {\n");
        std::fprintf(f, "    \"speedup\": \"c/(b*r)\",\n");
        std::fprintf(f, "    \"commit_inequality\": \"c >= X*b*r\",\n");
        std::fprintf(f, "    \"step_time_inequality\": \"r <= c/(X*b)\",\n");
        std::fprintf(f, "    \"max_commits\": \"K + 1\",\n");
        std::fprintf(f, "    \"necessary_step_time\": \"r <= (K+1)/(X*b)\",\n");
        std::fprintf(f, "    \"verification_time_budget\": "
                        "\"T_v <= T_b*c/(X*b) - T_other\",\n");
        std::fprintf(f, "    \"constant_survival\": \"c = 1 + s + s^2 + ... + s^K\",\n");
        std::fprintf(f, "    \"phase_only\": \"1-f+f/s+h <= 1/X; s >= f/(1/X-1+f-h) if "
                        "1/X-1+f-h > 0\",\n");
        std::fprintf(f, "    \"phase_example\": {\"f\": 0.7, \"h\": 0.0, \"X\": 3, "
                        "\"s_min\": 21.0},\n");
        std::fprintf(f, "    \"phase_example_2\": {\"f\": 0.8, \"h\": 0.02, \"X\": 3, "
                        "\"s_min\": 7.058823529411767},\n");
        std::fprintf(f, "    \"parity_guard\": \"native weights, exact greedy/sampled parity, "
                        "guard active, matched histories, elapsed complete work; otherwise no "
                        "speed claim\"\n");
        std::fprintf(f, "  },\n");
        std::fprintf(f, "  \"solve\": [\n");
        for (size_t i = 0; i < solve_rows.size(); ++i) {
            const SolveRow &s = solve_rows[i];
            char sm[32];
            if (s.feasible) std::snprintf(sm, sizeof sm, "%.5f", s.s_min);
            else std::snprintf(sm, sizeof sm, "null");
            std::fprintf(f, "    {\"X\": %.0f, \"b\": %.1f, \"r\": %.1f, \"K\": %u, "
                            "\"max_commits\": %u, \"c_req\": %.3f, \"feasible\": %s, "
                            "\"s_min\": %s, \"r_max_at_max\": %.3f}%s\n",
                         s.X, s.b, s.r, s.K, s.K + 1u, s.c_req, s.feasible ? "true" : "false",
                         sm, s.r_max_at_max, i + 1 < solve_rows.size() ? "," : "");
        }
        std::fprintf(f, "  ],\n  \"required_speedup\": [\n");
        for (size_t i = 0; i < ground_rows.size(); ++i) {
            const GroundRow &gr = ground_rows[i];
            std::fprintf(f, "    {\"label\": \"%s\", \"rate_tok_s\": %.2f, "
                            "\"target_tok_s\": %.1f, \"X_req\": %.3f}%s\n",
                         gr.label.c_str(), gr.rate, gr.target, gr.x_req,
                         i + 1 < ground_rows.size() ? "," : "");
        }
        std::fprintf(f, "  ],\n  \"next_consumers\": [\"A (decode lead)\", "
                        "\"coordinator\"]\n}\n");
        std::fclose(f);
    }
    return g_failed == 0 ? 0 : 1;
}
