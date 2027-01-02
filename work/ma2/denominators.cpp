// A2 / MA2 - exact depth-conditioned survival denominators for HaloMesh speculative
// decode, identical-aggregate counterexamples, and the 3x/5x verification-time and
// minimum-conditional-survival solve.
//
// Host-only, single core, bounded, deterministic. No upstream code is compiled or
// executed: every rule below is transcribed from the pinned sources and cited as
// file:line. This program re-implements the *accounting*, not the engine.
//
// Sources (read-only):
//   V = review/reference-v8/kernels   (byte-identical to pinned/f15 base for every file
//                                      used here: spec.cpp, runtime_internal.hpp,
//                                      dspine2.cpp, engine.cpp, forward.cpp)
//   C = review/cycle/pinned/f15/candidate (instrumented arm: adds spec_telemetry.hpp and
//                                      step_profile.hpp; no decode-path change)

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
// Pinned constants
// ---------------------------------------------------------------------------
constexpr uint32_t kMaxK = 16;                 // C/.../spec_telemetry.hpp:58
constexpr uint32_t kMaxSlots = 256;            // :59
constexpr uint32_t kMaxSlotGens = 256;         // :60
constexpr uint32_t kSpecMaxDrafts = 512;       // V/.../runtime_internal.hpp:123
constexpr uint32_t kSpecMaxRows = 513;         // :124
constexpr uint32_t kSpecBatchRows = 576;       // :110
constexpr uint32_t kMtpBlock = 5;              // :69   (dspark_k default :1516)
constexpr uint32_t kDspine2Block = 8;          // :71   (dspine2_k default :1517)
constexpr uint32_t kDspine2HybridMaxRows = 16; // :86
constexpr uint32_t kMaxDraftBlock = 8;         // :102
constexpr uint32_t kSuffixLimit = 128;         // :1515
constexpr uint32_t kSpecMaxActive = 3;         // :1520
constexpr uint32_t kSpecMultiK = 2;            // :1520
constexpr double kMinCumProb = 0.30;           // :1518

enum class Outcome : uint8_t { Plain = 0, AllAccepted = 1, Rejected = 2, Truncated = 3,
                               Cancelled = 4, Failed = 5 };
enum class Stop : uint8_t { None = 0, Eos = 1, Remaining = 2, Other = 3 };
enum class Source : uint8_t { None = 0, Suffix = 1, External = 2, DSpark = 3, DFly = 4,
                             DSpine2 = 5 };

const char *outcome_name(Outcome o) {
    switch (o) {
    case Outcome::Plain: return "plain";
    case Outcome::AllAccepted: return "all_accepted";
    case Outcome::Rejected: return "rejected";
    case Outcome::Truncated: return "truncated";
    case Outcome::Cancelled: return "cancelled";
    case Outcome::Failed: return "failed";
    }
    return "?";
}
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
// Raw stream-step facts. The first block is what the pinned telemetry records
// (C/.../spec_telemetry.hpp:890-913 PendingStream). The second block is upstream
// state that no emitted field carries.
// ---------------------------------------------------------------------------
struct Raw {
    uint32_t slot = 0;
    uint64_t gen = 1;
    Source source = Source::None;
    bool greedy = true;

    // upstream offer chain (NOT in telemetry)
    uint32_t granted = 0;   // quota granted drafts        V/.../spec.cpp:1189-1192
    uint32_t produced = 0;  // drafter output after early stop  dspine2.cpp:382-421
    uint32_t plan_cap = kSpecMaxDrafts; // min(kSpecMaxRows-1, ctx_rem-1, out_rem-1)
                                        // V/.../spec.cpp:202-217

    // verify outcome
    uint32_t accepted = 0;  // accepted draft rows
    bool rejected = false;  // a draft row was verified and rejected
    bool truncated = false; // stopped without rejection (EOS / remaining)
    Stop stop = Stop::None;

    bool cancelled = false;
    bool failed = false;    // planned, never produced a verified observation
    bool planned_known = true;
    uint32_t committed_override = 0; // only for the plain path (1 token)

    uint32_t del_acc = 0, del_ref = 0, del_sup = 0, del_una = 0;
};

struct Rec {
    uint32_t slot = 0;
    uint64_t gen = 0;
    uint32_t K = 0;         // proposed
    uint32_t M = 0;         // verify_rows
    uint32_t reached = 0, accepted = 0, committed = 0;
    uint32_t reject_depth = 0;
    Outcome outcome = Outcome::Plain;
    Stop stop = Stop::None;
    Source source = Source::None;
    bool greedy = false;
    bool rollback = false;
    uint32_t wasted = 0;
    uint32_t del_acc = 0, del_ref = 0, del_sup = 0, del_una = 0;
};

// Mirrors observe_verify_decision (C/.../spec_telemetry.hpp:806-869) followed by the
// complete_stream invariants (:1601-1692) and the wasted fold (:2538-2541).
Rec derive(const Raw &r) {
    Rec d;
    d.slot = r.slot;
    d.gen = r.gen;
    d.source = r.source;
    d.greedy = r.greedy;
    const uint32_t K = std::min(r.produced, r.plan_cap);
    d.K = K;
    d.M = K + 1u;
    d.del_acc = r.del_acc;
    d.del_ref = r.del_ref;
    d.del_sup = r.del_sup;
    d.del_una = r.del_una;

    if (r.cancelled) {
        d.outcome = Outcome::Cancelled;
        if (!r.planned_known) { d.K = 0; d.M = 0; }
        return d;
    }
    if (r.failed) {
        d.outcome = Outcome::Failed;
        d.reached = d.accepted = d.committed = 0;
        d.reject_depth = 0;
        d.stop = Stop::None;
        return d;
    }
    if (K == 0u) {
        d.outcome = Outcome::Plain;
        d.reached = 0;
        d.accepted = 0;
        d.committed = std::min(r.committed_override ? r.committed_override : 1u, d.M);
        d.reject_depth = 0;
        d.stop = Stop::None;
    } else if (r.rejected) {
        const uint32_t a = std::min(r.accepted, K - 1u);
        d.accepted = a;
        d.reached = a + 1u;
        d.committed = a + 1u;
        d.reject_depth = a;
        d.outcome = Outcome::Rejected;
        d.stop = r.stop;
    } else if (!r.truncated) {
        d.accepted = K;
        d.reached = K;
        d.committed = K + 1u;
        d.reject_depth = 0;
        d.outcome = Outcome::AllAccepted;
        d.stop = (r.stop == Stop::Eos) ? Stop::Eos : Stop::None;
    } else {
        const uint32_t a = std::min(r.accepted, K);
        d.accepted = a;
        d.reached = a;
        d.committed = a;
        d.reject_depth = 0;
        d.outcome = Outcome::Truncated;
        d.stop = (r.stop == Stop::None) ? Stop::Other : r.stop;
    }
    d.rollback = d.committed < d.M;
    d.wasted = (d.M >= d.committed) ? (d.M - d.committed) : 0u;
    return d;
}

// ---------------------------------------------------------------------------
// Row ledger: every draft position plus the one proposal-free row, classified.
// ---------------------------------------------------------------------------
enum class RowClass : uint8_t {
    Accepted = 0,   // draft row verified, proposal accepted, token committed
    Correction = 1, // draft row verified, proposal rejected, residual/argmax committed
    EarlyStop = 2,  // planned, never verified (earlier rejection / EOS / remaining)
    Ineligible = 3, // produced, cut by the plan caps (rows / context / output)
    Suppressed = 4, // granted, never produced by the drafter (early stop / no match)
    Bonus = 5,      // proposal-free row that committed a pure target token
    Discarded = 6   // proposal-free row executed and rolled back
};

struct Row {
    uint32_t pos = 0;
    RowClass cls = RowClass::Accepted;
    Source src = Source::None;
};

std::vector<Row> expand_rows(const Raw &r, const Rec &d) {
    std::vector<Row> rows;
    if (d.outcome == Outcome::Cancelled || d.outcome == Outcome::Failed) return rows;
    const uint32_t K = d.K, reached = d.reached, accepted = d.accepted;
    const uint32_t top = std::max(r.granted, K);
    rows.reserve(top + 1u);
    for (uint32_t p = 0; p < top; ++p) {
        Row row;
        row.pos = p;
        row.src = d.source;
        if (p < accepted) row.cls = RowClass::Accepted;
        else if (p == accepted && d.outcome == Outcome::Rejected) row.cls = RowClass::Correction;
        else if (p >= reached && p < K) row.cls = RowClass::EarlyStop;
        else if (p < r.produced) row.cls = RowClass::Ineligible;
        else row.cls = RowClass::Suppressed;
        rows.push_back(row);
    }
    Row bonus;
    bonus.pos = K;
    bonus.src = Source::None;
    bonus.cls = (d.outcome == Outcome::AllAccepted || d.outcome == Outcome::Plain)
                    ? RowClass::Bonus
                    : RowClass::Discarded;
    rows.push_back(bonus);
    return rows;
}

// ---------------------------------------------------------------------------
// Denominators, derived from the row ledger, per source and per depth.
// ---------------------------------------------------------------------------
constexpr uint32_t kDepths = kMaxK; // by_pos arrays stop at 16 (spec_telemetry.hpp:58)

struct Denominators {
    // per depth, truncated at kMaxK exactly like the telemetry by_pos arrays
    std::array<uint64_t, kDepths> granted{}, produced{}, planned{}, verified{}, accepted{};
    uint64_t ovf_granted = 0, ovf_produced = 0, ovf_planned = 0, ovf_verified = 0,
             ovf_accepted = 0;
    // row-class census (all depths)
    uint64_t rows_accepted = 0, rows_correction = 0, rows_early_stop = 0,
             rows_ineligible = 0, rows_suppressed = 0, rows_bonus = 0, rows_discarded = 0;
    // per-source verified / accepted denominators
    std::map<int, std::array<uint64_t, kDepths>> verified_by_src, accepted_by_src,
        planned_by_src;
    std::map<int, uint64_t> ovf_verified_by_src, ovf_accepted_by_src, ovf_planned_by_src;
};

void add_at(std::array<uint64_t, kDepths> &a, uint64_t &ovf, uint32_t depth) {
    if (depth < kDepths) ++a[depth];
    else ++ovf;
}

void accumulate(Denominators &dn, const Raw &r, const Rec &d) {
    if (d.outcome == Outcome::Cancelled || d.outcome == Outcome::Failed) return;
    const int sk = static_cast<int>(d.source);
    for (uint32_t p = 0; p < r.granted; ++p) add_at(dn.granted, dn.ovf_granted, p);
    for (uint32_t p = 0; p < r.produced; ++p) add_at(dn.produced, dn.ovf_produced, p);
    for (uint32_t p = 0; p < d.K; ++p) {
        add_at(dn.planned, dn.ovf_planned, p);
        add_at(dn.planned_by_src[sk], dn.ovf_planned_by_src[sk], p);
    }
    for (uint32_t p = 0; p < d.reached; ++p) {
        add_at(dn.verified, dn.ovf_verified, p);
        add_at(dn.verified_by_src[sk], dn.ovf_verified_by_src[sk], p);
    }
    for (uint32_t p = 0; p < d.accepted; ++p) {
        add_at(dn.accepted, dn.ovf_accepted, p);
        add_at(dn.accepted_by_src[sk], dn.ovf_accepted_by_src[sk], p);
    }
    for (const Row &row : expand_rows(r, d)) {
        switch (row.cls) {
        case RowClass::Accepted: ++dn.rows_accepted; break;
        case RowClass::Correction: ++dn.rows_correction; break;
        case RowClass::EarlyStop: ++dn.rows_early_stop; break;
        case RowClass::Ineligible: ++dn.rows_ineligible; break;
        case RowClass::Suppressed: ++dn.rows_suppressed; break;
        case RowClass::Bonus: ++dn.rows_bonus; break;
        case RowClass::Discarded: ++dn.rows_discarded; break;
        }
    }
}

// ---------------------------------------------------------------------------
// Aggregate fold, mirroring SpecState::build_step (C/.../spec_telemetry.hpp:2438-2640)
// for every emitted *count* field. Phase-time fields are deliberately excluded: they
// are unmeasured here and are the only fields that could differ between two runs.
// ---------------------------------------------------------------------------
struct Counts {
    uint64_t steps = 0, decode_steps = 0, decode_streams = 0, spec_streams = 0,
             plain_streams = 0, proposed = 0, reached = 0, accepted = 0, committed = 0,
             verify_rows = 0, wasted_verify_rows = 0, all_accepted = 0, rejected = 0,
             truncated = 0, plain = 0, cancelled = 0, failed_streams = 0, failed_steps = 0;
    void add(const Counts &o) {
        steps += o.steps; decode_steps += o.decode_steps; decode_streams += o.decode_streams;
        spec_streams += o.spec_streams; plain_streams += o.plain_streams;
        proposed += o.proposed; reached += o.reached; accepted += o.accepted;
        committed += o.committed; verify_rows += o.verify_rows;
        wasted_verify_rows += o.wasted_verify_rows; all_accepted += o.all_accepted;
        rejected += o.rejected; truncated += o.truncated; plain += o.plain;
        cancelled += o.cancelled; failed_streams += o.failed_streams;
        failed_steps += o.failed_steps;
    }
};

struct SlotStats {
    uint64_t steps = 0, spec_streams = 0, plain_streams = 0, proposed = 0, reached = 0,
             accepted = 0, committed = 0, verify_rows = 0, wasted_verify_rows = 0,
             all_accepted = 0, rejected = 0, truncated = 0, plain = 0, cancelled = 0,
             failed_streams = 0;
};

uint32_t concurrency_bucket(uint32_t s) { // spec_telemetry.hpp:743-749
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

struct Aggregate {
    Counts total;
    std::array<uint64_t, kDepths> proposed_by_pos{}, reached_by_pos{}, accepted_by_pos{},
        rejection_depth_hist{};
    uint64_t pos_overflow_proposed = 0, pos_overflow_reached = 0, pos_overflow_accepted = 0;
    uint64_t rejection_depth_overflow = 0;
    uint32_t max_proposed_seen = 0;
    uint64_t inv_slot_streams = 0, inv_slot_proposed = 0, inv_slot_rows = 0;
    uint64_t inv_cap_streams = 0, inv_cap_proposed = 0, inv_cap_rows = 0, inv_cap_cancels = 0;
    uint64_t unmatched = 0, clamps = 0;
    uint64_t unv_failed_streams = 0, unv_failed_proposed = 0, unv_failed_rows = 0;
    uint64_t unv_cancelled_streams = 0, unv_cancelled_proposed = 0, unv_cancelled_rows = 0,
             unv_cancelled_unknown = 0;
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
        for (const Raw &r : step.streams) {
            const Rec d = derive(r);
            const bool valid_slot = d.slot < kMaxSlots;
            SlotStats *gen = nullptr;
            if (valid_slot) {
                auto key = std::make_pair(d.slot, d.gen);
                auto it = a.gens.find(key);
                if (it == a.gens.end()) {
                    if (a.gens.size() >= kMaxSlotGens) { ++a.slot_gen_overflow; }
                    else { gen = &a.gens[key]; }
                } else {
                    gen = &it->second;
                }
            }
            if (d.outcome == Outcome::Cancelled) {
                ++sc.cancelled;
                ++a.unv_cancelled_streams;
                if (r.planned_known) {
                    a.unv_cancelled_proposed += d.K;
                    a.unv_cancelled_rows += d.M;
                } else {
                    ++a.unv_cancelled_unknown;
                }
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
                if (gen) { ++gen->steps; ++gen->failed_streams; }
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
            a.del_acc += d.del_acc;
            a.del_ref += d.del_ref;
            a.del_sup += d.del_sup;
            a.del_una += d.del_una;
            ++a.del_streams;
            if (d.del_ref || d.del_sup || d.del_una) ++a.del_incomplete;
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

// Canonical serialization of every emitted aggregate count field.
std::string canonical(const Aggregate &a) {
    std::string s;
    s += "TOTAL{"; append_counts(s, a.total); s += "}\n";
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
                  (unsigned long long)a.rejection_depth_overflow,
                  a.max_proposed_seen);
    s += buf;
    std::snprintf(buf, sizeof buf,
                  "invalid:slot=%llu/%llu/%llu cap=%llu/%llu/%llu cancels=%llu unmatched=%llu "
                  "clamps=%llu\n",
                  (unsigned long long)a.inv_slot_streams,
                  (unsigned long long)a.inv_slot_proposed,
                  (unsigned long long)a.inv_slot_rows,
                  (unsigned long long)a.inv_cap_streams,
                  (unsigned long long)a.inv_cap_proposed,
                  (unsigned long long)a.inv_cap_rows,
                  (unsigned long long)a.inv_cap_cancels,
                  (unsigned long long)a.unmatched, (unsigned long long)a.clamps);
    s += buf;
    std::snprintf(buf, sizeof buf,
                  "unverified:failed=%llu/%llu/%llu cancelled=%llu/%llu/%llu unknown=%llu "
                  "partial=%llu/%llu\n",
                  (unsigned long long)a.unv_failed_streams,
                  (unsigned long long)a.unv_failed_proposed,
                  (unsigned long long)a.unv_failed_rows,
                  (unsigned long long)a.unv_cancelled_streams,
                  (unsigned long long)a.unv_cancelled_proposed,
                  (unsigned long long)a.unv_cancelled_rows,
                  (unsigned long long)a.unv_cancelled_unknown,
                  (unsigned long long)a.unv_partial_streams,
                  (unsigned long long)a.unv_partial_unreached);
    s += buf;
    std::snprintf(buf, sizeof buf,
                  "delivery:acc=%llu ref=%llu sup=%llu una=%llu streams=%llu incomplete=%llu\n",
                  (unsigned long long)a.del_acc, (unsigned long long)a.del_ref,
                  (unsigned long long)a.del_sup, (unsigned long long)a.del_una,
                  (unsigned long long)a.del_streams, (unsigned long long)a.del_incomplete);
    s += buf;
    for (const auto &kv : a.by_s) {
        std::snprintf(buf, sizeof buf, "byS[%u]{", kv.first);
        s += buf; append_counts(s, kv.second); s += "}\n";
    }
    for (uint32_t b = 0; b < 5; ++b) {
        std::snprintf(buf, sizeof buf, "bucket[%u]{", b);
        s += buf; append_counts(s, a.buckets[b]); s += "}\n";
    }
    for (const auto &kv : a.slots) {
        std::snprintf(buf, sizeof buf, "slot[%u]{", kv.first);
        s += buf; append_slot(s, kv.second); s += "}\n";
    }
    for (const auto &kv : a.gens) {
        std::snprintf(buf, sizeof buf, "gen[%u,%llu]{", kv.first.first,
                      (unsigned long long)kv.first.second);
        s += buf; append_slot(s, kv.second); s += "}\n";
    }
    std::snprintf(buf, sizeof buf, "gen_overflow=%llu\n", (unsigned long long)a.slot_gen_overflow);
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

// Exact identities that must hold for every well-formed run.
void check_identities(const Aggregate &a, const Denominators &dn, const char *tag) {
    char buf[256];
    // I1 verify_rows == proposed + spec_streams  (M = K + 1 per completed spec stream)
    std::snprintf(buf, sizeof buf, "%s I1 verify_rows == proposed + spec_streams", tag);
    check(a.total.verify_rows == a.total.proposed + a.total.spec_streams +
                                   a.total.plain_streams, buf);
    // I2 committed == accepted + rejected + all_accepted + plain
    std::snprintf(buf, sizeof buf, "%s I2 committed == accepted+rejected+all_accepted+plain", tag);
    check(a.total.committed == a.total.accepted + a.total.rejected + a.total.all_accepted +
                                   a.total.plain_streams, buf);
    // I3 wasted == verify_rows - committed
    std::snprintf(buf, sizeof buf, "%s I3 wasted == verify_rows - committed", tag);
    check(a.total.wasted_verify_rows == a.total.verify_rows - a.total.committed, buf);
    // I4 planned - verified == partial_unreached
    std::snprintf(buf, sizeof buf, "%s I4 proposed - reached == partial_unreached", tag);
    check(a.total.proposed - a.total.reached == a.unv_partial_unreached, buf);
    // I5 reached_by_pos[d] - accepted_by_pos[d] == rejection_depth_hist[d]
    bool i5 = true;
    for (uint32_t d = 0; d < kDepths; ++d)
        if (a.reached_by_pos[d] - a.accepted_by_pos[d] != a.rejection_depth_hist[d]) i5 = false;
    std::snprintf(buf, sizeof buf, "%s I5 reached-acc == rejection_depth_hist per depth", tag);
    check(i5, buf);
    // I6 by_pos sums + overflow == totals
    uint64_t sp = 0, sr = 0, sa = 0, sh = 0;
    for (uint32_t d = 0; d < kDepths; ++d) {
        sp += a.proposed_by_pos[d]; sr += a.reached_by_pos[d]; sa += a.accepted_by_pos[d];
        sh += a.rejection_depth_hist[d];
    }
    std::snprintf(buf, sizeof buf, "%s I6 by_pos sums + overflow == totals", tag);
    check(sp + a.pos_overflow_proposed == a.total.proposed &&
              sr + a.pos_overflow_reached == a.total.reached &&
              sa + a.pos_overflow_accepted == a.total.accepted &&
              sh + a.rejection_depth_overflow == a.total.rejected, buf);
    // I7 monotone non-increasing by_pos
    bool i7 = true;
    for (uint32_t d = 1; d < kDepths; ++d) {
        if (a.proposed_by_pos[d] > a.proposed_by_pos[d - 1]) i7 = false;
        if (a.reached_by_pos[d] > a.reached_by_pos[d - 1]) i7 = false;
        if (a.accepted_by_pos[d] > a.accepted_by_pos[d - 1]) i7 = false;
    }
    std::snprintf(buf, sizeof buf, "%s I7 by_pos arrays are non-increasing in depth", tag);
    check(i7, buf);
    // I8 the row ledger reproduces the telemetry-visible denominators exactly
    bool i8 = true;
    for (uint32_t d = 0; d < kDepths; ++d) {
        if (dn.planned[d] != a.proposed_by_pos[d]) i8 = false;
        if (dn.verified[d] != a.reached_by_pos[d]) i8 = false;
        if (dn.accepted[d] != a.accepted_by_pos[d]) i8 = false;
    }
    std::snprintf(buf, sizeof buf, "%s I8 row ledger == telemetry by_pos denominators", tag);
    check(i8, buf);
    // I9 row-class census: discarded == early_stop + discarded bonus rows
    std::snprintf(buf, sizeof buf, "%s I9 executed rows == committed + discarded", tag);
    check(dn.rows_accepted + dn.rows_correction + dn.rows_bonus + dn.rows_early_stop +
                  dn.rows_discarded ==
              a.total.verify_rows, buf);
    // I10 committed rows == accepted + correction + bonus
    std::snprintf(buf, sizeof buf, "%s I10 committed rows == accepted+correction+bonus", tag);
    check(dn.rows_accepted + dn.rows_correction + dn.rows_bonus == a.total.committed, buf);
    // I11 offered denominators are never smaller than the planned ones
    bool i11 = true;
    for (uint32_t d = 0; d < kDepths; ++d)
        if (dn.granted[d] < dn.produced[d] || dn.produced[d] < dn.planned[d] ||
            dn.planned[d] < dn.verified[d] || dn.verified[d] < dn.accepted[d])
            i11 = false;
    std::snprintf(buf, sizeof buf, "%s I11 granted >= produced >= planned >= verified >= accepted", tag);
    check(i11, buf);
    // I12 suppression and ineligibility are invisible to the emitted aggregate
    std::snprintf(buf, sizeof buf, "%s I12 suppressed+ineligible rows exist only in the ledger", tag);
    check((dn.rows_suppressed == 0 && dn.rows_ineligible == 0) ||
              (a.total.proposed == dn.rows_accepted + dn.rows_correction + dn.rows_early_stop),
          buf);
    // I13-I15 the per-source strata partition the pooled denominators exactly
    std::array<uint64_t, kDepths> psv{}, psa{}, psp{};
    uint64_t pov = 0, poa = 0, pop = 0;
    for (const auto &kv : dn.verified_by_src) {
        for (uint32_t d = 0; d < kDepths; ++d) psv[d] += kv.second[d];
        const auto o = dn.ovf_verified_by_src.find(kv.first);
        if (o != dn.ovf_verified_by_src.end()) pov += o->second;
    }
    for (const auto &kv : dn.accepted_by_src) {
        for (uint32_t d = 0; d < kDepths; ++d) psa[d] += kv.second[d];
        const auto o = dn.ovf_accepted_by_src.find(kv.first);
        if (o != dn.ovf_accepted_by_src.end()) poa += o->second;
    }
    for (const auto &kv : dn.planned_by_src) {
        for (uint32_t d = 0; d < kDepths; ++d) psp[d] += kv.second[d];
        const auto o = dn.ovf_planned_by_src.find(kv.first);
        if (o != dn.ovf_planned_by_src.end()) pop += o->second;
    }
    std::snprintf(buf, sizeof buf, "%s I13 per-source verified partitions the pooled verified", tag);
    check(psv == dn.verified && pov == dn.ovf_verified, buf);
    std::snprintf(buf, sizeof buf, "%s I14 per-source accepted partitions the pooled accepted", tag);
    check(psa == dn.accepted && poa == dn.ovf_accepted, buf);
    std::snprintf(buf, sizeof buf, "%s I15 per-source planned partitions the pooled planned", tag);
    check(psp == dn.planned && pop == dn.ovf_planned, buf);
}

Denominators denominators_of(const std::vector<Step> &run) {
    Denominators dn;
    for (const Step &s : run)
        for (const Raw &r : s.streams) accumulate(dn, r, derive(r));
    return dn;
}

// ---------------------------------------------------------------------------
// Deterministic bounded PRNG
// ---------------------------------------------------------------------------
struct Rng {
    uint64_t s;
    explicit Rng(uint64_t seed) : s(seed ? seed : 0x9e3779b97f4a7c15ULL) {}
    uint64_t next() {
        s ^= s << 13; s ^= s >> 7; s ^= s << 17;
        return s;
    }
    double uniform() { return (double)(next() >> 11) / 9007199254740992.0; }
    uint32_t below(uint32_t n) { return n ? uint32_t(next() % n) : 0u; }
};

// ---------------------------------------------------------------------------
// Rolling-window floor (events.md: [start,start+10s), boundary and right-limit tests,
// actual delivery times, initial and final silence reported separately)
// ---------------------------------------------------------------------------
// Delivery times are exact integer nanoseconds so that the boundary and
// right-limit tests are exact and independent of binary rounding of 0.1.
struct Timeline {
    std::vector<int64_t> t;     // delivery time of each step, nanoseconds
    std::vector<uint32_t> tok;  // committed tokens delivered at that step
};

struct WindowResult {
    double min_complete = 0.0;      // minimum over complete windows only
    uint32_t worst_start_step = 0;
    uint32_t complete_starts = 0;   // number of start positions inside the active interval
    double initial_silence_tokens = 0.0; // window that ends at the first delivery (censored)
    double final_partial_tokens = 0.0;   // window that starts at the last delivery (censored)
};

// A window is complete only when [start, start+W) lies inside the active decode
// interval [t_first, t_last]. Initial and final silence are reported, never folded in.
WindowResult rolling_min(const Timeline &tl, int64_t window_ns) {
    WindowResult w;
    const size_t n = tl.t.size();
    if (!n) return w;
    const int64_t t_last = tl.t.back();
    double best = -1.0;
    for (size_t j = 0; j < n; ++j) {
        if (tl.t[j] + window_ns > t_last) break; // delivery times increase
        // boundary test: the window starts exactly at a delivery (inclusive left edge)
        double acc = 0.0;
        for (size_t i = j; i < n && tl.t[i] < tl.t[j] + window_ns; ++i) acc += tl.tok[i];
        if (best < 0.0 || acc < best) { best = acc; w.worst_start_step = uint32_t(j); }
        // right-limit test: the window starts immediately after that delivery
        acc = 0.0;
        for (size_t i = j + 1; i < n && tl.t[i] <= tl.t[j] + window_ns; ++i) acc += tl.tok[i];
        if (best < 0.0 || acc < best) { best = acc; w.worst_start_step = uint32_t(j); }
        ++w.complete_starts;
    }
    w.min_complete = best < 0.0 ? 0.0 : best;
    w.initial_silence_tokens = 0.0;
    double fin = 0.0;
    for (size_t i = n - 1; i < n && tl.t[i] < t_last + window_ns; ++i) fin += tl.tok[i];
    w.final_partial_tokens = fin;
    return w;
}

// ---------------------------------------------------------------------------
// Solver
// ---------------------------------------------------------------------------
double expected_commits(const std::vector<double> &s) {
    double prod = 1.0, sum = 0.0;
    for (double sd : s) { prod *= sd; sum += prod; }
    return 1.0 + sum;
}

double s_min_constant(uint32_t K, double c_req) {
    if (c_req <= 1.0) return 0.0;
    if (c_req >= double(K) + 1.0) return 1.0;
    double lo = 0.0, hi = 1.0;
    for (int it = 0; it < 200; ++it) {
        const double mid = 0.5 * (lo + hi);
        std::vector<double> prof(K, mid);
        if (expected_commits(prof) < c_req) lo = mid; else hi = mid;
    }
    return hi;
}

// ---------------------------------------------------------------------------
// Report helpers
// ---------------------------------------------------------------------------
void print_ratio(const char *label, uint64_t num, uint64_t den) {
    std::printf("    %-34s %8llu / %8llu = %.6f\n", label, (unsigned long long)num,
                (unsigned long long)den, den ? double(num) / double(den) : 0.0);
}

// Per-source depth-conditioned survival: the stratum the pooled by_pos arrays cannot show.
void print_source_strata(const Denominators &dn, const char *tag) {
    std::printf("  per-source depth-conditioned survival %s:\n", tag);
    std::printf("    %-9s %-4s %9s %9s %10s\n", "source", "d", "verified", "accepted", "s_d");
    const std::array<uint64_t, kDepths> zeros{};
    for (const auto &kv : dn.verified_by_src) {
        const auto ai = dn.accepted_by_src.find(kv.first);
        const std::array<uint64_t, kDepths> &acc =
            (ai == dn.accepted_by_src.end()) ? zeros : ai->second;
        const char *nm = source_name(static_cast<Source>(kv.first));
        for (uint32_t d = 0; d < kDepths; ++d) {
            if (!kv.second[d] && !acc[d]) continue;
            std::printf("    %-9s %-4u %9llu %9llu %10.6f\n", nm, d,
                        (unsigned long long)kv.second[d], (unsigned long long)acc[d],
                        kv.second[d] ? double(acc[d]) / double(kv.second[d]) : 0.0);
        }
        const auto ov = dn.ovf_verified_by_src.find(kv.first);
        const auto oa = dn.ovf_accepted_by_src.find(kv.first);
        const uint64_t ovv = (ov == dn.ovf_verified_by_src.end()) ? 0 : ov->second;
        const uint64_t oaa = (oa == dn.ovf_accepted_by_src.end()) ? 0 : oa->second;
        if (ovv || oaa)
            std::printf("    %-9s %-4s %9llu %9llu %10s\n", nm, ">=16",
                        (unsigned long long)ovv, (unsigned long long)oaa, "unidentified");
    }
}

} // namespace

// ===========================================================================
int main(int argc, char **argv) {
    const char *outdir = (argc > 1) ? argv[1] : ".";
    std::printf("A2/MA2 exact depth-conditioned survival denominators\n");
    std::printf("no upstream code executed; rules transcribed from pinned sources\n");
    std::printf("pinned constants: kMaxK=%u kMaxSlots=%u kMaxSlotGens=%u kSpecMaxDrafts=%u "
                "kSpecMaxRows=%u kSpecBatchRows=%u\n",
                kMaxK, kMaxSlots, kMaxSlotGens, kSpecMaxDrafts, kSpecMaxRows, kSpecBatchRows);
    std::printf("  kMtpBlock=%u kDspine2Block=%u kDspine2HybridMaxRows=%u kMaxDraftBlock=%u "
                "kSuffixLimit=%u spec_max_active=%u spec_multi_k=%u min_cum_prob=%.2f\n",
                kMtpBlock, kDspine2Block, kDspine2HybridMaxRows, kMaxDraftBlock, kSuffixLimit,
                kSpecMaxActive, kSpecMultiK, kMinCumProb);

    // Key results, echoed to out/summary.json for the next consumer (MA1, coordinator).
    struct SolveRow {
        double X, b, r, c_req, s_min, r_at_req, r_at_max;
        uint32_t K;
        bool feasible;
    };
    struct GroundRow { std::string label; double rate, target, x_req; };
    std::vector<SolveRow> solve_rows;
    std::vector<GroundRow> ground_rows;
    double c2_steady_min = 0.0, c2_bursty_min = 0.0;
    double floor_c_rate = 0.0, floor_c_window = 0.0;
    uint64_t c1_suppressed = 0, c1_ineligible = 0, c1b_suppressed = 0;

    // ---------------------------------------------------------------- A ----
    section("A. row ledger -> exact denominators -> identities");
    {
        std::vector<Step> run;
        Step s;
        // one step, eight streams, mixed sources, verdicts and offer chains
        for (uint32_t i = 0; i < 8; ++i) {
            Raw r;
            r.slot = i;
            r.gen = 1;
            r.greedy = (i % 2) == 0;
            switch (i) {
            case 0: r.source = Source::DSpine2; r.granted = 8; r.produced = 8; r.plan_cap = 8;
                    r.accepted = 8; break;                                  // all accepted
            case 1: r.source = Source::DSpine2; r.granted = 8; r.produced = 5; r.plan_cap = 8;
                    r.accepted = 2; r.rejected = true; break;               // early stop + reject
            case 2: r.source = Source::Suffix;  r.granted = 16; r.produced = 16; r.plan_cap = 16;
                    r.accepted = 16; break;                                 // suffix all accepted
            case 3: r.source = Source::Suffix;  r.granted = 16; r.produced = 16; r.plan_cap = 16;
                    r.accepted = 4; r.rejected = true; break;
            case 4: r.source = Source::DSpine2; r.granted = 8; r.produced = 8; r.plan_cap = 3;
                    r.accepted = 3; break;                                  // plan-capped, accepted
            case 5: r.source = Source::DSpine2; r.granted = 8; r.produced = 8; r.plan_cap = 8;
                    r.accepted = 2; r.truncated = true; r.stop = Stop::Eos; break;
            case 6: r.source = Source::None;    r.granted = 0; r.produced = 0; r.plan_cap = 8;
                    r.accepted = 0; break;                                  // plain decode
            case 7: r.source = Source::DSpine2; r.granted = 8; r.produced = 8; r.plan_cap = 8;
                    r.accepted = 0; r.rejected = true; break;               // depth-0 rejection
            }
            s.streams.push_back(r);
        }
        run.push_back(s);
        const Aggregate a = fold(run);
        const Denominators dn = denominators_of(run);
        check_identities(a, dn, "A");
        std::printf("  totals: proposed=%llu reached=%llu accepted=%llu committed=%llu "
                    "verify_rows=%llu wasted=%llu\n",
                    (unsigned long long)a.total.proposed, (unsigned long long)a.total.reached,
                    (unsigned long long)a.total.accepted, (unsigned long long)a.total.committed,
                    (unsigned long long)a.total.verify_rows,
                    (unsigned long long)a.total.wasted_verify_rows);
        std::printf("  row classes: accepted=%llu correction=%llu early_stop=%llu "
                    "ineligible=%llu suppressed=%llu bonus=%llu discarded=%llu\n",
                    (unsigned long long)dn.rows_accepted, (unsigned long long)dn.rows_correction,
                    (unsigned long long)dn.rows_early_stop, (unsigned long long)dn.rows_ineligible,
                    (unsigned long long)dn.rows_suppressed, (unsigned long long)dn.rows_bonus,
                    (unsigned long long)dn.rows_discarded);
        std::printf("  per stream (outcome, source, K, M, reached, accepted, committed):\n");
        for (const Raw &r : run[0].streams) {
            const Rec d = derive(r);
            std::printf("    slot %u %-12s %-8s K=%-2u M=%-2u reached=%-2u accepted=%-2u "
                        "committed=%-2u\n",
                        d.slot, outcome_name(d.outcome), source_name(d.source), d.K, d.M,
                        d.reached, d.accepted, d.committed);
        }
        std::printf("  depth-conditioned survival s_d = accepted_by_pos[d] / reached_by_pos[d]\n");
        for (uint32_t d = 0; d < 8; ++d)
            print_ratio("s_d", a.accepted_by_pos[d], a.reached_by_pos[d]);
        std::printf("  planned->verified o_d = reached_by_pos[d] / proposed_by_pos[d]\n");
        for (uint32_t d = 0; d < 8; ++d)
            print_ratio("o_d", a.reached_by_pos[d], a.proposed_by_pos[d]);
        std::printf("  offer denominators invisible to the aggregate:\n");
        for (uint32_t d = 0; d < 8; ++d)
            std::printf("    d=%u granted=%llu produced=%llu planned=%llu verified=%llu\n", d,
                        (unsigned long long)dn.granted[d], (unsigned long long)dn.produced[d],
                        (unsigned long long)dn.planned[d], (unsigned long long)dn.verified[d]);
        check(dn.rows_suppressed > 0 && dn.rows_ineligible > 0,
              "A offer chain produced both suppressed and ineligible rows");
        print_source_strata(dn, "(section A run)");
    }

    // ---------------------------------------------------------------- B ----
    section("B. cross-checks against the pinned candidate's own expected values");
    {
        // C/runtime/tests/test_spec_telemetry.cpp:1848-1875 - K=512, rejected at depth 500
        std::vector<Step> run;
        Step s;
        Raw r;
        r.slot = 7; r.gen = 1; r.source = Source::DSpine2; r.granted = 512; r.produced = 512;
        r.plan_cap = 512; r.accepted = 500; r.rejected = true;
        s.streams.push_back(r);
        run.push_back(s);
        const Aggregate a = fold(run);
        std::printf("  B1 pinned expectation C/.../test_spec_telemetry.cpp:1848-1875 "
                    "(K=512, rejected at depth 500)\n");
        std::printf("    reproduced totals  : proposed=%llu reached=%llu accepted=%llu "
                    "committed=%llu verify_rows=%llu wasted=%llu\n",
                    (unsigned long long)a.total.proposed, (unsigned long long)a.total.reached,
                    (unsigned long long)a.total.accepted, (unsigned long long)a.total.committed,
                    (unsigned long long)a.total.verify_rows,
                    (unsigned long long)a.total.wasted_verify_rows);
        std::printf("    expected totals    : proposed=512 reached=501 accepted=500 "
                    "committed=501\n");
        std::printf("    reproduced overflow: proposed=%llu reached=%llu accepted=%llu "
                    "rejection_depth_overflow=%llu\n",
                    (unsigned long long)a.pos_overflow_proposed,
                    (unsigned long long)a.pos_overflow_reached,
                    (unsigned long long)a.pos_overflow_accepted,
                    (unsigned long long)a.rejection_depth_overflow);
        std::printf("    expected overflow  : proposed=496 reached=485 accepted=484 "
                    "rejection_depth_overflow=1\n");
        uint64_t p16 = 0, r16 = 0, a16 = 0;
        for (uint32_t d = 0; d < kDepths; ++d) {
            p16 += a.proposed_by_pos[d];
            r16 += a.reached_by_pos[d];
            a16 += a.accepted_by_pos[d];
        }
        std::printf("    by_pos[0..15] holds proposed=%llu reached=%llu accepted=%llu of "
                    "512/501/500: depth >= 16 is countable, never depth-conditioned\n",
                    (unsigned long long)p16, (unsigned long long)r16, (unsigned long long)a16);
        check(a.total.proposed == 512 && a.total.reached == 501 && a.total.accepted == 500 &&
                  a.total.committed == 501,
              "B1 K=512 reject@500 totals match the pinned expectation");
        check(a.pos_overflow_proposed == 496 && a.pos_overflow_reached == 485 &&
                  a.pos_overflow_accepted == 484 && a.rejection_depth_overflow == 1,
              "B1 overflow counters match the pinned expectation");
        const Denominators dn = denominators_of(run);
        check_identities(a, dn, "B1");
    }
    {
        // C/runtime/tests/test_spec_telemetry.cpp:1879-1930 - S=8, K = 576/8 - 1 = 71
        std::vector<Step> run;
        Step s;
        for (uint32_t i = 0; i < 8; ++i) {
            Raw r;
            r.slot = i; r.gen = 1 + (i % 4);
            r.greedy = (i % 2) == 0;
            r.source = (i % 2) ? Source::DSpine2 : Source::Suffix;
            r.granted = 71; r.produced = 71; r.plan_cap = 71;
            switch (i % 4) {
            case 0: r.accepted = 71; break;
            case 1: r.accepted = 70; r.rejected = true; break;
            case 2: r.accepted = 8; r.truncated = true; r.stop = Stop::Eos; break;
            default: r.accepted = 35; r.truncated = true; r.stop = Stop::Remaining; break;
            }
            s.streams.push_back(r);
        }
        run.push_back(s);
        const Aggregate a = fold(run);
        std::printf("  B2 pinned expectation C/.../test_spec_telemetry.cpp:1879-1930 "
                    "(S=8, K = 576/8 - 1 = 71)\n");
        std::printf("    reproduced: decode_streams=%llu spec_streams=%llu plain_streams=%llu "
                    "proposed=%llu reached=%llu accepted=%llu committed=%llu verify_rows=%llu "
                    "wasted=%llu\n",
                    (unsigned long long)a.total.decode_streams,
                    (unsigned long long)a.total.spec_streams,
                    (unsigned long long)a.total.plain_streams,
                    (unsigned long long)a.total.proposed, (unsigned long long)a.total.reached,
                    (unsigned long long)a.total.accepted, (unsigned long long)a.total.committed,
                    (unsigned long long)a.total.verify_rows,
                    (unsigned long long)a.total.wasted_verify_rows);
        std::printf("    expected  : decode_streams=8 verify_rows=576 by_S[8].decode_streams=8\n");
        if (a.by_s.count(8)) {
            std::printf("    by_S[8]   : decode_streams=%llu proposed=%llu committed=%llu; "
                        "bucket[3] (5..8 streams) decode_streams=%llu\n",
                        (unsigned long long)a.by_s.at(8).decode_streams,
                        (unsigned long long)a.by_s.at(8).proposed,
                        (unsigned long long)a.by_s.at(8).committed,
                        (unsigned long long)a.buckets[3].decode_streams);
        }
        check(a.total.decode_streams == 8 && a.total.verify_rows == 8 * 72,
              "B2 S=8 K=71 stream and row totals");
        check(a.by_s.count(8) == 1 && a.by_s.at(8).decode_streams == 8,
              "B2 by_S[8] bucket");
        const Denominators dn = denominators_of(run);
        check_identities(a, dn, "B2");
    }

    // ---------------------------------------------------------------- C ----
    section("C. counterexamples with identical aggregate telemetry");
    {
        // C1: three different suppression causes, byte-identical aggregate
        auto build = [](int variant) {
            std::vector<Step> run;
            Step s;
            for (uint32_t i = 0; i < 8; ++i) {
                Raw r;
                r.slot = i; r.gen = 1; r.greedy = true; r.source = Source::DSpine2;
                r.accepted = 4;
                switch (variant) {
                case 0: r.granted = 8; r.produced = 4; r.plan_cap = 8; break; // drafter early stop
                case 1: r.granted = 4; r.produced = 4; r.plan_cap = 8; break; // quota cap
                default: r.granted = 8; r.produced = 8; r.plan_cap = 4; break;// plan cap (ctx/out)
                }
                s.streams.push_back(r);
            }
            run.push_back(s);
            return run;
        };
        const auto r0 = build(0), r1 = build(1), r2 = build(2);
        const Aggregate a0 = fold(r0), a1 = fold(r1), a2 = fold(r2);
        const std::string c0 = canonical(a0), c1 = canonical(a1), c2 = canonical(a2);
        check(c0 == c1 && c1 == c2, "C1 aggregates are byte-identical across three causes");
        const Denominators d0 = denominators_of(r0), d1 = denominators_of(r1),
                            d2 = denominators_of(r2);
        check(d0.rows_suppressed == 32 && d0.rows_ineligible == 0,
              "C1 early-stop variant shows 32 suppressed rows");
        check(d1.rows_suppressed == 0 && d1.rows_ineligible == 0 && d1.granted[4] == 0,
              "C1 quota variant shows no depth-4 grant at all");
        check(d2.rows_suppressed == 0 && d2.rows_ineligible == 32,
              "C1 plan-cap variant shows 32 ineligible rows");
        c1_suppressed = d0.rows_suppressed;
        c1_ineligible = d2.rows_ineligible;
        std::printf("  cause-blind: identical aggregate, distinct remediation\n");
        std::printf("    early stop -> 32 suppressed rows (raise min_cum_prob / drafter)\n");
        std::printf("    quota cap  ->  0 suppressed rows (raise spec_multi_k / budget)\n");
        std::printf("    plan cap   -> 32 ineligible rows (raise max_tokens / context)\n");
    }
    {
        // C1b: no offers at all - policy cap vs drafter backoff, identical aggregate
        auto build = [](bool policy) {
            std::vector<Step> run;
            Step s;
            for (uint32_t i = 0; i < 8; ++i) {
                Raw r;
                r.slot = i; r.gen = 1; r.greedy = true;
                r.source = Source::None;
                r.granted = policy ? 0u : 8u;
                r.produced = 0;
                r.plan_cap = 8;
                s.streams.push_back(r);
            }
            run.push_back(s);
            return run;
        };
        const auto ra = build(true), rb = build(false);
        check(canonical(fold(ra)) == canonical(fold(rb)),
              "C1b proposed=0 is identical for a policy cap and a drafter backoff");
        const Denominators da = denominators_of(ra), db = denominators_of(rb);
        std::printf("  no-offer blindness: proposed=0 is byte-identical for a policy cap and "
                    "a drafter backoff\n");
        std::printf("    policy cap -> granted=0 per stream, suppressed rows=%llu\n",
                    (unsigned long long)da.rows_suppressed);
        std::printf("    backoff    -> granted=8 per stream, suppressed rows=%llu "
                    "(invisible to every emitted field)\n",
                    (unsigned long long)db.rows_suppressed);
        c1b_suppressed = db.rows_suppressed;
        check(da.rows_suppressed == 0 && db.rows_suppressed == 64,
              "C1b the backoff variant suppressed 64 granted rows invisibly");
    }
    {
        // C2: permutation invariance -> temporal blindness
        const uint32_t steps = 256, slots = 8, stall = 128;
        auto build = [&](bool bursty) {
            std::vector<Step> run;
            for (uint32_t t = 0; t < steps; ++t) {
                Step s;
                for (uint32_t i = 0; i < slots; ++i) {
                    Raw r;
                    r.slot = i; r.gen = 1; r.greedy = true;
                    bool fast;
                    if (bursty && i == 3) fast = (t >= stall);
                    else fast = (t % 2) == 1;
                    if (fast) {
                        r.source = Source::Suffix; r.granted = 16; r.produced = 16;
                        r.plan_cap = 16; r.accepted = 16;
                    } else {
                        r.source = Source::None; r.granted = 0; r.produced = 0;
                        r.plan_cap = 16; r.accepted = 0;
                    }
                    s.streams.push_back(r);
                }
                run.push_back(s);
            }
            return run;
        };
        const auto steady = build(false), burst = build(true);
        const std::string cs = canonical(fold(steady)), cb = canonical(fold(burst));
        check(cs == cb, "C2 aggregate is invariant under per-slot time permutation");
        // per-session timelines
        auto timeline = [](const std::vector<Step> &run, uint32_t slot, int64_t step_ns) {
            Timeline tl;
            for (size_t t = 0; t < run.size(); ++t) {
                tl.t.push_back(int64_t(t) * step_ns);
                uint32_t tok = 0;
                for (const Raw &r : run[t].streams)
                    if (r.slot == slot) tok += derive(r).committed;
                tl.tok.push_back(tok);
            }
            return tl;
        };
        const int64_t step_ns = 100'000'000;  // 0.1 s: a parameter, not a measurement
        const int64_t window_ns = 10'000'000'000; // 10 s
        const double T = double(step_ns) / 1e9;
        const WindowResult ws = rolling_min(timeline(steady, 3, step_ns), window_ns);
        const WindowResult wb = rolling_min(timeline(burst, 3, step_ns), window_ns);
        std::printf("  slot 3 complete-window minimum tokens: steady=%.0f bursty=%.0f "
                    "(floor 400)\n", ws.min_complete, wb.min_complete);
        std::printf("  complete start positions=%u; worst bursty window starts at step %u; "
                    "initial silence=%0.f, final partial=%0.f (censored)\n",
                    wb.complete_starts, wb.worst_start_step, wb.initial_silence_tokens,
                    wb.final_partial_tokens);
        c2_steady_min = ws.min_complete;
        c2_bursty_min = wb.min_complete;
        check(ws.min_complete >= 400.0, "C2 steady run meets the 400-token rolling floor");
        check(wb.min_complete < 400.0, "C2 bursty run violates the rolling floor");
        check(ws.min_complete != wb.min_complete, "C2 the two runs differ on the floor");
        double mean_s = 0.0, mean_b = 0.0;
        for (uint32_t t = 0; t < steps; ++t) {
            for (const Raw &r : steady[t].streams) if (r.slot == 3) mean_s += derive(r).committed;
            for (const Raw &r : burst[t].streams) if (r.slot == 3) mean_b += derive(r).committed;
        }
        check(mean_s == mean_b, "C2 both runs deliver the same total tokens for slot 3");
        std::printf("  slot 3 mean rate %.1f tok/s in both runs (>= 40), yet one violates the "
                    "window floor\n", mean_s / (double(steps) * T));
    }
    {
        // C3: identical totals, different depth structure
        auto build = [](int variant) {
            std::vector<Step> run;
            Step s;
            for (uint32_t i = 0; i < 4; ++i) {
                Raw r;
                r.slot = i; r.gen = 1; r.greedy = true; r.source = Source::DSpine2;
                r.granted = 3; r.produced = 3; r.plan_cap = 3;
                if (i < 2) { r.accepted = 3; }
                else {
                    r.rejected = true;
                    r.accepted = (variant == 0) ? (i == 2 ? 0u : 2u) : 1u;
                }
                s.streams.push_back(r);
            }
            run.push_back(s);
            return run;
        };
        const auto x = build(0), y = build(1);
        const Aggregate ax = fold(x), ay = fold(y);
        const Counts &tx = ax.total, &ty = ay.total;
        check(tx.proposed == ty.proposed && tx.reached == ty.reached &&
                  tx.accepted == ty.accepted && tx.committed == ty.committed &&
                  tx.verify_rows == ty.verify_rows &&
                  tx.wasted_verify_rows == ty.wasted_verify_rows &&
                  tx.all_accepted == ty.all_accepted && tx.rejected == ty.rejected &&
                  tx.truncated == ty.truncated && tx.plain == ty.plain &&
                  tx.decode_streams == ty.decode_streams,
              "C3 headline totals are identical");
        bool differs = false;
        for (uint32_t d = 0; d < kDepths; ++d)
            if (ax.accepted_by_pos[d] != ay.accepted_by_pos[d] ||
                ax.reached_by_pos[d] != ay.reached_by_pos[d])
                differs = true;
        check(differs, "C3 by_pos denominators differ");
        std::printf("  pooled accepted/proposed = %.6f in both runs\n",
                    double(tx.accepted) / double(tx.proposed));
        std::printf("  pooled accepted/reached  = %.6f in both runs\n",
                    double(tx.accepted) / double(tx.reached));
        std::vector<double> px, py;
        for (uint32_t d = 0; d < 3; ++d) {
            px.push_back(ax.reached_by_pos[d] ? double(ax.accepted_by_pos[d]) /
                                                    double(ax.reached_by_pos[d]) : 0.0);
            py.push_back(ay.reached_by_pos[d] ? double(ay.accepted_by_pos[d]) /
                                                    double(ay.reached_by_pos[d]) : 0.0);
        }
        std::printf("  depth-conditioned profile X: %.4f %.4f %.4f\n", px[0], px[1], px[2]);
        std::printf("  depth-conditioned profile Y: %.4f %.4f %.4f\n", py[0], py[1], py[2]);
        std::vector<double> p1x(px.begin(), px.begin() + 1), p1y(py.begin(), py.begin() + 1);
        std::printf("  projected commits for a depth-1 policy: X=%.4f Y=%.4f\n",
                    expected_commits(p1x), expected_commits(p1y));
        check(std::fabs(expected_commits(p1x) - expected_commits(p1y)) > 0.1,
              "C3 identical totals project different commits for a depth-1 policy");
        check(std::fabs(expected_commits(px) - expected_commits(py)) < 1e-9,
              "C3 projections agree at the observed depth (marginals are sufficient there)");
        check(ax.reached_by_pos[3] == 0 && ay.reached_by_pos[3] == 0,
              "C3 depth 3 is unidentified in both runs");
        std::printf("  depth 3 is unidentified in both runs: no projection beyond the deepest "
                    "reached row\n");
    }
    {
        // C4: greedy and sampled streams are indistinguishable in the aggregate
        auto build = [](bool greedy) {
            std::vector<Step> run;
            Step s;
            for (uint32_t i = 0; i < 4; ++i) {
                Raw r;
                r.slot = i; r.gen = 1; r.greedy = greedy; r.source = Source::DSpine2;
                r.granted = 4; r.produced = 4; r.plan_cap = 4; r.accepted = 2; r.rejected = true;
                s.streams.push_back(r);
            }
            run.push_back(s);
            return run;
        };
        const auto g = build(true), sm = build(false);
        check(canonical(fold(g)) == canonical(fold(sm)),
              "C4 greedy and sampled runs have identical aggregates");
        std::printf("  the aggregate carries no greedy/sampled split; the two acceptance "
                    "semantics are pooled\n");
    }
    {
        // C5: selection bias from the drafter's own early stop
        const uint32_t streams = 64, kmax = 8;
        Rng rng(0xA2A2A2ULL);
        std::vector<double> q(streams);
        for (uint32_t i = 0; i < streams; ++i) q[i] = 0.30 + 0.69 * double(i) / double(streams - 1);
        std::vector<Step> run;
        Step s;
        std::vector<uint32_t> K_of(streams);
        for (uint32_t i = 0; i < streams; ++i) {
            // drafter early stop: keep the largest k with q^k >= min_cum_prob
            uint32_t k = 1;
            double cum = 1.0;
            for (uint32_t j = 0; j < kmax; ++j) {
                cum *= q[i];
                if (cum < kMinCumProb) break;
                k = j + 1;
            }
            K_of[i] = k;
            Raw r;
            r.slot = i; r.gen = 1; r.greedy = true; r.source = Source::DSpine2;
            r.granted = kmax; r.produced = k; r.plan_cap = kmax;
            // acceptance at each offered depth, correlated with the drafter confidence
            uint32_t acc = 0;
            bool rejected = false;
            for (uint32_t j = 0; j < k; ++j) {
                if (rng.uniform() < q[i]) ++acc;
                else { rejected = true; break; }
            }
            r.accepted = acc;
            r.rejected = rejected;
            s.streams.push_back(r);
        }
        run.push_back(s);
        const Aggregate a = fold(run);
        const Denominators dn = denominators_of(run);
        check_identities(a, dn, "C5");
        double true_mean_q = 0.0;
        for (double v : q) true_mean_q += v;
        true_mean_q /= double(streams);
        std::printf("  unconditional mean acceptance (all streams, depth 0) = %.4f\n", true_mean_q);
        std::printf("  observed depth-conditioned survival, survivors only:\n");
        for (uint32_t d = 0; d < 5; ++d) {
            const double s_d = a.reached_by_pos[d]
                                   ? double(a.accepted_by_pos[d]) / double(a.reached_by_pos[d])
                                   : 0.0;
            std::printf("    d=%u reached=%llu accepted=%llu s_d=%.4f\n", d,
                        (unsigned long long)a.reached_by_pos[d],
                        (unsigned long long)a.accepted_by_pos[d], s_d);
        }
        const double s1 = a.reached_by_pos[1] ? double(a.accepted_by_pos[1]) /
                                                    double(a.reached_by_pos[1]) : 0.0;
        const double s4 = a.reached_by_pos[4] ? double(a.accepted_by_pos[4]) /
                                                    double(a.reached_by_pos[4]) : 0.0;
        check(s1 > true_mean_q, "C5 depth-1 survival exceeds the unconditional mean");
        check(s4 > true_mean_q + 0.05, "C5 depth-4 survival exceeds the unconditional mean");
        std::printf("  suppressed rows in this run: %llu (early stop), ineligible: %llu\n",
                    (unsigned long long)dn.rows_suppressed,
                    (unsigned long long)dn.rows_ineligible);
        std::printf("  conclusion: deep survival is estimated on the survivors that the same "
                    "quality signal selected\n");
    }
    {
        // C6: source strata are unidentifiable - identical aggregate, opposite per-source truth
        auto build = [](bool swap_sources) {
            std::vector<Step> run;
            Step s;
            for (uint32_t i = 0; i < 4; ++i) {
                Raw r;
                r.slot = i; r.gen = 1; r.greedy = true;
                const bool deep = i < 2; // slots 0,1 commit every depth; slots 2,3 reject at d=0
                r.source = (deep != swap_sources) ? Source::DSpine2 : Source::Suffix;
                r.granted = 4; r.produced = 4; r.plan_cap = 4;
                if (deep) r.accepted = 4;
                else { r.accepted = 0; r.rejected = true; }
                s.streams.push_back(r);
            }
            run.push_back(s);
            return run;
        };
        const auto rx = build(false), ry = build(true);
        const Aggregate ax = fold(rx), ay = fold(ry);
        check(canonical(ax) == canonical(ay),
              "C6 swapping the drafting source leaves the aggregate byte-identical");
        const Denominators dx = denominators_of(rx), dy = denominators_of(ry);
        const int kd = static_cast<int>(Source::DSpine2), ks = static_cast<int>(Source::Suffix);
        check(dx.verified_by_src.at(kd)[3] == 2 && dx.accepted_by_src.at(kd)[3] == 2 &&
                  dx.verified_by_src.at(ks)[1] == 0,
              "C6 run X: dspine2 survives to depth 3, suffix never reaches depth 1");
        check(dy.verified_by_src.at(ks)[3] == 2 && dy.accepted_by_src.at(ks)[3] == 2 &&
                  dy.verified_by_src.at(kd)[1] == 0,
              "C6 run Y: suffix survives to depth 3, dspine2 never reaches depth 1");
        std::printf("  source-stratum blindness: byte-identical aggregate, opposite per-source "
                    "truth\n");
        std::printf("    both runs: proposed=%llu reached=%llu accepted=%llu committed=%llu, "
                    "identical by_pos\n",
                    (unsigned long long)ax.total.proposed, (unsigned long long)ax.total.reached,
                    (unsigned long long)ax.total.accepted, (unsigned long long)ax.total.committed);
        print_source_strata(dx, "(C6 run X)");
        print_source_strata(dy, "(C6 run Y)");
        std::printf("    remediation differs: deepen dspine2 (X) vs fix suffix depth-0 "
                    "acceptance (Y)\n");
    }

    // ---------------------------------------------------------------- D ----
    section("D. 3x and 5x: required commits, affordable verification time, minimum survival");
    {
        std::printf("  speedup X = c/(b*r): c candidate commits/step, b baseline commits/step,\n");
        std::printf("  r = candidate step time / baseline step time. No phase fraction assumed.\n");
        std::printf("  max affordable whole-step time ratio:   r_max(c) = c/(X*b)\n");
        std::printf("  max affordable total verification time: T_v,max = T_b*r_max(c) - T_other\n");
        std::printf("  (T_b = baseline whole-step time, T_other = candidate time outside "
                    "verification; T_v,max < 0 is infeasible at any survival)\n\n");
        std::printf("  %-4s %-5s %-5s %-9s %-4s %-9s %-11s %-11s\n", "X", "b", "r", "c_req",
                    "K", "s_min", "r_max@c_req", "r_max@c=K+1");
        for (int xi = 0; xi < 2; ++xi) {
            const double X = xi == 0 ? 3.0 : 5.0;
            for (double b : {1.0, 2.0, 3.0, 5.0, 9.0, 17.0}) {
                for (double r : {1.0, 0.8}) {
                    for (uint32_t K : {2u, 4u, 8u}) {
                        const double c_req = X * b * r;
                        const bool feasible = c_req <= double(K) + 1.0;
                        const double sm = feasible ? s_min_constant(K, c_req) : -1.0;
                        const double r_at_req = c_req / (X * b);
                        const double r_at_max = (double(K) + 1.0) / (X * b);
                        solve_rows.push_back(SolveRow{X, b, r, c_req, feasible ? sm : 0.0,
                                                      r_at_req, r_at_max, K, feasible});
                        char smtxt[16]; // same rounding as out/summary.json
                        if (feasible) std::snprintf(smtxt, sizeof smtxt, "%.5f", sm);
                        else std::snprintf(smtxt, sizeof smtxt, "infeas");
                        std::printf("  %-4.0f %-5.1f %-5.1f %-9.3f %-4u %-9s %-11.3f %-11.3f\n",
                                    X, b, r, c_req, K, smtxt, r_at_req, r_at_max);
                    }
                }
            }
        }
        std::printf("\n  per-stratum baseline commitments b (from the baseline's own "
                    "configuration):\n");
        std::printf("    %-26s %-10s %-12s %-16s\n", "stratum", "S", "K_b cap", "b range");
        std::printf("    %-26s %-10s %-12s %-16s\n", "dspine2 learned", "1", "8", "1..9");
        std::printf("    %-26s %-10s %-12s %-16s\n", "dspark learned", "1", "5", "1..6");
        std::printf("    %-26s %-10s %-12s %-16s\n", "learned", "2..3", "2", "1..3");
        std::printf("    %-26s %-10s %-12s %-16s\n", "learned", ">=4", "0", "1..1");
        std::printf("    %-26s %-10s %-12s %-16s\n", "suffix", "1..3", "min(n,128)", "1..129");
        std::printf("    %-26s %-10s %-12s %-16s\n", "suffix", ">=4", "16", "1..17");
        std::printf("    %-26s %-10s %-12s %-16s\n", "backed off", "any", "0 or 1 probe", "1 or 2");
        std::printf("  citations: draft_cap V/.../runtime_internal.hpp:657-673; "
                    "defaults :1515-1520; plan V/.../spec.cpp:202-217\n");

        std::printf("\n  required speedup for the per-session floor, from archived "
                    "unqualified client rates\n");
        std::printf("  (parent brief grounding; not a reproducible win, not measured here)\n");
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
        check(40.0 / 8.64 > 3.0, "D S=8 prose floor needs more than 3x");
        check(40.0 / 6.53 > 5.0, "D S=8 repetitive-edit floor needs more than 5x");
        std::printf("  at S=8 a non-suffix stream has b=1, so the floor needs c >= %.3f "
                    "(prose) and %.3f (edit) commits per step at r=1\n",
                    40.0 / 8.64, 40.0 / 6.53);

        std::printf("\n  per-stream floor (events.md): every eligible session needs >=40 "
                    "committed tok/s\n  and >=400 tokens in every complete rolling 10 s\n");
        const double Tc = 0.1; // candidate step time: a parameter, not a measurement
        const uint32_t wsteps = uint32_t(std::floor(10.0 / Tc));
        const double c_rate = 40.0 * Tc;
        const double c_window = 400.0 / double(wsteps);
        std::printf("    step time %.3f s -> %u steps per window; the floor needs "
                    "c_i >= %.2f (rate) and >= %.2f (window)\n",
                    Tc, wsteps, c_rate, c_window);
        floor_c_rate = c_rate;
        floor_c_window = c_window;
        check(c_window >= c_rate,
              "D the discrete window floor is at least as strict as the rate floor");
        const uint32_t cs[8] = {5, 5, 5, 5, 5, 5, 5, 1};
        double mean = 0.0;
        for (uint32_t v : cs) mean += double(v);
        mean /= 8.0;
        std::printf("    eight sessions c={5,5,5,5,5,5,5,1}: mean c=%.3f clears the aggregate "
                    "target,\n    minimum c=1 violates the per-session floor\n", mean);
        check(mean >= c_window && double(cs[7]) < c_window,
              "D an aggregate-feasible mix still violates the per-session floor");
        std::printf("    the binding stratum at S=8 (non-suffix, b=1, r=1):\n");
        for (int xi = 0; xi < 2; ++xi) {
            const double X = xi == 0 ? 3.0 : 5.0;
            for (uint32_t K : {2u, 4u, 8u, 16u}) {
                const double c_req = X * 1.0 * 1.0;
                const bool feasible = c_req <= double(K) + 1.0;
                std::printf("      X=%.0f K=%-2u c_req=%.1f %s\n", X, K, c_req,
                            feasible ? "feasible" : "INFEASIBLE (c_req > K+1)");
                check(feasible == (c_req <= double(K) + 1.0), "D feasibility flag");
            }
        }
        std::printf("    for X=3 the candidate must accept >=2 drafts per step for every "
                    "stream at S=8,\n    which the baseline's own cap forbids (draft_cap "
                    "returns 0 when active > 3)\n");
    }

    // ---------------------------------------------------------------- E ----
    section("E. negative control");
    {
        std::vector<Step> run;
        Step s;
        for (uint32_t i = 0; i < 8; ++i) {
            Raw r;
            r.slot = i; r.gen = 1; r.greedy = true; r.source = Source::DSpine2;
            r.granted = 8; r.produced = 8; r.plan_cap = 8;
            r.accepted = (i % 2) ? 3u : 0u;
            r.rejected = true;
            s.streams.push_back(r);
        }
        run.push_back(s);
        const Aggregate a = fold(run);
        const Denominators dn = denominators_of(run);
        check_identities(a, dn, "E");
        // wrong denominator 1: proposed instead of reached
        double wrong1 = 0.0, right = 0.0;
        for (uint32_t d = 0; d < 8; ++d) {
            if (a.proposed_by_pos[d])
                wrong1 += double(a.accepted_by_pos[d]) / double(a.proposed_by_pos[d]);
            if (a.reached_by_pos[d])
                right += double(a.accepted_by_pos[d]) / double(a.reached_by_pos[d]);
        }
        std::printf("  sum over depth of survival: exact=%.4f  proposed-denominator=%.4f\n",
                    right, wrong1);
        check(std::fabs(right - wrong1) > 0.5, "E the wrong denominator changes the estimate");
        // wrong denominator 2: count the proposal-free row as a draft position
        std::vector<Step> allacc;
        {
            Step t;
            for (uint32_t i = 0; i < 8; ++i) {
                Raw r;
                r.slot = i; r.gen = 1; r.greedy = true; r.source = Source::DSpine2;
                r.granted = 4; r.produced = 4; r.plan_cap = 4; r.accepted = 4;
                t.streams.push_back(r);
            }
            allacc.push_back(t);
        }
        const Aggregate aa = fold(allacc);
        const Denominators dan = denominators_of(allacc);
        check_identities(aa, dan, "E2");
        check(aa.proposed_by_pos[4] == 0 && aa.reached_by_pos[4] == 0 &&
                  aa.accepted_by_pos[4] == 0,
              "E2 the proposal-free row is excluded from every by_pos denominator");
        check(aa.total.verify_rows == 40 && aa.total.committed == 40,
              "E2 eight all-accepted K=4 streams execute 40 rows and commit 40 tokens");
        std::vector<double> exact4(4, 1.0), phantom5(5, 1.0);
        std::printf("  projected commits, depth-4 policy: exact=%.4f  bonus-counted=%.4f\n",
                    expected_commits(exact4), expected_commits(phantom5));
        check(expected_commits(phantom5) > expected_commits(exact4) + 0.9,
              "E2 counting the proposal-free row as a draft row inflates the projection");
        // wrong denominator 3: ignore the kMaxK truncation
        Raw deep;
        deep.slot = 0; deep.gen = 1; deep.greedy = true; deep.source = Source::Suffix;
        deep.granted = 128; deep.produced = 128; deep.plan_cap = 128; deep.accepted = 100;
        deep.rejected = true;
        std::vector<Step> r2{Step{}};
        r2[0].streams.push_back(deep);
        const Aggregate ad = fold(r2);
        check(ad.pos_overflow_proposed == 112 && ad.pos_overflow_reached == 85 &&
                  ad.pos_overflow_accepted == 84,
              "E deep suffix positions fall into the overflow counters");
        std::printf("  a K=128 suffix stream leaves %llu planned, %llu verified and %llu "
                    "accepted positions outside every by_pos array\n",
                    (unsigned long long)ad.pos_overflow_proposed,
                    (unsigned long long)ad.pos_overflow_reached,
                    (unsigned long long)ad.pos_overflow_accepted);
        check(ad.pos_overflow_proposed > 0, "E depth >= 16 survival is unobservable");
        const Denominators ddeep = denominators_of(r2);
        check(ddeep.ovf_granted == 112 && ddeep.ovf_produced == 112 &&
                  ddeep.ovf_planned == 112 && ddeep.ovf_verified == 85 &&
                  ddeep.ovf_accepted == 84,
              "E the offer chain overflows match the planned/verified/accepted overflows");
        std::printf("  offer chain beyond d=15: granted=%llu produced=%llu planned=%llu "
                    "verified=%llu accepted=%llu (unidentified per depth)\n",
                    (unsigned long long)ddeep.ovf_granted,
                    (unsigned long long)ddeep.ovf_produced,
                    (unsigned long long)ddeep.ovf_planned,
                    (unsigned long long)ddeep.ovf_verified,
                    (unsigned long long)ddeep.ovf_accepted);
        check_identities(ad, ddeep, "E3");
        // negative control on the identity checker itself
        Aggregate broken = a;
        broken.reached_by_pos[2] += 1;
        bool i5 = true;
        for (uint32_t d = 0; d < kDepths; ++d)
            if (broken.reached_by_pos[d] - broken.accepted_by_pos[d] !=
                broken.rejection_depth_hist[d])
                i5 = false;
        check(!i5, "E the identity checker detects a corrupted denominator");
    }

    // ---------------------------------------------------------------- F ----
    section("F. summary");
    std::printf("  checks run: %d, failed: %d\n", g_checks, g_failed);
    {
        char path[512];
        std::snprintf(path, sizeof path, "%s/summary.json", outdir);
        FILE *f = std::fopen(path, "w");
        if (f) {
            std::fprintf(f, "{\n  \"artifact\": \"ma2-denominators\",\n");
            std::fprintf(f, "  \"evidence_level\": \"L1\",\n");
            std::fprintf(f, "  \"upstream_code_executed\": false,\n");
            std::fprintf(f, "  \"checks\": %d,\n  \"failed\": %d,\n", g_checks, g_failed);
            std::fprintf(f, "  \"invisible_to_aggregate\": [\"granted\", \"produced\", "
                            "\"greedy_vs_sampled\", \"per_source_by_pos\", \"depth_ge_16\"],\n");
            std::fprintf(f, "  \"c1_cause_blind\": {\"identical_aggregate\": true, "
                            "\"suppressed_rows\": %llu, \"ineligible_rows\": %llu},\n",
                         (unsigned long long)c1_suppressed, (unsigned long long)c1_ineligible);
            std::fprintf(f, "  \"c1b_no_offer\": {\"identical_aggregate\": true, "
                            "\"suppressed_rows_invisible\": %llu},\n",
                         (unsigned long long)c1b_suppressed);
            std::fprintf(f, "  \"c2_rolling_window\": {\"identical_aggregate\": true, "
                            "\"steady_min_tokens\": %.0f, \"bursty_min_tokens\": %.0f, "
                            "\"floor_tokens\": 400},\n",
                         c2_steady_min, c2_bursty_min);
            std::fprintf(f, "  \"per_stream_floor\": {\"c_min_rate\": %.2f, "
                            "\"c_min_window\": %.2f},\n",
                         floor_c_rate, floor_c_window);
            std::fprintf(f, "  \"solve\": [\n");
            for (size_t i = 0; i < solve_rows.size(); ++i) {
                const SolveRow &s = solve_rows[i];
                char sm[32];
                if (s.feasible) std::snprintf(sm, sizeof sm, "%.5f", s.s_min);
                else std::snprintf(sm, sizeof sm, "null");
                std::fprintf(f, "    {\"X\": %.0f, \"b\": %.1f, \"r\": %.1f, \"K\": %u, "
                                "\"c_req\": %.3f, \"feasible\": %s, \"s_min\": %s, "
                                "\"r_max_at_c_req\": %.3f, \"r_max_at_c_K_plus_1\": %.3f}%s\n",
                             s.X, s.b, s.r, s.K, s.c_req, s.feasible ? "true" : "false", sm,
                             s.r_at_req, s.r_at_max, i + 1 < solve_rows.size() ? "," : "");
            }
            std::fprintf(f, "  ],\n  \"required_speedup\": [\n");
            for (size_t i = 0; i < ground_rows.size(); ++i) {
                const GroundRow &gr = ground_rows[i];
                std::fprintf(f, "    {\"label\": \"%s\", \"rate_tok_s\": %.2f, "
                                "\"target_tok_s\": %.1f, \"X_req\": %.3f}%s\n",
                             gr.label.c_str(), gr.rate, gr.target, gr.x_req,
                             i + 1 < ground_rows.size() ? "," : "");
            }
            std::fprintf(f, "  ],\n  \"next_consumer\": \"MA1 + coordinator\"\n}\n");
            std::fclose(f);
        } else {
            std::printf("  note: could not write %s\n", path);
        }
    }
    return g_failed == 0 ? 0 : 1;
}
