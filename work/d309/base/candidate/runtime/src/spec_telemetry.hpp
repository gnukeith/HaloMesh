#ifndef HM_SPEC_TELEMETRY_HPP
#define HM_SPEC_TELEMETRY_HPP

// Opt-in rank-0 speculative decode telemetry (HALOMESH_SPEC_TELEMETRY=1).
//
// Output contract: telemetry takes exclusive ownership of an inherited, unnamed,
// connected AF_UNIX SOCK_SEQPACKET descriptor passed in HALOMESH_SPEC_TELEMETRY_FD.
// Startup rejects pipes/files/streams/datagrams/path-bound sockets, descriptor aliases
// in this process, and blocking fds; O_CLOEXEC is set and verified before use. The
// caller must hand over its only copy and never write on that endpoint or the peer
// endpoint itself (exclusive writer); records rely on seqpacket atomic messages.
// Every record is one atomic send(MSG_DONTWAIT|MSG_NOSIGNAL); there is no
// pending frame, no poll/join, no signal-mask change, no stderr or path writer, and no
// writer thread. At most kMaxSendAttempts sends happen per record (one EINTR retry).
// Backpressure/oversize drops whole records and every attempt is accounted in one
// monotonic ledger: attempted == written + frames_dropped + write_failures.
// An independent atomic diagnostic snapshot plus a final snapshot published by
// stop_output() stay readable even when the data sink fails/backpressures.
//
// Disabled telemetry is a pointer check: no clock, no heap allocation, no
// verifier bookkeeping and no output formatting.
//
// Honesty contract added by F08. A stream that was planned but never produced a
// verified observation keeps its planned draft tokens and planned verify rows in
// an "unverified" census, and its reached/accepted/committed/actually-verified
// values are reported as null ("unknown"), never as zero and never folded into
// the executed counters. Refused records keep their planned work in an "invalid"
// census together with unmatched completions and invariant clamps. A split
// aggregate whose terminator never reached the sink is counted in "split". Each
// census object is omitted when every value in it is zero; absent means all-zero,
// never "not measured". The terminator frame reports the split census as of just
// before its own delivery, so the next record carries the updated end_written /
// end_missing.
#define HM_SPEC_TELEMETRY_UNVERIFIED_CENSUS 1

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <new>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>

#include "decision_capture.hpp"

namespace hmrt::spec_telem {

inline constexpr uint32_t kMaxK = 16u;
inline constexpr uint32_t kMaxSlots = 256u;
inline constexpr uint32_t kMaxSlotGens = 256u;
inline constexpr uint32_t kBucketCount = 5u;
inline constexpr uint64_t kEmitEverySteps = 128u;
inline constexpr size_t kMaxRecordBytes = 65536u;
inline constexpr size_t kInlineAggregateBytes = 12288u;
// Split summaries stay within this framing bound. When the full-name F12
// delivery suffix would exceed it, the summary uses compact value-complete
// aliases and aggregate_end still carries the full names.
inline constexpr size_t kMaxSplitSummaryBytes = 4096u;
inline constexpr unsigned kMaxSendAttempts = 2u;
inline constexpr unsigned kDiagReadAttempts = 8u;

enum class Phase : uint8_t { None = 0, Draft = 1, Verify = 2, Rollback = 3, Proposal = 4 };

enum class StreamOutcome : uint8_t {
    Plain = 0,
    AllAccepted = 1,
    Rejected = 2,
    Truncated = 3,
    Cancelled = 4,
    Failed = 5,
};

enum class StopReason : uint8_t { None = 0, Eos = 1, Remaining = 2, Other = 3 };

enum class DraftSource : uint8_t {
    None = 0,
    Suffix = 1,
    External = 2,
    DSpark = 3,
    DFly = 4,
    DSpine2 = 5,
};

enum class EmitReason : uint8_t { Periodic = 0, Drain = 1, Teardown = Drain };

struct Counts {
    uint64_t steps = 0;
    uint64_t decode_steps = 0;
    uint64_t decode_streams = 0;
    uint64_t spec_streams = 0;
    uint64_t plain_streams = 0;
    uint64_t proposed = 0;
    uint64_t reached = 0;
    uint64_t accepted = 0;
    uint64_t committed = 0;
    uint64_t verify_rows = 0;
    uint64_t wasted_verify_rows = 0;
    uint64_t all_accepted = 0;
    uint64_t rejected = 0;
    uint64_t truncated = 0;
    uint64_t plain = 0;
    uint64_t cancelled = 0;
    uint64_t failed_streams = 0;
    uint64_t failed_steps = 0;
    uint64_t draft_ns = 0;
    uint64_t proposal_ns = 0;
    uint64_t verify_ns = 0;
    uint64_t rollback_ns = 0;
    uint64_t wall_ns = 0;
};

inline double safe_div(double a, double b);

struct TotalStats : Counts {
    uint64_t proposed_by_pos[kMaxK]{};
    uint64_t reached_by_pos[kMaxK]{};
    uint64_t accepted_by_pos[kMaxK]{};
    uint64_t rejection_depth_hist[kMaxK]{};
    uint64_t pos_overflow_proposed = 0;
    uint64_t pos_overflow_reached = 0;
    uint64_t pos_overflow_accepted = 0;
    uint64_t rejection_depth_overflow = 0;
};

struct SlotStats {
    uint64_t steps = 0;
    uint64_t spec_streams = 0;
    uint64_t plain_streams = 0;
    uint64_t proposed = 0;
    uint64_t reached = 0;
    uint64_t accepted = 0;
    uint64_t committed = 0;
    uint64_t verify_rows = 0;
    uint64_t wasted_verify_rows = 0;
    uint64_t all_accepted = 0;
    uint64_t rejected = 0;
    uint64_t truncated = 0;
    uint64_t plain = 0;
    uint64_t cancelled = 0;
    uint64_t failed_streams = 0;
};

// Planned work in one slot that never produced a verified observation. Kept out
// of SlotStats so the per-step slot/generation tables keep their original size
// and the enabled hot path does not pay for a rare census.
struct SlotUnverified {
    uint64_t streams = 0;
    uint64_t planned_proposed = 0;
    uint64_t planned_verify_rows = 0;
    // Completed streams in this slot that left planned proposals unreached.
    // Tracked per slot/generation as well as run-wide so a partial slot cannot
    // hide inside the global census.
    uint64_t partial_streams = 0;
    uint64_t partial_unreached = 0;
};

struct SlotGenStats : SlotStats {
    uint32_t slot = 0;
    uint64_t alloc_gen = 0;
};

struct VerifyObservation {
    uint32_t reached = 0;
    uint32_t accepted = 0;
    uint32_t committed = 0;
    uint32_t verify_rows = 0;
    uint32_t reject_depth = 0;
    StreamOutcome outcome = StreamOutcome::Plain;
    StopReason stop = StopReason::None;
};

// Host-side verifier verdict, including sampled rejections whose residual
// correction token happens to equal the rejected draft.
struct VerifierDecision {
    bool valid = false;
    bool rejected = false;
    uint32_t accepted = 0;
};

inline uint64_t sat_add(uint64_t a, uint64_t b);

// Token delivery for one stream's emit loop (F12). "committed" counts what the
// model committed; these three count what the client callback did with it.
// A refused callback latches in the sink, so later commits are still committed
// by the model while their callbacks are suppressed: committed != delivered.
struct TokenDelivery {
    uint32_t accepted = 0;     // callback ran and returned 0
    uint32_t refused = 0;      // callback ran and returned non-zero (latches)
    uint32_t suppressed = 0;   // callback skipped because a refusal already latched
    uint32_t unattempted = 0;  // no callback existed on this rank for this commit
};

// What one stream's emit loop was observed to do, counted at the moment each
// event happened rather than at completion. A stream that never completes
// therefore keeps its commits, its callbacks and its delivery: an unwind can
// no longer erase work that already happened.
//   committed    tokens appended to sequence history by this stream
//   unknown      callbacks that ran and threw: the outcome is not knowable
// The four delivery counters keep the a110 identity
//   committed == accepted + refused + suppressed + unattempted
// because a token whose callback threw was never appended to history.
struct StreamCensus {
    uint32_t committed = 0;
    uint32_t accepted = 0;
    uint32_t refused = 0;
    uint32_t suppressed = 0;
    uint32_t unattempted = 0;
    uint32_t unknown = 0;
};

// Run-wide or step-wide observed census, kept apart from the completed-stream
// totals so no existing counter changes meaning.
struct ObservedCensus {
    uint64_t streams = 0;
    uint64_t committed = 0;
    uint64_t accepted = 0;
    uint64_t refused = 0;
    uint64_t suppressed = 0;
    uint64_t unattempted = 0;
    uint64_t unknown = 0;

    void add_stream(const StreamCensus &c) {
        streams = sat_add(streams, 1u);
        committed = sat_add(committed, c.committed);
        accepted = sat_add(accepted, c.accepted);
        refused = sat_add(refused, c.refused);
        suppressed = sat_add(suppressed, c.suppressed);
        unattempted = sat_add(unattempted, c.unattempted);
        unknown = sat_add(unknown, c.unknown);
    }
    void add(const ObservedCensus &o) {
        streams = sat_add(streams, o.streams);
        committed = sat_add(committed, o.committed);
        accepted = sat_add(accepted, o.accepted);
        refused = sat_add(refused, o.refused);
        suppressed = sat_add(suppressed, o.suppressed);
        unattempted = sat_add(unattempted, o.unattempted);
        unknown = sat_add(unknown, o.unknown);
    }
    bool any() const {
        return streams || committed || accepted || refused || suppressed || unattempted ||
               unknown;
    }
};

// Per slot / per slot-generation / run-wide delivery census. Only streams that
// produced a verified observation are folded in; a stream that never completed
// has unknown delivery and is deliberately absent (never reported as zero).
struct DeliveryCensus {
    uint64_t accepted = 0;
    uint64_t refused = 0;
    uint64_t suppressed = 0;
    uint64_t unattempted = 0;
    uint64_t streams = 0;            // completed streams that reported delivery
    uint64_t incomplete_streams = 0; // streams with refused/suppressed/unattempted tokens

    void add(const DeliveryCensus &o) {
        accepted = sat_add(accepted, o.accepted);
        refused = sat_add(refused, o.refused);
        suppressed = sat_add(suppressed, o.suppressed);
        unattempted = sat_add(unattempted, o.unattempted);
        streams = sat_add(streams, o.streams);
        incomplete_streams = sat_add(incomplete_streams, o.incomplete_streams);
    }
    void add_stream(uint32_t acc, uint32_t ref, uint32_t sup, uint32_t una) {
        accepted = sat_add(accepted, acc);
        refused = sat_add(refused, ref);
        suppressed = sat_add(suppressed, sup);
        unattempted = sat_add(unattempted, una);
        streams = sat_add(streams, 1u);
        if (ref || sup || una) incomplete_streams = sat_add(incomplete_streams, 1u);
    }
    bool any() const {
        return accepted || refused || suppressed || unattempted || streams ||
               incomplete_streams;
    }
    // Delivery is only "ok" when every reported commit reached a callback that
    // accepted it. No callback configured is not success.
    bool ok() const { return refused == 0u && suppressed == 0u && unattempted == 0u; }
};

inline uint64_t sat_add(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b
               ? std::numeric_limits<uint64_t>::max()
               : a + b;
}

// Records the plan refused, and the work they carried. Without this census a
// rejected record takes its planned draft tokens and planned verify rows with
// it, so the run looks smaller than it was.
struct InvalidCensus {
    uint64_t slot_streams = 0;              // add_stream: slot out of range
    uint64_t slot_planned_proposed = 0;
    uint64_t slot_planned_verify_rows = 0;
    uint64_t capacity_streams = 0;          // add_stream: step record table full
    uint64_t capacity_planned_proposed = 0;
    uint64_t capacity_planned_verify_rows = 0;
    uint64_t capacity_cancels = 0;          // note_cancel: step record table full
    uint64_t unmatched_completions = 0;     // complete_* with no matching planned record
    uint64_t clamps = 0;                    // invariant clamps applied while completing

    void add(const InvalidCensus &o) {
        slot_streams = sat_add(slot_streams, o.slot_streams);
        slot_planned_proposed = sat_add(slot_planned_proposed, o.slot_planned_proposed);
        slot_planned_verify_rows = sat_add(slot_planned_verify_rows, o.slot_planned_verify_rows);
        capacity_streams = sat_add(capacity_streams, o.capacity_streams);
        capacity_planned_proposed =
            sat_add(capacity_planned_proposed, o.capacity_planned_proposed);
        capacity_planned_verify_rows =
            sat_add(capacity_planned_verify_rows, o.capacity_planned_verify_rows);
        capacity_cancels = sat_add(capacity_cancels, o.capacity_cancels);
        unmatched_completions = sat_add(unmatched_completions, o.unmatched_completions);
        clamps = sat_add(clamps, o.clamps);
    }
    bool any() const {
        return slot_streams || slot_planned_proposed || slot_planned_verify_rows ||
               capacity_streams || capacity_planned_proposed || capacity_planned_verify_rows ||
               capacity_cancels || unmatched_completions || clamps;
    }
};

// Planned work with no verified observation behind it. planned_* is known at
// plan time and is kept; reached, accepted, committed and actually verified
// rows are UNKNOWN and are never added to the executed counters.
struct UnverifiedCensus {
    uint64_t failed_streams = 0;              // planned, never completed
    uint64_t failed_planned_proposed = 0;     // known K of those streams
    uint64_t failed_planned_verify_rows = 0;  // known M of those streams
    uint64_t cancelled_streams = 0;
    uint64_t cancelled_planned_proposed = 0;  // only when the caller supplied it
    uint64_t cancelled_planned_verify_rows = 0;
    uint64_t cancelled_planned_unknown = 0;   // cancels whose planned work was not supplied
    uint64_t partial_streams = 0;             // completed, planned proposals left unreached
    uint64_t partial_unreached = 0;           // those unreached planned proposals

    void add(const UnverifiedCensus &o) {
        failed_streams = sat_add(failed_streams, o.failed_streams);
        failed_planned_proposed = sat_add(failed_planned_proposed, o.failed_planned_proposed);
        failed_planned_verify_rows =
            sat_add(failed_planned_verify_rows, o.failed_planned_verify_rows);
        cancelled_streams = sat_add(cancelled_streams, o.cancelled_streams);
        cancelled_planned_proposed =
            sat_add(cancelled_planned_proposed, o.cancelled_planned_proposed);
        cancelled_planned_verify_rows =
            sat_add(cancelled_planned_verify_rows, o.cancelled_planned_verify_rows);
        cancelled_planned_unknown =
            sat_add(cancelled_planned_unknown, o.cancelled_planned_unknown);
        partial_streams = sat_add(partial_streams, o.partial_streams);
        partial_unreached = sat_add(partial_unreached, o.partial_unreached);
    }
    bool any() const {
        return failed_streams || failed_planned_proposed || failed_planned_verify_rows ||
               cancelled_streams || cancelled_planned_proposed ||
               cancelled_planned_verify_rows || cancelled_planned_unknown || partial_streams ||
               partial_unreached;
    }
};

// Split aggregates (summary + detail frames + terminator). A terminator that
// never reached the sink is counted here so the next record can disclose it.
struct SplitCensus {
    uint64_t aggregates = 0;
    uint64_t summary_missing = 0;
    uint64_t end_written = 0;
    uint64_t end_missing = 0;

    void add(const SplitCensus &o) {
        aggregates = sat_add(aggregates, o.aggregates);
        summary_missing = sat_add(summary_missing, o.summary_missing);
        end_written = sat_add(end_written, o.end_written);
        end_missing = sat_add(end_missing, o.end_missing);
    }
    bool any() const { return aggregates || summary_missing || end_written || end_missing; }
};

struct OutputHealth {
    bool configured = false;
    bool active = false;
    bool exclusive_owner = false;
    bool failed = false;
    int error_errno = 0;
    uint64_t records_attempted = 0;
    uint64_t records_written = 0;
    uint64_t frames_dropped = 0;
    uint64_t write_failures = 0;
    uint64_t bytes_attempted = 0;
    uint64_t bytes_written = 0;
    uint64_t bytes_dropped = 0;
    uint64_t partial_messages = 0;
    uint64_t unsubmitted_known_bytes = 0;
    uint64_t unsubmitted_unknown_records = 0;

    uint64_t dropped_records() const { return sat_add(frames_dropped, write_failures); }
    bool loss_consistent() const {
        return records_attempted == sat_add(records_written, dropped_records()) &&
               bytes_attempted == sat_add(bytes_written, bytes_dropped);
    }
};

// Bounded in-process final/health snapshot. Read with diagnostics(): lock-free,
// allocation-free, bounded retries; false means a concurrent publish collided on
// every retry (retry later). stop_output() publishes final=true once and keeps
// this snapshot alive even after the sink is closed or disabled.
struct DiagnosticSnapshot {
    bool enabled = false;
    bool configured = false;
    bool active = false;
    bool exclusive_owner = false;
    bool failed = false;
    bool final = false;
    bool drain_ok = false;
    int error_errno = 0;
    uint64_t records_attempted = 0;
    uint64_t records_written = 0;
    uint64_t frames_dropped = 0;
    uint64_t write_failures = 0;
    uint64_t bytes_attempted = 0;
    uint64_t bytes_written = 0;
    uint64_t bytes_dropped = 0;
    uint64_t partial_messages = 0;
    uint64_t steps = 0;
    uint64_t decode_steps = 0;
    uint64_t decode_streams = 0;
    uint64_t spec_streams = 0;
    uint64_t plain_streams = 0;
    uint64_t proposed = 0;
    uint64_t reached = 0;
    uint64_t accepted = 0;
    uint64_t committed = 0;
    uint64_t verify_rows = 0;
    uint64_t wasted = 0;
    uint64_t all_accepted = 0;
    uint64_t rejected = 0;
    uint64_t truncated = 0;
    uint64_t plain = 0;
    uint64_t cancelled = 0;
    uint64_t failed_streams = 0;
    uint64_t failed_steps = 0;
    uint64_t aggregates = 0;
    uint64_t detail_attempted = 0;
    uint64_t detail_written = 0;
    uint64_t detail_dropped = 0;
    uint64_t drain_engine_steps = 0;
    uint64_t version = 0;
    bool final_complete = false;
    uint64_t post_final_publishes = 0;
    // Refused records and their planned work.
    uint64_t invalid_slot_streams = 0;
    uint64_t invalid_slot_planned_proposed = 0;
    uint64_t invalid_slot_planned_verify_rows = 0;
    uint64_t invalid_capacity_streams = 0;
    uint64_t invalid_capacity_planned_proposed = 0;
    uint64_t invalid_capacity_planned_verify_rows = 0;
    uint64_t invalid_capacity_cancels = 0;
    uint64_t unmatched_completions = 0;
    uint64_t invariant_clamps = 0;
    // Planned work with no verified observation behind it.
    uint64_t unverified_failed_streams = 0;
    uint64_t unverified_failed_planned_proposed = 0;
    uint64_t unverified_failed_planned_verify_rows = 0;
    uint64_t unverified_cancelled_streams = 0;
    uint64_t unverified_cancelled_planned_proposed = 0;
    uint64_t unverified_cancelled_planned_verify_rows = 0;
    uint64_t unverified_cancelled_planned_unknown = 0;
    uint64_t unverified_partial_streams = 0;
    uint64_t unverified_partial_unreached = 0;
    // Split aggregates whose terminator never reached the sink.
    uint64_t split_aggregates = 0;
    uint64_t split_summary_missing = 0;
    uint64_t split_end_written = 0;
    uint64_t split_end_missing = 0;
    // Token delivery (client callbacks) and the callback wall time kept out of
    // the verify scope. committed counts model commits; these count delivery.
    uint64_t delivery_accepted = 0;
    uint64_t delivery_refused = 0;
    uint64_t delivery_suppressed = 0;
    uint64_t delivery_unattempted = 0;
    uint64_t delivery_streams = 0;
    uint64_t delivery_incomplete_streams = 0;
    uint64_t callback_ns = 0;
    // Built-but-unsubmitted frames: known lengths and unknown overflows kept
    // apart so a reader never has to read bytes_attempted as generated bytes.
    uint64_t unsubmitted_known_bytes = 0;
    uint64_t unsubmitted_unknown_records = 0;
    // Observed census of streams that did not complete, and of prefill streams.
    // Kept apart from the completed-stream totals above. `unknown` counts
    // callbacks that ran and threw: their outcome is not knowable.
    uint64_t interrupted_streams = 0;
    uint64_t interrupted_committed = 0;
    uint64_t interrupted_accepted = 0;
    uint64_t interrupted_refused = 0;
    uint64_t interrupted_suppressed = 0;
    uint64_t interrupted_unattempted = 0;
    uint64_t interrupted_unknown = 0;
    uint64_t prefill_streams = 0;
    uint64_t prefill_committed = 0;
    uint64_t prefill_accepted = 0;
    uint64_t prefill_refused = 0;
    uint64_t prefill_suppressed = 0;
    uint64_t prefill_unattempted = 0;
    uint64_t prefill_unknown = 0;

    uint64_t dropped_records() const { return sat_add(frames_dropped, write_failures); }
    bool loss_consistent() const {
        return records_attempted == sat_add(records_written, dropped_records()) &&
               bytes_attempted == sat_add(bytes_written, bytes_dropped) &&
               partial_messages <= write_failures &&
               detail_attempted == sat_add(detail_written, detail_dropped);
    }
};

// Seqlock over atomic words (no data races, single writer, bounded reader retry).
class DiagChannel {
public:
    enum Word : size_t {
        W_FLAGS = 0, W_ERRNO, W_ATTEMPTED, W_WRITTEN, W_FRAMES, W_FAILURES,
        W_BYTES_ATTEMPTED, W_BYTES_WRITTEN, W_BYTES_DROPPED, W_PARTIAL,
        W_STEPS, W_DECODE_STEPS, W_DECODE_STREAMS, W_SPEC_STREAMS, W_PLAIN_STREAMS,
        W_PROPOSED, W_REACHED, W_ACCEPTED, W_COMMITTED, W_VERIFY_ROWS, W_WASTED,
        W_ALL_ACCEPTED, W_REJECTED, W_TRUNCATED, W_PLAIN, W_CANCELLED,
        W_FAILED_STREAMS, W_FAILED_STEPS, W_AGGREGATES, W_DETAIL_ATTEMPTED,
        W_DETAIL_WRITTEN, W_DETAIL_DROPPED, W_DRAIN_STEPS, W_VERSION,
        W_INV_SLOT, W_INV_SLOT_PROPOSED, W_INV_SLOT_ROWS, W_INV_CAP, W_INV_CAP_PROPOSED,
        W_INV_CAP_ROWS, W_INV_CAP_CANCELS, W_UNMATCHED, W_CLAMPS,
        W_UNV_FAILED, W_UNV_FAILED_PROPOSED, W_UNV_FAILED_ROWS, W_UNV_CANCELLED,
        W_UNV_CANCELLED_PROPOSED, W_UNV_CANCELLED_ROWS, W_UNV_CANCELLED_UNKNOWN,
        W_UNV_PARTIAL, W_UNV_PARTIAL_UNREACHED,
        W_SPLIT_AGGREGATES, W_SPLIT_SUMMARY_MISSING, W_SPLIT_END_WRITTEN, W_SPLIT_END_MISSING,
        W_POST_FINAL, W_DELIVERY_ACCEPTED, W_DELIVERY_REFUSED, W_DELIVERY_SUPPRESSED,
        W_DELIVERY_UNATTEMPTED, W_DELIVERY_STREAMS, W_DELIVERY_INCOMPLETE,
        W_CALLBACK_NS, W_UNSUBMITTED_KNOWN_BYTES, W_UNSUBMITTED_UNKNOWN_RECORDS,
        W_INT_STREAMS, W_INT_COMMITTED, W_INT_ACCEPTED, W_INT_REFUSED, W_INT_SUPPRESSED,
        W_INT_UNATTEMPTED, W_INT_UNKNOWN,
        W_PRE_STREAMS, W_PRE_COMMITTED, W_PRE_ACCEPTED, W_PRE_REFUSED, W_PRE_SUPPRESSED,
        W_PRE_UNATTEMPTED, W_PRE_UNKNOWN, W_COUNT
    };

    DiagChannel() {
        for (auto &x : words_) x.store(0, std::memory_order_relaxed);
    }
    DiagChannel(const DiagChannel &) = delete;
    DiagChannel &operator=(const DiagChannel &) = delete;

    void reset() {
        seq_.fetch_add(1, std::memory_order_acq_rel);
        version_.store(0, std::memory_order_relaxed);
        for (auto &x : words_) x.store(0, std::memory_order_relaxed);
        seq_.fetch_add(1, std::memory_order_release);
    }

    void publish(const DiagnosticSnapshot &s) {
        const uint64_t flags =
            (s.enabled ? 1ULL : 0ULL) | (s.configured ? 2ULL : 0ULL) |
            (s.active ? 4ULL : 0ULL) | (s.exclusive_owner ? 8ULL : 0ULL) |
            (s.failed ? 16ULL : 0ULL) | (s.final ? 32ULL : 0ULL) |
            (s.drain_ok ? 64ULL : 0ULL) | (s.final_complete ? 128ULL : 0ULL);
        seq_.fetch_add(1, std::memory_order_acq_rel);
        auto st = [&](Word i, uint64_t v) { words_[i].store(v, std::memory_order_relaxed); };
        st(W_FLAGS, flags);
        st(W_ERRNO, uint64_t(s.error_errno < 0 ? 0 : s.error_errno));
        st(W_ATTEMPTED, s.records_attempted);
        st(W_WRITTEN, s.records_written);
        st(W_FRAMES, s.frames_dropped);
        st(W_FAILURES, s.write_failures);
        st(W_BYTES_ATTEMPTED, s.bytes_attempted);
        st(W_BYTES_WRITTEN, s.bytes_written);
        st(W_BYTES_DROPPED, s.bytes_dropped);
        st(W_PARTIAL, s.partial_messages);
        st(W_STEPS, s.steps);
        st(W_DECODE_STEPS, s.decode_steps);
        st(W_DECODE_STREAMS, s.decode_streams);
        st(W_SPEC_STREAMS, s.spec_streams);
        st(W_PLAIN_STREAMS, s.plain_streams);
        st(W_PROPOSED, s.proposed);
        st(W_REACHED, s.reached);
        st(W_ACCEPTED, s.accepted);
        st(W_COMMITTED, s.committed);
        st(W_VERIFY_ROWS, s.verify_rows);
        st(W_WASTED, s.wasted);
        st(W_ALL_ACCEPTED, s.all_accepted);
        st(W_REJECTED, s.rejected);
        st(W_TRUNCATED, s.truncated);
        st(W_PLAIN, s.plain);
        st(W_CANCELLED, s.cancelled);
        st(W_FAILED_STREAMS, s.failed_streams);
        st(W_FAILED_STEPS, s.failed_steps);
        st(W_AGGREGATES, s.aggregates);
        st(W_DETAIL_ATTEMPTED, s.detail_attempted);
        st(W_DETAIL_WRITTEN, s.detail_written);
        st(W_DETAIL_DROPPED, s.detail_dropped);
        st(W_DRAIN_STEPS, s.drain_engine_steps);
        st(W_INV_SLOT, s.invalid_slot_streams);
        st(W_INV_SLOT_PROPOSED, s.invalid_slot_planned_proposed);
        st(W_INV_SLOT_ROWS, s.invalid_slot_planned_verify_rows);
        st(W_INV_CAP, s.invalid_capacity_streams);
        st(W_INV_CAP_PROPOSED, s.invalid_capacity_planned_proposed);
        st(W_INV_CAP_ROWS, s.invalid_capacity_planned_verify_rows);
        st(W_INV_CAP_CANCELS, s.invalid_capacity_cancels);
        st(W_UNMATCHED, s.unmatched_completions);
        st(W_CLAMPS, s.invariant_clamps);
        st(W_UNV_FAILED, s.unverified_failed_streams);
        st(W_UNV_FAILED_PROPOSED, s.unverified_failed_planned_proposed);
        st(W_UNV_FAILED_ROWS, s.unverified_failed_planned_verify_rows);
        st(W_UNV_CANCELLED, s.unverified_cancelled_streams);
        st(W_UNV_CANCELLED_PROPOSED, s.unverified_cancelled_planned_proposed);
        st(W_UNV_CANCELLED_ROWS, s.unverified_cancelled_planned_verify_rows);
        st(W_UNV_CANCELLED_UNKNOWN, s.unverified_cancelled_planned_unknown);
        st(W_UNV_PARTIAL, s.unverified_partial_streams);
        st(W_UNV_PARTIAL_UNREACHED, s.unverified_partial_unreached);
        st(W_SPLIT_AGGREGATES, s.split_aggregates);
        st(W_SPLIT_SUMMARY_MISSING, s.split_summary_missing);
        st(W_SPLIT_END_WRITTEN, s.split_end_written);
        st(W_SPLIT_END_MISSING, s.split_end_missing);
        st(W_POST_FINAL, s.post_final_publishes);
        st(W_DELIVERY_ACCEPTED, s.delivery_accepted);
        st(W_DELIVERY_REFUSED, s.delivery_refused);
        st(W_DELIVERY_SUPPRESSED, s.delivery_suppressed);
        st(W_DELIVERY_UNATTEMPTED, s.delivery_unattempted);
        st(W_DELIVERY_STREAMS, s.delivery_streams);
        st(W_DELIVERY_INCOMPLETE, s.delivery_incomplete_streams);
        st(W_CALLBACK_NS, s.callback_ns);
        st(W_UNSUBMITTED_KNOWN_BYTES, s.unsubmitted_known_bytes);
        st(W_UNSUBMITTED_UNKNOWN_RECORDS, s.unsubmitted_unknown_records);
        st(W_INT_STREAMS, s.interrupted_streams);
        st(W_INT_COMMITTED, s.interrupted_committed);
        st(W_INT_ACCEPTED, s.interrupted_accepted);
        st(W_INT_REFUSED, s.interrupted_refused);
        st(W_INT_SUPPRESSED, s.interrupted_suppressed);
        st(W_INT_UNATTEMPTED, s.interrupted_unattempted);
        st(W_INT_UNKNOWN, s.interrupted_unknown);
        st(W_PRE_STREAMS, s.prefill_streams);
        st(W_PRE_COMMITTED, s.prefill_committed);
        st(W_PRE_ACCEPTED, s.prefill_accepted);
        st(W_PRE_REFUSED, s.prefill_refused);
        st(W_PRE_SUPPRESSED, s.prefill_suppressed);
        st(W_PRE_UNATTEMPTED, s.prefill_unattempted);
        st(W_PRE_UNKNOWN, s.prefill_unknown);
        (void)s.version;
        st(W_VERSION, version_.fetch_add(1, std::memory_order_relaxed) + 1);
        seq_.fetch_add(1, std::memory_order_release);
    }

    bool read(DiagnosticSnapshot &out) const {
        for (unsigned attempt = 0; attempt < kDiagReadAttempts; ++attempt) {
            const uint64_t s1 = seq_.load(std::memory_order_acquire);
            if (s1 & 1ULL) continue;
            uint64_t w[W_COUNT];
            for (size_t i = 0; i < W_COUNT; ++i)
                w[i] = words_[i].load(std::memory_order_relaxed);
            std::atomic_thread_fence(std::memory_order_acquire);
            if (seq_.load(std::memory_order_acquire) != s1) continue;
            const uint64_t flags = w[W_FLAGS];
            DiagnosticSnapshot s;
            s.enabled = (flags & 1ULL) != 0;
            s.configured = (flags & 2ULL) != 0;
            s.active = (flags & 4ULL) != 0;
            s.exclusive_owner = (flags & 8ULL) != 0;
            s.failed = (flags & 16ULL) != 0;
            s.final = (flags & 32ULL) != 0;
            s.drain_ok = (flags & 64ULL) != 0;
            s.final_complete = (flags & 128ULL) != 0;
            s.error_errno = int(w[W_ERRNO]);
            s.records_attempted = w[W_ATTEMPTED];
            s.records_written = w[W_WRITTEN];
            s.frames_dropped = w[W_FRAMES];
            s.write_failures = w[W_FAILURES];
            s.bytes_attempted = w[W_BYTES_ATTEMPTED];
            s.bytes_written = w[W_BYTES_WRITTEN];
            s.bytes_dropped = w[W_BYTES_DROPPED];
            s.partial_messages = w[W_PARTIAL];
            s.steps = w[W_STEPS];
            s.decode_steps = w[W_DECODE_STEPS];
            s.decode_streams = w[W_DECODE_STREAMS];
            s.spec_streams = w[W_SPEC_STREAMS];
            s.plain_streams = w[W_PLAIN_STREAMS];
            s.proposed = w[W_PROPOSED];
            s.reached = w[W_REACHED];
            s.accepted = w[W_ACCEPTED];
            s.committed = w[W_COMMITTED];
            s.verify_rows = w[W_VERIFY_ROWS];
            s.wasted = w[W_WASTED];
            s.all_accepted = w[W_ALL_ACCEPTED];
            s.rejected = w[W_REJECTED];
            s.truncated = w[W_TRUNCATED];
            s.plain = w[W_PLAIN];
            s.cancelled = w[W_CANCELLED];
            s.failed_streams = w[W_FAILED_STREAMS];
            s.failed_steps = w[W_FAILED_STEPS];
            s.aggregates = w[W_AGGREGATES];
            s.detail_attempted = w[W_DETAIL_ATTEMPTED];
            s.detail_written = w[W_DETAIL_WRITTEN];
            s.detail_dropped = w[W_DETAIL_DROPPED];
            s.drain_engine_steps = w[W_DRAIN_STEPS];
            s.version = w[W_VERSION];
            s.invalid_slot_streams = w[W_INV_SLOT];
            s.invalid_slot_planned_proposed = w[W_INV_SLOT_PROPOSED];
            s.invalid_slot_planned_verify_rows = w[W_INV_SLOT_ROWS];
            s.invalid_capacity_streams = w[W_INV_CAP];
            s.invalid_capacity_planned_proposed = w[W_INV_CAP_PROPOSED];
            s.invalid_capacity_planned_verify_rows = w[W_INV_CAP_ROWS];
            s.invalid_capacity_cancels = w[W_INV_CAP_CANCELS];
            s.unmatched_completions = w[W_UNMATCHED];
            s.invariant_clamps = w[W_CLAMPS];
            s.unverified_failed_streams = w[W_UNV_FAILED];
            s.unverified_failed_planned_proposed = w[W_UNV_FAILED_PROPOSED];
            s.unverified_failed_planned_verify_rows = w[W_UNV_FAILED_ROWS];
            s.unverified_cancelled_streams = w[W_UNV_CANCELLED];
            s.unverified_cancelled_planned_proposed = w[W_UNV_CANCELLED_PROPOSED];
            s.unverified_cancelled_planned_verify_rows = w[W_UNV_CANCELLED_ROWS];
            s.unverified_cancelled_planned_unknown = w[W_UNV_CANCELLED_UNKNOWN];
            s.unverified_partial_streams = w[W_UNV_PARTIAL];
            s.unverified_partial_unreached = w[W_UNV_PARTIAL_UNREACHED];
            s.split_aggregates = w[W_SPLIT_AGGREGATES];
            s.split_summary_missing = w[W_SPLIT_SUMMARY_MISSING];
            s.split_end_written = w[W_SPLIT_END_WRITTEN];
            s.split_end_missing = w[W_SPLIT_END_MISSING];
            s.post_final_publishes = w[W_POST_FINAL];
            s.delivery_accepted = w[W_DELIVERY_ACCEPTED];
            s.delivery_refused = w[W_DELIVERY_REFUSED];
            s.delivery_suppressed = w[W_DELIVERY_SUPPRESSED];
            s.delivery_unattempted = w[W_DELIVERY_UNATTEMPTED];
            s.delivery_streams = w[W_DELIVERY_STREAMS];
            s.delivery_incomplete_streams = w[W_DELIVERY_INCOMPLETE];
            s.callback_ns = w[W_CALLBACK_NS];
            s.unsubmitted_known_bytes = w[W_UNSUBMITTED_KNOWN_BYTES];
            s.unsubmitted_unknown_records = w[W_UNSUBMITTED_UNKNOWN_RECORDS];
            s.interrupted_streams = w[W_INT_STREAMS];
            s.interrupted_committed = w[W_INT_COMMITTED];
            s.interrupted_accepted = w[W_INT_ACCEPTED];
            s.interrupted_refused = w[W_INT_REFUSED];
            s.interrupted_suppressed = w[W_INT_SUPPRESSED];
            s.interrupted_unattempted = w[W_INT_UNATTEMPTED];
            s.interrupted_unknown = w[W_INT_UNKNOWN];
            s.prefill_streams = w[W_PRE_STREAMS];
            s.prefill_committed = w[W_PRE_COMMITTED];
            s.prefill_accepted = w[W_PRE_ACCEPTED];
            s.prefill_refused = w[W_PRE_REFUSED];
            s.prefill_suppressed = w[W_PRE_SUPPRESSED];
            s.prefill_unattempted = w[W_PRE_UNATTEMPTED];
            s.prefill_unknown = w[W_PRE_UNKNOWN];
            out = s;
            return true;
        }
        out = DiagnosticSnapshot{};
        return false;
    }

private:
    std::atomic<uint64_t> seq_{0};
    std::atomic<uint64_t> version_{0};
    std::atomic<uint64_t> words_[W_COUNT];
};

inline uint64_t delta_ns(uint64_t start, uint64_t end) {
    return end > start ? end - start : 0u;
}

inline uint64_t steady_now_ns(void *) {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return ns > 0 ? static_cast<uint64_t>(ns) : 0u;
}

inline uint64_t now_ns() { return steady_now_ns(nullptr); }

inline double safe_div(double a, double b) {
    if (!(b > 0.0) || !std::isfinite(a) || !std::isfinite(b)) return 0.0;
    const double v = a / b;
    return std::isfinite(v) ? v : 0.0;
}

inline double ns_to_ms(uint64_t ns) { return static_cast<double>(ns) / 1'000'000.0; }

inline double rate_per_ms(uint64_t count, uint64_t ns) {
    if (!ns) return 0.0;
    return safe_div(static_cast<double>(count) / (static_cast<double>(ns) / 1'000'000.0), 1.0);
}

inline bool parse_flag(const char *value, bool &out) {
    if (!value) {
        out = false;
        return true;
    }
    if (value[0] == '0' && value[1] == '\0') {
        out = false;
        return true;
    }
    if (value[0] == '1' && value[1] == '\0') {
        out = true;
        return true;
    }
    return false;
}

// Strict decimal fd parser. Telemetry only accepts an inherited dedicated
// descriptor (fd >= 3) that is already O_NONBLOCK; no path is ever opened.
inline bool parse_fd_value(const char *value, int &fd, bool &present) {
    if (!value) {
        present = false;
        return true;
    }
    present = true;
    if (!value[0] || value[0] == '0') return false;
    int64_t v = 0;
    for (const char *p = value; *p; ++p) {
        if (*p < '0' || *p > '9') return false;
        v = v * 10 + (*p - '0');
        if (v > 1'000'000) return false;
    }
    if (v < 3 || v > std::numeric_limits<int>::max()) return false;
    fd = static_cast<int>(v);
    return true;
}

// Complete startup validation: enabled rank 0 requires an explicit fd, while a
// stray fd with telemetry off is rejected instead of silently ignored.
inline bool parse_output_config(const char *flag_value, const char *fd_value, bool rank0,
                                bool &enabled, int &fd) {
    bool present = false;
    enabled = false;
    fd = -1;
    if (!parse_flag(flag_value, enabled)) return false;
    if (!parse_fd_value(fd_value, fd, present)) return false;
    if (present && !enabled) return false;
    if (enabled && rank0 && !present) return false;
    return true;
}

inline uint64_t splitmix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t anonymous_run_id(uint64_t entropy) { return splitmix64(entropy); }

inline bool row_emitting(uint32_t row_flags) { return (row_flags & 2u) != 0u; }

inline bool should_emit_periodic(uint64_t engine_steps) {
    return engine_steps != 0u && (engine_steps % kEmitEverySteps) == 0u;
}

inline uint32_t concurrency_bucket(uint32_t s) {
    if (s <= 1u) return 0u;
    if (s == 2u) return 1u;
    if (s <= 4u) return 2u;
    if (s <= 8u) return 3u;
    return 4u;
}

inline const char *outcome_name(StreamOutcome o) {
    switch (o) {
    case StreamOutcome::Plain: return "plain";
    case StreamOutcome::AllAccepted: return "all_accepted";
    case StreamOutcome::Rejected: return "rejected";
    case StreamOutcome::Truncated: return "truncated";
    case StreamOutcome::Cancelled: return "cancelled";
    case StreamOutcome::Failed: return "failed";
    }
    return "failed";
}

inline const char *stop_name(StopReason s) {
    switch (s) {
    case StopReason::None: return "none";
    case StopReason::Eos: return "eos";
    case StopReason::Remaining: return "remaining";
    case StopReason::Other: return "other";
    }
    return "other";
}

inline const char *source_name(DraftSource s) {
    switch (s) {
    case DraftSource::None: return "none";
    case DraftSource::Suffix: return "suffix";
    case DraftSource::External: return "external";
    case DraftSource::DSpark: return "dspark";
    case DraftSource::DFly: return "dfly";
    case DraftSource::DSpine2: return "dspine2";
    }
    return "none";
}

// Compare the actual committed decode tokens against the actual proposed draft tokens.
// Token values never leave this function; only counts and an outcome classification do.
inline StopReason stop_after_emitted(const uint32_t *emitted, uint32_t committed,
                                     uint32_t remaining, uint32_t eos_token_id) {
    if (eos_token_id && committed > 0u && emitted && emitted[committed - 1u] == eos_token_id)
        return StopReason::Eos;
    if (remaining != std::numeric_limits<uint32_t>::max() && committed >= remaining)
        return StopReason::Remaining;
    return StopReason::Other;
}

inline StopReason stop_after_rejection(const uint32_t *emitted, uint32_t accepted,
                                       uint32_t committed, uint32_t remaining,
                                       uint32_t eos_token_id) {
    if (eos_token_id && committed > accepted && emitted && emitted[accepted] == eos_token_id)
        return StopReason::Eos;
    if (remaining != std::numeric_limits<uint32_t>::max() && committed >= remaining)
        return StopReason::Remaining;
    return StopReason::None;
}

inline VerifyObservation observe_verify_decision(const uint32_t *drafts, uint32_t draft_count,
                                                 const uint32_t *emitted, uint32_t committed_count,
                                                 uint32_t verify_rows, uint32_t remaining,
                                                 uint32_t eos_token_id,
                                                 const VerifierDecision *decision = nullptr) {
    VerifyObservation out;
    out.verify_rows = verify_rows;
    const uint32_t k = std::min(draft_count, verify_rows > 0u ? verify_rows - 1u : 0u);
    const uint32_t committed = std::min(committed_count, verify_rows);
    out.committed = committed;
    if (!k) {
        out.outcome = StreamOutcome::Plain;
        out.stop = StopReason::None;
        return out;
    }
    if (decision && decision->valid) {
        const uint32_t accepted = std::min(decision->accepted, k);
        if (decision->rejected && accepted < k) {
            out.accepted = accepted;
            out.reached = accepted + 1u;
            out.reject_depth = accepted;
            out.outcome = StreamOutcome::Rejected;
            out.stop = stop_after_rejection(emitted, accepted, committed, remaining, eos_token_id);
            return out;
        }
        out.accepted = accepted;
        out.reached = accepted;
        if (accepted == k && committed == k + 1u) {
            out.outcome = StreamOutcome::AllAccepted;
            out.stop = (eos_token_id && emitted && committed > 0u &&
                        emitted[committed - 1u] == eos_token_id)
                           ? StopReason::Eos
                           : StopReason::None;
            return out;
        }
        out.outcome = StreamOutcome::Truncated;
        out.stop = stop_after_emitted(emitted, committed, remaining, eos_token_id);
        return out;
    }
    uint32_t matched = 0;
    bool rejected = false;
    while (matched < std::min(k, committed)) {
        if (!drafts || !emitted || emitted[matched] != drafts[matched]) {
            rejected = true;
            break;
        }
        ++matched;
    }
    if (rejected) {
        out.accepted = matched;
        out.reached = matched + 1u;
        out.reject_depth = matched;
        out.outcome = StreamOutcome::Rejected;
        out.stop = stop_after_rejection(emitted, matched, committed, remaining, eos_token_id);
        return out;
    }
    out.accepted = matched;
    out.reached = matched;
    if (committed == k + 1u) {
        out.outcome = StreamOutcome::AllAccepted;
        out.stop = (eos_token_id && emitted && emitted[k] == eos_token_id) ? StopReason::Eos
                                                                            : StopReason::None;
        return out;
    }
    out.outcome = StreamOutcome::Truncated;
    out.stop = stop_after_emitted(emitted, committed, remaining, eos_token_id);
    return out;
}

inline VerifierDecision decision_from_tokens(const uint32_t *drafts, uint32_t draft_count,
                                             const uint32_t *emitted, uint32_t committed) {
    VerifierDecision d;
    d.valid = true;
    const uint32_t limit = std::min(draft_count, committed);
    for (uint32_t r = 0; r < limit; ++r) {
        if (!drafts || !emitted || emitted[r] != drafts[r]) {
            d.rejected = true;
            return d;
        }
        ++d.accepted;
    }
    return d;
}

struct PendingStream {
    uint32_t slot = 0;
    uint32_t proposed = 0;
    uint32_t verify_rows = 0;
    uint32_t reached = 0;
    uint32_t accepted = 0;
    uint32_t committed = 0;
    uint32_t reject_depth = 0;
    uint64_t alloc_gen = 0;
    uint8_t outcome = 0;
    uint8_t stop = 0;
    uint8_t source = 0;
    bool greedy = false;
    bool rollback = false;
    bool pending = false;
    bool cancel_record = false;
    bool planned_known = false; // cancel record carries caller-supplied planned work
    // Client callback outcome for this stream's emit loop. Model commits stay in
    // `committed`; these count what was actually delivered.
    uint32_t delivered_accepted = 0;
    uint32_t delivered_refused = 0;
    uint32_t delivered_suppressed = 0;
    uint32_t delivered_unattempted = 0;
    // Observed census of a stream whose emit loop did not complete. Absent
    // (observed_known == false) means the producer never observed that loop, so
    // the record stays unknown; present means these side effects really happened.
    StreamCensus observed{};
    bool observed_known = false;
};

struct StepScratch {
    uint64_t start_ns = 0;
    uint64_t step_seq = 0;
    uint64_t draft_ns = 0;
    uint64_t proposal_ns = 0;
    uint64_t verify_ns = 0;
    uint64_t rollback_ns = 0;
    uint64_t wall_ns = 0;
    uint32_t plan_rows = 0;
    uint32_t decode_count = 0;
    uint32_t cancel_count = 0;
    uint32_t record_count = 0;
    uint32_t max_pos = 0;
    bool active = false;
    bool draft_work = false;
    PendingStream rec[kMaxSlots]{};
    uint64_t proposed_by_pos[kMaxK]{};
    uint64_t reached_by_pos[kMaxK]{};
    uint64_t accepted_by_pos[kMaxK]{};
    uint64_t rejection_depth_hist[kMaxK]{};
    uint64_t overflow_proposed = 0;
    uint64_t overflow_reached = 0;
    uint64_t overflow_accepted = 0;
    uint64_t rejection_depth_overflow = 0;
    InvalidCensus invalid{};
    UnverifiedCensus unverified{};
    uint64_t clamps_at_begin = 0;
    // Client callback wall time removed from the shared verify scope.
    uint64_t callback_ns = 0;
    DeliveryCensus delivery{};
    // Observed census of streams that did not complete, and of prefill streams.
    // Neither is part of the completed-stream totals.
    ObservedCensus interrupted{};
    ObservedCensus prefill{};
};

struct LineBuffer {
    std::unique_ptr<char[]> storage;
    char *data = nullptr;
    size_t size = 0;
    bool overflow = false;

    LineBuffer() = default;
    LineBuffer(const LineBuffer &) = delete;
    LineBuffer &operator=(const LineBuffer &) = delete;

    void ensure() {
        if (!storage) storage.reset(new (std::nothrow) char[kMaxRecordBytes]);
        data = storage.get();
        overflow = data == nullptr;
    }
    void clear() {
        ensure();
        size = 0;
        overflow = data == nullptr;
    }
    void scrub() {
        if (storage) explicit_bzero(storage.get(), kMaxRecordBytes);
        data = storage.get();
        size = 0;
        overflow = data == nullptr;
    }
    void append(const char *s, size_t n) {
        if (overflow) return;
        if (n > kMaxRecordBytes - size) {
            overflow = true;
            return;
        }
        std::memcpy(data + size, s, n);
        size += n;
    }
    void put(char c) {
        if (overflow) return;
        if (size >= kMaxRecordBytes) {
            overflow = true;
            return;
        }
        data[size++] = c;
    }
    void puts(const char *s) { append(s, std::strlen(s)); }
    __attribute__((format(printf, 2, 3))) void printf(const char *fmt, ...) {
        if (overflow) return;
        const size_t rem = kMaxRecordBytes - size;
        va_list ap;
        va_start(ap, fmt);
        const int need = std::vsnprintf(data + size, rem, fmt, ap);
        va_end(ap);
        if (need < 0 || size_t(need) >= rem) {
            overflow = true;
            return;
        }
        size += size_t(need);
    }
};

// Every split-aggregate piece must fit the framing bound. A piece that does not
// is dropped and accounted by its caller; it is never emitted oversized.
inline bool fits_split_frame(const LineBuffer &b) {
    return !b.overflow && b.size <= kMaxSplitSummaryBytes;
}

// Same %.6f rounding as the fixed format. When trim_trailing is set, redundant
// trailing fractional zeros (and a bare trailing dot) are dropped: the JSON
// number denotes the exact same value with the same unit and no field removed.
inline void append_fixed6(LineBuffer &out, double v, bool trim_trailing) {
    if (!trim_trailing) {
        out.printf("%.6f", v);
        return;
    }
    char buf[512];
    const int n = std::snprintf(buf, sizeof(buf), "%.6f", v);
    if (n < 0 || static_cast<size_t>(n) >= sizeof(buf)) {
        out.printf("%.6f", v);
        return;
    }
    size_t len = static_cast<size_t>(n);
    if (std::strchr(buf, '.') != nullptr) {
        while (len > 0 && buf[len - 1] == '0') --len;
        if (len > 0 && buf[len - 1] == '.') --len;
        buf[len] = '\0';
    }
    out.puts(buf);
}

inline bool exclusive_fd_check(int fd, const struct stat &target, int &err) {
    DIR *dir = ::opendir("/proc/self/fd");
    if (!dir) {
        err = errno ? errno : ENOENT;
        return false;
    }
    bool alias = false;
    while (struct dirent *ent = ::readdir(dir)) {
        if (ent->d_name[0] < '0' || ent->d_name[0] > '9') continue;
        char *end = nullptr;
        const long other = std::strtol(ent->d_name, &end, 10);
        if (!end || *end != '\0' || other < 0 || other > std::numeric_limits<int>::max()) continue;
        if (int(other) == fd) continue;
        struct stat st {};
        if (::fstat(int(other), &st) != 0) continue;
        if (S_ISSOCK(st.st_mode) && st.st_dev == target.st_dev && st.st_ino == target.st_ino) {
            alias = true;
            break;
        }
    }
    (void)::closedir(dir);
    if (alias) {
        err = EEXIST;
        return false;
    }
    return true;
}

// Accepts only a private unnamed connected AF_UNIX SOCK_SEQPACKET endpoint:
// atomic message sends, no partial-frame state, no filesystem/abstract address.
// Alias scan establishes exclusive ownership in-process; CLOEXEC is set+verified
// last so every rejection leaves the caller's flags untouched.
inline bool validate_output_fd(int fd, int &err, bool &exclusive) {
    err = 0;
    exclusive = false;
    if (fd < 3) {
        err = EINVAL;
        return false;
    }
    const int fl = ::fcntl(fd, F_GETFL);
    if (fl < 0) {
        err = errno;
        return false;
    }
    if (!(fl & O_NONBLOCK)) {
        err = EINVAL;
        return false;
    }
    if ((fl & O_ACCMODE) == O_RDONLY) {
        err = EBADF;
        return false;
    }
    const int fdfl = ::fcntl(fd, F_GETFD);
    if (fdfl < 0) {
        err = errno;
        return false;
    }
    struct stat st {};
    if (::fstat(fd, &st) != 0) {
        err = errno;
        return false;
    }
    if (S_ISDIR(st.st_mode)) {
        err = EISDIR;
        return false;
    }
    if (!S_ISSOCK(st.st_mode)) {
        err = EINVAL;
        return false;
    }
    int type = 0;
    socklen_t type_len = sizeof(type);
    if (::getsockopt(fd, SOL_SOCKET, SO_TYPE, &type, &type_len) != 0 || type != SOCK_SEQPACKET) {
        err = errno ? errno : EINVAL;
        if (!err || type != SOCK_SEQPACKET) err = EINVAL;
        return false;
    }
    int domain = 0;
    socklen_t dom_len = sizeof(domain);
    if (::getsockopt(fd, SOL_SOCKET, SO_DOMAIN, &domain, &dom_len) != 0 || domain != AF_UNIX) {
        err = EINVAL;
        return false;
    }
    struct sockaddr_storage local {};
    socklen_t local_len = sizeof(local);
    if (::getsockname(fd, reinterpret_cast<struct sockaddr *>(&local), &local_len) != 0 ||
        local_len != sizeof(sa_family_t) || local.ss_family != AF_UNIX) {
        err = errno ? errno : EINVAL;
        if (local_len != sizeof(sa_family_t) || local.ss_family != AF_UNIX) err = EINVAL;
        return false;
    }
    struct sockaddr_storage peer {};
    socklen_t peer_len = sizeof(peer);
    if (::getpeername(fd, reinterpret_cast<struct sockaddr *>(&peer), &peer_len) != 0 ||
        peer_len != sizeof(sa_family_t) || peer.ss_family != AF_UNIX) {
        err = errno ? errno : EINVAL;
        if (peer_len != sizeof(sa_family_t) || peer.ss_family != AF_UNIX) err = EINVAL;
        return false;
    }
    if (!exclusive_fd_check(fd, st, err)) return false;
    if (::fcntl(fd, F_SETFD, FD_CLOEXEC) != 0) {
        err = errno;
        return false;
    }
    const int after = ::fcntl(fd, F_GETFD);
    if (after < 0 || !(after & FD_CLOEXEC)) {
        err = after < 0 ? errno : EIO;
        return false;
    }
    exclusive = true;
    return true;
}

// Atomic seqpacket send; MSG_NOSIGNAL never consumes/mutates pending SIGPIPE.
inline ssize_t safe_fd_write(int fd, const char *p, size_t n) {
    return ::send(fd, p, n, MSG_NOSIGNAL | MSG_DONTWAIT);
}

// One bounded send path: no pending suffix, no poll, no signal mask edits.
// Every submit() updates records_attempted/bytes_attempted exactly once and then
// exactly one of written/dropped/failed_write, so attempted == written + drops.
struct OutputSink {
    int fd = -1;
    bool active = false;
    bool owns_fd = false;
    bool exclusive_owner = false;
    bool failed = false;
    bool ever_configured = false;
    int error_errno = 0;
    uint64_t records_attempted = 0;
    uint64_t records_written = 0;
    uint64_t frames_dropped = 0;
    uint64_t write_failures = 0;
    uint64_t bytes_attempted = 0;
    uint64_t bytes_written = 0;
    uint64_t bytes_dropped = 0;
    uint64_t partial_messages = 0;
    // Frames that were built and measured but never submitted because they
    // break a framing bound, kept apart from frames whose length is genuinely
    // unknown (formatter overflow). bytes_attempted/bytes_dropped stay the
    // ledger of submitted lengths, so record and byte equality still hold and
    // no emitted field changes.
    uint64_t unsubmitted_known_bytes = 0;
    uint64_t unsubmitted_unknown_records = 0;

    ~OutputSink() { stop(); }

    OutputSink() = default;
    OutputSink(const OutputSink &) = delete;
    OutputSink &operator=(const OutputSink &) = delete;

    void clear_counters() {
        records_attempted = records_written = frames_dropped = write_failures = 0;
        bytes_attempted = bytes_written = bytes_dropped = partial_messages = 0;
        unsubmitted_known_bytes = unsubmitted_unknown_records = 0;
    }

    void reset() {
        stop();
        fd = -1;
        active = false;
        owns_fd = false;
        exclusive_owner = false;
        failed = false;
        ever_configured = false;
        error_errno = 0;
        clear_counters();
    }

    void attempt(size_t n) {
        ++records_attempted;
        bytes_attempted = sat_add(bytes_attempted, uint64_t(n));
    }
    void mark_written(size_t n) {
        ++records_written;
        bytes_written = sat_add(bytes_written, uint64_t(n));
    }
    void mark_dropped(size_t n) {
        ++frames_dropped;
        bytes_dropped = sat_add(bytes_dropped, uint64_t(n));
    }
    void note_unbuilt_drop() {
        ++records_attempted;
        ++frames_dropped;
    }
    // Fully built and measured, rejected by a framing bound: the record is
    // accounted and its known length is kept apart from the submitted bytes.
    void note_unsubmitted_known(size_t n) {
        note_unbuilt_drop();
        unsubmitted_known_bytes = sat_add(unsubmitted_known_bytes, uint64_t(n));
    }
    // The formatter overflowed, so the length is unknown: counted as a record
    // and never guessed as bytes.
    void note_unsubmitted_unknown() {
        note_unbuilt_drop();
        ++unsubmitted_unknown_records;
    }
    void mark_failed(size_t n, size_t wrote, int err, bool partial) {
        if (partial) ++partial_messages;
        if (wrote) bytes_written = sat_add(bytes_written, uint64_t(wrote));
        bytes_dropped = sat_add(bytes_dropped, uint64_t(n - std::min(n, wrote)));
        ++write_failures;
        if (!failed) {
            failed = true;
            error_errno = err ? err : EIO;
        } else if (!error_errno) {
            error_errno = err ? err : EIO;
        }
    }

    bool start(int new_fd, bool record_refusal = true) {
        // Refuse before mutating anything: a rejected restart must not close the
        // descriptor this sink owns, must not adopt the rejected one and must not
        // erase the delivery ledger. The descriptor already held by the sink is an
        // alias in this process, exactly like a dup() of it.
        if (active && new_fd == fd) return false;
        int err = 0;
        bool exclusive = false;
        if (!validate_output_fd(new_fd, err, exclusive)) {
            // Only a sink that never owned a descriptor has nothing to preserve,
            // and after a terminal snapshot even that reason must stay frozen.
            if (record_refusal && !ever_configured) error_errno = err;
            return false;
        }
        if (active) stop();
        clear_counters();
        failed = false;
        error_errno = 0;
        fd = new_fd;
        active = true;
        owns_fd = true;
        exclusive_owner = exclusive;
        ever_configured = true;
        return true;
    }

    bool submit(const char *data, size_t n) {
        if (!data || n == 0 || n > kMaxRecordBytes) {
            attempt(n);
            mark_dropped(n);
            return false;
        }
        attempt(n);
        if (!active) {
            mark_dropped(n);
            return false;
        }
        if (failed) {
            mark_failed(n, 0, error_errno, false);
            return false;
        }
        for (unsigned tries = 0; tries < kMaxSendAttempts; ++tries) {
            errno = 0;
            const ssize_t w = safe_fd_write(fd, data, n);
            if (w == ssize_t(n)) {
                mark_written(n);
                return true;
            }
            if (w > 0) {
                mark_failed(n, size_t(w), EPROTO, true);
                return false;
            }
            const int e = w == 0 ? EIO : errno;
            if (w < 0 && e == EINTR) {
                if (tries + 1u < kMaxSendAttempts) continue;
                mark_dropped(n); // exhausted shared attempt budget: drop whole frame
                return false;
            }
            if (w < 0 && (e == EAGAIN || e == EWOULDBLOCK || e == ENOBUFS || e == EMSGSIZE)) {
                mark_dropped(n);
                return false;
            }
            mark_failed(n, 0, e, false);
            return false;
        }
        mark_dropped(n);
        return false;
    }

    // Close only; no poll, drain spin, or writer join.
    void stop() {
        if (owns_fd && fd >= 0) {
            (void)::close(fd);
            owns_fd = false;
        }
        active = false;
        fd = -1;
    }

    OutputHealth health() const {
        OutputHealth h;
        h.configured = ever_configured;
        h.active = active;
        h.exclusive_owner = exclusive_owner;
        h.failed = failed;
        h.error_errno = error_errno;
        h.records_attempted = records_attempted;
        h.records_written = records_written;
        h.frames_dropped = frames_dropped;
        h.write_failures = write_failures;
        h.bytes_attempted = bytes_attempted;
        h.bytes_written = bytes_written;
        h.bytes_dropped = bytes_dropped;
        h.partial_messages = partial_messages;
        h.unsubmitted_known_bytes = unsubmitted_known_bytes;
        h.unsubmitted_unknown_records = unsubmitted_unknown_records;
        return h;
    }
};

struct SpecState {
    using ClockFn = uint64_t (*)(void *);
    ClockFn clock = &steady_now_ns;
    void *clock_ctx = nullptr;

    TotalStats total{};
    SlotStats slots[kMaxSlots]{};
    SlotGenStats slot_gens[kMaxSlotGens]{};
    uint32_t slot_gen_count = 0;
    uint64_t slot_gen_overflow = 0;
    Counts by_s[kMaxSlots + 1]{};
    Counts buckets[kBucketCount]{};
    StepScratch scratch{};
    uint32_t max_proposed_seen = 0;
    uint64_t step_seq = 0;
    uint64_t run_id = 0;
    uint64_t invalid_streams = 0;
    uint64_t invariant_clamps = 0;
    bool drain_emitted = false;
    bool drain_written = false;
    bool final_published = false;
    uint64_t final_engine_steps = 0;
    bool final_complete = false;
    uint64_t next_aggregate_id = 0;
    uint64_t detail_attempted = 0;
    uint64_t detail_written = 0;
    uint64_t detail_dropped = 0;
    InvalidCensus invalid{};
    UnverifiedCensus unverified{};
    SplitCensus split{};
    uint64_t post_final_publishes = 0;
    DiagChannel *diag = nullptr;
    LineBuffer work_buf{};
    OutputSink sink{};
    // Rare-path tables last so they do not sit between the hot per-step members.
    SlotUnverified slot_unverified[kMaxSlots]{};
    SlotUnverified gen_unverified[kMaxSlotGens]{};
    DeliveryCensus delivery{};
    DeliveryCensus slot_delivery[kMaxSlots]{};
    DeliveryCensus gen_delivery[kMaxSlotGens]{};
    uint64_t callback_ns = 0;
    // D222 per-ordinal decisions (bounded by kSpecBatchRows rows per step).
    // Explicit synthetic opt-in only; ordinary telemetry never sets this.
    bool synthetic_decisions = false;
    std::array<dec_cap::DecisionRecord, dec_cap::kMaxDecisions> dec{};
    uint32_t dec_n = 0;
    // Run-wide observed census of interrupted streams and of prefill streams.
    ObservedCensus interrupted{};
    ObservedCensus prefill{};
    ObservedCensus slot_prefill[kMaxSlots]{};

    ~SpecState() {
        scrub_sensitive();
        sink.stop();
    }

    void scrub_sensitive() {
        explicit_bzero(dec.data(), dec.size() * sizeof(dec[0]));
        dec_n = 0;
        work_buf.scrub();
        synthetic_decisions = false;
    }

    uint64_t now() const { return clock ? clock(clock_ctx) : 0u; }

    // FILE* path is the offline/tmpfile serializer; it shares the exact same
    // attempt/outcome ledger as the descriptor sink.
    bool write_file_line(FILE *out, const char *data, size_t size) {
        if (!out || !data || !size) {
            if (data && size) sink.note_unsubmitted_known(size);
            else sink.note_unsubmitted_unknown();
            return false;
        }
        sink.attempt(size);
        errno = 0;
        const size_t wrote = std::fwrite(data, 1, size, out);
        const int flush_rc = std::fflush(out);
        const int e = errno;
        const bool ok = wrote == size && flush_rc == 0 && std::ferror(out) == 0;
        if (ok) {
            sink.mark_written(size);
            return true;
        }
        const size_t got = flush_rc == 0 && wrote < size ? wrote : 0u;
        sink.mark_failed(size, got, e ? e : EIO, got > 0u && got < size);
        return false;
    }

    // Account one built frame that a framing bound refused. The length is known
    // unless the formatter overflowed, and the two cases are kept apart.
    void note_unsent(const LineBuffer &b) {
        if (b.overflow || !b.data) sink.note_unsubmitted_unknown();
        else sink.note_unsubmitted_known(b.size);
    }

    void publish_diag(bool final_flag = false) {
        if (!diag) return;
        // A publish after the terminal one supersedes the terminal numbers; count
        // it so a reader can tell that "final" is no longer the last word.
        if (final_published && !final_flag) ++post_final_publishes;
        DiagnosticSnapshot s;
        const OutputHealth h = sink.health();
        s.enabled = true;
        s.configured = h.configured;
        s.active = h.active;
        s.exclusive_owner = h.exclusive_owner;
        s.failed = h.failed;
        s.final = final_flag || final_published;
        s.drain_ok = drain_written;
        s.error_errno = h.error_errno;
        s.records_attempted = h.records_attempted;
        s.records_written = h.records_written;
        s.frames_dropped = h.frames_dropped;
        s.write_failures = h.write_failures;
        s.bytes_attempted = h.bytes_attempted;
        s.bytes_written = h.bytes_written;
        s.bytes_dropped = h.bytes_dropped;
        s.partial_messages = h.partial_messages;
        s.steps = total.steps;
        s.decode_steps = total.decode_steps;
        s.decode_streams = total.decode_streams;
        s.spec_streams = total.spec_streams;
        s.plain_streams = total.plain_streams;
        s.proposed = total.proposed;
        s.reached = total.reached;
        s.accepted = total.accepted;
        s.committed = total.committed;
        s.verify_rows = total.verify_rows;
        s.wasted = total.wasted_verify_rows;
        s.all_accepted = total.all_accepted;
        s.rejected = total.rejected;
        s.truncated = total.truncated;
        s.plain = total.plain;
        s.cancelled = total.cancelled;
        s.failed_streams = total.failed_streams;
        s.failed_steps = total.failed_steps;
        s.aggregates = next_aggregate_id;
        s.detail_attempted = detail_attempted;
        s.detail_written = detail_written;
        s.detail_dropped = detail_dropped;
        s.drain_engine_steps = final_engine_steps;
        s.final_complete = final_complete;
        s.post_final_publishes = post_final_publishes;
        s.invalid_slot_streams = invalid.slot_streams;
        s.invalid_slot_planned_proposed = invalid.slot_planned_proposed;
        s.invalid_slot_planned_verify_rows = invalid.slot_planned_verify_rows;
        s.invalid_capacity_streams = invalid.capacity_streams;
        s.invalid_capacity_planned_proposed = invalid.capacity_planned_proposed;
        s.invalid_capacity_planned_verify_rows = invalid.capacity_planned_verify_rows;
        s.invalid_capacity_cancels = invalid.capacity_cancels;
        s.unmatched_completions = invalid.unmatched_completions;
        s.invariant_clamps = invalid.clamps;
        s.unverified_failed_streams = unverified.failed_streams;
        s.unverified_failed_planned_proposed = unverified.failed_planned_proposed;
        s.unverified_failed_planned_verify_rows = unverified.failed_planned_verify_rows;
        s.unverified_cancelled_streams = unverified.cancelled_streams;
        s.unverified_cancelled_planned_proposed = unverified.cancelled_planned_proposed;
        s.unverified_cancelled_planned_verify_rows = unverified.cancelled_planned_verify_rows;
        s.unverified_cancelled_planned_unknown = unverified.cancelled_planned_unknown;
        s.unverified_partial_streams = unverified.partial_streams;
        s.unverified_partial_unreached = unverified.partial_unreached;
        s.split_aggregates = split.aggregates;
        s.split_summary_missing = split.summary_missing;
        s.split_end_written = split.end_written;
        s.split_end_missing = split.end_missing;
        s.delivery_accepted = delivery.accepted;
        s.delivery_refused = delivery.refused;
        s.delivery_suppressed = delivery.suppressed;
        s.delivery_unattempted = delivery.unattempted;
        s.delivery_streams = delivery.streams;
        s.delivery_incomplete_streams = delivery.incomplete_streams;
        s.callback_ns = callback_ns;
        s.unsubmitted_known_bytes = h.unsubmitted_known_bytes;
        s.unsubmitted_unknown_records = h.unsubmitted_unknown_records;
        s.interrupted_streams = interrupted.streams;
        s.interrupted_committed = interrupted.committed;
        s.interrupted_accepted = interrupted.accepted;
        s.interrupted_refused = interrupted.refused;
        s.interrupted_suppressed = interrupted.suppressed;
        s.interrupted_unattempted = interrupted.unattempted;
        s.interrupted_unknown = interrupted.unknown;
        s.prefill_streams = prefill.streams;
        s.prefill_committed = prefill.committed;
        s.prefill_accepted = prefill.accepted;
        s.prefill_refused = prefill.refused;
        s.prefill_suppressed = prefill.suppressed;
        s.prefill_unattempted = prefill.unattempted;
        s.prefill_unknown = prefill.unknown;
        diag->publish(s);
    }

    void reset_stats() {
        total = TotalStats{};
        std::fill_n(slots, kMaxSlots, SlotStats{});
        std::fill_n(slot_gens, kMaxSlotGens, SlotGenStats{});
        std::fill_n(slot_unverified, kMaxSlots, SlotUnverified{});
        std::fill_n(gen_unverified, kMaxSlotGens, SlotUnverified{});
        std::fill_n(slot_delivery, kMaxSlots, DeliveryCensus{});
        std::fill_n(gen_delivery, kMaxSlotGens, DeliveryCensus{});
        delivery = DeliveryCensus{};
        interrupted = ObservedCensus{};
        prefill = ObservedCensus{};
        std::fill_n(slot_prefill, kMaxSlots, ObservedCensus{});
        callback_ns = 0;
        slot_gen_count = 0;
        slot_gen_overflow = 0;
        std::fill_n(by_s, kMaxSlots + 1u, Counts{});
        std::fill_n(buckets, kBucketCount, Counts{});
        scratch = StepScratch{};
        explicit_bzero(dec.data(), dec.size() * sizeof(dec[0]));
        dec_n = 0;
        work_buf.scrub();
        synthetic_decisions = false;
        max_proposed_seen = 0;
        step_seq = 0;
        run_id = 0;
        invalid_streams = 0;
        invariant_clamps = 0;
        drain_emitted = false;
        drain_written = false;
        final_published = false;
        final_engine_steps = 0;
        final_complete = false;
        next_aggregate_id = 0;
        detail_attempted = 0;
        detail_written = 0;
        detail_dropped = 0;
        invalid = InvalidCensus{};
        unverified = UnverifiedCensus{};
        split = SplitCensus{};
        post_final_publishes = 0;
    }

    uint64_t phase_ns(Phase phase) const {
        switch (phase) {
        case Phase::Draft: return scratch.draft_ns - std::min(scratch.draft_ns, scratch.proposal_ns);
        case Phase::Proposal: return scratch.proposal_ns;
        case Phase::Verify: return scratch.verify_ns;
        case Phase::Rollback: return scratch.rollback_ns;
        case Phase::None: break;
        }
        return 0;
    }

    void begin_step_at(uint64_t start_ns) {
        scratch = StepScratch{};
        dec_n = 0;
        scratch.active = true;
        scratch.start_ns = start_ns;
        scratch.step_seq = ++step_seq;
        scratch.clamps_at_begin = invariant_clamps;
    }

    void begin_step() { begin_step_at(now()); }

    void begin_plan(uint32_t rows) {
        if (!scratch.active) return;
        scratch.plan_rows = rows;
    }

    // Refused, but the planned work still happened: keep it in the census instead
    // of letting the record disappear with its draft/row counts. Cold and out of
    // line so the accepted path of add_stream stays as small as before.
    __attribute__((noinline, cold)) void note_refused_stream(uint32_t slot, uint32_t proposed,
                                                             uint32_t verify_rows) {
        ++invalid_streams;
        InvalidCensus &c = scratch.invalid;
        if (slot >= kMaxSlots) {
            ++c.slot_streams;
            c.slot_planned_proposed = sat_add(c.slot_planned_proposed, proposed);
            c.slot_planned_verify_rows = sat_add(c.slot_planned_verify_rows, verify_rows);
        } else {
            ++c.capacity_streams;
            c.capacity_planned_proposed = sat_add(c.capacity_planned_proposed, proposed);
            c.capacity_planned_verify_rows = sat_add(c.capacity_planned_verify_rows, verify_rows);
        }
    }

    __attribute__((noinline, cold)) void note_unmatched_completion() {
        ++scratch.invalid.unmatched_completions;
    }

    // Observed census of a decode stream whose emit loop did not complete. The
    // record keeps its planned work and its unknown verify-side actuals; what
    // already happened to history and to the client is published beside them.
    void note_stream_observed(uint32_t slot, uint64_t alloc_gen, const StreamCensus &c) {
        if (!scratch.active) return;
        for (uint32_t i = 0; i < scratch.record_count; ++i) {
            auto &r = scratch.rec[i];
            if (r.pending && !r.cancel_record && r.slot == slot && r.alloc_gen == alloc_gen) {
                r.observed = c;
                r.observed_known = true;
                break;
            }
        }
        scratch.interrupted.add_stream(c);
    }

    // Observed census of a prefill stream. Prefill slots have no planned decode
    // record, so their commits and callbacks live in their own census and never
    // touch the decode totals.
    void note_prefill_stream(uint32_t slot, const StreamCensus &c) {
        if (!scratch.active) return;
        scratch.prefill.add_stream(c);
        if (slot < kMaxSlots) slot_prefill[slot].add_stream(c);
    }

    void note_decision(const dec_cap::DecisionRecord &r) {
        if (!synthetic_decisions || !scratch.active) return;
        if (dec_n >= dec_cap::kMaxDecisions) {
            ++invariant_clamps;
            return;
        }
        dec[dec_n++] = r;
    }

    bool run_v2() const { return interrupted.any() || prefill.any(); }

    bool step_v2_base() const {
        if (scratch.interrupted.any() || scratch.prefill.any()) return true;
        for (uint32_t i = 0; i < scratch.record_count; ++i)
            if (scratch.rec[i].observed_known) return true;
        return false;
    }

    bool step_v2() const {
        return (synthetic_decisions && dec_n != 0u) || step_v2_base();
    }

    static const char *schema_id(bool v2) {
        return v2 ? "halomesh.spec_telemetry.v2" : "halomesh.spec_telemetry.v1";
    }

    static void write_observed(LineBuffer &out, const char *name, const ObservedCensus &c) {
        out.printf(",\"%s\":{\"streams\":%llu,\"committed\":%llu,\"accepted\":%llu,"
                   "\"refused\":%llu,\"suppressed\":%llu,\"unattempted\":%llu,"
                   "\"unknown\":%llu}",
                   name, (unsigned long long)c.streams, (unsigned long long)c.committed,
                   (unsigned long long)c.accepted, (unsigned long long)c.refused,
                   (unsigned long long)c.suppressed, (unsigned long long)c.unattempted,
                   (unsigned long long)c.unknown);
    }

    static void write_record_observed(LineBuffer &out, const StreamCensus &c) {
        out.printf(",\"observed\":{\"committed\":%u,\"accepted\":%u,\"refused\":%u,"
                   "\"suppressed\":%u,\"unattempted\":%u,\"unknown\":%u}",
                   c.committed, c.accepted, c.refused, c.suppressed, c.unattempted, c.unknown);
    }

    bool add_stream(uint32_t slot, uint32_t proposed, uint32_t verify_rows, bool greedy,
                    DraftSource source, uint64_t alloc_gen = 0) {
        if (!scratch.active) return false;
        if (slot >= kMaxSlots || scratch.record_count >= kMaxSlots) {
            note_refused_stream(slot, proposed, verify_rows);
            return false;
        }
        PendingStream &r = scratch.rec[scratch.record_count++];
        r = PendingStream{};
        r.slot = slot;
        r.alloc_gen = alloc_gen;
        r.proposed = proposed;
        r.verify_rows = verify_rows;
        r.greedy = greedy;
        r.source = static_cast<uint8_t>(source);
        r.pending = true;
        ++scratch.decode_count;
        return true;
    }

    // Cancellation without planned work: what the slot had planned is unknown,
    // and is reported as unknown rather than as zero.
    void note_cancel(int slot, uint64_t alloc_gen = 0) {
        note_cancel_impl(slot, alloc_gen, 0u, 0u, false);
    }

    // Cancellation whose planned draft tokens / verify rows the caller knows.
    void note_cancel_planned(int slot, uint64_t alloc_gen, uint32_t planned_proposed,
                             uint32_t planned_verify_rows) {
        note_cancel_impl(slot, alloc_gen, planned_proposed, planned_verify_rows, true);
    }

    void note_cancel_impl(int slot, uint64_t alloc_gen, uint32_t planned_proposed,
                          uint32_t planned_verify_rows, bool planned_known) {
        if (!scratch.active) return;
        if (scratch.record_count >= kMaxSlots) {
            ++invalid_streams;
            ++scratch.invalid.capacity_cancels;
            return;
        }
        PendingStream &r = scratch.rec[scratch.record_count++];
        r = PendingStream{};
        r.slot = (slot >= 0 && uint32_t(slot) < kMaxSlots) ? uint32_t(slot)
                                                           : std::numeric_limits<uint32_t>::max();
        r.alloc_gen = alloc_gen;
        r.outcome = static_cast<uint8_t>(StreamOutcome::Cancelled);
        r.cancel_record = true;
        r.planned_known = planned_known;
        r.proposed = planned_known ? planned_proposed : 0u;
        r.verify_rows = planned_known ? planned_verify_rows : 0u;
        ++scratch.cancel_count;
    }

    bool complete_stream(uint32_t slot, const VerifyObservation &obs, bool rollback,
                         uint64_t alloc_gen = 0, const TokenDelivery *delivery = nullptr) {
        if (!scratch.active) return false;
        PendingStream *found = nullptr;
        for (uint32_t i = 0; i < scratch.record_count; ++i) {
            auto &r = scratch.rec[i];
            if (r.pending && !r.cancel_record && r.slot == slot &&
                r.alloc_gen == alloc_gen) {
                found = &r;
                break;
            }
        }
        if (!found) {
            // An observation with no planned record behind it is dropped; count it
            // so the loss is visible instead of silent.
            note_unmatched_completion();
            return false;
        }
        auto &r = *found;
        const uint32_t proposed = r.proposed;
        const uint32_t verify_rows = r.verify_rows;
        uint32_t reached = std::min(obs.reached, proposed);
        if (reached != obs.reached) ++invariant_clamps;
        uint32_t accepted = std::min(obs.accepted, reached);
        if (accepted != obs.accepted) ++invariant_clamps;
        uint32_t committed = std::min(obs.committed, verify_rows);
        if (committed != obs.committed) ++invariant_clamps;
        if (accepted > committed) {
            accepted = committed;
            ++invariant_clamps;
        }
        StreamOutcome outcome = obs.outcome;
        StopReason stop = obs.stop;
        uint32_t depth = obs.reject_depth;
        if (proposed == 0u) {
            if (outcome != StreamOutcome::Plain || reached != 0u || accepted != 0u) {
                outcome = StreamOutcome::Plain;
                reached = 0u;
                accepted = 0u;
                ++invariant_clamps;
            }
            depth = 0u;
            stop = StopReason::None;
        } else {
            const bool all_ok = accepted == proposed && reached == proposed &&
                                committed == proposed + 1u && committed <= verify_rows;
            const bool reject_ok = accepted < proposed && reached == accepted + 1u &&
                                   committed == accepted + 1u;
            const bool trunc_ok = accepted == reached && committed == accepted &&
                                  committed <= proposed;
            if (all_ok) {
                if (outcome != StreamOutcome::AllAccepted) ++invariant_clamps;
                outcome = StreamOutcome::AllAccepted;
                depth = 0u;
                stop = obs.stop == StopReason::Eos ? StopReason::Eos : StopReason::None;
            } else if (outcome == StreamOutcome::Rejected && reject_ok) {
                depth = accepted;
            } else if (trunc_ok) {
                if (outcome != StreamOutcome::Truncated) ++invariant_clamps;
                outcome = StreamOutcome::Truncated;
                depth = 0u;
                if (stop == StopReason::None) stop = StopReason::Other;
            } else if (reject_ok) {
                outcome = StreamOutcome::Rejected;
                depth = accepted;
                if (stop == StopReason::None) stop = obs.stop;
                ++invariant_clamps;
            } else {
                outcome = StreamOutcome::Truncated;
                reached = accepted;
                committed = accepted;
                depth = 0u;
                if (stop == StopReason::None) stop = StopReason::Other;
                ++invariant_clamps;
            }
        }
        r.reached = reached;
        r.accepted = accepted;
        r.committed = committed;
        r.reject_depth = depth;
        r.outcome = static_cast<uint8_t>(outcome);
        r.stop = static_cast<uint8_t>(stop);
        r.rollback = rollback;
        if (delivery) {
            r.delivered_accepted = delivery->accepted;
            r.delivered_refused = delivery->refused;
            r.delivered_suppressed = delivery->suppressed;
            r.delivered_unattempted = delivery->unattempted;
        }
        r.pending = false;
        return true;
    }

    bool complete_plain(uint32_t slot, uint32_t committed, bool rollback = false,
                        uint64_t alloc_gen = 0, const TokenDelivery *delivery = nullptr) {
        VerifyObservation obs;
        obs.committed = committed;
        obs.outcome = StreamOutcome::Plain;
        obs.stop = StopReason::None;
        return complete_stream(slot, obs, rollback, alloc_gen, delivery);
    }

    void add_phase_ns(Phase phase, uint64_t ns) {
        if (!scratch.active) return;
        switch (phase) {
        case Phase::Draft:
            scratch.draft_ns = sat_add(scratch.draft_ns, ns);
            scratch.draft_work = true;
            break;
        case Phase::Proposal:
            scratch.draft_ns = sat_add(scratch.draft_ns, ns);
            scratch.proposal_ns = sat_add(scratch.proposal_ns, ns);
            scratch.draft_work = true;
            break;
        case Phase::Verify: scratch.verify_ns = sat_add(scratch.verify_ns, ns); break;
        case Phase::Rollback: scratch.rollback_ns = sat_add(scratch.rollback_ns, ns); break;
        case Phase::None: break;
        }
    }

    // Remove client-callback wall time from a phase scope without hiding it.
    // The removed time is kept in scratch.callback_ns and published as
    // callback_ms, so verify stays a decode-cost scope and nothing disappears.
    // Phase scopes are shared batch scopes: this subtracts once per step, never
    // per slot, and never divides a batch time among slots.
    void exclude_phase_ns(Phase phase, uint64_t ns) {
        if (!scratch.active || !ns) return;
        switch (phase) {
        case Phase::Verify:
            scratch.verify_ns -= std::min(scratch.verify_ns, ns);
            scratch.callback_ns = sat_add(scratch.callback_ns, ns);
            break;
        default: break;
        }
    }

    // Client callback time that never intersected a phase scope: published as
    // callback_ms without removing anything from any phase scope.
    void add_callback_ns(uint64_t ns) {
        if (!scratch.active || !ns) return;
        scratch.callback_ns = sat_add(scratch.callback_ns, ns);
    }

    static void add_counts(Counts &d, const Counts &s) {
        d.steps = sat_add(d.steps, s.steps);
        d.decode_steps = sat_add(d.decode_steps, s.decode_steps);
        d.decode_streams = sat_add(d.decode_streams, s.decode_streams);
        d.spec_streams = sat_add(d.spec_streams, s.spec_streams);
        d.plain_streams = sat_add(d.plain_streams, s.plain_streams);
        d.proposed = sat_add(d.proposed, s.proposed);
        d.reached = sat_add(d.reached, s.reached);
        d.accepted = sat_add(d.accepted, s.accepted);
        d.committed = sat_add(d.committed, s.committed);
        d.verify_rows = sat_add(d.verify_rows, s.verify_rows);
        d.wasted_verify_rows = sat_add(d.wasted_verify_rows, s.wasted_verify_rows);
        d.all_accepted = sat_add(d.all_accepted, s.all_accepted);
        d.rejected = sat_add(d.rejected, s.rejected);
        d.truncated = sat_add(d.truncated, s.truncated);
        d.plain = sat_add(d.plain, s.plain);
        d.cancelled = sat_add(d.cancelled, s.cancelled);
        d.failed_streams = sat_add(d.failed_streams, s.failed_streams);
        d.failed_steps = sat_add(d.failed_steps, s.failed_steps);
        d.draft_ns = sat_add(d.draft_ns, s.draft_ns);
        d.proposal_ns = sat_add(d.proposal_ns, s.proposal_ns);
        d.verify_ns = sat_add(d.verify_ns, s.verify_ns);
        d.rollback_ns = sat_add(d.rollback_ns, s.rollback_ns);
        d.wall_ns = sat_add(d.wall_ns, s.wall_ns);
    }

    static void write_group(LineBuffer &out, const Counts &c, bool trim_trailing = false) {
        out.printf(
            "{\"steps\":%llu,\"decode_streams\":%llu,\"spec_streams\":%llu,"
            "\"plain_streams\":%llu,\"failed_streams\":%llu,\"failed_steps\":%llu,"
            "\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu,\"committed\":%llu,"
            "\"verify_rows\":%llu,\"wasted\":%llu,\"all_accepted\":%llu,"
            "\"rejected\":%llu,\"truncated\":%llu,\"plain\":%llu,\"cancelled\":%llu",
            (unsigned long long)c.steps, (unsigned long long)c.decode_streams,
            (unsigned long long)c.spec_streams, (unsigned long long)c.plain_streams,
            (unsigned long long)c.failed_streams, (unsigned long long)c.failed_steps,
            (unsigned long long)c.proposed, (unsigned long long)c.reached,
            (unsigned long long)c.accepted, (unsigned long long)c.committed,
            (unsigned long long)c.verify_rows, (unsigned long long)c.wasted_verify_rows,
            (unsigned long long)c.all_accepted, (unsigned long long)c.rejected,
            (unsigned long long)c.truncated, (unsigned long long)c.plain,
            (unsigned long long)c.cancelled);
        out.puts(",\"draft_ms\":");
        append_fixed6(out, ns_to_ms(c.draft_ns), trim_trailing);
        out.puts(",\"draft_gen_ms\":");
        append_fixed6(out, ns_to_ms(c.proposal_ns), trim_trailing);
        out.puts(",\"verify_ms\":");
        append_fixed6(out, ns_to_ms(c.verify_ns), trim_trailing);
        out.puts(",\"rollback_ms\":");
        append_fixed6(out, ns_to_ms(c.rollback_ns), trim_trailing);
        out.puts(",\"wall_ms\":");
        append_fixed6(out, ns_to_ms(c.wall_ns), trim_trailing);
        out.puts(",\"committed_per_ms\":");
        append_fixed6(out, rate_per_ms(c.committed, c.wall_ns), trim_trailing);
        out.put('}');
    }

    // Zero-valued F12 additions are omitted from slot/generation rows so an
    // all-clean ordinary row keeps its original size (absent means zero, as in
    // the census objects). Any nonzero row carries all four callback outcomes
    // and, when partial work exists, both partial fields; nothing is lost.
    static void write_slot_fields(LineBuffer &out, const SlotStats &x,
                                   const SlotUnverified &u, const DeliveryCensus &d) {
        out.printf(
            "\"steps\":%llu,\"spec_streams\":%llu,\"plain_streams\":%llu,"
            "\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu,\"committed\":%llu,"
            "\"verify_rows\":%llu,\"wasted\":%llu,\"all_accepted\":%llu,"
            "\"rejected\":%llu,\"truncated\":%llu,\"plain\":%llu,\"cancelled\":%llu,"
            "\"failed_streams\":%llu,\"unverified_streams\":%llu,"
            "\"unverified_proposed\":%llu,\"unverified_rows\":%llu",
            (unsigned long long)x.steps, (unsigned long long)x.spec_streams,
            (unsigned long long)x.plain_streams, (unsigned long long)x.proposed,
            (unsigned long long)x.reached, (unsigned long long)x.accepted,
            (unsigned long long)x.committed, (unsigned long long)x.verify_rows,
            (unsigned long long)x.wasted_verify_rows,
            (unsigned long long)x.all_accepted, (unsigned long long)x.rejected,
            (unsigned long long)x.truncated, (unsigned long long)x.plain,
            (unsigned long long)x.cancelled, (unsigned long long)x.failed_streams,
            (unsigned long long)u.streams, (unsigned long long)u.planned_proposed,
            (unsigned long long)u.planned_verify_rows);
        if (u.partial_streams || u.partial_unreached) {
            out.printf(",\"partial_streams\":%llu,\"partial_unreached\":%llu",
                       (unsigned long long)u.partial_streams,
                       (unsigned long long)u.partial_unreached);
        }
        if (d.accepted || d.refused || d.suppressed || d.unattempted) {
            out.printf(",\"delivered_accepted\":%llu,\"delivered_refused\":%llu,"
                       "\"delivered_suppressed\":%llu,\"delivered_unattempted\":%llu",
                       (unsigned long long)d.accepted, (unsigned long long)d.refused,
                       (unsigned long long)d.suppressed, (unsigned long long)d.unattempted);
        }
    }

    // Refused records, planned-but-unverified work and split-aggregate terminators.
    // Nothing here is an executed count: unknown actuals stay out of the totals.
    // Each object is omitted when every value is zero, so an all-clean run pays
    // no frame bytes; an absent object means all-zero, never "not measured".
    static void write_census(LineBuffer &out, const InvalidCensus &inv,
                             const UnverifiedCensus &unv, const SplitCensus &spl) {
        if (inv.any()) {
            out.printf(
                ",\"invalid\":{\"slot\":%llu,\"slot_proposed\":%llu,\"slot_rows\":%llu,"
                "\"capacity\":%llu,\"capacity_proposed\":%llu,\"capacity_rows\":%llu,"
                "\"capacity_cancels\":%llu,\"unmatched\":%llu,\"clamps\":%llu}",
                (unsigned long long)inv.slot_streams,
                (unsigned long long)inv.slot_planned_proposed,
                (unsigned long long)inv.slot_planned_verify_rows,
                (unsigned long long)inv.capacity_streams,
                (unsigned long long)inv.capacity_planned_proposed,
                (unsigned long long)inv.capacity_planned_verify_rows,
                (unsigned long long)inv.capacity_cancels,
                (unsigned long long)inv.unmatched_completions, (unsigned long long)inv.clamps);
        }
        if (unv.any()) {
            out.printf(
                ",\"unverified\":{\"failed\":%llu,\"failed_proposed\":%llu,"
                "\"failed_rows\":%llu,\"cancelled\":%llu,\"cancelled_proposed\":%llu,"
                "\"cancelled_rows\":%llu,\"cancelled_unknown\":%llu,\"partial\":%llu,"
                "\"partial_unreached\":%llu}",
                (unsigned long long)unv.failed_streams,
                (unsigned long long)unv.failed_planned_proposed,
                (unsigned long long)unv.failed_planned_verify_rows,
                (unsigned long long)unv.cancelled_streams,
                (unsigned long long)unv.cancelled_planned_proposed,
                (unsigned long long)unv.cancelled_planned_verify_rows,
                (unsigned long long)unv.cancelled_planned_unknown,
                (unsigned long long)unv.partial_streams,
                (unsigned long long)unv.partial_unreached);
        }
        if (spl.any()) {
            out.printf(
                ",\"split\":{\"aggregates\":%llu,\"summary_missing\":%llu,"
                "\"end_written\":%llu,\"end_missing\":%llu}",
                (unsigned long long)spl.aggregates, (unsigned long long)spl.summary_missing,
                (unsigned long long)spl.end_written, (unsigned long long)spl.end_missing);
        }
    }

    void write_positions(LineBuffer &out, const uint64_t *prop, const uint64_t *reached,
                         const uint64_t *accepted, uint32_t len,
                         bool trim_trailing = false) const {
        const char *names[4] = {"proposed_by_pos", "reached_by_pos", "accepted_by_pos",
                                "cond_survival_by_pos"};
        const uint64_t *arrays[3] = {prop, reached, accepted};
        for (unsigned j = 0; j < 4u; ++j) {
            out.printf(",\"%s\":[", names[j]);
            for (uint32_t i = 0; i < len; ++i) {
                if (i) out.put(',');
                if (j < 3u) {
                    out.printf("%llu", (unsigned long long)arrays[j][i]);
                } else {
                    const double v = safe_div(static_cast<double>(accepted[i]),
                                              static_cast<double>(reached[i]));
                    append_fixed6(out, v, trim_trailing);
                }
            }
            out.put(']');
        }
    }

    // Delivery of one completed stream. A cancelled or failed record has no
    // observable delivery and reports null (unknown), never zero.
    static void write_record_delivery(LineBuffer &out, const PendingStream &r) {
        out.printf(",\"delivered_accepted\":%u,\"delivered_refused\":%u,"
                   "\"delivered_suppressed\":%u,\"delivered_unattempted\":%u",
                   r.delivered_accepted, r.delivered_refused, r.delivered_suppressed,
                   r.delivered_unattempted);
    }
    static void write_record_delivery_unknown(LineBuffer &out) {
        out.puts(",\"delivered_accepted\":null,\"delivered_refused\":null,"
                 "\"delivered_suppressed\":null,\"delivered_unattempted\":null");
    }

    // Run-wide delivery plus the callback time removed from the verify scope.
    // phase_scope states that phase times are shared batch scopes: they are not
    // divided among slots and do not sum to wall_ms.
    static void write_delivery(LineBuffer &out, const DeliveryCensus &d, uint64_t callback_ns) {
        out.printf(",\"delivery\":{\"accepted\":%llu,\"refused\":%llu,\"suppressed\":%llu,"
                   "\"unattempted\":%llu,\"streams\":%llu,\"incomplete_streams\":%llu,"
                   "\"ok\":%s},\"callback_ms\":%.6f,"
                   "\"phase_scope\":\"shared_batch_non_additive;verify_excludes_client_callback\"",
                   (unsigned long long)d.accepted, (unsigned long long)d.refused,
                   (unsigned long long)d.suppressed, (unsigned long long)d.unattempted,
                   (unsigned long long)d.streams,
                   (unsigned long long)d.incomplete_streams, d.ok() ? "true" : "false",
                   ns_to_ms(callback_ns));
    }

    // Split-summary-only compact aliases. A split aggregate summary is bounded by
    // the existing 4096-byte framing gate; when the full names would exceed it,
    // this form keeps every delivery value and the timing scope in the summary:
    //   delivery {a=accepted,r=refused,s=suppressed,u=unattempted,n=streams,
    //             i=incomplete_streams,ok=ok}
    //   cb=callback_ms
    //   phase_scope="batch_nonadd;no_cb" ==
    //     "shared_batch_non_additive;verify_excludes_client_callback"
    // No value is dropped; aggregate_end still carries the full field names.
    static void write_delivery_compact(LineBuffer &out, const DeliveryCensus &d,
                                       uint64_t callback_ns,
                                       bool trim_trailing = false) {
        out.printf(",\"delivery\":{\"a\":%llu,\"r\":%llu,\"s\":%llu,\"u\":%llu,"
                   "\"n\":%llu,\"i\":%llu,\"ok\":%s},\"cb\":",
                   (unsigned long long)d.accepted, (unsigned long long)d.refused,
                   (unsigned long long)d.suppressed, (unsigned long long)d.unattempted,
                   (unsigned long long)d.streams,
                   (unsigned long long)d.incomplete_streams, d.ok() ? "true" : "false");
        append_fixed6(out, ns_to_ms(callback_ns), trim_trailing);
        out.puts(",\"phase_scope\":\"batch_nonadd;no_cb\"");
    }

    void write_slot(LineBuffer &out, const PendingStream &r) const {
        out.put('{');
        if (r.slot == std::numeric_limits<uint32_t>::max()) {
            out.puts("\"slot\":null,\"alloc_gen\":null");
        } else {
            out.printf("\"slot\":%u,\"alloc_gen\":%llu", r.slot,
                       (unsigned long long)r.alloc_gen);
        }
        const auto outcome = static_cast<StreamOutcome>(r.outcome);
        if (outcome == StreamOutcome::Cancelled) {
            out.puts(",\"outcome\":\"cancelled\"");
            if (r.planned_known) {
                out.printf(",\"planned_proposed\":%u,\"planned_verify_rows\":%u", r.proposed,
                           r.verify_rows);
            } else {
                out.puts(",\"planned_proposed\":null,\"planned_verify_rows\":null");
            }
            out.puts(",\"reached\":null,\"accepted\":null,\"committed\":null,"
                     "\"verified_rows\":null,\"stop\":\"unknown\"");
            write_record_delivery_unknown(out);
            out.put('}');
            return;
        }
        out.printf(",\"K\":%u,\"M\":%u,\"outcome\":\"%s\"", r.proposed, r.verify_rows,
                   outcome_name(outcome));
        if (outcome == StreamOutcome::Failed) {
            // Planned work is real; what actually ran before the failure is not
            // observable, so it is reported as unknown rather than as zero.
            out.printf(",\"planned_proposed\":%u,\"planned_verify_rows\":%u,"
                       "\"reached\":null,\"accepted\":null,\"committed\":null,"
                       "\"verified_rows\":null,\"stop\":\"unknown\"",
                       r.proposed, r.verify_rows);
            write_record_delivery_unknown(out);
            // What the emit loop had already done before it failed. Absent when
            // the producer never observed that loop.
            if (r.observed_known) write_record_observed(out, r.observed);
            out.put('}');
            return;
        }
        const uint32_t wasted = r.verify_rows >= r.committed ? r.verify_rows - r.committed : 0u;
        out.printf(",\"reached\":%u,\"accepted\":%u,\"committed\":%u,\"wasted\":%u,"
                   "\"stop\":\"%s\"",
                   r.reached, r.accepted, r.committed, wasted,
                   stop_name(static_cast<StopReason>(r.stop)));
        if (outcome == StreamOutcome::Rejected) {
            out.printf(",\"reject_depth\":%u", r.reject_depth);
        }
        out.printf(",\"rollback\":%s,\"greedy\":%s,\"source\":\"%s\",\"pos\":[",
                   r.rollback ? "true" : "false", r.greedy ? "true" : "false",
                   source_name(static_cast<DraftSource>(r.source)));
        const uint32_t plen = std::min(r.proposed, kMaxK);
        for (uint32_t p = 0; p < plen; ++p) {
            if (p) out.put(',');
            const unsigned got_reached = p < r.reached ? 1u : 0u;
            const unsigned got_accepted = p < r.accepted ? 1u : 0u;
            const double cond = got_reached ? (got_accepted ? 1.0 : 0.0) : 0.0;
            out.printf("[1,%u,%u,%.6f]", got_reached, got_accepted, cond);
        }
        out.puts("]");
        write_record_delivery(out, r);
        out.put('}');
    }

    static void write_health(LineBuffer &out, const OutputHealth &h) {
        out.printf(
            "\"output_configured\":%s,\"output_active\":%s,\"exclusive_owner\":%s,"
            "\"output_failed\":%s,\"output_errno\":%d,\"write_failures\":%llu,"
            "\"frames_dropped\":%llu,\"dropped_records\":%llu,\"records_attempted\":%llu,"
            "\"records_written\":%llu,\"bytes_attempted\":%llu,\"bytes_written\":%llu,"
            "\"bytes_dropped\":%llu,\"partial_messages\":%llu",
            h.configured ? "true" : "false", h.active ? "true" : "false",
            h.exclusive_owner ? "true" : "false", h.failed ? "true" : "false",
            h.failed ? h.error_errno : 0, (unsigned long long)h.write_failures,
            (unsigned long long)h.frames_dropped,
            (unsigned long long)h.dropped_records(),
            (unsigned long long)h.records_attempted,
            (unsigned long long)h.records_written,
            (unsigned long long)h.bytes_attempted,
            (unsigned long long)h.bytes_written,
            (unsigned long long)h.bytes_dropped,
            (unsigned long long)h.partial_messages);
    }

    void write_step_line(LineBuffer &out, uint64_t engine_steps, int status,
                         const Counts &step_counts) const {
        const OutputHealth h = sink.health();
        out.printf(
            "{\"schema\":\"%s\",\"event\":\"step\","
            "\"run\":\"%016llx\",\"rank\":0,\"engine_steps\":%llu,\"step\":%llu,"
            "\"S\":%u,\"cancels\":%u,\"plan_rows\":%u,\"verify_rows\":%llu,"
            "\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu,"
            "\"committed\":%llu,\"wasted\":%llu,\"draft_ms\":%.6f,"
            "\"draft_gen_ms\":%.6f,\"verify_ms\":%.6f,\"rollback_ms\":%.6f,"
            "\"wall_ms\":%.6f,\"committed_per_ms\":%.6f,\"device_elapsed_ms\":null,"
            "\"timing_scope\":\"host_wall_no_added_sync\","
            "\"expert_traffic\":\"unavailable\","
            "\"row_proxy\":\"verify_rows_per_committed_tok\","
            "\"row_proxy_value\":%.6f,",
            schema_id(step_v2()), (unsigned long long)run_id,
            (unsigned long long)engine_steps,
            (unsigned long long)scratch.step_seq, scratch.decode_count,
            scratch.cancel_count, scratch.plan_rows,
            (unsigned long long)step_counts.verify_rows,
            (unsigned long long)step_counts.proposed,
            (unsigned long long)step_counts.reached,
            (unsigned long long)step_counts.accepted,
            (unsigned long long)step_counts.committed,
            (unsigned long long)step_counts.wasted_verify_rows,
            ns_to_ms(scratch.draft_ns), ns_to_ms(scratch.proposal_ns),
            ns_to_ms(scratch.verify_ns), ns_to_ms(scratch.rollback_ns),
            ns_to_ms(scratch.wall_ns),
            rate_per_ms(step_counts.committed, scratch.wall_ns),
            safe_div(static_cast<double>(step_counts.verify_rows),
                     static_cast<double>(step_counts.committed)));
        write_health(out, h);
        const uint32_t plen = std::min(scratch.max_pos, kMaxK);
        write_positions(out, scratch.proposed_by_pos, scratch.reached_by_pos,
                        scratch.accepted_by_pos, plen);
        out.puts(",\"rejection_depth_hist\":[");
        for (uint32_t i = 0; i < kMaxK; ++i) {
            if (i) out.put(',');
            out.printf("%llu", (unsigned long long)scratch.rejection_depth_hist[i]);
        }
        out.printf(
            "],\"rejection_depth_overflow\":%llu,"
            "\"pos_overflow\":{\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu},"
            "\"outcomes\":{\"all_accepted\":%llu,\"rejected\":%llu,"
            "\"truncated\":%llu,\"plain\":%llu,\"cancelled\":%llu,\"failed\":%llu},"
            "\"slots\":[",
            (unsigned long long)scratch.rejection_depth_overflow,
            (unsigned long long)scratch.overflow_proposed,
            (unsigned long long)scratch.overflow_reached,
            (unsigned long long)scratch.overflow_accepted,
            (unsigned long long)step_counts.all_accepted,
            (unsigned long long)step_counts.rejected,
            (unsigned long long)step_counts.truncated,
            (unsigned long long)step_counts.plain,
            (unsigned long long)step_counts.cancelled,
            (unsigned long long)step_counts.failed_streams);
        for (uint32_t i = 0; i < scratch.record_count; ++i) {
            if (i) out.put(',');
            write_slot(out, scratch.rec[i]);
        }
        out.printf("],\"ok\":%s,\"status\":%d", status == 0 ? "true" : "false", status);
        write_census(out, scratch.invalid, scratch.unverified, split);
        write_delivery(out, scratch.delivery, scratch.callback_ns);
        if (scratch.interrupted.any()) write_observed(out, "interrupted", scratch.interrupted);
        if (scratch.prefill.any()) write_observed(out, "prefill", scratch.prefill);
        if (synthetic_decisions && dec_n) {
            size_t json_bytes = 0;
            bool render_ok = !out.overflow;
            for (uint32_t i = 0; i < dec_n && render_ok; ++i) {
                const size_t dlen = dec_cap::render_json(nullptr, 0u, dec[i]);
                if (!dlen || dlen > dec_cap::kMaxDecisionJsonBytes) {
                    render_ok = false;
                    break;
                }
                json_bytes += dlen;
            }
            const size_t overhead = (sizeof(",\"decisions\":[") - 1u) +
                                    (dec_n > 1u ? size_t(dec_n - 1u) : 0u) + 1u + 2u;
            const uint64_t need = uint64_t(out.size) + uint64_t(overhead) +
                                  uint64_t(json_bytes);
            if (render_ok && need <= uint64_t(kMaxRecordBytes)) {
                out.puts(",\"decisions\":[");
                char buf[dec_cap::kMaxDecisionJsonBytes];
                for (uint32_t i = 0; i < dec_n; ++i) {
                    if (i) out.put(',');
                    const size_t dlen = dec_cap::render_json(buf, sizeof(buf), dec[i]);
                    if (!dlen) {
                        out.overflow = true;
                        break;
                    }
                    out.append(buf, dlen);
                }
                if (!out.overflow) out.put(']');
            } else if (!out.overflow) {
                // Explicit refusal: keep the base accounting frame intact even
                // when the decision array cannot fit the 64 KiB line bound.
                if (!step_v2_base()) {
                    for (size_t i = 0; i + 4u <= out.size && i < 64u; ++i) {
                        if (std::memcmp(out.data + i, ".v2\"", 4) == 0) {
                            out.data[i + 2u] = '1';
                            break;
                        }
                    }
                }
                char mark[128];
                const uint64_t reported =
                    render_ok ? need : uint64_t(kMaxRecordBytes) + 1u;
                const int mlen = std::snprintf(
                    mark, sizeof(mark),
                    ",\"decisions_refused\":{\"count\":%u,\"need_bytes\":%llu,"
                    "\"limit_bytes\":%u}",
                    dec_n, (unsigned long long)reported, unsigned(kMaxRecordBytes));
                const size_t room =
                    out.size + 2u <= kMaxRecordBytes ? kMaxRecordBytes - out.size - 2u : 0u;
                if (mlen > 0 && size_t(mlen) <= room) {
                    out.append(mark, size_t(mlen));
                } else {
                    const int mshort = std::snprintf(mark, sizeof(mark),
                                                      ",\"decisions_refused\":%u", dec_n);
                    if (mshort > 0 && size_t(mshort) <= room)
                        out.append(mark, size_t(mshort));
                }
            }
        }
        out.puts("}\n");
    }

    void write_aggregate_base(LineBuffer &out, uint64_t aggregate_id, uint64_t engine_steps,
                              const char *event, bool complete, bool include_complete,
                              int64_t ddropped, uint32_t detail_chunks,
                              bool aggregate_overflow, bool compact_delivery = false,
                              bool trim_trailing = false) const {
        const OutputHealth h = sink.health();
        out.printf("{\"schema\":\"%s\",\"event\":\"%s\",", schema_id(run_v2()), event);
        if (include_complete) out.printf("\"complete\":%s,", complete ? "true" : "false");
        out.printf(
            "\"aggregate_id\":%llu,\"run\":\"%016llx\",\"rank\":0,"
            "\"engine_steps\":%llu,\"steps\":%llu,"
            "\"decode_steps\":%llu,\"decode_streams\":%llu,\"spec_streams\":%llu,"
            "\"plain_streams\":%llu,\"failed_streams\":%llu,\"cancelled\":%llu,"
            "\"failed_steps\":%llu,\"proposed\":%llu,\"reached\":%llu,"
            "\"accepted\":%llu,\"committed\":%llu,\"verify_rows\":%llu,"
            "\"wasted\":%llu,\"all_accepted\":%llu,\"rejected\":%llu,"
            "\"truncated\":%llu,\"plain\":%llu",
            (unsigned long long)aggregate_id, (unsigned long long)run_id,
            (unsigned long long)engine_steps,
            (unsigned long long)total.steps, (unsigned long long)total.decode_steps,
            (unsigned long long)total.decode_streams,
            (unsigned long long)total.spec_streams,
            (unsigned long long)total.plain_streams,
            (unsigned long long)total.failed_streams,
            (unsigned long long)total.cancelled,
            (unsigned long long)total.failed_steps,
            (unsigned long long)total.proposed, (unsigned long long)total.reached,
            (unsigned long long)total.accepted, (unsigned long long)total.committed,
            (unsigned long long)total.verify_rows,
            (unsigned long long)total.wasted_verify_rows,
            (unsigned long long)total.all_accepted, (unsigned long long)total.rejected,
            (unsigned long long)total.truncated, (unsigned long long)total.plain);
        out.puts(",\"draft_ms\":");
        append_fixed6(out, ns_to_ms(total.draft_ns), trim_trailing);
        out.puts(",\"draft_gen_ms\":");
        append_fixed6(out, ns_to_ms(total.proposal_ns), trim_trailing);
        out.puts(",\"verify_ms\":");
        append_fixed6(out, ns_to_ms(total.verify_ns), trim_trailing);
        out.puts(",\"rollback_ms\":");
        append_fixed6(out, ns_to_ms(total.rollback_ns), trim_trailing);
        out.puts(",\"wall_ms\":");
        append_fixed6(out, ns_to_ms(total.wall_ns), trim_trailing);
        out.puts(",\"committed_per_ms\":");
        append_fixed6(out, rate_per_ms(total.committed, total.wall_ns), trim_trailing);
        out.puts(",\"device_elapsed_ms\":null,"
                 "\"timing_scope\":\"host_wall_no_added_sync\","
                 "\"expert_traffic\":\"unavailable\","
                 "\"row_proxy\":\"verify_rows_per_committed_tok\","
                 "\"row_proxy_value\":");
        append_fixed6(out, safe_div(static_cast<double>(total.verify_rows),
                                    static_cast<double>(total.committed)),
                      trim_trailing);
        out.put(',');
        write_health(out, h);
        out.printf(
            ",\"generation_overflow\":%llu,\"aggregate_overflow\":%u,"
            "\"detail_chunks\":%u,",
            (unsigned long long)slot_gen_overflow, aggregate_overflow ? 1u : 0u,
            detail_chunks);
        if (ddropped < 0)
            out.puts("\"detail_dropped\":null");
        else
            out.printf("\"detail_dropped\":%lld", (long long)ddropped);
        const uint32_t plen = std::min(max_proposed_seen, kMaxK);
        write_positions(out, total.proposed_by_pos, total.reached_by_pos,
                        total.accepted_by_pos, plen, trim_trailing);
        out.puts(",\"rejection_depth_hist\":[");
        for (uint32_t i = 0; i < kMaxK; ++i) {
            if (i) out.put(',');
            out.printf("%llu", (unsigned long long)total.rejection_depth_hist[i]);
        }
        out.printf("],\"rejection_depth_overflow\":%llu,"
                   "\"pos_overflow\":{\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu}",
                   (unsigned long long)total.rejection_depth_overflow,
                   (unsigned long long)total.pos_overflow_proposed,
                   (unsigned long long)total.pos_overflow_reached,
                   (unsigned long long)total.pos_overflow_accepted);
        write_census(out, invalid, unverified, split);
        if (compact_delivery)
            write_delivery_compact(out, delivery, callback_ns, trim_trailing);
        else
            write_delivery(out, delivery, callback_ns);
        if (interrupted.any()) write_observed(out, "interrupted", interrupted);
        if (prefill.any()) write_observed(out, "prefill", prefill);
    }

    void write_buckets(LineBuffer &out, bool trim_trailing = false) const {
        out.puts(",\"buckets\":{");
        static const char *const names[kBucketCount] = {"1", "2", "3-4", "5-8", "9+"};
        for (uint32_t b = 0; b < kBucketCount; ++b) {
            if (b) out.put(',');
            out.printf("\"%s\":", names[b]);
            write_group(out, buckets[b], trim_trailing);
        }
        out.put('}');
    }

    void write_by_s_list(LineBuffer &out) const {
        out.puts("\"by_S\":{");
        bool first = true;
        for (uint32_t s = 1u; s <= kMaxSlots; ++s) {
            if (!by_s[s].steps && !by_s[s].decode_streams) continue;
            if (!first) out.put(',');
            first = false;
            out.printf("\"%u\":", s);
            write_group(out, by_s[s]);
        }
        out.put('}');
    }

    void write_slots_list(LineBuffer &out) const {
        out.puts("\"slots\":[");
        bool first = true;
        for (uint32_t s = 0; s < kMaxSlots; ++s) {
            const auto &x = slots[s];
            if (!x.steps && !x.cancelled && !x.failed_streams) continue;
            if (!first) out.put(',');
            first = false;
            out.printf("{\"slot\":%u,", s);
            write_slot_fields(out, x, slot_unverified[s], slot_delivery[s]);
            out.put('}');
        }
        out.put(']');
    }

    void write_gens_list(LineBuffer &out) const {
        out.puts("\"generations\":[");
        for (uint32_t i = 0; i < slot_gen_count; ++i) {
            const auto &x = slot_gens[i];
            if (i) out.put(',');
            out.printf("{\"slot\":%u,\"alloc_gen\":%llu,", x.slot,
                       (unsigned long long)x.alloc_gen);
            write_slot_fields(out, x, gen_unverified[i], gen_delivery[i]);
            out.put('}');
        }
        out.put(']');
    }

    void write_aggregate_full(LineBuffer &out, uint64_t aggregate_id, uint64_t engine_steps,
                              const char *event, bool complete, bool include_complete) const {
        write_aggregate_base(out, aggregate_id, engine_steps, event, complete, include_complete,
                             0, 0u, false);
        out.put(',');
        write_by_s_list(out);
        write_buckets(out);
        out.put(',');
        write_slots_list(out);
        out.put(',');
        write_gens_list(out);
        out.puts("}\n");
    }

    // One split-summary form. compact_delivery selects the delivery aliases;
    // trim_trailing shortens only the fractional representation of the same
    // numeric values (no field, bucket or unit is removed).
    void write_aggregate_summary_form(LineBuffer &out, uint64_t aggregate_id,
                                      uint64_t engine_steps, const char *event, bool complete,
                                      bool include_complete, uint32_t detail_chunks,
                                      bool compact_delivery, bool trim_trailing) const {
        write_aggregate_base(out, aggregate_id, engine_steps, event, complete, include_complete,
                             -1, detail_chunks, true, compact_delivery, trim_trailing);
        out.puts(",\"by_S\":{}");
        write_buckets(out, trim_trailing);
        out.puts(",\"slots\":[],\"generations\":[]}\n");
    }

    // The existing framing contract keeps split summaries <= 4096 bytes. Build
    // the full-name form first; when it would break that bound rewrite with the
    // compact, value-complete delivery aliases; when even that exceeds the bound,
    // drop only redundant trailing fractional zeros (the same rounded values in
    // JSON). Returns false when no v1 summary form fits, so the caller drops the
    // summary and accounts it instead of emitting an oversized frame.
    bool write_aggregate_summary(LineBuffer &out, uint64_t aggregate_id, uint64_t engine_steps,
                                 const char *event, bool complete, bool include_complete,
                                 uint32_t detail_chunks) const {
        write_aggregate_summary_form(out, aggregate_id, engine_steps, event, complete,
                                     include_complete, detail_chunks, false, false);
        if (fits_split_frame(out)) return true;
        out.clear();
        write_aggregate_summary_form(out, aggregate_id, engine_steps, event, complete,
                                     include_complete, detail_chunks, true, false);
        if (fits_split_frame(out)) return true;
        out.clear();
        write_aggregate_summary_form(out, aggregate_id, engine_steps, event, complete,
                                     include_complete, detail_chunks, true, true);
        return fits_split_frame(out);
    }

    void write_aggregate_end(LineBuffer &out, uint64_t aggregate_id, uint32_t detail_chunks,
                             uint32_t detail_sent, uint32_t ddropped,
                             bool summary_written) const {
        const OutputHealth h = sink.health();
        out.printf(
            "{\"schema\":\"%s\",\"event\":\"aggregate_end\","
            "\"run\":\"%016llx\",\"rank\":0,\"aggregate_id\":%llu,"
            "\"detail_chunks\":%u,\"detail_sent\":%u,\"detail_dropped\":%u,"
            "\"summary_written\":%s,",
            schema_id(run_v2()), (unsigned long long)run_id,
            (unsigned long long)aggregate_id, detail_chunks,
            detail_sent, ddropped, summary_written ? "true" : "false");
        write_health(out, h);
        write_census(out, invalid, unverified, split);
        write_delivery(out, delivery, callback_ns);
        out.puts("}\n");
    }

    void write_by_s_detail(LineBuffer &out, uint64_t aggregate_id, uint32_t index,
                           uint32_t dtotal, uint32_t s) const {
        out.printf(
            "{\"schema\":\"%s\",\"event\":\"aggregate_detail\","
            "\"aggregate_id\":%llu,\"detail_index\":%u,\"detail_total\":%u,"
            "\"run\":\"%016llx\",\"rank\":0,\"kind\":\"by_S\",\"key\":\"%u\",\"value\":",
            schema_id(run_v2()), (unsigned long long)aggregate_id, index, dtotal,
            (unsigned long long)run_id, s);
        write_group(out, by_s[s]);
        out.puts("}\n");
    }

    void write_slot_detail(LineBuffer &out, uint64_t aggregate_id, uint32_t index,
                           uint32_t dtotal, uint32_t s) const {
        out.printf(
            "{\"schema\":\"%s\",\"event\":\"aggregate_detail\","
            "\"aggregate_id\":%llu,\"detail_index\":%u,\"detail_total\":%u,"
            "\"run\":\"%016llx\",\"rank\":0,\"kind\":\"slot\",\"key\":\"%u\",\"value\":",
            schema_id(run_v2()), (unsigned long long)aggregate_id, index, dtotal,
            (unsigned long long)run_id, s);
        out.put('{');
        out.printf("\"slot\":%u,", s);
        write_slot_fields(out, slots[s], slot_unverified[s], slot_delivery[s]);
        out.puts("}}\n");
    }

    void write_gen_detail(LineBuffer &out, uint64_t aggregate_id, uint32_t index,
                          uint32_t dtotal, uint32_t i) const {
        const auto &x = slot_gens[i];
        out.printf(
            "{\"schema\":\"%s\",\"event\":\"aggregate_detail\","
            "\"aggregate_id\":%llu,\"detail_index\":%u,\"detail_total\":%u,"
            "\"run\":\"%016llx\",\"rank\":0,\"kind\":\"generation\",\"key\":\"%u:%llu\","
            "\"value\":",
            schema_id(run_v2()), (unsigned long long)aggregate_id, index, dtotal,
            (unsigned long long)run_id, x.slot, (unsigned long long)x.alloc_gen);
        out.put('{');
        out.printf("\"slot\":%u,\"alloc_gen\":%llu,", x.slot, (unsigned long long)x.alloc_gen);
        write_slot_fields(out, x, gen_unverified[i], gen_delivery[i]);
        out.puts("}}\n");
    }

    uint32_t count_by_s() const {
        uint32_t n = 0;
        for (uint32_t s = 1u; s <= kMaxSlots; ++s)
            if (by_s[s].steps || by_s[s].decode_streams) ++n;
        return n;
    }
    uint32_t count_slots() const {
        uint32_t n = 0;
        for (uint32_t s = 0; s < kMaxSlots; ++s)
            if (slots[s].steps || slots[s].cancelled || slots[s].failed_streams) ++n;
        return n;
    }
    uint32_t count_details() const { return count_by_s() + count_slots() + slot_gen_count; }

    struct AggregateDelivery {
        bool summary_ok = false; // summary (or inline) frame reached the sink
        bool full_ok = false;    // split aggregate complete: summary+details+end
    };

    template <class EmitOne>
    AggregateDelivery emit_aggregate_impl(uint64_t engine_steps, const char *event,
                                          bool complete, bool include_complete,
                                          EmitOne emit_one) {
        const uint64_t aggregate_id = ++next_aggregate_id;
        work_buf.clear();
        write_aggregate_full(work_buf, aggregate_id, engine_steps, event, complete,
                             include_complete);
        if (!work_buf.overflow && work_buf.size <= kInlineAggregateBytes) {
            const bool ok = emit_one(work_buf.data, work_buf.size);
            publish_diag();
            return AggregateDelivery{ok, ok};
        }
        const uint32_t planned = count_details();
        // Summary first so an overflowed pipe still carries totals + loss ledger.
        work_buf.clear();
        const bool summary_fits = write_aggregate_summary(
            work_buf, aggregate_id, engine_steps, event, complete, include_complete, planned);
        bool summary_ok = false;
        if (!summary_fits) {
            note_unsent(work_buf);
            ++split.summary_missing;
        } else {
            summary_ok = emit_one(work_buf.data, work_buf.size);
            if (!summary_ok) ++split.summary_missing;
        }
        ++split.aggregates;
        uint32_t sent = 0, dropped = 0, index = 0;
        auto detail = [&](LineBuffer &b) {
            ++detail_attempted;
            if (!fits_split_frame(b)) {
                note_unsent(b);
                ++detail_dropped;
                ++dropped;
                return;
            }
            if (emit_one(b.data, b.size)) {
                ++detail_written;
                ++sent;
            } else {
                ++detail_dropped;
                ++dropped;
            }
        };
        for (uint32_t s = 1u; s <= kMaxSlots; ++s) {
            if (!by_s[s].steps && !by_s[s].decode_streams) continue;
            work_buf.clear();
            write_by_s_detail(work_buf, aggregate_id, index++, planned, s);
            detail(work_buf);
        }
        for (uint32_t s = 0; s < kMaxSlots; ++s) {
            if (!slots[s].steps && !slots[s].cancelled && !slots[s].failed_streams) continue;
            work_buf.clear();
            write_slot_detail(work_buf, aggregate_id, index++, planned, s);
            detail(work_buf);
        }
        for (uint32_t i = 0; i < slot_gen_count; ++i) {
            work_buf.clear();
            write_gen_detail(work_buf, aggregate_id, index++, planned, i);
            detail(work_buf);
        }
        work_buf.clear();
        write_aggregate_end(work_buf, aggregate_id, planned, sent, dropped, summary_ok);
        // The terminator decides whether a consumer can trust the split aggregate.
        // Its outcome used to be discarded; now it is counted either way.
        bool end_ok = false;
        if (!fits_split_frame(work_buf)) {
            note_unsent(work_buf);
            ++split.end_missing;
        } else if (emit_one(work_buf.data, work_buf.size)) {
            ++split.end_written;
            end_ok = true;
        } else {
            ++split.end_missing;
        }
        publish_diag();
        // Periodic callers treat summary delivery as emission and rely on the split
        // census; terminal callers require the complete aggregate (fail closed).
        return AggregateDelivery{summary_ok, summary_ok && dropped == 0u && end_ok};
    }

    void build_step(uint64_t engine_steps, int status, uint64_t end_ns_override, bool &emitted) {
        emitted = false;
        if (!scratch.active) return;
        if (scratch.record_count == 0u && status == 0 && !scratch.draft_work &&
            !(synthetic_decisions && dec_n != 0u)) {
            // The step emits nothing, but refused streams and unmatched
            // observations still happened on it: keep them in the census instead
            // of dropping them with the scratch record.
            scratch.invalid.clamps = invariant_clamps - scratch.clamps_at_begin;
            if (scratch.invalid.any()) invalid.add(scratch.invalid);
            if (scratch.delivery.any()) delivery.add(scratch.delivery);
            if (scratch.interrupted.any()) interrupted.add(scratch.interrupted);
            if (scratch.prefill.any()) prefill.add(scratch.prefill);
            callback_ns = sat_add(callback_ns, scratch.callback_ns);
            scratch = StepScratch{};
            return;
        }
        const uint64_t end_ns = end_ns_override ? end_ns_override : now();
        scratch.wall_ns = delta_ns(scratch.start_ns, end_ns);
        Counts step_counts{};
        step_counts.steps = 1;
        step_counts.decode_steps = scratch.decode_count > 0u ? 1u : 0u;
        step_counts.failed_steps = status == 0 ? 0u : 1u;
        step_counts.draft_ns = scratch.draft_ns;
        step_counts.proposal_ns = scratch.proposal_ns;
        step_counts.verify_ns = scratch.verify_ns;
        step_counts.rollback_ns = scratch.rollback_ns;
        step_counts.wall_ns = scratch.wall_ns;
        for (uint32_t i = 0; i < scratch.record_count; ++i) {
            auto &r = scratch.rec[i];
            if (r.pending) {
                r.pending = false;
                r.outcome = static_cast<uint8_t>(StreamOutcome::Failed);
                r.stop = static_cast<uint8_t>(StopReason::None);
                r.reached = 0;
                r.accepted = 0;
                r.committed = 0;
                r.reject_depth = 0;
            }
            auto outcome = static_cast<StreamOutcome>(r.outcome);
            const bool valid_slot = r.slot < kMaxSlots;
            auto *gen_stats = valid_slot ? slot_gen_for(r.slot, r.alloc_gen) : nullptr;
            if (outcome == StreamOutcome::Cancelled) {
                ++step_counts.cancelled;
                UnverifiedCensus &u = scratch.unverified;
                ++u.cancelled_streams;
                if (r.planned_known) {
                    u.cancelled_planned_proposed =
                        sat_add(u.cancelled_planned_proposed, r.proposed);
                    u.cancelled_planned_verify_rows =
                        sat_add(u.cancelled_planned_verify_rows, r.verify_rows);
                } else {
                    ++u.cancelled_planned_unknown;
                }
                if (valid_slot) {
                    ++slots[r.slot].cancelled;
                    if (r.planned_known) {
                        SlotUnverified &su = slot_unverified[r.slot];
                        su.planned_proposed = sat_add(su.planned_proposed, r.proposed);
                        su.planned_verify_rows = sat_add(su.planned_verify_rows, r.verify_rows);
                    }
                }
                if (gen_stats) {
                    ++gen_stats->cancelled;
                    if (r.planned_known) {
                        SlotUnverified &gu = gen_unverified[uint32_t(gen_stats - slot_gens)];
                        gu.planned_proposed = sat_add(gu.planned_proposed, r.proposed);
                        gu.planned_verify_rows = sat_add(gu.planned_verify_rows, r.verify_rows);
                    }
                }
                continue;
            }
            if (outcome == StreamOutcome::Failed) {
                // Planned work is known; reached/accepted/committed/verified are
                // unknown. Keep the plan, never fold it into the executed counts.
                ++step_counts.decode_streams;
                ++step_counts.failed_streams;
                UnverifiedCensus &u = scratch.unverified;
                ++u.failed_streams;
                u.failed_planned_proposed = sat_add(u.failed_planned_proposed, r.proposed);
                u.failed_planned_verify_rows =
                    sat_add(u.failed_planned_verify_rows, r.verify_rows);
                if (valid_slot) {
                    ++slots[r.slot].steps;
                    ++slots[r.slot].failed_streams;
                    SlotUnverified &su = slot_unverified[r.slot];
                    ++su.streams;
                    su.planned_proposed = sat_add(su.planned_proposed, r.proposed);
                    su.planned_verify_rows = sat_add(su.planned_verify_rows, r.verify_rows);
                }
                if (gen_stats) {
                    ++gen_stats->steps;
                    ++gen_stats->failed_streams;
                    SlotUnverified &gu = gen_unverified[uint32_t(gen_stats - slot_gens)];
                    ++gu.streams;
                    gu.planned_proposed = sat_add(gu.planned_proposed, r.proposed);
                    gu.planned_verify_rows = sat_add(gu.planned_verify_rows, r.verify_rows);
                }
                continue;
            }
            ++step_counts.decode_streams;
            step_counts.proposed = sat_add(step_counts.proposed, r.proposed);
            step_counts.reached = sat_add(step_counts.reached, r.reached);
            step_counts.accepted = sat_add(step_counts.accepted, r.accepted);
            step_counts.committed = sat_add(step_counts.committed, r.committed);
            step_counts.verify_rows = sat_add(step_counts.verify_rows, r.verify_rows);
            const uint64_t waste = r.verify_rows >= r.committed ? r.verify_rows - r.committed : 0u;
            step_counts.wasted_verify_rows =
                sat_add(step_counts.wasted_verify_rows, waste);
            if (r.proposed > 0u) ++step_counts.spec_streams;
            else if (outcome == StreamOutcome::Plain) ++step_counts.plain_streams;
            switch (outcome) {
            case StreamOutcome::AllAccepted: ++step_counts.all_accepted; break;
            case StreamOutcome::Rejected: ++step_counts.rejected; break;
            case StreamOutcome::Truncated: ++step_counts.truncated; break;
            case StreamOutcome::Plain: ++step_counts.plain; break;
            default: break;
            }
            if (r.proposed > r.reached) {
                ++scratch.unverified.partial_streams;
                scratch.unverified.partial_unreached =
                    sat_add(scratch.unverified.partial_unreached, r.proposed - r.reached);
                if (valid_slot) {
                    SlotUnverified &su = slot_unverified[r.slot];
                    ++su.partial_streams;
                    su.partial_unreached =
                        sat_add(su.partial_unreached, r.proposed - r.reached);
                }
                if (gen_stats) {
                    SlotUnverified &gu = gen_unverified[uint32_t(gen_stats - slot_gens)];
                    ++gu.partial_streams;
                    gu.partial_unreached = sat_add(gu.partial_unreached, r.proposed - r.reached);
                }
            }
            const uint32_t plen = std::min(r.proposed, kMaxK);
            for (uint32_t p = 0; p < plen; ++p) {
                ++scratch.proposed_by_pos[p];
                if (p < r.reached) ++scratch.reached_by_pos[p];
                if (p < r.accepted) ++scratch.accepted_by_pos[p];
            }
            if (r.proposed > kMaxK) {
                scratch.overflow_proposed =
                    sat_add(scratch.overflow_proposed, r.proposed - kMaxK);
            }
            if (r.reached > kMaxK) {
                scratch.overflow_reached =
                    sat_add(scratch.overflow_reached, r.reached - kMaxK);
            }
            if (r.accepted > kMaxK) {
                scratch.overflow_accepted =
                    sat_add(scratch.overflow_accepted, r.accepted - kMaxK);
            }
            if (r.proposed > scratch.max_pos) scratch.max_pos = r.proposed;
            if (outcome == StreamOutcome::Rejected) {
                if (r.reject_depth < kMaxK) ++scratch.rejection_depth_hist[r.reject_depth];
                else ++scratch.rejection_depth_overflow;
            }
            if (valid_slot) apply_stream_stats(slots[r.slot], r, outcome, waste);
            if (gen_stats) apply_stream_stats(*gen_stats, r, outcome, waste);
            // Delivery is folded only for completed streams: a stream that never
            // completed has unknown delivery and must not read as zero.
            scratch.delivery.add_stream(r.delivered_accepted, r.delivered_refused,
                                        r.delivered_suppressed, r.delivered_unattempted);
            if (valid_slot)
                slot_delivery[r.slot].add_stream(r.delivered_accepted, r.delivered_refused,
                                                 r.delivered_suppressed,
                                                 r.delivered_unattempted);
            if (gen_stats)
                gen_delivery[uint32_t(gen_stats - slot_gens)].add_stream(
                    r.delivered_accepted, r.delivered_refused, r.delivered_suppressed,
                    r.delivered_unattempted);
        }
        if (scratch.max_pos > max_proposed_seen) max_proposed_seen = scratch.max_pos;
        scratch.invalid.clamps = invariant_clamps - scratch.clamps_at_begin;
        if (scratch.invalid.any()) invalid.add(scratch.invalid);
        if (scratch.unverified.any()) unverified.add(scratch.unverified);
        if (scratch.delivery.any()) delivery.add(scratch.delivery);
        if (scratch.interrupted.any()) interrupted.add(scratch.interrupted);
        if (scratch.prefill.any()) prefill.add(scratch.prefill);
        callback_ns = sat_add(callback_ns, scratch.callback_ns);
        add_counts(total, step_counts);
        for (uint32_t p = 0; p < kMaxK; ++p) {
            total.proposed_by_pos[p] =
                sat_add(total.proposed_by_pos[p], scratch.proposed_by_pos[p]);
            total.reached_by_pos[p] =
                sat_add(total.reached_by_pos[p], scratch.reached_by_pos[p]);
            total.accepted_by_pos[p] =
                sat_add(total.accepted_by_pos[p], scratch.accepted_by_pos[p]);
            total.rejection_depth_hist[p] =
                sat_add(total.rejection_depth_hist[p], scratch.rejection_depth_hist[p]);
        }
        total.pos_overflow_proposed =
            sat_add(total.pos_overflow_proposed, scratch.overflow_proposed);
        total.pos_overflow_reached =
            sat_add(total.pos_overflow_reached, scratch.overflow_reached);
        total.pos_overflow_accepted =
            sat_add(total.pos_overflow_accepted, scratch.overflow_accepted);
        total.rejection_depth_overflow =
            sat_add(total.rejection_depth_overflow, scratch.rejection_depth_overflow);
        const uint32_t s_count = std::min(scratch.decode_count, kMaxSlots);
        if (s_count > 0u) {
            add_counts(by_s[s_count], step_counts);
            add_counts(buckets[concurrency_bucket(s_count)], step_counts);
        }
        work_buf.clear();
        write_step_line(work_buf, engine_steps, status, step_counts);
        scratch = StepScratch{};
        emitted = true;
    }

    bool finalize_step(FILE *out, uint64_t engine_steps, int status,
                       uint64_t end_ns_override = 0) {
        bool built = false;
        build_step(engine_steps, status, end_ns_override, built);
        if (!built) return false;
        if (!out) {
            publish_diag();
            return true;
        }
        if (work_buf.overflow) {
            sink.note_unsubmitted_unknown();
            publish_diag();
            return false;
        }
        const bool ok = write_file_line(out, work_buf.data, work_buf.size);
        publish_diag();
        return ok;
    }

    bool finalize_step_sink(uint64_t engine_steps, int status,
                            uint64_t end_ns_override = 0) {
        bool built = false;
        build_step(engine_steps, status, end_ns_override, built);
        if (!built) return false;
        if (work_buf.overflow) {
            sink.note_unsubmitted_unknown();
            publish_diag();
            return false;
        }
        const bool ok = sink.submit(work_buf.data, work_buf.size);
        publish_diag();
        return ok;
    }

    AggregateDelivery emit_aggregate_file(FILE *out, uint64_t engine_steps, const char *event,
                                          bool complete, bool include_complete) {
        if (!out) return AggregateDelivery{};
        return emit_aggregate_impl(engine_steps, event, complete, include_complete,
                                   [&](const char *data, size_t n) {
                                       return write_file_line(out, data, n);
                                   });
    }

    AggregateDelivery emit_aggregate_sink(uint64_t engine_steps, const char *event,
                                          bool complete, bool include_complete) {
        return emit_aggregate_impl(engine_steps, event, complete, include_complete,
                                   [&](const char *data, size_t n) {
                                       return sink.submit(data, n);
                                   });
    }

    bool maybe_emit_periodic(FILE *out, uint64_t engine_steps) {
        if (!out || !should_emit_periodic(engine_steps)) return false;
        return emit_aggregate_file(out, engine_steps, "periodic", true, false).summary_ok;
    }

    bool maybe_emit_periodic_sink(uint64_t engine_steps) {
        if (!should_emit_periodic(engine_steps)) return false;
        return emit_aggregate_sink(engine_steps, "periodic", true, false).summary_ok;
    }

    bool emit_json(FILE *out, uint64_t engine_steps, EmitReason reason) {
        if (!out) return false;
        const char *event = reason == EmitReason::Periodic ? "periodic" : "drain";
        const bool drain = reason != EmitReason::Periodic;
        const AggregateDelivery r =
            emit_aggregate_file(out, engine_steps, event, true, drain);
        return drain ? r.full_ok : r.summary_ok;
    }

    bool emit_drain(FILE *out, uint64_t engine_steps, bool complete) {
        if (!out || drain_emitted) return false;
        drain_emitted = true;
        final_engine_steps = engine_steps;
        final_complete = complete;
        // An unfinished teardown still gets its terminal frame, marked
        // complete=false: the verdict stays false, but a reader can see the
        // partial capture instead of losing it.
        const AggregateDelivery delivered =
            emit_aggregate_file(out, engine_steps, "drain", complete, true);
        drain_written = complete && delivered.full_ok;
        publish_diag(); // drain_ok must already carry this drain's verdict
        return drain_written;
    }

    bool emit_drain_sink(uint64_t engine_steps, bool complete) {
        if (drain_emitted) return false;
        drain_emitted = true;
        final_engine_steps = engine_steps;
        final_complete = complete;
        // An unfinished teardown still gets its terminal frame, marked
        // complete=false: the verdict stays false, but a reader can see the
        // partial capture instead of losing it.
        const AggregateDelivery delivered =
            emit_aggregate_sink(engine_steps, "drain", complete, true);
        drain_written = complete && delivered.full_ok;
        publish_diag(); // drain_ok must already carry this drain's verdict
        return drain_written;
    }

    bool emit_raw_frame_sink(const char *data, size_t n) {
        const bool ok = sink.submit(data, n);
        publish_diag();
        return ok;
    }

    SlotGenStats *slot_gen_for(uint32_t slot, uint64_t alloc_gen) {
        if (slot >= kMaxSlots) return nullptr;
        for (uint32_t i = 0; i < slot_gen_count; ++i) {
            if (slot_gens[i].slot == slot && slot_gens[i].alloc_gen == alloc_gen)
                return &slot_gens[i];
        }
        if (slot_gen_count >= kMaxSlotGens) {
            ++slot_gen_overflow;
            return nullptr;
        }
        auto &g = slot_gens[slot_gen_count++];
        g = SlotGenStats{};
        g.slot = slot;
        g.alloc_gen = alloc_gen;
        return &g;
    }

    static void apply_stream_stats(SlotStats &sl, const PendingStream &r,
                                   StreamOutcome outcome, uint64_t waste) {
        ++sl.steps;
        if (r.proposed > 0u) ++sl.spec_streams;
        else if (outcome == StreamOutcome::Plain) ++sl.plain_streams;
        sl.proposed = sat_add(sl.proposed, r.proposed);
        sl.reached = sat_add(sl.reached, r.reached);
        sl.accepted = sat_add(sl.accepted, r.accepted);
        sl.committed = sat_add(sl.committed, r.committed);
        sl.verify_rows = sat_add(sl.verify_rows, r.verify_rows);
        sl.wasted_verify_rows = sat_add(sl.wasted_verify_rows, waste);
        switch (outcome) {
        case StreamOutcome::AllAccepted: ++sl.all_accepted; break;
        case StreamOutcome::Rejected: ++sl.rejected; break;
        case StreamOutcome::Truncated: ++sl.truncated; break;
        case StreamOutcome::Plain: ++sl.plain; break;
        default: break;
        }
    }
};

// Small, disabled-cheap facade: all heavy tables/buffers live in SpecState,
// allocated only by configure(true, ...). Disabled calls are one pointer test.
class SpecTelemetry {
public:
    using ClockFn = uint64_t (*)(void *);

    SpecTelemetry() = default;
    ~SpecTelemetry() { stop_output(); }
    SpecTelemetry(const SpecTelemetry &) = delete;
    SpecTelemetry &operator=(const SpecTelemetry &) = delete;

    void set_clock(ClockFn fn, void *ctx = nullptr) {
        clock_ = fn ? fn : &steady_now_ns;
        clock_ctx_ = ctx;
        if (state_) {
            state_->clock = clock_;
            state_->clock_ctx = clock_ctx_;
        }
    }

    bool configure(bool enabled, uint64_t id) {
        if (state_) stop_output();
        state_.reset();
        if (!enabled) return true;
        if (!diag_) {
            diag_.reset(new (std::nothrow) DiagChannel());
            if (!diag_) return false;
        }
        diag_->reset();
        SpecState *raw = new (std::nothrow) SpecState();
        if (!raw) return false;
        state_.reset(raw);
        state_->diag = diag_.get();
        state_->clock = clock_;
        state_->clock_ctx = clock_ctx_;
        state_->reset_stats();
        state_->run_id = id;
        state_->work_buf.ensure();
        state_->publish_diag(false);
        return true;
    }

    bool enabled() const { return state_ != nullptr; }

    // Explicit per-instance synthetic opt-in. No environment variable or global
    // switch can enable per-token diagnostics; default is fail-closed off.
    bool enable_synthetic_decisions(bool enabled = true) {
        if (!state_) return false;
        state_->synthetic_decisions = enabled;
        return true;
    }
    bool synthetic_decisions_enabled() const {
        return state_ && state_->synthetic_decisions;
    }
    void scrub_sensitive() {
        if (state_) state_->scrub_sensitive();
    }

    bool start_output_fd(int fd) {
        if (!state_) return false;
        const bool ok = state_->sink.start(fd, !state_->final_published);
        if (ok) {
            // Only a descriptor that actually became the sink may reopen the
            // terminal state. A rejected restart used to clear final_published
            // before validation, which silently un-finalized a published snapshot.
            state_->final_published = false;
            state_->drain_emitted = false;
            state_->drain_written = false;
            state_->final_engine_steps = 0;
            state_->final_complete = false;
            state_->post_final_publishes = 0;
            state_->publish_diag(false);
        } else if (!state_->final_published) {
            state_->publish_diag(false);
        }
        return ok;
    }

    // Explicit stop: close only (no poll/drain/join) then publish final=true once.
    // The diagnostic snapshot survives sink failure and configure(false).
    void stop_output() {
        if (!state_) return;
        if (state_->final_published) return;
        state_->sink.stop();
        state_->scrub_sensitive();
        state_->final_published = true;
        state_->publish_diag(true);
    }

    OutputHealth output_health() const {
        if (!state_) return OutputHealth{};
        return state_->sink.health();
    }

    // Lock-free bounded read. False when disabled/unallocated or if concurrent
    // publishes collided on all kDiagReadAttempts retries (out is zeroed).
    bool diagnostics(DiagnosticSnapshot &out) const {
        if (!diag_) {
            out = DiagnosticSnapshot{};
            return false;
        }
        return diag_->read(out);
    }
    DiagnosticSnapshot diagnostic_snapshot() const {
        DiagnosticSnapshot s;
        (void)diagnostics(s);
        return s;
    }
    bool final_diagnostics(DiagnosticSnapshot &out) const {
        return diagnostics(out) && out.final;
    }
    DiagnosticSnapshot final_snapshot() const {
        DiagnosticSnapshot s;
        (void)final_diagnostics(s);
        return s;
    }

    uint64_t dropped_records() const {
        return state_ ? state_->sink.health().dropped_records() : 0u;
    }

    uint64_t now_ns() const { return state_ ? state_->now() : 0u; }

    bool should_emit_periodic(uint64_t engine_steps) const {
        return spec_telem::should_emit_periodic(engine_steps);
    }

    uint64_t phase_ns(Phase phase) const { return state_ ? state_->phase_ns(phase) : 0u; }

    void begin_step() {
        if (state_) state_->begin_step();
    }
    void begin_step_at(uint64_t start_ns) {
        if (state_) state_->begin_step_at(start_ns);
    }
    void begin_plan(uint32_t rows) {
        if (state_) state_->begin_plan(rows);
    }
    bool add_stream(uint32_t slot, uint32_t proposed, uint32_t verify_rows, bool greedy,
                    DraftSource source, uint64_t alloc_gen = 0) {
        return state_ && state_->add_stream(slot, proposed, verify_rows, greedy, source,
                                            alloc_gen);
    }
    void note_cancel(int slot, uint64_t alloc_gen = 0) {
        if (state_) state_->note_cancel(slot, alloc_gen);
    }
    // Cancellation whose planned draft tokens / verify rows the caller knows.
    void note_cancel_planned(int slot, uint64_t alloc_gen, uint32_t planned_proposed,
                             uint32_t planned_verify_rows) {
        if (state_)
            state_->note_cancel_planned(slot, alloc_gen, planned_proposed, planned_verify_rows);
    }
    bool complete_stream(uint32_t slot, const VerifyObservation &obs, bool rollback,
                         uint64_t alloc_gen = 0, const TokenDelivery *delivery = nullptr) {
        return state_ && state_->complete_stream(slot, obs, rollback, alloc_gen, delivery);
    }
    bool complete_plain(uint32_t slot, uint32_t committed, bool rollback = false,
                        uint64_t alloc_gen = 0, const TokenDelivery *delivery = nullptr) {
        return state_ && state_->complete_plain(slot, committed, rollback, alloc_gen, delivery);
    }
    void exclude_phase_ns(Phase phase, uint64_t ns) {
        if (state_) state_->exclude_phase_ns(phase, ns);
    }
    void add_callback_ns(uint64_t ns) {
        if (state_) state_->add_callback_ns(ns);
    }
    // Observed census of a decode stream whose emit loop did not complete, and
    // of a prefill stream. Disabled engine: one pointer test, no work.
    void note_stream_observed(uint32_t slot, uint64_t alloc_gen, const StreamCensus &c) {
        if (state_) state_->note_stream_observed(slot, alloc_gen, c);
    }
    void note_prefill_stream(uint32_t slot, const StreamCensus &c) {
        if (state_) state_->note_prefill_stream(slot, c);
    }
    void note_decision(const dec_cap::DecisionRecord &r) {
        if (state_ && state_->synthetic_decisions) state_->note_decision(r);
    }
    uint64_t run_id_public() const { return state_ ? state_->run_id : 0u; }
    uint32_t step_seq_public() const { return state_ ? uint32_t(state_->step_seq) : 0u; }
    const ObservedCensus &interrupted_census() const {
        return state_ ? state_->interrupted : empty_observed();
    }
    const ObservedCensus &prefill_census() const {
        return state_ ? state_->prefill : empty_observed();
    }
    const ObservedCensus &slot_prefill_census(uint32_t s) const {
        return (state_ && s < kMaxSlots) ? state_->slot_prefill[s] : empty_observed();
    }
    const DeliveryCensus &delivery_census() const {
        return state_ ? state_->delivery : empty_delivery();
    }
    const DeliveryCensus &slot_delivery(uint32_t s) const {
        return (state_ && s < kMaxSlots) ? state_->slot_delivery[s] : empty_delivery();
    }
    const DeliveryCensus &gen_delivery(uint32_t i) const {
        return (state_ && i < kMaxSlotGens) ? state_->gen_delivery[i] : empty_delivery();
    }
    uint64_t callback_ns() const { return state_ ? state_->callback_ns : 0u; }
    void add_phase_ns(Phase phase, uint64_t ns) {
        if (state_) state_->add_phase_ns(phase, ns);
    }

    bool finalize_step(FILE *out, uint64_t engine_steps, int status,
                       uint64_t end_ns_override = 0) {
        return state_ && state_->finalize_step(out, engine_steps, status, end_ns_override);
    }
    bool finalize_step_sink(uint64_t engine_steps, int status,
                            uint64_t end_ns_override = 0) {
        return state_ && state_->finalize_step_sink(engine_steps, status, end_ns_override);
    }
    // Compatibility name used by engine: sink output, clock only when enabled.
    bool finalize_step_queued(uint64_t engine_steps, int status,
                              uint64_t end_ns_override = 0) {
        return finalize_step_sink(engine_steps, status, end_ns_override);
    }
    bool maybe_emit_periodic(FILE *out, uint64_t engine_steps) {
        return state_ && state_->maybe_emit_periodic(out, engine_steps);
    }
    bool maybe_emit_periodic_sink(uint64_t engine_steps) {
        return state_ && state_->maybe_emit_periodic_sink(engine_steps);
    }
    bool maybe_emit_periodic_queued(uint64_t engine_steps) {
        return maybe_emit_periodic_sink(engine_steps);
    }
    bool emit_json(FILE *out, uint64_t engine_steps, EmitReason reason) {
        return state_ && state_->emit_json(out, engine_steps, reason);
    }
    bool emit_drain(FILE *out, uint64_t engine_steps, bool complete) {
        return state_ && state_->emit_drain(out, engine_steps, complete);
    }
    bool emit_drain_sink(uint64_t engine_steps, bool complete) {
        return state_ && state_->emit_drain_sink(engine_steps, complete);
    }
    bool emit_drain_queued(uint64_t engine_steps, bool complete) {
        return emit_drain_sink(engine_steps, complete);
    }
    bool emit_raw_frame(const char *data, size_t n) {
        return state_ && state_->emit_raw_frame_sink(data, n);
    }

    // Public counters for tests/diagnostics.
    const TotalStats &total_stats() const { return total_ref(); }
    const SlotStats &slot_stats(uint32_t s) const { return state_ ? state_->slots[s] : empty_slot(); }
    uint32_t slot_gen_count() const { return state_ ? state_->slot_gen_count : 0u; }
    uint64_t slot_gen_overflow() const { return state_ ? state_->slot_gen_overflow : 0u; }
    const SlotGenStats &slot_gen(uint32_t i) const { return state_->slot_gens[i]; }
    const Counts &by_s(uint32_t s) const { return state_ ? state_->by_s[s] : empty_counts(); }
    const Counts &bucket(uint32_t b) const { return state_ ? state_->buckets[b] : empty_counts(); }
    uint64_t invalid_streams() const { return state_ ? state_->invalid_streams : 0u; }
    uint64_t invariant_clamps() const { return state_ ? state_->invariant_clamps : 0u; }
    const InvalidCensus &invalid_census() const {
        return state_ ? state_->invalid : empty_invalid();
    }
    const UnverifiedCensus &unverified_census() const {
        return state_ ? state_->unverified : empty_unverified();
    }
    const SplitCensus &split_census() const { return state_ ? state_->split : empty_split(); }
    const SlotUnverified &slot_unverified_stats(uint32_t s) const {
        return (state_ && s < kMaxSlots) ? state_->slot_unverified[s] : empty_slot_unverified();
    }
    const SlotUnverified &gen_unverified_stats(uint32_t i) const {
        return (state_ && i < kMaxSlotGens) ? state_->gen_unverified[i] : empty_slot_unverified();
    }
    uint64_t post_final_publishes() const { return state_ ? state_->post_final_publishes : 0u; }

private:
    static const TotalStats &total_ref_empty() {
        static const TotalStats e{};
        return e;
    }
    const TotalStats &total_ref() const { return state_ ? state_->total : total_ref_empty(); }
    static const SlotStats &empty_slot() {
        static const SlotStats e{};
        return e;
    }
    static const Counts &empty_counts() {
        static const Counts e{};
        return e;
    }
    static const InvalidCensus &empty_invalid() {
        static const InvalidCensus e{};
        return e;
    }
    static const UnverifiedCensus &empty_unverified() {
        static const UnverifiedCensus e{};
        return e;
    }
    static const SplitCensus &empty_split() {
        static const SplitCensus e{};
        return e;
    }
    static const SlotUnverified &empty_slot_unverified() {
        static const SlotUnverified e{};
        return e;
    }
    static const DeliveryCensus &empty_delivery() {
        static const DeliveryCensus e{};
        return e;
    }
    static const ObservedCensus &empty_observed() {
        static const ObservedCensus e{};
        return e;
    }

    std::unique_ptr<SpecState> state_{};
    std::unique_ptr<DiagChannel> diag_{};
    ClockFn clock_ = &steady_now_ns;
    void *clock_ctx_ = nullptr;
};

class HostPhase {
public:
    HostPhase(SpecTelemetry &telemetry, Phase phase)
        : telemetry_(phase != Phase::None && telemetry.enabled() ? &telemetry : nullptr),
          phase_(phase) {
        if (telemetry_) start_ns_ = telemetry_->now_ns();
    }
    ~HostPhase() { stop(); }
    HostPhase(const HostPhase &) = delete;
    HostPhase &operator=(const HostPhase &) = delete;

    void stop() {
        if (!telemetry_) return;
        telemetry_->add_phase_ns(phase_, delta_ns(start_ns_, telemetry_->now_ns()));
        telemetry_ = nullptr;
    }

private:
    SpecTelemetry *telemetry_ = nullptr;
    Phase phase_ = Phase::None;
    uint64_t start_ns_ = 0;
};

} // namespace hmrt::spec_telem

#endif
