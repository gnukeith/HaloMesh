#ifndef HM_SPEC_TELEMETRY_HPP
#define HM_SPEC_TELEMETRY_HPP

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <limits>

namespace hmrt::spec_telem {

inline constexpr uint32_t kMaxK = 16u;
inline constexpr uint32_t kMaxSlots = 256u;
inline constexpr uint32_t kBucketCount = 5u;
inline constexpr uint64_t kEmitEverySteps = 128u;

enum class Phase : uint8_t { None = 0, Draft = 1, Verify = 2, Rollback = 3 };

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

    double accept_rate_at(uint32_t pos) const {
        if (pos >= kMaxK || !proposed_by_pos[pos]) return 0.0;
        return safe_div(static_cast<double>(accepted_by_pos[pos]),
                        static_cast<double>(proposed_by_pos[pos]));
    }
    double cond_survival_at(uint32_t pos) const {
        if (pos >= kMaxK || !reached_by_pos[pos]) return 0.0;
        return safe_div(static_cast<double>(accepted_by_pos[pos]),
                        static_cast<double>(reached_by_pos[pos]));
    }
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

struct VerifyObservation {
    uint32_t reached = 0;
    uint32_t accepted = 0;
    uint32_t committed = 0;
    uint32_t verify_rows = 0;
    uint32_t reject_depth = 0;
    StreamOutcome outcome = StreamOutcome::Plain;
    StopReason stop = StopReason::None;
};

inline uint64_t sat_add(uint64_t a, uint64_t b) {
    return a > std::numeric_limits<uint64_t>::max() - b
               ? std::numeric_limits<uint64_t>::max()
               : a + b;
}

inline uint64_t delta_ns(uint64_t start, uint64_t end) {
    return end > start ? end - start : 0u;
}

inline uint64_t now_ns() {
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(
        std::chrono::steady_clock::now().time_since_epoch()).count();
    return ns > 0 ? static_cast<uint64_t>(ns) : 0u;
}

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

inline uint64_t splitmix64(uint64_t x) {
    x ^= x >> 30;
    x *= 0xbf58476d1ce4e5b9ULL;
    x ^= x >> 27;
    x *= 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}

inline uint64_t anonymous_run_id(uint64_t entropy) { return splitmix64(entropy); }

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
inline VerifyObservation observe_verify_decision(const uint32_t *drafts, uint32_t draft_count,
                                                 const uint32_t *emitted, uint32_t committed_count,
                                                 uint32_t verify_rows, uint32_t remaining,
                                                 uint32_t eos_token_id) {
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
        out.stop = (eos_token_id && committed > 0u && emitted &&
                    emitted[matched] == eos_token_id)
                       ? StopReason::Eos
                       : StopReason::None;
        return out;
    }
    out.accepted = matched;
    out.reached = matched;
    if (committed == k + 1u) {
        out.outcome = StreamOutcome::AllAccepted;
        out.stop = StopReason::None;
        return out;
    }
    out.outcome = StreamOutcome::Truncated;
    if (eos_token_id && committed > 0u && emitted && emitted[committed - 1u] == eos_token_id) {
        out.stop = StopReason::Eos;
    } else if (remaining != std::numeric_limits<uint32_t>::max() && committed >= remaining) {
        out.stop = StopReason::Remaining;
    } else {
        out.stop = StopReason::Other;
    }
    return out;
}

struct PendingStream {
    uint32_t slot = 0;
    uint32_t proposed = 0;
    uint32_t verify_rows = 0;
    uint32_t reached = 0;
    uint32_t accepted = 0;
    uint32_t committed = 0;
    uint32_t reject_depth = 0;
    uint8_t outcome = 0;
    uint8_t stop = 0;
    uint8_t source = 0;
    bool greedy = false;
    bool rollback = false;
    bool pending = false;
    bool cancel_record = false;
};

struct StepScratch {
    uint64_t start_ns = 0;
    uint64_t step_seq = 0;
    uint64_t draft_ns = 0;
    uint64_t verify_ns = 0;
    uint64_t rollback_ns = 0;
    uint64_t wall_ns = 0;
    uint32_t plan_rows = 0;
    uint32_t decode_count = 0;
    uint32_t cancel_count = 0;
    uint32_t record_count = 0;
    uint32_t max_pos = 0;
    bool active = false;
    PendingStream rec[kMaxSlots]{};
    uint64_t proposed_by_pos[kMaxK]{};
    uint64_t reached_by_pos[kMaxK]{};
    uint64_t accepted_by_pos[kMaxK]{};
    uint64_t rejection_depth_hist[kMaxK]{};
    uint64_t overflow_proposed = 0;
    uint64_t overflow_reached = 0;
    uint64_t overflow_accepted = 0;
    uint64_t rejection_depth_overflow = 0;
};

struct SpecTelemetry {
    TotalStats total{};
    SlotStats slots[kMaxSlots]{};
    Counts by_s[kMaxSlots + 1]{};
    Counts buckets[kBucketCount]{};
    StepScratch scratch{};
    uint32_t max_proposed_seen = 0;
    uint64_t step_seq = 0;
    uint64_t run_id = 0;
    uint64_t invalid_streams = 0;
    uint64_t invariant_clamps = 0;
    bool enabled_flag = false;
    bool drain_emitted = false;

    SpecTelemetry() = default;

    void configure(bool enabled, uint64_t id) {
        *this = SpecTelemetry{};
        enabled_flag = enabled;
        run_id = enabled ? id : 0u;
    }

    bool enabled() const { return enabled_flag; }

    bool should_emit_periodic(uint64_t engine_steps) const {
        return spec_telem::should_emit_periodic(engine_steps);
    }

    uint64_t phase_ns(Phase phase) const {
        if (!enabled_flag) return 0;
        switch (phase) {
        case Phase::Draft: return scratch.draft_ns;
        case Phase::Verify: return scratch.verify_ns;
        case Phase::Rollback: return scratch.rollback_ns;
        case Phase::None: break;
        }
        return 0;
    }

    void begin_step() {
        if (!enabled_flag) return;
        begin_step_at(now_ns());
    }

    void begin_step_at(uint64_t start_ns) {
        if (!enabled_flag) return;
        scratch = StepScratch{};
        scratch.active = true;
        scratch.start_ns = start_ns;
        scratch.step_seq = ++step_seq;
    }

    void begin_plan(uint32_t rows) {
        if (!enabled_flag || !scratch.active) return;
        scratch.plan_rows = rows;
    }

    bool add_stream(uint32_t slot, uint32_t proposed, uint32_t verify_rows, bool greedy,
                    DraftSource source) {
        if (!enabled_flag || !scratch.active) return false;
        if (slot >= kMaxSlots || scratch.record_count >= kMaxSlots) {
            ++invalid_streams;
            return false;
        }
        PendingStream &r = scratch.rec[scratch.record_count++];
        r = PendingStream{};
        r.slot = slot;
        r.proposed = proposed;
        r.verify_rows = verify_rows;
        r.greedy = greedy;
        r.source = static_cast<uint8_t>(source);
        r.pending = true;
        ++scratch.decode_count;
        return true;
    }

    void note_cancel(int slot) {
        if (!enabled_flag || !scratch.active) return;
        if (scratch.record_count >= kMaxSlots) {
            ++invalid_streams;
            return;
        }
        PendingStream &r = scratch.rec[scratch.record_count++];
        r = PendingStream{};
        r.slot = (slot >= 0 && uint32_t(slot) < kMaxSlots) ? uint32_t(slot)
                                                           : std::numeric_limits<uint32_t>::max();
        r.outcome = static_cast<uint8_t>(StreamOutcome::Cancelled);
        r.cancel_record = true;
        ++scratch.cancel_count;
    }

    bool complete_stream(uint32_t slot, const VerifyObservation &obs, bool rollback) {
        if (!enabled_flag || !scratch.active) return false;
        PendingStream *found = nullptr;
        for (uint32_t i = 0; i < scratch.record_count; ++i) {
            auto &r = scratch.rec[i];
            if (r.pending && !r.cancel_record && r.slot == slot) {
                found = &r;
                break;
            }
        }
        if (!found) return false;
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
                stop = StopReason::None;
            } else if (outcome == StreamOutcome::Rejected && reject_ok) {
                depth = accepted;
            } else if (trunc_ok) {
                if (outcome != StreamOutcome::Truncated) ++invariant_clamps;
                outcome = StreamOutcome::Truncated;
                depth = 0u;
            } else if (reject_ok) {
                outcome = StreamOutcome::Rejected;
                depth = accepted;
                stop = obs.stop;
                ++invariant_clamps;
            } else {
                outcome = StreamOutcome::Truncated;
                reached = accepted;
                committed = accepted;
                depth = 0u;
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
        r.pending = false;
        return true;
    }

    bool complete_plain(uint32_t slot, uint32_t committed, bool rollback = false) {
        VerifyObservation obs;
        obs.committed = committed;
        obs.outcome = StreamOutcome::Plain;
        obs.stop = StopReason::None;
        return complete_stream(slot, obs, rollback);
    }

    void add_phase_ns(Phase phase, uint64_t ns) {
        if (!enabled_flag || !scratch.active) return;
        switch (phase) {
        case Phase::Draft: scratch.draft_ns = sat_add(scratch.draft_ns, ns); break;
        case Phase::Verify: scratch.verify_ns = sat_add(scratch.verify_ns, ns); break;
        case Phase::Rollback: scratch.rollback_ns = sat_add(scratch.rollback_ns, ns); break;
        case Phase::None: break;
        }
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
        d.verify_ns = sat_add(d.verify_ns, s.verify_ns);
        d.rollback_ns = sat_add(d.rollback_ns, s.rollback_ns);
        d.wall_ns = sat_add(d.wall_ns, s.wall_ns);
    }

    static void write_group(FILE *out, const Counts &c) {
        std::fprintf(out,
                     "{\"steps\":%llu,\"decode_streams\":%llu,\"spec_streams\":%llu,"
                     "\"plain_streams\":%llu,\"failed_streams\":%llu,\"failed_steps\":%llu,"
                     "\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu,\"committed\":%llu,"
                     "\"verify_rows\":%llu,\"wasted\":%llu,\"all_accepted\":%llu,"
                     "\"rejected\":%llu,\"truncated\":%llu,\"plain\":%llu,\"cancelled\":%llu,"
                     "\"draft_ms\":%.6f,\"verify_ms\":%.6f,\"rollback_ms\":%.6f,"
                     "\"wall_ms\":%.6f,\"committed_per_ms\":%.6f}",
                     (unsigned long long)c.steps, (unsigned long long)c.decode_streams,
                     (unsigned long long)c.spec_streams, (unsigned long long)c.plain_streams,
                     (unsigned long long)c.failed_streams, (unsigned long long)c.failed_steps,
                     (unsigned long long)c.proposed, (unsigned long long)c.reached,
                     (unsigned long long)c.accepted, (unsigned long long)c.committed,
                     (unsigned long long)c.verify_rows, (unsigned long long)c.wasted_verify_rows,
                     (unsigned long long)c.all_accepted, (unsigned long long)c.rejected,
                     (unsigned long long)c.truncated, (unsigned long long)c.plain,
                     (unsigned long long)c.cancelled, ns_to_ms(c.draft_ns),
                     ns_to_ms(c.verify_ns), ns_to_ms(c.rollback_ns), ns_to_ms(c.wall_ns),
                     rate_per_ms(c.committed, c.wall_ns));
    }

    void write_positions(FILE *out, const uint64_t *prop, const uint64_t *reached,
                         const uint64_t *accepted, uint32_t len) const {
        const char *names[4] = {"proposed_by_pos", "reached_by_pos", "accepted_by_pos",
                                "cond_survival_by_pos"};
        const uint64_t *arrays[3] = {prop, reached, accepted};
        for (unsigned j = 0; j < 4u; ++j) {
            std::fprintf(out, ",\"%s\":[", names[j]);
            for (uint32_t i = 0; i < len; ++i) {
                if (i) std::fputc(',', out);
                if (j < 3u) {
                    std::fprintf(out, "%llu", (unsigned long long)arrays[j][i]);
                } else {
                    const double v = safe_div(static_cast<double>(accepted[i]),
                                              static_cast<double>(reached[i]));
                    std::fprintf(out, "%.6f", v);
                }
            }
            std::fputc(']', out);
        }
    }

    void write_slot(FILE *out, const PendingStream &r) const {
        std::fputc('{', out);
        if (r.slot == std::numeric_limits<uint32_t>::max()) {
            std::fputs("\"slot\":null", out);
        } else {
            std::fprintf(out, "\"slot\":%u", r.slot);
        }
        const auto outcome = static_cast<StreamOutcome>(r.outcome);
        if (outcome == StreamOutcome::Cancelled) {
            std::fputs(",\"outcome\":\"cancelled\"}", out);
            return;
        }
        std::fprintf(out, ",\"K\":%u,\"M\":%u,\"outcome\":\"%s\"", r.proposed, r.verify_rows,
                     outcome_name(outcome));
        if (outcome == StreamOutcome::Failed) {
            std::fputc('}', out);
            return;
        }
        const uint32_t wasted = r.verify_rows >= r.committed ? r.verify_rows - r.committed : 0u;
        std::fprintf(out,
                     ",\"reached\":%u,\"accepted\":%u,\"committed\":%u,\"wasted\":%u,"
                     "\"stop\":\"%s\"",
                     r.reached, r.accepted, r.committed, wasted,
                     stop_name(static_cast<StopReason>(r.stop)));
        if (outcome == StreamOutcome::Rejected) {
            std::fprintf(out, ",\"reject_depth\":%u", r.reject_depth);
        }
        std::fprintf(out, ",\"rollback\":%s,\"greedy\":%s,\"source\":\"%s\",\"pos\":[",
                     r.rollback ? "true" : "false", r.greedy ? "true" : "false",
                     source_name(static_cast<DraftSource>(r.source)));
        const uint32_t plen = std::min(r.proposed, kMaxK);
        for (uint32_t p = 0; p < plen; ++p) {
            if (p) std::fputc(',', out);
            const unsigned got_reached = p < r.reached ? 1u : 0u;
            const unsigned got_accepted = p < r.accepted ? 1u : 0u;
            const double cond = got_reached ? (got_accepted ? 1.0 : 0.0) : 0.0;
            std::fprintf(out, "[1,%u,%u,%.6f]", got_reached, got_accepted, cond);
        }
        std::fputs("]}", out);
    }

    void write_step_line(FILE *out, uint64_t engine_steps, int status,
                         const Counts &step_counts) const {
        std::fprintf(out,
                     "{\"schema\":\"halomesh.spec_telemetry.v1\",\"event\":\"step\","
                     "\"run\":\"%016llx\",\"rank\":0,\"engine_steps\":%llu,\"step\":%llu,"
                     "\"S\":%u,\"cancels\":%u,\"plan_rows\":%u,\"verify_rows\":%llu,"
                     "\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu,"
                     "\"committed\":%llu,\"wasted\":%llu,\"draft_ms\":%.6f,"
                     "\"verify_ms\":%.6f,\"rollback_ms\":%.6f,\"wall_ms\":%.6f,"
                     "\"committed_per_ms\":%.6f,\"device_elapsed_ms\":null,"
                     "\"timing_scope\":\"host_wall_no_added_sync\","
                     "\"expert_traffic\":\"unavailable\","
                     "\"row_proxy\":\"verify_rows_per_committed_tok\","
                     "\"row_proxy_value\":%.6f",
                     (unsigned long long)run_id, (unsigned long long)engine_steps,
                     (unsigned long long)scratch.step_seq, scratch.decode_count,
                     scratch.cancel_count, scratch.plan_rows,
                     (unsigned long long)step_counts.verify_rows,
                     (unsigned long long)step_counts.proposed,
                     (unsigned long long)step_counts.reached,
                     (unsigned long long)step_counts.accepted,
                     (unsigned long long)step_counts.committed,
                     (unsigned long long)step_counts.wasted_verify_rows,
                     ns_to_ms(scratch.draft_ns), ns_to_ms(scratch.verify_ns),
                     ns_to_ms(scratch.rollback_ns), ns_to_ms(scratch.wall_ns),
                     rate_per_ms(step_counts.committed, scratch.wall_ns),
                     safe_div(static_cast<double>(step_counts.verify_rows),
                              static_cast<double>(step_counts.committed)));
        const uint32_t plen = std::min(scratch.max_pos, kMaxK);
        write_positions(out, scratch.proposed_by_pos, scratch.reached_by_pos,
                        scratch.accepted_by_pos, plen);
        std::fprintf(out,
                     ",\"rejection_depth_hist\":[");
        for (uint32_t i = 0; i < kMaxK; ++i) {
            if (i) std::fputc(',', out);
            std::fprintf(out, "%llu", (unsigned long long)scratch.rejection_depth_hist[i]);
        }
        std::fprintf(out,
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
            if (i) std::fputc(',', out);
            write_slot(out, scratch.rec[i]);
        }
        std::fprintf(out, "],\"ok\":%s,\"status\":%d}\n", status == 0 ? "true" : "false", status);
        std::fflush(out);
    }

    void write_aggregate_line(FILE *out, uint64_t engine_steps, const char *event,
                              bool complete, bool include_complete) const {
        std::fprintf(out,
                     "{\"schema\":\"halomesh.spec_telemetry.v1\",\"event\":\"%s\",",
                     event);
        if (include_complete) {
            std::fprintf(out, "\"complete\":%s,", complete ? "true" : "false");
        }
        std::fprintf(out,
                     "\"run\":\"%016llx\",\"rank\":0,\"engine_steps\":%llu,\"steps\":%llu,"
                     "\"decode_steps\":%llu,\"decode_streams\":%llu,\"spec_streams\":%llu,"
                     "\"plain_streams\":%llu,\"failed_streams\":%llu,\"cancelled\":%llu,"
                     "\"failed_steps\":%llu,\"proposed\":%llu,\"reached\":%llu,"
                     "\"accepted\":%llu,\"committed\":%llu,\"verify_rows\":%llu,"
                     "\"wasted\":%llu,\"all_accepted\":%llu,\"rejected\":%llu,"
                     "\"truncated\":%llu,\"plain\":%llu,\"draft_ms\":%.6f,"
                     "\"verify_ms\":%.6f,\"rollback_ms\":%.6f,\"wall_ms\":%.6f,"
                     "\"committed_per_ms\":%.6f,\"device_elapsed_ms\":null,"
                     "\"timing_scope\":\"host_wall_no_added_sync\","
                     "\"expert_traffic\":\"unavailable\","
                     "\"row_proxy\":\"verify_rows_per_committed_tok\","
                     "\"row_proxy_value\":%.6f",
                     (unsigned long long)run_id, (unsigned long long)engine_steps,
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
                     (unsigned long long)total.truncated,                      (unsigned long long)total.plain,
                     ns_to_ms(total.draft_ns), ns_to_ms(total.verify_ns),
                     ns_to_ms(total.rollback_ns), ns_to_ms(total.wall_ns),
                     rate_per_ms(total.committed, total.wall_ns),
                     safe_div(static_cast<double>(total.verify_rows),
                              static_cast<double>(total.committed)));
        const uint32_t plen = std::min(max_proposed_seen, kMaxK);
        write_positions(out, total.proposed_by_pos, total.reached_by_pos,
                        total.accepted_by_pos, plen);
        std::fprintf(out, ",\"rejection_depth_hist\":[");
        for (uint32_t i = 0; i < kMaxK; ++i) {
            if (i) std::fputc(',', out);
            std::fprintf(out, "%llu", (unsigned long long)total.rejection_depth_hist[i]);
        }
        std::fprintf(out,
                     "],\"rejection_depth_overflow\":%llu,"
                     "\"pos_overflow\":{\"proposed\":%llu,\"reached\":%llu,\"accepted\":%llu},"
                     "\"by_S\":{",
                     (unsigned long long)total.rejection_depth_overflow,
                     (unsigned long long)total.pos_overflow_proposed,
                     (unsigned long long)total.pos_overflow_reached,
                     (unsigned long long)total.pos_overflow_accepted);
        bool first = true;
        for (uint32_t s = 1u; s <= kMaxSlots; ++s) {
            if (!by_s[s].steps && !by_s[s].decode_streams) continue;
            if (!first) std::fputc(',', out);
            first = false;
            std::fprintf(out, "\"%u\":", s);
            write_group(out, by_s[s]);
        }
        std::fputs("},\"buckets\":{", out);
        for (uint32_t b = 0; b < kBucketCount; ++b) {
            if (b) std::fputc(',', out);
            static const char *const names[kBucketCount] = {"1", "2", "3-4", "5-8", "9+"};
            std::fprintf(out, "\"%s\":", names[b]);
            write_group(out, buckets[b]);
        }
        std::fputs("},\"slots\":[", out);
        first = true;
        for (uint32_t s = 0; s < kMaxSlots; ++s) {
            const auto &x = slots[s];
            if (!x.steps && !x.cancelled && !x.failed_streams) continue;
            if (!first) std::fputc(',', out);
            first = false;
            std::fprintf(out,
                         "{\"slot\":%u,\"steps\":%llu,\"spec_streams\":%llu,"
                         "\"plain_streams\":%llu,\"proposed\":%llu,\"reached\":%llu,"
                         "\"accepted\":%llu,\"committed\":%llu,\"verify_rows\":%llu,"
                         "\"wasted\":%llu,\"all_accepted\":%llu,\"rejected\":%llu,"
                         "\"truncated\":%llu,\"plain\":%llu,\"cancelled\":%llu,"
                         "\"failed_streams\":%llu}",
                         s, (unsigned long long)x.steps, (unsigned long long)x.spec_streams,
                         (unsigned long long)x.plain_streams, (unsigned long long)x.proposed,
                         (unsigned long long)x.reached, (unsigned long long)x.accepted,
                         (unsigned long long)x.committed, (unsigned long long)x.verify_rows,
                         (unsigned long long)x.wasted_verify_rows,
                         (unsigned long long)x.all_accepted, (unsigned long long)x.rejected,
                         (unsigned long long)x.truncated, (unsigned long long)x.plain,
                         (unsigned long long)x.cancelled, (unsigned long long)x.failed_streams);
        }
        std::fputs("]}\n", out);
        std::fflush(out);
    }

    bool finalize_step(FILE *out, uint64_t engine_steps, int status,
                       uint64_t end_ns_override = 0) {
        if (!enabled_flag || !scratch.active) return false;
        if (scratch.record_count == 0u && status == 0) {
            scratch = StepScratch{};
            return false;
        }
        const uint64_t end_ns = end_ns_override ? end_ns_override : now_ns();
        scratch.wall_ns = delta_ns(scratch.start_ns, end_ns);
        Counts step_counts{};
        step_counts.steps = 1;
        step_counts.decode_steps = scratch.decode_count > 0u ? 1u : 0u;
        step_counts.failed_steps = status == 0 ? 0u : 1u;
        step_counts.draft_ns = scratch.draft_ns;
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
            if (outcome == StreamOutcome::Cancelled) {
                ++step_counts.cancelled;
                if (r.slot < kMaxSlots) ++slots[r.slot].cancelled;
                continue;
            }
            const bool valid_slot = r.slot < kMaxSlots;
            if (outcome == StreamOutcome::Failed) {
                ++step_counts.decode_streams;
                ++step_counts.failed_streams;
                if (valid_slot) {
                    ++slots[r.slot].steps;
                    ++slots[r.slot].failed_streams;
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
            if (valid_slot) {
                auto &sl = slots[r.slot];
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
        }
        if (scratch.max_pos > max_proposed_seen) max_proposed_seen = scratch.max_pos;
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
        if (out) write_step_line(out, engine_steps, status, step_counts);
        scratch = StepScratch{};
        return true;
    }

    bool maybe_emit_periodic(FILE *out, uint64_t engine_steps) {
        if (!enabled_flag || !out || !should_emit_periodic(engine_steps)) return false;
        write_aggregate_line(out, engine_steps, "periodic", true, false);
        return true;
    }

    bool emit_json(FILE *out, uint64_t engine_steps, EmitReason reason) const {
        if (!enabled_flag || !out) return false;
        const bool drain = reason == EmitReason::Drain || reason == EmitReason::Teardown;
        write_aggregate_line(out, engine_steps, drain ? "drain" : "periodic", true, drain);
        return true;
    }

    bool emit_drain(FILE *out, uint64_t engine_steps, bool complete) {
        if (!enabled_flag || !out || drain_emitted) return false;
        write_aggregate_line(out, engine_steps, "drain", complete, true);
        drain_emitted = true;
        return true;
    }
};

class HostPhase {
public:
    HostPhase(SpecTelemetry &telemetry, Phase phase)
        : telemetry_((phase != Phase::None && telemetry.enabled()) ? &telemetry : nullptr),
          phase_(phase) {
        if (telemetry_) start_ns_ = now_ns();
    }
    ~HostPhase() { stop(); }
    HostPhase(const HostPhase &) = delete;
    HostPhase &operator=(const HostPhase &) = delete;

    void stop() {
        if (!telemetry_) return;
        telemetry_->add_phase_ns(phase_, delta_ns(start_ns_, now_ns()));
        telemetry_ = nullptr;
    }

private:
    SpecTelemetry *telemetry_ = nullptr;
    Phase phase_ = Phase::None;
    uint64_t start_ns_ = 0;
};

} // namespace hmrt::spec_telem

#endif
