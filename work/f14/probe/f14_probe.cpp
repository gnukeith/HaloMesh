// F14 measurement probe (white-box). Not a pass/fail test: it prints the byte
// composition of every split-aggregate frame for a real long-run scenario, for a
// per-field-maximum state, and - per counter scale - how far each candidate
// correction carries the summary before the bound is reached.
// #define private public only widens access for measurement; no source changes.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
#include <cstdarg>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dirent.h>
#include <fcntl.h>
#include <limits>
#include <memory>
#include <new>
#include <string>
#include <sys/socket.h>
#include <sys/stat.h>
#include <sys/un.h>
#include <time.h>
#include <unistd.h>
#define private public
#include "spec_telemetry.hpp"
#undef private

using namespace hmrt::spec_telem;

static const uint64_t M = std::numeric_limits<uint64_t>::max();
// Local copy so the probe compiles against the F13 header too.
static const char *const kNames[kBucketCount] = {"1", "2", "3-4", "5-8", "9+"};

static void set_counts(Counts &c, uint64_t v, uint64_t wall) {
    c.steps = c.decode_steps = c.decode_streams = c.spec_streams = c.plain_streams = v;
    c.proposed = c.reached = c.accepted = c.committed = c.verify_rows = v;
    c.wasted_verify_rows = c.all_accepted = c.rejected = c.truncated = c.plain = c.cancelled = v;
    c.failed_streams = c.failed_steps = v;
    c.draft_ns = c.proposal_ns = c.verify_ns = c.rollback_ns = v;
    c.wall_ns = wall;
}
static void set_slot(SlotStats &x, uint64_t v) {
    x.steps = x.spec_streams = x.plain_streams = x.proposed = x.reached = x.accepted = v;
    x.committed = x.verify_rows = x.wasted_verify_rows = x.all_accepted = x.rejected = v;
    x.truncated = x.plain = x.cancelled = x.failed_streams = v;
}

// Same injection as the regression test: every counter at one scale, with the
// denominators that widen the printed derived ratios set to 1.
static void inject(SpecState &st, uint64_t v, uint64_t wall) {
    set_counts(st.total, v, wall);
    for (uint32_t i = 0; i < kMaxK; ++i) {
        st.total.proposed_by_pos[i] = st.total.reached_by_pos[i] = v;
        st.total.accepted_by_pos[i] = v;
        st.total.rejection_depth_hist[i] = v;
    }
    st.total.reached_by_pos[0] = 1u;
    st.total.pos_overflow_proposed = st.total.pos_overflow_reached = v;
    st.total.pos_overflow_accepted = v;
    st.total.rejection_depth_overflow = v;
    for (uint32_t b = 0; b < kBucketCount; ++b) set_counts(st.buckets[b], v, wall);
    for (uint32_t s = 0; s <= kMaxSlots; ++s) set_counts(st.by_s[s], v, wall);
    for (uint32_t s = 0; s < kMaxSlots; ++s) {
        set_slot(st.slots[s], v);
        st.slot_unverified[s].streams = st.slot_unverified[s].planned_proposed = v;
        st.slot_unverified[s].planned_verify_rows = v;
        st.slot_unverified[s].partial_streams = st.slot_unverified[s].partial_unreached = v;
        st.slot_delivery[s].accepted = st.slot_delivery[s].refused = v;
        st.slot_delivery[s].suppressed = st.slot_delivery[s].unattempted = v;
        st.slot_delivery[s].streams = st.slot_delivery[s].incomplete_streams = v;
    }
    for (uint32_t i = 0; i < kMaxSlotGens; ++i) {
        set_slot(st.slot_gens[i], v);
        st.slot_gens[i].slot = i % kMaxSlots;
        st.slot_gens[i].alloc_gen = v;
        st.gen_unverified[i].streams = st.gen_unverified[i].planned_proposed = v;
        st.gen_unverified[i].planned_verify_rows = v;
        st.gen_unverified[i].partial_streams = st.gen_unverified[i].partial_unreached = v;
        st.gen_delivery[i].accepted = st.gen_delivery[i].refused = v;
        st.gen_delivery[i].suppressed = st.gen_delivery[i].unattempted = v;
        st.gen_delivery[i].streams = st.gen_delivery[i].incomplete_streams = v;
    }
    st.slot_gen_count = 2u;
    st.max_proposed_seen = kMaxK;
    st.slot_gen_overflow = v;
    st.invalid.slot_streams = st.invalid.slot_planned_proposed = v;
    st.invalid.slot_planned_verify_rows = st.invalid.capacity_streams = v;
    st.invalid.capacity_planned_proposed = st.invalid.capacity_planned_verify_rows = v;
    st.invalid.capacity_cancels = st.invalid.unmatched_completions = st.invalid.clamps = v;
    st.unverified.failed_streams = st.unverified.failed_planned_proposed = v;
    st.unverified.failed_planned_verify_rows = st.unverified.cancelled_streams = v;
    st.unverified.cancelled_planned_proposed = st.unverified.cancelled_planned_verify_rows = v;
    st.unverified.cancelled_planned_unknown = st.unverified.partial_streams = v;
    st.unverified.partial_unreached = v;
    st.split.aggregates = st.split.summary_missing = v;
    st.split.end_written = st.split.end_missing = v;
    st.delivery.accepted = st.delivery.refused = st.delivery.suppressed = v;
    st.delivery.unattempted = st.delivery.streams = st.delivery.incomplete_streams = v;
    st.callback_ns = v;
    st.sink.records_attempted = st.sink.records_written = v;
    st.sink.frames_dropped = st.sink.write_failures = v;
    st.sink.bytes_attempted = st.sink.bytes_written = st.sink.bytes_dropped = v;
    st.sink.partial_messages = v;
}

// Lower bound for ANY exact bucket encoding that keeps the values in the
// summary: one array per bucket, no field names at all.
static void write_group_array(LineBuffer &out, const Counts &c) {
    out.printf("[%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu,%llu",
               (unsigned long long)c.steps, (unsigned long long)c.decode_streams,
               (unsigned long long)c.spec_streams, (unsigned long long)c.plain_streams,
               (unsigned long long)c.failed_streams, (unsigned long long)c.failed_steps,
               (unsigned long long)c.proposed, (unsigned long long)c.reached,
               (unsigned long long)c.accepted, (unsigned long long)c.committed,
               (unsigned long long)c.verify_rows, (unsigned long long)c.wasted_verify_rows,
               (unsigned long long)c.all_accepted, (unsigned long long)c.rejected,
               (unsigned long long)c.truncated, (unsigned long long)c.plain,
               (unsigned long long)c.cancelled);
    out.printf(",%.6f,%.6f,%.6f,%.6f,%.6f,%.6f]", ns_to_ms(c.draft_ns), ns_to_ms(c.proposal_ns),
               ns_to_ms(c.verify_ns), ns_to_ms(c.rollback_ns), ns_to_ms(c.wall_ns),
               rate_per_ms(c.committed, c.wall_ns));
}

static void write_buckets_array(LineBuffer &out, const SpecState &st) {
    out.puts(",\"buckets\":{");
    for (uint32_t b = 0; b < kBucketCount; ++b) {
        if (b) out.put(',');
        out.printf("\"%s\":", kNames[b]);
        write_group_array(out, st.buckets[b]);
    }
    out.put('}');
}

struct Sizes {
    size_t base_full = 0, base_compact = 0, buckets_inline = 0, buckets_array = 0, tail = 0;
    size_t summary_full = 0, summary_compact = 0, summary_array = 0, summary_deferred = 0;
    size_t bys_detail = 0, slot_detail = 0, gen_detail = 0, end_frame = 0;
};

static Sizes measure(SpecState &st, uint64_t engine_steps) {
    Sizes s;
    LineBuffer b;
    b.ensure();
    b.clear();
    st.write_aggregate_base(b, 1, engine_steps, "drain", true, true, -1, 0u, true, false);
    s.base_full = b.size;
    b.clear();
    st.write_aggregate_base(b, 1, engine_steps, "drain", true, true, -1, 0u, true, true);
    s.base_compact = b.size;
    b.clear();
    st.write_buckets(b);
    s.buckets_inline = b.size;
    b.clear();
    write_buckets_array(b, st);
    s.buckets_array = b.size;
    b.clear();
    b.puts(",\"slots\":[],\"generations\":[]}\n");
    s.tail = b.size;
    b.clear();
    st.write_aggregate_base(b, 1, engine_steps, "drain", true, true, -1, 0u, true, false);
    b.puts(",\"by_S\":{}");
    st.write_buckets(b);
    b.puts(",\"slots\":[],\"generations\":[]}\n");
    s.summary_full = b.size;
    b.clear();
    st.write_aggregate_base(b, 1, engine_steps, "drain", true, true, -1, 0u, true, true);
    b.puts(",\"by_S\":{}");
    st.write_buckets(b);
    b.puts(",\"slots\":[],\"generations\":[]}\n");
    s.summary_compact = b.size;
    b.clear();
    st.write_aggregate_base(b, 1, engine_steps, "drain", true, true, -1, 0u, true, true);
    b.puts(",\"by_S\":{}");
    write_buckets_array(b, st);
    b.puts(",\"slots\":[],\"generations\":[]}\n");
    s.summary_array = b.size;
    b.clear();
    st.write_aggregate_base(b, 1, engine_steps, "drain", true, true, -1, 0u, true, true);
    b.puts(",\"by_S\":{},\"buckets\":{}");
    b.puts(",\"slots\":[],\"generations\":[]}\n");
    s.summary_deferred = b.size;
    b.clear();
    st.write_by_s_detail(b, 1, 0u, 1u, 1u);
    s.bys_detail = b.size;
    b.clear();
    st.write_slot_detail(b, 1, 0u, 1u, 0u);
    s.slot_detail = b.size;
    b.clear();
    st.write_gen_detail(b, 1, 0u, 1u, 0u);
    s.gen_detail = b.size;
    b.clear();
    st.write_aggregate_end(b, 1, 1u, 1u, 0u, true);
    s.end_frame = b.size;
    return s;
}

static void report(const char *tag, const Sizes &s) {
    std::printf("%-22s base_full=%zu base_compact=%zu buckets_inline=%zu buckets_array=%zu | "
                "summary_full=%zu compact=%zu array=%zu deferred=%zu | bys=%zu slot=%zu gen=%zu "
                "end=%zu\n",
                tag, s.base_full, s.base_compact, s.buckets_inline, s.buckets_array,
                s.summary_full, s.summary_compact, s.summary_array, s.summary_deferred,
                s.bys_detail, s.slot_detail, s.gen_detail, s.end_frame);
}

static void run_long_mixed(unsigned steps) {
    SpecTelemetry t;
    if (!t.configure(true, 17171717u)) return;
    uint32_t y[9] = {11, 12, 13, 14, 15, 16, 17, 18, 19};
    uint64_t tick = 0;
    for (unsigned j = 0; j < steps; ++j) {
        const unsigned streams = 1 + (j / 4) % 16;
        const unsigned k = 8;
        t.begin_step_at(tick + 1);
        t.begin_plan(streams * (k + 1));
        for (unsigned s = 0; s < streams; s++) {
            auto gen = uint64_t(1 + j / 32);
            t.add_stream(s, k, k + 1, true, DraftSource::DSpine2, gen);
            auto n = 1 + (s + 7 * j) % (k + 1);
            uint32_t out[9];
            std::memcpy(out, y, sizeof(y));
            out[n - 1] = 31;
            auto obs = observe_verify_decision(y, k, out, n, k + 1, UINT32_MAX, 0, nullptr);
            TokenDelivery delivered{n, 0, 0, 0};
            t.complete_stream(s, obs, false, gen, &delivered);
        }
        t.add_phase_ns(Phase::Draft, 11000000);
        t.add_phase_ns(Phase::Proposal, 5000000);
        t.add_phase_ns(Phase::Verify, 60050000);
        t.add_phase_ns(Phase::Rollback, 5000000);
        t.exclude_phase_ns(Phase::Verify, 50000);
        tick += 100000000;
        t.finalize_step(nullptr, j + 1, 0, tick);
    }
    char tag[64];
    std::snprintf(tag, sizeof(tag), "long_mixed steps=%u", steps);
    report(tag, measure(*t.state_, steps));
}

int main() {
    run_long_mixed(512);
    run_long_mixed(2048);
    run_long_mixed(8192);
    std::printf("bound=%zu record_cap=%zu inline_cap=%zu\n", kMaxSplitSummaryBytes,
                kMaxRecordBytes, kInlineAggregateBytes);
    std::printf("--- counter-scale sweep (variant: wall_ns=1, widest committed_per_ms)\n");
    std::printf("digits base_compact buckets_inline buckets_array summary_compact summary_array "
                "summary_deferred fits_compact fits_array fits_deferred\n");
    // 10^20-1 does not fit in uint64, so the sweep stops at 19 digits.
    for (int digits = 1; digits <= 19; ++digits) {
        uint64_t v = 1;
        for (int i = 0; i < digits; ++i) v *= 10u;
        v -= 1u;
        SpecTelemetry t;
        if (!t.configure(true, 0xF14F0000ULL + uint64_t(digits))) return 2;
        inject(*t.state_, v, 1u);
        const Sizes s = measure(*t.state_, v);
        const size_t bound = kMaxSplitSummaryBytes;
        std::printf("%2d %6zu %6zu %6zu %6zu %6zu %6zu %d %d %d\n", digits, s.base_compact,
                    s.buckets_inline, s.buckets_array, s.summary_compact, s.summary_array,
                    s.summary_deferred, int(s.summary_compact <= bound),
                    int(s.summary_array <= bound), int(s.summary_deferred <= bound));
    }
    return 0;
}