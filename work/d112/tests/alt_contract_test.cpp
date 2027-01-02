// D112 v1-compatible split-summary alternative contract test.
//
// Covers:
//   1. ordinary long_mixed runs (32..8192 steps) fit <=4096 bytes and keep
//      summary_written / detail accounting exact;
//   2. the bounded fallback trims only fractional trailing zeros (same JSON
//      numeric value) and is selected only when the full/compact forms exceed
//      the framing bound;
//   3. white-box counter-scale sweep: all emitted pieces fit, representable
//      summaries are value-complete, unrepresentable summaries fail explicitly
//      (summary_missing++, summary_written:false, drain false, no oversized
//      frame) while details+terminator still account exactly;
//   4. saturated counters fail explicitly and dump a validator-checkable stream.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cmath>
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
#include <vector>
#define private public
#include "spec_telemetry.hpp"
#undef private
using namespace hmrt::spec_telem;

static int g_checks = 0;
static int g_failures = 0;
static const char *g_outdir = "out";

#define CHECK(expr)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(expr)) {                                                           \
            std::printf("FAIL %d: %s\n", __LINE__, #expr);                       \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

static bool has(const std::string &s, const std::string &needle) {
    return s.find(needle) != std::string::npos;
}

static std::vector<std::string> split_lines(const std::string &in) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < in.size()) {
        const size_t end = in.find('\n', pos);
        if (end == std::string::npos) {
            out.push_back(in.substr(pos));
            break;
        }
        out.push_back(in.substr(pos, end - pos + 1u));
        pos = end + 1u;
    }
    return out;
}

static std::string read_tmp(FILE *fp) {
    if (!fp) return {};
    std::fflush(fp);
    std::fseek(fp, 0, SEEK_END);
    const long n = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::string s(size_t(n > 0 ? n : 0), '\0');
    if (n > 0) {
        const size_t got = std::fread(s.data(), 1, size_t(n), fp);
        s.resize(got);
    }
    return s;
}

static void check_frames(const std::vector<std::string> &lines, const char *where) {
    for (const auto &l : lines) {
        if (l.empty() || l.front() != '{' || l.back() != '\n' ||
            l.find('\n') != l.size() - 1u || l.size() > kMaxSplitSummaryBytes ||
            has(l, "nan") || has(l, "inf")) {
            std::printf("  bad frame in %s: bytes=%zu\n", where, l.size());
        }
        CHECK(!l.empty() && l.front() == '{' && l.back() == '\n');
        CHECK(l.find('\n') == l.size() - 1u);
        CHECK(l.size() <= kMaxSplitSummaryBytes);
        CHECK(!has(l, "nan") && !has(l, "inf"));
    }
}

struct StreamParts {
    std::vector<std::string> lines;
    int summaries = 0;
    int details = 0;
    int ends = 0;
    std::string summary;
    std::string end;
};

static StreamParts split_stream(const std::string &raw) {
    StreamParts p;
    p.lines = split_lines(raw);
    for (const auto &l : p.lines) {
        if (has(l, "\"event\":\"aggregate_detail\"")) {
            ++p.details;
        } else if (has(l, "\"event\":\"aggregate_end\"")) {
            ++p.ends;
            p.end = l;
        } else if (has(l, "\"event\":\"drain\"") || has(l, "\"event\":\"periodic\"")) {
            ++p.summaries;
            p.summary = l;
        }
    }
    return p;
}

static void build_long_mixed(SpecTelemetry &t, unsigned steps) {
    uint32_t y[9] = {11, 12, 13, 14, 15, 16, 17, 18, 19};
    uint64_t tick = 0;
    for (unsigned j = 0; j < steps; ++j) {
        const unsigned streams = 1 + (j / 4) % 16;
        const unsigned k = 8;
        t.begin_step_at(tick + 1);
        t.begin_plan(streams * (k + 1));
        for (unsigned s = 0; s < streams; ++s) {
            const uint64_t gen = uint64_t(1 + j / 32);
            CHECK(t.add_stream(s, k, k + 1, true, DraftSource::DSpine2, gen));
            const unsigned n = 1 + (s + 7 * j) % (k + 1);
            uint32_t out[9];
            std::memcpy(out, y, sizeof(y));
            out[n - 1] = 31;
            const auto obs =
                observe_verify_decision(y, k, out, n, k + 1, UINT32_MAX, 0, nullptr);
            TokenDelivery delivered{n, 0, 0, 0};
            CHECK(t.complete_stream(s, obs, false, gen, &delivered));
        }
        t.add_phase_ns(Phase::Draft, 11000000);
        t.add_phase_ns(Phase::Proposal, 5000000);
        t.add_phase_ns(Phase::Verify, 60050000);
        t.add_phase_ns(Phase::Rollback, 5000000);
        t.exclude_phase_ns(Phase::Verify, 50000);
        tick += 100000000;
        CHECK(t.finalize_step(nullptr, j + 1, 0, tick));
    }
}

static void write_file(const std::string &path, const std::string &raw) {
    FILE *f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    if (f) {
        CHECK(std::fwrite(raw.data(), 1, raw.size(), f) == raw.size());
        CHECK(std::fclose(f) == 0);
    }
}

static void test_long_mixed() {
    for (unsigned steps : {32u, 128u, 512u, 2048u, 8192u}) {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD1120000ULL + steps));
        build_long_mixed(t, steps);
        FILE *fp = std::tmpfile();
        CHECK(fp != nullptr);
        const bool ok = t.emit_drain(fp, steps, true);
        const std::string raw = read_tmp(fp);
        std::fclose(fp);
        CHECK(ok);
        const StreamParts p = split_stream(raw);
        char where[64];
        std::snprintf(where, sizeof(where), "long_mixed_%u", steps);
        check_frames(p.lines, where);
        CHECK(p.summaries == 1 && p.details >= 1 && p.ends == 1);
        CHECK(p.end.find("\"summary_written\":true") != std::string::npos);
        const SplitCensus sc = t.split_census();
        CHECK(sc.aggregates == 1u && sc.summary_missing == 0u);
        CHECK(sc.end_written == 1u && sc.end_missing == 0u);
        // Each detail is accounted and indexed strictly increasing from 0.
        unsigned prev = 0;
        bool have_prev = false;
        for (const auto &l : p.lines) {
            if (!has(l, "\"event\":\"aggregate_detail\"")) continue;
            CHECK(has(l, "\"kind\":\"by_S\"") || has(l, "\"kind\":\"slot\"") ||
                  has(l, "\"kind\":\"generation\""));
            const size_t at = l.find("\"detail_index\":");
            CHECK(at != std::string::npos);
            const unsigned idx = at == std::string::npos
                                     ? 0u
                                     : unsigned(std::strtoul(l.c_str() + at + 15, nullptr, 10));
            if (have_prev) CHECK(idx > prev);
            prev = idx;
            have_prev = true;
        }
        if (steps == 32u || steps == 128u || steps == 512u) {
            // Compact form still carries the fixed %.6f representation.
            CHECK(has(p.summary, ".000000"));
        } else {
            // Fallback form: compact aliases plus trimmed fractional zeros.
            CHECK(has(p.summary, "\"delivery\":{\"a\":"));
            CHECK(!has(p.summary, "\"callback_ms\":"));
            const std::string draft =
                steps == 2048u ? "\"draft_ms\":32768," : "\"draft_ms\":131072,";
            CHECK(has(p.summary, draft));
            CHECK(!has(p.summary, steps == 2048u ? "\"draft_ms\":32768.000000,"
                                                 : "\"draft_ms\":131072.000000,"));
            CHECK(has(p.summary, "\"buckets\":{\"1\":{\"steps\":"));
            CHECK(has(p.summary, "\"9+\":{\"steps\":"));
            if (g_outdir) {
                char path[256];
                std::snprintf(path, sizeof(path), "%s/alt_lm_%u.jsonl", g_outdir, steps);
                write_file(path, raw);
            }
        }
        t.stop_output();
    }
}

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
static void inject_scale(SpecState &st, uint64_t v, uint64_t wall, bool inject_sink) {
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
        st.slot_unverified[s].streams = v;
        st.slot_unverified[s].planned_proposed = v;
        st.slot_unverified[s].planned_verify_rows = v;
        st.slot_unverified[s].partial_streams = v;
        st.slot_unverified[s].partial_unreached = v;
        st.slot_delivery[s].accepted = st.slot_delivery[s].refused = v;
        st.slot_delivery[s].suppressed = st.slot_delivery[s].unattempted = v;
        st.slot_delivery[s].streams = st.slot_delivery[s].incomplete_streams = v;
    }
    for (uint32_t i = 0; i < kMaxSlotGens; ++i) {
        set_slot(st.slot_gens[i], v);
        st.slot_gens[i].slot = i % kMaxSlots;
        st.slot_gens[i].alloc_gen = v;
        st.gen_unverified[i].streams = v;
        st.gen_unverified[i].planned_proposed = v;
        st.gen_unverified[i].planned_verify_rows = v;
        st.gen_unverified[i].partial_streams = v;
        st.gen_unverified[i].partial_unreached = v;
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
    if (inject_sink) {
        st.sink.records_attempted = st.sink.records_written = v;
        st.sink.frames_dropped = st.sink.write_failures = v;
        st.sink.bytes_attempted = st.sink.bytes_written = st.sink.bytes_dropped = v;
        st.sink.partial_messages = v;
    }
}

static void test_scale_sweep_and_saturated() {
    int largest_fit[2] = {0, 0};
    int first_fail[2] = {0, 0};
    for (int digits = 1; digits <= 19; ++digits) {
        uint64_t v = 1;
        for (int i = 0; i < digits; ++i) v *= 10u;
        v -= 1u;
        for (int variant = 0; variant < 2; ++variant) {
            SpecTelemetry t;
            CHECK(t.configure(true, 0xD1121000ULL + uint64_t(digits * 2 + variant)));
            inject_scale(*t.state_, v, variant == 0 ? v : 1u, true);
            const SplitCensus before = t.split_census();
            FILE *fp = std::tmpfile();
            CHECK(fp != nullptr);
            const bool ok = t.emit_drain(fp, v, true);
            const std::string raw = read_tmp(fp);
            std::fclose(fp);
            const StreamParts p = split_stream(raw);
            char where[64];
            std::snprintf(where, sizeof(where), "scale_d%02d_v%d", digits, variant);
            check_frames(p.lines, where);
            const SplitCensus after = t.split_census();
            CHECK(after.aggregates == before.aggregates + 1u);
            CHECK(p.ends == 1);
            CHECK(has(p.end, "\"summary_written\":true") == (p.summaries == 1));
            if (p.summaries == 1) {
                CHECK(ok);
                CHECK(after.summary_missing == before.summary_missing);
                CHECK(first_fail[variant] == 0);
                CHECK(p.details > 0);
                if (digits > largest_fit[variant]) largest_fit[variant] = digits;
            } else {
                CHECK(!ok);
                CHECK(p.summary.empty());
                CHECK(after.summary_missing == before.summary_missing + 1u);
                if (!first_fail[variant]) first_fail[variant] = digits;
            }
            t.stop_output();
        }
    }
    std::printf("alt scale sweep: largest fit digits=%d/%d first explicit failure=%d/%d\n",
                largest_fit[0], largest_fit[1], first_fail[0], first_fail[1]);
    CHECK(largest_fit[0] >= 1 && largest_fit[1] >= 1);
    CHECK(first_fail[0] == largest_fit[0] + 1);
    CHECK(first_fail[1] == largest_fit[1] + 1);

    const uint64_t M = std::numeric_limits<uint64_t>::max();
    SpecTelemetry t;
    CHECK(t.configure(true, 0xD112FFFFULL));
    inject_scale(*t.state_, M, 1u, false);
    const SplitCensus before = t.split_census();
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    const bool ok = t.emit_drain(fp, M, true);
    const std::string raw = read_tmp(fp);
    std::fclose(fp);
    const StreamParts p = split_stream(raw);
    check_frames(p.lines, "saturated");
    const SplitCensus after = t.split_census();
    CHECK(!ok);
    CHECK(p.summaries == 0);
    CHECK(p.summary.empty());
    CHECK(p.details > 0 && p.ends == 1);
    CHECK(has(p.end, "\"summary_written\":false"));
    CHECK(after.aggregates == before.aggregates + 1u);
    CHECK(after.summary_missing == before.summary_missing + 1u);
    const OutputHealth h = t.output_health();
    CHECK(h.loss_consistent());
    CHECK(h.records_written + h.dropped_records() == h.records_attempted);
    // Detail/terminator frames stay far below the bound even saturated.
    size_t max_detail = 0;
    for (const auto &l : p.lines) {
        if (has(l, "\"event\":\"aggregate_detail\""))
            max_detail = std::max(max_detail, l.size());
    }
    std::printf("alt saturated: details=%d max_detail=%zu end=%zu bound=%zu\n",
                p.details, max_detail, p.end.size(), kMaxSplitSummaryBytes);
    CHECK(max_detail * 2u <= kMaxSplitSummaryBytes);
    CHECK(p.end.size() * 2u <= kMaxSplitSummaryBytes);
    if (g_outdir) {
        char path[256];
        std::snprintf(path, sizeof(path), "%s/alt_failure_saturated.jsonl", g_outdir);
        write_file(path, raw);
    }
    t.stop_output();
}

static void test_fixed6_trim_exact() {
    const double values[] = {0.0, -0.0, 1.0, 30.0, 30.4, 102.4, 0.000001,
                             0.424951, 204799.997952, ns_to_ms(UINT64_MAX),
                             1e12, 123456789.123456};
    for (double v : values) {
        LineBuffer fixed, trimmed;
        fixed.clear();
        trimmed.clear();
        append_fixed6(fixed, v, false);
        append_fixed6(trimmed, v, true);
        CHECK(!fixed.overflow && !trimmed.overflow);
        CHECK(fixed.size >= trimmed.size);
        CHECK(trimmed.size > 0);
        const std::string fs(fixed.data, fixed.size);
        const std::string ts(trimmed.data, trimmed.size);
        const double a = std::strtod(fs.c_str(), nullptr);
        const double b = std::strtod(ts.c_str(), nullptr);
        CHECK(a == b);
        if (has(ts, ".")) CHECK(ts.back() != '0' && ts.back() != '.');
    }
}

int main(int argc, char **argv) {
    if (argc > 1) g_outdir = argv[1];
    CHECK(kMaxSplitSummaryBytes == 4096u);
    test_fixed6_trim_exact();
    test_long_mixed();
    test_scale_sweep_and_saturated();
    std::printf("alt_contract_checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
