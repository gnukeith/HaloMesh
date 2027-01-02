// F14 split-framing regression.
//
// Contract under test:
//   1. every split-aggregate piece fits kMaxSplitSummaryBytes (no oversized frame);
//   2. the summary forms stay ordered and value-complete - full names, then
//      compact delivery aliases, then compact aliases with the bucket groups
//      deferred into ordered, accounted detail frames;
//   3. deferred bucket groups carry exactly the values the inline object carried;
//   4. data that cannot be represented inside the bound fails explicitly
//      (no summary frame, summary_missing, summary_written:false, drain not ok).
//
// White-box state injection (#define private public) is used only to build
// counter scales that no real run reaches inside this test budget.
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
#include <vector>
#define private public
#include "spec_telemetry.hpp"
#undef private

using namespace hmrt::spec_telem;

static int g_checks = 0;
static int g_failures = 0;
static const char *g_dump = nullptr; // optional argv[1]: dump the tier-3 frames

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

static std::string read_all(FILE *fp) {
    if (!fp) return {};
    if (std::fflush(fp) != 0) return {};
    if (std::fseek(fp, 0, SEEK_END) != 0) return {};
    const long n = std::ftell(fp);
    if (n < 0) return {};
    if (std::fseek(fp, 0, SEEK_SET) != 0) return {};
    std::string s(size_t(n), '\0');
    const size_t got = n > 0 ? std::fread(s.data(), 1, size_t(n), fp) : 0;
    s.resize(got);
    return s;
}

// Exact unsigned field: parsed with strtoull so 20-digit counters stay exact.
static bool field_u64(const std::string &s, const char *key, uint64_t &out, size_t from = 0) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t p = s.find(pat, from);
    if (p == std::string::npos) return false;
    const char *b = s.c_str() + p + pat.size();
    if (*b < '0' || *b > '9') return false;
    char *end = nullptr;
    const unsigned long long v = std::strtoull(b, &end, 10);
    if (end == b) return false;
    out = uint64_t(v);
    return true;
}
static bool field_num(const std::string &s, const char *key, double &out, size_t from = 0) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t p = s.find(pat, from);
    if (p == std::string::npos) return false;
    const char *b = s.c_str() + p + pat.size();
    char *end = nullptr;
    const double v = std::strtod(b, &end);
    if (end == b) return false;
    out = v;
    return true;
}
static bool field_str(const std::string &s, const char *key, std::string &out) {
    const std::string pat = std::string("\"") + key + "\":\"";
    const size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    const size_t b = p + pat.size();
    const size_t e = s.find('"', b);
    if (e == std::string::npos) return false;
    out = s.substr(b, e - b);
    return true;
}

static bool close_enough(double got, double want) {
    const double scale = std::fabs(want) > 1.0 ? std::fabs(want) : 1.0;
    return std::fabs(got - want) <= 1e-6 * scale;
}

struct GroupField {
    const char *json;
    const char *kind; // "i" integer, "d" derived double
};
static const GroupField kGroupFields[] = {
    {"steps", "i"},         {"decode_streams", "i"}, {"spec_streams", "i"},
    {"plain_streams", "i"}, {"failed_streams", "i"}, {"failed_steps", "i"},
    {"proposed", "i"},      {"reached", "i"},        {"accepted", "i"},
    {"committed", "i"},     {"verify_rows", "i"},    {"wasted", "i"},
    {"all_accepted", "i"},  {"rejected", "i"},       {"truncated", "i"},
    {"plain", "i"},         {"cancelled", "i"},      {"draft_ms", "d"},
    {"draft_gen_ms", "d"},  {"verify_ms", "d"},      {"rollback_ms", "d"},
    {"wall_ms", "d"},       {"committed_per_ms", "d"},
};

static uint64_t group_int(const Counts &c, const char *json) {
    const std::string k(json);
    if (k == "steps") return c.steps;
    if (k == "decode_streams") return c.decode_streams;
    if (k == "spec_streams") return c.spec_streams;
    if (k == "plain_streams") return c.plain_streams;
    if (k == "failed_streams") return c.failed_streams;
    if (k == "failed_steps") return c.failed_steps;
    if (k == "proposed") return c.proposed;
    if (k == "reached") return c.reached;
    if (k == "accepted") return c.accepted;
    if (k == "committed") return c.committed;
    if (k == "verify_rows") return c.verify_rows;
    if (k == "wasted") return c.wasted_verify_rows;
    if (k == "all_accepted") return c.all_accepted;
    if (k == "rejected") return c.rejected;
    if (k == "truncated") return c.truncated;
    if (k == "plain") return c.plain;
    if (k == "cancelled") return c.cancelled;
    return 0;
}

// Independent expectation for the six derived values (not the writer's helpers).
static double group_double(const Counts &c, const char *json) {
    const std::string k(json);
    if (k == "draft_ms") return double(c.draft_ns) / 1000000.0;
    if (k == "draft_gen_ms") return double(c.proposal_ns) / 1000000.0;
    if (k == "verify_ms") return double(c.verify_ns) / 1000000.0;
    if (k == "rollback_ms") return double(c.rollback_ns) / 1000000.0;
    if (k == "wall_ms") return double(c.wall_ns) / 1000000.0;
    if (k == "committed_per_ms") {
        if (!c.wall_ns) return 0.0;
        const double ms = double(c.wall_ns) / 1000000.0;
        const double v = double(c.committed) / ms;
        return std::isfinite(v) ? v : 0.0;
    }
    return 0.0;
}

static void check_group_object(const std::string &obj, const Counts &want, const char *where) {
    for (const GroupField &f : kGroupFields) {
        if (f.kind[0] == 'i') {
            uint64_t got = 0;
            const bool ok = field_u64(obj, f.json, got);
            CHECK(ok);
            if (!ok) {
                std::printf("  missing int field %s in %s\n", f.json, where);
                continue;
            }
            const uint64_t exp = group_int(want, f.json);
            if (got != exp)
                std::printf("  %s.%s got=%llu want=%llu\n", where, f.json,
                            (unsigned long long)got, (unsigned long long)exp);
            CHECK(got == exp);
        } else {
            double got = 0.0;
            const bool ok = field_num(obj, f.json, got);
            CHECK(ok);
            if (!ok) {
                std::printf("  missing double field %s in %s\n", f.json, where);
                continue;
            }
            const double exp = group_double(want, f.json);
            if (!close_enough(got, exp))
                std::printf("  %s.%s got=%.6f want=%.6f\n", where, f.json, got, exp);
            CHECK(close_enough(got, exp));
        }
    }
}

// The inline bucket object of one key inside a summary that carries buckets.
static bool inline_bucket(const std::string &summary, const char *key, std::string &out) {
    const size_t b0 = summary.find("\"buckets\":{");
    if (b0 == std::string::npos) return false;
    const std::string pat = std::string("\"") + key + "\":{";
    const size_t p = summary.find(pat, b0);
    if (p == std::string::npos) return false;
    const size_t open = p + pat.size() - 1u;
    const size_t close = summary.find('}', open);
    if (close == std::string::npos) return false;
    out = summary.substr(open, close - open + 1u);
    return true;
}

struct Run {
    bool ok = false;
    std::vector<std::string> lines;
    std::string summary;
    std::string end;
    std::vector<std::string> details;
    uint64_t detail_chunks = 0;
    bool summary_written = false;
    bool end_present = false;
    size_t max_len = 0;
    uint32_t bucket_details = 0;
};

static Run drain(SpecTelemetry &t, uint64_t steps) {
    Run r;
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    if (!fp) return r;
    r.ok = t.emit_drain(fp, steps, true);
    const std::string raw = read_all(fp);
    std::fclose(fp);
    r.lines = split_lines(raw);
    for (const auto &l : r.lines) {
        r.max_len = std::max(r.max_len, l.size());
        if (has(l, "\"event\":\"aggregate_detail\"")) {
            r.details.push_back(l);
            if (has(l, "\"kind\":\"bucket\"")) ++r.bucket_details;
        } else if (has(l, "\"event\":\"aggregate_end\"")) {
            r.end = l;
            r.end_present = true;
        } else if (has(l, "\"event\":\"drain\"") || has(l, "\"event\":\"periodic\"")) {
            r.summary = l;
        }
    }
    if (!r.summary.empty()) CHECK(field_u64(r.summary, "detail_chunks", r.detail_chunks));
    if (r.end_present) r.summary_written = has(r.end, "\"summary_written\":true");
    return r;
}

// Invariants every split aggregate must satisfy, whatever form it took.
static void check_split_invariants(const Run &r, const char *where) {
    for (const auto &l : r.lines) {
        CHECK(!l.empty() && l.front() == '{' && l.back() == '\n');
        CHECK(l.find('\n') == l.size() - 1u);
        CHECK(l.size() <= kMaxSplitSummaryBytes);
        CHECK(l.find("nan") == std::string::npos);
        CHECK(l.find("inf") == std::string::npos);
    }
    if (r.max_len > kMaxSplitSummaryBytes)
        std::printf("  %s oversized frame: %zu bytes\n", where, r.max_len);
    if (!r.end_present) return;
    uint64_t chunks = 0, sent = 0, dropped = 0;
    CHECK(field_u64(r.end, "detail_chunks", chunks));
    CHECK(field_u64(r.end, "detail_sent", sent));
    CHECK(field_u64(r.end, "detail_dropped", dropped));
    CHECK(sent + dropped == chunks);
    CHECK(sent == r.details.size());
    CHECK(r.summary_written == !r.summary.empty());
    if (!r.summary.empty()) CHECK(chunks == r.detail_chunks);
    uint64_t prev = 0;
    bool have_prev = false;
    for (const auto &d : r.details) {
        uint64_t idx = 0, total = 0;
        CHECK(field_u64(d, "detail_index", idx));
        CHECK(field_u64(d, "detail_total", total));
        CHECK(total == chunks);
        CHECK(idx < total);
        if (have_prev) CHECK(idx > prev);
        prev = idx;
        have_prev = true;
        std::string kind;
        CHECK(field_str(d, "kind", kind));
        CHECK(kind == "by_S" || kind == "slot" || kind == "generation" || kind == "bucket");
    }
}

static void check_summary_totals(const std::string &summary, const SpecTelemetry &t) {
    const TotalStats &s = t.total_stats();
    struct Row {
        const char *json;
        uint64_t want;
    };
    const Row rows[] = {
        {"steps", s.steps},
        {"decode_steps", s.decode_steps},
        {"decode_streams", s.decode_streams},
        {"spec_streams", s.spec_streams},
        {"plain_streams", s.plain_streams},
        {"failed_streams", s.failed_streams},
        {"failed_steps", s.failed_steps},
        {"proposed", s.proposed},
        {"reached", s.reached},
        {"accepted", s.accepted},
        {"committed", s.committed},
        {"verify_rows", s.verify_rows},
        {"wasted", s.wasted_verify_rows},
        {"all_accepted", s.all_accepted},
        {"rejected", s.rejected},
        {"truncated", s.truncated},
        {"plain", s.plain},
        {"cancelled", s.cancelled},
    };
    for (const Row &row : rows) {
        uint64_t got = 0;
        const bool ok = field_u64(summary, row.json, got);
        CHECK(ok);
        if (ok && got != row.want)
            std::printf("  summary.%s got=%llu want=%llu\n", row.json, (unsigned long long)got,
                        (unsigned long long)row.want);
        if (ok) CHECK(got == row.want);
    }
}

// Delivery census must be complete in whichever form the summary used.
static void check_delivery(const std::string &summary, const SpecTelemetry &t) {
    const DeliveryCensus &d = t.delivery_census();
    const size_t at = summary.find("\"delivery\":{");
    CHECK(at != std::string::npos);
    if (at == std::string::npos) return;
    const bool compact = has(summary.substr(at, 32), "\"delivery\":{\"a\":");
    struct Row {
        const char *compact_key;
        const char *full_key;
        uint64_t want;
    };
    const Row rows[] = {
        {"a", "accepted", d.accepted},
        {"r", "refused", d.refused},
        {"s", "suppressed", d.suppressed},
        {"u", "unattempted", d.unattempted},
        {"n", "streams", d.streams},
        {"i", "incomplete_streams", d.incomplete_streams},
    };
    for (const Row &row : rows) {
        uint64_t got = 0;
        const bool ok = field_u64(summary, compact ? row.compact_key : row.full_key, got, at);
        CHECK(ok);
        if (ok && got != row.want)
            std::printf("  delivery.%s got=%llu want=%llu\n",
                        compact ? row.compact_key : row.full_key, (unsigned long long)got,
                        (unsigned long long)row.want);
        if (ok) CHECK(got == row.want);
    }
    const std::string want_ok = std::string("\"ok\":") + (d.ok() ? "true" : "false");
    CHECK(has(summary.substr(at, 220), want_ok));
}

static void build_long_mixed(SpecTelemetry &t, unsigned steps) {
    uint32_t y[9] = {11, 12, 13, 14, 15, 16, 17, 18, 19};
    uint64_t tick = 0;
    for (unsigned j = 0; j < steps; ++j) {
        const unsigned streams = 1 + (j / 4) % 16;
        const unsigned k = 8;
        t.begin_step_at(tick + 1);
        t.begin_plan(streams * (k + 1));
        for (unsigned s = 0; s < streams; s++) {
            const uint64_t gen = uint64_t(1 + j / 32);
            CHECK(t.add_stream(s, k, k + 1, true, DraftSource::DSpine2, gen));
            const unsigned n = 1 + (s + 7 * j) % (k + 1);
            uint32_t out[9];
            std::memcpy(out, y, sizeof(y));
            out[n - 1] = 31;
            const auto obs = observe_verify_decision(y, k, out, n, k + 1, UINT32_MAX, 0, nullptr);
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

// Scenario 1: the reported defect. Ordinary K8 mixed steps, 2048 of them.
static void test_long_mixed_defect_is_fixed() {
    SpecTelemetry t;
    CHECK(t.configure(true, 17171717u));
    build_long_mixed(t, 2048u);
    const Run r = drain(t, 2048u);
    CHECK(r.ok);
    check_split_invariants(r, "long_mixed_2048");
    CHECK(has(r.summary, "\"aggregate_overflow\":1"));
    CHECK(r.summary_written);
    // Form 3: compact delivery aliases, bucket groups deferred to detail frames.
    CHECK(has(r.summary, "\"by_S\":{}"));
    CHECK(has(r.summary, "\"buckets\":{}"));
    CHECK(has(r.summary, "\"delivery\":{\"a\":"));
    CHECK(!has(r.summary, "\"callback_ms\":"));
    CHECK(r.bucket_details == kBucketCount);
    check_summary_totals(r.summary, t);
    check_delivery(r.summary, t);
    CHECK(has(r.end, "\"delivery\":{\"accepted\":"));
    CHECK(has(r.end, "\"callback_ms\":"));
    CHECK(has(r.end, "\"phase_scope\":\"shared_batch_non_additive;"
                    "verify_excludes_client_callback\""));
    const char *names[kBucketCount] = {"1", "2", "3-4", "5-8", "9+"};
    uint32_t seen = 0;
    for (const auto &d : r.details) {
        std::string kind, key;
        CHECK(field_str(d, "kind", kind));
        if (kind != "bucket") continue;
        CHECK(field_str(d, "key", key));
        uint32_t b = kBucketCount;
        for (uint32_t i = 0; i < kBucketCount; ++i)
            if (key == names[i]) b = i;
        CHECK(b < kBucketCount);
        if (b >= kBucketCount) continue;
        ++seen;
        check_group_object(d, t.bucket(b), "deferred_bucket");
    }
    CHECK(seen == kBucketCount);
    if (g_dump) {
        FILE *df = std::fopen(g_dump, "w");
        CHECK(df != nullptr);
        if (df) {
            for (const auto &l : r.lines) std::fwrite(l.data(), 1, l.size(), df);
            std::fclose(df);
        }
    }
    t.stop_output();
}

// Scenario 2: form selection and ordinary-format preservation.
static void test_forms_are_ordered_and_preserved() {
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 17171718u));
        build_long_mixed(t, 512u);
        const Run r = drain(t, 512u);
        CHECK(r.ok);
        check_split_invariants(r, "long_mixed_512");
        CHECK(has(r.summary, "\"delivery\":{\"a\":"));
        CHECK(has(r.summary, "\"buckets\":{\"1\":{\"steps\":"));
        CHECK(r.bucket_details == 0u);
        const char *names[kBucketCount] = {"1", "2", "3-4", "5-8", "9+"};
        for (uint32_t b = 0; b < kBucketCount; ++b) {
            std::string obj;
            const bool ok = inline_bucket(r.summary, names[b], obj);
            CHECK(ok);
            if (ok) check_group_object(obj, t.bucket(b), "inline_bucket");
        }
        check_summary_totals(r.summary, t);
        check_delivery(r.summary, t);
        t.stop_output();
    }
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 17171719u));
        const uint32_t total_steps = kMaxSlotGens + 2u;
        for (uint32_t i = 0; i < total_steps; ++i) {
            t.begin_step_at(1000u + uint64_t(i) * 1000u);
            t.begin_plan(1u);
            const uint64_t gen = 1u + i;
            CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, gen));
            TokenDelivery d;
            d.accepted = 1u;
            CHECK(t.complete_plain(0u, 1u, false, gen, &d));
            CHECK(t.finalize_step(nullptr, i + 1u, 0, 1500u + uint64_t(i) * 1000u));
        }
        const Run r = drain(t, total_steps);
        CHECK(r.ok);
        check_split_invariants(r, "small_split");
        CHECK(has(r.summary, "\"delivery\":{\"accepted\":"));
        CHECK(has(r.summary, "\"callback_ms\":"));
        CHECK(has(r.summary, "\"buckets\":{\"1\":{\"steps\":"));
        CHECK(r.bucket_details == 0u);
        check_summary_totals(r.summary, t);
        check_delivery(r.summary, t);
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
    st.total.reached_by_pos[0] = 1u; // denominator of 1 widens the printed ratio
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
    // The sink ledger is only widened for width measurement: saturating it would
    // make the ledger itself inconsistent, which no real run can reach.
    if (inject_sink) {
        st.sink.records_attempted = st.sink.records_written = v;
        st.sink.frames_dropped = st.sink.write_failures = v;
        st.sink.bytes_attempted = st.sink.bytes_written = st.sink.bytes_dropped = v;
        st.sink.partial_messages = v;
    }
}

// Scenario 3: counter-scale sweep. Every emitted frame must fit; when the
// summary cannot be represented inside the bound the failure must be explicit.
static void test_counter_scale_sweep() {
    // variant 0: wall_ns saturated (widest wall_ms); variant 1: wall_ns = 1
    // (widest committed_per_ms). Both are per-field width maxima.
    int largest_fit[2] = {0, 0};
    int first_fail[2] = {0, 0};
    for (int digits = 1; digits <= 19; ++digits) {
        uint64_t v = 1;
        for (int i = 0; i < digits; ++i) v *= 10u;
        v -= 1u;
        for (int variant = 0; variant < 2; ++variant) {
            SpecTelemetry t;
            CHECK(t.configure(true, 0xF1400000ULL + uint64_t(digits * 2 + variant)));
            inject_scale(*t.state_, v, variant == 0 ? v : 1u, true);
            const SplitCensus before = t.split_census();
            const Run r = drain(t, v);
            const SplitCensus after = t.split_census();
            char where[64];
            std::snprintf(where, sizeof(where), "scale_digits=%d variant=%d", digits, variant);
            check_split_invariants(r, where);
            if (r.summary_written) {
                CHECK(r.ok);
                CHECK(after.summary_missing == before.summary_missing);
                check_summary_totals(r.summary, t);
                check_delivery(r.summary, t);
                // A written summary after an explicit failure would mean the
                // boundary is not monotone; frame width only grows with digits.
                CHECK(first_fail[variant] == 0);
                if (digits > largest_fit[variant]) largest_fit[variant] = digits;
            } else {
                CHECK(!r.ok);
                CHECK(after.summary_missing == before.summary_missing + 1u);
                CHECK(r.summary.empty());
                if (!first_fail[variant]) first_fail[variant] = digits;
            }
            t.stop_output();
        }
    }
    std::printf("scale sweep: largest digit scale with a written summary: wall_saturated=%d "
                "wall_minimal=%d; first explicit failure: %d / %d\n",
                largest_fit[0], largest_fit[1], first_fail[0], first_fail[1]);
    CHECK(largest_fit[0] >= 12 && largest_fit[1] >= 12);
    CHECK(first_fail[0] == 0 || first_fail[0] == largest_fit[0] + 1);
    CHECK(first_fail[1] == 0 || first_fail[1] == largest_fit[1] + 1);
}

// Scenario 4: every counter saturated. Nothing fits, so nothing is emitted.
static void test_saturated_counters_fail_explicitly() {
    const uint64_t M = std::numeric_limits<uint64_t>::max();
    SpecTelemetry t;
    CHECK(t.configure(true, 0xF14FFFFFULL));
    inject_scale(*t.state_, M, 1u, false);
    const SplitCensus before = t.split_census();
    const Run r = drain(t, M);
    const SplitCensus after = t.split_census();
    check_split_invariants(r, "saturated");
    CHECK(!r.ok);
    CHECK(r.summary.empty());
    CHECK(!r.summary_written);
    CHECK(after.aggregates == before.aggregates + 1u);
    CHECK(after.summary_missing == before.summary_missing + 1u);
    CHECK(r.bucket_details == 0u);
    // The detail and terminator gates are unreachable today: with every counter
    // saturated their frames stay far below the bound. This turns that claim into
    // an executable guard, so a future field that doubles a detail frame fails
    // here instead of silently outgrowing the framing contract.
    size_t max_detail = 0;
    for (const auto &d : r.details) max_detail = std::max(max_detail, d.size());
    std::printf("saturated: max detail frame=%zu end frame=%zu summary=%zu bound=%zu\n",
                max_detail, r.end.size(), r.summary.size(), kMaxSplitSummaryBytes);
    CHECK(max_detail * 2u <= kMaxSplitSummaryBytes);
    CHECK(r.end.size() * 2u <= kMaxSplitSummaryBytes);
    DiagnosticSnapshot diag;
    CHECK(t.diagnostics(diag));
    CHECK(diag.detail_attempted == r.details.size() + diag.detail_dropped);
    const OutputHealth h = t.output_health();
    CHECK(h.loss_consistent());
    CHECK(h.records_written + h.dropped_records() == h.records_attempted);
    t.stop_output();
}

int main(int argc, char **argv) {
    if (argc > 1) g_dump = argv[1];
    CHECK(kMaxSplitSummaryBytes == 4096u);
    CHECK(kMaxRecordBytes == 65536u);
    CHECK(kInlineAggregateBytes == 12288u);
    test_long_mixed_defect_is_fixed();
    test_forms_are_ordered_and_preserved();
    test_counter_scale_sweep();
    test_saturated_counters_fail_explicitly();
    std::printf("f14_checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}