// F13 adverse framing regression for the compact F12 telemetry fix.
// Drives SpecTelemetry directly with a realistic-scale split aggregate, mixed
// callback outcomes (accepted/refused/suppressed and a separate unattempted
// run), callback-time exclusion, deterministic frame failure injection, and a
// smaller full-name summary control. No device, network service, or HIP.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "spec_telemetry.hpp"

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace hmrt::spec_telem;

static int g_checks = 0;
static int g_failures = 0;
static FILE *g_log = nullptr;

#define CHECK(expr)                                                              \
    do {                                                                         \
        ++g_checks;                                                              \
        if (!(expr)) {                                                           \
            std::printf("FAIL %d: %s\n", __LINE__, #expr);                       \
            ++g_failures;                                                        \
        }                                                                        \
    } while (0)

struct Ledger {
    uint64_t accepted = 0;
    uint64_t refused = 0;
    uint64_t suppressed = 0;
    uint64_t unattempted = 0;
    uint64_t streams = 0;
    uint64_t incomplete_streams = 0;
    uint64_t committed = 0;
};

static std::string read_tmp(FILE *fp) {
    CHECK(fp != nullptr);
    if (!fp) return {};
    CHECK(std::fflush(fp) == 0);
    CHECK(std::fseek(fp, 0, SEEK_END) == 0);
    const long n = std::ftell(fp);
    CHECK(n >= 0);
    CHECK(std::fseek(fp, 0, SEEK_SET) == 0);
    std::string s(size_t(n > 0 ? n : 0), '\0');
    if (n > 0) {
        const size_t got = std::fread(s.data(), 1, size_t(n), fp);
        s.resize(got);
    }
    return s;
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

static bool has(const std::string &s, const std::string &needle) {
    return s.find(needle) != std::string::npos;
}

static bool has_u64_field(const std::string &s, const char *key, uint64_t &out) {
    const std::string pat = std::string("\"") + key + "\":";
    const size_t p = s.find(pat);
    if (p == std::string::npos) return false;
    const size_t b = p + pat.size();
    if (b >= s.size() || s[b] < '0' || s[b] > '9') return false;
    char *end = nullptr;
    const unsigned long long v = std::strtoull(s.c_str() + b, &end, 10);
    if (end == s.c_str() + b) return false;
    out = uint64_t(v);
    return true;
}

static void check_frame(const std::string &line, const char *where) {
    (void)where;
    CHECK(!line.empty());
    CHECK(line.front() == '{');
    CHECK(line.back() == '\n');
    CHECK(line.find('\n') == line.size() - 1u);
    CHECK(line.size() <= kMaxRecordBytes);
    CHECK(line.find("nan") == std::string::npos);
    CHECK(line.find("inf") == std::string::npos);
}

static void record_lines(const std::vector<std::string> &lines) {
    if (!g_log) return;
    for (const auto &l : lines) std::fwrite(l.data(), 1, l.size(), g_log);
}

struct Cookie {
    size_t fail_from = 0; // 1-based write call; 0 = never
    size_t calls = 0;
    std::string captured;
};

static ssize_t cookie_write(void *ctx, const char *buf, size_t len) {
    Cookie *c = static_cast<Cookie *>(ctx);
    ++c->calls;
    if (c->fail_from && c->calls >= c->fail_from) {
        errno = ENOSPC;
        return -1;
    }
    c->captured.append(buf, len);
    return ssize_t(len);
}
static int cookie_close(void *) { return 0; }

static FILE *make_cookie(Cookie *c) {
    cookie_io_functions_t io{};
    io.write = cookie_write;
    io.close = cookie_close;
    FILE *fp = ::fopencookie(c, "w", io);
    if (!fp) return nullptr;
    (void)::setvbuf(fp, nullptr, _IONBF, 0);
    return fp;
}

// Deterministic callback outcome for a stream that committed `committed`
// tokens. Sum is always exactly committed; any refusal precedes suppression.
static TokenDelivery make_delivery(uint32_t committed, uint32_t selector,
                                   bool unattempted_only) {
    TokenDelivery d;
    if (unattempted_only) {
        d.unattempted = committed;
        return d;
    }
    if (committed == 0u) return d;
    switch (selector % 5u) {
    case 0u:
    case 4u:
        d.accepted = committed;
        break;
    case 1u:
        d.accepted = committed - 1u;
        d.refused = 1u;
        break;
    case 2u:
        d.refused = 1u;
        d.suppressed = committed - 1u;
        break;
    default:
        if (committed >= 3u) {
            d.accepted = 1u;
            d.refused = 1u;
            d.suppressed = committed - 2u;
        } else {
            d.accepted = committed - 1u;
            d.refused = 1u;
        }
        break;
    }
    return d;
}

static void ledger_add(Ledger &l, const TokenDelivery &d, uint32_t committed) {
    l.accepted += d.accepted;
    l.refused += d.refused;
    l.suppressed += d.suppressed;
    l.unattempted += d.unattempted;
    ++l.streams;
    l.committed += committed;
    if (d.refused || d.suppressed || d.unattempted) ++l.incomplete_streams;
    CHECK(uint64_t(d.accepted) + d.refused + d.suppressed + d.unattempted == committed);
}

// Replicates the realistic S8/K512 row matrix from the original
// test_realistic_s8_32_k512_rows so the split-summary base is near the 4096
// framing bound, then attaches mixed callback outcomes and verify-scope
// callback exclusion. Returns engine_steps and accumulates the independent
// delivery ledger.
static uint64_t build_large_realistic(SpecTelemetry &t, Ledger &ledger,
                                      bool unattempted_only, uint64_t cb_ns) {
    (void)cb_ns;
    struct Row {
        uint32_t s;
        uint32_t k;
    };
    std::vector<Row> rows{{1u, 512u}, {2u, 256u}, {4u, 128u}};
    for (uint32_t s = 8u; s <= 32u; ++s)
        rows.push_back({s, std::min<uint32_t>(512u, 576u / s - 1u)});
    uint32_t drafts[512], emitted[514];
    for (uint32_t i = 0; i < 512u; ++i) drafts[i] = 2000u + i * 5u;
    uint64_t start_ns = 1'000'000u;
    uint64_t engine_steps = 0;
    bool added_cb = false;
    for (size_t r = 0; r < rows.size(); ++r) {
        const uint32_t S = rows[r].s;
        const uint32_t K = rows[r].k;
        const uint32_t plan_rows = S * (K + 1u);
        t.begin_step_at(start_ns);
        t.begin_plan(plan_rows);
        for (uint32_t i = 0; i < S; ++i) {
            const uint64_t gen = 1u + (i % 4u);
            CHECK(t.add_stream(i, K, K + 1u, (i % 2u) == 0u,
                               (i % 2u) ? DraftSource::DSpine2 : DraftSource::Suffix, gen));
            VerifyObservation o;
            uint32_t committed = 0;
            switch (i % 4u) {
            case 0u:
                for (uint32_t d = 0; d < K; ++d) emitted[d] = drafts[d];
                emitted[K] = 999999u;
                o = observe_verify_decision(drafts, K, emitted, K + 1u, K + 1u,
                                            UINT32_MAX, 0u, nullptr);
                committed = K + 1u;
                break;
            case 1u: {
                const uint32_t depth = K - 1u;
                for (uint32_t d = 0; d < depth; ++d) emitted[d] = drafts[d];
                emitted[depth] = 888888u;
                o = observe_verify_decision(drafts, K, emitted, depth + 1u, K + 1u,
                                            UINT32_MAX, 0u, nullptr);
                committed = depth + 1u;
                break;
            }
            case 2u: {
                const uint32_t p = (K - 1u) > 7u ? 7u + (i % 5u) : 0u;
                for (uint32_t d = 0; d <= p; ++d) emitted[d] = drafts[d];
                o = observe_verify_decision(drafts, K, emitted, p + 1u, K + 1u,
                                            UINT32_MAX, drafts[p], nullptr);
                committed = p + 1u;
                break;
            }
            default: {
                const uint32_t rem = K > 1u ? K / 2u : 1u;
                for (uint32_t d = 0; d < rem; ++d) emitted[d] = drafts[d];
                o = observe_verify_decision(drafts, K, emitted, rem, K + 1u, rem, 0u,
                                            nullptr);
                committed = rem;
                break;
            }
            }
            const TokenDelivery d = make_delivery(committed, i, unattempted_only);
            CHECK(t.complete_stream(i, o, (i % 4u) == 1u, gen, &d));
            ledger_add(ledger, d, committed);
        }
        t.add_phase_ns(Phase::Draft, 100'000u);
        t.add_phase_ns(Phase::Proposal, 50'000u);
        t.add_phase_ns(Phase::Verify, 500'000u);
        t.add_phase_ns(Phase::Rollback, 20'000u);
        if (cb_ns && !added_cb) {
            // Verify scope initially includes callback time; exclusion moves it
            // to callback_ns without changing verify compute time.
            t.add_phase_ns(Phase::Verify, cb_ns);
            t.exclude_phase_ns(Phase::Verify, cb_ns);
            added_cb = true;
        }
        ++engine_steps;
        const uint64_t end_ns = start_ns + 1'000'000u;
        CHECK(t.finalize_step(nullptr, engine_steps, 0, end_ns));
        start_ns += 1'000'000u;
    }
    CHECK(added_cb || cb_ns == 0u);
    return engine_steps;
}

struct LargeSummary {
    std::string summary;
    std::string end;
    std::vector<std::string> details;
    uint32_t detail_chunks = 0;
    uint64_t engine_steps = 0;
    Ledger ledger;
};

static bool run_large(SpecTelemetry &t, uint64_t run_id, bool unattempted_only,
                      uint64_t cb_ns, FILE *out, LargeSummary &res) {
    CHECK(t.configure(true, run_id));
    res.engine_steps = build_large_realistic(t, res.ledger, unattempted_only, cb_ns);
    const bool ok = t.emit_drain(out, res.engine_steps, true);
    if (!ok) return false;
    std::string raw;
    if (out) {
        raw = read_tmp(out);
        std::fclose(out);
    } else {
        return ok;
    }
    const auto lines = split_lines(raw);
    CHECK(lines.size() >= 2u);
    if (lines.size() < 2u) return false;
    res.summary = lines.front();
    res.end = lines.back();
    for (size_t i = 1; i + 1 < lines.size(); ++i) res.details.push_back(lines[i]);
    uint64_t dc = 0;
    CHECK(has_u64_field(res.summary, "detail_chunks", dc));
    res.detail_chunks = uint32_t(dc);
    CHECK(res.details.size() == res.detail_chunks);
    return ok;
}

static void test_mixed_callbacks_large_split_compact_summary() {
    SpecTelemetry t;
    Ledger ledger;
    CHECK(t.configure(true, 0xF1300001ULL));
    const uint64_t steps = build_large_realistic(t, ledger, false, 30'000'000u);
    CHECK(t.total_stats().committed == ledger.committed);
    CHECK(ledger.streams == 507u);
    CHECK(ledger.refused > 0u && ledger.suppressed > 0u);
    CHECK(ledger.unattempted == 0u);
    CHECK(ledger.incomplete_streams > 0u && ledger.incomplete_streams < ledger.streams);
    CHECK(t.delivery_census().accepted == ledger.accepted);
    CHECK(t.delivery_census().refused == ledger.refused);
    CHECK(t.delivery_census().suppressed == ledger.suppressed);
    CHECK(t.delivery_census().unattempted == ledger.unattempted);
    CHECK(t.delivery_census().streams == ledger.streams);
    CHECK(t.delivery_census().incomplete_streams == ledger.incomplete_streams);
    CHECK(t.callback_ns() == 30'000'000u);

    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    const bool ok = t.emit_drain(fp, steps, true);
    const std::string raw = read_tmp(fp);
    std::fclose(fp);
    CHECK(ok);
    const auto lines = split_lines(raw);
    CHECK(lines.size() >= 2u);
    if (lines.size() < 2u) return;
    const std::string &summary = lines.front();
    const std::string &end = lines.back();
    uint64_t dc = 0;
    CHECK(has_u64_field(summary, "detail_chunks", dc));
    CHECK(lines.size() == size_t(dc) + 2u);
    for (const auto &l : lines) {
        check_frame(l, "mixed-large");
        CHECK(l.size() <= 4096u);
    }

    // The full-name suffix exceeds 4096 on this base, so the split summary must
    // use the documented compact aliases while preserving every value.
    CHECK(summary.size() <= 4096u);
    CHECK(has(summary, "\"event\":\"drain\""));
    CHECK(has(summary, "\"complete\":true"));
    CHECK(has(summary, "\"aggregate_overflow\":1"));
    CHECK(has(summary, "\"detail_dropped\":null"));
    CHECK(has(summary, "\"by_S\":{}"));
    CHECK(has(summary, "\"slots\":[]"));
    CHECK(has(summary, "\"generations\":[]"));
    CHECK(has(summary, "\"buckets\":{\"1\":"));
    CHECK(has(summary, "\"delivery\":{\"a\":"));
    CHECK(!has(summary, "\"callback_ms\":"));
    CHECK(has(summary, "\"cb\":30.000000"));
    CHECK(has(summary, "\"phase_scope\":\"batch_nonadd;no_cb\""));
    const std::string compact_delivery =
        "\"delivery\":{\"a\":" + std::to_string(ledger.accepted) +
        ",\"r\":" + std::to_string(ledger.refused) +
        ",\"s\":" + std::to_string(ledger.suppressed) +
        ",\"u\":" + std::to_string(ledger.unattempted) +
        ",\"n\":" + std::to_string(ledger.streams) +
        ",\"i\":" + std::to_string(ledger.incomplete_streams) +
        ",\"ok\":false}";
    CHECK(has(summary, compact_delivery));

    // End keeps the full official F12 names and timing scope; terminal
    // completeness is explicit.
    CHECK(end.size() <= 4096u);
    CHECK(has(end, "\"event\":\"aggregate_end\""));
    CHECK(has(end, "\"summary_written\":true"));
    CHECK(has(end, "\"detail_dropped\":0"));
    CHECK(has(end, "\"detail_chunks\":" + std::to_string(dc)));
    CHECK(has(end, "\"detail_sent\":" + std::to_string(dc)));
    const std::string full_delivery =
        "\"delivery\":{\"accepted\":" + std::to_string(ledger.accepted) +
        ",\"refused\":" + std::to_string(ledger.refused) +
        ",\"suppressed\":" + std::to_string(ledger.suppressed) +
        ",\"unattempted\":" + std::to_string(ledger.unattempted) +
        ",\"streams\":" + std::to_string(ledger.streams) +
        ",\"incomplete_streams\":" + std::to_string(ledger.incomplete_streams) +
        ",\"ok\":false}";
    CHECK(has(end, full_delivery));
    CHECK(has(end, "\"callback_ms\":30.000000"));
    CHECK(has(end, "\"phase_scope\":\"shared_batch_non_additive;"
                    "verify_excludes_client_callback\""));

    // Detail rows preserve nonzero per-row fields, partial work and all four
    // callback distinctions (including explicit zero unattempted on nonzero rows).
    bool saw_delivery = false, saw_refused = false, saw_suppressed = false;
    bool saw_partial = false, saw_unattempted_field = false;
    uint64_t prev_idx = 0;
    bool have_idx = false;
    for (const auto &l : lines) {
        if (has(l, "\"event\":\"aggregate_detail\"")) {
            uint64_t idx = 0;
            CHECK(has_u64_field(l, "detail_index", idx));
            if (have_idx) CHECK(idx > prev_idx);
            prev_idx = idx;
            have_idx = true;
        }
    }
    for (size_t i = 1; i + 1 < lines.size(); ++i) {
        const std::string &l = lines[i];
        CHECK(has(l, "\"event\":\"aggregate_detail\""));
        if (has(l, "\"delivered_accepted\":")) saw_delivery = true;
        if (has(l, "\"delivered_refused\":")) saw_refused = true;
        if (has(l, "\"delivered_suppressed\":")) saw_suppressed = true;
        if (has(l, "\"delivered_unattempted\":")) saw_unattempted_field = true;
        if (has(l, "\"partial_streams\":") && has(l, "\"partial_unreached\":"))
            saw_partial = true;
    }
    CHECK(saw_delivery && saw_refused && saw_suppressed);
    CHECK(saw_unattempted_field);
    CHECK(saw_partial);
    record_lines(lines);
    t.stop_output();
}

static void test_unattempted_through_overflow_and_small_full_names() {
    // Large realistic split with entirely unattempted callbacks: every commit
    // is distinct from delivery, ok is false, and compact summary carries it.
    SpecTelemetry t;
    LargeSummary res;
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    CHECK(run_large(t, 0xF1300002ULL, true, 0u, fp, res));
    CHECK(res.ledger.streams == 507u);
    CHECK(res.ledger.accepted == 0u && res.ledger.refused == 0u &&
          res.ledger.suppressed == 0u && res.ledger.unattempted == res.ledger.committed);
    CHECK(res.ledger.incomplete_streams == 507u);
    CHECK(t.total_stats().committed == res.ledger.committed);
    CHECK(t.delivery_census().unattempted == res.ledger.unattempted);
    CHECK(t.delivery_census().streams == res.ledger.streams);
    CHECK(t.delivery_census().incomplete_streams == res.ledger.incomplete_streams);
    CHECK(!t.delivery_census().ok());
    CHECK(t.callback_ns() == 0u);
    CHECK(res.summary.size() <= 4096u);
    CHECK(has(res.summary, "\"delivery\":{\"a\":0,\"r\":0,\"s\":0,\"u\":" +
                                std::to_string(res.ledger.unattempted) +
                                ",\"n\":507,\"i\":507,\"ok\":false}"));
    CHECK(has(res.summary, "\"cb\":0.000000"));
    CHECK(has(res.summary, "\"phase_scope\":\"batch_nonadd;no_cb\""));
    CHECK(has(res.end, "\"delivery\":{\"accepted\":0,\"refused\":0,\"suppressed\":0,"
                       "\"unattempted\":" +
                       std::to_string(res.ledger.unattempted) +
                       ",\"streams\":507,\"incomplete_streams\":507,\"ok\":false}"));
    CHECK(has(res.end, "\"callback_ms\":0.000000"));
    bool saw_unattempted = false, saw_all_four = false;
    for (const auto &d : res.details) {
        if (has(d, "\"delivered_unattempted\":")) saw_unattempted = true;
        if (has(d, "\"delivered_accepted\":0,\"delivered_refused\":0,"
                   "\"delivered_suppressed\":0,\"delivered_unattempted\":"))
            saw_all_four = true;
    }
    CHECK(saw_unattempted && saw_all_four);
    record_lines([&] {
        std::vector<std::string> all;
        all.push_back(res.summary);
        all.insert(all.end(), res.details.begin(), res.details.end());
        all.push_back(res.end);
        return all;
    }());
    t.stop_output();

    // Smaller split aggregate: full names fit, so summary must keep them and
    // must still carry mixed refused/suppressed and timing scope.
    SpecTelemetry small;
    CHECK(small.configure(true, 0xF1300003ULL));
    const uint64_t total_steps = kMaxSlotGens + 2u;
    Ledger small_ledger;
    for (uint32_t i = 0; i < total_steps; ++i) {
        small.begin_step_at(1'000u + uint64_t(i) * 1000u);
        small.begin_plan(1u);
        const uint64_t gen = 1u + i;
        CHECK(small.add_stream(0u, 0u, 1u, true, DraftSource::None, gen));
        TokenDelivery d;
        if (i % 3u == 0u) {
            d.refused = 1u;
        } else {
            d.accepted = 1u;
        }
        CHECK(small.complete_plain(0u, 1u, false, gen, &d));
        if (i == 0u) {
            small.add_phase_ns(Phase::Verify, 5'000'000u);
            small.exclude_phase_ns(Phase::Verify, 5'000'000u);
        }
        CHECK(small.finalize_step(nullptr, i + 1u, 0, 1500u + uint64_t(i) * 1000u));
        ++small_ledger.streams;
        small_ledger.committed += 1u;
        if (d.refused) {
            ++small_ledger.refused;
            ++small_ledger.incomplete_streams;
        } else {
            ++small_ledger.accepted;
        }
    }
    FILE *sfp = std::tmpfile();
    CHECK(sfp != nullptr);
    const bool sok = small.emit_drain(sfp, total_steps, true);
    const std::string sraw = read_tmp(sfp);
    std::fclose(sfp);
    CHECK(sok);
    const auto slines = split_lines(sraw);
    CHECK(slines.size() >= 2u);
    if (slines.size() < 2u) return;
    const std::string &ssum = slines.front();
    const std::string &send = slines.back();
    CHECK(ssum.size() <= 4096u);
    for (const auto &l : slines) {
        check_frame(l, "small");
        CHECK(l.size() <= 4096u);
    }
    CHECK(has(ssum, "\"delivery\":{\"accepted\":" + std::to_string(small_ledger.accepted) +
                         ",\"refused\":" + std::to_string(small_ledger.refused)));
    CHECK(has(ssum, "\"callback_ms\":5.000000"));
    CHECK(has(ssum, "\"phase_scope\":\"shared_batch_non_additive;"
                    "verify_excludes_client_callback\""));
    CHECK(has(send, "\"delivery\":{\"accepted\":" + std::to_string(small_ledger.accepted) +
                         ",\"refused\":" + std::to_string(small_ledger.refused) +
                         ",\"suppressed\":0,\"unattempted\":0,\"streams\":" +
                         std::to_string(small_ledger.streams) +
                         ",\"incomplete_streams\":" +
                         std::to_string(small_ledger.incomplete_streams) + ",\"ok\":false}"));
    record_lines(slines);
    small.stop_output();
}

static void test_adverse_overflow_shapes() {
    // Establish expected detail count and ledger once.
    LargeSummary baseline;
    {
        SpecTelemetry t;
        FILE *fp = std::tmpfile();
        CHECK(fp != nullptr);
        CHECK(run_large(t, 0xF1300010ULL, false, 30'000'000u, fp, baseline));
        t.stop_output();
    }
    const uint32_t N = baseline.detail_chunks;
    const uint64_t total_frames = uint64_t(N) + 2u;
    CHECK(N > 10u);

    struct Case {
        const char *name;
        size_t fail_from;
        bool expect_ok;
        size_t expect_lines;
        size_t expect_summary_missing;
        size_t expect_end_missing;
        size_t expect_detail_written;
        size_t expect_detail_dropped;
    };
    const Case cases[] = {
        {"summary-missing", 1u, false, 0u, 1u, 1u, 0u, N},
        {"first-detail-missing", 2u, false, 1u, 0u, 1u, 0u, N},
        {"mid-details-missing", 2u + 10u, false, 11u, 0u, 1u, 10u, N - 10u},
        {"end-missing", total_frames, false, size_t(N) + 1u, 0u, 1u, N, 0u},
    };
    uint64_t run_id = 0xF1300020ULL;
    for (const Case &c : cases) {
        SpecTelemetry t;
        CHECK(t.configure(true, run_id));
        Ledger ledger;
        const uint64_t steps = build_large_realistic(t, ledger, false, 30'000'000u);
        Cookie cookie;
        cookie.fail_from = c.fail_from;
        FILE *fp = make_cookie(&cookie);
        CHECK(fp != nullptr);
        if (!fp) continue;
        const bool ok = t.emit_drain(fp, steps, true);
        (void)std::fclose(fp);
        CHECK(ok == c.expect_ok);
        const auto lines = split_lines(cookie.captured);
        CHECK(lines.size() == c.expect_lines);
        for (const auto &l : lines) {
            check_frame(l, c.name);
            CHECK(l.size() <= 4096u);
        }
        const SplitCensus sc = t.split_census();
        CHECK(sc.aggregates == 1u);
        CHECK(sc.summary_missing == c.expect_summary_missing);
        CHECK(sc.end_written == (c.expect_end_missing == 0u ? 1u : 0u));
        CHECK(sc.end_missing == c.expect_end_missing);
        DiagnosticSnapshot diag;
        CHECK(t.diagnostics(diag));
        CHECK(diag.detail_written == c.expect_detail_written);
        CHECK(diag.detail_dropped == c.expect_detail_dropped);
        CHECK(diag.drain_ok == false);
        const OutputHealth h = t.output_health();
        CHECK(h.loss_consistent());
        CHECK(h.records_attempted == total_frames);
        CHECK(h.records_written == c.expect_lines);
        CHECK(h.records_written + h.dropped_records() == h.records_attempted);
        t.stop_output();
        DiagnosticSnapshot fin;
        CHECK(t.final_diagnostics(fin));
        CHECK(fin.final && fin.drain_ok == false && fin.loss_consistent());

        if (!lines.empty()) {
            const std::string &summary = lines.front();
            CHECK(has(summary, "\"event\":\"drain\""));
            CHECK(has(summary, "\"aggregate_overflow\":1"));
            CHECK(has(summary, "\"delivery\":{\"a\":"));
            CHECK(has(summary, "\"cb\":30.000000"));
            CHECK(has(summary, "\"phase_scope\":\"batch_nonadd;no_cb\""));
            CHECK(has(summary, "\"a\":" + std::to_string(ledger.accepted)));
            CHECK(has(summary, "\"r\":" + std::to_string(ledger.refused)));
            CHECK(has(summary, "\"s\":" + std::to_string(ledger.suppressed)));
            CHECK(has(summary, "\"u\":" + std::to_string(ledger.unattempted)));
        }
        if (c.expect_lines > 1u) {
            for (size_t i = 1; i < lines.size(); ++i) {
                CHECK(has(lines[i], "\"event\":\"aggregate_detail\""));
                uint64_t idx = 0;
                CHECK(has_u64_field(lines[i], "detail_index", idx));
                CHECK(idx == i - 1u);
            }
        }
        if (c.expect_end_missing == 0u) {
            CHECK(has(lines.back(), "\"event\":\"aggregate_end\""));
            CHECK(has(lines.back(), "\"summary_written\":true"));
        } else {
            CHECK(!has(cookie.captured, "\"event\":\"aggregate_end\""));
        }
        record_lines(lines);
        ++run_id;
    }
}

int main(int argc, char **argv) {
    if (argc > 1) {
        g_log = std::fopen(argv[1], "w");
        if (!g_log) {
            std::printf("cannot open %s\n", argv[1]);
            return 2;
        }
    }
    test_mixed_callbacks_large_split_compact_summary();
    test_unattempted_through_overflow_and_small_full_names();
    test_adverse_overflow_shapes();
    if (g_log) std::fclose(g_log);
    std::printf("f13_checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
