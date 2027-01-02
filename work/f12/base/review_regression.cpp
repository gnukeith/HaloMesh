// D90 independent bounded CPU regression for spec_telemetry delivery honesty.
// Tests observable behaviour through the public SpecTelemetry/OutputSink API.
// Candidate base: reference-v8 + combined_delta_vs_v8 + F08 + F10.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "spec_telemetry.hpp"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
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
#define NOTE(...)                                                                \
    do {                                                                         \
        std::printf(__VA_ARGS__);                                                \
    } while (0)

static std::atomic<uint64_t> g_allocs{0};
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void *operator new(std::size_t n) {
    ++g_allocs;
    if (void *p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void *operator new[](std::size_t n) { return ::operator new(n); }
void *operator new(std::size_t n, const std::nothrow_t &) noexcept {
    ++g_allocs;
    return std::malloc(n ? n : 1);
}
void *operator new[](std::size_t n, const std::nothrow_t &t) noexcept {
    return ::operator new(n, t);
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }
void operator delete(void *p, const std::nothrow_t &) noexcept { std::free(p); }
void operator delete[](void *p, const std::nothrow_t &) noexcept { std::free(p); }
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

static bool make_seqpacket(int fds[2], int sndbuf = 0) {
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, fds) != 0)
        return false;
    if (sndbuf > 0)
        (void)::setsockopt(fds[1], SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    return true;
}

static std::string drain_now(int fd) {
    std::string out;
    for (;;) {
        char buf[70000];
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            out.append(buf, size_t(n));
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    return out;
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
        out.push_back(in.substr(pos, end - pos + 1));
        pos = end + 1;
    }
    return out;
}

static std::string read_tmp(FILE *fp) {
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

static bool is_schema_line(std::string *line_inout) {
    std::string &l = *line_inout;
    if (!l.empty() && l.back() == '\n') l.pop_back();
    return !l.empty() && l.front() == '{' && l.back() == '}' &&
           l.find("\"schema\":\"halomesh.spec_telemetry.v1\"") != std::string::npos;
}

struct Frames {
    size_t summary = 0;
    size_t detail = 0;
    size_t end = 0;
    size_t other = 0;
    std::vector<std::string> schema_lines;
    std::string summary_line;
    std::string end_line;
};

static Frames classify_output(const std::string &in) {
    Frames f;
    for (std::string l : split_lines(in)) {
        if (!is_schema_line(&l)) continue;
        if (l.find("\"event\":\"aggregate_end\"") != std::string::npos) {
            ++f.end;
            f.end_line = l;
        } else if (l.find("\"event\":\"aggregate_detail\"") != std::string::npos) {
            ++f.detail;
        } else if (l.find("\"event\":\"periodic\"") != std::string::npos ||
                   l.find("\"event\":\"drain\"") != std::string::npos) {
            ++f.summary;
            f.summary_line = l;
        } else {
            ++f.other;
        }
        f.schema_lines.push_back(l);
    }
    return f;
}

static void add_schema_message(const std::string &raw, Frames &f) {
    std::string l = raw;
    if (!is_schema_line(&l)) return;
    if (l.find("\"event\":\"aggregate_end\"") != std::string::npos) {
        ++f.end;
        f.end_line = l;
    } else if (l.find("\"event\":\"aggregate_detail\"") != std::string::npos) {
        ++f.detail;
    } else if (l.find("\"event\":\"periodic\"") != std::string::npos ||
               l.find("\"event\":\"drain\"") != std::string::npos) {
        ++f.summary;
        f.summary_line = l;
    } else {
        ++f.other;
    }
    f.schema_lines.push_back(l);
}

// Reads seqpacket message boundaries; ignores non-schema/dummy messages.
static Frames drain_socket_frames(int fd) {
    Frames f;
    for (;;) {
        char buf[70000];
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            add_schema_message(std::string(buf, size_t(n)), f);
            continue;
        }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    return f;
}

static void record_lines(const std::vector<std::string> &lines) {
    if (!g_log) return;
    for (const auto &l : lines) std::fprintf(g_log, "%s\n", l.c_str());
}

static bool get_u64(const std::string &line, const char *key, uint64_t &out) {
    const std::string pat = std::string("\"") + key + "\":";
    size_t p = line.find(pat);
    if (p == std::string::npos) return false;
    p += pat.size();
    if (p >= line.size() || line[p] < '0' || line[p] > '9') return false;
    char *end = nullptr;
    const char *s = line.c_str() + p;
    out = std::strtoull(s, &end, 10);
    return end != s;
}

static bool get_bool(const std::string &line, const char *key, bool &out) {
    const std::string pat_t = std::string("\"") + key + "\":true";
    const std::string pat_f = std::string("\"") + key + "\":false";
    const size_t pt = line.find(pat_t);
    if (pt != std::string::npos) {
        out = true;
        return true;
    }
    const size_t pf = line.find(pat_f);
    if (pf != std::string::npos) {
        out = false;
        return true;
    }
    return false;
}

static void fill_gens(SpecTelemetry &t, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        t.begin_step_at(1000u + i * 1000u);
        t.begin_plan(1u);
        (void)t.add_stream(0u, 0u, 1u, true, DraftSource::None, i + 1u);
        (void)t.complete_plain(0u, 1u, false, i + 1u);
        (void)t.finalize_step(nullptr, i + 1u, 0, 1500u + i * 1000u);
    }
}

struct Control {
    size_t summary_len = 0;
    uint32_t detail_chunks = 0;
    size_t lines = 0;
};

static Control measure_control() {
    Control c;
    SpecTelemetry probe;
    if (!probe.configure(true, 0xC0FFEEULL)) return c;
    fill_gens(probe, kMaxSlotGens + 1u);
    FILE *fp = std::tmpfile();
    if (!fp) return c;
    const bool ok = probe.emit_json(fp, kMaxSlotGens + 1u, EmitReason::Drain);
    const std::string all = read_tmp(fp);
    std::fclose(fp);
    if (!ok) return c;
    const Frames f = classify_output(all);
    c.lines = f.schema_lines.size();
    c.summary_len = f.summary_line.size();
    uint64_t dc = 0;
    if (get_u64(f.summary_line, "detail_chunks", dc)) c.detail_chunks = uint32_t(dc);
    return c;
}

struct Cookie {
    size_t fail_from = 0; // 1-based write callback call; 0 = never
    size_t partial_on_fail = 0;
    size_t accept_limit = ~size_t(0);
    size_t calls = 0;
    size_t offered = 0;
    size_t accepted = 0;
    std::string captured;
};

static ssize_t cookie_write(void *c, const char *buf, size_t len) {
    Cookie *k = static_cast<Cookie *>(c);
    ++k->calls;
    k->offered += len;
    if (k->fail_from && k->calls >= k->fail_from) {
        if (k->calls == k->fail_from && k->partial_on_fail > 0) {
            const size_t p = std::min(k->partial_on_fail, len);
            k->partial_on_fail = 0;
            k->captured.append(buf, p);
            k->accepted += p;
            return ssize_t(p);
        }
        errno = ENOSPC;
        return -1;
    }
    if (k->accepted >= k->accept_limit) {
        errno = ENOSPC;
        return -1;
    }
    const size_t room = k->accept_limit - k->accepted;
    const size_t take = std::min(len, room);
    if (take > 0) {
        k->captured.append(buf, take);
        k->accepted += take;
    }
    if (take < len) return ssize_t(take);
    return ssize_t(len);
}

static int cookie_close(void *) { return 0; }

static FILE *make_cookie(Cookie *k, bool buffered) {
    cookie_io_functions_t f{};
    f.write = cookie_write;
    f.close = cookie_close;
    FILE *fp = ::fopencookie(k, "w", f);
    if (!fp) return nullptr;
    if (!buffered) ::setvbuf(fp, nullptr, _IONBF, 0);
    return fp;
}

enum class EmitMode { MaybePeriodic, JsonPeriodic, JsonDrain, EmitDrain };

struct CookieResult {
    bool ok = false;
    OutputHealth health;
    DiagnosticSnapshot diag;
    DiagnosticSnapshot final_diag;
    SplitCensus split;
    uint64_t detail_attempted = 0;
    uint64_t detail_written = 0;
    uint64_t detail_dropped = 0;
    size_t calls = 0;
    size_t offered = 0;
    size_t accepted = 0;
    std::string captured;
    Frames frames;
};

static CookieResult run_cookie(uint64_t rid, EmitMode mode, size_t fail_from,
                               size_t partial_on_fail, bool buffered, size_t accept_limit = ~size_t(0)) {
    CookieResult r;
    SpecTelemetry t;
    CHECK(t.configure(true, rid));
    fill_gens(t, kMaxSlotGens + 1u);
    Cookie k;
    k.fail_from = fail_from;
    k.partial_on_fail = partial_on_fail;
    k.accept_limit = accept_limit;
    FILE *fp = make_cookie(&k, buffered);
    CHECK(fp != nullptr);
    if (!fp) return r;
    switch (mode) {
    case EmitMode::MaybePeriodic:
        r.ok = t.maybe_emit_periodic(fp, 128u);
        break;
    case EmitMode::JsonPeriodic:
        r.ok = t.emit_json(fp, kMaxSlotGens + 1u, EmitReason::Periodic);
        break;
    case EmitMode::JsonDrain:
        r.ok = t.emit_json(fp, kMaxSlotGens + 1u, EmitReason::Drain);
        break;
    case EmitMode::EmitDrain:
        r.ok = t.emit_drain(fp, kMaxSlotGens + 1u, true);
        break;
    }
    (void)std::fclose(fp);
    r.health = t.output_health();
    (void)t.diagnostics(r.diag);
    t.stop_output();
    (void)t.final_diagnostics(r.final_diag);
    r.split = t.split_census();
    r.detail_attempted = r.diag.detail_attempted;
    r.detail_written = r.diag.detail_written;
    r.detail_dropped = r.diag.detail_dropped;
    r.calls = k.calls;
    r.offered = k.offered;
    r.accepted = k.accepted;
    r.captured = k.captured;
    r.frames = classify_output(r.captured);
    return r;
}

static void check_ledger(const OutputHealth &h, const char *where) {
    if (!h.loss_consistent()) NOTE("ledger inconsistent at %s\n", where);
    CHECK(h.loss_consistent());
    CHECK(h.records_attempted == sat_add(h.records_written, h.dropped_records()));
    CHECK(h.bytes_attempted == sat_add(h.bytes_written, h.bytes_dropped));
}

static void check_diag_consistent(const DiagnosticSnapshot &s) {
    CHECK(s.loss_consistent());
    CHECK(s.records_attempted == sat_add(s.records_written, s.dropped_records()));
    CHECK(s.bytes_attempted == sat_add(s.bytes_written, s.bytes_dropped));
    CHECK(s.detail_attempted == sat_add(s.detail_written, s.detail_dropped));
    CHECK(s.accepted <= s.reached && s.reached <= s.proposed);
    CHECK(s.write_failures == 0u || s.failed);
    CHECK(s.split_end_written + s.split_end_missing <= s.split_aggregates);
    CHECK(s.split_summary_missing <= s.split_aggregates);
}

// ---------------------------------------------------------------------------
// T1: periodic vs terminal caller contract using deterministic FILE failures.
// ---------------------------------------------------------------------------
static void test_periodic_vs_terminal(const Control &ctl) {
    const size_t frames_expected = 2u + ctl.detail_chunks;

    // Healthy FILE controls: periodic and drain both fully delivered and true.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9010001ULL));
        fill_gens(t, kMaxSlotGens + 1u);
        FILE *fp = std::tmpfile();
        CHECK(fp != nullptr);
        const bool ok = t.maybe_emit_periodic(fp, 128u);
        const std::string out = read_tmp(fp);
        std::fclose(fp);
        const Frames f = classify_output(out);
        CHECK(ok);
        CHECK(f.summary == 1u && f.detail == ctl.detail_chunks && f.end == 1u);
        CHECK(t.split_census().aggregates == 1u && t.split_census().summary_missing == 0u);
        CHECK(t.split_census().end_written == 1u && t.split_census().end_missing == 0u);
        record_lines(f.schema_lines);
    }
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9010002ULL));
        fill_gens(t, kMaxSlotGens + 1u);
        FILE *fp = std::tmpfile();
        CHECK(fp != nullptr);
        const bool ok = t.emit_drain(fp, kMaxSlotGens + 1u, true);
        const std::string out = read_tmp(fp);
        std::fclose(fp);
        const Frames f = classify_output(out);
        CHECK(ok);
        CHECK(f.summary == 1u && f.detail == ctl.detail_chunks && f.end == 1u);
        DiagnosticSnapshot ds;
        CHECK(t.diagnostics(ds) && ds.drain_ok);
        t.stop_output();
        DiagnosticSnapshot fin;
        CHECK(t.final_diagnostics(fin) && fin.final && fin.drain_ok);
        record_lines(f.schema_lines);
    }

    // Healthy cookie controls: one write callback per frame for this payload.
    {
        const CookieResult r = run_cookie(0xD9010011ULL, EmitMode::MaybePeriodic, 0u, 0u, true);
        CHECK(r.ok);
        CHECK(r.calls == frames_expected);
        CHECK(r.frames.summary == 1u && r.frames.detail == ctl.detail_chunks &&
              r.frames.end == 1u);
        check_ledger(r.health, "cookie healthy periodic");
        check_diag_consistent(r.diag);
    }

    // Fail at the LAST frame (terminator): summary + all details delivered, end lost.
    {
        const CookieResult r =
            run_cookie(0xD9010012ULL, EmitMode::MaybePeriodic, frames_expected, 0u, true);
        // Periodic contract: summary delivered => true; detail/end loss is disclosed
        // by split census and the ledger, not by turning periodic into terminal failure.
        CHECK(r.ok);
        CHECK(r.frames.summary == 1u && r.frames.detail == ctl.detail_chunks &&
              r.frames.end == 0u);
        CHECK(r.split.aggregates == 1u && r.split.summary_missing == 0u);
        CHECK(r.split.end_written == 0u && r.split.end_missing == 1u);
        CHECK(r.health.records_attempted == frames_expected);
        CHECK(r.health.records_written == frames_expected - 1u);
        CHECK(r.health.write_failures == 1u && r.health.frames_dropped == 0u);
        check_ledger(r.health, "periodic missing end");
        CHECK(r.diag.split_end_missing == 1u && r.diag.split_end_written == 0u);
        check_diag_consistent(r.diag);
        CHECK(!r.final_diag.drain_ok);
    }
    {
        const CookieResult r =
            run_cookie(0xD9010013ULL, EmitMode::JsonPeriodic, frames_expected, 0u, true);
        CHECK(r.ok);
        CHECK(r.frames.summary == 1u && r.frames.detail == ctl.detail_chunks &&
              r.frames.end == 0u);
        CHECK(r.split.end_missing == 1u && r.split.end_written == 0u);
        check_ledger(r.health, "json periodic missing end");
    }
    // Same shape for terminal drain / emit_json(Drain): must be false, drain_ok false.
    {
        const CookieResult r =
            run_cookie(0xD9010014ULL, EmitMode::EmitDrain, frames_expected, 0u, true);
        CHECK(!r.ok);
        CHECK(r.frames.summary == 1u && r.frames.detail == ctl.detail_chunks &&
              r.frames.end == 0u);
        CHECK(r.split.end_missing == 1u && r.split.end_written == 0u);
        CHECK(!r.diag.drain_ok && !r.final_diag.drain_ok);
        CHECK(r.final_diag.final);
        check_ledger(r.health, "drain missing end");
        check_diag_consistent(r.diag);
    }
    {
        const CookieResult r =
            run_cookie(0xD9010015ULL, EmitMode::JsonDrain, frames_expected, 0u, true);
        CHECK(!r.ok);
        CHECK(r.frames.end == 0u && r.split.end_missing == 1u);
        check_ledger(r.health, "json drain missing end");
    }

    // Fail at the FIRST frame (summary): periodic and terminal both false.
    {
        const CookieResult r =
            run_cookie(0xD9010016ULL, EmitMode::MaybePeriodic, 1u, 0u, true);
        CHECK(!r.ok);
        CHECK(r.frames.summary == 0u && r.frames.detail == 0u && r.frames.end == 0u);
        CHECK(r.split.aggregates == 1u && r.split.summary_missing == 1u);
        CHECK(r.split.end_missing == 1u && r.split.end_written == 0u);
        CHECK(r.health.records_attempted == frames_expected);
        CHECK(r.health.records_written == 0u &&
              r.health.write_failures == frames_expected);
        CHECK(r.detail_attempted == ctl.detail_chunks && r.detail_written == 0u &&
              r.detail_dropped == ctl.detail_chunks);
        check_ledger(r.health, "periodic missing all");
        check_diag_consistent(r.diag);
    }
    {
        const CookieResult r =
            run_cookie(0xD9010017ULL, EmitMode::EmitDrain, 1u, 0u, true);
        CHECK(!r.ok);
        CHECK(r.split.summary_missing == 1u && r.split.end_missing == 1u);
        CHECK(!r.diag.drain_ok && !r.final_diag.drain_ok);
        check_ledger(r.health, "drain missing all");
    }

    // Fail at the FIRST detail frame and in the middle: summary delivered => periodic true.
    {
        const CookieResult r =
            run_cookie(0xD9010018ULL, EmitMode::MaybePeriodic, 2u, 0u, true);
        CHECK(r.ok);
        CHECK(r.frames.summary == 1u && r.frames.detail == 0u && r.frames.end == 0u);
        CHECK(r.split.summary_missing == 0u && r.split.end_missing == 1u);
        CHECK(r.detail_attempted == ctl.detail_chunks && r.detail_written == 0u &&
              r.detail_dropped == ctl.detail_chunks);
        check_ledger(r.health, "periodic first detail fail");
    }
    {
        const size_t fail_call = 1u + 1u + 100u;
        const CookieResult r =
            run_cookie(0xD9010019ULL, EmitMode::MaybePeriodic, fail_call, 0u, true);
        CHECK(r.ok);
        CHECK(r.frames.summary == 1u && r.frames.detail == 100u && r.frames.end == 0u);
        CHECK(r.split.summary_missing == 0u && r.split.end_missing == 1u);
        CHECK(r.detail_attempted == ctl.detail_chunks && r.detail_written == 100u &&
              r.detail_dropped == ctl.detail_chunks - 100u);
        check_ledger(r.health, "periodic mid detail fail");
    }
    {
        const CookieResult r =
            run_cookie(0xD9010020ULL, EmitMode::EmitDrain, 2u, 0u, true);
        CHECK(!r.ok);
        CHECK(r.frames.summary == 1u && r.frames.detail == 0u && r.frames.end == 0u);
        CHECK(r.split.summary_missing == 0u && r.split.end_missing == 1u);
        CHECK(!r.diag.drain_ok && !r.final_diag.drain_ok);
        check_ledger(r.health, "drain first detail fail");
    }
}

// ---------------------------------------------------------------------------
// T2: endpoint transitions, descriptor ownership, aliases, terminal snapshots.
// ---------------------------------------------------------------------------
static void test_endpoints_and_aliases() {
    static const char frame[] = "{\"schema\":\"host.serialize.v1\",\"i\":1}\n";
    const size_t flen = sizeof(frame) - 1u;

    // Fresh start, self alias, dup alias, rejected invalid restarts.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9020001ULL));
        int good[2], bad[2], blocked[2], second[2];
        CHECK(make_seqpacket(good));
        CHECK(::pipe2(bad, O_NONBLOCK | O_CLOEXEC) == 0);
        CHECK(::socketpair(AF_UNIX, SOCK_SEQPACKET, 0, blocked) == 0);
        CHECK(make_seqpacket(second));
        CHECK(t.start_output_fd(good[1]));
        CHECK((::fcntl(good[1], F_GETFD) & FD_CLOEXEC) != 0);
        CHECK(t.emit_raw_frame(frame, flen));
        const OutputHealth h1 = t.output_health();
        CHECK(h1.configured && h1.active && h1.exclusive_owner && !h1.failed);
        CHECK(h1.records_attempted == 1u && h1.records_written == 1u &&
              h1.bytes_written == flen);
        check_ledger(h1, "fresh sink");

        const int blocked_fl = ::fcntl(blocked[1], F_GETFL);
        const int blocked_fd = ::fcntl(blocked[1], F_GETFD);
        CHECK(!t.start_output_fd(blocked[1]));
        CHECK(::fcntl(blocked[1], F_GETFL) == blocked_fl);
        CHECK(::fcntl(blocked[1], F_GETFD) == blocked_fd);
        CHECK(::fcntl(good[1], F_GETFD) >= 0);
        OutputHealth h2 = t.output_health();
        CHECK(h2.active && h2.configured && !h2.failed && h2.error_errno == 0);
        CHECK(h2.records_attempted == 1u && h2.records_written == 1u);

        // Rejected pipe (EEXIST/type etc.) must preserve live sink and ledger.
        CHECK(!t.start_output_fd(bad[1]));
        CHECK(::fcntl(good[1], F_GETFD) >= 0 && ::fcntl(bad[1], F_GETFD) >= 0);
        h2 = t.output_health();
        CHECK(h2.records_attempted == 1u && h2.records_written == 1u &&
              h2.loss_consistent());
        check_ledger(h2, "active rejected pipe");

        // Self-fd restart is refused without closing or resetting.
        CHECK(!t.start_output_fd(good[1]));
        CHECK(::fcntl(good[1], F_GETFD) >= 0);
        h2 = t.output_health();
        CHECK(h2.active && h2.configured && h2.records_written == 1u &&
              h2.loss_consistent());
        CHECK(t.emit_raw_frame(frame, flen));
        CHECK(t.output_health().records_written == 2u);

        // Borrowed dup alias is refused without touching either descriptor.
        const int dupw = ::dup(good[1]);
        CHECK(dupw >= 3);
        if (dupw >= 3) {
            CHECK(!t.start_output_fd(dupw));
            CHECK(::fcntl(dupw, F_GETFD) >= 0 && ::fcntl(good[1], F_GETFD) >= 0);
            const OutputHealth h3 = t.output_health();
            CHECK(h3.active && h3.records_written == 2u &&
                  h3.records_attempted == 2u && h3.loss_consistent());
            CHECK(t.emit_raw_frame(frame, flen));
            CHECK(t.output_health().records_written == 3u);
            CHECK(::close(dupw) == 0);
        }

        // Real restart to a different valid endpoint closes old once, resets ledger.
        CHECK(t.start_output_fd(second[1]));
        CHECK(::fcntl(good[1], F_GETFD) < 0 && errno == EBADF);
        const OutputHealth fresh = t.output_health();
        CHECK(fresh.configured && fresh.active && fresh.exclusive_owner && !fresh.failed);
        CHECK(fresh.records_attempted == 0u && fresh.records_written == 0u &&
              fresh.bytes_attempted == 0u && fresh.error_errno == 0);
        DiagnosticSnapshot reopened;
        CHECK(t.diagnostics(reopened) && !reopened.final && !reopened.drain_ok);
        CHECK(t.emit_raw_frame(frame, flen));
        CHECK(t.output_health().records_written == 1u);
        t.stop_output();
        CHECK(::fcntl(second[1], F_GETFD) < 0 && errno == EBADF);
        // Repeated stop is a no-op even if the fd number was reused by a new file.
        int reused[2];
        CHECK(::pipe2(reused, O_NONBLOCK | O_CLOEXEC) == 0);
        const bool reused_number = reused[0] == second[1] || reused[1] == second[1];
        t.stop_output();
        if (reused_number) CHECK(::fcntl(second[1], F_GETFD) >= 0);
        CHECK(::close(reused[0]) == 0 && ::close(reused[1]) == 0);
        ::close(good[0]);
        ::close(second[0]);
        ::close(bad[0]);
        ::close(bad[1]);
        ::close(blocked[0]);
        ::close(blocked[1]);
    }

    // Post-final rejected restart after a successful sink preserves one view.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9020002ULL));
        int good[2], bad[2];
        CHECK(make_seqpacket(good));
        CHECK(::pipe2(bad, O_NONBLOCK | O_CLOEXEC) == 0);
        CHECK(t.start_output_fd(good[1]));
        CHECK(t.emit_raw_frame(frame, flen));
        t.stop_output();
        DiagnosticSnapshot before;
        CHECK(t.final_diagnostics(before) && before.final && before.records_written == 1u);
        CHECK(!t.start_output_fd(bad[1]));
        const OutputHealth h = t.output_health();
        DiagnosticSnapshot after;
        CHECK(t.final_diagnostics(after) && after.final);
        CHECK(h.configured && !h.active && h.records_written == 1u &&
              h.records_attempted == 1u && h.loss_consistent());
        CHECK(after.records_written == 1u && after.records_attempted == 1u &&
              after.error_errno == before.error_errno &&
              after.post_final_publishes == 0u);
        CHECK(::fcntl(bad[1], F_GETFD) >= 0);
        ::close(good[0]);
        ::close(bad[0]);
        ::close(bad[1]);
    }

    // Post-final rejected restart on a never-configured sink must not split the view.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9020003ULL));
        int bad[2], bad2[2];
        CHECK(::pipe2(bad, O_NONBLOCK | O_CLOEXEC) == 0);
        CHECK(::pipe2(bad2, O_NONBLOCK | O_CLOEXEC) == 0);
        CHECK(!t.start_output_fd(bad[1])); // EINVAL (pipe)
        const OutputHealth h0 = t.output_health();
        CHECK(h0.error_errno == EINVAL && !h0.configured);
        t.stop_output();
        DiagnosticSnapshot f0;
        CHECK(t.final_diagnostics(f0) && f0.final && f0.error_errno == EINVAL);
        CHECK(!t.start_output_fd(bad2[0])); // EBADF (read end of pipe)
        const OutputHealth h1 = t.output_health();
        DiagnosticSnapshot f1;
        CHECK(t.diagnostics(f1) && f1.final);
        CHECK(h1.error_errno == f1.error_errno);
        CHECK(f1.error_errno == EINVAL);
        ::close(bad[0]);
        ::close(bad[1]);
        ::close(bad2[0]);
        ::close(bad2[1]);
    }
    {
        // Simpler variant: configure, finalize without ever starting, reject a start.
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9020004ULL));
        t.stop_output();
        DiagnosticSnapshot f0;
        CHECK(t.final_diagnostics(f0) && f0.final && f0.error_errno == 0);
        int bad[2];
        CHECK(::pipe2(bad, O_NONBLOCK | O_CLOEXEC) == 0);
        CHECK(!t.start_output_fd(bad[1]));
        DiagnosticSnapshot f1;
        CHECK(t.diagnostics(f1) && f1.final);
        CHECK(t.output_health().error_errno == f1.error_errno);
        CHECK(f1.error_errno == 0);
        ::close(bad[0]);
        ::close(bad[1]);
    }

    // Successful start after terminal reopens the terminal state.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9020005ULL));
        int p[2], q[2];
        CHECK(make_seqpacket(p));
        CHECK(make_seqpacket(q));
        CHECK(t.start_output_fd(p[1]));
        CHECK(t.emit_raw_frame(frame, flen));
        t.stop_output();
        CHECK(::fcntl(p[1], F_GETFD) < 0);
        DiagnosticSnapshot f0;
        CHECK(t.final_diagnostics(f0) && f0.final && f0.records_written == 1u);
        CHECK(t.start_output_fd(q[1]));
        DiagnosticSnapshot reopened;
        CHECK(t.diagnostics(reopened) && !reopened.final && !reopened.drain_ok &&
              reopened.post_final_publishes == 0u && reopened.records_attempted == 0u);
        CHECK(t.emit_raw_frame(frame, flen));
        CHECK(t.output_health().records_written == 1u);
        t.stop_output();
        CHECK(::fcntl(q[1], F_GETFD) < 0);
        ::close(p[0]);
        ::close(q[0]);
    }

    // A rejected restart must preserve failed-sink evidence and its ledger.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9020007ULL));
        int p[2], bad[2];
        CHECK(make_seqpacket(p));
        CHECK(::pipe2(bad, O_NONBLOCK | O_CLOEXEC) == 0);
        CHECK(t.start_output_fd(p[1]));
        CHECK(::close(p[0]) == 0); // peer gone: next send fails EPIPE
        CHECK(!t.emit_raw_frame(frame, flen));
        const OutputHealth failed = t.output_health();
        CHECK(failed.failed && failed.error_errno == EPIPE &&
              failed.records_attempted == 1u && failed.write_failures == 1u);
        CHECK(!t.start_output_fd(bad[1]));
        const OutputHealth after = t.output_health();
        CHECK(after.failed && after.error_errno == EPIPE && after.active &&
              after.records_attempted == failed.records_attempted &&
              after.records_written == failed.records_written &&
              after.write_failures == failed.write_failures &&
              after.bytes_dropped == failed.bytes_dropped && after.loss_consistent());
        CHECK(::fcntl(p[1], F_GETFD) >= 0 && ::fcntl(bad[1], F_GETFD) >= 0);
        t.stop_output();
        CHECK(::fcntl(p[1], F_GETFD) < 0);
        ::close(bad[0]);
        ::close(bad[1]);
    }

    // Peer endpoint transition: contract asks caller not to hand over the peer;
    // if accepted it must fail closed on writes (never silently succeed).
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9020006ULL));
        int p[2];
        CHECK(make_seqpacket(p));
        CHECK(t.start_output_fd(p[1]));
        CHECK(t.emit_raw_frame(frame, flen));
        const bool peer_accepted = t.start_output_fd(p[0]);
        NOTE("note: peer endpoint restart accepted=%d\n", int(peer_accepted));
        if (peer_accepted) {
            CHECK(!t.emit_raw_frame(frame, flen));
            const OutputHealth h = t.output_health();
            CHECK(h.failed && h.error_errno != 0);
        }
        t.stop_output();
        ::close(p[0]);
        ::close(p[1]);
    }
}

// ---------------------------------------------------------------------------
// T3: send saturation, split prefix shapes, first/last partial, full delivery.
// ---------------------------------------------------------------------------
static void test_saturation_and_partial(const Control &ctl) {
    // Fully blocked socket: step and inline drain drop whole frames, fail closed.
    {
        int p[2];
        CHECK(make_seqpacket(p, 4096));
        char fillbuf[1024];
        std::memset(fillbuf, 'x', sizeof(fillbuf));
        while (::send(p[1], fillbuf, sizeof(fillbuf), MSG_DONTWAIT | MSG_NOSIGNAL) ==
               ssize_t(sizeof(fillbuf))) {}
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9030001ULL));
        CHECK(t.start_output_fd(p[1]));
        for (uint32_t i = 0; i < 3u; ++i) {
            t.begin_step_at(1000u + i * 1000u);
            t.begin_plan(1u);
            CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
            CHECK(t.complete_plain(0u, 1u, false, 1u));
            CHECK(!t.finalize_step_queued(i + 1u, 0, 1500u + i * 1000u));
        }
        const bool drained = t.emit_drain_queued(3u, true);
        CHECK(!drained);
        DiagnosticSnapshot snap;
        CHECK(t.diagnostics(snap) && !snap.drain_ok);
        check_diag_consistent(snap);
        CHECK(snap.split_aggregates == 0u); // drain inline aggregate dropped
        t.stop_output();
        DiagnosticSnapshot fin;
        CHECK(t.final_diagnostics(fin) && fin.final && !fin.drain_ok && fin.loss_consistent());
        const OutputHealth h = t.output_health();
        CHECK(h.records_attempted == 4u && h.records_written == 0u &&
              h.frames_dropped == 4u && h.write_failures == 0u);
        check_ledger(h, "fully blocked");
        CHECK(drain_now(p[0]).size() > 0u); // dummy only
        ::close(p[0]);
    }

    // Socket split-drain saturation sweep. Filter dummy 'x' packets out; a
    // complete drain is true only when summary + every detail + terminator arrive.
    bool saw_summary_no_end = false;
    for (size_t free_packets = 0; free_packets <= 6u; ++free_packets) {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9031000ULL + free_packets));
        fill_gens(t, kMaxSlotGens + 1u);
        int p[2];
        CHECK(make_seqpacket(p));
        CHECK(t.start_output_fd(p[1]));
        const std::string dummy(ctl.summary_len + 16u, 'x');
        size_t filled = 0;
        for (;;) {
            const ssize_t w = ::send(p[1], dummy.data(), dummy.size(),
                                     MSG_DONTWAIT | MSG_NOSIGNAL);
            if (w == ssize_t(dummy.size())) {
                ++filled;
                continue;
            }
            break;
        }
        for (size_t i = 0; i < free_packets && i < filled; ++i) {
            char buf[70000];
            (void)::recv(p[0], buf, sizeof(buf), 0);
        }
        const bool drained = t.emit_drain_queued(kMaxSlotGens + 1u, true);
        const Frames f = drain_socket_frames(p[0]);
        const bool complete = f.summary == 1u && f.detail == ctl.detail_chunks &&
                              f.end == 1u;
        CHECK(drained == complete);
        DiagnosticSnapshot snap;
        CHECK(t.diagnostics(snap));
        CHECK(snap.drain_ok == drained);
        check_diag_consistent(snap);
        const SplitCensus sc = t.split_census();
        CHECK(sc.aggregates == 1u);
        CHECK(sc.summary_missing == (f.summary == 0u ? 1u : 0u));
        CHECK(sc.end_written == (f.end == 1u ? 1u : 0u));
        CHECK(sc.end_missing == (f.end == 0u ? 1u : 0u));
        if (f.summary == 1u && f.end == 0u) saw_summary_no_end = true;
        if (f.end == 1u) {
            uint64_t dc = 0, sent = 0, dropped = 0;
            bool summary_written = false;
            CHECK(get_u64(f.end_line, "detail_chunks", dc));
            CHECK(get_u64(f.end_line, "detail_sent", sent));
            CHECK(get_u64(f.end_line, "detail_dropped", dropped));
            CHECK(get_bool(f.end_line, "summary_written", summary_written));
            CHECK(dc == ctl.detail_chunks);
            CHECK(sent == f.detail);
            CHECK(dropped == ctl.detail_chunks - f.detail);
            CHECK(summary_written == (f.summary == 1u));
        }
        CHECK(t.output_health().loss_consistent());
        record_lines(f.schema_lines);
        t.stop_output();
        DiagnosticSnapshot fin;
        CHECK(t.final_diagnostics(fin) && fin.final && fin.drain_ok == drained &&
              fin.loss_consistent());
        ::close(p[0]);
        NOTE("sweep free=%zu filled=%zu frames{sum=%zu,detail=%zu,end=%zu} drained=%d complete=%d sc{agg=%llu,sm=%llu,ew=%llu,em=%llu}\n",
             free_packets, filled, f.summary, f.detail, f.end, int(drained), int(complete),
             (unsigned long long)sc.aggregates,
             (unsigned long long)sc.summary_missing,
             (unsigned long long)sc.end_written, (unsigned long long)sc.end_missing);
    }
    CHECK(saw_summary_no_end);

    // Full split-aggregate delivery over a socket must be true and complete.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9030002ULL));
        fill_gens(t, kMaxSlotGens + 1u);
        int p[2];
        CHECK(make_seqpacket(p, 1 << 20));
        CHECK(t.start_output_fd(p[1]));
        const bool drained = t.emit_drain_queued(kMaxSlotGens + 1u, true);
        const std::string out = drain_now(p[0]);
        const Frames f = classify_output(out);
        const bool complete = f.summary == 1u && f.detail == ctl.detail_chunks &&
                              f.end == 1u;
        CHECK(drained && complete);
        DiagnosticSnapshot snap;
        CHECK(t.diagnostics(snap) && snap.drain_ok);
        check_diag_consistent(snap);
        CHECK(t.split_census().aggregates == 1u &&
              t.split_census().summary_missing == 0u &&
              t.split_census().end_written == 1u &&
              t.split_census().end_missing == 0u);
        CHECK(snap.detail_attempted == ctl.detail_chunks &&
              snap.detail_written == ctl.detail_chunks &&
              snap.detail_dropped == 0u);
        record_lines(f.schema_lines);
        t.stop_output();
        DiagnosticSnapshot fin;
        CHECK(t.final_diagnostics(fin) && fin.final && fin.drain_ok && fin.loss_consistent());
        ::close(p[0]);
    }
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9030003ULL));
        fill_gens(t, kMaxSlotGens + 1u);
        int p[2];
        CHECK(make_seqpacket(p, 1 << 20));
        CHECK(t.start_output_fd(p[1]));
        const bool ok = t.maybe_emit_periodic_queued(128u);
        const std::string out = drain_now(p[0]);
        const Frames f = classify_output(out);
        const bool complete = f.summary == 1u && f.detail == ctl.detail_chunks &&
                              f.end == 1u;
        CHECK(ok && complete);
        CHECK(t.split_census().aggregates == 1u &&
              t.split_census().end_written == 1u &&
              t.split_census().end_missing == 0u);
        record_lines(f.schema_lines);
        t.stop_output();
        ::close(p[0]);
    }

    // Original-test scenario: bounded socket periodic split, summary delivered,
    // detail/end dropped. Periodic returns summary delivery (true), losses disclosed.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9030004ULL));
        fill_gens(t, kMaxSlotGens + 1u);
        int p[2];
        CHECK(make_seqpacket(p, 4096));
        CHECK(t.start_output_fd(p[1]));
        const bool ok = t.maybe_emit_periodic_queued(128u);
        const std::string out = drain_now(p[0]);
        const Frames f = classify_output(out);
        NOTE("periodic bounded frames{sum=%zu,detail=%zu,end=%zu} ok=%d\n",
             f.summary, f.detail, f.end, int(ok));
        CHECK(f.summary == 1u);
        CHECK(f.end == 0u);
        CHECK(ok);
        CHECK(t.split_census().aggregates == 1u &&
              t.split_census().summary_missing == 0u &&
              t.split_census().end_written == 0u &&
              t.split_census().end_missing == 1u);
        CHECK(t.output_health().frames_dropped > 0u &&
              t.output_health().loss_consistent());
        record_lines(f.schema_lines);
        t.stop_output();
        ::close(p[0]);
    }

    // FILE* partial flush accounting: demonstrate conservative buffered behaviour
    // (documented observation) and exact unbuffered control.
    {
        CookieResult healthy =
            run_cookie(0xD9030005ULL, EmitMode::EmitDrain, 0u, 0u, true);
        CHECK(healthy.ok);
        const size_t total = healthy.accepted;
        CHECK(total > 10u && healthy.health.bytes_attempted == total);

        CookieResult buffered =
            run_cookie(0xD9030005ULL, EmitMode::EmitDrain, 0u, 0u, true, total - 5u);
        CHECK(!buffered.ok);
        CHECK(buffered.accepted == total - 5u);
        CHECK(buffered.health.failed && buffered.health.write_failures == 1u);
        CHECK(buffered.health.records_attempted == 2u + ctl.detail_chunks);
        CHECK(buffered.health.records_written == 1u + ctl.detail_chunks);
        check_ledger(buffered.health, "buffered file partial");
        NOTE("file-partial buffered: cookie_accepted=%zu bytes_written=%llu bytes_dropped=%llu partial=%llu\n",
             buffered.accepted, (unsigned long long)buffered.health.bytes_written,
             (unsigned long long)buffered.health.bytes_dropped,
             (unsigned long long)buffered.health.partial_messages);

        CookieResult unbuffered =
            run_cookie(0xD9030005ULL, EmitMode::EmitDrain, 0u, 0u, false, total - 5u);
        CHECK(!unbuffered.ok);
        CHECK(unbuffered.accepted == total - 5u);
        check_ledger(unbuffered.health, "unbuffered file partial");
        NOTE("file-partial unbuffered: cookie_accepted=%zu bytes_written=%llu bytes_dropped=%llu partial=%llu\n",
             unbuffered.accepted, (unsigned long long)unbuffered.health.bytes_written,
             (unsigned long long)unbuffered.health.bytes_dropped,
             (unsigned long long)unbuffered.health.partial_messages);
        CHECK(unbuffered.health.bytes_written == unbuffered.accepted);
        CHECK(unbuffered.health.partial_messages == 1u);
    }
}

// ---------------------------------------------------------------------------
// T4: drain idempotency and restart reset of terminal state.
// ---------------------------------------------------------------------------
static void test_drain_idempotency(const Control &ctl) {
    // FILE* full drain: second call is refused without emitting/publishing.
    {
        CookieResult first =
            run_cookie(0xD9040001ULL, EmitMode::EmitDrain, 0u, 0u, true);
        CHECK(first.ok);
        CHECK(first.frames.summary == 1u && first.frames.detail == ctl.detail_chunks &&
              first.frames.end == 1u);
        CHECK(first.diag.drain_ok && first.final_diag.drain_ok);

        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9040002ULL));
        fill_gens(t, kMaxSlotGens + 1u);
        Cookie k;
        FILE *fp = make_cookie(&k, true);
        CHECK(fp != nullptr);
        const bool d1 = t.emit_drain(fp, kMaxSlotGens + 1u, true);
        CHECK(d1);
        const size_t accepted1 = k.accepted;
        const size_t calls1 = k.calls;
        DiagnosticSnapshot s1;
        CHECK(t.diagnostics(s1) && s1.drain_ok);
        const uint64_t version1 = s1.version;
        const bool d2 = t.emit_drain(fp, kMaxSlotGens + 1u, true);
        CHECK(!d2);
        CHECK(k.accepted == accepted1 && k.calls == calls1);
        DiagnosticSnapshot s2;
        CHECK(t.diagnostics(s2) && s2.drain_ok && s2.version == version1);
        (void)std::fclose(fp);
        t.stop_output();
        DiagnosticSnapshot fin;
        CHECK(t.final_diagnostics(fin) && fin.final && fin.drain_ok);
    }

    // Socket split drain (small buffer -> partial): second call is refused, no bytes.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9040003ULL));
        fill_gens(t, kMaxSlotGens + 1u);
        int p[2];
        CHECK(make_seqpacket(p, 4096));
        CHECK(t.start_output_fd(p[1]));
        const bool d1 = t.emit_drain_queued(kMaxSlotGens + 1u, true);
        const Frames f = classify_output(drain_now(p[0]));
        const bool complete = f.summary == 1u && f.detail == ctl.detail_chunks &&
                              f.end == 1u;
        CHECK(d1 == complete);
        DiagnosticSnapshot s1;
        CHECK(t.diagnostics(s1) && s1.drain_ok == d1);
        const uint64_t aggs = t.split_census().aggregates;
        const bool d2 = t.emit_drain_queued(kMaxSlotGens + 1u, true);
        CHECK(!d2);
        CHECK(drain_now(p[0]).empty());
        CHECK(t.split_census().aggregates == aggs);
        DiagnosticSnapshot s2;
        CHECK(t.diagnostics(s2) && s2.drain_ok == d1);
        t.stop_output();
        DiagnosticSnapshot fin;
        CHECK(t.final_diagnostics(fin) && fin.final && fin.drain_ok == d1 &&
              fin.loss_consistent());
        ::close(p[0]);
    }

    // Successful restart resets drain_emitted/written and reopens delivery.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9040004ULL));
        int a[2], b[2];
        CHECK(make_seqpacket(a));
        CHECK(make_seqpacket(b));
        CHECK(t.start_output_fd(a[1]));
        t.begin_step_at(1000u);
        t.begin_plan(1u);
        CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
        CHECK(t.complete_plain(0u, 1u, false, 1u));
        CHECK(t.finalize_step_queued(1u, 0, 2000u));
        const bool d1 = t.emit_drain_queued(1u, true);
        CHECK(d1);
        CHECK(!t.emit_drain_queued(1u, true));
        CHECK(t.start_output_fd(b[1]));
        DiagnosticSnapshot reopened;
        CHECK(t.diagnostics(reopened) && !reopened.drain_ok && !reopened.final);
        t.begin_step_at(3000u);
        t.begin_plan(1u);
        CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
        CHECK(t.complete_plain(0u, 1u, false, 1u));
        CHECK(t.finalize_step_queued(2u, 0, 4000u));
        CHECK(t.emit_drain_queued(2u, true));
        t.stop_output();
        DiagnosticSnapshot fin;
        CHECK(t.final_diagnostics(fin) && fin.final && fin.drain_ok);
        ::close(a[0]);
        ::close(b[0]);
    }
}

// ---------------------------------------------------------------------------
// T5: concurrent diagnostic readers during steps, periodic, and drain.
// ---------------------------------------------------------------------------
static void test_concurrent_diag_reader(const Control &ctl) {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xD9050001ULL));
    fill_gens(t, kMaxSlotGens + 1u);
    int p[2];
    CHECK(make_seqpacket(p, 4096));
    CHECK(t.start_output_fd(p[1]));

    std::atomic<bool> stop{false};
    std::atomic<bool> started{false};
    std::atomic<bool> bad{false};
    std::atomic<uint64_t> ok_reads{0};
    std::thread reader([&] {
        DiagnosticSnapshot prev;
        bool have_prev = false;
        started.store(true, std::memory_order_release);
        while (!stop.load(std::memory_order_acquire)) {
            DiagnosticSnapshot s;
            if (!t.diagnostics(s)) continue;
            ++ok_reads;
            if (!s.loss_consistent()) bad.store(true);
            if (s.records_attempted != sat_add(s.records_written, s.dropped_records()))
                bad.store(true);
            if (s.bytes_attempted != sat_add(s.bytes_written, s.bytes_dropped))
                bad.store(true);
            if (s.detail_attempted != sat_add(s.detail_written, s.detail_dropped))
                bad.store(true);
            if (s.partial_messages > s.write_failures) bad.store(true);
            if (s.write_failures && !s.failed) bad.store(true);
            if (s.accepted > s.reached || s.reached > s.proposed) bad.store(true);
            if (s.split_end_written + s.split_end_missing > s.split_aggregates)
                bad.store(true);
            if (s.split_summary_missing > s.split_aggregates) bad.store(true);
            if (have_prev) {
                if (s.version < prev.version) bad.store(true);
                if (s.steps < prev.steps || s.proposed < prev.proposed ||
                    s.accepted < prev.accepted || s.committed < prev.committed)
                    bad.store(true);
                if (s.records_attempted < prev.records_attempted ||
                    s.records_written < prev.records_written ||
                    s.dropped_records() < prev.dropped_records() ||
                    s.post_final_publishes < prev.post_final_publishes)
                    bad.store(true);
                if (prev.failed && !s.failed) bad.store(true);
            }
            prev = s;
            have_prev = true;
        }
    });
    while (!started.load(std::memory_order_acquire)) std::this_thread::yield();
    uint64_t steps = kMaxSlotGens + 1u;
    for (uint32_t i = 0; i < 300u; ++i) {
        ++steps;
        t.begin_step_at(2'000'000u + i * 1000u);
        t.begin_plan(1u);
        CHECK(t.add_stream(i % 8u, 0u, 1u, true, DraftSource::None, 1u));
        CHECK(t.complete_plain(i % 8u, 1u, false, 1u));
        (void)t.finalize_step_queued(steps, 0, 2'500'000u + i * 1000u);
        if ((steps % kEmitEverySteps) == 0u) (void)t.maybe_emit_periodic_queued(steps);
        if ((i % 16u) == 0u) std::this_thread::yield();
    }
    // Discard previous buffered frames so the drain's own prefix is classified alone.
    (void)drain_now(p[0]);
    const SplitCensus before_sc = t.split_census();
    const bool drained = t.emit_drain_queued(steps, true);
    const Frames f = classify_output(drain_now(p[0]));
    uint64_t dc = 0;
    if (f.summary == 1u) {
        CHECK(get_u64(f.summary_line, "detail_chunks", dc));
    } else if (f.end == 1u) {
        CHECK(get_u64(f.end_line, "detail_chunks", dc));
    }
    const bool complete = dc > 0u && f.summary == 1u && f.end == 1u &&
                          f.detail == size_t(dc);
    CHECK(drained == complete);
    if (f.summary == 1u) CHECK(dc >= ctl.detail_chunks);
    DiagnosticSnapshot mid;
    CHECK(t.diagnostics(mid) && mid.drain_ok == drained);
    check_diag_consistent(mid);
    const SplitCensus after_sc = t.split_census();
    CHECK(after_sc.aggregates == before_sc.aggregates + 1u);
    CHECK(after_sc.summary_missing ==
          before_sc.summary_missing + (f.summary == 0u ? 1u : 0u));
    CHECK(after_sc.end_written == before_sc.end_written + (f.end == 1u ? 1u : 0u));
    CHECK(after_sc.end_missing == before_sc.end_missing + (f.end == 0u ? 1u : 0u));
    record_lines(f.schema_lines);
    stop.store(true, std::memory_order_release);
    reader.join();
    CHECK(!bad.load());
    CHECK(ok_reads.load() > 0u);
    t.stop_output();
    DiagnosticSnapshot fin;
    CHECK(t.final_diagnostics(fin) && fin.final && fin.drain_ok == drained &&
          fin.loss_consistent());
    CHECK(drain_now(p[0]).empty());
    ::close(p[0]);
}

// ---------------------------------------------------------------------------
// T6: concurrent socket reader + drain verdict/labels exactness across trials.
// ---------------------------------------------------------------------------
static void test_concurrent_socket_reader(const Control &ctl) {
    for (uint32_t trial = 0; trial < 12u; ++trial) {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xD9060000ULL + trial));
        fill_gens(t, kMaxSlotGens + 1u);
        int p[2];
        CHECK(make_seqpacket(p, 4096));
        CHECK(t.start_output_fd(p[1]));
        std::atomic<bool> stop{false};
        std::string got;
        std::thread reader([&] {
            char buf[70000];
            while (!stop.load(std::memory_order_relaxed)) {
                const ssize_t n = ::recv(p[0], buf, sizeof(buf), 0);
                if (n > 0) {
                    got.append(buf, size_t(n));
                    continue;
                }
                if (n < 0 && errno == EINTR) continue;
                if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                    std::this_thread::yield();
                    continue;
                }
                break;
            }
        });
        const bool drained = t.emit_drain_queued(kMaxSlotGens + 1u, true);
        stop.store(true, std::memory_order_release);
        reader.join();
        got += drain_now(p[0]);
        const Frames f = classify_output(got);
        const bool complete = f.summary == 1u && f.detail == ctl.detail_chunks &&
                              f.end == 1u;
        CHECK(drained == complete);
        DiagnosticSnapshot snap;
        CHECK(t.diagnostics(snap) && snap.drain_ok == drained);
        check_diag_consistent(snap);
        const SplitCensus sc = t.split_census();
        CHECK(sc.aggregates == 1u);
        CHECK(sc.summary_missing == (f.summary == 0u ? 1u : 0u));
        CHECK(sc.end_written == (f.end == 1u ? 1u : 0u));
        CHECK(sc.end_missing == (f.end == 0u ? 1u : 0u));
        if (f.end == 1u) {
            uint64_t dc = 0, sent = 0, dropped = 0;
            bool summary_written = false;
            CHECK(get_u64(f.end_line, "detail_chunks", dc));
            CHECK(get_u64(f.end_line, "detail_sent", sent));
            CHECK(get_u64(f.end_line, "detail_dropped", dropped));
            CHECK(get_bool(f.end_line, "summary_written", summary_written));
            CHECK(dc == ctl.detail_chunks);
            CHECK(sent == f.detail);
            CHECK(dropped == ctl.detail_chunks - f.detail);
            CHECK(summary_written == (f.summary == 1u));
        }
        // Detail indices delivered must be strictly increasing and in range.
        uint64_t prev_idx = 0;
        bool have_idx = false;
        for (const auto &l : f.schema_lines) {
            if (l.find("\"event\":\"aggregate_detail\"") == std::string::npos) continue;
            uint64_t idx = 0, total = 0;
            CHECK(get_u64(l, "detail_index", idx));
            CHECK(get_u64(l, "detail_total", total));
            CHECK(total == ctl.detail_chunks && idx < total);
            if (have_idx) CHECK(idx > prev_idx);
            prev_idx = idx;
            have_idx = true;
        }
        CHECK(t.output_health().loss_consistent());
        record_lines(f.schema_lines);
        t.stop_output();
        DiagnosticSnapshot fin;
        CHECK(t.final_diagnostics(fin) && fin.final && fin.drain_ok == drained &&
              fin.loss_consistent());
        ::close(p[0]);
    }
}

// Empty non-emitting steps keep refused/orphan census and diagnostics.
static void test_empty_step_census_preserved() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xD9080001ULL));
    t.begin_step_at(1000u);
    t.begin_plan(1u);
    CHECK(!t.add_stream(kMaxSlots, 2u, 3u, true, DraftSource::DSpine2, 1u));
    const VerifyObservation orphan{1u, 1u, 2u, 2u, 0u, StreamOutcome::AllAccepted,
                                   StopReason::None};
    CHECK(!t.complete_stream(77u, orphan, false, 1u));
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    CHECK(!t.finalize_step(fp, 1u, 0, 2000u));
    CHECK(read_tmp(fp).empty());
    std::fclose(fp);
    CHECK(t.total_stats().steps == 0u && t.total_stats().decode_streams == 0u);
    CHECK(t.invalid_streams() == 1u);
    const InvalidCensus &c = t.invalid_census();
    CHECK(c.slot_streams == 1u && c.slot_planned_proposed == 2u &&
          c.slot_planned_verify_rows == 3u && c.unmatched_completions == 1u);
    FILE *afp = std::tmpfile();
    CHECK(afp != nullptr);
    const bool agg_ok = t.emit_json(afp, 1u, EmitReason::Periodic);
    const std::string agg = read_tmp(afp);
    std::fclose(afp);
    CHECK(agg_ok);
    CHECK(agg.find("\"invalid\":{\"slot\":1,\"slot_proposed\":2,\"slot_rows\":3") !=
          std::string::npos);
    CHECK(agg.find("\"unmatched\":1") != std::string::npos);
    const Frames f = classify_output(agg);
    record_lines(f.schema_lines);
    DiagnosticSnapshot ds;
    CHECK(t.diagnostics(ds) && ds.invalid_slot_streams == 1u &&
          ds.invalid_slot_planned_proposed == 2u &&
          ds.invalid_slot_planned_verify_rows == 3u && ds.unmatched_completions == 1u);
    t.stop_output();
    DiagnosticSnapshot fin;
    CHECK(t.final_diagnostics(fin) && fin.final && fin.invalid_slot_streams == 1u &&
          fin.unmatched_completions == 1u);
}

// ---------------------------------------------------------------------------
// T7: disabled/enabled hot path allocation control + repeated empty steps.
// ---------------------------------------------------------------------------
static void test_no_hot_path_allocations() {
    CHECK(sizeof(SpecTelemetry) <= 32u);
    SpecTelemetry d;
    CHECK(d.configure(false, 0u));
    const uint64_t a0 = g_allocs.load();
    for (int i = 0; i < 200; ++i) {
        d.begin_step_at(1000u);
        d.begin_plan(1u);
        (void)d.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u);
        (void)d.complete_plain(0u, 1u, false, 1u);
        (void)d.finalize_step(nullptr, 1u, 0, 2000u);
        (void)d.maybe_emit_periodic_queued(128u);
    }
    CHECK(g_allocs.load() == a0);

    SpecTelemetry e;
    CHECK(e.configure(true, 0xD9070001ULL));
    auto emitting = [&](uint32_t i) {
        e.begin_step_at(1000u);
        e.begin_plan(1u);
        (void)e.add_stream(i % 4u, 0u, 1u, true, DraftSource::None, 1u);
        (void)e.complete_plain(i % 4u, 1u, false, 1u);
        (void)e.finalize_step(nullptr, i + 1u, 0, 2000u);
    };
    emitting(0u);
    const uint64_t a1 = g_allocs.load();
    for (uint32_t i = 0; i < 1000u; ++i) emitting(i);
    CHECK(g_allocs.load() == a1);
    auto empty = [&]() {
        e.begin_step_at(3000u);
        e.begin_plan(1u);
        (void)e.finalize_step(nullptr, 1u, 0, 4000u);
    };
    empty();
    const uint64_t a2 = g_allocs.load();
    for (int i = 0; i < 1000; ++i) empty();
    CHECK(g_allocs.load() == a2);
}

int main(int argc, char **argv) {
    const char *log_path = argc > 1 ? argv[1] : "regression_frames.jsonl";
    g_log = std::fopen(log_path, "w");
    if (!g_log) {
        std::printf("cannot open frame log %s\n", log_path);
        return 2;
    }
    const Control ctl = measure_control();
    CHECK(ctl.summary_len > 0u && ctl.detail_chunks > 0u);
    test_periodic_vs_terminal(ctl);
    test_endpoints_and_aliases();
    test_saturation_and_partial(ctl);
    test_drain_idempotency(ctl);
    test_concurrent_diag_reader(ctl);
    test_concurrent_socket_reader(ctl);
    test_empty_step_census_preserved();
    test_no_hot_path_allocations();
    std::fclose(g_log);
    g_log = nullptr;
    std::printf("review_checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
