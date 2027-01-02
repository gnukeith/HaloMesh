// D84 hostile review harness for spec_telemetry.hpp (candidate = v8 + combined + f08)
#include "spec_telemetry.hpp"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <string>
#include <sys/socket.h>
#include <sys/un.h>
#include <unistd.h>
#include <vector>

using namespace hmrt::spec_telem;

static int g_fail = 0;
#define CHECK(x) do { if (!(x)) { std::printf("FAIL %d: %s\n", __LINE__, #x); ++g_fail; } } while (0)
#define NOTE(...) do { std::printf(__VA_ARGS__); } while (0)

static bool make_seqpacket(int fds[2], int sndbuf = 0) {
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, fds) != 0)
        return false;
    if (sndbuf > 0) (void)::setsockopt(fds[1], SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    return true;
}
static std::string drain_now(int fd) {
    std::string out;
    for (;;) {
        char buf[70000];
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) { out.append(buf, size_t(n)); continue; }
        if (n < 0 && errno == EINTR) continue;
        break;
    }
    return out;
}
static std::vector<std::string> split_lines(const std::string &in) {
    std::vector<std::string> out;
    size_t pos = 0;
    while (pos < in.size()) {
        size_t end = in.find('\n', pos);
        if (end == std::string::npos) { out.push_back(in.substr(pos)); break; }
        out.push_back(in.substr(pos, end - pos + 1));
        pos = end + 1;
    }
    return out;
}
static std::string read_tmp(FILE *fp) {
    std::fflush(fp);
    std::fseek(fp, 0, SEEK_END);
    long n = std::ftell(fp);
    std::fseek(fp, 0, SEEK_SET);
    std::string s(size_t(n > 0 ? n : 0), '\0');
    if (n > 0) { std::fread(s.data(), 1, size_t(n), fp); }
    return s;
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

// H1: split aggregate drain: summary written, terminator EAGAIN -> drain_ok/drain_written
// reported true even though end_missing=1 and no aggregate_end frame exists.
static void test_h1_drain_ok_lies_on_missing_end() {
    SpecTelemetry probe;
    CHECK(probe.configure(true, 0xd8400001ULL));
    fill_gens(probe, kMaxSlotGens + 1u);
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    CHECK(probe.emit_json(fp, kMaxSlotGens + 1u, EmitReason::Drain)); // event=drain, complete=true
    std::string all = read_tmp(fp);
    std::fclose(fp);
    auto lines = split_lines(all);
    CHECK(lines.size() > 10u);
    if (lines.empty()) return;
    size_t summary_len = lines[0].size();
    NOTE("H1 probe: %zu lines, summary=%zu bytes, back=%s", lines.size(), summary_len,
         lines.back().find("aggregate_end") != std::string::npos ? "aggregate_end" : "other");
    bool probe_end_ok = lines.back().find("\"event\":\"aggregate_end\"") != std::string::npos;
    CHECK(probe_end_ok);
    CHECK(lines.back().find("\"split\":{\"aggregates\":1,\"summary_missing\":0,\"end_written\":0,\"end_missing\":0}") != std::string::npos);

    // Target: same stats; queue exactly one summary-sized packet of headroom.
    SpecTelemetry t;
    CHECK(t.configure(true, 0xd8400002ULL));
    fill_gens(t, kMaxSlotGens + 1u);
    int p[2];
    CHECK(make_seqpacket(p));
    CHECK(t.start_output_fd(p[1]));
    std::string dummy(summary_len + 16u, 'x');
    size_t filled = 0;
    for (;;) {
        ssize_t w = ::send(p[1], dummy.data(), dummy.size(), MSG_DONTWAIT | MSG_NOSIGNAL);
        if (w == ssize_t(dummy.size())) { ++filled; continue; }
        break;
    }
    NOTE("H1 filled=%zu dummy=%zu\n", filled, dummy.size());
    CHECK(filled > 0u);
    // free one packet (recv), leaving headroom ~ summary_len
    for (size_t i = 0; i < filled; ++i) {
        char buf[1000];
        ssize_t r = ::recv(p[0], buf, sizeof(buf), 0);
        CHECK(r > 0);
        break;
    }
    const bool drained = t.emit_drain_queued(kMaxSlotGens + 1u, true);
    DiagnosticSnapshot ds;
    CHECK(t.final_diagnostics(ds) || true);
    t.stop_output();
    DiagnosticSnapshot fs;
    CHECK(t.final_diagnostics(fs));
    const OutputHealth h = t.output_health();
    const SplitCensus sc = t.split_census();
    NOTE("H1 emit_drain_queued=%d drain_ok=%d split{a=%llu,sum_miss=%llu,end_w=%llu,end_miss=%llu} "
         "written=%llu dropped=%llu\n",
         int(drained), int(fs.drain_ok), (unsigned long long)sc.aggregates,
         (unsigned long long)sc.summary_missing, (unsigned long long)sc.end_written,
         (unsigned long long)sc.end_missing, (unsigned long long)h.records_written,
         (unsigned long long)h.dropped_records());
    std::string out = drain_now(p[0]);
    ::close(p[0]);
    auto got = split_lines(out);
    bool have_summary = false, have_end = false;
    for (const auto &l : got) {
        if (l.find("\"event\":\"drain\"") != std::string::npos) have_summary = true;
        if (l.find("\"event\":\"aggregate_end\"") != std::string::npos) have_end = true;
    }
    NOTE("H1 frames: %zu summary=%d end=%d\n", got.size(), int(have_summary), int(have_end));
    if (have_summary && !have_end) {
        // BUG: terminal drain claims ok + drain_ok while its terminator is missing.
        NOTE("H1 REFUTED-CLAIM: summary delivered, end missing, but emit_drain_queued=%d drain_ok=%d "
             "end_missing=%llu\n", int(drained), int(fs.drain_ok),
             (unsigned long long)sc.end_missing);
        CHECK(drained);       // current behavior
        CHECK(fs.drain_ok);   // current (untruthful) behavior
        CHECK(sc.end_missing == 1u);
    }
}

// H2: empty successful step early-return drops refused/unmatched invalid census.
static void test_h2_empty_step_drops_invalid() {
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xd8400003ULL));
        t.begin_step_at(1000u);
        t.begin_plan(1u);
        CHECK(!t.add_stream(kMaxSlots, 2u, 3u, true, DraftSource::DSpine2, 1u));
        FILE *fp = std::tmpfile();
        const bool emitted = t.finalize_step(fp, 1u, 0, 2000u);
        std::string line = read_tmp(fp);
        std::fclose(fp);
        NOTE("H2a refused empty step: emitted=%d invalid_streams=%llu census.slot=%llu "
             "total.steps=%llu line_bytes=%zu\n",
             int(emitted), (unsigned long long)t.invalid_streams(),
             (unsigned long long)t.invalid_census().slot_streams,
             (unsigned long long)t.total_stats().steps, line.size());
        // Counter says 1 refused, but census (and aggregate) lost planned 2/3.
        CHECK(t.invalid_streams() == 1u);
        CHECK(t.invalid_census().slot_streams == 0u);
        CHECK(!emitted);
        FILE *afp = std::tmpfile();
        (void)t.emit_json(afp, 1u, EmitReason::Periodic);
        std::string agg = read_tmp(afp);
        std::fclose(afp);
        CHECK(agg.find("\"invalid\":") == std::string::npos);
    }
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xd8400004ULL));
        t.begin_step_at(1000u);
        t.begin_plan(1u);
        const VerifyObservation orphan{1u, 1u, 2u, 2u, 0u, StreamOutcome::AllAccepted,
                                       StopReason::None};
        CHECK(!t.complete_stream(77u, orphan, false, 1u));
        FILE *fp = std::tmpfile();
        const bool emitted = t.finalize_step(fp, 1u, 0, 2000u);
        std::fclose(fp);
        NOTE("H2b orphan completion empty step: emitted=%d unmatched=%llu invalid_streams=%llu\n",
             int(emitted), (unsigned long long)t.invalid_census().unmatched_completions,
             (unsigned long long)t.invalid_streams());
        // Completely invisible everywhere except scratch transient.
        CHECK(!emitted);
        CHECK(t.invalid_census().unmatched_completions == 0u);
        CHECK(t.invalid_streams() == 0u);
    }
}

// H3: rejected start_output_fd resets OutputSink counters before validation.
static void test_h3_rejected_restart_wipes_health() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xd8400005ULL));
    int good[2], bad[2];
    CHECK(make_seqpacket(good));
    CHECK(::pipe(bad) == 0); // not seqpacket -> validation fails
    CHECK(t.start_output_fd(good[1]));
    static const char frame[] = "{\"schema\":\"host.serialize.v1\",\"i\":1}\n";
    CHECK(t.emit_raw_frame(frame, sizeof(frame) - 1u));
    CHECK(t.output_health().records_written == 1u);
    CHECK(!t.start_output_fd(bad[1]));
    OutputHealth h = t.output_health();
    NOTE("H3 active rejected restart: output_health written=%llu attempted=%llu configured=%d "
         "errno=%d final_diag_written=%llu\n",
         (unsigned long long)h.records_written, (unsigned long long)h.records_attempted,
         int(h.configured), h.error_errno,
         (unsigned long long)t.diagnostic_snapshot().records_written);
    CHECK(h.records_written == 0u); // BUG: prior delivered frame erased from health
    // previously delivered record on old fd is gone from diag too (published on failure)
    CHECK(t.diagnostic_snapshot().records_written == 0u);
    t.stop_output();
    DiagnosticSnapshot ds;
    CHECK(t.final_diagnostics(ds));
    NOTE("H3 final snapshot written=%llu failed=%d errno=%d\n",
         (unsigned long long)ds.records_written, int(ds.failed), ds.error_errno);
    CHECK(ds.records_written == 0u);
    ::close(good[0]); ::close(bad[0]); ::close(bad[1]);
}

static void test_h3b_post_final_rejected_restart_splits_view() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xd8400015ULL));
    int good[2], bad[2];
    CHECK(make_seqpacket(good));
    CHECK(::pipe(bad) == 0);
    CHECK(t.start_output_fd(good[1]));
    static const char frame[] = "{\"schema\":\"host.serialize.v1\",\"i\":1}\n";
    CHECK(t.emit_raw_frame(frame, sizeof(frame) - 1u));
    t.stop_output();
    DiagnosticSnapshot first;
    CHECK(t.final_diagnostics(first) && first.records_written == 1u);
    CHECK(!t.start_output_fd(bad[1]));
    DiagnosticSnapshot after;
    CHECK(t.final_diagnostics(after));
    const OutputHealth h = t.output_health();
    NOTE("H3b after rejected restart: diag{failed=%d written=%llu} health{configured=%d fail=%d "
         "written=%llu errno=%d} final=%d\n",
         int(after.failed), (unsigned long long)after.records_written, int(h.configured),
         int(h.failed), (unsigned long long)h.records_written, h.error_errno, int(after.final));
    CHECK(after.records_written == 1u);  // stale final snapshot
    CHECK(h.records_written == 0u);      // sink wiped by failed start
    CHECK(h.configured == 0 && !h.failed && h.error_errno == EINVAL);
    ::close(good[0]); ::close(bad[0]); ::close(bad[1]);
}

// H4/H5: split census on end frame + step-local vs cumulative semantics; cancel known slot.
static void test_h4_semantics_and_cancel_slot() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xd8400006ULL));
    fill_gens(t, kMaxSlotGens + 1u);
    FILE *fp = std::tmpfile();
    // force split via maybe_emit_periodic at 128? emit_json FILE drain/periodic
    CHECK(t.emit_json(fp, 1000u, EmitReason::Periodic));
    std::string split_out = read_tmp(fp);
    std::fclose(fp);
    auto lines = split_lines(split_out);
    CHECK(lines.size() > 2u);
    if (lines.size() >= 2u) {
        NOTE("H4 end-frame census: %s",
             lines.back().c_str());
        CHECK(lines.back().find("\"end_written\":0,\"end_missing\":0") != std::string::npos);
    }
    // next step with failure + known/unknown cancel + partial
    t.begin_step_at(9'000'000u);
    t.begin_plan(4u);
    CHECK(t.add_stream(1u, 4u, 5u, true, DraftSource::DSpine2, 1u));
    const uint32_t d[4] = {1,2,3,4}, e[2] = {1,2};
    auto trunc = observe_verify_decision(d, 4u, e, 2u, 5u, UINT32_MAX, 0u, nullptr);
    CHECK(t.complete_stream(1u, trunc, false, 1u));
    CHECK(t.add_stream(2u, 3u, 4u, false, DraftSource::DSpine2, 1u)); // pending -> failed
    t.note_cancel(5, 1u); // unknown
    t.note_cancel_planned(6, 1u, 6u, 7u); // known planned
    FILE *sfp = std::tmpfile();
    CHECK(t.finalize_step(sfp, 1001u, 0, 9'500'000u));
    std::string step_line = read_tmp(sfp);
    std::fclose(sfp);
    NOTE("H4 step line tail: %s", step_line.c_str());
    // split cumulative shown on step line, unverified step-local:
    CHECK(step_line.find("\"split\":{\"aggregates\":1") != std::string::npos);
    CHECK(step_line.find("\"unverified\":{\"failed\":1,\"failed_proposed\":3,\"failed_rows\":4,"
                         "\"cancelled\":2,\"cancelled_proposed\":6,\"cancelled_rows\":7,"
                         "\"cancelled_unknown\":1,\"partial\":1,\"partial_unreached\":2}") !=
          std::string::npos);
    // next clean step has no unverified, but still split cumulative
    t.begin_step_at(10'000'000u);
    t.begin_plan(1u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
    CHECK(t.complete_plain(0u, 1u, false, 1u));
    FILE *sfp2 = std::tmpfile();
    CHECK(t.finalize_step(sfp2, 1002u, 0, 10'500'000u));
    std::string step2 = read_tmp(sfp2);
    std::fclose(sfp2);
    CHECK(step2.find("\"unverified\":") == std::string::npos);
    CHECK(step2.find("\"split\":{") != std::string::npos);
    // slot 6 known cancel: unverified_streams 0 despite unverified_proposed 6
    const SlotUnverified &su = t.slot_unverified_stats(6u);
    NOTE("H5 slot6 unverified: streams=%llu proposed=%llu rows=%llu\n",
         (unsigned long long)su.streams, (unsigned long long)su.planned_proposed,
         (unsigned long long)su.planned_verify_rows);
    CHECK(su.streams == 0u && su.planned_proposed == 6u && su.planned_verify_rows == 7u);
    // totals exclude failed & cancelled planned work:
    CHECK(t.total_stats().proposed == 4u + 0u);
    NOTE("H4 totals: proposed=%llu verify_rows=%llu committed=%llu\n",(unsigned long long)t.total_stats().proposed,(unsigned long long)t.total_stats().verify_rows,(unsigned long long)t.total_stats().committed);
    CHECK(t.total_stats().verify_rows == 257u + 5u + 1u);
}

int main() {
    test_h1_drain_ok_lies_on_missing_end();
    test_h2_empty_step_drops_invalid();
    test_h3_rejected_restart_wipes_health();
    test_h3b_post_final_rejected_restart_splits_view();
    test_h4_semantics_and_cancel_slot();
    std::printf("hostile failures=%d\n", g_fail);
    return g_fail ? 1 : 0;
}
