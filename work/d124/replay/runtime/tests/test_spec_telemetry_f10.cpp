// F10 delivery-honesty regression tests for spec_telemetry.hpp.
//
// Base is F08 (v8 + combined + f08). Every check asserts observable behaviour of
// the public API: return values, delivered frames, census objects and the
// diagnostic snapshot. Existing tests are not modified.
#include "spec_telemetry.hpp"

#include <atomic>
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
static int g_fail = 0;
#define CHECK(x) do { ++g_checks; if (!(x)) { std::printf("FAIL %d: %s\n", __LINE__, #x); ++g_fail; } } while (0)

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
        const size_t end = in.find('\n', pos);
        if (end == std::string::npos) { out.push_back(in.substr(pos)); break; }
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
    if (n > 0) { const size_t got = std::fread(s.data(), 1, size_t(n), fp); s.resize(got); }
    return s;
}

// One generation per step: forces a split aggregate (detail frames > 0).
static void fill_gens(SpecTelemetry &t, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
        t.begin_step_at(1000u + i * 1000u);
        t.begin_plan(1u);
        (void)t.add_stream(0u, 0u, 1u, true, DraftSource::None, i + 1u);
        (void)t.complete_plain(0u, 1u, false, i + 1u);
        (void)t.finalize_step(nullptr, i + 1u, 0, 1500u + i * 1000u);
    }
}

struct Frames {
    size_t summary = 0, detail = 0, end = 0;
};

static Frames classify(const std::string &in) {
    Frames f;
    for (const auto &l : split_lines(in)) {
        if (l.find("\"event\":\"aggregate_end\"") != std::string::npos) ++f.end;
        else if (l.find("\"event\":\"aggregate_detail\"") != std::string::npos) ++f.detail;
        else ++f.summary;
    }
    return f;
}

struct Control {
    size_t summary_len = 0;
    uint32_t detail_chunks = 0;
};

// Independent reference: what a fully delivered split aggregate looks like.
static Control measure_control() {
    Control c;
    SpecTelemetry probe;
    if (!probe.configure(true, 0xf10c0deULL)) return c;
    fill_gens(probe, kMaxSlotGens + 1u);
    FILE *fp = std::tmpfile();
    if (!fp) return c;
    (void)probe.emit_json(fp, kMaxSlotGens + 1u, EmitReason::Drain);
    const std::string all = read_tmp(fp);
    std::fclose(fp);
    const auto lines = split_lines(all);
    if (lines.empty()) return c;
    c.summary_len = lines.front().size();
    static const char key[] = "\"detail_chunks\":";
    const size_t at = lines.back().find(key);
    if (at != std::string::npos)
        c.detail_chunks = uint32_t(std::strtoul(lines.back().c_str() + at + sizeof(key) - 1u,
                                                nullptr, 10));
    return c;
}

// A split aggregate may claim full delivery only when every frame reached the sink,
// and the final diagnostic must repeat exactly what the drain returned.
static void test_split_aggregate_verdict_matches_delivered_frames() {
    const Control ctl = measure_control();
    CHECK(ctl.summary_len > 0u && ctl.detail_chunks > 0u);
    if (ctl.summary_len == 0u || ctl.detail_chunks == 0u) return;

    // Full delivery to a FILE* serializer stays true.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xf10'0001ULL));
        fill_gens(t, kMaxSlotGens + 1u);
        FILE *fp = std::tmpfile();
        CHECK(fp != nullptr);
        CHECK(t.emit_drain(fp, kMaxSlotGens + 1u, true));
        const Frames f = classify(read_tmp(fp));
        std::fclose(fp);
        CHECK(f.summary == 1u && f.end == 1u && f.detail == ctl.detail_chunks);
        CHECK(t.split_census().end_written == 1u && t.split_census().end_missing == 0u);
    }

    // Backpressure sweep: every headroom shape must produce a truthful verdict.
    for (size_t free_packets = 0; free_packets <= 6u; ++free_packets) {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xf10'0100ULL + free_packets));
        fill_gens(t, kMaxSlotGens + 1u);
        int p[2];
        CHECK(make_seqpacket(p));
        CHECK(t.start_output_fd(p[1]));
        const std::string dummy(ctl.summary_len + 16u, 'x');
        size_t filled = 0;
        for (;;) {
            const ssize_t w = ::send(p[1], dummy.data(), dummy.size(), MSG_DONTWAIT | MSG_NOSIGNAL);
            if (w == ssize_t(dummy.size())) { ++filled; continue; }
            break;
        }
        for (size_t i = 0; i < free_packets && i < filled; ++i) {
            char buf[70000];
            (void)::recv(p[0], buf, sizeof(buf), 0);
        }
        const bool drained = t.emit_drain_queued(kMaxSlotGens + 1u, true);
        const Frames f = classify(drain_now(p[0]));
        const bool complete = f.summary == 1u && f.end == 1u && f.detail == ctl.detail_chunks;
        CHECK(drained == complete);
        // The snapshot published by the drain itself must already carry the verdict.
        DiagnosticSnapshot snap;
        CHECK(t.diagnostics(snap));
        CHECK(snap.drain_ok == drained);
        t.stop_output();
        DiagnosticSnapshot fin;
        CHECK(t.final_diagnostics(fin));
        CHECK(fin.drain_ok == drained);
        CHECK(t.split_census().end_missing == (f.end == 0u ? 1u : 0u));
        CHECK(t.split_census().end_written == (f.end == 1u ? 1u : 0u));
        ::close(p[0]);
    }

    // A reader competing for socket space makes partial shapes timing dependent;
    // the verdict must stay exact for whatever shape occurs.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xf10'0200ULL));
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
                if (n > 0) got.append(buf, size_t(n));
                else if (n < 0 && errno == EINTR) continue;
            }
        });
        const bool drained = t.emit_drain_queued(kMaxSlotGens + 1u, true);
        stop.store(true, std::memory_order_relaxed);
        reader.join();
        got += drain_now(p[0]);
        const Frames f = classify(got);
        const bool complete = f.summary == 1u && f.end == 1u && f.detail == ctl.detail_chunks;
        CHECK(drained == complete);
        t.stop_output();
        DiagnosticSnapshot fin;
        CHECK(t.final_diagnostics(fin));
        CHECK(fin.drain_ok == drained);
        ::close(p[0]);
    }
}

// Refused and unmatched observations on an otherwise empty step must survive.
static void test_empty_step_keeps_invalid_census() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf10'0300ULL));
    t.begin_step_at(1000u);
    t.begin_plan(1u);
    CHECK(!t.add_stream(kMaxSlots, 2u, 3u, true, DraftSource::DSpine2, 1u));
    const VerifyObservation orphan{1u, 1u, 2u, 2u, 0u, StreamOutcome::AllAccepted, StopReason::None};
    CHECK(!t.complete_stream(77u, orphan, false, 1u));
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    // Still a non-emitting step: no step line, no totals.
    CHECK(!t.finalize_step(fp, 1u, 0, 2000u));
    CHECK(read_tmp(fp).empty());
    std::fclose(fp);
    CHECK(t.total_stats().steps == 0u && t.total_stats().decode_streams == 0u);
    CHECK(t.invalid_streams() == 1u);
    const InvalidCensus &c = t.invalid_census();
    CHECK(c.slot_streams == 1u && c.slot_planned_proposed == 2u && c.slot_planned_verify_rows == 3u);
    CHECK(c.unmatched_completions == 1u && c.clamps == t.invariant_clamps());
    FILE *afp = std::tmpfile();
    CHECK(afp != nullptr);
    (void)t.emit_json(afp, 1u, EmitReason::Periodic);
    const std::string agg = read_tmp(afp);
    std::fclose(afp);
    CHECK(agg.find("\"invalid\":{\"slot\":1,\"slot_proposed\":2,\"slot_rows\":3") !=
          std::string::npos);
    CHECK(agg.find("\"unmatched\":1") != std::string::npos);
    DiagnosticSnapshot ds;
    CHECK(t.diagnostics(ds));
    CHECK(ds.invalid_slot_streams == 1u && ds.unmatched_completions == 1u);
    // The folded census must also survive into the terminal snapshot.
    t.stop_output();
    DiagnosticSnapshot fin;
    CHECK(t.final_diagnostics(fin));
    CHECK(fin.invalid_slot_streams == 1u && fin.unmatched_completions == 1u);
    CHECK(fin.invalid_slot_planned_proposed == 2u && fin.invalid_slot_planned_verify_rows == 3u);
}

// A rejected restart must not destroy the ledger, the active sink or the caller's fd.
static void test_rejected_restart_preserves_sink_and_ledger() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf10'0400ULL));
    int good[2], bad[2];
    CHECK(make_seqpacket(good));
    CHECK(::pipe2(bad, O_NONBLOCK | O_CLOEXEC) == 0); // not seqpacket -> rejected
    CHECK(t.start_output_fd(good[1]));
    static const char frame[] = "{\"schema\":\"host.serialize.v1\",\"i\":1}\n";
    CHECK(t.emit_raw_frame(frame, sizeof(frame) - 1u));
    const OutputHealth before = t.output_health();
    CHECK(before.records_written == 1u && before.active && before.configured);

    CHECK(!t.start_output_fd(bad[1]));
    // Descriptor ownership: the sink still owns its endpoint, the caller still owns
    // the rejected one, and neither was closed behind anyone's back.
    CHECK(::fcntl(good[1], F_GETFD) >= 0);
    CHECK(::fcntl(bad[1], F_GETFD) >= 0);
    const OutputHealth after = t.output_health();
    CHECK(after.active && after.configured && after.exclusive_owner);
    CHECK(after.records_attempted == before.records_attempted &&
          after.records_written == before.records_written &&
          after.bytes_written == before.bytes_written);
    CHECK(after.loss_consistent() && !after.failed && after.error_errno == 0);
    // The live sink keeps working.
    CHECK(t.emit_raw_frame(frame, sizeof(frame) - 1u));
    CHECK(t.output_health().records_written == 2u);
    DiagnosticSnapshot ds;
    CHECK(t.diagnostics(ds));
    CHECK(ds.records_written == 2u && ds.active);
    t.stop_output();
    CHECK(::fcntl(good[1], F_GETFD) < 0 && errno == EBADF); // sink closed what it owns
    CHECK(::fcntl(bad[1], F_GETFD) >= 0);                   // caller still owns the rejected fd
    CHECK(::close(bad[0]) == 0 && ::close(bad[1]) == 0);
    ::close(good[0]);
}

// After the terminal snapshot, a rejected restart must not split the view.
static void test_post_final_rejected_restart_keeps_one_view() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf10'0500ULL));
    int good[2], bad[2];
    CHECK(make_seqpacket(good));
    CHECK(::pipe2(bad, O_NONBLOCK | O_CLOEXEC) == 0);
    CHECK(t.start_output_fd(good[1]));
    static const char frame[] = "{\"schema\":\"host.serialize.v1\",\"i\":1}\n";
    CHECK(t.emit_raw_frame(frame, sizeof(frame) - 1u));
    t.stop_output();
    DiagnosticSnapshot first;
    CHECK(t.final_diagnostics(first) && first.records_written == 1u);

    CHECK(!t.start_output_fd(bad[1]));
    const OutputHealth h = t.output_health();
    DiagnosticSnapshot again;
    CHECK(t.final_diagnostics(again));
    CHECK(h.records_written == 1u && h.records_attempted == 1u && h.loss_consistent());
    CHECK(h.configured && !h.active);
    CHECK(again.final && again.records_written == 1u && again.records_attempted == 1u);
    ::close(good[0]);
    ::close(bad[0]);
    ::close(bad[1]);
}

// A sink that never owned a descriptor still reports why a start was rejected, and a
// descriptor that really becomes the sink still reopens the terminal state.
static void test_rejection_reason_and_real_restart() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf10'0600ULL));
    int bad[2];
    CHECK(::pipe2(bad, O_NONBLOCK | O_CLOEXEC) == 0);
    CHECK(!t.start_output_fd(bad[1]));
    const OutputHealth h = t.output_health();
    CHECK(h.error_errno == EINVAL && !h.configured && !h.active && !h.exclusive_owner);
    CHECK(h.records_attempted == 0u && h.loss_consistent());

    int good[2], second[2];
    CHECK(make_seqpacket(good));
    CHECK(make_seqpacket(second));
    CHECK(t.start_output_fd(good[1]));
    static const char frame[] = "{\"schema\":\"host.serialize.v1\",\"i\":2}\n";
    CHECK(t.emit_raw_frame(frame, sizeof(frame) - 1u));
    // A real restart closes the old endpoint exactly once and restarts the ledger.
    CHECK(t.start_output_fd(second[1]));
    CHECK(::fcntl(good[1], F_GETFD) < 0 && errno == EBADF);
    const OutputHealth fresh = t.output_health();
    CHECK(fresh.records_attempted == 0u && fresh.records_written == 0u && fresh.active);
    CHECK(fresh.error_errno == 0 && !fresh.failed && fresh.loss_consistent());
    t.stop_output();
    t.stop_output(); // repeated shutdown must not double-close
    CHECK(::fcntl(second[1], F_GETFD) < 0 && errno == EBADF);
    ::close(good[0]);
    ::close(second[0]);
    ::close(bad[0]);
    ::close(bad[1]);
}

// Cancelled planned work stays out of the executed counters and stays in the census.
static void test_cancellation_planned_work_semantics() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf10'0700ULL));
    t.begin_step_at(1000u);
    t.begin_plan(4u);
    t.note_cancel_planned(6, 1u, 6u, 7u);
    t.note_cancel(5, 1u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
    CHECK(t.complete_plain(0u, 1u, false, 1u));
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    CHECK(t.finalize_step(fp, 1u, 0, 2000u));
    const std::string line = read_tmp(fp);
    std::fclose(fp);
    CHECK(t.total_stats().proposed == 0u && t.total_stats().verify_rows == 1u);
    CHECK(t.total_stats().committed == 1u && t.total_stats().cancelled == 2u);
    const SlotUnverified &su = t.slot_unverified_stats(6u);
    CHECK(su.streams == 0u && su.planned_proposed == 6u && su.planned_verify_rows == 7u);
    const UnverifiedCensus &u = t.unverified_census();
    CHECK(u.cancelled_streams == 2u && u.cancelled_planned_proposed == 6u &&
          u.cancelled_planned_verify_rows == 7u && u.cancelled_planned_unknown == 1u);
    CHECK(line.find("\"cancelled_proposed\":6,\"cancelled_rows\":7") != std::string::npos);
    // The known cancel keeps its planned work in the generation table too.
    bool found_gen = false;
    for (uint32_t i = 0; i < t.slot_gen_count(); ++i) {
        const SlotGenStats &g = t.slot_gen(i);
        if (g.slot != 6u || g.alloc_gen != 1u) continue;
        found_gen = true;
        const SlotUnverified &gu = t.gen_unverified_stats(i);
        CHECK(gu.planned_proposed == 6u && gu.planned_verify_rows == 7u);
        CHECK(g.cancelled == 1u && g.proposed == 0u && g.verify_rows == 0u);
    }
    CHECK(found_gen);
}

// The descriptor the sink already owns, and any dup() of it, are aliases in this
// process: both must be refused without touching the live sink or its ledger.
static void test_alias_and_self_restart_are_refused_without_damage() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf10'0800ULL));
    int good[2];
    CHECK(make_seqpacket(good));
    CHECK(t.start_output_fd(good[1]));
    static const char frame[] = "{\"schema\":\"host.serialize.v1\",\"i\":3}\n";
    CHECK(t.emit_raw_frame(frame, sizeof(frame) - 1u));

    CHECK(!t.start_output_fd(good[1])); // the sink's own descriptor
    CHECK(::fcntl(good[1], F_GETFD) >= 0);
    const int dupw = ::dup(good[1]);
    CHECK(dupw >= 3);
    if (dupw >= 3) {
        CHECK(!t.start_output_fd(dupw)); // an alias of it
        CHECK(::fcntl(dupw, F_GETFD) >= 0);
    }
    CHECK(::fcntl(good[1], F_GETFD) >= 0);
    const OutputHealth h = t.output_health();
    CHECK(h.active && h.configured && h.exclusive_owner);
    CHECK(h.records_written == 1u && h.records_attempted == 1u && h.loss_consistent());
    CHECK(t.emit_raw_frame(frame, sizeof(frame) - 1u)); // same live sink, same ledger
    CHECK(t.output_health().records_written == 2u);
    t.stop_output();
    CHECK(::fcntl(good[1], F_GETFD) < 0 && errno == EBADF); // sink closed only its own
    if (dupw >= 3) CHECK(::close(dupw) == 0);               // caller still owns the alias
    ::close(good[0]);
}

int main() {
    test_split_aggregate_verdict_matches_delivered_frames();
    test_empty_step_keeps_invalid_census();
    test_rejected_restart_preserves_sink_and_ledger();
    test_post_final_rejected_restart_keeps_one_view();
    test_rejection_reason_and_real_restart();
    test_alias_and_self_restart_are_refused_without_damage();
    test_cancellation_planned_work_semantics();
    std::printf("f10 checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
