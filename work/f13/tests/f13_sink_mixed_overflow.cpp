// F13 real TokenSink slice mixed-callback overflow test.
// Compiles the verbatim F12 TokenSink declaration/definition slices and
// asserts the compact telemetry fix keeps callback distinctions, bounded
// frames, explicit split/terminal completeness and old fields under both full
// and backpressured split aggregates. No device, HIP or network service.
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "f12_standin.hpp"

#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/socket.h>
#include <unistd.h>
#include <vector>

using namespace hmrt;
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

static bool make_seqpacket(int fds[2], int sndbuf) {
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, fds) != 0)
        return false;
    if (sndbuf > 0) (void)::setsockopt(fds[1], SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    return true;
}

static std::string read_fd_now(int fd) {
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

static bool has(const std::string &s, const std::string &needle) {
    return s.find(needle) != std::string::npos;
}

struct Stub {
    size_t calls = 0;
    size_t refuse_at = 0;
    std::vector<uint32_t> tokens;
};

static int stub_cb(void *ctx, const hm_token_event_t *ev) {
    Stub *s = static_cast<Stub *>(ctx);
    ++s->calls;
    s->tokens.push_back(ev->token_id);
    if (s->refuse_at && s->calls == s->refuse_at) return 1;
    return 0;
}

struct Ledger {
    uint64_t accepted = 0;
    uint64_t refused = 0;
    uint64_t suppressed = 0;
    uint64_t unattempted = 0;
    uint64_t streams = 0;
    uint64_t incomplete_streams = 0;
};

struct RunResult {
    bool drained = false;
    std::string raw;
    std::vector<std::string> lines;
    Ledger expected;
};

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

static RunResult run_sink_case(uint64_t run_id, int sndbuf, bool bounded) {
    RunResult res;
    Engine e;
    e.cfg.rank = 0;
    e.plan.step_id = 1;
    e.plan.slots.resize(1);
    e.plan.slots[0].seq_id = 9000u;
    e.plan.slots[0].kind = 0;
    CHECK(e.spec_telemetry.configure(true, run_id));
    SeqState st;
    st.seq_id = 9000u;
    st.slot = 0;
    st.history.tokens.reserve(1600);
    Stub stub;
    stub.refuse_at = 3u; // first stream: accept, accept, refuse, then suppress
    stub.tokens.reserve(1600);
    TokenSink sink{e, stub_cb, &stub};
    SpecTelemetry &t = e.spec_telemetry;
    const uint32_t tokens[5] = {11u, 12u, 13u, 14u, 15u};
    const uint64_t total_steps = kMaxSlotGens + 1u;
    for (uint64_t step = 0; step < total_steps; ++step) {
        const uint64_t gen = step + 1u;
        st.emitted = 0u;
        t.begin_step_at(1'000'000u + step * 1'000'000u);
        t.begin_plan(5u);
        CHECK(t.add_stream(0u, 4u, 5u, true, DraftSource::DSpine2, gen));
        const uint32_t a0 = sink.delivered_accepted;
        const uint32_t r0 = sink.delivered_refused;
        const uint32_t s0 = sink.delivered_suppressed;
        const uint32_t u0 = sink.delivered_unattempted;
        for (uint32_t tok : tokens) sink.emit(st, 0u, tok);
        TokenDelivery d;
        d.accepted = sink.delivered_accepted - a0;
        d.refused = sink.delivered_refused - r0;
        d.suppressed = sink.delivered_suppressed - s0;
        d.unattempted = sink.delivered_unattempted - u0;
        CHECK(uint64_t(d.accepted) + d.refused + d.suppressed + d.unattempted == 5u);
        res.expected.accepted += d.accepted;
        res.expected.refused += d.refused;
        res.expected.suppressed += d.suppressed;
        res.expected.unattempted += d.unattempted;
        ++res.expected.streams;
        if (d.refused || d.suppressed || d.unattempted) ++res.expected.incomplete_streams;
        VerifyObservation obs;
        obs.reached = 4u;
        obs.accepted = 4u;
        obs.committed = 5u;
        obs.verify_rows = 5u;
        obs.outcome = StreamOutcome::AllAccepted;
        obs.stop = StopReason::None;
        CHECK(t.complete_stream(0u, obs, false, gen, &d));
        t.add_phase_ns(Phase::Verify, 1'000u);
        CHECK(t.finalize_step(nullptr, step + 1u, 0, 1'500'000u + step * 1'000'000u));
    }
    CHECK(stub.calls == 3u); // two accepted, third refused, rest suppressed
    CHECK(sink.delivered_accepted == 2u && sink.delivered_refused == 1u);
    CHECK(sink.delivered_suppressed == uint32_t(total_steps * 5u - 3u));
    CHECK(res.expected.accepted == 2u && res.expected.refused == 1u);
    CHECK(res.expected.suppressed == total_steps * 5u - 3u);
    CHECK(res.expected.unattempted == 0u);
    CHECK(t.delivery_census().accepted == res.expected.accepted);
    CHECK(t.delivery_census().refused == res.expected.refused);
    CHECK(t.delivery_census().suppressed == res.expected.suppressed);
    CHECK(t.delivery_census().streams == res.expected.streams);
    CHECK(t.delivery_census().incomplete_streams == res.expected.incomplete_streams);
    CHECK(!t.delivery_census().ok());

    int p[2];
    CHECK(make_seqpacket(p, sndbuf));
    CHECK(t.start_output_fd(p[1]));
    res.drained = t.emit_drain_queued(total_steps, true);
    res.raw = read_fd_now(p[0]);
    res.lines = split_lines(res.raw);
    const auto fs = [&] {
        struct FramesState {
            size_t summary = 0, detail = 0, end = 0;
        } f;
        for (const auto &l : res.lines) {
            if (has(l, "\"event\":\"aggregate_end\"")) ++f.end;
            else if (has(l, "\"event\":\"aggregate_detail\"")) ++f.detail;
            else ++f.summary;
        }
        return f;
    }();
    const SplitCensus sc = t.split_census();
    CHECK(sc.aggregates == 1u);
    CHECK(sc.summary_missing == (fs.summary == 0u ? 1u : 0u));
    CHECK(sc.end_written == (fs.end == 1u ? 1u : 0u));
    CHECK(sc.end_missing == (fs.end == 0u ? 1u : 0u));
    DiagnosticSnapshot diag;
    CHECK(t.diagnostics(diag));
    CHECK(diag.drain_ok == res.drained);
    CHECK(diag.loss_consistent());
    const OutputHealth h = t.output_health();
    CHECK(h.loss_consistent());
    if (bounded) {
        // Few kilobytes of socket cannot hold the full 258-detail split.
        CHECK(fs.end == 0u);
        CHECK(fs.detail < 258u);
    }
    for (const auto &l : res.lines) {
        CHECK(!l.empty() && l.front() == '{' && l.back() == '\n');
        CHECK(l.find('\n') == l.size() - 1u);
        CHECK(l.size() <= 4096u);
    }
    const std::string full_delivery =
        "\"delivery\":{\"accepted\":" + std::to_string(res.expected.accepted) +
        ",\"refused\":" + std::to_string(res.expected.refused) +
        ",\"suppressed\":" + std::to_string(res.expected.suppressed) +
        ",\"unattempted\":0,\"streams\":" + std::to_string(res.expected.streams) +
        ",\"incomplete_streams\":" +
        std::to_string(res.expected.incomplete_streams) + ",\"ok\":false}";
    for (const auto &l : res.lines) {
        if (has(l, "\"event\":\"drain\"")) {
            CHECK(has(l, "\"aggregate_overflow\":1"));
            CHECK(has(l, "\"delivery\":{\"accepted\":" + std::to_string(res.expected.accepted) +
                             ",\"refused\":" + std::to_string(res.expected.refused) +
                             ",\"suppressed\":" + std::to_string(res.expected.suppressed)));
            CHECK(has(l, "\"callback_ms\":0.000000"));
            CHECK(has(l, "\"phase_scope\":\"shared_batch_non_additive;"
                         "verify_excludes_client_callback\""));
        }
        if (has(l, "\"event\":\"aggregate_end\"")) {
            CHECK(has(l, full_delivery));
            CHECK(has(l, "\"summary_written\":true"));
        }
    }
    if (!bounded) {
        CHECK(res.drained);
        CHECK(res.lines.size() >= 2u);
        CHECK(has(res.lines.front(), "\"event\":\"drain\""));
        CHECK(has(res.lines.front(), full_delivery));
        CHECK(has(res.lines.back(), "\"event\":\"aggregate_end\""));
        CHECK(has(res.lines.back(), full_delivery));
    } else {
        // Bounded socket: partial framing is allowed, but completeness verdict
        // must match the frames actually received; no silent complete claim.
        const uint64_t dc = [&]() -> uint64_t {
            if (res.lines.empty()) return 0u;
            const size_t at = res.lines.front().find("\"detail_chunks\":");
            if (at == std::string::npos) return 0u;
            return uint64_t(std::strtoull(res.lines.front().c_str() + at + 16u, nullptr, 10));
        }();
        const bool complete =
            fs.summary == 1u && fs.end == 1u && uint64_t(fs.detail) == dc && dc > 0u;
        CHECK(res.drained == complete);
        CHECK(!res.drained);
    }
    t.stop_output();
    if (g_log) {
        for (const auto &l : res.lines) std::fwrite(l.data(), 1, l.size(), g_log);
    }
    ::close(p[0]);
    return res;
}

int main(int argc, char **argv) {
    if (argc > 1) {
        g_log = std::fopen(argv[1], "w");
        if (!g_log) {
            std::printf("cannot open %s\n", argv[1]);
            return 2;
        }
    }
    (void)run_sink_case(0xF1310001ULL, 1 << 20, false);
    (void)run_sink_case(0xF1310002ULL, 4096, true);
    if (g_log) std::fclose(g_log);
    std::printf("f13_sink_checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
