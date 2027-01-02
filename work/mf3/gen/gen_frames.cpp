// mf3: real halomesh.spec_telemetry.v1 frame generator.
//
// Drives the pinned producer (read-only include, no source edits) through its
// public SpecTelemetry API and writes the frames it really emits, plus an
// out-of-band final diagnostic snapshot. CPU only, one job, deterministic clock.
//
// usage: gen_frames SCENARIO OUT.jsonl SNAPSHOT.json
#ifndef _GNU_SOURCE
#define _GNU_SOURCE
#endif
#include "spec_telemetry.hpp"

#include <atomic>
#include <cerrno>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <sys/socket.h>
#include <thread>
#include <unistd.h>
#include <vector>

using namespace hmrt::spec_telem;

namespace {

uint64_t g_clock = 1000ull;
uint64_t fake_clock(void *) {
    g_clock += 1000000ull; // 1 ms per read, fully deterministic
    return g_clock;
}

struct Gen {
    SpecTelemetry t;
    FILE *out = nullptr;
    uint64_t engine_steps = 0;
    uint64_t run_id = 0;
    bool sink_mode = false;
    int rx_fd = -1;

    void open(const char *path, uint64_t id) {
        out = std::fopen(path, "wb");
        if (!out) {
            std::perror("fopen");
            std::exit(2);
        }
        run_id = id;
        t.set_clock(&fake_clock, nullptr);
        if (!t.configure(true, run_id)) {
            std::fprintf(stderr, "configure failed\n");
            std::exit(2);
        }
    }

    void begin_step(uint32_t plan_rows) {
        t.begin_step();
        t.begin_plan(plan_rows);
        t.add_phase_ns(Phase::Draft, 200000);
        t.add_phase_ns(Phase::Proposal, 50000);
    }

    // kind: 0 all accepted, 1 rejected, 2 truncated
    bool spec_stream(uint32_t slot, uint64_t gen, uint32_t K, uint32_t M, int kind,
                     const TokenDelivery *d) {
        if (!t.add_stream(slot, K, M, true, DraftSource::DSpine2, gen)) return false;
        VerifyObservation obs{};
        obs.verify_rows = M;
        if (kind == 0) {
            obs.reached = K;
            obs.accepted = K;
            obs.committed = K + 1u;
            obs.outcome = StreamOutcome::AllAccepted;
            obs.stop = StopReason::None;
        } else if (kind == 1) {
            const uint32_t A = K > 1u ? K - 1u : 0u;
            obs.reached = A + 1u;
            obs.accepted = A;
            obs.committed = A + 1u;
            obs.outcome = StreamOutcome::Rejected;
            obs.stop = StopReason::Other;
        } else {
            const uint32_t R = K > 2u ? K - 2u : 0u;
            obs.reached = R;
            obs.accepted = R;
            obs.committed = R;
            obs.outcome = StreamOutcome::Truncated;
            obs.stop = StopReason::Other;
        }
        t.add_phase_ns(Phase::Verify, 300000);
        return t.complete_stream(slot, obs, false, gen, d);
    }

    bool plain_stream(uint32_t slot, uint64_t gen, uint32_t committed, const TokenDelivery *d) {
        if (!t.add_stream(slot, 0u, committed, true, DraftSource::None, gen)) return false;
        t.add_phase_ns(Phase::Verify, 100000);
        return t.complete_plain(slot, committed, false, gen, d);
    }

    // Delivery that accounts for every committed token of the stream.
    static TokenDelivery full_delivery(uint32_t committed) {
        TokenDelivery d;
        d.accepted = committed;
        return d;
    }

    void end_step(int status) {
        if (sink_mode)
            (void)t.finalize_step_sink(engine_steps, status);
        else
            (void)t.finalize_step(out, engine_steps, status);
    }

    void periodic() {
        if (!t.should_emit_periodic(engine_steps)) return;
        if (sink_mode)
            (void)t.maybe_emit_periodic_sink(engine_steps);
        else
            (void)t.maybe_emit_periodic(out, engine_steps);
    }

    void drain(bool complete) {
        if (sink_mode)
            (void)t.emit_drain_sink(engine_steps, complete);
        else
            (void)t.emit_drain(out, engine_steps, complete);
    }

    // Copy whatever the sink actually delivered into the capture file.
    void pump_rx() {
        if (rx_fd < 0) return;
        for (;;) {
            char buf[70000];
            const ssize_t n = ::recv(rx_fd, buf, sizeof(buf), 0);
            if (n > 0) {
                std::fwrite(buf, 1, size_t(n), out);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            break;
        }
    }

    void write_snapshot(const char *path) {
        t.stop_output();
        const DiagnosticSnapshot s = t.final_snapshot();
        FILE *f = std::fopen(path, "wb");
        if (!f) {
            std::perror("snapshot fopen");
            return;
        }
        std::fprintf(
            f,
            "{\"schema\":\"halomesh.spec_telemetry.final.v1\",\"run\":\"%016llx\","
            "\"rank\":0,\"final\":%s,\"drain_ok\":%s,\"final_complete\":%s,"
            "\"post_final_publishes\":%llu,\"configured\":%s,\"active\":%s,"
            "\"failed\":%s,\"error_errno\":%d,"
            "\"records_attempted\":%llu,\"records_written\":%llu,"
            "\"frames_dropped\":%llu,\"write_failures\":%llu,"
            "\"bytes_attempted\":%llu,\"bytes_written\":%llu,\"bytes_dropped\":%llu,"
            "\"partial_messages\":%llu,"
            "\"steps\":%llu,\"decode_steps\":%llu,\"decode_streams\":%llu,"
            "\"spec_streams\":%llu,\"plain_streams\":%llu,\"proposed\":%llu,"
            "\"reached\":%llu,\"accepted\":%llu,\"committed\":%llu,"
            "\"verify_rows\":%llu,\"wasted\":%llu,\"all_accepted\":%llu,"
            "\"rejected\":%llu,\"truncated\":%llu,\"plain\":%llu,\"cancelled\":%llu,"
            "\"failed_streams\":%llu,\"failed_steps\":%llu,"
            "\"aggregates\":%llu,\"detail_attempted\":%llu,\"detail_written\":%llu,"
            "\"detail_dropped\":%llu,\"drain_engine_steps\":%llu,"
            "\"split_aggregates\":%llu,\"split_summary_missing\":%llu,"
            "\"split_end_written\":%llu,\"split_end_missing\":%llu,"
            "\"delivery_accepted\":%llu,\"delivery_refused\":%llu,"
            "\"delivery_suppressed\":%llu,\"delivery_unattempted\":%llu,"
            "\"delivery_streams\":%llu,\"delivery_incomplete_streams\":%llu,"
            "\"callback_ns\":%llu,"
            "\"invalid_slot_streams\":%llu,\"invalid_capacity_streams\":%llu,"
            "\"invalid_capacity_cancels\":%llu,\"unmatched_completions\":%llu,"
            "\"invariant_clamps\":%llu,\"unverified_failed_streams\":%llu,"
            "\"unverified_cancelled_streams\":%llu,"
            "\"unverified_cancelled_planned_unknown\":%llu,"
            "\"unverified_partial_streams\":%llu,\"unverified_partial_unreached\":%llu,"
            "\"slot_gen_count\":%llu,\"slot_gen_overflow\":%llu}\n",
            (unsigned long long)run_id, s.final ? "true" : "false", s.drain_ok ? "true" : "false",
            s.final_complete ? "true" : "false", (unsigned long long)s.post_final_publishes,
            s.configured ? "true" : "false", s.active ? "true" : "false",
            s.failed ? "true" : "false", s.error_errno,
            (unsigned long long)s.records_attempted, (unsigned long long)s.records_written,
            (unsigned long long)s.frames_dropped, (unsigned long long)s.write_failures,
            (unsigned long long)s.bytes_attempted, (unsigned long long)s.bytes_written,
            (unsigned long long)s.bytes_dropped, (unsigned long long)s.partial_messages,
            (unsigned long long)s.steps, (unsigned long long)s.decode_steps,
            (unsigned long long)s.decode_streams, (unsigned long long)s.spec_streams,
            (unsigned long long)s.plain_streams, (unsigned long long)s.proposed,
            (unsigned long long)s.reached, (unsigned long long)s.accepted,
            (unsigned long long)s.committed, (unsigned long long)s.verify_rows,
            (unsigned long long)s.wasted, (unsigned long long)s.all_accepted,
            (unsigned long long)s.rejected, (unsigned long long)s.truncated,
            (unsigned long long)s.plain, (unsigned long long)s.cancelled,
            (unsigned long long)s.failed_streams, (unsigned long long)s.failed_steps,
            (unsigned long long)s.aggregates, (unsigned long long)s.detail_attempted,
            (unsigned long long)s.detail_written, (unsigned long long)s.detail_dropped,
            (unsigned long long)s.drain_engine_steps, (unsigned long long)s.split_aggregates,
            (unsigned long long)s.split_summary_missing, (unsigned long long)s.split_end_written,
            (unsigned long long)s.split_end_missing, (unsigned long long)s.delivery_accepted,
            (unsigned long long)s.delivery_refused, (unsigned long long)s.delivery_suppressed,
            (unsigned long long)s.delivery_unattempted, (unsigned long long)s.delivery_streams,
            (unsigned long long)s.delivery_incomplete_streams, (unsigned long long)s.callback_ns,
            (unsigned long long)s.invalid_slot_streams,
            (unsigned long long)s.invalid_capacity_streams,
            (unsigned long long)s.invalid_capacity_cancels,
            (unsigned long long)s.unmatched_completions, (unsigned long long)s.invariant_clamps,
            (unsigned long long)s.unverified_failed_streams,
            (unsigned long long)s.unverified_cancelled_streams,
            (unsigned long long)s.unverified_cancelled_planned_unknown,
            (unsigned long long)s.unverified_partial_streams,
            (unsigned long long)s.unverified_partial_unreached,
            (unsigned long long)t.slot_gen_count(), (unsigned long long)t.slot_gen_overflow());
        std::fclose(f);
    }
};

// --- scenarios -------------------------------------------------------------

void scenario_healthy_inline(Gen &g) {
    for (uint32_t i = 1; i <= 20; ++i) {
        g.engine_steps = i * 8u;
        g.begin_step(4);
        const uint32_t slot = i % 4u;
        const uint64_t gen = 1u + (i % 2u);
        TokenDelivery d = Gen::full_delivery(1u);
        if (i % 3u == 0u) {
            (void)g.plain_stream(slot, gen, 1u, &d);
            d = Gen::full_delivery(1u);
            (void)g.plain_stream((slot + 1u) % 4u, gen, 1u, &d);
        } else {
            const uint32_t K = 2u + (i % 3u);
            const uint32_t M = K + 2u;
            const int kind = int(i % 3u);
            const uint32_t committed = kind == 0 ? K + 1u : (kind == 1 ? K : K - 2u);
            d = Gen::full_delivery(committed);
            (void)g.spec_stream(slot, gen, K, M, kind, &d);
        }
        g.end_step(0);
        g.periodic();
    }
    g.drain(true);
}

void scenario_healthy_split(Gen &g) {
    // 200 slots and 200 slot-generations: the aggregate outgrows the inline
    // bound, so the producer must emit summary + detail chunks + terminator.
    uint32_t slot = 0;
    for (uint32_t i = 1; i <= 40; ++i) {
        g.engine_steps = i * 8u;
        g.begin_step(8);
        for (uint32_t j = 0; j < 5u && slot < 200u; ++j, ++slot) {
            const uint32_t K = 3u;
            const uint32_t M = 5u;
            TokenDelivery d = Gen::full_delivery(K + 1u);
            (void)g.spec_stream(slot, 1u + (slot % 2u), K, M, 0, &d);
        }
        g.end_step(0);
        g.periodic();
    }
    g.drain(true);
}

void scenario_delivery_refused(Gen &g) {
    for (uint32_t i = 1; i <= 12; ++i) {
        g.engine_steps = i * 8u;
        g.begin_step(4);
        const uint32_t slot = i % 3u;
        const uint64_t gen = 7u;
        const uint32_t K = 2u;
        const uint32_t M = 4u;
        TokenDelivery d;
        if (i == 3u) {
            d.accepted = 1u;
            d.refused = 2u; // callback ran and returned non-zero (latches)
        } else if (i > 3u) {
            d.suppressed = 3u; // refusal already latched
        } else if (i == 2u) {
            d.unattempted = 3u; // no callback on this rank
        } else {
            d.accepted = K + 1u;
        }
        (void)g.spec_stream(slot, gen, K, M, 0, &d);
        g.end_step(0);
        g.periodic();
    }
    g.drain(true);
}

void scenario_cancelled_failed(Gen &g) {
    for (uint32_t i = 1; i <= 10; ++i) {
        g.engine_steps = i * 8u;
        g.begin_step(6);
        const uint32_t slot = i % 4u;
        if (i % 3u == 1u) {
            // planned, never completed -> Failed at build time
            (void)g.t.add_stream(slot, 3u, 5u, true, DraftSource::DSpine2, 11u);
        } else if (i % 3u == 2u) {
            g.t.note_cancel_planned(int(slot), 12u, 3u, 5u);
            g.t.note_cancel(int((slot + 1u) % 4u), 12u);
        } else {
            TokenDelivery d = Gen::full_delivery(3u);
            (void)g.spec_stream(slot, 11u, 2u, 4u, 0, &d);
        }
        g.end_step(0);
        g.periodic();
    }
    g.drain(true);
}

void scenario_invalid_census(Gen &g) {
    for (uint32_t i = 1; i <= 6; ++i) {
        g.engine_steps = i * 8u;
        g.begin_step(8);
        if (i == 2u) {
            // slot out of range: refused, planned work kept in the census
            (void)g.t.add_stream(300u, 4u, 6u, true, DraftSource::DSpine2, 1u);
            (void)g.t.add_stream(1000u, 2u, 3u, true, DraftSource::DSpine2, 1u);
        } else if (i == 3u) {
            // step record table full: 300 accepted slots, the rest refused
            for (uint32_t s = 0; s < 300u; ++s)
                (void)g.t.add_stream(s % 256u, 2u, 3u, true, DraftSource::DSpine2, 1u);
        } else if (i == 4u) {
            // completion with no planned record behind it
            VerifyObservation obs{};
            obs.reached = 1u;
            obs.accepted = 1u;
            obs.committed = 2u;
            obs.verify_rows = 3u;
            obs.outcome = StreamOutcome::AllAccepted;
            (void)g.t.complete_stream(9u, obs, false, 99u, nullptr);
        } else {
            TokenDelivery d = Gen::full_delivery(3u);
            (void)g.spec_stream(i % 4u, 1u, 2u, 4u, 0, &d);
        }
        g.end_step(0);
        g.periodic();
    }
    g.drain(true);
}

void scenario_generation_overflow(Gen &g) {
    // 300 distinct (slot, alloc_gen) pairs: the generation table holds 256.
    uint32_t made = 0;
    for (uint32_t i = 1; i <= 30; ++i) {
        g.engine_steps = i * 8u;
        g.begin_step(10);
        for (uint32_t j = 0; j < 10u && made < 300u; ++j, ++made) {
            const uint32_t slot = made % 256u;
            const uint64_t gen = 1u + (made / 256u);
            TokenDelivery d = Gen::full_delivery(3u);
            (void)g.spec_stream(slot, gen, 2u, 4u, 0, &d);
        }
        g.end_step(0);
        g.periodic();
    }
    g.drain(true);
}

void scenario_combined(Gen &g) {
    // Kitchen sink: split aggregate, mixed outcomes, cancelled/failed streams,
    // refused delivery, periodic and drain, all in one history.
    uint32_t slot = 0;
    for (uint32_t i = 1; i <= 32; ++i) {
        g.engine_steps = i * 8u;
        g.begin_step(10);
        for (uint32_t j = 0; j < 6u && slot < 180u; ++j, ++slot) {
            const uint64_t gen = 1u + (slot % 3u);
            const int kind = int(slot % 3u);
            const uint32_t K = 2u + (slot % 2u);
            const uint32_t M = K + 3u;
            const uint32_t committed = kind == 0 ? K + 1u : (kind == 1 ? K : K - 2u);
            TokenDelivery d = Gen::full_delivery(committed);
            if (slot % 17u == 5u && committed >= 1u) {
                d.accepted = committed - 1u;
                d.refused = 1u;
            }
            (void)g.spec_stream(slot, gen, K, M, kind, &d);
        }
        if (i % 5u == 0u) g.t.note_cancel_planned(int(i % 4u), 42u, 3u, 5u);
        if (i % 7u == 0u) (void)g.t.add_stream(i % 4u, 3u, 5u, true, DraftSource::DSpine2, 43u);
        g.end_step(i == 9u ? 1 : 0);
        g.periodic();
    }
    g.drain(true);
}

// A caller that reports more delivered tokens than the stream committed. The
// producer copies the delivery verbatim, so the frame carries the contradiction.
void scenario_delivery_overreport(Gen &g) {
    for (uint32_t i = 1; i <= 6; ++i) {
        g.engine_steps = i * 8u;
        g.begin_step(4);
        const uint32_t K = 2u;
        const uint32_t M = 4u;
        TokenDelivery d = Gen::full_delivery(K + 1u);
        if (i == 3u) d.accepted = K + 5u; // more callback outcomes than commits
        (void)g.spec_stream(i % 3u, 5u, K, M, 0, &d);
        g.end_step(0);
        g.periodic();
    }
    g.drain(true);
}

// Producer-side loss with a live reader: the sink is a real descriptor and a
// reader thread drains it, so most frames arrive and a burst still overflows.
void scenario_producer_loss_stream(Gen &g, const char *path, uint64_t run_id) {
    int fds[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, fds) != 0) {
        std::perror("socketpair");
        std::exit(2);
    }
    int sndbuf = 2048;
    (void)::setsockopt(fds[1], SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    g.open(path, run_id);
    g.sink_mode = true;
    g.rx_fd = -1;
    if (!g.t.start_output_fd(fds[1])) {
        std::fprintf(stderr, "start_output_fd failed\n");
        std::exit(2);
    }
    std::atomic<bool> stop{false};
    std::thread reader([&] {
        for (;;) {
            char buf[70000];
            const ssize_t n = ::recv(fds[0], buf, sizeof(buf), 0);
            if (n > 0) {
                std::fwrite(buf, 1, size_t(n), g.out);
                continue;
            }
            if (n < 0 && errno == EINTR) continue;
            if (n < 0 && (errno == EAGAIN || errno == EWOULDBLOCK)) {
                if (stop.load()) break;
                ::usleep(200);
                continue;
            }
            break;
        }
    });
    uint32_t slot = 0;
    for (uint32_t i = 1; i <= 40; ++i) {
        g.engine_steps = i * 8u;
        g.begin_step(8);
        for (uint32_t j = 0; j < 5u && slot < 200u; ++j, ++slot) {
            TokenDelivery d = Gen::full_delivery(4u);
            (void)g.spec_stream(slot, 1u + (slot % 2u), 3u, 5u, 0, &d);
        }
        g.end_step(0);
        g.periodic();
    }
    g.drain(true);
    stop.store(true);
    reader.join();
    g.rx_fd = fds[0];
    g.pump_rx();
    g.rx_fd = -1;
    ::close(fds[0]);
}

// Producer-side loss: a real descriptor sink with a tiny send buffer that is
// never pumped while frames are emitted, so the producer itself drops frames
// and discloses them in its ledger and split census.
void scenario_producer_loss(Gen &g, const char *path, uint64_t run_id) {
    int fds[2] = {-1, -1};
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, fds) != 0) {
        std::perror("socketpair");
        std::exit(2);
    }
    int sndbuf = 4096;
    (void)::setsockopt(fds[1], SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    g.open(path, run_id);
    g.sink_mode = true;
    g.rx_fd = fds[0];
    if (!g.t.start_output_fd(fds[1])) {
        std::fprintf(stderr, "start_output_fd failed\n");
        std::exit(2);
    }
    uint32_t slot = 0;
    for (uint32_t i = 1; i <= 40; ++i) {
        g.engine_steps = i * 8u;
        g.begin_step(8);
        for (uint32_t j = 0; j < 5u && slot < 200u; ++j, ++slot) {
            TokenDelivery d = Gen::full_delivery(4u);
            (void)g.spec_stream(slot, 1u + (slot % 2u), 3u, 5u, 0, &d);
        }
        g.end_step(0);
        g.periodic();
        if (i == 20u) g.pump_rx(); // drain once, then let the buffer fill again
    }
    g.drain(true);
    g.pump_rx();
}

} // namespace

int main(int argc, char **argv) {
    if (argc != 4) {
        std::fprintf(stderr, "usage: %s SCENARIO OUT.jsonl SNAPSHOT.json\n", argv[0]);
        return 2;
    }
    const std::string scenario = argv[1];
    Gen g;
    uint64_t run_id = 0x6d66303030303031ull; // "mf300001"
    if (scenario == "healthy_inline") {
        g.open(argv[2], run_id);
        scenario_healthy_inline(g);
    } else if (scenario == "healthy_split") {
        g.open(argv[2], run_id + 1u);
        scenario_healthy_split(g);
    } else if (scenario == "delivery_refused") {
        g.open(argv[2], run_id + 2u);
        scenario_delivery_refused(g);
    } else if (scenario == "cancelled_failed") {
        g.open(argv[2], run_id + 3u);
        scenario_cancelled_failed(g);
    } else if (scenario == "invalid_census") {
        g.open(argv[2], run_id + 4u);
        scenario_invalid_census(g);
    } else if (scenario == "generation_overflow") {
        g.open(argv[2], run_id + 5u);
        scenario_generation_overflow(g);
    } else if (scenario == "combined") {
        g.open(argv[2], run_id + 6u);
        scenario_combined(g);
    } else if (scenario == "producer_loss") {
        scenario_producer_loss(g, argv[2], run_id + 7u);
    } else if (scenario == "delivery_overreport") {
        g.open(argv[2], run_id + 8u);
        scenario_delivery_overreport(g);
    } else if (scenario == "producer_loss_stream") {
        scenario_producer_loss_stream(g, argv[2], run_id + 9u);
    } else {
        std::fprintf(stderr, "unknown scenario %s\n", scenario.c_str());
        return 2;
    }
    std::fflush(g.out);
    std::fclose(g.out);
    g.out = nullptr;
    g.write_snapshot(argv[3]);
    return 0;
}
