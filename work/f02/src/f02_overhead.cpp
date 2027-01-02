// f02_overhead.cpp -- cost of the d62 telemetry: disabled path, enabled per-step
// path (record build, publish, send) and the periodic aggregate at scale.
// Dev CPU only, one job, one core, no network, anonymous socketpair, alarm-bounded.
// The sink is drained on the same core in the same thread, so the reader cost is
// measured separately and subtracted instead of hiding behind a second core.
#include "f02_common.hpp"

#include <chrono>

static uint64_t g_clock_calls = 0;
static uint64_t counting_clock(void *) { ++g_clock_calls; return 1000ull + g_clock_calls; }

static double median5(double *v) {
    for (int i = 0; i < 5; ++i)
        for (int j = i + 1; j < 5; ++j)
            if (v[j] < v[i]) { const double t = v[i]; v[i] = v[j]; v[j] = t; }
    return v[2];
}

// Exactly the telemetry calls the patched engine makes for one S-stream decode step.
static void telemetry_step(SpecTelemetry &t, uint64_t engine_steps, uint32_t S,
                           const std::vector<VerifyObservation> &obs) {
    t.begin_step();
    t.begin_plan(S * 4u);
    for (uint32_t i = 0; i < S; ++i) t.add_stream(i, 3u, 4u, true, DraftSource::DSpark, 1u);
    HostPhase draft(t, Phase::Draft);
    HostPhase verify(t, Phase::Verify);
    for (uint32_t i = 0; i < S; ++i) t.complete_stream(i, obs[i], false, 1u);
    HostPhase rollback(t, Phase::Rollback);
    HostPhase proposal(t, Phase::Proposal);
    t.finalize_step_queued(engine_steps, 0, 0);
    t.maybe_emit_periodic_queued(engine_steps);
}

static std::vector<VerifyObservation> make_obs(uint32_t S) {
    std::vector<VerifyObservation> v;
    for (uint32_t i = 0; i < S; ++i) {
        Stream s; s.slot = i; s.gen = 1; s.K = 3; s.verify_rows = 4;
        if (i % 2) { s.accept = 3; s.emitted = 4; s.committed = 4; }
        else { s.accept = 1; s.rejected = true; s.emitted = 2; s.committed = 2; }
        v.push_back(build(s).obs);
    }
    return v;
}

int main() {
    alarm(180);

    std::printf("sizes: Counts=%zu SlotStats=%zu SlotGenStats=%zu PendingStream=%zu "
                "StepScratch=%zu SpecState=%zu SpecTelemetry=%zu DiagChannel=%zu\n",
                sizeof(Counts), sizeof(SlotStats), sizeof(SlotGenStats), sizeof(PendingStream),
                sizeof(StepScratch), sizeof(SpecState), sizeof(SpecTelemetry), sizeof(DiagChannel));

    // ---- 1. disabled: zero clock calls, and what it costs ------------------
    {
        SpecTelemetry t;
        t.set_clock(counting_clock, nullptr);
        CHECK(t.configure(false, 0), "disabled configure");
        CHECK(!t.enabled(), "disabled state");
        const auto obs = make_obs(8);
        double samples[5];
        for (int rep = 0; rep < 5; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t i = 1; i <= 200000; ++i) telemetry_step(t, i, 8, obs);
            const auto t1 = std::chrono::steady_clock::now();
            samples[rep] = std::chrono::duration<double, std::nano>(t1 - t0).count() / 200000.0;
        }
        CHECK(g_clock_calls == 0, "disabled path made %llu clock calls",
              (unsigned long long)g_clock_calls);
        CHECK(t.total_stats().steps == 0 && t.total_stats().proposed == 0, "disabled path recorded nothing");
        std::printf("disabled: %.1f ns per 8-stream step (median of 5 x 200k), clock calls=%llu\n",
                    median5(samples), (unsigned long long)g_clock_calls);
    }

    // ---- 2. enabled without a sink: build + publish + drop -----------------
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0x1), "enabled configure");
        const auto obs = make_obs(8);
        double samples[5];
        for (int rep = 0; rep < 5; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t i = 1; i <= 20000; ++i) telemetry_step(t, i, 8, obs);
            const auto t1 = std::chrono::steady_clock::now();
            samples[rep] = std::chrono::duration<double, std::nano>(t1 - t0).count() / 20000.0;
        }
        const OutputHealth h = t.output_health();
        std::printf("enabled, no sink: %.1f ns per 8-stream step; records attempted=%llu written=%llu "
                    "dropped=%llu bytes=%llu (%.0f B/record)\n", median5(samples),
                    (unsigned long long)h.records_attempted, (unsigned long long)h.records_written,
                    (unsigned long long)h.frames_dropped, (unsigned long long)h.bytes_attempted,
                    double(h.bytes_attempted) / double(h.records_attempted));
        CHECK(h.records_written == 0 && h.frames_dropped == h.records_attempted, "no-sink ledger");
    }

    // ---- 3. enabled with a sink drained in-loop: build + publish + send ----
    {
        Pair p;
        CHECK(p.open_pair(), "sink pair");
        SpecTelemetry t;
        CHECK(t.configure(true, 0x2), "enabled configure");
        CHECK(t.start_output_fd(p.hand_over()), "start sink");
        const auto obs = make_obs(8);
        double samples[5];
        double drain_ns = 0.0;
        uint64_t msgs = 0;
        for (int rep = 0; rep < 5; ++rep) {
            const auto t0 = std::chrono::steady_clock::now();
            for (uint32_t i = 1; i <= 20000; ++i) {
                telemetry_step(t, i, 8, obs);
                const auto d0 = std::chrono::steady_clock::now();
                msgs += p.drain();
                const auto d1 = std::chrono::steady_clock::now();
                drain_ns += std::chrono::duration<double, std::nano>(d1 - d0).count();
            }
            const auto t1 = std::chrono::steady_clock::now();
            samples[rep] = std::chrono::duration<double, std::nano>(t1 - t0).count() / 20000.0;
        }
        const OutputHealth h = t.output_health();
        const double total = median5(samples);
        const double per_step_drain = drain_ns / 100000.0;
        std::printf("enabled, in-loop drained sink: %.1f ns per 8-stream step total, of which "
                    "%.1f ns is the test reader; writer side %.1f ns; written=%llu dropped=%llu "
                    "bytes_written=%llu msgs=%llu\n", total, per_step_drain, total - per_step_drain,
                    (unsigned long long)h.records_written, (unsigned long long)h.frames_dropped,
                    (unsigned long long)h.bytes_written, (unsigned long long)msgs);
        CHECK(h.frames_dropped == 0, "in-loop drained sink must not drop (%llu)",
              (unsigned long long)h.frames_dropped);
        CHECK(h.records_written == h.records_attempted, "in-loop drained sink wrote everything");
        CHECK(msgs == h.records_written, "one message per record (%llu vs %llu)",
              (unsigned long long)msgs, (unsigned long long)h.records_written);
        t.stop_output();
    }

    // ---- 4. one aggregate at 256 generations ------------------------------
    for (int big_buffer = 0; big_buffer <= 1; ++big_buffer) {
        Pair p;
        CHECK(p.open_pair(), "agg pair");
        if (big_buffer) {
            const int want = 4 * 1024 * 1024;
            CHECK(::setsockopt(p.w, SOL_SOCKET, SO_SNDBUF, &want, sizeof want) == 0, "SO_SNDBUF");
        }
        SpecTelemetry t;
        CHECK(t.configure(true, 0x3 + uint64_t(big_buffer)), "agg configure");
        CHECK(t.start_output_fd(p.hand_over()), "agg start");
        const auto obs = make_obs(1);
        for (uint32_t g = 1; g <= 256; ++g) {
            t.begin_step();
            t.begin_plan(4);
            t.add_stream(0, 3, 4, true, DraftSource::DSpark, g);
            t.complete_stream(0, obs[0], false, g);
            t.finalize_step_queued(g, 0, 0);
            if ((g % 16u) == 0u) p.drain();
        }
        p.drain();
        const uint64_t before = t.output_health().records_attempted;
        const uint64_t bytes_before = t.output_health().bytes_attempted;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = t.maybe_emit_periodic_queued(256);
        const auto t1 = std::chrono::steady_clock::now();
        const OutputHealth h = t.output_health();
        const size_t got = p.drain();
        size_t ends = 0, summaries = 0, details = 0;
        for (const auto &m : p.got) {
            if (m.find("\"event\":\"aggregate_end\"") != std::string::npos) ++ends;
            else if (m.find("\"event\":\"periodic\"") != std::string::npos) ++summaries;
            else if (m.find("\"event\":\"aggregate_detail\"") != std::string::npos) ++details;
        }
        std::printf("aggregate at 256 generations (sndbuf %s): ok=%d sends=%llu received=%zu "
                    "(summary=%zu detail=%zu end=%zu) dropped=%llu bytes=%llu wall=%.3f ms\n",
                    big_buffer ? "4MiB" : "default", int(ok),
                    (unsigned long long)(h.records_attempted - before), got, summaries, details,
                    ends, (unsigned long long)h.frames_dropped,
                    (unsigned long long)(h.bytes_attempted - bytes_before),
                    std::chrono::duration<double, std::milli>(t1 - t0).count());
        CHECK(ok, "aggregate summary must be written");
        CHECK(h.records_attempted - before == 260, "expected 260 records in the split aggregate (%llu)",
              (unsigned long long)(h.records_attempted - before));
        if (!big_buffer) {
            CHECK(ends == 0, "with the default buffer the aggregate_end record is lost (%zu)", ends);
            CHECK(details < 256, "with the default buffer most detail records are lost (%zu)", details);
        } else {
            CHECK(ends == 1 && details == 258,
                  "enlarged buffer should carry every record (end=%zu detail=%zu)", ends, details);
        }
        t.stop_output();
    }

    // ---- 4b. inline aggregate with a small, realistic generation count ----
    {
        Pair p;
        CHECK(p.open_pair(), "inline agg pair");
        SpecTelemetry t;
        CHECK(t.configure(true, 0x7), "inline agg configure");
        CHECK(t.start_output_fd(p.hand_over()), "inline agg start");
        const auto obs = make_obs(8);
        for (uint32_t g = 1; g <= 8; ++g)
            for (uint32_t i = 0; i < 8; ++i) {
                t.begin_step();
                t.begin_plan(4);
                t.add_stream(i, 3, 4, true, DraftSource::DSpark, g);
                t.complete_stream(i, obs[i], false, g);
                t.finalize_step_queued(1, 0, 0);
            }
        p.drain();
        const uint64_t before = t.output_health().records_attempted;
        const uint64_t bytes_before = t.output_health().bytes_attempted;
        const auto t0 = std::chrono::steady_clock::now();
        const bool ok = t.maybe_emit_periodic_queued(128);
        const auto t1 = std::chrono::steady_clock::now();
        const OutputHealth h = t.output_health();
        const size_t got = p.drain();
        std::printf("inline aggregate (8 slots x 8 generations): ok=%d sends=%llu received=%zu bytes=%llu "
                    "wall=%.3f ms\n", int(ok),
                    (unsigned long long)(h.records_attempted - before), got,
                    (unsigned long long)(h.bytes_attempted - bytes_before),
                    std::chrono::duration<double, std::milli>(t1 - t0).count());
        // 8 slots x 8 generations is already ~35 KB, far above kInlineAggregateBytes,
        // so even a small realistic state splits into dozens of detail records.
        CHECK(ok && h.records_attempted - before == 75,
              "expected 75 records for 8 slots x 8 generations (%llu)",
              (unsigned long long)(h.records_attempted - before));
        CHECK(got == 75, "all 75 records must arrive on a pre-drained socket (%zu)", got);
        t.stop_output();
    }

    // ---- 6. cost attribution ----------------------------------------------
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0x9), "attrib configure");
        const auto obs1 = make_obs(1);
        const auto obs8 = make_obs(8);
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < 100000; ++i) t.begin_step();
        const auto t1 = std::chrono::steady_clock::now();
        for (uint32_t i = 1; i <= 100000; ++i) telemetry_step(t, i, 1, obs1);
        const auto t2 = std::chrono::steady_clock::now();
        std::printf("attribution: begin_step alone %.1f ns; full 1-stream step %.1f ns (no sink)\n",
                    std::chrono::duration<double, std::nano>(t1 - t0).count() / 100000.0,
                    std::chrono::duration<double, std::nano>(t2 - t1).count() / 100000.0);
        (void)obs8;
        t.stop_output();
    }

    // ---- 5. emit cadence ---------------------------------------------------
    {
        CHECK(!should_emit_periodic(0), "step 0 must not emit");
        CHECK(!should_emit_periodic(1) && !should_emit_periodic(127), "no early emit");
        CHECK(should_emit_periodic(128) && should_emit_periodic(256), "emit every 128");
        CHECK(concurrency_bucket(1) == 0 && concurrency_bucket(2) == 1 && concurrency_bucket(3) == 2 &&
              concurrency_bucket(4) == 2 && concurrency_bucket(5) == 3 && concurrency_bucket(8) == 3 &&
              concurrency_bucket(9) == 4 && concurrency_bucket(256) == 4, "bucket edges");
    }

    return finish("f02_overhead");
}