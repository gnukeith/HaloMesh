// D263 ordinary-bytes tamper check: run identical ordinary telemetry against
// baseline f20 and delta headers; stdout must be byte-identical.
#include "decision_capture.hpp"
#include "spec_telemetry.hpp"

#include <cstdint>
#include <cstdio>
#include <limits>
#include <string>

using namespace hmrt::dec_cap;
using namespace hmrt::spec_telem;

static uint64_t clk(void *) { return 123456u; }

static DecisionRecord hostile(uint64_t run, uint32_t i) {
    DecisionRecord d{};
    d.run = run; d.step_id = 9; d.step_seq = 2; d.rank = 1; d.seq_id = 40 + i;
    d.slot = i; d.engine_slot = i; d.alloc_gen = UINT64_MAX; d.emitted = i;
    d.emitted_in_run = 7; d.abs_pos = i; d.in_token = 100 + i;
    d.out_token = 200 + i; d.pick.winner = 200 + i;
    return d;
}

int main() {
    for (uint32_t S : {1u, 8u, 16u}) {
        SpecTelemetry t;
        t.set_clock(&clk);
        if (!t.configure(true, 0x0D26300000000000ULL + S)) return 2;
        // step1 decode with ordinary streams + hostile disabled decisions
        t.begin_step_at(1000u);
        t.begin_plan(S);
        for (uint32_t i = 0; i < S; ++i) {
            if (!t.add_stream(i, 0u, 1u, true, DraftSource::None, i + 1u)) return 3;
            t.note_decision(hostile(0x0D26300000000000ULL + S, i));
        }
        for (uint32_t i = 0; i < S; ++i)
            if (!t.complete_plain(i, 1u, false, i + 1u)) return 4;
        if (!t.finalize_step(stdout, 1u, 0, 2000u)) return 5;
        // step2 prefill-only stream + hostile decision (must not emit decisions)
        t.begin_step_at(3000u);
        t.begin_plan(1u);
        StreamCensus pc{};
        pc.committed = 1u; pc.accepted = 1u;
        t.note_prefill_stream(0u, pc);
        t.note_decision(hostile(0x0D26300000000000ULL + S, 3u));
        (void)t.finalize_step(stdout, 2u, 0, 4000u);
        // step3 cancel + failure status
        t.begin_step_at(5000u);
        t.begin_plan(2u);
        t.note_cancel_planned(2, 77u, 3u, 4u);
        t.note_decision(hostile(0x0D26300000000000ULL + S, 4u));
        if (!t.finalize_step(stdout, 3u, 7, 6000u)) return 7;
        t.stop_output();
        DiagnosticSnapshot snap{};
        const bool ok = t.diagnostics(snap);
        std::printf("SNAP %u ok=%d enabled=%d final=%d steps=%llu committed=%llu "
                    "cancelled=%llu failed=%llu att=%llu wr=%llu drop=%llu errno=%d\n",
                    S, ok ? 1 : 0, snap.enabled ? 1 : 0, snap.final ? 1 : 0,
                    (unsigned long long)snap.steps, (unsigned long long)snap.committed,
                    (unsigned long long)snap.cancelled,
                    (unsigned long long)snap.failed_streams,
                    (unsigned long long)snap.records_attempted,
                    (unsigned long long)snap.records_written,
                    (unsigned long long)snap.frames_dropped, snap.error_errno);
    }
    return 0;
}
