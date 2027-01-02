// D263 v5 prior-consumer fixture: ordinary steps + one explicit decisions_refused
// frame, drain, compact final snapshot. No fitted v2 decisions here (v5 rejects
// v2 frames without its MF8 keys; tested separately).
#include "decision_capture.hpp"
#include "spec_telemetry.hpp"
#include <cstdint>
#include <cstdio>
#include <limits>

using namespace hmrt::dec_cap;
using namespace hmrt::spec_telem;

static uint64_t clk(void *) { return 500000u; }

static DecisionRecord ref_rec(uint64_t run, uint32_t i) {
    constexpr uint32_t u32 = std::numeric_limits<uint32_t>::max();
    constexpr uint64_t u64 = std::numeric_limits<uint64_t>::max();
    DecisionRecord d{};
    d.run = run; d.step_id = u64; d.step_seq = u32; d.rank = u32; d.seq_id = u32;
    d.slot = u32; d.engine_slot = u32; d.slot_index = u32; d.alloc_gen = u64;
    d.emitted = i; d.emitted_in_run = 255; d.tier = 255; d.prior_len = u32;
    d.prior_lo = u64; d.prior_hi = u64; d.abs_pos = u32; d.in_token = u32;
    d.kind = u32; d.row_flags = u32; d.mask = u32; d.row_index = u32; d.rows = u32;
    d.nslots = u32; d.token_offset = u32; d.token_count = u32; d.plan_flags = u32;
    d.spec_cell = u32; d.pages_used = u32; d.page_last = u32; d.pages_lo = u64;
    d.pages_hi = u64; d.prefix_scope = u64; d.prefix_target = u32; d.prefix_id = u32;
    d.prefix_start = u32; d.prefix_end = u32;
    for (auto &c : d.prefix_cuts) c = u32;
    d.prefix_digest_lo = u64; d.prefix_digest_hi = u64;
    d.temp_bits = u32; d.top_p_bits = u32; d.top_k = u32; d.max_tokens = u32;
    d.eos_id = u32; d.sp_flags = u32; d.draft_source = u32; d.external_source = u32;
    d.seed = u64;
    for (uint32_t r = 0; r < kRanks; ++r) {
        d.pick.tok[r] = u32; d.pick.score_bits[r] = u32; d.pick.shard_chk[r] = u32;
    }
    d.pick.winner = u32; d.pick.winner_rank = 255; d.pick.ranks_present = 255;
    d.out_token = u32; d.event_flags = u32; d.eos_hit = u32;
    return d;
}

int main(int argc, char **argv) {
    if (argc != 3) return 2;
    FILE *cap = std::fopen(argv[1], "wb");
    if (!cap) return 3;
    SpecTelemetry t;
    t.set_clock(&clk);
    const uint64_t run = 0x00D26300A5A50001ULL;
    if (!t.configure(true, run) || !t.enable_synthetic_decisions()) return 4;
    // step1 ordinary decode
    t.begin_step_at(1000u);
    t.begin_plan(1u);
    if (!t.add_stream(0u, 0u, 1u, true, DraftSource::None, 11u)) return 5;
    if (!t.complete_plain(0u, 1u, false, 11u)) return 6;
    if (!t.finalize_step(cap, 1u, 0, 2000u)) return 7;
    // step2 decode + 60 max decisions => decisions_refused v1 accounting frame
    t.begin_step_at(3000u);
    t.begin_plan(1u);
    if (!t.add_stream(1u, 0u, 1u, true, DraftSource::None, 12u)) return 8;
    for (uint32_t i = 0; i < 70u; ++i) t.note_decision(ref_rec(run, i));
    if (!t.complete_plain(1u, 1u, false, 12u)) return 9;
    if (!t.finalize_step(cap, 2u, 0, 4000u)) return 10;
    if (!t.emit_drain(cap, 2u, true)) return 11;
    std::fflush(cap);
    t.stop_output();
    DiagnosticSnapshot ds{};
    const bool ok = t.diagnostics(ds);
    FILE *snap = std::fopen(argv[2], "wb");
    if (!snap) return 12;
    // Compact snapshot, no v2 counters (v1 run), same keys as d165 write_snapshot.
    std::fprintf(snap,
        "{\"diagnostics_ok\":%s,\"final\":%s,\"drain_ok\":%s,\"final_complete\":%s,"
        "\"steps\":%llu,\"failed_steps\":%llu,\"committed\":%llu,\"callback_ns\":%llu,"
        "\"drain_engine_steps\":%llu,\"delivery_accepted\":%llu,\"delivery_refused\":%llu,"
        "\"delivery_suppressed\":%llu,\"delivery_unattempted\":%llu,"
        "\"unsubmitted_known_bytes\":%llu,\"unsubmitted_unknown_records\":%llu,"
        "\"frames_dropped\":%llu,\"write_failures\":%llu,\"records_attempted\":%llu,"
        "\"records_written\":%llu,\"bytes_written\":%llu}\n",
        ok ? "true" : "false", ds.final ? "true" : "false",
        ds.drain_ok ? "true" : "false", ds.final_complete ? "true" : "false",
        (unsigned long long)ds.steps, (unsigned long long)ds.failed_steps,
        (unsigned long long)ds.committed, (unsigned long long)ds.callback_ns,
        (unsigned long long)ds.drain_engine_steps,
        (unsigned long long)ds.delivery_accepted, (unsigned long long)ds.delivery_refused,
        (unsigned long long)ds.delivery_suppressed, (unsigned long long)ds.delivery_unattempted,
        (unsigned long long)ds.unsubmitted_known_bytes,
        (unsigned long long)ds.unsubmitted_unknown_records,
        (unsigned long long)ds.frames_dropped, (unsigned long long)ds.write_failures,
        (unsigned long long)ds.records_attempted, (unsigned long long)ds.records_written,
        (unsigned long long)ds.bytes_written);
    std::fclose(snap);
    std::fclose(cap);
    return 0;
}
