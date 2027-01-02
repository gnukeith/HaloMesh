// D278 framing/disabled controls with maximally-wide SampleTrace fields.
#include "decision_capture.hpp"
#include "spec_telemetry.hpp"
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <limits>
#include <string>
#include <vector>
using namespace hmrt::dec_cap;
using namespace hmrt::spec_telem;
static int g_checks = 0, g_fail = 0;
#define CHECK(x) do { ++g_checks; if (!(x)) { ++g_fail; std::printf("FAIL %d: %s\n", __LINE__, #x); } } while (0)
static uint64_t clk(void *) { return 7777u; }
static std::string line_of(SpecTelemetry &t, uint64_t es, int st, bool *okp = nullptr) {
    FILE *f = std::tmpfile();
    if (!f) return {};
    const bool ok = t.finalize_step(f, es, st, 2000u);
    if (okp) *okp = ok;
    std::fflush(f); std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f); std::fseek(f, 0, SEEK_SET);
    std::string s(size_t(n > 0 ? n : 0), '\0');
    if (n > 0) s.resize(std::fread(s.data(), 1, size_t(n), f));
    std::fclose(f);
    if (!s.empty() && s.back() == '\n') s.pop_back();
    return s;
}
static DecisionRecord make_max() {
    constexpr uint32_t u32 = UINT32_MAX;
    constexpr uint64_t u64 = UINT64_MAX;
    DecisionRecord d{};
    d.run = u64; d.step_id = u64; d.step_seq = u32; d.rank = u32; d.seq_id = u32;
    d.slot = u32; d.engine_slot = u32; d.slot_index = u32; d.alloc_gen = u64;
    d.emitted = u32; d.emitted_in_run = 255; d.tier = 255; d.prior_len = u32;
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
    d.smp.draw_id = u64; d.smp.chosen_row = u32; d.smp.sampled = u32;
    d.smp.origin = 255; d.smp.path = 255; d.smp.relation = 255; d.smp.draws = 255;
    d.smp.accepted_before = 65535; d.smp.flags = 65535;
    return d;
}
static std::string step_with(const std::vector<DecisionRecord> &rs, uint64_t run,
                             bool synthetic = true, uint32_t streams = 1u) {
    SpecTelemetry t;
    t.set_clock(&clk);
    CHECK(t.configure(true, run));
    if (synthetic) CHECK(t.enable_synthetic_decisions());
    t.begin_step_at(1000u);
    t.begin_plan(streams);
    for (uint32_t i = 0; i < streams; ++i)
        CHECK(t.add_stream(i, 0u, 1u, true, DraftSource::None, 9u + i));
    for (const auto &d : rs) t.note_decision(d);
    for (uint32_t i = 0; i < streams; ++i)
        CHECK(t.complete_plain(i, 1u, false, 9u + i));
    return line_of(t, 1u, 0);
}
static size_t digits(uint64_t v) { size_t n = 1; while (v >= 10) { v /= 10; ++n; } return n; }
static void zero_decimals(DecisionRecord &d) {
    d.step_id = 0; d.alloc_gen = 0; d.step_seq = 0; d.rank = 0; d.seq_id = 0;
    d.slot = 0; d.engine_slot = 0; d.slot_index = 0; d.emitted = 0;
    d.emitted_in_run = 0; d.tier = 0; d.prior_len = 0; d.abs_pos = 0; d.in_token = 0;
    d.kind = 0; d.row_flags = 0; d.mask = 0; d.row_index = 0; d.rows = 0;
    d.nslots = 0; d.token_offset = 0; d.token_count = 0; d.plan_flags = 0;
    d.spec_cell = 0; d.pages_used = 0; d.page_last = 0; d.prefix_target = 0;
    d.prefix_id = 0; d.prefix_start = 0; d.prefix_end = 0;
    for (auto &c : d.prefix_cuts) c = 0;
    d.temp_bits = 0; d.top_p_bits = 0; d.top_k = 0; d.max_tokens = 0; d.eos_id = 0;
    d.sp_flags = 0; d.draft_source = 0; d.external_source = 0;
    for (uint32_t r = 0; r < kRanks; ++r) {
        d.pick.tok[r] = 0; d.pick.score_bits[r] = 0; d.pick.shard_chk[r] = 0;
    }
    d.pick.winner = 0; d.out_token = 0; d.event_flags = 0; d.eos_hit = 0;
    d.smp.chosen_row = 0; d.smp.sampled = 0; d.smp.origin = 0; d.smp.path = 0;
    d.smp.relation = 0; d.smp.draws = 0; d.smp.accepted_before = 0; d.smp.flags = 0;
}
static bool bump_one(DecisionRecord &d) {
    auto b32 = [](uint32_t &v) -> bool {
        if (v == UINT32_MAX) return false;
        const size_t dg = digits(v);
        if (dg >= 10) return false;
        uint32_t p = 1;
        for (size_t i = 0; i < dg; ++i) p *= 10u;
        v = p;
        return true;
    };
    auto b64 = [](uint64_t &v) -> bool {
        if (v == UINT64_MAX) return false;
        const size_t dg = digits(v);
        if (dg >= 20) return false;
        uint64_t p = 1;
        for (size_t i = 0; i < dg; ++i) p *= 10ULL;
        v = p;
        return true;
    };
    if (b64(d.step_id)) return true;
    if (b64(d.alloc_gen)) return true;
    if (b32(d.step_seq)) return true;
    if (b32(d.rank)) return true;
    if (b32(d.seq_id)) return true;
    if (b32(d.emitted)) return true;
    if (b32(d.prior_len)) return true;
    if (b32(d.abs_pos)) return true;
    if (b32(d.in_token)) return true;
    if (b32(d.kind)) return true;
    if (b32(d.row_flags)) return true;
    if (b32(d.mask)) return true;
    if (b32(d.row_index)) return true;
    if (b32(d.rows)) return true;
    if (b32(d.slot_index)) return true;
    if (b32(d.engine_slot)) return true;
    if (b32(d.slot)) return true;
    if (b32(d.nslots)) return true;
    if (b32(d.token_offset)) return true;
    if (b32(d.token_count)) return true;
    if (b32(d.plan_flags)) return true;
    if (b32(d.spec_cell)) return true;
    if (b32(d.pages_used)) return true;
    if (b32(d.page_last)) return true;
    if (b32(d.prefix_target)) return true;
    if (b32(d.prefix_id)) return true;
    if (b32(d.prefix_start)) return true;
    if (b32(d.prefix_end)) return true;
    for (auto &c : d.prefix_cuts) if (b32(c)) return true;
    if (b32(d.temp_bits)) return true;
    if (b32(d.top_p_bits)) return true;
    if (b32(d.top_k)) return true;
    if (b32(d.max_tokens)) return true;
    if (b32(d.eos_id)) return true;
    if (b32(d.sp_flags)) return true;
    if (b32(d.draft_source)) return true;
    if (b32(d.external_source)) return true;
    for (uint32_t r = 0; r < kRanks; ++r) {
        if (b32(d.pick.tok[r])) return true;
        if (b32(d.pick.score_bits[r])) return true;
        if (b32(d.pick.shard_chk[r])) return true;
    }
    if (b32(d.pick.winner)) return true;
    if (b32(d.out_token)) return true;
    if (b32(d.event_flags)) return true;
    if (b32(d.eos_hit)) return true;
    if (b32(d.smp.chosen_row)) return true;
    if (b32(d.smp.sampled)) return true;
    return false;
}
int main(int argc, char **argv) {
    std::string outdir = argc > 1 ? argv[1] : "out/controls";
    const DecisionRecord m = make_max();
    const size_t need = render_json(nullptr, 0, m);
    CHECK(need > 0 && need <= kMaxDecisionJsonBytes);
    CHECK(sizeof(DecisionRecord) <= 384u);
    std::vector<char> buf(need + 8, char(0xA5));
    CHECK(render_json(buf.data(), need, m) == 0u);
    bool untouched = true; for (char c : buf) if (uint8_t(c) != 0xA5) untouched = false;
    CHECK(untouched);
    CHECK(render_json(buf.data(), need + 1u, m) == need);
    CHECK(buf[need] == '\0');
    std::string one = step_with({m}, 0xD278C00000000001ULL);
    CHECK(one.size() + 1u <= kMaxRecordBytes);
    CHECK(one.find("\"smp\":[255,255,4294967295,4294967295,\"ffffffffffffffff\",255,255,65535,65535]") != std::string::npos);
    // Exact 64 KiB with D278 max-family rows: start below target, widen to hit it.
    const size_t base_len = one.size() - need;
    uint32_t n = uint32_t((kMaxRecordBytes - 1u - base_len) / need) + 1u;
    CHECK(n > 1 && n <= kMaxDecisions);
    std::vector<DecisionRecord> exact(n, m);
    std::string line = step_with(exact, 0xD278C00000000002ULL);
    for (uint32_t i = 0; i < n && (line.find("\"decisions\":[") == std::string::npos ||
                                   line.size() > kMaxRecordBytes); ++i) {
        zero_decimals(exact[i]);
        line = step_with(exact, 0xD278C00000000003ULL);
    }
    const size_t target = kMaxRecordBytes - 1u; // render_line strips trailing newline
    CHECK(line.find("\"decisions\":[") != std::string::npos);
    CHECK(line.size() < target);
    bool bumped = true;
    for (int guard = 0; line.size() < target && guard < 4096; ++guard) {
        bumped = bump_one(exact[0]);
        if (!bumped) break;
        line = step_with(exact, 0xD278C00000000003ULL);
    }
    CHECK(bumped);
    CHECK(line.size() == target && line.find("\"decisions\":[") != std::string::npos);
    {
        FILE *f = std::fopen((outdir + "/smp_boundary_exact.jsonl").c_str(), "w");
        CHECK(f != nullptr); if (f) { std::fwrite(line.data(), 1, line.size(), f); std::fputc('\n', f); std::fclose(f); }
    }
    std::vector<DecisionRecord> refused = exact;
    CHECK(bump_one(refused[0]));
    line = step_with(refused, 0xD278C00000000004ULL);
    CHECK(line.size() + 1u <= kMaxRecordBytes);
    CHECK(line.find("\"decisions_refused\":{\"count\":") != std::string::npos);
    CHECK(line.find("\"decisions\":[") == std::string::npos);
    {
        FILE *f = std::fopen((outdir + "/smp_boundary_refused.jsonl").c_str(), "w");
        CHECK(f != nullptr); if (f) { std::fwrite(line.data(), 1, line.size(), f); std::fputc('\n', f); std::fclose(f); }
    }
    // Disabled hostile smp note ignored; bytes equal no-note ordinary.
    const std::string pure = step_with({}, 0xD278C00000000005ULL, false);
    const std::string hostile = step_with({m}, 0xD278C00000000005ULL, false);
    CHECK(pure == hostile);
    CHECK(pure.find("\"decisions\"") == std::string::npos);
    std::printf("SMP CONTROLS checks=%d failures=%d max_need=%zu limit=%zu exact_line=%zu\n",
                g_checks, g_fail, need, kMaxDecisionJsonBytes, size_t(65536));
    return g_fail ? 1 : 0;
}
