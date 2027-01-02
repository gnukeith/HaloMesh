// D263 executable controls for synthetic decision provenance + 64 KiB framing.
// Uses only the pinned f20 headers (or delta headers with -DD263_DELTA).
#include "decision_capture.hpp"
#include "spec_telemetry.hpp"

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

using namespace hmrt::dec_cap;
using namespace hmrt::spec_telem;

static int g_checks = 0, g_fail = 0;
#define CHECK(x) do { ++g_checks; if (!(x)) { ++g_fail; \
    std::printf("FAIL %d: %s\n", __LINE__, #x); } } while (0)

static uint64_t test_clock(void *) { return 7777u; }

static std::string render_line(SpecTelemetry &t, uint64_t es, int status, uint64_t end_ns,
                               bool *okp = nullptr) {
    FILE *f = std::tmpfile();
    if (!f) { CHECK(false); return {}; }
    const bool ok = t.finalize_step(f, es, status, end_ns);
    if (okp) *okp = ok;
    std::fflush(f);
    std::fseek(f, 0, SEEK_END);
    const long n = std::ftell(f);
    std::fseek(f, 0, SEEK_SET);
    std::string s(size_t(n > 0 ? n : 0), '\0');
    if (n > 0) s.resize(std::fread(s.data(), 1, size_t(n), f));
    std::fclose(f);
    if (!s.empty() && s.back() == '\n') s.pop_back();
    return s;
}

static DecisionRecord make_max(uint64_t run = UINT64_MAX, uint8_t eir = UINT8_MAX) {
    constexpr uint32_t u32 = std::numeric_limits<uint32_t>::max();
    constexpr uint64_t u64 = std::numeric_limits<uint64_t>::max();
    DecisionRecord d{};
    d.run = run;
    d.step_id = u64;
    d.step_seq = u32;
    d.rank = u32;
    d.seq_id = u32;
    d.slot = u32;
    d.engine_slot = u32;
    d.slot_index = u32;
    d.alloc_gen = u64;
    d.emitted = u32;
    d.emitted_in_run = eir;
    d.tier = UINT8_MAX;
    d.prior_len = u32;
    d.prior_lo = u64;
    d.prior_hi = u64;
    d.abs_pos = u32;
    d.in_token = u32;
    d.kind = u32;
    d.row_flags = u32;
    d.mask = u32;
    d.row_index = u32;
    d.rows = u32;
    d.nslots = u32;
    d.token_offset = u32;
    d.token_count = u32;
    d.plan_flags = u32;
    d.spec_cell = u32;
    d.pages_used = u32;
    d.page_last = u32;
    d.pages_lo = u64;
    d.pages_hi = u64;
    d.prefix_scope = u64;
    d.prefix_target = u32;
    d.prefix_id = u32;
    d.prefix_start = u32;
    d.prefix_end = u32;
    for (auto &c : d.prefix_cuts) c = u32;
    d.prefix_digest_lo = u64;
    d.prefix_digest_hi = u64;
    d.temp_bits = u32;
    d.top_p_bits = u32;
    d.top_k = u32;
    d.max_tokens = u32;
    d.eos_id = u32;
    d.sp_flags = u32;
    d.draft_source = u32;
    d.external_source = u32;
    d.seed = u64;
    for (uint32_t r = 0; r < kRanks; ++r) {
        d.pick.tok[r] = u32;
        d.pick.score_bits[r] = u32;
        d.pick.shard_chk[r] = u32;
    }
    d.pick.winner = u32;
    d.pick.winner_rank = 255u;
    d.pick.ranks_present = 255u;
    d.out_token = u32;
    d.event_flags = u32;
    d.eos_hit = u32;
    return d;
}

static DecisionRecord make_small(uint64_t run, uint64_t step_id, uint32_t seq_id,
                                 uint32_t emitted, uint32_t out_tok, uint8_t eir) {
    DecisionRecord d{};
    d.run = run;
    d.step_id = step_id;
    d.step_seq = uint32_t(step_id);
    d.rank = 0;
    d.seq_id = seq_id;
    d.slot = 0;
    d.engine_slot = seq_id;
    d.alloc_gen = 9;
    d.emitted = emitted;
    d.emitted_in_run = eir;
    d.tier = 1;
    d.prior_len = emitted + 1;
    d.prior_lo = 0x1111222233334444ULL + emitted;
    d.prior_hi = 0x5555666677778888ULL + emitted;
    d.abs_pos = emitted + 1;
    d.in_token = out_tok ^ 1u;
    d.kind = 0;
    d.row_flags = 3;
    d.mask = 1;
    d.row_index = 0;
    d.rows = 1;
    d.slot_index = 0;
    d.nslots = 1;
    d.token_offset = emitted;
    d.token_count = 1;
    d.plan_flags = 4;
    d.spec_cell = 0;
    d.pages_used = 1;
    d.page_last = 0;
    d.pages_lo = 0xABCDEF01ULL;
    d.pages_hi = 0x10FEDCBAULL;
    d.prefix_scope = 0;
    d.prefix_target = 0;
    d.prefix_id = 128;
    d.prefix_start = 0;
    d.prefix_end = 0;
    d.prefix_digest_lo = 1;
    d.prefix_digest_hi = 2;
    d.temp_bits = 0;
    d.top_p_bits = 0;
    d.top_k = 0;
    d.max_tokens = 16;
    d.eos_id = 1;
    d.sp_flags = 1;
    d.draft_source = 0;
    d.external_source = 0;
    d.seed = 0;
    for (uint32_t r = 0; r < kRanks; ++r) {
        d.pick.tok[r] = out_tok + r;
        d.pick.score_bits[r] = 0x3f800000u + r;
        d.pick.shard_chk[r] = 0;
    }
    d.pick.winner = out_tok;
    d.pick.winner_rank = 0;
    d.pick.ranks_present = 7;
    d.out_token = out_tok;
    d.event_flags = 0;
    d.eos_hit = 0;
    return d;
}

static void setup_step(SpecTelemetry &t, uint64_t run, uint64_t start_ns) {
    t.set_clock(&test_clock);
    CHECK(t.configure(true, run));
#ifdef D263_DELTA
    CHECK(t.enable_synthetic_decisions());
#else
    CHECK(t.enable_synthetic_decisions());
#endif
    t.begin_step_at(start_ns);
    t.begin_plan(1u);
}

static void write_fixture(const std::string &outdir, const char *name, const std::string &line) {
    std::string p = outdir + "/" + name;
    FILE *f = std::fopen(p.c_str(), "w");
    CHECK(f != nullptr);
    if (!f) return;
    std::fwrite(line.data(), 1, line.size(), f);
    std::fputc('\n', f);
    std::fclose(f);
}

static void test_max_width(const std::string &outdir) {
    DecisionRecord d = make_max();
    const size_t need = render_json(nullptr, 0u, d);
    CHECK(need > 0 && need <= kMaxDecisionJsonBytes);
    char buf[kMaxDecisionJsonBytes];
    std::memset(buf, 0xA5, sizeof(buf));
    CHECK(render_json(buf, need, d) == 0u);
    bool untouched = true;
    for (char c : buf) if (uint8_t(c) != 0xA5) untouched = false;
    CHECK(untouched);
    CHECK(render_json(buf, need + 1u, d) == need);
    CHECK(buf[need] == '\0');
    CHECK(std::strstr(buf, "\"run\":\"ffffffffffffffff\"") != nullptr);
    CHECK(std::strstr(buf, "\"emitted_in_run\":255") != nullptr);
    CHECK(std::strstr(buf, "\"o\":4294967295") != nullptr);
    CHECK(sizeof(DecisionRecord) <= 384u);
    std::printf("max_record need=%zu limit=%zu\n", need, kMaxDecisionJsonBytes);

    SpecTelemetry t;
    setup_step(t, 0xD263000000000001ULL, 1000u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 9u));
    t.note_decision(make_max(0x0123456789abcdefULL, 255u));
    CHECK(t.complete_plain(0u, 1u, false, 9u));
    bool ok = false;
    std::string line = render_line(t, 1u, 0, 2000u, &ok);
    CHECK(ok && !line.empty() && line.size() + 1u <= kMaxRecordBytes);
    CHECK(line.find("\"decisions\":[") != std::string::npos);
    CHECK(line.find("\"run\":\"0123456789abcdef\"") != std::string::npos);
    CHECK(line.find("\"emitted_in_run\":255") != std::string::npos);
    write_fixture(outdir, "max_one.jsonl", line);
}

static size_t add_records(SpecTelemetry &t, uint32_t run_tag, const std::vector<DecisionRecord> &recs,
                          bool with_stream, bool with_prefill) {
    setup_step(t, 0xD263000000010000ULL + run_tag, 1000u);
    if (with_prefill) {
        StreamCensus c{};
        c.committed = 1u; c.accepted = 1u;
        t.note_prefill_stream(2u, c);
    }
    if (with_stream) {
        CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 9u));
    }
    for (const auto &d : recs) t.note_decision(d);
    if (with_stream) CHECK(t.complete_plain(0u, 1u, false, 9u));
    return recs.size();
}

static std::string with_records(const std::vector<DecisionRecord> &recs, bool with_stream,
                                bool with_prefill, uint32_t tag, bool &ok,
                                SpecTelemetry *keep = nullptr) {
    static SpecTelemetry *owned = nullptr;
    (void)owned;
    SpecTelemetry *t = keep;
    if (!keep) t = new SpecTelemetry();
    add_records(*t, tag, recs, with_stream, with_prefill);
    std::string line = render_line(*t, 1u, 0, 2000u, &ok);
    if (!keep) delete t;
    return line;
}

static void reduce32(uint32_t &v, size_t &rem) {
    if (!rem) return;
    static const uint32_t p10[10] = {0u, 10u, 100u, 1000u, 10000u, 100000u,
                                     1000000u, 10000000u, 100000000u, 1000000000u};
    const size_t take = std::min<size_t>(rem, 9u);
    const size_t digits = 10u - take;
    v = digits <= 1u ? 0u : p10[digits - 1u];
    rem -= take;
}

static void reduce64(uint64_t &v, size_t &rem) {
    if (!rem) return;
    static const uint64_t p10[20] = {
        0ULL, 10ULL, 100ULL, 1000ULL, 10000ULL, 100000ULL, 1000000ULL, 10000000ULL,
        100000000ULL, 1000000000ULL, 10000000000ULL, 100000000000ULL,
        1000000000000ULL, 10000000000000ULL, 100000000000000ULL,
        1000000000000000ULL, 10000000000000000ULL, 100000000000000000ULL,
        1000000000000000000ULL, 10000000000000000000ULL};
    const size_t take = std::min<size_t>(rem, 19u);
    const size_t digits = 20u - take;
    v = digits <= 1u ? 0ULL : p10[digits - 1u];
    rem -= take;
}

static void reduce_record(DecisionRecord &d, size_t &rem) {
    reduce64(d.step_id, rem); reduce64(d.alloc_gen, rem);
    reduce32(d.step_seq, rem); reduce32(d.rank, rem); reduce32(d.seq_id, rem);
    reduce32(d.slot, rem); reduce32(d.engine_slot, rem); reduce32(d.slot_index, rem);
    reduce32(d.emitted, rem); reduce32(d.prior_len, rem);
    reduce32(d.abs_pos, rem); reduce32(d.in_token, rem); reduce32(d.kind, rem);
    reduce32(d.row_flags, rem); reduce32(d.mask, rem); reduce32(d.row_index, rem);
    reduce32(d.rows, rem); reduce32(d.nslots, rem); reduce32(d.token_offset, rem);
    reduce32(d.token_count, rem); reduce32(d.plan_flags, rem); reduce32(d.spec_cell, rem);
    reduce32(d.pages_used, rem); reduce32(d.page_last, rem); reduce32(d.prefix_target, rem);
    reduce32(d.prefix_id, rem); reduce32(d.prefix_start, rem); reduce32(d.prefix_end, rem);
    for (auto &c : d.prefix_cuts) reduce32(c, rem);
    reduce32(d.temp_bits, rem); reduce32(d.top_p_bits, rem); reduce32(d.top_k, rem);
    reduce32(d.max_tokens, rem); reduce32(d.eos_id, rem); reduce32(d.sp_flags, rem);
    reduce32(d.draft_source, rem); reduce32(d.external_source, rem);
    for (uint32_t r = 0; r < kRanks; ++r) {
        reduce32(d.pick.tok[r], rem); reduce32(d.pick.score_bits[r], rem);
        reduce32(d.pick.shard_chk[r], rem);
    }
    reduce32(d.pick.winner, rem); reduce32(d.out_token, rem);
    reduce32(d.event_flags, rem); reduce32(d.eos_hit, rem);
}

static size_t digits_u64(uint64_t v) {
    size_t n = 1;
    while (v >= 10u) { v /= 10u; ++n; }
    return n;
}

static void bump_one_digit(DecisionRecord &d) {
    auto bump32 = [](uint32_t &v) -> bool {
        if (v == UINT32_MAX) return false;
        const size_t digits = digits_u64(v);
        static const uint32_t p10[10] = {0u, 10u, 100u, 1000u, 10000u, 100000u,
                                         1000000u, 10000000u, 100000000u, 1000000000u};
        if (digits >= 10u) return false;
        v = p10[digits];
        return true;
    };
    auto bump64 = [](uint64_t &v) -> bool {
        if (v == UINT64_MAX) return false;
        const size_t digits = digits_u64(v);
        if (digits >= 20u) return false;
        uint64_t p = 1;
        for (size_t i = 0; i < digits; ++i) p *= 10u;
        v = p;
        return true;
    };
    if (bump64(d.step_id)) return;
    if (bump64(d.alloc_gen)) return;
    if (bump32(d.out_token)) return;
    if (bump32(d.emitted)) return;
    if (bump32(d.abs_pos)) return;
    if (bump32(d.seq_id)) return;
    if (bump32(d.rank)) return;
    if (bump32(d.pick.winner)) return;
    CHECK(false);
}

static void test_boundary(const std::string &outdir) {
    const DecisionRecord m = make_max();
    const size_t M = render_json(nullptr, 0u, m);
    bool okb = false;
    std::string base = with_records({}, true, false, 1u, okb);
    CHECK(okb && !base.empty());
    const size_t B = base.size(); // raw bytes without newline
    // total_with_n(all max) = B + 15 + n*(M+1); choose ceil so slack is small,
    // then shave decimal digit widths to land on exactly 65536 written bytes.
    const size_t fixed = B + 15u;
    CHECK(kMaxRecordBytes > fixed && M > 0u);
    size_t n = (kMaxRecordBytes - fixed + (M + 1u) - 1u) / (M + 1u);
    CHECK(n > 1u);
    size_t total_max = fixed + n * (M + 1u);
    if (total_max == kMaxRecordBytes) {
        ++n;
        total_max = fixed + n * (M + 1u);
    }
    CHECK(total_max > kMaxRecordBytes);
    size_t slack = total_max - kMaxRecordBytes;
    std::vector<DecisionRecord> recs(n, m);
    for (auto &d : recs) reduce_record(d, slack);
    CHECK(slack == 0u);
    bool ok = false;
    std::string exact = with_records(recs, true, false, 2u, ok);
    const size_t exact_bytes = exact.size() + 1u; // + newline written to sink
    CHECK(ok && exact_bytes == kMaxRecordBytes);
    CHECK(exact.find("\"decisions\":[") != std::string::npos);
    CHECK(exact.find("decisions_refused") == std::string::npos);
    write_fixture(outdir, "boundary_exact.jsonl", exact);
    std::printf("boundary_exact n=%zu bytes=%zu M=%zu B=%zu\n", n, exact_bytes, M, B);

    std::vector<DecisionRecord> over = recs;
    bump_one_digit(over[0]);
    std::string refused = with_records(over, true, false, 3u, ok);
    const size_t refused_bytes = refused.size() + 1u;
    CHECK(ok && refused_bytes <= kMaxRecordBytes);
    CHECK(refused.find("\"decisions\":[") == std::string::npos);
    CHECK(refused.find("\"decisions_refused\":{\"count\":") != std::string::npos);
    CHECK(refused.find("\"need_bytes\":65537") != std::string::npos);
    CHECK(refused.find("\"limit_bytes\":65536") != std::string::npos);
    CHECK(refused.find("spec_telemetry.v1") != std::string::npos);
    CHECK(refused.find("\"ok\":true") != std::string::npos);
    write_fixture(outdir, "boundary_refused.jsonl", refused);
    std::printf("boundary_refused n=%zu bytes=%zu need=65537\n", n, refused_bytes);

    // Base v2 census retained with explicit refusal.
    SpecTelemetry tv2;
    setup_step(tv2, 0xD263000000010004ULL, 1000u);
    StreamCensus pc{}; pc.committed = 1u; pc.accepted = 1u;
    tv2.note_prefill_stream(2u, pc);
    CHECK(tv2.add_stream(0u, 0u, 1u, true, DraftSource::None, 9u));
    for (const auto &d : over) tv2.note_decision(d);
    CHECK(tv2.complete_plain(0u, 1u, false, 9u));
    std::string rv2 = render_line(tv2, 1u, 0, 2000u, &ok);
    CHECK(ok && rv2.size() + 1u <= kMaxRecordBytes);
    CHECK(rv2.find("spec_telemetry.v2") != std::string::npos);
    CHECK(rv2.find("\"prefill\":{") != std::string::npos);
    CHECK(rv2.find("\"decisions_refused\":{\"count\":") != std::string::npos);
    CHECK(rv2.find("\"decisions\":[") == std::string::npos);
    write_fixture(outdir, "boundary_refused_v2.jsonl", rv2);

    // 576 accepted, 577th clamped; refusal marker reports 576; clamp preserved.
    DecisionRecord small = make_small(0xD263000000000005ULL, 1u, 7u, 0u, 42u, 0u);
    SpecTelemetry tclamp;
    setup_step(tclamp, 0xD263000000000005ULL, 1000u);
    CHECK(tclamp.add_stream(0u, 0u, 1u, true, DraftSource::None, 9u));
    for (uint32_t i = 0; i < kMaxDecisions + 1u; ++i) tclamp.note_decision(small);
    CHECK(tclamp.invariant_clamps() == 1u);
    CHECK(tclamp.complete_plain(0u, 1u, false, 9u));
    std::string clamp_frame = render_line(tclamp, 1u, 0, 2000u, &ok);
    CHECK(ok && clamp_frame.size() + 1u <= kMaxRecordBytes);
    CHECK(clamp_frame.find("\"decisions_refused\":{\"count\":576,") != std::string::npos);
    CHECK(clamp_frame.find("\"clamps\":1") != std::string::npos);
    write_fixture(outdir, "refused_576.jsonl", clamp_frame);
    std::printf("clamp_refused bytes=%zu\n", clamp_frame.size() + 1u);
}

static void test_multistep_cancel_stop(const std::string &outdir) {
    const uint64_t run = 0x0102030405060708ULL;
    SpecTelemetry t;
    t.set_clock(&test_clock);
    CHECK(t.configure(true, run));
    CHECK(t.enable_synthetic_decisions());
    // Step 1: pure prefill, decision + prefill census (record_count=0, dec_n=1).
    t.begin_step_at(1000u);
    t.begin_plan(1u);
    StreamCensus pc{}; pc.committed = 1u; pc.accepted = 1u;
    t.note_prefill_stream(2u, pc);
    t.note_decision(make_small(run, 1u, 8u, 0u, 61u, 0u));
    bool ok = false;
    std::string s1 = render_line(t, 1u, 0, 2000u, &ok);
    CHECK(ok && s1.find("\"decisions\":[") != std::string::npos);
    CHECK(s1.find("\"prefill\":{") != std::string::npos);
    CHECK(s1.find("\"step\":1") != std::string::npos);
    CHECK(s1.find("\"run\":\"0102030405060708\"") != std::string::npos);
    CHECK(s1.find("\"emitted_in_run\":0") != std::string::npos);

    // Step 2: cancellation with planned work + an emitting decision.
    t.begin_step_at(3000u);
    t.begin_plan(1u);
    t.note_cancel_planned(3, 777u, 6u, 7u);
    t.note_decision(make_small(run, 2u, 9u, 5u, 62u, 1u));
    std::string s2 = render_line(t, 2u, 0, 4000u, &ok);
    CHECK(ok && s2.find("\"decisions\":[\"") == std::string::npos); // sanity not empty string
    CHECK(s2.find("\"decisions\":[") != std::string::npos);
    CHECK(s2.find("\"step\":2") != std::string::npos);
    CHECK(s2.find("\"emitted_in_run\":1") != std::string::npos);
    CHECK(s2.find("\"outcome\":\"cancelled\"") != std::string::npos);
    CHECK(s2.find("\"cancels\":1") != std::string::npos);
    CHECK(s2.find("\"planned_proposed\":6") != std::string::npos);

    // Step 3: normal decode decision.
    t.begin_step_at(5000u);
    t.begin_plan(1u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 9u));
    t.note_decision(make_small(run, 3u, 7u, 2u, 63u, 0u));
    CHECK(t.complete_plain(0u, 1u, false, 9u));
    std::string s3 = render_line(t, 3u, 0, 6000u, &ok);
    CHECK(ok && s3.find("\"decisions\":[") != std::string::npos);
    CHECK(s3.find("\"step\":3") != std::string::npos);
    CHECK(t.total_stats().steps == 3u);
    CHECK(t.total_stats().committed == 1u);
    CHECK(t.total_stats().cancelled == 1u);

    // Stop scrubs/disabled; hostile decision ignored; accounting preserved.
    t.stop_output();
    CHECK(!t.synthetic_decisions_enabled());
    t.begin_step_at(7000u);
    t.begin_plan(1u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 9u));
    t.note_decision(make_small(run, 4u, 7u, 3u, 64u, 0u));
    CHECK(t.complete_plain(0u, 1u, false, 9u));
    std::string s4 = render_line(t, 4u, 0, 8000u, &ok);
    CHECK(ok && s4.find("\"decisions\"") == std::string::npos);
    CHECK(s4.find("spec_telemetry.v1") != std::string::npos);
    CHECK(t.total_stats().steps == 4u && t.total_stats().committed == 2u &&
          t.total_stats().cancelled == 1u);
    std::string all = s1 + "\n" + s2 + "\n" + s3 + "\n" + s4 + "\n";
    FILE *mf = std::fopen((outdir + "/multistep.jsonl").c_str(), "w");
    CHECK(mf != nullptr);
    if (mf) { std::fwrite(all.data(), 1, all.size(), mf); std::fclose(mf); }
}

static void test_disabled_and_failure(const std::string &outdir) {
    // Disabled hostile note ignored; frame byte-identical to no-note ordinary.
    auto ordinary = [&](bool hostile, bool synthetic) {
        SpecTelemetry t;
        t.set_clock(&test_clock);
        CHECK(t.configure(true, 0xD263000000000010ULL));
        if (synthetic) CHECK(t.enable_synthetic_decisions());
        t.begin_step_at(1000u);
        t.begin_plan(1u);
        CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 9u));
        if (hostile) t.note_decision(make_max());
        CHECK(t.complete_plain(0u, 1u, false, 9u));
        bool ok = false;
        std::string line = render_line(t, 1u, 0, 2000u, &ok);
        CHECK(ok);
        if (hostile && !synthetic) {
            CHECK(t.invariant_clamps() == 0u);
            CHECK(t.synthetic_decisions_enabled() == false);
        }
        return line;
    };
    std::string pure = ordinary(false, false);
    std::string hostile = ordinary(true, false);
    CHECK(pure == hostile);
    CHECK(pure.find("\"decisions\"") == std::string::npos);
    write_fixture(outdir, "ordinary_pure.jsonl", pure);

    // Explicit disable mid-run: after enable then disable, notes ignored and
    // ordinary bytes still exact.
    {
        SpecTelemetry t;
        t.set_clock(&test_clock);
        CHECK(t.configure(true, 0xD263000000000011ULL));
        CHECK(t.enable_synthetic_decisions());
        CHECK(t.enable_synthetic_decisions(false));
        CHECK(!t.synthetic_decisions_enabled());
        t.begin_step_at(1000u); t.begin_plan(1u);
        CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 9u));
        t.note_decision(make_max());
        CHECK(t.complete_plain(0u, 1u, false, 9u));
        bool ok = false;
        std::string line = render_line(t, 1u, 0, 2000u, &ok);
        CHECK(ok && line.find("\"decisions\"") == std::string::npos);
        CHECK(t.invariant_clamps() == 0u);
    }
    // Pure prefill with disabled synthetic: old empty-step behavior preserved.
    {
        SpecTelemetry t;
        t.set_clock(&test_clock);
        CHECK(t.configure(true, 0xD263000000000012ULL));
        t.begin_step_at(1000u); t.begin_plan(1u);
        t.note_decision(make_small(0xD263000000000012ULL, 1u, 8u, 0u, 61u, 0u));
        bool ok = true;
        std::string line = render_line(t, 1u, 0, 2000u, &ok);
        CHECK(!ok && line.empty());
        CHECK(t.invariant_clamps() == 0u);
    }
    // Write failure: decision frame built but sink write fails -> totals kept,
    // ledger consistent, no silent drop.
    {
        const char *tmp = std::getenv("D263_CTRL_TMP");
        if (tmp && *tmp) {
            FILE *mk = std::fopen(tmp, "w");
            if (mk) { std::fputs("x", mk); std::fclose(mk); }
            FILE *ro = std::fopen(tmp, "r");
            CHECK(ro != nullptr);
            if (ro) {
                SpecTelemetry t;
                setup_step(t, 0xD263000000000013ULL, 1000u);
                CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 9u));
                t.note_decision(make_small(0xD263000000000013ULL, 1u, 7u, 0u, 42u, 0u));
                CHECK(t.complete_plain(0u, 1u, false, 9u));
                const bool wok = t.finalize_step(ro, 1u, 0, 2000u);
                std::fclose(ro);
                const OutputHealth h = t.output_health();
                CHECK(!wok);
                CHECK(h.records_attempted == 1u);
                CHECK(h.records_written == 0u);
                CHECK(h.dropped_records() == 1u);
                CHECK(h.loss_consistent());
                CHECK(t.total_stats().steps == 1u && t.total_stats().committed == 1u);
                std::printf("write_fail attempted=%llu dropped=%llu bytes_dropped=%llu "
                            "loss_consistent=%d\n",
                            (unsigned long long)h.records_attempted,
                            (unsigned long long)h.dropped_records(),
                            (unsigned long long)h.bytes_dropped,
                            h.loss_consistent() ? 1 : 0);
            }
        }
    }
}

static void test_determinism(const std::string &outdir) {
    auto one = [&](uint64_t run) {
        SpecTelemetry t;
        setup_step(t, run, 1000u);
        CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 9u));
        t.note_decision(make_small(run, 1u, 7u, 0u, 42u, 0u));
        t.note_decision(make_small(run, 2u, 7u, 1u, 43u, 1u));
        CHECK(t.complete_plain(0u, 1u, false, 9u));
        bool ok = false;
        return render_line(t, 1u, 0, 2000u, &ok);
    };
    std::string a = one(0xD263000000000020ULL);
    std::string b = one(0xD263000000000020ULL);
    CHECK(!a.empty() && a == b);
    write_fixture(outdir, "determinism.jsonl", a);
}

int main(int argc, char **argv) {
    const std::string outdir = argc > 1 ? argv[1] : "out/controls";
    test_max_width(outdir);
    test_boundary(outdir);
    test_multistep_cancel_stop(outdir);
    test_disabled_and_failure(outdir);
    test_determinism(outdir);
    std::printf("D263 CONTROLS checks=%d failures=%d\n", g_checks, g_fail);
    return g_fail ? 1 : 0;
}
