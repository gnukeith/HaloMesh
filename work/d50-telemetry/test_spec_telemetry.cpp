#include "spec_telemetry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <atomic>
#include <string>
#include <thread>
#include <vector>

namespace {

using namespace hmrt::spec_telem;

int g_checks = 0;
int g_failures = 0;
bool g_dump_json = false;
std::vector<std::string> g_dump_lines;

void check_impl(bool cond, const char *expr, int line) {
    ++g_checks;
    if (!cond) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s\n", line, expr);
    }
}

void check_near_impl(double actual, double expected, double tol, const char *expr, int line) {
    ++g_checks;
    if (!std::isfinite(actual) || std::fabs(actual - expected) > tol) {
        ++g_failures;
        std::fprintf(stderr, "FAIL line %d: %s (actual=%.12g expected=%.12g tol=%.3g)\n",
                     line, expr, actual, expected, tol);
    }
}

#define CHECK(expr) check_impl((expr), #expr, __LINE__)
#define CHECK_NEAR(actual, expected, tol) check_near_impl((actual), (expected), (tol), #actual, __LINE__)

std::string read_tmp(FILE *fp) {
    CHECK(fp != nullptr);
    if (!fp) return {};
    CHECK(std::fflush(fp) == 0);
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return {};
    }
    const long sz = std::ftell(fp);
    CHECK(sz >= 0);
    if (sz <= 0 || std::fseek(fp, 0, SEEK_SET) != 0) {
        std::fclose(fp);
        return {};
    }
    std::string out(static_cast<size_t>(sz), '\0');
    const size_t nread = std::fread(out.data(), 1, out.size(), fp);
    std::fclose(fp);
    CHECK(nread == out.size());
    return out;
}

std::string capture_finalize(SpecTelemetry &t, uint64_t engine_steps, int status, uint64_t end_ns) {
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    if (!fp) return {};
    const bool emitted = t.finalize_step(fp, engine_steps, status, end_ns);
    CHECK(emitted);
    std::string out = read_tmp(fp);
    if (g_dump_json && !out.empty()) g_dump_lines.push_back(out);
    return out;
}

std::string capture_aggregate(SpecTelemetry &t, uint64_t engine_steps, EmitReason reason) {
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    if (!fp) return {};
    const bool emitted = t.emit_json(fp, engine_steps, reason);
    CHECK(emitted);
    std::string out = read_tmp(fp);
    if (g_dump_json && !out.empty()) g_dump_lines.push_back(out);
    return out;
}

std::string capture_periodic(SpecTelemetry &t, uint64_t engine_steps, bool &emitted) {
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    if (!fp) return {};
    emitted = t.maybe_emit_periodic(fp, engine_steps);
    std::string out = read_tmp(fp);
    if (g_dump_json && !out.empty()) g_dump_lines.push_back(out);
    return out;
}

std::string capture_drain(SpecTelemetry &t, uint64_t engine_steps, bool complete, bool &emitted) {
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    if (!fp) return {};
    emitted = t.emit_drain(fp, engine_steps, complete);
    std::string out = read_tmp(fp);
    if (g_dump_json && !out.empty()) g_dump_lines.push_back(out);
    return out;
}

VerifyObservation observe(const uint32_t *drafts, uint32_t K, const uint32_t *emitted,
                          uint32_t committed, uint32_t verify_rows, uint32_t remaining = UINT32_MAX,
                          uint32_t eos = 0) {
    return observe_verify_decision(drafts, K, emitted, committed, verify_rows, remaining, eos);
}

void check_line_basics(const std::string &line) {
    CHECK(!line.empty());
    CHECK(line.front() == '{');
    CHECK(line.back() == '\n');
    CHECK(line.find('\n') == line.size() - 1u);
    CHECK(line.find("nan") == std::string::npos);
    CHECK(line.find("inf") == std::string::npos);
    CHECK(line.find("NaN") == std::string::npos);
    CHECK(line.find("Inf") == std::string::npos);
    CHECK(line.find("\"seq_id\"") == std::string::npos);
    CHECK(line.find("\"token_id\"") == std::string::npos);
    CHECK(line.find("\"text\"") == std::string::npos);
    CHECK(line.find("424242") == std::string::npos);
    CHECK(line.find("777777") == std::string::npos);
    CHECK(line.find("888888") == std::string::npos);
}

void test_constants_cadence_and_flag() {
    CHECK(kMaxK == 16u);
    CHECK(kMaxSlots == 256u);
    CHECK(kBucketCount == 5u);
    CHECK(kEmitEverySteps == 128u);
    CHECK(concurrency_bucket(0u) == 0u);
    CHECK(concurrency_bucket(1u) == 0u);
    CHECK(concurrency_bucket(2u) == 1u);
    CHECK(concurrency_bucket(3u) == 2u);
    CHECK(concurrency_bucket(4u) == 2u);
    CHECK(concurrency_bucket(5u) == 3u);
    CHECK(concurrency_bucket(8u) == 3u);
    CHECK(concurrency_bucket(9u) == 4u);
    CHECK(concurrency_bucket(256u) == 4u);

    SpecTelemetry t;
    CHECK(!should_emit_periodic(0u));
    CHECK(!should_emit_periodic(1u));
    CHECK(!should_emit_periodic(127u));
    CHECK(should_emit_periodic(128u));
    CHECK(!should_emit_periodic(129u));
    CHECK(should_emit_periodic(256u));
    CHECK(t.should_emit_periodic(128u) && !t.should_emit_periodic(127u));

    bool out = true;
    CHECK(parse_flag(nullptr, out) && !out);
    out = false;
    CHECK(parse_flag("1", out) && out);
    CHECK(parse_flag("0", out) && !out);
    const char *bad_values[] = {
        "", "2", "-1", "01", "10", "+1", " 1", "1 ", "0 ", "true", "false",
        "yes", "on", "0x1", "1\n"
    };
    for (const char *bad : bad_values) {
        out = false;
        CHECK(!parse_flag(bad, out) && !out);
        out = true;
        CHECK(!parse_flag(bad, out) && out);
    }
    CHECK(sat_add(std::numeric_limits<uint64_t>::max() - 2u, 10u) ==
          std::numeric_limits<uint64_t>::max());
    CHECK(delta_ns(500u, 100u) == 0u);
    CHECK(delta_ns(100u, 500u) == 400u);
    CHECK_NEAR(safe_div(5.0, 0.0), 0.0, 1e-12);
    CHECK_NEAR(safe_div(5.0, -1.0), 0.0, 1e-12);
    CHECK_NEAR(safe_div(std::numeric_limits<double>::quiet_NaN(), 2.0), 0.0, 1e-12);
    CHECK_NEAR(safe_div(std::numeric_limits<double>::infinity(), 2.0), 0.0, 1e-12);
    CHECK(std::isfinite(ns_to_ms(std::numeric_limits<uint64_t>::max())));
    CHECK(std::isfinite(rate_per_ms(100u, 0u)));
}

void test_disabled_zero_output_and_no_phase() {
    SpecTelemetry t;
    CHECK(!t.enabled());
    CHECK(t.total.steps == 0u);
    t.begin_step();
    t.begin_plan(4u);
    CHECK(!t.add_stream(0u, 2u, 3u, true, DraftSource::DSpine2));
    t.note_cancel(1);
    t.add_phase_ns(Phase::Draft, 1000u);
    const VerifyObservation obs{1u, 1u, 2u, 3u, 0u, StreamOutcome::AllAccepted, StopReason::None};
    CHECK(!t.complete_stream(0u, obs, false));
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    CHECK(!t.finalize_step(fp, 1u, 0, 2000u));
    CHECK(!t.emit_json(fp, 1u, EmitReason::Periodic));
    CHECK(!t.emit_drain(fp, 1u, true));
    CHECK(read_tmp(fp).empty());
    CHECK(t.total.steps == 0u);
    CHECK(t.total.draft_ns == 0u);

    t.configure(false, 0x1234u);
    CHECK(!t.enabled());
    t.begin_step();
    CHECK(!t.add_stream(0u, 0u, 1u, true, DraftSource::None));
    CHECK(t.phase_ns(Phase::Draft) == 0u);
    HostPhase disabled_phase(t, Phase::Draft);
    disabled_phase.stop();
    CHECK(t.phase_ns(Phase::Draft) == 0u);
    t.emit_json(nullptr, 0u, EmitReason::Drain);
}

void test_observe_decisions_greedy_and_sampled() {
    // K0 plain target row.
    {
        const uint32_t emitted[] = {42};
        auto o = observe(nullptr, 0u, emitted, 1u, 1u);
        CHECK(o.reached == 0u && o.accepted == 0u && o.committed == 1u);
        CHECK(o.verify_rows == 1u && o.outcome == StreamOutcome::Plain);
        CHECK(o.stop == StopReason::None && o.reject_depth == 0u);
    }
    const uint32_t drafts[4] = {10u, 11u, 12u, 13u};
    // All drafts accepted plus target bonus.
    {
        const uint32_t emitted[5] = {10u, 11u, 12u, 13u, 99u};
        auto o = observe(drafts, 4u, emitted, 5u, 5u);
        CHECK(o.accepted == 4u && o.reached == 4u && o.committed == 5u);
        CHECK(o.outcome == StreamOutcome::AllAccepted && o.stop == StopReason::None);
        CHECK(o.reject_depth == 0u);
    }
    // Bonus token equals the last draft token; it must not count as a fifth acceptance.
    {
        const uint32_t emitted[5] = {10u, 11u, 12u, 13u, 13u};
        auto o = observe(drafts, 4u, emitted, 5u, 5u);
        CHECK(o.accepted == 4u && o.reached == 4u && o.committed == 5u);
        CHECK(o.outcome == StreamOutcome::AllAccepted);
    }
    // First rejection at position 0.
    {
        const uint32_t emitted[1] = {77u};
        auto o = observe(drafts, 4u, emitted, 1u, 5u);
        CHECK(o.accepted == 0u && o.reached == 1u && o.committed == 1u);
        CHECK(o.outcome == StreamOutcome::Rejected && o.reject_depth == 0u);
    }
    // Rejection at depth 2; correction target emitted after two accepted drafts.
    {
        const uint32_t emitted[3] = {10u, 11u, 77u};
        auto o = observe(drafts, 4u, emitted, 3u, 5u);
        CHECK(o.accepted == 2u && o.reached == 3u && o.committed == 3u);
        CHECK(o.outcome == StreamOutcome::Rejected && o.reject_depth == 2u);
        CHECK(o.stop == StopReason::None);
    }
    // EOS accepted on draft index 1: stop before target bonus, distinct from full accept.
    {
        const uint32_t emitted[2] = {10u, 11u};
        auto o = observe(drafts, 4u, emitted, 2u, 5u, UINT32_MAX, 11u);
        CHECK(o.accepted == 2u && o.reached == 2u && o.committed == 2u);
        CHECK(o.outcome == StreamOutcome::Truncated && o.stop == StopReason::Eos);
        CHECK(o.reject_depth == 0u);
    }
    // Remaining-token truncation without rejection.
    {
        const uint32_t emitted[2] = {10u, 11u};
        auto o = observe(drafts, 4u, emitted, 2u, 5u, 2u, 0u);
        CHECK(o.accepted == 2u && o.reached == 2u && o.committed == 2u);
        CHECK(o.outcome == StreamOutcome::Truncated && o.stop == StopReason::Remaining);
    }
    // A correction token equal to EOS is a rejection, not an accepted draft.
    {
        const uint32_t emitted[2] = {10u, 77u};
        auto o = observe(drafts, 4u, emitted, 2u, 5u, UINT32_MAX, 77u);
        CHECK(o.accepted == 1u && o.reached == 2u && o.committed == 2u);
        CHECK(o.outcome == StreamOutcome::Rejected && o.reject_depth == 1u);
        CHECK(o.stop == StopReason::Eos);
    }
    // All-but-one draft K=1 accepted plus bonus, and EOS draft with K=1.
    {
        const uint32_t one[1] = {30u};
        const uint32_t full[2] = {30u, 40u};
        auto o = observe(one, 1u, full, 2u, 2u);
        CHECK(o.accepted == 1u && o.reached == 1u && o.committed == 2u);
        CHECK(o.outcome == StreamOutcome::AllAccepted);
        const uint32_t eos[1] = {30u};
        auto p = observe(one, 1u, eos, 1u, 2u, UINT32_MAX, 30u);
        CHECK(p.accepted == 1u && p.reached == 1u && p.outcome == StreamOutcome::Truncated);
        CHECK(p.stop == StopReason::Eos);
    }
    // committed_count above verify_rows is clamped.
    {
        const uint32_t emitted[5] = {10u, 11u, 12u, 13u, 99u};
        auto o = observe(drafts, 4u, emitted, 99u, 5u);
        CHECK(o.committed == 5u && o.accepted == 4u);
    }
}

void test_step_records_and_totals() {
    SpecTelemetry t;
    t.configure(true, 0x0123456789abcdefULL);
    CHECK(t.enabled());

    // Step 1: rejection at depth 2, greedy, DSpine2.
    t.begin_step_at(1'000'000u);
    t.begin_plan(5u);
    CHECK(t.add_stream(3u, 4u, 5u, true, DraftSource::DSpine2));
    t.add_phase_ns(Phase::Draft, 1'000'000u);
    t.add_phase_ns(Phase::Verify, 4'000'000u);
    t.add_phase_ns(Phase::Rollback, 500'000u);
    const uint32_t d4[4] = {10u, 11u, 12u, 13u};
    const uint32_t rej[3] = {10u, 11u, 77u};
    auto o = observe(d4, 4u, rej, 3u, 5u);
    CHECK(t.complete_stream(3u, o, true));
    std::string line = capture_finalize(t, 1u, 0, 7'000'000u);
    check_line_basics(line);
    const char *required[] = {
        "\"schema\":\"halomesh.spec_telemetry.v1\"", "\"event\":\"step\"",
        "\"run\":\"0123456789abcdef\"", "\"rank\":0", "\"engine_steps\":1", "\"step\":1",
        "\"S\":1", "\"plan_rows\":5", "\"verify_rows\":5", "\"proposed\":4",
        "\"reached\":3", "\"accepted\":2", "\"committed\":3", "\"wasted\":2",
        "\"draft_ms\":1.000000", "\"draft_gen_ms\":0.000000",
        "\"verify_ms\":4.000000", "\"rollback_ms\":0.500000", "\"dropped_records\":0",
        "\"wall_ms\":6.000000", "\"committed_per_ms\":0.500000",
        "\"device_elapsed_ms\":null", "\"timing_scope\":\"host_wall_no_added_sync\"",
        "\"expert_traffic\":\"unavailable\"",
        "\"row_proxy\":\"verify_rows_per_committed_tok\"", "\"row_proxy_value\":1.666667",
        "\"proposed_by_pos\":[1,1,1,1]", "\"reached_by_pos\":[1,1,1,0]",
        "\"accepted_by_pos\":[1,1,0,0]",
        "\"cond_survival_by_pos\":[1.000000,1.000000,0.000000,0.000000]",
        "\"rejection_depth_hist\":[0,0,1,0,0,0,0,0,0,0,0,0,0,0,0,0]",
        "\"rejection_depth_overflow\":0", "\"all_accepted\":0,\"rejected\":1,\"truncated\":0",
        "\"plain\":0", "\"outcome\":\"rejected\"", "\"reject_depth\":2",
        "\"greedy\":true", "\"source\":\"dspine2\"", "\"rollback\":true", "\"ok\":true",
        "\"status\":0", "\"pos\":[[1,1,1,1.000000],[1,1,1,1.000000],[1,1,0,0.000000],[1,0,0,0.000000]]"
    };
    for (const char *key : required) CHECK(line.find(key) != std::string::npos);
    CHECK(t.total.steps == 1u && t.total.decode_steps == 1u);
    CHECK(t.total.decode_streams == 1u && t.total.spec_streams == 1u);
    CHECK(t.total.plain_streams == 0u && t.total.proposed == 4u);
    CHECK(t.total.reached == 3u && t.total.accepted == 2u && t.total.committed == 3u);
    CHECK(t.total.verify_rows == 5u && t.total.wasted_verify_rows == 2u);
    CHECK(t.total.rejected == 1u && t.total.all_accepted == 0u && t.total.truncated == 0u);
    CHECK(t.total.draft_ns == 1'000'000u && t.total.verify_ns == 4'000'000u);
    CHECK(t.total.rollback_ns == 500'000u && t.total.wall_ns == 6'000'000u);
    CHECK(t.total.proposed_by_pos[3] == 1u && t.total.proposed_by_pos[4] == 0u);
    CHECK(t.total.reached_by_pos[2] == 1u && t.total.reached_by_pos[3] == 0u);
    CHECK(t.total.accepted_by_pos[1] == 1u && t.total.accepted_by_pos[2] == 0u);
    CHECK(t.total.rejection_depth_hist[2] == 1u);
    CHECK(t.slots[3].steps == 1u && t.slots[3].proposed == 4u);
    CHECK(t.slots[3].accepted == 2u && t.slots[3].committed == 3u);
    CHECK(t.slots[3].rejected == 1u && t.slots[3].spec_streams == 1u);
    CHECK(t.by_s[1].steps == 1u && t.by_s[1].committed == 3u);
    CHECK(t.by_s[1].wall_ns == 6'000'000u);
    CHECK(t.buckets[0].steps == 1u && t.buckets[0].committed == 3u);

    // Step 2: all K=4 drafts accepted plus bonus, greedy.
    t.begin_step_at(8'000'000u);
    t.begin_plan(5u);
    CHECK(t.add_stream(3u, 4u, 5u, true, DraftSource::DSpine2));
    t.add_phase_ns(Phase::Draft, 1'000'000u);
    t.add_phase_ns(Phase::Verify, 5'000'000u);
    const uint32_t full5[5] = {10u, 11u, 12u, 13u, 99u};
    o = observe(d4, 4u, full5, 5u, 5u);
    CHECK(o.outcome == StreamOutcome::AllAccepted);
    CHECK(t.complete_stream(3u, o, false));
    line = capture_finalize(t, 2u, 0, 14'000'000u);
    check_line_basics(line);
    CHECK(line.find("\"outcome\":\"all_accepted\"") != std::string::npos);
    CHECK(line.find("\"reject_depth\"") == std::string::npos);
    CHECK(line.find("\"accepted_by_pos\":[1,1,1,1]") != std::string::npos);
    CHECK(line.find("\"cond_survival_by_pos\":[1.000000,1.000000,1.000000,1.000000]") !=
          std::string::npos);
    CHECK(t.total.decode_steps == 2u && t.total.accepted == 6u && t.total.committed == 8u);
    CHECK(t.total.all_accepted == 1u && t.total.rejected == 1u);
    CHECK(t.total.verify_rows == 10u && t.total.wasted_verify_rows == 2u);
    CHECK(t.slots[3].steps == 2u && t.slots[3].all_accepted == 1u);

    // Step 3: sampled one-hot truncated by EOS after two accepted drafts.
    t.begin_step_at(20'000'000u);
    t.begin_plan(3u);
    CHECK(t.add_stream(0u, 2u, 3u, false, DraftSource::Suffix));
    const uint32_t eos_out[2] = {10u, 11u};
    o = observe(d4, 2u, eos_out, 2u, 3u, UINT32_MAX, 11u);
    CHECK(o.outcome == StreamOutcome::Truncated && o.stop == StopReason::Eos);
    CHECK(t.complete_stream(0u, o, true));
    t.add_phase_ns(Phase::Draft, 250'000u);
    t.add_phase_ns(Phase::Verify, 750'000u);
    t.add_phase_ns(Phase::Rollback, 125'000u);
    line = capture_finalize(t, 3u, 0, 22'000'000u);
    check_line_basics(line);
    CHECK(line.find("\"outcome\":\"truncated\"") != std::string::npos);
    CHECK(line.find("\"stop\":\"eos\"") != std::string::npos);
    CHECK(line.find("\"greedy\":false") != std::string::npos);
    CHECK(line.find("\"source\":\"suffix\"") != std::string::npos);
    CHECK(line.find("\"accepted_by_pos\":[1,1]") != std::string::npos);
    CHECK(line.find("\"reached_by_pos\":[1,1]") != std::string::npos);
    CHECK(t.total.truncated == 1u && t.total.rejected == 1u && t.total.all_accepted == 1u);
    CHECK(t.total.rejection_depth_hist[2] == 1u);

    // Step 4: sampled lossless truncated by remaining limit.
    t.begin_step_at(30'000'000u);
    t.begin_plan(4u);
    CHECK(t.add_stream(1u, 3u, 4u, false, DraftSource::External));
    const uint32_t d3[3] = {20u, 21u, 22u};
    const uint32_t rem_out[2] = {20u, 21u};
    o = observe(d3, 3u, rem_out, 2u, 4u, 2u, 0u);
    CHECK(o.outcome == StreamOutcome::Truncated && o.stop == StopReason::Remaining);
    CHECK(t.complete_stream(1u, o, true));
    line = capture_finalize(t, 4u, 0, 31'000'000u);
    check_line_basics(line);
    CHECK(line.find("\"stop\":\"remaining\"") != std::string::npos);
    CHECK(line.find("\"source\":\"external\"") != std::string::npos);
    CHECK(t.total.truncated == 2u && t.total.committed == 12u);

    // Step 5: K=1 all accepted with bonus token equal to draft; external seed source.
    t.begin_step_at(40'000'000u);
    t.begin_plan(2u);
    CHECK(t.add_stream(2u, 1u, 2u, false, DraftSource::External));
    const uint32_t d1[1] = {30u};
    const uint32_t same2[2] = {30u, 30u};
    o = observe(d1, 1u, same2, 2u, 2u);
    CHECK(o.accepted == 1u && o.outcome == StreamOutcome::AllAccepted);
    CHECK(t.complete_stream(2u, o, false));
    line = capture_finalize(t, 5u, 0, 41'000'000u);
    check_line_basics(line);
    CHECK(line.find("\"accepted\":1") != std::string::npos);
    CHECK(line.find("\"outcome\":\"all_accepted\"") != std::string::npos);

    // Step 6: K=0 plain decode; no speculative rows and no rejection.
    t.begin_step_at(50'000'000u);
    t.begin_plan(1u);
    CHECK(t.add_stream(5u, 0u, 1u, true, DraftSource::None));
    CHECK(t.complete_plain(5u, 1u, false));
    t.add_phase_ns(Phase::Draft, 200'000u);
    t.add_phase_ns(Phase::Verify, 300'000u);
    line = capture_finalize(t, 6u, 0, 51'000'000u);
    check_line_basics(line);
    CHECK(line.find("\"S\":1") != std::string::npos);
    CHECK(line.find("\"proposed\":0") != std::string::npos);
    CHECK(line.find("\"accepted\":0") != std::string::npos);
    CHECK(line.find("\"committed\":1") != std::string::npos);
    CHECK(line.find("\"verify_rows\":1") != std::string::npos);
    CHECK(line.find("\"wasted\":0") != std::string::npos);
    CHECK(line.find("\"outcome\":\"plain\"") != std::string::npos);
    CHECK(line.find("\"proposed_by_pos\":[]") != std::string::npos);
    CHECK(t.total.plain == 1u && t.total.plain_streams == 1u);
    CHECK(t.total.spec_streams == 5u);
    CHECK(t.slots[5].plain == 1u && t.slots[5].steps == 1u);

    // Step 7: mixed plan rows include non-decode rows; verify width counts decode rows only.
    t.begin_step_at(60'000'000u);
    t.begin_plan(8u);
    CHECK(t.add_stream(6u, 0u, 1u, true, DraftSource::None));
    CHECK(t.complete_plain(6u, 1u, false));
    CHECK(t.add_stream(7u, 1u, 2u, true, DraftSource::DSpine2));
    const uint32_t d7[1] = {31u};
    const uint32_t full7[2] = {31u, 88u};
    o = observe(d7, 1u, full7, 2u, 2u);
    CHECK(t.complete_stream(7u, o, false));
    line = capture_finalize(t, 7u, 0, 61'000'000u);
    check_line_basics(line);
    CHECK(line.find("\"S\":2") != std::string::npos);
    CHECK(line.find("\"plan_rows\":8") != std::string::npos);
    CHECK(line.find("\"verify_rows\":3") != std::string::npos);
    CHECK(line.find("\"proposed\":1") != std::string::npos);
    CHECK(line.find("\"committed\":3") != std::string::npos);
    CHECK(t.by_s[2].steps == 1u && t.by_s[2].decode_streams == 2u);
    CHECK(t.buckets[1].steps == 1u && t.buckets[1].decode_streams == 2u);

    // Overflow position and rejection-depth accounting, plus privacy-token guard.
    t.begin_step_at(70'000'000u);
    t.begin_plan(21u);
    CHECK(t.add_stream(9u, 20u, 21u, false, DraftSource::DSpine2));
    uint32_t d20[20];
    uint32_t out19[19];
    for (uint32_t i = 0; i < 20u; ++i) d20[i] = (i == 0u) ? 424242u : 100u + i;
    for (uint32_t i = 0; i < 19u; ++i) out19[i] = (i < 18u) ? d20[i] : 888888u;
    o = observe(d20, 20u, out19, 19u, 21u);
    CHECK(o.accepted == 18u && o.reached == 19u && o.committed == 19u);
    CHECK(o.outcome == StreamOutcome::Rejected && o.reject_depth == 18u);
    CHECK(t.complete_stream(9u, o, true));
    line = capture_finalize(t, 8u, 0, 71'000'000u);
    check_line_basics(line);
    CHECK(line.find("\"pos_overflow\":{\"proposed\":4,\"reached\":3,\"accepted\":2}") !=
          std::string::npos);
    CHECK(line.find("\"rejection_depth_overflow\":1") != std::string::npos);
    CHECK(line.find("\"wasted\":2") != std::string::npos);
    CHECK(t.slots[9].proposed == 20u && t.slots[9].reached == 19u);
    CHECK(t.slots[9].accepted == 18u && t.slots[9].committed == 19u);
    CHECK(t.slots[9].verify_rows == 21u && t.slots[9].wasted_verify_rows == 2u);
    CHECK(t.total.proposed_by_pos[15] == 1u);
    CHECK(t.total.pos_overflow_proposed >= 4u);
    CHECK(t.total.rejection_depth_overflow == 1u);
}

void test_concurrency_per_s_and_no_double_count() {
    SpecTelemetry t;
    t.configure(true, 0xfeedfaceULL);
    uint64_t start = 1'000'000u;
    const uint32_t active_counts[] = {1u, 2u, 3u, 4u, 5u, 8u, 9u};
    for (uint32_t S : active_counts) {
        t.begin_step_at(start);
        t.begin_plan(S * 2u);
        for (uint32_t i = 0; i < S; ++i) {
            CHECK(t.add_stream(i, 1u, 2u, true, DraftSource::DSpine2));
            const uint32_t d[1] = {50u + i};
            const uint32_t out[2] = {50u + i, 99u};
            auto o = observe(d, 1u, out, 2u, 2u);
            CHECK(o.outcome == StreamOutcome::AllAccepted);
            CHECK(t.complete_stream(i, o, false));
        }
        t.add_phase_ns(Phase::Draft, 2'000'000u);
        t.add_phase_ns(Phase::Verify, 5'000'000u);
        t.add_phase_ns(Phase::Rollback, 1'000'000u);
        const std::string line = capture_finalize(t, S, 0, start + 10'000'000u);
        check_line_basics(line);
        start += 10'000'000u;
    }
    CHECK(t.total.decode_steps == 7u && t.total.decode_streams == 32u);
    CHECK(t.total.committed == 64u && t.total.verify_rows == 64u);
    CHECK(t.total.wall_ns == 70'000'000u);
    // Each step's wall time is counted exactly once per S bucket, not once per stream.
    CHECK(t.by_s[1].steps == 1u && t.by_s[1].decode_streams == 1u);
    CHECK(t.by_s[1].committed == 2u && t.by_s[1].wall_ns == 10'000'000u);
    CHECK_NEAR(rate_per_ms(t.by_s[1].committed, t.by_s[1].wall_ns), 0.2, 1e-12);
    CHECK(t.by_s[2].steps == 1u && t.by_s[2].decode_streams == 2u);
    CHECK(t.by_s[2].committed == 4u && t.by_s[2].wall_ns == 10'000'000u);
    CHECK_NEAR(rate_per_ms(t.by_s[2].committed, t.by_s[2].wall_ns), 0.4, 1e-12);
    CHECK(t.by_s[9].steps == 1u && t.by_s[9].decode_streams == 9u);
    CHECK(t.by_s[9].committed == 18u && t.by_s[9].wall_ns == 10'000'000u);
    CHECK(t.by_s[10].steps == 0u);
    CHECK(t.buckets[0].steps == 1u && t.buckets[0].decode_streams == 1u);
    CHECK(t.buckets[1].steps == 1u && t.buckets[1].decode_streams == 2u);
    CHECK(t.buckets[2].steps == 2u && t.buckets[2].decode_streams == 7u);
    CHECK(t.buckets[3].steps == 2u && t.buckets[3].decode_streams == 13u);
    CHECK(t.buckets[4].steps == 1u && t.buckets[4].decode_streams == 9u);
    CHECK(t.buckets[0].wall_ns == 10'000'000u);
    CHECK(t.buckets[2].wall_ns == 20'000'000u);
    CHECK_NEAR(rate_per_ms(t.total.committed, t.total.wall_ns), 64.0 / 70.0, 1e-12);

    const std::string agg = capture_aggregate(t, 7u, EmitReason::Periodic);
    check_line_basics(agg);
    CHECK(agg.find("\"event\":\"periodic\"") != std::string::npos);
    CHECK(agg.find("\"run\":\"00000000feedface\"") != std::string::npos);
    CHECK(agg.find("\"engine_steps\":7") != std::string::npos);
    CHECK(agg.find("\"decode_steps\":7") != std::string::npos);
    CHECK(agg.find("\"decode_streams\":32") != std::string::npos);
    CHECK(agg.find("\"committed\":64") != std::string::npos);
    CHECK(agg.find("\"by_S\":{\"1\":{\"steps\":1") != std::string::npos);
    CHECK(agg.find("\"9\":{\"steps\":1") != std::string::npos);
    CHECK(agg.find("\"buckets\":{\"1\":") != std::string::npos);
    CHECK(agg.find("\"9+\":") != std::string::npos);
    CHECK(agg.find("\"device_elapsed_ms\":null") != std::string::npos);
    CHECK(agg.find("\"expert_traffic\":\"unavailable\"") != std::string::npos);
    CHECK(agg.find("\"row_proxy\":\"verify_rows_per_committed_tok\"") != std::string::npos);
}

void test_fail_cancel_prefill_and_drain() {
    SpecTelemetry t;
    t.configure(true, 0xabcdef0123456789ULL);

    // Pure prefill success (no decode/cancel records) must not emit or pollute decode totals.
    t.begin_step_at(1000u);
    t.begin_plan(64u);
    FILE *empty_fp = std::tmpfile();
    CHECK(empty_fp != nullptr);
    CHECK(!t.finalize_step(empty_fp, 1u, 0, 2000u));
    CHECK(read_tmp(empty_fp).empty());
    CHECK(t.total.steps == 0u && t.total.decode_steps == 0u);

    // Failure with one incomplete decode stream and one cancel record.
    t.begin_step_at(3000u);
    t.begin_plan(4u);
    CHECK(t.add_stream(4u, 3u, 4u, false, DraftSource::DSpine2));
    t.note_cancel(7);
    t.add_phase_ns(Phase::Draft, 100'000u);
    t.add_phase_ns(Phase::Verify, 200'000u);
    std::string line = capture_finalize(t, 1u, -7, 5000u);
    check_line_basics(line);
    CHECK(line.find("\"ok\":false") != std::string::npos);
    CHECK(line.find("\"status\":-7") != std::string::npos);
    CHECK(line.find("\"S\":1") != std::string::npos);
    CHECK(line.find("\"cancels\":1") != std::string::npos);
    CHECK(line.find("\"outcome\":\"failed\"") != std::string::npos);
    CHECK(line.find("\"outcome\":\"cancelled\"") != std::string::npos);
    CHECK(line.find("\"outcomes\":{\"all_accepted\":0,\"rejected\":0,\"truncated\":0,"
                   "\"plain\":0,\"cancelled\":1,\"failed\":1}") != std::string::npos);
    CHECK(t.total.failed_steps == 1u && t.total.decode_steps == 1u);
    CHECK(t.total.decode_streams == 1u && t.total.failed_streams == 1u);
    CHECK(t.total.cancelled == 1u && t.total.proposed == 0u && t.total.committed == 0u);
    CHECK(t.total.verify_rows == 0u && t.total.wasted_verify_rows == 0u);
    CHECK(t.slots[4].failed_streams == 1u && t.slots[7].cancelled == 1u);
    CHECK(t.by_s[1].steps == 1u && t.by_s[1].failed_steps == 1u);

    // Failure before any plan record still emits a valid failure step.
    t.begin_step_at(6000u);
    line = capture_finalize(t, 1u, -9, 7000u);
    check_line_basics(line);
    CHECK(line.find("\"S\":0") != std::string::npos);
    CHECK(line.find("\"ok\":false") != std::string::npos);
    CHECK(line.find("\"slots\":[]") != std::string::npos);
    CHECK(t.total.failed_steps == 2u && t.total.decode_steps == 1u);

    // State is clean for the next successful K0 step.
    t.begin_step_at(8000u);
    t.begin_plan(1u);
    CHECK(t.add_stream(8u, 0u, 1u, true, DraftSource::None));
    CHECK(t.complete_plain(8u, 1u, false));
    line = capture_finalize(t, 2u, 0, 9000u);
    check_line_basics(line);
    CHECK(line.find("\"outcome\":\"plain\"") != std::string::npos);
    CHECK(t.total.committed == 1u && t.total.plain == 1u);

    // Periodic cadence and idempotent drain.
    bool emitted = true;
    std::string out = capture_periodic(t, 127u, emitted);
    CHECK(!emitted && out.empty());
    out = capture_periodic(t, 128u, emitted);
    CHECK(emitted);
    check_line_basics(out);
    CHECK(out.find("\"event\":\"periodic\"") != std::string::npos);
    out = capture_periodic(t, 256u, emitted);
    CHECK(emitted);
    check_line_basics(out);

    bool drain_ok = false;
    std::string drain = capture_drain(t, 257u, true, drain_ok);
    CHECK(drain_ok);
    check_line_basics(drain);
    CHECK(drain.find("\"event\":\"drain\"") != std::string::npos);
    CHECK(drain.find("\"complete\":true") != std::string::npos);
    CHECK(drain.find("\"decode_steps\":2") != std::string::npos);
    CHECK(drain.find("\"failed_steps\":2") != std::string::npos);
    CHECK(drain.find("\"cancelled\":1") != std::string::npos);
    drain = capture_drain(t, 257u, true, drain_ok);
    CHECK(!drain_ok && drain.empty());

    // Empty enabled drain still emits one valid JSON line with zero rates.
    SpecTelemetry empty;
    empty.configure(true, 0u);
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    CHECK(empty.emit_json(fp, 0u, EmitReason::Teardown));
    std::string line0 = read_tmp(fp);
    if (g_dump_json) g_dump_lines.push_back(line0);
    check_line_basics(line0);
    CHECK(line0.find("\"event\":\"drain\"") != std::string::npos);
    CHECK(line0.find("\"decode_steps\":0") != std::string::npos);
    CHECK(line0.find("\"committed_per_ms\":0.000000") != std::string::npos);
    CHECK(line0.find("\"cond_survival_by_pos\":[]") != std::string::npos);
}

void test_bounds_and_invariants() {
    SpecTelemetry t;
    t.configure(true, 0x55aaULL);
    t.begin_step_at(1000u);
    t.begin_plan(2u);
    CHECK(!t.add_stream(kMaxSlots, 1u, 2u, true, DraftSource::DSpine2));
    CHECK(t.invalid_streams == 1u);
    CHECK(t.add_stream(255u, 2u, 3u, true, DraftSource::DSpine2));
    // Malformed record: accepted > reached, committed > verify_rows; clamp without underflow.
    const VerifyObservation bad{4u, 7u, 9u, 3u, 0u, StreamOutcome::Rejected, StopReason::None};
    CHECK(t.complete_stream(255u, bad, true));
    CHECK(t.complete_stream(254u, bad, false) == false);
    const std::string line = capture_finalize(t, 1u, 0, 2000u);
    check_line_basics(line);
    CHECK(t.slots[255].proposed == 2u && t.slots[255].reached == 2u);
    CHECK(t.slots[255].accepted == 2u && t.slots[255].committed == 3u);
    CHECK(t.slots[255].wasted_verify_rows == 0u);
    CHECK(t.invariant_clamps >= 3u);
}


void test_prefill_proposal_cost_generation_step() {
    SpecTelemetry t;
    t.configure(true, 0x1111222233334444ULL);

    // Final prefill with suffix deferral off generates the first eager draft.
    t.begin_step_at(1'000'000u);
    t.begin_plan(8u);
    t.add_phase_ns(Phase::Proposal, 3'000'000u);
    std::string line = capture_finalize(t, 1u, 0, 9'000'000u);
    check_line_basics(line);
    CHECK(line.find("\"S\":0") != std::string::npos);
    CHECK(line.find("\"slots\":[]") != std::string::npos);
    CHECK(line.find("\"draft_ms\":3.000000") != std::string::npos);
    CHECK(line.find("\"draft_gen_ms\":3.000000") != std::string::npos);
    CHECK(line.find("\"wall_ms\":8.000000") != std::string::npos);
    CHECK(t.total.steps == 1u && t.total.decode_steps == 0u);
    CHECK(t.total.draft_ns == 3'000'000u && t.total.proposal_ns == 3'000'000u);
    CHECK(t.by_s[0].steps == 0u);

    // Next stream consumes its own batch; proposal cost is explicitly generation-step work.
    t.begin_step_at(10'000'000u);
    t.begin_plan(3u);
    CHECK(t.add_stream(4u, 2u, 3u, true, DraftSource::DSpine2, 17u));
    const uint32_t d[2] = {10u, 11u};
    const uint32_t out[3] = {10u, 11u, 99u};
    auto o = observe(d, 2u, out, 3u, 3u);
    CHECK(t.complete_stream(4u, o, false, 17u));
    t.add_phase_ns(Phase::Draft, 1'000'000u);
    t.add_phase_ns(Phase::Proposal, 2'000'000u);
    line = capture_finalize(t, 2u, 0, 13'000'000u);
    check_line_basics(line);
    CHECK(line.find("\"S\":1") != std::string::npos);
    CHECK(line.find("\"draft_ms\":3.000000") != std::string::npos);
    CHECK(line.find("\"draft_gen_ms\":2.000000") != std::string::npos);
    CHECK(t.total.draft_ns == 6'000'000u && t.total.proposal_ns == 5'000'000u);
    CHECK(t.by_s[1].proposal_ns == 2'000'000u && t.by_s[1].draft_ns == 3'000'000u);

    // A pure prefill without any draft work still produces no record.
    t.begin_step_at(20'000'000u);
    t.begin_plan(32u);
    CHECK(!t.finalize_step(nullptr, 3u, 0, 21'000'000u));
    CHECK(t.total.steps == 2u);
}

void test_same_token_sampled_rejection_decision() {
    const uint32_t drafts[4] = {10u, 11u, 12u, 13u};
    const uint32_t same0[1] = {10u};  // correction happens to equal rejected draft[0]
    VerifierDecision rej0;
    rej0.valid = true;
    rej0.rejected = true;
    rej0.accepted = 0;
    auto o = observe_verify_decision(drafts, 4u, same0, 1u, 5u, UINT32_MAX, 0u, &rej0);
    CHECK(o.outcome == StreamOutcome::Rejected);
    CHECK(o.accepted == 0u && o.reached == 1u && o.reject_depth == 0u);
    CHECK(o.committed == 1u && o.stop == StopReason::None);
    // Old token-only classifier mislabels this exact case as one acceptance + truncation.
    auto legacy = observe_verify_decision(drafts, 4u, same0, 1u, 5u, UINT32_MAX, 0u, nullptr);
    CHECK(legacy.outcome != StreamOutcome::Rejected);
    CHECK(legacy.accepted == 1u && legacy.outcome == StreamOutcome::Truncated);

    const uint32_t same2[3] = {10u, 11u, 12u};
    VerifierDecision rej2;
    rej2.valid = true;
    rej2.rejected = true;
    rej2.accepted = 2;
    o = observe_verify_decision(drafts, 4u, same2, 3u, 5u, UINT32_MAX, 0u, &rej2);
    CHECK(o.outcome == StreamOutcome::Rejected);
    CHECK(o.accepted == 2u && o.reached == 3u && o.reject_depth == 2u && o.committed == 3u);

    SpecTelemetry t;
    t.configure(true, 0x1234ULL);
    t.begin_step_at(1000u);
    t.begin_plan(5u);
    CHECK(t.add_stream(0u, 4u, 5u, false, DraftSource::DSpark, 9u));
    CHECK(t.complete_stream(0u, o, false, 9u));
    std::string line = capture_finalize(t, 1u, 0, 2000u);
    check_line_basics(line);
    CHECK(line.find("\"outcome\":\"rejected\"") != std::string::npos);
    CHECK(line.find("\"reject_depth\":2") != std::string::npos);
    CHECK(line.find("\"accepted\":2") != std::string::npos);
    CHECK(line.find("\"outcomes\":{\"all_accepted\":0,\"rejected\":1") != std::string::npos);
    CHECK(t.total.rejected == 1u && t.total.truncated == 0u);
    CHECK(t.total.rejection_depth_hist[2] == 1u);
    CHECK(t.total.accepted == 2u && t.total.reached == 3u);
}

void test_slot_allocation_generations() {
    SpecTelemetry t;
    t.configure(true, 0x99aabbULL);
    const uint32_t d[1] = {5u};
    const uint32_t full[2] = {5u, 6u};

    // Generation 1 on physical slot 0.
    t.begin_step_at(1000u);
    t.begin_plan(2u);
    CHECK(t.add_stream(0u, 1u, 2u, false, DraftSource::Suffix, 1u));
    auto o = observe(d, 1u, full, 2u, 2u);
    CHECK(t.complete_stream(0u, o, false, 1u));
    std::string line1 = capture_finalize(t, 1u, 0, 2000u);
    CHECK(line1.find("\"slot\":0,\"alloc_gen\":1") != std::string::npos);

    // Cancellation still names generation 1.
    t.begin_step_at(3000u);
    t.begin_plan(1u);
    t.note_cancel(0, 1u);
    std::string line2 = capture_finalize(t, 2u, 0, 4000u);
    CHECK(line2.find("\"slot\":0,\"alloc_gen\":1,\"outcome\":\"cancelled\"") !=
          std::string::npos);

    // Physical slot 0 reused by generation 2.
    t.begin_step_at(5000u);
    t.begin_plan(2u);
    CHECK(t.add_stream(0u, 1u, 2u, true, DraftSource::DSpine2, 2u));
    CHECK(t.complete_stream(0u, o, false, 2u));
    std::string line3 = capture_finalize(t, 3u, 0, 6000u);
    CHECK(line3.find("\"slot\":0,\"alloc_gen\":2") != std::string::npos);
    // Generation mismatch does not complete the pending stream.
    t.begin_step_at(7000u);
    t.begin_plan(2u);
    CHECK(t.add_stream(0u, 1u, 2u, true, DraftSource::DSpine2, 3u));
    CHECK(!t.complete_stream(0u, o, false, 2u));

    // Physical slot 0 keeps valid combined totals; per-generation rows stay separate.
    CHECK(t.slots[0].committed == 4u && t.slots[0].cancelled == 1u);
    bool saw_g1 = false, saw_g2 = false;
    for (uint32_t i = 0; i < t.slot_gen_count; ++i) {
        const auto &g = t.slot_gens[i];
        if (g.slot != 0u) continue;
        if (g.alloc_gen == 1u) {
            saw_g1 = true;
            CHECK(g.steps == 1u && g.committed == 2u && g.cancelled == 1u);
        } else if (g.alloc_gen == 2u) {
            saw_g2 = true;
            CHECK(g.steps == 1u && g.committed == 2u && g.cancelled == 0u);
        }
    }
    CHECK(saw_g1 && saw_g2);
    std::string agg = capture_aggregate(t, 4u, EmitReason::Periodic);
    check_line_basics(agg);
    CHECK(agg.find("\"generations\":[") != std::string::npos);
    CHECK(agg.find("\"slot\":0,\"alloc_gen\":1,") != std::string::npos);
    CHECK(agg.find("\"slot\":0,\"alloc_gen\":2,") != std::string::npos);
    CHECK(agg.find("\"generation_overflow\":0") != std::string::npos);
}

void test_generation_table_overflow_explicit() {
    SpecTelemetry t;
    t.configure(true, 0x7777ULL);
    for (uint32_t i = 0; i < kMaxSlotGens + 1u; ++i) {
        t.begin_step_at(1000u + i * 1000u);
        t.begin_plan(1u);
        CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, i + 1u));
        CHECK(t.complete_plain(0u, 1u, false, i + 1u));
        CHECK(t.finalize_step(nullptr, i + 1u, 0, 1500u + i * 1000u));
    }
    CHECK(t.slot_gen_count == kMaxSlotGens);
    CHECK(t.slot_gen_overflow == 1u);
    std::string agg = capture_aggregate(t, kMaxSlotGens + 1u, EmitReason::Drain);
    check_line_basics(agg);
    CHECK(agg.find("\"generation_overflow\":1") != std::string::npos);
}

void test_bounded_serialized_output_and_drops() {
    // Queue overflow is bounded and counted; drain reports cumulative drops.
    {
        FILE *fp = std::tmpfile();
        CHECK(fp != nullptr);
        SpecTelemetry t;
        t.configure(true, 0xfeed0001ULL);
        flockfile(fp);
        t.start_output(fp);
        for (uint32_t i = 0; i < 6u; ++i) {
            t.begin_step_at(1'000'000u + i * 1'000'000u);
            t.begin_plan(1u);
            CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
            CHECK(t.complete_plain(0u, 1u, false, 1u));
            t.finalize_step_queued(i + 1u, 0, 2'000'000u + i * 1'000'000u);
        }
        funlockfile(fp);
        CHECK(t.emit_drain_queued(6u, true));
        t.stop_output();
        const std::string out = read_tmp(fp);
        CHECK(t.dropped_records() == 3u);
        size_t lines = 0;
        size_t pos = 0;
        bool saw_drain_drops = false;
        while (pos < out.size()) {
            const size_t end = out.find('\n', pos);
            CHECK(end != std::string::npos);
            if (end == std::string::npos) break;
            const std::string one = out.substr(pos, end - pos + 1u);
            check_line_basics(one);
            ++lines;
            if (one.find("\"event\":\"drain\"") != std::string::npos) {
                CHECK(one.find("\"dropped_records\":3") != std::string::npos);
                saw_drain_drops = true;
            }
            pos = end + 1u;
        }
        CHECK(lines == 4u && saw_drain_drops);
    }
    // Oversize / full ring direct checks.
    {
        RecordQueue q;
        CHECK(q.dropped() == 0u);
        char tiny[2] = "x";
        CHECK(q.push(tiny, 1u));
        static char huge[kMaxRecordBytes + 1];
        CHECK(!q.push(huge, sizeof(huge)));
        CHECK(q.dropped() == 1u);
        q.reset();
        CHECK(q.dropped() == 0u);
    }
    // Concurrent external stderr-style writer: every JSON line stays whole.
    {
        FILE *fp = std::tmpfile();
        CHECK(fp != nullptr);
        RecordQueue q;
        q.start(fp);
        std::atomic<bool> go{true};
        std::thread noisy([&] {
            for (int i = 0; i < 150; ++i)
                std::fprintf(fp, "noise-%03d-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n", i);
            go.store(false, std::memory_order_release);
        });
        for (int i = 0; i < 100; ++i) {
            char line[160];
            const int n = std::snprintf(
                line, sizeof(line),
                "{\"schema\":\"host.serialize.v1\",\"i\":%d,\"pad\":\"bbbbbbbbbbbbbbbbbbbb\"}\n",
                i);
            CHECK(n > 0);
            while (!q.push(line, size_t(n))) std::this_thread::yield();
            q.flush();
        }
        noisy.join();
        q.flush();
        q.stop();
        const std::string out = read_tmp(fp);
        int json_lines = 0, noise_lines = 0;
        size_t pos = 0;
        while (pos < out.size()) {
            const size_t end = out.find('\n', pos);
            CHECK(end != std::string::npos);
            if (end == std::string::npos) break;
            const std::string one = out.substr(pos, end - pos);
            if (one.rfind("{\"schema\":\"host.serialize.v1\"", 0) == 0) {
                CHECK(one.find("noise") == std::string::npos);
                CHECK(one.back() == '}');
                ++json_lines;
            } else {
                CHECK(one.rfind("noise-", 0) == 0);
                CHECK(one.find('{') == std::string::npos);
                ++noise_lines;
            }
            pos = end + 1u;
        }
        CHECK(json_lines == 100 && noise_lines == 150);
        CHECK(q.dropped() == 0u);
    }
}

void test_non_emitting_plain_decode() {
    CHECK(!row_emitting(1u));
    CHECK(row_emitting(3u));
    SpecTelemetry t;
    t.configure(true, 0x2468ULL);
    // Non-emitting plain decode: no stream registered, no step record, no failure.
    t.begin_step_at(1000u);
    t.begin_plan(1u);
    CHECK(!t.finalize_step(nullptr, 1u, 0, 2000u));
    CHECK(t.total.steps == 0u && t.total.decode_streams == 0u);
    CHECK(t.total.failed_streams == 0u && t.total.failed_steps == 0u);
    // Mixed plan: only the emitting plain row is registered and completed.
    t.begin_step_at(3000u);
    t.begin_plan(2u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 5u));
    CHECK(t.complete_plain(0u, 1u, false, 5u));
    std::string line = capture_finalize(t, 2u, 0, 4000u);
    check_line_basics(line);
    CHECK(line.find("\"S\":1") != std::string::npos);
    CHECK(line.find("\"plain\":1") != std::string::npos);
    CHECK(line.find("\"failed\":0") != std::string::npos);
    CHECK(t.total.plain == 1u && t.total.failed_streams == 0u);
    CHECK(t.total.decode_streams == 1u && t.total.plain_streams == 1u);
}

} // namespace

int main(int argc, char **argv) {
    g_dump_json = (argc > 1 && std::strcmp(argv[1], "--dump-json") == 0);
    test_constants_cadence_and_flag();
    test_disabled_zero_output_and_no_phase();
    test_observe_decisions_greedy_and_sampled();
    test_step_records_and_totals();
    test_concurrency_per_s_and_no_double_count();
    test_fail_cancel_prefill_and_drain();
    test_bounds_and_invariants();
    test_prefill_proposal_cost_generation_step();
    test_same_token_sampled_rejection_decision();
    test_slot_allocation_generations();
    test_generation_table_overflow_explicit();
    test_bounded_serialized_output_and_drops();
    test_non_emitting_plain_decode();

    if (g_dump_json) {
        for (const auto &line : g_dump_lines) std::fwrite(line.data(), 1, line.size(), stdout);
    }
    std::fprintf(stderr, "checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
