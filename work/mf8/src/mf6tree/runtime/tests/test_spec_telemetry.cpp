#include "spec_telemetry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <atomic>
#include <chrono>
#include <errno.h>
#include <fcntl.h>
#include <poll.h>
#include <signal.h>
#include <string>
#include <sys/mman.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <thread>
#include <unistd.h>
#include <vector>

static std::atomic<uint64_t> g_allocs{0};
#if defined(__GNUC__)
#pragma GCC diagnostic push
#pragma GCC diagnostic ignored "-Wmismatched-new-delete"
#endif
void *operator new(std::size_t n) {
    ++g_allocs;
    if (void *p = std::malloc(n ? n : 1)) return p;
    throw std::bad_alloc();
}
void *operator new[](std::size_t n) { return ::operator new(n); }
void *operator new(std::size_t n, const std::nothrow_t &) noexcept {
    ++g_allocs;
    return std::malloc(n ? n : 1);
}
void *operator new[](std::size_t n, const std::nothrow_t &t) noexcept {
    return ::operator new(n, t);
}
void operator delete(void *p) noexcept { std::free(p); }
void operator delete[](void *p) noexcept { std::free(p); }
void operator delete(void *p, std::size_t) noexcept { std::free(p); }
void operator delete[](void *p, std::size_t) noexcept { std::free(p); }
void operator delete(void *p, const std::nothrow_t &) noexcept { std::free(p); }
void operator delete[](void *p, const std::nothrow_t &) noexcept { std::free(p); }
#if defined(__GNUC__)
#pragma GCC diagnostic pop
#endif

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


std::vector<std::string> split_lines(const std::string &in) {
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
                          uint32_t eos = 0, const VerifierDecision *decision = nullptr) {
    return observe_verify_decision(drafts, K, emitted, committed, verify_rows, remaining, eos,
                                   decision);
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
    CHECK(kMaxSendAttempts == 2u && kDiagReadAttempts == 8u);
    CHECK(kMaxRecordBytes == 65536u);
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

    // Loss ledger: every attempt lands in exactly one bucket; partial send counts.
    OutputSink sink;
    sink.attempt(10u);
    sink.mark_written(10u);
    sink.attempt(5u);
    sink.mark_dropped(5u);
    sink.attempt(10u);
    sink.mark_failed(10u, 4u, EPROTO, true);
    const OutputHealth lh = sink.health();
    CHECK(lh.records_attempted == 3u && lh.records_written == 1u);
    CHECK(lh.frames_dropped == 1u && lh.write_failures == 1u);
    CHECK(lh.dropped_records() == 2u && lh.loss_consistent());
    CHECK(lh.bytes_attempted == 25u && lh.bytes_written == 14u && lh.bytes_dropped == 11u);
    CHECK(lh.partial_messages == 1u && lh.failed && lh.error_errno == EPROTO);
}

void test_disabled_zero_output_and_no_phase() {
    SpecTelemetry t;
    CHECK(!t.enabled());
    CHECK(t.total_stats().steps == 0u);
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
    CHECK(t.total_stats().steps == 0u);
    CHECK(t.total_stats().draft_ns == 0u);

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
    CHECK(t.total_stats().steps == 1u && t.total_stats().decode_steps == 1u);
    CHECK(t.total_stats().decode_streams == 1u && t.total_stats().spec_streams == 1u);
    CHECK(t.total_stats().plain_streams == 0u && t.total_stats().proposed == 4u);
    CHECK(t.total_stats().reached == 3u && t.total_stats().accepted == 2u && t.total_stats().committed == 3u);
    CHECK(t.total_stats().verify_rows == 5u && t.total_stats().wasted_verify_rows == 2u);
    CHECK(t.total_stats().rejected == 1u && t.total_stats().all_accepted == 0u && t.total_stats().truncated == 0u);
    CHECK(t.total_stats().draft_ns == 1'000'000u && t.total_stats().verify_ns == 4'000'000u);
    CHECK(t.total_stats().rollback_ns == 500'000u && t.total_stats().wall_ns == 6'000'000u);
    CHECK(t.total_stats().proposed_by_pos[3] == 1u && t.total_stats().proposed_by_pos[4] == 0u);
    CHECK(t.total_stats().reached_by_pos[2] == 1u && t.total_stats().reached_by_pos[3] == 0u);
    CHECK(t.total_stats().accepted_by_pos[1] == 1u && t.total_stats().accepted_by_pos[2] == 0u);
    CHECK(t.total_stats().rejection_depth_hist[2] == 1u);
    CHECK(t.slot_stats(3).steps == 1u && t.slot_stats(3).proposed == 4u);
    CHECK(t.slot_stats(3).accepted == 2u && t.slot_stats(3).committed == 3u);
    CHECK(t.slot_stats(3).rejected == 1u && t.slot_stats(3).spec_streams == 1u);
    CHECK(t.by_s(1).steps == 1u && t.by_s(1).committed == 3u);
    CHECK(t.by_s(1).wall_ns == 6'000'000u);
    CHECK(t.bucket(0).steps == 1u && t.bucket(0).committed == 3u);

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
    CHECK(t.total_stats().decode_steps == 2u && t.total_stats().accepted == 6u && t.total_stats().committed == 8u);
    CHECK(t.total_stats().all_accepted == 1u && t.total_stats().rejected == 1u);
    CHECK(t.total_stats().verify_rows == 10u && t.total_stats().wasted_verify_rows == 2u);
    CHECK(t.slot_stats(3).steps == 2u && t.slot_stats(3).all_accepted == 1u);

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
    CHECK(t.total_stats().truncated == 1u && t.total_stats().rejected == 1u && t.total_stats().all_accepted == 1u);
    CHECK(t.total_stats().rejection_depth_hist[2] == 1u);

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
    CHECK(t.total_stats().truncated == 2u && t.total_stats().committed == 12u);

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
    CHECK(t.total_stats().plain == 1u && t.total_stats().plain_streams == 1u);
    CHECK(t.total_stats().spec_streams == 5u);
    CHECK(t.slot_stats(5).plain == 1u && t.slot_stats(5).steps == 1u);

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
    CHECK(t.by_s(2).steps == 1u && t.by_s(2).decode_streams == 2u);
    CHECK(t.bucket(1).steps == 1u && t.bucket(1).decode_streams == 2u);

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
    CHECK(t.slot_stats(9).proposed == 20u && t.slot_stats(9).reached == 19u);
    CHECK(t.slot_stats(9).accepted == 18u && t.slot_stats(9).committed == 19u);
    CHECK(t.slot_stats(9).verify_rows == 21u && t.slot_stats(9).wasted_verify_rows == 2u);
    CHECK(t.total_stats().proposed_by_pos[15] == 1u);
    CHECK(t.total_stats().pos_overflow_proposed >= 4u);
    CHECK(t.total_stats().rejection_depth_overflow == 1u);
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
    CHECK(t.total_stats().decode_steps == 7u && t.total_stats().decode_streams == 32u);
    CHECK(t.total_stats().committed == 64u && t.total_stats().verify_rows == 64u);
    CHECK(t.total_stats().wall_ns == 70'000'000u);
    // Each step's wall time is counted exactly once per S bucket, not once per stream.
    CHECK(t.by_s(1).steps == 1u && t.by_s(1).decode_streams == 1u);
    CHECK(t.by_s(1).committed == 2u && t.by_s(1).wall_ns == 10'000'000u);
    CHECK_NEAR(rate_per_ms(t.by_s(1).committed, t.by_s(1).wall_ns), 0.2, 1e-12);
    CHECK(t.by_s(2).steps == 1u && t.by_s(2).decode_streams == 2u);
    CHECK(t.by_s(2).committed == 4u && t.by_s(2).wall_ns == 10'000'000u);
    CHECK_NEAR(rate_per_ms(t.by_s(2).committed, t.by_s(2).wall_ns), 0.4, 1e-12);
    CHECK(t.by_s(9).steps == 1u && t.by_s(9).decode_streams == 9u);
    CHECK(t.by_s(9).committed == 18u && t.by_s(9).wall_ns == 10'000'000u);
    CHECK(t.by_s(10).steps == 0u);
    CHECK(t.bucket(0).steps == 1u && t.bucket(0).decode_streams == 1u);
    CHECK(t.bucket(1).steps == 1u && t.bucket(1).decode_streams == 2u);
    CHECK(t.bucket(2).steps == 2u && t.bucket(2).decode_streams == 7u);
    CHECK(t.bucket(3).steps == 2u && t.bucket(3).decode_streams == 13u);
    CHECK(t.bucket(4).steps == 1u && t.bucket(4).decode_streams == 9u);
    CHECK(t.bucket(0).wall_ns == 10'000'000u);
    CHECK(t.bucket(2).wall_ns == 20'000'000u);
    CHECK_NEAR(rate_per_ms(t.total_stats().committed, t.total_stats().wall_ns), 64.0 / 70.0, 1e-12);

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
    CHECK(t.total_stats().steps == 0u && t.total_stats().decode_steps == 0u);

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
    CHECK(t.total_stats().failed_steps == 1u && t.total_stats().decode_steps == 1u);
    CHECK(t.total_stats().decode_streams == 1u && t.total_stats().failed_streams == 1u);
    CHECK(t.total_stats().cancelled == 1u && t.total_stats().proposed == 0u && t.total_stats().committed == 0u);
    CHECK(t.total_stats().verify_rows == 0u && t.total_stats().wasted_verify_rows == 0u);
    CHECK(t.slot_stats(4).failed_streams == 1u && t.slot_stats(7).cancelled == 1u);
    CHECK(t.by_s(1).steps == 1u && t.by_s(1).failed_steps == 1u);

    // Failure before any plan record still emits a valid failure step.
    t.begin_step_at(6000u);
    line = capture_finalize(t, 1u, -9, 7000u);
    check_line_basics(line);
    CHECK(line.find("\"S\":0") != std::string::npos);
    CHECK(line.find("\"ok\":false") != std::string::npos);
    CHECK(line.find("\"slots\":[]") != std::string::npos);
    CHECK(t.total_stats().failed_steps == 2u && t.total_stats().decode_steps == 1u);

    // State is clean for the next successful K0 step.
    t.begin_step_at(8000u);
    t.begin_plan(1u);
    CHECK(t.add_stream(8u, 0u, 1u, true, DraftSource::None));
    CHECK(t.complete_plain(8u, 1u, false));
    line = capture_finalize(t, 2u, 0, 9000u);
    check_line_basics(line);
    CHECK(line.find("\"outcome\":\"plain\"") != std::string::npos);
    CHECK(t.total_stats().committed == 1u && t.total_stats().plain == 1u);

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
    CHECK(t.invalid_streams() == 1u);
    CHECK(t.add_stream(255u, 2u, 3u, true, DraftSource::DSpine2));
    // Malformed record: accepted > reached, committed > verify_rows; clamp without underflow.
    const VerifyObservation bad{4u, 7u, 9u, 3u, 0u, StreamOutcome::Rejected, StopReason::None};
    CHECK(t.complete_stream(255u, bad, true));
    CHECK(t.complete_stream(254u, bad, false) == false);
    const std::string line = capture_finalize(t, 1u, 0, 2000u);
    check_line_basics(line);
    CHECK(t.slot_stats(255).proposed == 2u && t.slot_stats(255).reached == 2u);
    CHECK(t.slot_stats(255).accepted == 2u && t.slot_stats(255).committed == 3u);
    CHECK(t.slot_stats(255).wasted_verify_rows == 0u);
    CHECK(t.invariant_clamps() >= 3u);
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
    CHECK(t.total_stats().steps == 1u && t.total_stats().decode_steps == 0u);
    CHECK(t.total_stats().draft_ns == 3'000'000u && t.total_stats().proposal_ns == 3'000'000u);
    CHECK(t.by_s(0).steps == 0u);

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
    CHECK(t.total_stats().draft_ns == 6'000'000u && t.total_stats().proposal_ns == 5'000'000u);
    CHECK(t.by_s(1).proposal_ns == 2'000'000u && t.by_s(1).draft_ns == 3'000'000u);

    // A pure prefill without any draft work still produces no record.
    t.begin_step_at(20'000'000u);
    t.begin_plan(32u);
    CHECK(!t.finalize_step(nullptr, 3u, 0, 21'000'000u));
    CHECK(t.total_stats().steps == 2u);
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
    CHECK(t.total_stats().rejected == 1u && t.total_stats().truncated == 0u);
    CHECK(t.total_stats().rejection_depth_hist[2] == 1u);
    CHECK(t.total_stats().accepted == 2u && t.total_stats().reached == 3u);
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
    CHECK(t.slot_stats(0).committed == 4u && t.slot_stats(0).cancelled == 1u);
    bool saw_g1 = false, saw_g2 = false;
    for (uint32_t i = 0; i < t.slot_gen_count(); ++i) {
        const auto &g = t.slot_gen(i);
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
    CHECK(t.slot_gen_count() == kMaxSlotGens);
    CHECK(t.slot_gen_overflow() == 1u);
    std::string agg = capture_aggregate(t, kMaxSlotGens + 1u, EmitReason::Drain);
    std::vector<std::string> lines = split_lines(agg);
    CHECK(lines.size() == 1u + 258u + 1u);
    check_line_basics(lines.front());
    check_line_basics(lines.back());
    const std::string &summary = lines.front();
    CHECK(summary.find("\"event\":\"drain\"") != std::string::npos);
    CHECK(summary.find("\"aggregate_id\":1") != std::string::npos);
    CHECK(summary.find("\"generation_overflow\":1") != std::string::npos);
    CHECK(summary.find("\"aggregate_overflow\":1") != std::string::npos);
    CHECK(summary.find("\"detail_chunks\":258") != std::string::npos);
    CHECK(summary.find("\"detail_dropped\":null") != std::string::npos);
    CHECK(summary.find("\"by_S\":{}") != std::string::npos);
    CHECK(summary.find("\"slots\":[]") != std::string::npos);
    CHECK(summary.find("\"generations\":[]") != std::string::npos);
    CHECK(summary.size() <= 4096u);
    size_t details = 0;
    uint32_t expect_idx = 0;
    for (size_t i = 1; i + 1 < lines.size(); ++i) {
        check_line_basics(lines[i]);
        CHECK(lines[i].size() <= 4096u);
        const std::string idx = "\"detail_index\":" + std::to_string(expect_idx++);
        CHECK(lines[i].find(idx) != std::string::npos);
        CHECK(lines[i].find("\"detail_total\":258") != std::string::npos);
        CHECK(lines[i].find("\"aggregate_id\":1") != std::string::npos);
        if (lines[i].find("\"event\":\"aggregate_detail\"") != std::string::npos) ++details;
    }
    CHECK(details == 258u && expect_idx == 258u);
    const std::string &end = lines.back();
    CHECK(end.find("\"event\":\"aggregate_end\"") != std::string::npos);
    CHECK(end.find("\"aggregate_id\":1") != std::string::npos);
    CHECK(end.find("\"detail_chunks\":258") != std::string::npos);
    CHECK(end.find("\"detail_sent\":258") != std::string::npos);
    CHECK(end.find("\"detail_dropped\":0") != std::string::npos);
    CHECK(end.find("\"summary_written\":true") != std::string::npos);
    CHECK(end.find("\"records_attempted\":259") != std::string::npos);
    CHECK(end.find("\"records_written\":259") != std::string::npos);
    CHECK(end.find("\"dropped_records\":0") != std::string::npos);
}

static bool make_seqpacket(int fds[2], int sndbuf = 0) {
    if (::socketpair(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, fds) != 0)
        return false;
    if (sndbuf > 0) (void)::setsockopt(fds[1], SOL_SOCKET, SO_SNDBUF, &sndbuf, sizeof(sndbuf));
    return true;
}

static std::string read_fd_all(int fd, int timeout_ms = 1000) {
    std::string out;
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        char buf[70000];
        const ssize_t n = ::recv(fd, buf, sizeof(buf), 0);
        if (n > 0) {
            out.append(buf, size_t(n));
            continue;
        }
        if (n == 0) break;
        if (errno == EINTR) continue;
        if (errno != EAGAIN && errno != EWOULDBLOCK) break;
        const auto left = std::chrono::duration_cast<std::chrono::milliseconds>(
            deadline - std::chrono::steady_clock::now()).count();
        if (left <= 0) break;
        struct pollfd pfd { fd, POLLIN, 0 };
        const int pr = ::poll(&pfd, 1, int(left));
        if (pr < 0 && errno == EINTR) continue;
        if (pr <= 0) break;
    }
    return out;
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

static size_t fill_until_full(int fd, char c) {
    const std::string unit(1024, c);
    size_t total = 0;
    for (;;) {
        const ssize_t w = ::send(fd, unit.data(), unit.size(), MSG_DONTWAIT | MSG_NOSIGNAL);
        if (w == ssize_t(unit.size())) { total += size_t(w); continue; }
        if (w < 0 && errno == EINTR) continue;
        break;
    }
    return total;
}

static void emit_plain_step(SpecTelemetry &t, uint64_t seq, uint32_t streams = 1u,
                            uint64_t gen = 1u) {
    t.begin_step_at(seq * 1'000'000u);
    t.begin_plan(streams);
    for (uint32_t i = 0; i < streams; ++i) {
        CHECK(t.add_stream(i, 0u, 1u, true, DraftSource::None, gen));
        CHECK(t.complete_plain(i, 1u, false, gen));
    }
    (void)t.finalize_step_queued(seq, 0, seq * 1'000'000u + 500'000u);
}

static double g_stop_full_ms = 0.0;
static size_t g_large_lines = 0;
static size_t g_large_summary_bytes = 0;
static size_t g_large_max_line = 0;

static double elapsed_ms(std::chrono::steady_clock::time_point start) {
    return std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - start).count();
}

void test_large_aggregate_split_bounded_frames() {
    SpecTelemetry t;
    t.configure(true, 0x515151515151ULL);
    for (uint32_t s = 1u; s <= kMaxSlots; ++s) {
        t.begin_step_at(uint64_t(s) * 1'000'000u);
        t.begin_plan(s);
        for (uint32_t i = 0; i < s; ++i) {
            CHECK(t.add_stream(i, 0u, 1u, true, DraftSource::None, 1u));
            CHECK(t.complete_plain(i, 1u, false, 1u));
        }
        CHECK(t.finalize_step(nullptr, s, 0, uint64_t(s) * 1'000'000u + 500'000u));
    }
    CHECK(t.total_stats().steps == 256u);
    CHECK(t.total_stats().decode_streams == 32896u);
    CHECK(t.total_stats().committed == 32896u);
    CHECK(t.slot_gen_count() == 256u && t.slot_gen_overflow() == 0u);
    bool emitted = false;
    std::string out = capture_drain(t, 256u, true, emitted);
    CHECK(emitted);
    std::vector<std::string> lines = split_lines(out);
    CHECK(lines.size() == 1u + 768u + 1u);
    size_t by_s = 0, slots = 0, gens = 0;
    size_t max_line = 0;
    for (size_t i = 0; i < lines.size(); ++i) {
        check_line_basics(lines[i]);
        max_line = std::max(max_line, lines[i].size());
        CHECK(lines[i].size() <= 4096u);
        if (i == 0 || i + 1 == lines.size()) continue;
        CHECK(lines[i].find("\"event\":\"aggregate_detail\"") != std::string::npos);
        CHECK(lines[i].find("\"aggregate_id\":1") != std::string::npos);
        CHECK(lines[i].find("\"detail_total\":768") != std::string::npos);
        CHECK(lines[i].find("\"detail_index\":" + std::to_string(i - 1)) !=
              std::string::npos);
        if (lines[i].find("\"kind\":\"by_S\"") != std::string::npos) ++by_s;
        if (lines[i].find("\"kind\":\"slot\"") != std::string::npos) ++slots;
        if (lines[i].find("\"kind\":\"generation\"") != std::string::npos) ++gens;
    }
    CHECK(by_s == 256u && slots == 256u && gens == 256u);
    CHECK(max_line <= 4096u);
    g_large_lines = lines.size();
    g_large_max_line = max_line;
    g_large_summary_bytes = lines.front().size();
    const std::string &summary = lines.front();
    CHECK(summary.size() <= 4096u);
    CHECK(summary.find("\"event\":\"drain\"") != std::string::npos);
    CHECK(summary.find("\"complete\":true") != std::string::npos);
    CHECK(summary.find("\"aggregate_overflow\":1") != std::string::npos);
    CHECK(summary.find("\"detail_chunks\":768") != std::string::npos);
    CHECK(summary.find("\"detail_dropped\":null") != std::string::npos);
    CHECK(summary.find("\"generation_overflow\":0") != std::string::npos);
    CHECK(summary.find("\"by_S\":{}") != std::string::npos);
    CHECK(summary.find("\"slots\":[]") != std::string::npos);
    CHECK(summary.find("\"generations\":[]") != std::string::npos);
    CHECK(summary.find("\"committed\":32896") != std::string::npos);
    CHECK(summary.find("\"dropped_records\":0") != std::string::npos);
    CHECK(summary.find("\"output_failed\":false") != std::string::npos);
    const std::string &end = lines.back();
    CHECK(end.find("\"event\":\"aggregate_end\"") != std::string::npos);
    CHECK(end.find("\"aggregate_id\":1") != std::string::npos);
    CHECK(end.find("\"detail_chunks\":768") != std::string::npos);
    CHECK(end.find("\"detail_sent\":768") != std::string::npos);
    CHECK(end.find("\"detail_dropped\":0") != std::string::npos);
    CHECK(end.find("\"summary_written\":true") != std::string::npos);
}

void test_bounded_serialized_output_and_drops() {
    // Full seqpacket: step frames drop whole; drain summary reports exact ledger.
    {
        int p[2];
        CHECK(make_seqpacket(p, 4096));
        const size_t fill = fill_until_full(p[1], 'x');
        CHECK(fill > 0u);
        SpecTelemetry t;
        CHECK(t.configure(true, 0xfeed0001ULL));
        CHECK(t.start_output_fd(p[1]));
        for (uint32_t i = 0; i < 6u; ++i) emit_plain_step(t, i + 1u);
        const OutputHealth h0 = t.output_health();
        CHECK(h0.frames_dropped == 6u && h0.records_attempted == 6u);
        CHECK(h0.records_written == 0u && h0.bytes_written == 0u);
        CHECK(h0.bytes_attempted == h0.bytes_dropped && h0.bytes_dropped > 0u);
        CHECK(h0.partial_messages == 0u && h0.loss_consistent());
        CHECK(h0.dropped_records() == 6u);
        CHECK(drain_now(p[0]).size() == fill);
        CHECK(t.emit_drain_queued(6u, true));
        t.stop_output();
        const OutputHealth h = t.output_health();
        CHECK(h.records_attempted == 7u && h.records_written == 1u);
        CHECK(h.frames_dropped == 6u && h.write_failures == 0u && !h.failed);
        CHECK(h.dropped_records() == 6u && h.loss_consistent());
        CHECK(h.bytes_attempted == h.bytes_written + h.bytes_dropped);
        DiagnosticSnapshot ds;
        CHECK(t.final_diagnostics(ds));
        CHECK(ds.final && !ds.active && ds.configured && ds.exclusive_owner);
        CHECK(ds.records_attempted == 7u && ds.records_written == 1u);
        CHECK(ds.dropped_records() == 6u && ds.bytes_dropped > 0u);
        CHECK(ds.bytes_attempted == ds.bytes_written + ds.bytes_dropped);
        CHECK(ds.drain_ok && ds.drain_engine_steps == 6u && ds.loss_consistent());
        const std::string out = read_fd_all(p[0]);
        ::close(p[0]);
        std::vector<std::string> lines = split_lines(out);
        CHECK(lines.size() == 1u);
        check_line_basics(lines[0]);
        CHECK(lines[0].find("\"event\":\"drain\"") != std::string::npos);
        CHECK(lines[0].find("\"aggregate_id\":1") != std::string::npos);
        CHECK(lines[0].find("\"dropped_records\":6") != std::string::npos);
        CHECK(lines[0].find("\"frames_dropped\":6") != std::string::npos);
        CHECK(lines[0].find("\"records_attempted\":6") != std::string::npos);
        CHECK(lines[0].find("\"records_written\":0") != std::string::npos);
        CHECK(lines[0].find("\"exclusive_owner\":true") != std::string::npos);
        CHECK(lines[0].find("\"partial_messages\":0") != std::string::npos);
        CHECK(lines[0].find("\"bytes_attempted\":") != std::string::npos);
    }
    // Oversize direct frame counts bytes + record; atomic packet arrives whole.
    {
        int p[2];
        CHECK(make_seqpacket(p));
        SpecTelemetry t;
        CHECK(t.configure(true, 0xfeed0002ULL));
        CHECK(t.start_output_fd(p[1]));
        std::vector<char> huge(kMaxRecordBytes + 1u, 'x');
        CHECK(!t.emit_raw_frame(huge.data(), huge.size()));
        OutputHealth h = t.output_health();
        CHECK(h.frames_dropped == 1u && h.records_attempted == 1u);
        CHECK(h.bytes_attempted == huge.size() && h.bytes_dropped == huge.size());
        CHECK(h.records_written == 0u && h.loss_consistent());
        std::string big(32768u, 'b');
        big.front() = '{';
        big[big.size() - 2u] = '}';
        big.back() = '\n';
        CHECK(t.emit_raw_frame(big.data(), big.size()));
        h = t.output_health();
        CHECK(h.records_attempted == 2u && h.records_written == 1u);
        CHECK(h.frames_dropped == 1u && h.loss_consistent());
        CHECK(h.bytes_written == big.size());
        CHECK(h.bytes_attempted == huge.size() + big.size());
        CHECK(h.bytes_dropped == huge.size());
        char pkt[70000];
        const ssize_t first = ::recv(p[0], pkt, sizeof(pkt), 0);
        CHECK(first == ssize_t(big.size()));
        CHECK(std::memcmp(pkt, big.data(), big.size()) == 0);
        t.stop_output();
        ::close(p[0]);
    }
    // Fully blocked pipe: stop is close-only (no pending suffix/poll), instant.
    {
        int p[2];
        CHECK(make_seqpacket(p, 4096));
        const size_t fill = fill_until_full(p[1], 'z');
        CHECK(fill > 0u);
        SpecTelemetry t;
        CHECK(t.configure(true, 0xfeed0004ULL));
        CHECK(t.start_output_fd(p[1]));
        for (uint32_t i = 0; i < 4u; ++i) emit_plain_step(t, i + 1u);
        CHECK(!t.emit_drain_queued(4u, true));
        const auto t0 = std::chrono::steady_clock::now();
        t.stop_output();
        g_stop_full_ms = elapsed_ms(t0);
        CHECK(g_stop_full_ms < 100.0);
        const OutputHealth h = t.output_health();
        CHECK(h.active == false && !h.failed);
        CHECK(h.records_attempted == 5u && h.frames_dropped == 5u);
        CHECK(h.records_written == 0u && h.bytes_written == 0u);
        CHECK(h.bytes_attempted == h.bytes_dropped && h.loss_consistent());
        DiagnosticSnapshot ds;
        CHECK(t.final_diagnostics(ds) && ds.final && !ds.drain_ok);
        CHECK(ds.records_attempted == 5u && ds.dropped_records() == 5u);
        CHECK(read_fd_all(p[0]).size() == fill);
        ::close(p[0]);
    }
    // Competing direct-descriptor noise on another sink never splits our JSON.
    {
        FILE *noise = std::tmpfile();
        CHECK(noise != nullptr);
        int p[2];
        CHECK(make_seqpacket(p, 65536));
        SpecTelemetry t;
        CHECK(t.configure(true, 0xfeed0005ULL));
        CHECK(t.start_output_fd(p[1]));
        const int noise_fd = ::fileno(noise);
        std::thread noisy([&] {
            for (int i = 0; i < 150; ++i) {
                char line[96];
                const int n = std::snprintf(
                    line, sizeof(line),
                    "noise-%03d-aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa\n", i);
                if (n > 0) {
                    size_t off = 0;
                    while (off < size_t(n)) {
                        const ssize_t w = ::write(noise_fd, line + off, size_t(n) - off);
                        if (w > 0) off += size_t(w);
                        else if (!(w < 0 && errno == EINTR)) break;
                    }
                }
            }
        });
        for (int i = 0; i < 100; ++i) {
            char line[200];
            const int n = std::snprintf(
                line, sizeof(line),
                "{\"schema\":\"host.serialize.v1\",\"i\":%d,\"pad\":"
                "\"bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb\"}\n", i);
            CHECK(n > 0);
            CHECK(t.emit_raw_frame(line, size_t(n)));
        }
        noisy.join();
        t.stop_output();
        const std::string out = read_fd_all(p[0]);
        ::close(p[0]);
        int json_lines = 0;
        for (const auto &one : split_lines(out)) {
            CHECK(one.front() == '{' && one.back() == '\n');
            CHECK(one.find("noise") == std::string::npos);
            CHECK(one.rfind("{\"schema\":\"host.serialize.v1\"", 0) == 0);
            ++json_lines;
        }
        CHECK(json_lines == 100);
        const OutputHealth h = t.output_health();
        CHECK(h.frames_dropped == 0u && h.records_written == 100u);
        CHECK(h.records_attempted == 100u && h.loss_consistent());
        CHECK(std::fseek(noise, 0, SEEK_SET) == 0);
        std::string noise_out;
        char buf[512];
        size_t r = 0;
        while ((r = std::fread(buf, 1, sizeof(buf), noise)) > 0) noise_out.append(buf, r);
        std::fclose(noise);
        int noise_lines = 0;
        for (const auto &one : split_lines(noise_out)) {
            CHECK(one.rfind("noise-", 0) == 0 && one.find('{') == std::string::npos);
            ++noise_lines;
        }
        CHECK(noise_lines == 150);
    }
    // Split aggregate: summary first, detail frames carry id/index/total; an
    // interrupted stream still validates when the next step succeeds.
    {
        SpecTelemetry t;
        CHECK(t.configure(true, 0xfeed0006ULL));
        for (uint32_t i = 0; i < kMaxSlotGens + 1u; ++i) {
            t.begin_step_at(1000u + i * 1000u);
            t.begin_plan(1u);
            CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, i + 1u));
            CHECK(t.complete_plain(0u, 1u, false, i + 1u));
            CHECK(t.finalize_step(nullptr, i + 1u, 0, 1500u + i * 1000u));
        }
        int p[2];
        CHECK(make_seqpacket(p, 4096));
        CHECK(t.start_output_fd(p[1]));
        CHECK(t.maybe_emit_periodic_queued(128u));
        const std::string partial = drain_now(p[0]);
        std::vector<std::string> plines = split_lines(partial);
        CHECK(!plines.empty());
        check_line_basics(plines.front());
        CHECK(plines.front().find("\"event\":\"periodic\"") != std::string::npos);
        CHECK(plines.front().find("\"aggregate_id\":1") != std::string::npos);
        CHECK(plines.front().find("\"aggregate_overflow\":1") != std::string::npos);
        CHECK(plines.front().find("\"detail_chunks\":258") != std::string::npos);
        CHECK(plines.front().find("\"detail_dropped\":null") != std::string::npos);
        CHECK(t.output_health().frames_dropped > 0u);
        CHECK(t.output_health().loss_consistent());
        for (const auto &one : plines) g_dump_lines.push_back(one);
        t.begin_step_at(9'000'000u);
        t.begin_plan(1u);
        CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
        CHECK(t.complete_plain(0u, 1u, false, 1u));
        CHECK(t.finalize_step_queued(kMaxSlotGens + 1u, 0, 9'500'000u));
        const std::string next = drain_now(p[0]);
        std::vector<std::string> nlines = split_lines(next);
        CHECK(nlines.size() == 1u);
        check_line_basics(nlines[0]);
        CHECK(nlines[0].find("\"event\":\"step\"") != std::string::npos);
        CHECK(nlines[0].find("\"dropped_records\":") != std::string::npos);
        for (const auto &one : nlines) g_dump_lines.push_back(one);
        t.stop_output();
        ::close(p[0]);
    }
}

void test_output_config_fd_errors_and_shutdown() {
    bool en = true;
    int fd = -1;
    CHECK(parse_output_config(nullptr, nullptr, true, en, fd) && !en && fd == -1);
    CHECK(parse_output_config("0", nullptr, true, en, fd) && !en);
    CHECK(parse_output_config("1", "3", true, en, fd) && en && fd == 3);
    CHECK(parse_output_config("1", "42", false, en, fd) && en && fd == 42);
    CHECK(parse_output_config("1", "42", true, en, fd) && en && fd == 42);
    CHECK(!parse_output_config("1", nullptr, true, en, fd));
    CHECK(parse_output_config("1", nullptr, false, en, fd) && en);
    CHECK(!parse_output_config("0", "3", true, en, fd));
    CHECK(!parse_output_config("0", "3", false, en, fd));
    CHECK(!parse_output_config("", nullptr, true, en, fd));
    CHECK(!parse_output_config("2", "3", true, en, fd));
    CHECK(!parse_output_config("true", "3", true, en, fd));
    const char *bad_fd[] = {"", "0", "1", "2", "01", "-1", "+3", " 3", "3 ", "3\n",
                            "0x3", "3x", "999999999999"};
    for (const char *v : bad_fd) {
        en = false;
        fd = 99;
        CHECK(!parse_output_config("1", v, true, en, fd));
        CHECK(!parse_output_config("0", v, false, en, fd));
    }

    const int stderr_fl = ::fcntl(2, F_GETFL);
    SpecTelemetry t;
    CHECK(t.configure(true, 0x1234ULL));

    // Blocking seqpacket rejected without mutating flags.
    {
        int bp[2];
        CHECK(::socketpair(AF_UNIX, SOCK_SEQPACKET, 0, bp) == 0);
        const int fl0 = ::fcntl(bp[1], F_GETFL);
        const int fd0 = ::fcntl(bp[1], F_GETFD);
        CHECK(!t.start_output_fd(bp[1]));
        OutputHealth h = t.output_health();
        CHECK(h.error_errno == EINVAL && !h.configured && !h.active && !h.exclusive_owner);
        CHECK(::fcntl(bp[1], F_GETFL) == fl0 && ::fcntl(bp[1], F_GETFD) == fd0);
        CHECK(::close(bp[0]) == 0 && ::close(bp[1]) == 0);
    }
    // Explicitly rejected descriptor types (old pipe/regular acceptance is gone).
    {
        int pp[2];
        CHECK(::pipe2(pp, O_NONBLOCK | O_CLOEXEC) == 0);
        const int fl0 = ::fcntl(pp[1], F_GETFL);
        CHECK(!t.start_output_fd(pp[1]));
        CHECK(t.output_health().error_errno == EINVAL);
        CHECK(::fcntl(pp[1], F_GETFL) == fl0);
        CHECK(::close(pp[0]) == 0 && ::close(pp[1]) == 0);
        CHECK(!t.start_output_fd(pp[0]));
        const int mfd = ::memfd_create("d62-memfd", MFD_CLOEXEC);
        CHECK(mfd >= 3);
        if (mfd >= 3) {
            CHECK(::fcntl(mfd, F_SETFL, O_NONBLOCK) == 0);
            CHECK(!t.start_output_fd(mfd));
            CHECK(t.output_health().error_errno == EINVAL);
            CHECK(::close(mfd) == 0);
        }
        int sp[2];
        CHECK(::socketpair(AF_UNIX, SOCK_STREAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, sp) == 0);
        CHECK(!t.start_output_fd(sp[1]));
        CHECK(t.output_health().error_errno == EINVAL);
        CHECK(::close(sp[0]) == 0 && ::close(sp[1]) == 0);
        int dp[2];
        CHECK(::socketpair(AF_UNIX, SOCK_DGRAM | SOCK_NONBLOCK | SOCK_CLOEXEC, 0, dp) == 0);
        CHECK(!t.start_output_fd(dp[1]));
        CHECK(t.output_health().error_errno == EINVAL);
        CHECK(::close(dp[0]) == 0 && ::close(dp[1]) == 0);
        const int full = ::open("/dev/full", O_WRONLY | O_NONBLOCK);
        if (full >= 3) {
            CHECK(!t.start_output_fd(full));
            CHECK(t.output_health().error_errno == EINVAL);
            CHECK(::close(full) == 0);
        }
    }
    // Unconnected and path/abstract-bound seqpackets rejected.
    {
        const int un = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        CHECK(un >= 3);
        if (un >= 3) {
            CHECK(!t.start_output_fd(un));
            CHECK(t.output_health().error_errno == EINVAL);
            CHECK(::close(un) == 0);
        }
        const int srv = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        const int cli = ::socket(AF_UNIX, SOCK_SEQPACKET | SOCK_NONBLOCK | SOCK_CLOEXEC, 0);
        CHECK(srv >= 3 && cli >= 3);
        if (srv >= 3 && cli >= 3) {
            struct sockaddr_un addr {};
            addr.sun_family = AF_UNIX;
            addr.sun_path[0] = '\0';
            const int n = std::snprintf(addr.sun_path + 1, sizeof(addr.sun_path) - 1,
                                        "d62-%d", int(::getpid()));
            const socklen_t len = socklen_t(offsetof(struct sockaddr_un, sun_path) + 1 + n);
            CHECK(::bind(srv, reinterpret_cast<struct sockaddr *>(&addr), len) == 0);
            CHECK(::listen(srv, 1) == 0);
            CHECK(::connect(cli, reinterpret_cast<struct sockaddr *>(&addr), len) == 0);
            const int acc = ::accept4(srv, nullptr, nullptr, SOCK_CLOEXEC);
            CHECK(acc >= 3);
            CHECK(!t.start_output_fd(cli));
            CHECK(t.output_health().error_errno == EINVAL);
            if (acc >= 3) {
                CHECK(!t.start_output_fd(acc));
                CHECK(t.output_health().error_errno == EINVAL);
                CHECK(::close(acc) == 0);
            }
        }
        if (srv >= 3) CHECK(::close(srv) == 0);
        if (cli >= 3) CHECK(::close(cli) == 0);
    }
    // stdio, closed, read-only and directory remain rejected.
    {
        CHECK(!t.start_output_fd(2));
        CHECK(t.output_health().error_errno == EINVAL);
        int bad = ::dup(1);
        if (bad >= 0) {
            CHECK(!t.start_output_fd(bad));
            CHECK(::close(bad) == 0);
        }
        int read_pair[2];
        CHECK(::pipe2(read_pair, O_NONBLOCK | O_CLOEXEC) == 0);
        CHECK(!t.start_output_fd(read_pair[0]));
        CHECK(t.output_health().error_errno == EBADF);
        CHECK(::close(read_pair[0]) == 0 && ::close(read_pair[1]) == 0);
        int closed[2];
        CHECK(::pipe(closed) == 0);
        CHECK(::close(closed[0]) == 0 && ::close(closed[1]) == 0);
        CHECK(!t.start_output_fd(closed[1]));
        CHECK(t.output_health().error_errno == EBADF);
        const int dir = ::open("/tmp", O_RDONLY | O_DIRECTORY | O_NONBLOCK);
        if (dir >= 3) {
            CHECK(!t.start_output_fd(dir));
            CHECK(t.output_health().error_errno == EBADF ||
                  t.output_health().error_errno == EISDIR);
            CHECK(::close(dir) == 0);
        }
    }
    // Duplicate alias rejected EEXIST; original remains valid.
    {
        int good[2];
        CHECK(make_seqpacket(good));
        const int dupw = ::dup(good[1]);
        CHECK(dupw >= 3);
        if (dupw >= 3) {
            const int dfl = ::fcntl(dupw, F_GETFD);
            CHECK(!t.start_output_fd(dupw));
            CHECK(t.output_health().error_errno == EEXIST);
            CHECK(::fcntl(dupw, F_GETFD) == dfl);
            CHECK(::close(dupw) == 0);
        }
        const int good_fl = ::fcntl(good[1], F_GETFL);
        CHECK(::fcntl(good[1], F_SETFD, 0) == 0); // prove CLOEXEC is established
        CHECK(t.start_output_fd(good[1]));
        CHECK(::fcntl(good[1], F_GETFL) == good_fl);
        CHECK((::fcntl(good[1], F_GETFD) & FD_CLOEXEC) != 0);
        const OutputHealth cfg = t.output_health();
        CHECK(cfg.configured && cfg.active && cfg.exclusive_owner && !cfg.failed);
        CHECK(cfg.error_errno == 0 && cfg.loss_consistent());
        t.stop_output();
        CHECK(::fcntl(good[1], F_GETFD) < 0 && errno == EBADF);
        const OutputHealth stopped = t.output_health();
        CHECK(stopped.configured && !stopped.active && stopped.exclusive_owner);
        CHECK(::close(good[0]) == 0);
    }
    // /dev/full via FILE* serializer counts flush failure; no silent success.
    {
        FILE *ff = std::fopen("/dev/full", "w");
        CHECK(ff != nullptr);
        if (ff) {
            SpecTelemetry f;
            CHECK(f.configure(true, 0x4321ULL));
            f.begin_step_at(1000u);
            f.begin_plan(1u);
            CHECK(f.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
            CHECK(f.complete_plain(0u, 1u, false, 1u));
            CHECK(!f.finalize_step(ff, 1u, 0, 2000u));
            const OutputHealth h = f.output_health();
            CHECK(h.failed && h.write_failures == 1u && h.dropped_records() == 1u);
            CHECK(h.records_attempted == 1u && h.records_written == 0u);
            CHECK(h.bytes_attempted == h.bytes_dropped && h.loss_consistent());
            std::fclose(ff);
        }
    }
    // EPIPE: counted per submission, MSG_NOSIGNAL, pending SIGPIPE untouched.
    {
        sigset_t set, oldmask, pend;
        sigemptyset(&set);
        sigaddset(&set, SIGPIPE);
        CHECK(::pthread_sigmask(SIG_BLOCK, &set, &oldmask) == 0);
        struct timespec zero { 0, 0 };
        while (::sigtimedwait(&set, nullptr, &zero) >= 0) {}
        CHECK(::raise(SIGPIPE) == 0);
        CHECK(::sigpending(&pend) == 0 && sigismember(&pend, SIGPIPE) == 1);
        struct sigaction before {}, after {};
        CHECK(::sigaction(SIGPIPE, nullptr, &before) == 0);
        int ep[2];
        CHECK(make_seqpacket(ep));
        SpecTelemetry e;
        CHECK(e.configure(true, 0x9999ULL));
        CHECK(e.start_output_fd(ep[1]));
        CHECK(::close(ep[0]) == 0);
        static const char line[] = "{\"schema\":\"host.serialize.v1\",\"i\":9}\n";
        const size_t n = sizeof(line) - 1u;
        CHECK(!e.emit_raw_frame(line, n));
        OutputHealth h = e.output_health();
        CHECK(h.failed && h.error_errno == EPIPE);
        CHECK(h.write_failures == 1u && h.frames_dropped == 0u);
        CHECK(h.records_attempted == 1u && h.records_written == 0u);
        CHECK(h.bytes_attempted == n && h.bytes_dropped == n && h.partial_messages == 0u);
        CHECK(h.dropped_records() == 1u && h.loss_consistent());
        CHECK(!e.emit_raw_frame(line, n));
        h = e.output_health();
        CHECK(h.write_failures == 2u && h.dropped_records() == 2u);
        CHECK(h.records_attempted == 2u && h.bytes_attempted == 2u * n);
        CHECK(h.bytes_dropped == 2u * n && h.loss_consistent());
        CHECK(::sigpending(&pend) == 0 && sigismember(&pend, SIGPIPE) == 1);
        CHECK(::sigaction(SIGPIPE, nullptr, &after) == 0);
        CHECK(before.sa_handler == after.sa_handler && before.sa_flags == after.sa_flags);
        CHECK(!e.emit_drain_queued(1u, true));
        e.stop_output();
        DiagnosticSnapshot ds;
        CHECK(e.final_diagnostics(ds));
        CHECK(ds.final && ds.failed && ds.error_errno == EPIPE);
        CHECK(ds.records_attempted == 3u && ds.records_written == 0u);
        CHECK(ds.dropped_records() == 3u);
        CHECK(ds.bytes_dropped == ds.bytes_attempted && ds.bytes_dropped > 2u * n);
        CHECK(ds.loss_consistent());
        CHECK(!ds.drain_ok && ds.active == false && ds.configured && ds.exclusive_owner);
        const DiagnosticSnapshot kept = ds;
        CHECK(e.configure(false, 0u));
        DiagnosticSnapshot fs;
        CHECK(e.final_diagnostics(fs) && fs.final);
        CHECK(fs.records_attempted == kept.records_attempted &&
              fs.records_written == kept.records_written &&
              fs.write_failures == kept.write_failures &&
              fs.bytes_dropped == kept.bytes_dropped && fs.failed &&
              fs.error_errno == EPIPE);
        DiagnosticSnapshot empty;
        SpecTelemetry fresh;
        CHECK(!fresh.diagnostics(empty));
        CHECK(!empty.enabled && !empty.final && empty.records_attempted == 0u);
        while (::sigtimedwait(&set, nullptr, &zero) >= 0) {}
        CHECK(::pthread_sigmask(SIG_SETMASK, &oldmask, nullptr) == 0);
    }
    // Rejected-descriptor reason survives final health independently of sink.
    {
        int bp[2];
        CHECK(::pipe2(bp, O_NONBLOCK | O_CLOEXEC) == 0);
        SpecTelemetry r;
        CHECK(r.configure(true, 0xbad0ULL));
        CHECK(!r.start_output_fd(bp[1]));
        r.stop_output();
        DiagnosticSnapshot rs;
        CHECK(r.final_diagnostics(rs));
        CHECK(rs.final && !rs.configured && !rs.active && !rs.exclusive_owner && !rs.failed);
        CHECK(rs.error_errno == EINVAL && rs.records_attempted == 0u && rs.loss_consistent());
        CHECK(::close(bp[0]) == 0 && ::close(bp[1]) == 0);
    }
    if (stderr_fl >= 0) CHECK(::fcntl(2, F_GETFL) == stderr_fl);
}

struct ClockSpy {
    uint64_t calls = 0;
};
static uint64_t spy_clock(void *ctx) {
    ++static_cast<ClockSpy *>(ctx)->calls;
    return 4242u;
}

void test_disabled_clock_allocation_and_repeated_enabled_no_alloc() {
    CHECK(sizeof(SpecTelemetry) <= 32u);
    SpecTelemetry t;
    ClockSpy spy;
    t.set_clock(&spy_clock, &spy);
    CHECK(t.configure(false, 0u));
    CHECK(!t.enabled());
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    const uint64_t a0 = g_allocs.load();
    const uint64_t c0 = spy.calls;
    t.begin_step();
    t.begin_step_at(123u);
    t.begin_plan(4u);
    CHECK(!t.add_stream(0u, 2u, 3u, true, DraftSource::DSpine2, 1u));
    t.note_cancel(1);
    t.add_phase_ns(Phase::Draft, 1000u);
    {
        HostPhase ph(t, Phase::Draft);
        ph.stop();
    }
    CHECK(!t.complete_plain(0u, 1u, false, 1u));
    CHECK(!t.finalize_step(fp, 1u, 0, 2000u));
    CHECK(!t.finalize_step_queued(1u, 0, 2000u));
    CHECK(!t.maybe_emit_periodic(fp, 128u));
    CHECK(!t.maybe_emit_periodic_queued(128u));
    CHECK(!t.emit_json(fp, 1u, EmitReason::Drain));
    CHECK(!t.emit_drain(fp, 2u, true));
    CHECK(!t.emit_drain_queued(2u, true));
    t.stop_output();
    (void)t.output_health();
    DiagnosticSnapshot disabled_snap;
    CHECK(!t.diagnostics(disabled_snap));
    CHECK(!disabled_snap.enabled && disabled_snap.records_attempted == 0u);
    CHECK(t.total_stats().steps == 0u && t.phase_ns(Phase::Draft) == 0u);
    const uint64_t a1 = g_allocs.load();
    CHECK(a1 == a0);
    CHECK(spy.calls == c0);

    // configure(true) allocates state once; clock hook survives configure.
    CHECK(t.configure(true, 0x1234ULL));
    CHECK(t.enabled());
    CHECK(g_allocs.load() > a1);
    t.begin_step();
    {
        HostPhase ph(t, Phase::Draft);
        ph.stop();
    }
    t.begin_plan(1u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
    CHECK(t.complete_plain(0u, 1u, false, 1u));
    CHECK(t.finalize_step(fp, 1u, 0));
    CHECK(spy.calls >= 4u);
    CHECK(t.total_stats().draft_ns == 0u);
    DiagnosticSnapshot live_snap;
    CHECK(t.diagnostics(live_snap) && live_snap.enabled && live_snap.steps == 1u);
    CHECK(!live_snap.final);
    // Disabled again: no clock after configure(false); final snapshot kept.
    CHECK(t.configure(false, 0u));
    DiagnosticSnapshot final_snap;
    CHECK(t.final_diagnostics(final_snap));
    CHECK(final_snap.final && final_snap.enabled && final_snap.steps == 1u);
    const uint64_t c1 = spy.calls;
    t.begin_step();
    t.finalize_step_queued(1u, 0);
    CHECK(spy.calls == c1);

    // Enabled steady-state step: no per-step heap allocation, 1000 steps.
    SpecTelemetry e;
    CHECK(e.configure(true, 0x5678ULL));
    auto one_step = [&]() {
        e.begin_step_at(1000u);
        e.begin_plan(1u);
        CHECK(e.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
        CHECK(e.complete_plain(0u, 1u, false, 1u));
        CHECK(e.finalize_step(nullptr, 1u, 0, 2000u));
    };
    one_step();
    const uint64_t a2 = g_allocs.load();
    for (int i = 0; i < 1000; ++i) one_step();
    const uint64_t a3 = g_allocs.load();
    CHECK(a3 == a2);
    (void)std::fclose(fp);
}

static uint64_t median_u64(std::vector<uint64_t> &v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2u];
}

__attribute__((noinline)) static uint64_t bench_once(SpecTelemetry &t, uint32_t streams) {
    t.begin_step_at(1'000'000u);
    t.begin_plan(streams);
    uint64_t acc = 0;
    for (uint32_t i = 0; i < streams; ++i) {
        acc += t.add_stream(i, 0u, 1u, true, DraftSource::None, 1u) ? 1u : 0u;
        acc += t.complete_plain(i, 1u, false, 1u) ? 1u : 0u;
        asm volatile("" : "+r"(acc) :: "memory");
    }
    acc += t.finalize_step(nullptr, 1u, 0, 2'000'000u) ? 1u : 0u;
    acc += t.phase_ns(Phase::Draft);
    return acc;
}

static uint64_t bench_step_ns(uint32_t streams, bool enabled) {
    SpecTelemetry t;
    CHECK(t.configure(enabled, 0xbbbbULL));
    uint64_t sink = 0;
    auto once = [&]() { sink += bench_once(t, streams); };
    asm volatile("" : "+r"(sink));
    for (int i = 0; i < 50; ++i) once();
    std::vector<uint64_t> samples;
    for (int g = 0; g < 11; ++g) {
        const int n = 100;
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 0; i < n; ++i) once();
        const auto dt = std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - t0).count();
        samples.push_back(uint64_t(dt / n));
    }
    asm volatile("" : "+r"(sink));
    (void)sink;
    return median_u64(samples);
}

void run_bench() {
    std::fprintf(stderr, "bench sizeof_facade=%zu sizeof_state=%zu large_lines=%zu "
                 "large_summary_bytes=%zu large_max_line=%zu stop_full_ms=%.3f\n",
                 sizeof(SpecTelemetry), sizeof(SpecState), g_large_lines,
                 g_large_summary_bytes, g_large_max_line, g_stop_full_ms);
    for (uint32_t s : {1u, 64u, 256u}) {
        const uint64_t dis = bench_step_ns(s, false);
        const uint64_t en = bench_step_ns(s, true);
        std::fprintf(stderr, "bench S=%u disabled_ns=%llu enabled_us=%.3f\n", s,
                     (unsigned long long)dis, double(en) / 1000.0);
    }
}

void test_repeated_output_lifecycle() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0x1010ULL));
    static const char line[] = "{\"schema\":\"host.serialize.v1\",\"cycle\":1}\n";
    for (int i = 0; i < 64; ++i) {
        int p[2];
        CHECK(make_seqpacket(p, 4096));
        CHECK(t.start_output_fd(p[1]));
        CHECK(t.emit_raw_frame(line, sizeof(line) - 1u));
        t.stop_output();
        const OutputHealth h = t.output_health();
        CHECK(h.records_attempted == 1u && h.records_written == 1u);
        CHECK(h.frames_dropped == 0u && !h.failed && h.loss_consistent());
        DiagnosticSnapshot ds;
        CHECK(t.final_diagnostics(ds));
        CHECK(ds.final && !ds.active && ds.records_written == 1u &&
              ds.dropped_records() == 0u && ds.loss_consistent());
        const std::string out = read_fd_all(p[0]);
        ::close(p[0]);
        CHECK(out == std::string(line));
    }
    // Double stop is a no-op and does not double-close a reused fd number.
    int p[2];
    CHECK(make_seqpacket(p, 4096));
    const int wfd = p[1];
    CHECK(t.start_output_fd(wfd));
    t.stop_output();
    t.stop_output();
    CHECK(::fcntl(wfd, F_GETFD) < 0 && errno == EBADF);
    CHECK(::close(p[0]) == 0);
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
    CHECK(t.total_stats().steps == 0u && t.total_stats().decode_streams == 0u);
    CHECK(t.total_stats().failed_streams == 0u && t.total_stats().failed_steps == 0u);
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
    CHECK(t.total_stats().plain == 1u && t.total_stats().failed_streams == 0u);
    CHECK(t.total_stats().decode_streams == 1u && t.total_stats().plain_streams == 1u);
}

void test_exhaustive_k0_512_semantics() {
    uint32_t drafts[512];
    for (uint32_t i = 0; i < 512u; ++i) drafts[i] = 1000u + i * 3u;
    uint32_t out[514];
    for (uint32_t K = 0; K <= 512u; ++K) {
        for (uint32_t i = 0; i < K; ++i) out[i] = drafts[i];
        out[K] = 999999u;
        auto o = observe(drafts, K, out, K + 1u, K + 1u);
        CHECK(o.accepted == K && o.reached == K && o.committed == K + 1u);
        CHECK(o.outcome == (K ? StreamOutcome::AllAccepted : StreamOutcome::Plain));
        CHECK(o.stop == (K ? StopReason::None : StopReason::None));
        if (K > 0u) {
            VerifierDecision all;
            all.valid = true;
            all.accepted = K;
            auto od = observe(drafts, K, out, K + 1u, K + 1u, UINT32_MAX, 0u, &all);
            CHECK(od.outcome == StreamOutcome::AllAccepted && od.accepted == K);

            const uint32_t depth = K - 1u;
            for (uint32_t i = 0; i < depth; ++i) out[i] = drafts[i];
            out[depth] = 888888u;
            auto r = observe(drafts, K, out, depth + 1u, K + 1u);
            CHECK(r.outcome == StreamOutcome::Rejected && r.accepted == depth);
            CHECK(r.reached == depth + 1u && r.committed == depth + 1u);
            CHECK(r.reject_depth == depth && r.stop == StopReason::None);
            VerifierDecision rej;
            rej.valid = true;
            rej.rejected = true;
            rej.accepted = depth;
            auto rd = observe(drafts, K, out, depth + 1u, K + 1u, UINT32_MAX, 0u, &rej);
            CHECK(rd.outcome == StreamOutcome::Rejected && rd.accepted == depth);
            CHECK(rd.reached == depth + 1u && rd.reject_depth == depth);

            const uint32_t p = K / 2u;
            for (uint32_t i = 0; i <= p; ++i) out[i] = drafts[i];
            const uint32_t eos = drafts[p];
            auto e = observe(drafts, K, out, p + 1u, K + 1u, UINT32_MAX, eos);
            CHECK(e.outcome == StreamOutcome::Truncated && e.stop == StopReason::Eos);
            CHECK(e.accepted == p + 1u && e.reached == p + 1u && e.committed == p + 1u);
            VerifierDecision de;
            de.valid = true;
            de.accepted = p + 1u;
            auto ed = observe(drafts, K, out, p + 1u, K + 1u, UINT32_MAX, eos, &de);
            CHECK(ed.outcome == StreamOutcome::Truncated && ed.stop == StopReason::Eos);
            CHECK(ed.accepted == p + 1u && ed.committed == p + 1u);

            uint32_t rem = K / 3u + 1u;
            if (rem > K) rem = K;
            for (uint32_t i = 0; i < K; ++i) out[i] = drafts[i];
            auto tr = observe(drafts, K, out, rem, K + 1u, rem, 0u);
            CHECK(tr.outcome == StreamOutcome::Truncated && tr.stop == StopReason::Remaining);
            CHECK(tr.accepted == rem && tr.reached == rem && tr.committed == rem);
            VerifierDecision dt;
            dt.valid = true;
            dt.accepted = rem;
            auto trd = observe(drafts, K, out, rem, K + 1u, rem, 0u, &dt);
            CHECK(trd.outcome == StreamOutcome::Truncated && trd.stop == StopReason::Remaining);

            for (uint32_t i = 0; i < K; ++i) out[i] = drafts[i];
            out[K] = eos;
            auto eb = observe(drafts, K, out, K + 1u, K + 1u, UINT32_MAX, eos);
            CHECK(eb.outcome == StreamOutcome::AllAccepted && eb.stop == StopReason::Eos);
        }
    }
    // Every sampled rejection depth 0..511, even when correction == draft.
    for (uint32_t depth = 0; depth < 512u; ++depth) {
        for (uint32_t i = 0; i <= depth; ++i) out[i] = drafts[i];
        VerifierDecision v;
        v.valid = true;
        v.rejected = true;
        v.accepted = depth;
        auto o = observe(drafts, 512u, out, depth + 1u, 513u, UINT32_MAX, 0u, &v);
        CHECK(o.outcome == StreamOutcome::Rejected && o.accepted == depth);
        CHECK(o.reached == depth + 1u && o.committed == depth + 1u);
        CHECK(o.reject_depth == depth && o.stop == StopReason::None);
        auto legacy = observe(drafts, 512u, out, depth + 1u, 513u, UINT32_MAX, 0u, nullptr);
        CHECK(legacy.outcome != StreamOutcome::Rejected);
        if (depth < 511u) {
            auto rem = observe(drafts, 512u, out, depth + 1u, 513u, depth + 1u, 0u, &v);
            CHECK(rem.outcome == StreamOutcome::Rejected && rem.stop == StopReason::Remaining);
        }
    }
    // K=512 single slot: bounded pos arrays + exact overflow sums.
    {
        SpecTelemetry t;
        t.configure(true, 0x512512ULL);
        t.begin_step_at(1000u);
        t.begin_plan(513u);
        CHECK(t.add_stream(7u, 512u, 513u, false, DraftSource::DSpine2, 1u));
        const uint32_t depth = 500u;
        for (uint32_t i = 0; i < depth; ++i) out[i] = drafts[i];
        out[depth] = 888888u;
        VerifierDecision rej;
        rej.valid = true;
        rej.rejected = true;
        rej.accepted = depth;
        auto o = observe(drafts, 512u, out, depth + 1u, 513u, UINT32_MAX, 0u, &rej);
        CHECK(t.complete_stream(7u, o, true, 1u));
        std::string line = capture_finalize(t, 1u, 0, 2000u);
        check_line_basics(line);
        CHECK(line.size() < kMaxRecordBytes);
        CHECK(line.find("\"S\":1") != std::string::npos);
        CHECK(line.find("\"proposed\":512") != std::string::npos);
        CHECK(line.find("\"reached\":501") != std::string::npos);
        CHECK(line.find("\"accepted\":500") != std::string::npos);
        CHECK(line.find("\"committed\":501") != std::string::npos);
        CHECK(line.find("\"pos_overflow\":{\"proposed\":496,\"reached\":485,\"accepted\":484}") !=
              std::string::npos);
        CHECK(line.find("\"rejection_depth_overflow\":1") != std::string::npos);
        const auto &tot = t.total_stats();
        uint64_t sp = 0, sr = 0, sa = 0, sh = 0;
        for (uint32_t i = 0; i < kMaxK; ++i) {
            sp += tot.proposed_by_pos[i];
            sr += tot.reached_by_pos[i];
            sa += tot.accepted_by_pos[i];
            sh += tot.rejection_depth_hist[i];
        }
        CHECK(sp + tot.pos_overflow_proposed == tot.proposed);
        CHECK(sr + tot.pos_overflow_reached == tot.reached);
        CHECK(sa + tot.pos_overflow_accepted == tot.accepted);
        CHECK(sh + tot.rejection_depth_overflow == tot.rejected);
    }
}

void test_realistic_s8_32_k512_rows() {
    SpecTelemetry t;
    t.configure(true, 0x627e6574ULL);
    struct Row { uint32_t s; uint32_t k; };
    std::vector<Row> rows{{1u, 512u}, {2u, 256u}, {4u, 128u}};
    for (uint32_t s = 8u; s <= 32u; ++s) {
        const uint32_t k = std::min<uint32_t>(512u, 576u / s - 1u);
        rows.push_back({s, k});
    }
    uint32_t drafts[512], emitted[514];
    for (uint32_t i = 0; i < 512u; ++i) drafts[i] = 2000u + i * 5u;
    uint64_t exp_streams = 0, exp_proposed = 0, exp_reached = 0, exp_accepted = 0;
    uint64_t exp_committed = 0, exp_verify = 0, exp_all = 0, exp_rej = 0;
    uint64_t exp_trunc = 0;
    uint64_t start_ns = 1'000'000u;
    uint32_t engine_steps = 0;
    for (size_t r = 0; r < rows.size(); ++r) {
        const uint32_t S = rows[r].s;
        const uint32_t K = rows[r].k;
        const uint32_t plan_rows = S * (K + 1u);
        CHECK(plan_rows <= 576u && K <= 512u);
        t.begin_step_at(start_ns);
        t.begin_plan(plan_rows);
        for (uint32_t i = 0; i < S; ++i) {
            const uint64_t gen = 1u + (i % 4u);
            CHECK(t.add_stream(i, K, K + 1u, (i % 2u) == 0u,
                               (i % 2u) ? DraftSource::DSpine2 : DraftSource::Suffix, gen));
            VerifyObservation o;
            switch (i % 4u) {
            case 0u:
                for (uint32_t d = 0; d < K; ++d) emitted[d] = drafts[d];
                emitted[K] = 999999u;
                o = observe(drafts, K, emitted, K + 1u, K + 1u);
                break;
            case 1u: {
                const uint32_t depth = K - 1u;
                for (uint32_t d = 0; d < depth; ++d) emitted[d] = drafts[d];
                emitted[depth] = 888888u;
                o = observe(drafts, K, emitted, depth + 1u, K + 1u);
                break;
            }
            case 2u: {
                const uint32_t p = (K - 1u) > 7u ? 7u + (i % 5u) : 0u;
                for (uint32_t d = 0; d <= p; ++d) emitted[d] = drafts[d];
                o = observe(drafts, K, emitted, p + 1u, K + 1u, UINT32_MAX, drafts[p]);
                break;
            }
            default: {
                const uint32_t rem = K > 1u ? K / 2u : 1u;
                for (uint32_t d = 0; d < rem; ++d) emitted[d] = drafts[d];
                o = observe(drafts, K, emitted, rem, K + 1u, rem, 0u);
                break;
            }
            }
            CHECK(t.complete_stream(i, o, (i % 4u) == 1u, gen));
            exp_streams += 1u;
            exp_proposed += K;
            exp_reached += o.reached;
            exp_accepted += o.accepted;
            exp_committed += o.committed;
            exp_verify += K + 1u;
            if (o.outcome == StreamOutcome::AllAccepted) ++exp_all;
            else if (o.outcome == StreamOutcome::Rejected) ++exp_rej;
            else if (o.outcome == StreamOutcome::Truncated) ++exp_trunc;
        }
        t.add_phase_ns(Phase::Draft, 100'000u);
        t.add_phase_ns(Phase::Proposal, 50'000u);
        t.add_phase_ns(Phase::Verify, 500'000u);
        t.add_phase_ns(Phase::Rollback, 20'000u);
        ++engine_steps;
        const uint64_t end_ns = start_ns + 1'000'000u;
        if (r == 0u || r + 1u == rows.size()) {
            const std::string line = capture_finalize(t, engine_steps, 0, end_ns);
            check_line_basics(line);
            CHECK(line.size() < kMaxRecordBytes);
            const std::string sfield = "\"S\":" + std::to_string(S);
            CHECK(line.find(sfield) != std::string::npos);
            const std::string pfield = "\"plan_rows\":" + std::to_string(plan_rows);
            CHECK(line.find(pfield) != std::string::npos);
            if (r == 0u) {
                CHECK(line.find("\"proposed\":512") != std::string::npos);
                CHECK(line.find("\"pos_overflow\":{\"proposed\":496") != std::string::npos);
            }
        } else {
            CHECK(t.finalize_step(nullptr, engine_steps, 0, end_ns));
        }
        start_ns += 1'000'000u;
    }
    const auto &tot = t.total_stats();
    CHECK(tot.steps == engine_steps && tot.decode_steps == engine_steps);
    CHECK(tot.decode_streams == exp_streams);
    CHECK(tot.proposed == exp_proposed && tot.reached == exp_reached);
    CHECK(tot.accepted == exp_accepted && tot.committed == exp_committed);
    CHECK(tot.verify_rows == exp_verify);
    CHECK(tot.all_accepted == exp_all && tot.rejected == exp_rej && tot.truncated == exp_trunc);
    uint64_t sp = 0, sr = 0, sa = 0, sh = 0;
    for (uint32_t i = 0; i < kMaxK; ++i) {
        sp += tot.proposed_by_pos[i];
        sr += tot.reached_by_pos[i];
        sa += tot.accepted_by_pos[i];
        sh += tot.rejection_depth_hist[i];
    }
    CHECK(sp + tot.pos_overflow_proposed == tot.proposed);
    CHECK(sr + tot.pos_overflow_reached == tot.reached);
    CHECK(sa + tot.pos_overflow_accepted == tot.accepted);
    CHECK(sh + tot.rejection_depth_overflow == tot.rejected);
    CHECK(t.by_s(8).decode_streams == 8u && t.by_s(32).decode_streams == 32u);
    CHECK(t.by_s(16).decode_streams == 16u && t.by_s(24).decode_streams == 24u);
    bool drain_emit = false;
    const std::string agg = capture_drain(t, engine_steps, true, drain_emit);
    CHECK(drain_emit);
    const std::vector<std::string> lines = split_lines(agg);
    CHECK(lines.size() == 1u + 92u + 1u);
    check_line_basics(lines.front());
    check_line_basics(lines.back());
    CHECK(lines.front().find("\"event\":\"drain\"") != std::string::npos);
    CHECK(lines.front().find("\"aggregate_id\":1") != std::string::npos);
    CHECK(lines.front().find("\"aggregate_overflow\":1") != std::string::npos);
    CHECK(lines.front().find("\"detail_chunks\":92") != std::string::npos);
    CHECK(lines.front().find("\"detail_dropped\":null") != std::string::npos);
    CHECK(lines.front().find("\"plan_rows\"") == std::string::npos);
    CHECK(lines.front().size() <= 4096u);
    bool saw_s32 = false;
    for (size_t i = 0; i < lines.size(); ++i) {
        check_line_basics(lines[i]);
        CHECK(lines[i].size() <= 4096u);
        if (lines[i].find("\"kind\":\"by_S\",\"key\":\"32\",\"value\":{\"steps\":1,"
                          "\"decode_streams\":32") != std::string::npos)
            saw_s32 = true;
    }
    CHECK(saw_s32);
    CHECK(lines.back().find("\"event\":\"aggregate_end\"") != std::string::npos);
    CHECK(lines.back().find("\"detail_chunks\":92") != std::string::npos);
    CHECK(lines.back().find("\"detail_sent\":92") != std::string::npos);
    CHECK(lines.back().find("\"detail_dropped\":0") != std::string::npos);
    CHECK(lines.back().find("\"summary_written\":true") != std::string::npos);
}

void test_concurrent_diagnostics_safe_read() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0x636f6e63ULL));
    int p[2];
    CHECK(make_seqpacket(p, 4096));
    CHECK(t.start_output_fd(p[1]));
    std::atomic<bool> stop{false};
    std::atomic<bool> reader_started{false};
    std::atomic<uint64_t> ok_reads{0};
    std::atomic<uint64_t> retry_reads{0};
    std::atomic<bool> bad{false};
    std::thread reader([&] {
        DiagnosticSnapshot prev;
        bool have_prev = false;
        reader_started.store(true, std::memory_order_release);
        while (!stop.load(std::memory_order_acquire)) {
            DiagnosticSnapshot s;
            if (!t.diagnostics(s)) {
                ++retry_reads;
                continue;
            }
            ++ok_reads;
            if (!s.loss_consistent()) bad.store(true);
            if (s.accepted > s.reached || s.reached > s.proposed) bad.store(true);
            if (s.detail_attempted != s.detail_written + s.detail_dropped) bad.store(true);
            if (s.write_failures && !s.failed) bad.store(true);
            if (have_prev) {
                if (s.version < prev.version) bad.store(true);
                if (s.records_attempted < prev.records_attempted) bad.store(true);
                if (s.records_written < prev.records_written) bad.store(true);
                if (s.dropped_records() < prev.dropped_records()) bad.store(true);
                if (prev.failed && !s.failed) bad.store(true);
            }
            prev = s;
            have_prev = true;
        }
    });
    while (!reader_started.load(std::memory_order_acquire)) std::this_thread::yield();
    for (uint32_t i = 1u; i <= 500u; ++i) {
        emit_plain_step(t, i);
        if ((i % 8u) == 0u) std::this_thread::yield();
    }
    stop.store(true, std::memory_order_release);
    reader.join();
    CHECK(ok_reads.load() > 0u);
    CHECK(!bad.load());
    (void)retry_reads.load();
    t.stop_output();
    DiagnosticSnapshot ds;
    CHECK(t.final_diagnostics(ds));
    CHECK(ds.final && !ds.active && ds.configured && ds.exclusive_owner);
    CHECK(ds.steps == 500u && ds.loss_consistent());
    CHECK(ds.records_attempted == 500u);
    CHECK(ds.records_written + ds.dropped_records() == 500u);
    CHECK(ds.frames_dropped > 0u);
    const std::string out = drain_now(p[0]);
    ::close(p[0]);
    CHECK(!out.empty());
}

void test_failed_stream_planned_work_is_kept_and_actuals_unknown() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf0801ULL));
    t.begin_step_at(1000u);
    t.begin_plan(4u);
    CHECK(t.add_stream(4u, 3u, 4u, false, DraftSource::DSpine2, 7u));
    t.add_phase_ns(Phase::Draft, 100'000u);
    const std::string line = capture_finalize(t, 1u, -7, 5000u);
    check_line_basics(line);

    // Executed counters must not claim the failed stream did anything.
    CHECK(t.total_stats().proposed == 0u && t.total_stats().verify_rows == 0u);
    CHECK(t.total_stats().reached == 0u && t.total_stats().accepted == 0u);
    CHECK(t.total_stats().committed == 0u && t.total_stats().wasted_verify_rows == 0u);
    CHECK(t.total_stats().failed_streams == 1u && t.total_stats().failed_steps == 1u);

    // Planned work must not vanish.
    CHECK(line.find("\"unverified\":{\"failed\":1,\"failed_proposed\":3,\"failed_rows\":4,"
                    "\"cancelled\":0,\"cancelled_proposed\":0,\"cancelled_rows\":0,"
                    "\"cancelled_unknown\":0,\"partial\":0,\"partial_unreached\":0}") !=
          std::string::npos);
    // Unknown actuals are reported as unknown, never as zero.
    CHECK(line.find("\"K\":3,\"M\":4,\"outcome\":\"failed\",\"planned_proposed\":3,"
                    "\"planned_verify_rows\":4,\"reached\":null,\"accepted\":null,"
                    "\"committed\":null,\"verified_rows\":null,\"stop\":\"unknown\"") !=
          std::string::npos);

    // The aggregate repeats the census and keeps the executed counters honest.
    const std::string agg = capture_aggregate(t, 1u, EmitReason::Periodic);
    check_line_basics(agg);
    CHECK(agg.find("\"failed\":1,\"failed_proposed\":3,\"failed_rows\":4") !=
          std::string::npos);
    CHECK(agg.find("\"proposed\":0,\"reached\":0") != std::string::npos);
    // The per-slot table keeps the same planned work.
    CHECK(agg.find("\"failed_streams\":1,\"unverified_streams\":1,"
                   "\"unverified_proposed\":3,\"unverified_rows\":4") != std::string::npos);

#if defined(HM_SPEC_TELEMETRY_UNVERIFIED_CENSUS)
    const UnverifiedCensus &u = t.unverified_census();
    CHECK(u.failed_streams == 1u && u.failed_planned_proposed == 3u &&
          u.failed_planned_verify_rows == 4u);
    const SlotUnverified &su = t.slot_unverified_stats(4u);
    CHECK(su.streams == 1u && su.planned_proposed == 3u && su.planned_verify_rows == 4u);
    const SlotUnverified &gu = t.gen_unverified_stats(0u);
    CHECK(gu.streams == 1u && gu.planned_proposed == 3u && gu.planned_verify_rows == 4u);
    DiagnosticSnapshot ds;
    CHECK(t.diagnostics(ds));
    CHECK(ds.unverified_failed_streams == 1u && ds.unverified_failed_planned_proposed == 3u &&
          ds.unverified_failed_planned_verify_rows == 4u);
#endif
}

void test_invalid_and_clamp_census_is_exported() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf0802ULL));
    t.begin_step_at(1000u);
    t.begin_plan(3u);
    // Refused: slot out of range. Its planned work must not disappear with it.
    CHECK(!t.add_stream(kMaxSlots, 2u, 3u, true, DraftSource::DSpine2, 1u));
    // Refused completion: no planned record behind the observation.
    const VerifyObservation orphan{1u, 1u, 2u, 2u, 0u, StreamOutcome::AllAccepted,
                                   StopReason::None};
    CHECK(!t.complete_stream(200u, orphan, false, 1u));
    // A real stream whose observation violates the invariants.
    CHECK(t.add_stream(9u, 2u, 3u, true, DraftSource::DSpine2, 1u));
    const VerifyObservation bad{4u, 7u, 9u, 3u, 0u, StreamOutcome::Rejected, StopReason::None};
    CHECK(t.complete_stream(9u, bad, true, 1u));
    const std::string line = capture_finalize(t, 1u, 0, 2000u);
    check_line_basics(line);
    CHECK(t.invalid_streams() == 1u);
    CHECK(t.invariant_clamps() >= 3u);
    CHECK(line.find("\"invalid\":{\"slot\":1,\"slot_proposed\":2,\"slot_rows\":3,"
                    "\"capacity\":0,\"capacity_proposed\":0,\"capacity_rows\":0,"
                    "\"capacity_cancels\":0,\"unmatched\":1,\"clamps\":") !=
          std::string::npos);
    const std::string agg = capture_aggregate(t, 1u, EmitReason::Periodic);
    check_line_basics(agg);
    CHECK(agg.find("\"invalid\":{\"slot\":1,\"slot_proposed\":2,\"slot_rows\":3") !=
          std::string::npos);
#if defined(HM_SPEC_TELEMETRY_UNVERIFIED_CENSUS)
    const InvalidCensus &c = t.invalid_census();
    CHECK(c.slot_streams == 1u && c.slot_planned_proposed == 2u &&
          c.slot_planned_verify_rows == 3u);
    CHECK(c.unmatched_completions == 1u && c.clamps == t.invariant_clamps());
#endif
}

void test_partial_cancellation_and_unknown_are_distinguished() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf0803ULL));
    t.begin_step_at(1000u);
    t.begin_plan(3u);
    // Completed but truncated: actuals known, planned remainder never ran.
    const uint32_t drafts[4] = {11u, 12u, 13u, 14u};
    const uint32_t emitted[2] = {11u, 12u};
    CHECK(t.add_stream(1u, 4u, 5u, true, DraftSource::DSpine2, 1u));
    const VerifyObservation trunc = observe(drafts, 4u, emitted, 2u, 5u);
    CHECK(trunc.outcome == StreamOutcome::Truncated);
    CHECK(t.complete_stream(1u, trunc, false, 1u));
    // Cancelled without supplied planned work: unknown.
    t.note_cancel(2, 1u);
    // Planned and never completed: unknown actuals.
    CHECK(t.add_stream(3u, 5u, 6u, false, DraftSource::DSpine2, 1u));
    const std::string line = capture_finalize(t, 1u, 0, 2000u);
    check_line_basics(line);
    CHECK(line.find("\"unverified\":{\"failed\":1,\"failed_proposed\":5,\"failed_rows\":6,"
                    "\"cancelled\":1,\"cancelled_proposed\":0,\"cancelled_rows\":0,"
                    "\"cancelled_unknown\":1,\"partial\":1,\"partial_unreached\":2}") !=
          std::string::npos);
    CHECK(line.find("\"outcome\":\"cancelled\",\"planned_proposed\":null,"
                    "\"planned_verify_rows\":null,\"reached\":null,\"accepted\":null,"
                    "\"committed\":null,\"verified_rows\":null,\"stop\":\"unknown\"") !=
          std::string::npos);
    // The three kinds never share a counter.
    CHECK(t.total_stats().failed_streams == 1u && t.total_stats().cancelled == 1u &&
          t.total_stats().truncated == 1u);
    CHECK(t.total_stats().proposed == 4u && t.total_stats().reached == 2u &&
          t.total_stats().committed == 2u);
}

void test_split_aggregate_missing_end_is_disclosed() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf0804ULL));
    for (uint32_t i = 0; i < kMaxSlotGens + 1u; ++i) {
        t.begin_step_at(1000u + i * 1000u);
        t.begin_plan(1u);
        CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, i + 1u));
        CHECK(t.complete_plain(0u, 1u, false, i + 1u));
        CHECK(t.finalize_step(nullptr, i + 1u, 0, 1500u + i * 1000u));
    }
    int p[2];
    CHECK(make_seqpacket(p, 4096));
    CHECK(t.start_output_fd(p[1]));
    (void)t.maybe_emit_periodic_queued(128u);
    (void)drain_now(p[0]);
    t.begin_step_at(9'000'000u);
    t.begin_plan(1u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
    CHECK(t.complete_plain(0u, 1u, false, 1u));
    CHECK(t.finalize_step_queued(kMaxSlotGens + 1u, 0, 9'500'000u));
    const std::string next = drain_now(p[0]);
    const std::vector<std::string> lines = split_lines(next);
    CHECK(!lines.empty());
    check_line_basics(lines.back());
    // The terminator never reached the sink; the next record must say so.
    CHECK(lines.back().find("\"split\":{") != std::string::npos);
    CHECK(lines.back().find("\"end_missing\":1") != std::string::npos);
    CHECK(lines.back().find("\"end_written\":0") != std::string::npos);
    t.stop_output();
    ::close(p[0]);
}

void test_terminal_state_survives_rejected_restart_and_repeated_stop() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf0805ULL));
    int good[2];
    CHECK(make_seqpacket(good));
    CHECK(t.start_output_fd(good[1]));
    static const char frame[] = "{\"schema\":\"host.serialize.v1\",\"i\":1}\n";
    CHECK(t.emit_raw_frame(frame, sizeof(frame) - 1u));
    t.stop_output();
    DiagnosticSnapshot first;
    CHECK(t.final_diagnostics(first));
    CHECK(first.final && first.records_written == 1u);

    // Repeated shutdown must not publish a second terminal snapshot.
    t.stop_output();
    DiagnosticSnapshot again;
    CHECK(t.final_diagnostics(again));
    CHECK(again.final && again.records_written == first.records_written &&
          again.records_attempted == first.records_attempted);

    // A rejected descriptor must not un-finalize the published terminal state.
    int bad[2];
    CHECK(::socketpair(AF_UNIX, SOCK_SEQPACKET, 0, bad) == 0);
    CHECK(!t.start_output_fd(bad[1]));
    DiagnosticSnapshot after_reject;
    CHECK(t.final_diagnostics(after_reject));
    CHECK(after_reject.final);
    CHECK(after_reject.records_written == first.records_written);
    CHECK(::close(bad[0]) == 0 && ::close(bad[1]) == 0);

    // A descriptor that really becomes the sink reopens the terminal state.
    int second[2];
    CHECK(make_seqpacket(second));
    CHECK(t.start_output_fd(second[1]));
    DiagnosticSnapshot reopened;
    CHECK(t.diagnostics(reopened));
    CHECK(!reopened.final);
    t.stop_output();
    ::close(second[0]);
    ::close(good[0]);
}

#if defined(HM_SPEC_TELEMETRY_UNVERIFIED_CENSUS)
void test_cancellation_with_supplied_planned_work() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf0806ULL));
    t.begin_step_at(1000u);
    t.begin_plan(2u);
    t.note_cancel_planned(5, 1u, 6u, 7u);
    CHECK(t.add_stream(1u, 0u, 1u, true, DraftSource::None, 1u));
    CHECK(t.complete_plain(1u, 1u, false, 1u));
    const std::string line = capture_finalize(t, 1u, 0, 2000u);
    check_line_basics(line);
    CHECK(line.find("\"cancelled\":1,\"cancelled_proposed\":6,\"cancelled_rows\":7,"
                    "\"cancelled_unknown\":0") != std::string::npos);
    CHECK(line.find("\"outcome\":\"cancelled\",\"planned_proposed\":6,"
                    "\"planned_verify_rows\":7,\"reached\":null,\"accepted\":null,"
                    "\"committed\":null,\"verified_rows\":null,\"stop\":\"unknown\"") !=
          std::string::npos);
    // Supplied planned work never becomes executed work.
    CHECK(t.total_stats().proposed == 0u && t.total_stats().verify_rows == 1u);
    const SlotUnverified &su = t.slot_unverified_stats(5u);
    CHECK(su.planned_proposed == 6u && su.planned_verify_rows == 7u);
}

void test_post_terminal_activity_is_disclosed() {
    SpecTelemetry t;
    CHECK(t.configure(true, 0xf0807ULL));
    int p[2];
    CHECK(make_seqpacket(p));
    CHECK(t.start_output_fd(p[1]));
    t.stop_output();
    DiagnosticSnapshot s0;
    CHECK(t.final_diagnostics(s0) && s0.final && s0.post_final_publishes == 0u);
    t.begin_step_at(1000u);
    t.begin_plan(1u);
    CHECK(t.add_stream(0u, 0u, 1u, true, DraftSource::None, 1u));
    CHECK(t.complete_plain(0u, 1u, false, 1u));
    (void)t.finalize_step_queued(1u, 0, 2000u);
    DiagnosticSnapshot s1;
    CHECK(t.diagnostics(s1));
    CHECK(s1.final && s1.post_final_publishes == 1u);
    t.stop_output(); // repeated shutdown stays a no-op
    DiagnosticSnapshot s2;
    CHECK(t.diagnostics(s2) && s2.post_final_publishes == 1u);
    ::close(p[0]);
}

void test_disabled_path_keeps_census_zero_and_allocation_free() {
    SpecTelemetry t;
    CHECK(t.configure(false, 0u));
    const uint64_t a0 = g_allocs.load();
    t.note_cancel_planned(1, 1u, 2u, 3u);
    CHECK(!t.invalid_census().any() && !t.unverified_census().any() && !t.split_census().any());
    CHECK(t.post_final_publishes() == 0u);
    CHECK(g_allocs.load() == a0);
}
#endif

} // namespace

int main(int argc, char **argv) {
    g_dump_json = false;
    bool bench = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--dump-json") == 0) g_dump_json = true;
        if (std::strcmp(argv[i], "--bench") == 0) bench = true;
    }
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
    test_large_aggregate_split_bounded_frames();
    test_bounded_serialized_output_and_drops();
    test_output_config_fd_errors_and_shutdown();
    test_disabled_clock_allocation_and_repeated_enabled_no_alloc();
    test_repeated_output_lifecycle();
    test_non_emitting_plain_decode();
    test_exhaustive_k0_512_semantics();
    test_realistic_s8_32_k512_rows();
    test_concurrent_diagnostics_safe_read();
    test_failed_stream_planned_work_is_kept_and_actuals_unknown();
    test_invalid_and_clamp_census_is_exported();
    test_partial_cancellation_and_unknown_are_distinguished();
    test_split_aggregate_missing_end_is_disclosed();
    test_terminal_state_survives_rejected_restart_and_repeated_stop();
#if defined(HM_SPEC_TELEMETRY_UNVERIFIED_CENSUS)
    test_cancellation_with_supplied_planned_work();
    test_post_terminal_activity_is_disclosed();
    test_disabled_path_keeps_census_zero_and_allocation_free();
#endif
    if (bench) run_bench();
    if (g_dump_json) {
        for (const auto &line : g_dump_lines) std::fwrite(line.data(), 1, line.size(), stdout);
    }
    std::fprintf(stderr, "checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
