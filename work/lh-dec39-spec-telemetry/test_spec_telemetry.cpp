#include "spec_telemetry.hpp"

#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <vector>

namespace {

using namespace hmrt::spec_telem;

int g_checks = 0;
int g_failures = 0;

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

std::string capture_json(const SpecTelemetry &t, uint64_t engine_steps, EmitReason reason) {
    FILE *fp = std::tmpfile();
    CHECK(fp != nullptr);
    if (!fp) return {};
    t.emit_json(fp, engine_steps, reason);
    if (std::fseek(fp, 0, SEEK_END) != 0) {
        std::fclose(fp);
        return {};
    }
    const long sz = std::ftell(fp);
    CHECK(sz > 0);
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

void test_constants_and_cadence() {
    CHECK(kMaxK == 16u);
    CHECK(kMaxSlots == 256u);
    CHECK(kBucketCount == 5u);
    CHECK(kEmitEverySteps == 128u);
    CHECK(!should_emit_periodic(0u));
    CHECK(!should_emit_periodic(1u));
    CHECK(!should_emit_periodic(127u));
    CHECK(should_emit_periodic(128u));
    CHECK(!should_emit_periodic(129u));
    CHECK(should_emit_periodic(256u));
}

void test_parse_flag() {
    bool out = true;
    CHECK(parse_flag(nullptr, out) && !out);
    out = false;
    CHECK(parse_flag("1", out) && out);
    CHECK(parse_flag("0", out) && !out);

    const char *bad_values[] = {
        "", "2", "-1", "01", "10", "+1", " 1", "1 ", "0 ", "true", "false", "yes", "on", "0x1", "1\n"
    };
    for (const char *bad : bad_values) {
        out = false;
        CHECK(!parse_flag(bad, out) && !out);
        out = true;
        CHECK(!parse_flag(bad, out) && out);
    }
}

void test_disabled_zero_op_and_empty() {
    SpecTelemetry t;
    CHECK(t.total.decode_steps == 0u);
    CHECK_NEAR(t.total.cond_survival_at(0u), 0.0, 1e-12);
    CHECK_NEAR(t.total.accept_rate_at(0u), 0.0, 1e-12);
    CHECK_NEAR(t.total.expert_union_per_committed_tok(), 0.0, 1e-12);
    CHECK_NEAR(t.total.effective_committed_tok_per_ms(), 0.0, 1e-12);
    CHECK_NEAR(t.total.avg_verify_batch_width_M(), 0.0, 1e-12);
    CHECK_NEAR(t.total.avg_active_S(), 0.0, 1e-12);

    // Pure prefill step (0 decode streams) must not pollute decode/spec telemetry.
    t.scratch.begin(128u);
    t.scratch.draft_ns = 1000u;
    t.scratch.verify_ns = 5000u;
    t.scratch.rollback_ns = 200u;
    t.scratch.step_ns = 7000u;
    t.commit_step();
    CHECK(t.total.decode_steps == 0u);
    CHECK(t.total.decode_streams == 0u);
    CHECK(t.total.verify_batch_width_M_sum == 0u);

    // nullptr FILE must be a safe no-op.
    t.emit_json(nullptr, 128u, EmitReason::Periodic);

    // Empty teardown JSON must still be valid single-line JSON with zero rates.
    const std::string line = capture_json(t, 0u, EmitReason::Teardown);
    CHECK(line.rfind("[halomesh-spec-telem] {", 0) == 0);
    CHECK(!line.empty() && line.back() == '\n');
    CHECK(line.find("\"reason\":\"teardown\"") != std::string::npos);
    CHECK(line.find("\"decode_steps\":0") != std::string::npos);
    CHECK(line.find("nan") == std::string::npos && line.find("inf") == std::string::npos);
}

void test_classify_exact_prefix_match() {
    {
        const uint32_t d[4] = {10, 11, 12, 13};
        const uint32_t e1[1] = {99};
        auto o1 = classify_exact_prefix_match(e1, 1, d, 4);
        CHECK(o1.accepted == 0u && o1.rejected);

        const uint32_t e2[3] = {10, 11, 77};
        auto o2 = classify_exact_prefix_match(e2, 3, d, 4);
        CHECK(o2.accepted == 2u && o2.rejected);

        const uint32_t e3[5] = {10, 11, 12, 13, 42};
        auto o3 = classify_exact_prefix_match(e3, 5, d, 4);
        CHECK(o3.accepted == 4u && !o3.rejected);

        // EOS matched at draft index 2 stops early without rejection.
        const uint32_t e4[3] = {10, 11, 12};
        auto o4 = classify_exact_prefix_match(e4, 3, d, 4);
        CHECK(o4.accepted == 3u && !o4.rejected);

        // max_tokens remaining == 2 stops after two accepted drafts.
        const uint32_t e5[2] = {10, 11};
        auto o5 = classify_exact_prefix_match(e5, 2, d, 4);
        CHECK(o5.accepted == 2u && !o5.rejected);

        auto o6 = classify_exact_prefix_match(e3, 1, d, 0);
        CHECK(o6.accepted == 0u && !o6.rejected);
        auto o7 = classify_exact_prefix_match(nullptr, 0, d, 4);
        CHECK(o7.accepted == 0u && !o7.rejected);
        auto o8 = classify_exact_prefix_match(e3, 5, nullptr, 4);
        CHECK(o8.accepted == 0u && !o8.rejected);
    }
}

void test_single_stream_all_14_metrics() {
    SpecTelemetry t;

    // Step 1: S=1, slot=3, M=5, proposed=4, accepted=2, committed=3, rejected at 2.
    t.scratch.begin(5u);
    t.scratch.add_stream({3u, 4u, 2u, 3u, true});
    t.scratch.draft_ns = 1'000'000u;
    t.scratch.verify_ns = 4'000'000u;
    t.scratch.rollback_ns = 500'000u;
    t.scratch.step_ns = 6'000'000u;
    t.commit_step();

    // Step 2: S=1, slot=3, M=5, proposed=4, accepted=4, committed=5, full accept.
    t.scratch.begin(5u);
    t.scratch.add_stream({3u, 4u, 4u, 5u, false});
    t.scratch.draft_ns = 1'000'000u;
    t.scratch.verify_ns = 3'000'000u;
    t.scratch.rollback_ns = 250'000u;
    t.scratch.step_ns = 5'000'000u;
    t.commit_step();

    // Step 3: mixed with 3 prefill rows (M=8, S=1), slot=3, proposed=4, accepted=0, rejected at 0.
    t.scratch.begin(8u);
    t.scratch.add_stream({3u, 4u, 0u, 1u, true});
    t.scratch.draft_ns = 2'000'000u;
    t.scratch.verify_ns = 5'000'000u;
    t.scratch.rollback_ns = 250'000u;
    t.scratch.step_ns = 9'000'000u;
    t.commit_step();

    const auto &tot = t.total;
    CHECK(tot.decode_steps == 3u);
    CHECK(tot.decode_streams == 3u);
    CHECK(tot.spec_streams == 3u);
    CHECK(tot.early_stop_streams == 0u);
    CHECK(tot.proposed_tokens == 12u);
    CHECK(tot.accepted_spec_tokens == 6u);
    CHECK(tot.committed_tokens == 9u);
    CHECK(tot.wasted_verify_rows == 6u);
    CHECK(tot.verify_batch_width_M_sum == 18u);
    CHECK_NEAR(tot.avg_verify_batch_width_M(), 6.0, 1e-12);
    CHECK(tot.last_verify_M == 8u);
    CHECK(tot.active_streams_S_sum == 3u);
    CHECK_NEAR(tot.avg_active_S(), 1.0, 1e-12);
    CHECK(tot.last_active_S == 1u);
    CHECK_NEAR(tot.expert_union_per_committed_tok(), 2.0, 1e-12);
    CHECK_NEAR(ns_to_ms(tot.draft_ns), 4.0, 1e-12);
    CHECK_NEAR(ns_to_ms(tot.verify_ns), 12.0, 1e-12);
    CHECK_NEAR(ns_to_ms(tot.rollback_ns), 1.0, 1e-12);
    CHECK_NEAR(ns_to_ms(tot.step_ns), 20.0, 1e-12);
    CHECK_NEAR(tot.effective_committed_tok_per_ms(), 0.45, 1e-12);

    // Per-position proposal, reached, accept, and conditional survival.
    for (size_t j = 0; j < 4u; ++j) CHECK(tot.proposed_by_pos[j] == 3u);
    for (size_t j = 4u; j < kMaxK; ++j) CHECK(tot.proposed_by_pos[j] == 0u);
    CHECK(tot.reached_by_pos[0] == 3u && tot.accepted_by_pos[0] == 2u);
    CHECK(tot.reached_by_pos[1] == 2u && tot.accepted_by_pos[1] == 2u);
    CHECK(tot.reached_by_pos[2] == 2u && tot.accepted_by_pos[2] == 1u);
    CHECK(tot.reached_by_pos[3] == 1u && tot.accepted_by_pos[3] == 1u);
    CHECK_NEAR(tot.cond_survival_at(0u), 2.0 / 3.0, 1e-12);
    CHECK_NEAR(tot.cond_survival_at(1u), 1.0, 1e-12);
    CHECK_NEAR(tot.accept_rate_at(1u), 2.0 / 3.0, 1e-12);
    CHECK_NEAR(tot.cond_survival_at(2u), 0.5, 1e-12);
    CHECK_NEAR(tot.cond_survival_at(3u), 1.0, 1e-12);
    CHECK_NEAR(tot.cond_survival_at(4u), 0.0, 1e-12);

    // Rejection depth histogram.
    CHECK(tot.rejection_depth_hist[0] == 1u);
    CHECK(tot.rejection_depth_hist[1] == 0u);
    CHECK(tot.rejection_depth_hist[2] == 1u);
    for (size_t j = 3u; j < kMaxK; ++j) CHECK(tot.rejection_depth_hist[j] == 0u);
    CHECK(tot.rejection_depth_hist[kMaxK] == 1u);

    // Per-bucket isolation.
    CHECK(t.buckets[0].decode_steps == 3u);
    CHECK(t.buckets[0].committed_tokens == 9u);
    for (size_t b = 1u; b < kBucketCount; ++b) CHECK(t.buckets[b].decode_steps == 0u);

    // Per-slot isolation.
    const auto &sl = t.slots[3];
    CHECK(sl.steps == 3u && sl.spec_streams == 3u);
    CHECK(sl.proposed_tokens == 12u && sl.accepted_spec_tokens == 6u);
    CHECK(sl.committed_tokens == 9u && sl.wasted_verify_rows == 6u);
    CHECK(sl.step_ns == 20'000'000u && sl.last_bucket == 0u);
    CHECK_NEAR(sl.effective_committed_tok_per_ms(), 0.45, 1e-12);
    CHECK(t.slots[0].steps == 0u);
}

void test_early_stop_variable_k_and_plain_decode() {
    SpecTelemetry t;

    // Early stop (e.g. EOS matched on draft 1, draft 2 & 3 never reached).
    t.scratch.begin(5u);
    t.scratch.add_stream({0u, 4u, 2u, 2u, false});
    t.scratch.step_ns = 2'000'000u;
    t.commit_step();

    CHECK(t.total.spec_streams == 1u);
    CHECK(t.total.early_stop_streams == 1u);
    CHECK(t.total.wasted_verify_rows == 2u);
    CHECK(t.total.proposed_by_pos[0] == 1u && t.total.proposed_by_pos[3] == 1u);
    CHECK(t.total.reached_by_pos[0] == 1u && t.total.reached_by_pos[1] == 1u);
    CHECK(t.total.reached_by_pos[2] == 0u && t.total.reached_by_pos[3] == 0u);
    CHECK(t.total.accepted_by_pos[0] == 1u && t.total.accepted_by_pos[1] == 1u);
    for (size_t j = 0u; j <= kMaxK; ++j) CHECK(t.total.rejection_depth_hist[j] == 0u);

    // Variable K=2 full accept lands in rejection_depth_hist[kMaxK], not [2].
    t.scratch.begin(3u);
    t.scratch.add_stream({0u, 2u, 2u, 3u, false});
    t.scratch.step_ns = 1'000'000u;
    t.commit_step();
    CHECK(t.total.rejection_depth_hist[2] == 0u);
    CHECK(t.total.rejection_depth_hist[kMaxK] == 1u);

    // Plain decode (proposed=0, committed=1, M=1).
    t.scratch.begin(1u);
    t.scratch.add_stream({1u, 0u, 0u, 1u, false});
    t.scratch.step_ns = 1'000'000u;
    t.commit_step();
    CHECK(t.total.decode_steps == 3u);
    CHECK(t.total.decode_streams == 3u);
    CHECK(t.total.spec_streams == 2u);
    CHECK(t.total.committed_tokens == 6u);
    CHECK(t.total.wasted_verify_rows == 2u);
    CHECK(t.slots[1].steps == 1u && t.slots[1].spec_streams == 0u);
    CHECK(t.slots[1].committed_tokens == 1u);
}

void test_concurrency_buckets_and_per_slot_rates() {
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
    auto push_batch = [&](uint32_t s_count, uint64_t step_ns, uint32_t base_slot) {
        t.scratch.begin(s_count * 5u);
        for (uint32_t i = 0; i < s_count; ++i) {
            t.scratch.add_stream({base_slot + i, 4u, i % 5u, (i % 5u) + 1u, (i % 5u) < 4u});
        }
        t.scratch.draft_ns = step_ns / 5u;
        t.scratch.verify_ns = (step_ns * 3u) / 5u;
        t.scratch.rollback_ns = step_ns / 10u;
        t.scratch.step_ns = step_ns;
        t.commit_step();
    };

    push_batch(1u, 10'000'000u, 0u);  // bucket 0 ("1"), slot 0 gets 1 tok
    push_batch(2u, 10'000'000u, 0u);  // bucket 1 ("2"), slots 0,1 get 1,2 toks
    push_batch(3u, 12'000'000u, 10u); // bucket 2 ("3..4")
    push_batch(4u, 12'000'000u, 20u); // bucket 2 ("3..4")
    push_batch(5u, 20'000'000u, 30u); // bucket 3 ("5..8")
    push_batch(8u, 20'000'000u, 40u); // bucket 3 ("5..8")
    push_batch(9u, 25'000'000u, 50u); // bucket 4 ("9+")
    push_batch(12u, 25'000'000u, 60u); // bucket 4 ("9+")

    CHECK(t.buckets[0].decode_steps == 1u && t.buckets[0].active_streams_S_sum == 1u);
    CHECK(t.buckets[1].decode_steps == 1u && t.buckets[1].active_streams_S_sum == 2u);
    CHECK(t.buckets[2].decode_steps == 2u && t.buckets[2].active_streams_S_sum == 7u);
    CHECK(t.buckets[3].decode_steps == 2u && t.buckets[3].active_streams_S_sum == 13u);
    CHECK(t.buckets[4].decode_steps == 2u && t.buckets[4].active_streams_S_sum == 21u);
    CHECK(t.total.decode_steps == 8u && t.total.decode_streams == 44u);
    CHECK(t.slots[0].steps == 2u && t.slots[0].committed_tokens == 2u);
    CHECK(t.slots[0].step_ns == 20'000'000u && t.slots[0].last_bucket == 1u);
    CHECK_NEAR(t.slots[0].effective_committed_tok_per_ms(), 0.1, 1e-12);
    CHECK(t.slots[1].steps == 1u && t.slots[1].committed_tokens == 2u);
    CHECK_NEAR(t.slots[1].effective_committed_tok_per_ms(), 0.2, 1e-12);
    CHECK(t.slots[71].steps == 1u && t.slots[71].last_bucket == 4u);
}

void test_overflow_clamps_and_div0() {
    uint64_t x = std::numeric_limits<uint64_t>::max() - 2u;
    sat_add(x, 10u);
    CHECK(x == std::numeric_limits<uint64_t>::max());
    CHECK(delta_ns(500u, 100u) == 0u);
    CHECK(delta_ns(100u, 500u) == 400u);
    CHECK_NEAR(safe_div(5.0, 0.0), 0.0, 1e-12);
    CHECK_NEAR(safe_div(5.0, -1.0), 0.0, 1e-12);
    CHECK_NEAR(safe_div(std::numeric_limits<double>::quiet_NaN(), 2.0), 0.0, 1e-12);
    CHECK_NEAR(safe_div(std::numeric_limits<double>::infinity(), 2.0), 0.0, 1e-12);
    CHECK(std::isfinite(ns_to_ms(std::numeric_limits<uint64_t>::max())));
    CHECK(std::isfinite(rate_tok_per_ms(100u, std::numeric_limits<uint64_t>::max())));

    SpecTelemetry t;

    // proposed > kMaxK (20 drafts), rejected at depth 18.
    t.scratch.begin(21u);
    t.scratch.add_stream({0u, 20u, 18u, 19u, true});
    t.scratch.step_ns = 10'000'000u;
    t.commit_step();
    CHECK(t.total.pos_overflow_proposed == 4u);
    CHECK(t.total.pos_overflow_reached == 3u);
    CHECK(t.total.pos_overflow_accepted == 2u);
    CHECK(t.total.rej_depth_overflow == 1u);
    CHECK(t.total.proposed_by_pos[15] == 1u && t.total.accepted_by_pos[15] == 1u);
    CHECK(t.total.rejection_depth_hist[kMaxK] == 0u);
    CHECK(t.total.wasted_verify_rows == 2u);

    // proposed > kMaxK (20 drafts), all accepted.
    t.scratch.begin(21u);
    t.scratch.add_stream({0u, 20u, 20u, 21u, false});
    t.scratch.step_ns = 10'000'000u;
    t.commit_step();
    CHECK(t.total.pos_overflow_proposed == 8u);
    CHECK(t.total.pos_overflow_reached == 7u);
    CHECK(t.total.pos_overflow_accepted == 6u);
    CHECK(t.total.rej_depth_overflow == 1u);
    CHECK(t.total.rejection_depth_hist[kMaxK] == 1u);

    // Corrupted accepted > proposed must clamp without underflow.
    t.scratch.begin(5u);
    t.scratch.add_stream({255u, 4u, 7u, 5u, true});
    t.scratch.step_ns = 0u; // Zero duration guard.
    t.commit_step();
    CHECK(t.invariant_clamps == 2u);
    CHECK(t.total.accepted_spec_tokens == 42u); // 18 + 20 + 4
    CHECK(t.total.wasted_verify_rows == 2u);
    CHECK(t.slots[255].steps == 1u && t.slots[255].wasted_verify_rows == 0u);
    CHECK_NEAR(t.slots[255].effective_committed_tok_per_ms(), 0.0, 1e-12);

    // Invalid slot (>= kMaxSlots) is rejected safely into invalid_slot_events.
    t.scratch.begin(2u);
    t.scratch.add_stream({kMaxSlots, 1u, 1u, 2u, false});
    t.commit_step();
    CHECK(t.invalid_slot_events == 1u);

    // Stream buffer overflow (> kMaxSlots streams in one step) caps cleanly without OOB.
    t.scratch.begin(260u);
    for (uint32_t i = 0; i < 258u; ++i) {
        t.scratch.add_stream({i % kMaxSlots, 1u, 0u, 1u, true});
    }
    CHECK(t.scratch.stream_count == kMaxSlots);
    CHECK(t.scratch.overflowed);
    t.commit_step();
    CHECK(t.overflow_streams == 1u);
}

void test_json_output_contents(bool dump_json) {
    SpecTelemetry t;
    t.scratch.begin(5u);
    t.scratch.add_stream({0u, 4u, 2u, 3u, true});
    t.scratch.draft_ns = 1'500'000u;
    t.scratch.verify_ns = 4'250'000u;
    t.scratch.rollback_ns = 250'000u;
    t.scratch.step_ns = 6'500'000u;
    t.commit_step();

    t.scratch.begin(10u);
    t.scratch.add_stream({1u, 4u, 4u, 5u, false});
    t.scratch.add_stream({2u, 4u, 0u, 1u, true});
    t.scratch.draft_ns = 2'000'000u;
    t.scratch.verify_ns = 5'000'000u;
    t.scratch.rollback_ns = 500'000u;
    t.scratch.step_ns = 8'000'000u;
    t.commit_step();

    const std::string line = capture_json(t, 128u, EmitReason::Periodic);
    CHECK(line.rfind("[halomesh-spec-telem] {", 0) == 0);
    CHECK(line.find('\n') == line.size() - 1u);
    const char *required_keys[] = {
        "\"reason\":\"periodic\"",
        "\"engine_steps\":128",
        "\"proposed_tokens\":12",
        "\"accepted_spec_tokens\":6",
        "\"committed_tokens\":9",
        "\"accept_by_pos\":[",
        "\"proposed_by_pos\":[",
        "\"reached_by_pos\":[",
        "\"cond_survival_by_pos\":[",
        "\"rejection_depth_hist\":[",
        "\"draft_ms\":3.500000",
        "\"verify_ms\":9.250000",
        "\"rollback_ms\":0.750000",
        "\"wasted_verify_rows\":6",
        "\"verify_batch_width_M_sum\":15",
        "\"expert_proxy\":\"rows_per_tok\"",
        "\"expert_union_per_committed_tok\":",
        "\"effective_committed_tok_per_ms\":",
        "\"buckets\":{\"1\":{",
        "\"2\":{",
        "\"slots\":[{\"slot\":0,",
    };
    for (const char *key : required_keys) CHECK(line.find(key) != std::string::npos);
    CHECK(line.find("nan") == std::string::npos && line.find("inf") == std::string::npos);
    if (dump_json) std::fwrite(line.data(), 1, line.size(), stdout);
}

} // namespace

int main(int argc, char **argv) {
    const bool dump_json = (argc > 1 && std::strcmp(argv[1], "--dump-json") == 0);
    test_constants_and_cadence();
    test_parse_flag();
    test_disabled_zero_op_and_empty();
    test_classify_exact_prefix_match();
    test_single_stream_all_14_metrics();
    test_early_stop_variable_k_and_plain_decode();
    test_concurrency_buckets_and_per_slot_rates();
    test_overflow_clamps_and_div0();
    test_json_output_contents(dump_json);

    std::fprintf(stderr, "checks=%d failures=%d\n", g_checks, g_failures);
    return g_failures == 0 ? 0 : 1;
}
