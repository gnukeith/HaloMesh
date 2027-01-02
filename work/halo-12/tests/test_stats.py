import copy
import unittest

from matched_harness import stats
from test_helpers import make_record, make_side


def _record_with_perf(perf_a, perf_b=None, *, side_status_a="completed", side_status_b="completed", tokens_a=(11, 12), tokens_b=(11, 12), raw_a=True, raw_b=True, sampling_mode="greedy"):
    record = make_record(
        side_a=make_side(tokens=tokens_a, raw_retained=raw_a, label="drafting_off"),
        side_b=make_side(tokens=tokens_b, raw_retained=raw_b, label="suffix_only", run_id="run-b"),
    )
    record["extras"]["sides"]["A"]["performance"] = perf_a
    record["extras"]["sides"]["B"]["performance"] = perf_b if perf_b is not None else perf_a
    record["extras"]["sides"]["A"]["status"] = side_status_a
    record["extras"]["sides"]["B"]["status"] = side_status_b
    return record


def _full_perf(tokens_per_s=100.0, cold=1000.0, cached=0, truncated=False, ttft=50.0):
    return {
        "ttft": {"cold_ms": ttft, "warm_prefix_ms": 20.0, "queued_ms": 2.0},
        "decode": {
            "tokens_per_s": tokens_per_s,
            "concurrent_aggregate_tokens_per_s": tokens_per_s * 2,
            "slowest_stream_tokens_per_s": tokens_per_s * 0.9,
            "rolling_10s_min_tokens": tokens_per_s * 10,
            "itl_p99_ms": 15.0,
            "tokens_per_step": 4.0,
            "ms_per_step": 10.0,
        },
        "prefill": {
            "cold_prefill_tokens_per_s": cold,
            "cached_tokens": cached,
            "new_prefill_tokens": 100,
            "prefill_truncated": truncated,
        },
        "phases_ms": {
            "queue": 2.0,
            "prefill": 48.0,
            "draft": 1.0,
            "verify": 20.0,
            "rollback": 0.0,
            "commit": 0.5,
            "first_visible": ttft,
            "total": 120.0,
        },
        "resources": {"peak_memory_bytes": 4_000_000_000, "utilization": 0.8},
    }


class StatsTests(unittest.TestCase):
    def test_median_quantile_spread(self):
        self.assertEqual(stats.median([1, 2, 3, 4]), 2.5)
        self.assertEqual(stats.median([5]), 5)
        self.assertEqual(stats.quantile([1, 2, 3, 4], 0.5), 2.5)
        self.assertEqual(stats.quantile([1, 2, 3, 4], 0.0), 1)
        self.assertEqual(stats.quantile([1, 2, 3, 4], 1.0), 4)
        spread = stats.spread([1, 2, 3, 4])
        self.assertEqual(spread["min"], 1)
        self.assertEqual(spread["max"], 4)
        self.assertEqual(spread["range"], 3)
        self.assertGreater(spread["iqr"], 0)
        self.assertGreater(spread["mad"], 0)

    def test_bootstrap_deterministic(self):
        values = [10.0, 12.0, 11.0, 13.0, 9.0]
        first = stats.bootstrap_ci(values, resamples=100, seed=7)
        second = stats.bootstrap_ci(values, resamples=100, seed=7)
        third = stats.bootstrap_ci(values, resamples=100, seed=8)
        self.assertEqual(first, second)
        self.assertNotEqual(first, third)
        self.assertLessEqual(first["low"], first["high"])
        summary = stats.summarize_metric(values, resamples=100, seed=7)
        self.assertEqual(summary["n"], 5)
        self.assertEqual(summary["median"], 11.0)
        self.assertEqual(summary["ci95"]["low"], first["low"])
        self.assertEqual(summary["ci95"]["high"], first["high"])
        empty = stats.summarize_metric([], resamples=10, seed=1)
        self.assertEqual(empty["n"], 0)
        self.assertIsNone(empty["median"])

    def test_paired_summary(self):
        result = stats.paired_summary([(10.0, 15.0), (20.0, 30.0)], resamples=50, seed=1)
        self.assertEqual(result["n_pairs"], 2)
        self.assertEqual(result["delta_b_minus_a"]["median"], 7.5)
        self.assertEqual(result["ratio_b_over_a"]["median"], 1.5)
        self.assertEqual(stats.paired_summary([], resamples=10, seed=1)["n_pairs"], 0)

    def test_aggregate_all_four_dimensions_and_paired_deltas(self):
        records = []
        for index in range(5):
            perf_a = _full_perf(tokens_per_s=100.0, ttft=50.0 + index)
            perf_b = _full_perf(tokens_per_s=125.0, ttft=40.0 + index)
            record = _record_with_perf(perf_a, perf_b)
            record["controls"]["pair_index"] = index
            record["pair_id"] = f"F-test-{index}"
            records.append(record)
        summary = stats.aggregate_study(records, config={"study_id": "s"}, warmup_records=[make_record()], resamples=50, seed=1)
        self.assertEqual(summary["schema"], "hm-matched-study-v1")
        self.assertEqual(set(summary["dimensions"]), set(stats.DIMENSIONS))
        for dimension in stats.DIMENSIONS:
            self.assertEqual(summary["dimensions"][dimension]["status"], "measured")
        self.assertEqual(summary["retention"]["measured_pairs"], 5)
        self.assertEqual(summary["retention"]["warmup_pairs_retained"], 1)
        self.assertEqual(summary["retention"]["sides_completed"], 10)
        self.assertEqual(summary["retention"]["pairs_incomplete"], 0)
        cell = summary["cells"][0]
        self.assertEqual(len(cell["arms"]), 2)
        self.assertEqual(cell["paired_b_minus_a"]["ttft"]["cold_ms"]["n_pairs"], 5)
        self.assertAlmostEqual(cell["paired_b_minus_a"]["ttft"]["cold_ms"]["delta_b_minus_a"]["median"], -10.0)
        self.assertAlmostEqual(cell["paired_b_minus_a"]["decode"]["solo_tokens_per_s"]["delta_b_minus_a"]["median"], 25.0)
        self.assertEqual(summary["dimensions"]["parity"]["counts"]["greedy_exact_match"], 5)
        self.assertEqual(summary["dimensions"]["cold_prefill"]["excluded_cached_or_truncated"], 0)
        self.assertRegex(summary["config_sha256"], r"^[0-9a-f]{64}$")

    def test_cold_prefill_excludes_cached_or_truncated(self):
        records = []
        perf_valid = _full_perf(cached=0, truncated=False)
        perf_cached = _full_perf(cached=32, truncated=False)
        perf_truncated = _full_perf(cached=0, truncated=True)
        for index in range(5):
            perf_a = [perf_valid, perf_cached, perf_truncated, perf_valid, perf_valid][index]
            record = _record_with_perf(perf_a, perf_valid)
            record["controls"]["pair_index"] = index
            record["pair_id"] = f"F-cold-{index}"
            records.append(record)
        summary = stats.aggregate_study(records, config={"study_id": "s"}, resamples=20, seed=1)
        cells = summary["cells"]
        arm_a = next(cell["arms"]["drafting_off"] for cell in cells if "drafting_off" in cell["arms"])
        arm_b = next(cell["arms"]["suffix_only"] for cell in cells if "suffix_only" in cell["arms"])
        self.assertEqual(arm_a["cold_prefill_valid_n"], 3)
        self.assertEqual(arm_a["cold_prefill_excluded_cached_or_truncated"], 2)
        self.assertEqual(arm_b["cold_prefill_valid_n"], 5)
        self.assertEqual(summary["dimensions"]["cold_prefill"]["excluded_cached_or_truncated"], 2)

    def test_retention_of_failed_and_held_sides_and_missing_metrics(self):
        records = []
        perf = _full_perf()
        for index in range(5):
            status_a = ["completed", "failed", "held", "completed", "completed"][index]
            status_b = "completed"
            record = _record_with_perf(perf, perf, side_status_a=status_a, side_status_b=status_b)
            record["controls"]["pair_index"] = index
            record["pair_id"] = f"F-ret-{index}"
            if status_a != "completed":
                record["sides"]["A"]["stop_reason"] = "memory_hold" if status_a == "held" else "error"
                record["sides"]["A"]["raw_token_ids_retained"] = False
                record["sides"]["A"]["tokens"] = None
                record["sides"]["A"]["tokens_committed"] = 0
            records.append(record)
        summary = stats.aggregate_study(records, config={"study_id": "s"}, resamples=20, seed=1)
        self.assertEqual(summary["retention"]["sides_completed"], 8)
        self.assertEqual(summary["retention"]["sides_failed"], 1)
        self.assertEqual(summary["retention"]["sides_held"], 1)
        self.assertEqual(summary["retention"]["pairs_incomplete"], 2)
        arm_a = summary["cells"][0]["arms"]["drafting_off"]
        self.assertEqual(arm_a["n_completed"], 3)
        self.assertEqual(len(arm_a["retained_noncompleted"]), 2)
        self.assertEqual({row["status"] for row in arm_a["retained_noncompleted"]}, {"failed", "held"})
        self.assertEqual(summary["dimensions"]["parity"]["counts"]["missing_raw_token_ids"], 2)

    def test_missing_metrics_reported(self):
        record = make_record()
        record["extras"]["sides"]["A"]["performance"] = {"ttft": {"cold_ms": 10.0}}
        record["extras"]["sides"]["B"]["performance"] = {"ttft": {"cold_ms": 12.0}}
        summary = stats.aggregate_study([record], config={"study_id": "s"}, resamples=10, seed=1)
        arm_a = summary["cells"][0]["arms"]["drafting_off"]
        self.assertIn("decode.solo_tokens_per_s", arm_a["missing_metrics"])
        self.assertIn("resources.peak_memory_bytes", arm_a["missing_metrics"])
        self.assertEqual(arm_a["metrics"]["ttft"]["cold_ms"]["n"], 1)
        self.assertEqual(arm_a["metrics"]["decode"]["solo_tokens_per_s"]["n"], 0)

    def test_empty_records_still_report_all_dimensions(self):
        summary = stats.aggregate_study([], config={"study_id": "empty"}, resamples=10, seed=1)
        self.assertEqual(set(summary["dimensions"]), set(stats.DIMENSIONS))
        self.assertEqual(summary["dimensions"]["parity"]["status"], "missing")
        self.assertEqual(summary["dimensions"]["ttft"]["status"], "missing")

    def test_positive_temp_parity_counts(self):
        spec = {
            "test_id": "t",
            "n_samples": 2,
            "seed": 1,
            "alpha": 0.01,
            "equivalence_margin": 0.5,
            "permutations": 10,
            "bootstrap": 10,
            "temperature": 0.7,
            "top_p": 0.95,
            "sampler": "cat",
            "statistic": "tv",
            "threshold": "x",
        }
        pt_side = {"mode": "positive_temp", "temperature": 0.7, "top_p": 0.95, "seed": 1, "sampler": "cat"}
        record = make_record(
            side_a=make_side(sampling=pt_side),
            side_b=make_side(label="suffix_only", run_id="run-b", sampling=pt_side),
            sampling_mode="positive_temp",
            positive_temp_spec=spec,
            positive_temp_samples={"A": [1, 1], "B": [1, 1]},
        )
        record["extras"]["sides"]["A"]["performance"] = _full_perf()
        record["extras"]["sides"]["B"]["performance"] = _full_perf()
        summary = stats.aggregate_study([record], config={"study_id": "s"}, resamples=10, seed=1)
        counts = summary["dimensions"]["parity"]["counts"]
        self.assertEqual(counts["positive_temp_pass"], 1)
        self.assertEqual(counts["positive_temp_diagnostic_only"], 1)
        self.assertEqual(counts["statistical_non_rejection_only"], 1)
        self.assertEqual(counts["equivalence_established"], 0)
        self.assertEqual(counts["greedy_exact_match"], 0)

    def test_cold_prefill_stats_use_only_uncached_nontruncated_completed_sides(self):
        records = []
        perf_valid = _full_perf(cold=500.0, cached=0, truncated=False)
        perf_cached = _full_perf(cold=99999.0, cached=32, truncated=False)
        perf_truncated = _full_perf(cold=88888.0, cached=0, truncated=True)
        for index, perf_a in enumerate((perf_valid, perf_cached, perf_truncated)):
            record = _record_with_perf(perf_a, perf_valid)
            record["controls"]["pair_index"] = index
            record["pair_id"] = f"F-cold-rule-{index}"
            records.append(record)
        summary = stats.aggregate_study(records, config={"study_id": "s"}, resamples=20, seed=1)
        cell = summary["cells"][0]
        arm_a = cell["arms"]["drafting_off"]
        self.assertEqual(arm_a["cold_prefill_valid_n"], 1)
        self.assertEqual(arm_a["cold_prefill_excluded_cached_or_truncated"], 2)
        cold_metric = arm_a["metrics"]["cold_prefill"]["cold_prefill_tokens_per_s"]
        self.assertEqual(cold_metric["n"], 1)
        self.assertEqual(cold_metric["median"], 500.0)
        self.assertEqual(cold_metric["values"], [500.0])
        self.assertEqual(summary["dimensions"]["cold_prefill"]["status"], "measured")
        self.assertEqual(summary["dimensions"]["cold_prefill"]["excluded_cached_or_truncated"], 2)
        paired_cold = cell["paired_b_minus_a"]["cold_prefill"]["cold_prefill_tokens_per_s"]
        self.assertEqual(paired_cold["n_pairs"], 1)
        self.assertEqual(paired_cold["delta_b_minus_a"]["median"], 0.0)

    def test_warm_only_or_truncated_only_cold_prefill_is_missing(self):
        records = []
        perf_cached = _full_perf(cold=None, cached=4096, truncated=False)
        perf_truncated = _full_perf(cold=88888.0, cached=0, truncated=True)
        for index in range(5):
            perf_a = perf_cached if index % 2 == 0 else perf_truncated
            perf_b = perf_cached
            record = _record_with_perf(perf_a, perf_b)
            record["controls"]["pair_index"] = index
            record["pair_id"] = f"F-warm-only-{index}"
            records.append(record)
        summary = stats.aggregate_study(records, config={"study_id": "s"}, resamples=20, seed=1)
        cell = summary["cells"][0]
        self.assertEqual(cell["arms"]["drafting_off"]["cold_prefill_valid_n"], 0)
        self.assertEqual(cell["arms"]["suffix_only"]["cold_prefill_valid_n"], 0)
        self.assertEqual(summary["dimensions"]["cold_prefill"]["status"], "missing")
        self.assertEqual(summary["dimensions"]["cold_prefill"]["excluded_cached_or_truncated"], 10)
        self.assertEqual(cell["arms"]["drafting_off"]["metrics"]["cold_prefill"]["cold_prefill_tokens_per_s"]["n"], 0)
        self.assertIsNone(cell["arms"]["drafting_off"]["metrics"]["cold_prefill"]["cold_prefill_tokens_per_s"]["median"])
        self.assertEqual(cell["paired_b_minus_a"]["cold_prefill"]["cold_prefill_tokens_per_s"]["n_pairs"], 0)
        self.assertEqual(summary["dimensions"]["ttft"]["status"], "measured")

    def test_paired_deltas_exclude_held_and_failed_sides(self):
        completed = _record_with_perf(_full_perf(tokens_per_s=1000.0), _full_perf(tokens_per_s=1000.0))
        completed["controls"]["pair_index"] = 0
        completed["pair_id"] = "F-paired-0"
        held = _record_with_perf(_full_perf(tokens_per_s=999.0), _full_perf(tokens_per_s=500.0), side_status_a="held")
        held["controls"]["pair_index"] = 1
        held["pair_id"] = "F-paired-1"
        failed = _record_with_perf(_full_perf(tokens_per_s=999.0), _full_perf(tokens_per_s=500.0), side_status_a="failed")
        failed["controls"]["pair_index"] = 2
        failed["pair_id"] = "F-paired-2"
        summary = stats.aggregate_study([completed, held, failed], config={"study_id": "s"}, resamples=20, seed=1)
        cell = summary["cells"][0]
        paired = cell["paired_b_minus_a"]["decode"]["solo_tokens_per_s"]
        self.assertEqual(paired["n_pairs"], 1)
        self.assertEqual(paired["delta_b_minus_a"]["median"], 0.0)
        self.assertEqual(paired["delta_b_minus_a"]["values"], [0.0])
        arm_a = cell["arms"]["drafting_off"]
        self.assertEqual(arm_a["n_completed"], 1)
        self.assertEqual({row["status"] for row in arm_a["retained_noncompleted"]}, {"held", "failed"})
        arm_b = cell["arms"]["suffix_only"]
        self.assertEqual(arm_b["n_completed"], 3)
        self.assertEqual(summary["retention"]["sides_completed"], 4)
        self.assertEqual(summary["retention"]["sides_held"], 1)
        self.assertEqual(summary["retention"]["sides_failed"], 1)

    def test_host_fixtures_are_excluded_from_runtime_parity_timing_and_paired_stats(self):
        fixture = make_record(synthetic=True)
        runtime = _record_with_perf(_full_perf(tokens_per_s=100.0), _full_perf(tokens_per_s=125.0))
        runtime["pair_id"] = "F-runtime-0"
        summary = stats.aggregate_study([fixture, runtime], config={"study_id": "s"}, resamples=20, seed=1)
        self.assertEqual(summary["retention"]["measured_pairs"], 2)
        self.assertEqual(summary["retention"]["host_fixture_pairs"], 1)
        self.assertEqual(summary["retention"]["runtime_pairs"], 1)
        self.assertEqual(summary["dimensions"]["parity"]["counts"]["host_fixture"], 1)
        self.assertEqual(summary["dimensions"]["parity"]["counts"]["greedy_exact_match"], 1)
        self.assertEqual(summary["dimensions"]["parity"]["status"], "measured")
        self.assertEqual(len(summary["cells"]), 1)
        self.assertEqual(len(summary["cells"][0]["pairs"]), 1)
        self.assertEqual(summary["cells"][0]["paired_b_minus_a"]["decode"]["solo_tokens_per_s"]["n_pairs"], 1)
        fixture_only = stats.aggregate_study([fixture], config={"study_id": "fixture"}, resamples=20, seed=1)
        self.assertEqual(fixture_only["dimensions"]["parity"]["status"], "not_run")
        self.assertEqual(fixture_only["dimensions"]["parity"]["counts"]["host_fixture"], 1)
        self.assertEqual(fixture_only["dimensions"]["parity"]["counts"]["greedy_exact_match"], 0)
        self.assertEqual(fixture_only["cells"], [])
        for name in ("ttft", "decode", "cold_prefill"):
            self.assertEqual(fixture_only["dimensions"][name]["status"], "missing")


if __name__ == "__main__":
    unittest.main()
