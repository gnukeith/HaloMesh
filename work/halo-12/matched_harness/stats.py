"""Deterministic descriptive statistics and four-dimension study aggregation."""

from __future__ import annotations

import random

from .schema import FAILED_STOP_REASONS, PARITY_VERDICTS, POSITIVE_TEMP_VERDICTS, canonical_json, nonblocking_missing_evidence, sha256_bytes

DEFAULT_RESAMPLES = 2000
DEFAULT_SEED = 20261231
DIMENSIONS = ("ttft", "decode", "cold_prefill", "parity")


def _finite(value) -> bool:
    return type(value) in (int, float) and value == value and value not in (float("inf"), float("-inf"))


def _clean(values):
    return [float(value) for value in values if _finite(value)]


def quantile(sorted_values, q: float):
    if not sorted_values:
        return None
    if len(sorted_values) == 1:
        return float(sorted_values[0])
    position = (len(sorted_values) - 1) * q
    low = int(position)
    high = min(low + 1, len(sorted_values) - 1)
    fraction = position - low
    return float(sorted_values[low] * (1 - fraction) + sorted_values[high] * fraction)


def median(values):
    clean = sorted(_clean(values))
    return quantile(clean, 0.5)


def spread(values) -> dict:
    clean = sorted(_clean(values))
    if not clean:
        return {"n": 0, "min": None, "max": None, "range": None, "iqr": None, "mad": None}
    med = quantile(clean, 0.5)
    q1 = quantile(clean, 0.25)
    q3 = quantile(clean, 0.75)
    deviations = sorted(abs(value - med) for value in clean)
    return {
        "n": len(clean),
        "min": clean[0],
        "max": clean[-1],
        "range": clean[-1] - clean[0],
        "iqr": q3 - q1,
        "q1": q1,
        "q3": q3,
        "mad": quantile(deviations, 0.5),
    }


def bootstrap_ci(values, *, resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED, alpha: float = 0.05) -> dict:
    clean = _clean(values)
    if not clean:
        return {"level": 1 - alpha, "low": None, "high": None, "resamples": resamples, "seed": seed, "method": "bootstrap-percentile"}
    if len(clean) == 1:
        return {"level": 1 - alpha, "low": clean[0], "high": clean[0], "resamples": resamples, "seed": seed, "method": "bootstrap-percentile"}
    rng = random.Random(seed)
    n = len(clean)
    medians = []
    for _ in range(resamples):
        sample = [clean[rng.randrange(n)] for _ in range(n)]
        medians.append(median(sample))
    medians.sort()
    return {
        "level": 1 - alpha,
        "low": quantile(medians, alpha / 2),
        "high": quantile(medians, 1 - alpha / 2),
        "resamples": resamples,
        "seed": seed,
        "method": "bootstrap-percentile",
    }


def summarize_metric(values, *, resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED) -> dict:
    clean = _clean(values)
    return {
        "n": len(clean),
        "median": median(clean),
        "spread": spread(clean),
        "ci95": bootstrap_ci(clean, resamples=resamples, seed=seed),
        "values": clean,
    }


def paired_summary(pairs, *, resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED) -> dict:
    diffs = []
    ratios = []
    for left, right in pairs:
        if _finite(left) and _finite(right):
            diffs.append(float(right) - float(left))
            if left != 0:
                ratios.append(float(right) / float(left))
    return {
        "n_pairs": len(diffs),
        "delta_b_minus_a": summarize_metric(diffs, resamples=resamples, seed=seed),
        "ratio_b_over_a": summarize_metric(ratios, resamples=resamples, seed=seed),
    }


def _get(mapping, path):
    current = mapping
    for key in path.split("."):
        if not isinstance(current, dict) or key not in current:
            return None
        current = current[key]
    return current


def _side_performance(side: dict) -> dict:
    extras = side.get("_extras", {})
    perf = extras.get("performance") if isinstance(extras, dict) else None
    return perf if isinstance(perf, dict) else {}


def _side_status(side: dict) -> str:
    extras = side.get("_extras", {})
    if isinstance(extras, dict) and isinstance(extras.get("status"), str):
        return extras["status"]
    if side.get("stop_reason") in FAILED_STOP_REASONS:
        return side["stop_reason"]
    return "completed"


def cold_eligible(side: dict, status: str, controls: dict, perf: dict) -> bool:
    """Central cold-prefill eligibility rule shared by arm and paired statistics."""
    if status != "completed":
        return False
    if side.get("truncated_input") is not False:
        return False
    cache = controls.get("cache_state") if isinstance(controls, dict) else None
    if not isinstance(cache, dict):
        return False
    if cache.get("prefix_cache") != "cold":
        return False
    if type(cache.get("warm_prefix_tokens")) is not int or cache.get("warm_prefix_tokens") != 0:
        return False
    cached = _get(perf, "prefill.cached_tokens")
    if type(cached) is not int or cached != 0:
        return False
    if _get(perf, "prefill.prefill_truncated") is not False:
        return False
    if not _finite(_get(perf, "prefill.cold_prefill_tokens_per_s")):
        return False
    return True


def _pair_verification(record: dict, statuses: dict, extras: dict) -> tuple[bool, str | None]:
    if record.get("record_type") != "matched_pair":
        return False, "not_matched_pair"
    if any(statuses.get(label) != "completed" for label in ("A", "B")):
        return False, "sides_not_completed"
    sides = record["sides"]
    if any(sides[label].get("truncated_input") is not False for label in ("A", "B")):
        return False, "truncated_input"
    binding_missing = []
    if isinstance(extras.get("binding_missing"), list):
        binding_missing.extend(item for item in extras["binding_missing"] if isinstance(item, str) and item)
    binding = extras.get("binding")
    if isinstance(binding, dict):
        pair_binding = binding.get("pair")
        if isinstance(pair_binding, dict) and isinstance(pair_binding.get("missing"), list):
            binding_missing.extend(item for item in pair_binding["missing"] if isinstance(item, str) and item)
    if binding_missing:
        return False, "binding_missing"
    workload = record["workload"]
    prompt_count = workload["prompt_token_count"]
    for label in ("A", "B"):
        if sides[label].get("prompt_tokens_consumed") != prompt_count:
            return False, "prompt_consumption_mismatch"
    comparison = record["comparison"]
    if comparison.get("parity_verdict") in ("incomplete", "not_run"):
        return False, "incomplete_verdict"
    missing = set(comparison.get("missing_evidence", []))
    allowed = nonblocking_missing_evidence(record.get("target"))
    if missing - allowed:
        return False, "blocking_missing_evidence"
    return True, None


def aggregate_study(records, *, config: dict, warmup_records=None, resamples: int = DEFAULT_RESAMPLES, seed: int = DEFAULT_SEED) -> dict:
    """Aggregate divergence records into median/spread/CI and all four dimensions.

    ``records`` are measured pair records; ``warmup_records`` are retained
    separately and never contribute to statistics.
    """
    warmup_records = list(warmup_records or [])
    records = list(records)
    runtime_records = [record for record in records if record.get("record_type") != "host_fixture"]
    fixture_records = [record for record in records if record.get("record_type") == "host_fixture"]
    cells = {}
    retention = {
        "measured_pairs": len(records),
        "runtime_pairs": len(runtime_records),
        "host_fixture_pairs": len(fixture_records),
        "warmup_pairs_retained": len(warmup_records),
        "sides_completed": 0,
        "sides_failed": 0,
        "sides_held": 0,
        "pairs_incomplete": 0,
        "pairs_excluded_non_matched_pair": 0,
        "paired_estimates": {"eligible": 0, "excluded": 0, "exclusions": {}},
        "missing_metrics": {},
    }
    parity = {
        "greedy_exact_match": 0,
        "greedy_failed": 0,
        "greedy_incomplete": 0,
        "greedy_not_run": 0,
        "host_fixture": 0,
        "positive_temp_pass": 0,
        "positive_temp_fail": 0,
        "positive_temp_not_run": 0,
        "positive_temp_diagnostic_only": 0,
        "equivalence_established": 0,
        "statistical_non_rejection_only": 0,
        "truncated_sides": 0,
        "reasoning_only_sides": 0,
        "missing_raw_token_ids": 0,
    }
    for record in runtime_records:
        controls = record["controls"]
        workload = record["workload"]
        extras = record.get("extras", {})
        pairing = extras.get("pairing", "pair")
        record_type = record.get("record_type")
        cell_key = (record_type, pairing, workload["id"])
        cell = cells.setdefault(
            cell_key,
            {
                "record_type": record_type,
                "pairing": pairing,
                "workload_id": workload["id"],
                "workload_kind": workload["kind"],
                "arms": {},
                "pairs": [],
            },
        )
        arm_side = {}
        for label in ("A", "B"):
            side = record["sides"][label]
            side_with_extras = dict(side)
            side_with_extras["_extras"] = extras.get("sides", {}).get(label, {})
            arm = extras.get("arms", {}).get(label, side["label"])
            arm_side[label] = (arm, side_with_extras)
            status = _side_status(side_with_extras)
            if status == "completed":
                retention["sides_completed"] += 1
            elif status == "held":
                retention["sides_held"] += 1
            else:
                retention["sides_failed"] += 1
            if side["truncated"]:
                parity["truncated_sides"] += 1
            if side["reasoning_only"]:
                parity["reasoning_only_sides"] += 1
            if not side["raw_token_ids_retained"]:
                parity["missing_raw_token_ids"] += 1
            arm_row = cell["arms"].setdefault(arm, {"label": side["label"], "sides": [], "cold_flags": []})
            if status == "completed":
                arm_row["sides"].append(side_with_extras)
                arm_row["cold_flags"].append(
                    cold_eligible(side_with_extras, status, controls, _side_performance(side_with_extras))
                )
            else:
                arm_row.setdefault("retained_noncompleted", []).append(
                    {
                        "run_id": side["run_id"],
                        "status": status,
                        "stop_reason": side["stop_reason"],
                        "missing_evidence": extras.get("sides", {}).get(label, {}).get("missing_evidence", []),
                    }
                )
        comparison = record["comparison"]
        verdict = comparison["parity_verdict"]
        if extras.get("sampling_mode", "greedy") == "positive_temp":
            block = comparison["positive_temp"]
            parity[f"positive_temp_{block['verdict']}"] += 1
            details = extras.get("positive_temp_details", {})
            if details.get("diagnostic_only") is True:
                parity["positive_temp_diagnostic_only"] += 1
            if block["verdict"] == "pass":
                parity["statistical_non_rejection_only"] += 1
            if details.get("equivalence_established") is True and details.get("diagnostic_only") is not True:
                parity["equivalence_established"] += 1
        elif verdict == "established":
            parity["greedy_exact_match"] += 1
        else:
            key = f"greedy_{verdict}"
            if key in parity:
                parity[key] += 1
        pair_row = {
            "pair_id": record["pair_id"],
            "record_type": record["record_type"],
            "pair_index": controls["pair_index"],
            "order": controls["order"],
            "parity_verdict": verdict,
            "first_divergent_index": comparison["first_divergent_index"],
            "first_divergent_ordinal": comparison["first_divergent_ordinal"],
            "result": comparison["result"],
            "termination_mismatch": comparison["termination_mismatch"],
            "arms": {label: arm_side[label][0] for label in ("A", "B")},
            "metrics": {},
        }
        pair_row["status"] = {}
        pair_row["cold_eligible"] = {}
        for label in ("A", "B"):
            arm, side = arm_side[label]
            status = _side_status(side)
            pair_row["status"][label] = status
            perf = _side_performance(side)
            cold_ok = cold_eligible(side, status, controls, perf)
            pair_row["cold_eligible"][label] = cold_ok
            if status != "completed":
                pair_row["metrics"][label] = {
                    "ttft": None,
                    "decode": None,
                    "prefill": None,
                    "phases_ms": None,
                    "resources": None,
                }
            else:
                pair_row["metrics"][label] = {
                    "ttft": _get(perf, "ttft"),
                    "decode": _get(perf, "decode"),
                    "prefill": _get(perf, "prefill"),
                    "phases_ms": _get(perf, "phases_ms"),
                    "resources": _get(perf, "resources"),
                }
        statuses = {label: _side_status(arm_side[label][1]) for label in ("A", "B")}
        verified, exclusion = _pair_verification(record, statuses, extras)
        pair_row["verified"] = verified
        pair_row["verification_exclusion"] = exclusion
        if not verified:
            for label in ("A", "B"):
                pair_row["cold_eligible"][label] = False
                if statuses[label] == "completed":
                    arm_name = arm_side[label][0]
                    arm_row = cell["arms"].get(arm_name)
                    if arm_row and arm_row.get("cold_flags"):
                        arm_row["cold_flags"][-1] = False
        cell["pairs"].append(pair_row)
        if statuses["A"] != "completed" or statuses["B"] != "completed":
            retention["pairs_incomplete"] += 1
        if verified:
            retention["paired_estimates"]["eligible"] += 1
        else:
            retention["paired_estimates"]["excluded"] += 1
            exclusions = retention["paired_estimates"]["exclusions"]
            exclusions[exclusion or "unverified"] = exclusions.get(exclusion or "unverified", 0) + 1
            if record_type == "matched_pair" and statuses["A"] == "completed" and statuses["B"] == "completed":
                retention["pairs_incomplete"] += 1
            if record_type != "matched_pair":
                retention["pairs_excluded_non_matched_pair"] += 1

    parity["host_fixture"] = len(fixture_records)
    for record in fixture_records:
        extras = record.get("extras", {})
        statuses = []
        for label in ("A", "B"):
            side = dict(record["sides"][label])
            side["_extras"] = extras.get("sides", {}).get(label, {})
            status = _side_status(side)
            statuses.append(status)
            if status == "completed":
                retention["sides_completed"] += 1
            elif status == "held":
                retention["sides_held"] += 1
            else:
                retention["sides_failed"] += 1
        if statuses != ["completed", "completed"]:
            retention["pairs_incomplete"] += 1

    metric_paths = {
        "ttft": {
            "cold_ms": "ttft.cold_ms",
            "warm_prefix_ms": "ttft.warm_prefix_ms",
            "queued_ms": "ttft.queued_ms",
        },
        "decode": {
            "solo_tokens_per_s": "decode.tokens_per_s",
            "concurrent_aggregate_tokens_per_s": "decode.concurrent_aggregate_tokens_per_s",
            "slowest_stream_tokens_per_s": "decode.slowest_stream_tokens_per_s",
            "rolling_10s_min_tokens": "decode.rolling_10s_min_tokens",
            "itl_p99_ms": "decode.itl_p99_ms",
            "tokens_per_step": "decode.tokens_per_step",
            "ms_per_step": "decode.ms_per_step",
        },
        "cold_prefill": {
            "cold_prefill_tokens_per_s": "prefill.cold_prefill_tokens_per_s",
            "cached_tokens": "prefill.cached_tokens",
            "new_prefill_tokens": "prefill.new_prefill_tokens",
        },
        "phases_ms": {
            "queue": "phases_ms.queue",
            "prefill": "phases_ms.prefill",
            "draft": "phases_ms.draft",
            "verify": "phases_ms.verify",
            "rollback": "phases_ms.rollback",
            "commit": "phases_ms.commit",
            "first_visible": "phases_ms.first_visible",
            "total": "phases_ms.total",
        },
        "resources": {
            "peak_memory_bytes": "resources.peak_memory_bytes",
            "utilization": "resources.utilization",
        },
    }

    cells_out = []
    for (_record_type, pairing, workload_id), cell in sorted(cells.items()):
        arms_out = {}
        for arm, row in sorted(cell["arms"].items()):
            perf_rows = [_side_performance(side) for side in row["sides"]]
            cold_flags = row.get("cold_flags", [])
            metrics = {}
            missing = []
            for section, paths in metric_paths.items():
                metrics[section] = {}
                for name, path in paths.items():
                    if section == "cold_prefill" and name == "cold_prefill_tokens_per_s":
                        values = [
                            _get(perf, path)
                            for perf, flag in zip(perf_rows, cold_flags)
                            if flag
                        ]
                    else:
                        values = [_get(perf, path) for perf in perf_rows]
                    clean = [value for value in values if _finite(value)]
                    if len(clean) < len(values):
                        missing.append(f"{section}.{name}")
                    metrics[section][name] = summarize_metric(clean, resamples=resamples, seed=seed)
            cold_valid = [
                _get(perf, "prefill.cold_prefill_tokens_per_s")
                for perf, flag in zip(perf_rows, cold_flags)
                if flag
            ]
            cold_excluded = len(perf_rows) - len([v for v in cold_valid if _finite(v)])
            arms_out[arm] = {
                "label": row["label"],
                "n_completed": len(row["sides"]),
                "retained_noncompleted": row.get("retained_noncompleted", []),
                "metrics": metrics,
                "cold_prefill_valid_n": len([v for v in cold_valid if _finite(v)]),
                "cold_prefill_excluded_cached_or_truncated": max(0, cold_excluded),
                "missing_metrics": sorted(set(missing)),
            }
            if missing:
                retention["missing_metrics"][f"{pairing}:{workload_id}:{arm}"] = sorted(set(missing))
        paired = {}
        arm_names = sorted(cell["arms"])
        if len(arm_names) == 2:
            left, right = arm_names
            for section, paths in metric_paths.items():
                paired[section] = {}
                for name, path in paths.items():
                    pairs = []
                    for pair_row in cell["pairs"]:
                        if not pair_row.get("verified"):
                            continue
                        if pair_row.get("status", {}).get("A") != "completed" or pair_row.get("status", {}).get("B") != "completed":
                            continue
                        if section == "cold_prefill" and name == "cold_prefill_tokens_per_s":
                            if not (pair_row.get("cold_eligible", {}).get("A") and pair_row.get("cold_eligible", {}).get("B")):
                                continue
                        a = _get(pair_row["metrics"]["A"], path)
                        b = _get(pair_row["metrics"]["B"], path)
                        if _finite(a) and _finite(b):
                            pairs.append((a, b))
                    paired[section][name] = paired_summary(pairs, resamples=resamples, seed=seed)
        cells_out.append(
            {
                "record_type": cell["record_type"],
                "pairing": pairing,
                "workload_id": workload_id,
                "workload_kind": cell["workload_kind"],
                "arms": arms_out,
                "paired_b_minus_a": paired,
                "pairs": cell["pairs"],
            }
        )

    def _dimension_status(metric_names):
        present = []
        for cell in cells_out:
            for arm in cell["arms"].values():
                for section, names in metric_names.items():
                    for name in names:
                        summary = arm["metrics"][section][name]
                        if summary["n"] > 0:
                            present.append(f"{section}.{name}")
        return "measured" if present else "missing"

    dimensions = {
        "ttft": {
            "status": _dimension_status({"ttft": metric_paths["ttft"]}),
            "cold_ms": "ttft.cold_ms",
            "warm_prefix_ms": "ttft.warm_prefix_ms",
            "queued_ms": "ttft.queued_ms",
        },
        "decode": {
            "status": _dimension_status({"decode": metric_paths["decode"]}),
            "solo_tokens_per_s": "decode.solo_tokens_per_s",
            "concurrent_aggregate_tokens_per_s": "decode.concurrent_aggregate_tokens_per_s",
            "slowest_stream_tokens_per_s": "decode.slowest_stream_tokens_per_s",
            "rolling_10s_min_tokens": "decode.rolling_10s_min_tokens",
            "itl_p99_ms": "decode.itl_p99_ms",
            "tokens_per_step": "decode.tokens_per_step",
            "ms_per_step": "decode.ms_per_step",
        },
        "cold_prefill": {
            "status": (
                "measured"
                if any(arm["cold_prefill_valid_n"] > 0 for cell in cells_out for arm in cell["arms"].values())
                else "missing"
            ),
            "cold_prefill_tokens_per_s": "prefill.cold_prefill_tokens_per_s",
            "excluded_cached_or_truncated": sum(
                arm["cold_prefill_excluded_cached_or_truncated"] for cell in cells_out for arm in cell["arms"].values()
            ),
        },
        "parity": {
            "status": (
                "measured"
                if any(record.get("record_type") == "matched_pair" for record in runtime_records)
                else ("not_run" if (runtime_records or fixture_records) else "missing")
            ),
            "counts": parity,
            "note": "Host fixtures are excluded from runtime parity and timing results; greedy exact token equality and positive-temperature distribution tests are separate verdicts; similar answers are never parity.",
        },
    }
    return {
        "schema": "hm-matched-study-v1",
        "config": config,
        "retention": retention,
        "cells": cells_out,
        "dimensions": dimensions,
        "statistics": {
            "resamples": resamples,
            "seed": seed,
            "method": "deterministic bootstrap percentile of median; spread reports min/max/range/IQR/MAD",
        },
        "config_sha256": sha256_bytes(canonical_json(config).encode("utf-8")),
    }
