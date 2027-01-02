#!/usr/bin/env python3
"""Dev qualification driver for the HALO-12 matched harness.

Runs static/privacy checks, the unit suite, answer-key self-test, schema
export, synthetic greedy and positive-temp studies, diagnostic row-count and
state-mismatch studies, P5 schema/harness support demos, the degraded
matched20-dev bridge sample, and a fake-gateway NemoChonk adapter study.
All raw study records are written private (0700 dirs / 0600 files) under
<outdir>/private and are never copied into the handoff; the public summary and
log contain only counts, verdicts and check names (no token IDs, prompts,
responses, identifiers, request hashes or keyed digests).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from matched_harness import answer_keys, controller_bridge, harness, nemochonk, parity, runner, schema, workloads  # noqa: E402


def _private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _write_public(path: Path, data: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(data, encoding="utf-8")


def _run_command(argv, *, env, timeout=300):
    proc = subprocess.run(argv, capture_output=True, text=True, env=env, timeout=timeout)
    return proc.returncode, proc.stdout, proc.stderr


def _check_record_modes(study_dir: Path) -> dict:
    files = [path for path in study_dir.rglob("*") if path.is_file()]
    dirs = [path for path in study_dir.rglob("*") if path.is_dir()] + [study_dir]
    files_private = all((path.stat().st_mode & 0o077) == 0 for path in files)
    dirs_private = all((path.stat().st_mode & 0o077) == 0 for path in dirs)
    return {"files": len(files), "dirs": len(dirs), "files_private": files_private, "dirs_private": dirs_private}


def _study_checks(summary: dict, study_dir: Path, *, expect_records: int) -> dict:
    counts = summary["dimensions"]["parity"]["counts"]
    emitted_schema_valid = True
    emitted_records_checked = 0
    for directory in ("records", "warmup"):
        for path in sorted((study_dir / directory).glob("*.json")):
            record = json.loads(path.read_text(encoding="utf-8"))
            schema.validate_record(record)
            schema.validate_exported_schema(record)
            emitted_records_checked += 1
    result = {
        "record_count": summary["record_count"],
        "warmup_record_count": summary["warmup_record_count"],
        "all_four_dimensions_present": summary["all_four_dimensions_present"],
        "warmup_included_in_statistics": summary["warmup_included_in_statistics"],
        "counterbalancing": summary["counterbalancing"],
        "draft_state_reset_counts": summary["draft_state_reset_counts"],
        "parity_counts": counts,
        "dimensions": {key: value["status"] for key, value in summary["dimensions"].items()},
        "private_modes": _check_record_modes(study_dir),
        "exported_schema_valid": emitted_schema_valid,
        "exported_schema_records_checked": emitted_records_checked,
    }
    result["checks_ok"] = bool(
        summary["record_count"] == expect_records
        and summary["warmup_included_in_statistics"] is False
        and summary["all_four_dimensions_present"] is True
        and result["private_modes"]["files_private"]
        and result["private_modes"]["dirs_private"]
        and emitted_schema_valid
    )
    return result


def _greedy_study(outdir: Path, tmpdir: str) -> dict:
    config = harness.StudyConfig(
        study_id="halo12-qual-greedy",
        revision=harness.default_synthetic_revision(),
        pairings=runner.ARM_PAIRINGS,
        pair_count=5,
        warmup=True,
        resamples=200,
        synthetic=True,
    )
    study_dir = outdir / "private" / "greedy"
    summary = harness.run_study(config, runner.SyntheticRunner(), outdir=study_dir)
    result = _study_checks(summary, study_dir, expect_records=2 * 12 * 5)
    result["expected_host_fixture"] = 2 * 12 * 5
    fixture_ok = True
    fixture_equality_true = 0
    for path in sorted((study_dir / "records").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if not (
            record["record_type"] == "host_fixture"
            and record["comparison"]["parity_verdict"] == "not_run"
            and record["comparison"]["greedy_exact_match"] is None
            and record["comparison"]["positive_temp"] is None
            and record["extras"].get("fixture_model") is True
            and record["extras"].get("reached_runtime_branches") is False
            and record["extras"].get("timing_measured") is False
            and all(
                record["controls"]["revision"][key] is None
                for key in ("manifest_sha256", "runtime_git_tree_id", "runtime_commit", "base_pin", "base_pin_type", "diff_sha256", "runtime_tree_sha256")
            )
        ):
            fixture_ok = False
        if record["extras"].get("fixture_synthetic_equality") is True:
            fixture_equality_true += 1
    result["fixture_records_ok"] = fixture_ok
    result["fixture_synthetic_equality_true"] = fixture_equality_true
    result["runtime_dimensions_excluded"] = all(
        summary["dimensions"][name]["status"] == "missing" for name in ("ttft", "decode", "cold_prefill")
    )
    result["parity_status"] = summary["dimensions"]["parity"]["status"]
    result["checks_ok"] = bool(
        result["checks_ok"]
        and fixture_ok
        and fixture_equality_true == 2 * 12 * 5
        and result["parity_counts"]["host_fixture"] == 2 * 12 * 5
        and result["parity_counts"]["greedy_exact_match"] == 0
        and result["runtime_dimensions_excluded"]
        and result["parity_status"] == "not_run"
        and result["counterbalancing"]["counterbalanced"] is True
        and result["counterbalancing"]["orders"] == {"AB": 72, "BA": 48}
        and result["warmup_record_count"] == 2 * 12
        and result["draft_state_reset_counts"].get("not_reset", 0) == 0
    )
    return result


def _positive_temp_study(outdir: Path, name: str, *, fault=None, expect_verdict: str) -> dict:
    spec = parity.pre_register_positive_temp(
        f"halo12-qual-{name}",
        64,
        812358,
        alpha=0.01,
        equivalence_margin=0.3,
        permutations=100,
        bootstrap=100,
        temperature=0.7,
        top_p=0.95,
        sampler="synthetic-categorical",
    )
    sampling = runner.SamplingConfig.positive_temp(
        temperature=0.7, top_p=0.95, seed=812358, sampler="synthetic-categorical"
    )
    config = harness.StudyConfig(
        study_id=f"halo12-qual-{name}",
        revision=harness.default_synthetic_revision(),
        workload_ids=("coding_merge_spans",),
        pairings=(("drafting_off", "suffix_only"),),
        pair_count=5,
        warmup=True,
        sampling_mode="positive_temp",
        positive_temp_spec=spec,
        sampling=sampling,
        resamples=100,
        synthetic=True,
    )
    study_dir = outdir / "private" / name
    faults = {"suffix_only": fault} if fault else None
    summary = harness.run_study(config, runner.SyntheticRunner(faults=faults), outdir=study_dir)
    result = _study_checks(summary, study_dir, expect_records=5)
    counts = result["parity_counts"]
    probe_verdicts = []
    fixture_ok = True
    for path in sorted((study_dir / "records").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        if not (
            record["record_type"] == "host_fixture"
            and record["comparison"]["parity_verdict"] == "not_run"
            and record["comparison"]["positive_temp"] is None
            and record["extras"].get("fixture_model") is True
            and record["extras"].get("timing_measured") is False
        ):
            fixture_ok = False
        probe_verdicts.append(record["extras"]["fixture_synthetic_probe"]["verdict"])
    schedule = json.loads((study_dir / "schedule.json").read_text(encoding="utf-8"))["schedule"]
    seed_values = []
    for entry in schedule:
        seed_values.extend(entry["positive_temp_seeds"]["A"])
        seed_values.extend(entry["positive_temp_seeds"]["B"])
    sample_fresh_refs = []
    sample_reset_ok = True
    sample_binding_ok = True
    sample_seed_distinct = True
    for path in sorted((study_dir / "records").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        for label in ("A", "B"):
            evidence = record["extras"]["sides"][label].get("positive_temp_sample_evidence", [])
            for item in evidence:
                sample_fresh_refs.append(item.get("fresh_launch_ref"))
                if not item.get("reset_confirmed"):
                    sample_reset_ok = False
                if item.get("binding_errors"):
                    sample_binding_ok = False
            seeds = record["extras"]["sides"][label].get("positive_temp_seeds", [])
            if len(set(seeds)) != len(seeds):
                sample_seed_distinct = False
        if record["extras"]["fixture_synthetic_probe"]["details"].get("equivalence_established") is not False:
            fixture_ok = False
    result["fixture_records_ok"] = fixture_ok
    result["fixture_synthetic_probe_verdicts"] = sorted(set(probe_verdicts))
    result["expect_verdict"] = expect_verdict
    result["seeds_distinct_across_schedule"] = len(set(seed_values)) == len(seed_values)
    result["sample_fresh_refs_distinct"] = len(set(sample_fresh_refs)) == len(sample_fresh_refs) and bool(sample_fresh_refs)
    result["sample_reset_confirmed_all"] = sample_reset_ok
    result["sample_binding_ok"] = sample_binding_ok
    result["sample_seed_distinct_per_side"] = sample_seed_distinct
    result["runtime_dimensions_excluded"] = all(
        summary["dimensions"][name]["status"] == "missing" for name in ("ttft", "decode", "cold_prefill")
    )
    result["checks_ok"] = bool(
        result["checks_ok"]
        and fixture_ok
        and counts["host_fixture"] == 5
        and counts["equivalence_established"] == 0
        and counts["greedy_exact_match"] == 0
        and all(verdict == expect_verdict for verdict in probe_verdicts)
        and result["seeds_distinct_across_schedule"]
        and result["sample_fresh_refs_distinct"]
        and result["sample_reset_confirmed_all"]
        and result["sample_binding_ok"]
        and result["sample_seed_distinct_per_side"]
        and result["runtime_dimensions_excluded"]
        and summary["dimensions"]["parity"]["status"] == "not_run"
    )
    return result


def _diagnostic_boundary_study(outdir: Path) -> dict:
    config = harness.StudyConfig(
        study_id="halo12-qual-diagnostic-boundaries",
        revision=harness.default_synthetic_revision(),
        study_kind="verify_row_count_diagnostic",
        diagnostic_pairs=((1, 2), (16, 17), (32, 33), (48, 65), (4, 8)),
        workload_ids=("coding_merge_spans",),
        pair_count=5,
        warmup=True,
        resamples=100,
        synthetic=True,
    )
    study_dir = outdir / "private" / "diagnostic-boundaries"
    summary = harness.run_study(config, runner.SyntheticRunner(), outdir=study_dir)
    result = _study_checks(summary, study_dir, expect_records=25)
    classes = {}
    for path in sorted((study_dir / "records").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        fixture = record["extras"]["fixture_synthetic_comparison"]
        key = f"{fixture['divergence']['class']}:{fixture['divergence']['confidence']}"
        classes[key] = classes.get(key, 0) + 1
    result["divergence_classes"] = classes
    result["checks_ok"] = bool(
        result["checks_ok"]
        and result["parity_counts"]["host_fixture"] == 25
        and result["parity_counts"]["greedy_exact_match"] == 0
        and classes.get("arithmetic:proven") == 20
        and classes.get("undetermined:unverified") == 5
    )
    return result


def _diagnostic_state_study(outdir: Path) -> dict:
    config = harness.StudyConfig(
        study_id="halo12-qual-diagnostic-state",
        revision=harness.default_synthetic_revision(),
        study_kind="verify_row_count_diagnostic",
        diagnostic_pairs=((129, 130),),
        diagnostic_overrides={
            "B": {
                "scenario": "state_mismatch",
                "verify_count": 200,
                "rejected_count": 1,
                "journal_restore_count": 1,
                "diverge_at": 4,
            }
        },
        workload_ids=("coding_merge_spans",),
        pair_count=5,
        warmup=True,
        resamples=100,
        synthetic=True,
    )
    study_dir = outdir / "private" / "diagnostic-state"
    summary = harness.run_study(config, runner.SyntheticRunner(), outdir=study_dir)
    result = _study_checks(summary, study_dir, expect_records=5)
    state_ok = True
    rollback_absent = True
    accounting_ok = True
    for path in sorted((study_dir / "records").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        comparison = record["extras"]["fixture_synthetic_comparison"]
        evidence = comparison["divergence"]["evidence"]
        if not (
            comparison["divergence"]["class"] == "state_restoration"
            and comparison["divergence"]["confidence"] == "proven"
            and comparison["first_divergent_index"] == 4
            and evidence["state_hash"]["equal"] is False
        ):
            state_ok = False
        if "rollback_clobber_condition" in evidence:
            rollback_absent = False
        b_accounting = evidence["rollback_accounting"]["B"]
        if not (b_accounting["verify_count"] == 200 and b_accounting["rejected_count"] == 1 and b_accounting["journal_restore_count"] == 1):
            accounting_ok = False
    result["state_restoration_proven"] = state_ok
    result["rollback_clobber_claim_absent"] = rollback_absent
    result["rollback_accounting_recorded"] = accounting_ok
    result["checks_ok"] = bool(result["checks_ok"] and state_ok and rollback_absent and accounting_ok)
    return result


def _p5_studies(outdir: Path) -> dict:
    cold_config = harness.StudyConfig(
        study_id="halo12-qual-p5-cold",
        revision=harness.default_synthetic_revision(),
        workload_ids=("prefill_cold_131072",),
        pairings=(("drafting_off", "suffix_only"),),
        pair_count=5,
        warmup=True,
        resamples=100,
        synthetic=True,
    )
    cold_dir = outdir / "private" / "p5-cold"
    cold_summary = harness.run_study(cold_config, runner.SyntheticRunner(), outdir=cold_dir)
    cold_result = _study_checks(cold_summary, cold_dir, expect_records=5)
    cold_ok = True
    cold_file_ok = True
    expected_cold_file = cold_dir / "workloads" / "prefill_cold_131072.prompt.json"
    if not expected_cold_file.exists():
        cold_file_ok = False
    else:
        raw_bytes = expected_cold_file.read_bytes()
        parsed = json.loads(raw_bytes.decode("utf-8"))
        cold_workload = workloads.build_prefill_cold_workload(131072)
        if not (
            hashlib.sha256(raw_bytes).hexdigest() == cold_workload.prompt_token_ids_file_sha256
            and isinstance(parsed, list)
            and len(parsed) == 131072
            and schema.sha256_token_ids(parsed) == cold_workload.prompt_sha256
        ):
            cold_file_ok = False
    for path in sorted((cold_dir / "records").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        workload = record["workload"]
        file_evidence = record["extras"].get("prompt_files", {}).get("prefill_cold_131072", {})
        if not (
            record["record_type"] == "host_fixture"
            and record["comparison"]["parity_verdict"] == "not_run"
            and record["comparison"]["greedy_exact_match"] is None
            and workload["kind"] == "prefill_cold"
            and workload["prompt_token_ids"] is None
            and workload["prompt_token_count"] == 131072
            and isinstance(workload["prompt_token_ids_file"], str)
            and workload["prompt_token_ids_file_sha256"]
            and file_evidence.get("digest_verified") is True
            and file_evidence.get("token_count") == 131072
            and file_evidence.get("path") == "workloads/prefill_cold_131072.prompt.json"
            and record["controls"]["cache_state"]["prefix_cache"] == "cold"
            and record["sides"]["A"]["prompt_tokens_consumed"] == 131072
            and record["sides"]["B"]["prompt_tokens_consumed"] == 131072
            and record["sides"]["A"]["truncated_input"] is False
            and record["sides"]["B"]["truncated_input"] is False
            and record["sides"]["A"]["answer_key_match"] is False
            and record["extras"]["p5_target_evaluation"]["A"]["within_target"] is True
        ):
            cold_ok = False
        for label in ("A", "B"):
            performance = record["extras"]["sides"][label]["performance"]
            if not (
                performance["prefill"]["cached_tokens"] == 0
                and performance["prefill"]["prefill_truncated"] is False
                and performance["prefill"]["cold_prefill_tokens_per_s"] is not None
            ):
                cold_ok = False
    cold_result["file_backed_and_keyed_ok"] = cold_ok
    cold_result["private_prompt_file_verified"] = cold_file_ok
    cold_result["cold_prefill_dimension"] = cold_summary["dimensions"]["cold_prefill"]["status"]
    cold_result["runtime_dimensions_excluded"] = all(
        cold_summary["dimensions"][name]["status"] == "missing" for name in ("ttft", "decode", "cold_prefill")
    )
    cold_result["checks_ok"] = bool(
        cold_result["checks_ok"]
        and cold_ok
        and cold_file_ok
        and cold_summary["dimensions"]["parity"]["status"] == "not_run"
        and cold_result["runtime_dimensions_excluded"]
    )
    warm_config = harness.StudyConfig(
        study_id="halo12-qual-p5-warm",
        revision=harness.default_synthetic_revision(),
        workload_ids=("tool_return_warm_8192",),
        pairings=(("drafting_off", "suffix_only"),),
        cache_state={"prefix_cache": "warm_prefix_hit", "warm_prefix_tokens": 4096, "cold_evidence": ""},
        cache_details={"guarded_path": True, "verified_prefix_cache_hit": True},
        pair_count=5,
        warmup=True,
        resamples=100,
        synthetic=True,
    )
    warm_dir = outdir / "private" / "p5-warm"
    warm_summary = harness.run_study(warm_config, runner.SyntheticRunner(), outdir=warm_dir)
    warm_result = _study_checks(warm_summary, warm_dir, expect_records=5)
    warm_ok = True
    warm_file_ok = True
    expected_warm_file = warm_dir / "workloads" / "tool_return_warm_8192.prompt.json"
    if not expected_warm_file.exists():
        warm_file_ok = False
    else:
        raw_bytes = expected_warm_file.read_bytes()
        parsed = json.loads(raw_bytes.decode("utf-8"))
        warm_workload = workloads.build_tool_return_warm_workload(8192, 4096)
        if not (
            hashlib.sha256(raw_bytes).hexdigest() == warm_workload.prompt_token_ids_file_sha256
            and isinstance(parsed, list)
            and len(parsed) == 8192
            and schema.sha256_token_ids(parsed) == warm_workload.prompt_sha256
        ):
            warm_file_ok = False
    for path in sorted((warm_dir / "records").glob("*.json")):
        record = json.loads(path.read_text(encoding="utf-8"))
        file_evidence = record["extras"].get("prompt_files", {}).get("tool_return_warm_8192", {})
        if not (
            record["record_type"] == "host_fixture"
            and record["comparison"]["parity_verdict"] == "not_run"
            and record["comparison"]["greedy_exact_match"] is None
            and record["workload"]["kind"] == "tool_return_warm"
            and file_evidence.get("digest_verified") is True
            and file_evidence.get("token_count") == 8192
            and file_evidence.get("path") == "workloads/tool_return_warm_8192.prompt.json"
            and record["controls"]["cache_state"]["prefix_cache"] == "warm_prefix_hit"
        ):
            warm_ok = False
        for label in ("A", "B"):
            if record["sides"][label]["prompt_tokens_consumed"] != 8192:
                warm_ok = False
            performance = record["extras"]["sides"][label]["performance"]
            if not (
                performance["prefill"]["cached_tokens"] == 4096
                and performance["prefill"]["cold_prefill_tokens_per_s"] is None
                and performance["ttft"]["cold_ms"] is None
                and record["sides"][label]["first_visible_ms"] is not None
                and record["sides"][label]["first_visible_ms"] < 500
            ):
                warm_ok = False
    warm_result["warm_prefix_not_counted_as_cold_ok"] = warm_ok
    warm_result["private_prompt_file_verified"] = warm_file_ok
    warm_result["cold_prefill_dimension"] = warm_summary["dimensions"]["cold_prefill"]["status"]
    warm_result["runtime_dimensions_excluded"] = all(
        warm_summary["dimensions"][name]["status"] == "missing" for name in ("ttft", "decode", "cold_prefill")
    )
    warm_result["checks_ok"] = bool(
        warm_result["checks_ok"]
        and warm_ok
        and warm_file_ok
        and warm_summary["dimensions"]["parity"]["status"] == "not_run"
        and warm_result["cold_prefill_dimension"] != "measured"
        and warm_result["runtime_dimensions_excluded"]
    )
    return {"prefill_cold": cold_result, "tool_return_warm": warm_result, "support_only_not_cleared": True}


def _bridge_sample(outdir: Path) -> dict:
    workload = workloads.workload_by_id("coding_merge_spans")
    summary = {
        "schema": "hm-matched-v2",
        "left": {"arm": "ref", "kind": "code", "width": 1, "temperature": 0.0, "budget": workload.max_new_tokens},
        "right": {"arm": "nospec", "kind": "code", "width": 1, "temperature": 0.0, "budget": workload.max_new_tokens},
        "counts": {"identical": 0, "token_divergence": 1, "length_divergence": 0, "finish_divergence": 0},
        "requests": [
            {
                "kind": "code",
                "lane": 0,
                "prompt_count": len(workload.prompt_token_ids),
                "baseline_output": 5,
                "baseline_finish": "stop",
                "candidate_output": 7,
                "candidate_finish": "stop",
                "finish_match": True,
                "result": "token_divergence",
                "first_divergent_index": 2,
                "first_divergent_ordinal": 3,
            }
        ],
    }
    bridge = controller_bridge.Matched20Bridge(
        revision={
            "manifest_sha256": "0" * 64,
            "runtime_git_tree_id": "0" * 40,
            "runtime_commit": None,
            "base_pin": "0" * 40,
            "base_pin_type": "unknown",
            "diff_sha256": "0" * 64,
            "runtime_tree_sha256": None,
            "overlay": "unrecorded",
        },
    )
    records = bridge.degrade_summary(summary, workload=workload, pair_id_prefix="F-qual-bridge", pair_index=0)
    record = records[0]
    schema.validate_record(record)
    schema.validate_exported_schema(record)
    gaps = [gap["code"] for gap in bridge.capabilities()["gaps"]]
    rejections = {}
    for name, arm_a, arm_b, width in (
        ("width_2", "nospec", "ref", 2),
        ("width_1_ref_max8", "ref", "max8", 1),
        ("width_4_ref_k8", "ref", "k8", 4),
        ("reversed_width1", "nospec", "ref", 1),
    ):
        bad = json.loads(json.dumps(summary))
        bad["left"]["arm"] = arm_a
        bad["right"]["arm"] = arm_b
        bad["left"]["width"] = width
        bad["right"]["width"] = width
        try:
            bridge.degrade_summary(bad, workload=workload, pair_id_prefix=f"F-qual-{name}", pair_index=0)
            rejections[name] = "not_rejected"
        except controller_bridge.ControllerInterfaceGap as exc:
            rejections[name] = exc.code
    bad = json.loads(json.dumps(summary))
    bad["right"]["temperature"] = 0.7
    try:
        bridge.degrade_summary(bad, workload=workload, pair_id_prefix="F-qual-nongreedy-right", pair_index=0)
        rejections["non_greedy_right"] = "not_rejected"
    except controller_bridge.ControllerInterfaceGap as exc:
        rejections["non_greedy_right"] = exc.code
    bad = json.loads(json.dumps(summary))
    bad["requests"].append(json.loads(json.dumps(bad["requests"][0])))
    try:
        bridge.degrade_summary(bad, workload=workload, pair_id_prefix="F-qual-duplicate-lane", pair_index=0)
        rejections["duplicate_lane"] = "not_rejected"
    except controller_bridge.ControllerInterfaceGap as exc:
        rejections["duplicate_lane"] = exc.code
    bad = json.loads(json.dumps(summary))
    bad["requests"][0]["lane"] = 1
    try:
        bridge.degrade_summary(bad, workload=workload, pair_id_prefix="F-qual-missing-lane", pair_index=0)
        rejections["missing_lane"] = "not_rejected"
    except controller_bridge.ControllerInterfaceGap as exc:
        rejections["missing_lane"] = exc.code
    width4 = json.loads(json.dumps(summary))
    width4["left"]["arm"] = "ref"
    width4["right"]["arm"] = "max8"
    width4["left"]["width"] = 4
    width4["right"]["width"] = 4
    width4["requests"] = []
    for lane in range(4):
        width4["requests"].append(
            {
                "kind": "code",
                "lane": lane,
                "prompt_count": len(workload.prompt_token_ids),
                "baseline_output": 5 + lane,
                "baseline_finish": "stop",
                "candidate_output": 7 + lane,
                "candidate_finish": "stop",
                "finish_match": True,
                "result": "token_divergence",
                "first_divergent_index": 2 + lane,
                "first_divergent_ordinal": 3 + lane,
            }
        )
    grouped = bridge.degrade_summary(width4, workload=workload, pair_id_prefix="F-qual-bridge-w4", pair_index=0)
    grouped_ok = bool(
        len(grouped) == 1
        and len(grouped[0]["extras"]["controller_bridge"]["lanes"]) == 4
        and grouped[0]["extras"]["controller_bridge"]["lane_count"] == 4
        and grouped[0]["comparison"]["result"] == "length_divergence"
        and grouped[0]["comparison"]["parity_verdict"] == "incomplete"
    )
    result = {
        "valid": True,
        "record_type": record["record_type"],
        "raw_token_ids_retained": record["sides"]["A"]["raw_token_ids_retained"],
        "comparison_result": record["comparison"]["result"],
        "termination_mismatch": record["comparison"]["termination_mismatch"],
        "positive_temp_null": record["comparison"]["positive_temp"] is None,
        "parity_verdict": record["comparison"]["parity_verdict"],
        "missing_evidence_count": len(record["comparison"]["missing_evidence"]),
        "required_missing_present": all(
            item in record["comparison"]["missing_evidence"]
            for item in ("raw_token_ids", "step_logs", "draft_source", "reset_protocol_unconfirmed", "input_truncated", "keyed_divergence_index")
        ),
        "interface_gap_codes": gaps,
        "contract_rejections": rejections,
        "ordered_arms": record["controls"]["arm_left"] == "ref" and record["controls"]["arm_right"] == "nospec",
        "unknown_controls_present": isinstance(record["extras"]["controller_bridge"].get("unknown_controls"), dict),
        "lanes_grouped_one_record": grouped_ok,
        "controller_review_status": bridge.capabilities()["controller_review_status"],
        "controls_fields_present": all(
            key in record["controls"]
            for key in ("arm_left", "arm_right", "kind", "width", "budget", "temperature", "controller", "reset_evidence")
        ),
    }
    result["checks_ok"] = bool(
        result["valid"]
        and result["record_type"] == "matched_pair"
        and result["raw_token_ids_retained"] is False
        and result["comparison_result"] == "length_divergence"
        and result["termination_mismatch"] is True
        and result["positive_temp_null"]
        and result["parity_verdict"] == "incomplete"
        and result["required_missing_present"]
        and result["controls_fields_present"]
        and result["ordered_arms"]
        and result["unknown_controls_present"]
        and result["lanes_grouped_one_record"]
        and "external controller review gate open" in result["controller_review_status"]
        and rejections
        == {
            "width_2": "unsupported_width",
            "width_1_ref_max8": "unsupported_matched_arm_pair",
            "width_4_ref_k8": "unsupported_matched_arm_pair",
            "reversed_width1": "unsupported_matched_arm_pair",
            "non_greedy_right": "positive_temp_unsupported",
            "duplicate_lane": "lane_coverage_invalid",
            "missing_lane": "lane_coverage_invalid",
        }
    )
    return result


class _FakeGateway:
    def __init__(self, completion):
        self.completion = list(completion)

    def __call__(self, method, path, payload, headers):
        if method == "GET" and path == "/health":
            return 200, {"status": "ok"}
        if method == "GET" and path == "/ready":
            return 200, {"status": "ready", "backend": True, "armor": True, "audio": False}
        if method == "GET" and path == "/v1/models":
            return 200, {"object": "list", "data": [{"id": "nemochonk"}]}
        if method == "POST" and path == "/v1/chat/completions":
            return 200, {"choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]}
        return 404, {"error": "not_found"}


def _nemochonk_study(outdir: Path) -> dict:
    workload = workloads.workload_by_id("coding_merge_spans")
    reference = {"binary": "dev-reference-stub", "revision": "dev-fake", "flags": {"ctx": 4096}}
    completion = [11, 12, 13]
    adapter = nemochonk.NemoChonkRunner(
        model_id="nemochonk",
        served_model="nemochonk",
        kv_pool_pages=4096,
        transport=_FakeGateway(completion),
        reference=reference,
        reference_transport=lambda req: {
            "prompt_token_ids": list(req.prompt_token_ids),
            "prompt_tokens_consumed": len(req.prompt_token_ids),
            "completion_token_ids": list(completion),
            "finish_reason": "stop",
            "text": "answer",
        },
        trace_provider=lambda req, payload: {
            "source": "dev_fake_trace_sink",
            "prompt_token_ids": list(req.prompt_token_ids),
            "completion_token_ids": list(completion),
            "prompt_tokens_consumed": len(req.prompt_token_ids),
        },
        matched_summary_sha256="f" * 64,
        fresh_launch_receipt_ref=lambda req: f"dev-fake-launch:{req.run_id}",
        restoration_receipt_ref=lambda req: f"dev-fake-restoration:{req.run_id}",
        receipt_ref=lambda req: f"dev-fake-receipt:{req.run_id}",
        reset_boundary_confirmed=True,
        reset_receipt_ref=lambda req: f"dev-fake-reset:{req.run_id}",
        observed_env_provider=lambda req: runner.arm_env(req.arm, target="nemochonk"),
        observed_controls_provider=lambda req: {
            "max_new_tokens": req.max_new_tokens,
            "sampling": req.sampling.to_dict(),
            "selectors": dict(req.selectors),
            "revision": dict(req.revision or {}),
            "cache_state": {
                "prefix_cache": req.prefix_cache,
                "warm_prefix_tokens": req.warm_prefix_tokens,
                "cached_tokens": 0,
            },
        },
        invocation="dev fake gateway adapter (no network)",
    )
    config = harness.StudyConfig(
        study_id="halo12-qual-nemochonk",
        revision=harness.default_synthetic_revision(),
        target="nemochonk",
        workload_ids=("coding_merge_spans",),
        pair_count=5,
        warmup=True,
        resamples=100,
        synthetic=True,
    )
    study_dir = outdir / "private" / "nemochonk"
    summary = harness.run_study(config, adapter, outdir=study_dir)
    result = _study_checks(summary, study_dir, expect_records=5)
    record = json.loads(sorted((study_dir / "records").glob("*.json"))[0].read_text(encoding="utf-8"))
    schema.validate_record(record)
    schema.validate_exported_schema(record)
    result["adapter"] = {
        "target": record["target"],
        "record_type": record["record_type"],
        "toggled_setting": record["controls"]["toggled_setting"],
        "identity_architecture": record["extras"]["identity"]["architecture"],
        "split_digests_count": len(record["extras"]["identity"]["split_digests"]),
        "reference_present": "reference" in record["extras"],
        "steps_instrumented": record["sides"]["A"]["steps_instrumented"],
        "missing_step_logs": "step_logs" in record["comparison"]["missing_evidence"],
        "missing_state_hash": "state_hash" in record["comparison"]["missing_evidence"],
        "dev_fake_transport_no_network": True,
    }
    fixture_equality = 0
    fixture_ok = True
    for path in sorted((study_dir / "records").glob("*.json")):
        item = json.loads(path.read_text(encoding="utf-8"))
        if not (
            item["record_type"] == "host_fixture"
            and item["comparison"]["parity_verdict"] == "not_run"
            and item["comparison"]["greedy_exact_match"] is None
            and item["extras"].get("fixture_model") is True
            and item["extras"].get("reached_runtime_branches") is False
            and item["extras"].get("timing_measured") is False
            and all(
                item["controls"]["revision"][key] is None
                for key in ("manifest_sha256", "runtime_git_tree_id", "runtime_commit", "base_pin", "base_pin_type", "diff_sha256", "runtime_tree_sha256")
            )
        ):
            fixture_ok = False
        if item["extras"].get("fixture_synthetic_equality") is True:
            fixture_equality += 1
    result["fixture_records_ok"] = fixture_ok
    result["fixture_synthetic_equality_true"] = fixture_equality
    result["runtime_dimensions_excluded"] = all(
        summary["dimensions"][name]["status"] == "missing" for name in ("ttft", "decode", "cold_prefill")
    )
    result["checks_ok"] = bool(
        result["checks_ok"]
        and fixture_ok
        and fixture_equality == 5
        and result["parity_counts"]["host_fixture"] == 5
        and result["parity_counts"]["greedy_exact_match"] == 0
        and result["runtime_dimensions_excluded"]
        and summary["dimensions"]["parity"]["status"] == "not_run"
        and record["target"] == "nemochonk"
        and record["record_type"] == "host_fixture"
        and record["comparison"]["parity_verdict"] == "not_run"
        and record["extras"]["identity"]["architecture"] == "nemochonk"
        and result["adapter"]["reference_present"]
        and result["adapter"]["steps_instrumented"] is False
        and record["extras"]["binding"]["pair"]["missing"] == []
    )
    return result


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("outdir")
    parser.add_argument("--schema-out", default=str(ROOT / "schema" / "divergence-record-v1.schema.json"))
    parser.add_argument("--tmpdir", default=os.environ.get("TMPDIR"))
    parser.add_argument("--skip-unit-tests", action="store_true")
    args = parser.parse_args(argv)
    outdir = Path(args.outdir).resolve()
    if outdir.exists() and any(outdir.iterdir()):
        print(json.dumps({"error": "outdir must be empty", "outdir": str(outdir)}), file=sys.stderr)
        return 2
    _private_dir(outdir)
    private_root = outdir / "private"
    _private_dir(private_root)
    if not args.tmpdir:
        print(json.dumps({"error": "TMPDIR (private scratch dir) must be set or passed via --tmpdir"}), file=sys.stderr)
        return 2
    tmpdir = Path(args.tmpdir).resolve()
    _private_dir(tmpdir)
    env = dict(os.environ)
    env["TMPDIR"] = str(tmpdir)
    env["PYTHONPATH"] = str(ROOT) + os.pathsep + str(ROOT / "tests")
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    log_lines = []
    checks = {}

    def record(name, payload):
        checks[name] = payload
        if payload.get("unavailable"):
            log_lines.append(f"{name}: SKIP (unavailable: {payload.get('reason') or 'unknown'})")
        else:
            log_lines.append(f"{name}: {'PASS' if payload.get('ok', payload.get('checks_ok', False)) else 'FAIL'}")

    code, out, err = _run_command([sys.executable, str(ROOT / "scripts" / "static_checks.py")], env=env)
    static_payload = json.loads(out) if out.strip() else {"ok": False, "errors": [err[-500:]]}
    record("static_checks", {"ok": bool(code == 0 and static_payload.get("ok")), "files_scanned": static_payload.get("files_scanned"), "errors": static_payload.get("errors", [])})

    code, out, err = _run_command([sys.executable, str(ROOT / "scripts" / "privacy_scan.py"), "--mode", "package"], env=env)
    privacy_payload = json.loads(out) if out.strip() else {"ok": False, "errors": [err[-500:]]}
    record("privacy_scan_package", {"ok": bool(code == 0 and privacy_payload.get("ok")), "files_scanned": privacy_payload.get("files_scanned"), "errors": privacy_payload.get("errors", [])})

    ak_report = answer_keys.self_test_answer_keys()
    if ak_report.get("skipped"):
        record(
            "answer_keys_selftest",
            {
                "ok": True,
                "status": "unavailable",
                "skipped": True,
                "unavailable": True,
                "reason": ak_report.get("reason"),
                "passed": ak_report.get("passed"),
                "tasks": ak_report.get("tasks"),
            },
        )
    else:
        ak_ok = bool(ak_report.get("available", True)) and ak_report.get("passed") == ak_report.get("tasks") and bool(ak_report.get("tasks"))
        record(
            "answer_keys_selftest",
            {
                "ok": ak_ok,
                "status": "passed" if ak_ok else "failed",
                "passed": ak_report.get("passed"),
                "tasks": ak_report.get("tasks"),
            },
        )

    if args.skip_unit_tests:
        record("unit_tests", {"ok": False, "skipped": True})
    else:
        code, out, err = _run_command(
            [sys.executable, "-m", "unittest", "discover", "-s", str(ROOT / "tests"), "-v"],
            env=env,
            timeout=600,
        )
        combined = (err or out).strip().splitlines()
        tail = combined[-6:]
        ran_line = next((line.strip() for line in reversed(combined) if line.startswith("Ran ")), "")
        result_line = next(
            (line.strip() for line in reversed(combined) if line.strip() == "OK" or line.strip().startswith("OK (skipped=")),
            "",
        )
        skipped_match = re.search(r"OK \(skipped=(\d+)\)", result_line)
        skipped = int(skipped_match.group(1)) if skipped_match else 0
        skip_reasons = []
        for line in combined:
            match = re.search(r"\.\.\. skipped (.+)$", line)
            if match:
                reason = match.group(1).strip().strip("'\"")
                if reason not in skip_reasons:
                    skip_reasons.append(reason)
        record(
            "unit_tests",
            {
                "ok": bool(code == 0 and result_line),
                "summary": ran_line,
                "result_line": result_line,
                "skipped": skipped,
                "skip_reasons": skip_reasons,
                "tail": [line for line in tail if "Ran " in line or line.strip().startswith("OK") or "FAILED" in line],
            },
        )

    schema_path = Path(args.schema_out)
    schema_path.parent.mkdir(parents=True, exist_ok=True)
    schema_path.write_text(json.dumps(schema.export_json_schema(), indent=2, sort_keys=True) + "\n", encoding="utf-8")
    try:
        os.chmod(schema_path, 0o644)
    except OSError:
        pass
    schema_sha = hashlib.sha256(schema_path.read_bytes()).hexdigest()
    record("schema_export", {"ok": True, "schema_version": schema.SCHEMA_VERSION, "schema_doc_revision": schema.SCHEMA_DOC_REVISION, "schema_sha256": schema_sha})

    greedy = _greedy_study(private_root, str(tmpdir))
    record("greedy_study", greedy)
    pt_pass = _positive_temp_study(private_root, "positive-temp-pass", expect_verdict="pass")
    record("positive_temp_pass_study", pt_pass)
    pt_bias = _positive_temp_study(
        private_root,
        "positive-temp-bias",
        fault={"positive_temp_weights": [0.05, 0.15, 0.25, 0.55]},
        expect_verdict="fail",
    )
    record("positive_temp_bias_study", pt_bias)
    diag = _diagnostic_boundary_study(private_root)
    record("diagnostic_boundary_study", diag)
    diag_state = _diagnostic_state_study(private_root)
    record("diagnostic_state_study", diag_state)
    p5 = _p5_studies(private_root)
    record("p5_prefill_cold", p5["prefill_cold"])
    record("p5_tool_return_warm", p5["tool_return_warm"])
    bridge = _bridge_sample(private_root)
    record("controller_bridge_sample", bridge)
    nemo = _nemochonk_study(private_root)
    record("nemochonk_adapter_study", nemo)

    ok = all(
        item.get("ok", item.get("checks_ok", False))
        for item in checks.values()
        if not item.get("unavailable")
    )
    skipped_checks = sorted(name for name, item in checks.items() if item.get("unavailable"))
    summary = {
        "ok": ok,
        "harness_version": runner.HARNESS_VERSION,
        "schema_version": schema.SCHEMA_VERSION,
        "schema_doc_revision": schema.SCHEMA_DOC_REVISION,
        "python": sys.version.split()[0],
        "skipped_checks": skipped_checks,
        "host_requirements": {
            "answer_key_bwrap_sandbox": {
                "available": not bool(ak_report.get("skipped")),
                "reason": ak_report.get("reason"),
            }
        },
        "checks": checks,
        "notes": [
            "Dev qualification only: dev-byte-v1 tokenizer, synthetic runner (greedy and positive-temp synthetic studies are host_fixture records with null runtime pins and parity_verdict not_run), and a fake in-process NemoChonk gateway transport (no network, no hardware, no cluster).",
            "Raw qualification study records live under private/ with 0700 dirs and 0600 files and are excluded from the handoff.",
            "P5 prefill_cold/tool_return_warm are schema/harness support demos only; they are not cleared hardware workloads; private prompt files are materialized and verified.",
            "Positive-temperature probes are diagnostic only under rev 05:45Z and never establish parity or distributional equivalence; equivalence_established is false everywhere and the statistical test result is reported separately.",
            "PKT-17 matched harness: exported JSON Schema and semantic validator are aligned to divergence-record/1 rev 05:45Z (draft_source unknown); emitted records are validated against both; host_fixture records are excluded from runtime parity/timing results; fake-transport NemoChonk qualification is host_fixture/not_run; per-arm observed controls/env and globally unique receipts are bound; controller bridge enforces matched kinds/budgets/arms and groups lanes under one invocation; answer-key evaluation runs in verified bwrap isolation with direct network-namespace verification and fails closed/unverified when unavailable.",
            "Host requirement: answer-key Python evaluation needs a working bwrap binary and verified isolation. On hosts without bwrap, production evaluation fails closed (zero passed cases), bwrap-dependent unit tests skip with explicit reasons, and the answer_keys_selftest check is recorded as unavailable/skipped with an explicit reason while the overall qualification can still pass; real failures still fail qualification.",
        ],
    }
    _write_public(outdir / "qualification-summary.json", json.dumps(summary, indent=2, sort_keys=True) + "\n")
    _write_public(outdir / "qualify.log", "\n".join(log_lines + [f"overall: {'PASS' if ok else 'FAIL'}"]) + "\n")
    print(json.dumps({"ok": ok, "outdir": str(outdir), "skipped_checks": skipped_checks, "checks": {name: bool(item.get("ok", item.get("checks_ok", False))) for name, item in checks.items()}}, sort_keys=True))
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
