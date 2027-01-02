"""Shared builders for the matched harness test suite (synthetic fixtures only)."""

from __future__ import annotations

import json
from pathlib import Path

from matched_harness import answer_keys, harness, parity, schema, workloads
from matched_harness.runner import (
    ARM_PAIRINGS,
    SamplingConfig,
    arm_env,
    arm_selectors,
    pair_toggle,
    pair_slug,
)

REV = {
    "manifest_sha256": "a" * 64,
    "runtime_git_tree_id": "e8c43d4220d1ea83fd6a71a505dfc9f10b7ea207",
    "runtime_commit": None,
    "base_pin": "db0143ab" + "0" * 32,
    "base_pin_type": "tree",
    "diff_sha256": "c" * 64,
    "runtime_tree_sha256": "b" * 64,
    "overlay": "dev-test",
}
HOST_REV = {
    "manifest_sha256": None,
    "runtime_git_tree_id": None,
    "runtime_commit": None,
    "base_pin": None,
    "base_pin_type": None,
    "diff_sha256": None,
    "runtime_tree_sha256": None,
    "overlay": "dev-synthetic-fixture",
}
ARTIFACT_SHA = "c" * 64
DEFAULT_PROMPT_COUNT = workloads.load_suite()[0].prompt_token_count
DEFAULT_CACHE_STATE = {
    "prefix_cache": "cold",
    "warm_prefix_tokens": 0,
    "cold_evidence": "test fixture: fresh scope, cached_tokens=0",
}


def greedy_sampling():
    return {"mode": "greedy", "temperature": 0, "top_p": 1, "seed": 0, "sampler": "greedy"}


def make_step(
    step=0,
    committed=(11, 12),
    draft=(11, 12),
    accepted=2,
    rejected=0,
    rollback=False,
    verify_row_count=2,
    verify_count=2,
    rejected_count=0,
    journal_restore_count=0,
    draft_source="suffix_store",
    suffix_store_hits=2,
    kernel_path=None,
    graph_id="graph-a",
    replay_path="draft_verify_commit",
    routing_fingerprint="sha256:aa",
    state_hash_before="hash-before",
    state_hash_after="hash-after",
    t_draft_ms=0.1,
    t_verify_ms=0.2,
    t_rollback_ms=0.0,
    t_commit_ms=0.05,
):
    if kernel_path is None:
        kernel_path = {"gemm": "gemm", "small_gemm": "waves", "moe": "fused_dedup", "attention": "prefill_paired_qkv"}
    return {
        "step": step,
        "committed_token_ids": list(committed),
        "draft_token_ids": list(draft),
        "draft_accepted": accepted,
        "draft_rejected": rejected,
        "rollback": rollback,
        "verify_row_count": verify_row_count,
        "verify_count": verify_count,
        "rejected_count": rejected_count,
        "journal_restore_count": journal_restore_count,
        "draft_source": draft_source,
        "suffix_store_hits": suffix_store_hits,
        "kernel_path": dict(kernel_path),
        "graph_id": graph_id,
        "replay_path": replay_path,
        "routing_fingerprint": routing_fingerprint,
        "state_hash_before": state_hash_before,
        "state_hash_after": state_hash_after,
        "t_draft_ms": t_draft_ms,
        "t_verify_ms": t_verify_ms,
        "t_rollback_ms": t_rollback_ms,
        "t_commit_ms": t_commit_ms,
    }


def make_side(
    label="drafting_off",
    run_id="run-1",
    tokens=(11, 12, 13),
    raw_retained=True,
    text="answer",
    stop_reason="eos",
    tokens_committed=None,
    prompt_tokens_consumed=None,
    truncated_input=False,
    answer_key_match=None,
    truncated=False,
    reasoning_only=False,
    first_visible_ms=10.0,
    steps=None,
    steps_instrumented=False,
    artifact_path="artifacts/run-1.json",
    artifact_sha=ARTIFACT_SHA,
    sampling=None,
    started_at="2026-12-31T00:00:00.000000Z",
    ended_at="2026-12-31T00:00:01.000000Z",
):
    if tokens_committed is None:
        tokens_committed = len(tokens) if raw_retained else 0
    if prompt_tokens_consumed is None:
        prompt_tokens_consumed = DEFAULT_PROMPT_COUNT
    return {
        "label": label,
        "run_id": run_id,
        "started_at": started_at,
        "ended_at": ended_at,
        "sampling": dict(sampling or greedy_sampling()),
        "tokens": list(tokens) if raw_retained else None,
        "raw_token_ids_retained": bool(raw_retained),
        "text": text,
        "stop_reason": stop_reason,
        "tokens_committed": tokens_committed,
        "prompt_tokens_consumed": prompt_tokens_consumed,
        "truncated_input": bool(truncated_input),
        "answer_key_match": answer_key_match,
        "truncated": bool(truncated),
        "reasoning_only": bool(reasoning_only),
        "first_visible_ms": first_visible_ms,
        "steps_instrumented": bool(steps_instrumented),
        "steps": steps,
        "artifact_path": artifact_path,
        "artifact_sha256": artifact_sha,
    }


def make_controls(
    arm_a="drafting_off",
    arm_b="suffix_only",
    *,
    pair_index=0,
    order="AB",
    counterbalanced=True,
    toggled=None,
    reset=None,
    cache_state=None,
    selectors_a=None,
    selectors_b=None,
    kind="code",
    width=1,
    budget=512,
    temperature=0.0,
    controller=None,
    reset_evidence=None,
    synthetic=False,
    per_step_draft_source_logged=None,
):
    if toggled is None:
        toggled = pair_toggle(arm_a, arm_b)
    if selectors_a is None:
        selectors_a = arm_selectors(arm_a)
    if selectors_b is None:
        selectors_b = arm_selectors(arm_b)
    if reset is None:
        reset = {"suffix_store": "cleared", "template_history": "reset", "scope_key": "scope-1"}
    if cache_state is None:
        cache_state = dict(DEFAULT_CACHE_STATE)
    if controller is None:
        controller = {
            "invocation": "synthetic-runner" if synthetic else "test-runner",
            "receipt_ref": "synthetic-receipt:test" if synthetic else "receipt:test",
            "matched_summary_sha256": None if synthetic else "d" * 64,
            "fresh_launch_ref": "synthetic-launch:test" if synthetic else "launch:test",
            "restoration_receipt_ref": "synthetic-restoration:test" if synthetic else "restoration:test",
        }
    if reset_evidence is None:
        if per_step_draft_source_logged is None:
            per_step_draft_source_logged = False
        reset_evidence = {
            "mechanism": "fresh isolated scope per side and run; suffix store cleared; template history reset",
            "observed_result": "suffix_store=cleared; template_history=reset; scope_key=scope-1",
            "per_step_draft_source_logged": bool(per_step_draft_source_logged),
        }
    return {
        "toggled_setting": toggled,
        "arm_left": arm_a,
        "arm_right": arm_b,
        "kind": kind,
        "width": width,
        "budget": budget,
        "temperature": temperature,
        "pair_index": pair_index,
        "order": order,
        "counterbalanced": bool(counterbalanced),
        "revision": dict(HOST_REV if synthetic else REV),
        "mode_selectors": {"A": dict(selectors_a), "B": dict(selectors_b)},
        "draft_state_reset": dict(reset),
        "cache_state": dict(cache_state),
        "controller": dict(controller),
        "reset_evidence": dict(reset_evidence),
    }


def make_record(
    *,
    side_a=None,
    side_b=None,
    controls=None,
    workload=None,
    sampling_mode="greedy",
    instrumentation_a=None,
    instrumentation_b=None,
    positive_temp_spec=None,
    positive_temp_samples=None,
    target="spellbreak",
    track="F",
    author_thread="HALO-12",
    pair_id="F-test-0",
    identity=None,
    synthetic=False,
):
    workload = workload or workloads.load_suite()[0]
    side_a = side_a or make_side(label="drafting_off", run_id="run-a")
    side_b = side_b or make_side(label="suffix_only", run_id="run-b")
    if controls is None:
        temperature = 0.0
        if sampling_mode == "positive_temp":
            temperature = float((positive_temp_spec or {}).get("temperature", 0.7))
        controls = make_controls(
            budget=workload.max_new_tokens,
            kind={"coding": "code", "edits": "edit", "prose": "prose", "prefill_cold": "prefill_cold", "tool_return_warm": "tool_return_warm"}.get(workload.schema_kind, "code"),
            temperature=temperature,
            synthetic=synthetic,
        )
    side_extras_a = {"status": "completed", "performance": {}, "missing_evidence": [], "instrumentation": {}}
    side_extras_b = {"status": "completed", "performance": {}, "missing_evidence": [], "instrumentation": {}}
    if not side_a["raw_token_ids_retained"]:
        side_extras_a["missing_evidence"] = ["raw_token_ids"]
    if not side_b["raw_token_ids_retained"]:
        side_extras_b["missing_evidence"] = ["raw_token_ids"]
    return parity.build_record(
        pair_id=pair_id,
        workload=workload,
        controls=controls,
        side_a=side_a,
        side_b=side_b,
        side_extras_a=side_extras_a,
        side_extras_b=side_extras_b,
        arms={"A": side_a["label"], "B": side_b["label"]},
        pairing=pair_slug("drafting_off", "suffix_only"),
        sampling_mode=sampling_mode,
        target=target,
        track=track,
        author_thread=author_thread,
        identity=identity,
        instrumentation_a=instrumentation_a,
        instrumentation_b=instrumentation_b,
        positive_temp_spec=positive_temp_spec,
        positive_temp_samples=positive_temp_samples,
        synthetic=synthetic,
    )


def study_config(**overrides):
    base = dict(
        study_id="test-study",
        revision=dict(HOST_REV),
        workload_ids=("coding_merge_spans",),
        pairings=(("drafting_off", "suffix_only"),),
        pair_count=5,
        resamples=20,
        synthetic=True,
    )
    base.update(overrides)
    if "revision" not in overrides:
        base["revision"] = dict(HOST_REV if base.get("synthetic", True) else REV)
    if base.get("target") == "nemochonk" and "pairings" not in overrides:
        base["pairings"] = (("native_drafting_off", "reference_runtime"),)
    return harness.StudyConfig(**base)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def require_answer_key_sandbox(testcase):
    available, reason = answer_keys.sandbox_availability()
    if not available:
        testcase.skipTest(reason or "verified bwrap isolation not available")
