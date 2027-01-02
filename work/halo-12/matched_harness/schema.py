"""Divergence-record/1 contract: canonical hashing, validation, JSON Schema.

Field names and semantics follow the shared contract owned by Frieren (HALO-2),
revision 2026-12-31T05:45Z. Track-specific data lives only under ``extras``.
"""

from __future__ import annotations

import hashlib
import json
import math
import re

SCHEMA_VERSION = "divergence-record/1"
SCHEMA_DOC_REVISION = "2026-12-31T05:45Z"
RECORD_TYPES = ("matched_pair", "positive_temp_probe", "host_fixture")
CONTROLLER_KINDS = ("code", "edit", "reason", "prose", "mix", "prefill_cold", "tool_return_warm")
RESULT_KINDS = ("identical", "token_divergence", "length_divergence", "finish_divergence")
CONTROLLER_FIELDS = ("invocation", "receipt_ref", "matched_summary_sha256", "fresh_launch_ref", "restoration_receipt_ref")
RESET_EVIDENCE_FIELDS = ("mechanism", "observed_result", "per_step_draft_source_logged")
REVISION_FIELDS = (
    "manifest_sha256",
    "runtime_git_tree_id",
    "runtime_commit",
    "base_pin",
    "base_pin_type",
    "diff_sha256",
    "runtime_tree_sha256",
    "overlay",
)
HOST_FIXTURE_PINS = (
    "manifest_sha256",
    "runtime_git_tree_id",
    "runtime_commit",
    "base_pin",
    "base_pin_type",
    "diff_sha256",
    "runtime_tree_sha256",
)
BASE_PIN_TYPES = ("commit", "tree", "unknown")
TOKEN_HASH_ALGO = "sha256-json-int-array-v1"
KERNEL_PATH_KEYS = ("gemm", "small_gemm", "moe", "attention")
DRAFT_SOURCES = ("none", "template", "suffix_store", "native_ngram", "learned", "mixed", "unknown")
STRICT_DRAFT_MODES = ("off", "suffix_only", "learned_dspine2_only", "hybrid", "drafting_off", "learned_dspine2_b8")
DRAFT_RESET_SUFFIX_STATES = ("empty", "cleared", "not_reset")
DRAFT_RESET_TEMPLATE_STATES = ("reset", "pinned", "not_reset")

STOP_REASONS = ("eos", "max_tokens", "error", "canceled", "memory_hold")
CLEAN_STOP_REASONS = ("eos", "max_tokens")
FAILED_STOP_REASONS = ("error", "canceled", "memory_hold")
SAMPLING_MODES = ("greedy", "positive_temp")
DIVERGENCE_CLASSES = (
    "routing",
    "arithmetic",
    "state_restoration",
    "scheduling",
    "undetermined",
)
CONFIDENCES = ("proven", "suspected", "unverified")
PARITY_VERDICTS = ("established", "failed", "incomplete", "not_run")
POSITIVE_TEMP_VERDICTS = ("pass", "fail", "not_run")
WORKLOAD_KINDS = ("coding", "edits", "prose", "prefill_cold", "tool_return_warm")
PREFIX_CACHE_STATES = ("cold", "warm_prefix_hit")
ORDERS = ("AB", "BA")
TRACKS = ("A", "B", "C", "E", "F")
TARGETS = ("spellbreak", "nemochonk")
NEMOCHONK_TARGET_REVISION = "c6d17ad5429a9aa29b7e0e7808e4c2673e24c2e6"
NEMOCHONK_REQUIRED_IDENTITY = (
    "target_revision",
    "served_model",
    "frozen_commit",
    "frozen_tree",
    "worktree_manifest_sha256",
    "split_manifest_sha256",
    "split_digests",
    "runtime_lib_sha256",
    "worker_sha256",
    "gateway_sha256",
    "architecture",
    "max_context_tokens",
    "kv_pool_pages",
    "text_mode",
    "drafting",
    "drafter_bytes",
    "spec_enabled",
    "vision_enabled",
    "prefix_cache",
    "output_head",
)
NEMOCHONK_OPTIONAL_IDENTITY = ("tokenizer_hash_blake3",)
_NEMO_SECRET_KEYS = ("api_key", "apikey", "authorization", "bearer", "password", "secret", "receipt_key")

_HEX64 = re.compile(r"^[0-9a-f]{64}$")
_HEX40 = re.compile(r"^[0-9a-f]{40}$")
_PAIR_ID = re.compile(r"^[A-Za-z0-9_.:-]{1,120}$")
_MAX_TOKEN_ID = (1 << 63) - 1

STEP_FIELDS = (
    "step",
    "committed_token_ids",
    "draft_token_ids",
    "draft_accepted",
    "draft_rejected",
    "rollback",
    "verify_row_count",
    "verify_count",
    "rejected_count",
    "journal_restore_count",
    "draft_source",
    "suffix_store_hits",
    "kernel_path",
    "graph_id",
    "replay_path",
    "routing_fingerprint",
    "state_hash_before",
    "state_hash_after",
    "t_draft_ms",
    "t_verify_ms",
    "t_rollback_ms",
    "t_commit_ms",
)

TOP_FIELDS = (
    "schema_version",
    "pair_id",
    "track",
    "target",
    "author_thread",
    "record_type",
    "workload",
    "controls",
    "sides",
    "comparison",
    "extras",
)


class RecordError(ValueError):
    """Raised when a divergence record violates the shared contract."""


def canonical_json(value) -> str:
    return json.dumps(
        value,
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=True,
        allow_nan=False,
    )


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_json(value) -> str:
    return sha256_bytes(canonical_json(value).encode("utf-8"))


def sanitize_nonfinite(value):
    """Return (sanitized_value, changed) with non-finite floats replaced by None."""
    changed = False

    def walk(item):
        nonlocal changed
        if isinstance(item, float):
            if not math.isfinite(item):
                changed = True
                return None
            return item
        if isinstance(item, dict):
            return {key: walk(val) for key, val in item.items()}
        if isinstance(item, (list, tuple)):
            return [walk(entry) for entry in item]
        return item

    return walk(value), changed


def nonblocking_missing_evidence(target=None):
    """Missing-evidence markers that do not block an established greedy verdict."""
    allowed = {"runtime_tree_sha256", "truncated_output", "reasoning_only"}
    if target == "nemochonk":
        allowed |= {
            "step_logs",
            "routing_fingerprint",
            "state_hash",
            "logits",
            "draft_source",
            "step_metadata",
        }
    return allowed


def _strict_draft_mode(controls) -> bool:
    for arm in (controls.get("arm_left"), controls.get("arm_right")):
        if isinstance(arm, str) and arm in STRICT_DRAFT_MODES:
            return True
    selectors = controls.get("mode_selectors")
    if isinstance(selectors, dict):
        for selector in selectors.values():
            if not isinstance(selector, dict):
                continue
            for key, value in selector.items():
                lowered_key = str(key).lower()
                if not ("draft" in lowered_key or "mode" in lowered_key or "spec" in lowered_key):
                    continue
                if isinstance(value, str) and value.lower() in STRICT_DRAFT_MODES:
                    return True
    return False


def _has_wire_draft_source(extras, sides) -> bool:
    keys = ("wire_draft_source", "native_sources_raw")

    def has_key(obj):
        if isinstance(obj, dict):
            for key in keys:
                if key in obj and obj[key] is not None:
                    return True
            return any(has_key(value) for value in obj.values())
        if isinstance(obj, list):
            return any(has_key(value) for value in obj)
        return False

    for key in keys:
        if extras.get(key) is not None:
            return True
    if has_key(extras.get("step_meta")):
        return True
    side_extras = extras.get("sides")
    if isinstance(side_extras, dict):
        for side in side_extras.values():
            if not isinstance(side, dict):
                continue
            if has_key(side.get("instrumentation")) or has_key(side):
                return True
    return False


def _need(condition, message):
    if not condition:
        raise RecordError(message)


def _is_int(value) -> bool:
    return type(value) is int


def _is_num(value) -> bool:
    return type(value) in (int, float) and not isinstance(value, bool)


def _hex64(value, label):
    _need(isinstance(value, str) and bool(_HEX64.fullmatch(value)), f"{label} must be 64 lowercase hex")
    return value


def _int(value, label, low=None, high=None):
    _need(_is_int(value), f"{label} must be an integer")
    if low is not None:
        _need(value >= low, f"{label} is below {low}")
    if high is not None:
        _need(value <= high, f"{label} exceeds {high}")
    return value


def _num(value, label, low=None):
    _need(_is_num(value) and value == value and value not in (float("inf"), float("-inf")), f"{label} must be finite")
    if low is not None:
        _need(value >= low, f"{label} is below {low}")
    return value


def validate_token_ids(value, label="token ids", *, allow_empty=True):
    _need(isinstance(value, list), f"{label} must be a list")
    if not allow_empty:
        _need(bool(value), f"{label} must not be empty")
    for index, token in enumerate(value):
        _need(
            _is_int(token) and 0 <= token <= _MAX_TOKEN_ID,
            f"{label}[{index}] must be a non-negative 63-bit integer",
        )
    return value


def sha256_token_ids(ids) -> str:
    """Canonical hash over a token-id sequence (compact JSON int array)."""
    validate_token_ids(ids)
    return sha256_bytes(canonical_json(list(ids)).encode("utf-8"))


def validate_single_toggle(selectors_a: dict, selectors_b: dict, toggled_setting: str):
    _need(isinstance(selectors_a, dict) and isinstance(selectors_b, dict), "mode_selectors must be objects")
    _need(isinstance(toggled_setting, str) and bool(toggled_setting), "toggled_setting must be a non-empty string")
    _need(set(selectors_a) == set(selectors_b), "mode selectors must have identical keys")
    for key, value in selectors_a.items():
        _need(isinstance(key, str) and key, "mode selector keys must be non-empty strings")
        for item in (value, selectors_b[key]):
            _need(
                item is None or type(item) in (str, int, float, bool),
                f"mode selector {key} must be a JSON scalar or null",
            )
    changed = sorted(key for key in selectors_a if selectors_a[key] != selectors_b[key])
    _need(
        changed == [toggled_setting],
        f"exactly one setting must differ and match toggled_setting; changed={changed}",
    )


def _validate_workload(workload):
    _need(isinstance(workload, dict), "workload must be an object")
    required = {
        "id",
        "kind",
        "prompt_sha256",
        "prompt_token_ids",
        "prompt_token_count",
        "prompt_token_ids_file",
        "prompt_token_ids_file_sha256",
        "max_new_tokens",
        "answer_key_id",
        "answer_key_sha256",
    }
    _need(set(workload) == required, "workload fields must match the contract")
    _need(isinstance(workload["id"], str) and bool(workload["id"]), "workload.id must be non-empty")
    _need(workload["kind"] in WORKLOAD_KINDS, "workload.kind is not supported")
    _hex64(workload["prompt_sha256"], "workload.prompt_sha256")
    _int(workload["prompt_token_count"], "workload.prompt_token_count", 1, 1 << 30)
    file_ref = workload["prompt_token_ids_file"]
    file_sha = workload["prompt_token_ids_file_sha256"]
    inline = workload["prompt_token_ids"]
    if file_ref is None and file_sha is None:
        validate_token_ids(inline, "workload.prompt_token_ids", allow_empty=False)
        _need(
            workload["prompt_token_count"] == len(inline),
            "workload.prompt_token_count must equal inline prompt_token_ids length",
        )
        _need(
            workload["prompt_sha256"] == sha256_token_ids(inline),
            "workload.prompt_sha256 does not match prompt_token_ids",
        )
    else:
        _need(isinstance(file_ref, str) and bool(file_ref), "workload.prompt_token_ids_file must be a non-empty string")
        _hex64(file_sha, "workload.prompt_token_ids_file_sha256")
        _need(inline is None, "workload.prompt_token_ids must be null when a prompt_token_ids_file is used")
    _int(workload["max_new_tokens"], "workload.max_new_tokens", 1, 1 << 20)
    _need(isinstance(workload["answer_key_id"], str) and bool(workload["answer_key_id"]), "answer_key_id required")
    _hex64(workload["answer_key_sha256"], "workload.answer_key_sha256")


def validate_cache_state(cache_state, workload_kind=None):
    _need(isinstance(cache_state, dict), "controls.cache_state must be an object")
    _need(
        set(cache_state) == {"prefix_cache", "warm_prefix_tokens", "cold_evidence"},
        "controls.cache_state fields must be prefix_cache, warm_prefix_tokens, cold_evidence",
    )
    _need(cache_state["prefix_cache"] in PREFIX_CACHE_STATES, "controls.cache_state.prefix_cache is not supported")
    _int(cache_state["warm_prefix_tokens"], "controls.cache_state.warm_prefix_tokens", 0)
    _need(isinstance(cache_state["cold_evidence"], str), "controls.cache_state.cold_evidence must be a string")
    if cache_state["prefix_cache"] == "cold":
        _need(cache_state["warm_prefix_tokens"] == 0, "cold prefix cache requires warm_prefix_tokens == 0")
        _need(bool(cache_state["cold_evidence"]), "cold prefix cache requires cold_evidence")
    else:
        _need(cache_state["warm_prefix_tokens"] >= 1, "warm_prefix_hit requires warm_prefix_tokens >= 1")
    if workload_kind == "prefill_cold":
        _need(cache_state["prefix_cache"] == "cold", "prefill_cold workloads require genuinely cold prefix cache")
    if workload_kind == "tool_return_warm":
        _need(
            cache_state["prefix_cache"] == "warm_prefix_hit",
            "tool_return_warm workloads require a verified warm prefix-cache hit",
        )
    return cache_state


def _validate_revision(revision, record_type=None, extras=None):
    _need(isinstance(revision, dict), "controls.revision must be an object")
    _need(set(revision) == set(REVISION_FIELDS), "controls.revision fields must match the contract")
    _need(isinstance(revision["overlay"], str) and bool(revision["overlay"]), "controls.revision.overlay required")
    if record_type == "host_fixture":
        for key in HOST_FIXTURE_PINS:
            _need(revision[key] is None, f"host_fixture controls.revision.{key} must be null")
        return revision
    _hex64(revision["manifest_sha256"], "controls.revision.manifest_sha256")
    _need(
        isinstance(revision["runtime_git_tree_id"], str) and bool(_HEX40.fullmatch(revision["runtime_git_tree_id"])),
        "controls.revision.runtime_git_tree_id must be a 40-hex Git tree id",
    )
    if revision["runtime_commit"] is not None:
        _need(
            isinstance(revision["runtime_commit"], str) and bool(_HEX40.fullmatch(revision["runtime_commit"])),
            "controls.revision.runtime_commit must be null or a 40-hex commit id",
        )
    _need(revision["base_pin_type"] in BASE_PIN_TYPES, "controls.revision.base_pin_type must be commit, tree or unknown")
    if revision["base_pin_type"] == "unknown":
        _need(
            revision["base_pin"] is None or (isinstance(revision["base_pin"], str) and bool(revision["base_pin"])),
            "controls.revision.base_pin must be null or a non-empty string when unknown",
        )
    else:
        _need(
            isinstance(revision["base_pin"], str) and bool(_HEX40.fullmatch(revision["base_pin"])),
            "controls.revision.base_pin must be a 40-hex object id",
        )
    _hex64(revision["diff_sha256"], "controls.revision.diff_sha256")
    if revision["runtime_tree_sha256"] is not None:
        _hex64(revision["runtime_tree_sha256"], "controls.revision.runtime_tree_sha256")
    return revision

def _validate_controls(controls, workload=None, record_type=None, extras=None, comparison=None):
    _need(isinstance(controls, dict), "controls must be an object")
    required = {
        "toggled_setting",
        "arm_left",
        "arm_right",
        "kind",
        "width",
        "budget",
        "temperature",
        "pair_index",
        "order",
        "counterbalanced",
        "revision",
        "mode_selectors",
        "draft_state_reset",
        "cache_state",
        "controller",
        "reset_evidence",
    }
    _need(set(controls) == required, "controls fields must match the contract")
    for key in ("arm_left", "arm_right"):
        _need(isinstance(controls[key], str) and bool(controls[key]), f"controls.{key} required")
    _need(controls["kind"] in CONTROLLER_KINDS, "controls.kind is not supported")
    _int(controls["width"], "controls.width", 1)
    _int(controls["budget"], "controls.budget", 1)
    _num(controls["temperature"], "controls.temperature", 0)
    if record_type == "matched_pair":
        _need(controls["temperature"] == 0, "matched_pair requires controls.temperature == 0")
    elif record_type == "positive_temp_probe":
        _need(controls["temperature"] > 0, "positive_temp_probe requires controls.temperature > 0")
    _int(controls["pair_index"], "controls.pair_index", 0)
    _need(controls["order"] in ORDERS, "controls.order must be AB or BA")
    _need(type(controls["counterbalanced"]) is bool, "controls.counterbalanced must be bool")
    _validate_revision(controls["revision"], record_type, extras)
    selectors = controls["mode_selectors"]
    _need(
        isinstance(selectors, dict) and set(selectors) == {"A", "B"},
        "controls.mode_selectors must hold verbatim selector objects for sides A and B",
    )
    _need(isinstance(selectors["A"], dict) and selectors["A"], "controls.mode_selectors.A must be non-empty")
    _need(isinstance(selectors["B"], dict) and selectors["B"], "controls.mode_selectors.B must be non-empty")
    validate_single_toggle(selectors["A"], selectors["B"], controls["toggled_setting"])
    reset = controls["draft_state_reset"]
    _need(isinstance(reset, dict), "controls.draft_state_reset must be an object")
    _need(
        set(reset) == {"suffix_store", "template_history", "scope_key"},
        "controls.draft_state_reset fields must be suffix_store, template_history, scope_key",
    )
    _need(
        reset["suffix_store"] in DRAFT_RESET_SUFFIX_STATES,
        "controls.draft_state_reset.suffix_store is not supported",
    )
    _need(
        reset["template_history"] in DRAFT_RESET_TEMPLATE_STATES,
        "controls.draft_state_reset.template_history is not supported",
    )
    _need(
        isinstance(reset["scope_key"], str) and bool(reset["scope_key"]),
        "controls.draft_state_reset.scope_key required",
    )
    validate_cache_state(controls["cache_state"], workload["kind"] if isinstance(workload, dict) else None)
    controller = controls["controller"]
    _need(isinstance(controller, dict), "controls.controller must be an object")
    _need(set(controller) == set(CONTROLLER_FIELDS), "controls.controller fields must match the contract")
    for key in ("invocation", "receipt_ref", "fresh_launch_ref", "restoration_receipt_ref"):
        _need(isinstance(controller[key], str) and bool(controller[key]), f"controls.controller.{key} required")
    summary_sha = controller["matched_summary_sha256"]
    if summary_sha is not None:
        _hex64(summary_sha, "controls.controller.matched_summary_sha256")
    elif record_type == "matched_pair":
        verdict = comparison["parity_verdict"] if isinstance(comparison, dict) else None
        missing = comparison["missing_evidence"] if isinstance(comparison, dict) else []
        _need(
            verdict in ("incomplete", "failed", "not_run") and "matched_summary_sha256" in missing,
            "controls.controller.matched_summary_sha256 required for non-synthetic matched_pair records unless incomplete with matched_summary_sha256 missing evidence",
        )
    reset_evidence = controls["reset_evidence"]
    _need(isinstance(reset_evidence, dict), "controls.reset_evidence must be an object")
    _need(set(reset_evidence) == set(RESET_EVIDENCE_FIELDS), "controls.reset_evidence fields must match the contract")
    for key in ("mechanism", "observed_result"):
        _need(isinstance(reset_evidence[key], str) and bool(reset_evidence[key]), f"controls.reset_evidence.{key} required")
    _need(
        type(reset_evidence["per_step_draft_source_logged"]) is bool,
        "controls.reset_evidence.per_step_draft_source_logged must be bool",
    )
    return controls


def _validate_sampling(sampling):
    _need(isinstance(sampling, dict), "sampling must be an object")
    _need(
        set(sampling) == {"mode", "temperature", "top_p", "seed", "sampler"},
        "sampling fields must match the contract",
    )
    _need(sampling["mode"] in SAMPLING_MODES, "sampling.mode is not supported")
    _num(sampling["temperature"], "sampling.temperature", 0)
    _num(sampling["top_p"], "sampling.top_p", 0)
    _need(0 < sampling["top_p"] <= 1, "sampling.top_p must be in (0, 1]")
    _int(sampling["seed"], "sampling.seed", 0)
    _need(isinstance(sampling["sampler"], str) and bool(sampling["sampler"]), "sampling.sampler required")
    if sampling["mode"] == "greedy":
        _need(sampling["temperature"] == 0, "greedy sampling requires temperature 0")
    else:
        _need(sampling["temperature"] > 0, "positive_temp sampling requires temperature > 0")


def _validate_steps(steps, label):
    _need(isinstance(steps, list), f"{label}.steps must be a list or null")
    for index, step in enumerate(steps):
        _need(isinstance(step, dict), f"{label}.steps[{index}] must be an object")
        _need(set(step) == set(STEP_FIELDS), f"{label}.steps[{index}] fields must match the contract")
        _int(step["step"], f"{label}.steps[{index}].step", 0)
        validate_token_ids(step["committed_token_ids"], f"{label}.steps[{index}].committed_token_ids")
        validate_token_ids(step["draft_token_ids"], f"{label}.steps[{index}].draft_token_ids")
        _int(step["draft_accepted"], f"{label}.steps[{index}].draft_accepted", 0)
        _int(step["draft_rejected"], f"{label}.steps[{index}].draft_rejected", 0)
        _need(type(step["rollback"]) is bool, f"{label}.steps[{index}].rollback must be bool")
        for key in ("verify_row_count", "verify_count", "rejected_count", "journal_restore_count", "suffix_store_hits"):
            _int(step[key], f"{label}.steps[{index}].{key}", 0)
        _need(
            step["draft_source"] in DRAFT_SOURCES,
            f"{label}.steps[{index}].draft_source is not supported",
        )
        kernel_path = step["kernel_path"]
        _need(isinstance(kernel_path, dict), f"{label}.steps[{index}].kernel_path must be an object")
        _need(
            set(kernel_path) == set(KERNEL_PATH_KEYS),
            f"{label}.steps[{index}].kernel_path keys must be {', '.join(KERNEL_PATH_KEYS)}",
        )
        for key in KERNEL_PATH_KEYS:
            _need(
                isinstance(kernel_path[key], str) and bool(kernel_path[key]),
                f"{label}.steps[{index}].kernel_path.{key} must be a non-empty string",
            )
        for key in ("graph_id", "replay_path", "routing_fingerprint", "state_hash_before", "state_hash_after"):
            _need(isinstance(step[key], str), f"{label}.steps[{index}].{key} must be a string")
        for key in ("t_draft_ms", "t_verify_ms", "t_rollback_ms", "t_commit_ms"):
            _num(step[key], f"{label}.steps[{index}].{key}", 0)


def validate_steps(steps, label="steps"):
    _validate_steps(steps, label)
    return steps


def _validate_side(side, label):
    _need(isinstance(side, dict), f"sides.{label} must be an object")
    required = {
        "label",
        "run_id",
        "started_at",
        "ended_at",
        "sampling",
        "tokens",
        "raw_token_ids_retained",
        "text",
        "stop_reason",
        "tokens_committed",
        "prompt_tokens_consumed",
        "truncated_input",
        "answer_key_match",
        "truncated",
        "reasoning_only",
        "first_visible_ms",
        "steps_instrumented",
        "steps",
        "artifact_path",
        "artifact_sha256",
    }
    _need(set(side) == required, f"sides.{label} fields must match the contract")
    _need(isinstance(side["label"], str) and bool(side["label"]), f"sides.{label}.label required")
    _need(isinstance(side["run_id"], str) and bool(side["run_id"]), f"sides.{label}.run_id required")
    for key in ("started_at", "ended_at"):
        _need(isinstance(side[key], str) and bool(side[key]), f"sides.{label}.{key} required")
    _validate_sampling(side["sampling"])
    _need(type(side["raw_token_ids_retained"]) is bool, f"sides.{label}.raw_token_ids_retained must be bool")
    if side["raw_token_ids_retained"]:
        validate_token_ids(side["tokens"], f"sides.{label}.tokens")
    else:
        _need(side["tokens"] is None, f"sides.{label}.tokens must be null when raw IDs are not retained")
    _need(isinstance(side["text"], str), f"sides.{label}.text must be a string")
    _need(side["stop_reason"] in STOP_REASONS, f"sides.{label}.stop_reason is not supported")
    _int(side["tokens_committed"], f"sides.{label}.tokens_committed", 0)
    _int(side["prompt_tokens_consumed"], f"sides.{label}.prompt_tokens_consumed", 0)
    _need(type(side["truncated_input"]) is bool, f"sides.{label}.truncated_input must be bool")
    _need(
        side["answer_key_match"] is None or type(side["answer_key_match"]) is bool,
        f"sides.{label}.answer_key_match must be bool or null",
    )
    _need(type(side["truncated"]) is bool, f"sides.{label}.truncated must be bool")
    _need(type(side["reasoning_only"]) is bool, f"sides.{label}.reasoning_only must be bool")
    if side["first_visible_ms"] is not None:
        _num(side["first_visible_ms"], f"sides.{label}.first_visible_ms", 0)
    _need(type(side["steps_instrumented"]) is bool, f"sides.{label}.steps_instrumented must be bool")
    if side["steps_instrumented"]:
        _validate_steps(side["steps"], f"sides.{label}")
        _need(side["steps"] is not None, f"sides.{label}.steps required when instrumented")
    else:
        _need(side["steps"] is None, f"sides.{label}.steps must be null when not instrumented")
    _need(isinstance(side["artifact_path"], str), f"sides.{label}.artifact_path must be a string")
    _hex64(side["artifact_sha256"], f"sides.{label}.artifact_sha256")


def _validate_positive_temp(block, extras):
    _need(isinstance(block, dict), "comparison.positive_temp must be an object")
    _need(
        set(block) == {"test_id", "n_samples", "seed", "statistic", "threshold", "verdict"},
        "comparison.positive_temp fields must match the contract",
    )
    _need(isinstance(block["test_id"], str) and bool(block["test_id"]), "positive_temp.test_id required")
    _int(block["n_samples"], "positive_temp.n_samples", 0)
    _int(block["seed"], "positive_temp.seed", 0)
    _need(isinstance(block["statistic"], str) and bool(block["statistic"]), "positive_temp.statistic required")
    _need(
        isinstance(block["threshold"], (str, int, float)) and not isinstance(block["threshold"], bool),
        "positive_temp.threshold must be a string or number",
    )
    _need(block["verdict"] in POSITIVE_TEMP_VERDICTS, "positive_temp.verdict is not supported")
    details = extras.get("positive_temp_details")
    if block["verdict"] == "pass":
        _need(isinstance(details, dict), "positive_temp pass requires positive_temp_details in extras")
        _need(type(details.get("equivalence_established")) is bool, "positive_temp_details.equivalence_established required")


def _validate_comparison(comparison, sides, extras, workload, record_type):
    _need(isinstance(comparison, dict), "comparison must be an object")
    required = {
        "greedy_exact_match",
        "first_divergent_index",
        "first_divergent_ordinal",
        "result",
        "termination_mismatch",
        "divergence",
        "positive_temp",
        "parity_verdict",
        "missing_evidence",
    }
    _need(set(comparison) == required, "comparison fields must match the contract")
    _need(
        comparison["greedy_exact_match"] is None or type(comparison["greedy_exact_match"]) is bool,
        "comparison.greedy_exact_match must be bool or null",
    )
    if comparison["first_divergent_index"] is not None:
        _int(comparison["first_divergent_index"], "comparison.first_divergent_index", 0)
    if comparison["first_divergent_ordinal"] is not None:
        _int(comparison["first_divergent_ordinal"], "comparison.first_divergent_ordinal", 1)
    _need(
        comparison["result"] is None or comparison["result"] in RESULT_KINDS,
        "comparison.result is not supported",
    )
    _need(type(comparison["termination_mismatch"]) is bool, "comparison.termination_mismatch must be bool")
    divergence = comparison["divergence"]
    _need(isinstance(divergence, dict), "comparison.divergence must be an object")
    _need(
        set(divergence) == {"index", "token_A", "token_B", "class", "confidence", "evidence"},
        "comparison.divergence fields must match the contract",
    )
    _need(divergence["class"] in DIVERGENCE_CLASSES, "divergence.class is not supported")
    _need(divergence["confidence"] in CONFIDENCES, "divergence.confidence is not supported")
    _need(isinstance(divergence["evidence"], dict), "divergence.evidence must be an object")
    if comparison["first_divergent_index"] is None:
        _need(divergence["index"] is None, "divergence.index must be null without a token divergence")
        _need(divergence["token_A"] is None and divergence["token_B"] is None, "divergence tokens must be null")
    else:
        _need(
            divergence["index"] == comparison["first_divergent_index"],
            "divergence.index must equal first_divergent_index",
        )
        for key in ("token_A", "token_B"):
            _need(
                divergence[key] is None or (_is_int(divergence[key]) and 0 <= divergence[key] <= _MAX_TOKEN_ID),
                f"divergence.{key} must be an int or null",
            )
        _need(comparison["greedy_exact_match"] is False, "token divergence requires greedy_exact_match false")
    if divergence["confidence"] == "proven":
        _need(
            divergence["class"] != "undetermined" and bool(divergence["evidence"]),
            "proven divergence requires a class and cited evidence",
        )
    if record_type in ("matched_pair", "host_fixture"):
        _need(
            comparison["positive_temp"] is None,
            f"{record_type} records require comparison.positive_temp null",
        )
    else:
        _validate_positive_temp(comparison["positive_temp"], extras)
    _need(comparison["parity_verdict"] in PARITY_VERDICTS, "comparison.parity_verdict is not supported")
    _need(
        isinstance(comparison["missing_evidence"], list)
        and all(isinstance(item, str) and item for item in comparison["missing_evidence"]),
        "comparison.missing_evidence must be a list of non-empty strings",
    )
    missing = set(comparison["missing_evidence"])

    a, b = sides["A"], sides["B"]
    prompt_count = workload["prompt_token_count"]
    committed_mismatch = []
    for label, side in (("A", a), ("B", b)):
        if side["prompt_tokens_consumed"] != prompt_count:
            _need(
                side["truncated_input"] is True,
                f"sides.{label}.prompt_tokens_consumed must equal prompt_token_count or set truncated_input true",
            )
        if side["truncated_input"]:
            _need(
                "input_truncated" in missing,
                "truncated_input requires missing_evidence to include input_truncated",
            )
            _need(
                comparison["parity_verdict"] != "established",
                "truncated_input cannot establish parity",
            )
        if side["raw_token_ids_retained"] and side["tokens_committed"] != len(side["tokens"]):
            committed_mismatch.append(label)
    if committed_mismatch:
        _need(
            "tokens_committed_mismatch" in missing,
            "reported tokens_committed differs from retained token count; missing_evidence must include tokens_committed_mismatch",
        )
        _need(
            comparison["parity_verdict"] != "established",
            "tokens_committed mismatch cannot establish parity",
        )
    greedy_modes = a["sampling"]["mode"] == "greedy" and b["sampling"]["mode"] == "greedy"
    pt_modes = a["sampling"]["mode"] == "positive_temp" and b["sampling"]["mode"] == "positive_temp"
    if a["raw_token_ids_retained"] is False or b["raw_token_ids_retained"] is False:
        _need(comparison["greedy_exact_match"] is None, "missing raw token IDs require greedy_exact_match null")
        _need(comparison["first_divergent_index"] is None, "missing raw token IDs require null divergence index")
        _need(comparison["first_divergent_ordinal"] is None, "missing raw token IDs require null divergence ordinal")
        if record_type != "host_fixture":
            _need(comparison["parity_verdict"] == "incomplete", "missing raw token IDs require incomplete parity")
        _need("raw_token_ids" in missing, "missing raw token IDs must be listed in missing_evidence")
        _need(
            comparison["result"] != "token_divergence",
            "token_divergence requires retained raw token IDs on both sides",
        )
        if record_type == "matched_pair":
            _need(
                comparison["result"] in (None, "length_divergence", "finish_divergence"),
                "missing raw token IDs cannot claim identical or token_divergence result",
            )
    if record_type == "host_fixture":
        _need(comparison["positive_temp"] is None, "host_fixture requires comparison.positive_temp null")
        _validate_host_fixture(extras, comparison, sides)
    elif record_type == "matched_pair":
        _need(greedy_modes, "matched_pair records require greedy sampling on both sides")
        _need(comparison["positive_temp"] is None, "matched_pair records require comparison.positive_temp null")
        if comparison["greedy_exact_match"] is None:
            _need(comparison["first_divergent_index"] is None, "missing raw token IDs require null divergence index")
            _need(comparison["first_divergent_ordinal"] is None, "missing raw token IDs require null ordinal")
            _need(
                comparison["result"] in (None, "length_divergence", "finish_divergence"),
                "missing raw token IDs cannot claim identical or token_divergence result",
            )
        if comparison["result"] == "token_divergence":
            _need(
                comparison["first_divergent_index"] is not None,
                "token_divergence requires a raw token divergence index",
            )
        if comparison["result"] == "finish_divergence":
            _need(comparison["termination_mismatch"] is True, "finish_divergence requires termination_mismatch true")
            _need(
                a["stop_reason"] != b["stop_reason"] or a["tokens_committed"] != b["tokens_committed"],
                "finish_divergence requires differing stop_reason or tokens_committed",
            )
            if not (a["raw_token_ids_retained"] and b["raw_token_ids_retained"]):
                _need(comparison["first_divergent_index"] is None, "missing-raw finish_divergence requires null divergence index")
                _need(comparison["first_divergent_ordinal"] is None, "missing-raw finish_divergence requires null ordinal")
                _need(comparison["greedy_exact_match"] is None, "missing-raw finish_divergence requires null greedy_exact_match")
        if comparison["result"] == "length_divergence":
            if a["raw_token_ids_retained"] and b["raw_token_ids_retained"]:
                _need(
                    len(a["tokens"]) != len(b["tokens"]),
                    "length_divergence contradicts equal retained token counts",
                )
                _need(
                    comparison["first_divergent_index"] is not None,
                    "retained length_divergence requires a raw divergence index",
                )
                _need(comparison["first_divergent_ordinal"] is None, "length_divergence has no token ordinal")
                _need(comparison["greedy_exact_match"] is False, "length_divergence requires greedy_exact_match false")
                _need(comparison["termination_mismatch"] is False, "retained length_divergence requires termination_mismatch false")
            else:
                lanes = None
                controller_bridge = extras.get("controller_bridge")
                if isinstance(controller_bridge, dict):
                    lanes = controller_bridge.get("lanes")
                lane_divergence = isinstance(lanes, list) and any(
                    isinstance(lane, dict)
                    and lane.get("baseline_output") is not None
                    and lane.get("candidate_output") is not None
                    and lane.get("baseline_output") != lane.get("candidate_output")
                    for lane in lanes
                )
                counts_differ = a["tokens_committed"] != b["tokens_committed"]
                _need(
                    counts_differ or lane_divergence,
                    "missing-raw length_divergence requires differing tokens_committed or recorded controller_bridge lane length divergence",
                )
                _need(comparison["first_divergent_index"] is None, "missing-raw length_divergence requires null divergence index")
                _need(comparison["first_divergent_ordinal"] is None, "missing-raw length_divergence requires null ordinal")
                _need(comparison["greedy_exact_match"] is None, "missing-raw length_divergence requires null greedy_exact_match")
                _need(comparison["termination_mismatch"] is True, "missing-raw length_divergence requires termination_mismatch true")
        if comparison["greedy_exact_match"] is True:
            _need(comparison["first_divergent_index"] is None, "greedy match cannot have a divergent index")
            _need(comparison["first_divergent_ordinal"] is None, "greedy match cannot have a divergent ordinal")
            _need(comparison["termination_mismatch"] is False, "greedy match cannot have a termination mismatch")
            _need(comparison["result"] == "identical", "greedy match requires result identical")
        if comparison["termination_mismatch"] is True:
            _need(comparison["first_divergent_index"] is None, "termination mismatch must not fabricate a token index")
            _need(comparison["first_divergent_ordinal"] is None, "termination mismatch must not fabricate a token ordinal")
            if comparison["greedy_exact_match"] is not None:
                _need(comparison["result"] == "finish_divergence", "termination mismatch requires result finish_divergence")
        if comparison["first_divergent_index"] is not None:
            _need(comparison["greedy_exact_match"] is False, "token divergence requires greedy_exact_match false")
            _need(
                comparison["result"] in ("token_divergence", "length_divergence"),
                "token divergence requires result token_divergence or length_divergence",
            )
            if comparison["result"] == "token_divergence":
                _need(
                    comparison["first_divergent_ordinal"] == comparison["first_divergent_index"] + 1,
                    "token_divergence requires first_divergent_ordinal == first_divergent_index + 1",
                )
                _need(
                    type(divergence["token_A"]) is int and type(divergence["token_B"]) is int,
                    "token_divergence requires integer token_A and token_B",
                )
            else:
                _need(comparison["first_divergent_ordinal"] is None, "length_divergence has no token ordinal")
                _need(
                    isinstance(divergence["evidence"].get("length_divergence"), dict),
                    "length_divergence requires length_divergence evidence",
                )
        if comparison["first_divergent_index"] is None:
            _need(comparison["first_divergent_ordinal"] is None, "null divergence index requires null ordinal")
    elif record_type == "positive_temp_probe":
        _need(pt_modes, "positive_temp_probe records require positive_temp sampling on both sides")
        _need(comparison["greedy_exact_match"] is None, "positive-temp probe must not claim greedy equality")
        _need(comparison["first_divergent_index"] is None, "positive-temp probe has no greedy divergence index")
        _need(comparison["first_divergent_ordinal"] is None, "positive-temp probe has no greedy ordinal")
        _need(comparison["result"] is None, "positive-temp probe has no matched result")
        _need(comparison["termination_mismatch"] is False, "positive-temp probe has no matched termination comparison")
        _need(
            comparison["parity_verdict"] in ("not_run", "incomplete"),
            "positive-temp probes are diagnostic only and cannot establish or fail parity",
        )
        _need(
            "positive_temp_probe_diagnostic_only" in missing,
            "positive-temp probe requires missing_evidence positive_temp_probe_diagnostic_only",
        )
        details = extras.get("positive_temp_details", {})
        _need(isinstance(details, dict), "positive-temp probe requires positive_temp_details")
        _need(details.get("diagnostic_only") is True, "positive-temp probe requires diagnostic_only true")
        _need(
            details.get("equivalence_established") is False,
            "positive-temp probe cannot establish distributional equivalence before sampled parity clearance",
        )


def _validate_nemochonk_identity(identity, extras, target, controls=None, sides=None, comparison=None, record_type=None):
    if target != "nemochonk":
        return
    synthetic = record_type == "host_fixture"
    if identity is None:
        if synthetic:
            return
        if (
            record_type == "matched_pair"
            and isinstance(comparison, dict)
            and comparison.get("parity_verdict") in ("incomplete", "failed")
            and "identity_missing" in comparison.get("missing_evidence", [])
        ):
            return
        _need(False, "nemochonk records require extras.identity with standardized PKT-03 fields")
    _need(isinstance(identity, dict), "extras.identity must be an object")
    for key in identity:
        lowered = str(key).lower()
        _need(
            not any(part in lowered for part in _NEMO_SECRET_KEYS),
            "extras.identity must never contain credentials or secret material",
        )
    allowed = set(NEMOCHONK_REQUIRED_IDENTITY) | set(NEMOCHONK_OPTIONAL_IDENTITY)
    if not synthetic:
        missing = sorted(set(NEMOCHONK_REQUIRED_IDENTITY) - set(identity))
        _need(not missing, f"nemochonk extras.identity missing standardized fields: {', '.join(missing)}")
        extra = sorted(set(identity) - allowed)
        _need(not extra, f"nemochonk extras.identity has non-standard fields: {', '.join(extra)}")
    if "target_revision" in identity:
        _need(identity["target_revision"] == NEMOCHONK_TARGET_REVISION, "nemochonk identity.target_revision mismatch")
    for key in ("frozen_commit", "frozen_tree"):
        if key in identity:
            _need(
                isinstance(identity[key], str) and bool(_HEX40.fullmatch(identity[key])),
                f"nemochonk identity.{key} must be a 40-hex commit/tree",
            )
    for key in ("worktree_manifest_sha256", "split_manifest_sha256", "runtime_lib_sha256", "worker_sha256", "gateway_sha256"):
        if key in identity:
            _need(
                isinstance(identity[key], str) and bool(_HEX64.fullmatch(identity[key])),
                f"nemochonk identity.{key} must be 64 lowercase hex",
            )
    if "split_digests" in identity:
        digests = identity["split_digests"]
        _need(
            isinstance(digests, list)
            and len(digests) == 6
            and all(isinstance(item, str) and _HEX64.fullmatch(item) for item in digests),
            "nemochonk identity.split_digests must hold six SHA-256 hex values in order",
        )
    if "served_model" in identity:
        _need(isinstance(identity["served_model"], str) and bool(identity["served_model"]), "nemochonk identity.served_model required")
    if "architecture" in identity:
        _need(identity["architecture"] == "nemochonk", "nemochonk identity.architecture must be nemochonk")
    if "max_context_tokens" in identity:
        _need(identity["max_context_tokens"] == 1048576, "nemochonk identity.max_context_tokens must be 1048576")
    if "kv_pool_pages" in identity:
        _need(
            type(identity["kv_pool_pages"]) is int and identity["kv_pool_pages"] >= 0,
            "nemochonk identity.kv_pool_pages must be a non-negative integer",
        )
    if "text_mode" in identity:
        _need(identity["text_mode"] is True, "nemochonk identity.text_mode must be true")
    if "drafting" in identity:
        _need(identity["drafting"] == "off", "nemochonk identity.drafting must be off")
    if "drafter_bytes" in identity:
        _need(identity["drafter_bytes"] == 0 and type(identity["drafter_bytes"]) is int, "nemochonk identity.drafter_bytes must be 0")
    if "spec_enabled" in identity:
        _need(identity["spec_enabled"] is False, "nemochonk identity.spec_enabled must be false")
    if "vision_enabled" in identity:
        _need(identity["vision_enabled"] is False, "nemochonk identity.vision_enabled must be false")
    if "prefix_cache" in identity:
        _need(identity["prefix_cache"] == "disabled", "nemochonk identity.prefix_cache must be disabled")
    if "output_head" in identity:
        _need(identity["output_head"] == "gguf_output.weight", "nemochonk identity.output_head must be gguf_output.weight")
    if "tokenizer_hash_blake3" in identity:
        _need(
            isinstance(identity["tokenizer_hash_blake3"], str) and bool(_HEX64.fullmatch(identity["tokenizer_hash_blake3"])),
            "nemochonk identity.tokenizer_hash_blake3 must be a 64-hex BLAKE3 digest when present (omit if unknown)",
        )
    reference = extras.get("reference")
    if reference is not None:
        _need(isinstance(reference, dict), "extras.reference must be an object")
        for key in ("binary", "revision", "flags"):
            _need(key in reference, f"extras.reference.{key} required for reference runtime comparisons")
        _need(isinstance(reference["binary"], str) and bool(reference["binary"]), "extras.reference.binary required")
        _need(isinstance(reference["revision"], str) and bool(reference["revision"]), "extras.reference.revision required")
        _need(
            isinstance(reference["flags"], (dict, list, str)) and bool(reference["flags"]),
            "extras.reference.flags required",
        )
    if synthetic:
        return
    if controls is not None:
        for label in ("A", "B"):
            selectors = controls["mode_selectors"][label]
            _need(selectors.get("drafting") == "off", f"nemochonk baseline requires drafting off on side {label}")
            _need(
                selectors.get("spec_enabled") in (False, "false", "0", 0),
                f"nemochonk baseline requires spec_enabled false on side {label}",
            )
            _need(
                selectors.get("vision_enabled") in (False, "false", "0", 0),
                f"nemochonk baseline requires vision_enabled false on side {label}",
            )
            _need(selectors.get("prefix_cache") == "disabled", f"nemochonk baseline requires prefix_cache disabled on side {label}")
            _need(
                selectors.get("output_head") == "gguf_output.weight",
                f"nemochonk baseline requires output_head gguf_output.weight on side {label}",
            )
        if "reference_runtime" in (controls.get("arm_left"), controls.get("arm_right")):
            if not isinstance(reference, dict):
                verdict = comparison.get("parity_verdict") if isinstance(comparison, dict) else None
                missing = set(comparison.get("missing_evidence", [])) if isinstance(comparison, dict) else set()
                allowed = verdict in ("incomplete", "failed") and bool(
                    missing
                    & {
                        "reference_identity_missing",
                        "reference_runtime_unconfigured",
                        "reference_runtime_error",
                        "raw_token_ids",
                    }
                )
                _need(
                    allowed,
                    "reference runtime comparison requires extras.reference binary/revision/flags unless failed/incomplete attempt records the missing reference evidence",
                )
    if sides is not None:
        for label in ("A", "B"):
            _need(
                sides[label]["steps_instrumented"] is False and sides[label]["steps"] is None,
                f"nemochonk side {label} must record steps_instrumented false and steps null",
            )
    if comparison is not None:
        missing = set(comparison["missing_evidence"])
        for item in ("step_logs", "routing_fingerprint", "state_hash"):
            _need(item in missing, f"nemochonk record must list {item} in missing_evidence")
        if comparison["first_divergent_index"] is not None:
            _need("logits" in missing, "nemochonk token divergence must list logits in missing_evidence")
            _need(
                comparison["divergence"]["class"] == "undetermined"
                and comparison["divergence"]["confidence"] == "unverified",
                "nemochonk divergence without per-step instrumentation must be undetermined/unverified",
            )


def _validate_step_meta(extras, sides):
    step_meta = extras.get("step_meta")
    if step_meta is None:
        return
    _need(isinstance(step_meta, dict) and step_meta, "extras.step_meta must be a non-empty object")

    def check_mapping(mapping, steps, where):
        _need(isinstance(mapping, dict) and mapping, f"{where} must be a non-empty object")
        _need(isinstance(steps, list), f"{where} requires steps[] on the aligned side")
        count = len(steps)
        for key, values in mapping.items():
            _need(isinstance(key, str) and bool(key), f"{where} keys must be non-empty strings")
            _need(
                isinstance(values, list) and len(values) == count,
                f"{where}.{key} must be a parallel array of length {count} aligned 1:1 with steps[]",
            )

    nested = set(step_meta) <= {"A", "B"} and all(isinstance(value, dict) for value in step_meta.values())
    if nested:
        for label, mapping in step_meta.items():
            check_mapping(mapping, sides[label]["steps"], f"extras.step_meta.{label}")
        return
    for label in ("A", "B"):
        steps = sides[label]["steps"]
        if steps is not None:
            check_mapping(step_meta, steps, "extras.step_meta")
    _need(
        sides["A"]["steps"] is not None or sides["B"]["steps"] is not None,
        "extras.step_meta requires steps[] aligned 1:1",
    )


def _validate_host_fixture(extras, comparison, sides):
    _need(extras.get("fixture_model") is True, "host_fixture requires extras.fixture_model true")
    _need(extras.get("reached_runtime_branches") is False, "host_fixture requires extras.reached_runtime_branches false")
    _need(extras.get("timing_measured") is False, "host_fixture requires extras.timing_measured false")
    _need(isinstance(extras.get("fixture_anchors"), dict), "host_fixture requires extras.fixture_anchors object")
    _need(comparison["greedy_exact_match"] is None, "host_fixture requires greedy_exact_match null")
    _need(comparison["first_divergent_index"] is None, "host_fixture requires first_divergent_index null")
    _need(comparison["first_divergent_ordinal"] is None, "host_fixture requires first_divergent_ordinal null")
    _need(comparison["result"] is None, "host_fixture requires comparison.result null")
    _need(comparison["termination_mismatch"] is False, "host_fixture requires termination_mismatch false")
    _need(comparison["positive_temp"] is None, "host_fixture requires comparison.positive_temp null")
    _need(comparison["parity_verdict"] == "not_run", "host_fixture requires parity_verdict not_run")
    divergence = comparison["divergence"]
    _need(divergence["index"] is None and divergence["token_A"] is None and divergence["token_B"] is None, "host_fixture divergence tokens must be null")
    _need(divergence["class"] == "undetermined", "host_fixture divergence.class must be undetermined")
    _need(divergence["confidence"] == "unverified", "host_fixture divergence.confidence must be unverified")


def _recorded_ref(value) -> bool:
    if not isinstance(value, str) or not value:
        return False
    lowered = value.strip().lower()
    if lowered.startswith(("unrecorded", "synthetic-", "missing", "unknown", "placeholder", "none")):
        return False
    return True


def _validate_semantic_binding(record):
    """Cross-field checks that JSON Schema cannot express from retained evidence."""
    record_type = record["record_type"]
    controls = record["controls"]
    sides = record["sides"]
    comparison = record["comparison"]
    extras = record["extras"]
    a, b = sides["A"], sides["B"]
    missing = set(comparison["missing_evidence"])
    _need(
        controls["arm_left"] == a["label"] and controls["arm_right"] == b["label"],
        "controls.arm_left/arm_right must equal sides.A/B.label",
    )
    _need(
        controls["budget"] == record["workload"]["max_new_tokens"],
        "controls.budget must equal workload.max_new_tokens",
    )
    if record_type == "matched_pair":
        _need(
            a["sampling"]["seed"] == b["sampling"]["seed"] and a["sampling"] == b["sampling"],
            "matched_pair requires identical sampling on both sides",
        )
    unknown_draft_steps = []
    for label in ("A", "B"):
        steps = sides[label]["steps"]
        if isinstance(steps, list):
            for step in steps:
                if step.get("draft_source") == "unknown":
                    unknown_draft_steps.append(label)
                    break
    if unknown_draft_steps:
        _need(not _strict_draft_mode(controls), "strict draft modes must never emit draft_source unknown")
        _need("draft_source" in missing, "draft_source unknown requires draft_source in missing_evidence")
        _need(
            _has_wire_draft_source(extras, sides),
            "draft_source unknown requires raw wire draft source preserved in extras",
        )
        _need(
            comparison["parity_verdict"] != "established",
            "draft_source unknown cannot support established parity",
        )
    if record_type == "host_fixture":
        return
    reset_evidence = controls["reset_evidence"]
    if reset_evidence["per_step_draft_source_logged"]:
        for label in ("A", "B"):
            side = sides[label]
            steps = side["steps"]
            _need(
                side["steps_instrumented"] is True and isinstance(steps, list) and len(steps) > 0,
                f"per_step_draft_source_logged true requires non-empty steps[] on side {label}",
            )
            side_extras = extras.get("sides", {}).get(label, {}) if isinstance(extras.get("sides"), dict) else {}
            instr = side_extras.get("instrumentation") if isinstance(side_extras, dict) else {}
            logged = instr.get("draft_source_by_step") if isinstance(instr, dict) else None
            _need(
                isinstance(logged, list) and len(logged) == len(steps),
                f"per_step_draft_source_logged true requires draft_source_by_step aligned 1:1 with steps[] on side {label}",
            )
            for index, entry in enumerate(logged):
                _need(
                    isinstance(entry, dict) and entry.get("draft_source") == steps[index].get("draft_source"),
                    f"per_step_draft_source_logged true requires draft_source_by_step[{index}].draft_source to match steps[{index}].draft_source on side {label}",
                )
    if record_type == "matched_pair":
        _need(a["sampling"]["mode"] == "greedy" and b["sampling"]["mode"] == "greedy", "matched_pair requires greedy sampling on both sides")
        _need(a["sampling"]["temperature"] == 0 and b["sampling"]["temperature"] == 0, "matched_pair requires greedy temperature 0 on both sides")
        causes = []
        for label, side in (("A", a), ("B", b)):
            if side["stop_reason"] in FAILED_STOP_REASONS:
                causes.append(f"stop_reason_{label}_{side['stop_reason']}")
        for cause in causes:
            _need(cause in missing, f"failed stop reason requires {cause} in missing_evidence")
        if a["raw_token_ids_retained"] and b["raw_token_ids_retained"]:
            tokens_a, tokens_b = a["tokens"], b["tokens"]
            _need(isinstance(tokens_a, list) and isinstance(tokens_b, list), "retained token IDs must be lists")
            common = min(len(tokens_a), len(tokens_b))
            first = next((index for index in range(common) if tokens_a[index] != tokens_b[index]), None)
            if first is not None:
                expected = {
                    "greedy_exact_match": False,
                    "first_divergent_index": first,
                    "first_divergent_ordinal": first + 1,
                    "result": "token_divergence",
                    "termination_mismatch": False,
                }
            elif len(tokens_a) != len(tokens_b):
                expected = {
                    "greedy_exact_match": False,
                    "first_divergent_index": common,
                    "first_divergent_ordinal": None,
                    "result": "length_divergence",
                    "termination_mismatch": False,
                }
            elif (a["stop_reason"] != b["stop_reason"]) or (a["tokens_committed"] != b["tokens_committed"]):
                expected = {
                    "greedy_exact_match": False,
                    "first_divergent_index": None,
                    "first_divergent_ordinal": None,
                    "result": "finish_divergence",
                    "termination_mismatch": True,
                }
            else:
                expected = {
                    "greedy_exact_match": True,
                    "first_divergent_index": None,
                    "first_divergent_ordinal": None,
                    "result": "identical",
                    "termination_mismatch": False,
                }
            for key, value in expected.items():
                _need(
                    comparison[key] == value,
                    f"comparison.{key} contradicts retained streams/counts/stops (expected {value!r}, got {comparison[key]!r})",
                )
            divergence = comparison["divergence"]
            index = expected["first_divergent_index"]
            if index is None:
                _need(divergence["index"] is None and divergence["token_A"] is None and divergence["token_B"] is None, "divergence tokens must be null without a raw index")
            else:
                _need(divergence["index"] == index, "divergence.index contradicts retained streams")
                token_a = tokens_a[index] if index < len(tokens_a) else None
                token_b = tokens_b[index] if index < len(tokens_b) else None
                _need(divergence["token_A"] == token_a and divergence["token_B"] == token_b, "divergence token IDs contradict retained streams")
                if expected["result"] == "token_divergence":
                    _need(comparison["first_divergent_ordinal"] == index + 1, "token divergence requires 1-based ordinal == index + 1")
                    _need(type(token_a) is int and type(token_b) is int and token_a != token_b, "token divergence requires two differing integer tokens")
                else:
                    _need(comparison["first_divergent_ordinal"] is None, "strict-prefix length divergence requires null ordinal")
                    _need(token_a is None or token_b is None, "strict-prefix length divergence has one missing token")
                    evidence = divergence["evidence"].get("length_divergence")
                    _need(isinstance(evidence, dict), "length divergence requires length_divergence evidence")
                    _need(evidence.get("A_len") == len(tokens_a) and evidence.get("B_len") == len(tokens_b), "length divergence evidence contradicts retained stream lengths")
                    _need(evidence.get("index") == index, "length divergence evidence index contradicts retained streams")
            if causes or a["truncated_input"] or b["truncated_input"]:
                _need(
                    comparison["parity_verdict"] == "incomplete",
                    "failed or truncated sides require incomplete parity",
                )
            if comparison["parity_verdict"] == "established":
                _need(
                    expected["greedy_exact_match"] is True,
                    "established parity contradicts retained streams",
                )
                _need(
                    a["stop_reason"] in CLEAN_STOP_REASONS and b["stop_reason"] in CLEAN_STOP_REASONS,
                    "established parity requires clean stops on both sides",
                )
                _need(not causes, "established parity cannot have failed stops")
                _need(comparison["greedy_exact_match"] is True and comparison["result"] == "identical", "established parity requires identical greedy streams")
                reset = controls["draft_state_reset"]
                _need(
                    reset["suffix_store"] != "not_reset" and reset["template_history"] != "not_reset",
                    "established parity requires confirmed draft state reset",
                )
                _need(_recorded_ref(reset["scope_key"]), "established parity requires recorded draft_state_reset.scope_key")
                _need(
                    _recorded_ref(reset_evidence["mechanism"]) and _recorded_ref(reset_evidence["observed_result"]),
                    "established parity requires recorded reset_evidence",
                )
                controller = controls["controller"]
                for key in ("invocation", "receipt_ref", "fresh_launch_ref", "restoration_receipt_ref"):
                    _need(_recorded_ref(controller[key]), f"established parity requires recorded controls.controller.{key}")
                _need(controller["matched_summary_sha256"] is not None, "established parity requires matched_summary_sha256")
                allowed_missing = nonblocking_missing_evidence(record.get("target"))
                blocking = sorted(item for item in missing if item not in allowed_missing)
                _need(not blocking, f"established parity has blocking missing evidence: {', '.join(blocking)}")
            elif comparison["parity_verdict"] == "failed":
                _need(
                    expected["greedy_exact_match"] is False,
                    "failed parity contradicts identical retained streams",
                )
                _need(not causes, "failed parity cannot have failed stops")
                _need(not a["truncated_input"] and not b["truncated_input"], "failed parity cannot have truncated input")
            elif comparison["parity_verdict"] == "incomplete":
                _need(bool(comparison["missing_evidence"]), "incomplete parity requires missing_evidence")
        else:
            if causes or a["truncated_input"] or b["truncated_input"]:
                _need(comparison["parity_verdict"] == "incomplete", "failed/truncated sides require incomplete parity")
            _need(comparison["parity_verdict"] != "established", "established parity requires raw token IDs on both sides")
        if comparison["parity_verdict"] == "not_run":
            _need(
                not (a["raw_token_ids_retained"] or b["raw_token_ids_retained"]),
                "not_run parity cannot retain raw token streams",
            )
    elif record_type == "positive_temp_probe":
        _need(a["sampling"]["mode"] == "positive_temp" and b["sampling"]["mode"] == "positive_temp", "positive_temp_probe requires positive_temp sampling on both sides")
        _need(controls["temperature"] == 0.7, "positive_temp_probe requires contract temperature 0.7")
        for label, side in (("A", a), ("B", b)):
            _need(side["sampling"]["temperature"] == 0.7, f"positive_temp_probe side {label} temperature must be 0.7")
            _need(side["sampling"]["top_p"] == 0.95, f"positive_temp_probe side {label} top_p must be 0.95")


def validate_record(record):
    """Validate one divergence-record/1 object; raises RecordError."""
    _need(isinstance(record, dict), "record must be an object")
    _need(set(record) == set(TOP_FIELDS), "record fields must match the contract")
    _need(record["schema_version"] == SCHEMA_VERSION, "schema_version mismatch")
    _need(isinstance(record["pair_id"], str) and bool(_PAIR_ID.fullmatch(record["pair_id"])), "pair_id malformed")
    _need(record["track"] in TRACKS, "track is not supported")
    _need(record["target"] in TARGETS, "target must be spellbreak or nemochonk")
    _need(isinstance(record["author_thread"], str) and bool(record["author_thread"]), "author_thread required")
    _need(record["record_type"] in RECORD_TYPES, "record_type must be matched_pair or positive_temp_probe")
    _validate_workload(record["workload"])
    _need(isinstance(record["extras"], dict), "extras must be an object")
    if record["record_type"] != "host_fixture":
        _need(
            record["extras"].get("synthetic") is not True,
            "extras.synthetic true is only allowed on host_fixture records; synthetic runs must be host_fixture with parity_verdict not_run",
        )
    sides = record["sides"]
    _need(isinstance(sides, dict) and set(sides) == {"A", "B"}, "sides must contain exactly A and B")
    _validate_side(sides["A"], "A")
    _validate_side(sides["B"], "B")
    _validate_comparison(record["comparison"], sides, record["extras"], record["workload"], record["record_type"])
    _validate_controls(record["controls"], record["workload"], record["record_type"], record["extras"], record["comparison"])
    _validate_semantic_binding(record)
    _validate_step_meta(record["extras"], sides)
    if record["record_type"] != "host_fixture":
        revision = record["controls"]["revision"]
        if revision.get("runtime_tree_sha256") is None:
            _need(
                "runtime_tree_sha256" in record["comparison"]["missing_evidence"],
                "null runtime_tree_sha256 requires runtime_tree_sha256 in missing_evidence",
            )
    _validate_nemochonk_identity(
        record["extras"].get("identity"),
        record["extras"],
        record["target"],
        controls=record["controls"],
        sides=sides,
        comparison=record["comparison"],
        record_type=record["record_type"],
    )
    return record


def export_json_schema() -> dict:
    """JSON Schema (draft 2020-12) mirroring validate_record for the frozen contract."""
    hex64 = {"type": "string", "pattern": "^[0-9a-f]{64}$"}
    hex40 = {"type": "string", "pattern": "^[0-9a-f]{40}$"}
    token_ids = {"type": "array", "items": {"type": "integer", "minimum": 0, "maximum": _MAX_TOKEN_ID}}
    step = {
        "type": "object",
        "additionalProperties": False,
        "required": list(STEP_FIELDS),
        "properties": {
            "step": {"type": "integer", "minimum": 0},
            "committed_token_ids": token_ids,
            "draft_token_ids": token_ids,
            "draft_accepted": {"type": "integer", "minimum": 0},
            "draft_rejected": {"type": "integer", "minimum": 0},
            "rollback": {"type": "boolean"},
            "verify_row_count": {"type": "integer", "minimum": 0},
            "verify_count": {"type": "integer", "minimum": 0},
            "rejected_count": {"type": "integer", "minimum": 0},
            "journal_restore_count": {"type": "integer", "minimum": 0},
            "draft_source": {"enum": list(DRAFT_SOURCES)},
            "suffix_store_hits": {"type": "integer", "minimum": 0},
            "kernel_path": {
                "type": "object",
                "additionalProperties": False,
                "required": list(KERNEL_PATH_KEYS),
                "properties": {key: {"type": "string", "minLength": 1} for key in KERNEL_PATH_KEYS},
            },
            "graph_id": {"type": "string"},
            "replay_path": {"type": "string"},
            "routing_fingerprint": {"type": "string"},
            "state_hash_before": {"type": "string"},
            "state_hash_after": {"type": "string"},
            "t_draft_ms": {"type": "number", "minimum": 0},
            "t_verify_ms": {"type": "number", "minimum": 0},
            "t_rollback_ms": {"type": "number", "minimum": 0},
            "t_commit_ms": {"type": "number", "minimum": 0},
        },
    }
    sampling = {
        "type": "object",
        "additionalProperties": False,
        "required": ["mode", "temperature", "top_p", "seed", "sampler"],
        "properties": {
            "mode": {"enum": list(SAMPLING_MODES)},
            "temperature": {"type": "number", "minimum": 0},
            "top_p": {"type": "number", "exclusiveMinimum": 0, "maximum": 1},
            "seed": {"type": "integer", "minimum": 0},
            "sampler": {"type": "string", "minLength": 1},
        },
    }
    side = {
        "type": "object",
        "additionalProperties": False,
        "required": [
            "label", "run_id", "started_at", "ended_at", "sampling", "tokens",
            "raw_token_ids_retained", "text", "stop_reason", "tokens_committed",
            "prompt_tokens_consumed", "truncated_input", "answer_key_match",
            "truncated", "reasoning_only", "first_visible_ms", "steps_instrumented",
            "steps", "artifact_path", "artifact_sha256",
        ],
        "properties": {
            "label": {"type": "string", "minLength": 1},
            "run_id": {"type": "string", "minLength": 1},
            "started_at": {"type": "string", "minLength": 1},
            "ended_at": {"type": "string", "minLength": 1},
            "sampling": sampling,
            "tokens": {"oneOf": [token_ids, {"type": "null"}]},
            "raw_token_ids_retained": {"type": "boolean"},
            "text": {"type": "string"},
            "stop_reason": {"enum": list(STOP_REASONS)},
            "tokens_committed": {"type": "integer", "minimum": 0},
            "prompt_tokens_consumed": {"type": "integer", "minimum": 0},
            "truncated_input": {"type": "boolean"},
            "answer_key_match": {"type": ["boolean", "null"]},
            "truncated": {"type": "boolean"},
            "reasoning_only": {"type": "boolean"},
            "first_visible_ms": {"oneOf": [{"type": "number", "minimum": 0}, {"type": "null"}]},
            "steps_instrumented": {"type": "boolean"},
            "steps": {"oneOf": [{"type": "array", "items": step}, {"type": "null"}]},
            "artifact_path": {"type": "string"},
            "artifact_sha256": hex64,
        },
        "allOf": [
            {
                "if": {"properties": {"raw_token_ids_retained": {"const": True}}, "required": ["raw_token_ids_retained"]},
                "then": {"properties": {"tokens": token_ids}, "required": ["tokens"]},
                "else": {"properties": {"tokens": {"type": "null"}}, "required": ["tokens"]},
            },
            {
                "if": {"properties": {"steps_instrumented": {"const": True}}, "required": ["steps_instrumented"]},
                "then": {"properties": {"steps": {"type": "array", "items": step}}, "required": ["steps"]},
                "else": {"properties": {"steps": {"type": "null"}}, "required": ["steps"]},
            },
        ],
    }
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "$id": "urn:halomesh:divergence-record:1",
        "title": "Divergence Record v1 — matched prefix / first difference",
        "type": "object",
        "additionalProperties": False,
        "required": list(TOP_FIELDS),
        "properties": {
            "schema_version": {"const": SCHEMA_VERSION},
            "pair_id": {"type": "string", "pattern": _PAIR_ID.pattern},
            "track": {"enum": list(TRACKS)},
            "target": {"enum": list(TARGETS)},
            "author_thread": {"type": "string", "minLength": 1},
            "record_type": {"enum": list(RECORD_TYPES)},
            "workload": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "id", "kind", "prompt_sha256", "prompt_token_ids",
                    "prompt_token_count", "prompt_token_ids_file",
                    "prompt_token_ids_file_sha256", "max_new_tokens",
                    "answer_key_id", "answer_key_sha256",
                ],
                "properties": {
                    "id": {"type": "string", "minLength": 1},
                    "kind": {"enum": list(WORKLOAD_KINDS)},
                    "prompt_sha256": hex64,
                    "prompt_token_ids": {"oneOf": [token_ids, {"type": "null"}]},
                    "prompt_token_count": {"type": "integer", "minimum": 1},
                    "prompt_token_ids_file": {"type": ["string", "null"], "minLength": 1},
                    "prompt_token_ids_file_sha256": {"oneOf": [hex64, {"type": "null"}]},
                    "max_new_tokens": {"type": "integer", "minimum": 1},
                    "answer_key_id": {"type": "string", "minLength": 1},
                    "answer_key_sha256": hex64,
                },
            },
            "controls": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "toggled_setting", "arm_left", "arm_right", "kind", "width",
                    "budget", "temperature", "pair_index", "order", "counterbalanced",
                    "revision", "mode_selectors", "draft_state_reset", "cache_state",
                    "controller", "reset_evidence",
                ],
                "properties": {
                    "toggled_setting": {"type": "string", "minLength": 1},
                    "arm_left": {"type": "string", "minLength": 1},
                    "arm_right": {"type": "string", "minLength": 1},
                    "kind": {"enum": list(CONTROLLER_KINDS)},
                    "width": {"type": "integer", "minimum": 1},
                    "budget": {"type": "integer", "minimum": 1},
                    "temperature": {"type": "number", "minimum": 0},
                    "controller": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": list(CONTROLLER_FIELDS),
                        "properties": {
                            "invocation": {"type": "string", "minLength": 1},
                            "receipt_ref": {"type": "string", "minLength": 1},
                            "matched_summary_sha256": {"oneOf": [hex64, {"type": "null"}]},
                            "fresh_launch_ref": {"type": "string", "minLength": 1},
                            "restoration_receipt_ref": {"type": "string", "minLength": 1},
                        },
                    },
                    "reset_evidence": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": list(RESET_EVIDENCE_FIELDS),
                        "properties": {
                            "mechanism": {"type": "string", "minLength": 1},
                            "observed_result": {"type": "string", "minLength": 1},
                            "per_step_draft_source_logged": {"type": "boolean"},
                        },
                    },
                    "pair_index": {"type": "integer", "minimum": 0},
                    "order": {"enum": list(ORDERS)},
                    "counterbalanced": {"type": "boolean"},
                    "cache_state": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["prefix_cache", "warm_prefix_tokens", "cold_evidence"],
                        "properties": {
                            "prefix_cache": {"enum": list(PREFIX_CACHE_STATES)},
                            "warm_prefix_tokens": {"type": "integer", "minimum": 0},
                            "cold_evidence": {"type": "string"},
                        },
                    },
                    "draft_state_reset": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["suffix_store", "template_history", "scope_key"],
                        "properties": {
                            "suffix_store": {"enum": list(DRAFT_RESET_SUFFIX_STATES)},
                            "template_history": {"enum": list(DRAFT_RESET_TEMPLATE_STATES)},
                            "scope_key": {"type": "string", "minLength": 1},
                        },
                    },
                    "revision": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": list(REVISION_FIELDS),
                        "properties": {
                            "manifest_sha256": {"oneOf": [hex64, {"type": "null"}]},
                            "runtime_git_tree_id": {"oneOf": [hex40, {"type": "null"}]},
                            "runtime_commit": {"oneOf": [hex40, {"type": "null"}]},
                            "base_pin": {"type": ["string", "null"]},
                            "base_pin_type": {"enum": list(BASE_PIN_TYPES) + [None]},
                            "diff_sha256": {"oneOf": [hex64, {"type": "null"}]},
                            "runtime_tree_sha256": {"oneOf": [hex64, {"type": "null"}]},
                            "overlay": {"type": "string", "minLength": 1},
                        },
                    },
                    "mode_selectors": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["A", "B"],
                        "properties": {
                            "A": {"type": "object", "minProperties": 1},
                            "B": {"type": "object", "minProperties": 1},
                        },
                    },
                },
            },
            "sides": {
                "type": "object",
                "additionalProperties": False,
                "required": ["A", "B"],
                "properties": {"A": side, "B": side},
            },
            "comparison": {
                "type": "object",
                "additionalProperties": False,
                "required": [
                    "greedy_exact_match", "first_divergent_index", "first_divergent_ordinal",
                    "result", "termination_mismatch", "divergence", "positive_temp",
                    "parity_verdict", "missing_evidence",
                ],
                "properties": {
                    "greedy_exact_match": {"type": ["boolean", "null"]},
                    "first_divergent_index": {"type": ["integer", "null"], "minimum": 0},
                    "first_divergent_ordinal": {"type": ["integer", "null"], "minimum": 1},
                    "result": {"enum": list(RESULT_KINDS) + [None]},
                    "termination_mismatch": {"type": "boolean"},
                    "divergence": {
                        "type": "object",
                        "additionalProperties": False,
                        "required": ["index", "token_A", "token_B", "class", "confidence", "evidence"],
                        "properties": {
                            "index": {"type": ["integer", "null"], "minimum": 0},
                            "token_A": {"type": ["integer", "null"]},
                            "token_B": {"type": ["integer", "null"]},
                            "class": {"enum": list(DIVERGENCE_CLASSES)},
                            "confidence": {"enum": list(CONFIDENCES)},
                            "evidence": {"type": "object"},
                        },
                    },
                    "positive_temp": {
                        "oneOf": [
                            {"type": "null"},
                            {
                                "type": "object",
                                "additionalProperties": False,
                                "required": ["test_id", "n_samples", "seed", "statistic", "threshold", "verdict"],
                                "properties": {
                                    "test_id": {"type": "string", "minLength": 1},
                                    "n_samples": {"type": "integer", "minimum": 0},
                                    "seed": {"type": "integer", "minimum": 0},
                                    "statistic": {"type": "string", "minLength": 1},
                                    "threshold": {"type": ["string", "number"]},
                                    "verdict": {"enum": list(POSITIVE_TEMP_VERDICTS)},
                                },
                            },
                        ],
                    },
                    "parity_verdict": {"enum": list(PARITY_VERDICTS)},
                    "missing_evidence": {"type": "array", "items": {"type": "string", "minLength": 1}},
                },
            },
            "extras": {"type": "object"},
        },
        "allOf": [
            {
                'if': {
                    'properties': {
                        'record_type': {
                            'const': 'host_fixture',
                        },
                    },
                    'required': [
                        'record_type',
                    ],
                },
                'then': {
                    'properties': {
                        'controls': {
                            'properties': {
                                'revision': {
                                    'properties': {
                                        'manifest_sha256': {
                                            'type': 'null',
                                        },
                                        'runtime_git_tree_id': {
                                            'type': 'null',
                                        },
                                        'runtime_commit': {
                                            'type': 'null',
                                        },
                                        'base_pin': {
                                            'type': 'null',
                                        },
                                        'base_pin_type': {
                                            'type': 'null',
                                        },
                                        'diff_sha256': {
                                            'type': 'null',
                                        },
                                        'runtime_tree_sha256': {
                                            'type': 'null',
                                        },
                                    },
                                    'required': [
                                        'manifest_sha256',
                                        'runtime_git_tree_id',
                                        'runtime_commit',
                                        'base_pin',
                                        'base_pin_type',
                                        'diff_sha256',
                                        'runtime_tree_sha256',
                                    ],
                                },
                            },
                            'required': [
                                'revision',
                            ],
                        },
                        'comparison': {
                            'properties': {
                                'greedy_exact_match': {
                                    'type': 'null',
                                },
                                'first_divergent_index': {
                                    'type': 'null',
                                },
                                'first_divergent_ordinal': {
                                    'type': 'null',
                                },
                                'result': {
                                    'type': 'null',
                                },
                                'termination_mismatch': {
                                    'const': False,
                                },
                                'positive_temp': {
                                    'type': 'null',
                                },
                                'parity_verdict': {
                                    'const': 'not_run',
                                },
                            },
                            'required': [
                                'greedy_exact_match',
                                'first_divergent_index',
                                'first_divergent_ordinal',
                                'result',
                                'termination_mismatch',
                                'positive_temp',
                                'parity_verdict',
                            ],
                        },
                        'extras': {
                            'properties': {
                                'fixture_model': {
                                    'const': True,
                                },
                                'reached_runtime_branches': {
                                    'const': False,
                                },
                                'timing_measured': {
                                    'const': False,
                                },
                                'fixture_anchors': {
                                    'type': 'object',
                                },
                            },
                            'required': [
                                'fixture_model',
                                'reached_runtime_branches',
                                'timing_measured',
                                'fixture_anchors',
                            ],
                        },
                    },
                },
            },
            {
                'if': {
                    'properties': {
                        'record_type': {
                            'const': 'matched_pair',
                        },
                    },
                    'required': [
                        'record_type',
                    ],
                },
                'then': {
                    'properties': {
                        'controls': {
                            'properties': {
                                'temperature': {
                                    'const': 0,
                                },
                            },
                            'required': [
                                'temperature',
                            ],
                        },
                        'sides': {
                            'properties': {
                                'A': {
                                    'properties': {
                                        'sampling': {
                                            'properties': {
                                                'mode': {
                                                    'const': 'greedy',
                                                },
                                                'temperature': {
                                                    'const': 0,
                                                },
                                            },
                                            'required': [
                                                'mode',
                                                'temperature',
                                            ],
                                        },
                                    },
                                },
                                'B': {
                                    'properties': {
                                        'sampling': {
                                            'properties': {
                                                'mode': {
                                                    'const': 'greedy',
                                                },
                                                'temperature': {
                                                    'const': 0,
                                                },
                                            },
                                            'required': [
                                                'mode',
                                                'temperature',
                                            ],
                                        },
                                    },
                                },
                            },
                        },
                        'comparison': {
                            'properties': {
                                'positive_temp': {
                                    'type': 'null',
                                },
                            },
                            'required': [
                                'positive_temp',
                            ],
                        },
                    },
                    'allOf': [
                        {
                            'if': {
                                'properties': {
                                    'sides': {
                                        'properties': {
                                            'A': {
                                                'properties': {
                                                    'raw_token_ids_retained': {
                                                        'const': True,
                                                    },
                                                },
                                                'required': [
                                                    'raw_token_ids_retained',
                                                ],
                                            },
                                            'B': {
                                                'properties': {
                                                    'raw_token_ids_retained': {
                                                        'const': True,
                                                    },
                                                },
                                                'required': [
                                                    'raw_token_ids_retained',
                                                ],
                                            },
                                        },
                                        'required': [
                                            'A',
                                            'B',
                                        ],
                                    },
                                },
                                'required': [
                                    'sides',
                                ],
                            },
                            'then': {
                                'properties': {
                                    'comparison': {
                                        'properties': {
                                            'greedy_exact_match': {
                                                'type': 'boolean',
                                            },
                                        },
                                        'required': [
                                            'greedy_exact_match',
                                        ],
                                    },
                                },
                            },
                            'else': {
                                'properties': {
                                    'comparison': {
                                        'properties': {
                                            'greedy_exact_match': {
                                                'type': 'null',
                                            },
                                            'first_divergent_index': {
                                                'type': 'null',
                                            },
                                            'first_divergent_ordinal': {
                                                'type': 'null',
                                            },
                                            'result': {
                                                'enum': [
                                                    None,
                                                    'length_divergence',
                                                    'finish_divergence',
                                                ],
                                            },
                                            'parity_verdict': {
                                                'const': 'incomplete',
                                            },
                                        },
                                        'required': [
                                            'greedy_exact_match',
                                            'first_divergent_index',
                                            'first_divergent_ordinal',
                                            'result',
                                            'parity_verdict',
                                        ],
                                    },
                                },
                            },
                        },
                    ],
                },
            },
            {
                'if': {
                    'properties': {
                        'record_type': {
                            'const': 'positive_temp_probe',
                        },
                    },
                    'required': [
                        'record_type',
                    ],
                },
                'then': {
                    'properties': {
                        'controls': {
                            'properties': {
                                'temperature': {
                                    'const': 0.7,
                                },
                            },
                            'required': [
                                'temperature',
                            ],
                        },
                        'sides': {
                            'properties': {
                                'A': {
                                    'properties': {
                                        'sampling': {
                                            'properties': {
                                                'mode': {
                                                    'const': 'positive_temp',
                                                },
                                                'temperature': {
                                                    'const': 0.7,
                                                },
                                                'top_p': {
                                                    'const': 0.95,
                                                },
                                            },
                                            'required': [
                                                'mode',
                                                'temperature',
                                                'top_p',
                                            ],
                                        },
                                    },
                                },
                                'B': {
                                    'properties': {
                                        'sampling': {
                                            'properties': {
                                                'mode': {
                                                    'const': 'positive_temp',
                                                },
                                                'temperature': {
                                                    'const': 0.7,
                                                },
                                                'top_p': {
                                                    'const': 0.95,
                                                },
                                            },
                                            'required': [
                                                'mode',
                                                'temperature',
                                                'top_p',
                                            ],
                                        },
                                    },
                                },
                            },
                        },
                        'comparison': {
                            'properties': {
                                'greedy_exact_match': {
                                    'type': 'null',
                                },
                                'first_divergent_index': {
                                    'type': 'null',
                                },
                                'first_divergent_ordinal': {
                                    'type': 'null',
                                },
                                'result': {
                                    'type': 'null',
                                },
                                'termination_mismatch': {
                                    'const': False,
                                },
                                'positive_temp': {
                                    'type': 'object',
                                },
                                'parity_verdict': {
                                    'enum': [
                                        'not_run',
                                        'incomplete',
                                    ],
                                },
                            },
                            'required': [
                                'greedy_exact_match',
                                'first_divergent_index',
                                'first_divergent_ordinal',
                                'result',
                                'termination_mismatch',
                                'positive_temp',
                                'parity_verdict',
                            ],
                        },
                    },
                },
            },
            {
                'if': {
                    'properties': {
                        'comparison': {
                            'properties': {
                                'result': {
                                    'const': 'token_divergence',
                                },
                            },
                            'required': [
                                'result',
                            ],
                        },
                    },
                    'required': [
                        'comparison',
                    ],
                },
                'then': {
                    'properties': {
                        'sides': {
                            'properties': {
                                'A': {
                                    'properties': {
                                        'raw_token_ids_retained': {
                                            'const': True,
                                        },
                                    },
                                    'required': [
                                        'raw_token_ids_retained',
                                    ],
                                },
                                'B': {
                                    'properties': {
                                        'raw_token_ids_retained': {
                                            'const': True,
                                        },
                                    },
                                    'required': [
                                        'raw_token_ids_retained',
                                    ],
                                },
                            },
                            'required': [
                                'A',
                                'B',
                            ],
                        },
                        'comparison': {
                            'properties': {
                                'first_divergent_index': {
                                    'type': 'integer',
                                    'minimum': 0,
                                },
                                'first_divergent_ordinal': {
                                    'type': 'integer',
                                    'minimum': 1,
                                },
                                'greedy_exact_match': {
                                    'const': False,
                                },
                                'termination_mismatch': {
                                    'const': False,
                                },
                            },
                            'required': [
                                'first_divergent_index',
                                'first_divergent_ordinal',
                                'greedy_exact_match',
                                'termination_mismatch',
                            ],
                        },
                    },
                },
            },
            {
                'if': {
                    'properties': {
                        'comparison': {
                            'properties': {
                                'result': {
                                    'const': 'length_divergence',
                                },
                            },
                            'required': [
                                'result',
                            ],
                        },
                    },
                    'required': [
                        'comparison',
                    ],
                },
                'then': {
                    'properties': {
                        'comparison': {
                            'properties': {
                                'first_divergent_ordinal': {
                                    'type': 'null',
                                },
                            },
                            'required': [
                                'first_divergent_ordinal',
                            ],
                        },
                    },
                    'allOf': [
                        {
                            'if': {
                                'properties': {
                                    'sides': {
                                        'properties': {
                                            'A': {
                                                'properties': {
                                                    'raw_token_ids_retained': {
                                                        'const': True,
                                                    },
                                                },
                                                'required': [
                                                    'raw_token_ids_retained',
                                                ],
                                            },
                                            'B': {
                                                'properties': {
                                                    'raw_token_ids_retained': {
                                                        'const': True,
                                                    },
                                                },
                                                'required': [
                                                    'raw_token_ids_retained',
                                                ],
                                            },
                                        },
                                        'required': [
                                            'A',
                                            'B',
                                        ],
                                    },
                                },
                                'required': [
                                    'sides',
                                ],
                            },
                            'then': {
                                'properties': {
                                    'comparison': {
                                        'properties': {
                                            'first_divergent_index': {
                                                'type': 'integer',
                                                'minimum': 0,
                                            },
                                            'greedy_exact_match': {
                                                'const': False,
                                            },
                                            'termination_mismatch': {
                                                'const': False,
                                            },
                                        },
                                        'required': [
                                            'first_divergent_index',
                                            'greedy_exact_match',
                                            'termination_mismatch',
                                        ],
                                    },
                                },
                            },
                            'else': {
                                'properties': {
                                    'comparison': {
                                        'properties': {
                                            'first_divergent_index': {
                                                'type': 'null',
                                            },
                                            'greedy_exact_match': {
                                                'type': 'null',
                                            },
                                            'termination_mismatch': {
                                                'const': True,
                                            },
                                            'parity_verdict': {
                                                'const': 'incomplete',
                                            },
                                        },
                                        'required': [
                                            'first_divergent_index',
                                            'greedy_exact_match',
                                            'termination_mismatch',
                                            'parity_verdict',
                                        ],
                                    },
                                },
                            },
                        },
                    ],
                },
            },
            {
                'if': {
                    'properties': {
                        'comparison': {
                            'properties': {
                                'result': {
                                    'const': 'finish_divergence',
                                },
                            },
                            'required': [
                                'result',
                            ],
                        },
                    },
                    'required': [
                        'comparison',
                    ],
                },
                'then': {
                    'properties': {
                        'comparison': {
                            'properties': {
                                'first_divergent_index': {
                                    'type': 'null',
                                },
                                'first_divergent_ordinal': {
                                    'type': 'null',
                                },
                                'termination_mismatch': {
                                    'const': True,
                                },
                            },
                            'required': [
                                'first_divergent_index',
                                'first_divergent_ordinal',
                                'termination_mismatch',
                            ],
                        },
                    },
                    'allOf': [
                        {
                            'if': {
                                'properties': {
                                    'sides': {
                                        'properties': {
                                            'A': {
                                                'properties': {
                                                    'raw_token_ids_retained': {
                                                        'const': True,
                                                    },
                                                },
                                                'required': [
                                                    'raw_token_ids_retained',
                                                ],
                                            },
                                            'B': {
                                                'properties': {
                                                    'raw_token_ids_retained': {
                                                        'const': True,
                                                    },
                                                },
                                                'required': [
                                                    'raw_token_ids_retained',
                                                ],
                                            },
                                        },
                                        'required': [
                                            'A',
                                            'B',
                                        ],
                                    },
                                },
                                'required': [
                                    'sides',
                                ],
                            },
                            'then': {
                                'properties': {
                                    'comparison': {
                                        'properties': {
                                            'greedy_exact_match': {
                                                'const': False,
                                            },
                                        },
                                        'required': [
                                            'greedy_exact_match',
                                        ],
                                    },
                                },
                            },
                            'else': {
                                'properties': {
                                    'comparison': {
                                        'properties': {
                                            'greedy_exact_match': {
                                                'type': 'null',
                                            },
                                            'parity_verdict': {
                                                'const': 'incomplete',
                                            },
                                        },
                                        'required': [
                                            'greedy_exact_match',
                                            'parity_verdict',
                                        ],
                                    },
                                },
                            },
                        },
                    ],
                },
            },
            {
                'if': {
                    'properties': {
                        'comparison': {
                            'properties': {
                                'result': {
                                    'const': 'identical',
                                },
                            },
                            'required': [
                                'result',
                            ],
                        },
                    },
                    'required': [
                        'comparison',
                    ],
                },
                'then': {
                    'properties': {
                        'sides': {
                            'properties': {
                                'A': {
                                    'properties': {
                                        'raw_token_ids_retained': {
                                            'const': True,
                                        },
                                    },
                                    'required': [
                                        'raw_token_ids_retained',
                                    ],
                                },
                                'B': {
                                    'properties': {
                                        'raw_token_ids_retained': {
                                            'const': True,
                                        },
                                    },
                                    'required': [
                                        'raw_token_ids_retained',
                                    ],
                                },
                            },
                            'required': [
                                'A',
                                'B',
                            ],
                        },
                        'comparison': {
                            'properties': {
                                'first_divergent_index': {
                                    'type': 'null',
                                },
                                'first_divergent_ordinal': {
                                    'type': 'null',
                                },
                                'greedy_exact_match': {
                                    'const': True,
                                },
                                'termination_mismatch': {
                                    'const': False,
                                },
                                'result': {
                                    'const': 'identical',
                                },
                            },
                            'required': [
                                'first_divergent_index',
                                'first_divergent_ordinal',
                                'greedy_exact_match',
                                'termination_mismatch',
                                'result',
                            ],
                        },
                    },
                },
            },
        ],
    }


def _json_type_matches(instance, expected: str) -> bool:
    if expected == "null":
        return instance is None
    if expected == "boolean":
        return type(instance) is bool
    if expected == "object":
        return isinstance(instance, dict)
    if expected == "array":
        return isinstance(instance, list)
    if expected == "string":
        return isinstance(instance, str)
    if expected == "integer":
        return type(instance) is int
    if expected == "number":
        return type(instance) in (int, float) and not isinstance(instance, bool)
    return False


def _json_equal(left, right) -> bool:
    if type(left) is bool or type(right) is bool:
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return left == right
    return left == right


def _check_exported_schema(instance, schema, path="$"):
    if schema is True:
        return
    if schema is False:
        raise RecordError(f"exported schema violation at {path}: schema is false")
    if not isinstance(schema, dict):
        raise RecordError(f"exported schema violation at {path}: schema must be an object or boolean")
    if "type" in schema:
        expected = schema["type"]
        options = expected if isinstance(expected, list) else [expected]
        if not any(_json_type_matches(instance, option) for option in options):
            raise RecordError(f"exported schema violation at {path}: expected type {options}")
        if isinstance(instance, float) and not math.isfinite(instance):
            raise RecordError(f"exported schema violation at {path}: non-finite number")
    if "const" in schema:
        if not _json_equal(instance, schema["const"]):
            raise RecordError(f"exported schema violation at {path}: expected const {schema['const']!r}")
    if "enum" in schema:
        if not any(_json_equal(instance, option) for option in schema["enum"]):
            raise RecordError(f"exported schema violation at {path}: value not in enum")
    if isinstance(instance, str):
        if "minLength" in schema and len(instance) < schema["minLength"]:
            raise RecordError(f"exported schema violation at {path}: shorter than minLength")
        if "pattern" in schema and not re.search(schema["pattern"], instance):
            raise RecordError(f"exported schema violation at {path}: does not match pattern")
    if type(instance) in (int, float) and not isinstance(instance, bool):
        if "minimum" in schema and instance < schema["minimum"]:
            raise RecordError(f"exported schema violation at {path}: below minimum")
        if "maximum" in schema and instance > schema["maximum"]:
            raise RecordError(f"exported schema violation at {path}: above maximum")
        if "exclusiveMinimum" in schema and not instance > schema["exclusiveMinimum"]:
            raise RecordError(f"exported schema violation at {path}: not above exclusiveMinimum")
        if "exclusiveMaximum" in schema and not instance < schema["exclusiveMaximum"]:
            raise RecordError(f"exported schema violation at {path}: not below exclusiveMaximum")
    if isinstance(instance, list) and "items" in schema:
        items_schema = schema["items"]
        if isinstance(items_schema, list):
            for index, item_schema in enumerate(items_schema):
                if index < len(instance):
                    _check_exported_schema(instance[index], item_schema, f"{path}[{index}]")
        else:
            for index, item in enumerate(instance):
                _check_exported_schema(item, items_schema, f"{path}[{index}]")
    if isinstance(instance, dict):
        if "minProperties" in schema and len(instance) < schema["minProperties"]:
            raise RecordError(f"exported schema violation at {path}: fewer than minProperties")
        properties = schema.get("properties", {})
        for key in schema.get("required", []):
            if key not in instance:
                raise RecordError(f"exported schema violation at {path}: missing required property {key}")
        if "additionalProperties" in schema:
            additional = schema["additionalProperties"]
            for key, value in instance.items():
                if key in properties:
                    _check_exported_schema(value, properties[key], f"{path}.{key}")
                elif additional is False:
                    raise RecordError(f"exported schema violation at {path}: unexpected property {key}")
                elif isinstance(additional, dict):
                    _check_exported_schema(value, additional, f"{path}.{key}")
        else:
            for key, value in instance.items():
                if key in properties:
                    _check_exported_schema(value, properties[key], f"{path}.{key}")
    if "allOf" in schema:
        for index, subschema in enumerate(schema["allOf"]):
            _check_exported_schema(instance, subschema, f"{path}<allOf[{index}]>")
    if "oneOf" in schema:
        matches = 0
        for subschema in schema["oneOf"]:
            try:
                _check_exported_schema(instance, subschema, path)
            except RecordError:
                continue
            matches += 1
        if matches != 1:
            raise RecordError(f"exported schema violation at {path}: oneOf matched {matches} branches")
    if "not" in schema:
        try:
            _check_exported_schema(instance, schema["not"], path)
        except RecordError:
            pass
        else:
            raise RecordError(f"exported schema violation at {path}: matched forbidden not schema")
    if "if" in schema:
        try:
            _check_exported_schema(instance, schema["if"], path)
        except RecordError:
            condition = False
        else:
            condition = True
        branch = schema.get("then") if condition else schema.get("else")
        if branch is not None:
            _check_exported_schema(instance, branch, path)


def validate_exported_schema(record):
    """Validate a record against the exact exported JSON Schema with stdlib only."""
    _check_exported_schema(record, export_json_schema(), "$")
    return record
