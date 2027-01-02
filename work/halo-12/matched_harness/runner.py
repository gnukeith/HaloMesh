"""Runner adapter boundary: canonical arms, request/result contract, dev runner.

One harness serves both model targets. A model adapter receives a RunnerRequest
with pinned prompt token IDs and returns a SideResult; it never has to know
about study scheduling, statistics or record serialization. If an adapter did
not retain raw token IDs or step metadata it must say so explicitly: the
harness never infers token IDs from visible text and never invents step fields.
"""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Protocol, runtime_checkable

from . import schema
from .schema import (
    CLEAN_STOP_REASONS,
    DRAFT_SOURCES,
    FAILED_STOP_REASONS,
    KERNEL_PATH_KEYS,
    STOP_REASONS,
    TARGETS,
    sha256_json,
)

HARNESS_VERSION = "1.0.0"

ARMS = ("drafting_off", "suffix_only", "learned_dspine2_b8")
ARM_PAIRINGS = (
    ("drafting_off", "suffix_only"),
    ("suffix_only", "learned_dspine2_b8"),
)
NEMOCHONK_ARMS = ("native_drafting_off", "reference_runtime")
NEMOCHONK_PAIRINGS = (("native_drafting_off", "reference_runtime"),)
PINNED_NEMOCHONK_SELECTORS = {
    "runtime": "halomesh-native",
    "drafting": "off",
    "spec_enabled": "false",
    "vision_enabled": "false",
    "prefix_cache": "disabled",
    "output_head": "gguf_output.weight",
    "sampling": "greedy",
}
NEMOCHONK_ARM_SPECIFIC_SELECTORS = {
    "native_drafting_off": {"runtime": "halomesh-native"},
    "reference_runtime": {"runtime": "reference-runtime"},
}
NEMOCHONK_SELECTOR_ORDER = (
    "runtime",
    "drafting",
    "spec_enabled",
    "vision_enabled",
    "prefix_cache",
    "output_head",
    "sampling",
)
PINNED_SELECTORS = {
    "spec_max_active": 3,
    "spec_multi_k": 4,
    "dspine2_min_cum_prob": 0.3,
    "suffix_fallback": "on",
    "suffix_store": "reset_per_run",
    "template_history": "reset_per_run",
    "hip_graphs": "0 (explicit in installed options.json)",
    "cp_graph": "0 (default; omitted from options.json; ordinary-14.py:141 treats absence as 0)",
    "state_hash_algo": "sha256-json-v1",
}
ARM_SPECIFIC_SELECTORS = {
    "drafting_off": {"spec_enabled": 0, "dspine2_k": 0},
    "suffix_only": {"spec_enabled": 1, "dspine2_k": 0},
    "learned_dspine2_b8": {"spec_enabled": 1, "dspine2_k": 8},
}
SELECTOR_ORDER = (
    "spec_enabled",
    "spec_max_active",
    "spec_multi_k",
    "dspine2_k",
    "dspine2_min_cum_prob",
    "suffix_fallback",
    "suffix_store",
    "template_history",
    "hip_graphs",
    "cp_graph",
    "state_hash_algo",
)
OPTIONS_PROVENANCE = {
    "HIP_GRAPHS": {"value": "0", "provenance": "explicit in installed options.json"},
    "CP_GRAPH": {
        "value": "0",
        "provenance": "omitted from installed options.json; compiled default false; ordinary-14.py:141 treats absence as 0",
    },
}
BASE_ENV = {"HIP_GRAPHS": "0"}
RESET_PROTOCOL = {
    "suffix_store": "cleared",
    "template_history": "reset",
}
DIAGNOSTIC_SELECTOR = "verify_row_count"
KERNEL_BOUNDARIES = (1, 2, 16, 17, 32, 33, 48, 64, 65)


def arms_for_target(target: str = "spellbreak"):
    if target == "nemochonk":
        return NEMOCHONK_ARMS
    if target == "spellbreak":
        return ARMS
    raise ValueError("target must be spellbreak or nemochonk")


def arm_selectors(arm: str, target: str = "spellbreak") -> dict:
    if target == "nemochonk":
        if arm not in NEMOCHONK_ARMS:
            raise ValueError(f"unknown nemochonk arm: {arm}")
        merged = dict(PINNED_NEMOCHONK_SELECTORS)
        merged.update(NEMOCHONK_ARM_SPECIFIC_SELECTORS[arm])
        return {key: merged[key] for key in NEMOCHONK_SELECTOR_ORDER}
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    merged = dict(PINNED_SELECTORS)
    merged.update(ARM_SPECIFIC_SELECTORS[arm])
    return {key: merged[key] for key in SELECTOR_ORDER}


def _env_value(value) -> str:
    if isinstance(value, bool):
        return "1" if value else "0"
    if isinstance(value, float):
        return f"{value:g}"
    return str(value)


def arm_env(arm: str, target: str = "spellbreak") -> dict:
    selectors = arm_selectors(arm, target=target)
    if target == "nemochonk":
        return {
            "HALOMESH_SPEC_ENABLED": "false",
            "HALOMESH_VISION_ENABLED": "false",
            "HALOMESH_DRAFTER_BYTES": "0",
        }
    env = {
        "SPEC_ENABLED": _env_value(selectors["spec_enabled"]),
        "SPEC_MAX_ACTIVE": _env_value(selectors["spec_max_active"]),
        "SPEC_MULTI_K": _env_value(selectors["spec_multi_k"]),
        "DSPINE2_K": _env_value(selectors["dspine2_k"]),
        "DSPINE2_MIN_CUM_PROB": _env_value(selectors["dspine2_min_cum_prob"]),
        "SUFFIX_FALLBACK": _env_value(selectors["suffix_fallback"]),
        "SUFFIX_STORE": _env_value(selectors["suffix_store"]),
        "TEMPLATE_HISTORY": _env_value(selectors["template_history"]),
        "STATE_HASH_ALGO": _env_value(selectors["state_hash_algo"]),
    }
    env.update(BASE_ENV)
    return env


def pair_toggle(arm_a: str, arm_b: str, target: str = "spellbreak") -> str:
    arms = arms_for_target(target)
    order = NEMOCHONK_SELECTOR_ORDER if target == "nemochonk" else SELECTOR_ORDER
    if arm_a not in arms or arm_b not in arms:
        raise ValueError("unknown arm in pairing")
    if arm_a == arm_b:
        raise ValueError("matched pair requires two different arms")
    sel_a = arm_selectors(arm_a, target=target)
    sel_b = arm_selectors(arm_b, target=target)
    changed = [key for key in order if sel_a[key] != sel_b[key]]
    if len(changed) != 1:
        raise ValueError(f"pair {arm_a}/{arm_b} is not a single-toggle pairing: changed={changed}")
    return changed[0]


def pair_slug(arm_a: str, arm_b: str) -> str:
    return f"{arm_a}_vs_{arm_b}"


def diagnostic_selectors(arm: str, row_count: int, target: str = "spellbreak") -> dict:
    if target != "spellbreak":
        raise ValueError("verify_row_count diagnostic pairs are Spellbreak-specific")
    if arm not in ARMS:
        raise ValueError(f"unknown arm: {arm}")
    if type(row_count) is not int or row_count < 1:
        raise ValueError("verify_row_count must be a positive integer")
    selectors = arm_selectors(arm)
    selectors[DIAGNOSTIC_SELECTOR] = row_count
    return selectors


def kernel_path_for_row_count(row_count: int) -> dict:
    """Synthetic model of Rias's row-count kernel boundaries (dev only)."""
    if type(row_count) is not int or row_count < 1:
        raise ValueError("row_count must be a positive integer")
    if row_count <= 1:
        gemm = "gemv"
    elif row_count <= 16:
        gemm = "gemm"
    else:
        gemm = "wmma"
    small_gemm = "waves" if row_count <= 16 else "bands"
    moe = "fused_dedup" if row_count <= 32 else "grouped"
    if row_count < 48:
        attention = "prefill_paired_qkv"
    elif row_count < 64:
        attention = "prefill_paired_qkv_split48"
    elif row_count == 64:
        attention = "prefill_paired_qkv_split64"
    else:
        attention = "prefill_paired_qkv_split65plus"
    return {"gemm": gemm, "small_gemm": small_gemm, "moe": moe, "attention": attention}


def kernel_signature(kernel_path: dict) -> str:
    return sha256_json(kernel_path)[:16]


def utc_now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def sanitize_error_text(value, *, secrets=()) -> str:
    """Scrub credentials/token patterns from exception text and truncate it."""
    text = value if isinstance(value, str) else str(value)
    for secret in secrets or ():
        if isinstance(secret, str) and secret:
            text = text.replace(secret, "[redacted]")
    text = re.sub(r"(?i)(authorization\s*[:=]\s*['\"]?\s*bearer\s+)[^\s,'\"\}]+", r"\1[redacted]", text)
    text = re.sub(r"(?i)\bbearer\s+[A-Za-z0-9._~+/=-]{4,}", "Bearer [redacted]", text)
    text = re.sub(r"(?i)((?:api[_-]?key|receipt_key|secret|token)\s*[:=]\s*['\"]?)[^\s,'\"\}]+", r"\1[redacted]", text)
    text = re.sub(r"(?i)(['\"]?(?:api[_-]?key|authorization|receipt_key|secret|token)['\"]?\s*:\s*['\"])[^'\"]+", r"\1[redacted]", text)
    return text[:400]


@dataclass(frozen=True)
class SamplingConfig:
    mode: str = "greedy"
    temperature: float = 0.0
    top_p: float = 1.0
    seed: int = 0
    sampler: str = "greedy"

    def __post_init__(self):
        if self.mode not in schema.SAMPLING_MODES:
            raise ValueError("sampling mode must be greedy or positive_temp")
        if not isinstance(self.sampler, str) or not self.sampler:
            raise ValueError("sampler must be a non-empty string")
        if type(self.seed) is not int or self.seed < 0:
            raise ValueError("seed must be a non-negative integer")
        if not isinstance(self.top_p, (int, float)) or isinstance(self.top_p, bool):
            raise ValueError("top_p must be numeric")
        if not (0 < self.top_p <= 1):
            raise ValueError("top_p must be in (0, 1]")
        if not isinstance(self.temperature, (int, float)) or isinstance(self.temperature, bool):
            raise ValueError("temperature must be numeric")
        if self.mode == "greedy":
            if self.temperature != 0:
                raise ValueError("greedy sampling requires temperature 0")
        else:
            if not (self.temperature > 0):
                raise ValueError("positive_temp sampling requires temperature > 0")

    @classmethod
    def greedy(cls) -> "SamplingConfig":
        return cls(mode="greedy", temperature=0.0, top_p=1.0, seed=0, sampler="greedy")

    @classmethod
    def positive_temp(cls, *, temperature: float, top_p: float, seed: int, sampler: str) -> "SamplingConfig":
        return cls(
            mode="positive_temp",
            temperature=float(temperature),
            top_p=float(top_p),
            seed=int(seed),
            sampler=sampler,
        )

    def to_dict(self) -> dict:
        return {
            "mode": self.mode,
            "temperature": self.temperature,
            "top_p": self.top_p,
            "seed": self.seed,
            "sampler": self.sampler,
        }

    def with_seed(self, seed: int) -> "SamplingConfig":
        return SamplingConfig(
            mode=self.mode,
            temperature=self.temperature,
            top_p=self.top_p,
            seed=seed,
            sampler=self.sampler,
        )


def make_step(
    *,
    step: int,
    committed_token_ids=(),
    draft_token_ids=(),
    draft_accepted: int = 0,
    draft_rejected: int = 0,
    rollback: bool = False,
    verify_row_count: int = 0,
    verify_count: int = 0,
    rejected_count: int = 0,
    journal_restore_count: int = 0,
    draft_source: str = "none",
    suffix_store_hits: int = 0,
    kernel_path: dict | None = None,
    graph_id: str = "",
    replay_path: str = "",
    routing_fingerprint: str = "",
    state_hash_before: str = "",
    state_hash_after: str = "",
    t_draft_ms: float = 0.0,
    t_verify_ms: float = 0.0,
    t_rollback_ms: float = 0.0,
    t_commit_ms: float = 0.0,
) -> dict:
    if kernel_path is None:
        kernel_path = {key: "unrecorded" for key in KERNEL_PATH_KEYS}
    if not isinstance(kernel_path, dict) or set(kernel_path) != set(KERNEL_PATH_KEYS):
        raise ValueError("kernel_path must carry gemm, small_gemm, moe and attention")
    if draft_source not in DRAFT_SOURCES:
        raise ValueError(f"draft_source must be one of {DRAFT_SOURCES}")
    return {
        "step": int(step),
        "committed_token_ids": [int(token) for token in committed_token_ids],
        "draft_token_ids": [int(token) for token in draft_token_ids],
        "draft_accepted": int(draft_accepted),
        "draft_rejected": int(draft_rejected),
        "rollback": bool(rollback),
        "verify_row_count": int(verify_row_count),
        "verify_count": int(verify_count),
        "rejected_count": int(rejected_count),
        "journal_restore_count": int(journal_restore_count),
        "draft_source": draft_source,
        "suffix_store_hits": int(suffix_store_hits),
        "kernel_path": {key: str(kernel_path[key]) for key in KERNEL_PATH_KEYS},
        "graph_id": str(graph_id),
        "replay_path": str(replay_path),
        "routing_fingerprint": str(routing_fingerprint),
        "state_hash_before": str(state_hash_before),
        "state_hash_after": str(state_hash_after),
        "t_draft_ms": float(t_draft_ms),
        "t_verify_ms": float(t_verify_ms),
        "t_rollback_ms": float(t_rollback_ms),
        "t_commit_ms": float(t_commit_ms),
    }


class StepRecorder:
    """Collects schema-shaped step records without inventing missing fields."""

    def __init__(self):
        self._steps: list[dict] = []

    def add(self, **kwargs) -> dict:
        step = make_step(step=len(self._steps), **kwargs)
        self._steps.append(step)
        return step

    def steps(self) -> list[dict]:
        return list(self._steps)


def _empty_ttft():
    return {"cold_ms": None, "warm_prefix_ms": None, "queued_ms": None}


def _empty_decode():
    return {
        "tokens_per_s": None,
        "concurrent_aggregate_tokens_per_s": None,
        "slowest_stream_tokens_per_s": None,
        "rolling_10s_min_tokens": None,
        "itl_p99_ms": None,
        "tokens_per_step": None,
        "ms_per_step": None,
    }


def _empty_prefill():
    return {
        "cold_prefill_tokens_per_s": None,
        "cached_tokens": None,
        "new_prefill_tokens": None,
        "prefill_truncated": None,
    }


def _empty_phases():
    return {
        "queue": None,
        "prefill": None,
        "draft": None,
        "verify": None,
        "rollback": None,
        "commit": None,
        "first_visible": None,
        "total": None,
    }


def _empty_resources():
    return {"peak_memory_bytes": None, "utilization": None}


def performance_template() -> dict:
    return {
        "ttft": _empty_ttft(),
        "decode": _empty_decode(),
        "prefill": _empty_prefill(),
        "phases_ms": _empty_phases(),
        "resources": _empty_resources(),
    }


def _finite_or_none(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, (int, float)) and math.isfinite(value):
        return value
    return None


def build_performance(
    *,
    ttft: dict | None = None,
    decode: dict | None = None,
    prefill: dict | None = None,
    phases_ms: dict | None = None,
    resources: dict | None = None,
) -> dict:
    perf = performance_template()
    for section, values in (
        ("ttft", ttft),
        ("decode", decode),
        ("prefill", prefill),
        ("phases_ms", phases_ms),
        ("resources", resources),
    ):
        if isinstance(values, dict):
            for key in perf[section]:
                if key in values:
                    value = values[key]
                    if key == "prefill_truncated":
                        perf[section][key] = value if isinstance(value, bool) else None
                    elif key == "cached_tokens" or key == "new_prefill_tokens":
                        perf[section][key] = int(value) if type(value) is int else None
                    elif key == "peak_memory_bytes":
                        perf[section][key] = int(value) if type(value) is int else None
                    else:
                        perf[section][key] = _finite_or_none(value)
    return perf


@dataclass(frozen=True)
class RunnerRequest:
    run_id: str
    target: str
    workload_id: str
    prompt_token_ids: tuple[int, ...]
    max_new_tokens: int
    arm: str
    selectors: dict
    env: dict
    sampling: SamplingConfig
    lane: int = 0
    streams: int = 1
    stream_index: int = 0
    warm_prefix: bool = False
    cold_cache: bool = True
    prefix_cache: str = "cold"
    warm_prefix_tokens: int = 0
    instrument_steps: bool = True
    reset_suffix_store: bool = True
    reset_template_history: bool = True
    scope_key: str = ""
    verify_row_count_override: int | None = None
    diagnostic: dict | None = None
    timeout_ms: float = 30000.0
    prompt_token_ids_file: str | None = None
    prompt_token_ids_file_sha256: str | None = None
    prompt_text: str | None = None
    probe_sample_index: int | None = None
    fresh_launch_required: bool = True
    revision: dict = field(default_factory=dict)

    def __post_init__(self):
        if not self.run_id:
            raise ValueError("run_id required")
        if self.target not in TARGETS:
            raise ValueError("target must be spellbreak or nemochonk")
        schema.validate_token_ids(list(self.prompt_token_ids), "prompt_token_ids", allow_empty=False)
        if type(self.max_new_tokens) is not int or self.max_new_tokens < 1:
            raise ValueError("max_new_tokens must be a positive integer")
        if not isinstance(self.selectors, dict) or not self.selectors:
            raise ValueError("selectors required")
        if not isinstance(self.env, dict):
            raise ValueError("env must be an object")
        if self.prefix_cache not in schema.PREFIX_CACHE_STATES:
            raise ValueError("prefix_cache must be cold or warm_prefix_hit")
        if type(self.warm_prefix_tokens) is not int or self.warm_prefix_tokens < 0:
            raise ValueError("warm_prefix_tokens must be a non-negative integer")
        if self.prefix_cache == "cold" and self.warm_prefix_tokens != 0:
            raise ValueError("cold prefix cache requires warm_prefix_tokens == 0")
        if self.prefix_cache == "warm_prefix_hit" and self.warm_prefix_tokens < 1:
            raise ValueError("warm_prefix_hit requires warm_prefix_tokens >= 1")
        if not isinstance(self.revision, dict):
            raise ValueError("revision must be an object")

    def request_record(self) -> dict:
        prompt_record = (
            {
                "prompt_token_ids": None,
                "prompt_token_ids_file": self.prompt_token_ids_file,
                "prompt_token_ids_file_sha256": self.prompt_token_ids_file_sha256,
                "prompt_token_count": len(self.prompt_token_ids),
            }
            if self.prompt_token_ids_file
            else {"prompt_token_ids": list(self.prompt_token_ids)}
        )
        return {
            "run_id": self.run_id,
            "target": self.target,
            "workload_id": self.workload_id,
            **prompt_record,
            "max_new_tokens": self.max_new_tokens,
            "arm": self.arm,
            "selectors": dict(self.selectors),
            "env": dict(self.env),
            "sampling": self.sampling.to_dict(),
            "lane": self.lane,
            "streams": self.streams,
            "stream_index": self.stream_index,
            "warm_prefix": self.warm_prefix,
            "cold_cache": self.cold_cache,
            "prefix_cache": self.prefix_cache,
            "warm_prefix_tokens": self.warm_prefix_tokens,
            "instrument_steps": self.instrument_steps,
            "reset_suffix_store": self.reset_suffix_store,
            "reset_template_history": self.reset_template_history,
            "scope_key": self.scope_key,
            "verify_row_count_override": self.verify_row_count_override,
            "diagnostic": dict(self.diagnostic) if isinstance(self.diagnostic, dict) else None,
            "timeout_ms": self.timeout_ms,
            "probe_sample_index": self.probe_sample_index,
            "fresh_launch_required": self.fresh_launch_required,
            "revision": dict(self.revision),
        }


@dataclass
class SideResult:
    run_id: str
    status: str = "completed"
    tokens: list[int] | None = None
    raw_token_ids_retained: bool = True
    text: str = ""
    stop_reason: str = "eos"
    tokens_committed: int | None = None
    prompt_tokens_consumed: int | None = None
    truncated_input: bool = False
    answer_key_match: bool | None = None
    truncated: bool = False
    reasoning_only: bool = False
    first_visible_ms: float | None = None
    steps: list[dict] | None = None
    steps_instrumented: bool = False
    performance: dict | None = None
    instrumentation: dict | None = None
    reset_protocol: dict = field(default_factory=dict)
    controller_evidence: dict = field(default_factory=dict)
    missing_evidence: list[str] = field(default_factory=list)
    identity: dict = field(default_factory=dict)
    started_at: str = ""
    ended_at: str = ""
    error: str | None = None
    raw_finish: str | None = None
    attempts: list[dict] = field(default_factory=list)
    reference: dict | None = None
    observed_prompt_token_ids: list[int] | None = None
    observed_env: dict | None = None

    def normalize(self) -> "SideResult":
        if self.status not in ("completed", "failed", "held"):
            self.status = "failed"
            self.stop_reason = "error"
            self._add_missing("invalid_status")
        if self.stop_reason not in STOP_REASONS:
            self._add_missing("stop_reason_unmapped")
            self.stop_reason = "error"
            if self.status == "completed":
                self.status = "failed"
        if self.status == "completed" and self.stop_reason in FAILED_STOP_REASONS:
            self.status = "held" if self.stop_reason == "memory_hold" else "failed"
        if self.status == "held":
            if self.stop_reason != "memory_hold":
                self.stop_reason = "memory_hold"
        elif self.status == "failed":
            if self.stop_reason not in ("error", "canceled"):
                self.stop_reason = "error"
        if self.status in ("failed", "held"):
            if self.steps_instrumented and self.steps is not None:
                pass
            else:
                self.steps_instrumented = False
                self.steps = None
        if not self.raw_token_ids_retained:
            if self.tokens is not None:
                self._add_missing("raw_token_ids_discarded")
            self.tokens = None
            self._add_missing("raw_token_ids")
        else:
            if isinstance(self.tokens, list):
                if not all(type(token) is int and 0 <= token < (1 << 63) for token in self.tokens):
                    self.raw_token_ids_retained = False
                    self.tokens = None
                    self._add_missing("raw_token_ids")
                    self._add_missing("invalid_raw_token_ids")
            else:
                self.raw_token_ids_retained = False
                self.tokens = None
                self._add_missing("raw_token_ids")
        if self.raw_token_ids_retained:
            if self.tokens_committed is None:
                self.tokens_committed = len(self.tokens)
            elif type(self.tokens_committed) is not int or self.tokens_committed < 0:
                self.tokens_committed = len(self.tokens)
                self._add_missing("tokens_committed_mismatch")
            elif self.tokens_committed != len(self.tokens):
                self._add_missing("tokens_committed_mismatch")
        else:
            if self.tokens_committed is None or type(self.tokens_committed) is not int or self.tokens_committed < 0:
                self.tokens_committed = 0
        if self.steps_instrumented:
            if not isinstance(self.steps, list):
                self.steps_instrumented = False
                self.steps = None
                self._add_missing("step_metadata")
            else:
                try:
                    schema.validate_steps(self.steps, f"sides.{self.run_id}.steps")
                except schema.RecordError:
                    self.steps_instrumented = False
                    self.steps = None
                    self._add_missing("step_metadata")
                    self._add_missing("invalid_step_metadata")
                else:
                    instr = self.instrumentation if isinstance(self.instrumentation, dict) else {}
                    if not instr.get("draft_source_by_step"):
                        self._add_missing("draft_source")
        else:
            self.steps = None
            self._add_missing("step_metadata")
        if self.truncated is None:
            self.truncated = False
        self.truncated = bool(self.truncated or self.stop_reason == "max_tokens")
        self.reasoning_only = bool(self.reasoning_only)
        if self.prompt_tokens_consumed is not None:
            if type(self.prompt_tokens_consumed) is not int or self.prompt_tokens_consumed < 0:
                self.prompt_tokens_consumed = None
                self._add_missing("prompt_tokens_consumed_invalid")
        self.truncated_input = bool(self.truncated_input)
        if self.answer_key_match is not None and type(self.answer_key_match) is not bool:
            self.answer_key_match = None
            self._add_missing("answer_key_match_invalid")
        if not isinstance(self.text, str):
            self.text = ""
        if not self.started_at:
            self.started_at = utc_now()
        if not self.ended_at:
            self.ended_at = self.started_at
        if self.first_visible_ms is not None:
            if isinstance(self.first_visible_ms, bool) or not isinstance(self.first_visible_ms, (int, float)) or not math.isfinite(self.first_visible_ms) or self.first_visible_ms < 0:
                self.first_visible_ms = None
                self._add_missing("first_visible_ms")
        if self.performance is None:
            self.performance = {}
        if not isinstance(self.performance, dict):
            self.performance = {}
        if self.instrumentation is None:
            self.instrumentation = {}
        if not isinstance(self.instrumentation, dict):
            self.instrumentation = {}
        if not isinstance(self.reset_protocol, dict):
            self.reset_protocol = {}
        if not isinstance(self.controller_evidence, dict):
            self.controller_evidence = {}
            self._add_missing("controller_evidence_invalid")
        if not self.controller_evidence:
            self._add_missing("controller_evidence_unrecorded")
        if not isinstance(self.identity, dict):
            self.identity = {}
        if not isinstance(self.attempts, list):
            self.attempts = []
        if self.reference is not None and not isinstance(self.reference, dict):
            self.reference = None
            self._add_missing("reference_identity_invalid")
        if self.observed_prompt_token_ids is not None:
            if not isinstance(self.observed_prompt_token_ids, list) or not all(
                type(token) is int and 0 <= token <= (1 << 63) - 1 for token in self.observed_prompt_token_ids
            ):
                self.observed_prompt_token_ids = None
                self._add_missing("observed_prompt_token_ids_invalid")
        if self.observed_env is not None and not isinstance(self.observed_env, dict):
            self.observed_env = None
            self._add_missing("observed_env_invalid")
        telemetry_fields = (
            "performance", "instrumentation", "controller_evidence", "reset_protocol",
            "identity", "reference", "attempts", "observed_env",
        )
        for field_name in telemetry_fields:
            field_value = getattr(self, field_name)
            if field_value is None:
                continue
            sanitized, changed = schema.sanitize_nonfinite(field_value)
            if changed:
                setattr(self, field_name, sanitized)
                self._add_missing("non_finite_metric")
        return self

    def _add_missing(self, *items):
        for item in items:
            if item and item not in self.missing_evidence:
                self.missing_evidence.append(item)

    def to_side(
        self,
        *,
        label: str,
        sampling: dict,
        artifact_path: str,
        artifact_sha256: str,
        prompt_token_count: int | None = None,
    ) -> dict:
        self.normalize()
        consumed = self.prompt_tokens_consumed
        if consumed is None:
            consumed = 0
            self._add_missing("prompt_tokens_consumed_unreported")
        if prompt_token_count is not None and consumed != prompt_token_count:
            self.truncated_input = True
        if self.truncated_input:
            self._add_missing("input_truncated")
        return {
            "label": label,
            "run_id": self.run_id,
            "started_at": self.started_at,
            "ended_at": self.ended_at,
            "sampling": dict(sampling),
            "tokens": list(self.tokens) if self.raw_token_ids_retained and self.tokens is not None else None,
            "raw_token_ids_retained": bool(self.raw_token_ids_retained),
            "text": self.text,
            "stop_reason": self.stop_reason,
            "tokens_committed": int(self.tokens_committed or 0),
            "prompt_tokens_consumed": int(consumed),
            "truncated_input": bool(self.truncated_input),
            "answer_key_match": self.answer_key_match,
            "truncated": bool(self.truncated),
            "reasoning_only": bool(self.reasoning_only),
            "first_visible_ms": self.first_visible_ms,
            "steps_instrumented": bool(self.steps_instrumented),
            "steps": [dict(step) for step in self.steps] if self.steps_instrumented and self.steps is not None else None,
            "artifact_path": artifact_path,
            "artifact_sha256": artifact_sha256,
        }

    def side_extras(self) -> dict:
        self.normalize()
        return {
            "status": self.status,
            "performance": dict(self.performance or {}),
            "missing_evidence": list(self.missing_evidence),
            "instrumentation": dict(self.instrumentation or {}),
            "reset_protocol": dict(self.reset_protocol or {}),
            "controller_evidence": dict(self.controller_evidence or {}),
            "identity": dict(self.identity or {}),
            "error": self.error,
            "raw_finish": self.raw_finish,
            "attempts": list(self.attempts),
            "reference": dict(self.reference) if isinstance(self.reference, dict) else None,
            "prompt_tokens_consumed": self.prompt_tokens_consumed,
            "truncated_input": bool(self.truncated_input),
            "answer_key_match": self.answer_key_match,
            "observed_prompt_token_ids_sha256": (
                schema.sha256_token_ids(self.observed_prompt_token_ids)
                if isinstance(self.observed_prompt_token_ids, list)
                else None
            ),
            "observed_prompt_token_count": (
                len(self.observed_prompt_token_ids)
                if isinstance(self.observed_prompt_token_ids, list)
                else None
            ),
            "observed_env": dict(self.observed_env) if isinstance(self.observed_env, dict) else None,
        }

    def artifact_payload(self, request: RunnerRequest) -> dict:
        self.normalize()
        return {
            "run_id": self.run_id,
            "request": request.request_record(),
            "result": {
                "status": self.status,
                "tokens": list(self.tokens) if self.raw_token_ids_retained and self.tokens is not None else None,
                "raw_token_ids_retained": bool(self.raw_token_ids_retained),
                "text": self.text,
                "stop_reason": self.stop_reason,
                "tokens_committed": int(self.tokens_committed or 0),
                "prompt_tokens_consumed": self.prompt_tokens_consumed,
                "truncated_input": bool(self.truncated_input),
                "answer_key_match": self.answer_key_match,
                "truncated": bool(self.truncated),
                "reasoning_only": bool(self.reasoning_only),
                "first_visible_ms": self.first_visible_ms,
                "steps_instrumented": bool(self.steps_instrumented),
                "steps": self.steps if self.steps_instrumented else None,
                "performance": dict(self.performance or {}),
                "instrumentation": dict(self.instrumentation or {}),
                "reset_protocol": dict(self.reset_protocol or {}),
                "controller_evidence": dict(self.controller_evidence or {}),
                "missing_evidence": list(self.missing_evidence),
                "identity": dict(self.identity or {}),
                "started_at": self.started_at,
                "ended_at": self.ended_at,
                "error": self.error,
                "raw_finish": self.raw_finish,
                "attempts": list(self.attempts),
                "reference": dict(self.reference) if isinstance(self.reference, dict) else None,
                "observed_prompt_token_ids_sha256": (
                    schema.sha256_token_ids(self.observed_prompt_token_ids)
                    if isinstance(self.observed_prompt_token_ids, list)
                    else None
                ),
                "observed_prompt_token_count": (
                    len(self.observed_prompt_token_ids)
                    if isinstance(self.observed_prompt_token_ids, list)
                    else None
                ),
                "observed_env": dict(self.observed_env) if isinstance(self.observed_env, dict) else None,
            },
        }


@runtime_checkable
class ModelRunner(Protocol):
    identity: dict

    def generate(self, request: RunnerRequest) -> SideResult: ...


@runtime_checkable
class ControllerBackend(Protocol):
    def identity(self) -> dict: ...

    def generate_raw(self, request: RunnerRequest) -> dict: ...


def _digest(*parts) -> bytes:
    joined = "\x1f".join(str(part) for part in parts).encode("utf-8")
    return hashlib.sha256(joined).digest()


SYNTH_TOKEN_MIN = 2
SYNTH_TOKEN_MAX = 257
SYNTH_WEIGHTS = (0.70, 0.15, 0.10, 0.05)
SYNTH_BIAS_WEIGHTS = (0.05, 0.10, 0.15, 0.70)


class SyntheticRunner:
    """Deterministic, synthetic dev-only backend used to qualify the harness.

    It performs no model inference, no network or hardware access, and every
    record it produces carries synthetic=true in extras. Faults can be injected
    per arm to exercise divergence classification, failures, holds, truncation,
    reasoning-only outputs, missing raw token IDs and missing step metadata.
    """

    def __init__(
        self,
        *,
        identity: dict | None = None,
        faults: dict | None = None,
        clock=None,
        model_name: str = "synthetic-dev",
    ):
        self.model_name = model_name
        self.identity = dict(identity or {})
        if not self.identity:
            self.identity = {
                "model": model_name,
                "weights_sha256": _digest("synthetic-weights", model_name).hex(),
                "runtime": f"synthetic-runner/{HARNESS_VERSION}",
                "synthetic": True,
            }
        self.faults = dict(faults or {})
        self.clock = clock or utc_now

    @staticmethod
    def _reset_protocol(request: RunnerRequest) -> dict:
        return {
            "suffix_store": RESET_PROTOCOL["suffix_store"],
            "template_history": RESET_PROTOCOL["template_history"],
            "scope_key": request.scope_key or "synthetic-default",
        }

    @staticmethod
    def _controller_evidence(request: RunnerRequest) -> dict:
        sampling = request.sampling.to_dict()
        prompt_sha = schema.sha256_token_ids(list(request.prompt_token_ids))
        try:
            observed_env = arm_env(request.arm, target=request.target)
        except Exception:
            observed_env = dict(request.env or {})
        cached_tokens = (
            min(max(0, int(request.warm_prefix_tokens)), len(request.prompt_token_ids))
            if request.prefix_cache == "warm_prefix_hit"
            else 0
        )
        observed_controls = {
            "max_new_tokens": request.max_new_tokens,
            "sampling": sampling,
            "selectors": dict(request.selectors),
            "revision": dict(request.revision or {}),
            "cache_state": {
                "prefix_cache": request.prefix_cache,
                "warm_prefix_tokens": request.warm_prefix_tokens,
                "cached_tokens": cached_tokens,
            },
        }
        return {
            "controller": "synthetic-runner",
            "invocation": f"synthetic-invocation:{request.run_id}",
            "receipt_reference": f"synthetic-receipt:{request.run_id}",
            "fresh_launch": True,
            "fresh_launch_receipt_reference": f"synthetic-launch:{request.run_id}",
            "restoration_receipt_reference": f"synthetic-restoration:{request.run_id}",
            "reset_receipt_reference": f"synthetic-reset:{request.run_id}",
            "matched_summary_sha256": schema.sha256_json(
                {
                    "run_id": request.run_id,
                    "prompt_token_ids_sha256": prompt_sha,
                    "max_new_tokens": request.max_new_tokens,
                    "sampling": sampling,
                    "selectors": dict(request.selectors),
                }
            ),
            "prompt_token_ids_sha256": prompt_sha,
            "max_new_tokens": request.max_new_tokens,
            "sampling": sampling,
            "selectors": dict(request.selectors),
            "revision": dict(request.revision or {}),
            "cache_state": {
                "prefix_cache": request.prefix_cache,
                "warm_prefix_tokens": request.warm_prefix_tokens,
            },
            "reset_mechanism": "isolated synthetic scope per request",
            "reset_observed": dict(RESET_PROTOCOL),
            "observed_env": observed_env,
            "observed_controls": observed_controls,
            "synthetic": True,
        }

    def _fault(self, arm: str) -> dict:
        merged = {}
        for key in ("*", arm):
            value = self.faults.get(key)
            if isinstance(value, dict):
                merged.update(value)
        return merged

    def _sample_positive_temp(self, request: RunnerRequest, prompt_hash: str, weights) -> int:
        prompt_digest = _digest("synth-vocab", prompt_hash, request.workload_id)
        base = SYNTH_TOKEN_MIN + (prompt_digest[0] % 200)
        categories = [base, base + 1, base + 2, base + 3]
        draw = _digest("synth-sample", prompt_hash, request.sampling.seed, request.workload_id)[0] / 256.0
        total = sum(weights)
        cumulative = 0.0
        for token, weight in zip(categories, weights):
            cumulative += weight / total
            if draw < cumulative:
                return token
        return categories[-1]

    def _perf(self, *, request: RunnerRequest, tokens_len: int, steps_count: int) -> dict:
        prompt_len = len(request.prompt_token_ids)
        arm = request.arm
        streams = max(1, int(request.streams))
        stream_index = max(0, int(request.stream_index))
        if arm == "drafting_off":
            ms_per_token = 20.0
        elif arm == "suffix_only":
            ms_per_token = 14.0
        else:
            ms_per_token = 10.0
        queue_ms = 1.0 + 0.25 * stream_index
        warm_hit = request.prefix_cache == "warm_prefix_hit"
        if warm_hit:
            cached_tokens = min(max(0, int(request.warm_prefix_tokens)), prompt_len)
            new_prefill_tokens = prompt_len - cached_tokens
            prefill_ms = 5.0 + 0.05 * new_prefill_tokens
            cold_prefill_tps = None
        else:
            cached_tokens = 0
            new_prefill_tokens = prompt_len
            prefill_ms = 30.0 + 0.05 * prompt_len
            cold_prefill_tps = prompt_len / (prefill_ms / 1000.0)
        first_visible = queue_ms + prefill_ms
        tokens = max(1, tokens_len)
        decode_ms = ms_per_token * tokens
        total_ms = first_visible + decode_ms
        tokens_per_s = 1000.0 / ms_per_token
        steps_count = max(1, steps_count)
        return build_performance(
            ttft={
                "cold_ms": None if warm_hit else first_visible,
                "warm_prefix_ms": first_visible if warm_hit else queue_ms + prefill_ms * 0.35,
                "queued_ms": queue_ms,
            },
            decode={
                "tokens_per_s": tokens_per_s,
                "concurrent_aggregate_tokens_per_s": tokens_per_s * streams * 0.85,
                "slowest_stream_tokens_per_s": tokens_per_s * max(0.6, 1.0 - 0.05 * stream_index),
                "rolling_10s_min_tokens": tokens_per_s * 10.0 * 0.95,
                "itl_p99_ms": ms_per_token * 1.4,
                "tokens_per_step": tokens / steps_count,
                "ms_per_step": decode_ms / steps_count,
            },
            prefill={
                "cold_prefill_tokens_per_s": cold_prefill_tps,
                "cached_tokens": cached_tokens,
                "new_prefill_tokens": new_prefill_tokens,
                "prefill_truncated": False,
            },
            phases_ms={
                "queue": queue_ms,
                "prefill": prefill_ms,
                "draft": 0.2 * steps_count if arm != "drafting_off" else 0.0,
                "verify": ms_per_token * tokens * 0.5,
                "rollback": 0.3 * steps_count if arm == "learned_dspine2_b8" else 0.0,
                "commit": 0.1 * steps_count,
                "first_visible": first_visible,
                "total": total_ms,
            },
            resources={
                "peak_memory_bytes": 4_200_000_000 + 1024 * prompt_len + 4096 * streams,
                "utilization": round(0.6 + 0.05 * streams, 4),
            },
        )

    def generate(self, request: RunnerRequest) -> SideResult:
        if request.arm not in ARMS:
            raise ValueError(f"unknown arm: {request.arm}")
        if request.target not in TARGETS:
            raise ValueError(f"unknown target: {request.target}")
        fault = self._fault(request.arm)
        if "raise" in fault:
            raise RuntimeError(str(fault["raise"]))
        started = self.clock()
        run_id = request.run_id
        kind = fault.get("kind", "normal")
        prompt_hash = sha256_json(list(request.prompt_token_ids))
        if kind in ("error", "memory_hold", "canceled"):
            status = "held" if kind == "memory_hold" else "failed"
            stop = "memory_hold" if kind == "memory_hold" else ("canceled" if kind == "canceled" else "error")
            result = SideResult(
                run_id=run_id,
                observed_prompt_token_ids=list(request.prompt_token_ids),
                status=status,
                raw_token_ids_retained=False,
                tokens=None,
                text="",
                stop_reason=stop,
                tokens_committed=0,
                prompt_tokens_consumed=0,
                truncated_input=True,
                answer_key_match=None,
                truncated=False,
                reasoning_only=False,
                first_visible_ms=None,
                steps_instrumented=False,
                steps=None,
                performance={},
                instrumentation={},
                reset_protocol=self._reset_protocol(request),
                controller_evidence=self._controller_evidence(request),
                missing_evidence=["synthetic_fault", "input_truncated", "prompt_tokens_consumed_unreported"],
                identity=dict(self.identity),
                started_at=started,
                ended_at=self.clock(),
                error=f"synthetic {kind}",
                raw_finish=kind,
            )
            return result.normalize()

        if request.sampling.mode == "positive_temp":
            weights = fault.get("positive_temp_weights", SYNTH_WEIGHTS)
            if not isinstance(weights, (list, tuple)) or len(weights) != 4:
                raise ValueError("positive_temp_weights must be four numbers")
            token = self._sample_positive_temp(request, prompt_hash, weights)
            tokens = [token]
            stop_reason = "eos"
            truncated = False
            if kind == "truncated":
                tokens = [token] * request.max_new_tokens
                stop_reason = "max_tokens"
                truncated = True
            elif kind == "no_raw_token_ids":
                result = SideResult(
                    run_id=run_id,
                observed_prompt_token_ids=list(request.prompt_token_ids),
                    tokens=None,
                    raw_token_ids_retained=False,
                    text=f"<synthetic positive-temp token={token}>",
                    stop_reason="eos",
                    tokens_committed=0,
                    prompt_tokens_consumed=len(request.prompt_token_ids),
                    truncated_input=False,
                    answer_key_match=None,
                    steps_instrumented=False,
                    steps=None,
                    performance=self._perf(request=request, tokens_len=1, steps_count=1),
                    instrumentation={},
                    reset_protocol=self._reset_protocol(request),
                    controller_evidence=self._controller_evidence(request),
                    identity=dict(self.identity),
                    started_at=started,
                    ended_at=self.clock(),
                    first_visible_ms=31.0 + 0.05 * len(request.prompt_token_ids),
                )
                return result.normalize()
            perf = self._perf(request=request, tokens_len=len(tokens), steps_count=1)
            return SideResult(
                run_id=run_id,
                observed_prompt_token_ids=list(request.prompt_token_ids),
                tokens=tokens,
                raw_token_ids_retained=True,
                text=f"<synthetic positive-temp token={token}>",
                stop_reason=stop_reason,
                tokens_committed=len(tokens),
                prompt_tokens_consumed=len(request.prompt_token_ids),
                truncated_input=False,
                answer_key_match=None,
                truncated=truncated,
                reasoning_only=kind == "reasoning_only",
                first_visible_ms=perf["ttft"]["cold_ms"],
                steps_instrumented=False,
                steps=None,
                performance=perf,
                instrumentation={},
                reset_protocol=self._reset_protocol(request),
                controller_evidence=self._controller_evidence(request),
                missing_evidence=["step_metadata"] if not request.instrument_steps else [],
                identity=dict(self.identity),
                started_at=started,
                ended_at=self.clock(),
            ).normalize()

        verify_override = request.verify_row_count_override
        diagnostic = request.diagnostic if isinstance(request.diagnostic, dict) else {}
        row_count = int(verify_override) if verify_override is not None else max(1, int(request.streams))
        kernel_path = kernel_path_for_row_count(row_count)
        kernel_sig = kernel_signature(kernel_path) if verify_override is not None else "default"

        base_digest = _digest("synth-tokens", prompt_hash, kernel_sig, request.workload_id)
        natural_length = 8 + (base_digest[0] % 13)
        length = min(request.max_new_tokens, natural_length)
        tokens = []
        for index in range(length):
            raw = _digest("synth-token", prompt_hash, kernel_sig, index)
            tokens.append(SYNTH_TOKEN_MIN + (((raw[0] << 8) | raw[1]) % (SYNTH_TOKEN_MAX - SYNTH_TOKEN_MIN + 1)))
        stop_reason = "eos"
        truncated = False
        if length >= request.max_new_tokens:
            stop_reason = "max_tokens"
            truncated = True

        scenario = diagnostic.get("scenario")
        if scenario == "state_mismatch":
            diverge_at = int(diagnostic.get("diverge_at", 4))
            if diverge_at < len(tokens):
                tokens[diverge_at] = SYNTH_TOKEN_MIN + ((tokens[diverge_at] - SYNTH_TOKEN_MIN + 1) % (SYNTH_TOKEN_MAX - SYNTH_TOKEN_MIN + 1))

        divergence_kind = fault.get("kind", "normal")
        diverge_at = int(fault.get("diverge_at", 2))
        if divergence_kind == "length":
            delta = int(fault.get("delta", -2))
            new_length = max(1, min(request.max_new_tokens, len(tokens) + delta))
            tokens = tokens[:new_length]
            if new_length >= request.max_new_tokens:
                stop_reason = "max_tokens"
                truncated = True
        elif divergence_kind in (
            "state_restoration",
            "routing",
            "arithmetic",
            "kernel_selection",
            "scheduling",
            "scheduling_suspected",
            "undetermined",
        ):
            if diverge_at < len(tokens):
                tokens[diverge_at] = SYNTH_TOKEN_MIN + ((tokens[diverge_at] - SYNTH_TOKEN_MIN + 1) % (SYNTH_TOKEN_MAX - SYNTH_TOKEN_MIN + 1))
        if divergence_kind == "truncated" or kind == "truncated":
            if len(tokens) < request.max_new_tokens:
                extra_needed = request.max_new_tokens - len(tokens)
                for offset in range(extra_needed):
                    raw = _digest("synth-token", prompt_hash, kernel_sig, len(tokens))
                    tokens.append(SYNTH_TOKEN_MIN + (((raw[0] << 8) | raw[1]) % (SYNTH_TOKEN_MAX - SYNTH_TOKEN_MIN + 1)))
            stop_reason = "max_tokens"
            truncated = True
        if kind == "termination" or divergence_kind == "termination":
            stop_reason = "max_tokens" if stop_reason == "eos" else "eos"
        reasoning_only = kind == "reasoning_only" or divergence_kind == "reasoning_only"
        raw_retained = kind != "no_raw_token_ids" and divergence_kind != "no_raw_token_ids"
        steps_instrumented = request.instrument_steps and kind != "no_steps" and divergence_kind != "no_steps"

        state_hash_by_prefix = {}
        for prefix_len in range(len(tokens) + 1):
            state_hash_by_prefix[str(prefix_len)] = sha256_json(
                {
                    "algo": "sha256-json-v1",
                    "model": request.target,
                    "prompt_sha256": prompt_hash,
                    "generated_prefix": tokens[:prefix_len],
                }
            )
        if scenario == "state_mismatch":
            diverge_at = int(diagnostic.get("diverge_at", 4))
            state_hash_by_prefix[str(diverge_at)] = sha256_json(
                {"algo": "sha256-json-v1", "measured_state_mismatch_prefix": diverge_at, "run": request.run_id}
            )

        routing_by_position = {}
        logits_by_position = {}
        batch_by_position = {}
        kernel_path_by_position = {}
        row_count_by_position = {}
        for index, token in enumerate(tokens):
            target_position = len(request.prompt_token_ids) + index
            route_seed = _digest("route", prompt_hash, tokens[:index], index)
            layers = {
                "0": [(route_seed[0] + layer) % 8 for layer in range(4)],
                "1": [(route_seed[1] + layer) % 8 for layer in range(4)],
            }
            routing_by_position[str(target_position)] = {
                "row_set": list(range(max(1, int(request.streams)))),
                "layers": layers,
            }
            logits_by_position[str(target_position)] = {"top1": token}
            batch_by_position[str(target_position)] = {
                "batch_id": f"b-{request.streams}-{request.stream_index}",
                "rows": list(range(max(1, int(request.streams)))),
                "streams": int(request.streams),
            }
            kernel_path_by_position[str(target_position)] = dict(kernel_path)
            row_count_by_position[str(target_position)] = row_count

        concurrency = int(request.streams)
        if divergence_kind == "state_restoration":
            state_hash_by_prefix[str(diverge_at)] = sha256_json(
                {"algo": "sha256-json-v1", "restored_state_mismatch": diverge_at, "run": request.run_id}
            )
        elif divergence_kind == "routing" and str(len(request.prompt_token_ids) + diverge_at) in routing_by_position:
            key = str(len(request.prompt_token_ids) + diverge_at)
            layers = {name: list(values) for name, values in routing_by_position[key]["layers"].items()}
            layers["0"][0] = (layers["0"][0] + 1) % 8
            routing_by_position[key]["layers"] = layers
        elif divergence_kind == "scheduling" and str(len(request.prompt_token_ids) + diverge_at) in batch_by_position:
            key = str(len(request.prompt_token_ids) + diverge_at)
            batch_by_position[key] = {
                "batch_id": f"b-{request.streams}-{request.stream_index}-alt",
                "rows": [row + 1 for row in batch_by_position[key]["rows"]],
                "streams": int(request.streams) + 1,
            }
        elif divergence_kind == "scheduling_suspected":
            batch_by_position = {}
            concurrency = int(request.streams) + 1
        elif divergence_kind == "undetermined":
            logits_by_position = {}
            batch_by_position = {}
        elif divergence_kind == "kernel_selection" and str(len(request.prompt_token_ids) + diverge_at) in kernel_path_by_position:
            key = str(len(request.prompt_token_ids) + diverge_at)
            alt_m = 17 if row_count <= 16 else 2
            kernel_path_by_position[key] = kernel_path_for_row_count(alt_m)
            row_count_by_position[key] = alt_m

        graph_base = f"graph-{kernel_sig}-s{request.streams}"
        if divergence_kind in ("scheduling", "scheduling_suspected"):
            graph_base = f"{graph_base}-alt"
        if divergence_kind == "kernel_selection":
            alt_m = 17 if row_count <= 16 else 2
            graph_base = f"graph-{kernel_signature(kernel_path_for_row_count(alt_m))}-s{request.streams}"
        replay_path = "direct" if request.arm == "drafting_off" else "draft_verify_commit"

        step_size = {"drafting_off": 1, "suffix_only": 4, "learned_dspine2_b8": 4}[request.arm]
        draft_source = {
            "drafting_off": "none",
            "suffix_only": "suffix_store",
            "learned_dspine2_b8": "learned",
        }[request.arm]
        steps = []
        draft_source_by_step = []
        if steps_instrumented:
            step_index = 0
            offset = 0
            while offset < len(tokens):
                chunk = tokens[offset : offset + step_size]
                if request.arm == "drafting_off":
                    draft_tokens = []
                    draft_accepted = 0
                    draft_rejected = 0
                    rollback = False
                else:
                    draft_tokens = list(chunk)
                    draft_accepted = len(chunk)
                    draft_rejected = 0
                    rollback = False
                    if request.arm == "learned_dspine2_b8" and step_index % 2 == 1:
                        draft_tokens = list(chunk) + [SYNTH_TOKEN_MIN]
                        draft_rejected = 1
                        rollback = True
                verify_row_count = row_count
                verify_count = row_count
                rejected_count = draft_rejected
                journal_restore_count = min(rejected_count, 128)
                step_kernel = dict(kernel_path)
                step_graph = graph_base
                step_draft_source = draft_source
                suffix_hits = len(draft_tokens) if request.arm == "suffix_only" else 0
                native_sources = [draft_source] if draft_source != "none" else []
                if request.arm == "learned_dspine2_b8" and rollback:
                    step_draft_source = "mixed"
                    native_sources = ["learned", "template"]
                    suffix_hits = 0
                if scenario == "state_mismatch" and step_index == 1:
                    verify_count = int(diagnostic.get("verify_count", 200))
                    rejected_count = int(diagnostic.get("rejected_count", 1))
                    journal_restore_count = int(diagnostic.get("journal_restore_count", min(rejected_count, 128)))
                    rollback = True
                if divergence_kind == "kernel_selection":
                    pos_key = str(len(request.prompt_token_ids) + diverge_at)
                    if offset <= diverge_at < offset + len(chunk):
                        step_kernel = kernel_path_by_position[pos_key]
                        step_graph = graph_base
                        verify_row_count = row_count_by_position[pos_key]
                        verify_count = verify_row_count
                if divergence_kind == "scheduling" and offset <= diverge_at < offset + len(chunk):
                    step_graph = graph_base
                state_before = state_hash_by_prefix[str(offset)]
                state_after = state_hash_by_prefix[str(offset + len(chunk))]
                first_pos = len(request.prompt_token_ids) + offset
                route = routing_by_position.get(str(first_pos), {})
                routing_fingerprint = "sha256:" + sha256_json(route.get("layers", {}))
                ms_per_token = 20.0 if request.arm == "drafting_off" else (14.0 if request.arm == "suffix_only" else 10.0)
                step = make_step(
                    step=step_index,
                    committed_token_ids=chunk,
                    draft_token_ids=draft_tokens,
                    draft_accepted=draft_accepted,
                    draft_rejected=draft_rejected,
                    rollback=rollback,
                    verify_row_count=verify_row_count,
                    verify_count=verify_count,
                    rejected_count=rejected_count,
                    journal_restore_count=journal_restore_count,
                    draft_source=step_draft_source,
                    suffix_store_hits=suffix_hits,
                    kernel_path=step_kernel,
                    graph_id=step_graph,
                    replay_path=replay_path,
                    routing_fingerprint=routing_fingerprint,
                    state_hash_before=state_before,
                    state_hash_after=state_after,
                    t_draft_ms=0.0 if request.arm == "drafting_off" else 0.25 * len(chunk),
                    t_verify_ms=0.5 * ms_per_token * len(chunk),
                    t_rollback_ms=0.4 if rollback else 0.0,
                    t_commit_ms=0.1 * len(chunk),
                )
                steps.append(step)
                draft_source_by_step.append(
                    {
                        "step": step_index,
                        "draft_source": step_draft_source,
                        "native_sources": native_sources,
                        "suffix_store_hits": suffix_hits,
                        "draft_tokens": len(draft_tokens),
                        "accepted": draft_accepted,
                        "rejected": draft_rejected,
                    }
                )
                offset += len(chunk)
                step_index += 1

        instrumentation = {
            "state_hash_algo": "sha256-json-v1",
            "state_hash_by_prefix": state_hash_by_prefix,
            "routing_by_position": routing_by_position,
            "logits_top1_by_position": logits_by_position,
            "batch_by_position": batch_by_position,
            "kernel_path_by_position": kernel_path_by_position,
            "verify_row_count_by_position": row_count_by_position,
            "concurrency": concurrency,
            "draft_source_by_step": draft_source_by_step,
        }
        perf = self._perf(request=request, tokens_len=len(tokens), steps_count=max(1, len(steps)))
        result_tokens = list(tokens) if raw_retained else None
        text = f"<synthetic target={request.target} arm={request.arm} tokens={len(tokens)} sha={sha256_json(tokens)[:12]}>"
        result = SideResult(
            run_id=run_id,
                observed_prompt_token_ids=list(request.prompt_token_ids),
            status="completed",
            tokens=result_tokens,
            raw_token_ids_retained=raw_retained,
            text=text,
            stop_reason=stop_reason,
            tokens_committed=len(tokens),
            prompt_tokens_consumed=len(request.prompt_token_ids),
            truncated_input=False,
            answer_key_match=None,
            truncated=truncated,
            reasoning_only=reasoning_only,
            first_visible_ms=perf["ttft"]["warm_prefix_ms"] if request.prefix_cache == "warm_prefix_hit" else perf["ttft"]["cold_ms"],
            steps=steps if steps_instrumented else None,
            steps_instrumented=steps_instrumented,
            performance=perf,
            instrumentation=instrumentation,
            reset_protocol=self._reset_protocol(request),
            controller_evidence=self._controller_evidence(request),
            missing_evidence=[] if steps_instrumented else ["step_metadata"],
            identity=dict(self.identity),
            started_at=started,
            ended_at=self.clock(),
        )
        return result.normalize()


STOP_REASON_MAP = {
    "eos": "eos",
    "stop": "eos",
    "end_turn": "eos",
    "stop_sequence": "eos",
    "length": "max_tokens",
    "max_tokens": "max_tokens",
    "max_new_tokens": "max_tokens",
    "error": "error",
    "failed": "error",
    "canceled": "canceled",
    "cancelled": "canceled",
    "memory_hold": "memory_hold",
    "hold": "memory_hold",
    "held": "memory_hold",
}


def translate_raw_response(
    raw,
    *,
    request: RunnerRequest,
    run_id: str,
    identity: dict | None = None,
) -> SideResult:
    """Translate a controller payload without inferring token IDs from text."""
    base_identity = dict(identity or {})
    if not isinstance(raw, dict):
        return SideResult(
            run_id=run_id,
            status="failed",
            raw_token_ids_retained=False,
            tokens=None,
            stop_reason="error",
            tokens_committed=0,
            steps_instrumented=False,
            steps=None,
            performance={},
            instrumentation={},
            reset_protocol={},
            missing_evidence=["raw_token_ids", "invalid_controller_payload"],
            identity=base_identity,
            error="controller payload was not an object",
        ).normalize()
    raw_identity = raw.get("identity")
    if isinstance(raw_identity, dict):
        base_identity.update(raw_identity)

    missing = []
    raw_missing = raw.get("missing_evidence")
    if isinstance(raw_missing, list):
        for item in raw_missing:
            if isinstance(item, str) and item and item not in missing:
                missing.append(item)

    explicit_retained = raw.get("raw_token_ids_retained")
    raw_tokens = raw.get("token_ids")
    if raw_tokens is None:
        raw_tokens = raw.get("tokens")
    retained = False
    tokens = None
    if explicit_retained is False:
        retained = False
    elif isinstance(raw_tokens, list) and raw_tokens and all(type(token) is int and 0 <= token < (1 << 63) for token in raw_tokens):
        retained = True
        tokens = list(raw_tokens)
    elif isinstance(raw_tokens, list) and not raw_tokens:
        retained = True
        tokens = []
    else:
        retained = False
        if raw_tokens is not None:
            missing.append("invalid_raw_token_ids")
    if not retained:
        tokens = None
        if "raw_token_ids" not in missing:
            missing.append("raw_token_ids")

    text = raw.get("text")
    if not isinstance(text, str):
        text = ""
        missing.append("text")

    raw_finish = raw.get("finish_reason")
    if raw_finish is None:
        raw_finish = raw.get("finish")
    if not isinstance(raw_finish, str):
        raw_finish = None
    stop_reason_raw = raw.get("stop_reason")
    if isinstance(stop_reason_raw, str) and stop_reason_raw in STOP_REASONS:
        stop_reason = stop_reason_raw
    elif isinstance(stop_reason_raw, str) and stop_reason_raw in STOP_REASON_MAP:
        stop_reason = STOP_REASON_MAP[stop_reason_raw]
    elif raw_finish is not None and raw_finish in STOP_REASON_MAP:
        stop_reason = STOP_REASON_MAP[raw_finish]
    elif raw_finish is not None:
        stop_reason = "error"
        missing.append("stop_reason_unmapped")
    else:
        stop_reason = "error"
        missing.append("stop_reason")

    status_raw = raw.get("status")
    if status_raw in ("completed", "failed", "held"):
        status = status_raw
    elif stop_reason == "memory_hold":
        status = "held"
    elif stop_reason in ("error", "canceled"):
        status = "failed"
    else:
        status = "completed"
    if status == "completed" and stop_reason in FAILED_STOP_REASONS:
        status = "held" if stop_reason == "memory_hold" else "failed"

    tokens_committed_raw = raw.get("tokens_committed")
    if type(tokens_committed_raw) is int and tokens_committed_raw >= 0:
        tokens_committed = tokens_committed_raw
    elif retained:
        tokens_committed = len(tokens)
    else:
        tokens_committed = 0
    if retained and tokens_committed != len(tokens):
        if "tokens_committed_mismatch" not in missing:
            missing.append("tokens_committed_mismatch")

    truncated_raw = raw.get("truncated")
    truncated = bool(truncated_raw) if isinstance(truncated_raw, bool) else stop_reason == "max_tokens"
    reasoning_raw = raw.get("reasoning_only")
    reasoning_only = bool(reasoning_raw) if isinstance(reasoning_raw, bool) else False

    consumed_raw = raw.get("prompt_tokens_consumed")
    if type(consumed_raw) is int and consumed_raw >= 0:
        prompt_tokens_consumed = consumed_raw
    else:
        prompt_tokens_consumed = 0
        missing.append("prompt_tokens_consumed_unreported")
    truncated_input_raw = raw.get("truncated_input")
    truncated_input = bool(truncated_input_raw) if isinstance(truncated_input_raw, bool) else False
    if prompt_tokens_consumed != len(request.prompt_token_ids):
        truncated_input = True
    if truncated_input:
        missing.append("input_truncated")
    answer_key_raw = raw.get("answer_key_match")
    if type(answer_key_raw) is bool:
        answer_key_match = answer_key_raw
    else:
        answer_key_match = None
        if answer_key_raw is not None:
            missing.append("answer_key_match_invalid")

    first_visible = raw.get("first_visible_ms")
    if isinstance(first_visible, bool) or not isinstance(first_visible, (int, float)) or not math.isfinite(first_visible) or first_visible < 0:
        if first_visible is not None:
            missing.append("first_visible_ms")
        first_visible = None

    performance = raw.get("performance")
    if not isinstance(performance, dict):
        performance = {}
    else:
        performance = dict(performance)
    if truncated_input:
        prefill = performance.get("prefill")
        prefill = dict(prefill) if isinstance(prefill, dict) else {}
        prefill["prefill_truncated"] = True
        performance["prefill"] = prefill
    instrumentation = raw.get("instrumentation")
    if not isinstance(instrumentation, dict):
        instrumentation = {}
    else:
        instrumentation = dict(instrumentation)

    steps = raw.get("steps")
    steps_instrumented = bool(raw.get("steps_instrumented", isinstance(steps, list)))
    if steps_instrumented:
        if not isinstance(steps, list):
            steps_instrumented = False
            steps = None
            missing.append("step_metadata")
        else:
            try:
                schema.validate_steps(steps, "raw.steps")
            except schema.RecordError:
                steps_instrumented = False
                steps = None
                missing.append("step_metadata")
                missing.append("invalid_step_metadata")
    else:
        steps = None
        missing.append("step_metadata")
    if steps_instrumented and not instrumentation.get("draft_source_by_step"):
        missing.append("draft_source")

    reset_protocol = raw.get("reset_protocol")
    if not isinstance(reset_protocol, dict):
        reset_protocol = {}
    confirmed_reset = (
        reset_protocol.get("suffix_store") in ("empty", "cleared", "reset", "reset_per_run", "isolated")
        and reset_protocol.get("template_history") in ("reset", "pinned", "reset_per_run", "isolated")
    )
    if request.scope_key:
        if reset_protocol.get("scope_key") != request.scope_key:
            confirmed_reset = False
            if reset_protocol.get("scope_key") is not None:
                missing.append("scope_key_mismatch")
    else:
        if not (isinstance(reset_protocol.get("scope_key"), str) and reset_protocol.get("scope_key")):
            confirmed_reset = False
    if (request.reset_suffix_store or request.reset_template_history) and not confirmed_reset:
        missing.append("reset_protocol_unconfirmed")

    controller_evidence = raw.get("controller_evidence")
    if not isinstance(controller_evidence, dict):
        controller_evidence = {}
        if raw.get("controller_evidence") is not None:
            missing.append("controller_evidence_invalid")
    else:
        controller_evidence = dict(controller_evidence)
    observed_env_raw = raw.get("observed_env")
    observed_env = dict(observed_env_raw) if isinstance(observed_env_raw, dict) else None
    if observed_env is not None and not isinstance(controller_evidence.get("observed_env"), dict):
        controller_evidence["observed_env"] = dict(observed_env)
    if isinstance(raw.get("observed_controls"), dict) and not isinstance(controller_evidence.get("observed_controls"), dict):
        controller_evidence["observed_controls"] = dict(raw["observed_controls"])
    if not controller_evidence:
        missing.append("controller_evidence_unrecorded")

    started = raw.get("started_at") if isinstance(raw.get("started_at"), str) and raw.get("started_at") else utc_now()
    ended = raw.get("ended_at") if isinstance(raw.get("ended_at"), str) and raw.get("ended_at") else started
    error = sanitize_error_text(raw.get("error")) if isinstance(raw.get("error"), str) else None

    observed_prompt = raw.get("prompt_token_ids")
    observed_prompt_ids = None
    if observed_prompt is not None:
        try:
            schema.validate_token_ids(observed_prompt, "raw.prompt_token_ids")
        except schema.RecordError:
            missing.append("prompt_token_ids_invalid")
        else:
            if list(observed_prompt) == list(request.prompt_token_ids):
                observed_prompt_ids = list(observed_prompt)
            else:
                missing.append("prompt_token_ids_mismatch")
    result = SideResult(
        run_id=run_id,
        status=status,
        tokens=tokens,
        raw_token_ids_retained=retained,
        text=text,
        stop_reason=stop_reason,
        tokens_committed=tokens_committed,
        prompt_tokens_consumed=prompt_tokens_consumed,
        truncated_input=truncated_input,
        answer_key_match=answer_key_match,
        truncated=truncated,
        reasoning_only=reasoning_only,
        first_visible_ms=first_visible,
        steps=steps if steps_instrumented else None,
        steps_instrumented=steps_instrumented,
        performance=performance,
        instrumentation=instrumentation,
        reset_protocol=reset_protocol,
        controller_evidence=controller_evidence,
        missing_evidence=missing,
        identity=base_identity,
        started_at=started,
        ended_at=ended,
        error=error,
        raw_finish=raw_finish,
        observed_prompt_token_ids=observed_prompt_ids,
        observed_env=observed_env,
    )
    return result.normalize()


class RecoveryControllerRunner:
    """Generic adapter over a controller backend; never hides failed attempts.

    The adapter never tokenizes visible text and never synthesizes missing
    steps. Retries are opt-in and every attempt is retained in the result.
    """

    def __init__(
        self,
        backend: ControllerBackend,
        *,
        max_attempts: int = 1,
        retry_on: tuple[str, ...] = (),
        adapter_name: str = "recovery-controller-runner/1.0",
    ):
        if not hasattr(backend, "generate_raw"):
            raise TypeError("backend must provide generate_raw(request)")
        if type(max_attempts) is not int or max_attempts < 1:
            raise ValueError("max_attempts must be a positive integer")
        self.backend = backend
        self.max_attempts = max_attempts
        self.retry_on = tuple(retry_on)
        self.adapter_name = adapter_name

    @property
    def identity(self) -> dict:
        base = {}
        try:
            backend_identity = self.backend.identity()
        except Exception:
            backend_identity = {}
        if isinstance(backend_identity, dict):
            base.update(backend_identity)
        base.setdefault("adapter", self.adapter_name)
        return base

    def generate(self, request: RunnerRequest) -> SideResult:
        attempts = []
        last = None
        for attempt_number in range(1, self.max_attempts + 1):
            try:
                raw = self.backend.generate_raw(request)
            except Exception as exc:  # controller failure is recorded, not hidden
                raw = {
                    "status": "failed",
                    "stop_reason": "error",
                    "error": sanitize_error_text(f"{type(exc).__name__}: {exc}", secrets=(getattr(self.backend, "_api_key", None), getattr(self.backend, "api_key", None))),
                    "raw_token_ids_retained": False,
                }
            result = translate_raw_response(
                raw,
                request=request,
                run_id=request.run_id,
                identity=self.identity,
            )
            attempts.append(
                {
                    "attempt": attempt_number,
                    "status": result.status,
                    "stop_reason": result.stop_reason,
                    "error": result.error,
                }
            )
            last = result
            if result.status == "completed" and result.stop_reason not in self.retry_on:
                break
            if result.stop_reason not in self.retry_on and result.status != "completed":
                break
        last.attempts = attempts
        return last.normalize()
