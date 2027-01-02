"""Matched-pair study runner: warmup, interleaved counterbalanced pairs, records.

Every measured pair is a divergence-record/1 object written as
records/<pair_id>.json plus index.jsonl; raw per-side artifacts carry the full
runner payload with SHA-256. Failed and held runs are retained and excluded
from completed-run statistics, never dropped. Warmup pairs are retained under
warmup/ and never enter the statistics.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from dataclasses import dataclass
from pathlib import Path

from . import parity, schema, stats, workloads
from .runner import (
    ARMS,
    ARM_PAIRINGS,
    BASE_ENV,
    NEMOCHONK_PAIRINGS,
    HARNESS_VERSION,
    KERNEL_BOUNDARIES,
    OPTIONS_PROVENANCE,
    RESET_PROTOCOL,
    SamplingConfig,
    SideResult,
    arm_env,
    arm_selectors,
    diagnostic_selectors,
    pair_slug,
    pair_toggle,
    sanitize_error_text,
    utc_now,
)

STUDY_KINDS = ("matched", "verify_row_count_diagnostic")
_HEX64 = re.compile(r"^[0-9a-f]{64}$")
KIND_BY_WORKLOAD = {
    "coding": "code",
    "edits": "edit",
    "prose": "prose",
    "prefill_cold": "prefill_cold",
    "tool_return_warm": "tool_return_warm",
}


def _validate_revision(revision: dict, record_type: str | None = None) -> dict:
    try:
        schema._validate_revision(revision, record_type, {})
    except schema.RecordError as exc:
        raise ValueError(str(exc)) from exc
    return dict(revision)


def _validate_positive_temp_spec(spec: dict) -> dict:
    if not isinstance(spec, dict):
        raise ValueError("positive_temp_spec must be an object")
    required = {
        "test_id",
        "n_samples",
        "seed",
        "alpha",
        "equivalence_margin",
        "permutations",
        "bootstrap",
        "temperature",
        "top_p",
        "sampler",
        "statistic",
        "threshold",
    }
    if not set(required).issubset(spec):
        raise ValueError(f"positive_temp_spec missing keys: {sorted(required - set(spec))}")
    if not isinstance(spec["test_id"], str) or not spec["test_id"]:
        raise ValueError("positive_temp_spec.test_id required")
    if type(spec["n_samples"]) is not int or spec["n_samples"] < 2:
        raise ValueError("positive_temp_spec.n_samples must be >= 2")
    if type(spec["seed"]) is not int or spec["seed"] < 0:
        raise ValueError("positive_temp_spec.seed must be >= 0")
    if not isinstance(spec["alpha"], (int, float)) or isinstance(spec["alpha"], bool) or not (0 < spec["alpha"] < 1):
        raise ValueError("positive_temp_spec.alpha must be in (0, 1)")
    if (
        not isinstance(spec["equivalence_margin"], (int, float))
        or isinstance(spec["equivalence_margin"], bool)
        or not (0 < spec["equivalence_margin"] <= 1)
    ):
        raise ValueError("positive_temp_spec.equivalence_margin must be in (0, 1]")
    for key in ("permutations", "bootstrap"):
        if type(spec[key]) is not int or spec[key] < 1:
            raise ValueError(f"positive_temp_spec.{key} must be a positive integer")
    if not isinstance(spec["temperature"], (int, float)) or isinstance(spec["temperature"], bool) or spec["temperature"] != 0.7:
        raise ValueError("positive_temp_spec.temperature must equal the contract value 0.7")
    if not isinstance(spec["top_p"], (int, float)) or isinstance(spec["top_p"], bool) or spec["top_p"] != 0.95:
        raise ValueError("positive_temp_spec.top_p must equal the contract value 0.95")
    if not isinstance(spec["sampler"], str) or not spec["sampler"]:
        raise ValueError("positive_temp_spec.sampler required")
    return dict(spec)


@dataclass(frozen=True)
class StudyConfig:
    study_id: str
    revision: dict
    target: str = "spellbreak"
    track: str = "F"
    author_thread: str = "HALO-12"
    study_kind: str = "matched"
    pairings: tuple = ARM_PAIRINGS
    diagnostic_pairs: tuple = ((1, 2), (16, 17), (32, 33), (48, 65), (4, 8))
    diagnostic_arm: str = "suffix_only"
    diagnostic_overrides: dict | None = None
    workload_ids: tuple = ()
    pair_count: int = 5
    warmup: bool = True
    sampling_mode: str = "greedy"
    sampling: SamplingConfig | None = None
    positive_temp_spec: dict | None = None
    instrument_steps: bool = True
    lane: int = 0
    streams: int = 1
    stream_index: int = 0
    timeout_ms: float = 30000.0
    seed: int = 20261231
    resamples: int = 2000
    synthetic: bool = False
    identity: dict | None = None
    cache_state: dict | None = None
    cache_details: dict | None = None
    workloads: tuple | None = None

    def __post_init__(self):
        if not isinstance(self.study_id, str) or not self.study_id:
            raise ValueError("study_id required")
        if self.target not in schema.TARGETS:
            raise ValueError("target must be spellbreak or nemochonk")
        if self.track not in schema.TRACKS:
            raise ValueError("track is not supported")
        if not isinstance(self.author_thread, str) or not self.author_thread:
            raise ValueError("author_thread required")
        if self.study_kind not in STUDY_KINDS:
            raise ValueError("study_kind must be matched or verify_row_count_diagnostic")
        if type(self.pair_count) is not int or self.pair_count < 5:
            raise ValueError("pair_count must be at least 5 measured pairs")
        if type(self.lane) is not int or self.lane < 0:
            raise ValueError("lane must be a non-negative integer")
        if type(self.streams) is not int or self.streams < 1:
            raise ValueError("streams must be a positive integer")
        if type(self.stream_index) is not int or self.stream_index < 0:
            raise ValueError("stream_index must be non-negative")
        if self.sampling_mode not in schema.SAMPLING_MODES:
            raise ValueError("sampling_mode must be greedy or positive_temp")
        if self.study_kind == "matched":
            pairings = tuple(tuple(pair) for pair in self.pairings)
            if self.target == "nemochonk" and pairings == ARM_PAIRINGS:
                pairings = tuple(tuple(pair) for pair in NEMOCHONK_PAIRINGS)
            if not pairings:
                raise ValueError("at least one pairing is required")
            for pair in pairings:
                if len(pair) != 2:
                    raise ValueError("each pairing must hold two arms")
                pair_toggle(pair[0], pair[1], target=self.target)
            object.__setattr__(self, "pairings", pairings)
        else:
            if self.target != "spellbreak":
                raise ValueError("verify_row_count diagnostic pairs require target spellbreak")
            if self.sampling_mode != "greedy":
                raise ValueError("verify_row_count diagnostic pairs are greedy only")
            if self.diagnostic_arm not in ARMS:
                raise ValueError("diagnostic_arm must be a known arm")
            diagnostic_pairs = tuple(tuple(pair) for pair in self.diagnostic_pairs)
            if not diagnostic_pairs:
                raise ValueError("at least one diagnostic pair is required")
            for pair in diagnostic_pairs:
                if len(pair) != 2:
                    raise ValueError("each diagnostic pair must hold two row counts")
                for value in pair:
                    if type(value) is not int or value < 1:
                        raise ValueError("diagnostic verify_row_count values must be positive integers")
                if pair[0] == pair[1]:
                    raise ValueError("diagnostic pair row counts must differ")
            object.__setattr__(self, "diagnostic_pairs", diagnostic_pairs)
            overrides = self.diagnostic_overrides or {}
            if not isinstance(overrides, dict) or not set(overrides).issubset({"A", "B"}):
                raise ValueError("diagnostic_overrides keys must be A or B")
            for value in overrides.values():
                if value is not None and not isinstance(value, dict):
                    raise ValueError("diagnostic_overrides values must be objects or null")
            object.__setattr__(self, "diagnostic_overrides", dict(overrides))
        if self.sampling_mode == "greedy":
            if self.positive_temp_spec is not None:
                raise ValueError("greedy study must not carry positive_temp_spec")
            if self.sampling is None:
                object.__setattr__(self, "sampling", SamplingConfig.greedy())
            elif self.sampling.mode != "greedy":
                raise ValueError("greedy study requires greedy sampling")
        else:
            if self.positive_temp_spec is None:
                raise ValueError("positive-temp study requires a pre-registered positive_temp_spec")
            spec = _validate_positive_temp_spec(self.positive_temp_spec)
            object.__setattr__(self, "positive_temp_spec", spec)
            sampling = self.sampling
            if sampling is None:
                sampling = SamplingConfig.positive_temp(
                    temperature=spec["temperature"],
                    top_p=spec["top_p"],
                    seed=spec["seed"],
                    sampler=spec["sampler"],
                )
            if sampling.mode != "positive_temp":
                raise ValueError("positive-temp study requires positive_temp sampling")
            if (
                sampling.temperature != float(spec["temperature"])
                or sampling.top_p != float(spec["top_p"])
                or sampling.seed != spec["seed"]
                or sampling.sampler != spec["sampler"]
            ):
                raise ValueError("sampling must match the pre-registered positive-temp spec")
            object.__setattr__(self, "sampling", sampling)
        record_type = (
            "host_fixture"
            if self.synthetic
            else ("positive_temp_probe" if self.sampling_mode == "positive_temp" else "matched_pair")
        )
        object.__setattr__(self, "revision", _validate_revision(self.revision, record_type))
        if self.identity is not None and not isinstance(self.identity, dict):
            raise ValueError("identity must be an object or null")
        if self.cache_state is None:
            cache_state = {
                "prefix_cache": "cold",
                "warm_prefix_tokens": 0,
                "cold_evidence": "fresh isolated scope: prefix cache empty; runner reported cached_tokens=0 and no warm prefix",
            }
        else:
            cache_state = dict(self.cache_state)
        schema.validate_cache_state(cache_state)
        object.__setattr__(self, "cache_state", cache_state)
        if self.cache_details is not None and not isinstance(self.cache_details, dict):
            raise ValueError("cache_details must be an object or null")
        object.__setattr__(self, "cache_details", dict(self.cache_details or {}))
        workload_ids = tuple(self.workload_ids)
        if len(set(workload_ids)) != len(workload_ids):
            raise ValueError("workload_ids must not contain duplicates")
        object.__setattr__(self, "workload_ids", workload_ids)
        if self.workloads is not None:
            supplied = tuple(self.workloads)
            for item in supplied:
                if not isinstance(item, workloads.Workload):
                    raise ValueError("workloads must contain Workload objects")
            ids = [item.id for item in supplied]
            if len(set(ids)) != len(ids):
                raise ValueError("workloads must not contain duplicate workload ids")
            if workload_ids and any(workload_id not in ids for workload_id in workload_ids):
                raise ValueError("workload_ids must all exist in the supplied workloads")
            object.__setattr__(self, "workloads", supplied)
        if self.study_kind == "matched":
            seen_pairings = set()
            for pair in self.pairings:
                if pair in seen_pairings:
                    raise ValueError("pairings must not contain duplicates")
                seen_pairings.add(pair)
        else:
            if len(set(self.diagnostic_pairs)) != len(self.diagnostic_pairs):
                raise ValueError("diagnostic_pairs must not contain duplicates")

    def config_dict(self) -> dict:
        return {
            "study_id": self.study_id,
            "study_kind": self.study_kind,
            "target": self.target,
            "track": self.track,
            "author_thread": self.author_thread,
            "revision": dict(self.revision),
            "pairings": [list(pair) for pair in self.pairings] if self.study_kind == "matched" else [],
            "diagnostic_pairs": [list(pair) for pair in self.diagnostic_pairs] if self.study_kind != "matched" else [],
            "diagnostic_arm": self.diagnostic_arm if self.study_kind != "matched" else None,
            "diagnostic_overrides": self.diagnostic_overrides or {},
            "workload_ids": list(self.workload_ids),
            "supplied_workload_ids": [item.id for item in self.workloads] if self.workloads is not None else None,
            "supplied_workload_tokenizers": (
                sorted({item.tokenizer for item in self.workloads}) if self.workloads is not None else None
            ),
            "pair_count": self.pair_count,
            "warmup": bool(self.warmup),
            "sampling_mode": self.sampling_mode,
            "sampling": self.sampling.to_dict(),
            "positive_temp_spec": self.positive_temp_spec,
            "instrument_steps": bool(self.instrument_steps),
            "lane": self.lane,
            "streams": self.streams,
            "stream_index": self.stream_index,
            "timeout_ms": self.timeout_ms,
            "seed": self.seed,
            "resamples": self.resamples,
            "synthetic": bool(self.synthetic),
            "identity": dict(self.identity or {}),
            "cache_state": dict(self.cache_state),
            "cache_details": dict(self.cache_details or {}),
        }


def _resolve_workloads(config: StudyConfig):
    if config.workloads is not None:
        supplied = list(config.workloads)
        if not config.workload_ids:
            return supplied
        by_id = {item.id: item for item in supplied}
        return [by_id[workload_id] for workload_id in config.workload_ids]
    if not config.workload_ids:
        return list(workloads.load_suite())
    selected = []
    seen = set()
    for workload_id in config.workload_ids:
        if workload_id in seen:
            raise ValueError(f"duplicate workload id: {workload_id}")
        seen.add(workload_id)
        selected.append(workloads.workload_by_id(workload_id))
    return selected


def _validate_workload_cache(config: StudyConfig, workload) -> None:
    cache_state = config.cache_state
    cache_details = config.cache_details or {}
    if workload.schema_kind == "prefill_cold":
        if cache_state["prefix_cache"] != "cold":
            raise ValueError("prefill_cold workloads require a genuinely cold prefix cache")
    if workload.schema_kind == "tool_return_warm":
        if cache_state["prefix_cache"] != "warm_prefix_hit":
            raise ValueError("tool_return_warm workloads require prefix_cache warm_prefix_hit")
        if cache_details.get("guarded_path") is not True or cache_details.get("verified_prefix_cache_hit") is not True:
            raise ValueError(
                "tool_return_warm requires verified guarded_path and verified_prefix_cache_hit in cache_details"
            )
        target = workload.task.get("p5_target")
        if isinstance(target, dict) and cache_state["warm_prefix_tokens"] != target.get("warm_prefix_tokens"):
            raise ValueError("tool_return_warm cache_state.warm_prefix_tokens must match the workload target")


def _cell_specs(config: StudyConfig, workloads_list):
    cells = []
    if config.study_kind == "matched":
        for pairing in config.pairings:
            arm_a, arm_b = pairing
            for workload in workloads_list:
                cells.append(
                    {
                        "kind": "matched",
                        "pairing": pair_slug(arm_a, arm_b),
                        "pairing_label": pair_slug(arm_a, arm_b),
                        "workload": workload,
                        "arm_a": arm_a,
                        "arm_b": arm_b,
                        "label_a": arm_a,
                        "label_b": arm_b,
                        "selectors_a": arm_selectors(arm_a, target=config.target),
                        "selectors_b": arm_selectors(arm_b, target=config.target),
                        "env_a": arm_env(arm_a, target=config.target),
                        "env_b": arm_env(arm_b, target=config.target),
                        "toggled_setting": pair_toggle(arm_a, arm_b, target=config.target),
                        "verify_row_counts": None,
                        "diagnostic_a": None,
                        "diagnostic_b": None,
                    }
                )
    else:
        arm = config.diagnostic_arm
        overrides = config.diagnostic_overrides or {}
        for pair in config.diagnostic_pairs:
            m_a, m_b = pair
            for workload in workloads_list:
                cells.append(
                    {
                        "kind": "verify_row_count_diagnostic",
                        "pairing": f"verify_row_count:{m_a}_vs_{m_b}",
                        "pairing_label": f"verifyrow-{m_a}v{m_b}",
                        "workload": workload,
                        "arm_a": arm,
                        "arm_b": arm,
                        "label_a": f"verify_row_count_{m_a}",
                        "label_b": f"verify_row_count_{m_b}",
                        "base_arm": arm,
                        "selectors_a": diagnostic_selectors(arm, m_a, target=config.target),
                        "selectors_b": diagnostic_selectors(arm, m_b, target=config.target),
                        "env_a": arm_env(arm),
                        "env_b": arm_env(arm),
                        "toggled_setting": "verify_row_count",
                        "verify_row_counts": {"A": m_a, "B": m_b},
                        "diagnostic_a": overrides.get("A"),
                        "diagnostic_b": overrides.get("B"),
                    }
                )
    return cells


def _pair_id(config: StudyConfig, cell: dict, pair_index: int, warmup: bool) -> str:
    if config.study_kind == "matched":
        suffix = f"{cell['pairing_label']}-{pair_index}"
    else:
        suffix = f"{cell['pairing_label']}-{pair_index}"
    if warmup:
        suffix += "-warmup"
    pair_id = f"{config.track}-{cell['workload'].id}-{suffix}"
    if not schema._PAIR_ID.fullmatch(pair_id):
        raise ValueError(f"generated pair_id is malformed: {pair_id}")
    return pair_id


def _positive_temp_seeds(config: StudyConfig, pair_index: int, warmup: bool, *, cell_index: int = 0, cells_count: int = 1) -> dict:
    spec = config.positive_temp_spec
    n_samples = spec["n_samples"]
    slots_per_cell = config.pair_count + (1 if config.warmup else 0)
    lane_stride = cells_count * slots_per_cell * 2 * n_samples
    cell_stride = slots_per_cell * 2 * n_samples
    slot_stride = 2 * n_samples
    slot = 0 if warmup else (pair_index + 1 if config.warmup else pair_index)
    base = spec["seed"] + config.lane * lane_stride
    offset = cell_index * cell_stride + slot * slot_stride
    return {
        "A": [base + offset + index for index in range(n_samples)],
        "B": [base + offset + n_samples + index for index in range(n_samples)],
    }


def build_schedule(config: StudyConfig, workloads_list=None) -> list[dict]:
    workloads_list = workloads_list if workloads_list is not None else _resolve_workloads(config)
    cells = _cell_specs(config, workloads_list)
    schedule = []
    cells_count = len(cells)
    if config.warmup:
        for cell_index, cell in enumerate(cells):
            pair_id = _pair_id(config, cell, 0, True)
            schedule.append(
                {
                    "pair_id": pair_id,
                    "warmup": True,
                    "pair_index": 0,
                    "cell_index": cell_index,
                    "order": "AB",
                    "counterbalanced": False,
                    "pairing": cell["pairing"],
                    "workload_id": cell["workload"].id,
                    "toggled_setting": cell["toggled_setting"],
                    "execution": [["A", cell["arm_a"]], ["B", cell["arm_b"]]],
                    "positive_temp_seeds": (
                        _positive_temp_seeds(config, 0, True, cell_index=cell_index, cells_count=cells_count)
                        if config.sampling_mode == "positive_temp"
                        else None
                    ),
                }
            )
    for pair_index in range(config.pair_count):
        for cell_index, cell in enumerate(cells):
            order = "AB" if pair_index % 2 == 0 else "BA"
            pair_id = _pair_id(config, cell, pair_index, False)
            execution = (
                [["A", cell["arm_a"]], ["B", cell["arm_b"]]]
                if order == "AB"
                else [["B", cell["arm_b"]], ["A", cell["arm_a"]]]
            )
            schedule.append(
                {
                    "pair_id": pair_id,
                    "warmup": False,
                    "pair_index": pair_index,
                    "cell_index": cell_index,
                    "order": order,
                    "counterbalanced": config.pair_count >= 2,
                    "pairing": cell["pairing"],
                    "workload_id": cell["workload"].id,
                    "toggled_setting": cell["toggled_setting"],
                    "execution": execution,
                    "positive_temp_seeds": (
                        _positive_temp_seeds(config, pair_index, False, cell_index=cell_index, cells_count=cells_count)
                        if config.sampling_mode == "positive_temp"
                        else None
                    ),
                }
            )
    pair_ids = [entry["pair_id"] for entry in schedule]
    if len(set(pair_ids)) != len(pair_ids):
        raise ValueError("schedule would produce duplicate pair_ids")
    if config.sampling_mode == "positive_temp":
        all_seeds = []
        for entry in schedule:
            seeds = entry["positive_temp_seeds"]
            all_seeds.extend(seeds["A"])
            all_seeds.extend(seeds["B"])
        if len(set(all_seeds)) != len(all_seeds):
            raise ValueError("positive-temp sample seeds must be distinct per pair, lane, arm and sample")
    return schedule


def _reset_protocol_from_sides(result_a: SideResult, result_b: SideResult, scope_key: str) -> dict:
    def confirmed(result: SideResult) -> bool:
        proto = result.reset_protocol if isinstance(result.reset_protocol, dict) else {}
        suffix = proto.get("suffix_store")
        template = proto.get("template_history")
        return (
            suffix in ("empty", "cleared", "reset", "reset_per_run", "isolated")
            and template in ("reset", "pinned", "reset_per_run", "isolated")
            and proto.get("scope_key") == scope_key
        )

    if confirmed(result_a) and confirmed(result_b):
        suffix_values = {result_a.reset_protocol.get("suffix_store"), result_b.reset_protocol.get("suffix_store")}
        suffix_state = "cleared" if suffix_values - {"empty"} else "empty"
        template_values = {
            result_a.reset_protocol.get("template_history"),
            result_b.reset_protocol.get("template_history"),
        }
        template_state = "reset" if template_values - {"pinned"} else "pinned"
        return {"suffix_store": suffix_state, "template_history": template_state, "scope_key": scope_key}
    return {"suffix_store": "not_reset", "template_history": "not_reset", "scope_key": scope_key}


def _merge_identity(*candidates) -> dict:
    merged = {}
    for candidate in candidates:
        if isinstance(candidate, dict):
            for key, value in candidate.items():
                if key not in merged:
                    merged[key] = value
    return merged


def _private_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    try:
        os.chmod(path, 0o700)
    except OSError:
        pass


def _write_private(path: Path, data: bytes) -> None:
    _private_dir(path.parent)
    fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.write(fd, data)
    finally:
        os.close(fd)
    try:
        os.chmod(path, 0o600)
    except OSError:
        pass


def _write_json(path: Path, payload) -> bytes:
    data = (json.dumps(payload, indent=2, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    _write_private(path, data)
    return data


def _write_canonical(path: Path, payload) -> tuple[bytes, str]:
    data = (schema.canonical_json(payload) + "\n").encode("utf-8")
    _write_private(path, data)
    return data, hashlib.sha256(data).hexdigest()


def _run_side(runner, request) -> SideResult:
    try:
        result = runner.generate(request)
        if not isinstance(result, SideResult):
            raise TypeError("runner.generate must return SideResult")
        return result.normalize()
    except Exception as exc:
        return SideResult(
            run_id=request.run_id,
            status="failed",
            raw_token_ids_retained=False,
            tokens=None,
            text="",
            stop_reason="error",
            tokens_committed=0,
            steps_instrumented=False,
            steps=None,
            performance={},
            instrumentation={},
            reset_protocol={},
            missing_evidence=["runner_exception"],
            identity={},
            error=sanitize_error_text(
                f"{type(exc).__name__}: {exc}",
                secrets=(getattr(runner, "_api_key", None), getattr(runner, "api_key", None)),
            ),
        ).normalize()


def _binding_errors(
    result: SideResult,
    *,
    expected_prompt_ids,
    workload,
    config: StudyConfig,
    expected_sampling: dict,
    expected_selectors: dict,
    scope_key: str,
    require_summary: bool,
    expected_env: dict | None = None,
) -> tuple[list[str], dict]:
    errors = []
    evidence = result.controller_evidence if isinstance(result.controller_evidence, dict) else {}
    observed = result.observed_prompt_token_ids
    if observed is None:
        errors.append("prompt_token_ids_unobserved")
    elif list(observed) != list(expected_prompt_ids):
        errors.append("prompt_token_ids_mismatch")
    observed_env = result.observed_env if isinstance(result.observed_env, dict) else None
    if observed_env is None and isinstance(evidence.get("observed_env"), dict):
        observed_env = evidence["observed_env"]
    observed_controls = evidence.get("observed_controls") if isinstance(evidence.get("observed_controls"), dict) else None
    if observed_env is None and isinstance(observed_controls, dict) and isinstance(observed_controls.get("env"), dict):
        observed_env = observed_controls["env"]
    if observed_env is None and isinstance(evidence.get("env"), dict):
        observed_env = evidence["env"]
    if not isinstance(observed_env, dict):
        errors.append("arm_env_unobserved")
    elif expected_env is not None and observed_env != expected_env:
        errors.append("arm_env_binding_mismatch")
    controls_source = observed_controls if observed_controls is not None else evidence
    ev_budget = controls_source.get("max_new_tokens", controls_source.get("budget"))
    if ev_budget is None:
        errors.append("budget_binding_missing")
    elif ev_budget != workload.max_new_tokens:
        errors.append("budget_binding_mismatch")
    ev_sampling = controls_source.get("sampling")
    if not isinstance(ev_sampling, dict):
        errors.append("sampling_binding_missing")
    elif ev_sampling != expected_sampling:
        errors.append("sampling_binding_mismatch")
    ev_revision = controls_source.get("revision")
    if not isinstance(ev_revision, dict):
        errors.append("revision_binding_missing")
    elif ev_revision != config.revision:
        errors.append("revision_binding_mismatch")
    ev_selectors = controls_source.get("selectors")
    if not isinstance(ev_selectors, dict):
        errors.append("selectors_binding_missing")
    elif ev_selectors != expected_selectors:
        errors.append("selectors_binding_mismatch")
    if result.prompt_tokens_consumed is None or result.prompt_tokens_consumed != len(expected_prompt_ids):
        errors.append("prompt_tokens_consumed_mismatch")
    performance = result.performance if isinstance(result.performance, dict) else {}
    prefill = performance.get("prefill") if isinstance(performance.get("prefill"), dict) else {}
    ev_cache = controls_source.get("cache_state") if isinstance(controls_source.get("cache_state"), dict) else evidence.get("cache_state")
    if not isinstance(ev_cache, dict):
        ev_cache = {}
        errors.append("cache_state_binding_missing")
    cached = prefill.get("cached_tokens")
    if cached is None:
        cached = ev_cache.get("cached_tokens")
    if cached is None:
        errors.append("cache_state_unobserved")
    elif config.cache_state["prefix_cache"] == "cold":
        if type(cached) is not int or cached != 0:
            errors.append("cache_state_mismatch")
    elif type(cached) is not int or cached != config.cache_state["warm_prefix_tokens"]:
        errors.append("cache_state_mismatch")
    if ev_cache:
        if ev_cache.get("prefix_cache") != config.cache_state["prefix_cache"]:
            if "cache_state_mismatch" not in errors:
                errors.append("cache_state_mismatch")
        if ev_cache.get("warm_prefix_tokens") != config.cache_state["warm_prefix_tokens"]:
            if "cache_state_mismatch" not in errors:
                errors.append("cache_state_mismatch")
    protocol = result.reset_protocol if isinstance(result.reset_protocol, dict) else {}
    reset_confirmed = (
        protocol.get("suffix_store") in ("empty", "cleared", "reset", "reset_per_run", "isolated")
        and protocol.get("template_history") in ("reset", "pinned", "reset_per_run", "isolated")
        and protocol.get("scope_key") == scope_key
    )
    if not reset_confirmed:
        errors.append("reset_protocol_unconfirmed")
    fresh = evidence.get("fresh_launch_receipt_reference") or evidence.get("fresh_launch_ref")
    restore = evidence.get("restoration_receipt_reference") or evidence.get("restoration_receipt_ref")
    receipt = evidence.get("receipt_reference") or evidence.get("receipt_ref")
    reset_ref = evidence.get("reset_receipt_reference") or evidence.get("reset_receipt_ref")
    def recorded(value):
        if schema._recorded_ref(value):
            return True
        return bool(config.synthetic and isinstance(value, str) and value.startswith("synthetic-"))

    if not recorded(fresh):
        errors.append("fresh_launch_receipt_unrecorded")
    if not recorded(restore):
        errors.append("restoration_receipt_unrecorded")
    if not recorded(receipt):
        errors.append("controller_receipt_unrecorded")
    if not recorded(reset_ref):
        errors.append("reset_receipt_unrecorded")
    summary = evidence.get("matched_summary_sha256")
    summary_ok = isinstance(summary, str) and bool(_HEX64.fullmatch(summary))
    if require_summary and not summary_ok:
        errors.append("matched_summary_sha256")
    return errors, {
        "observed_prompt_token_ids_sha256": (
            schema.sha256_token_ids(list(observed)) if isinstance(observed, list) else None
        ),
        "observed_prompt_token_count": len(observed) if isinstance(observed, list) else None,
        "observed_env": dict(observed_env) if isinstance(observed_env, dict) else None,
        "observed_controls": dict(observed_controls) if isinstance(observed_controls, dict) else None,
        "reset_confirmed": reset_confirmed,
        "reset_protocol": dict(protocol),
        "cached_tokens": cached,
        "fresh_launch_ref": fresh if isinstance(fresh, str) else None,
        "restoration_receipt_ref": restore if isinstance(restore, str) else None,
        "receipt_ref": receipt if isinstance(receipt, str) else None,
        "reset_receipt_ref": reset_ref if isinstance(reset_ref, str) else None,
        "matched_summary_sha256": summary if summary_ok else None,
        "budget": ev_budget,
        "sampling": ev_sampling if isinstance(ev_sampling, dict) else None,
        "revision": ev_revision if isinstance(ev_revision, dict) else None,
        "selectors": ev_selectors if isinstance(ev_selectors, dict) else None,
        "binding_errors": list(errors),
    }

_REF_KINDS = (
    ("fresh_launch", "fresh_launch_not_independent"),
    ("restoration", "restoration_not_independent"),
    ("controller_receipt", "controller_receipt_not_independent"),
    ("reset_receipt", "reset_receipt_not_independent"),
)


def _consume_receipt_refs(seen: dict, refs: dict) -> list[str]:
    errors = []
    for kind, error_name in _REF_KINDS:
        values = refs.get(kind, [])
        counts = {}
        for value in values:
            if not isinstance(value, str) or not value:
                if error_name not in errors:
                    errors.append(error_name)
                continue
            if value in seen[kind] or counts.get(value, 0) > 0:
                if error_name not in errors:
                    errors.append(error_name)
            counts[value] = counts.get(value, 0) + 1
        for value in values:
            if isinstance(value, str) and value:
                seen[kind].add(value)
    return errors


def _draft_sources_logged(result: SideResult) -> bool:
    steps = result.steps
    instrumentation = result.instrumentation if isinstance(result.instrumentation, dict) else {}
    logged = instrumentation.get("draft_source_by_step")
    if not (result.steps_instrumented and isinstance(steps, list) and steps and isinstance(logged, list) and len(logged) == len(steps)):
        return False
    for index, entry in enumerate(logged):
        if not isinstance(entry, dict) or entry.get("draft_source") != steps[index].get("draft_source"):
            return False
    return True


def _positive_temp_side(runner, *, config: StudyConfig, cell: dict, side_label: str, arm_label: str, base_arm: str,
                        selectors: dict, env: dict, workload, pair_id: str, scope_key: str, seeds: list[int],
                        artifacts_dir: Path, spec: dict):
    n_samples = spec["n_samples"]
    prompt_ids = workload.token_ids()
    prompt_count = workload.prompt_token_count or len(prompt_ids)
    sample_results: list[SideResult] = []
    sample_artifacts = []
    sample_evidence = []
    binding_missing = []
    sample_scopes = []
    controller_evidence_samples = []
    for sample_index in range(n_samples):
        sample_seed = seeds[sample_index]
        sample_sampling = SamplingConfig.positive_temp(
            temperature=spec["temperature"],
            top_p=spec["top_p"],
            seed=sample_seed,
            sampler=spec["sampler"],
        )
        sample_sampling_dict = sample_sampling.to_dict()
        sample_scope = f"{pair_id}:{side_label}:{arm_label}:s{sample_index}:isolated"
        sample_scopes.append(sample_scope)
        from .runner import RunnerRequest

        request = RunnerRequest(
            run_id=f"{pair_id}-{side_label}-{arm_label}-s{sample_index}",
            target=config.target,
            workload_id=workload.id,
            prompt_token_ids=tuple(prompt_ids),
            max_new_tokens=workload.max_new_tokens,
            arm=base_arm,
            selectors=dict(selectors),
            env=dict(env),
            sampling=sample_sampling,
            lane=config.lane,
            streams=config.streams,
            stream_index=config.stream_index,
            prefix_cache=config.cache_state["prefix_cache"],
            warm_prefix_tokens=config.cache_state["warm_prefix_tokens"],
            instrument_steps=False,
            scope_key=sample_scope,
            probe_sample_index=sample_index,
            timeout_ms=config.timeout_ms,
            prompt_token_ids_file=workload.prompt_token_ids_file,
            prompt_token_ids_file_sha256=workload.prompt_token_ids_file_sha256,
            prompt_text=workload.prompt,
            revision=dict(config.revision),
        )
        result = _run_side(runner, request)
        sample_results.append(result)
        sample_artifacts.append(result.artifact_payload(request))
        evidence_sample = dict(result.controller_evidence) if isinstance(result.controller_evidence, dict) else {}
        controller_evidence_samples.append(evidence_sample)
        if not evidence_sample:
            if "controller_evidence_missing" not in binding_missing:
                binding_missing.append("controller_evidence_missing")
        sample_errors, sample_binding = _binding_errors(
            result,
            expected_prompt_ids=prompt_ids,
            workload=workload,
            config=config,
            expected_sampling=sample_sampling_dict,
            expected_selectors=selectors,
            scope_key=sample_scope,
            require_summary=False,
            expected_env=env,
        )
        sample_binding.update({"sample_index": sample_index, "seed": sample_seed, "scope_key": sample_scope})
        sample_evidence.append(sample_binding)
        for item in sample_errors:
            if item not in binding_missing:
                binding_missing.append(item)

    statuses = [result.status for result in sample_results]
    if any(status == "failed" for status in statuses):
        status = "failed"
    elif any(status == "held" for status in statuses):
        status = "held"
    else:
        status = "completed"
    first_bad = next((result for result in sample_results if result.status != "completed"), None)
    stop_reason = first_bad.stop_reason if first_bad is not None else "eos"
    if status == "completed" and any(result.stop_reason in ("error", "canceled", "memory_hold") for result in sample_results):
        status = "failed"
        stop_reason = next(result.stop_reason for result in sample_results if result.stop_reason in ("error", "canceled", "memory_hold"))
    retained = all(result.raw_token_ids_retained and isinstance(result.tokens, list) and result.tokens for result in sample_results)
    tokens = list(sample_results[0].tokens) if retained and status == "completed" else None
    if status != "completed":
        retained = False
    missing = []
    for result in sample_results:
        for item in result.missing_evidence:
            if item not in missing:
                missing.append(item)
    if not retained:
        missing.append("raw_token_ids")
    fresh_refs = [item.get("fresh_launch_ref") for item in sample_evidence]
    restore_refs = [item.get("restoration_receipt_ref") for item in sample_evidence]
    receipt_refs = [item.get("receipt_ref") for item in sample_evidence]
    reset_refs = [item.get("reset_receipt_ref") for item in sample_evidence]
    if len(set(fresh_refs)) != len(fresh_refs) or any(ref is None for ref in fresh_refs):
        binding_missing.append("fresh_launch_not_independent")
    if len(set(restore_refs)) != len(restore_refs) or any(ref is None for ref in restore_refs):
        binding_missing.append("restoration_not_independent")
    if len(set(receipt_refs)) != len(receipt_refs) or any(ref is None for ref in receipt_refs):
        binding_missing.append("controller_receipt_not_independent")
    if len(set(reset_refs)) != len(reset_refs) or any(ref is None for ref in reset_refs):
        binding_missing.append("reset_receipt_not_independent")
    for item in binding_missing:
        if item not in missing:
            missing.append(item)
    if binding_missing:
        sample_results_for_test = None
    else:
        sample_results_for_test = sample_results
    aggregate = SideResult(
        run_id=f"{pair_id}-{side_label}-{arm_label}",
        status=status,
        tokens=tokens,
        raw_token_ids_retained=retained,
        text=sample_results[0].text,
        stop_reason=stop_reason,
        tokens_committed=len(tokens) if retained and tokens is not None else 0,
        prompt_tokens_consumed=sample_results[0].prompt_tokens_consumed,
        truncated_input=any(result.truncated_input for result in sample_results),
        answer_key_match=None,
        truncated=any(result.truncated for result in sample_results),
        reasoning_only=any(result.reasoning_only for result in sample_results),
        first_visible_ms=sample_results[0].first_visible_ms,
        steps_instrumented=False,
        steps=None,
        performance=sample_results[0].performance or {},
        instrumentation={},
        reset_protocol=(
            {
                "suffix_store": sample_results[0].reset_protocol.get("suffix_store"),
                "template_history": sample_results[0].reset_protocol.get("template_history"),
                "scope_key": scope_key,
            }
            if all(item.get("reset_confirmed") for item in sample_evidence)
            else {"suffix_store": "not_reset", "template_history": "not_reset", "scope_key": scope_key}
        ),
        controller_evidence={
            **dict(sample_results[0].controller_evidence or {}),
            "sample_count": n_samples,
            "sample_controller_evidence": controller_evidence_samples,
        },
        observed_prompt_token_ids=(
            list(prompt_ids)
            if all(item.get("observed_prompt_token_ids_sha256") == schema.sha256_token_ids(list(prompt_ids)) for item in sample_evidence)
            else None
        ),
        missing_evidence=missing,
        identity=_merge_identity(*(result.identity for result in sample_results)),
        started_at=sample_results[0].started_at,
        ended_at=sample_results[-1].ended_at,
        error=first_bad.error if first_bad is not None else None,
        raw_finish=sample_results[0].raw_finish,
        attempts=[],
    ).normalize()
    if aggregate.answer_key_match is None and aggregate.text and aggregate.status == "completed":
        try:
            evaluation = workloads.evaluate_workload(workload, aggregate.text)
            aggregate.answer_key_match = evaluation["correct"] if type(evaluation.get("correct")) is bool else None
        except Exception:
            aggregate.answer_key_match = None
    artifact_payload = {
        "run_id": aggregate.run_id,
        "positive_temp_sample_count": n_samples,
        "seeds": list(seeds),
        "samples": sample_artifacts,
    }
    artifact_payload, artifact_nonfinite = schema.sanitize_nonfinite(artifact_payload)
    if artifact_nonfinite and "non_finite_metric" not in aggregate.missing_evidence:
        aggregate.missing_evidence.append("non_finite_metric")
        aggregate._add_missing("non_finite_metric")
    artifact_data = (json.dumps(artifact_payload, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
    artifact_path = f"artifacts/{pair_id}.{side_label}.json"
    _write_private(artifacts_dir / f"{pair_id}.{side_label}.json", artifact_data)
    artifact_sha = hashlib.sha256(artifact_data).hexdigest()
    samples_for_test = None
    if status == "completed" and retained and not binding_missing:
        samples_for_test = [int(result.tokens[0]) for result in sample_results]
    side_extras = aggregate.side_extras()
    side_extras.update(
        {
            "positive_temp_sample_count": n_samples,
            "positive_temp_sample_evidence": sample_evidence,
            "positive_temp_controller_evidence": controller_evidence_samples,
            "positive_temp_sample_scopes": sample_scopes,
            "positive_temp_binding_missing": list(binding_missing),
            "positive_temp_seeds": list(seeds),
            "positive_temp_samples": [
                list(result.tokens) if result.raw_token_ids_retained and isinstance(result.tokens, list) else None
                for result in sample_results
            ],
            "positive_temp_statuses": statuses,
            "positive_temp_stops": [result.stop_reason for result in sample_results],
            "positive_temp_first_tokens": samples_for_test,
        }
    )
    sampling_dict = {
        "mode": "positive_temp",
        "temperature": float(spec["temperature"]),
        "top_p": float(spec["top_p"]),
        "seed": seeds[0],
        "sampler": spec["sampler"],
    }
    return aggregate, side_extras, artifact_payload, sample_results, artifact_path, artifact_sha, samples_for_test, sampling_dict


def _fallback_record(
    *,
    pair_id: str,
    workload,
    cell: dict,
    config: StudyConfig,
    scope_key: str,
    pair_index: int,
    order: str,
    entry: dict,
    side_artifacts: dict,
    merged_identity: dict,
    binding_missing: list,
    error: str,
) -> dict:
    """Construct a schema-valid incomplete record when normal assembly fails."""
    from . import runner as runner_module

    record_type = "host_fixture" if config.synthetic else ("positive_temp_probe" if config.sampling_mode == "positive_temp" else "matched_pair")
    prompt_ids = list(workload.token_ids())
    prompt_count = workload.prompt_token_count or len(prompt_ids)
    if record_type == "positive_temp_probe":
        sampling = {
            "mode": "positive_temp",
            "temperature": 0.7,
            "top_p": 0.95,
            "seed": int(config.positive_temp_spec["seed"]),
            "sampler": str(config.positive_temp_spec["sampler"]),
        }
    else:
        sampling = SamplingConfig.greedy().to_dict()
    sides = {}
    for label, arm_label in (("A", cell["label_a"]), ("B", cell["label_b"])):
        artifact = side_artifacts.get(label, {})
        sides[label] = {
            "label": arm_label,
            "run_id": f"{pair_id}-{label}-{arm_label}",
            "started_at": utc_now(),
            "ended_at": utc_now(),
            "sampling": dict(sampling),
            "tokens": None,
            "raw_token_ids_retained": False,
            "text": "",
            "stop_reason": "error",
            "tokens_committed": 0,
            "prompt_tokens_consumed": 0,
            "truncated_input": True,
            "answer_key_match": None,
            "truncated": False,
            "reasoning_only": False,
            "first_visible_ms": None,
            "steps_instrumented": False,
            "steps": None,
            "artifact_path": artifact.get("path") or f"artifacts/{pair_id}.{label}.json",
            "artifact_sha256": artifact.get("sha256") or schema.sha256_json({"fallback": pair_id, "side": label}),
        }
    missing = ["raw_token_ids", "input_truncated", "record_build_failed"]
    for item in binding_missing or []:
        if isinstance(item, str) and item and item not in missing:
            missing.append(item)
    if error:
        missing.append("record_build_error")
    if record_type == "host_fixture":
        revision = {key: None for key in schema.REVISION_FIELDS}
        revision["overlay"] = "dev-synthetic-fixture"
        comparison = {
            "greedy_exact_match": None,
            "first_divergent_index": None,
            "first_divergent_ordinal": None,
            "result": None,
            "termination_mismatch": False,
            "divergence": {
                "index": None,
                "token_A": None,
                "token_B": None,
                "class": "undetermined",
                "confidence": "unverified",
                "evidence": {"host_fixture": True, "record_build_failed": True},
            },
            "positive_temp": None,
            "parity_verdict": "not_run",
            "missing_evidence": ["host_fixture_unmeasured"] + [item for item in missing if item not in ("record_build_error",)],
        }
        temperature = 0.0
    else:
        revision = dict(config.revision)
        if revision.get("runtime_tree_sha256") is None and "runtime_tree_sha256" not in missing:
            missing.append("runtime_tree_sha256")
        if record_type == "positive_temp_probe":
            spec = config.positive_temp_spec
            missing.extend(["positive_temp_probe_diagnostic_only", "positive_temp_samples", "positive_temp_details_unavailable"])
            comparison = {
                "greedy_exact_match": None,
                "first_divergent_index": None,
                "first_divergent_ordinal": None,
                "result": None,
                "termination_mismatch": False,
                "divergence": {
                    "index": None,
                    "token_A": None,
                    "token_B": None,
                    "class": "undetermined",
                    "confidence": "unverified",
                    "evidence": {"positive_temp_test": spec["test_id"], "diagnostic_only": True, "record_build_failed": True},
                },
                "positive_temp": {
                    "test_id": spec["test_id"],
                    "n_samples": spec["n_samples"],
                    "seed": spec["seed"],
                    "statistic": spec["statistic"],
                    "threshold": spec["threshold"],
                    "verdict": "not_run",
                },
                "parity_verdict": "incomplete",
                "missing_evidence": missing,
            }
            temperature = 0.7
        else:
            missing.extend(["matched_summary_sha256", "reset_protocol_unconfirmed", "stop_reason_A_error", "stop_reason_B_error"])
            if config.target == "nemochonk":
                for item in ("step_logs", "routing_fingerprint", "state_hash", "logits", "draft_source"):
                    if item not in missing:
                        missing.append(item)
                identity = merged_identity if isinstance(merged_identity, dict) and merged_identity else None
                if identity is None:
                    missing.append("identity_missing")
                if "reference_runtime" in (cell["label_a"], cell["label_b"]):
                    missing.append("reference_identity_missing")
            comparison = {
                "greedy_exact_match": None,
                "first_divergent_index": None,
                "first_divergent_ordinal": None,
                "result": None,
                "termination_mismatch": False,
                "divergence": {
                    "index": None,
                    "token_A": None,
                    "token_B": None,
                    "class": "undetermined",
                    "confidence": "unverified",
                    "evidence": {"record_build_failed": True},
                },
                "positive_temp": None,
                "parity_verdict": "incomplete",
                "missing_evidence": missing,
            }
            temperature = float(config.sampling.temperature)
    kind = KIND_BY_WORKLOAD.get(workload.schema_kind)
    if kind is None:
        kind = "code"
    if workload.schema_kind == "tool_return_warm":
        warm_tokens = max(1, int(workload.task.get("p5_target", {}).get("warm_prefix_tokens", max(1, prompt_count // 2))))
        cache_state = {"prefix_cache": "warm_prefix_hit", "warm_prefix_tokens": warm_tokens, "cold_evidence": "fallback incomplete"}
    else:
        cache_state = {"prefix_cache": "cold", "warm_prefix_tokens": 0, "cold_evidence": "fallback incomplete"}
    controls = {
        "toggled_setting": cell["toggled_setting"],
        "arm_left": cell["label_a"],
        "arm_right": cell["label_b"],
        "kind": kind,
        "width": config.streams,
        "budget": workload.max_new_tokens,
        "temperature": temperature,
        "pair_index": pair_index,
        "order": order,
        "counterbalanced": bool(entry["counterbalanced"]),
        "revision": revision,
        "mode_selectors": {"A": dict(cell["selectors_a"]), "B": dict(cell["selectors_b"])},
        "draft_state_reset": {
            "suffix_store": "not_reset",
            "template_history": "not_reset",
            "scope_key": scope_key or f"{config.study_id}:{pair_id}:fallback",
        },
        "cache_state": cache_state,
        "controller": {
            "invocation": "fallback-incomplete-record",
            "receipt_ref": "unrecorded:fallback:receipt",
            "matched_summary_sha256": None,
            "fresh_launch_ref": "unrecorded:fallback:launch",
            "restoration_receipt_ref": "unrecorded:fallback:restoration",
        },
        "reset_evidence": {
            "mechanism": "record assembly failed; retained as incomplete",
            "observed_result": "incomplete fallback record",
            "per_step_draft_source_logged": False,
        },
    }
    extras = {
        "pairing": cell["pairing"],
        "sampling_mode": config.sampling_mode,
        "arms": {"A": cell["label_a"], "B": cell["label_b"]},
        "synthetic": bool(config.synthetic),
        "identity": {} if record_type == "host_fixture" else (dict(merged_identity) if isinstance(merged_identity, dict) else {}),
        "workload": workload.extras(),
        "sides": {
            label: {"status": "failed", "performance": {}, "missing_evidence": list(missing), "instrumentation": {}}
            for label in ("A", "B")
        },
        "study_id": config.study_id,
        "warmup": bool(entry["warmup"]),
        "binding_missing": list(binding_missing or []),
        "binding": {
            "A": None,
            "B": None,
            "pair": {"missing": list(binding_missing or []), "observed_arm_env": {"A": None, "B": None}},
        },
        "record_build_failure": {"error": sanitize_error_text(error)},
        "fixed_history_sha256": schema.sha256_token_ids(prompt_ids),
    }
    if len(prompt_ids) <= 4096:
        extras["fixed_history_token_ids"] = prompt_ids
    if record_type == "host_fixture":
        extras.update(
            {
                "fixture_model": True,
                "reached_runtime_branches": False,
                "timing_measured": False,
                "fixture_anchors": {"kind": "synthetic-dev-fixture", "fallback": True},
                "positive_temp_details": {
                    "equivalence_established": False,
                    "statistical_evidence_only": False,
                    "diagnostic_only": True,
                },
            }
        )
    elif record_type == "positive_temp_probe":
        extras["positive_temp_details"] = {
            "equivalence_established": False,
            "statistical_evidence_only": False,
            "diagnostic_only": True,
            "reason": "record_build_failed",
        }
    elif config.target == "nemochonk":
        extras["identity"] = merged_identity if isinstance(merged_identity, dict) else {}
        if not extras["identity"]:
            extras.pop("identity", None)
    record = {
        "schema_version": schema.SCHEMA_VERSION,
        "pair_id": pair_id,
        "track": config.track,
        "target": config.target,
        "author_thread": config.author_thread,
        "record_type": record_type,
        "workload": workload.record_workload(),
        "controls": controls,
        "sides": sides,
        "comparison": comparison,
        "extras": extras,
    }
    schema.validate_record(record)
    schema.validate_exported_schema(record)
    return record


def _materialize_prompt_file(workload, outdir: Path) -> dict:
    path = Path(workload.write_prompt_file(outdir))
    root = Path(outdir).resolve()
    try:
        relative_path = path.resolve().relative_to(root)
    except ValueError as exc:
        raise ValueError(f"prompt file escaped outdir for {workload.id}") from exc
    data = path.read_bytes()
    digest = hashlib.sha256(data).hexdigest()
    if digest != workload.prompt_token_ids_file_sha256:
        raise ValueError(f"prompt file digest mismatch for {workload.id}")
    parsed = json.loads(data.decode("utf-8"))
    if not isinstance(parsed, list) or len(parsed) != workload.prompt_token_count:
        raise ValueError(f"prompt file token count mismatch for {workload.id}")
    if schema.sha256_token_ids(parsed) != workload.prompt_sha256:
        raise ValueError(f"prompt file prompt digest mismatch for {workload.id}")
    return {
        "path": str(relative_path),
        "sha256": digest,
        "bytes": len(data),
        "token_count": len(parsed),
        "prompt_sha256": workload.prompt_sha256,
        "digest_verified": True,
    }


def run_study(config: StudyConfig, runner, *, outdir, clock=None) -> dict:
    """Run warmup + measured pairs, write records/index/summary, return summary."""
    outdir = Path(outdir)
    if outdir.exists() and any(outdir.iterdir()):
        raise FileExistsError(f"outdir must be empty: {outdir}")
    _private_dir(outdir)
    records_dir = outdir / "records"
    warmup_dir = outdir / "warmup"
    artifacts_dir = outdir / "artifacts"
    for directory in (records_dir, warmup_dir, artifacts_dir):
        _private_dir(directory)

    workloads_list = _resolve_workloads(config)
    for workload in workloads_list:
        _validate_workload_cache(config, workload)
    prompt_file_evidence = {}
    for workload in workloads_list:
        if workload.file_backed:
            prompt_file_evidence[workload.id] = _materialize_prompt_file(workload, outdir)
    cells = _cell_specs(config, workloads_list)
    cell_by_key = {}
    for cell in cells:
        key = (cell["pairing"], cell["workload"].id)
        cell_by_key[key] = cell
    schedule = build_schedule(config, workloads_list)
    schedule_bytes = _write_json(outdir / "schedule.json", {"study_id": config.study_id, "schedule": schedule})
    schedule_sha = hashlib.sha256(schedule_bytes).hexdigest()

    runner_identity = {}
    try:
        candidate_identity = getattr(runner, "identity", None)
        if callable(candidate_identity):
            candidate_identity = candidate_identity()
        if isinstance(candidate_identity, dict):
            runner_identity = dict(candidate_identity)
    except Exception:
        runner_identity = {}

    measured_records = []
    warmup_records = []
    measured_index = []
    warmup_index = []
    measured_records_digest_rows = []
    warmup_records_digest_rows = []
    order_counts = {"AB": 0, "BA": 0}
    reset_counts = {"cleared": 0, "empty": 0, "not_reset": 0}
    seen_receipts = {kind: set() for kind, _error in _REF_KINDS}
    from .runner import RunnerRequest

    for entry in schedule:
        cell = cell_by_key[(entry["pairing"], entry["workload_id"])]
        workload = cell["workload"]
        pair_id = entry["pair_id"]
        is_warmup = bool(entry["warmup"])
        pair_index = entry["pair_index"]
        order = entry["order"]
        scope_key = f"{config.study_id}:{pair_id}:isolated"

        sides = {}
        side_extras = {}
        side_artifacts = {}
        side_sampling = {}
        side_instrumentation = {}
        side_results = {}
        positive_samples = None
        samples_a = None
        samples_b = None

        for side_label, _execution_arm in entry["execution"]:
            arm_label = cell["label_a"] if side_label == "A" else cell["label_b"]
            base_arm = cell["arm_a"] if side_label == "A" else cell["arm_b"]
            selectors = cell["selectors_a"] if side_label == "A" else cell["selectors_b"]
            env = cell["env_a"] if side_label == "A" else cell["env_b"]
            diagnostic = cell["diagnostic_a"] if side_label == "A" else cell["diagnostic_b"]
            verify_override = cell["verify_row_counts"][side_label] if cell["verify_row_counts"] else None
            if config.sampling_mode == "positive_temp":
                spec = config.positive_temp_spec
                seeds = list(entry["positive_temp_seeds"][side_label])
                (
                    aggregate,
                    extras,
                    artifact_payload,
                    sample_results,
                    artifact_path,
                    artifact_sha,
                    samples_for_test,
                    sampling_dict,
                ) = _positive_temp_side(
                    runner,
                    config=config,
                    cell=cell,
                    side_label=side_label,
                    arm_label=arm_label,
                    base_arm=base_arm,
                    selectors=selectors,
                    env=env,
                    workload=workload,
                    pair_id=pair_id,
                    scope_key=scope_key,
                    seeds=seeds,
                    artifacts_dir=artifacts_dir,
                    spec=spec,
                )
                side_results[side_label] = aggregate
                side_extras[side_label] = extras
                side_artifacts[side_label] = {"path": artifact_path, "sha256": artifact_sha, "payload": artifact_payload}
                side_sampling[side_label] = sampling_dict
                side_instrumentation[side_label] = None
                if side_label == "A":
                    samples_a = samples_for_test
                else:
                    samples_b = samples_for_test
            else:
                request = RunnerRequest(
                    run_id=f"{pair_id}-{side_label}-{arm_label}",
                    target=config.target,
                    workload_id=workload.id,
                    prompt_token_ids=tuple(workload.token_ids()),
                    max_new_tokens=workload.max_new_tokens,
                    arm=base_arm,
                    selectors=dict(selectors),
                    env=dict(env),
                    sampling=config.sampling,
                    lane=config.lane,
                    streams=config.streams,
                    stream_index=config.stream_index,
                    prefix_cache=config.cache_state["prefix_cache"],
                    warm_prefix_tokens=config.cache_state["warm_prefix_tokens"],
                    instrument_steps=config.instrument_steps,
                    scope_key=scope_key,
                    verify_row_count_override=verify_override,
                    diagnostic=diagnostic,
                    timeout_ms=config.timeout_ms,
                    prompt_token_ids_file=workload.prompt_token_ids_file,
                    prompt_token_ids_file_sha256=workload.prompt_token_ids_file_sha256,
                    prompt_text=workload.prompt,
                    revision=dict(config.revision),
                )
                result = _run_side(runner, request)
                if result.answer_key_match is None and result.text and result.status == "completed":
                    try:
                        evaluation = workloads.evaluate_workload(workload, result.text)
                        result.answer_key_match = evaluation["correct"] if type(evaluation.get("correct")) is bool else None
                    except Exception:
                        result.answer_key_match = None
                payload = result.artifact_payload(request)
                payload, payload_nonfinite = schema.sanitize_nonfinite(payload)
                if payload_nonfinite:
                    result._add_missing("non_finite_metric")
                    payload.setdefault("result", {}).setdefault("missing_evidence", []).append("non_finite_metric")
                artifact_data = (json.dumps(payload, sort_keys=True, ensure_ascii=True, allow_nan=False) + "\n").encode("utf-8")
                artifact_path = f"artifacts/{pair_id}.{side_label}.json"
                _write_private(artifacts_dir / f"{pair_id}.{side_label}.json", artifact_data)
                artifact_sha = hashlib.sha256(artifact_data).hexdigest()
                side_results[side_label] = result
                side_extras[side_label] = result.side_extras()
                side_artifacts[side_label] = {"path": artifact_path, "sha256": artifact_sha, "payload": payload}
                side_sampling[side_label] = config.sampling.to_dict()
                side_instrumentation[side_label] = result.instrumentation if result.steps_instrumented else None

        prompt_count = workload.prompt_token_count or len(workload.token_ids())
        side_a_dict = side_results["A"].to_side(
            label=cell["label_a"],
            sampling=side_sampling["A"],
            artifact_path=side_artifacts["A"]["path"],
            artifact_sha256=side_artifacts["A"]["sha256"],
            prompt_token_count=prompt_count,
        )
        side_b_dict = side_results["B"].to_side(
            label=cell["label_b"],
            sampling=side_sampling["B"],
            artifact_path=side_artifacts["B"]["path"],
            artifact_sha256=side_artifacts["B"]["sha256"],
            prompt_token_count=prompt_count,
        )
        for side_label in ("A", "B"):
            refreshed = side_results[side_label].side_extras()
            merged = dict(refreshed)
            merged.update(side_extras[side_label])
            missing_union = list(refreshed["missing_evidence"])
            for item in side_extras[side_label].get("missing_evidence", []) or []:
                if isinstance(item, str) and item and item not in missing_union:
                    missing_union.append(item)
            merged["missing_evidence"] = missing_union
            merged["truncated_input"] = bool(side_results[side_label].truncated_input)
            merged["answer_key_match"] = side_results[side_label].answer_key_match
            merged["prompt_tokens_consumed"] = side_results[side_label].prompt_tokens_consumed
            side_extras[side_label] = merged
        non_finite_detected = False
        for side_label in ("A", "B"):
            side_extras[side_label], changed = schema.sanitize_nonfinite(side_extras[side_label])
            if changed:
                non_finite_detected = True
                if "non_finite_metric" not in side_extras[side_label]["missing_evidence"]:
                    side_extras[side_label]["missing_evidence"].append("non_finite_metric")

        binding_missing = []
        binding_by_side = {}
        summary_sha = None
        if config.sampling_mode == "positive_temp":
            all_fresh = []
            all_restore = []
            all_receipts = []
            all_reset_receipts = []
            for side_label in ("A", "B"):
                sample_evidence = side_extras[side_label].get("positive_temp_sample_evidence", [])
                binding_by_side[side_label] = {
                    "sample_evidence": sample_evidence,
                    "sample_controller_evidence": side_extras[side_label].get("positive_temp_controller_evidence", []),
                }
                for item in sample_evidence:
                    all_fresh.append(item.get("fresh_launch_ref"))
                    all_restore.append(item.get("restoration_receipt_ref"))
                    all_receipts.append(item.get("receipt_ref"))
                    all_reset_receipts.append(item.get("reset_receipt_ref"))
                for item in side_extras[side_label].get("positive_temp_binding_missing", []) or []:
                    if item not in binding_missing:
                        binding_missing.append(item)
            if len(set(all_fresh)) != len(all_fresh) or any(ref is None for ref in all_fresh):
                if "fresh_launch_not_independent" not in binding_missing:
                    binding_missing.append("fresh_launch_not_independent")
            if len(set(all_restore)) != len(all_restore) or any(ref is None for ref in all_restore):
                if "restoration_not_independent" not in binding_missing:
                    binding_missing.append("restoration_not_independent")
            if len(set(all_receipts)) != len(all_receipts) or any(ref is None for ref in all_receipts):
                if "controller_receipt_not_independent" not in binding_missing:
                    binding_missing.append("controller_receipt_not_independent")
            if len(set(all_reset_receipts)) != len(all_reset_receipts) or any(ref is None for ref in all_reset_receipts):
                if "reset_receipt_not_independent" not in binding_missing:
                    binding_missing.append("reset_receipt_not_independent")
            merged_evidence = {}
            for side_label in ("A", "B"):
                evidence = side_results[side_label].controller_evidence if isinstance(side_results[side_label].controller_evidence, dict) else {}
                for key, value in evidence.items():
                    if key not in merged_evidence and value is not None:
                        merged_evidence[key] = value
            candidate_summary = merged_evidence.get("matched_summary_sha256")
            if isinstance(candidate_summary, str) and _HEX64.fullmatch(candidate_summary):
                summary_sha = candidate_summary
        else:
            for side_label in ("A", "B"):
                expected_selectors = cell["selectors_a"] if side_label == "A" else cell["selectors_b"]
                expected_env = cell["env_a"] if side_label == "A" else cell["env_b"]
                errors, binding = _binding_errors(
                    side_results[side_label],
                    expected_prompt_ids=workload.token_ids(),
                    workload=workload,
                    config=config,
                    expected_sampling=config.sampling.to_dict(),
                    expected_selectors=expected_selectors,
                    scope_key=scope_key,
                    require_summary=(not config.synthetic and config.sampling_mode == "greedy"),
                    expected_env=expected_env,
                )
                binding_by_side[side_label] = binding
                for item in errors:
                    if item not in side_extras[side_label]["missing_evidence"]:
                        side_extras[side_label]["missing_evidence"].append(item)
                    if item not in binding_missing:
                        binding_missing.append(item)
            reset_a = binding_by_side["A"].get("reset_receipt_ref")
            reset_b = binding_by_side["B"].get("reset_receipt_ref")
            if reset_a is not None and reset_b is not None and reset_a == reset_b:
                if "reset_receipt_not_independent" not in binding_missing:
                    binding_missing.append("reset_receipt_not_independent")
            if not config.synthetic and config.sampling_mode == "greedy":
                fresh_a = binding_by_side["A"].get("fresh_launch_ref")
                fresh_b = binding_by_side["B"].get("fresh_launch_ref")
                restore_a = binding_by_side["A"].get("restoration_receipt_ref")
                restore_b = binding_by_side["B"].get("restoration_receipt_ref")
                receipt_a = binding_by_side["A"].get("receipt_ref")
                receipt_b = binding_by_side["B"].get("receipt_ref")
                if fresh_a is not None and fresh_b is not None and fresh_a == fresh_b:
                    if "fresh_launch_not_independent" not in binding_missing:
                        binding_missing.append("fresh_launch_not_independent")
                if restore_a is not None and restore_b is not None and restore_a == restore_b:
                    if "restoration_not_independent" not in binding_missing:
                        binding_missing.append("restoration_not_independent")
                if receipt_a is not None and receipt_b is not None and receipt_a == receipt_b:
                    if "controller_receipt_not_independent" not in binding_missing:
                        binding_missing.append("controller_receipt_not_independent")
                summaries = [
                    binding_by_side["A"].get("matched_summary_sha256"),
                    binding_by_side["B"].get("matched_summary_sha256"),
                ]
                if not all(isinstance(item, str) and _HEX64.fullmatch(item) for item in summaries) or summaries[0] != summaries[1]:
                    if "matched_summary_sha256" not in binding_missing:
                        binding_missing.append("matched_summary_sha256")
                else:
                    summary_sha = summaries[0]
                if config.target == "spellbreak":
                    for side_label in ("A", "B"):
                        result = side_results[side_label]
                        steps = result.steps
                        instrumentation = result.instrumentation if isinstance(result.instrumentation, dict) else {}
                        logged = instrumentation.get("draft_source_by_step")
                        if not (result.steps_instrumented and isinstance(steps, list) and steps):
                            if "step_metadata" not in binding_missing:
                                binding_missing.append("step_metadata")
                            if "draft_source" not in binding_missing:
                                binding_missing.append("draft_source")
                        elif not (isinstance(logged, list) and len(logged) == len(steps)):
                            if "draft_source" not in binding_missing:
                                binding_missing.append("draft_source")
                        else:
                            for index, step_entry in enumerate(logged):
                                if not isinstance(step_entry, dict) or step_entry.get("draft_source") != steps[index].get("draft_source"):
                                    if "draft_source_mismatch" not in binding_missing:
                                        binding_missing.append("draft_source_mismatch")
                                    break
            else:
                merged_evidence = {}
                for side_label in ("A", "B"):
                    evidence = side_results[side_label].controller_evidence if isinstance(side_results[side_label].controller_evidence, dict) else {}
                    for key, value in evidence.items():
                        if key not in merged_evidence and value is not None:
                            merged_evidence[key] = value
                candidate_summary = merged_evidence.get("matched_summary_sha256")
                if isinstance(candidate_summary, str) and _HEX64.fullmatch(candidate_summary):
                    summary_sha = candidate_summary
        if config.sampling_mode == "positive_temp":
            refs = {"fresh_launch": [], "restoration": [], "controller_receipt": [], "reset_receipt": []}
            for side_label in ("A", "B"):
                for item in side_extras[side_label].get("positive_temp_sample_evidence", []):
                    refs["fresh_launch"].append(item.get("fresh_launch_ref"))
                    refs["restoration"].append(item.get("restoration_receipt_ref"))
                    refs["controller_receipt"].append(item.get("receipt_ref"))
                    refs["reset_receipt"].append(item.get("reset_receipt_ref"))
        else:
            refs = {"fresh_launch": [], "restoration": [], "controller_receipt": [], "reset_receipt": []}
            for side_label in ("A", "B"):
                binding = binding_by_side.get(side_label) or {}
                refs["fresh_launch"].append(binding.get("fresh_launch_ref"))
                refs["restoration"].append(binding.get("restoration_receipt_ref"))
                refs["controller_receipt"].append(binding.get("receipt_ref"))
                refs["reset_receipt"].append(binding.get("reset_receipt_ref"))
        for item in _consume_receipt_refs(seen_receipts, refs):
            if item not in binding_missing:
                binding_missing.append(item)
            for side_label in ("A", "B"):
                if item not in side_extras[side_label]["missing_evidence"]:
                    side_extras[side_label]["missing_evidence"].append(item)
        reset_control = _reset_protocol_from_sides(side_results["A"], side_results["B"], scope_key)
        if reset_control["suffix_store"] == "not_reset" or reset_control["template_history"] == "not_reset":
            if "reset_protocol_unconfirmed" not in binding_missing:
                binding_missing.append("reset_protocol_unconfirmed")
        reset_counts[reset_control["suffix_store"]] = reset_counts.get(reset_control["suffix_store"], 0) + 1
        kind = KIND_BY_WORKLOAD.get(workload.schema_kind)
        if kind is None:
            raise ValueError(f"workload kind {workload.schema_kind!r} has no controller kind mapping")
        controller_evidence_a = dict(side_results["A"].controller_evidence or {})
        controller_evidence_b = dict(side_results["B"].controller_evidence or {})
        evidence_merged = {}
        for evidence in (controller_evidence_a, controller_evidence_b):
            for key, value in evidence.items():
                if key not in evidence_merged and value is not None:
                    evidence_merged[key] = value
        if config.synthetic:
            controller = {
                "invocation": "synthetic-runner",
                "receipt_ref": f"synthetic-receipt:{pair_id}",
                "matched_summary_sha256": None,
                "fresh_launch_ref": str(
                    evidence_merged.get("fresh_launch_receipt_reference")
                    or evidence_merged.get("fresh_launch_ref")
                    or f"synthetic-launch:{pair_id}"
                ),
                "restoration_receipt_ref": str(
                    evidence_merged.get("restoration_receipt_reference")
                    or evidence_merged.get("restoration_receipt_ref")
                    or f"synthetic-restoration:{pair_id}"
                ),
            }
        else:
            if config.sampling_mode == "greedy" and summary_sha is None:
                if "matched_summary_sha256" not in binding_missing:
                    binding_missing.append("matched_summary_sha256")
            controller = {
                "invocation": str(evidence_merged.get("invocation") or f"unrecorded:invocation:{pair_id}"),
                "receipt_ref": str(
                    evidence_merged.get("receipt_reference")
                    or evidence_merged.get("receipt_ref")
                    or f"unrecorded:receipt:{pair_id}"
                ),
                "matched_summary_sha256": summary_sha,
                "fresh_launch_ref": str(
                    evidence_merged.get("fresh_launch_receipt_reference")
                    or evidence_merged.get("fresh_launch_ref")
                    or f"unrecorded:fresh-launch:{pair_id}"
                ),
                "restoration_receipt_ref": str(
                    evidence_merged.get("restoration_receipt_reference")
                    or evidence_merged.get("restoration_receipt_ref")
                    or f"unrecorded:restoration:{pair_id}"
                ),
            }
        draft_sources_logged = bool(_draft_sources_logged(side_results["A"]) and _draft_sources_logged(side_results["B"]))
        reset_evidence = {
            "mechanism": (
                "fresh isolated scope per side and run: suffix store cleared/empty and template history reset/pinned; "
                "scope key recorded in draft_state_reset"
            ),
            "observed_result": (
                f"suffix_store={reset_control['suffix_store']}; template_history={reset_control['template_history']}; "
                f"scope_key={scope_key}"
            ),
            "per_step_draft_source_logged": draft_sources_logged,
        }
        if config.sampling_mode == "positive_temp":
            positive_samples = {
                "A": samples_a if isinstance(samples_a, list) else None,
                "B": samples_b if isinstance(samples_b, list) else None,
            }
            if binding_missing or positive_samples["A"] is None or positive_samples["B"] is None:
                positive_samples = {"A": None, "B": None}
        controls = {
            "toggled_setting": cell["toggled_setting"],
            "arm_left": cell["label_a"],
            "arm_right": cell["label_b"],
            "kind": kind,
            "width": config.streams,
            "budget": workload.max_new_tokens,
            "temperature": float(config.sampling.temperature),
            "pair_index": pair_index,
            "order": order,
            "counterbalanced": bool(entry["counterbalanced"]),
            "revision": dict(config.revision),
            "mode_selectors": {"A": dict(cell["selectors_a"]), "B": dict(cell["selectors_b"])},
            "draft_state_reset": reset_control,
            "cache_state": dict(config.cache_state),
            "controller": controller,
            "reset_evidence": reset_evidence,
        }
        merged_identity = _merge_identity(config.identity, runner_identity, side_results["A"].identity, side_results["B"].identity)
        observed_arm_env = {}
        for side_label in ("A", "B"):
            observed_value = None
            if config.sampling_mode == "positive_temp":
                sample_evidence = side_extras[side_label].get("positive_temp_sample_evidence", [])
                envs = [item.get("observed_env") for item in sample_evidence if isinstance(item, dict)]
                if envs and all(isinstance(env, dict) for env in envs) and all(env == envs[0] for env in envs):
                    observed_value = dict(envs[0])
            else:
                observed_value = (binding_by_side.get(side_label) or {}).get("observed_env")
                if not isinstance(observed_value, dict):
                    observed_value = side_extras[side_label].get("observed_env")
            observed_arm_env[side_label] = dict(observed_value) if isinstance(observed_value, dict) else None
        extra_fields = {
            "study_id": config.study_id,
            "study_kind": config.study_kind,
            "harness_version": HARNESS_VERSION,
            "warmup": is_warmup,
            "lane": config.lane,
            "streams": config.streams,
            "stream_index": config.stream_index,
            "requested_arm_env": {"A": dict(cell["env_a"]), "B": dict(cell["env_b"])},
            "observed_arm_env": observed_arm_env,
            "arm_env": observed_arm_env,
            "base_env": dict(BASE_ENV) if config.target == "spellbreak" else {},
            "options_provenance": (
                OPTIONS_PROVENANCE
                if config.target == "spellbreak"
                else {
                    "HALOMESH_SPEC_ENABLED": {"value": "false", "provenance": "PKT-03 smoke criteria: unset/false"},
                    "HALOMESH_VISION_ENABLED": {"value": "false", "provenance": "PKT-03 smoke criteria: disabled/unset"},
                    "HALOMESH_DRAFTER_BYTES": {"value": "0", "provenance": "PKT-03 smoke criteria: drafting off"},
                }
            ),
            "reset_protocol": {
                "required": {
                    "suffix_store": RESET_PROTOCOL["suffix_store"],
                    "template_history": RESET_PROTOCOL["template_history"],
                },
                "scope_key": scope_key,
                "note": (
                    "The gateway-shared scope-keyed suffix store is fed by previously emitted tokens; "
                    "0 cached does not prove equal draft history. Both the suffix store and template "
                    "history are reset between sides and runs, and the scope key is recorded."
                ),
            },
            "draft_source_by_step": {
                "A": (side_results["A"].instrumentation or {}).get("draft_source_by_step"),
                "B": (side_results["B"].instrumentation or {}).get("draft_source_by_step"),
            },
            "cache_details": dict(config.cache_details or {}),
            "prompt_files": dict(prompt_file_evidence),
            "binding": {
                "A": binding_by_side.get("A"),
                "B": binding_by_side.get("B"),
                "pair": {
                    "missing": list(binding_missing),
                    "fresh_launch_refs": {
                        label: (binding_by_side.get(label) or {}).get("fresh_launch_ref")
                        for label in ("A", "B")
                    },
                    "restoration_receipt_refs": {
                        label: (binding_by_side.get(label) or {}).get("restoration_receipt_ref")
                        for label in ("A", "B")
                    },
                    "matched_summary_sha256": summary_sha,
                    "draft_sources_logged": draft_sources_logged,
                    "requested_arm_env": {"A": dict(cell["env_a"]), "B": dict(cell["env_b"])},
                    "observed_arm_env": observed_arm_env,
                },
            },
        }
        if config.sampling_mode == "positive_temp":
            extra_fields["positive_temp_schedule"] = {
                "pair_index": pair_index,
                "cell_index": entry.get("cell_index", 0),
                "cells_count": len(cells),
                "warmup": is_warmup,
                "lane": config.lane,
                "seeds": entry["positive_temp_seeds"],
                "temperature": 0.7,
                "top_p": 0.95,
                "n_samples": config.positive_temp_spec["n_samples"],
                "seed_scheme": "base=seed+lane*(cells_count*slots_per_cell*2*n); offset=cell_index*(slots_per_cell*2*n)+slot*(2*n); A:+0..n-1; B:+n..2n-1",
            }
        references = {
            label: dict(side_results[label].reference)
            for label in ("A", "B")
            if isinstance(side_results[label].reference, dict) and side_results[label].reference
        }
        if references:
            extra_fields["reference"] = next(iter(references.values()))
            extra_fields["reference_by_side"] = references
        if config.synthetic:
            extra_fields["fixture_anchors"] = {
                "kind": "synthetic-dev-fixture",
                "runtime_pins": "null",
                "note": "host fixture: no runtime pins, no runtime branches, timing_measured false; synthetic equality/probe results only in extras",
            }
        p5_target = workload.task.get("p5_target")
        if isinstance(p5_target, dict):
            if p5_target.get("kind") == "tool_return_warm":
                target_ms = p5_target.get("first_visible_target_ms", workloads.TOOL_RETURN_TARGET_MS)
            else:
                target_ms = p5_target.get("cold_prefill_target_s", workloads.PREFILL_TARGET_SECONDS) * 1000.0
            p5_eval = {"kind": p5_target.get("kind"), "target_first_visible_ms": target_ms}
            for side_label in ("A", "B"):
                first_visible = side_results[side_label].first_visible_ms
                p5_eval[side_label] = {
                    "first_visible_ms": first_visible,
                    "within_target": bool(first_visible is not None and first_visible <= target_ms),
                }
            extra_fields["p5_target_evaluation"] = p5_eval
        if cell["kind"] != "matched":
            extra_fields["diagnostic"] = {
                "verify_row_counts": dict(cell["verify_row_counts"]),
                "base_arm": cell["base_arm"],
                "overrides": {
                    "A": cell["diagnostic_a"],
                    "B": cell["diagnostic_b"],
                },
                "kernel_boundaries": list(KERNEL_BOUNDARIES),
                "note": (
                    "Diagnostic pair: identical prompt/history/budget, greedy 0.0, only verify_row_count "
                    "(pa.m) differs. Kept separate from the P2 drafting/spec matched-pair contract."
                ),
            }
        if config.sampling_mode == "positive_temp":
            extra_fields["positive_temp_sample_definition"] = {
                "statistic_input": "first_generated_token_id",
                "position": 0,
                "samples_per_side": config.positive_temp_spec["n_samples"],
                "seed_scheme": "lane and cell strided; A: offset+0..n-1; B: offset+n..2n-1",
            }
        controls, changed = schema.sanitize_nonfinite(controls)
        non_finite_detected = non_finite_detected or changed
        merged_identity, changed = schema.sanitize_nonfinite(merged_identity)
        non_finite_detected = non_finite_detected or changed
        extra_fields, changed = schema.sanitize_nonfinite(extra_fields)
        non_finite_detected = non_finite_detected or changed
        if non_finite_detected:
            if "non_finite_metric" not in binding_missing:
                binding_missing.append("non_finite_metric")
            extra_fields["binding_missing"] = list(binding_missing)
            pair_binding = extra_fields.get("binding", {}).get("pair")
            if isinstance(pair_binding, dict) and "non_finite_metric" not in pair_binding.get("missing", []):
                pair_binding.setdefault("missing", []).append("non_finite_metric")
            for side_label in ("A", "B"):
                if "non_finite_metric" not in side_extras[side_label]["missing_evidence"]:
                    side_extras[side_label]["missing_evidence"].append("non_finite_metric")
        try:
            record = parity.build_record(
                pair_id=pair_id,
                workload=workload,
                controls=controls,
                side_a=side_a_dict,
                side_b=side_b_dict,
                side_extras_a=side_extras["A"],
                side_extras_b=side_extras["B"],
                arms={"A": cell["label_a"], "B": cell["label_b"]},
                pairing=cell["pairing"],
                sampling_mode=config.sampling_mode,
                target=config.target,
                track=config.track,
                author_thread=config.author_thread,
                identity=merged_identity,
                instrumentation_a=side_instrumentation["A"],
                instrumentation_b=side_instrumentation["B"],
                positive_temp_spec=config.positive_temp_spec if config.sampling_mode == "positive_temp" else None,
                positive_temp_samples=positive_samples if config.sampling_mode == "positive_temp" else None,
                synthetic=config.synthetic,
                extra_fields=extra_fields,
                binding_missing=binding_missing,
            )
            schema.validate_record(record)
            schema.validate_exported_schema(record)
        except Exception as exc:
            record = _fallback_record(
                pair_id=pair_id,
                workload=workload,
                cell=cell,
                config=config,
                scope_key=scope_key,
                pair_index=pair_index,
                order=order,
                entry=entry,
                side_artifacts=side_artifacts,
                merged_identity=merged_identity,
                binding_missing=binding_missing,
                error=f"{type(exc).__name__}: {exc}",
            )
        if is_warmup:
            path = warmup_dir / f"{pair_id}.json"
        else:
            path = records_dir / f"{pair_id}.json"
        _, record_sha = _write_canonical(path, record)
        index_row = {
            "pair_id": pair_id,
            "file": str(path.relative_to(outdir)),
            "sha256": record_sha,
            "warmup": is_warmup,
            "workload_id": workload.id,
            "workload_kind": workload.schema_kind,
            "pairing": cell["pairing"],
            "pair_index": pair_index,
            "order": order,
            "counterbalanced": bool(entry["counterbalanced"]),
            "toggled_setting": cell["toggled_setting"],
            "sampling_mode": config.sampling_mode,
            "arms": {"A": cell["label_a"], "B": cell["label_b"]},
            "synthetic": bool(config.synthetic),
            "parity_verdict": record["comparison"]["parity_verdict"],
            "greedy_exact_match": record["comparison"]["greedy_exact_match"],
            "first_divergent_index": record["comparison"]["first_divergent_index"],
            "termination_mismatch": record["comparison"]["termination_mismatch"],
            "divergence_class": record["comparison"]["divergence"]["class"],
            "divergence_confidence": record["comparison"]["divergence"]["confidence"],
            "record_type": record["record_type"],
            "first_divergent_ordinal": record["comparison"]["first_divergent_ordinal"],
            "result": record["comparison"]["result"],
            "positive_temp_verdict": (
                record["comparison"]["positive_temp"]["verdict"]
                if isinstance(record["comparison"]["positive_temp"], dict)
                else None
            ),
            "missing_evidence": list(record["comparison"]["missing_evidence"]),
        }
        if is_warmup:
            warmup_records.append(record)
            warmup_index.append(index_row)
            warmup_records_digest_rows.append({"pair_id": pair_id, "sha256": record_sha})
        else:
            measured_records.append(record)
            measured_index.append(index_row)
            measured_records_digest_rows.append({"pair_id": pair_id, "sha256": record_sha})
            order_counts[order] += 1

    index_bytes = "".join(schema.canonical_json(row) + "\n" for row in measured_index).encode("utf-8")
    _write_private(outdir / "index.jsonl", index_bytes)
    warmup_index_bytes = "".join(schema.canonical_json(row) + "\n" for row in warmup_index).encode("utf-8")
    _write_private(outdir / "warmup-index.jsonl", warmup_index_bytes)

    summary = stats.aggregate_study(
        measured_records,
        config=config.config_dict(),
        warmup_records=warmup_records,
        resamples=config.resamples,
        seed=config.seed,
    )
    summary.update(
        {
            "study_id": config.study_id,
            "study_kind": config.study_kind,
            "harness_version": HARNESS_VERSION,
            "schema_version": schema.SCHEMA_VERSION,
            "schema_doc_revision": schema.SCHEMA_DOC_REVISION,
            "target": config.target,
            "track": config.track,
            "synthetic": bool(config.synthetic),
            "identity": merged_identity,
            "warmup_included_in_statistics": False,
            "record_count": len(measured_records),
            "warmup_record_count": len(warmup_records),
            "records_sha256": schema.sha256_json(measured_records_digest_rows),
            "warmup_records_sha256": schema.sha256_json(warmup_records_digest_rows),
            "index_sha256": hashlib.sha256(index_bytes).hexdigest(),
            "warmup_index_sha256": hashlib.sha256(warmup_index_bytes).hexdigest(),
            "schedule_sha256": schedule_sha,
            "suite": workloads.suite_summary(workloads_list),
            "counterbalancing": {
                "orders": dict(order_counts),
                "counterbalanced": bool(order_counts["AB"] > 0 and order_counts["BA"] > 0),
            },
            "draft_state_reset_counts": dict(reset_counts),
            "all_four_dimensions_present": sorted(summary["dimensions"].keys()) == sorted(stats.DIMENSIONS),
        }
    )
    _write_json(outdir / "study-summary.json", summary)
    return summary


def default_synthetic_revision() -> dict:
    """Host-fixture revision: all runtime pins null, source anchors live in extras."""
    return {
        "manifest_sha256": None,
        "runtime_git_tree_id": None,
        "runtime_commit": None,
        "base_pin": None,
        "base_pin_type": None,
        "diff_sha256": None,
        "runtime_tree_sha256": None,
        "overlay": "dev-synthetic-fixture",
    }
