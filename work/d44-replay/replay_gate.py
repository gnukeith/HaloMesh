#!/usr/bin/env python3
"""Strict offline replay-evidence comparator for HaloMesh.

Validates a versioned evidence bundle, joins response observations to trace
records only by unique (run, request, session) identity, enforces measured
batch/path witnesses and stable recipes, compares paired repeats, and emits a
sanitized verdict. It performs no HTTP, no cluster access and no statistical
distribution tests.
"""

from __future__ import annotations

import json
import math
import re
import sys

SCHEMA = "halomesh.replay.evidence.v1"
VERDICT_SCHEMA = "halomesh.replay.verdict.v1"
KINDS = ("deterministic", "sampled_diagnostic")
FINISH_REASONS = ("stop", "length", "tool_calls", "content_filter", "function_call")
ALLOWED_PATHS = ("target_decode", "spec_draft", "spec_verify", "spec_rollback")
SPEC_PATHS = ("spec_draft", "spec_verify", "spec_rollback")
CORE_EFFECTIVE = (
    "spec_mode",
    "spec_max_drafts",
    "mixed_batch",
    "suffix_max_k",
    "batch_spec_adaptive",
    "hip_graphs",
    "tier1_fusions",
    "scheduler",
)
SAMPLING_KEYS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "seed",
    "max_tokens",
    "stop",
    "presence_penalty",
    "frequency_penalty",
)
NON_SEED_CONTROLS = (
    "temperature",
    "top_p",
    "top_k",
    "min_p",
    "stop",
    "presence_penalty",
    "frequency_penalty",
)

MAX_EVIDENCE_BYTES = 64 * 1024 * 1024
MAX_ID_LEN = 4096
MAX_OBSERVATIONS = 200_000
MAX_PROMPTS = 1024
MAX_REPEATS = 4096
MAX_STREAMS = 1024
MAX_TOKENS = 8192
MAX_PROMPT_TOKENS = 1_000_000
MAX_TOKEN_ID = (1 << 32) - 1
MAX_VOCAB = 2_000_000
MAX_STEPS = 200_000
MAX_LOGPROB_WORK = 5_000_000
PROBABILITY_TOLERANCE = 1e-6
LOGPROB_SUM_TOLERANCE = 1e-6
EFFECTIVE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
LIMITATIONS = [
    "offline evidence comparison only; it does not call a gateway or backend",
    "sampled diagnostic compares recorded complete conditional probabilities under identical prefixes; finite samples do not prove a full sampling distribution",
    "measured decode/verify steps are limited to the supplied trace records",
]


class InvalidEvidence(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _fail(reason: str):
    raise InvalidEvidence(reason)


def _keys(obj, required, optional=()):
    if type(obj) is not dict:
        _fail("wrong_type")
    if any(type(k) is not str for k in obj):
        _fail("unknown_field")
    present = set(obj)
    req = set(required)
    if not req <= present:
        _fail("missing_field")
    if not present <= req | set(optional):
        _fail("unknown_field")
    return obj


def _ident(value):
    if type(value) is not str or not value or len(value) > MAX_ID_LEN or not value.strip():
        _fail("invalid_id")
    if "\x00" in value:
        _fail("invalid_id")
    return value


def _text(value, max_len=256):
    if type(value) is not str or not value or len(value) > max_len or not value.strip():
        _fail("wrong_type")
    return value


def _digest(value):
    if type(value) is not str or len(value) != 64:
        _fail("invalid_digest")
    if any(c not in "0123456789abcdef" for c in value):
        _fail("invalid_digest")
    return value


def _bool(value):
    if type(value) is not bool:
        _fail("wrong_type")
    return value


def _int(value, low, high, reason="wrong_type"):
    if type(value) is not int or not (low <= value <= high):
        _fail(reason)
    return value


def _number(value, reason="wrong_type"):
    if type(value) not in (int, float) or type(value) is bool:
        _fail(reason)
    number = float(value)
    if not math.isfinite(number):
        _fail("non_finite_number")
    return number


def _token_ids(value, *, allow_empty, max_len):
    if type(value) is not list or len(value) > max_len:
        _fail("invalid_token_ids")
    if not allow_empty and not value:
        _fail("invalid_token_ids")
    for token in value:
        if type(token) is not int or not (0 <= token <= MAX_TOKEN_ID):
            _fail("invalid_token_ids")
    return value


def _completion_ids(value):
    if type(value) is not list:
        _fail("wrong_type")
    if not value:
        _fail("missing_completion_ids")
    if len(value) > MAX_TOKENS:
        _fail("invalid_token_ids")
    for token in value:
        if type(token) is not int or not (0 <= token <= MAX_TOKEN_ID):
            _fail("invalid_token_ids")
    return value


def _finish_reason(value):
    if type(value) is not str or value not in FINISH_REASONS:
        _fail("invalid_finish_reason")
    return value


def _usage(value):
    usage = _keys(value, ("prompt_tokens", "completion_tokens", "total_tokens"))
    prompt = _int(usage["prompt_tokens"], 0, (1 << 63) - 1)
    completion = _int(usage["completion_tokens"], 0, (1 << 63) - 1)
    total = _int(usage["total_tokens"], 0, (1 << 63) - 1)
    if total != prompt + completion:
        _fail("usage_mismatch")
    return {"prompt_tokens": prompt, "completion_tokens": completion, "total_tokens": total}


def _same_value(left, right):
    if type(left) is not type(right):
        return False
    if type(left) is float:
        return math.isfinite(left) and math.isfinite(right) and left == right
    return left == right


def _same_map(left, right):
    if set(left) != set(right):
        return False
    return all(_same_value(left[key], right[key]) for key in left)


def _parse_recipe(raw):
    recipe = _keys(raw, ("kind", "intended_differences", "min_repeats"))
    kind = recipe["kind"]
    if kind not in KINDS:
        _fail("invalid_recipe")
    min_repeats = _int(recipe["min_repeats"], 2, MAX_REPEATS, "invalid_recipe")
    paths = recipe["intended_differences"]
    if type(paths) is not list or len(paths) > 64:
        _fail("intended_difference_invalid")
    if any(type(p) is not str for p in paths) or len(set(paths)) != len(paths):
        _fail("intended_difference_invalid")
    effective_keys = set()
    for path in paths:
        if path in ("backend.build_sha256", "concurrency.stream_count"):
            continue
        if path.startswith("backend.effective."):
            key = path[len("backend.effective."):]
            if EFFECTIVE_KEY_RE.fullmatch(key):
                effective_keys.add(key)
                continue
        _fail("intended_difference_invalid")
    return {
        "kind": kind,
        "intended_differences": set(paths),
        "intended_effective_keys": effective_keys,
        "min_repeats": min_repeats,
    }


def _parse_model(raw):
    model = _keys(raw, ("model_id", "weights_sha256"))
    return {"model_id": _ident(model["model_id"]), "weights_sha256": _digest(model["weights_sha256"])}


def _parse_tokenizer(raw):
    tokenizer = _keys(raw, ("tokenizer_id", "tokenizer_sha256"))
    return {
        "tokenizer_id": _ident(tokenizer["tokenizer_id"]),
        "tokenizer_sha256": _digest(tokenizer["tokenizer_sha256"]),
    }


def _parse_effective(raw):
    if type(raw) is not dict:
        _fail("wrong_type")
    if not set(CORE_EFFECTIVE) <= set(raw):
        _fail("missing_field")
    if len(raw) > 128:
        _fail("wrong_type")
    out = {}
    for key, value in raw.items():
        if type(key) is not str or not EFFECTIVE_KEY_RE.fullmatch(key):
            _fail("wrong_type")
        if key == "spec_mode":
            if type(value) is not str or value not in ("off", "on"):
                _fail("wrong_type")
            out[key] = value
        elif key in ("spec_max_drafts", "suffix_max_k"):
            out[key] = _int(value, 0, 1_000_000_000, "wrong_type")
        elif key in ("mixed_batch", "batch_spec_adaptive", "hip_graphs", "tier1_fusions"):
            out[key] = _bool(value)
        elif key == "scheduler":
            out[key] = _text(value, 256)
        elif type(value) is bool:
            out[key] = value
        elif type(value) is int and -(1 << 63) <= value <= (1 << 63) - 1:
            out[key] = value
        elif type(value) is float:
            if not math.isfinite(value):
                _fail("non_finite_number")
            out[key] = value
        elif type(value) is str and len(value) <= 256:
            out[key] = value
        else:
            _fail("wrong_type")
    return out


def _parse_backend(raw):
    backend = _keys(raw, ("build_sha256", "effective"))
    return {
        "build_sha256": _digest(backend["build_sha256"]),
        "effective": _parse_effective(backend["effective"]),
    }


def _parse_prompts(raw):
    if type(raw) is not list or not (1 <= len(raw) <= MAX_PROMPTS):
        _fail("invalid_prompts")
    prompts = []
    seen = set()
    for item in raw:
        prompt = _keys(item, ("prompt_id", "history_id", "prompt_token_ids"))
        prompt_id = _ident(prompt["prompt_id"])
        if prompt_id in seen:
            _fail("invalid_prompts")
        seen.add(prompt_id)
        prompts.append(
            {
                "prompt_id": prompt_id,
                "history_id": _ident(prompt["history_id"]),
                "prompt_token_ids": list(
                    _token_ids(prompt["prompt_token_ids"], allow_empty=False, max_len=MAX_PROMPT_TOKENS)
                ),
            }
        )
    return prompts


def _parse_runs(raw):
    if type(raw) is not list or len(raw) != 2:
        _fail("invalid_runs")
    runs = []
    run_ids = set()
    roles = set()
    for item in raw:
        run = _keys(
            item,
            ("run_id", "role", "stream_count", "repeats", "model", "tokenizer", "backend", "prompts"),
        )
        run_id = _ident(run["run_id"])
        role = run["role"]
        if role not in ("baseline", "candidate") or role in roles:
            _fail("invalid_runs")
        if run_id in run_ids:
            _fail("duplicate_run")
        roles.add(role)
        run_ids.add(run_id)
        stream_count = _int(run["stream_count"], 1, MAX_STREAMS, "invalid_runs")
        repeats = _int(run["repeats"], 1, MAX_REPEATS, "invalid_runs")
        prompts = _parse_prompts(run["prompts"])
        runs.append(
            {
                "run_id": run_id,
                "role": role,
                "stream_count": stream_count,
                "repeats": repeats,
                "model": _parse_model(run["model"]),
                "tokenizer": _parse_tokenizer(run["tokenizer"]),
                "backend": _parse_backend(run["backend"]),
                "prompts": prompts,
                "prompt_by_id": {p["prompt_id"]: p for p in prompts},
            }
        )
    return runs


def _parse_sampling(raw):
    sampling = _keys(raw, SAMPLING_KEYS)
    temperature = _number(sampling["temperature"])
    if not (0.0 <= temperature <= 2.0):
        _fail("sampling_invalid")
    top_p = _number(sampling["top_p"])
    if not (0.0 < top_p <= 1.0):
        _fail("sampling_invalid")
    top_k = _int(sampling["top_k"], 0, 1_000_000, "sampling_invalid")
    min_p = _number(sampling["min_p"])
    if not (0.0 <= min_p < 1.0):
        _fail("sampling_invalid")
    seed = sampling["seed"]
    if seed is not None:
        seed = _int(seed, 0, (1 << 64) - 1, "sampling_invalid")
    max_tokens = _int(sampling["max_tokens"], 1, MAX_TOKENS, "sampling_invalid")
    stop = sampling["stop"]
    if type(stop) is not list or len(stop) > 64:
        _fail("sampling_invalid")
    for item in stop:
        if type(item) is not str or len(item) > 256:
            _fail("sampling_invalid")
    presence = _number(sampling["presence_penalty"])
    frequency = _number(sampling["frequency_penalty"])
    return {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "seed": seed,
        "max_tokens": max_tokens,
        "stop": list(stop),
        "presence_penalty": presence,
        "frequency_penalty": frequency,
    }


def _parse_logprobs(raw, prompt_tokens, completion_ids, work):
    logprobs = _keys(raw, ("complete", "vocab_size", "positions"))
    complete = _bool(logprobs["complete"])
    if not complete:
        _fail("incomplete_logprobs")
    vocab_size = _int(logprobs["vocab_size"], 1, MAX_VOCAB, "invalid_logprob_support")
    positions_raw = logprobs["positions"]
    if type(positions_raw) is not list or len(positions_raw) != len(completion_ids):
        _fail("incomplete_logprobs")
    expected_prefix = list(prompt_tokens)
    positions = []
    for completion_index, item in enumerate(positions_raw):
        position = _keys(item, ("prefix_token_ids", "candidates"))
        prefix = _token_ids(
            position["prefix_token_ids"],
            allow_empty=True,
            max_len=len(prompt_tokens) + len(completion_ids),
        )
        work[0] += len(expected_prefix)
        if work[0] > MAX_LOGPROB_WORK:
            _fail("evidence_too_large")
        if len(prefix) != len(expected_prefix) or prefix != expected_prefix:
            _fail("invalid_logprob_prefix")
        candidates = position["candidates"]
        if type(candidates) is not list or len(candidates) != vocab_size:
            _fail("invalid_logprob_support")
        logprob_values = []
        for token_index, candidate in enumerate(candidates):
            cand = _keys(candidate, ("token_id", "logprob"))
            if type(cand["token_id"]) is not int or cand["token_id"] != token_index:
                _fail("invalid_logprob_support")
            lp = _number(cand["logprob"])
            if lp > 0.0:
                _fail("invalid_logprob_value")
            logprob_values.append(lp)
        probability_sum = math.fsum(math.exp(lp) for lp in logprob_values)
        if abs(probability_sum - 1.0) > LOGPROB_SUM_TOLERANCE:
            _fail("invalid_logprob_distribution")
        expected_prefix.append(completion_ids[completion_index])
        positions.append({"prefix_token_ids": prefix, "logprobs": tuple(logprob_values)})
    return {"vocab_size": vocab_size, "positions": positions}


def _parse_steps(raw_steps, request_id):
    if type(raw_steps) is not list or len(raw_steps) > MAX_STEPS:
        _fail("invalid_steps")
    steps = []
    previous_step = None
    for raw in raw_steps:
        step = _keys(
            raw,
            ("step", "batch_size", "batch_order", "row", "paths", "drafts", "accepted", "rejected"),
        )
        step_index = _int(step["step"], 0, (1 << 31) - 1, "invalid_steps")
        if previous_step is not None:
            if step_index == previous_step:
                _fail("duplicate_step")
            if step_index < previous_step:
                _fail("step_order_invalid")
        previous_step = step_index
        batch_size = _int(step["batch_size"], 1, MAX_STREAMS, "batch_order_mismatch")
        batch_order = step["batch_order"]
        if type(batch_order) is not list or not batch_order or len(batch_order) != batch_size:
            _fail("batch_order_mismatch")
        for member in batch_order:
            _ident(member)
        if len(set(batch_order)) != len(batch_order):
            _fail("batch_order_mismatch")
        row = _int(step["row"], 0, batch_size - 1, "batch_row_mismatch")
        if batch_order[row] != request_id:
            _fail("batch_row_mismatch")
        paths_raw = step["paths"]
        if type(paths_raw) is not list or not paths_raw or len(paths_raw) > len(ALLOWED_PATHS):
            _fail("invalid_paths")
        if any(type(p) is not str or p not in ALLOWED_PATHS for p in paths_raw):
            _fail("invalid_paths")
        if len(set(paths_raw)) != len(paths_raw):
            _fail("invalid_paths")
        if "target_decode" not in paths_raw:
            _fail("missing_target_path")
        paths = list(paths_raw)
        drafts = _int(step["drafts"], 0, 1_000_000_000, "spec_path_count_mismatch")
        accepted = _int(step["accepted"], 0, 1_000_000_000, "spec_path_count_mismatch")
        rejected = _int(step["rejected"], 0, 1_000_000_000, "spec_path_count_mismatch")
        if accepted + rejected != drafts:
            _fail("spec_path_count_mismatch")
        has_draft = "spec_draft" in paths
        has_verify = "spec_verify" in paths
        has_rollback = "spec_rollback" in paths
        if drafts > 0:
            if not (has_draft and has_verify):
                _fail("spec_path_count_mismatch")
        elif has_draft or has_verify:
            _fail("spec_path_count_mismatch")
        if rejected > 0:
            if not has_rollback:
                _fail("spec_path_count_mismatch")
        elif has_rollback:
            _fail("spec_path_count_mismatch")
        steps.append(
            {
                "step": step_index,
                "batch_size": batch_size,
                "batch_order": list(batch_order),
                "row": row,
                "paths": paths,
                "drafts": drafts,
                "accepted": accepted,
                "rejected": rejected,
            }
        )
    return steps


def _parse_observations(raw_obs, runs_by_id, work):
    if type(raw_obs) is not list or len(raw_obs) > MAX_OBSERVATIONS:
        _fail("invalid_observations")
    observations = []
    request_ids = set()
    session_ids = set()
    for raw in raw_obs:
        obs_raw = _keys(
            raw,
            (
                "run_id",
                "request_id",
                "session_id",
                "prompt_id",
                "history_id",
                "repeat",
                "slot",
                "sampling",
                "response",
            ),
            ("logprobs",),
        )
        run_id = _ident(obs_raw["run_id"])
        run = runs_by_id.get(run_id)
        if run is None:
            _fail("unknown_run")
        request_id = _ident(obs_raw["request_id"])
        if request_id in request_ids:
            _fail("duplicate_request_id")
        request_ids.add(request_id)
        session_id = _ident(obs_raw["session_id"])
        if session_id in session_ids:
            _fail("duplicate_session_id")
        session_ids.add(session_id)
        prompt_id = _ident(obs_raw["prompt_id"])
        prompt = run["prompt_by_id"].get(prompt_id)
        if prompt is None:
            _fail("unknown_prompt")
        history_id = _ident(obs_raw["history_id"])
        if history_id != prompt["history_id"]:
            _fail("history_mismatch")
        repeat = _int(obs_raw["repeat"], 0, run["repeats"] - 1, "bad_repeat")
        slot = _int(obs_raw["slot"], 0, run["stream_count"] - 1, "bad_slot")
        sampling = _parse_sampling(obs_raw["sampling"])
        response = _keys(
            obs_raw["response"],
            ("completion_token_ids", "finish_reason", "usage", "complete", "terminated"),
        )
        completion_ids = _completion_ids(response["completion_token_ids"])
        finish_reason = _finish_reason(response["finish_reason"])
        usage = _usage(response["usage"])
        if not _bool(response["complete"]):
            _fail("incomplete_completion")
        if not _bool(response["terminated"]):
            _fail("unterminated_completion")
        if usage["prompt_tokens"] != len(prompt["prompt_token_ids"]):
            _fail("usage_mismatch")
        if usage["completion_tokens"] != len(completion_ids):
            _fail("usage_mismatch")
        if len(completion_ids) > sampling["max_tokens"]:
            _fail("invalid_completion_length")
        if finish_reason == "length" and len(completion_ids) != sampling["max_tokens"]:
            _fail("length_termination_mismatch")
        logprobs = None
        if "logprobs" in obs_raw:
            logprobs = _parse_logprobs(
                obs_raw["logprobs"], prompt["prompt_token_ids"], completion_ids, work
            )
        observations.append(
            {
                "run_id": run_id,
                "run_role": run["role"],
                "request_id": request_id,
                "session_id": session_id,
                "prompt_id": prompt_id,
                "history_id": history_id,
                "repeat": repeat,
                "slot": slot,
                "sampling": sampling,
                "completion_ids": list(completion_ids),
                "finish_reason": finish_reason,
                "usage": usage,
                "logprobs": logprobs,
                "trace": None,
                "signature": None,
            }
        )
    return observations


def _parse_traces(raw_traces):
    if type(raw_traces) is not list or len(raw_traces) > MAX_OBSERVATIONS:
        _fail("invalid_traces")
    traces = []
    keys = set()
    for raw in raw_traces:
        trace = _keys(
            raw,
            (
                "run_id",
                "request_id",
                "session_id",
                "prompt_token_ids",
                "completion_token_ids",
                "finish_reason",
                "usage",
                "complete",
                "terminated",
                "steps",
            ),
        )
        run_id = _ident(trace["run_id"])
        request_id = _ident(trace["request_id"])
        session_id = _ident(trace["session_id"])
        triple = (run_id, request_id, session_id)
        if triple in keys:
            _fail("duplicate_trace_key")
        keys.add(triple)
        prompt_token_ids = list(
            _token_ids(trace["prompt_token_ids"], allow_empty=False, max_len=MAX_PROMPT_TOKENS)
        )
        completion_ids = list(_completion_ids(trace["completion_token_ids"]))
        finish_reason = _finish_reason(trace["finish_reason"])
        usage = _usage(trace["usage"])
        if not _bool(trace["complete"]):
            _fail("incomplete_completion")
        if not _bool(trace["terminated"]):
            _fail("unterminated_completion")
        steps = _parse_steps(trace["steps"], request_id)
        traces.append(
            {
                "run_id": run_id,
                "request_id": request_id,
                "session_id": session_id,
                "prompt_token_ids": prompt_token_ids,
                "completion_ids": completion_ids,
                "finish_reason": finish_reason,
                "usage": usage,
                "steps": steps,
            }
        )
    return traces


def _invalid_verdict(reason):
    return {
        "schema": VERDICT_SCHEMA,
        "status": "INVALID",
        "reasons": [reason],
        "missing_evidence": [],
        "diff_fields": [],
        "paired_observations": 0,
        "measured": {
            "baseline_max_batch_size": 0,
            "candidate_max_batch_size": 0,
            "baseline_concurrent_witness_steps": 0,
            "candidate_concurrent_witness_steps": 0,
            "spec_paths_verified": False,
        },
        "divergences": {
            "paired": _empty_bucket(),
            "baseline_repeats": _empty_bucket(),
            "candidate_repeats": _empty_bucket(),
        },
        "conditional_check": None,
        "limitations": list(LIMITATIONS),
    }


def _empty_bucket():
    return {
        "count": 0,
        "termination_mismatch_count": 0,
        "earliest_token_difference": None,
        "earlier_termination": None,
    }


def _compare_sequences(
    left,
    right,
    bucket,
    *,
    paired,
    prompt_ordinal,
    repeat,
):
    left_ids = left["completion_ids"]
    right_ids = right["completion_ids"]
    ids_differ = left_ids != right_ids
    finish_differs = left["finish_reason"] != right["finish_reason"]
    if ids_differ:
        bucket["count"] += 1
        common = min(len(left_ids), len(right_ids))
        token_index = None
        for index in range(common):
            if left_ids[index] != right_ids[index]:
                token_index = index
                break
        if token_index is not None:
            current = bucket["earliest_token_difference"]
            if current is None or token_index < current["zero_based_index"]:
                bucket["earliest_token_difference"] = {
                    "zero_based_index": token_index,
                    "prompt_ordinal": prompt_ordinal,
                    "repeat": repeat,
                }
        if len(left_ids) != len(right_ids):
            earlier_index = common
            current = bucket["earlier_termination"]
            if current is None or earlier_index < current["zero_based_index"]:
                if paired:
                    bucket["earlier_termination"] = {
                        "zero_based_index": earlier_index,
                        "shorter_side": "baseline" if len(left_ids) < len(right_ids) else "candidate",
                        "baseline_length": len(left_ids),
                        "candidate_length": len(right_ids),
                        "prompt_ordinal": prompt_ordinal,
                        "repeat": repeat,
                    }
                else:
                    bucket["earlier_termination"] = {
                        "zero_based_index": earlier_index,
                        "shorter_repeat": 0 if len(left_ids) < len(right_ids) else repeat,
                        "reference_length": len(left_ids),
                        "current_length": len(right_ids),
                        "prompt_ordinal": prompt_ordinal,
                        "repeat": repeat,
                    }
    if finish_differs:
        bucket["termination_mismatch_count"] += 1
    return ids_differ, finish_differs


def _verify(doc):
    _keys(doc, ("schema", "recipe", "runs", "observations", "traces"))
    if doc["schema"] != SCHEMA:
        _fail("schema_unsupported")
    recipe = _parse_recipe(doc["recipe"])
    runs = _parse_runs(doc["runs"])
    runs_by_id = {run["run_id"]: run for run in runs}
    run_by_role = {run["role"]: run for run in runs}
    work = [0]
    observations = _parse_observations(doc["observations"], runs_by_id, work)
    traces = _parse_traces(doc["traces"])

    obs_by_key = {
        (obs["run_id"], obs["request_id"], obs["session_id"]): obs for obs in observations
    }
    obs_by_request = {obs["request_id"]: obs for obs in observations}
    trace_by_key = {}
    for trace in traces:
        triple = (trace["run_id"], trace["request_id"], trace["session_id"])
        if triple not in obs_by_key:
            _fail("orphan_trace")
        trace_by_key[triple] = trace

    fails = set()
    inconclusive = set()
    diff_fields = set()

    for key, obs in obs_by_key.items():
        trace = trace_by_key.get(key)
        if trace is None:
            inconclusive.add("trace_missing")
            continue
        run = runs_by_id[obs["run_id"]]
        prompt = run["prompt_by_id"][obs["prompt_id"]]
        if trace["prompt_token_ids"] != prompt["prompt_token_ids"]:
            _fail("prompt_definition_mismatch")
        if trace["completion_ids"] != obs["completion_ids"]:
            _fail("completion_id_mismatch")
        if trace["finish_reason"] != obs["finish_reason"]:
            _fail("termination_agreement_mismatch")
        if trace["usage"] != obs["usage"]:
            _fail("usage_mismatch")
        obs["trace"] = trace

    # Recipe may only name effective keys that exist in at least one run.
    effective_union = set(run_by_role["baseline"]["backend"]["effective"]) | set(
        run_by_role["candidate"]["backend"]["effective"]
    )
    for key in recipe["intended_effective_keys"]:
        if key not in effective_union:
            _fail("intended_difference_invalid")

    baseline = run_by_role["baseline"]
    candidate = run_by_role["candidate"]

    # Identity and prompt metadata.
    for field in ("model_id", "weights_sha256"):
        if not _same_value(baseline["model"][field], candidate["model"][field]):
            fails.add("identity_mismatch")
            diff_fields.add(f"model.{field}")
    for field in ("tokenizer_id", "tokenizer_sha256"):
        if not _same_value(baseline["tokenizer"][field], candidate["tokenizer"][field]):
            fails.add("identity_mismatch")
            diff_fields.add(f"tokenizer.{field}")

    baseline_prompt_ids = [p["prompt_id"] for p in baseline["prompts"]]
    candidate_prompt_ids = [p["prompt_id"] for p in candidate["prompts"]]
    if set(baseline_prompt_ids) != set(candidate_prompt_ids):
        fails.add("prompt_identity_mismatch")
        diff_fields.add("prompts.prompt_id")
    for prompt_id in set(baseline_prompt_ids) & set(candidate_prompt_ids):
        left = baseline["prompt_by_id"][prompt_id]
        right = candidate["prompt_by_id"][prompt_id]
        if left["history_id"] != right["history_id"]:
            fails.add("prompt_identity_mismatch")
            diff_fields.add("prompts.history_id")
        if left["prompt_token_ids"] != right["prompt_token_ids"]:
            fails.add("prompt_identity_mismatch")
            diff_fields.add("prompts.prompt_token_ids")

    if baseline["repeats"] != candidate["repeats"]:
        fails.add("unintended_difference")
        diff_fields.add("repeats")

    # Effective backend config: actual difference set must equal declared set.
    actual_diffs = set()
    if baseline["backend"]["build_sha256"] != candidate["backend"]["build_sha256"]:
        actual_diffs.add("backend.build_sha256")
    left_eff = baseline["backend"]["effective"]
    right_eff = candidate["backend"]["effective"]
    for key in set(left_eff) | set(right_eff):
        if key not in left_eff or key not in right_eff or not _same_value(left_eff[key], right_eff[key]):
            actual_diffs.add(f"backend.effective.{key}")
    if baseline["stream_count"] != candidate["stream_count"]:
        actual_diffs.add("concurrency.stream_count")
    intended = recipe["intended_differences"]
    unexpected = actual_diffs - intended
    if unexpected:
        fails.add("unintended_difference")
        diff_fields.update(unexpected)
    unrealized = intended - actual_diffs
    if unrealized:
        fails.add("unrealized_intended_difference")
        diff_fields.update(unrealized)

    # Sampling controls.
    if observations:
        reference = observations[0]["sampling"]
        for key in NON_SEED_CONTROLS:
            if any(not _same_value(obs["sampling"][key], reference[key]) for obs in observations):
                fails.add("sampling_mismatch")
                diff_fields.add(f"sampling.{key}")
        max_tokens_by_prompt = {}
        for obs in observations:
            previous = max_tokens_by_prompt.setdefault(obs["prompt_id"], obs["sampling"]["max_tokens"])
            if previous != obs["sampling"]["max_tokens"]:
                fails.add("sampling_mismatch")
                diff_fields.add("sampling.max_tokens")
        if recipe["kind"] == "deterministic":
            if any(obs["sampling"]["temperature"] != 0.0 for obs in observations):
                fails.add("sampling_not_greedy")
            if any(not _same_value(obs["sampling"]["seed"], reference["seed"]) for obs in observations):
                fails.add("sampling_mismatch")
                diff_fields.add("sampling.seed")
        else:
            if any(obs["sampling"]["temperature"] <= 0.0 or obs["sampling"]["seed"] is None for obs in observations):
                fails.add("sampling_not_stochastic")
            seeds_by_repeat = {}
            for obs in observations:
                seeds_by_repeat.setdefault(obs["repeat"], set()).add(obs["sampling"]["seed"])
            for seeds in seeds_by_repeat.values():
                if len(seeds) > 1:
                    fails.add("sampling_mismatch")
                    diff_fields.add("sampling.seed")
            non_null_seeds = [next(iter(s)) for s in seeds_by_repeat.values() if len(s) == 1]
            if len(non_null_seeds) != len(set(non_null_seeds)):
                fails.add("sampling_schedule_mismatch")
                diff_fields.add("sampling.seed")
    run_obs = {
        "baseline": [o for o in observations if o["run_role"] == "baseline"],
        "candidate": [o for o in observations if o["run_role"] == "candidate"],
    }

    # Coverage grid: one observation per (role, prompt_id, repeat).
    grid = {}
    for role in ("baseline", "candidate"):
        run = run_by_role[role]
        S = run["stream_count"]
        R = run["repeats"]
        if S > 1 and len(run["prompts"]) != S:
            _fail("concurrent_prompt_count_mismatch")
        seen = {}
        slot_by_prompt = {}
        for obs in run_obs[role]:
            key = (role, obs["prompt_id"], obs["repeat"])
            if key in seen:
                _fail("duplicate_coverage")
            seen[key] = obs
            grid[key] = obs
            if S > 1:
                previous_slot = slot_by_prompt.setdefault(obs["prompt_id"], obs["slot"])
                if previous_slot != obs["slot"]:
                    inconclusive.add("unstable_slot_assignment")
        if S > 1:
            for repeat in range(R):
                slots = [
                    o["slot"] for o in run_obs[role] if o["repeat"] == repeat
                ]
                if len(slots) != len(set(slots)):
                    _fail("duplicate_slot")
        for repeat in range(R):
            for prompt in run["prompts"]:
                if (role, prompt["prompt_id"], repeat) not in seen:
                    inconclusive.add("incomplete_coverage")

    # Paired sampling must agree key-by-key.
    for prompt_id in set(baseline_prompt_ids) & set(candidate_prompt_ids):
        for repeat in range(min(baseline["repeats"], candidate["repeats"])):
            left = grid.get(("baseline", prompt_id, repeat))
            right = grid.get(("candidate", prompt_id, repeat))
            if left is None or right is None:
                continue
            for key in SAMPLING_KEYS:
                if not _same_value(left["sampling"][key], right["sampling"][key]):
                    fails.add("sampling_mismatch")
                    diff_fields.add(f"sampling.{key}")

    # Step grouping, membership, concurrency witnesses and path exercise.
    max_batch = {"baseline": 0, "candidate": 0}
    witness_steps = {"baseline": set(), "candidate": set()}
    spec_activity_repeats = {"baseline": set(), "candidate": set()}
    spec_any_path = {"baseline": False, "candidate": False}
    groups = {}
    all_traces_complete = True
    for obs in observations:
        trace = obs["trace"]
        if trace is None:
            all_traces_complete = False
            continue
        if not trace["steps"]:
            inconclusive.add("missing_step_evidence")
            all_traces_complete = False
            continue
        role = obs["run_role"]
        for step in trace["steps"]:
            groups.setdefault((obs["run_id"], step["step"]), []).append((obs, step))
            has_spec = any(p in SPEC_PATHS for p in step["paths"]) or step["drafts"] > 0
            if has_spec:
                spec_any_path[role] = True
            if (
                step["drafts"] > 0
                and "spec_draft" in step["paths"]
                and "spec_verify" in step["paths"]
            ):
                spec_activity_repeats[role].add(obs["repeat"])

    for (run_id, group_step), entries in groups.items():
        first_obs, first_step = entries[0]
        run = runs_by_id[run_id]
        role = run["role"]
        order = first_step["batch_order"]
        size = first_step["batch_size"]
        paths_sig = tuple(sorted(first_step["paths"]))
        for obs, step in entries:
            if step["batch_size"] != size or step["batch_order"] != order:
                _fail("batch_order_conflict")
            if tuple(sorted(step["paths"])) != paths_sig:
                _fail("batch_path_conflict")
        expected_ids = set(order)
        present_ids = {obs["request_id"] for obs, _ in entries}
        for member in expected_ids:
            member_obs = obs_by_request.get(member)
            if member_obs is None or member_obs["run_id"] != run_id:
                _fail("unknown_batch_member")
        if present_ids - expected_ids:
            _fail("batch_membership_mismatch")
        missing_ids = expected_ids - present_ids
        for member in missing_ids:
            member_obs = obs_by_request[member]
            if member_obs["trace"] is not None:
                inconclusive.add("missing_batch_member_step")
            else:
                inconclusive.add("trace_missing")
        complete = present_ids == expected_ids
        repeats = {obs["repeat"] for obs, _ in entries}
        if complete:
            repeats |= {obs_by_request[member]["repeat"] for member in expected_ids}
        if len(repeats) > 1:
            _fail("cross_repeat_batch")
        max_batch[role] = max(max_batch[role], size)
        if run["stream_count"] == 1:
            if size != 1 or order != [entries[0][0]["request_id"]]:
                fails.add("solo_batch_mismatch")
        if complete and run["stream_count"] > 1 and size == run["stream_count"]:
            repeat = next(iter(repeats))
            expected_repeat_ids = {
                obs["request_id"] for obs in run_obs[role] if obs["repeat"] == repeat
            }
            if set(order) == expected_repeat_ids and len(expected_repeat_ids) == size:
                witness_steps[role].add((repeat, group_step))

    for role in ("baseline", "candidate"):
        run = run_by_role[role]
        if run["stream_count"] > 1:
            for repeat in range(run["repeats"]):
                if not any(r == repeat for r, _ in witness_steps[role]):
                    inconclusive.add("missing_concurrent_batch_witness")
        spec_mode = run["backend"]["effective"]["spec_mode"]
        if spec_mode == "off":
            if spec_any_path[role]:
                fails.add("spec_path_mode_mismatch")
        else:
            for repeat in range(run["repeats"]):
                if repeat not in spec_activity_repeats[role]:
                    inconclusive.add("missing_spec_path_witness")

    spec_paths_verified = all_traces_complete and all(
        (
            not spec_any_path[role]
            if run_by_role[role]["backend"]["effective"]["spec_mode"] == "off"
            else all(
                repeat in spec_activity_repeats[role]
                for repeat in range(run_by_role[role]["repeats"])
            )
        )
        for role in ("baseline", "candidate")
    )

    # Canonical prompt ordinals are internal only; numbers may appear in report.
    prompt_ordinal = {}
    for index, prompt_id in enumerate(baseline_prompt_ids):
        prompt_ordinal.setdefault(prompt_id, index)
    for prompt_id in sorted(set(candidate_prompt_ids) - set(baseline_prompt_ids)):
        prompt_ordinal.setdefault(prompt_id, len(prompt_ordinal))

    for obs in observations:
        trace = obs["trace"]
        if trace is None or not trace["steps"]:
            continue
        signature = []
        valid = True
        for step in trace["steps"]:
            members = []
            for member in step["batch_order"]:
                member_obs = obs_by_request.get(member)
                if member_obs is None or member_obs["run_id"] != obs["run_id"]:
                    valid = False
                    break
                members.append(prompt_ordinal.get(member_obs["prompt_id"], -1))
            if not valid:
                break
            signature.append(
                (
                    step["batch_size"],
                    tuple(members),
                    step["row"],
                    tuple(sorted(step["paths"])),
                )
            )
        obs["signature"] = tuple(signature) if valid and signature else None

    divergences = {
        "paired": _empty_bucket(),
        "baseline_repeats": _empty_bucket(),
        "candidate_repeats": _empty_bucket(),
    }
    paired_observations = 0
    conditional_check = None

    if recipe["kind"] == "deterministic":
        for role in ("baseline", "candidate"):
            run = run_by_role[role]
            bucket = divergences[f"{role}_repeats"]
            for prompt in run["prompts"]:
                prompt_id = prompt["prompt_id"]
                reference = grid.get((role, prompt_id, 0))
                if reference is None or reference["trace"] is None:
                    continue
                for repeat in range(1, run["repeats"]):
                    current = grid.get((role, prompt_id, repeat))
                    if current is None or current["trace"] is None:
                        continue
                    ids_diff, finish_diff = _compare_sequences(
                        reference,
                        current,
                        bucket,
                        paired=False,
                        prompt_ordinal=prompt_ordinal[prompt_id],
                        repeat=repeat,
                    )
                    if ids_diff:
                        fails.add("repeat_divergence")
                    if finish_diff:
                        fails.add("repeat_termination_mismatch")
                    if (
                        reference["signature"] is not None
                        and current["signature"] is not None
                        and reference["signature"] != current["signature"]
                    ):
                        inconclusive.add("unstable_step_profile")

        for prompt_id in baseline_prompt_ids:
            if prompt_id not in candidate["prompt_by_id"]:
                continue
            for repeat in range(min(baseline["repeats"], candidate["repeats"])):
                left = grid.get(("baseline", prompt_id, repeat))
                right = grid.get(("candidate", prompt_id, repeat))
                if left is None or right is None or left["trace"] is None or right["trace"] is None:
                    continue
                paired_observations += 1
                ids_diff, finish_diff = _compare_sequences(
                    left,
                    right,
                    divergences["paired"],
                    paired=True,
                    prompt_ordinal=prompt_ordinal[prompt_id],
                    repeat=repeat,
                )
                if ids_diff:
                    fails.add("paired_divergence")
                if finish_diff:
                    fails.add("paired_termination_mismatch")

        if (
            baseline["stream_count"] == candidate["stream_count"]
            and _same_map(left_eff, right_eff)
        ):
            for prompt_id in set(baseline_prompt_ids) & set(candidate_prompt_ids):
                for repeat in range(min(baseline["repeats"], candidate["repeats"])):
                    left = grid.get(("baseline", prompt_id, repeat))
                    right = grid.get(("candidate", prompt_id, repeat))
                    if (
                        left is not None
                        and right is not None
                        and left["signature"] is not None
                        and right["signature"] is not None
                        and left["signature"] != right["signature"]
                    ):
                        inconclusive.add("batch_profile_mismatch")
    else:
        if any(obs["logprobs"] is None for obs in observations):
            inconclusive.add("missing_complete_logprobs")
        paired_records = 0
        aligned_positions = 0
        mismatched_positions = 0
        unaligned_pairs = 0
        first_mismatch = None
        max_probability_difference = None
        for prompt_id in baseline_prompt_ids:
            if prompt_id not in candidate["prompt_by_id"]:
                continue
            for repeat in range(min(baseline["repeats"], candidate["repeats"])):
                left = grid.get(("baseline", prompt_id, repeat))
                right = grid.get(("candidate", prompt_id, repeat))
                if left is None or right is None:
                    continue
                paired_observations += 1
                if (
                    left["trace"] is None
                    or right["trace"] is None
                    or left["logprobs"] is None
                    or right["logprobs"] is None
                ):
                    continue
                left_lp = left["logprobs"]
                right_lp = right["logprobs"]
                if left_lp["vocab_size"] != right_lp["vocab_size"]:
                    _fail("logprob_support_mismatch")
                paired_records += 1
                left_positions = left_lp["positions"]
                right_positions = right_lp["positions"]
                common = min(len(left_positions), len(right_positions))
                pair_unaligned = False
                for index in range(common):
                    left_position = left_positions[index]
                    right_position = right_positions[index]
                    if left_position["prefix_token_ids"] != right_position["prefix_token_ids"]:
                        pair_unaligned = True
                        break
                    local_max = 0.0
                    for left_lp_value, right_lp_value in zip(
                        left_position["logprobs"], right_position["logprobs"]
                    ):
                        difference = abs(math.exp(left_lp_value) - math.exp(right_lp_value))
                        if difference > local_max:
                            local_max = difference
                    aligned_positions += 1
                    if max_probability_difference is None or local_max > max_probability_difference:
                        max_probability_difference = local_max
                    if local_max > PROBABILITY_TOLERANCE:
                        mismatched_positions += 1
                        if first_mismatch is None or index < first_mismatch:
                            first_mismatch = index
                if pair_unaligned or len(left_positions) != len(right_positions):
                    unaligned_pairs += 1
        if unaligned_pairs:
            inconclusive.add("unaligned_conditionals")
        if mismatched_positions:
            fails.add("conditional_probability_mismatch")
        conditional_check = {
            "paired_records": paired_records,
            "aligned_positions": aligned_positions,
            "mismatched_positions": mismatched_positions,
            "first_mismatch_zero_based_index": first_mismatch,
            "unaligned_pairs": unaligned_pairs,
            "max_abs_probability_difference": max_probability_difference,
            "tolerance": PROBABILITY_TOLERANCE,
            "note": (
                "complete recorded conditional probabilities under identical prefixes only; "
                "no finite-sample distribution claim"
            ),
        }

    if baseline["repeats"] < recipe["min_repeats"] or candidate["repeats"] < recipe["min_repeats"]:
        inconclusive.add("insufficient_repeats")

    status = "PASS"
    if fails:
        status = "FAIL"
    elif inconclusive:
        status = "INCONCLUSIVE"
    reasons = sorted(fails) if fails else sorted(inconclusive)

    return {
        "schema": VERDICT_SCHEMA,
        "status": status,
        "reasons": reasons,
        "missing_evidence": sorted(inconclusive),
        "diff_fields": sorted(diff_fields),
        "paired_observations": paired_observations,
        "measured": {
            "baseline_max_batch_size": max_batch["baseline"],
            "candidate_max_batch_size": max_batch["candidate"],
            "baseline_concurrent_witness_steps": len(witness_steps["baseline"]),
            "candidate_concurrent_witness_steps": len(witness_steps["candidate"]),
            "spec_paths_verified": spec_paths_verified,
        },
        "divergences": divergences,
        "conditional_check": conditional_check,
        "limitations": list(LIMITATIONS),
    }


def verify_evidence(doc):
    try:
        return _verify(doc)
    except InvalidEvidence as exc:
        return _invalid_verdict(exc.reason)


def _reject_constant(token):
    _fail("non_finite_number")


def _reject_duplicate_keys(pairs):
    out = {}
    for key, value in pairs:
        if key in out:
            _fail("duplicate_json_key")
        out[key] = value
    return out


def load_evidence(path):
    try:
        with open(path, "rb") as handle:
            raw = handle.read(MAX_EVIDENCE_BYTES + 1)
    except OSError:
        _fail("input_read_error")
    if len(raw) > MAX_EVIDENCE_BYTES:
        _fail("input_too_large")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        _fail("invalid_utf8")
    try:
        return json.loads(
            text,
            parse_constant=_reject_constant,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except InvalidEvidence:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError):
        _fail("invalid_json")


def verify_file(path):
    try:
        doc = load_evidence(path)
    except InvalidEvidence as exc:
        return _invalid_verdict(exc.reason)
    return verify_evidence(doc)


EXIT_CODES = {"PASS": 0, "FAIL": 1, "INVALID": 2, "INCONCLUSIVE": 3}


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        verdict = _invalid_verdict("usage")
    else:
        try:
            verdict = verify_file(args[0])
        except Exception:
            verdict = _invalid_verdict("internal_error")
    try:
        print(json.dumps(verdict, allow_nan=False, sort_keys=True, separators=(",", ":")))
    except (TypeError, ValueError):
        verdict = _invalid_verdict("internal_error")
        print(json.dumps(verdict, allow_nan=False, sort_keys=True, separators=(",", ":")))
    return EXIT_CODES[verdict["status"]]


if __name__ == "__main__":
    raise SystemExit(main())
