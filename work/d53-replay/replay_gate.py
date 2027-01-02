#!/usr/bin/env python3
"""Strict offline replay-evidence comparator for HaloMesh.

Validates a versioned evidence bundle, joins response observations to trace
records only by unique (run, request, session) identity, enforces measured
batch/path witnesses and stable recipes, compares paired repeats, and emits a
sanitized verdict. It is a bounded JSON diagnostic for small synthetic cases:
it performs no HTTP, no cluster access, no statistical distribution tests and
does not provide a streaming path for full-scale long-context traces.
"""

from __future__ import annotations

from array import array
from decimal import Decimal, InvalidOperation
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
MAX_TOKENS = 1_000_000
MAX_PROMPT_TOKENS = 1_000_000
MAX_TOKEN_ID = (1 << 32) - 1
MAX_VOCAB = 2_000_000
MAX_STEPS = 200_000
MAX_LOGPROB_WORK = 8_000_000
PROBABILITY_TOLERANCE = 1e-6
TOTAL_VARIATION_TOLERANCE = 1e-6
LOGPROB_SUM_TOLERANCE = 1e-6
EFFECTIVE_KEY_RE = re.compile(r"^[a-z][a-z0-9_]{0,63}$")
LIMITATIONS = [
    "offline bounded JSON diagnostic only; it does not call a gateway or backend",
    "small synthetic cases only: histories are stored per record and not deduplicated in the JSON document; the whole document must fit in 64 MiB and logprob work is capped at 8,000,000 token/vector entries in memory; 409,600-token histories at vocabulary 129,280 exceed those caps even for one output token per record across 32 records and require a separate streaming design that is not implemented",
    "sampled diagnostic compares recorded complete conditional probabilities under identical prompt identity and validated prefix offsets with both per-entry 1e-6 and total-variation 1e-6 bounds; token identity agreement is unassessed and finite samples do not prove a full sampling distribution",
    "recorded logprob vectors are treated as the complete full-vocabulary conditional distribution after temperature and penalties and before top_k/top_p/min_p truncation; greedy emitted tokens must be an argmax and sampled emitted tokens must lie in the effective support defined by intersecting top_k, top_p (smallest descending prefix reaching top_p) and min_p (p >= min_p * max_p) filters, with truncation ties ordered by lower token id",
    "termination agreement compares paired finish_reason and completion length separately from conditional agreement; the external expected recipe pins requested output length, termination reason, stream counts, sampling controls and effective backend settings independently of observations",
    "measured decode/verify steps are limited to supplied trace steps whose committed spans partition the complete response",
    "solo equivalence is established only when measured.solo_verified is true; same-shape (2,2) evidence does not establish solo equivalence",
]


class InvalidEvidence(Exception):
    def __init__(self, reason: str):
        super().__init__(reason)
        self.reason = reason


def _fail(reason: str):
    raise InvalidEvidence(reason)


def _keys(obj, required, optional=()):
    if not isinstance(obj, dict):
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
    if type(value) is float:
        if not math.isfinite(value):
            _fail("non_finite_number")
        return value
    try:
        number = float(value)
    except (OverflowError, ValueError):
        _fail("number_unrepresentable")
    if not math.isfinite(number):
        _fail("non_finite_number")
    if abs(value) > (1 << 53) and int(number) != value:
        _fail("number_unrepresentable")
    return number


def _parse_json_float(text):
    try:
        decimal = Decimal(text)
    except InvalidOperation:
        _fail("invalid_json")
    if not decimal.is_finite():
        _fail("non_finite_number")
    try:
        number = float(decimal)
    except (OverflowError, ValueError):
        _fail("number_unrepresentable")
    if not math.isfinite(number):
        _fail("non_finite_number")
    if decimal != 0 and number == 0.0:
        _fail("number_unrepresentable")
    if abs(decimal) >= Decimal(1 << 53) and Decimal.from_float(number) != decimal:
        _fail("number_unrepresentable")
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
    tokenizer = _keys(raw, ("tokenizer_id", "tokenizer_sha256", "vocab_size"))
    return {
        "tokenizer_id": _ident(tokenizer["tokenizer_id"]),
        "tokenizer_sha256": _digest(tokenizer["tokenizer_sha256"]),
        "vocab_size": _int(tokenizer["vocab_size"], 1, MAX_VOCAB, "invalid_tokenizer_vocab"),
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


def _parse_prompts(raw, vocab_size=None):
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
        token_ids = list(
            _token_ids(prompt["prompt_token_ids"], allow_empty=False, max_len=MAX_PROMPT_TOKENS)
        )
        if vocab_size is not None and any(token >= vocab_size for token in token_ids):
            _fail("token_out_of_vocab")
        prompts.append(
            {
                "prompt_id": prompt_id,
                "history_id": _ident(prompt["history_id"]),
                "prompt_token_ids": token_ids,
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
        model = _parse_model(run["model"])
        tokenizer = _parse_tokenizer(run["tokenizer"])
        backend = _parse_backend(run["backend"])
        prompts = _parse_prompts(run["prompts"], tokenizer["vocab_size"])
        runs.append(
            {
                "run_id": run_id,
                "role": role,
                "stream_count": stream_count,
                "repeats": repeats,
                "model": model,
                "tokenizer": tokenizer,
                "backend": backend,
                "prompts": prompts,
                "prompt_by_id": {p["prompt_id"]: p for p in prompts},
            }
        )
    return runs


def _parse_expected(raw):
    expected = _keys(
        raw,
        (
            "kind",
            "intended_differences",
            "min_repeats",
            "repeats",
            "vocab_size",
            "prompts",
            "request_policy",
            "stream_counts",
            "sampling_controls",
            "effective",
        ),
    )
    recipe = _parse_recipe(
        {
            "kind": expected["kind"],
            "intended_differences": expected["intended_differences"],
            "min_repeats": expected["min_repeats"],
        }
    )
    repeats = _int(expected["repeats"], 1, MAX_REPEATS, "invalid_expected")
    vocab_size = _int(expected["vocab_size"], 1, MAX_VOCAB, "invalid_expected")
    prompts = _parse_prompts(expected["prompts"], vocab_size)
    prompt_ids = [prompt["prompt_id"] for prompt in prompts]
    controls = _parse_sampling_controls(expected["sampling_controls"])
    stream_raw = _keys(expected["stream_counts"], ("baseline", "candidate"))
    stream_counts = {
        role: _int(stream_raw[role], 1, MAX_STREAMS, "invalid_expected")
        for role in ("baseline", "candidate")
    }
    effective_raw = _keys(expected["effective"], ("baseline", "candidate"))
    effective = {
        role: _parse_effective(effective_raw[role]) for role in ("baseline", "candidate")
    }
    policy_raw = expected["request_policy"]
    if type(policy_raw) is not dict or any(type(key) is not str for key in policy_raw):
        _fail("invalid_expected")
    if set(policy_raw) != set(prompt_ids):
        _fail("invalid_expected")
    request_policy = {}
    for prompt_id in prompt_ids:
        policy = _keys(policy_raw[prompt_id], ("max_tokens", "output_length", "finish_reason"))
        max_tokens = _int(policy["max_tokens"], 1, MAX_TOKENS, "invalid_expected")
        output_length = _int(policy["output_length"], 1, MAX_TOKENS, "invalid_expected")
        finish_reason = _finish_reason(policy["finish_reason"])
        if output_length > max_tokens:
            _fail("invalid_expected")
        if finish_reason == "length" and output_length != max_tokens:
            _fail("invalid_expected")
        request_policy[prompt_id] = {
            "max_tokens": max_tokens,
            "output_length": output_length,
            "finish_reason": finish_reason,
        }
    return {
        **recipe,
        "repeats": repeats,
        "vocab_size": vocab_size,
        "prompts": prompts,
        "prompt_by_id": {p["prompt_id"]: p for p in prompts},
        "request_policy": request_policy,
        "stream_counts": stream_counts,
        "sampling_controls": controls,
        "effective": effective,
    }


def _sampling_controls_from(sampling):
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
    stop = sampling["stop"]
    if type(stop) is not list or len(stop) > 64:
        _fail("sampling_invalid")
    for item in stop:
        if type(item) is not str or len(item) > 256:
            _fail("sampling_invalid")
    presence = _number(sampling["presence_penalty"])
    frequency = _number(sampling["frequency_penalty"])
    if not (-2.0 <= presence <= 2.0) or not (-2.0 <= frequency <= 2.0):
        _fail("sampling_invalid")
    return {
        "temperature": temperature,
        "top_p": top_p,
        "top_k": top_k,
        "min_p": min_p,
        "stop": list(stop),
        "presence_penalty": presence,
        "frequency_penalty": frequency,
    }


def _parse_sampling_controls(raw):
    return _sampling_controls_from(_keys(raw, NON_SEED_CONTROLS))


def _parse_sampling(raw):
    sampling = _keys(raw, SAMPLING_KEYS)
    controls = _sampling_controls_from(sampling)
    seed = sampling["seed"]
    if seed is not None:
        seed = _int(seed, 0, (1 << 64) - 1, "sampling_invalid")
    max_tokens = _int(sampling["max_tokens"], 1, MAX_TOKENS, "sampling_invalid")
    return {**controls, "seed": seed, "max_tokens": max_tokens}


def _validate_selection(logprobs, emitted, sampling):
    if sampling["temperature"] == 0.0:
        if logprobs[emitted] != max(logprobs):
            _fail("greedy_selection_mismatch")
        return
    top_k = sampling["top_k"]
    top_p = sampling["top_p"]
    min_p = sampling["min_p"]
    if top_k == 0 and top_p >= 1.0 and min_p == 0.0:
        return
    max_logprob = max(logprobs)
    order = None
    if top_k > 0 or top_p < 1.0:
        order = sorted(range(len(logprobs)), key=lambda index: (-logprobs[index], index))
    if top_k > 0 and emitted not in order[:top_k]:
        _fail("sampled_selection_outside_support")
    if top_p < 1.0:
        cumulative = 0.0
        prefix = set()
        for index in order:
            prefix.add(index)
            cumulative += math.exp(logprobs[index])
            if cumulative >= top_p:
                break
        if emitted not in prefix:
            _fail("sampled_selection_outside_support")
    if min_p > 0.0 and logprobs[emitted] < max_logprob + math.log(min_p):
        _fail("sampled_selection_outside_support")


def _parse_logprobs(raw, prompt_tokens, completion_ids, vocab_size, work, sampling):
    logprobs = _keys(raw, ("complete", "vocab_size", "history_token_ids", "positions"))
    complete = _bool(logprobs["complete"])
    if not complete:
        _fail("incomplete_logprobs")
    lp_vocab = _int(logprobs["vocab_size"], 1, MAX_VOCAB, "invalid_logprob_support")
    if lp_vocab != vocab_size:
        _fail("invalid_logprob_support")
    expected_history = list(prompt_tokens) + list(completion_ids)
    history = _token_ids(
        logprobs["history_token_ids"],
        allow_empty=False,
        max_len=MAX_PROMPT_TOKENS + MAX_TOKENS,
    )
    work[0] += len(expected_history)
    if work[0] > MAX_LOGPROB_WORK:
        _fail("evidence_too_large")
    if len(history) != len(expected_history) or history != expected_history:
        _fail("invalid_logprob_prefix")
    positions_raw = logprobs["positions"]
    if type(positions_raw) is not list or len(positions_raw) != len(completion_ids):
        _fail("incomplete_logprobs")
    base_offset = len(prompt_tokens)
    values = array("d")
    for completion_index, item in enumerate(positions_raw):
        position = _keys(item, ("prefix_offset", "logprobs"))
        offset = _int(
            position["prefix_offset"],
            0,
            len(expected_history),
            "invalid_logprob_offset",
        )
        if offset != base_offset + completion_index:
            _fail("invalid_logprob_offset")
        vector = position["logprobs"]
        if type(vector) is not list or len(vector) != lp_vocab:
            _fail("invalid_logprob_support")
        work[0] += lp_vocab
        if work[0] > MAX_LOGPROB_WORK:
            _fail("evidence_too_large")
        logprob_values = []
        for value in vector:
            lp = _number(value)
            if lp > 0.0:
                _fail("invalid_logprob_value")
            logprob_values.append(lp)
        probability_sum = math.fsum(math.exp(lp) for lp in logprob_values)
        if abs(probability_sum - 1.0) > LOGPROB_SUM_TOLERANCE:
            _fail("invalid_logprob_distribution")
        _validate_selection(logprob_values, completion_ids[completion_index], sampling)
        values.extend(logprob_values)
    return {
        "vocab_size": lp_vocab,
        "count": len(completion_ids),
        "prompt_len": base_offset,
        "values": values,
    }


def _parse_steps(raw_steps, request_id, completion_len):
    if type(raw_steps) is not list or len(raw_steps) > MAX_STEPS:
        _fail("invalid_steps")
    steps = []
    previous_step = None
    for raw in raw_steps:
        step = _keys(
            raw,
            (
                "step",
                "batch_size",
                "batch_order",
                "row",
                "paths",
                "drafts",
                "accepted",
                "rejected",
                "committed_start",
                "committed_end",
            ),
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
        committed_start = _int(
            step["committed_start"], 0, completion_len, "committed_span_mismatch"
        )
        committed_end = _int(
            step["committed_end"], 0, completion_len, "committed_span_mismatch"
        )
        if committed_start >= committed_end:
            _fail("committed_span_mismatch")
        if committed_end - committed_start != 1 + accepted:
            _fail("committed_span_mismatch")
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
                "committed_start": committed_start,
                "committed_end": committed_end,
            }
        )
    if steps:
        expected_start = 0
        for step in steps:
            if step["committed_start"] != expected_start:
                _fail("committed_span_mismatch")
            expected_start = step["committed_end"]
        if expected_start != completion_len:
            _fail("committed_span_mismatch")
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
        vocab_size = run["tokenizer"]["vocab_size"]
        if any(token >= vocab_size for token in completion_ids):
            _fail("token_out_of_vocab")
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
                obs_raw["logprobs"],
                prompt["prompt_token_ids"],
                completion_ids,
                vocab_size,
                work,
                sampling,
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


def _parse_traces(raw_traces, runs_by_id):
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
        run = runs_by_id.get(run_id)
        if run is None:
            _fail("orphan_trace")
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
        vocab_size = run["tokenizer"]["vocab_size"]
        if any(token >= vocab_size for token in prompt_token_ids) or any(
            token >= vocab_size for token in completion_ids
        ):
            _fail("token_out_of_vocab")
        finish_reason = _finish_reason(trace["finish_reason"])
        usage = _usage(trace["usage"])
        if not _bool(trace["complete"]):
            _fail("incomplete_completion")
        if not _bool(trace["terminated"]):
            _fail("unterminated_completion")
        steps = _parse_steps(trace["steps"], request_id, len(completion_ids))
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


def _unassessed_completion_check():
    return {
        "assessed": False,
        "status": "unassessed",
        "paired_records": None,
        "mismatch_count": None,
        "note": "paired completion token identity is not required in sampled diagnostic mode",
    }


def _unassessed_termination_check():
    return {
        "assessed": False,
        "status": "unassessed",
        "paired_records": None,
        "finish_reason_mismatch_count": None,
        "length_mismatch_count": None,
        "mismatch_count": None,
        "first_mismatch": None,
    }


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
            "baseline_concurrent_spec_witness_steps": 0,
            "candidate_concurrent_spec_witness_steps": 0,
            "spec_paths_verified": False,
            "solo_verified": False,
        },
        "spec_coverage": {"baseline": [], "candidate": []},
        "divergences": {
            "paired": _unassessed_bucket(),
            "baseline_repeats": _unassessed_bucket(),
            "candidate_repeats": _unassessed_bucket(),
        },
        "conditional_check": None,
        "completion_check": _unassessed_completion_check(),
        "termination_check": _unassessed_termination_check(),
        "limitations": list(LIMITATIONS),
    }


def _empty_bucket():
    return {
        "assessed": True,
        "count": 0,
        "termination_mismatch_count": 0,
        "earliest_token_difference": None,
        "earlier_termination": None,
    }


def _unassessed_bucket():
    return {
        "assessed": False,
        "count": None,
        "termination_mismatch_count": None,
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
    reference_repeat=0,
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
                        "shorter_repeat": (
                            reference_repeat if len(left_ids) < len(right_ids) else repeat
                        ),
                        "reference_length": len(left_ids),
                        "current_length": len(right_ids),
                        "prompt_ordinal": prompt_ordinal,
                        "repeat": repeat,
                    }
    if finish_differs:
        bucket["termination_mismatch_count"] += 1
    return ids_differ, finish_differs


def _spec_active(step):
    return (
        step["drafts"] > 0
        and "spec_draft" in step["paths"]
        and "spec_verify" in step["paths"]
    )


def _active_shape_settings(effective):
    active = {
        "spec_mode": effective["spec_mode"],
        "mixed_batch": effective["mixed_batch"],
        "scheduler": effective["scheduler"],
    }
    if effective["spec_mode"] == "on":
        active["spec_max_drafts"] = effective["spec_max_drafts"]
        active["suffix_max_k"] = effective["suffix_max_k"]
        active["batch_spec_adaptive"] = effective["batch_spec_adaptive"]
    return active


def _active_shape_same(left, right):
    left_active = _active_shape_settings(left)
    right_active = _active_shape_settings(right)
    if set(left_active) != set(right_active):
        return False
    return all(_same_value(left_active[key], right_active[key]) for key in left_active)


def _compressed_batch_profile(signature):
    profile = []
    for item in signature:
        shape = item[:3]
        if not profile or profile[-1] != shape:
            profile.append(shape)
    return tuple(profile)


def _verify(doc, expected):
    _keys(doc, ("schema", "recipe", "runs", "observations", "traces"))
    if doc["schema"] != SCHEMA:
        _fail("schema_unsupported")
    expected_recipe = _parse_expected(expected)
    recipe = _parse_recipe(doc["recipe"])
    runs = _parse_runs(doc["runs"])
    runs_by_id = {run["run_id"]: run for run in runs}
    run_by_role = {run["role"]: run for run in runs}
    work = [0]
    observations = _parse_observations(doc["observations"], runs_by_id, work)
    traces = _parse_traces(doc["traces"], runs_by_id)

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

    # External expected recipe, exact repeat count, vocabulary bound and inventory.
    if recipe["kind"] != expected_recipe["kind"]:
        fails.add("recipe_mismatch")
        diff_fields.add("recipe.kind")
    if recipe["intended_differences"] != expected_recipe["intended_differences"]:
        fails.add("recipe_mismatch")
        diff_fields.add("recipe.intended_differences")
    if recipe["min_repeats"] != expected_recipe["min_repeats"]:
        fails.add("recipe_mismatch")
        diff_fields.add("recipe.min_repeats")
    expected_ids = [p["prompt_id"] for p in expected_recipe["prompts"]]
    for role in ("baseline", "candidate"):
        run = run_by_role[role]
        if run["tokenizer"]["vocab_size"] != expected_recipe["vocab_size"]:
            fails.add("tokenizer_vocab_mismatch")
            diff_fields.add("tokenizer.vocab_size")
        if run["repeats"] != expected_recipe["repeats"]:
            fails.add("repeat_count_mismatch")
            diff_fields.add("repeats")
        if run["stream_count"] != expected_recipe["stream_counts"][role]:
            fails.add("stream_count_mismatch")
            diff_fields.add("stream_count")
        expected_effective = expected_recipe["effective"][role]
        run_effective = run["backend"]["effective"]
        for key in set(expected_effective) | set(run_effective):
            if (
                key not in expected_effective
                or key not in run_effective
                or not _same_value(expected_effective[key], run_effective[key])
            ):
                fails.add("effective_recipe_mismatch")
                diff_fields.add(f"backend.effective.{key}")
        run_ids = [p["prompt_id"] for p in run["prompts"]]
        if run_ids != expected_ids:
            fails.add("prompt_inventory_mismatch")
            diff_fields.add("prompts.prompt_id")
        for prompt_id in set(run_ids) & set(expected_ids):
            left = run["prompt_by_id"][prompt_id]
            right = expected_recipe["prompt_by_id"][prompt_id]
            if left["history_id"] != right["history_id"]:
                fails.add("prompt_inventory_mismatch")
                diff_fields.add("prompts.history_id")
            if left["prompt_token_ids"] != right["prompt_token_ids"]:
                fails.add("prompt_inventory_mismatch")
                diff_fields.add("prompts.prompt_token_ids")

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
        if run["backend"]["effective"]["spec_mode"] == "on":
            max_drafts = run["backend"]["effective"]["spec_max_drafts"]
            for step in trace["steps"]:
                if step["drafts"] > max_drafts:
                    _fail("spec_draft_limit_exceeded")
        obs["trace"] = trace

    # Recipe may only name effective keys that exist in at least one run.
    effective_union = set(run_by_role["baseline"]["backend"]["effective"]) | set(
        run_by_role["candidate"]["backend"]["effective"]
    )
    for key in recipe["intended_effective_keys"] | expected_recipe["intended_effective_keys"]:
        if key not in effective_union:
            _fail("intended_difference_invalid")

    baseline = run_by_role["baseline"]
    candidate = run_by_role["candidate"]

    # Identity and prompt metadata.
    for field in ("model_id", "weights_sha256"):
        if not _same_value(baseline["model"][field], candidate["model"][field]):
            fails.add("identity_mismatch")
            diff_fields.add(f"model.{field}")
    for field in ("tokenizer_id", "tokenizer_sha256", "vocab_size"):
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

    # Sampling controls and pinned request policy.
    if observations:
        expected_controls = expected_recipe["sampling_controls"]
        for obs in observations:
            for key in NON_SEED_CONTROLS:
                if not _same_value(obs["sampling"][key], expected_controls[key]):
                    fails.add("sampling_mismatch")
                    diff_fields.add(f"sampling.{key}")
            expected_policy = expected_recipe["request_policy"].get(obs["prompt_id"])
            if expected_policy is not None:
                if obs["sampling"]["max_tokens"] != expected_policy["max_tokens"]:
                    fails.add("max_tokens_mismatch")
                    diff_fields.add("sampling.max_tokens")
                if len(obs["completion_ids"]) != expected_policy["output_length"]:
                    fails.add("completion_length_mismatch")
                    diff_fields.add("completion_length")
                if obs["finish_reason"] != expected_policy["finish_reason"]:
                    fails.add("termination_policy_mismatch")
                    diff_fields.add("finish_reason")
        reference = observations[0]["sampling"]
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

    # Canonical prompt ordinals are internal only; numbers may appear in report.
    prompt_ordinal = {}
    for index, prompt_id in enumerate(baseline_prompt_ids):
        prompt_ordinal.setdefault(prompt_id, index)
    for prompt_id in sorted(set(candidate_prompt_ids) - set(baseline_prompt_ids)):
        prompt_ordinal.setdefault(prompt_id, len(prompt_ordinal))

    # Step grouping, membership, concurrency witnesses and path exercise.
    max_batch = {"baseline": 0, "candidate": 0}
    witness_steps = {"baseline": set(), "candidate": set()}
    spec_witness_steps = {"baseline": set(), "candidate": set()}
    spec_obs_covered = {"baseline": set(), "candidate": set()}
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
            if _spec_active(step):
                spec_obs_covered[role].add((obs["prompt_id"], obs["repeat"]))

    for (run_id, group_step), entries in groups.items():
        first_obs, first_step = entries[0]
        run = runs_by_id[run_id]
        role = run["role"]
        order = first_step["batch_order"]
        size = first_step["batch_size"]
        exec_paths = tuple(sorted(p for p in first_step["paths"] if p != "spec_rollback"))
        exec_drafts = first_step["drafts"]
        for obs, step in entries:
            if step["batch_size"] != size or step["batch_order"] != order:
                _fail("batch_order_conflict")
            if tuple(sorted(p for p in step["paths"] if p != "spec_rollback")) != exec_paths:
                _fail("batch_path_conflict")
            if step["drafts"] != exec_drafts:
                _fail("batch_draft_conflict")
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
                all_traces_complete = False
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
                if all(_spec_active(step) for obs, step in entries):
                    spec_witness_steps[role].add((repeat, group_step))

    # Solo request lifetimes must not overlap when stream_count is one.
    solo_clean = {
        role: run_by_role[role]["stream_count"] == 1 for role in ("baseline", "candidate")
    }
    solo_intervals = {"baseline": [], "candidate": []}
    for obs in observations:
        role = obs["run_role"]
        if not solo_clean[role]:
            continue
        trace = obs["trace"]
        if trace is None or not trace["steps"]:
            solo_clean[role] = False
            continue
        for step in trace["steps"]:
            if (
                step["batch_size"] != 1
                or step["batch_order"] != [obs["request_id"]]
                or step["row"] != 0
            ):
                solo_clean[role] = False
        indices = [step["step"] for step in trace["steps"]]
        solo_intervals[role].append(
            (min(indices), max(indices), obs["prompt_id"], obs["repeat"], obs["request_id"])
        )
    for role in ("baseline", "candidate"):
        if run_by_role[role]["stream_count"] != 1:
            solo_clean[role] = False
            continue
        intervals = sorted(solo_intervals[role], key=lambda item: (item[0], item[1]))
        max_end = None
        for interval in intervals:
            if max_end is not None and interval[0] <= max_end:
                fails.add("solo_request_overlap")
                solo_clean[role] = False
            max_end = interval[1] if max_end is None else max(max_end, interval[1])
    solo_verified = solo_clean["baseline"] and solo_clean["candidate"]

    # Requests sharing a concurrent slot across repeats must not overlap in step time.
    slot_intervals = {"baseline": {}, "candidate": {}}
    for obs in observations:
        run = runs_by_id[obs["run_id"]]
        if run["stream_count"] <= 1:
            continue
        trace = obs["trace"]
        if trace is None or not trace["steps"]:
            continue
        indices = [step["step"] for step in trace["steps"]]
        slot_intervals[obs["run_role"]].setdefault(obs["slot"], []).append(
            (min(indices), max(indices))
        )
    for role in ("baseline", "candidate"):
        for intervals in slot_intervals[role].values():
            intervals.sort()
            max_end = None
            for start, end in intervals:
                if max_end is not None and start <= max_end:
                    fails.add("slot_request_overlap")
                    break
                max_end = end if max_end is None else max(max_end, end)

    spec_coverage = {"baseline": [], "candidate": []}
    for role in ("baseline", "candidate"):
        run = run_by_role[role]
        for prompt in run["prompts"]:
            prompt_id = prompt["prompt_id"]
            covered = []
            missing = []
            for repeat in range(run["repeats"]):
                if (prompt_id, repeat) in spec_obs_covered[role]:
                    covered.append(repeat)
                else:
                    missing.append(repeat)
            spec_coverage[role].append(
                {
                    "prompt_ordinal": prompt_ordinal.get(prompt_id, -1),
                    "repeats_with_spec": covered,
                    "missing_repeats": missing,
                }
            )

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
            for prompt in run["prompts"]:
                for repeat in range(run["repeats"]):
                    if (prompt["prompt_id"], repeat) not in spec_obs_covered[role]:
                        inconclusive.add("missing_spec_path_witness")
            if run["stream_count"] > 1:
                for repeat in range(run["repeats"]):
                    if not any(r == repeat for r, _ in spec_witness_steps[role]):
                        inconclusive.add("missing_concurrent_spec_witness")

    def _role_spec_verified(role):
        run = run_by_role[role]
        if run["backend"]["effective"]["spec_mode"] == "off":
            return not spec_any_path[role]
        for prompt in run["prompts"]:
            for repeat in range(run["repeats"]):
                if (prompt["prompt_id"], repeat) not in spec_obs_covered[role]:
                    return False
        if run["stream_count"] > 1:
            for repeat in range(run["repeats"]):
                if not any(r == repeat for r, _ in spec_witness_steps[role]):
                    return False
        return True

    spec_paths_verified = all_traces_complete and all(
        _role_spec_verified(role) for role in ("baseline", "candidate")
    )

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
                    step["drafts"],
                    step["committed_start"],
                    step["committed_end"],
                )
            )
        obs["signature"] = tuple(signature) if valid and signature else None

    # Repeat stability uses full measured step profiles, independent of comparison kind.
    for role in ("baseline", "candidate"):
        run = run_by_role[role]
        for prompt in run["prompts"]:
            prompt_id = prompt["prompt_id"]
            signatures = []
            for repeat in range(run["repeats"]):
                obs = grid.get((role, prompt_id, repeat))
                if obs is not None and obs["signature"] is not None:
                    signatures.append(obs["signature"])
            if len(signatures) >= 2 and any(
                signature != signatures[0] for signature in signatures[1:]
            ):
                inconclusive.add("unstable_step_profile")

    # Cross-run batch membership/order/row are checked independently of backend
    # settings; full step profiles additionally require matching active shape settings.
    if baseline["stream_count"] == candidate["stream_count"]:
        shape_same = _active_shape_same(left_eff, right_eff)
        for prompt_id in set(baseline_prompt_ids) & set(candidate_prompt_ids):
            for repeat in range(min(baseline["repeats"], candidate["repeats"])):
                left = grid.get(("baseline", prompt_id, repeat))
                right = grid.get(("candidate", prompt_id, repeat))
                if left is None or right is None:
                    continue
                left_sig = left["signature"]
                right_sig = right["signature"]
                if left_sig is None or right_sig is None:
                    continue
                if _compressed_batch_profile(left_sig) != _compressed_batch_profile(
                    right_sig
                ):
                    inconclusive.add("batch_profile_mismatch")
                elif shape_same and left_sig != right_sig:
                    inconclusive.add("batch_profile_mismatch")

    divergences = {
        "paired": _empty_bucket(),
        "baseline_repeats": _empty_bucket(),
        "candidate_repeats": _empty_bucket(),
    }
    paired_observations = 0
    conditional_check = None
    completion_check = None
    term_acc = {
        "paired_records": 0,
        "finish_reason_mismatch_count": 0,
        "length_mismatch_count": 0,
        "first_mismatch": None,
    }

    def _note_termination(left, right, prompt_ordinal_value, repeat):
        term_acc["paired_records"] += 1
        finish_diff = left["finish_reason"] != right["finish_reason"]
        length_diff = len(left["completion_ids"]) != len(right["completion_ids"])
        if finish_diff:
            term_acc["finish_reason_mismatch_count"] += 1
        if length_diff:
            term_acc["length_mismatch_count"] += 1
        if (finish_diff or length_diff) and term_acc["first_mismatch"] is None:
            term_acc["first_mismatch"] = {
                "prompt_ordinal": prompt_ordinal_value,
                "repeat": repeat,
                "finish_reason_mismatch": finish_diff,
                "length_mismatch": length_diff,
            }
        return finish_diff, length_diff

    if recipe["kind"] == "deterministic":
        for role in ("baseline", "candidate"):
            run = run_by_role[role]
            bucket = divergences[f"{role}_repeats"]
            for prompt in run["prompts"]:
                prompt_id = prompt["prompt_id"]
                available = []
                for repeat in range(run["repeats"]):
                    candidate_obs = grid.get((role, prompt_id, repeat))
                    if candidate_obs is not None:
                        available.append((repeat, candidate_obs))
                if len(available) < 2:
                    continue
                reference_repeat, reference = available[0]
                for repeat, current in available[1:]:
                    ids_diff, finish_diff = _compare_sequences(
                        reference,
                        current,
                        bucket,
                        paired=False,
                        prompt_ordinal=prompt_ordinal[prompt_id],
                        repeat=repeat,
                        reference_repeat=reference_repeat,
                    )
                    if ids_diff:
                        fails.add("repeat_divergence")
                    if finish_diff:
                        fails.add("repeat_termination_mismatch")

        for prompt_id in baseline_prompt_ids:
            if prompt_id not in candidate["prompt_by_id"]:
                continue
            for repeat in range(min(baseline["repeats"], candidate["repeats"])):
                left = grid.get(("baseline", prompt_id, repeat))
                right = grid.get(("candidate", prompt_id, repeat))
                if left is None or right is None:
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
                _note_termination(left, right, prompt_ordinal[prompt_id], repeat)
                if ids_diff:
                    fails.add("paired_divergence")
                if finish_diff:
                    fails.add("paired_termination_mismatch")

        completion_check = {
            "assessed": True,
            "status": "assessed",
            "paired_records": paired_observations,
            "mismatch_count": divergences["paired"]["count"],
            "note": "paired completion token sequences compared; termination agreement is reported separately",
        }
    else:
        for bucket in divergences.values():
            bucket.clear()
            bucket.update(_unassessed_bucket())
        if any(obs["logprobs"] is None for obs in observations):
            inconclusive.add("missing_complete_logprobs")
        paired_records = 0
        aligned_positions = 0
        mismatched_positions = 0
        unaligned_pairs = 0
        first_mismatch = None
        max_probability_difference = None
        max_total_variation_difference = None
        for prompt_id in baseline_prompt_ids:
            if prompt_id not in candidate["prompt_by_id"]:
                continue
            left_prompt_tokens = baseline["prompt_by_id"][prompt_id]["prompt_token_ids"]
            right_prompt_tokens = candidate["prompt_by_id"][prompt_id]["prompt_token_ids"]
            for repeat in range(min(baseline["repeats"], candidate["repeats"])):
                left = grid.get(("baseline", prompt_id, repeat))
                right = grid.get(("candidate", prompt_id, repeat))
                if left is None or right is None:
                    continue
                paired_observations += 1
                finish_diff, length_diff = _note_termination(
                    left, right, prompt_ordinal[prompt_id], repeat
                )
                if finish_diff or length_diff:
                    fails.add("paired_termination_mismatch")
                if left["logprobs"] is None or right["logprobs"] is None:
                    continue
                left_lp = left["logprobs"]
                right_lp = right["logprobs"]
                if left_lp["vocab_size"] != right_lp["vocab_size"]:
                    _fail("logprob_support_mismatch")
                paired_records += 1
                left_count = left_lp["count"]
                right_count = right_lp["count"]
                common = min(left_count, right_count)
                left_base = left_lp["prompt_len"]
                right_base = right_lp["prompt_len"]
                vocab = left_lp["vocab_size"]
                left_values = left_lp["values"]
                right_values = right_lp["values"]
                left_ids = left["completion_ids"]
                right_ids = right["completion_ids"]
                limit = min(len(left_ids), len(right_ids))
                divergence_index = limit
                for token_index in range(limit):
                    if left_ids[token_index] != right_ids[token_index]:
                        divergence_index = token_index
                        break
                prompt_same = left_prompt_tokens == right_prompt_tokens
                pair_unaligned = False
                for index in range(common):
                    if (
                        not prompt_same
                        or left_base != right_base
                        or index > divergence_index
                    ):
                        pair_unaligned = True
                        break
                    base = index * vocab
                    local_max = 0.0
                    total_variation = 0.0
                    for offset in range(vocab):
                        difference = abs(
                            math.exp(left_values[base + offset])
                            - math.exp(right_values[base + offset])
                        )
                        total_variation += difference
                        if difference > local_max:
                            local_max = difference
                    total_variation *= 0.5
                    aligned_positions += 1
                    if max_probability_difference is None or local_max > max_probability_difference:
                        max_probability_difference = local_max
                    if (
                        max_total_variation_difference is None
                        or total_variation > max_total_variation_difference
                    ):
                        max_total_variation_difference = total_variation
                    if (
                        local_max > PROBABILITY_TOLERANCE
                        or total_variation > TOTAL_VARIATION_TOLERANCE
                    ):
                        mismatched_positions += 1
                        if first_mismatch is None or index < first_mismatch:
                            first_mismatch = index
                if pair_unaligned or left_count != right_count or left_base != right_base:
                    unaligned_pairs += 1
        if unaligned_pairs:
            inconclusive.add("unaligned_conditionals")
        if mismatched_positions:
            fails.add("conditional_probability_mismatch")
        completion_check = _unassessed_completion_check()
        conditional_check = {
            "assessed": True,
            "paired_records": paired_records,
            "aligned_positions": aligned_positions,
            "mismatched_positions": mismatched_positions,
            "first_mismatch_zero_based_index": first_mismatch,
            "unaligned_pairs": unaligned_pairs,
            "max_abs_probability_difference": max_probability_difference,
            "max_total_variation_difference": max_total_variation_difference,
            "tolerance": PROBABILITY_TOLERANCE,
            "total_variation_tolerance": TOTAL_VARIATION_TOLERANCE,
            "note": (
                "complete recorded conditional probabilities under identical prompt identity and "
                "validated prefix offsets only; emitted tokens are validated against greedy "
                "argmax or the effective sampling support; completion token identity is "
                "unassessed; no finite-sample distribution claim"
            ),
        }

    term_assessed = term_acc["paired_records"] > 0
    termination_check = {
        "assessed": term_assessed,
        "status": "assessed" if term_assessed else "unassessed",
        "paired_records": term_acc["paired_records"],
        "finish_reason_mismatch_count": (
            term_acc["finish_reason_mismatch_count"] if term_assessed else None
        ),
        "length_mismatch_count": term_acc["length_mismatch_count"] if term_assessed else None,
        "mismatch_count": (
            term_acc["finish_reason_mismatch_count"] + term_acc["length_mismatch_count"]
            if term_assessed
            else None
        ),
        "first_mismatch": term_acc["first_mismatch"],
        "note": "paired finish_reason and completion length agreement",
    }

    if baseline["repeats"] < expected_recipe["min_repeats"] or candidate["repeats"] < expected_recipe["min_repeats"]:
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
            "baseline_concurrent_spec_witness_steps": len(spec_witness_steps["baseline"]),
            "candidate_concurrent_spec_witness_steps": len(spec_witness_steps["candidate"]),
            "spec_paths_verified": spec_paths_verified,
            "solo_verified": solo_verified,
        },
        "spec_coverage": spec_coverage,
        "divergences": divergences,
        "conditional_check": conditional_check,
        "completion_check": completion_check,
        "termination_check": termination_check,
        "limitations": list(LIMITATIONS),
    }


def verify_evidence(doc, expected=None):
    if expected is None:
        return _invalid_verdict("missing_expected_recipe")
    try:
        return _verify(doc, expected)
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
            parse_float=_parse_json_float,
            object_pairs_hook=_reject_duplicate_keys,
        )
    except InvalidEvidence:
        raise
    except (json.JSONDecodeError, ValueError, RecursionError):
        _fail("invalid_json")


def verify_file(path, expected_path=None):
    try:
        doc = load_evidence(path)
        expected = load_evidence(expected_path) if expected_path is not None else None
    except InvalidEvidence as exc:
        return _invalid_verdict(exc.reason)
    return verify_evidence(doc, expected)


EXIT_CODES = {"PASS": 0, "FAIL": 1, "INVALID": 2, "INCONCLUSIVE": 3}


def main(argv=None):
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 2:
        verdict = _invalid_verdict("usage")
    else:
        try:
            verdict = verify_file(args[0], args[1])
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
