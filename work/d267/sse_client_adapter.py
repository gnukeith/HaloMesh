"""Offline source-derived client event adapter for H's existing SSE shapes.

Source anchors (H = reference-v8/control-plane, V = reference-v8/kernels):
  H/src/http.rs:1541  SseState fields (queue, ring, parser, finalize/fail)
  H/src/http.rs:1615  role chunk queued at stream creation
  H/src/http.rs:1690  process_events: reasoning_content then content chunks
  H/src/http.rs:1715  fail() clears queue and emits only sse_error_frame
  H/src/http.rs:1894  pending tool events emitted only after Armor allow
  H/src/http.rs:1921  finish_chunk, then optional usage_chunk, then [DONE]
  H/src/http.rs:1995  flush_queue coalesces queued frames into one byte chunk
  H/src/http.rs:2065  keepalive comment frame
  H/src/http.rs:1526  x-halomesh-cached-tokens is 0 when live prefix cache is on
  H/src/http.rs:330   /health is always ok; /ready checks backend/armor/audio only
  H/src/wire.rs:2122  role/delta/finish/usage/error chunk JSON writers
  H/src/ffi.rs:275    HmTokenEvent has no rank field
  H/src/ffi.rs:1793   batch_token_callback subtracts per-sequence emitted_base
  H/src/ffi.rs:3499   parked resume sets emitted_base = parked.emitted_total
  V/runtime/src/forward.cpp:2732  token callback emits only on rank 0; no rank field
  V/runtime/src/engine.cpp:2028   run_step rejects rank != 0

This module never generates or fills in completion/tool-call IDs and never infers
rank or model identity from strings. It only preserves bytes/fields it observes.
All fixtures are synthetic and no live service/network/hardware is used.
"""

from __future__ import annotations

import hashlib
import json
from typing import Any

SCHEMA = "halomesh-d267-client-receipt-v1"
CLAIMS = {
    "synthetic_only": True,
    "authorized": False,
    "qualified": False,
    "evidence_level": "L2",
}

VALID_FINISH_REASONS = ("stop", "length", "tool_calls")
MISSING = object()


def _sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


class _State:
    def __init__(self, chunks: list[dict[str, Any]], headers: dict[str, str] | None,
                 request_meta: dict[str, Any]):
        self.chunks = chunks
        self.headers = headers
        self.include_usage = bool(request_meta.get("include_usage", False))
        self.protocol_errors: list[str] = []
        self.count_errors: list[str] = []
        self.raw = b""
        self.partial_trailing_bytes = 0
        self.keepalive_count = 0
        self.frame_count = 0
        self.coalesced_chunk_count = 0
        self.role_count = 0
        self.finish_count = 0
        self.usage_count = 0
        self.done_count = 0
        self.error_frames: list[dict[str, Any]] = []
        self.after_done = False
        self.saw_done = False
        self.saw_error = False
        self.first_role_ns: int | None = None
        self.first_reasoning_ns: int | None = None
        self.first_content_ns: int | None = None
        self.first_visible_ns: int | None = None
        self.first_tool_ns: int | None = None
        self.finish_ns: int | None = None
        self.usage_ns: int | None = None
        self.done_ns: int | None = None
        self.error_ns: int | None = None
        self.reasoning_parts: list[str] = []
        self.content_parts: list[str] = []
        self.tool_calls: dict[int, dict[str, Any]] = {}
        self.finish_reason: str | None = None
        self.usage: dict[str, Any] | None = None
        self.completion_ids: set[str] = set()
        self.created_values: set[int] = set()
        self.model_values: set[str] = set()
        self.seen_non_role_data = False
        self.header_cached_tokens: int | None = None
        self.content_type: str | None = None
        self.extra_headers: dict[str, str] = {}

    def protocol(self, reason: str) -> None:
        if reason not in self.protocol_errors:
            self.protocol_errors.append(reason)

    def count(self, reason: str) -> None:
        if reason not in self.count_errors:
            self.count_errors.append(reason)


def _validate_headers(state: _State) -> None:
    if state.headers is None:
        state.protocol("headers_absent")
        return
    lower = {str(k).lower(): str(v) for k, v in state.headers.items()}
    state.content_type = lower.get("content-type")
    if state.content_type is None:
        state.protocol("missing_content_type")
    elif not state.content_type.lower().startswith("text/event-stream"):
        state.protocol("wrong_content_type")
    cached_raw = lower.get("x-halomesh-cached-tokens")
    if cached_raw is not None:
        try:
            cached = int(cached_raw)
        except ValueError:
            state.protocol("invalid_cached_header")
        else:
            if cached < 0:
                state.protocol("invalid_cached_header")
            else:
                state.header_cached_tokens = cached
    for key in ("x-halomesh-prefix-first-diff-page", "x-halomesh-system-tools-page",
                "cache-control", "x-accel-buffering"):
        if key in lower:
            state.extra_headers[key] = lower[key]


def _handle_usage(state: _State, usage: Any, time_ns: int) -> None:
    state.usage_count += 1
    if state.usage_count > 1:
        state.count("duplicate_usage")
    if state.finish_count == 0:
        state.count("usage_before_finish")
    if state.usage_count == 1 and isinstance(usage, dict):
        state.usage = usage
        state.usage_ns = time_ns
    if state.usage_count > 1:
        return
    if not isinstance(usage, dict):
        state.count("malformed_usage_fields")
        return
    required_top = ("prompt_tokens", "completion_tokens", "total_tokens",
                    "prompt_tokens_details", "completion_tokens_details")
    if any(k not in usage for k in required_top):
        state.count("malformed_usage_fields")
        return
    details = usage.get("prompt_tokens_details")
    completion_details = usage.get("completion_tokens_details")
    if not isinstance(details, dict) or "cached_tokens" not in details:
        state.count("malformed_usage_fields")
        return
    if not isinstance(completion_details, dict) or "reasoning_tokens" not in completion_details:
        state.count("malformed_usage_fields")
        return
    values = {
        "prompt_tokens": usage.get("prompt_tokens"),
        "completion_tokens": usage.get("completion_tokens"),
        "total_tokens": usage.get("total_tokens"),
        "cached_tokens": details.get("cached_tokens"),
        "reasoning_tokens": completion_details.get("reasoning_tokens"),
    }
    if any(not _is_int(v) or v < 0 for v in values.values()):
        state.count("malformed_usage_fields")
        return
    prompt = values["prompt_tokens"]
    completion = values["completion_tokens"]
    total = values["total_tokens"]
    cached = values["cached_tokens"]
    if cached > prompt:
        state.count("cached_tokens_exceeds_prompt")
    if total != prompt + completion:
        state.count("total_tokens_mismatch")
    if completion == 0:
        state.count("completion_tokens_zero")
        if state.content_parts or state.tool_calls:
            state.count("completion_tokens_zero_with_visible")
    if not state.include_usage:
        state.count("usage_present_without_include_usage")


def _handle_tool_calls(state: _State, items: Any, time_ns: int) -> None:
    if not isinstance(items, list) or not items:
        state.protocol("malformed_tool_calls_delta")
        return
    for item in items:
        if not isinstance(item, dict):
            state.protocol("malformed_tool_calls_delta")
            continue
        index = item.get("index")
        if not _is_int(index) or index < 0:
            state.protocol("malformed_tool_call_index")
            continue
        if "id" in item:
            if index in state.tool_calls:
                state.protocol("duplicate_tool_start")
                continue
            call_id = item.get("id")
            function = item.get("function")
            if (not isinstance(call_id, str) or not call_id or item.get("type") != "function"
                    or not isinstance(function, dict)
                    or not isinstance(function.get("name"), str)
                    or not function.get("name")
                    or function.get("arguments") != ""):
                state.protocol("malformed_tool_start")
                continue
            state.tool_calls[index] = {
                "index": index,
                "id": call_id,
                "name": function["name"],
                "arguments": "",
            }
            if state.first_tool_ns is None:
                state.first_tool_ns = time_ns
            if state.first_visible_ns is None:
                state.first_visible_ns = time_ns
        else:
            function = item.get("function")
            if (set(item.keys()) != {"index", "function"}
                    or not isinstance(function, dict)
                    or set(function.keys()) != {"arguments"}
                    or not isinstance(function.get("arguments"), str)):
                state.protocol("malformed_tool_args")
                continue
            if index not in state.tool_calls:
                state.protocol("tool_args_without_start")
                continue
            state.tool_calls[index]["arguments"] += function["arguments"]
            if state.first_tool_ns is None:
                state.first_tool_ns = time_ns
            if state.first_visible_ns is None:
                state.first_visible_ns = time_ns


def _handle_chunk(state: _State, obj: dict[str, Any], time_ns: int) -> None:
    if "id" not in obj:
        state.protocol("missing_completion_id")
    else:
        cid = obj.get("id")
        if not isinstance(cid, str) or not cid:
            state.protocol("invalid_completion_id")
        else:
            state.completion_ids.add(cid)
            if len(state.completion_ids) > 1:
                state.protocol("completion_id_changed")
    if obj.get("object") != "chat.completion.chunk":
        state.protocol("wrong_object")
    created = obj.get("created")
    if not _is_int(created):
        state.protocol("invalid_created")
    else:
        state.created_values.add(created)
        if len(state.created_values) > 1:
            state.protocol("created_changed")
    model = obj.get("model")
    if not isinstance(model, str):
        state.protocol("invalid_model_field")
    else:
        state.model_values.add(model)
        if len(state.model_values) > 1:
            state.protocol("model_field_changed")
    if "choices" not in obj or not isinstance(obj.get("choices"), list):
        state.protocol("missing_or_invalid_choices")
        return
    choices = obj["choices"]
    usage = obj.get("usage", MISSING)
    if usage is not MISSING and usage is not None and not isinstance(usage, dict):
        state.protocol("invalid_usage_field")
        return
    if isinstance(usage, dict):
        if choices != []:
            state.protocol("usage_chunk_with_choices")
        state.seen_non_role_data = True
        _handle_usage(state, usage, time_ns)
        return
    if len(choices) != 1:
        state.protocol("choice_count_not_one")
        return
    choice = choices[0]
    if not isinstance(choice, dict) or choice.get("index") != 0:
        state.protocol("invalid_choice_index")
        return
    delta = choice.get("delta")
    if not isinstance(delta, dict):
        state.protocol("invalid_delta")
        return
    if "finish_reason" not in choice:
        state.protocol("missing_finish_reason_field")
        return
    finish_reason = choice["finish_reason"]
    if finish_reason is not None:
        if finish_reason not in VALID_FINISH_REASONS:
            state.protocol("invalid_finish_reason")
            return
        if delta != {}:
            state.protocol("finish_delta_not_empty")
            return
        state.finish_count += 1
        if state.finish_count > 1:
            state.protocol("duplicate_finish")
        state.finish_reason = finish_reason
        state.finish_ns = time_ns
        state.seen_non_role_data = True
        return
    keys = set(delta.keys())
    if keys == {"role", "content"} and delta.get("role") == "assistant" and delta.get("content") == "":
        state.role_count += 1
        if state.role_count > 1:
            state.protocol("duplicate_role")
        if state.first_role_ns is None:
            state.first_role_ns = time_ns
        if state.seen_non_role_data:
            state.protocol("role_not_first")
        return
    if keys == {"reasoning_content"} and isinstance(delta.get("reasoning_content"), str):
        state.seen_non_role_data = True
        text = delta["reasoning_content"]
        if text:
            state.reasoning_parts.append(text)
            if state.first_reasoning_ns is None:
                state.first_reasoning_ns = time_ns
        return
    if keys == {"content"} and isinstance(delta.get("content"), str):
        state.seen_non_role_data = True
        text = delta["content"]
        if text:
            state.content_parts.append(text)
            if state.first_content_ns is None:
                state.first_content_ns = time_ns
            if state.first_visible_ns is None:
                state.first_visible_ns = time_ns
        return
    if keys == {"tool_calls"}:
        state.seen_non_role_data = True
        _handle_tool_calls(state, delta.get("tool_calls"), time_ns)
        return
    state.protocol("unknown_or_mixed_delta")


def _handle_frame(state: _State, frame_bytes: bytes, time_ns: int) -> None:
    if state.saw_done:
        state.after_done = True
        state.protocol("frame_after_done")
        return
    if state.saw_error:
        state.protocol("frame_after_error")
        return
    state.frame_count += 1
    if not frame_bytes:
        state.protocol("empty_frame")
        return
    try:
        text = frame_bytes.decode("utf-8")
    except UnicodeDecodeError:
        state.protocol("invalid_utf8_frame")
        return
    lines = text.split("\n")
    if all(line.startswith(":") for line in lines):
        state.keepalive_count += 1
        return
    if any(line.startswith(":") for line in lines):
        state.protocol("mixed_comment_frame")
        return
    data_lines = []
    for line in lines:
        if not line.startswith("data: "):
            state.protocol("invalid_sse_data_line")
            return
        data_lines.append(line[6:])
    payload = "\n".join(data_lines)
    if payload == "[DONE]":
        state.done_count += 1
        if state.done_count > 1:
            state.protocol("duplicate_done")
        state.saw_done = True
        state.done_ns = time_ns
        return
    try:
        obj = json.loads(payload)
    except json.JSONDecodeError:
        state.protocol("invalid_json_frame")
        return
    if not isinstance(obj, dict):
        state.protocol("json_frame_not_object")
        return
    if "error" in obj:
        err = obj.get("error")
        if (not isinstance(err, dict) or not isinstance(err.get("message"), str)
                or not isinstance(err.get("type"), str) or not _is_int(err.get("code"))):
            state.protocol("malformed_error_frame")
            return
        state.error_frames.append({"message": err["message"], "type": err["type"],
                                   "code": err["code"]})
        state.saw_error = True
        state.error_ns = time_ns
        return
    _handle_chunk(state, obj, time_ns)


def _ingest(state: _State) -> None:
    for chunk_index, chunk in enumerate(state.chunks):
        data = chunk.get("bytes")
        time_ns = chunk.get("time_ns")
        if not isinstance(data, bytes):
            state.protocol("chunk_bytes_not_bytes")
            continue
        if not _is_int(time_ns) or time_ns < 0:
            state.protocol("invalid_chunk_time")
            continue
        state.raw += data
        frames_in_chunk = 0
        while True:
            sep = state.raw.find(b"\n\n")
            if sep < 0:
                break
            frame = state.raw[:sep]
            state.raw = state.raw[sep + 2:]
            frames_in_chunk += 1
            _handle_frame(state, frame, time_ns)
        if frames_in_chunk > 1:
            state.coalesced_chunk_count += 1
    state.partial_trailing_bytes = len(state.raw)


def _terminal_and_errors(state: _State) -> tuple[str, list[str]]:
    reasons: list[str] = []
    if state.protocol_errors:
        reasons.extend(f"protocol_error:{r}" for r in state.protocol_errors)
        return "PROTOCOL_ERROR", reasons
    if state.saw_error:
        err = state.error_frames[0] if state.error_frames else {}
        reasons.append(
            f"interrupted_error_frame:type={err.get('type')}:code={err.get('code')}")
        return "INTERRUPTED_ERROR_FRAME", reasons
    if not state.saw_done:
        reasons.append("disconnect_missing_done")
        if state.partial_trailing_bytes:
            reasons.append("disconnect_incomplete_trailing_frame")
        if state.finish_count == 0:
            reasons.append("disconnect_missing_finish")
        return "DISCONNECTED", reasons
    if state.finish_count == 0:
        reasons.append("protocol_error:done_without_finish")
        return "PROTOCOL_ERROR", reasons
    if state.role_count == 0:
        reasons.append("protocol_error:missing_role")
        return "PROTOCOL_ERROR", reasons
    if state.count_errors:
        reasons.extend(f"count_error:{r}" for r in state.count_errors)
        return "COUNT_ERROR", reasons
    visible = bool("".join(state.content_parts)) or bool(state.tool_calls)
    if not visible:
        reasons.append("missing_visible_answer")
        if "".join(state.reasoning_parts):
            reasons.append("reasoning_only_cap")
        return "MISSING_VISIBLE", reasons
    if state.finish_reason == "length":
        reasons.append("finish_reason_length_truncated")
        return "TRUNCATED_LENGTH", reasons
    return "COMPLETE", reasons


def _reconstructed(state: _State) -> dict[str, Any]:
    reasoning = "".join(state.reasoning_parts)
    content = "".join(state.content_parts)
    tool_calls = [
        {"index": idx, "id": state.tool_calls[idx]["id"],
         "name": state.tool_calls[idx]["name"],
         "arguments": state.tool_calls[idx]["arguments"]}
        for idx in sorted(state.tool_calls)
    ]
    return {"reasoning": reasoning, "content": content, "tool_calls": tool_calls,
            "has_visible": bool(content) or bool(tool_calls)}


def _usage_counts(state: _State) -> dict[str, Any] | None:
    if not isinstance(state.usage, dict):
        return None
    details = state.usage.get("prompt_tokens_details")
    completion_details = state.usage.get("completion_tokens_details")
    if not isinstance(details, dict) or not isinstance(completion_details, dict):
        return None
    return {
        "prompt_tokens": state.usage.get("prompt_tokens"),
        "completion_tokens": state.usage.get("completion_tokens"),
        "total_tokens": state.usage.get("total_tokens"),
        "cached_tokens": details.get("cached_tokens"),
        "reasoning_tokens": completion_details.get("reasoning_tokens"),
    }


def evaluate_sse_stream(chunks: list[dict[str, Any]], headers: dict[str, str] | None = None,
                        request_meta: dict[str, Any] | None = None) -> dict[str, Any]:
    """Parse synthetic H-shape SSE bytes and return a strict client receipt.

    `chunks` is an ordered list of {"bytes": bytes, "time_ns": client_monotonic_ns}.
    No ID is invented; missing IDs are protocol errors. `model` is recorded as the
    echoed request field, never as identity.
    """
    meta = request_meta or {}
    state = _State(chunks, headers, meta)
    _validate_headers(state)
    if not chunks:
        state.protocol("stream_absent")
    _ingest(state)
    if state.saw_done and not state.saw_error and state.include_usage and state.usage_count == 0:
        state.count("usage_missing_when_requested")
    terminal, terminal_reasons = _terminal_and_errors(state)
    reconstructed = _reconstructed(state)
    counts = _usage_counts(state)
    tool_calls_present = bool(state.tool_calls)
    if state.finish_reason == "tool_calls" and not tool_calls_present:
        state.protocol("tool_calls_finish_without_calls")
    if tool_calls_present and state.finish_reason not in (None, "tool_calls"):
        state.protocol("tool_calls_finish_mismatch")
    if state.protocol_errors:
        terminal = "PROTOCOL_ERROR"
        terminal_reasons = [f"protocol_error:{r}" for r in state.protocol_errors]

    header_zero_ambiguous = state.header_cached_tokens == 0
    geometry_reasons = [
        "executed_rows_not_exposed",
        "physical_restore_rows_not_exposed",
        "prompt_token_identity_digest_not_exposed",
        "token_count_not_independently_verifiable_from_text",
    ]
    if header_zero_ambiguous:
        geometry_reasons.append("cached_header_zero_ambiguous_under_live_prefix_cache")
    if counts is None:
        geometry_status = "ABSENT"
        geometry_reasons.insert(0, "usage_counts_absent")
    elif counts.get("cached_tokens") == 0:
        geometry_status = "PARTIAL_SERVER_CLAIM_UNCACHED"
    else:
        geometry_status = "PARTIAL_SERVER_CLAIM_CACHED"

    time_reasons = [
        "server_emit_timestamps_absent",
        "engine_callback_time_absent",
        "prefill_boundary_time_absent",
    ]
    if state.first_reasoning_ns is None:
        time_reasons.append("no_reasoning_delta_observed")
    if state.first_visible_ns is None:
        time_reasons.append("no_visible_delta_observed")
    if state.coalesced_chunk_count:
        time_reasons.append("coalesced_frames_share_client_receipt_time")
    time_status = ("PARTIAL_CLIENT_LOCAL"
                   if (state.first_reasoning_ns is not None or state.first_visible_ns is not None)
                   else "ABSENT")

    resumed_reasons = [
        "no_callback_ordinal_in_sse",
        "no_emitted_base_in_sse",
        "no_seq_id_in_sse",
        "no_step_id_in_sse",
        "no_rank_in_sse",
        "no_engine_callback_time_in_sse",
        "cached_tokens_is_prefix_metadata_not_callback_resume",
    ]

    equality_reasons = [
        "token_ids_absent",
        "logits_decision_vectors_absent",
        "parser_internal_events_absent",
        "chunk_boundaries_not_token_boundaries",
        "tool_call_ids_generated_by_server_not_stable_identity",
    ]
    equality_status = "PARTIAL_TEXT_ONLY" if reconstructed["has_visible"] else "ABSENT_NO_VISIBLE_OUTPUT"
    if not reconstructed["has_visible"]:
        equality_reasons.insert(0, "no_visible_text_to_compare")

    rank_reasons = [
        "no_rank_field_in_sse",
        "model_string_is_request_echo_not_identity",
        "completion_id_is_server_generated_not_identity",
        "engine_callback_rank0_only_and_no_rank_in_event",
    ]

    attestation = {
        "cold_uncached_geometry": {
            "status": geometry_status,
            "observed_server_claims": counts,
            "header_cached_tokens": state.header_cached_tokens,
            "absence_reasons": geometry_reasons,
        },
        "first_reasoning_visible_time": {
            "status": time_status,
            "client_receipt_times_ns": {
                "stream_start": chunks[0].get("time_ns") if chunks else None,
                "first_role": state.first_role_ns,
                "first_reasoning": state.first_reasoning_ns,
                "first_content": state.first_content_ns,
                "first_visible": state.first_visible_ns,
                "first_tool": state.first_tool_ns,
                "finish": state.finish_ns,
                "usage": state.usage_ns,
                "done": state.done_ns,
            },
            "clock_domain": "client_monotonic_synthetic",
            "absence_reasons": time_reasons,
        },
        "resumed_callback": {
            "status": "ABSENT",
            "observed": {"cached_tokens_claim": counts.get("cached_tokens") if counts else None},
            "absence_reasons": resumed_reasons,
        },
        "output_equality": {
            "status": equality_status,
            "observed": {
                "reasoning_sha256": _sha256_text(reconstructed["reasoning"]),
                "content_sha256": _sha256_text(reconstructed["content"]),
                "tool_calls_canonical_sha256": _sha256_text(
                    json.dumps(reconstructed["tool_calls"], sort_keys=True,
                               separators=(",", ":"), ensure_ascii=False)),
                "reasoning_chars": len(reconstructed["reasoning"]),
                "content_chars": len(reconstructed["content"]),
                "tool_call_count": len(reconstructed["tool_calls"]),
            },
            "absence_reasons": equality_reasons,
        },
        "rank_identity": {
            "status": "ABSENT",
            "observed": {
                "rank_field_present": False,
                "completion_id_present": bool(state.completion_ids),
                "model_field": sorted(state.model_values)[0] if state.model_values else None,
            },
            "absence_reasons": rank_reasons,
        },
    }
    absence_reasons: list[str] = []
    for item in attestation.values():
        for reason in item["absence_reasons"]:
            if reason not in absence_reasons:
                absence_reasons.append(reason)

    conditions = {
        "C01_stream_present": bool(chunks),
        "C02_content_type_event_stream": (
            state.content_type is not None
            and state.content_type.lower().startswith("text/event-stream")),
        "C03_sse_framing_and_utf8_valid": not any(
            r in state.protocol_errors for r in
            ("invalid_utf8_frame", "invalid_sse_data_line", "invalid_json_frame",
             "empty_frame", "mixed_comment_frame", "json_frame_not_object")),
        "C04_role_once_first": state.role_count == 1 and "role_not_first" not in state.protocol_errors,
        "C05_no_error_frame": not state.saw_error,
        "C06_finish_once_valid": state.finish_count == 1 and state.finish_reason in VALID_FINISH_REASONS,
        "C07_done_once_last": state.saw_done and state.done_count == 1 and not state.after_done,
        "C08_no_protocol_error": not state.protocol_errors,
        "C09_counts_valid": not state.count_errors and (
            state.usage_count > 0 if state.include_usage else True),
        "C10_visible_output_present": reconstructed["has_visible"],
        "C11_finish_reason_not_length": state.finish_reason != "length",
        "C12_rank_identity_attested": False,
        "C13_resumed_callback_attested": False,
        "C14_physical_geometry_attested": False,
        "C15_server_engine_time_attested": False,
        "C16_token_output_equality_attested": False,
    }
    decision_reasons = list(terminal_reasons)
    if terminal == "COMPLETE":
        decision_reasons.append("insufficient_observable:rank_identity_absent")
        decision_reasons.append("insufficient_observable:resumed_callback_absent")
        decision_reasons.append("insufficient_observable:physical_geometry_absent")
        decision_reasons.append("insufficient_observable:server_engine_time_absent")
        decision_reasons.append("insufficient_observable:token_output_equality_absent")
    verdict = ("DENY_INSUFFICIENT_OBSERVABLE" if terminal == "COMPLETE"
               else f"DENY_{terminal}")
    return {
        "schema": SCHEMA,
        "source": "existing_client_sse",
        "claims": CLAIMS,
        "terminal_state": terminal,
        "requested_decision": verdict,
        "decision_reasons": decision_reasons,
        "terminal_conditions": conditions,
        "absence_reasons": absence_reasons,
        "stream_sha256": hashlib.sha256(
            b"".join(c.get("bytes", b"") for c in chunks if isinstance(c.get("bytes"), bytes))
        ).hexdigest(),
        "chunk_count": len(chunks),
        "frame_count": state.frame_count,
        "keepalive_count": state.keepalive_count,
        "coalesced_chunk_count": state.coalesced_chunk_count,
        "partial_trailing_bytes": state.partial_trailing_bytes,
        "completion_id_present": bool(state.completion_ids),
        "completion_id": sorted(state.completion_ids)[0] if len(state.completion_ids) == 1 else None,
        "model_field": sorted(state.model_values)[0] if len(state.model_values) == 1 else None,
        "model_identity_attested": False,
        "finish_reason": state.finish_reason,
        "finish_count": state.finish_count,
        "usage_count": state.usage_count,
        "error_frames": state.error_frames,
        "headers": {
            "content_type": state.content_type,
            "x_halomesh_cached_tokens": state.header_cached_tokens,
            "other": state.extra_headers,
            "cached_header_zero_ambiguous_under_live_prefix_cache": header_zero_ambiguous,
        },
        "counts": counts,
        "count_errors": list(state.count_errors),
        "protocol_errors": list(state.protocol_errors),
        "visible": {
            "has_visible": reconstructed["has_visible"],
            "reasoning_text": reconstructed["reasoning"],
            "content_text": reconstructed["content"],
            "tool_calls": reconstructed["tool_calls"],
        },
        "attestation": attestation,
    }


def compare_client_receipts(left: dict[str, Any], right: dict[str, Any]) -> dict[str, Any]:
    """Compare only what SSE can honestly compare: delivered text, not tokens."""
    lv = left["visible"]
    rv = right["visible"]
    left_tools = [(t["index"], t["name"], t["arguments"]) for t in lv["tool_calls"]]
    right_tools = [(t["index"], t["name"], t["arguments"]) for t in rv["tool_calls"]]
    result = {
        "reasoning_equal": lv["reasoning_text"] == rv["reasoning_text"],
        "content_equal": lv["content_text"] == rv["content_text"],
        "tool_calls_equal": left_tools == right_tools,
        "completion_id_equal": left.get("completion_id") == right.get("completion_id"),
        "text_equal": (lv["reasoning_text"] == rv["reasoning_text"]
                       and lv["content_text"] == rv["content_text"]
                       and left_tools == right_tools),
        "token_ids_equal": None,
        "decision_vectors_equal": None,
        "status": "PARTIAL_TEXT_ONLY",
        "absence_reasons": [
            "token_ids_absent",
            "logits_decision_vectors_absent",
            "completion_id_is_not_output_identity",
        ],
    }
    return result


def evaluate_health_only(health_evidence: dict[str, Any] | None) -> dict[str, Any]:
    """Reproduce denial when service health is the only evidence."""
    evidence = health_evidence or {}
    absence_reasons = [
        "missing_stream_bytes",
        "missing_usage_counts",
        "missing_visible_output",
        "missing_client_receipt_times",
        "missing_callback_ordinal_and_emitted_base",
        "missing_executed_and_physical_restore_rows",
        "missing_token_ids_and_decision_vectors",
        "service_health_not_per_rank_readiness",
        "model_string_is_request_echo_not_identity",
    ]
    attestation = {
        "cold_uncached_geometry": {
            "status": "ABSENT",
            "observed_server_claims": None,
            "absence_reasons": [
                "missing_stream_bytes", "missing_usage_counts",
                "executed_rows_not_exposed", "physical_restore_rows_not_exposed",
            ],
        },
        "first_reasoning_visible_time": {
            "status": "ABSENT",
            "client_receipt_times_ns": None,
            "clock_domain": None,
            "absence_reasons": [
                "missing_stream_bytes", "missing_client_receipt_times",
                "server_emit_timestamps_absent", "engine_callback_time_absent",
            ],
        },
        "resumed_callback": {
            "status": "ABSENT",
            "observed": None,
            "absence_reasons": [
                "missing_stream_bytes", "no_callback_ordinal_in_sse",
                "no_emitted_base_in_sse",
            ],
        },
        "output_equality": {
            "status": "ABSENT_NO_VISIBLE_OUTPUT",
            "observed": None,
            "absence_reasons": [
                "missing_stream_bytes", "missing_visible_output", "token_ids_absent",
            ],
        },
        "rank_identity": {
            "status": "ABSENT",
            "observed": {"health_only": True},
            "absence_reasons": [
                "missing_stream_bytes", "no_rank_field_in_sse",
                "service_health_not_per_rank_readiness",
            ],
        },
    }
    conditions = {f"C{i:02d}_false": False for i in range(1, 17)}
    return {
        "schema": SCHEMA,
        "source": "service_health_only",
        "claims": CLAIMS,
        "terminal_state": "HEALTH_ONLY",
        "requested_decision": "DENY_SERVICE_HEALTH_ONLY",
        "decision_reasons": ["service_health_is_not_a_client_stream_receipt"] + absence_reasons,
        "terminal_conditions": conditions,
        "absence_reasons": absence_reasons,
        "health_observed": evidence,
        "attestation": attestation,
        "model_identity_attested": False,
    }


def _all_ranks(ranks: Any) -> tuple[bool, list[str]]:
    reasons: list[str] = []
    if not isinstance(ranks, list):
        return False, ["ranks_not_list"]
    seen: dict[int, dict[str, Any]] = {}
    for item in ranks:
        if not isinstance(item, dict) or not _is_int(item.get("rank")):
            reasons.append("malformed_rank_record")
            continue
        r = item["rank"]
        if r in seen:
            reasons.append(f"duplicate_rank_{r}")
        seen[r] = item
    for required in (0, 1, 2):
        if required not in seen:
            reasons.append(f"missing_rank_{required}")
        elif seen[required].get("ready") is not True:
            reasons.append(f"rank_not_ready_{required}")
    gens = {seen[r].get("generation") for r in seen if r in (0, 1, 2)}
    if len(gens) != 1 or not all(_is_int(g) for g in gens):
        reasons.append("rank_generation_mismatch")
    return not reasons, reasons


def _geometry_ok(geo: Any) -> tuple[bool, list[str]]:
    if not isinstance(geo, dict):
        return False, ["geometry_not_object"]
    reasons: list[str] = []
    for key in ("prompt_tokens", "cached_tokens", "executed_rows",
                "physical_restored_rows", "output_tokens"):
        if not _is_int(geo.get(key)) or geo.get(key) < 0:
            reasons.append(f"invalid_{key}")
    if not isinstance(geo.get("prompt_digest"), str) or not geo.get("prompt_digest"):
        reasons.append("missing_prompt_digest")
    if geo.get("finish_reason") not in VALID_FINISH_REASONS:
        reasons.append("invalid_finish_reason")
    if reasons:
        return False, reasons
    if geo["cached_tokens"] > geo["prompt_tokens"]:
        reasons.append("cached_tokens_exceeds_prompt")
    if geo["executed_rows"] != geo["prompt_tokens"] - geo["cached_tokens"]:
        reasons.append("executed_rows_mismatch")
    if geo["physical_restored_rows"] != geo["cached_tokens"]:
        reasons.append("physical_restored_rows_mismatch")
    if geo["cached_tokens"] != 0:
        reasons.append("not_cold_uncached_claim")
    if geo["physical_restored_rows"] != 0:
        reasons.append("cold_physical_restore_nonzero")
    return not reasons, reasons


def evaluate_extra_recorder(record: dict[str, Any]) -> dict[str, Any]:
    """Adapter for an explicitly synthetic extra recorder (L2, never qualified)."""
    decision_reasons: list[str] = []
    if record.get("interrupted") is True or record.get("error") is not None:
        terminal = "INTERRUPTED_ERROR_FRAME"
        decision_reasons.append("recorder_reports_interruption")
    else:
        terminal = "COMPLETE"

    ranks_ok, rank_reasons = _all_ranks(record.get("ranks"))
    cold_ok, cold_reasons = _geometry_ok(record.get("cold_geometry"))
    cached_ok, cached_reasons = _geometry_ok(record.get("cached_geometry"))
    if isinstance(record.get("cached_geometry"), dict):
        cached_geo = record["cached_geometry"]
        cached_reasons = [r for r in cached_reasons
                          if r not in ("not_cold_uncached_claim", "cold_physical_restore_nonzero")]
        if cached_geo.get("cached_tokens", 0) <= 0:
            cached_reasons.append("cached_geometry_not_cached")
        if cached_geo.get("physical_restored_rows") != cached_geo.get("cached_tokens"):
            cached_reasons.append("cached_physical_restore_mismatch")
        cached_ok = not cached_reasons
    else:
        cached_ok = False

    resumed = record.get("resumed_callback")
    resumed_reasons: list[str] = []
    if not isinstance(resumed, dict):
        resumed_reasons.append("resumed_callback_record_absent")
    else:
        if resumed.get("resumed") is not True:
            resumed_reasons.append("resumed_flag_not_true")
        for key in ("seq_id", "step_id", "emitted_base", "first_index",
                    "first_relative_index", "callback_time_ns"):
            if not _is_int(resumed.get(key)) or resumed.get(key) < 0:
                resumed_reasons.append(f"invalid_{key}")
        if not resumed_reasons:
            if resumed["first_index"] != resumed["emitted_base"] + resumed["first_relative_index"]:
                resumed_reasons.append("resumed_index_base_mismatch")
            if resumed["first_relative_index"] != 0:
                resumed_reasons.append("resumed_first_relative_index_nonzero")

    delivery = record.get("delivery")
    time_reasons: list[str] = []
    if not isinstance(delivery, dict):
        time_reasons.append("delivery_record_absent")
    else:
        for key in ("first_callback_ns", "first_reasoning_ns",
                    "first_visible_ns", "completion_ns"):
            if not _is_int(delivery.get(key)) or delivery.get(key) < 0:
                time_reasons.append(f"invalid_{key}")
        if not time_reasons:
            if not (delivery["first_callback_ns"] <= delivery["first_reasoning_ns"]
                    <= delivery["first_visible_ns"] <= delivery["completion_ns"]):
                time_reasons.append("delivery_time_order_violation")

    output = record.get("output")
    reference = record.get("reference_output")
    equality_reasons: list[str] = []
    if not isinstance(output, dict) or not isinstance(reference, dict):
        equality_reasons.append("output_or_reference_absent")
    else:
        required_output_keys = ("reasoning_text", "content_text", "token_ids",
                                "decision_vector_digests", "selected_ids")
        for key in required_output_keys:
            if key not in output or key not in reference:
                equality_reasons.append(f"missing_{key}")
            elif output[key] != reference[key]:
                equality_reasons.append(f"mismatch_{key}")

    observer = record.get("observer_close")
    observer_ok = isinstance(observer, dict) and observer.get("closed") is True
    observer_reasons = [] if observer_ok else ["observer_close_missing_or_not_closed"]

    attestation = {
        "cold_uncached_geometry": {
            "status": "ATTESTED_SYNTHETIC" if (cold_ok and cached_ok) else "ABSENT_OR_CONTRADICTED",
            "observed": {
                "cold_geometry": record.get("cold_geometry"),
                "cached_geometry": record.get("cached_geometry"),
            },
            "absence_reasons": sorted(set(cold_reasons + cached_reasons)),
        },
        "first_reasoning_visible_time": {
            "status": "ATTESTED_SYNTHETIC" if not time_reasons else "ABSENT_OR_CONTRADICTED",
            "client_receipt_times_ns": delivery,
            "clock_domain": record.get("clock_domain", "synthetic_monotonic_ns"),
            "absence_reasons": time_reasons,
        },
        "resumed_callback": {
            "status": "ATTESTED_SYNTHETIC" if not resumed_reasons else "ABSENT_OR_CONTRADICTED",
            "observed": resumed,
            "absence_reasons": resumed_reasons,
        },
        "output_equality": {
            "status": "ATTESTED_SYNTHETIC" if not equality_reasons else "ABSENT_OR_CONTRADICTED",
            "observed": {"compared_keys": ["reasoning_text", "content_text", "token_ids",
                                           "decision_vector_digests", "selected_ids"],
                         "reference_present": isinstance(reference, dict)},
            "absence_reasons": equality_reasons,
        },
        "rank_identity": {
            "status": "ATTESTED_SYNTHETIC" if ranks_ok else "ABSENT_OR_CONTRADICTED",
            "observed": {"ranks": record.get("ranks")},
            "absence_reasons": rank_reasons,
        },
    }
    absence_reasons: list[str] = []
    for item in attestation.values():
        for reason in item["absence_reasons"]:
            if reason not in absence_reasons:
                absence_reasons.append(reason)
    for reason in observer_reasons:
        if reason not in absence_reasons:
            absence_reasons.append(reason)

    all_attested = all(item["status"] == "ATTESTED_SYNTHETIC"
                       for item in attestation.values())
    conditions = {
        "C01_stream_present": True,
        "C02_content_type_event_stream": True,
        "C03_sse_framing_and_utf8_valid": True,
        "C04_role_once_first": True,
        "C05_no_error_frame": terminal == "COMPLETE",
        "C06_finish_once_valid": terminal == "COMPLETE",
        "C07_done_once_last": terminal == "COMPLETE",
        "C08_no_protocol_error": True,
        "C09_counts_valid": cold_ok and cached_ok,
        "C10_visible_output_present": isinstance(output, dict),
        "C11_finish_reason_not_length": (
            isinstance(record.get("cold_geometry"), dict)
            and record["cold_geometry"].get("finish_reason") != "length"),
        "C12_rank_identity_attested": ranks_ok,
        "C13_resumed_callback_attested": not resumed_reasons,
        "C14_physical_geometry_attested": cold_ok and cached_ok,
        "C15_server_engine_time_attested": not time_reasons,
        "C16_token_output_equality_attested": not equality_reasons,
        "C17_observer_close_present": observer_ok,
    }
    if terminal == "COMPLETE" and all_attested and all(conditions.values()):
        verdict = "ELIGIBLE_SYNTHETIC_ONLY"
    else:
        verdict = "DENY_" + terminal
        if terminal == "COMPLETE":
            verdict = "DENY_INSUFFICIENT_EXTRA_RECORDER"
        decision_reasons.extend(f"missing_or_contradicted:{r}" for r in absence_reasons)
    return {
        "schema": SCHEMA,
        "source": "extra_synthetic_recorder",
        "claims": CLAIMS,
        "terminal_state": terminal,
        "requested_decision": verdict,
        "decision_reasons": decision_reasons or ["all_required_attestations_present_synthetic_only"],
        "terminal_conditions": conditions,
        "absence_reasons": absence_reasons,
        "attestation": attestation,
        "model_identity_attested": False,
    }
