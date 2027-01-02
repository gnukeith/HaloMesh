"""Executable offline controls for the D267 existing-client SSE adapter.

All bytes are synthetic H-shape SSE frames. No live service, network, hardware,
model, tokenizer, or upstream code is executed. Exit 0 means every control held.
"""

from __future__ import annotations

import json
import os
from pathlib import Path
from typing import Any

from sse_client_adapter import (
    CLAIMS,
    compare_client_receipts,
    evaluate_extra_recorder,
    evaluate_health_only,
    evaluate_sse_stream,
)

ID = "chatcmpl-d267-synthetic-fixture"
TOOL_ID = "call-d267-synthetic-fixture-0"
CREATED = 1700000000
MODEL = "synthetic-model-echo-not-identity"
REASONING = "思考｜DSML｜<think>边界"
CONTENT = "visible答案🚀"
TOOL_ARGS = "{\"path\":\"a.rs\",\"note\":\"值｜DSML｜\"}"
HEADERS = {
    "content-type": "text/event-stream; charset=utf-8",
    "cache-control": "no-cache",
    "x-accel-buffering": "no",
    "x-halomesh-cached-tokens": "0",
    "x-halomesh-prefix-first-diff-page": "0",
    "x-halomesh-system-tools-page": "0",
}


def sse(obj: dict[str, Any]) -> bytes:
    return ("data: " + json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
            + "\n\n").encode("utf-8")


def chunk_base(include_usage: bool, include_id: bool = True) -> dict[str, Any]:
    base = {
        "object": "chat.completion.chunk",
        "created": CREATED,
        "model": MODEL,
    }
    if include_id:
        base = {"id": ID, **base}
    return base


def role_chunk(include_usage: bool, include_id: bool = True) -> bytes:
    obj = chunk_base(include_usage, include_id)
    obj["choices"] = [{"index": 0, "delta": {"role": "assistant", "content": ""},
                       "finish_reason": None}]
    if include_usage:
        obj["usage"] = None
    return sse(obj)


def delta_chunk(delta: dict[str, Any], include_usage: bool, include_id: bool = True) -> bytes:
    obj = chunk_base(include_usage, include_id)
    obj["choices"] = [{"index": 0, "delta": delta, "finish_reason": None}]
    if include_usage:
        obj["usage"] = None
    return sse(obj)


def finish_chunk(reason: str, include_usage: bool, include_id: bool = True) -> bytes:
    obj = chunk_base(include_usage, include_id)
    obj["choices"] = [{"index": 0, "delta": {}, "finish_reason": reason}]
    if include_usage:
        obj["usage"] = None
    return sse(obj)


def usage_chunk(prompt: int, completion: int, cached: int, reasoning: int,
                include_id: bool = True) -> bytes:
    obj = chunk_base(True, include_id)
    obj["choices"] = []
    obj["usage"] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }
    return sse(obj)


def error_frame(message: str, kind: str, code: int) -> bytes:
    return sse({"error": {"message": message, "type": kind, "code": code}})


DONE = b"data: [DONE]\n\n"
KEEPALIVE = b": keepalive\n\n"


def clean_frames(include_usage: bool = True, prompt: int = 409647, completion: int = 192,
                 cached: int = 0, reasoning_tokens: int = 17, reasoning: str = REASONING,
                 content_parts: tuple[str, ...] = ("visible", "答案🚀"),
                 finish_reason: str = "stop", with_tool: bool = False,
                 include_id: bool = True) -> list[bytes]:
    frames = [role_chunk(include_usage, include_id)]
    if reasoning:
        frames.append(delta_chunk({"reasoning_content": reasoning}, include_usage, include_id))
    for part in content_parts:
        if part:
            frames.append(delta_chunk({"content": part}, include_usage, include_id))
    if with_tool:
        frames.append(delta_chunk({"tool_calls": [{
            "index": 0, "id": TOOL_ID, "type": "function",
            "function": {"name": "read", "arguments": ""},
        }]}, include_usage, include_id))
        frames.append(delta_chunk({"tool_calls": [{
            "index": 0, "function": {"arguments": TOOL_ARGS},
        }]}, include_usage, include_id))
    frames.append(finish_chunk(finish_reason, include_usage, include_id))
    if include_usage:
        frames.append(usage_chunk(prompt, completion, cached, reasoning_tokens, include_id))
    frames.append(DONE)
    return frames


def whole_stream(frames: list[bytes], t0: int = 0) -> list[dict[str, Any]]:
    return [{"bytes": b"".join(frames), "time_ns": t0}]


def critical_cut_positions(stream: bytes) -> list[int]:
    cuts: set[int] = set()
    i = 0
    while i < len(stream):
        b = stream[i]
        if b >= 0xC0:
            n = 2 if b < 0xE0 else 3 if b < 0xF0 else 4
            for k in range(1, n):
                cuts.add(i + k)
            i += n
        else:
            i += 1
    for token in (b"data: ", b"\n\n", b"[DONE]"):
        start = 0
        while True:
            idx = stream.find(token, start)
            if idx < 0:
                break
            cuts.add(idx + 1)
            if len(token) > 2:
                cuts.add(idx + len(token) - 1)
            start = idx + 1
    for pos in range(3, len(stream), 7):
        cuts.add(pos)
    return sorted(c for c in cuts if 0 < c < len(stream))


def chunk_at_cuts(stream: bytes, cuts: list[int], t0: int = 0,
                  dt: int = 1_000_000) -> list[dict[str, Any]]:
    points = [0] + cuts + [len(stream)]
    chunks = []
    for idx in range(len(points) - 1):
        chunks.append({"bytes": stream[points[idx]:points[idx + 1]],
                       "time_ns": t0 + idx * dt})
    return chunks


def stream_has_cut_evidence(stream: bytes, cuts: list[int]) -> dict[str, bool]:
    multibyte_inside = False
    i = 0
    while i < len(stream):
        b = stream[i]
        if b >= 0xC0:
            n = 2 if b < 0xE0 else 3 if b < 0xF0 else 4
            if any(i < c < i + n for c in cuts):
                multibyte_inside = True
            i += n
        else:
            i += 1
    def token_split(token: bytes) -> bool:
        start = 0
        while True:
            idx = stream.find(token, start)
            if idx < 0:
                return False
            if any(idx < c < idx + len(token) for c in cuts):
                return True
            start = idx + 1
    return {
        "inside_multibyte_utf8": multibyte_inside,
        "inside_data_prefix": token_split(b"data: "),
        "inside_frame_separator": token_split(b"\n\n"),
        "inside_done_marker": token_split(b"[DONE]"),
    }


def has_reason(receipt: dict[str, Any], reason: str) -> bool:
    return reason in receipt.get("absence_reasons", []) or any(
        reason in r for r in receipt.get("decision_reasons", []))


def extra_clean_record() -> dict[str, Any]:
    output = {
        "reasoning_text": REASONING,
        "content_text": CONTENT,
        "token_ids": [101, 102, 103, 104],
        "decision_vector_digests": [
            {"rank": 0, "digest": "sha256:synthetic-rank0-vector"},
            {"rank": 1, "digest": "sha256:synthetic-rank1-vector"},
            {"rank": 2, "digest": "sha256:synthetic-rank2-vector"},
        ],
        "selected_ids": [
            {"rank": 0, "id": 101}, {"rank": 1, "id": 101}, {"rank": 2, "id": 101},
        ],
    }
    return {
        "ranks": [
            {"rank": 0, "ready": True, "generation": 1},
            {"rank": 1, "ready": True, "generation": 1},
            {"rank": 2, "ready": True, "generation": 1},
        ],
        "cold_geometry": {
            "prompt_tokens": 409647,
            "cached_tokens": 0,
            "executed_rows": 409647,
            "physical_restored_rows": 0,
            "output_tokens": 192,
            "prompt_digest": "sha256:synthetic-cold-prompt-digest",
            "finish_reason": "stop",
        },
        "cached_geometry": {
            "prompt_tokens": 409698,
            "cached_tokens": 409600,
            "executed_rows": 98,
            "physical_restored_rows": 409600,
            "output_tokens": 160,
            "prompt_digest": "sha256:synthetic-cached-prompt-digest",
            "finish_reason": "stop",
        },
        "resumed_callback": {
            "resumed": True,
            "seq_id": 7,
            "step_id": 42,
            "emitted_base": 4,
            "first_index": 4,
            "first_relative_index": 0,
            "callback_time_ns": 10_000_000,
        },
        "delivery": {
            "first_callback_ns": 10_000_000,
            "first_reasoning_ns": 20_000_000,
            "first_visible_ns": 30_000_000,
            "completion_ns": 40_000_000,
        },
        "clock_domain": "synthetic_monotonic_ns",
        "output": output,
        "reference_output": json.loads(json.dumps(output)),
        "observer_close": {"closed": True, "receipt_id": "synthetic-observer-close-d267"},
    }


def main() -> int:
    out_dir = Path(os.environ.get("TMPDIR", str(Path(__file__).parent / "out")))
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {}
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, bool(condition), detail))

    # 1. Clean cold stream, whole chunk, trailing usage.
    cold_frames = clean_frames()
    cold_receipt = evaluate_sse_stream(
        whole_stream(cold_frames), HEADERS, {"include_usage": True})
    results["clean_cold_complete"] = cold_receipt
    check("clean_cold_terminal_COMPLETE", cold_receipt["terminal_state"] == "COMPLETE")
    check("clean_cold_counts", cold_receipt["counts"] == {
        "prompt_tokens": 409647, "completion_tokens": 192, "total_tokens": 409839,
        "cached_tokens": 0, "reasoning_tokens": 17})
    check("clean_cold_visible_text", cold_receipt["visible"]["content_text"] == CONTENT
          and cold_receipt["visible"]["reasoning_text"] == REASONING)
    check("clean_cold_denies_full_decision",
          cold_receipt["requested_decision"] == "DENY_INSUFFICIENT_OBSERVABLE")
    check("clean_cold_preserves_id",
          cold_receipt["completion_id"] == ID and cold_receipt["completion_id_present"])
    check("clean_cold_model_not_identity",
          cold_receipt["model_identity_attested"] is False
          and cold_receipt["model_field"] == MODEL)
    check("clean_cold_attestation_statuses",
          cold_receipt["attestation"]["cold_uncached_geometry"]["status"]
          == "PARTIAL_SERVER_CLAIM_UNCACHED"
          and cold_receipt["attestation"]["first_reasoning_visible_time"]["status"]
          == "PARTIAL_CLIENT_LOCAL"
          and cold_receipt["attestation"]["resumed_callback"]["status"] == "ABSENT"
          and cold_receipt["attestation"]["output_equality"]["status"]
          == "PARTIAL_TEXT_ONLY"
          and cold_receipt["attestation"]["rank_identity"]["status"] == "ABSENT")
    check("clean_cold_absence_reasons",
          has_reason(cold_receipt, "executed_rows_not_exposed")
          and has_reason(cold_receipt, "no_callback_ordinal_in_sse")
          and has_reason(cold_receipt, "no_rank_field_in_sse")
          and has_reason(cold_receipt, "token_ids_absent")
          and has_reason(cold_receipt, "server_emit_timestamps_absent"))
    check("clean_cold_conditions_C12_to_C16_false",
          all(not cold_receipt["terminal_conditions"][k] for k in (
              "C12_rank_identity_attested", "C13_resumed_callback_attested",
              "C14_physical_geometry_attested", "C15_server_engine_time_attested",
              "C16_token_output_equality_attested")))

    # 2. UTF-8 split delimiters / partial chunks.
    stream = b"".join(cold_frames)
    cuts = critical_cut_positions(stream)
    evidence = stream_has_cut_evidence(stream, cuts)
    results["utf8_split_evidence"] = {"cut_count": len(cuts), **evidence}
    check("utf8_cuts_cover_multibyte", evidence["inside_multibyte_utf8"])
    check("utf8_cuts_cover_data_prefix", evidence["inside_data_prefix"])
    check("utf8_cuts_cover_separator", evidence["inside_frame_separator"])
    check("utf8_cuts_cover_done", evidence["inside_done_marker"])
    split_receipt = evaluate_sse_stream(
        chunk_at_cuts(stream, cuts), HEADERS, {"include_usage": True})
    results["utf8_split_receipt"] = split_receipt
    check("utf8_split_complete", split_receipt["terminal_state"] == "COMPLETE")
    check("utf8_split_same_sha_and_text",
          split_receipt["stream_sha256"] == cold_receipt["stream_sha256"]
          and split_receipt["visible"] == cold_receipt["visible"]
          and split_receipt["counts"] == cold_receipt["counts"])
    check("utf8_split_partial_chunks_recorded", split_receipt["chunk_count"] == len(cuts) + 1)

    # 3. Byte-by-byte feed.
    bytewise = [{"bytes": bytes([b]), "time_ns": i * 1000} for i, b in enumerate(stream)]
    byte_receipt = evaluate_sse_stream(bytewise, HEADERS, {"include_usage": True})
    results["bytewise_receipt"] = byte_receipt
    check("bytewise_complete", byte_receipt["terminal_state"] == "COMPLETE")
    check("bytewise_same_text", byte_receipt["visible"] == cold_receipt["visible"])

    # 4. Coalesced/queued frames and keepalive comment.
    queued_frames = [KEEPALIVE] + cold_frames
    queued_stream = b"".join(queued_frames)
    queued_receipt = evaluate_sse_stream(
        [{"bytes": queued_stream, "time_ns": 0}], HEADERS, {"include_usage": True})
    results["queued_coalesced_keepalive_receipt"] = queued_receipt
    check("queued_complete", queued_receipt["terminal_state"] == "COMPLETE")
    check("queued_keepalive_counted", queued_receipt["keepalive_count"] == 1)
    check("queued_coalesced_counted", queued_receipt["coalesced_chunk_count"] == 1)
    check("queued_time_reason_present",
          has_reason(queued_receipt, "coalesced_frames_share_client_receipt_time"))
    check("queued_text_preserved", queued_receipt["visible"] == cold_receipt["visible"])

    # 5. Cached geometry claim with ambiguous header 0.
    cached_frames = clean_frames(prompt=409698, completion=160, cached=409600,
                                 reasoning_tokens=11)
    cached_receipt = evaluate_sse_stream(
        whole_stream(cached_frames), HEADERS, {"include_usage": True})
    results["cached_geometry_claim"] = cached_receipt
    check("cached_claim_status",
          cached_receipt["attestation"]["cold_uncached_geometry"]["status"]
          == "PARTIAL_SERVER_CLAIM_CACHED")
    check("cached_header_ambiguity",
          has_reason(cached_receipt, "cached_header_zero_ambiguous_under_live_prefix_cache"))
    check("cached_resumed_still_absent",
          cached_receipt["attestation"]["resumed_callback"]["status"] == "ABSENT"
          and has_reason(cached_receipt, "cached_tokens_is_prefix_metadata_not_callback_resume"))
    check("cached_denies_full_decision",
          cached_receipt["requested_decision"] == "DENY_INSUFFICIENT_OBSERVABLE")

    # 6. No usage requested/absent.
    no_usage_frames = clean_frames(include_usage=False)
    no_usage_receipt = evaluate_sse_stream(
        whole_stream(no_usage_frames), HEADERS, {"include_usage": False})
    results["no_usage_requested"] = no_usage_receipt
    check("no_usage_complete", no_usage_receipt["terminal_state"] == "COMPLETE")
    check("no_usage_counts_absent",
          no_usage_receipt["counts"] is None
          and no_usage_receipt["attestation"]["cold_uncached_geometry"]["status"] == "ABSENT")
    check("no_usage_denies_full_decision",
          no_usage_receipt["requested_decision"] == "DENY_INSUFFICIENT_OBSERVABLE")

    # 7. Tool-call shape with preserved IDs.
    tool_frames = clean_frames(with_tool=True, finish_reason="tool_calls",
                               content_parts=("pre",))
    tool_receipt = evaluate_sse_stream(
        whole_stream(tool_frames), HEADERS, {"include_usage": True})
    results["tool_call_shape"] = tool_receipt
    check("tool_complete", tool_receipt["terminal_state"] == "COMPLETE")
    check("tool_id_preserved",
          tool_receipt["visible"]["tool_calls"][0]["id"] == TOOL_ID)
    check("tool_args_reconstructed",
          tool_receipt["visible"]["tool_calls"][0]["arguments"] == TOOL_ARGS)

    # 8. Disconnect / partial trailing frame.
    disconnect_frames = [
        role_chunk(True),
        delta_chunk({"reasoning_content": REASONING}, True),
        delta_chunk({"content": CONTENT}, True),
    ]
    disconnect_receipt = evaluate_sse_stream(
        whole_stream(disconnect_frames), HEADERS, {"include_usage": True})
    results["disconnect"] = disconnect_receipt
    check("disconnect_terminal", disconnect_receipt["terminal_state"] == "DISCONNECTED")
    check("disconnect_reasons", has_reason(disconnect_receipt, "disconnect_missing_done")
          and has_reason(disconnect_receipt, "disconnect_missing_finish"))
    check("disconnect_denied",
          disconnect_receipt["requested_decision"] == "DENY_DISCONNECTED")

    partial_disconnect = b"".join(disconnect_frames) + b"data: {\"id\":\"partial"
    partial_receipt = evaluate_sse_stream(
        [{"bytes": partial_disconnect, "time_ns": 0}], HEADERS, {"include_usage": True})
    results["disconnect_partial_frame"] = partial_receipt
    check("partial_disconnect_terminal",
          partial_receipt["terminal_state"] == "DISCONNECTED"
          and partial_receipt["partial_trailing_bytes"] > 0)
    check("partial_disconnect_reason",
          has_reason(partial_receipt, "disconnect_incomplete_trailing_frame"))

    # 9. Interruption error frame.
    interrupt_frames = disconnect_frames + [
        error_frame("model request cancelled", "server_error", 500)]
    interrupt_receipt = evaluate_sse_stream(
        whole_stream(interrupt_frames), HEADERS, {"include_usage": True})
    results["interruption"] = interrupt_receipt
    check("interruption_terminal",
          interrupt_receipt["terminal_state"] == "INTERRUPTED_ERROR_FRAME")
    check("interruption_error_preserved",
          interrupt_receipt["error_frames"] == [{
              "message": "model request cancelled", "type": "server_error", "code": 500}])
    check("interruption_denied",
          interrupt_receipt["requested_decision"] == "DENY_INTERRUPTED_ERROR_FRAME")

    # 10. Missing visible (reasoning-only) and length truncation.
    missing_visible_frames = [
        role_chunk(True),
        delta_chunk({"reasoning_content": REASONING}, True),
        finish_chunk("stop", True),
        usage_chunk(409647, 5, 0, 5),
        DONE,
    ]
    missing_receipt = evaluate_sse_stream(
        whole_stream(missing_visible_frames), HEADERS, {"include_usage": True})
    results["missing_visible"] = missing_receipt
    check("missing_visible_terminal",
          missing_receipt["terminal_state"] == "MISSING_VISIBLE")
    check("missing_visible_reasons",
          has_reason(missing_receipt, "missing_visible_answer")
          and has_reason(missing_receipt, "reasoning_only_cap"))
    check("missing_visible_denied",
          missing_receipt["requested_decision"] == "DENY_MISSING_VISIBLE")

    length_frames = clean_frames(finish_reason="length")
    length_receipt = evaluate_sse_stream(
        whole_stream(length_frames), HEADERS, {"include_usage": True})
    results["length_truncated"] = length_receipt
    check("length_terminal", length_receipt["terminal_state"] == "TRUNCATED_LENGTH")
    check("length_denied", length_receipt["requested_decision"] == "DENY_TRUNCATED_LENGTH")

    # 11. Count errors.
    count_cases: dict[str, tuple[list[bytes], bool, str]] = {
        "missing_usage": (clean_frames()[:-2] + [DONE], True,
                          "count_error:usage_missing_when_requested"),
        "duplicate_usage": ([role_chunk(True), delta_chunk({"content": "x"}, True),
                             finish_chunk("stop", True),
                             usage_chunk(10, 1, 0, 0), usage_chunk(10, 1, 0, 0), DONE],
                            True, "count_error:duplicate_usage"),
        "usage_before_finish": ([role_chunk(True), delta_chunk({"content": "x"}, True),
                                 usage_chunk(10, 1, 0, 0), finish_chunk("stop", True), DONE],
                                True, "count_error:usage_before_finish"),
        "cached_exceeds_prompt": ([role_chunk(True), delta_chunk({"content": "x"}, True),
                                   finish_chunk("stop", True),
                                   usage_chunk(10, 2, 11, 0), DONE], True,
                                  "count_error:cached_tokens_exceeds_prompt"),
        "total_mismatch": ([role_chunk(True), delta_chunk({"content": "x"}, True),
                            finish_chunk("stop", True),
                            sse({**chunk_base(True), "choices": [], "usage": {
                                "prompt_tokens": 10, "completion_tokens": 2,
                                "total_tokens": 13,
                                "prompt_tokens_details": {"cached_tokens": 0},
                                "completion_tokens_details": {"reasoning_tokens": 0}}}),
                            DONE], True, "count_error:total_tokens_mismatch"),
        "completion_zero": ([role_chunk(True), delta_chunk({"content": "x"}, True),
                             finish_chunk("stop", True),
                             usage_chunk(10, 0, 0, 0), DONE], True,
                            "count_error:completion_tokens_zero"),
        "malformed_usage": ([role_chunk(True), delta_chunk({"content": "x"}, True),
                             finish_chunk("stop", True),
                             sse({**chunk_base(True), "choices": [], "usage": {
                                 "prompt_tokens": 10, "completion_tokens": 1,
                                 "total_tokens": 11}}), DONE], True,
                            "count_error:malformed_usage_fields"),
        "usage_unrequested": ([role_chunk(False), delta_chunk({"content": "x"}, False),
                               finish_chunk("stop", False),
                               usage_chunk(10, 1, 0, 0), DONE], False,
                              "count_error:usage_present_without_include_usage"),
    }
    for name, (frames, include_usage, reason) in count_cases.items():
        receipt = evaluate_sse_stream(
            whole_stream(frames), HEADERS, {"include_usage": include_usage})
        results[f"count_{name}"] = receipt
        check(f"count_{name}_terminal", receipt["terminal_state"] == "COUNT_ERROR")
        check(f"count_{name}_reason", has_reason(receipt, reason))

    # 12. Protocol errors and no-ID invention.
    missing_id_frames = clean_frames(include_id=False)
    missing_id_receipt = evaluate_sse_stream(
        whole_stream(missing_id_frames), HEADERS, {"include_usage": True})
    results["protocol_missing_id"] = missing_id_receipt
    check("missing_id_protocol_error",
          missing_id_receipt["terminal_state"] == "PROTOCOL_ERROR"
          and has_reason(missing_id_receipt, "protocol_error:missing_completion_id"))
    check("missing_id_not_invented",
          missing_id_receipt["completion_id_present"] is False
          and missing_id_receipt["completion_id"] is None)

    malformed_json = [{"bytes": b"data: {\"broken\":\n\n", "time_ns": 0}]
    malformed_receipt = evaluate_sse_stream(
        malformed_json, HEADERS, {"include_usage": True})
    results["protocol_malformed_json"] = malformed_receipt
    check("malformed_json_protocol_error",
          malformed_receipt["terminal_state"] == "PROTOCOL_ERROR"
          and has_reason(malformed_receipt, "protocol_error:invalid_json_frame"))

    missing_role_frames = [f for f in clean_frames() if f != role_chunk(True)]
    missing_role_receipt = evaluate_sse_stream(
        whole_stream(missing_role_frames), HEADERS, {"include_usage": True})
    results["protocol_missing_role"] = missing_role_receipt
    check("missing_role_protocol_error",
          missing_role_receipt["terminal_state"] == "PROTOCOL_ERROR"
          and has_reason(missing_role_receipt, "protocol_error:missing_role"))

    after_done_frames = clean_frames() + [delta_chunk({"content": "late"}, True)]
    after_done_receipt = evaluate_sse_stream(
        whole_stream(after_done_frames), HEADERS, {"include_usage": True})
    results["protocol_frame_after_done"] = after_done_receipt
    check("after_done_protocol_error",
          after_done_receipt["terminal_state"] == "PROTOCOL_ERROR"
          and has_reason(after_done_receipt, "protocol_error:frame_after_done"))

    tool_mismatch_frames = clean_frames(with_tool=True, finish_reason="stop",
                                        content_parts=("pre",))
    tool_mismatch_receipt = evaluate_sse_stream(
        whole_stream(tool_mismatch_frames), HEADERS, {"include_usage": True})
    results["protocol_tool_finish_mismatch"] = tool_mismatch_receipt
    check("tool_finish_mismatch_protocol_error",
          tool_mismatch_receipt["terminal_state"] == "PROTOCOL_ERROR"
          and has_reason(tool_mismatch_receipt, "protocol_error:tool_calls_finish_mismatch"))

    invalid_utf8 = [{"bytes": b"data: {\"id\":\"x\",\"model\":\"\xff\"}\n\n", "time_ns": 0}]
    invalid_utf8_receipt = evaluate_sse_stream(
        invalid_utf8, HEADERS, {"include_usage": True})
    results["protocol_invalid_utf8"] = invalid_utf8_receipt
    check("invalid_utf8_protocol_error",
          invalid_utf8_receipt["terminal_state"] == "PROTOCOL_ERROR"
          and has_reason(invalid_utf8_receipt, "protocol_error:invalid_utf8_frame"))

    wrong_ct_headers = dict(HEADERS)
    wrong_ct_headers["content-type"] = "application/json"
    wrong_ct_receipt = evaluate_sse_stream(
        whole_stream(cold_frames), wrong_ct_headers, {"include_usage": True})
    results["protocol_wrong_content_type"] = wrong_ct_receipt
    check("wrong_content_type_protocol_error",
          wrong_ct_receipt["terminal_state"] == "PROTOCOL_ERROR"
          and has_reason(wrong_ct_receipt, "protocol_error:wrong_content_type"))

    # 13. Output equality pair: text-only, chunking/IDs ignored, mismatch denied.
    alt_frames = [
        role_chunk(True),
        delta_chunk({"reasoning_content": REASONING}, True),
        delta_chunk({"content": CONTENT}, True),
        finish_chunk("stop", True),
        usage_chunk(409647, 192, 0, 17),
        DONE,
    ]
    alt_obj = json.loads(alt_frames[0][6:-2].decode("utf-8"))
    alt_obj["id"] = "chatcmpl-d267-other-synthetic-fixture"
    alt_obj["created"] = CREATED + 5
    alt_frames[0] = sse(alt_obj)
    alt_receipt = evaluate_sse_stream(
        whole_stream(alt_frames), HEADERS, {"include_usage": True})
    pair_equal = compare_client_receipts(cold_receipt, alt_receipt)
    results["output_pair_equal_text"] = pair_equal
    check("pair_text_equal_true", pair_equal["text_equal"] is True)
    check("pair_completion_id_not_equality",
          pair_equal["completion_id_equal"] is False
          and pair_equal["token_ids_equal"] is None)
    check("pair_partial_status", pair_equal["status"] == "PARTIAL_TEXT_ONLY")
    mismatch_frames = clean_frames(content_parts=("different",))
    mismatch_receipt = evaluate_sse_stream(
        whole_stream(mismatch_frames), HEADERS, {"include_usage": True})
    pair_mismatch = compare_client_receipts(cold_receipt, mismatch_receipt)
    results["output_pair_mismatch_text"] = pair_mismatch
    check("pair_text_equal_false_on_mismatch", pair_mismatch["text_equal"] is False)

    # Tool call equality ignores server-generated tool-call IDs.
    tool_alt_frames = clean_frames(with_tool=True, finish_reason="tool_calls",
                                   content_parts=("pre",))
    tool_alt_obj = json.loads(tool_alt_frames[0][6:-2].decode("utf-8"))
    tool_alt_obj["id"] = "chatcmpl-d267-tool-alt"
    tool_alt_frames[0] = sse(tool_alt_obj)
    tool_alt_frames = [f.replace(TOOL_ID.encode(), b"call-d267-other-id")
                       for f in tool_alt_frames]
    tool_alt_receipt = evaluate_sse_stream(
        whole_stream(tool_alt_frames), HEADERS, {"include_usage": True})
    tool_pair = compare_client_receipts(tool_receipt, tool_alt_receipt)
    results["tool_pair_ignores_ids"] = tool_pair
    check("tool_pair_text_equal_ignoring_ids",
          tool_pair["tool_calls_equal"] is True and tool_pair["text_equal"] is True)

    # 14. Service health only must be denied.
    health_receipt = evaluate_health_only({
        "/health": {"status": "ok"},
        "/ready": {"status": "ready", "backend": True, "armor": True, "audio": True},
    })
    results["health_only"] = health_receipt
    check("health_only_denied",
          health_receipt["terminal_state"] == "HEALTH_ONLY"
          and health_receipt["requested_decision"] == "DENY_SERVICE_HEALTH_ONLY")
    check("health_only_absence_reasons",
          has_reason(health_receipt, "missing_stream_bytes")
          and has_reason(health_receipt, "missing_usage_counts")
          and has_reason(health_receipt, "service_health_not_per_rank_readiness"))

    # 15. Extra synthetic recorder comparison.
    extra = extra_clean_record()
    extra_receipt = evaluate_extra_recorder(extra)
    results["extra_recorder_clean"] = extra_receipt
    check("extra_clean_eligible_synthetic_only",
          extra_receipt["terminal_state"] == "COMPLETE"
          and extra_receipt["requested_decision"] == "ELIGIBLE_SYNTHETIC_ONLY")
    check("extra_clean_all_attested",
          all(item["status"] == "ATTESTED_SYNTHETIC"
              for item in extra_receipt["attestation"].values()))
    check("extra_clean_claims_synthetic_only",
          extra_receipt["claims"] == CLAIMS
          and extra_receipt["claims"]["qualified"] is False)

    extra_faults: dict[str, tuple[dict[str, Any], str, str]] = {}
    missing_rank = json.loads(json.dumps(extra))
    missing_rank["ranks"] = [r for r in missing_rank["ranks"] if r["rank"] != 1]
    extra_faults["missing_rank"] = (missing_rank, "missing_rank_1", "DENY_INSUFFICIENT_EXTRA_RECORDER")

    interrupted = json.loads(json.dumps(extra))
    interrupted["interrupted"] = True
    extra_faults["interrupted"] = (interrupted, "recorder_reports_interruption",
                                   "DENY_INTERRUPTED_ERROR_FRAME")

    geometry_bad = json.loads(json.dumps(extra))
    geometry_bad["cold_geometry"]["executed_rows"] = 409646
    extra_faults["geometry_mismatch"] = (geometry_bad, "executed_rows_mismatch",
                                         "DENY_INSUFFICIENT_EXTRA_RECORDER")

    output_bad = json.loads(json.dumps(extra))
    output_bad["reference_output"]["content_text"] = "different"
    extra_faults["output_mismatch"] = (output_bad, "mismatch_content_text",
                                       "DENY_INSUFFICIENT_EXTRA_RECORDER")

    resumed_bad = json.loads(json.dumps(extra))
    del resumed_bad["resumed_callback"]["emitted_base"]
    extra_faults["resumed_missing_base"] = (resumed_bad, "invalid_emitted_base",
                                            "DENY_INSUFFICIENT_EXTRA_RECORDER")

    delivery_bad = json.loads(json.dumps(extra))
    delivery_bad["delivery"]["first_visible_ns"] = 5_000_000
    extra_faults["delivery_order"] = (delivery_bad, "delivery_time_order_violation",
                                      "DENY_INSUFFICIENT_EXTRA_RECORDER")

    observer_bad = json.loads(json.dumps(extra))
    observer_bad["observer_close"]["closed"] = False
    extra_faults["observer_not_closed"] = (observer_bad, "observer_close",
                                           "DENY_INSUFFICIENT_EXTRA_RECORDER")

    for name, (record, reason, verdict) in extra_faults.items():
        receipt = evaluate_extra_recorder(record)
        results[f"extra_fault_{name}"] = receipt
        check(f"extra_fault_{name}_verdict", receipt["requested_decision"] == verdict)
        check(f"extra_fault_{name}_reason", has_reason(receipt, reason))

    # Write receipts and summary.
    (out_dir / "receipts.json").write_text(
        json.dumps(results, indent=2, sort_keys=True, ensure_ascii=False) + "\n",
        encoding="utf-8")
    lines = []
    failed = 0
    for name, ok, detail in checks:
        status = "PASS" if ok else "FAIL"
        if not ok:
            failed += 1
        lines.append(f"{status} {name}" + (f" {detail}" if detail else ""))
    lines.append(f"CHECKS {len(checks) - failed}/{len(checks)} passed")
    lines.append("SUMMARY "
                 f"clean_sse_verdict={cold_receipt['requested_decision']} "
                 f"health_only_verdict={health_receipt['requested_decision']} "
                 f"extra_recorder_verdict={extra_receipt['requested_decision']}")
    summary = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
