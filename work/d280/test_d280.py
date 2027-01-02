"""Positive and adverse offline controls for the D280 joined client receipt.

All bytes, clocks, IDs and observer records are synthetic H-shape fixtures. No
live client, service, network, model, tokenizer, hardware, raw trace, or
controller change is used. Exit 0 means every control held.
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d280_join as J                       # noqa: E402
import sse_client_adapter as S              # noqa: E402
import d239_adapter as A                    # noqa: E402
import d239_observer_fixture as F           # noqa: E402

ID = "chatcmpl-d280-synthetic-fixture"
TOOL_ID = "call-d280-synthetic-fixture-0"
CREATED = 1700000000
MODEL = "synthetic-model-echo-not-identity"
REASONING = "思考｜DSML｜<think>边界"
CONTENT = "visible答案🚀"
HEADERS = {
    "content-type": "text/event-stream; charset=utf-8",
    "cache-control": "no-cache",
    "x-accel-buffering": "no",
    "x-halomesh-cached-tokens": "0",
    "x-halomesh-prefix-first-diff-page": "0",
    "x-halomesh-system-tools-page": "0",
}
MS = 1_000_000


def sse(obj: dict[str, Any]) -> bytes:
    return ("data: " + json.dumps(obj, separators=(",", ":"), ensure_ascii=False)
            + "\n\n").encode("utf-8")


def chunk_base(include_usage: bool, include_id: bool = True) -> dict[str, Any]:
    base = {"object": "chat.completion.chunk", "created": CREATED, "model": MODEL}
    if include_id:
        base = {"id": ID, **base}
    return base


def role_chunk(include_usage: bool = True, include_id: bool = True) -> bytes:
    obj = chunk_base(include_usage, include_id)
    obj["choices"] = [{"index": 0, "delta": {"role": "assistant", "content": ""},
                       "finish_reason": None}]
    if include_usage:
        obj["usage"] = None
    return sse(obj)


def delta_chunk(delta: dict[str, Any], include_usage: bool = True,
                include_id: bool = True) -> bytes:
    obj = chunk_base(include_usage, include_id)
    obj["choices"] = [{"index": 0, "delta": delta, "finish_reason": None}]
    if include_usage:
        obj["usage"] = None
    return sse(obj)


def finish_chunk(reason: str = "stop", include_usage: bool = True,
                 include_id: bool = True) -> bytes:
    obj = chunk_base(include_usage, include_id)
    obj["choices"] = [{"index": 0, "delta": {}, "finish_reason": reason}]
    if include_usage:
        obj["usage"] = None
    return sse(obj)


def usage_chunk(prompt: int, completion: int, cached: int, reasoning: int,
                include_id: bool = True, total: int | None = None) -> bytes:
    obj = chunk_base(True, include_id)
    obj["choices"] = []
    obj["usage"] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion if total is None else total,
        "prompt_tokens_details": {"cached_tokens": cached},
        "completion_tokens_details": {"reasoning_tokens": reasoning},
    }
    return sse(obj)


DONE = b"data: [DONE]\n\n"
KEEPALIVE = b": keepalive\n\n"


def clean_frames(*, include_usage: bool = True, prompt: int = 409647,
                 completion: int = 192, cached: int = 0, reasoning_tokens: int = 17,
                 reasoning: str = REASONING,
                 content_parts: tuple[str, ...] = ("visible", "答案🚀"),
                 finish_reason: str = "stop", include_id: bool = True) -> list[bytes]:
    frames = [role_chunk(include_usage, include_id)]
    if reasoning:
        frames.append(delta_chunk({"reasoning_content": reasoning},
                                  include_usage, include_id))
    for part in content_parts:
        if part:
            frames.append(delta_chunk({"content": part}, include_usage, include_id))
    frames.append(finish_chunk(finish_reason, include_usage, include_id))
    if include_usage:
        frames.append(usage_chunk(prompt, completion, cached, reasoning_tokens,
                                  include_id))
    frames.append(DONE)
    return frames


def whole_stream(frames: list[bytes], t0: int = 0) -> list[dict[str, Any]]:
    return [{"bytes": b"".join(frames), "time_ns": t0}]


def timed_stream(items: list[tuple[bytes, int]]) -> list[dict[str, Any]]:
    return [{"bytes": frame, "time_ns": t} for frame, t in items]


def cold_timed_chunks() -> list[dict[str, Any]]:
    frames = clean_frames()
    times = [0, 20 * MS, 30 * MS, 30 * MS, 35 * MS, 40 * MS, 40 * MS]
    return timed_stream(list(zip(frames, times)))


def followup_timed_chunks() -> list[dict[str, Any]]:
    frames = clean_frames(prompt=409698, completion=160, cached=409600,
                          reasoning_tokens=11)
    times = [0, 15 * MS, 25 * MS, 25 * MS, 35 * MS, 40 * MS, 40 * MS]
    return timed_stream(list(zip(frames, times)))


def default_ranks() -> list[dict[str, Any]]:
    return [
        {"rank": 0, "ready": True, "generation": 1},
        {"rank": 1, "ready": True, "generation": 1},
        {"rank": 2, "ready": True, "generation": 1},
    ]


def default_output(reasoning: str = REASONING, content: str = CONTENT) -> dict[str, Any]:
    return {
        "reasoning_text": reasoning,
        "content_text": content,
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


def make_enrichment(*, cold_geo: dict[str, Any] | None = None,
                    cached_geo: dict[str, Any] | None = None,
                    delivery: dict[str, Any] | None = None,
                    reasoning: str = REASONING, content: str = CONTENT) -> dict[str, Any]:
    cold = cold_geo if cold_geo is not None else {
        "prompt_tokens": 409647, "cached_tokens": 0, "executed_rows": 409647,
        "physical_restored_rows": 0, "output_tokens": 192,
        "prompt_digest": "sha256:synthetic-cold-prompt-digest",
        "finish_reason": "stop",
    }
    cached = cached_geo if cached_geo is not None else {
        "prompt_tokens": 409698, "cached_tokens": 409600, "executed_rows": 98,
        "physical_restored_rows": 409600, "output_tokens": 160,
        "prompt_digest": "sha256:synthetic-cached-prompt-digest",
        "finish_reason": "stop",
    }
    out = default_output(reasoning, content)
    return {
        "ranks": default_ranks(),
        "cold_geometry": cold,
        "cached_geometry": cached,
        "resumed_callback": {
            "resumed": True, "seq_id": 7, "step_id": 42, "emitted_base": 4,
            "first_index": 4, "first_relative_index": 0,
            "callback_time_ns": 10 * MS,
        },
        "delivery": delivery if delivery is not None else {
            "first_callback_ns": 10 * MS, "first_reasoning_ns": 20 * MS,
            "first_visible_ns": 30 * MS, "completion_ns": 40 * MS,
        },
        "clock_domain": "synthetic_monotonic_ns",
        "output": out,
        "reference_output": json.loads(json.dumps(out)),
        "observer_close": {"closed": True, "receipt_id": "service-string-not-proof"},
    }


def make_observer(ordinal: int, chunks: list[dict[str, Any]],
                  root: Path, ledger_path: Path, name: str) -> dict[str, Any]:
    client = S.evaluate_sse_stream(chunks, HEADERS, {"include_usage": True})
    receipt_dir = root / name
    J.write_synthetic_observer(receipt_dir, ledger_path, ordinal, client)
    return {"attempt_dir": str(receipt_dir), "ledger_path": str(ledger_path),
            "arm": "y12", "epoch": 1}


def serialized_size(obj: Any) -> int:
    return len(json.dumps(obj, sort_keys=True, ensure_ascii=False).encode("utf-8"))


def main() -> int:
    out_dir = Path(os.environ.get("TMPDIR", str(HERE / "out")))
    out_dir.mkdir(parents=True, exist_ok=True)
    work_root = out_dir / "work"
    shutil.rmtree(work_root, ignore_errors=True)
    work_root.mkdir(parents=True)

    results: dict[str, Any] = {}
    checks: list[tuple[str, bool, str]] = []

    def check(name: str, condition: bool, detail: str = "") -> None:
        checks.append((name, bool(condition), detail))

    def has_reason(receipt: dict[str, Any], reason: str) -> bool:
        def contains(values: Any) -> bool:
            return any(reason in str(v) for v in (values or []))
        if contains(receipt.get("decision_reasons")) or contains(receipt.get("reasons")):
            return True
        for values in receipt.get("absence_reasons_by_class", {}).values():
            if contains(values):
                return True
        client = receipt.get("client", {})
        if contains(client.get("decision_reasons")):
            return True
        if contains(client.get("local_timing", {}).get("absence_reasons")):
            return True
        obs = receipt.get("observer", {})
        if contains(obs.get("reasons")):
            return True
        enr = receipt.get("enrichment", {})
        if contains(enr.get("reasons")) or contains(enr.get("binding_reasons")):
            return True
        extra = enr.get("extra_recorder_receipt") or {}
        if contains(extra.get("absence_reasons")):
            return True
        return False

    # ---- A. Unmodified D267 baseline still rejects no-evidence runs ---------
    cold_chunks = cold_timed_chunks()
    base_client = S.evaluate_sse_stream(cold_chunks, HEADERS, {"include_usage": True})
    results["baseline_client_clean"] = {
        "terminal_state": base_client["terminal_state"],
        "requested_decision": base_client["requested_decision"],
        "absence_reasons": base_client["absence_reasons"],
    }
    check("baseline_client_clean_complete", base_client["terminal_state"] == "COMPLETE")
    check("baseline_client_no_evidence_denied",
          base_client["requested_decision"] == "DENY_INSUFFICIENT_OBSERVABLE")
    check("baseline_client_conditions_C12_C16_false",
          all(not base_client["terminal_conditions"][k] for k in (
              "C12_rank_identity_attested", "C13_resumed_callback_attested",
              "C14_physical_geometry_attested", "C15_server_engine_time_attested",
              "C16_token_output_equality_attested")))
    health = S.evaluate_health_only({
        "/health": {"status": "ok"},
        "/ready": {"status": "ready", "backend": True, "armor": True, "audio": True},
    })
    results["baseline_health_only"] = {
        "terminal_state": health["terminal_state"],
        "requested_decision": health["requested_decision"],
    }
    check("baseline_health_only_denied",
          health["requested_decision"] == "DENY_SERVICE_HEALTH_ONLY")

    no_evidence = J.evaluate_joined_receipt(
        1, cold_chunks, HEADERS, {"include_usage": True})
    results["joined_no_evidence"] = no_evidence
    check("joined_no_evidence_denied",
          no_evidence["verdict"] == "DENY_NO_OBSERVER_CLOSE"
          and no_evidence["observer"]["invoked"] is False
          and no_evidence["enrichment"]["invoked"] is False)
    check("joined_no_evidence_keeps_client_completion",
          no_evidence["client"]["completion"]["terminal_state"] == "COMPLETE"
          and no_evidence["client"]["completion"]["finish_reason"] == "stop")
    check("joined_no_evidence_refusal_names_fields",
          no_evidence["refusal"] is not None
          and {m["class"] for m in no_evidence["refusal"]["missing_evidence"]}
          == {"rank_identity", "physical_prefix", "resumed_callback"})

    # Service/string observer is not proof.
    string_only = J.evaluate_joined_receipt(
        1, cold_chunks, HEADERS, {"include_usage": True},
        observer=None, enrichment=make_enrichment())
    results["joined_service_string_observer"] = string_only
    check("service_string_observer_not_accepted",
          string_only["verdict"] == "DENY_NO_OBSERVER_CLOSE"
          and string_only["enrichment"]["eligible"] is False
          and has_reason(string_only, "observer_close_not_eligible"))
    check("service_string_extra_recorder_denied",
          string_only["enrichment"]["extra_recorder_receipt"]["requested_decision"]
          != "ELIGIBLE_SYNTHETIC_ONLY")

    # Separate absence classes remain distinct and name existing source fields.
    classes = no_evidence["client_only_refusal"]["classes"]
    check("absence_classes_distinct",
          len(classes) == 3
          and classes["rank_identity"]["necessary_existing_source_field"]["fields"]
          == ["Engine.cfg.rank"]
          and "BatchResult.cache_hit_tokens" in
          classes["physical_prefix"]["necessary_existing_source_field"]["fields"]
          and "ActiveSeq.emitted_base" in
          classes["resumed_callback"]["necessary_existing_source_field"]["fields"])
    check("absence_reason_lists_not_merged",
          set(no_evidence["client"]["absence_reasons_by_class"]["rank_identity"]).isdisjoint(
              no_evidence["client"]["absence_reasons_by_class"]["resumed_callback"])
          and "no_rank_field_in_sse" in
          no_evidence["client"]["absence_reasons_by_class"]["rank_identity"]
          and "no_callback_ordinal_in_sse" in
          no_evidence["client"]["absence_reasons_by_class"]["resumed_callback"])

    # ---- B. Completion vs disconnection at the same final byte value -------
    complete_bytes = b"".join(clean_frames())
    disconnect_bytes = complete_bytes[:-1]
    check("same_final_byte_value",
          complete_bytes[-1:] == disconnect_bytes[-1:] == b"\n"
          and len(complete_bytes) == len(disconnect_bytes) + 1)
    complete_join = J.evaluate_joined_receipt(
        1, whole_stream([complete_bytes]), HEADERS, {"include_usage": True})
    disconnect_join = J.evaluate_joined_receipt(
        1, whole_stream([disconnect_bytes]), HEADERS, {"include_usage": True})
    results["completion_same_final_byte"] = complete_join
    results["disconnection_same_final_byte"] = disconnect_join
    check("completion_same_final_byte_complete",
          complete_join["client"]["completion"]["terminal_state"] == "COMPLETE"
          and complete_join["client"]["completion"]["partial_trailing_bytes"] == 0)
    check("disconnection_same_final_byte_disconnected",
          disconnect_join["client"]["completion"]["terminal_state"] == "DISCONNECTED"
          and disconnect_join["client"]["completion"]["partial_trailing_bytes"] > 0)
    check("disconnection_same_final_byte_reason",
          disconnect_join["verdict"] == "DENY_CLIENT_DISCONNECTED"
          and has_reason(disconnect_join, "disconnect_incomplete_trailing_frame"))

    # ---- C. Coalesced deltas ------------------------------------------------
    frames = clean_frames()
    coalesced_chunks = [
        {"bytes": b"".join(frames[:4]), "time_ns": 1000},
        {"bytes": frames[4], "time_ns": 2000},
        {"bytes": frames[5], "time_ns": 3000},
        {"bytes": frames[6], "time_ns": 4000},
    ]
    coalesced = J.evaluate_joined_receipt(
        1, coalesced_chunks, HEADERS, {"include_usage": True})
    results["coalesced_deltas"] = coalesced
    check("coalesced_complete",
          coalesced["client"]["completion"]["terminal_state"] == "COMPLETE")
    check("coalesced_counted",
          coalesced["client"]["completion"]["coalesced_chunk_count"] >= 1)
    check("coalesced_shared_receipt_time",
          coalesced["client"]["local_timing"]["first_reasoning_ns"] == 1000
          and coalesced["client"]["local_timing"]["first_visible_ns"] == 1000
          and coalesced["client"]["local_timing"]["same_receipt_time"] is True
          and coalesced["client"]["local_timing"]["reasoning_visible_order"]
          == "same_receipt_time")
    check("coalesced_time_reason_recorded",
          has_reason(coalesced, "coalesced_frames_share_client_receipt_time"))
    check("coalesced_text_and_counts_preserved",
          coalesced["client"]["output"]["observed"]["content_chars"] == len(CONTENT)
          and coalesced["client"]["completion"]["counts"]["prompt_tokens"] == 409647)

    # ---- D. No text or only reasoning --------------------------------------
    no_text_frames = [
        role_chunk(), finish_chunk(), usage_chunk(10, 1, 0, 0), DONE]
    no_text = J.evaluate_joined_receipt(
        1, whole_stream(no_text_frames), HEADERS, {"include_usage": True})
    reasoning_only_frames = [
        role_chunk(), delta_chunk({"reasoning_content": REASONING}),
        finish_chunk(), usage_chunk(10, 5, 0, 5), DONE]
    reasoning_only = J.evaluate_joined_receipt(
        1, whole_stream(reasoning_only_frames), HEADERS, {"include_usage": True})
    results["no_text"] = no_text
    results["reasoning_only"] = reasoning_only
    check("no_text_missing_visible",
          no_text["client"]["completion"]["terminal_state"] == "MISSING_VISIBLE"
          and no_text["verdict"] == "DENY_CLIENT_MISSING_VISIBLE"
          and has_reason(no_text, "missing_visible_answer"))
    check("no_text_not_reasoning_only",
          not has_reason(no_text, "reasoning_only_cap"))
    check("reasoning_only_missing_visible",
          reasoning_only["client"]["completion"]["terminal_state"] == "MISSING_VISIBLE"
          and has_reason(reasoning_only, "missing_visible_answer")
          and has_reason(reasoning_only, "reasoning_only_cap"))

    # ---- E. Legal zero and duplicate counts --------------------------------
    legal_zero_frames = [
        role_chunk(), delta_chunk({"content": "ok"}), finish_chunk(),
        usage_chunk(10, 2, 0, 0), DONE]
    legal_zero = J.evaluate_joined_receipt(
        1, whole_stream(legal_zero_frames), HEADERS, {"include_usage": True})
    results["legal_zero_counts"] = legal_zero
    check("legal_zero_counts_complete",
          legal_zero["client"]["completion"]["terminal_state"] == "COMPLETE"
          and legal_zero["client"]["completion"]["count_errors"] == [])
    check("legal_zero_cached_and_reasoning",
          legal_zero["client"]["completion"]["counts"]["cached_tokens"] == 0
          and legal_zero["client"]["completion"]["counts"]["reasoning_tokens"] == 0)
    completion_zero_frames = [
        role_chunk(), delta_chunk({"content": "x"}), finish_chunk(),
        usage_chunk(10, 0, 0, 0), DONE]
    completion_zero = J.evaluate_joined_receipt(
        1, whole_stream(completion_zero_frames), HEADERS, {"include_usage": True})
    duplicate_usage_frames = [
        role_chunk(), delta_chunk({"content": "x"}), finish_chunk(),
        usage_chunk(10, 1, 0, 0), usage_chunk(10, 1, 0, 0), DONE]
    duplicate_usage = J.evaluate_joined_receipt(
        1, whole_stream(duplicate_usage_frames), HEADERS, {"include_usage": True})
    results["completion_zero_count"] = completion_zero
    results["duplicate_usage_count"] = duplicate_usage
    check("zero_completion_rejected",
          completion_zero["client"]["completion"]["terminal_state"] == "COUNT_ERROR"
          and has_reason(completion_zero, "completion_tokens_zero")
          and completion_zero["verdict"] == "DENY_CLIENT_COUNT_ERROR")
    check("duplicate_usage_rejected",
          duplicate_usage["client"]["completion"]["terminal_state"] == "COUNT_ERROR"
          and has_reason(duplicate_usage, "duplicate_usage")
          and duplicate_usage["verdict"] == "DENY_CLIENT_COUNT_ERROR")

    # ---- F. First cold / followup, reversal, timing reversal ---------------
    pair_ledger = work_root / "pair_ledger.jsonl"
    cold_obs = make_observer(1, cold_chunks, work_root, pair_ledger, "cold_receipt")
    follow_chunks = followup_timed_chunks()
    follow_obs = make_observer(2, follow_chunks, work_root, pair_ledger,
                               "followup_receipt")
    cold_join = J.evaluate_joined_receipt(
        1, cold_chunks, HEADERS, {"include_usage": True},
        observer=cold_obs, enrichment=make_enrichment())
    follow_enrichment = make_enrichment(
        delivery={"first_callback_ns": 5 * MS, "first_reasoning_ns": 15 * MS,
                  "first_visible_ns": 25 * MS, "completion_ns": 40 * MS})
    follow_join = J.evaluate_joined_receipt(
        2, follow_chunks, HEADERS, {"include_usage": True},
        observer=follow_obs, enrichment=follow_enrichment)
    results["cold_joined_valid"] = cold_join
    results["followup_joined_valid"] = follow_join
    check("cold_joined_valid_succeeds",
          cold_join["verdict"] == "ELIGIBLE_SYNTHETIC_JOINED_ONLY"
          and cold_join["receipt_ordinal"] == 1)
    check("followup_joined_valid_succeeds",
          follow_join["verdict"] == "ELIGIBLE_SYNTHETIC_JOINED_ONLY"
          and follow_join["receipt_ordinal"] == 2)
    pair_ok = J.evaluate_joined_pair(cold_join, follow_join)
    results["cold_followup_pair_ok"] = pair_ok
    check("cold_followup_pair_ok",
          pair_ok["verdict"] == "ELIGIBLE_SYNTHETIC_PAIR_ONLY"
          and pair_ok["receipt_ordinals"] == [1, 2]
          and pair_ok["cached_tokens_claims"] == [0, 409600]
          and pair_ok["geometry_order"] == "cold_then_cached")
    pair_reversed = J.evaluate_joined_pair(follow_join, cold_join)
    results["cold_followup_pair_reversed"] = pair_reversed
    check("cold_followup_pair_reversed_denied",
          pair_reversed["verdict"] == "DENY_PAIR_ORDER_OR_EVIDENCE"
          and "receipt_ordinal_order_reversed" in pair_reversed["reasons"]
          and "cold_followup_geometry_reversed" in pair_reversed["reasons"])
    # Geometry reversal with ordinals still 1 and 2.
    fake_follow_as_first = json.loads(json.dumps(follow_join))
    fake_follow_as_first["receipt_ordinal"] = 1
    fake_cold_as_second = json.loads(json.dumps(cold_join))
    fake_cold_as_second["receipt_ordinal"] = 2
    pair_geo_reversed = J.evaluate_joined_pair(fake_follow_as_first, fake_cold_as_second)
    results["cold_followup_geometry_reversed"] = pair_geo_reversed
    check("cold_followup_geometry_reversed_denied",
          "cold_followup_geometry_reversed" in pair_geo_reversed["reasons"])

    # Visible-before-reasoning timing reversal is preserved, not rewritten.
    reverse_timing_chunks = timed_stream([
        (role_chunk(), 0),
        (delta_chunk({"content": CONTENT}), 10 * MS),
        (delta_chunk({"reasoning_content": REASONING}), 20 * MS),
        (finish_chunk(), 30 * MS),
        (usage_chunk(409647, 192, 0, 17), 40 * MS),
        (DONE, 40 * MS),
    ])
    reverse_timing = J.evaluate_joined_receipt(
        1, reverse_timing_chunks, HEADERS, {"include_usage": True})
    results["timing_reversal_preserved"] = reverse_timing
    check("visible_before_reasoning_preserved",
          reverse_timing["client"]["local_timing"]["first_visible_ns"] == 10 * MS
          and reverse_timing["client"]["local_timing"]["first_reasoning_ns"] == 20 * MS
          and reverse_timing["client"]["local_timing"]["reasoning_visible_order"]
          == "visible_first"
          and reverse_timing["client"]["local_timing"][
              "first_visible_before_first_reasoning"] is True)

    # ---- G. Mismatch controls ----------------------------------------------
    mismatch_enr = make_enrichment()
    mismatch_enr["output"]["content_text"] = "different"
    mismatch_join = J.evaluate_joined_receipt(
        1, cold_chunks, HEADERS, {"include_usage": True},
        observer=cold_obs, enrichment=mismatch_enr)
    results["mismatch_output"] = mismatch_join
    check("output_mismatch_denied",
          mismatch_join["verdict"] == "DENY_INSUFFICIENT_JOINED_EVIDENCE"
          and has_reason(mismatch_join, "mismatch_content_text")
          and has_reason(mismatch_join, "enrichment_content_text_mismatch"))
    geo_mismatch = make_enrichment()
    geo_mismatch["cold_geometry"]["executed_rows"] = 409646
    geo_mismatch_join = J.evaluate_joined_receipt(
        1, cold_chunks, HEADERS, {"include_usage": True},
        observer=cold_obs, enrichment=geo_mismatch)
    results["mismatch_geometry"] = geo_mismatch_join
    check("geometry_mismatch_denied",
          geo_mismatch_join["verdict"] == "DENY_INSUFFICIENT_JOINED_EVIDENCE"
          and has_reason(geo_mismatch_join, "executed_rows_mismatch"))
    prompt_mismatch = make_enrichment()
    prompt_mismatch["cold_geometry"]["prompt_tokens"] = 409646
    prompt_mismatch_join = J.evaluate_joined_receipt(
        1, cold_chunks, HEADERS, {"include_usage": True},
        observer=cold_obs, enrichment=prompt_mismatch)
    results["mismatch_enrichment_vs_client"] = prompt_mismatch_join
    check("enrichment_vs_client_mismatch_denied",
          prompt_mismatch_join["verdict"] == "DENY_INSUFFICIENT_JOINED_EVIDENCE"
          and has_reason(prompt_mismatch_join,
                         "enrichment_cold_geometry_prompt_tokens_mismatch"))

    # ---- H. Missing rank and observer close controls -----------------------
    missing_rank_enr = make_enrichment()
    missing_rank_enr["ranks"] = [r for r in missing_rank_enr["ranks"]
                                 if r["rank"] != 1]
    missing_rank = J.evaluate_joined_receipt(
        1, cold_chunks, HEADERS, {"include_usage": True},
        observer=cold_obs, enrichment=missing_rank_enr)
    results["missing_rank"] = missing_rank
    check("missing_rank_denied",
          missing_rank["verdict"] == "DENY_INSUFFICIENT_JOINED_EVIDENCE"
          and has_reason(missing_rank, "missing_rank_1"))
    check("missing_rank_refusal_names_existing_field",
          any(m["class"] == "rank_identity" and
              m["necessary_existing_source_field"]["fields"] == ["Engine.cfg.rank"]
              for m in missing_rank["refusal"]["missing_evidence"]))
    duplicate_rank_enr = make_enrichment()
    duplicate_rank_enr["ranks"].append({"rank": 0, "ready": True, "generation": 1})
    duplicate_rank = J.evaluate_joined_receipt(
        1, cold_chunks, HEADERS, {"include_usage": True},
        observer=cold_obs, enrichment=duplicate_rank_enr)
    results["duplicate_rank"] = duplicate_rank
    check("duplicate_rank_denied",
          duplicate_rank["verdict"] == "DENY_INSUFFICIENT_JOINED_EVIDENCE"
          and has_reason(duplicate_rank, "duplicate_rank_0"))

    # Observer open without terminal close.
    open_only_root = work_root / "open_only"
    open_only_root.mkdir(parents=True)
    open_client = S.evaluate_sse_stream(cold_chunks, HEADERS, {"include_usage": True})
    ids = J.observer_binding_ids(1, open_client)
    meta = F.make_metadata(ids["controller_id"], ids["attempt_id"], arm="y12", epoch=1)
    open_attempt = open_only_root / "attempt"
    F.write_local_attempt(open_attempt, meta)
    open_ledger = open_only_root / "ledger.jsonl"
    ledger_obj = F.ObserverLedger(open_ledger)
    ledger_obj.append_open(meta)
    open_only = J.evaluate_joined_receipt(
        1, cold_chunks, HEADERS, {"include_usage": True},
        observer={"attempt_dir": str(open_attempt), "ledger_path": str(open_ledger),
                  "arm": "y12", "epoch": 1},
        enrichment=make_enrichment())
    results["observer_open_only"] = open_only
    check("observer_open_only_denied",
          open_only["verdict"] == "DENY_OBSERVER_INELIGIBLE"
          and has_reason(open_only, "observer:ledger: attempt has no terminal close"))

    # Binding mismatch: observer bound to ordinal 1 used for ordinal 2.
    binding_mismatch = J.evaluate_joined_receipt(
        2, cold_chunks, HEADERS, {"include_usage": True},
        observer=cold_obs, enrichment=make_enrichment())
    results["observer_binding_mismatch"] = binding_mismatch
    check("observer_binding_mismatch_denied",
          binding_mismatch["verdict"] == "DENY_OBSERVER_INELIGIBLE"
          and binding_mismatch["observer"]["binding_matches_evidence"] is False)

    # ---- I. Synthetic enriched valid case details --------------------------
    check("valid_receipt_claims_synthetic_only",
          cold_join["claims"] == J.CLAIMS
          and cold_join["claims"]["authorized"] is False
          and cold_join["claims"]["qualified"] is False)
    check("valid_receipt_preserves_ordinal_and_timing",
          cold_join["receipt_ordinal"] == 1
          and cold_join["receipt_ordinal_valid"] is True
          and cold_join["client"]["local_timing"]["first_reasoning_ns"] == 20 * MS
          and cold_join["client"]["local_timing"]["first_visible_ns"] == 30 * MS
          and cold_join["client"]["local_timing"]["reasoning_visible_order"]
          == "reasoning_first")
    check("valid_receipt_d239_predicate_invoked",
          cold_join["observer"]["d239_predicate"]["predicate"]
          == "d239_adapter.evaluate_attempt"
          and cold_join["observer"]["d239_predicate"]["eligible"] is True
          and cold_join["observer"]["observer_close_count"] == 1
          and isinstance(cold_join["observer"]["observer_close_ordinal"], int))
    check("valid_receipt_md7_predicate_invoked",
          cold_join["observer"]["md7_compatible_predicate"]["pins"]["invoked"] is True
          and cold_join["observer"]["md7_compatible_predicate"]["pins"]["ok"] is True
          and cold_join["observer"]["md7_compatible_predicate"]["observer_gate"]
          ["predicate"] == "md7_compare.evaluate_receipt"
          and cold_join["observer"]["md7_compatible_predicate"]["observer_gate"]
          ["invoked"] is True
          and cold_join["observer"]["md7_compatible_predicate"]["observer_gate"]
          ["eligible"] is True)
    check("valid_receipt_md7_full_refusal_recorded",
          cold_join["observer"]["md7_compatible_predicate"]["full_entry_predicate"]
          ["status"] == "NOT_COMPATIBLE_WITH_SINGLE_CLIENT_RECEIPT"
          and len(cold_join["observer"]["md7_compatible_predicate"]
                  ["full_entry_predicate"]["necessary_existing_source_fields"]) == 3)
    check("valid_receipt_enrichment_all_attested",
          cold_join["enrichment"]["eligible"] is True
          and cold_join["enrichment"]["extra_recorder_receipt"]["requested_decision"]
          == "ELIGIBLE_SYNTHETIC_ONLY"
          and all(v["status"] == "ATTESTED_SYNTHETIC"
                  for v in cold_join["enrichment"]["extra_recorder_receipt"]
                  ["attestation"].values()))
    check("valid_receipt_client_only_refusal_retained",
          cold_join["client_only_refusal"]["verdict"]
          == "DENY_CLIENT_ONLY_INSUFFICIENT_OBSERVABLE"
          and set(cold_join["client_only_refusal"]["classes"])
          == {"rank_identity", "physical_prefix", "resumed_callback"})
    check("valid_receipt_no_raw_trace",
          REASONING not in json.dumps(cold_join, ensure_ascii=False)
          and CONTENT not in json.dumps(cold_join, ensure_ascii=False)
          and "data: " not in json.dumps(cold_join, ensure_ascii=False)
          and serialized_size(cold_join) < 32768)
    check("pair_observer_ordinals_preserved",
          cold_join["observer"]["observer_close_ordinal"] == 1
          and follow_join["observer"]["observer_close_ordinal"] == 3)

    # ---- J. Pair observation ledger retains both closes --------------------
    records, _digests, errors = A.read_ledger(pair_ledger)
    check("pair_ledger_two_valid_attempts",
          not errors and len(records) == 4
          and sum(1 for r in records if r["kind"] == "close") == 2)

    # Write bounded receipts and summary; clean generated fixture tree.
    results["summary"] = {
        "checks_total": len(checks),
        "max_receipt_bytes": max(serialized_size(v) for v in results.values()),
    }
    (out_dir / "joined_receipts.json").write_text(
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
                 f"baseline_client={base_client['requested_decision']} "
                 f"joined_no_evidence={no_evidence['verdict']} "
                 f"joined_valid={cold_join['verdict']} "
                 f"pair_valid={pair_ok['verdict']} "
                 f"pair_reversed={pair_reversed['verdict']}")
    summary = "\n".join(lines) + "\n"
    (out_dir / "summary.txt").write_text(summary, encoding="utf-8")
    print(summary, end="")
    shutil.rmtree(work_root, ignore_errors=True)
    return 0 if failed == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
