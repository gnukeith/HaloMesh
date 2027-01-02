"""D280: join the existing D267 H-shape SSE client reader to the D239
independent observer ledger and the MD7 compatible observer predicate.

Source anchors (H = reference-v8/control-plane, V = reference-v8/kernels):
  H/src/http.rs:330    /ready has backend/armor/audio only, no per-rank inventory
  H/src/http.rs:1526   x-halomesh-cached-tokens is 0 under live prefix cache
  H/src/http.rs:1615   role chunk queued first
  H/src/http.rs:1690   reasoning_content then content delta chunks
  H/src/http.rs:1715   error frame clears queue
  H/src/http.rs:1894   pending tool events emitted after Armor allow
  H/src/http.rs:1921   finish chunk, optional trailing usage, then [DONE]
  H/src/http.rs:1995   flush_queue coalesces queued frames into one byte chunk
  H/src/http.rs:2065   keepalive comment frame
  H/src/wire.rs:2122   SSE chunk JSON writers
  H/src/ffi.rs:275     HmTokenEvent has seq_id/token_id/index/flags/step_id/text/
                       text_len/slot_index, no rank field
  H/src/ffi.rs:982     PrefixAttach.matched_tokens
  H/src/ffi.rs:1140    BatchResult.cache_hit_tokens
  H/src/ffi.rs:1707    SeqTrack.emitted_base
  H/src/ffi.rs:2282    ActiveSeq.emitted_base
  H/src/ffi.rs:3499    parked resume sets emitted_base = parked.emitted_total
  V/runtime/src/forward.cpp:2732  token callback emits only on rank 0; no rank field
  V/runtime/src/engine.cpp:2028   run_step rejects rank != 0
  V/runtime/src/runtime_internal.hpp:1576  Engine.cfg.rank

This module is offline synthetic L2 only. It never generates IDs, never treats a
service/string claim as proof, never emits raw traces, and never edits the
controller or pinned inputs.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import sys
from pathlib import Path
from typing import Any

CYCLE = Path(os.environ.get("HM_D280_CYCLE",
                            "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"))
Q = CYCLE / "compare-v1"
for _d in (Q / "d267", Q / "d239", Q / "md7"):
    if str(_d) not in sys.path:
        sys.path.insert(0, str(_d))

import sse_client_adapter as S          # noqa: E402
import d239_adapter as A                # noqa: E402
import d239_observer_fixture as F       # noqa: E402
import md7_compare as M                 # noqa: E402

SCHEMA = "halomesh-d280-joined-client-receipt-v1"
PAIR_SCHEMA = "halomesh-d280-joined-pair-receipt-v1"
CLAIMS = {
    "synthetic_only": True,
    "authorized": False,
    "qualified": False,
    "evidence_level": "L2",
}

# Existing source fields that would be necessary to replace each absent class.
NECESSARY_FIELDS = {
    "rank_identity": {
        "fields": ["Engine.cfg.rank"],
        "anchor": "V/runtime/src/runtime_internal.hpp:1576; H/src/ffi.rs:275 HmTokenEvent has no rank",
        "reason": "only rank 0 emits HmTokenEvent and neither the event nor SSE carries rank",
    },
    "physical_prefix": {
        "fields": ["BatchResult.cache_hit_tokens", "PrefixAttach.matched_tokens",
                   "ActiveSeq.prefix_tokens"],
        "anchor": "H/src/ffi.rs:1140,982; H/src/ffi.rs:2288; H/src/http.rs:1924",
        "reason": "existing fields are server claims; no existing field carries executed "
                  "rows or physical restored rows",
    },
    "resumed_callback": {
        "fields": ["ActiveSeq.emitted_base", "SeqTrack.emitted_base",
                   "HmTokenEvent.seq_id", "HmTokenEvent.step_id",
                   "HmTokenEvent.index", "HmTokenEvent.flags",
                   "HmTokenEvent.slot_index"],
        "anchor": "H/src/ffi.rs:1707,2282,3499,275",
        "reason": "emitted_base/seq/step/index/flags/slot_index are internal callback "
                  "fields and are not exposed in SSE",
    },
}
MD7_FULL_REFUSAL = {
    "status": "NOT_COMPATIBLE_WITH_SINGLE_CLIENT_RECEIPT",
    "reasons": ["md7_full_entry_requires_md4_sealed_attempt_and_pair_scoring"],
    "necessary_existing_source_fields": [
        "md4 sealed evidence.json (recipe/candidate_profile/pairs)",
        "per-stream client_ticks",
        "md6 per-rank decision records",
    ],
}


def _canonical(obj: Any) -> bytes:
    return json.dumps(obj, sort_keys=True, separators=(",", ":"),
                      ensure_ascii=False).encode("utf-8")


def _sha256(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


_MD7_CTX = None


def _md7_pins() -> dict[str, Any]:
    """Invoke MD7's actual pins_agree predicate once (cached)."""
    global _MD7_CTX
    try:
        if _MD7_CTX is None:
            _MD7_CTX = M.build_ctx()
        ok, missing = M.pins_agree(_MD7_CTX)
        return {"predicate": "md7_compare.pins_agree", "invoked": True,
                "ok": bool(ok), "missing": list(missing)}
    except Exception as exc:  # bounded failure, never silently accepted
        return {"predicate": "md7_compare.pins_agree", "invoked": True,
                "ok": False, "error": type(exc).__name__ + ": " + str(exc)[:200]}


class _LedgerPath:
    def __init__(self, path: str | Path):
        self.path = Path(path)


class _Md7CaseStub:
    def __init__(self):
        self.observer_s = 0.0
        self.denials: list[dict[str, Any]] = []

    def deny(self, gate: str, detail: Any) -> None:
        self.denials.append({"gate": gate, "detail": str(detail)[:200]})


def client_receipt_digest(receipt_ordinal: int, client_receipt: dict[str, Any]) -> str:
    return _sha256(_canonical({"receipt_ordinal": receipt_ordinal,
                               "client_receipt": client_receipt}))


def observer_binding_ids(receipt_ordinal: int,
                        client_receipt: dict[str, Any]) -> dict[str, str]:
    """Derive D239-compatible 32-hex identities from the client receipt binding."""
    digest = client_receipt_digest(receipt_ordinal, client_receipt)
    return {
        "binding_digest": digest,
        "controller_id": "d280c-" + digest[:32],
        "attempt_id": "d280a-" + digest[:32],
    }


def write_synthetic_observer(receipt_dir: str | Path, ledger_path: str | Path,
                             receipt_ordinal: int, client_receipt: dict[str, Any],
                             *, arm: str = "y12", epoch: int = 1) -> dict[str, Any]:
    """Create the bounded D239 local attempt and independent observer close."""
    ids = observer_binding_ids(receipt_ordinal, client_receipt)
    metadata = F.make_metadata(ids["controller_id"], ids["attempt_id"],
                               arm=arm, epoch=epoch)
    F.write_local_attempt(Path(receipt_dir), metadata)
    ledger = F.ObserverLedger(Path(ledger_path))
    ledger.append_open(metadata)
    close_digest = ledger.append_close(metadata, Path(receipt_dir))
    return {"metadata": metadata, "close_digest": close_digest, **ids}


def _client_evidence(client_receipt: dict[str, Any]) -> dict[str, Any]:
    """Bounded projection of the unmodified D267 client receipt (no raw text)."""
    att = client_receipt.get("attestation", {})
    timing = att.get("first_reasoning_visible_time", {})
    times = timing.get("client_receipt_times_ns") or {}
    r = times.get("first_reasoning")
    v = times.get("first_visible")
    if _is_int(r) and _is_int(v):
        if r < v:
            order = "reasoning_first"
        elif v < r:
            order = "visible_first"
        else:
            order = "same_receipt_time"
    else:
        order = "unknown"
    out_att = att.get("output_equality", {})
    rank = att.get("rank_identity", {})
    geometry = att.get("cold_uncached_geometry", {})
    callback = att.get("resumed_callback", {})
    classes = {
        "rank_identity": {
            "status": rank.get("status", "ABSENT"),
            "observed": rank.get("observed"),
            "absence_reasons": list(rank.get("absence_reasons", [])),
            "necessary_existing_source_field": NECESSARY_FIELDS["rank_identity"],
        },
        "physical_prefix": {
            "status": geometry.get("status", "ABSENT"),
            "observed_server_claims": geometry.get("observed_server_claims"),
            "header_cached_tokens": geometry.get("header_cached_tokens"),
            "absence_reasons": list(geometry.get("absence_reasons", [])),
            "necessary_existing_source_field": NECESSARY_FIELDS["physical_prefix"],
        },
        "resumed_callback": {
            "status": callback.get("status", "ABSENT"),
            "observed": callback.get("observed"),
            "absence_reasons": list(callback.get("absence_reasons", [])),
            "necessary_existing_source_field": NECESSARY_FIELDS["resumed_callback"],
        },
    }
    return {
        "schema": client_receipt.get("schema"),
        "source": client_receipt.get("source"),
        "terminal_state": client_receipt.get("terminal_state"),
        "requested_decision": client_receipt.get("requested_decision"),
        "decision_reasons": list(client_receipt.get("decision_reasons", [])),
        "terminal_conditions": dict(client_receipt.get("terminal_conditions", {})),
        "completion": {
            "terminal_state": client_receipt.get("terminal_state"),
            "finish_reason": client_receipt.get("finish_reason"),
            "finish_count": client_receipt.get("finish_count"),
            "usage_count": client_receipt.get("usage_count"),
            "completion_id_present": client_receipt.get("completion_id_present"),
            "completion_id": client_receipt.get("completion_id"),
            "model_field": client_receipt.get("model_field"),
            "model_identity_attested": client_receipt.get("model_identity_attested"),
            "stream_sha256": client_receipt.get("stream_sha256"),
            "chunk_count": client_receipt.get("chunk_count"),
            "frame_count": client_receipt.get("frame_count"),
            "keepalive_count": client_receipt.get("keepalive_count"),
            "coalesced_chunk_count": client_receipt.get("coalesced_chunk_count"),
            "partial_trailing_bytes": client_receipt.get("partial_trailing_bytes"),
            "counts": client_receipt.get("counts"),
            "count_errors": list(client_receipt.get("count_errors", [])),
            "protocol_errors": list(client_receipt.get("protocol_errors", [])),
        },
        "local_timing": {
            "status": timing.get("status"),
            "client_receipt_times_ns": dict(times),
            "clock_domain": timing.get("clock_domain"),
            "first_reasoning_ns": r,
            "first_visible_ns": v,
            "reasoning_visible_order": order,
            "first_reasoning_before_first_visible": (
                _is_int(r) and _is_int(v) and r < v),
            "first_visible_before_first_reasoning": (
                _is_int(r) and _is_int(v) and v < r),
            "same_receipt_time": (_is_int(r) and _is_int(v) and r == v),
            "absence_reasons": list(timing.get("absence_reasons", [])),
        },
        "output": {
            "status": out_att.get("status"),
            "observed": out_att.get("observed"),
            "has_visible": bool(client_receipt.get("visible", {}).get("has_visible")),
            "absence_reasons": list(out_att.get("absence_reasons", [])),
        },
        "evidence_classes": classes,
        "absence_reasons_by_class": {
            "rank_identity": list(classes["rank_identity"]["absence_reasons"]),
            "physical_prefix": list(classes["physical_prefix"]["absence_reasons"]),
            "resumed_callback": list(classes["resumed_callback"]["absence_reasons"]),
        },
    }


def _observer_block(client_receipt: dict[str, Any], receipt_ordinal: int,
                    observer: dict[str, Any] | None) -> dict[str, Any]:
    pins = _md7_pins()
    base = {
        "invoked": False,
        "eligible": False,
        "reasons": ["no_independent_observer_receipt"],
        "binding": observer_binding_ids(receipt_ordinal, client_receipt),
        "md7_compatible_predicate": {
            "pins": pins,
            "observer_gate": {"predicate": "md7_compare.evaluate_receipt",
                              "invoked": False, "eligible": False},
            "full_entry_predicate": MD7_FULL_REFUSAL,
        },
    }
    if observer is None:
        return base
    attempt_dir = observer.get("attempt_dir")
    ledger_path = observer.get("ledger_path")
    arm = observer.get("arm", "y12")
    epoch = observer.get("epoch", 1)
    if not attempt_dir or not ledger_path:
        out = dict(base)
        out["invoked"] = True
        out["reasons"] = ["observer_paths_missing"]
        return out

    ids = observer_binding_ids(receipt_ordinal, client_receipt)
    d239 = A.evaluate_attempt(
        Path(attempt_dir), Path(ledger_path),
        expect_arm=arm, expect_epoch=epoch,
        expect_controller_id=ids["controller_id"],
        expect_attempt_id=ids["attempt_id"])
    # Parse the actual observer ledger to preserve record ordinals.
    records, _digests, ledger_errors = A.read_ledger(Path(ledger_path))
    matching_close = [
        r for r in records
        if r.get("kind") == "close"
        and r.get("controller_id") == ids["controller_id"]
        and r.get("attempt_id") == ids["attempt_id"]
    ]
    matching_open = [
        r for r in records
        if r.get("kind") == "open"
        and r.get("controller_id") == ids["controller_id"]
        and r.get("attempt_id") == ids["attempt_id"]
    ]
    close_seq = matching_close[0]["seq"] if len(matching_close) == 1 else None
    open_seq = matching_open[0]["seq"] if len(matching_open) == 1 else None

    # Invoke MD7's actual compatible observer predicate (md7_compare.evaluate_receipt).
    case_stub = _Md7CaseStub()
    expected_metadata = F.make_metadata(ids["controller_id"], ids["attempt_id"],
                                        arm=arm, epoch=epoch)
    try:
        md7_res = M.evaluate_receipt(case_stub, Path(attempt_dir),
                                     _LedgerPath(ledger_path), expected_metadata)
        md7_gate = {
            "predicate": "md7_compare.evaluate_receipt",
            "invoked": True,
            "eligible": bool(md7_res.get("eligible")),
            "reasons": list(md7_res.get("reasons", [])),
        }
    except Exception as exc:
        md7_res = None
        md7_gate = {
            "predicate": "md7_compare.evaluate_receipt",
            "invoked": True,
            "eligible": False,
            "reasons": ["md7_predicate_error: " + type(exc).__name__ + ": "
                        + str(exc)[:160]],
        }

    d239_eligible = bool(d239.get("eligible"))
    md7_eligible = bool(md7_gate.get("eligible"))
    bound = (
        d239_eligible
        and isinstance(d239.get("attempt"), dict)
        and d239["attempt"].get("controller_id") == ids["controller_id"]
        and d239["attempt"].get("attempt_id") == ids["attempt_id"]
    )
    reasons = []
    if not d239_eligible:
        reasons.extend(d239.get("reasons", []) or ["d239_observer_ineligible"])
    if not md7_eligible:
        reasons.extend("md7: " + r for r in (md7_gate.get("reasons") or
                                             ["md7_observer_ineligible"]))
    if d239_eligible and md7_eligible and \
            sorted(md7_gate.get("reasons", [])) != sorted(d239.get("reasons", [])):
        # Both predicates must return the same observer decision and reasons.
        reasons.append("md7_d239_predicate_disagreement")
    if not pins.get("ok"):
        reasons.append("md7_pins_do_not_agree")
    if ledger_errors:
        reasons.extend("ledger: " + e for e in ledger_errors)
    eligible = d239_eligible and md7_eligible and bound and bool(pins.get("ok")) \
        and not reasons
    return {
        "invoked": True,
        "eligible": eligible,
        "reasons": reasons,
        "d239_predicate": {
            "predicate": "d239_adapter.evaluate_attempt",
            "eligible": d239_eligible,
            "reasons": list(d239.get("reasons", [])),
            "close_digest": d239.get("close_digest"),
            "artifact_digest": d239.get("artifact_digest"),
        },
        "binding": ids,
        "binding_matches_evidence": bound,
        "observer_open_ordinal": open_seq,
        "observer_close_ordinal": close_seq,
        "observer_close_count": len(matching_close),
        "observer_record_count": len(records),
        "observer_ledger_errors": list(ledger_errors),
        "md7_compatible_predicate": {
            "pins": pins,
            "observer_gate": md7_gate,
            "full_entry_predicate": MD7_FULL_REFUSAL,
        },
    }


def _bind_enrichment(client_receipt: dict[str, Any], enrichment: dict[str, Any]
                     ) -> tuple[bool, list[str]]:
    """Bind synthetic enrichment to what the SSE client actually observed."""
    reasons: list[str] = []
    counts = client_receipt.get("counts")
    visible = client_receipt.get("visible", {})
    if not isinstance(counts, dict):
        reasons.append("client_counts_absent_for_binding")
        return False, reasons
    geo_key = "cold_geometry" if counts.get("cached_tokens") == 0 else "cached_geometry"
    geo = enrichment.get(geo_key)
    if not isinstance(geo, dict):
        reasons.append("missing_" + geo_key)
    else:
        expected = {
            "prompt_tokens": counts.get("prompt_tokens"),
            "cached_tokens": counts.get("cached_tokens"),
            "output_tokens": counts.get("completion_tokens"),
            "finish_reason": client_receipt.get("finish_reason"),
        }
        for key, value in expected.items():
            if geo.get(key) != value:
                reasons.append("enrichment_%s_%s_mismatch" % (geo_key, key))
    output = enrichment.get("output")
    if not isinstance(output, dict):
        reasons.append("enrichment_output_absent")
    else:
        if output.get("reasoning_text") != visible.get("reasoning_text"):
            reasons.append("enrichment_reasoning_text_mismatch")
        if output.get("content_text") != visible.get("content_text"):
            reasons.append("enrichment_content_text_mismatch")
        client_tools = [(t["index"], t["name"], t["arguments"])
                        for t in visible.get("tool_calls", [])]
        if client_tools:
            reasons.append("enrichment_tool_calls_not_bound")
    delivery = enrichment.get("delivery")
    times = client_receipt.get("attestation", {}).get(
        "first_reasoning_visible_time", {}).get("client_receipt_times_ns", {})
    if not isinstance(delivery, dict):
        reasons.append("enrichment_delivery_absent")
    else:
        if times.get("first_reasoning") is not None and \
                delivery.get("first_reasoning_ns") != times.get("first_reasoning"):
            reasons.append("enrichment_first_reasoning_time_mismatch")
        if times.get("first_visible") is not None and \
                delivery.get("first_visible_ns") != times.get("first_visible"):
            reasons.append("enrichment_first_visible_time_mismatch")
        done_ns = times.get("done")
        if _is_int(done_ns) and _is_int(delivery.get("completion_ns")) and \
                delivery["completion_ns"] < done_ns:
            reasons.append("enrichment_completion_before_client_done")
    return not reasons, reasons


def _enrichment_block(client_receipt: dict[str, Any], observer_eligible: bool,
                      observer_close_digest: str | None,
                      enrichment: dict[str, Any] | None) -> dict[str, Any]:
    if enrichment is None:
        return {
            "invoked": False,
            "eligible": False,
            "reasons": ["no_synthetic_enrichment"],
            "extra_recorder_receipt": None,
            "binding_reasons": [],
        }
    enr = copy.deepcopy(enrichment)
    # Never accept an observer string as proof: override with the actual predicate.
    enr["observer_close"] = {
        "closed": bool(observer_eligible),
        "receipt_id": observer_close_digest,
        "source": "d239_observer_ledger",
    }
    extra_receipt = S.evaluate_extra_recorder(enr)
    binding_ok, binding_reasons = _bind_enrichment(client_receipt, enr)
    reasons = list(binding_reasons)
    if extra_receipt.get("requested_decision") != "ELIGIBLE_SYNTHETIC_ONLY":
        reasons.extend("extra_recorder: " + r
                       for r in extra_receipt.get("absence_reasons", []))
    if not observer_eligible:
        reasons.append("observer_close_not_eligible")
    eligible = (extra_receipt.get("requested_decision") == "ELIGIBLE_SYNTHETIC_ONLY"
                and binding_ok and observer_eligible)
    return {
        "invoked": True,
        "eligible": eligible,
        "reasons": reasons,
        "extra_recorder_receipt": {
            "terminal_state": extra_receipt.get("terminal_state"),
            "requested_decision": extra_receipt.get("requested_decision"),
            "decision_reasons": extra_receipt.get("decision_reasons"),
            "absence_reasons": extra_receipt.get("absence_reasons"),
            "terminal_conditions": extra_receipt.get("terminal_conditions"),
            "attestation": extra_receipt.get("attestation"),
            "claims": extra_receipt.get("claims"),
        },
        "binding_reasons": binding_reasons,
    }


def evaluate_joined_receipt(receipt_ordinal: Any, chunks: list[dict[str, Any]],
                            headers: dict[str, str] | None = None,
                            request_meta: dict[str, Any] | None = None, *,
                            observer: dict[str, Any] | None = None,
                            enrichment: dict[str, Any] | None = None) -> dict[str, Any]:
    """Produce one synthetic source-bound joined client receipt (L2 only)."""
    client_receipt = S.evaluate_sse_stream(chunks, headers, request_meta)
    ordinal_valid = _is_int(receipt_ordinal) and receipt_ordinal >= 1
    client_evidence = _client_evidence(client_receipt)
    observer_block = _observer_block(client_receipt, receipt_ordinal if ordinal_valid
                                     else 0, observer)
    observer_eligible = bool(observer_block.get("eligible"))
    close_digest = None
    if isinstance(observer_block.get("d239_predicate"), dict):
        close_digest = observer_block["d239_predicate"].get("close_digest")
    enrichment_block = _enrichment_block(client_receipt, observer_eligible,
                                         close_digest, enrichment)

    reasons: list[str] = []
    if not ordinal_valid:
        reasons.append("invalid_receipt_ordinal")
    terminal = client_receipt.get("terminal_state")
    conditions = client_receipt.get("terminal_conditions", {})
    required_conditions = [k for k in conditions if k.startswith("C")
                           and int(k[1:3]) <= 11]
    if terminal != "COMPLETE":
        reasons.append("client_terminal_state:" + str(terminal))
        reasons.extend("client:" + r for r in client_receipt.get("decision_reasons", []))
    for key in required_conditions:
        if not conditions.get(key):
            reasons.append("client_condition_false:" + key)
    if not observer_eligible:
        reasons.extend("observer:" + r for r in observer_block.get("reasons", []))
    if not enrichment_block.get("eligible"):
        reasons.extend("enrichment:" + r for r in enrichment_block.get("reasons", []))

    eligible = (ordinal_valid and terminal == "COMPLETE"
                and all(conditions.get(k) for k in required_conditions)
                and observer_eligible and bool(enrichment_block.get("eligible")))
    if eligible:
        verdict = "ELIGIBLE_SYNTHETIC_JOINED_ONLY"
        decision_reasons = ["all_required_client_observer_enrichment_evidence_present"]
    elif not ordinal_valid:
        verdict = "DENY_INVALID_RECEIPT_ORDINAL"
        decision_reasons = reasons
    elif terminal != "COMPLETE":
        verdict = "DENY_CLIENT_" + str(terminal)
        decision_reasons = reasons
    elif not observer_block.get("invoked"):
        verdict = "DENY_NO_OBSERVER_CLOSE"
        decision_reasons = reasons
    elif not observer_eligible:
        verdict = "DENY_OBSERVER_INELIGIBLE"
        decision_reasons = reasons
    else:
        verdict = "DENY_INSUFFICIENT_JOINED_EVIDENCE"
        decision_reasons = reasons

    client_only_refusal = {
        "verdict": "DENY_CLIENT_ONLY_INSUFFICIENT_OBSERVABLE",
        "reason": "existing client SSE cannot attest rank, physical prefix or resumed callback",
        "classes": {
            name: {
                "absence_reasons": cls["absence_reasons"],
                "necessary_existing_source_field": cls["necessary_existing_source_field"],
            }
            for name, cls in client_evidence["evidence_classes"].items()
        },
    }
    refusal = None
    if not eligible:
        needed = []
        for name in ("rank_identity", "physical_prefix", "resumed_callback"):
            cls = client_evidence["evidence_classes"][name]
            if cls["status"] not in ("ATTESTED_SYNTHETIC",):
                needed.append({
                    "class": name,
                    "status": cls["status"],
                    "necessary_existing_source_field":
                        cls["necessary_existing_source_field"],
                })
        refusal = {
            "verdict": verdict,
            "reasons": list(dict.fromkeys(decision_reasons))[:24],
            "missing_evidence": needed,
        }
    return {
        "schema": SCHEMA,
        "claims": dict(CLAIMS),
        "receipt_ordinal": receipt_ordinal,
        "receipt_ordinal_valid": ordinal_valid,
        "verdict": verdict,
        "requested_decision": verdict,
        "decision_reasons": list(dict.fromkeys(decision_reasons))[:24],
        "client_receipt_digest": client_receipt_digest(
            receipt_ordinal if ordinal_valid else 0, client_receipt),
        "client": client_evidence,
        "observer": observer_block,
        "enrichment": enrichment_block,
        "client_only_refusal": client_only_refusal,
        "refusal": refusal,
    }


def evaluate_joined_pair(first: dict[str, Any], second: dict[str, Any]) -> dict[str, Any]:
    """Check the first cold receipt and cached followup receipt order.

    Inputs are joined receipts produced by evaluate_joined_receipt. Reversing the
    receipt ordinals or cold/cached geometry order is denied, not normalized.
    """
    reasons: list[str] = []
    if first.get("verdict") != "ELIGIBLE_SYNTHETIC_JOINED_ONLY":
        reasons.append("first_receipt_not_eligible")
    if second.get("verdict") != "ELIGIBLE_SYNTHETIC_JOINED_ONLY":
        reasons.append("second_receipt_not_eligible")
    o1 = first.get("receipt_ordinal")
    o2 = second.get("receipt_ordinal")
    if not (_is_int(o1) and _is_int(o2)):
        reasons.append("invalid_receipt_ordinal")
    elif o1 == o2:
        reasons.append("duplicate_receipt_ordinal")
    elif o1 > o2:
        reasons.append("receipt_ordinal_order_reversed")
    elif (o1, o2) != (1, 2):
        reasons.append("unexpected_receipt_ordinal_order")
    c1 = first.get("client", {}).get("completion", {}).get("counts") or {}
    c2 = second.get("client", {}).get("completion", {}).get("counts") or {}
    cached1 = c1.get("cached_tokens")
    cached2 = c2.get("cached_tokens")
    if cached1 is None or cached2 is None:
        reasons.append("geometry_counts_absent")
    elif cached1 > 0 and cached2 == 0:
        reasons.append("cold_followup_geometry_reversed")
    elif cached1 != 0:
        reasons.append("first_receipt_not_cold_uncached_claim")
    elif cached2 <= 0:
        reasons.append("followup_receipt_not_cached_claim")
    eligible = not reasons
    verdict = ("ELIGIBLE_SYNTHETIC_PAIR_ONLY" if eligible
               else "DENY_PAIR_ORDER_OR_EVIDENCE")
    return {
        "schema": PAIR_SCHEMA,
        "claims": dict(CLAIMS),
        "verdict": verdict,
        "requested_decision": verdict,
        "eligible": eligible,
        "reasons": reasons,
        "receipt_ordinals": [o1, o2],
        "cached_tokens_claims": [cached1, cached2],
        "geometry_order": ("cold_then_cached" if cached1 == 0 and
                           isinstance(cached2, int) and cached2 > 0 else "reversed_or_unknown"),
        "first_receipt_digest": first.get("client_receipt_digest"),
        "second_receipt_digest": second.get("client_receipt_digest"),
        "first_timing_order": first.get("client", {}).get(
            "local_timing", {}).get("reasoning_visible_order"),
        "second_timing_order": second.get("client", {}).get(
            "local_timing", {}).get("reasoning_visible_order"),
    }
