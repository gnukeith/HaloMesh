#!/usr/bin/env python3
"""HALO-13 Track B per-stream delivery analyzer (stdlib only).

Ingests three trace shapes and emits one canonical delivery record per stream
plus run-level aggregates, worst active rolling-10s windows and milestone
scores. It never fabricates a metric: anything not present in the input is
reported as null with the field named in ``missing`` and the corresponding
milestone criterion marked ``unverified``.

Inputs
------
* ``observed-*.jsonl`` (spellbreak-live-verify harness): start/phase/observation
  events. No per-token timestamps; visible events are not token counts.
* wave3 JSON (``*-steady-*.json``): per-case ``stream_results`` summaries and
  the harness ``rolling_10s`` proxy (SSE chunks expanded to usage tokens).
* canonical ``delivery-trace/1`` JSONL: per-token committed timestamps, stream
  enqueue/arrival times and stream end, enabling exact rolling windows.
* ``fw1-trace.jsonl`` matched-pair adapter: pairs rows across arms by exact
  ``prompt_token_ids`` and emits ``divergence-record/1`` objects.

Rolling-10s semantics match lab/rolling-155v4/rolling_core_v4.py: the exact
minimum committed-token count over half-open integer-nanosecond windows
``[a, a + 10s)`` with ``a`` in ``[first_token_ns, last_token_ns - 10s]``.
A stream whose active span is shorter than 10s has no eligible window.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from bisect import bisect_left
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence

WINDOW_NS = 10_000_000_000
THRESHOLD_TOKENS = 400
FLOOR_TOK_S = 20.0
TARGET_TOK_S = 25.0
AGGREGATE_TOK_S = 40.0

SCHEMA_RUN = "delivery-record/1"
SCHEMA_TRACE = "delivery-trace/1"
SCHEMA_DIVERGENCE = "divergence-record/1"

ARM_LABELS = {
    "stock": "stock_b8_steady",
    "max3": "cand_c_v4b_steady_max3",
    "max8": "cand_c_v4b_steady_max8",
}

DRAFT_SOURCES = ("OFF", "SUFFIX", "TEMPLATE", "POOL", "DSPINE2", "DSPARK", "DFLY")

SUFFIX_STORE_NOTE = (
    "gateway-shared, scope-keyed suffix speculator store (control-plane/src/ffi.rs:2647-2712) "
    "is fed by emitted tokens from every slot in the scope; 0 cached tokens does NOT guarantee "
    "equal draft history across arms or repeats. Matched concurrent tests must pin or clear the "
    "store between arms/repeats or record it as a control variable."
)


def default_controls(suffix_store_state: str = "unknown") -> dict[str, Any]:
    return {
        "suffix_store": {
            "state": suffix_store_state,
            "pinned": True if suffix_store_state == "pinned" else (False if suffix_store_state in ("unpinned", "cleared") else None),
            "note": SUFFIX_STORE_NOTE,
        }
    }


def _is_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _ms(ns: Any) -> float | None:
    if isinstance(ns, (int, float)) and not isinstance(ns, bool):
        return float(ns) / 1e6
    return None


def _s(ns: Any) -> float | None:
    if isinstance(ns, (int, float)) and not isinstance(ns, bool):
        return float(ns) / 1e9
    return None


def _ratio(num: Any, den: Any) -> float | None:
    if not isinstance(num, (int, float)) or isinstance(num, bool):
        return None
    if not isinstance(den, (int, float)) or isinstance(den, bool):
        return None
    if den <= 0:
        return None
    return float(num) / float(den)


def nearest_rank_percentile(values: Sequence[int], percentile: int) -> int | None:
    """Nearest-rank percentile (same convention as rolling_core_v4.py)."""
    if not values:
        return None
    order = sorted(values)
    rank = (percentile * len(order) + 99) // 100
    if rank < 1:
        rank = 1
    return order[rank - 1]


def itl_stats_ms(itl_ns: Sequence[int]) -> dict[str, Any] | None:
    if not itl_ns:
        return None
    return {
        "n": len(itl_ns),
        "p50_ms": nearest_rank_percentile(itl_ns, 50) / 1e6,
        "p95_ms": nearest_rank_percentile(itl_ns, 95) / 1e6,
        "p99_ms": nearest_rank_percentile(itl_ns, 99) / 1e6,
        "max_ms": max(itl_ns) / 1e6,
    }


def rolling_window_min(
    timestamps_ns: Sequence[int],
    start_ns: int,
    end_ns: int,
    window_ns: int = WINDOW_NS,
) -> dict[str, Any] | None:
    """Exact minimum count in any half-open window [a, a + W), a in [start, end-W].

    Returns None when the span is shorter than one window. Otherwise returns a
    dict with the minimum token count, the window start/end (ns) and tok_s.
    """
    valid = sorted(
        int(t)
        for t in timestamps_ns
        if _is_int(t) and start_ns <= t <= end_ns
    )
    if end_ns - start_ns < window_ns:
        return None
    last_start = end_ns - window_ns
    candidates = [start_ns]
    candidates.extend(t + 1 for t in valid if t + 1 <= last_start)
    best_count: int | None = None
    best_start = start_ns
    for a in candidates:
        lo = bisect_left(valid, a)
        hi = bisect_left(valid, a + window_ns)
        count = hi - lo
        if best_count is None or count < best_count:
            best_count = count
            best_start = a
    assert best_count is not None
    return {
        "eligible": True,
        "tokens": best_count,
        "start_ns": best_start,
        "end_ns": best_start + window_ns,
        "tok_s": best_count / (window_ns / 1e9),
    }


def finalize_stream(base: Mapping[str, Any]) -> dict[str, Any]:
    """Turn an adapter-normalized stream dict into a delivery record."""
    stream_id = base["stream_id"]
    arm = base.get("arm")
    evidence = base.get("evidence", "summary-only")

    prompt_tokens = base.get("prompt_tokens")
    completion_tokens = base.get("completion_tokens")
    finish_reason = base.get("finish_reason")

    enqueued_ns = base.get("enqueued_ns")
    arrival_ns = base.get("arrival_ns")
    request_sent_ns = base.get("request_sent_ns")
    first_token_ns = base.get("first_token_ns")
    last_token_ns = base.get("last_token_ns")
    done_ns = base.get("done_ns")
    eof_ns = base.get("eof_ns")
    token_times = base.get("token_times_ns")
    if token_times is not None:
        token_times = sorted(int(t) for t in token_times)

    client_first_visible_ns = base.get("client_first_visible_ns")
    client_last_visible_ns = base.get("client_last_visible_ns")
    client_done_ns = base.get("client_done_ns")
    client_eof_ns = base.get("client_eof_ns")

    missing: list[str] = []

    # Derive token-boundary times from canonical token timestamps if present.
    if token_times:
        if first_token_ns is None:
            first_token_ns = token_times[0]
        if last_token_ns is None:
            last_token_ns = token_times[-1]
        if completion_tokens is None:
            completion_tokens = len(token_times)
    # Queued TTFT: prefer explicit enqueue -> first token; then arrival -> first
    # token; then client-observed send -> first visible; then reported ttft_ms.
    queued_ttft_ms: float | None = None
    queued_ttft_basis: str | None = None
    enqueue_to_first_token_ms: float | None = None
    arrival_to_first_token_ms: float | None = None
    client_ttft_ms: float | None = None
    if first_token_ns is not None and enqueued_ns is not None:
        enqueue_to_first_token_ms = _ms(first_token_ns - enqueued_ns)
        queued_ttft_ms = enqueue_to_first_token_ms
        queued_ttft_basis = "enqueue_to_first_token"
    if first_token_ns is not None and arrival_ns is not None:
        arrival_to_first_token_ms = _ms(first_token_ns - arrival_ns)
        if queued_ttft_ms is None:
            queued_ttft_ms = arrival_to_first_token_ms
            queued_ttft_basis = "arrival_to_first_token"
    if client_first_visible_ns is not None:
        client_ttft_ms = _ms(client_first_visible_ns)
        if queued_ttft_ms is None:
            queued_ttft_ms = client_ttft_ms
            queued_ttft_basis = "client_send_to_first_visible"
    reported_ttft_ms = base.get("reported_ttft_ms")
    if queued_ttft_ms is None and reported_ttft_ms is not None:
        queued_ttft_ms = float(reported_ttft_ms)
        queued_ttft_basis = "reported_ttft_ms"
    if enqueued_ns is None:
        missing.append("enqueue_timestamp")
    if queued_ttft_ms is None:
        missing.append("queued_ttft_ms")

    # Decode span / rate. Convention (matches wave3 harness): the first token is
    # attributed to TTFT, so decode rate = (completion_tokens - 1) / span where
    # span is first-token -> last-token (or client visible span when exact token
    # timestamps are absent). A harness-reported decode_tok_s takes precedence.
    decode_span_s: float | None = None
    decode_rate_basis: str | None = None
    decode_tok_s: float | None = None
    decode_tokens = (completion_tokens - 1) if isinstance(completion_tokens, int) and completion_tokens >= 1 else None
    if first_token_ns is not None and last_token_ns is not None and last_token_ns > first_token_ns:
        decode_span_s = _s(last_token_ns - first_token_ns)
        decode_tok_s = _ratio(decode_tokens, decode_span_s)
        if decode_tok_s is not None:
            decode_rate_basis = "token_timestamps"
    elif (
        client_first_visible_ns is not None
        and client_eof_ns is not None
        and client_eof_ns > client_first_visible_ns
    ):
        decode_span_s = _s(client_eof_ns - client_first_visible_ns)
        decode_tok_s = _ratio(decode_tokens, decode_span_s)
        if decode_tok_s is not None:
            decode_rate_basis = "client_visible_span_approx"
    reported_decode_tok_s = base.get("reported_decode_tok_s")
    if reported_decode_tok_s is not None:
        decode_tok_s = float(reported_decode_tok_s)
        decode_rate_basis = "reported_decode_tok_s"
        if decode_span_s is None and isinstance(decode_tokens, int) and decode_tok_s > 0:
            decode_span_s = decode_tokens / decode_tok_s
    if decode_tok_s is None:
        missing.append("decode_tok_s")

    # Average rate over the whole request (enqueue/arrival/client send -> eof).
    avg_tok_s: float | None = None
    avg_rate_basis: str | None = None
    if enqueued_ns is not None and eof_ns is not None and eof_ns > enqueued_ns:
        avg_tok_s = _ratio(completion_tokens, _s(eof_ns - enqueued_ns))
        avg_rate_basis = "enqueue_to_eof"
    elif arrival_ns is not None and eof_ns is not None and eof_ns > arrival_ns:
        avg_tok_s = _ratio(completion_tokens, _s(eof_ns - arrival_ns))
        avg_rate_basis = "arrival_to_eof"
    elif client_eof_ns is not None and client_eof_ns > 0:
        avg_tok_s = _ratio(completion_tokens, _s(client_eof_ns))
        avg_rate_basis = "client_send_to_eof"
    client_tps = base.get("client_completion_tokens_per_s")
    if avg_tok_s is None and client_tps is not None:
        avg_tok_s = float(client_tps)
        avg_rate_basis = "client_reported"

    # Per-token ITL (only from real token timestamps).
    itl_ms: dict[str, Any] | None = None
    if token_times and len(token_times) >= 2:
        diffs = [b - a for a, b in zip(token_times, token_times[1:])]
        itl_ms = itl_stats_ms(diffs)
    elif base.get("reported_itl"):
        itl_ms = dict(base["reported_itl"])
        itl_ms.setdefault("evidence", "reported_summary")
    if itl_ms is None:
        missing.append("per_token_itl")

    # Client-visible gaps (observed harness reports gaps between visible events).
    gaps: dict[str, Any] | None = None
    if base.get("reported_gaps"):
        gaps = dict(base["reported_gaps"])

    # Rolling 10s window.
    rolling_10s: dict[str, Any]
    if token_times:
        start_ns = first_token_ns if first_token_ns is not None else token_times[0]
        end_ns = last_token_ns if last_token_ns is not None else token_times[-1]
        win = rolling_window_min(token_times, start_ns, end_ns, WINDOW_NS)
        if win is None:
            rolling_10s = {
                "evidence": "exact",
                "eligible": False,
                "worst": None,
                "threshold_400_passed": None,
                "reason": "active_span_lt_window",
            }
            missing.append("rolling_10s_committed_window")
        else:
            rolling_10s = {
                "evidence": "exact",
                "eligible": True,
                "worst": {
                    "tokens": win["tokens"],
                    "tok_s": win["tok_s"],
                    "start_ns": win["start_ns"],
                    "end_ns": win["end_ns"],
                    "start_s_rel": _s(win["start_ns"] - start_ns),
                    "end_s_rel": _s(win["end_ns"] - start_ns),
                },
                "threshold_400_passed": win["tokens"] >= THRESHOLD_TOKENS,
            }
    elif base.get("reported_rolling_10s"):
        proxy = dict(base["reported_rolling_10s"])
        proxy.setdefault("evidence", "proxy")
        worst = proxy.get("worst")
        passed = proxy.get("threshold_400_passed")
        if passed is None and isinstance(worst, Mapping) and worst.get("tokens") is not None:
            passed = worst["tokens"] >= THRESHOLD_TOKENS
        proxy["threshold_400_passed"] = passed
        rolling_10s = proxy
        missing.append("exact_rolling_10s_committed_window")
    else:
        rolling_10s = {
            "evidence": "unavailable",
            "eligible": None,
            "worst": None,
            "threshold_400_passed": None,
            "reason": "no_per_token_timestamps",
        }
        missing.append("rolling_10s_committed_window")
        missing.append("exact_rolling_10s_committed_window")
    if not token_times:
        missing.append("token_timestamps")

    record: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "stream_id": stream_id,
        "arm": arm,
        "evidence": evidence,
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "finish_reason": finish_reason,
        "timestamps_ns": {
            "enqueued": enqueued_ns,
            "arrival": arrival_ns,
            "request_sent": request_sent_ns,
            "first_token": first_token_ns,
            "last_token": last_token_ns,
            "done": done_ns,
            "eof": eof_ns,
        },
        "client_times_ns": {
            "first_visible": client_first_visible_ns,
            "last_visible": client_last_visible_ns,
            "done": client_done_ns,
            "eof": client_eof_ns,
        }
        if any(v is not None for v in (client_first_visible_ns, client_last_visible_ns, client_done_ns, client_eof_ns))
        else None,
        "queued_ttft_ms": queued_ttft_ms,
        "queued_ttft_basis": queued_ttft_basis,
        "enqueue_to_first_token_ms": enqueue_to_first_token_ms,
        "arrival_to_first_token_ms": arrival_to_first_token_ms,
        "client_first_visible_ms": client_ttft_ms,
        "decode_span_s": decode_span_s,
        "decode_tok_s": decode_tok_s,
        "decode_rate_basis": decode_rate_basis,
        "avg_tok_s": avg_tok_s,
        "avg_rate_basis": avg_rate_basis,
        "itl_ms": itl_ms,
        "gaps": gaps,
        "rolling_10s": rolling_10s,
        "missing": sorted(set(missing)),
        "extras": dict(base.get("extras") or {}),
    }
    return record


def _criterion(status: str, detail: str) -> dict[str, str]:
    return {"status": status, "detail": detail}


def score_milestones(
    streams: Sequence[Mapping[str, Any]],
    aggregate_tok_s: float | None,
) -> dict[str, Any]:
    """Score >=20-25 tok/s per session and >=40 tok/s + >=400 tok/10s at 8 sessions.

    Criteria are passed/failed/unverified. ``overall`` is ``full`` only when
    aggregate >= 40 tok/s and every stream's worst 10s committed window >= 400.
    """
    rates = [s.get("decode_tok_s") for s in streams]
    if not streams:
        floor = _criterion("unverified", "no streams")
        target = _criterion("unverified", "no streams")
    elif any(r is None for r in rates):
        missing_ids = [s.get("stream_id") for s, r in zip(streams, rates) if r is None]
        floor = _criterion("unverified", f"missing decode rate for {missing_ids}")
        target = _criterion("unverified", f"missing decode rate for {missing_ids}")
    else:
        slowest = min(rates)
        floor = _criterion(
            "passed" if slowest >= FLOOR_TOK_S else "failed",
            f"slowest stream {slowest:.2f} tok/s vs floor {FLOOR_TOK_S:g}",
        )
        target = _criterion(
            "passed" if slowest >= TARGET_TOK_S else "failed",
            f"slowest stream {slowest:.2f} tok/s vs target {TARGET_TOK_S:g}",
        )
    if aggregate_tok_s is None:
        agg = _criterion("unverified", "aggregate tok/s unavailable")
    else:
        agg = _criterion(
            "passed" if aggregate_tok_s >= AGGREGATE_TOK_S else "failed",
            f"aggregate {aggregate_tok_s:.2f} tok/s vs {AGGREGATE_TOK_S:g}",
        )
    rolling_states: list[tuple[str, Any]] = []
    for s in streams:
        r = s.get("rolling_10s") or {}
        rolling_states.append((s.get("stream_id"), r.get("threshold_400_passed")))
    if not streams:
        rolling = _criterion("unverified", "no streams")
    elif any(p is None for _, p in rolling_states):
        lacking = [sid for sid, p in rolling_states if p is None]
        rolling = _criterion("unverified", f"rolling-10s window unavailable for {lacking}")
    elif all(bool(p) for _, p in rolling_states):
        rolling = _criterion("passed", f"all {len(streams)} streams >= {THRESHOLD_TOKENS} committed tokens per 10s window")
    else:
        failing = [sid for sid, p in rolling_states if not p]
        rolling = _criterion("failed", f"worst rolling-10s below {THRESHOLD_TOKENS} tokens on {failing}")

    if agg["status"] == "passed" and rolling["status"] == "passed":
        overall = "full"
    elif target["status"] == "passed" and agg["status"] == "passed":
        overall = "target25"
    elif floor["status"] == "passed":
        overall = "floor20"
    elif floor["status"] == "failed":
        overall = "below"
    else:
        overall = "unverified"
    return {
        "per_session_floor_20": floor,
        "per_session_target_25": target,
        "aggregate_40": agg,
        "rolling_10s_400_every_stream": rolling,
        "overall": overall,
        "full_certified": overall == "full",
    }


def finalize_run(
    run_id: str,
    arm: str | None,
    streams: Sequence[Mapping[str, Any]],
    *,
    reported: Mapping[str, Any] | None = None,
    extras: Mapping[str, Any] | None = None,
    controls: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Aggregate finalized stream records into a run delivery record."""
    rates = [s.get("decode_tok_s") for s in streams]
    known_rates = [r for r in rates if r is not None]
    slowest = min(known_rates) if known_rates else None
    median = None
    if known_rates:
        ordered = sorted(known_rates)
        mid = len(ordered) // 2
        median = ordered[mid] if len(ordered) % 2 else (ordered[mid - 1] + ordered[mid]) / 2.0

    # Aggregate rate: prefer absolute wall span (wave3), then enqueue/eof span
    # across all streams, then sum of per-stream averages, then reported value.
    abs_starts = [s.get("extras", {}).get("abs_start_ns") for s in streams]
    abs_ends = [s.get("extras", {}).get("abs_end_ns") for s in streams]
    total_tokens = None
    if all(isinstance(s.get("completion_tokens"), int) for s in streams) and streams:
        total_tokens = sum(s["completion_tokens"] for s in streams)
    aggregate_tok_s: float | None = None
    aggregate_basis: str | None = None
    if streams and all(_is_int(x) for x in abs_starts) and all(_is_int(x) for x in abs_ends) and total_tokens is not None:
        span = max(abs_ends) - min(abs_starts)
        if span > 0:
            aggregate_tok_s = total_tokens / (span / 1e9)
            aggregate_basis = "wall_clock_span"
    if aggregate_tok_s is None and streams and all(s.get("timestamps_ns", {}).get("enqueued") is not None for s in streams) and all(
        s.get("timestamps_ns", {}).get("eof") is not None for s in streams
    ) and total_tokens is not None:
        start = min(s["timestamps_ns"]["enqueued"] for s in streams)
        end = max(s["timestamps_ns"]["eof"] for s in streams)
        aggregate_tok_s = _ratio(total_tokens, _s(end - start))
        aggregate_basis = "enqueue_to_eof_span"
    if aggregate_tok_s is None and streams and all(s.get("avg_tok_s") is not None for s in streams):
        aggregate_tok_s = sum(float(s["avg_tok_s"]) for s in streams)
        aggregate_basis = "sum_stream_avg"
    if aggregate_tok_s is None and reported and reported.get("aggregate_tok_s") is not None:
        aggregate_tok_s = float(reported["aggregate_tok_s"])
        aggregate_basis = "reported"
    if aggregate_tok_s is None:
        aggregate_tok_s = sum(known_rates) if known_rates else None
        if aggregate_tok_s is not None:
            aggregate_basis = "sum_stream_decode_rates"

    # Worst active rolling-10s window across streams = minimum over streams of
    # each stream's worst window (the weakest stream's worst window).
    windows: list[dict[str, Any]] = []
    for s in streams:
        r = s.get("rolling_10s") or {}
        w = r.get("worst")
        if isinstance(w, Mapping) and w.get("tokens") is not None:
            windows.append(
                {
                    "stream_id": s["stream_id"],
                    "tokens": w["tokens"],
                    "tok_s": w.get("tok_s"),
                    "start_ns": w.get("start_ns"),
                    "end_ns": w.get("end_ns"),
                    "start_s_rel": w.get("start_s_rel"),
                    "end_s_rel": w.get("end_s_rel"),
                    "witness_offset_s": w.get("witness_offset_s"),
                    "evidence": r.get("evidence"),
                }
            )
    if windows:
        worst = min(windows, key=lambda w: w["tokens"])
        evidences = sorted({w["evidence"] for w in windows if w.get("evidence")})
        worst_active_rolling_10s = {
            "stream_id": worst["stream_id"],
            "tokens": worst["tokens"],
            "tok_s": worst["tok_s"],
            "start_ns": worst["start_ns"],
            "end_ns": worst["end_ns"],
            "start_s_rel": worst["start_s_rel"],
            "end_s_rel": worst["end_s_rel"],
            "witness_offset_s": worst["witness_offset_s"],
            "evidence": "exact" if evidences == ["exact"] else ("proxy" if "proxy" in evidences else "mixed"),
            "per_stream_evidence": evidences,
            "streams_with_window": len(windows),
            "threshold_400_passed": worst["tokens"] >= THRESHOLD_TOKENS,
        }
    else:
        worst_active_rolling_10s = {
            "stream_id": None,
            "tokens": None,
            "tok_s": None,
            "start_ns": None,
            "end_ns": None,
            "evidence": "unavailable",
            "streams_with_window": 0,
            "threshold_400_passed": None,
        }

    milestones = score_milestones(streams, aggregate_tok_s)
    missing_streams = {s["stream_id"]: s["missing"] for s in streams if s.get("missing")}
    record: dict[str, Any] = {
        "schema": SCHEMA_RUN,
        "kind": "run",
        "run_id": run_id,
        "arm": arm,
        "stream_count": len(streams),
        "total_completion_tokens": total_tokens,
        "aggregate_tok_s": aggregate_tok_s,
        "aggregate_basis": aggregate_basis,
        "slowest_stream_tok_s": slowest,
        "median_stream_tok_s": median,
        "per_stream_tok_s": rates,
        "streams_missing_rate": sum(1 for r in rates if r is None),
        "worst_active_rolling_10s": worst_active_rolling_10s,
        "milestones": milestones,
        "missing_by_stream": missing_streams,
        "controls": dict(controls) if controls is not None else default_controls(),
        "reported": dict(reported) if reported else None,
        "extras": dict(extras or {}),
        "streams": list(streams),
    }
    return record


# ---------------------------------------------------------------------------
# Adapters
# ---------------------------------------------------------------------------


def load_canonical(path: str | Path) -> list[dict[str, Any]]:
    """Parse a canonical delivery-trace/1 JSONL file into run records."""
    path = Path(path)
    run_meta: dict[str, Any] = {}
    streams: dict[str, dict[str, Any]] = {}
    order: list[str] = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            ev = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
        if not isinstance(ev, dict):
            raise ValueError(f"{path}:{lineno}: event must be a JSON object")
        etype = ev.get("type") or ev.get("event")
        if etype == "run_start":
            run_meta = dict(ev)
        elif etype == "stream_start":
            sid = ev.get("stream_id") or ev.get("stream")
            if not sid:
                raise ValueError(f"{path}:{lineno}: stream_start missing stream_id")
            streams[sid] = {
                "stream_id": sid,
                "arm": ev.get("arm", run_meta.get("arm")),
                "evidence": "token-timestamps",
                "prompt_tokens": ev.get("prompt_tokens"),
                "enqueued_ns": ev.get("enqueued_ns"),
                "arrival_ns": ev.get("arrival_ns"),
                "request_sent_ns": ev.get("request_sent_ns"),
                "token_times_ns": [],
                "extras": dict(ev.get("meta") or {}),
            }
            order.append(sid)
        elif etype == "token":
            sid = ev.get("stream_id") or ev.get("stream")
            if sid not in streams:
                raise ValueError(f"{path}:{lineno}: token for unknown stream {sid!r}")
            t_ns = ev.get("t_ns", ev.get("ts_ns"))
            if not _is_int(t_ns):
                raise ValueError(f"{path}:{lineno}: token t_ns must be integer ns")
            committed = ev.get("committed", True)
            st = streams[sid]
            if committed:
                st["token_times_ns"].append(t_ns)
                st["_last_committed_ns"] = max(t_ns, st.get("_last_committed_ns", t_ns))
                if st.get("_first_committed_ns") is None or t_ns < st["_first_committed_ns"]:
                    st["_first_committed_ns"] = t_ns
            else:
                st["extras"].setdefault("non_committed_token_events", 0)
                st["extras"]["non_committed_token_events"] += 1
        elif etype == "stream_end":
            sid = ev.get("stream_id") or ev.get("stream")
            if sid not in streams:
                raise ValueError(f"{path}:{lineno}: stream_end for unknown stream {sid!r}")
            st = streams[sid]
            st["done_ns"] = ev.get("done_ns")
            st["eof_ns"] = ev.get("eof_ns")
            st["finish_reason"] = ev.get("finish_reason")
            if ev.get("completion_tokens") is not None:
                st["_usage_tokens"] = ev["completion_tokens"]
                st["completion_tokens"] = ev["completion_tokens"]
            st["extras"].setdefault("stream_status", ev.get("status"))
        else:
            # Ignore unknown event types but keep them visible.
            run_meta.setdefault("unknown_events", []).append(etype)
    if not streams:
        raise ValueError(f"{path}: no stream_start events found")
    records = []
    for sid in order:
        st = streams[sid]
        times = st.pop("token_times_ns")
        first = st.pop("_first_committed_ns", None)
        last = st.pop("_last_committed_ns", None)
        st.pop("_usage_tokens", None)
        st["token_times_ns"] = times if times else None
        if times:
            st["first_token_ns"] = first
            st["last_token_ns"] = last
        records.append(finalize_stream(st))
    run_id = run_meta.get("run_id", path.stem)
    reported = {k: run_meta[k] for k in ("aggregate_tok_s",) if k in run_meta} or None
    controls = dict(run_meta.get("controls") or {})
    if "suffix_store" not in controls:
        controls.update(default_controls("unknown"))
    return [
        finalize_run(
            run_id,
            run_meta.get("arm"),
            records,
            reported=reported,
            extras={"source": str(path), "trace_schema": run_meta.get("schema", SCHEMA_TRACE), "run_meta": run_meta},
            controls=controls,
        )
    ]


def load_observed(path: str | Path, suffix_store_state: str = "unknown") -> list[dict[str, Any]]:
    """Parse a spellbreak-live-verify observed-*.jsonl file (summary only)."""
    path = Path(path)
    events: list[dict[str, Any]] = []
    for lineno, line in enumerate(path.read_text().splitlines(), 1):
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc}") from exc
    starts = [e for e in events if e.get("event") == "start"]
    obs = [e for e in events if e.get("event") == "observation"]
    complete = next((e for e in events if e.get("event") == "complete"), None)
    if not obs:
        raise ValueError(f"{path}: no observation event found")
    start = starts[0] if starts else {}
    records: list[dict[str, Any]] = []
    for idx, o in enumerate(obs):
        gaps = o.get("gaps") or {}
        reported_gaps = None
        if gaps:
            reported_gaps = {
                "n": gaps.get("n"),
                "longest_ms": _ms(gaps.get("longest_ns")),
                "p50_ms": _ms(gaps.get("p50_ns")),
                "source": "visible_event_gaps",
            }
        base = {
            "stream_id": f"{path.name}:lane{o.get('lane', 0)}:{o.get('kind', 'unknown')}" + (f":{idx}" if idx else ""),
            "arm": start.get("target"),
            "evidence": "summary-only",
            "prompt_tokens": o.get("prompt_tokens"),
            "completion_tokens": o.get("completion_tokens"),
            "finish_reason": o.get("finish"),
            "client_first_visible_ns": o.get("first_visible_ns"),
            "client_last_visible_ns": o.get("last_visible_ns"),
            "client_done_ns": o.get("done_ns"),
            "client_eof_ns": o.get("eof_ns"),
            "client_completion_tokens_per_s": o.get("client_completion_tokens_per_s"),
            "reported_gaps": reported_gaps,
            "reported_rolling_10s": None,
            "extras": {
                "facts": o.get("facts"),
                "visible_events": o.get("visible_events"),
                "cached_tokens": o.get("cached"),
                "reasoning_tokens": o.get("reasoning"),
                "producer_decode_rate": o.get("producer_decode_rate"),
                "exact_token_parity": o.get("exact_token_parity"),
                "qualifies": o.get("qualifies"),
                "start": {
                    k: start.get(k)
                    for k in ("target", "draft", "prompt", "limit", "kind", "lane", "request_sha", "mono", "at")
                }
                if start
                else None,
                "source": str(path),
                "complete": complete.get("diagnostic_requests") if complete else None,
                "note": "visible_events != completion_tokens; client_first_visible_ns is relative to client send",
            },
        }
        records.append(finalize_stream(base))
    reported = {
        "aggregate_tok_s": None,
        "client_completion_tokens_per_s": records[0]["avg_tok_s"] if len(records) == 1 else None,
    }
    return [
        finalize_run(
            path.stem,
            start.get("target"),
            records,
            reported=reported,
            extras={"source": str(path), "trace_shape": "observed-jsonl", "start": start, "complete": complete},
            controls=default_controls(suffix_store_state),
        )
    ]


def load_wave3(
    path: str | Path,
    cases: Sequence[str] | None = None,
    suffix_store_state: str = "unknown",
) -> list[dict[str, Any]]:
    """Parse a wave3 arm JSON (cases -> stream_results + rolling_10s proxy)."""
    path = Path(path)
    data = json.loads(path.read_text())
    if not isinstance(data, dict) or "cases" not in data:
        raise ValueError(f"{path}: expected wave3 JSON with 'cases'")
    arm = data.get("arm", path.stem)
    runs: list[dict[str, Any]] = []
    case_names = [c for c in data["cases"] if not cases or c in cases]
    for case_name in case_names:
        case = data["cases"][case_name]
        stream_results = case.get("stream_results") or []
        rolling = case.get("rolling_10s") or []
        streams: list[dict[str, Any]] = []
        for i, sr in enumerate(stream_results):
            reported_itl = None
            if any(k in sr for k in ("itl_p50_ms", "itl_p95_ms", "itl_p99_ms", "max_gap_ms")):
                reported_itl = {
                    "n": None,
                    "p50_ms": sr.get("itl_p50_ms"),
                    "p95_ms": sr.get("itl_p95_ms"),
                    "p99_ms": sr.get("itl_p99_ms"),
                    "max_ms": sr.get("max_gap_ms"),
                    "evidence": "harness_summary",
                }
            proxy_rolling = None
            if i < len(rolling) and isinstance(rolling[i], dict):
                r = rolling[i]
                proxy_rolling = {
                    "evidence": "proxy",
                    "eligible": r.get("eligible_10s"),
                    "proxy_method": "harness_sse_chunk_expansion",
                    "duration_s": r.get("duration_s"),
                    "worst": {
                        "tokens": r.get("worst_10s_tokens"),
                        "tok_s": r.get("worst_10s_tok_s"),
                        "witness_offset_s": r.get("witness_offset_s"),
                        "start_s_rel": r.get("witness_offset_s"),
                        "end_s_rel": (r.get("witness_offset_s") + 10.0)
                        if isinstance(r.get("witness_offset_s"), (int, float))
                        else None,
                        "max_gap_ms": r.get("max_gap_ms"),
                    },
                    "threshold_400_passed": r.get("passed_400"),
                }
            ttft = sr.get("ttft_ms")
            first_sse = sr.get("first_sse_rel_ms", ttft)
            base = {
                "stream_id": f"{arm}/{case_name}/s{i}",
                "arm": arm,
                "evidence": "summary-proxy" if proxy_rolling else "summary-only",
                "prompt_tokens": sr.get("prompt_tokens"),
                "completion_tokens": sr.get("completion_tokens"),
                "finish_reason": sr.get("finish_reason"),
                "reported_ttft_ms": ttft,
                "reported_decode_tok_s": sr.get("decode_tok_s"),
                "reported_itl": reported_itl,
                "reported_gaps": {"max_gap_ms": sr.get("max_gap_ms"), "source": "harness_summary"}
                if sr.get("max_gap_ms") is not None
                else None,
                "reported_rolling_10s": proxy_rolling,
                "extras": {
                    "status": sr.get("status"),
                    "cached_tokens": sr.get("cached_tokens"),
                    "sse_chunks": sr.get("sse_chunks"),
                    "total_ms": sr.get("total_ms"),
                    "decode_s": sr.get("decode_s"),
                    "prefill_tok_s": sr.get("prefill_tok_s"),
                    "first_sse_rel_ms": sr.get("first_sse_rel_ms"),
                    "text_sha256": sr.get("text_sha256"),
                    "text_preview": sr.get("text_preview"),
                    "abs_start_ns": sr.get("t_start_ns"),
                    "abs_end_ns": sr.get("t_end_ns"),
                    "source": str(path),
                    "case": case_name,
                },
            }
            # Client-side visible span: ttft -> total wall time.
            if ttft is not None and sr.get("total_ms") is not None:
                base["client_first_visible_ns"] = float(ttft) * 1e6
                base["client_eof_ns"] = float(sr["total_ms"]) * 1e6
            streams.append(finalize_stream(base))
        reported_case = {
            k: case.get(k)
            for k in (
                "workload",
                "streams",
                "wall_s",
                "total_completion_tokens",
                "aggregate_tok_s",
                "sum_decode_tok_s",
                "per_stream_tok_s",
                "slowest_stream_tok_s",
                "median_stream_tok_s",
                "max_ttft_ms",
                "worst_itl_p99_ms",
                "worst_max_gap_ms",
                "rolling_10s",
                "min_rolling_10s_tok_s",
                "all_passed_400_in_10s",
            )
            if k in case
        }
        runs.append(
            finalize_run(
                f"{arm}/{case_name}",
                arm,
                streams,
                reported=reported_case,
                extras={
                    "source": str(path),
                    "model": data.get("model"),
                    "utc": data.get("utc"),
                    "case": case_name,
                    "workload": case.get("workload"),
                    "trace_shape": "wave3-json",
                },
                controls=default_controls(suffix_store_state),
            )
        )
    return runs


# ---------------------------------------------------------------------------
# fw1-trace matched-pair divergence adapter
# ---------------------------------------------------------------------------


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _prompt_sha256(ids: Sequence[int]) -> str:
    return _sha256_bytes(json.dumps(list(ids), separators=(",", ":")).encode())


def _iso_from_ms(ms: Any) -> str | None:
    if not isinstance(ms, (int, float)) or isinstance(ms, bool):
        return None
    return datetime.fromtimestamp(float(ms) / 1000.0, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def _stop_reason(finish_reason: Any) -> str:
    mapping = {"stop": "eos", "length": "max_tokens", "error": "error", "canceled": "canceled", "cancelled": "canceled"}
    if finish_reason is None:
        return "error"
    return mapping.get(str(finish_reason), "error")


def _row_text(row: Mapping[str, Any]) -> str | None:
    parts = []
    if isinstance(row.get("reasoning_content"), str) and row["reasoning_content"]:
        parts.append(row["reasoning_content"])
    if isinstance(row.get("content"), str) and row["content"]:
        parts.append(row["content"])
    return "".join(parts) if parts else None


def _load_fw1_rows(path: str | Path, row_slice: tuple[int, int] | None) -> tuple[list[dict[str, Any]], str]:
    p = Path(path)
    raw = p.read_bytes()
    rows = []
    for line in raw.decode().splitlines():
        line = line.strip()
        if line:
            rows.append(json.loads(line))
    if row_slice is not None:
        start, end = row_slice
        rows = rows[start:end]
    return rows, _sha256_bytes(raw)


def row_text_digest(row: Mapping[str, Any]) -> str:
    """Client text digest used by the wave3 harness: reasoning + separator + content."""
    text = (row.get("reasoning_content") or "") + "\n---\n" + (row.get("content") or "")
    return hashlib.sha256(text.encode()).hexdigest()


def load_case_digests(path: str | Path) -> dict[str, str]:
    """Map stream_result text_sha256 -> wave3 case name from an arm JSON."""
    data = json.loads(Path(path).read_text())
    mapping: dict[str, str] = {}
    for cname, case in (data.get("cases") or {}).items():
        for sr in case.get("stream_results") or []:
            digest = sr.get("text_sha256")
            if digest:
                mapping[digest] = cname
    return mapping


def _pair_rows(
    rows_a: Sequence[dict[str, Any]],
    rows_b: Sequence[dict[str, Any]],
    cases_a: Mapping[int, str | None] | None = None,
    cases_b: Mapping[int, str | None] | None = None,
) -> list[tuple[int, dict[str, Any], int, dict[str, Any]]]:
    """Pair rows by exact prompt_token_ids within the same case when known.

    Repeated prompts across cases (same prompt text used at S2/S4/S8) are only
    disambiguated by joining trace rows to wave3 stream_results via the client
    text digest. Without case assignment, fall back to occurrence-wise pairing
    by prompt ids across the whole slice.
    """
    def group(
        rows: Sequence[dict[str, Any]],
        cases: Mapping[int, str | None] | None,
    ) -> dict[tuple[Any, ...], list[tuple[int, dict[str, Any]]]]:
        out: dict[tuple[Any, ...], list[tuple[int, dict[str, Any]]]] = {}
        for idx, row in enumerate(rows):
            prompt = tuple(row.get("prompt_token_ids") or [])
            case = cases.get(idx) if cases is not None else None
            key = (case, prompt) if cases is not None else prompt
            out.setdefault(key, []).append((idx, row))
        return out

    ga = group(rows_a, cases_a)
    gb = group(rows_b, cases_b)
    pairs: list[tuple[int, dict[str, Any], int, dict[str, Any]]] = []
    for key, list_a in ga.items():
        list_b = gb.get(key, [])
        for (idx_a, row_a), (idx_b, row_b) in zip(list_a, list_b):
            pairs.append((idx_a, row_a, idx_b, row_b))
    return pairs


def build_divergence_record(
    pair_id: str,
    idx_a: int,
    row_a: Mapping[str, Any],
    idx_b: int,
    row_b: Mapping[str, Any],
    *,
    arm_a: str,
    arm_b: str,
    workload_id: str,
    workload_kind: str,
    max_new_tokens: int | None,
    runtime_tree_sha256: str | None,
    artifact_a: tuple[str, str],
    artifact_b: tuple[str, str],
    slices: Mapping[str, Any] | None,
    pair_index: int,
    suffix_store_state: str = "unknown",
    case: str | None = None,
    pairing_method: str = "prompt_ids_occurrence",
) -> dict[str, Any]:
    tokens_a = row_a.get("completion_token_ids")
    tokens_b = row_b.get("completion_token_ids")
    raw_retained = isinstance(tokens_a, list) and isinstance(tokens_b, list)
    prompt_ids = row_a.get("prompt_token_ids") or []
    stop_a = _stop_reason(row_a.get("finish_reason"))
    stop_b = _stop_reason(row_b.get("finish_reason"))
    committed_a = row_a.get("completion_tokens", len(tokens_a) if raw_retained else None)
    committed_b = row_b.get("completion_tokens", len(tokens_b) if raw_retained else None)

    missing_evidence: list[str] = []
    truncated_a = False
    truncated_b = False
    termination_mismatch = False
    if not raw_retained:
        greedy_exact_match: bool | None = None
        first_divergent_index: int | None = None
        parity_verdict = "incomplete"
        missing_evidence.append("raw_token_ids")
        divergence = {
            "index": None,
            "token_A": None,
            "token_B": None,
            "class": "undetermined",
            "confidence": "unverified",
            "evidence": {"note": "raw completion token ids missing on at least one side"},
        }
    else:
        assert isinstance(tokens_a, list) and isinstance(tokens_b, list)
        common = min(len(tokens_a), len(tokens_b))
        first_diff: int | None = None
        for i in range(common):
            if tokens_a[i] != tokens_b[i]:
                first_diff = i
                break
        if first_diff is None and len(tokens_a) != len(tokens_b):
            first_diff = common
            truncated_a = len(tokens_a) < len(tokens_b)
            truncated_b = len(tokens_b) < len(tokens_a)
        if first_diff is not None:
            greedy_exact_match = False
            first_divergent_index = first_diff
            tok_a = tokens_a[first_diff] if first_diff < len(tokens_a) else None
            tok_b = tokens_b[first_diff] if first_diff < len(tokens_b) else None
            divergence = {
                "index": first_diff,
                "token_A": tok_a,
                "token_B": tok_b,
                "class": "undetermined",
                "confidence": "unverified",
                "evidence": {
                    "schedule": (
                        f"batch composition differs across arms ({arm_a} vs {arm_b}); wave3 steady "
                        "concurrent rows have different verify row counts, so row sets are not aligned"
                    ),
                    "row_sets_aligned": False,
                    "note": (
                        "fw1-trace has no per-step row/kernel/routing instrumentation; class cannot be "
                        "proven from tokens alone"
                    ),
                },
            }
        else:
            # Identical token ids for the common length and equal lengths.
            if stop_a != stop_b or committed_a != committed_b:
                termination_mismatch = True
                greedy_exact_match = False
                first_divergent_index = None
                divergence = {
                    "index": None,
                    "token_A": None,
                    "token_B": None,
                    "class": "undetermined",
                    "confidence": "unverified",
                    "evidence": {
                        "note": "termination mismatch with identical token ids",
                        "stop_reason_A": stop_a,
                        "stop_reason_B": stop_b,
                        "tokens_committed_A": committed_a,
                        "tokens_committed_B": committed_b,
                    },
                }
            else:
                greedy_exact_match = True
                first_divergent_index = None
                divergence = {
                    "index": None,
                    "token_A": None,
                    "token_B": None,
                    "class": "undetermined",
                    "confidence": "unverified",
                    "evidence": {"note": "no token divergence"},
                }
        if stop_a in ("error", "canceled", "memory_hold") or stop_b in ("error", "canceled", "memory_hold"):
            parity_verdict = "incomplete"
            missing_evidence.append("clean_termination")
        elif greedy_exact_match:
            parity_verdict = "established"
        else:
            parity_verdict = "failed"
    missing_evidence.extend(
        [
            "steps_instrumented",
            "routing_fingerprint",
            "logit_trace",
            "state_hash",
            "verify_row_count",
            "kernel_path",
            "draft_source",
            "suffix_store_hits",
        ]
    )

    def side(row: Mapping[str, Any], idx: int, arm: str, label: str, tokens: Any, stop: str, committed: Any,
             truncated: bool, artifact: tuple[str, str]) -> dict[str, Any]:
        text = _row_text(row)
        content = row.get("content")
        reasoning = row.get("reasoning_content")
        reasoning_only = bool((not content) and reasoning) if (content is not None or reasoning is not None) else False
        return {
            "label": label,
            "run_id": row.get("request_id") or f"{arm}:row{idx + 1}",
            "started_at": _iso_from_ms(row.get("ts_ms")),
            "ended_at": _iso_from_ms(row.get("ts_ms")) if row.get("ts_ms") is not None else None,
            "sampling": {
                "mode": "greedy" if (row.get("sampling") or {}).get("temperature", 0) == 0 else "positive_temp",
                "temperature": (row.get("sampling") or {}).get("temperature", 0),
                "top_p": (row.get("sampling") or {}).get("top_p", 1.0),
                "seed": (row.get("sampling") or {}).get("seed"),
                "sampler": "greedy_argmax" if (row.get("sampling") or {}).get("temperature", 0) == 0 else "sampled",
            },
            "tokens": list(tokens) if isinstance(tokens, list) else None,
            "raw_token_ids_retained": isinstance(tokens, list),
            "text": text,
            "stop_reason": stop,
            "tokens_committed": committed,
            "prompt_tokens_consumed": row.get("prompt_tokens"),
            "truncated_input": False if isinstance(row.get("prompt_tokens"), int) and row.get("prompt_tokens") == len(prompt_ids) else None,
            "answer_key_match": None,
            "truncated": truncated,
            "reasoning_only": reasoning_only,
            "first_visible_ms": row.get("ttft_ms"),
            "steps_instrumented": False,
            "steps": None,
            "artifact_path": artifact[0],
            "artifact_sha256": artifact[1],
        }

    record: dict[str, Any] = {
        "schema_version": SCHEMA_DIVERGENCE,
        "pair_id": pair_id,
        "track": "B",
        "target": "spellbreak",
        "author_thread": "HALO-13",
        "workload": {
            "id": f"{workload_id}:{case}" if case else workload_id,
            "kind": ("prose" if case and case.startswith("prose") else ("edit" if case and case.startswith("edit") else workload_kind)),
            "prompt_sha256": _prompt_sha256(prompt_ids),
            "prompt_token_ids": list(prompt_ids),
            "prompt_token_count": len(prompt_ids),
            "prompt_token_ids_file": None,
            "prompt_token_ids_file_sha256": None,
            "max_new_tokens": max_new_tokens,
            "answer_key_id": None,
            "answer_key_sha256": None,
        },
        "controls": {
            "toggled_setting": "drafting",
            "pair_index": pair_index,
            "order": "AB"
            if (row_a.get("ts_ms") is not None and row_b.get("ts_ms") is not None and row_a["ts_ms"] <= row_b["ts_ms"])
            else "BA",
            "counterbalanced": False,
            "revision": {
                "manifest_sha256": None,
                "runtime_tree_sha256": runtime_tree_sha256,
                "overlay": "none",
            },
            "mode_selectors": {
                "arm_A": arm_a,
                "arm_B": arm_b,
                "row_slices": dict(slices) if slices else None,
                "prompt_sha256_algo": "sha256(json_compact(token_ids))",
                "state_hash_algo": None,
                "suffix_store_state": suffix_store_state,
                "suffix_store_pinned": suffix_store_state == "pinned",
                "note": "arm-level selectors from wave3 campaign; fw1-trace rows are concurrent steady streams",
            },
            "suffix_store": {
                "state": suffix_store_state,
                "pinned": suffix_store_state == "pinned",
                "note": SUFFIX_STORE_NOTE,
            },
            "draft_state_reset": {
                "suffix_store": "cleared" if suffix_store_state == "cleared" else "not_reset",
                "template_history": "reset" if suffix_store_state == "cleared" else (
                    "pinned" if suffix_store_state == "pinned" else "not_reset"
                ),
                "scope_key": None,
                "note": "derived from recorded suffix_store_state; campaign did not log per-scope reset",
            },
            "cache_state": {
                "prefix_cache": "cold"
                if (row_a.get("cached_tokens", 0) == 0 and row_b.get("cached_tokens", 0) == 0)
                else "warm_prefix_hit",
                "warm_prefix_tokens": max(int(row_a.get("cached_tokens") or 0), int(row_b.get("cached_tokens") or 0)),
                "cold_evidence": "cached_tokens==0 in trace rows (prefix cache only; does not imply equal suffix store)",
            },
        },
        "sides": {
            "A": side(row_a, idx_a, arm_a, ARM_LABELS.get(arm_a, arm_a), tokens_a, stop_a, committed_a, truncated_a, artifact_a),
            "B": side(row_b, idx_b, arm_b, ARM_LABELS.get(arm_b, arm_b), tokens_b, stop_b, committed_b, truncated_b, artifact_b),
        },
        "comparison": {
            "greedy_exact_match": greedy_exact_match,
            "first_divergent_index": first_divergent_index,
            "termination_mismatch": termination_mismatch,
            "divergence": divergence,
            "positive_temp": {
                "test_id": None,
                "n_samples": 0,
                "seed": None,
                "statistic": None,
                "threshold": None,
                "verdict": "not_run",
            },
            "parity_verdict": parity_verdict,
            "missing_evidence": sorted(set(missing_evidence)),
        },
        "extras": {
            "source": "fw1-trace.jsonl",
            "case": case,
            "pairing_method": pairing_method,
            "row_index_0_based": {"A": idx_a, "B": idx_b},
            "request_id": {"A": row_a.get("request_id"), "B": row_b.get("request_id")},
            "ts_ms": {"A": row_a.get("ts_ms"), "B": row_b.get("ts_ms")},
            "finish_reason": {"A": row_a.get("finish_reason"), "B": row_b.get("finish_reason")},
            "delivery": {
                "A": {
                    "ttft_ms": row_a.get("ttft_ms"),
                    "decode_tok_s": row_a.get("decode_tok_s"),
                    "completion_tokens": row_a.get("completion_tokens"),
                    "reasoning_tokens": row_a.get("reasoning_tokens"),
                    "cached_tokens": row_a.get("cached_tokens"),
                },
                "B": {
                    "ttft_ms": row_b.get("ttft_ms"),
                    "decode_tok_s": row_b.get("decode_tok_s"),
                    "completion_tokens": row_b.get("completion_tokens"),
                    "reasoning_tokens": row_b.get("reasoning_tokens"),
                    "cached_tokens": row_b.get("cached_tokens"),
                },
            },
        },
    }
    return record


def pair_fw1(
    arms: Mapping[str, str | Path],
    base: str,
    other: str,
    *,
    slices: Mapping[str, tuple[int, int]] | None = None,
    workload_id: str = "wave3-steady",
    workload_kind: str = "prose",
    max_new_tokens: int | None = None,
    runtime_tree_sha256: str | None = None,
    suffix_store_state: str = "unknown",
    case_jsons: Mapping[str, str | Path] | None = None,
) -> list[dict[str, Any]]:
    if base not in arms or other not in arms:
        raise ValueError(f"base/other arm must be in arms {sorted(arms)}")
    slices = dict(slices or {})
    case_jsons = dict(case_jsons or {})
    rows_a, sha_a = _load_fw1_rows(arms[base], slices.get(base))
    rows_b, sha_b = _load_fw1_rows(arms[other], slices.get(other))

    def assign(rows: Sequence[dict[str, Any]], arm: str) -> tuple[dict[int, str | None] | None, str]:
        if arm not in case_jsons:
            return None, "prompt_ids_occurrence"
        digests = load_case_digests(case_jsons[arm])
        return ({idx: digests.get(row_text_digest(row)) for idx, row in enumerate(rows)},
                "case_digest_join+prompt_ids")

    cases_a, method_a = assign(rows_a, base)
    cases_b, method_b = assign(rows_b, other)
    if cases_a is not None and cases_b is not None:
        pairing_method = method_a
    else:
        pairing_method = "prompt_ids_occurrence"
        cases_a = None
        cases_b = None
    pairs = _pair_rows(rows_a, rows_b, cases_a, cases_b)
    records = []
    for i, (idx_a, row_a, idx_b, row_b) in enumerate(pairs):
        case = cases_a.get(idx_a) if cases_a is not None else None
        pair_id = f"B-{workload_id}-{i:02d}"
        records.append(
            build_divergence_record(
                pair_id,
                idx_a,
                row_a,
                idx_b,
                row_b,
                arm_a=base,
                arm_b=other,
                workload_id=workload_id,
                workload_kind=workload_kind,
                max_new_tokens=max_new_tokens,
                runtime_tree_sha256=runtime_tree_sha256,
                artifact_a=(str(arms[base]), sha_a),
                artifact_b=(str(arms[other]), sha_b),
                slices={k: list(v) for k, v in slices.items()},
                pair_index=i,
                suffix_store_state=suffix_store_state,
                case=case,
                pairing_method=pairing_method,
            )
        )
    return records


# ---------------------------------------------------------------------------
# Reporting
# ---------------------------------------------------------------------------


def run_to_markdown(run: Mapping[str, Any]) -> str:
    lines = []
    lines.append(f"## {run['run_id']} (arm={run.get('arm')}, streams={run['stream_count']})")
    agg = run.get("aggregate_tok_s")
    slowest = run.get("slowest_stream_tok_s")
    median = run.get("median_stream_tok_s")
    lines.append(
        "- aggregate_tok_s: {} (basis={}); slowest_stream_tok_s: {}; median: {}".format(
            f"{agg:.2f}" if agg is not None else "null",
            run.get("aggregate_basis"),
            f"{slowest:.2f}" if slowest is not None else "null",
            f"{median:.2f}" if median is not None else "null",
        )
    )
    w = run["worst_active_rolling_10s"]
    lines.append(
        "- worst_active_rolling_10s: "
        + (
            f"{w['tokens']} tokens on {w['stream_id']} ({w['evidence']}, start_ns={w.get('start_ns')}, end_ns={w.get('end_ns')}, start_s_rel={w.get('start_s_rel')}, end_s_rel={w.get('end_s_rel')})"
            if w.get("tokens") is not None
            else f"unavailable ({w.get('evidence')})"
        )
    )
    m = run["milestones"]
    lines.append(
        "- milestones: overall={overall}; floor20={f}; target25={t}; aggregate40={a}; rolling400={r}".format(
            overall=m["overall"],
            f=m["per_session_floor_20"]["status"],
            t=m["per_session_target_25"]["status"],
            a=m["aggregate_40"]["status"],
            r=m["rolling_10s_400_every_stream"]["status"],
        )
    )
    lines.append("")
    lines.append("| stream | tokens | queued_ttft_ms | decode_tok_s | avg_tok_s | ITL p99 ms | worst 10s tok (evidence) | missing |")
    lines.append("|---|---|---|---|---|---|---|---|")
    for s in run["streams"]:
        itl = s.get("itl_ms") or {}
        r = s.get("rolling_10s") or {}
        worst = r.get("worst") or {}
        missing = ",".join(s.get("missing") or []) or "-"
        lines.append(
            "| {sid} | {tok} | {ttft} | {dec} | {avg} | {p99} | {wt} ({wev}) | {miss} |".format(
                sid=s["stream_id"],
                tok=s.get("completion_tokens"),
                ttft=f"{s['queued_ttft_ms']:.2f}" if s.get("queued_ttft_ms") is not None else "null",
                dec=f"{s['decode_tok_s']:.2f}" if s.get("decode_tok_s") is not None else "null",
                avg=f"{s['avg_tok_s']:.2f}" if s.get("avg_tok_s") is not None else "null",
                p99=f"{itl['p99_ms']:.2f}" if itl.get("p99_ms") is not None else "null",
                wt=worst.get("tokens", "null"),
                wev=r.get("evidence", "unavailable"),
                miss=missing,
            )
        )
    lines.append("")
    return "\n".join(lines)


def _parse_slice(spec: str) -> tuple[str, tuple[int, int]]:
    arm, _, bounds = spec.partition("=")
    start_s, _, end_s = bounds.partition(":")
    if not arm or not bounds or not start_s or not end_s:
        raise argparse.ArgumentTypeError(f"invalid slice {spec!r}, expected ARM=START:END")
    try:
        start, end = int(start_s), int(end_s)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"invalid slice {spec!r}: {exc}") from exc
    if start < 0 or end <= start:
        raise argparse.ArgumentTypeError(f"invalid slice bounds {spec!r}")
    return arm, (start, end)


def _parse_arm_path(spec: str) -> tuple[str, str]:
    arm, sep, path = spec.partition("=")
    if not sep or not arm or not path:
        raise argparse.ArgumentTypeError(f"expected ARM=PATH, got {spec!r}")
    return arm, path


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="delivery-analyzer", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="cmd", required=True)

    run_p = sub.add_parser("run", help="analyze observed/wave3/canonical traces into delivery records")
    run_p.add_argument("--observed", action="append", default=[], metavar="FILE")
    run_p.add_argument("--wave3", action="append", default=[], metavar="FILE")
    run_p.add_argument("--canonical", action="append", default=[], metavar="FILE")
    run_p.add_argument("--case", action="append", default=[], help="filter wave3 cases by name")
    run_p.add_argument("--suffix-store-state", choices=("unknown", "unpinned", "cleared", "pinned"), default="unknown")
    run_p.add_argument("--format", choices=("md", "json"), default="md")
    run_p.add_argument("--json-out", metavar="FILE")
    run_p.add_argument("--md-out", metavar="FILE")

    pair_p = sub.add_parser("pair", help="pair fw1-trace rows across arms into divergence-record/1 files")
    pair_p.add_argument("--fw1", action="append", required=True, metavar="ARM=PATH")
    pair_p.add_argument("--slice", action="append", default=[], metavar="ARM=START:END")
    pair_p.add_argument("--base", required=True)
    pair_p.add_argument("--other", required=True)
    pair_p.add_argument("--workload", default="wave3-steady")
    pair_p.add_argument("--kind", default="prose")
    pair_p.add_argument("--max-new-tokens", type=int, default=None)
    pair_p.add_argument("--runtime-tree-sha256", default=None)
    pair_p.add_argument("--suffix-store-state", choices=("unknown", "unpinned", "cleared", "pinned"), default="unknown")
    pair_p.add_argument("--case-json", action="append", default=[], metavar="ARM=PATH",
                        help="wave3 arm JSON used to assign trace rows to cases via text digest")
    pair_p.add_argument("--out", required=True, metavar="DIR")
    pair_p.add_argument("--format", choices=("summary", "json"), default="summary")

    args = parser.parse_args(argv)
    if args.cmd == "run":
        runs: list[dict[str, Any]] = []
        for path in args.canonical:
            runs.extend(load_canonical(path))
        for path in args.observed:
            runs.extend(load_observed(path, args.suffix_store_state))
        for path in args.wave3:
            runs.extend(load_wave3(path, args.case or None, args.suffix_store_state))
        if not runs:
            print("no inputs given", file=sys.stderr)
            return 2
        if args.json_out:
            Path(args.json_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.json_out).write_text(json.dumps({"schema": SCHEMA_RUN, "runs": runs}, indent=2) + "\n")
        md = "\n".join(run_to_markdown(r) for r in runs)
        if args.md_out:
            Path(args.md_out).parent.mkdir(parents=True, exist_ok=True)
            Path(args.md_out).write_text(md + "\n")
        if args.format == "json":
            print(json.dumps({"schema": SCHEMA_RUN, "runs": runs}, indent=2))
        else:
            print(md)
        return 0
    if args.cmd == "pair":
        arms = dict(_parse_arm_path(spec) for spec in args.fw1)
        slices = dict(_parse_slice(spec) for spec in args.slice)
        case_jsons = dict(_parse_arm_path(spec) for spec in args.case_json)
        records = pair_fw1(
            arms,
            args.base,
            args.other,
            slices=slices,
            workload_id=args.workload,
            workload_kind=args.kind,
            max_new_tokens=args.max_new_tokens,
            runtime_tree_sha256=args.runtime_tree_sha256,
            suffix_store_state=args.suffix_store_state,
            case_jsons=case_jsons,
        )
        out_dir = Path(args.out)
        out_dir.mkdir(parents=True, exist_ok=True)
        index_lines = []
        for rec in records:
            (out_dir / f"{rec['pair_id']}.json").write_text(json.dumps(rec, indent=2) + "\n")
            index_lines.append(
                json.dumps(
                    {
                        "pair_id": rec["pair_id"],
                        "file": f"{rec['pair_id']}.json",
                        "first_divergent_index": rec["comparison"]["first_divergent_index"],
                        "greedy_exact_match": rec["comparison"]["greedy_exact_match"],
                        "termination_mismatch": rec["comparison"]["termination_mismatch"],
                        "parity_verdict": rec["comparison"]["parity_verdict"],
                        "prompt_sha256": rec["workload"]["prompt_sha256"],
                    }
                )
            )
        (out_dir / "index.jsonl").write_text("\n".join(index_lines) + "\n")
        summary = {
            "pairs": len(records),
            "diverged": sum(1 for r in records if r["comparison"]["first_divergent_index"] is not None),
            "greedy_exact_match": sum(1 for r in records if r["comparison"]["greedy_exact_match"] is True),
            "first_divergent_indices": [r["comparison"]["first_divergent_index"] for r in records],
            "unique_prompts": len({r["workload"]["prompt_sha256"] for r in records}),
            "out": str(out_dir),
        }
        print(json.dumps(summary, indent=2) if args.format == "json" else json.dumps(summary))
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
