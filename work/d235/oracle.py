#!/usr/bin/env python3
"""D235 independent integer-time rolling delivery oracle.

All times are integer nanoseconds in one local monotonic domain. Delivery is measured
from client arrival chunks only; engine target commits and callbacks are separate
inputs and never decide delivery. The rolling window is exactly [s, s + width).
"""
from __future__ import annotations

import argparse
import json
from bisect import bisect_left
from itertools import combinations_with_replacement

SECOND_NS = 1_000_000_000
WINDOW_NS = 10 * SECOND_NS
FLOOR_TOKENS = 400
RATE_PER_SECOND = 40
MAX_TOKENS_PER_SESSION = 2_000_000
SUCCESS_COMPLETIONS = frozenset({"ok", "stop", "complete", "completed"})


class OracleError(ValueError):
    """Malformed session evidence; never coerced to zero or pass."""


def _is_int(value):
    return type(value) is int


def _chunks_to_ticks(chunks):
    if not isinstance(chunks, (list, tuple)):
        raise OracleError("client_chunks must be a list")
    out = []
    last = None
    for chunk in chunks:
        if not isinstance(chunk, (list, tuple)) or len(chunk) != 2:
            raise OracleError("chunk must be [time_ns, tokens]")
        t, n = chunk
        if not _is_int(t) or not _is_int(n) or n <= 0:
            raise OracleError("chunk time/count must be positive integers")
        if last is not None and t < last:
            raise OracleError("client arrival chunks are not time ordered")
        if len(out) + n > MAX_TOKENS_PER_SESSION:
            raise OracleError("token bound exceeded")
        out.extend([t] * n)
        last = t
    return out


def _ticks_to_chunks(ticks):
    if not isinstance(ticks, (list, tuple)):
        raise OracleError("client_ticks must be a list")
    out = []
    total = 0
    for t in ticks:
        if not _is_int(t):
            raise OracleError("tick must be an integer nanosecond")
        if out and out[-1][0] == t:
            out[-1][1] += 1
        elif out and t < out[-1][0]:
            raise OracleError("client ticks are not time ordered")
        else:
            out.append([t, 1])
        total += 1
        if total > MAX_TOKENS_PER_SESSION:
            raise OracleError("token bound exceeded")
    return out


def percentile_nearest_rank(values, p):
    if not values:
        return None
    ordered = sorted(values)
    # Same integer rank convention used by the paired scorers: ceil(p*n/100)-1.
    idx = (p * len(ordered) + 99) // 100 - 1
    if idx < 0:
        idx = 0
    if idx >= len(ordered):
        idx = len(ordered) - 1
    return ordered[idx]


def exact_window_floor(ticks, active_start, active_end, width=WINDOW_NS):
    """Exact minimum count over all integer s in [active_start, active_end - width].

    Returns (floor, earliest_worst_start). None when no complete window exists.
    Membership is [s, s + width): arrivals at s count, arrivals at s + width do
    not. Candidate starts are the left endpoint, the right-limit start, and the
    critical points just after a left exit / around a right entry. The exhaustive
    small-grid selfcheck compares this with brute force over every integer start.
    """
    if not all(_is_int(x) for x in (active_start, active_end, width)):
        raise OracleError("active bounds and width must be integers")
    if active_end <= active_start or width <= 0:
        raise OracleError("active interval must be positive and width positive")
    if any(not _is_int(t) or t < active_start or t >= active_end for t in ticks):
        raise OracleError("ticks must lie in [active_start, active_end)")
    if any(a > b for a, b in zip(ticks, ticks[1:])):
        raise OracleError("ticks must be nondecreasing")
    if active_end - active_start < width:
        return None, None
    last = active_end - width
    candidates = {active_start, last}
    for t in ticks:
        for c in (t + 1, t - width, t - width + 1):
            if active_start <= c <= last:
                candidates.add(c)
    best_count = None
    best_start = None
    ordered = list(ticks)
    n = len(ordered)
    for s in sorted(candidates):
        right_edge = s + width
        count = bisect_left(ordered, right_edge) - bisect_left(ordered, s)
        if best_count is None or count < best_count:
            best_count = count
            best_start = s
    assert best_count is not None and best_count <= n
    return best_count, best_start


def audit_session(session, *, window=WINDOW_NS, floor=FLOOR_TOKENS,
                  rate=RATE_PER_SECOND, end_mode="open"):
    """Audit one session at integer-nanosecond resolution.

    Canonical active interval is half-open [active_start, active_end). The
    optional end_mode='closed' enumerates the only alternative active-end
    convention for endpoint comparison: arrivals at active_end are legal and
    count in delivered/rate, but never enter any [s, s+width) complete window.
    """
    if end_mode not in ("open", "closed"):
        raise OracleError("end_mode must be open or closed")
    if not isinstance(session, dict):
        raise OracleError("session must be a dict")
    if "active_start_ns" not in session or "active_end_ns" not in session:
        raise OracleError("active_start_ns and active_end_ns are required")
    start = session["active_start_ns"]
    end = session["active_end_ns"]
    if not _is_int(start) or not _is_int(end) or start < 0 or end <= start:
        raise OracleError("active interval must satisfy 0 <= start < end")

    if "client_chunks" in session:
        ticks = _chunks_to_ticks(session["client_chunks"])
        chunks = [list(c) for c in session["client_chunks"]]
    elif "client_ticks" in session:
        ticks = list(session["client_ticks"])
        if any(not _is_int(t) for t in ticks):
            raise OracleError("tick must be integer")
        if any(a > b for a, b in zip(ticks, ticks[1:])):
            raise OracleError("client ticks are not time ordered")
        if len(ticks) > MAX_TOKENS_PER_SESSION:
            raise OracleError("token bound exceeded")
        chunks = _ticks_to_chunks(ticks)
    else:
        raise OracleError("client_chunks or client_ticks required")

    completion_status = session.get("completion_status")
    if "complete" in session:
        if type(session["complete"]) is not bool:
            raise OracleError("complete must be bool when supplied")
        complete = session["complete"]
    else:
        complete = completion_status in SUCCESS_COMPLETIONS

    errors = []
    unknowns = []
    before = [t for t in ticks if t < start]
    after = [t for t in ticks if t > end]
    at_end = [t for t in ticks if t == end]
    strict_ticks = [t for t in ticks if start <= t < end]
    closed_ticks = [t for t in ticks if start <= t <= end]

    if before:
        errors.append("arrival_before_active_start")
    if after:
        errors.append("arrival_after_active_end")
    if at_end and end_mode == "open":
        errors.append("arrival_at_active_end_outside_half_open_active_interval")
    if completion_status is None:
        unknowns.append("completion_status_missing")
    if not complete:
        unknowns.append("completion_not_successful" +
                        (":" + str(completion_status) if completion_status is not None else ""))

    span = end - start
    strict_count = len(strict_ticks)
    closed_count = len(closed_ticks)
    selected_ticks = strict_ticks if end_mode == "open" else closed_ticks
    delivered = len(selected_ticks)
    rate_ok_strict = strict_count * SECOND_NS >= rate * span
    rate_ok_closed = closed_count * SECOND_NS >= rate * span
    rate_ok = rate_ok_strict if end_mode == "open" else rate_ok_closed

    if span < window:
        worst_tokens, worst_start = None, None
        floor_ok = None
        censored = True
        unknowns.append("no_complete_window_span_below_width")
    else:
        # Tokens at active_end are outside every [s, s+width) complete window,
        # even under the closed active-end convention, because max(s)=end-width.
        worst_tokens, worst_start = exact_window_floor(
            strict_ticks, start, end, window)
        floor_ok = worst_tokens >= floor
        censored = False

    if selected_ticks:
        initial = selected_ticks[0] - start
        final = end - selected_ticks[-1]
        inter = [b - a for a, b in zip(selected_ticks, selected_ticks[1:])]
        gaps_with_edges = [initial] + inter + [final]
        max_stall = max(gaps_with_edges)
    else:
        initial = span
        final = span
        inter = []
        gaps_with_edges = []
        max_stall = span

    p99_inter = percentile_nearest_rank(inter, 99)
    p99_edges = percentile_nearest_rank(gaps_with_edges, 99)
    chunk_times = [t for t, _ in chunks]
    if chunk_times:
        chunk_gaps = ([chunk_times[0] - start]
                      + [b - a for a, b in zip(chunk_times, chunk_times[1:])]
                      + [end - chunk_times[-1]])
        p99_receipt = percentile_nearest_rank(chunk_gaps, 99)
    else:
        p99_receipt = None

    invalid = bool(errors)
    if invalid:
        status = "invalid"
    elif not complete:
        status = "incomplete"
        censored = True
    elif span < window:
        status = "censored"
    elif floor_ok and rate_ok:
        status = "pass"
    else:
        status = "fail"
    qualified = status == "pass"

    return {
        "session": session.get("session", session.get("id", 0)),
        "active_start_ns": start,
        "active_end_ns": end,
        "end_mode": end_mode,
        "span_ns": span,
        "window_ns": window,
        "window_policy": "[s,s+width)",
        "active_policy": "[start,end)" if end_mode == "open" else "[start,end]",
        "completion_status": completion_status,
        "complete": complete,
        "delivered": delivered,
        "delivered_strict_half_open": strict_count,
        "delivered_closed_end": closed_count,
        "end_edge_tokens": len(at_end),
        "before_start_tokens": len(before),
        "after_end_tokens": len(after),
        "rate_ok": rate_ok,
        "rate_ok_strict_half_open": rate_ok_strict,
        "rate_ok_closed_end": rate_ok_closed,
        "rate_num": delivered * SECOND_NS,
        "rate_den": rate * span,
        "censored": censored,
        "worst_10s_tokens": worst_tokens,
        "worst_start_ns": worst_start,
        "floor": worst_tokens,
        "floor_threshold": floor,
        "floor_ok": floor_ok,
        "initial_silence_ns": initial,
        "final_silence_ns": final,
        "max_stall_ns": max_stall,
        "p99_inter_arrival_ns": p99_inter,
        "p99_with_edge_silence_ns": p99_edges,
        "p99_receipt_gap_ns": p99_receipt,
        "errors": errors,
        "unknowns": unknowns,
        "status": status,
        "qualified": qualified,
    }


def audit_session_closed_end(session, **kwargs):
    """Convenience wrapper for the explicit closed-active-end convention."""
    return audit_session(session, end_mode="closed", **kwargs)


def exhaustive_selfcheck():
    """Compare candidate enumeration against brute force on a bounded small grid."""
    checked = 0
    for end in range(3, 9):
        for width in range(1, end + 1):
            for n in range(6):
                for ticks in combinations_with_replacement(range(end), n):
                    ticks_list = list(ticks)
                    got = exact_window_floor(ticks_list, 0, end, width)
                    last = end - width
                    brute = min(
                        sum(1 for t in ticks_list if s <= t < s + width)
                        for s in range(0, last + 1))
                    brute_first = min(
                        s for s in range(0, last + 1)
                        if sum(1 for t in ticks_list if s <= t < s + width) == brute)
                    if got != (brute, brute_first):
                        raise AssertionError((end, width, ticks_list, got, brute))
                    checked += 1
    # Short span has no complete window; width equal to span has exactly start.
    assert exact_window_floor([1], 0, 2, 3) == (None, None)
    assert exact_window_floor([0, 2], 0, 3, 3) == (2, 0)
    return {"checked": checked, "ok": True}


def _session(sid, start, end, chunks, *, complete=True, status="ok",
             engine_ticks=None, callback_ticks=None, work_target=None):
    out = {
        "session": sid,
        "active_start_ns": start,
        "active_end_ns": end,
        "completion_status": status,
        "complete": complete,
        "client_chunks": [list(c) for c in chunks],
    }
    if engine_ticks is not None:
        out["engine_ticks"] = list(engine_ticks)
    if callback_ticks is not None:
        out["callback_ticks"] = list(callback_ticks)
    if work_target is not None:
        out["work_target"] = work_target
    return out


def build_corpus():
    """Deterministic literal corpus covering required edges; no randomness."""
    S = SECOND_NS
    W = WINDOW_NS
    cases = []

    def add(case_id, description, sessions, expect, extra=None):
        case = {"id": case_id, "description": description,
                "sessions": sessions, "expect": expect}
        if extra:
            case.update(extra)
        cases.append(case)

    # Counts and identical timestamps.
    add("arrivals_0", "zero arrivals in a complete 10s window",
        [_session("s0", 0, W, [])],
        {"s0": {"status": "fail", "floor": 0, "rate_ok": False,
                "qualified": False, "censored": False, "max_stall_ns": W}})
    add("arrivals_399", "399 tokens at active start in [0,10s)",
        [_session("s0", 0, W, [[0, 399]])],
        {"s0": {"status": "fail", "floor": 399, "worst_start_ns": 0,
                "rate_ok": False, "qualified": False, "censored": False,
                "max_stall_ns": W}})
    add("arrivals_400", "400 tokens at active start in [0,10s)",
        [_session("s0", 0, W, [[0, 400]])],
        {"s0": {"status": "pass", "floor": 400, "worst_start_ns": 0,
                "rate_ok": True, "qualified": True, "censored": False,
                "max_stall_ns": W}})
    add("arrivals_401", "401 tokens at active start in [0,10s)",
        [_session("s0", 0, W, [[0, 401]])],
        {"s0": {"status": "pass", "floor": 401, "worst_start_ns": 0,
                "rate_ok": True, "qualified": True, "censored": False}})
    add("identical_timestamps", "two chunks at the same timestamp total 400",
        [_session("s0", 0, W, [[0, 200], [0, 200]])],
        {"s0": {"status": "pass", "floor": 400, "worst_start_ns": 0,
                "rate_ok": True, "qualified": True, "censored": False,
                "p99_inter_arrival_ns": 0, "max_stall_ns": W}})
    add("left_right_inside_window", "tokens at both legal window endpoints 0 and W-1",
        [_session("s0", 0, W, [[0, 1], [W - 1, 399]])],
        {"s0": {"status": "pass", "floor": 400, "worst_start_ns": 0,
                "rate_ok": True, "qualified": True, "censored": False}})

    # 10s span and +/-1 ns boundaries.
    add("span_10s_minus_1", "active span 10s-1ns has no complete window; rate still true",
        [_session("s0", 0, W - 1, [[0, 400]])],
        {"s0": {"status": "censored", "floor": None, "worst_start_ns": None,
                "rate_ok": True, "qualified": False, "censored": True,
                "max_stall_ns": W - 1}})
    add("window_right_open_399_401", "token at W is excluded from [0,W); floor 399",
        [_session("s0", 0, W + 1, [[1, 399], [W, 2]])],
        {"s0": {"status": "fail", "floor": 399, "worst_start_ns": 0,
                "rate_ok": True, "qualified": False, "censored": False,
                "delivered": 401}})
    add("span_10s_plus_1_right_limit", "right-limit start s=1 yields floor 399",
        [_session("s0", 0, W + 1, [[0, 2], [1, 399]])],
        {"s0": {"status": "fail", "floor": 399, "worst_start_ns": 1,
                "rate_ok": True, "qualified": False, "censored": False,
                "delivered": 401}})
    add("us_window_right_open", "microsecond-representable right edge excluded; floor 400",
        [_session("s0", 0, W + 1000, [[0, 1], [1000, 399], [W, 2]])],
        {"s0": {"status": "pass", "floor": 400, "worst_start_ns": 0,
                "rate_ok": True, "qualified": True, "censored": False,
                "delivered": 402}})
    add("before_active_start_invalid", "arrival at start-1ns is outside active interval",
        [_session("s0", 1000, 1000 + W, [[999, 1], [1000, 399]])],
        {"s0": {"status": "invalid", "floor": 399, "rate_ok": False,
                "qualified": False, "censored": False, "delivered": 399}})
    add("active_end_minus_1_counted", "arrival at active_end-1ns counts in last window",
        [_session("s0", 0, W, [[0, 399], [W - 1, 1]])],
        {"s0": {"status": "pass", "floor": 400, "worst_start_ns": 0,
                "rate_ok": True, "qualified": True, "censored": False}})
    add("active_end_exact_outside", "arrival at active_end is outside [start,end)",
        [_session("s0", 0, W, [[0, 400], [W, 1]])],
        {"s0": {"status": "invalid", "floor": 400, "rate_ok": True,
                "qualified": False, "censored": False, "end_edge_tokens": 1}})
    add("active_end_rate_padding", "closed-end 200-token final chunk pads rate; strict still 26.67",
        [_session("s0", 0, 15 * S, [[7 * S, 400], [15 * S, 200]])],
        {"s0": {"status": "invalid", "floor": 400, "rate_ok": False,
                "qualified": False, "censored": False, "end_edge_tokens": 200,
                "delivered": 400}})

    # Pauses, missed deadlines, silence and delayed final chunks.
    add("pause_without_release", "20s active with 5s uncovered pause; average 40 passes, floor 0 fails",
        [_session("s0", 0, 20 * S, [[0, 400], [15 * S, 400]])],
        {"s0": {"status": "fail", "floor": 0, "worst_start_ns": 1,
                "rate_ok": True, "qualified": False, "censored": False}})
    add("missed_deadline_under_decode", "one complete 10s window has 399 while average is 66.7",
        [_session("s0", 0, 12 * S, [[0, 400], [10 * S, 399], [11 * S, 1]])],
        {"s0": {"status": "fail", "floor": 399, "worst_start_ns": 1,
                "rate_ok": True, "qualified": False, "censored": False}})
    add("initial_silence", "801 tokens at 10s; [0,10s) has zero, average 40.05 passes",
        [_session("s0", 0, 20 * S, [[10 * S, 801]])],
        {"s0": {"status": "fail", "floor": 0, "worst_start_ns": 0,
                "rate_ok": True, "qualified": False, "censored": False,
                "initial_silence_ns": 10 * S}})
    add("delayed_final_chunk_before_end", "final token at W=end-1 raises right-limit window to 400",
        [_session("s0", 0, W + 1, [[0, 2], [1, 399], [W, 1]])],
        {"s0": {"status": "pass", "floor": 400, "worst_start_ns": 1,
                "rate_ok": True, "qualified": True, "censored": False,
                "delivered": 402}})
    add("delayed_final_chunk_at_end", "final token at active_end cannot raise right-limit window",
        [_session("s0", 0, W + 1, [[0, 2], [1, 399], [W + 1, 1]])],
        {"s0": {"status": "invalid", "floor": 399, "worst_start_ns": 1,
                "rate_ok": True, "qualified": False, "censored": False,
                "end_edge_tokens": 1, "delivered": 401}})

    # Completion status: cancelled partials and truncated tasks.
    add("cancelled_partial", "cancel completion with numeric pass must not qualify",
        [_session("s0", 0, W, [[0, 400]], complete=False, status="cancel", work_target=1000)],
        {"s0": {"status": "incomplete", "floor": 400, "rate_ok": True,
                "qualified": False, "censored": True}})
    add("truncated_length", "length-capped completion cannot establish success",
        [_session("s0", 0, W, [[0, 400]], complete=False, status="length", work_target=1000)],
        {"s0": {"status": "incomplete", "floor": 400, "rate_ok": True,
                "qualified": False, "censored": True}})
    add("truncated_missing_completion", "missing completion is unknown, not success",
        [_session("s0", 0, W, [[0, 400]], complete=False, status=None, work_target=1000)],
        {"s0": {"status": "incomplete", "floor": 400, "rate_ok": True,
                "qualified": False, "censored": True}})

    # Disjoint sessions and domain distinction.
    add("disjoint_sessions", "one failing and one passing session at identical timestamps; never pooled",
        [_session("sess-fail", 0, W, [[0, 399]]),
         _session("sess-pass", 0, W, [[0, 401]])],
        {"sess-fail": {"status": "fail", "floor": 399, "rate_ok": False,
                       "qualified": False, "censored": False},
         "sess-pass": {"status": "pass", "floor": 401, "rate_ok": True,
                       "qualified": True, "censored": False}})
    add("domains_distinguished", "engine commits and callbacks reach 400 at 0; client arrival only 399",
        [_session("s0", 0, W, [[0, 399]],
                  engine_ticks=[0] * 400, callback_ticks=[0] * 400)],
        {"s0": {"status": "fail", "floor": 399, "rate_ok": False,
                "qualified": False, "censored": False}},
        extra={"domain_note": "delivery uses client_chunks only"})
    return cases


def corpus_summary(cases):
    out = []
    for case in cases:
        audited = {s["session"]: audit_session(s) for s in case["sessions"]}
        for sid, exp in case["expect"].items():
            for key, want in exp.items():
                got = audited[sid].get(key)
                if got != want:
                    raise AssertionError(
                        "corpus expectation mismatch %s/%s.%s: got %r want %r"
                        % (case["id"], sid, key, got, want))
        out.append({"id": case["id"], "description": case["description"],
                    "audited": audited})
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description="D235 delivery oracle")
    ap.add_argument("--selfcheck", action="store_true")
    ap.add_argument("--corpus", action="store_true")
    args = ap.parse_args(argv)
    if args.selfcheck:
        print(json.dumps(exhaustive_selfcheck(), sort_keys=True))
        return 0
    if args.corpus:
        print(json.dumps(corpus_summary(build_corpus()), indent=2, sort_keys=True))
        return 0
    exhaustive_selfcheck()
    corpus_summary(build_corpus())
    print("oracle selfcheck and corpus OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
