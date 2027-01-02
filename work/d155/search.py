#!/usr/bin/env python3
"""Bounded counterexample search/challenger for H + mb7-loop.patch.

Run:
  ulimit -c 0 -f 16384
  PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD python3 search.py
"""
from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any, Callable

from model import (
    ActiveSeq,
    COLD_PREFILL,
    DecodeWindow,
    Ema,
    FLOOR,
    LatencyBudget,
    MS,
    MIXED_FIXED_NS,
    MIXED_GAP,
    MixedBudget,
    Request,
    S,
    StepPlan,
    US,
    WINDOW,
    Worker,
    mixed_chunk_for_budget,
)


def end_offsets(durations: list[int], emissions: list[list[tuple[int, int]]]) -> list[list[int]]:
    return [[durations[si]] * len(emissions[si]) for si in range(len(emissions))]


def make_planner(
    prefill_duration: Callable[[Request, int], int] | int,
    *,
    mixed_mode: str = "micro",
    decode_tokens: int = 1,
    cancel_duration: int = 10 * MS,
    emit_at_end: bool = True,
) -> Callable[[Worker, str, list[tuple[str, Any]]], StepPlan]:
    def planner(worker: Worker, kind: str, slots: list[tuple[str, Any]]) -> StepPlan:
        if kind in ("prefill", "mixed"):
            seq, chunk, last = slots[0][1]
            if kind == "prefill":
                if callable(prefill_duration):
                    dur = prefill_duration(seq.request, chunk)
                else:
                    dur = prefill_duration
            else:
                if mixed_mode == "micro":
                    dec = sum(1 for kk, _ in slots if kk == "decode")
                    fixed = (
                        worker.ema.decode_step_us * US
                        + MIXED_FIXED_NS
                        + worker.ema.prefill_us_per_tok * US * dec
                    )
                    dur = fixed + worker.ema.prefill_us_per_tok * US * chunk
                elif mixed_mode == "overrun":
                    dur = 60 * MS
                else:
                    dur = 25 * MS
            emissions: list[list[tuple[int, int]]] = []
            for kk, payload in slots:
                if kk == "prefill":
                    emissions.append([(200, 0)] if payload[2] else [])
                elif kk == "decode":
                    emissions.append([(100, 0)] * decode_tokens)
                else:
                    emissions.append([])
            offs = [
                [(dur if emit_at_end else 0)] * len(em)
                for em in emissions
            ]
            return StepPlan(duration_ns=dur, emissions=emissions, emit_offsets_ns=offs)
        if kind == "decode":
            dur = worker.ema.decode_step_us * US
            emissions = [[(100, 0)] * decode_tokens for _ in slots]
            offs = [[(dur if emit_at_end else 0)] * len(em) for em in emissions]
            return StepPlan(duration_ns=dur, emissions=emissions, emit_offsets_ns=offs)
        if kind == "cancel":
            return StepPlan(duration_ns=cancel_duration, emissions=[[] for _ in slots])
        return StepPlan(duration_ns=10 * MS, emissions=[[] for _ in slots])

    return planner


def self_tests() -> dict[str, Any]:
    ms = MS
    at = 0
    late = {}
    for is_late in (False, True):
        h = DecodeWindow()
        h.record(at, 1)
        h.record(at + 9990 * ms, 399)
        late[str(is_late)] = h.record(at + 10 * S + (1 if is_late else 0), 2)
    assert late == {"False": True, "True": False}

    start = 0
    now = start + 9975 * ms
    slow = DecodeWindow()
    slow.record(start, 1)
    slow.record(now, 399)
    fast = DecodeWindow()
    fast.record(now, 400)
    b = MixedBudget(10 * ms, 250 * US, 250 * ms, 512)
    grants = [
        b.grant([fast, slow], now, age, False, other)
        for age, other in [(0, False), (225 * ms, False), (236 * ms, False), (225 * ms, True)]
    ]
    assert grants == [50, 50, None, None]
    assert b.grant([fast] * 8, now, 0, True, False) == 376
    assert b.grant([fast] * 2, now, 0, False, False) == 512
    assert b.grant([], now, 0, False, False) is None

    # cold-v2 warm_age_ns grid from compare-v1/cold-v2/cohort.rs
    w = Worker()
    active = [
        ActiveSeq(0, DecodeWindow(), True, Request(1, 1, 409600, 4), 1, 1, 0, 0, 409600, 409600, 409600, 4),
        ActiveSeq(0, DecodeWindow(), True, Request(2, 2, 409600, 4), 2, 2, 0, 0, 409600, 409600, 409600, 4),
    ]
    active[0].prefill_done = True
    anchor = 0
    active[1].progress_at = anchor
    expected = [
        (0, (1, 51)),
        (225_000_000, (1, 51)),
        (225_000_001, (1, 50)),
        (233_750_000, (1, 16)),
        (233_750_001, None),
        (250_000_000, None),
    ]
    for age, exp in expected:
        got = w.adaptive_chunk(
            active,
            [0],
            1,
            1,
            anchor + age,
            MixedBudget(10_000 * US, 250 * US, 120_000 * US, 512),
        )
        assert got == exp, (age, got, exp)
    # Direct DecodeWindow boundary counterexample with per-step counts <=8 and
    # inter-record gaps <=250 ms. Every record() call returns true. After the
    # final call, a complete right-shifted 10 s window has only 399 tokens.
    h = DecodeWindow()
    t0 = 0
    ok_all = True
    ok_all &= h.record(t0, 2)
    for i in range(1, 50):
        ok_all &= h.record(t0 + i * 200 * ms, 8)  # 392 more; total 394
    ok_all &= h.record(t0 + 9950 * ms, 6)        # 400 total, gap 150 ms
    final_ok = h.record(t0 + 10 * S, 1)          # equality accepted, gap 50 ms
    ok_all &= final_ok
    tokens = [t0] * 2 + [
        t for i in range(1, 50) for t in [t0 + i * 200 * ms] * 8
    ] + [t0 + 9950 * ms] * 6 + [t0 + 10 * S]
    count_right = sum(1 for t in tokens if t0 + 1 <= t < t0 + 10 * S + 1)
    assert ok_all and final_ok and count_right == 399, (ok_all, final_ok, count_right)
    return {
        "late_record": late,
        "mixed_budget_grants": grants,
        "cold_v2_warm_age": "match",
        "duplicate_boundary_record_all_true": ok_all,
        "duplicate_boundary_right_window_count": count_right,
    }


def run_zero_work_refusal(
    *,
    patch: bool,
    short_ms: int = 260,
    cold_ms: int = 10,
    short_total: int = 4096,
    short_max_tokens: int = 2,
    cold_max_tokens: int = 1,
) -> Worker:
    """S0: two simultaneous admissions, shorter prompt runs first > MIXED_GAP."""
    w = Worker(patch=patch, ema=Ema(prefill_us_per_tok=250, decode_step_us=10_000), solo_prefill_chunk=4096)
    w.engine_plan = make_planner(
        lambda req, chunk: (short_ms * MS if req.rid == 2 else cold_ms * MS),
        mixed_mode="micro",
    )
    w.enqueue(Request(1, 1, COLD_PREFILL, cold_max_tokens, lease_admitted_at=0), 0)
    w.enqueue(Request(2, 2, short_total, short_max_tokens, lease_admitted_at=0), 0)
    w.run(max_iters=2000)
    return w


def make_interleave_refusal(patch: bool = True, b_ms: int = 260) -> Worker:
    """S1 text-only: C pending cancel blocks YOCO; patch hands a step to B; A rejected."""
    w = Worker(patch=patch, ema=Ema(prefill_us_per_tok=250, decode_step_us=10_000), solo_prefill_chunk=4096)
    w.engine_plan = make_planner(
        lambda req, chunk: (b_ms * MS if req.rid == 3 else 10 * MS),
        mixed_mode="micro",
    )
    # rid1 C=short max_tokens=1 -> parks? no session, terminal -> pending cancel packed into A's first step
    w.enqueue(Request(1, 1, 32, 1, lease_admitted_at=0), 0)
    # rid2 A=cold max_tokens=2
    w.enqueue(Request(2, 2, COLD_PREFILL, 2, lease_admitted_at=0), 0)
    # rid3 B=short 4096 max_tokens=2 arrives during C's first step (5ms)
    w.enqueue(Request(3, 3, 4096, 2, lease_admitted_at=5 * MS), 5 * MS)
    w.run(max_iters=4000)
    return w


def make_reset_400(
    *,
    purge_ms: int | None,
    cancel_ms: int = 25,
    d_max: int = 1000,
    patch: bool = True,
    client_delay_ns: int = 0,
    ttl_ms: int | None = None,
) -> Worker:
    """S2: E parks (user 2); D(15 rows)+A(cold) enter mixed; purge or TTL expiry -> cancel."""
    w = Worker(
        patch=patch,
        ema=Ema(prefill_us_per_tok=250, decode_step_us=10_000),
        solo_prefill_chunk=4096,
        session_ttl=(ttl_ms * MS if ttl_ms is not None else 60 * S),
    )
    base_planner = make_planner(
        lambda req, chunk: 10 * MS,
        mixed_mode="micro",
        cancel_duration=cancel_ms * MS,
    )

    def plan(worker: Worker, kind: str, slots: list[tuple[str, Any]]) -> StepPlan:
        p = base_planner(worker, kind, slots)
        p.client_delay_ns = client_delay_ns
        return p

    w.engine_plan = plan
    # E: user 2, prompt 15 (<16 so prefill EMA rows not updated), parks after one token.
    w.enqueue(
        Request(1, 2, 15, 1, session_key=(2, 1, 0, b"e"), park_on_finish=True, lease_admitted_at=0),
        0,
    )
    # D: user 1, prompt 15, long output; first token at 20 ms; mixed steps then 25 ms.
    w.enqueue(Request(2, 1, 15, d_max, lease_admitted_at=10 * MS), 10 * MS)
    # A: user 1, cold 409600 prompt, max_tokens=1; keeps mixed active.
    w.enqueue(Request(3, 1, COLD_PREFILL, 1, lease_admitted_at=10 * MS), 10 * MS)
    if purge_ms is not None:
        w.schedule_purge(2, purge_ms * MS)
    w.run(max_iters=250_000)
    return w


def make_overwrite_fixture() -> dict[str, Any]:
    """Fixture-level simultaneous completion overwrite (direct ActiveSeq state, like ffi tests)."""
    now = 1000 * MS
    w = Worker(now=now, patch=True, ema=Ema(prefill_us_per_tok=250, decode_step_us=10_000))
    w.engine_plan = make_planner(10 * MS, mixed_mode="overrun", decode_tokens=1)
    a_req = Request(1, 1, COLD_PREFILL, 1, lease_admitted_at=now - 200 * MS)
    b_req = Request(2, 2, 15, 1000, lease_admitted_at=now - 200 * MS)
    a = ActiveSeq(
        now - 200 * MS,
        DecodeWindow(),
        True,
        a_req,
        1,
        1,
        0,
        0,
        COLD_PREFILL,
        COLD_PREFILL,
        COLD_PREFILL,
        1,
        prefill_offset=COLD_PREFILL - 16,
        prefill_done=False,
        last_pos=COLD_PREFILL - 17,
    )
    b = ActiveSeq(
        now - 200 * MS,
        DecodeWindow(),
        True,
        b_req,
        2,
        2,
        0,
        0,
        15,
        15,
        15,
        1000,
        prefill_done=True,
        last_pos=14,
    )
    a.touched_engine = True
    b.touched_engine = True
    w.active = [b, a]  # c
    # Need cold=A; order doesn't matter for oldest_cold; chosen=A.
    w.active = [a, b]
    w.run_mixed_batch(1)
    post = [e for e in w.events if e["kind"] == "reject_post_step"]
    return {
        "a_terminal_after": a.terminal,
        "b_terminal_after": b.terminal,
        "reject_post_step": post,
        "steps": len(w.step_records),
        "step": w.step_records[-1] if w.step_records else None,
        "overwrite_ok": bool(post and post[0]["overwritten"] and post[0]["overwritten"][0] == "ok"),
    }


def search_shortest_semantic() -> dict[str, Any]:
    """Bounded grid: <=2 requests, <=3 arrival patterns, <=2 engine steps to refusal.

    We enumerate request types, lease ages, and deterministic step durations. The
    search stops when a rejection occurs; max_iters=300 caps long pure-prefill
    controls. Negative controls include the same schedule with duration 230 ms
    (below the 250 ms age threshold minus fixed budget) and patch off.
    """
    types = [
        ("cold_m1", COLD_PREFILL, 1),
        ("short4096_m2", 4096, 2),
        ("short32_m1", 32, 1),
    ]
    durations = [10 * MS, 234 * MS, 235 * MS, 260 * MS]
    patterns = [
        ("both0", [(0, 0), (1, 0)]),
        ("b_during_a", [(0, 0), (1, 5 * MS)]),
        ("a_during_b", [(1, 0), (0, 5 * MS)]),
    ]
    best: dict[str, Any] | None = None
    tested = 0
    rejects = 0
    for n1, t1, m1 in types:
        for n2, t2, m2 in types:
            for pname, arrivals in patterns:
                for lease_off1 in (0,):
                    for lease_off2 in (0,):
                        for d1 in durations:
                            for d2 in durations:
                                w = Worker(
                                    patch=True,
                                    ema=Ema(prefill_us_per_tok=250, decode_step_us=10_000),
                                    solo_prefill_chunk=4096,
                                )
                                w.engine_plan = make_planner(
                                    lambda req, chunk, d1=d1, d2=d2: (d1 if req.rid == 1 else d2),
                                    mixed_mode="micro",
                                )
                                # Arrival list: (rid, type index, arrival time, lease origin)
                                r1 = Request(
                                    1, 1, t1, m1, lease_admitted_at=arrivals[0][1] + lease_off1
                                )
                                r2 = Request(
                                    2, 2, t2, m2, lease_admitted_at=arrivals[1][1] + lease_off2
                                )
                                w.enqueue(r1, arrivals[0][1])
                                w.enqueue(r2, arrivals[1][1])
                                try:
                                    w.run(max_iters=300)
                                except RuntimeError:
                                    pass
                                tested += 1
                                rej = [e for e in w.events if e["kind"] == "reject_pre_step"]
                                if not rej:
                                    continue
                                rejects += 1
                                ev = rej[0]
                                # only accept a refusal that occurs before a mixed step for that request
                                # (offset==0; zero prefill chunks executed for it)
                                prefill_steps_for_rid = 0
                                for r in w.step_records:
                                    if r["t_end"] > ev["t"]:
                                        break
                                    if r["kind"] == "prefill" and r["slots"]:
                                        sid = r["slots"][0][1]["seq_id"]
                                        if w.seq_rid.get(sid) == ev["rid"]:
                                            prefill_steps_for_rid += 1
                                if prefill_steps_for_rid != 0 or ev["offset"] != 0:
                                    continue
                                steps_to_rej = sum(1 for r in w.step_records if r["t_end"] <= ev["t"])
                                cand = {
                                    "steps_to_reject": steps_to_rej,
                                    "requests": 2,
                                    "reject_time_ns": ev["t"],
                                    "age_ns": ev["age"],
                                    "types": [n1, n2],
                                    "arrivals": [(a, x) for a, x in arrivals],
                                    "lease_offsets": [lease_off1, lease_off2],
                                    "durations": [d1, d2],
                                    "pattern": pname,
                                    "rejected_rid": ev["rid"],
                                    "rejected_offset": ev["offset"],
                                }
                                key = (cand["steps_to_reject"], cand["reject_time_ns"], pname, n1, n2)
                                if best is None or key < (
                                    best["steps_to_reject"],
                                    best["reject_time_ns"],
                                    best["pattern"],
                                    best["types"][0],
                                    best["types"][1],
                                ):
                                    best = cand
    return {"tested": tested, "reject_runs": rejects, "best": best}


def search_400_reset() -> dict[str, Any]:
    """Bounded purge-time and cancel-duration sweep for S2."""
    hits: list[dict[str, Any]] = []
    tested = 0
    for cancel_ms in (5, 10, 25):
        for purge_ms in range(200, 9501, 200):
            w = make_reset_400(purge_ms=purge_ms, cancel_ms=cancel_ms)
            tested += 1
            ev = w.engine_400_violations()
            cl = w.client_400_violations()
            if ev or cl:
                # report the earliest complete window of the active request
                v = (ev or cl)[0]
                hits.append(
                    {
                        "purge_ms": purge_ms,
                        "cancel_ms": cancel_ms,
                        "engine_violations": len(ev),
                        "client_violations": len(cl),
                        "sample": v,
                    }
                )
                break  # earliest purge for this cancel duration
    # Controls
    no_purge = make_reset_400(purge_ms=None, cancel_ms=25)
    late_purge = make_reset_400(purge_ms=9500, cancel_ms=25)
    control_230 = run_zero_work_refusal(patch=True, short_ms=230, cold_ms=10)
    control_patch_off = make_interleave_refusal(patch=False, b_ms=260)
    c230_rej_early = [
        e for e in control_230.events if e["kind"].startswith("reject") and e["t"] < 1 * S
    ]
    c230_rej_all = [e for e in control_230.events if e["kind"].startswith("reject")]
    return {
        "tested": tested,
        "first_hit_per_cancel_ms": hits,
        "chosen": {"purge_ms": 1000, "cancel_ms": 25, "d_max": 1000},
        "negative_controls": {
            "no_purge_engine_violations": len(no_purge.engine_400_violations()),
            "no_purge_client_violations": len(no_purge.client_400_violations()),
            "late_purge_engine_violations": len(late_purge.engine_400_violations()),
            "late_purge_client_violations": len(late_purge.client_400_violations()),
            "s0_230ms_early_rejections_lt1s": c230_rej_early,
            "s0_230ms_latest_rejection_ns": c230_rej_all[-1]["t"] if c230_rej_all else None,
            "s0_230ms_mixed_steps": sum(1 for r in control_230.step_records if r["kind"] == "mixed"),
            "s1_patch_off_rejections": [
                e for e in control_patch_off.events if e["kind"].startswith("reject")
            ],
            "s1_patch_off_completed": control_patch_off.completed,
        },
    }


def idle_return_probe() -> dict[str, Any]:
    w = Worker(patch=True, ema=Ema(prefill_us_per_tok=250, decode_step_us=10_000))
    w.engine_plan = make_planner(10 * MS, mixed_mode="micro")
    key = (7, 1, 0, b"idle")
    w.enqueue(
        Request(
            1,
            7,
            15,
            1,
            session_key=key,
            park_on_finish=True,
            lease_admitted_at=0,
        ),
        0,
    )
    # Turn 2 after 1 s idle: prefix 16 (15 + emitted turn-1 token) + suffix 15.
    w.enqueue(
        Request(
            2,
            7,
            31,
            1,
            session_key=key,
            park_on_finish=True,
            lease_admitted_at=1000 * MS,
        ),
        1000 * MS,
    )
    w.run(max_iters=1000)
    admits = [e for e in w.events if e["kind"] == "admit" and e["rid"] == 2]
    return {
        "admit": admits[0] if admits else None,
        "completed": w.completed,
        "progress_at_uses_turn2_lease": bool(
            admits and admits[0]["progress_at"] == 1000 * MS and admits[0]["resumed"]
        ),
        "stale_turn1_not_used": bool(admits and admits[0]["progress_at"] != 0),
    }


def client_timing_separation() -> dict[str, Any]:
    """Pure timing counterexample: engine rate 50 tok/s, one 3 s client delivery stall.

    Engine completions occur every 20 ms for 12 s (600 tokens). Client receives
    the same except 150 tokens produced in [7.5 s, 10.5 s) are delivered in a
    burst at 10.5 s (within the 1024-slot token ring). Engine windows have 500
    tokens; client window [0,10 s) has 375.
    """
    engine = [i * 20 * MS for i in range(600)]
    client: list[int] = []
    for t in engine:
        if 7500 * MS <= t < 10500 * MS:
            client.append(10500 * MS)
        else:
            client.append(t)
    def min_window(times: list[int], first: int, end: int) -> int:
        starts = {first, end - WINDOW}
        for t in times:
            if first < t + 1 <= end - WINDOW:
                starts.add(t + 1)
        best = 10**9
        for s in sorted(starts):
            e = s + WINDOW
            if s < first or e > end:
                continue
            c = sum(1 for t in times if s <= t < e)
            best = min(best, c)
        return best
    return {
        "engine_min_window": min_window(engine, engine[0], engine[-1]),
        "client_min_window": min_window(client, client[0], 12 * S),
        "ring_capacity": 1024,
        "stalled_tokens": 150,
        "window": {"start_ns": 0, "end_ns": WINDOW},
        "client_count_0_10s": sum(1 for t in client if 0 <= t < WINDOW),
        "engine_count_0_10s": sum(1 for t in engine if 0 <= t < WINDOW),
    }


def main() -> None:
    out: dict[str, Any] = {}
    out["self_tests"] = self_tests()

    s0 = run_zero_work_refusal(patch=True, short_ms=260)
    out["S0_zero_work_refusal"] = {
        "steps": [
            {"start": r["t_start"], "end": r["t_end"], "kind": r["kind"], "slots": r["slots"]}
            for r in s0.step_records[:4]
        ],
        "events": [
            {k: v for k, v in e.items() if k not in ("dry",)}
            for e in s0.events
            if e["kind"] in ("admit", "interleave", "reject_pre_step", "reject_post_step", "complete")
        ],
        "completed": s0.completed,
    }

    s1_on = make_interleave_refusal(patch=True, b_ms=260)
    s1_off = make_interleave_refusal(patch=False, b_ms=260)
    out["S1_interleave_refusal"] = {
        "patch_on_rejections": [e for e in s1_on.events if e["kind"].startswith("reject")],
        "patch_on_steps": [
            {"start": r["t_start"], "end": r["t_end"], "kind": r["kind"], "slots": r["slots"]}
            for r in s1_on.step_records[:5]
        ],
        "patch_off_rejections": [e for e in s1_off.events if e["kind"].startswith("reject")],
        "patch_off_completed": s1_off.completed,
        "patch_off_steps_to_finish": s1_off.steps_executed,
    }

    s2_idle = make_reset_400(purge_ms=None, cancel_ms=25, ttl_ms=1000)
    s0_off = run_zero_work_refusal(patch=False, short_ms=260)
    s2 = make_reset_400(purge_ms=1000, cancel_ms=25)
    ev = s2.engine_400_violations()
    cl = s2.client_400_violations()
    out["S2_reset_400"] = {
        "engine_violations": len(ev),
        "client_violations": len(cl),
        "sample_engine": ev[0] if ev else None,
        "sample_client": cl[0] if cl else None,
        "purge_event": [e for e in s2.events if e["kind"] == "purge"],
        "reject_events": [e for e in s2.events if e["kind"].startswith("reject")],
        "D_completion": [c for c in s2.completed if c["rid"] == 2],
        "windows_eps_counts": {
            str(eps): sum(
                1
                for t in [e["t"] for e in s2.token_events_engine if e["rid"] == 2]
                if 20_000_000 + eps <= t < 20_000_000 + WINDOW + eps
            )
            for eps in (1, 1 * MS, 10 * MS, 20 * MS, 24_999_999)
        },
    }

    out["S2_idle_expiry_ttl_1000ms"] = {
        "engine_violations": len(s2_idle.engine_400_violations()),
        "client_violations": len(s2_idle.client_400_violations()),
        "sample_engine": (s2_idle.engine_400_violations()[:1] or [None])[0],
        "park_expire": [e for e in s2_idle.events if e["kind"] == "park_expire"],
    }
    out["S0_patch_off"] = {
        "rejections": [e for e in s0_off.events if e["kind"].startswith("reject")],
        "completed": s0_off.completed,
    }
    out["idle_return_probe"] = idle_return_probe()
    out["overwrite_fixture"] = make_overwrite_fixture()
    out["self_test_scheduler"] = "all exact H scheduler expectations matched"
    out["bounded_search_shortest_semantic"] = search_shortest_semantic()
    out["bounded_search_400_reset"] = search_400_reset()
    out["client_timing_separation"] = client_timing_separation()

    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
