#!/usr/bin/env python3
"""md1 local fixture generator.

Deterministic, bounded, synthetic event streams that follow the field contract of
cycle/compare-v1/events.md. Nothing here opens a socket, spawns a process, touches a
device or a target: it only builds Python data structures.

Every stream produced here is a fixture. A fixture may never be reported as a primary
run or as a hardware speed measurement; the controller enforces that independently.
"""
from __future__ import annotations

MASK64 = (1 << 64) - 1
MAX_STREAMS = 8
MAX_STEPS = 4096
MAX_EVENTS = 400_000
DEFAULT_CYCLE = (1, 3, 2, 4, 1, 2, 3, 2)
DEFAULT_PROFILE = {
    "streams": 2,
    "steps": 600,
    "base_period_ns": 20_000_000,
    "period_jitter_bp": 100,
    "commits_cycle": DEFAULT_CYCLE,
    "draft_offered": 4,
    "history_tokens": 4096,
    "reserve_tokens": 16384,
    "speculative_tokens": 256,
    "prefix_hit": True,
    "prefill_ns": 12_000_000,
    "violation": None,
}


class Gen:
    """splitmix64 with explicit masking; every bound is checked before use."""

    def __init__(self, seed: int):
        if not isinstance(seed, int) or seed < 0 or seed > MASK64:
            raise ValueError("seed out of range")
        self.state = seed & MASK64

    def next_u64(self) -> int:
        self.state = (self.state + 0x9E3779B97F4A7C15) & MASK64
        z = self.state
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK64
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK64
        return z ^ (z >> 31)

    def below(self, n: int) -> int:
        if not isinstance(n, int) or n <= 0 or n > MAX_EVENTS:
            raise ValueError("bound out of range: %r" % (n,))
        return self.next_u64() % n

    def jitter_bp(self, bp: int) -> int:
        if not isinstance(bp, int) or bp < 0 or bp > 5000:
            raise ValueError("jitter out of range: %r" % (bp,))
        return self.below(2 * bp + 1) - bp


def derive(*parts) -> int:
    acc = 0x243F6A8885A308D3
    for p in parts:
        for ch in str(p).encode("utf-8"):
            acc = ((acc ^ ch) * 0x100000001B3) & MASK64
        acc = ((acc ^ (acc >> 29)) * 0x9E3779B97F4A7C15) & MASK64
    return acc


def _check_profile(profile):
    p = dict(DEFAULT_PROFILE)
    p.update(profile or {})
    if not 1 <= p["streams"] <= MAX_STREAMS:
        raise ValueError("streams out of bounds")
    if not 1 <= p["steps"] <= MAX_STEPS:
        raise ValueError("steps out of bounds")
    if p["base_period_ns"] <= 0:
        raise ValueError("base_period_ns must be positive")
    cyc = tuple(p["commits_cycle"])
    if not cyc or any(c < 1 or c > p["draft_offered"] + 1 for c in cyc):
        raise ValueError("commits_cycle entries must be 1..draft_offered+1")
    if p["violation"] not in (None, "shared_history", "cross_arm_cache", "overrun",
                              "short_headroom", "restore_failed", "censored",
                              "missing_field", "stall", "identity_mismatch",
                              "domain_mix", "no_completion"):
        raise ValueError("unknown violation %r" % (p["violation"],))
    return p


def make_arm(arm: str, tree_sha256: str, pair: int, slot: str, epoch: int,
             arm_seed: int, profile=None, foreign=None) -> dict:
    """Build one arm run. `foreign` supplies the other arm's ids for violation fixtures."""
    p = _check_profile(profile)
    v = p["violation"]
    foreign = foreign or {}
    streams = p["streams"]
    steps = p["steps"]
    cycle = tuple(p["commits_cycle"])

    if v == "short_headroom":
        p["history_tokens"] = 1_040_000
    if v == "identity_mismatch":
        tree_sha256 = "0" * 64

    gen = Gen(arm_seed)
    history_ids, seeds, cache_keys = [], [], []
    for i in range(streams):
        if v == "shared_history" and "history_ids" in foreign:
            history_ids.append(foreign["history_ids"][i % len(foreign["history_ids"])])
            seeds.append(foreign["seeds"][i % len(foreign["seeds"])])
        else:
            seeds.append(derive(arm_seed, "stream", i))
            history_ids.append("hist-%016x" % derive(arm_seed, "hist", i))
        if v == "cross_arm_cache" and "cache_keys" in foreign:
            cache_keys.append(foreign["cache_keys"][i % len(foreign["cache_keys"])])
        else:
            cache_keys.append("pfx-%016x" % derive(arm_seed, "cache", i))

    events = []
    ordinals = [0] * streams
    token_counter = [0] * streams

    def emit(kind, t, stream=None, step=None, **extra):
        if len(events) >= MAX_EVENTS:
            raise ValueError("event budget exceeded")
        ev = {
            "arm": arm,
            "repeat": pair,
            "slot": slot,
            "request": None if stream is None else "req-%d-%d" % (pair, stream),
            "stream": stream,
            "step": step,
            "engine_slot": stream,
            "rank": 0,
            "domain": "arm",
            "time_ns": int(t),
            "kind": kind,
            "ordinal": None if stream is None else ordinals[stream],
            "count": None if stream is None else ordinals[stream] + 1,
        }
        if stream is not None:
            ordinals[stream] += 1
        ev.update(extra)
        events.append(ev)

    # admission and prefix path
    prefill_end = 0
    for i in range(streams):
        emit("arrival", 0, i)
        emit("queue", 500_000, i)
        hit = bool(p["prefix_hit"])
        emit("prefix_lookup", 1_000_000, i, key=cache_keys[i], hit=hit, epoch=epoch)
        if hit:
            status = "failed" if v == "restore_failed" else "ok"
            emit("restore", 2_000_000, i, key=cache_keys[i], status=status, epoch=epoch)
        reused = p["history_tokens"] if (hit and v != "restore_failed") else 0
        executed = 0 if reused else p["history_tokens"]
        emit("prefill_begin", 3_000_000, i, input_count=p["history_tokens"])
        end = 3_000_000 + p["prefill_ns"]
        fields = {"input_count": p["history_tokens"], "reused": reused}
        if v != "missing_field":
            fields["executed"] = executed
        emit("prefill_end", end, i, **fields)
        emit("first_engine_token", end + 1_000, i)
        prefill_end = max(prefill_end, end + 1_000)

    # batched steps
    t = prefill_end
    deliveries = [[] for _ in range(streams)]
    step_starts = []
    for s in range(steps):
        period = p["base_period_ns"] * (10_000 + gen.jitter_bp(p["period_jitter_bp"])) // 10_000
        if v == "stall" and steps // 2 <= s < steps // 2 + 40:
            period *= 25
        step_start = t
        step_starts.append(step_start)
        for i in range(streams):
            commits = cycle[(s + derive(seeds[i], "phase") % len(cycle)) % len(cycle)]
            accepted = commits - 1
            offered = p["draft_offered"]
            realized = min(offered, accepted + 1)
            eligible = realized
            executed = eligible
            rejected = eligible - accepted
            discarded = 0
            unused = offered - realized
            emit("proposal_offer", step_start, i, s, offered=offered)
            emit("realized_draft", step_start + period // 10, i, s, realized=realized)
            emit("verification", step_start + period // 4, i, s,
                 eligible=eligible, executed=executed, rejected=rejected,
                 discarded=discarded, unused=unused, replay=0)
            emit("accepted_prefix", step_start + period // 2, i, s, accepted=accepted)
            if accepted == offered:
                emit("bonus", step_start + period // 2 + 1000, i, s, tokens=1)
            else:
                emit("correction", step_start + period // 2 + 1000, i, s, tokens=1)
            for j in range(commits):
                emit("target_commit", step_start + period // 2 + 2000 + j, i, s,
                     tokens=1, token="tok-%d-%d" % (i, token_counter[i]))
                token_counter[i] += 1
            emit("callback", step_start + (period * 9) // 10, i, s)
            dt = step_start + (period * 95) // 100
            emit("client_receipt", dt, i, s, tokens=commits)
            deliveries[i].append((dt, commits))
        t += period

    arm_end = t
    for i in range(streams):
        if deliveries[i]:
            third = deliveries[i][min(2, len(deliveries[i]) - 1)][0]
            emit("reasoning_event", third - 1, i)
            emit("first_visible_answer", third, i)
        if v not in ("no_completion", "censored"):
            emit("completion", arm_end + 1_000, i, status="ok")
    if v == "censored":
        # a genuinely truncated stream: cut on a step boundary so no step is half present
        cut_step = steps // 2
        cut_t = step_starts[cut_step]
        events = [e for e in events
                  if not (e["stream"] == 0
                          and ((e["step"] is not None and e["step"] >= cut_step)
                               or (e["step"] is None and e["time_ns"] >= cut_t)))]
    if v == "overrun":
        for e in events[-4:]:
            e["time_ns"] += 5_000_000_000
    if v == "domain_mix":
        for e in events:
            if e["kind"] == "client_receipt":
                e["domain"] = "client"

    events.sort(key=lambda e: (e["time_ns"], e["stream"] if e["stream"] is not None else -1,
                               e["kind"]))
    duration = arm_end + 1_000

    return {
        "arm": arm,
        "tree_sha256": tree_sha256,
        "pair": pair,
        "slot": slot,
        "cache_epoch": epoch,
        "declared": {
            "streams": streams,
            "steps": steps,
            "history_tokens": [p["history_tokens"]] * streams,
            "reserve_tokens": p["reserve_tokens"],
            "speculative_tokens": p["speculative_tokens"],
            "duration_ns": duration,
            "primary": False,
            "fixture": True,
        },
        "history_ids": history_ids,
        "seeds": seeds,
        "cache_keys": cache_keys,
        "events": events,
    }