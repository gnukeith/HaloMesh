"""Steady-decode event simulation (no prefill) under the ported shape rules.

One step = one engine decode step.  Draft availability is drawn first (the
engine's plan_drafts sees the n-gram match before it decides), then the policy
picks a per-stream draft ceiling and a draft source, then rows are priced and
verified.  Tokens are timestamped at step completion (visible-token time).
"""

import bisect
import math
import random
from dataclasses import dataclass, field, replace

from alloc import allocate
from model import SurvivalEstimator
from refmodel import (DEFAULT_ADAPTIVE, DEFAULT_SPEC_MAX_ACTIVE, DEFAULT_SPEC_MULTI_K,
                      DEFAULT_SUFFIX_LIMIT, DEFAULT_SUFFIX_MIN, K_DSPINE2_SLOTS,
                      K_SPEC_BATCH_ROWS, K_SPEC_Q_SLAB_ROWS, SUFFIX_USE_MIN, RefSeqState,
                      batch_draft_counts, committed_tokens, draft_cap, ngram_graded_cap,
                      spec_verify_plan)


@dataclass
class StreamCfg:
    truth: object
    cap: int                  # ceiling on drafts this stream may verify
    drafter_cap: int          # learned-chain length available (dspark 5 / dspine2 8)
    sampled: bool = False     # unfiltered temp>0 -> sharded q rows when learned
    start_pos: int = 409_600  # 409,600-token contexts: ctx_rem is not binding
    max_tokens: int = 0       # 0 == unlimited


@dataclass
class SimConfig:
    streams: list
    horizon_s: float = 60.0
    warmup_s: float = 10.0
    window_s: float = 10.0
    floor_tokens: int = 400
    target_rate: float = 40.0
    t_row: float = 0.008       # seconds per row (cost assumption)
    phi: float = 5.44          # fixed step cost in rows (cost assumption)
    gamma_groups: float = 0.0  # per drafter-group launch, in rows
    dense_q_row: float = 8.0   # dense-q fallback penalty per row, in rows
    concavity: float = 1.0
    rows_cap: int = K_SPEC_BATCH_ROWS
    q_slab: int = K_SPEC_Q_SLAB_ROWS
    suffix_rho: float = 1.0    # fraction of a copied suffix chain that verifies
    grid_s: float = 0.05
    pooled_estimators: bool = False   # "assume equal acceptance" strawman
    drift_at_s: float = None
    drift_map: dict = None

    def groups(self):
        n = len(self.streams)
        mixed = any(s.sampled for s in self.streams) and any(not s.sampled for s in self.streams)
        return math.ceil(n / K_DSPINE2_SLOTS) * (2 if mixed else 1)

    def plan_cost(self, rows):
        """Cost model the allocator plans with (row-time units)."""
        return self.phi + rows ** self.concavity + self.gamma_groups * self.groups()

    def step_seconds(self, rows, dense_rows):
        return self.t_row * (self.plan_cost(rows) + self.dense_q_row * dense_rows)


@dataclass
class StreamState:
    cfg: StreamCfg
    est: dict
    ref: RefSeqState = field(default_factory=RefSeqState)
    pos: int = 0
    emitted: int = 0
    tokens: int = 0
    stamps: list = field(default_factory=list)
    last_probe_step: int = -10 ** 9
    match_len: int = 0
    suffix_len: int = 0
    learned_len: int = 0

    def __post_init__(self):
        self.pos = self.cfg.start_pos


# ---------------------------------------------------------------- policies
class Policy:
    name = "base"

    def decide(self, cfg, states, t, step):
        return [0] * len(states), ["learned"] * len(states)

    def after_step(self, cfg, states, t, step):
        pass


class NoSpec(Policy):
    name = "none"

    def decide(self, cfg, states, t, step):
        return [0] * len(states), ["learned"] * len(states)


class Uniform(Policy):
    def __init__(self, k):
        self.k = k
        self.name = f"uniform{k}"

    def decide(self, cfg, states, t, step):
        sources = ["suffix" if (st.suffix_len and st.match_len >= SUFFIX_USE_MIN) else "learned"
                   for st in states]
        return [self.k] * len(states), sources


class Reference(Policy):
    """Port of E:1594 batch_draft_counts + K:653 draft_cap + S:1105 allocate_drafts."""

    def __init__(self, max_active=DEFAULT_SPEC_MAX_ACTIVE, multi_k=DEFAULT_SPEC_MULTI_K,
                 adaptive=DEFAULT_ADAPTIVE, name=None):
        self.max_active, self.multi_k, self.adaptive = max_active, multi_k, adaptive
        self.name = name or f"ref(ma{max_active},mk{multi_k})"

    def decide(self, cfg, states, t, step):
        n = len(states)
        counts, weights, sources = [], [], []
        for st in states:
            length = st.match_len
            use_suffix = st.suffix_len > 0 and (
                length >= SUFFIX_USE_MIN
                or (length >= DEFAULT_SUFFIX_MIN and st.ref.ema_accept < length))
            src = "suffix" if use_suffix else "learned"
            avail = st.suffix_len if use_suffix else st.learned_len
            cap = draft_cap(n, self.adaptive, self.max_active, self.multi_k, use_suffix,
                            st.ref.is_backed_off(), st.ref.probe_due(), st.ref.ema_accept)
            rows, drafts = spec_verify_plan(min(avail, cap), st.pos, st.emitted, st.cfg.max_tokens)
            counts.append(rows)
            if self.adaptive:
                weights.append(max(1.0, float(drafts)) if use_suffix else st.ref.ema_accept)
            else:
                weights.append(1.0)
            sources.append(src)
        rows, verify = batch_draft_counts(counts, weights, n)
        if not verify:
            return [0] * n, sources
        return [r - 1 for r in rows], sources


class Allocator(Policy):
    """Exact fair (leximin) or aggregate row allocator on estimated survival."""

    def __init__(self, mode="leximin", window_aware=True, probe_period=64, req_cap=8.0,
                 name=None, oracle_tables=False):
        self.mode = mode
        self.window_aware = window_aware
        self.probe_period = probe_period
        self.req_cap = req_cap
        self.oracle_tables = oracle_tables
        self.name = name or ("fair" if mode == "leximin" else "agg")

    def requirement(self, cfg, st, t):
        if not self.window_aware:
            return 1.0
        stamps = st.stamps
        lo = bisect.bisect_right(stamps, t - cfg.window_s)
        in_window = len(stamps) - lo
        oldest = stamps[lo] if lo < len(stamps) else (stamps[0] if stamps else t)
        time_left = (oldest + cfg.window_s) - t
        need = cfg.target_rate if time_left <= 1e-9 else (cfg.floor_tokens - in_window) / time_left
        return min(max(cfg.target_rate, need), self.req_cap * cfg.target_rate)

    def decide(self, cfg, states, t, step):
        n = len(states)
        caps, q_flags, tables, sources = [], [], [], []
        for st in states:
            src = "suffix" if (st.suffix_len and st.match_len >= SUFFIX_USE_MIN) else "learned"
            chain = st.suffix_len if src == "suffix" else st.learned_len
            cap = max(0, min(st.cfg.cap, chain))
            caps.append(cap)
            sources.append(src)
            q_flags.append(bool(st.cfg.sampled and src == "learned"))
            if self.oracle_tables:
                tables.append([1.0 + min(k, chain) if src == "suffix"
                               else st.cfg.truth.table(cap)[k] for k in range(cap + 1)])
            else:
                tables.append(st.est[src].table(cap))
        req = [self.requirement(cfg, st, t) for st in states]
        res = allocate(tables, req, caps, q_flags, cfg.q_slab, cfg.rows_cap, cfg.plan_cost,
                       mode=self.mode)
        k = res["k"]
        if self.probe_period:
            k = self._probe(cfg, states, k, caps, q_flags, step)
        return k, sources

    def _probe(self, cfg, states, k, caps, q_flags, step):
        """One exploratory row for a stream whose next depth is unobserved."""
        n = len(states)
        for off in range(n):
            i = (step + off) % n
            st = states[i]
            if caps[i] <= 0 or step - st.last_probe_step < self.probe_period:
                continue
            target = min(caps[i], st.est["learned"].max_observed_depth() + 1)
            if target <= k[i]:
                continue
            trial = list(k)
            trial[i] = target
            if sum(trial) + n > cfg.rows_cap:
                continue
            if sum(trial[j] for j in range(n) if q_flags[j]) > cfg.q_slab:
                continue
            st.last_probe_step = step
            return trial
        return k


# ---------------------------------------------------------------- metrics
def rolling_windows(stamps, window_s, t_lo, t_hi, grid_s):
    """(tau, count) for every window (tau, tau+window_s], tau on a grid."""
    out = []
    tau = t_lo
    while tau + window_s <= t_hi + 1e-9:
        lo = bisect.bisect_right(stamps, tau)
        hi = bisect.bisect_right(stamps, tau + window_s)
        out.append((tau, hi - lo))
        tau += grid_s
    return out


def window_stats(stamps, cfg, t_lo, t_hi):
    wins = rolling_windows(stamps, cfg.window_s, t_lo, t_hi, cfg.grid_s)
    if not wins:
        return {"min": None, "tau": None, "below": 0, "windows": 0}
    worst = min(wins, key=lambda w: w[1])
    below = sum(1 for _, c in wins if c < cfg.floor_tokens)
    return {"min": worst[1], "tau": worst[0], "below": below, "windows": len(wins)}


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


# ---------------------------------------------------------------- driver
def run_sim(cfg, policy, seed=0):
    rng = random.Random(seed)
    n = len(cfg.streams)
    shared = None
    if cfg.pooled_estimators:
        shared = {"suffix": SurvivalEstimator(max_depth=32),
                  "learned": SurvivalEstimator(max_depth=32)}
    states = []
    for c in cfg.streams:
        est = shared if shared is not None else {
            "suffix": SurvivalEstimator(max_depth=max(16, c.cap)),
            "learned": SurvivalEstimator(max_depth=max(16, c.cap))}
        states.append(StreamState(c, est))
    t, step = 0.0, 0
    viol = {"rows": 0, "slot": 0, "slab": 0}
    dense_steps = dense_rows_total = 0
    rows_total = 0
    while t < cfg.horizon_s:
        step += 1
        if cfg.drift_map and cfg.drift_at_s is not None and t >= cfg.drift_at_s:
            for st in states:
                new = cfg.drift_map.get(st.cfg.truth.name)
                if new is not None and st.cfg.truth is not new:
                    st.cfg = replace(st.cfg, truth=new)
        for st in states:
            length = st.cfg.truth.draw_match(rng)
            st.match_len = length
            st.suffix_len = (min(length, DEFAULT_SUFFIX_LIMIT, ngram_graded_cap(length))
                             if length >= DEFAULT_SUFFIX_MIN else 0)
            st.learned_len = st.cfg.drafter_cap
        k, sources = policy.decide(cfg, states, t, step)
        rows, drafts = [], []
        for i, st in enumerate(states):
            chain = st.suffix_len if sources[i] == "suffix" else st.learned_len
            v, d = spec_verify_plan(min(k[i], chain), st.pos, st.emitted, st.cfg.max_tokens)
            rows.append(v)
            drafts.append(d)
        if sum(rows) > cfg.rows_cap:
            viol["rows"] += 1
        for i, st in enumerate(states):
            if drafts[i] > st.cfg.cap:
                viol["slot"] += 1
        free, dense_rows = cfg.q_slab, 0
        for i, st in enumerate(states):
            if st.cfg.sampled and sources[i] == "learned" and drafts[i]:
                if drafts[i] <= free:
                    free -= drafts[i]
                else:
                    dense_rows += drafts[i]
        if dense_rows:
            viol["slab"] += 1
            dense_steps += 1
            dense_rows_total += dense_rows
        rows_total += sum(rows)
        t_end = t + cfg.step_seconds(sum(rows), dense_rows)
        for i, st in enumerate(states):
            acc = st.cfg.truth.accept(rng, sources[i], drafts[i], st.suffix_len, cfg.suffix_rho)
            remaining = (st.cfg.max_tokens - st.emitted) if st.cfg.max_tokens else 10 ** 9
            tok = committed_tokens(rows[i], acc, remaining)
            st.est[sources[i]].update(drafts[i], acc)
            st.ref.observe(rows[i], tok)
            st.emitted += tok
            st.tokens += tok
            st.pos += tok
            st.stamps.extend([t_end] * tok)
        policy.after_step(cfg, states, t_end, step)
        t = t_end

    span = max(1e-9, t - cfg.warmup_s)
    per = []
    for st in states:
        steady = [s for s in st.stamps if s > cfg.warmup_s]
        gaps = [b - a for a, b in zip(st.stamps, st.stamps[1:])]
        per.append({
            "name": st.cfg.truth.name,
            "rate": len(steady) / span,
            "tokens": st.tokens,
            "win": window_stats(st.stamps, cfg, cfg.warmup_s, t),
            "win_cold": window_stats(st.stamps, cfg, 0.0, t),
            "itl_p99": percentile(gaps, 0.99),
        })
    total_steady = sum(len([s for s in st.stamps if s > cfg.warmup_s]) for st in states)
    return {
        "policy": policy.name,
        "seed": seed,
        "steps": step,
        "t_final": t,
        "rows_mean": rows_total / max(1, step),
        "aggregate_rate": total_steady / span,
        "worst_rate": min(p["rate"] for p in per),
        "worst_stream": min(per, key=lambda p: p["rate"])["name"],
        "worst_window": min(p["win"]["min"] for p in per if p["win"]["min"] is not None),
        "windows_below_floor": sum(p["win"]["below"] for p in per),
        "windows_total": sum(p["win"]["windows"] for p in per),
        "viol": viol,
        "dense_steps": dense_steps,
        "dense_rows": dense_rows_total,
        "per_stream": per,
    }
