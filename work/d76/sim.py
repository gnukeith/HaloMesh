"""Steady-decode event simulation (no prefill) under the ported shape rules.

One step = one engine decode step.  Draft availability is drawn first (the
engine's plan_drafts sees the n-gram match before it decides), then the policy
picks a per-stream draft ceiling and a draft source, then rows are priced and
verified.  Tokens are timestamped at step completion (visible-token time).

Window metrics are exact over all real tau boundaries (not a grid); a grid
variant is kept for the grid-vs-exact error check.
"""

import bisect
import math
import random
from dataclasses import dataclass, field, replace

from alloc import allocate
from model import (FlatExtrapEstimator, SurvivalEstimator,
                   suffix_table_for_chain)
from refmodel import (DEFAULT_ADAPTIVE, DEFAULT_SPEC_MAX_ACTIVE,
                      DEFAULT_SPEC_MULTI_K, DEFAULT_SUFFIX_LIMIT,
                      DEFAULT_SUFFIX_MIN, HM_CONTEXT_MAX,
                      HM_STEP_MAX_SLOTS, K_DSPINE2_SLOTS,
                      K_MAX_DRAFT_BLOCK, K_SPEC_BATCH_ROWS, K_SPEC_MAX_DRAFTS,
                      K_SPEC_MAX_ROWS, K_SPEC_Q_SLAB_ROWS, RefSeqState,
                      adaptive_k_star, batch_draft_counts, committed_tokens,
                      dense_q_rows, draft_cap, ngram_graded_cap,
                      spec_verify_plan, suffix_use_rule)


@dataclass
class StreamCfg:
    truth: object
    cap: int                  # ceiling on drafts this stream may verify
    drafter_cap: int          # learned-chain length available (dspark 5 / dspine2 8)
    sampled: bool = False     # unfiltered temp>0 -> sharded q rows when learned
    start_pos: int = 409_600  # 409,600-token contexts: ctx_rem is not binding
    max_tokens: int = 0       # 0 == unlimited
    suffix_limit: int = DEFAULT_SUFFIX_LIMIT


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
    pooled_estimators: bool = False
    drift_at_s: float = None
    drift_map: dict = None
    max_steps: int = 200_000
    est_prior: tuple = (1.0, 1.0)
    est_pessimism: float = 0.75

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
    flat: dict
    mean: dict = None
    ucb1: dict = None
    ucb2: dict = None
    ref: RefSeqState = field(default_factory=RefSeqState)
    pos: int = 0
    emitted: int = 0
    tokens: int = 0
    stamps: list = field(default_factory=list)
    last_probe_step: int = -10 ** 9
    match_len: int = 0
    suffix_len: int = 0
    learned_len: int = 0
    proposed_drafts: int = 0
    accepted_drafts: int = 0
    rows_seen: int = 0
    done: bool = False
    finish_t: float = None
    probe_tries: dict = field(default_factory=dict)

    def __post_init__(self):
        self.pos = self.cfg.start_pos


def source_for(st):
    """Reference source selector: S:1188 dominant (n>=6) + short fallback."""
    if st.suffix_len > 0 and suffix_use_rule(st.suffix_len, st.ref.ema_accept):
        return "suffix"
    return "learned"


def chain_for(st, source):
    return st.suffix_len if source == "suffix" else st.learned_len


def draft_limit(cfg, st, source):
    """Effective drafts allowed by S:202 spec_verify_plan and per-slot cap."""
    chain = chain_for(st, source)
    ctx_rem = max(0, HM_CONTEXT_MAX - st.pos)
    out_rem = K_SPEC_MAX_ROWS if st.cfg.max_tokens == 0 else max(0, st.cfg.max_tokens - st.emitted)
    if ctx_rem <= 0 or out_rem <= 0:
        return 0
    return max(0, min(st.cfg.cap, chain, K_SPEC_MAX_DRAFTS,
                      ctx_rem - 1, out_rem - 1))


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
        sources = [source_for(st) for st in states]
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
            src = source_for(st)
            avail = min(chain_for(st, src), st.cfg.cap)
            cap = draft_cap(n, self.adaptive, self.max_active, self.multi_k,
                            src == "suffix", st.ref.is_backed_off(),
                            st.ref.probe_due(), st.ref.ema_accept)
            rows, drafts = spec_verify_plan(min(avail, cap), st.pos, st.emitted,
                                            st.cfg.max_tokens)
            counts.append(rows)
            if self.adaptive:
                weights.append(max(1.0, float(drafts)) if src == "suffix"
                               else st.ref.ema_accept)
            else:
                weights.append(1.0)
            sources.append(src)
        rows, verify = batch_draft_counts(counts, weights, n)
        if not verify:
            return [0] * n, sources
        return [r - 1 for r in rows], sources


class SchedAdaptive(Policy):
    """Control-plane-style per-user adaptive K* (C:315) baseline.

    Per stream: empirical accepted-draft fraction -> permille -> adaptive_k_star
    capped at max_k and the effective chain/cap.  No global fairness weighting.
    """

    def __init__(self, max_k=8, prior_learned=0.25, prior_suffix=0.75, name=None):
        self.max_k = max_k
        self.prior_learned = prior_learned
        self.prior_suffix = prior_suffix
        self.name = name or f"adaptive_kstar{max_k}"

    def decide(self, cfg, states, t, step):
        k, sources = [], []
        for st in states:
            src = source_for(st)
            sources.append(src)
            cap = draft_limit(cfg, st, src)
            if st.proposed_drafts > 0:
                p = st.accepted_drafts / st.proposed_drafts
            else:
                p = self.prior_suffix if src == "suffix" else self.prior_learned
            kk = adaptive_k_star(int(round(1000 * max(0.0, min(1.0, p)))), self.max_k)
            k.append(min(cap, kk))
        return k, sources


class Allocator(Policy):
    """Exact fair (leximin) or aggregate row allocator on estimated survival."""

    def __init__(self, mode="leximin", window_aware=True, probe_period=1,
                 probe_mode="all", req_cap=8.0, name=None, oracle_tables=False,
                 estimator="pessimistic", suffix_known=False, probe_tries=0,
                 probe_min_survival=0.05, probe_depth=None, probe_min_trials=4,
                 probe_min_trials_root=24, probe_max_trials_root=96):
        self.mode = mode
        self.window_aware = window_aware
        self.probe_period = probe_period
        self.probe_mode = probe_mode
        self.req_cap = req_cap
        self.oracle_tables = oracle_tables
        self.estimator = estimator
        self.suffix_known = suffix_known
        self.probe_tries = probe_tries
        self.probe_min_survival = probe_min_survival
        self.probe_depth = probe_depth
        self.probe_min_trials = probe_min_trials
        self.probe_min_trials_root = probe_min_trials_root
        self.probe_max_trials_root = probe_max_trials_root
        self.name = name or ("fair" if mode == "leximin" else "agg")

    def requirement(self, cfg, st, t):
        if not self.window_aware:
            return 1.0
        stamps = st.stamps
        lo = bisect.bisect_right(stamps, t - cfg.window_s)
        in_window = len(stamps) - lo
        oldest = stamps[lo] if lo < len(stamps) else (stamps[0] if stamps else t)
        time_left = (oldest + cfg.window_s) - t
        need = (cfg.target_rate if time_left <= 1e-9
                else (cfg.floor_tokens - in_window) / time_left)
        return min(max(cfg.target_rate, need), self.req_cap * cfg.target_rate)

    def decide(self, cfg, states, t, step):
        n = len(states)
        caps, q_flags, tables, sources = [], [], [], []
        for st in states:
            src = source_for(st)
            cap = draft_limit(cfg, st, src)
            if st.cfg.sampled and src == "learned":
                cap = min(cap, K_MAX_DRAFT_BLOCK)
            # Short-suffix stability: for chain 4..5, emitted=k+1 >= chain+1
            # pushes ema_accept over chain and disables S:1188 next step; keep
            # k <= chain-1 (emitted <= chain, ema converges to chain from below).
            if src == "suffix" and 4 <= chain_for(st, src) < 6:
                cap = min(cap, chain_for(st, src) - 1)
            caps.append(cap)
            sources.append(src)
            q_flags.append(bool(st.cfg.sampled and src == "learned"))
            if self.oracle_tables or (self.suffix_known and src == "suffix"):
                if src == "suffix":
                    t_suf = suffix_table_for_chain(chain_for(st, src), cfg.suffix_rho)
                    tables.append([t_suf[k] for k in range(cap + 1)])
                else:
                    tables.append(st.cfg.truth.table(cap, "learned"))
            else:
                if self.estimator == "flat":
                    est = st.flat[src]
                elif self.estimator == "mean":
                    est = st.mean[src]
                elif self.estimator == "ucb1":
                    est = st.ucb1[src]
                elif self.estimator == "ucb2":
                    est = st.ucb2[src]
                else:
                    est = st.est[src]
                tables.append(est.table(cap))
        req = [self.requirement(cfg, st, t) for st in states]
        res = allocate(tables, req, caps, q_flags, cfg.q_slab, cfg.rows_cap,
                       cfg.plan_cost, mode=self.mode)
        k = res["k"]
        if self.probe_period and self.probe_mode != "none" and not self.oracle_tables:
            rows_used = n + sum(k)
            avg_e = sum(tables[i][k[i]] for i in range(n)) / n
            gate = n * avg_e / cfg.plan_cost(rows_used)
            k = self._probe(cfg, states, k, caps, q_flags, sources, step, gate)
        return k, sources

    def _probe(self, cfg, states, k, caps, q_flags, sources, step, gate=0.0):
        """Exploratory rows: fill the shallowest depth whose conditional
        acceptance has fewer than probe_min_trials trials, while estimated
        marginal survival is still above probe_min_survival.
        """
        n = len(states)
        trial = list(k)
        rows_used = n + sum(trial)
        q_used = sum(trial[j] for j in range(n) if q_flags[j])
        for off in range(n):
            i = (step + off) % n
            st = states[i]
            if caps[i] <= 0 or step - st.last_probe_step < self.probe_period:
                continue
            if self.suffix_known and sources[i] == "suffix":
                continue
            est = st.est[sources[i]]
            limit = min(caps[i], self.probe_depth or caps[i])
            target = None
            for d in range(1, limit + 1):
                if d > 1 and est.mean_survival(d - 1) < max(gate, self.probe_min_survival):
                    break
                if d == 1:
                    t1 = est.trials[1]
                    if t1 < self.probe_min_trials_root:
                        target = 1
                        break
                    if t1 < self.probe_max_trials_root and est.cond(1) < gate:
                        a, b = est.posterior(1)
                        mean = a / (a + b)
                        std = math.sqrt(a * b / ((a + b) ** 2 * (a + b + 1)))
                        if mean + 1.5 * std >= gate:
                            target = 1
                            break
                    continue
                if est.trials[d] < self.probe_min_trials:
                    target = d
                    break
            if target is None or target <= trial[i]:
                continue
            if self.probe_tries and st.probe_tries.get(target, 0) >= self.probe_tries:
                continue
            add = target - trial[i]
            if rows_used + add > cfg.rows_cap:
                continue
            if q_flags[i] and q_used + add > cfg.q_slab:
                continue
            trial[i] = target
            rows_used += add
            if q_flags[i]:
                q_used += add
            st.last_probe_step = step
            if self.probe_tries:
                st.probe_tries[target] = st.probe_tries.get(target, 0) + 1
            if self.probe_mode == "one":
                break
        return trial


# ---------------------------------------------------------------- metrics
def rolling_windows(stamps, window_s, t_lo, t_hi, grid_s):
    """(tau, count) for every grid tau in [t_lo, t_hi-window_s]."""
    out = []
    tau = t_lo
    while tau + window_s <= t_hi + 1e-9:
        lo = bisect.bisect_right(stamps, tau)
        hi = bisect.bisect_right(stamps, tau + window_s)
        out.append((tau, hi - lo))
        tau += grid_s
    return out


def exact_window_stats(stamps, window_s, t_lo, t_hi, floor_tokens):
    """Exact rolling-window minimum over ALL real tau in [t_lo, t_hi-W].

    count(tau) = #{s: tau < s <= tau+W}.  It changes only when tau crosses a
    stamp (exit at tau=s) or a stamp-W (entry at tau=s-W); taking all event
    boundaries plus the left endpoint covers every window.  Also returns the
    exact total tau-length below the floor.
    """
    end = t_hi - window_s
    if end < t_lo - 1e-12:
        return {"min": None, "tau": None, "below_s": None, "max_deficit": None,
                "violations": 0}
    end = max(end, t_lo)
    i0 = bisect.bisect_right(stamps, t_lo)
    i1 = bisect.bisect_right(stamps, t_lo + window_s)
    cur = i1 - i0
    # exit events at s in (t_lo, end]; entry events at s-W in (t_lo, end]
    e_idx = bisect.bisect_right(stamps, t_lo)
    e_end = bisect.bisect_right(stamps, end)
    n_idx = bisect.bisect_right(stamps, t_lo + window_s)
    n_end = bisect.bisect_right(stamps, end + window_s)
    ei, ni = e_idx, n_idx
    prev = t_lo
    min_count, min_tau = cur, t_lo
    below_s = 0.0
    max_def = max(0, floor_tokens - cur)
    while ei < e_end or ni < n_end:
        te = stamps[ei] if ei < e_end else float("inf")
        tn = stamps[ni] - window_s if ni < n_end else float("inf")
        if te < tn:
            tnext = te
        elif tn < te:
            tnext = tn
        else:
            tnext = te
        if tnext > prev:
            if cur < floor_tokens:
                below_s += tnext - prev
            if cur < min_count:
                min_count, min_tau = cur, prev
            max_def = max(max_def, floor_tokens - cur)
            prev = tnext
        # apply all exits and entries at tnext together
        while ei < e_end and stamps[ei] <= tnext:
            cur -= 1
            ei += 1
        while ni < n_end and stamps[ni] - window_s <= tnext:
            cur += 1
            ni += 1
        if cur < min_count:
            min_count, min_tau = cur, tnext
        max_def = max(max_def, floor_tokens - cur)
    if end > prev:
        if cur < floor_tokens:
            below_s += end - prev
        if cur < min_count:
            min_count, min_tau = cur, prev
        max_def = max(max_def, floor_tokens - cur)
    if cur < min_count:
        min_count, min_tau = cur, end
    return {"min": min_count, "tau": min_tau, "below_s": below_s,
            "max_deficit": max_def,
            "violations": 1 if min_count < floor_tokens else 0}


def window_stats(stamps, cfg, t_lo, t_hi):
    """Exact rolling-window stats plus the coarse-grid comparison."""
    ex = exact_window_stats(stamps, cfg.window_s, t_lo, t_hi, cfg.floor_tokens)
    wins = rolling_windows(stamps, cfg.window_s, t_lo, t_hi, cfg.grid_s)
    if wins:
        worst = min(wins, key=lambda w: w[1])
        ex["grid_min"] = worst[1]
        ex["grid_below"] = sum(1 for _, c in wins if c < cfg.floor_tokens)
        ex["grid_windows"] = len(wins)
    else:
        ex["grid_min"] = None
        ex["grid_below"] = 0
        ex["grid_windows"] = 0
    return ex


def percentile(values, q):
    if not values:
        return None
    s = sorted(values)
    idx = min(len(s) - 1, max(0, int(math.ceil(q * len(s))) - 1))
    return s[idx]


# ---------------------------------------------------------------- driver
def make_states(cfg, pooled):
    alpha, beta = cfg.est_prior
    pes = cfg.est_pessimism
    shared = None
    if pooled:
        md = max([32] + [c.cap for c in cfg.streams])
        shared = {
            "est": {"suffix": SurvivalEstimator(md, alpha, beta, pes),
                    "learned": SurvivalEstimator(md, alpha, beta, pes)},
            "flat": {"suffix": FlatExtrapEstimator(md, alpha, beta),
                     "learned": FlatExtrapEstimator(md, alpha, beta)},
            "mean": {"suffix": SurvivalEstimator(md, alpha, beta, pessimism=0.0),
                     "learned": SurvivalEstimator(md, alpha, beta, pessimism=0.0)},
            "ucb1": {"suffix": SurvivalEstimator(md, alpha, beta, pessimism=-1.0),
                     "learned": SurvivalEstimator(md, alpha, beta, pessimism=-1.0)},
            "ucb2": {"suffix": SurvivalEstimator(md, alpha, beta, pessimism=-2.0),
                     "learned": SurvivalEstimator(md, alpha, beta, pessimism=-2.0)},
        }
    states = []
    for c in cfg.streams:
        if shared is not None:
            est, flat, mean = shared["est"], shared["flat"], shared["mean"]
            ucb1, ucb2 = shared["ucb1"], shared["ucb2"]
        else:
            md = max(32, c.cap, c.drafter_cap)
            est = {"suffix": SurvivalEstimator(md, alpha, beta, pes),
                   "learned": SurvivalEstimator(md, alpha, beta, pes)}
            flat = {"suffix": FlatExtrapEstimator(md, alpha, beta),
                    "learned": FlatExtrapEstimator(md, alpha, beta)}
            mean = {"suffix": SurvivalEstimator(md, alpha, beta, pessimism=0.0),
                    "learned": SurvivalEstimator(md, alpha, beta, pessimism=0.0)}
            ucb1 = {"suffix": SurvivalEstimator(md, alpha, beta, pessimism=-1.0),
                    "learned": SurvivalEstimator(md, alpha, beta, pessimism=-1.0)}
            ucb2 = {"suffix": SurvivalEstimator(md, alpha, beta, pessimism=-2.0),
                    "learned": SurvivalEstimator(md, alpha, beta, pessimism=-2.0)}
        states.append(StreamState(cfg=c, est=est, flat=flat, mean=mean,
                                  ucb1=ucb1, ucb2=ucb2))
    return states


def run_sim(cfg, policy, seed=0):
    rng = random.Random(seed)
    states = make_states(cfg, cfg.pooled_estimators)
    t, step = 0.0, 0
    viol = {"rows": 0, "slot": 0, "slab": 0, "over_block": 0}
    dense_steps = dense_rows_total = 0
    rows_total = drafts_total = tokens_total = 0
    while t < cfg.horizon_s and step < cfg.max_steps:
        active = [st for st in states if not st.done and st.pos < HM_CONTEXT_MAX]
        if not active:
            break
        step += 1
        if cfg.drift_map and cfg.drift_at_s is not None and t >= cfg.drift_at_s:
            for st in active:
                new = cfg.drift_map.get(st.cfg.truth.name)
                if new is not None and st.cfg.truth is not new:
                    st.cfg = replace(st.cfg, truth=new)
        for st in active:
            length = st.cfg.truth.draw_match(rng)
            st.match_len = length
            st.suffix_len = (min(length, st.cfg.suffix_limit, ngram_graded_cap(length))
                             if length >= DEFAULT_SUFFIX_MIN else 0)
            st.learned_len = st.cfg.drafter_cap
        k, sources = policy.decide(cfg, active, t, step)
        rows, drafts, chains = [], [], []
        for i, st in enumerate(active):
            chain = chain_for(st, sources[i])
            chains.append(chain)
            v, d = spec_verify_plan(min(max(0, k[i]), chain, st.cfg.cap),
                                    st.pos, st.emitted, st.cfg.max_tokens)
            rows.append(v)
            drafts.append(d)
        n = len(active)
        step_rows = sum(rows)
        if step_rows > cfg.rows_cap:
            viol["rows"] += 1
        for i, st in enumerate(active):
            if drafts[i] > st.cfg.cap:
                viol["slot"] += 1
        sampled_flags = [bool(st.cfg.sampled and sources[i] == "learned")
                         for i, st in enumerate(active)]
        dense_rows, slab_used, over_block = dense_q_rows(sampled_flags, drafts, cfg.q_slab)
        if dense_rows:
            viol["slab"] += 1
            dense_steps += 1
            dense_rows_total += dense_rows
        if over_block:
            viol["over_block"] += 1
        rows_total += step_rows
        drafts_total += sum(drafts)
        if step_rows == 0:
            break
        t_end = t + cfg.step_seconds(step_rows, dense_rows)
        for i, st in enumerate(active):
            truth = st.cfg.truth
            acc = min(drafts[i], truth.accept(rng, sources[i], drafts[i],
                                              chains[i], cfg.suffix_rho))
            remaining = ((st.cfg.max_tokens - st.emitted) if st.cfg.max_tokens
                         else 10 ** 9)
            tok = committed_tokens(rows[i], acc, remaining)
            st.est[sources[i]].update(drafts[i], acc)
            st.flat[sources[i]].update(drafts[i], acc)
            st.mean[sources[i]].update(drafts[i], acc)
            st.ucb1[sources[i]].update(drafts[i], acc)
            st.ucb2[sources[i]].update(drafts[i], acc)
            st.ref.observe(rows[i], tok)
            st.proposed_drafts += drafts[i]
            st.accepted_drafts += acc
            st.rows_seen += rows[i]
            st.emitted += tok
            st.tokens += tok
            st.pos += tok
            tokens_total += tok
            st.stamps.extend([t_end] * tok)
            if (st.cfg.max_tokens and st.emitted >= st.cfg.max_tokens) or \
                    st.pos >= HM_CONTEXT_MAX:
                st.done = True
                st.finish_t = t_end
        policy.after_step(cfg, active, t_end, step)
        t = t_end

    span = max(1e-9, t - cfg.warmup_s)
    per = []
    for st in states:
        active_end = st.finish_t if st.finish_t is not None else t
        steady = [s for s in st.stamps if s > cfg.warmup_s]
        gaps = [b - a for a, b in zip(st.stamps, st.stamps[1:])]
        denom = max(1e-9, active_end - cfg.warmup_s) if active_end > cfg.warmup_s else 1e-9
        rate = (len(steady) / denom) if active_end > cfg.warmup_s else 0.0
        win = (window_stats(st.stamps, cfg, cfg.warmup_s, active_end)
               if active_end - cfg.warmup_s >= cfg.window_s - 1e-12 else None)
        win_cold = (window_stats(st.stamps, cfg, 0.0, active_end)
                    if active_end >= cfg.window_s - 1e-12 else None)
        per.append({
            "name": st.cfg.truth.name,
            "sampled": st.cfg.sampled,
            "rate": rate,
            "tokens": st.tokens,
            "tokens_steady": len(steady),
            "finish_t": st.finish_t,
            "first_token_t": st.stamps[0] if st.stamps else None,
            "win": win,
            "win_cold": win_cold,
            "itl_p99": percentile(gaps, 0.99),
            "itl_max": max(gaps) if gaps else None,
            "rows_seen": st.rows_seen,
            "tokens_per_row": st.tokens / st.rows_seen if st.rows_seen else 0.0,
            "drafts_seen": st.proposed_drafts,
            "accept_rate": (st.accepted_drafts / st.proposed_drafts
                            if st.proposed_drafts else None),
            "done": st.done,
        })
    total_steady = sum(p["tokens_steady"] for p in per)
    worst_rate_entry = min(per, key=lambda p: p["rate"])
    win_mins = [p["win"]["min"] for p in per if p["win"] and p["win"]["min"] is not None]
    cold_mins = [p["win_cold"]["min"] for p in per
                 if p["win_cold"] and p["win_cold"]["min"] is not None]
    return {
        "policy": policy.name,
        "seed": seed,
        "steps": step,
        "t_final": t,
        "rows_mean": rows_total / max(1, step),
        "rows_total": rows_total,
        "drafts_total": drafts_total,
        "tokens_per_row": tokens_total / rows_total if rows_total else 0.0,
        "aggregate_rate": total_steady / span,
        "worst_rate": worst_rate_entry["rate"],
        "worst_stream": worst_rate_entry["name"],
        "worst_window": min(win_mins) if win_mins else None,
        "worst_window_cold": min(cold_mins) if cold_mins else None,
        "windows_below_floor": sum(1 for p in per if p["win"]
                                   and p["win"]["min"] is not None
                                   and p["win"]["min"] < cfg.floor_tokens),
        "window_below_seconds": sum(p["win"]["below_s"] for p in per
                                    if p["win"] and p["win"]["below_s"] is not None),
        "grid_below_floor": sum(1 for p in per if p["win"]
                                and (p["win"]["grid_below"] or 0) > 0),
        "viol": viol,
        "dense_steps": dense_steps,
        "dense_rows": dense_rows_total,
        "per_stream": per,
    }
