#!/usr/bin/env python3
"""B01 host simulation: reference adaptive mixed path vs a floor-first duty-cycle
candidate, on eight independently cold 409,600-token contexts.

Discrete-event, virtual time, integer nanoseconds. No engine, no service, no GPU,
no network, no model, no tokenizer, no real prompts. Step *costs* come from an
explicitly-parameterised cost model (costmodel.py) whose every parameter is
labelled observed-archived, source-default, or hypothetical.

Arms:
  reference : exact port of review/reference-wave8 decisions (refport.py)
  ffdc      : floor-first duty-cycle candidate (see FFDC class docstring)
"""
from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import refport as R  # noqa: E402
from refport import MS, US, SEC  # noqa: E402


# ---------------------------------------------------------------------------
# cost model
# ---------------------------------------------------------------------------
@dataclass
class CostModel:
    """Ground-truth step costs. Every field is an assumption, not a measurement."""
    name: str
    d_table: dict            # n decoders -> pure decode step ns
    r_ns: int                # marginal mixed prefill row ns
    rd_ns: int               # marginal mixed decode-row ns (reference assumes == r_ns)
    f_ns: int                # mixed fixed overhead ns
    p0_ns: int               # solo prefill per-step fixed ns
    p_ns: int                # solo prefill marginal ns per row
    tok_per_step: int        # T, decode tokens emitted per step per decoder
    ctx_tokens: int = 409_600

    def decode_ns(self, n: int) -> int:
        if n <= 0:
            return 0
        keys = sorted(self.d_table)
        if n <= keys[0]:
            return self.d_table[keys[0]]
        if n >= keys[-1]:
            return self.d_table[keys[-1]]
        for lo, hi in zip(keys, keys[1:]):
            if lo <= n <= hi:
                # log-linear interpolation between archived anchor points
                frac = (n - lo) / (hi - lo)
                return int(round(math.exp(
                    math.log(self.d_table[lo]) * (1 - frac)
                    + math.log(self.d_table[hi]) * frac)))
        return self.d_table[keys[-1]]

    def mixed_ns(self, n: int, chunk: int) -> int:
        return self.decode_ns(n) + self.f_ns + self.r_ns * chunk + self.rd_ns * n

    def solo_ns(self, chunk: int) -> int:
        return self.p0_ns + self.p_ns * chunk


# ---------------------------------------------------------------------------
# arrivals
# ---------------------------------------------------------------------------
@dataclass
class Arrival:
    at: int
    total: int
    max_tokens: int = 8_192
    prefill_chunk: int = 512
    kind: str = "cold"
    cancel_at: int = -1


# ---------------------------------------------------------------------------
# arm interface
# ---------------------------------------------------------------------------
class Arm:
    name = "base"

    def mixed(self, sim) -> R.MixedDecision:
        raise NotImplementedError


class ReferenceArm(Arm):
    name = "reference"

    def mixed(self, sim):
        return R.mixed_decision(
            sim.active, sim.cursor, sim.now, sim.next_step_id, sim.ema,
            sim.budget_cfg, sim.adaptive_mixed_all, True)


class FFDC(Arm):
    """Floor-first duty-cycle candidate.

    Changes vs the reference, all inside the mixed-step decision.  Nothing here
    touches weights, precision, sampling, kernels, or decode slot order.

    F1  Explicit floor feasibility.
        floor_ok = FLOOR * D <= WINDOW * T, with D and T from the service
        estimate.  This is the arithmetic the reference already implies inside
        MixedBudget::can_fit_minimum, stated once and used as a mode switch.

    F2  Plan-based grant.  MixedBudget::grant charges every *future* step at
        `minimum` (a minimum mixed step).  FFDC charges them at D, the pure
        decode cost, because that is the plan it intends to follow: one mixed
        step now, pure decode until the owed tokens are emitted.  Same ring,
        same expiry math, one different constant.

    F3  Largest-chunk rule.  When a grant is refused the reference emits an
        unconditional 16-row cold chunk.  FFDC instead yields a pure decode
        step when the floor is achievable (F1), so a running stream is never
        slowed for a chunk the floor cannot afford.

    F4  Explicit heartbeat.  Cold work is never starved past
        ADAPTIVE_STARVATION_GAP.  The resulting floor charge is counted in
        floor_charges and reported; it is never hidden.

    F5  Infeasible regime.  When the floor cannot be met even by pure decode,
        FFDC spends at most (1-rho) of wall time on cold overhead, using a
        credit bank that accrues D*(1-rho)/rho per decision and is debited by
        the real mixed overhead.  Long-run decode fraction is exactly rho.

    F6  Un-latch prefill_mixed (Sim.unlatch_solo).  A sequence that entered
        mixed mode may return to large solo chunks once no decoder is active.
        YOCO stays disabled for any sequence with prefill_offset > 0, which is
        the invariant the latch was protecting.
    """
    name = "ffdc"

    def __init__(self, rho: float = 0.90, plan_grant: bool = True):
        self.rho = rho
        self.plan_grant = plan_grant
        self.bank_ns = 0
        self.heartbeats = 0
        self.floor_charges = 0
        self.floor_infeasible_steps = 0
        self.plan_grants = 0
        self.yields = 0
        self.clock_refreshes = 0
        # F4: FFDC keeps its own per-sequence cold clock so that refreshing
        # progress_at for the grant's gap budget cannot reset starvation.
        self.cold_last_chunk: dict = {}

    def _chunk_max(self, sim, n: int, seq: R.Seq) -> int:
        D = sim.ema.decode_step_us * US
        r = max(sim.ema.prefill_us_per_tok * US, 1)
        limit = min(sim.budget_cfg.step_budget_us() * US, R.MIXED_GAP)
        by_time = R._sat_sub(R._sat_sub(limit, D), R.MIXED_FIXED) // r - n
        remaining = R._sat_sub(seq.total, seq.prefill_offset)
        ring_cap = max(R._sat_sub(R.HM_STEP_PREFILL_RING_TOKENS, n), 1)
        return int(max(0, min(by_time, R.HM_MIXED_PREFILL_CHUNK_MAX,
                              max(seq.prefill_chunk, 1), remaining, ring_cap)))

    def _plan_grant(self, sim, ref):
        """Reference grant with future steps charged at the pure-decode cost."""
        if ref.cold is None:
            return None
        D = sim.ema.decode_step_us * US
        b = R.MixedBudget(
            decode=D,
            row=sim.ema.prefill_us_per_tok * US,
            step=sim.budget_cfg.step_budget_us() * US,
            cap=sim.budget_cfg.max_chunk,
            decode_tok_per_step_x100=sim.ema.decode_tok_per_step_x100,
        )
        return R.adaptive_chunk(sim.active, ref.decodes, ref.cold, ref.target,
                                sim.now, b, future_cost=D)

    def _heartbeat_due(self, sim, cold) -> bool:
        if cold is None:
            return False
        seq = sim.active[cold]
        last = self.cold_last_chunk.get(seq.seq_id, seq.admitted_at)
        return R._sat_sub(sim.now, last) >= R.ADAPTIVE_STARVATION_GAP

    def _note_chunk(self, sim, index):
        self.cold_last_chunk[sim.active[index].seq_id] = sim.now

    def mixed(self, sim):
        ref = R.mixed_decision(
            sim.active, sim.cursor, sim.now, sim.next_step_id, sim.ema,
            sim.budget_cfg, sim.adaptive_mixed_all, True)
        if ref.kind != "mixed" or not ref.decodes:
            return ref
        n = len(ref.decodes)

        # F7: progress_at is used by the reference both as a starvation clock and
        # as the gap budget of the grant (MIXED_GAP - age).  For a context that
        # queued behind a long solo prefill the two uses conflict: age >= 10 s
        # means "serve me" and age >= 250 ms means "you have no gap budget", so
        # the reference can only escape through the 16-row fallback.  FFDC
        # refreshes the gap clock when it actively considers the sequence and
        # keeps starvation on its own clock (F4).
        if ref.cold is not None and ref.path != "adaptive-grant":
            seq = sim.active[ref.cold]
            if R._sat_sub(sim.now, seq.progress_at) >= R.MIXED_GAP:
                seq.progress_at = sim.now
                self.clock_refreshes += 1

        if ref.path == "adaptive-grant":
            self._note_chunk(sim, ref.target)
            return ref
        if self.plan_grant:                                   # F2
            g = self._plan_grant(sim, ref)
            if g is not None:
                self.plan_grants += 1
                self._note_chunk(sim, g[0])
                return R.MixedDecision("mixed", target=g[0], chunk=g[1],
                                       decodes=ref.decodes, cold=ref.cold,
                                       path="ffdc-plan-grant")

        D = sim.ema.decode_step_us * US
        T = max(1, sim.ema.decode_tok_per_step_x100 // 100)
        floor_ok = R.FLOOR * D <= R.WINDOW * T                # F1
        cmax = self._chunk_max(sim, n, sim.active[ref.target])
        heartbeat_due = self._heartbeat_due(sim, ref.cold)    # F4

        if cmax <= 0:
            self.yields += 1
            return R.MixedDecision("pure_decode", decodes=ref.decodes,
                                   cold=ref.cold, path="ffdc-no-chunk")

        if floor_ok:
            if heartbeat_due:
                self.heartbeats += 1
                self.floor_charges += 1
                self._note_chunk(sim, ref.cold)
                return R.MixedDecision(
                    "mixed", target=ref.cold,
                    chunk=min(cmax, R.HM_MIXED_PREFILL_CHUNK_MIN),
                    decodes=ref.decodes, cold=ref.cold, path="ffdc-heartbeat")
            self.yields += 1                                   # F3
            return R.MixedDecision("pure_decode", decodes=ref.decodes,
                                   cold=ref.cold, path="ffdc-yield")

        self.floor_infeasible_steps += 1                       # F5
        r = max(sim.ema.prefill_us_per_tok * US, 1)
        overhead = R.MIXED_FIXED + r * (n + cmax)
        self.bank_ns += (D * (1_000 - int(self.rho * 1000))) // int(self.rho * 1000)
        if heartbeat_due or self.bank_ns >= overhead:
            self.bank_ns = max(0, self.bank_ns - overhead)
            if heartbeat_due:
                self.heartbeats += 1
            self._note_chunk(sim, ref.target)
            return R.MixedDecision("mixed", target=ref.target, chunk=cmax,
                                   decodes=ref.decodes, cold=ref.cold,
                                   path="ffdc-infeasible-duty")
        return R.MixedDecision("pure_decode", decodes=ref.decodes, cold=ref.cold,
                               path="ffdc-infeasible-decode")


# ---------------------------------------------------------------------------
# simulation
# ---------------------------------------------------------------------------
@dataclass
class StreamMetrics:
    seq_id: int
    kind: str
    total: int
    admitted_at: int = -1
    prefill_done_at: int = -1
    first_token_at: int = -1
    finished_at: int = -1
    emitted: int = 0
    cancelled: bool = False
    events: list = field(default_factory=list)   # (t_ns, tokens)
    late_replacements: int = 0


class Sim:
    def __init__(self, arm: Arm, cost: CostModel, arrivals, *,
                 adaptive_mixed_all: bool = True,
                 step_budget_ms: float = 250.0, min_chunk: int = 128,
                 max_chunk: int = 512, solo_prefill_chunk: int = 8_192,
                 max_batch_seqs: int = 64, pin_ema=None, max_steps: int = 4_000_000,
                 record_accounting_fix: bool = False, unlatch_solo: bool = False):
        self.arm = arm
        self.cost = cost
        self.queue = sorted(arrivals, key=lambda a: a.at)
        self.active: list[R.Seq] = []
        self.metrics: dict[int, StreamMetrics] = {}
        self.now = 0
        self.next_step_id = 1
        self.cursor = 1
        self.ema = R.EmaState() if pin_ema is None else pin_ema
        self.pin_ema = pin_ema is not None
        self.budget_cfg = R.LatencyBudget(step_budget_ms=step_budget_ms,
                                          min_chunk=min_chunk,
                                          max_chunk=max_chunk).clamped()
        self.adaptive_mixed_all = adaptive_mixed_all
        self.solo_prefill_chunk = solo_prefill_chunk
        self.max_batch_seqs = max_batch_seqs
        self.max_steps = max_steps
        self.record_accounting_fix = record_accounting_fix
        self.unlatch_solo = unlatch_solo
        self.pending_cancels = 0
        self.cancel_flushes = 0
        self.arrivals_by_seq: dict = {}
        self.steps = 0
        self.path_counts: dict[str, int] = {}
        self.peak_decoders = 0
        self.peak_active = 0
        self.leases_held = 0
        self.lease_leaks = 0
        self.cold_rows_by_step: list[tuple[int, int]] = []
        self._decode_slots: list[int] = []

    # -- admission / terminal --------------------------------------------
    def _admit(self):
        while (self.queue and self.queue[0].at <= self.now
               and len(self.active) < self.max_batch_seqs
               and self.pending_cancels == 0):
            a = self.queue.pop(0)
            s = R.Seq(seq_id=len(self.metrics) + 1, total=a.total,
                      max_tokens=a.max_tokens, prefill_chunk=a.prefill_chunk,
                      progress_at=self.now, kind=a.kind, admitted_at=self.now)
            self.active.append(s)
            self.metrics[s.seq_id] = StreamMetrics(
                seq_id=s.seq_id, kind=a.kind, total=a.total, admitted_at=self.now)
            self.arrivals_by_seq[s.seq_id] = a
            self.leases_held += 1

    def _sweep(self):
        # A cancelled sequence becomes terminal, is drained, and its engine cancel
        # slot rides in the next batch (pending_cancels blocks admission until it
        # is flushed), matching drain_terminals + pack_staged_cancels.
        for s in self.active:
            if not s.cancel and not s.terminal:
                a = self.arrivals_by_seq.get(s.seq_id)
                if a is not None and a.cancel_at >= 0 and self.now >= a.cancel_at:
                    s.cancel = True
        keep = []
        for s in self.active:
            if s.cancel or s.emitted >= s.max_tokens or s.terminal:
                m = self.metrics[s.seq_id]
                if s.cancel:
                    m.cancelled = True
                    self.pending_cancels += 1
                m.finished_at = self.now
                m.emitted = s.emitted
                self.leases_held -= 1
                if self.leases_held < 0:
                    self.lease_leaks += 1
                continue
            keep.append(s)
        self.active = keep

    # -- step execution ---------------------------------------------------
    def _emit_decode(self, slots, at, record_window, step_id):
        T = self.cost.tok_per_step
        min_tokens = None
        for i in slots:
            s = self.active[i]
            if s.terminal:
                continue
            s.emitted += T
            m = self.metrics[s.seq_id]
            m.emitted = s.emitted
            m.events.append((at, T))
            if m.first_token_at < 0:
                m.first_token_at = at
            if s.emitted >= s.max_tokens:
                s.terminal = True
                continue
            if record_window:
                if self.record_accounting_fix:
                    on_time = s.window.record(at, T)
                else:
                    s.window.record_if_active(step_id, at, T)
                    on_time = True
                if not on_time:
                    m.late_replacements += 1
            min_tokens = T if min_tokens is None else min(min_tokens, T)
        return min_tokens

    def _pure_decode(self):
        slots = [i for i, s in enumerate(self.active)
                 if s.prefill_done and not s.terminal]
        if not slots:
            return
        slots.sort(key=lambda i: (self.active[i].cohort, i))
        self._decode_slots = slots
        n = len(slots)
        self.peak_decoders = max(self.peak_decoders, n)
        step_id = self.next_step_id
        if self.record_accounting_fix:
            for i in slots:
                self.active[i].window.begin_step(step_id)
        elapsed = self.cost.decode_ns(n)
        at = self.now + elapsed
        mt = self._emit_decode(slots, at, True, step_id)
        if not self.pin_ema:
            self.ema.observe_decode_step(elapsed // US)
            if mt is not None:
                self.ema.observe_decode_tokens(mt)
        self.now = at
        self.next_step_id += 1
        self.steps += 1
        self._flush_cancels()
        self.path_counts["exec_pure_decode"] = self.path_counts.get("exec_pure_decode", 0) + 1

    def _pure_prefill(self):
        has_decode = any(s.prefill_done and not s.terminal for s in self.active)
        if self.unlatch_solo and not has_decode:
            # FFDC F6: a sequence that entered mixed mode may return to large solo
            # chunks once no decoder is active.  YOCO stays disabled for any
            # sequence that has already prefilled part of its prompt.
            for s in self.active:
                if s.prefill_mixed and s.prefill_offset > 0:
                    s.prefill_mixed = False
                    s.prefill_yoco = False
        d = R.prefill_decision(self.active, self.cursor, has_decode, True,
                               self.ema, self.budget_cfg, self.solo_prefill_chunk,
                               bool(self.queue), 0)
        if d is None:
            return
        i, chunk = d["chosen"], d["chunk"]
        s = self.active[i]
        self.cursor = max((s.seq_id + 1) & 0xFFFFFFFF, 1)
        elapsed = self.cost.solo_ns(chunk)
        at = self.now + elapsed
        s.progress_at = at
        s.prefill_offset += chunk
        s.prefill_mixed = s.prefill_mixed or has_decode
        if s.prefill_offset >= s.total:
            s.prefill_done = True
            s.prefill_yoco = False
            m = self.metrics[s.seq_id]
            m.prefill_done_at = at
            s.emitted += 1
            m.emitted = s.emitted
            m.events.append((at, 1))
            if m.first_token_at < 0:
                m.first_token_at = at
            if s.emitted >= s.max_tokens:
                s.terminal = True
        if not self.pin_ema:
            self.ema.observe_prefill(elapsed // US, chunk)
        self.now = at
        self.next_step_id += 1
        self.steps += 1
        self._flush_cancels()
        self.path_counts["exec_pure_prefill"] = self.path_counts.get("exec_pure_prefill", 0) + 1
        self.cold_rows_by_step.append((at, chunk))

    def _mixed(self):
        d = self.arm.mixed(self)
        key = "dec_" + d.path
        self.path_counts[key] = self.path_counts.get(key, 0) + 1
        if d.kind == "noop":
            return
        if d.kind == "pure_decode":
            self._pure_decode()
            return
        slots = d.decodes
        self._decode_slots = slots
        n = len(slots)
        self.peak_decoders = max(self.peak_decoders, n)
        s = self.active[d.target]
        chunk = d.chunk
        elapsed = self.cost.mixed_ns(n, chunk)
        at = self.now + elapsed
        step_id = self.next_step_id
        s.progress_at = at
        s.prefill_mixed = True
        s.prefill_offset += chunk
        last = s.prefill_offset >= s.total
        if last:
            s.prefill_done = True
            s.prefill_yoco = False
            m = self.metrics[s.seq_id]
            m.prefill_done_at = at
        if d.cold is not None and d.target != d.cold:
            self.active[d.cold].tool_reserved = False
        self.cursor = max((s.seq_id + 1) & 0xFFFFFFFF, 1)
        if last:
            s.emitted += 1
            m = self.metrics[s.seq_id]
            m.emitted = s.emitted
            m.events.append((at, 1))
            if m.first_token_at < 0:
                m.first_token_at = at
            if s.emitted >= s.max_tokens:
                s.terminal = True
        mt = self._emit_decode(slots, at, d.cold is not None or self.record_accounting_fix,
                               step_id)
        if not self.pin_ema:
            if chunk >= R.HM_MIXED_PREFILL_CHUNK_MIN:
                self.ema.observe_mixed(elapsed // US, chunk, d.cold is not None)
            if mt is not None:
                self.ema.observe_decode_tokens(mt)
        self.now = at
        self.next_step_id += 1
        self.steps += 1
        self._flush_cancels()
        self.cold_rows_by_step.append((at, chunk))

    def _flush_cancels(self):
        if self.pending_cancels:
            self.cancel_flushes += self.pending_cancels
            self.pending_cancels = 0

    def run(self):
        while self.steps < self.max_steps:
            self._admit()
            self._sweep()
            self.peak_active = max(self.peak_active, len(self.active))
            if not self.active and not self.queue:
                break
            if not self.active:
                self.now = max(self.now, self.queue[0].at)
                continue
            has_decode = any(s.prefill_done and not s.terminal for s in self.active)
            has_prefill = any(not s.prefill_done and not s.terminal for s in self.active)
            if has_decode and has_prefill:
                self._mixed()
            elif has_decode:
                self._pure_decode()
            else:
                self._pure_prefill()
        return self


# ---------------------------------------------------------------------------
# metrics
# ---------------------------------------------------------------------------
def pinned_ema_for(cost: CostModel, n_anchor: int = 1) -> R.EmaState:
    """A frozen service estimate consistent with `cost`, for pinned-estimate runs."""
    return R.EmaState(
        prefill_us_per_tok=max(cost.r_ns // US, 1),
        decode_step_us=max(cost.decode_ns(n_anchor) // US, 1),
        decode_tok_per_step_x100=cost.tok_per_step * 100,
    )



def worst_rolling_window(events, window=R.WINDOW):
    """Minimum tokens in any `window`-long window that has been open >= window."""
    if not events:
        return 0
    worst = None
    left = 0
    total = 0
    for right, (t, n) in enumerate(events):
        total += n
        while t - events[left][0] > window:
            total -= events[left][1]
            left += 1
        if t - events[0][0] >= window:
            worst = total if worst is None else min(worst, total)
    if worst is None:
        return sum(n for _, n in events)
    return worst


def p99_gap(events):
    if len(events) < 2:
        return 0
    gaps = sorted(events[i][0] - events[i - 1][0] for i in range(1, len(events)))
    idx = min(len(gaps) - 1, (len(gaps) * 99) // 100)
    return gaps[idx]


def max_gap(events):
    if len(events) < 2:
        return 0
    return max(events[i][0] - events[i - 1][0] for i in range(1, len(events)))


def summarise(sim: Sim):
    rows = []
    for m in sim.metrics.values():
        rows.append({
            "seq": m.seq_id, "kind": m.kind, "total": m.total,
            "admitted_s": m.admitted_at / SEC,
            "prefill_done_s": (m.prefill_done_at / SEC) if m.prefill_done_at >= 0 else None,
            "first_token_s": (m.first_token_at / SEC) if m.first_token_at >= 0 else None,
            "finished_s": (m.finished_at / SEC) if m.finished_at >= 0 else None,
            "emitted": m.emitted, "cancelled": m.cancelled,
            "decode_span_s": ((m.events[-1][0] - m.events[0][0]) / SEC)
            if len(m.events) >= 2 else None,
            "worst_10s_tokens": worst_rolling_window(m.events),
            "p99_gap_ms": p99_gap(m.events) / MS,
            "max_gap_ms": max_gap(m.events) / MS,
            "late_replacements": m.late_replacements,
        })
    # A rolling-window floor is only meaningful for a stream that actually
    # decoded for at least one full window; short tool returns and cancelled
    # streams are reported separately instead of polluting the floor metric.
    floor_rows = [r for r in rows
                  if r["decode_span_s"] is not None and r["decode_span_s"] >= 10.0
                  and not r["cancelled"]]
    for r in rows:
        r["in_floor_set"] = r in floor_rows
    return {
        "arm": sim.arm.name,
        "cost_model": sim.cost.name,
        "steps": sim.steps,
        "duration_s": sim.now / SEC,
        "peak_decoders": sim.peak_decoders,
        "peak_active": sim.peak_active,
        "path_counts": dict(sim.path_counts),
        "leases_held": sim.leases_held,
        "lease_leaks": sim.lease_leaks,
        "cold_rows": sum(c for _, c in sim.cold_rows_by_step),
        "streams": rows,
        "floor_set_size": len(floor_rows),
        "min_worst_10s_tokens": min((r["worst_10s_tokens"] for r in floor_rows),
                                     default=None),
        "min_worst_10s_tokens_all": min((r["worst_10s_tokens"] for r in rows),
                                         default=0),
        "max_p99_gap_ms": max((r["p99_gap_ms"] for r in floor_rows), default=0.0),
        "max_gap_ms": max((r["max_gap_ms"] for r in floor_rows), default=0.0),
        "late_replacements": sum(r["late_replacements"] for r in rows),
        "min_worst_10s_running": min(
            (r["worst_10s_tokens"] for r in floor_rows if r["kind"] == "decode"),
            default=None),
    }
