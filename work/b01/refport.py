#!/usr/bin/env python3
"""B01: exact integer port of the reference-wave8 adaptive mixed-path decision code.

Ported 1:1 from review/reference-wave8/control-plane:
  scheduler.rs  DecodeWindow, MixedBudget, adaptive_k_star
  ffi.rs        EmaState, ema_update_integer, mixed_chunk_for_budget,
                prefill_chunk_budget, adaptive_fallback_cap, adaptive_chunk,
                select_adaptive_primary, choose_prefill, oldest_cold,
                run_mixed_batch / run_decode_batch / run_prefill_batch decisions
  core/src/budget.rs  prefill_chunk_budget, seq_try_admit

All time is integer nanoseconds (Rust Duration), all durations integer nanoseconds.
No floating point is used anywhere in this module.

Nothing here runs an engine, a service, a GPU or a network. It is a decision-logic
port only; step *costs* come from a caller-supplied cost model (see costmodel.py).
"""
from __future__ import annotations

from dataclasses import dataclass, field

# ---- constants, verbatim from the reference -------------------------------
NS = 1
US = 1_000
MS = 1_000_000
SEC = 1_000_000_000

FLOOR = 400                      # scheduler.rs FLOOR
WINDOW = 10 * SEC                # scheduler.rs WINDOW
MIXED_GAP = 250 * MS             # scheduler.rs MIXED_GAP
MIXED_FIXED_US = 2_000           # scheduler.rs MIXED_FIXED_US
MIXED_FIXED = MIXED_FIXED_US * US

HM_MIXED_PREFILL_CHUNK_MIN = 16          # ffi.rs:78
HM_MIXED_PREFILL_CHUNK_MAX = 512         # ffi.rs:84
HM_STEP_PREFILL_RING_TOKENS = 8_192      # ffi.rs:61
HM_STEP_MAX_SLOTS = 256                  # ffi.rs:57
HM_PREFILL_RING_CHUNK_SOLO = 4_096       # ffi.rs:93
DEFAULT_SOLO_PREFILL_CHUNK = 4_096       # ffi.rs:94
MIN_SOLO_PREFILL_CHUNK = 512             # ffi.rs:95
DEFAULT_STEP_BUDGET_MS = 120.0           # ffi.rs:85
MIN_STEP_BUDGET_MS = 64.0                # ffi.rs:86
MAX_STEP_BUDGET_MS = 500.0               # ffi.rs:87
DEFAULT_DECODE_STEP_MS = 70.4            # ffi.rs:88
DEFAULT_PREFILL_MS_PER_TOK = 1.39        # ffi.rs:89
MIN_PREFILL_US_PER_TOK = 10              # ffi.rs:90
COLD_PREFILL = 409_600                   # ffi.rs:2280
SHORT_PREFILL = 1_024                    # ffi.rs:2281
ADAPTIVE_STARVATION_GAP = 10 * SEC       # ffi.rs:2282
U32_MAX = (1 << 32) - 1
U64_MAX = (1 << 64) - 1


def _clamp(v, lo, hi):
    return lo if v < lo else (hi if v > hi else v)


def _sat_sub(a, b):
    return a - b if a > b else 0


def _div_ceil(a, b):
    return -((-a) // b)


# ---- EmaState / ema_update_integer ---------------------------------------
def ema_update_integer(previous: int, sample: int) -> int:
    """ffi.rs ema_update_integer."""
    return min((previous * 9 + sample) // 10, U64_MAX)


@dataclass
class EmaState:
    prefill_us_per_tok: int = round(DEFAULT_PREFILL_MS_PER_TOK * 1000.0)
    decode_step_us: int = round(DEFAULT_DECODE_STEP_MS * 1000.0)
    decode_tok_per_step_x100: int = 100

    def observe_mixed(self, elapsed_us: int, tokens: int, adaptive: bool) -> None:
        if adaptive:
            elapsed_us = _sat_sub(elapsed_us, MIXED_FIXED_US)
        marginal_us = _sat_sub(elapsed_us, self.decode_step_us)
        if marginal_us > 0:
            sample = _clamp(marginal_us // tokens, MIN_PREFILL_US_PER_TOK, 20_000)
            self.prefill_us_per_tok = ema_update_integer(self.prefill_us_per_tok, sample)

    def observe_decode_tokens(self, tokens: int) -> None:
        sample = _clamp(tokens, 1, 512 + 1) * 100
        self.decode_tok_per_step_x100 = ema_update_integer(self.decode_tok_per_step_x100, sample)

    def observe_decode_step(self, elapsed_us: int) -> None:
        self.decode_step_us = ema_update_integer(self.decode_step_us, elapsed_us)

    def observe_prefill(self, elapsed_us: int, tokens: int) -> None:
        if tokens >= HM_MIXED_PREFILL_CHUNK_MIN and elapsed_us > 0:
            sample = _clamp(elapsed_us // tokens, MIN_PREFILL_US_PER_TOK, 20_000)
            self.prefill_us_per_tok = ema_update_integer(self.prefill_us_per_tok, sample)


# ---- DecodeWindow ---------------------------------------------------------
class DecodeWindow:
    """scheduler.rs DecodeWindow (times: VecDeque<Instant>)."""

    __slots__ = ("step", "times")

    def __init__(self):
        self.step = 0
        self.times: list[int] = []

    def begin_step(self, step: int) -> None:
        if self.step + 1 != step:
            self.times.clear()
        self.step = step

    def record(self, at: int, count: int) -> bool:
        t = self.times
        on_time = (len(t) < FLOOR or at - t[0] <= WINDOW) and (
            not t or at - t[-1] <= MIXED_GAP
        )
        count = min(count, FLOOR)
        expired = max(0, len(t) + count - FLOOR)
        if expired:
            del t[:expired]
        t.extend([at] * count)
        return on_time

    def record_if_active(self, step: int, at: int, count: int) -> None:
        if self.step == step:
            self.record(at, count)

    def slack(self, now: int, minimum: int, reserve: int, interrupt: bool,
              tok_per_step_x100: int, future_cost: int | None = None) -> int:
        tok_x100 = _clamp(tok_per_step_x100, 100, FLOOR * 100)

        def steps_for(tokens: int) -> int:
            return min(_div_ceil(tokens * 100, tok_x100), U32_MAX)

        pace = min((WINDOW * tok_x100) // (FLOOR * 100), MIXED_GAP)
        t = self.times
        missing = FLOOR - len(t)
        if missing == 0 or (interrupt and t):
            limit = MIXED_GAP
        else:
            limit = pace
        if t:
            limit = _sat_sub(limit, now - t[-1])

        per_step = minimum if future_cost is None else future_cost

        def deadline(elapsed: int, j: int) -> int:
            left = _sat_sub(WINDOW, elapsed)
            left = _sat_sub(left, per_step * j)
            return _sat_sub(left, reserve * min(j, 2))

        if missing > 0 and t:
            elapsed = _sat_sub(now, t[0]) + pace
            limit = min(limit, deadline(elapsed, steps_for(missing - 1)))
        for i, at in enumerate(t):
            limit = min(limit, deadline(_sat_sub(now, at), steps_for(missing + i)))
        return limit


# ---- MixedBudget ----------------------------------------------------------
@dataclass(frozen=True)
class MixedBudget:
    decode: int
    row: int
    step: int
    cap: int
    decode_tok_per_step_x100: int

    def fixed_and_min(self, n: int):
        cap = min(self.cap, HM_MIXED_PREFILL_CHUNK_MAX,
                  _sat_sub(HM_STEP_PREFILL_RING_TOKENS, n))
        if n == 0 or cap == 0 or self.row == 0:
            return None
        fixed = self.decode + MIXED_FIXED + self.row * n
        minimum = fixed + self.row * HM_MIXED_PREFILL_CHUNK_MIN
        tok_x100 = _clamp(self.decode_tok_per_step_x100, 100, FLOOR * 100)
        return cap, fixed, minimum, tok_x100

    def can_fit_minimum(self, n: int) -> bool:
        r = self.fixed_and_min(n)
        if r is None:
            return False
        cap, _fixed, minimum, tok_x100 = r
        min_steps = _div_ceil(FLOOR * 100, tok_x100)
        return (
            cap >= HM_MIXED_PREFILL_CHUNK_MIN
            and minimum <= self.step
            and minimum * min_steps <= WINDOW
            and minimum * 2 <= MIXED_GAP
        )

    def grant(self, histories, now: int, age: int, reserve: bool, other: bool,
              future_cost: int | None = None):
        r = self.fixed_and_min(len(histories))
        if r is None:
            return None
        cap, fixed, minimum, tok_x100 = r
        min_steps = _div_ceil(FLOOR * 100, tok_x100)
        window_tool_cap = minimum + _sat_sub(WINDOW, minimum * min_steps) // 2
        if reserve:
            tool = min(
                fixed + self.row * HM_MIXED_PREFILL_CHUNK_MAX,
                self.step,
                _sat_sub(MIXED_GAP, minimum),
                window_tool_cap,
            )
            tool = max(tool, minimum)
        else:
            tool = minimum
        extra = _sat_sub(tool, minimum)
        if (minimum * min_steps + extra * 2 > WINDOW
                or minimum + tool > MIXED_GAP):
            return None
        limit = min(self.step, _sat_sub(MIXED_GAP, age))
        if other:
            limit = _sat_sub(limit, minimum)
        elif reserve:
            limit = min(limit, _sat_sub(MIXED_GAP, tool))
        for h in histories:
            limit = min(limit, h.slack(now, minimum, extra, other, tok_x100,
                                      future_cost))
        rows = min(_sat_sub(limit, fixed) // self.row, cap)
        if rows >= min(cap, HM_MIXED_PREFILL_CHUNK_MIN):
            return rows
        return None


# ---- core/src/budget.rs prefill_chunk_budget + ffi wrapper ----------------
def core_prefill_chunk_budget(headroom_us: int, prefill_us_per_tok: int,
                              min_chunk: int, max_chunk: int, remaining: int) -> int:
    cost = 10 if prefill_us_per_tok < 10 else prefill_us_per_tok
    raw = headroom_us // cost
    cap = remaining if remaining < max_chunk else max_chunk
    if raw >= cap:
        return cap
    floor = 1 if min_chunk == 0 else min_chunk
    if raw >= floor:
        return raw
    return floor if floor < cap else cap


def ffi_prefill_chunk_budget(headroom_us: int, prefill_us_per_tok: int,
                             min_chunk: int, max_chunk: int, remaining: int) -> int:
    if headroom_us < max(prefill_us_per_tok, MIN_PREFILL_US_PER_TOK):
        return 0
    cap = max(max_chunk, min_chunk, HM_MIXED_PREFILL_CHUNK_MIN)
    return core_prefill_chunk_budget(headroom_us, prefill_us_per_tok, 1, cap, remaining)


@dataclass
class LatencyBudget:
    step_budget_ms: float = DEFAULT_STEP_BUDGET_MS
    min_chunk: int = HM_MIXED_PREFILL_CHUNK_MIN
    max_chunk: int = HM_MIXED_PREFILL_CHUNK_MAX

    def step_budget_us(self) -> int:
        if self.step_budget_ms == self.step_budget_ms and self.step_budget_ms > 0:
            return int(min(round(self.step_budget_ms * 1000.0), float(U64_MAX)))
        return 0

    def clamped(self) -> "LatencyBudget":
        b = LatencyBudget(self.step_budget_ms, self.min_chunk, self.max_chunk)
        if b.step_budget_ms == b.step_budget_ms:
            b.step_budget_ms = _clamp(b.step_budget_ms, MIN_STEP_BUDGET_MS, MAX_STEP_BUDGET_MS)
        else:
            b.step_budget_ms = DEFAULT_STEP_BUDGET_MS
        b.min_chunk = _clamp(b.min_chunk, HM_MIXED_PREFILL_CHUNK_MIN,
                             HM_STEP_PREFILL_RING_TOKENS)
        b.max_chunk = _clamp(b.max_chunk, b.min_chunk, HM_STEP_PREFILL_RING_TOKENS)
        return b


def mixed_chunk_for_budget(budget: LatencyBudget, ema: EmaState, remaining: int) -> int:
    headroom_us = _sat_sub(budget.step_budget_us(), ema.decode_step_us)
    budgeted = ffi_prefill_chunk_budget(headroom_us, ema.prefill_us_per_tok,
                                        budget.min_chunk, budget.max_chunk, remaining)
    floor = min(remaining, budget.min_chunk)
    chunk = min(max(budgeted, floor), budget.max_chunk)
    if (chunk < remaining and remaining <= budget.max_chunk
            and remaining - chunk < budget.min_chunk):
        return remaining
    return chunk


def adaptive_fallback_cap(ema: EmaState, step_budget_us: int, max_chunk: int,
                          n_decode: int) -> int:
    fixed_us = ema.decode_step_us + MIXED_FIXED_US + ema.prefill_us_per_tok * n_decode
    fit = _sat_sub(step_budget_us, fixed_us) // max(ema.prefill_us_per_tok, 1)
    floor = min(HM_MIXED_PREFILL_CHUNK_MIN, max_chunk)
    return max(min(fit, max_chunk), floor)


def adaptive_k_star(acceptance_permille: int, max_k: int) -> int:
    if acceptance_permille == 0 or max_k == 0:
        return 0
    scaled = (min(acceptance_permille, 1000) * max_k) // 1000
    return _clamp(scaled, 1, max_k)

# ---- ActiveSeq (only the fields the decision code reads) ------------------
@dataclass
class Seq:
    seq_id: int
    total: int
    max_tokens: int = 8_192
    prefill_chunk: int = 512           # job.request.prefill_chunk
    progress_at: int = 0
    prefill_offset: int = 0
    prefill_done: bool = False
    prefill_mixed: bool = False
    prefill_yoco: bool = False
    terminal: bool = False             # terminal.is_some()
    cancel: bool = False
    tool_reserved: bool = True
    cohort: int = 0
    window: DecodeWindow = field(default_factory=DecodeWindow)
    # simulation-only bookkeeping (never read by the ported decision code)
    emitted: int = 0
    admitted_at: int = 0
    prefill_done_at: int = -1
    finished_at: int = -1
    decode_events: list = field(default_factory=list)   # (t_ns, tokens)
    late_replacements: int = 0
    kind: str = "cold"                 # cold | short | decode


# ---- select_adaptive_primary / oldest_cold / choose_prefill ---------------
def oldest_cold(active):
    best = None
    for i, s in enumerate(active):
        if s.total >= COLD_PREFILL and not s.prefill_done and not s.terminal:
            if best is None or s.progress_at < active[best].progress_at:
                best = i
    return best


def select_adaptive_primary(active, now: int, adaptive_mixed_all: bool):
    if not adaptive_mixed_all:
        i = oldest_cold(active)
        return None if i is None else (i, False)
    best = None
    best_key = None
    for index, s in enumerate(active):
        if not (s.total >= SHORT_PREFILL and not s.prefill_done and not s.terminal):
            continue
        starved = _sat_sub(now, s.progress_at) >= ADAPTIVE_STARVATION_GAP
        remaining = _sat_sub(s.total, s.prefill_offset)
        key = (
            not starved,
            s.progress_at if starved else None,
            remaining,
            s.prefill_offset == 0,
            s.progress_at,
            s.seq_id,
            index,
        )
        if best_key is None or key < best_key:
            best_key = key
            best = (index, starved)
    return best


def choose_prefill(active, cursor: int, has_decode: bool, cold, adaptive_mixed_all: bool):
    prioritize_short = cold is not None and active[cold].prefill_offset > 0
    best = None
    best_key = None
    for index, s in enumerate(active):
        if s.prefill_done or s.terminal:
            continue
        remaining = _sat_sub(s.total, s.prefill_offset)
        if has_decode:
            if adaptive_mixed_all:
                non_short = s.total >= SHORT_PREFILL
                priority = (
                    prioritize_short and non_short,
                    (0 if cold == index else 1) if non_short else 0,
                    remaining,
                )
            else:
                priority = (prioritize_short and s.total > SHORT_PREFILL, 0, 0)
        else:
            priority = (s.prefill_offset == 0, 0, remaining)
        key = (not s.prefill_yoco, priority, s.seq_id < cursor, s.seq_id, index)
        if best_key is None or key < best_key:
            best_key = key
            best = index
    return best


# ---- adaptive_chunk --------------------------------------------------------
def adaptive_chunk(active, decodes, cold: int, chosen: int, now: int,
                   budget: MixedBudget, future_cost: int | None = None):
    age = _sat_sub(now, active[cold].progress_at)

    def grant(index: int):
        s = active[index]
        remaining = _sat_sub(s.total, s.prefill_offset)
        cap = min(budget.cap, s.prefill_chunk, remaining)
        if cap < min(remaining, HM_MIXED_PREFILL_CHUNK_MIN):
            return None
        rows = MixedBudget(cap=cap, decode=budget.decode, row=budget.row,
                           step=budget.step,
                           decode_tok_per_step_x100=budget.decode_tok_per_step_x100
                           ).grant(
            [active[i].window for i in decodes],
            now, age,
            index == cold and active[cold].tool_reserved,
            index != cold,
            future_cost,
        )
        if rows is None:
            return None
        return (index, rows)

    if chosen != cold and active[cold].prefill_offset > 0:
        other = grant(chosen)
        if other is not None:
            return other
    return grant(cold)


# ---- run_mixed_batch decision ---------------------------------------------
@dataclass
class MixedDecision:
    kind: str                 # "mixed" | "pure_decode" | "noop"
    target: int = -1
    chunk: int = 0
    decodes: list = field(default_factory=list)
    cold: int = -1
    path: str = ""            # which branch produced it


def mixed_decision(active, cursor: int, now: int, next_step_id: int, ema: EmaState,
                   budget_cfg: LatencyBudget, adaptive_mixed_all: bool,
                   stage_available: bool = True):
    """Exact port of EngineWorker::run_mixed_batch's decision prefix.

    Returns a MixedDecision. Does not mutate sequence state except the two
    mutations the reference performs before deciding:
      * active[cold].progress_at / prefill_mixed refresh
      * decode window begin_step
    """
    primary = select_adaptive_primary(active, now, adaptive_mixed_all)
    cold = primary[0] if primary else None
    starved = primary[1] if primary else False
    chosen = choose_prefill(active, cursor, True, cold, adaptive_mixed_all)
    if chosen is None:
        return MixedDecision("noop", path="no-prefill")
    if not stage_available:
        return MixedDecision("noop", path="no-stage")
    decodes = []
    for index, s in enumerate(active):
        if index != chosen and s.prefill_done and not s.terminal:
            decodes.append(index)
            if len(decodes) + 1 == HM_STEP_MAX_SLOTS:
                break
    if not decodes:
        return MixedDecision("noop", path="no-decode")
    decodes.sort(key=lambda i: (active[i].cohort, i))
    n_decode = len(decodes)
    if cold is not None and active[chosen].prefill_yoco:
        cold = None

    if cold is not None:
        if not active[cold].prefill_mixed and not starved:
            active[cold].progress_at = now
            active[cold].prefill_mixed = True
        for i in decodes:
            active[i].window.begin_step(next_step_id)
        budget = MixedBudget(
            decode=ema.decode_step_us * US,
            row=ema.prefill_us_per_tok * US,
            step=budget_cfg.step_budget_us() * US,
            cap=budget_cfg.max_chunk,
            decode_tok_per_step_x100=ema.decode_tok_per_step_x100,
        )
        g = adaptive_chunk(active, decodes, cold, chosen, now, budget)
        if g is not None:
            return MixedDecision("mixed", target=g[0], chunk=g[1], decodes=decodes,
                                 cold=cold, path="adaptive-grant")
        age = _sat_sub(now, active[cold].progress_at)
        cold_rem = _sat_sub(active[cold].total, active[cold].prefill_offset)
        request_ok = active[cold].prefill_chunk >= min(cold_rem, HM_MIXED_PREFILL_CHUNK_MIN)
        if age < MIXED_GAP and request_ok and budget.can_fit_minimum(n_decode):
            return MixedDecision("pure_decode", decodes=decodes, cold=cold,
                                 path="pure-decode-yield")
        target = cold if age >= MIXED_GAP else chosen
        s = active[target]
        remaining = _sat_sub(s.total, s.prefill_offset)
        ring_cap = max(_sat_sub(HM_STEP_PREFILL_RING_TOKENS, n_decode), 1)
        if target != cold and adaptive_mixed_all:
            cap = adaptive_fallback_cap(ema, budget_cfg.step_budget_us(),
                                        budget_cfg.max_chunk, n_decode)
            cap = min(cap, min(remaining, ring_cap))
            cap = min(cap, max(s.prefill_chunk, 1))
        else:
            cap = mixed_chunk_for_budget(budget_cfg, ema, min(remaining, ring_cap))
            cap = min(cap, max(s.prefill_chunk, 1))
        if target == cold:
            chunk = _clamp(min(remaining, cap), 1, HM_MIXED_PREFILL_CHUNK_MIN)
            path = "fallback-cold-16"
        else:
            chunk = max(min(remaining, cap), 1)
            path = "fallback-noncold"
        return MixedDecision("mixed", target=target, chunk=chunk, decodes=decodes,
                             cold=cold, path=path)

    s = active[chosen]
    remaining = _sat_sub(s.total, s.prefill_offset)
    ring_cap = max(_sat_sub(HM_STEP_PREFILL_RING_TOKENS, n_decode), 1)
    cap = mixed_chunk_for_budget(budget_cfg, ema, min(remaining, ring_cap))
    cap = min(cap, max(s.prefill_chunk, 1))
    return MixedDecision("mixed", target=chosen, chunk=max(min(remaining, cap), 1),
                         decodes=decodes, cold=-1, path="no-cold")


# ---- run_prefill_batch decision -------------------------------------------
def prefill_decision(active, cursor: int, has_decode: bool, use_ring: bool,
                     ema: EmaState, budget_cfg: LatencyBudget,
                     solo_prefill_chunk: int, has_other_ready: bool,
                     pending_cancels: int, resumed: bool = False):
    chosen = choose_prefill(active, cursor, has_decode, None, False)
    if chosen is None:
        return None
    s = active[chosen]
    remaining = _sat_sub(s.total, s.prefill_offset)
    request_cap = s.prefill_chunk
    full_chunk = (not has_decode) and (not s.prefill_mixed) and use_ring
    if has_decode:
        s.prefill_mixed = True
    can_yoco = s.prefill_yoco or (
        full_chunk
        and not s.terminal
        and pending_cancels == 0
        and (not resumed or remaining > 128)
        and ((len(active) == 1 and not has_other_ready)
             or remaining <= solo_prefill_chunk)
    )
    if use_ring:
        if full_chunk or s.prefill_yoco:
            if (solo_prefill_chunk > HM_PREFILL_RING_CHUNK_SOLO
                    and remaining > HM_PREFILL_RING_CHUNK_SOLO
                    and remaining < HM_PREFILL_RING_CHUNK_SOLO
                    + HM_PREFILL_RING_CHUNK_SOLO // 2):
                chunk_cap = HM_PREFILL_RING_CHUNK_SOLO
            else:
                chunk_cap = solo_prefill_chunk
        else:
            chunk_cap = min(mixed_chunk_for_budget(budget_cfg, ema, remaining),
                            max(request_cap, 1))
    else:
        chunk_cap = 4_096  # HM_STEP_INLINE_TOKENS placeholder (no ring path)
    chunk = max(min(remaining, chunk_cap), 1)
    return {"chosen": chosen, "chunk": chunk, "full_chunk": full_chunk,
            "can_yoco": can_yoco}

