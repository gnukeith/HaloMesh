#!/usr/bin/env python3
"""Exact integer-ns model of the relevant H EngineWorker / scheduler paths.

Source references (read-only inputs):
  H = review/reference-v8/control-plane/src/{ffi.rs,scheduler.rs}
  patch = review/cycle/compare-v1/mb7/mb7-loop.patch
  events = review/cycle/compare-v1/events.md
No upstream code is executed. This is an independent L2 discrete-event model.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Optional

NS = 1
US = 1_000 * NS
MS = 1_000 * US
S = 1_000 * MS

FLOOR = 400
WINDOW = 10 * S
MIXED_GAP = 250 * MS
MIXED_FIXED_NS = 2_000 * US
HM_STEP_MAX_SLOTS = 256
HM_STEP_PREFILL_RING_TOKENS = 8192
HM_MIXED_PREFILL_CHUNK_MIN = 16
HM_MIXED_PREFILL_CHUNK_MAX = 512
HM_PREFILL_RING_CHUNK_SOLO = 4096
DEFAULT_SOLO_PREFILL_CHUNK = 4096
COLD_PREFILL = 409_600
SHORT_PREFILL = 1024
HM_LIVE_PREFIX_GRANULARITY = 128
MIN_PREFILL_US_PER_TOK = 10
DEFAULT_DECODE_STEP_US = 70_400
DEFAULT_PREFILL_US_PER_TOK = 1_390
DEFAULT_STEP_BUDGET_US = 120_000
DEFAULT_MIXED_MIN_CHUNK = 16
DEFAULT_MIXED_MAX_CHUNK = 512
MAX_VERIFY_TOKENS_PER_SLOT = 8


@dataclass
class Ema:
    prefill_us_per_tok: int = DEFAULT_PREFILL_US_PER_TOK
    decode_step_us: int = DEFAULT_DECODE_STEP_US

    def observe_mixed(self, elapsed_us: int, tokens: int, adaptive: bool) -> None:
        if adaptive:
            elapsed_us = max(0, elapsed_us - MIXED_FIXED_NS // US)
        marginal = max(0, elapsed_us - self.decode_step_us)
        if marginal > 0 and tokens > 0:
            sample = min(max(marginal // tokens, MIN_PREFILL_US_PER_TOK), 20_000)
            self.prefill_us_per_tok = (self.prefill_us_per_tok * 9 + sample) // 10

    def update_decode(self, elapsed_us: int) -> None:
        self.decode_step_us = (self.decode_step_us * 9 + elapsed_us) // 10

    def update_prefill(self, elapsed_us: int, tokens: int) -> None:
        if tokens >= 16 and elapsed_us > 0:
            sample = min(max(elapsed_us // tokens, MIN_PREFILL_US_PER_TOK), 20_000)
            self.prefill_us_per_tok = (self.prefill_us_per_tok * 9 + sample) // 10


@dataclass
class LatencyBudget:
    step_budget_us: int = DEFAULT_STEP_BUDGET_US
    min_chunk: int = DEFAULT_MIXED_MIN_CHUNK
    max_chunk: int = DEFAULT_MIXED_MAX_CHUNK


@dataclass
class DecodeWindow:
    step: int = 0
    times: list[int] = field(default_factory=list)

    def begin_step(self, step: int) -> None:
        if self.step + 1 != step:
            self.times.clear()
        self.step = step

    def record(self, at: int, count: int) -> bool:
        on_time = (
            (len(self.times) < FLOOR or at - self.times[0] <= WINDOW)
            and (not self.times or at - self.times[-1] <= MIXED_GAP)
        )
        count = min(count, FLOOR)
        expired = max(0, len(self.times) + count - FLOOR)
        if expired:
            del self.times[:expired]
        self.times.extend([at] * count)
        return on_time

    def slack(self, now: int, minimum: int, reserve: int, interrupt: bool) -> int:
        missing = FLOOR - len(self.times)
        if missing == 0 or (interrupt and bool(self.times)):
            limit = MIXED_GAP
        else:
            limit = WINDOW // FLOOR  # 25 ms
        if self.times:
            limit = max(0, limit - (now - self.times[-1]))

        def deadline(elapsed: int, j: int) -> int:
            left = max(0, WINDOW - elapsed)
            left = max(0, left - minimum * j)
            left = max(0, left - reserve * min(j, 2))
            return left

        if missing > 0 and self.times:
            elapsed = max(0, now - self.times[0]) + WINDOW // FLOOR
            limit = min(limit, deadline(elapsed, missing - 1))
        for i, at in enumerate(self.times):
            limit = min(limit, deadline(max(0, now - at), missing + i))
        return limit


def prefill_chunk_budget_wrapper(
    headroom_us: int,
    prefill_us_per_tok: int,
    min_chunk: int,
    max_chunk: int,
    remaining: int,
) -> int:
    # ffi.rs::prefill_chunk_budget wrapper around core::prefill_chunk_budget.
    if headroom_us < max(prefill_us_per_tok, MIN_PREFILL_US_PER_TOK):
        return 0
    cap = max(max_chunk, min_chunk, HM_MIXED_PREFILL_CHUNK_MIN)
    cost = max(prefill_us_per_tok, MIN_PREFILL_US_PER_TOK)
    raw = headroom_us // cost
    remcap = min(remaining, cap)
    if raw >= remcap:
        return remcap
    floor = 1
    if raw >= floor:
        return raw
    return floor if floor < remcap else remcap


def mixed_chunk_for_budget(budget: LatencyBudget, ema: Ema, remaining: int) -> int:
    headroom = max(0, budget.step_budget_us - ema.decode_step_us)
    budgeted = prefill_chunk_budget_wrapper(
        headroom,
        ema.prefill_us_per_tok,
        budget.min_chunk,
        budget.max_chunk,
        remaining,
    )
    floor = min(remaining, budget.min_chunk)
    chunk = max(budgeted, floor)
    chunk = min(chunk, budget.max_chunk)
    if chunk < remaining and remaining <= budget.max_chunk and remaining - chunk < budget.min_chunk:
        return remaining
    return chunk


@dataclass
class MixedBudget:
    decode_ns: int
    row_ns: int
    step_ns: int
    cap: int

    def grant(
        self,
        histories: list[DecodeWindow],
        now: int,
        age: int,
        reserve: bool,
        other: bool,
    ) -> Optional[int]:
        n = len(histories)
        cap = min(self.cap, HM_MIXED_PREFILL_CHUNK_MAX, HM_STEP_PREFILL_RING_TOKENS - n)
        if n == 0 or cap == 0 or self.row_ns == 0:
            return None

        fixed = self.decode_ns + MIXED_FIXED_NS + self.row_ns * n

        def cost(rows: int) -> int:
            return fixed + self.row_ns * rows

        minimum = cost(HM_MIXED_PREFILL_CHUNK_MIN)
        tool = min(cost(HM_MIXED_PREFILL_CHUNK_MAX), self.step_ns) if reserve else minimum
        extra = max(0, tool - minimum)
        if minimum * FLOOR + extra * 2 > WINDOW or minimum + tool > MIXED_GAP:
            return None
        limit = min(self.step_ns, max(0, MIXED_GAP - age))
        if other:
            limit = max(0, limit - minimum)
        elif reserve:
            limit = min(limit, MIXED_GAP - tool)
        for h in histories:
            limit = min(limit, h.slack(now, minimum, extra, other))
        rows = (max(0, limit - fixed) // self.row_ns) if limit > fixed else 0
        rows = min(rows, cap)
        return rows if rows >= min(cap, HM_MIXED_PREFILL_CHUNK_MIN) else None


@dataclass
class Request:
    rid: int
    user_id: int
    input_len: int
    max_tokens: int
    prefill_chunk: int = 512
    prefix_tokens: int = 0
    resumed: bool = False
    session_key: Optional[tuple] = None
    park_on_finish: bool = False
    images: bool = False
    lease_admitted_at: Optional[int] = None
    cancel_requested: bool = False
    callback_cost_ns: int = 0
    # scenario hooks
    on_complete: Optional[Callable[["Worker", "Request", Any, bool], None]] = None


@dataclass
class ActiveSeq:
    progress_at: int
    window: DecodeWindow
    tool_reserved: bool
    request: Request
    seq_id: int
    cohort: int
    emitted_base: int
    prefix_tokens: int
    total: int
    gen_start: int
    input_len: int
    max_tokens: int
    prefill_offset: int = 0
    prefill_done: bool = False
    prefill_mixed: bool = False
    prefill_yoco: bool = False
    resumed: bool = False
    last_token_id: int = 0
    last_pos: int = 0
    next_index: int = 0
    count: int = 0
    touched_engine: bool = False
    terminal: Any = None  # None, ("ok", finish), ("err", msg, code)
    terminal_seq: int = 0
    session_key: Optional[tuple] = None
    park_on_finish: bool = False
    # test/reporting helpers
    total_emitted_engine: int = 0
    total_emitted_client: int = 0


@dataclass
class PendingCancel:
    seq_id: int
    pos: int
    request: Optional[Request]
    result: Any


@dataclass
class Parked:
    seq_id: int
    last_pos: int
    total_len: int
    emitted_total: int
    session_key: tuple
    lease_admitted_at: Optional[int]
    last_used: int


@dataclass
class StepPlan:
    duration_ns: int
    # slot emissions: list per slot in batch order; each entry list of (token_id, flags)
    emissions: list[list[tuple[int, int]]] = field(default_factory=list)
    # optional error status
    status: int = 0
    # engine callback times (relative to step start) per emitted token; optional
    emit_offsets_ns: Optional[list[list[int]]] = None
    # client receipt extra delay per token relative to engine callback
    client_delay_ns: int = 0
    # callback side-effect durations (completion callbacks execute on worker)
    callback_cost_ns: int = 0


class Worker:
    def __init__(
        self,
        *,
        now: int = 0,
        patch: bool = True,
        solo_prefill_chunk: int = DEFAULT_SOLO_PREFILL_CHUNK,
        budget: Optional[LatencyBudget] = None,
        ema: Optional[Ema] = None,
        max_batch_seqs: int = 64,
        mixed_batch_enabled: bool = True,
        stage_prefill: bool = True,
        engine_plan: Optional[Callable[["Worker", str, list[tuple[str, Any]]], StepPlan]] = None,
        session_ttl: int = 60 * S,
        debug: bool = False,
    ) -> None:
        self.now = now
        self.patch = patch
        self.solo_prefill_chunk = min(max(solo_prefill_chunk, 512), 8192)
        self.budget = budget or LatencyBudget()
        self.ema = ema or Ema()
        self.max_batch_seqs = max_batch_seqs
        self.mixed_batch_enabled = mixed_batch_enabled
        self.stage_prefill = stage_prefill
        self.engine_plan = engine_plan or self.default_plan
        self.session_ttl = session_ttl
        self.debug = debug

        self.queue: list[Request] = []
        self.arrivals: list[tuple[int, Request]] = []
        self.cancel_events: list[tuple[int, Request]] = []
        self.purge_events: list[tuple[int, int]] = []  # time, user_id
        self.active: list[ActiveSeq] = []
        self.parked: dict[tuple, Parked] = {}
        self.pending_cancels: list[PendingCancel] = []
        self.orphans: list[tuple[int, int]] = []
        self.next_step_id = 1
        self.next_seq_id = 1
        self.live_event_seq = 1
        self.step_records: list[dict[str, Any]] = []
        self.token_events_engine: list[dict[str, Any]] = []
        self.token_events_client: list[dict[str, Any]] = []
        self.events: list[dict[str, Any]] = []
        self.completed: list[dict[str, Any]] = []
        self.steps_executed = 0
        self.broken = False
        self.stopped = False
        self.seq_rid: dict[int, int] = {}

    # ---------- helpers ----------
    def log(self, kind: str, **kw: Any) -> None:
        item = {"t": self.now, "kind": kind}
        item.update(kw)
        self.events.append(item)

    def enqueue(self, req: Request, at: int) -> None:
        self.arrivals.append((at, req))
        self.arrivals.sort(key=lambda x: (x[0], x[1].rid))

    def request_cancel(self, req: Request, at: int) -> None:
        self.cancel_events.append((at, req))

    def schedule_purge(self, user_id: int, at: int) -> None:
        self.purge_events.append((at, user_id))

    def _ingest_external(self) -> None:
        # arrivals whose wall time <= now are visible to the queue
        remain = []
        for at, req in self.arrivals:
            if at <= self.now:
                self.queue.append(req)
                self.log("arrival", rid=req.rid)
            else:
                remain.append((at, req))
        self.arrivals = remain
        for at, req in list(self.cancel_events):
            if at <= self.now:
                req.cancel_requested = True
                self.cancel_events.remove((at, req))
        for item in list(self.purge_events):
            at, user_id = item
            if at <= self.now:
                self.purge_events.remove(item)
                self.process_purge(user_id)

    def next_external_time(self) -> Optional[int]:
        ts = [t for t, _ in self.arrivals]
        ts += [t for t, _ in self.cancel_events]
        ts += [t for t, _ in self.purge_events]
        return min(ts) if ts else None

    def tick(self, delta: int) -> None:
        assert delta >= 0
        self.now += delta

    def default_plan(self, worker: "Worker", kind: str, slots: list[tuple[str, Any]]) -> StepPlan:
        # Simple feasible default: 1 token per decode slot, 1 token on last prefill chunk.
        emissions: list[list[tuple[int, int]]] = []
        for slot_kind, payload in slots:
            if slot_kind == "decode":
                emissions.append([(100, 0)])
            elif slot_kind == "prefill":
                _seq, _chunk, last = payload
                emissions.append([(200, 0)] if last else [])
            else:
                emissions.append([])
        return StepPlan(
            duration_ns=10 * MS,
            emissions=emissions,
            emit_offsets_ns=[[0] * len(e) for e in emissions],
        )

    # ---------- queue/control ----------
    def process_purge(self, user_id: int) -> None:
        self.log("purge", user_id=user_id)
        self.expire_parked()
        removed = 0
        # remove queued user jobs
        kept_q = []
        for req in self.queue:
            if req.user_id == user_id:
                self.complete_request(req, ("err", "Cancelled", "cancel"), parked=False)
                removed += 1
            else:
                kept_q.append(req)
        self.queue = kept_q
        # cancel active user
        keep_active = []
        for seq in self.active:
            if seq.request.user_id != user_id:
                keep_active.append(seq)
                continue
            removed += 1
            if seq.terminal is not None and seq.terminal[0] == "ok" and seq.terminal_seq != 0:
                result = seq.terminal
            else:
                result = ("err", "Cancelled", "cancel")
            if seq.touched_engine:
                self.pending_cancels.append(PendingCancel(seq.seq_id, seq.last_pos, seq.request, result))
            else:
                self.complete_request(seq.request, result, parked=False)
        self.active = keep_active
        # purge parked user
        for key in [k for k, _p in self.parked.items() if k[0] == user_id]:
            p = self.parked.pop(key)
            self.orphans.append((p.seq_id, p.last_pos))
        if self.pending_cancels:
            self.execute_cancels()
        if self.orphans:
            self.send_orphans()

    def expire_parked(self) -> None:
        for key in list(self.parked):
            p = self.parked[key]
            if self.now - p.last_used >= self.session_ttl:
                self.parked.pop(key)
                self.orphans.append((p.seq_id, p.last_pos))
                self.log("park_expire", seq_id=p.seq_id)

    def execute_cancels(self) -> None:
        while self.pending_cancels:
            chunk = self.pending_cancels[:HM_STEP_MAX_SLOTS]
            del self.pending_cancels[: len(chunk)]
            slots = [("cancel", (p.seq_id, p.pos)) for p in chunk]
            status = self.call_engine("cancel", slots)
            if status != 0:
                self.broken = True
                for p in chunk:
                    self.complete_request(p.request, ("err", "cancel step failed", "unavailable"), parked=False)
                return
            for p in chunk:
                self.complete_request(p.request, p.result, parked=False)

    def send_orphans(self) -> None:
        if not self.orphans:
            return
        cancels = self.orphans[:]
        self.orphans.clear()
        for chunk in [cancels[i : i + HM_STEP_MAX_SLOTS] for i in range(0, len(cancels), HM_STEP_MAX_SLOTS)]:
            slots = [("cancel", item) for item in chunk]
            if self.call_engine("cancel", slots) != 0:
                self.broken = True
                return

    # ---------- engine boundary ----------
    def call_engine(self, kind: str, slots: list[tuple[str, Any]], adaptive: bool = False) -> int:
        step_id = self.next_step_id
        start = self.now
        plan = self.engine_plan(self, kind, slots)
        dur = plan.duration_ns
        assert dur >= 0
        step_record = {
            "t_start": start,
            "t_end": start + dur,
            "kind": kind,
            "step_id": step_id,
            "slots": [(k, self._slot_summary(k, p)) for k, p in slots],
            "token_start_idx": len(self.token_events_engine),
        }
        # callbacks occur inside the engine step at offsets
        for si, ((sk, sp), em) in enumerate(zip(slots, plan.emissions)):
            offsets = (plan.emit_offsets_ns[si] if plan.emit_offsets_ns else [0] * len(em))
            for ti, (tok, flags) in enumerate(em):
                off = offsets[ti] if ti < len(offsets) else 0
                t_engine = start + off
                t_client = t_engine + plan.client_delay_ns
                ev = {
                    "t": t_engine,
                    "t_step_end": start + dur,
                    "kind": "token",
                    "rid": self._slot_rid(sk, sp),
                    "seq_id": self._slot_seq_id(sk, sp),
                    "token_id": tok,
                    "flags": flags,
                    "step_id": step_id,
                    "slot_index": si,
                    "phase": kind,
                    "is_decode": sk == "decode",
                }
                self.token_events_engine.append(ev)
                cev = dict(ev)
                cev["t"] = t_client
                cev["engine_t"] = t_engine
                self.token_events_client.append(cev)
        # time advances to engine return
        self.now = start + dur
        self.steps_executed += 1
        step_record["status"] = plan.status
        step_record["adaptive"] = adaptive
        self.step_records.append(step_record)
        if plan.status != 0:
            return plan.status
        elapsed_us = dur // US
        if kind == "decode":
            self.ema.update_decode(elapsed_us)
        elif kind == "prefill":
            # payload for prefill is (seq, chunk, last); tokens=chunk
            if slots:
                chunk = slots[0][1][1]
                self.ema.update_prefill(elapsed_us, chunk)
        elif kind == "mixed":
            if slots:
                _seq, chunk, _last = slots[0][1]
                if chunk >= 16:
                    self.ema.observe_mixed(elapsed_us, chunk, adaptive)
        self.next_step_id += 1
        return 0

    @staticmethod
    def _slot_rid(kind: str, payload: Any) -> int:
        if kind in ("prefill", "mixed"):
            seq = payload[0]
            return seq.request.rid if hasattr(seq, "request") else -1
        if kind == "decode":
            return payload.request.rid
        return -1

    @staticmethod
    def _slot_seq_id(kind: str, payload: Any) -> int:
        if kind == "prefill":
            return payload[0].seq_id
        if kind == "decode":
            return payload.seq_id
        if kind == "cancel":
            return payload[0]
        return -1

    @staticmethod
    def _slot_summary(kind: str, payload: Any) -> Any:
        if kind == "prefill":
            seq, chunk, last = payload
            return {"seq_id": seq.seq_id, "chunk": chunk, "last": last, "pos": seq.prefill_offset}
        if kind == "mixed":
            seq, chunk, last = payload
            return {"chosen": seq.seq_id, "chunk": chunk, "last": last}
        if kind == "decode":
            return {"seq_id": payload.seq_id}
        if kind == "cancel":
            return {"seq_id": payload[0], "pos": payload[1]}
        return {}

    # ---------- admission / completion ----------
    def complete_request(self, req: Optional[Request], result: Any, parked: bool) -> None:
        if req is None:
            return
        self.completed.append({"t": self.now, "rid": req.rid, "result": result, "parked": parked})
        self.log("complete", rid=req.rid, result=result, parked=parked)
        if req.on_complete is not None:
            cb = req.on_complete
            req.on_complete = None
            cb(self, req, result, parked)
        if req.callback_cost_ns:
            self.now += req.callback_cost_ns

    def drain_terminals(self) -> None:
        index = 0
        while index < len(self.active):
            if self.active[index].terminal is None:
                index += 1
                continue
            seq = self.active[index]
            self.active[index] = self.active[-1]
            self.active.pop()
            result = seq.terminal
            should_park = (
                not self.broken
                and seq.touched_engine
                and seq.park_on_finish
                and seq.session_key is not None
                and result[0] == "ok"
            )
            if should_park:
                self.park_seq(seq, result)
                continue
            if seq.touched_engine and not self.broken:
                self.pending_cancels.append(PendingCancel(seq.seq_id, seq.last_pos, seq.request, result))
            else:
                self.complete_request(seq.request, result, parked=False)

    def park_seq(self, seq: ActiveSeq, result: Any) -> None:
        key = seq.session_key
        assert key is not None
        total_len = seq.input_len + seq.count
        emitted_total = seq.emitted_base + seq.count
        # complete parked=true (lease retained in parked entry)
        self.complete_request(seq.request, result, parked=True)
        if key in self.parked:
            old = self.parked.pop(key)
            self.orphans.append((old.seq_id, old.last_pos))
        self.expire_parked()
        while len(self.parked) >= 16:
            old_key = min(self.parked, key=lambda k: self.parked[k].last_used)
            old = self.parked.pop(old_key)
            self.orphans.append((old.seq_id, old.last_pos))
        self.parked[key] = Parked(
            seq_id=seq.seq_id,
            last_pos=seq.last_pos,
            total_len=total_len,
            emitted_total=emitted_total,
            session_key=key,
            lease_admitted_at=seq.request.lease_admitted_at,
            last_used=self.now,
        )

    def admit_pending(self) -> None:
        self.expire_parked()
        while len(self.active) < self.max_batch_seqs:
            if self.broken or self.pending_cancels:
                break
            yoco_busy = any(s.prefill_yoco and not s.prefill_done and s.terminal is None for s in self.active)
            idx_match = None
            for i, req in enumerate(self.queue):
                if not yoco_busy:
                    idx_match = i
                    break
            if idx_match is None:
                break
            req = self.queue.pop(idx_match)
            if req.cancel_requested:
                self.complete_request(req, ("err", "Cancelled", "cancel"), parked=False)
                continue
            progress_origin = req.lease_admitted_at  # captured before parked swap
            resumed = False
            prefix_tokens = req.prefix_tokens or 0
            total = req.input_len - prefix_tokens
            emitted_base = 0
            seq_id = self.next_seq_id
            self.next_seq_id += 1
            if req.session_key is not None and req.session_key in self.parked:
                parked = self.parked[req.session_key]
                prefix_tokens = parked.total_len
                total = req.input_len - prefix_tokens
                emitted_base = parked.emitted_total
                seq_id = parked.seq_id
                resumed = True
                self.parked.pop(req.session_key)
            self.seq_rid[seq_id] = req.rid
            self.active.append(
                ActiveSeq(
                    progress_at=progress_origin if progress_origin is not None else self.now,
                    window=DecodeWindow(),
                    tool_reserved=True,
                    request=req,
                    seq_id=seq_id,
                    cohort=req.user_id,
                    emitted_base=emitted_base,
                    prefix_tokens=prefix_tokens,
                    total=total,
                    gen_start=req.input_len,
                    input_len=req.input_len,
                    max_tokens=req.max_tokens,
                    resumed=resumed,
                    session_key=req.session_key,
                    park_on_finish=req.park_on_finish,
                    last_pos=(prefix_tokens - 1) if resumed else (req.input_len - 1),
                    last_token_id=0,
                )
            )
            self.log(
                "admit",
                rid=req.rid,
                seq_id=seq_id,
                total=total,
                resumed=resumed,
                progress_at=self.active[-1].progress_at,
                lease_admitted_at=progress_origin,
            )

    # ---------- selection ----------
    @staticmethod
    def choose_prefill(active: list[ActiveSeq], cursor: int, has_decode: bool, cold: Optional[int]) -> Optional[int]:
        cands = []
        prioritize_short = cold is not None and active[cold].prefill_offset > 0
        for idx, seq in enumerate(active):
            if seq.prefill_done or seq.terminal is not None:
                continue
            remaining = max(0, seq.total - seq.prefill_offset)
            if has_decode:
                priority = (prioritize_short and seq.total > SHORT_PREFILL, 0)
            else:
                priority = (seq.prefill_offset == 0, remaining)
            key = (not seq.prefill_yoco, priority, seq.seq_id < cursor, seq.seq_id, idx)
            cands.append((key, idx))
        if not cands:
            return None
        return min(cands)[1]

    @staticmethod
    def oldest_cold(active: list[ActiveSeq]) -> Optional[int]:
        cands = [
            ((seq.progress_at, seq.seq_id), idx)
            for idx, seq in enumerate(active)
            if seq.total >= COLD_PREFILL and not seq.prefill_done and seq.terminal is None
        ]
        return min(cands)[1] if cands else None

    def initial_grant_interleave(
        self,
        active: list[ActiveSeq],
        chosen: int,
        has_decode: bool,
    ) -> Optional[int]:
        if (
            has_decode
            or not self.stage_prefill
            or active[chosen].prefill_mixed
            or active[chosen].prefill_offset == 0
            or any(s.prefill_yoco and not s.prefill_done and s.terminal is None for s in active)
        ):
            return None
        cand = active[chosen]
        remaining = max(0, cand.total - cand.prefill_offset)
        if remaining <= self.solo_prefill_chunk:
            return None
        elig = [
            ((seq.progress_at, seq.seq_id), idx)
            for idx, seq in enumerate(active)
            if idx != chosen
            and seq.prefill_offset == 0
            and not seq.prefill_done
            and seq.terminal is None
            and not seq.prefill_yoco
            and seq.total > 0
        ]
        return min(elig)[1] if elig else None

    def adaptive_chunk(
        self,
        active: list[ActiveSeq],
        decodes: list[int],
        cold: int,
        chosen: int,
        now: int,
        budget: MixedBudget,
    ) -> Optional[tuple[int, int]]:
        age = max(0, now - active[cold].progress_at)

        def grant(index: int) -> Optional[tuple[int, int]]:
            seq = active[index]
            remaining = max(0, seq.total - seq.prefill_offset)
            cap = min(budget.cap, seq.request.prefill_chunk, remaining)
            if cap < min(remaining, HM_MIXED_PREFILL_CHUNK_MIN):
                return None
            rows = MixedBudget(
                decode_ns=budget.decode_ns,
                row_ns=budget.row_ns,
                step_ns=budget.step_ns,
                cap=cap,
            ).grant(
                [active[i].window for i in decodes],
                now,
                age,
                index == cold and active[cold].tool_reserved,
                index != cold,
            )
            return (index, rows) if rows is not None else None

        if (
            chosen != cold
            and active[cold].prefill_offset > 0
            and (other := grant(chosen)) is not None
        ):
            return other
        return grant(cold)

    # ---------- apply track / emitted ----------
    def next_live_seq(self) -> int:
        s = self.live_event_seq
        self.live_event_seq += 1
        return s

    def apply_track(self, seq: ActiveSeq, emitted: list[tuple[int, int]], is_decode: bool) -> None:
        seq.touched_engine = True
        seq.terminal_seq = 0
        if emitted:
            seq.next_index += len(emitted)
            seq.count += len(emitted)
            seq.total_emitted_engine += len(emitted)
            seq.last_token_id = emitted[-1][0]
            last_flags = emitted[-1][1]
            seq.last_pos = seq.gen_start + seq.next_index - 1
            if last_flags & 2:  # HM_TOKEN_FLAG_FINAL
                seq.terminal_seq = self.next_live_seq()
                seq.terminal = ("ok", "Stop")
            elif seq.count >= seq.max_tokens:
                seq.terminal_seq = self.next_live_seq()
                seq.terminal = ("ok", "Length")
        elif is_decode:
            seq.terminal = ("err", "decode step emitted no token", "rejected")

    # ---------- runs ----------
    def run_prefill_batch(self, cursor: int) -> int:
        has_decode = any(s.prefill_done and s.terminal is None for s in self.active)
        chosen = self.choose_prefill(self.active, cursor, has_decode, None)
        if chosen is None:
            return cursor
        if self.patch:
            alt = self.initial_grant_interleave(self.active, chosen, has_decode)
            if alt is not None:
                self.log("interleave", chosen=chosen, alt=alt)
                chosen = alt
        seq = self.active[chosen]
        seq_id = seq.seq_id
        cursor = (seq_id + 1) & 0xFFFFFFFF
        if cursor == 0:
            cursor = 1
        total = seq.total
        offset = seq.prefill_offset
        request_cap = seq.request.prefill_chunk
        use_ring = self.stage_prefill
        remaining = max(0, total - offset)
        full_chunk = (not has_decode) and (not seq.prefill_mixed) and use_ring
        if has_decode:
            seq.prefill_mixed = True
        # has_other_ready: queue job not deferred for live prefix; prefix cache disabled in model
        has_other_ready = len(self.queue) > 0
        can_yoco = seq.prefill_yoco or (
            full_chunk
            and not seq.request.images
            and not self.pending_cancels
            and seq.terminal is None
            and (not seq.resumed or remaining > HM_LIVE_PREFIX_GRANULARITY)
            and ((len(self.active) == 1 and not has_other_ready) or remaining <= self.solo_prefill_chunk)
        )
        if use_ring:
            if full_chunk or seq.prefill_yoco:
                if (
                    self.solo_prefill_chunk > HM_PREFILL_RING_CHUNK_SOLO
                    and remaining > HM_PREFILL_RING_CHUNK_SOLO
                    and remaining < HM_PREFILL_RING_CHUNK_SOLO + HM_PREFILL_RING_CHUNK_SOLO // 2
                ):
                    chunk_cap = HM_PREFILL_RING_CHUNK_SOLO
                else:
                    chunk_cap = self.solo_prefill_chunk
            else:
                chunk_cap = min(mixed_chunk_for_budget(self.budget, self.ema, remaining), max(1, request_cap))
        else:
            chunk_cap = 256
        chunk = max(1, min(remaining, chunk_cap))
        last = offset + chunk == total
        slots: list[tuple[str, Any]] = [("prefill", (seq, chunk, last))]
        cancel_slice: list[PendingCancel] = []
        if not can_yoco:
            take = min(HM_STEP_MAX_SLOTS - len(slots), len(self.pending_cancels))
            cancel_slice = self.pending_cancels[:take]
            del self.pending_cancels[:take]
            for p in cancel_slice:
                slots.append(("cancel", (p.seq_id, p.pos)))
        status = self.call_engine("prefill", slots)
        if status != 0:
            self.broken = True
            for p in cancel_slice:
                self.orphans.append((p.seq_id, p.pos))
                self.complete_request(p.request, ("err", "kernel backend status", "unavailable"), False)
            self.abort_work("kernel backend status")
            return cursor
        # complete_staged_cancels executes before post-step progress_at
        for p in cancel_slice:
            self.complete_request(p.request, p.result, parked=False)
        seq.prefill_offset = offset + chunk
        if last:
            seq.prefill_done = True
            seq.prefill_yoco = False
        elif can_yoco:
            seq.prefill_yoco = True
        if self.patch:
            seq.progress_at = self.now
        emitted = self.step_emitted(seq_id)
        self.apply_track(seq, emitted, is_decode=False)
        self.record_client_receipts(seq, emitted)
        return cursor

    def run_mixed_batch(self, cursor: int) -> int:
        cold = self.oldest_cold(self.active)
        chosen = self.choose_prefill(self.active, cursor, True, cold)
        if chosen is None:
            return cursor
        if not self.stage_prefill:
            return cursor
        decodes = []
        for idx, seq in enumerate(self.active):
            if idx != chosen and seq.prefill_done and seq.terminal is None:
                decodes.append(idx)
                if len(decodes) + 1 == HM_STEP_MAX_SLOTS:
                    break
        if not decodes:
            return cursor
        decodes.sort(key=lambda i: (self.active[i].cohort, i))
        n_decode = len(decodes)
        cold = cold if (cold is not None and not self.active[chosen].prefill_yoco) else None
        if cold is not None:
            for i in decodes:
                self.active[i].window.begin_step(self.next_step_id)
            budget = MixedBudget(
                decode_ns=self.ema.decode_step_us * US,
                row_ns=self.ema.prefill_us_per_tok * US,
                step_ns=self.budget.step_budget_us * US,
                cap=self.budget.max_chunk,
            )
            grant = self.adaptive_chunk(self.active, decodes, cold, chosen, self.now, budget)
            if grant is None:
                self.active[cold].terminal = (
                    "err",
                    "mixed prefill cannot meet decode or progress deadline",
                    "rejected",
                )
                self.log(
                    "reject_pre_step",
                    seq_id=self.active[cold].seq_id,
                    rid=self.active[cold].request.rid,
                    chosen=self.active[chosen].seq_id,
                    cold=self.active[cold].seq_id,
                    age=self.now - self.active[cold].progress_at,
                    offset=self.active[cold].prefill_offset,
                    total=self.active[cold].total,
                )
                return cursor
            chosen, chunk = grant
        else:
            seq = self.active[chosen]
            remaining = max(0, seq.total - seq.prefill_offset)
            ring_cap = max(1, HM_STEP_PREFILL_RING_TOKENS - n_decode)
            cap = min(
                mixed_chunk_for_budget(self.budget, self.ema, min(remaining, ring_cap)),
                max(1, seq.request.prefill_chunk),
            )
            chunk = max(1, min(remaining, cap))
        seq = self.active[chosen]
        seq_id = seq.seq_id
        cursor = (seq_id + 1) & 0xFFFFFFFF
        if cursor == 0:
            cursor = 1
        seq.prefill_mixed = True
        prefix_tokens = seq.prefix_tokens
        total = seq.total
        offset = seq.prefill_offset
        last = offset + chunk == total
        # slots: prefill, decodes, then cancels
        slots: list[tuple[str, Any]] = [("prefill", (seq, chunk, last))]
        for i in decodes:
            slots.append(("decode", self.active[i]))
        take = min(HM_STEP_MAX_SLOTS - len(slots), len(self.pending_cancels))
        cancel_slice = self.pending_cancels[:take]
        del self.pending_cancels[:take]
        for p in cancel_slice:
            slots.append(("cancel", (p.seq_id, p.pos)))
        status = self.call_engine("mixed", slots, adaptive=(cold is not None))
        if status != 0:
            self.broken = True
            # fail_staged_cancels
            for p in cancel_slice:
                self.orphans.append((p.seq_id, p.pos))
                self.complete_request(p.request, ("err", "kernel backend status", "unavailable"), False)
            self.abort_work("kernel backend status")
            return cursor
        for p in cancel_slice:
            self.complete_request(p.request, p.result, parked=False)
        on_time = True
        cold_progress_age = None
        if cold is not None:
            now = self.now
            cold_progress_age = now - self.active[cold].progress_at
            on_time = cold_progress_age <= MIXED_GAP
            self.active[chosen].progress_at = now
            if chosen != cold:
                self.active[cold].tool_reserved = False
        # chosen prefill track
        chosen_emitted = self.step_emitted(seq_id)
        self.active[chosen].prefill_offset = offset + chunk
        if last:
            self.active[chosen].prefill_done = True
            self.active[chosen].prefill_yoco = False
        self.apply_track(self.active[chosen], chosen_emitted, is_decode=False)
        self.record_client_receipts(self.active[chosen], chosen_emitted)
        # decodes in sorted slot order
        for pos_in_decodes, i in enumerate(decodes):
            dseq = self.active[i]
            dem = self.step_emitted(dseq.seq_id)
            self.apply_track(dseq, dem, is_decode=True)
            self.record_client_receipts(dseq, dem)
            if cold is not None and dseq.terminal is None:
                # H uses a fresh Instant::now() per decoder; model uses self.now with optional tick
                rec_at = self.now
                ok = dseq.window.record(rec_at, len(dem))
                on_time = on_time and ok
                if not ok:
                    self.log("late_decode_record_false", seq_id=dseq.seq_id)
        if cold is not None and not on_time and not (
            self.active[cold].terminal is not None and self.active[cold].terminal[0] == "err"
        ):
            prev = self.active[cold].terminal
            self.active[cold].terminal = (
                "err",
                "mixed prefill exceeded decode or progress deadline",
                "rejected",
            )
            self.log(
                "reject_post_step",
                seq_id=self.active[cold].seq_id,
                rid=self.active[cold].request.rid,
                overwritten=prev,
                offset=self.active[cold].prefill_offset,
                total=self.active[cold].total,
                cold_progress_age=cold_progress_age,
                on_time=on_time,
            )
        return cursor

    def step_emitted(self, seq_id: int) -> list[tuple[int, int]]:
        if not self.step_records:
            return []
        rec = self.step_records[-1]
        start_idx = rec.get("token_start_idx", 0)
        sid = rec["step_id"]
        out = []
        for ev in self.token_events_engine[start_idx:]:
            if ev["step_id"] == sid and ev["seq_id"] == seq_id:
                out.append((ev["token_id"], ev["flags"]))
        return out

    def record_client_receipts(self, seq: ActiveSeq, emitted: list[tuple[int, int]]) -> None:
        seq.total_emitted_client += len(emitted)

    def complete_staged_cancels(self, count: int) -> None:
        # we consumed pending cancels into local slots in run_*; this callback model handled there
        pass

    def abort_work(self, err: str) -> None:
        # simplified: fail all active and pending cancels on engine step error
        for seq in self.active:
            self.complete_request(seq.request, ("err", err, "unavailable"), False)
        self.active.clear()
        for p in self.pending_cancels:
            self.complete_request(p.request, ("err", err, "unavailable"), False)
        self.pending_cancels.clear()

    def run_decode_batch(self) -> None:
        indices = [i for i, s in enumerate(self.active) if s.prefill_done and s.terminal is None]
        if not indices:
            return
        indices = indices[:HM_STEP_MAX_SLOTS]
        indices.sort(key=lambda i: (self.active[i].cohort, i))
        slots: list[tuple[str, Any]] = [("decode", self.active[i]) for i in indices]
        take = min(HM_STEP_MAX_SLOTS - len(slots), len(self.pending_cancels))
        cancel_slice = self.pending_cancels[:take]
        del self.pending_cancels[:take]
        for p in cancel_slice:
            slots.append(("cancel", (p.seq_id, p.pos)))
        status = self.call_engine("decode", slots)
        if status != 0:
            self.broken = True
            for p in cancel_slice:
                self.orphans.append((p.seq_id, p.pos))
                self.complete_request(p.request, ("err", "kernel backend status", "unavailable"), False)
            self.abort_work("kernel backend status")
            return
        for p in cancel_slice:
            self.complete_request(p.request, p.result, parked=False)
        for i in indices:
            seq = self.active[i]
            em = self.step_emitted(seq.seq_id)
            self.apply_track(seq, em, is_decode=True)
            self.record_client_receipts(seq, em)

    # ---------- loop ----------
    def run(self, max_iters: int = 100_000) -> None:
        cursor = 1
        prefer_prefill = False
        for _ in range(max_iters):
            self._ingest_external()
            if self.orphans:
                self.send_orphans()
                if self.broken:
                    return
            self.expire_parked()
            for seq in self.active:
                if seq.terminal is None and seq.request.cancel_requested:
                    seq.terminal = ("err", "Cancelled", "cancel")
            self.drain_terminals()
            if len(self.active) < self.max_batch_seqs and not self.pending_cancels:
                self.admit_pending()
                if self.broken:
                    continue
            if not self.active:
                if self.pending_cancels:
                    self.execute_cancels()
                    continue
                if self.queue:
                    # should have been admitted; avoid spin
                    continue
                nxt = self.next_external_time()
                if nxt is None:
                    self.stopped = True
                    return
                if nxt > self.now:
                    self.now = nxt
                continue
            has_decode = any(s.prefill_done and s.terminal is None for s in self.active)
            has_prefill = any(not s.prefill_done and s.terminal is None for s in self.active)
            if has_decode and has_prefill:
                if self.mixed_batch_enabled and self.stage_prefill:
                    cursor = self.run_mixed_batch(cursor)
                elif prefer_prefill:
                    cursor = self.run_prefill_batch(cursor)
                    prefer_prefill = False
                else:
                    self.run_decode_batch()
                    prefer_prefill = True
            elif has_decode:
                self.run_decode_batch()
            else:
                cursor = self.run_prefill_batch(cursor)
        raise RuntimeError("max_iters exceeded")

    # ---------- analysis ----------
    def _400_violations_for(self, events: list[dict[str, Any]], mode: str) -> list[dict[str, Any]]:
        """Check complete [s, s+10s) windows inside each request's active decode.

        A window is complete only when s >= first token and s+10s <= request
        completion time (which includes final silence after the last token).
        Candidate starts: first token, completion-10s, and just after each token
        timestamp (right-limit test). This is exact for piecewise-constant counts.
        """
        by_rid: dict[int, list[int]] = {}
        for ev in events:
            by_rid.setdefault(ev["rid"], []).append(ev["t"])
        completions = {c["rid"]: c["t"] for c in self.completed}
        out = []
        for rid, times in by_rid.items():
            times.sort()
            if not times:
                continue
            first = times[0]
            end = completions.get(rid, times[-1])
            if end - first < WINDOW:
                continue
            starts = {first, end - WINDOW}
            for t in times:
                if t >= first and t + 1 <= end - WINDOW:
                    starts.add(t + 1)
            for s in sorted(starts):
                e = s + WINDOW
                if s < first or e > end:
                    continue
                cnt = sum(1 for t in times if s <= t < e)
                if cnt < FLOOR:
                    out.append(
                        {
                            "rid": rid,
                            "mode": mode,
                            "start": s,
                            "end": e,
                            "count": cnt,
                            "first_token": first,
                            "completion": end,
                        }
                    )
        return out

    def client_400_violations(self) -> list[dict[str, Any]]:
        return self._400_violations_for(self.token_events_client, "client")

    def engine_400_violations(self) -> list[dict[str, Any]]:
        return self._400_violations_for(self.token_events_engine, "engine")
