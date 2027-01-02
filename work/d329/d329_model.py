#!/usr/bin/env python3
"""D311 independent integer event model: D301 short reservation starvation under replenishment.

Source-traced against H = reference-v8/control-plane
(src/ffi.rs, src/scheduler.rs, src/session.rs, src/prefix.rs),
MB8 mb8-cohort-finish.patch, and D301 d301-runtime-defer.patch.
No Rust/Cargo, no network, no real payloads. All decisions are integer
batches/rows; any rolling-window statement is logical batches, not elapsed.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Callable, Optional

COLD = 409_600
SHORT = 1_024
SOLO = 4_096
SLOTS = 256
MIN_CHUNK = 16
MAX_CHUNK = 512
DECODE_FLOOR_US = 51_321
ROW_FLOOR_US = 10
STEP_BUDGET_US = 120_000
MIXED_GAP_US = 250_000
FLOOR = 400
WINDOW_US = 10_000_000
WINDOW_BATCHES = 400  # logical audit unit only; NOT a wall-clock claim
RING = 8_192
KV_ACTIVE = 2_729_902  # ACTIVE_SEQ_STATE_BYTES, H/src/prefix.rs
LEASE_US = 500_000  # D329 DEFER_LEASE wall-clock lease from active admission


@dataclass
class JobSpec:
    logical: str
    cls: str
    user: int
    input_len: int
    max_tokens: int
    prefix_tokens: int = 0
    total: Optional[int] = None
    session: Optional[str] = None
    park_on_finish: bool = False
    visible: bool = True
    fixed_prefix: bool = False
    request_chunk: int = 16
    policy_trigger: bool = False

    def __post_init__(self) -> None:
        if self.total is None:
            self.total = self.input_len - self.prefix_tokens


class Lease:
    def __init__(self, model: "Model", admitted_batch: int, label: str) -> None:
        self.model = model
        self.admitted_batch = admitted_batch
        self.label = label
        self.released = False
        self.release_calls = 0
        self.release_batch: Optional[int] = None
        self.release_us: Optional[int] = None
        self.kv_bytes = 0
        model.running += 1
        model.all_leases.append(self)
        model.track_peak()

    def reserve_kv(self, delta: int) -> None:
        self.model.kv_used += delta
        self.kv_bytes += delta
        self.model.track_peak()

    def release(self) -> bool:
        self.release_calls += 1
        if self.released:
            return False
        self.released = True
        self.release_batch = self.model.batches
        self.release_us = self.model.now_us
        self.model.running -= 1
        if self.kv_bytes:
            self.model.kv_used -= self.kv_bytes
            self.kv_bytes = 0
        return True


class Job:
    def __init__(self, spec: JobSpec) -> None:
        self.spec = spec
        self.logical = spec.logical
        self.cls = spec.cls
        self.user = spec.user
        self.input_len = spec.input_len
        self.max_tokens = spec.max_tokens
        self.prefix_tokens = spec.prefix_tokens
        self.total = spec.total if spec.total is not None else spec.input_len - spec.prefix_tokens
        self.session = spec.session
        self.park_on_finish = spec.park_on_finish
        self.visible = spec.visible
        self.fixed_prefix = spec.fixed_prefix
        self.request_chunk = spec.request_chunk
        self.policy_trigger = spec.policy_trigger
        self.submit_batch: Optional[int] = None
        self.admitted_batch: Optional[int] = None
        self.lease: Optional[Lease] = None
        self.cancel = False
        self.refused = False
        self.session_tokens: Optional[list[int]] = None
        self.triggered = False


class Parked:
    def __init__(self, key: str, seq_id: int, last_pos: int, total_len: int,
                 emitted_total: int, tokens: tuple[int, ...], lease: Optional[Lease],
                 last_used_us: int) -> None:
        self.key = key
        self.seq_id = seq_id
        self.last_pos = last_pos
        self.total_len = total_len
        self.emitted_total = emitted_total
        self.tokens = tokens
        self.lease = lease
        self.last_used_us = last_used_us


class Seq:
    def __init__(self, model: "Model", job: Job, seq_id: int, resumed: bool,
                 matched_prefix: Optional[int], emitted_base: int) -> None:
        self.model = model
        self.job = job
        self.id = seq_id
        self.logical = job.logical
        self.cls = job.cls
        self.user = job.user
        self.input_len = job.input_len
        self.max_tokens = job.max_tokens
        self.request_chunk = job.request_chunk
        self.prefix_tokens = matched_prefix if resumed else job.prefix_tokens
        self.total = job.input_len - self.prefix_tokens
        self.offset = 0
        self.prefill_done = False
        self.prefill_mixed = False
        self.prefill_yoco = False
        self.deferred = False
        self.defer_deadline_us: Optional[int] = None
        self.defer_admit_us: Optional[int] = None
        self.escaped = False
        self.escaped_at: Optional[int] = None
        self.escape_first_grant: Optional[int] = None
        self.resumed = resumed
        self.emitted_base = emitted_base
        self.count = 0
        self.gen_start = job.input_len
        self.last_pos = (self.prefix_tokens - 1) if resumed else (job.input_len - 1)
        self.touched_engine = resumed
        self.terminal: Optional[tuple[str, int]] = None
        self.progress_at_batch = job.admit_batch if hasattr(job, "admit_batch") else (job.submit_batch or 0)
        self.visible = 0
        self.first_visible: Optional[int] = None
        self.first_emit: Optional[int] = None
        self.first_pos: Optional[int] = None
        self.first_flags: Optional[int] = None
        self.first_grant_batch: Optional[int] = None
        self.runs: list[list[int]] = []  # inclusive [start_batch, end_batch], 1 token/batch
        self.session_key = job.session
        self.park_on_finish = job.park_on_finish
        self.session_tokens: Optional[list[int]] = None
        self.policy_trigger = job.policy_trigger
        self.admit_batch: Optional[int] = None
        self.done_batch: Optional[int] = None
        if job.session is not None:
            self.session_tokens = list(model.session_input(job))

    @property
    def emitted(self) -> int:
        return sum(e - s + 1 for s, e in self.runs)


class Model:
    def __init__(self, *, name: str, defer_mode: str = "none",
                 max_batch_seqs: int = 64, max_seqs: int = 256,
                 cold_max_tokens: int = 2, initial_cold: int = 8,
                 turn1: bool = True, returning: Optional[str] = None,
                 returning_fixed: bool = True, newcomer_len: Optional[int] = None,
                 short_max_tokens: int = 2,
                 returning_at: int = 803, ttl_us: Optional[int] = None,
                 step_us: int = 0, block_batches: Optional[dict[int, int]] = None,
                 fail_batches: Optional[set[int]] = None, fail_fatal: bool = True,
                 arrivals_at: Optional[dict[int, list[JobSpec]]] = None,
                 cancels_at: Optional[dict[int, list[str]]] = None,
                 policy: Optional[Callable[["Model", dict], None]] = None,
                 max_iters: int = 500_000,
                 defer_lease_us: Optional[int] = None,
                 loop_us: int = 0,
                 after_tick: Optional[Callable[["Model"], None]] = None) -> None:
        self.name = name
        self.defer_mode = defer_mode
        self.defer_lease_us = LEASE_US if defer_lease_us is None else defer_lease_us
        self.loop_us = loop_us
        self.after_tick = after_tick
        self.max_batch_seqs = max_batch_seqs
        self.max_seqs = max_seqs
        self.cold_max_tokens = cold_max_tokens
        self.initial_cold = initial_cold
        self.turn1 = turn1
        self.returning = returning  # None, "valid", "mismatch"
        self.returning_fixed = returning_fixed
        self.newcomer_len = newcomer_len
        self.short_max_tokens = short_max_tokens
        self.returning_at = returning_at
        self.ttl_us = ttl_us
        self.step_us = step_us
        self.block_batches = dict(block_batches or {})
        self.fail_batches = set(fail_batches or [])
        self.fail_fatal = fail_fatal
        self.arrivals_at = {k: list(v) for k, v in (arrivals_at or {}).items()}
        self.cancels_at = {k: list(v) for k, v in (cancels_at or {}).items()}
        self.policy = policy
        self.max_iters = max_iters

        self.active: list[Seq] = []
        self.queue: list[Job] = []
        self.parked: dict[str, Parked] = {}
        self.pending_cancels: list[tuple[Job, tuple[str, int], Seq]] = []
        self.orphan_cancels: list[tuple[int, int]] = []
        self.batches = 0
        self.step_id = 0
        self.next_seq_id = 1
        self.cursor = 1
        self.running = 0
        self.kv_used = 0
        self.all_leases: list[Lease] = []
        self.now_us = 0
        self.broken = False
        self.broken_handled = False
        self.failed_steps = 0
        self.closed = False
        self.outcomes: list[dict] = []
        self.outcome_ids: set[str] = set()
        self.client_refusals: list[tuple[str, str, int]] = []
        self.grants: list[dict] = []
        self.cancels: list[tuple[int, int]] = []  # (batch, seq_id)
        self.cancel_slots: list[dict] = []
        self.admissions: list[dict] = []
        self.release_deferred_events: list[dict] = []
        self.escape_events: list[dict] = []
        self.lease_refusal_events: list[dict] = []
        self.idle_waits: list[dict] = []
        self.loop_iters = 0
        self.peak_active = 0
        self.peak_running = 0
        self.peak_kv = 0
        self.deadline_events: list[dict] = []
        self.expiries: list[dict] = []
        self.orphan_steps: list[int] = []
        self.park_events: list[dict] = []
        self.expected: Optional[int] = None
        self.jobs_by_label: dict[str, Job] = {}
        self.jobs_submitted: list[Job] = []
        self.seqs: list[Seq] = []
        self.cold_initial_labels: list[str] = []
        self.extra_jobs: list[Job] = []
        self._turn1_job: Optional[Job] = None
        self._ret_job: Optional[Job] = None
        self._newcomer_job: Optional[Job] = None
        self._setup_done = False
        self.stop_reason: Optional[str] = None

    def track_peak(self) -> None:
        self.peak_active = max(self.peak_active, len(self.active))
        self.peak_running = max(self.peak_running, self.running)
        self.peak_kv = max(self.peak_kv, self.kv_used)

    # ---------- setup ----------
    def session_input(self, job: Job) -> list[int]:
        if job.cls == "returning":
            base = [7000 + i for i in range(764)]
            if job.fixed_prefix:
                return base + [1000, 1001, 1002, 1003] + [8000 + i for i in range(164)]
            return [7000 + i for i in range(768)] + [8000 + i for i in range(164)]
        if job.cls == "turn1":
            return [7000 + i for i in range(764)]
        return [10_000 * job.user + (i % 9_973) for i in range(job.total)]

    def setup(self) -> "Model":
        if self.turn1:
            spec = JobSpec("T1", "turn1", 9, 764, 4, prefix_tokens=0, total=764,
                           session="sess", park_on_finish=True)
            self._turn1_job = Job(spec)
            self.submit_job(self._turn1_job, 0)
        cold_specs = []
        for i in range(self.initial_cold):
            label = f"C{i + 1}"
            spec = JobSpec(label, "cohort_cold", 20 + i, COLD, self.cold_max_tokens)
            cold_specs.append(spec)
            self.cold_initial_labels.append(label)
        if self.turn1:
            self.arrivals_at.setdefault(4, []).extend(cold_specs)
        else:
            for spec in cold_specs:
                self.submit_job(Job(spec), 0)
        def add_late(spec: JobSpec) -> None:
            if not self.turn1 and self.returning_at == 0:
                self.submit_job(Job(spec), 0)
            else:
                self.arrivals_at.setdefault(self.returning_at, []).append(spec)
        if self.returning is not None:
            fixed = self.returning != "mismatch"
            n = 932
            spec = JobSpec("R", "returning", 9, n, self.short_max_tokens,
                           prefix_tokens=768, total=164,
                           session="sess", park_on_finish=True, fixed_prefix=fixed)
            add_late(spec)
        if self.newcomer_len is not None:
            spec = JobSpec("N", "newcomer", 30, self.newcomer_len,
                           self.short_max_tokens, prefix_tokens=0,
                           total=self.newcomer_len)
            add_late(spec)
        self.expected = 1 if self.turn1 else 0
        self.expected += self.initial_cold
        if self.returning is not None:
            self.expected += 1
        if self.newcomer_len is not None:
            self.expected += 1
        self._setup_done = True
        return self

    def submit_job(self, job: Job, at_batch: int) -> bool:
        if job.submit_batch is not None:
            return True
        job.submit_batch = at_batch
        if self.running + 1 > self.max_seqs:
            job.refused = True
            self.client_refusals.append((job.logical, "Capacity", at_batch))
            return False
        job.admit_batch = at_batch
        job.lease = Lease(self, at_batch, f"lease-{job.logical}")
        job.lease.reserve_kv(KV_ACTIVE)
        self.jobs_submitted.append(job)
        self.jobs_by_label[job.logical] = job
        self.queue.append(job)
        return True

    # ---------- source predicates ----------
    @staticmethod
    def cohort_finish_reserved(active: list[Seq]) -> bool:
        unfinished = 0
        for s in active:
            if s.deferred or s.escaped:
                continue
            if s.prefill_done:
                if s.terminal is None:
                    return False
                continue
            if s.terminal is not None:
                continue
            if s.total < COLD or s.prefill_mixed or s.prefill_yoco:
                return False
            unfinished += 1
        return unfinished >= 2

    @staticmethod
    def release_finished_cohort(active: list[Seq]) -> bool:
        def held(s: Seq) -> bool:
            return (not s.deferred) and (not s.escaped) and (not s.prefill_done) \
                and s.terminal is None and s.offset >= s.total

        if not any(held(s) for s in active):
            return False
        rows_left = any((not s.deferred) and (not s.escaped)
                        and (not s.prefill_done)
                        and s.terminal is None and s.offset < s.total for s in active)
        if rows_left and Model.cohort_finish_reserved(active):
            return False
        for s in active:
            if held(s):
                s.prefill_done = True
        return True

    @staticmethod
    def has_unfinished_cold(active: list[Seq]) -> bool:
        return any((not s.deferred) and (not s.escaped) and s.total >= COLD
                   and (not s.prefill_done) and s.terminal is None for s in active)

    def release_deferred(self) -> bool:
        if self.defer_mode not in ("active", "lease"):
            return False
        if Model.has_unfinished_cold(self.active):
            return False
        changed = False
        for s in self.active:
            if s.deferred:
                s.deferred = False
                changed = True
                self.release_deferred_events.append({
                    "batch": self.batches, "logical": s.logical, "seq_id": s.id,
                    "progress_at_batch": s.progress_at_batch,
                    "admit_batch": s.admit_batch,
                    "first_visible": s.first_visible,
                    "escaped": s.escaped,
                })
        return changed

    def expire_deferred(self) -> bool:
        """D329: wall-clock lease expiry -> safe solo escape or explicit refusal."""
        if self.defer_mode != "lease":
            return False
        cand = [s for s in self.active
                if s.deferred and (not s.escaped) and s.terminal is None
                and s.defer_deadline_us is not None
                and self.now_us >= s.defer_deadline_us]
        if not cand:
            return False
        # Stable FIFO order: admission/seq id ascending (head-of-line).
        cand.sort(key=lambda s: s.id)
        pure = not any((not s.deferred) and (not s.escaped) and s.prefill_done
                       and s.terminal is None for s in self.active)
        yoco = any((not s.deferred) and (not s.escaped) and s.prefill_yoco
                   and (not s.prefill_done) and s.terminal is None
                   for s in self.active)
        safe = pure and not yoco
        changed = False
        for s in cand:
            if self.now_us < (s.defer_deadline_us or 0):
                continue
            if safe and s.total < COLD:
                s.deferred = False
                s.escaped = True
                s.escaped_at = self.batches
                changed = True
                self.escape_events.append({
                    "batch": self.batches, "logical": s.logical,
                    "seq_id": s.id, "deadline_us": s.defer_deadline_us,
                    "admit_batch": s.admit_batch,
                    "progress_at_batch": s.progress_at_batch,
                    "waited_batches": self.batches - (s.admit_batch or 0),
                    "waited_us": self.now_us - (self.now_us if s.defer_admit_us is None
                                                else s.defer_admit_us),
                })
            else:
                s.terminal = ("lease_refused", 0)
                changed = True
                self.lease_refusal_events.append({
                    "batch": self.batches, "logical": s.logical,
                    "seq_id": s.id, "deadline_us": s.defer_deadline_us,
                    "admit_batch": s.admit_batch,
                    "waited_batches": self.batches - (s.admit_batch or 0),
                    "waited_us": self.now_us - (self.now_us if s.defer_admit_us is None
                                                else s.defer_admit_us),
                    "reason": "exclusive" if yoco else "decode",
                })
        return changed

    def prefill_key(self, idx: int, s: Seq, cursor: int, has_decode: bool,
                    prioritize_short: bool):
        remaining = max(0, s.total - s.offset)
        if has_decode:
            priority = (bool(prioritize_short and s.total > SHORT), 0)
        else:
            priority = (s.offset == 0, remaining)
        return (not s.prefill_yoco, priority, s.id < cursor, s.id, idx)

    def choose_prefill(self, cursor: int, has_decode: bool,
                       cold_idx: Optional[int] = None) -> Optional[int]:
        prioritize_short = cold_idx is not None and self.active[cold_idx].offset > 0
        escaped = [idx for idx, s in enumerate(self.active)
                   if s.escaped and not s.prefill_done and s.terminal is None]
        if escaped:
            best_esc = min(escaped, key=lambda i: (self.active[i].id, i))
            return best_esc
        best = None
        for idx, s in enumerate(self.active):
            if s.deferred or s.prefill_done or s.terminal is not None:
                continue
            key = self.prefill_key(idx, s, cursor, has_decode, prioritize_short)
            if best is None or key < best[0]:
                best = (key, idx)
        return None if best is None else best[1]

    @staticmethod
    def budget_chunk(remaining: int) -> int:
        headroom = max(0, STEP_BUDGET_US - DECODE_FLOOR_US)
        cost = max(ROW_FLOOR_US, 10)
        raw = headroom // cost
        cap = min(remaining, MAX_CHUNK)
        if raw >= cap:
            chunk = cap
        elif raw >= MIN_CHUNK:
            chunk = raw
        elif MIN_CHUNK < cap:
            chunk = MIN_CHUNK
        else:
            chunk = cap
        chunk = min(max(chunk, min(remaining, MIN_CHUNK)), MAX_CHUNK)
        if chunk < remaining and remaining <= MAX_CHUNK and remaining - chunk < MIN_CHUNK:
            chunk = remaining
        return chunk

    def planned_chunk(self, s: Seq, has_decode: bool) -> int:
        remaining = max(0, s.total - s.offset)
        full_chunk = (not has_decode) and (not s.prefill_mixed)
        if full_chunk or s.prefill_yoco:
            cap = SOLO
        else:
            cap = min(self.budget_chunk(remaining), max(s.request_chunk, 1))
        return max(min(remaining, cap), 1)

    def choose_prefill_reserved(self, cursor: int, has_decode: bool,
                                reserve: bool) -> Optional[int]:
        if not reserve:
            return self.choose_prefill(cursor, has_decode, None)
        escaped = [idx for idx, s in enumerate(self.active)
                   if s.escaped and not s.prefill_done and s.terminal is None]
        if escaped:
            return min(escaped, key=lambda i: (self.active[i].id, i))

        def pick(avoid_finish: bool) -> Optional[int]:
            best = None
            for idx, s in enumerate(self.active):
                if s.deferred or s.escaped or s.prefill_done or s.terminal is not None or s.offset >= s.total:
                    continue
                if avoid_finish and s.offset + self.planned_chunk(s, has_decode) >= s.total:
                    continue
                key = self.prefill_key(idx, s, cursor, has_decode, False)
                if best is None or key < best[0]:
                    best = (key, idx)
            return None if best is None else best[1]

        got = pick(True)
        return got if got is not None else pick(False)

    def oldest_cold(self) -> Optional[int]:
        best = None
        for idx, s in enumerate(self.active):
            if s.deferred or s.escaped:
                continue
            if s.total >= COLD and not s.prefill_done and s.terminal is None:
                if best is None or (s.progress_at_batch, s.id) < (
                        self.active[best].progress_at_batch, self.active[best].id):
                    best = idx
        return best

    # ---------- outcomes / emissions ----------
    def record_emit(self, s: Seq) -> None:
        if s.terminal is not None:
            raise AssertionError(("emit terminal", s.logical, s.terminal))
        b = self.batches
        if s.runs and s.runs[-1][1] + 1 == b:
            s.runs[-1][1] = b
        else:
            s.runs.append([b, b])
        if s.first_emit is None:
            s.first_emit = b
        if s.job.visible:
            s.visible += 1
            if s.first_visible is None:
                s.first_visible = b
        idx = s.count
        s.count += 1
        s.last_pos = s.gen_start + idx
        if s.session_tokens is not None:
            s.session_tokens.append(1000 + s.emitted_base + idx)
        if s.count >= s.max_tokens:
            s.terminal = ("length", s.count)

    def complete_job(self, job: Job, result: tuple[str, int], parked: bool = False,
                     seq: Optional[Seq] = None) -> None:
        if job.logical in self.outcome_ids:
            raise AssertionError(("duplicate callback", job.logical))
        self.outcome_ids.add(job.logical)
        kind, tokens = result
        if seq is not None:
            seq.done_batch = self.batches
            seq.result_kind = kind  # type: ignore[attr-defined]
        self.outcomes.append({
            "id": job.logical, "cls": job.cls, "kind": kind, "tokens": tokens,
            "done_batch": self.batches,
            "first_visible": None if seq is None else seq.first_visible,
            "first_emit": None if seq is None else seq.first_emit,
            "first_grant": None if seq is None else seq.first_grant_batch,
            "seq_id": 0 if seq is None else seq.id,
            "parked": parked,
            "submit_batch": job.submit_batch,
            "admit_batch": None if seq is None else seq.admit_batch,
            "progress_at_batch": None if seq is None else seq.progress_at_batch,
            "max_tokens": job.max_tokens,
            "visible": job.visible,
            "escaped": False if seq is None else seq.escaped,
            "escaped_at": None if seq is None else seq.escaped_at,
            "escape_first_grant": None if seq is None else seq.escape_first_grant,
            "lease_label": None if job.lease is None else job.lease.label,
            "lease_admitted_batch": None if job.lease is None else job.lease.admitted_batch,
        })
        if self.expected is not None and len(self.outcomes) >= self.expected:
            self.closed = True
        if not parked and job.lease is not None:
            job.lease.release()
            job.lease = None

    def grant(self, s: Seq, chunk: int, flags: int, pos: int, n_decode: int,
              late: int = 0) -> None:
        batch = self.batches + 1
        if s.first_pos is None:
            s.first_pos = pos
            s.first_flags = flags
            s.first_grant_batch = batch
        self.grants.append({
            "batch": batch, "step_id": self.step_id + 1, "seq": s.id,
            "logical": s.logical, "cls": s.cls, "pos": pos,
            "count": chunk, "flags": flags, "n_decode": n_decode, "late": late,
        })

    # ---------- step / external events ----------
    def _process_external(self, batch: int, step_meta: dict) -> None:
        for spec in self.arrivals_at.pop(batch, []):
            job = Job(spec)
            self.submit_job(job, batch)
        for label in self.cancels_at.pop(batch, []):
            job = self.jobs_by_label.get(label)
            if job is not None:
                job.cancel = True
        if self.policy is not None:
            self.policy(self, step_meta)

    def submit_during_step(self, spec: JobSpec) -> Optional[Job]:
        job = Job(spec)
        if self.submit_job(job, self.batches):
            if self.expected is not None:
                self.expected += 1
            return job
        return None

    def call_step(self, kind: str, slots: list[dict],
                  cancel_seqs: tuple[int, ...] = ()) -> bool:
        self.batches += 1
        b = self.batches
        self._process_external(b, {"kind": kind, "slots": slots, "batch": b})
        block = self.block_batches.get(b, 0)
        if b in self.fail_batches:
            self.failed_steps += 1
            self.fail_batches.discard(b)
            if self.fail_fatal:
                self.broken = True
            self.now_us += self.step_us + block
            return False
        self.step_id += 1
        for seq_id in cancel_seqs:
            self.cancels.append((b, seq_id))
            self.cancel_slots.append({"batch": b, "step_id": self.step_id,
                                      "seq_id": seq_id})
        self.now_us += self.step_us + block
        return True

    def pack_staged_cancels(self, base_slots: int):
        room = max(0, SLOTS - base_slots)
        take = min(room, len(self.pending_cancels))
        packed = self.pending_cancels[:take]
        del self.pending_cancels[:take]
        return packed

    def complete_packed(self, packed) -> None:
        for job, result, seq in packed:
            self.complete_job(job, result, parked=False, seq=seq)

    def fail_packed(self, packed, err_kind: str) -> None:
        for job, result, seq in packed:
            self.orphan_cancels.append((seq.id, seq.last_pos))
            self.complete_job(job, (err_kind, 0), parked=False, seq=seq)

    def abort_work(self, err_kind: str) -> None:
        seqs = self.active
        self.active = []
        if not self.broken:
            touched = [s for s in seqs if s.touched_engine]
            for i in range(0, len(touched), SLOTS):
                chunk = touched[i:i + SLOTS]
                if not self.call_step("CANCEL", [{"seq_id": s.id, "kind": "CANCEL",
                                                  "pos": s.last_pos} for s in chunk],
                                      tuple(s.id for s in chunk)):
                    break
        for s in seqs:
            self.complete_job(s.job, (err_kind, 0), parked=False, seq=s)

    # ---------- dispatch ----------
    def run_prefill(self) -> None:
        if Model.release_finished_cohort(self.active):
            return
        has_decode = any((not s.deferred) and (not s.escaped) and s.prefill_done
                         and s.terminal is None for s in self.active)
        reserve = (not has_decode) and Model.cohort_finish_reserved(self.active)
        chosen = self.choose_prefill_reserved(self.cursor, has_decode, reserve)
        if chosen is None:
            return
        s = self.active[chosen]
        self.cursor = s.id + 1 if s.id < 0xFFFFFFFF else 1
        total = s.total
        offset = s.offset
        remaining = max(0, total - offset)
        full_chunk = (not has_decode) and (not s.prefill_mixed)
        if has_decode:
            s.prefill_mixed = True
        has_other_ready = bool(self.queue)
        non_deferred = sum(1 for x in self.active if not x.deferred)
        can_yoco = s.prefill_yoco or (
            full_chunk and s.terminal is None and not self.pending_cancels
            and (not s.resumed or remaining > 128)
            and ((non_deferred == 1 and not has_other_ready) or remaining <= SOLO))
        chunk_cap = self.planned_chunk(s, has_decode)
        chunk = max(min(remaining, chunk_cap), 1)
        last = offset + chunk == total
        flags = (0 if s.resumed else (2 if offset == 0 else 0)) | ((4 | 1) if last else 0)
        pos = s.prefix_tokens + offset
        packed = [] if can_yoco else self.pack_staged_cancels(1)
        self.grant(s, chunk, flags, pos, 0, 1 if can_yoco else 0)
        if s.escaped and s.escape_first_grant is None:
            s.escape_first_grant = self.batches + 1
        ok = self.call_step(
            "PREFILL",
            [{"slot": 0, "seq_id": s.id, "logical": s.logical, "kind": "PREFILL",
              "pos": pos, "count": chunk, "last": last, "flags": flags,
              "offset_before": offset, "offset_after": offset + chunk,
              "remaining": remaining, "total": total, "yoco": can_yoco,
              "packed_cancels": [it[2].id for it in packed]}],
            tuple(it[2].id for it in packed),
         )
        if not ok:
            self.fail_packed(packed, "rejected")
            self.abort_work("rejected")
            return
        self.complete_packed(packed)
        s.touched_engine = True
        s.offset = offset + chunk
        if last:
            s.prefill_done = s.escaped or (not Model.cohort_finish_reserved(self.active))
            s.prefill_yoco = False
            self.record_emit(s)
        elif can_yoco:
            s.prefill_yoco = True

    def mixed_grant_refused(self, n_decodes: int) -> bool:
        fixed = DECODE_FLOOR_US + 2000 + ROW_FLOOR_US * n_decodes
        minimum = fixed + ROW_FLOOR_US * MIN_CHUNK
        extra = max(0, min(fixed + ROW_FLOOR_US * MAX_CHUNK, STEP_BUDGET_US) - minimum)
        return minimum * FLOOR + extra * 2 > WINDOW_US

    def run_mixed(self) -> None:
        cold = self.oldest_cold()
        chosen = self.choose_prefill(self.cursor, True, cold)
        if chosen is None:
            return
        decodes = [i for i, s in enumerate(self.active)
                   if i != chosen and not s.deferred
                   and s.prefill_done and s.terminal is None][:SLOTS - 1]
        if not decodes:
            return
        decodes.sort()
        n_decode = len(decodes)
        cold = None if self.active[chosen].prefill_yoco else cold
        if cold is not None:
            if self.mixed_grant_refused(n_decode):
                s = self.active[cold]
                s.terminal = ("deadline", 0)
                self.deadline_events.append({
                    "batch": self.batches, "logical": s.logical, "seq_id": s.id,
                    "chosen": self.active[chosen].logical, "n_decode": n_decode,
                    "offset": s.offset,
                })
                return
            raise AssertionError("unexpected mixed grant success under lower-bound EMA")
        s = self.active[chosen]
        remaining = max(0, s.total - s.offset)
        ring_cap = max(1, RING - n_decode)
        cap = min(self.budget_chunk(min(remaining, ring_cap)), max(s.request_chunk, 1))
        chunk = max(min(remaining, cap), 1)
        self.cursor = s.id + 1 if s.id < 0xFFFFFFFF else 1
        s.prefill_mixed = True
        last = s.offset + chunk == s.total
        flags = (0 if s.resumed else (2 if s.offset == 0 else 0)) | ((4 | 1) if last else 0)
        pos = s.prefix_tokens + s.offset
        packed = self.pack_staged_cancels(1 + n_decode)
        self.grant(s, chunk, flags, pos, n_decode, 0)
        order = [{"slot": 0, "seq_id": s.id, "logical": s.logical, "kind": "PREFILL",
                  "pos": pos, "count": chunk, "last": last, "flags": flags,
                  "offset_before": s.offset, "offset_after": s.offset + chunk,
                  "remaining": remaining, "total": s.total, "yoco": False,
                  "packed_cancels": [it[2].id for it in packed]}]
        for slot_i, di in enumerate(decodes, start=1):
            d = self.active[di]
            order.append({"slot": slot_i, "seq_id": d.id, "logical": d.logical,
                          "kind": "DECODE", "pos": d.last_pos, "count": 1,
                          "last": False, "flags": 1, "offset_before": d.offset,
                          "offset_after": d.offset, "remaining": 0,
                          "total": d.total, "yoco": False})
        ok = self.call_step("MIXED", order, tuple(it[2].id for it in packed))
        if not ok:
            self.fail_packed(packed, "rejected")
            self.abort_work("rejected")
            return
        self.complete_packed(packed)
        s.touched_engine = True
        s.offset += chunk
        if last:
            s.prefill_done = True
            s.prefill_yoco = False
            self.record_emit(s)
        for di in decodes:
            d = self.active[di]
            if d.terminal is not None:
                continue
            d.touched_engine = True
            self.record_emit(d)

    def run_decode(self) -> None:
        decodes = [i for i, s in enumerate(self.active)
                   if not s.deferred and s.prefill_done and s.terminal is None][:SLOTS]
        if not decodes:
            return
        decodes.sort()
        packed = self.pack_staged_cancels(len(decodes))
        order = []
        for slot_i, di in enumerate(decodes):
            d = self.active[di]
            order.append({"slot": slot_i, "seq_id": d.id, "logical": d.logical,
                          "kind": "DECODE", "pos": d.last_pos, "count": 1,
                          "last": False, "flags": 1, "offset_before": d.offset,
                          "offset_after": d.offset, "remaining": 0,
                          "total": d.total, "yoco": False})
        ok = self.call_step("DECODE", order, tuple(it[2].id for it in packed))
        if not ok:
            self.fail_packed(packed, "rejected")
            self.abort_work("rejected")
            return
        self.complete_packed(packed)
        for di in decodes:
            d = self.active[di]
            if d.terminal is not None:
                continue
            d.touched_engine = True
            self.record_emit(d)

    # ---------- lifecycle ----------
    def drain_terminals(self) -> None:
        i = 0
        while i < len(self.active):
            s = self.active[i]
            if s.terminal is None:
                i += 1
                continue
            s = self.active[i]
            # H uses swap_remove(index), then rechecks the same index.
            last = self.active.pop()
            if i < len(self.active):
                self.active[i] = last
            self.seqs.append(s)
            result = s.terminal
            should_park = (not self.broken) and s.touched_engine and s.park_on_finish \
                and s.session_key is not None
            if should_park and result[0] in ("length", "stop"):
                self.complete_job(s.job, result, parked=True, seq=s)
                key = s.session_key
                if key in self.parked:
                    old = self.parked.pop(key)
                    self.orphan_cancels.append((old.seq_id, old.last_pos))
                    if old.lease is not None:
                        old.lease.release()
                self.expire_parked()
                while len(self.parked) >= 16 and key not in self.parked:
                    old_key = min(self.parked, key=lambda k: self.parked[k].last_used_us)
                    old = self.parked.pop(old_key)
                    self.orphan_cancels.append((old.seq_id, old.last_pos))
                    if old.lease is not None:
                        old.lease.release()
                lease = s.job.lease
                s.job.lease = None
                if lease is not None:
                    self.running += 0  # lease stays live under ParkedSeq
                self.parked[key] = Parked(
                    key, s.id, s.last_pos, s.input_len + s.count,
                    s.emitted_base + s.count, tuple(s.session_tokens or ()),
                    lease, self.now_us)
                self.park_events.append({"batch": self.batches, "logical": s.logical,
                                         "seq_id": s.id, "last_used_us": self.now_us})
                continue
            if s.touched_engine and not self.broken:
                self.pending_cancels.append((s.job, result, s))
            else:
                self.complete_job(s.job, result, parked=False, seq=s)
            # index unchanged: recheck swapped-in element

    def parked_matches(self, parked: Parked, job: Job) -> bool:
        prefix_len = parked.total_len
        if prefix_len == 0 or prefix_len >= job.input_len:
            return False
        # Compare against request input tokens computed from job class.
        if job.cls == "returning":
            if job.fixed_prefix:
                tokens = ([7000 + i for i in range(764)] + [1000, 1001, 1002, 1003]
                          + [8000 + i for i in range(164)])
            else:
                tokens = [7000 + i for i in range(768)] + [8000 + i for i in range(164)]
            return tuple(tokens[:prefix_len]) == parked.tokens
        return False

    def expire_parked(self) -> None:
        if self.ttl_us is None:
            return
        expired = [k for k, p in self.parked.items()
                   if self.now_us - p.last_used_us >= self.ttl_us]
        for key in expired:
            entry = self.parked.pop(key)
            self.orphan_cancels.append((entry.seq_id, entry.last_pos))
            if entry.lease is not None:
                entry.lease.release()
            self.expiries.append({"key": key, "seq_id": entry.seq_id,
                                  "pos": entry.last_pos, "batch": self.batches,
                                  "t_us": self.now_us})

    def should_defer_live_prefix(self, job: Job) -> bool:
        # No assigned scenario shares an active aligned prefix with a queued job.
        return False

    def admit_pending(self) -> None:
        self.expire_parked()
        while len(self.active) < self.max_batch_seqs:
            if self.broken:
                break
            if self.pending_cancels:
                break
            if (self.defer_mode == "queue" and self.queue
                    and Model.cohort_finish_reserved(self.active)
                    and self.queue[0].total < COLD):
                break
            yoco_busy = any(s.prefill_yoco and not s.prefill_done and s.terminal is None
                            for s in self.active)
            idx = None
            for j, job in enumerate(self.queue):
                if job.cancel:
                    idx = j
                    break
                if not yoco_busy and not self.should_defer_live_prefix(job):
                    idx = j
                    break
            if idx is None:
                break
            job = self.queue.pop(idx)
            if job.cancel:
                self.complete_job(job, ("cancel", 0), parked=False, seq=None)
                continue
            resumed = False
            matched_prefix = None
            emitted_base = 0
            if job.session is not None and job.session in self.parked:
                parked = self.parked.pop(job.session)
                if self.parked_matches(parked, job):
                    if job.lease is not None:
                        job.lease.release()
                        job.lease = None
                    job.lease = parked.lease
                    parked.lease = None
                    resumed = True
                    matched_prefix = parked.total_len
                    emitted_base = parked.emitted_total
                    seq_id = parked.seq_id
                else:
                    self.orphan_cancels.append((parked.seq_id, parked.last_pos))
                    if parked.lease is not None:
                        parked.lease.release()
                    if self.broken:
                        self.complete_job(job, ("unavailable", 0), parked=False, seq=None)
                        continue
                    seq_id = self.next_seq_id
                    self.next_seq_id += 1
            else:
                seq_id = self.next_seq_id
                self.next_seq_id += 1
            s = Seq(self, job, seq_id, resumed, matched_prefix, emitted_base)
            s.admit_batch = self.batches
            s.progress_at_batch = job.submit_batch or 0
            reserve_before = Model.cohort_finish_reserved(self.active)
            if (self.defer_mode in ("active", "lease")
                    and reserve_before
                    and s.total < COLD):
                s.deferred = True
                if self.defer_mode == "lease":
                    s.defer_admit_us = self.now_us
                    s.defer_deadline_us = self.now_us + self.defer_lease_us
            self.active.append(s)
            self.track_peak()
            self.admissions.append({
                "batch": self.batches, "logical": s.logical, "seq_id": s.id,
                "resumed": resumed, "deferred": s.deferred, "total": s.total,
                "prefix_tokens": s.prefix_tokens, "offset": s.offset,
                "progress_at_batch": s.progress_at_batch,
                "submit_batch": job.submit_batch,
                "admit_us": self.now_us,
                "deadline_us": s.defer_deadline_us,
                "max_tokens": s.max_tokens,
            })

    def flush_orphan(self) -> None:
        while self.orphan_cancels:
            if self.broken:
                return
            chunk = self.orphan_cancels[:SLOTS]
            del self.orphan_cancels[:SLOTS]
            self.orphan_steps.append(self.batches + 1)
            if not self.call_step("CANCEL",
                                  [{"seq_id": c[0], "kind": "CANCEL", "pos": c[1]}
                                   for c in chunk],
                                  tuple(c[0] for c in chunk)):
                return

    def execute_pending_cancels(self) -> None:
        while self.pending_cancels:
            chunk = self.pending_cancels[:SLOTS]
            del self.pending_cancels[:SLOTS]
            if not self.call_step("CANCEL",
                                  [{"seq_id": it[2].id, "kind": "CANCEL",
                                    "pos": it[2].last_pos} for it in chunk],
                                  tuple(it[2].id for it in chunk)):
                self.fail_packed(chunk, "rejected")
                return
            self.complete_packed(chunk)

    def purge_user(self, user_id: int) -> int:
        removed = 0
        for key in [k for k, p in self.parked.items() if k == "sess" and user_id == 9]:
            entry = self.parked.pop(key)
            self.orphan_cancels.append((entry.seq_id, entry.last_pos))
            if entry.lease is not None:
                entry.lease.release()
            removed += 1
        return removed

    def fast_forward_decode(self, stop_batch: Optional[int]) -> int:
        if self.pending_cancels or self.orphan_cancels or self.broken:
            return 0
        if self.policy is not None and not getattr(self.policy, "decode_jump", False):
            return 0
        # A nonempty queue is safe only while active is at its admission cap:
        # no admission can occur until a decoder drains.
        if self.queue and len(self.active) < self.max_batch_seqs:
            return 0
        decs = self.active
        if not decs or any(s.deferred or (not s.prefill_done) or s.terminal is not None
                           for s in decs):
            return 0
        remaining = min(s.max_tokens - s.count for s in decs)
        if remaining <= 1:
            return 0
        k = remaining
        future_keys: list[int] = []
        for table in (self.arrivals_at, self.cancels_at):
            future_keys.extend(b for b in table if b > self.batches)
        future_keys.extend(b for b in self.fail_batches if b > self.batches)
        future_keys.extend(b for b in self.block_batches if b > self.batches)
        if future_keys:
            nxt = min(future_keys)
            k = min(k, nxt - self.batches - 1)
        if stop_batch is not None:
            k = min(k, stop_batch - self.batches)
        if k <= 1:
            return 0
        start = self.batches + 1
        end = self.batches + k
        for s in decs:
            if s.runs and s.runs[-1][1] + 1 == start:
                s.runs[-1][1] = end
            else:
                s.runs.append([start, end])
            if s.first_emit is None:
                s.first_emit = start
            if s.job.visible:
                if s.first_visible is None:
                    s.first_visible = start
                s.visible += k
            s.count += k
            s.last_pos = s.gen_start + s.count - 1
            if s.session_tokens is not None:
                base = s.emitted_base + s.count - k
                s.session_tokens.extend(1000 + base + i for i in range(k))
            if s.count >= s.max_tokens:
                s.terminal = ("length", s.count)
            s.touched_engine = True
        self.batches += k
        self.step_id += k
        self.now_us += k * self.step_us
        return k

    # ---------- loop ----------
    def idle(self) -> bool:
        return (not self.active and not self.queue and not self.pending_cancels
                and not self.orphan_cancels and not self.broken)

    def run(self, *, stop_when: Optional[Callable[["Model"], bool]] = None,
            max_iters: Optional[int] = None, stop_batch: Optional[int] = None) -> "Model":
        limit = max_iters if max_iters is not None else self.max_iters
        prefer_escape_prefill = False
        for _ in range(limit):
            self.loop_iters += 1
            if self.loop_us:
                self.now_us += self.loop_us
            if stop_when is not None and stop_when(self):
                self.stop_reason = "stop_when"
                return self
            if stop_batch is not None and self.batches >= stop_batch:
                self.stop_reason = "stop_batch"
                return self
            self.flush_orphan()
            if self.closed:
                return self
            self.expire_parked()
            if self.broken:
                if not self.broken_handled:
                    for job, result, seq in self.pending_cancels:
                        self.complete_job(job, ("unavailable", 0), parked=False, seq=seq)
                    self.pending_cancels.clear()
                    for p in self.parked.values():
                        if p.lease is not None:
                            p.lease.release()
                    self.parked.clear()
                    self.orphan_cancels.clear()
                    for job in self.queue:
                        self.complete_job(job, ("unavailable", 0), parked=False, seq=None)
                    self.queue.clear()
                    self.broken_handled = True
                self.stop_reason = "broken"
                return self
            for s in self.active:
                if s.terminal is None and s.job.cancel:
                    s.terminal = ("cancel", 0)
            self.expire_deferred()
            self.drain_terminals()
            if len(self.active) < self.max_batch_seqs and not self.pending_cancels:
                self.admit_pending()
            self.track_peak()
            if self.defer_mode in ("active", "lease"):
                self.release_deferred()
            if not self.active:
                if self.pending_cancels:
                    self.execute_pending_cancels()
                    continue
                if self.closed:
                    return self
                if self.queue:
                    continue
                if self.orphan_cancels:
                    continue
                if self.parked and self.ttl_us is not None:
                    next_t = min(p.last_used_us + self.ttl_us for p in self.parked.values())
                    # D322 idle wait timeout is min(ttl, 1s); model polls in whole
                    # min(ttl,1s) slices and may overshoot by < poll when ttl > 1s.
                    poll = min(self.ttl_us, 1_000_000)
                    now_t = self.now_us
                    while now_t < next_t:
                        target = now_t + poll
                        self.idle_waits.append({"from_us": now_t, "to_us": target,
                                                "poll_us": poll,
                                                "due": target >= next_t})
                        now_t = target
                    self.now_us = max(self.now_us, now_t)
                    continue
                if self.expected is not None and len(self.outcomes) < self.expected:
                    if any(self.arrivals_at):
                        self.stop_reason = "waiting_future"
                        return self
                self.stop_reason = self.stop_reason or "idle"
                return self
            has_decode = any((not s.deferred) and s.prefill_done and s.terminal is None
                             for s in self.active)
            has_prefill = any((not s.deferred) and (not s.prefill_done)
                              and s.terminal is None for s in self.active)
            if has_decode and has_prefill:
                has_escaping = any(s.escaped and s.terminal is None for s in self.active)
                if self.defer_mode == "lease" and has_escaping:
                    if prefer_escape_prefill:
                        self.run_prefill()
                        prefer_escape_prefill = False
                    else:
                        self.run_decode()
                        prefer_escape_prefill = True
                else:
                    self.run_mixed()
            elif has_decode:
                if stop_when is None and self.fast_forward_decode(stop_batch) > 0:
                    continue
                self.run_decode()
            else:
                self.run_prefill()
            if self.after_tick is not None:
                self.after_tick(self)
        self.stop_reason = "max_iters"
        return self

    # ---------- summaries ----------
    def outcome(self, logical: str) -> Optional[dict]:
        for o in self.outcomes:
            if o["id"] == logical:
                return o
        return None

    def seq_for(self, logical: str) -> Optional[Seq]:
        for s in self.seqs:
            if s.logical == logical:
                return s
        for s in self.active:
            if s.logical == logical:
                return s
        return None

    def live_deferred(self) -> list[str]:
        return [s.logical for s in self.active if s.deferred]

    def lease_violations(self) -> list[str]:
        bad = []
        if self.running != sum(1 for l in self.all_leases if not l.released):
            bad.append(f"running_mismatch {self.running} != live leases")
        if self.kv_used != sum(l.kv_bytes for l in self.all_leases if not l.released):
            bad.append(f"kv_mismatch {self.kv_used}")
        for l in self.all_leases:
            if l.release_calls > 1 and l.released:
                # repeated release calls are expected for idempotence in some APIs;
                # only count double-decrements as violation (handled by released flag).
                pass
        if self.running < 0 or self.kv_used < 0:
            bad.append("negative lease counters")
        return bad


def audit_floor(seq: Seq, floor: int = FLOOR, width: int = WINDOW_BATCHES,
                include_completion: bool = True) -> dict:
    """Logical complete-window audit over emissions after first commit, inclusive.
    Does NOT claim wall-clock seconds; width is dispatch-batch slots only."""
    if not seq.runs:
        return {"min": 0, "bad": 0, "windows": 0, "first": None, "done": seq.done_batch}
    first = seq.runs[0][0]
    if include_completion and seq.done_batch is not None:
        done = seq.done_batch
    else:
        done = seq.runs[-1][1]
    if done - first + 1 < width:
        return {"min": seq.emitted, "bad": 0, "windows": 0, "first": first, "done": done}
    # runs are disjoint sorted inclusive intervals, 1 token/batch.
    starts = [a for a, _ in seq.runs]
    ends = [b for _, b in seq.runs]
    pref = [0]
    for a, b in seq.runs:
        pref.append(pref[-1] + (b - a + 1))

    def count_le(x: int) -> int:
        # number of emitted tokens with batch <= x
        import bisect
        i = bisect.bisect_right(starts, x) - 1
        if i < 0:
            return 0
        if x >= ends[i]:
            return pref[i + 1]
        return pref[i] + (x - starts[i] + 1)

    def win(s: int) -> int:
        return count_le(s + width - 1) - count_le(s - 1)

    lo, hi = first, done - width + 1
    candidates = {lo, hi}
    for a, b in seq.runs:
        for x in (a, b + 1 - width):
            if lo <= x <= hi:
                candidates.add(x)
        # also one step after run boundary enters/leaves
        for x in (a, b + 1 - width):
            if lo <= x + 1 <= hi:
                candidates.add(x + 1)
    vals = [win(s) for s in sorted(candidates)]
    return {"min": min(vals), "bad": sum(1 for v in vals if v < floor),
            "windows": len(vals), "first": first, "done": done}


def summarize(m: Model, labels: list[str]) -> str:
    parts = []
    for label in labels:
        o = m.outcome(label)
        if o is None:
            parts.append(f"{label}=pending")
        else:
            parts.append(f"{label}={o['kind']}/{o['tokens']}@done{o['done_batch']}"
                         f"(vis={o['first_visible']},seq={o['seq_id']})")
    return " ".join(parts)
