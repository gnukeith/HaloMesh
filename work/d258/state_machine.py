#!/usr/bin/env python3
"""D258 deterministic CPU state machine for EngineWorker::run.

No wall clock, threads, sleeps, engine or network. Virtual integer microseconds.
Mirrors H src/ffi.rs run() ordering around expire_parked(), orphan_cancels,
admit_pending(), execute_cancels(), park_seq(), drain_terminals() and the idle
wait_until_work_or_closed(timeout) branch.

Baseline: expire_parked() runs after the loop-top orphan flush; idle empty
active+parked waits with timeout None. Repair: expire_parked() runs before the
orphan flush and the idle branch never waits while orphan_cancels is non-empty.
"""
from dataclasses import dataclass, field
from typing import Optional

STEP_SLOTS = 256
ACTIVE_SEQ_BYTES = 500_000  # symbolic; only equality/lifetime matters here


@dataclass
class Lease:
    owner: "Machine"
    admitted_at: int
    name: str
    released: bool = False
    release_calls: int = 0
    released_at: Optional[int] = None

    def release(self) -> bool:
        self.release_calls += 1
        if self.released:
            return False
        self.released = True
        self.released_at = self.owner.now
        self.owner.running -= 1
        self.owner.kv_used -= ACTIVE_SEQ_BYTES
        return True


@dataclass
class Parked:
    key: tuple
    scope: int
    owner_key_id: int
    seq_id: int
    last_pos: int
    total_len: int
    emitted_total: int
    state_tokens: tuple
    lease: Lease
    last_used: int


@dataclass
class Seq:
    logical_id: int
    user: int
    scope: int
    owner_key_id: int
    prompt: tuple
    max_tokens: int
    session_key: Optional[tuple] = None
    park_on_finish: bool = False
    cancel_flag: bool = False
    lease: Optional[Lease] = None
    seq_id: Optional[int] = None
    prefix_tokens: int = 0
    total: int = 0
    prefill_offset: int = 0
    prefill_done: bool = False
    resumed: bool = False
    gen_start: int = 0
    last_pos: int = 0
    count: int = 0
    emitted_new: list = field(default_factory=list)
    emitted_base: int = 0
    touched: bool = False
    terminal: Optional[tuple] = None
    completed: bool = False
    park_events: int = 0
    resume_events: int = 0
    parked_again: int = 0

    def __post_init__(self):
        self.total = len(self.prompt)
        self.gen_start = len(self.prompt)
        self.last_pos = self.gen_start - 1
        self.emitted_base = 0

    @property
    def state_tokens(self) -> tuple:
        return tuple(self.prompt) + tuple(self.emitted_new)

    @property
    def emitted_total(self) -> int:
        return self.emitted_base + self.count


@dataclass
class PendingCancel:
    seq: Seq
    result: tuple
    pos: int


@dataclass
class CancelAttempt:
    step_id: int
    seq_id: int
    pos: int
    ok: bool


@dataclass
class Step:
    step_id: int
    kind: str
    seq_id: Optional[int]
    pos: Optional[int]
    cancels: list
    at: int = 0


class Machine:
    def __init__(self, *, repair: bool, ttl_us: int = 250_000,
                 step_dt_us: int = 10_000, max_batch: int = 8, max_parked: int = 16,
                 max_seqs: int = 256):
        self.repair = repair
        self.ttl = ttl_us
        self.step_dt = step_dt_us
        self.max_batch = max_batch
        self.max_parked = max_parked
        self.max_seqs = max_seqs
        self.now = 0
        self.running = 0
        self.kv_used = 0
        self.next_seq_id = 1
        self.queue: list = []
        self.controls: list = []
        self.active: list = []
        self.pending: list = []
        self.parked: dict = {}
        self.orphan_cancels: list = []
        self.steps: list = []
        self.cancels: list = []
        self.outcomes: list = []
        self.broken = False
        self.closed = False
        self.fail_cancel = False
        self.wait_state = None  # None, ("wait", deadline) or ("blocked", None)
        self.wait_deadline = None

    # ---------- scheduler-side submit/completion ----------
    def new_lease(self, name: str) -> Lease:
        lease = Lease(self, self.now, name)
        self.running += 1
        self.kv_used += ACTIVE_SEQ_BYTES
        return lease

    def submit(self, seq: Seq, name: str = "req"):
        if self.broken:
            return ("err", "unavailable")
        if self.closed:
            return ("err", "unavailable")
        if seq.cancel_flag:
            return ("err", "cancelled")
        if self.running + 1 > self.max_seqs:
            return ("err", "capacity")
        seq.lease = self.new_lease(name)
        self.queue.append(seq)
        self.wake()
        return ("ok", None)

    def complete_job(self, seq: Seq, result: tuple, parked: bool):
        if seq.completed:
            raise AssertionError(("duplicate completion", seq.logical_id, seq.seq_id))
        seq.completed = True
        self.outcomes.append({
            "logical_id": seq.logical_id,
            "seq_id": seq.seq_id,
            "result": result,
            "parked": parked,
            "step": len(self.steps),
        })
        if not parked and seq.lease is not None:
            seq.lease.release()
            seq.lease = None

    # ---------- worker helpers (H src/ffi.rs names) ----------
    def expire_parked(self):
        expired = [k for k, p in self.parked.items() if self.now - p.last_used >= self.ttl]
        # Rust HashMap iteration order is unspecified; sort keys only to make
        # this witness deterministic. Per-seq counts/positions are the contract.
        for key in sorted(expired):
            entry = self.parked.pop(key)
            self.orphan_cancels.append((entry.seq_id, entry.last_pos))
            entry.lease.release()

    def purge_parked_user(self, user_id: int) -> int:
        keys = [k for k, p in self.parked.items() if k[0] == user_id]
        removed = 0
        for key in sorted(keys):
            entry = self.parked.pop(key)
            self.orphan_cancels.append((entry.seq_id, entry.last_pos))
            entry.lease.release()
            removed += 1
        return removed

    def discard_parked_key(self, key: tuple) -> bool:
        entry = self.parked.pop(key, None)
        if entry is None:
            return False
        self.orphan_cancels.append((entry.seq_id, entry.last_pos))
        entry.lease.release()
        return True

    def engine_step(self, slots: list, dt: int) -> int:
        step_id = len(self.steps) + 1
        at = self.now
        cancels_in = [s for s in slots if s[0] == "cancel"]
        if self.fail_cancel and cancels_in:
            self.steps.append(Step(step_id, "cancel-fail", None, None,
                                   [(s[1], s[2]) for s in cancels_in], at))
            for _, seq_id, pos in cancels_in:
                self.cancels.append(CancelAttempt(step_id, seq_id, pos, False))
            self.now += dt
            return -1
        for kind, seq_id, pos in slots:
            if kind == "cancel":
                self.cancels.append(CancelAttempt(step_id, seq_id, pos, True))
        self.steps.append(Step(step_id, slots[0][0], slots[0][1] if len(slots) == 1 else None,
                               slots[0][2] if len(slots) == 1 else None,
                               [(s[1], s[2]) for s in cancels_in], at))
        self.now += dt
        return 0

    def send_cancel_only(self, cancels: list) -> Optional[str]:
        for i in range(0, len(cancels), STEP_SLOTS):
            chunk = cancels[i:i + STEP_SLOTS]
            if self.broken:
                return "unavailable"
            rc = self.engine_step([("cancel", s, p) for s, p in chunk], 1_000)
            if rc != 0:
                self.broken = True
                return "cancel_failed"
        return None

    def flush_orphan_cancels(self):
        if not self.orphan_cancels:
            return
        cancels = self.orphan_cancels
        self.orphan_cancels = []
        if self.send_cancel_only(cancels) is not None:
            self.orphan_cancels = cancels + self.orphan_cancels
            self.broken = True

    def park_seq(self, seq: Seq, result: tuple):
        key = seq.session_key
        if key is None:
            self.complete_job(seq, result, False)
            return
        total_len = len(seq.prompt) + seq.count
        entry = Parked(
            key=key,
            scope=seq.scope,
            owner_key_id=seq.owner_key_id,
            seq_id=seq.seq_id,
            last_pos=seq.last_pos,
            total_len=total_len,
            emitted_total=seq.emitted_total,
            state_tokens=seq.state_tokens,
            lease=seq.lease,
            last_used=self.now,
        )
        seq.lease = None
        self.complete_job(seq, result, True)
        seq.park_events += 1
        old = self.parked.pop(key, None)
        if old is not None:
            self.orphan_cancels.append((old.seq_id, old.last_pos))
            old.lease.release()
        self.expire_parked()
        while len(self.parked) >= self.max_parked:
            old_key = min(self.parked, key=lambda k: self.parked[k].last_used)
            old = self.parked.pop(old_key)
            self.orphan_cancels.append((old.seq_id, old.last_pos))
            old.lease.release()
        self.parked[key] = entry

    def drain_terminals(self):
        i = 0
        while i < len(self.active):
            seq = self.active[i]
            if seq.terminal is None:
                i += 1
                continue
            # swap_remove like Vec::swap_remove
            seq = self.active[i]
            last = self.active.pop()
            if i < len(self.active):
                self.active[i] = last
            result = seq.terminal
            seq.terminal = None
            should_park = (not self.broken and seq.touched and seq.park_on_finish
                           and seq.session_key is not None)
            if result[0] == "ok" and should_park:
                self.park_seq(seq, result)
                i = 0
                continue
            if seq.touched and not self.broken:
                pos = seq.last_pos
                self.pending.append(PendingCancel(seq, result, pos))
                i = 0
                continue
            self.complete_job(seq, result, False)
            i = 0

    def execute_cancels(self) -> Optional[str]:
        remaining = self.pending
        self.pending = []
        first_error = None
        while remaining:
            if self.broken:
                err = "unavailable"
                for item in remaining:
                    self.complete_job(item.seq, ("err", err), False)
                return first_error or err
            chunk = remaining[:STEP_SLOTS]
            del remaining[:STEP_SLOTS]
            rc = self.engine_step([("cancel", item.seq.seq_id, item.pos) for item in chunk], 1_000)
            if rc == 0:
                for item in chunk:
                    self.complete_job(item.seq, item.result, False)
            else:
                self.broken = True
                err = "cancel_failed"
                first_error = first_error or err
                for item in chunk:
                    self.complete_job(item.seq, ("err", err), False)
                for item in remaining:
                    self.complete_job(item.seq, ("err", err), False)
                return first_error
        return first_error

    def parked_matches(self, parked: Parked, seq: Seq) -> bool:
        if (parked.scope != seq.scope or parked.owner_key_id != seq.owner_key_id
                or parked.total_len == 0 or parked.total_len >= len(seq.prompt)):
            return False
        return tuple(seq.prompt[:parked.total_len]) == parked.state_tokens

    def admit_pending(self):
        self.expire_parked()
        while len(self.active) < self.max_batch:
            if self.broken or self.pending:
                break
            if not self.queue or self.controls:
                break
            seq = self.queue.pop(0)
            if seq.cancel_flag:
                self.complete_job(seq, ("err", "cancelled"), False)
                continue
            resumed_id = None
            matched_prefix = None
            emitted_base = 0
            if seq.session_key is not None and seq.session_key in self.parked:
                parked = self.parked.pop(seq.session_key)
                if self.parked_matches(parked, seq):
                    if seq.lease is not None:
                        seq.lease.release()
                        seq.lease = None
                    seq.lease = parked.lease
                    parked.lease = None
                    resumed_id = parked.seq_id
                    matched_prefix = parked.total_len
                    emitted_base = parked.emitted_total
                    seq.resumed = True
                    seq.resume_events += 1
                else:
                    self.orphan_cancels.append((parked.seq_id, parked.last_pos))
                    parked.lease.release()
            if resumed_id is None:
                seq_id = self.next_seq_id
                self.next_seq_id += 1
                seq.seq_id = seq_id
                seq.prefix_tokens = 0
                seq.total = len(seq.prompt)
                seq.gen_start = len(seq.prompt)
                seq.last_pos = seq.gen_start - 1
                seq.emitted_base = 0
            else:
                seq.seq_id = resumed_id
                seq.prefix_tokens = matched_prefix
                seq.total = len(seq.prompt) - matched_prefix
                seq.gen_start = len(seq.prompt)
                seq.last_pos = matched_prefix - 1
                seq.emitted_base = emitted_base
            seq.prefill_offset = 0
            seq.prefill_done = False
            seq.count = 0
            seq.emitted_new = []
            seq.touched = bool(resumed_id is not None)
            seq.terminal = None
            self.active.append(seq)

    def emit_token(self, seq: Seq):
        index = seq.count
        token = 1000 + seq.seq_id * 100 + seq.emitted_base + index
        seq.emitted_new.append(token)
        seq.count += 1
        seq.last_pos = seq.gen_start + index
        if seq.count >= seq.max_tokens:
            seq.terminal = ("ok", "length", seq.count)

    def run_prefill_batch(self):
        candidates = [s for s in self.active if not s.prefill_done and s.terminal is None]
        if not candidates:
            return
        seq = candidates[0]
        remaining = seq.total - seq.prefill_offset
        slot_pos = seq.prefix_tokens + seq.prefill_offset
        # Inline step model: whole remaining prompt fits; emits if last.
        rc = self.engine_step([("prefill", seq.seq_id, slot_pos)], self.step_dt)
        if rc != 0:
            self.fail_active("kernel status")
            return
        seq.touched = True
        seq.prefill_offset += remaining
        seq.prefill_done = True
        self.emit_token(seq)

    def run_decode_batch(self):
        decodes = [s for s in self.active if s.prefill_done and s.terminal is None]
        if not decodes:
            return
        slots = [("decode", s.seq_id, s.last_pos) for s in decodes[:STEP_SLOTS]]
        rc = self.engine_step(slots, self.step_dt)
        if rc != 0:
            self.fail_active("kernel status")
            return
        for s in decodes[:STEP_SLOTS]:
            s.touched = True
            self.emit_token(s)

    def fail_active(self, err: str):
        for seq in self.active:
            self.complete_job(seq, ("err", err), False)
        for item in self.pending:
            self.complete_job(item.seq, ("err", err), False)
        self.pending = []
        self.active = []
        for entry in self.parked.values():
            entry.lease.release()
        self.parked.clear()
        self.orphan_cancels = []

    def wake(self):
        if self.wait_state is not None:
            self.wait_state = None
            self.wait_deadline = None

    def run_loop(self, max_new_engine_steps: Optional[int] = None):
        start_steps = len(self.steps)
        while True:
            if max_new_engine_steps is not None and len(self.steps) - start_steps >= max_new_engine_steps:
                return ("steps", None)
            while self.controls:
                control = self.controls.pop(0)
                if control[0] == "discard":
                    self.discard_parked_key(control[1])
                elif control[0] == "purge":
                    self.purge_parked_user(control[1])
                    # no active/purge_scope in this witness
            self.flush_orphan_cancels()
            self.expire_parked()
            if self.closed:
                self.fail_active("unavailable")
                self.queue = []
                return ("closed", None)
            if self.broken:
                self.fail_active("unavailable")
                self.queue = []
                self.wait_state = ("blocked", None)
                return ("broken-blocked", None)
            for seq in self.active:
                if seq.terminal is None and seq.cancel_flag:
                    seq.terminal = ("err", "cancelled")
            self.drain_terminals()
            if len(self.active) < self.max_batch and not self.pending:
                self.admit_pending()
                if self.broken:
                    continue
            if not self.active:
                if self.pending:
                    if self.execute_cancels() is not None:
                        self.broken = True
                    continue
                if self.repair and self.orphan_cancels:
                    continue
                if self.queue or self.controls:
                    continue
                timeout = None if not self.parked else min(self.ttl, 1_000_000)
                if timeout is None:
                    self.wait_state = ("blocked", None)
                    self.wait_deadline = None
                    return ("blocked", None)
                self.wait_state = ("wait", self.now + timeout)
                self.wait_deadline = self.now + timeout
                return ("wait", timeout)
            has_decode = any(s.prefill_done and s.terminal is None for s in self.active)
            has_prefill = any((not s.prefill_done) and s.terminal is None for s in self.active)
            if has_decode and not has_prefill:
                self.run_decode_batch()
            elif has_decode and has_prefill:
                self.run_prefill_batch()  # mixed_batch disabled in witness scenarios
            else:
                self.run_prefill_batch()
            if max_new_engine_steps is not None and len(self.steps) - start_steps >= max_new_engine_steps:
                return ("steps", None)

    def elapse(self):
        if self.wait_state is None:
            raise AssertionError("worker not waiting")
        if self.wait_deadline is not None:
            if self.now < self.wait_deadline:
                self.now = self.wait_deadline
            self.wake()
            return self.run_loop()
        # None timeout: no wake without external event; caller polls.
        return self.wait_state

    # external controls
    def request_discard(self, key: tuple):
        self.controls.append(("discard", key))
        self.wake()

    def request_purge(self, user_id: int):
        self.controls.append(("purge", user_id))
        self.wake()


def find_cancels(m: Machine, seq_id: int, ok: Optional[bool] = None):
    out = [c for c in m.cancels if c.seq_id == seq_id]
    if ok is not None:
        out = [c for c in out if c.ok is ok]
    return out


def first_step_for_seq(m: Machine, seq_id: int, kind: str):
    for s in m.steps:
        if s.kind == kind and s.seq_id == seq_id:
            return s.step_id
    return None


def scenario_idle_expiry(repair: bool):
    m = Machine(repair=repair, ttl_us=250_000, max_batch=4, max_seqs=1)
    seq = Seq(1, 9, 909, 909, (10, 11, 12, 13), 1,
              session_key=(9, "m", "t", "s1"), park_on_finish=True)
    assert m.submit(seq, "turn1")[0] == "ok"
    st = m.run_loop()
    assert st[0] == "wait" and st[1] == 250_000, st
    assert seq.park_events == 1 and len(m.parked) == 1
    assert m.running == 1 and m.kv_used == ACTIVE_SEQ_BYTES
    lease = m.parked[seq.session_key].lease
    # Scheduler capacity is still owned by the parked session before expiry.
    pre = Seq(2, 30, 303, 303, (20, 21), 1)
    assert m.submit(pre, "blocked") == ("err", "capacity")
    assert pre.lease is None and m.running == 1
    st = m.elapse()
    if not repair:
        assert st[0] == "blocked", st
        assert m.wait_state == ("blocked", None)
        # D251 waits 5 s with no queue wake: no engine cancel is emitted.
        assert first_step_for_seq(m, 1, "cancel") is None
        assert find_cancels(m, 1) == []
        assert m.orphan_cancels == [(1, 4)]
        assert lease.release_calls == 1 and lease.released
        assert m.running == 0 and m.kv_used == 0
        print("idle_expiry baseline: parked_release=1 orphan_pending=1 "
              "engine_cancel=0 idle_blocked=None_timeout_after_5s=D251_FAIL")
        # external wake (reuse submit) flushes orphan before admitting reuse
        reuse = Seq(2, 30, 303, 303, (20, 21), 1)
        assert m.submit(reuse, "reuse")[0] == "ok"
        st = m.run_loop()
        assert st[0] == "blocked"
        assert len(find_cancels(m, 1)) == 1
        c = find_cancels(m, 1)[0]
        assert (c.seq_id, c.pos) == (1, 4)
        reuse_prefill = first_step_for_seq(m, reuse.seq_id, "prefill")
        assert c.step_id < reuse_prefill
        assert m.running == 0 and m.kv_used == 0
        print(f"idle_expiry baseline_wake: cancel_step={c.step_id} "
              f"reuse_seq={reuse.seq_id} reuse_prefill_step={reuse_prefill}")
    else:
        # Queue was not populated; elapse should expire and flush before wait.
        assert st[0] == "blocked", st
        cs = find_cancels(m, 1)
        assert len(cs) == 1 and cs[0].ok and cs[0].pos == 4, cs
        c = cs[0]
        cancel_step = m.steps[c.step_id - 1]
        # turn1 prefill at t=0..10ms; idle wait 250ms; cancel step starts at 260ms.
        assert cancel_step.at == 260_000, (cancel_step.at, m.now)
        assert lease.released_at == 260_000 <= cancel_step.at
        assert c.step_id == 2, c.step_id
        assert m.orphan_cancels == []
        assert lease.release_calls == 1 and lease.released
        assert m.running == 0 and m.kv_used == 0
        assert m.wait_state == ("blocked", None)
        reuse = Seq(2, 30, 303, 303, (20, 21), 1)
        assert m.submit(reuse, "reuse")[0] == "ok"
        st = m.run_loop()
        assert st[0] == "blocked"
        assert len(find_cancels(m, 1)) == 1
        reuse_prefill = first_step_for_seq(m, reuse.seq_id, "prefill")
        assert c.step_id < reuse_prefill
        assert m.running == 0 and m.kv_used == 0
        print(f"idle_expiry repair: cancel_step={c.step_id} "
              f"cancel_t_us={cancel_step.at} "
              f"release_calls={lease.release_calls} reuse_seq={reuse.seq_id} "
              f"reuse_prefill_step={reuse_prefill}")


def scenario_active_expiry():
    for repair in (False, True):
        m = Machine(repair=repair, ttl_us=250_000, step_dt_us=100_000, max_batch=4)
        a = Seq(1, 9, 909, 909, (10, 11, 12, 13), 1,
                session_key=(9, "m", "t", "sA"), park_on_finish=True)
        assert m.submit(a, "A")[0] == "ok"
        st = m.run_loop()
        assert st[0] == "wait"
        parked_lease = m.parked[a.session_key].lease
        # B submitted before TTL with no wait delay; blocked active work keeps
        # worker looping so subsequent expiry is observed on an active batch.
        b = Seq(2, 20, 2020, 2020, (30, 31, 32, 33), 6)
        assert m.submit(b, "B")[0] == "ok"
        st = m.run_loop()
        # Worker runs B to completion (6 emits: prefill + 5 decodes) and returns
        # to blocked idle after parked A expired and was flushed.
        assert st[0] == "blocked", st
        ca = find_cancels(m, a.seq_id)
        assert len(ca) == 1 and ca[0].pos == 4 and ca[0].ok
        assert parked_lease.release_calls == 1 and parked_lease.released
        b_final = max(s.step_id for s in m.steps
                      if s.kind in ("prefill", "decode") and s.seq_id == b.seq_id)
        assert ca[0].step_id < b_final, (ca[0].step_id, b_final)
        assert b.completed and m.outcomes[-1]["logical_id"] == b.logical_id
        assert m.outcomes[-1]["result"] == ("ok", "length", 6)
        assert len(m.parked) == 0 and m.running == 0 and m.kv_used == 0
        print(f"active_expiry repair={int(repair)}: cancel_step={ca[0].step_id} "
              f"active_final_step={b_final} active_len=6 lease_releases=1 "
              f"steps={len(m.steps)}")


def scenario_active_cancellation():
    for repair in (False, True):
        m = Machine(repair=repair, ttl_us=250_000, step_dt_us=10_000, max_batch=4,
                    max_seqs=2)
        b = Seq(1, 20, 2020, 2020, (30, 31, 32, 33), 6)
        assert m.submit(b, "B")[0] == "ok"
        lease = b.lease
        st = m.run_loop(max_new_engine_steps=1)
        assert st[0] == "steps"
        assert b.prefill_done and b.count == 1 and b.last_pos == 4
        b.cancel_flag = True
        st = m.run_loop()
        assert st[0] == "blocked", st
        cb = find_cancels(m, b.seq_id)
        assert len(cb) == 1 and cb[0].pos == 4 and cb[0].ok
        assert b.completed and m.outcomes[-1]["result"] == ("err", "cancelled")
        assert m.outcomes[-1]["parked"] is False
        assert lease.release_calls == 1 and lease.released
        assert m.running == 0 and m.kv_used == 0 and not m.orphan_cancels
        # double cancel control: purge/discard after completion emits nothing
        m.request_purge(20)
        st = m.run_loop()
        assert len(find_cancels(m, b.seq_id)) == 1
        assert st[0] == "blocked"
        print(f"cancellation repair={int(repair)}: cancel_step={cb[0].step_id} "
              f"pos=4 emits=1 lease_releases=1 double_cancel=0")


def scenario_multiple_owners_double_cancel():
    for repair in (False, True):
        m = Machine(repair=repair, ttl_us=300_000, max_batch=4, max_seqs=4)
        ka = (61, "m", "t", "A")
        kb = (62, "m", "t", "B")
        a = Seq(1, 61, 6161, 6161, (101, 102, 103, 104), 1,
                session_key=ka, park_on_finish=True)
        b = Seq(2, 62, 6262, 6262, (201, 202, 203, 204), 1,
                session_key=kb, park_on_finish=True)
        assert m.submit(a, "A")[0] == "ok"
        st = m.run_loop()
        assert st[0] == "wait"
        assert m.submit(b, "B")[0] == "ok"
        st = m.run_loop()
        assert st[0] == "wait", st
        assert len(m.parked) == 2 and m.running == 2 and m.kv_used == 2 * ACTIVE_SEQ_BYTES
        assert a.seq_id == 1 and b.seq_id == 2
        lease_a = m.parked[ka].lease
        lease_b = m.parked[kb].lease
        # Unrelated owner C runs and completes without touching A or B parked.
        c = Seq(3, 63, 6363, 6363, (301, 302), 1)
        assert m.submit(c, "C")[0] == "ok"
        st = m.run_loop()
        # C completion sends its own cancel via execute_cancels; A/B still parked.
        assert st[0] == "wait"
        assert c.completed and c.seq_id == 3
        assert find_cancels(m, a.seq_id) == [] and find_cancels(m, b.seq_id) == []
        assert find_cancels(m, c.seq_id)[0].pos == 2
        assert m.running == 2 and m.kv_used == 2 * ACTIVE_SEQ_BYTES
        # Explicit discard of B cancels exactly B once and releases B lease only.
        m.request_discard(kb)
        st = m.run_loop()
        assert st[0] == "wait", st
        cb = find_cancels(m, b.seq_id)
        assert len(cb) == 1 and cb[0].pos == 4 and cb[0].ok
        assert lease_b.release_calls == 1 and lease_b.released
        assert lease_a.release_calls == 0 and not lease_a.released
        assert m.running == 1 and m.kv_used == ACTIVE_SEQ_BYTES
        assert find_cancels(m, a.seq_id) == []
        # Repeated discard and purge for B must not double cancel.
        m.request_discard(kb)
        m.request_purge(62)
        st = m.run_loop()
        assert len(find_cancels(m, b.seq_id)) == 1
        assert m.running == 1 and m.kv_used == ACTIVE_SEQ_BYTES
        # A expires while idle. Repair flushes; baseline blocks with pending orphan.
        st = m.elapse()
        if not repair:
            assert st[0] == "blocked"
            assert find_cancels(m, a.seq_id) == []
            assert m.orphan_cancels == [(1, 4)]
            assert lease_a.release_calls == 1 and lease_a.released
            assert m.running == 0 and m.kv_used == 0
            # repeat expiry control adds no duplicate
            m.expire_parked()
            assert len(m.orphan_cancels) == 1
            print("multiple_owners baseline: B_cancel=1 B_releases=1 A_pending_orphan=1 "
                  "A_engine_cancel=0 double_cancel=0")
            continue
        # Repair arm: A TTL is 300ms; baseline wait began after B parked around
        # t=12ms; elapse deadlines may need one more wait step if A not yet due.
        loops = 0
        while find_cancels(m, a.seq_id) == []:
            assert m.wait_state is not None, "worker stopped before A cancel"
            st = m.elapse()
            loops += 1
            assert loops < 4, "A cancel not observed after TTL"
        ca = find_cancels(m, a.seq_id)
        assert len(ca) == 1 and ca[0].pos == 4 and ca[0].ok
        assert lease_a.release_calls == 1 and lease_a.released
        assert m.running == 0 and m.kv_used == 0
        # Double cancel after expiry: repeated discard/purge emits nothing new.
        m.request_discard(ka)
        m.request_purge(61)
        st = m.run_loop()
        assert len(find_cancels(m, a.seq_id)) == 1
        assert len(find_cancels(m, b.seq_id)) == 1
        reuse = Seq(4, 64, 6464, 6464, (401, 402), 1)
        assert m.submit(reuse, "reuse")[0] == "ok"
        st = m.run_loop()
        assert st[0] == "blocked"
        assert reuse.completed and reuse.seq_id == 4
        assert find_cancels(m, reuse.seq_id)[0].pos == 2
        assert m.running == 0 and m.kv_used == 0
        print(f"multiple_owners repair: A_cancel_step={ca[0].step_id} "
              f"B_cancel_step={cb[0].step_id} A_releases=1 B_releases=1 "
              f"reuse_seq={reuse.seq_id} double_cancel=0")


def scenario_parked_resume_then_expiry():
    for repair in (False, True):
        m = Machine(repair=repair, ttl_us=250_000, max_batch=4, max_seqs=2)
        key = (41, "m", "t", "resume")
        turn1 = Seq(1, 41, 4141, 4141, (1, 2, 3, 4), 1,
                    session_key=key, park_on_finish=True)
        assert m.submit(turn1, "turn1")[0] == "ok"
        st = m.run_loop()
        assert st[0] == "wait"
        assert m.parked[key].seq_id == 1 and m.parked[key].last_pos == 4
        lease = m.parked[key].lease
        # Mock token_id for seq 1 index 0 is 1100; turn2 reuses prefix and parks.
        turn2 = Seq(2, 41, 4141, 4141, (1, 2, 3, 4, 1100, 5, 6), 1,
                    session_key=key, park_on_finish=True)
        assert m.submit(turn2, "turn2")[0] == "ok"
        assert m.running == 2 and m.kv_used == 2 * ACTIVE_SEQ_BYTES
        st = m.run_loop()
        assert st[0] == "wait", st
        assert turn2.resumed and turn2.seq_id == 1 and turn2.resume_events == 1
        assert turn2.seq_id == 1
        entry = m.parked[key]
        assert entry.seq_id == 1 and entry.total_len == 8 and entry.last_pos == 7
        assert entry.emitted_total == 2 and entry.lease is lease
        assert m.running == 1 and m.kv_used == ACTIVE_SEQ_BYTES
        assert lease.release_calls == 0
        st = m.elapse()
        if not repair:
            assert st[0] == "blocked"
            assert find_cancels(m, 1) == []
            assert m.orphan_cancels == [(1, 7)]
            assert lease.release_calls == 1 and lease.released
            print("parked_resume baseline: resumed_seq=1 resumed_pos=7 "
                  "A_engine_cancel=0 orphan_pending=1")
            continue
        cs = find_cancels(m, 1)
        assert len(cs) == 1 and cs[0].ok and cs[0].pos == 7, cs
        assert lease.release_calls == 1 and lease.released
        assert m.running == 0 and m.kv_used == 0
        print(f"parked_resume repair: resumed_seq=1 cancel_step={cs[0].step_id} "
              f"cancel_pos=7 lease_releases=1")


def scenario_error_fail_closed():
    for repair in (False, True):
        m = Machine(repair=repair, ttl_us=150_000, max_batch=1, max_seqs=1)
        a = Seq(1, 9, 909, 909, (10, 11, 12, 13), 1,
                session_key=(9, "m", "t", "err"), park_on_finish=True)
        assert m.submit(a, "A")[0] == "ok"
        st = m.run_loop()
        assert st[0] == "wait"
        lease = m.parked[a.session_key].lease
        outcomes_before = len(m.outcomes)
        m.fail_cancel = True
        st = m.elapse()
        if not repair:
            assert st[0] == "blocked"
            assert m.cancels == [] and m.orphan_cancels == [(1, 4)]
            assert lease.release_calls == 1
            assert not m.broken
            print("error_cancel baseline: attempt=0 broken=0 lease_releases=1 "
                  "orphan_pending=1 (D251 idle starvation)")
            continue
        assert st[0] == "broken-blocked", st
        attempts = find_cancels(m, a.seq_id)
        assert len(attempts) == 1 and attempts[0].ok is False and attempts[0].pos == 4
        assert lease.release_calls == 1 and lease.released
        assert m.broken and m.running == 0 and m.kv_used == 0
        assert len(m.outcomes) == outcomes_before and m.orphan_cancels == []
        # Subsequent submission must fail closed, not succeed/count as success.
        reuse = Seq(2, 30, 3030, 3030, (20, 21), 1)
        before = m.running
        result = m.submit(reuse, "after-broken")
        assert result == ("err", "unavailable"), result
        assert m.running == before == 0 and m.kv_used == 0
        assert len(m.outcomes) == outcomes_before
        print(f"error_cancel repair: attempt_step={attempts[0].step_id} ok=false "
              f"lease_releases=1 broken=1 retry=0 submit=unavailable success=0")


def main():
    print("D258 state machine: virtual integer us; baseline=flush,expire+idle wait; "
          "repair=guard before idle wait so pending orphans loop back to top flush")
    scenario_idle_expiry(False)
    scenario_idle_expiry(True)
    scenario_active_expiry()
    scenario_active_cancellation()
    scenario_multiple_owners_double_cancel()
    scenario_parked_resume_then_expiry()
    scenario_error_fail_closed()
    print("D258 STATE MACHINE OK: baseline reproduces D251 idle starvation; "
          "repair sends one correct cancel after exact release before reuse")


if __name__ == "__main__":
    main()
