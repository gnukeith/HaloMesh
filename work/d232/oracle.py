#!/usr/bin/env python3
"""D232 small-integer oracle for H+MB8 after a held completion.

No Rust execution, no floats, no wall clock, no engine. Whole rows/steps on
integers. Prints deterministic expectations for the Rust delta; the final
scenario is a negative mutant that disables release_finished_cohort's wait
guard.
"""
from collections import deque

COLD = 409_600
SHORT = 1_024
SOLO = 4_096
RING = 8_192
MIN_CHUNK = 16
MAX_TOKENS = 2
MAX_BATCH_SEQS = 64
STEP_SLOTS = 256


class Seq:
    def __init__(self, total, max_tokens, user=None, scope=None,
                 request_chunk=512, cancel=False):
        self.id = 0
        self.user = user
        self.scope = scope
        self.total = total
        self.offset = 0
        self.request_chunk = request_chunk
        self.max_tokens = max_tokens
        self.cancel = cancel
        self.mixed = False
        self.yoco = False
        self.done = False          # prefill_done / decoder membership
        self.terminal = None
        self.count = 0
        self.last_pos = total - 1
        self.gen_start = total
        self.touched = False
        self.emits = []
        self.staged_rows = 0
        self.progress = 0


class Model:
    def __init__(self, patch=True, mutant_release=False, parked=None):
        self.patch = patch
        self.mutant_release = mutant_release
        self.active = []
        self.queue = deque()
        self.next_seq_id = 1
        self.cursor = 1
        self.batches = 0
        self.outcomes = []
        self.outcome_ids = set()
        self.grants = []
        self.decodes = []
        self.cancels = []
        self.stages = []
        self.pending_cancels = []
        self.orphan_cancels = []
        self.parked = dict(parked or {})
        self.purged_scopes = []
        self.purge_ack = None
        self.purge_at = None
        self.arrival = None
        self.arrival_at = None
        self.cancel_at = None
        self.cancel_seq = None
        self.cancel_flag_ids = set()
        self.closed = False
        self.grant_keys = set()

    def add_initial(self, seq):
        self.queue.append(seq)

    def schedule_arrival(self, step, seq):
        self.arrival_at = step
        self.arrival = seq

    def schedule_cancel(self, step, sid):
        self.cancel_at = step
        self.cancel_seq = sid

    def schedule_purge(self, step, user, scope, ack):
        self.purge_at = step
        self.purge_ack = (user, scope, ack)

    # ---- predicates and selection ---------------------------------------
    @staticmethod
    def cohort_reserved(active):
        unfinished = 0
        for s in active:
            if s.done:
                if s.terminal is None:
                    return False
                continue
            if s.terminal is not None:
                continue
            if s.total < COLD or s.mixed or s.yoco:
                return False
            unfinished += 1
        return unfinished >= 2

    @staticmethod
    def release_held(active, mutant_release=False):
        def held(s):
            return (not s.done) and s.terminal is None and s.offset >= s.total

        if not any(held(s) for s in active):
            return False
        rows_left = any(
            (not s.done) and s.terminal is None and s.offset < s.total
            for s in active
        )
        if not mutant_release and rows_left and Model.cohort_reserved(active):
            return False
        for s in active:
            if held(s):
                s.done = True
        return True

    def prefill_key(self, idx, s, has_decode, prioritize_short):
        remaining = s.total - s.offset
        if has_decode:
            priority = (prioritize_short and s.total > SHORT, 0)
        else:
            priority = (s.offset == 0, remaining)
        return (not s.yoco, priority, s.id < self.cursor, s.id, idx)

    def choose_prefill(self, has_decode, cold=None):
        pri = cold is not None and self.active[cold].offset > 0
        best = None
        for idx, s in enumerate(self.active):
            if s.done or s.terminal is not None:
                continue
            key = self.prefill_key(idx, s, has_decode, pri)
            if best is None or key < best[0]:
                best = (key, idx)
        return None if best is None else best[1]

    def planned_chunk(self, s, has_decode):
        remaining = s.total - s.offset
        if ((not has_decode) and (not s.mixed)) or s.yoco:
            return max(min(remaining, SOLO), 1)
        return max(min(remaining, s.request_chunk), 1)

    def choose_prefill_reserved(self, has_decode, reserve):
        if not reserve:
            return self.choose_prefill(has_decode, None)

        def pick(avoid_finish):
            best = None
            for idx, s in enumerate(self.active):
                if s.done or s.terminal is not None or s.offset >= s.total:
                    continue
                if avoid_finish and s.offset + self.planned_chunk(s, has_decode) >= s.total:
                    continue
                key = self.prefill_key(idx, s, has_decode, False)
                if best is None or key < best[0]:
                    best = (key, idx)
            return None if best is None else best[1]

        got = pick(True)
        return got if got is not None else pick(False)

    def oldest_cold(self):
        best = None
        best_key = None
        for idx, s in enumerate(self.active):
            if s.total >= COLD and not s.done and s.terminal is None:
                key = (s.progress, idx)
                if best_key is None or key < best_key:
                    best_key = key
                    best = idx
        return best

    # ---- completion, emission and staging --------------------------------
    def complete(self, s, result):
        assert s.id not in self.outcome_ids, ("duplicate callback", s.id)
        self.outcome_ids.add(s.id)
        kind, tokens = result
        self.outcomes.append((s.id, kind, tokens, self.batches, len(s.emits)))

    def emit(self, s):
        if s.terminal is not None:
            raise AssertionError(("emit terminal", s.id, s.terminal))
        index = s.count
        assert index == len(s.emits)
        s.emits.append(self.batches)
        s.count += 1
        s.last_pos = s.gen_start + index
        if s.count >= s.max_tokens:
            s.terminal = ("length", s.count)

    def stage(self, s, pos, rows, n_decode, step):
        assert pos == s.staged_rows, ("non-contiguous stage", s.id, pos, s.staged_rows)
        assert rows > 0 and pos + rows <= s.total, ("stage bounds", s.id, pos, rows)
        self.stages.append((step, s.id, pos, rows, n_decode))
        s.staged_rows += rows

    def grant(self, s, pos, rows, flags, late, n_decode, step):
        key = (s.id, pos, rows)
        assert key not in self.grant_keys, ("replayed grant", key)
        self.grant_keys.add(key)
        self.grants.append((step, s.id, pos, rows, flags, late, n_decode))
        self.stage(s, pos, rows, n_decode, step)

    def pack_cancels(self, base_slots):
        room = min(STEP_SLOTS - base_slots, len(self.pending_cancels))
        packed = self.pending_cancels[:room]
        del self.pending_cancels[:room]
        return packed

    def call_step(self, slots):
        self.batches += 1
        assert len(slots) <= STEP_SLOTS
        return self.batches

    def complete_packed(self, packed, step):
        for s, result, pos in packed:
            self.cancels.append((step, s.id, pos))
            self.complete(s, result)

    # ---- dispatch --------------------------------------------------------
    def run_prefill(self):
        if self.patch and self.release_held(self.active, self.mutant_release):
            return
        has_decode = any(s.done and s.terminal is None for s in self.active)
        reserve = self.patch and (not has_decode) and self.cohort_reserved(self.active)
        chosen = self.choose_prefill_reserved(has_decode, reserve)
        if chosen is None:
            return
        s = self.active[chosen]
        self.cursor = s.id + 1
        remaining = s.total - s.offset
        full = (not has_decode) and (not s.mixed)
        if has_decode:
            s.mixed = True
        other_ready = bool(self.queue)
        can_yoco = s.yoco or (
            full and s.terminal is None and not s.mixed
            and not self.pending_cancels
            and ((len(self.active) == 1 and not other_ready) or remaining <= SOLO)
        )
        if full or s.yoco:
            chunk = max(min(remaining, SOLO), 1)
        else:
            chunk = max(min(remaining, s.request_chunk), 1)
        last = s.offset + chunk == s.total
        flags = (2 if s.offset == 0 else 0) | ((4 | 1) if last else 0)
        late = 1 if can_yoco else 0
        packed = [] if can_yoco else self.pack_cancels(1)
        step = self.batches + 1
        self.grant(s, s.offset, chunk, flags, late, 0, step)
        slots = [("prefill", s.id, s.offset, chunk, flags, late)]
        slots += [("cancel", p[0].id, p[2]) for p in packed]
        self.call_step(slots)
        self.complete_packed(packed, step)
        s.touched = True
        s.offset += chunk
        if last:
            s.done = (not self.cohort_reserved(self.active)) if self.patch else True
            s.yoco = False
            self.emit(s)
        elif can_yoco:
            s.yoco = True

    def run_mixed(self):
        cold = self.oldest_cold()
        chosen = self.choose_prefill(True, cold)
        if chosen is None:
            return
        decodes = [
            i for i, s in enumerate(self.active)
            if i != chosen and s.done and s.terminal is None
        ][:STEP_SLOTS - 1]
        if not decodes:
            return
        if cold is not None and self.active[chosen].yoco:
            cold = None
        if cold is not None:
            # Default decode EMA 70.4 ms and >=10 us/row fail the floor
            # precheck before any engine call on the cold path.
            self.active[cold].terminal = ("deadline", 0)
            return
        s = self.active[chosen]
        remaining = s.total - s.offset
        ring_cap = RING - len(decodes)
        if s.request_chunk == MIN_CHUNK:
            chunk = max(min(remaining, MIN_CHUNK), 1)
        else:
            headroom = 120_000 - 70_400
            budgeted = headroom // 1_390
            floor = min(remaining, MIN_CHUNK)
            chunk = max(budgeted, floor)
            if chunk < remaining and remaining <= 512 and remaining - chunk < MIN_CHUNK:
                chunk = remaining
            chunk = max(min(remaining, ring_cap, chunk, s.request_chunk), 1)
        last = s.offset + chunk == s.total
        flags = (2 if s.offset == 0 else 0) | ((4 | 1) if last else 0)
        self.cursor = s.id + 1
        s.mixed = True
        packed = self.pack_cancels(1 + len(decodes))
        step = self.batches + 1
        self.grant(s, s.offset, chunk, flags, 0, len(decodes), step)
        slots = [("prefill", s.id, s.offset, chunk, flags, 0)]
        for i in decodes:
            d = self.active[i]
            assert d.touched and d.count >= 1
            slots.append(("decode", d.id, d.last_pos))
            self.decodes.append((step, d.id, d.last_pos))
        slots += [("cancel", p[0].id, p[2]) for p in packed]
        self.call_step(slots)
        self.complete_packed(packed, step)
        s.touched = True
        s.offset += chunk
        if last:
            s.done = True
            s.yoco = False
            self.emit(s)
        for i in decodes:
            d = self.active[i]
            d.touched = True
            self.emit(d)

    def run_decode(self):
        decodes = [
            i for i, s in enumerate(self.active)
            if s.done and s.terminal is None
        ][:STEP_SLOTS]
        if not decodes:
            return
        packed = self.pack_cancels(len(decodes))
        step = self.batches + 1
        slots = []
        for i in decodes:
            d = self.active[i]
            assert d.count >= 1
            slots.append(("decode", d.id, d.last_pos))
            self.decodes.append((step, d.id, d.last_pos))
        slots += [("cancel", p[0].id, p[2]) for p in packed]
        self.call_step(slots)
        self.complete_packed(packed, step)
        for i in decodes:
            d = self.active[i]
            d.touched = True
            self.emit(d)

    # ---- loop helpers ----------------------------------------------------
    def drain(self):
        i = 0
        while i < len(self.active):
            s = self.active[i]
            if s.terminal is None:
                i += 1
                continue
            s = self.active[i]
            self.active[i] = self.active[-1]
            self.active.pop()
            if s.touched:
                self.pending_cancels.append((s, s.terminal, s.last_pos))
            else:
                self.complete(s, s.terminal)

    def admit(self):
        while len(self.active) < MAX_BATCH_SEQS and not self.pending_cancels:
            if not self.queue:
                break
            s = self.queue.popleft()
            if s.cancel:
                self.complete(s, ("cancel", 0))
                continue
            s.id = self.next_seq_id
            self.next_seq_id += 1
            s.last_pos = s.total - 1
            self.active.append(s)

    def purge(self, user, scope):
        removed = 0
        for k in list(self.parked):
            if k[0] == user:
                self.parked.pop(k)
                self.orphan_cancels.append((k[1], k[2]))
                removed += 1
        if scope:
            self.purged_scopes.append(scope)
        kept = []
        for s in self.active:
            if s.user == user:
                removed += 1
                if s.touched:
                    self.pending_cancels.append((s, ("cancel", 0), s.last_pos))
                else:
                    self.complete(s, ("cancel", 0))
            else:
                kept.append(s)
        self.active = kept
        if self.pending_cancels:
            self.execute_cancels()
        self.flush_orphan()
        return removed

    def flush_orphan(self):
        while self.orphan_cancels:
            chunk = self.orphan_cancels[:STEP_SLOTS]
            del self.orphan_cancels[:STEP_SLOTS]
            step = self.batches + 1
            slots = []
            for sid, pos in chunk:
                slots.append(("cancel", sid, pos))
                self.cancels.append((step, sid, pos))
            self.call_step(slots)

    def execute_cancels(self):
        while self.pending_cancels:
            chunk = self.pending_cancels[:STEP_SLOTS]
            del self.pending_cancels[:STEP_SLOTS]
            step = self.batches + 1
            slots = []
            for s, result, pos in chunk:
                slots.append(("cancel", s.id, pos))
                self.cancels.append((step, s.id, pos))
            self.call_step(slots)
            for s, result, pos in chunk:
                self.complete(s, result)

    def run_once(self):
        if self.purge_at is not None and self.batches == self.purge_at:
            user, scope, ack = self.purge_ack
            removed = self.purge(user, scope)
            self.purge_ack = ("acked", user, scope, ack, removed)
            self.purge_at = None
            if self.closed:
                return
        self.flush_orphan()
        if self.closed:
            return
        for s in self.active:
            if s.terminal is None and s.id in self.cancel_flag_ids:
                s.terminal = ("cancel", 0)
        self.drain()
        self.admit()
        if not self.active:
            if self.pending_cancels:
                self.execute_cancels()
                return
            if self.closed:
                return
            raise AssertionError("no active work")
        has_decode = any(s.done and s.terminal is None for s in self.active)
        has_prefill = any((not s.done) and s.terminal is None for s in self.active)
        if has_decode and has_prefill:
            self.run_mixed()
        elif has_decode:
            self.run_decode()
        else:
            self.run_prefill()


def run_model(m, max_loops=5000):
    for _ in range(max_loops):
        before = m.batches
        m.run_once()
        if m.arrival_at is not None and m.batches == m.arrival_at and not m.closed:
            m.queue.append(m.arrival)
            m.arrival = None
            m.arrival_at = None
            continue
        if m.cancel_at is not None and m.batches == m.cancel_at:
            m.cancel_flag_ids.add(m.cancel_seq)
            m.cancel_at = None
        if m.closed:
            return
        if not m.active and not m.pending_cancels and not m.orphan_cancels:
            if m.batches == before:
                raise AssertionError("stalled model")
            return
        if m.batches == before and m.active and all(
            s.terminal is not None for s in m.active
        ):
            continue
    raise AssertionError("model loop bound")


def attach_outcomes(m, total_expected):
    orig = m.complete

    def complete(s, result):
        orig(s, result)
        if len(m.outcomes) == total_expected:
            m.closed = True

    m.complete = complete


def scenario(*, patch=True, mutant=False, arrival=None, cancel_at=None,
             park=False, purge_all=False):
    parked = {}
    if park:
        parked[(99, 77, 77, 0x7777, None)] = None
    m = Model(patch=patch, mutant_release=mutant, parked=parked)
    jobs = [
        Seq(COLD, MAX_TOKENS, user=1 if purge_all else i + 1,
            scope=1 if purge_all else i + 1)
        for i in range(8)
    ]
    total = len(jobs) + (1 if arrival is not None else 0)
    attach_outcomes(m, total)
    for j in jobs:
        m.add_initial(j)
    if arrival is not None:
        a = Seq(arrival[0], arrival[1], user=9, scope=9,
                request_chunk=16, cancel=arrival[2])
        a.id = 9  # logical job id survives pre-admission cancellation
        a.progress = 1  # admitted after the original cohort's lease anchor
        m.schedule_arrival(793, a)
    if cancel_at is not None:
        m.schedule_cancel(cancel_at, 1)
    if park:
        m.schedule_purge(793, 99, 0x7777, "ack")
    if purge_all:
        m.schedule_purge(793, 1, 1, "ack")
    run_model(m)
    return m


def summary(name, m):
    staged = sum(g[3] for g in m.grants)
    print(f"{name}: batches={m.batches} grants={len(m.grants)} decodes={len(m.decodes)} "
          f"cancels={len(m.cancels)} staged_rows={staged} "
          f"outcomes={sorted(m.outcomes)}")
    return staged


def main():
    # Original H baseline (strongest ordinary competitor, no MB8 reserve).
    h = scenario(patch=False)
    summary("h_control", h)
    assert h.batches == 102 and len(h.grants) == 100 and len(h.decodes) == 1
    assert sorted(h.outcomes) == [(1, "length", 2, 102, 2)] + [
        (i, "deadline", 0, 100, 0) for i in range(2, 9)
    ]
    assert sum(g[3] for g in h.grants) == COLD

    # Original MB8 unchanged control.
    c = scenario()
    summary("mb8_control", c)
    assert c.batches == 802 and len(c.grants) == 800 and len(c.decodes) == 8
    assert sorted(c.outcomes) == [(i, "length", 2, 802, 2) for i in range(1, 9)]
    assert sum(g[3] for g in c.grants) == 8 * COLD
    assert [g[0] for g in c.grants if g[4] & 1][-8:] == list(range(793, 801))

    # Short / non-cold / pre-cancelled arrivals after held completion.
    short = scenario(arrival=(SHORT, 1, False))
    summary("arrival_short", short)
    assert short.batches == 858 and len(short.grants) == 857
    assert len(short.decodes) == 1 and len(short.cancels) == 9
    assert sorted(short.outcomes) == [(1, "length", 2, 795, 2)] + [
        (i, "deadline", 0, 794, 0) for i in range(2, 9)
    ] + [(9, "length", 1, 858, 1)]
    assert sum(g[3] for g in short.grants) == COLD + 7 * 99 * SOLO + SHORT
    assert short.decodes == [(794, 1, 409600)]
    assert (794, 9, 0, 16, 1) in short.stages
    assert (793, 1, 405504, 4096, 5, 1, 0) in short.grants
    assert short.cancels == [
        (794, i, 409599) for i in (2, 3, 8, 7, 6, 5, 4)
    ] + [(795, 1, 409601), (858, 9, 1024)]

    noncold = scenario(arrival=(SHORT + 16, 1, False))
    summary("arrival_non_cold", noncold)
    assert noncold.batches == 859 and len(noncold.grants) == 858
    assert sorted(noncold.outcomes) == [(1, "length", 2, 795, 2)] + [
        (i, "deadline", 0, 794, 0) for i in range(2, 9)
    ] + [(9, "length", 1, 859, 1)]
    assert sum(g[3] for g in noncold.grants) == COLD + 7 * 99 * SOLO + SHORT + 16
    assert noncold.cancels == [
        (794, i, 409599) for i in (2, 3, 8, 7, 6, 5, 4)
    ] + [(795, 1, 409601), (859, 9, 1040)]

    precancel = scenario(arrival=(SHORT, 1, True))
    summary("arrival_pre_cancelled", precancel)
    assert precancel.batches == 802 and len(precancel.grants) == 800
    assert sorted(precancel.outcomes) == [
        (i, "length", 2, 802, 2) for i in range(1, 9)
    ] + [(9, "cancel", 0, 793, 0)]
    assert sum(g[3] for g in precancel.grants) == 8 * COLD

    # Fresh cold arrival: reservation holds; held row waits 100 extra batches.
    fresh = scenario(arrival=(COLD, MAX_TOKENS, False))
    summary("arrival_fresh_cold", fresh)
    assert fresh.batches == 902 and len(fresh.grants) == 900
    assert len(fresh.decodes) == 9 and len(fresh.cancels) == 9
    assert sorted(fresh.outcomes) == [(i, "length", 2, 902, 2) for i in range(1, 10)]
    assert sum(g[3] for g in fresh.grants) == 9 * COLD
    assert [g[0] for g in fresh.grants if g[4] & 1][-9:] == [793] + list(range(893, 901))
    assert all(g[5] == 1 for g in fresh.grants if g[0] >= 893)
    assert fresh.cancels == [
        (902, i, 409601) for i in (1, 9, 8, 7, 6, 5, 4, 3, 2)
    ]

    # Cancellation before vs after the held row.
    cb = scenario(cancel_at=792)
    summary("cancel_before_held", cb)
    assert cb.batches == 801 and len(cb.grants) == 799
    assert sorted(cb.outcomes) == [(1, "cancel", 0, 793, 0)] + [
        (i, "length", 2, 801, 2) for i in range(2, 9)
    ]
    assert cb.cancels == [(793, 1, 409599)] + [
        (801, i, 409601) for i in (8, 7, 6, 5, 4, 3, 2)
    ]
    assert sum(g[3] for g in cb.grants) == 99 * SOLO + 7 * COLD

    ca = scenario(cancel_at=793)
    summary("cancel_after_held", ca)
    assert ca.batches == 802 and len(ca.grants) == 800
    assert sorted(ca.outcomes) == [(1, "cancel", 0, 794, 1)] + [
        (i, "length", 2, 802, 2) for i in range(2, 9)
    ]
    assert ca.cancels == [(794, 1, 409600)] + [
        (802, i, 409601) for i in (8, 7, 6, 5, 4, 3, 2)
    ]
    assert sum(g[3] for g in ca.grants) == 8 * COLD

    # Parked purge after held row: one orphan cancel; cohort untouched.
    pp = scenario(park=True)
    summary("purge_parked", pp)
    assert pp.batches == 803 and len(pp.grants) == 800
    assert sorted(pp.outcomes) == [(i, "length", 2, 803, 2) for i in range(1, 9)]
    assert pp.purge_ack == ("acked", 99, 0x7777, "ack", 1)
    assert pp.purged_scopes == [0x7777]
    assert pp.cancels == [(794, 77, 77)] + [
        (803, i, 409601) for i in (1, 8, 7, 6, 5, 4, 3, 2)
    ]

    # Active purge after held row empties the cohort; all callbacks report cancel.
    pa = scenario(purge_all=True)
    summary("purge_active", pa)
    assert pa.batches == 794 and len(pa.grants) == 793
    assert len(pa.decodes) == 0 and len(pa.cancels) == 8
    assert pa.purge_ack == ("acked", 1, 1, "ack", 8)
    assert pa.purged_scopes == [1]
    assert sorted(pa.outcomes) == [(1, "cancel", 0, 794, 1)] + [
        (i, "cancel", 0, 794, 0) for i in range(2, 9)
    ]
    assert pa.cancels[0] == (794, 1, 409600)
    assert all(c == (794, i, 409599) for i, c in zip(range(2, 9), pa.cancels[1:]))
    assert sum(g[3] for g in pa.grants) == COLD + 7 * 99 * SOLO

    # Negative mutant: wait guard disabled; early release refuses eight colds.
    mut = scenario(mutant=True, arrival=(COLD, MAX_TOKENS, False))
    summary("mutant_fresh_cold", mut)
    assert mut.batches == 795 and len(mut.grants) == 793
    assert len(mut.decodes) == 1 and len(mut.cancels) == 8
    assert sorted(mut.outcomes) == [(1, "length", 2, 795, 2)] + [
        (i, "deadline", 0, 794, 0) for i in range(2, 9)
    ] + [(9, "deadline", 0, 793, 0)]
    assert sum(g[3] for g in mut.grants) == COLD + 7 * 99 * SOLO
    assert mut.cancels == [
        (794, i, 409599) for i in (2, 3, 8, 7, 6, 5, 4)
    ] + [(795, 1, 409601)]
    assert sum(1 for o in fresh.outcomes if o[1] == "length") == 9
    assert sum(1 for o in mut.outcomes if o[1] == "deadline") == 8

    # Direct release / empty-cohort / YOCO seam mirrors the Rust unit test.
    held = Seq(COLD, 2)
    held.offset = COLD
    open_cold = Seq(COLD, 2)
    open_cold.progress = 77
    held.progress = 33
    short_row = Seq(SHORT, 2)
    short_row.progress = 88
    yoco_row = Seq(COLD, 2)
    yoco_row.progress = 99
    yoco_row.yoco = True
    assert Model.cohort_reserved([]) is False
    assert Model.release_held([], False) is False
    assert Model.cohort_reserved([held, open_cold]) is True
    assert Model.release_held([held, open_cold], False) is False and not held.done
    assert (held.progress, open_cold.progress) == (33, 77)
    assert Model.cohort_reserved([held, short_row]) is False
    assert Model.release_held([held, short_row], False) is True
    assert held.done and not short_row.done and short_row.progress == 88
    held_y = Seq(COLD, 2)
    held_y.offset = COLD
    held_y.progress = 44
    assert Model.cohort_reserved([held_y, yoco_row]) is False
    assert Model.release_held([held_y, yoco_row], False) is True
    assert held_y.done and not yoco_row.done and held_y.progress == 44
    held2, held3 = Seq(COLD, 2), Seq(COLD, 2)
    held2.offset = held3.offset = COLD
    assert Model.release_held([held2, held3], False) is True
    assert Model.release_held([held2, held3], False) is False
    held_m, open_m = Seq(COLD, 2), Seq(COLD, 2)
    held_m.offset = COLD
    open_m.progress = 55
    assert Model.release_held([held_m, open_m], True) is True
    assert held_m.done and not open_m.done and open_m.progress == 55
    print("direct_release: empty=false wait=hold short=release yoco=release "
          "held_only=once mutant=release_early progress_unchanged")

    # Integer expiry boundary + orphan cancel mirror (ttl=100, now=250).
    ttl, now = 100, 250
    parked = {91: 50, 92: 200, 93: 150}  # key -> last_used
    expired = sorted(k for k, last in parked.items() if now - last >= ttl)
    kept = sorted(k for k, last in parked.items() if now - last < ttl)
    orphans = [(91, 91), (93, 93)]
    assert expired == [91, 93] and kept == [92]
    assert sorted((k, k) for k in expired) == orphans
    sent = orphans[:STEP_SLOTS]
    assert sent == orphans and len(orphans) <= STEP_SLOTS
    assert sorted(k for k, last in parked.items() if now - last >= ttl) == expired
    print(f"direct_expiry: ttl={ttl} now={now} expired={expired} kept={kept} "
          f"orphan_step=1 slots={len(sent)} no_stage=true")
    print("OK")


if __name__ == "__main__":
    main()
