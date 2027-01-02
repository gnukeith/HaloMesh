#!/usr/bin/env python3
"""mb8 executable model of H's pure/mixed dispatch decisions.

Mirrors reference-v8/control-plane/src/ffi.rs (choose_prefill, planned_chunk,
cohort_finish_reserved, release_finished_cohort, choose_prefill_reserved,
run_prefill_batch, run_mixed_batch, adaptive_chunk) and src/scheduler.rs
(MixedBudget::grant, DecodeWindow). Integer nanoseconds for every decision and
microsecond EMA exactly like H's Duration::as_micros(). No float in any
decision. No engine, no rates, no speed claim.

usage: python3 -B model.py
"""
from collections import deque

COLD_PREFILL = 409_600
SHORT_PREFILL = 1_024
RING = 8_192
SOLO = 4_096
MIN_CHUNK = 16
MAX_CHUNK = 512
INLINE = 256
MIXED_FIXED_US = 2_000
FLOOR = 400
WINDOW = 10_000_000_000          # 10 s in ns
MIXED_GAP = 250_000_000          # 250 ms in ns
MIN_PREFILL_US = 10
STEP_BUDGET_US = 120_000
DECODE_STEP_US = 70_400
PREFILL_US_PER_TOK = 1_390
US = 1_000                       # ns per us
PURE_CALL_US = 24_576            # synthetic pure step duration
DECODE_CALL_US = 10_000          # synthetic decode step duration
HEAD_WIDTH = 5_120
HEAD_LOGIT_BYTES = 128 << 20
HEAD_CHUNK_ROWS = 256


def ema_update(previous, sample):
    return (previous * 9 + sample) // 10


def prefill_chunk_budget(headroom_us, per_tok, min_chunk, max_chunk, remaining):
    cost = per_tok if per_tok >= MIN_PREFILL_US else MIN_PREFILL_US
    raw = headroom_us // cost
    cap = remaining if remaining < max_chunk else max_chunk
    if raw >= cap:
        return cap
    floor = 1 if min_chunk == 0 else min_chunk
    if raw >= floor:
        return raw
    return floor if floor < cap else cap


class Window:
    """DecodeWindow (scheduler.rs:660-726)."""

    def __init__(self):
        self.step = 0
        self.times = deque()

    def begin_step(self, step):
        if self.step + 1 != step:
            self.times.clear()
        self.step = step

    def record(self, at, count):
        on_time = (len(self.times) < FLOOR or at - self.times[0] <= WINDOW) and (
            not self.times or at - self.times[-1] <= MIXED_GAP
        )
        count = min(count, FLOOR)
        expired = max(0, len(self.times) + count - FLOOR)
        for _ in range(expired):
            self.times.popleft()
        for _ in range(count):
            self.times.append(at)
        return on_time

    def slack(self, now, minimum, reserve, interrupt):
        missing = FLOOR - len(self.times)
        if missing == 0 or (interrupt and self.times):
            limit = MIXED_GAP
        else:
            limit = WINDOW // FLOOR
        if self.times:
            limit = max(0, limit - (now - self.times[-1]))

        def deadline(elapsed, j):
            left = max(0, WINDOW - elapsed)
            left = max(0, left - minimum * j)
            return max(0, left - reserve * min(j, 2))

        if missing > 0 and self.times:
            elapsed = (now - self.times[0]) + WINDOW // FLOOR
            limit = min(limit, deadline(elapsed, missing - 1))
        for i, at in enumerate(self.times):
            limit = min(limit, deadline(now - at, missing + i))
        return limit


class Seq:
    def __init__(self, seq_id, total, max_tokens, request_chunk=512):
        self.seq_id = seq_id
        self.total = total
        self.offset = 0
        self.max_tokens = max_tokens
        self.request_chunk = request_chunk
        self.done = False
        self.mixed = False
        self.yoco = False
        self.terminal = None
        self.progress_at = 0
        self.window = Window()
        self.tool_reserved = True
        self.count = 0
        self.touched = False
        self.resumed = False


class Worker:
    def __init__(self, patch):
        self.patch = patch
        self.active = []
        self.cursor = 1
        self.step_id = 1
        self.row_ema = PREFILL_US_PER_TOK
        self.decode_ema = DECODE_STEP_US
        self.now = 0
        self.solo_chunk = SOLO
        self.engine_steps = 0
        self.first_token = {}
        self.rows_refused = 0
        self.prefills = []
        self.emitted = {}
        self.refusals = 0
        self.pure_steps = 0
        self.decode_steps = 0
        self.mixed_steps = 0

    # ---- shipped selection -------------------------------------------------
    def prefill_key(self, index, seq, has_decode, prioritize_short):
        remaining = seq.total - seq.offset
        if has_decode:
            priority = (prioritize_short and seq.total > SHORT_PREFILL, 0)
        else:
            priority = (seq.offset == 0, remaining)
        return (not seq.yoco, priority, seq.seq_id < self.cursor, seq.seq_id, index)

    def choose_prefill(self, has_decode, cold=None):
        prioritize_short = cold is not None and self.active[cold].offset > 0
        best = None
        for index, seq in enumerate(self.active):
            if seq.done or seq.terminal is not None:
                continue
            key = self.prefill_key(index, seq, has_decode, prioritize_short)
            if best is None or key < best[0]:
                best = (key, index)
        return None if best is None else best[1]

    def oldest_cold(self):
        best = None
        for index, seq in enumerate(self.active):
            if seq.total >= COLD_PREFILL and not seq.done and seq.terminal is None:
                if best is None or seq.progress_at < self.active[best].progress_at:
                    best = index
        return best

    # ---- chunk math (planned_chunk) ---------------------------------------
    def budget_chunk(self, remaining):
        headroom = max(0, STEP_BUDGET_US - self.decode_ema)
        budgeted = prefill_chunk_budget(
            headroom, self.row_ema, MIN_CHUNK, MAX_CHUNK, remaining
        )
        floor = min(remaining, MIN_CHUNK)
        chunk = min(max(budgeted, floor), MAX_CHUNK)
        if chunk < remaining and remaining <= MAX_CHUNK and remaining - chunk < MIN_CHUNK:
            return remaining
        return chunk

    def planned_chunk(self, seq, has_decode):
        remaining = seq.total - seq.offset
        full_chunk = (not has_decode) and (not seq.mixed)
        if full_chunk or seq.yoco:
            if self.solo_chunk > SOLO and remaining > SOLO and remaining < SOLO + SOLO // 2:
                cap = SOLO
            else:
                cap = self.solo_chunk
            chunk = remaining
        else:
            cap = min(self.budget_chunk(remaining), max(seq.request_chunk, 1))
            chunk = remaining
        return max(min(chunk, cap), 1)

    # ---- mb8 reserve -------------------------------------------------------
    def cohort_finish_reserved(self):
        unfinished = 0
        for seq in self.active:
            if seq.done:
                if seq.terminal is None:
                    return False
                continue
            if seq.terminal is not None:
                continue
            if seq.total < COLD_PREFILL or seq.mixed or seq.yoco:
                return False
            unfinished += 1
        return unfinished >= 2

    def release_finished_cohort(self):
        def held(seq):
            return (not seq.done) and seq.terminal is None and seq.offset >= seq.total

        any_held = any(held(s) for s in self.active)
        if not any_held:
            return False
        rows_left = any(
            (not s.done) and s.terminal is None and s.offset < s.total
            for s in self.active
        )
        if rows_left and self.cohort_finish_reserved():
            return False
        for seq in self.active:
            if held(seq):
                seq.done = True
        return True

    def choose_prefill_reserved(self, has_decode, reserve):
        if not reserve:
            return self.choose_prefill(has_decode, None)

        def pick(avoid_finish):
            best = None
            for index, seq in enumerate(self.active):
                if seq.done or seq.terminal is not None or seq.offset >= seq.total:
                    continue
                if avoid_finish and seq.offset + self.planned_chunk(seq, has_decode) >= seq.total:
                    continue
                key = self.prefill_key(index, seq, has_decode, False)
                if best is None or key < best[0]:
                    best = (key, index)
            return None if best is None else best[1]

        return pick(True) if pick(True) is not None else pick(False)

    # ---- mixed gate --------------------------------------------------------
    def grant(self, histories, now, age, reserve, other, cap_in):
        n = len(histories)
        cap = min(cap_in, MAX_CHUNK, max(0, RING - n))
        if n == 0 or cap == 0 or self.row_ema == 0:
            return None
        row = self.row_ema * US
        decode = self.decode_ema * US
        fixed = decode + MIXED_FIXED_US * US + row * n
        minimum = fixed + row * MIN_CHUNK
        tool = min(fixed + row * MAX_CHUNK, STEP_BUDGET_US * US) if reserve else minimum
        extra = tool - minimum
        if minimum * FLOOR + 2 * extra > WINDOW or minimum + tool > MIXED_GAP:
            return None
        limit = min(STEP_BUDGET_US * US, max(0, MIXED_GAP - age))
        if other:
            limit = max(0, limit - minimum)
        elif reserve:
            limit = min(limit, MIXED_GAP - tool)
        for window in histories:
            limit = min(limit, window.slack(now, minimum, extra, other))
        rows = min(max(0, limit - fixed) // row, cap)
        return rows if rows >= min(cap, MIN_CHUNK) else None

    def adaptive_chunk(self, decodes, cold, chosen, now, cap_in):
        age = now - self.active[cold].progress_at

        def grant(index):
            seq = self.active[index]
            remaining = seq.total - seq.offset
            cap = min(cap_in, seq.request_chunk, remaining)
            if cap < min(remaining, MIN_CHUNK):
                return None
            rows = self.grant(
                [self.active[i].window for i in decodes],
                now,
                age,
                index == cold and self.active[cold].tool_reserved,
                index != cold,
                cap,
            )
            return None if rows is None else (index, rows)

        if chosen != cold and self.active[cold].offset > 0:
            other = grant(chosen)
            if other is not None:
                return other
        return grant(cold)

    # ---- dispatch ----------------------------------------------------------
    def emit(self, seq, slot_index):
        if seq.seq_id not in self.first_token:
            self.first_token[seq.seq_id] = self.engine_steps
        seq.count += 1
        seq.touched = True
        self.emitted[seq.seq_id] = self.emitted.get(seq.seq_id, 0) + 1
        if seq.count >= seq.max_tokens:
            seq.terminal = ("budget", seq.count)

    def step_pure(self):
        if self.patch and self.release_finished_cohort():
            return
        has_decode = any(s.done and s.terminal is None for s in self.active)
        reserve = (not has_decode) and self.patch and self.cohort_finish_reserved()
        chosen = self.choose_prefill_reserved(has_decode, reserve)
        if chosen is None:
            return
        seq = self.active[chosen]
        self.cursor = max((seq.seq_id + 1) % (1 << 32), 1)
        full_chunk = (not has_decode) and (not seq.mixed)
        if has_decode:
            seq.mixed = True
        remaining = seq.total - seq.offset
        can_yoco = seq.yoco or (
            full_chunk
            and seq.terminal is None
            and (not seq.resumed or remaining > 128)
            and (len(self.active) == 1 or remaining <= self.solo_chunk)
        )
        chunk = self.planned_chunk(seq, has_decode)
        last = seq.offset + chunk == seq.total
        self.prefills.append((seq.seq_id, seq.offset, chunk, last))
        self.pure_steps += 1
        self.engine_steps += 1
        self.now += PURE_CALL_US * US
        elapsed_us = PURE_CALL_US
        if chunk >= 16 and elapsed_us > 0:
            sample = min(max(elapsed_us // chunk, MIN_PREFILL_US), 20_000)
            self.row_ema = ema_update(self.row_ema, sample)
        self.step_id += 1
        seq.offset += chunk
        if last:
            seq.done = not (self.patch and self.cohort_finish_reserved())
            seq.yoco = False
            self.emit(seq, 0)
        elif can_yoco:
            seq.yoco = True

    def step_mixed(self):
        cold = self.oldest_cold()
        chosen = self.choose_prefill(True, cold)
        if chosen is None:
            return
        decodes = [
            i
            for i, s in enumerate(self.active)
            if i != chosen and s.done and s.terminal is None
        ]
        if not decodes:
            return
        if self.active[chosen].yoco:
            cold = None
        if cold is None:
            # No cold prefill left: the shipped non-adaptive mixed branch
            # dispatches the chosen prefill with a latency-budgeted chunk.
            seq = self.active[chosen]
            self.cursor = max((seq.seq_id + 1) % (1 << 32), 1)
            seq.mixed = True
            remaining = seq.total - seq.offset
            ring_cap = max(1, RING - len(decodes))
            cap = min(
                self.budget_chunk(min(remaining, ring_cap)), max(seq.request_chunk, 1)
            )
            rows = max(min(remaining, cap), 1)
            last = seq.offset + rows == seq.total
            self.prefills.append((seq.seq_id, seq.offset, rows, last))
            self.mixed_steps += 1
            self.engine_steps += 1
            elapsed = self.decode_ema + MIXED_FIXED_US + self.row_ema * (rows + len(decodes))
            self.now += elapsed * US
            if rows >= 16:
                marginal = max(0, elapsed - self.decode_ema)
                if marginal > 0:
                    sample = min(max(marginal // rows, MIN_PREFILL_US), 20_000)
                    self.row_ema = ema_update(self.row_ema, sample)
            self.step_id += 1
            seq.offset += rows
            if last:
                seq.done = True
                seq.yoco = False
                self.emit(seq, 0)
            for i in decodes:
                self.emit(self.active[i], 1)
            return
        for i in decodes:
            self.active[i].window.begin_step(self.step_id)
        grant = self.adaptive_chunk(decodes, cold, chosen, MAX_CHUNK, self.now)
        if grant is None:
            self.active[cold].terminal = ("deadline", 0)
            self.refusals += 1
            self.rows_refused += self.active[cold].offset
            return
        self.mixed_steps += 1
        self.engine_steps += 1
        index, rows = grant
        seq = self.active[index]
        self.cursor = max((seq.seq_id + 1) % (1 << 32), 1)
        seq.mixed = True
        last = seq.offset + rows == seq.total
        self.prefills.append((seq.seq_id, seq.offset, rows, last))
        self.now += (self.decode_ema + MIXED_FIXED_US + self.row_ema * (rows + len(decodes))) * US
        self.step_id += 1
        self.active[cold].progress_at = self.now
        seq.offset += rows
        if last:
            seq.done = True
            seq.yoco = False
            self.emit(seq, 0)
        for i in decodes:
            self.emit(self.active[i], 1)

    def step_decode(self):
        decoders = [s for s in self.active if s.done and s.terminal is None]
        if not decoders:
            return
        self.decode_steps += 1
        self.engine_steps += 1
        self.now += DECODE_CALL_US * US
        self.decode_ema = ema_update(self.decode_ema, DECODE_CALL_US)
        self.step_id += 1
        for seq in decoders:
            self.emit(seq, 0)

    def run(self, jobs, limit=None, late=None):
        queue = deque(jobs)
        outcomes = []
        steps = 0
        while True:
            if limit is not None and self.engine_steps >= limit:
                return outcomes, "censored"
            steps += 1
            if steps > 2_000_000:
                raise AssertionError("model did not drain")
            for seq in self.active:
                if seq.terminal is None and getattr(seq, "cancelled", False):
                    seq.terminal = ("cancel", 0)
            keep = []
            for seq in self.active:
                if seq.terminal is None:
                    keep.append(seq)
                else:
                    outcomes.append((seq.seq_id,) + seq.terminal)
            self.active = keep
            if late is not None and self.engine_steps == late[1]:
                queue.append(late[0])
            while queue and len(self.active) < 64:
                seq = queue.popleft()
                seq.progress_at = 0
                self.active.append(seq)
            if not self.active:
                return outcomes, "drained"
            has_decode = any(s.done and s.terminal is None for s in self.active)
            has_prefill = any((not s.done) and s.terminal is None for s in self.active)
            if has_decode and has_prefill:
                self.step_mixed()
            elif has_decode:
                self.step_decode()
            else:
                self.step_pure()


def cohort(specs):
    return [Seq(i + 1, total, max_tokens) for i, (total, max_tokens) in enumerate(specs)]


COLD8 = [(COLD_PREFILL, 8_192)] * 8
COLD8_SHORT = [(COLD_PREFILL, 8_192)] * 8 + [(SHORT_PREFILL, 4)]


def report(name, outcomes, status, worker):
    outcomes = sorted(outcomes)
    print(f"{name}: status={status} pure={worker.pure_steps} decode={worker.decode_steps} "
          f"mixed={worker.mixed_steps} refusals={worker.refusals} prefills={len(worker.prefills)}")
    print(f"  outcomes={outcomes}")
    print(f"  emitted={sorted(worker.emitted.items())}")
    print(f"  first_token_engine_step={sorted(worker.first_token.items())}")
    print(f"  rows_consumed_by_refused_sequences={worker.rows_refused}")
    return outcomes


def head_chunk(row, total, width=HEAD_WIDTH):
    """V runtime_internal.hpp head_chunk()."""
    if row >= total or not width or total > 8_192:
        return (0, 0)
    cap = min(HEAD_CHUNK_ROWS, HEAD_LOGIT_BYTES // (width * 4))
    if not cap:
        return (0, 0)
    chunks = (total + cap - 1) // cap
    rows = (total + chunks - 1) // chunks
    first = row // rows * rows
    return (first, min(rows, total - first))


def projection_entry(rows):
    """V forward.cpp linear_bf16_to_bf16: rows == 1 -> GEMV, else GEMM."""
    return "gemv" if rows == 1 else "gemm"


def tail(cap):
    """H full_chunk branch including the large-ring balancing exception."""
    left = COLD_PREFILL
    for grants in range(1, COLD_PREFILL // 512 + 1):
        take = SOLO if (cap > SOLO and SOLO < left < 6_144) else cap
        if left <= take:
            return grants, left
        left -= take
    raise AssertionError("unbounded chunk sequence")


def main():
    print("== control 1 · all-success: eight simultaneous 409,600-token prompts ==")
    ref = Worker(patch=False)
    out, status = ref.run(cohort(COLD8))
    ref_out = report("reference", out, status, ref)
    mb8 = Worker(patch=True)
    out, status = mb8.run(cohort(COLD8))
    mb8_out = report("mb8", out, status, mb8)
    assert len(ref_out) == 8 and sum(1 for o in ref_out if o[1] == "deadline") == 7
    assert ref_out[0] == (1, "budget", 8_192)
    assert len(mb8_out) == 8 and all(o[1] == "budget" and o[2] == 8_192 for o in mb8_out)
    assert len(ref.prefills) == 100 and len(mb8.prefills) == 800
    # The reserve only reorders: every sequence still receives the shipped grants.
    per_seq = {}
    for seq_id, pos, chunk, last in mb8.prefills:
        per_seq.setdefault(seq_id, []).append((pos, chunk, last))
    for seq_id, rows in per_seq.items():
        assert len(rows) == 100, (seq_id, len(rows))
        for i, (pos, chunk, last) in enumerate(rows):
            assert (pos, chunk) == (4_096 * i, 4_096)
            assert last == (i == 99)
    print("  every sequence received the shipped 100 x 4096 grant sequence")

    print("== control 2 · all-loss: one non-cold admission ==")
    ref2 = Worker(patch=False)
    out, status = ref2.run(cohort(COLD8_SHORT))
    ref2_out = report("reference", out, status, ref2)
    mb82 = Worker(patch=True)
    out, status = mb82.run(cohort(COLD8_SHORT))
    mb82_out = report("mb8", out, status, mb82)
    assert ref2_out == mb82_out
    assert sum(1 for o in mb82_out if o[1] == "deadline") == 8
    assert len(mb82.prefills) == 1
    print("  the reserve never engaged and the shipped outcome is unchanged")

    print("== control 4 · exposure: a late non-cold arrival abandons the reserve ==")
    mb84 = Worker(patch=True)
    out, status = mb84.run(
        cohort(COLD8), late=(Seq(9, SHORT_PREFILL, 4), 400)
    )
    out4 = report("mb8", out, status, mb84)
    ref84 = Worker(patch=False)
    out, status = ref84.run(cohort(COLD8), late=(Seq(9, SHORT_PREFILL, 4), 400))
    ref84_out = report("reference", out, status, ref84)
    assert sum(1 for o in out4 if o[1] == "deadline") == 7
    assert (1, "budget", 8_192) in out4 and (9, "budget", 4) in out4
    assert sum(1 for o in ref84_out if o[1] == "deadline") == 7
    assert mb84.rows_refused == 301 * 4_096
    assert ref84.rows_refused == 0
    print("  the outcome equals the reference, but the seven refused sequences "
          "already consumed %d rows the reference never spent" % mb84.rows_refused)

    print("== control 3 · censored: observation stops after 900 steps ==")
    mb83 = Worker(patch=True)
    out, status = mb83.run(cohort(COLD8), limit=900)
    report("mb8", out, status, mb83)
    assert status == "censored" and not out
    assert len(mb83.prefills) == 800
    assert mb83.refusals == 0
    print("  no deadline refusal, no completion claimed, 800 grants already spent")

    print("== disproof · a single joint finish step changes the emitting head ==")
    solo_rows = 1
    joint_rows = 8
    print("  reference final chunk: head_rows=%d head_chunk=%s entry=%s"
          % (solo_rows, head_chunk(0, solo_rows), projection_entry(head_chunk(0, solo_rows)[1])))
    print("  joint finish (M=8):    head_rows=%d head_chunk=%s entry=%s"
          % (joint_rows, head_chunk(0, joint_rows), projection_entry(head_chunk(0, joint_rows)[1])))
    assert projection_entry(head_chunk(0, solo_rows)[1]) == "gemv"
    assert projection_entry(head_chunk(0, joint_rows)[1]) == "gemm"
    assert head_chunk(0, solo_rows) != head_chunk(0, joint_rows)
    # The ring also forbids the joint finish at the reference chunk size.
    assert 8 * 4_096 > RING
    fits = [(cap, *tail(cap)) for cap in range(512, RING + 1)]
    fit = [(cap, grants, t) for cap, grants, t in fits if t * 8 <= RING]
    assert all(0 < t <= 1_024 for _, _, t in fit)
    print("  ring: 8 x 4096 = %d > %d, so the reference tail cannot be joint"
          % (8 * 4_096, RING))
    print("  caps whose tail fits a joint finish: %d of %d, max tail %d, "
          "fewest grants %s" % (len(fit), len(fits), max(t for _, _, t in fit),
                                min((g, c, t) for c, g, t in fit)))
    print("  every fitting cap changes the pure chunk size, so none is head-neutral")
    print("OK")


if __name__ == "__main__":
    main()
