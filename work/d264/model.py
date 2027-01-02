#!/usr/bin/env python3
"""D264 independent source-derived integer event model for the d221c fixture.

Arms: H, D172, D221B (Q/d221c/d221_policy.patch). No wall clock, no randomness.
All times are integer microseconds. The model follows H src/ffi.rs and
src/scheduler.rs plus the two patches, including the worker loop order:

  controls -> orphan_cancels flush -> expire_parked -> closed/broken ->
  cancel flags -> drain_terminals -> admit_pending -> batch step

The parked helper (seq 1, last_pos 15) completes and parks at 10,000 us with
last_used=10,000. expire_parked removes it at the first loop top where
now - 10,000 >= session_ttl, drops its lease and ENQUEUES an orphan cancel.
Because expire_parked follows the orphan flush, a TTL orphan is sent at the
NEXT loop top as a standalone cancel step. PurgeUser removes the parked entry
inside control handling and flushes its orphan in the same loop top.
"""
import argparse
import bisect
import json

FLOOR = 400
WINDOW = 10_000_000
GAP = 250_000
CHUNK_MIN = 16
CHUNK_MAX = 512
FIXED_US = 2_000
COLD_PREFILL = 409_600
WARM = COLD_PREFILL - 128
LIMIT = 8_192
CANCEL_US = 25_000
STEP_US = 120_000
ENGINE_STEP_MAX = 12_000
PURGE_US = 1_010_000


def ema_update(prev, sample):
    return (9 * prev + sample) // 10


class WindowH:
    def __init__(self):
        self.step = 0
        self.times = []

    def begin_step(self, step):
        if self.step + 1 != step:
            self.times = []
        self.step = step

    def record(self, at, count):
        on_time = (len(self.times) < FLOOR or at - self.times[0] <= WINDOW) and (
            not self.times or at - self.times[-1] <= GAP
        )
        count = min(count, FLOOR)
        expired = max(0, len(self.times) + count - FLOOR)
        if expired:
            del self.times[:expired]
        self.times.extend([at] * count)
        return on_time

    def slack(self, now, minimum, reserve, interrupt):
        missing = FLOOR - len(self.times)
        if missing == 0 or (interrupt and self.times):
            limit = GAP
        else:
            limit = WINDOW // FLOOR
        if self.times:
            limit = max(0, limit - (now - self.times[-1]))

        def deadline(elapsed, j):
            left = max(0, WINDOW - elapsed)
            left = max(0, left - minimum * j)
            left = max(0, left - reserve * min(2, j))
            return left

        if missing > 0 and self.times:
            elapsed = now - self.times[0] + WINDOW // FLOOR
            limit = min(limit, deadline(elapsed, missing - 1))
        for i, at in enumerate(self.times):
            limit = min(limit, deadline(now - at, missing + i))
        return limit


class WindowD:
    def __init__(self):
        self.times = []

    def is_full(self):
        return len(self.times) >= FLOOR

    def record(self, at, count):
        if self.times:
            first = self.times[0]
            age = at - first
            if len(self.times) < FLOOR:
                floor_ok = age < WINDOW
            elif age < WINDOW:
                floor_ok = True
            elif age == WINDOW:
                oldest = sum(1 for t in self.times if t == first)
                floor_ok = min(count, FLOOR) >= oldest
            else:
                floor_ok = False
        else:
            floor_ok = True
        gap_ok = not self.times or at - self.times[-1] <= GAP
        count = min(count, FLOOR)
        expired = max(0, len(self.times) + count - FLOOR)
        if expired:
            del self.times[:expired]
        self.times.extend([at] * count)
        return gap_ok and floor_ok

    def slack(self, now, minimum, reserve, interrupt):
        missing = FLOOR - len(self.times)
        base = GAP if (missing == 0 or (interrupt and self.times)) else WINDOW // FLOOR
        if self.times:
            last = self.times[-1]
            if missing > 0 and not interrupt:
                first = self.times[0]
                ideal_next = first + base * len(self.times)
                allow = max(0, ideal_next - now)
                pace = min(allow, base)
                floor = min(minimum, base)
                limit = max(pace, floor)
            else:
                limit = max(0, base - (now - last))
        else:
            limit = base

        def deadline(elapsed, j):
            left = max(0, WINDOW - elapsed)
            left = max(0, left - minimum * j)
            left = max(0, left - reserve * min(2, j))
            return left

        if missing > 0 and self.times:
            elapsed = now - self.times[0] + WINDOW // FLOOR
            limit = min(limit, deadline(elapsed, missing - 1))
        for i, at in enumerate(self.times):
            limit = min(limit, deadline(now - at, missing + i))
        return limit


def mixed_grant(histories, now, age, reserve, other, decode, row, remaining,
                request_cap=512, step_us=STEP_US):
    n = len(histories)
    if n == 0 or row == 0:
        return None
    cap = min(CHUNK_MAX, request_cap, remaining, 8192 - n)
    if cap < min(remaining, CHUNK_MIN):
        return None
    fixed = decode + FIXED_US + n * row
    minimum = fixed + CHUNK_MIN * row
    tool = min(fixed + CHUNK_MAX * row, step_us) if reserve else minimum
    extra = max(0, tool - minimum)
    if minimum * FLOOR + extra * 2 > WINDOW or minimum + tool > GAP:
        return None
    limit = min(step_us, max(0, GAP - age))
    if other:
        limit = max(0, limit - minimum)
    elif reserve:
        limit = min(limit, GAP - tool)
    for w in histories:
        limit = min(limit, w.slack(now, minimum, extra, other))
    rows = min(max(0, limit - fixed) // row, cap)
    if rows >= min(cap, CHUNK_MIN):
        return rows
    return None


def audit_stream(times, done):
    if not times:
        return dict(min=0, bad=0, p99=0, worst_gap=0, starts=0)
    ns = [t * 1_000 for t in times]
    width = 10_000_000_000
    last = done * 1_000 - width
    if ns[0] > last:
        gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
        worst = max(gaps) if gaps else 0
        worst = max(worst, done - times[-1])
        return dict(min=len(ns), bad=0, p99=worst, worst_gap=worst, starts=0)
    starts = sorted({ns[0], last} | {t + 1 for t in ns if t < last})
    vals = [
        bisect.bisect_left(ns, s + width) - bisect.bisect_left(ns, s)
        for s in starts
        if ns[0] <= s <= last
    ]
    gaps = sorted(times[i + 1] - times[i] for i in range(len(times) - 1))
    p99 = gaps[(99 * len(gaps) + 99) // 100 - 1] if gaps else 0
    worst = max(gaps[-1] if gaps else 0, done - times[-1])
    return dict(min=min(vals), bad=sum(1 for v in vals if v < FLOOR),
                p99=p99, worst_gap=worst, starts=len(vals))


class Seq:
    def __init__(self, arm, seq_id, input_len, prefix, total, max_tokens,
                 session_park=False):
        self.arm = arm
        self.seq_id = seq_id
        self.user_id = seq_id
        self.input_len = input_len
        self.prefix_tokens = prefix
        self.total = total
        self.max_tokens = max_tokens
        self.session_park = session_park
        self.prefill_offset = 0
        self.prefill_done = False
        self.prefill_mixed = False
        self.prefill_yoco = False
        self.resumed = False
        self.gen_start = input_len
        self.last_pos = self.gen_start - 1
        self.count = 0
        self.emitted = 0
        self.first_token = None
        self.times = []
        self.window = WindowH() if arm == "H" else WindowD()
        self.terminal = None  # "Length" or "Rejected"
        self.terminal_reason = None
        self.touched_engine = True
        self.progress_at = None
        self.tool_reserved = True
        self.lease_held = True
        self.lease_name = f"lease{seq_id}"
        self.pending = False
        self.done_at = None
        self.parked = False
        self.park_time = None
        self.first_cold_progress = None

    def emit(self, at, count=1):
        if self.terminal is not None:
            return True
        count = min(count, self.max_tokens - self.emitted)
        if count <= 0:
            return True
        if self.first_token is None:
            self.first_token = at
        self.times.extend([at] * count)
        self.emitted += count
        self.count += count
        self.last_pos = self.gen_start + self.emitted - 1
        if self.emitted >= self.max_tokens:
            self.terminal = "Length"
        return True


class Sim:
    def __init__(self, arm, decode, case):
        assert arm in ("H", "D172", "D221B")
        assert case in ("Purge", "Expiry", "NoGap")
        self.arm = arm
        self.decode = decode
        self.case = case
        self.now = 0
        self.next_step_id = 1
        self.steps = []
        self.events = []
        self.ema_row = 250
        self.ema_decode = decode
        self.engine_row = 250
        self.active = []
        self.queue = []
        self.pending = []
        self.parked = None
        self.orphan_cancels = []
        self.orphan_enqueues = []
        self.orphan_flushes = []
        self.completed = {}
        self.closed = False
        self.purge_queued = False
        self.purge_processed = False
        self.failed_purge = False
        self.step3_arrival_pushed = False
        self.old_assert_mismatch = None
        self.old_assert_mismatches = []
        self.expiry_release_time = None
        self.expiry_enqueue_time = None
        self.expiry_flush_step = None
        self.purge_release_time = None
        self.purge_flush_step = None
        self.first_cold_admit = None
        self.first_cold_grant = None
        self.first_cold_progress = None
        self.cold_grants = []
        self.cold_refusal = None
        self.cold_completion = None
        self.lease_releases = []
        self.cancel_steps = []
        self.window_violations = []
        self.session_ttl = 1_000_000 if case == "Expiry" else 60_000_000
        self.max_grant_age = 0
        self.max_mixed_end_age = 0
        self.on_time_failures = 0
        self._setup()

    def _setup(self):
        # Jobs 1,2,3 are queued at t=0. Job 4 is pushed by the mock at end of
        # engine step 3 with admitted_at stamped to that logical time.
        for sid, inp, pref, total, max_tok, park in (
            (1, 15, 0, 15, 1, True),
            (2, COLD_PREFILL, WARM, 128, LIMIT, False),
            (3, COLD_PREFILL, WARM, 128, LIMIT, False),
        ):
            self.queue.append(dict(seq=Seq(self.arm, sid, inp, pref, total,
                                           max_tok, park),
                                   arrival=0, admitted_at=0))
        self.job4 = dict(seq=None, arrival=86_200, admitted_at=86_200)

    def _log(self, kind, **kw):
        e = dict(kind=kind, time=self.now)
        e.update(kw)
        self.events.append(e)

    def _release_lease(self, name, why):
        if name not in self.lease_releases:
            self.lease_releases.append(name)
            self._log("lease_release", lease=name, why=why)

    def _expire_parked(self):
        if self.parked is not None and self.now - self.parked["last_used"] >= self.session_ttl:
            entry = self.parked
            self.parked = None
            self._release_lease(entry["lease"], "ttl_expiry")
            self.orphan_cancels.append((entry["seq_id"], entry["last_pos"]))
            self.orphan_enqueues.append(dict(time=self.now, why="ttl",
                                             seq_id=entry["seq_id"],
                                             pos=entry["last_pos"]))
            if self.expiry_release_time is None:
                self.expiry_release_time = self.now
                self.expiry_enqueue_time = self.now
            self._log("expire_parked", seq_id=entry["seq_id"],
                      pos=entry["last_pos"], age=self.now - entry["last_used"])

    def _flush_orphans(self):
        if not self.orphan_cancels:
            return
        cancels = self.orphan_cancels
        self.orphan_cancels = []
        self._standalone_cancel(cancels, why="orphan")
        if self.expiry_flush_step is None and self.expiry_release_time is not None:
            self.expiry_flush_step = self.steps[-1]["step_id"]
        if self.purge_flush_step is None and self.purge_release_time is not None:
            self.purge_flush_step = self.steps[-1]["step_id"]

    def _purge_control(self):
        if self.purge_processed:
            return
        self.purge_processed = True
        # Purge user 1: parked helper only. Active jobs have user_id 2,3,4.
        if self.parked is not None and self.parked["user_id"] == 1:
            entry = self.parked
            self.parked = None
            self._release_lease(entry["lease"], "purge")
            self.orphan_cancels.append((entry["seq_id"], entry["last_pos"]))
            self.orphan_enqueues.append(dict(time=self.now, why="purge",
                                             seq_id=entry["seq_id"],
                                             pos=entry["last_pos"]))
            if self.purge_release_time is None:
                self.purge_release_time = self.now
            self._log("purge_parked", seq_id=entry["seq_id"],
                      pos=entry["last_pos"])
        # purge handler flushes orphan_cancels immediately, same loop top.
        self._flush_orphans()
        self._log("purge_control_done", ok=not self.failed_purge)

    def _complete_job(self, seq, result, at, parked=False):
        if seq.seq_id in self.completed:
            return
        seq.done_at = at
        self.completed[seq.seq_id] = dict(time=at, result=result,
                                          parked=parked,
                                          emitted=seq.emitted,
                                          tokens=list(seq.times))
        self._log("complete", seq_id=seq.seq_id, result=result,
                  parked=parked, emitted=seq.emitted)
        if len(self.completed) == 4:
            self.closed = True

    def _engine_step(self, kind, dt, slots, emissions, record_lease=True):
        step_id = self.next_step_id
        start = self.now
        end = start + dt
        # Old Mock lease assertion (only used to locate the old failure).
        if record_lease:
            actual_held = self.parked is not None and self.parked["lease"] not in self.lease_releases
            # More precisely: lease is held iff not released yet.
            actual_held = self._lease_live("lease1")
            expected_held = (self.case == "NoGap") or (start < PURGE_US)
            if actual_held != expected_held:
                mismatch = dict(step_id=step_id, start=start, end=end,
                                kind=kind, actual_held=actual_held,
                                expected_held=expected_held)
                self.old_assert_mismatches.append(mismatch)
                if self.old_assert_mismatch is None:
                    self.old_assert_mismatch = mismatch
        self._log("step", step_id=step_id, step_kind=kind, start=start,
                  end=end, dt=dt, slots=slots)
        self.steps.append(dict(step_id=step_id, kind=kind, start=start, end=end,
                               dt=dt, slots=slots))
        self.next_step_id += 1
        self.now = end
        # Emit callbacks during step before end; test records us() after advance
        # to end for emissions. Apply terminal after emissions.
        for em in emissions:
            seq = em["seq"]
            at = end
            seq.emit(at, 1)
            if em.get("cold_first") and self.first_cold_progress is None:
                self.first_cold_progress = at
        # Complete staged pending cancels after step succeeds.
        for item in [x for x in self.pending if x.get("staged")]:
            self.pending.remove(item)
            seq = item["seq"]
            seq.pending = False
            self._complete_job(seq, item["result"], end, parked=False)
        # Mock pushes job 4 at end of step 3.
        if step_id == 3 and not self.step3_arrival_pushed:
            self.step3_arrival_pushed = True
            self.job4["admitted_at"] = end
            self._log("job4_arrival", seq_id=4, admitted_at=end)
        # Purge control is queued when a step straddles 1,010,000 us.
        if (self.case in ("Purge",) and not self.purge_queued
                and start < PURGE_US <= end):
            self.purge_queued = True
            self._log("purge_control_queued", at=PURGE_US)
        return end

    def _lease_live(self, name):
        return name not in self.lease_releases

    def _standalone_cancel(self, cancels, why="orphan"):
        slots = [dict(seq_id=sid, kind="CANCEL", pos=pos) for sid, pos in cancels]
        self.cancel_steps.append(dict(step_id=self.next_step_id, start=self.now,
                                      why=why, slots=slots))
        self._engine_step("CANCEL", CANCEL_US, slots, [])

    def _execute_pending_cancels(self):
        items = list(self.pending)
        self.pending = []
        slots = [dict(seq_id=it["seq"].seq_id, kind="CANCEL",
                      pos=it["seq"].last_pos) for it in items]
        self.cancel_steps.append(dict(step_id=self.next_step_id, start=self.now,
                                      why="pending", slots=slots))
        self._engine_step("CANCEL", CANCEL_US, slots, [])
        for it in items:
            seq = it["seq"]
            seq.pending = False
            self._complete_job(seq, it["result"], self.now, parked=False)

    def _drain_terminals(self):
        i = 0
        while i < len(self.active):
            seq = self.active[i]
            if seq.terminal is None:
                i += 1
                continue
            # swap_remove matches EngineWorker::drain_terminals
            self.active[i] = self.active[-1]
            self.active.pop()
            result = seq.terminal
            should_park = (seq.touched_engine and seq.session_park
                           and seq.terminal == "Length")
            if should_park:
                self._complete_job(seq, result, self.now, parked=True)
                seq.parked = True
                seq.park_time = self.now
                # ParkedSeq takes lease and last_used=Instant::now()
                self.parked = dict(seq_id=seq.seq_id, last_pos=seq.last_pos,
                                   lease=seq.lease_name, last_used=self.now,
                                   user_id=seq.user_id)
                self._log("park", seq_id=seq.seq_id, last_pos=seq.last_pos,
                          last_used=self.now)
                continue
            seq.pending = True
            # drain_terminals moves completion out and drops seq.job here, so
            # the job lease Arc is released before the pending cancel step.
            self._release_lease(seq.lease_name, "terminal_job_drop")
            self.pending.append(dict(seq=seq, result=result, staged=False))
            self._log("pending_cancel_enqueued", seq_id=seq.seq_id,
                      pos=seq.last_pos, result=result)

    def _admit(self):
        # admit_pending calls expire_parked() first as well.
        self._expire_parked()
        if (self.step3_arrival_pushed and self.job4["seq"] is None
                and self.job4["admitted_at"] <= self.now):
            self.job4["seq"] = Seq(self.arm, 4, COLD_PREFILL, 0,
                                   COLD_PREFILL, 1, False)
            self.queue.append(dict(seq=self.job4["seq"], arrival=86_200,
                                   admitted_at=self.job4["admitted_at"]))
        while len(self.active) < 64:
            if self.pending:
                break
            job = None
            for j in list(self.queue):
                if j["arrival"] <= self.now:
                    job = j
                    break
            if job is None:
                break
            if self.arm == "D221B":
                # Door control: hold a cold request while any active decoder
                # window is not full (or another cold prefill active).
                hold = any((s.total >= COLD_PREFILL and not s.prefill_done
                            and s.terminal is None) for s in self.active)
                hold = hold or any((s.prefill_done and s.terminal is None
                                    and not s.window.is_full()) for s in self.active)
                if hold and job["seq"].input_len >= COLD_PREFILL:
                    break
            self.queue.remove(job)
            seq = job["seq"]
            if seq.seq_id == 4:
                self.job4["seq"] = seq
                if self.arm == "D221B":
                    seq.progress_at = self.now  # patched door anchor
                else:
                    seq.progress_at = job["admitted_at"]
                if self.first_cold_admit is None:
                    self.first_cold_admit = self.now
                self._log("admit", seq_id=4, admitted_at=self.now,
                          anchor=seq.progress_at, lease_admitted_at=job["admitted_at"])
            else:
                seq.progress_at = job["admitted_at"]
                self._log("admit", seq_id=seq.seq_id, admitted_at=self.now,
                          anchor=seq.progress_at)
            seq.admitted_at = self.now
            self.active.append(seq)

    def _record_window(self, seq, at):
        if seq.terminal is not None:
            return True
        if self.arm == "H":
            return True
        return seq.window.record(at, 1)

    def _run_prefill_batch(self):
        has_decode = any(s.prefill_done and s.terminal is None for s in self.active)
        candidates = [(i, s) for i, s in enumerate(self.active)
                      if not s.prefill_done and s.terminal is None]
        if not candidates:
            return
        cursor = 1  # cursor details do not affect the 4-job fixture ordering
        # choose_prefill: with no decode, min by (prefill_offset==0, remaining,
        # seq_id<cursor, seq_id, index)
        chosen_i, chosen = min(candidates, key=lambda t: (
            (t[1].prefill_offset == 0), t[1].total - t[1].prefill_offset,
            t[1].seq_id < cursor, t[1].seq_id, t[0]))
        offset = chosen.prefill_offset
        remaining = chosen.total - offset
        chunk = min(remaining, 4096 if not has_decode and not chosen.prefill_mixed else 512)
        # Fixture only has 15 or 128 remaining rows here; use exact mock costs.
        if chosen.seq_id == 1:
            dt = 10_000
        elif chosen.seq_id == 2 and offset == 0 and remaining == 128:
            dt = 51_200
        else:
            dt = max(1, remaining) * 400
        last = offset + chunk >= chosen.total
        slots = [dict(seq_id=chosen.seq_id, kind="PREFILL",
                      pos=chosen.prefix_tokens + offset, rows=chunk,
                      last=last, flags=("LAST" if last else ""))]
        emissions = []
        if last:
            emissions.append(dict(seq=chosen, record=(self.arm != "H")))
        self._log("prefill_batch", chosen=chosen.seq_id, chunk=chunk, dt=dt)
        self._engine_step("PREFILL", dt, slots, emissions)
        # Worker EMA update for StepTiming::Prefill { tokens } if tokens >= 16.
        if chunk >= 16:
            elapsed_us = dt
            if elapsed_us > 0:
                sample = max(10, min(20_000, elapsed_us // chunk))
                self.ema_row = ema_update(self.ema_row, sample)
        chosen.prefill_offset += chunk
        if last:
            chosen.prefill_done = True
            chosen.prefill_yoco = False
        # Record chosen emitted token for D172/D221B in run_prefill_batch.
        if last and self.arm != "H" and chosen.terminal is None:
            chosen.window.record(self.now, 1)

    def _run_decode_batch(self):
        decs = [s for s in self.active if s.prefill_done and s.terminal is None]
        if not decs:
            return
        # Slots: decoders in active order, then staged pending cancels.
        staged = [it for it in self.pending if not it.get("staged")]
        slots = []
        for s in decs:
            slots.append(dict(seq_id=s.seq_id, kind="DECODE", pos=s.last_pos))
        for it in staged:
            it["staged"] = True
            slots.append(dict(seq_id=it["seq"].seq_id, kind="CANCEL",
                              pos=it["seq"].last_pos))
        emissions = [dict(seq=s) for s in decs]
        self._log("decode_batch", decoders=[s.seq_id for s in decs],
                  staged=[it["seq"].seq_id for it in staged])
        self._engine_step("DECODE", self.decode, slots, emissions)
        self.ema_decode = ema_update(self.ema_decode, self.decode)
        # Patched run_decode_batch records committed decode tokens for D172/D221B.
        if self.arm != "H":
            for s in decs:
                if s.terminal is None:
                    s.window.record(self.now, 1)

    def _grant_for_cold(self, cold, decs):
        age = self.now - cold.progress_at
        self.max_grant_age = max(self.max_grant_age, age)
        remaining = cold.total - cold.prefill_offset
        return mixed_grant([d.window for d in decs], self.now, age,
                           cold.tool_reserved, False, self.ema_decode,
                           self.ema_row, remaining)

    def _run_mixed_batch(self):
        decs = [s for s in self.active if s.prefill_done and s.terminal is None]
        pre = [s for s in self.active if not s.prefill_done and s.terminal is None]
        cold = next((s for s in pre if s.total >= COLD_PREFILL), None)
        # In this fixture the only prefill is the cold sequence (or seq 3 in
        # the initial non-cold step).
        chosen = pre[0] if pre else None
        if chosen is None:
            return
        if not decs:
            return
        if self.arm == "H" and cold is not None:
            upcoming = self.next_step_id
            for d in decs:
                d.window.begin_step(upcoming)
        if cold is not None:
            grant_rows = self._grant_for_cold(cold, decs)
            if self.arm == "D221B" and chosen is cold:
                if self._defer_mixed(cold, decs, grant_rows):
                    self._log("defer_to_decode", age=self.now - cold.progress_at,
                              grant=grant_rows, row=self.ema_row)
                    self._run_decode_batch()
                    return
            if grant_rows is None:
                cold.terminal = "Rejected"
                cold.terminal_reason = "mixed prefill cannot meet decode or progress deadline"
                self.cold_refusal = dict(time=self.now, rows=cold.prefill_offset,
                                         detected=self.now)
                self._log("reject_cold", seq_id=cold.seq_id,
                          rows=cold.prefill_offset, reason=cold.terminal_reason)
                return
            g = grant_rows
            if self.first_cold_grant is None:
                self.first_cold_grant = dict(step_id=self.next_step_id, rows=g,
                                             time=self.now, age=self.now - cold.progress_at)
            self.cold_grants.append(dict(step_id=self.next_step_id, rows=g,
                                         start=self.now))
        else:
            g = min(chosen.total - chosen.prefill_offset, 512)
        # Mixed step: slot 0 prefill chosen, slots 1..n decode, then staged cancels.
        staged = [it for it in self.pending if not it.get("staged")]
        slots = [dict(seq_id=chosen.seq_id, kind="PREFILL",
                      pos=chosen.prefix_tokens + chosen.prefill_offset,
                      rows=g, last=(chosen.prefill_offset + g >= chosen.total),
                      flags=("LAST" if chosen.prefill_offset + g >= chosen.total else ""))]
        for d in decs:
            slots.append(dict(seq_id=d.seq_id, kind="DECODE", pos=d.last_pos))
        for it in staged:
            it["staged"] = True
            slots.append(dict(seq_id=it["seq"].seq_id, kind="CANCEL",
                              pos=it["seq"].last_pos))
        if chosen.seq_id == 3 and cold is None:
            # Mock fixed cost for the 128-row non-cold tail with one decode.
            dt = 25_000
            n_decode = len(decs)
        else:
            n_decode = len(decs)
            dt = self.decode + FIXED_US + (g + n_decode) * self.engine_row
        last = chosen.prefill_offset + g >= chosen.total
        old_progress = cold.progress_at if cold is not None else None
        self._log("mixed_batch", chosen=chosen.seq_id, rows=g,
                  n_decode=n_decode, dt=dt, last=last)
        emissions = []
        if last:
            emissions.append(dict(seq=chosen, cold_first=(cold is not None)))
        for d in decs:
            emissions.append(dict(seq=d))
        self._engine_step("MIXED", dt, slots, emissions)
        # Worker EMA update after call_engine_step
        if cold is not None:
            # Mock engine row update first (uses pre-step row)
            sample_engine = ((g + n_decode) * self.engine_row) // g
            self.engine_row = ema_update(self.engine_row, sample_engine)
            # Worker mixed adaptive EMA
            marginal = dt - FIXED_US - self.ema_decode
            if marginal > 0:
                sample = max(10, min(20_000, marginal // g))
                self.ema_row = ema_update(self.ema_row, sample)
        else:
            # non-cold mixed adaptive=false: elapsed includes fixed+decode
            marginal = dt - self.ema_decode
            if marginal > 0:
                sample = max(10, min(20_000, marginal // g))
                self.ema_row = ema_update(self.ema_row, sample)
        # Update prefill state / terminal already set by emit for last chunk.
        chosen.prefill_offset += g
        if last:
            chosen.prefill_done = True
            chosen.prefill_yoco = False
        # Source record sites after apply_track + commit_slot_emitted.
        rec_ok = True
        if self.arm != "H":
            if last and chosen.terminal is None:
                chosen.window.record(self.now, 1)
            for d in decs:
                if d.terminal is None:
                    rec_ok = d.window.record(self.now, 1) and rec_ok
        # progress and on_time
        if cold is not None:
            end_age = self.now - old_progress
            self.max_mixed_end_age = max(self.max_mixed_end_age, end_age)
            on_time = end_age <= GAP
            if not on_time:
                self.on_time_failures += 1
            cold.progress_at = self.now
            if self.arm == "H":
                for d in decs:
                    if d.terminal is None:
                        ok = d.window.record(self.now, 1)
                        on_time = on_time and ok
            else:
                on_time = on_time and rec_ok
            if cold.terminal is None and not on_time:
                cold.terminal = "Rejected"
                cold.terminal_reason = "mixed prefill exceeded decode or progress deadline"
                self.cold_refusal = dict(time=self.now, rows=cold.prefill_offset,
                                         detected=self.now)
                self._log("reject_cold", seq_id=cold.seq_id,
                          rows=cold.prefill_offset, reason=cold.terminal_reason)
            if cold.terminal == "Length" and self.cold_completion is None:
                self.cold_completion = self.now

    def _defer_mixed(self, cold, decs, grant):
        n = len(decs)
        if n == 0:
            return False
        row = self.ema_row
        remaining = cold.total - cold.prefill_offset
        target = min(remaining, (n * row) // 10 + 1)
        if grant is not None and grant >= target:
            return False
        age = self.now - cold.progress_at
        fixed_us = self.ema_decode + FIXED_US + n * row
        minimum_us = fixed_us + CHUNK_MIN * row
        pure_safe = age + self.ema_decode + minimum_us <= GAP
        if not pure_safe:
            return False
        if grant is not None:
            cap_eff = min(512, 512, remaining, 512, 8192 - n)
            limit_age = min(STEP_US, max(0, GAP - age))
            g_age = max(0, limit_age - fixed_us) // row
            if grant == min(g_age, cap_eff) and age > 0 and (GAP - age) < STEP_US:
                return False
        return True

    def _parked_loop_top(self):
        # controls
        if self.purge_queued and not self.purge_processed:
            self._purge_control()
        # orphan flush
        self._flush_orphans()
        # expire_parked
        self._expire_parked()
        if self.closed:
            return True
        # cancel flags (none in fixture)
        self._drain_terminals()
        if len(self.active) < 64 and not self.pending:
            self._admit()
        return False

    def run(self):
        guard = 0
        while True:
            guard += 1
            if guard > 20_000:
                raise RuntimeError("step bound")
            if self._parked_loop_top():
                break
            if not self.active:
                if self.pending:
                    self._execute_pending_cancels()
                    continue
                # If job4 not yet arrived and only future work is job4, jump
                if self.step3_arrival_pushed and self.job4["seq"] is None:
                    break
                if not self.queue and not self.parked:
                    break
                break
            has_decode = any(s.prefill_done and s.terminal is None for s in self.active)
            has_prefill = any((not s.prefill_done) and s.terminal is None for s in self.active)
            if has_decode and has_prefill:
                if self.arm == "D221B" and any(s.total >= COLD_PREFILL and not s.prefill_done
                                               for s in self.active):
                    # run_mixed_batch may defer to decode
                    before = len(self.steps)
                    self._run_mixed_batch()
                    if len(self.steps) == before:
                        # either defer ran decode (incremented) or rejected (no step)
                        continue
                else:
                    self._run_mixed_batch()
            elif has_decode:
                self._run_decode_batch()
            else:
                self._run_prefill_batch()
            # If cold rejected with no engine step, next loop top drains it.
            # If helper step1 etc, continue.
        # shutdown: remaining parked lease dropped (not reached for 8192 runs)
        if self.parked is not None:
            self._release_lease(self.parked["lease"], "shutdown")
            self.parked = None
        return self.result()

    def result(self):
        streams = []
        for sid in (2, 3):
            seq = None
            # find from completed
            if sid in self.completed:
                c = self.completed[sid]
                times = c["tokens"]
                done = c["time"]
                a = audit_stream(times, done)
                streams.append(dict(seq_id=sid, tokens=len(times),
                                    done=done, min=a["min"], bad=a["bad"],
                                    p99=a["p99"], worst_gap=a["worst_gap"]))
        orphan = None
        for st in self.steps:
            for slot in st["slots"]:
                if slot["kind"] == "CANCEL" and slot["seq_id"] == 1:
                    orphan = (st["step_id"], st["start"], 1, slot["pos"], len(st["slots"]))
                    break
            if orphan:
                break
        emitted = [0, 0, 0, 0, 0]
        if 1 in self.completed:
            emitted[1] = self.completed[1]["emitted"]
        for sid in (2, 3, 4):
            if sid in self.completed:
                emitted[sid] = self.completed[sid]["emitted"]
        # cold completion is job4 completion callback
        cold_done = self.completed.get(4, {}).get("time")
        # next grant after orphan step (for old log)
        next_grant = None
        if orphan:
            for st in self.steps:
                if st["step_id"] == orphan[0] + 1:
                    for slot in st["slots"]:
                        if slot["kind"] == "PREFILL" and slot["seq_id"] == 4:
                            next_grant = slot["rows"]
        return dict(
            arm=self.arm, decode=self.decode, case=self.case,
            steps=len(self.steps), grants=len(self.cold_grants),
            cold_rows=(max((g["rows"] for g in self.cold_grants), default=0)
                       and sum(g["rows"] for g in self.cold_grants)),
            cold_done_us=cold_done,
            orphan=orphan, next_rows=next_grant,
            emitted=emitted, streams=streams,
            old_assert_mismatch=self.old_assert_mismatch,
            old_assert_mismatches=len(self.old_assert_mismatches),
            expiry_release_time=self.expiry_release_time,
            expiry_enqueue_time=self.expiry_enqueue_time,
            expiry_flush_step=self.expiry_flush_step,
            purge_release_time=self.purge_release_time,
            purge_flush_step=self.purge_flush_step,
            first_cold_admit=self.first_cold_admit,
            first_cold_grant=self.first_cold_grant,
            first_cold_progress=self.first_cold_progress,
            cold_refusal=self.cold_refusal,
            cold_completion=self.cold_completion,
            max_grant_age=self.max_grant_age,
            max_mixed_end_age=self.max_mixed_end_age,
            on_time_failures=self.on_time_failures,
            lease_releases=self.lease_releases,
            cancel_steps=self.cancel_steps,
            events=self.events,
            steps_detail=self.steps,
            completed={str(k): {kk: vv for kk, vv in v.items() if kk != "tokens"}
                       for k, v in self.completed.items()},
        )


def summarize(r):
    print(f"{r['arm']} {r['case']} decode={r['decode']} steps={r['steps']} "
          f"grants={r['grants']} cold_rows={r['cold_rows']} "
          f"cold_done_us={r['cold_done_us']} orphan={r['orphan']} "
          f"next_rows={r['next_rows']} emitted={r['emitted']} "
          f"streams={[(s['seq_id'], (s['min'], s['bad'], s['p99'], s['worst_gap']), s['done']) for s in r['streams']]}")
    if r["old_assert_mismatch"]:
        print("  old_assert_mismatch:", r["old_assert_mismatch"],
              "count=", r["old_assert_mismatches"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--arm", default="H")
    ap.add_argument("--case", default="NoGap")
    ap.add_argument("--decode", type=int, default=10000)
    ap.add_argument("--json", default=None)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--simple", action="store_true")
    ap.add_argument("--detail", action="store_true")
    args = ap.parse_args()
    if args.simple:
        print_simple()
        return
    if args.detail:
        for arm in ("H", "D172", "D221B"):
            for case in ("Purge", "Expiry", "NoGap"):
                for decode in (9750, 10000):
                    r = Sim(arm, decode, case).run()
                    keep = {k: r[k] for k in (
                        "arm", "case", "decode", "steps", "grants", "cold_rows",
                        "cold_done_us", "orphan", "next_rows", "emitted", "streams",
                        "expiry_release_time", "expiry_enqueue_time",
                        "expiry_flush_step", "purge_release_time",
                        "purge_flush_step", "first_cold_admit",
                        "first_cold_grant", "first_cold_progress",
                        "cold_refusal", "old_assert_mismatch",
                        "max_grant_age", "max_mixed_end_age",
                        "on_time_failures", "lease_releases", "cancel_steps")}
                    print(json.dumps(keep, sort_keys=True))
        return
    if args.all:
        for arm in ("H", "D172", "D221B"):
            for case in ("Purge", "Expiry", "NoGap"):
                for decode in (9750, 10000):
                    r = Sim(arm, decode, case).run()
                    summarize(r)
                    if args.json:
                        with open(args.json, "a") as f:
                            f.write(json.dumps(r, sort_keys=True) + "\n")
        return
    r = Sim(args.arm, args.decode, args.case).run()
    summarize(r)
    if args.trace:
        for e in r["events"]:
            print(e)
        for st in r["steps_detail"]:
            print(st)
    if args.json:
        with open(args.json, "w") as f:
            json.dump(r, f, indent=2, sort_keys=True)




# ---------------------------------------------------------------------------
# Small positive-boundary / early-purge model matching d264_test.rs simple
# harness. Two jobs: seq 1 parks at 10,000 us; seq 2 emits 3 tokens.
# ---------------------------------------------------------------------------
class SimpleModel:
    def __init__(self, mode):
        assert mode in ("Under", "Over", "Purge")
        self.mode = mode
        self.decode = {"Under": 59_948_799, "Over": 59_948_800,
                       "Purge": 1_000_000}[mode]
        self.now = 0
        self.next_step_id = 1
        self.steps = []
        self.cancels = []
        self.completed = {}
        self.lease_live = {"lease1", "lease2"}
        self.lease_releases = []
        self.parked = None
        self.orphan_cancels = []
        self.pending = []
        self.purge_queued = False
        self.purge_processed = False
        self.closed = False
        self.seq1 = Seq("H", 1, 15, 0, 15, 1, True)
        self.seq2 = Seq("H", 2, 128, 0, 128, 3, False)
        self.seq1.progress_at = 0
        self.seq2.progress_at = 0
        self.active = [self.seq1, self.seq2]

    def _release(self, name, why):
        if name in self.lease_live:
            self.lease_live.remove(name)
            self.lease_releases.append((self.now, name, why))

    def _complete(self, seq, result, at, parked=False):
        if seq.seq_id in self.completed:
            return
        seq.done_at = at
        self.completed[seq.seq_id] = dict(time=at, result=result,
                                          parked=parked, emitted=seq.emitted)
        if len(self.completed) == 2:
            self.closed = True

    def _step(self, kind, dt, slots, emit_seq=None, cold_first=False):
        step_id = self.next_step_id
        start = self.now
        end = start + dt
        live = (("lease1" in self.lease_live), ("lease2" in self.lease_live))
        self.steps.append(dict(step_id=step_id, kind=kind, start=start, end=end,
                               dt=dt, slots=slots, parked_live=live[0],
                               active_live=live[1]))
        self.next_step_id += 1
        self.now = end
        if emit_seq is not None:
            emit_seq.emit(end, 1)
        if (self.mode == "Purge" and not self.purge_queued
                and start < PURGE_US <= end):
            self.purge_queued = True
        for s in slots:
            if s["kind"] == "CANCEL":
                self.cancels.append((step_id, start, s["seq_id"], s["pos"], len(slots)))
        return end

    def _cancel_step(self, cancels, why):
        slots = [dict(seq_id=sid, kind="CANCEL", pos=pos) for sid, pos in cancels]
        return self._step("CANCEL", CANCEL_US, slots)

    def run(self):
        guard = 0
        while True:
            guard += 1
            if guard > 100:
                raise RuntimeError("simple step bound")
            # controls
            if self.purge_queued and not self.purge_processed:
                self.purge_processed = True
                if self.parked is not None and self.parked["user_id"] == 1:
                    self._release("lease1", "purge")
                    self.orphan_cancels.append((1, 15))
                    self.parked = None
                # purge flushes orphans in the same loop top
                if self.orphan_cancels:
                    cs = self.orphan_cancels
                    self.orphan_cancels = []
                    self._cancel_step(cs, "purge_orphan")
            # orphan flush
            if self.orphan_cancels:
                cs = self.orphan_cancels
                self.orphan_cancels = []
                self._cancel_step(cs, "ttl_orphan")
            # expire parked
            if self.parked is not None and self.now - self.parked["last_used"] >= 60_000_000:
                self._release("lease1", "ttl_expiry")
                self.orphan_cancels.append((1, 15))
                self.parked = None
            if self.closed:
                break
            # drain terminals (swap_remove order; here max 1 terminal at a time)
            i = 0
            while i < len(self.active):
                seq = self.active[i]
                if seq.terminal is None:
                    i += 1
                    continue
                self.active[i] = self.active[-1]
                self.active.pop()
                result = seq.terminal
                if seq.session_park and result == "Length":
                    self._complete(seq, result, self.now, parked=True)
                    self.parked = dict(seq_id=1, last_pos=seq.last_pos,
                                       lease="lease1", last_used=self.now, user_id=1)
                    continue
                self._release(seq.lease_name, "terminal_job_drop")
                self.pending.append(dict(seq=seq, result=result))
            if not self.active:
                if self.pending:
                    items = list(self.pending)
                    self.pending = []
                    slots = [dict(seq_id=it["seq"].seq_id, kind="CANCEL",
                                  pos=it["seq"].last_pos) for it in items]
                    self._step("CANCEL", CANCEL_US, slots)
                    for it in items:
                        self._complete(it["seq"], it["result"], self.now)
                    continue
                break
            # batch selection: seq1 prefill, then seq2 prefill, then decode seq2
            if not self.seq1.prefill_done:
                slots = [dict(seq_id=1, kind="PREFILL", pos=0, rows=15)]
                self._step("PREFILL", 10_000, slots, emit_seq=self.seq1)
                self.seq1.prefill_offset = 15
                self.seq1.prefill_done = True
            elif not self.seq2.prefill_done:
                slots = [dict(seq_id=2, kind="PREFILL", pos=0, rows=128)]
                self._step("PREFILL", 51_200, slots, emit_seq=self.seq2)
                self.seq2.prefill_offset = 128
                self.seq2.prefill_done = True
            else:
                slots = [dict(seq_id=2, kind="DECODE", pos=self.seq2.last_pos)]
                self._step("DECODE", self.decode, slots, emit_seq=self.seq2)
        return dict(mode=self.mode, steps=self.steps, cancels=self.cancels,
                    lease_releases=self.lease_releases,
                    completed={str(k): v for k, v in self.completed.items()})


def print_simple():
    for mode in ("Under", "Over", "Purge"):
        r = SimpleModel(mode).run()
        print(mode)
        for s in r["steps"]:
            print(" ", s["step_id"], s["kind"], s["start"], s["end"],
                  [(x["seq_id"], x["kind"], x["pos"]) for x in s["slots"]],
                  "live", s["parked_live"], s["active_live"])
        print("  cancels", r["cancels"], "leases", r["lease_releases"],
              "completed", r["completed"])


if __name__ == "__main__":
    main()
