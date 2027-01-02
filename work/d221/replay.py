#!/usr/bin/env python3
"""D221 independent deterministic integer replay (source-derived, stdlib only).

Arms:
  H     pinned reference-v8 control-plane source behavior (step-id window clear,
        record only mixed-with-cold decode slots, original slack, no control)
  D172  Q/d172/minimal_window_debt.patch behavior (retain history, record every
        committed decode token, pace-aware slack with minimum catch-up grant)
  D221  D172 accounting + control: hold cold at the door until active decoder
        windows are full (admission anchor at the door), and after admission run
        a real pure-decode batch whenever the mixed gate grant is absent or below
        the EMA-stable chunk target (n*row/10 + 1), while the 250 ms cold progress
        deadline permits. MixedBudget::grant is unchanged.

Synthetic cost model from Q/b-worker/debt.rs: mixed step duration =
decode + 2000 + (cold_rows + n_decode) * engine_row us; pure decode step =
decode us; solo cold pure prefill fallback = rows * 400 us (calibrated from the
a155 51,200 us / 128-row pure tail). Engine step ids, H begin_step clearing,
purge/expiry orphan cancel timing, D172 recording sites, pending-cancel completion
accounting (+ one engine step for terminal piggyback) and admission leases are
modeled from source. No wall clock, no randomness.
"""
import argparse
import bisect
import json

FLOOR = 400
WINDOW = 10_000_000
GAP = 250_000
CHUNK_MIN = 16
CHUNK_MAX = 512
FIXED_US = 2000
COLD_PREFILL = 409_600
WARM = COLD_PREFILL - 128
SOLO_CHUNK = 4096
SOLO_ROW_US = 400
CANCEL_US = 25_000


def ema_update(previous, sample):
    return (9 * previous + sample) // 10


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


def grant(histories, now, age, reserve, other, decode, row, remaining,
          step_us=120_000, cap_cfg=512, request_cap=512):
    n = len(histories)
    if n == 0:
        return None
    cap = min(cap_cfg, request_cap, 8192 - n, remaining)
    if cap <= 0 or row == 0:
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
    """Complete rolling 10 s windows on integer ns: half-open [s, s+10s) plus
    right-limit successors t+1ns, endpoints, terminal silence."""
    ns = [t * 1_000 for t in times]
    width = 10_000_000_000
    last = done * 1_000 - width
    if not ns:
        return dict(min=0, bad=0, worst_gap=0, starts=0)
    if ns[0] > last:
        # stream completed before a full 10s window exists; still report raw min
        return dict(min=len(ns), bad=0, worst_gap=done - times[-1], starts=0)
    starts = sorted({ns[0], last} | {t + 1 for t in ns if t < last})
    vals = [
        bisect.bisect_left(ns, s + width) - bisect.bisect_left(ns, s)
        for s in starts
        if ns[0] <= s <= last
    ]
    gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
    worst = max(gaps) if gaps else 0
    worst = max(worst, done - times[-1])
    return dict(min=min(vals), bad=sum(1 for v in vals if v < FLOOR),
                worst_gap=worst, starts=len(vals))


class Seq:
    def __init__(self, arm, seq_id, total, prefix, max_tokens, emit_at=None):
        self.arm = arm
        self.seq_id = seq_id
        self.total = total
        self.prefix = prefix
        self.max_tokens = max_tokens
        self.prefill_offset = 0
        self.prefill_done = False
        self.emitted = 0
        self.times = []
        self.window = WindowH() if arm == "H" else WindowD()
        self.first_token = None
        self.terminal = None
        self.done_at = None
        self.refusal_reason = None
        self.refusal_rows = None
        self.detect_at = None
        self.tool_reserved = True
        self.progress_at = None
        self.admitted_at = None
        self.lease_held = True
        self.pending = False
        if emit_at is not None:
            self.emit(emit_at, 1, record=self.arm != "H")

    def emit(self, at, count, record=True):
        if self.terminal is not None:
            return True
        remaining = self.max_tokens - self.emitted
        if remaining <= 0:
            self._terminal("Length", at)
            return True
        count = min(count, remaining)
        ok = True
        if record:
            ok = self.window.record(at, count)
        if self.first_token is None:
            self.first_token = at
        self.times.extend([at] * count)
        self.emitted += count
        if self.emitted >= self.max_tokens:
            self._terminal("Length", at)
        return ok

    def _terminal(self, result, at):
        self.terminal = result
        self.done_at = at
        self.detect_at = at


class Replay:
    def __init__(self, arm="D221", n=2, decode=9750, case="purge",
                 cold_max=8192, dec_max=8192, divergent=None, interruptions=(),
                 queue_delay=0, queue_wait=0, delays=(), delays_after_mixed=(),
                 cold_rows=COLD_PREFILL, cold_count=1, label=None, solo_fallback=True):
        assert arm in ("H", "D172", "D221")
        self.arm = arm
        self.n = n
        self.decode = decode
        self.case = case
        self.divergent = list(divergent) if divergent else [1] * n
        self.counts = self.divergent
        self.interruptions = sorted(interruptions)
        self.delays = sorted(delays)
        self.delays_after_mixed = sorted(delays_after_mixed)
        self.cold_max = cold_max
        self.dec_max = dec_max
        self.cold_rows = cold_rows
        self.cold_count = cold_count
        self.queue_delay = queue_delay
        self.queue_wait = queue_wait
        self.label = label or f"{arm}-n{n}-d{decode}-{case}"
        self.now = 0
        self.step_id = 0
        self.engine_row = 250
        self.ema_row = 250
        self.ema_decode = decode
        self.decoders = []   # active prefilled decoders
        self.colds = []      # active cold prefills (admitted, unfinished)
        self.queue = []      # cold jobs at door (not admitted)
        self.pending = []    # terminal/PendingCancel jobs awaiting next engine step
        self.finished_seqs = []  # all sequences that left the active set
        self.all_seqs = []   # every sequence created (for audit)
        self.refusals = []
        self.completions = []
        self.grants = []
        self.pure_steps = 0
        self.mixed_steps = 0
        self.cancel_steps = []
        self.parked = None
        self.orphans = []
        self.purge_done = False
        self.engine_steps = 0
        self.events = []
        self._init_timeline()

    def _init_timeline(self):
        # Step 1: parked helper 15 rows, 10,000 us, one token then park.
        self.step_id = 1
        self.now += 10_000
        self.parked = dict(seq_id=1, parked_at=self.now, lease_held=True,
                           last_pos=15, release_at=None)
        self.helper_token_at = self.now
        # Step 2: pure prefill decoder 1 tail (128 rows, 51,200 us)
        self.step_id = 2
        self.now += 51_200
        d0 = Seq(self.arm, 2, 128, WARM, self.dec_max, emit_at=self.now)
        d0.prefill_done = True
        self.decoders.append(d0)
        self.all_seqs.append(d0)
        self.ema_row = ema_update(self.ema_row, 51200 // 128)
        # Remaining decoder tails in mixed non-cold steps.
        for i in range(1, self.n):
            dt = 25_000 if i == 1 else 42_500
            self.step_id += 1
            self.now += dt
            sc = Seq(self.arm, 2 + i, 128, WARM, self.dec_max, emit_at=self.now)
            sc.prefill_done = True
            self.decoders.append(sc)
            self.all_seqs.append(sc)
            for prev in self.decoders[:-1]:
                prev.emit(self.now, self._count(prev), record=self.arm != "H")
            sample = max(10, min(20_000, (dt - self.decode) // 128))
            self.ema_row = ema_update(self.ema_row, sample)
        if self.arm == "H":
            # H does not record prefill/mixed-non-cold tokens in DecodeWindow;
            # clear any incidental records from Seq init.
            for d in self.decoders:
                d.window.times = []
        for k in range(self.cold_count):
            arrival = self.now + self.queue_delay
            self.queue.append(dict(
                seq_id=2 + self.n + k, total=self.cold_rows, prefix=0,
                max_tokens=self.cold_max, arrival=arrival,
                not_before=arrival + self.queue_wait,
                seq=None, admitted_at=None, progress_at=None,
            ))
        self.cold_arrival = self.now + self.queue_delay
        self.initial_cold_arrivals = [(j["seq_id"], j["arrival"]) for j in self.queue]
        self.parked_ttl = 1_000_000 if self.case == "expiry" else 60_000_000

    def _count(self, seq):
        idx = seq.seq_id - 2
        if 0 <= idx < self.n:
            return self.counts[idx]
        return 1

    # ---- door / loop top ------------------------------------------------
    def _loop_top(self):
        self._drain_terminals()
        # Purge control requested at 1,010,000 us (a155 mock).
        if self.case == "purge" and not self.purge_done and self.now >= 1_010_000:
            self.purge_done = True
            if self.parked and self.parked["lease_held"]:
                self.parked["lease_held"] = False
                self.parked["release_at"] = self.now
                self.orphans.append((self.parked["seq_id"], 15, "purge"))
                self.parked = None
        if self.orphans:
            cancels = self.orphans
            self.orphans = []
            self._standalone_cancel(cancels, complete_pending=False)
        if self.case == "expiry" and self.parked and self.parked["lease_held"]:
            if self.now - self.parked["parked_at"] >= self.parked_ttl:
                self.parked["lease_held"] = False
                self.parked["release_at"] = self.now
                self.orphans.append((self.parked["seq_id"], 15, "expiry"))
                self.parked = None
        while self.interruptions and self.now >= self.interruptions[0]:
            self.interruptions.pop(0)
            self._standalone_cancel([("interrupt", 0, "delay")],
                                    complete_pending=False)
        while self.delays and self.now >= self.delays[0][0]:
            _, dur = self.delays.pop(0)
            self.step_id += 1
            start = self.now
            self.now += dur
            self.events.append(("delay", start, self.now, dur))

    def _standalone_cancel(self, cancels, complete_pending=True, record=True):
        self.step_id += 1
        start = self.now
        self.now += CANCEL_US
        if record:
            self.cancel_steps.append((self.step_id, start, [c[0] for c in cancels]))
            self.events.append(("cancel", start, self.step_id, [c[0] for c in cancels]))
        if complete_pending:
            self._complete_pending(self.now)

    def _complete_pending(self, at):
        if not self.pending:
            return
        items = self.pending
        self.pending = []
        for seq in items:
            seq.pending = False
            seq.done_at = at
            seq.lease_held = False
            if seq.terminal == "Rejected":
                self.refusals.append(dict(
                    seq_id=seq.seq_id, time=at, detected=seq.detect_at,
                    rows=seq.refusal_rows, reason=seq.refusal_reason))
            self.completions.append((seq.seq_id, seq.terminal, at))

    def _admit(self):
        if not self.queue:
            return
        job = self.queue[0]
        if job["arrival"] > self.now:
            return
        if self.now < job["not_before"]:
            return
        active_colds = [c for c in self.colds if c.terminal is None]
        decs = [d for d in self.decoders if d.terminal is None]
        if self.arm == "D221":
            if active_colds:
                return
            # Door control: hold a cold arrival while any active decoder has
            # not yet filled its 400-token history (lead capacity build-up).
            for d in decs:
                if len(d.window.times) < FLOOR:
                    return
            self.queue.pop(0)
            progress_at = self.now  # anchor at actual admission (the door)
        else:
            self.queue.pop(0)
            progress_at = job["arrival"]  # lease.admitted_at stamped at submit
        seq = Seq(self.arm, job["seq_id"], job["total"], job["prefix"],
                  job["max_tokens"])
        seq.progress_at = progress_at
        seq.admitted_at = self.now
        seq.tool_reserved = True
        job["seq"] = seq
        job["admitted_at"] = self.now
        job["progress_at"] = progress_at
        self.colds.append(seq)
        self.all_seqs.append(seq)
        self.events.append(("admit", self.now, seq.seq_id, progress_at))

    # ---- engine steps ---------------------------------------------------
    def _begin_engine_step(self, kind, dt_or_none=None):
        self.step_id += 1
        self.engine_steps += 1

    def _run_pure_decode(self):
        self._begin_engine_step("decode")
        start = self.now
        self.now += self.decode
        self.ema_decode = ema_update(self.ema_decode, self.decode)
        decs = [d for d in self.decoders if d.terminal is None]
        for d in decs:
            d.emit(self.now, self._count(d), record=self.arm != "H")
        self.pure_steps += 1
        self.events.append(("decode", start, self.now, len(decs)))
        self._complete_pending(self.now)

    def _probe_grant(self, cold):
        decs = [d for d in self.decoders if d.terminal is None]
        histories = [d.window for d in decs]
        return grant(histories, self.now, self.now - cold.progress_at,
                     cold.tool_reserved, False, self.ema_decode, self.ema_row,
                     cold.total - cold.prefill_offset)

    def _run_mixed(self, cold, g):
        decs = [d for d in self.decoders if d.terminal is None]
        self._begin_engine_step("mixed")
        start = self.now
        dt = self.decode + FIXED_US + (g + len(decs)) * self.engine_row
        self.now = start + dt
        self.mixed_steps += 1
        self.grants.append(dict(step_id=self.step_id, rows=g, start=start,
                                end=self.now))
        sample = ((g + len(decs)) * self.engine_row) // g
        self.engine_row = ema_update(self.engine_row, sample)
        marginal = dt - FIXED_US - self.ema_decode
        if marginal > 0:
            ws = max(10, min(20_000, marginal // g))
            self.ema_row = ema_update(self.ema_row, ws)
        remaining_before = cold.total - cold.prefill_offset
        if not (CHUNK_MIN <= g <= CHUNK_MAX or g == remaining_before):
            raise AssertionError(("grant out of bounds", g, remaining_before))
        if g < CHUNK_MIN and g != remaining_before:
            raise AssertionError(("tiny non-tail grant", g, remaining_before))
        last = cold.prefill_offset + g >= cold.total
        if last:
            cold.prefill_done = True
            if self.arm != "H":
                cold.window.record(self.now, 1)
            cold.times.append(self.now)
            cold.emitted += 1
            cold.first_token = self.now
            if cold.emitted >= cold.max_tokens:
                cold._terminal("Length", self.now)
            self.events.append(("cold_first_token", self.now, cold.seq_id))
        cold.prefill_offset += g
        on_time = True
        for d in decs:
            ok = d.emit(self.now, self._count(d), record=True)
            on_time = on_time and ok
        if cold.prefill_done and cold in self.colds:
            self.colds.remove(cold)
            self.decoders.append(cold)
        if self.now - cold.progress_at > GAP:
            on_time = False
        cold.progress_at = self.now
        if cold in self.colds and cold.terminal is None and not on_time:
            cold.refusal_reason = "mixed prefill exceeded decode or progress deadline"
            cold.refusal_rows = cold.prefill_offset
            cold._terminal("Rejected", self.now)
        self.events.append(("mixed", start, self.now, g, len(decs)))
        self._complete_pending(self.now)
        while (self.delays_after_mixed and
               self.mixed_steps == self.delays_after_mixed[0][0]):
            _, dur = self.delays_after_mixed.pop(0)
            self.step_id += 1
            dstart = self.now
            self.now += dur
            self.events.append(("delay", dstart, self.now, dur))

    def _reject_cold(self, cold, reason):
        cold.refusal_reason = reason
        cold.refusal_rows = cold.prefill_offset
        cold._terminal("Rejected", self.now)

    def _run_solo_prefill(self, cold):
        self._begin_engine_step("solo")
        start = self.now
        r = min(cold.total - cold.prefill_offset, SOLO_CHUNK)
        self.now += r * SOLO_ROW_US
        cold.prefill_offset += r
        self.events.append(("solo_prefill", start, self.now, r))
        if cold.prefill_offset >= cold.total:
            cold.prefill_done = True
            if self.arm != "H":
                cold.window.record(self.now, 1)
            cold.times.append(self.now)
            cold.emitted += 1
            cold.first_token = self.now
            if cold.emitted >= cold.max_tokens:
                cold._terminal("Length", self.now)
            self.events.append(("cold_first_token", self.now, cold.seq_id))
            self.colds.remove(cold)
            self.decoders.append(cold)
        self._complete_pending(self.now)

    def _drain_terminals(self):
        for seq in list(self.decoders):
            if seq.terminal is not None and not seq.pending:
                self.decoders.remove(seq)
                self.finished_seqs.append(seq)
                seq.pending = True
                self.pending.append(seq)
        for seq in list(self.colds):
            if seq.terminal is not None and not seq.pending:
                self.colds.remove(seq)
                self.finished_seqs.append(seq)
                seq.pending = True
                self.pending.append(seq)

    def _fast_forward_decoders(self):
        """Pure-decode remaining output analytically, preserving emissions,
        windows, pending-cancel completion timing and step count."""
        decs = [d for d in self.decoders if d.terminal is None]
        if not decs or self.colds or self.queue:
            return False
        steps = 0
        while True:
            self._drain_terminals()
            decs = [d for d in self.decoders if d.terminal is None]
            if not decs:
                break
            steps += 1
            if steps > 100_000:
                raise RuntimeError("fast-forward bound")
            self.step_id += 1
            self.engine_steps += 1
            self.now += self.decode
            self.ema_decode = ema_update(self.ema_decode, self.decode)
            for d in decs:
                d.emit(self.now, self._count(d), record=self.arm != "H")
            self.pure_steps += 1
            self._complete_pending(self.now)
        if self.pending:
            self._standalone_cancel([("complete", 0, "drain")],
                                    complete_pending=True, record=False)
        return True

    def step(self):
        self._loop_top()
        self._admit()
        decs = [d for d in self.decoders if d.terminal is None]
        colds = [c for c in self.colds if c.terminal is None]
        has_decode = bool(decs)
        has_prefill = bool(colds)
        if has_decode and has_prefill:
            cold = min(colds, key=lambda c: c.progress_at)
            if self.arm == "H":
                upcoming = self.step_id + 1
                for d in decs:
                    d.window.begin_step(upcoming)
            g = self._probe_grant(cold)
            if self.arm == "D221":
                target = min(cold.total - cold.prefill_offset,
                             (len(decs) * self.ema_row) // 10 + 1)
                fixed = self.ema_decode + FIXED_US + len(decs) * self.ema_row
                min_dur = fixed + CHUNK_MIN * self.ema_row
                age = self.now - cold.progress_at
                if g is None or g < target:
                    age_binding = False
                    if g is not None:
                        cap_eff = min(512, 8192 - len(decs),
                                      cold.total - cold.prefill_offset)
                        limit_age = min(120_000, max(0, GAP - age))
                        g_age = min(max(0, (limit_age - fixed) // self.ema_row),
                                    cap_eff)
                        age_binding = (g == g_age and age > 0 and
                                       (GAP - age) < 120_000)
                    if (not age_binding) and age + self.decode + min_dur <= GAP:
                        self._run_pure_decode()
                        return
                    if g is None:
                        self._reject_cold(cold,
                            "mixed prefill cannot meet decode or progress deadline")
                        return
            else:
                if g is None:
                    self._reject_cold(cold,
                        "mixed prefill cannot meet decode or progress deadline")
                    return
            self._run_mixed(cold, g)
        elif has_decode:
            self._run_pure_decode()
        elif has_prefill:
            cold = min(colds, key=lambda c: c.progress_at)
            self._run_solo_prefill(cold)
        elif self.pending:
            self._standalone_cancel([("complete", 0, "drain")],
                                    complete_pending=True, record=False)
        elif self.queue and self.queue[0]["arrival"] > self.now:
            # advance to next door arrival (no other active work)
            self.now = self.queue[0]["arrival"]

    def run(self):
        while True:
            if not self.pending and not self.decoders and not self.colds:
                if not self.queue:
                    break
                if self.queue[0]["arrival"] <= self.now:
                    self.step()
                    continue
                self.now = self.queue[0]["arrival"]
                continue
            if not self.colds and not self.queue and self.decoders:
                if self._fast_forward_decoders():
                    break
            self.step()
            if self.engine_steps > 100_000:
                raise RuntimeError("step bound exceeded")
        self._loop_top()
        if self.pending:
            self._standalone_cancel([("complete", 0, "drain")],
                                    complete_pending=True, record=False)
        # worker shutdown drops any remaining parked entry and orphan state
        if self.parked and self.parked["lease_held"]:
            self.parked["lease_held"] = False
            self.parked["release_at"] = self.now
        return self.result()

    def result(self):
        streams = []
        cold_first = [e for e in self.events if e[0] == "cold_first_token"]
        first_cold_time = min((e[1] for e in cold_first), default=None)
        for s in self.all_seqs:
            if not s.times:
                continue
            done = s.done_at if s.done_at is not None else self.now
            a = audit_stream(s.times, done)
            before = (sum(1 for t in s.times if t <= first_cold_time)
                      if first_cold_time is not None else None)
            streams.append(dict(seq_id=s.seq_id, tokens=len(s.times),
                                tokens_at_cold=before,
                                first=s.times[0], last=s.times[-1], done=done,
                                min_window=a["min"], bad_starts=a["bad"],
                                worst_gap=a["worst_gap"],
                                terminal=s.terminal or "Active"))
        admits = [e for e in self.events if e[0] == "admit"]
        # door accounting: every sequence must have lease released except
        # no-cancel parked helper released at shutdown.
        open_leases = sum(1 for s in self.all_seqs if s.lease_held)
        parked_open = 1 if (self.parked and self.parked["lease_held"]) else 0
        min_chunk = min((g["rows"] for g in self.grants), default=None)
        max_chunk = max((g["rows"] for g in self.grants), default=None)
        cold_info = []
        for e in self.events:
            if e[0] == "admit":
                seq_id = e[2]
                cf = next((x[1] for x in cold_first if x[2] == seq_id), None)
                ref = next((r for r in self.refusals if r["seq_id"] == seq_id), None)
                arrival = next((j for j in self.initial_cold_arrivals
                                if j[0] == seq_id), (None, None))[1]
                cold_info.append(dict(seq_id=seq_id, arrival=arrival,
                                      admitted=e[1], anchor=e[3],
                                      queue_wait=e[1] - arrival if arrival is not None else None,
                                      first_token=cf,
                                      refusal=ref["time"] if ref else None,
                                      cold_time=((cf - arrival) if cf and arrival is not None else
                                                 (ref["time"] - arrival if ref and arrival is not None else None))))
        return dict(
            label=self.label, arm=self.arm, n=self.n, decode=self.decode,
            case=self.case, cold_max=self.cold_max, dec_max=self.dec_max,
            divergent=self.divergent, queue_delay=self.queue_delay,
            queue_wait=self.queue_wait, cold_count=self.cold_count,
            delays=len(self.delays),
            steps=self.step_id, mixed_steps=self.mixed_steps,
            pure_steps=self.pure_steps, grants_rows=sum(g["rows"] for g in self.grants),
            min_chunk=min_chunk, max_chunk=max_chunk,
            row_end=self.ema_row, engine_row_end=self.engine_row,
            refusals=self.refusals, cold_info=cold_info,
            cancel_steps=[(a, b, c) for a, b, c in self.cancel_steps],
            streams=streams, open_leases=open_leases + parked_open,
            cold_arrival=self.cold_arrival,
            cold_time_us=(cold_first[0][1] - self.cold_arrival) if cold_first else None,
            cold_refusal_us=self.refusals[0]["time"] if self.refusals else None,
            door=dict(submitted=self.cold_count,
                      admitted=sum(1 for e in self.events if e[0] == "admit"),
                      completed=sum(1 for s in self.all_seqs if s.seq_id > 1 + self.n
                                    and s.first_token is not None and s.terminal == "Length"),
                      refused=len(self.refusals),
                      leases_open=open_leases + parked_open),
            time_end=self.now,
        )


def run_case(**kw):
    return Replay(**kw).run()


def print_a155():
    for arm in ("H", "D172"):
        for case in ("none", "purge", "expiry"):
            for decode in (10000, 9750):
                rep = Replay(arm=arm, n=2, decode=decode, case=case,
                             cold_max=1, dec_max=1000)
                r = rep.run()
                st = sorted([s for s in r["streams"] if s["seq_id"] in (2, 3)],
                            key=lambda s: s["seq_id"])
                d1, d2 = st[0], st[1]
                canc = r["cancel_steps"]
                cs = canc[0][0] if canc else None
                nxt = None
                if cs is not None:
                    for g in rep.grants:
                        if g["step_id"] == cs + 1:
                            nxt = g["rows"]
                done = r["cold_refusal_us"] if r["cold_refusal_us"] is not None else r["cold_time_us"]
                print(arm, case, decode,
                      (cs, canc[0][1] if canc else None, nxt),
                      len(rep.grants), r["grants_rows"], done,
                      (d1["min_window"], d1["bad_starts"]),
                      (d2["min_window"], d2["bad_starts"]),
                      (d1["done"], d2["done"]))


def matrix():
    out = []
    scenarios = []
    for arm in ("H", "D172", "D221"):
        for case in ("purge", "expiry"):
            scenarios.append(dict(arm=arm, n=2, decode=9750, case=case))
        scenarios.append(dict(arm=arm, n=2, decode=10000, case="purge"))
        scenarios.append(dict(arm=arm, n=2, decode=9750, case="none"))
        # multiple delayed standalone engine steps (25 ms each): early during
        # decode-only lead and late during concurrent cold prefill
        scenarios.append(dict(arm=arm, n=2, decode=9750, case="purge",
                              interruptions=(1_500_000, 3_000_000)))
        scenarios.append(dict(arm=arm, n=2, decode=9750, case="purge",
                              interruptions=(10_000_000, 20_000_000, 30_000_000)))
        # divergent decoder speeds (fast stream accepts 2 tokens/step, slow 1)
        scenarios.append(dict(arm=arm, n=2, decode=9750, case="purge",
                              divergent=[2, 1]))
        scenarios.append(dict(arm=arm, n=2, decode=9750, case="purge",
                              divergent=[1, 2]))
        for n in (4, 8):
            scenarios.append(dict(arm=arm, n=n, decode=9750, case="purge"))
            scenarios.append(dict(arm=arm, n=n, decode=9750, case="expiry"))
            scenarios.append(dict(arm=arm, n=n, decode=9750, case="purge",
                                  divergent=[2] + [1] * (n - 1)))
        # queued cold arrival / door accounting: arrival delayed 300 ms and
        # submission-to-admission wait 300 ms
        scenarios.append(dict(arm=arm, n=2, decode=9750, case="purge",
                              queue_delay=300_000))
        scenarios.append(dict(arm=arm, n=2, decode=9750, case="purge",
                              queue_wait=300_000))
        scenarios.append(dict(arm=arm, n=2, decode=9750, case="purge",
                              cold_count=2, cold_max=8192))
        # 25 ms interrupted engine steps inserted immediately after a mixed step
        scenarios.append(dict(arm=arm, n=2, decode=9750, case="purge",
                              delays_after_mixed=((100, 25_000), (300, 25_000),
                                                  (500, 25_000))))
        scenarios.append(dict(arm=arm, n=2, decode=9750, case="purge",
                              delays_after_mixed=((100, 25_000), (100, 25_000),
                                                  (100, 25_000))))
        for n in (4, 8):
            scenarios.append(dict(arm=arm, n=n, decode=9750, case="purge",
                                  delays_after_mixed=((100, 25_000), (300, 25_000))))
    for sc in scenarios:
        tag = []
        if sc.get('divergent'):
            tag.append('div' + '-'.join(map(str, sc['divergent'])))
        if sc.get('interruptions'):
            tag.append('int' + '-'.join(str(x // 1_000_000) for x in sc['interruptions']))
        if sc.get('delays_after_mixed'):
            tag.append('dam' + '-'.join(f'{i}:{d}' for i, d in sc['delays_after_mixed']))
        if sc.get('queue_delay'):
            tag.append(f'qd{sc["queue_delay"]}')
        if sc.get('queue_wait'):
            tag.append(f'qw{sc["queue_wait"]}')
        if sc.get('cold_count', 1) > 1:
            tag.append(f'cc{sc["cold_count"]}')
        if tag:
            sc = dict(sc)
            base = sc.get('label') or f"{sc['arm']}-n{sc['n']}-d{sc['decode']}-{sc['case']}"
            sc['label'] = base + '-' + '-'.join(tag)
        out.append(run_case(**sc))
    # divergent slow-stream check at 10000 us decode and 8 decoders with fast stream
    out.append(run_case(arm="D221", n=2, decode=10000, case="purge",
                        divergent=[2, 1], label="D221-n2-d10000-div21"))
    out.append(run_case(arm="D221", n=8, decode=10000, case="purge",
                        divergent=[2] + [1] * 7, label="D221-n8-d10000-div21"))
    # minimal infeasibility witness with fixed calls: one contiguous post-admission
    # delayed step of 235,000 us exceeds the progress budget
    # (n=2 minimum mixed step = 9750+2000+(2+16)*250 = 16250 us -> 233750 us max).
    # minimal integer witness at mixed step 100: 91,000 us recovers by pure
    # decode lead; 91,001 us exceeds the slack-recovery budget and is refused.
    out.append(run_case(arm="D221", n=2, decode=9750, case="purge",
                        delays_after_mixed=((100, 91_000),),
                        label="D221-boundary-delay91000us"))
    out.append(run_case(arm="D221", n=2, decode=9750, case="purge",
                        delays_after_mixed=((100, 91_001),),
                        label="D221-witness-delay91001us"))
    # progress-deadline bound: 235 ms contiguous delay leaves < minimum step
    # before the 250 ms cold progress deadline.
    out.append(run_case(arm="D221", n=2, decode=9750, case="purge",
                        delays_after_mixed=((100, 235_000),),
                        label="D221-witness-delay235ms"))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a155", action="store_true")
    ap.add_argument("--matrix", action="store_true")
    ap.add_argument("--json", default=None)
    ap.add_argument("--summary", action="store_true")
    args = ap.parse_args()
    if args.a155:
        print_a155()
        return
    reps = matrix() if args.matrix else [run_case()]
    if args.summary:
        for r in reps:
            firsts = [(s["seq_id"], s["tokens"], s["tokens_at_cold"],
                       s["min_window"], s["bad_starts"], s["worst_gap"])
                      for s in r["streams"]]
            print(json.dumps({k: r[k] for k in (
                "label", "arm", "n", "decode", "case", "divergent",
                "queue_delay", "queue_wait", "cold_count", "mixed_steps", "pure_steps",
                "grants_rows", "min_chunk", "max_chunk", "row_end",
                "refusals", "cold_info", "open_leases", "cold_time_us",
                "cold_refusal_us", "cancel_steps", "door")}, sort_keys=True))
            print("  streams:", firsts)
    if args.json:
        with open(args.json, "w") as f:
            for r in reps:
                f.write(json.dumps(r, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
