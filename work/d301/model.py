#!/usr/bin/env python3
"""D301 independent integer event model of H+MB8 and the D301 deferral delta.

Source-traced against H = reference-v8/control-plane (src/ffi.rs,
src/scheduler.rs, src/session.rs) + MB8 mb8-cohort-finish.patch + D301
active admission reservation. No Rust/Cargo, no network, no real payloads.

Modes:
  defer_mode="none"   : H+MB8 control (D288 actual worker model)
  defer_mode="active" : D301 candidate (admit newcomer, reserve it out of dispatch)
  defer_mode="queue"  : rejected queue-only alternative (newcomer stays queued)
"""
from collections import deque

COLD = 409_600
SHORT = 1_024
SOLO = 4_096
SLOTS = 256
MIN_CHUNK = 16
MAX_CHUNK = 512
DECODE_FLOOR_US = 51_321      # 70_400 * 0.9^3 after turn-1 decode steps
ROW_FLOOR_US = 10
STEP_BUDGET_US = 120_000
MIXED_GAP_US = 250_000
FLOOR = 400
WINDOW_US = 10_000_000
RING = 8_192


def turn1_base():
    return [7000 + i for i in range(764)]


def checkpoint_tokens():
    return [7000 + i for i in range(768)]


def returning_prompt(fixed_prefix=False):
    if fixed_prefix:
        return turn1_base() + [1000, 1001, 1002, 1003] + [8000 + i for i in range(164)]
    return checkpoint_tokens() + [8000 + i for i in range(164)]


class Lease:
    def __init__(self, model, admitted_at, label):
        self.model = model
        self.admitted_at = admitted_at
        self.label = label
        self.released = False
        self.release_calls = 0
        model.running += 1

    def release(self):
        self.release_calls += 1
        if self.released:
            return False
        self.released = True
        self.model.running -= 1
        return True


class Job:
    def __init__(self, logical, cls, user, input_tokens, input_len, max_tokens,
                 request_chunk, prefix_tokens=0, total=0, session=None,
                 park_on_finish=False, visible=True, admitted_at=0, lease=None,
                 cancel=False, refused=False, submit_batch=0, ordinal=0):
        self.logical = logical
        self.cls = cls
        self.user = user
        self.input_tokens = input_tokens
        self.input_len = input_len
        self.max_tokens = max_tokens
        self.request_chunk = request_chunk
        self.prefix_tokens = prefix_tokens
        self.total = total if total != 0 else input_len - prefix_tokens
        self.session = session
        self.park_on_finish = park_on_finish
        self.visible = visible
        self.admitted_at = admitted_at
        self.lease = lease
        self.cancel = cancel
        self.refused = refused
        self.submit_batch = submit_batch
        self.ordinal = ordinal


class Parked:
    def __init__(self, key, seq_id, last_pos, total_len, emitted_total, tokens,
                 lease, last_used):
        self.key = key
        self.seq_id = seq_id
        self.last_pos = last_pos
        self.total_len = total_len
        self.emitted_total = emitted_total
        self.tokens = tokens
        self.lease = lease
        self.last_used = last_used


class Seq:
    def __init__(self, job, seq_id, resumed, matched_prefix, emitted_base, verified_tokens):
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
        self.resumed = resumed
        self.emitted_base = emitted_base
        self.count = 0
        self.gen_start = job.input_len
        self.last_pos = (job.input_len - 1) if not resumed else (self.prefix_tokens - 1)
        self.touched_engine = resumed
        self.terminal = None
        self.progress_at = job.admitted_at
        self.tool_reserved = True
        self.visible = 0
        self.first_visible = None
        self.first_emit = None
        self.first_pos = None
        self.first_flags = None
        self.first_grant_batch = None
        self.emits = []
        self.session_key = job.session
        self.park_on_finish = job.park_on_finish
        self.session_tokens = None
        if job.session is not None:
            self.session_tokens = list(job.input_tokens)


class Model:
    def __init__(self, *, name, max_batch_seqs=64, max_seqs=256, cold_max_tokens=2,
                 returning=False, returning_max_tokens=2, newcomer_len=None,
                 cancel_returning=False, cancel_cohort=False, returning_at=803,
                 cancel_at_batch=None, cancel_logical=None, cancel_cohort_at=None,
                 strict_session_hash=True, fixed_returning_prefix=False,
                 record_events=True, defer_mode="none", ttl_us=None, step_us=0,
                 block_batches=None, fail_batches=None, fail_fatal=True,
                 d258_repair=False):
        self.name = name
        self.max_batch_seqs = max_batch_seqs
        self.max_seqs = max_seqs
        self.cold_max_tokens = cold_max_tokens
        self.returning = returning
        self.returning_max_tokens = returning_max_tokens
        self.newcomer_len = newcomer_len
        self.cancel_returning = cancel_returning
        self.cancel_cohort = cancel_cohort
        self.returning_at = returning_at
        self.cancel_at_batch = cancel_at_batch
        self.cancel_logical = cancel_logical
        self.cancel_cohort_at = cancel_cohort_at
        self.strict_session_hash = strict_session_hash
        self.fixed_returning_prefix = fixed_returning_prefix
        self.record_events = record_events
        self.defer_mode = defer_mode
        self.ttl_us = ttl_us
        self.step_us = step_us
        self.block_batches = dict(block_batches or {})
        self.fail_batches = set(fail_batches or [])
        self.fail_fatal = fail_fatal
        self.d258_repair = d258_repair

        self.active = []
        self.queue = deque()
        self.parked = {}
        self.pending_cancels = []
        self.orphan_cancels = []
        self.batches = 0
        self.step_id = 0
        self.next_seq_id = 1
        self.cursor = 1
        self.running = 0
        self.now_us = 0
        self.broken = False
        self.broken_handled = False
        self.failed_steps = 0
        self.expiries = []
        self.orphan_steps = []
        self.outcomes = []
        self.outcome_ids = set()
        self.client_refusals = []
        self.grants = []
        self.cancels = []
        self.events = []
        self.arrivals = {}
        self.cancel_schedule = {}
        self.expected = None
        self.turn1_job = None
        self.returning_job = None
        self.newcomer_job = None
        self.cold_jobs = []
        self.closed = False
        self.purged_users = set()

    def ev(self, event, **kw):
        if self.record_events:
            self.events.append({"batch": self.batches, "t": self.now_us,
                                "event": event, **kw})

    # ---------- scheduler submit ----------
    def submit(self, job, at_batch, ordinal):
        job.submit_batch = at_batch
        job.ordinal = ordinal
        if self.running + 1 > self.max_seqs:
            self.client_refusals.append((job.logical, "Capacity", at_batch))
            job.refused = True
            self.ev("client_refusal", logical=job.logical, cls=job.cls,
                    submit_batch=at_batch, reason="Capacity")
            return False
        job.admitted_at = at_batch
        job.lease = Lease(self, at_batch, f"lease-{job.logical}")
        self.queue.append(job)
        self.ev("arrival", logical=job.logical, cls=job.cls,
                submit_batch=at_batch, queued=True)
        return True

    # ---------- MB8 + D301 predicates ----------
    @staticmethod
    def cohort_finish_reserved(active):
        unfinished = 0
        for s in active:
            if s.deferred:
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
    def release_finished_cohort(active):
        def held(s):
            return (not s.deferred) and (not s.prefill_done) and s.terminal is None \
                and s.offset >= s.total
        if not any(held(s) for s in active):
            return False
        rows_left = any((not s.deferred) and (not s.prefill_done)
                        and s.terminal is None and s.offset < s.total for s in active)
        if rows_left and Model.cohort_finish_reserved(active):
            return False
        for s in active:
            if held(s):
                s.prefill_done = True
        return True

    @staticmethod
    def has_unfinished_cold(active):
        return any((not s.deferred) and s.total >= COLD
                   and not s.prefill_done and s.terminal is None for s in active)

    @staticmethod
    def release_deferred(active):
        if Model.has_unfinished_cold(active):
            return False
        changed = False
        for s in active:
            if s.deferred:
                s.deferred = False
                changed = True
        return changed

    def prefill_key(self, idx, s, cursor, has_decode, prioritize_short):
        remaining = max(0, s.total - s.offset)
        if has_decode:
            priority = (bool(prioritize_short and s.total > SHORT), 0)
        else:
            priority = (s.offset == 0, remaining)
        return (not s.prefill_yoco, priority, s.id < cursor, s.id, idx)

    def choose_prefill(self, cursor, has_decode, cold=None):
        prioritize_short = cold is not None and self.active[cold].offset > 0
        best = None
        for idx, s in enumerate(self.active):
            if s.deferred or s.prefill_done or s.terminal is not None:
                continue
            key = self.prefill_key(idx, s, cursor, has_decode, prioritize_short)
            if best is None or key < best[0]:
                best = (key, idx)
        return None if best is None else best[1]

    @staticmethod
    def budget_chunk(remaining):
        headroom = max(0, STEP_BUDGET_US - DECODE_FLOOR_US)
        cost = max(ROW_FLOOR_US, 10)
        raw = headroom // cost
        cap = min(remaining, MAX_CHUNK)
        if raw >= cap:
            chunk = cap
        elif raw >= MIN_CHUNK:
            chunk = raw
        else:
            chunk = MIN_CHUNK if MIN_CHUNK < cap else cap
        floor = min(remaining, MIN_CHUNK)
        chunk = max(chunk, floor)
        chunk = min(chunk, MAX_CHUNK)
        if chunk < remaining and remaining <= MAX_CHUNK and remaining - chunk < MIN_CHUNK:
            chunk = remaining
        return chunk

    def planned_chunk(self, s, has_decode):
        remaining = max(0, s.total - s.offset)
        full_chunk = (not has_decode) and (not s.prefill_mixed)
        if full_chunk or s.prefill_yoco:
            if SOLO > 4096 and remaining > 4096 and remaining < 4096 + 2048:
                cap = 4096
            else:
                cap = SOLO
        else:
            cap = min(self.budget_chunk(remaining), max(s.request_chunk, 1))
        return max(min(remaining, cap), 1)

    def choose_prefill_reserved(self, cursor, has_decode, reserve):
        if not reserve:
            return self.choose_prefill(cursor, has_decode, None)

        def pick(avoid_finish):
            best = None
            for idx, s in enumerate(self.active):
                if s.deferred or s.prefill_done or s.terminal is not None or s.offset >= s.total:
                    continue
                if avoid_finish and s.offset + self.planned_chunk(s, has_decode) >= s.total:
                    continue
                key = self.prefill_key(idx, s, cursor, has_decode, False)
                if best is None or key < best[0]:
                    best = (key, idx)
            return None if best is None else best[1]

        got = pick(True)
        return got if got is not None else pick(False)

    def oldest_cold(self):
        best = None
        for idx, s in enumerate(self.active):
            if s.deferred:
                continue
            if s.total >= COLD and not s.prefill_done and s.terminal is None:
                if best is None or (s.progress_at, s.id) < (self.active[best].progress_at,
                                                            self.active[best].id):
                    best = idx
        return best

    # ---------- outcomes / emissions ----------
    def complete_job(self, job, result, parked=False, seq=None):
        if job.logical in self.outcome_ids:
            raise AssertionError(("duplicate callback", job.logical))
        self.outcome_ids.add(job.logical)
        kind, tokens = result
        if seq is not None:
            first_visible = seq.first_visible
            first_grant = seq.first_grant_batch
            seq_id = seq.id
        else:
            first_visible = None
            first_grant = None
            seq_id = 0
        self.outcomes.append({
            "id": job.logical, "cls": job.cls, "kind": kind, "tokens": tokens,
            "done_batch": self.batches, "seq_id": seq_id,
            "first_visible": first_visible, "first_grant": first_grant,
            "parked": parked, "submit_batch": job.submit_batch,
        })
        if not parked and job.lease is not None:
            job.lease.release()
            job.lease = None
        self.ev("completion", logical=job.logical, cls=job.cls, kind=kind,
                tokens=tokens, done_batch=self.batches, parked=parked, seq_id=seq_id)
        if self.expected is not None and len(self.outcomes) >= self.expected:
            self.closed = True

    def emit(self, s, token_id):
        if s.terminal is not None:
            raise AssertionError(("emit terminal", s.id, s.terminal))
        idx = s.count
        s.emits.append((self.batches, self.step_id, idx))
        if s.first_emit is None:
            s.first_emit = self.batches
        if s.job.visible:
            s.visible += 1
            if s.first_visible is None:
                s.first_visible = self.batches
                self.ev("first_visible", logical=s.logical, cls=s.cls,
                        seq_id=s.id, batch=self.batches)
        s.count += 1
        s.last_pos = s.gen_start + idx
        if s.session_tokens is not None:
            s.session_tokens.append(token_id)
        if s.count >= s.max_tokens:
            s.terminal = ("length", s.count)
        self.ev("emit", logical=s.logical, cls=s.cls, seq_id=s.id,
                batch=self.batches, index=idx)

    def grant(self, s, chunk, flags, late, n_decode):
        pos = s.prefix_tokens + s.offset
        if s.first_pos is None:
            s.first_pos = pos
            s.first_flags = flags
            s.first_grant_batch = self.batches + 1
        self.grants.append({
            "batch": self.batches + 1, "step_id": self.step_id + 1,
            "seq": s.id, "logical": s.logical, "cls": s.cls,
            "pos": pos, "count": chunk, "flags": flags,
            "late": late, "n_decode": n_decode,
        })
        self.ev("grant", logical=s.logical, cls=s.cls, seq_id=s.id,
                batch=self.batches + 1, pos=pos, count=chunk, flags=flags,
                n_decode=n_decode)

    def call_step(self, cancels_here=(), grant_cb=None, emit_seqs=None):
        self.batches += 1
        b = self.batches
        block = self.block_batches.get(b, 0)
        # arrivals and cancel flags are test actions during a blocked mock step
        if b in self.arrivals:
            for job in self.arrivals.pop(b):
                if not job.refused:
                    self.queue.append(job)
        if b in self.cancel_schedule:
            for job in self.cancel_schedule.pop(b):
                job.cancel = True
                self.ev("cancel_flag", logical=job.logical, cls=job.cls, batch=b)
        if b in self.fail_batches:
            self.failed_steps += 1
            self.fail_batches.discard(b)
            if self.fail_fatal:
                self.broken = True
            self.ev("step_failure", batch=b, fatal=self.fail_fatal)
            self.now_us += self.step_us + block
            return False
        self.step_id += 1
        for c in cancels_here:
            self.cancels.append((b, c))
            self.ev("cancel_slot", seq_id=c, batch=b)
        self.now_us += self.step_us + block
        return True

    def pack_staged_cancels(self, base_slots):
        room = max(0, SLOTS - base_slots)
        take = min(room, len(self.pending_cancels))
        packed = self.pending_cancels[:take]
        del self.pending_cancels[:take]
        return packed

    def complete_packed(self, packed):
        for item in packed:
            job, result, seq = item
            self.complete_job(job, result, parked=False, seq=seq)

    def fail_packed(self, packed, err_kind):
        for item in packed:
            job, result, seq = item
            self.orphan_cancels.append((seq.id, seq.last_pos))
            self.complete_job(job, (err_kind, 0), parked=False, seq=seq)

    def abort_work(self, err_kind):
        seqs = self.active
        self.active = []
        if not self.broken:
            touched = [s for s in seqs if s.touched_engine]
            if touched:
                # send_cancel_only chunks; D275 max 256 slots
                for i in range(0, len(touched), SLOTS):
                    chunk = touched[i:i + SLOTS]
                    self.call_step(cancels_here=[s.id for s in chunk])
        for s in seqs:
            self.complete_job(s.job, (err_kind, 0), parked=False, seq=s)

    # ---------- dispatch ----------
    def run_prefill(self):
        if self.release_finished_cohort(self.active):
            self.ev("release_finished_cohort", released=True)
            return
        has_decode = any((not s.deferred) and s.prefill_done and s.terminal is None
                         for s in self.active)
        reserve = (not has_decode) and self.cohort_finish_reserved(self.active)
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
            full_chunk and s.terminal is None and
            not self.pending_cancels and
            (not s.resumed or remaining > 128) and
            ((non_deferred == 1 and not has_other_ready) or remaining <= SOLO))
        chunk_cap = self.planned_chunk(s, has_decode)
        chunk = max(min(remaining, chunk_cap), 1)
        last = offset + chunk == total
        flags = (0 if s.resumed else (2 if offset == 0 else 0)) | ((4 | 1) if last else 0)
        late = 1 if can_yoco else 0
        packed = [] if can_yoco else self.pack_staged_cancels(1)
        self.grant(s, chunk, flags, late, 0)
        if not self.call_step(cancels_here=[item[2].id for item in packed]):
            self.fail_packed(packed, "rejected")
            self.abort_work("rejected")
            return
        self.complete_packed(packed)
        s.touched_engine = True
        s.offset = offset + chunk
        if last:
            s.prefill_done = not self.cohort_finish_reserved(self.active)
            s.prefill_yoco = False
            token_id = 1000 + s.emitted_base + s.count
            self.emit(s, token_id)
        elif can_yoco:
            s.prefill_yoco = True

    def mixed_grant_refused(self, n_decodes):
        fixed = DECODE_FLOOR_US + 2000 + ROW_FLOOR_US * n_decodes
        minimum = fixed + ROW_FLOOR_US * MIN_CHUNK
        extra = max(0, min(fixed + ROW_FLOOR_US * MAX_CHUNK, STEP_BUDGET_US) - minimum)
        return minimum * FLOOR + extra * 2 > WINDOW_US

    def run_mixed(self):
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
                self.active[cold].terminal = ("deadline", 0)
                self.ev("mixed_refusal", logical=self.active[cold].logical,
                        cls=self.active[cold].cls, seq_id=self.active[cold].id,
                        batch=self.batches, chosen=self.active[chosen].logical,
                        n_decode=n_decode,
                        reason="minimum*FLOOR+extra*2 > WINDOW")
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
        packed = self.pack_staged_cancels(1 + n_decode)
        self.grant(s, chunk, flags, 0, n_decode)
        if not self.call_step(cancels_here=[item[2].id for item in packed]):
            self.fail_packed(packed, "rejected")
            self.abort_work("rejected")
            return
        self.complete_packed(packed)
        s.touched_engine = True
        s.offset += chunk
        if last:
            s.prefill_done = True
            s.prefill_yoco = False
            self.emit(s, 1000 + s.emitted_base + s.count)
        for i in decodes:
            d = self.active[i]
            d.touched_engine = True
            self.emit(d, 1000 + d.emitted_base + d.count)

    def run_decode(self):
        decodes = [i for i, s in enumerate(self.active)
                   if not s.deferred and s.prefill_done and s.terminal is None][:SLOTS]
        if not decodes:
            return
        decodes.sort()
        packed = self.pack_staged_cancels(len(decodes))
        self.grant_decode_step(decodes)
        if not self.call_step(cancels_here=[item[2].id for item in packed]):
            self.fail_packed(packed, "rejected")
            self.abort_work("rejected")
            return
        self.complete_packed(packed)
        for i in decodes:
            d = self.active[i]
            d.touched_engine = True
            self.emit(d, 1000 + d.emitted_base + d.count)

    def grant_decode_step(self, decodes):
        pass

    # ---------- lifecycle ----------
    def drain_terminals(self):
        i = 0
        while i < len(self.active):
            s = self.active[i]
            if s.terminal is None:
                i += 1
                continue
            self.active.pop(i)
            result = s.terminal
            should_park = (not self.broken) and s.touched_engine and s.park_on_finish \
                and s.session_key is not None
            if should_park and result[0] in ("length", "stop"):
                kind, tokens = result
                total_len = s.input_len + s.count
                emitted_total = s.emitted_base + s.count
                tokens_list = tuple(s.session_tokens)
                lease = s.job.lease
                s.job.lease = None
                self.complete_job(s.job, result, parked=True, seq=s)
                if s.session_key in self.parked:
                    old = self.parked.pop(s.session_key)
                    self.orphan_cancels.append((old.seq_id, old.last_pos))
                    if old.lease is not None:
                        old.lease.release()
                    self.ev("orphan_queued", seq_id=old.seq_id, pos=old.last_pos,
                            cause="replace_parked")
                self.parked[s.session_key] = Parked(
                    s.session_key, s.id, s.last_pos, total_len, emitted_total,
                    tokens_list, lease, self.now_us)
                self.ev("parked", logical=s.logical, cls=s.cls, seq_id=s.id,
                        batch=self.batches, total_len=total_len,
                        emitted_total=emitted_total, t_us=self.now_us)
                i = 0
                continue
            if s.touched_engine and not self.broken:
                self.pending_cancels.append((s.job, result, s))
                self.ev("pending_cancel", logical=s.logical, cls=s.cls,
                        seq_id=s.id, result=result[0], batch=self.batches)
            else:
                self.complete_job(s.job, result, parked=False, seq=s)
            i = 0

    def parked_matches(self, parked, job):
        if not self.strict_session_hash:
            return (parked.total_len == job.prefix_tokens
                    and job.input_len == parked.total_len + job.total)
        prefix_len = parked.total_len
        if prefix_len == 0 or prefix_len >= len(job.input_tokens):
            return False
        return tuple(job.input_tokens[:prefix_len]) == parked.tokens

    def expire_parked(self):
        if self.ttl_us is None:
            return
        expired = [k for k, p in self.parked.items()
                   if self.now_us - p.last_used >= self.ttl_us]
        for key in expired:
            entry = self.parked.pop(key)
            self.orphan_cancels.append((entry.seq_id, entry.last_pos))
            if entry.lease is not None:
                entry.lease.release()
            self.expiries.append({"key": key, "seq_id": entry.seq_id,
                                  "pos": entry.last_pos, "batch": self.batches,
                                  "t_us": self.now_us})
            self.ev("expired", seq_id=entry.seq_id, pos=entry.last_pos,
                    batch=self.batches, t_us=self.now_us)

    def admit(self):
        while len(self.active) < self.max_batch_seqs and not self.pending_cancels:
            if not self.queue:
                break
            if self.defer_mode == "queue" and self.cohort_finish_reserved(self.active):
                front = self.queue[0]
                if front.total < COLD:
                    self.ev("queue_deferred", logical=front.logical, cls=front.cls,
                            batch=self.batches)
                    break
            job = self.queue.popleft()
            if job.cancel:
                self.complete_job(job, ("cancel", 0), parked=False, seq=None)
                continue
            resumed = False
            matched_prefix = None
            emitted_base = 0
            verified_tokens = None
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
                    verified_tokens = True
                    self.ev("resume", logical=job.logical, cls=job.cls,
                            seq_id=seq_id, batch=self.batches,
                            prefix=matched_prefix)
                else:
                    self.orphan_cancels.append((parked.seq_id, parked.last_pos))
                    self.ev("session_resume_rejected", logical=job.logical,
                            cls=job.cls, parked_seq=parked.seq_id,
                            parked_total_len=parked.total_len,
                            request_prefix_len=len(job.input_tokens[:parked.total_len]),
                            prefix_tokens_match=(tuple(job.input_tokens[:parked.total_len])
                                                 == parked.tokens),
                            batch=self.batches)
                    if parked.lease is not None:
                        parked.lease.release()
                        parked.lease = None
                    seq_id = self.next_seq_id
                    self.next_seq_id += 1
            else:
                seq_id = self.next_seq_id
                self.next_seq_id += 1
            s = Seq(job, seq_id, resumed, matched_prefix, emitted_base, verified_tokens)
            s.progress_at = job.admitted_at
            if (self.defer_mode == "active"
                    and self.cohort_finish_reserved(self.active)
                    and s.total < COLD):
                s.deferred = True
            self.active.append(s)
            self.ev("admit", logical=job.logical, cls=job.cls, seq_id=seq_id,
                    batch=self.batches, resumed=resumed,
                    queued_wait=self.batches - job.submit_batch,
                    prefix_tokens=s.prefix_tokens, total=s.total,
                    offset=s.offset, deferred=s.deferred)

    def flush_orphan(self):
        while self.orphan_cancels:
            if self.broken:
                # send_cancel_only fails closed before taking a step.
                return
            chunk = self.orphan_cancels[:SLOTS]
            del self.orphan_cancels[:SLOTS]
            self.orphan_steps.append(self.batches + 1)
            self.ev("orphan_flush", seq_ids=[c[0] for c in chunk],
                    batch=self.batches + 1)
            self.call_step(cancels_here=[c[0] for c in chunk])

    def execute_cancels(self):
        while self.pending_cancels:
            chunk = self.pending_cancels[:SLOTS]
            del self.pending_cancels[:SLOTS]
            self.ev("execute_cancels", count=len(chunk), batch=self.batches + 1)
            if not self.call_step(cancels_here=[item[2].id for item in chunk]):
                self.fail_packed(chunk, "rejected")
                return
            self.complete_packed(chunk)

    def run(self, max_iters=200000):
        for _ in range(max_iters):
            self.flush_orphan()
            if self.closed:
                return self
            self.expire_parked()
            if self.broken:
                if not self.broken_handled:
                    for item in self.pending_cancels:
                        job, result, seq = item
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
                if self.closed:
                    return self
                return self
            for s in self.active:
                if s.terminal is None and s.job.cancel:
                    s.terminal = ("cancel", 0)
            self.drain_terminals()
            if len(self.active) < self.max_batch_seqs and not self.pending_cancels:
                self.admit()
            if self.defer_mode == "active":
                self.release_deferred(self.active)
            if not self.active:
                if self.pending_cancels:
                    self.execute_cancels()
                    continue
                if self.closed:
                    return self
                if self.queue:
                    continue
                if self.orphan_cancels and self.d258_repair:
                    continue
                if self.parked and self.ttl_us is not None:
                    # idle wait until timeout/expiry; model advances to expiry
                    next_t = min(p.last_used + self.ttl_us
                                 for p in self.parked.values())
                    self.now_us = max(self.now_us, next_t)
                    continue
                return self
            has_decode = any((not s.deferred) and s.prefill_done and s.terminal is None
                             for s in self.active)
            has_prefill = any((not s.deferred) and (not s.prefill_done)
                              and s.terminal is None for s in self.active)
            if has_decode and has_prefill:
                self.run_mixed()
            elif has_decode:
                self.run_decode()
            else:
                self.run_prefill()
        raise AssertionError("loop bound")

    # ---------- setup ----------
    def setup_d275(self):
        base = turn1_base()
        self.turn1_job = Job("T1", "turn1_parked", 9, base, len(base), 4, 16,
                             session=("sess", 9), park_on_finish=True)
        self.submit(self.turn1_job, 0, 0)
        for i in range(8):
            j = Job(str(i + 1), "cohort_cold", 20 + i, None, COLD,
                    self.cold_max_tokens, 16)
            self.arrivals.setdefault(4, []).append(j)
            self.cold_jobs.append(j)
        for j in self.cold_jobs:
            j.submit_batch = 4
            if self.running + 1 > self.max_seqs:
                j.refused = True
                self.client_refusals.append((j.logical, "Capacity", 4))
            else:
                j.admitted_at = 4
                j.lease = Lease(self, 4, f"lease-{j.logical}")
                self.ev("arrival", logical=j.logical, cls=j.cls,
                        submit_batch=4, queued=True)
        if self.returning:
            prompt = returning_prompt(self.fixed_returning_prefix)
            self.returning_job = Job("R", "returning_cached", 9, prompt, len(prompt),
                                     self.returning_max_tokens, 16,
                                     prefix_tokens=768, total=len(prompt) - 768,
                                     session=("sess", 9), park_on_finish=True)
            self.arrivals.setdefault(self.returning_at, []).append(self.returning_job)
        if self.newcomer_len is not None:
            self.newcomer_job = Job("N", "newcomer_nonprefix", 30, None,
                                    self.newcomer_len, 2, 16)
            self.arrivals.setdefault(self.returning_at, []).append(self.newcomer_job)
        at = self.returning_at
        for j in [self.returning_job, self.newcomer_job]:
            if j is None:
                continue
            j.submit_batch = at
            if self.running + 1 > self.max_seqs:
                j.refused = True
                self.client_refusals.append((j.logical, "Capacity", at))
                self.ev("client_refusal", logical=j.logical, cls=j.cls,
                        submit_batch=at, reason="Capacity")
            else:
                j.admitted_at = at
                j.lease = Lease(self, at, f"lease-{j.logical}")
                self.ev("arrival", logical=j.logical, cls=j.cls,
                        submit_batch=at, queued=True)
        if self.cancel_returning and self.returning_job is not None:
            self.cancel_schedule.setdefault(at, []).append(self.returning_job)
        if self.cancel_cohort:
            self.cancel_schedule.setdefault(at, []).extend(self.cold_jobs)
        if self.cancel_cohort_at is not None:
            self.cancel_schedule.setdefault(self.cancel_cohort_at, []).extend(self.cold_jobs)
        if self.cancel_at_batch is not None and self.cancel_logical is not None:
            target = self.returning_job if self.cancel_logical == "R" else self.newcomer_job
            self.cancel_schedule.setdefault(self.cancel_at_batch, []).append(target)
        self.expected = 1 + 8 + (1 if self.returning else 0) + (1 if self.newcomer_len is not None else 0)
        return self


def summarize(m):
    return sorted(
        [(o["id"], o["cls"], o["kind"], o["tokens"], o["done_batch"],
          o["first_visible"], o["first_grant"], o["seq_id"], o["parked"])
         for o in m.outcomes],
        key=lambda x: (isinstance(x[0], str), str(x[0])))


def outcome(m, logical):
    for o in m.outcomes:
        if o["id"] == logical:
            return o
    return None


def grants_after(m, batch):
    return [(g["batch"], g["logical"], g["seq"], g["pos"], g["count"], g["flags"])
            for g in m.grants if g["batch"] >= batch]


def first_diff_grant(a, b):
    ga, gb = a.grants, b.grants
    for i in range(max(len(ga), len(gb))):
        x = ga[i] if i < len(ga) else None
        y = gb[i] if i < len(gb) else None
        if x != y:
            return i, x, y
    return None


def run_case(name, **kw):
    return Model(name=name, **kw).setup_d275().run()


def main():
    print("D301 H+MB8 + admission-reservation model")
    print(f"deterministic refusal lower bound: decode_us={DECODE_FLOOR_US}, row_us={ROW_FLOOR_US}")

    # 0. Control: D288 actual baseline must reproduce 809/881/None and deadline.
    a = run_case("d288_default64", max_batch_seqs=64, cold_max_tokens=2,
                 returning=True, returning_max_tokens=2)
    assert outcome(a, "8")["kind"] == "deadline"
    assert outcome(a, "R")["done_batch"] == 816
    assert outcome(a, "R")["seq_id"] == 10
    a_cap = run_case("d288_capacity8", max_batch_seqs=8, cold_max_tokens=2,
                     returning=True, returning_max_tokens=2)
    assert outcome(a_cap, "R")["done_batch"] == 809
    assert outcome(a_cap, "R")["seq_id"] == 10
    a_np = run_case("d288_nonprefix", max_batch_seqs=64, cold_max_tokens=2,
                    returning=True, returning_max_tokens=2, newcomer_len=SHORT)
    assert outcome(a_np, "N")["done_batch"] == 881
    assert outcome(a_np, "N")["seq_id"] == 11
    a_8192 = run_case("d288_8192", max_batch_seqs=64, cold_max_tokens=8192,
                      returning=True, returning_max_tokens=2, record_events=False)
    assert outcome(a_8192, "R")["seq_id"] == 10
    assert outcome(a_8192, "R")["first_visible"] == 815
    assert outcome(a_8192, "8")["kind"] == "deadline"
    print("CONTROL D288 baseline: default64 R=816 seq10 cold8=deadline; capacity8 R=809; "
          "nonprefix N=881 seq11; 8192 R visible=815")

    # 1. D301 candidate default64 attach, mismatched history (D288 control).
    c = run_case("d301_default64", max_batch_seqs=64, cold_max_tokens=2,
                 returning=True, returning_max_tokens=2, defer_mode="active")
    assert all(outcome(c, str(i))["kind"] == "length" for i in range(1, 9))
    assert all(outcome(c, str(i))["tokens"] == 2 for i in range(1, 9))
    assert outcome(c, "R")["kind"] == "length"
    assert outcome(c, "R")["seq_id"] == 10  # mismatch still rejects resume/orphan
    assert any(s["seq_id"] == 10 and s["deferred"] for s in c.events
               if s["event"] == "admit")
    print("CANDIDATE default64:", summarize(c), "batches=", c.batches,
          "grants=", len(c.grants), "cancels=", len(c.cancels),
          "orphan_steps=", c.orphan_steps)

    # 2. D275 valid resume (fixed prefix) candidate.
    cfix = run_case("d301_fixed", max_batch_seqs=64, cold_max_tokens=2,
                    returning=True, returning_max_tokens=2, defer_mode="active",
                    fixed_returning_prefix=True)
    assert all(outcome(cfix, str(i))["kind"] == "length" for i in range(1, 9))
    assert outcome(cfix, "R")["kind"] == "length"
    assert outcome(cfix, "R")["seq_id"] == 1
    assert outcome(cfix, "R")["first_grant"] is not None
    assert not any(o["kind"] == "deadline" for o in cfix.outcomes)
    print("CANDIDATE fixed prefix:", summarize(cfix), "batches=", cfix.batches,
          "grants=", len(cfix.grants), "cancels=", len(cfix.cancels))

    # 3. Candidate default64 nonprefix newcomer (R + N both deferred).
    cnp = run_case("d301_nonprefix", max_batch_seqs=64, cold_max_tokens=2,
                   returning=True, returning_max_tokens=2, newcomer_len=SHORT,
                   defer_mode="active")
    assert all(outcome(cnp, str(i))["kind"] == "length" for i in range(1, 9))
    assert outcome(cnp, "R")["kind"] == "length"
    assert outcome(cnp, "N")["kind"] == "length"
    assert not any(o["kind"] == "deadline" for o in cnp.outcomes)
    print("CANDIDATE nonprefix:", summarize(cnp), "batches=", cnp.batches,
          "grants=", len(cnp.grants))

    # 4. Candidate 8192-token default64.
    c8192 = run_case("d301_8192", max_batch_seqs=64, cold_max_tokens=8192,
                     returning=True, returning_max_tokens=2, defer_mode="active",
                     record_events=False)
    assert all(outcome(c8192, str(i))["kind"] == "length"
               and outcome(c8192, str(i))["tokens"] == 8192 for i in range(1, 9))
    assert outcome(c8192, "R")["kind"] == "length"
    assert not any(o["kind"] == "deadline" for o in c8192.outcomes)
    print("CANDIDATE 8192:", summarize(c8192), "batches=", c8192.batches)

    # 5. Capacity8 controls: existing cold preserved, queue wait unchanged.
    cap = run_case("d301_capacity8", max_batch_seqs=8, cold_max_tokens=2,
                   returning=True, returning_max_tokens=2, defer_mode="active")
    assert all(outcome(cap, str(i))["kind"] == "length" for i in range(1, 9))
    assert outcome(cap, "R")["kind"] == "length"
    assert outcome(cap, "R")["seq_id"] == 10
    print("CANDIDATE capacity8:", summarize(cap), "batches=", cap.batches)

    # 6. 8192 capacity8: queue wait and TTL expiry during wait.
    cap_ttl = run_case("d301_capacity8_8192_ttl", max_batch_seqs=8,
                       cold_max_tokens=8192, returning=True, returning_max_tokens=2,
                       defer_mode="active", fixed_returning_prefix=True,
                       ttl_us=500, step_us=0, block_batches={900: 600},
                       record_events=False)
    assert all(outcome(cap_ttl, str(i))["kind"] == "length"
               and outcome(cap_ttl, str(i))["tokens"] == 8192 for i in range(1, 9))
    assert len(cap_ttl.expiries) == 1
    assert outcome(cap_ttl, "R")["seq_id"] == 10
    assert outcome(cap_ttl, "R")["kind"] == "length"
    print("CANDIDATE capacity8 TTL wait:", summarize(cap_ttl), "batches=",
          cap_ttl.batches, "expiries=", cap_ttl.expiries,
          "orphan_steps=", cap_ttl.orphan_steps)

    # 7. TTL expiry before admission at default64 (blocked arrival step).
    ttl_pre = run_case("d301_default64_ttl_pre", max_batch_seqs=64,
                       cold_max_tokens=2, returning=True, returning_max_tokens=2,
                       defer_mode="active", fixed_returning_prefix=True,
                       ttl_us=500, step_us=0, block_batches={803: 600})
    assert all(outcome(ttl_pre, str(i))["kind"] == "length" for i in range(1, 9))
    assert len(ttl_pre.expiries) == 1
    assert outcome(ttl_pre, "R")["kind"] == "length"
    assert outcome(ttl_pre, "R")["seq_id"] == 10
    print("CANDIDATE default64 TTL pre-admit:", summarize(ttl_pre), "batches=",
          ttl_pre.batches, "expiries=", ttl_pre.expiries,
          "orphan_steps=", ttl_pre.orphan_steps)

    # 8. Cancellation order A: cancel R while deferred active (batch 804).
    canc_r = run_case("d301_cancel_r", max_batch_seqs=64, cold_max_tokens=2,
                      returning=True, returning_max_tokens=2, defer_mode="active",
                      cancel_at_batch=804, cancel_logical="R")
    assert outcome(canc_r, "R")["kind"] == "cancel"
    assert all(outcome(canc_r, str(i))["kind"] == "length" for i in range(1, 9))
    assert not any(o["kind"] == "deadline" for o in canc_r.outcomes)
    print("CANDIDATE cancel R deferred:", summarize(canc_r), "batches=",
          canc_r.batches, "cancels=", canc_r.cancels)

    # 9. Cancellation order B: cancel cohort while R deferred active (batch 804).
    canc_c = run_case("d301_cancel_cohort", max_batch_seqs=64, cold_max_tokens=2,
                      returning=True, returning_max_tokens=2, defer_mode="active",
                      cancel_cohort_at=804)
    assert all(outcome(canc_c, str(i))["kind"] == "cancel" for i in range(1, 9))
    assert outcome(canc_c, "R")["kind"] == "length"
    print("CANDIDATE cancel cohort while R deferred:", summarize(canc_c),
          "batches=", canc_c.batches, "cancels=", canc_c.cancels)

    # 10. One injected fatal failure after R deferred (batch 804).
    fail = run_case("d301_fatal", max_batch_seqs=64, cold_max_tokens=2,
                    returning=True, returning_max_tokens=2, defer_mode="active",
                    fail_batches={804}, fail_fatal=True)
    assert all(outcome(fail, str(i))["kind"] == "rejected" for i in range(1, 9))
    assert outcome(fail, "R")["kind"] == "rejected"
    assert fail.broken and fail.failed_steps == 1
    assert fail.running == 0
    print("CANDIDATE fatal failure:", summarize(fail), "batches=", fail.batches,
          "failed_steps=", fail.failed_steps, "running=", fail.running)

    # 11. One injected nonfatal failure control.
    nf = run_case("d301_nonfatal", max_batch_seqs=64, cold_max_tokens=2,
                  returning=True, returning_max_tokens=2, defer_mode="active",
                  fail_batches={804}, fail_fatal=False)
    assert all(outcome(nf, str(i))["kind"] == "rejected" for i in range(1, 9))
    assert outcome(nf, "R")["kind"] == "rejected"
    assert not nf.broken and nf.failed_steps == 1
    assert nf.running == 0
    print("CANDIDATE nonfatal failure:", summarize(nf), "batches=", nf.batches,
          "failed_steps=", nf.failed_steps, "running=", nf.running)

    # 12. Valid-resume cancellation while deferred (fixed prefix).
    canc_rf = run_case("d301_cancel_r_fixed", max_batch_seqs=64,
                       cold_max_tokens=2, returning=True, returning_max_tokens=2,
                       defer_mode="active", fixed_returning_prefix=True,
                       cancel_at_batch=804, cancel_logical="R")
    assert outcome(canc_rf, "R")["kind"] == "cancel"
    assert all(outcome(canc_rf, str(i))["kind"] == "length" for i in range(1, 9))
    print("CANDIDATE cancel R fixed prefix:", summarize(canc_rf), "batches=",
          canc_rf.batches, "cancels=", canc_rf.cancels)

    # 13. TTL during wait after admission: active reservation vs queue deferral.
    act_ttl = run_case("d301_active_ttl_post_admit", max_batch_seqs=64,
                       cold_max_tokens=2, returning=True, returning_max_tokens=2,
                       defer_mode="active", fixed_returning_prefix=True,
                       ttl_us=500, step_us=0, block_batches={804: 600})
    assert len(act_ttl.expiries) == 0
    assert outcome(act_ttl, "R")["seq_id"] == 1
    assert all(outcome(act_ttl, str(i))["kind"] == "length" for i in range(1, 9))
    print("CANDIDATE active TTL post-admit:", summarize(act_ttl), "batches=",
          act_ttl.batches, "expiries=", act_ttl.expiries)
    q_ttl = run_case("d301_queue_ttl_post_admit", max_batch_seqs=64,
                     cold_max_tokens=2, returning=True, returning_max_tokens=2,
                     defer_mode="queue", fixed_returning_prefix=True,
                     ttl_us=500, step_us=0, block_batches={804: 600})
    assert len(q_ttl.expiries) == 1
    assert outcome(q_ttl, "R")["seq_id"] == 10
    assert all(outcome(q_ttl, str(i))["kind"] == "length" for i in range(1, 9))
    print("REJECTED queue TTL post-admit:", summarize(q_ttl), "batches=",
          q_ttl.batches, "expiries=", q_ttl.expiries)

    # 14. Rejected queue-only alternative also exposes TTL before admission.
    qttl = run_case("d301_queue_ttl_pre", max_batch_seqs=64, cold_max_tokens=2,
                    returning=True, returning_max_tokens=2, defer_mode="queue",
                    ttl_us=500, step_us=0, block_batches={803: 600})
    assert all(outcome(qttl, str(i))["kind"] == "length" for i in range(1, 9))
    assert len(qttl.expiries) == 1
    assert outcome(qttl, "R")["seq_id"] == 10
    print("REJECTED queue TTL pre-admit:", summarize(qttl), "batches=",
          qttl.batches, "expiries=", qttl.expiries)

    print("D301 MODEL OK")


if __name__ == "__main__":
    main()
