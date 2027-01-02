#!/usr/bin/env python3
"""D288 independent integer event model of the actual H+MB8 EngineWorker sequence.

Source-traced against H = reference-v8/control-plane (src/ffi.rs, src/scheduler.rs,
src/session.rs) plus MB8 mb8-cohort-finish.patch, and calibrated to the real compiled
D275 log in Q/d275-ready/coord.log. No Rust/Cargo, no network, no real payloads.

Two modes:
  actual   (strict_session_hash=True): park_seq hashes input+emitted tokens and
           parked_matches compares the returning prompt prefix against it.
  calendar (strict_session_hash=False): the D275 calendar assumption (resume by
           length only). Used to produce the event-level integer diff.
"""
from collections import deque
from dataclasses import dataclass, field

COLD = 409_600
SHORT = 1_024
SOLO = 4_096
SLOTS = 256
MIN_CHUNK = 16
MAX_CHUNK = 512
DECODE_FLOOR_US = 51_321      # 70_400 * 0.9^3 after turn-1 decode steps (batch 4 wait only raises it)
ROW_FLOOR_US = 10             # MIN_PREFILL_US_PER_TOK clamp
STEP_BUDGET_US = 120_000
MIXED_GAP_US = 250_000
FLOOR = 400
WINDOW_US = 10_000_000
RING = 8_192

# token ids used by the D275 mock
def turn1_base():
    return [7000 + i for i in range(764)]

def checkpoint_tokens():
    return [7000 + i for i in range(768)]

def returning_prompt(fixed_prefix=False):
    if fixed_prefix:
        # positions 764..767 are the four turn-1 emitted tokens 1000..1003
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


@dataclass
class Job:
    logical: str
    cls: str
    user: int
    input_tokens: list
    input_len: int
    max_tokens: int
    request_chunk: int
    prefix_tokens: int = 0
    total: int = 0
    session: object = None
    park_on_finish: bool = False
    visible: bool = True
    admitted_at: int = 0
    lease: Lease = None
    cancel: bool = False
    refused: bool = False
    submit_batch: int = 0
    ordinal: int = 0

    def __post_init__(self):
        if self.total == 0:
            self.total = self.input_len - self.prefix_tokens


class Parked:
    def __init__(self, key, seq_id, last_pos, total_len, emitted_total, tokens, lease, last_used):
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
        self.parked_lease = None
        self.session_key = job.session
        self.park_on_finish = job.park_on_finish
        self.session_tokens = None
        if job.session is not None:
            # actual admit_pending: verified_hasher hashes prefix, then extends the rest
            self.session_tokens = list(job.input_tokens)


class Model:
    def __init__(self, *, name, max_batch_seqs=64, max_seqs=256, cold_max_tokens=2,
                 returning=False, returning_max_tokens=2, newcomer_len=None,
                 cancel_returning=False, cancel_cohort=False, returning_at=803,
                 cancel_at_batch=None, cancel_logical=None,
                 strict_session_hash=True, fixed_returning_prefix=False,
                 record_events=True):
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
        self.strict_session_hash = strict_session_hash
        self.fixed_returning_prefix = fixed_returning_prefix
        self.record_events = record_events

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

    # ---------- logging ----------
    def ev(self, event, **kw):
        if self.record_events:
            self.events.append({"batch": self.batches, "event": event, **kw})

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

    # ---------- MB8 predicates (exact) ----------
    @staticmethod
    def cohort_finish_reserved(active):
        unfinished = 0
        for s in active:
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
            return (not s.prefill_done) and s.terminal is None and s.offset >= s.total
        if not any(held(s) for s in active):
            return False
        rows_left = any((not s.prefill_done) and s.terminal is None and s.offset < s.total
                        for s in active)
        if rows_left and Model.cohort_finish_reserved(active):
            return False
        for s in active:
            if held(s):
                s.prefill_done = True
        return True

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
            if s.prefill_done or s.terminal is not None:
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
                if s.prefill_done or s.terminal is not None or s.offset >= s.total:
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
        # worker call_engine_step: increments next_step_id on success
        self.step_id += 1
        self.batches += 1
        for c in cancels_here:
            self.cancels.append((self.batches, c))
            self.ev("cancel_slot", seq_id=c, batch=self.batches)
        if self.batches in self.arrivals:
            for job in self.arrivals.pop(self.batches):
                if not job.refused:
                    self.queue.append(job)
        if self.batches in self.cancel_schedule:
            for job in self.cancel_schedule.pop(self.batches):
                job.cancel = True
                self.ev("cancel_flag", logical=job.logical, cls=job.cls,
                        batch=self.batches)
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

    # ---------- dispatch ----------
    def run_prefill(self):
        if self.release_finished_cohort(self.active):
            self.ev("release_finished_cohort", released=True)
            return
        has_decode = any(s.prefill_done and s.terminal is None for s in self.active)
        reserve = (not has_decode) and self.cohort_finish_reserved(self.active)
        chosen = self.choose_prefill_reserved(self.cursor, has_decode, reserve)
        if chosen is None:
            return
        s = self.active[chosen]
        self.cursor = s.id + 1 if s.id < 0xFFFFFFFF else 1
        prefix_tokens = s.prefix_tokens
        total = s.total
        offset = s.offset
        remaining = max(0, total - offset)
        full_chunk = (not has_decode) and (not s.prefill_mixed)
        if has_decode:
            s.prefill_mixed = True
        has_other_ready = bool(self.queue)
        can_yoco = s.prefill_yoco or (
            full_chunk and s.terminal is None and
            (not s.resumed or remaining > 128) and
            ((len(self.active) == 1 and not has_other_ready) or remaining <= SOLO))
        chunk_cap = self.planned_chunk(s, has_decode)
        chunk = max(min(remaining, chunk_cap), 1)
        last = offset + chunk == total
        flags = (0 if s.resumed else (2 if offset == 0 else 0)) | ((4 | 1) if last else 0)
        late = 1 if can_yoco else 0
        packed = [] if can_yoco else self.pack_staged_cancels(1)
        self.grant(s, chunk, flags, late, 0)
        if not self.call_step(cancels_here=[item[0].logical for item in packed]):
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
        # MixedBudget::grant lower-bound check, exact integer:
        # fixed = decode + 2000 + row*n; minimum = fixed + row*16
        # if minimum*400 + extra*2 > 10s -> None (deterministic for decode>=51321)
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
                   if i != chosen and s.prefill_done and s.terminal is None][:SLOTS - 1]
        if not decodes:
            return
        # cohort hash sort is opaque; stable index order preserves step counts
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
        if not self.call_step(cancels_here=[item[0].logical for item in packed]):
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
                   if s.prefill_done and s.terminal is None][:SLOTS]
        if not decodes:
            return
        decodes.sort()
        packed = self.pack_staged_cancels(len(decodes))
        self.grant_decode_step(decodes)
        if not self.call_step(cancels_here=[item[0].logical for item in packed]):
            return
        self.complete_packed(packed)
        for i in decodes:
            d = self.active[i]
            d.touched_engine = True
            self.emit(d, 1000 + d.emitted_base + d.count)

    def grant_decode_step(self, decodes):
        # no prefill grant; record decode slots count only for trace if needed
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
            should_park = (s.touched_engine and s.park_on_finish
                           and s.session_key is not None)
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
                    tokens_list, lease, self.batches)
                self.ev("parked", logical=s.logical, cls=s.cls, seq_id=s.id,
                        batch=self.batches, total_len=total_len,
                        emitted_total=emitted_total)
                i = 0
                continue
            if s.touched_engine:
                self.pending_cancels.append((s.job, result, s))
                self.ev("pending_cancel", logical=s.logical, cls=s.cls,
                        seq_id=s.id, result=result[0], batch=self.batches)
            else:
                self.complete_job(s.job, result, parked=False, seq=s)
            i = 0

    def parked_matches(self, parked, job):
        if not self.strict_session_hash:
            # D275 calendar condition: length/total only
            return (parked.total_len == job.prefix_tokens
                    and job.input_len == parked.total_len + job.total)
        prefix_len = parked.total_len
        if prefix_len == 0 or prefix_len >= len(job.input_tokens):
            return False
        return tuple(job.input_tokens[:prefix_len]) == parked.tokens

    def admit(self):
        while len(self.active) < self.max_batch_seqs and not self.pending_cancels:
            if not self.queue:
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
            self.active.append(s)
            self.ev("admit", logical=job.logical, cls=job.cls, seq_id=seq_id,
                    batch=self.batches, resumed=resumed,
                    queued_wait=self.batches - job.submit_batch,
                    prefix_tokens=s.prefix_tokens, total=s.total,
                    offset=s.offset)

    def flush_orphan(self):
        while self.orphan_cancels:
            chunk = self.orphan_cancels[:SLOTS]
            del self.orphan_cancels[:SLOTS]
            self.ev("orphan_flush", seq_ids=[c[0] for c in chunk],
                    batch=self.batches + 1)
            self.call_step(cancels_here=[c[0] for c in chunk])

    def execute_cancels(self):
        while self.pending_cancels:
            chunk = self.pending_cancels[:SLOTS]
            del self.pending_cancels[:SLOTS]
            self.ev("execute_cancels", count=len(chunk), batch=self.batches + 1)
            self.call_step(cancels_here=[item[2].id for item in chunk])
            self.complete_packed(chunk)

    def run(self, max_iters=200000):
        for _ in range(max_iters):
            self.flush_orphan()
            if self.closed:
                return self
            for s in self.active:
                if s.terminal is None and s.job.cancel:
                    s.terminal = ("cancel", 0)
            self.drain_terminals()
            if len(self.active) < self.max_batch_seqs and not self.pending_cancels:
                self.admit()
            if not self.active:
                if self.pending_cancels:
                    self.execute_cancels()
                    continue
                if self.closed:
                    return self
                if self.queue:
                    continue
                return self
            has_decode = any(s.prefill_done and s.terminal is None for s in self.active)
            has_prefill = any((not s.prefill_done) and s.terminal is None for s in self.active)
            if has_decode and has_prefill:
                self.run_mixed()
            elif has_decode:
                self.run_decode()
            else:
                self.run_prefill()
        raise AssertionError("loop bound")

    # ---------- setup ----------
    def setup_d275(self):
        # turn-1 session: 764 prompt, max 4, parks at 768 tokens
        base = turn1_base()
        self.turn1_job = Job("T1", "turn1_parked", 9, base, len(base), 4, 16,
                             session=("sess", 9), park_on_finish=True)
        self.submit(self.turn1_job, 0, 0)
        # cold cohort submitted during turn-1 final engine step (batch 4)
        for i in range(8):
            j = Job(str(i + 1), "cohort_cold", 20 + i, None, COLD,
                    self.cold_max_tokens, 16)
            self.arrivals.setdefault(4, []).append(j)
            self.cold_jobs.append(j)
        ordinal = 1
        # scheduler submit order at batch 4 (turn-1 still running)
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
        # scheduler submit at arrival batch (worker blocked inside arrival step)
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


def first_diff_event(a, b):
    ea, eb = a.events, b.events
    for i in range(max(len(ea), len(eb))):
        x = ea[i] if i < len(ea) else None
        y = eb[i] if i < len(eb) else None
        if x != y:
            return i, x, y
    return None


def run_case(name, **kw):
    actual = Model(name=name, strict_session_hash=True, **kw).setup_d275().run()
    calendar = Model(name=name, strict_session_hash=False, **kw).setup_d275().run()
    return actual, calendar


def report_case(name, actual, calendar):
    print(f"=== {name} ===")
    print(" actual   outcomes:", summarize(actual))
    print(" calendar outcomes:", summarize(calendar))
    print(" actual   batches:", actual.batches, "grants:", len(actual.grants),
          "cancels:", len(actual.cancels))
    print(" calendar batches:", calendar.batches, "grants:", len(calendar.grants),
          "cancels:", len(calendar.cancels))
    fd = first_diff_grant(actual, calendar)
    if fd:
        idx, x, y = fd
        print(f" first_different_grant[{idx}]: actual={x} calendar={y}")
    fe = first_diff_event(actual, calendar)
    if fe:
        idx, x, y = fe
        print(f" first_different_event[{idx}]:\n   actual  ={x}\n   calendar={y}")


def main():
    print("D288 ACTUAL H+MB8 WORKER EVENT MODEL vs D275 CALENDAR ASSUMPTION")
    print(f"deterministic refusal lower bound: decode_us={DECODE_FLOOR_US}, row_us={ROW_FLOOR_US}")

    # 1. default64 attach, 2 tokens
    a, c = run_case("default64_attach_2", max_batch_seqs=64, max_seqs=256,
                    cold_max_tokens=2, returning=True, returning_max_tokens=2)
    report_case("default64_attach_2 (S1)", a, c)
    assert a.batches == 816 and c.batches == 815
    assert [o for o in a.outcomes if o["id"] == "8"][0]["kind"] == "deadline"
    assert [o for o in a.outcomes if o["id"] == "8"][0]["done_batch"] == 805
    assert [o for o in a.outcomes if o["id"] == "R"][0]["done_batch"] == 816
    assert [o for o in a.outcomes if o["id"] == "R"][0]["first_visible"] == 815
    assert [o for o in c.outcomes if o["id"] == "R"][0]["done_batch"] == 815
    assert [o for o in c.outcomes if o["id"] == "R"][0]["first_visible"] == 814

    # 2. capacity8 attach, 2 tokens: real failure 809 vs 808
    a, c = run_case("capacity8_attach_2", max_batch_seqs=8, max_seqs=256,
                    cold_max_tokens=2, returning=True, returning_max_tokens=2)
    report_case("capacity8_attach_2 (S2)", a, c)
    assert [o for o in a.outcomes if o["id"] == "R"][0]["done_batch"] == 809
    assert [o for o in c.outcomes if o["id"] == "R"][0]["done_batch"] == 808
    assert [o for o in a.outcomes if o["id"] == "R"][0]["seq_id"] == 10
    assert [o for o in c.outcomes if o["id"] == "R"][0]["seq_id"] == 1
    assert all(o["kind"] == "length" for o in a.outcomes if o["id"] != "T1")

    # 3. default64 nonprefix newcomer, 2 tokens: real failure 881 vs 869
    a, c = run_case("default64_nonprefix_2", max_batch_seqs=64, max_seqs=256,
                    cold_max_tokens=2, returning=True, returning_max_tokens=2,
                    newcomer_len=SHORT)
    report_case("default64_nonprefix_2 (S3)", a, c)
    assert [o for o in a.outcomes if o["id"] == "N"][0]["done_batch"] == 881
    assert [o for o in c.outcomes if o["id"] == "N"][0]["done_batch"] == 869
    assert [o for o in a.outcomes if o["id"] == "N"][0]["seq_id"] == 11
    assert [o for o in c.outcomes if o["id"] == "N"][0]["seq_id"] == 10

    # 4. default64 8192 generation: real failure first_visible(seq1) None vs Some(814)
    a, c = run_case("default64_8192", max_batch_seqs=64, max_seqs=256,
                    cold_max_tokens=8192, returning=True, returning_max_tokens=2,
                    record_events=False)
    print("=== default64_8192 (S7) ===")
    print(" actual   outcomes:", summarize(a))
    print(" calendar outcomes:", summarize(c))
    print(" actual   batches:", a.batches, "calendar batches:", c.batches)
    ra = [o for o in a.outcomes if o["id"] == "R"][0]
    rc = [o for o in c.outcomes if o["id"] == "R"][0]
    print(f" actual R first_visible(seq1)={None if ra['seq_id'] != 1 else ra['first_visible']}"
          f" R seq_id={ra['seq_id']} R first_visible={ra['first_visible']}")
    print(f" calendar R first_visible(seq1)={rc['first_visible']} R seq_id={rc['seq_id']}")
    assert ra["seq_id"] == 10 and ra["first_visible"] == 815
    assert rc["seq_id"] == 1 and rc["first_visible"] == 814
    assert [o for o in a.outcomes if o["id"] == "8"][0]["kind"] == "deadline"
    fd = first_diff_grant(a, c)
    if fd:
        idx, x, y = fd
        print(f" first_different_grant[{idx}]: actual={x} calendar={y}")
    print(" first_different_decision: actual=session_resume_rejected at admit after step 803;"
          " calendar=resume seq_id 1")

    # 5. negative control: one-step arrival shift (803 -> 804) at default64
    a803, c803 = run_case("shift_803", max_batch_seqs=64, max_seqs=256,
                          cold_max_tokens=2, returning=True, returning_max_tokens=2,
                          returning_at=803)
    a804, c804 = run_case("shift_804", max_batch_seqs=64, max_seqs=256,
                          cold_max_tokens=2, returning=True, returning_max_tokens=2,
                          returning_at=804)
    print("=== NEG_one_step_shift (arrival 803 vs 804) ===")
    print(" 803 actual outcomes:", summarize(a803))
    print(" 804 actual outcomes:", summarize(a804))
    assert any(o["id"] == "8" and o["kind"] == "deadline" for o in a803.outcomes)
    assert not any(o["kind"] == "deadline" for o in a804.outcomes)
    assert all(o["kind"] == "length" for o in a804.outcomes)
    assert [o for o in a804.outcomes if o["id"] == "8"][0]["done_batch"] == 807

    # 6. 8192-token cancellation controls
    # 6a. default64: cancel returning at arrival -> all 8 cold survive 8192 tokens
    a, c = run_case("default64_8192_cancel_returning", max_batch_seqs=64, max_seqs=256,
                    cold_max_tokens=8192, returning=True, returning_max_tokens=2,
                    cancel_returning=True, record_events=False)
    print("=== 8192_cancel_returning_default64 ===")
    print(" actual outcomes:", summarize(a))
    ra = [o for o in a.outcomes if o["id"] == "R"][0]
    assert ra["kind"] == "cancel" and ra["done_batch"] == 803
    assert all(o["kind"] == "length" and o["tokens"] == 8192 and o["done_batch"] == 8996
               for o in a.outcomes if o["id"] not in ("R", "T1"))
    assert not any(o["kind"] == "deadline" for o in a.outcomes)
    assert a.batches == 8996

    # 6b. capacity8: non-fitting returning queued and cancelled at step 900
    a, c = run_case("capacity8_8192_cancel_queued", max_batch_seqs=8, max_seqs=256,
                    cold_max_tokens=8192, returning=True, returning_max_tokens=2,
                    cancel_at_batch=900, cancel_logical="R", record_events=False)
    print("=== 8192_cancel_queued_capacity8 ===")
    print(" actual outcomes:", summarize(a))
    ra = [o for o in a.outcomes if o["id"] == "R"][0]
    assert ra["kind"] == "cancel" and ra["done_batch"] == 8996
    assert all(o["kind"] == "length" and o["tokens"] == 8192 and o["done_batch"] == 8996
               for o in a.outcomes if o["id"] not in ("R", "T1"))
    assert not any(o["kind"] == "deadline" for o in a.outcomes)
    assert a.batches == 8996

    # 7. client-side refusal max_seqs=9 (no worker admission; refusal not deferral)
    a, c = run_case("max_seqs9_refusal", max_batch_seqs=64, max_seqs=9,
                    cold_max_tokens=2, returning=True, returning_max_tokens=2)
    print("=== max_seqs9_refusal (S4) ===")
    print(" actual refusals:", a.client_refusals)
    print(" actual outcomes:", summarize(a))
    assert a.client_refusals == [("R", "Capacity", 803)]
    assert not any(o["id"] == "R" for o in a.outcomes)
    assert all(o["kind"] == "length" for o in a.outcomes if o["id"] != "T1")
    assert a.batches == 806

    # 8. corrected fixture prefix control: returning prefix includes emitted tokens
    a_fixed, c_fixed = run_case("capacity8_fixed_prefix", max_batch_seqs=8,
                                max_seqs=256, cold_max_tokens=2, returning=True,
                                returning_max_tokens=2, fixed_returning_prefix=True)
    print("=== CONTROL_fixed_returning_prefix (capacity8) ===")
    print(" actual outcomes:", summarize(a_fixed))
    print(" calendar outcomes:", summarize(c_fixed))
    assert summarize(a_fixed) == summarize(c_fixed)
    assert [o for o in a_fixed.outcomes if o["id"] == "R"][0]["done_batch"] == 808
    assert [o for o in a_fixed.outcomes if o["id"] == "R"][0]["seq_id"] == 1
    print("D288 REPRO OK")


if __name__ == "__main__":
    main()
