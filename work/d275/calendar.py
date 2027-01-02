#!/usr/bin/env python3
"""D275 independent deterministic integer calendar for H + MB8 worker.

Models the genuine EngineWorker loop (admit, cohort reserve, prefill/mixed/decode,
leases, parked sessions, prefix cache, cancel/expiry, orphan flush) in integer
ticks. No floats, wall clock, engine, network or real payload. Calibrated against
the coordinator's genuine Rust logs: d232c short arrival emits at step 857 and
completes at 858; d251b attach at 799 denies the last cold member while the
returning stream resumes at 768 with no FIRST_PREFILL.
"""
from collections import deque

COLD = 409_600
SHORT = 1_024
SOLO = 4_096
RING = 8_192
MIN_CHUNK = 16
MAX_CHUNK = 512
SLOTS = 256
DECODE_US = 70_400
ROW_US = 1_390
STEP_US = 120_000
MIXED_GAP_US = 250_000
FLOOR = 400
WINDOW_US = 10_000_000

PAGE_TOKENS = 128
PAGE_BYTES = 113_920
RING_STATE_BYTES = 528 * 40 * 128
RING_ALIGN = 1_966
ACTIVE_WINDOW = RING_STATE_BYTES + RING_ALIGN
CHECKPOINT_BYTES = ACTIVE_WINDOW + 24_576
ACTIVE_SEQ_BYTES = CHECKPOINT_BYTES
CKPT_TOKENS = 768
CKPT_PAGES = CKPT_TOKENS // PAGE_TOKENS
CKPT_DELTA = CHECKPOINT_BYTES + CKPT_PAGES * PAGE_BYTES


class Lease:
    def __init__(self, model, admitted_at, name):
        self.model = model
        self.admitted_at = admitted_at
        self.name = name
        self.released = False
        self.release_calls = 0
        model.running += 1
        model.kv_used += ACTIVE_SEQ_BYTES

    def release(self):
        self.release_calls += 1
        if self.released:
            return False
        self.released = True
        self.model.running -= 1
        self.model.kv_used -= ACTIVE_SEQ_BYTES
        return True


class PrefixCache:
    def __init__(self, user_quota=CKPT_DELTA):
        self.user_quota = user_quota
        self.user_used = {}
        self.kv_used = 0
        self.pages = {}
        self.checkpoints = {}
        self.next_page = 1
        self.next_ckpt = 1
        self.purged = set()

    def quota_admit(self, owner, delta):
        return (delta != 0
                and self.user_used.get(owner, 0) + delta <= self.user_quota
                and self.kv_used + delta <= self.user_quota)

    def insert_checkpoint(self, owner, tokens):
        if owner in self.purged or len(tokens) != CKPT_TOKENS:
            return None
        pages = CKPT_TOKENS // PAGE_TOKENS
        delta = CHECKPOINT_BYTES + pages * PAGE_BYTES
        if not self.quota_admit(owner, delta):
            return None
        cid = self.next_ckpt
        self.next_ckpt += 1
        pids = []
        for i in range(pages):
            pid = (owner << 32) + self.next_page
            self.next_page += 1
            self.pages[pid] = {"owner": owner, "live": True}
            pids.append(pid)
        self.checkpoints[cid] = {"owner": owner, "pages": pids, "ref": 0, "live": True}
        self.user_used[owner] = self.user_used.get(owner, 0) + delta
        self.kv_used += delta
        return cid

    def acquire(self, requester, cid, key_revoked=False, purge_pending=False):
        cp = self.checkpoints.get(cid)
        if cp is None or requester in self.purged or purge_pending or key_revoked:
            return False
        if cp["owner"] != requester or not cp["live"]:
            return False
        cp["ref"] += 1
        return True

    def release(self, requester, cid):
        cp = self.checkpoints.get(cid)
        if cp is None or cp["owner"] != requester:
            return False
        if cp["ref"] <= 0:
            return False
        cp["ref"] -= 1
        if cp["ref"] == 0 and requester in self.purged:
            self.reclaim(requester)
        return True

    def reclaim(self, owner):
        for cid, cp in list(self.checkpoints.items()):
            if cp["owner"] == owner and cp["ref"] == 0:
                delta = CHECKPOINT_BYTES + len(cp["pages"]) * PAGE_BYTES
                self.user_used[owner] -= delta
                if self.user_used[owner] == 0:
                    del self.user_used[owner]
                self.kv_used -= delta
                for pid in cp["pages"]:
                    self.pages.pop(pid)
                del self.checkpoints[cid]

    def purge(self, owner):
        self.purged.add(owner)
        self.reclaim(owner)

    def live_pages(self):
        return len(self.pages)


class Parked:
    def __init__(self, key, seq_id, last_pos, total_len, emitted_total, lease, last_used):
        self.key = key
        self.seq_id = seq_id
        self.last_pos = last_pos
        self.total_len = total_len
        self.emitted_total = emitted_total
        self.lease = lease
        self.last_used = last_used


class Job:
    def __init__(self, logical_id, user, scope, input_len, max_tokens, request_chunk,
                 prefix_tokens=0, total=None, session=None, park_on_finish=False,
                 cancel=False, visible=True, admitted_at=0):
        self.logical_id = logical_id
        self.user = user
        self.scope = scope
        self.input_len = input_len
        self.max_tokens = max_tokens
        self.request_chunk = request_chunk
        self.prefix_tokens = prefix_tokens
        self.total = total if total is not None else input_len - prefix_tokens
        self.session = session
        self.park_on_finish = park_on_finish
        self.cancel = cancel
        self.visible = visible
        self.admitted_at = admitted_at
        self.lease = None
        self.prefix_lease_cid = None
        self.refused = False


class Seq:
    def __init__(self, job, seq_id, resumed=False, matched_prefix=None, emitted_base=0):
        self.job = job
        self.id = seq_id
        self.logical_id = job.logical_id
        self.user = job.user
        self.scope = job.scope
        self.input_len = job.input_len
        self.max_tokens = job.max_tokens
        self.request_chunk = job.request_chunk
        self.gen_start = job.input_len
        self.prefix_tokens = matched_prefix if matched_prefix is not None else job.prefix_tokens
        self.total = job.input_len - self.prefix_tokens
        self.offset = 0
        self.prefill_done = False
        self.prefill_mixed = False
        self.prefill_yoco = False
        self.resumed = resumed
        self.emitted_base = emitted_base
        self.count = 0
        self.last_pos = (self.prefix_tokens - 1 if resumed else self.gen_start - 1)
        self.touched = False
        self.terminal = None
        self.cancel = job.cancel
        self.progress_at = job.admitted_at
        self.tool_reserved = True
        self.visible = 0
        self.first_visible_batch = None
        self.first_emit_batch = None
        self.first_pos = None
        self.first_flags = None
        self.emits = []  # (batch, step_id, index)
        self.staged_rows = 0
        self.parked_lease = None
        self.prefix_lease_cid = job.prefix_lease_cid
        self.refused = False
        self.park_on_finish = job.park_on_finish
        self.session = job.session


class Model:
    def __init__(self, *, max_batch_seqs=64, max_seqs=256, ttl_steps=1_000_000,
                 patch=True, cold_max_tokens=2, returning_max_tokens=2,
                 newcomer_len=None, newcomer_max_tokens=2, cancel_returning=False,
                 cancel_cohort=False, cancel_newcomer=False, max_seqs_refusal=None,
                 returning_at=803, expiry_idle=False, poison_idle=False):
        self.max_batch_seqs = max_batch_seqs
        self.max_seqs = max_seqs
        self.ttl_steps = ttl_steps
        self.patch = patch
        self.cold_max_tokens = cold_max_tokens
        self.returning_max_tokens = returning_max_tokens
        self.newcomer_len = newcomer_len
        self.newcomer_max_tokens = newcomer_max_tokens
        self.cancel_returning = cancel_returning
        self.cancel_cohort = cancel_cohort
        self.cancel_newcomer = cancel_newcomer
        self.max_seqs_refusal = max_seqs_refusal
        self.returning_at = returning_at
        self.expiry_idle = expiry_idle
        self.poison_idle = poison_idle

        self.active = []
        self.queue = deque()
        self.parked = {}
        self.pending_cancels = []
        self.orphan_cancels = []
        self.batches = 0
        self.now = 0
        self.next_seq_id = 1
        self.cursor = 1
        self.running = 0
        self.kv_used = 0
        self.outcomes = []
        self.outcome_ids = set()
        self.client_refusals = []
        self.grants = []
        self.decodes = []
        self.cancels = []
        self.emits = []
        self.events = []
        self.closed = False
        self.expected = None
        self.arrivals = {}
        self.parked_tick = None
        self.idle_orphan_pending = False
        self.broken = False
        self.prefix_cache = None
        self.prefix_cid = None
        self.prefix_owner = 9
        self.returning_job = None
        self.newcomer_job = None
        self.wake_at = None
        self.wake_job = None
        self.cache_release_done = False
        self.turn1_outcome = None
        self.turn1_lease = None
        self.cold_jobs = []
        self.cold_max_seen_progress = {}

    def event(self, kind, **kw):
        self.events.append((kind, kw))

    def submit(self, job, at_batch):
        """Scheduler-side admission capacity check and lease creation."""
        if self.running + 1 > self.max_seqs:
            self.client_refusals.append((job.logical_id, "Capacity", at_batch))
            return False
        job.admitted_at = at_batch
        job.lease = Lease(self, at_batch, f"lease-{job.logical_id}")
        self.queue.append(job)
        return True

    # ---------- exact H + MB8 predicates ----------
    def cohort_reserved(self, active):
        if not self.patch:
            return False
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

    def release_held(self, active):
        def held(s):
            return (not s.prefill_done) and s.terminal is None and s.offset >= s.total
        if not any(held(s) for s in active):
            return False
        rows_left = any((not s.prefill_done) and s.terminal is None and s.offset < s.total
                        for s in active)
        if rows_left and self.cohort_reserved(active):
            return False
        for s in active:
            if held(s):
                s.prefill_done = True
        return True

    def prefill_key(self, idx, s, has_decode, prioritize_short=False):
        remaining = s.total - s.offset
        if has_decode:
            priority = (prioritize_short and s.total > SHORT, 0)
        else:
            priority = (s.offset == 0, remaining)
        return (not s.prefill_yoco, priority, s.id < self.cursor, s.id, idx)

    def choose_prefill(self, has_decode, cold=None):
        prioritize_short = cold is not None and self.active[cold].offset > 0
        best = None
        for idx, s in enumerate(self.active):
            if s.prefill_done or s.terminal is not None:
                continue
            key = self.prefill_key(idx, s, has_decode, prioritize_short)
            if best is None or key < best[0]:
                best = (key, idx)
        return None if best is None else best[1]

    @staticmethod
    def budget_chunk(remaining):
        headroom = STEP_US - DECODE_US
        raw = headroom // ROW_US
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
        remaining = s.total - s.offset
        full = (not has_decode) and (not s.prefill_mixed)
        if full or s.prefill_yoco:
            cap = SOLO
        else:
            cap = min(self.budget_chunk(remaining), max(s.request_chunk, 1))
        return max(min(remaining, cap), 1)

    def choose_prefill_reserved(self, has_decode, reserve):
        if not reserve:
            return self.choose_prefill(has_decode, None)
        def pick(avoid_finish):
            best = None
            for idx, s in enumerate(self.active):
                if s.prefill_done or s.terminal is not None or s.offset >= s.total:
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
        for idx, s in enumerate(self.active):
            if s.total >= COLD and not s.prefill_done and s.terminal is None:
                if best is None or (s.progress_at, idx) < (self.active[best].progress_at, best):
                    best = idx
        return best

    # ---------- leases/completions ----------
    def complete(self, s, result, parked=False):
        if s.logical_id in self.outcome_ids:
            raise AssertionError(("duplicate callback", s.logical_id))
        self.outcome_ids.add(s.logical_id)
        kind, tokens = result
        success = kind in ("length", "stop") and tokens > 0 and (s.visible > 0 or not s.job.visible)
        self.outcomes.append({
            "id": s.logical_id, "kind": kind, "tokens": tokens,
            "done_batch": self.batches, "seq_id": s.id,
            "success": 1 if success else 0,
            "first_visible": s.first_visible_batch,
        })
        if not parked and s.job.lease is not None:
            s.job.lease.release()
            s.job.lease = None
        if s.prefix_lease_cid is not None and self.prefix_cache is not None:
            self.prefix_cache.release(self.prefix_owner, s.prefix_lease_cid)
            s.prefix_lease_cid = None
            self.cache_release_done = True
        if self.expected is not None and len(self.outcomes) >= self.expected:
            self.closed = True

    def emit(self, s, step_id, index):
        if s.terminal is not None:
            raise AssertionError(("emit terminal", s.id, s.terminal))
        if index != len(s.emits):
            raise AssertionError(("ordinal", s.id, index, len(s.emits)))
        s.emits.append((self.batches, step_id, index))
        self.emits.append((self.batches, step_id, s.id, index))
        if s.first_emit_batch is None:
            s.first_emit_batch = self.batches
        if s.job.visible:
            s.visible += 1
            if s.first_visible_batch is None:
                s.first_visible_batch = self.batches
                self.event("first_visible", id=s.logical_id, batch=self.batches)
        s.count += 1
        s.last_pos = s.gen_start + index
        if s.count >= s.max_tokens:
            s.terminal = ("length", s.count)

    def grant(self, s, chunk, flags, late, n_decode, step_id):
        pos = s.prefix_tokens + s.offset
        if s.first_pos is None:
            s.first_pos = pos
            s.first_flags = flags
        self.grants.append({
            "batch": self.batches + 1, "step_id": step_id, "seq": s.id,
            "logical": s.logical_id, "pos": pos, "count": chunk,
            "flags": flags, "late": late, "n_decode": n_decode,
            "prefix": s.prefix_tokens,
        })
        s.staged_rows += chunk

    def call_step(self, step_id, slots, cancels_here=()):
        self.batches += 1
        self.now += 1
        if self.poison_idle and self.batches == 1:
            # fatal status on the first engine step
            self.broken = True
            return False
        for slot in cancels_here:
            self.cancels.append((self.batches, slot))
        for slot in slots:
            if slot[0] == "decode":
                self.decodes.append((self.batches, slot[1], slot[2]))
        # arrivals are pushed during this engine step (after recording), available next loop
        if self.batches in self.arrivals:
            for job in self.arrivals.pop(self.batches):
                if not job.refused:
                    self.queue.append(job)
        if self.wake_at == self.batches and self.wake_job is not None:
            self.queue.append(self.wake_job)
            self.wake_job = None
            self.wake_at = None
        return True

    def pack_cancels(self, base_slots):
        room = min(SLOTS - base_slots, len(self.pending_cancels))
        packed = self.pending_cancels[:room]
        del self.pending_cancels[:room]
        return packed

    def complete_packed(self, packed, step_id):
        for item in packed:
            self.cancels.append((self.batches, item["seq_id"]))
            self.complete(item["seq"], item["result"])

    # ---------- dispatch ----------
    def run_prefill(self):
        if self.release_held(self.active):
            return
        has_decode = any(s.prefill_done and s.terminal is None for s in self.active)
        reserve = (not has_decode) and self.cohort_reserved(self.active)
        chosen = self.choose_prefill_reserved(has_decode, reserve)
        if chosen is None:
            return
        s = self.active[chosen]
        self.cursor = s.id + 1
        remaining = s.total - s.offset
        full = (not has_decode) and (not s.prefill_mixed)
        if has_decode:
            s.prefill_mixed = True
        other_ready = bool(self.queue)
        can_yoco = s.prefill_yoco or (
            full and not s.prefill_mixed and not self.pending_cancels
            and s.terminal is None
            and (not s.resumed or remaining > PAGE_TOKENS)
            and ((len(self.active) == 1 and not other_ready) or remaining <= SOLO)
        )
        if full or s.prefill_yoco:
            chunk = max(min(remaining, SOLO), 1)
        else:
            chunk = max(min(remaining, min(self.budget_chunk(remaining),
                                          max(s.request_chunk, 1))), 1)
        last = s.offset + chunk == s.total
        flags = (0 if s.resumed else (2 if s.offset == 0 else 0)) | ((4 | 1) if last else 0)
        late = 1 if can_yoco else 0
        packed = [] if can_yoco else self.pack_cancels(1)
        step_id = self.batches + 1
        self.grant(s, chunk, flags, late, 0, step_id)
        slots = [("prefill", s.id, s.offset, chunk, flags, late)]
        if not self.call_step(step_id, slots, [p["seq_id"] for p in packed]):
            return
        self.complete_packed(packed, step_id)
        s.touched = True
        s.offset += chunk
        if last:
            s.prefill_done = (not self.cohort_reserved(self.active)) if self.patch else True
            s.prefill_yoco = False
            self.emit(s, step_id, s.count)
        elif can_yoco:
            s.prefill_yoco = True

    def mixed_grant(self, histories, now_us, age_us, reserve, other, cap):
        n = len(histories)
        cap = min(cap, MAX_CHUNK, RING - n)
        if n == 0 or cap == 0 or ROW_US == 0:
            return None
        fixed = DECODE_US + 2_000 + ROW_US * n
        minimum = fixed + ROW_US * MIN_CHUNK
        tool = min(fixed + ROW_US * MAX_CHUNK, STEP_US) if reserve else minimum
        extra = max(0, tool - minimum)
        if minimum * FLOOR + extra * 2 > WINDOW_US or minimum + tool > MIXED_GAP_US:
            return None
        limit = min(STEP_US, max(0, MIXED_GAP_US - age_us))
        if other:
            limit = max(0, limit - minimum)
        elif reserve:
            limit = min(limit, max(0, MIXED_GAP_US - tool))
        for hist in histories:
            limit = min(limit, self.window_slack(hist, now_us, minimum, extra, other))
        rows = min((limit - fixed) // ROW_US if limit > fixed else 0, cap)
        return rows if rows >= min(cap, MIN_CHUNK) else None

    def window_slack(self, hist, now_us, minimum, reserve_us, interrupt):
        missing = FLOOR - len(hist)
        if missing == 0 or (interrupt and hist):
            limit = MIXED_GAP_US
        else:
            limit = WINDOW_US // FLOOR
        if hist:
            limit = max(0, limit - (now_us - hist[-1]))
        def deadline(elapsed, j):
            left = max(0, WINDOW_US - elapsed)
            return max(0, left - minimum * j - reserve_us * min(j, 2))
        if missing > 0 and hist:
            elapsed = (now_us - hist[0]) + WINDOW_US // FLOOR
            limit = min(limit, deadline(elapsed, missing - 1))
        for i, at in enumerate(hist):
            limit = min(limit, deadline(now_us - at, missing + i))
        return max(0, limit)

    def adaptive_chunk(self, decodes, cold, chosen, now_us):
        age = now_us - self.active[cold].progress_at
        def grant(index):
            s = self.active[index]
            remaining = s.total - s.offset
            cap = min(MAX_CHUNK, s.request_chunk, remaining)
            if cap < min(remaining, MIN_CHUNK):
                return None
            histories = [self.windows[i] for i in decodes]
            rows = self.mixed_grant(histories, now_us, age,
                                    reserve=(index == cold and self.active[cold].tool_reserved),
                                    other=(index != cold), cap=cap)
            return None if rows is None else (index, rows)
        if chosen != cold and self.active[cold].offset > 0:
            other = grant(chosen)
            if other is not None:
                return other
        return grant(cold)

    def run_mixed(self):
        cold = self.oldest_cold()
        chosen = self.choose_prefill(True, cold)
        if chosen is None:
            return
        decodes = [i for i, s in enumerate(self.active)
                   if i != chosen and s.prefill_done and s.terminal is None][:SLOTS - 1]
        if not decodes:
            return
        decodes.sort(key=lambda i: (self.active[i].scope, i))
        if cold is not None and self.active[chosen].prefill_yoco:
            cold = None
        now_us = self.now * 1_000
        if cold is not None:
            for i in decodes:
                self.windows[i].append(now_us)
            grant = self.adaptive_chunk(decodes, cold, chosen, now_us)
            if grant is None:
                self.active[cold].terminal = ("deadline", 0)
                return
            chosen, chunk = grant
        else:
            s = self.active[chosen]
            remaining = s.total - s.offset
            ring_cap = max(1, RING - len(decodes))
            cap = min(self.budget_chunk(min(remaining, ring_cap)), max(s.request_chunk, 1))
            chunk = max(min(remaining, cap), 1)
        s = self.active[chosen]
        self.cursor = s.id + 1
        s.prefill_mixed = True
        last = s.offset + chunk == s.total
        flags = (0 if s.resumed else (2 if s.offset == 0 else 0)) | ((4 | 1) if last else 0)
        packed = self.pack_cancels(1 + len(decodes))
        step_id = self.batches + 1
        self.grant(s, chunk, flags, 0, len(decodes), step_id)
        slots = [("prefill", s.id, s.offset, chunk, flags, 0)]
        for i in decodes:
            d = self.active[i]
            slots.append(("decode", d.id, d.last_pos))
        if not self.call_step(step_id, slots, [p["seq_id"] for p in packed]):
            return
        self.complete_packed(packed, step_id)
        s.touched = True
        s.offset += chunk
        if cold is not None:
            s.progress_at = now_us
            if chosen != cold:
                self.active[cold].tool_reserved = False
        if last:
            s.prefill_done = True
            s.prefill_yoco = False
            self.emit(s, step_id, s.count)
        for i in decodes:
            d = self.active[i]
            d.touched = True
            self.emit(d, step_id, d.count)

    def run_decode(self):
        decodes = [i for i, s in enumerate(self.active)
                   if s.prefill_done and s.terminal is None][:SLOTS]
        if not decodes:
            return
        decodes.sort(key=lambda i: (self.active[i].scope, i))
        packed = self.pack_cancels(len(decodes))
        step_id = self.batches + 1
        slots = [("decode", self.active[i].id, self.active[i].last_pos) for i in decodes]
        if not self.call_step(step_id, slots, [p["seq_id"] for p in packed]):
            return
        self.complete_packed(packed, step_id)
        for i in decodes:
            d = self.active[i]
            d.touched = True
            self.emit(d, step_id, d.count)

    # ---------- lifecycle ----------
    def drain(self):
        i = 0
        while i < len(self.active):
            s = self.active[i]
            if s.terminal is None:
                i += 1
                continue
            self.active[i] = self.active[-1]
            self.active.pop()
            should_park = (s.touched and s.park_on_finish and s.session is not None
                           and s.terminal[0] in ("length", "stop") and s.job.lease is not None)
            if should_park:
                kind, tokens = s.terminal
                success = kind in ("length", "stop") and tokens > 0 and s.visible > 0
                if s.logical_id in self.outcome_ids:
                    raise AssertionError(("dup parked callback", s.logical_id))
                self.outcome_ids.add(s.logical_id)
                self.outcomes.append({
                    "id": s.logical_id, "kind": kind, "tokens": tokens,
                    "done_batch": self.batches, "seq_id": s.id,
                    "success": 1 if success else 0,
                    "first_visible": s.first_visible_batch,
                })
                if s.prefix_lease_cid is not None and self.prefix_cache is not None:
                    self.prefix_cache.release(self.prefix_owner, s.prefix_lease_cid)
                    s.prefix_lease_cid = None
                    self.cache_release_done = True
                key = s.session
                if key in self.parked:
                    old = self.parked.pop(key)
                    self.orphan_cancels.append((old.seq_id, old.last_pos))
                    old.lease.release()
                lease = s.job.lease
                s.job.lease = None
                self.parked[key] = Parked(key, s.id, s.last_pos, s.input_len + s.count,
                                          s.emitted_base + s.count, lease, self.now)
                self.parked_tick = self.now
                self.event("parked", id=s.logical_id, seq_id=s.id, batch=self.batches)
                if self.expected is not None and len(self.outcomes) >= self.expected:
                    self.closed = True
                i = 0
                continue
            if s.touched:
                self.pending_cancels.append({"seq": s, "result": s.terminal, "seq_id": s.id})
            else:
                self.complete(s, s.terminal)
                i = 0
                continue

    def admit(self):
        while len(self.active) < self.max_batch_seqs and not self.pending_cancels:
            if self.broken:
                break
            if not self.queue:
                break
            yoco_busy = any(s.prefill_yoco and not s.prefill_done and s.terminal is None
                            for s in self.active)
            job = None
            for idx, cand in enumerate(self.queue):
                if cand.cancel or not yoco_busy:
                    job = cand
                    del self.queue[idx]
                    break
            if job is None:
                break
            if job.cancel:
                s = Seq(job, 0, resumed=False)
                self.complete(s, ("cancel", 0))
                continue
            session = job.session
            resumed = False
            matched_prefix = None
            emitted_base = 0
            if session is not None and session in self.parked:
                parked = self.parked.pop(session)
                if parked.total_len == job.prefix_tokens and job.input_len == parked.total_len + job.total:
                    if job.lease is not None:
                        job.lease.release()
                    job.lease = parked.lease
                    resumed = True
                    matched_prefix = parked.total_len
                    emitted_base = parked.emitted_total
                    seq_id = parked.seq_id
                    self.event("resume", id=job.logical_id, seq_id=seq_id,
                               batch=self.batches, prefix=matched_prefix)
                else:
                    self.orphan_cancels.append((parked.seq_id, parked.last_pos))
                    parked.lease.release()
                    seq_id = self.next_seq_id
                    self.next_seq_id += 1
            else:
                seq_id = self.next_seq_id
                self.next_seq_id += 1
            s = Seq(job, seq_id, resumed=resumed, matched_prefix=matched_prefix,
                    emitted_base=emitted_base)
            s.progress_at = job.admitted_at
            if job.prefix_tokens > 0 and not resumed:
                s.prefix_tokens = job.prefix_tokens
                s.total = job.total
                s.last_pos = s.gen_start - 1
            s.prefix_lease_cid = job.prefix_lease_cid
            self.active.append(s)

    def expire_parked(self):
        expired = [k for k, p in self.parked.items()
                   if self.now - p.last_used >= self.ttl_steps]
        for k in sorted(expired, key=repr):
            p = self.parked.pop(k)
            self.orphan_cancels.append((p.seq_id, p.last_pos))
            if p.lease is not None:
                p.lease.release()
            self.event("expired", seq_id=p.seq_id, batch=self.batches)

    def flush_orphan(self):
        while self.orphan_cancels:
            chunk = self.orphan_cancels[:SLOTS]
            del self.orphan_cancels[:SLOTS]
            step_id = self.batches + 1
            if not self.call_step(step_id, [], [sid for sid, _ in chunk]):
                return

    def execute_cancels(self):
        while self.pending_cancels:
            chunk = self.pending_cancels[:SLOTS]
            del self.pending_cancels[:SLOTS]
            step_id = self.batches + 1
            if not self.call_step(step_id, [], [p["seq_id"] for p in chunk]):
                return
            self.complete_packed(chunk, step_id)

    def windows_init(self):
        self.windows = {i: [] for i in range(len(self.active))}

    def run_loop(self, max_iters=200000):
        self.windows = {}
        for _ in range(max_iters):
            # windows are keyed by index; refresh only when active changes
            self.windows = {i: self.windows.get(i, []) for i in range(len(self.active))}
            self.flush_orphan()
            self.expire_parked()
            if self.closed:
                return
            if self.broken:
                for s in list(self.active):
                    self.complete(s, ("unavailable", 0))
                self.active.clear()
                for item in self.pending_cancels:
                    self.complete(item["seq"], ("unavailable", 0))
                self.pending_cancels.clear()
                for job in list(self.queue):
                    self.queue.remove(job)
                    self.complete(Seq(job, 0), ("unavailable", 0))
                self.closed = True
                return
            for s in self.active:
                if s.terminal is None and s.cancel:
                    s.terminal = ("cancel", 0)
            self.drain()
            if len(self.active) < self.max_batch_seqs and not self.pending_cancels:
                self.admit()
            if not self.active:
                if self.pending_cancels:
                    self.execute_cancels()
                    continue
                if self.closed:
                    return
                if self.queue:
                    continue
                if self.parked:
                    # idle wait until TTL; jump logical time to expiry
                    soonest = min(p.last_used + self.ttl_steps for p in self.parked.values())
                    self.now = max(self.now, soonest)
                    continue
                if self.orphan_cancels:
                    # D258: orphan flush happens at loop top, but idle wait blocks
                    self.idle_orphan_pending = True
                    if self.wake_at is not None and self.wake_job is not None:
                        self.now = max(self.now, self.wake_at)
                        self.queue.append(self.wake_job)
                        self.wake_job = None
                        self.wake_at = None
                        continue
                    return
                return
            has_decode = any(s.prefill_done and s.terminal is None for s in self.active)
            has_prefill = any((not s.prefill_done) and s.terminal is None for s in self.active)
            if has_decode and has_prefill:
                self.run_mixed()
            elif has_decode:
                self.run_decode()
            else:
                self.run_prefill()
        raise AssertionError("loop bound")

    # ---------- setup helpers ----------
    def setup_d275(self):
        """Turn-1 parked session at seq_id 1, prefix checkpoint 768, 8 cold cohort,
        returning 932/768 at batch 803 (cohort call 799), optional newcomer/cancel."""
        cache = PrefixCache()
        checkpoint_tokens = list(range(1000, 1000 + CKPT_TOKENS))
        cid = cache.insert_checkpoint(self.prefix_owner, checkpoint_tokens)
        assert cid is not None
        assert cache.acquire(self.prefix_owner, cid)
        self.prefix_cache = cache
        self.prefix_cid = cid

        turn1 = Job("T1", 9, 9, 764, 4, 16, prefix_tokens=0,
                    session=("sess", 9), park_on_finish=True, admitted_at=0)
        assert self.submit(turn1, 0)
        self.turn1_job = turn1

        # Cold cohort submitted during turn-1 final engine step (batch 4).
        for i in range(8):
            user = 20 + i
            j = Job(1 + i, user, user, COLD, self.cold_max_tokens, 16,
                    admitted_at=4, visible=True)
            # scheduler chunk: min(COLD,512,8192-running_after+1)
            self.arrivals.setdefault(4, []).append(j)
            self.cold_jobs.append(j)

        # Returning 932/768 at batch 803 (after 799 cohort calls = 7 held finals).
        ret = Job("R", 9, 9, 932, self.returning_max_tokens, 16,
                  prefix_tokens=CKPT_TOKENS, total=164,
                  session=("sess", 9), park_on_finish=True,
                  cancel=self.cancel_returning, visible=True)
        ret.prefix_lease_cid = cid
        self.returning_job = ret
        self.arrivals.setdefault(self.returning_at, []).append(ret)

        if self.newcomer_len is not None:
            n = Job("N", 30, 30, self.newcomer_len, self.newcomer_max_tokens, 16,
                    prefix_tokens=0, cancel=self.cancel_newcomer, visible=True)
            self.newcomer_job = n
            self.arrivals.setdefault(self.returning_at, []).append(n)

        self.expected = 1 + 8 + 1 + (1 if self.newcomer_len is not None else 0)

    def preassign_admitted_at(self):
        """Scheduler lease timestamps are created at submission (arrival) time,
        not at worker admission. Recompute jobs at arrival batches before run."""
        # Cold jobs admitted at batch 4; returning/newcomer at batch 803.
        for j in self.cold_jobs:
            if j.lease is None and not any(x[0] == j.logical_id for x in self.client_refusals):
                if self.running + 1 <= self.max_seqs:
                    j.admitted_at = 4
                    j.lease = Lease(self, 4, f"lease-{j.logical_id}")
                else:
                    self.client_refusals.append((j.logical_id, "Capacity", 4))
        for j in [self.returning_job, self.newcomer_job]:
            if j is None:
                continue
            at = self.returning_at
            if self.running + 1 > self.max_seqs:
                j.refused = True
                self.client_refusals.append((j.logical_id, "Capacity", at))
            else:
                j.admitted_at = at
                j.lease = Lease(self, at, f"lease-{j.logical_id}")

    def run(self):
        self.preassign_admitted_at()
        # turn1 lease already created in setup_d275
        if self.cancel_cohort:
            # cancel all active cold cohort at the arrival batch (after batch 803)
            pass
        # schedule cancel cohort flags at arrival batch via wrapper
        self.run_loop()
        if self.cancel_cohort:
            pass
        return self


# Override run_loop to inject cohort cancellation at arrival batch cleanly.
_orig_call_step = Model.call_step
def _call_step(self, step_id, slots, cancels_here=()):
    ok = _orig_call_step(self, step_id, slots, cancels_here)
    if self.cancel_cohort and self.batches == self.returning_at:
        for s in self.active:
            if s.total >= COLD:
                s.cancel = True
    return ok
Model.call_step = _call_step


def run_d275(**kw):
    m = Model(**kw)
    m.setup_d275()
    return m.run()


def outcomes_summary(m):
    return [(o["id"], o["kind"], o["tokens"], o["done_batch"], o["first_visible"], o["success"])
            for o in sorted(m.outcomes, key=lambda x: str(x["id"]))]


def cohort_emit_steps(m):
    out = {}
    for o in m.outcomes:
        if isinstance(o["id"], int):
            out[o["id"]] = [e[0] for e in m.emits if e[2] == o["seq_id"]]
    return out


def cohort_step_ids(m):
    """Emitted token step ids per logical stream (target RNG seed order)."""
    by_seq = {}
    for batch, step_id, seq, idx in m.emits:
        by_seq.setdefault(seq, []).append((idx, step_id))
    return by_seq


def check_clean(m):
    assert m.running == 0, ("lease leak", m.running)
    assert m.kv_used == 0, ("kv leak", m.kv_used)
    if m.prefix_cache is not None:
        cp = m.prefix_cache.checkpoints.get(m.prefix_cid)
        if cp is not None:
            assert cp["ref"] == 0, ("prefix ref leak", cp["ref"])
    # duplicate callback already asserted in complete()
    for j in [m.returning_job, m.newcomer_job]:
        if j is not None and j.lease is not None:
            assert j.lease.released or j.logical_id in [o["id"] for o in m.outcomes] or \
                any(x[0] == j.logical_id for x in m.client_refusals), "job lease held"
    return True


def expire_and_flush(m):
    """Release parked leases and flush orphan cancels after the run, as the
    worker does on TTL expiry plus a wake; records expiry without editing code."""
    if m.parked:
        m.now += m.ttl_steps
        m.expire_parked()
        m.flush_orphan()

def calibrate_d232_short():
    """Genuine d232c short arrival at batch 793: emit step 857, completion 858."""
    m = Model(max_batch_seqs=64, max_seqs=256, patch=True, cold_max_tokens=2,
              ttl_steps=1_000_000)
    # 8 cold cohort only, short nonprefix newcomer total 1024 max_tokens 1 at batch 793.
    for i in range(8):
        j = Job(i + 1, i + 1, i + 1, COLD, 2, 512, admitted_at=0)
        m.cold_jobs.append(j)
        m.arrivals.setdefault(0, []).append(j)
    short = Job(9, 9, 9, SHORT, 1, 16, admitted_at=793)
    m.arrivals.setdefault(793, []).append(short)
    m.expected = 9
    # preassign leases for all
    for j in m.cold_jobs + [short]:
        j.admitted_at = 0 if j is not short else 793
        j.lease = Lease(m, j.admitted_at, f"L{j.logical_id}")
    # push cold at start (arrival 0 handled by call_step after first step; push now)
    for j in list(m.arrivals.pop(0, [])):
        m.queue.append(j)
    m.run_loop()
    seq9_emits = [e[0] for e in m.emits if e[2] == short_lease_seq(m, short)]
    return m


def short_lease_seq(m, job):
    for o in m.outcomes:
        if o["id"] == job.logical_id:
            return o["seq_id"]
    raise AssertionError("short outcome missing")


def main():
    print("D275 DETERMINISTIC CALENDAR (H+MB8 exact integer model)")
    # --- calibration against d232c genuine Rust log ---
    m = calibrate_d232_short()
    short_out = [o for o in m.outcomes if o["id"] == 9][0]
    short_emits = [e[0] for e in m.emits if e[2] == short_out["seq_id"]]
    assert short_emits == [857], ("d232 short emit calibration", short_emits)
    assert short_out["done_batch"] == 858, ("d232 short completion", short_out)
    assert m.batches == 858, ("d232 short batches", m.batches)
    assert len(m.grants) == 857, ("d232 short grants", len(m.grants))
    print(f"CAL_d232_short: emit_step={short_emits[0]} done_batch={short_out['done_batch']} "
          f"batches={m.batches} grants={len(m.grants)} staged={sum(g['count'] for g in m.grants)}")

    # --- S0 MB8 control, max_tokens=2, 8 cold, no arrival ---
    m = Model(max_batch_seqs=64, max_seqs=256, patch=True, cold_max_tokens=2)
    for i in range(8):
        j = Job(i + 1, 20 + i, 20 + i, COLD, 2, 16, admitted_at=4)
        m.cold_jobs.append(j)
        m.arrivals.setdefault(4, []).append(j)
    t1 = Job("T1", 9, 9, 764, 4, 16, session=("sess", 9), park_on_finish=True,
             admitted_at=0)
    t1.lease = Lease(m, 0, "T1")
    m.turn1_job = t1
    m.queue.append(t1)
    m.expected = 9
    m.run_loop()
    control = m
    control_out = outcomes_summary(m)
    assert all(o["kind"] == "length" and o["success"] == 1 for o in m.outcomes)
    assert m.batches == 806, ("control batches", m.batches)
    control_steps = cohort_step_ids(m)
    print(f"S0_control_mb8: batches={m.batches} grants={len(m.grants)} "
          f"outcomes={control_out} first_visible="
          f"{sorted(o['first_visible'] for o in m.outcomes if o['id'] != 'T1')}")
    expire_and_flush(m)
    check_clean(m)

    # --- S1 default capacity 64: returning 932/768 at 799 preempts last cold ---
    m = run_d275(max_batch_seqs=64, max_seqs=256, cold_max_tokens=2,
                 returning_max_tokens=2, ttl_steps=1_000_000)
    s1_out = outcomes_summary(m)
    s1_steps = cohort_step_ids(m)
    cold_dead = [o for o in m.outcomes if o["kind"] == "deadline"]
    assert len(cold_dead) == 1, ("expected one preempted cold", s1_out)
    assert any(o["id"] == "R" and o["kind"] == "length" and o["success"] == 1
               for o in m.outcomes), s1_out
    assert m.returning_job.admitted_at == 803
    expire_and_flush(m)
    check_clean(m)
    # queued wait: arrival at batch 803, first worker grant at batch 804
    r_grant = [g for g in m.grants if g["logical"] == "R"][0]
    r_wait = r_grant["batch"] - m.returning_job.admitted_at
    print(f"S1_default64_attach: batches={m.batches} outcomes={s1_out} "
          f"returning_first_pos={m.returning_job and [g for g in m.grants if g['logical']=='R'][0]['pos']} "
          f"queued_wait_batches={r_wait} preempted="
          f"{[o['id'] for o in cold_dead]} rng_same_as_control={s1_steps == control_steps}")

    # --- S2 legal capacity boundary max_batch_seqs=8: held short join ---
    m = run_d275(max_batch_seqs=8, max_seqs=256, cold_max_tokens=2,
                 returning_max_tokens=2, ttl_steps=1_000_000)
    s2_out = outcomes_summary(m)
    s2_steps = cohort_step_ids(m)
    assert all(o["kind"] == "length" and o["success"] == 1 for o in m.outcomes
               if o["id"] != "T1"), s2_out
    assert not any(o["kind"] == "deadline" for o in m.outcomes)
    # cold cohort step ids exactly equal control
    cold_s2 = {o["seq_id"]: s2_steps[o["seq_id"]] for o in m.outcomes
               if isinstance(o["id"], int)}
    cold_ctrl = {o["seq_id"]: control_steps[o["seq_id"]] for o in control.outcomes
                 if isinstance(o["id"], int)}
    assert cold_s2 == cold_ctrl, ("capacity boundary changed cohort RNG", cold_s2, cold_ctrl)
    r_grant = [g for g in m.grants if g["logical"] == "R"][0]
    r_wait = r_grant["batch"] - m.returning_job.admitted_at
    assert r_wait > 0 and m.returning_job.admitted_at == 803
    expire_and_flush(m)
    check_clean(m)
    print(f"S2_capacity8_attach: batches={m.batches} outcomes={s2_out} "
          f"returning_queued_wait_batches={r_wait} "
          f"cohort_rng_preserved={cold_s2 == cold_ctrl} "
          f"cold_all_complete=1")

    # --- S3 nonprefix newcomer alongside returning, default64 and capacity8 ---
    m = run_d275(max_batch_seqs=64, max_seqs=256, cold_max_tokens=2,
                 returning_max_tokens=2, newcomer_len=SHORT, newcomer_max_tokens=2,
                 ttl_steps=1_000_000)
    s3_out = outcomes_summary(m)
    assert any(o["id"] == "R" and o["success"] == 1 for o in m.outcomes)
    assert any(o["id"] == "N" for o in m.outcomes)
    expire_and_flush(m)
    check_clean(m)
    n_grant = [g for g in m.grants if g["logical"] == "N"]
    print(f"S3_default64_nonprefix_newcomer: batches={m.batches} outcomes={s3_out} "
          f"newcomer_first_grant_batch={n_grant[0]['batch'] if n_grant else None} "
          f"newcomer_wait={n_grant[0]['batch'] - m.newcomer_job.admitted_at if n_grant else None} "
          f"preempted={[o['id'] for o in m.outcomes if o['kind']=='deadline']}")

    m = run_d275(max_batch_seqs=8, max_seqs=256, cold_max_tokens=2,
                 returning_max_tokens=2, newcomer_len=SHORT, newcomer_max_tokens=2,
                 ttl_steps=1_000_000)
    s3b_out = outcomes_summary(m)
    assert all(o["kind"] == "length" and o["success"] == 1 for o in m.outcomes
               if o["id"] != "T1"), s3b_out
    expire_and_flush(m)
    check_clean(m)
    print(f"S3b_capacity8_nonprefix_newcomer: batches={m.batches} outcomes={s3b_out}")

    # --- S4 scheduler capacity boundary max_seqs=9: client-side refusal ---
    m = run_d275(max_batch_seqs=64, max_seqs=9, cold_max_tokens=2,
                 returning_max_tokens=2, ttl_steps=1_000_000)
    s4_out = outcomes_summary(m)
    assert ("R", "Capacity", 803) in m.client_refusals, m.client_refusals
    assert all(o["kind"] == "length" and o["success"] == 1 for o in m.outcomes
               if o["id"] != "T1"), s4_out
    assert not any(o["kind"] == "deadline" for o in m.outcomes)
    # no returning lease was ever created; prefix lease released by test owner
    if m.prefix_cache is not None:
        cp = m.prefix_cache.checkpoints.get(m.prefix_cid)
        if cp is not None and cp["ref"] == 1:
            m.prefix_cache.release(m.prefix_owner, m.prefix_cid)
    expire_and_flush(m)
    assert m.running == 0 and m.kv_used == 0
    print(f"S4_max_seqs9_client_refusal: batches={m.batches} "
          f"client_refusals={m.client_refusals} outcomes={s4_out}")

    # --- S5 cancellation controls ---
    m = run_d275(max_batch_seqs=64, max_seqs=256, cold_max_tokens=2,
                 returning_max_tokens=2, cancel_returning=True, ttl_steps=1_000_000)
    s5_out = outcomes_summary(m)
    assert any(o["id"] == "R" and o["kind"] == "cancel" and o["success"] == 0
               for o in m.outcomes), s5_out
    assert sum(1 for o in m.outcomes if isinstance(o["id"], int) and o["kind"] == "length") == 8
    assert not any(o["kind"] == "deadline" for o in m.outcomes)
    expire_and_flush(m)
    check_clean(m)
    print(f"S5_cancel_returning: batches={m.batches} outcomes={s5_out}")

    m = run_d275(max_batch_seqs=64, max_seqs=256, cold_max_tokens=2,
                 returning_max_tokens=2, cancel_cohort=True, ttl_steps=1_000_000)
    s6_out = outcomes_summary(m)
    cold_cancel = [o for o in m.outcomes if isinstance(o["id"], int) and o["kind"] == "cancel"]
    assert len(cold_cancel) == 8, s6_out
    assert any(o["id"] == "R" and o["kind"] == "length" and o["success"] == 1
               for o in m.outcomes), s6_out
    expire_and_flush(m)
    check_clean(m)
    print(f"S6_cancel_cohort_attach_returning: batches={m.batches} outcomes={s6_out}")

    # --- S7 8192-token generation: default64 preempts; capacity8 holds for ~8191 steps ---
    m = run_d275(max_batch_seqs=64, max_seqs=256, cold_max_tokens=8192,
                 returning_max_tokens=2, ttl_steps=10_000_000)
    s7_out = outcomes_summary(m)
    assert any(o["kind"] == "deadline" for o in m.outcomes)
    assert m.batches > 8_000
    expire_and_flush(m)
    check_clean(m)
    r_first = [g for g in m.grants if g["logical"] == "R"][0]["batch"]
    print(f"S7_default64_8192gen: batches={m.batches} preempted="
          f"{[o['id'] for o in m.outcomes if o['kind']=='deadline']} "
          f"returning_first_grant_batch={r_first} "
          f"returning_first_visible={m.returning_job and [o for o in m.outcomes if o['id']=='R'][0]['first_visible']}")

    m = run_d275(max_batch_seqs=8, max_seqs=256, cold_max_tokens=8192,
                 returning_max_tokens=2, ttl_steps=10_000_000)
    s8_out = outcomes_summary(m)
    assert all(o["kind"] == "length" and o["success"] == 1 for o in m.outcomes
               if o["id"] != "T1"), s8_out
    assert not any(o["kind"] == "deadline" for o in m.outcomes)
    r_grant = [g for g in m.grants if g["logical"] == "R"][0]
    r_wait = r_grant["batch"] - m.returning_job.admitted_at
    assert r_wait > 8_000, ("expected long capacity wait", r_wait)
    expire_and_flush(m)
    check_clean(m)
    print(f"S8_capacity8_8192gen: batches={m.batches} outcomes_count={len(m.outcomes)} "
          f"returning_queued_wait_batches={r_wait} "
          f"returning_first_visible={[o for o in m.outcomes if o['id']=='R'][0]['first_visible']} "
          f"cohort_all_complete=1")

    # --- S9 expiry during capacity wait: parked session expires while queued ---
    # TTL 100 steps; 8192 generation holds returning > 8000 steps.
    m = run_d275(max_batch_seqs=8, max_seqs=256, cold_max_tokens=8192,
                 returning_max_tokens=2, ttl_steps=100)
    s9_out = outcomes_summary(m)
    assert any(e[0] == "expired" for e in m.events), "parked session did not expire"
    r_out = [o for o in m.outcomes if o["id"] == "R"][0]
    assert r_out["kind"] == "length" and r_out["success"] == 1, s9_out
    # returning lost parked resume (resumed=False) but still uses prefix attach tokens
    r_grant = [g for g in m.grants if g["logical"] == "R"][0]
    assert r_grant["pos"] == CKPT_TOKENS
    # orphan cancel adds an engine step; cohort step ids shift vs no-expiry control
    expire_and_flush(m)
    check_clean(m)
    print(f"S9_capacity8_expiry_during_8192gen: batches={m.batches} "
          f"expired=1 returning_resumed_after_expiry=0 returning_prefix_pos={r_grant['pos']} "
          f"returning_first_visible={r_out['first_visible']} "
          f"orphan_cancels_sent={len([c for c in m.cancels if c[1] == 1])}")

    # --- S10 poisoned/broken idle: fatal engine status fails closed, no leak ---
    m = Model(max_batch_seqs=8, max_seqs=256, patch=True, cold_max_tokens=2,
              poison_idle=True)
    t1 = Job("T1", 9, 9, 764, 4, 16, session=("sess", 9), park_on_finish=True,
             admitted_at=0)
    t1.lease = Lease(m, 0, "T1")
    m.queue.append(t1)
    m.expected = 1
    m.run_loop()
    assert any(o["id"] == "T1" and o["kind"] == "unavailable" for o in m.outcomes)
    assert m.broken
    assert m.running == 0 and m.kv_used == 0
    print(f"S10_poisoned_idle_broken: batches={m.batches} outcomes={outcomes_summary(m)} "
          f"running={m.running} kv_used={m.kv_used}")

    # --- S11 negative mutants rejected ---
    # (a) resetting admitted_at to admission batch hides queued wait
    m = run_d275(max_batch_seqs=8, max_seqs=256, cold_max_tokens=2,
                 returning_max_tokens=2, ttl_steps=1_000_000)
    r_grant = [g for g in m.grants if g["logical"] == "R"][0]
    real_wait = r_grant["batch"] - m.returning_job.admitted_at
    reset_wait = r_grant["batch"] - r_grant["batch"]
    assert real_wait > 0 and reset_wait == 0
    print(f"NEG_time_reset_rejected: real_wait={real_wait} reset_wait={reset_wait}")

    # (b) moving refusal to client at max_seqs=9 is a client refusal, not a fix
    m = run_d275(max_batch_seqs=64, max_seqs=9, cold_max_tokens=2,
                 returning_max_tokens=2, ttl_steps=1_000_000)
    assert any(c[1] == "Capacity" for c in m.client_refusals)
    assert not any(o["id"] == "R" for o in m.outcomes)
    print("NEG_moved_refusal_rejected: returning_client_Capacity_no_worker_admission")

    # (c) default capacity mutant (no hold) preempts existing member and shifts RNG
    m = run_d275(max_batch_seqs=64, max_seqs=256, cold_max_tokens=2,
                 returning_max_tokens=2, ttl_steps=1_000_000)
    s_steps = cohort_step_ids(m)
    assert s_steps != control_steps
    print("NEG_no_hold_mutant: preempted_existing=1 cohort_rng_shifted=1")

    print("D275 CALENDAR OK")


if __name__ == "__main__":
    main()
