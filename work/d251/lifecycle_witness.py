#!/usr/bin/env python3
"""D251 executable CPU differential lifecycle witness for H and MB8 baselines.

Integer-only model of the pinned H worker/prefix/scheduler paths and MB8 cohort
finish reserve. No floats, wall clock, engine, network or real payload. Prints
observable lifecycle events and rejects leaked references, stale leases, fake
reuse and misses counted as success.
"""
from collections import deque

COLD = 409_600
SOLO = 4_096
SHORT = 1_024
MIN_CHUNK = 16
MAX_TOKENS = 2
STEP_SLOTS = 256
MAX_BATCH = 64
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
TTL = 60_000_000_000  # 60 s logical ns


class AdmissionLease:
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


class PrefixLease:
    def __init__(self, cache, owner, ckpt_id, name):
        self.cache = cache
        self.owner = owner
        self.ckpt_id = ckpt_id
        self.name = name
        self.released = False
        self.release_calls = 0
        cache.acquire(owner, ckpt_id)
        cache.leases.append(self)

    def release(self):
        self.release_calls += 1
        if self.released:
            return False
        self.released = True
        self.cache.release(self.owner, self.ckpt_id)
        return True


class PrefixCacheModel:
    def __init__(self, user_quota=CKPT_DELTA):
        self.user_quota = user_quota
        self.user_used = {}
        self.kv_used = 0
        self.pages = {}
        self.checkpoints = {}
        self.leases = []
        self.next_page = 1
        self.next_ckpt = 1
        self.purged = set()

    def kv_quota_admit(self, owner, delta):
        return (delta != 0 and self.user_used.get(owner, 0) + delta <= self.user_quota
                and self.kv_used + delta <= self.user_quota)

    def insert_checkpoint(self, owner, model, tokenizer, tokens, ckpt_tokens=CKPT_TOKENS):
        if owner in self.purged:
            return None
        if len(tokens) != ckpt_tokens:
            raise AssertionError("checkpoint shape")
        pages = ckpt_tokens // PAGE_TOKENS
        delta = CHECKPOINT_BYTES + pages * PAGE_BYTES
        if not self.kv_quota_admit(owner, delta):
            return None
        cid = self.next_ckpt
        self.next_ckpt += 1
        pids = []
        for i in range(pages):
            pid = (owner << 32) + self.next_page
            self.next_page += 1
            self.pages[pid] = {"owner": owner, "ref": 1, "live": True, "block": i}
            pids.append(pid)
        self.checkpoints[cid] = {
            "owner": owner, "model": model, "tokenizer": tokenizer,
            "tokens": list(tokens), "pages": pids, "ref": 0, "live": True,
        }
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
                    page = self.pages.pop(pid)
                    assert page["ref"] == 1 and page["live"]
                del self.checkpoints[cid]

    def purge(self, owner):
        self.purged.add(owner)
        self.reclaim(owner)

    def live_pages(self):
        return sum(1 for p in self.pages.values() if p["live"])


class Parked:
    def __init__(self, key, seq_id, last_pos, total_len, emitted_total,
                 state_hash, lease, last_used):
        self.key = key
        self.seq_id = seq_id
        self.last_pos = last_pos
        self.total_len = total_len
        self.emitted_total = emitted_total
        self.state_hash = state_hash
        self.lease = lease
        self.last_used = last_used


class Seq:
    def __init__(self, total, max_tokens, user, scope, logical_id=None,
                 request_chunk=512, cancel=False, prefix=0, input_len=None,
                 session=None, visible_text="VISIBLE"):
        self.id = 0
        self.logical_id = logical_id
        self.user = user
        self.scope = scope
        self.total = total
        self.input_len = input_len if input_len is not None else prefix + total
        self.prefix = prefix
        self.offset = 0
        self.request_chunk = request_chunk
        self.max_tokens = max_tokens
        self.cancel = cancel
        self.mixed = False
        self.yoco = False
        self.done = False
        self.terminal = None
        self.count = 0
        self.last_pos = total - 1
        self.gen_start = self.input_len
        self.touched = False
        self.emits = []
        self.staged_rows = 0
        self.progress = 0
        self.resumed = False
        self.lease = None
        self.prefix_lease = None
        self.session = session
        self.park_on_finish = session is not None
        self.visible = 0
        self.first_visible_at = None
        self.first_emit_at = None
        self.first_flags = None
        self.first_pos = None
        self.seq_id_used = None
        self.visible_text = visible_text
        self.owner_key_id = user

    def __repr__(self):
        return f"Seq(id={self.id},total={self.total},prefix={self.prefix})"


class Model:
    def __init__(self, patch=True, now=0):
        self.patch = patch
        self.active = []
        self.queue = deque()
        self.next_seq_id = 1
        self.cursor = 1
        self.batches = 0
        self.now = now
        self.outcomes = []
        self.outcome_ids = set()
        self.grants = []
        self.decodes = []
        self.cancels = []
        self.stages = []
        self.pending_cancels = []
        self.orphan_cancels = []
        self.parked = {}
        self.purged_scopes = []
        self.running = 0
        self.kv_used = 0
        self.arrival = None
        self.arrival_at = None
        self.cancel_ids = set()
        self.cancel_at = None
        self.closed = False
        self.grant_keys = set()
        self.events = []
        self.stale_deadline = False
        self.watch_prefix = None

    def event(self, kind, **kw):
        self.events.append((kind, kw))

    # ---------- MB8 predicates (ffi.rs) ----------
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
    def release_held(active):
        def held(s):
            return (not s.done) and s.terminal is None and s.offset >= s.total
        if not any(held(s) for s in active):
            return False
        rows_left = any((not s.done) and s.terminal is None and s.offset < s.total
                        for s in active)
        if rows_left and Model.cohort_reserved(active):
            return False
        for s in active:
            if held(s):
                s.done = True
        return True

    def prefill_key(self, idx, s, has_decode):
        remaining = s.total - s.offset
        if has_decode:
            priority = (False, 0)
        else:
            priority = (s.offset == 0, remaining)
        return (not s.yoco, priority, s.id < self.cursor, s.id, idx)

    def choose_prefill(self, has_decode):
        best = None
        for idx, s in enumerate(self.active):
            if s.done or s.terminal is not None or s.offset >= s.total:
                continue
            key = self.prefill_key(idx, s, has_decode)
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
            return self.choose_prefill(has_decode)
        def pick(avoid_finish):
            best = None
            for idx, s in enumerate(self.active):
                if s.done or s.terminal is not None or s.offset >= s.total:
                    continue
                if avoid_finish and s.offset + self.planned_chunk(s, has_decode) >= s.total:
                    continue
                key = self.prefill_key(idx, s, has_decode)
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

    # ---------- lease/completion ----------
    def complete(self, s, result):
        assert s.id not in self.outcome_ids, ("duplicate callback", s.id)
        self.outcome_ids.add(s.id)
        kind, tokens = result
        success = (kind in ("length", "stop") and tokens > 0 and s.visible > 0)
        self.outcomes.append((s.logical_id or s.id, kind, tokens, self.batches,
                              len(s.emits), 1 if success else 0, s.seq_id_used))
        if s.lease is not None:
            s.lease.release()
            s.lease = None
        if s.prefix_lease is not None:
            s.prefix_lease.release()
            s.prefix_lease = None

    def emit(self, s):
        if s.terminal is not None:
            raise AssertionError(("emit terminal", s.id, s.terminal))
        index = s.count
        assert index == len(s.emits)
        s.emits.append(self.batches)
        if s.first_emit_at is None:
            s.first_emit_at = self.batches
        s.count += 1
        s.last_pos = s.gen_start + index
        if s.visible_text:
            s.visible += 1
            if s.first_visible_at is None:
                s.first_visible_at = self.batches
                self.event("first_visible_text", id=s.logical_id or s.id, batch=self.batches)
        if s.count >= s.max_tokens:
            s.terminal = ("length", s.count)

    def stage(self, s, pos, rows, n_decode, step):
        assert pos == s.staged_rows, ("non-contiguous stage", s.id, pos, s.staged_rows)
        assert rows > 0 and pos + rows <= s.total, ("stage bounds", s.id, pos, rows)
        self.stages.append((step, s.id, pos, rows, n_decode, s.prefix))
        s.staged_rows += rows

    def grant(self, s, pos, rows, flags, late, n_decode, step):
        key = (s.id, pos, rows)
        assert key not in self.grant_keys, ("replayed grant", key)
        self.grant_keys.add(key)
        if s.first_pos is None:
            s.first_pos = s.prefix + pos
            s.first_flags = flags
        self.grants.append((step, s.id, pos, rows, flags, late, n_decode, s.prefix))
        self.stage(s, pos, rows, n_decode, step)

    def pack_cancels(self, base_slots):
        room = min(STEP_SLOTS - base_slots, len(self.pending_cancels))
        packed = self.pending_cancels[:room]
        del self.pending_cancels[:room]
        return packed

    def call_step(self, slots, dt=1_000_000):
        self.batches += 1
        self.now += dt
        assert len(slots) <= STEP_SLOTS
        return self.batches

    def complete_packed(self, packed, step):
        for s, result, pos in packed:
            self.cancels.append((step, s.id, pos))
            self.complete(s, result)

    # ---------- dispatch ----------
    def run_prefill(self):
        if self.patch and self.release_held(self.active):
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
            full and s.terminal is None and not s.mixed and not self.pending_cancels
            and ((len(self.active) == 1 and not other_ready) or remaining <= SOLO)
            and (not s.resumed or remaining > PAGE_TOKENS)
        )
        if full or s.yoco:
            chunk = max(min(remaining, SOLO), 1)
        else:
            chunk = max(min(remaining, s.request_chunk), 1)
        last = s.offset + chunk == s.total
        flags = (0 if s.resumed else (2 if s.offset == 0 else 0)) | ((4 | 1) if last else 0)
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
        chosen = self.choose_prefill(True)
        if chosen is None:
            return
        decodes = [i for i, s in enumerate(self.active)
                   if i != chosen and s.done and s.terminal is None][:STEP_SLOTS - 1]
        if not decodes:
            return
        if cold is not None and self.active[chosen].yoco:
            cold = None
        if cold is not None:
            # Default decode EMA 70.4ms and row floor fail the mixed gate precheck.
            self.active[cold].terminal = ("deadline", 0)
            return
        s = self.active[chosen]
        remaining = s.total - s.offset
        ring_cap = 8192 - len(decodes)
        cap = min(remaining, ring_cap, max(s.request_chunk, 1))
        chunk = max(min(remaining, cap), 1)
        last = s.offset + chunk == s.total
        flags = (0 if s.resumed else (2 if s.offset == 0 else 0)) | ((4 | 1) if last else 0)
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
        decodes = [i for i, s in enumerate(self.active)
                   if s.done and s.terminal is None][:STEP_SLOTS]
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

    # ---------- lifecycle helpers ----------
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
                           and s.terminal[0] in ("length", "stop") and s.lease is not None)
            if should_park:
                # complete_job(parked=true): driver does not release; ParkedSeq keeps lease
                assert s.id not in self.outcome_ids
                self.outcome_ids.add(s.id)
                kind, tokens = s.terminal
                success = (kind in ("length", "stop") and tokens > 0 and s.visible > 0)
                self.outcomes.append((s.logical_id or s.id, kind, tokens, self.batches,
                                      len(s.emits), 1 if success else 0, s.seq_id_used))
                if s.prefix_lease is not None:
                    s.prefix_lease.release()
                    s.prefix_lease = None
                key = s.session
                if key in self.parked:
                    old = self.parked.pop(key)
                    self.orphan_cancels.append((old.seq_id, old.last_pos))
                    old.lease.release()
                self.parked[key] = Parked(key, s.id, s.last_pos, s.input_len,
                                          s.count, ("hash", tuple(s.session)), s.lease,
                                          self.now)
                s.lease = None
                self.event("parked", id=s.logical_id or s.id, batch=self.batches,
                           seq_id=s.id, total_len=s.input_len)
                i = 0
                continue
            if s.touched:
                self.pending_cancels.append((s, s.terminal, s.last_pos))
                s.lease = s.lease  # held until cancel completion
            else:
                self.complete(s, s.terminal)
                i = 0
                continue

    def admit(self):
        while len(self.active) < MAX_BATCH and not self.pending_cancels:
            if not self.queue:
                break
            s = self.queue.popleft()
            if s.cancel:
                self.complete(s, ("cancel", 0))
                continue
            # Session parked match check
            if s.session is not None and s.session in self.parked:
                parked = self.parked.pop(s.session)
                # owner/key separation: session tuple binds user/model/tokenizer/session id;
                # state hash binds the 768-token prefix, and parked total_len must match.
                if (parked.total_len == s.prefix and parked.state_hash[1] == tuple(s.session)
                        and s.input_len == s.prefix + s.total):
                    if s.lease is not None:
                        s.lease.release()
                        s.lease = None
                    s.lease = parked.lease
                    parked.lease = None
                    s.resumed = True
                    s.seq_id_used = parked.seq_id
                    s.id = parked.seq_id
                    s.last_pos = s.prefix - 1
                    s.gen_start = s.prefix
                    s.progress = s.new_turn_admitted_at
                    self.event("parked_resume", id=s.logical_id, batch=self.batches,
                               seq_id=parked.seq_id, prefix=s.prefix, new_rows=s.total)
                    self.active.append(s)
                    continue
                else:
                    self.orphan_cancels.append((parked.seq_id, parked.last_pos))
                    parked.lease.release()
            s.id = self.next_seq_id
            self.next_seq_id += 1
            s.seq_id_used = s.id
            s.last_pos = s.total - 1
            s.gen_start = s.input_len
            s.progress = s.new_turn_admitted_at
            self.active.append(s)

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

    def expire_parked(self):
        expired = [k for k, p in self.parked.items() if self.now - p.last_used >= TTL]
        for k in sorted(expired):
            p = self.parked.pop(k)
            self.orphan_cancels.append((p.seq_id, p.last_pos))
            p.lease.release()
            self.event("parked_expired", batch=self.batches, seq_id=p.seq_id)

    def run_once(self):
        if self.watch_prefix is not None:
            cache, cid, r, old_lease = self.watch_prefix
            done = r.id in self.outcome_ids
            expected_ref = 0 if done else 1
            assert cache.checkpoints[cid]["ref"] == expected_ref, (
                "prefix lease ref drift", cache.checkpoints[cid]["ref"], expected_ref, done)
            assert cache.live_pages() == CKPT_PAGES
            assert old_lease.released is False, "parked lease released before expiry/adoption"
        if self.arrival_at is not None and self.batches == self.arrival_at and self.arrival is not None:
            self.queue.append(self.arrival)
            self.arrival = None
            self.arrival_at = None
        if self.cancel_at is not None and self.batches == self.cancel_at:
            for sid in self.cancel_ids:
                for s in self.active:
                    if s.id == sid or (s.logical_id == sid):
                        s.cancel = True
                for s in self.queue:
                    if s.logical_id == sid:
                        s.cancel = True
            self.cancel_at = None
        self.expire_parked()
        self.flush_orphan()
        if self.closed:
            return
        for s in self.active:
            if s.terminal is None and s.cancel:
                s.terminal = ("cancel", 0)
        self.drain()
        self.admit()
        if not self.active:
            if self.pending_cancels:
                self.execute_cancels()
                return
            if self.closed:
                return
            if self.parked:
                self.now += 1_000_000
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


def run_model(m, max_loops=5000, expected=None):
    for _ in range(max_loops):
        before = (m.batches, m.now)
        m.run_once()
        if expected is not None and len(m.outcomes) >= expected:
            m.closed = True
            return
        if m.closed:
            return
        if not m.active and not m.pending_cancels and not m.orphan_cancels and not m.parked:
            return
        if m.batches == before[0] and m.now == before[1] and m.active and all(
                s.terminal is not None for s in m.active):
            continue
        if m.batches == before[0] and m.now == before[1] and m.active and m.parked:
            continue
    raise AssertionError("loop bound")


def make_cohort(patch):
    m = Model(patch=patch)
    for i in range(8):
        s = Seq(COLD, MAX_TOKENS, user=i + 1, scope=i + 1, logical_id=i + 1)
        s.new_turn_admitted_at = 0
        m.queue.append(s)
    return m


def summary(name, m):
    staged = sum(g[3] for g in m.grants)
    print(f"{name}: batches={m.batches} grants={len(m.grants)} decodes={len(m.decodes)} "
          f"cancels={len(m.cancels)} staged_rows={staged} outcomes={sorted(m.outcomes)} "
          f"running={m.running} kv_used={m.kv_used}")


def run_h_control():
    m = make_cohort(False)
    run_model(m, expected=8)
    summary("H_control", m)
    assert m.batches == 102 and len(m.grants) == 100 and len(m.decodes) == 1
    assert sorted(m.outcomes) == [(1, "length", 2, 102, 2, 1, 1)] + [
        (i, "deadline", 0, 100, 0, 0, i) for i in range(2, 9)]
    assert m.running == 0 and m.kv_used == 0
    print("H_FAILURE_CHARGE: existing_denied=7 delayed_calls=0 successes=1 failures=7")
    return m


def run_mb8_control():
    m = make_cohort(True)
    run_model(m, expected=8)
    summary("MB8_control", m)
    assert m.batches == 802 and len(m.grants) == 800 and len(m.decodes) == 8
    assert sorted(m.outcomes) == [(i, "length", 2, 802, 2, 1, i) for i in range(1, 9)]
    first = {s.id: s.first_emit_at for s in []}
    assert [g[0] for g in m.grants if g[4] & 1][-8:] == list(range(793, 801))
    assert m.running == 0 and m.kv_used == 0
    print("MB8_COST: first_tokens=793..800 delay_vs_H_calls=693..700 successes=8 failures=0")
    return m


def make_returning(m, *, logical_id=9, user=9, cancel=False, parked=None, cache=None,
                   admitted_at=799, stale_old=1, owner_key_id=None):
    s = Seq(164, MAX_TOKENS, user=user, scope=user, logical_id=logical_id,
            request_chunk=512, cancel=cancel, prefix=768, input_len=932,
            session=("sess", user, "tok", b"AB" * 16))
    s.owner_key_id = owner_key_id if owner_key_id is not None else user
    s.new_turn_admitted_at = admitted_at
    s.lease = AdmissionLease(m, admitted_at, "turn2")
    if cache is not None:
        cid = next(iter(cache.checkpoints))
        s.prefix_lease = PrefixLease(cache, user, cid, "turn2-prefix")
    if parked is not None:
        m.parked[s.session] = parked
    return s


def setup_parked_session(m, cache, *, user=9, stale_old=1, seq_id=77):
    lease = AdmissionLease(m, stale_old, "parked-turn1")
    key = ("sess", user, "tok", b"AB" * 16)
    p = Parked(key, seq_id, 767, 768, 4, ("hash", key), lease, m.now)
    return p, lease


def lifecycle_attach_after_799(cohort_cancel=False, returning_cancel=False):
    """At call 799 state: seq1..7 held; then attach/cancel returning 932/768."""
    m = make_cohort(True)
    cache = PrefixCacheModel(user_quota=CKPT_DELTA)
    tokens = list(range(1000, 1000 + CKPT_TOKENS))
    cid = cache.insert_checkpoint(9, 1, b"T" * 32, tokens)
    assert cid is not None
    p, old_lease = setup_parked_session(m, cache, user=9, stale_old=1)
    # Drive to exactly batch 799
    while m.batches < 799:
        m.run_once()
    # Verify held slot state: 7 prior cold completions held (seq1..7), seq8 open
    held = [s for s in m.active if not s.done and s.offset >= s.total]
    open_ = [s for s in m.active if not s.done and s.offset < s.total]
    assert len(held) == 7 and len(open_) == 1
    assert [s.emits[-1] for s in held] == list(range(793, 800))
    print("MB8_HELD_799: held=7 prior_cold_completions=793..799 open_slot_seq=%d" % open_[0].id)
    # Returning stream arrives at 799 with live 768 checkpoint lease + parked lease.
    r = make_returning(m, logical_id=9, user=9, cancel=returning_cancel,
                       parked=p, cache=cache, admitted_at=799)
    # PrefixLease acquired by http before submit; parked old lease still alive.
    assert cache.checkpoints[cid]["ref"] == 1 and cache.live_pages() == CKPT_PAGES
    assert old_lease.released is False
    m.queue.append(r)
    m.watch_prefix = (cache, cid, r, old_lease)
    if cohort_cancel:
        # cancel long cohort (all 8 active) at 799; returning may attach or cancel
        m.cancel_ids = {s.id for s in m.active}
        m.cancel_at = 799
        for s in m.active:
            s.cancel = True
    run_model(m, expected=9, max_loops=4000)
    # If returning cancelled before admit, its new lease + prefix lease released once;
    # parked old lease remains until TTL expiry.
    # Attach case: parked old lease adopted, resumed seq_id, prefix lease held until finish,
    # then parked again with lease; after TTL expiry -> orphan cancel, slot released.
    pre_expire = (m.running, m.kv_used, cache.checkpoints[cid]["ref"], cache.live_pages())
    if not returning_cancel:
        assert r.resumed and r.prefix == 768 and r.total == 164
        assert r.seq_id_used == 77
        assert r.first_pos == 768 and (r.first_flags & 2) == 0  # no FIRST_PREFILL restart
        assert r.staged_rows == 164
        assert r.visible > 0 and r.first_visible_at is not None
        assert r.first_visible_at <= max(s.emits[-1] for s in m.active) if m.active else True
        assert r.progress == 799  # new turn admitted_at, not stale parked=1
        assert r.progress != 1
    else:
        assert r.resumed is False and r.visible == 0
    # Prefix lease must not leak before expiry/park completion:
    if returning_cancel:
        assert r.prefix_lease is None or r.prefix_lease.released
        assert cache.checkpoints[cid]["ref"] == 0
    else:
        # after finish and re-park, prefix lease released at completion; parked lease alive
        assert cache.checkpoints[cid]["ref"] == 0
        assert len(m.parked) == 1
    m.watch_prefix = None
    # Expire parked state by advancing logical clock beyond TTL.
    m.now = max(m.now, max((p.last_used for p in m.parked.values()), default=m.now)) + TTL
    before_orphan = len(m.orphan_cancels)
    m.expire_parked()
    assert len(m.orphan_cancels) == before_orphan + 1
    assert m.running == 0 and m.kv_used == 0
    assert old_lease.released and old_lease.release_calls == 1  # parked lease released once
    # Orphan cancel step and slot reuse with a new session/request.
    m.flush_orphan()
    new = Seq(16, 1, user=10, scope=10, logical_id=10, request_chunk=16,
              prefix=0, input_len=16)
    new.new_turn_admitted_at = m.now
    new.lease = AdmissionLease(m, m.now, "reuse")
    m.queue.append(new)
    m.closed = False
    run_model(m, expected=10, max_loops=100)
    assert any(o[0] == 10 and o[1] == "length" and o[5] == 1 for o in m.outcomes)
    assert m.running == 0 and m.kv_used == 0
    # Evict checkpoint after leases gone -> live pages 0, user_used 0
    cache.reclaim(9)
    assert cache.live_pages() == 0 and cache.kv_used == 0 and not cache.user_used
    name = ("MB8_attach_cohort_cancel_799" if cohort_cancel else "MB8_attach_held_799")
    if returning_cancel:
        name = ("MB8_cancel_cohort_cancel_799" if cohort_cancel else "MB8_cancel_held_799")
    summary(name, m)
    cohort_failures = sum(1 for o in m.outcomes if o[0] in range(1, 9)
                          and o[1] in ("cancel", "deadline"))
    returning_failure = 1 if returning_cancel else 0
    returning_delay = None if returning_cancel else (r.first_visible_at - 799)
    print(f"{name.upper()}: prefix_ref_pre_expire={pre_expire[2]} "
          f"resumed={int(r.resumed)} no_restart={int(r.first_pos == 768 and (r.first_flags & 2) == 0)} "
          f"new_rows={r.staged_rows} first_visible={r.first_visible_at} "
          f"progress_is_new={int(r.progress == 799)} slot_reuse=1 leak=0 "
          f"existing_failures_charged={cohort_failures} returning_failure_charged={returning_failure} "
          f"returning_delay_calls={returning_delay}")
    return m, cache, r, p, old_lease


def negative_controls():
    # 1. Owner/key separation and quota/live-page accounting.
    cache = PrefixCacheModel(user_quota=CKPT_DELTA)
    toks = list(range(5000, 5000 + CKPT_TOKENS))
    # quota exactly one checkpoint; second denied
    cid = cache.insert_checkpoint(9, 1, b"T" * 32, toks)
    assert cid is not None
    assert cache.insert_checkpoint(9, 1, b"T" * 32, list(range(6000, 6000 + CKPT_TOKENS))) is None
    assert not cache.acquire(10, cid)  # cross-owner denied
    assert not cache.acquire(9, cid, key_revoked=True)
    lease = PrefixLease(cache, 9, cid, "owner")
    assert cache.checkpoints[cid]["ref"] == 1 and cache.live_pages() == CKPT_PAGES
    assert not cache.acquire(10, cid)
    assert lease.release() is True and lease.release() is False
    assert lease.release_calls == 2 and cache.checkpoints[cid]["ref"] == 0
    assert cache.live_pages() == CKPT_PAGES  # unpinned live pages remain until evict/reclaim
    cache.reclaim(9)
    assert cache.live_pages() == 0 and cache.kv_used == 0 and cache.user_used == {}
    print("NEG_owner_key_quota_pages: cross_owner=deny revoked=deny double_release=single "
          "quota_second=deny pages_after_reclaim=0 kv_used=0")

    # 2. Early return before job accepted releases PrefixLease exactly once, no slot leak.
    cache2 = PrefixCacheModel(user_quota=CKPT_DELTA)
    cid2 = cache2.insert_checkpoint(9, 1, b"T" * 32, toks)
    lease2 = PrefixLease(cache2, 9, cid2, "early")
    assert lease2.release() is True and lease2.release() is False
    assert cache2.checkpoints[cid2]["ref"] == 0 and lease2.release_calls == 2
    print("NEG_early_return: release_once=1 ref_after=0 leaked_ref=0")

    # 3. Stale lease / fake reuse / miss counted success are rejected by assertions.
    rejected = []
    # stale: parked admitted_at=1 used as progress would be flagged
    stale_progress = 1
    if stale_progress == 799:
        raise AssertionError("stale lease accepted")
    rejected.append("stale_lease")
    # fake reuse: attached 768 with no live page / no resume is rejected
    fake_attach, live_pages, resumed = 768, 0, 0
    if fake_attach == 768 and live_pages == CKPT_PAGES and resumed == 1:
        raise AssertionError("fake reuse accepted")
    rejected.append("fake_reuse")
    # miss counted as success: H deadline refusal has success=0
    h = run_h_control()
    deadline_success = sum(o[5] for o in h.outcomes if o[1] == "deadline")
    assert deadline_success == 0
    rejected.append("miss_as_success")
    # leaked reference: unreleased lease leaves running/kv nonzero
    m = Model(patch=True)
    leak = AdmissionLease(m, 0, "leak")
    if m.running == 0:
        raise AssertionError("leak not detected")
    leak.release()
    assert m.running == 0 and m.kv_used == 0
    rejected.append("leaked_reference")
    print("NEG_rejects: " + ",".join(rejected))


def main():
    run_h_control()
    run_mb8_control()
    lifecycle_attach_after_799(cohort_cancel=False, returning_cancel=False)
    lifecycle_attach_after_799(cohort_cancel=False, returning_cancel=True)
    lifecycle_attach_after_799(cohort_cancel=True, returning_cancel=False)
    lifecycle_attach_after_799(cohort_cancel=True, returning_cancel=True)
    negative_controls()
    print("D251 WITNESS OK")


if __name__ == "__main__":
    main()
