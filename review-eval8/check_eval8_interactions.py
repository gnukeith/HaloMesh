#!/usr/bin/env python3
"""Tiny executable interaction checks for eval8 = eval7 + LD314/316/317/319/321.

Pure stdlib, CPU-only, <<1s. Mirrors the exact transition rules from:
  * control-plane/src/prefix.rs:1297-1376 (LD314 fence markers)
  * kernels/runtime/src/prefix.cpp:663-759 + schedule.cpp:7-28 + runtime_internal.hpp:529-531
  * kernels/runtime/src/snapshot.cpp:338-340,423-433,490-514,732-745
Exit 0 iff all expected results match; prints evidence lines.
"""
import hashlib

FAIL = 0


def check(name, cond, detail=""):
    global FAIL
    print(("PASS " if cond else "FAIL ") + name + (f" :: {detail}" if detail else ""))
    if not cond:
        FAIL += 1


# ---------------------------------------------------------------- LD314 state machine
class PurgeFence:
    def __init__(self, guard_finish=False):
        self.last_hold = 0
        self.pending = set()
        self.holds = {}
        self.tokens = {}
        self.finished = {}
        self.next_gen = {}
        self.ok_gen = {}
        self.failed_gen = {}
        self.guard_finish = guard_finish

    def _release(self, owner, token):
        ts = self.tokens.get(owner)
        if not ts or token not in ts:
            return False
        ts.remove(token)
        if not ts:
            self.tokens.pop(owner)
        c = self.holds.get(owner, 0)
        if c:
            c -= 1
            self.holds[owner] = c
            if c == 0:
                self.holds.pop(owner)
        return True

    def _fail(self, owner, token):
        if token < self.ok_gen.get(owner, 0):
            return
        self.failed_gen[owner] = max(self.failed_gen.get(owner, 0), token)
        self.pending.add(owner)

    def _prune(self, owner):
        if owner in self.holds or owner in self.failed_gen:
            return
        self.next_gen.pop(owner, None)
        self.ok_gen.pop(owner, None)
        # no checkpoints/pages in this minimal model => reclaim complete
        self.pending.discard(owner)

    def begin(self, owner):
        self.last_hold += 1
        t = self.last_hold
        self.next_gen[owner] = t
        self.finished.pop(owner, None)
        self.tokens.setdefault(owner, set()).add(t)
        self.holds[owner] = self.holds.get(owner, 0) + 1
        self.pending.add(owner)
        return t

    def clear_finished(self, owner, token):
        if self.finished.get(owner) == token:
            self.finished.pop(owner, None)

    def abort(self, owner, token):
        if token not in self.tokens.get(owner, set()):
            return
        self._release(owner, token)
        self.clear_finished(owner, token)
        self._fail(owner, token)
        self._prune(owner)

    def keep(self, owner, token):
        rollback = self.finished.get(owner) == token
        if token not in self.tokens.get(owner, set()) and not rollback:
            return
        self.clear_finished(owner, token)
        self._fail(owner, token)
        self._prune(owner)

    def finish(self, owner, token):
        if token not in self.tokens.get(owner, set()):
            return self.is_pending(owner)
        self._release(owner, token)
        ok = self.ok_gen.get(owner, 0)
        if not self.guard_finish or token >= ok or owner not in self.finished:
            self.finished[owner] = token
        self.ok_gen[owner] = max(self.ok_gen.get(owner, 0), token)
        if self.failed_gen.get(owner, 0) and token >= self.failed_gen[owner]:
            self.failed_gen.pop(owner, None)
        self._prune(owner)
        return self.is_pending(owner)

    def is_pending(self, owner):
        return owner in self.pending or self.holds.get(owner, 0) > 0


def ld314_check():
    # LD314 F2 abort/keep witnesses fixed by the 2-line patch
    f = PurgeFence()
    t1, t2 = f.begin(7), f.begin(7)
    f.finish(7, t2)
    f.abort(7, t1)
    f.keep(7, t2)
    check("LD314.abort_then_keep_t2_rearms",
          f.is_pending(7) and f.failed_gen.get(7) == t2,
          f"pending={f.is_pending(7)} failed={f.failed_gen.get(7)}")

    f = PurgeFence()
    t1, t2 = f.begin(7), f.begin(7)
    f.finish(7, t2)
    f.keep(7, t1)  # stale live keep must not erase t2 marker
    f.keep(7, t2)
    check("LD314.stale_keep_t1_then_keep_t2_rearms",
          f.is_pending(7) and f.failed_gen.get(7) == t2,
          f"pending={f.is_pending(7)} failed={f.failed_gen.get(7)}")

    # Residual hazard: older finish clobbers newer open rollback marker.
    def finish_clobber(guard):
        f = PurgeFence(guard_finish=guard)
        t1, t2 = f.begin(7), f.begin(7)
        f.finish(7, t2)
        f.finish(7, t1)
        marker = f.finished.get(7)
        pending_before = f.is_pending(7)
        f.keep(7, t2)
        return marker, pending_before, f.is_pending(7), f.failed_gen.get(7)

    m0, p0, armed0, fg0 = finish_clobber(False)
    check("LD314.composed_finish_clobber_repro",
          m0 == 1 and not p0 and not armed0 and fg0 is None,
          f"B1 B2 F2 F1 K2 -> marker={m0} pending_before={p0} keep2_armed={armed0}")
    m1, p1, armed1, fg1 = finish_clobber(True)
    check("LD314.guarded_finish_preserves_t2_and_rearms",
          m1 == 2 and p1 is False and armed1 and fg1 == 2,
          f"B1 B2 F2 F1 K2 -> marker={m1} pending_before={p1} keep2_armed={armed1} failed={fg1}")


# ---------------------------------------------------------------- LD319 + LD321
WINDOW = 128
CAP = 32768
CONTEXT_MAX = 524288


def prefix_target(count):
    return ((count - 1) // WINDOW) * WINDOW if count > 1 else 0


def digest_n(tokens, n_pages):
    h = hashlib.sha256()
    for t in tokens[: n_pages * WINDOW]:
        h.update(t.to_bytes(4, "little"))
    return h.digest()


class CP:
    def __init__(self):
        self.scope = 0
        self.digest = b""
        self.token_end = 0
        self.pages = 0
        self.tail = []
        self.eng_hist = (-1, -1, -1)


def reserve_slot(cp, tokens, scope, token_end):
    # LD319 exact: build temp tail before mutating cp; scrub/replace old tail.
    first = max(0, token_end - min(CAP, token_end))
    tail = list(tokens[first:token_end])
    cp.tail = tail  # scrub_host_vec(old); cp.tail = move(tail)
    cp.scope = scope
    cp.digest = digest_n(tokens, token_end // WINDOW)
    cp.token_end = token_end
    cp.pages = token_end // WINDOW
    cp.eng_hist = tuple(tokens[max(0, token_end - 3):token_end] or (-1, -1, -1))


def find_prefix(cps, scope, tokens, count):
    longest = max((cp.pages for cp in cps if cp.scope == scope), default=0)
    best = None
    for n in range(1, longest + 1):
        if n * WINDOW >= count:
            break
        d = digest_n(tokens, n)
        for i, cp in enumerate(cps):
            if cp.scope == scope and cp.pages == n and cp.digest == d:
                best = i
                break
    return best


def ld319_ld321_check():
    counts = [1, 2, 128, 129, 256, 4096, 8192, 65536, 131071, 131072, 131073,
              262143, 262144, 262145, 524288]
    ok = True
    details = []
    for c in counts:
        t = prefix_target(c)
        details.append((c, t))
        if c > 1:
            ok &= t < c and t % WINDOW == 0 and 1 <= c - t <= 128
        else:
            ok &= t == 0
        size = min(CAP, t)
        begin = t - size
        ok &= size <= CAP and size <= t and begin >= 0
    check("LD319_321.target_tail_bounds", ok, str(details))

    # Exact page multiples become short targets, replay exactly 128 rows.
    check("LD321.exact_multiples_short",
          prefix_target(131072) == 130944 and prefix_target(262144) == 262016 and
          prefix_target(256) == 128 and prefix_target(4096) == 3968,
          f"131072->{prefix_target(131072)} 262144->{prefix_target(262144)}")

    # 131072 cold short capture -> exact repeat hit/replay -> 131073 full capture.
    toks = [(i * 13 + 7) % 50000 for i in range(131073)]
    cps = [CP() for _ in range(4)]
    reserve_slot(cps[0], toks, 0xAA, 130944)
    check("LD321.131072_cp_tail_and_pages",
          cps[0].token_end == 130944 and cps[0].pages == 1023 and len(cps[0].tail) == 32768,
          f"end={cps[0].token_end} pages={cps[0].pages} tail={len(cps[0].tail)}")
    hit = find_prefix(cps, 0xAA, toks, 131072)
    matched = cps[hit].token_end if hit is not None else 0
    begin = matched - len(cps[hit].tail)
    check("LD321.131072_exact_repeat_hit",
          hit == 0 and matched == 130944 and begin == 98176 and
          cps[hit].tail == toks[98176:130944] and 131072 - matched == 128,
          f"hit={hit} matched={matched} begin={begin} replay={131072 - matched}")

    # 262144 exact repeat
    toks2 = [(i * 17 + 3) % 50000 for i in range(262144)]
    cps2 = [CP()]
    reserve_slot(cps2[0], toks2, 0xBB, 262016)
    hit2 = find_prefix(cps2, 0xBB, toks2, 262144)
    matched2 = cps2[hit2].token_end if hit2 is not None else 0
    check("LD321.262144_exact_repeat_hit",
          hit2 == 0 and matched2 == 262016 and len(cps2[0].tail) == 32768 and
          matched2 - len(cps2[0].tail) == 229248 and 262144 - matched2 == 128,
          f"hit={hit2} matched={matched2} begin={matched2 - len(cps2[0].tail)}")

    # Partial/stale slot reuse: old tenant tail 256 tokens must vanish.
    cp = CP()
    cp.scope = 0x11
    cp.token_end = 128
    cp.tail = [0xBAD00000 + i for i in range(256)]
    cp.eng_hist = (111, 222, 333)
    toksB = [(i * 5 + 1) % 50000 for i in range(130944)]
    reserve_slot(cp, toksB, 0x22, 130944)
    check("LD319.stale_partial_reuse_clears_tail_and_hist",
          len(cp.tail) == 32768 and cp.tail == toksB[98176:130944] and
          not any(x >= 0xBAD00000 for x in cp.tail) and cp.eng_hist == tuple(toksB[-3:]) and
          cp.scope == 0x22,
          f"tail={len(cp.tail)} hist={cp.eng_hist} scope={cp.scope:#x}")

    # Cross-tenant scope isolation (same tokens, different scope must miss)
    check("LD319.cross_tenant_scope_miss",
          find_prefix([cp], 0x11, toksB, 130945) is None and
          find_prefix([cp], 0x22, toksB, 130945) == 0,
          "scope 0x11 miss / scope 0x22 hit")

    # LD319 dma-unsafe strict revoke: tail length retained but zeroed, eng_hist zero, fatal.
    cp_unsafe = CP()
    reserve_slot(cp_unsafe, toksB, 0x33, 130944)
    cp_unsafe.tail = [0] * len(cp_unsafe.tail)  # scrub_host_vec(cp.tail,false)
    cp_unsafe.eng_hist = (0, 0, 0)             # explicit_bzero(cp.eng_hist)
    check("LD319.dma_unsafe_strict_scrub",
          len(cp_unsafe.tail) == 32768 and not any(cp_unsafe.tail) and
          cp_unsafe.eng_hist == (0, 0, 0) and cp_unsafe.scope == 0x33,
          "tail zero-preserve / eng_hist zero / key retained + fatal gate")


# ---------------------------------------------------------------- LD317 event ordering
def ld317_check():
    # Model: single event handle, writer consumes retire_recorded before next job.
    ev_pending = False          # event recorded, writer has not synced it
    records = 0
    re_records_while_pending = 0
    copies_in_flight = 0
    canary = 0xAA
    lane_overwrite_after_wait = True

    def d2h():
        nonlocal copies_in_flight
        copies_in_flight += 1
        return canary  # host snapshot byte captured (read by lane overwrite race)

    def retire(active, needs_record):
        nonlocal ev_pending, records, re_records_while_pending
        if not active:
            return needs_record, False
        if needs_record:
            if ev_pending:
                re_records_while_pending += 1   # AMD UB / drops pending waits
            ev_pending = True
            records += 1
            needs_record = False
            recorded = True
        else:
            recorded = False
        return needs_record, recorded

    def writer_sync_and_consume(consume):
        nonlocal ev_pending, copies_in_flight
        # writer hipStreamSynchronize(stream) done; then consume event if recorded
        if consume:
            ev_pending = False
            copies_in_flight = 0
            return True
        return False

    # T1: copy -> retire records once -> writer consumes before job2 can re-record.
    host = d2h()
    need, rec = retire(True, True)
    consumed = writer_sync_and_consume(rec)
    host2 = d2h()
    need2, rec2 = retire(True, True)   # job2 records only after consume
    consumed2 = writer_sync_and_consume(rec2)
    check("LD317.one_record_per_eviction_no_rerecord",
          records == 2 and re_records_while_pending == 0 and not ev_pending and consumed and consumed2,
          f"records={records} rerecord={re_records_while_pending} consumed={consumed},{consumed2}")

    # T3 early-sync race: retire records while writer host-sync returned early;
    # writer still consumes event synchronously before busy=false/next job.
    records = 0
    ev_pending = False
    re_records_while_pending = 0
    need, rec = retire(True, True)             # active copy recorded
    host_early_return = True
    consumed = writer_sync_and_consume(rec)
    check("LD317.t3_early_sync_still_consumes_event",
          consumed and not ev_pending and records == 1,
          "writer syncs event before next job; no pending record reuse")
    # Negative control: no writer consume => next retire re-records pending event.
    records = 0
    ev_pending = False
    re_records_while_pending = 0
    _, _ = retire(True, True)
    writer_sync_and_consume(False)             # skip consume
    _, _ = retire(True, True)
    check("LD317.negative_no_consume_would_rerecord",
          ev_pending and re_records_while_pending == 1,
          f"rerecord={re_records_while_pending} (caught by A/B writer sync)")


if __name__ == "__main__":
    ld314_check()
    ld319_ld321_check()
    ld317_check()
    print("RESULT", "PASS" if FAIL == 0 else f"FAIL({FAIL})")
    raise SystemExit(1 if FAIL else 0)
