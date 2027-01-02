#!/usr/bin/env python3
"""
B04 - executable invariant model for per-rank page reservation (PPR).

Scope: L2 simulation only. No hardware, no network, no engine edits, no weights.
Every constant below is transcribed from the read-only reference snapshot
/tmp/hm-delivery-study.CoKUaGGX/review/reference-wave8 (v3d control plane + v7b kernels).

What this model is for
----------------------
The reference allocates KV pages lazily (forward.cpp:535-548 -> prefix.cpp:683-691) and
only reacts to exhaustion by evicting an unpinned prefix checkpoint, then failing the
step with HM_ENGINE_E_CAPACITY. The Rust side reserves only ACTIVE_SEQ_STATE_BYTES
(scheduler.rs:1346) per admitted sequence, so nothing can refuse an admission before a
step starts. This model asks one question:

    can every admitted sequence still reach its declared target, at every reachable
    state, using only free pages - no cache eviction, no mid-step failure?

It answers it with a policy-independent invariant checker, an independent randomized
forward simulation used as an oracle, an exhaustive-ish small-state explorer, targeted
adversarial scenarios at the real 8x(409600+8192) / 16x / 32x sizes, and negative
controls that the checker must flag.

Design under test (PPR), in one paragraph
----------------------------------------
Each rank keeps, per live sequence, a *reservation*: a count of pages the sequence may
still allocate, derived from data already on the wire (total_prompt_tokens + sp.max_tokens,
prefix.target/id) - no ABI change. bound = ceil((min(target,CTX_MAX)+SPEC_ROWS_MAX)/128);
need = bound - max(materialized, credited_shared_prefix). A sequence is admitted only if
need <= slack on every rank (two-phase: dry-run, unanimous inline vote, then commit).
Cache fills may only take slack, never reserved pages. A reservation that credits a
shared prefix pins that checkpoint for the reservation's lifetime. Releases are keyed by
(seq_id, epoch) and applied at most once; a plan older than the rank's epoch is refused.
Reservations are counters, never page sets, so the free-list order that the DFly BF16
side cache depends on is untouched.
"""
from __future__ import annotations

import argparse
import json
import os
import random
import sys
from typing import Dict, List, Optional, Tuple

# --------------------------------------------------------------------------
# Reference constants (kernels/include/halomesh_kernels.h, halomesh_engine.h)
# --------------------------------------------------------------------------
PAGE_TOKENS = 128            # HM_PAGE_TOKENS == kWindow
PAGE_BYTES = 113_920         # HM_KV_PAGE_BYTES
POOL_CAP = 37_701            # HM_KV_PAGE_SLOTS == floor(4 GiB / 113920)
CTX_MAX = 1_048_576          # HM_CONTEXT_MAX
STRIDE = CTX_MAX // PAGE_TOKENS          # kPageTableStride == 8192
SPEC_ROWS_MAX = 513          # kSpecMaxRows (per-slot rows cap, valid_spec_batch)
SPEC_JOURNAL_PAGES = 5       # 1 + (kSpecMaxDrafts + kWindow - 1) / kWindow
PREFIX_SLOTS = 128           # kPrefixSlots
SIDE_CAP_DEFAULT = 2048      # dfly_kv_page_cap (BF16 side-cache page class boundary)
PREFILL_RING_TOKENS = 8192   # HM_STEP_PREFILL_RING_TOKENS
ACTIVE_SEQ_STATE_BYTES = 2_727_936   # ring 2,703,360 + compressor 24,576

PROMPT_TOKENS = 409_600      # the 8x409600+8192 workload
GEN_TOKENS = 8_192
WORLD = 3                    # HM_RDMA_WORLD_SIZE / HM_ENGINE_WORLD_SIZE


def viol_codes(rank) -> List[str]:
    """Run a full invariant check and return every violation code seen so far.

    This deliberately includes event-time notes (mid-step capacity failure, growth
    outside a reservation, double release, stale plan) and not just state checks.
    """
    rank.check(full=True)
    return sorted({code for code, _ in rank.violations})


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def bound_pages(target_tokens: int, spec_rows_max: int = SPEC_ROWS_MAX) -> int:
    """Worst-case logical pages a sequence may touch.

    A single step starts at pos <= target-1 and may carry up to SPEC_ROWS_MAX rows, so
    the highest position touched is < target + SPEC_ROWS_MAX. Pages are 128 tokens.
    """
    return ceil_div(min(target_tokens, CTX_MAX) + spec_rows_max, PAGE_TOKENS)


# --------------------------------------------------------------------------
# State
# --------------------------------------------------------------------------
class Seq:
    __slots__ = ("sid", "prompt", "max_tokens", "target", "prefix_id", "prefix_tokens",
                 "pages", "processed", "live", "peak_pages", "spec_rollbacks",
                 "attached", "reservation_epoch")

    def __init__(self, sid, prompt, max_tokens, prefix_id=None, prefix_tokens=0):
        self.sid = sid
        self.prompt = prompt
        self.max_tokens = max_tokens
        # sp.max_tokens == 0 means unbounded in the reference (spec.cpp:207,
        # forward.cpp:2324): the worst case is the whole context window.
        self.target = min(CTX_MAX, prompt + (max_tokens if max_tokens else CTX_MAX))
        self.prefix_id = prefix_id
        self.prefix_tokens = prefix_tokens
        self.pages: Dict[int, int] = {}      # logical -> physical
        self.processed = 0
        self.live = True
        self.peak_pages = 0
        self.spec_rollbacks = 0
        self.attached = False
        self.reservation_epoch = 0

    def logical_span(self, rows: int) -> Tuple[int, int]:
        lo = self.processed // PAGE_TOKENS
        hi = (self.processed + rows - 1) // PAGE_TOKENS
        return lo, hi


class Checkpoint:
    __slots__ = ("cid", "scope", "pages", "token_end", "pins", "used", "retired",
                 "generation")

    def __init__(self, cid, scope, pages, token_end, used, generation):
        self.cid = cid
        self.scope = scope
        self.pages = list(pages)
        self.token_end = token_end
        self.pins: set = set()
        self.used = used
        self.retired = False
        self.generation = generation


class Reservation:
    __slots__ = ("sid", "epoch", "bound", "credited", "cp_id", "released", "granted_at")

    def __init__(self, sid, epoch, bound, credited, cp_id):
        self.sid = sid
        self.epoch = epoch
        self.bound = bound
        self.credited = credited
        self.cp_id = cp_id
        self.released = False
        self.granted_at = 0


class Violation(Exception):
    pass


# --------------------------------------------------------------------------
# Rank: one physical page pool
# --------------------------------------------------------------------------
class Rank:
    """One rank's KV page pool, faithful to the reference allocator's shape.

    free is a LIFO stack initialised as init_pages() does (free[i] = count-1-i, popped
    from the back), so low page indices are consumed first - the pages covered by the
    DFly BF16 side cache. Reservations are counts and never reorder this stack.
    """

    def __init__(self, pool=POOL_CAP, side_cap=SIDE_CAP_DEFAULT, policy=None,
                 static_n=None, spec_rows_max=SPEC_ROWS_MAX, rank_id=0,
                 retire_can_fail=False, host_ram_oracle=None):
        self.P = pool
        self.side_cap = min(side_cap, pool)
        self.policy = policy or {}
        self.static_n = static_n
        self.spec_rows_max = spec_rows_max   # bound parameter only
        # The engine's real per-slot row cap. It must never exceed what the bound
        # assumes, or a speculative step could grow past the reservation. The
        # reserve_nospec control deliberately breaks that by claiming zero overhang.
        self.spec_row_cap = min(SPEC_ROWS_MAX, spec_rows_max) if spec_rows_max > 0 \
            else SPEC_ROWS_MAX
        self.rank_id = rank_id
        self.retire_can_fail = retire_can_fail
        self.host_ram_oracle = host_ram_oracle
        self.free: List[int] = [pool - 1 - i for i in range(pool)]
        self.rc: List[int] = [0] * pool
        self.seqs: Dict[int, Seq] = {}
        self.cps: Dict[int, Checkpoint] = {}
        self.res: Dict[int, Reservation] = {}
        self.epoch = 0
        self.clock = 0
        self.reclaim_attempts = 0
        self.released_keys: set = set()
        self.fabric_fatal = False
        self.revoked_scopes: set = set()
        self.violations: List[Tuple[str, str]] = []
        self.infos: List[Tuple[str, str]] = []
        self.ev = {
            "admitted": 0, "admission_refused": 0, "steps": 0, "step_refused_precheck": 0,
            "midstep_failures": 0, "pages_acquired": 0, "pages_released": 0,
            "rollback_pages_released": 0, "spec_steps": 0, "captures": 0,
            "cp_evictions": 0, "cp_evicted_pages": 0, "retire_failures": 0,
            "host_ram_gate_calls": 0,
            "snapshot_loads": 0, "snapshot_load_refused": 0, "purges": 0,
            "revokes": 0, "revoke_refused": 0, "releases": 0, "dup_release_ignored": 0,
            "stale_plans_refused": 0, "stale_plans_applied": 0, "shrinks": 0,
            "purge_forced_refusal": 0, "growth_outside_reservation": 0,
            "admit_unbounded": 0, "capture_refused_cache_share": 0,
            "capture_refused_revoked_scope": 0, "drains": 0,
            "cache_evictions_for_share": 0,
            "attach_refused_unaligned": 0, "attach_refused_missing": 0,
        }

    # ---------------- bookkeeping ----------------
    def note(self, code: str, detail: str = ""):
        if len(self.violations) < 400:
            self.violations.append((code, detail[:200]))

    def note_info(self, code: str, detail: str = ""):
        """Fail-closed refusals are correct behaviour, not violations."""
        if len(self.infos) < 400:
            self.infos.append((code, detail[:200]))

    def free_count(self) -> int:
        return len(self.free)

    def static_cap(self) -> Optional[int]:
        if not self.static_n:
            return None
        return self.P // self.static_n

    def declared_need(self, seq: Seq) -> int:
        """Need computed from declared targets and *actual* pin state - policy independent."""
        bound = bound_pages(seq.target, self.spec_rows_max)
        mat = len(seq.pages)
        cred = 0
        if seq.prefix_id is not None:
            cp = self.cps.get(seq.prefix_id)
            if cp is not None and not cp.retired and seq.sid in cp.pins:
                cred = len(cp.pages)
        return max(0, bound - max(mat, cred))

    def total_need(self) -> int:
        return sum(self.declared_need(s) for s in self.seqs.values() if s.live)

    def slack(self) -> int:
        return self.free_count() - self.total_need()

    def cache_share(self) -> Optional[int]:
        """Pages the cache may hold when a static division charges the cache."""
        if not (self.policy.get("static") and self.policy.get("static_charges_cache")):
            return None
        cap = self.static_cap()
        if cap is None:
            return None
        return max(0, self.P - self.static_n * cap)

    def cache_only_pages(self) -> int:
        """Pool pages held by checkpoints and by no live sequence."""
        seq_pages = set()
        for seq in self.seqs.values():
            if seq.live:
                seq_pages.update(seq.pages.values())
        held = set()
        for cp in self.cps.values():
            if not cp.retired:
                held.update(cp.pages)
        return len(held - seq_pages)

    def enforce_cache_share(self):
        share = self.cache_share()
        if share is None:
            return
        while self.cache_only_pages() > share:
            if not self._reclaim():
                break
            self.ev["cache_evictions_for_share"] += 1

    # ---------------- allocator primitives ----------------
    def _pop_free(self) -> Optional[int]:
        if self.free:
            return self.free.pop()
        return None

    def _reclaim(self, for_write: bool = False) -> bool:
        """reference reclaim(): evict the oldest unpinned checkpoint.

        Returns True if a page became available. Mirrors prefix.cpp:663-691: a pinned
        checkpoint is skipped, and a failed snapshot_retire sets fabric_fatal.
        """
        self.reclaim_attempts += 1
        victim = None
        for cp in self.cps.values():
            if cp.retired or cp.pins:
                continue
            if victim is None or cp.used < victim.used:
                victim = cp
        if victim is None:
            return False
        if self.retire_can_fail and self.reclaim_attempts % 2 == 1:
            # snapshot_retire() uses try_lock_for(100ms) and returns false when the
            # writer holds the core mutex; reclaim then sets fabric_fatal.
            self.ev["retire_failures"] += 1
            self.fabric_fatal = True
            return False
        self._discard(victim)
        return True

    def _discard(self, cp: Checkpoint):
        self.ev["cp_evicted_pages"] += len(cp.pages)
        for page in cp.pages:
            self.rc[page] -= 1
            if self.rc[page] < 0:
                self.note("refcount_underflow", f"cp {cp.cid} page {page}")
            if self.rc[page] == 0:
                self.free.append(page)
                self.ev["pages_released"] += 1
        cp.retired = True
        cp.pages = []
        cp.pins = set()
        self.cps.pop(cp.cid, None)
        self.ev["cp_evictions"] += 1

    def acquire(self, allow_reclaim: bool = True) -> Optional[int]:
        page = self._pop_free()
        if page is not None:
            self.rc[page] = 1
            self.ev["pages_acquired"] += 1
            return page
        if allow_reclaim and self._reclaim():
            page = self._pop_free()
            if page is not None:
                self.rc[page] = 1
                self.ev["pages_acquired"] += 1
                return page
        return None

    def release_page(self, page: int):
        if page >= self.P or self.rc[page] <= 0:
            self.note("invalid_page_release", f"page {page} rc {self.rc[page] if page < self.P else 'oob'}")
            return
        self.rc[page] -= 1
        if self.rc[page] == 0:
            self.free.append(page)
        self.ev["pages_released"] += 1

    # ---------------- policy gates ----------------
    def _reserve_enabled(self) -> bool:
        return bool(self.policy.get("reserve"))

    def _cache_may_take(self, n: int, need_class: Optional[str]) -> Tuple[bool, str]:
        """May a cache fill take n pages right now?"""
        if self._reserve_enabled() and self.policy.get("cache_respects_slack", True):
            if n > self.slack():
                return False, "cache fill would eat reserved pages"
        if self.policy.get("static") and self.policy.get("static_charges_cache", False):
            share = self.cache_share()
            if share is None or self.cache_only_pages() + n > share:
                return False, "cache fill exceeds static cache share"
        if need_class == "exact":
            exact_free = sum(1 for p in self.free if p < self.side_cap)
            if exact_free < n:
                return False, f"class fragmentation: {exact_free} exact pages free, need {n}"
        return True, ""

    def _precheck_step(self, seq: Seq, missing: int) -> Tuple[bool, str]:
        """The gate the reference does not have: refuse before any GPU work."""
        if self.fabric_fatal:
            return False, "fabric_fatal"
        if self._reserve_enabled():
            need = self.declared_need(seq)
            if missing > need:
                self.ev["growth_outside_reservation"] += 1
                self.note("growth_outside_reservation",
                          f"seq {seq.sid} needs {missing} pages, reservation covers {need}")
                return False, "growth outside reservation"
            # A3 is invariant under a covered acquisition: both the sequence's need
            # and the free count fall by exactly the pages it takes. So the only
            # gates are "stay inside your own reservation" and "the pool can
            # physically supply this step". Comparing against slack() here would
            # double-count this sequence's own reservation and refuse safe steps.
            if missing > self.free_count():
                return False, "pool cannot supply this step"
            return True, ""
        if self.policy.get("static"):
            cap = self.static_cap()
            if cap is not None and len(seq.pages) + missing > cap:
                return False, f"static cap {cap}"
        return True, ""

    # ---------------- transitions ----------------
    def admit(self, sid, prompt, max_tokens, prefix_id=None, prefix_tokens=0,
              epoch=None, attach_now=True) -> bool:
        """Admission. Returns True if the sequence is admitted (reservation recorded)."""
        if prompt <= 0:
            # total_prompt_tokens == 0 means "unknown" on the wire; no finite target
            # exists, so a reservation cannot be formed. Fail closed.
            self.ev["admission_refused"] += 1
            self.note_info("admit_unknown_prompt", f"seq {sid}")
            return False
        target = min(CTX_MAX, prompt + (max_tokens if max_tokens else CTX_MAX))
        if prompt + (max_tokens if max_tokens else 0) > CTX_MAX:
            self.ev["admission_refused"] += 1
            return False
        if epoch is not None:
            if not self.apply_plan_generation(epoch):
                self.ev["admission_refused"] += 1
                return False
        seq = Seq(sid, prompt, max_tokens, prefix_id, prefix_tokens)
        credited = 0
        if prefix_id is not None:
            cp = self.cps.get(prefix_id)
            if cp is None or cp.retired:
                self.ev["attach_refused_missing"] += 1
                self.ev["admission_refused"] += 1
                return False
            if len(cp.pages) * PAGE_TOKENS != cp.token_end:
                # restore_prefix requires cp.pages.size()*kWindow == slot.pos ==
                # cp.token_end; a checkpoint whose page count disagrees with its
                # token extent cannot be attached safely.
                self.ev["attach_refused_missing"] += 1
                self.ev["admission_refused"] += 1
                self.note_info("attach_inconsistent_checkpoint",
                               f"seq {sid} cp {prefix_id} pages {len(cp.pages)} "
                               f"token_end {cp.token_end}")
                return False
            if prefix_tokens % PAGE_TOKENS or cp.token_end != prefix_tokens:
                # restore_prefix requires cp.pages.size()*kWindow == slot.pos ==
                # cp.token_end; a non-aligned attach would share a partially written
                # page between two owners.
                self.ev["attach_refused_unaligned"] += 1
                self.ev["admission_refused"] += 1
                self.note_info("attach_unaligned", f"seq {sid} prefix {prefix_tokens}")
                return False
            credited = len(cp.pages)
        bound = bound_pages(target, self.spec_rows_max)
        need = max(0, bound - credited)
        if self.policy.get("gate_host_ram"):
            # Negative control: admission gated on a host-RAM signal instead of the
            # pool. The oracle is deliberately allowed to be wrong.
            ok = self.host_ram_oracle(need * PAGE_BYTES) if self.host_ram_oracle else True
        elif self._reserve_enabled():
            ok = need <= self.slack()
        elif self.policy.get("static"):
            # prefix-blind static division: N slots, each gets P/N, and the whole
            # declared bound must fit one share
            cap = self.static_cap()
            live_now = sum(1 for s in self.seqs.values() if s.live)
            ok = True if cap is None else (bound <= cap and live_now < self.static_n)
        else:
            ok = True
        if max_tokens == 0:
            self.ev["admit_unbounded"] += 1
        if not ok:
            self.ev["admission_refused"] += 1
            return False
        if self._reserve_enabled():
            self.res[sid] = Reservation(sid, self.epoch, bound, credited, prefix_id)
            if prefix_id is not None and self.policy.get("pin_credited", True):
                self.cps[prefix_id].pins.add(sid)
        self.seqs[sid] = seq
        seq.reservation_epoch = self.epoch
        self.ev["admitted"] += 1
        if attach_now and prefix_id is not None:
            self._attach(seq, prefix_id)
        return True

    def _attach(self, seq: Seq, prefix_id: int):
        cp = self.cps[prefix_id]
        for logical, page in enumerate(cp.pages):
            seq.pages[logical] = page
            self.rc[page] += 1
        seq.processed = cp.token_end
        seq.attached = True
        cp.used = ++self.clock

    def step(self, sid, rows, spec=False, valid=None, bulk=False) -> bool:
        """One step: precheck, materialise pages, execute, then roll back if speculative."""
        seq = self.seqs.get(sid)
        if seq is None or not seq.live or rows <= 0:
            return False
        if seq.prefix_id is not None and not seq.attached:
            # restore_prefix() runs at the start of the slot's step and requires the
            # checkpoint to exist and to be pinned by this step's plan.
            cp = self.cps.get(seq.prefix_id)
            if cp is None or cp.retired or seq.sid not in cp.pins:
                self.ev["attach_refused_missing"] += 1
                self.ev["step_refused_precheck"] += 1
                self.note_info("attach_lost_before_restore", f"seq {sid} cp {seq.prefix_id}")
                return False
            self._attach(seq, seq.prefix_id)
        remaining = seq.target - seq.processed
        if remaining <= 0:
            # the engine stops at sp.max_tokens; spec_verify_plan returns 0 rows
            return False
        if spec:
            # pos <= target-1 and rows <= cap, so the highest position touched is
            # < target + cap, which is exactly what bound_pages() assumes.
            rows = min(rows, self.spec_row_cap)
            valid = max(1, min(valid, remaining))
        else:
            rows = min(rows, remaining)
        if self.fabric_fatal:
            self.ev["midstep_failures"] += 1
            self.note("step_on_fatal_fabric", f"seq {sid}")
            return False
        if spec:
            rows = min(rows, self.spec_row_cap)
            if valid is None:
                valid = max(1, rows // 2)
            valid = max(1, min(valid, rows))
        lo, hi = seq.logical_span(rows)
        missing = [l for l in range(lo, hi + 1) if l not in seq.pages]
        ok, why = self._precheck_step(seq, len(missing))
        if not ok:
            self.ev["step_refused_precheck"] += 1
            return False
        self.ev["steps"] += 1
        if spec:
            self.ev["spec_steps"] += 1
        acquired_here: List[int] = []
        for logical in missing:
            page = self.acquire(allow_reclaim=not self._reserve_enabled())
            if page is None:
                # The reference fails the step here, after earlier slots already ran.
                self.ev["midstep_failures"] += 1
                self.note("midstep_capacity_failure",
                          f"seq {sid} logical {logical} of {len(missing)}")
                for p in acquired_here:
                    pass  # partial materialisation stays, exactly as the reference leaves it
                return False
            seq.pages[logical] = page
            acquired_here.append(logical)
            if self.rc[page] != 1:
                self.note("write_to_shared_page", f"seq {sid} page {page} rc {self.rc[page]}")
        seq.peak_pages = max(seq.peak_pages, len(seq.pages))
        if spec and valid < rows:
            # SpecPages::rollback: release only pages that did not exist before the
            # step and lie strictly after the page holding the last valid row.
            keep_page = (seq.processed + valid - 1) // PAGE_TOKENS
            for logical in sorted(acquired_here):
                if logical > keep_page:
                    self.release_page(seq.pages.pop(logical))
                    self.ev["rollback_pages_released"] += 1
            seq.spec_rollbacks += 1
            seq.processed += valid
        else:
            seq.processed += rows
        return True

    def release(self, sid, epoch=None) -> bool:
        """Completion or cancellation. Must be exactly once per (sid, epoch)."""
        seq = self.seqs.get(sid)
        res = self.res.get(sid)
        key = (sid, epoch if epoch is not None else (res.epoch if res else self.epoch))
        if key in self.released_keys:
            if self.policy.get("once_release", True):
                self.ev["dup_release_ignored"] += 1
                return False
            # Negative control: apply the same release twice.
            self.note("double_release", f"seq {sid} epoch {key[1]}")
        # ABA: a late duplicate carrying an older epoch than the live reservation
        # must not cancel the sequence that was re-admitted after it.
        live_epoch = res.epoch if res is not None else self.epoch
        if epoch is not None and epoch < live_epoch:
            if self.policy.get("epoch_fence", True):
                self.ev["stale_plans_refused"] += 1
                return False
            self.ev["stale_plans_applied"] += 1
            self.note("stale_epoch_release", f"seq {sid} epoch {epoch} < {live_epoch}")
        self.released_keys.add(key)
        if seq is not None:
            for logical in sorted(seq.pages):
                self.release_page(seq.pages[logical])
            seq.pages = {}
            seq.live = False
            if seq.prefix_id is not None:
                cp = self.cps.get(seq.prefix_id)
                if cp is not None:
                    cp.pins.discard(sid)
            del self.seqs[sid]
        if res is not None:
            res.released = True
            if res.cp_id is not None:
                cp = self.cps.get(res.cp_id)
                if cp is not None:
                    cp.pins.discard(sid)
            del self.res[sid]
        self.ev["releases"] += 1
        self.enforce_cache_share()
        return True

    def capture(self, sid, cid, scope) -> bool:
        """pin_prefix(): share the sequence's pages with a checkpoint. No new pages."""
        seq = self.seqs.get(sid)
        if seq is None or not seq.live:
            return False
        token_end = seq.processed
        pages = [seq.pages[l] for l in range(0, token_end // PAGE_TOKENS) if l in seq.pages]
        if len(pages) != token_end // PAGE_TOKENS:
            self.note("capture_missing_pages", f"seq {sid}")
            return False
        if len(self.cps) >= PREFIX_SLOTS:
            return False
        if scope in self.revoked_scopes:
            # revoke requires cancel-before-revoke; capturing into a revoked scope
            # would resurrect state the revocation removed.
            self.ev["capture_refused_revoked_scope"] += 1
            self.note_info("capture_into_revoked_scope", f"seq {sid} scope {scope}")
            return False
        cp = Checkpoint(cid, scope, pages, token_end, ++self.clock, self.epoch)
        for page in pages:
            self.rc[page] += 1
        self.cps[cid] = cp
        self.ev["captures"] += 1
        return True

    def snapshot_load(self, cid, scope, tokens, exact_pages=0, stale=False) -> bool:
        """Runtime restore of a prefix snapshot into free pages (class-aware).

        wave8 only preloads at startup, but a reservation scheme has to state the rule
        for a runtime restore, so it is modelled here as an adversarial transition.
        """
        self.ev["snapshot_loads"] += 1
        if stale or scope in self.revoked_scopes:
            if not self.policy.get("accept_stale_snapshot", False):
                self.ev["snapshot_load_refused"] += 1
                return False
            self.note("stale_snapshot_accepted", f"scope {scope}")
        count = tokens // PAGE_TOKENS
        exact_pages = max(0, min(exact_pages, count))
        if count <= 0 or count >= self.free_count():
            self.ev["snapshot_load_refused"] += 1
            return False
        # snapshot_pages(): per-page class match, scanning the free span from the end.
        exact_free = [p for p in self.free if p < self.side_cap]
        other_free = [p for p in self.free if p >= self.side_cap]
        if exact_pages > len(exact_free) or (count - exact_pages) > len(other_free):
            self.ev["snapshot_load_refused"] += 1
            self.note_info("snapshot_class_fragmentation",
                      f"need {exact_pages} exact/{count-exact_pages} other, "
                      f"have {len(exact_free)}/{len(other_free)}")
            return False
        ok, why = self._cache_may_take(count, "exact" if exact_pages else None)
        if not ok:
            self.ev["snapshot_load_refused"] += 1
            if self._reserve_enabled() and not self.policy.get("cache_respects_slack", True):
                self.note("cache_stole_reserved_pages", why)
            return False
        chosen = exact_free[len(exact_free) - exact_pages:] if exact_pages else []
        chosen += other_free[len(other_free) - (count - exact_pages):] if count - exact_pages else []
        chosen_set = set(chosen)
        self.free = [p for p in self.free if p not in chosen_set]
        for page in chosen:
            self.rc[page] = 1
        self.cps[cid] = Checkpoint(cid, scope, chosen, tokens, ++self.clock, self.epoch)
        return True

    def purge(self, scope) -> bool:
        """Non-strict scope purge: drop checkpoints and un-credit reservations.

        A reservation that credited a purged checkpoint must be upgraded to the full
        bound, and the upgrade must be re-checked against the pool before anything runs.
        """
        self.ev["purges"] += 1
        for cp in list(self.cps.values()):
            if cp.scope == scope and not cp.retired:
                self._discard(cp)
        for seq in self.seqs.values():
            if seq.prefix_id is not None:
                cp = self.cps.get(seq.prefix_id)
                if cp is None or cp.retired:
                    seq.prefix_id = None
        for res in self.res.values():
            cp = self.cps.get(res.cp_id) if res.cp_id is not None else None
            if cp is None or cp.retired:
                res.credited = 0
                res.cp_id = None
        if self._reserve_enabled() and self.total_need() > self.free_count():
            self.ev["purge_forced_refusal"] += 1
            self.note_info("purge_broke_reservation",
                      f"need {self.total_need()} > free {self.free_count()}")
            return False
        return True

    def revoke(self, scope) -> bool:
        """Strict revocation: requires no live sequence and no credited reservation."""
        self.ev["revokes"] += 1
        for seq in self.seqs.values():
            if seq.live and seq.prefix_id is not None:
                cp = self.cps.get(seq.prefix_id)
                if cp is not None and cp.scope == scope:
                    self.ev["revoke_refused"] += 1
                    self.note_info("revoke_with_live_credit", f"seq {seq.sid}")
                    return False
        for res in self.res.values():
            cp = self.cps.get(res.cp_id) if res.cp_id is not None else None
            if cp is not None and not cp.retired and cp.scope == scope:
                self.ev["revoke_refused"] += 1
                self.note_info("revoke_with_reserved_credit", f"seq {res.sid}")
                return False
        self.revoked_scopes.add(scope)
        for cp in list(self.cps.values()):
            if cp.scope == scope and not cp.retired:
                self._discard(cp)
        return True

    def shrink(self, sid, new_max_tokens) -> bool:
        seq = self.seqs.get(sid)
        if seq is None or not seq.live:
            return False
        seq.max_tokens = new_max_tokens
        seq.target = min(CTX_MAX, seq.prompt + (new_max_tokens if new_max_tokens else CTX_MAX))
        self.ev["shrinks"] += 1
        return True

    def apply_plan_generation(self, generation: int) -> bool:
        if generation < self.epoch:
            if self.policy.get("epoch_fence", True):
                self.ev["stale_plans_refused"] += 1
                return False
            self.ev["stale_plans_applied"] += 1
            self.note("stale_plan_applied", f"gen {generation} < epoch {self.epoch}")
        self.epoch = max(self.epoch, generation)
        return True

    # ---------------- invariants ----------------
    def check(self, full=True) -> List[Tuple[str, str]]:
        """Policy-independent invariant check. Returns the violations found."""
        found: List[Tuple[str, str]] = []
        if full:
            live = sum(1 for r in self.rc if r > 0)
            if live + len(self.free) != self.P:
                found.append(("A1_conservation", f"live {live} + free {len(self.free)} != {self.P}"))
            if len(set(self.free)) != len(self.free):
                found.append(("A1_free_duplicates", f"{len(self.free)-len(set(self.free))} dupes"))
            for p in self.free:
                if p >= self.P or self.rc[p] != 0:
                    found.append(("A1_live_page_in_free", f"page {p}"))
                    break
            # A2: refcount must equal the number of owners (sequences + checkpoints).
            expect = [0] * self.P
            for seq in self.seqs.values():
                for page in seq.pages.values():
                    expect[page] += 1
            for cp in self.cps.values():
                if cp.retired:
                    continue
                for page in cp.pages:
                    expect[page] += 1
            for p in range(self.P):
                if expect[p] != self.rc[p]:
                    found.append(("A2_refcount_mismatch", f"page {p} rc {self.rc[p]} != {expect[p]}"))
                    break
        # A3: no overcommit. Every live sequence must be able to finish from free pages.
        need = self.total_need()
        if need > self.free_count():
            found.append(("A3_overcommit", f"need {need} > free {self.free_count()}"))
        # A5: a page held by two live sequences must be a read-only shared-prefix
        # page for both of them - never a writable tail page of either.
        owners: Dict[int, List[Tuple[int, int]]] = {}
        for seq in self.seqs.values():
            if not seq.live:
                continue
            for logical, page in seq.pages.items():
                owners.setdefault(page, []).append((seq.sid, logical))
        for page, holders in owners.items():
            if len(holders) < 2:
                continue
            for sid, logical in holders:
                seq = self.seqs[sid]
                # A sequence still writes at logical >= processed//128, and its
                # write frontier never moves backwards, so a shared page below that
                # frontier is read-only for the rest of the sequence's life.
                if logical >= seq.processed // PAGE_TOKENS:
                    found.append(("A5_shared_page_writable",
                                  f"page {page} seq {sid} logical {logical} "
                                  f"frontier {seq.processed // PAGE_TOKENS}"))
                    break
        # A6: a reservation that credits a prefix must hold a live pin on it.
        for res in self.res.values():
            if res.credited and res.cp_id is not None:
                cp = self.cps.get(res.cp_id)
                if cp is None or cp.retired:
                    found.append(("A6_credit_on_dead_checkpoint", f"seq {res.sid} cp {res.cp_id}"))
                elif res.sid not in cp.pins:
                    found.append(("A6_credit_without_pin", f"seq {res.sid} cp {res.cp_id}"))
        # A7: no negative need, no reservation left behind a dead sequence.
        for res in self.res.values():
            if res.sid not in self.seqs:
                found.append(("A7_orphan_reservation", f"seq {res.sid}"))
        # A9: no checkpoint may exist for a revoked scope.
        for cp in self.cps.values():
            if not cp.retired and cp.scope in self.revoked_scopes:
                found.append(("A9_revoked_scope_checkpoint", f"cp {cp.cid} scope {cp.scope}"))
        for code, detail in found:
            self.note(code, detail)
        return found

    def key(self):
        return (tuple(self.free), tuple(self.rc),
                tuple((s.sid, tuple(sorted(s.pages.items())), s.processed, s.target,
                       s.prefix_id, s.prefix_tokens) for s in sorted(self.seqs.values(), key=lambda x: x.sid)),
                tuple((c.cid, tuple(c.pages), c.token_end, c.scope, tuple(sorted(c.pins)))
                      for c in sorted(self.cps.values(), key=lambda x: x.cid)),
                tuple((r.sid, r.epoch, r.bound, r.credited, r.cp_id)
                      for r in sorted(self.res.values(), key=lambda x: x.sid)),
                self.epoch, self.fabric_fatal)


# --------------------------------------------------------------------------
# Policies
# --------------------------------------------------------------------------
POLICIES = {
    # reference behaviour: no reservation, lazy acquire, reclaim on exhaustion
    "lazy": {},
    # P/N static division, cache uncharged (the naive "static budget division")
    "static": {"static": True},
    # P/N static division, cache confined to the leftover share
    "static_cached": {"static": True, "static_charges_cache": True},
    # the design under test
    "reserve": {"reserve": True, "pin_credited": True, "cache_respects_slack": True,
                "once_release": True, "epoch_fence": True},
    # ---- negative controls: each drops exactly one guarantee ----
    "reserve_nospec": {"reserve": True, "pin_credited": True, "cache_respects_slack": True,
                       "once_release": True, "epoch_fence": True, "no_spec": True},
    "reserve_cachesteal": {"reserve": True, "pin_credited": True,
                           "cache_respects_slack": False, "once_release": True,
                           "epoch_fence": True},
    "reserve_nopin": {"reserve": True, "pin_credited": False,
                      "cache_respects_slack": True, "once_release": True,
                      "epoch_fence": True},
    "reserve_double_release": {"reserve": True, "pin_credited": True,
                               "cache_respects_slack": True, "once_release": False,
                               "epoch_fence": True},
    "reserve_stale_epoch": {"reserve": True, "pin_credited": True,
                            "cache_respects_slack": True, "once_release": True,
                            "epoch_fence": False},
    "reserve_stale_snapshot": {"reserve": True, "pin_credited": True,
                               "cache_respects_slack": True, "once_release": True,
                               "epoch_fence": True, "accept_stale_snapshot": True},
    "gate_host_ram": {"gate_host_ram": True},
}


def make_rank(policy_name, pool=POOL_CAP, side_cap=SIDE_CAP_DEFAULT, static_n=None,
              spec_rows_max=SPEC_ROWS_MAX, rank_id=0, retire_can_fail=False,
              host_ram_oracle=None) -> Rank:
    pol = dict(POLICIES[policy_name])
    if pol.pop("no_spec", False):
        spec_rows_max = 0
    return Rank(pool=pool, side_cap=side_cap, policy=pol, static_n=static_n,
                spec_rows_max=spec_rows_max, rank_id=rank_id,
                retire_can_fail=retire_can_fail, host_ram_oracle=host_ram_oracle)


# --------------------------------------------------------------------------
# Independent oracle: randomized concurrent forward simulation
# --------------------------------------------------------------------------
def simulate_concurrent(rank: Rank, seed: int, allow_reclaim: bool,
                        max_steps: int = 4000) -> Tuple[bool, str, int, int]:
    """Run every live sequence to its declared target with *no reservation logic*.

    This is deliberately independent of declared_need(): it just drives the allocator.
    Returns (ok, detail, steps, evictions).
    """
    import copy
    sim = copy.deepcopy(rank)
    rng = random.Random(seed)
    live = [s for s in sim.seqs.values() if s.live]
    if not live:
        return True, "", 0, 0
    steps = 0
    evictions_before = sim.ev["cp_evictions"]
    # A pending attach must be materialised first, exactly as restore_prefix does;
    # otherwise the simulation would over-count a credited prefix as fresh demand.
    for seq in live:
        if seq.prefix_id is not None and not seq.attached:
            cp = sim.cps.get(seq.prefix_id)
            if cp is not None and not cp.retired:
                for logical, page in enumerate(cp.pages):
                    seq.pages[logical] = page
                    sim.rc[page] += 1
                seq.processed = cp.token_end
                seq.attached = True
    pending = {s.sid: min(CTX_MAX,
                          bound_pages(s.target, sim.spec_rows_max) * PAGE_TOKENS)
               for s in live}
    order = list(live)
    while order and steps < max_steps:
        rng.shuffle(order)
        for seq in list(order):
            remaining = pending[seq.sid] - seq.processed
            if remaining <= 0:
                order.remove(seq)
                continue
            rows = min(remaining, rng.choice([1, 128, 512, 8192]))
            lo, hi = seq.logical_span(rows)
            missing = [l for l in range(lo, hi + 1) if l not in seq.pages]
            for logical in missing:
                page = sim.acquire(allow_reclaim=allow_reclaim)
                if page is None:
                    return (False, f"seq {seq.sid} stalled at logical {logical} "
                                   f"(pos {seq.processed})", steps,
                            sim.ev["cp_evictions"] - evictions_before)
                seq.pages[logical] = page
            seq.processed += rows
            steps += 1
            if seq.processed >= pending[seq.sid]:
                order.remove(seq)
    ok = not order
    return (ok, "" if ok else f"{len(order)} sequences did not finish", steps,
            sim.ev["cp_evictions"] - evictions_before)


# --------------------------------------------------------------------------
# Small-state explorer
# --------------------------------------------------------------------------
def explore(policy_name: str, pool=10, side_cap=4, max_states=60000, max_depth=9,
            seed=1, spec_rows_max=129, verbose=False):
    """Breadth-first exploration of adversarial transitions on a small pool."""
    root = make_rank(policy_name, pool=pool, side_cap=side_cap,
                     spec_rows_max=spec_rows_max,
                     static_n=2 if POLICIES[policy_name].get("static") else None)
    rng = random.Random(seed)
    seen = {root.key()}
    frontier = [(root, 0)]
    stats = {"states": 0, "transitions": 0, "violations": {}, "depth_max": 0,
             "transition_kinds": {}}
    sid_pool = [1, 2, 3]
    cid_pool = [10, 11, 12]
    while frontier and stats["states"] < max_states:
        rank, depth = frontier.pop(0)
        stats["states"] += 1
        stats["depth_max"] = max(stats["depth_max"], depth)
        if depth >= max_depth:
            continue
        for name, apply in _enabled_transitions(rank, sid_pool, cid_pool, rng):
            import copy
            child = copy.deepcopy(rank)
            try:
                apply(child)
            except Exception as exc:  # a transition must never crash the model
                child.note("transition_exception", f"{name}: {exc}")
            stats["transitions"] += 1
            stats["transition_kinds"][name] = stats["transition_kinds"].get(name, 0) + 1
            for code, _ in child.check(full=True):
                stats["violations"][code] = stats["violations"].get(code, 0) + 1
            # event-time notes (mid-step failure, double release, stale plan, ...)
            for code, _ in child.violations[len(rank.violations):]:
                stats["violations"][code] = stats["violations"].get(code, 0) + 1
            key = child.key()
            if key not in seen:
                seen.add(key)
                frontier.append((child, depth + 1))
    stats["states"] = len(seen)
    return stats


def _enabled_transitions(rank: Rank, sid_pool, cid_pool, rng):
    out = []
    live = [s for s in rank.seqs.values() if s.live]
    for sid in sid_pool:
        if sid not in rank.seqs:
            for prompt, mx in ((256, 128), (128, 256)):
                out.append((f"admit{sid}_{prompt}_{mx}",
                            lambda r, sid=sid, p=prompt, m=mx: r.admit(sid, p, m)))
            for cp in list(rank.cps.values()):
                if not cp.retired:
                    out.append((f"admit{sid}_attach{cp.cid}",
                                lambda r, sid=sid, cp=cp: r.admit(
                                    sid, 256, 128, prefix_id=cp.cid,
                                    prefix_tokens=cp.token_end, attach_now=False)))
    for seq in live:
        out.append((f"step{seq.sid}_1", lambda r, s=seq.sid: r.step(s, 1)))
        out.append((f"step{seq.sid}_200", lambda r, s=seq.sid: r.step(s, 200)))
        out.append((f"spec{seq.sid}", lambda r, s=seq.sid: r.step(s, 200, spec=True,
                                                                   valid=rng.randint(1, 200))))
        out.append((f"spec{seq.sid}_keep1", lambda r, s=seq.sid: r.step(s, 129, spec=True, valid=1)))
        out.append((f"cancel{seq.sid}", lambda r, s=seq.sid: r.release(s)))
        out.append((f"dup_release{seq.sid}",
                    lambda r, s=seq.sid: (r.release(s), r.release(s))))
        out.append((f"stale_release{seq.sid}",
                    lambda r, s=seq.sid: r.release(s, epoch=0)))
        out.append((f"shrink{seq.sid}", lambda r, s=seq.sid: r.shrink(s, 1)))
        for cid in cid_pool:
            if cid not in rank.cps:
                out.append((f"capture{seq.sid}_{cid}",
                            lambda r, s=seq.sid, c=cid: r.capture(s, c, scope=1)))
    for cid in cid_pool:
        if cid not in rank.cps:
            out.append((f"snapload{cid}",
                        lambda r, c=cid: r.snapshot_load(c, scope=2, tokens=256, exact_pages=1)))
            out.append((f"snapload4{cid}",
                        lambda r, c=cid: r.snapshot_load(c, scope=2, tokens=512, exact_pages=0)))
            out.append((f"snapload_stale{cid}",
                        lambda r, c=cid: r.snapshot_load(c, scope=2, tokens=256,
                                                          exact_pages=1, stale=True)))
    out.append(("evict", lambda r: r._reclaim()))
    out.append(("purge1", lambda r: r.purge(scope=1)))
    out.append(("revoke1", lambda r: r.revoke(scope=1)))
    out.append(("bump_gen", lambda r: r.apply_plan_generation(r.epoch + 1)))
    out.append(("stale_plan", lambda r: r.apply_plan_generation(0)))
    return out


# --------------------------------------------------------------------------
# Scenarios at the real sizes
# --------------------------------------------------------------------------
def run_to_target(rank: Rank, sid: int, chunk=PREFILL_RING_TOKENS) -> bool:
    seq = rank.seqs.get(sid)
    if seq is None:
        return False
    while seq.processed < seq.target:
        rows = min(chunk, seq.target - seq.processed)
        if not rank.step(sid, rows):
            return False
    return True


def scn_admission_frontier(policy_name, n_sessions, shared_prefix_tokens=0,
                           pool=POOL_CAP, static_n=None, capture_after=True):
    """Admit n sessions of 409600+8192 (optionally sharing a prefix), run them all."""
    rank = make_rank(policy_name, pool=pool, static_n=static_n or n_sessions)
    prefix_id = None
    if shared_prefix_tokens:
        # a warm checkpoint holding the shared prefix, untouched by any live sequence
        holder = 900
        ok = rank.admit(holder, shared_prefix_tokens, 1)
        if not ok:
            return {"policy": policy_name, "sessions": n_sessions,
                    "shared_prefix_tokens": shared_prefix_tokens, "pool": pool,
                    "admitted": 0, "refused": n_sessions, "completed": 0,
                    "midstep_failures": 0, "cp_evictions": 0, "cp_evicted_pages": 0,
                    "free_after": rank.free_count(), "need_after": rank.total_need(),
                    "violations": viol_codes(rank),
                    "note": "the shared prefix itself could not be admitted",
                    "events": dict(rank.ev)}
        # materialise exactly the shared prefix so the checkpoint lands on a page
        # boundary (token_end % 128 == 0), which is what restore_prefix requires
        left = shared_prefix_tokens - rank.seqs[holder].processed
        while left > 0:
            rows = min(PREFILL_RING_TOKENS, left)
            if not rank.step(holder, rows):
                return {"error": "holder could not materialise the shared prefix",
                        "policy": policy_name, "sessions": n_sessions,
                        "shared_prefix_tokens": shared_prefix_tokens}
            left -= rows
        if not rank.capture(holder, 500, scope=7):
            return {"error": "holder capture failed", "policy": policy_name,
                    "sessions": n_sessions, "shared_prefix_tokens": shared_prefix_tokens}
        rank.release(holder)
        prefix_id = 500
    admitted, refused, completed = [], [], []
    for i in range(n_sessions):
        ok = rank.admit(i + 1, PROMPT_TOKENS, GEN_TOKENS,
                        prefix_id=prefix_id,
                        prefix_tokens=shared_prefix_tokens if prefix_id else 0,
                        attach_now=bool(shared_prefix_tokens))
        (admitted if ok else refused).append(i + 1)
    for sid in admitted:
        if run_to_target(rank, sid):
            completed.append(sid)
        if capture_after:
            rank.capture(sid, 1000 + sid, scope=7)
    for sid in completed:
        rank.release(sid)
    viol = rank.check(full=True)
    return {
        "policy": policy_name, "sessions": n_sessions,
        "shared_prefix_tokens": shared_prefix_tokens, "pool": pool,
        "admitted": len(admitted), "refused": len(refused), "completed": len(completed),
        "midstep_failures": rank.ev["midstep_failures"],
        "cp_evictions": rank.ev["cp_evictions"],
        "cp_evicted_pages": rank.ev["cp_evicted_pages"],
        "free_after": rank.free_count(), "need_after": rank.total_need(),
        "violations": sorted({c for c, _ in viol}),
        "events": dict(rank.ev),
    }


def scn_cache_pressure(policy_name, warm=8, extra=4, pool=POOL_CAP):
    """8 sessions finish and leave warm prefixes; then more sessions arrive."""
    rank = make_rank(policy_name, pool=pool)
    for i in range(warm):
        if not rank.admit(i + 1, PROMPT_TOKENS, GEN_TOKENS):
            return {"error": f"warm {i+1} refused"}
        if not run_to_target(rank, i + 1):
            return {"error": f"warm {i+1} could not finish"}
        rank.capture(i + 1, 2000 + i, scope=9)
        rank.release(i + 1)
    free_after_warm = rank.free_count()
    admitted, refused, completed = 0, 0, 0
    for j in range(extra):
        sid = 100 + j
        if rank.admit(sid, PROMPT_TOKENS, GEN_TOKENS):
            admitted += 1
            if run_to_target(rank, sid):
                completed += 1
        else:
            refused += 1
    viol = rank.check(full=True)
    return {
        "policy": policy_name, "warm": warm, "extra": extra,
        "free_after_warm": free_after_warm,
        "cp_evicted_pages": rank.ev["cp_evicted_pages"],
        "admitted": admitted, "refused": refused, "completed": completed,
        "midstep_failures": rank.ev["midstep_failures"],
        "cp_evictions": rank.ev["cp_evictions"],
        "retire_failures": rank.ev["retire_failures"],
        "violations": sorted({c for c, _ in viol}),
    }


def scn_spec_rollback(policy_name, pool=2048):
    """Speculative overhang: rows past the committed position, then rollback."""
    rank = make_rank(policy_name, pool=pool)
    rank.admit(1, 128 * 8, 128 * 4)
    for _ in range(4):
        rank.step(1, 128)
    before = rank.free_count()
    ok_mid = rank.step(1, SPEC_ROWS_MAX, spec=True, valid=1)
    mid_free = rank.free_count()
    seq = rank.seqs[1]
    # drain to one page short of the declared target, then speculate again: this is
    # where a missing speculative overhang in the bound shows up
    while seq.processed < seq.target - PAGE_TOKENS:
        rows = min(PREFILL_RING_TOKENS, seq.target - PAGE_TOKENS - seq.processed)
        if not rank.step(1, rows):
            break
    ok_edge = rank.step(1, SPEC_ROWS_MAX, spec=True, valid=1)
    return {
        "policy": policy_name, "spec_step_mid_ok": ok_mid, "spec_step_edge_ok": ok_edge,
        "free_before": before, "free_after_mid": mid_free,
        "free_after": rank.free_count(),
        "rollback_pages_released": rank.ev["rollback_pages_released"],
        "growth_outside_reservation": rank.ev["growth_outside_reservation"],
        "step_refused_precheck": rank.ev["step_refused_precheck"],
        "violations": viol_codes(rank),
    }


def scn_tail_and_attach(policy_name, pool=1024):
    """Unaligned tail, missing checkpoint, and a valid aligned attach."""
    rank = make_rank(policy_name, pool=pool)
    rank.admit(1, 128 * 4, 128)
    rank.step(1, 128 * 4 + 37)          # processed is not page aligned
    aligned_capture = rank.capture(1, 20, scope=3)
    rank.admit(2, 128 * 4, 128)
    rank.step(2, 128 * 4)
    rank.capture(2, 21, scope=3)         # token_end == 512, aligned
    r_unaligned = rank.admit(3, 128 * 4, 128, prefix_id=20, prefix_tokens=549)
    r_missing = rank.admit(4, 128 * 4, 128, prefix_id=99, prefix_tokens=512)
    r_aligned = rank.admit(5, 128 * 4, 128, prefix_id=21, prefix_tokens=512)
    return {
        "policy": policy_name,
        "aligned_capture": aligned_capture,
        "unaligned_attach_admitted": r_unaligned,
        "missing_attach_admitted": r_missing,
        "aligned_attach_admitted": r_aligned,
        "violations": viol_codes(rank),
    }


def scn_untouched_prefix(policy_name, pool=4096):
    """A checkpoint nobody references, then a reservation credits it, then eviction."""
    rank = make_rank(policy_name, pool=pool)
    rank.admit(1, 128 * 16, 128)
    run_to_target(rank, 1, chunk=128 * 16)
    rank.capture(1, 30, scope=5)
    rank.release(1)                       # checkpoint now untouched by any sequence
    pages_before = len(rank.cps[30].pages)
    # a pending attach: credited, not yet materialised
    ok = rank.admit(2, 128 * 16, 128, prefix_id=30,
                    prefix_tokens=rank.cps[30].token_end, attach_now=False)
    need_pending = rank.declared_need(rank.seqs[2]) if ok else None
    evicted = rank._reclaim()             # adversarial: try to evict under the reservation
    alive = (30 in rank.cps) and not rank.cps[30].retired
    need_after = rank.declared_need(rank.seqs[2]) if ok and 2 in rank.seqs else None
    return {
        "policy": policy_name, "pending_attach_admitted": ok,
        "cp_pages": pages_before, "need_while_pending": need_pending,
        "reclaim_succeeded": evicted, "checkpoint_alive": alive,
        "need_after_reclaim": need_after,
        "violations": viol_codes(rank),
    }


def scn_stale_snapshot(policy_name, pool=4096):
    rank = make_rank(policy_name, pool=pool)
    rank.admit(1, 128 * 8, 128)
    run_to_target(rank, 1, chunk=128 * 8)
    rank.capture(1, 40, scope=6)
    rank.revoke(scope=6)
    fresh = rank.snapshot_load(41, scope=8, tokens=256, exact_pages=1)
    stale = rank.snapshot_load(42, scope=6, tokens=256, exact_pages=1, stale=True)
    return {
        "policy": policy_name, "fresh_load": fresh, "stale_load": stale,
        "violations": viol_codes(rank),
    }


def scn_aba_release(policy_name, pool=8192):
    """A late duplicate release must not cancel a re-admitted sequence."""
    rank = make_rank(policy_name, pool=pool)
    rank.apply_plan_generation(5)
    rank.admit(1, 128 * 20, 128 * 10, epoch=5)
    rank.step(1, 128 * 5)
    rank.release(1, epoch=5)                    # legitimate release
    rank.apply_plan_generation(9)
    rank.admit(1, 128 * 20, 128 * 10, epoch=9)  # re-admitted under a newer epoch
    rank.step(1, 128 * 5)
    live_before = 1 in rank.seqs
    # epoch 7 was never used for a release, so this is not a duplicate: it is a
    # late message from an older generation arriving after the sequence was re-admitted
    stale_refused = not rank.release(1, epoch=7)
    live_after_stale = 1 in rank.seqs
    rank.release(1, epoch=9)
    dup_refused = not rank.release(1, epoch=9)   # exact duplicate
    return {
        "policy": policy_name, "live_before": live_before,
        "stale_release_refused": stale_refused,
        "live_after_stale": live_after_stale,
        "exact_duplicate_refused": dup_refused,
        "dup_release_ignored": rank.ev["dup_release_ignored"],
        "stale_plans_applied": rank.ev["stale_plans_applied"],
        "violations": viol_codes(rank),
    }


def scn_cancel_reorder(policy_name, pool=8192, seed=7):
    """Reordered admissions, cancellations, duplicate and stale releases."""
    rng = random.Random(seed)
    rank = make_rank(policy_name, pool=pool)
    script = []
    for i in range(6):
        script.append(("admit", i + 1, 128 * 40, 128 * 20))
    for i in range(6):
        script.append(("step", i + 1, 128 * 10))
        script.append(("spec", i + 1, 300, rng.randint(1, 300)))
    for i in range(6):
        script.append(("capture", i + 1, 300 + i))
    for i in range(6):
        script.append(("release", i + 1))
        script.append(("dup", i + 1))
        script.append(("stale", i + 1))
    # admit order is permuted; release order is permuted independently
    admits = [s for s in script if s[0] == "admit"]
    rest = [s for s in script if s[0] != "admit"]
    rng.shuffle(admits)
    rng.shuffle(rest)
    for item in admits + rest:
        kind = item[0]
        if kind == "admit":
            rank.admit(item[1], item[2], item[3])
        elif kind == "step":
            rank.step(item[1], item[2])
        elif kind == "spec":
            rank.step(item[1], item[2], spec=True, valid=item[3])
        elif kind == "capture":
            rank.capture(item[1], item[2], scope=11)
        elif kind == "release":
            rank.release(item[1])
        elif kind == "dup":
            rank.release(item[1])
        elif kind == "stale":
            rank.release(item[1], epoch=0)
        rank.check(full=False)
    return {
        "policy": policy_name, "seed": seed,
        "violations": viol_codes(rank),
        "events": dict(rank.ev),
    }


def scn_fragmentation(policy_name, pool=4096, side_cap=512):
    """Class fragmentation: live traffic eats the side-cache page class."""
    rank = make_rank(policy_name, pool=pool, side_cap=side_cap)
    rank.admit(1, 128 * 40, 128)
    run_to_target(rank, 1, chunk=128 * 40)
    low_free = sum(1 for p in rank.free if p < side_cap)
    high_free = sum(1 for p in rank.free if p >= side_cap)
    ok_exact = rank.snapshot_load(50, scope=12, tokens=128 * 8, exact_pages=8)
    ok_mixed = rank.snapshot_load(51, scope=12, tokens=128 * 8, exact_pages=0)
    return {
        "policy": policy_name, "low_class_free": low_free, "high_class_free": high_free,
        "exact_load_ok": ok_exact, "other_load_ok": ok_mixed,
        "violations": viol_codes(rank),
    }


def scn_asymmetric_ranks(policy_name, pools=(37701, 37701, 20000), two_phase=True):
    """Three ranks, different pool sizes, unanimous admission vote."""
    ranks = [make_rank(policy_name, pool=p, rank_id=i) for i, p in enumerate(pools)]
    results = []
    for i in range(12):
        sid = i + 1
        # phase 1: dry run on every rank
        grants = []
        for r in ranks:
            import copy
            probe = copy.deepcopy(r)
            grants.append(probe.admit(sid, PROMPT_TOKENS, GEN_TOKENS))
        unanimous = all(grants)
        if unanimous:
            for r in ranks:
                r.admit(sid, PROMPT_TOKENS, GEN_TOKENS)
        elif not two_phase:
            # negative control: each rank commits its own answer, no vote
            for r, g in zip(ranks, grants):
                if g:
                    r.admit(sid, PROMPT_TOKENS, GEN_TOKENS)
        results.append({"sid": sid, "grants": grants, "unanimous": unanimous})
    divergence = len({tuple(sorted(r.seqs)) for r in ranks}) > 1
    for r in ranks:
        for sid in list(r.seqs):
            run_to_target(r, sid)
    return {
        "policy": policy_name, "pools": list(pools), "two_phase": two_phase,
        "admitted": sum(1 for x in results if x["unanimous"]),
        "refused": sum(1 for x in results if not x["unanimous"]),
        "divergent_rank_state": divergence,
        "midstep_failures": [r.ev["midstep_failures"] for r in ranks],
        "violations": sorted({c for r in ranks for c, _ in r.check(full=True)}),
    }


def scn_progress_separation(policy_name, pool=POOL_CAP):
    """A valid reservation with zero progress is not a safety violation."""
    rank = make_rank(policy_name, pool=pool)
    ok = rank.admit(1, PROMPT_TOKENS, GEN_TOKENS)
    need = rank.declared_need(rank.seqs[1]) if ok else None
    # DRR lead cap: this sequence is over its lead, so it gets zero rows this round.
    rows_granted = 0
    safety_before = rank.check(full=True)
    progressed = rank.step(1, rows_granted) if rows_granted else False
    return {
        "policy": policy_name, "admitted": ok, "reservation_need_pages": need,
        "rows_granted": rows_granted, "stepped": progressed,
        "safety_violations": sorted({c for c, _ in safety_before}),
        "note": "reservation guarantees capability, not rate",
    }


def scn_host_ram_separation(pool=POOL_CAP):
    """A host-RAM gate that is confidently wrong must not be able to admit."""
    calls = {"n": 0}

    def wrong_oracle(_bytes):
        calls["n"] += 1
        return True   # always says "plenty of host RAM"

    rank = make_rank("gate_host_ram", pool=pool, host_ram_oracle=wrong_oracle)
    admitted = 0
    for i in range(14):
        if rank.admit(i + 1, PROMPT_TOKENS, GEN_TOKENS):
            admitted += 1
    failures = 0
    for sid in list(rank.seqs):
        if not run_to_target(rank, sid):
            failures += 1
    return {
        "policy": "gate_host_ram", "admitted": admitted,
        "midstep_failures": rank.ev["midstep_failures"],
        "sequences_that_failed": failures,
        "violations": viol_codes(rank),
        "oracle_calls": calls["n"],
    }


def scn_cache_steals_reserved(policy_name, pool=4096, side_cap=64):
    """A runtime snapshot load that fits in |free| but not in slack.

    Pool is sized so that four admitted sequences leave almost no slack, then a load
    of 16 pages is attempted while most pages are still unmaterialised.
    """
    rank = make_rank(policy_name, pool=pool, side_cap=side_cap)
    prompt = 128 * 1017   # bound 1023 pages each; 4 x 1023 = 4092 <= 4096
    for i in range(4):
        if not rank.admit(i + 1, prompt, 128):
            return {"error": f"admission {i+1} refused", "policy": policy_name}
    for i in range(4):
        rank.step(i + 1, 128)
    need_before = rank.total_need()
    free_before = rank.free_count()
    slack_before = rank.slack()
    ok = rank.snapshot_load(700, scope=21, tokens=128 * 16, exact_pages=0)
    return {
        "policy": policy_name, "load_allowed": ok,
        "need_before": need_before, "free_before": free_before,
        "slack_before": slack_before, "free_after": rank.free_count(),
        "need_after": rank.total_need(),
        "violations": viol_codes(rank),
    }

def scn_reclaim_hazard(policy_name, pool=110):
    """reclaim() can fail on a busy snapshot writer and poison the fabric."""
    rank = make_rank(policy_name, pool=pool, side_cap=16, retire_can_fail=True)
    for i in range(3):
        rank.admit(i + 1, 128 * 20, 128 * 10)
        run_to_target(rank, i + 1, chunk=128 * 20)
        rank.capture(i + 1, 600 + i, scope=13)
        rank.release(i + 1)
    admitted = rank.admit(9, 128 * 20, 128 * 10)
    ok = run_to_target(rank, 9, chunk=128 * 20) if admitted else False
    return {
        "policy": policy_name, "final_sequence_admitted": admitted,
        "final_sequence_finished": ok,
        "midstep_failures": rank.ev["midstep_failures"],
        "retire_failures": rank.ev["retire_failures"],
        "fabric_fatal": rank.fabric_fatal,
        "cp_evictions": rank.ev["cp_evictions"],
        "violations": viol_codes(rank),
    }

# --------------------------------------------------------------------------
# Fuzz: randomized adversarial scripts with reordering
# --------------------------------------------------------------------------
def _fuzz_ops(rank: Rank, rng: random.Random, sids, cids):
    live = [s for s in rank.seqs.values() if s.live]
    out = []
    for sid in sids:
        if sid not in rank.seqs:
            prompt = rng.choice([512, 1024, 2048, 4096])
            mx = rng.choice([0, 128, 512])
            out.append(("admit", sid, prompt, mx))
            for cp in list(rank.cps.values()):
                if not cp.retired and cp.token_end and cp.token_end % PAGE_TOKENS == 0:
                    out.append(("admit_attach", sid, prompt, mx, cp.cid, cp.token_end,
                                rng.random() < 0.5))
    for seq in live:
        out.append(("step", seq.sid, rng.choice([1, 128, 512, 2048])))
        out.append(("drain", seq.sid))
        out.append(("spec_edge", seq.sid))
        out.append(("spec", seq.sid, rng.choice([129, 300, 513]), rng.randint(1, 129)))
        out.append(("release", seq.sid))
        out.append(("dup", seq.sid))
        out.append(("stale_release", seq.sid))
        out.append(("shrink", seq.sid, rng.choice([1, 64, 128])))
        for cid in cids:
            if cid not in rank.cps:
                out.append(("capture", seq.sid, cid))
    for cid in cids:
        if cid not in rank.cps:
            out.append(("snapload", cid, rng.choice([128, 512, 1024, 2048, 4096]),
                        rng.choice([0, 1, 2]), rng.random() < 0.35))
    out.append(("evict",))
    out.append(("purge", 5))
    out.append(("revoke", 5))
    out.append(("bump", rng.randint(1, 3)))
    out.append(("stale_plan",))
    return out


def fuzz(policy_name, trials=24, seed=0, pool=256, side_cap=64, ops=120,
         spec_rows_max=SPEC_ROWS_MAX, oracle_every=15):
    agg = {"policy": policy_name, "trials": 0, "violations": {}, "events": {},
          "oracle_checks": 0, "oracle_soundness_failures": 0,
          "oracle_unsound_examples": [], "oracle_overcommit_checks": 0,
          "oracle_overcommit_failures": 0, "examples": {}}
    for t in range(trials):
        rng = random.Random(seed * 1009 + t)
        rank = make_rank(policy_name, pool=pool, side_cap=side_cap,
                         spec_rows_max=spec_rows_max,
                         static_n=6 if POLICIES[policy_name].get("static") else None)
        # start above epoch 0 so a release carrying epoch 0 is genuinely stale
        rank.apply_plan_generation(1)
        sids = list(range(1, 9))
        cids = list(range(500, 508))
        for i in range(ops):
            choices = _fuzz_ops(rank, rng, sids, cids)
            if not choices:
                break
            name, *args = rng.choice(choices)
            base_notes = len(rank.violations)
            if name == "admit":
                rank.admit(args[0], args[1], args[2])
            elif name == "admit_attach":
                rank.admit(args[0], args[1], args[2], prefix_id=args[3],
                           prefix_tokens=args[4], attach_now=bool(args[5]))
            elif name in ("drain", "spec_edge"):
                seq = rank.seqs.get(args[0])
                rank.ev["drains"] += 1
                if seq is not None and seq.live:
                    guard = 0
                    while seq.processed < max(0, seq.target - PAGE_TOKENS) and guard < 200:
                        rows = min(PREFILL_RING_TOKENS,
                                   max(1, seq.target - PAGE_TOKENS - seq.processed))
                        if not rank.step(args[0], rows):
                            break
                        guard += 1
                    if name == "spec_edge":
                        # speculate exactly at the declared target boundary
                        rank.step(args[0], SPEC_ROWS_MAX, spec=True, valid=1)
            elif name == "step":
                rank.step(args[0], args[1])
            elif name == "spec":
                rank.step(args[0], args[1], spec=True, valid=args[2])
            elif name == "release":
                rank.release(args[0])
            elif name == "dup":
                rank.release(args[0])
                rank.release(args[0])
            elif name == "stale_release":
                rank.release(args[0], epoch=0)
            elif name == "shrink":
                rank.shrink(args[0], args[1])
            elif name == "capture":
                rank.capture(args[0], args[1], scope=5)
            elif name == "snapload":
                rank.snapshot_load(args[0], scope=5, tokens=args[1],
                                   exact_pages=args[2], stale=args[3])
            elif name == "evict":
                rank._reclaim()
            elif name == "purge":
                rank.purge(scope=args[0])
            elif name == "revoke":
                rank.revoke(scope=args[0])
            elif name == "bump":
                rank.apply_plan_generation(rank.epoch + args[0])
            elif name == "stale_plan":
                rank.apply_plan_generation(0)
            for code, detail in rank.check(full=False):
                agg["violations"][code] = agg["violations"].get(code, 0) + 1
                agg["examples"].setdefault(code, detail)
            # event-time violations (mid-step failure, growth outside a reservation,
            # double release, stale plan, cache stealing reserved pages, ...)
            for code, detail in rank.violations[base_notes:]:
                agg["violations"][code] = agg["violations"].get(code, 0) + 1
                agg["examples"].setdefault(code, detail)
            if oracle_every and i % oracle_every == 0:
                safe = rank.total_need() <= rank.free_count()
                ok, detail, _, _ = simulate_concurrent(rank, seed + i,
                                                       allow_reclaim=False)
                if safe:
                    # soundness: a state declared safe must survive a randomized
                    # concurrent run with no reclaim and no reservation logic
                    agg["oracle_checks"] += 1
                    if not ok:
                        agg["oracle_soundness_failures"] += 1
                        if len(agg["oracle_unsound_examples"]) < 5:
                            agg["oracle_unsound_examples"].append(detail)
                else:
                    # relevance: a state declared unsafe should actually fail
                    agg["oracle_overcommit_checks"] += 1
                    if not ok:
                        agg["oracle_overcommit_failures"] += 1
        for code, detail in rank.check(full=True):
            agg["violations"][code] = agg["violations"].get(code, 0) + 1
            agg["examples"].setdefault(code, detail)
        for k, v in rank.ev.items():
            agg["events"][k] = agg["events"].get(k, 0) + v
        agg["trials"] += 1
    return agg


# --------------------------------------------------------------------------
# Negative-control self check: the checker must flag every broken variant
# --------------------------------------------------------------------------
def negative_controls():
    """Each control drops one guarantee; the checker must find a violation."""
    probes = {
        "reserve_nospec": ("scn_spec_rollback", {}),
        "reserve_cachesteal": ("scn_cache_steals_reserved", {}),
        "reserve_nopin": ("scn_untouched_prefix", {}),
        "reserve_double_release": ("scn_aba_release", {}),
        "reserve_stale_epoch": ("scn_aba_release", {}),
        "reserve_stale_snapshot": ("scn_stale_snapshot", {}),
        "gate_host_ram": ("scn_host_ram_separation", {}),
    }
    table = {}
    for policy, (fn, kwargs) in probes.items():
        if fn == "scn_host_ram_separation":
            res = scn_host_ram_separation()
        else:
            res = globals()[fn](policy, **kwargs)
        table[policy] = {
            "probe": fn,
            "violations": res.get("violations", []),
            "midstep_failures": res.get("midstep_failures", 0),
            "flagged": bool(res.get("violations")) or bool(res.get("midstep_failures")),
        }
    # the design under test must stay clean on the same probes
    clean = {}
    for policy, (fn, kwargs) in probes.items():
        if policy == "gate_host_ram":
            continue
        res = globals()[fn]("reserve", **kwargs)
        clean[fn] = {
            "violations": res.get("violations", []),
            "midstep_failures": res.get("midstep_failures", 0),
        }
    # a rank that commits its own answer before the vote diverges from its peers
    broken_vote = scn_asymmetric_ranks("reserve", two_phase=False)
    table["reserve_no_two_phase"] = {
        "probe": "scn_asymmetric_ranks(two_phase=False)",
        "violations": (["divergent_rank_state"]
                       if broken_vote["divergent_rank_state"] else []),
        "midstep_failures": sum(broken_vote["midstep_failures"]),
        "flagged": broken_vote["divergent_rank_state"],
    }
    good_vote = scn_asymmetric_ranks("reserve", two_phase=True)
    clean["scn_asymmetric_ranks(two_phase=True)"] = {
        "violations": (["divergent_rank_state"]
                       if good_vote["divergent_rank_state"] else []),
        "midstep_failures": sum(good_vote["midstep_failures"]),
    }
    return {"controls": table, "design_on_same_probes": clean}


# --------------------------------------------------------------------------
# Report
# --------------------------------------------------------------------------
def build_report(seed=1):
    rep = {"constants": {
        "PAGE_TOKENS": PAGE_TOKENS, "PAGE_BYTES": PAGE_BYTES, "POOL_CAP": POOL_CAP,
        "CTX_MAX": CTX_MAX, "STRIDE": STRIDE, "SPEC_ROWS_MAX": SPEC_ROWS_MAX,
        "SPEC_JOURNAL_PAGES": SPEC_JOURNAL_PAGES, "PREFIX_SLOTS": PREFIX_SLOTS,
        "SIDE_CAP_DEFAULT": SIDE_CAP_DEFAULT, "WORLD": WORLD,
        "bound_pages_per_session": bound_pages(PROMPT_TOKENS + GEN_TOKENS),
    }}
    rep["frontier"] = []
    for shared in (0, PROMPT_TOKENS):
        for n in (8, 11, 16, 32):
            for pol in ("lazy", "static", "static_cached", "reserve"):
                if pol in ("static", "static_cached"):
                    res = scn_admission_frontier(pol, n, shared_prefix_tokens=shared,
                                                 static_n=n)
                else:
                    res = scn_admission_frontier(pol, n, shared_prefix_tokens=shared)
                rep["frontier"].append(res)
    rep["cache_pressure"] = [scn_cache_pressure(p) for p in
                             ("lazy", "static", "static_cached", "reserve")]
    rep["spec_rollback"] = [scn_spec_rollback(p) for p in
                            ("lazy", "reserve", "reserve_nospec")]
    rep["tail_attach"] = [scn_tail_and_attach(p) for p in ("lazy", "reserve")]
    rep["untouched_prefix"] = [scn_untouched_prefix(p) for p in
                               ("lazy", "reserve", "reserve_nopin")]
    rep["stale_snapshot"] = [scn_stale_snapshot(p) for p in
                             ("reserve", "reserve_stale_snapshot")]
    rep["cancel_reorder"] = [scn_cancel_reorder(p, seed=seed) for p in
                             ("lazy", "reserve", "reserve_double_release",
                              "reserve_stale_epoch")]
    rep["fragmentation"] = [scn_fragmentation(p) for p in ("lazy", "reserve")]
    rep["asymmetric"] = [scn_asymmetric_ranks("reserve", two_phase=True),
                         scn_asymmetric_ranks("reserve", two_phase=False)]
    rep["progress_separation"] = scn_progress_separation("reserve")
    rep["host_ram_separation"] = scn_host_ram_separation()
    rep["reclaim_hazard"] = [scn_reclaim_hazard(p) for p in ("lazy", "reserve")]
    rep["negative_controls"] = negative_controls()
    rep["fuzz"] = [fuzz(p, trials=12, seed=seed) for p in
                   ("lazy", "static", "static_cached", "reserve",
                    "reserve_nospec", "reserve_cachesteal", "reserve_nopin",
                    "reserve_double_release", "reserve_stale_epoch",
                    "reserve_stale_snapshot")]
    return rep


def main(argv=None):
    ap = argparse.ArgumentParser(description="B04 per-rank page reservation model")
    ap.add_argument("--mode", default="all",
                    choices=["all", "frontier", "fuzz", "bfs", "controls", "quick"])
    ap.add_argument("--policy", default="reserve")
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--states", type=int, default=40000)
    ap.add_argument("--depth", type=int, default=8)
    ap.add_argument("--json", default=None)
    args = ap.parse_args(argv)

    if args.mode == "bfs":
        for pol in ("lazy", "static", "static_cached", "reserve", "reserve_nospec",
                    "reserve_cachesteal", "reserve_nopin", "reserve_double_release",
                    "reserve_stale_epoch", "reserve_stale_snapshot"):
            st = explore(pol, max_states=args.states, max_depth=args.depth, seed=args.seed)
            print(f"{pol:26s} states={st['states']:7d} transitions={st['transitions']:8d} "
                  f"depth={st['depth_max']} violations={st['violations']}")
        return 0
    if args.mode == "fuzz":
        for pol in ("lazy", "static", "static_cached", "reserve", "reserve_nospec",
                    "reserve_cachesteal", "reserve_nopin", "reserve_double_release",
                    "reserve_stale_epoch", "reserve_stale_snapshot"):
            r = fuzz(pol, trials=12, seed=args.seed)
            print(f"{pol:26s} trials={r['trials']} violations={r['violations']} "
                  f"midstep={r['events'].get('midstep_failures',0)} "
                  f"oracle_sound_fail={r['oracle_soundness_failures']}/{r['oracle_checks']}")
        return 0
    if args.mode == "controls":
        print(json.dumps(negative_controls(), indent=2, sort_keys=True))
        return 0
    if args.mode == "quick":
        print(json.dumps(scn_admission_frontier(args.policy, 8), indent=2, sort_keys=True))
        return 0

    rep = build_report(seed=args.seed)
    print(json.dumps(rep, indent=2, sort_keys=True, default=str))
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(rep, fh, indent=2, sort_keys=True, default=str)
    return 0


if __name__ == "__main__":
    sys.exit(main())
