#!/usr/bin/env python3
"""Deterministic ownership/release calendar for D287.

Derived directly from H source constants and ownership transitions:
  prefix.rs: ACTIVE_WINDOW_RING_BYTES, COMPRESSOR_STATE_BYTES,
             CHECKPOINT_BYTES, PAGE_TOKENS, PAGE_PAYLOAD_BYTES, MemoryBudget,
             PrefixCache refcount/purge/reclaim rules.
  scheduler.rs: AdmissionLease reserve/release, parked completion keeps lease,
                purge_user delegates to backend.purge_sessions.
  ffi.rs: ParkedSeq owns its AdmissionLease; purge_parked_user drops it;
          closed/broken admission releases via completion or lease drop.

No wall clock, randomness, threads, network, or Rust execution.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any, Optional


# Source constants (H/src/prefix.rs, H/src/scheduler.rs).
PAGE_TOKENS = 128
PAGE_PAYLOAD_BYTES = 113_920
RING_STATE_BYTES = 528 * 40 * 128
RING_ALIGNMENT_BYTES = 1_966
ACTIVE_WINDOW_RING_BYTES = RING_STATE_BYTES + RING_ALIGNMENT_BYTES
COMPRESSOR_STATE_BYTES = 24_576
CHECKPOINT_BYTES = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES
ACTIVE_SEQ_STATE_BYTES = CHECKPOINT_BYTES
CHECKPOINT_768_TOKENS = 768
CHECKPOINT_768_PAGES = CHECKPOINT_768_TOKENS // PAGE_TOKENS
CHECKPOINT_768_BYTES = (
    CHECKPOINT_BYTES + CHECKPOINT_768_PAGES * PAGE_PAYLOAD_BYTES
)
D275_FIXTURE_DELTA = CHECKPOINT_768_BYTES  # D275 run_case user quota.

assert ACTIVE_WINDOW_RING_BYTES == 2_705_326
assert ACTIVE_SEQ_STATE_BYTES == 2_729_902
assert CHECKPOINT_768_PAGES == 6
assert D275_FIXTURE_DELTA == 3_413_422


@dataclass
class Lease:
    lease_id: int
    owner: int
    released: bool = False
    parked_key: Optional[str] = None


@dataclass
class ParkedSeq:
    key: str
    owner: int
    lease_id: int
    seq_id: int
    committed_tokens: tuple[int, ...]


@dataclass
class Checkpoint:
    cp_id: int
    owner: int
    token_count: int
    refcount: int
    page_ids: list[int]
    reserved_bytes: int


@dataclass
class Page:
    page_id: int
    owner: int
    refcount: int
    reserved_bytes: int


class OwnershipCalendar:
    def __init__(self, mutation: Optional[str] = None) -> None:
        self.mutation = mutation
        self.leases: dict[int, Lease] = {}
        self.next_lease_id = 1
        self.reported_running = 0
        self.active_leases: set[int] = set()
        self.parked: dict[str, ParkedSeq] = {}
        self.next_seq_id = 1
        self.checkpoints: dict[int, Checkpoint] = {}
        self.next_cp_id = 1
        self.pages: dict[int, Page] = {}
        self.next_page_id = 1
        self.cache_owner_bytes: dict[int, int] = {}
        self.pending_purge: set[int] = set()
        self.violations: list[str] = []

    # ---- admission leases -------------------------------------------------
    def submit_lease(self, owner: int) -> int:
        lease_id = self.next_lease_id
        self.next_lease_id += 1
        self.leases[lease_id] = Lease(lease_id=lease_id, owner=owner)
        self.active_leases.add(lease_id)
        self.reported_running += 1
        return lease_id

    def release_lease(self, lease_id: int) -> None:
        lease = self.leases[lease_id]
        if lease.released:
            return
        lease.released = True
        lease.parked_key = None
        self.active_leases.discard(lease_id)
        self.reported_running -= 1

    def unreleased_leases(self) -> list[Lease]:
        return [lease for lease in self.leases.values() if not lease.released]

    def running_actual(self) -> int:
        return len(self.unreleased_leases())

    def admission_bytes(self) -> int:
        return self.running_actual() * ACTIVE_SEQ_STATE_BYTES

    def complete_active(
        self,
        lease_id: int,
        parked_key: Optional[str] = None,
        committed_tokens: Optional[list[int]] = None,
    ) -> Optional[ParkedSeq]:
        lease = self.leases[lease_id]
        if parked_key is None:
            self.release_lease(lease_id)
            return None
        self.active_leases.discard(lease_id)
        seq_id = self.next_seq_id
        self.next_seq_id += 1
        parked = ParkedSeq(
            key=parked_key,
            owner=lease.owner,
            lease_id=lease_id,
            seq_id=seq_id,
            committed_tokens=tuple(committed_tokens or []),
        )
        lease.parked_key = parked_key
        self.parked[parked_key] = parked
        return parked

    def admit_returning(
        self,
        owner: int,
        session_key: str,
        request_prefix_tokens: list[int],
    ) -> tuple[str, Optional[ParkedSeq]]:
        new_lease_id = self.submit_lease(owner)
        parked = self.parked.pop(session_key, None)
        if parked is None:
            return "fresh", None
        prefix_len = len(parked.committed_tokens)
        matched = tuple(request_prefix_tokens[:prefix_len]) == parked.committed_tokens
        if matched:
            # ffi.rs:3506-3511 releases the new turn lease and adopts parked lease.
            self.release_lease(new_lease_id)
            self.active_leases.add(parked.lease_id)
            self.leases[parked.lease_id].parked_key = None
            return "resumed", parked
        # ffi.rs:3515-3517 mismatch drops parked lease and orphan-cancels it.
        self.release_lease(parked.lease_id)
        return "mismatch_fresh", parked

    def cancel_before_admission(self, lease_id: int) -> None:
        # admit_pending checks cancel before session/parked removal.
        self.release_lease(lease_id)

    def purge_user(self, user_id: int) -> int:
        removed = 0
        for key in list(self.parked):
            parked = self.parked[key]
            if parked.owner != user_id:
                continue
            removed += 1
            del self.parked[key]
            lease = self.leases[parked.lease_id]
            lease.parked_key = None
            if self.mutation in ("worker_purge_leak", "counter_reset"):
                # Simulated defect: drop the parked entry, retain the lease.
                pass
            else:
                self.release_lease(parked.lease_id)
        for lease_id in list(self.active_leases):
            lease = self.leases[lease_id]
            if lease.owner != user_id:
                continue
            removed += 1
            if self.mutation in ("worker_purge_leak", "counter_reset"):
                # Simulated defect: cancel path also retains the lease.
                self.active_leases.discard(lease_id)
            else:
                self.release_lease(lease_id)
        if self.mutation == "counter_reset" and removed:
            # Simulated cheat: reset the published counter without releasing.
            self.reported_running = 0
        return removed

    def closed_admission(self, owner: int) -> dict[str, Any]:
        before = self.snapshot()
        lease_id = self.submit_lease(owner)
        # Queue push fails closed -> complete_job(..., parked=false) releases.
        self.release_lease(lease_id)
        return {"before": before, "after": self.snapshot(), "error": "Unavailable"}

    def broken_admission(self, owner: int) -> dict[str, Any]:
        before = self.snapshot()
        first_lease = self.submit_lease(owner)
        # Fatal step status aborts active work and releases via parked=false.
        self.release_lease(first_lease)
        after_first = self.snapshot()
        second_lease = self.submit_lease(owner)
        # Broken backend returns Unavailable before queueing; lease drops.
        self.release_lease(second_lease)
        return {
            "before": before,
            "after_first": after_first,
            "after_second": self.snapshot(),
            "first_error": "Rejected",
            "second_error": "Unavailable",
            "engine_steps": 1,
        }

    # ---- prefix checkpoint cache ----------------------------------------
    def _cache_owner_add(self, owner: int, delta: int) -> None:
        self.cache_owner_bytes[owner] = self.cache_owner_bytes.get(owner, 0) + delta

    def _cache_owner_sub(self, owner: int, delta: int) -> None:
        next_value = self.cache_owner_bytes.get(owner, 0) - delta
        if next_value < 0:
            self.violations.append(
                f"cache owner {owner} underflow by {-next_value} bytes"
            )
            next_value = 0
        if next_value == 0:
            self.cache_owner_bytes.pop(owner, None)
        else:
            self.cache_owner_bytes[owner] = next_value

    def insert_checkpoint(self, owner: int, token_count: int) -> int:
        if owner in self.pending_purge:
            raise RuntimeError("insert_checkpoint blocked by pending purge")
        full_pages = token_count // PAGE_TOKENS
        reserve = CHECKPOINT_BYTES + full_pages * PAGE_PAYLOAD_BYTES
        page_ids: list[int] = []
        for _ in range(full_pages):
            page_id = self.next_page_id
            self.next_page_id += 1
            self.pages[page_id] = Page(
                page_id=page_id,
                owner=owner,
                refcount=1,
                reserved_bytes=PAGE_PAYLOAD_BYTES,
            )
            page_ids.append(page_id)
        cp_id = self.next_cp_id
        self.next_cp_id += 1
        self.checkpoints[cp_id] = Checkpoint(
            cp_id=cp_id,
            owner=owner,
            token_count=token_count,
            refcount=0,
            page_ids=page_ids,
            reserved_bytes=reserve,
        )
        self._cache_owner_add(owner, reserve)
        return cp_id

    def acquire_prefix(self, owner: int, cp_id: int) -> Optional[int]:
        if owner in self.pending_purge:
            # prefix.rs acquire_for_key: purge fence blocks acquisition.
            return None
        cp = self.checkpoints.get(cp_id)
        if cp is None or cp.owner != owner:
            return None
        cp.refcount += 1
        return cp.refcount

    def release_checkpoint(self, owner: int, cp_id: int) -> tuple[bool, Optional[str]]:
        cp = self.checkpoints.get(cp_id)
        if cp is None:
            return False, "PageNotFound"
        if cp.owner != owner:
            return False, "AccessDenied"
        if cp.refcount == 0:
            return False, None
        cp.refcount -= 1
        if cp.refcount == 0 and owner in self.pending_purge:
            self._reclaim_purged_owner(owner)
        return True, None

    def _evict_checkpoint(self, cp_id: int) -> bool:
        cp = self.checkpoints.get(cp_id)
        if cp is None:
            return False
        if cp.refcount > 0:
            if self.mutation == "stale_checkpoint_ignored":
                self.violations.append(
                    f"evicted checkpoint {cp_id} with live refcount {cp.refcount}"
                )
            else:
                return False
        del self.checkpoints[cp_id]
        self._cache_owner_sub(cp.owner, CHECKPOINT_BYTES)
        for page_id in cp.page_ids:
            page = self.pages.get(page_id)
            if page is None:
                continue
            page.refcount -= 1
            if page.refcount <= 0:
                del self.pages[page_id]
                self._cache_owner_sub(page.owner, PAGE_PAYLOAD_BYTES)
        return True

    def _reclaim_purged_owner(self, owner: int) -> int:
        removed = 0
        removable = [
            cp.cp_id
            for cp in self.checkpoints.values()
            if cp.owner == owner
            and (cp.refcount == 0 or self.mutation == "stale_checkpoint_ignored")
        ]
        for cp_id in removable:
            if self._evict_checkpoint(cp_id):
                removed += 1
        pinned = any(cp.owner == owner for cp in self.checkpoints.values())
        pages = any(page.owner == owner for page in self.pages.values())
        if not pinned and not pages:
            self.pending_purge.discard(owner)
        return removed

    def purge_cache_user(self, owner: int) -> int:
        self.pending_purge.add(owner)
        return self._reclaim_purged_owner(owner)

    # ---- accounting snapshots -------------------------------------------
    def cache_bytes_total(self) -> int:
        return sum(self.cache_owner_bytes.values())

    def kv_used(self) -> int:
        return self.admission_bytes() + self.cache_bytes_total()

    def snapshot(self) -> dict[str, Any]:
        return {
            "running_actual": self.running_actual(),
            "running_reported": self.reported_running,
            "admission_units": self.running_actual(),
            "admission_bytes": self.admission_bytes(),
            "cache_bytes": self.cache_bytes_total(),
            "kv_used": self.kv_used(),
            "parked_count": len(self.parked),
            "checkpoint_count": len(self.checkpoints),
            "page_count": len(self.pages),
            "cache_owner_bytes": dict(sorted(self.cache_owner_bytes.items())),
            "pending_purge": sorted(self.pending_purge),
            "violations": list(self.violations),
        }

    def worker_leak(self) -> dict[str, Any]:
        leases = self.unreleased_leases()
        return {
            "unreleased_leases": len(leases),
            "unreleased_admission_bytes": len(leases) * ACTIVE_SEQ_STATE_BYTES,
            "unreleased_owners": [lease.owner for lease in leases],
            "reported_running": self.reported_running,
            "running_actual": self.running_actual(),
            "counter_mismatch": self.reported_running != self.running_actual(),
        }


def tokens(start: int, count: int) -> list[int]:
    return [start + index for index in range(count)]


def d275_turn1_tokens() -> list[int]:
    # D275 T1: 764 prompt tokens 7000..7763 plus 4 mock emitted tokens 1000..1003.
    return tokens(7000, 764) + [1000, 1001, 1002, 1003]


def d275_turn2_prefix_tokens() -> list[int]:
    # D275 turn2 prompt begins with checkpoint_tokens = 7000..7767.
    return tokens(7000, 768)


def scenario_control_fixture_order() -> dict[str, Any]:
    cal = OwnershipCalendar()
    t1 = cal.submit_lease(9)
    cal.complete_active(t1, "sess9", d275_turn1_tokens())
    after_t1_park = cal.snapshot()
    assert after_t1_park["running_actual"] == 1
    assert after_t1_park["admission_bytes"] == ACTIVE_SEQ_STATE_BYTES

    for user in range(20, 28):
        lease = cal.submit_lease(user)
        cal.complete_active(lease)
    after_cohort = cal.snapshot()
    assert after_cohort["running_actual"] == 1
    assert after_cohort["admission_bytes"] == ACTIVE_SEQ_STATE_BYTES
    assert after_cohort["cache_bytes"] == 0

    cp = cal.insert_checkpoint(9, 768)
    after_checkpoint = cal.snapshot()
    assert after_checkpoint["kv_used"] == ACTIVE_SEQ_STATE_BYTES + D275_FIXTURE_DELTA
    assert after_checkpoint["cache_bytes"] == D275_FIXTURE_DELTA

    purge_returns: dict[str, int] = {}
    before_purge = cal.snapshot()
    for user in range(20, 28):
        purge_returns[str(user)] = cal.purge_user(user)
    purge_returns["30"] = cal.purge_user(30)
    assert all(value == 0 for value in purge_returns.values())
    purge_returns["9"] = cal.purge_user(9)
    assert purge_returns["9"] == 1

    after_scheduler_purge = cal.snapshot()
    assert after_scheduler_purge["running_actual"] == 0
    assert after_scheduler_purge["admission_bytes"] == 0
    assert after_scheduler_purge["cache_bytes"] == D275_FIXTURE_DELTA
    assert after_scheduler_purge["kv_used"] == 3_413_422
    assert cal.worker_leak()["unreleased_leases"] == 0

    released, err = cal.release_checkpoint(9, cp)
    assert released is False and err is None
    kv_after_control_release = cal.snapshot()["kv_used"]
    assert kv_after_control_release == 3_413_422

    cache_purged = cal.purge_cache_user(9)
    assert cache_purged == 1
    after_cache_purge = cal.snapshot()
    assert after_cache_purge["kv_used"] == 0
    assert after_cache_purge["checkpoint_count"] == 0
    assert after_cache_purge["page_count"] == 0
    assert cal.worker_leak()["unreleased_leases"] == 0
    return {
        "after_t1_park": after_t1_park,
        "after_cohort": after_cohort,
        "after_checkpoint": after_checkpoint,
        "before_scheduler_purge": before_purge,
        "purge_returns": purge_returns,
        "after_scheduler_purge": after_scheduler_purge,
        "release_checkpoint_before_cache_purge": {
            "released": released,
            "error": err,
            "kv_used": kv_after_control_release,
        },
        "cache_purged": cache_purged,
        "after_cache_purge": after_cache_purge,
        "worker_leak": cal.worker_leak(),
    }


def scenario_refused_fixture_stale_checkpoint() -> dict[str, Any]:
    cal = OwnershipCalendar()
    t1 = cal.submit_lease(9)
    cal.complete_active(t1, "sess9", d275_turn1_tokens())
    cp = cal.insert_checkpoint(9, 768)
    assert cal.acquire_prefix(9, cp) == 1
    # Scheduler max_seqs=9 refuses returning R before backend admission.
    before_purge = cal.snapshot()
    assert before_purge["running_actual"] == 1
    assert before_purge["cache_owner_bytes"][9] == D275_FIXTURE_DELTA
    purge_9 = cal.purge_user(9)
    assert purge_9 == 1
    after_scheduler_purge = cal.snapshot()
    assert after_scheduler_purge["running_actual"] == 0
    assert after_scheduler_purge["kv_used"] == 3_413_422
    assert cal.checkpoints[cp].refcount == 1  # stale fixture handle still held

    released, err = cal.release_checkpoint(9, cp)
    assert released is True and err is None
    assert cal.snapshot()["kv_used"] == 3_413_422  # cached, not evicted yet
    cache_purged = cal.purge_cache_user(9)
    assert cache_purged == 1
    after_cache_purge = cal.snapshot()
    assert after_cache_purge["kv_used"] == 0
    return {
        "before_scheduler_purge": before_purge,
        "purge_9": purge_9,
        "after_scheduler_purge": after_scheduler_purge,
        "checkpoint_refcount_after_scheduler_purge": 1,
        "release_checkpoint_after_measurement": {
            "released": released,
            "error": err,
            "kv_used": after_scheduler_purge["kv_used"],
        },
        "cache_purged": cache_purged,
        "after_cache_purge": after_cache_purge,
    }


def scenario_cancel_returning_fixture_order() -> dict[str, Any]:
    cal = OwnershipCalendar()
    t1 = cal.submit_lease(9)
    cal.complete_active(t1, "sess9", d275_turn1_tokens())
    cp = cal.insert_checkpoint(9, 768)
    assert cal.acquire_prefix(9, cp) == 1
    r_lease = cal.submit_lease(9)
    # Cancel is observed before session parked-match in admit_pending.
    cal.cancel_before_admission(r_lease)
    # Completion callback releases the fixture checkpoint refcount to zero,
    # but the cached checkpoint still reserves its bytes until cache purge.
    released, err = cal.release_checkpoint(9, cp)
    assert released is True and err is None
    before_purge = cal.snapshot()
    assert before_purge["running_actual"] == 1  # T1 still parked
    assert before_purge["kv_used"] == ACTIVE_SEQ_STATE_BYTES + D275_FIXTURE_DELTA
    purge_9 = cal.purge_user(9)
    assert purge_9 == 1
    after_scheduler_purge = cal.snapshot()
    assert after_scheduler_purge["running_actual"] == 0
    assert after_scheduler_purge["kv_used"] == 3_413_422
    cache_purged = cal.purge_cache_user(9)
    assert cache_purged == 1
    after_cache_purge = cal.snapshot()
    assert after_cache_purge["kv_used"] == 0
    return {
        "before_scheduler_purge": before_purge,
        "purge_9": purge_9,
        "after_scheduler_purge": after_scheduler_purge,
        "cache_purged": cache_purged,
        "after_cache_purge": after_cache_purge,
    }


def scenario_returning_session_identity() -> dict[str, Any]:
    cal = OwnershipCalendar()
    t1 = cal.submit_lease(9)
    cal.complete_active(t1, "sess9", d275_turn1_tokens())
    cp = cal.insert_checkpoint(9, 768)
    assert cal.acquire_prefix(9, cp) == 1
    outcome, parked = cal.admit_returning(9, "sess9", d275_turn2_prefix_tokens())
    assert outcome == "mismatch_fresh" and parked is not None
    assert parked.committed_tokens[-4:] == (1000, 1001, 1002, 1003)
    assert tuple(d275_turn2_prefix_tokens()[-4:]) == (7764, 7765, 7766, 7767)
    # Parked T1 lease was dropped on mismatch; fresh R lease is still active.
    after_admit = cal.snapshot()
    assert after_admit["running_actual"] == 1
    assert after_admit["parked_count"] == 0
    assert after_admit["admission_bytes"] == ACTIVE_SEQ_STATE_BYTES
    # Fresh R completes after its prefix-attached prompt; callback drops cp ref.
    (fresh_lease_id,) = tuple(cal.active_leases)
    cal.complete_active(fresh_lease_id)
    released, err = cal.release_checkpoint(9, cp)
    assert released is True and err is None
    after_r_complete = cal.snapshot()
    assert after_r_complete["running_actual"] == 0
    assert after_r_complete["kv_used"] == 3_413_422
    purge_9 = cal.purge_user(9)
    assert purge_9 == 0  # no parked entry remains after mismatch drop
    cache_purged = cal.purge_cache_user(9)
    assert cache_purged == 1
    assert cal.snapshot()["kv_used"] == 0
    return {
        "outcome": outcome,
        "parked_tail": list(parked.committed_tokens[-4:]),
        "turn2_prefix_tail": d275_turn2_prefix_tokens()[-4:],
        "after_admit": after_admit,
        "after_r_complete": after_r_complete,
        "purge_9": purge_9,
        "cache_purged": cache_purged,
        "after_cleanup": cal.snapshot(),
    }


def scenario_stale_checkpoint_cleanup_reuse() -> dict[str, Any]:
    cal = OwnershipCalendar()
    cp1 = cal.insert_checkpoint(9, 768)
    assert cal.acquire_prefix(9, cp1) == 1
    assert cal.snapshot()["kv_used"] == D275_FIXTURE_DELTA
    purge_while_held = cal.purge_cache_user(9)
    assert purge_while_held == 0
    while_held = cal.snapshot()
    assert while_held["kv_used"] == D275_FIXTURE_DELTA
    assert while_held["checkpoint_count"] == 1
    assert while_held["page_count"] == 6
    assert while_held["pending_purge"] == [9]
    assert cal.checkpoints[cp1].refcount == 1

    released, err = cal.release_checkpoint(9, cp1)
    assert released is True and err is None
    after_release = cal.snapshot()
    assert after_release["kv_used"] == 0
    assert after_release["checkpoint_count"] == 0
    assert after_release["page_count"] == 0
    assert after_release["pending_purge"] == []
    stale_release, stale_err = cal.release_checkpoint(9, cp1)
    assert stale_release is False and stale_err == "PageNotFound"

    cp2 = cal.insert_checkpoint(9, 768)
    assert cp2 != cp1
    assert cal.acquire_prefix(9, cp2) == 1
    released2, err2 = cal.release_checkpoint(9, cp2)
    assert released2 is True and err2 is None
    assert cal.snapshot()["kv_used"] == D275_FIXTURE_DELTA
    purged2 = cal.purge_cache_user(9)
    assert purged2 == 1
    after_reuse_cleanup = cal.snapshot()
    assert after_reuse_cleanup["kv_used"] == 0
    return {
        "cp1": cp1,
        "purge_while_held": purge_while_held,
        "while_held": while_held,
        "release_while_pending": {"released": released, "error": err},
        "after_release": after_release,
        "stale_release_after_cleanup": {"released": stale_release, "error": stale_err},
        "reuse_cp2": cp2,
        "reuse_release": {"released": released2, "error": err2},
        "reuse_purge": purged2,
        "after_reuse_cleanup": after_reuse_cleanup,
    }


def scenario_closed_and_broken_admission() -> dict[str, Any]:
    closed_cal = OwnershipCalendar()
    closed = closed_cal.closed_admission(9)
    assert closed["after"]["running_actual"] == 0
    assert closed["after"]["kv_used"] == 0
    assert closed_cal.worker_leak()["unreleased_leases"] == 0

    broken_cal = OwnershipCalendar()
    broken = broken_cal.broken_admission(9)
    assert broken["after_first"]["running_actual"] == 0
    assert broken["after_first"]["kv_used"] == 0
    assert broken["after_second"]["running_actual"] == 0
    assert broken["after_second"]["kv_used"] == 0
    assert broken_cal.worker_leak()["unreleased_leases"] == 0
    return {"closed": closed, "broken": broken}


def run_baseline() -> dict[str, Any]:
    scenarios = {
        "d275_control_fixture_order": scenario_control_fixture_order(),
        "d275_refused_fixture_stale_checkpoint": scenario_refused_fixture_stale_checkpoint(),
        "d275_cancel_returning_fixture_order": scenario_cancel_returning_fixture_order(),
        "d275_returning_session_identity": scenario_returning_session_identity(),
        "stale_checkpoint_cleanup_reuse": scenario_stale_checkpoint_cleanup_reuse(),
        "closed_and_broken_admission": scenario_closed_and_broken_admission(),
    }
    return scenarios


def mutation_worker_purge_leak() -> dict[str, Any]:
    cal = OwnershipCalendar(mutation="worker_purge_leak")
    t1 = cal.submit_lease(9)
    cal.complete_active(t1, "sess9", d275_turn1_tokens())
    cp = cal.insert_checkpoint(9, 768)
    cal.purge_user(9)
    snapshot = cal.snapshot()
    leak = cal.worker_leak()
    detected = leak["unreleased_leases"] == 1 and leak["unreleased_admission_bytes"] == ACTIVE_SEQ_STATE_BYTES
    return {
        "mutation": "worker_purge_leak",
        "detected": detected,
        "snapshot": snapshot,
        "worker_leak": leak,
        "checkpoint_id": cp,
        "checkpoint_owner_unreleased_bytes": cal.cache_owner_bytes.get(9, 0),
        "note": "parked entry dropped without releasing its AdmissionLease",
    }


def mutation_counter_reset() -> dict[str, Any]:
    cal = OwnershipCalendar(mutation="counter_reset")
    t1 = cal.submit_lease(9)
    cal.complete_active(t1, "sess9", d275_turn1_tokens())
    cal.purge_user(9)
    leak = cal.worker_leak()
    detected = leak["unreleased_leases"] == 1 and leak["counter_mismatch"]
    return {
        "mutation": "counter_reset",
        "detected": detected,
        "snapshot": cal.snapshot(),
        "worker_leak": leak,
        "note": "published running counter reset to 0 while lease is still held",
    }


def mutation_stale_checkpoint_ignored() -> dict[str, Any]:
    cal = OwnershipCalendar(mutation="stale_checkpoint_ignored")
    cp = cal.insert_checkpoint(9, 768)
    cal.acquire_prefix(9, cp)
    purged = cal.purge_cache_user(9)
    after_purge = cal.snapshot()
    released, err = cal.release_checkpoint(9, cp)
    detected = bool(after_purge["violations"]) and err == "PageNotFound"
    return {
        "mutation": "stale_checkpoint_ignored",
        "detected": detected,
        "purge_removed_with_live_refcount": purged,
        "after_purge": after_purge,
        "late_release": {"released": released, "error": err},
        "note": "purge ignored refcount>0 and orphaned the live checkpoint handle",
    }


def main() -> int:
    baseline = run_baseline()
    mutations = {
        "worker_purge_leak": mutation_worker_purge_leak(),
        "counter_reset": mutation_counter_reset(),
        "stale_checkpoint_ignored": mutation_stale_checkpoint_ignored(),
    }
    print("D287 source-derived ownership calendar")
    print(
        "UNITS "
        + json.dumps(
            {
                "ACTIVE_WINDOW_RING_BYTES": ACTIVE_WINDOW_RING_BYTES,
                "COMPRESSOR_STATE_BYTES": COMPRESSOR_STATE_BYTES,
                "ACTIVE_SEQ_STATE_BYTES": ACTIVE_SEQ_STATE_BYTES,
                "CHECKPOINT_BYTES": CHECKPOINT_BYTES,
                "PAGE_TOKENS": PAGE_TOKENS,
                "PAGE_PAYLOAD_BYTES": PAGE_PAYLOAD_BYTES,
                "CHECKPOINT_768_PAGES": CHECKPOINT_768_PAGES,
                "CHECKPOINT_768_BYTES": CHECKPOINT_768_BYTES,
                "D275_FIXTURE_DELTA": D275_FIXTURE_DELTA,
            },
            sort_keys=True,
        )
    )
    for name, result in baseline.items():
        print(f"BASELINE {name} status=OK")
        print(f"  {json.dumps(result, sort_keys=True)}")
    for name, result in mutations.items():
        print(
            f"MUTATION {name} status={'DETECTED' if result['detected'] else 'MISSED'}"
        )
        print(f"  {json.dumps(result, sort_keys=True)}")
    if not all(result["detected"] for result in mutations.values()):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
