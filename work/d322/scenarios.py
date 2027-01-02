#!/usr/bin/env python3
"""D322 focused L2 scenarios built on the calibrated D301 integer model.

No wall clock, threads, Cargo, network or real payloads. Verifies the D301
baseline calibration first, then prints exact expected events for the D322
integrated Rust regression cases and the idle-clock poll schedule.
"""
from d301_model import Model, outcome, run_case


class SnapModel(Model):
    """D301 model with the lease count seen at each mock step entry."""

    def __init__(self, **kw):
        super().__init__(**kw)
        self.snapshots = {}

    def call_step(self, *args, **kwargs):
        before = self.running
        result = super().call_step(*args, **kwargs)
        self.snapshots[self.batches] = before
        return result


def snap_case(name, **kw):
    return SnapModel(name=name, **kw).setup_d275().run()

SLOTS = 256


def show(m):
    print(f"== {m.name} batches={m.batches} running={m.running} "
          f"expiries={len(m.expiries)} orphan_steps={m.orphan_steps}")
    print("   outcomes:", [(o["id"], o["kind"], o["tokens"], o["done_batch"],
                            o["seq_id"], o["first_grant"], o["parked"])
                           for o in m.outcomes])
    print("   expiries:", m.expiries)
    print("   cancels:", [(b, sid) for b, sid in m.cancels])
    print("   deferred admits:", [(e["logical"], e["seq_id"], e["resumed"])
                                  for e in m.events
                                  if e["event"] == "admit" and e.get("deferred")])
    print("   orphan flush:", [(e["batch"], e["seq_ids"]) for e in m.events
                               if e["event"] == "orphan_flush"])
    for logical in ("R", "N"):
        gs = [g for g in m.grants if g["logical"] == logical]
        if gs:
            print(f"   {logical} first grant:", gs[0])
    print("   cancel slots:", [(c[0], c[1]) for c in m.cancels])


def idle_schedule(ttl_us):
    """Mirror EngineWorker idle wait: timeout = min(ttl, 1s) per wait."""
    t = 0
    polls = []
    while True:
        timeout = min(ttl_us, 1_000_000)
        t += timeout
        due = t >= ttl_us
        polls.append((t, due, t - ttl_us))
        if due:
            return polls


def idle_orphan_flush(repair):
    """After the idle expiry queues the final orphan, active and parked are empty."""
    orphan = [(1, 4)]
    cancels = []
    if repair and orphan:
        cancels.extend(orphan)
        orphan.clear()
    # H waits None with orphan stranded; B21 guard loops and flushes once.
    return len(cancels), len(orphan)


def main():
    # Baseline calibration from D301 compiled/coordinator evidence.
    a = run_case("d288_default64", max_batch_seqs=64, cold_max_tokens=2,
                 returning=True, returning_max_tokens=2)
    assert outcome(a, "8")["kind"] == "deadline"
    assert outcome(a, "R")["done_batch"] == 816
    a_cap = run_case("d288_capacity8", max_batch_seqs=8, cold_max_tokens=2,
                     returning=True, returning_max_tokens=2)
    assert outcome(a_cap, "R")["done_batch"] == 809
    print("OK calibration: H+MB8 default64 R=816 cold8=deadline; capacity8 R=809")

    # 1. Idle clock poll schedule: TTL < 1s expires at first poll (due);
    # TTL > 1s misses the due deadline at the 1s poll and expires overdue at 2s.
    for ttl in (250_000, 1_100_000):
        polls = idle_schedule(ttl)
        print(f"idle ttl={ttl}us polls={polls}")
    assert idle_schedule(250_000) == [(250_000, True, 0)]
    assert idle_schedule(1_100_000) == [
        (1_000_000, False, -100_000),
        (2_000_000, True, 900_000),
    ]
    assert idle_orphan_flush(False) == (0, 1)
    assert idle_orphan_flush(True) == (1, 0)
    print("idle orphan flush: H=(0 cancel, 1 stranded), B21=(1 cancel, 0 stranded)")

    # 2. Held prefill reservation at final orphan expiry + same-tick R and N,
    #    with a stale active hold after admission.
    held = snap_case("d322_held_expiry_same_tick",
                     max_batch_seqs=64, cold_max_tokens=2,
                     returning=True, returning_max_tokens=2,
                     newcomer_len=1024, fixed_returning_prefix=True,
                     defer_mode="active", ttl_us=500_000, step_us=0,
                     block_batches={803: 900_000, 804: 600_000})
    show(held)
    assert all(outcome(held, str(i))["kind"] == "length" for i in range(1, 9))
    assert all(outcome(held, str(i))["tokens"] == 2 for i in range(1, 9))
    assert len(held.expiries) == 1
    assert held.expiries[0]["seq_id"] == 1 and held.expiries[0]["pos"] == 767
    assert outcome(held, "T1")["parked"] is True
    assert outcome(held, "R")["seq_id"] == 10
    assert outcome(held, "R")["kind"] == "length"
    assert outcome(held, "R")["tokens"] == 2
    assert outcome(held, "N")["seq_id"] == 11
    assert outcome(held, "N")["kind"] == "length"
    assert outcome(held, "N")["tokens"] == 2
    assert [(b, sid) for b, sid in held.cancels if sid == 1] == [(805, 1)]
    assert not any(o["kind"] == "deadline" for o in held.outcomes)
    assert held.running == 1  # R re-parks holding its lease until purge
    assert outcome(held, "R")["parked"] is True
    assert {b: held.snapshots[b] for b in (804, 805, 806, 808)} == {
        804: 10, 805: 10, 806: 10, 808: 2}

    # 3. Partial cancellation of the deferred short newcomer N at hold 804.
    canc = snap_case("d322_cancel_deferred_newcomer",
                     max_batch_seqs=64, cold_max_tokens=2,
                     returning=True, returning_max_tokens=2,
                     newcomer_len=1024, fixed_returning_prefix=True,
                     defer_mode="active", ttl_us=500_000, step_us=0,
                     block_batches={803: 900_000, 804: 600_000},
                     cancel_at_batch=804, cancel_logical="N")
    show(canc)
    assert outcome(canc, "N")["kind"] == "cancel"
    assert outcome(canc, "N")["tokens"] == 0
    assert all(outcome(canc, str(i))["kind"] == "length" for i in range(1, 9))
    assert outcome(canc, "R")["kind"] == "length"
    assert outcome(canc, "R")["seq_id"] == 10
    assert outcome(canc, "R")["tokens"] == 2
    assert len(canc.expiries) == 1
    assert not any(o["kind"] == "deadline" for o in canc.outcomes)
    assert canc.running == 1  # R re-parks holding its lease until purge
    assert outcome(canc, "R")["parked"] is True
    assert {b: canc.snapshots[b] for b in (804, 805, 806, 808)} == {
        804: 10, 805: 10, 806: 9, 808: 1}

    # 4. Not-due same-tick control: T1 retained and resumed seq 1, no orphan.
    notdue = snap_case("d322_not_due_same_tick_resume",
                       max_batch_seqs=64, cold_max_tokens=2,
                       returning=True, returning_max_tokens=2,
                       fixed_returning_prefix=True,
                       defer_mode="active", ttl_us=500_000, step_us=0,
                       block_batches={803: 100_000})
    show(notdue)
    assert len(notdue.expiries) == 0
    assert outcome(notdue, "R")["seq_id"] == 1
    assert outcome(notdue, "R")["kind"] == "length"
    assert outcome(notdue, "R")["tokens"] == 2
    assert not any(o["kind"] == "deadline" for o in notdue.outcomes)
    assert not any(sid == 1 for _, sid in notdue.cancels)
    assert notdue.running == 1  # R re-parks holding its lease until purge
    assert outcome(notdue, "R")["parked"] is True
    assert notdue.snapshots[805] == 9

    print("D322 SCENARIOS OK")


if __name__ == "__main__":
    main()
