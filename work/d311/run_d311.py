#!/usr/bin/env python3
"""D311 executable event-model study: D301 deferral starvation under replenishment."""

from __future__ import annotations

import d311_model as d


def ok(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def outcome(m: d.Model, label: str) -> dict:
    o = m.outcome(label)
    ok(o is not None, f"missing outcome {label}")
    return o


def check_invariants(m: d.Model, tag: str, *, allow_deadline: bool = False,
                     allow_errors: bool = False) -> None:
    bad = m.lease_violations()
    ok(not bad, f"{tag}: lease violations {bad}")
    for a in m.admissions:
        ok(a["progress_at_batch"] == a["submit_batch"],
           f"{tag}: admission deadline reset {a}")
    for o in m.outcomes:
        if o["progress_at_batch"] is not None:
            ok(o["progress_at_batch"] == o["submit_batch"],
               f"{tag}: outcome deadline reset {o}")
    if not allow_deadline:
        ok(not m.deadline_events, f"{tag}: deadline events {m.deadline_events}")
        ok(not any(o["kind"] == "deadline" for o in m.outcomes),
           f"{tag}: deadline outcome")
    if not allow_errors:
        ok(not m.client_refusals, f"{tag}: client refusals {m.client_refusals}")
        ok(not any(o["kind"] in ("rejected", "unavailable") for o in m.outcomes),
           f"{tag}: rejected/unavailable outcome")


def purge_check(m: d.Model, tag: str) -> None:
    m.purge_user(9)
    ok(m.running == 0, f"{tag}: running after purge {m.running}")
    ok(m.kv_used == 0, f"{tag}: kv after purge {m.kv_used}")
    ok(not m.lease_violations(), f"{tag}: lease violations after purge")


def finish(m: d.Model, tag: str, *, allow_deadline: bool = False,
           allow_errors: bool = False) -> None:
    m.policy = None
    m.expected = None
    m.run(max_iters=2_000_000)
    ok(m.stop_reason in (None, "idle", "broken") or m.closed,
       f"{tag}: stop reason {m.stop_reason} batches {m.batches}")
    uncompleted = [j.logical for j in m.jobs_submitted if j.logical not in m.outcome_ids]
    ok(not uncompleted, f"{tag}: uncompleted {uncompleted[:8]}")
    check_invariants(m, tag, allow_deadline=allow_deadline, allow_errors=allow_errors)
    purge_check(m, tag)


def cancel_count(m: d.Model, seq_id: int) -> int:
    return sum(1 for _, sid in m.cancels if sid == seq_id)


def make_sustained_policy(limit: int, *, seed_batch: int | None = None,
                          target0: str | None = None, n0: int = 0,
                          allow_cancel: bool = True,
                          trigger_offset: int = 204_800,
                          decode_jump: bool = False):
    state = {"n": n0, "target": target0, "cancels": 0, "triggers": 0,
             "skulks": 0, "last_submit_batch": None}

    def submit_next(m: d.Model) -> None:
        state["n"] += 1
        label = f"D{state['n']}"
        m.submit_during_step(d.JobSpec(
            label, "replenishment_cold", 1000 + state["n"], d.COLD,
            m.cold_max_tokens, policy_trigger=True))
        state["target"] = label
        state["triggers"] += 1
        state["last_submit_batch"] = m.batches

    def policy(m: d.Model, step: dict) -> None:
        if state["n"] >= limit:
            m.policy = None
            return
        if seed_batch is not None and step["batch"] == seed_batch and state["n"] == 0:
            submit_next(m)
        if state["n"] >= limit:
            m.policy = None
            return
        if state["target"] is None:
            return
        target = next((s for s in m.active
                       if s.logical == state["target"] and s.terminal is None), None)
        if target is None or target.job.triggered or target.deferred:
            return
        if target.offset < trigger_offset or target.offset >= target.total:
            return
        if len(m.active) >= m.max_batch_seqs:
            if not allow_cancel:
                return
            held = [s for s in m.active
                    if (not s.deferred) and (not s.prefill_done)
                    and s.terminal is None and s.offset >= s.total
                    and s.id != target.id]
            if not held:
                state["skulks"] += 1
                return
            victim = min(held, key=lambda s: s.id)
            victim.job.cancel = True
            state["cancels"] += 1
        target.job.triggered = True
        submit_next(m)
        if state["n"] >= limit:
            m.policy = None

    policy.decode_jump = decode_jump  # type: ignore[attr-defined]
    return policy, state


def add_cap8_prequeue(m: d.Model) -> None:
    arr = m.arrivals_at.get(803, [])
    ds = [d.JobSpec(f"D{k}", "replenishment_cold", 1000 + k, d.COLD,
                    m.cold_max_tokens, policy_trigger=True) for k in range(1, 8)]
    m.arrivals_at[803] = ds + arr


def is_parked_lease_live(m: d.Model, label: str) -> bool:
    return any(les.label == label and not les.released for les in m.all_leases)


def active_lease_live(m: d.Model, logical: str) -> bool:
    s = next((x for x in m.active if x.logical == logical), None)
    return s is not None and s.job.lease is not None and not s.job.lease.released


# ---------------------------------------------------------------------------
def controls() -> None:
    print("== CONTROLS ==")
    # H+MB8 unchanged baseline: D288 real compiled anchors 809, 881, None/815.
    m = d.Model(name="none-default64", defer_mode="none", max_batch_seqs=64,
                cold_max_tokens=2, returning="mismatch").setup().run()
    check_invariants(m, "none-default64", allow_deadline=True)
    ok(outcome(m, "C8")["kind"] == "deadline", "none default64 cold8 deadline")
    ok(outcome(m, "R")["done_batch"] == 816 and outcome(m, "R")["seq_id"] == 10,
       "none default64 R 816 seq10")
    print("H+MB8 default64 mismatch:",
          d.summarize(m, [f"C{i}" for i in range(1, 9)] + ["T1", "R"]),
          f"batches={m.batches} deadlines={len(m.deadline_events)}")
    purge_check(m, "none-default64")

    m = d.Model(name="none-cap8", defer_mode="none", max_batch_seqs=8,
                cold_max_tokens=2, returning="mismatch").setup().run()
    check_invariants(m, "none-cap8", allow_deadline=True)
    ok(outcome(m, "R")["done_batch"] == 809 and outcome(m, "R")["seq_id"] == 10,
       "none cap8 R 809 seq10")
    print("H+MB8 capacity8 mismatch:",
          d.summarize(m, [f"C{i}" for i in range(1, 9)] + ["T1", "R"]),
          f"batches={m.batches} deadlines={len(m.deadline_events)}")
    purge_check(m, "none-cap8")

    m = d.Model(name="none-nonprefix", defer_mode="none", max_batch_seqs=64,
                cold_max_tokens=2, returning="mismatch",
                newcomer_len=1024).setup().run()
    check_invariants(m, "none-nonprefix", allow_deadline=True)
    ok(outcome(m, "N")["done_batch"] == 881 and outcome(m, "N")["seq_id"] == 11,
       "none nonprefix N 881 seq11")
    ok(outcome(m, "C8")["kind"] == "deadline", "none nonprefix cold8 deadline")
    print("H+MB8 default64 nonprefix:",
          d.summarize(m, ["C8", "R", "N"]),
          f"batches={m.batches} deadlines={len(m.deadline_events)}")
    purge_check(m, "none-nonprefix")

    m = d.Model(name="none-8192", defer_mode="none", max_batch_seqs=64,
                cold_max_tokens=8192, returning="mismatch").setup().run()
    check_invariants(m, "none-8192", allow_deadline=True)
    ok(outcome(m, "C8")["kind"] == "deadline", "none 8192 cold8 deadline")
    ok(outcome(m, "R")["seq_id"] == 10 and outcome(m, "R")["first_visible"] == 815,
       "none 8192 R seq10 vis815")
    ok(m.outcome("T1") is not None and not any(
        o["seq_id"] == 1 and o["first_visible"] is not None and o["first_visible"] >= 804
        for o in m.outcomes), "none 8192 seq1 no post-804 visible")
    print("H+MB8 default64 8192gen:",
          d.summarize(m, ["C8", "R"]),
          f"R_seq10_vis=815 seq1_post804_visible=None batches={m.batches}")
    purge_check(m, "none-8192")

    # D301 active 11-case control set (source/D301 report/Rust rows).
    # 1. default64 mismatch.
    m = d.Model(name="d301-default64", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=2, returning="mismatch").setup().run()
    ok(m.closed, "d301 default64 closed")
    check_invariants(m, "d301-default64")
    for i in range(1, 9):
        o = outcome(m, f"C{i}")
        ok(o["kind"] == "length" and o["tokens"] == 2 and o["done_batch"] == 807,
           f"d301 default64 C{i} length2/807")
        ok(o["first_visible"] == 796 + i, f"d301 default64 C{i} vis")
    r = outcome(m, "R")
    ok(r["kind"] == "length" and r["tokens"] == 2 and r["done_batch"] == 817
       and r["first_visible"] == 816 and r["seq_id"] == 10, "d301 default64 R row")
    rg = next(g for g in m.grants if g["logical"] == "R")
    ok((rg["batch"], rg["pos"], rg["count"], rg["flags"]) == (806, 768, 16, 2),
       f"d301 default64 R grant {rg}")
    ok(cancel_count(m, 1) == 1 and m.batches == 817, "d301 default64 seq1 orphan/batches")
    print("D301 default64 mismatch:",
          d.summarize(m, [f"C{i}" for i in range(1, 9)] + ["R"]),
          f"R_grant=806/pos768/count16/flags2 orphan_seq1=1 batches=817")
    purge_check(m, "d301-default64")

    # 2. valid resume fixed prefix.
    m = d.Model(name="d301-fixed", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=2, returning="valid").setup().run()
    check_invariants(m, "d301-fixed")
    for i in range(1, 9):
        ok(outcome(m, f"C{i}")["done_batch"] == 806, f"d301 fixed C{i} done806")
    r = outcome(m, "R")
    ok((r["kind"], r["tokens"], r["done_batch"], r["first_visible"], r["seq_id"])
       == ("length", 2, 816, 815, 1), "d301 fixed R row")
    rg = next(g for g in m.grants if g["logical"] == "R")
    ok((rg["batch"], rg["pos"], rg["count"], rg["flags"]) == (805, 768, 16, 0),
       f"d301 fixed R grant {rg}")
    ok(cancel_count(m, 1) == 0 and m.batches == 816, "d301 fixed no seq1 cancel/batches")
    print("D301 fixed valid resume:",
          d.summarize(m, [f"C{i}" for i in range(1, 9)] + ["R"]),
          "R_grant=805/pos768/count16/flags0 seq1_cancel=0 batches=816")
    purge_check(m, "d301-fixed")

    # 3. nonprefix newcomer.
    m = d.Model(name="d301-nonprefix", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=2, returning="mismatch",
                newcomer_len=1024).setup().run()
    check_invariants(m, "d301-nonprefix")
    for i in range(1, 9):
        ok(outcome(m, f"C{i}")["done_batch"] == 807, "d301 nonprefix cold done807")
    ok(outcome(m, "R")["done_batch"] == 817 and outcome(m, "R")["first_visible"] == 816,
       "d301 nonprefix R 817/816")
    n = outcome(m, "N")
    ok((n["kind"], n["tokens"], n["done_batch"], n["first_visible"], n["seq_id"])
       == ("length", 2, 882, 880, 11), "d301 nonprefix N row")
    ng = next(g for g in m.grants if g["logical"] == "N")
    ok((ng["batch"], ng["pos"], ng["count"], ng["n_decode"]) == (817, 0, 16, 1),
       f"d301 nonprefix N grant {ng}")
    ok(m.batches == 882, "d301 nonprefix batches882")
    print("D301 nonprefix newcomer:",
          d.summarize(m, ["R", "N"]),
          "N_grant=817/pos0/count16/n_decode1 batches=882")
    purge_check(m, "d301-nonprefix")

    # 4. 8192-token default64.
    m = d.Model(name="d301-8192", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=8192, returning="mismatch").setup().run()
    check_invariants(m, "d301-8192")
    for i in range(1, 9):
        o = outcome(m, f"C{i}")
        ok((o["kind"], o["tokens"], o["done_batch"], o["first_visible"])
           == ("length", 8192, 8997, 796 + i), f"d301 8192 C{i} row")
    ok(outcome(m, "R")["done_batch"] == 817 and outcome(m, "R")["first_visible"] == 816,
       "d301 8192 R row")
    ok(m.batches == 8997, "d301 8192 batches8997")
    print("D301 default64 8192gen: all8 length/8192 done8997 first_visible=797..804;",
          d.summarize(m, ["R"]), "batches=8997")
    purge_check(m, "d301-8192")

    # 5. capacity8 mismatch.
    m = d.Model(name="d301-cap8", defer_mode="active", max_batch_seqs=8,
                cold_max_tokens=2, returning="mismatch").setup().run()
    check_invariants(m, "d301-cap8")
    for i in range(1, 9):
        ok(outcome(m, f"C{i}")["done_batch"] == 806, "d301 cap8 cold done806")
    r = outcome(m, "R")
    ok((r["done_batch"], r["first_visible"], r["seq_id"]) == (809, 807, 10),
       "d301 cap8 R row")
    print("D301 capacity8 mismatch:",
          d.summarize(m, [f"C{i}" for i in range(1, 9)] + ["R"]),
          f"batches={m.batches}")
    purge_check(m, "d301-cap8")

    # 6. capacity8 8192 + TTL wait.
    m = d.Model(name="d301-cap8-8192-ttl", defer_mode="active", max_batch_seqs=8,
                cold_max_tokens=8192, returning="valid", ttl_us=500, step_us=0,
                block_batches={900: 600}).setup().run()
    check_invariants(m, "d301-cap8-8192-ttl")
    for i in range(1, 9):
        o = outcome(m, f"C{i}")
        ok((o["tokens"], o["done_batch"], o["first_visible"])
           == (8192, 8997, 796 + i), f"d301 cap8 8192 TTL C{i}")
    r = outcome(m, "R")
    ok((r["done_batch"], r["first_visible"], r["seq_id"]) == (8999, 8998, 10),
       "d301 cap8 8192 TTL R")
    ok(len(m.expiries) == 1 and m.expiries[0]["batch"] == 900
       and m.expiries[0]["seq_id"] == 1, "d301 cap8 TTL expiry900")
    ok(cancel_count(m, 1) == 1 and m.orphan_steps == [902] and m.batches == 8999,
       "d301 cap8 TTL orphan902/batches8999")
    print("D301 capacity8 8192 TTL: cold done8997; R fresh seq10 vis8998 done8999;",
          "expiry@900 seq1; orphan_cancel@902; batches=8999")
    purge_check(m, "d301-cap8-8192-ttl")

    # 7. TTL pre-admission fixed prefix.
    m = d.Model(name="d301-ttl-pre", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=2, returning="valid", ttl_us=500, step_us=0,
                block_batches={803: 600}).setup().run()
    check_invariants(m, "d301-ttl-pre")
    ok(all(outcome(m, f"C{i}")["done_batch"] == 807 for i in range(1, 9)),
       "d301 ttl-pre cold done807")
    r = outcome(m, "R")
    ok((r["done_batch"], r["first_visible"], r["seq_id"]) == (817, 816, 10),
       "d301 ttl-pre R row")
    rg = next(g for g in m.grants if g["logical"] == "R")
    ok(rg["batch"] == 806 and cancel_count(m, 1) == 1 and m.batches == 817,
       "d301 ttl-pre firstgrant806/cancel1/batches817")
    ok(len(m.expiries) == 1 and m.expiries[0]["batch"] == 803, "d301 ttl-pre expiry803")
    print("D301 TTL pre-admit fixed: cold done807; R fresh seq10 vis816 done817;",
          "expiry@803; batches=817")
    purge_check(m, "d301-ttl-pre")

    # 8. TTL post-admission fixed prefix.
    m = d.Model(name="d301-ttl-post", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=2, returning="valid", ttl_us=500, step_us=0,
                block_batches={804: 600}).setup().run()
    check_invariants(m, "d301-ttl-post")
    ok(all(outcome(m, f"C{i}")["done_batch"] == 806 for i in range(1, 9)),
       "d301 ttl-post cold done806")
    r = outcome(m, "R")
    ok((r["done_batch"], r["first_visible"], r["seq_id"]) == (816, 815, 1),
       "d301 ttl-post R row")
    rg = next(g for g in m.grants if g["logical"] == "R")
    ok(rg["batch"] == 805 and not m.expiries and cancel_count(m, 1) == 0
       and m.batches == 816, "d301 ttl-post firstgrant805/noexpiry/batches816")
    print("D301 TTL post-admit fixed: cold done806; R resumes seq1 vis815 done816;",
          "expiry=0; batches=816")
    purge_check(m, "d301-ttl-post")

    # 9. cancel returning mismatched while deferred.
    m = d.Model(name="d301-cancel-r-mis", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=2, returning="mismatch",
                cancels_at={804: ["R"]}).setup().run()
    check_invariants(m, "d301-cancel-r-mis")
    r = outcome(m, "R")
    ok((r["kind"], r["tokens"], r["done_batch"], r["first_visible"])
       == ("cancel", 0, 805, None), "d301 cancel R mis row")
    ok(all(outcome(m, f"C{i}")["done_batch"] == 807 for i in range(1, 9))
       and cancel_count(m, 1) == 1 and m.batches == 807, "d301 cancel R mis cohort")
    print("D301 cancel R mismatch deferred: R cancel@805; cold done807;",
          "seq1_cancel=1; batches=807")
    purge_check(m, "d301-cancel-r-mis")

    # 10. cancel returning valid resumed while deferred.
    m = d.Model(name="d301-cancel-r-fix", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=2, returning="valid",
                cancels_at={804: ["R"]}).setup().run()
    check_invariants(m, "d301-cancel-r-fix")
    r = outcome(m, "R")
    ok((r["kind"], r["tokens"], r["done_batch"]) == ("cancel", 0, 805),
       "d301 cancel R fixed row")
    ok(all(outcome(m, f"C{i}")["done_batch"] == 806 for i in range(1, 9))
       and cancel_count(m, 1) == 1 and m.batches == 806, "d301 cancel R fixed cohort")
    print("D301 cancel valid-resume deferred: R cancel@805; cold done806;",
          "seq1_cancel=1; batches=806")
    purge_check(m, "d301-cancel-r-fix")

    # 11. cancel cohort while R deferred.
    m = d.Model(name="d301-cancel-cohort", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=2, returning="mismatch",
                cancels_at={804: [f"C{i}" for i in range(1, 9)]}).setup().run()
    check_invariants(m, "d301-cancel-cohort")
    for i in range(1, 9):
        o = outcome(m, f"C{i}")
        ok((o["kind"], o["tokens"], o["done_batch"]) == ("cancel", 0, 806),
           f"d301 cancel cohort C{i}")
    r = outcome(m, "R")
    ok((r["kind"], r["tokens"], r["done_batch"], r["first_visible"])
       == ("length", 2, 807, 806), "d301 cancel cohort R row")
    rg = next(g for g in m.grants if g["logical"] == "R")
    ok((rg["batch"], rg["count"], rg["flags"]) == (806, 164, 7),
       f"d301 cancel cohort R grant {rg}")
    ok(cancel_count(m, 1) == 1 and m.batches == 807, "d301 cancel cohort seq1/batches")
    print("D301 cancel cohort while R deferred: cold cancel@806; R vis806 done807;",
          "R_grant=806/rows164/flags7; batches=807")
    purge_check(m, "d301-cancel-cohort")

    # 12/13. fatal and nonfatal failure after deferral.
    m = d.Model(name="d301-fatal", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=2, returning="mismatch",
                fail_batches={804}, fail_fatal=True).setup().run()
    ok(m.broken and m.failed_steps == 1 and m.batches == 804, "d301 fatal flags")
    check_invariants(m, "d301-fatal", allow_errors=True)
    for i in range(1, 9):
        o = outcome(m, f"C{i}")
        ok((o["kind"], o["tokens"], o["done_batch"]) == ("rejected", 0, 804),
           f"d301 fatal C{i}")
    r = outcome(m, "R")
    ok((r["kind"], r["done_batch"]) == ("rejected", 804), "d301 fatal R")
    ok(outcome(m, "T1")["kind"] == "length", "d301 fatal T1")
    print("D301 fatal failure@804: all rejected@804; T1 length; failed=1;",
          f"broken={m.broken}; batches={m.batches}")
    purge_check(m, "d301-fatal")

    m = d.Model(name="d301-nonfatal", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=2, returning="mismatch",
                fail_batches={804}, fail_fatal=False).setup().run()
    ok((not m.broken) and m.failed_steps == 1, "d301 nonfatal flags")
    check_invariants(m, "d301-nonfatal", allow_errors=True)
    ok(all(outcome(m, f"C{i}")["kind"] == "rejected"
           and outcome(m, f"C{i}")["done_batch"] == 805 for i in range(1, 9)),
       "d301 nonfatal cold")
    r = outcome(m, "R")
    ok((r["kind"], r["done_batch"]) == ("rejected", 805), "d301 nonfatal R")
    ok(m.batches == 806, "d301 nonfatal batches806")
    print("D301 nonfatal failure@804: all rejected@805; broken=False; failed=1;",
          f"batches={m.batches}")
    purge_check(m, "d301-nonfatal")

    # Queue-only rival controls (preserve rejected alternative).
    for name, block, exp_batch in (("q-post", {804: 600}, 804),
                                   ("q-pre", {803: 600}, 803)):
        m = d.Model(name=name, defer_mode="queue", max_batch_seqs=64,
                    cold_max_tokens=2, returning="valid", ttl_us=500, step_us=0,
                    block_batches=block).setup().run()
        ok(m.closed, f"{name} closed")
        check_invariants(m, name)
        r = outcome(m, "R")
        ok((r["done_batch"], r["first_visible"], r["seq_id"]) == (817, 816, 10),
           f"{name} R row")
        ok(len(m.expiries) == 1 and m.expiries[0]["batch"] == exp_batch
           and m.batches == 817, f"{name} expiry/batches")
        print(f"Queue-only rival {name}: R fresh seq10 vis816 done817;",
              f"expiry@{exp_batch}; batches=817")
        purge_check(m, name)


# ---------------------------------------------------------------------------
def sustained_cutoff(cap: int, returning: str, G: int, *, short_tokens: int = 2) -> None:
    if cap == 64:
        pol, st = make_sustained_policy(limit=1000, seed_batch=803)
        m = d.Model(name=f"sustained-c64-{returning}-G{G}-S{short_tokens}",
                    defer_mode="active", max_batch_seqs=64,
                    cold_max_tokens=G, returning=returning,
                    short_max_tokens=short_tokens, policy=pol).setup()
        stage1 = 12_000
    else:
        pol, st = make_sustained_policy(limit=1000, target0="D7", n0=7,
                                        decode_jump=True)
        m = d.Model(name=f"sustained-c8-{returning}-G{G}-S{short_tokens}",
                    defer_mode="active", max_batch_seqs=8,
                    cold_max_tokens=G, returning=returning,
                    short_max_tokens=short_tokens, policy=pol).setup()
        add_cap8_prequeue(m)
        stage1 = G + 12_000
    m.expected = None
    m.run(stop_batch=stage1, max_iters=2_000_000)
    ok(m.batches >= stage1, f"sustained cap{cap} stage1 reached")
    ok(m.outcome("R") is None, f"sustained cap{cap} R not completed at cutoff")
    ok(any(s.logical == "R" and s.deferred for s in m.active),
       f"sustained cap{cap} R deferred at stage1")
    check_invariants(m, f"sustained-cap{cap}-stage1")
    ok(active_lease_live(m, "R"), f"sustained cap{cap} R lease live")
    r_seq = next(s for s in m.active if s.logical == "R")
    ok(r_seq.progress_at_batch == 803, f"sustained cap{cap} R progress anchor 803")
    ok(r_seq.first_visible is None, f"sustained cap{cap} R no first visible")
    cutoff = m.batches + 2000
    m.run(stop_batch=cutoff, max_iters=2_000_000)
    ok(any(s.logical == "R" and s.deferred for s in m.active),
       f"sustained cap{cap} R still deferred at cutoff")
    check_invariants(m, f"sustained-cap{cap}-cutoff")
    ok(m.outcome("R") is None, f"sustained cap{cap} R still pending at cutoff")
    ok(active_lease_live(m, "R"), f"sustained cap{cap} R lease still live")
    ok(not m.client_refusals and not m.deadline_events,
       f"sustained cap{cap} no refusals/deadlines")
    cancelled = sum(1 for o in m.outcomes if o["kind"] == "cancel")
    live_leases = sum(1 for les in m.all_leases if not les.released)
    ok(m.running == live_leases, f"sustained cap{cap} live lease count")
    cutoff_active = len(m.active)
    cutoff_deferred = m.live_deferred()
    cutoff_batches = m.batches
    cutoff_admit_wait = cutoff_batches - 803
    m.policy = None
    m.run(max_iters=2_000_000)
    r = outcome(m, "R")
    ok(r["kind"] == "length" and r["tokens"] == short_tokens,
       f"sustained cap{cap} R finish row {r}")
    ok(r["first_visible"] > cutoff_batches, f"sustained cap{cap} R visible after cutoff")
    ok(r["progress_at_batch"] == 803 and r["submit_batch"] == 803,
       f"sustained cap{cap} R progress anchor preserved")
    ok(not m.deadline_events and not m.client_refusals,
       f"sustained cap{cap} finish no deadlines/refusals")
    ok(not any(o["kind"] in ("rejected", "unavailable") for o in m.outcomes),
       f"sustained cap{cap} finish no rejected/unavailable")
    tail_vis = r["first_visible"] - cutoff_batches
    tail_done = r["done_batch"] - cutoff_batches
    check_invariants(m, f"sustained-cap{cap}-finish")
    purge_check(m, f"sustained-cap{cap}-finish")
    print(f"D301 sustained cap{cap} {returning} G={G} short_tokens={short_tokens}:",
          f"cutoff={cutoff_batches} wait_from_admit={cutoff_admit_wait}",
          f"active={cutoff_active} deferred={cutoff_deferred}",
          f"events canceled={cancelled}",
          f"R_visible=None@cutoff lease_live=True;",
          f"after_stop R_vis={r['first_visible']} R_done={r['done_batch']}",
          f"tail_vis={tail_vis} tail_done={tail_done} stages={st}")


# ---------------------------------------------------------------------------
def finite_table() -> None:
    print("== FINITE REPLACEMENT TAIL TABLE ==")
    for G in (2, 8192, 409600):
        for cap, ks in ((64, (1, 10, 55, 60, 100)), (8, (7, 10, 20, 50))):
            for K in ks:
                if cap == 64:
                    pol, st = make_sustained_policy(limit=K, seed_batch=803)
                    m = d.Model(name=f"fin-c64-G{G}-K{K}", defer_mode="active",
                                max_batch_seqs=64, cold_max_tokens=G,
                                returning="mismatch", policy=pol).setup()
                else:
                    pol, st = make_sustained_policy(limit=K, target0="D7", n0=7,
                                                    decode_jump=True)
                    m = d.Model(name=f"fin-c8-G{G}-K{K}", defer_mode="active",
                                max_batch_seqs=8, cold_max_tokens=G,
                                returning="mismatch", policy=pol).setup()
                    add_cap8_prequeue(m)
                m.expected = None
                m.run(max_iters=2_000_000)
                r = outcome(m, "R")
                ok(r["kind"] == "length" and r["tokens"] == 2,
                   f"finite cap{cap} G{G} K{K} R")
                check_invariants(m, f"finite-cap{cap}-G{G}-K{K}")
                last = st["last_submit_batch"]
                tail = None if last is None else r["first_visible"] - last
                live_leases = sum(1 for les in m.all_leases if not les.released)
                ok(m.running == live_leases, f"finite cap{cap} live leases")
                ok(m.outcome("R")["progress_at_batch"] == 803,
                   f"finite cap{cap} progress anchor")
                purge_check(m, f"finite-cap{cap}-G{G}-K{K}")
                print(f"cap{cap} G={G} K={K}: replacements={st['n']}",
                      f"explicit_cancels={st['cancels']} last_submit={last}",
                      f"R_vis={r['first_visible']} R_done={r['done_batch']}",
                      f"tail_after_last_vis={tail} batches={m.batches}",
                      f"refusals=0 deadlines=0")


# ---------------------------------------------------------------------------
def minimal_counterexample() -> None:
    print("== SHORTEST COUNTEREXAMPLE ==")
    for K in (0, 1, 2, 5, 61, 62):
        m = d.Model(name=f"min-K{K}", defer_mode="active", max_batch_seqs=64,
                    cold_max_tokens=2, initial_cold=2, turn1=False,
                    returning=None, newcomer_len=1, returning_at=0).setup()
        m.expected = None
        for k in range(1, K + 1):
            m.submit_job(d.Job(d.JobSpec(f"D{k}", "replenishment_cold",
                                         1000 + k, d.COLD, 2)), 0)
        m.run(max_iters=50_000)
        adm = [a for a in m.admissions if a["logical"] == "N"]
        ok(len(adm) == 1 and adm[0]["deferred"], f"min K{K} N deferred")
        ok(adm[0]["total"] == 1 and adm[0]["progress_at_batch"] == 0,
           f"min K{K} N row")
        n = outcome(m, "N")
        eff = min(K, 61)
        ok((n["first_visible"], n["done_batch"]) == (201 + 100 * eff, 203 + 100 * eff),
           f"min K{K} N ticks {n}")
        check_invariants(m, f"min-K{K}")
        purge_check(m, f"min-K{K}")
        print(f"minimal K={K}: 2 cold prompt=409600 + N prompt=1 max_tokens=2;",
              f"N_deferred_at_admit=True; N_vis={n['first_visible']}",
              f"N_done={n['done_batch']} batches={m.batches}",
              f"refusals=0 deadlines=0")

    pol, st = make_sustained_policy(limit=1000, seed_batch=1, decode_jump=False)
    m = d.Model(name="min-sustained", defer_mode="active", max_batch_seqs=64,
                cold_max_tokens=2, initial_cold=2, turn1=False,
                returning=None, newcomer_len=1, returning_at=0,
                policy=pol).setup()
    m.expected = None
    m.run(stop_batch=12_000, max_iters=2_000_000)
    ok(any(s.logical == "N" and s.deferred for s in m.active),
       "min sustained N deferred@12000")
    ok(m.outcome("N") is None, "min sustained N pending")
    ok(active_lease_live(m, "N"), "min sustained N lease live")
    ok(not m.deadline_events and not m.client_refusals,
       "min sustained no deadline/refusal")
    check_invariants(m, "min-sustained")
    cutoff = m.batches
    m.policy = None
    m.run(max_iters=2_000_000)
    n = outcome(m, "N")
    ok(n["kind"] == "length" and n["tokens"] == 2 and n["first_visible"] > cutoff,
       "min sustained finish N")
    check_invariants(m, "min-sustained-finish")
    purge_check(m, "min-sustained-finish")
    print(f"minimal sustained cutoff={cutoff}: active=2cold+N+replenishment,",
          f"N_deferred=True N_vis=None lease_live=True explicit_cancels={st['cancels']}",
          f"n={st['n']}; after_stop N_vis={n['first_visible']} N_done={n['done_batch']}",
          f"tail_vis={n['first_visible'] - cutoff} tail_done={n['done_batch'] - cutoff}")


# ---------------------------------------------------------------------------
def arrival_boundary() -> None:
    print("== ARRIVAL NEAR FINISH BOUNDARY (D301 default64 mismatch) ==")
    for b in (803, 804, 805, 806, 807, 808):
        m = d.Model(name=f"arr-{b}", defer_mode="active", max_batch_seqs=64,
                    cold_max_tokens=2, returning="mismatch").setup()
        m.expected = None
        m.arrivals_at.setdefault(b, []).append(
            d.JobSpec("D1", "replenishment_cold", 1000, d.COLD, 2))
        m.run(max_iters=5000)
        r = outcome(m, "R")
        d1 = outcome(m, "D1")
        check_invariants(m, f"arrival-{b}", allow_deadline=True)
        if b <= 805:
            ok((r["first_visible"], r["done_batch"]) == (916, 917)
               and d1["kind"] == "length", f"arrival {b} held row")
            ok(not m.deadline_events, f"arrival {b} no deadline")
        else:
            ok((r["first_visible"], r["done_batch"]) == (816, 817)
               and d1["kind"] == "deadline", f"arrival {b} late row")
        purge_check(m, f"arrival-{b}")
        print(f"arrival@{b}: R_vis={r['first_visible']} R_done={r['done_batch']}",
              f"D1={d1['kind']}/{d1['tokens']}@done{d1['done_batch']}",
              f"deadlines={len(m.deadline_events)} batches={m.batches}")

    # Strongest existing H+MB8 comparison under the same near-finish arrival.
    m = d.Model(name="none-arrival", defer_mode="none", max_batch_seqs=64,
                cold_max_tokens=2, returning="mismatch").setup()
    m.expected = None
    m.arrivals_at.setdefault(803, []).append(
        d.JobSpec("D1", "replenishment_cold", 1000, d.COLD, 2))
    m.run(max_iters=5000)
    r = outcome(m, "R")
    d1 = outcome(m, "D1")
    check_invariants(m, "none-arrival", allow_deadline=True)
    ok(r["first_visible"] <= 820 and outcome(m, "C8")["kind"] == "deadline",
       "none arrival row")
    print("H+MB8 arrival@803:", d.summarize(m, ["C8", "R", "D1"]),
          f"deadlines={[(x['logical'], x['batch']) for x in m.deadline_events]}",
          f"batches={m.batches}")
    purge_check(m, "none-arrival")


# ---------------------------------------------------------------------------
def cancellation_under_starvation() -> None:
    print("== CANCELLATION UNDER SUSTAINED STARVATION ==")
    for returning in ("mismatch", "valid"):
        pol, st = make_sustained_policy(limit=1000, seed_batch=803)
        m = d.Model(name=f"cancel-{returning}", defer_mode="active",
                    max_batch_seqs=64, cold_max_tokens=2,
                    returning=returning, cancels_at={1000: ["R"]},
                    policy=pol).setup()
        m.expected = None
        m.run(stop_batch=3000, max_iters=200000)
        r = outcome(m, "R")
        ok(r["kind"] == "cancel" and r["tokens"] == 0 and r["first_visible"] is None,
           f"cancel-{returning} R row")
        ok(r["progress_at_batch"] == 803, f"cancel-{returning} progress anchor")
        ok(not m.deadline_events and not m.client_refusals,
           f"cancel-{returning} no deadline/refusal")
        if returning == "valid":
            ok(cancel_count(m, 1) == 1, "cancel valid seq1 pending cancel")
        check_invariants(m, f"cancel-{returning}")
        r_lease_live = any(les.label == "lease-R" and not les.released
                           for les in m.all_leases)
        ok(not r_lease_live, f"cancel-{returning} R lease released")
        cutoff = m.batches
        m.policy = None
        m.run(max_iters=2_000_000)
        ok(not m.deadline_events and not m.client_refusals
           and not any(o["kind"] in ("rejected", "unavailable") for o in m.outcomes),
           f"cancel-{returning} finish clean")
        check_invariants(m, f"cancel-{returning}-finish")
        purge_check(m, f"cancel-{returning}-finish")
        print(f"cancel deferred R ({returning}) @1000: R=cancel@done{r['done_batch']}",
              f"first_visible=None seq1_cancel={cancel_count(m,1)}",
              f"cutoff={cutoff} explicit_cold_cancels={st['cancels']}",
              f"cluster_deadlines=0 refusals=0 leases_zero_after_purge=True")


# ---------------------------------------------------------------------------
def floor_audit() -> None:
    print("== LOGICAL ROLLING-WINDOW AUDIT (NOT ELAPSED; 400-BATCH SLOT) ==")
    for G in (8192, 409600):
        m = d.Model(name=f"long-N-G{G}", defer_mode="active", max_batch_seqs=64,
                    cold_max_tokens=2, turn1=True, returning=None,
                    newcomer_len=1024, short_max_tokens=G).setup()
        m.run(max_iters=1_000_000)
        n = outcome(m, "N")
        seq = m.seq_for("N")
        aud_commit = d.audit_floor(seq, include_completion=False)
        aud_done = d.audit_floor(seq, include_completion=True)
        ok(n["kind"] == "length" and n["tokens"] == G, f"long N G{G} outcome")
        ok(aud_commit["min"] == d.FLOOR and aud_commit["bad"] == 0,
           f"long N G{G} clean emission audit {aud_commit}")
        ok(aud_done["min"] == 399 and aud_done["bad"] > 0,
           f"long N G{G} final-silence logical 399 audit {aud_done}")
        check_invariants(m, f"long-N-G{G}")
        purge_check(m, f"long-N-G{G}")
        print(f"N long G={G} no external cancel: N_vis={n['first_visible']}",
              f"N_done={n['done_batch']} emit_min={aud_commit['min']}",
              f"emit_bad={aud_commit['bad']} done_window_min={aud_done['min']}",
              f"done_bad={aud_done['bad']} runs={seq.runs[:4]}")

        m = d.Model(name=f"long-N-G{G}-ttl", defer_mode="active",
                    max_batch_seqs=64, cold_max_tokens=2, turn1=True,
                    returning=None, newcomer_len=1024, short_max_tokens=G,
                    ttl_us=500, step_us=0, block_batches={1000: 600}).setup()
        m.run(max_iters=1_000_000)
        n = outcome(m, "N")
        seq = m.seq_for("N")
        aud_commit = d.audit_floor(seq, include_completion=False)
        aud_done = d.audit_floor(seq, include_completion=True)
        ok(n["kind"] == "length" and n["tokens"] == G, f"long N ttl G{G} outcome")
        ok(len(m.expiries) == 1 and m.expiries[0]["seq_id"] == 1
           and m.orphan_steps == [1002], f"ttl G{G} expiry/orphan")
        ok(aud_commit["min"] == 399 and aud_commit["bad"] > 0,
           f"long N ttl G{G} logical emission 399 audit {aud_commit}")
        ok(aud_done["min"] == 399 and aud_done["bad"] > 0,
           f"long N ttl G{G} logical completion 399 audit {aud_done}")
        check_invariants(m, f"long-N-G{G}-ttl")
        purge_check(m, f"long-N-G{G}-ttl")
        print(f"N long G={G} + orphan-cancel@1002: N_vis={n['first_visible']}",
              f"N_done={n['done_batch']} emit_min={aud_commit['min']}",
              f"emit_bad={aud_commit['bad']} done_min={aud_done['min']}",
              f"done_bad={aud_done['bad']} runs={seq.runs}")

    # Logical-audit caution on the untouched 8192 control itself.
    m = d.Model(name="audit-ctrl-8192", defer_mode="active",
                max_batch_seqs=64, cold_max_tokens=8192,
                returning="mismatch").setup().run()
    a1 = d.audit_floor(m.seq_for("C1"), include_completion=False)
    a8 = d.audit_floor(m.seq_for("C8"), include_completion=False)
    a1c = d.audit_floor(m.seq_for("C1"), include_completion=True)
    a8c = d.audit_floor(m.seq_for("C8"), include_completion=True)
    print(f"logical-audit caution on control 8192: C1_emit_min={a1['min']}",
          f"C8_emit_min={a8['min']} C1_done_min={a1c['min']}",
          f"C8_done_min={a8c['min']} (hold-gap artifact of logical",
          "400-batch convention; NOT an elapsed violation claim)")
    purge_check(m, "audit-ctrl-8192")


# ---------------------------------------------------------------------------
def strongest_existing_replenishment() -> None:
    print("== STRONGEST EXISTING H+MB8 UNDER REPLENISHMENT ==")
    for G in (2, 8192):
        m = d.Model(name=f"none-cap8-replenish-G{G}", defer_mode="none",
                    max_batch_seqs=8, cold_max_tokens=G,
                    returning="mismatch").setup()
        m.expected = None
        add_cap8_prequeue(m)
        m.policy = None
        # queue D1..D7 + R; fast-forward initial pure decode when full.
        m.run(max_iters=2_000_000)
        r = outcome(m, "R")
        deadlines = [o["id"] for o in m.outcomes if o["kind"] == "deadline"]
        ok(r["kind"] == "length" and len(deadlines) == 7,
           f"none cap8 replenish G{G} row")
        check_invariants(m, f"none-cap8-replenish-G{G}", allow_deadline=True)
        purge_check(m, f"none-cap8-replenish-G{G}")
        print(f"H+MB8 cap8 prequeued D1..D7+R G={G}:",
              f"R_vis={r['first_visible']} R_done={r['done_batch']}",
              f"deadlines={deadlines} batches={m.batches}")

    pol, st = make_sustained_policy(limit=1000, seed_batch=803)
    m = d.Model(name="none-c64-replenish", defer_mode="none",
                max_batch_seqs=64, cold_max_tokens=2,
                returning="mismatch", policy=pol).setup()
    m.expected = None
    m.run(max_iters=50_000)
    r = outcome(m, "R")
    deadlines = [o["id"] for o in m.outcomes if o["kind"] == "deadline"]
    ok(r["kind"] == "length" and r["first_visible"] <= 820 and deadlines,
       "none default64 replenish row")
    check_invariants(m, "none-c64-replenish", allow_deadline=True)
    purge_check(m, "none-c64-replenish")
    print(f"H+MB8 default64 replenishment: R_vis={r['first_visible']}",
          f"R_done={r['done_batch']} deadlines={deadlines}",
          f"n={st['n']} batches={m.batches}")


# ---------------------------------------------------------------------------
def main() -> int:
    print("D311 D301 starvation-freedom counterexample model")
    print(f"constants: COLD={d.COLD} SOLO={d.SOLO} MIN_CHUNK={d.MIN_CHUNK} "
          f"REQUEST_CHUNK=16 FLOOR={d.FLOOR} WINDOW_BATCHES={d.WINDOW_BATCHES}")
    controls()
    print("== D301 SUSTAINED REPLENISHMENT CUTOFFS ==")
    for returning in ("mismatch", "valid"):
        for G in (2, 8192, 409600):
            sustained_cutoff(64, returning, G)
            sustained_cutoff(8, returning, G)
    print("== SHORT-NEWCOMER LONG-GENERATION SUSTAINED CUTOFFS ==")
    for return_short in (8192, 409600):
        sustained_cutoff(64, "mismatch", 2, short_tokens=return_short)
        sustained_cutoff(8, "valid", 2, short_tokens=return_short)
    finite_table()
    minimal_counterexample()
    arrival_boundary()
    cancellation_under_starvation()
    floor_audit()
    strongest_existing_replenishment()
    print("D311 MODEL OK")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
