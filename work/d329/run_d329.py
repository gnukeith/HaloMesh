#!/usr/bin/env python3
"""D329 executable study: finite wall-clock deferral lease, safe solo escape or
explicit refusal; compares H+MB8, D301 active defer, and D329 lease."""

from __future__ import annotations

import collections
import d329_model as d


def ok(cond: bool, msg: str) -> None:
    if not cond:
        raise AssertionError(msg)


def outcome(m: d.Model, label: str) -> dict:
    o = m.outcome(label)
    ok(o is not None, f"{m.name}: missing outcome {label}")
    return o


def cancel_count(m: d.Model, seq_id: int) -> int:
    return sum(1 for _, sid in m.cancels if sid == seq_id)


def check_invariants(m: d.Model, tag: str, *, allow_deadline: bool = False,
                     allow_refusal: bool = False, allow_errors: bool = False,
                     allow_client: bool = False) -> None:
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
    if not allow_refusal:
        ok(not m.lease_refusal_events,
           f"{tag}: lease refusals {m.lease_refusal_events}")
        ok(not any(o["kind"] == "lease_refused" for o in m.outcomes),
           f"{tag}: lease_refused outcome")
    if not allow_errors:
        ok(not any(o["kind"] in ("rejected", "unavailable") for o in m.outcomes),
           f"{tag}: rejected/unavailable outcome")
    if not allow_client:
        ok(not m.client_refusals, f"{tag}: client refusals {m.client_refusals}")


def purge_check(m: d.Model, tag: str) -> None:
    m.purge_user(9)
    ok(m.running == 0, f"{tag}: running after purge {m.running}")
    ok(m.kv_used == 0, f"{tag}: kv after purge {m.kv_used}")
    ok(not m.lease_violations(), f"{tag}: lease violations after purge")


def finish(m: d.Model, tag: str, *, allow_deadline: bool = False,
           allow_refusal: bool = False, allow_errors: bool = False,
           allow_client: bool = False) -> None:
    m.policy = None
    m.expected = None
    m.stop_reason = None
    m.run(max_iters=2_000_000)
    ok(m.stop_reason in (None, "idle", "broken") or m.closed,
       f"{tag}: stop reason {m.stop_reason} batches {m.batches}")
    uncompleted = [j.logical for j in m.jobs_submitted if j.logical not in m.outcome_ids]
    ok(not uncompleted, f"{tag}: uncompleted {uncompleted[:8]}")
    check_invariants(m, tag, allow_deadline=allow_deadline,
                     allow_refusal=allow_refusal, allow_errors=allow_errors,
                     allow_client=allow_client)
    purge_check(m, tag)


# ---------- D311-style replenishment policy ----------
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
        if target is None or target.job.triggered or target.deferred or target.escaped:
            return
        if target.offset < trigger_offset or target.offset >= target.total:
            return
        if len(m.active) >= m.max_batch_seqs:
            if not allow_cancel:
                return
            held = [s for s in m.active
                    if (not s.deferred) and (not s.escaped) and (not s.prefill_done)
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


def active_lease_live(m: d.Model, logical: str) -> bool:
    s = next((x for x in m.active if x.logical == logical), None)
    return s is not None and s.job.lease is not None and not s.job.lease.released


def fingerprint(m: d.Model) -> dict:
    return {
        "batches": m.batches,
        "outcomes": sorted(
            (o["id"], o["kind"], o["tokens"], o["done_batch"], o["first_visible"],
             o["first_grant"], o["seq_id"], o["parked"], o["progress_at_batch"])
            for o in m.outcomes),
        "grants": [(g["batch"], g["seq"], g["logical"], g["pos"], g["count"],
                    g["flags"], g["n_decode"], g["late"]) for g in m.grants],
        "cancels": list(m.cancels),
        "admissions": [(a["logical"], a["batch"], a["seq_id"], a["resumed"],
                        a["deferred"], a["total"], a["prefix_tokens"])
                       for a in m.admissions],
        "release_deferred": [(e["logical"], e["batch"], e["seq_id"])
                             for e in m.release_deferred_events],
    }


def stats(m: d.Model, labels: list[str] | None = None) -> dict:
    kinds = collections.Counter(o["kind"] for o in m.outcomes)
    labels = labels or []
    fv = {lb: m.outcome(lb) for lb in labels}
    idle_us = sum(w["to_us"] - w["from_us"] for w in m.idle_waits)
    return {
        "batches": m.batches,
        "now_us": m.now_us,
        "deadline": kinds["deadline"],
        "lease_refused": kinds["lease_refused"],
        "rejected": kinds["rejected"] + kinds["unavailable"],
        "capacity": len(m.client_refusals),
        "cancel": kinds["cancel"],
        "length_done": kinds["length"],
        "pending": len(m.jobs_submitted) - len(m.outcomes),
        "first_visible": {k: (v and v["first_visible"]) for k, v in fv.items()},
        "done": {k: (v and v["done_batch"]) for k, v in fv.items()},
        "kinds": {k: (v and v["kind"]) for k, v in fv.items()},
        "idle_waits": len(m.idle_waits),
        "idle_us": idle_us,
        "expiries": len(m.expiries),
        "escape": len(m.escape_events),
        "refusal": len(m.lease_refusal_events),
        "peak_active": m.peak_active,
        "peak_running": m.peak_running,
        "peak_kv": m.peak_kv,
        "peak_kv_mib": round(m.peak_kv / (1024 * 1024), 3),
        "cancel_slots": len(m.cancel_slots),
        "orphan_steps": list(m.orphan_steps),
    }


def collect_kinds(m: d.Model) -> dict:
    return dict(collections.Counter(o["kind"] for o in m.outcomes))


def fmt_stats(s: dict) -> str:
    fv = ",".join(f"{k}:{s['kinds'][k]}/{s['first_visible'][k]}/{s['done'][k]}"
                  for k in s["first_visible"])
    return (f"batches={s['batches']} fail(deadline={s['deadline']},refused={s['lease_refused']},"
            f"rej={s['rejected']},cap={s['capacity']}) stop={fv} "
            f"idle={s['idle_waits']}/{s['idle_us']}us exp={s['expiries']} "
            f"esc={s['escape']} ref={s['refusal']} peak(act={s['peak_active']},"
            f"run={s['peak_running']},kv={s['peak_kv_mib']}MiB) "
            f"cancel_slots={s['cancel_slots']} orphan={s['orphan_steps']}")


# ===========================================================================
def d301_preservation() -> None:
    print("== D301 13-CONTROL FINGERPRINT PRESERVED (active vs lease; no block) ==")
    fixtures = [
        ("default64-mis", dict(max_batch_seqs=64, cold_max_tokens=2, returning="mismatch")),
        ("default64-fix", dict(max_batch_seqs=64, cold_max_tokens=2, returning="valid")),
        ("default64-np", dict(max_batch_seqs=64, cold_max_tokens=2, returning="mismatch", newcomer_len=1024)),
        ("default64-8192", dict(max_batch_seqs=64, cold_max_tokens=8192, returning="mismatch")),
        ("cap8-mis", dict(max_batch_seqs=8, cold_max_tokens=2, returning="mismatch")),
        ("cap8-8192-ttl", dict(max_batch_seqs=8, cold_max_tokens=8192, returning="valid",
                               ttl_us=500, block_batches={900: 600})),
        ("ttl-pre", dict(max_batch_seqs=64, cold_max_tokens=2, returning="valid",
                         ttl_us=500, block_batches={803: 600})),
        ("ttl-post", dict(max_batch_seqs=64, cold_max_tokens=2, returning="valid",
                          ttl_us=500, block_batches={804: 600})),
        ("cancel-r-mis", dict(max_batch_seqs=64, cold_max_tokens=2, returning="mismatch",
                              cancels_at={804: ["R"]})),
        ("cancel-r-fix", dict(max_batch_seqs=64, cold_max_tokens=2, returning="valid",
                              cancels_at={804: ["R"]})),
        ("cancel-cohort", dict(max_batch_seqs=64, cold_max_tokens=2, returning="mismatch",
                               cancels_at={804: [f"C{i}" for i in range(1, 9)]})),
        ("fatal804", dict(max_batch_seqs=64, cold_max_tokens=2, returning="mismatch",
                          fail_batches={804}, fail_fatal=True)),
        ("nonfatal804", dict(max_batch_seqs=64, cold_max_tokens=2, returning="mismatch",
                             fail_batches={804}, fail_fatal=False)),
    ]
    for name, kw in fixtures:
        kw = dict(kw)
        block = kw.pop("block_batches", None)
        if block:
            kw["block_batches"] = block
        a = d.Model(name=f"{name}-active", defer_mode="active", **kw).setup().run(max_iters=100_000)
        b = d.Model(name=f"{name}-lease", defer_mode="lease", defer_lease_us=10**12,
                    **kw).setup().run(max_iters=100_000)
        ok(fingerprint(a) == fingerprint(b),
           f"D301 row changed for {name}: active={fingerprint(a)} lease={fingerprint(b)}")
    print("all 13 controls byte-equal between active and lease (no expiry/tie): "
          "default64 R816/817, cap8 R807/809, nonprefix N880/882, 8192 done8997")


# ===========================================================================
def sustained_table() -> None:
    print("== SUSTAINED REPLENISHMENT: 3 ARMS x cap8/64 x G2/8192/409600 ==")
    print("D329 wall lease=500000us; model step_us=25000 (D264 25ms engine step); "
          "policy triggers at offset>=204800; cutoff then stop & drain.")
    for cap, G in ((64, 2), (64, 8192), (64, 409600),
                   (8, 2), (8, 8192), (8, 409600)):
        cut = 2000 if cap == 64 else (15_000 if G == 2 else (15_000 if G == 8192 else 425_000))
        for arm in ("none", "active", "lease"):
            pol, st = (make_sustained_policy(limit=1000, seed_batch=803) if cap == 64
                       else make_sustained_policy(limit=1000, target0="D7", n0=7,
                                                  decode_jump=True))
            kw = dict(name=f"sus-{arm}-c{cap}-G{G}", defer_mode=arm,
                      max_batch_seqs=cap, cold_max_tokens=G, returning="mismatch",
                      policy=pol, step_us=25_000)
            if arm == "lease":
                kw["defer_lease_us"] = d.LEASE_US
            m = d.Model(**kw).setup()
            if cap == 8:
                add_cap8_prequeue(m)
            m.expected = None
            m.run(stop_batch=cut, max_iters=2_000_000)
            at_cut = stats(m, ["R"])
            r_active = any(s.logical == "R" and s.terminal is None for s in m.active)
            r_out = m.outcome("R")
            lease_live = any(l.label in ("lease-R", "lease-T1") and not l.released
                             for l in m.all_leases)
            # assertions per arm
            if arm == "active":
                ok(r_active and r_out is None and lease_live,
                   f"D301 c{cap} G{G} starved at cutoff")
                ok(any(s.logical == "R" and s.deferred for s in m.active),
                   f"D301 c{cap} G{G} R deferred at cutoff")
                ok(not m.deadline_events and not m.client_refusals,
                   f"D301 c{cap} G{G} cutoff clean")
                check_invariants(m, f"sus-active-c{cap}-G{G}")
            if arm == "lease":
                ok(r_out is not None and r_out["kind"] == "length"
                   and r_out["escaped"], f"lease c{cap} G{G} R escape row {r_out}")
                ok(not m.deadline_events and not m.lease_refusal_events
                   and not m.client_refusals, f"lease c{cap} G{G} clean cutoff")
                ok(r_out["progress_at_batch"] == 803, f"lease c{cap} G{G} anchor")
                check_invariants(m, f"sus-lease-c{cap}-G{G}")
            # stop replenishment and drain
            m.policy = None
            m.expected = None
            m.run(max_iters=2_000_000)
            r = outcome(m, "R")
            ok(r["kind"] == "length" and r["tokens"] == 2, f"sus {arm} c{cap} G{G} R")
            if arm == "none":
                check_invariants(m, f"sus-none-c{cap}-G{G}-finish", allow_deadline=True)
            elif arm == "active":
                check_invariants(m, f"sus-active-c{cap}-G{G}-finish")
            else:
                check_invariants(m, f"sus-lease-c{cap}-G{G}-finish")
            colds = [o for o in m.outcomes if o["cls"].startswith("cohort")]
            cold_ok = sum(1 for o in colds if o["kind"] == "length")
            cold_cancel = sum(1 for o in colds if o["kind"] == "cancel")
            if arm in ("active", "lease"):
                ok(cold_ok + cold_cancel == len(colds)
                   and not any(o["kind"] == "deadline" for o in colds)
                   and not any(o["kind"] == "lease_refused" for o in m.outcomes),
                   f"sus {arm} c{cap} G{G} cohort serviced {collect_kinds(m)}")
            s_fin = stats(m, ["R"])
            purge_check(m, f"sus-{arm}-c{cap}-G{G}")
            print(f"cap{cap} G={G} {arm:6s} cutoff={cut}: {fmt_stats(at_cut)} | "
                  f"after_stop R_kind={r['kind']} R_vis={r['first_visible']} "
                  f"R_done={r['done_batch']} tail={r['first_visible'] - cut} "
                  f"cold_len={cold_ok}/{len(colds)} cold_cancel={cold_cancel} "
                  f"repl_events={st['triggers']} "
                  f"explicit_cold_cancels={st['cancels']} "
                  f"fin_batches={m.batches} fin_fail(deadline={s_fin['deadline']},"
                  f"refused={s_fin['lease_refused']})")


# ===========================================================================
def controlled_expiry_table() -> None:
    print("== CONTROLLED 500ms BLOCK@900: K1/K10 FINITE, SIMULTANEOUS, PREFIX, CANCEL ==")
    # K=1 (97 batch wait) and K=10: block 900ms at batch900 forces expiry
    for K in (1, 10):
        pol, st = make_sustained_policy(limit=K, seed_batch=803)
        m = d.Model(name=f"lease-K{K}", defer_mode="lease", max_batch_seqs=64,
                    cold_max_tokens=2, returning="mismatch", policy=pol,
                    block_batches={900: 900_000}).setup()
        m.expected = None
        m.run(max_iters=100_000)
        r = outcome(m, "R")
        ok((r["kind"], r["tokens"], r["first_visible"], r["done_batch"],
            r["seq_id"], r["escaped"], r["escaped_at"]) ==
           ("length", 2, 901, 902, 10, True, 900), f"K{K} R row {r}")
        rg = next(g for g in m.grants if g["logical"] == "R")
        ok((rg["batch"], rg["pos"], rg["count"], rg["flags"], rg["late"]) ==
           (901, 768, 164, 7, 1), f"K{K} R grant {rg}")
        ok(len(m.escape_events) == 1 and m.escape_events[0]["waited_us"] >= 900_000,
           "escape event")
        ok(m.escape_events[0]["progress_at_batch"] == 803
           and m.escape_events[0]["admit_batch"] == 803, f"K{K} anchor")
        ok(not m.deadline_events and not m.lease_refusal_events
           and not m.client_refusals, f"K{K} clean")
        check_invariants(m, f"K{K}")
        finish(m, f"K{K}")
        print(f"K={K} block900: escaped@900 waited_batches={m.escape_events[0]['waited_batches']} "
              f"waited_us={m.escape_events[0]['waited_us']} R_grant={rg['batch']}/pos768/"
              f"count164/flags7/late1 R_vis={r['first_visible']} done={r['done_batch']} "
              f"batches={m.batches} failures=0")
    # cap8 prequeue 7 replacements block900
    pol, st = make_sustained_policy(limit=1000, target0="D7", n0=7)
    m = d.Model(name="lease-c8-block900", defer_mode="lease", max_batch_seqs=8,
                cold_max_tokens=2, returning="mismatch", policy=pol,
                block_batches={900: 900_000}).setup()
    add_cap8_prequeue(m)
    m.expected = None
    m.run(stop_when=lambda mm: mm.outcome("R") is not None, max_iters=100_000)
    r = outcome(m, "R")
    adm = [a for a in m.admissions if a["logical"] == "R"]
    ok(adm and adm[0]["batch"] == 806 and adm[0]["deferred"] and adm[0]["deadline_us"] == 500_000,
       f"cap8 admit {adm}")
    ok((r["kind"], r["first_visible"], r["done_batch"], r["seq_id"], r["escaped"],
        r["escaped_at"]) == ("length", 901, 902, 17, True, 900), f"cap8 R row {r}")
    ok(not m.deadline_events and not m.lease_refusal_events and not m.client_refusals,
       "cap8 no deadline/refusal")
    check_invariants(m, "cap8-block900")
    print("cap8 prequeue7 block900: R admitted@806 deferred; ", fmt_stats(stats(m, ["R"])))
    finish(m, "cap8-block900-f")

    # simultaneous expiry + HOL + prefix isolation valid/mismatch, R + N(1024)
    for ret in ("valid", "mismatch"):
        pol, st = make_sustained_policy(limit=1, seed_batch=803)
        m = d.Model(name=f"sim-{ret}", defer_mode="lease", max_batch_seqs=64,
                    cold_max_tokens=2, returning=ret, newcomer_len=1024,
                    policy=pol, block_batches={900: 900_000}).setup()
        m.expected = None
        m.run(max_iters=100_000)
        r, n = outcome(m, "R"), outcome(m, "N")
        ev = sorted(m.escape_events, key=lambda e: (e["batch"], e["seq_id"]))
        ok([e["logical"] for e in ev] == ["R", "N"] and ev[0]["batch"] == ev[1]["batch"] == 900,
           f"sim {ret} simultaneous escapes {ev}")
        forks = [g for g in m.grants if g["logical"] in ("R", "N")]
        ok([(g["logical"], g["batch"], g["pos"], g["count"], g["flags"]) for g in forks] ==
           [("R", 901, 768, 164, 5 if ret == "valid" else 7), ("N", 903, 0, 1024, 7)],
           f"sim {ret} FIFO grants {forks}")
        ok(r["done_batch"] < n["done_batch"] and r["first_visible"] < n["first_visible"],
           f"sim {ret} HOL order")
        if ret == "valid":
            ok((r["kind"], r["seq_id"], r["first_visible"], r["done_batch"]) ==
               ("length", 1, 901, 902), f"sim valid R {r}")
            ok((n["kind"], n["seq_id"], n["first_visible"], n["done_batch"]) ==
               ("length", 10, 903, 906), f"sim valid N {n}")
            ok(cancel_count(m, 1) == 0, "sim valid no orphan seq1")
        else:
            ok((r["kind"], r["seq_id"], r["first_visible"], r["done_batch"]) ==
               ("length", 10, 901, 902), f"sim mismatch R {r}")
            ok((n["kind"], n["seq_id"], n["first_visible"], n["done_batch"]) ==
               ("length", 11, 903, 906), f"sim mismatch N {n}")
            ok(cancel_count(m, 1) == 1, "sim mismatch orphan seq1")
        ok(not m.deadline_events and not m.lease_refusal_events and not m.client_refusals,
           f"sim {ret} clean")
        check_invariants(m, f"sim-{ret}")
        print(f"simultaneous {ret} block900: escapes={[(e['logical'],e['seq_id'],e['waited_batches']) for e in ev]} "
              f"R={r['kind']} seq{r['seq_id']} vis{r['first_visible']}/done{r['done_batch']} "
              f"N={n['kind']} seq{n['seq_id']} vis{n['first_visible']}/done{n['done_batch']} "
              f"grants={[(g['logical'],g['batch'],g['pos'],g['count'],g['flags']) for g in forks]}")
        purge_check(m, f"sim-{ret}")

    # cancel wins at expiry tick; cancel after escape prefill
    for ret in ("mismatch", "valid"):
        pol, st = make_sustained_policy(limit=1, seed_batch=803)
        m = d.Model(name=f"cancel-exp-{ret}", defer_mode="lease", max_batch_seqs=64,
                    cold_max_tokens=2, returning=ret, policy=pol,
                    cancels_at={900: ["R"]}, block_batches={900: 900_000}).setup()
        m.expected = None
        m.run(max_iters=100_000)
        r = outcome(m, "R")
        ok(r["kind"] == "cancel" and r["first_visible"] is None, f"cancel-exp {ret} {r}")
        ok(not m.escape_events and not m.lease_refusal_events, f"cancel wins {ret}")
        exp_done = 900 if ret == "mismatch" else 901
        ok(r["done_batch"] == exp_done, f"cancel-exp {ret} done {r['done_batch']}")
        lease = m.all_leases
        victim = r["lease_label"]
        rel = next(l for l in lease if l.label == victim)
        ok(rel.released and rel.release_batch == exp_done, f"cancel-exp {ret} lease")
        check_invariants(m, f"cancel-exp-{ret}")
        finish(m, f"cancel-exp-{ret}-f")
        print(f"cancel at expiry tick {ret}: R cancel done={r['done_batch']} "
              f"seq={r['seq_id']} lease={victim} admitted_batch={r['lease_admitted_batch']} "
              f"released={rel.release_batch} cancels={[c for c in m.cancels if c[1] in (1, r['seq_id'])]} "
              f"escapes=0 refusals=0")
    for ret in ("mismatch", "valid"):
        pol, st = make_sustained_policy(limit=1, seed_batch=803)
        m = d.Model(name=f"cancel-esc-{ret}", defer_mode="lease", max_batch_seqs=64,
                    cold_max_tokens=2, returning=ret, policy=pol,
                    cancels_at={901: ["R"]}, block_batches={900: 900_000}).setup()
        m.expected = None
        m.run(max_iters=100_000)
        r = outcome(m, "R")
        ok((r["kind"], r["first_visible"], r["done_batch"]) == ("cancel", 901, 902),
           f"cancel-esc {ret} {r}")
        rg = next(g for g in m.grants if g["logical"] == "R")
        ok((rg["batch"], rg["pos"], rg["count"], rg["flags"]) ==
           (901, 768, 164, 5 if ret == "valid" else 7), f"cancel-esc {ret} grant {rg}")
        ok(cancel_count(m, r["seq_id"]) == 1, f"cancel-esc {ret} engine cancel slot")
        check_invariants(m, f"cancel-esc-{ret}")
        finish(m, f"cancel-esc-{ret}-f")
        print(f"cancel after escape prefill {ret}: escape@900 grant901 rows164 "
              f"first_visible=901 cancel done={r['done_batch']} seq={r['seq_id']} "
              f"engine_cancel_slot=1 lease_release={next(l.release_batch for l in m.all_leases if l.label == r['lease_label'])}")


# ===========================================================================
def refusal_and_idle() -> None:
    print("== EXPLICIT REFUSAL: YOCO EXCLUSIVE + DECODE/MIXED TICKET ==")
    for arm in ("none", "active", "lease"):
        for ret in ("mismatch", "valid"):
            m = d.Model(name=f"yoco3-{arm}-{ret}", defer_mode=arm,
                        max_batch_seqs=64, cold_max_tokens=2, returning=ret,
                        returning_at=750,
                        cancels_at={752: [f"C{i}" for i in range(1, 8)]},
                        block_batches={760: 900_000}).setup()
            m.expected = None
            m.run(max_iters=200_000)
            r, c8 = m.outcome("R"), m.outcome("C8")
            s = stats(m, ["R"])
            check_invariants(m, f"yoco3-{arm}-{ret}",
                             allow_deadline=(arm == "none"),
                             allow_refusal=(arm == "lease"))
            print(f"yoco3 {arm:6s} {ret:8s}: R={r['kind']} vis={r['first_visible']}"
                  f" done={r['done_batch']} C8={c8['kind']}/{c8['first_visible']}/"
                  f"{c8['done_batch']} deadlines={s['deadline']} "
                  f"lease_refused={s['lease_refused']} peak_kv={s['peak_kv_mib']}MiB "
                  f"batches={m.batches}")
    for ret in ("mismatch", "valid"):
        m = d.Model(name=f"yoco-{ret}", defer_mode="lease", max_batch_seqs=64,
                    cold_max_tokens=2, returning=ret, returning_at=750,
                    cancels_at={752: [f"C{i}" for i in range(1, 8)]},
                    block_batches={760: 900_000}).setup()
        m.expected = None
        m.run(max_iters=100_000)
        r, c8 = outcome(m, "R"), outcome(m, "C8")
        ok(r["kind"] == "lease_refused" and not r["escaped"], f"yoco {ret} R {r}")
        ok(m.lease_refusal_events and m.lease_refusal_events[0]["reason"] == "exclusive"
           and m.lease_refusal_events[0]["batch"] == 760, f"yoco {ret} event")
        ok(c8["kind"] == "length" and c8["tokens"] == 2, f"yoco {ret} C8 service")
        ok(not m.deadline_events and not m.client_refusals, f"yoco {ret} clean")
        check_invariants(m, f"yoco-{ret}", allow_refusal=True)
        if ret == "mismatch":
            ok((r["done_batch"], r["first_visible"], r["seq_id"]) == (760, None, 10),
               f"yoco mismatch R {r}")
            ok(cancel_count(m, 10) == 0, "yoco mismatch fresh no engine cancel")
            ok((c8["first_visible"], c8["done_batch"]) == (798, 800), f"yoco C8 {c8}")
        else:
            ok((r["done_batch"], r["first_visible"], r["seq_id"]) == (798, None, 1),
               f"yoco valid R {r}")
            ok(cancel_count(m, 1) == 1, "yoco valid pending seq1 cancel")
            ok((c8["first_visible"], c8["done_batch"]) == (797, 799), f"yoco C8 {c8}")
        o_lease_label = r["lease_label"]
        rel = next(l for l in m.all_leases if l.label == o_lease_label)
        check_invariants(m, f"yoco-{ret}-f", allow_refusal=True)
        finish(m, f"yoco-{ret}-f", allow_refusal=True)
        print(f"yoco refusal {ret}: R lease_refused@done{r['done_batch']} seq{r['seq_id']} "
              f"lease={o_lease_label} admitted_batch={r['lease_admitted_batch']} "
              f"released={rel.release_batch} C8 vis/disp/done={c8['first_visible']}/{c8['done_batch']} "
              f"cancels={[c for c in m.cancels if c[1] in (1, r['seq_id'])]} "
              f"refusals=1 deadlines=0")

    # decode/mixed ticket refusal via post-release cold injection each refusal loop
    print("-- decode-active refusal (loop_us=5000 sim worker loop host clock) --")
    for arm in ("none", "active", "lease", "lease_no_inject"):
        st = {"n": 0}
        def after(m, st=st):
            decs = [s for s in m.active if (not s.deferred) and (not s.escaped)
                    and s.prefill_done and s.terminal is None]
            cold = [s for s in m.active if (not s.deferred) and (not s.escaped)
                    and (not s.prefill_done) and s.terminal is None]
            r_active = any(s.logical == "R" and (s.deferred or arm == "none")
                           and s.terminal is None for s in m.active)
            r_terminal = any(s.logical == "R" and s.terminal is not None for s in m.active)
            if arm == "lease_no_inject" or r_terminal:
                return
            if len(decs) >= 8 and r_active and not cold and not m.queue and st["n"] < 5000:
                st["n"] += 1
                m.submit_job(d.Job(d.JobSpec(
                    f"D{st['n']}", "replenishment_cold", 1000 + st["n"],
                    d.COLD, 8192)), m.batches)
        m = d.Model(name=f"decode-{arm}", defer_mode=arm, max_batch_seqs=64,
                    cold_max_tokens=8192, returning="mismatch", after_tick=after,
                    loop_us=5000, max_iters=200_000).setup()
        m.expected = None
        if arm == "lease":
            m.run(stop_when=lambda mm: mm.outcome("R") is not None, max_iters=200_000)
            r = outcome(m, "R")
            ok(r["kind"] == "lease_refused" and m.lease_refusal_events
               and m.lease_refusal_events[0]["reason"] == "decode",
               f"decode lease R {r} {m.lease_refusal_events}")
            ok(r["done_batch"] == 805 and r["first_visible"] is None
               and r["progress_at_batch"] == 803, f"decode lease row {r}")
            ok(m.lease_refusal_events[0]["waited_us"] >= 500_000,
               f"decode lease wall wait {m.lease_refusal_events[0]}")
            print(f"decode {arm}: R lease_refused@done{r['done_batch']} "
                  f"waited={m.lease_refusal_events[0]['waited_batches']} batches/"
                  f"{m.lease_refusal_events[0]['waited_us']}us injected={st['n']} "
                  f"batches={m.batches} iters={m.loop_iters} "
                  f"deadlines={len(m.deadline_events)} peak_kv={round(m.peak_kv/1048576,3)}MiB")
            check_invariants(m, "decode-lease", allow_deadline=True, allow_refusal=True)
            m.after_tick = None
            finish(m, "decode-lease-f", allow_deadline=True, allow_refusal=True)
        else:
            m.run(stop_when=lambda mm: mm.loop_iters >= 1200, max_iters=200_000)
            r_pre = m.outcome("R")
            rs = next((s for s in m.active if s.logical == "R"), None)
            if arm == "active":
                ok(rs is not None and rs.deferred, "active decode R still deferred")
            pre = (f"cutoff batches={m.batches} iters={m.loop_iters} injected={st['n']} "
                   f"deadlines={len(m.deadline_events)} R=" +
                   ("done" if r_pre else
                    f"{'deferred' if rs and rs.deferred else 'active'}/pending"))
            m.after_tick = None
            m.policy = None
            m.stop_reason = None
            m.run(max_iters=200_000)
            r = outcome(m, "R")
            ok(r["kind"] == "length" and r["tokens"] == 2,
               f"decode {arm} post-stop R {r}")
            ok(not m.lease_refusal_events and not m.escape_events,
               f"decode {arm} no escape/refusal")
            check_invariants(m, f"decode-{arm}", allow_deadline=True)
            purge_check(m, f"decode-{arm}-f")
            print(f"decode {arm}: {pre} | after_stop R_{r['kind']} "
                  f"vis={r['first_visible']} done={r['done_batch']} "
                  f"batches={m.batches} deadlines={len(m.deadline_events)} "
                  f"peak_kv={round(m.peak_kv/1048576,3)}MiB")

    print("== IDLE CLOCKS: TTL 500us vs 1.1s, B21/D258 flush + lease no extra idle ==")
    for ttl, exp_waits, exp_now in ((500, 1, 500), (1_100_000, 2, 2_000_000)):
        for arm in ("none", "active", "lease"):
            m = d.Model(name=f"idle-{arm}-{ttl}", defer_mode=arm,
                        max_batch_seqs=64, initial_cold=0, turn1=True,
                        returning=None, ttl_us=ttl).setup()
            m.expected = None
            m.run(max_iters=2000)
            ok(m.running == 0 and m.kv_used == 0, f"idle {arm} purged")
            ok(len(m.idle_waits) == exp_waits and m.now_us == exp_now,
               f"idle {arm} ttl{ttl} waits={m.idle_waits} now={m.now_us}")
            ok(len(m.expiries) == 1 and m.orphan_steps == [5]
               and cancel_count(m, 1) == 1 and m.batches == 5,
               f"idle {arm} ttl{ttl} exp/orphan")
            if ttl == 1_100_000:
                ok(m.idle_waits[0]["due"] is False and m.idle_waits[1]["due"] is True,
                   "idle overdue poll")
            check_invariants(m, f"idle-{arm}-{ttl}")
            if arm == "lease":
                print(f"idle ttl={ttl}: waits={[(w['poll_us'], w['due']) for w in m.idle_waits]} "
                      f"now={m.now_us} expiry_batch={m.expiries[0]['batch']} "
                      f"orphan_step={m.orphan_steps} deferred_idle_waits=0 (active deferred "
                      f"never sleeps)")


# ===========================================================================
def metrics_matrix() -> None:
    print("== 3-ARM SERVICE / FAILURE / MEMORY / IDLE MATRIX ==")
    def run_arm(tag: str, arm: str, **kw) -> d.Model:
        kw = dict(kw)
        pol = kw.pop("policy_factory", None)
        cap8 = kw.pop("cap8_prequeue", False)
        step = kw.pop("step", 0)
        block = kw.pop("block", None)
        if pol is not None:
            kw["policy"] = pol()
        if block:
            kw["block_batches"] = block
        m = d.Model(name=f"mat-{tag}-{arm}", defer_mode=arm, step_us=step, **kw).setup()
        if cap8:
            add_cap8_prequeue(m)
        m.expected = None
        m.run(max_iters=1_000_000)
        s = stats(m, ["R", "N"])
        print(f"{tag:18s} {arm:6s} {fmt_stats(s)}")
        return m
    # default64 no replen
    for arm in ("none", "active", "lease"):
        m = run_arm("default64", arm, max_batch_seqs=64, cold_max_tokens=2,
                    returning="mismatch")
        if arm == "none":
            ok(m.outcome("C8")["kind"] == "deadline" and m.outcome("R")["done_batch"] == 816,
               "matrix default64 none")
        else:
            ok(m.outcome("R")["done_batch"] == 817 and not m.deadline_events,
               "matrix default64 defer")
        finish(m, f"mat-default64-{arm}", allow_deadline=(arm == "none"))
    # replay K1 block900
    for arm in ("none", "active", "lease"):
        m = run_arm("repl_K1_block900", arm, max_batch_seqs=64, cold_max_tokens=2,
                    returning="mismatch",
                    policy_factory=lambda: make_sustained_policy(limit=1, seed_batch=803)[0],
                    block={900: 900_000})
        finish(m, f"mat-repl-{arm}", allow_deadline=(arm == "none"))
    # sustained c64 G2 cutoff at 14000? use 1400 to stay quick; cap8 G2 cutoff 15000? use cut full for D301 table above already.
    # memory/cancel scenario: cancel R at 901 after escape
    for arm in ("none", "active", "lease"):
        m = run_arm("cancel_after_esc", arm, max_batch_seqs=64, cold_max_tokens=2,
                    returning="mismatch",
                    policy_factory=lambda: make_sustained_policy(limit=1, seed_batch=803)[0],
                    cancels_at={901: ["R"]}, block={900: 900_000})
        o = m.outcome("R")
        if o is not None:
            rels = [l for l in m.all_leases if l.label == o["lease_label"]]
            rel = max(rels, key=lambda l: l.release_batch or 0) if rels else None
            print(f"  cancel outcome kind={o['kind']} done={o['done_batch']} "
                  f"submit={o['submit_batch']} admit={o['admit_batch']} "
                  f"first_visible={o['first_visible']} "
                  f"lease_label={o['lease_label']} lease_admit_batch={o['lease_admitted_batch']} "
                  f"lease_release={rel.release_batch if rel else None} "
                  f"cancel_slots={[c for c in m.cancels if c[1] in (1,o['seq_id'])]} "
                  f"grants={[(g['batch'],g['pos'],g['count'],g['flags']) for g in m.grants if g['logical']=='R']}")
        finish(m, f"mat-cancel-{arm}", allow_deadline=(arm == "none"))


# ===========================================================================
def main() -> None:
    d301_preservation()
    sustained_table()
    controlled_expiry_table()
    refusal_and_idle()
    metrics_matrix()
    print("D329 MODEL OK")


if __name__ == "__main__":
    main()
