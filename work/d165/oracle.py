#!/usr/bin/env python3
"""d165 independent MF6 oracle: frames + final snapshot + host truth -> exact checks.
Not the author's mf6_account; folds records, surfaces, schema, step/drain/snapshot, host.
"""
import argparse, copy, json, os, sys

V2_KEYS = ("interrupted", "prefill")
OBS_FIELDS = ("streams", "committed", "accepted", "refused", "suppressed", "unattempted", "unknown")
REC_FIELDS = ("committed", "accepted", "refused", "suppressed", "unattempted", "unknown")
COMPLETED = ("plain", "all_accepted", "rejected", "truncated")

def zeros(key="streams"):
    d = {k: 0 for k in OBS_FIELDS}
    if key in d: d[key] = 0
    return d

def obs_norm(b):
    d = zeros()
    if isinstance(b, dict):
        for k in OBS_FIELDS:
            if isinstance(b.get(k), int) and not isinstance(b.get(k), bool): d[k] = b[k]
    return d

def obs_add(a, b):
    for k in OBS_FIELDS: a[k] += b[k]
    return a

def rec_obs_norm(b):
    d = {k: 0 for k in REC_FIELDS}
    if isinstance(b, dict):
        for k in REC_FIELDS:
            if isinstance(b.get(k), int) and not isinstance(b.get(k), bool): d[k] = b[k]
    return d

class Rep:
    def __init__(self):
        self.items = []
        self.facts = {}
    def find(self, sev, code, msg, **kw):
        it = {"severity": sev, "code": code, "message": msg}
        it.update(kw); self.items.append(it)
    def err(self, code, msg, **kw): self.find("ERROR", code, msg, **kw)
    def loss(self, code, msg, **kw): self.find("LOSS", code, msg, **kw)
    def gap(self, code, msg, **kw): self.find("GAP", code, msg, **kw)

def evaluate(frames, snap, host):
    rep = Rep()
    steps = [f for f in frames if f.get("event") == "step"]
    drains = [f for f in frames if f.get("event") == "drain"]
    details = [f for f in frames if f.get("event") == "aggregate_detail"]
    ends = [f for f in frames if f.get("event") == "aggregate_end"]
    drain = drains[-1] if drains else None
    if drain is None:
        rep.err("missing_drain", "no drain frame")
        drain = {}
    if snap is None: snap = {}
    hsteps = host.get("steps", [])
    h_tot = {
        "history": sum(s.get("history_len", 0) for s in hsteps),
        "prefill_history": sum(s.get("prefill_history", 0) for s in hsteps),
        "calls": sum(s.get("calls", 0) for s in hsteps),
        "ack": sum(s.get("ack", 0) for s in hsteps),
        "refused": sum(s.get("refused", 0) for s in hsteps),
        "prefill_calls": sum(s.get("prefill_calls", 0) for s in hsteps),
        "callback_ns": sum(s.get("sink_callback_ns", 0) for s in hsteps),
    }

    # 1. schema rule per frame: v1 has no v2 key; v2 has >=1 v2 key
    schemas = {}
    for i, f in enumerate(frames):
        sc = f.get("schema"); schemas[sc] = schemas.get(sc, 0) + 1
        has_key = any(k in f for k in V2_KEYS) or any(
            isinstance(r, dict) and "observed" in r for r in f.get("slots", []) if isinstance(f.get("slots"), list))
        if sc == "halomesh.spec_telemetry.v1" and has_key:
            rep.err("v1_with_v2_key", f"frame {i} {f.get('event')} v1 carries v2 key")
        if sc == "halomesh.spec_telemetry.v2" and not has_key:
            rep.err("v2_without_v2_key", f"frame {i} {f.get('event')} v2 carries no v2 key",
                    event=f.get("event"))
        if sc not in ("halomesh.spec_telemetry.v1", "halomesh.spec_telemetry.v2"):
            rep.err("bad_schema", f"frame {i} schema {sc!r}")

    # 2. per-step record/surface fold
    run_I = zeros(); run_P = zeros()
    step_delivery_sum = {"accepted":0,"refused":0,"suppressed":0,"unattempted":0}
    step_status_bad = 0
    step_sums = {"committed":0, "unrecorded_streams":0, "unattributed_committed":0,
                 "unattributed_unknown":0, "failed_observed":0}
    step_payloads = []
    for fi, f in enumerate(steps):
        recs = f.get("slots", [])
        if not isinstance(recs, list): rep.err("step_slots", f"step {fi} slots not list"); recs = []
        comp = [r for r in recs if r.get("outcome") in COMPLETED]
        fail = [r for r in recs if r.get("outcome") == "failed"]
        canc = [r for r in recs if r.get("outcome") == "cancelled"]
        for r in fail:
            if r.get("committed") is not None:
                rep.err("failed_committed_value", f"step {fi} failed record committed={r.get('committed')}")
            if r.get("reached") is not None or r.get("accepted") is not None or r.get("stop") != "unknown":
                rep.err("failed_unknown_lost", f"step {fi} failed record reached/accepted/stop not unknown")
            for k in ("delivered_accepted","delivered_refused","delivered_suppressed","delivered_unattempted"):
                if r.get(k) is not None: rep.err("failed_delivery_value", f"step {fi} failed {k}={r.get(k)}")
        for r in canc:
            if any(r.get(k) is not None for k in ("committed","reached","accepted","verified_rows")):
                rep.err("cancel_unknown_lost", f"step {fi} cancelled record has value")
        seen_ids = {}
        for r in comp + fail:
            if r.get("slot") is not None and r.get("alloc_gen") is not None:
                key = (r.get("slot"), r.get("alloc_gen"))
                if key in seen_ids:
                    rep.err("duplicate_record_identity",
                            f"step {fi} duplicate slot/gen {key} records {seen_ids[key]} and {r.get('outcome')}")
                seen_ids[key] = r.get("outcome")
        def rsum(key, lst=comp):
            return sum(r.get(key, 0) for r in lst if isinstance(r.get(key), int))
        rec_comm = rsum("committed")
        for k_frame, k_rec in (("committed","committed"),("proposed","K"),("reached","reached"),
                               ("accepted","accepted"),("verify_rows","M"),("wasted","wasted")):
            if f.get(k_frame) != rsum(k_rec):
                rep.err("step_record_fold_" + k_frame,
                        f"step {fi} {k_frame}={f.get(k_frame)} != records {rsum(k_rec)}")
        for k_out, o in (("all_accepted","all_accepted"),("rejected","rejected"),
                         ("truncated","truncated"),("plain","plain")):
            if f.get("outcomes", {}).get(k_out) != sum(1 for r in comp if r.get("outcome") == o):
                rep.err("step_outcome_fold", f"step {fi} outcome {k_out} disagrees records")
        if f.get("outcomes", {}).get("failed") != len(fail):
            rep.err("step_failed_fold", f"step {fi} outcomes.failed != failed records")
        if f.get("outcomes", {}).get("cancelled") != len(canc):
            rep.err("step_cancelled_fold", f"step {fi} outcomes.cancelled != cancelled records")
        if f.get("S") != len(comp) + len(fail):
            rep.err("step_S_fold", f"step {fi} S={f.get('S')} != {len(comp)+len(fail)}")
        if f.get("cancels") != len(canc):
            rep.err("step_cancels_fold", f"step {fi} cancels={f.get('cancels')} != {len(canc)}")
        # completed record delivery identities + fold
        del_fold = {"accepted":0,"refused":0,"suppressed":0,"unattempted":0}
        inc_streams = 0
        for r in comp:
            da, dr, ds, du = (r.get("delivered_accepted"), r.get("delivered_refused"),
                              r.get("delivered_suppressed"), r.get("delivered_unattempted"))
            vals = [da, dr, ds, du, r.get("committed")]
            if not all(isinstance(v, int) and v >= 0 for v in vals):
                rep.err("record_delivery_type", f"step {fi} completed record delivery/committed nonuint")
                continue
            if r["committed"] != da + dr + ds + du:
                rep.err("record_delivery_identity",
                        f"step {fi} rec committed={r['committed']} != delivery {da+dr+ds+du}")
            if dr or ds or du: inc_streams += 1
            del_fold["accepted"] += da; del_fold["refused"] += dr
            del_fold["suppressed"] += ds; del_fold["unattempted"] += du
        d = f.get("delivery", {})
        for k in del_fold:
            if d.get(k) != del_fold[k]:
                rep.err("step_delivery_fold", f"step {fi} delivery.{k}={d.get(k)} != rec {del_fold[k]}")
            step_delivery_sum[k] += del_fold[k]
        if d.get("streams") != len(comp):
            rep.err("step_delivery_streams", f"step {fi} delivery.streams={d.get('streams')} != {len(comp)}")
        if d.get("incomplete_streams") != inc_streams:
            rep.err("step_incomplete_streams", f"step {fi} incomplete={d.get('incomplete_streams')} != {inc_streams}")
        # failed observed fold
        obs_sum = zeros(); obs_n = 0
        for r in fail:
            if "observed" not in r: continue
            o = rec_obs_norm(r["observed"]); obs_n += 1
            if o["committed"] != o["accepted"]+o["refused"]+o["suppressed"]+o["unattempted"]:
                rep.err("observed_delivery_identity",
                        f"step {fi} slot {r.get('slot')} observed committed={o['committed']} "
                        f"!= a+r+s+u={o['accepted']+o['refused']+o['suppressed']+o['unattempted']}")
            obs_sum["streams"] += 1
            for k in ("committed","accepted","refused","suppressed","unattempted","unknown"):
                obs_sum[k] += o[k]
        I = obs_norm(f.get("interrupted"))
        P = obs_norm(f.get("prefill"))
        if obs_n and "interrupted" not in f:
            rep.err("interrupted_block_missing", f"step {fi} failed observed but no interrupted block")
        if obs_n > I["streams"]:
            rep.err("observed_without_interrupted", f"step {fi} observed {obs_n} > interrupted.streams {I['streams']}")
        if I["streams"] > obs_n:
            rep.err("unrecorded_interrupted_streams",
                    f"step {fi} interrupted.streams={I['streams']} but failed records with observed={obs_n}",
                    diff=I["streams"]-obs_n)
            step_sums["unrecorded_streams"] += I["streams"]-obs_n
        for k in ("committed","accepted","refused","suppressed","unattempted","unknown"):
            if I[k] != obs_sum[k]:
                code = "unattributed_interrupted_committed" if k == "committed" else "interrupted_record_sum_" + k
                sev = rep.err if k in ("committed","unknown") else rep.gap
                sev(code, f"step {fi} interrupted.{k}={I[k]} but failed observed sum={obs_sum[k]}",
                    diff=I[k]-obs_sum[k])
                if k == "committed": step_sums["unattributed_committed"] += I[k]-obs_sum[k]
                if k == "unknown": step_sums["unattributed_unknown"] += I[k]-obs_sum[k]
        if I["streams"] and f.get("schema") != "halomesh.spec_telemetry.v2":
            rep.err("interrupted_on_v1", f"step {fi} interrupted on non-v2")
        if P["streams"] and f.get("schema") != "halomesh.spec_telemetry.v2":
            rep.err("prefill_on_v1", f"step {fi} prefill on non-v2")
        for name, blk in (("interrupted", I), ("prefill", P)):
            if blk["streams"] and blk["committed"] != blk["accepted"]+blk["refused"]+blk["suppressed"]+blk["unattempted"]:
                rep.err(name + "_identity", f"step {fi} {name} committed={blk['committed']} != {blk['accepted']+blk['refused']+blk['suppressed']+blk['unattempted']}")
            if blk["streams"] == 0 and any(blk[k] for k in ("committed","accepted","refused","suppressed","unattempted","unknown")):
                rep.err(name + "_facts_without_stream",
                        f"step {fi} {name} streams=0 but facts nonzero {blk}")
        # invalid/unverified fold checks
        inv = f.get("invalid", {}) or {}
        unv = f.get("unverified", {}) or {}
        if unv.get("failed", 0) != len(fail):
            rep.err("unverified_failed_fold", f"step {fi} unverified.failed={unv.get('failed',0)} != {len(fail)}")
        if unv.get("cancelled", 0) != len(canc):
            rep.err("unverified_cancelled_fold", f"step {fi} unverified.cancelled={unv.get('cancelled',0)} != {len(canc)}")
        if I["streams"] > obs_n and inv.get("unmatched", inv.get("unmatched_completions", 0)) == 0:
            rep.err("unmatched_not_counted",
                    f"step {fi} {I['streams']-obs_n} orphan interrupted stream(s), invalid.unmatched=0")
        obs_add(run_I, I); obs_add(run_P, P)
        step_sums["committed"] += f.get("committed", 0)
        step_sums["failed_observed"] += obs_n
        step_payloads.append((fi, f))

    # 3. drain vs step fold + host truth
    DI = obs_norm(drain.get("interrupted")); DP = obs_norm(drain.get("prefill"))
    if "interrupted" in drain:
        if any(DI[k] != run_I[k] for k in OBS_FIELDS):
            # pure-prefill step frames are skipped; interrupted should always match step frames
            rep.err("drain_interrupted_vs_steps",
                    f"drain interrupted {DI} != step fold {run_I}")
    elif run_I["streams"]:
        rep.err("drain_interrupted_missing", "steps had interrupted but drain lacks block")
    if "prefill" in drain:
        # allow clean pure-prefill no-frame steps: drain P - host pureprefill should equal step frame P
        pure_pref = sum(s.get("prefill_history",0) for s in hsteps
                        if s.get("planned_prefill",0) and not s.get("planned_decode",0)
                        and not s.get("planned_cancel",0) and s.get("return_status")==0)
        delta = {k: DP[k]-run_P[k] for k in OBS_FIELDS}
        if delta["streams"] < 0 or delta["committed"] != pure_pref:
            rep.err("drain_prefill_vs_steps",
                    f"drain prefill {DP} vs step fold {run_P} (pure-prefill host={pure_pref})")
    elif run_P["streams"]:
        rep.err("drain_prefill_missing", "steps had prefill but drain lacks block")
    if "slot_prefill" in snap:
        sp_sum = obs_norm({})
        sp_sum = {k: 0 for k in OBS_FIELDS}
        for blk in snap.get("slot_prefill", []):
            b = obs_norm(blk)
            for k in ("streams","committed","accepted","unknown"): sp_sum[k] += b[k]
        for k in ("streams","committed","accepted","unknown"):
            if sp_sum[k] != DP[k]:
                rep.err("prefill_slot_unattributed",
                        f"snapshot slot_prefill sum {k}={sp_sum[k]} != drain prefill.{k}={DP[k]}")
    dd = drain.get("delivery", {})
    for k in step_delivery_sum:
        if dd.get(k, 0) != step_delivery_sum[k]:
            rep.err("drain_delivery_vs_steps", f"drain delivery.{k}={dd.get(k)} != step fold {step_delivery_sum[k]}")
    if drain.get("committed", 0) != step_sums["committed"]:
        rep.err("drain_committed_vs_steps",
                f"drain committed={drain.get('committed')} != step fold {step_sums['committed']}")
    if drain.get("steps", 0) != len(steps):
        rep.err("drain_steps_vs_step_frames",
                f"drain steps={drain.get('steps')} != step frames {len(steps)}")
    # host totals
    total_comm = drain.get("committed",0) + DI["committed"] + DP["committed"]
    if DI["committed"] != run_I["committed"]:
        rep.err("drain_interrupted_committed_vs_steps", f"{DI['committed']} != {run_I['committed']}")
    if DP["committed"] != run_P["committed"] + sum(
            s.get("prefill_history",0) for s in hsteps
            if s.get("planned_prefill",0) and not s.get("planned_decode",0)
            and not s.get("planned_cancel",0) and s.get("return_status")==0):
        pass
    if total_comm != h_tot["history"]:
        rep.err("host_total_committed_mismatch", f"frames total_committed={total_comm} host={h_tot['history']}")
    steps_a = dd.get("accepted",0)+DI["accepted"]+DP["accepted"]
    steps_r = dd.get("refused",0)+DI["refused"]+DP["refused"]
    steps_s = dd.get("suppressed",0)+DI["suppressed"]+DP["suppressed"]
    steps_u = dd.get("unattempted",0)+DI["unattempted"]+DP["unattempted"]
    callbacks = dd.get("accepted",0)+dd.get("refused",0) + DI["accepted"]+DI["refused"]+DI["unknown"] + DP["accepted"]+DP["refused"]+DP["unknown"]
    if callbacks != h_tot["calls"]:
        rep.err("host_callbacks_mismatch", f"callbacks={callbacks} host={h_tot['calls']}")
    if steps_a != h_tot["ack"]:
        rep.err("host_ack_mismatch", f"accepted={steps_a} host ack={h_tot['ack']}")
    if steps_r != h_tot["refused"]:
        rep.err("host_refused_mismatch", f"refused={steps_r} host={h_tot['refused']}")
    if DP["accepted"]+DP["refused"]+DP["unknown"] != h_tot["prefill_calls"]:
        rep.err("host_prefill_callbacks_mismatch",
                f"prefill callbacks={DP['accepted']+DP['refused']+DP['unknown']} host={h_tot['prefill_calls']}")
    if DP["committed"] != h_tot["prefill_history"]:
        rep.err("host_prefill_committed_mismatch",
                f"prefill committed={DP['committed']} host={h_tot['prefill_history']}")
    if total_comm != steps_a+steps_r+steps_s+steps_u:
        rep.err("global_a110_identity",
                f"total_committed={total_comm} != a+r+s+u={steps_a+steps_r+steps_s+steps_u}")
    for name, blk in (("drain_interrupted", DI), ("drain_prefill", DP)):
        if blk["streams"] and blk["committed"] != blk["accepted"]+blk["refused"]+blk["suppressed"]+blk["unattempted"]:
            rep.err(name + "_identity", f"{name} committed={blk['committed']} != delivery sum")
        if blk["streams"] == 0 and any(blk[k] for k in ("committed","accepted","refused","suppressed","unattempted","unknown")):
            rep.err(name + "_facts_without_stream", f"{name} streams=0 but facts nonzero {blk}")
    # split aggregate structure (scope details/ends to drain's aggregate_id)
    if drain.get("aggregate_overflow") == 1:
        aid = drain.get("aggregate_id")
        d_details = [d for d in details if d.get("aggregate_id") == aid]
        d_ends = [e for e in ends if e.get("aggregate_id") == aid]
        if not d_ends:
            rep.err("split_missing_end", "split drain without matching aggregate_end")
        if drain.get("detail_dropped", 0):
            rep.loss("detail_dropped", f"detail_dropped={drain.get('detail_dropped')}")
        if d_ends:
            e = d_ends[-1]
            if e.get("summary_written") is not True:
                rep.loss("summary_missing", "aggregate_end summary_written false")
            if e.get("detail_sent") != len(d_details) or e.get("detail_chunks") != len(d_details)+e.get("detail_dropped",0):
                rep.err("split_detail_count", f"end sent={e.get('detail_sent')} chunks={e.get('detail_chunks')} frames={len(d_details)}")
    if drain.get("generation_overflow", 0):
        rep.gap("generation_overflow", f"generation_overflow={drain.get('generation_overflow')} per-gen table incomplete")
    # 4. snapshot cross-check
    if not snap.get("diagnostics_ok"): rep.err("snapshot_not_ok", "diagnostics_ok false")
    if snap.get("final") is not True: rep.err("snapshot_not_final", "final not true")
    if snap.get("drain_ok") is not True: rep.err("snapshot_drain_not_ok", "drain_ok not true")
    if snap.get("final_complete") is not True: rep.err("snapshot_not_complete", "final_complete not true")
    for sk, dk in (("steps","steps"),("failed_steps","failed_steps"),("committed","committed")):
        if snap.get(sk) != drain.get(dk):
            rep.err("snapshot_" + sk, f"snapshot {sk}={snap.get(sk)} != drain {dk}={drain.get(dk)}")
    for k in ("accepted","refused","suppressed","unattempted"):
        if snap.get("delivery_"+k) != dd.get(k):
            rep.err("snapshot_delivery_" + k, f"snapshot delivery_{k}={snap.get('delivery_'+k)} != drain {dd.get(k)}")
    for pre, blk in (("interrupted_", DI), ("prefill_", DP)):
        for k in OBS_FIELDS:
            key = pre + k
            if key in snap:
                if snap[key] != blk[k]:
                    rep.err("snapshot_" + key, f"snapshot {key}={snap[key]} != drain {blk[k]}")
            elif blk["streams"]:
                rep.err("snapshot_missing_" + key, f"drain has {pre} but snapshot lacks {key}")
    if snap.get("callback_ns") != h_tot["callback_ns"]:
        rep.err("host_callback_ns_mismatch", f"snapshot callback_ns={snap.get('callback_ns')} host={h_tot['callback_ns']}")
    dropped = snap.get("unsubmitted_unknown_records",0)+snap.get("frames_dropped",0)+snap.get("write_failures",0)
    if dropped:
        rep.loss("record_dropped", f"snapshot drops unsubmitted_unknown={snap.get('unsubmitted_unknown_records')} frames_dropped={snap.get('frames_dropped')} write_fail={snap.get('write_failures')}")
    if "records_written" in snap and snap["records_written"] != len(frames):
        rep.err("capture_count_vs_snapshot", f"capture frames={len(frames)} snap.records_written={snap['records_written']}")
    # 5. per-frame host step compare (align expected frame steps in order)
    expected = []
    for hs in hsteps:
        plans = hs.get("plans", [])
        if not plans: continue
        pure_pref_clean = (hs.get("return_status")==0 and hs.get("planned_decode",0)==0
                           and hs.get("planned_cancel",0)==0 and hs.get("planned_prefill",0)>0)
        if pure_pref_clean: continue
        expected.append(hs)
    if len(steps) != len(expected):
        if len(steps) < len(expected):
            rep.err("host_step_without_frame", f"host expected {len(expected)} step frames, got {len(steps)}")
        else:
            rep.err("frame_without_host_step", f"frames={len(steps)} expected={len(expected)}")
    for idx, (f, hs) in enumerate(zip(steps, expected)):
        fi = idx
        I = obs_norm(f.get("interrupted")); P = obs_norm(f.get("prefill")); d = f.get("delivery", {})
        ftot = f.get("committed",0)+I["committed"]+P["committed"]
        fcalls = d.get("accepted",0)+d.get("refused",0)+I["accepted"]+I["refused"]+I["unknown"]+P["accepted"]+P["refused"]+P["unknown"]
        if f.get("status") != hs.get("return_status"):
            rep.err("host_step_status", f"step {fi} status={f.get('status')} host={hs.get('return_status')}")
        if ftot != hs.get("history_len"):
            rep.err("host_step_committed", f"step {fi} total_committed={ftot} host={hs.get('history_len')}")
        if fcalls != hs.get("calls"):
            rep.err("host_step_callbacks", f"step {fi} callbacks={fcalls} host={hs.get('calls')}")
        if d.get("accepted",0)+I["accepted"]+P["accepted"] != hs.get("ack"):
            rep.err("host_step_ack", f"step {fi} ack != host")
        if d.get("refused",0)+I["refused"]+P["refused"] != hs.get("refused"):
            rep.err("host_step_refused", f"step {fi} refused != host")
        if P["accepted"]+P["refused"]+P["unknown"] != hs.get("prefill_calls"):
            rep.err("host_step_prefill_callbacks", f"step {fi} prefill callbacks={P['accepted']+P['refused']+P['unknown']} host={hs.get('prefill_calls')}")
        if P["committed"] != hs.get("prefill_history"):
            rep.err("host_step_prefill_committed", f"step {fi} prefill committed={P['committed']} host={hs.get('prefill_history')}")

    # totals-only view (rough mf6_account): drain totals/callbacks/identity/schema-key only
    tprob = []
    if total_comm != h_tot["history"]: tprob.append("history")
    if callbacks != h_tot["calls"]: tprob.append("callbacks")
    if total_comm != steps_a+steps_r+steps_s+steps_u: tprob.append("a110")
    for f in frames:
        for r in f.get("slots", []) if isinstance(f.get("slots"), list) else []:
            if isinstance(r, dict) and r.get("outcome") == "failed" and r.get("committed") is not None:
                tprob.append("failed_num")
    # mf6_account schema loop: v2 keyed only; won't catch detail/end v2 no key
    for f in frames:
        has = any(k in f for k in V2_KEYS) or any("observed" in r for r in f.get("slots", []) if isinstance(r, dict))
        if has and f.get("schema") != "halomesh.spec_telemetry.v2": tprob.append("v1_v2key")
        if (V2_KEYS[0] in f or V2_KEYS[1] in f or has) and not has: tprob.append("v2_nokey")
    # actual mf6_account checks schema only any(top keys or observed); detail/end v2 no key is flagged only if no observed/top
    tprob = [x for x in tprob if x not in ("v2_nokey",)]
    # mf6_account does check every frame has_v2 => schema v2 else if not has => schema must v1 => catches v2 detail! Wait its check:
    # has_v2=False, schema=v2 -> "v2 schema without v2 keys". yes it catches. Keep that:
    for f in frames:
        has = any(k in f for k in V2_KEYS) or any("observed" in r for r in f.get("slots", []) if isinstance(r, dict))
        if not has and f.get("schema") != "halomesh.spec_telemetry.v1": tprob.append("v2_nokey")
        if has and f.get("schema") != "halomesh.spec_telemetry.v2": tprob.append("v1_v2key")
    tprob = sorted(set(tprob))
    codes = [it["code"] for it in rep.items]
    strict_clean = len(rep.items) == 0
    return {
        "strict_clean": strict_clean,
        "findings": rep.items,
        "codes": sorted(set(codes)),
        "totals_only_view": {"clean": not tprob, "problems": tprob},
        "observed": {
            "total_committed": total_comm, "completed": drain.get("committed",0),
            "interrupted": DI, "prefill": DP, "callbacks": callbacks,
            "accepted": steps_a, "refused": steps_r, "suppressed": steps_s, "unattempted": steps_u,
            "schemas": schemas, "step_frames": len(steps), "detail_frames": len(details), "end_frames": len(ends),
        },
        "host": h_tot,
        "snapshot": snap,
    }

def fields_for_rec(): return REC_FIELDS

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("frames"); ap.add_argument("snapshot"); ap.add_argument("host")
    ap.add_argument("--json", dest="out")
    a = ap.parse_args()
    frames = [json.loads(l) for l in open(a.frames) if l.strip()]
    snap = json.load(open(a.snapshot)); host = json.load(open(a.host))
    r = evaluate(frames, snap, host)
    txt = json.dumps(r, indent=1, sort_keys=True)
    if a.out:
        open(a.out, "w").write(txt + "\n")
    print(json.dumps({"strict_clean": r["strict_clean"], "codes": r["codes"],
                      "totals_only": r["totals_only_view"],
                      "host": {k: r["host"][k] for k in ("history","calls","ack","refused","prefill_calls")},
                      "obs": {k: r["observed"][k] for k in ("total_committed","callbacks","schemas","step_frames")}}))
    return 0 if r["strict_clean"] else 1

if __name__ == "__main__":
    sys.exit(main())
