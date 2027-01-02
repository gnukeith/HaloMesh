#!/usr/bin/env python3
"""Pinpoint negative controls: one-field mutations of real MF6 captures must trip named codes."""
import copy, json, os, sys
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import oracle
W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(W, "out")

def load(tree, case):
    d = os.path.join(OUT, tree, case)
    fr = [json.loads(l) for l in open(os.path.join(d, "capture")) if l.strip()]
    snap = json.load(open(os.path.join(d, "final")))
    host = json.load(open(os.path.join(d, "host.json")))
    return fr, snap, host

def find(fr, ev): return next(f for f in fr if f.get("event") == ev)

def m(name, base, mutate, expect):
    fr, snap, host = load("mf6", base)
    fr = copy.deepcopy(fr); snap = copy.deepcopy(snap); host = copy.deepcopy(host)
    mutate(fr, snap, host)
    r = oracle.evaluate(fr, snap, host)
    return {"name": name, "base": base, "expect": expect, "got": r["codes"],
            "pass": expect in r["codes"], "strict_clean": r["strict_clean"]}

def mut_step(fr, snap, host): find(fr, "step")["committed"] += 1
def mut_obs_acc(fr, snap, host):
    f = find(fr, "step"); r = next(r for r in f["slots"] if r["outcome"] == "failed" and "observed" in r)
    r["observed"]["accepted"] += 1
def mut_drop_obs(fr, snap, host):
    f = find(fr, "step"); r = next(r for r in f["slots"] if r["outcome"] == "failed" and "observed" in r)
    del r["observed"]
def mut_drain_unknown(fr, snap, host): find(fr, "drain")["interrupted"]["unknown"] -= 1
def mut_snap_I(fr, snap, host): snap["interrupted_committed"] += 1
def mut_v2_detail(fr, snap, host):
    d = next(f for f in fr if f.get("event") == "aggregate_detail"); d["schema"] = "halomesh.spec_telemetry.v2"
def mut_v1_step(fr, snap, host): find(fr, "step")["schema"] = "halomesh.spec_telemetry.v1"
def mut_drop_orphan(fr, snap, host): find(fr, "step")["interrupted"]["streams"] = 0
def mut_prefill_una(fr, snap, host): find(fr, "drain")["prefill"]["unattempted"] = 0
def mut_snap_comm(fr, snap, host): snap["committed"] += 1
def mut_cancel_unknown(fr, snap, host):
    f = find(fr, "step"); r = next(r for r in f["slots"] if r["outcome"] == "cancelled")
    r["committed"] = 0

MUTS = [
 ("step_fold", "throw_mid", mut_step, "step_record_fold_committed"),
 ("observed_identity", "throw_mid", mut_obs_acc, "observed_delivery_identity"),
 ("orphan_drop", "throw_mid", mut_drop_obs, "unrecorded_interrupted_streams"),
 ("drain_unknown", "throw_mid", mut_drain_unknown, "drain_interrupted_vs_steps"),
 ("snap_interrupted", "throw_mid", mut_snap_I, "snapshot_interrupted_committed"),
 ("v2_detail_no_key", "split", mut_v2_detail, "v2_without_v2_key"),
 ("v1_step_with_key", "throw_mid", mut_v1_step, "v1_with_v2_key"),
 ("orphan_stream", "malformed_slot", mut_drop_orphan, "interrupted_facts_without_stream"),
 ("prefill_identity", "nocb_prefill", mut_prefill_una, "drain_prefill_identity"),
 ("snap_committed", "normal", mut_snap_comm, "snapshot_committed"),
 ("cancel_unknown", "cancel", mut_cancel_unknown, "cancel_unknown_lost"),
]
def main():
    res = [m(*x) for x in MUTS]
    clean = [m("clean_throw_mid", "throw_mid", lambda f,s,h: None, "__none__")]
    # base must be clean (special handling)
    fr, snap, host = load("mf6", "throw_mid")
    base_clean = oracle.evaluate(fr, snap, host)["strict_clean"]
    ok = all(r["pass"] for r in res) and base_clean
    json.dump({"base_clean": base_clean, "mutations": res, "pass": ok},
              open(os.path.join(OUT, "mutations.json"), "w"), indent=1, sort_keys=True)
    for r in res:
        print("%-18s base=%-14s expect=%-32s got=%s %s" % (
            r["name"], r["base"], r["expect"], ",".join(r["got"]), "PASS" if r["pass"] else "FAIL"))
    print("base_clean", base_clean, "pass", ok)
    return 0 if ok else 1

if __name__ == "__main__":
    sys.exit(main())
