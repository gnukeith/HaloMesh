#!/usr/bin/env python3
"""mf8 producer-side fixture: producer invariants asserted through the real
hm_engine_step_batch status boundary. Runs against one tree's host binary.

usage: mf8_fixture.py <tree>     (expects out/<tree>/<case>/{capture,final,host.json})
Exit 0 only when every check passes; a tree that still has a defect fails.
"""
import json, os, sys

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
V2_KEYS = ("interrupted", "prefill")
CENSUS = ("committed", "accepted", "refused", "suppressed", "unattempted", "unknown")

class Rep:
    def __init__(self): self.checks = 0; self.fails = []
    def ok(self, name, cond, detail=""):
        self.checks += 1
        if not cond: self.fails.append("%s %s" % (name, detail))
        return cond

def load(tree, case):
    d = os.path.join(W, "out", tree, case)
    frames = [json.loads(l) for l in open(os.path.join(d, "capture")) if l.strip()]
    snap = json.load(open(os.path.join(d, "final")))
    host = json.load(open(os.path.join(d, "host.json")))
    return frames, snap, host

def steps_of(frames): return [f for f in frames if f.get("event") == "step"]
def recs(f): return [r for r in f.get("slots", []) if isinstance(r, dict)]

def f_kind3(rep, tree):
    fr, snap, host = load(tree, "cancel_emit")
    hs = host["steps"][0]
    rep.ok("kind3.status_nonzero", hs["return_status"] != 0,
           "hm_engine_step_batch returned %s for a kind-3 row" % hs["return_status"])
    rep.ok("kind3.no_token_committed", hs["history_len"] == 2 and hs["calls"] == 2,
           "host history=%s calls=%s" % (hs["history_len"], hs["calls"]))
    rep.ok("kind3.no_prefill_census", all("prefill" not in f for f in fr),
           "a cancelled row was booked as prefill")
    rep.ok("kind3.no_prefill_callback", hs["prefill_calls"] == 0)
    for f in steps_of(fr):
        for r in recs(f):
            if r.get("outcome") == "cancelled":
                rep.ok("kind3.cancel_unknown",
                       all(r.get(k) is None for k in
                           ("reached", "accepted", "committed", "verified_rows"))
                       and r.get("stop") == "unknown")

def f_malformed(rep, tree):
    fr, snap, host = load(tree, "malformed_slot")
    st = steps_of(fr)[0]
    nullrec = [r for r in recs(st)
               if r.get("slot") is None and r.get("alloc_gen") is None and "observed" in r]
    rep.ok("malformed.one_null_record", len(nullrec) == 1, "found %d" % len(nullrec))
    for r in nullrec:
        rep.ok("malformed.strict_null",
               all(r.get(k) is None for k in
                   ("reached", "accepted", "committed", "verified_rows", "K", "M",
                    "planned_proposed", "planned_verify_rows"))
               and r.get("stop") == "unknown",
               "record claims a value for an unattributable stream: %s" % r)
        obs = r["observed"]
        rep.ok("malformed.observed_identity",
               obs["committed"] + obs.get("accepted_uncommitted", 0) ==
               obs["accepted"] + obs["refused"] + obs["suppressed"] + obs["unattempted"],
               "census %s" % obs)
        rep.ok("malformed.facts_kept", obs["committed"] == 4)
    rep.ok("malformed.unmatched_disclosed", (st.get("invalid") or {}).get("unmatched", 0) > 0)
    rep.ok("malformed.host_total",
           st.get("committed", 0) + st.get("interrupted", {}).get("committed", 0) ==
           host["steps"][0]["history_len"])

def f_duplicate(rep, tree):
    fr, snap, host = load(tree, "dup_slot")
    st = steps_of(fr)[0]
    keys = [(r.get("slot"), r.get("alloc_gen")) for r in recs(st)
            if r.get("slot") is not None and r.get("alloc_gen") is not None]
    rep.ok("dup.no_duplicate_key", len(keys) == len(set(keys)),
           "duplicate record identity published: %s" % keys)
    rep.ok("dup.facts_kept",
           sum(r.get("committed", 0) for r in recs(st) if isinstance(r.get("committed"), int))
           == host["steps"][0]["history_len"])

def f_append(rep, tree):
    fr, snap, host = load(tree, "append_throw5")
    st = steps_of(fr)[0]
    obs = [r["observed"] for r in recs(st) if "observed" in r]
    rep.ok("append.bucket_present", obs and all("accepted_uncommitted" in o for o in obs),
           "no accepted_uncommitted bucket in the observed census")
    for o in obs:
        rep.ok("append.identity",
               o["committed"] + o.get("accepted_uncommitted", 0) ==
               o["accepted"] + o["refused"] + o["suppressed"] + o["unattempted"],
               "census %s" % o)
    rep.ok("append.delivery_kept",
           st.get("delivery", {}).get("accepted", 0) +
           st.get("interrupted", {}).get("accepted", 0) == host["steps"][0]["ack"],
           "accepted callbacks erased: frames=%s host=%s" %
           (st.get("delivery", {}).get("accepted", 0) +
            st.get("interrupted", {}).get("accepted", 0), host["steps"][0]["ack"]))

def f_schema(rep, tree):
    for case in ("split_throw", "reentry_orphan_split", "manygens_prefill"):
        fr, snap, host = load(tree, case)
        for f in fr:
            has = any(k in f for k in V2_KEYS) or any("observed" in r for r in recs(f))
            ev = f.get("event")
            if ev in ("aggregate_detail", "aggregate_end"):
                rep.ok("schema.%s.v1" % case, f.get("schema") == "halomesh.spec_telemetry.v1",
                       "%s declares %s with no v2 key" % (ev, f.get("schema")))
            if f.get("schema") == "halomesh.spec_telemetry.v2":
                rep.ok("schema.%s.v2_has_key" % case, has, "v2 frame without a v2 key")
            if f.get("schema") == "halomesh.spec_telemetry.v1":
                rep.ok("schema.%s.v1_no_key" % case, not has, "v1 frame carries a v2 key")

def f_clean(rep, tree):
    fr, snap, host = load(tree, "normal")
    for f in fr:
        rep.ok("clean.v1", f.get("schema") == "halomesh.spec_telemetry.v1")
        rep.ok("clean.no_v2_key", not any(k in f for k in V2_KEYS))

def main():
    tree = sys.argv[1] if len(sys.argv) > 1 else "mf8"
    rep = Rep()
    for fn in (f_kind3, f_malformed, f_duplicate, f_append, f_schema, f_clean):
        fn(rep, tree)
    print("mf8_fixture tree=%s checks=%d failures=%d" % (tree, rep.checks, len(rep.fails)))
    for f in rep.fails[:12]: print("  FAIL " + f)
    if len(rep.fails) > 12:
        print("  ... %d more" % (len(rep.fails) - 12))
    return 0 if not rep.fails else 1

if __name__ == "__main__":
    sys.exit(main())
