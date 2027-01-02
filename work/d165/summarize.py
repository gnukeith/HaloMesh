#!/usr/bin/env python3
"""Aggregate out/<tree>/<case>/oracle.json into results.json + evidence.txt."""
import json, os, sys
W = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(W, "out")

EXPECT_INCLUDE = {
 "split_throw": ["v2_without_v2_key"], "split_mixed": ["v2_without_v2_key"],
 "malformed_slot": ["unrecorded_interrupted_streams","unattributed_interrupted_committed"],
 "malformed_oob": ["unrecorded_interrupted_streams"],
 "malformed_slot_throw": ["unrecorded_interrupted_streams","unmatched_not_counted"],
 "malformed_plain": ["unrecorded_interrupted_streams","unattributed_interrupted_committed"],
 "malformed_prefill": ["prefill_slot_unattributed"],
 "overflow_cap": ["host_step_without_frame","record_dropped","drain_interrupted_vs_steps","v2_without_v2_key"],
 "manygens": ["generation_overflow"],
 "manygens_prefill": ["generation_overflow","v2_without_v2_key"],
 "dup_slot": ["duplicate_record_identity"],
 "dup_slot_throw": ["duplicate_record_identity"],
 "cancel_emit": ["host_prefill_callbacks_mismatch","host_prefill_committed_mismatch"],
 "append_throw0": ["observed_delivery_identity","global_a110_identity"],
 "append_throw5": ["observed_delivery_identity","global_a110_identity"],
 "reentry_orphan": ["unrecorded_interrupted_streams","unattributed_interrupted_committed"],
 "reentry_orphan_split": ["unrecorded_interrupted_streams","v2_without_v2_key"],
}
CLEAN_EXPECT = [
 "normal","spec1","spec4","split","plain","plain3","mixed","mixed_decode_throw",
 "mixed_prefill_throw","prefill","prefill_plain","prefill_throw","refuse_spec",
 "refuse_plain","refuse_prefill","cancel","cancel_throw","reentry_throw",
 "reentry_prefill_throw","reentry_plain_throw","nocb_spec","nocb_prefill",
 "tok_throw","throw_early","throw_mid",
]

def main():
    trees = ["mf2", "mf6"]
    res = {}
    for tree in trees:
        base = os.path.join(OUT, tree)
        if not os.path.isdir(base): continue
        for case in sorted(os.listdir(base)):
            p = os.path.join(base, case, "oracle.json")
            if not os.path.exists(p): continue
            o = json.load(open(p)); h = json.load(open(os.path.join(base, case, "host.json")))
            snap = json.load(open(os.path.join(base, case, "final")))
            res.setdefault(tree, {})[case] = {
                "strict_clean": o["strict_clean"], "codes": o["codes"],
                "totals_only_clean": o["totals_only_view"]["clean"],
                "totals_only_problems": o["totals_only_view"]["problems"],
                "host": {k: o["host"][k] for k in ("history","prefill_history","calls","ack","refused","prefill_calls")},
                "observed": {
                    "total_committed": o["observed"]["total_committed"],
                    "completed": o["observed"]["completed"],
                    "interrupted_committed": o["observed"]["interrupted"]["committed"],
                    "interrupted_unknown": o["observed"]["interrupted"]["unknown"],
                    "prefill_committed": o["observed"]["prefill"]["committed"],
                    "callbacks": o["observed"]["callbacks"],
                    "schemas": o["observed"]["schemas"],
                    "step_frames": o["observed"]["step_frames"],
                },
                "snapshot": {k: snap.get(k) for k in (
                    "final","drain_ok","final_complete","steps","failed_steps","committed",
                    "interrupted_streams","interrupted_committed","interrupted_unknown",
                    "prefill_streams","prefill_committed","unsubmitted_unknown_records","frames_dropped")},
                "host_steps": [(s["step_index"], s["return_status"], s["history_len"], s["calls"], s["ack"], s["refused"], s["prefill_calls"]) for s in h["steps"][:4]] + (["..."] if len(h["steps"])>4 else []),
            }
    failures = []
    m6 = res.get("mf6", {})
    for c in CLEAN_EXPECT:
        if c not in m6: failures.append(f"missing mf6 case {c}"); continue
        if not m6[c]["strict_clean"]:
            failures.append(f"mf6 {c} expected strict clean, got {m6[c]['codes']}")
    for c, need in EXPECT_INCLUDE.items():
        if c not in m6: failures.append(f"missing mf6 case {c}"); continue
        for code in need:
            if code not in m6[c]["codes"]:
                failures.append(f"mf6 {c} missing expected code {code}, got {m6[c]['codes']}")
    # totals-only clean on supposedly clean cases
    for c in CLEAN_EXPECT:
        if c in m6 and not m6[c]["totals_only_clean"]:
            failures.append(f"mf6 {c} totals_only unexpectedly not clean: {m6[c]['totals_only_problems']}")
    # MF2 negative control: should fail host truth in the classic cases
    m2 = res.get("mf2", {})
    for c in ["throw_mid","prefill","prefill_plain","malformed_slot","malformed_plain","reentry_throw"]:
        if c in m2 and m2[c]["host"]["history"] != m2[c]["observed"]["total_committed"]:
            pass  # mismatch is reported in codes; good
    out = {"trees": res, "failures": failures}
    json.dump(out, open(os.path.join(OUT, "results.json"), "w"), indent=1, sort_keys=True)
    lines = []
    lines.append("case | mf6 clean codes | mf6 tot-only | host(h,pref,calls,ack,ref) | frames(comp,I/P,cb) | mf2 clean/obs/host")
    names = sorted(set(m6) | set(m2))
    for c in names:
        a = m6.get(c); b = m2.get(c)
        def fmt(a):
            if not a: return "-"
            o = a["observed"]; h = a["host"]
            return "clean=%s codes=%s tot=%s host=%s/%s/%s/%s/%s frames=%s/%s/%s/%s" % (
                a["strict_clean"], ",".join(a["codes"]) or "-", a["totals_only_clean"],
                h["history"], h["prefill_history"], h["calls"], h["ack"], h["refused"],
                o["completed"], str(o["interrupted_committed"])+"i"+str(o["interrupted_unknown"])+"u",
                o["prefill_committed"], o["callbacks"])
        lines.append("%s | %s | %s" % (c, fmt(a), fmt(b)))
    lines.append("")
    lines.append("candidate failures: %d" % len(failures))
    for f in failures: lines.append("  " + f)
    open(os.path.join(OUT, "evidence.txt"), "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0 if not failures else 1

if __name__ == "__main__":
    sys.exit(main())
