#!/usr/bin/env python3
"""mf8 evidence: compare the unchanged D165 oracle verdict on the MF2/MF6/MF8 producer trees."""
import json, os, sys

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
OUT = os.path.join(W, "out")

# What D165 pinned on the MF6 producer (unchanged input, summarize.py EXPECT_INCLUDE).
MF6_EXPECT = {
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
# Cases this delta repairs: MF8 must be strict clean.
REPAIRED = ["malformed_slot","malformed_oob","malformed_slot_throw","malformed_plain",
            "dup_slot","dup_slot_throw","cancel_emit","split_throw","split_mixed",
            "reentry_orphan","reentry_orphan_split"]
# Capacity / contract limits this delta must not paper over.
KEPT = {
 "overflow_cap": ["host_step_without_frame","record_dropped"],
 "manygens": ["generation_overflow"],
 "manygens_prefill": ["generation_overflow"],
 "malformed_prefill": ["prefill_slot_unattributed"],
 "append_throw0": ["observed_delivery_identity","global_a110_identity"],
 "append_throw5": ["observed_delivery_identity","global_a110_identity"],
}

def load(tree, case):
    p = os.path.join(OUT, tree, case, "oracle.json")
    if not os.path.exists(p): return None
    return json.load(open(p))

def main():
    trees = ["mf2", "mf6", "mf8"]
    cases = sorted(os.listdir(os.path.join(OUT, "mf8")))
    rows, failures = [], []
    for c in cases:
        o = {t: load(t, c) for t in trees}
        m6, m8 = o["mf6"], o["mf8"]
        rows.append((c, m6["strict_clean"], ",".join(m6["codes"]) or "-",
                     m8["strict_clean"], ",".join(m8["codes"]) or "-",
                     m8["totals_only_view"]["clean"], m8["observed"]["total_committed"],
                     m8["host"]["history"]))
        if c in CLEAN_EXPECT and not m8["strict_clean"]:
            failures.append("mf8 %s expected strict clean, got %s" % (c, m8["codes"]))
        if c in REPAIRED and not m8["strict_clean"]:
            failures.append("mf8 %s expected repaired clean, got %s" % (c, m8["codes"]))
        if c in MF6_EXPECT:
            for code in MF6_EXPECT[c]:
                if code not in m6["codes"]:
                    failures.append("mf6 %s lost old code %s (repro broken)" % (c, code))
        if c in KEPT:
            for code in KEPT[c]:
                if code not in m8["codes"]:
                    failures.append("mf8 %s lost kept code %s" % (c, code))
        if m8["observed"]["total_committed"] != m8["host"]["history"] and \
           "host_total_committed_mismatch" not in m8["codes"]:
            failures.append("mf8 %s total mismatch not named" % c)
    lines = ["case | mf6 clean | mf6 codes | mf8 clean | mf8 codes | mf8 totals-only | mf8 committed/host"]
    for r in rows:
        lines.append("%s | %s | %s | %s | %s | %s | %s/%s" % r)
    lines.append("")
    lines.append("failures: %d" % len(failures))
    lines += ["  " + f for f in failures]
    txt = "\n".join(lines) + "\n"
    open(os.path.join(OUT, "mf8_evidence.txt"), "w").write(txt)
    json.dump({"failures": failures,
               "cases": {c: {"mf6": load("mf6", c)["codes"], "mf8": load("mf8", c)["codes"],
                             "mf8_clean": load("mf8", c)["strict_clean"]} for c in cases}},
              open(os.path.join(OUT, "mf8_results.json"), "w"), indent=1, sort_keys=True)
    print(txt)
    return 0 if not failures else 1

if __name__ == "__main__":
    sys.exit(main())
