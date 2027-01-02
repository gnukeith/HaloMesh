#!/usr/bin/env python3
"""mf8 overhead summary: median ns/step and ns/token per tree, telemetry on and off."""
import json, os, statistics as st

W = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
rows = [json.loads(l) for l in open(os.path.join(W, "logs", "bench.jsonl"))]
rows = [{"tree": r["tree"], "rep": r["rep"], **(r["raw"] if isinstance(r.get("raw"), dict) else {})}
        for r in rows]

def med(kind, on, tree, key):
    v = [r[key] for r in rows if r.get("kind") == kind and r.get("on") == on and r["tree"] == tree]
    return st.median(v) if v else float("nan")

for kind, key in (("step", "ns_step"), ("emit", "ns_tok")):
    for on in (0, 1):
        for tree in ("mf2", "mf6", "mf8"):
            v = [r[key] for r in rows if r.get("kind") == kind and r.get("on") == on and r["tree"] == tree]
            if v:
                print("%-4s on=%d %-4s median %8.2f min %8.2f max %8.2f n=%d"
                      % (kind, on, tree, st.median(v), min(v), max(v), len(v)))
print("")
for kind, key in (("step", "ns_step"), ("emit", "ns_tok")):
    for on in (0, 1):
        a, b = med(kind, on, "mf6", key), med(kind, on, "mf8", key)
        print("delta %-4s on=%d mf8-mf6 median = %+8.2f (%+.2f%%)" % (kind, on, b - a, 100 * (b - a) / a))
print("")
for kind, key in (("step", "ns_step"), ("emit", "ns_tok")):
    print("enabled-minus-disabled %-4s: mf2 %+.2f  mf6 %+.2f  mf8 %+.2f"
          % (kind, med(kind, 1, "mf2", key) - med(kind, 0, "mf2", key),
             med(kind, 1, "mf6", key) - med(kind, 0, "mf6", key),
             med(kind, 1, "mf8", key) - med(kind, 0, "mf8", key)))
