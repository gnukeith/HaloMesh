#!/usr/bin/env python3
"""Aggregate D259 synthetic measurement and D216 suite counters."""
import random
import statistics
import sys
from collections import defaultdict
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ["orig", "upfront", "d216", "combined"]
CASES = ["cold512", "cold8192", "bound512", "bound8192", "dup512", "dup8192"]

def bootstrap_ci(vals, n=2000, seed=259):
    if not vals:
        return (0, 0)
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        out.append(statistics.median(rng.choice(vals) for _ in vals))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n) - 1]

rows = []
for L in (0, 100000):
    for r in range(1, 8):
        for arm in ARMS:
            p = HERE / "meas" / f"{arm}_L{L}_r{r}.txt"
            for line in p.read_text().splitlines():
                if not line.startswith("time "):
                    continue
                kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
                kv["L"] = str(L)
                kv["round"] = str(r)
                kv["arm"] = arm
                rows.append(kv)

by = defaultdict(list)
for kv in rows:
    by[(int(kv["L"]), kv["case"], kv["arm"])].append(kv)

def med(vals):
    return statistics.median(vals)

fields = [
    "first_submit_ns", "chunk0_wall_ns", "chunk0_vnow_ns", "host_ns",
    "wall_ns", "dev_ns", "subs", "bytes", "distinct", "vec_bytes",
    "retained_used", "retained_cap", "row_reps", "rss_delta_kb",
    "peak_rss_kb",
]

print("=== medians (all 14 reps, cold rep 0 included) ===")
print("L case arm n first_submit_ns chunk0_wall_ns chunk0_vnow_ns host_ns wall_ns "
      "dev_ns subs bytes distinct vec_bytes retained_used retained_cap row_reps "
      "rss_delta_kb peak_rss_kb")
for L in (0, 100000):
    for case in CASES:
        for arm in ARMS:
            rs = by[(L, case, arm)]
            assert len(rs) == 14, (L, case, arm, len(rs))
            vals = [str(int(med([int(x[f]) for x in rs]))) for f in fields]
            print(L, case, arm, len(rs), " ".join(vals))

print("\n=== paired comparisons (14 aligned round/rep pairs) ===")
print("L case comparison metric median_base median_cand median_delta ci95_delta "
      "median_ratio ci95_ratio")
pairs = [
    ("combined", "orig"), ("combined", "d216"), ("combined", "upfront"),
    ("upfront", "orig"), ("upfront", "d216"),
]
metrics = ["first_submit_ns", "chunk0_wall_ns", "chunk0_vnow_ns", "host_ns",
           "wall_ns", "subs", "bytes", "vec_bytes"]
for L in (0, 100000):
    for case in CASES:
        for cand, base in pairs:
            a = by[(L, case, base)]
            b = by[(L, case, cand)]
            a2 = sorted(a, key=lambda x: (int(x["round"]), x["rep"]))
            b2 = sorted(b, key=lambda x: (int(x["round"]), x["rep"]))
            for m in metrics:
                av = [int(x[m]) for x in a2]
                bv = [int(x[m]) for x in b2]
                dv = [bv[i] - av[i] for i in range(14)]
                rv = [bv[i] / av[i] if av[i] else 0.0 for i in range(14)]
                ci = bootstrap_ci(dv)
                ci_r = bootstrap_ci(rv)
                print(L, case, f"{cand}/{base}", m,
                      int(med(av)), int(med(bv)), int(med(dv)),
                      f"[{int(ci[0])},{int(ci[1])}]",
                      f"{med(rv):.4f}",
                      f"[{ci_r[0]:.4f},{ci_r[1]:.4f}]")

print("\n=== leftover rereads across all 69 suite cases (qd=64, status=0) ===")
def load_suite(arm):
    d = {}
    p = HERE / "logs" / f"suite_{arm}_qd64.txt"
    for line in p.read_text().splitlines():
        if line.startswith("case="):
            kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
            d[kv["case"]] = kv
    return d

suites = {arm: load_suite(arm) for arm in ARMS}
fam = defaultdict(lambda: defaultdict(lambda: {"subs": 0, "distinct": 0, "n": 0}))
for name, x in suites["orig"].items():
    if x["status"] != "0":
        continue
    f = name.split("/")[0]
    for arm in ARMS:
        y = suites[arm][name]
        fam[f][arm]["subs"] += int(y["subs"])
        fam[f][arm]["distinct"] += int(y["distinct"])
        fam[f][arm]["n"] += 1
print("family n " + " ".join(f"{arm}_subs/{arm}_distinct/{arm}_reread" for arm in ARMS))
for f in sorted(fam):
    parts = []
    for arm in ARMS:
        s = fam[f][arm]
        parts.append(f"{s['subs']}/{s['distinct']}/{s['subs']-s['distinct']}")
    print(f, fam[f]["orig"]["n"], " ".join(parts))
print("note: reread = subs - distinct (success cases, all row/flat/tier1 cases)")