#!/usr/bin/env python3
import random, statistics, sys
from collections import defaultdict
from pathlib import Path

rows = []
for line in Path("measure_all_raw.txt").read_text().splitlines():
    if not line.startswith("time "):
        continue
    kv = dict(tok.split("=", 1) for tok in line.split() if "=" in tok)
    rows.append(kv)

by = defaultdict(list)
for kv in rows:
    by[(kv["call"], kv["arm"])].append(kv)

def med(vals):
    return statistics.median(vals)

def bootstrap_ci(vals, n=2000, seed=217):
    rng = random.Random(seed)
    out = []
    for _ in range(n):
        out.append(statistics.median(rng.choice(vals) for _ in vals))
    out.sort()
    return out[int(0.025 * n)], out[int(0.975 * n) - 1]

print("fixture arm n first_submit_median_ns first_submit_min_ns first_submit_max_ns wall_median_ns host_median_ns cold_first_submit_ns")
for fx in ("cold512", "cold8192"):
    for arm in ("base", "cand", "upfront"):
        rs = by[(fx, arm)]
        fs = [int(r["first_submit_ns"]) for r in rs]
        wall = [int(r["wall_ns"]) for r in rs]
        host = [int(r["host_ns"]) for r in rs]
        print(fx, arm, len(rs), int(med(fs)), min(fs), max(fs), int(med(wall)), int(med(host)), fs[0])
    c = [int(r["first_submit_ns"]) for r in by[(fx, "cand")]]
    u = [int(r["first_submit_ns"]) for r in by[(fx, "upfront")]]
    b = [int(r["first_submit_ns"]) for r in by[(fx, "base")]]
    # paired deltas by index across interleaved rounds/reps
    du = [u[i] - c[i] for i in range(min(len(u), len(c)))]
    db = [b[i] - c[i] for i in range(min(len(b), len(c)))]
    print("DELTA", fx, "upfront-cand median", int(med(du)), "ci95", tuple(int(x) for x in bootstrap_ci(du)),
          "min", min(du), "max", max(du))
    print("DELTA", fx, "base-cand median", int(med(db)), "ci95", tuple(int(x) for x in bootstrap_ci(db)),
          "min", min(db), "max", max(db))
