#!/usr/bin/env python3
"""Parse D201 prototype full.log into method ratios and work summaries."""
import re, sys, statistics
from pathlib import Path

log = Path(sys.argv[1] if len(sys.argv) > 1 else "full.log").read_text().splitlines()
methods = ["baseline_scan","direct_ctz","row_plan","shared_whole","shared_word","shared_grouped"]
med = {}
work = {}
for line in log:
    p = line.split()
    if len(p) >= 8 and p[0] == "METHOD":
        scen, M, meth = p[1], int(p[2]), p[3]
        med[(scen,M,meth)] = float(p[4])
    if len(p) >= 3 and p[0] == "WORK":
        scen, M, meth = p[1], int(p[2]), p[3]
        d = {}
        for tok in p[4:]:
            if "=" in tok:
                k,v = tok.split("=",1); d[k]=int(v)
        work[(scen,M,meth)] = d

scenarios = []
for (s,M,m) in med:
    if s not in scenarios: scenarios.append(s)
print("scenarios:", scenarios)
print("\nRatios vs baseline_scan (median_ms, lower is better):")
print(f"{'scenario':22} {'M':>2} " + " ".join(f"{m:>15}" for m in methods[1:]))
for s in scenarios:
    for M in (1,2,4,8):
        b = med[(s,M,"baseline_scan")]
        row = []
        for m in methods[1:]:
            row.append(f"{med[(s,M,m)]/b:15.3f}")
        print(f"{s:22} {M:2d} " + " ".join(row))
print("\nBaseline median_ms:")
print(f"{'scenario':22} {'M':>2} {'base_ms':>10}")
for s in scenarios:
    for M in (1,2,4,8):
        print(f"{s:22} {M:2d} {med[(s,M,'baseline_scan')]:10.3f}")
print("\nKey work counts (per step):")
for s in scenarios:
    for M in (1,2,4,8):
        b = work[(s,M,"baseline_scan")]
        w = work[(s,M,"shared_whole")]
        g = work[(s,M,"shared_grouped")]
        print(f"{s:22} M{M} base_bit={b['bit_dec']} base_nib={b['nibble_bytes']} "
              f"whole_lookup_w={w['lookup_words']} whole_cmp={w['lookup_cmp']} "
              f"whole_create_w={w['create_words']} whole_entries={w['create_entries']} "
              f"whole_uniq={w['unique']} whole_peak={w['plan_peak']} "
              f"group_nib={g['nibble_bytes']} group_entries={g['plan_entries']}")
