#!/usr/bin/env python3
# Bind p8 illustrative host merge medians (uniform finite, pattern 0, wall, y20full)
# from p8/summary.csv -> p8_merge.inc. Static table, no runtime p8 execution.
import csv, sys, statistics
path = sys.argv[1]
rows = [r for r in csv.DictReader(open(path))
        if r["profile"] == "uniform" and r["pattern"] == "0" and r["clock"] == "wall"
        and r["arm"] == "y20full"]
tab = [[0.0] * 9 for _ in range(9)]
obs = set()
for bs in range(1, 9):
    for md in range(1, 9):
        v = [float(r["med_us"]) for r in rows if int(r["bs"]) == bs and int(r["maxd"]) == md]
        if v:
            tab[bs][md] = statistics.median(v)
            obs.add((bs, md))
for md in range(1, 9):
    for bs in range(5, 8):
        a, b = tab[4][md], tab[8][md]
        tab[bs][md] = a + (b - a) * (bs - 4) / 4.0
print("// generated from p8/summary.csv (uniform pattern0 wall y20full med_us); 5..7 interp")
print("static const double kP8MergeUs[9][9] = {")
for bs in range(9):
    print("  {" + ", ".join(f"{tab[bs][md]:.3f}" for md in range(9)) + "},")
print("};")
