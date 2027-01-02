#!/usr/bin/env python3
# Paired stats for bound2: arms 0=v8full 1=y20full 2=y12skip 3=path 4=gather.
import statistics as st, csv, sys, math
from collections import defaultdict, Counter

def q(x, p):
    return sorted(x)[math.ceil(len(x) * p) - 1]

def med(x):
    return st.median(x)

def summary(x):
    return [round(a, 3) for a in [med(x), q(x, .25), q(x, .75), q(x, .95), q(x, .99), max(x)]]

names = ["v8full", "y20full", "y12skip", "path", "gather"]
w = csv.writer(sys.stdout, lineterminator="\n")
w.writerow(["file", "bs", "maxd", "profile", "pattern", "clock", "arm", "pairs", "med_us",
            "q25_us", "q75_us", "p95_us", "p99_us", "max_us", "saved_vs_y20_us",
            "saved_vs_y12_us", "slower_vs_y20", "ratio_vs_y20", "ratio_vs_y12",
            "live_rows", "dead_rows"])
for file in sys.argv[1:]:
    jobs = defaultdict(dict)
    meta = {}
    with open(file) as f:
        for line in csv.DictReader(f):
            bs = int(line["sessions"]); md = int(line["maxd"]); prof = line["profile"]
            pat = int(line["pattern"]); pair = int(line["pair"]); pos = int(line["order"])
            arm = int(line["arm"]); wall = int(line["wall_ns"]) * .001
            cpu = int(line["cpu_ns"]) * .001
            lr = int(line["live_rows"]); dr = int(line["dead_rows"])
            key = (bs, md, prof, pat)
            data = jobs[key]
            assert (pair, arm) not in data, (key, pair, arm)
            data[pair, arm] = (wall, cpu, pos)
            meta[key] = (lr, dr)
    for key, data in sorted(jobs.items()):
        bs, md, prof, pat = key
        nblk = max(p + 1 for p, a in data)
        assert len(data) == nblk * 5, (key, len(data), nblk)
        for a in range(5):
            assert sum(1 for p, b in data if b == a) == nblk
        # balance: each arm sees each position ~nblk/5
        for c, clock in [(0, "wall"), (1, "cpu")]:
            raw = [[data[p, a][c] for p in range(nblk)] for a in range(5)]
            for a, arm in enumerate(names):
                x = raw[a]
                sv20 = [b - v for b, v in zip(raw[1], x)]
                sv12 = [b - v for b, v in zip(raw[2], x)]
                r20 = [b / v for b, v in zip(raw[1], x)]
                r12 = [b / v for b, v in zip(raw[2], x)]
                w.writerow([file, bs, md, prof, pat, clock, arm, nblk, *summary(x),
                            round(med(sv20), 3), round(med(sv12), 3),
                            sum(s < 0 for s in sv20), round(med(r20), 4), round(med(r12), 4),
                            meta[key][0], meta[key][1]])
