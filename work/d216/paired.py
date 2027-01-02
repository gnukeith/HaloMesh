#!/usr/bin/env python3
"""Paired d216/mc13 ratios from meas/*.txt, per interleaved round."""
import statistics

def load_arm(arm, L, r):
    d = {}
    for line in open(f"meas/{arm}_L{L}_r{r}.txt"):
        if not line.startswith("time "):
            continue
        kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
        d[(kv["case"], int(kv["rep"]))] = kv
    return d

for L in ("0", "100000"):
    for rep in (0, 1):
        print(f"=== L={L} rep={rep} ({'cold' if rep == 0 else 'warm'}) "
              f"paired d216/mc13 ratio median [min,max] over 9 pairs ===")
        for case in ("cold512", "cold8192", "bound512", "bound8192",
                     "dup512", "dup8192"):
            data = []
            for r in range(1, 10):
                m = load_arm("mc13", L, r)[(case, rep)]
                d = load_arm("d216", L, r)[(case, rep)]
                data.append((m, d))
            def rat(metric):
                vals = sorted(int(d[metric]) / max(1, int(m[metric]))
                              for m, d in data)
                return f"{statistics.median(vals):.3f}[{vals[0]:.3f},{vals[-1]:.3f}]"
            wf = sum(1 for m, d in data
                     if int(d["first_submit_ns"]) > int(m["first_submit_ns"]))
            wh = sum(1 for m, d in data
                     if int(d["host_ns"]) > int(m["host_ns"]))
            wc = sum(1 for m, d in data
                     if int(d["chunk0_vnow_ns"]) > int(m["chunk0_vnow_ns"]))
            sm = int(statistics.median(int(m["subs"]) for m, d in data))
            sd = int(statistics.median(int(d["subs"]) for m, d in data))
            print(f"{case:9s} first={rat('first_submit_ns')} "
                  f"host={rat('host_ns')} wall={rat('wall_ns')} "
                  f"ch0={rat('chunk0_vnow_ns')} worse(f/h/c)={wf}/{wh}/{wc} "
                  f"subs {sm}->{sd}")
