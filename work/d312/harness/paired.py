#!/usr/bin/env python3
"""Paired D274/control ratios per interleaved round, rep0 cold and rep1 warm."""
import statistics, sys

def load_arm(arm, L, r):
    d = {}
    for line in open(f"meas/{arm}_L{L}_r{r}.txt"):
        if not line.startswith("time "):
            continue
        kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
        d[(kv["case"], int(kv["rep"]))] = kv
    return d

controls = [("orig", "unchanged"), ("upfront", "upfront"),
            ("d216", "D216"), ("mc13", "mc13")]
rounds = 9
for L in ("0", "100000"):
    for rep in (0, 1):
        for ctl, label in controls:
            print(f"=== L={L} rep={rep} ({'cold' if rep == 0 else 'warm'}) "
                  f"paired d274/{label} ratio median [min,max] over {rounds} pairs ===")
            for case in ("cold512", "cold8192", "bound512", "bound8192",
                         "dup512", "dup8192", "evict8192", "capcross8192"):
                data = []
                for r in range(1, rounds + 1):
                    c = load_arm(ctl, L, r)[(case, rep)]
                    d = load_arm("d274", L, r)[(case, rep)]
                    data.append((c, d))
                def rat(metric):
                    vals = sorted(int(d[metric]) / max(1, int(c[metric]))
                                  for c, d in data)
                    return f"{statistics.median(vals):.3f}[{vals[0]:.3f},{vals[-1]:.3f}]"
                wf = sum(1 for c, d in data if int(d["first_submit_ns"]) > int(c["first_submit_ns"]))
                wi = sum(1 for c, d in data if int(d["first_consumed_ns"]) > int(c["first_consumed_ns"]))
                wh = sum(1 for c, d in data if int(d["host_ns"]) > int(c["host_ns"]))
                wc = sum(1 for c, d in data if int(d["chunk0_vnow_ns"]) > int(c["chunk0_vnow_ns"]))
                sc = int(statistics.median(int(c["subs"]) for c, d in data))
                sd = int(statistics.median(int(d["subs"]) for c, d in data))
                print(f"{case:9s} first_submit={rat('first_submit_ns')} "
                      f"first_consumed={rat('first_consumed_ns')} "
                      f"host={rat('host_ns')} wall={rat('wall_ns')} "
                      f"ch0={rat('chunk0_vnow_ns')} worse(f/i/h/c)={wf}/{wi}/{wh}/{wc} "
                      f"subs {sc}->{sd}")
            print()
