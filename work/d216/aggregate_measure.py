#!/usr/bin/env python3
"""Aggregate D216 paired measurements. Every rep is retained, including rep 0."""
import glob, statistics, collections, sys

rows = collections.defaultdict(list)
for p in sorted(glob.glob("meas/*.txt")):
    lat = p.split("_L")[1].split("_")[0]
    for line in open(p):
        if not line.startswith("time "):
            continue
        kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
        rows[(lat, kv["case"], kv["arm"])].append(kv)

def med(v):
    return int(statistics.median(int(x) for x in v))

cases = ["cold512", "cold8192", "bound512", "bound8192", "dup512", "dup8192"]
print("%-7s %-9s %-4s %4s %10s %10s %10s %10s %8s %10s %10s %9s %9s %9s %8s" %
      ("latency", "case", "arm", "n", "first_med", "host_med", "wall_med",
       "ch0_med", "subs", "bytes", "vec_bytes", "ret_used", "ret_cap",
       "row_reps", "peakKB"))
for lat in ("0", "100000"):
    for case in cases:
        for arm in ("orig", "mc13", "d216"):
            v = rows.get((lat, case, arm), [])
            if not v:
                continue
            print("%-7s %-9s %-4s %4d %10d %10d %10d %10d %8d %10d %10d %9d %9d %9d %8d" % (
                lat, case, arm, len(v),
                med(x["first_submit_ns"] for x in v),
                med(x["host_ns"] for x in v),
                med(x["wall_ns"] for x in v),
                med(x["chunk0_vnow_ns"] for x in v),
                med(x["subs"] for x in v),
                med(x["bytes"] for x in v),
                med(x["vec_bytes"] for x in v),
                med(x["retained_used"] for x in v),
                med(x["retained_cap"] for x in v),
                med(x["row_reps"] for x in v),
                med(x["peak_rss_kb"] for x in v)))
print()
print("--- min/median/max over all reps (nothing discarded) ---")
for lat in ("0", "100000"):
    for case in cases:
        for arm in ("orig", "mc13", "d216"):
            v = rows.get((lat, case, arm), [])
            if not v:
                continue
            def mm(k):
                a = sorted(int(x[k]) for x in v)
                return "%d/%d/%d" % (a[0], med(a), a[-1])
            print("L=%-6s %-9s %-4s first=%-28s host=%-28s ch0=%-28s" % (
                lat, case, arm, mm("first_submit_ns"), mm("host_ns"),
                mm("chunk0_vnow_ns")))
print()
print("--- candidate vs controls ratios (medians) ---")
for lat in ("0",):
    for case in cases:
        o = rows.get((lat, case, "orig"), [])
        m = rows.get((lat, case, "mc13"), [])
        d = rows.get((lat, case, "d216"), [])
        if not (o and m and d):
            continue
        def g(v, k): return med(x[k] for x in v)
        print("%-9s reads base/mc13/d216=%d/%d/%d bytes=%d/%d/%d first mc13/d216=%.3fx host mc13/d216=%.3fx ch0 mc13/d216=%.3fx" % (
            case, g(o, "subs"), g(m, "subs"), g(d, "subs"),
            g(o, "bytes"), g(m, "bytes"), g(d, "bytes"),
            g(m, "first_submit_ns") / max(1, g(d, "first_submit_ns")),
            g(m, "host_ns") / max(1, g(d, "host_ns")),
            g(m, "chunk0_vnow_ns") / max(1, g(d, "chunk0_vnow_ns"))))
print()
print("--- cold rep0 (first call, never discarded) vs warm median ---")
for lat in ("0",):
    for case in cases:
        for arm in ("orig", "mc13", "d216"):
            v = rows.get((lat, case, arm), [])
            if not v:
                continue
            r0 = [x for x in v if x["rep"] == "0"]
            if r0:
                print("L=%-6s %-9s %-4s rep0_first=%d warm_first_med=%d rep0_host=%d warm_host_med=%d" % (
                    lat, case, arm, int(r0[0]["first_submit_ns"]),
                    med(x["first_submit_ns"] for x in v if x["rep"] != "0"),
                    int(r0[0]["host_ns"]),
                    med(x["host_ns"] for x in v if x["rep"] != "0")))
