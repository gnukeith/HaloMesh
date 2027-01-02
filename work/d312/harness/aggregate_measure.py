#!/usr/bin/env python3
"""Aggregate D274 paired measurements. Every rep retained, including rep 0."""
import glob, statistics, collections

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

cases = ["cold512", "cold8192", "bound512", "bound8192", "dup512", "dup8192",
         "evict8192", "capcross8192"]
arms = ["orig", "upfront", "d216", "d274", "mc13"]
cols = ["first_submit_ns", "first_consumed_ns", "chunk0_vnow_ns", "host_ns",
        "wall_ns", "subs", "bytes", "vec_bytes", "retire_entries",
        "retire_cap", "retire_rows_bytes", "page_used", "page_reserved",
        "page_slots", "retained_used", "retained_cap", "row_reps",
        "peak_rss_kb"]
print("=== medians over all reps (cold rep0 retained) ===")
hdr = ["lat", "case", "arm", "n"] + cols
print(" ".join("%s" % h for h in hdr))
for lat in ("0", "100000"):
    for case in cases:
        for arm in arms:
            v = rows.get((lat, case, arm), [])
            if not v:
                continue
            out = [lat, case, arm, str(len(v))]
            for k in cols:
                out.append(str(med(x.get(k, 0) for x in v)))
            print(" ".join(out))
print()
print("=== rep0 cold vs rep1 warm medians (L=0) ===")
for case in cases:
    for arm in arms:
        v = rows.get(("0", case, arm), [])
        r0 = [x for x in v if x["rep"] == "0"]
        r1 = [x for x in v if x["rep"] == "1"]
        if not r0 or not r1:
            continue
        print("%-9s %-8s rep0_first_submit=%d rep1_first_submit=%d "
              "rep0_first_consumed=%d rep1_first_consumed=%d "
              "rep0_host=%d rep1_host=%d rep0_ch0=%d rep1_ch0=%d" % (
                  case, arm,
                  med(x["first_submit_ns"] for x in r0),
                  med(x["first_submit_ns"] for x in r1),
                  med(x["first_consumed_ns"] for x in r0),
                  med(x["first_consumed_ns"] for x in r1),
                  med(x["host_ns"] for x in r0),
                  med(x["host_ns"] for x in r1),
                  med(x["chunk0_vnow_ns"] for x in r0),
                  med(x["chunk0_vnow_ns"] for x in r1)))
print()
print("=== min/median/max over all reps (nothing discarded) ===")
for lat in ("0", "100000"):
    for case in cases:
        for arm in arms:
            v = rows.get((lat, case, arm), [])
            if not v:
                continue
            def mm(k):
                a = sorted(int(x.get(k, 0)) for x in v)
                return "%d/%d/%d" % (a[0], med(a), a[-1])
            print("L=%-6s %-9s %-8s first_submit=%-28s first_consumed=%-28s "
                  "host=%-28s ch0=%-28s" % (
                      lat, case, arm, mm("first_submit_ns"),
                      mm("first_consumed_ns"), mm("host_ns"),
                      mm("chunk0_vnow_ns")))
