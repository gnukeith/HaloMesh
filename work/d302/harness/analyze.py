#!/usr/bin/env python3
import glob, statistics, collections, sys

def load(pattern):
    rows=collections.defaultdict(list)
    for p in sorted(glob.glob(pattern)):
        lat=None
        for line in open(p):
            if line.startswith("arm="):
                kv=dict(t.split("=",1) for t in line.split() if "=" in t)
                lat=kv.get("latency_ns","0"); qd=kv.get("qd","64")
            if not line.startswith("time "): continue
            kv=dict(t.split("=",1) for t in line.split() if "=" in t)
            rows[(lat,qd,kv["case"],kv["arm"])].append(kv)
    return rows

def med(v):
    if not v: return 0
    return int(statistics.median(int(x) for x in v))

cols=["first_submit_ns","first_consumed_ns","chunk0_vnow_ns","lastpub_vnow_ns",
      "host_ns","wall_ns","vnow_ns","subs","bytes","distinct","vec_bytes",
      "retained_used","retained_cap","row_reps","retire_entries","retire_cap",
      "retire_rows_bytes","page_used","page_reserved","page_slots",
      "early_sub_bytes","early_subs","early_copy_bytes","early_retire_rows_bytes",
      "early_retire_entries","final_copy_bytes","alloc_count","alloc_bytes",
      "free_count","cache_hits","cache_misses","peak_rss_kb"]

rows=load(sys.argv[1] if len(sys.argv)>1 else "meas/main/*.txt")
for (lat,qd,case,arm) in sorted(rows):
    v=rows[(lat,qd,case,arm)]
    print("MED lat=%s qd=%s case=%-15s arm=%-8s n=%d "%(lat,qd,case,arm,len(v))+
          " ".join("%s=%d"%(k,med(x.get(k,0) for x in v)) for k in cols))

# paired ratios per round, using current glob
files=collections.defaultdict(dict)
for p in sorted(glob.glob(sys.argv[1] if len(sys.argv)>1 else "meas/main/*.txt")):
    base=p.split("/")[-1]
    arm=base.split("_")[0]
    # round from r<N>.txt
    r=base.rsplit("_r",1)[1].split(".")[0]
    files[(arm,r)][p]=base
# pair by round from arm files; easier parse all files into (arm,round,lat,case,rep)
by=collections.defaultdict(dict)
for p in sorted(glob.glob(sys.argv[1] if len(sys.argv)>1 else "meas/main/*.txt")):
    base=p.split("/")[-1]; arm=base.split("_")[0]
    parts=base[:-4].split("_")
    lat=parts[1][1:]; r=parts[2][1:]
    for line in open(p):
        if not line.startswith("time "): continue
        kv=dict(t.split("=",1) for t in line.split() if "=" in t)
        by[(lat,r,kv["case"],kv["rep"])][arm]=kv
print("\n=== paired ratios (d274/combined) per L,case,rep (median [min,max] over rounds) ===")
pairs=collections.defaultdict(list)
for (lat,r,case,rep),d in by.items():
    if "combined" in d and "d274" in d:
        pairs[(lat,case,rep)].append((d["combined"],d["d274"]))
for (lat,case,rep) in sorted(pairs):
    data=pairs[(lat,case,rep)]
    def rat(m):
        vals=sorted(int(d[m])/max(1,int(c[m])) for c,d in data)
        return "%.3f[%.3f,%.3f]"%(statistics.median(vals),vals[0],vals[-1])
    c0,d0=data[0]
    print("PAIR L=%-6s %-15s rep=%s first_submit=%s first_consumed=%s ch0=%s host=%s wall=%s vnow=%s early_bytes=%s early_copy=%s alloc_bytes=%s alloc_cnt=%s subs=%s/%s"%(
        lat,case,rep,rat("first_submit_ns"),rat("first_consumed_ns"),rat("chunk0_vnow_ns"),
        rat("host_ns"),rat("wall_ns"),rat("vnow_ns"),
        rat("early_sub_bytes"),rat("early_copy_bytes"),rat("alloc_bytes"),rat("alloc_count"),
        int(statistics.median(int(d["subs"]) for _,d in data)),
        int(statistics.median(int(c["subs"]) for c,_ in data))))
