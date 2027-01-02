#!/usr/bin/env python3
"""Exact fixture reuse-distance and all-read accounting (L1 counts)."""
MASK = (1 << 64) - 1
seed = 0
def rnd64():
    global seed
    seed = (seed + 0x9e3779b97f4a7c15) & MASK
    z = seed
    z = ((z ^ (z >> 30)) * 0xbf58476d1ce4e5b9) & MASK
    z = ((z ^ (z >> 27)) * 0x94d049bb133111eb) & MASK
    return z ^ (z >> 31)
ROWS, COLS = 15, 8
KBLOCKS = 8533480
RLIM = KBLOCKS * ROWS
def uniform(tokens, s):
    global seed; seed = s
    return [rnd64() % RLIM for _ in range(tokens * COLS)]
def window(tokens, start, count, s):
    global seed; seed = s
    return [start + (rnd64() % count) for _ in range(tokens * COLS)]
def boundary(tokens, s):
    global seed; seed = s
    out = []
    for i in range(tokens * COLS):
        b = rnd64() % 4096
        out.append(b * ROWS + (14 if i & 1 else 0))
    return out
def collide(tokens):
    blocks = [17,23,31,41,43,53,59,61,67,71,73,79,83,89,97,101]
    return [blocks[(i*5+(i//64))%16]*ROWS + ((i*7+(i//128))%15)
            for i in range(tokens*COLS)]
def evict(tokens):
    out = []
    for i in range(tokens*COLS):
        c, pos = i//2048, i%2048
        b = (c*512 + (pos%1024)) % 4096
        slot = ((pos%ROWS) + (pos//1024) + c) % ROWS
        out.append(b*ROWS + slot)
    return out
def capcross(tokens):
    out = []
    for i in range(tokens*COLS):
        c, pos = i//2048, i%2048
        b = pos % 1024
        slot = (c + (1 if pos >= 1024 else 0)) % ROWS
        out.append(b*ROWS + slot)
    return out
fixtures = [
    ("cold512", uniform(512, 0xC01D512)),
    ("cold8192", uniform(8192, 0xC01D8192)),
    ("bound512", boundary(512, 0xB0D512)),
    ("bound8192", boundary(8192, 0xB0D8192)),
    ("dup512", window(512, 1000000, 512, 0xD0B512)),
    ("dup8192", window(8192, 2000000, 8192, 0xD0B8192)),
    ("dupx8192", window(8192, 3000000, 16, 0xD0B16)),
    ("allsame512", [12345] * (512*8)),
    ("collide8192", collide(8192)),
    ("evict8192", evict(8192)),
    ("capcross8192", capcross(8192)),
]
def med(v):
    v = sorted(v)
    return v[len(v)//2] if v else 0
print("fixture rows_chunks requests distinct_blocks distinct_rows repeat_groups "
      "chunk_delta_min/med/max firstread_dist_min/med/max")
for name, rows in fixtures:
    chunks = [rows[c*2048:(c+1)*2048] for c in range((len(rows)+2047)//2048)]
    cbl = [sorted(set(r//ROWS for r in ch)) for ch in chunks]
    first_chunk, first_pos, order_pos = {}, {}, {}
    order = []
    for ci, cb in enumerate(cbl):
        for b in cb:
            if b not in first_chunk:
                first_chunk[b] = ci
                order_pos[b] = len(order)
                order.append(b)
    deltas, dists = [], []
    prior = set()
    repeat_groups = 0
    for ci, cb in enumerate(cbl):
        for b in cb:
            if b in prior:
                repeat_groups += 1
                deltas.append(ci - first_chunk[b])
                dists.append(len(order) - 1 - order_pos[b])  # reads after first
        prior.update(cb)
    blocks = set(r//ROWS for r in rows)
    print(f"{name:13s} {len(chunks):2d} {len(rows):6d} {len(blocks):6d} "
          f"{len(set(rows)):6d} {repeat_groups:6d} "
          f"{min(deltas) if deltas else 0}/{med(deltas)}/{max(deltas) if deltas else 0} "
          f"{min(dists) if dists else 0}/{med(dists)}/{max(dists) if dists else 0}")
print()
print("arm reads/bytes/order accounting at qd64 (rowsink):")
def load(path):
    d = {}
    for line in open(path):
        if line.startswith("case="):
            kv = dict(t.split("=", 1) for t in line.split() if "=" in t)
            d[kv["case"]] = kv
    return d
arms = ["orig", "mc13", "upfront", "d216", "d274"]
for case in ("cold512", "cold8192", "bound512", "bound8192", "dup512",
             "dup8192", "dupx8192", "allsame512", "collide8192", "evict8192",
             "capcross8192"):
    print(case)
    for a in arms:
        kv = load(f"logs/suite_{a}_qd64_final.txt")[case + "/rowsink"]
        subs, dist = int(kv["subs"]), int(kv["distinct"])
        print(f"  {a:8s} subs={subs:6d} distinct={dist:6d} extra_reads={subs-dist:5d} "
              f"bytes={int(kv['bytes']):10d} offfirst={kv['offfirst']}")
