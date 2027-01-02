#!/usr/bin/env python3
"""Compare d217 failure-matrix call lines between two arms."""
import sys
from pathlib import Path

def load(path):
    d = {}
    for line in Path(path).read_text().splitlines():
        if not line.startswith("call="):
            continue
        kv = {}
        for tok in line.split():
            if "=" in tok:
                k, v = tok.split("=", 1)
                kv[k] = v
        d[kv["call"]] = kv
    return d

a = load(sys.argv[1]); b = load(sys.argv[2])
na, nb = sys.argv[3], sys.argv[4]
strict = ["status","ready","pub_n","pub_seq","cancel","cb_bad","cb_rows",
          "cb_depth","cb_reentry","oracle","reader_failed","pending","queued",
          "cqback","slot_active","fault","malformed"]
info = ["subs","comps","submit_calls","distinct","offhash","offfirst",
        "scattered","reqs","blocks","ring_sq","ring_cq","first_submit_ns",
        "wall_ns","sink","tier1"]
ndiff = 0
ninfo = 0
print("%-42s %s" % ("call", "differences"))
for k in a:
    if k not in b:
        print("MISSING in %s: %s" % (nb, k)); ndiff += 1; continue
    x, y = a[k], b[k]
    sd = [f for f in strict if x.get(f) != y.get(f)]
    idf = [f for f in info if x.get(f) != y.get(f)]
    if sd or idf:
        parts = []
        if sd:
            parts.append("STRICT " + ", ".join("%s:%s->%s" % (f, x.get(f), y.get(f)) for f in sd))
        if idf:
            parts.append("info " + ", ".join("%s:%s->%s" % (f, x.get(f), y.get(f)) for f in idf))
        print("%-42s %s" % (k, " | ".join(parts)))
        if sd: ndiff += 1
        if idf: ninfo += 1
print()
print("calls=%d strict_diff_calls=%d info_diff_calls=%d" % (len(a), ndiff, ninfo))
