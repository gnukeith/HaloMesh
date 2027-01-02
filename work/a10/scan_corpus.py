#!/usr/bin/env python3
"""Read-only corpus probe: exact-duplicate structure of the upstream snapshots.

Diagnostic only, not part of the study harness. Prints counts; persists nothing.
"""
import collections, hashlib, os, sys

ROOT = sys.argv[1]
EXTS = (".py", ".rs", ".cpp", ".hpp", ".h", ".cu", ".cuh", ".hip", ".c", ".cc")
MAXB = 64 * 1024

g = collections.defaultdict(list)
n = 0
for dirpath, dirnames, filenames in os.walk(ROOT):
    dirnames[:] = [d for d in dirnames if d != ".git"]
    for fn in filenames:
        if not fn.endswith(EXTS):
            continue
        p = os.path.join(dirpath, fn)
        try:
            st = os.stat(p)
        except OSError:
            continue
        if st.st_size == 0 or st.st_size > MAXB:
            continue
        h = hashlib.sha256()
        try:
            with open(p, "rb") as f:
                for chunk in iter(lambda: f.read(1 << 16), b""):
                    h.update(chunk)
        except OSError:
            continue
        rel = os.path.relpath(p, ROOT)
        g[h.hexdigest()].append(rel)
        n += 1

dups = {k: v for k, v in g.items() if len(v) > 1}
cross = {k: v for k, v in dups.items()
         if len({p.split(os.sep)[0] for p in v}) > 1}
print("files hashed            :", n)
print("distinct contents       :", len(g))
print("duplicate groups        :", len(dups))
print("  files in dup groups   :", sum(len(v) for v in dups.values()))
print("  cross-repo groups     :", len(cross))
print("  files in cross groups :", sum(len(v) for v in cross.values()))
pairs = collections.Counter()
for v in cross.values():
    rs = sorted({p.split(os.sep)[0] for p in v})
    for i in range(len(rs)):
        for j in range(i + 1, len(rs)):
            pairs[(rs[i], rs[j])] += 1
print("cross-repo pair counts  :", dict(pairs.most_common(12)))
for k, v in list(cross.items())[:8]:
    print("  e.g.", sorted(v)[:4])
