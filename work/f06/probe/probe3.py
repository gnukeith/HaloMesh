#!/usr/bin/env python3
"""F06 probe 3: which involutions (products of disjoint pair swaps) applied to
both vectors change the published TV verdict?"""
import itertools
import math
import sys

sys.path.insert(0, "/tmp/hm-delivery-study.CoKUaGGX/work/f06/orig")
import replay_gate as rg

a, b = -0.6931471805599453, -0.6931491805619453
x, y = -19.33697147582652, -19.336971482515377
z, w = -19.33697147582655, -13.831639939856377
L = [a, b, x, y, x, z, w]
R = [b, a, y, x, z, x, w]
SAMPLING = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}


def involutions(n):
    """All permutations that are products of disjoint transpositions."""
    if n == 0:
        yield ()
        return
    for rest in involutions(n - 1):
        yield (n - 1,) + rest
    for j in range(n - 1):
        for rest in involutions(n - 2):
            perm = list(rest)
            perm = [p if p < j else p + 1 for p in perm]
            yield tuple(perm[:j] + [n - 1, j] + perm[j:])


def metrics(perm):
    left = [L[i] for i in perm]
    right = [R[i] for i in perm]
    return rg._distribution_metrics(left, 0, right, 0, 7, SAMPLING, SAMPLING)


groups = {}
for perm in involutions(7):
    m = metrics(perm)
    groups.setdefault(m[1] > rg.TOTAL_VARIATION_TOLERANCE, []).append((perm, m[1]))

print("involutions (pair-swap products) of 7 positions:", sum(len(v) for v in groups.values()))
for verdict, items in sorted(groups.items()):
    print("  verdict_fail=%s count=%d" % (verdict, len(items)))
    for perm, value in items[:6]:
        swaps = [(i, j) for i, j in enumerate(perm) if i < j]
        print("     perm=%s swaps=%s full_tv=%r" % (perm, swaps, value))

print()
print("identity:", repr(metrics(tuple(range(7)))[1]))
print("named pair swaps from the assignment:")
for swaps in ([(0, 1)], [(2, 3)], [(4, 5)], [(0, 1), (2, 3), (4, 5)]):
    perm = list(range(7))
    for i, j in swaps:
        perm[i], perm[j] = perm[j], perm[i]
    m = metrics(tuple(perm))
    print("   swaps=%-24s full_tv=%r verdict_fail=%s" % (
        swaps, m[1], m[1] > rg.TOTAL_VARIATION_TOLERANCE))