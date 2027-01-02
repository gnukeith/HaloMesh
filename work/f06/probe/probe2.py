#!/usr/bin/env python3
"""F06 probe 2: does the naive TV accumulation in d63 depend on summation order?

Enumerates every permutation of the 7 vocabulary positions, applied to BOTH
vectors of the supplied pair, and reports the distinct full/effective TV values
produced by the published _distribution_metrics.
"""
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

full_values = {}
eff_values = {}
max_values = {}
flips = []
for perm in itertools.permutations(range(7)):
    left = [L[i] for i in perm]
    right = [R[i] for i in perm]
    m = rg._distribution_metrics(left, 0, right, 0, 7, SAMPLING, SAMPLING)
    full_values.setdefault(m[1], []).append(perm)
    eff_values.setdefault(m[3], []).append(perm)
    max_values.setdefault(m[0], []).append(perm)
    if m[1] > rg.TOTAL_VARIATION_TOLERANCE:
        flips.append((perm, m[1]))

print("distinct full_tv values:", len(full_values))
for value, perms in sorted(full_values.items()):
    print("   %r  count=%d  verdict_fail=%s  example=%s" % (
        value, len(perms), value > rg.TOTAL_VARIATION_TOLERANCE, perms[0]))
print("distinct effective_tv values:", len(eff_values))
for value, perms in sorted(eff_values.items()):
    print("   %r  count=%d  verdict_fail=%s  example=%s" % (
        value, len(perms), value > rg.TOTAL_VARIATION_TOLERANCE, perms[0]))
print("distinct full_max values:", len(max_values))
for value, perms in sorted(max_values.items()):
    print("   %r  count=%d" % (value, len(perms)))

print("permutations whose naive full_tv exceeds tolerance:", len(flips))
for perm, value in flips[:5]:
    print("   ", perm, repr(value))

# reference: correctly rounded (fsum) TV for the same term multiset
terms = [abs(math.exp(l) - math.exp(r)) for l, r in zip(L, R)]
print("term multiset:", [repr(t) for t in terms])
print("fsum tv        :", repr(0.5 * math.fsum(terms)))
print("fsum tv > 1e-6 :", 0.5 * math.fsum(terms) > rg.TOTAL_VARIATION_TOLERANCE)

# how far is the naive order-dependent value from the exact one, in ULPs
exact = 0.5 * math.fsum(terms)
for value in sorted(full_values):
    print("   naive %r  exact %r  delta %r  ulps %.1f" % (
        value, exact, exact - value, (exact - value) / math.ulp(exact)))