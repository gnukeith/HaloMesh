#!/usr/bin/env python3
"""F06 exploratory probe: reproduce the three suspected numerical errors in the
published d63 offline comparator (read-only input, imported from orig/)."""
import math
import sys
from decimal import Decimal, getcontext
from fractions import Fraction

sys.path.insert(0, "/tmp/hm-delivery-study.CoKUaGGX/work/f06/orig")
import replay_gate as rg

getcontext().prec = 80

print("=" * 72)
print("PROBE 1  strict rank through normalization")
print("=" * 72)
lp = [-1.0, -0.9999999999999999, -1.330892889761888]
s = math.fsum(math.exp(v) for v in lp)
shift = math.log(s)
norm = [v - shift for v in lp]
print("raw       ", [repr(v) for v in lp])
print("fsum exp  ", repr(s))
print("shift     ", repr(shift))
print("normalized", [repr(v) for v in norm])
print("strict rank preserved (norm[1]>norm[0]>norm[2]):", norm[1] > norm[0] > norm[2])
print("greedy argmax on normalized:", min(i for i, v in enumerate(norm) if v == max(norm)))
for label, sampling in (
    ("greedy", {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}),
    ("top_k=1", {"temperature": 1.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0}),
    ("top_p=0.5", {"temperature": 1.0, "top_k": 0, "top_p": 0.5, "min_p": 0.0}),
):
    print("  support[%s] normalized=%s raw=%s" % (
        label, sorted(rg._effective_support(norm, sampling)),
        sorted(rg._effective_support(lp, sampling))))

print()
print("=" * 72)
print("PROBE 2  min_p boundary, one ULP apart")
print("=" * 72)
base = [-0.49648450649533293, -1.1896316870552783, -2.4418471603275536]
up = list(base)
up[1] = math.nextafter(base[1], math.inf)
sampling = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.5}
thr = max(base) + math.log(0.5)
print("float threshold      ", repr(thr))
print("base[1]              ", repr(base[1]), " >= thr:", base[1] >= thr)
print("nextafter(base[1])   ", repr(up[1]), " >= thr:", up[1] >= thr)
print("support base         ", sorted(rg._effective_support(base, sampling)))
print("support +1ulp        ", sorted(rg._effective_support(up, sampling)))
print("code distinguishes?  ", rg._effective_support(base, sampling) != rg._effective_support(up, sampling))

ln2 = Decimal(2).ln()
for name, vec in (("base", base), ("up", up)):
    d = Decimal(vec[1]) - Decimal(vec[0])
    print("  exact real  lp1-lp0 = %s" % (d,))
    print("              vs -ln2 = %s  -> keep=%s" % (-ln2, d >= -ln2))

for name, vec in (("base", base), ("up", up)):
    p = [math.exp(v) for v in vec]
    pmax = max(p)
    keep_frac = Fraction(p[1]) >= Fraction(0.5) * Fraction(pmax)
    print("  finite model p1=%r pmax=%r  p1 >= 0.5*pmax : %s (exact Fraction)" % (
        p[1], pmax, keep_frac))
    print("     p1/pmax as exact ratio >= 1/2 -> %s" % (Fraction(p[1]) / Fraction(pmax) >= Fraction(1, 2),))

print()
print("=" * 72)
print("PROBE 3  TV permutation invariance")
print("=" * 72)
a, b = -0.6931471805599453, -0.6931491805619453
x, y = -19.33697147582652, -19.336971482515377
z, w = -19.33697147582655, -13.831639939856377
L = [a, b, x, y, x, z, w]
R = [b, a, y, x, z, x, w]
sampling = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}
print("probs L", [repr(math.exp(v)) for v in L])
print("probs R", [repr(math.exp(v)) for v in R])


def metrics(left, right):
    return rg._distribution_metrics(left, 0, right, 0, len(left), sampling, sampling)


def tv_fsum(left, right):
    ps = [abs(math.exp(l) - math.exp(r)) for l, r in zip(left, right)]
    return 0.5 * math.fsum(ps)


m0 = metrics(L, R)
print("base metrics (full_max, full_tv, eff_max, eff_tv, support_diff):")
print("   ", [repr(v) for v in m0])
print("    full_tv > 1e-6 ?", m0[1] > 1e-6, "   fsum tv:", repr(tv_fsum(L, R)),
      " fsum>1e-6 ?", tv_fsum(L, R) > 1e-6)

for perm_name, perm in (("identity", ()), ("swap01", ((0, 1),)), ("swap23", ((2, 3),)),
                        ("swap45", ((4, 5),)), ("all three", ((0, 1), (2, 3), (4, 5)))):
    left = list(L)
    right = list(R)
    for i, j in perm:
        left[i], left[j] = left[j], left[i]
        right[i], right[j] = right[j], right[i]
    m = metrics(left, right)
    print("  %-10s full_tv=%r verdict_fail=%s  eff_tv=%r  support_diff=%s" % (
        perm_name, m[1], m[1] > 1e-6, m[3], m[4]))