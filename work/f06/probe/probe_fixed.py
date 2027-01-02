#!/usr/bin/env python3
"""F06 probe on the fixed local copy: the same three checks as probe.py."""
import itertools
import math
import sys
from fractions import Fraction

sys.path.insert(0, "/tmp/hm-delivery-study.CoKUaGGX/work/f06/src")
import replay_gate as rg

print("=" * 72)
print("FIX 1  strict rank survives normalization")
print("=" * 72)
raw = [-1.0, -0.9999999999999999, -1.330892889761888]
shift = math.log(math.fsum(math.exp(v) for v in raw))
probs = [math.exp(v - shift) for v in raw]
for label, sampling in (
    ("greedy", {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}),
    ("top_k=1", {"temperature": 1.0, "top_k": 1, "top_p": 1.0, "min_p": 0.0}),
    ("top_p=1e-8", {"temperature": 1.0, "top_k": 0, "top_p": 1e-8, "min_p": 0.0}),
    ("top_p=0.5", {"temperature": 1.0, "top_k": 0, "top_p": 0.5, "min_p": 0.0}),
):
    print("  support[%s] = %s" % (label, sorted(rg._effective_support(raw, sampling, probs))))
print("  greedy emitted 0 rejected?", end=" ")
try:
    rg._validate_selection(raw, 0, {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}, probs)
    print("NO  <-- still unsound")
except rg.InvalidEvidence as exc:
    print("yes (%s)" % exc)
print("  greedy emitted 1 accepted?", end=" ")
try:
    rg._validate_selection(raw, 1, {"temperature": 0.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}, probs)
    print("yes")
except rg.InvalidEvidence as exc:
    print("NO (%s) <-- regression" % exc)

print()
print("=" * 72)
print("FIX 2  min_p decided on exact integer ratios")
print("=" * 72)
base = [-0.49648450649533293, -1.1896316870552783, -2.4418471603275536]
up = list(base)
up[1] = math.nextafter(base[1], math.inf)
sampling = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.5}
for name, vec in (("base", base), ("+1ulp", up)):
    probs = [math.exp(v) for v in vec]
    support = sorted(rg._effective_support(vec, sampling, probs))
    oracle = [i for i, p in enumerate(probs)
              if Fraction(p) >= Fraction(0.5) * Fraction(max(probs))]
    print("  %-6s support=%s integer-ratio oracle=%s match=%s" % (
        name, support, oracle, support == oracle))

print()
print("=" * 72)
print("FIX 3  TV permutation invariance")
print("=" * 72)
a, b = -0.6931471805599453, -0.6931491805619453
x, y = -19.33697147582652, -19.336971482515377
z, w = -19.33697147582655, -13.831639939856377
L = [a, b, x, y, x, z, w]
R = [b, a, y, x, z, x, w]
SAMPLING = {"temperature": 1.0, "top_k": 0, "top_p": 1.0, "min_p": 0.0}
full, eff = set(), set()
for perm in itertools.permutations(range(7)):
    left = [L[i] for i in perm]
    right = [R[i] for i in perm]
    m = rg._distribution_metrics(left, 0, right, 0, 7, SAMPLING, SAMPLING, 0.0, 0.0)
    full.add(m[1])
    eff.add(m[3])
print("  distinct full_tv over 5040 permutations:", [repr(v) for v in sorted(full)])
print("  distinct eff_tv  over 5040 permutations:", [repr(v) for v in sorted(eff)])
print("  every permutation verdict_fail:", {v > rg.TOTAL_VARIATION_TOLERANCE for v in full})
print("  exact fsum reference:", repr(0.5 * math.fsum(
    abs(math.exp(l) - math.exp(r)) for l, r in zip(L, R))))