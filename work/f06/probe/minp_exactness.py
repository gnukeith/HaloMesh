#!/usr/bin/env python3
"""F06 probe: the min_p band fast path must agree with exact integer ratios.

Compares three decisions for random and boundary-targeted binary64 inputs:
  * the shipped _min_p_filter (float band + exact tie-break),
  * the pure exact _at_least path,
  * an independent fractions.Fraction oracle (integer ratios).
"""
import math
import random
import sys
from fractions import Fraction

sys.path.insert(0, "/tmp/hm-delivery-study.CoKUaGGX/work/f06/src")
import replay_gate as rg

rng = random.Random(4242)
checked = 0
mismatch_filter_exact = 0
mismatch_filter_fraction = 0
mismatch_exact_fraction = 0
ambiguous = 0

def cases():
    for _ in range(60000):
        min_p = rng.choice([0.5, 0.1, 0.25, 0.75, 0.9, 0.01, rng.random()])
        peak = rng.choice([
            rng.random(),
            math.exp(rng.uniform(-700, 0)),
            math.nextafter(rng.random(), 0.0),
        ])
        product = min_p * peak
        mode = rng.randrange(5)
        if mode == 0:
            probability = product
        elif mode == 1:
            probability = math.nextafter(product, math.inf)
        elif mode == 2:
            probability = math.nextafter(product, -math.inf)
        elif mode == 3:
            probability = product * (1.0 + rng.uniform(-1e-15, 1e-15))
        else:
            probability = rng.choice([rng.random(), math.exp(rng.uniform(-700, 0))])
        yield min_p, peak, probability, product


for min_p, peak, probability, product in cases():
    if probability == product:
        ambiguous += 1
    exact = rg._at_least(probability, *rg._min_p_limit(min_p, peak))
    kept = 0 in rg._min_p_filter([probability, peak], {0, 1}, min_p)
    oracle = Fraction(probability) >= Fraction(min_p) * Fraction(peak)
    checked += 1
    if kept != exact:
        mismatch_filter_exact += 1
    if kept != oracle:
        mismatch_filter_fraction += 1
    if exact != oracle:
        mismatch_exact_fraction += 1

print("cases checked                     :", checked)
print("cases with p == fl(min_p*peak)    :", ambiguous)
print("filter vs exact integer path      :", mismatch_filter_exact, "mismatches")
print("filter vs Fraction oracle         :", mismatch_filter_fraction, "mismatches")
print("exact path vs Fraction oracle     :", mismatch_exact_fraction, "mismatches")

# the assigned adversarial pair, end to end
base = [-0.49648450649533293, -1.1896316870552783, -2.4418471603275536]
raised = list(base)
raised[1] = math.nextafter(base[1], math.inf)
for name, vector in (("base", base), ("raised", raised)):
    probabilities = [math.exp(v) for v in vector]
    kept = sorted(rg._min_p_filter(probabilities, {0, 1, 2}, 0.5))
    oracle = sorted(
        i for i, p in enumerate(probabilities)
        if Fraction(p) >= Fraction(0.5) * Fraction(max(probabilities))
    )
    print("  %-6s kept=%s fraction_oracle=%s agree=%s" % (
        name, kept, oracle, kept == oracle))