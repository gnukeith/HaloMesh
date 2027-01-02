#!/usr/bin/env python3
"""F06 residual measurement.

1. How often does the finite min_p model (exact decision on rounded
   probabilities) disagree with the ideal real predicate l_i - l_max >= ln(min_p)?
2. How often does the published rounded-log rule disagree with the same ideal?
3. How often does subtracting a nonzero mass shift collapse a 1-ULP gap?
"""
import math
import random
from decimal import Decimal, getcontext
from fractions import Fraction

getcontext().prec = 80
rng = random.Random(99)


def ideal(l_i, l_max, min_p):
    return (Decimal(l_i) - Decimal(l_max)) >= Decimal(min_p).ln()


def finite(l_max, l_i, min_p):
    vector = [l_max, l_i]
    total = math.fsum(math.exp(v) for v in vector)
    shift = math.log(total)
    probabilities = [math.exp(v - shift) for v in vector]
    return Fraction(probabilities[1]) >= Fraction(min_p) * Fraction(probabilities[0])


def published(l_max, l_i, min_p):
    return l_i >= l_max + math.log(min_p)


boundary = {"n": 0, "finite": 0, "published": 0}
generic = {"n": 0, "finite": 0, "published": 0}

for _ in range(200000):
    l_max = rng.uniform(-3.0, -0.01)
    min_p = rng.choice([0.5, 0.1, 0.25, 0.75, 0.9, 0.05, rng.random()])
    target = l_max + math.log(min_p)
    delta = rng.choice([0, 1, -1, 2, -2, 3, -3]) * math.ulp(target)
    l_i = target + delta
    truth = ideal(l_i, l_max, min_p)
    boundary["n"] += 1
    boundary["finite"] += finite(l_max, l_i, min_p) != truth
    boundary["published"] += published(l_max, l_i, min_p) != truth

for _ in range(200000):
    l_max = rng.uniform(-3.0, -0.01)
    min_p = rng.choice([0.5, 0.1, 0.25, 0.75, 0.9, 0.05, rng.random()])
    l_i = rng.uniform(-6.0, 0.0)
    truth = ideal(l_i, l_max, min_p)
    generic["n"] += 1
    generic["finite"] += finite(l_max, l_i, min_p) != truth
    generic["published"] += published(l_max, l_i, min_p) != truth

for name, bucket in (("boundary-targeted", boundary), ("generic random", generic)):
    print("%-18s n=%d  finite-model disagreements=%d (%.4f%%)  "
          "published-log-rule disagreements=%d (%.4f%%)" % (
              name, bucket["n"], bucket["finite"], 100.0 * bucket["finite"] / bucket["n"],
              bucket["published"], 100.0 * bucket["published"] / bucket["n"]))

collapsed = 0
total = 0
for _ in range(200000):
    a = rng.uniform(-20.0, 0.0)
    b = math.nextafter(a, math.inf)
    if a == b:
        continue
    shift = rng.uniform(0.0, 1e-6)
    total += 1
    if (a - shift) == (b - shift):
        collapsed += 1
print("1-ULP pairs collapsed by subtracting a random shift in (0, 1e-6): "
      "%d of %d (%.2f%%)" % (collapsed, total, 100.0 * collapsed / total))