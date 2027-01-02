import math, random
from decimal import Decimal, localcontext
from fractions import Fraction

def exact_ln_status(x, prec=200):
    with localcontext() as ctx:
        ctx.prec = prec
        d = Decimal.from_float(x).ln()
        f = float(d)
        # neighbors
        nxt = math.nextafter(f, math.inf); prv = math.nextafter(f, -math.inf)
        mid_up = (Fraction(f) + Fraction(nxt)) / 2
        mid_dn = (Fraction(f) + Fraction(prv)) / 2
        du = mid_up - Fraction(d); dd = Fraction(d) - mid_dn
        return f, du, dd, abs(Fraction(d) - Fraction(f))

for x in [0.26928806563431096, 0.8165604687166957, 0.6255796600931173]:
    f, du, dd, err = exact_ln_status(x)
    print("x", repr(x), "math.log", repr(math.log(x)), "dec", repr(f), "du", float(du), "dd", float(dd), "err", float(err))
    print("  diff", math.log(x) - f, "ulp", math.ulp(f))

# near 1 random sum values
rng = random.Random(9)
bad = 0; amb = 0; n = 0
for _ in range(3000):
    y = 1.0 + rng.uniform(-1e-6, 1e-6)
    n += 1
    f, du, dd, err = exact_ln_status(y)
    if du < Fraction(1, 10**150) or dd < Fraction(1, 10**150):
        amb += 1; continue
    if math.log(y) != f:
        bad += 1
        if bad <= 5:
            print("near1 mismatch", repr(y), repr(math.log(y)), repr(f), float(du), float(dd))
print("near1 checked", n, "mismatch", bad, "ambiguous", amb)

# exp random around [-745, 0]
bad_e = 0; amb_e = 0; n_e = 0
def exact_exp_status(x, prec=200):
    with localcontext() as ctx:
        ctx.prec = prec
        d = Decimal.from_float(x).exp()
        f = float(d)
        if not math.isfinite(f) or f == 0.0:
            return f, None, None
        nxt = math.nextafter(f, math.inf); prv = math.nextafter(f, 0.0)
        mid_up = (Fraction(f) + Fraction(nxt)) / 2
        mid_dn = (Fraction(f) + Fraction(prv)) / 2
        return f, mid_up - Fraction(d), Fraction(d) - mid_dn
for _ in range(5000):
    x = -rng.uniform(0, 745.2)
    f, du, dd = exact_exp_status(x)
    n_e += 1
    if du is None: continue
    if du < Fraction(1, 10**150) or dd < Fraction(1, 10**150):
        amb_e += 1; continue
    if math.exp(x) != f:
        bad_e += 1
        if bad_e <= 5:
            print("exp mismatch", repr(x), repr(math.exp(x)), repr(f), float(du), float(dd))
print("exp checked", n_e, "mismatch", bad_e, "ambiguous", amb_e)
