import importlib.util, math, random, sys
from fractions import Fraction
sys.dont_write_bytecode = True
BASE = "/workspace/HaloMesh/work/d81"

def load_gate(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(mod)
    return mod
f06 = load_gate(BASE + "/copies/f06/replay_gate.py", "f06g")
d63 = load_gate(BASE + "/copies/d63/replay_gate.py", "d63g")

# Search 2-token valid vectors with distinct raw logprobs that collapse after d63 normalization
rng = random.Random(314159)
found = []
# systematic: fix first lp and second lp around it; scale/shift so sum near 1 by solving l1 = log(1 - exp(l0)) when l0 negative
# We need both <=0. For each x in [-50, -1e-9], compute y=log1p(-exp(x)) such that exp(x)+exp(y)=1 exactly-ish.
# Then perturb x and/or y by ulps and adjust? Raw vectors from log(q), log(1-q) have sum near1.
for _ in range(200000):
    # random q in (0,1), use logs; pick logq / log1p(-q) as raw logprobs
    q = rng.random()
    if q == 0.0 or q == 1.0: continue
    x = math.log(q)
    y = math.log1p(-q)
    if x > 0 or y > 0: continue
    # perturb one by k ulps while keep sum valid (sum change exp * relative <=1e-16)
    xp = x
    if rng.random() < 0.5:
        xp = math.nextafter(x, rng.choice([-math.inf, math.inf]))
        if xp > 0: continue
    vec = [xp, y]
    ps = math.fsum(math.exp(v) for v in vec)
    if abs(ps - 1.0) > 1e-6: continue
    if vec[0] == vec[1]: continue
    shift = math.log(ps)
    if (vec[0] - shift) != (vec[1] - shift):
        continue
    # d63 collapses distinct raw values. verify raw order distinct, f06/d63 effective support differs
    hi = 0 if vec[0] > vec[1] else 1
    lo = 1 - hi
    if found:
        # keep smallest by |sum|? just keep first few minimal bit pattern? 
        pass
    found.append(tuple(vec))
    if len(found) >= 10: break
print("2-token rank collapse found:", len(found))
for f in found[:3]:
    vec = list(f); ps = math.fsum(math.exp(v) for v in vec); shift = math.log(ps)
    print(" vec", [repr(x) for x in vec], "shift", repr(shift), "norm", [repr(x-shift) for x in vec])
    # verify d63 vs f06 validation
    samp = {"temperature":0.7,"top_p":1.0,"top_k":1,"min_p":0.0}
    for g, name in ((f06,"f06"),(d63,"d63")):
        probs = [math.exp(v - shift) for v in vec]
        sup = g._effective_support(vec, samp, probs) if name=="f06" else g._effective_support([v-shift for v in vec], samp)
        print("  ", name, "topk1 support", sup)

# Search f06 min_p equality boundary cases where naive rounded product > filter differs from exact
# Direct helper: random probability vectors with powers of two / small values; find p == fl(min_p*peak) with exact predicate True
count_eq = 0
examples = []
for _ in range(300000):
    peak = math.ldexp(rng.randrange(1, 1 << 53), rng.choice([-1074, -1000, -100, -53, -20, -1]))
    if peak > 1.5: continue
    # choose p around peak: random smaller probability
    p = math.ldexp(rng.randrange(1, 1 << 53), rng.choice([-1074, -1000, -100, -53, -20, -1]))
    if p > peak: p, peak = peak, p
    if p == 0 or peak == 0: continue
    # try min_p ratios near p/peak
    exact_ratio = Fraction(p) / Fraction(peak)
    rf = float(exact_ratio)
    for mp in [rf, math.nextafter(rf, 0.0), math.nextafter(rf, 1.0)]:
        if not (0.0 < mp < 1.0): continue
        limit = mp * peak
        if p == limit:
            exact_keep = Fraction(p) >= Fraction(mp) * Fraction(peak)
            naive_keep = p > limit
            if exact_keep != naive_keep:
                count_eq += 1
                if len(examples) < 8:
                    examples.append((p, peak, mp, exact_keep, naive_keep))
print("min_p equality divergence examples count:", count_eq)
for e in examples:
    p, peak, mp, ek, nk = e
    print(" p", repr(p), "peak", repr(peak), "mp", repr(mp), "exact", ek, "naive", nk)
    probs = [peak, p]; vec = [0.0, -1.0]
    got = f06._min_p_filter(probs, {0,1}, mp)
    want = {i for i,q in enumerate(probs) if Fraction(q) >= Fraction(mp)*Fraction(peak)}
    print("  f06 support", got, "want", want)

# Also d63 min_p log-space threshold comparison for same example maybe d63 differs?
