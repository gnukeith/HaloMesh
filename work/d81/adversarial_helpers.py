import importlib.util, math, random, struct, sys
from fractions import Fraction

def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod

f06 = load("f06_replay", "/workspace/HaloMesh/work/d81/copies/f06/replay_gate.py")

def scaled_exact_ref(v):
    if v == 0.0:
        return 0, -1074  # 0 * 2^-1074, but exponent anchoring arbitrary
    m, e = math.frexp(v)
    return int(m * (1 << 53)), e - 53

# 1. _scaled_exact exact representation
vals = [0.0, -0.0, 5e-324, 1e-323, 2.2250738585072014e-308,
        math.nextafter(0.0, 1.0), math.nextafter(1.0, 0.0), 1.0,
        0.1, 0.5, 0.25, 1.0000001]
for _ in range(20000):
    # random finite positive double bit pattern
    bits = random.getrandbits(64)
    bits &= ~(1 << 63)
    if (bits & 0x7ff0000000000000) == 0x7ff0000000000000:
        continue
    vals.append(struct.unpack('>d', bits.to_bytes(8, 'big'))[0])
for v in vals:
    if v < 0 or math.isnan(v): continue
    m, e = f06._scaled_exact(v)
    if v == 0.0:
        if m != 0: raise SystemExit(f"zero not zero {m}")
    else:
        exact = Fraction(m) * (Fraction(2) ** e)
        if exact != Fraction(v):
            raise SystemExit(f"scaled_exact mismatch {v!r} -> {m},{e} exact {exact}")
print("scaled_exact ok", len(vals))

# 2. _at_least vs Fraction across boundary-rich pairs
def rand_prob():
    r = random.random()
    if r < 0.1: return 0.0
    if r < 0.3:
        return math.ldexp(random.randrange(0, 1 << 52), -1074)  # subnormal
    if r < 0.6:
        return math.ldexp(random.uniform(0.5, 1.0), random.randint(-1074, 0))
    if r < 0.8:
        return random.random()
    return random.choice([1.0, 0.5, 0.25, math.nextafter(1.0, 0.0), 5e-324])

bad_atleast = 0
for _ in range(50000):
    a = rand_prob()
    minp = rand_prob()
    peak = rand_prob()
    if minp <= 0 or peak <= 0: continue
    if minp >= 1.0: minp = math.nextafter(1.0, 0.0)
    lm, le = f06._min_p_limit(minp, peak)
    got = f06._at_least(a, lm, le)
    want = Fraction(a) >= Fraction(minp) * Fraction(peak)
    if got != want:
        print("AT_LEAST MISMATCH", repr(a), repr(minp), repr(peak), got, want, lm, le)
        bad_atleast += 1
        if bad_atleast > 5: raise SystemExit
print("at_least ok, bad=", bad_atleast)

# 3. _effective_support vs Fraction oracle over arbitrary probs and boundaries
def oracle_support(logprobs, probabilities, sampling):
    if sampling["temperature"] == 0.0:
        best = max(logprobs)
        return {min(i for i, v in enumerate(logprobs) if v == best)}
    order = sorted(range(len(logprobs)), key=lambda i: (-logprobs[i], i))
    support = set(range(len(logprobs)))
    if sampling["top_k"] > 0:
        support &= set(order[:sampling["top_k"]])
    if sampling["top_p"] < 1.0:
        total = sum((Fraction(p) for p in probabilities), Fraction(0))
        threshold = Fraction(sampling["top_p"]) * total
        prefix = Fraction(0)
        selected = set()
        for idx in order:
            selected.add(idx)
            prefix += Fraction(probabilities[idx])
            if prefix >= threshold:
                break
        support &= selected
    if sampling["min_p"] > 0.0:
        peak = max(probabilities)
        limit = Fraction(sampling["min_p"]) * Fraction(peak)
        support = {i for i in support if Fraction(probabilities[i]) >= limit}
    return support

def check_case(logprobs, probabilities, sampling, tag):
    got = f06._effective_support(logprobs, sampling, probabilities)
    want = oracle_support(logprobs, probabilities, sampling)
    if got != want:
        print("SUPPORT MISMATCH", tag)
        print(" logprobs", [repr(x) for x in logprobs])
        print(" probs", [repr(x) for x in probabilities])
        print(" sampling", sampling)
        print(" got", got, "want", want)
        return False
    return True

random.seed(987654321)
bad_support = 0
n_cases = 0
for t in range(12000):
    n = random.randint(1, 7)
    # raw logprobs: include ties, extreme negatives, -0.0
    logprobs = []
    for i in range(n):
        r = random.random()
        if r < 0.25:
            lp = -random.choice([0.0, 0.1, 0.5, 1.0, 2.0, 10.0, 100.0])
        elif r < 0.45 and logprobs:
            lp = random.choice(logprobs)
        elif r < 0.65:
            base = -random.choice([700.0, 740.0, 744.0, 745.0, 745.13, 746.0, 1000.0])
            lp = math.nextafter(base, -math.inf) if random.random() < .5 else base
        else:
            lp = -abs(random.uniform(0, 50))
        logprobs.append(lp)
    # probabilities arbitrary positive floats with variety, occasionally zero/subnormal/duplicates
    probs = []
    for i in range(n):
        r = random.random()
        if r < 0.08:
            p = 0.0
        elif r < 0.2:
            p = math.ldexp(random.randrange(0, 1 << 52), random.choice([-1074, -1073, -900]))
            p = min(p, 1.0)
        elif r < 0.35 and probs:
            p = random.choice(probs)
        else:
            p = random.random()
        probs.append(float(p))
    # ensure at least one positive so max not zero (still test all-zero separately maybe)
    if not any(p > 0 for p in probs):
        probs[0] = 1.0
    controls = {
        "temperature": 0.0 if random.random() < 0.05 else random.choice([0.0, 0.7, 1.0]),
        "top_k": random.choice([0, 0, 1, 2, n, n + 1]),
        "top_p": random.choice([1.0, 0.5, 0.75, math.nextafter(1.0, 0.0), math.nextafter(0.5, 1.0), math.nextafter(0.5, 0.0), 5e-324, random.random() or 0.5]),
        "min_p": random.choice([0.0, 0.0, 0.5, math.nextafter(0.5, 1.0), math.nextafter(0.5, 0.0), 1e-320, 5e-324, math.nextafter(1.0, 0.0), random.random() * 0.999]),
    }
    # force temp sampled mostly
    if random.random() < 0.9: controls["temperature"] = 0.7
    n_cases += 1
    if not check_case(logprobs, probs, controls, f"random-{t}"):
        bad_support += 1
        if bad_support >= 10: break

# targeted top_p boundary cases with exact ratios and subnormals
for t in range(4000):
    n = random.randint(1, 6)
    # probability set including subnormals and powers of two to make exact ratios
    probs = []
    for i in range(n):
        r = random.random()
        if r < 0.5:
            p = math.ldexp(random.randrange(1, 1 << 52), random.choice([-1074, -1073, -1072, -1000, -60, -2, -1]))
        else:
            p = math.ldexp(1.0, -random.randint(0, 1074))
        probs.append(p)
    logprobs = [-float(i) for i in range(n)]  # distinct order
    random.shuffle(logprobs)
    total = sum((Fraction(p) for p in probs), Fraction(0))
    if total == 0: continue
    # exact cumulative ratios; choose a prefix boundary ratio then nextafter +- ulp around it
    prefix = Fraction(0)
    cut = random.randint(1, n)
    for idx in sorted(range(n), key=lambda i: (-logprobs[i], i))[:cut]:
        prefix += Fraction(probs[idx])
    ratio = prefix / total
    ratio_f = float(ratio)
    choices = [ratio_f]
    if 0 < ratio_f < 1:
        choices += [math.nextafter(ratio_f, 0.0), math.nextafter(ratio_f, 1.0)]
    for tp in choices:
        if not (0.0 < tp <= 1.0): continue
        controls = {"temperature": 0.7, "top_k": 0, "top_p": tp, "min_p": 0.0}
        # only test when ratios representable, exact oracle
        n_cases += 1
        if not check_case(logprobs, probs, controls, f"topbound-{t}-{tp!r}"):
            bad_support += 1
            if bad_support >= 10: break
    if bad_support >= 10: break

# targeted min_p boundary cases around rounded product and exact product
for t in range(8000):
    n = random.randint(2, 6)
    probs = []
    for i in range(n):
        r = random.random()
        if r < 0.4:
            p = math.ldexp(random.randrange(0, 1 << 52), random.choice([-1074, -1073, -1072, -1000, -70, -10, -1]))
            p = min(p, 1.0)
        else:
            p = random.random()
        probs.append(float(p))
    if max(probs) <= 0: probs[0] = 1.0
    p0 = random.choice(probs)
    peak = max(probs)
    minps = [random.random() * 0.999, math.nextafter(1.0, 0.0), 5e-324, 1e-320]
    if peak > 0 and p0 > 0:
        exact_ratio = Fraction(p0) / Fraction(peak)
        if 0 < exact_ratio < 1:
            rf = float(exact_ratio)
            minps += [rf, math.nextafter(rf, 0.0), math.nextafter(rf, 1.0)]
            # perturb exact ratio to next binary64 values and also exact rational not representable
    logprobs = [-float(i) for i in range(n)]
    for mp in minps:
        if not (0.0 <= mp < 1.0): continue
        controls = {"temperature": 0.7, "top_k": 0, "top_p": 1.0, "min_p": mp}
        n_cases += 1
        if not check_case(logprobs, probs, controls, f"minbound-{t}-{mp!r}"):
            bad_support += 1
            if bad_support >= 10: break
    if bad_support >= 10: break

print("support checks n=", n_cases, "bad=", bad_support)
