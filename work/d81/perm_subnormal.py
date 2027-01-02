import importlib.util, math, random, sys, itertools
from fractions import Fraction
sys.dont_write_bytecode = True
BASE = "/workspace/HaloMesh/work/d81"
spec = importlib.util.spec_from_file_location("f06_gate", BASE + "/copies/f06/replay_gate.py")
rg = importlib.util.module_from_spec(spec); spec.loader.exec_module(rg)

def fsum_ref(vals):
    return float(sum((Fraction(v) for v in vals), Fraction(0)))

def exact_oracle_pair(left_logs, right_logs, lshift=None, rshift=None):
    # p = exp(lp - shift); caller passes shifts consistently
    lp = [math.exp(l - lshift) for l in left_logs]
    rp = [math.exp(r - rshift) for r in right_logs]
    diffs = [abs(float(Fraction(a)-Fraction(b))) for a,b in zip(lp,rp)]
    for a,b,d in zip(lp,rp,diffs):
        assert abs(a-b) == d
    return max(diffs), 0.5*fsum_ref(diffs), lp, rp

# 1. all permutations of TV vectors with full controls; direct _distribution_metrics
TV_LEFT = [-0.6931471805599453, -0.6931491805619453, -19.33697147582652, -19.336971482515377, -19.33697147582652, -19.33697147582655, -13.831639939856377]
TV_RIGHT = [-0.6931491805619453, -0.6931471805599453, -19.336971482515377, -19.33697147582652, -19.33697147582655, -19.33697147582652, -13.831639939856377]
sampling = {"temperature": 0.7, "top_p": 1.0, "top_k": 0, "min_p": 0.0}
# compute shifts via fsum exp
def shift_of(vec):
    raw = [math.exp(x) for x in vec]
    assert math.fsum(raw) == fsum_ref(raw)
    return math.log(math.fsum(raw))
n = len(TV_LEFT)
# baseline vector and right vector raw masses; permuting both preserves each shift
one = []
for perm in itertools.permutations(range(n)):
    lv = [TV_LEFT[i] for i in perm]
    rv = [TV_RIGHT[i] for i in perm]
    ls = shift_of(lv); rs = shift_of(rv)
    # use array('d') like gate
    from array import array
    la = array('d', lv); ra = array('d', rv)
    res = rg._distribution_metrics(la, 0, ra, 0, n, sampling, sampling, ls, rs)
    one.append(res)
uniq = set(one)
print("TV all perms distinct results:", len(uniq), list(uniq)[:2])
print("TV expected fields == oracle:", uniq.pop())

# 2. random permutations of mixed subnormal/normal differences and shifts
rng = random.Random(111)
for t in range(100):
    n = rng.randint(2, 10)
    # choose left probabilities with one big + tiny/subnormals; derive logprobs via log and normalize? Use vector logs directly valid-ish (helper doesn't validate)
    # Construct valid raw logprobs vectors summing near1
    def mk(logs):
        raw = [math.exp(x) for x in logs]
        ps = math.fsum(raw); sh = math.log(ps)
        return [math.exp(x - sh) for x in logs], sh
    # choose two token probs p0,p1, rest tiny via logprob directly
    mode = rng.randrange(3)
    if mode == 0:
        lv = [0.0, math.log(rng.uniform(0.1,0.9))]
        lv.append(math.log(1.0 - math.exp(lv[1])))
    elif mode == 1:
        lp_tiny = math.log(5e-324)
        lv = [0.0, rng.choice([lp_tiny, math.log(1e-323), math.log(1e-322), -740.0])]
    else:
        lv = [0.0] + [float(-rng.uniform(0, 8)) for _ in range(n-1)]
    # right differs slightly in some entries
    rv = []
    for x in lv:
        if rng.random() < 0.5 and x < 0:
            rv.append(min(0.0, math.nextafter(x, rng.choice([-math.inf, math.inf]))))
        else:
            rv.append(x)
    # ensure raw mass valid both
    ok = True
    for v in (lv, rv):
        raw = [math.exp(x) for x in v]
        ps = math.fsum(raw)
        if not (abs(ps - 1.0) <= 1e-6 and max(v) <= 0): ok = False
    if not ok:
        continue
    ls = shift_of(lv); rs = shift_of(rv)
    perm = list(range(len(lv))); rng.shuffle(perm)
    lv2 = [lv[i] for i in perm]; rv2 = [rv[i] for i in perm]
    from array import array
    a = rg._distribution_metrics(array('d', lv), 0, array('d', rv), 0, len(lv), sampling, sampling, ls, rs)
    b = rg._distribution_metrics(array('d', lv2), 0, array('d', rv2), 0, len(lv2), sampling, sampling, ls, rs)
    if a != b:
        print("PERM METRIC FAIL", lv, rv, perm, a, b)
        break
    # full metrics oracle
    lp = [math.exp(x - ls) for x in lv]; rp = [math.exp(x - rs) for x in rv]
    diffs = [abs(float(Fraction(x)-Fraction(y))) for x,y in zip(lp,rp)]
    want_max = max(diffs); want_tv = 0.5*fsum_ref(diffs)
    # supports full (no filters) so effective mass fsum all
    lmass = fsum_ref(lp); rmass = fsum_ref(rp)
    ed = [abs(float(Fraction(float(Fraction(x)/Fraction(lmass)))-Fraction(float(Fraction(y)/Fraction(rmass))))) for x,y in zip(lp,rp)]
    want_emax=max(ed); want_etv=0.5*fsum_ref(ed)
    if a[0] != want_max or a[1] != want_tv or a[2] != want_emax or a[3] != want_etv:
        print("ORACLE METRIC FAIL", lv, rv, a, (want_max, want_tv, want_emax, want_etv))
        break
else:
    print("random permutation/subnormal metrics ok")

# 3. Explicit subnormal field values via helper (valid vectors)
lp_tiny = math.log(5e-324); lp_2tiny = math.log(1e-323)
for left, right in [([0.0, lp_tiny, lp_tiny], [0.0, lp_2tiny, -1000.0]),
                    ([0.0, lp_tiny], [0.0, lp_tiny]),
                    ([math.log(0.5), math.log(0.25), math.log(0.25)], [math.log(0.5), math.log(0.25), math.log(0.25)])]:
    ls = shift_of(left); rs = shift_of(right)
    a = rg._distribution_metrics(__import__('array').array('d', left), 0, __import__('array').array('d', right), 0, len(left), sampling, sampling, ls, rs)
    print("sub", left, right, "res", a)
