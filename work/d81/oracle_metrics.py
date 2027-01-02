import importlib.util, math, random, sys
from fractions import Fraction
sys.dont_write_bytecode = True
BASE = "/workspace/HaloMesh/work/d81"
spec = importlib.util.spec_from_file_location("f06_test", BASE + "/copies/f06/test_replay_gate.py")
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
rg = tr.replay_gate

def fsum_ref(vals):
    return float(sum((Fraction(v) for v in vals), Fraction(0)))

def div_ref(a, b):
    return float(Fraction(a) / Fraction(b))

def probs_of(vec):
    raw = [math.exp(lp) for lp in vec]
    ps = math.fsum(raw)
    assert ps == fsum_ref(raw)
    shift = math.log(ps)
    return [math.exp(lp - shift) for lp in vec], shift

def set_vector(ev, role, vec):
    for pi in (0, 1):
        for rep in (0, 1):
            obs = tr.obs_for(ev, role, pi, rep)
            prompt = tr.prompt_for(tr.run_for(ev, role), pi)
            obs["logprobs"] = {
                "complete": True,
                "vocab_size": len(vec),
                "history_token_ids": list(prompt["prompt_token_ids"]) + list(obs["response"]["completion_token_ids"]),
                "positions": [{
                    "prefix_offset": len(prompt["prompt_token_ids"]),
                    "logprobs": list(vec),
                }],
            }

def exact_support(vec, probs, controls):
    if controls["temperature"] == 0.0:
        best = max(vec)
        return {min(i for i, v in enumerate(vec) if v == best)}
    order = sorted(range(len(vec)), key=lambda i: (-vec[i], i))
    support = set(range(len(vec)))
    if controls["top_k"] > 0:
        support &= set(order[:controls["top_k"]])
    if controls["top_p"] < 1.0:
        total = sum((Fraction(p) for p in probs), Fraction(0))
        threshold = Fraction(controls["top_p"]) * total
        prefix = Fraction(0); selected = set()
        for idx in order:
            selected.add(idx); prefix += Fraction(probs[idx])
            if prefix >= threshold: break
        support &= selected
    if controls["min_p"] > 0.0:
        peak = max(probs)
        limit = Fraction(controls["min_p"]) * Fraction(peak)
        support = {i for i in support if Fraction(probs[i]) >= limit}
    return support

def expected_metrics(lvec, rvec, controls):
    lp, lshift = probs_of(lvec)
    rp, rshift = probs_of(rvec)
    # verify independent shift (Fraction sum) if needed
    diffs = [abs(float(Fraction(a) - Fraction(b))) for a, b in zip(lp, rp)]
    # confirm float subtraction is correctly rounded
    for a, b, d in zip(lp, rp, diffs):
        assert abs(a - b) == d
    full_max = max(diffs)
    full_tv = 0.5 * fsum_ref(diffs)
    ls = exact_support(lvec, lp, controls)
    rs = exact_support(rvec, rp, controls)
    lmass = fsum_ref([lp[i] for i in ls])
    rmass = fsum_ref([rp[i] for i in rs])
    ediffs = []
    for i in range(len(lp)):
        lt = div_ref(lp[i], lmass) if i in ls else 0.0
        rt = div_ref(rp[i], rmass) if i in rs else 0.0
        if i in ls: assert lp[i] / lmass == lt
        if i in rs: assert rp[i] / rmass == rt
        ediffs.append(abs(float(Fraction(lt) - Fraction(rt))))
        assert abs(lt - rt) == ediffs[-1]
    emax = max(ediffs)
    etv = 0.5 * fsum_ref(ediffs)
    return {
        "max_abs_probability_difference": full_max,
        "max_total_variation_difference": full_tv,
        "max_effective_abs_probability_difference": emax,
        "max_effective_total_variation_difference": etv,
        "support_diff": ls != rs,
        "ls": ls, "rs": rs, "lp": lp, "rp": rp,
    }

def run_pair(lvec, rvec, controls, emitted):
    ev = tr.base_evidence(
        kind="sampled_diagnostic", vocab_size=len(lvec),
        prompt_token_sequences=([0, 1], [1, 0, 1]),
        completion_ids=[emitted], sampling_controls=dict(controls),
    )
    set_vector(ev, "baseline", lvec)
    set_vector(ev, "candidate", rvec)
    return tr.verify(ev)

def default_controls(overrides):
    c = {"temperature": 0.7, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
         "stop": [], "presence_penalty": 0.0, "frequency_penalty": 0.0}
    c.update(overrides)
    return c

# explicit subnormal vectors
cases = []
# subnormal min: p=[1,5e-324,0] vs [1,1e-323,0]
lp_tiny = math.log(5e-324)
lp_2tiny = math.log(1e-323)
sub_left = [0.0, lp_tiny, -1000.0]
sub_right = [0.0, lp_2tiny, -1000.0]
cases.append(("subnormal-diff", sub_left, sub_right, default_controls({})))
cases.append(("subnormal-diff-perm", [lp_tiny, 0.0, -1000.0], [lp_2tiny, 0.0, -1000.0], default_controls({})))
# subnormal diffs in two positions -> tv=5e-324
cases.append(("subnormal-two", [0.0, lp_tiny, lp_tiny], [0.0, lp_2tiny, -1000.0], default_controls({})))
# different raw mass shifts: max0 vs all negative offset
base = [math.log(0.5), math.log(0.25), math.log(0.25)]
shifted = [min(0.0, v - 4e-7) for v in base]
ps = math.fsum(math.exp(v) for v in shifted)
print("shifted ps", repr(ps), "len", len(shifted))
cases.append(("shift-diff", base, shifted, default_controls({})))
# boundary TV near tolerance, permutation sensitive
TOL = 1e-6
a = [math.log(0.5), math.log(0.25), math.log(0.25)]
b = [math.log(0.5000006), math.log(0.2499997), math.log(0.2499997)]
cases.append(("near-tol", a, b, default_controls({})))
# f06 TV vectors
TV_LEFT = [-0.6931471805599453, -0.6931491805619453, -19.33697147582652, -19.336971482515377, -19.33697147582652, -19.33697147582655, -13.831639939856377]
TV_RIGHT = [-0.6931491805619453, -0.6931471805599453, -19.336971482515377, -19.33697147582652, -19.33697147582655, -19.33697147582652, -13.831639939856377]
cases.append(("tv-vector", TV_LEFT, TV_RIGHT, default_controls({})))
# effective support mismatch cases
cases.append(("support-mismatch-minp", [math.log(0.5), math.log(0.3), math.log(0.2)], [math.log(0.55), math.log(0.25), math.log(0.2)], default_controls({"min_p": 0.5})))
cases.append(("support-mismatch-topp", [math.log(0.5), math.log(0.3), math.log(0.2)], [math.log(0.45), math.log(0.35), math.log(0.2)], default_controls({"top_p": 0.6})))

rng = random.Random(4242)
# add random pairs
for t in range(120):
    n = rng.randint(2, 7)
    def mk():
        mode = rng.randrange(4)
        if mode == 0:
            ws = [rng.random() ** rng.choice([1, 3, 10]) for _ in range(n)]
            s = sum(ws)
            vec = [math.log(w / s) for w in ws]
        elif mode == 1:
            base_lp = math.log(1.0 / n)
            vec = [base_lp] * n
            for _ in range(rng.randint(0, n)):
                i = rng.randrange(n)
                steps = rng.randint(1, 5)
                x = vec[i]
                for _ in range(steps):
                    x = math.nextafter(x, rng.choice([-math.inf, math.inf]))
                vec[i] = min(0.0, x)
        elif mode == 2:
            vec = [0.0] + [float(-rng.uniform(0.001, 12.0)) for _ in range(n - 1)]
        else:
            p = rng.choice([0.5, 0.25, 0.1, 0.9, 0.2])
            rest = (1 - p) / (n - 1)
            vec = [math.log(p)] + [math.log(rest)] * (n - 1)
        if rng.random() < 0.2:
            vec = [min(0.0, v - rng.uniform(0, 5e-7)) for v in vec]
        return [float(v) for v in vec]
    lvec = mk()
    rvec = lvec[:] if rng.random() < 0.2 else mk()
    if rng.random() < 0.3:
        # make rvec a permutation of lvec (paired same permutation for both if equal lengths)
        perm = list(range(n)); rng.shuffle(perm)
        if rng.random() < 0.5:
            l2 = [lvec[i] for i in perm]
            r2 = [rvec[i] for i in perm]
            lvec, rvec = l2, r2
    controls = default_controls({
        "top_k": rng.choice([0, 0, 0, 1, 2]),
        "top_p": rng.choice([1.0, 1.0, 0.75, math.nextafter(0.75, 1.0), 0.5]),
        "min_p": rng.choice([0.0, 0.0, 0.1, 0.5]),
    })
    # skip invalid raw distribution
    if any(abs(math.fsum(math.exp(lp) for lp in v) - 1.0) > 1e-6 for v in (lvec, rvec)):
        continue
    cases.append((f"random-{t}", lvec, rvec, controls))

checked = 0
fail = []
for name, lvec, rvec, controls in cases:
    if len(lvec) != len(rvec): continue
    if any(abs(math.fsum(math.exp(lp) for lp in v) - 1.0) > 1e-6 for v in (lvec, rvec)):
        print("skip invalid", name); continue
    exp = expected_metrics(lvec, rvec, controls)
    # choose emitted in both supports if intersection nonempty else any to see INVALID selection
    both = sorted(exp["ls"] & exp["rs"])
    emitted = both[0] if both else 0
    v = run_pair(lvec, rvec, controls, emitted)
    checked += 1
    if not both:
        # selection likely invalid if emitted outside either support; skip metric field check
        continue
    cc = v.get("conditional_check")
    if cc is None:
        fail.append((name, "no conditional_check", v["status"], v["reasons"], lvec, rvec, controls))
        print("FAIL", name, v["status"], v["reasons"])
        continue
    for key, want in (
        ("max_abs_probability_difference", exp["max_abs_probability_difference"]),
        ("max_total_variation_difference", exp["max_total_variation_difference"]),
        ("max_effective_abs_probability_difference", exp["max_effective_abs_probability_difference"]),
        ("max_effective_total_variation_difference", exp["max_effective_total_variation_difference"]),
    ):
        got = cc[key]
        if got != want:
            fail.append((name, key, got, want, lvec, rvec, controls))
            print("FAIL metric", name, key, repr(got), repr(want))
    want_eff_mismatch = 4 if exp["support_diff"] else 0
    if cc["effective_support_mismatch_positions"] != want_eff_mismatch:
        fail.append((name, "support_mismatch_count", cc["effective_support_mismatch_positions"], want_eff_mismatch))
        print("FAIL support count", name)
    # expected status/reasons from metrics
    want_full_fail = exp["max_abs_probability_difference"] > rg.PROBABILITY_TOLERANCE or exp["max_total_variation_difference"] > rg.TOTAL_VARIATION_TOLERANCE
    want_eff_fail = exp["max_effective_abs_probability_difference"] > rg.PROBABILITY_TOLERANCE or exp["max_effective_total_variation_difference"] > rg.TOTAL_VARIATION_TOLERANCE
    want_status = "FAIL" if (want_full_fail or want_eff_fail) else "PASS"
    if v["status"] != want_status:
        fail.append((name, "status", v["status"], want_status, v["reasons"], lvec, rvec, controls))
        print("FAIL status", name, v["status"], want_status, v["reasons"])
    if want_full_fail and "conditional_probability_mismatch" not in v["reasons"]:
        fail.append((name, "missing reason conditional"))
    if want_eff_fail and "effective_distribution_mismatch" not in v["reasons"]:
        fail.append((name, "missing reason effective"))
print("metric checks:", checked, "failures:", len(fail))
for f in fail[:5]:
    print(f)
