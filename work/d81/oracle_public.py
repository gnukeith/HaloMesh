import importlib.util, math, random, sys, os
from fractions import Fraction

sys.dont_write_bytecode = True
BASE = "/workspace/HaloMesh/work/d81"
TEST = BASE + "/copies/f06/test_replay_gate.py"
spec = importlib.util.spec_from_file_location("f06_test", TEST)
tr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(tr)
replay_gate = tr.replay_gate

def fsum_exact(vals):
    return float(sum((Fraction(v) for v in vals), Fraction(0)))

def probs_from_vector(vec):
    raw = [math.exp(lp) for lp in vec]
    ps = math.fsum(raw)
    # independent exact-rounded sum check
    ps_ref = fsum_exact(raw)
    assert ps == ps_ref, (vec, ps, ps_ref)
    shift = math.log(ps)
    return [math.exp(lp - shift) for lp in vec], shift, ps

def oracle_support(vec, probs, controls):
    if controls["temperature"] == 0.0:
        best = max(vec)
        return {min(i for i, v in enumerate(vec) if v == best)}
    order = sorted(range(len(vec)), key=lambda i: (-vec[i], i))
    support = set(range(len(vec)))
    if controls["top_k"] > 0:
        support &= set(order[: controls["top_k"]])
    if controls["top_p"] < 1.0:
        total = sum((Fraction(p) for p in probs), Fraction(0))
        threshold = Fraction(controls["top_p"]) * total
        prefix = Fraction(0)
        selected = set()
        for idx in order:
            selected.add(idx)
            prefix += Fraction(probs[idx])
            if prefix >= threshold:
                break
        support &= selected
    if controls["min_p"] > 0.0:
        peak = max(probs)
        limit = Fraction(controls["min_p"]) * Fraction(peak)
        support = {i for i in support if Fraction(probs[i]) >= limit}
    return support

def set_vector(ev, role, vec):
    for pi in (0, 1):
        for rep in (0, 1):
            obs = tr.obs_for(ev, role, pi, rep)
            prompt = tr.prompt_for(tr.run_for(ev, role), pi)
            obs["logprobs"] = {
                "complete": True,
                "vocab_size": len(vec),
                "history_token_ids": list(prompt["prompt_token_ids"])
                + list(obs["response"]["completion_token_ids"]),
                "positions": [
                    {
                        "prefix_offset": len(prompt["prompt_token_ids"]),
                        "logprobs": list(vec),
                    }
                ],
            }

def one_verdict(kind, vec, controls, emitted, right=None):
    ev = tr.base_evidence(
        kind=kind,
        vocab_size=len(vec),
        prompt_token_sequences=([0, 1], [1, 0, 1]),
        completion_ids=[emitted],
        sampling_controls=dict(controls),
    )
    set_vector(ev, "baseline", vec)
    set_vector(ev, "candidate", vec if right is None else right)
    return tr.verify(ev)

def default_controls(overrides):
    c = {
        "temperature": 0.7,
        "top_p": 1.0,
        "top_k": 0,
        "min_p": 0.0,
        "stop": [],
        "presence_penalty": 0.0,
        "frequency_penalty": 0.0,
    }
    c.update(overrides)
    return c

def gen_random_valid_vec(rng):
    mode = rng.randrange(5)
    n = rng.randint(2, 8)
    if mode == 0:
        # arbitrary q via positive logs, check validity
        ws = [rng.random() ** rng.choice([1, 2, 5, 20]) for _ in range(n)]
        s = sum(ws)
        qs = [w / s for w in ws]
        vec = [math.log(q) for q in qs]
    elif mode == 1:
        # close ranks around -log(n), ulp perturbations
        base = math.log(1.0 / n)
        vec = [math.nextafter(base, -math.inf) if False else base for _ in range(n)]
        for i in range(n):
            steps = rng.randint(-4, 4)
            x = base
            for _ in range(abs(steps)):
                x = math.nextafter(x, math.inf if steps > 0 else -math.inf)
            if x > 0.0:
                x = 0.0
            vec[i] = x
    elif mode == 2:
        # subnormal probabilities / huge negative range
        vec = [0.0]
        for _ in range(n - 1):
            lp = rng.choice([
                -rng.uniform(0.001, 50.0),
                -rng.uniform(700.0, 745.5),
                -rng.choice([744.0, 744.4400719213812, 744.5, 745.0, 745.13, 745.2, 746.0, 800.0, 1000.0]),
            ])
            vec.append(float(lp))
        # occasionally all negative small offset (sum<1)
        if rng.random() < 0.25:
            vec = [min(0.0, v - rng.uniform(0, 4e-7)) for v in vec]
    elif mode == 3:
        # exact powers-of-two-ish probabilities from log
        k = rng.randint(1, n - 1)
        base = [math.log(0.5), math.log(0.25) * 1.0, math.log(0.125)]
        vec = []
        # build normalized-ish by log of dyadic probabilities summing 1 if possible
        # choose [2^-1, 2^-2,...] plus last
        parts = []
        rem = Fraction(1)
        for i in range(n - 1):
            take = Fraction(1, 2 ** (i + 1))
            if take > rem: break
            parts.append(take)
            rem -= take
        parts.append(rem)
        vec = [math.log(float(p)) for p in parts if p > 0]
        while len(vec) < n:
            vec.append(-1000.0)
    else:
        # two-token / three-token simple
        p = rng.choice([0.5, 0.25, 0.125, 0.75, 0.9, 0.1, 1/3])
        if n == 2:
            vec = [math.log(p), math.log(1.0 - p)]
        else:
            rest = (1.0 - p) / (n - 1)
            vec = [math.log(p)] + [math.log(rest)] * (n - 1)
    # ensure max logprob <=0 and valid raw mass
    vec = [float(v) for v in vec]
    if max(vec) > 0.0:
        vec = [v - max(vec) for v in vec]
    # adjust global offset into validity if needed: shrink offset >0? exp offset positive; can't shift up beyond max0
    ps = math.fsum(math.exp(lp) for lp in vec)
    if abs(ps - 1.0) > 1e-6:
        # rescale by adding log(1/ps) if result <=0
        delta = math.log(1.0 / ps)
        ev = [v + delta for v in vec]
        if max(ev) <= 0.0 and abs(math.fsum(math.exp(lp) for lp in ev) - 1.0) <= 1e-6:
            vec = ev
    return vec

rng = random.Random(20261230)
checked = 0
failures = []
for case in range(180):
    vec = gen_random_valid_vec(rng)
    if len(vec) < 2 or min(vec) > 0.0:
        continue
    ps = math.fsum(math.exp(lp) for lp in vec)
    if abs(ps - 1.0) > 1e-6 or not all(math.isfinite(v) and v <= 0.0 for v in vec):
        continue
    probs, shift, ps2 = probs_from_vector(vec)
    # choose controls, biased to boundary values
    n = len(vec)
    controls_list = []
    controls_list.append(default_controls({
        "top_k": rng.choice([0, 0, 1, 2, n - 1, n, n + 2]),
        "top_p": rng.choice([1.0, 0.5, 0.75, math.nextafter(1.0, 0.0), math.nextafter(0.5, 1.0), math.nextafter(0.5, 0.0), 5e-324, rng.random() or 0.5]),
        "min_p": rng.choice([0.0, 0.5, math.nextafter(0.5, 1.0), math.nextafter(0.5, 0.0), 5e-324, math.nextafter(1.0, 0.0), rng.random() * 0.999]),
    }))
    # exact top_p boundaries for prefix cutoffs
    order = sorted(range(n), key=lambda i: (-vec[i], i))
    total = sum((Fraction(p) for p in probs), Fraction(0))
    prefix = Fraction(0)
    for cut in range(1, n + 1):
        prefix += Fraction(probs[order[cut - 1]])
        ratio = prefix / total
        if 0 < ratio < 1:
            rf = float(ratio)
            for tp in (rf, math.nextafter(rf, 0.0), math.nextafter(rf, 1.0)):
                if 0.0 < tp <= 1.0:
                    controls_list.append(default_controls({"top_p": tp}))
    # exact min_p boundaries
    peak = max(probs)
    for p in probs:
        if p > 0 and peak > 0:
            ratio = Fraction(p) / Fraction(peak)
            if 0 < ratio < 1:
                rf = float(ratio)
                for mp in (rf, math.nextafter(rf, 0.0), math.nextafter(rf, 1.0)):
                    if 0.0 <= mp < 1.0:
                        controls_list.append(default_controls({"min_p": mp}))
    # cap controls per vector to keep runtime bounded, but sample boundaries deterministically
    # Actually test all controls times all emitted for smaller vectors; limit overall
    if len(controls_list) > 14:
        # keep first random + evenly sampled boundaries + extremes
        idxs = sorted(set([0] + [int(i * (len(controls_list) - 1) / 12) for i in range(13)]))
        controls_list = [controls_list[i] for i in idxs]
    for controls in controls_list:
        want_support = oracle_support(vec, probs, controls)
        # test representative emitted tokens: all if n <= 6 else support boundary plus random
        emitted_set = set(range(n)) if n <= 5 else set([0, 1, n - 1]) | want_support | set(sample for sample in list(want_support)[:2])
        if len(emitted_set) > 8:
            emitted_set = set(sorted(emitted_set)[:8])
        for emitted in sorted(emitted_set):
            v = one_verdict("sampled_diagnostic", vec, controls, emitted)
            got_ok = v["status"] == "PASS"
            want_ok = emitted in want_support
            checked += 1
            if got_ok != want_ok:
                failures.append(("support", vec, controls, emitted, want_support, v))
                print("FAIL support", case, len(failures))
                if len(failures) >= 5:
                    break
            elif not want_ok:
                if "sampled_selection_outside_support" not in v["reasons"]:
                    failures.append(("reason", vec, controls, emitted, want_support, v))
                    print("FAIL reason", case)
        if len(failures) >= 5:
            break
    if len(failures) >= 5:
        break

print("public support checks:", checked, "failures:", len(failures))
for f in failures[:3]:
    print(f[0], [repr(x) for x in f[1]], f[2], f[3], f[4], f[5]["status"], f[5]["reasons"])
