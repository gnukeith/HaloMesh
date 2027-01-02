import importlib.util, math, sys
from fractions import Fraction
sys.dont_write_bytecode = True
BASE = "."
spec = importlib.util.spec_from_file_location("f06_test", BASE + "/copies/f06/test_replay_gate.py")
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)

def set_vec(ev, role, vec):
    for pi in (0, 1):
        for rp in (0, 1):
            obs = tr.obs_for(ev, role, pi, rp)
            pr = tr.prompt_for(tr.run_for(ev, role), pi)
            obs["logprobs"] = {
                "complete": True, "vocab_size": len(vec),
                "history_token_ids": list(pr["prompt_token_ids"]) + list(obs["response"]["completion_token_ids"]),
                "positions": [{"prefix_offset": len(pr["prompt_token_ids"]), "logprobs": list(vec)}],
            }

def controls(**kw):
    c = {"temperature": 0.7, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
         "stop": [], "presence_penalty": 0.0, "frequency_penalty": 0.0}
    c.update(kw); return c

def oracle_support(vec, c):
    raw = [math.exp(x) for x in vec]
    ps = math.fsum(raw)
    assert ps == float(sum((Fraction(x) for x in raw), Fraction(0)))
    shift = math.log(ps)
    probs = [math.exp(x - shift) for x in vec]
    if c["temperature"] == 0.0:
        best = max(vec)
        return {min(i for i, v in enumerate(vec) if v == best)}, probs, shift
    order = sorted(range(len(vec)), key=lambda i: (-vec[i], i))
    sup = set(range(len(vec)))
    if c["top_k"] > 0: sup &= set(order[:c["top_k"]])
    if c["top_p"] < 1.0:
        total = sum((Fraction(p) for p in probs), Fraction(0))
        thr = Fraction(c["top_p"]) * total; pref = Fraction(0); sel = set()
        for i in order:
            sel.add(i); pref += Fraction(probs[i])
            if pref >= thr: break
        sup &= sel
    if c["min_p"] > 0.0:
        lim = Fraction(c["min_p"]) * Fraction(max(probs))
        sup = {i for i in sup if Fraction(probs[i]) >= lim}
    return sup, probs, shift

vec = [-2.0, -1.9999999999999998, -0.3156297512066176]
raw = [math.exp(x) for x in vec]; ps = math.fsum(raw); shift = math.log(ps)
print("independent rank witness", [repr(x) for x in vec])
print("raw ps", repr(ps), "shift", repr(shift), "d63-normalized-values", [repr(x - shift) for x in vec])
failures = 0
for ctrl_kw in ({}, {"top_k": 1}, {"top_k": 2}, {"top_p": 5e-324}, {"top_p": 0.8}, {"top_p": 0.5}, {"min_p": 0.5}):
    c = controls(**ctrl_kw)
    sup, probs, _ = oracle_support(vec, c)
    print("ctrl", ctrl_kw, "oracle support", sup)
    for em in range(len(vec)):
        want = "PASS" if em in sup else "INVALID"
        ev = tr.base_evidence(kind="sampled_diagnostic", vocab_size=3,
            prompt_token_sequences=([0, 1], [1, 0, 1]), completion_ids=[em],
            sampling_controls=c)
        set_vec(ev, "baseline", vec); set_vec(ev, "candidate", vec)
        v = tr.verify(ev)
        ok = v["status"] == want
        if not ok: failures += 1
        print("  f06 em", em, v["status"], "want", want, "OK" if ok else "MISMATCH")
# greedy deterministic
for em in range(3):
    want = "PASS" if em == 2 else "INVALID"
    ev = tr.base_evidence(kind="deterministic", vocab_size=3,
        prompt_token_sequences=([0, 1], [1, 0, 1]), completion_ids=[em], sampling_controls={})
    set_vec(ev, "baseline", vec); set_vec(ev, "candidate", vec)
    v = tr.verify(ev)
    ok = v["status"] == want
    if not ok: failures += 1
    print("  f06 greedy em", em, v["status"], "want", want, "OK" if ok else "MISMATCH")
print("failures", failures)
