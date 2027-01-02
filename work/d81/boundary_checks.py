import importlib.util, math, sys
from fractions import Fraction
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("f06_test", "./copies/f06/test_replay_gate.py")
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)

def controls(**kw):
    c = {"temperature": 0.7, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
         "stop": [], "presence_penalty": 0.0, "frequency_penalty": 0.0}
    c.update(kw); return c

def set_vec(ev, role, vec):
    for pi in (0, 1):
        for rp in (0, 1):
            obs = tr.obs_for(ev, role, pi, rp)
            pr = tr.prompt_for(tr.run_for(ev, role), pi)
            obs["logprobs"] = {"complete": True, "vocab_size": len(vec),
                "history_token_ids": list(pr["prompt_token_ids"]) + list(obs["response"]["completion_token_ids"]),
                "positions": [{"prefix_offset": len(pr["prompt_token_ids"]), "logprobs": list(vec)}]}

def verify_vec(vec, c, em):
    ev = tr.base_evidence(kind="sampled_diagnostic", vocab_size=len(vec),
        prompt_token_sequences=([0, 1], [1, 0, 1]), completion_ids=[em],
        sampling_controls=c)
    set_vec(ev, "baseline", vec); set_vec(ev, "candidate", vec)
    return tr.verify(ev)

def orac(vec, c):
    raw = [math.exp(x) for x in vec]; ps = math.fsum(raw)
    assert ps == float(sum((Fraction(x) for x in raw), Fraction(0)))
    sh = math.log(ps); p = [math.exp(x - sh) for x in vec]
    order = sorted(range(len(vec)), key=lambda i: (-vec[i], i))
    total = sum((Fraction(x) for x in p), Fraction(0))
    thr = Fraction(c["top_p"]) * total
    pref = Fraction(0); sel = set()
    for i in order:
        sel.add(i); pref += Fraction(p[i])
        if pref >= thr: break
    if c["min_p"] > 0.0:
        lim = Fraction(c["min_p"]) * Fraction(max(p))
        sel = {i for i in sel if Fraction(p[i]) >= lim}
    return sel, p, total

vec = [math.log(0.5), math.log(0.25), math.log(0.125), math.log(0.125)]
raw = [math.exp(x) for x in vec]; ps = math.fsum(raw); sh = math.log(ps)
p = [math.exp(x - sh) for x in vec]
total = sum((Fraction(x) for x in p), Fraction(0))
print("dyadic probs", [repr(x) for x in p], "exact total", total, ">1", total > 1)
for tp in [0.75, math.nextafter(0.75, 0.0), math.nextafter(0.75, 1.0),
           0.5, math.nextafter(0.5, 0.0), math.nextafter(0.5, 1.0),
           0.875, math.nextafter(0.875, 1.0), 5e-324]:
    c = controls(top_p=tp)
    sup, _, _ = orac(vec, c)
    for em in range(4):
        v = verify_vec(vec, c, em)
        want = "PASS" if em in sup else "INVALID"
        assert v["status"] == want, (tp, em, v, want, sup)
    print("top_p", repr(tp), "support", sup, "f06 matches all 4 emitted")
# nonuniform total exact boundary at 0.75: threshold > 0.75 due total > 1
print("top_p 0.75 exact threshold", float(Fraction(0.75) * total), "prefix 0.5+0.25=0.75 -> support includes 2")

# subnormal min_p with raw sum > 1 and peak < 1, exact limit slightly below 5e-324
vec2 = [0.0, math.log(5e-7), math.log(5e-324)]
raw = [math.exp(x) for x in vec2]; ps = math.fsum(raw); sh = math.log(ps)
p2 = [math.exp(x - sh) for x in vec2]
print("subnormal vector", [repr(x) for x in vec2], "raw_sum", ps, "probs", [repr(x) for x in p2])
for mp in [5e-324, 1e-323, 1e-320, 0.5]:
    c = controls(min_p=mp)
    sup, _, _ = orac(vec2, c)
    print("min_p", repr(mp), "exact limit", float(Fraction(mp)*Fraction(max(p2))),
          "exact support", sup, "equal-rounded", (p2[2] == mp*max(p2)))
    for em in range(3):
        v = verify_vec(vec2, c, em)
        want = "PASS" if em in sup else "INVALID"
        assert v["status"] == want, (mp, em, v, want, sup)
print("all boundary checks matched exact oracle")
