import importlib.util, math, sys
from fractions import Fraction
sys.dont_write_bytecode = True
spec = importlib.util.spec_from_file_location("f06_test", "./copies/f06/test_replay_gate.py")
tr = importlib.util.module_from_spec(spec); spec.loader.exec_module(tr)
vec = [0.0, -1000.0]
raw = [math.exp(x) for x in vec]; ps = math.fsum(raw)
assert ps == float(sum((Fraction(x) for x in raw), Fraction(0)))
shift = math.log(ps)
probs = [math.exp(x - shift) for x in vec]
print("vector", vec, "raw_sum", ps, "shift", shift, "normalized_p", probs)
def controls(**kw):
    c = {"temperature": 0.7, "top_p": 1.0, "top_k": 0, "min_p": 0.0,
         "stop": [], "presence_penalty": 0.0, "frequency_penalty": 0.0}
    c.update(kw); return c
def set_vec(ev, role):
    for pi in (0, 1):
        for rp in (0, 1):
            obs = tr.obs_for(ev, role, pi, rp)
            pr = tr.prompt_for(tr.run_for(ev, role), pi)
            obs["logprobs"] = {"complete": True, "vocab_size": 2,
                "history_token_ids": list(pr["prompt_token_ids"]) + list(obs["response"]["completion_token_ids"]),
                "positions": [{"prefix_offset": len(pr["prompt_token_ids"]), "logprobs": list(vec)}]}
for kw in ({"top_p": 1.0}, {"top_p": math.nextafter(1.0, 0.0)}, {"top_p": 1.0, "min_p": 5e-324}):
    c = controls(**kw)
    # literal prefix oracle for top_p (filter active even at 1.0)
    order = sorted(range(2), key=lambda i: (-vec[i], i))
    total = sum((Fraction(p) for p in probs), Fraction(0))
    pref = Fraction(0); literal = set()
    for i in order:
        literal.add(i); pref += Fraction(probs[i])
        if pref >= Fraction(c["top_p"]) * total: break
    literal &= {i for i in range(2) if Fraction(probs[i]) >= Fraction(c["min_p"]) * Fraction(max(probs))}
    print("controls", kw, "literal-prefix support", literal)
    for em in range(2):
        ev = tr.base_evidence(kind="sampled_diagnostic", vocab_size=2,
            prompt_token_sequences=([0, 1], [1, 0, 1]), completion_ids=[em],
            sampling_controls=c)
        set_vec(ev, "baseline"); set_vec(ev, "candidate")
        v = tr.verify(ev)
        print(" em", em, v["status"], v["reasons"])
