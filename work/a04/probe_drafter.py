"""Probe: which drafter stand-in construction actually controls top-1 agreement?

A static mixture q = a*p + (1-a)*anything whose mode stays on p's mode gives a
perfect greedy drafter. Measure, do not guess.
"""
import random, sys
sys.path.insert(0, ".")
from ccp import V, Task, Target, FAMILIES, _derange


def support(p):
    return sorted(p)


def q_derange(p, a):
    return {t: a * p.get(t, 0.0) + (1 - a) * p.get(_derange(t), 0.0) for t in range(V)}


def q_mode_sample(p, a, rng):
    """Drafter samples from q = a*delta(argmax p) + (1-a)*uniform over p's support."""
    sup = support(p)
    top = min(p, key=lambda t: (-p[t], t))
    q = {t: (1 - a) / len(sup) for t in sup}
    q[top] = q.get(top, 0.0) + a
    r, acc = rng.random(), 0.0
    for t in sup:
        acc += q[t]
        if r <= acc:
            return t, q[t]
    return top, q[top]


def main():
    tasks = [Task(f, 4242 + i) for i, f in enumerate(FAMILIES)]
    for a in (0.3, 0.5, 0.7, 0.9):
        agree_der, agree_smp, n = 0, 0, 0
        rng = random.Random(1)
        for t in tasks:
            tgt = Target(t)
            ctx = list(t.prompt)
            for _ in range(t.total):
                p = tgt.dist(ctx)
                top = min(p, key=lambda x: (-p[x], x))
                qd = q_derange(p, a)
                if min(qd, key=lambda x: (-qd[x], x)) == top:
                    agree_der += 1
                tok, _s = q_mode_sample(p, a, rng)
                if tok == top:
                    agree_smp += 1
                n += 1
                ctx.append(top)
        print(f"a={a}:  derangement-mode agreement={agree_der/n:.3f}   "
              f"sampled-drafter agreement={agree_smp/n:.3f}   n={n}")


main()
