#!/usr/bin/env python3
"""Independent Python finite-grid oracle for D192 (no C++ imports/execution).

Enumerates all integer mass pairs P,Q on the M-grid and all uniform draws,
and checks the exact integer-mass speculative sampler against target masses.
Also checks the strict-boundary quantized-engine rule has mismatching pairs.
"""
import sys

GAMMA = 0x9E3779B97F4A7C15
MASK = (1 << 64) - 1


def splitmix_final(z):
    z &= MASK
    z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & MASK
    z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & MASK
    return z ^ (z >> 31)


def mix_no_add(x):
    return splitmix_final(x)


def mix_add(x):
    return splitmix_final((x + GAMMA) & MASK)


def rng_words(state_seed, n):
    state = state_seed if state_seed else GAMMA
    out = []
    for _ in range(n):
        state = (state + GAMMA) & MASK
        out.append(splitmix_final(state))
    return out


def draft_k(seed):
    state = mix_no_add(seed ^ GAMMA ^ (1 << 32) ^ (1 * 131 + 1000))
    return rng_words(state, 1)[0] >> 11


def verify_ks(seed):
    state = mix_add(seed ^ (2 * GAMMA) ^ (1 << 32) ^ 1 ^ 0xD1B54A32D192ED03)
    ws = rng_words(state, 2)
    return ws[0] >> 11, ws[1] >> 11


def compositions(M, N):
    if N == 1:
        yield (M,)
        return
    for x in range(M + 1):
        for rest in compositions(M - x, N - 1):
            yield (x,) + rest


def build_lookup(mass, M):
    tok = [0] * M
    off = [0] * M
    acc = 0
    for t, m in enumerate(mass):
        if m:
            for k in range(acc, acc + m):
                tok[k] = t
                off[k] = k - acc
            acc += m
    assert acc == M
    return tok, off


def exact_draws_counts(P, Q, M):
    p = list(P)
    q = list(Q)
    N = len(p)
    q_tok, q_off = build_lookup(q, M)
    prefix_e = [0] * N
    d_mass = [0] * N
    e = 0
    d = 0
    for t in range(N):
        prefix_e[t] = e
        if q[t] > p[t]:
            e += q[t] - p[t]
        if p[t] > q[t]:
            d += p[t] - q[t]
            d_mass[t] = p[t] - q[t]
    assert e == d
    D = d
    if D:
        # residual lookup via cumulative masses
        res_tok = [0] * D
        acc = 0
        for t, m in enumerate(d_mass):
            if m:
                for k in range(acc, acc + m):
                    res_tok[k] = t
                acc += m
        assert acc == D
    else:
        res_tok = []
    counts = [0] * N
    for u1 in range(M):
        x = q_tok[u1]
        r = q_off[u1]
        px = p[x]
        qx = q[x]
        c = px if px < qx else qx
        lim = c * M
        for u2 in range(M):
            lhs = u2 * qx + r
            if lhs < lim:
                # accepted over M values of u3
                counts[x] += M
            else:
                ex = qx - px
                assert ex > 0 and D > 0
                idx = lhs - px * M
                j = prefix_e[x] * M + idx
                for u3 in range(M):
                    counts[res_tok[(j + u3) % D]] += 1
    return counts, D


def engine_draws_counts(P, Q, M):
    p = list(P)
    q = list(Q)
    N = len(p)
    q_tok, _ = build_lookup(q, M)
    d_mass = [max(p[t] - q[t], 0) for t in range(N)]
    D = sum(d_mass)
    counts = [0] * N
    for u1 in range(M):
        x = q_tok[u1]
        px = p[x]
        qx = q[x]
        for u2 in range(M):
            if u2 * qx < px * M:
                counts[x] += M
            else:
                assert D > 0
                for u3 in range(M):
                    lhs = u3 * D
                    cum = 0
                    chosen = None
                    last = 0
                    for t in range(N):
                        if d_mass[t]:
                            cum += d_mass[t]
                            last = t
                            if lhs < cum * M:
                                chosen = t
                                break
                    if chosen is None:
                        chosen = last
                    counts[chosen] += 1
    return counts


def check_grid(M, N):
    comps = list(compositions(M, N))
    exact_ok = 0
    engine_bad = 0
    pairs = 0
    for P in comps:
        for Q in comps:
            pairs += 1
            ce, D = exact_draws_counts(P, Q, M)
            target = [p * M * M for p in P]
            if ce != target:
                print(f"ORACLE FAIL M={M} N={N} P={P} Q={Q} exact={ce} want={target}")
                return False
            exact_ok += 1
            if pairs <= 300:  # engine enumeration is slower; cap for runtime
                cq = engine_draws_counts(P, Q, M)
                if cq != target:
                    engine_bad += 1
    print(f"ORACLE GRID M={M} N={N} pairs={pairs} exact_ok={exact_ok} "
          f"engine_checked={min(pairs,300)} engine_mismatch={engine_bad}")
    return exact_ok == pairs


def check_seed_rng():
    expected = {
        "draftA": (51669520, 0.028968129040111368),
        "draftB": (5104757, 0.54926578814769855),
        "draftC": (8, 0.73402406744796722),
    }
    for name, (seed, want) in expected.items():
        u = draft_k(seed) * 2.0 ** -53
        assert u == want, (name, u, want)
    assert verify_ks(51669520)[0] * 2.0 ** -53 == 0.99999979197750588
    assert verify_ks(5104757)[0] * 2.0 ** -53 == 0.50000014840466678
    assert verify_ks(8)[0] * 2.0 ** -53 == 0.99023844177140885
    print("ORACLE RNG seed_draws=6 exact=1")


def main():
    ok = True
    for M, N in [(4, 3), (5, 3), (8, 3)]:
        ok = check_grid(M, N) and ok
    check_seed_rng()
    # Explicit engine-boundary counterexample: P=(1,7), Q=(3,5), M=8.
    cq = engine_draws_counts((1, 7), (3, 5), 8)
    assert cq != [1 * 64, 7 * 64], cq
    print(f"ORACLE ENGINE_COUNTEREXAMPLE P=(1,7) Q=(3,5) M=8 counts={cq} "
          f"target=[64, 448] mismatch=1")
    print("ORACLE RESULT", "PASS" if ok else "FAIL")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
