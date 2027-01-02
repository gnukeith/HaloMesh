"""Local analytical and Monte Carlo model of grouped decoding. Units: decimal GB, s."""

from argparse import ArgumentParser
from bisect import bisect_right
from dataclasses import dataclass
from functools import lru_cache
from heapq import heappop, heappush
from itertools import accumulate, product
from math import fsum, sqrt
from random import Random
from statistics import mean, stdev

E, K = 512, 10
SHARED = 29.85
ROUTED = 36 * 11_698_176 / 1e9
U4 = 31.47
# One possible decomposition of the hybrid budget, not measured draft traffic.
DRAFT = 37.03 - 0.75 * SHARED - ROUTED * U4
WIDTHS = range(1, 33)
PROBS = (0.5, 0.65, 0.75, 0.85, 0.90, 0.95)
FACTORS = (1.0, 0.75, 0.65)
TARGETS = (25, U4, 37)


def uniform(m, n=E):
    return n * (1 - (1 - K / n)**m)


def zipf(s):
    """Capped inclusion probabilities summing to K. Saturate the largest first."""
    w = [i**(-s) for i in range(1, E + 1)]
    for j in range(K):
        scale = (K - j) / fsum(w[j:])
        if scale * w[j] <= 1:
            return [1.0] * j + [scale * x for x in w[j:]]
    raise ArithmeticError("no Zipf normalization")


def union(m, probabilities):
    return fsum(1 - (1 - x)**m for x in probabilities)


@lru_cache(None)
def fit(target):
    """Return lower pool size, mixture weight on next size, exponent, retention."""
    n = next(n for n in range(K, E) if uniform(4, n + 1) >= target)
    mix = (target - uniform(4, n)) / (uniform(4, n + 1) - uniform(4, n))
    lo, hi = 0.0, 4.0
    for _ in range(52):
        s = (lo + hi) / 2
        if union(4, zipf(s)) > target:
            lo = s
        else:
            hi = s
    enter = 1 - ((E - target) / (E - K))**(1 / 3)
    return n, mix, hi, 1 - enter * (E - K) / K


def routes(widths=WIDTHS):
    curves = {"uniform": [uniform(m) for m in widths]}
    for target in TARGETS:
        n, mix, exponent, retain = fit(target)
        q = zipf(exponent)
        enter = K * (1 - retain) / (E - K)
        curves[f"pool {target}"] = [
            (1 - mix) * uniform(m, n) + mix * uniform(m, n + 1) for m in widths
        ]
        curves[f"zipf {target}"] = [union(m, q) for m in widths]
        curves[f"sticky {target}"] = [
            E - (E - K) * (1 - enter)**(m - 1) for m in widths
        ]
    return curves


def chain(m, p, ext):
    """One target token plus probabilities of surviving each additional edge."""
    def tail(count, rate):
        return count if rate == 1 else (1 - rate**count) / (1 - rate)

    return tail(min(m, 4), p) + p**3 * ext * tail(max(m - 4, 0), ext)


def tree(limit, p, ext, arity):
    """Yield (path, reach probability) for nodes in optimal inclusion order."""
    frontier = [(-1.0, ())]
    for _ in range(limit):
        negative, path = heappop(frontier)
        yield path, -negative
        prob = p if len(path) < 3 else ext
        for rank in range(arity):
            heappush(frontier, (negative * prob * (1 - prob)**rank, path + (rank,)))


def commits(p, ext, arity, limit=32):
    if arity == 1:
        return [chain(m, p, ext) for m in range(1, limit + 1)]
    return list(accumulate(x for _, x in tree(limit, p, ext, arity)))


@dataclass(frozen=True)
class Budget:
    factor: float = .75
    kv: float = 2
    bw: float = 636
    ms: float = 5
    draft: float = DRAFT
    extra: float = 0

    def times(self, curve):
        times = []
        for m, u in enumerate(curve, 1):
            proposal = self.draft * min(m - 1, 3) / 3 + self.extra * max(0, m - 4)
            gb = SHARED * self.factor + ROUTED * u + proposal + self.kv
            times.append(gb / self.bw + self.ms / 1000)
        return times


def peak(times, tau):
    rates = [t / sec for t, sec in zip(tau, times, strict=True)]
    best = max(rates)
    return rates.index(best) + 1, best


def crossing(times, arity, mtp=None):
    """Smallest constant p (or extension p for a fixed MTP rate) reaching 100."""
    def best(p):
        return peak(times, commits(p if mtp is None else mtp, p, arity, len(times)))

    lo, hi = 0.0, 1.0
    if best(hi)[1] < 100:
        return None
    if best(lo)[1] >= 100:
        return best(lo)[0], lo
    for _ in range(48):
        mid = (lo + hi) / 2
        if best(mid)[1] >= 100:
            hi = mid
        else:
            lo = mid
    return best(hi)[0], hi


def estimate(samples):
    return mean(samples), stdev(samples) / sqrt(len(samples))


def sample_commits(m, p, ext, arity, trials, seed=422):
    """Simulate a single target sample at each visited prefix, including the leaf."""
    rng = Random(seed)
    nodes = dict(tree(m, p, ext, arity))
    draws = []
    for _ in range(trials):
        path = ()
        while path in nodes:
            prob = p if len(path) < 3 else ext
            draw = rng.random()
            rank = 0
            while rank < arity and draw >= 1 - (1 - prob)**(rank + 1):
                rank += 1
            path += (rank,)
        draws.append(len(path))
    return estimate(draws)


def sample_routes(name, trials, seed=512):
    """Draw sets of exactly K experts, tracking distinct experts in one layer."""
    rng = Random(seed)
    kind, _, target = name.partition(" ")
    if kind not in ("uniform", "pool", "zipf", "sticky"):
        raise ValueError(name)
    if kind != "uniform":
        n, mix, s, retain = fit(float(target))
        cdf = list(accumulate(zipf(s)))
    samples = {4: [], 16: [], 32: []}
    for _ in range(trials):
        pool = n + (rng.random() < mix) if kind == 'pool' else E
        seen, previous = set(), set()
        for m in WIDTHS:
            if kind == 'zipf':
                # A random unit-spaced grid gives inclusion q_i to an interval of length q_i.
                start = rng.random()
                current = {bisect_right(cdf, start + i) for i in range(K)}
            elif kind == 'sticky' and previous:
                current = {x for x in previous if rng.random() < retain}
                while len(current) < K:
                    x = rng.randrange(E)
                    if x not in previous:
                        current.add(x)
            else:
                current = set(rng.sample(range(pool), K))
            if len(current) != K or max(current) >= E:
                raise ArithmeticError("invalid routed set")
            previous = current
            seen.update(current)
            if m in samples:
                samples[m].append(len(seen))
    return {m: estimate(values) for m, values in samples.items()}


def baseline_p():
    """Equivalent homogeneous MTP probability for the supplied 2.88 scenario."""
    lo, hi = 0.0, 1.0
    for _ in range(48):
        p = (lo + hi) / 2
        if chain(4, p, p) < 2.88:
            lo = p
        else:
            hi = p
    return hi


def sweep(curves, full):
    """Evaluate every MTP/extension pairing and every budget, including raw M=1."""
    proposals = {(p, ext, k): commits(p, ext, k)
                 for p, ext, k in product(PROBS, PROBS, (1, 2, 4))}
    grid = product(curves.items(), FACTORS, (0, 1, 2, 4), (500, 636, 750), (2, 5, 10))
    counts = {p: 0 for p in PROBS}
    count = 0
    if full:
        print("route,factor,kv_GB,bw_GBs,ms,k,p_mtp,p_ext,M_peak,tok_s,M_at_100,p_const_at_100")
    for (name, curve), factor, kv, bw, ms in grid:
        times = Budget(factor, kv, bw, ms).times(curve)
        count += 1
        if full:
            cuts = {k: crossing(times, k) for k in (1, 2, 4)}
        for (p, ext, k), tau in proposals.items():
            m, speed = peak(times, tau)
            if p == ext and k == 4 and speed >= 100:
                counts[p] += 1
            if full:
                cut = cuts[k]
                boundary = f"{cut[0]},{cut[1]:.12f}" if cut and p == ext else ","
                print(f"{name},{factor},{kv},{bw},{ms},{k},{p},{ext},{m},{speed:.9f},{boundary}")
    if not full:
        print(f"\nBudgets reaching 100 at constant p, k<=4 (of {count}, unweighted)")
        print("  ".join(f"p={p:.2f} {hits}" for p, hits in counts.items()))


def summary(curves):
    selected = (1, 2, 4, 6, 8, 10, 12, 16, 24, 32)
    print("Expected distinct experts/layer")
    print("M".ljust(13), *(f"{m:6}" for m in selected))
    for name, curve in curves.items():
        print(f"{name:13}", *(f"{curve[m-1]:6.2f}" for m in selected))
    print(f"\nGB/round at M=4: 0.75x shared + experts + {DRAFT:.5f} draft = 37.03 before KV")
    print("Reference: 636 GB/s, KV 2 GB, 5 ms. Cells show M* / peak tok/s, k<=4.")
    print("route          BF16", *(f"{p:11.2f}" for p in PROBS), "  M@100 / p_min")
    for name, curve in curves.items():
        for f in FACTORS:
            times = Budget(f).times(curve)
            peaks = [peak(times, commits(p, p, 4)) for p in PROBS]
            cut = crossing(times, 4)
            print(f"{name:13} {f:5.2f}", *(f"  {m:2}/{v:6.2f}" for m, v in peaks),
                  f"  {cut[0]:2}/{cut[1]:.10f}" if cut else " unreachable")

    mtp = baseline_p()
    print(f"\nMTP p={mtp:.9f} from tau(4)=2.88. Reference budget at 0.75x.")
    print("route          k   M*/peak for each extension p in ascending order        M@100 / ext_min")
    for name, curve in curves.items():
        if not name.endswith(str(U4)):
            continue
        times = Budget().times(curve)
        for k in (1, 2, 4):
            peaks = [peak(times, commits(mtp, p, k)) for p in PROBS]
            cut = crossing(times, k, mtp)
            print(f"{name:13} {k:2}", *(f"{m:2}/{v:6.2f}" for m, v in peaks),
                  f" {cut[0]:2}/{cut[1]:.10f}" if cut else " unreachable")

    print("\nSensitivity at p=.95, k<=4. Each cell gives M*/peak tok/s.")
    print("route           zero draft     reference    +0.5 GB/node after 4    max BF16 factor for 100")
    tau = commits(.95, .95, 4)
    for name, curve in curves.items():
        if name.endswith(str(U4)):
            budgets = (Budget(draft=0), Budget(), Budget(extra=.5))
            peaks = [peak(b.times(curve), tau) for b in budgets]
            b = Budget()
            factor = max(b.factor + b.bw * (t / 100 - sec) / SHARED
                         for t, sec in zip(tau, b.times(curve)))
            print(f"{name:13}", *(f"{m:3}/{v:7.2f}  " for m, v in peaks), f"             {factor:.8f}")

    print("\nStress test through M=128, same reference costs, k<=4")
    print("route         M* at each constant p                 M@100 / ext_min at baseline MTP")
    for name, curve in routes(range(1, 129)).items():
        if name.endswith(str(U4)):
            times = Budget().times(curve)
            widths = [peak(times, commits(p, p, 4, 128))[0] for p in PROBS]
            cut = crossing(times, 4, mtp)
            print(f"{name:13}", *(f"{m:4}" for m in widths), f"        {cut[0]:3}/{cut[1]:.10f}")

    print("\nMonte Carlo, k<=4 at reference optimum, 20,000 rounds (seed 422)")
    print("route         p      M* depth  E[tau]  MC tau +/- SE     MC tok/s +/- SE")
    for name in ("zipf 31.47", "sticky 31.47"):
        times = Budget().times(curves[name])
        for p in PROBS:
            tau = commits(p, p, 4)
            m, _ = peak(times, tau)
            depth = max(len(path) for path, _ in tree(m, p, p, 4))
            avg, se = sample_commits(m, p, p, 4, 20000)
            sec = times[m - 1]
            print(f"{name:13} {p:.2f}  {m:2}  {depth:3}   {tau[m-1]:7.4f}  "
                  f"{avg:7.4f} +/- {se:.4f}  {avg/sec:7.2f} +/- {se/sec:.2f}")


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--full", action="store_true", help="print entire grid as CSV")
    args = parser.parse_args()
    curves = routes()
    if not args.full:
        summary(curves)
    sweep(curves, args.full)
