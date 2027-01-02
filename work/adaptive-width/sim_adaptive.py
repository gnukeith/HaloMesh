"""Offline simulation. Width includes the target root and costs are seconds."""

from dataclasses import dataclass
from functools import cache
from itertools import accumulate, product
from math import comb, fsum
from operator import mul
from random import Random
from statistics import median

N = 50_000
WIDTHS = range(1, 33)
BIASES = (-.10, -.05, 0., .05, .10)
FIXED = (4, 8, 16, 28)
SHARED = 29.85
ROUTED = 36 * 11_698_176 / 1e9
DRAFT = 37.03 - .75 * SHARED - ROUTED * 31.47


@cache
def unions(route):
    if route == "sticky":
        miss = ((512 - 31.47) / 502) ** (1 / 3)
        return tuple(512 - 502 * miss ** (m - 1) for m in WIDTHS)
    if route != "zipf":
        raise ValueError(route)

    def count(m, inclusion):
        return fsum(1 - (1 - p)**m for p in inclusion)

    lo, hi = 0., 4.
    for _ in range(52):
        exponent = (lo + hi) / 2
        weights = [i**-exponent for i in range(1, 513)]
        for j in range(10):
            scale = (10 - j) / fsum(weights[j:])
            if scale * weights[j] <= 1:
                inclusion = [1.] * j + [scale * w for w in weights[j:]]
                break
        if count(4, inclusion) > 31.47:
            lo = exponent
        else:
            hi = exponent
    return tuple(count(m, inclusion) for m in WIDTHS)


def times(route, factor, draft=DRAFT):
    return tuple(.005 + (SHARED * factor + 2 + ROUTED * u + draft * min(m - 1, 3) / 3) / 636
                 for m, u in enumerate(unions(route), 1))


def yields(q):
    return tuple(accumulate(accumulate(q, mul, initial=1.)))


def choose(y, t, rate):
    return 1 + max(range(len(y)), key=lambda i: y[i] - rate * t[i])


def dinkelbach(states, t):
    """Each state is (round probability, expected commits by feasible width)."""
    rate = 0.
    for _ in range(64):
        reward = seconds = 0.
        for weight, y in states:
            i = choose(y, t, rate) - 1
            reward += weight * y[i]
            seconds += weight * t[i]
        if abs(reward - rate * seconds) < 1e-13:
            return reward / seconds
        rate = reward / seconds
    raise ArithmeticError("nonzero Dinkelbach residual")


@cache
def forecast(q, bias):
    return tuple(min(1., max(0., p + bias)) for p in q)


def step(q, t, cost, i):
    """Price each survival by the future time it saves, using the Bellman identity."""
    current = best = t[0] + cost[i + 1]
    reach = 1.
    width = 1
    for j, p in enumerate(q, 1):
        reach *= p
        current += t[j] - t[j - 1] + reach * (cost[i + j + 1] - cost[i + j])
        if current < best:
            best = current
            width = j + 1
    return best, width


def plan(tape, t):
    cost = [0.] * (len(tape) + 1)
    widths = bytearray(len(tape))
    for i in reversed(range(len(tape))):
        cost[i], widths[i] = step(tape[i], t, cost, i)
    return cost[0], widths


def workload(key, seed):
    if key == "a":
        rng = Random(seed)
        return [(round(rng.betavariate(15, 5) * 20) / 20,) * min(3, N - i - 1)
                for i in range(N)]
    # Public template schedule. Complementary lengths hold the token mix fixed.
    low, mean, gap, match, novel = {
        "b": (4, 10, 40, .94, .80),
        "c": (8, 20, 20, .96, .78),
        "d": (10, 10, 40, .98, .75),
    }[key]
    tape = []
    for pair in range(N // (2 * (mean + gap))):
        length = low + pair % (2 * (mean - low) + 1)
        for size in (length, 2 * mean - length):
            for left in range(size, 0, -1):
                tape.append((match,) * min(31, left) + (novel,) * max(0, 3 - left))
            tape.extend([(novel,) * 3] * gap)
    for i in range(1, 4):
        tape[-i] = tape[-i][:i - 1]
    return tape


def uniforms(seed):
    rng = Random(seed + 10000)
    return [rng.random() for _ in range(N)]


@dataclass
class Run:
    tokens: int = 0
    seconds: float = 0.
    rounds: int = 0
    slots: int = 0

    @property
    def rate(self):
        return self.tokens / self.seconds


@cache
def predicted_yields(q, bias):
    return yields(forecast(q, bias))


def replay(tape, noise, t, policy, bias=0.):
    run = Run()
    while run.tokens < len(tape):
        i = run.tokens
        q = tape[i]
        if policy == "online":
            rate = run.rate if run.rounds else 0.
            width = choose(predicted_yields(q, bias), t, rate)
        elif isinstance(policy, int):
            width = min(policy, len(q) + 1)
        else:
            width = policy[i]
        run.seconds += t[width - 1]
        run.rounds += 1
        run.slots += width
        for j, p in enumerate(q[:width - 1]):
            if noise[i + j] >= p:
                break
            run.tokens += 1
        run.tokens += 1  # the target emits on a mismatch or at the leaf
    return run


def beta_mass(a, b, scale):
    """Beta(15,5) CDF difference via the binomial tail, with integer numerators."""
    def cdf(x):
        return sum(comb(19, k) * x**k * (scale - x)**(19 - k) for k in range(15, 20))

    return (cdf(b) - cdf(a)) / scale**19


def prose_states():
    """Exact bin masses for Beta(15,5) rounded to the nearest .05."""
    edges = [0, *range(1, 40, 2), 40]
    return [(beta_mass(a, b, 40), i / 20)
            for i, (a, b) in enumerate(zip(edges, edges[1:]))]


def prose_plan(t, n):
    # Average over all future confidence draws. Only the current bin is observed.
    cost = [0.] * (n + 1)
    states = prose_states()
    widths = [bytearray(n) for _ in states]
    for i in reversed(range(n)):
        for row, (weight, p) in zip(widths, states):
            best, row[i] = step((p,) * min(3, n - i - 1), t, cost, i)
            cost[i] += weight * best
    return cost[0], widths


def auxiliary(t, latency, p, prefix=None):
    """Best fixed width using at least one auxiliary proposal."""
    first = 0 if prefix is None else 3
    base = reach = 1.
    if prefix is not None:
        base = sum(w * (1 + x + x*x + x**3) for w, x in prefix)
        reach = sum(w * x**3 for w, x in prefix)
    rates = []
    for i in range(first + 1, len(t)):
        reach *= p
        base += reach
        rates.append((base / (t[i] + latency * (i - first)), i + 1))
    return max(rates)


def threshold(t, latency, goal, prefix=None):
    lo, hi = 0., 1.
    if auxiliary(t, latency, hi, prefix)[0] < goal:
        return None
    for _ in range(50):
        p = (lo + hi) / 2
        if auxiliary(t, latency, p, prefix)[0] >= goal:
            hi = p
        else:
            lo = p
    return hi, auxiliary(t, latency, hi, prefix)[1]


def compare(key, streams, t):
    if key == "a":
        cost, rows = prose_plan(t, N)
    else:
        cost, widths = plan(streams[0][0], t)
    samples = []
    for tape, noise in streams:
        if key == "a":
            widths = [rows[round(20 * q[0]) if q else 0][i] for i, q in enumerate(tape)]
        fixed = [replay(tape, noise, t, m) for m in FIXED]
        padded = [N / (r.rounds * t[m - 1]) for m, r in zip(FIXED, fixed)]
        online = [replay(tape, noise, t, "online", b) for b in BIASES]
        opt = replay(tape, noise, t, widths)
        live = online[2]
        samples.append([*padded, *(r.rate for r in fixed), *(r.rate for r in online),
                        opt.rate, N / cost, live.slots / live.rounds, N / fixed[0].rounds,
                        live.rate - max(r.rate for r in fixed)])
    return [median(col) for col in zip(*samples)] + [
        min(row[10] for row in samples), max(row[10] for row in samples)]


def extension_rate(states, t, latency, p):
    charged = [v + latency * max(0, i - 3) for i, v in enumerate(t)]
    return dinkelbach([(w, yields((x,) * 3 + (p,) * 28)) for w, x in states], charged)


def continuous_bounds():
    n = 4096
    masses = [beta_mass(i, i + 1, n) for i in range(n)]
    t = times("zipf", .75)
    return tuple(extension_rate([(w, (i + side) / n) for i, w in enumerate(masses)],
                                t, .0005, 1.) for side in (0, 1))


def aux_table(route, factor):
    prefix = prose_states()
    t = times(route, factor)
    replace = times(route, factor, draft=0.)
    goal = dinkelbach([(w, yields((p,) * 3)) for w, p in prefix], t)
    for ms in (0., .5, 1., 1.5):
        latency = ms / 1000
        moderate, perfect = (extension_rate(prefix, t, latency, p) for p in (.75, 1.))
        print(route, factor, ms, f"{goal:.4f}", threshold(t, latency, goal, prefix),
              f"{moderate:.4f} {perfect:.4f}", threshold(replace, latency, goal),
              threshold(replace, latency, 100))


if __name__ == "__main__":
    budgets = list(product(("zipf", "sticky"), (.75, 1.)))
    print("mix route f | paid 4/8/16/28 | cap 4/8/16/28 | online -10/-5/0/+5/+10 | "
          "DP-MC DP-expected live-M tau4 paired-delta live-min live-max")
    for mix in "abcd":
        runs = [(workload(mix, seed), uniforms(seed)) for seed in range(422, 428)]
        for name, scale in budgets:
            metrics = compare(mix, runs, times(name, scale))
            print(mix, name, scale, *(f"{x:.4f}" for x in metrics))
    print("route f ms baseline append-break-even adaptive-.75 adaptive-perfect replace-break-even replace-100")
    for name, scale in budgets:
        aux_table(name, scale)
    print("Continuous Beta, perfect extension, Zipf .75x, .5 ms", continuous_bounds())
