"""Heterogeneous stream truths and the censored per-depth survival estimator.

Nothing in this module assumes streams share an acceptance profile: truths are
per stream, and the estimator keeps independent per-(stream, depth) counts.
"""

import math
import random
from dataclasses import dataclass, field

from refmodel import DEFAULT_SUFFIX_LIMIT, SUFFIX_USE_MIN, ngram_graded_cap

MAX_MODEL_DEPTH = 32


def _extend(a, depth=MAX_MODEL_DEPTH):
    a = list(a)
    while len(a) < depth:
        a.append(a[-1] if a else 0.0)
    return tuple(a[:depth])


@dataclass(frozen=True)
class StreamTruth:
    """One stream's draft-acceptance process.

    kind "suffix": an n-gram continuation of random match length L exists
    (L >= DEFAULT_SUFFIX_MIN); policies use it when L >= SUFFIX_USE_MIN.
    kind "learned": a drafter chain with per-depth conditional acceptance.
    A suffix stream also carries a learned profile, used when no suffix chain
    is long enough to be used.
    """
    name: str
    kind: str
    a: tuple = ()
    match: tuple = ()
    sampled: bool = False

    def __post_init__(self):
        object.__setattr__(self, "a", _extend(self.a))
        total = sum(p for _, p in self.match)
        if self.match and abs(total - 1.0) > 1e-9:
            raise ValueError(f"{self.name}: match pmf sums to {total}")

    def match_cdf_tail(self, j):
        """P(L >= j)."""
        if not self.match:
            return 0.0
        return sum(p for length, p in self.match if length >= j)

    def suffix_used_prob(self):
        return self.match_cdf_tail(SUFFIX_USE_MIN) if self.match else 0.0

    def survival(self, j):
        """P(drafts 1..j all accepted) under the fixed source rule."""
        learned = 1.0
        for m in range(j):
            learned *= self.a[m]
        if not self.match:
            return learned
        p_suffix = self.match_cdf_tail(max(j, SUFFIX_USE_MIN))
        p_learned = (1.0 - self.suffix_used_prob()) * learned
        return min(1.0, p_suffix + p_learned)

    def expected_tokens(self, k):
        return 1.0 + sum(self.survival(j) for j in range(1, k + 1))

    def table(self, cap):
        return [self.expected_tokens(k) for k in range(cap + 1)]

    def draw_match(self, rng):
        """This step's n-gram backward match length (0 without a suffix source)."""
        if not self.match:
            return 0
        u = rng.random()
        acc = 0.0
        for cand, p in self.match:
            acc += p
            if u <= acc:
                return cand
        return self.match[-1][0]

    def accept(self, rng, source, drafts, suffix_len, rho=1.0):
        """Accepted prefix among the drafts actually verified this step.

        suffix source: a copied chain of length suffix_len verifies up to
        rho * suffix_len (rho = 1 is the exact-copy model; rho < 1 is the
        noisy-copy sensitivity case).
        learned source: per-depth conditional acceptance.
        """
        if source == "suffix":
            return min(drafts, max(0, int(round(rho * suffix_len))))
        accepted = 0
        for j in range(1, drafts + 1):
            if rng.random() < self.a[j - 1]:
                accepted = j
            else:
                break
        return accepted


# --------------------------------------------------------------------------
# Named heterogeneous profiles.  Values are illustrative workload shapes, not
# measurements: they exist to make the streams differ, and every reported
# number is labelled as simulation.
# --------------------------------------------------------------------------
def profiles():
    return {
        "prose": StreamTruth("prose", "learned",
                             a=(0.72, 0.58, 0.45, 0.35, 0.28, 0.22, 0.18, 0.15)),
        "code": StreamTruth("code", "learned",
                            a=(0.85, 0.70, 0.30, 0.12, 0.05, 0.03, 0.02, 0.01)),
        "math": StreamTruth("math", "learned",
                            a=(0.60, 0.55, 0.50, 0.45, 0.40, 0.35, 0.30, 0.25)),
        "chat": StreamTruth("chat", "learned",
                            a=(0.45, 0.25, 0.12, 0.06, 0.03, 0.02, 0.01, 0.01)),
        "weak": StreamTruth("weak", "learned",
                            a=(0.30, 0.15, 0.08, 0.04, 0.02, 0.01, 0.01, 0.01)),
        "edit": StreamTruth("edit", "suffix",
                            a=(0.35, 0.20, 0.10, 0.05),
                            match=((3, 0.15), (12, 0.35), (20, 0.30), (40, 0.20))),
        "json": StreamTruth("json", "suffix",
                            a=(0.50, 0.35, 0.20, 0.10),
                            match=((5, 0.40), (7, 0.35), (9, 0.25))),
        "bursty": StreamTruth("bursty", "suffix",
                              a=(0.20, 0.10, 0.05, 0.02),
                              match=((0, 0.50), (2, 0.20), (14, 0.30))),
    }


@dataclass
class SurvivalEstimator:
    """Per-depth conditional acceptance with censoring.

    update(k, a): depths 1..a succeeded, depth a+1 failed when a < k.  Depths
    beyond k are never trialled, so they stay at the prior.  Priors are
    independent per (stream, depth): no pooling across streams or depths.
    """
    max_depth: int
    alpha: float = 1.0
    beta: float = 3.0
    pessimism: float = 1.0
    trials: list = field(default=None)
    wins: list = field(default=None)

    def __post_init__(self):
        if self.trials is None:
            self.trials = [0] * (self.max_depth + 1)
            self.wins = [0] * (self.max_depth + 1)

    def update(self, k, accepted):
        for j in range(1, min(accepted, self.max_depth) + 1):
            self.trials[j] += 1
            self.wins[j] += 1
        if accepted < k and accepted + 1 <= self.max_depth:
            self.trials[accepted + 1] += 1

    def cond(self, j):
        if j > self.max_depth:
            a, b = self.alpha, self.beta
        else:
            a = self.alpha + self.wins[j]
            b = self.beta + self.trials[j] - self.wins[j]
        mean = a / (a + b)
        if self.pessimism:
            var = a * b / ((a + b) ** 2 * (a + b + 1))
            mean = max(0.0, mean - self.pessimism * math.sqrt(var))
        return min(1.0, mean)

    def survival(self, j):
        s = 1.0
        for m in range(1, j + 1):
            s *= self.cond(m)
        return s

    def table(self, cap):
        out = [1.0]
        s = 1.0
        for j in range(1, cap + 1):
            s *= self.cond(j)
            out.append(out[-1] + s)
        return out

    def max_observed_depth(self):
        return max((j for j in range(1, self.max_depth + 1) if self.trials[j]), default=0)


def random_profile(rng, name="rnd", kind=None, depth=8):
    """Random heterogeneous truth for differential tests."""
    kind = kind or rng.choice(["learned", "suffix"])
    base = rng.uniform(0.05, 0.95)
    decay = rng.uniform(0.5, 1.0)
    a = tuple(max(0.0, min(1.0, base * decay ** j + rng.uniform(-0.05, 0.05)))
             for j in range(depth))
    match = ()
    if kind == "suffix":
        lengths = sorted(rng.sample(range(0, 20), rng.randint(2, 4)))
        raw = [rng.uniform(0.1, 1.0) for _ in lengths]
        total = sum(raw)
        match = tuple((l, p / total) for l, p in zip(lengths, raw))
    return StreamTruth(name, kind, a=a, match=match)


def rng_for(seed):
    return random.Random(seed)
