"""Heterogeneous stream truths and the censored per-depth survival estimator.

Nothing here assumes streams share an acceptance profile: truths are per
stream, and the estimator keeps independent per-(stream, depth) counts.

Suffix shape (reference-wave8 S:994/1068/1188 + K:653):
  * a per-step backward n-gram match length L is drawn from `match`;
  * for L >= 4 the copied chain is available, length
    min(L, suffix_limit, ngram_graded_cap(L)); but the step only uses it when
    chain >= 6 or (chain >= 4 and ema_accept < chain);
  * when used, verification accepts min(k, round(rho * chain)) copied drafts
    (rho=1 is the exact-copy model; rho<1 is the noisy-copy sensitivity case).
  * the learned profile a[] is used on every non-suffix step.
"""

import math
import random
from dataclasses import dataclass, field

from refmodel import (DEFAULT_SUFFIX_LIMIT, DEFAULT_SUFFIX_MIN, SUFFIX_USE_MIN,
                      ngram_graded_cap, suffix_use_rule)

MAX_MODEL_DEPTH = 32


def _extend(a, depth=MAX_MODEL_DEPTH):
    a = list(a)
    while len(a) < depth:
        a.append(a[-1] if a else 0.0)
    return tuple(a[:depth])


@dataclass(frozen=True)
class StreamTruth:
    """One stream's draft-acceptance process."""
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
        """P(L >= j) for the drawn n-gram match length L."""
        if not self.match:
            return 0.0
        return sum(p for length, p in self.match if length >= j)

    def suffix_used_prob(self):
        """Probability the reference source selector chooses suffix (L>=6 branch)."""
        return self.match_cdf_tail(SUFFIX_USE_MIN) if self.match else 0.0

    def learned_survival(self, j):
        s = 1.0
        for m in range(min(j, MAX_MODEL_DEPTH)):
            s *= self.a[m]
        if j > MAX_MODEL_DEPTH:
            s *= self.a[-1] ** (j - MAX_MODEL_DEPTH)
        return s

    def survival(self, j):
        """Unconditional P(drafts 1..j accepted) under the fixed source rule.

        Diagnostic only; per-step oracle planning conditions on the observed
        suffix chain (see suffix_table_for_chain).
        """
        learned = self.learned_survival(j)
        if not self.match:
            return learned
        p_suffix = self.match_cdf_tail(max(j, SUFFIX_USE_MIN))
        p_learned = (1.0 - self.suffix_used_prob()) * learned
        return min(1.0, p_suffix + p_learned)

    def expected_tokens(self, k, source="learned"):
        if source == "learned":
            return 1.0 + sum(self.learned_survival(j) for j in range(1, k + 1))
        return 1.0 + sum(min(1.0, self.match_cdf_tail(j)) for j in range(1, k + 1))

    def table(self, cap, source="learned"):
        return [self.expected_tokens(k, source) for k in range(cap + 1)]

    def draw_match(self, rng):
        if not self.match:
            return 0
        u = rng.random()
        acc = 0.0
        for cand, p in self.match:
            acc += p
            if u <= acc:
                return cand
        return self.match[-1][0]

    def accept(self, rng, source, drafts, chain, rho=1.0):
        """Accepted draft prefix among `drafts` verified this step."""
        if source == "suffix":
            n = int(round(rho * chain))
            return min(drafts, max(0, n))
        accepted = 0
        for j in range(1, drafts + 1):
            if rng.random() < self.a[j - 1]:
                accepted = j
            else:
                break
        return accepted


def suffix_table_for_chain(chain, rho=1.0):
    """Oracle table [1 + min(k, round(rho*chain))] for an observed chain."""
    good = max(0, int(round(rho * chain)))
    return [1.0 + min(k, good) for k in range(chain + 1)]


# --------------------------------------------------------------------------
# Named heterogeneous profiles.  Illustrative workload shapes (not hardware
# measurements); all reported numbers are simulation.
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


def cliff_profile(name="cliff3", cliff=3, base=1.0):
    """Adversarial censored survivor: perfect through depth `cliff`, then 0."""
    return StreamTruth(name, "learned",
                       a=tuple(base for _ in range(cliff)) + (0.0,) * 8)


@dataclass
class SurvivalEstimator:
    """Per-depth conditional acceptance with censoring.

    update(k, a): depths 1..a succeeded, depth a+1 failed when a < k.  Depths
    beyond k are never trialled, so they stay at the prior.  Priors are
    independent per (stream, depth): no pooling across streams or depths.

    `pessimism` subtracts that many posterior standard deviations (Lcb=1).
    `pessimism=0` is the optimistic strawman; `FlatExtrapEstimator` is the
    naive "reuse the deepest observed conditional" survivor-bias strawman.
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
        accepted = max(0, min(int(accepted), int(k)))
        for j in range(1, min(accepted, self.max_depth) + 1):
            self.trials[j] += 1
            self.wins[j] += 1
        if accepted < k and accepted + 1 <= self.max_depth:
            self.trials[accepted + 1] += 1

    def posterior(self, j):
        if j > self.max_depth:
            a, b = self.alpha, self.beta
        else:
            a = self.alpha + self.wins[j]
            b = self.beta + self.trials[j] - self.wins[j]
        return a, b

    def mean_cond(self, j):
        a, b = self.posterior(j)
        return a / (a + b)

    def cond(self, j):
        a, b = self.posterior(j)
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

    def mean_survival(self, j):
        s = 1.0
        for m in range(1, j + 1):
            s *= self.mean_cond(m)
        return s

    def calibrated_survival(self, cap):
        """Posterior-mean table (no LCB) used only for calibration diagnostics."""
        out = [1.0]
        s = 1.0
        for j in range(1, cap + 1):
            s *= self.mean_cond(j)
            out.append(out[-1] + s)
        return out


class FlatExtrapEstimator(SurvivalEstimator):
    """Adversarial survivor-bias strawman: assume the deepest trialed
    conditional holds forever (unobserved depths copy it)."""

    def cond(self, j):
        d = self.max_observed_depth()
        if j > d:
            return super().cond(d if d else 1)
        return super().cond(j)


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
