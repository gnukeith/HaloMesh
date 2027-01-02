"""A10 causal proposal race: sources, censored survival, rate-maximising policy.

CAUSALITY CONTRACT (the thing the prior study violated):
  a source is handed a `Prefix` view that raises IndexError at the causal
  boundary. It can read the committed tokens t[0:p] and nothing else. It never
  receives the fixture, the target, a target distribution, or any parameter of
  the target. tests.py re-checks this behaviourally with two different
  continuations after p.

Target in this lane = the fixture itself. The target's "distribution" is a point
mass on the human's next token; there are no logits anywhere in this file and
none are borrowed.
"""
from __future__ import annotations

EOS = -1          # target-only sentinel, never proposed by any source
KMAX = 8          # maximum offered draft tokens per step
EV_BINS = 4       # evidence bins per (source, depth)
NSRC = 5          # copy, ngram, prior, null, leaky(control only)
SID_COPY, SID_NGRAM, SID_PRIOR, SID_NULL, SID_LEAKY = range(5)
SRC_NAMES = ("copy", "ngram", "prior", "null", "leaky")


class Prefix:
    """Read-only causal view of the committed tokens t[0:n]."""

    __slots__ = ("_t", "_n")

    def __init__(self, toks, n):
        self._t, self._n = toks, n

    def __len__(self):
        return self._n

    def __getitem__(self, i):
        if i < 0 or i >= self._n:
            raise IndexError("causal boundary")
        return self._t[i]

    def gram(self, end, m):
        """The m tokens ending at index `end` (inclusive)."""
        if end >= self._n or end - m + 1 < 0:
            raise IndexError("causal boundary")
        return tuple(self._t[end - m + 1:end + 1])


# ----------------------------------------------------------------- sources
# A source returns a chain [(token, strength)], strength in [0, 1].

class CopySource:
    """Longest-match suffix copy inside this request's own committed prefix."""

    NMAX = 8

    def __init__(self):
        self.pos = [dict() for _ in range(self.NMAX + 1)]
        self.indexed = 0

    def reset(self):
        self.pos = [dict() for _ in range(self.NMAX + 1)]
        self.indexed = 0

    def _sync(self, pre):
        n = len(pre)
        for e in range(self.indexed, n - 1):
            for m in range(1, self.NMAX + 1):
                if e - m + 1 < 0:
                    break
                self.pos[m][pre.gram(e, m)] = e
        if n - 1 > self.indexed:
            self.indexed = n - 1

    def propose(self, pre, kmax):
        n = len(pre)
        if n < 2:
            return []
        self._sync(pre)
        last = n - 1
        best_e, best_m = None, 0
        for m in range(min(self.NMAX, n - 1), 0, -1):
            e = self.pos[m].get(pre.gram(last, m))
            if e is not None:
                best_e, best_m = e, m
                break
        if best_e is None:
            return []
        avail = n - (best_e + 1)
        if avail <= 0:
            return []
        s = best_m / self.NMAX
        out = []
        for j in range(min(kmax, KMAX)):
            p = best_e + 1 + j
            out.append((pre[p] if p < n else out[j - avail], s))
        return out


class NgramSource:
    """In-request backoff n-gram; tables see only this request's prefix."""

    def __init__(self, order=4):
        self.order = order
        self.tab = [dict() for _ in range(order + 1)]
        self.seen = 0

    def reset(self):
        self.tab = [dict() for _ in range(self.order + 1)]
        self.seen = 0

    def _sync(self, pre):
        n = len(pre)
        for i in range(self.seen, n):
            for o in range(0, self.order + 1):
                if i - o < 0:
                    break
                ctx = pre.gram(i - 1, o) if o else ()
                row = self.tab[o].setdefault(ctx, {})
                row[pre[i]] = row.get(pre[i], 0) + 1
        self.seen = n

    def propose(self, pre, kmax):
        n = len(pre)
        if n < 1:
            return []
        self._sync(pre)
        cur = list(pre.gram(n - 1, min(self.order, n)))
        chain = []
        for _ in range(min(kmax, KMAX)):
            pick, s = None, 0.0
            for o in range(min(self.order, len(cur)), -1, -1):
                ctx = tuple(cur[len(cur) - o:]) if o else ()
                row = self.tab[o].get(ctx)
                if not row:
                    continue
                tot = sum(row.values())
                t = min(row, key=lambda x: (-row[x], x))
                c = (o / self.order) * (row[t] / (tot + 4.0))
                pick, s = t, c
                break
            if pick is None:
                break
            chain.append((pick, s))
            cur.append(pick)
        return chain


class PriorSource:
    """Frozen cross-request order-3 table built from TRAIN repos only."""

    ORDER = 3

    def __init__(self, table):
        self.table = table

    def reset(self):
        pass

    def propose(self, pre, kmax):
        n = len(pre)
        if n < self.ORDER:
            return []
        cur = list(pre.gram(n - 1, self.ORDER))
        chain = []
        for _ in range(min(kmax, KMAX)):
            row = self.table.get((cur[0] << 32) | (cur[1] << 16) | cur[2])
            if row is None:
                break
            top, topc, tot = row & 0xFFFFF, (row >> 20) & 0xFFFFF, row >> 40
            chain.append((top, topc / (tot + 4.0)))
            cur = cur[1:] + [top]
        return chain


class NullSource:
    """Negative control: a fixed chain that ignores the context entirely."""

    def __init__(self, seed=7):
        self.seed = seed

    def reset(self):
        pass

    def propose(self, pre, kmax):
        out, h = [], self.seed
        for i in range(min(kmax, KMAX)):
            h = (h * 1103515245 + 12345 + i) & 0x7FFFFFFF
            out.append((h % 4096, 0.0))
        return out


class LeakySource:
    """DELIBERATELY NON-CAUSAL control, used only by tests.py.

    It reads the unseen continuation. The causality test must fail on it; that
    is the whole point of having it.
    """

    def __init__(self):
        self.future = None

    def reset(self):
        pass

    def propose(self, pre, kmax):
        out = []
        base = len(pre)
        for j in range(min(kmax, KMAX)):
            out.append((self.future[base + j], 1.0))
        return out


# --------------------------------------------------------------- survival
class Survival:
    """Discounted per-(source, evidence bin, depth) acceptance on the censored
    risk set: a depth is scored only if that depth was actually verified."""

    def __init__(self, frozen=None, w=8.0, decay=0.996, a0=0.25):
        self.decay, self.w, self.a0 = decay, w, a0
        self.reach = [[[0.0] * (KMAX + 1) for _ in range(EV_BINS)]
                      for _ in range(NSRC)]
        self.acc = [[[0.0] * (KMAX + 1) for _ in range(EV_BINS)]
                    for _ in range(NSRC)]
        self.labels = 0
        if frozen is not None:
            for s in range(NSRC):
                for e in range(EV_BINS):
                    for d in range(1, KMAX + 1):
                        r, a = frozen[s][e][d]
                        self.reach[s][e][d] = w * r
                        self.acc[s][e][d] = w * a

    def marginal(self, s, e, d):
        r, a = self.reach[s][e][d], self.acc[s][e][d]
        return (a + self.a0 * self.w) / (r + self.w)

    def observe(self, s, e, d, ok):
        self.reach[s][e][d] += 1.0
        if ok:
            self.acc[s][e][d] += 1.0
        self.labels += 1

    def step(self):
        g = self.decay
        for s in range(NSRC):
            for e in range(EV_BINS):
                rs, ac = self.reach[s][e], self.acc[s][e]
                for d in range(1, KMAX + 1):
                    rs[d] *= g
                    ac[d] *= g


# ------------------------------------------------------------------- cost
class Cost:
    """Dimensionless. One unit = one engine step's fixed target-forward floor.
    Structure follows a01/hm_continue.hpp; the numbers are a swept operating
    point, never a measurement."""

    def __init__(self, c_step=1.0, c_v=0.10, c_rb=0.02, ds=1.0):
        self.c_step, self.c_v, self.c_rb, self.ds = c_step, c_v, c_rb, ds
        self.c_tr0, self.c_tr, self.c_tail = 0.05 * ds, 0.02 * ds, 0.10 * ds

    def step_cost(self, K, rows, discarded):
        draft = 0.0 if K == 0 else (
            self.c_tr0 + self.c_tr * K + self.c_tail * max(0, K - 1))
        return draft + self.c_step + self.c_v * rows + self.c_rb * discarded


# ----------------------------------------------------------------- policy
def evidence_bin(strength, agree):
    return min(EV_BINS - 1, int(strength * EV_BINS) + (agree - 1))


class Race:
    """Adaptive proposal race: choose (source, K) maximising E[R] - lambda*E[T]."""

    def __init__(self, cost, surv, shuffle=None):
        self.cost, self.surv, self.shuffle = cost, surv, shuffle

    def choose(self, chains, remaining, lam, restrict=None):
        c = self.cost
        # K = 0 is always on the menu: one verify row, one token, no draft work.
        best, best_val = (None, 0), 1.0 - lam * (c.c_step + c.c_v)
        agree = {}
        for sid, ch in chains.items():
            for d, (tok, _s) in enumerate(ch, start=1):
                agree.setdefault(d, {})
                agree[d][tok] = agree[d].get(tok, 0) + 1
        for sid in sorted(chains):
            ch = chains[sid]
            if not ch or (restrict is not None and sid != restrict):
                continue
            evs = []
            for d, (tok, s) in enumerate(ch, start=1):
                e = evidence_bin(s, agree[d][tok])
                evs.append(self.shuffle[e] if self.shuffle else e)
            S, slist = 1.0, [1.0]
            for d, e in enumerate(evs, start=1):
                S *= self.surv.marginal(sid, e, d)
                slist.append(S)
            for K in range(1, min(len(ch), remaining) + 1):
                rows = K + (1 if K < remaining else 0)
                er = min(sum(slist[0:rows]), float(remaining))
                cost = c.step_cost(K, rows, max(0.0, rows - er))
                val = er - lam * cost
                if val > best_val + 1e-12:
                    best, best_val = (sid, K), val
        return best
