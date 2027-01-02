"""Causal competing proposals (CCP) — CPU-side proposal mechanism prototype.

Everything here is a *proposal-path* mechanism: the target still verifies every
token, so no source can change the output. Sources and selector see only the
committed context and past verification outcomes. No RNG in the selector.

Surrogate target: a segment-scripted distribution p(.|ctx) over a small vocab.
It is a stand-in for a real model so that acceptance can be measured without a
target; nothing here is a hardware measurement.
"""
from __future__ import annotations
import math
import random
import zlib
from collections import defaultdict

V = 160
STRUCT = tuple(range(0, 32))
WORD = tuple(range(32, 128))
NUM = tuple(range(128, 160))

COPY, REPEAT, SCHEMA, NOVEL, COMPUTE, PROSE, DECOY = range(7)
KINDS = ("copy", "repeat", "schema", "novel", "compute", "prose", "decoy")

# 8 fixed schema templates (tool-call / json skeletons), structural tokens only.
TEMPLATES = [
    [1, 2, 3, 4, 5, 6, 7, 8],
    [1, 2, 9, 10, 5, 11, 12, 13],
    [14, 15, 3, 4, 16, 17, 6, 18],
    [1, 19, 20, 5, 21, 22, 7, 23],
    [24, 2, 3, 25, 5, 6, 26, 8],
    [1, 2, 27, 28, 5, 29, 6, 30],
    [14, 15, 9, 10, 16, 31, 12, 13],
    [24, 19, 20, 25, 21, 22, 26, 30],
]

FAMILIES = {
    # family: weights over (copy, repeat, schema, novel, compute, prose, decoy)
    "code":   (0.15, 0.10, 0.15, 0.30, 0.10, 0.10, 0.10),
    "debug":  (0.30, 0.10, 0.10, 0.15, 0.15, 0.10, 0.10),
    "reason": (0.05, 0.05, 0.10, 0.15, 0.35, 0.25, 0.05),
    "tools":  (0.20, 0.10, 0.35, 0.20, 0.05, 0.05, 0.05),
}
# Held-out uses a shifted mixture: more decoy, less copy, more novel.
SHIFT = (0.5, 0.6, 0.8, 1.3, 1.0, 1.2, 2.0)


def _zipf(rng, support, n=32):
    picked = rng.sample(list(support), min(n, len(support)))
    w = [1.0 / (i + 1) for i in range(len(picked))]
    s = sum(w)
    return {t: x / s for t, x in zip(picked, w)}


class Task:
    def __init__(self, family, seed, weights=None, n_prompt=120, n_emit=200):
        import random
        self.family = family
        self.seed = seed
        # crc32, not hash(): str hashing is salted per process, which would make
        # every reported number irreproducible across runs.
        rng = random.Random(zlib.crc32(f"{family}:{seed}".encode()) & 0xFFFFFFFF)
        w = weights or FAMILIES[family]
        self.prompt = [rng.choice(WORD) if rng.random() < 0.7 else rng.choice(STRUCT)
                       for _ in range(n_prompt)]
        self.prose = _zipf(rng, WORD)
        self.topics = [_zipf(rng, WORD, 24) for _ in range(3)]
        self.segments = []
        i = 0
        while i < n_emit:
            kind = rng.choices(range(7), weights=w, k=1)[0]
            length = rng.randint(6, 22)
            length = min(length, n_emit - i)
            if kind == COPY:
                src = rng.randint(0, max(0, n_prompt - length - 1))
                self.segments.append((kind, i, length, {"src": src}))
            elif kind == REPEAT:
                self.segments.append((kind, i, length, {"period": rng.randint(2, 5)}))
            elif kind == SCHEMA:
                self.segments.append((kind, i, length, {"tid": rng.randrange(len(TEMPLATES))}))
            elif kind == NOVEL:
                t = rng.randrange(3)
                seq = rng.choices(list(self.topics[t]), weights=list(self.topics[t].values()), k=length)
                self.segments.append((kind, i, length, {"topic": t, "seq": seq}))
            elif kind == COMPUTE:
                self.segments.append((kind, i, length, {"salt": rng.randrange(32)}))
            elif kind == PROSE:
                self.segments.append((kind, i, length, {}))
            else:  # DECOY
                m = rng.randint(4, 7)
                t = rng.randrange(3)
                seq = rng.choices(list(self.topics[t]), weights=list(self.topics[t].values()), k=length)
                self.segments.append((kind, i, length, {"m": m, "topic": t, "seq": seq}))
            i += length
        self.total = n_emit

    def seg_at(self, i):
        for s in self.segments:
            if s[1] <= i < s[1] + s[2]:
                return s
        return self.segments[-1]


class Target:
    """p(.|ctx) for the surrogate. A function of the context only."""

    def __init__(self, task: Task):
        self.task = task
        self.prompt = task.prompt

    def _emitted(self, ctx):
        return ctx[len(self.prompt):]

    def dist(self, ctx):
        em = self._emitted(ctx)
        i = len(em)
        if i >= self.task.total:
            return {0: 1.0}
        kind, start, length, prm = self.task.seg_at(i)
        j = i - start
        if kind == COPY:
            src = prm["src"]
            true = self.prompt[(src + j) % len(self.prompt)]
            return _delta(true, 0.03, j)
        if kind == REPEAT:
            p = prm["period"]
            true = em[i - p] if i >= p else self.prompt[-1]
            return _delta(true, 0.03, j)
        if kind == SCHEMA:
            tpl = TEMPLATES[prm["tid"]]
            true = tpl[j % len(tpl)]
            return _delta(true, 0.05, j)
        if kind == NOVEL:
            return dict(self.task.topics[prm["topic"]])
        if kind == COMPUTE:
            a, b, c = (em[i - 1], em[i - 2], em[i - 3]) if i >= 3 else (1, 2, 3)
            true = NUM[(a * 37 + b * 17 + c * 11 + prm["salt"] + j) % len(NUM)]
            return _delta(true, 0.05, j)
        if kind == PROSE:
            return dict(self.task.prose)
        # DECOY: repeat the last m emitted tokens, then diverge.
        m = prm["m"]
        if j < m and i - m + j >= 0:
            return _delta(em[i - m + j], 0.03, j)
        return dict(self.task.topics[prm["topic"]])

    def argmax(self, ctx):
        d = self.dist(ctx)
        best, bp = None, -1.0
        for t in sorted(d):
            if d[t] > bp:
                best, bp = t, d[t]
        return best

    def sample(self, ctx, rng):
        d = self.dist(ctx)
        r = rng.random()
        acc = 0.0
        for t in sorted(d):
            acc += d[t]
            if r <= acc:
                return t
        return max(d, key=lambda t: (d[t], -t))


def _delta(true, eps, salt):
    d = {true: 1.0 - eps}
    k = 4
    for x in range(k):
        t = (true * 7 + salt * 13 + x * 29 + 5) % V
        if t == true:
            t = (t + 1) % V
        d[t] = d.get(t, 0.0) + eps / k
    return d


# ───────────────────────────── sources ─────────────────────────────
# A chain is a list of (token, strength, trivial). strength in [0,1].

SRC_COPY, SRC_LM, SRC_BANK, SRC_RECYCLE, SRC_DRAFT, SRC_NULL = range(6)
SRC_NAMES = ("copy", "lm", "bank", "recycle", "draft", "null")
TRIVIAL = {SRC_COPY}


class CopyIndex:
    """Incremental n-gram index: newest end per gram, per-position prev link."""

    MAX_HOPS = 32

    def __init__(self, n):
        self.n = n
        self.head = {}
        self.prev = []
        self.indexed = 0

    def _key(self, ctx, end):
        return tuple(ctx[end - self.n + 1:end + 1])

    def sync(self, ctx):
        last = len(ctx) - 1
        if self.indexed > last:
            self.head, self.prev, self.indexed = {}, [], 0
        end = last
        if end < self.n:
            return
        if len(self.prev) < end:
            self.prev.extend([None] * (end - len(self.prev)))
        for e in range(max(self.indexed, self.n - 1), end):
            k = self._key(ctx, e)
            self.prev[e] = self.head.get(k)
            self.head[k] = e
        self.indexed = max(self.indexed, end)

    def find(self, ctx, k):
        last = len(ctx) - 1
        if last - self.n + 1 < 0:
            return None
        self.sync(ctx)
        e = self.head.get(self._key(ctx, last))
        latest = None
        hops = 0
        while e is not None and hops < self.MAX_HOPS:
            if ctx[e - self.n + 1:e + 1] == ctx[last - self.n + 1:last + 1]:
                if e + k < len(ctx):
                    return e
                if latest is None:
                    latest = e
            e = self.prev[e] if e < len(self.prev) else None
            hops += 1
        return latest


def copy_after(ctx, e, k):
    out = []
    for p in range(e + 1, e + 1 + k):
        out.append(ctx[p] if p < len(ctx) else out[p - len(ctx)])
    return out


class CopySource:
    """Latest earlier occurrence with a continuation, self-overlap allowed."""
    name, sid, trivial = "copy", SRC_COPY, True

    def __init__(self, n=6, max_len=12):
        self.n, self.max_len = n, max_len
        self.index = None

    def reset(self):
        self.index = None

    def propose(self, ctx, k):
        if self.index is None:
            self.index = CopyIndex(self.n)
        k = min(k, self.max_len)
        e = self.index.find(ctx, k)
        if e is None:
            return []
        toks = copy_after(ctx, e, k)
        # evidence strength grows with how far back the match reaches
        s = min(1.0, self.n / 16.0)
        return [(t, s, True) for t in toks]


class LmSource:
    """Online in-request backoff n-gram LM (frequency, deterministic argmax)."""
    name, sid, trivial = "lm", SRC_LM, False

    def __init__(self, order=3):
        self.order = order
        self.tables = [defaultdict(lambda: defaultdict(int)) for _ in range(order)]
        self.seen = 0

    def reset(self):
        self.tables = [defaultdict(lambda: defaultdict(int)) for _ in range(self.order)]
        self.seen = 0

    def observe(self, ctx):
        while self.seen < len(ctx):
            i = self.seen
            for o in range(self.order):
                if i - o - 1 >= 0:
                    key = tuple(ctx[i - o - 1:i])
                    self.tables[o][key][ctx[i]] += 1
            self.seen += 1

    def propose(self, ctx, k):
        self.observe(ctx)
        chain, cur = [], list(ctx)
        for _ in range(k):
            pick, s = None, 0.0
            for o in range(self.order - 1, -1, -1):
                key = tuple(cur[len(cur) - o - 1:]) if o > 0 else ()
                row = self.tables[o].get(key)
                if not row:
                    continue
                tot = sum(row.values())
                t = min(row, key=lambda x: (-row[x], x))
                cand = (t, row[t] / (tot + 8.0))
                if cand[1] > s:
                    pick, s = cand
                break
            if pick is None:
                break
            chain.append((pick, min(1.0, s), False))
            cur.append(pick)
        return chain


class BankSource:
    """Frozen prior table built from a corpus disjoint from every task scored."""
    name, sid, trivial = "bank", SRC_BANK, False

    def __init__(self, order=3):
        self.order = order
        self.table = defaultdict(lambda: defaultdict(int))

    def reset(self):
        pass

    def build(self, sequences):
        for seq in sequences:
            for i in range(self.order, len(seq)):
                self.table[tuple(seq[i - self.order:i])][seq[i]] += 1

    def propose(self, ctx, k):
        chain, cur = [], list(ctx)
        for _ in range(k):
            key = tuple(cur[len(cur) - self.order:])
            row = self.table.get(key)
            if not row:
                break
            tot = sum(row.values())
            t = min(row, key=lambda x: (-row[x], x))
            chain.append((t, min(1.0, row[t] / (tot + 8.0)), False))
            cur.append(t)
        return chain


class RecycleSource:
    """Verify byproducts: target rows keyed by the row's last token.

    Proposal use only. Never sample from these rows (a row at another address
    does not preserve the target conditional at the emitted prefix).
    """
    name, sid, trivial = "recycle", SRC_RECYCLE, False

    def __init__(self):
        self.adj = defaultdict(list)

    def reset(self):
        self.adj = defaultdict(list)

    def observe_rows(self, rows):
        """rows: list of (last_token, next_token) from the last verify."""
        for last, nxt in rows:
            lst = self.adj[last]
            if nxt not in lst:
                lst.append(nxt)
                if len(lst) > 4:
                    lst.pop()

    def propose(self, ctx, k):
        chain, cur = [], list(ctx)
        for _ in range(k):
            lst = self.adj.get(cur[-1])
            if not lst:
                break
            t = lst[0]
            chain.append((t, 0.5, False))
            cur.append(t)
        return chain


def _derange(t):
    """Fixed token-confusion map: a bijection with no fixed point.

    Kept only because probe_drafter.py measures it: as a static mixture it is
    anti-predictive at low fidelity (agreement 0.000 at a=0.3) and perfect at
    a>=0.7, so it cannot model a drafter. Do not use it for the stand-in.
    """
    return (t + 37) % V


class DraftSource:
    """Drafter stand-in: samples from q = a*delta(argmax p) + (1-a)*uniform(p's support).

    `a` is the fidelity assumption (A2). Measured top-1 agreement against the
    target's argmax is 0.378/0.560/0.730/0.896 at a=0.3/0.5/0.7/0.9, so `a`
    actually controls drafter quality here. q is a proper distribution, so the
    rejection rule can be checked against it. This models a small drafter that
    approximates the target; it is not a measurement of DFlash2 or MTP.
    """
    name, sid, trivial = "draft", SRC_DRAFT, False

    def __init__(self, target, fidelity=0.7, seed=1):
        self.target = target
        self.a = fidelity
        self.seed = seed
        self.rng = random.Random(seed)

    def q(self, ctx):
        p = self.target.dist(ctx)
        sup = sorted(p)
        top = min(p, key=lambda t: (-p[t], t))
        q = {t: (1 - self.a) / len(sup) for t in sup}
        q[top] = q.get(top, 0.0) + self.a
        return q

    def _draw(self, q):
        r, acc = self.rng.random(), 0.0
        for t in sorted(q):
            acc += q[t]
            if r <= acc:
                return t
        return min(q, key=lambda t: (-q[t], t))

    def propose(self, ctx, k):
        chain, cur = [], list(ctx)
        for _ in range(k):
            q = self.q(cur)
            t = self._draw(q)
            chain.append((t, min(1.0, q[t]), False))
            cur.append(t)
        return chain

    def reset(self):
        self.rng = random.Random(self.seed)


class NullSource:
    """Negative control: a fixed pseudo-random chain that ignores the context."""
    name, sid, trivial = "null", SRC_NULL, False

    def __init__(self, seed=7):
        self.seed = seed

    def reset(self):
        pass

    def propose(self, ctx, k):
        out, h = [], self.seed
        for i in range(k):
            h = (h * 1103515245 + 12345 + i) & 0x7FFFFFFF
            out.append((h % V, 0.0, False))
        return out


# ──────────────────────────── calibrator ────────────────────────────
class Calibrator:
    """Decayed (tested, accepted) counts per (source, evidence bin).

    Labels come only from rows a past verify actually settled. Nothing here
    reads anything about the current step's outcome before it happens.
    """
    NBINS = 4

    def __init__(self, decay=0.98, prior_tested=8.0, prior_acc=4.0):
        self.decay = decay
        self.pt, self.pa = prior_tested, prior_acc
        self.bins = defaultdict(lambda: [0.0, 0.0])
        self.total = 0.0

    def bin_of(self, strength):
        return min(self.NBINS - 1, int(strength * self.NBINS))

    def est(self, sid, strength):
        """Shrink the measured rate toward the source's own reported strength.

        A source that reports high evidence starts high; labels override it.
        """
        t, a = self.bins[(sid, self.bin_of(strength))]
        return (a + self.pt * strength) / (t + self.pt)

    def label(self, sid, strength, accepted):
        b = self.bins[(sid, self.bin_of(strength))]
        b[0] += 1.0
        b[1] += 1.0 if accepted else 0.0
        self.total += 1.0

    def step(self):
        for b in self.bins.values():
            b[0] *= self.decay
            b[1] *= self.decay
        self.total *= self.decay


# ───────────────────────────── selector ─────────────────────────────
class Node:
    __slots__ = ("tok", "depth", "parent", "support", "trivial", "copy_any", "row")

    def __init__(self, tok, depth, parent):
        self.tok, self.depth, self.parent = tok, depth, parent
        self.support = {}   # sid -> strength
        self.trivial = True     # every supporting source is a copy source
        self.copy_any = False   # at least one supporting source is a copy source
        self.row = -1


def build_trie(chains):
    """chains: list of (sid, [(tok, strength, trivial), ...]). Returns root's children."""
    root = Node(None, 0, None)
    nodes = {(): root}
    for sid, chain in chains:
        path = ()
        for tok, s, triv in chain:
            path = path + (tok,)
            n = nodes.get(path)
            if n is None:
                n = nodes[path] = Node(tok, len(path), nodes[path[:-1]])
            n.support[sid] = max(n.support.get(sid, 0.0), s)
            n.trivial = n.trivial and triv
            n.copy_any = n.copy_any or triv
    return root, nodes


def select(chains, cal, budget, depth_cap=12, trivial_cap=None):
    """Deterministic prefix-only selection into a prefix tree.

    Admission is best-first by reach probability = running product of the best
    supporting source's calibrated conditional acceptance along the path.
    Ties: shallower, then lower token id. No RNG.
    """
    root, nodes = build_trie(chains)
    admitted = [root]
    root.row = 0
    children = defaultdict(list)
    for path, n in nodes.items():
        if path:
            children[id(n.parent)].append(n)
    cand = []
    for n in children[id(root)]:
        cand.append((cal.est_for(n), n))
    budget_nodes = budget - 1
    triv_used = 0
    while cand and len(admitted) - 1 < budget_nodes:
        cand.sort(key=lambda x: (-x[0], x[1].depth, x[1].tok))
        reach, n = cand.pop(0)
        if n.depth > depth_cap:
            continue
        if trivial_cap is not None and n.trivial:
            if triv_used >= int(trivial_cap * budget_nodes):
                continue
            triv_used += 1
        n.row = len(admitted)
        admitted.append(n)
        for c in children[id(n)]:
            cand.append((reach * cal.est_for(c), c))
    return admitted


def _est_for(self, n):
    return max((self.est(sid, s) for sid, s in n.support.items()), default=0.0)


Calibrator.est_for = _est_for


# ────────────────────────────── verify ──────────────────────────────
def row_ctx(root_ctx, tree, node):
    """Context the target sees at a node's row: committed + path tokens."""
    path = []
    cur = node
    while cur is not None and cur.tok is not None:
        path.append(cur.tok)
        cur = cur.parent
    return root_ctx + path[::-1]


def verify(target, ctx, tree, cal, rng=None, labels="siblings"):
    """Walk the tree. Returns (emitted, accepted_nodes, rows).

    Greedy when rng is None (target argmax), sampled otherwise (candidate-set
    rule: draw from p at the row, accept iff the draw is a child). Both are
    exact: every emitted token is a target draw at the emitted prefix.

    labels="chain"    labels the accepted path plus the one node the chain
                      would have followed at the stop (the engines' rule).
    labels="siblings" also labels every other child of every visited node,
                      which the same row already settled for free.
    """
    node = tree[0]
    emitted, accepted, rows = [], [], []
    while True:
        rctx = row_ctx(ctx, tree, node)
        d = target.dist(rctx)
        pick = (min(d, key=lambda t: (-d[t], t)) if rng is None else target.sample(rctx, rng))
        rows.append((rctx[-1] if rctx else -1, pick))
        kids = [c for c in tree if c.parent is node]
        hit = next((c for c in kids if c.tok == pick), None)
        if labels:
            if hit is not None:
                for sid, s in hit.support.items():
                    cal.label(sid, s, True)
            if labels == "siblings":
                for c in kids:
                    if c is not hit:
                        for sid, s in c.support.items():
                            cal.label(sid, s, False)
            elif hit is None and kids:
                lead = max(kids, key=lambda c: (cal.est_for(c), -c.depth, -c.tok))
                for sid, s in lead.support.items():
                    cal.label(sid, s, False)
        if hit is None:
            emitted.append(pick)
            break
        accepted.append(hit)
        emitted.append(hit.tok)
        node = hit
    if labels:
        cal.step()
    return emitted, accepted, rows


def _draw(dist, rng):
    r, acc = rng.random(), 0.0
    for t in sorted(dist):
        acc += dist[t]
        if r <= acc:
            return t
    return min(dist, key=lambda t: (-dist[t], t))


def verify_q(target, ctx, q_fn, rng, depth=4):
    """Speculative sampling against a real proposal distribution q.

    At each position the drafter draws d ~ q, the rule accepts d with
    probability min(1, p(d)/q(d)), and on rejection emits a draw from the
    normalized residual (p-q)+ and stops. A fully accepted run emits one bonus
    draw from p. The proposal must be drawn inside the rule: with a fixed
    proposal the acceptance probability is min(1,p(d)/q(d)) instead of
    sum_t min(p_t,q_t), and the emitted distribution is wrong.
    """
    emitted = []
    cur = list(ctx)
    for _ in range(depth):
        p = target.dist(cur)
        q = q_fn(cur)
        d = _draw(q, rng)
        qd, pd = q.get(d, 0.0), p.get(d, 0.0)
        if qd > 0 and rng.random() < min(1.0, pd / qd):
            emitted.append(d)
            cur.append(d)
            continue
        resid = {t: max(0.0, pr - q.get(t, 0.0)) for t, pr in p.items()}
        tot = sum(resid.values())
        if tot <= 1e-12:
            emitted.append(target.sample(cur, rng))
        else:
            emitted.append(_draw({t: v / tot for t, v in resid.items()}, rng))
        return emitted
    emitted.append(target.sample(cur, rng))
    return emitted
