#!/usr/bin/env python3
"""D80 counterstudy: independent held-out synthetic challenge to a04 CCP.

Original synthetic generator (five task families, six causal regimes), exact
greedy/sampled checks, causal pool ceiling, and cost-aware comparisons against
a04's read-only implementation. No repo prompts, network, hardware, or writes
outside this directory.

Run from this directory:
  taskset -c 12 python3 counterstudy.py --a04 /path/to/cycle/a04
"""
from __future__ import annotations

import argparse
import json
import math
import os
import random
import statistics
import sys
import time
import zlib
from collections import defaultdict

sys.dont_write_bytecode = True

# --------------------------------------------------------------------------
# Original synthetic vocabulary / generator (independent of a04).
# --------------------------------------------------------------------------
V = 64
STRUCT = tuple(range(0, 16))
WORD = tuple(range(16, 48))
NUM = tuple(range(48, 64))

NOVEL, COPY, REPEAT, CALC, SCHEMA, PROSE = range(6)
KIND_NAMES = ("novel", "copy", "repeat", "calc", "schema", "prose")

FAMILIES = (
    "unfamiliar_coding",
    "debugging",
    "math",
    "tool_planning",
    "repetitive_copying",
)

# family: weights over (novel, copy, repeat, calc, schema, prose)
FAMILY_W = {
    "unfamiliar_coding": (0.42, 0.08, 0.05, 0.12, 0.13, 0.20),
    "debugging": (0.16, 0.30, 0.12, 0.14, 0.10, 0.18),
    "math": (0.12, 0.05, 0.05, 0.58, 0.10, 0.10),
    "tool_planning": (0.12, 0.18, 0.05, 0.05, 0.40, 0.20),
    "repetitive_copying": (0.05, 0.40, 0.35, 0.05, 0.05, 0.10),
}
# Within-family regime shift: less copy/repeat/schema, more novel/calc/prose.
SHIFT_REGIME = (1.5, 0.5, 0.5, 1.3, 0.65, 1.35)

# Scenario family mixtures for aggregate weighting (sum to 1).
MIX_SAME = {f: 0.2 for f in FAMILIES}
MIX_SHIFT = {
    "unfamiliar_coding": 0.35,
    "debugging": 0.20,
    "math": 0.25,
    "tool_planning": 0.10,
    "repetitive_copying": 0.10,
}


def mix(*vals: int) -> int:
    h = 0x9E3779B1
    for v in vals:
        h ^= (int(v) + 0x7F4A7C15) & 0xFFFFFFFF
        h = (h * 0x85EBCA6B) & 0xFFFFFFFF
        h ^= h >> 13
        h = (h * 0xC2B2AE35) & 0xFFFFFFFF
        h ^= h >> 16
    return h & 0xFFFFFFFF


def peak(true: int, eps: float, salt: int, k: int = 4) -> dict[int, float]:
    """Peaked distribution over true plus k deterministic distractors."""
    d = {true: 1.0 - eps}
    for r in range(k):
        t = (true * 9 + mix(salt, r, true) + r * 17) % V
        while t == true or t in d:
            t = (t + 1) % V
        d[t] = d.get(t, 0.0) + eps / k
    return d


class SynthTask:
    """Causal task: target p(.|ctx) uses only ctx + static task parameters."""

    def __init__(self, family, seed, n_prompt=48, n_emit=96,
                 regime_shift=None, tag="base"):
        if family not in FAMILY_W:
            raise ValueError(family)
        rng = random.Random(zlib.crc32(f"d80:{tag}:{family}:{seed}".encode()))
        self.family = family
        self.seed = seed
        self.tag = tag
        self.n_prompt = n_prompt
        self.n_emit = n_emit
        self.total = n_emit  # compatibility for read-only a04 run_task
        self.key = rng.randrange(1, 1 << 30)

        # Task-specific schemas (never shared with bank/task seeds).
        self.templates = []
        self.slots = []
        for _ in range(3):
            L = rng.randint(5, 8)
            tpl = [rng.choice(STRUCT) for _ in range(L)]
            self.templates.append(tpl)
            self.slots.append([j for j in range(L) if j % 3 == 2])

        if family == "repetitive_copying":
            base = [self._prompt_tok(rng, family) for _ in range(n_prompt // 2)]
            prompt = base + base[:]
        elif family == "debugging":
            prompt = [self._prompt_tok(rng, family) for _ in range(n_prompt)]
            a = rng.randrange(0, n_prompt - 20)
            b = a + 12
            prompt[b:b + 8] = prompt[a:a + 8]
        elif family == "tool_planning":
            prompt = [self._prompt_tok(rng, family) for _ in range(n_prompt)]
            tpl0 = self.templates[0]
            seg = (tpl0 * 4)[:8]
            for start in (4, 26):
                prompt[start:start + 8] = seg
        else:
            prompt = [self._prompt_tok(rng, family) for _ in range(n_prompt)]
        self.prompt = prompt

        self.zipf_support = tuple(rng.sample(WORD, 16))
        self.novel_table = tuple(rng.choice(WORD) for _ in range(64))

        base_w = FAMILY_W[family]
        if regime_shift is None:
            weights = base_w
        else:
            weights = tuple(a * b for a, b in zip(base_w, regime_shift))
        self.weights = weights

        self.segments = []
        self.pos_info = [None] * n_emit
        i = 0
        while i < n_emit:
            kind = rng.choices(range(6), weights=weights, k=1)[0]
            length = rng.randint(7, 16)
            if kind in (COPY, REPEAT, SCHEMA):
                length = max(length, 10)
            length = min(length, n_emit - i)
            if kind == COPY:
                max_src = max(0, n_prompt - length)
                prm = {"src": rng.randrange(0, max_src + 1)}
            elif kind == REPEAT:
                prm = {"period": rng.randint(1, 5)}
            elif kind == CALC:
                prm = {"salt": rng.randrange(16)}
            elif kind == SCHEMA:
                prm = {"tid": rng.randrange(3), "slot_seed": rng.randrange(n_prompt)}
            elif kind == PROSE:
                prm = {"topic": rng.randrange(2)}
            else:
                prm = {}
            self.segments.append((kind, i, length, prm))
            for pos in range(i, i + length):
                self.pos_info[pos] = (kind, i, prm)
            i += length

    @staticmethod
    def _prompt_tok(rng, family):
        if family == "math":
            ps, pw, pn = 0.25, 0.15, 0.60
        elif family == "unfamiliar_coding":
            ps, pw, pn = 0.35, 0.45, 0.20
        elif family == "tool_planning":
            ps, pw, pn = 0.35, 0.45, 0.20
        else:
            ps, pw, pn = 0.35, 0.40, 0.25
        r = rng.random()
        if r < ps:
            return rng.choice(STRUCT)
        if r < ps + pw:
            return rng.choice(WORD)
        return rng.choice(NUM)


class SynthTarget:
    """p(.|ctx), strictly a function of the committed context."""

    def __init__(self, task: SynthTask):
        self.task = task
        self.n_prompt = task.n_prompt

    def dist(self, ctx):
        t = self.task
        i = len(ctx) - t.n_prompt
        if i < 0:
            return peak(0, 0.1, 0)
        if i >= t.n_emit:
            return {0: 1.0}
        kind, start, prm = t.pos_info[i]
        j = i - start
        if kind == NOVEL:
            a = ctx[-1] if len(ctx) >= 1 else 0
            b = ctx[-2] if len(ctx) >= 2 else 1
            idx = mix(a, b, t.key, 17) & 63
            true = t.novel_table[idx]
            return peak(true, 0.08, mix(i, a, b))
        if kind == COPY:
            true = t.prompt[(prm["src"] + j) % t.n_prompt]
            return peak(true, 0.02, i)
        if kind == REPEAT:
            p = prm["period"]
            true = ctx[-p] if len(ctx) >= p else 0
            return peak(true, 0.02, i)
        if kind == CALC:
            a = ctx[-1] & 15 if len(ctx) >= 1 else 1
            b = ctx[-2] & 15 if len(ctx) >= 2 else 2
            true = NUM[(a * 3 + b * 5 + prm["salt"]) % len(NUM)]
            return peak(true, 0.01, i)
        if kind == SCHEMA:
            tid = prm["tid"]
            tpl = t.templates[tid]
            L = len(tpl)
            pos = j % L
            cyc = j // L
            slots = t.slots[tid]
            if pos in slots:
                si = prm["slot_seed"] + cyc * len(slots) + slots.index(pos)
                true = t.prompt[si % t.n_prompt]
            else:
                true = tpl[pos]
            return peak(true, 0.02 + 0.005 * ((tid + pos) % 3), i)
        # PROSE: rotated zipf over task-specific support; argmax moves with ctx.
        sup = t.zipf_support
        h = mix(ctx[-1] if ctx else 0, ctx[-2] if len(ctx) > 1 else 0, t.key, i)
        hot = h % len(sup)
        n = len(sup)
        w = [1.0 / (1 + ((r - hot) % n)) for r in range(n)]
        s = sum(w)
        return {sup[r]: w[r] / s for r in range(n)}

    def argmax(self, ctx):
        d = self.dist(ctx)
        return min(d, key=lambda x: (-d[x], x))

    def sample(self, ctx, rng):
        d = self.dist(ctx)
        r = rng.random()
        acc = 0.0
        for t in sorted(d):
            acc += d[t]
            if r <= acc:
                return t
        return min(d, key=lambda x: (-d[x], x))


def serial_greedy(task):
    tgt = SynthTarget(task)
    ctx = list(task.prompt)
    out = []
    for _ in range(task.n_emit):
        tok = tgt.argmax(ctx)
        out.append(tok)
        ctx.append(tok)
    return out


# --------------------------------------------------------------------------
# Load read-only a04 implementation.
# --------------------------------------------------------------------------
A04_DIR = None


def load_a04(path):
    global A04_DIR
    path = os.path.abspath(path)
    if path not in sys.path:
        sys.path.insert(0, path)
    import ccp as a04ccp  # noqa: E402
    import run as a04run  # noqa: E402
    A04_DIR = path
    return a04ccp, a04run


# --------------------------------------------------------------------------
# Sources: a04 sources plus a causal blind drafter and corrected LM baseline.
# --------------------------------------------------------------------------
class FixedLmSource:
    """Corrected online backoff n-gram LM (fixed unigram fallback/bug)."""

    name, sid, trivial = "lm", 1, False

    def __init__(self, order=3):
        self.order = order
        self.tables = None
        self.seen = 0
        self.reset()

    def reset(self):
        self.tables = [defaultdict(lambda: defaultdict(int)) for _ in range(self.order)]
        self.seen = 0

    def observe(self, ctx):
        while self.seen < len(ctx):
            i = self.seen
            for L in range(1, self.order + 1):
                if i >= L:
                    self.tables[L - 1][tuple(ctx[i - L:i])][ctx[i]] += 1
            self.seen += 1

    def propose(self, ctx, k):
        self.observe(ctx)
        chain, cur = [], list(ctx)
        for _ in range(k):
            pick, s = None, 0.0
            for L in range(min(self.order, len(cur)), 0, -1):
                row = self.tables[L - 1].get(tuple(cur[-L:]))
                if not row:
                    continue
                tot = sum(row.values())
                t = min(row, key=lambda x: (-row[x], x))
                pick, s = t, row[t] / (tot + 8.0)
                break
            if pick is None:
                break
            chain.append((pick, min(1.0, s), False))
            cur.append(pick)
        return chain


class BlindDraftSource:
    """Causal small-drafter stand-in: no access to target.dist/support.

    Predicts from local context (copy/repeat heuristics + frozen n-gram prior
    trained on disjoint bank corpus), then samples q on its own 5-token support.
    """

    name, sid, trivial = "draft_blind", 4, False

    def __init__(self, fidelity=0.7, seed=1, prior_table=None, order=3):
        self.a = fidelity
        self.seed = seed
        self.prior = prior_table or {}
        self.order = order
        self.rng = random.Random(seed)

    def reset(self):
        self.rng = random.Random(self.seed)

    def _predict(self, cur):
        # 1. repeat heuristic: detect period 1..5 from immediate past.
        n = len(cur)
        for p in range(1, min(5, n // 2) + 1):
            if cur[-p:] == cur[-2 * p:-p]:
                return cur[-p]
        # 2. copy heuristic: latest prior occurrence of suffix with continuation.
        for L in range(min(5, n), 2, -1):
            q = cur[-L:]
            for end in range(n - 2, L - 2, -1):
                if cur[end - L + 1:end + 1] == q:
                    nxt = cur[end + 1]
                    return nxt
        # 3. frozen n-gram prior.
        if self.prior:
            for L in range(min(self.order, n), 0, -1):
                row = self.prior.get(("ng", L, tuple(cur[-L:])))
                if row:
                    return min(row, key=lambda x: (-row[x], x))
        # 4. deterministic context hash fallback.
        return mix(cur[-1] if cur else 0, cur[-2] if len(cur) > 1 else 0,
                   self.seed, 99) % V

    def _q(self, pred):
        K = 5
        q = {pred: self.a + (1.0 - self.a) / K}
        x = 1
        while len(q) < K:
            d = mix(pred, x * 31, self.seed) % V
            if d not in q:
                q[d] = (1.0 - self.a) / K
            x += 1
        return q

    def _draw(self, q):
        r = self.rng.random()
        acc = 0.0
        for t in sorted(q):
            acc += q[t]
            if r <= acc:
                return t
        return min(q, key=lambda x: (-q[x], x))

    def propose(self, ctx, k):
        chain, cur = [], list(ctx)
        for _ in range(k):
            q = self._q(self._predict(cur))
            t = self._draw(q)
            chain.append((t, min(1.0, q[t]), False))
            cur.append(t)
        return chain


def build_prior_table(a04ccp, corpus, order=3):
    """Frozen backoff table for the blind drafter (not exposed to target)."""
    table = defaultdict(lambda: defaultdict(int))
    for seq in corpus:
        for i in range(len(seq)):
            for L in range(1, order + 1):
                if i >= L:
                    table[("ng", L, tuple(seq[i - L:i]))][seq[i]] += 1
    return table


def build_prior_corpus(n_per_family=6, n_emit=96, tag="bank"):
    corpus = []
    for fam in FAMILIES:
        for k in range(n_per_family):
            task = SynthTask(fam, 5000 + k, n_emit=n_emit, tag=tag)
            ctx = list(task.prompt)
            ctx.extend(serial_greedy(task))
            corpus.append(ctx)
    return corpus


# --------------------------------------------------------------------------
# Exact capped verification and selectors.
# --------------------------------------------------------------------------
def chain_tree(a04ccp, sid, chain, budget):
    root = a04ccp.Node(None, 0, None)
    root.row = 0
    tree, parent = [root], root
    for tok, s, triv in chain[:budget - 1]:
        n = a04ccp.Node(tok, parent.depth + 1, parent)
        n.support = {sid: s}
        n.trivial = triv
        n.row = len(tree)
        tree.append(n)
        parent = n
    return tree


def row_ctx(ctx, node):
    path = []
    cur = node
    while cur is not None and cur.tok is not None:
        path.append(cur.tok)
        cur = cur.parent
    return ctx + path[::-1]


def _choose(dist, cached_est=None):
    return min(dist, key=lambda t: (-dist[t], t))


def verify_capped(target, ctx, tree, cal, rng=None, labels="siblings", remaining=10**9):
    """Exact greedy/sampled candidate-set verification, capped at horizon.

    Returns (emitted, accepted_nodes, rows_visited). Never emits past horizon.
    """
    node = tree[0]
    emitted, accepted, rows = [], [], []
    while remaining > 0:
        rctx = row_ctx(ctx, node)
        d = target.dist(rctx)
        pick = _choose(d) if rng is None else target.sample(rctx, rng)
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
        remaining -= 1
        node = hit
    if labels:
        cal.step()
    return emitted, accepted, rows


def select_replica(a04ccp, chains, cal, budget, depth_cap=12,
                   trivial_cap=None, tie="a04"):
    """Exact replica of a04 select plus tie instrumentation / variants."""
    root, nodes = a04ccp.build_trie(chains)
    admitted = [root]
    root.row = 0
    children = defaultdict(list)
    for path, n in nodes.items():
        if path:
            children[id(n.parent)].append(n)
    cand = []
    for n in children[id(root)]:
        cand.append((cal.est_for(n), n))
    stats = {"pop_decisions": 0, "tied_top": 0, "admitted_tied": 0}
    budget_nodes = budget - 1
    triv_used = 0
    while cand and len(admitted) - 1 < budget_nodes:
        if tie == "a04":
            cand.sort(key=lambda x: (-x[0], x[1].depth, x[1].tok))
        elif tie == "rev_tok":
            cand.sort(key=lambda x: (-x[0], x[1].depth, -x[1].tok))
        else:  # score only, stable insertion order
            cand.sort(key=lambda x: -x[0])
        top = cand[0][0]
        tied = sum(1 for r, _n in cand if r == top)
        stats["pop_decisions"] += 1
        if tied > 1:
            stats["tied_top"] += 1
        reach, n = cand.pop(0)
        if n.depth > depth_cap:
            continue
        if trivial_cap is not None and n.trivial:
            if triv_used >= int(trivial_cap * budget_nodes):
                continue
            triv_used += 1
        if tied > 1:
            stats["admitted_tied"] += 1
        n.row = len(admitted)
        admitted.append(n)
        for c in children[id(n)]:
            cand.append((reach * cal.est_for(c), c))
    return admitted, stats


def verify_capped_stats(target, ctx, tree, cal, rng=None, labels="siblings",
                        remaining=10**9):
    return verify_capped(target, ctx, tree, cal, rng, labels, remaining)


class PriorOnly:
    """Same interface as a04 run.PriorOnly but independent of imports."""

    def __init__(self, decay=0.98, **kw):
        pass

    def est(self, sid, strength):
        return strength

    def est_for(self, node):
        return max((self.est(sid, s) for sid, s in node.support.items()), default=0.0)

    def label(self, sid, strength, accepted):
        pass

    def step(self):
        pass


class Flat:
    def __init__(self, decay=0.98, **kw):
        pass

    def est(self, sid, strength):
        return 0.5

    def est_for(self, node):
        return 0.5

    def label(self, sid, strength, accepted):
        pass

    def step(self):
        pass


PRIORITY = (0, 2, 1, 3, 4, 5)  # copy, bank, lm, recycle, draft, null


def build_one_source(a04ccp, name, cfg, target, bank, prior_table):
    if name == "copy":
        return a04ccp.CopySource(cfg["copy_n"], 12)
    if name == "lm":
        return FixedLmSource(cfg["lm_order"]) if cfg["lm_fixed"] else a04ccp.LmSource(cfg["lm_order"])
    if name == "bank":
        return bank
    if name == "recycle":
        return a04ccp.RecycleSource()
    if name == "draft_oracle":
        return a04ccp.DraftSource(target, cfg["fidelity"], seed=1)
    if name == "draft_blind":
        return BlindDraftSource(cfg["fidelity"], seed=1,
                                prior_table=prior_table, order=3)
    if name == "null":
        return a04ccp.NullSource()
    raise ValueError(name)


def source_names_for(cfg):
    d = "draft_oracle" if cfg["draft_kind"] == "oracle" else "draft_blind"
    return ["copy", "lm", "bank", "recycle", d, "null"]


def sid_for(a04ccp, name):
    return {
        "copy": a04ccp.SRC_COPY, "lm": a04ccp.SRC_LM, "bank": a04ccp.SRC_BANK,
        "recycle": a04ccp.SRC_RECYCLE, "draft_oracle": a04ccp.SRC_DRAFT,
        "draft_blind": a04ccp.SRC_DRAFT, "null": a04ccp.SRC_NULL,
    }[name]


def run_task_mode(a04ccp, task, mode, cfg, bank, prior_table,
                  sampled=False, sample_seed=0, cal_cls=None,
                  tie="a04", cap=True):
    """Run one synthetic task. Returns metric dict + exact output tokens."""
    target = SynthTarget(task)
    ctx = list(task.prompt)
    rng = random.Random(sample_seed) if sampled else None
    if cal_cls is None:
        cal_cls = a04ccp.Calibrator
    cal = None if mode == "nospec" else cal_cls(decay=cfg["decay"])

    all_names = source_names_for(cfg)
    by_name = {}
    if mode == "nospec":
        pass
    elif mode.startswith("single:"):
        only = mode.split(":", 1)[1]
        by_name[only] = build_one_source(a04ccp, only, cfg, target, bank, prior_table)
    elif mode in ("ccp", "ccp_bestpool", "ccp_prior", "ccp_flat",
                  "ccp_flat_rev", "ccp_mislabel", "ccp_tie_rev",
                  "fixed", "oracle"):
        for n in all_names:
            by_name[n] = build_one_source(a04ccp, n, cfg, target, bank, prior_table)
    elif mode in ("cal_single", "cal_single_decay"):
        for n in all_names:
            if n != "null":
                by_name[n] = build_one_source(a04ccp, n, cfg, target, bank, prior_table)
    else:
        raise ValueError(mode)
    for s in by_name.values():
        s.reset()

    st = defaultdict(float)
    st["out"] = []
    st["accepted_by_kind"] = defaultdict(int)
    st["emitted_by_kind"] = defaultdict(int)
    st["tie_decisions"] = 0
    st["tie_top"] = 0
    st["tie_admitted"] = 0
    st["draft_tokens"] = 0
    st["gen_calls"] = defaultdict(int)
    st["oracle_queries"] = 0
    bandit = {n: [0.0, 0.0] for n in by_name}  # n, succ
    prio_rank = {n: i for i, n in enumerate(
        ["copy", "bank", "lm", "recycle",
         "draft_oracle" if cfg["draft_kind"] == "oracle" else "draft_blind", "null"])}

    emitted_total = 0
    while emitted_total < task.n_emit:
        remaining = task.n_emit - emitted_total
        start_i = len(ctx) - task.n_prompt
        if mode == "nospec":
            tok = target.argmax(ctx) if rng is None else target.sample(ctx, rng)
            emitted = [tok]
            accepted, rows = [], []
            tree_len = 0
            st["steps"] += 1
            st["emitted"] += 1
            ctx.extend(emitted)
            st["out"].extend(emitted)
            emitted_total += 1
            kind = task.pos_info[start_i][0]
            st["emitted_by_kind"][KIND_NAMES[kind]] += 1
            continue

        chains = []
        # Generation calls and lazy/full invocation.
        if mode.startswith("single:"):
            only = mode.split(":", 1)[1]
            ch = by_name[only].propose(ctx, cfg["k"])
            st["gen_calls"][only] += 1
            if only.startswith("draft"):
                st["draft_tokens"] += len(ch)
            chains = [(sid_for(a04ccp, only), ch)]
        elif mode == "cal_single" or mode == "cal_single_decay":
            if mode == "cal_single_decay":
                # Simple calibrated competitor: deterministic warmup,
                # decayed empirical acceptance mean, periodic exploration.
                names = list(by_name)
                step = int(st["steps"])
                if step < len(names):
                    best_n = names[step]
                elif step % 8 == 0:
                    best_n = names[(step // 8) % len(names)]
                else:
                    best_n = max(names, key=lambda n: (
                        (bandit[n][1] + 0.5) / (bandit[n][0] + 1.0),
                        -prio_rank[n]))
            else:
                # UCB over source-level empirical token acceptance.
                total_n = sum(v[0] for v in bandit.values())
                best_n, best_score = None, -1e9
                for n in by_name:
                    nn, succ = bandit[n]
                    mean = (succ + 1.0) / (nn + 2.0)
                    bonus = math.sqrt(2.0 * math.log(total_n + 2.0) / (nn + 2.0))
                    score = mean + bonus
                    if score > best_score + 1e-15 or (
                            abs(score - best_score) <= 1e-15
                            and (best_n is None or prio_rank[n] < prio_rank[best_n])):
                        best_n, best_score = n, score
            ch = by_name[best_n].propose(ctx, cfg["k"])
            st["gen_calls"][best_n] += 1
            if best_n.startswith("draft"):
                st["draft_tokens"] += len(ch)
            chains = [(sid_for(a04ccp, best_n), ch)]
            chosen_name = best_n
        else:
            for n in all_names:
                ch = by_name[n].propose(ctx, cfg["k"])
                st["gen_calls"][n] += 1
                if n.startswith("draft"):
                    st["draft_tokens"] += len(ch)
                chains.append((sid_for(a04ccp, n), ch))

        if mode.startswith("single:") or mode in ("cal_single", "cal_single_decay"):
            tree = chain_tree(a04ccp, chains[0][0], chains[0][1], cfg["budget"])
        elif mode == "fixed":
            tree = None
            chain_by_sid = {sid: ch for sid, ch in chains}
            name_by_sid = {sid_for(a04ccp, n): n for n in all_names}
            for sid in PRIORITY:
                ch = chain_by_sid.get(sid)
                if ch:
                    tree = chain_tree(a04ccp, sid, ch, cfg["budget"])
                    break
            if tree is None:
                tree = chain_tree(a04ccp, a04ccp.SRC_NULL, [], cfg["budget"])
        elif mode == "oracle":
            root, nodes = a04ccp.build_trie(chains)
            tree, parent, path, cur = [root], root, (), list(ctx)
            root.row = 0
            for _ in range(cfg["budget"] - 1):
                t = target.argmax(cur)
                st["oracle_queries"] += 1
                path = path + (t,)
                n = nodes.get(path)
                if n is None:
                    break
                n.row = len(tree)
                tree.append(n)
                parent = n
                cur.append(t)
        elif mode == "ccp_mislabel":
            perm = {0: 4, 1: 2, 2: 0, 3: 1, 4: 3, 5: 5}
            use = [(perm[sid], ch) for sid, ch in chains]
            tree = a04ccp.select(use, cal, cfg["budget"], cfg["depth_cap"],
                                 cfg["trivial_cap"])
        elif mode in ("ccp", "ccp_bestpool", "ccp_prior", "ccp_flat",
                      "ccp_flat_rev", "ccp_tie_rev"):
            use_cal = cal
            use_tie = tie
            if mode == "ccp_prior":
                use_cal = PriorOnly()
            elif mode in ("ccp_flat", "ccp_flat_rev"):
                use_cal = Flat()
            if mode == "ccp_tie_rev" or mode == "ccp_flat_rev":
                use_tie = "rev_tok"
            tree, tstat = select_replica(a04ccp, chains, use_cal, cfg["budget"],
                                         cfg["depth_cap"], cfg["trivial_cap"],
                                         tie=use_tie)
            st["tie_decisions"] += tstat["pop_decisions"]
            st["tie_top"] += tstat["tied_top"]
            st["tie_admitted"] += tstat["admitted_tied"]
        else:
            raise ValueError(mode)

        labels = cfg["labels"]
        if mode in ("cal_single", "cal_single_decay"):
            labels = "chain"
        em, acc, rows = verify_capped(target, ctx, tree, cal, rng, labels,
                                      remaining=remaining)
        # Feed recycle byproducts only if recycle source exists.
        if "recycle" in by_name:
            by_name["recycle"].observe_rows(rows)
        if mode in ("cal_single", "cal_single_decay"):
            tested = len(acc) + (1 if len(em) > len(acc) else 0)
            if mode == "cal_single_decay":
                for n in bandit:
                    bandit[n][0] *= 0.98
                    bandit[n][1] *= 0.98
            bandit[chosen_name][0] += tested
            bandit[chosen_name][1] += len(acc)

        st["steps"] += 1
        st["emitted"] += len(em)
        st["accepted"] += len(acc)
        st["rows_alloc"] += len(tree) if tree else 1
        st["rows_visited"] += len(rows)
        st["tree_nodes_sum"] += len(tree) if tree else 0
        for node in acc:
            st["nontriv"] += 0 if node.trivial else 1
            st["copy_covered"] += 1 if node.copy_any else 0
            # accounting by source using calibrated estimate (a04-like)
            if cal is not None and node.support:
                best_sid = max(node.support, key=lambda s: (cal.est(s, node.support[s]), -s))
            else:
                best_sid = next(iter(node.support), -1)
            sname = a04ccp.SRC_NAMES[best_sid] if 0 <= best_sid < 6 else str(best_sid)
            st["by_" + sname] += 1
        for idx, tok in enumerate(em):
            pos = start_i + idx
            kind = task.pos_info[min(pos, task.n_emit - 1)][0]
            st["emitted_by_kind"][KIND_NAMES[kind]] += 1
            if idx < len(acc):
                st["accepted_by_kind"][KIND_NAMES[kind]] += 1
        ctx.extend(em)
        st["out"].extend(em)
        emitted_total += len(em)
        if emitted_total > task.n_emit:
            st["overshoot"] += emitted_total - task.n_emit

    st["out"] = st["out"][:task.n_emit]
    return dict(st)


# --------------------------------------------------------------------------
# Metrics / aggregation / costs.
# --------------------------------------------------------------------------
def agg_tasks(task_metrics, task_families):
    agg = defaultdict(float)
    per_fam = defaultdict(lambda: defaultdict(float))
    for st, fam in zip(task_metrics, task_families):
        for k, v in st.items():
            if isinstance(v, (int, float)) and k not in ("out",):
                agg[k] += v
                per_fam[fam][k] += v
            elif k == "accepted_by_kind" or k == "emitted_by_kind":
                for kk, vv in v.items():
                    agg[k + ":" + kk] += vv
                    per_fam[fam][k + ":" + kk] += vv
    steps = max(1.0, agg["steps"])
    rows = max(1.0, agg["rows_alloc"])
    out = {
        "steps": agg["steps"], "emitted": agg["emitted"],
        "tau": agg["emitted"] / steps,
        "accepted": agg["accepted"],
        "acc_per_step": agg["accepted"] / steps,
        "rows_per_step_alloc": agg["rows_alloc"] / steps,
        "rows_per_step_visited": agg["rows_visited"] / steps,
        "acc_per_row_alloc": agg["accepted"] / rows,
        "acc_per_row_visited": agg["accepted"] / max(1.0, agg["rows_visited"]),
        "draft_tokens_per_step": agg["draft_tokens"] / steps,
        "steps_total": steps,
        "draft_tokens_total": agg["draft_tokens"],
        "rows_alloc_total": agg["rows_alloc"],
        "rows_visited_total": agg["rows_visited"],
        "oracle_queries_total": agg["oracle_queries"],
        "tie_decisions": agg["tie_decisions"],
        "tie_top": agg["tie_top"],
        "tie_admitted": agg["tie_admitted"],
        "by_source": {s: agg.get("by_" + s, 0.0) / steps
                      for s in ("copy", "lm", "bank", "recycle", "draft", "null")},
        "accepted_by_kind": {k: agg.get("accepted_by_kind:" + k, 0.0)
                             for k in KIND_NAMES},
        "emitted_by_kind": {k: agg.get("emitted_by_kind:" + k, 0.0)
                            for k in KIND_NAMES},
        "gen_calls_per_step": {},
    }
    for name in ("copy", "lm", "bank", "recycle", "draft_oracle",
                 "draft_blind", "null"):
        if "gen_calls:" + name in agg:
            out["gen_calls_per_step"][name] = agg["gen_calls:" + name] / steps
    out["per_family"] = {}
    for fam, d in per_fam.items():
        fs = max(1.0, d["steps"])
        out["per_family"][fam] = {
            "tau": d["emitted"] / fs,
            "steps": d["steps"],
            "emitted": d["emitted"],
            "accepted": d["accepted"],
            "rows_per_step_alloc": d["rows_alloc"] / fs,
            "rows_per_step_visited": d["rows_visited"] / fs,
            "draft_tokens_per_step": d["draft_tokens"] / fs,
            "draft_tokens_total": d["draft_tokens"],
            "rows_alloc_total": d["rows_alloc"],
            "rows_visited_total": d["rows_visited"],
            "accepted_by_kind": {k: d.get("accepted_by_kind:" + k, 0.0)
                                 for k in KIND_NAMES},
            "emitted_by_kind": {k: d.get("emitted_by_kind:" + k, 0.0)
                                for k in KIND_NAMES},
        }
    return out


def mix_aggregate(per_family, mixture):
    """Weight per-family aggregates by a family mixture (independent tasks)."""
    fams = [f for f in mixture if f in per_family and mixture[f] > 0]
    if not fams:
        return {}
    # Normalize within each family then mix per-family rates/ratios.
    tau = sum(mixture[f] * per_family[f]["tau"] for f in fams)
    rows = sum(mixture[f] * per_family[f]["rows_per_step_alloc"] for f in fams)
    rows_v = sum(mixture[f] * per_family[f]["rows_per_step_visited"] for f in fams)
    draft = sum(mixture[f] * per_family[f]["draft_tokens_per_step"] for f in fams)
    return {"tau": tau, "rows_per_step_alloc": rows,
            "rows_per_step_visited": rows_v,
            "draft_tokens_per_step": draft}


def throughput(cost_metrics, beta, alpha, cpu_frac=0.0, rows_mode="alloc",
               oracle_charge_budget=False, budget=8):
    """Normalized token throughput relative to serial decode (nospec=1)."""
    tau = cost_metrics["tau"]
    if tau <= 0:
        return 0.0
    R = cost_metrics["rows_per_step_alloc"] if rows_mode == "alloc" else cost_metrics["rows_per_step_visited"]
    if oracle_charge_budget and cost_metrics.get("is_oracle"):
        R = max(R, budget)
    N = cost_metrics["draft_tokens_per_step"]
    cost = 1.0 + beta * max(0.0, R - 1.0) + alpha * N + cpu_frac
    return tau / cost


def break_even_beta(tau, rows, draft_tokens, alpha=0.0, cpu_frac=0.0):
    """Largest beta keeping spec throughput >= serial (tau/cost >= 1)."""
    extra_rows = rows - 1.0
    if extra_rows <= 1e-12:
        return float("inf")
    return (tau - 1.0 - alpha * draft_tokens - cpu_frac) / extra_rows


def mixed_metrics(ag, split_key):
    """Family-mixture weighted metrics for a split."""
    mixw = MIX_SHIFT if split_key.startswith("shift") else MIX_SAME
    per = ag.get("per_family", {})
    if per and all(f in per for f in mixw):
        tau = sum(mixw[f] * per[f]["tau"] for f in mixw)
        rows = sum(mixw[f] * per[f]["rows_per_step_alloc"] for f in mixw)
        rows_v = sum(mixw[f] * per[f]["rows_per_step_visited"] for f in mixw)
        draft = sum(mixw[f] * per[f]["draft_tokens_per_step"] for f in mixw)
    else:
        tau = ag["tau"]
        rows = ag["rows_per_step_alloc"]
        rows_v = ag["rows_per_step_visited"]
        draft = ag["draft_tokens_per_step"]
    return {"tau": tau, "rows_per_step_alloc": rows,
            "rows_per_step_visited": rows_v,
            "draft_tokens_per_step": draft,
            "is_oracle": ag.get("is_oracle", False)}


# --------------------------------------------------------------------------
# Exactness / causality / a04 artifact tests.
# --------------------------------------------------------------------------
def exact_path_dist(target, ctx, tree, node, remaining, prefix=()):
    if remaining <= 0:
        return {prefix: 1.0}
    rctx = row_ctx(ctx, node)
    d = target.dist(rctx)
    kids = [c for c in tree if c.parent is node]
    out = defaultdict(float)
    for tok, pr in d.items():
        if pr <= 0:
            continue
        hit = next((c for c in kids if c.tok == tok), None)
        if hit is None:
            out[prefix + (tok,)] += pr
        else:
            for seq, p2 in exact_path_dist(target, ctx, tree, hit,
                                           remaining - 1, prefix + (tok,)).items():
                out[seq] += pr * p2
    return out


def test_prefix_causality(a04ccp, cfg, bank, prior_table):
    """Changing future horizon/schedule must not change earlier p or proposals."""
    checks = 0
    bad = []
    for fam in FAMILIES:
        short = SynthTask(fam, 31, n_emit=40, tag="causal")
        long_ = SynthTask(fam, 31, n_emit=80, tag="causal")
        # same prefix config through 40 positions
        t_s, t_l = SynthTarget(short), SynthTarget(long_)
        ref = serial_greedy(short)
        ctx = list(short.prompt)
        for step in range(40):
            d1, d2 = t_s.dist(ctx), t_l.dist(ctx)
            checks += 1
            if d1 != d2:
                bad.append((fam, step, "dist"))
                break
            # Proposal chains probe up to k-1 positions ahead; compare only
            # while the whole probe lies inside the shared 40-token prefix.
            if step + cfg["k"] <= 40:
                for nm in ("copy", "lm", "bank", "recycle", "draft_blind", "draft_oracle"):
                    s1 = build_one_source(a04ccp, nm, cfg, t_s, bank, prior_table)
                    s2 = build_one_source(a04ccp, nm, cfg, t_l, bank, prior_table)
                    # stateful sources need same observation state before propose
                    if nm in ("copy", "lm"):
                        s1.reset(); s2.reset()
                        s1.propose(ctx, cfg["k"])
                        s2.propose(ctx, cfg["k"])
                    else:
                        s1.reset(); s2.reset()
                    p1, p2 = s1.propose(ctx, cfg["k"]), s2.propose(ctx, cfg["k"])
                    checks += 1
                    if p1 != p2:
                        bad.append((fam, step, nm))
                        break
            tok = ref[step]
            ctx.append(tok)
    # Mutate future schedule entries explicitly and re-check earlier d.
    t = SynthTask("unfamiliar_coding", 44, n_emit=60, tag="causal_mut")
    tgt = SynthTarget(t)
    ctx = list(t.prompt)
    reft = serial_greedy(t)
    for step in range(30):
        before = tgt.dist(ctx)
        saved = list(t.pos_info[30:])
        for p in range(30, 60):
            k, st, prm = t.pos_info[p]
            t.pos_info[p] = (PROSE if k != PROSE else NOVEL, st, {"topic": 1})
        after = tgt.dist(ctx)
        t.pos_info[30:] = saved
        checks += 1
        if before != after:
            bad.append(("mut", step))
        ctx.append(reft[step])
    return {"checks": checks, "mismatches": len(bad), "examples": bad[:3]}


def test_sampled_exactness(a04ccp, cfg, bank, prior_table, N=20000, seed=17):
    task = SynthTask("tool_planning", 67, n_emit=40, tag="sampled")
    target = SynthTarget(task)
    ctx = list(task.prompt)
    # build a nontrivial tree from all sources at first context
    chains = []
    for nm in source_names_for(cfg):
        s = build_one_source(a04ccp, nm, cfg, target, bank, prior_table)
        s.reset()
        chains.append((sid_for(a04ccp, nm), s.propose(ctx, cfg["k"])))
    tree = a04ccp.select(chains, a04ccp.Calibrator(decay=cfg["decay"]),
                         cfg["budget"], cfg["depth_cap"], cfg["trivial_cap"])
    remaining = 3
    exact = exact_path_dist(target, ctx, tree, tree[0], remaining)
    rng = random.Random(seed)
    emp = defaultdict(int)
    for _ in range(N):
        em, _a, _r = verify_capped(target, ctx, tree, Flat(), rng,
                                   labels=None, remaining=remaining)
        emp[tuple(em)] += 1
    tv = 0.5 * sum(abs(exact.get(s, 0.0) - emp.get(s, 0) / N)
                   for s in set(exact) | set(emp))
    return {"N": N, "distinct_exact": len(exact), "distinct_emp": len(emp),
            "tv": tv, "paths_sample": list(exact)[:3]}


def run_a04_as_is(a04run, A04Cfg, a04ccp, task, mode, cfg, bank):
    """Faithful copy of read-only a04 run.run_task loop (uncapped horizon).

    Only Target construction is ours (SynthTarget) because run_task hardcodes
    a04's Target(task). Source/selector/verify code is a04's unchanged.
    """
    c = A04Cfg(budget=cfg["budget"], k=cfg["k"], match=cfg["copy_n"],
               fidelity=cfg["fidelity"], depth_cap=cfg["depth_cap"],
               trivial_cap=cfg["trivial_cap"], labels=cfg["labels"],
               decay=cfg["decay"])
    target = SynthTarget(task)
    srcs = a04run.build_sources(c, target, bank)
    by_sid = {s.sid: s for s in srcs}
    for s in srcs:
        s.reset()
    cal = a04run.CALS.get(mode, a04ccp.Calibrator)(decay=c.decay)
    ctx = list(task.prompt)
    st = defaultdict(int)
    st["out"] = []
    while len(ctx) - len(task.prompt) < task.total:
        if mode == "nospec":
            tok = target.argmax(ctx)
            ctx.append(tok)
            st["out"].append(tok)
            st["steps"] += 1
            st["emitted"] += 1
            continue
        chains = [(s.sid, s.propose(ctx, c.k)) for s in srcs]
        if mode.startswith("single"):
            sid = a04ccp.SRC_NAMES.index(mode.split(":")[1])
            tree = a04run.chain_tree(sid, by_sid[sid].propose(ctx, c.k), c.budget)
        elif mode == "fixed":
            tree = [a04ccp.Node(None, 0, None)]
            tree[0].row = 0
            for sid in a04run.PRIORITY:
                ch = dict(chains)[sid]
                if ch:
                    tree = a04run.chain_tree(sid, ch, c.budget)
                    break
        elif mode == "oracle":
            tree = a04run.oracle_tree(target, ctx, chains, c.budget)
        else:
            use = [(a04run.PERM[sid] if mode == "ccp_mislabel" else sid, ch)
                   for sid, ch in chains]
            tree = a04ccp.select(use, cal, c.budget, c.depth_cap, c.trivial_cap)
        emitted, accepted, rows = a04ccp.verify(target, ctx, tree, cal, None, c.labels)
        by_sid[a04ccp.SRC_RECYCLE].observe_rows(rows)
        ctx.extend(emitted)
        st["steps"] += 1
        st["emitted"] += len(emitted)
        st["accepted"] += len(accepted)
        st["rows"] += len(tree)
        st["out"].extend(emitted)
        for n in accepted:
            if n.trivial:
                st["triv"] += 1
            else:
                st["nontriv"] += 1
            if n.copy_any:
                st["copy_covered"] += 1
            best = max(n.support, key=lambda s: (cal.est(s, n.support[s]), -s))
            st["by_" + a04ccp.SRC_NAMES[best]] += 1
    out = dict(st)
    out["rows_alloc"] = st.get("rows", 0)
    out["rows_visited"] = 0
    out["draft_tokens"] = 0
    out["tree_nodes_sum"] = st.get("rows", 0)
    return out


def test_select_replica_equiv(a04ccp, cfg, bank, prior_table, tasks):
    """Prove select_replica (instrumented) matches a04.select exactly."""
    bad = 0
    checked = 0
    for task in tasks[:3]:
        target = SynthTarget(task)
        ctx = list(task.prompt)
        ref = serial_greedy(task)
        for step in range(0, 12, 3):
            chains = []
            for nm in source_names_for(cfg):
                s = build_one_source(a04ccp, nm, cfg, target, bank, prior_table)
                s.reset()
                chains.append((sid_for(a04ccp, nm), s.propose(ctx + ref[:step], cfg["k"])))
            for _name, cal in (("ccp", a04ccp.Calibrator(decay=cfg["decay"])),
                               ("prior", PriorOnly()),
                               ("flat", Flat())):
                t1 = a04ccp.select(chains, cal, cfg["budget"], cfg["depth_cap"],
                                   cfg["trivial_cap"])
                t2, _st = select_replica(a04ccp, chains, cal, cfg["budget"],
                                         cfg["depth_cap"], cfg["trivial_cap"])
                p1 = [_tok_path(n) for n in t1]
                p2 = [_tok_path(n) for n in t2]
                checked += 1
                if p1 != p2:
                    bad += 1
    return {"checked": checked, "mismatches": bad}


def _tok_path(node):
    path = []
    cur = node
    while cur is not None and cur.tok is not None:
        path.append(cur.tok)
        cur = cur.parent
    return tuple(path[::-1])


def test_generator_self_loops(tasks):
    """Compare our generator's greedy self-loop rate to a04's constant-argmax."""
    out = defaultdict(lambda: [0, 0])
    for t in tasks:
        ref = serial_greedy(t)
        loops = sum(1 for i in range(1, len(ref)) if ref[i] == ref[i - 1])
        out[t.family][0] += loops
        out[t.family][1] += len(ref) - 1
    return {f: {"self_loop_frac": v[0] / max(1, v[1])} for f, v in out.items()}


def test_a04_mislabel_noop(a04ccp, a04run, cfg, bank, prior_table, tasks):
    """Show a04 PERM relabeling is a global bijection -> exact no-op."""
    diffs = []
    for task in tasks[:4]:
        a = run_task_mode(a04ccp, task, "ccp", cfg, bank, prior_table)["out"]
        b = run_task_mode(a04ccp, task, "ccp_mislabel", cfg, bank, prior_table)["out"]
        diffs.append(a == b)
    # Also check run.py PERM is a bijection.
    perm = a04run.PERM
    bij = sorted(perm.keys()) == sorted(perm.values())
    return {"all_outputs_identical": all(diffs), "perm_is_bijection": bij,
            "n_tasks": len(diffs)}


def test_a04_static_correlations(a04ccp, tasks):
    """Quantify constant-argmax runs in a04's own generator (if available)."""
    out = {}
    try:
        for fam in a04ccp.FAMILIES:
            task = a04ccp.Task(fam, 101, n_emit=96)
            tgt = a04ccp.Target(task)
            ctx = list(task.prompt)
            toks = []
            for _ in range(96):
                tok = tgt.argmax(ctx)
                toks.append(tok)
                ctx.append(tok)
            self_loops = sum(1 for i in range(1, len(toks)) if toks[i] == toks[i - 1])
            out[fam] = {"self_loop_frac": self_loops / (len(toks) - 1)}
    except Exception as e:  # pragma: no cover
        out["error"] = repr(e)
    return out


def measure_cpu_us(a04ccp, cfg, bank, prior_table, n_tasks=4, reps=3):
    """Per-step CPU generation/selection microseconds on assigned core."""
    tasks = []
    for fam in FAMILIES:
        for k in range(1):
            tasks.append(SynthTask(fam, 800 + k, n_emit=96, tag="perf"))
    samples = defaultdict(list)
    for _ in range(reps):
        per = defaultdict(list)
        for task in tasks:
            target = SynthTarget(task)
            srcs = {n: build_one_source(a04ccp, n, cfg, target, bank, prior_table)
                    for n in source_names_for(cfg)}
            for s in srcs.values():
                s.reset()
            ctx = list(task.prompt)
            steps = 0
            while len(ctx) - task.n_prompt < task.n_emit and steps < 300:
                t0 = time.perf_counter_ns()
                chains = []
                for n in source_names_for(cfg):
                    ch = srcs[n].propose(ctx, cfg["k"])
                    chains.append((sid_for(a04ccp, n), ch))
                t1 = time.perf_counter_ns()
                cal = a04ccp.Calibrator(decay=cfg["decay"])
                tree = a04ccp.select(chains, cal, cfg["budget"],
                                     cfg["depth_cap"], cfg["trivial_cap"])
                t2 = time.perf_counter_ns()
                per["all_sources"].append((t1 - t0) / 1000.0)
                per["select"].append((t2 - t1) / 1000.0)
                # advance one step via verified tree
                em, _a, _r = verify_capped(target, ctx, tree, cal, None,
                                           labels=None,
                                           remaining=task.n_emit - (len(ctx) - task.n_prompt))
                ctx.extend(em)
                steps += 1
        for k, v in per.items():
            samples[k].append(statistics.median(v))
    out = {}
    for k, v in samples.items():
        v = sorted(v)
        out[k] = {"reps": len(v), "median_us": round(statistics.median(v), 2),
                  "min_rep_median_us": round(v[0], 2),
                  "max_rep_median_us": round(v[-1], 2)}
    return out


def make_bank(a04ccp, order, corpus):
    b = a04ccp.BankSource(order)
    b.build(corpus)
    return b


# --------------------------------------------------------------------------
# Main experiment.
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--a04", default=os.environ.get(
        "A04_DIR", "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/a04"))
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--emit", type=int, default=96)
    ap.add_argument("--json-out", default="results.json")
    ap.add_argument("--skip-perf", action="store_true")
    args = ap.parse_args()

    a04ccp, a04run = load_a04(args.a04)
    A04Cfg = a04run.Cfg

    base_cfg = {
        "budget": 8, "k": 8, "copy_n": 6, "lm_order": 3, "lm_fixed": False,
        "fidelity": 0.7, "depth_cap": 12, "trivial_cap": None,
        "labels": "siblings", "decay": 0.98, "draft_kind": "oracle",
    }
    prior_corpus = build_prior_corpus(n_per_family=6, n_emit=args.emit, tag="bank")
    prior_table = build_prior_table(a04ccp, prior_corpus, order=3)
    bank_default = make_bank(a04ccp, 3, prior_corpus)

    # Task sets.
    dev_tasks = []
    for fam in FAMILIES:
        for i in range(args.seeds):
            dev_tasks.append(SynthTask(fam, 100 + i, n_emit=args.emit, tag="dev"))
    held_tasks = []
    for fam in FAMILIES:
        for i in range(args.seeds):
            held_tasks.append(SynthTask(fam, 200 + i, n_emit=args.emit, tag="held"))
    shift_tasks = []
    for fam in FAMILIES:
        for i in range(args.seeds):
            shift_tasks.append(SynthTask(fam, 300 + i, n_emit=args.emit,
                                         regime_shift=SHIFT_REGIME, tag="shift"))

    serial_refs = {}
    for t in dev_tasks + held_tasks + shift_tasks:
        serial_refs[(t.family, t.seed, t.tag)] = serial_greedy(t)

    results = {}

    # 1. Causality, sampled exactness, a04 static finds.
    results["causality"] = test_prefix_causality(a04ccp, base_cfg, bank_default, prior_table)
    results["sampled_exactness"] = test_sampled_exactness(a04ccp, base_cfg, bank_default, prior_table)
    results["a04_mislabel"] = test_a04_mislabel_noop(
        a04ccp, a04run, base_cfg, bank_default, prior_table, dev_tasks)
    results["a04_constant_argmax"] = test_a04_static_correlations(a04ccp, dev_tasks)
    results["generator_self_loops"] = test_generator_self_loops(dev_tasks)
    results["select_replica_equiv"] = test_select_replica_equiv(
        a04ccp, base_cfg, bank_default, prior_table, dev_tasks)

    # 2. Tune single-source parameters on dev (fallback/tuning grid).
    # We tune copy_n and draft fidelity; LM order/fixed; bank order default.
    tune_rows = []
    best_single = {}
    for name in ("copy", "lm", "bank", "recycle", "draft_oracle", "draft_blind"):
        grids = []
        if name == "copy":
            grids = [{"copy_n": n} for n in (3, 4, 5, 6)]
        elif name == "lm":
            grids = [{"lm_order": o, "lm_fixed": f} for o in (2, 3) for f in (False, True)]
        elif name == "draft_oracle" or name == "draft_blind":
            grids = [{"fidelity": a} for a in (0.3, 0.5, 0.7, 0.9)]
        else:
            grids = [{}]
        rows = []
        for g in grids:
            cfg = dict(base_cfg)
            cfg.update(g)
            if name == "lm":
                cfg["lm_fixed"] = g.get("lm_fixed", False)
            if name == "copy":
                cfg["copy_n"] = g["copy_n"]
            # build bank of matching order if needed
            bank = bank_default
            if name == "bank":
                bank = make_bank(a04ccp, 3, prior_corpus)
            metrics = []
            fams = []
            outs = []
            refs = []
            for t in dev_tasks:
                st = run_task_mode(a04ccp, t, f"single:{name}", cfg, bank, prior_table)
                metrics.append(st)
                fams.append(t.family)
                outs.append(st["out"])
                refs.append(serial_refs[(t.family, t.seed, t.tag)])
            exact_bad = sum(1 for o, r in zip(outs, refs) if o != r)
            ag = agg_tasks(metrics, fams)
            ag["exact_bad"] = exact_bad
            rows.append({"cfg": g, "agg": ag})
            tune_rows.append({"source": name, "cfg": g, "tau": ag["tau"],
                              "rows": ag["rows_per_step_alloc"],
                              "draft_tokens": ag["draft_tokens_per_step"],
                              "exact_bad": exact_bad})
        # choose best dev tau (tie: fewer draft tokens then config string)
        rows.sort(key=lambda r: (-r["agg"]["tau"],
                                 r["agg"]["draft_tokens_per_step"],
                                 str(r["cfg"])))
        best = rows[0]
        best_cfg = dict(base_cfg)
        best_cfg.update(best["cfg"])
        if name == "lm" and "lm_fixed" not in best["cfg"]:
            pass
        best_single[name] = {"cfg": best["cfg"], "dev_tau": best["agg"]["tau"],
                             "dev_rows": best["agg"]["rows_per_step_alloc"],
                             "dev_draft_tokens": best["agg"]["draft_tokens_per_step"]}
    results["tuning"] = {"rows": tune_rows, "best_single": best_single}

    # 2b. Tune all-source methods' drafter fidelity on dev separately for the
    # oracle-access and blind drafter pools (fair tuned comparator).
    best_all_fidelity = {}
    tune_all_rows = []
    for dk in ("oracle", "blind"):
        per_mode = {}
        for mode in ("ccp", "ccp_prior", "ccp_flat", "fixed", "cal_single",
                     "cal_single_decay", "oracle"):
            best = None
            for a in (0.3, 0.5, 0.7, 0.9):
                cfg = dict(base_cfg)
                cfg["draft_kind"] = dk
                cfg["fidelity"] = a
                ms, fams = [], []
                for t in dev_tasks:
                    st = run_task_mode(a04ccp, t, mode, cfg, bank_default, prior_table)
                    ms.append(st)
                    fams.append(t.family)
                ag = agg_tasks(ms, fams)
                key = (-ag["tau"], ag["draft_tokens_per_step"], a)
                tune_all_rows.append({"draft_kind": dk, "mode": mode,
                                      "fidelity": a, "tau": ag["tau"],
                                      "rows": ag["rows_per_step_alloc"]})
                if best is None or key < best[0]:
                    best = (key, a)
            per_mode[mode] = best[1]
        best_all_fidelity[dk] = per_mode
    results["tuning"]["best_all_fidelity"] = best_all_fidelity
    results["tuning"]["all_rows"] = tune_all_rows

    # 3. Evaluate methods on dev/held/shift with a04 oracle vs blind drafter.
    # Each single mode gets its own dev-tuned cfg; all-source modes get their
    # own dev-tuned drafter fidelity.
    def eval_with_tuned_singles(tasks, draft_kind="oracle", tag=""):
        res = {}
        # ccp family with each mode's dev-tuned drafter fidelity.
        for mode in ("nospec", "fixed", "ccp_flat", "ccp_flat_rev", "ccp_prior",
                     "ccp", "ccp_tie_rev", "oracle", "cal_single",
                     "cal_single_decay", "ccp_bestpool"):
            cfg = dict(base_cfg)
            cfg["draft_kind"] = draft_kind
            fid_mode = mode
            if mode in ("ccp_tie_rev", "ccp_bestpool"):
                fid_mode = "ccp"
            elif mode == "ccp_flat_rev":
                fid_mode = "ccp_flat"
            cfg["fidelity"] = best_all_fidelity[draft_kind].get(fid_mode, 0.7)
            if mode == "ccp_bestpool":
                cfg["copy_n"] = best_single["copy"]["cfg"].get("copy_n", cfg["copy_n"])
                cfg["lm_order"] = best_single["lm"]["cfg"].get("lm_order", cfg["lm_order"])
                cfg["lm_fixed"] = best_single["lm"]["cfg"].get("lm_fixed", cfg["lm_fixed"])
            ms, fams, exact_bad, overshoot = [], [], 0, 0
            for t in tasks:
                st = run_task_mode(a04ccp, t, mode, cfg, bank_default, prior_table)
                ref = serial_refs[(t.family, t.seed, t.tag)]
                exact_bad += (st["out"] != ref)
                overshoot += st.get("overshoot", 0)
                ms.append(st)
                fams.append(t.family)
            ag = agg_tasks(ms, fams)
            ag["exact_bad"] = exact_bad
            ag["overshoot"] = overshoot
            ag["is_oracle"] = (mode == "oracle")
            ag["cfg_used"] = {"draft_kind": draft_kind,
                              "fidelity": cfg["fidelity"],
                              "budget": cfg["budget"], "k": cfg["k"],
                              "copy_n": cfg["copy_n"],
                              "lm_fixed": cfg["lm_fixed"]}
            res[mode] = ag
        # singles with their own tuned cfg (independent of draft_kind for non-draft)
        for nm in ("copy", "lm", "bank", "recycle",
                   "draft_oracle", "draft_blind"):
            c = dict(base_cfg)
            c.update(best_single[nm]["cfg"])
            b = bank_default
            if nm == "bank":
                b = bank_default
            ms, fams, exact_bad = [], [], 0
            for t in tasks:
                st = run_task_mode(a04ccp, t, f"single:{nm}", c, b, prior_table)
                ref = serial_refs[(t.family, t.seed, t.tag)]
                exact_bad += (st["out"] != ref)
                ms.append(st)
                fams.append(t.family)
            ag = agg_tasks(ms, fams)
            ag["exact_bad"] = exact_bad
            ag["tuned_cfg"] = best_single[nm]["cfg"]
            res["single:" + nm] = ag
        return res

    results["dev_oracle_draft"] = eval_with_tuned_singles(dev_tasks, "oracle", "dev")
    results["held_oracle_draft"] = eval_with_tuned_singles(held_tasks, "oracle", "held")
    results["shift_oracle_draft"] = eval_with_tuned_singles(shift_tasks, "oracle", "shift")
    results["dev_blind_draft"] = eval_with_tuned_singles(dev_tasks, "blind", "dev")
    results["held_blind_draft"] = eval_with_tuned_singles(held_tasks, "blind", "held")
    results["shift_blind_draft"] = eval_with_tuned_singles(shift_tasks, "blind", "shift")

    # 4. a04 as-is run_task on our tasks (uncapped horizon, rows=len(tree)).
    as_is = {}
    try:
        cfg_a04 = base_cfg
        bank_a04 = bank_default
        for split_name, tasks in (("dev", dev_tasks[:10]), ("held", held_tasks[:10])):
            split_res = {}
            for mode in ("nospec", "single:copy", "single:lm", "single:bank",
                         "single:recycle", "single:draft", "fixed", "ccp_flat",
                         "ccp_prior", "ccp", "ccp_mislabel", "oracle"):
                ms, fams, over_tasks, extra, prefix_bad = [], [], 0, 0, 0
                for t in tasks:
                    st = run_a04_as_is(a04run, A04Cfg, a04ccp, t, mode, cfg_a04, bank_a04)
                    ref = serial_refs[(t.family, t.seed, t.tag)]
                    if st["emitted"] > t.n_emit:
                        over_tasks += 1
                        extra += st["emitted"] - t.n_emit
                    if st.get("out", [])[:t.n_emit] != ref:
                        prefix_bad += 1
                    ms.append(st)
                    fams.append(t.family)
                ag = agg_tasks([{k: v for k, v in st.items() if k != "out"}
                                for st in ms], fams)
                ag["overshoot_tasks"] = over_tasks
                ag["overshoot_tokens"] = extra
                ag["exact_prefix_bad"] = prefix_bad
                split_res[mode] = ag
            as_is[split_name] = split_res
    except Exception as e:  # keep evidence if a04 interface differs
        as_is["error"] = repr(e)
    results["a04_as_is"] = as_is

    # 5. Exactness of a04 style overrun check: compare prefix outputs
    # (handled by our capped harness above; report exact_bad per mode).

    # 6. Cost evaluation under shifts and parameter sweeps.
    # Cost model: cost step = 1 + beta*(R-1) + alpha*draft_tokens + cpu_frac.
    # Note draft_tokens is per step for all generated draft proposals.
    cost_table = {}
    betas = [0.1, 0.25, 0.4, 0.7]
    alphas = [0.0, 0.02, 0.05, 0.10]
    # For each split/draft kind, evaluate key methods at (beta,alpha).
    for split_key, res_key in (
        ("dev_oracle", "dev_oracle_draft"),
        ("held_oracle", "held_oracle_draft"),
        ("shift_oracle", "shift_oracle_draft"),
        ("dev_blind", "dev_blind_draft"),
        ("held_blind", "held_blind_draft"),
        ("shift_blind", "shift_blind_draft"),
    ):
        res_split = results[res_key]
        rows = {}
        for m, ag in res_split.items():
            if not isinstance(ag, dict) or "tau" not in ag:
                continue
            # scenario mixture weights: same for dev/held, MIX_SHIFT for shift
            mixw = MIX_SHIFT if split_key.startswith("shift") else MIX_SAME
            fam_mix = mix_aggregate(ag["per_family"], mixw) if ag.get("per_family") else ag
            tau = fam_mix.get("tau", ag["tau"])
            rows_m = fam_mix.get("rows_per_step_alloc", ag["rows_per_step_alloc"])
            rows_v = fam_mix.get("rows_per_step_visited", ag["rows_per_step_visited"])
            dt = fam_mix.get("draft_tokens_per_step", ag["draft_tokens_per_step"])
            bev = {}
            for a in alphas:
                bev[str(a)] = round(break_even_beta(tau, rows_m, dt, a, 0.0), 4)
            bev_eq_budget = {}
            if m == "oracle":
                for a in alphas:
                    bev_eq_budget[str(a)] = round(
                        break_even_beta(tau, float(base_cfg["budget"]), dt, a, 0.0), 4)
            grid = {}
            for b_ in betas:
                for a in alphas:
                    grid[f"b{b_}_a{a}"] = round(
                        throughput(
                            {"tau": tau, "rows_per_step_alloc": rows_m,
                             "rows_per_step_visited": rows_v,
                             "draft_tokens_per_step": dt, "is_oracle": ag.get("is_oracle", False)},
                            b_, a, 0.0, "alloc",
                            oracle_charge_budget=(m == "oracle"),
                            budget=base_cfg["budget"]), 4)
            rows[m] = {"tau_mix": round(tau, 4),
                       "rows_alloc_mix": round(rows_m, 4),
                       "rows_visited_mix": round(rows_v, 4),
                       "draft_tokens_per_step": round(dt, 4),
                       "exact_bad": ag.get("exact_bad", 0),
                       "break_even_beta": bev,
                       "break_even_beta_equal_budget": bev_eq_budget,
                       "throughput_grid": grid,
                       "per_family_tau": {f: round(v["tau"], 4)
                                          for f, v in ag["per_family"].items()}}
        cost_table[split_key] = rows
    results["cost"] = cost_table

    # 6b. Cost-aware comparison vs best tuned single source and simple
    # calibrated competitor under dev selection and held/shift shifts.
    scenarios = [
        ("low_beta_a0", 0.10, 0.00, 0.0),
        ("mid", 0.25, 0.02, 0.0),
        ("mid_cpu005", 0.25, 0.02, 0.005),
        ("high_beta_a0", 0.70, 0.00, 0.0),
        ("high_alpha", 0.25, 0.10, 0.0),
        ("combined", 0.40, 0.05, 0.0),
    ]
    cost_cmp = {}
    for dk in ("oracle", "blind"):
        dev_res = results[f"dev_{dk}_draft"]
        dev_met = {m: mixed_metrics(ag, "dev") for m, ag in dev_res.items()
                   if isinstance(ag, dict) and "per_family" in ag}
        single_modes = [m for m in dev_met if m.startswith("single:")]
        if dk == "blind":
            single_modes = [m for m in single_modes if m != "single:draft_oracle"]
        else:
            single_modes = [m for m in single_modes if m != "single:draft_blind"]
        for scen_name, beta, alpha, cfrac in scenarios:
            best_single_name = max(
                single_modes,
                key=lambda m: throughput(dev_met[m], beta, alpha, cfrac,
                                         "alloc", False, 8))
            for split in ("dev", "held", "shift"):
                res = results[f"{split}_{dk}_draft"]
                vals = {}
                for m in ("nospec", "fixed", "ccp_flat", "ccp_prior", "ccp",
                          "ccp_bestpool", "cal_single", "cal_single_decay",
                          "oracle", "single:copy", "single:lm", "single:bank",
                          "single:recycle", "single:draft_oracle",
                          "single:draft_blind", best_single_name):
                    if dk == "blind" and m == "single:draft_oracle":
                        continue
                    if dk == "oracle" and m == "single:draft_blind":
                        continue
                    ag = res.get(m)
                    if not isinstance(ag, dict) or "per_family" not in ag:
                        continue
                    mt = mixed_metrics(ag, split)
                    vals[m] = round(throughput(
                        mt, beta, alpha, cfrac, "alloc",
                        oracle_charge_budget=(m == "oracle"), budget=8), 4)
                candidates = ["ccp", "ccp_bestpool", "cal_single",
                              "cal_single_decay", "fixed", "ccp_prior",
                              "nospec", best_single_name]
                winner = max(candidates, key=lambda m: vals.get(m, -1.0))
                cost_cmp[f"{dk}:{split}:{scen_name}"] = {
                    "beta": beta, "alpha": alpha, "cpu_frac": cfrac,
                    "best_single_dev": best_single_name,
                    "winner_among_candidates": winner,
                    "ccp_vs_best_single": round(
                        vals.get("ccp", 0.0) - vals.get(best_single_name, 0.0), 4),
                    "ccp_vs_cal_single": round(
                        vals.get("ccp", 0.0) - vals.get("cal_single", 0.0), 4),
                    "values": vals,
                }
    results["cost_comparison"] = cost_cmp

    # 7. Tie sensitivity details on a subset.
    results["ties"] = {}
    for nm, res_key in (("dev_oracle", "dev_oracle_draft"),
                        ("held_blind", "held_blind_draft")):
        ag = results[res_key]
        tie_info = {}
        for m in ("ccp", "ccp_prior", "ccp_flat", "ccp_flat_rev",
                  "ccp_tie_rev", "ccp_bestpool"):
            if m in ag:
                a = ag[m]
                tie_info[m] = {
                    "tau": round(a["tau"], 4),
                    "tie_decisions": a["tie_decisions"],
                    "tie_top": a["tie_top"],
                    "tie_admitted": a["tie_admitted"],
                    "by_source": {k: round(v, 4) for k, v in a["by_source"].items()},
                }
        results["ties"][nm] = tie_info

    # 8. CPU overhead (measured on core 12).
    if not args.skip_perf:
        results["overhead_us"] = measure_cpu_us(a04ccp, base_cfg, bank_default,
                                                prior_table)
    else:
        results["overhead_us"] = {"skipped": True}

    # 9. a04 tests result summary not rerun here; report separately from logs.
    results["config"] = {
        "seeds_per_family": args.seeds,
        "n_emit": args.emit,
        "families": list(FAMILIES),
        "base_cfg": base_cfg,
        "best_single": best_single,
    }
    with open(args.json_out, "w") as f:
        json.dump(results, f, indent=1, sort_keys=True)

    # Compact console summary.
    print("== causality ==\n", json.dumps(results["causality"]))
    print("== sampled exactness ==\n", json.dumps(results["sampled_exactness"]))
    print("== a04 mislabel ==\n", json.dumps(results["a04_mislabel"]))
    print("== a04 constant argmax (own generator) ==\n",
          json.dumps(results["a04_constant_argmax"]))
    print("== generator self loops ==\n", json.dumps(results["generator_self_loops"]))
    print("== select replica equivalence ==\n", json.dumps(results["select_replica_equiv"]))
    print("== best all-source fidelity ==\n", json.dumps(best_all_fidelity))
    print("== best tuned single on dev ==")
    for k, v in best_single.items():
        print(f"  {k}: {v}")
    for rk in ("dev_oracle_draft", "held_oracle_draft", "shift_oracle_draft",
               "dev_blind_draft", "held_blind_draft", "shift_blind_draft"):
        print(f"== {rk} ==")
        for m, ag in results[rk].items():
            if not isinstance(ag, dict) or "tau" not in ag:
                continue
            print(f"  {m:<20} tau={ag['tau']:.3f} rows={ag['rows_per_step_alloc']:.2f} "
                  f"visited={ag['rows_per_step_visited']:.2f} "
                  f"draftN={ag['draft_tokens_per_step']:.2f} exact_bad={ag['exact_bad']}")
        print("  per-family tau ccp:",
              {f: round(v['tau'], 3) for f, v in results[rk]["ccp"]["per_family"].items()})
    print("== a04 as-is overshoot ==")
    if "error" in results["a04_as_is"]:
        print("  error:", results["a04_as_is"]["error"])
    else:
        for split, d in results["a04_as_is"].items():
            print(" ", split, {m: (round(v["tau"], 3), v["overshoot_tasks"],
                                   v["overshoot_tokens"], v["exact_prefix_bad"])
                               for m, v in d.items()})
    print("== cost winners (held/shift) ==")
    for dk in ("oracle", "blind"):
        for split in ("held", "shift"):
            for scen_name, _b, _a, _c in scenarios:
                rec = cost_cmp[f"{dk}:{split}:{scen_name}"]
                print(f"  {dk} {split} {scen_name}: winner={rec['winner_among_candidates']} "
                      f"best_single_dev={rec['best_single_dev']} "
                      f"ccp-best_single={rec['ccp_vs_best_single']} "
                      f"ccp-cal_single={rec['ccp_vs_cal_single']} "
                      f"ccp={rec['values'].get('ccp')} "
                      f"single={rec['values'].get(rec['best_single_dev'])}")
    print("== cost tables written to", args.json_out, "==")
    print("== overhead_us ==", json.dumps(results["overhead_us"]))
    print("== ties ==", json.dumps(results["ties"]))


if __name__ == "__main__":
    main()
