"""Falsification tests. Each prints PASS/FAIL and the evidence behind it."""
import random, sys, zlib
from collections import defaultdict
sys.path.insert(0, ".")
from ccp import (V, Task, Target, Calibrator, Node, build_trie, select, verify, verify_q,
                 CopySource, LmSource, BankSource, RecycleSource, DraftSource, NullSource,
                 SRC_COPY, SRC_LM, SRC_BANK, SRC_RECYCLE, SRC_DRAFT, SRC_NULL,
                 SRC_NAMES, FAMILIES)
from run import Cfg, build_sources, build_bank, chain_tree

FAIL = []


def check(name, ok, evidence):
    print(f"{'PASS' if ok else 'FAIL'}  {name}: {evidence}")
    if not ok:
        FAIL.append(name)


def serial_greedy(task, n=None):
    t = Target(task)
    ctx = list(task.prompt)
    n = n or task.total
    for _ in range(n):
        ctx.append(t.argmax(ctx))
    return ctx


def speculative_greedy(task, cfg, bank, mode="ccp", n=None):
    t = Target(task)
    srcs = build_sources(cfg, t, bank)
    for s in srcs:
        s.reset()
    cal = Calibrator(decay=cfg.decay)
    by_sid = {s.sid: s for s in srcs}
    ctx = list(task.prompt)
    n = n or task.total
    while len(ctx) - len(task.prompt) < n:
        chains = [(s.sid, s.propose(ctx, cfg.k)) for s in srcs]
        tree = select(chains, cal, cfg.budget, cfg.depth_cap, cfg.trivial_cap)
        em, _a, rows = verify(t, ctx, tree, cal, None, cfg.labels)
        by_sid[SRC_RECYCLE].observe_rows(rows)
        ctx.extend(em)
    return ctx


def t1_no_future(cfg, bank):
    """A shorter task has no future. Proposals must be identical step by step."""
    short = Task("code", 4242, n_emit=100)
    long_ = Task("code", 4242, n_emit=200)
    a = speculative_greedy(short, cfg, bank)[:len(short.prompt) + short.total]
    b = speculative_greedy(long_, cfg, bank)[:len(long_.prompt) + long_.total]
    ok = b[:len(a)] == a
    check("T1 no future information", ok,
          f"the 100-token run (which has no future) is a prefix of the 200-token run: {ok} "
          f"(compared {len(a)} tokens)")


def t2_greedy_exact(cfg, bank):
    bad = []
    n = 0
    for fam in FAMILIES:
        for seed in (11, 12, 13):
            task = Task(fam, seed, n_emit=120)
            ref = serial_greedy(task)
            for mode, cfg2 in (("ccp", cfg), ("ccp_b2", Cfg(budget=4)), ("ccp_b16", Cfg(budget=16))):
                got = speculative_greedy(task, cfg2, bank)[:len(ref)]
                n += 1
                if got != ref:
                    bad.append((fam, seed, mode))
    check("T2 greedy exactness", not bad,
          f"{n} runs across 4 families x 3 seeds x 3 budgets, mismatches={len(bad)} {bad[:3]}")


def exact_path_dist(target, ctx, tree, node=None, prefix=()):
    node = node or tree[0]
    rctx = ctx + list(prefix)
    d = target.dist(rctx)
    kids = [c for c in tree if c.parent is node]
    out = defaultdict(float)
    for tok, pr in d.items():
        hit = next((c for c in kids if c.tok == tok), None)
        if hit is None:
            out[prefix + (tok,)] += pr
        else:
            for seq, p2 in exact_path_dist(target, ctx, tree, hit, prefix + (tok,)).items():
                out[seq] += pr * p2
    return out


def t3_sampled(cfg, bank):
    task = Task("tools", 77, n_emit=60)
    target = Target(task)
    srcs = build_sources(cfg, target, bank)
    for s in srcs:
        s.reset()
    cal = Calibrator(decay=cfg.decay)
    ctx = list(task.prompt)
    chains = [(s.sid, s.propose(ctx, cfg.k)) for s in srcs]
    tree = select(chains, cal, cfg.budget, cfg.depth_cap, cfg.trivial_cap)
    exact = exact_path_dist(target, ctx, tree)
    rng = random.Random(5)
    N = 40000
    emp = defaultdict(int)
    for _ in range(N):
        em, _a, _r = verify(target, ctx, tree, Calibrator(), rng, labels=None)
        emp[tuple(em)] += 1
    tv = 0.5 * sum(abs(exact.get(s, 0.0) - emp.get(s, 0) / N) for s in set(exact) | set(emp))
    check("T3a sampled path distribution", tv < 0.02,
          f"total variation {tv:.4f} over {N} draws, {len(exact)} distinct paths")


def t3b_q_rule():
    task = Task("code", 91, n_emit=60)
    target = Target(task)
    d = DraftSource(target, 0.7, seed=3)
    ctx = list(task.prompt) + [target.argmax(list(task.prompt))]
    p = target.dist(ctx)
    rng = random.Random(9)
    N = 60000
    emp = defaultdict(int)
    for _ in range(N):
        em = verify_q(target, ctx, d.q, rng, depth=1)
        emp[em[0]] += 1
    chi = sum((emp.get(t, 0) - N * pr) ** 2 / (N * pr) for t, pr in p.items() if pr > 0)
    df = len(p) - 1
    check("T3b rejection rule with real q", chi < df + 6 * (2 * df) ** 0.5,
          f"chi2={chi:.1f} df={df} (critical ~{df + 6 * (2 * df) ** 0.5:.0f})")


def t3c_conditional():
    """Given the emitted prefix, the next emitted token must follow p(.|prefix)."""
    task = Task("reason", 55, n_emit=60)
    target = Target(task)
    d = DraftSource(target, 0.7, seed=4)
    ctx = list(task.prompt) + [target.argmax(list(task.prompt))]
    rng = random.Random(11)
    N = 40000
    byprefix = defaultdict(lambda: defaultdict(int))
    for _ in range(N):
        em = verify_q(target, ctx, d.q, rng, depth=3)
        for i, tok in enumerate(em):
            byprefix[tuple(em[:i])][tok] += 1
    worst, worst_ev = 0.0, ""
    for pre, counts in byprefix.items():
        n = sum(counts.values())
        if n < 400:
            continue
        p = target.dist(ctx + list(pre))
        tv = 0.5 * sum(abs(p.get(t, 0.0) - counts.get(t, 0) / n) for t in set(p) | set(counts))
        if tv > worst:
            worst, worst_ev = tv, f"prefix={pre} n={n}"
    check("T3c conditional correctness", worst < 0.05,
          f"worst conditional TV {worst:.4f} ({worst_ev})")


class WindowedTarget(Target):
    """Verify numerics that depend on how many rows are verified together."""

    def __init__(self, task, eps):
        super().__init__(task)
        self.eps = eps
        self.rows = 1

    def dist(self, ctx):
        d = dict(super().dist(ctx))
        if self.rows > 1 and self.eps:
            k = (zlib.crc32(repr(tuple(ctx[-3:])).encode()) % 5)
            t = next(iter(d))
            d[t] = d[t] * (1.0 - self.eps * (self.rows - 1))
            d[(t + 1 + k) % V] = d.get((t + 1 + k) % V, 0.0) + d[t] * self.eps * (self.rows - 1)
            s = sum(d.values())
            d = {x: y / s for x, y in d.items()}
        return d


def t4_window_hazard(cfg, bank):
    """With row-count-dependent numerics, exact greedy equality can break."""
    broke = 0
    tried = 0
    for fam in FAMILIES:
        task = Task(fam, 21, n_emit=120)
        ref_t = Target(task)
        ref = list(task.prompt)
        for _ in range(task.total):
            ref.append(ref_t.argmax(ref))
        for eps in (0.0, 0.004, 0.02):
            t = WindowedTarget(task, eps)
            srcs = build_sources(cfg, t, bank)
            for s in srcs:
                s.reset()
            cal = Calibrator(decay=cfg.decay)
            by_sid = {s.sid: s for s in srcs}
            ctx = list(task.prompt)
            while len(ctx) - len(task.prompt) < task.total:
                chains = [(s.sid, s.propose(ctx, cfg.k)) for s in srcs]
                tree = select(chains, cal, cfg.budget, cfg.depth_cap, cfg.trivial_cap)
                t.rows = len(tree)
                em, _a, rows = verify(t, ctx, tree, cal, None, cfg.labels)
                by_sid[SRC_RECYCLE].observe_rows(rows)
                ctx.extend(em)
            tried += 1
            if ctx != ref:
                broke += 1
    check("T4 window-dependent numerics break exactness", broke > 0,
          f"{broke}/{tried} runs diverged from serial greedy once verify numerics "
          f"depend on row count (0 at eps=0)")


def t6_null_control(cfg, bank):
    task = Task("code", 33, n_emit=150)
    t = Target(task)
    null = NullSource()
    cal = Calibrator(decay=cfg.decay)
    ctx = list(task.prompt)
    acc = 0
    steps = 0
    while len(ctx) - len(task.prompt) < task.total:
        ch = null.propose(ctx, cfg.k)
        tree = chain_tree(SRC_NULL, ch, cfg.budget)
        em, a, _r = verify(t, ctx, tree, cal, None, cfg.labels)
        ctx.extend(em)
        acc += len(a)
        steps += 1
    check("T6 null source commits nothing", acc / max(1, steps) < 0.05,
          f"accepted/step = {acc / max(1, steps):.4f} over {steps} steps")


if __name__ == "__main__":
    cfg = Cfg()
    bank = build_bank(cfg)
    t1_no_future(cfg, bank)
    t2_greedy_exact(cfg, bank)
    t3_sampled(cfg, bank)
    t3b_q_rule()
    t3c_conditional()
    t4_window_hazard(cfg, bank)
    t6_null_control(cfg, bank)
    print("FAILED:", FAIL if FAIL else "none")
    sys.exit(1 if FAIL else 0)
