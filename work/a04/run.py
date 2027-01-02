"""Experiment driver: controls, metrics, overhead. No dashboards, no plotting."""
from __future__ import annotations
import json, math, random, statistics, sys, time, zlib
from collections import defaultdict
from ccp import (V, Task, Target, Calibrator, Node, build_trie, select, verify,
                 CopySource, LmSource, BankSource, RecycleSource, DraftSource, NullSource,
                 SRC_COPY, SRC_LM, SRC_BANK, SRC_RECYCLE, SRC_DRAFT, SRC_NULL, SRC_NAMES,
                 FAMILIES, SHIFT)


class Cfg:
    def __init__(self, **kw):
        self.budget = 8          # verify rows, root included
        self.k = 8               # max proposal length per source
        self.match = 6           # copy gram length
        self.fidelity = 0.7      # drafter stand-in agreement parameter
        self.depth_cap = 12
        self.trivial_cap = None
        self.labels = "siblings"
        self.decay = 0.98
        self.__dict__.update(kw)


def build_sources(cfg, target, bank):
    return [CopySource(cfg.match, cfg.k), LmSource(3), bank,
            RecycleSource(), DraftSource(target, cfg.fidelity), NullSource()]


def chain_tree(sid, chain, budget):
    root = Node(None, 0, None)
    root.row = 0
    tree, parent = [root], root
    for tok, s, triv in chain[:budget - 1]:
        n = Node(tok, parent.depth + 1, parent)
        n.support = {sid: s}
        n.trivial = triv
        n.row = len(tree)
        tree.append(n)
        parent = n
    return tree


def oracle_tree(target, ctx, chains, budget):
    """Non-causal ceiling: the longest true continuation the sources can offer."""
    root, nodes = build_trie(chains)
    tree, parent, path, cur = [root], root, (), list(ctx)
    root.row = 0
    for _ in range(budget - 1):
        t = target.argmax(cur)
        path = path + (t,)
        n = nodes.get(path)
        if n is None:
            break
        n.row = len(tree)
        tree.append(n)
        parent = n
        cur.append(t)
    return tree


class PriorOnly(Calibrator):
    """Self-reported strength only: no labels are ever learned."""
    def label(self, sid, strength, accepted):
        pass

    def step(self):
        pass


class Flat(Calibrator):
    """No pricing at all: every node looks equally reliable, so admission is
    purely structural (breadth-first, ties by token)."""
    def est(self, sid, strength):
        return 0.5

    def label(self, sid, strength, accepted):
        pass

    def step(self):
        pass


CALS = {"ccp_prior": PriorOnly, "ccp_flat": Flat}

PRIORITY = [SRC_COPY, SRC_BANK, SRC_LM, SRC_RECYCLE, SRC_DRAFT, SRC_NULL]
PERM = {SRC_COPY: SRC_DRAFT, SRC_LM: SRC_BANK, SRC_BANK: SRC_COPY,
        SRC_RECYCLE: SRC_LM, SRC_DRAFT: SRC_RECYCLE, SRC_NULL: SRC_NULL}


def run_task(task, mode, cfg, bank, seed=0):
    target = Target(task)
    rng = random.Random(seed) if mode.startswith("sampled") else None
    srcs = build_sources(cfg, target, bank)
    by_sid = {s.sid: s for s in srcs}
    for s in srcs:
        s.reset()
    cal = CALS.get(mode, Calibrator)(decay=cfg.decay)
    ctx = list(task.prompt)
    st = defaultdict(int)
    while len(ctx) - len(task.prompt) < task.total:
        if mode == "nospec":
            tok = target.argmax(ctx) if rng is None else target.sample(ctx, rng)
            ctx.append(tok)
            st["steps"] += 1
            st["emitted"] += 1
            continue
        chains = [(s.sid, s.propose(ctx, cfg.k)) for s in srcs]
        if mode.startswith("single"):
            sid = SRC_NAMES.index(mode.split(":")[1])
            tree = chain_tree(sid, by_sid[sid].propose(ctx, cfg.k), cfg.budget)
        elif mode == "fixed":
            tree = [Node(None, 0, None)]
            tree[0].row = 0
            for sid in PRIORITY:
                ch = dict(chains)[sid]
                if ch:
                    tree = chain_tree(sid, ch, cfg.budget)
                    break
        elif mode == "oracle":
            tree = oracle_tree(target, ctx, chains, cfg.budget)
        else:
            use = [(PERM[sid] if mode == "ccp_mislabel" else sid, ch) for sid, ch in chains]
            tree = select(use, cal, cfg.budget, cfg.depth_cap, cfg.trivial_cap)
        emitted, accepted, rows = verify(target, ctx, tree, cal, rng, cfg.labels)
        by_sid[SRC_RECYCLE].observe_rows(rows)
        ctx.extend(emitted)
        st["steps"] += 1
        st["emitted"] += len(emitted)
        st["accepted"] += len(accepted)
        st["rows"] += len(tree)
        for n in accepted:
            if n.trivial:
                st["triv"] += 1
            else:
                st["nontriv"] += 1
            if n.copy_any:
                st["copy_covered"] += 1
            best = max(n.support, key=lambda s: (cal.est(s, n.support[s]), -s))
            st["by_" + SRC_NAMES[best]] += 1
    return dict(st)


def tasks_for(split, families, n):
    out = []
    for fam in families:
        for i in range(n):
            w = FAMILIES[fam]
            if split == "heldout":
                w = tuple(a * b for a, b in zip(w, SHIFT))
            out.append(Task(fam, (zlib.crc32(split.encode()) + i * 7919) & 0xFFFF, weights=w))
    return out


def build_bank(cfg):
    """Prior bank from a corpus that shares no task with any split scored."""
    bank = BankSource(3)
    corpus = []
    # corpus = full greedy rollouts of tasks that share no seed with any split
    for fam in FAMILIES:
        for i in range(12):
            t = Task(fam, 900000 + i)
            tgt = Target(t)
            ctx = list(t.prompt)
            for _ in range(t.total):
                ctx.append(tgt.argmax(ctx))
            corpus.append(ctx)
    bank.build(corpus)
    return bank


def evaluate(split, modes, cfg, bank, families, n):
    tasks = tasks_for(split, families, n)
    res = {}
    for mode in modes:
        agg = defaultdict(float)
        per_fam = defaultdict(lambda: defaultdict(float))
        for t in tasks:
            st = run_task(t, mode, cfg, bank)
            for k, v in st.items():
                agg[k] += v
                per_fam[t.family][k] += v
        steps = max(1.0, agg["steps"])
        rows = max(1.0, agg["rows"])
        res[mode] = {
            "steps": int(agg["steps"]), "emitted": int(agg["emitted"]),
            "tau": agg["emitted"] / steps,
            "acc_per_step": agg["accepted"] / steps,
            "nontriv_per_step": agg["nontriv"] / steps,
            "copy_covered_per_step": agg["copy_covered"] / steps,
            "triv_per_step": agg["triv"] / steps,
            "rows_per_step": agg["rows"] / steps,
            "acc_per_row": agg["accepted"] / rows,
            "by_source": {s: agg["by_" + s] / steps for s in SRC_NAMES},
            "per_family_tau": {f: per_fam[f]["emitted"] / max(1.0, per_fam[f]["steps"])
                               for f in per_fam},
        }
    return res


def beta_max(tau, rows, cpu_frac=0.0):
    """Largest marginal verify-row cost (as a fraction of a serial step) that
    still beats serial decode: tau > 1 + beta*(rows-1) + cpu_frac."""
    if rows <= 1:
        return float("inf")
    return (tau - 1.0 - cpu_frac) / (rows - 1.0)


def overhead(cfg, bank, n_tasks=4, reps=5):
    """Per-step CPU cost of the CPU sources and the selector, in microseconds.

    The drafter stand-in is excluded: it stands for a GPU drafter and building
    its q() is a simulation artifact, not a cost the mechanism would pay.
    Wall-clock timing is noisy on a shared host, so each repetition is a fresh
    pass and the reported figure is the median across repetitions.
    """
    tasks = tasks_for("dev", list(FAMILIES), n_tasks)
    per_rep = defaultdict(list)
    n_steps = 0
    for _ in range(reps):
        samples = defaultdict(list)
        for t in tasks:
            target = Target(t)
            srcs = build_sources(cfg, target, bank)
            for s in srcs:
                s.reset()
            cal = Calibrator(decay=cfg.decay)
            by_sid = {s.sid: s for s in srcs}
            ctx = list(t.prompt)
            steps = 0
            while len(ctx) - len(t.prompt) < t.total and steps < 400:
                t0 = time.perf_counter_ns()
                chains = [(s.sid, s.propose(ctx, cfg.k)) for s in srcs
                          if s.sid != SRC_DRAFT]
                t1 = time.perf_counter_ns()
                tree = select(chains, cal, cfg.budget, cfg.depth_cap, cfg.trivial_cap)
                t2 = time.perf_counter_ns()
                emitted, _a, rows = verify(target, ctx, tree, cal, None, cfg.labels)
                by_sid[SRC_RECYCLE].observe_rows(rows)
                ctx.extend(emitted)
                samples["sources"].append((t1 - t0) / 1000.0)
                samples["selector"].append((t2 - t1) / 1000.0)
                steps += 1
            n_steps += steps
        for k, v in samples.items():
            per_rep[k].append(statistics.median(v))
    out = {}
    for k, v in per_rep.items():
        v = sorted(v)
        out[k] = {"reps": len(v), "steps_measured": n_steps,
                  "median_us": round(statistics.median(v), 2),
                  "min_rep_median_us": round(v[0], 2),
                  "max_rep_median_us": round(v[-1], 2)}
    out["total_median_us"] = round(out["sources"]["median_us"] + out["selector"]["median_us"], 2)
    return out


if __name__ == "__main__":
    split = sys.argv[1] if len(sys.argv) > 1 else "dev"
    n = int(sys.argv[2]) if len(sys.argv) > 2 else 6
    cfg = Cfg()
    bank = build_bank(cfg)
    modes = ["nospec", "single:copy", "single:lm", "single:bank", "single:draft",
             "fixed", "ccp_flat", "ccp_prior", "ccp", "ccp_mislabel", "oracle"]
    res = evaluate(split, modes, cfg, bank, list(FAMILIES), n)
    ov = overhead(cfg, bank)
    print(f"split={split} tasks={n*len(FAMILIES)} budget={cfg.budget} fidelity={cfg.fidelity}")
    print(f"{'mode':<16}{'tau':>7}{'acc/step':>9}{'nontriv':>9}{'rows':>7}{'acc/row':>9}{'beta*':>8}")
    for m in modes:
        r = res[m]
        b = beta_max(r["tau"], r["rows_per_step"])
        print(f"{m:<16}{r['tau']:>7.3f}{r['acc_per_step']:>9.3f}{r['nontriv_per_step']:>9.3f}"
              f"{r['rows_per_step']:>7.2f}{r['acc_per_row']:>9.3f}{b:>8.3f}")
    print("per-family tau:", {m: {f: round(v, 2) for f, v in res[m]["per_family_tau"].items()}
                              for m in ["fixed", "ccp_flat", "ccp", "oracle"]})
    print("ccp accepted-by-source per step:",
          {k: round(v, 3) for k, v in res["ccp"]["by_source"].items()})
    print("overhead:", json.dumps(ov))
    json.dump({"split": split, "n": n, "cfg": {k: v for k, v in cfg.__dict__.items()},
               "results": res, "overhead": ov},
              open(f"results_{split}.json", "w"), indent=1, sort_keys=True)
