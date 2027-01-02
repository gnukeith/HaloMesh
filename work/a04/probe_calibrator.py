"""Is the calibrator actually changing what gets verified?

If mislabelling the sources cannot change the admitted tree, then the gain in
run.py comes from merging sources into a shared-prefix tree, not from priced
competition, and the central claim is unsupported.
"""
import random, sys
from collections import defaultdict
sys.path.insert(0, ".")
from ccp import (Task, Target, Calibrator, select, verify, CopySource, LmSource,
                 BankSource, RecycleSource, DraftSource, NullSource,
                 SRC_COPY, SRC_LM, SRC_BANK, SRC_RECYCLE, SRC_DRAFT, SRC_NULL,
                 SRC_NAMES, FAMILIES)
from run import Cfg, build_sources, build_bank, PERM


class Forced(Calibrator):
    """Deliberately extreme beliefs: copy is perfect, everything else is useless."""
    def est(self, sid, strength):
        return 0.99 if sid == SRC_COPY else 0.01


def trace(task, cfg, bank, mode):
    target = Target(task)
    srcs = build_sources(cfg, target, bank)
    for s in srcs:
        s.reset()
    cal = Forced() if mode == "forced" else Calibrator(decay=cfg.decay)
    by_sid = {s.sid: s for s in srcs}
    ctx = list(task.prompt)
    trees = []
    while len(ctx) - len(task.prompt) < task.total:
        chains = [(s.sid, s.propose(ctx, cfg.k)) for s in srcs]
        use = [(PERM[sid] if mode == "mislabel" else sid, ch) for sid, ch in chains]
        tree = select(use, cal, cfg.budget, cfg.depth_cap, cfg.trivial_cap)
        trees.append(tuple(sorted((n.depth, n.tok) for n in tree[1:])))
        emitted, _a, rows = verify(target, ctx, tree, cal, None, cfg.labels)
        by_sid[SRC_RECYCLE].observe_rows(rows)
        ctx.extend(emitted)
    return trees, cal


def main():
    cfg = Cfg()
    bank = build_bank(cfg)
    task = Task("code", 4242)
    base, cal = trace(task, cfg, bank, "ccp")
    mis, _ = trace(task, cfg, bank, "mislabel")
    forced, _ = trace(task, cfg, bank, "forced")
    same_mis = sum(a == b for a, b in zip(base, mis)) / len(base)
    same_forced = sum(a == b for a, b in zip(base, forced)) / len(base)
    print(f"steps={len(base)}  trees identical to ccp: mislabel={same_mis:.3f}  forced={same_forced:.3f}")
    print("learned per-source estimate by evidence bin (tested, accepted):")
    for (sid, b), (t, a) in sorted(cal.bins.items()):
        if t > 0.5:
            print(f"  {SRC_NAMES[sid]:<8} bin{b}  tested={t:8.1f} accepted={a:8.1f} "
                  f"rate={a/t:.3f} est={cal.est(sid, (b+0.5)/Calibrator.NBINS):.3f}")
    diff = [(i, base[i], mis[i]) for i in range(len(base)) if base[i] != mis[i]]
    print(f"first differing step: {diff[0][0] if diff else 'none'}")
    if diff:
        i, b, m = diff[0]
        print("  ccp     :", b)
        print("  mislabel:", m)


main()
