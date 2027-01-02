"""A10 study driver: arms, controls, cost sweep, parameterised break-even.

Run:  taskset -c 8 python3 study.py            (full)
      taskset -c 8 python3 study.py --quick    (6 test requests, no sweep)
Writes results.json. No source text is written anywhere.
"""
from __future__ import annotations

import json
import resource
import sys
import time

import engine
import fixture
from race import (Cost, EV_BINS, KMAX, SRC_NAMES, SID_COPY, SID_NGRAM,
                  SID_PRIOR, SID_NULL)

QUICK = "--quick" in sys.argv
FIXED_SIDS = (SID_COPY, SID_NGRAM, SID_PRIOR, SID_NULL)
DEFAULT = dict(c_step=1.0, c_v=0.10, c_rb=0.02, ds=1.0)


def check_exact(reqs, outs, name):
    """Every arm must emit exactly the request: same tokens, same length."""
    for r, o in zip(reqs, outs):
        want = min(r["horizon"], len(r["ids"]))
        if o != r["ids"][:want]:
            raise AssertionError(
                f"{name}: emitted {len(o)} tokens, expected the first {want} "
                f"fixture tokens")
    return True


def work_row(agg, cost):
    return dict(
        steps=agg["steps"], emitted=agg["emitted"], drafted=agg["drafted"],
        rows=agg["rows"], discarded=agg["discarded"],
        accepted_drafts=agg["accepted_drafts"],
        tokens_per_step=round(agg["emitted"] / max(1, agg["steps"]), 4),
        eos_steps=agg["eos_steps"], horizon_steps=agg["horizon_steps"],
        horizon_capped=agg["horizon_capped"],
        source_underdelivered=agg["source_underdelivered"],
        labels=agg["labels"], censored_depths=agg["censored"],
        first_mismatch={str(d): agg["fm"][d] for d in range(1, KMAX + 1)
                        if agg["fm"][d]},
        all_accepted=agg["fm_none"],
        by_source={SRC_NAMES[s]: agg["by_src"][s] for s in FIXED_SIDS
                   if agg["by_src"][s]},
        rate=round(engine.rate_of(agg, cost), 6))


def main():
    t0 = time.time()
    c = fixture.build()
    for r in c.train + c.dev + c.test:
        r["horizon"] = fixture.HORIZON
    ntest = 6 if QUICK else len(c.test)
    test = c.test[:ntest]
    dev = c.dev[:(6 if QUICK else len(c.dev))]
    print(f"[{time.time()-t0:6.1f}s] corpus: train={len(c.train)} "
          f"dev={len(dev)} test={len(test)}", flush=True)

    frozen = engine.train_survival(c.train[:(12 if QUICK else len(c.train))],
                                   c.prior_table)
    print(f"[{time.time()-t0:6.1f}s] frozen survival trained", flush=True)
    res = dict(default_cost=DEFAULT, quick=QUICK, corpus=c.stats)

    # ---- 1. does the evidence signal predict survival? --------------------
    ev = {}
    for s in FIXED_SIDS:
        ev[SRC_NAMES[s]] = {
            str(b): [round(frozen[s][b][d][1] / frozen[s][b][d][0], 4)
                     if frozen[s][b][d][0] > 0 else None
                     for d in range(1, KMAX + 1)]
            for b in range(EV_BINS)}
        ev[SRC_NAMES[s] + "_n"] = {
            str(b): [int(frozen[s][b][d][0]) for d in range(1, KMAX + 1)]
            for b in range(EV_BINS)}
    res["evidence_survival"] = ev

    # ---- 2. cost-independent arms, aggregated once -----------------------
    cost = Cost(**DEFAULT)
    arms = [("nodraft",)]
    for s in FIXED_SIDS:
        for K in range(1, KMAX + 1):
            arms.append(("fixed", s, K))
    for K in range(1, KMAX + 1):
        arms.append(("cascade", K))

    dev_agg, test_agg, test_raw = {}, {}, {}
    for arm in arms:
        a, _o, _p = engine.run_arm(dev, arm, cost, frozen, c.prior_table)
        dev_agg[arm] = a
        a, outs, pairs = engine.run_arm(test, arm, cost, frozen, c.prior_table)
        check_exact(test, outs, str(arm))
        del outs
        test_agg[arm] = a
        test_raw[arm] = pairs
    print(f"[{time.time()-t0:6.1f}s] {len(arms)} cost-independent arms done",
          flush=True)

    # The best fixed alternative must be allowed to be "do not draft at all".
    pool = list(arms)

    def best_fixed(cst):
        return max(pool, key=lambda a: engine.rate_from_counts(dev_agg[a], cst))

    bf_dev = best_fixed(cost)
    res["best_fixed_dev_selected"] = dict(
        arm=list(bf_dev),
        dev_rate=round(engine.rate_from_counts(dev_agg[bf_dev], cost), 6),
        test_rate=round(engine.rate_from_counts(test_agg[bf_dev], cost), 6))
    res["fixed_grid_test"] = {
        f"{a[0]}:{SRC_NAMES[a[1]] if a[0] == 'fixed' else ''}:{a[-1]}":
            round(engine.rate_from_counts(test_agg[a], cost), 6) for a in pool}

    # ---- 3. headline on test at the default cost -------------------------
    head = {}
    named = [("nodraft", ("nodraft",)), ("best_fixed_dev", bf_dev)]
    named += [("adaptive_" + SRC_NAMES[s], ("adaptive", s)) for s in FIXED_SIDS]
    named += [("race", ("race",)),
              ("race_shuffled_evidence", ("race_shuffle",))]
    for name, arm in named:
        a, outs, pairs = engine.run_arm(test, arm, cost, frozen, c.prior_table)
        check_exact(test, outs, name)
        del outs
        head[name] = dict(work_row(a, cost),
                             pairs=engine.pairs_at_cost(pairs, cost), agg=a)
        print(f"[{time.time()-t0:6.1f}s] {name:<24} "
              f"rate={engine.rate_of(a, cost):.4f} "
              f"tok/step={a['emitted'] / max(1, a['steps']):.3f}", flush=True)

    orc = engine.oracle_arm(test, c.prior_table, cost)
    head["DIAGNOSTIC_noncausal_oracle"] = dict(work_row(orc, cost),
                                               pairs=None, agg=orc)
    res["headline"] = {k: {kk: vv for kk, vv in v.items()
                           if kk not in ("pairs", "agg")}
                       for k, v in head.items()}

    base = engine.pairs_at_cost(test_raw[bf_dev], cost)
    res["bootstrap_rate_diff_vs_best_fixed"] = {}
    for name in ("race", "race_shuffled_evidence", "nodraft"):
        lo, hi = engine.bootstrap_diff(head[name]["pairs"], base)
        res["bootstrap_rate_diff_vs_best_fixed"][name] = [round(lo, 6),
                                                          round(hi, 6)]
    res["bootstrap_rate_diff_vs_adaptive_ngram"] = {}
    for name in ("race", "adaptive_copy", "best_fixed_dev"):
        lo, hi = engine.bootstrap_diff(head[name]["pairs"],
                                       head["adaptive_ngram"]["pairs"])
        res["bootstrap_rate_diff_vs_adaptive_ngram"][name] = [round(lo, 6),
                                                              round(hi, 6)]

    # ---- 4. censoring bias, measured on the race arm ---------------------
    a = head["race"]["agg"]
    bias = {}
    for d in range(1, KMAX + 1):
        off, ver, acc = a["offered"][d], a["reach"][d], a["acc"][d]
        bias[str(d)] = dict(
            offered=off, verified=ver, accepted=acc, censored=off - ver,
            offered_denominator_estimate=round(acc / off, 5) if off else None,
            risk_set_estimate=round(acc / ver, 5) if ver else None)
    res["censoring_bias"] = bias

    # ---- 5. cost sweep ---------------------------------------------------
    if not QUICK:
        grid = []
        for cv in (0.02, 0.05, 0.10, 0.20, 0.40):
            for ds in (0.05, 0.25, 1.0, 4.0):
                cst = Cost(c_step=1.0, c_v=cv, c_rb=0.02, ds=ds)
                b = best_fixed(cst)
                ar, _o, pr = engine.run_arm(test, ("race",), cst, frozen,
                                            c.prior_table)
                lo, hi = engine.bootstrap_diff(
                    engine.pairs_at_cost(pr, cst),
                    engine.pairs_at_cost(test_raw[b], cst))
                an, _o2, _p2 = engine.run_arm(test, ("adaptive", SID_NGRAM),
                                              cst, frozen, c.prior_table)
                ac, _o3, _p3 = engine.run_arm(test, ("adaptive", SID_COPY),
                                              cst, frozen, c.prior_table)
                grid.append(dict(
                    c_v=cv, ds=ds,
                    nodraft=round(engine.rate_from_counts(
                        test_agg[("nodraft",)], cst), 6),
                    best_fixed_dev=round(engine.rate_from_counts(
                        test_agg[b], cst), 6),
                    best_fixed_arm=list(b),
                    race=round(engine.rate_of(ar, cst), 6),
                    adaptive_ngram=round(engine.rate_of(an, cst), 6),
                    adaptive_copy=round(engine.rate_of(ac, cst), 6),
                    race_minus_fixed=round(
                        engine.rate_of(ar, cst)
                        - engine.rate_from_counts(test_agg[b], cst), 6),
                    race_minus_fixed_ci95=[round(lo, 6), round(hi, 6)],
                    race_minus_nodraft=round(
                        engine.rate_of(ar, cst)
                        - engine.rate_from_counts(test_agg[("nodraft",)], cst),
                        6)))
                print(f"[{time.time()-t0:6.1f}s] c_v={cv} ds={ds} "
                      f"race={grid[-1]['race']:.4f} "
                      f"fixed={grid[-1]['best_fixed_dev']:.4f} "
                      f"aN={grid[-1]['adaptive_ngram']:.4f} "
                      f"aC={grid[-1]['adaptive_copy']:.4f} "
                      f"ci={grid[-1]['race_minus_fixed_ci95']}", flush=True)
        res["sweep"] = grid

        # ---- 6. parameterised break-even --------------------------------
        def race_rate(cst):
            ar, _o, _p = engine.run_arm(test, ("race",), cst, frozen,
                                        c.prior_table)
            return engine.rate_of(ar, cst)

        def bisect(f, lo, hi, it=14):
            flo, fhi = f(lo), f(hi)
            if flo * fhi > 0:
                return None
            for _ in range(it):
                mid = (lo * hi) ** 0.5
                fm = f(mid)
                if flo * fm <= 0:
                    hi, fhi = mid, fm
                else:
                    lo, flo = mid, fm
            return (lo * hi) ** 0.5

        be = {}
        for label, mk in (
                ("ds_at_cv0.10",
                 lambda x: Cost(c_step=1.0, c_v=0.10, c_rb=0.02, ds=x)),
                ("cv_at_ds1.0",
                 lambda x: Cost(c_step=1.0, c_v=x, c_rb=0.02, ds=1.0))):
            def ffix(cst):
                return engine.rate_from_counts(test_agg[best_fixed(cst)], cst)

            def fnod(cst):
                return engine.rate_from_counts(test_agg[("nodraft",)], cst)

            be[label] = dict(
                vs_best_fixed=bisect(
                    lambda x: race_rate(mk(x)) - ffix(mk(x)), 1e-3, 1e3),
                vs_nodraft=bisect(
                    lambda x: race_rate(mk(x)) - fnod(mk(x)), 1e-3, 1e3))
            print(f"[{time.time()-t0:6.1f}s] break-even {label}: {be[label]}",
                  flush=True)
        res["break_even"] = be

    res["peak_rss_mib"] = round(
        resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 1)
    res["wall_s"] = round(time.time() - t0, 1)
    if res["peak_rss_mib"] > 384:
        raise SystemExit(f"RAM budget exceeded: {res['peak_rss_mib']} MiB")
    with open("results.json", "w") as f:
        json.dump(res, f, indent=1, sort_keys=True, default=str)
    print(json.dumps({k: res[k] for k in (
        "best_fixed_dev_selected", "bootstrap_rate_diff_vs_best_fixed",
        "peak_rss_mib", "wall_s")}, indent=1, sort_keys=True))
    print("headline rates:",
          {k: v["rate"] for k, v in res["headline"].items()})


if __name__ == "__main__":
    main()
