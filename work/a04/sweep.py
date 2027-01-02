"""Held-out measurement plus sweeps over the two stated assumptions (A2 fidelity, budget)."""
import json, sys
sys.path.insert(0, ".")
from ccp import FAMILIES
from run import Cfg, build_bank, evaluate, beta_max, overhead

KEY = ["single:draft", "single:copy", "fixed", "ccp_flat", "ccp_prior", "ccp", "oracle"]


def row(mode, r):
    return (f"{mode:<14}{r['tau']:>7.3f}{r['acc_per_step']:>8.3f}"
            f"{r['copy_covered_per_step']:>8.3f}{r['triv_per_step']:>7.3f}"
            f"{r['rows_per_step']:>7.2f}{r['acc_per_row']:>8.3f}"
            f"{beta_max(r['tau'], r['rows_per_step']):>8.3f}")


def head():
    return (f"{'mode':<14}{'tau':>7}{'acc/stp':>8}{'copycov':>8}{'triv':>7}"
            f"{'rows':>7}{'acc/row':>8}{'beta*':>8}")


def main():
    out = {}
    bank = build_bank(Cfg())
    print("=== held-out (shifted mixture: 2x decoy, 0.5x copy), 4 families x 5 tasks ===")
    print(head())
    cfg = Cfg()
    res = evaluate("heldout", KEY, cfg, bank, list(FAMILIES), 5)
    for m in KEY:
        print(row(m, res[m]))
    out["heldout"] = res
    print("per-family tau:", {m: {f: round(v, 2) for f, v in res[m]["per_family_tau"].items()}
                              for m in ["fixed", "ccp_flat", "ccp_prior", "ccp", "oracle"]})
    print("ccp accepted-by-source per step:",
          {k: round(v, 3) for k, v in res["ccp"]["by_source"].items()})

    print()
    print("=== A2 sweep: drafter fidelity (dev, 12 tasks) ===")
    out["fidelity"] = {}
    for a in (0.3, 0.5, 0.7, 0.9):
        c = Cfg(fidelity=a)
        r = evaluate("dev", ["single:draft", "ccp_flat", "ccp_prior", "ccp"], c, bank, list(FAMILIES), 3)
        out["fidelity"][str(a)] = r
        print(f"a={a}: " + "  ".join(f"{m}={r[m]['tau']:.2f}" for m in
                                     ["single:draft", "ccp_flat", "ccp_prior", "ccp"]))

    print()
    print("=== budget sweep: verify rows M (dev, 12 tasks, a=0.7) ===")
    out["budget"] = {}
    for M in (4, 8, 12, 16):
        c = Cfg(budget=M)
        r = evaluate("dev", ["fixed", "ccp_flat", "ccp_prior", "ccp", "oracle"], c, bank, list(FAMILIES), 3)
        out["budget"][str(M)] = r
        print(f"M={M:>2}: " + "  ".join(f"{m}={r[m]['tau']:.2f}" for m in
                                        ["fixed", "ccp_flat", "ccp_prior", "ccp", "oracle"]))

    print()
    print("=== overhead (CPU sources + selector, excludes the drafter stand-in) ===")
    ov = overhead(Cfg(), bank, n_tasks=4)
    out["overhead"] = ov
    print(json.dumps(ov, indent=1))
    json.dump(out, open("results_sweep.json", "w"), indent=1, sort_keys=True)


main()
