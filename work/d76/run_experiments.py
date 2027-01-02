"""D76 experiment matrix (CPU-only steady decode simulation).

Writes results/experiments.json and results/tables.md.  All tok/s numbers are
CONDITIONAL on the assumed affine step cost T = t_row*(phi + rows (+ dense));
they are not hardware measurements.
"""

import json
import math
import os

from model import StreamTruth, cliff_profile, profiles
from sim import (Allocator, NoSpec, Reference, SchedAdaptive, SimConfig,
                 StreamCfg, Uniform, run_sim)

P = profiles()
RESULTS = []


def make_cfgs(names, learned_cap=8, suffix_cap=16, drafter_cap=8, sampled=False,
              max_tokens=None):
    out = []
    for idx, n in enumerate(names):
        t = P[n] if isinstance(n, str) else n
        cap = suffix_cap if t.kind == "suffix" else learned_cap
        mt = 0 if max_tokens is None else max_tokens[idx]
        out.append(StreamCfg(t, cap=cap, drafter_cap=drafter_cap,
                             sampled=bool(sampled), max_tokens=mt))
    return out


def policy_factory(name, **kw):
    # returns a fresh Policy each call
    if name == "none":
        return NoSpec()
    if name.startswith("uniform"):
        return Uniform(int(name[len("uniform"):]))
    if name == "ref":
        return Reference()
    if name == "ref_tuned":
        return Reference(max_active=64, multi_k=8, name="ref(ma64,mk8)")
    if name == "ref_nonadaptive":
        return Reference(adaptive=False, name="ref(nonadaptive)")
    if name == "sched_adapt8":
        return SchedAdaptive(8)
    if name == "fair":
        return Allocator(suffix_known=False, **kw)
    if name == "fair_chain":
        return Allocator(suffix_known=True, **kw)
    if name == "fair_agg":
        return Allocator(mode="aggregate", suffix_known=False, **kw)
    if name == "fair_chain_agg":
        return Allocator(mode="aggregate", suffix_known=True, **kw)
    if name == "fair_oracle":
        return Allocator(oracle_tables=True, probe_period=0, **kw)
    if name == "fair_chain_oracle":
        return Allocator(oracle_tables=True, probe_period=0, suffix_known=True, **kw)
    if name == "agg_oracle":
        return Allocator(mode="aggregate", oracle_tables=True, probe_period=0, **kw)
    if name == "fair_flat":
        return Allocator(estimator="flat", **kw)
    if name == "fair_mean":
        return Allocator(estimator="mean", **kw)
    raise ValueError(name)


def compact(tag, scen, cost_label, cfg, pol, seed, r):
    exact_min = []
    grid_gap = []
    missed = 0
    below_s = 0.0
    per = []
    for p in r["per_stream"]:
        w = p["win"]
        if w and w["min"] is not None:
            exact_min.append(w["min"])
            gm = w.get("grid_min")
            if gm is not None:
                grid_gap.append(gm - w["min"])
            if w["min"] < cfg.floor_tokens and (w.get("grid_below") or 0) == 0:
                missed += 1
            if w["below_s"]:
                below_s += w["below_s"]
        per.append({
            "name": p["name"], "rate": round(p["rate"], 4),
            "tokens": p["tokens"], "tokens_steady": p["tokens_steady"],
            "tokens_per_row": round(p["tokens_per_row"], 4),
            "rows": p["rows_seen"], "accept_rate": (
                None if p["accept_rate"] is None else round(p["accept_rate"], 4)),
            "win_min": None if not w else w["min"],
            "win_cold_min": None if not p["win_cold"] else p["win_cold"]["min"],
            "grid_min": None if not w else w.get("grid_min"),
            "itl_p99": p["itl_p99"], "itl_max": p["itl_max"],
            "finish_t": p["finish_t"], "done": p["done"],
        })
    return {
        "tag": tag, "scenario": scen, "cost": cost_label,
        "policy": pol.name, "policy_id": getattr(pol, "_id", pol.name),
        "seed": seed,
        "aggregate_rate": round(r["aggregate_rate"], 4),
        "worst_rate": round(r["worst_rate"], 4),
        "worst_stream": r["worst_stream"],
        "rows_mean": round(r["rows_mean"], 4),
        "tokens_per_row": round(r["tokens_per_row"], 5),
        "worst_window": r["worst_window"],
        "worst_window_cold": r["worst_window_cold"],
        "windows_below_floor": r["windows_below_floor"],
        "window_below_seconds": round(below_s, 4),
        "grid_min_gap_max": max(grid_gap) if grid_gap else 0,
        "grid_missed_streams": missed,
        "dense_steps": r["dense_steps"],
        "dense_rows": r["dense_rows"],
        "steps": r["steps"],
        "t_final": round(r["t_final"], 4),
        "viol": r["viol"],
        "per_stream": per,
    }


def run_case(tag, scen, cost_label, streams, policy_name_or_fn, seed=0,
             horizon=60.0, warmup=10.0, cost=None, cfg_kw=None, pol_kw=None):
    cost = cost or {}
    cfg = SimConfig(streams=streams, horizon_s=horizon, warmup_s=warmup,
                    **cost, **(cfg_kw or {}))
    if callable(policy_name_or_fn):
        pol = policy_name_or_fn()
    else:
        pol = policy_factory(policy_name_or_fn, **(pol_kw or {}))
    pol._id = None
    r = run_sim(cfg, pol, seed)
    rec = compact(tag, scen, cost_label, cfg, pol, seed, r)
    if isinstance(policy_name_or_fn, str):
        rec["policy_id"] = policy_name_or_fn + (
            ":" + ",".join(f"{k}={v}" for k, v in sorted((pol_kw or {}).items()))
            if pol_kw else "")
    RESULTS.append(rec)
    return rec


def fit_anchor_cost():
    """Grid-fit phi, t_row to archived slowest prose 2/4/8 anchors using this
    port's default Reference rows/expected tokens (conditional cost fit only)."""
    # prose ref: n=8 -> K0 rows=8 E=1; n=4 -> K0 rows=4 E=1;
    # n=2 -> K2 rows=6 E=1+.72+.72*.58 = 2.1376
    E2 = P["prose"].expected_tokens(2)
    best = None
    for phi_i in range(10, 2000):
        phi = phi_i / 100.0
        t_row = 1.0 / (8.64 * (phi + 8.0))
        r4 = 1.0 / (t_row * (phi + 4.0))
        r2 = E2 / (t_row * (phi + 6.0))
        err = (math.log(r4 / 13.89) ** 2) + (math.log(r2 / 22.16) ** 2)
        if best is None or err < best[0]:
            best = (err, phi, t_row, r4, r2)
    err, phi, t_row, r4, r2 = best
    return {
        "phi": phi, "t_row": t_row,
        "anchors_observed": {"n2": 22.16, "n4": 13.89, "n8": 8.64},
        "anchors_predicted": {"n2": round(r2, 3), "n4": round(r4, 3),
                              "n8": 8.64},
        "log_sq_err": round(err, 6),
        "note": "conditional fit to archived slowest prose anchors; not a measured breakdown",
    }


def main():
    anchor = fit_anchor_cost()
    cost_anchor = {"phi": anchor["phi"], "t_row": anchor["t_row"]}
    cost_b02 = {"phi": 5.44, "t_row": 0.008}

    scenarios = {
        "prose8": ["prose"] * 8,
        "code8": ["code"] * 8,
        "edit8": ["edit"] * 8,
        "json8": ["json"] * 8,
        "math8": ["math"] * 8,
        "mixed8": ["prose", "math", "code", "chat", "edit", "json", "weak", "bursty"],
        "pe4_4": ["prose"] * 4 + ["edit"] * 4,
        "accept8": ["code", "code", "prose", "prose", "math", "math", "edit", "edit"],
    }
    core = ["none", "uniform1", "uniform3", "uniform4", "uniform6", "uniform8",
            "ref", "ref_tuned", "ref_nonadaptive", "sched_adapt8",
            "fair", "fair_chain", "fair_agg", "fair_oracle"]
    # 1) main matrix: anchor-fit cost, seeds 0,1,2
    for scen, names in scenarios.items():
        streams = make_cfgs(names)
        for seed in (0, 1, 2):
            for pn in core:
                run_case("main", scen, "anchor_fit", streams, pn, seed,
                         horizon=60.0, warmup=10.0, cost=cost_anchor)

    # 2) b02 cost on selected scenarios (sensitivity to cost assumption)
    for scen in ("prose8", "code8", "edit8", "mixed8", "pe4_4"):
        streams = make_cfgs(scenarios[scen])
        for pn in ("none", "uniform1", "uniform3", "uniform8", "ref",
                   "ref_tuned", "sched_adapt8", "fair", "fair_chain",
                   "fair_agg", "fair_oracle"):
            run_case("cost_b02", scen, "b02(phi5.44,tr.008)", streams, pn, 0,
                     horizon=60.0, warmup=10.0, cost=cost_b02)

    # 3) cost shape sweep (phi) on prose8/edit8/pe4_4/mixed8
    for phi in (0.0, anchor["phi"], 5.44, 20.0):
        cost = {"phi": phi, "t_row": 0.01}
        for scen in ("prose8", "edit8", "pe4_4", "mixed8"):
            streams = make_cfgs(scenarios[scen])
            for pn in ("none", "uniform1", "uniform3", "uniform8", "ref",
                       "fair", "fair_chain", "fair_oracle"):
                run_case("phi_sweep", scen, f"phi={phi}", streams, pn, 0,
                         horizon=40.0, warmup=8.0, cost=cost)

    # 4) concavity sweep
    for conc in (0.85, 1.0, 1.25):
        cost = {"phi": anchor["phi"], "t_row": anchor["t_row"], "concavity": conc}
        streams = make_cfgs(scenarios["mixed8"])
        for pn in ("none", "ref", "fair", "fair_chain", "fair_oracle"):
            run_case("concavity", "mixed8", f"conc={conc}", streams, pn, 0,
                     horizon=40.0, warmup=8.0, cost=cost)

    # 5) minimum / stream-count scaling: n=1,2,4,8 prose & edit
    for base in ("prose", "edit"):
        for n in (1, 2, 4, 8):
            streams = make_cfgs([base] * n)
            for pn in ("none", "uniform1", "uniform3", "uniform4", "uniform6",
                       "uniform8", "ref", "sched_adapt8", "fair", "fair_chain",
                       "fair_oracle"):
                run_case("n_scale", f"{base}{n}", "anchor_fit", streams, pn, 0,
                         horizon=40.0, warmup=8.0, cost=cost_anchor)

    # 6) transient: finite outputs + drift
    streams = make_cfgs(scenarios["mixed8"],
                        max_tokens=[15, 60, 120, 120, 120, 120, 120, 120])
    for pn in ("none", "uniform3", "uniform8", "ref", "sched_adapt8",
               "fair", "fair_chain", "fair_oracle"):
        run_case("transient_finish", "mixed8_finite", "anchor_fit", streams, pn, 0,
                 horizon=30.0, warmup=5.0, cost=cost_anchor)
    streams = make_cfgs(scenarios["mixed8"])
    drift = {"prose": P["code"], "code": P["prose"], "weak": P["edit"],
             "edit": P["weak"], "chat": P["math"], "math": P["chat"]}
    for pn in ("none", "uniform3", "uniform8", "ref", "sched_adapt8",
               "fair", "fair_chain", "fair_oracle"):
        run_case("transient_drift", "mixed8_drift@20s", "anchor_fit", streams, pn, 0,
                 horizon=60.0, warmup=10.0, cost=cost_anchor,
                 cfg_kw={"drift_at_s": 20.0, "drift_map": drift})
    # noisy suffix sensitivity rho
    for rho in (0.25, 0.5, 0.75, 1.0):
        streams = make_cfgs(["edit"] * 8)
        for pn in ("none", "uniform1", "uniform3", "uniform8", "ref",
                   "fair", "fair_chain", "fair_oracle"):
            run_case("rho", f"edit8_rho{rho}", "anchor_fit", streams, pn, 0,
                     horizon=40.0, warmup=8.0, cost=cost_anchor,
                     cfg_kw={"suffix_rho": rho})

    # 7) sampled q-slab: 12 sampled code streams
    streams = make_cfgs(["code"] * 12, sampled=True)
    for pn in ("none", "uniform1", "uniform3", "uniform4", "uniform8", "ref",
               "ref_tuned", "sched_adapt8", "fair", "fair_chain", "fair_agg",
               "fair_oracle", "agg_oracle"):
        run_case("sampled_slab", "sampled12", "anchor_fit", streams, pn, 0,
                 horizon=40.0, warmup=8.0, cost={"phi": anchor["phi"],
                                                  "t_row": anchor["t_row"],
                                                  "dense_q_row": 8.0})
    for penalty in (0.0, 8.0, 32.0):
        streams = make_cfgs(["code"] * 12, sampled=True)
        for pn in ("uniform8", "ref_tuned", "fair", "fair_agg", "fair_oracle"):
            run_case("dense_penalty", "sampled12", f"dense_q_row={penalty}",
                     streams, pn, 0, horizon=30.0, warmup=6.0,
                     cost={"phi": anchor["phi"], "t_row": anchor["t_row"],
                           "dense_q_row": penalty})

    # 8) adversarial censored survivors
    for cliff in (1, 2, 4, 8):
        streams = [StreamCfg(cliff_profile(f"c{cliff}_{i}", cliff), 8, 8)
                   for i in range(4)]
        for pn in ("none", "uniform1", "uniform4", "uniform8", "ref",
                   "fair", "fair_flat", "fair_mean", "fair_oracle", "agg_oracle"):
            run_case("cliff", f"cliff{cliff}_x4", "anchor_fit", streams, pn, 0,
                     horizon=40.0, warmup=8.0, cost=cost_anchor)
    # plausible deep survivor (a=0.95 all depths)
    t95 = StreamTruth("steady95", "learned", a=(0.95,) * 8)
    streams = [StreamCfg(t95, 8, 8) for _ in range(4)]
    for pn in ("none", "uniform1", "uniform4", "uniform8", "ref", "fair",
               "fair_flat", "fair_oracle"):
        run_case("survivor95", "steady95_x4", "anchor_fit", streams, pn, 0,
                 horizon=40.0, warmup=8.0, cost=cost_anchor)
    # pooled vs unpooled
    streams = [StreamCfg(P["code"], 8, 8)] * 2 + [StreamCfg(P["weak"], 8, 8)] * 2
    for pooled in (False, True):
        for pn in ("none", "ref", "fair", "fair_chain", "fair_oracle"):
            run_case("pooled", "code2_weak2", f"pooled={pooled}", streams, pn, 0,
                     horizon=40.0, warmup=8.0, cost=cost_anchor,
                     cfg_kw={"pooled_estimators": pooled})
    # seed sensitivity prose8 + estimator hyperparams
    for seed in range(5):
        streams = make_cfgs(["prose"] * 8)
        for pn in ("none", "fair", "fair_oracle"):
            run_case("seed_sens", "prose8", "anchor_fit", streams, pn, seed,
                     horizon=60.0, warmup=10.0, cost=cost_anchor)
    for prior in ((1.0, 1.0), (1.0, 3.0)):
        for pes in (0.5, 0.75, 1.0):
            for scen in ("prose8", "code8", "mixed8", "pe4_4"):
                streams = make_cfgs(scenarios[scen])
                for pn in ("fair", "fair_chain"):
                    run_case("estimator_sens", scen,
                             f"prior={prior},sigma={pes}", streams, pn, 0,
                             horizon=40.0, warmup=8.0, cost=cost_anchor,
                             cfg_kw={"est_prior": prior, "est_pessimism": pes})
    for root in (24, 48):
        for rmax in (48, 96):
            streams = make_cfgs(["prose"] * 8)
            for pn in ("fair",):
                run_case("probe_sens", "prose8",
                         f"root={root},rmax={rmax}", streams, pn, 0,
                         horizon=60.0, warmup=10.0, cost=cost_anchor,
                         pol_kw={"probe_min_trials_root": root,
                                 "probe_max_trials_root": rmax})

    # 9) window requirement activation at fast t_row (floor reachable)
    for trow in (0.001, 0.002):
        cost = {"phi": anchor["phi"], "t_row": trow}
        streams = make_cfgs(["json"] * 8)
        for pn in ("none", "uniform4", "ref", "fair", "fair_chain",
                   "fair_oracle"):
            run_case("fast_floor", "json8", f"t_row={trow}", streams, pn, 0,
                     horizon=30.0, warmup=5.0, cost=cost)

    os.makedirs("results", exist_ok=True)
    with open("results/experiments.json", "w") as f:
        json.dump({"anchor_fit": anchor, "runs": RESULTS}, f, indent=1)
    write_tables(anchor)
    print(f"wrote {len(RESULTS)} runs; anchor fit phi={anchor['phi']:.2f} "
          f"t_row={anchor['t_row']:.5f}")


def write_tables(anchor):
    by = {}
    for r in RESULTS:
        by.setdefault((r["tag"], r["cost"], r["scenario"]), []).append(r)

    def agg(recs, policy_id, seed=None):
        rs = [r for r in recs if r["policy_id"] == policy_id and
              (seed is None or r["seed"] == seed)]
        if not rs:
            return None
        n = len(rs)
        return {
            "agg": sum(r["aggregate_rate"] for r in rs) / n,
            "worst": sum(r["worst_rate"] for r in rs) / n,
            "rows": sum(r["rows_mean"] for r in rs) / n,
            "tpr": sum(r["tokens_per_row"] for r in rs) / n,
            "win": min(r["worst_window"] for r in rs if r["worst_window"] is not None)
            if any(r["worst_window"] is not None for r in rs) else None,
            "dense": sum(r["dense_steps"] for r in rs),
            "grid_gap": max(r["grid_min_gap_max"] for r in rs),
            "missed": sum(r["grid_missed_streams"] for r in rs),
            "below_s": sum(r["window_below_seconds"] for r in rs) / n,
        }

    lines = ["# D76 generated tables (anchor-fit cost unless noted)", ""]
    lines.append(f"Anchor-fit: phi={anchor['phi']} t_row={anchor['t_row']}; "
                 f"pred={anchor['anchors_predicted']} obs={anchor['anchors_observed']}")
    lines.append("")
    # main table (seed-averaged)
    lines.append("## Main 8-stream scenarios (seed avg 0,1,2, anchor_fit)")
    scen_order = ["prose8", "code8", "edit8", "json8", "math8", "mixed8",
                  "pe4_4", "accept8"]
    pids = ["none", "uniform1", "uniform3", "uniform4", "uniform6", "uniform8",
            "ref", "ref_tuned", "ref_nonadaptive", "sched_adapt8",
            "fair", "fair_chain", "fair_agg", "fair_oracle"]
    for scen in scen_order:
        recs = by.get(("main", "anchor_fit", scen), [])
        lines.append(f"\n### {scen}")
        lines.append("| policy | agg | worst | rows/step | tok/row | minwin | grid gap | missed |")
        lines.append("|---|---:|---:|---:|---:|---:|---:|---:|")
        for pid in pids:
            a = agg(recs, pid)
            if not a:
                continue
            lines.append(f"| {pid} | {a['agg']:.1f} | {a['worst']:.2f} | "
                         f"{a['rows']:.1f} | {a['tpr']:.2f} | {a['win']} | "
                         f"{a['grid_gap']} | {a['missed']} |")
    # n_scale
    lines.append("\n## Stream-count scaling (single seed 0, 40s horizon, anchor_fit)")
    lines.append("| stream | policy | agg | worst | rows/step | tok/row | minwin |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for base in ("prose", "edit"):
        for n in (1, 2, 4, 8):
            recs = by.get(("n_scale", "anchor_fit", f"{base}{n}"), [])
            for pid in ("none", "uniform1", "uniform3", "uniform8", "ref",
                        "sched_adapt8", "fair", "fair_chain", "fair_oracle"):
                a = agg(recs, pid)
                if a:
                    lines.append(f"| {base}{n} | {pid} | {a['agg']:.1f} | "
                                 f"{a['worst']:.2f} | {a['rows']:.1f} | "
                                 f"{a['tpr']:.2f} | {a['win']} |")
    # cost / phi
    lines.append("\n## Cost assumption sensitivity (seed 0)")
    lines.append("| scenario | cost | policy | agg | worst | rows | tok/row |")
    lines.append("|---|---|---|---:|---:|---:|---:|")
    for scen in ("prose8", "code8", "edit8", "mixed8", "pe4_4"):
        recs = by.get(("cost_b02", "b02(phi5.44,tr.008)", scen), [])
        for pid in ("none", "uniform1", "uniform3", "uniform8", "ref",
                    "ref_tuned", "fair", "fair_chain", "fair_oracle"):
            a = agg(recs, pid)
            if a:
                lines.append(f"| {scen} | b02 | {pid} | {a['agg']:.1f} | "
                             f"{a['worst']:.2f} | {a['rows']:.1f} | {a['tpr']:.2f} |")
    for phi in ("phi=0.0", f"phi={anchor['phi']}", "phi=5.44", "phi=20.0"):
        for scen in ("prose8", "edit8", "pe4_4", "mixed8"):
            recs = by.get(("phi_sweep", phi, scen), [])
            for pid in ("none", "uniform1", "ref", "fair", "fair_chain", "fair_oracle"):
                a = agg(recs, pid)
                if a:
                    lines.append(f"| {scen} | {phi} | {pid} | {a['agg']:.1f} | "
                                 f"{a['worst']:.2f} | {a['rows']:.1f} | {a['tpr']:.2f} |")
    # transients
    for tag, cost, scens in [
        ("transient_finish", "anchor_fit", ["mixed8_finite"]),
        ("transient_drift", "anchor_fit", ["mixed8_drift@20s"]),
        ("sampled_slab", "anchor_fit", ["sampled12"]),
        ("cliff", "anchor_fit", ["cliff1_x4", "cliff2_x4", "cliff4_x4", "cliff8_x4"]),
        ("survivor95", "anchor_fit", ["steady95_x4"]),
        ("pooled", "pooled=False", ["code2_weak2"]),
        ("pooled", "pooled=True", ["code2_weak2"]),
    ]:
        lines.append(f"\n## {tag} ({cost})")
        for scen in scens:
            recs = by.get((tag, cost, scen), [])
            if not recs:
                continue
            lines.append(f"\n### {scen}")
            lines.append("| policy | agg | worst | rows | tok/row | dense |")
            lines.append("|---|---:|---:|---:|---:|---:|")
            for pid in sorted(set(r["policy_id"] for r in recs)):
                a = agg(recs, pid)
                lines.append(f"| {pid} | {a['agg']:.1f} | {a['worst']:.2f} | "
                             f"{a['rows']:.1f} | {a['tpr']:.2f} | {a['dense']} |")
    lines.append("\n## rho sweep edit8")
    lines.append("| rho | policy | agg | worst | rows | tok/row |")
    lines.append("|---|---|---:|---:|---:|---:|")
    for rho in (0.25, 0.5, 0.75, 1.0):
        recs = by.get(("rho", "anchor_fit", f"edit8_rho{rho}"), [])
        for pid in ("none", "uniform8", "ref", "fair", "fair_chain", "fair_oracle"):
            a = agg(recs, pid)
            if a:
                lines.append(f"| {rho} | {pid} | {a['agg']:.1f} | "
                             f"{a['worst']:.2f} | {a['rows']:.1f} | {a['tpr']:.2f} |")
    lines.append("\n## estimator/probe sensitivity (seed 0, 40s)")
    lines.append("| tag | scenario | variant | policy | worst | rows |")
    lines.append("|---|---|---|---|---:|---:|")
    for tag in ("estimator_sens", "probe_sens"):
        keys = sorted(set((r["cost"], r["scenario"]) for r in RESULTS if r["tag"] == tag))
        for cost, scen in keys:
            recs = by.get((tag, cost, scen), [])
            if not recs:
                continue
            for pid in sorted(set(r["policy_id"] for r in recs)):
                a = agg(recs, pid)
                lines.append(f"| {tag} | {scen} | {cost} | {pid} | "
                             f"{a['worst']:.2f} | {a['rows']:.1f} |")
    lines.append("\n## fast floor activation (floor reachable, 30s)")
    lines.append("| t_row | policy | agg | worst | rows | minwin | below_sec |")
    lines.append("|---|---|---:|---:|---:|---:|---:|")
    for trow in ("t_row=0.001", "t_row=0.002"):
        recs = by.get(("fast_floor", trow, "json8"), [])
        for pid in ("none", "uniform4", "ref", "fair", "fair_chain", "fair_oracle"):
            a = agg(recs, pid)
            if a:
                lines.append(f"| {trow} | {pid} | {a['agg']:.1f} | "
                             f"{a['worst']:.2f} | {a['rows']:.1f} | "
                             f"{a['win']} | {a['below_s']:.2f} |")
    with open("results/tables.md", "w") as f:
        f.write("\n".join(lines) + "\n")


if __name__ == "__main__":
    main()
