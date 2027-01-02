#!/usr/bin/env python3
"""Exact per-commit cost + linear crossovers from d270 eval raw output."""
import sys
from fractions import Fraction as F
from collections import defaultdict

RAW = sys.argv[1] if len(sys.argv) > 1 else "results.raw"
REF = {
    "row": F(1),
    "prop_node": F(1, 4),
    "prop_entry": F(1, 20),
    "suffix_probe": F(1, 20),
    "draw": F(3, 20),
    "byte": F(1, 65536),
    "round": F(2),
    "step": F(8),
}
FAMILIES = ["edit", "code", "reason", "prose"]
COMPAT = ["ord", "suffix", "k2", "k3", "tc2", "tc3"]
ALLARMS = COMPAT + ["tree4", "tree8", "tree16"]
ROWCLASS = {1: ["ord"], 3: ["k2", "tc2"], 4: ["suffix", "k3", "tc3"]}

rows = {}
rejects = []
lines = open(RAW).read().splitlines()
hdr = None
for l in lines:
    if l.startswith("CSV fam,"):
        hdr = l[4:].split(",")
        continue
    if l.startswith("CSV "):
        vals = l[4:].split(",")
        d = dict(zip(hdr, vals))
        rows[(d["fam"], d["arm"])] = {k: (int(v, 16) if k == "stream_digest" else int(v))
                                      for k, v in d.items() if k not in ("fam", "arm")}
    elif l.startswith("REJECT "):
        rejects.append(l)

def counts(d):
    return {
        "row": d["rows"],
        "prop_node": d["prop_nodes"],
        "prop_entry": d["prop_entries"],
        "suffix_probe": d["suffix_probes"],
        "draw": d["tdraws"] + d["acc_draws"] + d["resid_draws"] + d["bonus_draws"] + d["prop_draws"],
        "byte": d["journal_bytes"] + (d["ring_restore_rows"] + d["rescatter_rows"]) * 21120
                + d["comp_bytes"] + d["mask_bytes"] + d["plan_bytes"] + d["gate_bytes"]
                + d["packet_bytes"] + d["q_bytes"],
        "round": d["r_gate"] + d["r_plan"] + d["r_prop"] + d["r_verify"],
        "step": d["steps"],
    }

def cost(c, weights=REF):
    return sum((weights[k] * c[k] for k in weights), F(0))

def per_commit(d, weights=REF):
    c = counts(d)
    return cost(c, weights) / d["commits"]

def solve_w(dc, dw, metric):
    """exact w_metric where candidate dc ties winner dw (other weights at REF)."""
    cc, cw = counts(dc), counts(dw)
    nc, nw = dc["commits"], dw["commits"]
    def oth(c, wts):
        return cost(c, wts) - REF[metric] * c[metric]
    a = oth(cw, REF) / nw
    b = oth(cc, REF) / nc
    den = F(cc[metric], nc) - F(cw[metric], nw)
    if den == 0:
        return None, a - b
    return (a - b) / den, None

def fmtw(x):
    if x is None:
        return "parallel"
    return f"{float(x):+.4f}"

out = []
P = out.append
P("\n===== PER-COMMIT COST (reference row-units; exact Fractions -> decimal) =====")
P("weights: " + " ".join(f"{k}={v}" for k, v in REF.items()))
P("fam arm tasks commits rows/c unu/c step/c rnd/c draws/c bytes/c cost/c "
  "ref-total-c/commit")
for fam in FAMILIES:
    for arm in ALLARMS:
        d = rows[(fam, arm)]
        c = counts(d)
        n = d["commits"]
        P(f"COST {fam} {arm} tasks={d['tasks_done']} commits={n} "
          f"rows={float(F(c['row'], n)):.4f} unused={float(F(d['unused'], n)):.4f} "
          f"steps={float(F(c['step'], n)):.4f} rounds={float(F(c['round'], n)):.4f} "
          f"draws={float(F(c['draw'], n)):.4f} bytes={float(F(c['byte'], n)):.1f} "
          f"costc={float(per_commit(d)):.4f} refcost={float(cost(c)):.1f}")

P("\n===== EQUAL-ROW-CLASS WINNER + EXACT CROSSOVER (w_step, w_prop_node, w_row) =====")
for fam in FAMILIES:
    for R, arms in ROWCLASS.items():
        if len(arms) == 1:
            win = arms[0]
            d = rows[(fam, win)]
            P(f"CLASS {fam} R={R} winner={win} costc={float(per_commit(d)):.4f} "
              f"tasks={d['tasks_done']} commits={d['commits']}")
            continue
        win = min(arms, key=lambda a: per_commit(rows[(fam, a)]))
        dw = rows[(fam, win)]
        P(f"CLASS {fam} R={R} winner={win} costc={float(per_commit(dw)):.4f} "
          f"tasks={dw['tasks_done']} commits={dw['commits']}")
        for a in arms:
            if a == win:
                continue
            da = rows[(fam, a)]
            ws, ms = solve_w(da, dw, "step")
            wp, mp = solve_w(da, dw, "prop_node")
            wr, mr = solve_w(da, dw, "row")
            P(f"CROSS {fam} R={R} {a}_vs_{win} costc={float(per_commit(da)):.4f} "
              f"d={float(per_commit(da)-per_commit(dw)):+.4f} "
              f"w_step*={fmtw(ws)} w_prop*={fmtw(wp)} w_row*={fmtw(wr)}")

P("\n===== GLOBAL STRONGEST COMPATIBLE EQUAL-WORK (W=1024 rows) =====")
for fam in FAMILIES:
    win = min(COMPAT, key=lambda a: per_commit(rows[(fam, a)]))
    dw = rows[(fam, win)]
    P(f"GLOBAL {fam} winner={win} costc={float(per_commit(dw)):.4f} "
      f"tasks={dw['tasks_done']} commits={dw['commits']} "
      f"rows/step={float(F(dw['rows'], dw['steps'])):.3f}")
    for a in COMPAT:
        if a == win:
            continue
        da = rows[(fam, a)]
        ws, _ = solve_w(da, dw, "step")
        wp, _ = solve_w(da, dw, "prop_node")
        wr, _ = solve_w(da, dw, "row")
        P(f"CROSSALL {fam} {a}_vs_{win} costc={float(per_commit(da)):.4f} "
          f"tasks={da['tasks_done']} commits={da['commits']} "
          f"w_step*={fmtw(ws)} w_prop*={fmtw(wp)} w_row*={fmtw(wr)}")

P("\n===== REFUSED BRANCH STRUCTURES (tree best2) vs compatible equal-work =====")
for fam in FAMILIES:
    w4 = min(ROWCLASS[4], key=lambda a: per_commit(rows[(fam, a)]))
    for a in ["tree4", "tree8", "tree16"]:
        d = rows[(fam, a)]
        ws, _ = solve_w(d, rows[(fam, w4)], "step")
        nom = {"tree4": 4, "tree8": 8, "tree16": 16}[a]
        P(f"TREE {fam} {a} R={nom} rows={d['rows']} "
          f"visited={d['visited']} unused={d['unused']} commits={d['commits']} "
          f"tasks={d['tasks_done']} costc={float(per_commit(d)):.4f} "
          f"vs_{w4}={float(per_commit(d)-per_commit(rows[(fam, w4)])):+.4f} "
          f"w_step*={fmtw(ws)} maskB={d['mask_bytes']} rescatter={d['rescatter_rows']} "
          f"V=REFUSE(chain-only + m<=16)")

P("\n===== FAVORABLE / CONTRARY (two-choice vs same-k chain, commits over W rows) =====")
for fam in FAMILIES:
    for c, k, r in [("tc2", "k2", 3), ("tc3", "k3", 4)]:
        dc, dk = rows[(fam, c)], rows[(fam, k)]
        P(f"PAIR {fam} {c}_vs_{k} commits={dc['commits']} vs {dk['commits']} "
          f"delta={dc['commits']-dk['commits']:+d} tasks={dc['tasks_done']} vs {dk['tasks_done']} "
          f"costc={float(per_commit(dc)):.4f} vs {float(per_commit(dk)):.4f}")
P("\n===== ONE EARLY / ONE LATE / ONE BONUS REJECT STEP (probe charges) =====")
for r in rejects:
    P(r)

print("\n".join(out))
