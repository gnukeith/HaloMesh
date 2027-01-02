#!/usr/bin/env python3
"""B01 experiment driver. Writes work/b01/out/results.json and prints tables.

Usage: taskset -c 2 python3 run.py [--quick]
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import refport as R  # noqa: E402
import scenarios as S  # noqa: E402
import sim  # noqa: E402
from refport import MS, SEC, US  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def run_case(arm_name, cost_name, arrivals, *, pin, rho=0.90,
             max_steps=600_000, **kw):
    cost = S.MODELS[cost_name]
    ema = sim.pinned_ema_for(cost) if pin else None
    if arm_name == "reference":
        arm = sim.ReferenceArm()
        unlatch = False
    else:
        arm = sim.FFDC(rho=rho)
        unlatch = True
    s = sim.Sim(arm, cost, arrivals, pin_ema=ema, max_steps=max_steps,
                unlatch_solo=unlatch, **kw)
    s.run()
    out = sim.summarise(s)
    out["pinned_estimate"] = pin
    out["rho"] = rho
    prefill_done = [r["prefill_done_s"] for r in out["streams"]
                    if r["prefill_done_s"] is not None]
    out["last_cold_prefill_s"] = max(prefill_done) if prefill_done else None
    out["first_cold_prefill_s"] = min(prefill_done) if prefill_done else None
    if isinstance(arm, sim.FFDC):
        out["ffdc"] = {
            "heartbeats": arm.heartbeats,
            "floor_charges": arm.floor_charges,
            "floor_infeasible_steps": arm.floor_infeasible_steps,
            "plan_grants": arm.plan_grants,
            "yields": arm.yields,
            "clock_refreshes": arm.clock_refreshes,
            "bank_ns_left": arm.bank_ns,
        }
    # decode-rate ratio actually achieved, relative to a pure-decode schedule
    if out["streams"]:
        out["achieved_tok_s"] = min(
            (r["emitted"] / (r["finished_s"] - r["first_token_s"]))
            for r in out["streams"]
            if r["first_token_s"] and r["finished_s"]
            and r["finished_s"] > r["first_token_s"]) if any(
            r["first_token_s"] and r["finished_s"]
            and r["finished_s"] > r["first_token_s"] for r in out["streams"]) else 0.0
    return out


def table(rows, cols, title):
    w = [max(len(str(c)), *(len(str(r.get(c, ""))) for r in rows)) for c in cols]
    line = "  ".join(c.ljust(x) for c, x in zip(cols, w))
    print("\n== " + title)
    print(line)
    print("  ".join("-" * x for x in w))
    for r in rows:
        print("  ".join(str(r.get(c, "")).ljust(x) for c, x in zip(cols, w)))


def main():
    quick = "--quick" in sys.argv
    os.makedirs(OUT, exist_ok=True)
    results = []

    # ---- A. reference shape cross-check against d57 (pinned source default) ----
    ref_pinned = run_case("reference", "src_default", S.eight_cold_simultaneous(),
                          pin=True)
    results.append({"case": "A_reference_pinned_src_default", **ref_pinned})
    print("A. reference, pinned source-default EMA, 8x cold")
    print("   steps=%d mixed16=%d pure_decode=%d pure_prefill=%d peak_dec=%d"
          % (ref_pinned["steps"],
             ref_pinned["path_counts"].get("dec_fallback-cold-16", 0),
             ref_pinned["path_counts"].get("exec_pure_decode", 0),
             ref_pinned["path_counts"].get("exec_pure_prefill", 0),
             ref_pinned["peak_decoders"]))

    # ---- B. arm comparison across cost models, pinned and evolving ----------
    cases = []
    for cost_name in ("src_default", "arch_band", "src_warm", "src_spec",
                      "src_default_k3", "opt_r150", "rd_small"):
        for pin in (True, False):
            for arm_name in ("reference", "ffdc"):
                cases.append((arm_name, cost_name, pin))
    if quick:
        cases = [c for c in cases if c[1] in ("src_default", "src_spec")]
    for arm_name, cost_name, pin in cases:
        r = run_case(arm_name, cost_name, S.eight_cold_simultaneous(), pin=pin)
        results.append({"case": f"B_{arm_name}_{cost_name}_{'pinned' if pin else 'evolving'}",
                        **r})

    rows = []
    for r in results:
        if not r["case"].startswith("B_"):
            continue
        rows.append({
            "case": r["case"][2:],
            "steps": r["steps"],
            "dur_s": round(r["duration_s"], 1),
            "last_cold_s": round(r["last_cold_prefill_s"], 1)
            if r["last_cold_prefill_s"] else "-",
            "peak_dec": r["peak_decoders"],
            "min10s": r["min_worst_10s_tokens"],
            "p99_ms": round(r["max_p99_gap_ms"], 1),
            "maxgap_ms": round(r["max_gap_ms"], 1),
            "late": r["late_replacements"],
            "leases": r["leases_held"],
        })
    table(rows, ["case", "steps", "dur_s", "last_cold_s", "peak_dec", "min10s",
                 "p99_ms", "maxgap_ms", "late", "leases"],
          "B. eight simultaneous cold 409,600 contexts")

    # ---- C. rho frontier: cold finish vs achieved decode protection --------
    # src_default is the regime where the floor is unachievable (T=1, D=70.4 ms),
    # so rho actually binds.
    frontier = []
    for rho in (0.50, 0.60, 0.70, 0.74, 0.80, 0.90, 0.95):
        r = run_case("ffdc", "src_default", S.eight_cold_simultaneous(),
                     pin=True, rho=rho)
        frontier.append({
            "rho": rho,
            "last_cold_s": round(r["last_cold_prefill_s"], 1),
            "min10s": r["min_worst_10s_tokens"],
            "peak_dec": r["peak_decoders"],
            "p99_ms": round(r["max_p99_gap_ms"], 1),
            "floor_infeasible_steps": r["ffdc"]["floor_infeasible_steps"],
        })
        results.append({"case": f"C_rho_{rho}", **r})
    ref_d = next(r for r in results if r["case"] == "B_reference_src_default_pinned")
    frontier.append({"rho": "reference",
                     "last_cold_s": round(ref_d["last_cold_prefill_s"], 1),
                     "min10s": ref_d["min_worst_10s_tokens"],
                     "peak_dec": ref_d["peak_decoders"],
                     "p99_ms": round(ref_d["max_p99_gap_ms"], 1),
                     "floor_infeasible_steps": "-"})
    table(frontier, ["rho", "last_cold_s", "min10s", "peak_dec", "p99_ms",
                     "floor_infeasible_steps"],
          "C. FFDC rho frontier (src_default_k3, pinned) vs reference")

    # ---- D. adverse arrivals / staggered tools / cancellation --------------
    adv = []
    for label, arr in (("warm8+cold8", S.eight_cold_plus_eight_warm()),
                       ("cold8+tools", S.eight_cold_with_staggered_tools()),
                       ("cold8+cancels", S.eight_cold_with_cancels())):
        for arm_name in ("reference", "ffdc"):
            r = run_case(arm_name, "src_default_k3", arr, pin=True,
                         max_steps=1_500_000)
            adv.append({
                "case": f"{label}/{arm_name}",
                "steps": r["steps"],
                "dur_s": round(r["duration_s"], 1),
                "last_cold_s": round(r["last_cold_prefill_s"], 1)
                if r["last_cold_prefill_s"] else "-",
                "peak_dec": r["peak_decoders"],
                "min10s": r["min_worst_10s_tokens"],
                "min10s_run": r["min_worst_10s_running"],
                "p99_ms": round(r["max_p99_gap_ms"], 1),
                "maxgap_ms": round(r["max_gap_ms"], 1),
                "late": r["late_replacements"],
                "leases": r["leases_held"],
                "leaks": r["lease_leaks"],
                "cancelled": sum(1 for s in r["streams"] if s["cancelled"]),
            })
            results.append({"case": f"D_{label}_{arm_name}", **r})
    table(adv, ["case", "steps", "dur_s", "last_cold_s", "peak_dec", "min10s",
                "min10s_run", "p99_ms", "maxgap_ms", "late", "leases",
                "leaks", "cancelled"],
          "D. adverse arrivals, staggered tool returns, cancellation")

    # ---- E. tool-continuation latency vs the 1,024-token preemption threshold
    tool = []
    for tool_total in (33, 1_000, 1_024, 4_096):
        for arm_name in ("reference", "ffdc"):
            r = run_case(arm_name, "src_default_k3",
                         S.eight_cold_with_staggered_tools(
                             n_tools=6, tool_every=20 * SEC, tool_total=tool_total),
                         pin=True)
            lat = [s["prefill_done_s"] - s["admitted_s"] for s in r["streams"]
                   if s["kind"] == "tool" and s["prefill_done_s"] is not None]
            tool.append({"tool_total": tool_total, "arm": arm_name,
                         "arrivals": len(lat),
                         "max_ms": round(max(lat) * 1000, 1) if lat else None,
                         "p50_ms": round(sorted(lat)[len(lat) // 2] * 1000, 1)
                         if lat else None,
                         "min10s": r["min_worst_10s_tokens"],
                         "last_cold_s": round(r["last_cold_prefill_s"], 1)
                         if r["last_cold_prefill_s"] else "-"})
            results.append({"case": f"E_tool{tool_total}_{arm_name}", **r})
    table(tool, ["tool_total", "arm", "arrivals", "max_ms", "p50_ms", "min10s",
                 "last_cold_s"],
          "E. tool-continuation latency (arrival -> prefill done), 500 ms target")

    # ---- F. decode-window accounting gap (d57 section 5) -------------------
    acc = []
    for fix in (False, True):
        for arm_name in ("reference", "ffdc"):
            cost = S.MODELS["src_spec"]
            arm = (sim.ReferenceArm() if arm_name == "reference"
                   else sim.FFDC())
            s = sim.Sim(arm, cost, S.eight_cold_simultaneous(),
                        pin_ema=sim.pinned_ema_for(cost), max_steps=600_000,
                        unlatch_solo=(arm_name == "ffdc"),
                        record_accounting_fix=fix)
            s.run()
            o = sim.summarise(s)
            acc.append({"accounting_fix": fix, "arm": arm_name,
                        "late_replacements": o["late_replacements"],
                        "min10s": o["min_worst_10s_tokens"],
                        "last_cold_s": round(max(
                            (x["prefill_done_s"] for x in o["streams"]
                             if x["prefill_done_s"] is not None), default=0), 1),
                        "steps": o["steps"]})
            results.append({"case": f"F_acct{int(fix)}_{arm_name}", **o})
    table(acc, ["accounting_fix", "arm", "late_replacements", "min10s",
                "last_cold_s", "steps"],
          "F. decode-window accounting gap (record_if_active vs always record)")

    # ---- G. rho frontier extension ----------------------------------------
    front2 = []
    for rho in (0.90, 0.95, 0.98, 0.99, 1.00):
        r = run_case("ffdc", "src_default", S.eight_cold_simultaneous(),
                     pin=True, rho=rho)
        front2.append({"rho": rho,
                       "last_cold_s": round(r["last_cold_prefill_s"], 1),
                       "min10s": r["min_worst_10s_tokens"],
                       "peak_dec": r["peak_decoders"],
                       "p99_ms": round(r["max_p99_gap_ms"], 1)})
        results.append({"case": f"G_rho_{rho}", **r})
    front2.append({"rho": "reference",
                   "last_cold_s": round(ref_d["last_cold_prefill_s"], 1),
                   "min10s": ref_d["min_worst_10s_tokens"],
                   "peak_dec": ref_d["peak_decoders"],
                   "p99_ms": round(ref_d["max_p99_gap_ms"], 1)})
    table(front2, ["rho", "last_cold_s", "min10s", "peak_dec", "p99_ms"],
          "G. FFDC rho frontier, high end (src_default, pinned) vs reference")

    with open(os.path.join(OUT, "results.json"), "w") as fh:
        json.dump(results, fh, indent=1, sort_keys=True)
    print("\nwrote", os.path.join(OUT, "results.json"), len(results), "cases")


if __name__ == "__main__":
    main()
