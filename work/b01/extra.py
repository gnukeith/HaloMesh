#!/usr/bin/env python3
"""B01 targeted studies: decode-window accounting gap, and tool-continuation
latency against the solo prefill chunk size.

Usage: taskset -c 2 python3 extra.py
"""
from __future__ import annotations

import json
import os
import sys

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import scenarios as S  # noqa: E402
import sim  # noqa: E402
from refport import MS, SEC  # noqa: E402
from run import table  # noqa: E402

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "out")


def study_accounting():
    """d57 section 5: pure decode after a mixed step does not record, because
    begin_step is only called inside the Some(cold) branch and record_if_active
    compares against a stale step id."""
    rows = []
    for cost_name in ("src_default", "src_spec", "src_default_k3"):
        for fix in (False, True):
            cost = S.MODELS[cost_name]
            for arm_name in ("reference", "ffdc"):
                arm = sim.ReferenceArm() if arm_name == "reference" else sim.FFDC()
                s = sim.Sim(arm, cost, S.eight_cold_simultaneous(),
                            pin_ema=sim.pinned_ema_for(cost), max_steps=600_000,
                            unlatch_solo=(arm_name == "ffdc"),
                            record_accounting_fix=fix)
                s.run()
                o = sim.summarise(s)
                rows.append({
                    "cost": cost_name, "fix": fix, "arm": arm_name,
                    "late": o["late_replacements"],
                    "min10s": o["min_worst_10s_tokens"],
                    "last_cold_s": round(max(
                        (x["prefill_done_s"] for x in o["streams"]
                         if x["prefill_done_s"] is not None), default=0), 1),
                    "steps": o["steps"],
                })
    table(rows, ["cost", "fix", "arm", "late", "min10s", "last_cold_s", "steps"],
          "H. decode-window accounting gap: record_if_active vs always record")


def study_tool_latency():
    """A single solo prefill step is the floor on tool-continuation latency,
    because a step is the preemption granularity."""
    rows = []
    cost = S.MODELS["src_default_k3"]
    for solo in (8_192, 4_096, 2_048, 1_024, 512, 256):
        s = sim.Sim(sim.ReferenceArm(), cost,
                    S.eight_cold_with_staggered_tools(n_tools=6,
                                                      tool_every=20 * SEC,
                                                      tool_total=33),
                    pin_ema=sim.pinned_ema_for(cost), max_steps=800_000,
                    solo_prefill_chunk=solo)
        s.run()
        o = sim.summarise(s)
        lat = [x["prefill_done_s"] - x["admitted_s"] for x in o["streams"]
               if x["kind"] == "tool" and x["prefill_done_s"] is not None]
        one_step_ms = (cost.p0_ns + cost.p_ns * solo) / MS
        rows.append({
            "solo_chunk": solo,
            "one_step_ms": round(one_step_ms, 1),
            "max_tool_ms": round(max(lat) * 1000, 1) if lat else None,
            "p50_tool_ms": round(sorted(lat)[len(lat) // 2] * 1000, 1) if lat else None,
            "last_cold_s": round(max(
                (x["prefill_done_s"] for x in o["streams"]
                 if x["prefill_done_s"] is not None), default=0), 1),
            "steps": o["steps"],
        })
    table(rows, ["solo_chunk", "one_step_ms", "max_tool_ms", "p50_tool_ms",
                 "last_cold_s", "steps"],
          "I. tool-continuation latency vs solo prefill chunk (500 ms target)")


def study_accumulation_bound():
    """Feasibility inequality: cold rows/s <= (1 - FLOOR*D/(WINDOW*T)) / r.
    Sweep r and report whether eight concurrent decoders can ever accumulate."""
    rows = []
    for r_us in (1_390, 700, 350, 250, 150, 100, 50):
        for T in (1, 3, 4, 6):
            D = 70_400  # us, source default decode step
            frac = 1.0 - (400.0 * D) / (10_000_000.0 * T)
            rows.append({
                "r_us": r_us, "T": T,
                "floor_ok": "yes" if frac > 0 else "no",
                "cold_rows_s_max": round(frac / (r_us / 1e6), 1) if frac > 0 else 0.0,
                "ctx_s_at_bound": round(409_600 / (frac / (r_us / 1e6)), 1)
                if frac > 0 else None,
                "decoder_life_s": round(8_192 / T * D / 1e6, 1),
                "accumulates": "yes" if frac > 0 and
                (409_600 / (frac / (r_us / 1e6))) < (8_192 / T * D / 1e6)
                else "no",
            })
    table(rows, ["r_us", "T", "floor_ok", "cold_rows_s_max", "ctx_s_at_bound",
                 "decoder_life_s", "accumulates"],
          "J. feasibility inequality sweep (D = 70.4 ms source default)")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    study_accounting()
    study_tool_latency()
    study_accumulation_bound()
