#!/usr/bin/env python3
"""Aggregate D286 run assertions and write out/run_summary.txt."""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
CYCLE = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
Q = CYCLE / "compare-v1"
OUT = HERE / "out"
fails = []
summary = {}


def need(name, cond, detail=""):
    if not cond:
        fails.append("%s: %s" % (name, detail))


def scrub(case):
    out = dict(case)
    out.pop("observer_seconds", None)
    out.pop("score_seconds", None)
    return out


# ---- D271 red reproduction ------------------------------------------------
d271_dir = OUT / "d271_repro" / "out"
d271_rc = int((OUT / "d271_repro" / "rc.txt").read_text().strip())
d271 = json.loads((d271_dir / "cases.json").read_bytes())
m11 = d271["extra_results"]["M11_attempt_replay_across_arms"]
need("d271_exit_1", d271_rc == 1, d271_rc)
need("d271_m11_only_failure",
     len(d271["expectation_failures"]) == 1
     and "M11 receipt arm swap accepted" in d271["expectation_failures"][0],
     d271["expectation_failures"])
need("d271_m11_unhandled",
     m11["disposition"] == "UNHANDLED_RECEIPT_ARM_DISAGREEMENT"
     and m11["sealed_md4_arm"] == "y12" and m11["receipt_arm"] == "c13"
     and m11["receipt_swap_result"]["eligible"] is True
     and m11["md4_replay_other_arm"]["rejected"] is True
     and m11["md4_replay_other_arm"]["gates"] == ["recipe_binding"], m11)
need("d271_19_cases", len(d271["cases"]) == 19, len(d271["cases"]))
e17 = [c for c in d271["cases"] if c["case"].startswith("D271_E1")][0]
e47 = [c for c in d271["cases"] if c["case"].startswith("D271_E4")][0]
need("d271_e1_e4_eligible", e17["eligible"] and e47["eligible"])
summary["d271_red"] = {
    "exit": d271_rc, "cases": len(d271["cases"]),
    "expectation_failures": d271["expectation_failures"],
    "m11_disposition": m11["disposition"],
    "m11_receipt_usable": m11["receipt_swap_result"],
    "m11_md4_replay": m11["md4_replay_other_arm"],
}

# ---- Original vs D286 patched MD7 15-case suite ----------------------------
orig = json.loads((OUT / "suite_orig" / "cases.json").read_bytes())
patch = json.loads((OUT / "suite_patch" / "cases.json").read_bytes())
orig_s = [scrub(c) for c in orig]
patch_s = [scrub(c) for c in patch]
need("suite_counts", len(orig) == 15 and len(patch) == 15, (len(orig), len(patch)))
need("suite_decisions_equal", orig_s == patch_s,
     [(a["case"], b["case"]) for a, b in zip(orig_s, patch_s) if a != b][:4])
patch_entries = [(c["case"], c["entry"]["per_stream_floor_min"])
                 for c in patch if c["entry"]]
orig_entries = [(c["case"], c["entry"]["per_stream_floor_min"])
                for c in orig if c["entry"]]
need("suite_entries_equal_1122",
     orig_entries == patch_entries
     and [x[1] for x in patch_entries] == [1122, 1122], patch_entries)
summary["suite_compare"] = {
    "orig_cases": len(orig), "patch_cases": len(patch),
    "decisions_equal": orig_s == patch_s,
    "entries": patch_entries,
    "patch_expect_failures": [c["case"] for c in patch
                              if (c["expect"] == "eligible") != c["eligible"]],
}

# ---- D261 exact-boundary source check -------------------------------------
new_d261 = json.loads((OUT / "d261_check" / "results.json").read_bytes())
old_d261 = json.loads((Q / "d261" / "results.json").read_bytes())
need("d261_results_equal", new_d261 == old_d261,
     [k for k in set(new_d261) | set(old_d261)
      if new_d261.get(k) != old_d261.get(k)])
ex = new_d261["oracle_exhaustive"]
need("d261_oracle_exhaustive_zero_mismatch",
     ex["worst_window_mismatches"] == 0 and ex["d133_mismatches"] == 0, ex)
dg = new_d261["derived_gate"]
need("d261_derived_gate_positive",
     dg["patched_accepted"] is True and dg["patched_worst"] == 1122, dg)
sc = new_d261.get("suite_compare", {})
need("d261_suite_compare_equal",
     sc.get("decisions_equal") is True and sc.get("orig_entries") == sc.get("patch_entries"),
     sc)
summary["d261_check"] = {
    "results_equal_to_pinned_d261": new_d261 == old_d261,
    "oracle_exhaustive": ex,
    "derived_gate": dg,
    "suite_compare": sc,
    "vectors_patched_accept": {
        k: v["patched_accept"] for k, v in new_d261["vectors"].items()},
}

# ---- D280 unchanged test ---------------------------------------------------
d280_summary = (OUT / "d280" / "summary.txt").read_text()
need("d280_51_of_51", "CHECKS 51/51 passed" in d280_summary,
     d280_summary.splitlines()[-2:] if d280_summary else "empty")
summary["d280"] = {"checks_51_51": "CHECKS 51/51 passed" in d280_summary}

# ---- D286 additive joined-identity harness --------------------------------
h = json.loads((OUT / "cases.json").read_bytes())
need("harness_all_pass", h["failures"] == [] and h["passed"] == h["total"],
     h["failures"])
need("harness_total_42", h["total"] == 42, h["total"])
need("harness_m11_arm",
     h["results"]["m11_arm_swap"]["joined"]["first_mismatch"] == "arm"
     and h["results"]["m11_arm_swap"]["joined"]["eligible"] is False, h)
summary["harness"] = {
    "passed": h["passed"], "total": h["total"], "wall_s": h["wall_s"],
    "failures": h["failures"],
    "m11": h["results"]["m11_arm_swap"],
    "same_arm_diff_attempt": {
        k: h["results"]["same_arm_diff_attempt"][k]
        for k in ("b_against_a", "a_against_b")},
    "swapped_roles": h["results"]["swapped_roles"],
    "replayed_close": h["results"]["replayed_close"],
    "stale_metadata": {k: (v if k != "stale_profile" else {
        "eligible": v["eligible"], "first_mismatch": v["first_mismatch"],
        "detail": v["detail"], "mismatch_fields": v["mismatch_fields"]})
        for k, v in h["results"]["stale_metadata"].items()},
    "recovery": {
        "e2_first": h["results"]["recovery"]["e2_first"],
        "e3_first": h["results"]["recovery"]["e3_first"],
        "e3_replay": h["results"]["recovery"]["e3_replay"],
        "e4_first": h["results"]["recovery"]["e4_joined"]["first_mismatch"],
        "e4_eligible": h["results"]["recovery"]["e4_joined"]["eligible"],
        "stale_epoch": {k: h["results"]["recovery"]["stale_epoch"][k] for k in
                        ("eligible", "first_mismatch", "detail")},
        "stale_previous_cut": h["results"]["recovery"]["stale_previous_cut"],
    },
    "e1_pair_order_bal": h["results"]["e1_valid"]["sealed"]["order_balance"],
}

# ---- patch apply check -----------------------------------------------------
pc = (OUT / "patch_check" / "patch_check.txt").read_text()
need("patch_fuzz0_matches", "PATCH_APPLY_OK" in pc and "HASH_MATCH" in pc, pc)
summary["patch_check"] = pc.strip().splitlines()

summary["failures"] = fails
(OUT / "run_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n")
lines = ["D286 full run: failures=%s" % (fails or "none"),
         "D271 red: %s" % json.dumps(summary["d271_red"], sort_keys=True)[:260],
         "suite: decisions_equal=%s entries=%s" % (
             summary["suite_compare"]["decisions_equal"],
             summary["suite_compare"]["entries"]),
         "d261: results_equal=%s oracle=%s derived=(%s,%s) suite_equal=%s" % (
             summary["d261_check"]["results_equal_to_pinned_d261"],
             summary["d261_check"]["oracle_exhaustive"],
             summary["d261_check"]["derived_gate"]["patched_accepted"],
             summary["d261_check"]["derived_gate"]["patched_worst"],
             summary["d261_check"]["suite_compare"].get("decisions_equal")),
         "d280: %s" % summary["d280"],
         "harness: %d/%d in %.3fs" % (h["passed"], h["total"], h["wall_s"]),
         "m11 joined: first=%s detail=%s" % (
             summary["harness"]["m11"]["joined"]["first_mismatch"],
             summary["harness"]["m11"]["joined"]["detail"]),
         "patch: %s" % "; ".join(summary["patch_check"])]
(OUT / "run_summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
raise SystemExit(1 if fails else 0)
