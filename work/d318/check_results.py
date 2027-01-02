#!/usr/bin/env python3
"""Aggregate D318 run assertions and write out/run_summary.json/txt."""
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


# ---- D318 harness ----------------------------------------------------------
h = json.loads((OUT / "cases.json").read_bytes())
need("harness_all_pass", h["failures"] == [] and h["passed"] == h["total"],
     h["failures"])
need("harness_count", h["total"] >= 32, h["total"])
need("valid_y12_eligible", h["results"]["valid_y12"]["eligible"] is True)
need("valid_c13_eligible", h["results"]["valid_c13"]["eligible"] is True)
need("recovery_eligible", h["results"]["recovery"]["eligible"] is True)
need("invalid_trials_zero_scoring",
     len(h["results"]["invalid_trials"]) == 10
     and all(x["gate"] == "trial_identity" and x["score_s"] == 0.0
             and x["root_created"] is False
             for x in h["results"]["invalid_trials"]),
     h["results"]["invalid_trials"])
summary["harness"] = {
    "passed": h["passed"], "total": h["total"], "wall_s": h["wall_s"],
    "failures": h["failures"],
    "valid_y12_digest": h["results"]["valid_y12"]["trial_identity_digest"],
    "valid_c13_digest": h["results"]["valid_c13"]["trial_identity_digest"],
    "recovery_digest": h["results"]["recovery"]["trial_identity_digest"],
    "repeated_workload_digest": h["results"]["valid_y12"]["workload_digest"],
    "invalid_count": len(h["results"]["invalid_trials"]),
    "cross_arm": h["results"]["cross_arm_and_stale"],
    "wrong_reference": h["results"]["wrong_reference"],
}

# ---- Original vs D318 patched MD7 15-case suite ----------------------------
orig = json.loads((OUT / "suite_orig" / "cases.json").read_bytes())
patch = json.loads((OUT / "suite_patch" / "cases.json").read_bytes())
orig_s = [scrub(c) for c in orig]
patch_s = [scrub(c) for c in patch]
need("suite_counts", len(orig) == 15 and len(patch) == 15,
     (len(orig), len(patch)))
need("suite_decisions_equal", orig_s == patch_s,
     [(a["case"], b["case"]) for a, b in zip(orig_s, patch_s) if a != b][:4])
orig_entries = [(c["case"], c["entry"]["per_stream_floor_min"])
                for c in orig if c["entry"]]
patch_entries = [(c["case"], c["entry"]["per_stream_floor_min"])
                 for c in patch if c["entry"]]
need("suite_entries_equal_1122",
     orig_entries == patch_entries and [x[1] for x in patch_entries] == [1122, 1122],
     patch_entries)
summary["suite_compare"] = {
    "orig_cases": len(orig), "patch_cases": len(patch),
    "decisions_equal": orig_s == patch_s,
    "entries": patch_entries,
    "patch_expectation_failures": [c["case"] for c in patch
                                   if (c["expect"] == "eligible") != c["eligible"]],
}

# ---- D286 joined-identity harness against D318 patched copy ----------------
d286 = json.loads((OUT / "d286_compat" / "out" / "cases.json").read_bytes())
need("d286_compat_42",
     d286["failures"] == [] and d286["passed"] == d286["total"]
     and d286["total"] == 42,
     (d286["passed"], d286["total"], d286["failures"]))
summary["d286_compat"] = {
    "passed": d286["passed"], "total": d286["total"], "wall_s": d286["wall_s"],
    "m11_first": d286["results"]["m11_arm_swap"]["joined"]["first_mismatch"],
    "e1_eligible": d286["results"]["e1_valid"]["joined"]["eligible"],
    "e4_eligible": d286["results"]["recovery"]["e4_joined"]["eligible"],
}

# ---- Patch apply check -----------------------------------------------------
pc = (OUT / "patch_check" / "patch_check.txt").read_text()
need("patch_fuzz0_matches", "PATCH_APPLY_OK" in pc and "HASH_MATCH" in pc, pc)
summary["patch_check"] = pc.strip().splitlines()

summary["failures"] = fails
(OUT / "run_summary.json").write_text(
    json.dumps(summary, indent=2, sort_keys=True) + "\n")
lines = [
    "D318 full run: failures=%s" % (fails or "none"),
    "D318 harness: %d/%d wall=%.3fs digests y12=%s c13=%s rec=%s"
    % (h["passed"], h["total"], h["wall_s"],
       summary["harness"]["valid_y12_digest"][:16],
       summary["harness"]["valid_c13_digest"][:16],
       summary["harness"]["recovery_digest"][:16]),
    "MD7 suite: decisions_equal=%s entries=%s" % (
        summary["suite_compare"]["decisions_equal"],
        summary["suite_compare"]["entries"]),
    "D286 compat: %d/%d wall=%.3fs" % (
        d286["passed"], d286["total"], d286["wall_s"]),
    "patch_check: %s" % " ".join(summary["patch_check"]),
]
(OUT / "summary.txt").write_text("\n".join(lines) + "\n")
print("\n".join(lines))
if fails:
    raise SystemExit(1)
