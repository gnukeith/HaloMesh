"""Run the F1 suite: replay cases, negative controls, aggregate gap report, tap binding.

Writes every artifact under out/ and exits non-zero if any control or binding fails.
"""
from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import f1_compare
import f1_mutants
import f1_replay
import f1_tapplan

HERE = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(HERE, "out")

CLAIM = {
    "arm_pair": ["v6", "v4b"],
    "equal_positions": 864,
    "stock_disagreement": {"cold": 165, "cached": 120},
    "source": "cycle compare-v1 events, aggregate facts only",
}


def check(name, verdict, expect):
    ok = verdict["status"] == expect["status"]
    if "rejection" in expect:
        ok = ok and verdict["rejection"] == expect["rejection"]
    if "ordinal" in expect:
        ok = ok and verdict["ordinal"] == expect["ordinal"]
    if "stage" in expect:
        ok = ok and verdict["stage"] == expect["stage"]
    actual = {k: verdict.get(k) for k in ("status", "rejection", "ordinal", "stage",
                                          "stages_differing", "compared_ordinals")}
    return {"name": name, "expected": expect, "actual": actual, "pass": bool(ok)}


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def main():
    os.makedirs(OUT, exist_ok=True)
    results, verdicts = [], {}
    for case in f1_replay.cases():
        v = f1_compare.compare(case["a"], case["b"], mode=case["a"]["mode"])
        verdicts[case["name"]] = v
        results.append(check(case["name"], v, case["expect"]))

    agg = f1_compare.aggregate_intake(CLAIM)
    verdicts["aggregate_facts"] = agg
    results.append(check("aggregate_facts", agg,
                         {"status": "REJECTED", "rejection": "MISSING_DATA"}))

    cases = {c["name"]: c for c in f1_replay.cases()}
    pair = cases["cold_165_target"]
    ra = next(r for r in pair["a"]["events"]
              if r["kind"] == "target_commit" and r["ordinal"] == 10)
    ra2 = next(r for r in pair["a"]["events"]
               if r["kind"] == "client_receipt" and r["ordinal"] == 10)
    rb = next(r for r in pair["b"]["events"]
              if r["kind"] == "target_commit" and r["ordinal"] == 10)
    cross = f1_compare.pair_span_ns(ra, rb)
    same = f1_compare.pair_span_ns(ra, ra2)
    results.append({"name": "clock_guard_cross_arm",
                    "expected": {"value": None}, "actual": {"value": cross},
                    "pass": cross is None})
    results.append({"name": "clock_guard_same_domain",
                    "expected": {"value": "int"}, "actual": {"value": same},
                    "pass": type(same) is int})

    results.extend(f1_mutants.run_all())

    for name, v in sorted(verdicts.items()):
        results.append({"name": "no_cause_field:" + name,
                        "expected": {"cause_key": False},
                        "actual": {"cause_key": "cause" in v},
                        "pass": "cause" not in v})

    v_root, w_root, patch = (os.environ.get("HM_F1_REF_V"), os.environ.get("HM_F1_REF_W"),
                             os.environ.get("HM_F1_PATCH"))
    binding = {"status": "SKIPPED", "reason": "HM_F1_REF_V/HM_F1_REF_W/HM_F1_PATCH unset"}
    if v_root and w_root and patch:
        with open(os.path.join(HERE, "tap_plan.json"), encoding="utf-8") as fh:
            plan = json.load(fh)
        binding = {"plan": plan["plan"], "trees": {}, "missing_anchors": []}
        for label, root in (("V", v_root), ("W", w_root)):
            rows = f1_tapplan.bind_tree(root, plan)
            binding["trees"][label] = rows
            binding["missing_anchors"] += ["%s %s %s" % (label, r["file"], r["needle"])
                                           for r in rows if r["status"] != "FOUND"]
        binding["patch"] = {
            "path": os.path.basename(patch),
            "V": f1_tapplan.check_patch(patch, os.path.join(v_root, "runtime/src/forward.cpp")),
            "W": f1_tapplan.check_patch(patch, os.path.join(w_root, "runtime/src/forward.cpp")),
        }
        binding["status"] = "OK"
        results.append({"name": "tap_anchors_bound",
                        "expected": {"missing": 0},
                        "actual": {"missing": len(binding["missing_anchors"])},
                        "pass": not binding["missing_anchors"]})
    else:
        results.append({"name": "tap_anchors_bound", "expected": {"missing": 0},
                        "actual": {"missing": "unbound"}, "pass": False})

    failed = [r["name"] for r in results if not r["pass"]]
    outputs = {
        "verdicts.json": verdicts,
        "controls.json": {"results": results, "failed": failed},
        "gaps.json": {"claim": CLAIM, "verdict": agg},
        "tap_binding.json": binding,
    }
    for name, payload in sorted(outputs.items()):
        with open(os.path.join(OUT, name), "w", encoding="utf-8") as fh:
            json.dump(payload, fh, indent=2, sort_keys=True)
            fh.write("\n")

    sums = []
    for base, names in ((HERE, sorted(f for f in os.listdir(HERE) if os.path.isfile(
            os.path.join(HERE, f)))), (OUT, sorted(os.listdir(OUT)))):
        for name in names:
            if name == "SHA256SUMS":
                continue
            path = os.path.join(base, name)
            if not os.path.isfile(path):
                continue
            sums.append("%s  %s" % (sha256_file(path),
                                    os.path.relpath(path, HERE)))
    with open(os.path.join(OUT, "SHA256SUMS"), "w", encoding="utf-8") as fh:
        fh.write("\n".join(sorted(sums)) + "\n")

    print(json.dumps({"controls": len(results), "failed": failed}, indent=2))
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
