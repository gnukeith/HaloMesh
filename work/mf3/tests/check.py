#!/usr/bin/env python3
"""Verify the repaired consumer against real v1 frames and derived negatives.

Runs the repaired consumer and d90's original validator on the same inputs and
asserts: healthy histories stay clean, every negative history is rejected with
its expected finding, and d90's validator is run as the negative control.
"""
import json
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
CYCLE = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"
D90 = os.path.join(CYCLE, "d90", "validate_frames.py")
V2 = os.path.join(ROOT, "consumer", "validate_frames_v2.py")
FRAMES = os.path.join(ROOT, "frames")
NEG = os.path.join(FRAMES, "neg")
TMP = os.path.join(ROOT, "tmp")

SCENARIOS = {
    "healthy_inline": ("clean", []),
    "healthy_split": ("clean", []),
    "delivery_refused": ("clean", []),
    "cancelled_failed": ("clean", []),
    "combined": ("clean", []),
    "generation_overflow": ("loss", ["generation_overflow"]),
    "invalid_census": ("loss", ["producer_drop"]),
    "producer_loss": ("errors", ["missing_terminal"]),
    "delivery_overreport": ("errors", ["delivery_overreport"]),
    "producer_loss_stream": ("not_clean", []),
}


def run_v2(path, snapshot=None):
    report = os.path.join(TMP, "report.json")
    cmd = [sys.executable, V2, path, "--json", report]
    if snapshot:
        cmd += ["--final-snapshot", snapshot]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    with open(report) as fh:
        data = json.load(fh)
    return proc.returncode, data


def run_d90(path):
    proc = subprocess.run([sys.executable, D90, path], capture_output=True, text=True)
    return proc.returncode


def verdict_ok(want, got):
    return got == want if want != "not_clean" else got != "clean"


def main():
    failures = []
    rows = []

    for name, (want_verdict, want_codes) in SCENARIOS.items():
        path = os.path.join(FRAMES, name + ".jsonl")
        snap = os.path.join(FRAMES, name + ".final.json")
        rc, data = run_v2(path, snap)
        codes = {f["code"] for f in data["findings"]}
        d90_rc = run_d90(path)
        missing = [c for c in want_codes if c not in codes]
        ok = verdict_ok(want_verdict, data["verdict"]) and not missing
        if not ok:
            failures.append(f"{name}: verdict {data['verdict']} (want {want_verdict}), "
                            f"missing codes {missing}")
        rows.append({"case": name, "kind": "producer", "want": want_verdict,
                     "verdict": data["verdict"], "exit": rc,
                     "errors": data["validation_errors"], "losses": data["loss_findings"],
                     "gaps": data["gaps"], "d90_exit": d90_rc, "ok": ok})

    with open(os.path.join(NEG, "manifest.json")) as fh:
        manifest = json.load(fh)

    d90_missed = 0
    for item in manifest:
        path = item["file"]
        rc, data = run_v2(path)
        codes = {f["code"] for f in data["findings"]}
        d90_rc = run_d90(path)
        missing = [c for c in item["expect_codes"] if c not in codes]
        ok = data["verdict"] != "clean" and not missing
        if not ok:
            failures.append(f"{item['case']}: verdict {data['verdict']}, missing codes {missing}")
        if item["discriminating"] and d90_rc == 0:
            d90_missed += 1
        rows.append({"case": item["case"], "kind": "negative",
                     "want": "not_clean+" + ",".join(item["expect_codes"]),
                     "verdict": data["verdict"], "exit": rc,
                     "errors": data["validation_errors"], "losses": data["loss_findings"],
                     "gaps": data["gaps"], "d90_exit": d90_rc, "ok": ok,
                     "discriminating": item["discriminating"]})

    if d90_missed < 10:
        failures.append(f"negative control too weak: d90 missed only {d90_missed} discriminating cases")

    with open(os.path.join(ROOT, "results.json"), "w") as fh:
        json.dump({"rows": rows, "failures": failures, "d90_missed": d90_missed}, fh, indent=1)

    width = max(len(r["case"]) for r in rows)
    for r in rows:
        print(f"{r['case']:<{width}}  {r['kind']:<8}  verdict={r['verdict']:<7} "
              f"exit={r['exit']}  err={r['errors']} loss={r['losses']} gap={r['gaps']}  "
              f"d90_exit={r['d90_exit']}  {'ok' if r['ok'] else 'FAIL'}")
    print(f"cases={len(rows)} d90_missed_discriminating={d90_missed}")
    if failures:
        print("FAILURES:")
        for f in failures:
            print("  " + f)
        return 1
    print("all checks passed")
    return 0


if __name__ == "__main__":
    sys.exit(main())