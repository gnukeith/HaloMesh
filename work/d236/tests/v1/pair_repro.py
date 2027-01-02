#!/usr/bin/env python3
"""d194 paired repro: D140's own 8 modes and 65 controls, base reader vs v4.

D140's harness (tests/account.py, an unmodified copy of compare-v1/d140/account.py)
is imported and run as-is: its own assertions still judge the BASE reader
(mf3 validate_frames_v2.py). This driver only adds a second run of the repaired
reader (validate_frames_v4.py) on the identical bytes, so every difference is
attributable to the reader and nothing else.

Contract under test:
- verdict describes telemetry validity only: errors > loss > clean;
- UNKNOWN accounting never becomes zero and blocks performance eligibility;
- clean telemetry is never reported as task success (`task_success` is null).

usage: pair_repro.py BUILD_DIR CYCLE_DIR
Writes results_paired.json next to this script and a table on stdout.
"""
import importlib.util
import json
import pathlib
import shutil
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent.parent
V4 = ROOT / "consumer" / "validate_frames_v5.py"


def load_account(out_dir):
    """Import a copy of d140's account.py so its outputs land in out_dir."""
    dst = out_dir / "account_pair.py"
    shutil.copyfile(HERE / "account.py", dst)
    spec = importlib.util.spec_from_file_location("account_pair", dst)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def v4_report(capture, final, report_path):
    p = subprocess.run([sys.executable, str(V4), str(capture), "--final-snapshot",
                        str(final), "--json", str(report_path)],
                       capture_output=True, text=True, timeout=120)
    data = json.loads(pathlib.Path(report_path).read_text())
    return p.returncode, data


def main():
    if len(sys.argv) != 3:
        print("usage: pair_repro.py BUILD_DIR CYCLE_DIR", file=sys.stderr)
        return 2
    build = pathlib.Path(sys.argv[1]).resolve()
    cycle = pathlib.Path(sys.argv[2]).resolve()
    out_dir = ROOT / "out"
    account = load_account(out_dir)

    mode_v4 = {}
    orig_run_consumer = account.run_consumer

    def run_consumer(v2, d):
        rc, report = orig_run_consumer(v2, d)
        rc4, rep4 = v4_report(d / "capture", d / "final", d / "consumer_v4.json")
        mode_v4[d.name] = {"exit": rc4, "report": rep4}
        return rc, report

    account.run_consumer = run_consumer

    orig_run_mutation = account.run_mutation

    def run_mutation(v2, d90, build_, tag, frames, snapshot, mutations, expect_clean):
        base = orig_run_mutation(v2, d90, build_, tag, frames, snapshot, mutations,
                                 expect_clean)
        d = build_ / "mutations" / tag
        rc4, rep4 = v4_report(d / "capture", d / "final", d / "report_v4.json")
        acc4 = next(iter(rep4["accounting"].values())) if rep4["accounting"] else {}
        base["v4"] = {
            "verdict": rep4["verdict"],
            "capture_validity": rep4["capture_validity"],
            "task_success": rep4["task_success"],
            "exit": rc4,
            "errors": rep4["validation_errors"],
            "losses": rep4["loss_findings"],
            "unknowns": rep4["unknown_findings"],
            "codes": sorted({f["code"] for f in rep4["findings"]}),
            "performance_eligible": rep4["eligibility"]["performance_eligible"],
            "block_codes": [b["code"] for b in rep4["eligibility"]["block_reasons"]],
            "unknown_records": acc4.get("unknown_records"),
            "accounting_complete": acc4.get("accounting_complete"),
            "committed_run_total": acc4.get("committed_tokens_run_total"),
            "unattributed_unknown": acc4.get("unattributed_commits_unknown"),
        }
        return base

    account.run_mutation = run_mutation

    rc = account.main()

    results = json.loads((out_dir / "results.json").read_text())
    failures = []
    # The base side must still reproduce D140's own evidence exactly. If its
    # assertions fail, the pairing says nothing about the reader change, so the
    # whole repro fails instead of reporting a reader difference.
    if rc != 0 or results["failures"]:
        failures.append(f"base harness did not reproduce d140: exit={rc} "
                        f"own_failures={len(results['failures'])}")

    # --- positives -----------------------------------------------------------
    positives = {}
    for mode in ("normal", "split", "reuse"):
        r = mode_v4[mode]["report"]
        ok = (mode_v4[mode]["exit"] == 0 and r["verdict"] == "clean"
              and r["capture_validity"] == "valid"
              and r["eligibility"]["performance_eligible"]
              and r["unknown_findings"] == 0 and r["task_success"] is None)
        positives[mode] = {"verdict": r["verdict"], "exit": mode_v4[mode]["exit"],
                           "eligible": r["eligibility"]["performance_eligible"], "ok": ok}
        if not ok:
            failures.append(f"positive {mode} not retained: {r['verdict']} "
                            f"eligible={r['eligibility']['performance_eligible']}")

    # --- modes ---------------------------------------------------------------
    mode_rows = []
    for m in results["modes"]:
        name = m["mode"]
        r4 = mode_v4[name]["report"]
        acc4 = next(iter(r4["accounting"].values()))
        if r4["task_success"] is not None:
            failures.append(f"{name}: task_success must stay unknown (null)")
        mode_rows.append({
            "mode": name, "class": m["class"],
            "base_verdict": m["consumer"]["verdict"],
            "v4_verdict": r4["verdict"],
            "v4_capture_validity": r4["capture_validity"],
            "v4_task_success": r4["task_success"],
            "v4_exit": mode_v4[name]["exit"],
            "v4_eligible": r4["eligibility"]["performance_eligible"],
            "v4_unknown_findings": r4["unknown_findings"],
            "v4_codes": sorted({f["code"] for f in r4["findings"]}),
            "v4_errors": r4["validation_errors"],
            "v4_losses": r4["loss_findings"],
            "base_unattributed_unknown": m["consumer"]["accounting"]["unattributed_commits_unknown"],
            "v4_unattributed_unknown": acc4["unattributed_commits_unknown"],
            "v4_committed_run_total": acc4["committed_tokens_run_total"],
            "v4_accounting_complete": acc4["accounting_complete"],
            "v4_unknown_records": acc4["unknown_records"],
            "v4_callback_ms": acc4["callback_ms"],
            "v4_callback_source": acc4["callback_ms_source"],
            "v4_steps_without_record": acc4["steps_without_telemetry_record"],
            "v4_counter_last_record": acc4["engine_step_counter_last_record"],
            "v4_counter_terminal": acc4["engine_step_counter_terminal"],
            "v4_block_codes": [b["code"] for b in r4["eligibility"]["block_reasons"]],
            "d90_exit": m["d90_exit"],
        })

    # --- the defects D140 measured -----------------------------------------
    def mode(name):
        return next(r for r in mode_rows if r["mode"] == name)

    throw = mode("throw")
    prefill = mode("prefill")
    if throw["base_verdict"] != "clean":
        failures.append("fail-before control lost: base reader no longer clean on throw")
    if throw["base_unattributed_unknown"] != 0:
        failures.append("fail-before control lost: base unattributed_commits_unknown != 0")
    # throw: telemetry is clean and valid, but accounting is incomplete/unknown.
    if throw["v4_verdict"] != "clean":
        failures.append(f"throw telemetry verdict {throw['v4_verdict']}, want clean")
    if throw["v4_capture_validity"] != "valid":
        failures.append("throw capture_validity is not valid")
    if throw["v4_exit"] != 0:
        failures.append(f"throw clean telemetry exit {throw['v4_exit']}, want 0")
    if throw["v4_task_success"] is not None:
        failures.append("throw reports task success from frames")
    if throw["v4_unattributed_unknown"] is not None:
        failures.append("throw reports a number where the value is unknown")
    if throw["v4_committed_run_total"] is not None:
        failures.append("throw reports a run total it cannot know")
    if throw["v4_accounting_complete"]:
        failures.append("throw claims complete accounting")
    if not throw["v4_unknown_records"] or throw["v4_unknown_findings"] < 1:
        failures.append("throw does not report the unknown failed-record counts")
    if "unknown_record_counts" not in throw["v4_codes"]:
        failures.append(f"throw lost unknown_record_counts: {throw['v4_codes']}")
    if throw["v4_eligible"]:
        failures.append("throw is performance-eligible despite unknown commits")
    for code in ("unknown_accounting", "unknown_record_counts"):
        if code not in throw["v4_block_codes"]:
            failures.append(f"throw missing block reason {code}: {throw['v4_block_codes']}")

    # prefill: clean capture telemetry, but an unrecorded step keeps totals null.
    if prefill["v4_verdict"] != "clean":
        failures.append(f"prefill telemetry verdict {prefill['v4_verdict']}, want clean")
    if prefill["v4_capture_validity"] != "valid":
        failures.append("prefill capture_validity is not valid")
    if prefill["v4_exit"] != 0:
        failures.append(f"prefill clean telemetry exit {prefill['v4_exit']}, want 0")
    if prefill["v4_task_success"] is not None:
        failures.append("prefill reports task success from frames")
    if prefill["v4_committed_run_total"] is not None:
        failures.append("prefill reports a run total it cannot know")
    if not prefill["v4_steps_without_record"]:
        failures.append("prefill did not disclose the engine step that produced no record")
    if prefill["v4_callback_ms"] in (None, 0, 0.0):
        failures.append("prefill rendered its measured callback time as zero")
    if prefill["v4_unknown_findings"] < 2:
        failures.append(f"prefill unknown_findings {prefill['v4_unknown_findings']}, want >= 2")
    for code in ("steps_without_telemetry_record", "callback_time_without_step_record"):
        if code not in prefill["v4_codes"]:
            failures.append(f"prefill missing finding {code}: {prefill['v4_codes']}")
    if prefill["v4_eligible"]:
        failures.append("prefill is performance-eligible despite an unrecorded step")
    for code in ("unknown_accounting", "steps_without_telemetry_record",
                 "callback_time_unaccounted"):
        if code not in prefill["v4_block_codes"]:
            failures.append(f"prefill missing block reason {code}: {prefill['v4_block_codes']}")

    # refuse/absent: clean telemetry is not delivery/task success.
    for name in ("refuse", "absent"):
        row = mode(name)
        if row["v4_verdict"] != "clean" or row["v4_exit"] != 0:
            failures.append(f"{name}: clean telemetry not retained: {row['v4_verdict']} "
                            f"exit={row['v4_exit']}")
        if row["v4_capture_validity"] != "valid":
            failures.append(f"{name}: capture_validity not valid")
        if row["v4_eligible"]:
            failures.append(f"{name}: reported performance-eligible")
        if not row["v4_block_codes"]:
            failures.append(f"{name}: no eligibility block reason")
        if row["v4_task_success"] is not None:
            failures.append(f"{name}: reported task success")

    if mode("incomplete")["v4_verdict"] != "errors":
        failures.append("incomplete capture no longer rejected")
    if mode("incomplete")["v4_exit"] == 0:
        failures.append("incomplete capture exited 0")

    # --- mutation matrix -----------------------------------------------------
    mut_rows = []
    closed, kept = 0, 0
    for m in results["mutations"]:
        v4 = m["v4"]
        base_clean = m["verdict"] == "clean"
        v4_clean = v4["verdict"] == "clean"
        row = {"case": m["case"], "expect_clean_d140": m["expect_clean"],
               "mutations": m["mutations"],
               "base_verdict": m["verdict"], "v4_verdict": v4["verdict"],
               "v4_exit": v4["exit"], "v4_task_success": v4["task_success"],
               "v4_codes": v4["codes"], "v4_unknown_findings": v4["unknowns"],
               "v4_unknown_records": v4["unknown_records"],
               "v4_accounting_complete": v4["accounting_complete"],
               "v4_committed_run_total": v4["committed_run_total"],
               "v4_unattributed_unknown": v4["unattributed_unknown"],
               "v4_performance_eligible": v4["performance_eligible"],
               "v4_block_codes": v4["block_codes"],
               "d90_exit": m["d90_exit"],
               "base_ok": m["ok"], "changed": base_clean != v4_clean}
        mut_rows.append(row)
        if v4["task_success"] is not None:
            failures.append(f"{m['case']}: task_success must stay unknown (null)")
        if not m["expect_clean"]:
            if v4_clean:
                failures.append(f"regression: {m['case']} was rejected by base and is "
                                f"accepted by the repaired reader")
            elif v4["exit"] == 0:
                failures.append(f"regression: rejected control {m['case']} exited 0")
            else:
                kept += 1
        else:
            if base_clean and not v4_clean:
                closed += 1
    still_clean = [r for r in mut_rows
                   if r["expect_clean_d140"] and r["v4_verdict"] == "clean"]
    gap_rows = [r for r in mut_rows if r["expect_clean_d140"] and r["mutations"]]
    for r in gap_rows:
        if r["v4_verdict"] != "errors":
            failures.append(f"accepted gap not refused as errors: {r['case']} -> "
                            f"{r['v4_verdict']}")
        if r["v4_exit"] == 0:
            failures.append(f"invalid success: mutated gap {r['case']} exited 0")
    if len(gap_rows) != 33:
        failures.append(f"d140 mutated gap count {len(gap_rows)}, want 33")

    # Unmutated coherent rebuild controls are clean telemetry; throw still
    # reports unknown accounting and is not eligible/task-success.
    for case in ("normal_rebuild_control", "split_rebuild_control", "throw_rebuild_control"):
        row = next((r for r in mut_rows if r["case"] == case), None)
        if row is None:
            failures.append(f"rebuild control {case} missing")
            continue
        if row["v4_verdict"] != "clean":
            failures.append(f"rebuild control {case}: verdict {row['v4_verdict']}, want clean")
        if row["v4_exit"] != 0:
            failures.append(f"rebuild control {case}: exit {row['v4_exit']}, want 0")
    trb = next((r for r in mut_rows if r["case"] == "throw_rebuild_control"), None)
    if trb is not None:
        if "unknown_record_counts" not in trb["v4_codes"]:
            failures.append(f"throw_rebuild_control lost unknown_record_counts: {trb['v4_codes']}")
        if not trb["v4_unknown_findings"] or not trb["v4_unknown_records"]:
            failures.append("throw_rebuild_control does not report unknown record counts")
        if trb["v4_accounting_complete"]:
            failures.append("throw_rebuild_control claims complete accounting")
        if trb["v4_committed_run_total"] is not None:
            failures.append("throw_rebuild_control reports an unknown run total")
        if trb["v4_unattributed_unknown"] is not None:
            failures.append("throw_rebuild_control reports a number where unknown")
        if trb["v4_performance_eligible"]:
            failures.append("throw_rebuild_control is performance-eligible")
        if "unknown_accounting" not in trb["v4_block_codes"]:
            failures.append("throw_rebuild_control missing unknown_accounting block")

    # unknown-stays-unknown and disclosed-drop controls
    for case, code in (("throw_failed_committed_null_to_zero", "unknown_as_value"),
                       ("throw_failed_delivered_accepted_null_to_zero", "unknown_as_value"),
                       ("normal_frame_disclosed_drop", "producer_drop")):
        row = next((r for r in mut_rows if r["case"] == case), None)
        if row is None:
            failures.append(f"control {case} missing from the matrix")
        elif code not in row["v4_codes"]:
            failures.append(f"control {case} lost code {code}: {row['v4_codes']}")

    # the two negative-count cases D140 recorded as accepted clean
    for case in ("normal_snap_delivery_refused_minus1",
                 "normal_frame_drain_delivery_refused_minus1"):
        row = next((r for r in mut_rows if r["case"] == case), None)
        if row is None:
            failures.append(f"negative-count control {case} missing")
        elif row["v4_verdict"] == "clean":
            failures.append(f"negative count still accepted: {case}")
        elif "count_type" not in row["v4_codes"]:
            failures.append(f"negative count not reported as a type defect: {case}")
        elif row["v4_exit"] == 0:
            failures.append(f"negative count control exited 0: {case}")

    out = {
        "base_reader": "compare-v1/mf3/consumer/validate_frames_v2.py",
        "repaired_reader": "consumer/validate_frames_v4.py (d194 delta from mf7 v3)",
        "d140_base_failures": results["failures"],
        "d140_exit": rc,
        "positives": positives,
        "modes": mode_rows,
        "mutations": mut_rows,
        "mutation_summary": {
            "cases": len(mut_rows),
            "previously_rejected_still_rejected": kept,
            "previously_accepted_now_refused_or_unknown": closed,
            "mutated_gaps_closed_as_errors": len(gap_rows),
            "still_clean_accepted_gaps": [r["case"] for r in still_clean],
        },
        "d90_negative_control": results["negative_control_d90"],
        "failures": failures,
    }
    (ROOT / "results_paired.json").write_text(json.dumps(out, indent=1))

    print()
    print("== paired repro: base (mf3 v2) vs repaired (d194 v4) on d140's own inputs ==")
    print(f"{'mode':<11} {'base':<7} {'v4':<7} {'valid':<8} {'elig':<6} {'exit':<4} "
          f"{'task':<5} {'unk':<4} {'base_unattrib':<13} {'v4_unattrib':<12} "
          f"{'v4_run_total':<12} src")
    for r in mode_rows:
        print(f"{r['mode']:<11} {r['base_verdict']:<7} {r['v4_verdict']:<7} "
              f"{r['v4_capture_validity']:<8} {str(r['v4_eligible']):<6} "
              f"{r['v4_exit']:<4} {str(r['v4_task_success']):<5} "
              f"{r['v4_unknown_findings']:<4} "
              f"{str(r['base_unattributed_unknown']):<13} "
              f"{str(r['v4_unattributed_unknown']):<12} "
              f"{str(r['v4_committed_run_total']):<12} {r['v4_callback_source']}")
    print()
    print(f"mutations: {len(mut_rows)} cases; previously-rejected still rejected: {kept}; "
          f"mutated gaps now refused as errors: {len(gap_rows)}; "
          f"still clean: {len(still_clean)}")
    for r in still_clean:
        print("   still clean:", r["case"], r["v4_verdict"])
    print(f"d90 accepted {results['negative_control_d90']['d90_accepted_mutations']}"
          f"/{results['negative_control_d90']['mutation_cases']} mutations")
    print(f"failures: {len(failures)}")
    for f in failures:
        print("  FAIL:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
