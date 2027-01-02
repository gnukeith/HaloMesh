#!/usr/bin/env python3
"""d194 strict regression: clean telemetry, task success and eligibility stay distinct.

Checks, on real frames produced in this run and coherent mutations of them:
  1. mf3 cancelled_failed / combined: telemetry verdict clean + exit 0, but the
     failed/cancelled record counts stay UNKNOWN (null accounting, never zero),
     the capture is valid, and performance_eligible is false (unknown + accounted
     failure blocks). healthy_inline/delivery_refused: clean telemetry, and
     delivery_refused is still not eligible.
  2. D140 normal/throw/prefill: clean telemetry on consistent captures; throw
     keeps unknown commits null and ineligible; prefill keeps its unrecorded step
     and measured callback, run total null, ineligible.
  3. Invalid success is refused: all 33 mutated D140 gaps are errors with nonzero
     exit; a failed record with null committed mutated to 0 is rejected
     (unknown_as_value); a v1 frame carrying an MF8 v2 key, a v1 snapshot carrying
     an MF8 v2 key, a v2 frame without v2 keys, and a real MF6/MF8 v2 fixture are
     all errors with nonzero exit; --allow-loss still relaxes only LOSS.
  4. `task_success` is null and stdout prints task_success=unknown on every run;
     verdict is always errors/loss/clean (never a claim of task success).

usage: strict_regression.py BUILD_DIR CYCLE_DIR
"""
import importlib.util
import json
import pathlib
import subprocess
import sys

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent
V4 = ROOT / "consumer" / "validate_frames_v4.py"


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def main():
    if len(sys.argv) != 3:
        print("usage: strict_regression.py BUILD_DIR CYCLE_DIR", file=sys.stderr)
        return 2
    build = pathlib.Path(sys.argv[1]).resolve()
    cycle = pathlib.Path(sys.argv[2]).resolve()
    out = ROOT / "out" / "strict"
    out.mkdir(parents=True, exist_ok=True)
    account = load("account_strict", HERE / "account.py")

    failures = []
    rows = []

    def fail(msg):
        failures.append(msg)

    def run(cap, fin, tag, extra=()):
        rp = out / f"{tag}.json"
        cmd = [sys.executable, str(V4), str(cap), "--final-snapshot", str(fin),
               "--json", str(rp), *extra]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        if not rp.is_file():
            fail(f"{tag}: reader wrote no report (rc={p.returncode})")
            return p.returncode, {}, p.stdout
        data = json.loads(rp.read_text())
        codes = sorted({f["code"] for f in data.get("findings", [])})
        if data.get("task_success") is not None:
            fail(f"{tag}: task_success={data.get('task_success')!r}, want null")
        if data.get("verdict") not in ("errors", "loss", "clean"):
            fail(f"{tag}: verdict {data.get('verdict')!r} outside telemetry vocabulary")
        if "task_success=unknown" not in p.stdout:
            fail(f"{tag}: stdout does not report task_success=unknown")
        rows.append({
            "tag": tag, "exit": p.returncode, "verdict": data.get("verdict"),
            "capture_validity": data.get("capture_validity"),
            "task_success": data.get("task_success"),
            "eligible": data.get("eligibility", {}).get("performance_eligible"),
            "unknown_findings": data.get("unknown_findings"),
            "unknown_records": next(iter(data.get("accounting", {}).values()), {}).get(
                "unknown_records"),
            "accounting_complete": next(iter(data.get("accounting", {}).values()), {}).get(
                "accounting_complete"),
            "codes": codes,
        })
        return p.returncode, data, p.stdout

    def one_accounting(data):
        vals = list(data.get("accounting", {}).values())
        if len(vals) != 1:
            fail("report does not have exactly one run accounting block")
            return {}
        return vals[0]

    # 1. mf3 suite histories: clean telemetry, unknown accounting, not eligible.
    for variant in ("mf3suite", "mf3suite_patched"):
        for name in ("cancelled_failed", "combined"):
            cap = ROOT / variant / "frames" / f"{name}.jsonl"
            fin = ROOT / variant / "frames" / f"{name}.final.json"
            tag = f"{variant}_{name}"
            if not cap.is_file() or not fin.is_file():
                fail(f"{tag}: generated frames missing (run the mf3 suites first)")
                continue
            rc, data, _ = run(cap, fin, tag)
            acc = one_accounting(data)
            codes = {f["code"] for f in data.get("findings", [])}
            blocks = {b["code"] for b in data.get("eligibility", {}).get("block_reasons", [])}
            if rc != 0:
                fail(f"{tag}: clean telemetry exit {rc}, want 0")
            if data.get("verdict") != "clean":
                fail(f"{tag}: verdict {data.get('verdict')}, want clean telemetry")
            if data.get("capture_validity") != "valid":
                fail(f"{tag}: capture_validity {data.get('capture_validity')}, want valid")
            if data.get("eligibility", {}).get("performance_eligible"):
                fail(f"{tag}: performance_eligible true with unknown failed/cancelled counts")
            if "unknown_record_counts" not in codes:
                fail(f"{tag}: missing unknown_record_counts: {sorted(codes)}")
            if not data.get("unknown_findings"):
                fail(f"{tag}: unknown_findings is zero")
            if acc.get("unknown_records", 0) < 1:
                fail(f"{tag}: accounting.unknown_records {acc.get('unknown_records')}")
            if acc.get("accounting_complete"):
                fail(f"{tag}: accounting_complete true with unknown records")
            if acc.get("committed_tokens_run_total") is not None:
                fail(f"{tag}: committed_tokens_run_total must be null, got "
                     f"{acc.get('committed_tokens_run_total')!r}")
            if acc.get("unattributed_commits_unknown") is not None:
                fail(f"{tag}: unattributed_commits_unknown must be null, got "
                     f"{acc.get('unattributed_commits_unknown')!r}")
            if acc.get("unattributed_commits_recorded") != 0:
                fail(f"{tag}: recorded completed records do not attribute to 0: "
                     f"{acc.get('unattributed_commits_recorded')!r}")
            if not acc.get("unknown_fields"):
                fail(f"{tag}: unknown_fields empty")
            if not isinstance(acc.get("committed_tokens"), int) or acc["committed_tokens"] <= 0:
                fail(f"{tag}: committed_tokens measured total missing: {acc.get('committed_tokens')!r}")
            for code in ("unknown_accounting", "unknown_record_counts", "accounted_failure"):
                if code not in blocks:
                    fail(f"{tag}: missing block reason {code}: {sorted(blocks)}")
            if not data.get("eligibility", {}).get("required_independent_record"):
                fail(f"{tag}: no independent record named for the unknown")

    # healthy_inline / delivery_refused: clean telemetry is not eligibility.
    for name, want_eligible in (("healthy_inline", None), ("delivery_refused", False)):
        cap = ROOT / "mf3suite" / "frames" / f"{name}.jsonl"
        fin = ROOT / "mf3suite" / "frames" / f"{name}.final.json"
        if not cap.is_file():
            fail(f"mf3suite_{name}: frames missing")
            continue
        rc, data, _ = run(cap, fin, f"mf3_{name}")
        acc = one_accounting(data)
        if rc != 0 or data.get("verdict") != "clean" or data.get("capture_validity") != "valid":
            fail(f"mf3_{name}: clean telemetry lost: rc={rc} verdict={data.get('verdict')} "
                 f"validity={data.get('capture_validity')}")
        if data.get("unknown_findings") != 0:
            fail(f"mf3_{name}: unexpected unknown_findings {data.get('unknown_findings')}")
        if not acc.get("accounting_complete"):
            fail(f"mf3_{name}: accounting_complete false with no unknown")
        if want_eligible is False:
            if data.get("eligibility", {}).get("performance_eligible"):
                fail(f"mf3_{name}: clean telemetry is reported eligible")
            blocks = {b["code"] for b in data["eligibility"]["block_reasons"]}
            if "delivery_incomplete" not in blocks:
                fail(f"mf3_{name}: missing delivery_incomplete block: {sorted(blocks)}")

    # 2. D140 modes: clean telemetry, unknown stays null, eligibility separate.
    normal = build / "runs" / "normal"
    rc, data, _ = run(normal / "capture", normal / "final", "d140_normal")
    acc = one_accounting(data)
    if rc != 0 or data.get("verdict") != "clean" or data.get("capture_validity") != "valid":
        fail("d140_normal: clean telemetry lost")
    if not data.get("eligibility", {}).get("performance_eligible"):
        fail("d140_normal: positive no longer eligible")
    if not acc.get("accounting_complete") or data.get("unknown_findings") != 0:
        fail("d140_normal: unexpected unknown accounting")

    throw = build / "runs" / "throw"
    rc, data, _ = run(throw / "capture", throw / "final", "d140_throw")
    acc = one_accounting(data)
    codes = {f["code"] for f in data.get("findings", [])}
    blocks = {b["code"] for b in data.get("eligibility", {}).get("block_reasons", [])}
    if rc != 0 or data.get("verdict") != "clean" or data.get("capture_validity") != "valid":
        fail(f"d140_throw: clean telemetry lost: rc={rc} verdict={data.get('verdict')}")
    if data.get("eligibility", {}).get("performance_eligible"):
        fail("d140_throw: eligible despite unknown commits")
    if "unknown_record_counts" not in codes:
        fail(f"d140_throw: missing unknown_record_counts: {sorted(codes)}")
    if acc.get("committed_tokens_run_total") is not None:
        fail("d140_throw: unknown run total is a number")
    if acc.get("unattributed_commits_unknown") is not None:
        fail("d140_throw: unknown unattributed commits reported as a number")
    if acc.get("accounting_complete"):
        fail("d140_throw: accounting_complete true")
    for code in ("unknown_accounting", "unknown_record_counts"):
        if code not in blocks:
            fail(f"d140_throw: missing block {code}: {sorted(blocks)}")

    prefill = build / "runs" / "prefill"
    rc, data, _ = run(prefill / "capture", prefill / "final", "d140_prefill")
    acc = one_accounting(data)
    codes = {f["code"] for f in data.get("findings", [])}
    blocks = {b["code"] for b in data.get("eligibility", {}).get("block_reasons", [])}
    if rc != 0 or data.get("verdict") != "clean" or data.get("capture_validity") != "valid":
        fail(f"d140_prefill: clean telemetry lost: rc={rc} verdict={data.get('verdict')}")
    if data.get("eligibility", {}).get("performance_eligible"):
        fail("d140_prefill: eligible despite unrecorded step")
    if data.get("unknown_findings", 0) < 2:
        fail(f"d140_prefill: unknown_findings {data.get('unknown_findings')}, want >= 2")
    if acc.get("committed_tokens_run_total") is not None:
        fail("d140_prefill: unknown run total is a number")
    if not acc.get("steps_without_telemetry_record"):
        fail("d140_prefill: unrecorded step not disclosed")
    cb = acc.get("callback_ms")
    if not isinstance(cb, (int, float)) or cb <= 0:
        fail(f"d140_prefill: measured callback time lost: {cb!r}")
    for code in ("steps_without_telemetry_record", "callback_time_without_step_record"):
        if code not in codes:
            fail(f"d140_prefill: missing finding {code}: {sorted(codes)}")
    for code in ("unknown_accounting", "steps_without_telemetry_record",
                 "callback_time_unaccounted"):
        if code not in blocks:
            fail(f"d140_prefill: missing block {code}: {sorted(blocks)}")

    # 3. Invalid success is refused.
    paired_path = ROOT / "results_paired.json"
    if not paired_path.is_file():
        fail("results_paired.json missing (run pair_repro first)")
    else:
        paired = json.loads(paired_path.read_text())
        if paired.get("failures"):
            fail(f"paired repro has failures: {paired['failures']}")
        muts = paired.get("mutations", [])
        gap_rows = [m for m in muts if m.get("expect_clean_d140") and m.get("mutations")]
        if len(gap_rows) != 33:
            fail(f"mutated D140 gap count {len(gap_rows)}, want 33")
        for m in gap_rows:
            if m.get("v4_verdict") != "errors":
                fail(f"mutated gap {m['case']}: verdict {m.get('v4_verdict')}, want errors")
            if m.get("v4_exit") == 0:
                fail(f"invalid success: mutated gap {m['case']} exited 0")
        for m in muts:
            if not m.get("expect_clean_d140"):
                if m.get("v4_verdict") == "clean" or m.get("v4_exit") == 0:
                    fail(f"previously-rejected control {m['case']} accepted: "
                         f"{m.get('v4_verdict')} exit={m.get('v4_exit')}")
            if m.get("v4_task_success") is not None:
                fail(f"{m['case']}: task_success not null")

    # Coherent mutation: a failed record's null committed turned into 0.
    cf_frames, _sizes, _n = account.load_capture(
        ROOT / "mf3suite" / "frames" / "cancelled_failed.jsonl")
    cf_snap = json.loads((ROOT / "mf3suite" / "frames" / "cancelled_failed.final.json").read_text())
    hit = False
    for obj in cf_frames:
        if obj.get("event") == "step":
            for rec in obj.get("slots", []):
                if rec.get("outcome") in ("failed", "cancelled") and rec.get("committed") is None:
                    rec["committed"] = 0
                    hit = True
                    break
        if hit:
            break
    if not hit:
        fail("cancelled_failed: no failed/cancelled null committed record to mutate")
    else:
        d = account.dump_coherent(cf_frames, cf_snap, out, "cancelled_failed_committed_zero", [])
        rc, data, _ = run(d / "capture", d / "final", "cancelled_failed_committed_zero")
        codes = {f["code"] for f in data.get("findings", [])}
        if rc == 0 or data.get("verdict") != "errors":
            fail(f"invalid success: failed-record null->0 accepted: rc={rc} "
                 f"verdict={data.get('verdict')}")
        if "unknown_as_value" not in codes:
            fail(f"failed-record null->0 lost unknown_as_value: {sorted(codes)}")

    # Coherent mutation: v1 frame carrying an MF8 v2 key.
    n_frames, _s, _n = account.load_capture(normal / "capture")
    n_snap = json.loads((normal / "final").read_text())
    step = next((o for o in n_frames if o.get("event") == "step"), None)
    if step is None:
        fail("normal capture has no step frame to mutate")
    else:
        step["interrupted"] = {
            "streams": 0, "committed": 0, "accepted": 0, "refused": 0,
            "suppressed": 0, "unattempted": 0, "unknown": 0, "accepted_uncommitted": 0,
        }
        d = account.dump_coherent(n_frames, n_snap, out, "v1_frame_with_v2_key", [])
        rc, data, _ = run(d / "capture", d / "final", "v1_frame_with_v2_key")
        codes = {f["code"] for f in data.get("findings", [])}
        if rc == 0 or data.get("verdict") != "errors" or "v2_key_on_v1" not in codes:
            fail(f"v1 frame with MF8 v2 key not refused: rc={rc} "
                 f"verdict={data.get('verdict')} codes={sorted(codes)}")

    # Coherent mutation: v1 snapshot carrying an MF8 v2 key.
    n_frames2, _s, _n = account.load_capture(normal / "capture")
    n_snap2 = json.loads((normal / "final").read_text())
    n_snap2["interrupted_streams"] = 0
    d = account.dump_coherent(n_frames2, n_snap2, out, "v1_snapshot_with_v2_key", [])
    rc, data, _ = run(d / "capture", d / "final", "v1_snapshot_with_v2_key")
    codes = {f["code"] for f in data.get("findings", [])}
    if rc == 0 or data.get("verdict") != "errors" or "v2_key_on_v1_snapshot" not in codes:
        fail(f"v1 snapshot with MF8 v2 key not refused: rc={rc} "
             f"verdict={data.get('verdict')} codes={sorted(codes)}")

    # v2 schema frame without a v2 key: refused by schema, never accepted.
    n_frames3, _s, _n = account.load_capture(normal / "capture")
    n_snap3 = json.loads((normal / "final").read_text())
    step3 = next((o for o in n_frames3 if o.get("event") == "step"), None)
    if step3 is not None:
        step3["schema"] = "halomesh.spec_telemetry.v2"
        d = account.dump_coherent(n_frames3, n_snap3, out, "v2_schema_without_key", [])
        rc, data, _ = run(d / "capture", d / "final", "v2_schema_without_key")
        codes = {f["code"] for f in data.get("findings", [])}
        if rc == 0 or data.get("verdict") != "errors" or "bad_schema" not in codes:
            fail(f"v2 schema frame accepted: rc={rc} verdict={data.get('verdict')} "
                 f"codes={sorted(codes)}")

    # Real MF6/MF8-shaped v2 fixture from the assigned input, unmodified.
    v2_cap = cycle / "compare-v1/mf6c/fixtures/throw6/capture"
    v2_fin = cycle / "compare-v1/mf6c/fixtures/throw6/final"
    if not v2_cap.is_file() or not v2_fin.is_file():
        fail("mf6c throw6 v2 fixture missing")
    else:
        rc, data, _ = run(v2_cap, v2_fin, "mf6c_v2_throw6")
        codes = {f["code"] for f in data.get("findings", [])}
        if rc == 0 or data.get("verdict") != "errors":
            fail(f"MF8 v2 fixture accepted: rc={rc} verdict={data.get('verdict')}")
        if "bad_schema" not in codes:
            fail(f"MF8 v2 fixture lost bad_schema: {sorted(codes)}")
        if "v2_key_on_v1_snapshot" not in codes:
            fail(f"MF8 v2 fixture snapshot v2 keys not refused: {sorted(codes)}")

    # 4. Exit statuses preserved: LOSS exit 1, --allow-loss relaxes only LOSS.
    loss_cap = ROOT / "mf3suite" / "frames" / "generation_overflow.jsonl"
    loss_fin = ROOT / "mf3suite" / "frames" / "generation_overflow.final.json"
    if not loss_cap.is_file():
        fail("generation_overflow frames missing")
    else:
        rc, data, _ = run(loss_cap, loss_fin, "loss_no_allow")
        if rc != 1 or data.get("verdict") != "loss":
            fail(f"loss exit/verdict changed: rc={rc} verdict={data.get('verdict')}")
        rc, data, stdout = run(loss_cap, loss_fin, "loss_allow", ("--allow-loss",))
        if rc != 0 or data.get("verdict") != "loss":
            fail(f"--allow-loss loss semantics changed: rc={rc} verdict={data.get('verdict')}")
        if "WARNING" not in stdout:
            fail("--allow-loss did not print WARNING for disclosed loss")
        if data.get("eligibility", {}).get("performance_eligible"):
            fail("--allow-loss made a loss run eligible")
        inc = build / "runs" / "incomplete"
        rc, data, _ = run(inc / "capture", inc / "final", "incomplete_no_allow")
        if rc != 1 or data.get("verdict") != "errors":
            fail(f"incomplete exit/verdict changed: rc={rc} verdict={data.get('verdict')}")
        rc, data, _ = run(inc / "capture", inc / "final", "incomplete_allow", ("--allow-loss",))
        if rc != 1 or data.get("verdict") != "errors":
            fail(f"--allow-loss relaxed an ERROR: rc={rc} verdict={data.get('verdict')}")

    (out / "strict_regression.json").write_text(json.dumps(
        {"rows": rows, "failures": failures}, indent=1))
    for r in rows:
        print(f"{r['tag']:<36} exit={r['exit']} verdict={r['verdict']:<7} "
              f"valid={str(r['capture_validity']):<7} task={r['task_success']} "
              f"elig={str(r['eligible']):<5} unk={r['unknown_findings']} "
              f"codes={','.join(r['codes'])[:70]}")
    print(f"failures: {len(failures)}")
    for f in failures:
        print("  FAIL:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
