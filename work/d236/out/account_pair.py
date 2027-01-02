#!/usr/bin/env python3
"""F challenger (d140): pipe repaired producer host frames into repaired consumer.

Compares producer host ground truth (history length, committed, callback,
delivered, prefill, completion) with MF3 repaired consumer accounting/frames/
snapshot on synthetic complete, refused, interrupted and partial steps.
Runs mutation negative controls (frame/snapshot fields independently, both count
directions), unknown-vs-zero controls, disclosed-drop control, client-evidence
rival test, and the original d90 validator as negative control.

usage: account.py BUILD_DIR CYCLE_DIR
Outputs results.json next to this script and a concise report on stdout.
"""
import copy
import json
import pathlib
import subprocess
import sys

OUT_DIR = pathlib.Path(__file__).resolve().parent

HEALTH = ("step", "periodic", "drain", "aggregate_end")
DELIVERY = ("accepted", "refused", "suppressed", "unattempted")

# mode, fault argument, class
MODES = [
    ("normal", 1, "complete-inline"),
    ("split", 1, "complete-split"),
    ("reuse", 1, "complete-two-step"),
    ("refuse", 1, "refused"),
    ("throw", 6, "interrupted"),
    ("absent", 1, "partial-callback-absent"),
    ("incomplete", 1, "partial-capture-complete-false"),
    ("prefill", 1, "partial-prefill"),
]


def sh(cmd, **kw):
    return subprocess.run(cmd, capture_output=True, text=True, timeout=60, **kw)


def run_host(build, mode, fault, tag):
    d = build / tag / mode
    d.mkdir(parents=True, exist_ok=True)
    p = sh([str(build / "host"), mode, str(fault)], cwd=d)
    if p.returncode != 0:
        raise RuntimeError(f"host {mode} rc={p.returncode}: {p.stderr[:400]}")
    lines = [ln for ln in p.stdout.splitlines() if ln.strip()]
    if len(lines) != 1:
        raise RuntimeError(f"host {mode} unexpected stdout: {p.stdout[:400]}")
    return d, json.loads(lines[0]), p.stderr


def run_consumer(v2, d):
    report_path = d / "consumer.json"
    p = sh([sys.executable, str(v2), str(d / "capture"),
            "--final-snapshot", str(d / "final"), "--json", str(report_path)])
    report = json.loads(report_path.read_text())
    return p.returncode, report


def run_d90(d90, capture):
    p = sh([sys.executable, str(d90), str(capture)])
    return p.returncode


def load_capture(path):
    raw = path.read_bytes()
    lines = raw.split(b"\n")
    if raw.endswith(b"\n"):
        lines = lines[:-1]
    frames = []
    sizes = []
    for ln in lines:
        if not ln.strip():
            continue
        frames.append(json.loads(ln))
        sizes.append(len(ln) + 1)
    return frames, sizes, len(raw)


def truth_summary(truth):
    steps = truth["steps"]
    return {
        "steps_executed": len(steps),
        "step_statuses": [s["return_status"] for s in steps],
        "failed_steps": sum(1 for s in steps if s["return_status"] != 0),
        "history_len": sum(s["history_len"] for s in steps),
        "history_per_step": [s["history_len"] for s in steps],
        "history_per_stream": [s["history_per_stream"][:s["planned_streams"]] for s in steps],
        "planned_streams": sum(s["planned_streams"] for s in steps),
        "callbacks_invoked": sum(s["calls"] for s in steps),
        "callbacks_ack": sum(s["ack"] for s in steps),
        "callbacks_refused": sum(s["refused"] for s in steps),
        "prefill_callbacks": sum(s["prefill_calls"] for s in steps),
        "sink_accepted": sum(s["sink_accepted"] for s in steps),
        "sink_refused": sum(s["sink_refused"] for s in steps),
        "sink_suppressed": sum(s["sink_suppressed"] for s in steps),
        "sink_unattempted": sum(s["sink_unattempted"] for s in steps),
        "sink_callback_ns": sum(s["sink_callback_ns"] for s in steps),
        "drain_complete_arg": truth["drain_complete_arg"],
        "drain_return": truth["drain_return"],
        "engine_step_counter": truth["engine_step_counter"],
    }


def expected_failed_streams(mode, steps):
    # Synthetic decode streams emit 4 tokens (K=3 accepted + bonus); a stream
    # with fewer history appends never completed. Prefill steps are not decode.
    if mode == "prefill":
        return 0
    n = 0
    for s in steps:
        for j in range(s["planned_streams"]):
            if s["history_per_stream"][j] < 4:
                n += 1
    return n


def compare_mode(mode, cls, truth, frames, sizes, captured_bytes, snapshot, consumer, d90_rc, stderr):
    ts = truth_summary(truth)
    acc = consumer["accounting"]
    run_id = next(iter(acc))
    a = acc[run_id]
    frame_steps = [o for o in frames if o.get("event") == "step"]
    drains = [o for o in frames if o.get("event") == "drain"]
    drain = drains[0] if drains else None
    frame_committed = sum(o.get("committed", 0) for o in frame_steps)
    frame_statuses = [o.get("status") for o in frame_steps]
    frame_del = {k: sum(o["delivery"].get(k, 0) for o in frame_steps) for k in DELIVERY}
    failed_recs = [r for o in frame_steps for r in o.get("slots", [])
                   if r.get("outcome") in ("failed", "cancelled")]
    failed_rec_null = any(r.get("committed") is None for r in failed_recs)
    failed_del_null = any(r.get("delivered_accepted") is None for r in failed_recs)
    consumer_attempted = a["emitted_tokens_delivery_accepted"] + a["refused_tokens"]
    expected_failed = expected_failed_streams(mode, truth["steps"])
    expected_decode = 0 if mode == "prefill" else ts["planned_streams"]
    expected_cb_ms = ts["sink_callback_ns"] / 1e6
    tol = 1e-6 * max(1, ts["steps_executed"]) + 1e-9

    items = []

    def add(field, host, observed, source, status, note=""):
        discrepancy = status not in ("match", "zero_unverified")
        items.append({
            "field": field, "host": host, "observed": observed, "source": source,
            "status": status, "discrepancy": discrepancy, "note": note,
        })

    # 1. history length / committed
    if frame_committed == ts["history_len"]:
        add("history_len", ts["history_len"], frame_committed, "frames.steps.committed", "match")
    elif not frame_steps:
        add("history_len", ts["history_len"], frame_committed, "frames.steps.committed",
            "missing_rendered_as_zero",
            "no step frame emitted; consumer accounting committed_tokens=0, snapshot steps=0/committed=0")
    elif failed_rec_null:
        add("history_len", ts["history_len"], frame_committed, "frames.steps.committed",
            "missing_unknown",
            f"failed record committed=null; totals sum completed records only; host history per stream "
            f"{ts['history_per_stream']}; consumer unattributed_commits_unknown={a['unattributed_commits_unknown']}")
    else:
        add("history_len", ts["history_len"], frame_committed, "frames.steps.committed", "mismatch")

    snap_committed = snapshot.get("committed")
    if snap_committed == ts["history_len"]:
        add("snapshot_committed", ts["history_len"], snap_committed, "final.committed", "match")
    elif failed_rec_null and snap_committed == frame_committed:
        add("snapshot_committed", ts["history_len"], snap_committed, "final.committed",
            "missing_unknown", "snapshot agrees with completed-record total; interrupted stream commits absent")
    elif not frame_steps and snap_committed == 0:
        add("snapshot_committed", ts["history_len"], snap_committed, "final.committed",
            "missing_rendered_as_zero", "snapshot steps=0/committed=0 although one step executed")
    else:
        add("snapshot_committed", ts["history_len"], snap_committed, "final.committed", "mismatch")

    # 2. callbacks
    if consumer_attempted == ts["callbacks_invoked"]:
        add("callback_invocations", ts["callbacks_invoked"], consumer_attempted,
            "consumer accepted+refused", "match")
    elif not frame_steps:
        add("callback_invocations", ts["callbacks_invoked"], consumer_attempted,
            "consumer accepted+refused", "missing_rendered_as_zero",
            "no step frame; callback happened (snapshot callback_ns>0) but accounting reports none")
    elif failed_del_null:
        add("callback_invocations", ts["callbacks_invoked"], consumer_attempted,
            "consumer accepted+refused", "missing_unknown",
            f"host calls={ts['callbacks_invoked']} ack={ts['callbacks_ack']}; sink accepted="
            f"{ts['sink_accepted']}; failed record delivery=null; throwing invocation is in no delivery counter")
    else:
        add("callback_invocations", ts["callbacks_invoked"], consumer_attempted,
            "consumer accepted+refused", "mismatch")

    if a["emitted_tokens_delivery_accepted"] == ts["callbacks_ack"]:
        add("callback_ack", ts["callbacks_ack"], a["emitted_tokens_delivery_accepted"],
            "consumer accepted", "match")
    elif failed_del_null and frame_steps:
        add("callback_ack", ts["callbacks_ack"], a["emitted_tokens_delivery_accepted"],
            "consumer accepted", "missing_unknown",
            "callbacks accepted before interruption are not in the failed record (delivery=null)")
    elif not frame_steps:
        add("callback_ack", ts["callbacks_ack"], a["emitted_tokens_delivery_accepted"],
            "consumer accepted", "missing_rendered_as_zero")
    else:
        add("callback_ack", ts["callbacks_ack"], a["emitted_tokens_delivery_accepted"],
            "consumer accepted", "mismatch")

    add("callback_refused", ts["callbacks_refused"], a["refused_tokens"],
        "consumer refused", "match" if ts["callbacks_refused"] == a["refused_tokens"] else "mismatch")
    add("callback_suppressed", ts["sink_suppressed"], a["suppressed_tokens"],
        "consumer suppressed", "match" if ts["sink_suppressed"] == a["suppressed_tokens"] else "mismatch")

    # 3. delivered census (real TokenSink counters vs consumer delivery tokens)
    for name, host_key, obs_key in (
        ("delivered_accepted", "sink_accepted", "emitted_tokens_delivery_accepted"),
        ("delivered_refused", "sink_refused", "refused_tokens"),
        ("delivered_suppressed", "sink_suppressed", "suppressed_tokens"),
        ("delivered_unattempted", "sink_unattempted", "unattempted_tokens"),
    ):
        hv, ov = ts[host_key], a[obs_key]
        if hv == ov:
            add(name, hv, ov, f"consumer {obs_key}", "match")
        elif not frame_steps and hv != 0:
            add(name, hv, ov, f"consumer {obs_key}", "missing_rendered_as_zero",
                "no step frame for this activity")
        elif failed_del_null and hv > ov and name == "delivered_accepted":
            add(name, hv, ov, f"consumer {obs_key}", "missing_unknown",
                "failed record delivery=null; completed records only")
        elif failed_del_null and hv > ov:
            add(name, hv, ov, f"consumer {obs_key}", "missing_unknown",
                "failed record delivery=null")
        else:
            add(name, hv, ov, f"consumer {obs_key}", "mismatch")

    # 4. prefill (v1 schema has no prefill category)
    if ts["prefill_callbacks"] == 0:
        add("prefill_callbacks", 0, None, "no v1 field", "zero_unverified",
            "no prefill activity in this mode; v1 has no prefill field to verify zero")
    else:
        add("prefill_callbacks", ts["prefill_callbacks"], None, "no v1 field",
            "missing_field_rendered_as_zero",
            "prefill callback/commit exists in host truth; no step frame, snapshot steps=0/committed=0; "
            "snapshot callback_ns>0 proves activity")

    # 5. callback time cross-check (host sink callback_ns vs consumer accounting)
    if abs(a["callback_ms"] - expected_cb_ms) <= tol:
        add("callback_time_ms", round(expected_cb_ms, 6), a["callback_ms"],
            "consumer accounting callback_ms", "match")
    elif not frame_steps and ts["sink_callback_ns"] > 0:
        add("callback_time_ms", round(expected_cb_ms, 6), a["callback_ms"],
            "consumer accounting callback_ms", "missing_rendered_as_zero",
            f"snapshot callback_ns={snapshot.get('callback_ns')} > 0 but accounting sums no step frame")
    else:
        add("callback_time_ms", round(expected_cb_ms, 6), a["callback_ms"],
            "consumer accounting callback_ms", "mismatch")

    # 6. completion
    if a["step_frames"] == ts["steps_executed"]:
        add("steps_executed", ts["steps_executed"], a["step_frames"],
            "consumer step_frames", "match")
    elif a["step_frames"] == 0:
        add("steps_executed", ts["steps_executed"], a["step_frames"],
            "consumer step_frames", "missing_rendered_as_zero",
            "step emitted no frame because record_count=0 status=0 draft_work=false")
    else:
        add("steps_executed", ts["steps_executed"], a["step_frames"],
            "consumer step_frames", "mismatch")

    if frame_statuses == ts["step_statuses"]:
        add("step_statuses", ts["step_statuses"], frame_statuses, "frames.steps.status", "match")
    elif not frame_statuses:
        add("step_statuses", ts["step_statuses"], frame_statuses, "frames.steps.status",
            "missing_rendered_as_zero", "no step frame; host step returned status 0")
    else:
        add("step_statuses", ts["step_statuses"], frame_statuses, "frames.steps.status", "mismatch")

    add("failed_steps", ts["failed_steps"], snapshot.get("failed_steps"), "final.failed_steps",
        "match" if ts["failed_steps"] == snapshot.get("failed_steps") else "mismatch")
    add("failed_streams", expected_failed, snapshot.get("failed_streams"), "final.failed_streams",
        "match" if expected_failed == snapshot.get("failed_streams") else "mismatch")
    add("decode_streams", expected_decode, snapshot.get("decode_streams"), "final.decode_streams",
        "match" if expected_decode == snapshot.get("decode_streams") else
        ("missing_rendered_as_zero" if mode == "prefill" else "mismatch"))

    drain_complete = drain.get("complete") if drain is not None else None
    if drain_complete == ts["drain_complete_arg"]:
        add("drain_frame_complete", ts["drain_complete_arg"], drain_complete, "frames.drain.complete", "match")
    elif drain is None:
        add("drain_frame_complete", ts["drain_complete_arg"], None, "frames.drain.complete",
            "missing_frame",
            f"emit_drain(complete={str(ts['drain_complete_arg']).lower()}) returned "
            f"{str(ts['drain_return']).lower()} and emitted no drain frame; snapshot drain_ok="
            f"{snapshot.get('drain_ok')} final_complete={snapshot.get('final_complete')}; "
            "consumer reports missing_terminal/errors")
    else:
        add("drain_frame_complete", ts["drain_complete_arg"], drain_complete,
            "frames.drain.complete", "mismatch")

    add("snapshot_drain_ok", ts["drain_return"], snapshot.get("drain_ok"), "final.drain_ok",
        "match" if ts["drain_return"] == snapshot.get("drain_ok") else "mismatch")
    add("snapshot_final_complete", ts["drain_complete_arg"], snapshot.get("final_complete"),
        "final.final_complete",
        "match" if ts["drain_complete_arg"] == snapshot.get("final_complete") else "mismatch")
    add("snapshot_steps", ts["steps_executed"], snapshot.get("steps"), "final.steps",
        "match" if ts["steps_executed"] == snapshot.get("steps") else
        ("missing_rendered_as_zero" if snapshot.get("steps") == 0 else "mismatch"))
    add("snapshot_engine_steps", ts["engine_step_counter"], snapshot.get("drain_engine_steps"),
        "final.drain_engine_steps",
        "match" if ts["engine_step_counter"] == snapshot.get("drain_engine_steps") else "mismatch")

    # separate assertions/invariants (not discrepancy order)
    ledger_problems = []
    off = 0
    for idx, (o, sz) in enumerate(zip(frames, sizes), start=1):
        if o.get("event") in HEALTH:
            if o.get("records_written") != idx - 1:
                ledger_problems.append(f"line {idx}: records_written {o.get('records_written')} != {idx - 1}")
            if o.get("bytes_written") != off:
                ledger_problems.append(f"line {idx}: bytes_written {o.get('bytes_written')} != {off}")
            att, wr, fr, wf = (o.get("records_attempted"), o.get("records_written"),
                               o.get("frames_dropped"), o.get("write_failures"))
            if None not in (att, wr, fr, wf) and att != wr + fr + wf:
                ledger_problems.append(f"line {idx}: record ledger {wr}+{fr}+{wf} != {att}")
        off += sz
    if snapshot.get("records_written") != len(frames):
        ledger_problems.append(f"snapshot records_written {snapshot.get('records_written')} != {len(frames)}")
    if snapshot.get("bytes_written") != off:
        ledger_problems.append(f"snapshot bytes_written {snapshot.get('bytes_written')} != {off}")
    if snapshot.get("final") is not True:
        ledger_problems.append("snapshot final is not true")
    if snapshot.get("post_final_publishes") != 0:
        ledger_problems.append("snapshot post_final_publishes != 0")
    if snapshot.get("callback_ns") != ts["sink_callback_ns"]:
        ledger_problems.append(
            f"snapshot callback_ns {snapshot.get('callback_ns')} != sum host sink_callback_ns "
            f"{ts['sink_callback_ns']}")

    discrepancies = [it for it in items if it["discrepancy"]]
    first = discrepancies[0] if discrepancies else None
    captures = {
        "frames": len(frames),
        "bytes": captured_bytes,
        "events": consumer["events"],
        "last_health_ledger": next(
            ({k: o.get(k) for k in ("records_written", "bytes_written", "frames_dropped",
                                    "write_failures", "dropped_records")}
             for o in reversed(frames) if o.get("event") in HEALTH), None),
        "snapshot_final_publish": {k: snapshot.get(k) for k in (
            "final", "drain_ok", "final_complete", "records_attempted", "records_written",
            "bytes_attempted", "bytes_written", "frames_dropped", "write_failures",
            "post_final_publishes", "steps", "committed", "failed_steps", "failed_streams",
            "decode_streams", "delivery_accepted", "delivery_refused", "delivery_suppressed",
            "delivery_unattempted", "delivery_streams", "delivery_incomplete_streams",
            "callback_ns", "drain_engine_steps", "split_summary_missing", "split_end_missing",
            "detail_dropped")},
    }
    return {
        "mode": mode, "class": cls,
        "host_truth": ts,
        "host_stderr": stderr.strip(),
        "frames": captures,
        "captured_bytes": captured_bytes,
        "snapshot": snapshot,
        "consumer": {
            "verdict": consumer["verdict"],
            "validation_errors": consumer["validation_errors"],
            "loss_findings": consumer["loss_findings"],
            "gaps": consumer["gaps"],
            "events": consumer["events"],
            "accounting": a,
            "runs": consumer["runs"],
            "findings": [{"severity": f["severity"], "code": f["code"], "message": f["message"]}
                         for f in consumer["findings"]],
        },
        "d90_exit": d90_rc,
        "comparisons": items,
        "first_discrepancy": first,
        "discrepancy_count": len(discrepancies),
        "ledger_problems": ledger_problems,
    }


def dump_coherent(frames, snapshot, out_dir, tag, mutations=()):
    """Write frames/snapshot with a coherent frame ledger and synced snapshot byte totals."""
    fr = copy.deepcopy(frames)
    ss = copy.deepcopy(snapshot)
    recs = 0
    nbytes = 0
    lines = []
    for obj in fr:
        if obj.get("event") in HEALTH:
            obj["records_attempted"] = recs
            obj["records_written"] = recs
            obj["frames_dropped"] = 0
            obj["write_failures"] = 0
            obj["dropped_records"] = 0
            obj["bytes_attempted"] = nbytes
            obj["bytes_written"] = nbytes
            obj["bytes_dropped"] = 0
            obj["partial_messages"] = 0
            obj["output_failed"] = False
            obj["output_errno"] = 0
        # apply frame mutations after the standard ledger rebuild
        for m in mutations:
            if m.get("target") == "snapshot":
                continue
            if m.get("drop_disclosed"):
                if obj.get("event") in HEALTH:
                    obj["frames_dropped"] = 1
                    obj["dropped_records"] = 1
                    obj["records_attempted"] = obj["records_written"] + 1
                continue
            if obj.get("event") != m["target"]:
                continue
            cell = obj
            if m.get("parent"):
                cell = obj[m["parent"]]
            if m.get("outcome"):
                recs_hit = [r for r in obj.get("slots", []) if r.get("outcome") == m["outcome"]]
                if not recs_hit:
                    raise RuntimeError(f"mutation {tag}: no record outcome {m['outcome']}")
                for r in recs_hit:
                    if m.get("null_to") is not None:
                        if r.get(m["field"]) is not None:
                            raise RuntimeError(f"mutation {tag}: {m['field']} not null")
                        r[m["field"]] = m["null_to"]
                    else:
                        r[m["field"]] = r[m["field"]] + m["delta"]
                continue
            if m.get("null_to") is not None:
                if cell.get(m["field"]) is not None:
                    raise RuntimeError(f"mutation {tag}: {m['field']} not null")
                cell[m["field"]] = m["null_to"]
            else:
                cell[m["field"]] = cell[m["field"]] + m["delta"]
        line = json.dumps(obj, separators=(",", ":")).encode()
        lines.append(line)
        recs += 1
        nbytes += len(line) + 1
    # snapshot mutations applied after frame totals are known
    for m in mutations:
        if m.get("target") != "snapshot":
            continue
        if m.get("null_to") is not None:
            ss[m["field"]] = m["null_to"]
        else:
            ss[m["field"]] = ss[m["field"]] + m["delta"]
    ss["records_attempted"] = recs
    ss["records_written"] = recs
    ss["bytes_attempted"] = nbytes
    ss["bytes_written"] = nbytes
    d = out_dir / tag
    d.mkdir(parents=True, exist_ok=True)
    (d / "capture").write_bytes(b"".join(ln + b"\n" for ln in lines))
    (d / "final").write_text(json.dumps(ss, separators=(",", ":")))
    return d


def run_mutation(v2, d90, build, tag, frames, snapshot, mutations, expect_clean):
    d = dump_coherent(frames, snapshot, build / "mutations", tag, mutations)
    p = sh([sys.executable, str(v2), str(d / "capture"), "--final-snapshot", str(d / "final"),
            "--json", str(d / "report.json")])
    rep = json.loads((d / "report.json").read_text())
    codes = [f["code"] for f in rep["findings"]]
    d90_rc = run_d90(d90, d / "capture")
    accepted = rep["verdict"] == "clean"
    return {
        "case": tag, "mutations": mutations, "verdict": rep["verdict"],
        "codes": codes, "d90_exit": d90_rc, "consumer_exit": p.returncode,
        "expect_clean": expect_clean, "ok": accepted == expect_clean,
        "errors": rep["validation_errors"], "losses": rep["loss_findings"],
        "gaps": rep["gaps"],
    }


def main():
    if len(sys.argv) != 3:
        print("usage: account.py BUILD_DIR CYCLE_DIR", file=sys.stderr)
        return 2
    build = pathlib.Path(sys.argv[1]).resolve()
    cycle = pathlib.Path(sys.argv[2]).resolve()
    v2 = cycle / "compare-v1/mf3/consumer/validate_frames_v2.py"
    d90 = cycle / "d90/validate_frames.py"
    base_dirs = {}
    base = {}
    mode_results = []
    failures = []

    for mode, fault, cls in MODES:
        d, truth, stderr = run_host(build, mode, fault, "runs")
        frames, sizes, cbytes = load_capture(d / "capture")
        snapshot = json.loads((d / "final").read_text())
        exit_rc, consumer = run_consumer(v2, d)
        d90_rc = run_d90(d90, d / "capture")
        res = compare_mode(mode, cls, truth, frames, sizes, cbytes, snapshot, consumer,
                           d90_rc, stderr)
        res["consumer_exit_code"] = exit_rc
        res["first_discrepancy"] = res["first_discrepancy"]
        base_dirs[mode] = d
        base[mode] = {"frames": frames, "snapshot": snapshot, "truth": truth,
                      "consumer": consumer, "result": res}
        mode_results.append(res)
        if res["ledger_problems"]:
            failures.append(f"{mode}: ledger problems {res['ledger_problems']}")
        if res["host_truth"]["sink_callback_ns"] != snapshot.get("callback_ns"):
            failures.append(f"{mode}: snapshot callback_ns mismatch")

    # positive gate: inline and split clean before interpreting negatives
    gate_ok = (base["normal"]["consumer"]["verdict"] == "clean"
               and base["split"]["consumer"]["verdict"] == "clean")
    if not gate_ok:
        failures.append("positive gate failed: normal/split not clean; mutations not interpreted")
    for mode in ("normal", "split", "reuse", "refuse", "absent", "throw", "prefill"):
        if base[mode]["consumer"]["verdict"] != "clean":
            failures.append(f"{mode}: expected clean capture, got {base[mode]['consumer']['verdict']}")
    if base["incomplete"]["consumer"]["verdict"] != "errors":
        failures.append(f"incomplete: expected errors, got {base['incomplete']['consumer']['verdict']}")
    for mode, _, _ in MODES:
        if base[mode]["result"]["d90_exit"] != 0:
            failures.append(f"{mode}: d90 negative control unexpectedly rejected rc={base[mode]['result']['d90_exit']}")

    # rerun count stability (timing fields vary; counts/verdicts must not)
    rerun_ok = True
    for mode, fault, cls in MODES:
        d2, truth2, stderr2 = run_host(build, mode, fault, "rerun")
        frames2, sizes2, cbytes2 = load_capture(d2 / "capture")
        snap2 = json.loads((d2 / "final").read_text())
        rc2, cons2 = run_consumer(v2, d2)
        t1 = truth_summary(base[mode]["truth"])
        t2 = truth_summary(truth2)
        t1.pop("sink_callback_ns")
        t2.pop("sink_callback_ns")
        a1 = dict(base[mode]["consumer"]["accounting"][next(iter(base[mode]["consumer"]["accounting"]))])
        a2 = dict(cons2["accounting"][next(iter(cons2["accounting"]))])
        a1.pop("callback_ms")
        a2.pop("callback_ms")
        snap_keys = ("steps", "committed", "failed_steps", "failed_streams", "decode_streams",
                     "delivery_accepted", "delivery_refused", "delivery_suppressed",
                     "delivery_unattempted", "delivery_streams", "delivery_incomplete_streams",
                     "final", "drain_ok", "final_complete", "records_written")
        stable = (t1 == t2 and a1 == a2 and cons2["verdict"] == base[mode]["consumer"]["verdict"]
                  and [f["code"] for f in cons2["findings"]]
                  == [f["code"] for f in base[mode]["consumer"]["findings"]]
                  and cons2["events"] == base[mode]["consumer"]["events"]
                  and all(snap2.get(k) == base[mode]["snapshot"].get(k) for k in snap_keys))
        if not stable:
            rerun_ok = False
            failures.append(f"rerun count instability for {mode}")
    if not rerun_ok and not gate_ok:
        pass

    # client-evidence rival: clean capture does not imply delivery
    client_rival = {}
    for mode in ("normal", "absent", "refuse"):
        r = base[mode]["result"]
        client_rival[mode] = {
            "verdict": base[mode]["consumer"]["verdict"],
            "committed_tokens": r["consumer"]["accounting"]["committed_tokens"],
            "accepted": r["consumer"]["accounting"]["emitted_tokens_delivery_accepted"],
            "refused": r["consumer"]["accounting"]["refused_tokens"],
            "suppressed": r["consumer"]["accounting"]["suppressed_tokens"],
            "unattempted": r["consumer"]["accounting"]["unattempted_tokens"],
            "callback_ms": r["consumer"]["accounting"]["callback_ms"],
        }
    rival_disproved = (
        client_rival["normal"]["verdict"] == "clean"
        and client_rival["absent"]["verdict"] == "clean"
        and client_rival["refuse"]["verdict"] == "clean"
        and client_rival["normal"]["accepted"] == 4
        and client_rival["absent"]["accepted"] == 0
        and client_rival["absent"]["unattempted"] == 4
        and client_rival["refuse"]["accepted"] == 1
        and client_rival["refuse"]["refused"] == 1
        and client_rival["refuse"]["suppressed"] == 2
    )
    if not rival_disproved:
        failures.append("client-evidence rival check failed")

    # mutation matrix
    mutations = []
    if gate_ok:
        for tag, src_mode in (("normal_rebuild_control", "normal"),
                              ("split_rebuild_control", "split"),
                              ("throw_rebuild_control", "throw")):
            b = base[src_mode]
            r = run_mutation(v2, d90, build, tag, b["frames"], b["snapshot"], [], True)
            r["description"] = "coherent ledger rebuild with no semantic mutation"
            mutations.append(r)
            if not r["ok"]:
                failures.append(f"rebuild control {tag} rejected: {r['verdict']} {r['codes']}")
        normal, throw, refuse = "normal", "throw", "refuse"
        cases = [
            # checked frame fields, both directions
            ("normal_frame_step_committed_p1", normal, [{"target": "step", "field": "committed", "delta": 1}], False),
            ("normal_frame_step_committed_m1", normal, [{"target": "step", "field": "committed", "delta": -1}], False),
            ("normal_frame_step_delivery_accepted_p1", normal, [{"target": "step", "parent": "delivery", "field": "accepted", "delta": 1}], False),
            ("normal_frame_step_delivery_accepted_m1", normal, [{"target": "step", "parent": "delivery", "field": "accepted", "delta": -1}], False),
            ("normal_frame_drain_committed_p1", normal, [{"target": "drain", "field": "committed", "delta": 1}], False),
            ("normal_frame_drain_committed_m1", normal, [{"target": "drain", "field": "committed", "delta": -1}], False),
            ("normal_frame_drain_steps_p1", normal, [{"target": "drain", "field": "steps", "delta": 1}], False),
            ("normal_frame_drain_steps_m1", normal, [{"target": "drain", "field": "steps", "delta": -1}], False),
            ("normal_frame_drain_delivery_accepted_p1", normal, [{"target": "drain", "parent": "delivery", "field": "accepted", "delta": 1}], False),
            ("normal_frame_drain_delivery_accepted_m1", normal, [{"target": "drain", "parent": "delivery", "field": "accepted", "delta": -1}], False),
            ("refuse_frame_drain_delivery_refused_p1", refuse, [{"target": "drain", "parent": "delivery", "field": "refused", "delta": 1}], False),
            ("refuse_frame_drain_delivery_refused_m1", refuse, [{"target": "drain", "parent": "delivery", "field": "refused", "delta": -1}], False),
            ("throw_frame_drain_committed_p1", throw, [{"target": "drain", "field": "committed", "delta": 1}], False),
            ("throw_frame_drain_committed_m1", throw, [{"target": "drain", "field": "committed", "delta": -1}], False),
            # checked snapshot fields, both directions
            ("normal_snap_committed_p1", normal, [{"target": "snapshot", "field": "committed", "delta": 1}], False),
            ("normal_snap_committed_m1", normal, [{"target": "snapshot", "field": "committed", "delta": -1}], False),
            ("normal_snap_steps_p1", normal, [{"target": "snapshot", "field": "steps", "delta": 1}], False),
            ("normal_snap_steps_m1", normal, [{"target": "snapshot", "field": "steps", "delta": -1}], False),
            ("normal_snap_proposed_p1", normal, [{"target": "snapshot", "field": "proposed", "delta": 1}], False),
            ("normal_snap_proposed_m1", normal, [{"target": "snapshot", "field": "proposed", "delta": -1}], False),
            ("normal_snap_verify_rows_p1", normal, [{"target": "snapshot", "field": "verify_rows", "delta": 1}], False),
            ("normal_snap_verify_rows_m1", normal, [{"target": "snapshot", "field": "verify_rows", "delta": -1}], False),
            ("normal_snap_delivery_accepted_p1", normal, [{"target": "snapshot", "field": "delivery_accepted", "delta": 1}], False),
            ("normal_snap_delivery_accepted_m1", normal, [{"target": "snapshot", "field": "delivery_accepted", "delta": -1}], False),
            ("throw_snap_delivery_accepted_p1", throw, [{"target": "snapshot", "field": "delivery_accepted", "delta": 1}], False),
            ("throw_snap_delivery_accepted_m1", throw, [{"target": "snapshot", "field": "delivery_accepted", "delta": -1}], False),
            # unchecked completion fields: both directions accepted clean (gaps)
            ("throw_frame_drain_failed_steps_p1", throw, [{"target": "drain", "field": "failed_steps", "delta": 1}], True),
            ("throw_frame_drain_failed_steps_m1", throw, [{"target": "drain", "field": "failed_steps", "delta": -1}], True),
            ("throw_frame_drain_failed_streams_p1", throw, [{"target": "drain", "field": "failed_streams", "delta": 1}], True),
            ("throw_frame_drain_failed_streams_m1", throw, [{"target": "drain", "field": "failed_streams", "delta": -1}], True),
            ("throw_frame_drain_decode_streams_p1", throw, [{"target": "drain", "field": "decode_streams", "delta": 1}], True),
            ("throw_frame_drain_decode_streams_m1", throw, [{"target": "drain", "field": "decode_streams", "delta": -1}], True),
            ("throw_frame_drain_spec_streams_p1", throw, [{"target": "drain", "field": "spec_streams", "delta": 1}], True),
            ("throw_frame_drain_spec_streams_m1", throw, [{"target": "drain", "field": "spec_streams", "delta": -1}], True),
            ("throw_snap_failed_steps_p1", throw, [{"target": "snapshot", "field": "failed_steps", "delta": 1}], True),
            ("throw_snap_failed_steps_m1", throw, [{"target": "snapshot", "field": "failed_steps", "delta": -1}], True),
            ("throw_snap_failed_streams_p1", throw, [{"target": "snapshot", "field": "failed_streams", "delta": 1}], True),
            ("throw_snap_failed_streams_m1", throw, [{"target": "snapshot", "field": "failed_streams", "delta": -1}], True),
            ("throw_snap_decode_streams_p1", throw, [{"target": "snapshot", "field": "decode_streams", "delta": 1}], True),
            ("throw_snap_decode_streams_m1", throw, [{"target": "snapshot", "field": "decode_streams", "delta": -1}], True),
            ("throw_snap_accepted_p1", throw, [{"target": "snapshot", "field": "accepted", "delta": 1}], True),
            ("throw_snap_accepted_m1", throw, [{"target": "snapshot", "field": "accepted", "delta": -1}], True),
            ("throw_snap_delivery_streams_p1", throw, [{"target": "snapshot", "field": "delivery_streams", "delta": 1}], True),
            ("throw_snap_delivery_streams_m1", throw, [{"target": "snapshot", "field": "delivery_streams", "delta": -1}], True),
            ("throw_step_failed_K_p1", throw, [{"target": "step", "outcome": "failed", "field": "K", "delta": 1}], True),
            ("throw_step_failed_K_m1", throw, [{"target": "step", "outcome": "failed", "field": "K", "delta": -1}], True),
            ("throw_step_failed_M_p1", throw, [{"target": "step", "outcome": "failed", "field": "M", "delta": 1}], True),
            ("throw_step_failed_M_m1", throw, [{"target": "step", "outcome": "failed", "field": "M", "delta": -1}], True),
            ("throw_step_failed_planned_proposed_p1", throw, [{"target": "step", "outcome": "failed", "field": "planned_proposed", "delta": 1}], True),
            ("throw_step_failed_planned_proposed_m1", throw, [{"target": "step", "outcome": "failed", "field": "planned_proposed", "delta": -1}], True),
            ("throw_step_failed_planned_verify_rows_p1", throw, [{"target": "step", "outcome": "failed", "field": "planned_verify_rows", "delta": 1}], True),
            ("throw_step_failed_planned_verify_rows_m1", throw, [{"target": "step", "outcome": "failed", "field": "planned_verify_rows", "delta": -1}], True),
            ("normal_snap_failed_steps_p1", normal, [{"target": "snapshot", "field": "failed_steps", "delta": 1}], True),
            ("normal_snap_delivery_streams_p1", normal, [{"target": "snapshot", "field": "delivery_streams", "delta": 1}], True),
            ("normal_snap_delivery_incomplete_streams_p1", normal, [{"target": "snapshot", "field": "delivery_incomplete_streams", "delta": 1}], True),
            ("absent_snap_delivery_incomplete_streams_p1", "absent", [{"target": "snapshot", "field": "delivery_incomplete_streams", "delta": 1}], True),
        ]
        for tag, src_mode, muts, expect_clean in cases:
            b = base[src_mode]
            mutations.append(run_mutation(v2, d90, build, tag, b["frames"], b["snapshot"],
                                          muts, expect_clean))
            if not mutations[-1]["ok"]:
                failures.append(f"mutation {tag}: verdict {mutations[-1]['verdict']} expect_clean={expect_clean}")

        # explicit accepted inconsistent pair: frame drain says 0 failed steps,
        # snapshot says 2, while step frame carries failed record/status=4 and
        # host truth has 1 failed step, 1 failed stream.
        pair_muts = [
            {"target": "drain", "field": "failed_steps", "delta": -1},   # 1 -> 0
            {"target": "snapshot", "field": "failed_steps", "delta": 1},  # 1 -> 2
        ]
        pair = run_mutation(v2, d90, build, "throw_accepted_inconsistent_pair",
                            base[throw]["frames"], base[throw]["snapshot"], pair_muts, True)
        pair["description"] = ("frame drain.failed_steps=0, snapshot.failed_steps=2; step status=4, "
                               "outcomes.failed=1, host truth failed_steps=1; pair is mutually inconsistent")
        pair["mutually_inconsistent"] = True
        mutations.append(pair)
        if not pair["ok"]:
            failures.append("accepted inconsistent pair was not accepted")

        # unknown stays unknown: failed record null -> 0 must be rejected
        for field in ("committed", "delivered_accepted"):
            tag = f"throw_failed_{field}_null_to_zero"
            m = [{"target": "step", "outcome": "failed", "field": field, "null_to": 0}]
            r = run_mutation(v2, d90, build, tag, base[throw]["frames"], base[throw]["snapshot"], m, False)
            r["expect_codes"] = ["unknown_as_value"]
            if "unknown_as_value" not in r["codes"]:
                failures.append(f"{tag}: missing unknown_as_value, got {r['codes']}")
            mutations.append(r)

        # disclosed drop stays lost (frame ledger only; snapshot drop not set)
        drop = run_mutation(v2, d90, build, "normal_frame_disclosed_drop",
                            base[normal]["frames"], base[normal]["snapshot"],
                            [{"drop_disclosed": True}], False)
        drop["expect_codes"] = ["producer_drop"]
        if drop["verdict"] != "loss" or "producer_drop" not in drop["codes"]:
            failures.append(f"disclosed drop not rejected as loss: {drop['verdict']} {drop['codes']}")
        mutations.append(drop)

        # negative counts accepted clean (unsigned validation gap)
        for tag, src, muts in (
            ("normal_snap_delivery_refused_minus1",
             normal, [{"target": "snapshot", "field": "delivery_refused", "delta": -1}]),
            ("normal_frame_drain_delivery_refused_minus1",
             normal, [{"target": "drain", "parent": "delivery", "field": "refused", "delta": -1}]),
        ):
            r = run_mutation(v2, d90, build, tag, base[src]["frames"], base[src]["snapshot"], muts, True)
            r["description"] = "negative count accepted clean (non-uint skipped by consumer)"
            mutations.append(r)
            if not r["ok"]:
                failures.append(f"negative-count case {tag}: verdict {r['verdict']}")

    # d90 negative control summary
    base_d90_all_accept = all(base[m]["result"]["d90_exit"] == 0 for m, _, _ in MODES)
    d90_accepted_negatives = sum(1 for m in mutations if m["d90_exit"] == 0)
    mf3_rejected_checked = sum(1 for m in mutations if not m["expect_clean"] and m["verdict"] != "clean")
    d90_missed_checked = sum(1 for m in mutations if not m["expect_clean"]
                             and m["verdict"] != "clean" and m["d90_exit"] == 0)
    if d90_missed_checked < 1:
        failures.append("d90 negative control too weak: missed no checked negative")
    if not base_d90_all_accept:
        failures.append("d90 rejected a base capture")

    # first discrepancy overall in mode order
    first_overall = None
    for r in mode_results:
        if r["first_discrepancy"]:
            first_overall = {
                "mode": r["mode"], "class": r["class"],
                "field": r["first_discrepancy"]["field"],
                "host": r["first_discrepancy"]["host"],
                "observed": r["first_discrepancy"]["observed"],
                "status": r["first_discrepancy"]["status"],
                "source": r["first_discrepancy"]["source"],
                "note": r["first_discrepancy"]["note"],
            }
            break

    results = {
        "inputs": {
            "cycle": str(cycle),
            "producer": "pinned/f15/candidate + compare-v1/mf2/patch/mf2_producer_accounting.patch",
            "consumer": "compare-v1/mf3/consumer/validate_frames_v2.py",
            "d90": "d90/validate_frames.py",
        },
        "positive_gate": {"normal_clean": base["normal"]["consumer"]["verdict"] == "clean",
                          "split_clean": base["split"]["consumer"]["verdict"] == "clean",
                          "ok": gate_ok},
        "modes": mode_results,
        "first_discrepancy_overall": first_overall,
        "client_evidence_rival": {"rows": client_rival, "clean_implies_delivery_disproved": rival_disproved},
        "rerun_count_stability": rerun_ok,
        "mutations": mutations,
        "negative_control_d90": {
            "base_all_accepted": base_d90_all_accept,
            "mutation_cases": len(mutations),
            "d90_accepted_mutations": d90_accepted_negatives,
            "checked_negatives_rejected_by_mf3": mf3_rejected_checked,
            "checked_negatives_missed_by_d90": d90_missed_checked,
        },
        "failures": failures,
    }
    (OUT_DIR / "results.json").write_text(json.dumps(results, indent=1))

    # concise stdout evidence
    print("mode/class                   host_hist host_ack host_ref host_del_acc | cons_comm cons_acc cons_ref cons_sup cons_una | steps h/f/s | verdict d90 | first_discrepancy")
    for r in mode_results:
        t = r["host_truth"]
        a = r["consumer"]["accounting"]
        fd = r["first_discrepancy"]
        fdtxt = "none" if fd is None else f"{fd['field']}: host={fd['host']} observed={fd['observed']} [{fd['status']}]"
        f = r["frames"]["snapshot_final_publish"]
        print(f"{r['mode']+'/'+r['class']:<28} {t['history_len']:>9} {t['callbacks_ack']:>8} "
              f"{t['callbacks_refused']:>8} {t['sink_accepted']:>12} | "
              f"{a['committed_tokens']:>9} {a['emitted_tokens_delivery_accepted']:>8} "
              f"{a['refused_tokens']:>8} {a['suppressed_tokens']:>8} {a['unattempted_tokens']:>8} | "
              f"{a['step_frames']}/{f['failed_steps']}/{f['failed_streams']} | "
              f"{r['consumer']['verdict']:<7} {r['d90_exit']} | {fdtxt}")
        if fd is not None:
            print(f"    note: {fd['note']}")
    print(f"first_discrepancy_overall: {first_overall}")
    print(f"client_evidence_rival_disproved: {rival_disproved}")
    print(f"rerun_count_stability: {rerun_ok}")
    ok_mut = sum(1 for m in mutations if m["ok"])
    print(f"mutations: {ok_mut}/{len(mutations)} matched expectation; "
          f"accepted_clean_gaps={sum(1 for m in mutations if m['expect_clean'] and m['verdict']=='clean')}; "
          f"d90_accepted={d90_accepted_negatives}/{len(mutations)}, "
          f"d90_missed_checked={d90_missed_checked}/{mf3_rejected_checked}")
    print(f"failures: {len(failures)}")
    for f in failures:
        print("  FAIL:", f)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
