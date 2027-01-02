#!/usr/bin/env python3
"""D235 deterministic delivery oracle + read-only paired-scorer integration check.

Writes only under the supplied artifacts directory. Imports pinned scorers read-only;
never executes subprocesses, opens sockets, or edits inputs. Run under core lock 3.
"""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import importlib.util
import io
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
_ORACLE_SPEC = importlib.util.spec_from_file_location(
    "d235_oracle", str(HERE / "oracle.py"))
if _ORACLE_SPEC is None or _ORACLE_SPEC.loader is None:
    raise RuntimeError("cannot load local oracle")
O = importlib.util.module_from_spec(_ORACLE_SPEC)
sys.modules["d235_oracle"] = O
_ORACLE_SPEC.loader.exec_module(O)

SECOND = O.SECOND_NS
WINDOW = O.WINDOW_NS


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for block in iter(lambda: fh.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_module(name, path, *, redirect_stdout=False, register=True):
    path = Path(path)
    spec = importlib.util.spec_from_file_location(name, str(path))
    if spec is None or spec.loader is None:
        raise RuntimeError("cannot load %s" % path)
    mod = importlib.util.module_from_spec(spec)
    if register:
        sys.modules[name] = mod
    stream = io.StringIO() if redirect_stdout else None
    if stream is not None:
        with contextlib.redirect_stdout(stream):
            spec.loader.exec_module(mod)
    else:
        spec.loader.exec_module(mod)
    return mod


def _jsonable(obj):
    if isinstance(obj, dict):
        return {str(k): _jsonable(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_jsonable(v) for v in obj]
    if isinstance(obj, (set, frozenset)):
        return sorted(_jsonable(v) for v in obj)
    return obj


def call_json(fn):
    try:
        return {"ok": True, "value": _jsonable(fn())}
    except Exception as exc:  # preserve exact refusal for report
        return {"ok": False, "error": "%s: %s" % (type(exc).__name__, exc)}


def ticks_from_session(session):
    if "client_chunks" in session:
        return O._chunks_to_ticks(session["client_chunks"])
    return list(session["client_ticks"])


def md1_scrub(result):
    out = {}
    if result.get("ok"):
        val = result["value"]
        if isinstance(val, dict):
            for k in ("eligible_10s", "worst_10s_tokens", "worst_10s_tok_s",
                      "passed_400", "witness_offset_s", "reason"):
                out[k] = val.get(k)
        else:
            out["value"] = val
    else:
        out["error"] = result["error"]
    return out


def delivery_scrub(result):
    if not result.get("ok"):
        return {"ok": False, "error": result["error"]}
    val = result["value"]
    return {"ok": True, **{k: val.get(k) for k in (
        "floor", "censored", "floor_ok", "rate_ok", "rate_ok_num",
        "stall_ns", "p99_ns", "tokens", "span_ns")}}


def stream_state_scrub(result):
    if not result.get("ok"):
        return {"ok": False, "error": result["error"]}
    val = result["value"]
    delivery = val.get("delivery", {})
    out = {"ok": True, "complete": val.get("complete"),
           "active_ns": val.get("active_ns"), "elapsed_ns": val.get("elapsed_ns"),
           "speed": val.get("speed"), "interrupted": delivery.get("interrupted"),
           "attempts": delivery.get("attempts"), "raw_ticks": val.get("raw_ticks"),
           "restored": val.get("restored"),
           "delivery": delivery_scrub({"ok": True, "value": delivery})}
    return out


def balanced_scrub(result):
    if not result.get("ok"):
        return {"ok": False, "error": result["error"]}
    val = result["value"]
    return {"ok": True, **{k: val.get(k) for k in (
        "verdict", "delivery_ok", "delivery_issues", "issues", "reasons",
        "adequate", "n_pairs", "valid_pairs", "ratio", "ci", "qualified")}}


def make_d133_row(pair, arm, stream, start, end, ticks, status="stop",
                  work_target=None, complete_time=None):
    return {
        "pair": pair, "arm": arm, "stream": stream, "path": "warm",
        "work_target": len(ticks) if work_target is None else work_target,
        "status": status,
        "arrival": start, "admit": start, "prefill_begin": start,
        "prefill_end": start, "active_begin": start, "active_end": end,
        "complete_time": end if complete_time is None else complete_time,
        "engine_ticks": list(ticks), "callback_ticks": list(ticks),
        "client_ticks": list(ticks), "steps": max(1, len(ticks)),
        "rollback": [],
    }


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--q", default="/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1")
    ap.add_argument("--pinned", default="/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/md4")
    ap.add_argument("--artifacts", default=str(HERE / "artifacts"))
    args = ap.parse_args(argv)
    q = Path(args.q)
    pinned = Path(args.pinned)
    art = Path(args.artifacts)
    art.mkdir(parents=True, exist_ok=True)

    input_files = {
        "events.md": q / "events.md",
        "md1/src/md1_controller.py": q / "md1/src/md1_controller.py",
        "md1/src/md1_fixture.py": q / "md1/src/md1_fixture.py",
        "d188/md1_controller_delta.patch": q / "d188/md1_controller_delta.patch",
        "md2/md2_events.md": q / "md2/md2_events.md",
        "b-worker/oracle.py": q / "b-worker/oracle.py",
        "b-worker/debt.rs": q / "b-worker/debt.rs",
        "b-worker/PLAN.md": q / "b-worker/PLAN.md",
        "pinned/md4/candidate/scratch/md1/src/md1_controller.py":
            pinned / "candidate/scratch/md1/src/md1_controller.py",
        "pinned/md4/candidate/scratch/md1/src/md4_gate.py":
            pinned / "candidate/scratch/md1/src/md4_gate.py",
        "pinned/md4/candidate/scratch/vendor/a114/adjudicate.py":
            pinned / "candidate/scratch/vendor/a114/adjudicate.py",
        "pinned/md4/candidate/scratch/vendor/d133/oracle.py":
            pinned / "candidate/scratch/vendor/d133/oracle.py",
    }
    expected_hashes = {
        "events.md": "98144eaef0ad50ebc344cadb815d2447e078c10e89709aa81e5d62c6a692f03d",
        "md1/src/md1_controller.py": "ee3336da538cdedc7df7f769eb9819fe0da9d19c3fdfcff4b0f2c4a32b0fe8c2",
        "md1/src/md1_fixture.py": "01a8a7d3d31da49d553505ad0d0e2a0bce87e95b8935a731559386784530fe68",
        "d188/md1_controller_delta.patch": "0db2bb0dda3e8936e5f69584e9adcb659b5719663252c7bab5b285b291a02620",
        "md2/md2_events.md": "13d74bfa3743fc873d625a935770d9f817898b2fc69a2b8e760e77039c982aef",
        "b-worker/oracle.py": "1969da8e6c82b19d3df1eef7138c525c16ac23369a282ba4840563db5ae22327",
        "b-worker/debt.rs": "5f43d51d38a3c3ad224f203164aea8511ecdbd149bb55fe35f6d4235b9fa47c3",
        "pinned/md4/candidate/scratch/md1/src/md1_controller.py":
            "80254210c95856ff5bbf126f3069466647eb27ee95b1a8887de99cca0fcaa60e",
        "pinned/md4/candidate/scratch/md1/src/md4_gate.py":
            "2f2fcd2b630ead2d39ccc00a4cd6771975bbc2c99ebf4b86824e7195fb23e6a3",
        "pinned/md4/candidate/scratch/vendor/a114/adjudicate.py":
            "d9040522f414003a8136554dc92f056d950e7c1213b44761c5f95b5c1b2d3ba8",
        "pinned/md4/candidate/scratch/vendor/d133/oracle.py":
            "71c76063e7af980473ed726c414b10e4d9f82dfb4f028b9b8ab50b64bf74c7a5",
    }
    # md2_events.md is not in the old b-worker/d188 manifests; record its actual hash.
    input_hashes = {}
    for label, path in input_files.items():
        if not path.is_file():
            input_hashes[label] = {"exists": False}
            continue
        actual = sha256_file(path)
        input_hashes[label] = {"exists": True, "sha256": actual,
                               "matches_expected": actual == expected_hashes.get(label)}
    # Only verify pins whose values were read from the pinned manifests in this session.
    for label in ("events.md", "md1/src/md1_controller.py", "md1/src/md1_fixture.py",
                  "d188/md1_controller_delta.patch", "md2/md2_events.md",
                  "b-worker/oracle.py", "b-worker/debt.rs",
                  "pinned/md4/candidate/scratch/md1/src/md1_controller.py",
                  "pinned/md4/candidate/scratch/md1/src/md4_gate.py",
                  "pinned/md4/candidate/scratch/vendor/a114/adjudicate.py",
                  "pinned/md4/candidate/scratch/vendor/d133/oracle.py"):
        if not input_hashes[label].get("matches_expected", False):
            raise RuntimeError("input pin mismatch: %s %r" % (label, input_hashes[label]))

    # Load pinned Python scorers. md1_fixture is shared and hash-identical.
    fx = load_module("md1_fixture", q / "md1/src/md1_fixture.py")
    q_mc = load_module("q_md1_controller", q / "md1/src/md1_controller.py")
    pinned_mc = load_module("md1_controller",
                            pinned / "candidate/scratch/md1/src/md1_controller.py")
    a114 = load_module("a114_adjudicate",
                       pinned / "candidate/scratch/vendor/a114/adjudicate.py")
    d133 = load_module("d133_oracle",
                       pinned / "candidate/scratch/vendor/d133/oracle.py")
    bw = load_module("bw_oracle", q / "b-worker/oracle.py", redirect_stdout=True)
    md4_gate = load_module("md4_gate",
                           pinned / "candidate/scratch/md1/src/md4_gate.py")

    selfcheck = O.exhaustive_selfcheck()
    cases = O.build_corpus()
    corpus_audits = O.corpus_summary(cases)
    (art / "corpus.json").write_text(
        json.dumps({"cases": cases, "expected_and_audited": corpus_audits},
                   indent=2, sort_keys=True) + "\n", encoding="utf-8")

    comparison = {}
    differences = []
    for case in cases:
        case_out = {}
        for session in case["sessions"]:
            sid = session["session"]
            ticks = ticks_from_session(session)
            start = session["active_start_ns"]
            end = session["active_end_ns"]
            audit = O.audit_session(session)
            closed = O.audit_session_closed_end(session)
            md1_roll = call_json(lambda s=session, t=ticks: q_mc.rolling_10s(
                list(t), s["active_start_ns"], s["active_end_ns"]))
            if end - start >= WINDOW:
                inside = [t for t in ticks if start <= t < end]
                md1_worst = call_json(lambda: q_mc.worst_window(
                    sorted(inside), start, end))
            else:
                md1_worst = {"ok": False, "error": "ValueError: span shorter than window"}
            a114_res = call_json(lambda t=ticks: a114.delivery(
                list(t), start, end))
            d133_res = call_json(lambda t=ticks: d133.delivery(
                list(t), start, end))
            if end % 1000 == 0 and all(t % 1000 == 0 for t in ticks) and ticks:
                bw_res = call_json(lambda t=ticks: bw.check(
                    [x // 1000 for x in t], end // 1000))
            else:
                bw_res = {"ok": False,
                          "skipped": "b-worker oracle.check uses integer microseconds"
                                     + ("" if ticks else " and requires a first arrival")}
            row = {
                "oracle": audit,
                "oracle_closed_end": closed,
                "md1_rolling": md1_scrub(md1_roll),
                "md1_worst_window": (md1_worst if not md1_worst.get("ok")
                                     else {"ok": True,
                                           "floor": md1_worst["value"][0],
                                           "worst_start_ns": md1_worst["value"][1]}),
                "a114_delivery": delivery_scrub(a114_res),
                "d133_delivery": delivery_scrub(d133_res),
                "b_worker_check": (bw_res if bw_res.get("ok")
                                   else {"ok": False,
                                         "error": bw_res.get("error"),
                                         "skipped": bw_res.get("skipped")}),
            }
            case_out[sid] = row
            # Record concrete differences from the oracle floor/qualification.
            o_floor = audit["floor"]
            for name, entry in (("md1_worst_window", row["md1_worst_window"]),
                                ("a114_delivery", row["a114_delivery"]),
                                ("d133_delivery", row["d133_delivery"])):
                if entry.get("ok") and entry.get("floor") is not None:
                    if o_floor is not None and entry["floor"] != o_floor:
                        differences.append({"case": case["id"], "session": sid,
                                            "kind": "floor_mismatch", "scorer": name,
                                            "oracle_floor": o_floor,
                                            "scorer_floor": entry["floor"]})
                elif not entry.get("ok"):
                    differences.append({"case": case["id"], "session": sid,
                                        "kind": "scorer_refused", "scorer": name,
                                        "error": entry.get("error")})
            if row["b_worker_check"].get("ok"):
                bw_min, bw_bad = row["b_worker_check"]["value"]
                if o_floor is not None and bw_min != o_floor:
                    differences.append({"case": case["id"], "session": sid,
                                        "kind": "b_worker_floor_difference",
                                        "oracle_floor": o_floor,
                                        "b_worker_min": bw_min})
        comparison[case["id"]] = case_out

    # Full md1 fixture arm: delivery, status handling, domain projection, MD4 rows.
    manifest, rules, problems = q_mc.load_and_verify(
        q / "md1/manifest/comparison_manifest.json",
        q / "md1/manifest/decision_rules.json")
    if problems:
        raise RuntimeError("md1 manifest problems: %r" % problems)
    tree = manifest["original"]["tree_sha256"]
    base_run = fx.make_arm("original", tree, 0, "baseline", 1, 12345, {})
    analyses = {}
    arm_checks = {}
    for label, mc_mod in (("q_md1", q_mc), ("pinned_md4_md1", pinned_mc)):
        run = copy.deepcopy(base_run)
        an = mc_mod.analyse_arm(run, tree, rules)
        stream_compare = []
        for i in range(run["declared"]["streams"]):
            first = min(e["time_ns"] for e in run["events"]
                        if e["stream"] == i and e["kind"] == "first_engine_token")
            comp = [e["time_ns"] for e in run["events"]
                    if e["stream"] == i and e["kind"] == "completion"]
            chunks = [[e["time_ns"], int(e["tokens"])]
                      for e in sorted((x for x in run["events"]
                                       if x["stream"] == i
                                       and x["kind"] == "client_receipt"),
                                      key=lambda x: (x["time_ns"], x["tokens"]))]
            audit = O.audit_session({
                "session": "fixture-stream-%d" % i,
                "active_start_ns": first, "active_end_ns": comp[0],
                "completion_status": "ok", "complete": True,
                "client_chunks": chunks})
            md1_row = an["streams"][i]
            md1_floor = md1_row["rolling"].get("worst_10s_tokens")
            exact = q_mc.worst_window(
                [t for t in ticks_from_session({
                    "client_chunks": chunks}) if first <= t < comp[0]],
                first, comp[0])
            stream_compare.append({
                "stream": i,
                "md1_status": an["status"],
                "md1_delivered": md1_row.get("delivered_tokens"),
                "oracle_delivered": audit["delivered"],
                "md1_floor": md1_floor,
                "oracle_floor": audit["floor"],
                "floor_equal": md1_floor == audit["floor"],
                "md1_worst_start_ns": exact[1],
                "oracle_worst_start_ns": audit["worst_start_ns"],
                "worst_start_equal": exact[1] == audit["worst_start_ns"],
                "md1_max_stall_ns": md1_row.get("max_stall_ns"),
                "oracle_max_stall_ns": audit["max_stall_ns"],
                "md1_gap_p99_token_ns": md1_row.get("gap_p99_token_ns"),
                "md1_gap_p99_receipt_ns": md1_row.get("gap_p99_receipt_ns"),
                "oracle_p99_inter_arrival_ns": audit["p99_inter_arrival_ns"],
                "oracle_p99_with_edge_silence_ns": audit["p99_with_edge_silence_ns"],
                "oracle_p99_receipt_gap_ns": audit["p99_receipt_gap_ns"],
            })
        status_mutations = {}
        for status in ("cancel", "length"):
            mrun = copy.deepcopy(run)
            for e in mrun["events"]:
                if e["kind"] == "completion":
                    e["status"] = status
            man = mc_mod.analyse_arm(mrun, tree, rules)
            status_mutations[status] = {
                "status": man["status"],
                "gates_floor": man["gates"].get("floor"),
                "gates_evidence_complete": man["gates"].get("evidence_complete"),
                "stream_floors": [s["rolling"].get("worst_10s_tokens")
                                  for s in man["streams"]],
            }
        missing = copy.deepcopy(run)
        missing["events"] = [e for e in missing["events"]
                             if e["kind"] != "completion"]
        missing_an = mc_mod.analyse_arm(missing, tree, rules)
        status_mutations["missing_completion"] = {
            "status": missing_an["status"],
            "gates_evidence_complete": missing_an["gates"].get("evidence_complete"),
        }
        # Move engine commits and callbacks to each step start while keeping all
        # client receipts unchanged: delivery floor must not change.
        dom_run = copy.deepcopy(run)
        step_starts = {}
        for e in dom_run["events"]:
            if e["stream"] is not None and e["step"] is not None:
                key = (e["stream"], e["step"])
                step_starts[key] = min(step_starts.get(key, e["time_ns"]),
                                       e["time_ns"])
        for e in dom_run["events"]:
            if (e["kind"] in ("target_commit", "callback")
                    and e["stream"] is not None and e["step"] is not None):
                e["time_ns"] = step_starts[(e["stream"], e["step"])]
        dom_an = mc_mod.analyse_arm(dom_run, tree, rules)
        default_floors = [s["rolling"].get("worst_10s_tokens")
                          for s in an["streams"]]
        shifted_floors = [s["rolling"].get("worst_10s_tokens")
                          for s in dom_an["streams"]]
        domain_shift = {
            "status": dom_an["status"],
            "default_floors": default_floors,
            "shifted_floors": shifted_floors,
            "floor_unchanged": default_floors == shifted_floors,
        }
        # A receipt placed exactly at completion: md1 counts it as delivered/rate
        # but its rolling filter excludes it. Record status and counts.
        edge_run = copy.deepcopy(run)
        for e in edge_run["events"]:
            if e["stream"] == 0 and e["kind"] == "completion":
                completion_ns = e["time_ns"]
                break
        moved = None
        for e in reversed(edge_run["events"]):
            if e["stream"] == 0 and e["kind"] == "client_receipt":
                moved = dict(e)
                e["time_ns"] = completion_ns
                break
        edge_an = mc_mod.analyse_arm(edge_run, tree, rules)
        edge_stream = edge_an["streams"][0]
        edge_oracle = O.audit_session({
            "session": "edge-stream-0",
            "active_start_ns": min(e["time_ns"] for e in edge_run["events"]
                                   if e["stream"] == 0 and
                                   e["kind"] == "first_engine_token"),
            "active_end_ns": completion_ns,
            "completion_status": "ok", "complete": True,
            "client_chunks": [[e["time_ns"], int(e["tokens"])]
                              for e in sorted(
                                  (x for x in edge_run["events"]
                                   if x["stream"] == 0 and
                                   x["kind"] == "client_receipt"),
                                  key=lambda x: (x["time_ns"], x["tokens"]))],
        })
        arm_checks[label] = {
            "status_default": an["status"],
            "streams": stream_compare,
            "status_mutations": status_mutations,
            "domain_shift": domain_shift,
            "receipt_at_completion": {
                "moved_tokens": int(moved["tokens"]) if moved else None,
                "status": edge_an["status"],
                "delivered_tokens": edge_stream.get("delivered_tokens"),
                "floor": edge_stream["rolling"].get("worst_10s_tokens"),
                "max_stall_ns": edge_stream.get("max_stall_ns"),
                "oracle_edge": {
                    k: edge_oracle[k] for k in (
                        "status", "delivered_strict_half_open",
                        "end_edge_tokens", "rate_ok_strict_half_open",
                        "rate_ok_closed_end", "errors")
                },
            },
        }
        analyses[label] = an

    # MD4 projection of the md1 fixture arm: engine/callback/client separation.
    work_target = md4_gate.matched_work()
    analysis_for_rows = analyses["pinned_md4_md1"]
    rows = md4_gate.arm_rows(base_run, analysis_for_rows, "base", work_target)
    projection = {"work_target": work_target, "rows": []}
    for row in rows:
        stream = row["stream"]
        i = stream
        first = min(e["time_ns"] for e in base_run["events"]
                    if e["stream"] == i and e["kind"] == "first_engine_token")
        comp = [e["time_ns"] for e in base_run["events"]
                if e["stream"] == i and e["kind"] == "completion"][0]
        recs = sorted((e["time_ns"], int(e["tokens"]))
                      for e in base_run["events"]
                      if e["stream"] == i and e["kind"] == "client_receipt")
        client_expected = []
        for t, n in recs:
            client_expected.extend([t] * n)
        engine_expected = [e["time_ns"] for e in base_run["events"]
                           if e["stream"] == i and e["kind"] == "target_commit"]
        callback_expected = [e["time_ns"] for e in base_run["events"]
                             if e["stream"] == i and e["kind"] == "callback"]
        # Compression of expanded client ticks avoids a huge Oracle input.
        ticks = list(row["client_ticks"])
        audit = O.audit_session({
            "session": "md4-row-%d" % i,
            "active_start_ns": row["active_begin"],
            "active_end_ns": row["active_end"],
            "completion_status": "stop", "complete": True,
            "client_ticks": ticks,
        })
        projection["rows"].append({
            "stream": i,
            "client_len": len(row["client_ticks"]),
            "engine_len": len(row["engine_ticks"]),
            "callback_len": len(row["callback_ticks"]),
            "client_equals_receipts": list(row["client_ticks"]) == client_expected,
            "engine_equals_target_commits": list(row["engine_ticks"]) == engine_expected,
            "callback_equals_callbacks": list(row["callback_ticks"]) == callback_expected,
            "oracle_floor": audit["floor"],
            "md1_floor": analysis_for_rows["streams"][i]["rolling"].get("worst_10s_tokens"),
            "domain_lengths_distinct": len(row["client_ticks"]) != len(row["callback_ticks"]),
        })

    # d133 lower-level checks: short-span censored accepted by balanced; statuses;
    # validator accepts active_end tick but delivery rejects it.
    short_ticks = [0] * 400
    short_start, short_end = 0, WINDOW - 1
    short_audit = O.audit_session({
        "session": "short", "active_start_ns": short_start,
        "active_end_ns": short_end, "completion_status": "ok",
        "complete": True, "client_chunks": [[0, 400]]})
    short_row = make_d133_row(0, "base", 0, short_start, short_end, short_ticks)
    d133_validate_short = call_json(lambda: d133.validate_run(short_row))
    d133_state_short = call_json(lambda: d133.stream_state([short_row], "client"))
    short_campaign_rows = []
    for p in range(5):
        for arm in ("base", "candidate"):
            short_campaign_rows.append(
                make_d133_row(p, arm, 0, short_start, short_end, short_ticks))
    d133_balanced_short = call_json(lambda: d133.balanced(
        {"name": "d235_short", "runs": short_campaign_rows}, "client"))
    # Both arms censored (<10s) but different durations: d133 can still qualify a
    # 2x paired verdict because delivery_ok ignores censored windows.
    quick_rows = []
    for p in range(5):
        quick_rows.append(make_d133_row(p, "base", 0, 0, 8 * SECOND,
                                        [0] * 400))
        quick_rows.append(make_d133_row(p, "candidate", 0, 0, 4 * SECOND,
                                        [0] * 400))
    d133_balanced_qualified = call_json(lambda: d133.balanced(
        {"name": "d235_short_qualified", "runs": quick_rows}, "client"))

    end_ticks = [0] * 400 + [WINDOW]
    end_row = make_d133_row(0, "base", 0, 0, WINDOW, end_ticks)
    d133_validate_end = call_json(lambda: d133.validate_run(end_row))
    d133_state_end = call_json(lambda: d133.stream_state([end_row], "client"))
    a114_delivery_end = call_json(lambda: a114.delivery(end_ticks, 0, WINDOW))

    cancel_row = make_d133_row(0, "base", 0, 0, WINDOW, [0] * 400, status="cancel")
    length_row = make_d133_row(0, "base", 0, 0, WINDOW, [0] * 400, status="length")
    d133_cancel = call_json(lambda: d133.stream_state([cancel_row], "client"))
    d133_length = call_json(lambda: d133.stream_state([length_row], "client"))

    # b-worker: initial-silence case is checked from first arrival only.
    initial_session = next(s for s in O.build_corpus()
                           if s["id"] == "initial_silence")["sessions"][0]
    initial_ticks = ticks_from_session(initial_session)
    initial_oracle = O.audit_session(initial_session)
    initial_bw = call_json(lambda: bw.check(
        [t // 1000 for t in initial_ticks], initial_session["active_end_ns"] // 1000))
    dom_session = next(s for c in cases if c["id"] == "domains_distinguished"
                       for s in c["sessions"])
    dom_client = ticks_from_session(dom_session)
    dom_engine = list(dom_session.get("engine_ticks", []))
    dom_md1_client = md1_scrub(call_json(lambda: q_mc.rolling_10s(
        dom_client, 0, WINDOW)))
    dom_md1_engine = md1_scrub(call_json(lambda: q_mc.rolling_10s(
        dom_engine, 0, WINDOW)))
    dom_oracle = O.audit_session(dom_session)
    domain_checks = {
        "oracle_uses_client_only": {
            "floor": dom_oracle["floor"], "qualified": dom_oracle["qualified"],
            "engine_ticks_ignored": True},
        "md1_on_client_ticks": dom_md1_client,
        "md1_on_engine_ticks": dom_md1_engine,
        "domain_counterfactual_changes_floor": (
            dom_md1_client.get("worst_10s_tokens") !=
            dom_md1_engine.get("worst_10s_tokens")),
        "md4_arm_rows_domains": projection["rows"],
        "b_worker_scope": "Sink callback times only; no separate client arrival",
    }

    def conv(case_id, sid):
        row = comparison[case_id][sid]
        keys = ("status", "floor", "worst_start_ns", "rate_ok", "qualified",
                "censored", "delivered", "end_edge_tokens", "errors")
        return {"open": {k: row["oracle"][k] for k in keys},
                "closed": {k: row["oracle_closed_end"][k] for k in keys},
                "md1": row["md1_rolling"],
                "a114": row["a114_delivery"],
                "d133": row["d133_delivery"]}

    endpoint_conventions = {
        "directive": "rolling window exactly [s, s+width); s in [active_start, active_end-width]",
        "window_left_closed": conv("arrivals_400", "s0"),
        "window_right_open": conv("window_right_open_399_401", "s0"),
        "window_right_open_us": conv("us_window_right_open", "s0"),
        "candidate_right_limit": conv("span_10s_plus_1_right_limit", "s0"),
        "span_10s_minus_1_censored": conv("span_10s_minus_1", "s0"),
        "active_end_minus_1_counted": conv("active_end_minus_1_counted", "s0"),
        "active_end_exact": conv("active_end_exact_outside", "s0"),
        "active_end_rate_padding": conv("active_end_rate_padding", "s0"),
        "before_active_start": conv("before_active_start_invalid", "s0"),
        "disposition": (
            "Half-open window and inclusive right-limit start are directive-forced. "
            "Directive does not resolve active_end membership; strict [A,B) makes an "
            "end-edge receipt invalid, closed [A,B] admits it in delivered/rate but "
            "never in any [s,s+W) window. Existing code mixes conventions (md1 counts "
            "it in delivered/rate and returns ok; d133.validate_run accepts then "
            "stream_state rejects; a114.delivery rejects). Coordinator must pin one."
        ),
    }

    smallest = {
        "case": "span_10s_minus_1",
        "why": ("single chunk (400 tokens), active span 10s-1ns: no complete rolling "
                "window; oracle/md1/a114 mark censored/incomplete, while d133 "
                "balanced.delivery_ok remains true when rate_ok is true"),
        "oracle_status": short_audit["status"],
        "oracle_censored": short_audit["censored"],
        "oracle_rate_ok": short_audit["rate_ok"],
        "d133_stream_state_complete": (d133_state_short.get("value") or {}).get("complete")
        if d133_state_short.get("ok") else None,
        "d133_balanced_delivery_ok": (d133_balanced_short.get("value") or {}).get("delivery_ok")
        if d133_balanced_short.get("ok") else None,
        "d133_balanced_verdict": (d133_balanced_short.get("value") or {}).get("verdict")
        if d133_balanced_short.get("ok") else None,
        "d133_both_censored_2x_verdict": (
            balanced_scrub(d133_balanced_qualified).get("verdict")),
        "d133_both_censored_2x_delivery_ok": (
            balanced_scrub(d133_balanced_qualified).get("delivery_ok")),
        "d133_both_censored_2x_qualified": (
            balanced_scrub(d133_balanced_qualified).get("qualified")),
        "md1_rolling": comparison["span_10s_minus_1"]["s0"]["md1_rolling"],
        "a114_delivery": comparison["span_10s_minus_1"]["s0"]["a114_delivery"],
    }

    result = {
        "schema": "d235-delivery-oracle/1",
        "claims": {"synthetic_only": True, "primary": False,
                   "hardware_speed": None, "evidence_level": "L1/L2"},
        "inputs": {"hashes": input_hashes,
                   "missing_inputs": ["b-worker/PLAN.md"]},
        "oracle_selfcheck": selfcheck,
        "corpus_cases": len(cases),
        "corpus_sessions": sum(len(c["sessions"]) for c in cases),
        "scorer_comparison": comparison,
        "differences": differences,
        "md1_fixture": arm_checks,
        "md4_projection": projection,
        "endpoint_conventions": endpoint_conventions,
        "domain_checks": domain_checks,
        "d188_timing_delta_tokens": [
            tok for tok in ("worst_window", "rolling_10s", "WINDOW_NS",
                            "MIN_ROLLING_TOKENS", "client_receipt",
                            "first_engine_token", "completion")
            if tok in (q / "d188/md1_controller_delta.patch").read_text(
                encoding="utf-8")
        ],
        "d133_checks": {
            "short_span": {
                "oracle": short_audit,
                "validate_run": d133_validate_short,
                "stream_state": stream_state_scrub(d133_state_short),
                "balanced": balanced_scrub(d133_balanced_short),
                "balanced_both_censored_2x": balanced_scrub(d133_balanced_qualified),
                "md1_rolling_short": comparison["span_10s_minus_1"]["s0"]["md1_rolling"],
                "a114_delivery_short": comparison["span_10s_minus_1"]["s0"]["a114_delivery"],
            },
            "active_end_tick": {
                "oracle_open_end": O.audit_session({
                    "session": "end", "active_start_ns": 0,
                    "active_end_ns": WINDOW, "completion_status": "ok",
                    "complete": True, "client_ticks": end_ticks}),
                "d133_validate_run": d133_validate_end,
                "d133_stream_state": stream_state_scrub(d133_state_end),
                "a114_delivery": a114_delivery_end,
            },
            "cancel_status": stream_state_scrub(d133_cancel),
            "length_status": stream_state_scrub(d133_length),
        },
        "b_worker_checks": {
            "initial_silence_oracle": initial_oracle,
            "initial_silence_oracle_floor": initial_oracle["floor"],
            "b_worker_check_from_first_arrival": initial_bw,
            "scope": "integer microseconds; active_start parameter absent; callback sink times, no client receipt",
        },
        "md2_scope": {
            "file": "Q/md2/md2_events.md",
            "delivery_scorer_present": False,
            "relevant_rule": "local-domain times only; handoff is causal, never subtracted",
        },
    }
    (art / "results.json").write_text(
        json.dumps(result, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    lines = []
    lines.append("D235 delivery oracle results (L1/L2 synthetic only)")
    lines.append("selfcheck: %(checked)d cases, ok=%(ok)s" % selfcheck)
    lines.append("corpus: %d cases, %d sessions, expectations=OK"
                 % (result["corpus_cases"], result["corpus_sessions"]))
    lines.append("missing inputs: %s" % result["inputs"]["missing_inputs"])
    lines.append("")
    lines.append("Oracle corpus summary:")
    for item in corpus_audits:
        for sid, a in item["audited"].items():
            lines.append("  %-32s %-12s status=%-10s floor=%-4s rate=%-5s "
                         "cens=%-5s qual=%-5s stall=%s"
                         % (item["id"], sid, a["status"], a["floor"],
                            a["rate_ok"], a["censored"], a["qualified"],
                            a["max_stall_ns"]))
    lines.append("")
    lines.append("Existing scorer differences/refusals:")
    if differences:
        for d in differences:
            lines.append("  " + json.dumps(d, sort_keys=True))
    else:
        lines.append("  none")
    lines.append("")
    lines.append("Endpoint conventions / domain separation:")
    lines.append("  " + json.dumps(endpoint_conventions, sort_keys=True))
    lines.append("  " + json.dumps(domain_checks, sort_keys=True))
    lines.append("")
    lines.append("md1 fixture checks:")
    for label, ac in arm_checks.items():
        lines.append("  %s default=%s status_mutations=%s domain_shift=%s"
                     % (label, ac["status_default"],
                        json.dumps(ac["status_mutations"], sort_keys=True),
                        json.dumps(ac["domain_shift"], sort_keys=True)))
        for s in ac["streams"]:
            lines.append("    stream %s floor md1=%s oracle=%s equal=%s "
                         "start_equal=%s stall md1=%s oracle=%s"
                         % (s["stream"], s["md1_floor"], s["oracle_floor"],
                            s["floor_equal"], s["worst_start_equal"],
                            s["md1_max_stall_ns"], s["oracle_max_stall_ns"]))
            lines.append("      p99 token md1=%s oracle_edges=%s oracle_inter=%s "
                         "receipt md1=%s oracle=%s"
                         % (s["md1_gap_p99_token_ns"],
                            s["oracle_p99_with_edge_silence_ns"],
                            s["oracle_p99_inter_arrival_ns"],
                            s["md1_gap_p99_receipt_ns"],
                            s["oracle_p99_receipt_gap_ns"]))
        lines.append("    receipt_at_completion=%s"
                     % json.dumps(ac["receipt_at_completion"], sort_keys=True))
    lines.append("")
    lines.append("MD4 projection checks:")
    for r in projection["rows"]:
        lines.append("  " + json.dumps(r, sort_keys=True))
    lines.append("")
    lines.append("d133 short-span/window checks:")
    lines.append("  oracle_short=%s" % json.dumps(
        {k: short_audit[k] for k in ("status", "floor", "rate_ok", "censored",
                                     "qualified")}, sort_keys=True))
    lines.append("  d133_validate_short=%s" % json.dumps(d133_validate_short, sort_keys=True))
    lines.append("  d133_state_short=%s" % json.dumps(
        stream_state_scrub(d133_state_short), sort_keys=True))
    lines.append("  d133_balanced_short=%s" % json.dumps(
        balanced_scrub(d133_balanced_short), sort_keys=True))
    lines.append("  d133_balanced_both_censored_2x=%s" % json.dumps(
        balanced_scrub(d133_balanced_qualified), sort_keys=True))
    lines.append("  d133_validate_end=%s" % json.dumps(d133_validate_end, sort_keys=True))
    lines.append("  d133_state_end=%s" % json.dumps(
        stream_state_scrub(d133_state_end), sort_keys=True))
    lines.append("  a114_delivery_end=%s" % json.dumps(a114_delivery_end, sort_keys=True))
    lines.append("  d133_cancel=%s" % json.dumps(
        stream_state_scrub(d133_cancel), sort_keys=True))
    lines.append("  d133_length=%s" % json.dumps(
        stream_state_scrub(d133_length), sort_keys=True))
    lines.append("")
    lines.append("b-worker checks:")
    lines.append("  oracle_floor=%s" % initial_oracle["floor"])
    lines.append("  b_worker_check=%s" % json.dumps(initial_bw, sort_keys=True))
    lines.append("")
    lines.append("smallest policy-sensitive difference: %s"
                 % json.dumps(smallest, sort_keys=True))
    (art / "results.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("d235 integration OK; cases=%d sessions=%d differences=%d"
          % (result["corpus_cases"], result["corpus_sessions"], len(differences)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
