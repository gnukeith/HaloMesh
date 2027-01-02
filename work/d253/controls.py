#!/usr/bin/env python3
"""D253 tested controls: positive combined+healthy, missing fields, v1 differential,
v2 interruption, duplicate, reorder, malformed, truncated. Exit 0 only all pass."""
import argparse, copy, json, os, shutil, subprocess, sys
import integrate
import events as evmod

CHECKS = []
def ck(name, cond, detail=""):
    CHECKS.append((name, bool(cond), str(detail)))
    if not cond:
        print(f"FAIL {name}: {detail}")
    return cond

def write_lines(lines, path):
    with open(path, "w") as fh:
        for l in lines:
            fh.write(l if l.endswith("\n") else l + "\n")

def write_json(obj, path):
    json.dump(obj, open(path, "w"), indent=1)

def v5_run(v5, frames, snap=None, json_out=None):
    cmd = [sys.executable, v5, frames]
    if snap:
        cmd += ["--final-snapshot", snap]
    if json_out:
        cmd += ["--json", json_out]
    p = subprocess.run(cmd, capture_output=True, text=True)
    j = json.load(open(json_out)) if json_out and os.path.exists(json_out) else None
    return p.returncode, j, p.stdout + p.stderr

def codes(j):
    return [f["code"] for f in (j or {}).get("findings", []) if f["severity"] in ("ERROR", "LOSS")]

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--v5", required=True)
    ap.add_argument("--v4", required=True)
    ap.add_argument("--h", required=True)
    ap.add_argument("--work", default="out")
    a = ap.parse_args()
    v5, v4, H, W = a.v5, a.v4, a.h, a.work
    ctrl = os.path.join(W, "controls")
    os.makedirs(ctrl, exist_ok=True)

    # ---- 1. healthy positive ----
    rh = integrate.analyze(f"{W}/healthy/capture", f"{W}/healthy/final",
                           f"{W}/healthy/host.json", f"{W}/healthy/tape.jsonl", v5, H)
    ck("healthy.checks", rh["checks_ok"], [c for c in rh["checks"] if not c["ok"]][:3])
    ck("healthy.v5_clean", rh["v5"]["verdict"] == "clean" and
       rh["v5"]["validation_errors"] == 0 and rh["v5"]["performance_eligible"] is True,
       rh["v5"])
    ck("healthy.integrated_eligible", rh["eligibility"]["performance_eligible"] is True,
       rh["eligibility"]["blocks"])
    ck("healthy.armor", rh["armor"]["ok"] and rh["armor"]["checks"] >= 90,
       rh["armor"]["checks"])
    ck("healthy.first_reason_before_visible",
       rh["events"]["first"]["first_reasoning"]["ordinal"] <
       rh["events"]["first"]["first_visible_response"]["ordinal"],
       rh["events"]["first"])
    ck("healthy.allow_and_deny", rh["events"]["deny_request"] is not None and
       rh["events"]["first"]["guard_decision"]["step"] == 1, rh["events"])
    ck("healthy.format_gaps", len(rh["format_gaps"]) >= 8, len(rh["format_gaps"]))

    # ---- 2. combined append-failure/prefill/cancel/unknown-callback stream ----
    rc = integrate.analyze(f"{W}/combined/capture", f"{W}/combined/final",
                           f"{W}/combined/host.json", f"{W}/combined/tape.jsonl", v5, H)
    ck("combined.checks", rc["checks_ok"], [c for c in rc["checks"] if not c["ok"]][:5])
    ck("combined.v5_clean_valid", rc["v5"]["verdict"] == "clean" and
       rc["v5"]["capture_validity"] == "valid" and rc["v5"]["validation_errors"] == 0,
       rc["v5"])
    ck("combined.v5_ineligible", rc["v5"]["performance_eligible"] is False)
    bcs = {b["code"] for b in rc["eligibility"]["blocks"]}
    for want in ("accepted_uncommitted", "unknown_callbacks", "interrupted_streams",
                 "accounted_failure"):
        ck(f"combined.block.{want}", want in bcs, sorted(bcs))
    exp = {1: (9, 0, 9, 9, 0, 1), 2: (1, 1, 2, 2, 0, 0),
           3: (2, 0, 3, 2, 1, 0), 4: (8, 0, 8, 8, 0, 0)}
    for row in rc["per_step"]:
        s = row["step"]
        h = row["host"]
        got = (h["committed"], h["accepted_uncommitted"], h["calls"],
               h["accepted"], h["unknown"], h["prefill_committed"])
        ck(f"combined.step{s}.exact", got == exp[s] and row["ok"], f"{got} vs {exp[s]}")
        ck(f"combined.step{s}.frames_match", all(row["match"].values()), row["match"])
    ck("combined.totals", rc["totals"]["host_committed"] == 20 and
       rc["totals"]["host_accepted_uncommitted"] == 1 and
       rc["totals"]["host_calls"] == 22 and rc["totals"]["host_unknown"] == 1 and
       rc["totals"]["drain_committed"] == 20 and rc["totals"]["drain_au"] == 1,
       rc["totals"])
    ck("combined.tape_rows_match", all(r["ok"] for r in rc["tape_rows"]),
       [r for r in rc["tape_rows"] if not r["ok"]])
    ck("combined.first_reason_step1",
       rc["events"]["first"]["first_reasoning"]["step"] == 1 and
       rc["events"]["first"]["first_visible_response"]["step"] == 1)
    ck("combined.resumed_step4",
       rc["events"]["first"]["resumed_engine_generation"]["step"] == 4 and
       rc["events"]["first"]["completion"]["step"] == 4)
    # v2 features really present in actual MF8 frames
    frames = integrate.read_jsonl(f"{W}/combined/capture")
    drain = [f for f in frames if f["event"] == "drain"][0]
    ck("combined.frames_au", drain["interrupted"]["accepted_uncommitted"] == 1)
    ck("combined.frames_prefill", drain["prefill"]["streams"] == 1 and
       drain["prefill"]["committed"] == 1)
    ck("combined.frames_unknown", drain["interrupted"]["unknown"] == 1)
    recs = [r for f in frames if f["event"] == "step" for r in f.get("slots", [])]
    ck("combined.cancelled_record", any(r.get("outcome") == "cancelled" for r in recs))

    # ---- 3. missing fields explicitly ineligible (event tape) ----
    tape_h = evmod.load(f"{W}/healthy/tape.jsonl")
    for kind in ("first_reasoning", "first_visible_response", "guard_decision",
                 "guarded_tool_receipt", "tool_execution", "tool_result_receipt",
                 "ingestion", "resumed_engine_generation",
                 "resumed_visible_answer", "completion"):
        t = [e for e in tape_h if not (e["request"].endswith("allow") and e["kind"] == kind)]
        # renumber ordinals/counts so only missing field is isolated
        t2 = renumber(t)
        p = f"{ctrl}/missing_{kind}.jsonl"; evmod.write(t2, p)
        r = integrate.analyze(f"{W}/healthy/capture", f"{W}/healthy/final",
                              f"{W}/healthy/host.json", p, v5, H)
        b = {x["code"] for x in r["eligibility"]["blocks"]}
        ck(f"missing_event.{kind}",
           f"missing_event_field:{kind}" in b and
           r["eligibility"]["performance_eligible"] is False, sorted(b))
    # missing deny guard
    t = [e for e in tape_h if not (e["request"].endswith("deny") and e["kind"] == "guard_decision")]
    p = f"{ctrl}/missing_deny_guard.jsonl"; evmod.write(renumber(t), p)
    r = integrate.analyze(f"{W}/healthy/capture", f"{W}/healthy/final",
                          f"{W}/healthy/host.json", p, v5, H)
    b = {x["code"] for x in r["eligibility"]["blocks"]}
    ck("missing_event.deny_guard_decision",
       "missing_event_field:deny:guard_decision" in b and
       r["eligibility"]["performance_eligible"] is False, sorted(b))
    # v1 clean frames: v5 eligible, integration blocks missing v2 censuses
    rv1 = integrate.analyze(f"{W}/healthy_v1/capture", f"{W}/healthy_v1/final",
                            f"{W}/healthy_v1/host.json", f"{W}/healthy/tape.jsonl", v5, H)
    bv1 = {x["code"] for x in rv1["eligibility"]["blocks"]}
    ck("missing_frame.v1_clean",
       rv1["v5"]["verdict"] == "clean" and rv1["v5"]["performance_eligible"] is True and
       {"missing_frame_field:interrupted", "missing_frame_field:prefill",
        "missing_frame_field:accepted_uncommitted"} <= bv1 and
       rv1["eligibility"]["performance_eligible"] is False, sorted(bv1))
    # no snapshot -> explicit block + v5 gap
    rns = integrate.analyze(f"{W}/healthy/capture", None,
                            f"{W}/healthy/host.json", f"{W}/healthy/tape.jsonl", v5, H)
    bns = {x["code"] for x in rns["eligibility"]["blocks"]}
    ck("missing_snapshot", "missing_field:final_snapshot" in bns and
       "no_out_of_band_evidence" in bns and
       rns["eligibility"]["performance_eligible"] is False, sorted(bns))
    # tape reorder first visible before reasoning
    t = copy.deepcopy(tape_h)
    i1 = next(i for i, e in enumerate(t) if e["request"].endswith("allow") and e["kind"] == "first_reasoning")
    i2 = next(i for i, e in enumerate(t) if e["request"].endswith("allow") and e["kind"] == "first_visible_response")
    t[i1], t[i2] = t[i2], t[i1]
    # swap timestamps too so only order changes
    t[i1]["time_ns"], t[i2]["time_ns"] = t[i2]["time_ns"], t[i1]["time_ns"]
    t = renumber(t)
    p = f"{ctrl}/tape_reorder.jsonl"; evmod.write(t, p)
    r = integrate.analyze(f"{W}/healthy/capture", f"{W}/healthy/final",
                          f"{W}/healthy/host.json", p, v5, H)
    b = {x["code"] for x in r["eligibility"]["blocks"]}
    ck("reorder.tape", "event_order_invalid" in b and not r["checks_ok"], sorted(b))

    # ---- 4. v1 differential v4 vs v5 ----
    rc4, j4, _ = v5_run(v4, f"{W}/healthy_v1/capture", None, f"{ctrl}/v1_v4.json")
    rc5, j5, _ = v5_run(v5, f"{W}/healthy_v1/capture", None, f"{ctrl}/v1_v5.json")
    same_top = all(j4.get(k) == j5.get(k) for k in
                   ("verdict", "capture_validity", "validation_errors", "loss_findings",
                    "unknown_findings", "gaps", "events", "findings", "eligibility",
                    "task_success"))
    common_runs = all(j4["runs"][0].get(k) == val for k, val in j4["runs"][0].items()) and \
        all(j5["runs"][0].get(k) == val for k, val in j4["runs"][0].items())
    common_acc = True
    for run in j4["accounting"]:
        for k, val in j4["accounting"][run].items():
            if j5["accounting"][run].get(k) != val:
                common_acc = False
    extra_acc = set(j5["accounting"]["000000000000002a"]) - set(j4["accounting"]["000000000000002a"])
    ck("v1_diff.v4_v5_same_verdict_findings_common_accounting",
       rc4 == rc5 == 0 and same_top and common_acc and common_runs and
       {"schema", "interrupted_census", "prefill_census", "accepted_uncommitted",
        "unknown_callbacks", "total_committed"} <= extra_acc,
       f"rc={rc4}/{rc5} top={same_top} common={common_acc} runs={common_runs}")
    # v4 on v2 combined: earliest incompatible field bad_schema; v5 clean
    rc4c, j4c, _ = v5_run(v4, f"{W}/combined/capture", None, f"{ctrl}/v2_v4.json")
    ck("v1_diff.v4_rejects_v2", rc4c == 1 and j4c["verdict"] == "errors" and
       "bad_schema" in codes(j4c), codes(j4c)[:5])
    ck("v1_diff.v5_accepts_v2", rc["v5"]["verdict"] == "clean")
    # compact snapshot alias: v4 rejects snapshot_schema, v5 clean
    rc4s, j4s, _ = v5_run(v4, f"{W}/healthy_v1/capture", f"{W}/healthy_v1/final",
                          f"{ctrl}/v1_v4_snap.json")
    rc5s, j5s, _ = v5_run(v5, f"{W}/healthy_v1/capture", f"{W}/healthy_v1/final",
                          f"{ctrl}/v1_v5_snap.json")
    ck("v1_diff.compact_alias_delta", rc4s == 1 and "snapshot_schema" in codes(j4s) and
       rc5s == 0 and j5s["verdict"] == "clean", (codes(j4s), j5s["verdict"] if j5s else None))

    # ---- 5. v2 interruption controls ----
    lines = [json.loads(l) for l in open(f"{W}/combined/capture")]
    m = copy.deepcopy(lines)
    drain_i = next(i for i, f in enumerate(m) if f["event"] == "drain")
    m[drain_i]["interrupted"]["committed"] -= 1
    m[drain_i]["interrupted"]["accepted"] -= 1
    p = f"{ctrl}/v2_interrupted_mismatch.jsonl"; write_lines([json.dumps(x) for x in m], p)
    rcn, jn, _ = v5_run(v5, p, f"{W}/combined/final", f"{ctrl}/v2_int.json")
    ck("v2_interruption.run_fold_error",
       rcn == 1 and jn["verdict"] == "errors" and
       "run_interrupted" in codes(jn), codes(jn)[:8])
    m = copy.deepcopy(lines)
    s2 = next(f for f in m if f.get("event") == "step" and f.get("step") == 2)
    obs = next(r["observed"] for r in s2["slots"] if "observed" in r)
    obs["accepted_uncommitted"] = 0
    p = f"{ctrl}/v2_au_identity.jsonl"; write_lines([json.dumps(x) for x in m], p)
    rca, ja, _ = v5_run(v5, p, f"{W}/combined/final", f"{ctrl}/v2_au.json")
    ck("v2_interruption.census_identity",
       rca == 1 and "v2_census_identity" in codes(ja), codes(ja)[:8])
    m = copy.deepcopy(lines)
    drain_i = next(i for i, f in enumerate(m) if f["event"] == "drain")
    del m[drain_i]["interrupted"]
    p = f"{ctrl}/v2_missing_interrupted.jsonl"; write_lines([json.dumps(x) for x in m], p)
    rcm, jm, _ = v5_run(v5, p, f"{W}/combined/final", f"{ctrl}/v2_miss_int.json")
    ck("v2_interruption.missing_census",
       rcm == 1 and any(c in codes(jm) for c in
                        ("drain_interrupted_missing", "bad_schema")),
       codes(jm)[:8])

    # ---- 6. duplicate controls ----
    rdup, jdup, _ = v5_run(v5, f"{W}/dupthrow/capture", f"{W}/dupthrow/final",
                           f"{ctrl}/dup.json")
    dframes = integrate.read_jsonl(f"{W}/dupthrow/capture")
    drecs = [r for f in dframes if f["event"] == "step" for r in f.get("slots", [])]
    keys = [(r.get("slot"), r.get("alloc_gen")) for r in drecs
            if r.get("slot") is not None and r.get("alloc_gen") is not None]
    ck("duplicate.producer_identity", rdup == 0 and jdup["verdict"] == "clean" and
       len(keys) == len(set(keys)) and len(drecs) == 2 and
       all(r.get("outcome") == "failed" and r.get("slot") is None and
           r.get("alloc_gen") is None for r in drecs[1:]),
       (rdup, jdup["verdict"], drecs))
    ck("duplicate.v5_ineligible_unknown", jdup["eligibility"]["performance_eligible"] is False and
       any(b["code"] in ("unknown_record_counts", "unknown_accounting")
           for b in jdup["eligibility"]["block_reasons"]))
    m = copy.deepcopy(lines)
    m.insert(1, copy.deepcopy(m[1]))
    p = f"{ctrl}/duplicate_step.jsonl"; write_lines([json.dumps(x) for x in m], p)
    rcd, jd, _ = v5_run(v5, p, f"{W}/combined/final", f"{ctrl}/duplicate.json")
    ck("duplicate.step_frame_rejected",
       rcd == 1 and jd["verdict"] == "errors" and
       any(c in codes(jd) for c in ("step_order", "run_total")), codes(jd)[:8])

    # ---- 7. reorder control ----
    m = copy.deepcopy(lines)
    i2 = next(i for i, f in enumerate(m) if f.get("event") == "step" and f.get("step") == 2)
    i3 = next(i for i, f in enumerate(m) if f.get("event") == "step" and f.get("step") == 3)
    m[i2], m[i3] = m[i3], m[i2]
    p = f"{ctrl}/reorder_steps.jsonl"; write_lines([json.dumps(x) for x in m], p)
    rcr, jr, _ = v5_run(v5, p, f"{W}/combined/final", f"{ctrl}/reorder.json")
    ck("reorder.step_frames", rcr == 1 and jr["verdict"] == "errors" and
       "step_order" in codes(jr), codes(jr)[:8])

    # ---- 8. malformed controls ----
    m = copy.deepcopy(lines)
    m[0]["schema"] = "halomesh.spec_telemetry.bad"
    p = f"{ctrl}/malformed_schema.jsonl"; write_lines([json.dumps(x) for x in m], p)
    rcma, jma, _ = v5_run(v5, p, f"{W}/combined/final", f"{ctrl}/mal_schema.json")
    ck("malformed.bad_schema", rcma == 1 and "bad_schema" in codes(jma), codes(jma)[:5])
    # v2 key on v1 frame
    v1 = [json.loads(l) for l in open(f"{W}/healthy_v1/capture")]
    v1[0]["interrupted"] = {"streams": 0, "committed": 0, "accepted": 0, "refused": 0,
                            "suppressed": 0, "unattempted": 0, "unknown": 0}
    p = f"{ctrl}/malformed_v2key_v1.jsonl"; write_lines([json.dumps(x) for x in v1], p)
    rcmv, jmv, _ = v5_run(v5, p, f"{W}/healthy_v1/final", f"{ctrl}/mal_v2v1.json")
    ck("malformed.v2_key_on_v1", rcmv == 1 and "v2_key_on_v1" in codes(jmv),
       codes(jmv)[:5])
    m = copy.deepcopy(lines)
    m[1]["accepted_uncommitted"] = 0
    p = f"{ctrl}/malformed_misplaced.jsonl"; write_lines([json.dumps(x) for x in m], p)
    rcmp, jmp, _ = v5_run(v5, p, f"{W}/combined/final", f"{ctrl}/mal_misplaced.json")
    ck("malformed.v2_key_misplaced", rcmp == 1 and "v2_key_misplaced" in codes(jmp),
       codes(jmp)[:5])
    m = copy.deepcopy(lines)
    m[1]["interrupted"]["accepted_uncommitted"] = None
    p = f"{ctrl}/malformed_type.jsonl"; write_lines([json.dumps(x) for x in m], p)
    rcmt, jmt, _ = v5_run(v5, p, f"{W}/combined/final", f"{ctrl}/mal_type.json")
    ck("malformed.count_type", rcmt == 1 and "count_type" in codes(jmt), codes(jmt)[:5])

    # ---- 9. truncated controls ----
    raw = open(f"{W}/combined/capture", "rb").read()
    p = f"{ctrl}/truncated_nonewline.jsonl"
    open(p, "wb").write(raw.rstrip(b"\n"))
    rct, jt, _ = v5_run(v5, p, f"{W}/combined/final", f"{ctrl}/trunc_nonewline.json")
    ck("truncated.lost_newline", rct == 1 and
       any(c in codes(jt) for c in ("truncated_line", "invalid_json")), codes(jt)[:5])
    p = f"{ctrl}/truncated_midline.jsonl"
    open(p, "wb").write(raw[: len(raw) - 23])
    rct2, jt2, _ = v5_run(v5, p, f"{W}/combined/final", f"{ctrl}/trunc_mid.json")
    ck("truncated.midline", rct2 == 1 and
       any(c in codes(jt2) for c in ("truncated_line", "invalid_json", "drain_missing",
                                     "terminal_missing", "run_total")), codes(jt2)[:8])
    p = f"{ctrl}/truncated_dropped_drain.jsonl"
    open(p, "wb").write(b"".join(raw.splitlines(True)[:-1]))
    rct3, jt3, _ = v5_run(v5, p, f"{W}/combined/final", f"{ctrl}/trunc_nodrain.json")
    ck("truncated.dropped_drain",
       rct3 == 1 and jt3["verdict"] in ("errors", "loss") and
       len(codes(jt3)) > 0, codes(jt3)[:8])

    # ---- summary ----
    fails = [c for c in CHECKS if not c[1]]
    out = {"checks": len(CHECKS), "failures": len(fails),
           "rows": [{"name": n, "ok": o, "detail": d} for n, o, d in CHECKS],
           "v1_differential": {
               "common_top_equal": same_top, "common_accounting_equal": common_acc,
               "v5_additive_accounting_keys": sorted(extra_acc),
               "v4_on_v2_first_error": codes(j4c)[0] if codes(j4c) else None}}
    write_json(out, f"{W}/controls/summary.json")
    print(f"D253 CONTROLS checks={len(CHECKS)} failures={len(fails)}")
    for n, o, d in fails[:20]:
        print(f"  FAIL {n}: {d}")
    return 1 if fails else 0


def renumber(evs):
    """Recompute ordinal + per-kind count preserving event order/fields."""
    ords, cnt = {}, {}
    out = []
    for e in evs:
        e = dict(e)
        r = e["request"]
        e["ordinal"] = ords.get(r, 0)
        ords[r] = e["ordinal"] + 1
        k = (r, e["kind"])
        e["count"] = cnt.get(k, 0) + 1
        cnt[k] = e["count"]
        out.append(e)
    return out


if __name__ == "__main__":
    sys.exit(main())
