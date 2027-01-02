#!/usr/bin/env python3
"""D253 integration: real MF8 v2 frames + D236 v5 + independent ledger/event tally.

usage: integrate.py --frames CAP --snapshot FINAL --host HOST.json --tape EVENTS.jsonl
                    --v5 VALIDATE_FRAMES_V5.py --h H_CONTROL_PLANE [--out REPORT.json]
"""
import argparse, collections, json, os, subprocess, sys
import armor, events as evmod

REQUIRED_ALLOW = ("engine_callback", "target_commit", "first_reasoning",
                  "first_visible_response", "tool_request", "guard_decision",
                  "guarded_tool_receipt", "tool_execution", "tool_result_receipt",
                  "ingestion", "resumed_engine_generation",
                  "resumed_visible_answer", "completion")
REQUIRED_DENY = ("tool_request", "guard_decision", "failure")
FORBIDDEN_DENY = ("guarded_tool_receipt", "tool_execution", "tool_result_receipt",
                  "ingestion", "resumed_engine_generation",
                  "resumed_visible_answer", "completion")
ZERO_CENSUS = {"streams": 0, "committed": 0, "accepted": 0, "refused": 0,
               "suppressed": 0, "unattempted": 0, "unknown": 0,
               "accepted_uncommitted": 0}


def read_jsonl(path):
    return [json.loads(l) for l in open(path) if l.strip()]


def census(obj, key):
    b = obj.get(key)
    if not isinstance(b, dict):
        return dict(ZERO_CENSUS)
    out = dict(ZERO_CENSUS)
    out.update({k: b.get(k, 0) for k in ZERO_CENSUS})
    return out


def run_v5(v5, frames, snapshot):
    cmd = [sys.executable, v5, frames]
    if snapshot:
        cmd += ["--final-snapshot", snapshot]
    tmp = frames + ".v5.json"
    cmd += ["--json", tmp]
    p = subprocess.run(cmd, capture_output=True, text=True)
    data = json.load(open(tmp)) if os.path.exists(tmp) else None
    return {"returncode": p.returncode, "stdout_tail": p.stdout.splitlines()[-8:],
            "stderr": p.stderr, "json": data}


def tally(host, frames, tape):
    checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": name, "ok": bool(cond), "detail": str(detail)})
        return cond
    step_frames = {f.get("step"): f for f in frames if f.get("event") == "step"}
    drain = next((f for f in frames if f.get("event") == "drain"), {})
    per_step = []
    totals = collections.Counter()
    for hs in host["steps"]:
        step = hs["step_index"]
        f = step_frames.get(step, {})
        I = census(f, "interrupted")
        P = census(f, "prefill")
        D = f.get("delivery") or {}
        frame_failed = sum(r.get("observed", {}).get("accepted_uncommitted", 0)
                           for r in f.get("slots", []) if isinstance(r, dict))
        frame_comm = f.get("committed", 0) + I["committed"] + P["committed"]
        frame_au = I["accepted_uncommitted"] + P["accepted_uncommitted"]
        frame_calls = ((D.get("accepted", 0) + D.get("refused", 0)) +
                       I["accepted"] + I["refused"] + I["unknown"] +
                       P["accepted"] + P["refused"] + P["unknown"])
        frame_ack = D.get("accepted", 0) + I["accepted"] + P["accepted"]
        frame_ref = D.get("refused", 0) + I["refused"] + P["refused"]
        frame_unk = I["unknown"] + P["unknown"]
        host_comm = hs["history_len"]
        host_calls, host_ack, host_ref = hs["calls"], hs["ack"], hs["refused"]
        host_unk = host_calls - host_ack - host_ref
        host_au = host_ack - host_comm
        row = {
            "step": step, "return_status": hs["return_status"],
            "host": {"committed": host_comm, "accepted_uncommitted": host_au,
                     "calls": host_calls, "accepted": host_ack,
                     "refused": host_ref, "unknown": host_unk,
                     "prefill_committed": hs.get("prefill_history", 0)},
            "frames": {"committed_total": frame_comm,
                       "completed_committed": f.get("committed", 0),
                       "interrupted_committed": I["committed"],
                       "prefill_committed": P["committed"],
                       "accepted_uncommitted": frame_au,
                       "failed_observed_au": frame_failed,
                       "calls": frame_calls, "accepted": frame_ack,
                       "refused": frame_ref, "unknown": frame_unk},
            "match": {}, "ok": True,
        }
        pairs = [
            ("committed", host_comm, frame_comm),
            ("accepted_uncommitted", host_au, frame_au),
            ("failed_observed_au", host_au, frame_failed),
            ("prefill_committed", hs.get("prefill_history", 0), P["committed"]),
            ("calls", host_calls, frame_calls),
            ("accepted", host_ack, frame_ack),
            ("refused", host_ref, frame_ref),
            ("unknown", host_unk, frame_unk),
        ]
        for k, a, b in pairs:
            row["match"][k] = (a == b)
            row["ok"] = row["ok"] and (a == b)
            ck(f"step{step}.{k}", a == b, f"host={a} frames={b}")
            totals["host_" + k] += a
            totals["frame_" + k] += b
        per_step.append(row)
    # drain totals
    tI = census(drain, "interrupted")
    tP = census(drain, "prefill")
    tD = drain.get("delivery") or {}
    totals["drain_committed"] = (drain.get("committed", 0) + tI["committed"] + tP["committed"])
    totals["drain_au"] = tI["accepted_uncommitted"] + tP["accepted_uncommitted"]
    totals["drain_calls"] = ((tD.get("accepted", 0) + tD.get("refused", 0)) +
                             tI["accepted"] + tI["refused"] + tI["unknown"] +
                             tP["accepted"] + tP["refused"] + tP["unknown"])
    totals["drain_unknown"] = tI["unknown"] + tP["unknown"]
    ck("drain.committed", totals["drain_committed"] == totals["host_committed"],
       f"{totals['drain_committed']} vs {totals['host_committed']}")
    ck("drain.accepted_uncommitted", totals["drain_au"] == totals["host_accepted_uncommitted"],
       f"{totals['drain_au']} vs {totals['host_accepted_uncommitted']}")
    ck("drain.calls", totals["drain_calls"] == totals["host_calls"])
    ck("drain.unknown", totals["drain_unknown"] == totals["host_unknown"])
    ck("total.commits", totals["host_committed"] == sum(s["history_len"] for s in host["steps"]))
    # independent event tape tally
    allow_req = next((e["request"] for e in tape if e["request"].endswith("allow")), None)
    tape_by_step = collections.defaultdict(lambda: collections.Counter())
    accept_calls = collections.defaultdict(collections.Counter)
    for e in tape:
        if allow_req is not None and e["request"] != allow_req:
            continue
        step = e.get("step")
        tape_by_step[step][e["kind"]] += 1
        if e["kind"] == "engine_callback":
            accept_calls[step][e.get("outcome")] += 1
    tape_rows = []
    for hs in host["steps"]:
        step = hs["step_index"]
        c = tape_by_step[step]
        host_calls, host_ack, host_ref = hs["calls"], hs["ack"], hs["refused"]
        host_unk = host_calls - host_ack - host_ref
        want = {
            "engine_callback": host_calls,
            "accepted_callbacks": host_ack,
            "unknown_callbacks": host_unk,
            "target_commit": hs["history_len"],
            "append_failure": host_ack - hs["history_len"],
            "stream_cancelled": hs.get("planned_cancel", 0),
        }
        got = {
            "engine_callback": c["engine_callback"],
            "accepted_callbacks": accept_calls[step]["accepted"],
            "unknown_callbacks": accept_calls[step]["unknown"],
            "target_commit": c["target_commit"],
            "append_failure": c["append_failure"],
            "stream_cancelled": c["stream_cancelled"],
        }
        row = {"step": step, "want": want, "got": got, "ok": want == got}
        for k in want:
            ck(f"tape.step{step}.{k}", want[k] == got[k], f"want={want[k]} got={got[k]}")
        tape_rows.append(row)
    # link-field / ordinal / count / monotonic checks
    by_req = collections.defaultdict(list)
    last_t = -1
    for i, e in enumerate(tape):
        for k in evmod.LINK:
            ck(f"tape.link.{i}.{k}", k in e, e.get("kind"))
        ck(f"tape.mono.{i}", e["time_ns"] > last_t, f"{e['time_ns']} <= {last_t}")
        last_t = e["time_ns"]
        by_req[e["request"]].append(e)
    for req, evs in by_req.items():
        for i, e in enumerate(evs):
            ck(f"tape.{req}.ordinal.{i}", e["ordinal"] == i, f"{e['ordinal']} != {i}")
        counts = collections.Counter()
        for e in evs:
            counts[e["kind"]] += 1
            ck(f"tape.{req}.count.{e['kind']}.{e['ordinal']}",
               e["count"] == counts[e["kind"]], f"{e['count']} != {counts[e['kind']]}")
    return checks, per_step, totals, tape_rows


def event_order(tape):
    checks = []
    def ck(name, cond, detail=""):
        checks.append({"name": name, "ok": bool(cond), "detail": str(detail)})
        return cond
    reqs = collections.defaultdict(list)
    for e in tape:
        reqs[e["request"]].append(e)
    allow_req = next((r for r in reqs if r.endswith("allow")), None)
    deny_req = next((r for r in reqs if r.endswith("deny")), None)
    out = {"allow_request": allow_req, "deny_request": deny_req,
           "first": {}, "deny": {}, "missing_allow": [], "missing_deny": []}
    allow_kinds = {}
    allow = reqs.get(allow_req, [])
    for e in allow:
        allow_kinds.setdefault(e["kind"], e)
    for k in REQUIRED_ALLOW:
        if k not in allow_kinds:
            out["missing_allow"].append(k)
    # chain
    order = ("engine_callback", "first_reasoning", "first_visible_response",
             "tool_request", "guard_decision", "guarded_tool_receipt",
             "tool_execution", "tool_result_receipt", "ingestion",
             "resumed_engine_generation", "resumed_visible_answer", "completion")
    pos = {}
    for k in order:
        e = allow_kinds.get(k)
        if e is None:
            continue
        pos[k] = {"step": e["step"], "ordinal": e["ordinal"],
                  "time_ns": e["time_ns"]}
    out["first"] = pos
    last = -1
    for k in order:
        if k in pos:
            ck(f"order.{k}", pos[k]["ordinal"] > last,
               f"{pos[k]['ordinal']} <= {last}")
            last = pos[k]["ordinal"]
    if "first_visible_response" in pos and "first_reasoning" in pos:
        ck("order.reason_before_visible",
           pos["first_reasoning"]["ordinal"] < pos["first_visible_response"]["ordinal"],
           f"{pos['first_reasoning']} {pos['first_visible_response']}")
        ck("order.first_reasoning_step",
           pos["first_reasoning"]["step"] == 1, pos["first_reasoning"])
        ck("order.first_visible_step",
           pos["first_visible_response"]["step"] == 1, pos["first_visible_response"])
    g = allow_kinds.get("guard_decision", {})
    if g:
        ck("allow.guard_final", g.get("decision") == 1 and g.get("allowed") is True and
           g.get("armor_decision") == 2 and g.get("failure") == 0 and
           g.get("timeout_ms") == 2000 and g.get("gate_kind") == "allow" and
           g.get("status") == 200, g)
    te = allow_kinds.get("tool_execution", {})
    if te:
        ck("allow.execution_once", te.get("executions") == 1, te)
    ing = allow_kinds.get("ingestion", {})
    if ing:
        ck("allow.ingestion_excludes_tool", ing.get("tool_result_excluded_from_armor") is True, ing)
    # deny chain / leakage
    deny = reqs.get(deny_req, [])
    deny_kinds = collections.defaultdict(list)
    for e in deny:
        deny_kinds[e["kind"]].append(e)
    for k in REQUIRED_DENY:
        if not deny_kinds.get(k):
            out["missing_deny"].append(k)
    for k in FORBIDDEN_DENY:
        ck(f"deny.no_{k}", len(deny_kinds.get(k, [])) == 0, deny_kinds.get(k))
    dt = deny_kinds.get("tool_request", [{}])[0]
    dg = deny_kinds.get("guard_decision", [{}])[0]
    df = deny_kinds.get("failure", [{}])[0]
    if dt and dg and df:
        ck("deny.order", dt["ordinal"] < dg["ordinal"] < df["ordinal"],
           f"{dt['ordinal']} {dg['ordinal']} {df['ordinal']}")
    if dg:
        ck("deny.guard", dg.get("decision") == 0 and dg.get("allowed") is False and
           dg.get("armor_decision") == 2 and dg.get("verdict") == 1 and
           dg.get("failure") == 0 and dg.get("timeout_ms") == 2000 and
           dg.get("gate_kind") == "armor_denied" and dg.get("status") == 403, dg)
    if df:
        ck("deny.failure", df.get("gate_kind") == "armor_denied" and
           df.get("status") == 403, df)
    ck("tape.has_allow_req", allow_req is not None)
    ck("tape.has_deny_req", deny_req is not None)
    out["checks"] = checks
    return out


FORMAT_GAPS = [
    {"code": "au_no_token_identity",
     "claim": "accepted_uncommitted tells which token/position/stream was accepted but not committed",
     "cannot_encode": "only a count in failed observed or prefill/interrupted census; no token_id/abs_pos/stream key; null-identity failed record loses key",
     "fields": ["accepted_uncommitted", "observed"]},
    {"code": "callback_vs_receipt",
     "claim": "delivery.accepted is client receipt",
     "cannot_encode": "delivery.accepted means callback returned 0; no client receipt time/id/content",
     "fields": ["delivery.accepted"]},
    {"code": "first_event_order_timing",
     "claim": "frames order first engine token < first reasoning < first visible < completion and tool guard/tool result/ingestion/resume",
     "cannot_encode": "no per-token ordinals/timestamps or parser/guard/tool events; callback_ms is one step scalar; needs external event tape (mf1 link schema)",
     "fields": ["first_reasoning", "first_visible_response", "guard_decision",
                "guarded_tool_receipt", "tool_execution", "tool_result_receipt",
                "ingestion", "resumed_engine_generation", "resumed_visible_answer",
                "completion"]},
    {"code": "cancel_planned_unknown",
     "claim": "cancelled record planned work was zero",
     "cannot_encode": "planned_proposed/planned_verify_rows null + cancelled_unknown count; cannot distinguish no plan from unattributed plan; cancelled counts stay unknown",
     "fields": ["unverified.cancelled_unknown"]},
    {"code": "null_identity_attribution",
     "claim": "observed facts tie to a specific slot/generation",
     "cannot_encode": "duplicate/malformed record publishes slot/alloc_gen null; aggregate internal key only within null count",
     "fields": ["slot", "alloc_gen"]},
    {"code": "task_success_finish",
     "claim": "clean frames establish task success / stop vs length / reasoning-only",
     "cannot_encode": "no finish_reason, content, usage or task completion in frames; task_success always null",
     "fields": ["task_success", "finish_reason"]},
    {"code": "state_identity_rng",
     "claim": "paired differential state/RNG/sampling identity",
     "cannot_encode": "frames carry run/rank/step only; mf1 requires cache_key_digest, prior_digest, state_in, rng/logits presence",
     "fields": ["state_in", "prior_digest", "logits_present"]},
    {"code": "unsynced_clock_domain",
     "claim": "cross-clock latency subtraction",
     "cannot_encode": "one wall_ms/callback_ms per step; unsynced rank clocks are causal edges only",
     "fields": ["domain", "time_ns"]},
]


def integration_eligibility(v5json, frames, tape_analysis, armor_res, snapshot):
    blocks = []
    def add(source, code, message):
        item = {"source": source, "code": code, "message": message}
        if item not in blocks:
            blocks.append(item)
    v5j = v5json["json"]
    if v5j:
        for b in v5j.get("eligibility", {}).get("block_reasons", []):
            add("v5", b["code"], b["message"])
    else:
        add("v5", "v5_unreadable", "v5 did not produce JSON")
    # explicit missing v2 frame fields -> ineligible
    has_v2 = any(f.get("schema") == "halomesh.spec_telemetry.v2" for f in frames)
    drain = next((f for f in frames if f.get("event") == "drain"), {})
    if not has_v2:
        add("schema", "missing_frame_field:interrupted", "v1 frames carry no v2 interrupted census")
        add("schema", "missing_frame_field:prefill", "v1 frames carry no v2 prefill census")
        add("schema", "missing_frame_field:accepted_uncommitted", "v1 census has no accepted_uncommitted")
    else:
        if any("interrupted" in f for f in frames) and "interrupted" not in drain:
            add("schema", "missing_frame_field:interrupted", "v2 drain lacks interrupted census")
        if any("prefill" in f for f in frames) and "prefill" not in drain:
            add("schema", "missing_frame_field:prefill", "v2 drain lacks prefill census")
        found_au = any(isinstance(b, dict) and "accepted_uncommitted" in b
                       for f in frames for b in
                       [f.get("interrupted"), f.get("prefill")] +
                       [r.get("observed") for r in f.get("slots", []) if isinstance(r, dict)])
        if not found_au:
            add("schema", "missing_frame_field:accepted_uncommitted",
                "no v2 census publishes accepted_uncommitted")
    if snapshot is None:
        add("snapshot", "missing_field:final_snapshot", "no out-of-band snapshot supplied")
    # explicit event tape fields
    for k in tape_analysis["missing_allow"]:
        add("events", f"missing_event_field:{k}", f"allow tape lacks {k}")
    for k in tape_analysis["missing_deny"]:
        add("events", f"missing_event_field:deny:{k}", f"deny tape lacks {k}")
    for c in tape_analysis["checks"]:
        if not c["ok"]:
            code = ("event_order_invalid" if c["name"].startswith("order.")
                    else "event_tape_invalid")
            add("events", code, f"{c['name']} {c['detail']}")
    if not armor_res.get("ok"):
        add("armor", "armor_checks_failed", "; ".join(armor_res.get("failures", [])[:4]))
    return {"performance_eligible": not blocks, "blocks": blocks}



def source_anchors_v(V):
    import hashlib
    checks = {
        "runtime/src/forward.cpp": ["void TokenSink::emit(SeqState &s, unsigned slot, uint32_t token)"],
        "runtime/src/engine.cpp": ["hm_engine_status_t hm_engine_step_batch("],
        "runtime/src/prefix.cpp": ["hm_engine_status_t restore_prefix("],
        "include/halomesh_engine.h": ["hm_engine_status_t hm_engine_step_batch("],
    }
    out = {}
    for rel, needles in checks.items():
        data = open(os.path.join(V, rel), "rb").read()
        txt = data.decode()
        for n in needles:
            if n not in txt:
                raise AssertionError(f"missing V anchor {rel}: {n}")
        out[rel] = hashlib.sha256(data).hexdigest()
    return out

def analyze(frames_path, snapshot_path, host_path, tape_path, v5, H, V=None):
    frames = read_jsonl(frames_path)
    host = json.load(open(host_path))
    tape = evmod.load(tape_path)
    v5r = run_v5(v5, frames_path, snapshot_path)
    v5j = v5r["json"]
    checks, per_step, totals, tape_rows = tally(host, frames, tape)
    eo = event_order(tape)
    checks.extend(eo["checks"])
    ac, af = armor.self_test()
    anchors = armor.source_anchors(H)
    V = V or os.environ.get("VDIR")
    v_anchors = source_anchors_v(V) if V and os.path.isdir(V) else {}
    # allow / deny exact H mirror using same synthetic prompt/call
    auth_msgs = [
        {"role": "user", "content": "syn prior user turn"},
        {"role": "assistant", "content": "syn assistant"},
        {"role": "user", "content": "syn current user prompt"},
        {"role": "tool", "content": "TOOL_RESULT:ok"},
    ]
    authority = armor.build_armor_authority(auth_msgs)
    calls = [{"id": "call-syn-1", "name": "read", "arguments": '{"path":"a"}'}]
    allow_cases = {
        "allow": armor.armor_gate(7, 7, True, False, authority, calls, 0),
        "deny": armor.armor_gate(7, 7, True, False, authority, calls, 1),
        "failure": armor.armor_gate(7, 7, True, False, authority, calls, 0,
                                    fabrication_failure="unavailable"),
        "opt_out": armor.armor_gate(7, 7, True, True, authority, calls, 1),
        "mismatch": armor.armor_gate(7, 8, True, False, authority, calls, 0),
        "no_calls": armor.armor_gate(7, 7, True, False, authority, [], 1),
    }
    ok_gate = (allow_cases["allow"]["final"] == 1 and
               allow_cases["deny"]["final"] == 0 and
               allow_cases["failure"]["status"] == 503 and
               allow_cases["opt_out"]["final"] == 1 and
               allow_cases["mismatch"]["final"] == 0 and
               allow_cases["no_calls"]["final"] == 1 and
               "TOOL_RESULT" not in authority["rendered"])
    armor_res = {"ok": not af and ok_gate, "checks": ac, "failures": af,
                 "anchors": anchors, "cases": allow_cases,
                 "authority_excludes_tool": "TOOL_RESULT" not in authority["rendered"],
                 "timeout_ms": armor.ARMOR_GATE_TIMEOUT_MS}
    if not ok_gate:
        armor_res["failures"] = af + ["gate cases"]
    report = {
        "inputs": {"host_mode": host.get("mode"),
                   "frames_bytes": os.path.getsize(frames_path)},
        "v5": {"returncode": v5r["returncode"],
               "verdict": v5j["verdict"] if v5j else None,
               "capture_validity": v5j["capture_validity"] if v5j else None,
               "validation_errors": v5j["validation_errors"] if v5j else None,
               "loss_findings": v5j["loss_findings"] if v5j else None,
               "unknown_findings": v5j["unknown_findings"] if v5j else None,
               "performance_eligible": v5j["eligibility"]["performance_eligible"] if v5j else None,
               "block_codes": [b["code"] for b in (v5j or {}).get("eligibility", {}).get("block_reasons", [])],
               "accounting": (v5j or {}).get("accounting")},
        "per_step": per_step,
        "totals": dict(totals),
        "tape_rows": tape_rows,
        "events": eo,
        "armor": armor_res,
        "source_anchors": {"H": anchors, "V": v_anchors},
        "format_gaps": FORMAT_GAPS,
        "checks": checks,
        "checks_ok": all(c["ok"] for c in checks),
    }
    report["eligibility"] = integration_eligibility(v5r, frames, eo,
                                                    {"ok": armor_res["ok"],
                                                     "failures": armor_res["failures"]},
                                                    snapshot_path)
    return report


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--frames", required=True)
    ap.add_argument("--snapshot")
    ap.add_argument("--host", required=True)
    ap.add_argument("--tape", required=True)
    ap.add_argument("--v5", required=True)
    ap.add_argument("--h", required=True)
    ap.add_argument("--v")
    ap.add_argument("--out")
    a = ap.parse_args()
    snap = a.snapshot if a.snapshot and os.path.exists(a.snapshot) else None
    r = analyze(a.frames, snap, a.host, a.tape, a.v5, a.h, a.v)
    if a.out:
        json.dump(r, open(a.out, "w"), indent=1)
    print(f"checks={len(r['checks'])} fail={sum(not c['ok'] for c in r['checks'])} "
          f"v5_verdict={r['v5']['verdict']} v5_eligible={r['v5']['performance_eligible']} "
          f"integrated_eligible={r['eligibility']['performance_eligible']} "
          f"blocks={[b['code'] for b in r['eligibility']['blocks']]}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
