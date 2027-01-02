#!/usr/bin/env python3
"""F03 blind probes against the d64 offline workload benchmark.

Read-only. Imports workload_eval with bytecode writing disabled, never constructs
HttpTransport, never calls main(), and installs a sys.addaudithook that raises on
any socket, subprocess or out-of-scratch file write. No generated output is executed.
"""
import ast
import inspect
import json
import os
import random
import sys

WORK = os.path.dirname(os.path.abspath(__file__))
D64 = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/d64"
V3D = "/tmp/hm-delivery-study.CoKUaGGX/review/reference-wave8/control-plane"

sys.dont_write_bytecode = True

BLOCKED = ("socket.", "subprocess.", "os.system", "os.exec", "os.posix_spawn",
           "os.fork", "urllib.", "http.client.")


def _audit(event, args):
    if event.startswith(BLOCKED):
        raise RuntimeError("blocked audit event: " + event)
    if event == "open":
        mode = args[1] if len(args) > 1 else None
        if isinstance(mode, str) and any(c in mode for c in "wax+"):
            path = os.path.abspath(str(args[0]))
            if not path.startswith(WORK):
                raise RuntimeError("blocked write outside scratch: " + path)


sys.addaudithook(_audit)

sys.path.insert(0, D64)
import workload_eval as we  # noqa: E402

NL = chr(10)
OFFER = 1_000_000_000
RESULTS = []


def record(name, verdict, detail):
    RESULTS.append({"probe": name, "verdict": verdict, "detail": detail})
    print("[" + verdict + "] " + name + " :: " + json.dumps(detail, sort_keys=True)[:400])


# ---------------------------------------------------------------- builders
def make_raw(chunks, prompt_tokens, completion_tokens, reasoning_tokens=0,
             finish_reason="stop", omit_done=False):
    """chunks: list of (delivery_ns, delta_dict, tick_list)."""
    start = OFFER
    events = [(start + 1_000_000,
               {"choices": [{"index": 0, "delta": {"role": "assistant", "content": ""},
                             "finish_reason": None}]})]
    prev = events[-1][0]
    for ns, delta, ticks in chunks:
        floor = (ticks[-1]["tick_ns"] + 1_000_000) if ticks else 0
        ns = max(ns, prev + 1, floor)
        obj = {"choices": [{"index": 0, "delta": delta, "finish_reason": None}]}
        if ticks:
            obj["token_ticks"] = ticks
        events.append((ns, obj))
        prev = ns
    finish_ns = prev + 1_000_000
    events.append((finish_ns, {"choices": [{"index": 0, "delta": {},
                                            "finish_reason": finish_reason}]}))
    usage_ns = finish_ns + 1_000_000
    events.append((usage_ns, {"choices": [], "usage": {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": reasoning_tokens}}}))
    end = usage_ns + 1_000_000
    if not omit_done:
        events.append((end, we.DONE))
    else:
        end = usage_ns
    return we.RawStream(offer_ns=OFFER, start_ns=start, end_ns=end, status=200,
                        headers={}, events=events, error=None)


def ticks(n, channel, t0, dt):
    return [{"tick_ns": t0 + i * dt, "channel": channel} for i in range(n)]


def split_text(text, size):
    return [text[i:i + size] for i in range(0, len(text), size)]


def run_one(raw, case, sid="probe"):
    tr = we.ScriptedTransport({sid: [raw]})
    return we.run_case(tr, case, session_id=sid)


def brief(res):
    t0 = res["turns"][0] if res["turns"] else {}
    tm = t0.get("timing") or {}
    return {"status": res["status"], "reason": res["reason"],
            "exact_token_timing": res["exact_token_timing"],
            "first_token_tick_ms": tm.get("first_token_tick_ms"),
            "first_visible_ms": t0.get("first_visible_ms"),
            "decode_tok_s": tm.get("decode_tok_s"),
            "errors": (t0.get("errors") or [])[:4]}


# ---------------------------------------------------------------- P1 oracle
def oracle_candidates(times, start, end, window):
    last = end - window
    cands = {start, last}
    for t in times:
        if start <= t + 1 <= last:
            cands.add(t + 1)
    best = None
    for t in sorted(cands):
        c = sum(1 for x in times if t <= x < t + window)
        if best is None or c < best:
            best = c
    return best


def oracle_dense(times, start, end, window):
    last = end - window
    best = None
    for t in range(start, last + 1):
        c = sum(1 for x in times if t <= x < t + window)
        if best is None or c < best:
            best = c
    return best


def p1_oracle():
    rng = random.Random(20261230)
    bad_cand = 0
    bad_dense = 0
    trials = 0
    for _ in range(400):
        window = rng.choice([10, 37, 100, 1000])
        span = window + rng.randint(0, 400)
        start = 10_000
        end = start + span
        n = rng.randint(0, 40)
        times = sorted(rng.randint(start, end - 1) for _ in range(n))
        if rng.random() < 0.4:
            times = sorted(times + [rng.randint(start, end - 1) for _ in range(5)])
        got, _w = we.worst_window(times, start, end, window)
        trials += 1
        if got != oracle_candidates(times, start, end, window):
            bad_cand += 1
        if span <= 1200 and got != oracle_dense(times, start, end, window):
            bad_dense += 1
    record("P1 worst_window vs independent oracles",
           "OK" if bad_cand == 0 and bad_dense == 0 else "DEFECT",
           {"trials": trials, "mismatch_vs_candidate_oracle": bad_cand,
            "mismatch_vs_dense_oracle": bad_dense})


# ---------------------------------------------------------------- P2 channel
def p2_channel():
    case = we.build_case("natural_prose", stream=0)
    canon = case["turns"][0]["canonical"]
    vis = canon["visible"]
    rea = canon["reasoning"]
    vfrags = split_text(vis, 40)
    rfrags = split_text(rea, 40)
    t0 = OFFER + 10_000_000
    dt = 1_000_000

    def build(swap):
        chunks = []
        cursor = t0
        for f in rfrags:
            n = max(1, len(f) // 4)
            ch = "visible" if swap else "reasoning"
            chunks.append((cursor + 5_000_000, {"reasoning_content": f}, ticks(n, ch, cursor, dt)))
            cursor += n * dt + 1_000_000
        for f in vfrags:
            n = max(1, len(f) // 4)
            ch = "reasoning" if swap else "visible"
            chunks.append((cursor + 5_000_000, {"content": f}, ticks(n, ch, cursor, dt)))
            cursor += n * dt + 1_000_000
        total = sum(len(c[2]) for c in chunks)
        rcount = sum(1 for c in chunks for t in c[2] if t["channel"] == "reasoning")
        return make_raw(chunks, case["prompt_tokens"], total, reasoning_tokens=rcount)

    ok = run_one(build(False), case)
    bad = run_one(build(True), case)
    record("P2 tick channel label vs carrying frame",
           "FALSE_PASS" if bad["status"] == "PASS" and bad["exact_token_timing"] else "OK",
           {"control": brief(ok), "swapped": brief(bad)})


# ---------------------------------------------------------------- P2b detach
def p2b_detached():
    case = we.build_case("natural_prose", stream=0)
    canon = case["turns"][0]["canonical"]
    vis = canon["visible"]
    rea = canon["reasoning"]
    n_vis = len(split_text(vis, 40))
    n_rea = len(split_text(rea, 40))
    total = 0
    first_ticks = []
    for i in range(n_rea):
        first_ticks += ticks(8, "reasoning", OFFER + 1_000_000 + total * 1000, 1000)
        total += 8
    for i in range(n_vis):
        first_ticks += ticks(8, "visible", OFFER + 1_000_000 + total * 1000, 1000)
        total += 8
    rcount = sum(1 for t in first_ticks if t["channel"] == "reasoning")
    chunks = [(OFFER + 1_000_000, {"role": "assistant", "content": ""}, first_ticks)]
    cursor = OFFER + 50_000_000_000
    for f in split_text(rea, 40):
        chunks.append((cursor, {"reasoning_content": f}, []))
        cursor += 1_000_000_000
    for f in split_text(vis, 40):
        chunks.append((cursor, {"content": f}, []))
        cursor += 1_000_000_000
    raw = make_raw(chunks, case["prompt_tokens"], total, reasoning_tokens=rcount)
    res = run_one(raw, case)
    b = brief(res)
    record("P2b all ticks on first frame, content 50s later",
           "FALSE_PASS" if (res["status"] == "PASS" and res["exact_token_timing"]
                            and (b["decode_tok_s"] or 0) > 10000) else "OK", b)


# ---------------------------------------------------------------- P3 contiguity
def p3_contiguity():
    case = we.build_case("natural_prose", stream=0)
    canon = case["turns"][0]["canonical"]
    vis = canon["visible"]
    rea = canon["reasoning"]
    frags = split_text(vis, 60)
    rfrags = split_text(rea, 60)
    t0 = OFFER + 10_000_000

    def build(vis_frags, dup_index=None):
        chunks = []
        cursor = t0
        for f in rfrags:
            chunks.append((cursor, {"reasoning_content": f}, ticks(4, "reasoning", cursor, 500_000)))
            cursor += 3_000_000
        for i, f in enumerate(vis_frags):
            chunks.append((cursor, {"content": f}, ticks(4, "visible", cursor, 500_000)))
            cursor += 3_000_000
            if dup_index is not None and i == dup_index:
                chunks.append((cursor, {"content": f}, ticks(4, "visible", cursor, 500_000)))
                cursor += 3_000_000
        total = sum(len(c[2]) for c in chunks)
        rcount = sum(1 for c in chunks for t in c[2] if t["channel"] == "reasoning")
        return make_raw(chunks, case["prompt_tokens"], total, reasoning_tokens=rcount)

    control = run_one(build(frags), case)
    dropped = []
    for i in range(len(frags) - 1):
        kept = frags[:i] + frags[i + 1:]
        r = run_one(build(kept), case)
        dropped.append({"dropped_index": i, "status": r["status"]})
    dup = run_one(build(frags, dup_index=1), case)
    stall_chunks = []
    cursor = t0
    for j, f in enumerate(rfrags):
        stall_chunks.append((cursor, {"reasoning_content": f}, ticks(4, "reasoning", cursor, 500_000)))
        cursor += 3_000_000
    for j, f in enumerate(frags):
        if j == 1:
            cursor += 30_000_000_000
        stall_chunks.append((cursor, {"content": f}, ticks(4, "visible", cursor, 500_000)))
        cursor += 3_000_000
    total = sum(len(c[2]) for c in stall_chunks)
    rcount = sum(1 for c in stall_chunks for t in c[2] if t["channel"] == "reasoning")
    stalled = run_one(make_raw(stall_chunks, case["prompt_tokens"], total,
                               reasoning_tokens=rcount), case)
    n_pass_drop = sum(1 for d in dropped if d["status"] == "PASS")
    record("P3 dropped / duplicated / stalled frames",
           "FALSE_PASS" if (n_pass_drop or dup["status"] == "PASS"
                             or stalled["status"] == "PASS") else "OK",
           {"control": brief(control), "drops_that_still_pass": n_pass_drop,
            "drop_variants": dropped, "duplicate_frame": brief(dup),
            "stalled_30s": brief(stalled)})


# ---------------------------------------------------------------- P4 identity
def p4_identity():
    case = we.build_case("natural_prose", stream=0)
    canon = case["turns"][0]["canonical"]
    chunks = []
    cursor = OFFER + 10_000_000
    for f in split_text(canon["reasoning"], 60):
        chunks.append((cursor, {"reasoning_content": f}, ticks(4, "reasoning", cursor, 500_000)))
        cursor += 3_000_000
    for f in split_text(canon["visible"], 60):
        chunks.append((cursor, {"content": f}, ticks(4, "visible", cursor, 500_000)))
        cursor += 3_000_000
    total = sum(len(c[2]) for c in chunks)
    rcount = sum(1 for c in chunks for t in c[2] if t["channel"] == "reasoning")
    raw = make_raw(chunks, case["prompt_tokens"], total, reasoning_tokens=rcount)
    base = run_one(raw, case)

    forged = we.RawStream(offer_ns=raw.offer_ns, start_ns=raw.start_ns, end_ns=raw.end_ns,
                          status=raw.status, headers=raw.headers, error=raw.error,
                          events=[(ns, (dict(p, id="chatcmpl-FORGED", model="other-model",
                                            created=1, object="chat.completion.chunk")
                                        if isinstance(p, dict) else p))
                                  for ns, p in raw.events])
    res_forged = run_one(forged, case)

    src = inspect.getsource(we.analyze_raw)
    tree = ast.parse(src)
    keys = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Subscript) and isinstance(node.value, ast.Name) and node.value.id == "payload":
            if isinstance(node.slice, ast.Constant) and isinstance(node.slice.value, str):
                keys.add(node.slice.value)
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) and node.func.attr == "get":
            if isinstance(node.func.value, ast.Name) and node.func.value.id == "payload":
                if node.args and isinstance(node.args[0], ast.Constant):
                    keys.add(node.args[0].value)
    identity_keys = sorted(k for k in keys if k in ("id", "model", "created", "object"))

    tr = we.ScriptedTransport({"s": [raw, raw]})
    r1 = we.run_case(tr, case, session_id="s")
    r2 = we.run_case(tr, case, session_id="s")
    record("P4 response identity and replay",
           "FALSE_PASS" if (res_forged["status"] == "PASS" and not identity_keys
                            and r1["status"] == "PASS" and r2["status"] == "PASS") else "OK",
           {"control": brief(base), "forged_id_model_created": brief(res_forged),
            "payload_keys_read_by_analyze_raw": sorted(keys),
            "identity_keys_read": identity_keys,
            "same_raw_replayed_to_two_requests": [r1["status"], r2["status"]]})


# ---------------------------------------------------------------- P5 circular
def p5_prompt_circularity():
    case = we.build_case("natural_prose", stream=0, long_target=409_600)
    positions = case["long"]["positions"]
    tr = we.mock_case_transport(case, session_id="long1")
    raw = tr.raws["long1"][0]
    echoed = None
    for _ns, p in raw.events:
        if isinstance(p, dict) and isinstance(p.get("usage"), dict):
            echoed = p["usage"]["prompt_tokens"]
    res = run_one(raw, case, sid="long1")
    tampered = we.RawStream(offer_ns=raw.offer_ns, start_ns=raw.start_ns, end_ns=raw.end_ns,
                            status=raw.status, headers=raw.headers, error=raw.error,
                            events=[(ns, (dict(p, usage=dict(p["usage"], prompt_tokens=positions + 1,
                                            total_tokens=positions + 1 + p["usage"]["completion_tokens"]))
                                          if isinstance(p, dict) and isinstance(p.get("usage"), dict)
                                          else p))
                                    for ns, p in raw.events])
    res_bad = run_one(tampered, case, sid="long2")
    record("P5 long prompt_tokens check is self-referential",
           "CIRCULAR" if (echoed == positions and res["status"] == "PASS"
                          and res_bad["status"] != "PASS") else "OK",
           {"receipt_positions": positions, "mock_usage_prompt_tokens": echoed,
            "case_prompt_tokens": case["prompt_tokens"],
            "mock_run": brief(res), "tampered_plus_one": brief(res_bad)})


# ---------------------------------------------------------------- P6 tokenizer
def p6_tokenizer():
    path = V3D + "/tests/fixtures/tokenizer_parity.json"
    with open(path, "r") as fh:
        fix = json.load(fh)
    tok = we.SyntheticTokenizer()
    exact = 0
    ratios = []
    worst = []
    numeric = []
    for s, ids in zip(fix["strings"], fix["ids"]):
        synth = tok.count(s)
        real = len(ids)
        if synth == real:
            exact += 1
        if synth:
            ratios.append(real / synth)
        worst.append((abs(real - synth), s[:48], synth, real))
        if any(c.isdigit() for c in s) and len(s) < 60:
            numeric.append((s, synth, real))
    worst.sort(reverse=True)
    ratios.sort()
    med = ratios[len(ratios) // 2] if ratios else None
    rng = random.Random(7)
    blocks = [we._long_block(0, i, rng) for i in range(20)]
    block_synth = [tok.count(b) for b in blocks]
    record("P6 synthetic tokenizer vs v3d parity fixture",
           "DIVERGENT" if exact < len(fix["strings"]) else "OK",
           {"fixture_strings": len(fix["strings"]), "exact_count_matches": exact,
            "median_real_over_synthetic": med,
            "min_ratio": ratios[0] if ratios else None,
            "max_ratio": ratios[-1] if ratios else None,
            "worst_examples": worst[:4],
            "numeric_examples": numeric[:6],
            "long_block_synthetic_counts_sample": block_synth[:6]})


# ---------------------------------------------------------------- P7 session id
def v3d_session_ok(raw):
    if len(raw) != 32:
        return False
    for c in raw:
        if c not in "0123456789abcdefABCDEF":
            return False
    return True


def p7_session_ids():
    plan = we.build_plan(long_target=0)
    ids = [e["session_id"] for e in plan["solo"]]
    for entries in plan["scale"].values():
        ids += [e["session_id"] for e in entries]
    case = we.build_case("natural_prose", stream=0)
    default_sid = case["id"] + "-s" + str(case["stream"]) + "-v" + str(case["variant"])
    ids.append(default_sid)
    tr = we.mock_case_transport(case, session_id="probe-sid")
    we.run_case(tr, case, session_id="probe-sid")
    used = [sid for sid, _payload in tr.requests]
    bad = [s for s in ids if not v3d_session_ok(s)]
    record("P7 session ids vs v3d parse_session_id rule",
           "INCOMPATIBLE" if bad else "OK",
           {"ids_checked": len(ids), "ids_rejected_by_v3d": len(bad),
            "examples": ids[:4], "default_sid": default_sid,
            "ids_actually_sent_in_mock": used})


# ---------------------------------------------------------------- P8 windows
def p8_windows():
    case = we.build_case("long_reasoning", stream=0)
    canon = case["turns"][0]["canonical"]
    t0 = OFFER + 10_000_000

    def build(n_ticks, spacing_ns, hole_after=None, hole_ns=0):
        chunks = []
        cursor = t0
        rfrags = split_text(canon["reasoning"], 80)
        vfrags = split_text(canon["visible"], 80)
        per = max(1, n_ticks // (len(rfrags) + len(vfrags)))
        emitted = 0
        for f in rfrags:
            n = min(per, n_ticks - emitted)
            chunks.append((cursor, {"reasoning_content": f}, ticks(n, "reasoning", cursor, spacing_ns)))
            emitted += n
            cursor += max(1, n) * spacing_ns + 1_000_000
        for i, f in enumerate(vfrags):
            if hole_after is not None and i == hole_after:
                cursor += hole_ns
            n = min(per, n_ticks - emitted)
            chunks.append((cursor, {"content": f}, ticks(n, "visible", cursor, spacing_ns)))
            emitted += n
            cursor += max(1, n) * spacing_ns + 1_000_000
        total = sum(len(c[2]) for c in chunks)
        rcount = sum(1 for c in chunks for t in c[2] if t["channel"] == "reasoning")
        return make_raw(chunks, case["prompt_tokens"], total, reasoning_tokens=rcount)

    fast = run_one(build(1000, 25_000_000), case, sid="fast")
    starved = run_one(build(1000, 25_000_000, hole_after=1, hole_ns=20_000_000_000), case,
                      sid="starved")
    sum2 = we.summarize_concurrency([fast, starved], 2)
    rows = []
    for r in (fast, starved):
        ticks_all = sorted(r["_ticks"], key=lambda x: x["tick_ns"])
        first = ticks_all[0]["tick_ns"]
        end = max(r["_session_end_ns"], ticks_all[-1]["tick_ns"])
        m = we.measure_ticks(ticks_all, first, end)
        rows.append({"sid": r["session_id"], "status": r["status"],
                     "rolling": m["rolling_10s"]})
    record("P8 per-session rolling floor and starvation",
           "OK" if not sum2["all_passed_400_in_10s"] else "FALSE_PASS",
           {"per_session": rows,
            "suite_all_passed_400_in_10s": sum2["all_passed_400_in_10s"],
            "suite_min_rolling_10s_tok_s": sum2["min_rolling_10s_tok_s"],
            "suite_slowest_stream": sum2["slowest_stream"]})


# ---------------------------------------------------------------- P9 exclusions
def p9_mock_report():
    plan = we.build_plan(long_target=0)
    tr = we.build_mock_transport(plan)
    run = we.run_plan(tr, plan, model="mock-model")
    rep = we.build_report(plan, run, model="mock-model", mock=True)
    elig = {}
    for s, block in rep["scaling"].items():
        elig[s] = {"all_pass": block["all_pass"],
                   "all_passed_400_in_10s": block["all_passed_400_in_10s"],
                   "min_rolling_10s_tok_s": block["min_rolling_10s_tok_s"],
                   "eligible_streams": sum(1 for st in block["streams"]
                                           if (st.get("rolling_10s") or {}).get("eligible_10s"))}
    cached = set()
    for wid, res in rep["solo"].items():
        for t in res["turns"]:
            cached.add((t.get("usage") or {}).get("cached_tokens"))
    record("P9 what the offline mock report can and cannot show",
           "EXCLUSION" if not any(v["all_passed_400_in_10s"] for v in elig.values()) else "OK",
           {"report_all_pass": rep["all_pass"], "scaling": elig,
            "solo_cached_tokens_values": sorted(x for x in cached if x is not None),
            "mock": rep["mock"]})


# ---------------------------------------------------------------- P10 floor control
def p10_floor_control():
    start = 1_000_000_000
    uniform = [start + i * 20_000_000 for i in range(1000)]
    a = we.rolling_10s(uniform, start, start + 20_000_000_000)
    burst = ([start + i * 1_000_000 for i in range(400)]
             + [start + 30_000_000_000 + i * 1_000_000 for i in range(400)])
    b = we.rolling_10s(burst, start, start + 40_000_000_000)
    record("P10 rolling floor positive and negative control",
           "OK" if a["passed_400"] and not b["passed_400"] else "DEFECT",
           {"uniform_20ms": {k: a[k] for k in ("eligible_10s", "worst_10s_tokens", "passed_400")},
            "two_bursts_30s_apart": {k: b[k] for k in ("eligible_10s", "worst_10s_tokens", "passed_400")}})


# ---------------------------------------------------------------- P11 tool fields
def p11_tool_fields():
    case = we.build_case("structured_tool_invocation", stream=0)
    canon = case["turns"][0]["canonical"]
    call = canon["tool_calls"][0]

    def build(id_value, with_type):
        chunks = []
        cursor = OFFER + 10_000_000
        for f in split_text(canon["reasoning"], 60):
            chunks.append((cursor, {"reasoning_content": f}, ticks(4, "reasoning", cursor, 500_000)))
            cursor += 3_000_000
        tc = {"index": 0, "function": {"name": call["name"], "arguments": call["arguments"]}}
        if id_value is not None:
            tc["id"] = id_value
        if with_type:
            tc["type"] = "function"
        chunks.append((cursor, {"tool_calls": [tc]}, ticks(8, "tool", cursor, 500_000)))
        cursor += 5_000_000
        total = sum(len(c[2]) for c in chunks)
        rcount = sum(1 for c in chunks for t in c[2] if t["channel"] == "reasoning")
        return make_raw(chunks, case["prompt_tokens"], total, reasoning_tokens=rcount,
                        finish_reason="tool_calls")

    out = {}
    for label, idv, wt in (("control", "call_ok", True), ("no_id", None, True),
                           ("empty_id", "", True), ("no_type", "call_ok", False)):
        res = run_one(build(idv, wt), case, sid=label)
        vc = res["turns"][0]["validated_calls"] if res["turns"] else []
        out[label] = {"status": res["status"], "exact": res["exact_token_timing"],
                      "validated_call_id": (vc[0]["id"] if vc else None)}
    record("P11 tool call id and type are not qualified",
           "FALSE_PASS" if (out["no_id"]["status"] == "PASS" and out["empty_id"]["status"] == "PASS"
                            and out["no_type"]["status"] == "PASS") else "OK", out)


# ---------------------------------------------------------------- P12 followup
def p12_followup():
    case = we.build_case("multi_turn_workflow", stream=0)
    has_ext = any("external_after_ms" in t for t in case["turns"])
    tr = we.mock_case_transport(case, session_id="wf")
    res = we.run_case(tr, case, session_id="wf")
    cfg = [t["timing"]["prior_external_configured_ms"] for t in res["turns"]]
    record("P12 tool continuation assumes zero external tool time",
           "OPTIMISTIC" if (not has_ext and all(c in (None, 0) for c in cfg)) else "OK",
           {"status": res["status"], "followup_delays_ms": res["followup_delays_ms"],
            "prior_external_configured_ms": cfg,
            "any_turn_sets_external_after_ms": has_ext})


def main():
    p1_oracle()
    p2_channel()
    p2b_detached()
    p3_contiguity()
    p4_identity()
    p5_prompt_circularity()
    p6_tokenizer()
    p7_session_ids()
    p8_windows()
    p9_mock_report()
    p10_floor_control()
    p11_tool_fields()
    p12_followup()
    out = os.path.join(WORK, "probe_results.json")
    with open(out, "w") as fh:
        json.dump({"harness": we.HARNESS_VERSION, "results": RESULTS}, fh, indent=2,
                  sort_keys=True)
    print("wrote " + out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
