#!/usr/bin/env python3
"""Independent D77 red/green fixtures for v3d caller protocol compatibility/provenance.

CPU-only, deterministic, no sockets/HTTP. Frames follow v3d control-plane framing:
each non-error frame has id/object/created/model; tool-start has id/type=function,
tool-args fragments omit id/type; error frames and [DONE] are outside that envelope.
"""
import hashlib
import re
import unittest

import workload_eval as we

WIRE_RE = re.compile(r"^[0-9a-f]{32}$")
V3D_ID_RE = re.compile(r"^chatcmpl-[0-9a-f]{24}$")
CREATED = 1_700_000_000
MODEL = "mock-model"
DESKTOP = 1_000_000


class Ids:
    seq = 0

    @classmethod
    def next(cls, prefix="chatcmpl-", n=24):
        cls.seq += 1
        digest = hashlib.sha256(f"d77-fixture:{cls.seq}".encode()).hexdigest()
        return prefix + digest[:n]


def envelope(cid, *, model=MODEL, created=CREATED, obj="chat.completion.chunk"):
    return {"id": cid, "object": obj, "created": created, "model": model}


def chunk(cid, delta=None, *, finish=None, usage=None, model=MODEL, created=CREATED,
          **env_overrides):
    obj = envelope(cid, model=model, created=created, **env_overrides)
    obj["choices"] = [{"index": 0, "delta": {} if delta is None else delta,
                       "finish_reason": finish}]
    obj["usage"] = None
    if usage is not None:
        obj["usage"] = usage
    return obj


def usage_chunk(cid, *, prompt=10, completion=4, model=MODEL, created=CREATED,
                **env_overrides):
    obj = envelope(cid, model=model, created=created, **env_overrides)
    obj["choices"] = []
    obj["usage"] = {
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "total_tokens": prompt + completion,
        "prompt_tokens_details": {"cached_tokens": 0},
        "completion_tokens_details": {"reasoning_tokens": 0},
    }
    return obj


def build_raw(turn, offer_ns, cid, *, model=MODEL, prompt_tokens=10,
              omit_identity_on=None, frame_overrides=None):
    """Build v3d-shaped streaming frames for one canonical turn."""
    canon = turn["canonical"]
    calls = canon.get("tool_calls") or []
    finish_reason = canon.get("finish_reason") or ("tool_calls" if calls else "stop")
    events = []
    ns = offer_ns + 1 * DESKTOP
    events.append((ns, chunk(cid, {"role": "assistant", "content": ""}, model=model)))

    def add(obj, kind):
        nonlocal ns
        if omit_identity_on == kind:
            for key in ("id", "object", "created", "model"):
                obj.pop(key, None)
        if frame_overrides and kind in frame_overrides:
            obj.update(frame_overrides[kind])
        ns += 1 * DESKTOP
        events.append((ns, obj))

    reasoning = canon.get("reasoning") or ""
    if reasoning:
        add(chunk(cid, {"reasoning_content": reasoning}, model=model), "reasoning")
    visible = canon.get("visible") or ""
    if finish_reason != "tool_calls" and visible:
        add(chunk(cid, {"content": visible}, model=model), "content")
    for ci, call in enumerate(calls):
        start = chunk(cid, {"tool_calls": [{
            "index": ci, "id": call["id"], "type": "function",
            "function": {"name": call["name"], "arguments": ""}}]}, model=model)
        add(start, "tool_start")
        args = call["arguments"]
        if args:
            mid = max(1, len(args) // 2)
            for frag in (args[:mid], args[mid:]):
                if not frag:
                    continue
                add(chunk(cid, {"tool_calls": [{
                    "index": ci, "function": {"arguments": frag}}]}, model=model), "tool_args")
    add(chunk(cid, {}, finish=finish_reason, model=model), "finish")
    add(usage_chunk(cid, prompt=prompt_tokens, completion=4, model=model), "usage")
    end_ns = ns + 1 * DESKTOP
    events.append((end_ns, we.DONE))
    return we.RawStream(offer_ns=offer_ns, start_ns=offer_ns + 500_000, end_ns=end_ns,
                        status=200, headers={}, events=events, error=None)


class RecordingTransport:
    def __init__(self, raws):
        self.raws = list(raws)
        self.requests = []
        self.wire_sessions = []

    def post_stream(self, payload, session_id=None, timeout=None, **kwargs):
        self.requests.append((session_id, payload))
        self.wire_sessions.append(kwargs.get("wire_session_id"))
        if not self.raws:
            return we.RawStream(offer_ns=0, start_ns=0, end_ns=0, status=0, headers={},
                                events=[], error="no scripted response")
        return self.raws.pop(0)


def raw_for_turn(turn, offer_ns=1_000_000_000, **kwargs):
    cid = kwargs.pop("cid", None) or Ids.next()
    return build_raw(turn, offer_ns, cid, **kwargs)


def corpus_raws(case, start=1_000_000_000, **kwargs):
    raws = []
    offer = start
    for turn in case["turns"]:
        raw = raw_for_turn(turn, offer, **kwargs)
        raws.append(raw)
        offer = raw.end_ns + 10 * DESKTOP
    return raws


class WireSessionTests(unittest.TestCase):
    def test_wire_sessions_are_32_hex_stable_for_chain_distinct_per_run(self):
        case = we.build_case("multi_turn_workflow", stream=0)
        tr = RecordingTransport(corpus_raws(case))
        res = we.run_case(tr, case, session_id="logical-wf", model=MODEL)
        self.assertEqual(res["status"], "PASS", res)
        self.assertEqual(res["session_id"], "logical-wf")
        self.assertEqual(len(tr.wire_sessions), 4)
        for wire in tr.wire_sessions:
            self.assertRegex(wire or "", WIRE_RE, tr.wire_sessions)
        self.assertEqual(len(set(tr.wire_sessions)), 1,
                         "same return chain must reuse one wire session")
        self.assertEqual(res.get("wire_session_id"), tr.wire_sessions[0])

        math = we.build_case("math", stream=0)
        tr2 = RecordingTransport([corpus_raws(math)[0]])
        tr3 = RecordingTransport([corpus_raws(math)[0]])
        r2 = we.run_case(tr2, math, session_id="same-label", model=MODEL)
        r3 = we.run_case(tr3, math, session_id="same-label", model=MODEL)
        self.assertEqual((r2["status"], r3["status"]), ("PASS", "PASS"))
        self.assertRegex(tr2.wire_sessions[0] or "", WIRE_RE)
        self.assertRegex(tr3.wire_sessions[0] or "", WIRE_RE)
        self.assertNotEqual(tr2.wire_sessions[0], tr3.wire_sessions[0],
                            "separate runs must not reuse a wire session")
        self.assertEqual(r2["session_id"], "same-label")
        self.assertEqual(r3["session_id"], "same-label")

    def test_http_transport_header_resolution_is_strict_hex_without_network(self):
        # __init__/resolution only; no connection or HTTP is opened here.
        tr = we.HttpTransport("http://127.0.0.1:1", "sk-not-real")
        wire = tr._resolve_wire_session_id("logical-label", None)
        self.assertRegex(wire, WIRE_RE)
        self.assertEqual(tr._resolve_wire_session_id("logical-label", None), wire)
        other = tr._resolve_wire_session_id("other-label", None)
        self.assertRegex(other, WIRE_RE)
        self.assertNotEqual(other, wire)
        explicit = "0123456789abcdef0123456789abcdef"
        self.assertEqual(tr._resolve_wire_session_id("ignored", explicit), explicit)
        with self.assertRaises(ValueError):
            tr._resolve_wire_session_id("logical-label", "not-a-32-hex-wire-session")
        fresh = we.HttpTransport("http://127.0.0.1:1", "sk-not-real")
        self.assertNotEqual(fresh._resolve_wire_session_id("logical-label", None), wire)


class CompletionIdentityTests(unittest.TestCase):
    def test_control_v3d_frames_pass(self):
        case = we.build_case("natural_prose", stream=0)
        tr = RecordingTransport([corpus_raws(case)[0]])
        res = we.run_case(tr, case, session_id="ctl", model=MODEL)
        self.assertEqual(res["status"], "PASS", res)

    def test_missing_and_foreign_identity_fields_cannot_qualify(self):
        case = we.build_case("math", stream=0)
        control = raw_for_turn(case["turns"][0])
        self.assertEqual(
            we.run_case(RecordingTransport([control]), case, session_id="ctl", model=MODEL)["status"],
            "PASS")

        mutations = {
            "missing_usage_identity": {"omit_identity_on": "usage"},
            "missing_content_identity": {"omit_identity_on": "content"},
            "foreign_id_frame": {"frame_overrides": {"content": {"id": Ids.next()}}},
            "forged_short_id": {"frame_overrides": {
                "content": {"id": "chatcmpl-FORGED"}, "finish": {"id": "chatcmpl-FORGED"},
                "usage": {"id": "chatcmpl-FORGED"}, "reasoning": {"id": "chatcmpl-FORGED"}}},
            "foreign_model_all": {"model": "other-model"},
            "foreign_object": {"frame_overrides": {"content": {"object": "chat.completion"}}},
            "foreign_created": {"frame_overrides": {"content": {"created": CREATED + 1}}},
        }
        for label, kwargs in mutations.items():
            with self.subTest(label=label):
                raw = raw_for_turn(case["turns"][0], **kwargs)
                res = we.run_case(RecordingTransport([raw]), case,
                                  session_id=label, model=MODEL)
                self.assertNotEqual(res["status"], "PASS", (label, res))
                errs = " ".join(res["turns"][0]["errors"])
                self.assertIn("completion", errs, (label, errs))

    def test_replayed_completion_id_within_run_rejected(self):
        case = we.build_case("math", stream=0)
        raw = raw_for_turn(case["turns"][0])
        tr = we.ScriptedTransport({"s": [raw, raw]})
        r1 = we.run_case(tr, case, session_id="s", model=MODEL)
        r2 = we.run_case(tr, case, session_id="s", model=MODEL)
        self.assertEqual(r1["status"], "PASS", r1)
        self.assertNotEqual(r2["status"], "PASS", r2)
        self.assertIn("completion identity", " ".join(r2["turns"][0]["errors"]))

        wf = we.build_case("multi_turn_workflow", stream=0)
        same = Ids.next()
        raws = [raw_for_turn(t, cid=same) for t in wf["turns"]]
        # make turns sequential in time
        raws = []
        offer = 1_000_000_000
        for t in wf["turns"]:
            r = raw_for_turn(t, offer, cid=same)
            raws.append(r)
            offer = r.end_ns + 10 * DESKTOP
        r = we.run_case(RecordingTransport(raws), wf, session_id="wf-same", model=MODEL)
        self.assertNotEqual(r["status"], "PASS", r)
        self.assertEqual(r["turns"][1]["status"], "PROTOCOL_ERROR", r["turns"])

    def test_replayed_identity_and_wire_sessions_across_concurrent_streams(self):
        case = we.build_case("math", stream=0)
        raw = raw_for_turn(case["turns"][0])
        tr = we.ScriptedTransport({"A": [raw], "B": [raw]})
        entries = [
            {"case": case, "session_id": "A", "workload": "math", "stream": 0},
            {"case": case, "session_id": "B", "workload": "math", "stream": 0},
        ]
        results = we.run_concurrent(tr, entries, model=MODEL)
        statuses = sorted(r["status"] for r in results)
        self.assertEqual(statuses, ["PASS", "PROTOCOL_ERROR"], results)
        wires = [w for _, w in tr.wire_requests]
        self.assertEqual(len(wires), 2)
        for w in wires:
            self.assertRegex(w or "", WIRE_RE)
        self.assertEqual(len(set(wires)), 2, "each concurrent stream needs a distinct wire session")
        summary = we.summarize_concurrency(results, 2)
        self.assertFalse(summary["all_pass"])


class ToolIdentityTests(unittest.TestCase):
    def test_v3d_tool_start_and_arg_fragments_validate_identity(self):
        case = we.build_case("structured_tool_invocation", stream=0)
        turn = case["turns"][0]
        expected_id = turn["canonical"]["tool_calls"][0]["id"]
        control = raw_for_turn(turn)
        tr = RecordingTransport([control])
        res = we.run_case(tr, case, session_id="tool-ctl", model=MODEL)
        self.assertEqual(res["status"], "PASS", res)
        self.assertEqual(res["turns"][0]["validated_calls"][0]["id"], expected_id)
        # v3d tool_args fragments in control deliberately omit id/type.
        arg_frames = [obj for _, obj in control.events
                      if isinstance(obj, dict) and
                      any(tc.get("function", {}).get("arguments")
                          for c in (obj.get("choices") or [])
                          for tc in (c.get("delta", {}).get("tool_calls") or []))]
        self.assertGreaterEqual(len(arg_frames), 2)
        self.assertTrue(all("id" not in c["delta"]["tool_calls"][0] and
                            "type" not in c["delta"]["tool_calls"][0]
                            for f in arg_frames
                            for c in f["choices"]
                            if c.get("delta", {}).get("tool_calls")))

        mutations = {
            "missing_id": {"frame_overrides": {"tool_start": {
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0, "type": "function",
                    "function": {"name": turn["canonical"]["tool_calls"][0]["name"],
                                 "arguments": ""}}]}, "finish_reason": None}]}}},
            "empty_id": {"frame_overrides": {"tool_start": {
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0, "id": "", "type": "function",
                    "function": {"name": turn["canonical"]["tool_calls"][0]["name"],
                                 "arguments": ""}}]}, "finish_reason": None}]}}},
            "non_string_id": {"frame_overrides": {"tool_start": {
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0, "id": 7, "type": "function",
                    "function": {"name": turn["canonical"]["tool_calls"][0]["name"],
                                 "arguments": ""}}]}, "finish_reason": None}]}}},
            "missing_type": {"frame_overrides": {"tool_start": {
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0, "id": expected_id,
                    "function": {"name": turn["canonical"]["tool_calls"][0]["name"],
                                 "arguments": ""}}]}, "finish_reason": None}]}}},
            "bad_type": {"frame_overrides": {"tool_start": {
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0, "id": expected_id, "type": "not_function",
                    "function": {"name": turn["canonical"]["tool_calls"][0]["name"],
                                 "arguments": ""}}]}, "finish_reason": None}]}}},
            "conflicting_arg_id": {"frame_overrides": {"tool_args": {
                "choices": [{"index": 0, "delta": {"tool_calls": [{
                    "index": 0, "id": "call_other",
                    "function": {"arguments": "{}"}}]}, "finish_reason": None}]}}},
        }
        for label, kwargs in mutations.items():
            with self.subTest(label=label):
                raw = raw_for_turn(turn, **kwargs)
                # For conflicting_arg_id the override replaces all arg frames; still
                # carries the same arguments as the canonical call only if split; use
                # canonical validation failure plus identity check is enough to reject.
                r = we.run_case(RecordingTransport([raw]), case,
                                session_id=label, model=MODEL)
                self.assertNotEqual(r["status"], "PASS", (label, r))
                self.assertEqual(r["turns"][0]["tool_calls_validated"], 0, label)

    def test_duplicate_tool_id_rejected(self):
        case = we.build_case("structured_tool_invocation", stream=0)
        turn = case["turns"][0]
        cid = Ids.next()
        call = turn["canonical"]["tool_calls"][0]
        # Two v3d tool_start frames sharing one id must fail closed.
        base = envelope(cid)
        ev = [
            (1_001_000_000, {**base, "choices": [{"index": 0, "delta": {"role": "assistant", "content": ""}, "finish_reason": None}], "usage": None}),
            (1_002_000_000, {**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "id": "call_dup", "type": "function", "function": {"name": call["name"], "arguments": ""}}]}, "finish_reason": None}], "usage": None}),
            (1_003_000_000, {**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 1, "id": "call_dup", "type": "function", "function": {"name": call["name"], "arguments": ""}}]}, "finish_reason": None}], "usage": None}),
            (1_004_000_000, {**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 0, "function": {"arguments": call["arguments"]}}]}, "finish_reason": None}], "usage": None}),
            (1_005_000_000, {**base, "choices": [{"index": 0, "delta": {"tool_calls": [{"index": 1, "function": {"arguments": call["arguments"]}}]}, "finish_reason": None}], "usage": None}),
            (1_006_000_000, {**base, "choices": [{"index": 0, "delta": {}, "finish_reason": "tool_calls"}], "usage": None}),
            (1_007_000_000, usage_chunk(cid, prompt=10, completion=4)),
            (1_008_000_000, we.DONE),
        ]
        raw2 = we.RawStream(offer_ns=1_000_000_000, start_ns=1_000_500_000,
                            end_ns=1_008_000_000, status=200, headers={}, events=ev,
                            error=None)
        r = we.run_case(RecordingTransport([raw2]), case, session_id="dup-id", model=MODEL)
        self.assertNotEqual(r["status"], "PASS")
        self.assertEqual(r["turns"][0]["tool_calls_validated"], 0)
        self.assertIn("duplicate", " ".join(r["turns"][0]["errors"]).lower())


class ProvenanceTests(unittest.TestCase):
    def test_missing_timestamps_do_not_become_exact_timing(self):
        case = we.build_case("math", stream=0)
        raw = raw_for_turn(case["turns"][0])
        self.assertFalse(any(isinstance(obj, dict) and "token_ticks" in obj
                             for _, obj in raw.events))
        res = we.run_case(RecordingTransport([raw]), case, session_id="no-ts", model=MODEL)
        self.assertEqual(res["status"], "PASS", res)
        turn = res["turns"][0]
        self.assertFalse(res["exact_token_timing"])
        self.assertFalse(turn["exact_token_timing"])
        self.assertFalse(turn["token_timing_observable"])
        self.assertIsNone(turn["decode_tok_s"])
        self.assertIsNone(turn["exact_token_ticks"])
        self.assertIsNone(turn["timing"]["first_token_tick_ms"])
        self.assertFalse(turn["rolling_10s"]["eligible_10s"])
        self.assertIsNone(res["session_metrics"])

    def test_synthetic_counts_and_timestamps_are_labelled_in_report(self):
        self.assertNotIn("native", we.FRAMING_ID.lower())
        case = we.build_case("math", stream=0, long_target=1_000)
        rec = case["long"]
        self.assertEqual(rec.get("positions_kind"), "synthetic")
        self.assertIs(rec.get("native_count_verified"), False)

        plan = we.build_plan(workloads=("math",), ss=(), solo=True, scale=False)
        tr = we.build_mock_transport(plan)
        run = we.run_plan(tr, plan, model=MODEL)
        report = we.build_report(plan, run, mock=True)
        self.assertTrue(report["all_pass"], report)
        prov = report.get("provenance") or {}
        self.assertEqual(prov.get("prompt_positions"), "synthetic")
        self.assertIs(prov.get("native_prompt_tokens_verified"), False)
        self.assertEqual(prov.get("token_timestamps"), "explicit_token_ticks_only")
        self.assertIs(prov.get("v3d_wire_token_ticks"), False)
        limitations = " ".join(report.get("limitations") or []).lower()
        self.assertIn("synthetic", limitations)
        self.assertIn("token_ticks", limitations)


if __name__ == "__main__":
    unittest.main()
