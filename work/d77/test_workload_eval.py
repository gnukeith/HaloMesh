#!/usr/bin/env python3
"""Tests for the compact stdlib workload evaluation harness (core streaming + timing)."""
import ast
import copy
import hashlib
import json
import re
import unittest
from pathlib import Path

import workload_eval as we


class SseDecoderTests(unittest.TestCase):
    def test_byte_fragmented_json_and_split_think_tags(self):
        cid = we.new_completion_id()
        env = {"id": cid, "object": we.V3D_CHUNK_OBJECT,
               "created": 1_700_000_000, "model": "mock-model"}
        payloads = [
            {**env, "choices": [{"delta": {"content": "<thi"}, "finish_reason": None}]},
            {**env, "choices": [{"delta": {"content": "nk>plan"}, "finish_reason": None}]},
            {**env, "choices": [{"delta": {"content": " ok</th"}, "finish_reason": None}]},
            {**env, "choices": [{"delta": {"content": "ink>\n{\"a\":"}, "finish_reason": None}]},
            {**env, "choices": [{"delta": {"content": " 7}"}, "finish_reason": None}]},
            {**env, "choices": [{"delta": {}, "finish_reason": "stop"}]},
        ]
        wire = b"".join(
            b"data: " + json.dumps(p, separators=(",", ":")).encode() + b"\n\n"
            for p in payloads
        ) + b"data: [DONE]\n\n"
        dec = we.SseDecoder()
        events = []
        for i in range(0, len(wire), 3):  # split JSON and tags mid-byte
            for ev in dec.feed(wire[i:i + 3]):
                events.append(ev)
        self.assertEqual(dec.finish(), b"")
        objs = [json.loads(e.data) for e in events if e.data != "[DONE]"]
        self.assertEqual(len(objs), 6)
        self.assertEqual(events[-1].data, "[DONE]")
        # Analyze with explicit timestamps and think splitter.
        rows = [(1_000 + i * 100, json.loads(e.data) if e.data != "[DONE]" else "[DONE]")
                for i, e in enumerate(events)]
        raw = we.RawStream(offer_ns=0, start_ns=500, end_ns=2_000, status=200,
                           headers={}, events=rows, error=None)
        p = we.analyze_raw(raw)
        self.assertEqual(p.visible_text, "\n{\"a\": 7}")
        self.assertEqual(p.reasoning_text, "plan ok")
        self.assertEqual(p.finish_reason, "stop")
        self.assertTrue(p.done_seen)

    def test_sse_comments_multiline_data_and_crlf(self):
        wire = (b": keepalive\r\n\r\n"
                b"event: message\r\n"
                b"data: {\"choices\":[{\"delta\":{\"content\":\"hi\"},\r\n"
                b"data: \"finish_reason\":null}]}\r\n\r\n"
                b"data: [DONE]\r\n\r\n")
        dec = we.SseDecoder()
        events = list(dec.feed(wire))
        self.assertEqual([e.data for e in events][-1], "[DONE]")
        obj = json.loads(events[0].data)
        self.assertEqual(obj["choices"][0]["delta"]["content"], "hi")
        self.assertEqual(dec.finish(), b"")

    def test_unterminated_event_at_eof_is_flagged(self):
        dec = we.SseDecoder()
        events = list(dec.feed(b"data: {\"choices\":[]}\n\n data: partial"))
        self.assertEqual(len(events), 1)
        self.assertTrue(dec.finish())  # leftover bytes must not be silently dropped


class ThinkSplitterTests(unittest.TestCase):
    def test_one_char_at_a_time_and_unclosed(self):
        split = we.ThinkSplitter()
        out = []
        for ch in "prefix<think>why</think>suffix":
            out.extend(split.feed(ch))
        out.extend(split.finish())
        self.assertEqual("".join(t for c, t in out if c == "reasoning"), "why")
        self.assertEqual("".join(t for c, t in out if c == "visible"), "prefixsuffix")

    def test_false_prefix_stays_visible(self):
        split = we.ThinkSplitter()
        out = split.feed("<th") + split.feed("is is not a tag")
        out += split.finish()
        self.assertEqual("".join(t for c, t in out if c == "visible"), "<this is not a tag")
        self.assertEqual("".join(t for c, t in out if c == "reasoning"), "")

    def test_unclosed_think_is_reasoning_only(self):
        split = we.ThinkSplitter()
        out = split.feed("<think>still working") + split.finish()
        self.assertEqual("".join(t for c, t in out if c == "reasoning"), "still working")
        self.assertEqual("".join(t for c, t in out if c == "visible"), "")
        self.assertTrue(split.unclosed_think)


class StreamAnalysisTests(unittest.TestCase):
    def make_raw(self, chunks, usage=None, finish="stop", done=True, headers=None, ticks=None):
        cid = we.new_completion_id()
        env = {"id": cid, "object": we.V3D_CHUNK_OBJECT,
               "created": 1_700_000_000, "model": "mock-model"}
        rows = []
        ns = 1_000_000
        for offset_ms, delta in chunks:
            ns = offset_ms * 1_000_000
            obj = {**env, "choices": [{"delta": delta, "finish_reason": None}]}
            if ticks and offset_ms in ticks:
                obj["token_ticks"] = ticks[offset_ms]
            rows.append((ns, obj))
        if finish is not None:
            ns += 1_000_000
            rows.append((ns, {**env, "choices": [{"delta": {}, "finish_reason": finish}]}))
        if usage:
            ns += 1_000_000
            rows.append((ns, {**env, "choices": [], "usage": usage}))
        if done:
            ns += 1_000_000
            rows.append((ns, "[DONE]"))
        return we.RawStream(offer_ns=0, start_ns=500_000, end_ns=ns, status=200,
                            headers=headers or {}, events=rows, error=None)

    def test_first_delta_reasoning_visible_tool_fragments(self):
        raw = self.make_raw([
            (10, {"role": "assistant", "content": ""}),
            (20, {"reasoning_content": "R"}),
            (30, {"content": "V"}),
            (40, {"tool_calls": [{"index": 0, "id": "c1", "type": "function",
                                  "function": {"name": "read_file", "arguments": ""}}]}),
            (55, {"tool_calls": [{"index": 0, "function": {"arguments": "{\"path\":"}}]}),
            (60, {"tool_calls": [{"index": 0, "function": {"arguments": "\"a.py\"}"}}]}),
        ], finish="tool_calls")
        p = we.analyze_raw(raw)
        self.assertEqual(p.reasoning_text, "R")
        self.assertEqual(p.visible_text, "V")
        self.assertEqual(p.tool_calls[0]["parsed_args"], {"path": "a.py"})
        t = we.timing_summary(p)
        self.assertAlmostEqual(t["first_delta_ms"], 20.0)
        self.assertAlmostEqual(t["first_reasoning_ms"], 20.0)
        self.assertAlmostEqual(t["first_visible_ms"], 30.0)
        self.assertAlmostEqual(t["first_tool_fragment_ms"], 40.0)
        self.assertIsNone(t["completed_tool_ms"])  # no validator result yet
        # Chunk gaps are measured; token ITL/silence are explicitly absent.
        self.assertIsNone(t["itl_ms"])
        self.assertIsNone(t["silence_ms"])
        self.assertFalse(t["rolling_10s"]["eligible_10s"])
        self.assertEqual(t["rolling_10s"]["reason"], "exact token ticks unavailable")
        self.assertEqual(t["chunk_gap_ms"]["n"], 4)

    def test_exact_ticks_scale_beat_chunk_coalescing_and_give_itl_rolling(self):
        # 50 tokens at 20 ms intervals -> 1000 ms span, 5 tokens per SSE chunk.
        chunks, ticks = [], {}
        # 50 tokens at 20 ms intervals starting at +10 ms; 5 tokens per SSE chunk.
        for c in range(10):
            off = 91 + c * 100  # 1 ms after the last tick in this coalesced chunk
            chunks.append((off, {"content": "x"}))
            for j in range(5):
                i = c * 5 + j
                tick_ns = (10 + i * 20) * 1_000_000
                ticks.setdefault(off, []).append({"tick_ns": tick_ns, "channel": "visible"})
        raw = self.make_raw(chunks, usage={"prompt_tokens": 10, "completion_tokens": 50,
                                           "completion_tokens_details": {"reasoning_tokens": 0}},
                            ticks=ticks)
        p = we.analyze_raw(raw)
        self.assertEqual(p.errors, [])
        t = we.timing_summary(p)
        self.assertEqual(t["exact_token_ticks"], 50)
        self.assertAlmostEqual(t["first_token_tick_ms"], 10.0)
        self.assertAlmostEqual(t["itl_ms"]["p50_ms"], 20.0)
        self.assertAlmostEqual(t["itl_ms"]["p99_ms"], 20.0)
        self.assertAlmostEqual(t["silence_ms"], 20.0 + 0.0, places=3)  # includes tail to finish/done
        self.assertEqual(t["chunk_gap_ms"]["n"], 9)
        self.assertAlmostEqual(t["chunk_gap_ms"]["p50_ms"], 100.0)
        self.assertFalse(t["rolling_10s"]["eligible_10s"])  # only 1 s span

    def test_zero_ticks_never_imputed(self):
        raw = self.make_raw([(1, {"content": "a"}), (2, {"content": "b"}), (3, {"content": "c"})],
                            usage={"prompt_tokens": 1, "completion_tokens": 3})
        p = we.analyze_raw(raw)
        t = we.timing_summary(p)
        self.assertIsNone(t["exact_token_ticks"])
        self.assertIsNone(t["itl_ms"])
        self.assertIsNone(t["silence_ms"])
        self.assertEqual(t["chunk_gap_ms"]["n"], 2)

    def test_inconsistent_explicit_ticks_fail_protocol(self):
        raw = self.make_raw([(1, {"content": "a"})],
                            usage={"prompt_tokens": 1, "completion_tokens": 5},
                            ticks={1: [{"tick_ns": 1_000_000, "channel": "visible"}]})
        p = we.analyze_raw(raw)
        self.assertTrue(any("token_ticks" in e for e in p.errors))

    def test_queue_engine_only_when_explicit(self):
        raw = self.make_raw([(1, {"content": "a"})])
        t = we.timing_summary(we.analyze_raw(raw))
        self.assertIsNone(t["queue_ms"])
        self.assertIsNone(t["engine_ms"])
        self.assertFalse(t["queue_engine_observable"])
        raw2 = self.make_raw([(1, {"content": "a"})])
        raw2.events[0][1]["halomesh_timings"] = {"queue_ms": 7.5, "engine_ms": 91.25}
        t2 = we.timing_summary(we.analyze_raw(raw2))
        self.assertEqual(t2["queue_ms"], 7.5)
        self.assertEqual(t2["engine_ms"], 91.25)
        self.assertTrue(t2["queue_engine_observable"])
        raw3 = self.make_raw([(1, {"content": "a"})], headers={"x-halomesh-queue-ms": "4", "x-halomesh-engine-ms": "80"})
        t3 = we.timing_summary(we.analyze_raw(raw3))
        self.assertEqual(t3["queue_ms"], 4.0)
        self.assertEqual(t3["engine_ms"], 80.0)

    def test_error_frame_and_missing_done_are_errors(self):
        raw = we.RawStream(offer_ns=0, start_ns=1, end_ns=2, status=200, headers={}, events=[
            (10, {"error": {"message": "boom", "type": "server_error", "code": 500}})], error=None)
        p = we.analyze_raw(raw)
        self.assertTrue(p.server_error)
        self.assertFalse(p.done_seen)
        raw_http = we.RawStream(offer_ns=0, start_ns=1, end_ns=2, status=401, headers={}, events=[],
                                error="HTTP 401: unauthorized")
        p2 = we.analyze_raw(raw_http)
        self.assertIn("HTTP 401", p2.errors[0])


class RollingWindowTests(unittest.TestCase):
    def test_exact_400_boundary_and_one_ns_stall(self):
        start = 1_000_000_000
        # 400 tokens spread over 9.999 s: some 10 s window? span 10 s needed.
        ticks = [start + i * 25_000_000 for i in range(401)]  # last at +10.000s
        end = ticks[-1]
        r = we.rolling_10s(ticks, start, end)
        self.assertTrue(r["eligible_10s"])
        self.assertEqual(r["worst_10s_tokens"], 400)  # closed-left/open-right drops the last
        self.assertTrue(r["passed_400"])
        # Stall 1 ns over boundary pushes one token out of the witness window.
        stalled = [start + i * 25_000_000 for i in range(400)] + [start + 10_000_000_001]
        r2 = we.rolling_10s(stalled, start, stalled[-1])
        self.assertEqual(r2["worst_10s_tokens"], 399)
        self.assertFalse(r2["passed_400"])
        # The second surge at the end does not rescue late windows: [10s, 20s) has only 100.
        ticks3 = [start + i * 25_000_000 for i in range(400)] + [start + 10_000_000_000 + k * 1_000_000 for k in range(100)]
        r3 = we.rolling_10s(ticks3, start, start + 20_000_000_000)
        self.assertEqual(r3["worst_10s_tokens"], 100)

    def test_bruteforce_oracle_random(self):
        import random
        for seed in range(40):
            rng = random.Random(seed)
            start = 0
            span = rng.choice([10_000_000_000, 12_000_000_000, 15_000_000_000])
            n = rng.randint(0, 80)
            ticks = sorted(rng.randrange(0, span + 1) for _ in range(n))
            r = we.rolling_10s(ticks, start, span)
            # independent brute: worst starts are 0 and each tick+1 (clamped to end-W)
            cands = {0, span - 10_000_000_000}
            for t in ticks:
                cands.add(min(span - 10_000_000_000, t + 1))
            counts = [sum(1 for x in ticks if s <= x < s + 10_000_000_000) for s in cands]
            self.assertEqual(r["worst_10s_tokens"], min(counts), seed)
            self.assertTrue(any(r["witness_offset_s"] == round(s / 1e9, 3) for s in cands), seed)

    def test_short_span_not_eligible(self):
        r = we.rolling_10s([0, 1_000_000_000], 0, 2_000_000_000)
        self.assertFalse(r["eligible_10s"])
        self.assertNotIn("worst_10s_tokens", r)


class WorkloadFixtureTests(unittest.TestCase):
    EXPECTED_IDS = [
        "unfamiliar_code", "new_implementation", "multi_hunk_edits",
        "repository_refactor", "math", "logical_deduction", "natural_prose",
        "long_reasoning", "structured_tool_invocation", "unfamiliar_debugging",
        "multi_turn_workflow", "repetitive_edits_isolated",
    ]

    def setUp(self):
        self.cases = {wid: we.build_case(wid, stream=0, variant=0) for wid in self.EXPECTED_IDS}

    def mock(self, case, sid="s1", **kw):
        return we.run_case(we.mock_case_transport(case, session_id=sid, **kw), case, session_id=sid)

    def test_twelve_unique_workloads_deterministic_and_varied(self):
        self.assertEqual(list(we.WORKLOAD_IDS), self.EXPECTED_IDS)
        self.assertEqual(len(set(we.WORKLOAD_IDS)), 12)
        for wid in self.EXPECTED_IDS:
            a = we.build_case(wid, stream=0, variant=0)
            b = we.build_case(wid, stream=0, variant=0)
            c = we.build_case(wid, stream=1, variant=0)
            self.assertEqual(a["fixture_digest"], b["fixture_digest"], wid)
            self.assertNotEqual(a["fixture_digest"], c["fixture_digest"], wid)
            self.assertEqual(a["id"], wid)
            self.assertTrue(a["turns"])

    def test_all_twelve_canonical_outputs_pass(self):
        for wid, case in self.cases.items():
            with self.subTest(wid=wid):
                res = self.mock(case)
                self.assertEqual(res["status"], "PASS", (wid, res))
                self.assertTrue(all(t["status"] == "PASS" for t in res["turns"]))

    def test_all_twelve_mutated_answers_fail(self):
        for wid, case in self.cases.items():
            with self.subTest(wid=wid):
                t0 = case["turns"][0]
                if t0["canonical"]["tool_calls"]:
                    override = {"raw_tool_args": '{"wrong":true}'}
                else:
                    override = {"visible": "```json\n{\"wrong\": true}\n```"}
                tr = we.mock_case_transport(case, session_id="bad")
                # Build mutation at turn 0 by replacing scripted raw stream with script override.
                tr = we.mock_case_transport(case, session_id="bad", turn_overrides={0: override})
                res = we.run_case(tr, case, session_id="bad")
                self.assertNotEqual(res["status"], "PASS", (wid, res))

    def test_safe_py_rejects_imports_and_bad_code(self):
        ok_code = "def f(xs, lo, hi):\n    out = []\n    cur = lo\n    for x in xs:\n        if x > cur:\n            cur = x\n        if cur > hi:\n            cur = hi\n        out.append(cur)\n    return out\n"
        self.assertEqual(we.safe_py_call(ok_code, "f", [([1, 4, 2, 9], 0, 5)]), [[1, 4, 4, 5]])
        with self.assertRaises(we.CodeRejected):
            we.safe_py_call("import os\ndef f(x):\n    return x\n", "f", [(1,)])
        with self.assertRaises(we.CodeRejected):
            we.safe_py_call("def f(x):\n    while True:\n        x += 1\n", "f", [(1,)])

    def test_schema_validator_strict(self):
        schema = {"type": "object", "required": ["a", "b"], "additionalProperties": False,
                  "properties": {"a": {"type": "integer", "minimum": 0},
                                 "b": {"type": "string", "enum": ["x", "y"]}}}
        self.assertEqual(we.validate_schema(schema, {"a": 1, "b": "x"})[0], True)
        self.assertFalse(we.validate_schema(schema, {"a": True, "b": "x"})[0])
        self.assertFalse(we.validate_schema(schema, {"a": 1, "b": "z"})[0])
        self.assertFalse(we.validate_schema(schema, {"a": 1, "b": "x", "c": 2})[0])
        self.assertFalse(we.validate_schema(schema, {"a": -1, "b": "x"})[0])

    def test_new_implementation_hidden_tests_and_wrong_code(self):
        case = self.cases["new_implementation"]
        t = case["turns"][0]
        good = we.extract_json(t["canonical"]["visible"])
        # Wrong but valid code with plausible printed results must fail hidden tests.
        wrong = dict(good)
        wrong["code"] = good["code"].replace("if x > cur:", "if x < cur:")
        override = {"visible": "```json\n" + json.dumps(wrong) + "\n```"}
        res = we.run_case(we.mock_case_transport(case, session_id="bad", turn_overrides={0: override}),
                          case, session_id="bad")
        self.assertNotEqual(res["status"], "PASS")
        # Equivalent implementation with different syntax passes.
        equiv = dict(good)
        equiv["code"] = ("def clamped_running_max(xs, low, high):\n"
                         "    out = []\n    m = low\n    for x in xs:\n"
                         "        m = max(m, x)\n        m = min(m, high)\n        out.append(m)\n    return out\n")
        res2 = we.run_case(we.mock_case_transport(case, session_id="eq", turn_overrides={0: {"visible": "```json\n" + json.dumps(equiv) + "\n```"}}),
                           case, session_id="eq")
        self.assertEqual(res2["status"], "PASS")

    def test_multi_hunk_partial_edit_fails(self):
        case = self.cases["multi_hunk_edits"]
        t0 = case["turns"][0]
        code = we.extract_code(t0["canonical"]["visible"])
        partial = code.replace("\n", "\n", 1)
        # Break one line back to original old text.
        old = t0["expected"]["hunks"][0]
        broken = code.replace(old["new"], old["old"], 1)
        res = we.run_case(we.mock_case_transport(case, session_id="p", turn_overrides={0: {"visible": "```python\n" + broken + "\n```"}}),
                          case, session_id="p")
        self.assertNotEqual(res["status"], "PASS")

    def test_repository_refactor_ast_equivalence_and_missing_site(self):
        case = self.cases["repository_refactor"]
        t0 = case["turns"][0]
        good = we.extract_json(t0["canonical"]["visible"])
        # Formatting/comment changes remain equivalent (AST compare).
        spaced = {k: ast.unparse(ast.parse(v)) + "\n# same AST, different formatting\n"
                  for k, v in good["files"].items()}
        res = we.run_case(we.mock_case_transport(case, session_id="sp", turn_overrides={0: {"visible": json.dumps({"files": spaced})}}),
                          case, session_id="sp")
        self.assertEqual(res["status"], "PASS")
        # Miss one call site in one file: must fail AST check.
        bad = dict(good["files"])
        old_name = t0["expected"]["old_name"]
        new_name = t0["expected"]["new_name"]
        target_path = t0["expected"]["paths"][-1]
        bad[target_path] = bad[target_path].replace(new_name, old_name, 1)
        res2 = we.run_case(we.mock_case_transport(case, session_id="bad", turn_overrides={0: {"visible": json.dumps({"files": bad})}}),
                           case, session_id="bad")
        self.assertNotEqual(res2["status"], "PASS")

    def test_prose_fact_and_summary_validation(self):
        case = self.cases["natural_prose"]
        t0 = case["turns"][0]
        good = t0["canonical"]["visible"]
        self.assertEqual(we.run_case(we.mock_case_transport(case, session_id="ok"), case, session_id="ok")["status"], "PASS")
        no_summary = "\n".join(good.splitlines()[:-1])
        self.assertNotEqual(we.run_case(we.mock_case_transport(case, session_id="ns", turn_overrides={0: {"visible": no_summary}}), case, session_id="ns")["status"], "PASS")
        fact = t0["expected"]["required_facts"][0]
        missing = re.sub(re.escape(fact), "zero", good) if (re := __import__("re")) else good
        self.assertNotEqual(we.run_case(we.mock_case_transport(case, session_id="mf", turn_overrides={0: {"visible": missing}}), case, session_id="mf")["status"], "PASS")

    def test_tool_schema_and_multi_call_fail(self):
        case = self.cases["structured_tool_invocation"]
        t0 = case["turns"][0]
        exp = t0["expected"]
        good_args = exp["args"]
        # Wrong type/enum fails.
        bad_args = dict(good_args)
        for k, v in good_args.items():
            if isinstance(v, bool):
                bad_args[k] = "true"
            elif isinstance(v, int):
                bad_args[k] = -999
            elif isinstance(v, str):
                bad_args[k] = "definitely-not-allowed"
            elif isinstance(v, list):
                bad_args[k] = "not-a-list"
            break
        over = {"tool_calls": [{"id": "c", "name": exp["name"], "arguments": json.dumps(bad_args)}]}
        self.assertNotEqual(we.run_case(we.mock_case_transport(case, session_id="b", turn_overrides={0: over}), case, session_id="b")["status"], "PASS")
        # Malformed JSON arguments fail.
        over2 = {"tool_calls": [{"id": "c", "name": exp["name"], "arguments": '{"broken":'}]}
        self.assertNotEqual(we.run_case(we.mock_case_transport(case, session_id="m", turn_overrides={0: over2}), case, session_id="m")["status"], "PASS")
        # Extra second call fails.
        over3 = {"tool_calls": [
            {"id": "c1", "name": exp["name"], "arguments": json.dumps(good_args)},
            {"id": "c2", "name": exp["name"], "arguments": json.dumps(good_args)},
        ]}
        self.assertNotEqual(we.run_case(we.mock_case_transport(case, session_id="x", turn_overrides={0: over3}), case, session_id="x")["status"], "PASS")

    def test_debugging_wrong_line_and_semantic_fix(self):
        case = self.cases["unfamiliar_debugging"]
        t0 = case["turns"][0]
        good = we.extract_json(t0["canonical"]["visible"])
        wrong = dict(good); wrong["bug_line"] = good["bug_line"] + 1
        self.assertNotEqual(we.run_case(we.mock_case_transport(case, session_id="wl", turn_overrides={0: {"visible": json.dumps(wrong)}}), case, session_id="wl")["status"], "PASS")
        wrong2 = dict(good); wrong2["fixed_line"] = good["fixed_line"] + " and still wrong"
        self.assertNotEqual(we.run_case(we.mock_case_transport(case, session_id="wf", turn_overrides={0: {"visible": json.dumps(wrong2)}}), case, session_id="wf")["status"], "PASS")

    def test_multi_turn_workflow_followup_and_sequence(self):
        case = self.cases["multi_turn_workflow"]
        res = self.mock(case)
        self.assertEqual([t["status"] for t in res["turns"]], ["PASS"] * 4)
        # First tool turn has completed_tool_ms; followups measured from prior tool result ready.
        t0 = res["turns"][0]["timing"]
        self.assertIsNotNone(t0["completed_tool_ms"])
        self.assertIsNone(res["turns"][0]["followup_delay_ms"])
        for i in (1, 2, 3):
            self.assertIsNotNone(res["turns"][i]["followup_delay_ms"])
        # Wrong edit args breaks the workflow and stops later turns.
        bad = {"tool_calls": [{"id": "e", "name": "edit_file", "arguments": json.dumps({"path": "wrong.py", "old": "x", "new": "y"})}]}
        res2 = we.run_case(we.mock_case_transport(case, session_id="b", turn_overrides={1: bad}), case, session_id="b")
        self.assertNotEqual(res2["status"], "PASS")
        self.assertLess(len(res2["turns"]), 4)

    def test_repetitive_edits_isolated_and_exact(self):
        case = self.cases["repetitive_edits_isolated"]
        self.assertTrue(case["isolated"])
        t0 = case["turns"][0]
        code = we.extract_code(t0["canonical"]["visible"])
        self.assertEqual(code.count("fn "), 16)
        broken = code.replace(t0["expected"]["new"], t0["expected"]["old"], 1)
        self.assertNotEqual(we.run_case(we.mock_case_transport(case, session_id="rb", turn_overrides={0: {"visible": "```rust\n" + broken + "\n```"}}), case, session_id="rb")["status"], "PASS")


class OutcomeStatusTests(unittest.TestCase):
    def test_incomplete_reasoning_budget_explicit(self):
        case = we.build_case("long_reasoning", stream=0)
        tr = we.mock_case_transport(case, session_id="len", turn_overrides={0: {"finish_reason": "length", "drop_visible": True}})
        res = we.run_case(tr, case, session_id="len")
        self.assertEqual(res["status"], "INCOMPLETE_REASONING_BUDGET")
        self.assertEqual(res["turns"][0]["status"], "INCOMPLETE_REASONING_BUDGET")

    def test_length_with_visible_is_incomplete_length_not_reasoning(self):
        case = we.build_case("natural_prose", stream=0)
        tr = we.mock_case_transport(case, session_id="len2", turn_overrides={0: {"finish_reason": "length"}})
        res = we.run_case(tr, case, session_id="len2")
        self.assertEqual(res["status"], "INCOMPLETE_LENGTH")

    def test_missing_done_is_truncated(self):
        case = we.build_case("math", stream=0)
        tr = we.mock_case_transport(case, session_id="tr", turn_overrides={0: {"omit_done": True}})
        res = we.run_case(tr, case, session_id="tr")
        self.assertEqual(res["status"], "TRUNCATED")

    def test_partial_tool_is_invalid_tool_call(self):
        case = we.build_case("structured_tool_invocation", stream=0)
        tr = we.mock_case_transport(case, session_id="pt", turn_overrides={0: {"raw_tool_args": '{"half":'}})
        res = we.run_case(tr, case, session_id="pt")
        self.assertEqual(res["status"], "INVALID_TOOL_CALL")

    def test_empty_output_fails(self):
        case = we.build_case("math", stream=0)
        tr = we.mock_case_transport(case, session_id="em", turn_overrides={0: {"visible": "", "reasoning": ""}})
        res = we.run_case(tr, case, session_id="em")
        self.assertEqual(res["status"], "EMPTY")


class LongHistoryTests(unittest.TestCase):
    def test_exact_409600_eight_independent_histories_with_framing(self):
        r = we.verify_long_histories(streams=8, target=409_600)
        self.assertEqual(len(r["sessions"]), 8)
        self.assertEqual(r["pairwise_content_lcp"], {"pairs": 28, "min": 0, "max": 0})
        for i, s in enumerate(r["sessions"]):
            self.assertEqual(s["stream"], i)
            self.assertEqual(s["positions"], 409_600)
            self.assertEqual(s["content_tokens"] + s["framing_tokens"] + s["tool_tokens"], 409_600)
            self.assertEqual(s["content_tokens"], s["history_tokens"] + s["task_tokens"])
            self.assertGreater(s["framing_tokens"], 0)
            self.assertEqual(s["fits"], True)
            self.assertGreaterEqual(s["remaining"], 0)
        self.assertEqual(len({s["sha256"] for s in r["sessions"]}), 8)
        # Receipts must not contain raw prompt/token dumps.
        blob = json.dumps(r)
        self.assertNotIn("r00-00000", blob)
        self.assertNotIn("content\":", blob.replace('"content_tokens"', ''))
        self.assertLess(len(blob), 12_000)

    def test_framing_accounts_for_tools_and_thinking(self):
        case_plain = we.build_case("math", stream=0, long_target=1_500)
        case_tools = we.build_case("structured_tool_invocation", stream=0, long_target=1_500)
        case_think = we.build_case("logical_deduction", stream=0, long_target=1_500)
        for c in (case_plain, case_tools, case_think):
            self.assertEqual(c["long"]["positions"], 1_500)
            self.assertEqual(c["prompt_tokens"], 1_500)
        self.assertGreater(case_tools["long"]["tool_tokens"], 0)
        self.assertGreater(case_tools["long"]["framing_tokens"], case_plain["long"]["framing_tokens"])
        self.assertGreater(case_think["long"]["framing_tokens"], case_plain["long"]["framing_tokens"])
        # Mock responses that echo usage.prompt_tokens pass the exact qualification.
        res = we.run_case(we.mock_case_transport(case_tools, session_id="t1"), case_tools, session_id="t1")
        self.assertEqual(res["status"], "PASS", res)
        self.assertEqual(res["turns"][0]["usage"]["prompt_tokens"], 1_500)

    def test_text_length_does_not_prove_positions_and_mismatch_fails(self):
        tok = we.SyntheticTokenizer()
        target = 409_600
        text = "a" * target
        layout = we.count_native_positions(tok, [{"role": "user", "content": text}])
        self.assertNotEqual(layout["total"], target)
        case = we.build_case("math", stream=0, long_target=1_000)
        # Server returns wrong prompt_tokens count -> qualification failure.
        tr = we.mock_case_transport(case, session_id="pm")
        raw = tr.raws["pm"][0]
        usage_ev = next(obj for ns, obj in raw.events if isinstance(obj, dict) and obj.get("usage"))
        usage_ev["usage"]["prompt_tokens"] = 999
        res = we.run_case(tr, case, session_id="pm")
        self.assertEqual(res["status"], "PROMPT_TOKEN_MISMATCH")
        self.assertFalse(res["prompt_tokens_match"])
        # Tamper fixture after build: run_case re-verifies synthetic framing before accepting.
        case["turns"][0]["messages"][0]["content"] += "x"
        res2 = we.run_case(we.mock_case_transport(case, session_id="tm"), case, session_id="tm")
        self.assertNotEqual(res2["status"], "PASS")

    def test_builder_rejects_impossible_targets(self):
        with self.assertRaises(ValueError):
            we.build_long_history(0, target=8)
        with self.assertRaises(ValueError):
            we.build_long_history(-1, target=1000)


class ConcurrencySuiteTests(unittest.TestCase):
    def test_plan_rosters_and_isolated_exclusion(self):
        plan = we.build_plan()
        self.assertEqual(len(plan["solo"]), 12)
        self.assertEqual(set(plan["scale"]), {"1", "2", "4", "8"})
        for s_key, entries in plan["scale"].items():
            s = int(s_key)
            self.assertEqual(len(entries), s)
            wids = [e["workload"] for e in entries]
            self.assertEqual(len(set(wids)), s)
            self.assertNotIn("repetitive_edits_isolated", wids)
            self.assertEqual(len({e["session_id"] for e in entries}), s)
            self.assertEqual(len({e["stream"] for e in entries}), s)
        self.assertEqual(plan["scale"]["8"][-1]["workload"], "multi_turn_workflow")

    def test_mock_plan_solo_and_scaling_summary_and_report(self):
        plan = we.build_plan()
        transport = we.build_mock_transport(plan)
        run = we.run_plan(transport, plan, model="mock-test")
        self.assertEqual(len(run["solo"]), 12)
        self.assertTrue(all(r["status"] == "PASS" for r in run["solo"].values()))
        for s_key in ("1", "2", "4", "8"):
            summary = run["scale"][s_key]["summary"]
            s = int(s_key)
            self.assertTrue(summary["all_pass"], s_key)
            self.assertEqual(summary["concurrency"], s)
            self.assertEqual(len(summary["streams"]), s)
            self.assertEqual(len({row["session_id"] for row in summary["streams"]}), s)
            self.assertIsNotNone(summary["slowest_session_id"])
            self.assertIn(summary["slowest_session_id"], [row["session_id"] for row in summary["streams"]])
            self.assertIsNotNone(summary["slowest_active_tok_s"])
            self.assertIsNotNone(summary["worst_itl_p99_ms"])
            self.assertIsNotNone(summary["worst_silence_ms"])
            common = summary["common_overlap"]
            self.assertTrue(common["observable"])
            self.assertGreater(common["duration_s"], 0)
            self.assertEqual(set(common["tokens_per_stream"]), {row["session_id"] for row in summary["streams"]})
            self.assertIsNotNone(common["aggregate_tok_s"])
            self.assertEqual(summary["queue_engine_observable_sessions"], 0)
            for row in summary["streams"]:
                self.assertTrue(all(q is None for q in row["queue_ms"]))
                self.assertFalse(row["queue_engine_observable"])
                self.assertIsNotNone(row["chunk_gap_ms"])
        # S=8 includes the multi-turn workflow, so followup delays are measured.
        s8 = run["scale"]["8"]["summary"]
        mt = [row for row in s8["streams"] if row["id"] == "multi_turn_workflow"][0]
        self.assertEqual(len(mt["followup_delays_ms"]), 3)
        self.assertGreater(s8["followup_max_ms"], 0)
        report = we.build_report(plan, run, model="mock-test", mock=True)
        self.assertTrue(report["all_pass"])
        self.assertTrue(report["mock"])
        self.assertEqual(len(report["solo"]), 12)
        self.assertEqual(set(report["scaling"]), {"1", "2", "4", "8"})
        self.assertTrue(report["limitations"])
        blob = json.dumps(report)
        for forbidden in ("messages", "token_ids", "Compute exactly", "Write a clear prose",
                          "r00-00000", '"text"'):
            self.assertNotIn(forbidden, blob)

    def test_no_ticks_keeps_token_metrics_unobservable(self):
        plan = we.build_plan(workloads=("math", "natural_prose"), ss=(2,))
        plan["solo"] = []
        transport = we.build_mock_transport(plan, no_ticks=True)
        run = we.run_plan(transport, plan, model="mock")
        summary = run["scale"]["2"]["summary"]
        self.assertTrue(summary["all_pass"])
        self.assertIsNone(summary["slowest_stream"])
        self.assertIsNone(summary["worst_itl_p99_ms"])
        self.assertFalse(summary["common_overlap"]["observable"])
        self.assertEqual(summary["common_overlap"]["reason"], "exact token ticks unavailable for all sessions")
        for row in summary["streams"]:
            self.assertFalse(row["rolling_10s"]["eligible_10s"])
            self.assertEqual(row["rolling_10s"]["reason"], "exact token ticks unavailable")
            self.assertIsNotNone(row["chunk_gap_ms"])
        self.assertIsNotNone(summary["aggregate_tok_s_coarse"])
        self.assertIsNotNone(summary["worst_chunk_gap_ms"])

    def make_tick_raw(self, case, offer_ns, tick_times, finish_ns, done_ns,
                      model="mock-model"):
        turn = case["turns"][0]
        canon = turn["canonical"]
        usage_ns = finish_ns + 100_000_000
        cid = we.new_completion_id()
        env = {"id": cid, "object": we.V3D_CHUNK_OBJECT,
               "created": 1_700_000_000, "model": model}
        events = [(tick_times[-1], {**env, "choices": [{"index": 0, "delta": {"content": canon["visible"]},
                                                        "finish_reason": None}]}),
                  (finish_ns, {**env, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
                  (usage_ns, {**env, "choices": [], "usage": {
                      "prompt_tokens": 10, "completion_tokens": len(tick_times),
                      "prompt_tokens_details": {"cached_tokens": 0},
                      "completion_tokens_details": {"reasoning_tokens": 0}}})]
        # attach explicit token_ticks on the single content chunk (absolute same clock)
        events[0][1]["token_ticks"] = [{"tick_ns": t, "channel": "visible"} for t in tick_times]
        events.append((done_ns, we.DONE))
        return we.RawStream(offer_ns=offer_ns, start_ns=offer_ns, end_ns=done_ns, status=200,
                            headers={}, events=events, error=None)

    def test_401_tokens_exceed_the_original_math_budget(self):
        case = we.build_case("math", stream=0)
        self.assertEqual(case["turns"][0]["max_tokens"], 360)
        ticks = [1_000_000_000 + i * 25_000_000 for i in range(401)]
        raw = self.make_tick_raw(case, 0, ticks, 12_000_000_000, 12_100_000_000)
        result = we.run_case(we.ScriptedTransport({"A": [raw]}), case, session_id="A")
        self.assertEqual(result["status"], "INCOMPLETE_LENGTH")
        self.assertFalse(we.summarize_concurrency([result], 1)["all_passed_400_in_10s"])

    def test_future_token_timestamp_cannot_qualify(self):
        case = we.build_case("math", stream=0)
        raw = self.make_tick_raw(case, 0, [11_000_000], 50_000_000, 160_000_000)
        raw.events[0] = (10_000_000, raw.events[0][1])
        parsed = we.analyze_raw(raw)
        self.assertIn("token_tick after delivery", parsed.errors)
        self.assertFalse(we.timing_summary(parsed)["exact_token_timing"])

    def test_exact_common_overlap_slowest_and_window(self):
        case_a = we.build_case("new_implementation", stream=0)
        case_b = we.build_case("new_implementation", stream=1)
        ticks_a = [1_000_000_000 + i * 25_000_000 for i in range(401)]   # 1..11 s at 40 tok/s
        ticks_b = [2_000_000_000 + i * 30_000_000 for i in range(401)]   # 2..14 s at 33.3 tok/s
        raw_a = self.make_tick_raw(case_a, 0, ticks_a, 12_000_000_000, 12_100_000_000, model="m")
        raw_b = self.make_tick_raw(case_b, 0, ticks_b, 14_500_000_000, 15_000_000_000, model="m")
        transport = we.ScriptedTransport({"A": [raw_a], "B": [raw_b]})
        entries = [{"case": case_a, "session_id": "A", "workload": "new_implementation", "stream": 0},
                   {"case": case_b, "session_id": "B", "workload": "new_implementation", "stream": 1}]
        results = we.run_concurrent(transport, entries, model="m")
        self.assertTrue(all(r["status"] == "PASS" for r in results))
        summary = we.summarize_concurrency(results, 2)
        self.assertEqual(summary["slowest_session_id"], "B")
        common = summary["common_overlap"]
        self.assertTrue(common["observable"])
        # Intersection is [2.0 s, min(end A=12.1 s, end B=15 s)=12.1 s]? end is done_ns.
        self.assertEqual(common["duration_s"], 10.1)
        self.assertTrue(common["per_stream_rolling_10s"]["A"]["eligible_10s"])
        # end B=15s, end A=12.1s -> overlap [2s,12.1s)
        exp_a = [t for t in ticks_a if 2_000_000_000 <= t < 12_100_000_000]
        exp_b = [t for t in ticks_b if 2_000_000_000 <= t < 12_100_000_000]
        self.assertEqual(common["tokens_per_stream"]["A"], len(exp_a))
        self.assertEqual(common["tokens_per_stream"]["B"], len(exp_b))
        self.assertAlmostEqual(common["aggregate_tok_s"], (len(exp_a) + len(exp_b)) / 10.1, places=2)
        # Worst 10s on A: brute over candidates 2.0 s, tick+1.
        cand = [2_000_000_000, 12_100_000_000 - 10_000_000_000] + [
            min(12_100_000_000 - 10_000_000_000, t + 1) for t in exp_a]
        worst_a = min(sum(1 for t in exp_a if s <= t < s + 10_000_000_000) for s in cand)
        self.assertEqual(common["per_stream_rolling_10s"]["A"]["worst_10s_tokens"], worst_a)
        self.assertEqual(common["all_passed_400_in_10s"], False)  # B has ~337/10s

    def test_failed_stream_marks_suite_failed(self):
        case = we.build_case("math", stream=0)
        tr = we.mock_case_transport(case, session_id="A", turn_overrides={0: {"visible": "wrong"}})
        res = we.run_case(tr, case, session_id="A")
        summary = we.summarize_concurrency([res], 1)
        self.assertFalse(summary["all_pass"])
        self.assertEqual(summary["failures"][0]["status"], "WRONG_ANSWER")

    def test_followup_excludes_configured_external_command_delay(self):
        base = we.build_case("multi_turn_workflow", stream=0)
        res_base = we.run_case(we.mock_case_transport(base, session_id="b"), base, session_id="b")
        delayed = we.build_case("multi_turn_workflow", stream=0)
        delayed["turns"][2]["external_after_ms"] = 100.0   # terminal command duration after turn 2
        res_del = we.run_case(we.mock_case_transport(delayed, session_id="d"), delayed, session_id="d")
        self.assertEqual(res_del["status"], "PASS")
        # Turn 3 followup delay stays ~same; configured external is surfaced separately.
        self.assertAlmostEqual(res_base["followup_delays_ms"][2], res_del["followup_delays_ms"][2], places=3)
        self.assertEqual(res_del["turns"][3]["timing"]["prior_external_configured_ms"], 100.0)

    def test_multi_turn_request_conventions(self):
        case = we.build_case("multi_turn_workflow", stream=0)
        tr = we.mock_case_transport(case, session_id="conv")
        res = we.run_case(tr, case, session_id="conv", model="m1")
        self.assertEqual(res["status"], "PASS")
        self.assertEqual(len(tr.requests), 4)
        self.assertTrue(all(sid == "conv" for sid, _ in tr.requests))
        p0 = tr.requests[0][1]
        self.assertEqual(p0["model"], "m1")
        self.assertTrue(p0["stream"])
        self.assertEqual(p0["stream_options"], {"include_usage": True})
        self.assertEqual(p0["temperature"], 0.0)
        self.assertNotIn("api_key", json.dumps(p0).lower())
        self.assertEqual(p0["messages"][0]["role"], "user")
        self.assertEqual({t["function"]["name"] for t in p0["tools"]}, {"read_file", "edit_file", "terminal"})
        p1 = tr.requests[1][1]
        self.assertEqual([m["role"] for m in p1["messages"]], ["user", "assistant", "tool", "user"])
        self.assertEqual(p1["messages"][1]["tool_calls"][0]["function"]["name"], "read_file")
        self.assertEqual(p1["messages"][2]["tool_call_id"], "call_read")
        p2 = tr.requests[2][1]
        self.assertEqual(p2["messages"][5]["role"], "tool")  # after prior assistant/tool/user
        self.assertIn("finish_reason", we.compact_result(res)["turns"][0])


class LoopbackHttpAndCliTests(unittest.TestCase):
    def test_fragmented_loopback_sse_tool_call_and_headers(self):
        import http.server
        import tempfile
        import threading
        case = we.build_case("structured_tool_invocation", stream=0)
        raw = we.mock_raws_for_case(case, session_id="loop", no_ticks=True,
                                    model="loop-model")[0]
        wire = b"".join(
            b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\n\n"
            if obj != we.DONE else b"data: [DONE]\n\n"
            for _, obj in raw.events)
        captured = {}

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *a):
                pass
            def do_POST(self):
                n = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(n)
                captured.update(path=self.path, body=json.loads(body),
                                auth=self.headers.get("Authorization"),
                                session=self.headers.get("x-halomesh-session-id"),
                                accept=self.headers.get("Accept"))
                if self.headers.get("x-test-fail") == "1":
                    payload = b'{"error":"denied"}'
                    self.send_response(401)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(payload)))
                    self.end_headers()
                    self.wfile.write(payload)
                    return
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream; charset=utf-8")
                self.send_header("x-halomesh-queue-ms", "3")
                self.send_header("x-halomesh-engine-ms", "40")
                self.send_header("Connection", "close")
                self.end_headers()
                for i in range(0, len(wire), 5):  # split JSON/tags/frames across reads
                    self.wfile.write(wire[i:i + 5]); self.wfile.flush()

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            base = f"http://127.0.0.1:{server.server_address[1]}"
            tr = we.HttpTransport(base, "sk-test-not-real", timeout=5)
            res = we.run_case(tr, case, session_id="loop", model="loop-model")
            self.assertEqual(res["status"], "PASS", res)
            self.assertEqual(captured["path"], "/v1/chat/completions")
            self.assertEqual(captured["auth"], "Bearer sk-test-not-real")
            self.assertRegex(captured["session"], r"^[0-9a-f]{32}$")
            self.assertEqual(captured["session"], res["wire_session_id"])
            self.assertEqual(captured["accept"], "text/event-stream")
            self.assertTrue(captured["body"]["stream"])
            self.assertEqual(captured["body"]["stream_options"], {"include_usage": True})
            self.assertEqual(captured["body"]["model"], "loop-model")
            self.assertEqual(captured["body"]["messages"][0]["role"], "user")
            t = res["turns"][0]
            self.assertEqual(t["queue_ms"], 3.0)
            self.assertEqual(t["engine_ms"], 40.0)
            self.assertTrue(t["queue_engine_observable"])
            self.assertFalse(t["exact_token_timing"])
            self.assertIsNone(t["itl_ms"])
            self.assertIsNotNone(t["completed_tool_ms"])
            self.assertGreaterEqual(t["tool_fragments"], 2)
            self.assertNotIn("sk-test-not-real", json.dumps(res))
            # HTTP error fails closed, never PASS.
            class FailHandler(Handler):
                def do_POST(self):
                    self.rfile.read(int(self.headers.get("Content-Length", "0")))
                    payload = b'{"error":"unauthorized"}'
                    self.send_response(401); self.send_header("Content-Length", str(len(payload)))
                    self.end_headers(); self.wfile.write(payload)
            fs = http.server.ThreadingHTTPServer(("127.0.0.1", 0), FailHandler)
            ft = threading.Thread(target=fs.serve_forever, daemon=True); ft.start()
            try:
                bad = we.HttpTransport(f"http://127.0.0.1:{fs.server_address[1]}", "k", timeout=5)
                res2 = we.run_case(bad, case, session_id="x")
                self.assertEqual(res2["status"], "HTTP_ERROR")
            finally:
                fs.shutdown(); fs.server_close(); ft.join(timeout=5)
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)

    def test_cli_mock_report_and_verify_long_history(self):
        import tempfile
        with tempfile.TemporaryDirectory() as td:
            out = f"{td}/report.json"
            rc = we.main(["--mock", "--suite", "all", "--workloads", "math,natural_prose",
                          "--sessions", "1,2", "--out-json", out])
            self.assertEqual(rc, 0)
            report = json.loads(Path(out).read_text())
            self.assertTrue(report["all_pass"])
            self.assertTrue(report["mock"])
            self.assertEqual(set(report["solo"]), {"math", "natural_prose"})
            self.assertEqual(set(report["scaling"]), {"1", "2"})
            blob = Path(out).read_text()
            self.assertNotIn("Compute exactly", blob)
            self.assertNotIn("messages", blob)
            out2 = f"{td}/long.json"
            rc2 = we.main(["--verify-long-history", "1200", "--long-streams", "2", "--out-json", out2])
            self.assertEqual(rc2, 0)
            lr = json.loads(Path(out2).read_text())
            self.assertEqual(lr["pairwise_content_lcp"]["max"], 0)
            self.assertTrue(all(s["positions"] == 1200 for s in lr["sessions"]))


class LongScaleQualificationTests(unittest.TestCase):
    def test_s8_long_plan_verifies_counts_before_mock_qualification(self):
        plan = we.build_plan(ss=(8,), solo=False, long_target=409_600)
        entries = plan["scale"]["8"]
        self.assertEqual(len(entries), 8)
        self.assertEqual({e["stream"] for e in entries}, set(range(8)))
        receipts = [e["case"]["long"] for e in entries]
        self.assertTrue(all(r["positions"] == 409_600 for r in receipts))
        self.assertEqual(len({r["sha256"] for r in receipts}), 8)
        self.assertTrue(any(r["tool_tokens"] > 0 for r in receipts))
        self.assertTrue(any("thinking" in r and r["thinking"] for r in receipts))
        tr = we.build_mock_transport(plan)
        run = we.run_plan(tr, plan, model="mock-long")
        summary = run["scale"]["8"]["summary"]
        self.assertTrue(summary["all_pass"], summary["failures"])
        self.assertEqual(summary["concurrency"], 8)
        for row in summary["streams"]:
            self.assertTrue(row["prompt_tokens_match"], row)
            self.assertEqual(row["prompt_tokens"], 409_600)
        report = we.build_report(plan, run, model="mock-long", mock=True)
        self.assertEqual(len(report["long_receipts"]), 8)
        self.assertTrue(all(r["positions"] == 409_600 for r in report["long_receipts"]))
        blob = json.dumps(report)
        self.assertNotIn("r00-00000", blob)
        # total prompt dump would blow up report size; receipts-only must stay compact
        self.assertLess(len(blob), 300_000)

    def test_tool_finish_stop_is_invalid_tool_call(self):
        case = we.build_case("structured_tool_invocation", stream=0)
        tr = we.mock_case_transport(case, session_id="fs", turn_overrides={0: {"finish_reason": "stop"}})
        res = we.run_case(tr, case, session_id="fs")
        self.assertEqual(res["status"], "INVALID_TOOL_CALL")


class ReviewRegressionTests(unittest.TestCase):
    def run_with_override(self, case, override, sid="r"):
        tr = we.mock_case_transport(
            case, session_id=sid, turn_overrides={len(case["turns"]) - 1: override})
        return we.run_case(tr, case, session_id=sid)

    def long_tick_case(self, stream):
        return we.build_case("long_reasoning", stream=stream)

    def make_tick_raw(self, case, offer_ns, tick_times, finish_ns, done_ns, *,
                      visible=None, finish="stop", include_done=True,
                      completion_tokens=None):
        canon = case["turns"][0]["canonical"]
        content = canon["visible"] if visible is None else visible
        usage_ns = finish_ns + 100_000_000
        cid = we.new_completion_id()
        env = {"id": cid, "object": we.V3D_CHUNK_OBJECT,
               "created": 1_700_000_000, "model": "mock-model"}
        events = [
            (tick_times[-1] if tick_times else offer_ns + 10_000_000, {**env, "choices": [{"index": 0,
                "delta": {"content": content}, "finish_reason": None}]}),
            (finish_ns, {**env, "choices": [{"index": 0, "delta": {},
                                      "finish_reason": finish}]}),
            (usage_ns, {**env, "choices": [], "usage": {
                "prompt_tokens": 10,
                "completion_tokens": (len(tick_times) if completion_tokens is None
                                      else completion_tokens),
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0}}}),
        ]
        if tick_times:
            events[0][1]["token_ticks"] = [
                {"tick_ns": t, "channel": "visible"} for t in tick_times]
        end_ns = done_ns if include_done else usage_ns
        if include_done:
            events.append((done_ns, we.DONE))
        return we.RawStream(offer_ns=offer_ns, start_ns=offer_ns, end_ns=end_ns,
                            status=200, headers={}, events=events, error=None)

    def test_unexpected_tool_fragment_rejected_on_all_workloads(self):
        for wid in we.WORKLOAD_IDS:
            with self.subTest(wid=wid):
                case = we.build_case(wid, stream=0)
                res = self.run_with_override(case, {"raw_tool_args": '{"x":'}, sid=f"u-{wid}")
                self.assertNotEqual(res["status"], "PASS")
                last = res["turns"][-1]
                self.assertEqual(last["status"], "INVALID_TOOL_CALL")
                self.assertEqual(last["tool_calls_validated"], 0)
                self.assertEqual(last["validated_calls"], [])

    def test_post_finish_delta_rejected_and_credit_withheld(self):
        cid = we.new_completion_id()
        env = {"id": cid, "object": we.V3D_CHUNK_OBJECT,
               "created": 1_700_000_000, "model": "mock-model"}
        raw = we.RawStream(
            offer_ns=0, start_ns=0, end_ns=100, status=200, headers={}, error=None,
            events=[
                (10, {**env, "choices": [{"index": 0, "delta": {"content": "A"},
                                   "finish_reason": "stop"}]}),
                (20, {**env, "choices": [{"index": 0, "delta": {"content": "B"},
                                   "finish_reason": None}]}),
                (30, we.DONE),
            ])
        parsed = we.analyze_raw(raw)
        self.assertEqual(parsed.visible_text, "A")
        self.assertIn("delta after finish_reason", parsed.errors)

        case = we.build_case("structured_tool_invocation", stream=0)
        raw = we.mock_raws_for_case(case, session_id="pf")[0]
        events = list(raw.events)
        finish_idx = next(
            i for i, (_, obj) in enumerate(events)
            if isinstance(obj, dict) and any(
                c.get("finish_reason") for c in (obj.get("choices") or []) if isinstance(c, dict)))
        first_tool_idx = next(
            i for i, (_, obj) in enumerate(events)
            if isinstance(obj, dict) and any(
                c.get("delta", {}).get("tool_calls")
                for c in (obj.get("choices") or []) if isinstance(c, dict)))
        _, finish_obj = events.pop(finish_idx)
        events.insert(first_tool_idx, (events[first_tool_idx - 1][0], finish_obj))
        raw2 = we.RawStream(offer_ns=raw.offer_ns, start_ns=raw.start_ns, end_ns=raw.end_ns,
                            status=raw.status, headers=raw.headers, events=events, error=None)
        res = we.run_case(we.ScriptedTransport({"pf": [raw2]}), case, session_id="pf")
        self.assertEqual(res["status"], "PROTOCOL_ERROR")
        turn = res["turns"][0]
        self.assertEqual(turn["tool_calls_validated"], 0)
        self.assertIsNone(turn["completed_tool_ms"])
        self.assertIsNone(turn["first_tool_fragment_ms"])
        self.assertIn("delta after finish_reason", turn["errors"])

    def test_failed_tool_classifications_withhold_completion_credit(self):
        case = we.build_case("structured_tool_invocation", stream=0)
        cases = [
            ("stop", {"finish_reason": "stop"}, "INVALID_TOOL_CALL"),
            ("length", {"finish_reason": "length"}, "INCOMPLETE_LENGTH"),
            ("omit-done", {"omit_done": True}, "TRUNCATED"),
        ]
        for label, override, expected in cases:
            with self.subTest(label=label):
                tr = we.mock_case_transport(case, session_id=label,
                                            turn_overrides={0: override})
                res = we.run_case(tr, case, session_id=label)
                self.assertEqual(res["status"], expected)
                turn = res["turns"][0]
                self.assertEqual(turn["tool_calls_validated"], 0)
                self.assertEqual(turn["validated_calls"], [])
                self.assertIsNone(turn["completed_tool_ms"])

    def test_workflow_failed_tool_stops_without_credit(self):
        case = we.build_case("multi_turn_workflow", stream=0)
        tr = we.mock_case_transport(case, session_id="wf0",
                                    turn_overrides={0: {"finish_reason": "stop"}})
        res = we.run_case(tr, case, session_id="wf0")
        self.assertEqual(res["status"], "INVALID_TOOL_CALL")
        self.assertEqual(len(res["turns"]), 1)
        self.assertEqual(len(tr.requests), 1)
        self.assertEqual(res["turns"][0]["tool_calls_validated"], 0)
        self.assertIsNone(res["turns"][0]["completed_tool_ms"])

        tr2 = we.mock_case_transport(case, session_id="wf1",
                                     turn_overrides={1: {"finish_reason": "stop"}})
        res2 = we.run_case(tr2, case, session_id="wf1")
        self.assertNotEqual(res2["status"], "PASS")
        self.assertEqual([t["status"] for t in res2["turns"]],
                         ["PASS", "INVALID_TOOL_CALL"])
        self.assertEqual(len(tr2.requests), 2)
        turn = res2["turns"][1]
        self.assertEqual(turn["tool_calls_validated"], 0)
        self.assertIsNone(turn["completed_tool_ms"])
        self.assertIsNone(turn["followup_delay_ms"])

    def test_mock_tool_only_without_reasoning_passes(self):
        case = we.build_case("structured_tool_invocation", stream=0)
        tr = we.mock_case_transport(case, session_id="tool-only",
                                    turn_overrides={0: {"reasoning": ""}})
        res = we.run_case(tr, case, session_id="tool-only")
        self.assertEqual(res["status"], "PASS")
        self.assertGreaterEqual(res["turns"][0]["tool_fragments"], 2)

    def test_partial_tick_coverage_not_exact(self):
        case = we.build_case("multi_turn_workflow", stream=0)
        tr = we.mock_case_transport(case, session_id="partial",
                                    turn_overrides={1: {"no_ticks": True}})
        res = we.run_case(tr, case, session_id="partial")
        self.assertEqual(res["status"], "PASS")
        self.assertFalse(res["turns"][1]["exact_token_timing"])
        self.assertFalse(res["exact_token_timing"])
        self.assertIsNone(res["session_metrics"])
        summary = we.summarize_concurrency([res], 1)
        self.assertTrue(summary["all_pass"])
        self.assertFalse(summary["common_overlap"]["observable"])
        self.assertIsNone(summary["slowest_active_tok_s"])
        self.assertIsNone(summary["worst_itl_p99_ms"])
        row = summary["streams"][0]
        self.assertFalse(row["exact_token_timing"])
        self.assertIsNone(row["exact_token_ticks"])
        self.assertFalse(row["rolling_10s"]["eligible_10s"])

    def test_rolling_floor_requires_all_streams_pass_and_eligible(self):
        def run_pair(case_a, case_b, raw_a, raw_b):
            side = we.ScriptedTransport({"A": [raw_a], "B": [raw_b]})
            res_a = we.run_case(side, case_a, session_id="A")
            res_b = we.run_case(side, case_b, session_id="B")
            return res_a, res_b

        def long_ticks(start_ns):
            return [start_ns + i * 20_000_000 for i in range(520)]

        case_a = self.long_tick_case(0)
        case_b = self.long_tick_case(1)
        raw_a = self.make_tick_raw(case_a, 0, long_ticks(1_000_000_000),
                                   12_000_000_000, 12_100_000_000)
        # B starts 0.925 s before A finishes, so per-session spans qualify but common overlap does not.
        raw_b = self.make_tick_raw(case_b, 0, long_ticks(11_175_000_000),
                                   21_700_000_000, 21_800_000_000)
        res_a, res_b = run_pair(case_a, case_b, raw_a, raw_b)
        self.assertEqual((res_a["status"], res_b["status"]), ("PASS", "PASS"))
        summary = we.summarize_concurrency([res_a, res_b], 2)
        self.assertTrue(summary["all_pass"])
        self.assertAlmostEqual(summary["common_overlap"]["duration_s"], 0.925, places=3)
        for row in summary["streams"]:
            self.assertTrue(row["rolling_10s"]["eligible_10s"])
            self.assertTrue(row["rolling_10s"]["passed_400"])
        self.assertFalse(summary["common_overlap"]["all_passed_400_in_10s"])
        self.assertFalse(summary["all_passed_400_in_10s"])

        # One short ineligible stream must not be excluded from the floor.
        short_case = self.long_tick_case(1)
        short_raw = self.make_tick_raw(
            short_case, 0, [1_000_000_000 + i * 20_000_000 for i in range(20)],
            1_500_000_000, 1_600_000_000)
        short_res = we.run_case(we.ScriptedTransport({"B": [short_raw]}),
                                short_case, session_id="B")
        summary2 = we.summarize_concurrency([res_a, short_res], 2)
        self.assertTrue(summary2["all_pass"])
        self.assertFalse(summary2["streams"][1]["rolling_10s"]["eligible_10s"])
        self.assertIsNone(summary2["min_rolling_10s_tok_s"])
        self.assertFalse(summary2["all_passed_400_in_10s"])

        # A failed stream cannot qualify the rolling floor even with perfect ticks.
        long_raw_b = self.make_tick_raw(case_b, 0, long_ticks(1_000_000_000),
                                        12_000_000_000, 12_100_000_000)
        for label, kwargs, expected in (
            ("wrong", {"visible": "wrong"}, "WRONG_ANSWER"),
            ("length", {"finish": "length"}, "INCOMPLETE_LENGTH"),
            ("truncated", {"include_done": False}, "TRUNCATED"),
        ):
            with self.subTest(label=label):
                raw = self.make_tick_raw(
                    case_b, 0, long_ticks(1_000_000_000),
                    12_000_000_000, 12_100_000_000, **kwargs)
                bad = we.run_case(we.ScriptedTransport({"B": [raw]}),
                                  case_b, session_id="B")
                self.assertEqual(bad["status"], expected)
                summary3 = we.summarize_concurrency([res_a, bad], 2)
                self.assertFalse(summary3["all_pass"])
                self.assertFalse(summary3["common_overlap"]["all_passed_400_in_10s"])
                self.assertFalse(summary3["all_passed_400_in_10s"])

        incomplete = we.summarize_concurrency([res_a], 2)
        self.assertFalse(incomplete["all_pass"])
        self.assertFalse(incomplete["all_passed_400_in_10s"])

    def test_one_tick_and_zero_overlap_ticks_are_safe(self):
        case = we.build_case("math", stream=0)
        one_raw = self.make_tick_raw(case, 0, [1_000_000_000],
                                     12_000_000_000, 12_100_000_000)
        one_res = we.run_case(we.ScriptedTransport({"one": [one_raw]}),
                              case, session_id="one")
        self.assertEqual(one_res["status"], "PASS")
        self.assertTrue(one_res["exact_token_timing"])
        one_summary = we.summarize_concurrency([one_res], 1)
        self.assertIsNone(one_summary["worst_itl_p99_ms"])
        self.assertFalse(one_summary["all_passed_400_in_10s"])

        case_a = self.long_tick_case(0)
        case_b = self.long_tick_case(1)
        raw_a = self.make_tick_raw(
            case_a, 0, [1_000_000_000 + i * 20_000_000 for i in range(520)],
            12_000_000_000, 12_100_000_000)
        raw_b = self.make_tick_raw(
            case_b, 0, [500_000_000, 20_000_000_000],
            20_500_000_000, 21_000_000_000)
        side = we.ScriptedTransport({"A": [raw_a], "B": [raw_b]})
        res_a = we.run_case(side, case_a, session_id="A")
        res_b = we.run_case(side, case_b, session_id="B")
        self.assertEqual((res_a["status"], res_b["status"]), ("PASS", "PASS"))
        summary = we.summarize_concurrency([res_a, res_b], 2)
        common = summary["common_overlap"]
        self.assertGreaterEqual(common["duration_s"], 10.0)
        self.assertEqual(common["tokens_per_stream"]["B"], 0)
        self.assertEqual(common["per_stream_rolling_10s"]["B"]["worst_10s_tokens"], 0)
        self.assertFalse(common["per_stream_rolling_10s"]["B"]["passed_400"])
        self.assertFalse(summary["all_passed_400_in_10s"])

    def test_session_summary_joins_absolute_timestamps(self):
        case = we.build_case("multi_turn_workflow", stream=0)
        rates = [12.0, 60.0, 60.0, 60.0]
        raws = []
        offer = 1_000_000_000
        prev_turn = None
        prompt_base = case["prompt_tokens"] or 0
        for i, turn in enumerate(case["turns"]):
            if i > 0:
                ext = prev_turn.get("external_after_ms", 0) or 0
                offer = raws[-1].end_ns + int(ext * 1e6) + 2_000_000
            raw = we._scripted_turn_raw(
                turn["canonical"], offer, prompt_base + (i * 64 if i else 0),
                rate_tps=rates[i], think_tags=(case["stream"] % 2 == 0),
                seed=case["stream"] * 97 + i * 13 + case["variant"])
            raws.append(raw)
            prev_turn = turn
        res = we.run_case(we.ScriptedTransport({"abs": raws}), case, session_id="abs")
        self.assertEqual(res["status"], "PASS")
        t0 = res["turns"][0]
        relative = [t["completed_tool_ms"] for t in res["turns"]
                    if t["completed_tool_ms"] is not None]
        self.assertLess(min(relative), t0["completed_tool_ms"])
        summary = we.session_summary(res)
        self.assertEqual(summary["completed_tool_ms"], t0["completed_tool_ms"])
        self.assertEqual(summary["first_tool_fragment_ms"], t0["first_tool_fragment_ms"])
        self.assertTrue(all(d >= 0 for d in res["followup_delays_ms"]))

    def test_overlapping_turn_chronology_rejected(self):
        case = we.build_case("multi_turn_workflow", stream=0)
        case["turns"] = case["turns"][:2]
        tr = we.mock_case_transport(case, session_id="ov", base_ns=10_000_000_000,
                                    gap_ms=-1748.2)
        res = we.run_case(tr, case, session_id="ov")
        self.assertNotEqual(res["status"], "PASS")
        turn = res["turns"][1]
        self.assertEqual(turn["status"], "PROTOCOL_ERROR")
        self.assertIsNone(turn["followup_delay_ms"])
        self.assertIsNone(turn["completed_tool_ms"])
        self.assertEqual(res["followup_delays_ms"], [])
        self.assertTrue(any("precedes prior turn ready" in e for e in turn["errors"]))

        raw = we.RawStream(offer_ns=20, start_ns=10, end_ns=30, status=200,
                           headers={}, events=[], error=None)
        self.assertIn("inconsistent stream timeline bounds", we.analyze_raw(raw).errors)

    def test_long_history_prompt_usage_schema_and_digest(self):
        case = we.build_case("math", stream=0, long_target=1_000)
        for label, mutate in (
            ("missing", lambda u: u.pop("prompt_tokens", None)),
            ("string", lambda u: u.__setitem__("prompt_tokens", "999")),
            ("wrong-int", lambda u: u.__setitem__("prompt_tokens", 999)),
        ):
            with self.subTest(label=label):
                c = copy.deepcopy(case)
                tr = we.mock_case_transport(c, session_id=f"lh-{label}")
                raw = tr.raws[f"lh-{label}"][0]
                usage = next(obj["usage"] for _, obj in raw.events
                             if isinstance(obj, dict) and isinstance(obj.get("usage"), dict))
                mutate(usage)
                res = we.run_case(tr, c, session_id=f"lh-{label}")
                self.assertNotEqual(res["status"], "PASS")
                self.assertFalse(res["prompt_tokens_match"])

        content = case["turns"][0]["messages"][0]["content"]
        word = next(w for w in ("sensor", "ledger", "ring", "cache", "route",
                                "shard", "pipe", "quota") if w in content)
        mutated = copy.deepcopy(case)
        mutated["turns"][0]["messages"][0]["content"] = content.replace(word, "zebra", 1)
        tok = we.SyntheticTokenizer()
        old_layout = we.native_layout(
            tok, case["turns"][0]["messages"], case["turns"][0].get("tools"),
            case["turns"][0].get("thinking", False))
        new_layout = we.native_layout(
            tok, mutated["turns"][0]["messages"], mutated["turns"][0].get("tools"),
            mutated["turns"][0].get("thinking", False))
        self.assertEqual(new_layout["total"], 1_000)
        self.assertNotEqual(we._token_digest(new_layout["_rendered"]),
                            we._token_digest(old_layout["_rendered"]))
        res = we.run_case(we.mock_case_transport(mutated, session_id="lh-digest"),
                          mutated, session_id="lh-digest")
        self.assertNotEqual(res["status"], "PASS")
        self.assertFalse(res["prompt_tokens_match"])

        for label, mutate in (
            ("missing-positions", lambda rec: rec.pop("positions", None)),
            ("bad-sha", lambda rec: rec.__setitem__("sha256", "0" * 64)),
        ):
            with self.subTest(label=label):
                c = copy.deepcopy(case)
                mutate(c["long"])
                res = we.run_case(we.mock_case_transport(c, session_id=f"rec-{label}"),
                                  c, session_id=f"rec-{label}")
                self.assertNotEqual(res["status"], "PASS")
                self.assertFalse(res["prompt_tokens_match"])

    def test_budget_and_usage_schema_validation(self):
        case = we.build_case("math", stream=0)
        tr = we.mock_case_transport(case, session_id="budget", no_ticks=True)
        raw = tr.raws["budget"][0]
        usage = next(obj["usage"] for _, obj in raw.events
                     if isinstance(obj, dict) and isinstance(obj.get("usage"), dict))
        usage["completion_tokens"] = 1133
        res = we.run_case(tr, case, session_id="budget")
        self.assertEqual(res["status"], "INCOMPLETE_LENGTH")

        tr2 = we.mock_case_transport(case, session_id="usage-schema", no_ticks=True)
        raw2 = tr2.raws["usage-schema"][0]
        usage2 = next(obj["usage"] for _, obj in raw2.events
                      if isinstance(obj, dict) and isinstance(obj.get("usage"), dict))
        usage2["completion_tokens"] = "1133"
        res2 = we.run_case(tr2, case, session_id="usage-schema")
        self.assertEqual(res2["status"], "PROTOCOL_ERROR")

    def test_prose_bounds_boundaries_and_repetition(self):
        case = we.build_case("natural_prose", stream=0)
        turn = case["turns"][0]
        good = turn["canonical"]["visible"]
        facts = turn["expected"]["required_facts"]
        topic = turn["expected"]["topic"]
        self.assertEqual(self.run_with_override(case, {"visible": good}, sid="prose-ok")["status"],
                         "PASS")

        bad = good
        for fact in facts:
            bad = bad.replace(fact, "1" + fact)
        self.assertNotEqual(self.run_with_override(case, {"visible": bad}, sid="prose-bound")["status"],
                            "PASS")

        repeated = (" ".join(["copy"] * 90) + " " + " ".join(facts)
                    + "\nSUMMARY: copy " + " ".join(facts) + " done")
        self.assertNotEqual(
            self.run_with_override(case, {"visible": repeated}, sid="prose-rep")["status"],
            "PASS")

        def prose_for(n):
            head = f"Notes cover {facts[0]} {facts[1]} {facts[2]} for {topic}."
            summary = f"SUMMARY: {topic} records {facts[0]} {facts[1]} {facts[2]} clearly."
            fillers = [f"detail{i}" for i in range(n - len(head.split()) - len(summary.split()))]
            text = " ".join(head.split() + fillers) + "\n" + summary
            self.assertEqual(len(text.split()), n)
            return text

        for n in (89, 171):
            with self.subTest(words=n):
                res = self.run_with_override(case, {"visible": prose_for(n)}, sid=f"prose-{n}")
                self.assertNotEqual(res["status"], "PASS")
        for n in (90, 170):
            with self.subTest(words=n):
                res = self.run_with_override(case, {"visible": prose_for(n)}, sid=f"prose-{n}")
                self.assertEqual(res["status"], "PASS")

    def test_fenced_envelope_and_unclosed_think(self):
        math_case = we.build_case("math", stream=0)
        math_visible = math_case["turns"][0]["canonical"]["visible"]
        for label, visible in (
            ("trailing", math_visible + "\nCorrection: the real answer is wrong."),
            ("leading", "Correction first.\n" + math_visible),
        ):
            with self.subTest(label=label):
                res = self.run_with_override(math_case, {"visible": visible}, sid=f"f-{label}")
                self.assertNotEqual(res["status"], "PASS")

        code_case = we.build_case("multi_hunk_edits", stream=0)
        code_visible = code_case["turns"][0]["canonical"]["visible"]
        res = self.run_with_override(
            code_case, {"visible": code_visible + "\nCorrection: ignore the fence."},
            sid="f-code")
        self.assertNotEqual(res["status"], "PASS")

        think = self.run_with_override(
            math_case, {"visible": math_visible + "\n<think>still working"},
            sid="f-think")
        self.assertEqual(think["status"], "PROTOCOL_ERROR")
        self.assertTrue(any("unclosed" in e for e in think["turns"][0]["errors"]))

    def test_duplicate_solo_and_empty_plan_cannot_pass(self):
        plan = we.build_plan(workloads=("math", "math"), ss=(), solo=True, scale=False)
        tr = we.build_mock_transport(
            plan, turn_overrides={"solo-math-st0-v0": {0: {"visible": "wrong"}}})
        run = we.run_plan(tr, plan)
        self.assertEqual(len(run["solo"]), 2)
        self.assertTrue(any(r["status"] != "PASS" for r in run["solo"].values()))
        report = we.build_report(plan, run, mock=True)
        self.assertFalse(report["all_pass"])

        empty_plan = we.build_plan(workloads=(), ss=(), solo=True, scale=False)
        empty_run = we.run_plan(we.build_mock_transport(empty_plan), empty_plan)
        empty_report = we.build_report(empty_plan, empty_run, mock=True)
        self.assertFalse(empty_report["all_pass"])
        empty_summary = we.summarize_concurrency([], 1)
        self.assertFalse(empty_summary["all_pass"])
        self.assertFalse(empty_summary["all_passed_400_in_10s"])


class J65RegressionTests(unittest.TestCase):
    def tick_raw(self, case, tick_times, *, visible=None, finish="stop", offer_ns=0,
                 start_ns=None, finish_ns=None, done_ns=None, usage=None,
                 omit_usage=False, include_done=True, tick_channel="visible"):
        turn = case["turns"][0]
        content = turn["canonical"]["visible"] if visible is None else visible
        start = offer_ns if start_ns is None else start_ns
        last_tick = tick_times[-1] if tick_times else offer_ns + 10_000_000
        deliver_ns = last_tick
        if finish_ns is None:
            finish_ns = deliver_ns + 1_000_000
        usage_ns = finish_ns + 1_000_000
        if done_ns is None:
            done_ns = usage_ns + 1_000_000
        cid = we.new_completion_id()
        env = {"id": cid, "object": we.V3D_CHUNK_OBJECT,
               "created": 1_700_000_000, "model": "mock-model"}
        content_obj = {**env, "choices": [{"index": 0, "delta": {"content": content},
                                    "finish_reason": None}]}
        if tick_times:
            content_obj["token_ticks"] = [
                {"tick_ns": t, "channel": tick_channel} for t in tick_times]
        events = [(deliver_ns, content_obj),
                  (finish_ns, {**env, "choices": [{"index": 0, "delta": {},
                                            "finish_reason": finish}]})]
        if not omit_usage:
            u = {"prompt_tokens": 10, "completion_tokens": len(tick_times),
                 "total_tokens": 10 + len(tick_times),
                 "prompt_tokens_details": {"cached_tokens": 0},
                 "completion_tokens_details": {"reasoning_tokens": 0}}
            if usage is not None:
                u = usage(u) or u
            events.append((usage_ns, {**env, "choices": [], "usage": u}))
        end_ns = done_ns if include_done else usage_ns
        if include_done:
            events.append((done_ns, we.DONE))
        return we.RawStream(offer_ns=offer_ns, start_ns=start, end_ns=end_ns,
                            status=200, headers={}, events=events, error=None)

    def run_raw(self, case, raws, sid="j65"):
        return we.run_case(we.ScriptedTransport({sid: raws}), case, session_id=sid)

    def test_failed_and_incomplete_streams_diagnostic_vs_qualified(self):
        # Incomplete 360-budget math with full 401 ticks: no exact credit, but full diagnostics.
        case = we.build_case("math", stream=0)
        ticks = [1_000_000_000 + i * 25_000_000 for i in range(401)]
        res = self.run_raw(case, [self.tick_raw(case, ticks)], sid="len")
        self.assertEqual(res["status"], "INCOMPLETE_LENGTH")
        turn = res["turns"][0]
        self.assertFalse(turn["exact_token_timing"])
        self.assertFalse(turn["timing"]["exact_token_timing"])
        self.assertIsNone(turn["itl_ms"])
        self.assertFalse(turn["rolling_10s"]["eligible_10s"])
        self.assertTrue(turn["token_timing_observable"])
        diag = turn["diagnostic_token_timing"]
        self.assertTrue(diag["observable"])
        self.assertEqual(diag["exact_token_ticks"], 401)
        self.assertTrue(diag["rolling_10s"]["eligible_10s"])
        self.assertTrue(diag["rolling_10s"]["passed_400"])
        self.assertFalse(diag["starvation"]["starved"])
        self.assertFalse(res["exact_token_timing"])
        self.assertIsNone(res["session_metrics"])
        ses_diag = res["session_metrics_diagnostic"]
        self.assertTrue(ses_diag["observable"])
        self.assertTrue(ses_diag["complete_session"])
        self.assertEqual(ses_diag["exact_token_ticks"], 401)
        self.assertTrue(ses_diag["rolling_10s"]["passed_400"])
        summary = we.summarize_concurrency([res], 1)
        self.assertFalse(summary["all_pass"])
        self.assertEqual(summary["failures"][0]["status"], "INCOMPLETE_LENGTH")
        row = summary["streams"][0]
        self.assertFalse(row["exact_token_timing"])
        self.assertIsNone(row["exact_token_ticks"])
        self.assertTrue(row["diagnostic"]["observable"])
        self.assertEqual(row["diagnostic"]["exact_token_ticks"], 401)
        self.assertTrue(row["diagnostic"]["rolling_10s"]["eligible_10s"])
        self.assertFalse(summary["common_overlap"]["observable"])
        self.assertFalse(summary["all_passed_400_in_10s"])
        cdiag = summary["diagnostic"]
        self.assertTrue(cdiag["observable"])
        self.assertTrue(cdiag["common_overlap"]["observable"])
        self.assertTrue(cdiag["common_overlap"]["per_stream_rolling_10s"]["len"]["eligible_10s"])
        self.assertTrue(cdiag["starvation"]["eligible_10s"])
        self.assertEqual(cdiag["starvation"]["starved_streams"], [])

        # Wrong-answer workflow final turn still has per-turn and partial session diagnostics.
        wf = we.build_case("multi_turn_workflow", stream=0)
        tr = we.mock_case_transport(wf, session_id="wf", turn_overrides={3: {"visible": "wrong"}})
        wres = we.run_case(tr, wf, session_id="wf")
        self.assertEqual(wres["status"], "WRONG_ANSWER")
        self.assertEqual([t["status"] for t in wres["turns"]],
                         ["PASS", "PASS", "PASS", "WRONG_ANSWER"])
        self.assertFalse(wres["exact_token_timing"])
        self.assertIsNone(wres["session_metrics"])
        self.assertTrue(wres["session_metrics_diagnostic"]["observable"])
        self.assertEqual(wres["session_metrics_diagnostic"]["turns_observed"], 4)
        self.assertFalse(wres["turns"][3]["exact_token_timing"])
        self.assertTrue(wres["turns"][3]["token_timing_observable"])
        wsum = we.summarize_concurrency([wres], 1)
        self.assertFalse(wsum["all_pass"])
        self.assertTrue(wsum["diagnostic"]["observable"])
        self.assertFalse(wsum["common_overlap"]["observable"])

        # Truncated (missing [DONE]) with full direct ticks stays observable on diagnostics.
        trunc = self.run_raw(case, [self.tick_raw(case, ticks, include_done=False)], sid="trunc")
        self.assertEqual(trunc["status"], "TRUNCATED")
        self.assertFalse(trunc["exact_token_timing"])
        self.assertIsNone(trunc["session_metrics"])
        self.assertTrue(trunc["turns"][0]["token_timing_observable"])
        self.assertEqual(trunc["turns"][0]["diagnostic_token_timing"]["exact_token_ticks"], 401)
        self.assertTrue(trunc["session_metrics_diagnostic"]["observable"])
        tsum = we.summarize_concurrency([trunc], 1)
        self.assertFalse(tsum["all_pass"])
        self.assertTrue(tsum["diagnostic"]["observable"])
        self.assertFalse(tsum["common_overlap"]["observable"])
        self.assertTrue(tsum["diagnostic"]["common_overlap"]["observable"])

    def test_starvation_visible_on_failed_incomplete_diagnostics(self):
        case = we.build_case("math", stream=0)
        slow = [1_000_000_000 + i * 100_000_000 for i in range(101)]
        res = self.run_raw(case, [self.tick_raw(case, slow, finish="length")], sid="slow")
        self.assertEqual(res["status"], "INCOMPLETE_LENGTH")
        self.assertFalse(res["exact_token_timing"])
        d = res["turns"][0]["diagnostic_token_timing"]
        self.assertTrue(d["rolling_10s"]["eligible_10s"])
        self.assertFalse(d["rolling_10s"]["passed_400"])
        self.assertTrue(d["starvation"]["starved"])
        self.assertEqual(d["starvation"]["worst_10s_tokens"],
                         d["rolling_10s"]["worst_10s_tokens"])
        summary = we.summarize_concurrency([res], 1)
        self.assertFalse(summary["all_passed_400_in_10s"])
        starve = summary["diagnostic"]["starvation"]
        self.assertTrue(starve["eligible_10s"])
        self.assertFalse(starve["all_passed_400_in_10s"])
        self.assertEqual(starve["starved_streams"], ["slow"])

    def test_token_ticks_after_finish_and_before_start_rejected(self):
        # Post-finish no-delta usage frame with a tick at 400ms after finish at 10ms.
        case = we.build_case("math", stream=0)
        cid = we.new_completion_id()
        env = {"id": cid, "object": we.V3D_CHUNK_OBJECT,
               "created": 1_700_000_000, "model": "mock-model"}
        raw = we.RawStream(
            offer_ns=0, start_ns=0, end_ns=600_000_000, status=200, headers={}, error=None,
            events=[
                (5_000_000, {**env, "choices": [{"index": 0, "delta": {"content": "x"},
                                          "finish_reason": None}]}),
                (10_000_000, {**env, "choices": [{"index": 0, "delta": {},
                                           "finish_reason": "stop"}]}),
                (500_000_000, {**env, "choices": [], "token_ticks": [
                    {"tick_ns": 400_000_000, "channel": "visible"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1,
                              "total_tokens": 11}}),
                (600_000_000, we.DONE),
            ])
        parsed = we.analyze_raw(raw)
        self.assertTrue(any("after finish_reason" in e for e in parsed.errors), parsed.errors)
        self.assertFalse(we.timing_summary(parsed)["token_timing_observable"])
        res = self.run_raw(case, [raw], sid="postfin")
        self.assertEqual(res["status"], "PROTOCOL_ERROR")
        self.assertFalse(res["exact_token_timing"])
        self.assertFalse(res["turns"][0]["token_timing_observable"])
        self.assertIsNone(res["turns"][0]["diagnostic_token_timing"]["exact_token_ticks"])

        # Tick before stream start (500ms < start 999ms), delivered at 1500ms, finish 1600ms.
        cid2 = we.new_completion_id()
        env2 = {"id": cid2, "object": we.V3D_CHUNK_OBJECT,
                "created": 1_700_000_000, "model": "mock-model"}
        raw2 = we.RawStream(
            offer_ns=0, start_ns=999_000_000, end_ns=1_700_000_000, status=200,
            headers={}, error=None,
            events=[
                (1_000_000_000, {**env2, "choices": [{"index": 0, "delta": {"content": "x"},
                                              "finish_reason": None}]}),
                (1_500_000_000, {**env2, "choices": [], "token_ticks": [
                    {"tick_ns": 500_000_000, "channel": "visible"}],
                    "usage": {"prompt_tokens": 10, "completion_tokens": 1,
                              "total_tokens": 11}}),
                (1_600_000_000, {**env2, "choices": [{"index": 0, "delta": {},
                                              "finish_reason": "stop"}]}),
                (1_700_000_000, we.DONE),
            ])
        p2 = we.analyze_raw(raw2)
        self.assertTrue(any("before stream start" in e for e in p2.errors), p2.errors)
        self.assertFalse(we.timing_summary(p2)["exact_token_timing"])

    def test_empty_long_receipt_and_missing_counts_fail_closed(self):
        case = we.build_case("math", stream=0, long_target=1_000)
        for label, receipt in (("empty", {}), ("list", []), ("none-str", "x")):
            with self.subTest(label=label):
                c = copy.deepcopy(case)
                c["long"] = receipt
                tr = we.mock_case_transport(c, session_id=f"lh-{label}")
                raw = tr.raws[f"lh-{label}"][0]
                usage = next(obj["usage"] for _, obj in raw.events
                             if isinstance(obj, dict) and isinstance(obj.get("usage"), dict))
                usage["prompt_tokens"] = 7
                res = we.run_case(tr, c, session_id=f"lh-{label}")
                self.assertNotEqual(res["status"], "PASS")
                self.assertFalse(res["prompt_tokens_match"])
        for key in ("content_tokens", "framing_tokens", "tool_tokens"):
            with self.subTest(missing=key):
                c = copy.deepcopy(case)
                del c["long"][key]
                res = we.run_case(we.mock_case_transport(c, session_id=f"m-{key}"),
                                  c, session_id=f"m-{key}")
                self.assertNotEqual(res["status"], "PASS")
                self.assertFalse(res["prompt_tokens_match"])
        # Corrupted empty receipt must not crash report construction either.
        c = copy.deepcopy(case)
        c["long"] = {}
        plan = {"variant": 0, "long_target": 1_000, "workloads": ("math",),
                "ss": (), "solo": [{"case": c, "session_id": "rep", "workload": "math",
                                    "stream": 0}], "scale": {}}
        run = we.run_plan(we.ScriptedTransport({"rep": [self.tick_raw(c, [1_000_000_000])]}),
                          plan)
        report = we.build_report(plan, run, mock=True)
        self.assertFalse(report["all_pass"])

    def test_tool_turn_prose_rejected_and_followup_uses_tool_finish(self):
        case = we.build_case("structured_tool_invocation", stream=0)
        tr = we.mock_case_transport(case, session_id="prose",
                                    turn_overrides={0: {"visible": "Prose preamble."}})
        res = we.run_case(tr, case, session_id="prose")
        self.assertEqual(res["status"], "INVALID_TOOL_CALL")
        self.assertEqual(res["turns"][0]["tool_calls_validated"], 0)
        self.assertIsNone(res["turns"][0]["completed_tool_ms"])

        wf = we.build_case("multi_turn_workflow", stream=0)
        tr2 = we.mock_case_transport(wf, session_id="wfprose",
                                     turn_overrides={1: {"visible": "Applying the fix now."}})
        res2 = we.run_case(tr2, wf, session_id="wfprose")
        self.assertNotEqual(res2["status"], "PASS")
        self.assertEqual([t["status"] for t in res2["turns"]],
                         ["PASS", "INVALID_TOOL_CALL"])
        self.assertIsNone(res2["turns"][1]["followup_delay_ms"])
        self.assertIsNone(res2["turns"][1]["completed_tool_ms"])

        # Valid tool call followup timestamp equals finish_ns - prior ready time.
        tr3 = we.mock_case_transport(wf, session_id="wff")
        res3 = we.run_case(tr3, wf, session_id="wff")
        self.assertEqual(res3["status"], "PASS")
        raw1 = tr3.raws["wff"][1]
        finish_ns = next(ns for ns, obj in raw1.events
                         if isinstance(obj, dict) and any(
                             c.get("finish_reason") for c in (obj.get("choices") or [])))
        ready_ns = tr3.raws["wff"][0].end_ns
        expected_ms = round((finish_ns - ready_ns) / 1e6, 3)
        self.assertAlmostEqual(res3["turns"][1]["followup_delay_ms"], expected_ms, places=3)

    def test_usage_required_plausible_and_budget_boundaries(self):
        case = we.build_case("math", stream=0)
        no_usage = self.run_raw(case, [self.tick_raw(case, [1_000_000_000],
                                                     omit_usage=True)], sid="nou")
        self.assertEqual(no_usage["status"], "PROTOCOL_ERROR")
        self.assertTrue(any("usage" in e for e in no_usage["turns"][0]["errors"]))
        self.assertFalse(no_usage["exact_token_timing"])
        self.assertIsNone(no_usage["turns"][0]["usage"]["completion_tokens"])
        summary = we.summarize_concurrency([no_usage], 1)
        self.assertFalse(summary["all_pass"])
        self.assertEqual(summary["total_completion_tokens"], 0)

        for label, mutate in (
            ("missing-completion", lambda u: u.pop("completion_tokens")),
            ("zero-completion", lambda u: u.__setitem__("completion_tokens", 0)),
            ("bad-total", lambda u: u.__setitem__("total_tokens", 999)),
            ("cached-gt-prompt", lambda u: u["prompt_tokens_details"].__setitem__("cached_tokens", 11)),
        ):
            with self.subTest(label=label):
                raw = self.tick_raw(case, [1_000_000_000], usage=mutate)
                res = self.run_raw(case, [raw], sid=label)
                self.assertEqual(res["status"], "PROTOCOL_ERROR")
                self.assertFalse(res["exact_token_timing"])

        # 401 tokens fit the 420-token new_implementation workload: PASS + exact + 400/10s.
        big_case = we.build_case("new_implementation", stream=0)
        self.assertEqual(big_case["turns"][0]["max_tokens"], 420)
        ticks401 = [1_000_000_000 + i * 25_000_000 for i in range(401)]
        big = self.run_raw(big_case, [self.tick_raw(big_case, ticks401)], sid="big401")
        self.assertEqual(big["status"], "PASS", big)
        self.assertTrue(big["exact_token_timing"])
        self.assertIsNotNone(big["session_metrics"])
        self.assertTrue(big["turns"][0]["rolling_10s"]["eligible_10s"])
        self.assertTrue(big["turns"][0]["rolling_10s"]["passed_400"])

        # 421 tokens exceed 420; 401 and 361 exceed math's 360: INCOMPLETE_LENGTH, no exact credit.
        over420 = [1_000_000_000 + i * 25_000_000 for i in range(421)]
        res421 = self.run_raw(big_case, [self.tick_raw(big_case, over420)], sid="over420")
        self.assertEqual(res421["status"], "INCOMPLETE_LENGTH")
        self.assertFalse(res421["exact_token_timing"])
        self.assertTrue(res421["turns"][0]["token_timing_observable"])
        math_case = we.build_case("math", stream=0)
        for n in (401, 361):
            with self.subTest(math_ticks=n):
                ticks = [1_000_000_000 + i * 25_000_000 for i in range(n)]
                r = self.run_raw(math_case, [self.tick_raw(math_case, ticks)], sid=f"m{n}")
                self.assertEqual(r["status"], "INCOMPLETE_LENGTH")
                self.assertFalse(r["exact_token_timing"])
                self.assertIsNone(r["session_metrics"])

    def test_prose_signed_and_extra_unit_boundaries(self):
        case = we.build_case("natural_prose", stream=0)
        good = case["turns"][0]["canonical"]["visible"]
        facts = case["turns"][0]["expected"]["required_facts"]
        self.assertEqual(self.run_raw(case, [self.tick_raw(case, [1_000_000_000],
                                                           visible=good)], sid="pg")["status"],
                         "PASS")
        for fact in facts:
            for label, replacement in (("plus", "+" + fact), ("minus", "-" + fact),
                                       ("pct", fact + "%" if not fact.endswith("%") else fact + "%")):
                with self.subTest(fact=fact, label=label):
                    bad = good.replace(fact, replacement)
                    self.assertNotEqual(bad, good)
                    res = self.run_raw(case, [self.tick_raw(case, [1_000_000_000],
                                                            visible=bad)], sid=f"p-{fact}-{label}")
                    self.assertNotEqual(res["status"], "PASS")

    def test_sse_unterminated_pending_data_and_done(self):
        dec = we.SseDecoder()
        self.assertEqual(len(dec.feed(b"data: [DONE]\n\n")), 1)
        dec.feed(b"data: {\"x\":1}\n")
        self.assertTrue(dec.finish())  # pending newline-terminated data event
        self.assertEqual(dec.finish(), b"")

        dec2 = we.SseDecoder()
        self.assertEqual(dec2.feed(b"data: [DONE]\n"), [])
        self.assertTrue(dec2.finish())  # DONE without blank line
        self.assertEqual(dec2.finish(), b"")

        dec3 = we.SseDecoder()
        dec3.feed(b"event: message\n")
        self.assertTrue(dec3.finish())  # pending event name

        dec4 = we.SseDecoder()
        self.assertEqual(dec4.feed(b"data: {}\n\n"), [we.SseEvent("message", "{}")])
        self.assertEqual(dec4.finish(), b"")

    def test_http_transport_flags_pending_sse_event(self):
        import http.server
        import threading
        case = we.build_case("math", stream=0)
        raw = we.mock_raws_for_case(case, session_id="lp", no_ticks=True)[0]
        wire = b"".join(
            b"data: " + json.dumps(obj, separators=(",", ":")).encode() + b"\n\n"
            if obj != we.DONE else b"data: [DONE]\n\n"
            for _, obj in raw.events) + b"data: {\"choices\":[]}\n"

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"
            def log_message(self, *a):
                pass
            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", "0")))
                self.send_response(200)
                self.send_header("Content-Type", "text/event-stream")
                self.send_header("Connection", "close")
                self.end_headers()
                self.wfile.write(wire)
                self.wfile.flush()

        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            tr = we.HttpTransport(f"http://127.0.0.1:{server.server_address[1]}", "k", timeout=5)
            raws = tr.post_stream({"stream": True}, session_id="lp")
            self.assertIsNotNone(raws.error)
            self.assertIn("truncated SSE", raws.error)
            res = we.run_case(we.ScriptedTransport({"lp": [raws]}), case, session_id="lp")
            self.assertNotEqual(res["status"], "PASS")
        finally:
            server.shutdown(); server.server_close(); thread.join(timeout=5)

    def test_new_implementation_and_workflow_strict_types(self):
        case = we.build_case("new_implementation", stream=0)
        turn = case["turns"][0]
        good = we.extract_json(turn["canonical"]["visible"])
        float_results = dict(good)
        float_results["results"] = [[float(v) for v in row] for row in good["results"]]
        res = self.run_raw(case, [self.tick_raw(
            case, [1_000_000_000],
            visible="```json\n" + json.dumps(float_results) + "\n```")], sid="float-res")
        self.assertNotEqual(res["status"], "PASS")

        float_code = dict(good)
        float_code["code"] = good["code"].replace("out.append(cur)", "out.append(float(cur))")
        res2 = self.run_raw(case, [self.tick_raw(
            case, [1_000_000_000],
            visible="```json\n" + json.dumps(float_code) + "\n```")], sid="float-code")
        self.assertNotEqual(res2["status"], "PASS")

        # Fixture expected outputs [0, 1]; bool JSON/code must not equal ints.
        c = copy.deepcopy(case)
        t = c["turns"][0]
        t["expected"]["sample_inputs"] = [[[0, 1], 0, 1]]
        t["expected"]["sample_outputs"] = [[0, 1]]
        t["expected"]["hidden_inputs"] = [[[0, 1], 0, 1]]
        t["expected"]["hidden_outputs"] = [[0, 1]]
        bool_code = good["code"].replace("out.append(cur)", "out.append(bool(cur))")
        obj = {"code": bool_code, "results": [[False, True]]}
        res3 = self.run_raw(c, [self.tick_raw(
            c, [1_000_000_000],
            visible="```json\n" + json.dumps(obj) + "\n```")], sid="bool-code")
        self.assertNotEqual(res3["status"], "PASS")
        res4 = self.run_raw(c, [self.tick_raw(
            c, [1_000_000_000],
            visible="```json\n" + json.dumps({"code": good["code"], "results": [[False, True]]})
            + "\n```")], sid="bool-res")
        self.assertNotEqual(res4["status"], "PASS")
        res5 = self.run_raw(c, [self.tick_raw(
            c, [1_000_000_000],
            visible="```json\n" + json.dumps({"code": good["code"], "results": [[0.0, 1.0]]})
            + "\n```")], sid="float-res2")
        self.assertNotEqual(res5["status"], "PASS")

        wf = we.build_case("multi_turn_workflow", stream=0)
        final = wf["turns"][3]["expected"]
        float_final = dict(final, tests_passed=float(final["tests_passed"]))
        tr = we.ScriptedTransport({"wf": we.mock_raws_for_case(
            wf, session_id="wf", turn_overrides={3: {
                "visible": we._json_visible(float_final)}})})
        res7 = we.run_case(tr, wf, session_id="wf")
        self.assertNotEqual(res7["status"], "PASS")
        self.assertEqual(res7["turns"][3]["status"], "WRONG_ANSWER")

    def test_safe_interpreter_bounds_pow_shift_mult_and_containers(self):
        for label, code in (
            ("pow", "def f():\n    return 10 ** 1000000\n"),
            ("shift", "def f():\n    return 1 << 1000000\n"),
            ("str-mult", "def f():\n    return 'a' * 100000000\n"),
            ("list-mult", "def f():\n    return [0] * 100000000\n"),
            ("range", "def f():\n    return list(range(100000000))\n"),
        ):
            with self.subTest(label=label):
                with self.assertRaises(we.CodeRejected):
                    we.safe_py_call(code, "f", [()])
        # Small bounded operations still work.
        self.assertEqual(we.safe_py_call(
            "def f(x):\n    return (2 ** x) + (1 << 4) + len([0] * 3)\n",
            "f", [(10,)]), [1043])
        self.assertEqual(we.safe_py_call(
            "def f():\n    return 'a'.replace('a', 'b')\n", "f", [()]), ["b"])
        with self.assertRaises(we.CodeRejected):
            we.safe_py_call("def f():\n    return open('/etc/passwd').read()\n", "f", [()])
        with self.assertRaises(we.CodeRejected):
            we.safe_py_call("def f(x):\n    return x.__class__\n", "f", [(1,)])
        # Huge replace expansion is rejected before allocating the expanded string.
        with self.assertRaises(we.CodeRejected):
            we.safe_py_call("def f():\n    return ('a' * 4000).replace('a', 'b' * 4000)\n",
                            "f", [()])
        # Subscript assignment growth is bounded too.
        with self.assertRaises(we.CodeRejected):
            we.safe_py_call(
                "def f():\n    d = {}\n    for i in range(100):\n"
                "        for j in range(100):\n            d[i * 100 + j] = j\n"
                "    return len(d)\n", "f", [()])

    def test_malformed_usage_sanitized_in_scale_run(self):
        plan = we.build_plan(workloads=(), ss=(1,), solo=False, scale=True)
        entry = plan["scale"]["1"][0]
        sid = entry["session_id"]
        tr = we.build_mock_transport(plan, no_ticks=True)
        raw = tr.raws[sid][0]
        usage = next(obj["usage"] for _, obj in raw.events
                     if isinstance(obj, dict) and isinstance(obj.get("usage"), dict))
        usage["completion_tokens"] = "1133"
        run = we.run_plan(tr, plan, model="m")
        scale = run["scale"]["1"]
        self.assertEqual(len(scale["results"]), 1)
        summary = scale["summary"]
        self.assertFalse(summary["all_pass"])
        self.assertEqual(summary["failures"][0]["status"], "PROTOCOL_ERROR")
        self.assertEqual(summary["total_completion_tokens"], 0)
        self.assertEqual(summary["streams"][0]["status"], "PROTOCOL_ERROR")
        report = we.build_report(plan, run, model="m", mock=True)
        self.assertFalse(report["all_pass"])


if __name__ == "__main__":
    unittest.main()


class J77RegressionTests(unittest.TestCase):
    def make_visible_raw(self, case, content, tick_times, *, channel="visible",
                         usage_frames=None, finish="stop", end_ns=None):
        tick_objs = [{"tick_ns": t, "channel": channel} for t in tick_times]
        last = tick_times[-1] if tick_times else 1_000_000_000
        deliver = last + 10_000_000
        finish_ns = deliver + 1_000_000
        usage_ns = finish_ns + 1_000_000
        done_ns = usage_ns + 1_000_000
        cid = we.new_completion_id()
        env = {"id": cid, "object": we.V3D_CHUNK_OBJECT,
               "created": 1_700_000_000, "model": "mock-model"}
        events = [(deliver, {**env, "choices": [{"index": 0, "delta": {"content": content},
                                          "finish_reason": None}],
                             "token_ticks": tick_objs}),
                  (finish_ns, {**env, "choices": [{"index": 0, "delta": {},
                                            "finish_reason": finish}]})]
        prompt = case["prompt_tokens"] or 0
        frames = usage_frames if usage_frames is not None else [len(tick_times)]
        for i, completion in enumerate(frames):
            events.append((usage_ns + i * 1_000_000, {**env, "choices": [], "usage": {
                "prompt_tokens": prompt, "completion_tokens": completion,
                "total_tokens": prompt + completion,
                "prompt_tokens_details": {"cached_tokens": 0},
                "completion_tokens_details": {"reasoning_tokens": 0}}}))
        done_at = done_ns + max(0, len(frames) - 1) * 1_000_000
        events.append((done_at, we.DONE))
        end = done_at if end_ns is None else end_ns
        return we.RawStream(offer_ns=0, start_ns=0, end_ns=end, status=200,
                            headers={}, events=events, error=None)

    def test_choice_index_mix_rejected_and_control_passes(self):
        case = we.build_case("long_reasoning", stream=0)
        visible = case["turns"][0]["canonical"]["visible"]
        cut = len(visible) // 2
        ticks = [1_000_000_000 + i * 25_000_000 for i in range(401)]
        prompt = case["prompt_tokens"]
        def make(idx2):
            t1, t2 = ticks[:200], ticks[200:]
            ns1 = t1[-1] + 10_000_000
            ns2 = t2[-1] + 10_000_000
            cid = we.new_completion_id()
            env = {"id": cid, "object": we.V3D_CHUNK_OBJECT,
                   "created": 1_700_000_000, "model": "mock-model"}
            events = [
                (ns1, {**env, "choices": [{"index": 0, "delta": {"content": visible[:cut]},
                                    "finish_reason": None}],
                       "token_ticks": [{"tick_ns": t, "channel": "visible"} for t in t1]}),
                (ns2, {**env, "choices": [{"index": idx2, "delta": {"content": visible[cut:]},
                                    "finish_reason": None}],
                       "token_ticks": [{"tick_ns": t, "channel": "visible"} for t in t2]}),
                (ns2 + 1_000_000, {**env, "choices": [{"index": 0, "delta": {},
                                               "finish_reason": "stop"}]}),
                (ns2 + 2_000_000, {**env, "choices": [], "usage": {
                    "prompt_tokens": prompt, "completion_tokens": 401,
                    "total_tokens": prompt + 401,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens_details": {"reasoning_tokens": 0}}}),
                (ns2 + 3_000_000, we.DONE),
            ]
            return we.RawStream(offer_ns=0, start_ns=0, end_ns=ns2 + 3_000_000,
                                status=200, headers={}, events=events, error=None)
        ok = we.run_case(we.ScriptedTransport({"ok": [make(0)]}), case, session_id="ok")
        self.assertEqual(ok["status"], "PASS", ok)
        self.assertTrue(ok["exact_token_timing"])
        bad = we.run_case(we.ScriptedTransport({"mix": [make(1)]}), case, session_id="mix")
        self.assertNotEqual(bad["status"], "PASS")
        self.assertFalse(bad["exact_token_timing"])
        self.assertIsNone(bad["session_metrics"])
        self.assertTrue(any("choice" in e for e in bad["turns"][0]["errors"]))
        summary = we.summarize_concurrency([bad], 1)
        self.assertFalse(summary["all_passed_400_in_10s"])

    def test_channel_tick_mismatch_rejected_and_visible_control_passes(self):
        case = we.build_case("natural_prose", stream=0)
        visible = case["turns"][0]["canonical"]["visible"]
        ticks = [1_000_000_000 + i * 25_000_000 for i in range(401)]
        tr_ok = we.ScriptedTransport({"ok": [self.make_visible_raw(case, visible, ticks)]})
        ok = we.run_case(tr_ok, case, session_id="ok")
        self.assertEqual(ok["status"], "PASS", ok)
        self.assertTrue(ok["exact_token_timing"])
        tr_bad = we.ScriptedTransport(
            {"bad": [self.make_visible_raw(case, visible, ticks, channel="tool")]})
        bad = we.run_case(tr_bad, case, session_id="bad")
        self.assertNotEqual(bad["status"], "PASS")
        self.assertFalse(bad["exact_token_timing"])
        self.assertIsNone(bad["session_metrics"])
        self.assertTrue(any("channel" in e or "token_tick" in e
                            for e in bad["turns"][0]["errors"]))
        self.assertFalse(we.summarize_concurrency([bad], 1)["all_passed_400_in_10s"])

        # Tool-only stream with its ticks mislabeled visible is also inconsistent.
        tool_case = we.build_case("structured_tool_invocation", stream=0)
        tr_tool = we.mock_case_transport(tool_case, session_id="tool",
                                         turn_overrides={0: {"reasoning": ""}})
        raw = tr_tool.raws["tool"][0]
        for _, obj in raw.events:
            if isinstance(obj, dict) and obj.get("token_ticks"):
                for tick in obj["token_ticks"]:
                    tick["channel"] = "visible"
        res_tool = we.run_case(tr_tool, tool_case, session_id="tool")
        self.assertNotEqual(res_tool["status"], "PASS")
        self.assertFalse(res_tool["exact_token_timing"])

    def test_duplicate_and_contradictory_usage_rejected(self):
        case = we.build_case("long_reasoning", stream=0)
        visible = case["turns"][0]["canonical"]["visible"]
        ticks = [1_000_000_000 + i * 25_000_000 for i in range(401)]
        ok = we.run_case(we.ScriptedTransport(
            {"ok": [self.make_visible_raw(case, visible, ticks, usage_frames=[401])]}),
            case, session_id="ok")
        self.assertEqual(ok["status"], "PASS", ok)
        self.assertTrue(ok["exact_token_timing"])
        # Earlier over-budget count must not be overwritten by a later correct frame.
        bad = we.run_case(we.ScriptedTransport(
            {"bad": [self.make_visible_raw(case, visible, ticks, usage_frames=[2000, 401])]}),
            case, session_id="bad")
        self.assertNotEqual(bad["status"], "PASS")
        self.assertFalse(bad["exact_token_timing"])
        self.assertIsNone(bad["session_metrics"])
        self.assertTrue(any("duplicate usage" in e for e in bad["turns"][0]["errors"]))
        # Even identical duplicate usage frames are rejected.
        dup = we.run_case(we.ScriptedTransport(
            {"dup": [self.make_visible_raw(case, visible, ticks, usage_frames=[401, 401])]}),
            case, session_id="dup")
        self.assertEqual(dup["status"], "PROTOCOL_ERROR")
        self.assertFalse(dup["exact_token_timing"])
        self.assertTrue(any("duplicate usage" in e for e in dup["turns"][0]["errors"]))
        self.assertFalse(we.summarize_concurrency([dup], 1)["all_passed_400_in_10s"])

    def test_long_receipt_missing_or_tampered_and_plan_target_mismatch(self):
        case = we.build_case("math", stream=0, long_target=1_000)
        control = we.run_case(we.mock_case_transport(case, session_id="ok"),
                              case, session_id="ok")
        self.assertEqual(control["status"], "PASS", control)
        self.assertTrue(control["exact_token_timing"])

        c = copy.deepcopy(case)
        c["long"] = None
        tr = we.mock_case_transport(c, session_id="no-rec")
        raw = tr.raws["no-rec"][0]
        usage = next(obj["usage"] for _, obj in raw.events
                     if isinstance(obj, dict) and isinstance(obj.get("usage"), dict))
        usage["prompt_tokens"] = 7
        usage["total_tokens"] = 7 + usage["completion_tokens"]
        res = we.run_case(tr, c, session_id="no-rec")
        self.assertNotEqual(res["status"], "PASS")
        self.assertFalse(res["prompt_tokens_match"])
        self.assertFalse(res["exact_token_timing"])
        self.assertIsNone(res["session_metrics"])

        for label, mutate in (
            ("target", lambda rec: rec.__setitem__("target", 999)),
            ("positions", lambda rec: rec.__setitem__("positions", 1_001)),
            ("history", lambda rec: rec.__setitem__("history_tokens", rec["history_tokens"] + 1)),
            ("task", lambda rec: rec.__setitem__("task_tokens", rec["task_tokens"] + 1)),
            ("remaining", lambda rec: rec.__setitem__("remaining", rec["remaining"] + 1)),
            ("fits", lambda rec: rec.__setitem__("fits", not rec["fits"])),
            ("stream", lambda rec: rec.__setitem__("stream", 1)),
            ("tools", lambda rec: rec.__setitem__("tools", not rec["tools"])),
        ):
            with self.subTest(tamper=label):
                c2 = copy.deepcopy(case)
                mutate(c2["long"])
                r = we.run_case(we.mock_case_transport(c2, session_id=label),
                                c2, session_id=label)
                self.assertNotEqual(r["status"], "PASS")
                self.assertFalse(r["prompt_tokens_match"])
                self.assertFalse(r["exact_token_timing"])

        plan = we.build_plan(workloads=("math",), ss=(), solo=True, scale=False,
                             long_target=1_000)
        plan["solo"][0]["case"] = we.build_case("math", stream=0, variant=0,
                                                long_target=1_500)
        run = we.run_plan(we.build_mock_transport(plan), plan, model="m")
        mismatch = run["solo"]["math"]
        self.assertNotEqual(mismatch["status"], "PASS")
        self.assertFalse(mismatch["prompt_tokens_match"])
        self.assertFalse(mismatch["exact_token_timing"])
        report = we.build_report(plan, run, model="m", mock=True)
        self.assertFalse(report["all_pass"])
        self.assertTrue(report.get("plan_receipt_errors"))

        # Missing plan receipt also blocks report qualification.
        missing_plan = we.build_plan(workloads=("math",), ss=(), solo=True, scale=False,
                                     long_target=1_000)
        missing_plan["solo"][0]["case"]["long"] = None
        missing_run = we.run_plan(we.build_mock_transport(missing_plan), missing_plan, model="m")
        missing_report = we.build_report(missing_plan, missing_run, model="m", mock=True)
        self.assertFalse(missing_report["all_pass"])
        self.assertTrue(missing_report.get("plan_receipt_errors"))

    def test_dangling_think_prefix_is_preserved_rejected_and_digest_changes(self):
        split = we.ThinkSplitter()
        out = split.feed("answer<thi") + split.finish()
        self.assertEqual("".join(t for c, t in out if c == "visible"), "answer<thi")
        self.assertTrue(split.dangling_tag_prefix)
        split2 = we.ThinkSplitter()
        out2 = split2.feed("<th") + split2.feed("is is not a tag") + split2.finish()
        self.assertEqual("".join(t for c, t in out2 if c == "visible"), "<this is not a tag")
        self.assertFalse(split2.dangling_tag_prefix)

        for wid in we.WORKLOAD_IDS:
            with self.subTest(wid=wid):
                case = we.build_case(wid, stream=0)
                base_vis = case["turns"][0]["canonical"]["visible"]
                base_sha = hashlib.sha256(base_vis.encode()).hexdigest()[:16]
                vis = base_vis + "<thi"
                mut = we.run_case(
                    we.mock_case_transport(case, session_id="mut", turn_overrides={0: {"visible": vis}}),
                    case, session_id="mut")
                self.assertNotEqual(mut["status"], "PASS")
                self.assertFalse(mut["exact_token_timing"])
                self.assertTrue(any("dangling" in e for e in mut["turns"][0]["errors"]))
                self.assertNotEqual(mut["turns"][0]["visible_sha256"], base_sha)

    def test_edit_workloads_require_exact_fences(self):
        cases = (
            ("multi_hunk_edits", "python", ("rust", "json")),
            ("repetitive_edits_isolated", "rust", ("python", "json")),
        )
        for wid, label, wrong_labels in cases:
            with self.subTest(wid=wid):
                case = we.build_case(wid, stream=0)
                visible = case["turns"][0]["canonical"]["visible"]
                self.assertEqual(
                    we.run_case(we.mock_case_transport(case, session_id="ok"),
                                case, session_id="ok")["status"], "PASS")
                raw = we.extract_code(visible)
                for name, text in (
                    ("missing", raw),
                    ("unlabeled", "```\n" + raw + "\n```"),
                    ("wrong-1", "```" + wrong_labels[0] + "\n" + raw + "\n```"),
                    ("wrong-2", "```" + wrong_labels[1] + "\n" + raw + "\n```"),
                    ("surrounding", "note\n" + visible + "\nmore"),
                ):
                    with self.subTest(reason=name):
                        r = we.run_case(
                            we.mock_case_transport(case, session_id=name,
                                                   turn_overrides={0: {"visible": text}}),
                            case, session_id=name)
                        self.assertNotEqual(r["status"], "PASS")
                        self.assertFalse(r["exact_token_timing"])
                self.assertEqual(we.extract_code(visible, label), raw)

    def test_boundary_tick_at_stream_end_has_one_half_open_count(self):
        case = we.build_case("long_reasoning", stream=0)
        visible = case["turns"][0]["canonical"]["visible"]
        ticks = [1_000_000_000 + i * 25_000_000 for i in range(401)]
        end = ticks[-1]
        prompt = case["prompt_tokens"]
        cid = we.new_completion_id()
        env = {"id": cid, "object": we.V3D_CHUNK_OBJECT,
               "created": 1_700_000_000, "model": "mock-model"}
        content_obj = {**env, "choices": [{"index": 0, "delta": {"content": visible},
                                    "finish_reason": None}],
                       "token_ticks": [{"tick_ns": t, "channel": "visible"} for t in ticks]}
        raw = we.RawStream(
            offer_ns=0, start_ns=0, end_ns=end, status=200, headers={}, error=None,
            events=[
                (end, content_obj),
                (end, {**env, "choices": [{"index": 0, "delta": {}, "finish_reason": "stop"}]}),
                (end, {**env, "choices": [], "usage": {
                    "prompt_tokens": prompt, "completion_tokens": 401,
                    "total_tokens": prompt + 401,
                    "prompt_tokens_details": {"cached_tokens": 0},
                    "completion_tokens_details": {"reasoning_tokens": 0}}}),
                (end, we.DONE),
            ])
        res = we.run_case(we.ScriptedTransport({"edge": [raw]}), case, session_id="edge")
        self.assertEqual(res["status"], "PASS", res)
        self.assertEqual(res["turns"][0]["errors"], [])
        self.assertTrue(res["exact_token_timing"])
        turn = res["turns"][0]
        diag = turn["diagnostic_token_timing"]
        self.assertEqual(turn["exact_token_ticks"], 400)
        self.assertEqual(diag["exact_token_ticks"], 400)
        self.assertEqual(res["session_metrics"]["exact_token_ticks"], 400)
        self.assertEqual(res["session_metrics_diagnostic"]["exact_token_ticks"], 400)
        summary = we.session_summary(res)
        self.assertEqual(summary["exact_token_ticks"], 400)
        self.assertEqual(we.compact_result(res)["turns"][0]["exact_token_ticks"], 400)
        self.assertTrue(turn["rolling_10s"]["passed_400"])
        self.assertEqual(turn["rolling_10s"]["worst_10s_tokens"], 400)
        self.assertEqual(turn["usage"]["completion_tokens"], 401)
