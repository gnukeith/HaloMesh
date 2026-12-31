#!/usr/bin/env python3
"""Unit and real-trace integration tests for delivery_analyzer.py (stdlib only)."""

from __future__ import annotations

import contextlib
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import delivery_analyzer as da  # noqa: E402

STUDY_DIR = Path(os.environ.get("HALO13_STUDY_DIR", str(Path.home() / "Projects" / "HaloMesh-DSpine-study-20261228")))
WAVE3_DIR = STUDY_DIR / "research128" / "hw-runs" / "cluster-ab-wave3-v4b-20261230"
WAVE3_MAX3 = WAVE3_DIR / "cand-c-v4b-v3c-logs" / "fw1-trace.jsonl"
WAVE3_MAX8 = WAVE3_DIR / "cand-c-v4b-max8-logs" / "fw1-trace.jsonl"
WAVE3_STOCK = WAVE3_DIR / "stock-b8-steady-logs" / "fw1-trace.jsonl"
WAVE3_MAX3_JSON = WAVE3_DIR / "cand-c-v4b-steady-max3.json"
WAVE3_MAX8_JSON = WAVE3_DIR / "cand-c-v4b-steady-max8.json"
OBSERVED_DIR = Path(os.environ.get("HALO13_OBSERVED_DIR", "/tmp/hm-delivery-study.CoKUaGGX/repro-v2/spell1"))
OBSERVED_19 = OBSERVED_DIR / "observed-19.jsonl"
OBSERVED_20 = OBSERVED_DIR / "observed-20.jsonl"

# Per-case first differing token indices from the a40 report table (zero based),
# reproduced by joining trace rows to wave3 stream_results via the client text
# digest and pairing by exact prompt_token_ids within each case.
EXPECTED_BY_CASE = {
    "prose_steady_s2": [49, 54],
    "prose_steady_s4": [20, 20, 20, 31],
    "prose_steady_s8": [20, 20, 20, 20, 20, 20, 90, 222],
    "edit_steady_s2": [37, 42],
    "edit_steady_s4": [41, 66, 67, 102],
    "edit_steady_s8": [41, 55, 73, 105, 144, 144, 156, 355],
}


def write_jsonl(path: Path, events: list[dict]) -> None:
    path.write_text("\n".join(json.dumps(e) for e in events) + "\n")


def make_stream_start(stream_id: str, enqueued_ns: int, prompt_tokens: int = 10, arrival_ns=None) -> dict:
    ev = {
        "type": "stream_start",
        "stream_id": stream_id,
        "arm": "synthetic",
        "enqueued_ns": enqueued_ns,
        "prompt_tokens": prompt_tokens,
    }
    if arrival_ns is not None:
        ev["arrival_ns"] = arrival_ns
    return ev


def make_tokens(stream_id: str, start_ns: int, count: int, period_ns: int) -> list[dict]:
    return [
        {"type": "token", "stream_id": stream_id, "t_ns": start_ns + i * period_ns, "committed": True}
        for i in range(count)
    ]


class TestMathHelpers(unittest.TestCase):
    def test_nearest_rank_percentile(self):
        self.assertIsNone(da.nearest_rank_percentile([], 50))
        vals = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]
        self.assertEqual(da.nearest_rank_percentile(vals, 50), 5)
        self.assertEqual(da.nearest_rank_percentile(vals, 95), 10)
        self.assertEqual(da.nearest_rank_percentile(vals, 99), 10)
        self.assertEqual(da.nearest_rank_percentile([7], 99), 7)

    def test_itl_stats_ms(self):
        stats = da.itl_stats_ms([1_000_000, 2_000_000, 3_000_000, 4_000_000])
        self.assertEqual(stats["n"], 4)
        self.assertEqual(stats["p50_ms"], 2.0)
        self.assertEqual(stats["p99_ms"], 4.0)
        self.assertEqual(stats["max_ms"], 4.0)

    def test_rolling_window_min_exact_steady(self):
        # 300 tokens at 100 ms cadence (t = 0 .. 29.9 s); every 10 s window has 100.
        ts = [i * 100_000_000 for i in range(300)]
        win = da.rolling_window_min(ts, ts[0], ts[-1], da.WINDOW_NS)
        self.assertIsNotNone(win)
        self.assertEqual(win["tokens"], 100)
        self.assertAlmostEqual(win["tok_s"], 10.0)
        self.assertGreaterEqual(win["start_ns"], ts[0])
        self.assertLessEqual(win["end_ns"], ts[-1])

    def test_rolling_window_min_bursty(self):
        # 50 tokens in [0, 5 s), 50 tokens in [10 s, 15 s): every 10 s window <= 50.
        ts = [i * 100_000_000 for i in range(50)]
        ts += [10_000_000_000 + i * 100_000_000 for i in range(50)]
        win = da.rolling_window_min(ts, ts[0], ts[-1], da.WINDOW_NS)
        self.assertIsNotNone(win)
        self.assertEqual(win["tokens"], 50)
        self.assertEqual(win["tok_s"], 5.0)

    def test_rolling_window_min_ineligible(self):
        ts = [0, 1_000_000_000, 9_000_000_000]
        self.assertIsNone(da.rolling_window_min(ts, ts[0], ts[-1], da.WINDOW_NS))


class TestCanonicalTrace(unittest.TestCase):
    def test_canonical_roundtrip_and_exact_metrics(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "trace.jsonl"
            events = [
                {"schema": "delivery-trace/1", "type": "run_start", "run_id": "r1", "arm": "synthetic",
                 "controls": {"suffix_store": {"state": "pinned", "pinned": True}}},
                make_stream_start("s1", enqueued_ns=1_000_000_000, arrival_ns=900_000_000),
            ]
            # 20 committed tokens, 50 ms apart, starting 200 ms after enqueue;
            # one non-committed draft event must be ignored.
            events += make_tokens("s1", start_ns=1_200_000_000, count=20, period_ns=50_000_000)
            events.append({"type": "token", "stream_id": "s1", "t_ns": 1_250_000_000, "committed": False})
            events.append({"type": "stream_end", "stream_id": "s1", "done_ns": 2_200_000_000,
                           "eof_ns": 2_210_000_000, "completion_tokens": 20, "finish_reason": "stop"})
            write_jsonl(path, events)
            runs = da.load_canonical(path)
            self.assertEqual(len(runs), 1)
            run = runs[0]
            self.assertEqual(run["run_id"], "r1")
            self.assertEqual(run["controls"]["suffix_store"]["state"], "pinned")
            s = run["streams"][0]
            self.assertEqual(s["completion_tokens"], 20)
            self.assertAlmostEqual(s["queued_ttft_ms"], 200.0, places=6)
            self.assertEqual(s["queued_ttft_basis"], "enqueue_to_first_token")
            self.assertAlmostEqual(s["arrival_to_first_token_ms"], 300.0, places=6)
            # (20 - 1) tokens over 19 * 50 ms = 20 tok/s exactly.
            self.assertAlmostEqual(s["decode_tok_s"], 20.0, places=6)
            self.assertEqual(s["decode_rate_basis"], "token_timestamps")
            self.assertEqual(s["itl_ms"]["n"], 19)
            self.assertAlmostEqual(s["itl_ms"]["p99_ms"], 50.0, places=6)
            # 950 ms active span < 10 s -> no eligible rolling window.
            self.assertEqual(s["rolling_10s"]["evidence"], "exact")
            self.assertFalse(s["rolling_10s"]["eligible"])
            self.assertIn("rolling_10s_committed_window", s["missing"])
            self.assertAlmostEqual(s["avg_tok_s"], 20 / 1.21, places=6)
            self.assertEqual(run["aggregate_basis"], "enqueue_to_eof_span")
            self.assertEqual(run["milestones"]["overall"], "floor20")

    def test_full_milestone_8_streams(self):
        # 8 streams x 500 tokens at 45 tok/s (period 1e9/45 ns) -> decode span
        # 499/45 s = 11.089 s, every 10 s window has 450 tokens >= 400.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "full.jsonl"
            events = [{"type": "run_start", "run_id": "full8", "arm": "synthetic"}]
            period = 1_000_000_000 / 45.0
            base = 5_000_000_000
            for k in range(8):
                sid = f"s{k}"
                events.append(make_stream_start(sid, enqueued_ns=base))
                times = [int(round(base + 100_000_000 + i * period)) for i in range(500)]
                events += [{"type": "token", "stream_id": sid, "t_ns": t, "committed": True} for t in times]
                events.append({"type": "stream_end", "stream_id": sid, "eof_ns": times[-1] + 1_000_000,
                               "completion_tokens": 500, "finish_reason": "length"})
            write_jsonl(path, events)
            run = da.load_canonical(path)[0]
            self.assertEqual(run["stream_count"], 8)
            for s in run["streams"]:
                self.assertAlmostEqual(s["decode_tok_s"], 45.0, places=3)
                self.assertTrue(s["rolling_10s"]["eligible"])
                self.assertGreaterEqual(s["rolling_10s"]["worst"]["tokens"], 400)
            w = run["worst_active_rolling_10s"]
            self.assertEqual(w["evidence"], "exact")
            self.assertGreaterEqual(w["tokens"], 400)
            self.assertIsNotNone(w["start_ns"])
            self.assertIsNotNone(w["end_ns"])
            self.assertEqual(run["milestones"]["overall"], "full")
            self.assertTrue(run["milestones"]["full_certified"])
            self.assertEqual(run["milestones"]["per_session_target_25"]["status"], "passed")
            self.assertEqual(run["milestones"]["aggregate_40"]["status"], "passed")

    def test_partial_milestones(self):
        # 30 tok/s: per-session target25 passes, aggregate passes, rolling 300 < 400 fails.
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "partial.jsonl"
            events = [{"type": "run_start", "run_id": "p8"}]
            period = 1_000_000_000 / 30.0
            base = 5_000_000_000
            for k in range(8):
                sid = f"s{k}"
                events.append(make_stream_start(sid, enqueued_ns=base))
                times = [int(round(base + 100_000_000 + i * period)) for i in range(500)]
                events += [{"type": "token", "stream_id": sid, "t_ns": t, "committed": True} for t in times]
                events.append({"type": "stream_end", "stream_id": sid, "eof_ns": times[-1],
                               "completion_tokens": 500, "finish_reason": "length"})
            write_jsonl(path, events)
            run = da.load_canonical(path)[0]
            m = run["milestones"]
            self.assertEqual(m["per_session_target_25"]["status"], "passed")
            self.assertEqual(m["aggregate_40"]["status"], "passed")
            self.assertEqual(m["rolling_10s_400_every_stream"]["status"], "failed")
            self.assertEqual(m["overall"], "target25")
            self.assertFalse(m["full_certified"])
            self.assertLess(run["worst_active_rolling_10s"]["tokens"], 400)

    def test_below_floor(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "slow.jsonl"
            events = [{"type": "run_start", "run_id": "slow"}]
            period = 1_000_000_000 / 18.0
            base = 1_000_000_000
            for k in range(4):
                sid = f"s{k}"
                events.append(make_stream_start(sid, enqueued_ns=base))
                times = [int(round(base + 50_000_000 + i * period)) for i in range(400)]
                events += [{"type": "token", "stream_id": sid, "t_ns": t, "committed": True} for t in times]
                events.append({"type": "stream_end", "stream_id": sid, "eof_ns": times[-1],
                               "completion_tokens": 400, "finish_reason": "length"})
            write_jsonl(path, events)
            run = da.load_canonical(path)[0]
            self.assertEqual(run["milestones"]["per_session_floor_20"]["status"], "failed")
            self.assertEqual(run["milestones"]["overall"], "below")


class TestObservedAdapter(unittest.TestCase):
    def _synthetic_observed(self) -> dict:
        return {
            "at": "2026-12-31T01:11:46Z",
            "mono": 597171356512722,
            "event": "start",
            "target": "afcf905916fad4c5d1562438c862ba06a68af461",
            "draft": "d5ccbc3d21a242c2a2f09daaf7a39c59e5f3fae9",
            "prompt": 60,
            "limit": 16,
            "kind": "code",
            "lane": 0,
            "request_sha": "aaab6ad7c5e59769ab862685e7f98250da665b51315beb3581eaa2687694fbac",
        }

    def _synthetic_observation(self, completion_tokens=12, first=352384532, eof=676050536) -> dict:
        return {
            "event": "observation",
            "kind": "code",
            "lane": 0,
            "facts": {"correct": True},
            "prompt_tokens": 60,
            "completion_tokens": completion_tokens,
            "cached": 0,
            "reasoning": 0,
            "finish": "stop",
            "first_visible_ns": first,
            "last_visible_ns": 594876383,
            "visible_events": 11,
            "gaps": {"n": 10, "longest_ns": 135055134, "p50_ns": 0},
            "done_ns": 675989892,
            "eof_ns": eof,
            "client_completion_tokens_per_s": completion_tokens * 1e9 / eof,
            "producer_decode_rate": None,
            "exact_token_parity": None,
            "qualifies": False,
        }

    def test_observed_does_not_fabricate(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "observed-19.jsonl"
            write_jsonl(
                path,
                [
                    {"event": "inventory", "rank": 0},
                    self._synthetic_observed(),
                    {"event": "phase", "name": "stream_returned"},
                    self._synthetic_observation(),
                    {"event": "complete", "diagnostic_requests": 1},
                ],
            )
            run = da.load_observed(path)[0]
            self.assertEqual(run["controls"]["suffix_store"]["state"], "unknown")
            s = run["streams"][0]
            self.assertEqual(s["evidence"], "summary-only")
            self.assertEqual(s["completion_tokens"], 12)
            self.assertIsNone(s["itl_ms"])
            self.assertIn("per_token_itl", s["missing"])
            self.assertIn("token_timestamps", s["missing"])
            self.assertIn("enqueue_timestamp", s["missing"])
            self.assertEqual(s["rolling_10s"]["evidence"], "unavailable")
            self.assertIsNone(s["rolling_10s"]["worst"])
            self.assertIsNone(s["rolling_10s"]["threshold_400_passed"])
            self.assertAlmostEqual(s["queued_ttft_ms"], 352.384532, places=6)
            self.assertEqual(s["queued_ttft_basis"], "client_send_to_first_visible")
            # (12 - 1) tokens over (eof - first_visible) ns, flagged as approximate.
            expected_decode = 11 / ((676050536 - 352384532) / 1e9)
            self.assertAlmostEqual(s["decode_tok_s"], expected_decode, places=6)
            self.assertEqual(s["decode_rate_basis"], "client_visible_span_approx")
            self.assertAlmostEqual(s["avg_tok_s"], 12 * 1e9 / 676050536, places=6)
            self.assertAlmostEqual(s["gaps"]["longest_ms"], 135.055134, places=6)
            self.assertEqual(s["gaps"]["n"], 10)
            self.assertEqual(s["extras"]["visible_events"], 11)
            m = run["milestones"]
            self.assertEqual(m["rolling_10s_400_every_stream"]["status"], "unverified")
            self.assertIn(m["overall"], ("floor20", "target25", "below"))
            self.assertFalse(m["full_certified"])

    def test_missing_observation_raises(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "empty.jsonl"
            write_jsonl(path, [{"event": "inventory"}])
            with self.assertRaises(ValueError):
                da.load_observed(path)


class TestWave3Adapter(unittest.TestCase):
    def _write_wave3(self, path: Path, rolling: bool = True) -> None:
        case = {
            "workload": "prose_steady",
            "streams": 2,
            "wall_s": 31.34,
            "total_completion_tokens": 1400,
            "aggregate_tok_s": 44.67,
            "per_stream_tok_s": [23.03, 24.93],
            "slowest_stream_tok_s": 23.03,
            "median_stream_tok_s": 23.98,
            "max_ttft_ms": 994.52,
            "worst_itl_p99_ms": 221.66,
            "worst_max_gap_ms": 304.72,
            "stream_results": [
                {
                    "status": 200, "prompt_tokens": 83, "cached_tokens": 0, "completion_tokens": 700,
                    "sse_chunks": 696, "finish_reason": "length", "ttft_ms": 994.52, "total_ms": 31340.11,
                    "decode_s": 30.3456, "decode_tok_s": 23.03, "prefill_tok_s": 83.5,
                    "itl_p50_ms": 0.02, "itl_p95_ms": 124.84, "itl_p99_ms": 221.66, "max_gap_ms": 304.72,
                    "text_sha256": "a" * 64, "t_start_ns": 1_000_000_000_000, "t_end_ns": 1_031_340_000_000,
                    "first_sse_rel_ms": 994.52,
                },
                {
                    "status": 200, "prompt_tokens": 83, "cached_tokens": 0, "completion_tokens": 700,
                    "sse_chunks": 696, "finish_reason": "length", "ttft_ms": 1000.0, "total_ms": 31340.11,
                    "decode_s": 30.3456, "decode_tok_s": 24.93, "prefill_tok_s": 83.0,
                    "itl_p50_ms": 0.02, "itl_p95_ms": 120.0, "itl_p99_ms": 200.0, "max_gap_ms": 290.0,
                    "text_sha256": "b" * 64, "t_start_ns": 1_000_000_000_000, "t_end_ns": 1_031_340_000_000,
                    "first_sse_rel_ms": 1000.0,
                },
            ],
        }
        if rolling:
            case["rolling_10s"] = [
                {"eligible_10s": True, "duration_s": 30.34, "worst_10s_tokens": 190,
                 "worst_10s_tok_s": 19.0, "passed_400": False, "witness_offset_s": 15.252,
                 "max_gap_ms": 304.72},
                {"eligible_10s": True, "duration_s": 30.34, "worst_10s_tokens": 225,
                 "worst_10s_tok_s": 22.5, "passed_400": False, "witness_offset_s": 16.089,
                 "max_gap_ms": 290.0},
            ]
            case["all_passed_400_in_10s"] = False
            case["min_rolling_10s_tok_s"] = 19.0
        data = {"arm": "synthetic-arm", "model": "deepseek-v4.1-flash-1214", "utc": "2026-12-30T00:00:00Z",
                "cases": {"prose_steady_s2": case}}
        path.write_text(json.dumps(data))

    def test_wave3_proxy_scoring(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wave3.json"
            self._write_wave3(path)
            runs = da.load_wave3(path)
            self.assertEqual(len(runs), 1)
            run = runs[0]
            self.assertEqual(run["run_id"], "synthetic-arm/prose_steady_s2")
            self.assertEqual(run["aggregate_basis"], "wall_clock_span")
            self.assertAlmostEqual(run["aggregate_tok_s"], 1400 / 31.34, places=4)
            self.assertEqual(run["reported"]["aggregate_tok_s"], 44.67)
            s0, s1 = run["streams"]
            self.assertEqual(s0["evidence"], "summary-proxy")
            self.assertEqual(s0["decode_tok_s"], 23.03)
            self.assertEqual(s0["decode_rate_basis"], "reported_decode_tok_s")
            self.assertAlmostEqual(s0["queued_ttft_ms"], 994.52, places=6)
            self.assertEqual(s0["rolling_10s"]["evidence"], "proxy")
            self.assertEqual(s0["rolling_10s"]["worst"]["tokens"], 190)
            self.assertFalse(s0["rolling_10s"]["threshold_400_passed"])
            self.assertIn("exact_rolling_10s_committed_window", s0["missing"])
            w = run["worst_active_rolling_10s"]
            self.assertEqual(w["stream_id"], "synthetic-arm/prose_steady_s2/s0")
            self.assertEqual(w["tokens"], 190)
            self.assertEqual(w["evidence"], "proxy")
            self.assertFalse(w["threshold_400_passed"])
            m = run["milestones"]
            self.assertEqual(m["per_session_floor_20"]["status"], "passed")
            self.assertEqual(m["per_session_target_25"]["status"], "failed")
            self.assertEqual(m["aggregate_40"]["status"], "passed")
            self.assertEqual(m["rolling_10s_400_every_stream"]["status"], "failed")
            self.assertEqual(m["overall"], "floor20")
            self.assertFalse(m["full_certified"])

    def test_wave3_without_rolling_marks_unverified(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wave3.json"
            self._write_wave3(path, rolling=False)
            run = da.load_wave3(path)[0]
            self.assertEqual(run["streams"][0]["rolling_10s"]["evidence"], "unavailable")
            self.assertEqual(run["milestones"]["rolling_10s_400_every_stream"]["status"], "unverified")
            self.assertEqual(run["worst_active_rolling_10s"]["evidence"], "unavailable")

    def test_wave3_case_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "wave3.json"
            self._write_wave3(path)
            self.assertEqual(len(da.load_wave3(path, ["prose_steady_s2"])), 1)
            self.assertEqual(len(da.load_wave3(path, ["missing_case"])), 0)


class TestDivergencePairing(unittest.TestCase):
    def _row(self, prompt, tokens, finish="stop", ts=1000, request_id="r", **extra):
        row = {
            "request_id": request_id,
            "ts_ms": ts,
            "finish_reason": finish,
            "prompt_tokens": len(prompt),
            "completion_tokens": len(tokens) if tokens is not None else 0,
            "ttft_ms": 100.0,
            "decode_tok_s": 20.0,
            "prompt_token_ids": prompt,
            "completion_token_ids": tokens,
            "content": "x",
            "reasoning_content": "",
        }
        row.update(extra)
        return row

    def _write(self, path: Path, rows: list[dict]) -> None:
        write_jsonl(path, rows)

    def test_pairing_by_prompt_and_divergence_classes(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            b = Path(tmp) / "b.jsonl"
            self._write(a, [
                self._row([1, 2, 3], [10, 11, 12, 13], ts=1000, request_id="a1"),
                self._row([4, 5], [20, 21], ts=1001, request_id="a2"),
                self._row([6, 7], [30, 31], finish="stop", ts=1002, request_id="a3"),
                self._row([8, 9], None, ts=1003, request_id="a4"),
                self._row([11, 12], [40, 41], ts=1004, request_id="a5"),
            ])
            self._write(b, [
                self._row([4, 5], [20, 21, 22], ts=2001, request_id="b2"),
                self._row([1, 2, 3], [10, 11, 99, 13], ts=2000, request_id="b1"),
                self._row([6, 7], [30, 31], finish="length", ts=2002, request_id="b3"),
                self._row([8, 9], [50, 51], ts=2003, request_id="b4"),
                self._row([11, 12], [40, 41], ts=2004, request_id="b5"),
            ])
            recs = da.pair_fw1({"A": a, "B": b}, "A", "B", workload_id="unit", runtime_tree_sha256="deadbeef")
            self.assertEqual(len(recs), 5)
            by_prompt = {tuple(r["workload"]["prompt_token_ids"]): r for r in recs}

            # Divergent token at index 2.
            r1 = by_prompt[(1, 2, 3)]
            self.assertEqual(r1["schema_version"], "divergence-record/1")
            self.assertEqual(r1["track"], "B")
            self.assertEqual(r1["target"], "spellbreak")
            self.assertEqual(r1["author_thread"], "HALO-13")
            self.assertEqual(r1["comparison"]["first_divergent_index"], 2)
            self.assertFalse(r1["comparison"]["greedy_exact_match"])
            self.assertEqual(r1["comparison"]["divergence"]["class"], "undetermined")
            self.assertEqual(r1["comparison"]["divergence"]["confidence"], "unverified")
            self.assertEqual(r1["comparison"]["divergence"]["token_A"], 12)
            self.assertEqual(r1["comparison"]["divergence"]["token_B"], 99)
            self.assertEqual(r1["comparison"]["parity_verdict"], "failed")
            self.assertEqual(r1["comparison"]["positive_temp"]["verdict"], "not_run")
            self.assertEqual(r1["controls"]["revision"]["runtime_tree_sha256"], "deadbeef")
            self.assertEqual(r1["controls"]["suffix_store"]["state"], "unknown")
            self.assertFalse(r1["controls"]["suffix_store"]["pinned"])
            self.assertTrue(r1["sides"]["A"]["raw_token_ids_retained"])
            self.assertFalse(r1["sides"]["A"]["steps_instrumented"])
            self.assertIsNone(r1["sides"]["A"]["steps"])
            self.assertIn("steps_instrumented", r1["comparison"]["missing_evidence"])
            self.assertIn("verify_row_count", r1["comparison"]["missing_evidence"])
            self.assertIn("kernel_path", r1["comparison"]["missing_evidence"])
            self.assertEqual(r1["extras"]["row_index_0_based"], {"A": 0, "B": 1})
            self.assertEqual(r1["workload"]["prompt_token_count"], 3)
            self.assertEqual(r1["controls"]["draft_state_reset"]["suffix_store"], "not_reset")
            self.assertEqual(r1["controls"]["draft_state_reset"]["template_history"], "not_reset")
            self.assertEqual(r1["controls"]["cache_state"]["prefix_cache"], "cold")
            self.assertEqual(r1["sides"]["A"]["prompt_tokens_consumed"], 3)
            self.assertFalse(r1["sides"]["A"]["truncated_input"])
            self.assertIsNone(r1["sides"]["A"]["answer_key_match"])

            # Length mismatch: first divergent index = min length, shorter truncated.
            r2 = by_prompt[(4, 5)]
            self.assertEqual(r2["comparison"]["first_divergent_index"], 2)
            self.assertTrue(r2["sides"]["A"]["truncated"])
            self.assertFalse(r2["sides"]["B"]["truncated"])
            self.assertFalse(r2["comparison"]["termination_mismatch"])
            self.assertEqual(r2["comparison"]["parity_verdict"], "failed")

            # Termination mismatch with identical tokens.
            r3 = by_prompt[(6, 7)]
            self.assertTrue(r3["comparison"]["termination_mismatch"])
            self.assertIsNone(r3["comparison"]["first_divergent_index"])
            self.assertFalse(r3["comparison"]["greedy_exact_match"])
            self.assertEqual(r3["comparison"]["parity_verdict"], "failed")

            # Missing raw token ids: never infer an index.
            r4 = by_prompt[(8, 9)]
            self.assertIsNone(r4["comparison"]["first_divergent_index"])
            self.assertIsNone(r4["comparison"]["greedy_exact_match"])
            self.assertEqual(r4["comparison"]["parity_verdict"], "incomplete")
            self.assertIn("raw_token_ids", r4["comparison"]["missing_evidence"])
            self.assertFalse(r4["sides"]["A"]["raw_token_ids_retained"])

            # Exact match with identical termination.
            r5 = by_prompt[(11, 12)]
            self.assertTrue(r5["comparison"]["greedy_exact_match"])
            self.assertIsNone(r5["comparison"]["first_divergent_index"])
            self.assertEqual(r5["comparison"]["parity_verdict"], "established")

    def test_pairing_ignores_order_and_handles_repeats(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            b = Path(tmp) / "b.jsonl"
            # Same prompt repeated twice in each arm; pair occurrence-wise.
            self._write(a, [
                self._row([1], [10, 11], request_id="a0"),
                self._row([1], [10, 12], request_id="a1"),
            ])
            self._write(b, [
                self._row([1], [10, 11], request_id="b0"),
                self._row([1], [10, 13], request_id="b1"),
            ])
            recs = da.pair_fw1({"A": a, "B": b}, "A", "B")
            self.assertEqual([r["comparison"]["first_divergent_index"] for r in recs], [None, 1])
            self.assertEqual([r["extras"]["request_id"] for r in recs],
                             [{"A": "a0", "B": "b0"}, {"A": "a1", "B": "b1"}])

    def test_case_digest_join_disambiguates_repeated_prompts(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            b = Path(tmp) / "b.jsonl"
            aj = Path(tmp) / "a.json"
            bj = Path(tmp) / "b.json"
            a_rows = [
                self._row([1], [10, 11], content="c1a", reasoning_content="r"),
                self._row([1], [20, 21], content="c2a", reasoning_content="r"),
            ]
            b_rows = [
                self._row([1], [20, 99], content="c2b", reasoning_content="r"),
                self._row([1], [10, 11], content="c1b", reasoning_content="r"),
            ]
            self._write(a, a_rows)
            self._write(b, b_rows)
            aj.write_text(json.dumps({"cases": {
                "prose_case1": {"stream_results": [{"text_sha256": da.row_text_digest(a_rows[0])}]},
                "edit_case2": {"stream_results": [{"text_sha256": da.row_text_digest(a_rows[1])}]},
            }}))
            bj.write_text(json.dumps({"cases": {
                "edit_case2": {"stream_results": [{"text_sha256": da.row_text_digest(b_rows[0])}]},
                "prose_case1": {"stream_results": [{"text_sha256": da.row_text_digest(b_rows[1])}]},
            }}))
            # Without case join, occurrence pairing pairs A[0] with B[0] (fd 0).
            fallback = da.pair_fw1({"A": a, "B": b}, "A", "B")
            self.assertEqual([r["comparison"]["first_divergent_index"] for r in fallback], [0, 0])
            self.assertEqual(fallback[0]["extras"]["pairing_method"], "prompt_ids_occurrence")
            # With case join, rows pair within their case: case1 is an exact match,
            # case2 diverges at index 1.
            joined = da.pair_fw1({"A": a, "B": b}, "A", "B", case_jsons={"A": aj, "B": bj})
            self.assertEqual([r["comparison"]["first_divergent_index"] for r in joined], [None, 1])
            self.assertEqual(joined[0]["comparison"]["parity_verdict"], "established")
            self.assertEqual(joined[1]["comparison"]["parity_verdict"], "failed")
            self.assertEqual([r["extras"]["case"] for r in joined], ["prose_case1", "edit_case2"])
            self.assertEqual([r["workload"]["kind"] for r in joined], ["prose", "edit"])
            self.assertEqual(joined[0]["extras"]["pairing_method"], "case_digest_join+prompt_ids")

    def test_pairing_slices(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            b = Path(tmp) / "b.jsonl"
            self._write(a, [self._row([1], [10]), self._row([2], [20])])
            self._write(b, [self._row([1], [10]), self._row([2], [20])])
            recs = da.pair_fw1({"A": a, "B": b}, "A", "B", slices={"A": (1, 2), "B": (1, 2)})
            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0]["workload"]["prompt_token_ids"], [2])

    def test_cli_pair_and_run_smoke(self):
        with tempfile.TemporaryDirectory() as tmp:
            a = Path(tmp) / "a.jsonl"
            b = Path(tmp) / "b.jsonl"
            self._write(a, [self._row([1, 2], [10, 11, 12])])
            self._write(b, [self._row([1, 2], [10, 11, 13])])
            out_dir = Path(tmp) / "pairs"
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = da.main([
                    "pair", "--fw1", f"A={a}", "--fw1", f"B={b}", "--base", "A", "--other", "B",
                    "--workload", "smoke", "--out", str(out_dir), "--suffix-store-state", "pinned",
                ])
            self.assertEqual(rc, 0)
            summary = json.loads(buf.getvalue())
            self.assertEqual(summary["pairs"], 1)
            self.assertEqual(summary["diverged"], 1)
            self.assertTrue((out_dir / "index.jsonl").exists())
            rec = json.loads((out_dir / "B-smoke-00.json").read_text())
            self.assertEqual(rec["controls"]["suffix_store"]["state"], "pinned")
            self.assertTrue(rec["controls"]["suffix_store"]["pinned"])
            self.assertEqual(rec["controls"]["draft_state_reset"]["template_history"], "pinned")
            self.assertEqual(rec["controls"]["draft_state_reset"]["suffix_store"], "not_reset")
            self.assertEqual(rec["comparison"]["first_divergent_index"], 2)


@unittest.skipUnless(OBSERVED_19.exists(), "observed-19.jsonl not present on this machine")
class TestRealObserved(unittest.TestCase):
    def test_observed_19_and_20(self):
        for path in (OBSERVED_19, OBSERVED_20):
            run = da.load_observed(path)[0]
            self.assertEqual(run["stream_count"], 1)
            s = run["streams"][0]
            self.assertEqual(s["evidence"], "summary-only")
            self.assertIsNone(s["itl_ms"])
            self.assertEqual(s["rolling_10s"]["evidence"], "unavailable")
            self.assertIsNone(s["rolling_10s"]["threshold_400_passed"])
            self.assertIn("token_timestamps", s["missing"])
            self.assertIn("exact_rolling_10s_committed_window", s["missing"])
            self.assertIn("rolling_10s_committed_window", s["missing"])
            self.assertIsInstance(s["completion_tokens"], int)
            self.assertGreater(s["queued_ttft_ms"], 0)
            self.assertGreater(s["decode_tok_s"], 0)
            self.assertEqual(run["milestones"]["rolling_10s_400_every_stream"]["status"], "unverified")
            self.assertFalse(run["milestones"]["full_certified"])


@unittest.skipUnless(
    WAVE3_MAX3.exists() and WAVE3_MAX8.exists() and WAVE3_STOCK.exists(),
    "wave3 traces not present on this machine",
)
class TestRealWave3(unittest.TestCase):
    def test_fw1_pairing_reproduces_28_divergences(self):
        arms = {"max3": WAVE3_MAX3, "max8": WAVE3_MAX8, "stock": WAVE3_STOCK}
        # Steady rows are the last 28 lines of each trace: max3 rows 22..49
        # (0-based 21:49), max8/stock rows 2..29 (0-based 1:29).
        slices = {"max3": (21, 49), "max8": (1, 29), "stock": (1, 29)}
        recs = da.pair_fw1(
            arms, "max3", "max8", slices=slices, workload_id="wave3-steady",
            runtime_tree_sha256="b24a4a2835eab7e418a16469f0300c4f03e8ebe23c2fc5071c22e7c200b946e3",
            case_jsons={"max3": WAVE3_MAX3_JSON, "max8": WAVE3_MAX8_JSON},
        )
        self.assertEqual(len(recs), 28)
        self.assertEqual(len({r["workload"]["prompt_sha256"] for r in recs}), 16)
        indices = [r["comparison"]["first_divergent_index"] for r in recs]
        self.assertEqual(sum(1 for i in indices if i is not None), 28)
        self.assertEqual(min(indices), 20)
        self.assertEqual(max(indices), 355)
        by_case: dict[str, list[int]] = {}
        for r in recs:
            case = r["extras"]["case"]
            self.assertIsNotNone(case)
            self.assertEqual(r["extras"]["pairing_method"], "case_digest_join+prompt_ids")
            self.assertEqual(r["workload"]["id"], f"wave3-steady:{case}")
            self.assertEqual(r["workload"]["kind"], "prose" if case.startswith("prose") else "edit")
            by_case.setdefault(case, []).append(r["comparison"]["first_divergent_index"])
        self.assertEqual({k: sorted(v) for k, v in by_case.items()}, EXPECTED_BY_CASE)
        for r in recs:
            self.assertEqual(r["schema_version"], "divergence-record/1")
            self.assertEqual(r["track"], "B")
            self.assertEqual(r["target"], "spellbreak")
            self.assertEqual(r["comparison"]["divergence"]["class"], "undetermined")
            self.assertEqual(r["comparison"]["divergence"]["confidence"], "unverified")
            self.assertEqual(r["comparison"]["positive_temp"]["verdict"], "not_run")
            self.assertTrue(r["sides"]["A"]["raw_token_ids_retained"])
            self.assertTrue(r["sides"]["B"]["raw_token_ids_retained"])
            self.assertFalse(r["sides"]["A"]["steps_instrumented"])
            self.assertEqual(r["controls"]["revision"]["runtime_tree_sha256"],
                             "b24a4a2835eab7e418a16469f0300c4f03e8ebe23c2fc5071c22e7c200b946e3")
            self.assertEqual(r["controls"]["suffix_store"]["state"], "unknown")

    def test_fallback_pairing_without_case_jsons_also_diverges(self):
        arms = {"max3": WAVE3_MAX3, "max8": WAVE3_MAX8, "stock": WAVE3_STOCK}
        slices = {"max3": (21, 49), "max8": (1, 29), "stock": (1, 29)}
        recs = da.pair_fw1(arms, "max3", "max8", slices=slices)
        self.assertEqual(len(recs), 28)
        self.assertEqual(sum(1 for r in recs if r["comparison"]["first_divergent_index"] is not None), 28)
        self.assertEqual(recs[0]["extras"]["pairing_method"], "prompt_ids_occurrence")
        self.assertIsNone(recs[0]["extras"]["case"])

    def test_other_arm_pairs_also_diverge(self):
        arms = {"max3": WAVE3_MAX3, "max8": WAVE3_MAX8, "stock": WAVE3_STOCK}
        slices = {"max3": (21, 49), "max8": (1, 29), "stock": (1, 29)}
        for base, other in (("stock", "max3"), ("stock", "max8")):
            recs = da.pair_fw1(arms, base, other, slices=slices)
            self.assertEqual(len(recs), 28)
            self.assertEqual(sum(1 for r in recs if r["comparison"]["first_divergent_index"] is not None), 28)


@unittest.skipUnless(WAVE3_MAX3_JSON.exists() and WAVE3_MAX8_JSON.exists(), "wave3 JSON not present")
class TestRealWave3Delivery(unittest.TestCase):
    def test_rescore_wave3_max3_and_max8(self):
        runs3 = da.load_wave3(WAVE3_MAX3_JSON)
        runs8 = da.load_wave3(WAVE3_MAX8_JSON)
        self.assertEqual(len(runs3), 6)
        self.assertEqual(len(runs8), 6)
        for run in runs3 + runs8:
            self.assertEqual(run["stream_count"], int(run["reported"]["streams"]))
            self.assertEqual(run["streams"][0]["evidence"], "summary-proxy")
            self.assertEqual(run["worst_active_rolling_10s"]["evidence"], "proxy")
            self.assertEqual(run["milestones"]["rolling_10s_400_every_stream"]["status"], "failed")
            self.assertFalse(run["milestones"]["full_certified"])
            self.assertIn(run["milestones"]["per_session_floor_20"]["status"], ("passed", "failed"))
            for s in run["streams"]:
                self.assertIn("exact_rolling_10s_committed_window", s["missing"])
                self.assertIn("token_timestamps", s["missing"])

    def test_real_observed_pair(self):
        # observed-19/20 are single-request code observations at 4-session baseline.
        runs = da.load_observed(OBSERVED_19) + da.load_observed(OBSERVED_20)
        for run in runs:
            self.assertEqual(run["streams"][0]["evidence"], "summary-only")
            self.assertEqual(run["milestones"]["rolling_10s_400_every_stream"]["status"], "unverified")


if __name__ == "__main__":
    unittest.main()
