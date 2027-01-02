"""Small, synthetic client and trace fixtures. No model or network required."""
import hashlib
import json
import shutil
from pathlib import Path
import tempfile
import unittest

from delivery_bounds import inspect_archive, overlap, compare_prefixes

SECOND = 10**9


def client(start=0, seconds=25, tokens=550, chunks=4, content="private", **kwargs):
    text = content + "\n---\n"
    values = dict(status=200, t_start_ns=start, t_end_ns=start + seconds * SECOND,
                  ttft_ms=0.0, total_ms=seconds * 1000, decode_s=seconds,
                  prompt_tokens=2, completion_tokens=tokens, cached_tokens=0,
                  sse_chunks=chunks, finish_reason="length", decode_tok_s=round((tokens-1)/seconds, 2),
                  text_sha256=hashlib.sha256(text.encode()).hexdigest(), text_preview=content,
                  itl_p50_ms=1, itl_p95_ms=2, itl_p99_ms=3, max_gap_ms=seconds * 1000)
    return values | kwargs


def trace(who="one", prompt=(1, 2), tokens=550, content="private"):
    return dict(request_id=who, model="test", stream=True, prompt_tokens=len(prompt),
                cached_tokens=0, prompt_token_ids=list(prompt), completion_token_ids=[42]*tokens,
                completion_tokens=tokens, reasoning_tokens=tokens, finish_reason="length",
                sampling=dict(temperature=0, top_p=1, top_k=0, seed=None),
                reasoning_content=content, content="", tool_calls=[])


def group(*rows, duration=25, eligible=True):
    return dict(streams=len(rows), stream_results=list(rows),
                rolling_10s=[dict(eligible_10s=eligible, duration_s=duration) for _ in rows])


class Bounds(unittest.TestCase):
    def test_count_cannot_meet_floor(self):
        actual = overlap(group(client(), client(start=SECOND)))
        self.assertEqual(actual["windows"], 2)
        self.assertEqual(actual["worst_count_upper"], [275, 275])
        self.assertTrue(actual["all_below_floor"])
        self.assertTrue(23.99 * SECOND < actual["common_min_ns"] <= 24 * SECOND)
        self.assertFalse(actual["disjoint"])

    def test_count_is_not_a_pass(self):
        actual = overlap(group(client(tokens=800), client(tokens=799)))
        self.assertEqual(actual["worst_count_upper"], [400, 399])
        self.assertTrue(actual["any_below_floor"])
        self.assertFalse(actual["all_below_floor"])
        self.assertNotIn("pass", actual)

    def test_rate_uses_unrounded_harness_duration(self):
        first = 1_000_000
        elapsed = 14_904_310_000
        rate = round(549 / (elapsed / SECOND), 2)
        row = client(t_end_ns=first+elapsed, total_ms=14905.31, ttft_ms=1.0,
                     decode_s=14.9043, decode_tok_s=rate)
        self.assertEqual(rate, 36.83)
        self.assertNotEqual(rate, round(549 / row["decode_s"], 2))
        self.assertEqual(overlap(group(row, row, duration=14.90))["windows"], 1)

    def test_rounding_does_not_create_extra_window(self):
        result = overlap(group(client(), client(), duration=20))
        self.assertEqual(result["windows"], 1)

    def test_response_tail_does_not_prove_overlap(self):
        result = overlap(group(client(seconds=90), client(seconds=90), eligible=False, duration=9))
        self.assertEqual(result["windows"], 0)
        self.assertFalse(result["any_below_floor"])
        self.assertEqual(result["worst_count_upper"], [None, None])

    def test_short_single_event_and_missing_span(self):
        row = client(tokens=1, chunks=1, t_end_ns=1_241_100, ttft_ms=1.24,
                     total_ms=1.24, decode_s=0.0, decode_tok_s=0.0)
        self.assertEqual(overlap(group(row, row, eligible=False, duration=0))["windows"], 0)
        for bad in (None, float("nan"), -1):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                overlap(group(client(), client(), duration=bad, eligible=False))
        with self.assertRaises(ValueError):
            overlap(group(row | {"decode_tok_s": 1}, row, duration=0, eligible=False))

    def test_disjoint(self):
        result = overlap(group(client(), client(start=26*SECOND)))
        self.assertTrue(result["disjoint"])
        self.assertEqual(result["common_max_ns"], 0)

    def test_multiple_tokens_require_positive_duration_and_rate(self):
        row = client(ttft_ms=25000, decode_s=0, decode_tok_s=0)
        with self.assertRaises(ValueError):
            overlap(group(row, row, duration=0, eligible=False))

    def test_header_only_or_invalid_duration(self):
        for row in (client(chunks=0), client(status=500), client(seconds=18),
                    client(ttft_ms=1000), client(ttft_ms=float("nan"))):
            with self.assertRaises(ValueError):
                overlap(group(client(), row))
        with self.assertRaises(ValueError):
            overlap(group(client(), client()) | {"streams": 4})

    def test_divergence_before_shorter_boundary(self):
        self.assertEqual(compare_prefixes([3, 4, 8], [3, 5]), 1)
        self.assertIsNone(compare_prefixes([3, 4, 8], [3, 4]))
        self.assertEqual(compare_prefixes([8], [3]), 0)


class Archive(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.base = Path(tmp.name)
        root = self.base / "cluster-ab-fake"
        log = root / "one-logs"
        log.mkdir(parents=True)
        self.traces = log / "gateway-trace.jsonl"
        self.client = root / "private-arm.json"
        self.data = dict(model="test", arm="private-arm", cases={
            "concurrent_s2": group(client(), client())
        })
        self.save()
        self.rows = [trace(), trace(who="two", prompt=(1, 9))]
        self.write()

    def save(self):
        self.client.write_text(json.dumps(self.data))

    def write(self):
        self.traces.write_text("".join(json.dumps(t)+"\n" for t in self.rows))

    def test_duplicate_content_counts_but_no_slot_attribution(self):
        result = inspect_archive(self.base)
        self.assertEqual(result["stream_rows"], 2)
        self.assertEqual(result["ambiguous_slots"], 2)
        self.assertEqual(result["reasoning_only_length"], 2)
        self.assertNotIn("private", json.dumps(result))
        self.assertNotIn("token_ids", json.dumps(result))
        self.assertNotIn("request_id", json.dumps(result))

    def test_missing_duplicate_or_wrong_assignment(self):
        for bad in ([], [trace()], [trace(), trace()],
                    [trace(), trace(who="two", content="different")],
                    [trace(), trace(who="two") | {"model": "wrong"}],
                    [trace(), trace(who="two") | {"completion_token_ids": []}],
                    [trace(), trace(who="two") | {"prompt_token_ids": [1]}]):
            self.rows = bad
            self.write()
            with self.assertRaises(ValueError):
                inspect_archive(self.base)

    def test_delayed_cold_arrival_retains_both_clients_without_false_overlap(self):
        self.data["cases"] = {"400k_2stream_cold_arrival": {
            "active_stream": client(),
            "active_rolling_10s": {"eligible_10s": True, "duration_s": 25},
            "cold_arriver": client(start=2*SECOND),
        }}
        self.save()
        result = inspect_archive(self.base)
        self.assertEqual(result["matched"], 2)
        self.assertEqual(result["cases"][0]["workload"], "cold_arrival")
        self.assertEqual(result["cases"][0]["windows"], 0)
        self.assertFalse(result["cases"][0]["any_below_floor"])

    def test_multiple_trace_files_match(self):
        (self.traces.parent / "other-trace.jsonl").write_text(self.traces.read_text())
        with self.assertRaises(ValueError):
            inspect_archive(self.base)

    def test_duplicate_archive_cannot_become_an_independent_replication(self):
        shutil.copytree(self.client.parent, self.base / "cluster-ab-copy")
        with self.assertRaises(ValueError):
            inspect_archive(self.base)

    def test_copied_observations_survive_neither_reordering_nor_renaming(self):
        other = self.base / "cluster-ab-other"
        (other / "one-logs").mkdir(parents=True)
        file = other / "other.json"
        alt = other / "one-logs" / "other-trace.jsonl"
        def save_copy():
            alt.write_text("".join(json.dumps(r, sort_keys=True)+"\n" for r in records))

        records = [r | {"request_id": str(i), "ts_ms": 1}
                   for i, r in enumerate(reversed(self.rows))]
        save_copy()
        file.write_text(json.dumps(self.data, sort_keys=True))
        with self.assertRaisesRegex(ValueError, "duplicate client"):
            inspect_archive(self.base)
        self.data["cases"]["concurrent_s2"] = group(client(start=2), client(start=3))
        file.write_text(json.dumps(self.data))
        records[0].pop("ts_ms")
        save_copy()
        with self.assertRaisesRegex(ValueError, "duplicate trace record"):
            inspect_archive(self.base)
        records[0]["ts_ms"] = 2
        records[0]["request_id"] = "two"
        save_copy()
        with self.assertRaisesRegex(ValueError, "trace identity"):
            inspect_archive(self.base)

    def test_no_text_just_tool_events_cannot_prove_client_timing(self):
        self.data["cases"] = {"concurrent_s2": group(client(content=""), client(content=""))}
        self.save()
        for tools in ([], [{"type": "function"}]):
            self.rows = [trace(who=str(i), content="") | {"tool_calls": tools} for i in range(2)]
            self.write()
            with self.assertRaisesRegex(ValueError, "no trace text"):
                inspect_archive(self.base)

    def test_launch_metadata_is_strict(self):
        f = self.client.parent / "master.log"
        valid = "[arm:one] Staging binaries for ranks (mode=first hip_graphs=1)...\n"
        f.write_text(valid)
        result = inspect_archive(self.base)
        self.assertTrue(result["exploratory"])
        self.assertFalse(result["build_attested"])
        self.assertFalse(result["producer_timestamps_available"])
        self.assertTrue(result["sources"][0]["mode_known"])
        for bad in (valid.replace("first", "first,second"), valid.replace("first", ""),
                    valid + valid.replace("first", "another"), "partial " + valid,
                    valid.replace("hip_graphs=1", "hip_graphs=1 unexpected=1")):
            f.write_text(bad)
            with self.subTest(bad=bad), self.assertRaisesRegex(ValueError, "launch"):
                inspect_archive(self.base)

    def test_duplicate_keys_do_not_erase_evidence(self):
        inputs = [(self.client, '"cases":{},'), (self.traces, '"finish_reason":"stop",')]
        for path, duplicate in inputs:
            original = path.read_text()
            path.write_text("{" + duplicate + original[1:])
            with self.subTest(path=path.name), self.assertRaises(ValueError):
                inspect_archive(self.base)
            path.write_text(original)

    def test_two_files_from_one_trace_are_not_paired(self):
        self.rows = []
        (self.client.parent / "master.log").write_text("[arm:one] Staging binaries (mode=test)\n")
        for batch in range(2):
            clients = []
            for i in range(2):
                tag = str((batch, i))
                clients.append(client(content=tag))
                self.rows.append(trace(who=tag, prompt=(1, i), content=tag))
            self.data["cases"] = {"edit_steady_s2": group(*clients)}
            self.save()
            self.client = self.client.with_name("second.json")
        self.write()
        result = inspect_archive(self.base)
        self.assertEqual(result["matched"], 4)
        self.assertEqual(result["same_size_comparisons"], [])
        self.assertEqual(result["pair_exclusions"]["shared_trace"], 1)

    def test_missing_stream_or_reused_records(self):
        (self.client.parent / "repeated.json").write_text(self.client.read_text())
        with self.assertRaises(ValueError):
            inspect_archive(self.base)

    def test_invalid_telemetry_is_not_a_result(self):
        for patch in ({"sse_chunks": True}, {"cached_tokens": 3}, {"max_gap_ms": float("inf")},
                      {"decode_tok_s": 9999}, {"itl_p50_ms": "secret"}):
            self.data["cases"]["concurrent_s2"] = group(client(**patch), client())
            self.save()
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                inspect_archive(self.base)

    def test_impossible_sampling_and_nonintegral_ids(self):
        for patch in ({"sampling": dict(temperature=False, top_p=1, top_k=0, seed=None)},
                      {"prompt_token_ids": [1.0, 2]}, {"completion_token_ids": [True]*550},
                      {"prompt_token_ids": [1, 2**32]}, {"request_id": False},
                      {"finish_reason": "stop"}):
            self.rows = [trace(), trace(who="two") | patch]
            self.write()
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                inspect_archive(self.base)

    def test_unmatched_log_without_client_file(self):
        orphan = self.base / "cluster-ab-orphan" / "z-logs" / "z-trace.jsonl"
        orphan.parent.mkdir(parents=True)
        orphan.write_text(json.dumps(trace(who="orphan", tokens=8)) + "\n")
        out = inspect_archive(self.base)
        self.assertEqual((out["traces"], out["unmatched"], out["unmatched_eight_tokens"]), (2, 1, 1))

    def test_cross_arm_requires_launch_mode_and_identical_roster(self):
        self.rows = [trace(who=str(i), prompt=(1, i), content=str(i)) for i in range(2)]
        self.data["cases"] = {"prose_steady_s2": group(client(content="0"), client(content="1"))}
        self.save()
        self.write()
        other = self.base / "cluster-ab-other"
        (other / "two-logs").mkdir(parents=True)
        alt = other / "two-logs" / "other-trace.jsonl"
        self.data["cases"]["prose_steady_s2"] = group(
            client(start=28*SECOND, content="0"), client(start=28*SECOND, content="1"))
        (other / "other.json").write_text(json.dumps(self.data))
        for i, row in enumerate(self.rows):
            row["request_id"] = f"second-{i}"
        self.rows[0]["completion_token_ids"][4] = 12
        self.rows[1]["completion_token_ids"][0] = 11
        alt.write_text("".join(json.dumps(t) + "\n" for t in self.rows))
        self.assertFalse(inspect_archive(self.base)["same_size_comparisons"])
        self.assertEqual(inspect_archive(self.base)["pair_exclusions"]["unknown_mode"], 1)
        (other / "master.log").write_text("[arm:two] Staging binaries (mode=first)\n")
        master = self.client.parent / "master.log"
        master.write_text("[arm:one] Staging binaries (mode=second)\n")
        self.assertFalse(inspect_archive(self.base)["same_size_comparisons"])
        master.write_text("[arm:one] Staging binaries (mode=first)\n")
        result = inspect_archive(self.base)
        self.assertEqual(result["same_size_comparisons"][0]["first_differences"], [4, 0])
        self.assertFalse(result["sources"][0]["steady_stream_counts_complete"])
        self.assertEqual(result["sources"][0]["master_sha256"], hashlib.sha256(master.read_bytes()).hexdigest())
        self.assertEqual(result["sources"][0]["mode_label_sha256"], hashlib.sha256(b"first").hexdigest())
        self.assertNotIn("private", json.dumps(result))
        master.write_text("[arm:one] Staging binaries (mode=first/v1)\n")
        with self.assertRaises(ValueError):
            inspect_archive(self.base)
        master.write_text("[arm:one] Staging binaries (mode=first)\n")
        self.rows[1]["prompt_token_ids"][1] = 2
        alt.write_text("".join(json.dumps(t) + "\n" for t in self.rows))
        self.assertFalse(inspect_archive(self.base)["same_size_comparisons"])
        self.assertEqual(inspect_archive(self.base)["pair_exclusions"]["different_roster"], 1)

    def test_duplicate_steady_requires_identical_prompt_and_output(self):
        self.data["cases"] = {}
        self.rows = []
        for count in (2, 4):
            self.data["cases"][f"prose_steady_s{count}"] = group(
                *(client(content=str(i)) for i in range(count)))
            self.rows.extend(trace(who=f"{count}-{i}", prompt=(1, i), content=str(i))
                             for i in range(count))
        self.write()
        self.save()
        out = inspect_archive(self.base)
        self.assertEqual(out["comparisons"][0]["first_differences"], [None, None])
        self.assertEqual(out["ambiguous_slots"], 4)
        self.rows[2]["completion_token_ids"][0] += 1
        self.write()
        with self.assertRaises(ValueError):
            inspect_archive(self.base)

    def test_cross_count_comparison_uses_prompt_ids(self):
        self.data["cases"] = {}
        self.rows = []
        for count in (2, 4):
            clients = []
            for idx in reversed(range(count)):
                content = f"private-{count}-{idx}"
                clients.append(client(content=content))
                r = trace(who=content, prompt=(1, idx), content=content)
                if count == 4 and idx == 1:
                    r["completion_token_ids"][13] = 21
                self.rows.append(r)
            self.data["cases"][f"prose_steady_s{count}"] = group(*clients)
        self.write()
        self.save()
        out = inspect_archive(self.base)
        self.assertEqual(out["comparisons"][0]["first_differences"], [13, None])
        self.assertEqual(out["comparisons"][0]["unpaired_larger"], 2)
        self.assertEqual(out["comparisons"][0]["shared_histories"], 2)
        self.assertEqual(out["comparisons"][0]["unpaired_smaller"], 0)
        self.assertEqual(out["comparisons"][0]["changed_text"], [True, True])
        self.assertEqual(out["comparisons"][0]["changed_channels"], [False, False])
        self.rows[-1]["prompt_token_ids"] = [8, 0]
        self.write()
        with self.assertRaises(ValueError):
            inspect_archive(self.base)

    def test_truncation_and_budget_cannot_be_hidden_by_common_prefix(self):
        self.data["cases"] = {}
        self.rows = []
        for count in (2, 4):
            clients = []
            for idx in range(count):
                tag = f"p{count}-{idx}"
                n = 551 if idx == 0 and count == 4 else 550
                reason = "stop" if idx == 1 and count == 2 else "length"
                clients.append(client(content=tag, tokens=n, finish_reason=reason))
                self.rows.append(trace(who=tag, prompt=(1, idx), content=tag, tokens=n)
                                 | {"finish_reason": reason})
            self.data["cases"][f"prose_steady_s{count}"] = group(*clients)
        self.save()
        self.write()
        pair, = inspect_archive(self.base)["comparisons"]
        self.assertEqual(pair["first_differences"], [None, None])
        self.assertEqual(pair["changed_length"], [True, False])
        self.assertEqual(pair["changed_finish"], [False, True])
        self.assertEqual(pair["changed_incomplete"], [False, True])

    def test_channel_change_with_same_tokens_and_finish(self):
        self.data["cases"] = {}
        self.rows = []
        for count in (2, 4):
            clients = []
            for idx in range(count):
                word = f"answer{idx}"
                row = trace(who=f"{count}-{idx}", content=word, prompt=(2, idx))
                row["finish_reason"] = "stop"
                if idx == 0 and count == 4:
                    row.update(content=word, reasoning_content="", reasoning_tokens=0)
                self.rows.append(row)
                txt = row["reasoning_content"] + "\n---\n" + row["content"]
                clients.append(client(content=word, finish_reason="stop",
                                      text_sha256=hashlib.sha256(txt.encode()).hexdigest()))
            self.data["cases"][f"edit_steady_s{count}"] = group(*clients)
        self.save()
        self.write()
        pair, = inspect_archive(self.base)["comparisons"]
        self.assertEqual(pair["first_differences"], [None, None])
        self.assertEqual(pair["changed_channels"], [True, False])
        self.assertEqual(pair["changed_text"], [True, False])
        self.assertEqual(pair["changed_incomplete"], [False, False])


if __name__ == "__main__":
    unittest.main()
