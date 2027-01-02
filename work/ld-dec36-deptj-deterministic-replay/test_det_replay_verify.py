#!/usr/bin/env python3
import http.server
import json
import math
import os
import random
import sys
import tempfile
import threading
import time
import unittest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import det_replay_verify as drv


def _stable_hash(text: str) -> int:
    h = 2166136261
    for b in text.encode("utf-8"):
        h ^= b
        h = (h * 16777619) & 0xFFFFFFFF
    return h


class MockState:
    def __init__(self, trace_path: str):
        self.lock = threading.Lock()
        self.trace_path = trace_path
        self.mode = "same"
        self.flip_pos = 5
        self.batch_pos = 12
        self.jitter_pos = 4
        self.delay = 0.0
        self.counter = 0
        self.active = 0
        self.bad_schema = False
        self.reject_logprobs = False
        self.weights = [0.5, 0.3, 0.2]
        self.bias_weights = [0.35, 0.45, 0.20]
        self.prompt_counts = {}
        self.use_bias = False
        self.tokens = [10, 11, 12]

    def next_id(self):
        with self.lock:
            self.counter += 1
            return self.counter

    def _choose_weighted(self, weights, rng):
        u = rng.random()
        acc = 0.0
        for tok, w in zip(self.tokens, weights):
            acc += w
            if u < acc:
                return tok
        return self.tokens[-1]

    def make_tokens(self, payload, counter, concurrent, occ):
        prompt = ""
        msgs = payload.get("messages") or []
        if msgs:
            prompt = str(msgs[-1].get("content", ""))
        max_tokens = int(payload.get("max_tokens") or 8)
        seed = payload.get("seed")
        if self.mode == "bias":
            weights = self.bias_weights if self.use_bias else self.weights
            rng_prompt = _stable_hash(prompt)
            rng = random.Random((int(seed) if seed is not None else 0) * 1_000_003 + rng_prompt)
            return [self._choose_weighted(weights, rng) for _ in range(max_tokens)]
        base = 100 + (_stable_hash(prompt) % 97)
        toks = [base + ((i * 37 + (base >> 1)) % 23) for i in range(max_tokens)]
        if self.mode == "flip" and self.flip_pos < len(toks):
            toks[self.flip_pos] += 1
        elif self.mode == "batch" and concurrent and self.batch_pos < len(toks):
            toks[self.batch_pos] += 7
        elif self.mode == "jitter" and occ % 2 == 0 and self.jitter_pos < len(toks):
            toks[self.jitter_pos] += 5
        return toks

    def make_logprobs(self, tokens, payload):
        if not payload.get("logprobs"):
            return None
        top_n = int(payload.get("top_logprobs") or 3)
        out = []
        if self.mode == "bias":
            weights = self.bias_weights if self.use_bias else self.weights
            base_lp = [math.log(w) for w in weights]
            for tok in tokens:
                idx = self.tokens.index(tok) if tok in self.tokens else 0
                pairs = [{"token": str(t), "logprob": lp} for t, lp in zip(self.tokens, base_lp)]
                out.append(
                    {
                        "token": str(tok),
                        "logprob": base_lp[idx],
                        "top_logprobs": pairs[:top_n],
                    }
                )
            return {"content": out}
        for i, tok in enumerate(tokens):
            tops = [
                {"token": str(tok), "logprob": 0.0},
                {"token": str(tok + 1), "logprob": -0.5 - 0.01 * i},
                {"token": str(tok + 2), "logprob": -1.0},
                {"token": str(tok + 3), "logprob": -1.5},
            ]
            out.append(
                {"token": str(tok), "logprob": 0.0, "top_logprobs": tops[:top_n]}
            )
        return {"content": out}


class MockServer:
    def __init__(self, trace_path: str):
        self.state = MockState(trace_path)
        state = self.state

        class Handler(http.server.BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, *args):
                return

            def do_POST(self):
                if self.path != "/v1/chat/completions":
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                length = int(self.headers.get("Content-Length", "0"))
                body = self.rfile.read(length)
                payload = json.loads(body.decode("utf-8"))
                if payload.get("logprobs") and state.reject_logprobs:
                    msg = b'{"error":{"message":"logprobs unsupported"}}'
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(msg)))
                    self.end_headers()
                    self.wfile.write(msg)
                    return
                with state.lock:
                    state.active += 1
                    active_entry = state.active
                if state.delay:
                    time.sleep(state.delay)
                meta = payload.get("metadata") or {}
                streams = int(meta.get("det_replay_streams", 1)) if isinstance(meta, dict) else 1
                with state.lock:
                    concurrent = streams >= 2 or max(active_entry, state.active) >= 2
                cid = state.next_id()
                if state.bad_schema:
                    resp = {"choices": []}
                    self._send_json(200, resp)
                    with state.lock:
                        state.active -= 1
                    return
                msgs = payload.get("messages") or []
                prompt_key = str(msgs[-1].get("content", "")) if msgs else ""
                with state.lock:
                    occ = state.prompt_counts.get(prompt_key, 0) + 1
                    state.prompt_counts[prompt_key] = occ
                toks = state.make_tokens(payload, cid, concurrent, occ)
                content = " ".join(str(t) for t in toks)
                max_tokens = int(payload.get("max_tokens") or 8)
                finish = "length" if len(toks) >= max_tokens else "stop"
                logprobs = state.make_logprobs(toks, payload)
                msg = {"role": "assistant", "content": content, "reasoning_content": ""}
                choice = {
                    "index": 0,
                    "message": msg,
                    "finish_reason": finish,
                }
                if logprobs is not None:
                    choice["logprobs"] = logprobs
                resp = {
                    "id": f"chatcmpl-mock-{cid}",
                    "object": "chat.completion",
                    "model": payload.get("model", "mock"),
                    "choices": [choice],
                    "usage": {
                        "prompt_tokens": 3,
                        "completion_tokens": len(toks),
                        "total_tokens": 3 + len(toks),
                    },
                }
                prompt_preview = prompt_key[:80]
                trace = {
                    "request_id": f"trace-{cid}",
                    "ts_ms": int(time.time() * 1000),
                    "model": payload.get("model", "mock"),
                    "user_id": 1,
                    "stream": False,
                    "finish_reason": finish,
                    "prompt_tokens": 3,
                    "cached_tokens": 0,
                    "completion_tokens": len(toks),
                    "reasoning_tokens": 0,
                    "ttft_ms": 1,
                    "decode_tok_s": 1.0,
                    "has_tools_declared": False,
                    "prompt_token_ids": [1, 2, 3],
                    "completion_token_ids": toks,
                    "prompt_preview": prompt_preview,
                    "reasoning_content": "",
                    "content": content,
                    "tool_calls": [],
                    "messages": msgs,
                    "tools": [],
                    "sampling": {
                        "temperature": payload.get("temperature", 1.0),
                        "top_p": payload.get("top_p", 1.0),
                        "top_k": payload.get("top_k", 0) or 0,
                        "seed": payload.get("seed"),
                    },
                }
                with state.lock:
                    with open(state.trace_path, "a", encoding="utf-8") as f:
                        f.write(json.dumps(trace) + "\n")
                    state.active -= 1
                self._send_json(200, resp)

            def _send_json(self, code, obj):
                raw = json.dumps(obj).encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(raw)))
                self.end_headers()
                self.wfile.write(raw)

        self.server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.server.daemon_threads = True
        self.server.request_queue_size = 128
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.01}, daemon=True
        )
        self.thread.start()
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"

    def close(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=2.0)


class ReplayTestBase(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.dir = self.tmp.name
        self.trace_path = os.path.join(self.dir, "trace.jsonl")
        self.server = MockServer(self.trace_path)
        self.prompts_path = os.path.join(self.dir, "prompts.json")
        self.write_prompts(
            [
                {"id": f"p{i}", "prompt": f"Deterministic prompt number {i}."}
                for i in range(4)
            ]
        )

    def tearDown(self):
        self.server.close()
        self.tmp.cleanup()

    def write_prompts(self, items):
        with open(self.prompts_path, "w", encoding="utf-8") as f:
            json.dump(items, f)

    def base_args(self, test):
        return [
            "--test",
            test,
            "--base-url",
            self.server.url,
            "--prompts-file",
            self.prompts_path,
            "--trace-file",
            self.trace_path,
            "--trace-wait",
            "1.0",
            "--timeout",
            "20",
        ]

    def load_json(self, path):
        with open(path, "r", encoding="utf-8") as f:
            return json.load(f)


class StatsUnitTests(unittest.TestCase):
    def test_gamma_chi_square_known_p(self):
        # chi2=3.8414588 with df=1 gives p ~ 0.05.
        p = drv._gammainc_upper(0.5, 3.8414588 / 2.0)
        self.assertAlmostEqual(p, 0.05, delta=0.001)

    def test_chi_square_identical_and_shifted(self):
        a = {"x": 50, "y": 30, "z": 20}
        self.assertEqual(drv.chi_square_counts(a, dict(a))["p_value"], 1.0)
        b = {"x": 20, "y": 60, "z": 20}
        res = drv.chi_square_counts(a, b)
        self.assertGreater(res["chi2"], 10.0)
        self.assertLess(res["p_value"], 0.01)

    def test_ks_and_tv(self):
        a = {"x": 50, "y": 30, "z": 20}
        self.assertEqual(drv.ks_two_sample(a, dict(a))["D"], 0.0)
        self.assertEqual(drv.ks_two_sample(a, dict(a))["p_value"], 1.0)
        b = {"x": 10, "y": 10, "z": 80}
        self.assertGreater(drv.ks_two_sample(a, b)["D"], 0.2)
        self.assertLess(drv.tv_distance(a, b), 1.0 + 1e-9)
        self.assertAlmostEqual(drv.tv_distance(a, b), drv.tv_distance(b, a))


class TestABTests(ReplayTestBase):
    def test_a_exact_capture_then_divergence_pinpoint(self):
        base_json = os.path.join(self.dir, "a_ref.json")
        out1 = os.path.join(self.dir, "v1.json")
        rc = drv.main(
            self.base_args("a")
            + ["--record", base_json, "--max-tokens", "10", "--json-out", out1]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(self.load_json(out1)["status"], "captured")

        rc = drv.main(
            self.base_args("a")
            + [
                "--baseline",
                base_json,
                "--max-tokens",
                "10",
                "--json-out",
                out1,
            ]
        )
        self.assertEqual(rc, 0)
        v = self.load_json(out1)
        self.assertEqual(v["status"], "pass")
        self.assertEqual(v["bit_exact"], 4)
        self.assertTrue(v["logprobs_available"])

        self.server.state.mode = "flip"
        self.server.state.flip_pos = 5
        out2 = os.path.join(self.dir, "v2.json")
        rc = drv.main(
            self.base_args("a")
            + [
                "--baseline",
                base_json,
                "--candidate-label",
                "cand",
                "--max-tokens",
                "10",
                "--json-out",
                out2,
            ]
        )
        self.assertEqual(rc, 1)
        v = self.load_json(out2)
        self.assertEqual(v["status"], "fail")
        self.assertEqual(len(v["divergences"]), 4)
        d = v["divergences"][0]
        self.assertEqual(d["position"], 5)
        self.assertEqual(d["unit"], "token_id")
        self.assertNotEqual(d["ref_token"], d["cand_token"])
        self.assertEqual(d["ref_top_logprobs"][0]["token"], str(d["ref_token"]))
        self.assertTrue(d["prompt_id"].startswith("p"))

    def test_b_spec_vs_nonspec_rollback_drift(self):
        base_json = os.path.join(self.dir, "b_spec0.json")
        self.server.state.mode = "same"
        rc = drv.main(
            self.base_args("b")
            + [
                "--record",
                base_json,
                "--record-label",
                "spec0",
                "--max-tokens",
                "9",
            ]
        )
        self.assertEqual(rc, 0)

        self.server.state.mode = "flip"
        self.server.state.flip_pos = 3
        out = os.path.join(self.dir, "b_fail.json")
        rc = drv.main(
            self.base_args("b")
            + [
                "--baseline",
                base_json,
                "--candidate-label",
                "spec1",
                "--max-tokens",
                "9",
                "--json-out",
                out,
            ]
        )
        self.assertEqual(rc, 1)
        v = self.load_json(out)
        self.assertEqual(v["status"], "fail")
        self.assertTrue(all(d["position"] == 3 for d in v["divergences"]))

        self.server.state.mode = "same"
        rc = drv.main(
            self.base_args("b")
            + ["--baseline", base_json, "--max-tokens", "9", "--json-out", out]
        )
        self.assertEqual(rc, 0)
        self.assertEqual(self.load_json(out)["status"], "pass")

    def test_logprobs_request_fallback_on_400(self):
        self.server.state.reject_logprobs = True
        base_json = os.path.join(self.dir, "fallback.json")
        out = os.path.join(self.dir, "fallback_out.json")
        rc = drv.main(
            self.base_args("a")
            + [
                "--record",
                base_json,
                "--max-tokens",
                "6",
                "--json-out",
                out,
            ]
        )
        self.assertEqual(rc, 0)
        doc = self.load_json(base_json)
        self.assertIsNone(doc["records"][0]["logprobs"])
        self.assertFalse(doc["records"][0]["params"]["logprobs_requested"])

    def test_schema_validation_error_exit_2(self):
        self.server.state.bad_schema = True
        self.write_prompts([{"id": "p0", "prompt": "one prompt"}])
        rc = drv.main(self.base_args("a") + ["--max-tokens", "4"])
        self.assertEqual(rc, 2)


class TestCTests(ReplayTestBase):
    def test_c_batch_size_drift_with_deterministic_repeats(self):
        self.server.state.mode = "batch"
        self.server.state.batch_pos = 12
        self.server.state.delay = 0.03
        out = os.path.join(self.dir, "c.json")
        rc = drv.main(
            self.base_args("c")
            + [
                "--max-tokens",
                "20",
                "--stream-counts",
                "2,4",
                "--repeats",
                "2",
                "--solo-repeats",
                "2",
                "--json-out",
                out,
            ]
        )
        self.assertEqual(rc, 0)
        v = self.load_json(out)
        self.assertEqual(v["status"], "pass")
        self.assertTrue(v["gates"]["run_to_run_determinism"])
        self.assertFalse(v["gates"]["solo_parity"])
        self.assertEqual(v["diagnosis"], ["deterministic_batch_size_sensitive"])
        self.assertEqual(v["solo_repeat_divergences"], [])
        self.assertEqual(v["same_S_repeat_divergences"], [])
        self.assertGreater(v["solo_parity_divergences_count"], 0)
        self.assertEqual(v["solo_parity_first_divergence_min"], 12)

        rc = drv.main(
            self.base_args("c")
            + [
                "--max-tokens",
                "20",
                "--stream-counts",
                "2,4",
                "--repeats",
                "2",
                "--require-solo-parity",
                "--json-out",
                out,
            ]
        )
        self.assertEqual(rc, 1)

    def test_c_arrival_jitter_run_to_run_breaks(self):
        self.server.state.mode = "jitter"
        self.server.state.jitter_pos = 4
        self.server.state.delay = 0.02
        out = os.path.join(self.dir, "c_jitter.json")
        rc = drv.main(
            self.base_args("c")
            + [
                "--max-tokens",
                "12",
                "--stream-counts",
                "2",
                "--repeats",
                "2",
                "--solo-repeats",
                "1",
                "--json-out",
                out,
            ]
        )
        self.assertEqual(rc, 1)
        v = self.load_json(out)
        self.assertEqual(v["status"], "fail")
        self.assertFalse(v["gates"]["run_to_run_determinism"])
        self.assertIn("concurrent_same_S_run_to_run_nondeterministic", v["diagnosis"])
        self.assertGreater(len(v["same_S_repeat_divergences"]), 0)
        self.assertTrue(
            all(d["position"] == 4 for d in v["same_S_repeat_divergences"])
        )


class TestDTests(ReplayTestBase):
    def d_args(self, samples=300):
        return [
            "--test",
            "d",
            "--base-url",
            self.server.url,
            "--prompts-file",
            self.prompts_path,
            "--trace-file",
            self.trace_path,
            "--trace-wait",
            "1.0",
            "--timeout",
            "20",
            "--samples",
            str(samples),
            "--d-max-tokens",
            "1",
            "--d-prompt-count",
            "1",
            "--temperature",
            "0.7",
            "--top-p",
            "1.0",
            "--seed-base",
            "0",
            "--permutations",
            "80",
            "--top-logprobs",
            "3",
        ]

    def test_d_subtle_bias_detected_and_clean_parity_passes(self):
        self.write_prompts([{"id": "p0", "prompt": "Pick one of three tokens."}])
        self.server.state.mode = "bias"
        self.server.state.use_bias = False
        base_json = os.path.join(self.dir, "d_base.json")
        rc = drv.main(self.d_args() + ["--record", base_json])
        self.assertEqual(rc, 0)

        # Same distribution: must pass (p=1 because same seeds, same weights).
        out_clean = os.path.join(self.dir, "d_clean.json")
        rc = drv.main(self.d_args() + ["--baseline", base_json, "--json-out", out_clean])
        self.assertEqual(rc, 0)
        v_clean = self.load_json(out_clean)
        self.assertEqual(v_clean["status"], "pass")
        self.assertFalse(v_clean["biased"])
        self.assertTrue(v_clean["logprobs_available"])

        # Subtle shift 0.13 mass from token 10 to 11: chi2/TV/KS must fail.
        self.server.state.use_bias = True
        out_bias = os.path.join(self.dir, "d_bias.json")
        rc = drv.main(self.d_args() + ["--baseline", base_json, "--json-out", out_bias])
        self.assertEqual(rc, 1)
        v = self.load_json(out_bias)
        self.assertEqual(v["status"], "fail")
        self.assertTrue(v["biased"])
        first = [t for t in v["tests"] if t["name"] == "first_token"][0]
        self.assertLess(first["chi_square"]["p_value"], v["alpha_bonferroni"])
        self.assertGreater(first["tv"], 0.05)
        self.assertLess(first["ks"]["p_value"], 0.01)
        names = {s["test"] for s in v["significant_tests"]}
        self.assertIn("first_token", names)
        self.assertTrue(v["logprobs_available"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
