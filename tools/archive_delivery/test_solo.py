"""No archives, models or external services needed."""
import json
import tempfile
import unittest
from pathlib import Path

from delivery_bounds import file_digest
from solo_comparison import compare, read_suite
from test_audit import client, trace


class Paired(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        arm = self.root / "cluster-ab-local"
        log = arm / "arm-logs"
        log.mkdir(parents=True)
        self.doc = arm / "solo.json"
        self.trace = log / "arm-trace.jsonl"

    def read(self, obs=None, **fields):
        rows = [trace()] if obs is None else obs
        self.trace.write_text("".join(json.dumps(r) + "\n" for r in rows))
        rate = round((fields.get("completion_tokens", 550) - 1) / 24.9, 2)
        row = client(ttft_ms=100, decode_s=24.9, decode_tok_s=rate, **fields)
        self.doc.write_text(json.dumps(dict(model="test", cases={"400k_cold_solo_greedy": row})))
        self.src = dict(client_sha256=file_digest(self.doc), trace_sha256=file_digest(self.trace))
        return read_suite(self.root, self.src)

    def test_first_difference_and_privacy(self):
        a = self.read()
        changed = trace()
        changed["completion_token_ids"][5] = 30000123
        b = self.read([changed])
        r = compare(a, b)["cold"]
        self.assertEqual(r["first_difference"], 5)
        self.assertFalse(r["same_tokens"])
        self.assertEqual(r["client"][0]["input_per_first_s"], 20)
        self.assertNotIn("30000123", json.dumps(r))
        self.assertNotIn("private", json.dumps(r))

    def test_changed_length_is_not_a_match(self):
        a = self.read()
        b = self.read([trace(tokens=551)], completion_tokens=551)
        r = compare(a, b)["cold"]
        self.assertIsNone(r["first_difference"])
        self.assertFalse(r["same_tokens"])

    def test_no_pair_for_changed_history_or_sampler(self):
        a = self.read()
        with self.assertRaises(ValueError):
            compare(a, self.read([trace(prompt=(2, 1))]))
        for value in (False, 0.5):
            bad = trace()
            bad["sampling"]["temperature"] = value
            with self.assertRaises(ValueError):
                self.read([bad])

    def test_pins_and_join(self):
        self.read()
        self.trace.write_text("")
        with self.assertRaises(ValueError):
            read_suite(self.root, self.src)
        with self.assertRaises(ValueError):
            self.read([trace(), trace("two")])
        with self.assertRaises(ValueError):
            self.read(status=503)

    def test_cached_inputs_are_not_cold(self):
        x = trace()
        x["cached_tokens"] = 1
        with self.assertRaises(ValueError):
            self.read([x], cached_tokens=1)
