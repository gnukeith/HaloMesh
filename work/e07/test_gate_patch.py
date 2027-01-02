#!/usr/bin/env python3
"""E07 check of the proposed gate correction (scratch copy, not applied to e05).

The patched gate must explain the stale index total_size exactly and downgrade
only that finding to advisory. Every other finding, and every unexplained size
residual, must stay blocking.

Run: taskset -c 11 python3 work/e07/test_gate_patch.py
"""
import importlib.util
import json
import sys
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CYCLE = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
sys.path.insert(0, str(CYCLE / "e05"))
import gate as original  # noqa: E402

spec = importlib.util.spec_from_file_location("gate_patched", HERE / "scratch/gate_patched.py")
patched = importlib.util.module_from_spec(spec)
spec.loader.exec_module(patched)

BUNDLES = {p.name: json.loads(p.read_text())
           for p in sorted((CYCLE / "e05/bundles").glob("*.json"))}
TARGET = BUNDLES["target.json"]
STOCK = BUNDLES["stock.json"]


def blocking(result):
    return {f["code"] for f in result["findings"] if f["severity"] == "blocking"}


def all_codes(result):
    return {f["code"] for f in result["findings"]}


class TestPatchedGate(unittest.TestCase):
    def test_native_precision_delta_matches_the_measured_gap(self):
        self.assertEqual(patched.native_precision_delta(set(STOCK["names"])), 0)
        self.assertEqual(patched.native_precision_delta(set(TARGET["names"])), 3718809600)

    def test_pinned_target_becomes_admissible_with_an_exact_explanation(self):
        result = patched.evaluate(TARGET, patched.TRACK)
        self.assertEqual(result["verdict"], "PASS")
        self.assertEqual(blocking(result), set())
        self.assertIn("INDEX_TOTAL_SIZE_STALE", all_codes(result))
        detail = [f["detail"] for f in result["findings"]
                  if f["code"] == "INDEX_TOTAL_SIZE_STALE"][0]
        self.assertIn("3718809600", detail)
        self.assertIn("160 attention projections", detail)

    def test_unexplained_residual_still_blocks(self):
        bundle = json.loads(json.dumps(TARGET))
        bundle["index_metadata"]["total_size"] += 1 << 30
        result = patched.evaluate(bundle, patched.TRACK)
        self.assertIn("INDEX_TOTAL_SIZE_INCONSISTENT", blocking(result))
        self.assertEqual(result["verdict"], "FAIL")

    def test_understated_size_still_blocks(self):
        bundle = json.loads(json.dumps(TARGET))
        bundle["index_metadata"]["total_size"] -= 1 << 30
        result = patched.evaluate(bundle, patched.TRACK)
        self.assertIn("INDEX_TOTAL_SIZE_INCONSISTENT", blocking(result))

    def test_stock_is_still_rejected_on_lineage(self):
        result = patched.evaluate(STOCK, patched.TRACK)
        self.assertEqual(result["verdict"], "FAIL")
        self.assertIn("LINEAGE_MISMATCH", blocking(result))
        self.assertNotIn("INDEX_TOTAL_SIZE_STALE", all_codes(result))

    def test_identity_findings_are_unchanged(self):
        for name, bundle in BUNDLES.items():
            before = original.evaluate(bundle, original.TRACK)
            after = patched.evaluate(bundle, patched.TRACK)
            expected = blocking(before) - {"INDEX_TOTAL_SIZE_INCONSISTENT"}
            self.assertEqual(blocking(after), expected, name)
            self.assertEqual(
                {f["code"] for f in after["findings"] if f["severity"] == "unresolved"},
                {f["code"] for f in before["findings"] if f["severity"] == "unresolved"},
                name)

    def test_only_the_stale_size_blocker_changes_a_verdict(self):
        changed = []
        for name, bundle in BUNDLES.items():
            before = original.evaluate(bundle, original.TRACK)
            after = patched.evaluate(bundle, patched.TRACK)
            if before["verdict"] != after["verdict"]:
                changed.append((name, before["verdict"], after["verdict"]))
        self.assertEqual(changed, [("target.json", "FAIL", "PASS"),
                                   ("target_no_revision.json", "FAIL", "UNRESOLVED")])

    def test_drafters_are_still_rejected(self):
        for name in ("dfly.json", "dspine2.json"):
            result = patched.evaluate(BUNDLES[name], patched.TRACK)
            self.assertEqual(result["verdict"], "FAIL", name)
            self.assertIn("DRAFTER_TARGET_LINEAGE_MISMATCH", blocking(result), name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
