#!/usr/bin/env python3
"""md1 controller self-test.

Every test here must fail when the behaviour it covers breaks. The suite contains a
negative control, a positive control and one deliberately violating fixture per gate,
so a controller that silently passes everything cannot pass this suite.
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import md1_controller as mc  # noqa: E402
import md1_fixture as fx  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MANIFEST = ROOT / "manifest" / "comparison_manifest.json"
RULES = ROOT / "manifest" / "decision_rules.json"
ARTIFACTS = ROOT / "artifacts"


def load():
    manifest, rules, problems = mc.load_and_verify(MANIFEST, RULES)
    return manifest, rules, problems


class IntegrityTests(unittest.TestCase):
    def test_manifest_and_rules_verify(self):
        _, _, problems = load()
        self.assertEqual(problems, [])

    def test_source_has_no_operational_capability(self):
        self.assertEqual(mc.audit_source([Path(mc.__file__), Path(fx.__file__)]), [])

    def test_manifest_tamper_is_refused(self):
        manifest, rules, _ = load()
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            bad = Path(td) / "m.json"
            body = dict(manifest)
            body["original"]["tree_sha256"] = "0" * 64
            bad.write_text(json.dumps(body, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _, _, problems = mc.load_and_verify(bad, RULES)
        self.assertTrue(any("self_sha256" in p for p in problems), problems)

    def test_rules_tamper_is_refused(self):
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            bad = Path(td) / "r.json"
            rules = json.loads(RULES.read_text(encoding="utf-8"))
            rules["thresholds"]["min_effect_log_ratio"] = 0.0
            bad.write_text(json.dumps(rules, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            _, _, problems = mc.load_and_verify(MANIFEST, bad)
        self.assertTrue(any("decision rules" in p for p in problems), problems)


class TimingPrimitiveTests(unittest.TestCase):
    def test_worst_window_is_closed_left_open_right(self):
        # a token exactly at the left edge counts
        self.assertEqual(mc.worst_window([0, 5], 0, 10, window=10)[0], 2)
        # a token exactly at the right edge does not count
        self.assertEqual(mc.worst_window([0, 10], 0, 20, window=10)[0], 1)

    def test_worst_window_finds_the_minimum(self):
        count, witness = mc.worst_window([0, 1, 2, 100, 101, 102], 0, 110, window=10)
        self.assertEqual(count, 0)
        self.assertEqual(witness, 3)

    def test_rolling_ineligible_when_span_short(self):
        out = mc.rolling_10s([0, 1, 2], 0, mc.WINDOW_NS - 1)
        self.assertFalse(out["eligible_10s"])
        self.assertIsNone(out["passed_400"])

    def test_pct_matches_department_formula(self):
        self.assertEqual(mc.pct([1, 2, 3, 4, 5], 99), 5)
        self.assertEqual(mc.pct([5, 4, 3, 2, 1], 50), 3)
        self.assertIsNone(mc.pct([], 99))


class GateTests(unittest.TestCase):
    def setUp(self):
        self.manifest, self.rules, _ = load()

    def pair(self, profile=None, interruption_ns=mc.DEFAULT_INTERRUPTION_NS, pair=0):
        return mc.evaluate_pair(self.manifest, self.rules, "y12", pair, profile,
                                interruption_ns)

    def test_clean_pair_passes_every_gate(self):
        res = self.pair()
        self.assertEqual(res["status"], "ok", res["problems"])
        for name, ok in res["gates"].items():
            self.assertTrue(ok, name)
        self.assertEqual(res["baseline"]["status"], "ok")
        self.assertEqual(res["candidate"]["status"], "ok")

    def test_shared_history_is_caught(self):
        res = self.pair({"violation": "shared_history"})
        self.assertFalse(res["gates"]["independent_histories"])

    def test_cross_arm_cache_is_caught(self):
        res = self.pair({"violation": "cross_arm_cache"})
        self.assertFalse(res["gates"]["cache_separation"])

    def test_overrun_is_caught(self):
        res = self.pair({"violation": "overrun"})
        self.assertFalse(res["candidate"]["gates"]["within_declared_duration"])

    def test_overrun_into_the_next_arm_is_caught_as_overlap(self):
        res = self.pair({"violation": "overrun"}, pair=1)
        self.assertEqual(res["order"], "BA")
        self.assertFalse(res["gates"]["no_overlap"])
        self.assertFalse(res["gates"]["interruption"])
        self.assertLess(res["observed_interruption_ns"], 0)

    def test_missing_interruption_is_caught(self):
        res = self.pair(interruption_ns=0)
        self.assertFalse(res["gates"]["interruption"])

    def test_short_headroom_is_caught(self):
        res = self.pair({"violation": "short_headroom"})
        self.assertFalse(res["candidate"]["gates"]["headroom"])

    def test_failed_restoration_is_caught(self):
        res = self.pair({"violation": "restore_failed"})
        self.assertFalse(res["candidate"]["gates"]["restoration"])
        self.assertEqual(res["candidate"]["status"], "failed")
        self.assertEqual(res["status"], "invalid")

    def test_censored_stream_is_incomplete(self):
        res = self.pair({"violation": "censored"})
        self.assertEqual(res["candidate"]["status"], "incomplete")
        self.assertEqual(res["status"], "incomplete")

    def test_missing_field_is_incomplete(self):
        res = self.pair({"violation": "missing_field"})
        self.assertFalse(res["candidate"]["gates"]["required_fields"])
        self.assertEqual(res["status"], "incomplete")

    def test_domain_mix_is_incomplete(self):
        res = self.pair({"violation": "domain_mix"})
        self.assertFalse(res["candidate"]["gates"]["single_domain"])
        self.assertEqual(res["status"], "incomplete")

    def test_missing_completion_is_incomplete(self):
        res = self.pair({"violation": "no_completion"})
        self.assertEqual(res["status"], "incomplete")

    def test_severe_slowdown_breaks_the_floor(self):
        res = self.pair({"violation": "stall"})
        self.assertFalse(res["candidate"]["gates"]["floor"])

    def test_identity_mismatch_is_caught(self):
        res = self.pair({"violation": "identity_mismatch"})
        self.assertFalse(res["candidate"]["gates"]["identity"])
        self.assertEqual(res["candidate"]["status"], "invalid")

    def test_baseline_commits_per_step_is_measured_not_assumed(self):
        res = self.pair()
        b = res["b_commits_per_step"]
        self.assertIsNotNone(b)
        self.assertNotEqual(b, 1.0)
        self.assertAlmostEqual(
            b, res["baseline"]["total_commits"] / res["baseline"]["steps"], places=9)

    def test_order_alternates(self):
        self.assertEqual(self.pair(pair=0)["order"], "AB")
        self.assertEqual(self.pair(pair=1)["order"], "BA")


class AccountingTests(unittest.TestCase):
    def setUp(self):
        self.manifest, self.rules, _ = load()
        self.run = fx.make_arm("original", self.manifest["original"]["tree_sha256"], 0,
                               "baseline", 1, 12345, {})

    def test_clean_arm_accounts_exactly_once(self):
        out = mc.analyse_arm(self.run, self.manifest["original"]["tree_sha256"], self.rules)
        self.assertTrue(out["gates"]["token_accounting"], out["problems"])
        self.assertEqual(out["status"], "ok", out["problems"])

    def test_zero_commit_step_is_flagged(self):
        victim = None
        for e in self.run["events"]:
            if e["kind"] == "target_commit":
                victim = e["step"]
                break
        self.run["events"] = [e for e in self.run["events"]
                              if not (e["kind"] == "target_commit" and e["step"] == victim)]
        out = mc.analyse_arm(self.run, self.manifest["original"]["tree_sha256"], self.rules)
        self.assertFalse(out["gates"]["every_step_commits"])

    def test_duplicate_token_is_flagged(self):
        dup = None
        for e in self.run["events"]:
            if e["kind"] == "target_commit":
                dup = dict(e)
                break
        self.run["events"].append(dup)
        out = mc.analyse_arm(self.run, self.manifest["original"]["tree_sha256"], self.rules)
        self.assertFalse(out["gates"]["token_accounting"])

    def test_accept_commit_mismatch_is_flagged(self):
        for e in self.run["events"]:
            if e["kind"] == "accepted_prefix":
                e["accepted"] = int(e["accepted"]) + 1
                break
        out = mc.analyse_arm(self.run, self.manifest["original"]["tree_sha256"], self.rules)
        self.assertFalse(out["gates"]["token_accounting"])

    def test_delivery_commit_mismatch_is_flagged(self):
        for e in self.run["events"]:
            if e["kind"] == "client_receipt":
                e["tokens"] = int(e["tokens"]) + 1
                break
        out = mc.analyse_arm(self.run, self.manifest["original"]["tree_sha256"], self.rules)
        self.assertFalse(out["gates"]["token_accounting"])


class JournalTests(unittest.TestCase):
    def test_absent_journal_is_closed(self):
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            ok, problems, _ = mc.journal_state(Path(td) / "j.jsonl")
        self.assertTrue(ok, problems)
        self.assertEqual(problems, [])

    def test_open_arm_blocks_restart(self):
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            j = Path(td) / "journal.jsonl"
            j.write_text(
                json.dumps({"type": "run_open", "run_id": "x"}) + "\n"
                + json.dumps({"type": "arm_open", "pair": 0, "slot": "baseline"}) + "\n",
                encoding="utf-8")
            ok, problems, _ = mc.journal_state(j)
            self.assertFalse(ok)
            self.assertTrue(any("left open" in p for p in problems), problems)
            manifest, rules, _ = load()
            res = mc.run_comparison(manifest, rules, "y12", Path(td), None,
                                    mc.DEFAULT_INTERRUPTION_NS, negative=True,
                                    run_id="blocked")
            self.assertEqual(res["outcome"], "void")
            self.assertIn("strictly closed", res["reason"])

    def test_open_lease_blocks_restart(self):
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            j = Path(td) / "j.jsonl"
            j.write_text(
                json.dumps({"type": "run_open", "run_id": "x"}) + "\n"
                + json.dumps({"type": "lease_open", "epoch": 3}) + "\n"
                + json.dumps({"type": "run_close", "run_id": "x", "outcome": "no_change"}) + "\n",
                encoding="utf-8")
            ok, problems, _ = mc.journal_state(j)
        self.assertFalse(ok)
        self.assertTrue(any("lease left open" in p for p in problems), problems)

    def test_completed_run_journal_round_trips_as_closed(self):
        manifest, rules, _ = load()
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            mc.run_comparison(manifest, rules, "y12", Path(td), None,
                              mc.DEFAULT_INTERRUPTION_NS, negative=True, pairs=2,
                              run_id="roundtrip")
            journals = sorted(Path(td).rglob("journal.jsonl"))
            self.assertTrue(journals)
            for j in journals:
                ok, problems, n = mc.journal_state(j)
                self.assertTrue(ok, (str(j), problems))
                self.assertGreater(n, 0)

    def test_closed_journal_is_accepted(self):
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            j = Path(td) / "j.jsonl"
            j.write_text(
                json.dumps({"type": "run_open", "run_id": "x"}) + "\n"
                + json.dumps({"type": "lease_open", "epoch": 0}) + "\n"
                + json.dumps({"type": "lease_close", "epoch": 0}) + "\n"
                + json.dumps({"type": "run_close", "run_id": "x", "outcome": "no_change"}) + "\n",
                encoding="utf-8")
            ok, problems, _ = mc.journal_state(j)
        self.assertTrue(ok, problems)


class RunTests(unittest.TestCase):
    def setUp(self):
        self.manifest, self.rules, _ = load()

    def test_negative_control_reports_no_change(self):
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            res = mc.run_comparison(self.manifest, self.rules, "y12", Path(td), None,
                                    mc.DEFAULT_INTERRUPTION_NS, negative=True,
                                    run_id="neg")
        self.assertEqual(res["outcome"], "no_change", res["reason"])
        self.assertEqual(res["usable_pairs"], 10)
        self.assertEqual(res["plan"]["order_balance"], {"AB": 5, "BA": 5})
        self.assertLess(res["noise_band_log_ratio"],
                        self.rules["thresholds"]["max_noise_log_ratio"])

    def test_positive_control_reports_change(self):
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            res = mc.run_full(self.manifest, self.rules, "y12", Path(td),
                              {"base_period_ns": 18_000_000}, run_id="pos")
        self.assertEqual(res["outcome"], "change", res["reason"])
        self.assertEqual(res["direction"], "improvement")
        self.assertEqual(res["usable_pairs"], 10)
        self.assertGreaterEqual(res["pairs_up"],
                                self.rules["thresholds"]["required_agreement_pairs"])

    def test_regression_is_reported_as_change(self):
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            res = mc.run_full(self.manifest, self.rules, "y12", Path(td),
                              {"base_period_ns": 22_000_000}, run_id="reg")
        self.assertEqual(res["outcome"], "change", res["reason"])
        self.assertEqual(res["direction"], "regression")

    def test_incomplete_evidence_is_inconclusive_not_no_change(self):
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            res = mc.run_comparison(self.manifest, self.rules, "y12", Path(td),
                                    {"violation": "censored"},
                                    mc.DEFAULT_INTERRUPTION_NS, run_id="inc")
        self.assertEqual(res["outcome"], "inconclusive", res["reason"])
        self.assertGreater(res["incomplete_pairs"], 0)

    def test_no_speed_claim_is_emitted(self):
        with tempfile.TemporaryDirectory(dir=str(ARTIFACTS)) as td:
            res = mc.run_comparison(self.manifest, self.rules, "y12", Path(td), None,
                                    mc.DEFAULT_INTERRUPTION_NS, negative=True,
                                    run_id="claims")
        self.assertIsNone(res["claims"]["hardware_speed"])
        self.assertFalse(res["claims"]["primary"])
        self.assertEqual(res["claims"]["evidence_level"], "L2")
        for p in res["pairs"]:
            self.assertTrue(p["baseline"]["fixture"])
            self.assertTrue(p["candidate"]["fixture"])
            self.assertFalse(p["baseline"]["primary_history"])

    def test_c13_arm_is_hash_bound(self):
        res = mc.evaluate_pair(self.manifest, self.rules, "c13", 0, None,
                               mc.DEFAULT_INTERRUPTION_NS)
        self.assertEqual(res["status"], "ok", res["problems"])
        self.assertEqual(res["candidate"]["arm"], "c13")

    def test_wrong_packet_tree_is_refused(self):
        run = fx.make_arm("c13", self.manifest["arms"]["y12"]["candidate_tree_sha256"],
                          0, "candidate", 2, 999, {})
        out = mc.analyse_arm(run, self.manifest["arms"]["c13"]["candidate_tree_sha256"],
                             self.rules)
        self.assertFalse(out["gates"]["identity"])
        self.assertEqual(out["status"], "invalid")


if __name__ == "__main__":
    unittest.main(verbosity=2)