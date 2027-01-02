#!/usr/bin/env python3
"""Self-tests and planted-fault negative controls for audit.py."""

from __future__ import annotations

import copy
import hashlib
import os
import re
import sys
import unittest

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import audit  # noqa: E402

INPUTS = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/neurons"


def load_real_files():
    files = {}
    for _fam, rel in audit.RUN_FILES.items():
        path = os.path.join(INPUTS, rel)
        with open(path, "r", encoding="utf-8") as fh:
            files[rel] = fh.read()
    return files


REAL_FILES = load_real_files()
BASE = audit.audit_bundle(REAL_FILES)
REAL_PATHS = {rel: os.path.join(INPUTS, rel) for rel in REAL_FILES}


def codes(bag):
    return {e["code"] for e in bag}


def mutate_text(files, rel, find_sub, transform):
    lines = files[rel].splitlines(True)
    hit = False
    for i, line in enumerate(lines):
        if find_sub in line:
            lines[i] = transform(line)
            hit = True
            break
    if not hit:
        raise AssertionError(f"no line matching {find_sub!r} in {rel}")
    out = dict(files)
    out[rel] = "".join(lines)
    return out


def replace_field(files, rel, find_sub, field, new_value):
    def tx(line):
        pat = re.compile(rf"(?<!\w){re.escape(field)}=([^\s]+)")
        if not pat.search(line):
            raise AssertionError(f"field {field} not in {line!r}")
        return pat.sub(rf"{field}={new_value}", line, count=1)

    return mutate_text(files, rel, find_sub, tx)


def delete_field(files, rel, find_sub, field):
    def tx(line):
        pat = re.compile(rf"(?<!\w){re.escape(field)}=([^\s]+)\s*")
        if not pat.search(line):
            raise AssertionError(f"field {field} not in {line!r}")
        return pat.sub("", line, count=1)

    return mutate_text(files, rel, find_sub, tx)


def audit_files(files):
    return audit.audit_bundle(files)


def find(result, family, **match):
    return audit.find_point(result, family, match)


class RealSummaryTests(unittest.TestCase):
    def test_real_archived_summaries_valid(self):
        self.assertEqual(BASE["errors"], [])
        self.assertTrue(BASE["law"]["pass"])
        counts = {fam: len(r["points"]) for fam, r in BASE["runs"].items()}
        self.assertEqual(
            counts,
            {"w2_v1": 12, "w2_v2": 14, "w2_v3": 14, "w2_v4": 14,
             "bf16_v1": 44, "bf16_v2": 48, "w1_fused_v3": 8},
        )
        self.assertEqual(len(BASE["runs"]["w1_fused_v3"]["special"]), 2)
        self.assertEqual(BASE["bf16_route_overlap"]["mismatches"], [])
        self.assertEqual(BASE["bf16_route_overlap"]["active_matches"], 12)
        self.assertEqual(BASE["bf16_route_overlap"]["overlapping_points"], 12)
        wc = codes(BASE["warnings"])
        for c in (
            "SWEEP_END_PARITY_LABEL_CONFLATES_SPEED_GATE",
            "PARITY_ORACLE_SUBSET_ONLY",
            "PARITY_NO_CANONICAL_ORACLE_IN_RUN",
            "PARITY_WEAK_NO_BUILD_ERR",
            "NOISE_MEAN_MEDIAN_OUTLIER",
            "GATED_TIME_NONMONOTONIC",
            "DEGENERATE_ALL_ZERO",
            "BYTE_SCOPE_WEIGHT_ONLY_OMITS_PARTIAL_REDUCE",
            "EACH_STAGE_COLD_FLUSHED",
            "SHARD_ALLOC_METADATA_OMITTED",
        ):
            self.assertIn(c, wc)
        # Strict pairs exclude v1 (layout control) and W1 (different operator).
        self.assertNotIn("w2_v1", BASE["fastest_strict_by_family"])
        self.assertNotIn("w1_fused_v3", BASE["fastest_strict_by_family"])
        for fam in ("w2_v2", "w2_v3", "w2_v4", "bf16_v1", "bf16_v2"):
            self.assertIn(fam, BASE["fastest_strict_by_family"])

    def test_route_and_byte_reproduction_exact(self):
        for fam in ("w2_v1", "w2_v2", "w2_v3", "w2_v4"):
            run = BASE["runs"][fam]
            self.assertTrue(run["reproduced"])
            for p in run["points"]:
                rep = p["reproduced"]
                self.assertEqual(p["dense_bytes"], rep["dense_bytes"])
                self.assertEqual(p["gated_bytes"], rep["gated_bytes"])
                self.assertEqual(p["M"], rep["M"] if "M" in rep else p["M"])
                self.assertAlmostEqual(p["zero_frac"], rep["zero_frac"], places=6)
                self.assertEqual(rep["entry_c_dist"], {1: 32, 2: 4} if p["M"] == 4 else {1: 10})
                if fam == "w2_v3":
                    self.assertEqual(int(p["fields"]["dense_traffic_bytes"]), rep["dense_traffic_v3"])
                    self.assertEqual(int(p["fields"]["gated_traffic_bytes"]), rep["gated_traffic_v3"])
                if fam == "w2_v4":
                    self.assertEqual(int(p["fields"]["dense_traffic_bytes"]), rep["dense_traffic_v4"])
                    self.assertEqual(int(p["fields"]["gated_traffic_bytes"]), rep["gated_traffic_v4"])
        # v2/v3/v4 gated bytes identical per point (same route populations); v1 matches up to s=.95.
        by_key = {}
        for fam in ("w2_v2", "w2_v3", "w2_v4"):
            for p in BASE["runs"][fam]["points"]:
                by_key.setdefault((p["M"], p["s"]), set()).add(p["gated_bytes"])
        self.assertTrue(all(len(v) == 1 for v in by_key.values()))
        for p in BASE["runs"]["w2_v1"]["points"]:
            self.assertEqual(p["gated_bytes"], BASE["runs"]["w2_v2"]["points"][
                next(i for i, q in enumerate(BASE["runs"]["w2_v2"]["points"])
                     if q["M"] == p["M"] and q["s"] == p["s"])
            ]["gated_bytes"])

    def test_strict_fastest_and_charged_costs(self):
        v2 = BASE["fastest_strict_by_family"]["w2_v2"]
        self.assertEqual((v2["M"], v2["s"]), (4, 0.9))
        self.assertAlmostEqual(v2["speedup_printed"], 3.503, places=3)
        self.assertAlmostEqual(v2["charged_speedup"], 0.8954 / (0.2556 + 0.07113), places=6)
        v3 = BASE["fastest_strict_by_family"]["w2_v3"]
        self.assertEqual((v3["M"], v3["s"]), (1, 0.95))
        self.assertAlmostEqual(v3["charged_speedup"], 3.329, places=3)
        v4 = BASE["fastest_strict_by_family"]["w2_v4"]
        self.assertEqual((v4["M"], v4["s"]), (1, 0.95))
        self.assertAlmostEqual(v4["speedup_printed"], 12.298, places=3)
        self.assertAlmostEqual(v4["charged_speedup"], 10.068, places=3)
        self.assertEqual(BASE["fastest_strict_any_family"]["family"], "w2_v4")
        # v2 s=1.0 degenerate build-dominated case.
        p = find(BASE, "w2_v2", M=4, s=1.0)
        self.assertTrue(p["degenerate"])
        self.assertAlmostEqual(p["speedup_printed"], 71.531, places=3)
        self.assertAlmostEqual(p["charged_speedup"], 10.80, places=1)

    def test_w1_label_conflation_and_parity(self):
        run = BASE["runs"]["w1_fused_v3"]
        self.assertTrue(all(p["parity_ok"] for p in run["points"]))
        self.assertTrue(any(p["verdict"] == "FAIL" and p["parity_ok"] for p in run["points"]))
        self.assertTrue(run["warnings"])
        self.assertIn("SWEEP_END_PARITY_LABEL_CONFLATES_SPEED_GATE", codes(run["warnings"]))
        self.assertTrue(any(w["code"] == "SWEEP_END_PARITY_LABEL_CONFLATES_SPEED_GATE"
                            for w in BASE["warnings"]))
        self.assertEqual(BASE["runs"]["w1_fused_v3"]["special"][0]["fields"]["err_bits_ok"], "1")

    def test_numerical_law_findings(self):
        law = BASE["law"]
        self.assertTrue(law["pass"])
        self.assertEqual(law["decode_4096_mismatches"], {})
        self.assertTrue(law["tree_is_exact_16_8_4_2_1"])
        self.assertTrue(law["v2_layout_roundtrip"])
        self.assertTrue(law["v3_layout_roundtrip"])
        self.assertTrue(law["v4_layout_roundtrip"])
        self.assertTrue(law["w1_layout_roundtrip"])
        self.assertTrue(law["bf16_v1_encode_decode_roundtrip"])
        self.assertTrue(law["bf16_v1_negative_index_ok"])
        self.assertTrue(law["bf16_v2_uint4_indexing"])
        self.assertTrue(law["bf16_v2_row_coverage"])
        self.assertTrue(law["bf16_v2_split_coverage"])
        self.assertFalse(law["bf16_v1_vs_v2_law_example"]["same_law"])
        self.assertEqual(law["bf16_v1_vs_v2_law_example"]["v1_single_chain"], "0x4b800000")
        self.assertEqual(law["bf16_v1_vs_v2_law_example"]["v2_splitk16_tree"], "0x4b800078")
        self.assertTrue(law["published_activation_rounding_example"]["research_vs_published_bf16_differ"])
        g = law["w2_signed_zero_guard"]
        self.assertTrue(g["guard_required"])
        self.assertTrue(g["guards_equal_dense"])
        self.assertEqual(g["dense_bits"], "0x0")
        self.assertEqual(g["naive_no_guard_bits"], "0x80000000")
        self.assertTrue(law["w2_guard_random_equal"])

    def test_manifest_pin_verification(self):
        errs, warns, info = audit.verify_manifest(INPUTS)
        self.assertEqual(errs, [])
        self.assertTrue(info["pin_match"])
        self.assertEqual(info["assigned_verified"], info["assigned_total"])
        self.assertGreaterEqual(info["assigned_verified"], 50)
        with open(os.path.join(INPUTS, "manifest.sha256"), "rb") as fh:
            raw = fh.read()
        self.assertEqual(hashlib.sha256(raw).hexdigest(), audit.PIN_MANIFEST)


class ClaimRejectionTests(unittest.TestCase):
    def assertRejected(self, claim, required_codes):
        ev = audit.evaluate_claim(BASE, claim)
        self.assertFalse(ev["accepted"], ev)
        for c in required_codes:
            self.assertIn(c, ev["reasons"], ev)

    def test_same_run_same_point_allowed(self):
        ev = audit.evaluate_claim(
            BASE,
            {"kind": "compare_points", "run_a": "w2_v2",
             "point_a": {"M": 4, "s": 0.9}, "run_b": "w2_v2",
             "point_b": {"M": 4, "s": 0.9}, "metric": "speedup"},
        )
        self.assertTrue(ev["accepted"])
        self.assertAlmostEqual(ev["detail"]["value"], 3.503, places=3)

    def test_cross_version_absolute_dense_rejected(self):
        self.assertRejected(
            {
                "kind": "compare_points", "run_a": "w2_v3",
                "point_a": {"M": 4, "s": 0.0}, "run_b": "w2_v4",
                "point_b": {"M": 4, "s": 0.0}, "metric": "dense_ms",
            },
            [
                "CROSS_RUN_SHA_MISMATCH",
                "CROSS_RUN_ABSOLUTE_OR_RANK_FORBIDDEN_WITHOUT_SAME_CLOCK_CONTROLS",
                "CLOCK_SCOPE_MISMATCH",
                "TRAFFIC_BYTE_DEFINITION_MISMATCH",
            ],
        )

    def test_cross_version_rank_rejected(self):
        self.assertRejected(
            {
                "kind": "rank_speedup_across_runs", "run_a": "w2_v3",
                "point_a": {"M": 1, "s": 0.95}, "run_b": "w2_v4",
                "point_b": {"M": 1, "s": 0.95}, "metric": "speedup",
            },
            ["CROSS_RUN_SHA_MISMATCH", "DENSE_CONTROL_OR_TRAFFIC_ACCOUNTING_MISMATCH"],
        )

    def test_v3_v4_traffic_byte_swap_rejected(self):
        self.assertRejected(
            {
                "kind": "compare_points", "run_a": "w2_v3",
                "point_a": {"M": 4, "s": 0.9}, "run_b": "w2_v4",
                "point_b": {"M": 4, "s": 0.9}, "metric": "dense_traffic_bytes",
            },
            ["TRAFFIC_BYTE_DEFINITION_MISMATCH"],
        )

    def test_v1_layout_control_rejected(self):
        self.assertRejected(
            {
                "kind": "compare_points", "run_a": "w2_v1",
                "point_a": {"M": 4, "s": 0.9}, "run_b": "w2_v2",
                "point_b": {"M": 4, "s": 0.9}, "metric": "dense_ms",
            },
            ["LAYOUT_OR_DENSE_CONTROL_MISMATCH"],
        )
        self.assertRejected(
            {"kind": "claim_parity_status", "family": "w2_v1",
             "claim": "v1_strict_layout_control"},
            ["LAYOUT_CONTROL_MISMATCH"],
        )

    def test_bf16_law_and_cross_family_rejected(self):
        self.assertRejected(
            {
                "kind": "compare_points", "run_a": "bf16_v1",
                "point_a": {"K": 7552, "T": 4, "s": 0.85, "rho": 0.5},
                "run_b": "bf16_v2", "point_b": {"K": 7552, "T": 4, "s": 0.85, "rho": 0.5},
                "metric": "dense_ms",
            },
            ["NUMERICAL_LAW_MISMATCH", "CLOCK_SCOPE_MISMATCH", "PARITY_DEFINITION_MISMATCH"],
        )
        self.assertRejected(
            {
                "kind": "compare_points", "run_a": "bf16_v1",
                "point_a": {"K": 7552, "T": 4, "s": 0.85, "rho": 0.5},
                "run_b": "w2_v2", "point_b": {"M": 4, "s": 0.85},
                "metric": "dense_ms",
            },
            ["WEIGHT_FORMAT_OR_STACK_MISMATCH"],
        )

    def test_w1_vs_w2_rejected(self):
        self.assertRejected(
            {
                "kind": "compare_points", "run_a": "w1_fused_v3",
                "point_a": {"M": 4, "s": 0.0}, "run_b": "w2_v2",
                "point_b": {"M": 4, "s": 0.0}, "metric": "v2_ms",
            },
            ["DIFFERENT_OPERATOR_W1_VS_W2"],
        )

    def test_w1_parity_misattribution_rejected(self):
        self.assertRejected(
            {"kind": "claim_parity_status", "family": "w1_fused_v3",
             "claim": "w1_parity_failed_numerically"},
            ["MISATTRIBUTED_PARITY_LABEL_W1_SWEEP_END_PARITY_FAIL_IS_SPEED_GATE"],
        )

    def test_omitted_build_cost_rejected(self):
        self.assertRejected(
            {"kind": "claim_full_path_speedup", "family": "w2_v2",
             "point": {"M": 4, "s": 0.9}, "claimed_speedup": 3.503},
            ["OMITTED_RECURRING_BUILD_COST",
             "CLAIMED_SPEEDUP_OMITS_OR_MISSTATES_CHARGED_COST"],
        )
        self.assertRejected(
            {"kind": "claim_full_path_speedup", "family": "w2_v4",
             "point": {"M": 1, "s": 0.95}, "claimed_speedup": 12.298},
            ["OMITTED_RECURRING_BUILD_COST",
             "CLAIMED_SPEEDUP_OMITS_OR_MISSTATES_CHARGED_COST"],
        )
        ev = audit.evaluate_claim(
            BASE,
            {"kind": "claim_full_path_speedup", "family": "bf16_v2",
             "point": {"K": 7552, "T": 1, "s": 0.9, "rho": 0.5}, "claimed_speedup": 3.022},
        )
        self.assertTrue(ev["accepted"], ev)

    def test_degenerate_zero_work_claim_rejected(self):
        self.assertRejected(
            {"kind": "claim_degenerate_speedup", "family": "w2_v2",
             "point": {"M": 4, "s": 1.0}},
            ["DEGENERATE_ALL_ZERO_NO_WEIGHT_READS", "GATED_TIMING_EXCLUDES_BUILD_MS"],
        )

    def test_parity_oracle_claims_rejected(self):
        self.assertRejected(
            {"kind": "claim_parity_status", "family": "w2_v2",
             "claim": "v2_canonical_oracle_verified_in_run"},
            ["PARITY_NO_CANONICAL_ORACLE_IN_RUN"],
        )
        self.assertRejected(
            {"kind": "claim_parity_status", "family": "bf16_v1",
             "claim": "bf16_v1_v2_same_law"},
            ["NUMERICAL_LAW_MISMATCH"],
        )
        ev = audit.evaluate_claim(
            BASE,
            {"kind": "claim_parity_status", "family": "w2_v2",
             "claim": "w2_v2_canonical_law_identical_to_v3_v4", "rank": False},
        )
        self.assertTrue(ev["accepted"], ev)
        self.assertRejected(
            {"kind": "claim_parity_status", "family": "w2_v2",
             "claim": "w2_v2_canonical_law_identical_to_v3_v4", "rank": True},
            ["SAME_W2_LAW_BUT_NOT_CROSS_RUN_RANKABLE"],
        )

    def test_byte_scope_omission_rejected(self):
        p = find(BASE, "bf16_v2", K=7552, T=1, s=0.9, rho=0.5)
        full_pct = p["full_logical_byte_reduction_pct"]
        weight_pct = p["weight_only_byte_reduction_pct"]
        self.assertNotAlmostEqual(full_pct, weight_pct, places=2)
        self.assertRejected(
            {"kind": "claim_byte_reduction", "family": "bf16_v2",
             "point": {"K": 7552, "T": 1, "s": 0.9, "rho": 0.5},
             "basis": "weight", "label": "full_path", "claimed_pct": weight_pct},
            ["OMITTED_PARTIAL_REDUCE_AND_OUTPUT_BYTES", "BYTE_REDUCTION_MISMATCH"],
        )
        ev = audit.evaluate_claim(
            BASE,
            {"kind": "claim_byte_reduction", "family": "bf16_v2",
             "point": {"K": 7552, "T": 1, "s": 0.9, "rho": 0.5},
             "basis": "full", "label": "full_path", "claimed_pct": full_pct},
        )
        self.assertTrue(ev["accepted"], ev)
        self.assertRejected(
            {"kind": "claim_byte_reduction", "family": "bf16_v2",
             "point": {"K": 7552, "T": 1, "s": 0.9, "rho": 0.5},
             "basis": "weight", "label": "full_path", "claimed_pct": 50.0},
            ["OMITTED_PARTIAL_REDUCE_AND_OUTPUT_BYTES", "BYTE_REDUCTION_MISMATCH"],
        )
        self.assertRejected(
            {"kind": "claim_bandwidth_scope", "family": "bf16_v2"},
            ["WEIGHT_ONLY_BYTES_OMIT_PARTIAL_REDUCE_AND_OUTPUT"],
        )
        self.assertRejected(
            {"kind": "claim_bandwidth_scope", "family": "w2_v3"},
            ["V3_TRAFFIC_IS_C_WEIGHTED_PASSES_WITHOUT_OUTPUT_BYTES"],
        )
        self.assertRejected(
            {"kind": "claim_bandwidth_scope", "family": "w2_v4"},
            ["V4_TRAFFIC_IS_LOGICAL_PLUS_OUTPUT_NOT_SECTOR_TRAFFIC"],
        )

    def test_noisy_point_rejected(self):
        self.assertRejected(
            {"kind": "claim_noisy_point", "family": "w2_v4",
             "point": {"M": 1, "s": 0.7}},
            ["NOISE_MEAN_MEDIAN_OUTLIER"],
        )
        # v2 non-monotonic point warning check via warnings bag.
        self.assertIn("GATED_TIME_NONMONOTONIC", codes(BASE["warnings"]))

    def test_route_population_claim(self):
        ev = audit.evaluate_claim(
            BASE,
            {"kind": "claim_route_population", "family": "bf16_v2",
             "point": {"K": 7552, "T": 1, "s": 0.9, "rho": 0.5}},
        )
        self.assertTrue(ev["accepted"], ev)
        self.assertEqual(ev["detail"]["expected_active"], 708)
        ev = audit.evaluate_claim(
            BASE,
            {"kind": "claim_route_population", "family": "w2_v2",
             "point": {"M": 4, "s": 0.9}},
        )
        self.assertTrue(ev["accepted"], ev)
        self.assertEqual(ev["detail"]["expected_gated_bytes"], 11223841)


class PlantedFaultTests(unittest.TestCase):
    def assertFault(self, files, expected_code):
        res = audit_files(files)
        all_codes = codes(res["errors"]) | codes(res["warnings"])
        self.assertIn(expected_code, all_codes, f"missing {expected_code}; errors={codes(res['errors'])}")

    def test_missing_run_file(self):
        files = dict(REAL_FILES)
        files.pop("runs/relu2_w2_v3_bench.txt")
        self.assertFault(files, "MISSING_RUN")

    def test_parity_diff_planted(self):
        files = replace_field(REAL_FILES, "runs/relu2_w2_v2_bench.txt",
                              "M=4 U=36 s=0.00", "parity_diffs", "1")
        self.assertFault(files, "PARITY_GATE_FAIL")

    def test_verdict_planted_fail(self):
        files = replace_field(REAL_FILES, "runs/relu2_w2_v2_bench.txt",
                              "M=4 U=36 s=0.50", "verdict", "FAIL")
        res = audit_files(files)
        self.assertIn("PARITY_GATE_FAIL", codes(res["errors"]))
        self.assertIn("SUMMARY_PARITY_INCONSISTENT", codes(res["errors"]))

    def test_v1_planted_build_err(self):
        files = replace_field(REAL_FILES, "runs/relu2_bitmask_w2_bench.txt",
                              "M=4 U=36 s=0.00", "verdict", "PASS").copy()
        # append build_err=1 to first line
        def tx(line):
            return line.rstrip("\n") + " build_err=1\n"
        files = mutate_text(files, "runs/relu2_bitmask_w2_bench.txt",
                            "M=4 U=36 s=0.00", tx)
        self.assertFault(files, "PARITY_GATE_FAIL")

    def test_speedup_tamper(self):
        files = replace_field(REAL_FILES, "runs/relu2_w2_v3_bench.txt",
                              "M=4 U=36 s=0.00", "speedup", "9.999")
        self.assertFault(files, "DERIVED_SPEEDUP_MISMATCH")

    def test_build_cost_omitted_or_zero(self):
        files = delete_field(REAL_FILES, "runs/relu2_w2_v2_bench.txt",
                             "M=4 U=36 s=0.00", "build_ms")
        self.assertFault(files, "MISSING_FIELD")
        files = replace_field(REAL_FILES, "runs/relu2_w2_v2_bench.txt",
                              "M=4 U=36 s=0.00", "build_ms", "0.00000")
        self.assertFault(files, "BUILD_COST_INVALID")

    def test_byte_and_route_tamper(self):
        files = replace_field(REAL_FILES, "runs/relu2_w2_v2_bench.txt",
                              "M=4 U=36 s=0.00", "gated_bytes", "12345678")
        self.assertFault(files, "BYTE_GATED_MISMATCH")
        files = replace_field(REAL_FILES, "runs/relu2_w2_v3_bench.txt",
                              "M=4 U=36 s=0.00", "zero_frac", "0.4321")
        self.assertFault(files, "ZERO_FRAC_MISMATCH")
        files = replace_field(REAL_FILES, "runs/relu2_w2_v4_bench.txt",
                              "M=4 U=36 s=0.00", "dense_traffic_bytes", "70748161")
        self.assertFault(files, "TRAFFIC_DENSE_MISMATCH")
        files = replace_field(REAL_FILES, "runs/relu2_w2_v3_bench.txt",
                              "M=4 U=36 s=0.00", "byte_reduction", "12.34")
        self.assertFault(files, "BYTE_REDUCTION_MISMATCH")
        files = replace_field(REAL_FILES, "runs/relu2_w2_v2_bench.txt",
                              "M=4 U=36 s=0.00", "dense_gbps", "12.34")
        self.assertFault(files, "DERIVED_GBPS_MISMATCH")
        files = replace_field(REAL_FILES, "runs/relu2_w2_v2_bench.txt",
                              "M=4 U=36 s=0.00", "gated_bytes", "12345678")
        # inject traffic field into v2 summary
        def tx(line):
            return line.rstrip("\n") + " dense_traffic_bytes=70502400\n"
        files = mutate_text(REAL_FILES, "runs/relu2_w2_v2_bench.txt",
                            "M=4 U=36 s=0.00", tx)
        self.assertFault(files, "UNEXPECTED_FIELD")

    def test_header_geometry_tamper(self):
        files = mutate_text(
            REAL_FILES, "runs/relu2_w2_v3_bench.txt", "BENCH_DEVICE",
            lambda l: l.replace("K=2400", "K=2401"),
        )
        self.assertFault(files, "HEADER_GEOMETRY_MISMATCH")
        files = replace_field(REAL_FILES, "runs/bf16_relu2_w2_v2_bench.txt",
                              "K=7552 N=5632 T=1 s=0.00 rho=0.50", "N", "5633")
        self.assertFault(files, "HEADER_GEOMETRY_MISMATCH")

    def test_w1_summary_faults(self):
        files = replace_field(REAL_FILES, "runs/w1_relu2_fused_v3_bench.txt",
                              "M=4 U=36 s=0.70", "speed_ok", "1")
        self.assertFault(files, "W1_SPEED_GATE_MISMATCH")
        files = mutate_text(
            REAL_FILES, "runs/w1_relu2_fused_v3_bench.txt", "SWEEP_END",
            lambda l: l.replace("parity=FAIL", "parity=PASS"),
        )
        self.assertFault(files, "SUMMARY_PARITY_INCONSISTENT")
        files = replace_field(REAL_FILES, "runs/w1_relu2_fused_v3_bench.txt",
                              "SPECIAL M=4", "mid_diffs", "1/0/0")
        self.assertFault(files, "PARITY_GATE_FAIL")

    def test_bf16_faults(self):
        files = replace_field(REAL_FILES, "runs/bf16_relu2_w2_bench.txt",
                              "K=7552 T=1 s=0.85 rho=0.00", "active", "9999")
        self.assertFault(files, "ROUTE_POPULATION_MISMATCH")
        files = replace_field(REAL_FILES, "runs/bf16_relu2_w2_bench.txt",
                              "K=7552 T=1 s=0.85 rho=0.00", "diffs", "1")
        self.assertFault(files, "PARITY_GATE_FAIL")
        files = mutate_text(
            REAL_FILES, "runs/bf16_relu2_w2_bench.txt", "K=7552 device=",
            lambda l: l.replace("total=221984856", "total=221984857"),
        )
        self.assertFault(files, "HEADER_GEOMETRY_MISMATCH")
        files = replace_field(REAL_FILES, "runs/bf16_relu2_w2_v2_bench.txt",
                              "K=7552 N=5632 T=1 s=0.90 rho=0.50", "active", "707")
        self.assertFault(files, "ROUTE_POPULATION_MISMATCH")
        files = replace_field(REAL_FILES, "runs/bf16_relu2_w2_v2_bench.txt",
                              "K=7552 N=5632 T=1 s=0.90 rho=0.50", "oracle_diffs", "1")
        self.assertFault(files, "PARITY_GATE_FAIL")
        files = replace_field(REAL_FILES, "runs/bf16_relu2_w2_v2_bench.txt",
                              "K=7552 N=5632 T=1 s=0.90 rho=0.50", "dense_vs_gated_diffs", "1")
        self.assertFault(files, "PARITY_GATE_FAIL")

    def test_noise_warning_planted(self):
        files = replace_field(REAL_FILES, "runs/relu2_w2_v2_bench.txt",
                              "M=4 U=36 s=0.50", "dense_mean", "9.0000")
        res = audit_files(files)
        self.assertIn("NOISE_MEAN_MEDIAN_OUTLIER", codes(res["warnings"]))


if __name__ == "__main__":
    unittest.main(verbosity=2)
