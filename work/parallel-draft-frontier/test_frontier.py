#!/usr/bin/env python3
"""Unit tests for frontier_model.py."""

import math
import unittest

import frontier_model as fm


class TestModelSpecsAndExactBytes(unittest.TestCase):
    def test_mistral5_flash_expert_bytes(self):
        # 2 * 7168 * 1536 = 22,020,096 params * 4.25 / 8 = 11,698,176 B (11.70 MB)
        self.assertEqual(fm.MISTRAL5_FLASH.expert_bytes, 11_698_176)
        self.assertEqual(fm.MISTRAL5_FLASH.down_proj_row_bytes, 816)
        # 816 B = exact integer 48 MXFP4 blocks of 17 B each
        self.assertEqual(fm.MISTRAL5_FLASH.down_proj_row_bytes % 17, 0)
        self.assertEqual(fm.MISTRAL5_FLASH.down_proj_row_bytes // 17, 48)

    def test_deepseek_v41_expert_bytes(self):
        # 3 * 5120 * 2304 = 35,389,440 params * 4.25 / 8 = 18,800,640 B (18.80 MB)
        self.assertEqual(fm.DEEPSEEK_V41_FLASH.expert_bytes, 18_800_640)

    def test_lm_head_bf16_sizes(self):
        self.assertAlmostEqual(fm.MISTRAL5_FLASH.lm_head_bf16_gb, 2.952790016, places=6)
        self.assertAlmostEqual(fm.DEEPSEEK_V41_FLASH.lm_head_bf16_gb, 1.3238272, places=6)


class TestOccupancyAndZeroSkipping(unittest.TestCase):
    def test_unique_experts_boundary_and_monotonic(self):
        self.assertAlmostEqual(fm.expected_unique_experts(512, 10, 1), 10.0, places=9)
        self.assertAlmostEqual(fm.expected_unique_experts(384, 6, 1), 6.0, places=9)
        # Exact check against rational arithmetic: 384 * (1 - (63/64)^6)
        from fractions import Fraction
        exact_ds_m6 = float(384 * (1 - Fraction(63, 64) ** 6))
        self.assertAlmostEqual(fm.expected_unique_experts(384, 6, 6), exact_ds_m6, places=10)
        self.assertAlmostEqual(exact_ds_m6, 34.62, places=2)
        # Monotonically increasing and bounded by n_experts
        prev = 0.0
        for m in [1, 2, 4, 8, 16, 64, 512]:
            u = fm.expected_unique_experts(512, 10, m)
            self.assertGreater(u, prev)
            self.assertLessEqual(u, 512.0)
            prev = u

    def test_down_proj_active_fraction_matches_direct_binomial(self):
        # Independent exact check by summing over m_e = 1..M of Binomial(M, p)
        n_e, k, m, s = 512, 10, 8, 0.85
        p = k / n_e
        num = 0.0
        den = 0.0
        for me in range(1, m + 1):
            prob_me = math.comb(m, me) * (p ** me) * ((1.0 - p) ** (m - me))
            den += prob_me
            num += prob_me * (1.0 - (s ** me))
        exact = num / den
        got = fm.down_proj_active_fraction(n_e, k, m, s, alpha=0.0)
        self.assertAlmostEqual(got, exact, places=12)

    def test_lossless_guard_rejects_zero_skip_on_swiglu(self):
        with self.assertRaises(ValueError):
            fm.routed_bytes_gb(fm.DEEPSEEK_V41_FLASH, 4, zero_rate=0.50)

    def test_down_proj_skip_at_m1_exact(self):
        # At M=1, s=0.90, skip 90% of down_proj (50% of expert) at cache_line_eff=1.0 -> keep 55% + 896B mask
        got = fm.routed_bytes_gb(fm.MISTRAL5_FLASH, 1, zero_rate=0.90, cache_line_eff=1.0)
        raw = 36 * 10 * fm.MISTRAL5_FLASH.expert_bytes
        mask = 36 * 10 * math.ceil(7168 / 8)
        expected = (raw * 0.55 + mask) / 1e9
        self.assertAlmostEqual(got, expected, places=9)

    def test_e8m0_ceiling_at_most_one_seventeenth(self):
        raw = fm.routed_bytes_gb(fm.DEEPSEEK_V41_FLASH, 9, e8m0_savings_frac=0.0)
        comp = fm.routed_bytes_gb(fm.DEEPSEEK_V41_FLASH, 9, e8m0_savings_frac=1.0)
        self.assertAlmostEqual((raw - comp) / raw, 1.0 / 17.0, places=9)


class TestSpeculativeThroughputAndAnchors(unittest.TestCase):
    def test_mtp3_baseline_matches_prompt(self):
        # Prompt: tau(4) = 2.88, a = 0.784, rejects ~52% before token 4
        tau4 = fm.chain_tau(0.784, 3)
        self.assertAlmostEqual(tau4, 2.8805, places=3)
        self.assertAlmostEqual(1.0 - 0.784 ** 3, 0.5181, places=3)

    def test_ldu_aa2_anchors_exact(self):
        self.assertAlmostEqual(fm.ldu_aa2_flash_round_ms(4, codec="bf16"), 58.0, places=9)
        self.assertAlmostEqual(fm.ldu_aa2_flash_round_ms(4, codec="bf12_csr"), 46.3, places=9)
        self.assertAlmostEqual(fm.ldu_aa2_flash_round_ms(4, codec="df11"), 42.5, places=9)

    def test_calibrated_tree_node_counts_and_monotonicity(self):
        tau_lin, m_lin = fm.calibrated_tree_tau(0.784, 3, [1, 1, 1])
        self.assertEqual(m_lin, 4)
        self.assertAlmostEqual(tau_lin, fm.chain_tau(0.784, 3), places=9)

        tau_tree, m_tree = fm.calibrated_tree_tau(0.784, 3, [2, 2, 1])
        # 1 + 2 + 4 + 4 = 11 nodes
        self.assertEqual(m_tree, 11)
        self.assertGreater(tau_tree, tau_lin)

    def test_flash_shortlist_cuts_extra_mtp_pass_sharply(self):
        full = fm.flash_extra_mtp_pass_ms(lm_head_shortlist_k=262_144, codec_bpw=11.0)
        core = fm.flash_extra_mtp_pass_ms(lm_head_shortlist_k=8_192, codec_bpw=11.0)
        self.assertGreater(full, 3.0)
        self.assertLess(core, 1.0)

    def test_summary_report_runs_and_rejects_bad_inputs(self):
        rep = fm.build_summary_report()
        self.assertIn("Mistral 5 Flash", rep)
        self.assertIn("DeepSeek V4.1 Flash", rep)
        self.assertIn("INFEASIBLE", rep)
        with self.assertRaises(ValueError):
            fm.expected_unique_experts(512, 10, 0)
        with self.assertRaises(ValueError):
            fm.expected_unique_experts(512, 10, 4, alpha=1.0)
        with self.assertRaises(ValueError):
            fm.down_proj_active_fraction(512, 10, 4, zero_rate=1.2)
        with self.assertRaises(ValueError):
            fm.step_tok_per_s(3.0, 0.0, 0.0)


if __name__ == "__main__":
    unittest.main()
