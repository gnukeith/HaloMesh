#!/usr/bin/env python3
"""Unit tests for hotpath_model.py verifying byte anchors, launches, RDMA cutoffs, and invariants."""

import unittest

import hotpath_model as hm


class TestHotpathModel(unittest.TestCase):
    def test_routed_expert_byte_anchor_exact(self) -> None:
        tb = hm.exact_trunk_bytes()
        self.assertEqual(tb["routed_expert_3r"], hm.ANCHOR_ROUTED_EXPERT_3R)
        self.assertEqual(tb["routed_expert_3r"], 18_800_640)
        self.assertEqual(tb["routed_w_3r"], 17_694_720)
        self.assertEqual(tb["routed_s_3r"], 1_105_920)

    def test_trunk_byte_anchor_within_0_02_pct(self) -> None:
        tb = hm.exact_trunk_bytes()
        rel_diff = abs(tb["total_3r"] - hm.ANCHOR_FIXED_TRUNK_3R) / hm.ANCHOR_FIXED_TRUNK_3R
        self.assertLess(rel_diff, 0.0002)
        # Partition check: zip3 + raw_fp8 + raw_fp32 + raw_bf16_other == total_3r
        parts = (
            tb["zip3_eligible_3r"]
            + tb["raw_fp8_3r"]
            + tb["raw_fp32_3r"]
            + tb["raw_bf16_other_3r"]
        )
        self.assertEqual(parts, tb["total_3r"])

    def test_dspine2_bytes_exact(self) -> None:
        db = hm.exact_dspine2_bytes()
        self.assertEqual(db["mtp_expert_3r"], 18_800_640)
        # split32(5120): 160 blocks / 3 = 53 rem 1 -> (1728, 1696, 1696)
        self.assertEqual(hm.split32_extents(5120), (1728, 1696, 1696))
        self.assertEqual(db["tail_gu_e_cache_per_rank"], 893_583_360)

    def test_graph_coverage_exact_gates(self) -> None:
        cfg_g = hm.ModelConfig(tier1_fusions=True, hip_graphs=True)
        # 131,072 context: 0% graph coverage across all M
        for m in (1, 4, 8, 16):
            active, _ = hm.graph_active(m, 131_072, cfg_g, multi_slot=(m > 1))
            self.assertFalse(active)
        # Short context (256): M=1 solo active, M=4 NOT in {1,6,8,12,16}, M=8 multi-slot blocked
        self.assertTrue(hm.graph_active(1, 256, cfg_g, multi_slot=False)[0])
        self.assertFalse(hm.graph_active(4, 256, cfg_g, multi_slot=False)[0])
        self.assertTrue(hm.graph_active(8, 256, cfg_g, multi_slot=False)[0])
        self.assertFalse(hm.graph_active(8, 256, cfg_g, multi_slot=True)[0])
        # CP graph forbidden with tier1=True (engine.cpp:768)
        cfg_cp_bad = hm.ModelConfig(tier1_fusions=True, cp_graph=True)
        self.assertFalse(hm.graph_active(1, 256, cfg_cp_bad)[0])
        cfg_cp_ok = hm.ModelConfig(tier1_fusions=False, cp_graph=True)
        self.assertTrue(hm.graph_active(1, 256, cfg_cp_ok)[0])

    def test_rdma_one_round_vs_two_round_cutoffs(self) -> None:
        cfg = hm.ModelConfig()
        # Attention wo_b (BF16 in, 5120 elems/row = 10,240 B/row): 2R starts at M >= 7 (71,680 B >= 65,536)
        for m, want in ((1, "1R"), (4, "1R"), (6, "1R"), (7, "2R"), (8, "2R"), (16, "2R")):
            inv = hm.target_rdma_inventory(m, cfg)
            attn = next(d for d in inv["details"] if d["name"] == "attn_wo_b")
            self.assertEqual(attn["mode"], want, f"attn_wo_b M={m}")
        # MoE FFN (FP32 in, 5120 elems/row = 20,480 B/row): 2R starts at M >= 4 (81,920 B >= 65,536)
        for m, want in ((1, "1R"), (3, "1R"), (4, "2R"), (8, "2R"), (16, "2R")):
            inv = hm.target_rdma_inventory(m, cfg)
            moe = next(d for d in inv["details"] if d["name"] == "moe_ffn")
            self.assertEqual(moe["mode"], want, f"moe_ffn M={m}")
        # Engram (FP32 in, 25,600 elems/row = 102,400 B/row): ALREADY 2R at M=1!
        for m in (1, 4, 8, 16):
            inv = hm.target_rdma_inventory(m, cfg)
            eng = next(d for d in inv["details"] if d["name"] == "engram_wkv")
            self.assertEqual(eng["mode"], "2R", f"engram_wkv M={m}")

    def test_select_pass_131k_launch_cliff(self) -> None:
        cfg = hm.ModelConfig(tier1_fusions=True)
        l_m1 = hm.count_target_launches(1, 131_072, cfg, multi_slot=False)
        l_m8 = hm.count_target_launches(8, 131_072, cfg, multi_slot=True)
        l_m16 = hm.count_target_launches(16, 131_072, cfg, multi_slot=True)
        # M=1,8 hit 11-launch select_pass on L2,8,14,20 (+1 blocks on L20 = +41 extra vs M=16 streaming)
        # Compare comp_idx delta directly:
        self.assertEqual(l_m8["comp_idx"] - l_m16["comp_idx"], 41)
        # Tier-1 cuts strictly reduce GPU launches vs Tier-1 off
        cfg_off = hm.ModelConfig(tier1_fusions=False)
        l_m1_off = hm.count_target_launches(1, 131_072, cfg_off, multi_slot=False)
        self.assertLess(l_m1["total_gpu_kernels"], l_m1_off["total_gpu_kernels"])
        self.assertGreater(l_m1_off["total_gpu_kernels"] - l_m1["total_gpu_kernels"], 350)

    def test_decomposition_additivity_and_monotonicity(self) -> None:
        cfg = hm.ModelConfig(tier1_fusions=True)
        prev_total = 0.0
        for m in (1, 4, 8, 16):
            d = hm.decompose_step(m, 131_072, cfg)
            ms = d["ms"]
            summed = (
                ms["a_shared_weights_dram"]
                + ms["b_routed_moe_dram"]
                + ms["c_kv_indexer_dram"]
                + ms["d_rdma_target"]
                + ms["e_launch_and_sync_target"]
                + ms["f_drafter_total"]
            )
            self.assertAlmostEqual(summed, ms["total_step_ms"], places=2)
            self.assertGreater(ms["total_step_ms"], prev_total)
            prev_total = ms["total_step_ms"]

    def test_expected_distinct_experts_bounds(self) -> None:
        self.assertAlmostEqual(hm.expected_distinct_experts(1), 6.0, places=6)
        self.assertAlmostEqual(hm.expected_distinct_experts(6), 34.62, places=1)
        self.assertAlmostEqual(hm.expected_distinct_experts(16), 85.53, places=1)
        self.assertGreaterEqual(hm.expected_distinct_experts(1, corr_factor=0.1), 6.0)

    def test_dspine2_tail_loop_sync_accounting(self) -> None:
        r0 = hm.dspine2_rdma_inventory(1, hm.ModelConfig(dspine2_tail_steps=0))
        r7 = hm.dspine2_rdma_inventory(1, hm.ModelConfig(dspine2_tail_steps=7))
        # Each tail step adds 2 FP32 ARs + 1 inline agree = 3 collectives, 2 sync_producers
        self.assertEqual(r7["collectives"] - r0["collectives"], 21)
        self.assertEqual(r7["sync_producer_count"] - r0["sync_producer_count"], 14)

    def test_rdma_calibration_against_measured_v14(self) -> None:
        cfg = hm.ModelConfig()
        # M=1 BF16 attn (10,240 B in): measured 21.38-23.06 us
        m1_ms, mode1, _ = hm.rdma_collective_ms(5120, False, True, cfg)
        self.assertEqual(mode1, "1R")
        self.assertTrue(20.0 <= m1_ms * 1000.0 <= 24.5, f"m1 bf16={m1_ms*1000:.2f} us")
        # M=6 BF16 attn (61,440 B in, 1R): measured 46.49 us
        m6b_ms, mode6b, _ = hm.rdma_collective_ms(6 * 5120, False, True, cfg)
        self.assertEqual(mode6b, "1R")
        self.assertTrue(42.0 <= m6b_ms * 1000.0 <= 51.0, f"m6 bf16={m6b_ms*1000:.2f} us")
        # M=6 FP32 MoE (122,880 B in, 2R): measured 95.8 us
        m6f_ms, mode6f, _ = hm.rdma_collective_ms(6 * 5120, True, True, cfg)
        self.assertEqual(mode6f, "2R")
        self.assertTrue(88.0 <= m6f_ms * 1000.0 <= 104.0, f"m6 fp32={m6f_ms*1000:.2f} us")

    def test_top5_breakthroughs_sorted_and_bounded(self) -> None:
        ranked = hm.rank_breakthroughs()
        self.assertEqual(len(ranked), 5)
        vals = [r["ms_per_tok_saved"] for r in ranked]
        self.assertEqual(vals, sorted(vals, reverse=True))
        for r in ranked:
            self.assertGreater(r["ms_per_tok_saved"], 0.0)
            self.assertLess(r["ms_per_tok_saved"], r["baseline_ms_per_tok"])
            self.assertIn(r["tier"], ("Tier 0", "Tier 1"))
            self.assertTrue(len(r["targets"]) >= 1)


if __name__ == "__main__":
    unittest.main()
