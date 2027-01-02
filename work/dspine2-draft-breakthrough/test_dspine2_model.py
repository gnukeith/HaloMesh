#!/usr/bin/env python3
"""Unit, invariant, and negative-control tests for dspine2_model.py."""

from __future__ import annotations

import math
import unittest

import dspine2_model as m


class TestDspine2ModelInvariants(unittest.TestCase):
    def test_u_curve_exact_anchors_and_concavity(self) -> None:
        # Exact M=1 anchor
        self.assertAlmostEqual(m.expected_distinct_experts_seq(1, alpha=0.0), 6.0, places=9)
        self.assertAlmostEqual(m.expected_distinct_experts_seq(1, alpha=0.5303), 6.0, places=9)
        # Exact independent M=8 anchor matching LH-DEC1 AUDIT.md (45.46)
        self.assertAlmostEqual(m.expected_distinct_experts_seq(8, alpha=0.0), 45.46, delta=0.02)
        # Exact correlated M=8 anchor (U=25.00)
        self.assertAlmostEqual(m.expected_distinct_experts_seq(8, alpha=0.5303), 25.00, delta=0.05)
        # Strict monotonicity, boundedness, and concavity
        vals = [m.expected_distinct_experts_seq(k, alpha=0.5303) for k in range(1, 33)]
        for i in range(len(vals) - 1):
            self.assertGreater(vals[i + 1], vals[i])
            self.assertLessEqual(vals[i + 1], m.EXPERTS)
        deltas = [vals[i + 1] - vals[i] for i in range(len(vals) - 1)]
        for i in range(len(deltas) - 1):
            self.assertLess(deltas[i + 1], deltas[i])
        # Zero-free-lunch subadditivity: U(a+b) <= U(a) + U(b)
        for a, b in ((1, 7), (4, 4), (8, 8), (6, 10)):
            self.assertLessEqual(
                m.expected_distinct_experts_seq(a + b, alpha=0.5303),
                m.expected_distinct_experts_seq(a, alpha=0.5303)
                + m.expected_distinct_experts_seq(b, alpha=0.5303)
                + 1e-9,
            )

    def test_concurrent_batch_union_bounds(self) -> None:
        u1 = m.expected_distinct_experts_seq(5, alpha=0.5303)
        u2 = m.expected_distinct_experts_batch(2, 5, alpha=0.5303)
        u4 = m.expected_distinct_experts_batch(4, 5, alpha=0.5303)
        self.assertAlmostEqual(m.expected_distinct_experts_batch(1, 5, alpha=0.5303), u1, places=9)
        # Independent streams overlap only by birthday chance, never fake sharing
        self.assertGreater(u2, 1.85 * u1)
        self.assertLess(u2, 2.0 * u1)
        self.assertGreater(u4, u2)
        self.assertLess(u4, 4.0 * u1)

    def test_split32_and_dspine2_bytes_exact(self) -> None:
        self.assertEqual(m.split32_extents(5120), (1728, 1696, 1696))
        self.assertEqual(m.split32_extents(8192), (2752, 2720, 2720))
        self.assertEqual(m.split32_extents(129280), (43104, 43104, 43072))
        b = m.exact_dspine2_rank0_bytes(m.HWConfig(), tail_steps=7, bs=1, load_nt_cand=False)
        # tail_gu_e_cache = 129,280 * 2 * 1,728 * 2 = 893,583,360 B (matches AUDIT.md 893.58 MB)
        self.assertEqual(int(b["tail_gu_e_cache_resident"]), 893_583_360)
        # tail_gu_h = 2 * 1,728 * 5,120 * 2 = 35,389,440 B (~35.39 MB)
        self.assertEqual(int(b["tail_gu_h_raw"]), 35_389_440)
        # Load::nt keeps tail_down pinned in 32 MiB MALL after j=1 cold miss
        b_nt = m.exact_dspine2_rank0_bytes(m.HWConfig(), tail_steps=7, bs=1, load_nt_cand=True)
        self.assertLess(b_nt["tail_down_dram"], b["tail_down_dram"])

    def test_draft_round_latency_ordering_and_zero_pageable_in_b1(self) -> None:
        hw = m.HWConfig()
        r_stock = m.dspine2_round_breakdown("stock_b8", hw, tail_steps=7, bs=1, greedy=True)
        r_ca = m.dspine2_round_breakdown("cand_a", hw, tail_steps=7, bs=1, greedy=True)
        r_b1 = m.dspine2_round_breakdown("cand_b1", hw, tail_steps=7, bs=1, greedy=True)
        # cand-a cuts 3 launches (fuses moe_route into hm_topk3_dedup_schedule_u2 with tier1=1) and removes blocking stream sync
        self.assertEqual(r_stock["gpu_kernels"] - r_ca["gpu_kernels"], 3)
        self.assertEqual(r_stock["stream_syncs"], 1)
        self.assertEqual(r_ca["stream_syncs"], 0)
        # cand_b1 removes ALL pageable H2D/D2H and collapses 7 tail FP32 ARs + 7 agree RTTs
        self.assertEqual(r_stock["h2d_pageable"], 5)
        self.assertEqual(r_stock["d2h_pageable"], 6)
        self.assertEqual(r_b1["h2d_pageable"], 0)
        self.assertEqual(r_b1["d2h_pageable"], 0)
        self.assertEqual(r_stock["rdma_collectives"] - r_b1["rdma_collectives"], 7)
        self.assertGreater(r_stock["total_ms"], r_ca["total_ms"])
        self.assertGreater(r_ca["total_ms"], r_b1["total_ms"])

    def test_tree_vs_chain_acceptance_math(self) -> None:
        # Pure chain with p2=0 MUST equal chain exactly (negative control: no phantom tree gain!)
        t_no_alt = m.build_optimal_tree(8, p1=0.68, p2=0.0, p3=0.0, decay=0.99, max_depth=8)
        self.assertAlmostEqual(
            m.expected_tau_tree(t_no_alt),
            m.expected_tau_chain(8, 0.68, 0.99),
            places=12,
        )
        # With p2=0.14 at depth 1..2, optimal tree of budget=15 strictly beats linear chain of depth=8
        t15 = m.build_optimal_tree(15, p1=0.68, p2=0.14, p3=0.05, decay=0.99, off_branch_att=0.88, max_depth=8)
        self.assertEqual(len(t15), 15)
        self.assertGreater(m.expected_tau_tree(t15), m.expected_tau_chain(8, 0.68, 0.99))
        # Physical hard cap: any tree of depth <= 8 cannot exceed 9.0 emitted tokens (even if p1+p2+p3=1)
        t_cap = m.build_optimal_tree(15, p1=0.70, p2=0.20, p3=0.10, decay=1.0, off_branch_att=1.0, max_depth=8)
        self.assertLessEqual(m.expected_tau_tree(t_cap), 9.0 + 1e-12)

    def test_specinfer_tree_lossless_tv_zero(self) -> None:
        p = [0.42, 0.28, 0.18, 0.08, 0.04]
        q = [0.30, 0.35, 0.15, 0.12, 0.08]
        for k in (1, 2, 3, 5):
            res = m.verify_specinfer_tree_lossless(p, q, branch_k=k)
            self.assertAlmostEqual(res["out_sum"], 1.0, places=12)
            self.assertLess(res["tv_distance"], 1e-12)
        # Monotone acceptance gain with wider tree branch_k
        a1 = m.verify_specinfer_tree_lossless(p, q, 1)["accept_prob"]
        a2 = m.verify_specinfer_tree_lossless(p, q, 2)["accept_prob"]
        a3 = m.verify_specinfer_tree_lossless(p, q, 3)["accept_prob"]
        self.assertGreater(a2, a1)
        self.assertGreater(a3, a2)

    def test_hybrid_onehot_sparse_lossless_tv_zero(self) -> None:
        p = [0.55, 0.20, 0.15, 0.07, 0.03]
        for d in range(len(p)):
            res = m.verify_hybrid_onehot_sparse_lossless(p, d)
            self.assertAlmostEqual(res["out_sum"], 1.0, places=12)
            self.assertLess(res["tv_distance"], 1e-12)
            self.assertAlmostEqual(res["accept_prob"], p[d], places=12)

    def test_zero_free_lunch_and_prose_ceiling(self) -> None:
        hw = m.HWConfig()
        prose = m.default_workloads()[0]  # unfamiliar_prose_greedy
        res = m.simulate_workload(prose, "cand_b2", hw)
        # Even cand_b2 MUST respect the raw DRAM target floor per step
        self.assertGreater(res["step_ms"], res["raw_target_floor_ms"])
        # Negative control: hard prose cannot magically hit 5x stock b8 (240+ tok/s) with B=8 weights!
        stock = m.simulate_workload(prose, "stock_b8", hw)
        self.assertLess(res["stream_tok_s"], 3.0 * stock["stream_tok_s"])
        # Multi-stream step time invariant: cand_b2 step_ms must always respect concurrent M_total floor
        for w in m.default_workloads():
            if w.streams > 1:
                rb1 = m.simulate_workload(w, "cand_b1", hw)
                rb2 = m.simulate_workload(w, "cand_b2", hw)
                floor_b2 = m.target_pass_ms("cand_b2", int(round(rb2["m_avg"])), w.streams, w.alpha_intra, hw, greedy=w.greedy)["raw_dram_floor_ms"]
                self.assertGreater(rb2["step_ms"], floor_b2)
                self.assertGreater(rb2["step_ms"], rb1["raw_target_floor_ms"])
                # Regression guard for the _dinkelbach_best_k k+1 vs (k+1)*streams bug
                self.assertGreater(rb2["step_ms"], rb1["step_ms"] * 0.90)

    def test_2hop_chain_penalized_vs_tree_on_unfamiliar_code(self) -> None:
        hw = m.HWConfig()
        code = m.default_workloads()[2]
        r_2h16 = m.simulate_workload(code, "cand_b2", hw, mode="2hop_16")
        r_tr16 = m.simulate_workload(code, "cand_b2", hw, mode="tree_16")
        self.assertGreater(r_tr16["stream_tok_s"], r_2h16["stream_tok_s"])

    def test_mutation_resistance_rdma_cutoff(self) -> None:
        hw = m.HWConfig()
        _, m_lo, _ = m.rdma_ms(32767, False, True, hw)  # 65,534 B -> 1R
        _, m_hi, _ = m.rdma_ms(32768, False, True, hw)  # 65,536 B -> 2R
        self.assertEqual(m_lo, "1R")
        self.assertEqual(m_hi, "2R")

    def test_run_all_consistency(self) -> None:
        out = m.run_all()
        self.assertGreater(len(out["workload_matrix"]), 20)
        # Exact trunk raw byte check vs LH-DEC1 AUDIT.md
        tb = m.exact_trunk_bytes()
        self.assertEqual(tb["total_3r"], 14_506_685_760)
        self.assertEqual(tb["routed_expert_3r"], 18_800_640)


if __name__ == "__main__":
    unittest.main()
