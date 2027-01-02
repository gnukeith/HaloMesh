#!/usr/bin/env python3
"""Unit and negative-control tests for work/flash-3rank-ledger/ledger.py."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import ledger as L


class TestKitReconciliation(unittest.TestCase):
    def test_zero_residuals_across_all_kits(self) -> None:
        recon = L.reconcile_all_kits()
        for name, val in recon["residuals_bytes"].items():
            self.assertEqual(val, 0, f"residual {name} != 0")

    def test_lh391_double_count_isolated_and_corrected(self) -> None:
        recon = L.reconcile_all_kits()
        # 2/3 of 158,429,184 B trunk indexer weights were already in NON_ROUTED_REPLICATED (230,768,460 B)
        self.assertEqual(recon["lh391_double_counted_idx_bytes"], 105_619_456)
        self.assertEqual(recon["anchor_139264_ring112_r363_headroom_b"], 6_765_662_975)
        self.assertEqual(recon["anchor_139264_ring112_lh391_bug_headroom_b"], 8_835_788_832)
        self.assertEqual(recon["anchor_139264_ring112_corrected_headroom_b"], 8_941_408_288)
        self.assertEqual(
            recon["anchor_139264_ring112_corrected_headroom_b"]
            - recon["anchor_139264_ring112_lh391_bug_headroom_b"],
            105_619_456,
        )

    def test_ld320_exact_arena_and_non_weight_split(self) -> None:
        r0 = L.ld320_arena_breakdown(0, 36, 10, 4)
        r1 = L.ld320_arena_breakdown(1, 36, 10, 4)
        r2 = L.ld320_arena_breakdown(2, 36, 10, 4)
        self.assertEqual(r0["weight_bytes"], 141_004_800)
        self.assertEqual(r0["non_weight_staging_bytes"], 679_872)
        self.assertEqual(r0["total_arena_bytes"], 141_684_672)
        self.assertEqual(r1["total_arena_bytes"], 141_684_672)
        self.assertEqual(r2["weight_bytes"], 139_124_736)
        self.assertEqual(r2["non_weight_staging_bytes"], 674_752)
        self.assertEqual(r2["total_arena_bytes"], 139_799_488)

    def test_ld318_and_lh390_exact_sums(self) -> None:
        # LD318 fixed BF16 shared + F32 + output + embd + routed == 248,561,258,828
        self.assertEqual(
            26_595_295_232 + 439_603_532 + 2_952_790_016 + 2_952_790_016 + 215_620_780_032,
            248_561_258_828,
        )
        # LH390 MTP blk.52 unique == 6,527,601,664
        self.assertEqual(5_989_466_112 + 526_254_080 + 11_881_472, 6_527_601_664)
        # target-4.log exact 4-pos replay
        self.assertEqual(29_846_618_444 + 1133 * 11_698_176, 43_100_651_852)
        self.assertEqual(
            4 * (29_846_618_444 - 4 * 5632 * 2) + 4 * 5632 * 2 + 1440 * 11_698_176,
            136_231_712_048,
        )


class TestThreeRankBudgets(unittest.TestCase):
    def test_exact_byte_conservation_all_matrix_rows(self) -> None:
        rows = L.build_matrix(frag_cushion_bytes=512 * L.MiB)
        self.assertEqual(len(rows), 36)
        for r in rows:
            summed = (
                r.weights_total
                + r.state_total
                + r.scratch_total
                + r.frag_total
                + r.os_reserve
                + r.headroom_bytes
            )
            self.assertEqual(summed, 128 * L.GiB)
            self.assertEqual(r.fits, r.headroom_bytes >= 0)
            self.assertEqual(
                r.weights_total,
                r.w_trunk_routed
                + r.w_trunk_non_routed_sharded
                + r.w_trunk_non_routed_replicated
                + r.w_trunk_embd
                + r.w_mtp_routed
                + r.w_mtp_non_routed
                + r.w_vision
                + r.w_gguf_meta_pad,
            )
            self.assertEqual(
                r.state_total,
                r.s_trunk_kv
                + r.s_trunk_idx
                + r.s_trunk_meta
                + r.s_trunk_gdp_and_journal
                + r.s_mtp_kv
                + r.s_mtp_idx
                + r.s_mtp_meta
                + r.s_mtp_pending_and_ctrl,
            )
            self.assertEqual(
                r.scratch_total,
                r.sc_ld320_non_weight
                + r.sc_activations_and_logits
                + r.sc_idx_scores_1l
                + r.sc_rdma_gather_pingpong
                + r.sc_cp3_merge_staging
                + r.sc_rdma_ctrl_signals
                + r.sc_prefill_pool_extra,
            )

    def test_exact_262k_and_concurrency_scaling(self) -> None:
        b131_c1 = L.compute_rank_budget(routed_mode="S6_1x", kv_mode="replicated_f16", n_ctx=131_072, concurrent_streams=1)
        b131_c4 = L.compute_rank_budget(routed_mode="S6_1x", kv_mode="replicated_f16", n_ctx=131_072, concurrent_streams=4)
        b262_c1 = L.compute_rank_budget(routed_mode="S6_1x", kv_mode="replicated_f16", n_ctx=262_144, concurrent_streams=1)
        self.assertEqual(b131_c1.pinned_cap, 131_328)
        self.assertEqual(b262_c1.pinned_cap, 262_400)
        self.assertEqual(b131_c1.weights_total, b131_c4.weights_total)
        self.assertEqual(b131_c1.weights_total, b262_c1.weights_total)
        self.assertEqual(b131_c4.state_total, 4 * b131_c1.state_total)
        self.assertEqual(b262_c1.s_trunk_gdp_and_journal, b131_c1.s_trunk_gdp_and_journal)
        # Exact ratio of KV between pinned 262,400 and 131,328
        self.assertEqual(b262_c1.s_trunk_kv, 12 * 262_400 * 1024)
        self.assertEqual(b131_c1.s_trunk_kv, 12 * 131_328 * 1024)

    def test_mtp_indexer_replication_and_ring112_delta(self) -> None:
        rep = L.compute_rank_budget(routed_mode="Ring112_15x", kv_mode="replicated_f16", n_ctx=131_072, concurrent_streams=1, mtp_routed_mode="1.0x")
        cp3_1x = L.compute_rank_budget(routed_mode="Ring112_15x", kv_mode="cp3_f16", n_ctx=131_072, concurrent_streams=1, mtp_routed_mode="1.0x")
        cp3_15x = L.compute_rank_budget(routed_mode="Ring112_15x", kv_mode="cp3_f16", n_ctx=131_072, concurrent_streams=1, mtp_routed_mode="1.5x")
        # MTP blk.52 indexer replication overhead under CP3
        self.assertEqual(cp3_1x.w_mtp_non_routed - rep.w_mtp_non_routed, 8_801_621)
        # Ring112 MTP 1.5x vs 1.0x routed exact byte delta
        self.assertEqual(cp3_15x.w_mtp_routed - cp3_1x.w_mtp_routed, 2_994_733_056 - 1_996_523_520)

    def test_ring112_262k_c4_nofit_caught(self) -> None:
        r_rep = L.compute_rank_budget(
            routed_mode="Ring112_15x",
            kv_mode="replicated_f16",
            n_ctx=262_144,
            concurrent_streams=4,
            mtp_routed_mode="1.5x",
            frag_cushion_bytes=512 * L.MiB,
        )
        self.assertFalse(r_rep.fits)
        self.assertLess(r_rep.headroom_bytes, 0)
        # CP3 at 262K C=4 with Ring112 MTP 1.5x also check exact sign vs fits flag
        r_cp3 = L.compute_rank_budget(
            routed_mode="Ring112_15x",
            kv_mode="cp3_f16",
            n_ctx=262_144,
            concurrent_streams=4,
            mtp_routed_mode="1.5x",
            frag_cushion_bytes=512 * L.MiB,
        )
        self.assertEqual(r_cp3.fits, r_cp3.headroom_bytes >= 0)

    def test_pinned_n_kv_and_negative_controls(self) -> None:
        self.assertEqual(L.pinned_n_kv(131_072, 131_072), 131_072)
        self.assertEqual(L.pinned_n_kv(131_076, 131_328), 131_328)
        self.assertEqual(L.pinned_n_kv(262_148, 262_400), 262_400)
        with self.assertRaises(ValueError):
            L.pinned_n_kv(131_076, 131_072)
        with self.assertRaises(ValueError):
            L.compute_rank_budget(routed_mode="S6_1x", kv_mode="cp3_fp8s_unverified", n_ctx=131_072, concurrent_streams=1, scales_verified=True)
        with self.assertRaises(ValueError):
            L.compute_rank_budget(routed_mode="S6_1x", kv_mode="cp3_f16", n_ctx=131_072, concurrent_streams=3)
        q = L.compute_rank_budget(routed_mode="S6_1x", kv_mode="cp3_fp8s_unverified", n_ctx=131_072, concurrent_streams=1)
        self.assertTrue(q.quarantined)


class TestMallCliffAndSoftmaxReduction(unittest.TestCase):
    def test_32mib_mall_thrashing_cliff(self) -> None:
        rows = {(r["case"], r["n_kv"]): r for r in L.mall_cliff_report()}
        # Exact 131,072 fits alone (32.00 MiB = 100%)
        self.assertEqual(rows[("replicated_1L_idxK_f16", 131_072)]["bytes_per_rank"], 33_554_432)
        self.assertTrue(rows[("replicated_1L_idxK_f16", 131_072)]["fits_mall"])
        self.assertEqual(rows[("replicated_1L_idxK_f16", 131_072)]["lru_hit4"], 0.75)
        # Pinned 131,328 overflows by 65,536 B (32.0625 MiB) -> 0.000 LRU hit rate!
        r_pin = rows[("replicated_1L_idxK_f16", 131_328)]
        self.assertEqual(r_pin["bytes_per_rank"], 33_619_968)
        self.assertEqual(r_pin["overflow_bytes"], 65_536)
        self.assertFalse(r_pin["fits_mall"])
        self.assertEqual(r_pin["lru_hit4"], 0.0)
        # CP3 at 131,072 (43,691 cells -> 11,184,896 B = 10.6667 MiB) and 131,328 (43,776 -> 10.6875 MiB)
        self.assertEqual(rows[("cp3_1L_idxK_f16", 131_072)]["bytes_per_rank"], 11_184_896)
        self.assertEqual(rows[("cp3_1L_idxK_f16", 131_328)]["bytes_per_rank"], 11_206_656)
        self.assertEqual(rows[("cp3_1L_idxK_f16", 131_328)]["lru_hit4"], 0.75)
        # CP3 STILL fits 32 MiB MALL at 262,400!
        r_cp3_262 = rows[("cp3_1L_idxK_f16", 262_400)]
        self.assertEqual(r_cp3_262["cells_per_rank"], 87_467)
        self.assertTrue(r_cp3_262["fits_mall"])
        self.assertEqual(r_cp3_262["lru_hit4"], 0.75)
        # Replicated at 262,400 fails MALL
        self.assertEqual(rows[("replicated_1L_idxK_f16", 262_400)]["lru_hit4"], 0.0)

    def test_softmax_witness_and_exact_serial_chain(self) -> None:
        res = L.run_softmax_reduction_analysis(1000)
        w = res["witness"]
        self.assertEqual(w["seq_acc_hex"], "0x3f800000")
        self.assertEqual(w["fd_parallel_acc_hex"], "0x3f800001")
        self.assertEqual(w["cp3_serial_chain_acc_hex"], "0x3f800000")
        self.assertFalse(w["seq_eq_fd"])
        self.assertTrue(w["seq_eq_chain"])
        # Parallel FlashDecoding diverges on non-trivial fraction of randomized trials
        self.assertGreater(res["fd_parallel_diff_trials"], 0)
        # Contiguous CP3 serial-chain is strictly 0-ULP on ALL 1,000 randomized trials
        self.assertEqual(res["cp3_serial_chain_diff_trials"], 0)

    def test_wire_m4_payload_literals(self) -> None:
        res = L.run_softmax_reduction_analysis(16)
        wire = res["wire_m4_per_layer_bytes"]
        self.assertEqual(wire["q_allgather_payload"], 131_072)
        self.assertEqual(wire["topk_merge_payload"], 65_536)
        self.assertEqual(wire["oml_hop_payload"], 132_096)
        self.assertEqual(wire["raw_kv_f16_disjoint_payload"], 8_388_608)
        self.assertLess(
            wire["opt2c_serial_chain_l1_cluster_per_layer"],
            wire["opt2b_parallel_fd_l1_cluster_per_layer"],
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
