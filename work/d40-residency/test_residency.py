#!/usr/bin/env python3
"""Executable falsification tests for the D40 residency/scheduling model."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import residency_model as m  # noqa: E402


class WorkspaceAndGeometryTests(unittest.TestCase):
    def test_workspace_arena_and_staging_match_a02_source_ledger(self):
        r0 = m.workspace_arena(0, dual=True)
        r1 = m.workspace_arena(1, dual=True)
        self.assertEqual(r0["total"], 5_130_211_840)
        self.assertEqual(r1["total"], 5_130_197_504)
        self.assertEqual(r0["prefix"], m.PREFIX_STORAGE_TOTAL)
        self.assertEqual(m.staging_bytes(True), 94_284_288)
        self.assertEqual(m.STAGING_BYTES, m.staging_bytes(True))
        self.assertGreater(m.workspace_arena(0, dual=False)["total"],
                           4_000_000_000)

    def test_decode_slot_state_is_fixed_for_256_slots(self):
        self.assertEqual(m.SPEC_SNAP_WIN_BYTES, 2_703_360)
        self.assertEqual(m.WINDOW_RING_TOTAL, 692_060_160)
        self.assertEqual(m.PAGE_TABLE_DEV_TOTAL, 8_388_608)
        self.assertEqual(m.COMPRESSOR_DEV_TOTAL, 6_291_456)
        self.assertEqual(m.PREFIX_BYTES_EXT, 3_137_536)
        self.assertEqual(m.PREFIX_STORAGE_TOTAL, 401_604_608)
        self.assertEqual(m.ACTIVE_SEQ_STATE_BYTES, 2_729_902)
        # 8 active streams occupy 8 of 256 fixed slots; the workspace is not * 8.
        self.assertEqual(m.WINDOW_RING_TOTAL // m.SPEC_SNAP_WIN_BYTES, 256)
        self.assertGreater(m.WINDOW_RING_TOTAL, 8 * m.SPEC_SNAP_WIN_BYTES)

    def test_page_geometry_mla_and_index_share_the_page(self):
        per = m.per_stream_ledger()
        self.assertEqual(per["pages_exact"], 3264)
        self.assertEqual(per["pages_conservative"], 3265)
        self.assertEqual(per["latent"], 300_810_240)
        self.assertEqual(per["index"], 71_024_640)
        self.assertEqual(per["kv"], 371_834_880)
        self.assertEqual(per["latent"] + per["index"], 3264 * 113_920)
        cons = per["conservative_kv_layout"]
        self.assertEqual((cons["pages"], cons["kv"]), (3265, 371_948_800))
        self.assertEqual(per["seq_host_greedy"], 819_200)
        self.assertEqual(per["seq_host_sampled"], 917_568)
        self.assertEqual(per["eng_hist_bytes"], 24)

    def test_8x409600_per_rank_and_generation_totals(self):
        per = m.per_stream_ledger()
        exact = m.kv_layout(per["pages_exact"] * 8)
        self.assertEqual(exact["pages"], 26_112)
        self.assertEqual(exact["kv"], 2_974_679_040)
        self.assertEqual(exact["latent"], 2_406_481_920)
        self.assertEqual(exact["index"], 568_197_120)
        cons = m.kv_layout(per["pages_conservative"] * 8)
        self.assertEqual(cons["pages"], 26_120)
        self.assertEqual(cons["kv"], 2_975_590_400)

    def test_default_http_max_tokens_changes_pages(self):
        self.assertEqual(m.pages_for(409_600, 8192, 0), 3264)
        self.assertEqual(m.pages_for(409_600, 8192, 9), 3265)
        self.assertEqual(m.pages_for(409_600, 32_768, 0), 3456)
        self.assertEqual(m.pages_for(409_600, 32_768, 9), 3457)
        res = m.simulate_page_admission(m.kv_pool_pages(3 << 30), 3456, 8)
        self.assertTrue(res["fits"])  # 27,648 <= 28,276 on 3 GiB

    def test_v7b_additions_accounted_separately(self):
        self.assertEqual(m.DIST_INDEX_HOST_BYTES, 6_983_680)
        self.assertEqual(m.dist_index_host_bytes(True, True), 13_967_360)
        self.assertEqual(m.dist_index_host_bytes(True, False), 0)
        self.assertEqual(m.graph_handle_bytes(True), 245_760)
        self.assertEqual(m.graph_handle_bytes(False), 0)
        self.assertEqual(m.mr_ffn_host_bytes(0), 0)
        self.assertGreater(m.mr_ffn_host_bytes(2), m.mr_ffn_host_bytes(1))
        self.assertEqual(m.DSPINE_HOST_STAGE_BYTES, 3_080_192)
        self.assertEqual(m.DSPINE_HOST_FIXED_BYTES, 9_371_648)
        c0, c1 = m.dspine_caches(0), m.dspine_caches(1)
        self.assertEqual(c0["total"], 1_041_041_408)
        self.assertEqual(c1["total"], 1_023_510_528)


class PoolAndGateTests(unittest.TestCase):
    def test_current_1gib_first_hard_gate_is_physical_kv_pool(self):
        cfg = m.CURRENT_1GIB
        self.assertEqual(m.kv_pool_pages(cfg.kv_pool_bytes), 9_425)
        self.assertEqual(m.kv_pool_allocated_bytes(cfg.kv_pool_bytes, False), 1_073_696_000)
        res = m.simulate_page_admission(9_425, 3264, 8)
        self.assertFalse(res["fits"])
        self.assertEqual(res["failing_stream_1based"], 3)
        self.assertEqual(res["failing_page_within_stream_1based"], 2898)
        self.assertEqual(res["short_pages"], 16_687)
        self.assertEqual(res["short_bytes"], 1_900_983_040)
        cons = m.simulate_page_admission(9_425, 3265, 8)
        self.assertEqual(cons["failing_page_within_stream_1based"], 2896)
        self.assertEqual(cons["short_pages"], 16_695)
        self.assertEqual(cons["short_bytes"], 1_901_894_400)
        gate = m.first_hard_gate(cfg)
        self.assertIn("runtime physical KV page pool", gate["name"])

    def test_control_plane_admission_and_quota_are_disconnected_from_pages(self):
        cfg = m.CURRENT_1GIB
        gates = m.gates_for_8x400k(cfg)
        by_name = {g["name"]: g for g in gates}
        self.assertTrue(by_name["control-plane logical active leases"]["pass"])
        self.assertEqual(8 * m.ACTIVE_SEQ_STATE_BYTES, 21_839_216)
        cp = m.software_checkpoint_charge(409_600)
        self.assertEqual(cp["charge_bytes"], 367_273_902)
        self.assertGreater(cp["charge_bytes"], cfg.logical_kv_limit // 4)
        self.assertFalse(by_name[
            "software PrefixCache user quota retention (soft, not execution gate)"
        ]["pass"])

    def test_four_gib_pool_fits_eight_but_not_twelve(self):
        usable = m.kv_pool_pages(4 << 30)
        self.assertEqual(usable, 37_701)
        eight = m.simulate_page_admission(usable, 3264, 8)
        self.assertTrue(eight["fits"])
        self.assertEqual(eight["margin_pages"], 11_589)
        self.assertEqual(eight["margin_bytes"], 1_320_218_880)
        eleven = m.simulate_page_admission(usable, 3264, 11)
        self.assertTrue(eleven["fits"])
        self.assertEqual(eleven["margin_pages"], 1_797)
        twelve = m.simulate_page_admission(usable, 3264, 12)
        self.assertFalse(twelve["fits"])
        self.assertEqual(twelve["failing_stream_1based"], 12)

    def test_three_gib_pool_holds_exactly_eight_streams(self):
        usable = m.kv_pool_pages(3 << 30)
        self.assertEqual(usable, 28_276)
        eight = m.simulate_page_admission(usable, 3264, 8)
        self.assertTrue(eight["fits"])
        self.assertEqual(eight["margin_pages"], 2_164)
        nine = m.simulate_page_admission(usable, 3264, 9)
        self.assertFalse(nine["fits"])

    def test_minimum_pool_has_zero_margin(self):
        usable = m.kv_pool_pages(m.MIN_POOL_8X400K.kv_pool_bytes)
        self.assertEqual(usable, 26_112)
        eight = m.simulate_page_admission(usable, 3264, 8)
        self.assertTrue(eight["fits"])
        self.assertEqual(eight["margin_pages"], 0)

    def test_quota_retention_ceilings(self):
        charge = m.software_checkpoint_charge(409_600)["charge_bytes"]
        self.assertEqual((1 << 30) // 4 // charge, 0)
        self.assertEqual((3 << 30) // 4 // charge, 2)
        self.assertEqual((4 << 30) // 4 // charge, 2)
        self.assertEqual(8 * charge, 2_938_191_216)

    def test_headroom_scenarios_derived_from_reported_anchor(self):
        current_delta = m.eight_stream_host_delta_estimate(users=1, cfg=m.CURRENT_1GIB)
        h1024 = m.headroom_rank0_gib(1024, current_delta["total_gib"], 0)
        self.assertTrue(h1024["passes_floor"])
        hmin = m.headroom_rank0_gib(2838, current_delta["total_gib"], 0)
        self.assertFalse(hmin["passes_floor"])
        h3g = m.headroom_rank0_gib(3072, current_delta["total_gib"], 0)
        self.assertFalse(h3g["passes_floor"])
        h4g = m.headroom_rank0_gib(4096, current_delta["total_gib"], 0)
        self.assertFalse(h4g["passes_floor"])
        self.assertLess(h4g["remaining_gib_est"], h3g["remaining_gib_est"])
        self.assertLess(h3g["remaining_gib_est"], hmin["remaining_gib_est"])
        # Even the reported 0.296877 GiB dynamic stress at the minimum pool fails.
        self.assertLess(4.788281 - (2838 - 1024) / 1024.0 - 0.296877, 3.0)

    def test_first_gate_shifts_after_pool_raise(self):
        gate = m.first_hard_gate_with_headroom(m.CURRENT_1GIB)
        self.assertIn("runtime physical KV page pool", gate["name"])
        for cfg in (m.MIN_POOL_8X400K, m.THREE_GIB_POOL, m.FOUR_GIB_POOL):
            gate = m.first_hard_gate_with_headroom(cfg)
            self.assertIn("3 GiB floor", gate["name"])
        self.assertEqual(m.kv_pool_pages(m.MIN_POOL_8X400K.kv_pool_bytes), 26_112)

    def test_eight_users_speculator_scales_host_delta(self):
        one = m.eight_stream_host_delta_estimate(users=1, cfg=m.CURRENT_1GIB)
        eight = m.eight_stream_host_delta_estimate(users=8, cfg=m.CURRENT_1GIB)
        self.assertEqual(eight["suffix_speculator_scopes"], 8 * 21_495_808)
        self.assertGreater(eight["total_gib"], one["total_gib"])


class EngramTests(unittest.TestCase):
    def test_engram_policy_matches_reported_pinned_and_tier1_rows(self):
        expected = {
            0: (2, 32_000_802, 200_718),
            1: (0, 32_000_210, 899_978),
            2: (1, 32_000_500, 899_876),
        }
        for rank, hot in enumerate(m.CURRENT_1GIB.engram_hot_bytes):
            e = m.engram_rank_ledger(rank, hot)
            self.assertEqual((e["family"], e["pin_rows"], e["tier1_rows"]), expected[rank])
            # Source struct-layout estimate should be near reported anon totals.
            self.assertAlmostEqual(e["engram_anon_est_gib"],
                                   m.REPORTED_ANCHORS["reported_engram_anon_gib"][rank],
                                   delta=0.02)
        self.assertEqual(m.engram_rank_ledger(0, 9_126_805_504)["pin_bytes"],
                         8_704_218_144)

    def test_engram_fixed_buffers_and_per_stream_state(self):
        self.assertEqual(m.ENGRAM_LANDING_BYTES, 71_303_168)
        self.assertEqual(m.ENGRAM_READER_STAGING_BYTES, 524_288)
        self.assertEqual(m.ENGRAM_TOKEN_MAP_BYTES, 517_120)
        self.assertEqual(m.ENGRAM_PREFETCH_JOB_IDS_BYTES, 2_097_152)
        self.assertEqual(m.per_stream_ledger()["eng_hist_bytes"], 24)
        # The rank-wide cache is shared by all 8 streams; do not multiply by 8.
        e = m.engram_rank_ledger(0, m.CURRENT_1GIB.engram_hot_bytes[0])
        self.assertGreater(e["engram_anon_est_bytes"], 8 * m.GIB)

    def test_engram_budget_below_reserve_allocates_nothing(self):
        e = m.engram_policy(0, 256 * m.MIB)
        self.assertEqual(e["pin_rows"], 0)
        self.assertEqual(e["tier1_rows"], 0)


class ColdArrivalSchedulerTests(unittest.TestCase):
    def _histories(self, common: int, length: int = 300):
        out = []
        for i in range(8):
            h = [0, 1][: common]
            if common > 2:
                h += [2] * (common - 2)
            h += [1000 + i] * (length - common)
            out.append(h)
        return out

    def test_zero_common_aligned_prefix_admits_all_eight(self):
        histories = self._histories(common=0)
        self.assertEqual(m.shared_aligned_prefix_tokens(histories[0], histories[1]), 0)
        res = m.admission_model(histories)
        self.assertEqual(res["admitted"], 8)
        self.assertEqual(res["deferred"], 0)
        cohorts = {m.cohort_key(7, h) for h in histories}
        self.assertEqual(len(cohorts), 8)

    def test_short_template_prefix_is_zero_page_aligned(self):
        # Common BOS/USER markers (2 tokens) are far below one 128-token page.
        histories = self._histories(common=2)
        self.assertEqual(m.shared_aligned_prefix_tokens(histories[0], histories[1]), 0)
        res = m.admission_model(histories)
        self.assertEqual(res["admitted"], 8)
        # A 100-token common template still aligns to zero complete pages.
        histories100 = self._histories(common=100)
        self.assertEqual(m.shared_aligned_prefix_tokens(histories100[0], histories100[1]), 0)

    def test_shared_full_pages_defer_same_scope_followers(self):
        histories = self._histories(common=256)
        self.assertEqual(m.shared_aligned_prefix_tokens(histories[0], histories[1]), 256)
        res = m.admission_model(histories)
        self.assertEqual(res["admitted"], 1)
        self.assertEqual(res["deferred"], 7)
        # Different tenant scope cannot defer or match.
        self.assertFalse(m.should_defer_for_live_prefix(
            histories[0], 0, False, 7, histories[1], 8))

    def test_shared_aligned_match_is_strictly_shorter_than_input(self):
        a = [1] * 256
        b = [1] * 256
        self.assertEqual(m.shared_aligned_prefix_tokens(a, b), 128)
        a257 = [1] * 257
        b257 = [1] * 257
        self.assertEqual(m.shared_aligned_prefix_tokens(a257, b257), 256)
        self.assertFalse(m.should_defer_for_live_prefix(
            [1] * 257, 256, False, 7, [1] * 257, 7))

    def test_first_cold_stream_runs_solo_before_mixed_gating(self):
        # No decode yet: a started prefill beats unstarted ones.
        active = [
            {"index": i, "seq_id": i + 1, "total": 409_600,
             "prefill_offset": 8192 if i == 0 else 0}
            for i in range(8)
        ]
        keys = [m.choose_prefill_rank_key(s, cursor=2, has_decode=False,
                                           cold=None, adaptive_mixed_all=False)
                for s in active]
        chosen = min(range(8), key=lambda i: keys[i])
        self.assertEqual(chosen, 0)
        # YOCO skip is unavailable while 8 streams are active and > chunk remains.
        self.assertFalse(m.prefill_can_yoco(8, False, 401_408, 8192, full_chunk=True))
        self.assertTrue(m.prefill_can_yoco(8, False, 8192, 8192, full_chunk=True))
        self.assertTrue(m.prefill_can_yoco(1, False, 401_408, 8192, full_chunk=True))
        self.assertFalse(m.prefill_can_yoco(1, True, 401_408, 8192, full_chunk=True))

    def test_adaptive_mixed_all_is_opt_in_and_primary_thresholds(self):
        self.assertFalse(m.adaptive_primary_eligible(5_680, False))
        self.assertTrue(m.adaptive_primary_eligible(409_600, False))
        self.assertTrue(m.adaptive_primary_eligible(1_024, True))
        self.assertTrue(m.adaptive_primary_eligible(5_680, True))
        self.assertFalse(m.adaptive_primary_eligible(1_023, True))
        self.assertFalse(m.adaptive_primary_eligible(33, True))

    def test_short_preemption_priority_and_default_round_robin(self):
        short = {"index": 0, "seq_id": 9, "total": 33, "prefill_offset": 0}
        cold_started = {"index": 1, "seq_id": 3, "total": 5_680,
                        "prefill_offset": 16}
        other = {"index": 2, "seq_id": 2, "total": 5_680, "prefill_offset": 0}
        k_short = m.choose_prefill_rank_key(short, 4, True, cold=1,
                                            adaptive_mixed_all=True)
        k_cold = m.choose_prefill_rank_key(cold_started, 4, True, cold=1,
                                           adaptive_mixed_all=True)
        self.assertLess(k_short, k_cold)
        # Default (false): mid-size non-short streams have no primary; both 5680
        # prompts tie and cursor/id order decides, so a short tool return can still
        # jump ahead only when a started cold primary sets prioritize_short.
        k_short_default = m.choose_prefill_rank_key(short, 4, True, cold=None,
                                                    adaptive_mixed_all=False)
        k_other_default = m.choose_prefill_rank_key(other, 4, True, cold=None,
                                                    adaptive_mixed_all=False)
        self.assertLess(k_short_default, k_other_default)

    def test_decode_window_tracking_has_two_blind_spots(self):
        self.assertTrue(m.decode_window_tracked(True, False))
        self.assertFalse(m.decode_window_tracked(False, False))  # no cold primary
        self.assertFalse(m.decode_window_tracked(True, True))    # chosen YOCO clears cold

    def test_wide_only_for_two_or_three_greedy_decodes(self):
        self.assertFalse(m.decode_wide_eligible(8, True))
        self.assertTrue(m.decode_wide_eligible(2, True))
        self.assertTrue(m.decode_wide_eligible(3, True))
        self.assertFalse(m.decode_wide_eligible(2, False))
        self.assertFalse(m.decode_wide_eligible(1, True))

    def test_s8_k_is_global_active_not_per_session(self):
        # Control plane caps concurrent suffix seeds at 32 (match >=10), 8 for 6-9.
        self.assertEqual(m.cp_seed_cap(8, 12, wide=False), 32)
        self.assertEqual(m.cp_seed_cap(8, 7, wide=False), 8)
        self.assertEqual(m.cp_seed_cap(8, 7, wide=True), 31)
        self.assertEqual(m.cp_seed_cap(8, 7, wide=True, template=True), 32)
        # Runtime verification re-caps with a global active count.
        self.assertEqual(m.runtime_draft_cap(8, True, 3, 4, suffix_hit=True), 16)
        self.assertEqual(m.runtime_draft_cap(8, True, 3, 4, suffix_hit=False), 0)
        self.assertEqual(m.runtime_draft_cap(3, True, 3, 4, suffix_hit=False), 4)
        self.assertEqual(m.runtime_draft_cap(8, True, 8, 4, suffix_hit=False), 4)
        self.assertEqual(m.runtime_draft_cap(8, True, 8, 4, suffix_hit=True), 512)
        # CP seed of 32 for match >=10 is truncated to 16 at active=8 by default.
        seed = m.cp_seed_cap(8, 12, wide=False)
        verified = min(seed, m.runtime_draft_cap(8, True, 3, 4, suffix_hit=True))
        self.assertEqual(verified, 16)
        # Backed-off suffix stream gets a probe only.
        self.assertEqual(m.runtime_draft_cap(8, True, 3, 4, suffix_hit=True,
                                             backed_off=True, probe_due=False), 0)
        self.assertEqual(m.runtime_draft_cap(8, True, 3, 4, suffix_hit=True,
                                             backed_off=True, probe_due=True), 1)

    def test_dspine2_hybrid_16_row_cap_starves_s8_extension(self):
        self.assertEqual(m.dspine2_hybrid_room(8, 0)["cur_rows"], 8)
        self.assertEqual(m.dspine2_hybrid_room(8, 0)["local_room"], 8)
        self.assertEqual(m.dspine2_hybrid_room(8, 1)["cur_rows"], 16)
        self.assertEqual(m.dspine2_hybrid_room(8, 1)["local_room"], 0)
        self.assertEqual(m.dspine2_hybrid_room(8, 2)["local_room"], 0)

    def test_total_spec_budget_invariants(self):
        # Any proposed per-session K must still fit kSpecBatchRows (576).
        self.assertLessEqual(8 * (1 + 16), m.SPEC_BATCH_ROWS)
        self.assertLessEqual(8 * (1 + 64), m.SPEC_BATCH_ROWS)
        # DSpine2 hybrid batch is capped at 16 rows / 15 drafts.
        self.assertLessEqual(m.dspine2_hybrid_room(8, 1)["cur_rows"], 16)


class PrefixRestoreTests(unittest.TestCase):
    def test_prefix_target_and_strict_less_lookup(self):
        self.assertEqual(m.prefix_target(409_600), 409_472)
        match = m.find_prefix_replay(409_472, 409_698)
        self.assertTrue(match["matched"])
        self.assertEqual(match["replay_rows"], 226)
        exact_repeat = m.find_prefix_replay(409_472, 409_600)
        self.assertTrue(exact_repeat["matched"])
        self.assertEqual(exact_repeat["replay_rows"], 128)
        equal = m.find_prefix_replay(409_472, 409_472)
        self.assertFalse(equal["matched"])
        short = m.find_prefix_replay(409_472, 409_471)
        self.assertFalse(short["matched"])

    def test_restore_copies_state_but_shares_pages_by_refcount(self):
        per = m.per_stream_ledger()
        # restore_prefix copies window + comp + draft state per restore.
        self.assertEqual(per["prefix_checkpoint_gpu_state"], 3_137_536)
        # 8 independent histories share zero page chains; each needs all pages.
        self.assertEqual(8 * per["pages_exact"], 26_112)
        self.assertEqual(8 * per["pages_conservative"], 26_120)
        self.assertEqual(per["prefix_checkpoint_host"], 143_872)
        # Prefix target pages for direct-mapped continuation are 3,199 pages.
        self.assertEqual(m.prefix_target(409_600) // 128, 3_199)

    def test_software_checkpoint_duplication_estimate(self):
        charge = m.software_checkpoint_charge(409_600)
        self.assertEqual(charge["full_pages"], 3_200)
        self.assertEqual(charge["charge_bytes"], 367_273_902)
        self.assertEqual(charge["control_plane_cache_host_est_bytes"], 9_856_000)
        # At 4 GiB logical quota default retains only 2 full checkpoints.
        self.assertEqual(2 * charge["charge_bytes"] <= (4 << 30) // 4, True)
        self.assertEqual(3 * charge["charge_bytes"] <= (4 << 30) // 4, False)

    def test_snapshot_preload_defaults_and_fresh_dir(self):
        # runtime_internal.hpp defaults: 64 files / 512 MiB preload budget.
        self.assertEqual(m.PREFIX_PRELOAD_MAX_FILES, 64)
        self.assertEqual(m.PREFIX_PRELOAD_BYTES, 512 * m.MIB)
        # A fresh empty directory loads nothing but still allocates 32 MiB host.
        self.assertTrue(m.CURRENT_1GIB.snapshot_dir_set)
        self.assertEqual(m.runtime_fixed_ledger(0, m.CURRENT_1GIB)["snapshot_host_buffer"],
                         m.SNAPSHOT_HOST_BUFFER_BYTES)
        self.assertEqual(m.SNAPSHOT_HOST_BUFFER_BYTES, 32 * m.MIB)

    def test_parked_sessions_retain_lease_and_pages(self):
        per = m.per_stream_ledger()
        # 8 parked 409600 sessions retain the same 26,112 physical pages.
        self.assertEqual(8 * m.ACTIVE_SEQ_STATE_BYTES, 21_839_216)
        self.assertEqual(8 * per["pages_exact"], 26_112)
        res = m.simulate_page_admission(m.kv_pool_pages(4 << 30), 3264, 8)
        self.assertTrue(res["fits"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
