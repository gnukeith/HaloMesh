#!/usr/bin/env python3
"""Executable checks for the D46 corrected D40 model (arm 1 launch config)."""

from __future__ import annotations

import sys
import unittest
from dataclasses import replace
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import residency_model as m  # noqa: E402


CFG = m.ACTUAL_ARM1


class BudgetAndAdmissionTests(unittest.TestCase):
    def test_logical_budget_and_physical_pool_mismatch(self):
        acct = m.logical_kv_accounting(CFG)
        self.assertEqual(acct["kv_limit_bytes"], 28_717_728_000)
        self.assertEqual(acct["user_quota_bytes"], 7_179_432_000)
        self.assertEqual(acct["gateway_engram_reserved_actual"], 0)
        self.assertEqual(acct["kv_limit_if_gateway_reserved_engram_bytes"], 20_664_664_320)
        self.assertEqual(acct["user_quota_if_gateway_reserved_engram_bytes"], 5_166_166_080)

        self.assertEqual(m.kv_pool_pages(CFG.kv_pool_bytes), 37_701)
        self.assertEqual(m.kv_pool_pages(CFG.kv_pool_bytes) * m.KV_PAGE_BYTES, 4_294_897_920)
        self.assertEqual(m.kv_pool_allocated_bytes(CFG.kv_pool_bytes, True), 4_295_011_840)
        self.assertEqual(m.kv_pool_allocated_bytes(CFG.kv_pool_bytes, True) - CFG.kv_pool_bytes, 44_544)
        self.assertEqual(m.kv_pool_2mib_bo_mib(CFG.kv_pool_bytes, True), 4098)
        self.assertEqual(m.kv_pool_2mib_bo_mib(CFG.kv_pool_bytes, False), 4096)
        # Logical quota exceeds the entire per-rank physical usable pool.
        self.assertGreater(acct["user_quota_bytes"], m.kv_pool_pages(CFG.kv_pool_bytes) * m.KV_PAGE_BYTES)
        self.assertGreater(acct["user_quota_if_gateway_reserved_engram_bytes"],
                           m.kv_pool_pages(CFG.kv_pool_bytes) * m.KV_PAGE_BYTES)
        self.assertEqual(8 * m.ACTIVE_SEQ_STATE_BYTES, 21_839_216)

    def test_checkpoint_quota_and_global_budget_under_actual_and_enforced_engram(self):
        cp = m.software_checkpoint_charge(409_600)
        self.assertEqual(cp["charge_bytes"], 367_273_902)
        self.assertEqual(cp["full_pages"], 3200)
        acct = m.logical_kv_accounting(CFG)
        self.assertEqual(acct["user_quota_bytes"] // cp["charge_bytes"], 19)
        self.assertEqual(acct["user_quota_if_gateway_reserved_engram_bytes"] // cp["charge_bytes"], 14)
        self.assertEqual(8 * cp["charge_bytes"], 2_938_191_216)
        self.assertLess(8 * cp["charge_bytes"], acct["user_quota_bytes"])
        self.assertLess(8 * cp["charge_bytes"], acct["user_quota_if_gateway_reserved_engram_bytes"])
        self.assertLess(8 * cp["charge_bytes"] + 8 * m.ACTIVE_SEQ_STATE_BYTES,
                        acct["kv_limit_bytes"])

    def test_actual_admission_has_no_hard_gate_and_scaling_limit(self):
        gates = m.admission_gates(CFG, streams=8)
        self.assertTrue(all(g["pass"] for g in gates))
        self.assertIsNone(m.first_hard_gate(CFG, streams=8)["name"])
        gate = next(g for g in gates if g["name"] == "runtime physical KV page pool")
        self.assertIn("26112", gate["detail"])
        self.assertIn("margin 11589", gate["detail"])

        fail = m.first_physical_pool_failure(CFG, max_tokens=8_192)
        self.assertEqual((fail["per_stream_pages"], fail["usable_pages"]), (3264, 37_701))
        self.assertEqual(fail["max_fit_streams"], 11)
        self.assertEqual(fail["failing_stream_1based"], 12)
        self.assertEqual(fail["failing_page_within_stream_1based"], 1798)
        self.assertEqual(fail["short_pages"], 1467)
        self.assertTrue(m.first_hard_gate(CFG, streams=11)["name"] is None)
        self.assertEqual(m.first_hard_gate(CFG, streams=12)["name"],
                         "runtime physical KV page pool")

        default_mt = m.first_physical_pool_failure(CFG, max_tokens=CFG.max_tokens_default)
        self.assertEqual(default_mt["per_stream_pages"], 3456)
        self.assertEqual(default_mt["max_fit_streams"], 10)
        self.assertEqual(default_mt["failing_stream_1based"], 11)
        self.assertEqual(default_mt["failing_page_within_stream_1based"], 3142)

    def test_stream_parameterization_not_hardcoded_pool_caps(self):
        g4 = next(g for g in m.admission_gates(CFG, streams=4)
                  if g["name"] == "runtime physical KV page pool")
        g8 = next(g for g in m.admission_gates(CFG, streams=8)
                  if g["name"] == "runtime physical KV page pool")
        self.assertIn("margin 24645", g4["detail"])
        self.assertIn("margin 11589", g8["detail"])
        d4 = m.host_delta_estimate(streams=4)
        d8 = m.host_delta_estimate(streams=8)
        self.assertEqual(2 * d4["seq_state"], d8["seq_state"])
        self.assertEqual(2 * d4["token_vector_triple"], d8["token_vector_triple"])
        self.assertEqual(d4["suffix_speculator_scopes"], d8["suffix_speculator_scopes"])

    def test_dynamic_limits_actual_values(self):
        limits = m.dynamic_limits(CFG)
        expected = {
            "max_batch_seqs_worker": 64,
            "scheduler_max_seqs": 256,
            "hm_step_max_slots": 256,
            "runtime_prefix_slots": 128,
            "parked_sessions_default": 128,
            "session_ttl_secs_default": 300,
            "max_context_tokens": 1_048_576,
            "http_max_tokens_default": 32_768,
            "http_max_tokens_limit": 384_000,
            "http_max_body_bytes": 16 * m.MIB,
            "page_table_stride_pages": 8192,
            "max_staged_rows": 8192,
            "prefill_ring_tokens": 8192,
            "spec_batch_rows": 576,
            "spec_max_drafts": 512,
            "spec_max_rows": 513,
            "dspine2_k_default": 8,
            "dspine2_hybrid_max_rows": 16,
            "rdma_ring_slots": 8,
            "mixed_prefill_min": 128,
            "mixed_prefill_max": 512,
            "step_budget_ms": 250,
            "solo_prefill_chunk": 8192,
            "engram_tier1_cap_rows_per_layer": 10_000_000,
        }
        for key, value in expected.items():
            self.assertEqual(limits[key], value, key)
        self.assertFalse(CFG.snapshot_dir_set)
        self.assertEqual(m.SNAPSHOT_HOST_BUFFER_BYTES, 32 * m.MIB)


class PageBoundAndRollbackTests(unittest.TestCase):
    def test_page_bound_has_no_implicit_rollback(self):
        self.assertEqual(m.pages_for(409_600, 8_192), 3264)
        self.assertEqual(m.pages_for(409_600, 8_192, 0), 3264)
        self.assertEqual(m.pages_for(409_600, 8_192, 9), 3265)
        self.assertEqual(m.pages_for(409_600, 32_768), 3456)
        self.assertEqual(m.pages_for(409_600, 32_768, 9), 3457)
        s = m.per_stream_ledger()
        self.assertEqual(s["rollback_tokens"], 0)
        self.assertEqual(s["pages_exact"], 3264)
        self.assertEqual(s["pages_with_explicit_rollback"], 3264)
        self.assertEqual(s["layout_exact"]["latent"], 300_810_240)
        self.assertEqual(s["layout_exact"]["index"], 71_024_640)
        self.assertEqual(s["layout_exact"]["kv"], 371_834_880)
        s9 = m.per_stream_ledger(rollback_tokens=9)
        self.assertEqual(s9["pages_with_explicit_rollback"], 3265)
        self.assertEqual(s9["layout_with_explicit_rollback"]["kv"], 371_948_800)

    def test_verify_transient_rows_never_exceed_exact_bound(self):
        # K=512 repeated; verify_plan caps each step at 513 rows and remaining output.
        steps = [512] * 64 + [16, 8, 4, 1]
        self.assertEqual(m.simulate_decode_pages(409_600, 8_192, steps), 3264)
        self.assertEqual(m.simulate_decode_pages(409_600, 32_768, steps), 3456)
        self.assertEqual(m.simulate_decode_pages(409_600, 8_192, [1] * 20), 3201)
        # Small output bound: out_rem caps verify rows.
        self.assertEqual(m.spec_verify_plan_rows(512, 409_600, 1, 3), 2)
        self.assertEqual(m.spec_verify_plan_rows(512, 409_600, 1, 1), 0)

    def test_explicit_rollback_changes_counts_only_when_requested(self):
        fail0 = m.first_physical_pool_failure(CFG, max_tokens=8_192, rollback_tokens=0)
        fail9 = m.first_physical_pool_failure(CFG, max_tokens=8_192, rollback_tokens=9)
        self.assertEqual(fail0["per_stream_pages"], 3264)
        self.assertEqual(fail9["per_stream_pages"], 3265)
        self.assertEqual(fail0["max_fit_streams"], 11)
        self.assertEqual(fail9["max_fit_streams"], 11)
        self.assertEqual(fail0["failing_page_within_stream_1based"], 1798)
        self.assertEqual(fail9["failing_page_within_stream_1based"], 1787)
        gate9 = next(g for g in m.admission_gates(CFG, streams=8, rollback_tokens=9)
                     if g["name"] == "runtime physical KV page pool")
        self.assertIn("margin 11581", gate9["detail"])

    def test_per_stream_host_state_and_prefix_checkpoint_exact(self):
        s = m.per_stream_ledger(sampled=True)
        self.assertEqual(s["seq_host_greedy"], 819_200)
        self.assertEqual(s["seq_host_sampled"], 917_568)
        self.assertEqual(s["prefix_target_tokens"], 409_472)
        self.assertEqual(s["prefix_checkpoint_pages"], 3199)
        self.assertEqual(s["prefix_checkpoint_host"], 143_868)
        self.assertEqual(s["prefix_checkpoint_gpu_state"], 3_137_536)
        self.assertEqual(s["eng_hist_bytes"], 24)


class SchedulerPolicyTests(unittest.TestCase):
    def _histories(self, common: int, length: int = 300):
        out = []
        for i in range(8):
            h = ([0, 1] if common >= 2 else []) + [2] * max(0, common - 2)
            h += [1000 + i] * (length - common)
            out.append(h)
        return out

    def test_independent_eight_cold_arrivals_admit(self):
        histories = self._histories(common=0)
        self.assertEqual(m.shared_aligned_prefix_tokens(histories[0], histories[1]), 0)
        res = m.admission_model(histories)
        self.assertEqual((res["admitted"], res["deferred"]), (8, 0))
        self.assertEqual(len({m.cohort_key(7, h) for h in histories}), 8)
        # A common template shorter than one 128-token page is not shared.
        short = self._histories(common=100)
        self.assertEqual(m.shared_aligned_prefix_tokens(short[0], short[1]), 0)
        self.assertEqual(m.admission_model(short)["admitted"], 8)

    def test_shared_page_defers_and_strict_shorter_rule(self):
        histories = self._histories(common=256)
        self.assertEqual(m.shared_aligned_prefix_tokens(histories[0], histories[1]), 256)
        self.assertEqual(m.admission_model(histories)["admitted"], 1)
        self.assertEqual(m.admission_model(histories)["deferred"], 7)
        equal = [1] * 256
        self.assertEqual(m.shared_aligned_prefix_tokens(equal, equal), 128)
        self.assertFalse(m.should_defer_for_live_prefix([1] * 257, 256, False, 7, [1] * 257, 7))
        self.assertFalse(m.should_defer_for_live_prefix(histories[0], 0, False, 7, histories[1], 8))

    def test_adaptive_mixed_all_actual_flag(self):
        # Actual arm 1 sets HALOMESH_ADAPTIVE_MIXED_ALL=1.
        self.assertTrue(CFG.adaptive_mixed_all)
        self.assertTrue(m.adaptive_primary_eligible(409_600, True))
        self.assertTrue(m.adaptive_primary_eligible(5_680, True))
        self.assertTrue(m.adaptive_primary_eligible(1_024, True))
        self.assertFalse(m.adaptive_primary_eligible(1_023, True))
        self.assertFalse(m.adaptive_primary_eligible(5_680, False))
        self.assertTrue(m.adaptive_primary_eligible(409_600, False))

        # Primary exists while any >=1024 prefill remains; YOCO filter still clears it.
        self.assertTrue(m.decode_window_tracked(True, False))
        self.assertFalse(m.decode_window_tracked(True, True))
        self.assertFalse(m.decode_window_tracked(False, False))
        # Pure decode uses record_if_active without a new begin_step; stale step skips.
        self.assertFalse(m.pure_decode_record_if_active(window_step=10, step_id=11))
        self.assertTrue(m.pure_decode_record_if_active(window_step=11, step_id=11))

    def test_pure_batch_choice_and_yoco_gating(self):
        active = [
            {"index": i, "seq_id": i + 1, "total": 409_600,
             "prefill_offset": 8192 if i == 0 else 0}
            for i in range(8)
        ]
        keys = [m.choose_prefill_rank_key(s, cursor=2, has_decode=False,
                                           cold=None, adaptive_mixed_all=True)
                for s in active]
        self.assertEqual(min(range(8), key=lambda i: keys[i]), 0)
        self.assertFalse(m.prefill_can_yoco(8, False, 401_408, 8192, full_chunk=True))
        self.assertTrue(m.prefill_can_yoco(8, False, 8192, 8192, full_chunk=True))
        self.assertTrue(m.prefill_can_yoco(1, False, 401_408, 8192, full_chunk=True))
        self.assertFalse(m.prefill_can_yoco(1, True, 401_408, 8192, full_chunk=True))

    def test_wide_only_in_pure_decode_two_or_three_greedy(self):
        self.assertFalse(m.decode_wide_eligible(8, True))
        self.assertTrue(m.decode_wide_eligible(2, True))
        self.assertTrue(m.decode_wide_eligible(3, True))
        self.assertFalse(m.decode_wide_eligible(2, False))
        self.assertTrue(m.decode_wide_allowed(2, True, True))
        self.assertFalse(m.decode_wide_allowed(2, False, True))
        self.assertFalse(m.decode_wide_allowed(4, True, True))


class EngramTests(unittest.TestCase):
    def test_actual_engram_policy_disables_tier0_and_caps_tier1(self):
        for rank, hot in enumerate((8_053_063_680, 8_589_934_592, 8_589_934_592)):
            e = m.engram_rank_ledger(rank, hot)
            self.assertIsNone(e["family"])
            self.assertEqual(e["pin_rows"], 0)
            self.assertEqual(e["tier1_rows"], 10_000_000)
            self.assertEqual(e["map_entries"], 33_554_432)
            self.assertEqual(e["ghost_map_entries"], 8_388_608)
            self.assertEqual(e["ghost_rows"], 2_500_000)
            self.assertEqual(e["per_layer"], 3_741_088_640)
            self.assertEqual(e["engram_anon_est_bytes"], 7_482_177_280)
            self.assertAlmostEqual(e["engram_anon_est_gib"], 6.968320608139038, places=9)
            self.assertLess(e["engram_anon_est_bytes"], hot)
        self.assertEqual(8_053_063_680 - 7_482_177_280, 570_886_400)
        self.assertEqual(8_589_934_592 - 7_482_177_280, 1_107_757_312)

    def test_engram_layout_reprices_old_reported_anchors(self):
        expected = {
            0: (2, 32_000_802, 200_718, 8.2407),
            1: (0, 32_000_210, 899_978, 8.6990),
            2: (1, 32_000_500, 899_876, 8.6991),
        }
        hots = (9_126_805_504, 9_663_676_416, 9_663_676_416)
        for rank, hot in enumerate(hots):
            e = m.engram_rank_ledger(rank, hot)
            family, pin_rows, tier1, reported = expected[rank]
            self.assertEqual((e["family"], e["pin_rows"], e["tier1_rows"]),
                             (family, pin_rows, tier1))
            self.assertAlmostEqual(e["engram_anon_est_gib"], reported, delta=0.0002)
        self.assertEqual(m.engram_rank_ledger(0, hots[0])["pin_bytes"], 8_704_218_144)
        self.assertEqual(m.engram_tier1_alloc_estimate(200_718)["ghost_entry_bytes"], 24)

    def test_engram_below_reserve_allocates_nothing(self):
        e = m.engram_rank_ledger(0, 256 * m.MIB)
        self.assertEqual((e["pin_rows"], e["tier1_rows"], e["engram_anon_est_bytes"]), (0, 0, 0))


class AllocationLedgerTests(unittest.TestCase):
    def test_workspace_and_fixed_source_constants(self):
        self.assertEqual(m.workspace_arena(0)["total"], 5_130_211_840)
        self.assertEqual(m.workspace_arena(1)["total"], 5_130_197_504)
        self.assertEqual(m.workspace_arena(2)["total"], 5_130_197_504)
        self.assertEqual(m.workspace_arena(0)["prefix"], 401_604_608)
        self.assertEqual(m.staging_bytes(True), 94_284_288)
        self.assertEqual(m.dspine_caches(0)["total"], 1_041_041_408)
        self.assertEqual(m.dspine_caches(1)["total"], 1_023_510_528)
        self.assertEqual(m.DSPINE2_HOST_FIXED_BYTES, 9_371_648)
        self.assertEqual(m.RDMA_FIXED_BYTES, 2_684_657_664)
        self.assertEqual(m.EXPERT_DESC_AND_ERROR_BYTES, 3_024_916)
        self.assertEqual(m.DIST_INDEX_SCRATCH_WORDS, 1_745_920)
        self.assertEqual(m.DIST_INDEX_HOST_BYTES, 6_983_680)
        self.assertEqual(m.mr_ffn_host_bytes(0), 0)
        self.assertEqual(m.mr_ffn_host_bytes(1), 33_280)
        self.assertEqual(m.mr_ffn_host_bytes(2), 798_720)
        self.assertEqual(m.graph_handle_bytes(True), 245_760)
        self.assertEqual(m.graph_handle_bytes(False), 0)

    def test_actual_rank_fixed_ledger_and_projection(self):
        r0 = m.projected_rank_ledger(0, CFG)
        r1 = m.projected_rank_ledger(1, CFG)
        f0, f1 = r0["fixed"], r1["fixed"]
        self.assertEqual(f0["total_excl_model_weights_and_engram_caches"], 13_275_290_172)
        self.assertEqual(f1["total_excl_model_weights_and_engram_caches"], 13_257_744_956)
        self.assertEqual(f0["kv_pool_alloc"], 4_295_011_840)
        self.assertEqual(f0["kv_usable_bytes"], 4_294_897_920)
        self.assertEqual(f0["kv_guard_page_bytes"], 113_920)
        self.assertEqual(f0["kv_refcount_and_freelist"], 301_608)  # guard not in vectors
        self.assertEqual(f0["dist_index_host"], 13_967_360)
        self.assertEqual(f0["mr_ffn_host"], 33_280)
        self.assertEqual(f0["decode_graph_handles"], 245_760)
        self.assertEqual(f0["snapshot_host_buffer"], 0)
        self.assertEqual(f0["engram_reader_staging"] + f0["engram_token_map"]
                         + f0["engram_prefetch_job_ids"], 3_138_560)
        self.assertEqual(r0["projected_total_excl_weights_est"], 20_757_467_452)
        self.assertEqual(r1["projected_total_excl_weights_est"], 20_739_922_236)
        add = m.config_host_additions(CFG)
        self.assertEqual(add["total"], 14_246_400)

    def test_reference_d40_template_differs_as_expected(self):
        ref = m.projected_rank_ledger(0, m.CURRENT_1GIB_REFERENCE)
        self.assertEqual(ref["fixed"]["snapshot_host_buffer"], 32 * m.MIB)
        self.assertEqual(ref["fixed"]["kv_pool_alloc"], 1_073_696_000)
        self.assertEqual(ref["fixed"]["dist_index_host"], 0)
        self.assertEqual(ref["fixed"]["mr_ffn_host"], 0)
        self.assertEqual(ref["fixed"]["decode_graph_handles"], 0)
        self.assertIn("runtime physical KV page pool",
                      m.first_hard_gate(m.CURRENT_1GIB_REFERENCE, streams=8)["name"])


class HeadroomProjectionTests(unittest.TestCase):
    def test_projection_matches_calibrated_terms_and_is_labelled_unmeasured(self):
        p = m.headroom_projection(CFG, streams=8, users=1)
        self.assertEqual(p["classification"], "projection_from_stale_anchor_not_measured")
        self.assertFalse(p["measured"])
        self.assertEqual(p["actual_2mib_bo_mib"], 4098)
        self.assertAlmostEqual(p["pool_delta_2mib_gib"], -3074 / 1024, places=12)
        self.assertAlmostEqual(p["anchor_engram_est_gib"], 8.240743063390255, places=9)
        self.assertAlmostEqual(p["actual_engram_est_gib"], 6.968320608139038, places=9)
        self.assertAlmostEqual(p["engram_delta_gib"], 1.2724224552512169, places=9)
        self.assertAlmostEqual(p["config_host_additions"]["total_gib"], 14_246_400 / m.GIB, places=12)
        self.assertEqual(p["dynamic_host_delta"]["software_checkpoints_retained"], 8)
        self.assertEqual(p["dynamic_host_delta"]["total"], 148_156_896)
        self.assertAlmostEqual(p["projected_remaining_gib_2mib"], 2.907500474494457, places=9)
        self.assertAlmostEqual(p["projected_remaining_gib_raw"], 2.909369437736034, places=9)
        self.assertAlmostEqual(p["margin_vs_floor_gib_2mib"], -0.09249952550554319, places=9)
        self.assertFalse(p["passes_floor_projection"])
        # Anchor postlow base is a stale measurement at another config.
        self.assertEqual(p["anchor"]["pool_mib"], 1024)
        self.assertFalse(p["anchor"]["pool_hip_graphs"])

    def test_projection_scales_with_streams_and_users_but_not_gate(self):
        p1 = m.headroom_projection(CFG, streams=8, users=1)
        p4 = m.headroom_projection(CFG, streams=4, users=1)
        p8u = m.headroom_projection(CFG, streams=8, users=8)
        p_greedy = m.headroom_projection(CFG, streams=8, users=1, sampled=False)
        self.assertGreater(p4["projected_remaining_gib_2mib"], p1["projected_remaining_gib_2mib"])
        self.assertLess(p8u["projected_remaining_gib_2mib"], p1["projected_remaining_gib_2mib"])
        self.assertGreater(p_greedy["projected_remaining_gib_2mib"],
                           p1["projected_remaining_gib_2mib"])
        self.assertIsNone(m.first_hard_gate(CFG, streams=8)["name"])


class DraftCapPolicyTests(unittest.TestCase):
    def test_draft_cap_actual_source_states(self):
        self.assertEqual(m.draft_cap(1, True, 8, 3, False, True, False, 3.0), 512)
        self.assertEqual(m.draft_cap(8, False, 8, 3, False, True, False, 3.0), 512)
        self.assertEqual(m.draft_cap(8, True, 8, 3, True, False, False, 3.0), 512)
        self.assertEqual(m.draft_cap(8, True, 3, 3, True, False, False, 3.0), 16)
        self.assertEqual(m.draft_cap(8, True, 8, 3, True, True, False, 3.0), 0)
        self.assertEqual(m.draft_cap(8, True, 8, 3, True, True, True, 3.0), 1)
        self.assertEqual(m.draft_cap(8, True, 8, 3, False, False, False, 3.0), 3)
        self.assertEqual(m.draft_cap(8, True, 8, 3, False, False, False, 2.3), 2)
        self.assertEqual(m.draft_cap(8, True, 8, 3, False, False, False, 2.31), 3)
        self.assertEqual(m.draft_cap(8, True, 8, 3, False, False, False, 1.75), 2)
        self.assertEqual(m.draft_cap(8, True, 8, 3, False, False, False, 1.749), 1)
        self.assertEqual(m.draft_cap(8, True, 8, 0, False, False, False, 3.0), 0)
        self.assertEqual(m.draft_cap(8, True, 3, 3, False, False, False, 3.0), 0)
        self.assertEqual(m.draft_cap(8, True, 8, 3, False, True, True, 3.0), 1)
        self.assertEqual(m.draft_cap(8, True, 8, 3, False, True, False, 3.0), 0)

    def test_cp_caps_and_internal_ngram_caps(self):
        self.assertEqual(m.cp_seed_cap(1, 16, False, False, 512), 512)
        self.assertEqual(m.cp_seed_cap(1, 12, False, False, 512), 256)
        self.assertEqual(m.cp_seed_cap(1, 7, False, False, 512), 48)
        self.assertEqual(m.cp_seed_cap(1, 5, False, False, 512), 12)
        self.assertEqual(m.cp_seed_cap(2, 12, True, False, 512), 32)
        self.assertEqual(m.cp_seed_cap(2, 7, True, False, 512), 31)
        self.assertEqual(m.cp_seed_cap(2, 7, False, False, 512), 8)
        self.assertEqual(m.cp_seed_cap(8, 5, False, False, 512), 0)
        self.assertEqual(m.cp_seed_cap(8, 12, False, True, 512), 32)
        self.assertEqual(m.ngram_internal_cap(12), 512)
        self.assertEqual(m.ngram_internal_cap(7), 48)
        self.assertEqual(m.ngram_internal_cap(5), 24)

    def test_internal_match_adoption_fallback(self):
        # n=5, ema 3.0 < 5: internal suffix wins.
        r = m.effective_draft_caps(CFG, [m.PredictionSpec("suffix_internal", match_len=5,
                                                          seed_len=5, ema_accept=3.0)] * 2)
        self.assertEqual(r["effective"], [5, 5])
        self.assertEqual(r["kinds"], ["suffix_internal", "suffix_internal"])
        # n=5, ema 5.5 not < 5 and n<6: falls through to learned (K=3).
        r2 = m.effective_draft_caps(CFG, [m.PredictionSpec("suffix_internal", match_len=5,
                                                           seed_len=5, ema_accept=5.5)] * 2)
        self.assertEqual(r2["effective"], [3, 3])
        self.assertEqual(r2["kinds"], ["learned", "learned"])


class EffectiveKTests(unittest.TestCase):
    def _caps(self, specs, **kwargs):
        return m.effective_draft_caps(CFG, specs, **kwargs)

    def test_pure_decode_k_for_1_2_4_8(self):
        long_cp = m.PredictionSpec("suffix_cp", match_len=16)
        mid_cp = m.PredictionSpec("suffix_cp", match_len=7)
        internal = m.PredictionSpec("suffix_internal", match_len=12)
        learned = m.PredictionSpec("learned", ema_accept=3.0)

        self.assertEqual(self._caps([long_cp])["effective"], [512])
        self.assertEqual(self._caps([m.PredictionSpec("suffix_cp", match_len=12)])["effective"], [256])
        self.assertEqual(self._caps([m.PredictionSpec("suffix_cp", match_len=7)])["effective"], [48])
        self.assertEqual(self._caps([internal])["effective"], [512])
        self.assertEqual(self._caps([learned])["effective"], [8])

        self.assertEqual(self._caps([learned] * 2)["effective"], [3, 3])
        self.assertEqual(self._caps([long_cp] * 2)["effective"], [32, 32])
        wide_mid = m.PredictionSpec("suffix_cp", match_len=7, wide=True)
        self.assertEqual(self._caps([wide_mid] * 2)["effective"], [31, 31])
        self.assertEqual(self._caps([mid_cp] * 2)["effective"], [8, 8])
        self.assertEqual(self._caps([internal] * 2)["effective"], [287, 287])

        self.assertEqual(self._caps([learned] * 4)["effective"], [3, 3, 3, 3])
        self.assertEqual(self._caps([long_cp] * 4)["effective"], [32, 32, 32, 32])
        self.assertEqual(self._caps([mid_cp] * 4)["effective"], [8, 8, 8, 8])
        self.assertEqual(self._caps([internal] * 4)["effective"], [143, 143, 143, 143])

        self.assertEqual(self._caps([learned] * 8)["effective"], [3] * 8)
        self.assertEqual(self._caps([long_cp] * 8)["effective"], [32] * 8)
        self.assertEqual(self._caps([mid_cp] * 8)["effective"], [8] * 8)
        self.assertEqual(self._caps([internal] * 8)["effective"], [71] * 8)

    def test_suffix_limit_128_sensitivity(self):
        cfg128 = m.SOURCE_SUFFIX_DEFAULT
        cp = m.PredictionSpec("suffix_cp", match_len=16)
        internal = m.PredictionSpec("suffix_internal", match_len=12)
        for decoders, expected_cp, expected_int in (
            (1, [128], [128]), (2, [32, 32], [128, 128]),
            (4, [32] * 4, [128] * 4), (8, [32] * 8, [71] * 8),
        ):
            r = m.effective_draft_caps(cfg128, [cp] * decoders)
            self.assertEqual(r["effective"], expected_cp)
            r2 = m.effective_draft_caps(cfg128, [internal] * decoders)
            self.assertEqual(r2["effective"], expected_int)

    def test_mixed_prefill_budget_truncates_per_session_k(self):
        cp = m.PredictionSpec("suffix_cp", match_len=12)
        internal = m.PredictionSpec("suffix_internal", match_len=12)
        learned3 = m.PredictionSpec("learned", ema_accept=3.0)
        learned8 = m.PredictionSpec("learned", ema_accept=3.0)
        for decoders, budget, cp_expected, int_expected, l3, l8 in (
            (1, 63, [63], [63], [8], [8]),
            (2, 62, [31, 31], [31, 31], [3, 3], [8, 8]),
            (4, 60, [15] * 4, [15] * 4, [3] * 4, [8] * 4),
            (8, 56, [7] * 8, [7] * 8, [3] * 8, [7] * 8),
        ):
            r = self._caps([cp] * decoders, prefill_rows=512)
            self.assertEqual((r["budget"], r["effective"]), (budget, cp_expected))
            self.assertEqual(self._caps([internal] * decoders, prefill_rows=512)["effective"],
                             int_expected)
            self.assertEqual(self._caps([learned3] * decoders, prefill_rows=512)["effective"], l3)
            self.assertEqual(self._caps([learned8] * decoders, prefill_rows=512,
                                        adaptive=False)["effective"], l8)
            if sum(cp_expected) + decoders + 512 == 576:
                self.assertTrue(r["verify"])
                self.assertEqual(r["total_rows"], 576)

    def test_mixed_prefill_intermediate_chunks_and_row_exhaustion(self):
        cp = m.PredictionSpec("suffix_cp", match_len=12)
        cp8 = m.PredictionSpec("suffix_cp", match_len=7)
        internal = m.PredictionSpec("suffix_internal", match_len=12)
        self.assertEqual(self._caps([cp] * 8, prefill_rows=384)["effective"], [23] * 8)
        self.assertEqual(self._caps([internal] * 8, prefill_rows=384)["effective"], [23] * 8)
        self.assertEqual(self._caps([cp8] * 8, prefill_rows=384)["effective"], [8] * 8)
        self.assertEqual(self._caps([cp] * 8, prefill_rows=256)["effective"], [32] * 8)
        self.assertEqual(self._caps([internal] * 8, prefill_rows=256)["effective"], [39] * 8)
        at_cap = self._caps([cp] * 64, prefill_rows=512)
        self.assertFalse(at_cap["verify"])
        self.assertEqual(at_cap["effective"], [0] * 64)
        self.assertEqual(at_cap["total_rows"], 576)

    def test_adaptive_states_max_active_multi_k_and_off(self):
        learned = m.PredictionSpec("learned", ema_accept=3.0)
        cp = m.PredictionSpec("suffix_cp", match_len=12)
        internal = m.PredictionSpec("suffix_internal", match_len=12)

        for s in (1, 2, 4, 8):
            off = self._caps([learned] * s, adaptive=False)["effective"]
            self.assertEqual(off, [8] * s)
            self.assertEqual(self._caps([cp] * s, adaptive=False)["effective"],
                             self._caps([cp] * s)["effective"])
            self.assertEqual(self._caps([internal] * s, adaptive=False)["effective"],
                             self._caps([internal] * s)["effective"])

        self.assertEqual(self._caps([learned] * 2, max_active=3)["effective"], [3, 3])
        self.assertEqual(self._caps([learned] * 4, max_active=3)["effective"], [0] * 4)
        self.assertEqual(self._caps([learned] * 8, max_active=3)["effective"], [0] * 8)
        self.assertEqual(self._caps([cp] * 2, max_active=3)["effective"], [32, 32])
        self.assertEqual(self._caps([cp] * 4, max_active=3)["effective"], [16] * 4)
        self.assertEqual(self._caps([cp] * 8, max_active=3)["effective"], [16] * 8)
        self.assertEqual(self._caps([internal] * 8, max_active=3)["effective"], [16] * 8)

        self.assertEqual(self._caps([learned] * 4, multi_k=0)["effective"], [0] * 4)
        self.assertEqual(self._caps([learned] * 4, multi_k=1)["effective"], [1] * 4)
        self.assertEqual(self._caps([learned] * 4, multi_k=2)["effective"], [2] * 4)

        # Backoff applies only when adaptive is on and active > 1.
        backed = m.PredictionSpec("suffix_cp", match_len=16, backed_off=True, probe_due=False)
        probe = replace(backed, probe_due=True)
        self.assertEqual(self._caps([backed] * 4)["effective"], [0] * 4)
        self.assertEqual(self._caps([probe] * 4)["effective"], [1] * 4)
        self.assertEqual(self._caps([backed] * 4, adaptive=False)["effective"], [32] * 4)
        self.assertEqual(self._caps([backed])["effective"], [512])

    def test_output_remaining_and_context_limit_caps(self):
        cp = m.PredictionSpec("suffix_cp", match_len=16)
        r = self._caps([cp] * 2, remaining_tokens=3)
        self.assertEqual(r["effective"], [2, 2])
        r2 = self._caps([cp], remaining_tokens=1)
        self.assertEqual((r2["effective"], r2["verify"]), ([0], False))
        r3 = self._caps([cp] * 2, context_remaining=2)
        self.assertEqual(r3["effective"], [1, 1])

    def test_dspine2_hybrid_extension_bounds(self):
        self.assertEqual(m.hybrid_extension_bounds(CFG, [8])["max_total_drafts"], [15])
        h2 = m.hybrid_extension_bounds(CFG, [3, 3])
        self.assertEqual((h2["room"], h2["max_extensions"], h2["max_total_drafts"]),
                         (8, [8, 0], [11, 3]))
        self.assertEqual(h2["max_total_rows"], 16)
        self.assertEqual(m.hybrid_extension_bounds(CFG, [8, 8])["room"], 0)
        self.assertEqual(m.hybrid_extension_bounds(CFG, [3, 3, 3, 3])["room"], 0)
        self.assertEqual(m.hybrid_extension_bounds(CFG, [1] * 8)["room"], 0)
        h4 = m.hybrid_extension_bounds(CFG, [1] * 4)
        self.assertEqual(h4["max_extensions"], [8, 0, 0, 0])
        self.assertEqual(h4["max_total_drafts"], [9, 1, 1, 1])
        hb = m.hybrid_extension_bounds(CFG, [3, 3], backed_off=[True, False])
        self.assertEqual(hb["max_extensions"], [0, 8])
        no_suffix = replace(CFG, runtime_suffix_max_k=0)
        self.assertFalse(m.hybrid_extension_bounds(no_suffix, [3, 3])["active"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
