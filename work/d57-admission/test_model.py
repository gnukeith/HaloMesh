#!/usr/bin/env python3
"""Synthetic tests for work/d57-admission/admission_model.py."""
import unittest

import admission_model as m


class D57ModelTests(unittest.TestCase):
    def test_logical_physical_occupancy(self):
        a = m.logical_kv_accounting()
        self.assertEqual(a["kv_limit_bytes"], 28_717_728_000)
        self.assertEqual(a["user_quota_bytes"], 7_179_432_000)
        self.assertEqual(a["kv_limit_if_gateway_reserved_engram_bytes"], 20_664_664_320)
        self.assertEqual(a["user_quota_if_gateway_reserved_engram_bytes"], 5_166_166_080)
        self.assertEqual(a["gateway_engram_reserved_actual"], 0)
        self.assertEqual(a["physical_usable_pages"], 37_701)
        self.assertEqual(a["physical_usable_bytes"], 4_294_897_920)
        self.assertEqual(a["physical_allocated_bytes_including_guard"], 4_295_011_840)
        self.assertEqual(a["physical_allocation_above_4gib_bytes"], 44_544)
        self.assertEqual(a["physical_2mib_bo_projection_mib"], 4098)
        self.assertEqual(a["kv_refcount_and_freelist_bytes"], 301_608)

    def test_engram_layout_and_unmeasured_headroom(self):
        e = m.engram_occupancy()
        self.assertEqual(e["tier0_pin_rows"], 0)
        self.assertEqual(e["tier1_rows_rank0"], 10_000_000)
        self.assertEqual(e["tier1_rows_workers"], 10_000_000)
        self.assertEqual(e["layout_estimate_bytes"], 7_482_177_280)
        self.assertEqual(e["gateway_headroom_bytes"], 570_886_400)
        self.assertEqual(e["worker_headroom_bytes"], 1_107_757_312)
        self.assertFalse(e["measured"])
        a = m.admission_audit()
        self.assertFalse(a["measured_free_memory"])
        self.assertAlmostEqual(a["headroom_margin_gib_unmeasured"], -0.0925)

    def test_eight_stream_completion_budget_and_fit_limits(self):
        b = m.completion_budget()
        self.assertEqual(b["processed_peak"], 417_791)
        self.assertEqual(b["pages_per_stream"], 3_264)
        self.assertTrue(b["context_ok"])
        self.assertTrue(b["page_table_ok"])
        e = m.eight_stream_budget()
        self.assertEqual(e["pages_needed"], 26_112)
        self.assertEqual(e["payload_bytes"], 2_974_679_040)
        self.assertEqual(e["remaining_pages"], 11_589)
        self.assertEqual(e["remaining_bytes"], 1_320_218_880)
        self.assertTrue(e["fits"])
        self.assertEqual(e["lease_bytes"], 21_839_216)
        f = m.physical_fit_limits()
        self.assertEqual(f["max_fit_full_budget_streams"], 11)
        self.assertEqual(f["first_failing_full_budget_stream"], 12)
        self.assertEqual(f["first_failing_page_1based"], 1_798)
        self.assertEqual(f["short_pages_for_next_stream"], 1_467)
        self.assertEqual(f["twelve_prompt_only_pages"], 38_400)
        self.assertEqual(f["twelve_prompt_only_excess_pages"], 699)
        self.assertEqual(f["twelve_full_budget_excess_pages"], 1_467)

    def test_hybrid_global_cap_terminal_and_freed_room(self):
        cfg = m.WAVE8
        full = m.effective_drafts(
            cfg, [m.Spec("learned", ema_accept=3.0)] + [m.Spec("suffix_cp")] * 6,
            prefill_rows=512, histories=8,
        )
        self.assertEqual(full["effective"], [1, 10, 10, 9, 9, 9, 9])
        self.assertEqual(full["base_rows"], 519)
        self.assertEqual(full["budget"], 57)
        self.assertEqual(full["total_rows"], 576)
        # Full 576 rows leaves zero global row room: D46's local 14-draft room is unusable.
        h = m.hybrid_resolve(576, [[{
            "initial_drafts": 1, "dspine2_drafts": 1,
            "max_live_drafts": 15, "remaining_output": 8191,
        }]])
        self.assertEqual(h["total_rows_after"], 576)
        self.assertEqual(h["group_history"][0]["extensions"], [0])
        # Live output room clips extension: remaining output 2 allows 1 total draft.
        ht = m.hybrid_resolve(574, [[{
            "initial_drafts": 1, "dspine2_drafts": 1,
            "max_live_drafts": 15, "remaining_output": 2,
        }]])
        self.assertEqual(ht["group_history"][0]["extensions"], [0])
        # Earlier DSpine2 shrink frees global rows only up to the shared 16-row cap.
        freed = m.hybrid_resolve(576, [
            [{"initial_drafts": 3, "dspine2_drafts": 1,
              "max_live_drafts": 1, "remaining_output": 8191}],
            [{"initial_drafts": 3, "dspine2_drafts": 3,
              "max_live_drafts": 15, "remaining_output": 8191}],
        ])
        self.assertEqual(freed["group_history"][0]["extensions"], [0])
        self.assertEqual(freed["group_history"][1]["extensions"], [2])
        self.assertLessEqual(freed["hybrid_used"], 16)
        self.assertEqual(freed["total_rows_after"], 576)

    def test_mixed_7_plus_1_and_draft_budgets(self):
        cfg = m.WAVE8
        cp = [m.Spec("suffix_cp", match_len=10)] * 7
        r = m.effective_drafts(cfg, cp, prefill_rows=512, histories=8)
        self.assertEqual((r["base_rows"], r["budget"], r["total_rows"]), (519, 57, 576))
        self.assertEqual(r["effective"], [9, 8, 8, 8, 8, 8, 8])
        learned = m.effective_drafts(
            cfg, [m.Spec("learned", ema_accept=3.0)] * 7, prefill_rows=512, histories=8,
        )
        self.assertEqual(learned["effective"], [3] * 7)
        self.assertEqual(learned["total_rows"], 540)
        # Eight decoders plus one prefill is nine requests, not eight histories.
        with self.assertRaises(ValueError):
            m.effective_drafts(
                cfg, [m.Spec("suffix_cp")] * 8, prefill_rows=512, histories=8,
            )
        internal = [m.Spec("suffix_internal", match_len=10)] * 7
        ri = m.effective_drafts(cfg, internal, prefill_rows=512, histories=8)
        self.assertEqual(ri["effective"], [9, 8, 8, 8, 8, 8, 8])
        pure_learned = m.effective_drafts(
            cfg, [m.Spec("learned", ema_accept=3.0)] * 8, prefill_rows=0, histories=8,
        )
        self.assertEqual(pure_learned["effective"], [3] * 8)
        pure_cp = m.effective_drafts(cfg, [m.Spec("suffix_cp")] * 8, histories=8)
        self.assertEqual(pure_cp["effective"], [32] * 8)
        pure_internal = m.effective_drafts(
            cfg, [m.Spec("suffix_internal", match_len=10)] * 8, histories=8,
        )
        self.assertEqual(pure_internal["effective"], [71] * 8)
        self.assertEqual(pure_internal["total_rows"], 576)

    def test_terminal_truncation_and_greedy_spec_canaries(self):
        cfg = m.WAVE8
        v1, d1 = m.spec_verify_plan(512, m.PROMPT, 8191, m.MAX_TOKENS)
        self.assertEqual((v1, d1), (1, 0))
        v2, d2 = m.spec_verify_plan(512, m.PROMPT, 8190, m.MAX_TOKENS)
        self.assertEqual((v2, d2), (2, 1))
        # Near terminal, K3 drafts are clipped by remaining output, not full K=3.
        r2 = m.effective_drafts(
            cfg, [m.Spec("learned", ema_accept=3.0)] * 7, prefill_rows=512,
            histories=8, emitted=8190, max_tokens=8192,
        )
        self.assertEqual(r2["limits"], [1] * 7)
        self.assertEqual(r2["effective"], [1] * 7)
        self.assertEqual(r2["total_rows"], 526)
        r1 = m.effective_drafts(
            cfg, [m.Spec("learned", ema_accept=3.0)] * 7, prefill_rows=512,
            histories=8, emitted=8191, max_tokens=8192,
        )
        self.assertEqual(r1["effective"], [0] * 7)
        self.assertEqual(r1["total_rows"], 519)
        # Greedy commit clips to remaining and stops at mismatch or EOS.
        self.assertEqual(m.greedy_commit_count(513, 2), 2)
        self.assertEqual(m.greedy_commit_count(513, 100, mismatch=0), 1)
        self.assertEqual(m.greedy_commit_count(513, 100, mismatch=5), 6)
        self.assertEqual(m.greedy_commit_count(513, 100, eos_at=3), 4)
        accept = m.simulate_verification(k=512, mode="accept_all")
        self.assertEqual((accept["steps"], accept["pages_final"], accept["peak_pages"]),
                         (16, 3264, 3264))
        partial = m.simulate_verification(k=512, mode="partial_2")
        self.assertEqual((partial["pages_final"], partial["peak_pages"]), (3264, 3264))
        self.assertEqual(m.spec_valid_rows(6, 0), 1)
        self.assertEqual(m.spec_valid_rows(6, 9), 6)

    def test_rollback_observations(self):
        stats = m.simulate_verification(k=512, mode="reject_first")
        self.assertEqual(stats["steps"], 8191)
        self.assertEqual(stats["pages_final"], 3264)
        self.assertEqual(stats["peak_pages"], 3264)
        self.assertEqual(stats["decode_allocated"], 31_552)
        self.assertEqual(stats["returned"], 31_488)
        self.assertEqual(stats["retained_decode_pages"], 64)
        self.assertEqual(stats["decode_allocated"] - stats["returned"], 64)
        self.assertEqual(stats["journal_pages_bound"], 5)
        self.assertEqual(stats["window_journal_tokens_bound"], 128)
        for k in (3, 32, 71, 128):
            s = m.simulate_verification(k=k, mode="reject_first")
            self.assertEqual(s["pages_final"], 3264)
            self.assertEqual(s["peak_pages"], 3264)
            self.assertEqual(s["retained_decode_pages"], 64)
        self.assertEqual(stats["decode_allocated"] * 8, 252_416)
        self.assertEqual(stats["returned"] * 8, 251_904)

    def test_fresh_warm_ema_and_fallback_not_rejection(self):
        e = m.fresh_vs_warm_ema()
        self.assertFalse(e["fresh_can_fit_minimum"])
        self.assertIsNone(e["fresh_grant"])
        self.assertEqual(e["fresh_fallback_chunk"], 16)
        self.assertFalse(e["fresh_rejects_cold"])
        self.assertTrue(e["warm_can_fit_minimum"])
        self.assertEqual(e["warm_grant"], 351)
        self.assertEqual(e["warm_strix_grant"], 16)
        self.assertIsNone(e["warm_expired_window_grant"])
        self.assertTrue(e["warm_expired_can_fit_minimum"])
        self.assertEqual(e["warm_expired_action"], "pure_decode_yield_then_retry")
        # Fresh default minimum grants: 400*(70,400+2,000+17*1,390) us > 10 s.
        fixed, minimum, min_steps = m.mixed_fixed_and_min(m.Ema(), 250_000, 512, 1)
        self.assertEqual((fixed, minimum, min_steps), (73_790, 96_030, 400))
        self.assertGreater(minimum * min_steps, m.WINDOW_US)

    def test_fresh_fallback_schedule_matches_rust_canary(self):
        s1 = m.fresh_fallback_schedule(1)
        self.assertEqual(s1["completed"], 8)
        self.assertEqual(s1["terminal_errors"], 0)
        self.assertEqual(s1["peak_decoders"], 1)
        self.assertEqual(s1["max_mixed_chunk"], 16)
        self.assertEqual(s1["peak_committed_pages"], 4288)
        self.assertEqual(s1["mixed_steps"], 57_337)
        self.assertEqual(s1["pure_prefill_steps"], 15_163)
        self.assertEqual(s1["pure_decode_steps"], 8_191)
        self.assertEqual(s1["pure_chunk_counts"], {129: 15_106, 162: 7, 8192: 50})
        self.assertEqual(s1["total_steps"], 80_691)
        self.assertEqual(s1["static_completion_budget_pages"], 26_112)
        s4 = m.fresh_fallback_schedule(4)
        self.assertEqual(s4["peak_decoders"], 1)
        self.assertEqual(s4["peak_committed_pages"], 3520)
        self.assertEqual(s4["mixed_steps"], 14_336)
        self.assertEqual(s4["pure_prefill_steps"], 20_497)
        self.assertEqual(s4["pure_decode_steps"], 2_048)
        self.assertEqual(s4["pure_chunk_counts"], {129: 20_440, 152: 7, 8192: 50})
        self.assertEqual(s4["total_steps"], 36_881)

    def test_ideal_mixed_occupancy_is_upper_bound_not_fresh_actual(self):
        r1 = m.ideal_mixed_peak_decoders(8, 1, 512)
        self.assertEqual(r1["max_mixed_decoders_plus_one_prefill"], 7)
        self.assertEqual(r1["mixed_total_slots"], 8)
        self.assertEqual(r1["pure_decode_decoders"], 8)
        r4 = m.ideal_mixed_peak_decoders(8, 4, 512)
        self.assertEqual(r4["max_mixed_decoders_plus_one_prefill"], 2)
        self.assertEqual(r4["pure_decode_decoders"], 3)
        fresh = m.fresh_fallback_schedule(1)
        self.assertEqual(fresh["peak_decoders"], 1)
        self.assertLess(fresh["max_mixed_chunk"], 512)

    def test_prefix_127_128_and_cold_predicate(self):
        prefix = list(range(128))
        same128 = prefix + [999]
        change_at_127 = list(prefix)
        change_at_127[127] = 10_000
        change_at_127.append(999)
        change_at_128 = prefix + [10_000]
        self.assertEqual(m.shared_aligned_prefix_tokens(same128, same128), 128)
        self.assertEqual(m.shared_aligned_prefix_tokens(same128, change_at_127), 0)
        self.assertEqual(m.shared_aligned_prefix_tokens(same128, change_at_128), 128)
        self.assertEqual(m.shared_aligned_prefix_tokens(prefix, prefix), 0)
        self.assertTrue(m.should_defer_for_live_prefix(same128, 0, False, 7, same128, 7))
        self.assertFalse(m.should_defer_for_live_prefix(same128, 0, False, 7, change_at_127, 7))
        self.assertFalse(m.should_defer_for_live_prefix(same128, 128, False, 7, same128, 7))
        self.assertTrue(m.mixed_primary_eligible(409_472, True))
        self.assertFalse(m.mixed_primary_eligible(409_472, False))
        self.assertTrue(m.mixed_primary_eligible(409_600, False))
        self.assertFalse(m.mixed_primary_eligible(1_023, True))
        self.assertTrue(m.mixed_primary_eligible(1_024, True))

    def test_yoco_solo_start_and_queue_block(self):
        self.assertTrue(m.yoco_can_start(1, False, m.PROMPT - 8192))
        self.assertFalse(m.yoco_can_start(8, False, m.PROMPT - 8192))
        self.assertTrue(m.yoco_can_start(8, False, 8192))  # final <= solo chunk
        self.assertFalse(m.yoco_can_start(2, True, 8192, prefill_mixed=True))
        self.assertTrue(m.yoco_can_start(2, True, 8192, prefill_mixed=False))
        self.assertTrue(m.yoco_can_start(2, True, 8192, prefill_mixed=True, prefill_yoco=True))
        self.assertTrue(m.yoco_blocks_new_admission(True, False))
        self.assertFalse(m.yoco_blocks_new_admission(True, True))

    def test_admission_vs_progress_vs_free_memory(self):
        a = m.admission_audit(other_nonreclaimable_pages=0)
        self.assertIsNone(a["http_validation_409600_8192"])
        self.assertEqual(a["http_rejects_max_tokens_0"], "max_tokens must be positive")
        self.assertEqual(a["http_rejects_max_tokens_384001"],
                         "max_tokens exceeds configured limit")
        self.assertTrue(a["scheduler_context_ok"])
        self.assertEqual(a["scheduler_lease_bytes"], 21_839_216)
        self.assertTrue(a["scheduler_leases_fit_logical"])
        self.assertFalse(a["scheduler_reserves_physical_pages"])
        self.assertTrue(a["worker_max_batch_seqs_ok"])
        self.assertTrue(a["physical_capacity_pass"])
        self.assertEqual(a["physical_margin_pages"], 11_589)
        # 11,589 other nonreclaimable pages still fit; 11,590 fail by one page.
        pass11 = m.admission_audit(other_nonreclaimable_pages=11_589)
        self.assertTrue(pass11["physical_capacity_pass"])
        self.assertEqual(pass11["physical_margin_pages"], 0)
        fail12 = m.admission_audit(other_nonreclaimable_pages=11_590)
        self.assertFalse(fail12["physical_capacity_pass"])
        self.assertEqual(fail12["physical_shortfall_pages"], 1)
        self.assertTrue(fail12["runtime_would_fail_fatally_on_shortfall"])
        # The scheduler admission result is unchanged by physical occupancy.
        self.assertTrue(fail12["scheduler_leases_fit_logical"])
        self.assertFalse(fail12["scheduler_reserves_physical_pages"])


if __name__ == "__main__":
    unittest.main(verbosity=2)
