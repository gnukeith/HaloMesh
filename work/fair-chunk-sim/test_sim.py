#!/usr/bin/env python3
"""Tests for sim_scheduler.py including required negative controls."""

from __future__ import annotations

import unittest

from sim_scheduler import (
    DEEPSEEK_V41,
    MISTRAL_5_FLASH,
    HardwareSpec,
    PolicyConfig,
    _b8_prefill_chunk_budget,
    _rolling_10s_min_tok_s,
    compute_step_cost,
    run_simulation,
)


HW_DEFAULT = HardwareSpec("3x_gfx1151_636", 3, 636.0, 150.0, 10.0)


class TestCostModel(unittest.TestCase):
    def test_distinct_experts_bounds_and_monotonic(self) -> None:
        self.assertAlmostEqual(DEEPSEEK_V41.distinct_experts(1), 6.0, places=6)
        u64 = DEEPSEEK_V41.distinct_experts(64)
        u512 = DEEPSEEK_V41.distinct_experts(512)
        self.assertGreater(u64, 240.0)
        self.assertLess(u64, 250.0)
        self.assertGreater(u512, 383.0)
        self.assertLessEqual(u512, 384.0)

        self.assertAlmostEqual(MISTRAL_5_FLASH.distinct_experts(1), 10.0, places=6)
        self.assertGreater(MISTRAL_5_FLASH.distinct_experts(256), 500.0)
        self.assertLessEqual(MISTRAL_5_FLASH.distinct_experts(4096), 512.0)

    def test_deepseek_single_token_matches_ledger_floor(self) -> None:
        # PERF_LEDGER.md:98: 5.54 GB/rank at M=1 (4.10 + 0.24*6).
        c = compute_step_cost(HW_DEFAULT, DEEPSEEK_V41, 1, 1, 4096, 0, 0)
        self.assertAlmostEqual(c.w_rank_gb, 5.538394, places=3)
        # At 212 GB/s/rank, pure DRAM is ~26.1 ms + tiny KV; + 10 ms overhead.
        self.assertGreater(c.mem_ms, 26.0)
        self.assertLess(c.mem_ms, 27.0)
        self.assertAlmostEqual(c.total_ms, c.mem_ms + 10.0, places=3)

    def test_mistral_single_token_and_yoco_ineligibility(self) -> None:
        c = compute_step_cost(HW_DEFAULT, MISTRAL_5_FLASH, 1, 1, 4096, 0, 0)
        # ~9.996 GB/rank dense/unembed + 1.404 GB/rank routed = ~11.40 GB/rank.
        self.assertAlmostEqual(c.w_rank_gb, 11.40, delta=0.05)
        self.assertGreater(c.mem_ms, 53.0)
        # Mistral 5 Flash has no YOCO skip.
        self.assertEqual(MISTRAL_5_FLASH.yoco_active_layers, MISTRAL_5_FLASH.n_layers)

    def test_piggyback_cheaper_than_two_separate_full_sweeps(self) -> None:
        # Sharing weight read across 2 decode streams + 512 prefill tokens beats two serial passes.
        sep_dec = compute_step_cost(HW_DEFAULT, DEEPSEEK_V41, 2, 1, 131072, 0, 0).total_ms
        sep_pre = compute_step_cost(HW_DEFAULT, DEEPSEEK_V41, 0, 0, 0, 512, 0).total_ms
        pb = compute_step_cost(HW_DEFAULT, DEEPSEEK_V41, 2, 1, 131072, 512, 0).total_ms
        self.assertLess(pb, sep_dec + sep_pre)

    def test_b8_chunk_budget_matches_rust_formula(self) -> None:
        # control-plane/src/ffi.rs:4874-4876: headroom=49600 us, prefill_us=1390 -> 35 tok.
        self.assertEqual(_b8_prefill_chunk_budget(49_600, 1_390, 16, 512, 131_072), 35)
        self.assertEqual(_b8_prefill_chunk_budget(0, 1_390, 16, 512, 131_072), 16)
        self.assertEqual(_b8_prefill_chunk_budget(1_000_000, 1_390, 16, 512, 40), 40)


class TestRollingWindowAndNegativeControls(unittest.TestCase):
    def test_rolling_window_catches_stall_without_resetting(self) -> None:
        # 5 s fast (500 tok), then 10 s total freeze (0 tok), then 5 s fast (500 tok).
        events = [(t * 100.0, 10.0) for t in range(0, 50)] + [
            (15_000.0 + t * 100.0, 10.0) for t in range(0, 50)
        ]
        # The window [5000.0001, 15000.0001] contains 0 tokens (except maybe endpoint)!
        rate = _rolling_10s_min_tok_s(events, 0.0, 20_000.0)
        self.assertLess(rate, 2.0)

    def test_negative_control_unbounded_prefill_stalls_decode(self) -> None:
        for model in (DEEPSEEK_V41, MISTRAL_5_FLASH):
            res = run_simulation(
                HW_DEFAULT, model,
                PolicyConfig("unbounded_prefill", "unbounded", 8192),
                c_streams=2, tau=4.0, rows_per_stream=6,
            )
            self.assertEqual(res.min_rolling_10s_tok_s, 0.0)
            self.assertEqual(res.slow_stream_count, 2)
            self.assertFalse(res.pass_decode_floor)
            self.assertFalse(res.pass_all)
            self.assertGreater(res.longest_gap_ms, 10_000.0)

    def test_negative_control_oversized_chunk_blows_500ms_tool_budget(self) -> None:
        for c in (1024, 2048, 4096):
            res = run_simulation(
                HW_DEFAULT, DEEPSEEK_V41,
                PolicyConfig(f"piggyback_prio_c{c}", "piggyback", c, tool_preempt=True, overlap_prefix_restore=True),
                c_streams=2, tau=4.0, rows_per_stream=6,
            )
            self.assertGreater(res.tool_return_ttft_worst_ms, 500.0)
            self.assertFalse(res.pass_tool_500ms)
            self.assertFalse(res.pass_all)

    def test_yoco_beats_full_prefill_on_deepseek_only(self) -> None:
        full = run_simulation(
            HW_DEFAULT, DEEPSEEK_V41,
            PolicyConfig("layered_c2048_g4", "layered", 2048, layer_groups=4, short_tool_unsplit=True, tool_preempt=True, piggyback_last_group=True, overlap_prefix_restore=True),
            c_streams=2, tau=4.0, rows_per_stream=6,
        )
        yoco = run_simulation(
            HW_DEFAULT, DEEPSEEK_V41,
            PolicyConfig("yoco_layered_c2048_g4", "layered", 2048, layer_groups=4, short_tool_unsplit=True, use_yoco=True, tool_preempt=True, piggyback_last_group=True, overlap_prefix_restore=True),
            c_streams=2, tau=4.0, rows_per_stream=6,
        )
        # YOCO skips 19/40 layers (47.5%), improving end-to-end mixed throughput even with interleaved decode.
        self.assertGreater(yoco.cold_prefill_tok_s, full.cold_prefill_tok_s * 1.3)
        self.assertLess(yoco.cold_prefill_wall_s, full.cold_prefill_wall_s * 0.77)

    def test_tool_preemption_prevents_rr_wait_behind_cold_chunk(self) -> None:
        no_preempt = run_simulation(
            HW_DEFAULT, DEEPSEEK_V41,
            PolicyConfig("piggyback_c512", "piggyback", 512, tool_preempt=False),
            c_streams=2, tau=4.0, rows_per_stream=6,
        )
        preempt = run_simulation(
            HW_DEFAULT, DEEPSEEK_V41,
            PolicyConfig("piggyback_prio_c512", "piggyback", 512, tool_preempt=True, overlap_prefix_restore=True),
            c_streams=2, tau=4.0, rows_per_stream=6,
        )
        self.assertGreater(no_preempt.tool_return_ttft_worst_ms, preempt.tool_return_ttft_worst_ms)
        self.assertGreater(no_preempt.tool_return_ttft_worst_ms, 900.0)


    def test_layered_prefill_beats_small_chunk_on_prefill_tok_s(self) -> None:
        # Splitting a 2048-tok chunk across 8 layer groups avoids re-reading MoE experts every 256 tokens.
        small = run_simulation(
            HW_DEFAULT, DEEPSEEK_V41,
            PolicyConfig("piggyback_prio_c256", "piggyback", 256, tool_preempt=True, overlap_prefix_restore=True),
            c_streams=2, tau=4.0, rows_per_stream=6,
        )
        layered = run_simulation(
            HW_DEFAULT, DEEPSEEK_V41,
            PolicyConfig("layered_c2048_g8", "layered", 2048, layer_groups=8, tool_preempt=True, piggyback_last_group=True, overlap_prefix_restore=True),
            c_streams=2, tau=4.0, rows_per_stream=6,
        )
        self.assertGreater(layered.cold_prefill_tok_s, small.cold_prefill_tok_s * 1.3)
        self.assertLess(layered.longest_gap_ms, small.longest_gap_ms)

    def test_standalone_rr_does_not_starve_tool_behind_cold(self) -> None:
        # Regression check: decode turns must not advance prefill_cursor in lockstep with len(alive)==2.
        res = run_simulation(
            HW_DEFAULT, DEEPSEEK_V41,
            PolicyConfig("standalone_c256", "standalone", 256, tool_preempt=False),
            c_streams=2, tau=4.0, rows_per_stream=6,
        )
        self.assertLess(res.tool_return_ttft_worst_ms, 5000.0)
        self.assertGreater(res.tool_return_ttft_worst_ms, 500.0)

    def test_mid_group_preempt_cuts_layered_tool_ttft(self) -> None:
        no_mid = run_simulation(
            HW_DEFAULT, DEEPSEEK_V41,
            PolicyConfig("layered_c2048_g8", "layered", 2048, layer_groups=8, short_tool_unsplit=True, mid_group_preempt=False, tool_preempt=True, piggyback_last_group=True, overlap_prefix_restore=True),
            c_streams=2, tau=4.0, rows_per_stream=6,
        )
        with_mid = run_simulation(
            HW_DEFAULT, DEEPSEEK_V41,
            PolicyConfig("layered_c2048_g8_mid", "layered", 2048, layer_groups=8, short_tool_unsplit=True, mid_group_preempt=True, tool_preempt=True, piggyback_last_group=True, overlap_prefix_restore=True),
            c_streams=2, tau=4.0, rows_per_stream=6,
        )
        self.assertLess(with_mid.tool_return_ttft_worst_ms, no_mid.tool_return_ttft_worst_ms * 0.6)


if __name__ == "__main__":
    unittest.main()
