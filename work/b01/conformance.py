#!/usr/bin/env python3
"""B01 conformance: the port must reproduce every numeric assertion the
reference already makes about the code it ports.

Sources of the expected values (read-only, designated input):
  control-plane/src/scheduler.rs  #[cfg(test)] mod tests
  control-plane/src/ffi.rs        #[cfg(test)] mod tests
  control-plane/core/src/budget.rs

If any assertion here fails, the port is wrong and no B01 result counts.
"""
from __future__ import annotations

import sys
import unittest

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import refport as R  # noqa: E402

MS, US, SEC = R.MS, R.US, R.SEC


def budget(decode_us=10_000, row_us=250, step_us=250_000, cap=512, tok_x100=100):
    return R.MixedBudget(decode=decode_us * US, row=row_us * US,
                         step=step_us * US, cap=cap,
                         decode_tok_per_step_x100=tok_x100)


class SchedulerRsTests(unittest.TestCase):
    """scheduler.rs::tests"""

    def test_adaptive_deadlines_include_ties_and_future_replacements(self):
        start = 0
        w = R.DecodeWindow()
        w.record(start, 2)
        w.record(start + 9_900 * MS, 398)
        now = start + 9_940 * MS
        self.assertEqual(w.slack(now, 16 * MS, 24 * MS, False, 100), 20 * MS)
        self.assertEqual(w.slack(now + 1, 16 * MS, 24 * MS, False, 100), 20 * MS - 1)
        w.record(now, 1)
        self.assertEqual(w.slack(now, 16 * MS, 24 * MS, False, 100), 60 * MS)
        w.record(now, R.U64_MAX)
        self.assertEqual(w.slack(now, 16 * MS, 24 * MS, False, 100), 250 * MS)
        self.assertEqual(w.slack(now + 251 * MS, 16 * MS, 24 * MS, False, 100), 0)

    def test_adaptive_detects_late_replacement_even_after_a_burst(self):
        at = 0
        for late in (False, True):
            h = R.DecodeWindow()
            h.record(at, 1)
            h.record(at + 9_990 * MS, 399)
            got = h.record(at + 10 * SEC + (1 if late else 0), 2)
            self.assertEqual(got, not late, f"late={late}")

    def test_adaptive_grant_obeys_slowest_stream_and_cold_deadline(self):
        start = 0
        now = start + 9_975 * MS
        slow = R.DecodeWindow()
        slow.record(start, 1)
        slow.record(now, 399)
        fast = R.DecodeWindow()
        fast.record(now, 400)
        b = budget(decode_us=10_000, row_us=250, step_us=250_000, cap=512)

        def grant(age, other):
            return b.grant([fast, slow], now, age, False, other)

        self.assertEqual(grant(0, False), 50)
        self.assertEqual(grant(225 * MS, False), 50)
        self.assertIsNone(grant(236 * MS, False))
        self.assertIsNone(grant(225 * MS, True))
        self.assertEqual(b.grant([fast] * 8, now, 0, True, False), 376)
        self.assertEqual(b.grant([fast] * 2, now, 0, False, False), 512)
        self.assertIsNone(b.grant([], now, 0, False, False))

    def test_adaptive_history_resets_after_a_pure_step_and_rejects_overflow(self):
        now = 0
        h = R.DecodeWindow()
        h.begin_step(1)
        h.record(now, 400)
        h.begin_step(2)
        self.assertEqual(h.slack(now, 16 * MS, 0, False, 100), 250 * MS)
        h.begin_step(4)
        self.assertEqual(h.slack(now, 16 * MS, 0, False, 100), 25 * MS)
        base = budget(decode_us=10_000, row_us=250, step_us=250_000,
                      cap=R.U64_MAX, tok_x100=100)

        def g(b):
            return b.grant([h, h], now, 0, True, False)

        for row in (0, R.U64_MAX):
            self.assertIsNone(g(R.MixedBudget(decode=base.decode, row=row,
                                              step=base.step, cap=base.cap,
                                              decode_tok_per_step_x100=100)))
        for decode in (44 * MS, R.U64_MAX):
            self.assertIsNone(g(R.MixedBudget(decode=decode, row=base.row,
                                              step=base.step, cap=base.cap,
                                              decode_tok_per_step_x100=100)))
        self.assertIsNone(g(R.MixedBudget(decode=base.decode, row=base.row,
                                          step=base.step, cap=0,
                                          decode_tok_per_step_x100=100)))
        self.assertEqual(g(base), 50)

    def test_adaptive_can_fit_minimum_matches_grant_window_cap(self):
        now = 0
        fast = R.DecodeWindow()
        fast.record(now, 400)
        cases = [
            (18 * MS, 250 * US, 250 * MS, 100, 16),
            (16 * MS, 350 * US, 250 * MS, 100, None),
            (18 * MS + 100 * US, 250 * US, 120 * MS, 100, None),
        ]
        for decode, row, step, tok_x100, expected in cases:
            b = R.MixedBudget(decode=decode, row=row, step=step, cap=512,
                              decode_tok_per_step_x100=tok_x100)
            self.assertTrue(b.can_fit_minimum(2),
                            f"expected feasible minimum {decode}/{row}/{step}/{tok_x100}")
            granted = b.grant([fast, fast], now, 0, True, False)
            self.assertIsNotNone(granted,
                                 f"dead-zone rejected feasible {decode}/{row}/{step}")
            if expected is not None:
                self.assertEqual(granted, expected)
        dspine2 = R.MixedBudget(decode=91 * MS, row=350 * US, step=250 * MS, cap=512,
                                decode_tok_per_step_x100=400)
        self.assertIsNone(dspine2.grant([fast, fast], now, 0, False, False))
        for bad in (R.MixedBudget(decode=25 * MS, row=250 * US, step=250 * MS, cap=512,
                                  decode_tok_per_step_x100=100),
                    R.MixedBudget(decode=130 * MS, row=250 * US, step=250 * MS, cap=512,
                                  decode_tok_per_step_x100=400)):
            self.assertFalse(bad.can_fit_minimum(2))
            self.assertIsNone(bad.grant([fast, fast], now, 0, True, False))

    def test_adaptive_k_star(self):
        self.assertEqual(R.adaptive_k_star(0, 8), 0)
        self.assertEqual(R.adaptive_k_star(500, 0), 0)
        self.assertEqual(R.adaptive_k_star(1000, 8), 8)
        self.assertEqual(R.adaptive_k_star(1, 8), 1)
        self.assertEqual(R.adaptive_k_star(2000, 8), 8)
        self.assertEqual(R.adaptive_k_star(250, 8), 2)


class FfiRsTests(unittest.TestCase):
    """ffi.rs::tests, decision-only subset."""

    @staticmethod
    def adaptive_seq(sid, total):
        return R.Seq(seq_id=sid, total=total, max_tokens=4, prefill_chunk=512,
                     progress_at=0)

    @staticmethod
    def adaptive_decoder(sid):
        s = R.Seq(seq_id=sid, total=1, max_tokens=1_000_000, prefill_chunk=512,
                  progress_at=0)
        s.prefill_done = True
        return s

    def test_adaptive_mixed_arrivals_keep_cold_live(self):
        active = [self.adaptive_seq(1, R.COLD_PREFILL), self.adaptive_seq(2, 33)]
        for i in range(3, 11):
            s = self.adaptive_seq(i, 1)
            s.prefill_done = True
            active.append(s)
        start = 0
        active[0].progress_at = start
        b = budget(decode_us=10_000, row_us=250, step_us=250_000, cap=512)
        for n in (2, 8):
            decodes = list(range(2, 2 + n))

            def plan(at):
                return R.adaptive_chunk(active, decodes, 0, 1, at, b)

            active[0].prefill_offset = 0
            self.assertEqual(plan(start), (0, 52 - n))
            active[0].prefill_offset = 16
            self.assertEqual(plan(start + 1 * MS), (1, 33))
            active[0].prefill_offset = 16
            self.assertEqual(plan(start + 225 * MS), (0, 52 - n))
            active[0].prefill_offset = 16
            self.assertIsNone(plan(start + 250 * MS))
            active[0].prefill_offset = 409_599
            self.assertEqual(plan(start + 225 * MS), (0, 1))
            active[0].prefill_offset = 0
            active[0].prefill_chunk = 15
            self.assertIsNone(plan(start))
            active[0].prefill_chunk = 512

    def test_adaptive_mixed_all_eligibility_and_short_priority(self):
        now = 0
        active = [self.adaptive_seq(1, 5_680), self.adaptive_seq(2, 1_024),
                  self.adaptive_seq(3, 1_023), self.adaptive_seq(4, 33)]
        self.assertIsNone(R.select_adaptive_primary(active[:2], now, False))
        self.assertIsNone(R.select_adaptive_primary(active[2:], now, True))
        self.assertEqual(R.select_adaptive_primary(active[1:3], now, True), (0, False))
        self.assertEqual(R.select_adaptive_primary(active[:1], now, True), (0, False))
        active[0].prefill_offset = 16
        cold = R.select_adaptive_primary(active, now, True)[0]
        self.assertEqual(R.choose_prefill(active, 1, True, cold, True), 3)
        active[3].terminal = True
        self.assertEqual(R.choose_prefill(active, 1, True, cold, True), 2)
        active[2].terminal = True
        self.assertEqual(R.choose_prefill(active, 1, True, cold, True), 1)
        active[1].terminal = True
        self.assertEqual(R.choose_prefill(active, 1, True, cold, True), 0)
        active[3].terminal = False
        active[0].prefill_yoco = True
        self.assertEqual(R.choose_prefill(active, 1, True, cold, True), 0)

    def test_adaptive_mixed_all_srpt_and_bounded_starvation(self):
        base = 0
        active = [self.adaptive_seq(i, 5_680) for i in (1, 2, 3, 4)]
        for s in active:
            s.progress_at = base
        self.assertEqual(R.select_adaptive_primary(active, base, True), (0, False))
        active[0].prefill_offset = 16
        active[0].progress_at = base + 400 * MS
        self.assertEqual(
            R.select_adaptive_primary(active, base + 400 * MS, True), (0, False))
        short_edit = self.adaptive_seq(5, 1_500)
        short_edit.progress_at = base + 500 * MS
        active.append(short_edit)
        self.assertEqual(
            R.select_adaptive_primary(active, base + 500 * MS, True), (4, False))
        active[0].prefill_offset = 4_680
        self.assertEqual(
            R.select_adaptive_primary(active, base + 600 * MS, True), (0, False))
        cold_long = self.adaptive_seq(6, R.COLD_PREFILL)
        cold_long.progress_at = base
        active.append(cold_long)
        active[1].progress_at = base + 100 * MS
        active[2].progress_at = base + 200 * MS
        active[3].progress_at = base + 300 * MS
        self.assertEqual(
            R.select_adaptive_primary(active, base + 9_999 * MS, True), (0, False))
        self.assertEqual(
            R.select_adaptive_primary(active, base + 10_000 * MS, True), (5, True))

    def test_adaptive_bypasses_pure_batches_and_preserves_yoco_and_cursor(self):
        active = [self.adaptive_seq(1, 409_600), self.adaptive_seq(2, 1_024)]
        active[0].prefill_offset = 512
        self.assertEqual(R.choose_prefill(active, 2, False, None, False), 0)
        self.assertEqual(R.choose_prefill(active, 1, True, 0, False), 1)
        active[1].total = 1_025
        self.assertEqual(R.choose_prefill(active, 1, True, 0, False), 0)
        self.assertEqual(R.choose_prefill(active, 2, True, 0, False), 1)
        active[0].prefill_yoco = True
        self.assertEqual(R.choose_prefill(active, 2, True, 0, False), 0)
        active[0].prefill_done = True
        active[1].prefill_done = True
        self.assertIsNone(R.choose_prefill(active, 1, True, 0, False))
        self.assertIsNone(R.oldest_cold(active))

    def test_adaptive_short_return_preempts_cold_but_cancellation_removes_it(self):
        active = [self.adaptive_seq(1, 409_600), self.adaptive_seq(2, 33)]
        active[0].prefill_offset = 16
        self.assertEqual(R.choose_prefill(active, 1, True, 0, False), 1)
        active[1].terminal = True
        self.assertEqual(R.choose_prefill(active, 1, True, 0, False), 0)
        active[0].terminal = True
        self.assertIsNone(R.choose_prefill(active, 1, True, 0, False))
        self.assertIsNone(R.choose_prefill([], 1, True, None, False))

    def test_adaptive_fallback_cap_boundaries(self):
        zero_row = R.EmaState(prefill_us_per_tok=0, decode_step_us=10_000,
                              decode_tok_per_step_x100=100)
        self.assertEqual(R.adaptive_fallback_cap(zero_row, 250_000, 512, 4), 512)
        over = R.EmaState(prefill_us_per_tok=1_390, decode_step_us=300_000,
                          decode_tok_per_step_x100=100)
        self.assertEqual(R.adaptive_fallback_cap(over, 250_000, 512, 4), 16)
        self.assertEqual(R.adaptive_fallback_cap(over, 250_000, 8, 4), 8)

    def test_fresh_default_ema_is_infeasible_and_falls_back_to_16(self):
        """d57 §1.2: fresh default EMA -> adaptive_chunk None -> 16-row cold chunk."""
        ema = R.EmaState()
        cfg = R.LatencyBudget(step_budget_ms=250.0, min_chunk=128, max_chunk=512).clamped()
        active = [self.adaptive_seq(1, R.COLD_PREFILL),
                  self.adaptive_decoder(2), self.adaptive_decoder(3)]
        for s in active:
            s.progress_at = 0
        d = R.mixed_decision(active, 1, 0, 1, ema, cfg, True)
        self.assertEqual(d.kind, "mixed")
        self.assertEqual(d.path, "fallback-cold-16")
        self.assertEqual((d.target, d.chunk), (0, 16))
        # and can_fit_minimum is what blocks the pure-decode yield
        b = R.MixedBudget(decode=ema.decode_step_us * US,
                          row=ema.prefill_us_per_tok * US,
                          step=cfg.step_budget_us() * US, cap=cfg.max_chunk,
                          decode_tok_per_step_x100=ema.decode_tok_per_step_x100)
        self.assertFalse(b.can_fit_minimum(2))
        # d57 §1.2 arithmetic, one decoder: fixed 73,790 us, minimum 96,030 us,
        # 400 minimum steps = 38.412 s > 10 s.
        self.assertEqual(b.fixed_and_min(1)[1] // US, 73_790)
        self.assertEqual(b.fixed_and_min(1)[2] // US, 96_030)
        self.assertEqual(b.fixed_and_min(1)[2] * 400, 38_412_000 * US)


class CoreBudgetTests(unittest.TestCase):
    """core/src/budget.rs + ffi.rs::prefill_chunk_budget"""

    def test_choose_prefill_chunk(self):
        self.assertEqual(R.core_prefill_chunk_budget(0, 100, 1, 512, 400), 1)
        self.assertEqual(R.core_prefill_chunk_budget(1_000, 100, 1, 512, 400), 10)
        self.assertEqual(R.core_prefill_chunk_budget(1_000, 100, 1, 512, 5), 5)
        self.assertEqual(R.core_prefill_chunk_budget(100_000, 100, 1, 512, 400), 400)

    def test_ffi_prefill_chunk_budget_zero_headroom(self):
        self.assertEqual(R.ffi_prefill_chunk_budget(5, 1_390, 128, 512, 400), 0)
        self.assertEqual(R.ffi_prefill_chunk_budget(1_390, 1_390, 128, 512, 400), 1)

    def test_mixed_chunk_for_budget_absorbs_small_tail(self):
        ema = R.EmaState()
        cfg = R.LatencyBudget(step_budget_ms=250.0, min_chunk=128, max_chunk=512).clamped()
        # headroom 250000-70400 = 179600 / 1390 = 129
        self.assertEqual(R.mixed_chunk_for_budget(cfg, ema, 400_000), 129)
        # tail absorption: remaining 200 <= max_chunk and 200-129=71 < 128
        self.assertEqual(R.mixed_chunk_for_budget(cfg, ema, 200), 200)


if __name__ == "__main__":
    unittest.main(verbosity=2)
