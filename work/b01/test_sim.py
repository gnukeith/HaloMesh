#!/usr/bin/env python3
"""B01 simulation tests: invariants, red-first reproductions of the findings,
and exactness guards.

Run: taskset -c 2 python3 test_sim.py
"""
from __future__ import annotations

import sys
import unittest

sys.path.insert(0, __file__.rsplit("/", 1)[0])

import refport as R  # noqa: E402
import scenarios as S  # noqa: E402
import sim  # noqa: E402
from refport import MS, SEC, US  # noqa: E402


def run(arm_name, cost_name, arrivals, *, pin=True, rho=0.90, **kw):
    cost = S.MODELS[cost_name]
    arm = sim.ReferenceArm() if arm_name == "reference" else sim.FFDC(rho=rho)
    s = sim.Sim(arm, cost, arrivals,
                pin_ema=sim.pinned_ema_for(cost) if pin else None,
                unlatch_solo=(arm_name == "ffdc"), **kw)
    s.run()
    return s, sim.summarise(s)


class Invariants(unittest.TestCase):
    def test_no_lease_leak_and_time_is_monotone(self):
        for arm_name in ("reference", "ffdc"):
            s, o = run(arm_name, "src_spec", S.eight_cold_simultaneous(),
                       max_steps=400_000)
            self.assertEqual(o["leases_held"], 0, arm_name)
            self.assertEqual(o["lease_leaks"], 0, arm_name)
            self.assertGreater(o["steps"], 0)
            self.assertGreater(o["duration_s"], 0)

    def test_every_stream_completes_its_prompt_exactly(self):
        s, o = run("reference", "src_default", S.eight_cold_simultaneous(),
                   max_steps=400_000)
        for row in o["streams"]:
            self.assertEqual(row["total"], R.COLD_PREFILL)
            self.assertIsNotNone(row["prefill_done_s"])
            self.assertFalse(row["cancelled"])
        self.assertEqual(o["cold_rows"], 8 * R.COLD_PREFILL)

    def test_cancellation_drains_and_releases(self):
        s, o = run("reference", "src_default_k3", S.eight_cold_with_cancels(),
                   max_steps=400_000)
        cancelled = [r for r in o["streams"] if r["cancelled"]]
        self.assertEqual(len(cancelled), 2)
        self.assertEqual(o["leases_held"], 0)
        self.assertEqual(o["lease_leaks"], 0)
        self.assertGreater(s.cancel_flushes, 0)

    def test_decode_slot_order_is_cohort_then_index(self):
        """Exactness guard: no arm may reorder decode slots."""
        cost = S.MODELS["src_spec"]
        for arm_name in ("reference", "ffdc"):
            arm = sim.ReferenceArm() if arm_name == "reference" else sim.FFDC()
            s = sim.Sim(arm, cost, S.eight_cold_simultaneous(),
                        pin_ema=sim.pinned_ema_for(cost), max_steps=5_000,
                        unlatch_solo=(arm_name == "ffdc"))
            for _ in range(200):
                s._admit()
                s._sweep()
                if not s.active:
                    break
                has_decode = any(x.prefill_done and not x.terminal for x in s.active)
                has_prefill = any(not x.prefill_done and not x.terminal
                                  for x in s.active)
                if has_decode and has_prefill:
                    s._mixed()
                elif has_decode:
                    s._pure_decode()
                else:
                    s._pure_prefill()
                slots = s._decode_slots
                keys = [(s.active[i].cohort, i) for i in slots]
                self.assertEqual(keys, sorted(keys), arm_name)


class RedFindings(unittest.TestCase):
    """Each test reproduces a defect in the reference arm."""

    def test_reference_reproduces_d57_shape(self):
        s, o = run("reference", "src_default", S.eight_cold_simultaneous(),
                   max_steps=400_000)
        self.assertEqual(o["path_counts"]["dec_fallback-cold-16"], 57_337)
        self.assertEqual(o["path_counts"]["exec_pure_decode"], 8_191)
        self.assertEqual(o["peak_decoders"], 1)

    def test_pure_decode_yield_is_unreachable_for_queued_cold(self):
        """The floor-protecting yield needs age < 250 ms, but a context that
        queued behind a long solo prefill has age >= 10 s forever."""
        s, o = run("reference", "src_default", S.eight_cold_simultaneous(),
                   max_steps=400_000)
        self.assertEqual(o["path_counts"].get("dec_pure-decode-yield", 0), 0)
        self.assertGreater(o["path_counts"]["dec_fallback-cold-16"], 50_000)

    def test_reference_violates_the_400_token_floor_under_source_defaults(self):
        s, o = run("reference", "src_default", S.eight_cold_simultaneous(),
                   max_steps=400_000)
        self.assertLess(o["min_worst_10s_tokens"], 400)
        # and the violation is arithmetic, not a scheduling choice:
        # 400 tokens at 70.4 ms/token needs 28.16 s in a 10 s window.
        self.assertGreater(400 * 70_400 * US, R.WINDOW)

    def test_late_replacement_detector_is_blind_without_the_accounting_fix(self):
        cost = S.MODELS["src_default"]
        blind = sim.Sim(sim.ReferenceArm(), cost, S.eight_cold_simultaneous(),
                        pin_ema=sim.pinned_ema_for(cost), max_steps=400_000,
                        record_accounting_fix=False)
        blind.run()
        fixed = sim.Sim(sim.ReferenceArm(), cost, S.eight_cold_simultaneous(),
                        pin_ema=sim.pinned_ema_for(cost), max_steps=400_000,
                        record_accounting_fix=True)
        fixed.run()
        self.assertEqual(sim.summarise(blind)["late_replacements"], 0)
        self.assertGreater(sim.summarise(fixed)["late_replacements"], 10_000)

    def test_tool_return_queues_behind_the_whole_solo_cold_prefill(self):
        s, o = run("reference", "src_default_k3",
                   S.eight_cold_with_staggered_tools(n_tools=6,
                                                     tool_every=20 * SEC,
                                                     tool_total=33),
                   max_steps=400_000)
        lat = [r["prefill_done_s"] - r["admitted_s"] for r in o["streams"]
               if r["kind"] == "tool" and r["prefill_done_s"] is not None]
        self.assertEqual(len(lat), 6)
        self.assertGreater(max(lat) * 1000, 500.0)      # 500 ms target
        self.assertGreater(max(lat), 100.0)             # ~262 s observed

    def test_eight_streams_never_accumulate_under_source_defaults(self):
        for cost_name in ("src_default", "src_default_k3", "src_warm",
                          "src_spec", "arch_band"):
            for arm_name in ("reference", "ffdc"):
                s, o = run(arm_name, cost_name, S.eight_cold_simultaneous(),
                           max_steps=400_000)
                self.assertLess(o["peak_decoders"], 8,
                                f"{cost_name}/{arm_name} accumulated eight")

    def test_marginal_row_cost_dominates_the_chunk_size(self):
        """Largest-chunk dominance: at equal decode rate the 16-row clamp is
        strictly worse.  Rows per unit of mixed overhead is increasing in C."""
        D, F, r, n = 70_400 * US, R.MIXED_FIXED, 1_390 * US, 1
        prev = None
        for chunk in (16, 32, 64, 128, 256):
            eff = chunk / (F + r * (n + chunk))
            if prev is not None:
                self.assertGreater(eff, prev)
            prev = eff


class Feasibility(unittest.TestCase):
    def test_floor_inequality(self):
        """floor_ok iff FLOOR * D <= WINDOW * T."""
        for D_ms, T, expect in [(70.4, 1, False), (70.4, 3, True),
                                (70.4, 4, True), (25.0, 1, True),
                                (115.7, 4, False), (10.0, 1, True)]:
            D = int(D_ms * MS)
            got = R.FLOOR * D <= R.WINDOW * T
            self.assertEqual(got, expect, f"D={D_ms}ms T={T}")

    def test_cold_rate_bound(self):
        """cold rows/s <= (1 - FLOOR*D/(WINDOW*T)) / r."""
        D, T, r = 70_400 * US, 4, 1_390 * US
        frac = 1 - (R.FLOOR * D) / (R.WINDOW * T)
        bound = frac * SEC / r
        self.assertAlmostEqual(bound, 212.9, delta=1.0)
        # accumulation needs a context to finish inside one decoder lifetime
        ctx = R.COLD_PREFILL / bound
        life = (8_192 / T) * D / SEC
        self.assertGreater(ctx, life)
        self.assertAlmostEqual(ctx / life, 13.3, delta=0.5)


if __name__ == "__main__":
    unittest.main(verbosity=2)
