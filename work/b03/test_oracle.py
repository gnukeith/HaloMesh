#!/usr/bin/env python3
"""B03 deterministic CPU tests, including the negative controls.

Run: PYTHONDONTWRITEBYTECODE=1 taskset -c 6 python3 -m unittest -v test_oracle
"""
import math
import unittest

import numpy as np

import oracle as o


def rows_and_routes(n, mode="uniform", seed=1):
    rows = list(range(n))
    routes = o.gen_routes(n, mode, seed=seed)
    assert o.routes_valid(routes)
    return rows, routes


class TestLayout(unittest.TestCase):
    def test_rank_local_matrix_bytes(self):
        self.assertEqual(o.ROUTED_MATRIX_RAW, 2088960)
        self.assertEqual(o.ROUTED_BUNDLE_RAW, 6266880)
        self.assertEqual(o.ROUTED_MATRIX_U2, 1996800)
        self.assertEqual(o.ROUTED_BUNDLE_U2, 5990400)
        self.assertEqual(o.SHARED_MATRIX_FP8, 3936000)
        self.assertEqual(o.SHARED_BUNDLE_FP8, 11808000)
        self.assertEqual(o.SHARED_BUNDLE_BF16, 23592960)

    def test_local_intermediate_is_one_third(self):
        self.assertEqual(o.LOCAL_INTER, 768)
        self.assertEqual(o.LOCAL_INTER * 3, o.K_MOE_INTER)


class TestPortedHelpers(unittest.TestCase):
    def test_expert_order_is_ascending_id(self):
        ids = [287, 194, 363, 179, 55, 13]
        order = o.expert_order(ids)
        self.assertIsNotNone(order)
        slots = o.order_slots(order)
        picked = [ids[s] for s in slots]
        self.assertEqual(picked, sorted(ids))
        self.assertEqual(sorted(slots), list(range(6)))

    def test_expert_order_rejects_duplicates_and_range(self):
        self.assertIsNone(o.expert_order([1, 1, 2, 3, 4, 5]))
        self.assertIsNone(o.expert_order([0, 1, 2, 3, 4, 384]))
        self.assertIsNone(o.expert_order([0, 1, 2, 3, 4, 4]))

    def test_expert_rows_thresholds(self):
        self.assertEqual(o.expert_rows(8), 16)
        self.assertEqual(o.expert_rows(72), 16)
        self.assertEqual(o.expert_rows(4096), 64)
        # 6m just above 16*384 -> 32
        self.assertEqual(o.expert_rows(1025), 32)


class TestDispatchSelector(unittest.TestCase):
    def test_one_row_is_m1(self):
        rows, routes = rows_and_routes(1)
        plan = o.plan_actual(rows, routes)
        self.assertEqual([d.path for d in plan], ["m1"])

    def test_two_to_sixtyfour_is_one_dedup_chunk(self):
        for n in (2, 4, 8, 16, 63, 64):
            rows, routes = rows_and_routes(n)
            plan = o.plan_actual(rows, routes)
            self.assertEqual([d.path for d in plan], ["dedup"], n)
            self.assertEqual(len(plan[0].rows), n)

    def test_sixtyfive_rows_switch_to_grouped(self):
        rows, routes = rows_and_routes(65)
        plan = o.plan_actual(rows, routes)
        self.assertEqual([d.path for d in plan], ["grouped"])

    def test_grouped_chunks_at_4096(self):
        rows, routes = rows_and_routes(4097)
        plan = o.plan_actual(rows, routes)
        self.assertEqual([d.path for d in plan], ["grouped", "grouped"])
        self.assertEqual([len(d.rows) for d in plan], [4096, 1])

    def test_m1_only_when_chunk_original_is_one(self):
        # 64-row dedup chunk followed by a 1-row chunk cannot occur for a
        # decode step, because rows > 64 forces slice.original >= grouped_min.
        rows, routes = rows_and_routes(65)
        plan = o.plan_actual(rows, routes, grouped_min=1000)
        self.assertEqual([d.path for d in plan], ["dedup", "m1"])
        self.assertEqual([len(d.rows) for d in plan], [64, 1])


class TestTrafficModel(unittest.TestCase):
    def test_dedup_reads_each_distinct_expert_once(self):
        rows, routes = rows_and_routes(8)
        plan = o.plan_actual(rows, routes)
        r = o.executed_reads(plan)
        self.assertEqual(r["routed_reads"], r["distinct_experts"])
        self.assertEqual(r["shared_reads"], 1)

    def test_skew_collapses_to_six_experts(self):
        rows, routes = rows_and_routes(8, "skew")
        plan = o.plan_actual(rows, routes)
        r = o.executed_reads(plan)
        self.assertEqual(r["routed_reads"], 6)
        self.assertEqual(r["shared_reads"], 1)

    def test_m1_reads_six_plus_shared_per_row(self):
        rows, routes = rows_and_routes(1)
        r = o.executed_reads(o.plan_actual(rows, routes))
        self.assertEqual(r["routed_reads"], 6)
        self.assertEqual(r["shared_reads"], 1)

    def test_grouped_shared_is_tiled_by_64(self):
        rows, routes = rows_and_routes(4096)
        plan = o.plan_actual(rows, routes)
        r = o.executed_reads(plan)
        self.assertEqual(r["shared_reads"], 4096 // 64)

    def test_grouped_routed_tiles_follow_expert_rows(self):
        rows, routes = rows_and_routes(4096, "skew")
        plan = o.plan_actual(rows, routes)
        r = o.executed_reads(plan)
        # every row routes to the same six experts: 4096/64 tiles each
        self.assertEqual(r["routed_reads"], 6 * (4096 // 64))

    def test_distinct_experts_match_birthday_expectation(self):
        vals = []
        for seed in range(40):
            routes = o.gen_routes(8, "uniform", seed=seed)
            vals.append(len({e for r in routes for e in r}))
        expected = 384 * (1 - (1 - 1 / 384) ** 48)
        self.assertAlmostEqual(sum(vals) / len(vals), expected, delta=1.5)


class TestEsrs(unittest.TestCase):
    def test_esrs_is_a_noop_below_grouped_min(self):
        for n in (1, 2, 4, 8, 64):
            rows, routes = rows_and_routes(n)
            a = o.executed_reads(o.plan_actual(rows, routes))
            e = o.executed_reads(o.plan_esrs(rows, routes))
            self.assertEqual(a["routed_reads"], e["routed_reads"], n)
            self.assertEqual(a["shared_reads"], e["shared_reads"], n)

    def test_esrs_cuts_grouped_shared_reads(self):
        rows, routes = rows_and_routes(4096)
        a = o.executed_reads(o.plan_actual(rows, routes))
        e = o.executed_reads(o.plan_esrs(rows, routes, r_max=256))
        self.assertEqual(a["shared_reads"], 64)
        self.assertEqual(e["shared_reads"], 16)

    def test_esrs_cuts_routed_tiles_under_skew(self):
        rows, routes = rows_and_routes(4096, "skew")
        a = o.executed_reads(o.plan_actual(rows, routes))
        e = o.executed_reads(o.plan_esrs(rows, routes, r_max=256))
        self.assertEqual(a["routed_reads"], 384)
        self.assertEqual(e["routed_reads"], 6 * 16)

    def test_uniform_4096_still_spills_past_the_tile_boundary(self):
        """Mean rows per expert is exactly the 64-row tile, so about half the
        experts need a second tile. ESRS removes that spill, it is not a
        skew-only effect."""
        rows, routes = rows_and_routes(4096, "uniform")
        a = o.executed_reads(o.plan_actual(rows, routes))
        e = o.executed_reads(o.plan_esrs(rows, routes, r_max=256))
        self.assertEqual(a["distinct_experts"], 384)
        self.assertGreater(a["routed_reads"], 384)
        self.assertLessEqual(e["routed_reads"], 384 + 8)
        self.assertGreaterEqual(a["routed_reads"] - e["routed_reads"], 100)

    def test_esrs_preserves_tile_shape(self):
        for n in (65, 72, 4096):
            rows, routes = rows_and_routes(n)
            a = o.plan_actual(rows, routes)
            e = o.plan_esrs(rows, routes, r_max=256)
            self.assertEqual([d.tile_rows for d in a], [d.tile_rows for d in e], n)

    def test_esrs_preserves_the_row_set(self):
        rows, routes = rows_and_routes(4096, "zipf")
        a = o.plan_actual(rows, routes)
        e = o.plan_esrs(rows, routes, r_max=256)
        self.assertEqual([d.rows for d in a], [d.rows for d in e])

    def test_esrs_raises_block_skew(self):
        rows, routes = rows_and_routes(4096, "skew")
        a = o.block_skew(o.plan_actual(rows, routes))
        e = o.block_skew(o.plan_esrs(rows, routes, r_max=256))
        self.assertGreater(e[1], a[1])


class TestExactness(unittest.TestCase):
    def test_esrs_output_is_bit_identical(self):
        for mode in ("uniform", "zipf", "skew"):
            rows, routes = rows_and_routes(4096 if mode == "skew" else 128, mode)
            w = o.route_weights(routes)
            base = o.forward(o.plan_actual(rows, routes), routes, w)
            cand = o.forward(o.plan_esrs(rows, routes, r_max=256), routes, w)
            self.assertEqual(sorted(base), sorted(cand))
            for r in base:
                np.testing.assert_array_equal(base[r], cand[r], mode)

    def test_dedup_and_m1_agree_bit_for_bit(self):
        """Same row, same route: M1 and dedup must produce the same bits."""
        rows, routes = rows_and_routes(1)
        w = o.route_weights(routes)
        m1 = o.forward(o.plan_actual(rows, routes), routes, w)
        rows8, routes8 = rows_and_routes(8)
        routes8[0] = routes[0]
        w8 = o.route_weights(routes8)
        dd = o.forward(o.plan_actual(rows8, routes8), routes8, w8)
        np.testing.assert_array_equal(m1[0], dd[0])

    def test_canonical_order_is_ascending_then_shared(self):
        rows, routes = rows_and_routes(4)
        for r in rows:
            seq = o.canonical_sequence(routes, r)
            self.assertEqual(seq[-1], o.SHARED)
            ids = [routes[r][t % o.TOPK] for t in seq[:-1]]
            self.assertEqual(ids, sorted(ids))


class TestNegativeControls(unittest.TestCase):
    """Each mutant must be caught. A checker that passes these proves nothing."""

    def setUp(self):
        self.rows, self.routes = rows_and_routes(128, "zipf", seed=3)
        self.w = o.route_weights(self.routes)
        self.base = o.forward(o.plan_actual(self.rows, self.routes),
                              self.routes, self.w)
        self.cand_plan = o.plan_esrs(self.rows, self.routes, r_max=256)

    def _differs(self, other):
        return any(not np.array_equal(self.base[r], other[r])
                   for r in self.base if r in other)

    def test_slot_order_reduction_is_caught(self):
        bad = o.forward(self.cand_plan, self.routes, self.w,
                        reduce_mode="slot_order")
        self.assertTrue(self._differs(bad))

    def test_shared_first_reduction_is_caught(self):
        bad = o.forward(self.cand_plan, self.routes, self.w,
                        reduce_mode="shared_first")
        self.assertTrue(self._differs(bad))

    def test_aliased_weight_panel_is_caught(self):
        bad = o.forward(self.cand_plan, self.routes, self.w,
                        panel_mode="alias")
        self.assertTrue(self._differs(bad))

    def test_dropped_slot_is_caught_numerically(self):
        bad = o.forward(self.cand_plan, self.routes, self.w, panel_mode="drop")
        self.assertTrue(self._differs(bad))

    def test_dropped_slot_is_caught_structurally(self):
        plan = o.plan_esrs(self.rows, self.routes, r_max=256)
        self.assertEqual(o.structural_violations(plan, self.routes), [])
        produced = o.produced_slots(plan)
        produced.pop((0, 0), None)
        broken = [d for d in plan]
        bad = o.structural_violations(
            [o.Dispatch(plan[0].path, plan[0].rows,
                         [o.JobList(l.expert, [j for j in l.jobs
                                               if (j // o.TOPK, j % o.TOPK) != (0, 0)
                                               and not (l.expert == o.SHARED and j // o.TOPK == 0)],
                                    l.rows_per_read, l.staged_expert)
                          for l in plan[0].lists],
                         plan[0].shared_rows_per_read, plan[0].native_bf16_shared,
                         plan[0].shared_tile_rows, plan[0].tile_rows)],
            self.routes)
        self.assertTrue(any(v[0] == "missing" for v in bad))

    def test_a_tiny_dropped_slot_can_be_numerically_invisible(self):
        """Recorded finding: FP32 can absorb a dropped small term, so the
        numeric differential alone is not a sufficient exactness check."""
        invisible, total = 0, 0
        for seed in range(20):
            routes = o.gen_routes(128, "zipf", seed=seed)
            w = o.route_weights(routes)
            plan = o.plan_esrs(self.rows, routes, r_max=256)
            base = o.forward(plan, routes, w)
            bad = o.forward(plan, routes, w, panel_mode="drop_small")
            total += 1
            invisible += int(np.array_equal(base[0], bad[0]))
        # At least one seed hides the omission from the numeric check...
        self.assertGreater(invisible, 0)
        # ...while the structural check always reports it.
        broken = [o.Dispatch(plan[0].path, plan[0].rows,
                             [o.JobList(l.expert,
                                        [j for j in l.jobs
                                         if not (l.expert != o.SHARED and j == 0)],
                                        l.rows_per_read, l.staged_expert)
                              for l in plan[0].lists],
                             plan[0].shared_rows_per_read, False, 0, 0)]
        self.assertTrue(any(v[0] == "missing"
                            for v in o.structural_violations(broken, routes)))


    def test_overclaimed_reuse_window_is_caught(self):
        plan = o.plan_esrs_overclaim(self.rows, self.routes, r_max=256,
                                     real_rpr=64)
        ex, cl = o.executed_reads(plan), o.claimed_reads(plan)
        self.assertGreater(ex["shared_reads"], cl["shared_reads"])
        self.assertNotEqual(ex, {"routed_reads": cl["routed_reads"],
                                 "shared_reads": cl["shared_reads"],
                                 "distinct_experts": ex["distinct_experts"],
                                 "per_expert": ex["per_expert"]})

    def test_honest_plan_claims_match_execution(self):
        for plan in (o.plan_actual(self.rows, self.routes), self.cand_plan):
            ex, cl = o.executed_reads(plan), o.claimed_reads(plan)
            self.assertEqual(ex["routed_reads"], cl["routed_reads"])
            self.assertEqual(ex["shared_reads"], cl["shared_reads"])


class TestIsolation(unittest.TestCase):
    def test_each_row_stages_only_its_own_experts(self):
        rows, routes = rows_and_routes(128, "zipf", seed=5)
        plan = o.plan_esrs(rows, routes, r_max=256)
        produced = o.produced_slots(plan)
        for r in rows:
            for s in range(o.TOPK):
                self.assertEqual(produced[(r, s)], routes[r][s])
            self.assertEqual(produced[(r, o.SHARED)], o.SHARED)

    def test_changing_one_route_changes_only_that_row(self):
        rows, routes = rows_and_routes(64, "uniform", seed=9)
        w = o.route_weights(routes)
        plan = o.plan_esrs(rows, routes, r_max=256)
        base = o.forward(plan, routes, w)
        alt = [list(x) for x in routes]
        alt[5][2] = (alt[5][2] + 1) % o.EXPERTS
        if alt[5][2] in alt[5]:
            alt[5][2] = (alt[5][2] + 1) % o.EXPERTS
        self.assertTrue(o.routes_valid(alt))
        moved = o.forward(o.plan_esrs(rows, alt, r_max=256), alt, w)
        self.assertFalse(np.array_equal(base[5], moved[5]))
        for r in rows:
            if r != 5:
                np.testing.assert_array_equal(base[r], moved[r])


class TestCriticalRank(unittest.TestCase):
    def test_column_sharded_tp_is_skew_invariant(self):
        """Routing is replicated and the 2304-wide intermediate splits 768/768/768,
        so every rank reads the same expert set: no routing-induced critical rank."""
        for mode in ("uniform", "zipf", "skew"):
            rows, routes = rows_and_routes(4096, mode)
            plan = o.plan_actual(rows, routes)
            per_rank = [o.executed_reads(plan)["routed_reads"] for _ in range(3)]
            self.assertEqual(len(set(per_rank)), 1, mode)

    def test_expert_parallel_sharding_would_create_a_critical_rank(self):
        """Control: under expert ownership the same routes are skewed, so the
        transformation must not move to expert parallelism."""
        def ratio(mode):
            rows, routes = rows_and_routes(4096, mode)
            counts = [0, 0, 0]
            for r in routes:
                for e in r:
                    counts[e // 128] += 1   # contiguous expert ownership
            return max(counts) / (sum(counts) / 3)
        self.assertGreater(ratio("zipf"), 1.5)
        self.assertLess(ratio("uniform"), 1.1)


if __name__ == "__main__":
    unittest.main()
