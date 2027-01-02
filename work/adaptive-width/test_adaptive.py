"""Independent consistency checks for the width study."""

import math
import unittest
from itertools import product

import sim_adaptive as sim


class WidthTests(unittest.TestCase):
    def test_dinkelbach_against_joint_grid(self):
        for route, factor in product(("zipf", "sticky"), (.75, 1.)):
            t = sim.times(route, factor)
            self.assertAlmostEqual(t[3], (.005 + (39.03 + (factor - .75) * 29.85) / 636))
            for regimes in [[(1., .75)], [(.63, .64), (.37, .96)]]:
                states = [(w, sim.yields([p] * 31)) for w, p in regimes]
                rate = sim.dinkelbach(states, t)
                best = max(
                    sum(w * (1 - p**m) / (1 - p) for (w, p), m in zip(regimes, widths))
                    / sum(w * t[m - 1] for (w, _), m in zip(regimes, widths))
                    for widths in product(range(1, 33), repeat=len(regimes))
                )
                self.assertAlmostEqual(rate, best, places=10)
                self.assertAlmostEqual(sum(w * max(a - rate * b for a, b in zip(y, t))
                                           for w, y in states), 0, places=11)

    def test_later_width_recovers(self):
        # Scores .0, -.1, +.2. A first-negative stop would return 1.
        self.assertEqual(sim.choose(sim.yields([.5, .8]), (1., 1.6, 1.7), 1.), 3)
        self.assertEqual(sim.choose(sim.yields([.5]), (1., 1.5), 1.), 1)

    def test_finite_horizon_against_exhaustive_paths(self):
        from functools import cache

        t = (.03, .04, .045, .05)
        tape = [(.25, .9, .9), (.8, .2), (.99, .98), (.4,), ()]

        @cache
        def value(i):
            if i == len(tape):
                return 0.
            q = tape[i]
            costs = []
            for m in range(1, len(q) + 2):
                cost = t[m - 1]
                for k in range(1, m + 1):
                    prob = math.prod(q[:k-1]) * (1 if k == m else 1 - q[k-1])
                    cost += prob * value(i + k)
                costs.append(cost)
            return min(costs)

        for i in reversed(range(len(tape))):
            cost, _ = sim.plan(tape[i:], t)
            self.assertAlmostEqual(cost, value(i), places=13)

    def test_calibration_bounds_and_true_outcomes(self):
        q = (0., .02, .7, .97, 1.)
        for error in sim.BIASES:
            est = sim.forecast(q, error)
            for actual, pred in zip(q, est):
                self.assertTrue(0 <= pred <= 1)
                self.assertLessEqual(abs(pred - actual), abs(error) + 1e-15)
            for j, (a, b) in enumerate(zip(sim.yields(q), sim.yields(est))):
                self.assertLessEqual(abs(a - b), j * (j + 1) * abs(error) / 2 + 1e-14)
        t = sim.times("zipf", .75)
        tape = [(.6, .6), (.6,), ()]
        noise = [.65, .01, .99]
        for bias in sim.BIASES:
            run = sim.replay(tape, noise, t, 4, bias)
            self.assertEqual((run.tokens, run.rounds), (3, 2))
            self.assertAlmostEqual(run.seconds, t[2] + t[1])

    def test_workloads(self):
        for key, hits in zip("abcd", (0, 10000, 25000, 10000)):
            tape = sim.workload(key, 422)
            self.assertEqual(len(tape), 50000)
            if key == "a":
                self.assertTrue(all(len(q) <= 3 for q in tape))
            else:
                self.assertEqual(sum(bool(q) and q[0] >= .93 for q in tape), hits)
            self.assertTrue(all(len(q) <= min(31, 49999 - i) for i, q in enumerate(tape)))
            noise = sim.uniforms(422)
            t = sim.times("sticky", 1.)
            for policy in (*sim.FIXED, "online"):
                run = sim.replay(tape, noise, t, policy)
                self.assertEqual(run.tokens, 50000)
                self.assertLessEqual(run.rounds, run.tokens)
                self.assertAlmostEqual(run.rate, (run.tokens / run.rounds)
                                       / (run.seconds / run.rounds), places=11)
            if key == "a":
                run = sim.replay(tape, noise, t, 4)
                self.assertTrue(2.7 < run.tokens / run.rounds < 2.9)
                self.assertLessEqual(abs(sum(x[0] for x in tape[:-1]) / 49999 - .75), .002)

    def test_prose_distribution_and_boundary(self):
        states = sim.prose_states()
        self.assertAlmostEqual(sum(w for w, p in states), 1.)
        self.assertAlmostEqual(sum(w * p for w, p in states), .75, places=5)
        self.assertTrue(all(w > 0 for w, p in states))
        t = sim.times("zipf", .75)
        cost, policy = sim.prose_plan(t, 2)
        expected = sum(w * min(2 * t[0], t[1] + (1 - p) * t[0]) for w, p in states)
        self.assertAlmostEqual(cost, expected, places=13)
        self.assertEqual(policy[0][0], 1)
        self.assertEqual(policy[20][0], 2)

    def test_aux_crossing(self):
        t = sim.times("sticky", 1.)
        states = sim.prose_states()
        baseline = sim.dinkelbach([(w, sim.yields((p,) * 3)) for w, p in states], t)
        p, m = sim.threshold(t, .001, baseline, states)
        self.assertGreater(m, 4)
        for offset in (-1e-6, 1e-6):
            best = max(sum(w * (1 + x + x*x + x**3 * sum((p + offset)**j
                           for j in range(i - 2))) for w, x in states)
                       / (t[i] + .001 * (i - 3)) for i in range(4, 32))
            self.assertEqual(best > baseline, offset > 0)
        self.assertIsNone(sim.threshold(t, .02, 100))

    def test_replacement_and_continuous_bound(self):
        t = sim.times("zipf", .75, draft=0.)
        p, m = sim.threshold(t, .0005, 100)
        self.assertAlmostEqual((1 - p**m) / (1 - p), 100 * (t[m-1] + .0005 * (m-1)))
        self.assertLess(max((1 - (p - 1e-7)**j) / (1 - p + 1e-7) /
                            (t[j-1] + .0005 * (j-1)) for j in range(1, 33)), 100)
        lower, upper = sim.continuous_bounds()
        self.assertTrue(99 < lower < upper < 100)

    def test_live_calibration_changes_width_only(self):
        # The first round establishes a live rate of one token per second.
        tape = [(), (.5,), ()]
        t = (1., 1.5)
        fast = sim.replay(tape, [.1, .52, .2], t, "online", .1)
        slow = sim.replay(tape, [.1, .52, .2], t, "online", -.1)
        self.assertEqual((fast.rounds, slow.rounds), (3, 3))
        self.assertEqual((fast.slots, slow.slots), (4, 3))
