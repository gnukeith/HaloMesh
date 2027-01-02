"""Checks use deterministic random streams and independent reference calculations."""

import unittest
import model_tree_width as model


class WidthTests(unittest.TestCase):
    def test_routes(self):
        curves = model.routes()
        self.assertAlmostEqual(curves['uniform'][3], 38.84330928325653)
        self.assertEqual(len(curves), 10)
        for name, values in curves.items():
            self.assertAlmostEqual(values[0], 10)
            self.assertEqual(len(values), 32)
            self.assertTrue(all(a <= b <= min(512, a + 10) for a, b in zip(values, values[1:])))
            if name != 'uniform':
                self.assertAlmostEqual(values[3], float(name.split()[-1]), places=9)

    def test_chain(self):
        for m in model.WIDTHS:
            self.assertEqual(model.chain(m, 0, 0.9), 1)
            self.assertEqual(model.chain(m, 1, 1), m)
            self.assertAlmostEqual(model.chain(m, .75, .75), (1 - .75**m) / .25)
        self.assertEqual(model.chain(1, .6, .8), 1)
        self.assertEqual(model.chain(6, .5, 1), 2.125)

    def test_geometry(self):
        for p in (0, *model.PROBS, 1):
            for ext in (p, .5, .95):
                previous = [model.chain(m, p, ext) for m in model.WIDTHS]
                for k in (1, 2, 4):
                    nodes = dict(model.tree(32, p, ext, k))
                    self.assertEqual(len(nodes), 32)
                    total = 0
                    for i, (path, mass) in enumerate(nodes.items()):
                        self.assertTrue(not path or path[:-1] in nodes)
                        total += mass
                        self.assertGreaterEqual(total + 1e-12, previous[i])
                        if k == 1:
                            self.assertAlmostEqual(total, previous[i])
                        previous[i] = total
        self.assertAlmostEqual(sum(dict(model.tree(4, .5, .5, 2)).values()), 2)

    def test_budget(self):
        b = model.Budget(kv=0, ms=0, extra=.1)
        times = b.times(model.routes()['zipf 31.47'])
        self.assertAlmostEqual(times[0] * 636, .75 * 29.85 + 360 * .011698176)
        self.assertAlmostEqual(times[3] * 636, 37.03)
        self.assertAlmostEqual((b.times([10] * 5)[4] - b.times([10] * 4)[3]) * 636, .1)
        self.assertAlmostEqual(model.Budget().times([10])[0] - times[0], 2 / 636 + .005)

    def test_frontier(self):
        for name, curve in model.routes().items():
            times = model.Budget().times(curve)
            for k in (1, 2, 4):
                with self.subTest(curve=name, k=k):
                    m, p = model.crossing(times, k)
                    self.assertAlmostEqual(model.commits(p, p, k)[m-1] / times[m-1], 100, places=8)
                    below = model.commits(p - 1e-8, p - 1e-8, k)
                    self.assertTrue(all(t < 100 * sec for t, sec in zip(below, times)))
        self.assertIsNone(model.crossing([1] * 32, 1))
        self.assertIsNone(model.crossing([.1] * 32, 1, mtp=0))

    def test_union_simulation(self):
        for name, curve in model.routes().items():
            with self.subTest(name=name):
                for m, (avg, se) in model.sample_routes(name, 2000).items():
                    self.assertLessEqual(abs(avg - curve[m - 1]), 5 * se + 1e-10)

    def test_acceptance_simulation(self):
        for k in (1, 2, 4):
            for p, ext in ((.5, .5), (.85, .65), (.95, .95), (.65, .95)):
                m = 24
                avg, se = model.sample_commits(m, p, ext, k, 20000)
                self.assertLessEqual(abs(avg - model.commits(p, ext, k)[m - 1]), 5 * se)

    def test_binary_optimum(self):
        # Independent reference: enumerate all binary subtree budget allocations.
        from functools import cache

        @cache
        def optimum(n, depth):
            if not n:
                return 0
            p = .65 if depth < 3 else .9
            return 1 + max(p * optimum(left, depth + 1)
                           + (1 - p) * p * optimum(n - left - 1, depth + 1)
                           for left in range(n))

        for i, tau in enumerate(model.commits(.65, .9, 2), 1):
            self.assertAlmostEqual(tau, optimum(i, 0))

    def test_two_regime(self):
        mtp = model.baseline_p()
        self.assertAlmostEqual(model.chain(4, mtp, 0), 2.88)
        for limit in (32, 128):
            times = model.Budget().times(model.routes(range(1, limit + 1))['sticky 31.47'])
            cut = model.crossing(times, 4, mtp)
            if limit == 32:
                self.assertIsNone(cut)
            else:
                m, ext = cut
                self.assertAlmostEqual(model.commits(mtp, ext, 4, limit)[m - 1] / times[m - 1], 100)
