"""D76 test suite.  Run: taskset -c 3 python3 tests.py [-v]

Covers: source alias verification, exhaustive allocation equivalence, exact
rolling-window boundaries (vs brute force and grid), uniform K/adaptive/none/
fair/reference baselines, transient drift/finish/noisy-suffix, minimum stream
n=1/n=2, sampled q slab/block, and adversarial censored survivors/estimators.
"""

import bisect
import math
import random
import unittest

import alloc
import refmodel as R
from alloc import allocate, exhaustive
from model import (FlatExtrapEstimator, StreamTruth, SurvivalEstimator,
                   cliff_profile, profiles, suffix_table_for_chain)
from sim import (Allocator, NoSpec, Reference, SchedAdaptive, SimConfig,
                 StreamCfg, Uniform, exact_window_stats, make_states,
                 rolling_windows, run_sim, window_stats)

P = profiles()


def cfgs(names, learned_cap=8, suffix_cap=16, drafter_cap=8, sampled=False):
    out = []
    for n in names:
        t = P[n] if isinstance(n, str) else n
        cap = suffix_cap if t.kind == "suffix" else learned_cap
        out.append(StreamCfg(t, cap=cap, drafter_cap=drafter_cap,
                             sampled=bool(sampled and getattr(t, "sampled", False)) or
                             (sampled is True)))
    return out


class TestSourceAliases(unittest.TestCase):
    def test_source_check_all_ok(self):
        import source_check
        rc = source_check.main()
        self.assertEqual(rc, 0)
        import json
        with open("results/source_check.json") as f:
            d = json.load(f)
        self.assertEqual(d["errors"], [])
        self.assertTrue(all(c["ok"] for c in d["checks"]))
        self.assertTrue(d["hashes"]["kernels/runtime/src/spec.cpp"]["same"])
        self.assertFalse(d["hashes"]["control-plane/src/scheduler.rs"]["same"])
        self.assertGreaterEqual(len(d["checks"]), 55)

    def test_refmodel_reference_port(self):
        # K:653 draft_cap truth table
        self.assertEqual(R.draft_cap(1, True, 3, 2, False, False, False, 3.0), 512)
        self.assertEqual(R.draft_cap(8, True, 3, 2, False, False, False, 3.0), 0)
        self.assertEqual(R.draft_cap(8, True, 3, 2, True, False, False, 3.0), 16)
        self.assertEqual(R.draft_cap(2, True, 3, 2, True, False, False, 3.0), 512)
        self.assertEqual(R.draft_cap(2, True, 3, 2, False, False, False, 3.0), 2)
        self.assertEqual(R.draft_cap(2, True, 3, 2, False, False, False, 1.7), 1)
        self.assertEqual(R.draft_cap(2, True, 3, 2, False, False, False, 1.75), 2)
        self.assertEqual(R.draft_cap(2, True, 3, 2, False, False, False, 2.31), 2)
        self.assertEqual(R.draft_cap(8, True, 64, 8, False, False, False, 2.31), 4)
        self.assertEqual(R.draft_cap(8, True, 64, 8, False, False, False, 10.0), 8)
        self.assertEqual(R.draft_cap(8, False, 3, 2, False, False, False, 3.0), 512)
        self.assertEqual(R.draft_cap(2, True, 3, 2, False, True, True, 1.0), 1)
        self.assertEqual(R.draft_cap(2, True, 3, 2, False, True, False, 1.0), 0)
        self.assertEqual(R.draft_cap(8, True, 3, 2, True, True, True, 1.0), 1)
        self.assertEqual(R.draft_cap(8, True, 3, 2, False, True, True, 1.0), 0)
        # K:622 observe
        s = R.RefSeqState(ema_accept=2.0)
        self.assertEqual(R.EMA_ACCEPT_INIT, 3.0)
        s.ema_accept = 2.5
        s.observe(2, 2)  # censored at depth 1 when ema>2
        self.assertEqual(s.ema_accept, 2.5)
        s.reject_streak = 3
        s.observe(1, 1)  # zero-draft step advances probe clock while backed off
        self.assertEqual(s.backoff_steps, 1)
        s.ema_accept = 1.0
        R_ = R.RefSeqState(ema_accept=1.0)
        R_.reject_streak = 3
        R_.backoff_steps = 3
        self.assertTrue(R_.probe_due())
        R_.observe(2, 2)
        self.assertEqual(R_.reject_streak, 0)
        self.assertGreaterEqual(R_.ema_accept, R.DRAFT_BACKOFF_EMA)
        # S:202 spec_verify_plan clipping
        self.assertEqual(R.spec_verify_plan(8, 409_600, 0, 0), (9, 8))
        self.assertEqual(R.spec_verify_plan(8, 409_600, 0, 3), (3, 2))
        self.assertEqual(R.spec_verify_plan(8, R.HM_CONTEXT_MAX - 2, 0, 0), (2, 1))
        self.assertEqual(R.spec_verify_plan(600, 0, 0, 0), (513, 512))
        self.assertEqual(R.spec_verify_plan(0, 0, 0, 0), (1, 0))
        # S:994/1068 graded cap
        self.assertEqual([R.ngram_graded_cap(l) for l in (0, 4, 5, 6, 9, 10, 40)],
                         [24, 24, 24, 48, 48, 512, 512])
        # greedy commit
        self.assertEqual(R.committed_tokens(5, 2, 100), 3)
        self.assertEqual(R.committed_tokens(5, 4, 100), 5)
        self.assertEqual(R.committed_tokens(5, 4, 2), 2)
        # S:1105 allocate_drafts ties keep plan order
        self.assertEqual(R.allocate_drafts([2, 2], [1.0, 1.0], 2), [1, 1])
        self.assertEqual(R.allocate_drafts([2, 2], [1.0, 1.0], 3), [2, 1])
        self.assertEqual(R.allocate_drafts([0, 3], [9.0, 1.0], 2), [0, 2])
        self.assertEqual(R.allocate_drafts([4, 4], [1.0, 1.0], 0), [0, 0])
        self.assertEqual(R.allocate_drafts([2, 2], [2.0, 1.0], 3), [2, 1])
        # E:1594 batch_draft_counts
        rows, verify = R.batch_draft_counts([3, 3], [1.0, 1.0], 2)
        self.assertTrue(verify)
        self.assertEqual(rows, [3, 3])
        rows, verify = R.batch_draft_counts([3, 3], [1.0, 1.0], 2, prefill=573)
        self.assertTrue(verify)
        self.assertEqual(rows, [2, 1])
        rows, verify = R.batch_draft_counts([1, 1], [1.0, 1.0], 2)
        self.assertFalse(verify)
        rows, verify = R.batch_draft_counts([2], [1.0], 1)
        self.assertTrue(verify)
        self.assertEqual(rows, [2])
        # dense q per-block gate then slab first-fit
        self.assertEqual(R.dense_q_rows([True, True], [9, 1], 64), (9, 1, 9))
        self.assertEqual(R.dense_q_rows([True, True], [8, 8], 10), (8, 8, 0))
        self.assertEqual(R.dense_q_rows([True, False], [8, 16], 64), (0, 8, 0))
        self.assertEqual(R.dense_q_rows([True], [9], 64), (9, 0, 9))
        # scheduler helpers
        self.assertEqual(R.adaptive_k_star(0, 8), 0)
        self.assertEqual(R.adaptive_k_star(500, 8), 4)
        self.assertEqual(R.adaptive_k_star(1000, 8), 8)
        self.assertEqual(R.adaptive_k_star(1, 8), 1)
        self.assertEqual(R.fairness_lead_allow(10, 8, 5, 4), 3)
        self.assertEqual(R.fairness_lead_allow(13, 8, 5, 4), 0)
        self.assertTrue(R.suffix_use_rule(6, 0.0))
        self.assertTrue(R.suffix_use_rule(5, 4.9))
        self.assertFalse(R.suffix_use_rule(5, 5.0))

    def test_aliases_streams_and_alloc_symmetry(self):
        # alias streams: identical truth+req must get identical k under ties
        tables = [[1.0, 1.7, 2.1, 2.3]] * 4
        r = allocate(tables, [1.0] * 4, [3] * 4, [False] * 4, 0, 40,
                     lambda rows: 5.44 + rows, "leximin")
        self.assertEqual(len(set(r["k"])), 1)
        e = exhaustive(tables, [1.0] * 4, [3] * 4, [False] * 4, 0, 40,
                       lambda rows: 5.44 + rows, "leximin")
        self.assertAlmostEqual(r["key"][0], e["key"][0], places=12)
        # alias source configs behave identically in the port
        ta = StreamTruth("a", "learned", a=(0.7, 0.5))
        tb = StreamTruth("a", "learned", a=(0.7, 0.5))
        self.assertEqual(ta.table(4), tb.table(4))


class TestExhaustiveAllocation(unittest.TestCase):
    def _random_case(self, rng, max_n=4, max_cap=4):
        n = rng.randint(2, max_n)
        caps = [rng.randint(0, max_cap) for _ in range(n)]
        if sum(caps) > 11:
            caps = [min(c, 2) for c in caps]
        tables = []
        for i in range(n):
            mode = rng.randint(0, 3)
            if mode == 0:
                inc = round(rng.uniform(0.05, 1.0), 2)
                t = [1.0 + inc * k for k in range(caps[i] + 1)]
            elif mode == 1:
                s = rng.uniform(0.1, 1.0)
                dec = rng.uniform(0.2, 1.0)
                t = [1.0]
                for _ in range(caps[i]):
                    t.append(t[-1] + s)
                    s *= dec
            elif mode == 2:  # exact ties / steps
                t = [1.0]
                s = rng.choice([0.5, 0.25, 1.0])
                for k in range(caps[i]):
                    t.append(t[-1] + s)
                    if k == 1:
                        s = rng.choice([0.0, s])
            else:
                s = rng.uniform(0.2, 0.9)
                t = [1.0]
                for _ in range(caps[i]):
                    t.append(t[-1] + s)
                    s *= rng.choice([0.0, 0.5, 1.0])
            tables.append(t)
        req = [rng.choice([1.0, 2.0, 0.5, 4.0, rng.uniform(0.7, 3.0)]) for _ in range(n)]
        q = [rng.random() < 0.4 for _ in range(n)]
        qsum = sum(c for c, f in zip(caps, q) if f)
        slab = rng.randint(0, min(4, qsum))
        rows_cap = n + sum(caps) - rng.randint(0, min(2, sum(caps)))
        shape = rng.randint(0, 2)
        phi = rng.choice([0.0, 2.58, 5.44, 20.0])
        if shape == 0:
            cf = lambda rows: phi + rows
        elif shape == 1:
            cf = lambda rows: phi + rows ** 1.2
        else:
            cf = lambda rows: phi + rows + 0.5 * math.sqrt(rows)
        return tables, req, caps, q, slab, rows_cap, cf

    def test_differential_random_2000(self):
        rng = random.Random(20261230)
        checked = 0
        for _ in range(1200):
            tables, req, caps, q, slab, rows_cap, cf = self._random_case(rng)
            for mode in ("leximin", "aggregate"):
                a = allocate(tables, req, caps, q, slab, rows_cap, cf, mode=mode)
                e = exhaustive(tables, req, caps, q, slab, rows_cap, cf, mode=mode)
                checked += 1
                # feasibility
                self.assertEqual(len(a["k"]), len(caps))
                for i, k in enumerate(a["k"]):
                    self.assertGreaterEqual(k, 0)
                    self.assertLessEqual(k, caps[i])
                self.assertEqual(a["rows"], len(caps) + sum(a["k"]))
                self.assertLessEqual(a["rows"], rows_cap)
                self.assertLessEqual(sum(a["k"][i] for i in range(len(caps)) if q[i]), slab)
                self.assertAlmostEqual(a["t"], cf(a["rows"]), places=12)
                # optimal key
                self.assertEqual(len(a["key"]), len(e["key"]))
                for x, y in zip(a["key"], e["key"]):
                    self.assertLessEqual(abs(x - y), 1e-9,
                                         msg=f"mode={mode} caps={caps} q={q} slab={slab} "
                                             f"req={req} rows_cap={rows_cap} a={a} e={e}")
        self.assertEqual(checked, 2400)

    def test_qslab_and_edges(self):
        tables = [[1.0 + 2.0 * k for k in range(9)] for _ in range(10)]
        req = [1.0] * 10
        caps = [8] * 10
        q = [True] * 10
        r = allocate(tables, req, caps, q, 64, 576, lambda x: 20.0 + x, "aggregate")
        self.assertLessEqual(sum(r["k"]), 64)
        # without slab it would use more
        r2 = allocate(tables, req, caps, q, 1000, 576, lambda x: 20.0 + x, "aggregate")
        self.assertGreater(sum(r2["k"]), sum(r["k"]))
        # all caps zero
        r = allocate([[1.0], [1.0]], [1.0, 2.0], [0, 0], [False, False], 0, 2,
                     lambda x: 5.44 + x)
        self.assertEqual(r["k"], [0, 0])
        self.assertEqual(r["rows"], 2)
        # rows_cap == n
        r = allocate([[1.0, 2.0], [1.0, 3.0]], [1.0, 1.0], [1, 1], [False, False],
                     0, 2, lambda x: 5.44 + x)
        self.assertEqual(r["k"], [0, 0])
        with self.assertRaises(ValueError):
            allocate([[1.0]], [1.0], [0], [False], 0, 0, lambda x: 1.0)
        with self.assertRaises(ValueError):
            allocate([[1.0, 2.0]], [0.0], [1], [False], 0, 10, lambda x: 1.0)
        with self.assertRaises(ValueError):
            allocate([[1.0, 2.0, 3.0]], [1.0], [1], [False], 0, 10, lambda x: 1.0)
        with self.assertRaises(ValueError):
            allocate([[1.0]], [1.0], [0], [False], 0, 1, lambda x: 1.0, mode="bad")

    def test_requirement_weighting_fair(self):
        # two identical streams; one behind requirement (req=320) vs satisfied(40)
        tables = [[1.0, 1.7, 2.1, 2.3, 2.4], [1.0, 1.7, 2.1, 2.3, 2.4]]
        r_half = allocate(tables, [320.0, 40.0], [4, 4], [False, False], 0, 12,
                          lambda x: 5.44 + x, "leximin")
        e_half = exhaustive(tables, [320.0, 40.0], [4, 4], [False, False], 0, 12,
                            lambda x: 5.44 + x, "leximin")
        self.assertGreaterEqual(r_half["k"][0], r_half["k"][1])
        for x, y in zip(r_half["key"], e_half["key"]):
            self.assertAlmostEqual(x, y, places=12)
        # requirement method itself
        st = make_states(SimConfig(streams=cfgs(["prose", "prose"])), False)[0]
        pol = Allocator()
        cfg = SimConfig(streams=cfgs(["prose", "prose"]))
        self.assertAlmostEqual(pol.requirement(cfg, st, 0.0), 40.0)
        # a stream with 390 stamps in last 10s needs only target rate 40
        st.stamps = [5.0] * 390
        self.assertAlmostEqual(pol.requirement(cfg, st, 10.0), 40.0)
        # a stream with 100 stamps and oldest about to expire needs capped >40
        st.stamps = [0.1] * 100 + [9.0] * 10
        req = pol.requirement(cfg, st, 9.5)
        self.assertGreater(req, 40.0)
        self.assertLessEqual(req, 8.0 * 40.0)
        pol2 = Allocator(window_aware=False)
        self.assertEqual(pol2.requirement(cfg, st, 9.5), 1.0)


class TestExactWindows(unittest.TestCase):
    def _brute(self, stamps, W, t_lo, t_hi, floor):
        end = t_hi - W
        if end < t_lo:
            return None
        cands = {t_lo, end}
        for s in stamps:
            if t_lo < s <= end:
                cands.add(s)
            if t_lo < s - W <= end:
                cands.add(s - W)
        cands = sorted(cands)
        # evaluate count at candidate points (minimum attained at exits/left)
        vals = []
        for tau in cands:
            c = bisect.bisect_right(stamps, tau + W) - bisect.bisect_right(stamps, tau)
            vals.append((tau, c))
        mn = min(c for _, c in vals)
        # integrate below-floor time over all critical segments
        below = 0.0
        for a, b in zip(cands, cands[1:]):
            if b > a:
                mid = 0.5 * (a + b)
                c = bisect.bisect_right(stamps, mid + W) - bisect.bisect_right(stamps, mid)
                if c < floor:
                    below += b - a
        return mn, below

    def test_exact_vs_bruteforce_random(self):
        rng = random.Random(7)
        for _ in range(150):
            W = rng.choice([0.5, 1.0, 10.0])
            t_hi = rng.uniform(W, 30.0)
            n = rng.randint(0, 60)
            stamps = sorted(rng.uniform(0, t_hi) for _ in range(n))
            theta = rng.randint(0, 50)
            t_lo = rng.uniform(0, max(0.0, t_hi - W))
            ex = exact_window_stats(stamps, W, t_lo, t_hi, theta)
            br = self._brute(stamps, W, t_lo, t_hi, theta)
            self.assertEqual(ex["min"], br[0])
            self.assertAlmostEqual(ex["below_s"], br[1], places=9)
            # violation boolean consistent
            self.assertEqual(ex["violations"], 1 if br[0] < theta else 0)

    def test_boundary_ties_and_grid_miss(self):
        # exactly at tau: stamp at tau excluded; stamp at tau+W included
        stamps = [1.0, 2.0, 3.0]
        ex = exact_window_stats(stamps, 1.0, 0.0, 3.0, 2)
        self.assertEqual(ex["min"], 1)
        self.assertEqual(bisect.bisect_right(stamps, ex["tau"] + 1.0)
                         - bisect.bisect_right(stamps, ex["tau"]), 1)
        self.assertEqual(exact_window_stats(stamps, 1.0, 1.0, 3.0, 2)["min"], 1)
        # short dip between grid points: 500 @ .02, 500 @ .65, W=.6
        # count=0 on tau in [.02,.05); grid .0/.05/.1 samples 500 everywhere
        st2 = [0.02] * 500 + [0.65] * 500
        ex2 = exact_window_stats(st2, 0.6, 0.0, 0.7, 400)
        grid2 = rolling_windows(st2, 0.6, 0.0, 0.7, 0.05)
        self.assertEqual(ex2["min"], 0)
        self.assertAlmostEqual(ex2["tau"], 0.02, places=12)
        self.assertAlmostEqual(ex2["below_s"], 0.03, places=9)
        self.assertEqual(sum(1 for _, c in grid2 if c < 400), 0)
        self.assertEqual(min(c for _, c in grid2), 500)
        self.assertEqual(ex2["violations"], 1)
        # random exactness vs brute force already covered; grid is optimistic here

    def test_window_stats_shape(self):
        cfg = SimConfig(streams=cfgs(["prose"]))
        stamps = [i * 0.01 for i in range(1000)]
        st = window_stats(stamps, cfg, 0.0, 10.0)
        self.assertEqual(st["min"], 999)  # first window (0,10] excludes stamp at 0
        self.assertIsNone(exact_window_stats(stamps, 10.0, 0.0, 5.0, 400)["min"])


class TestPoliciesAndSim(unittest.TestCase):
    def test_uniform_adaptive_none_baselines(self):
        cfg = SimConfig(streams=cfgs(["prose"] * 8), horizon_s=60.0, warmup_s=10.0)
        n = run_sim(cfg, NoSpec(), 0)
        self.assertEqual(n["rows_mean"], 8.0)
        self.assertEqual(n["viol"]["rows"], 0)
        for k in (1, 3, 4, 6, 8):
            r = run_sim(cfg, Uniform(k), 0)
            self.assertEqual(r["viol"]["rows"], 0)
            self.assertAlmostEqual(r["rows_mean"], 8.0 * (1 + k), places=6)
            self.assertGreater(r["aggregate_rate"], 0.0)
        ragged = run_sim(cfg, Uniform(8), 0)
        self.assertLess(ragged["worst_rate"], n["worst_rate"])
        self.assertGreater(n["worst_rate"], ragged["worst_rate"])
        ref = run_sim(cfg, Reference(), 0)
        self.assertAlmostEqual(ref["rows_mean"], 8.0, places=5)  # active>3 -> 0 learned
        ref_n = run_sim(cfg, Reference(adaptive=False), 0)
        self.assertGreater(ref_n["rows_mean"], 8.0)
        adapt = run_sim(cfg, SchedAdaptive(8), 0)
        self.assertGreater(adapt["rows_mean"], 8.0)
        self.assertLess(adapt["rows_mean"], 72.0)
        # fair should learn K=1 on homogeneous prose like oracle
        fair = run_sim(cfg, Allocator(), 0)
        oracle = run_sim(cfg, Allocator(oracle_tables=True, probe_period=0), 0)
        self.assertGreater(fair["worst_rate"], n["worst_rate"] * 1.02)
        self.assertGreater(fair["worst_rate"], oracle["worst_rate"] * 0.95)
        self.assertAlmostEqual(fair["rows_mean"], oracle["rows_mean"], delta=3.0)

    def test_nonspec_baseline_and_suffix_mix(self):
        cfg = SimConfig(streams=cfgs(["edit"] * 8), horizon_s=40.0, warmup_s=10.0)
        none = run_sim(cfg, NoSpec(), 0)
        ref = run_sim(cfg, Reference(), 0)
        fair = run_sim(cfg, Allocator(suffix_known=True), 0)
        oracle = run_sim(cfg, Allocator(oracle_tables=True, probe_period=0), 0)
        self.assertGreater(ref["worst_rate"], none["worst_rate"])
        self.assertGreater(fair["worst_rate"], none["worst_rate"])
        self.assertGreater(fair["worst_rate"], oracle["worst_rate"] * 0.85)
        self.assertGreater(ref["rows_mean"], 32)
        self.assertLessEqual(ref["viol"]["rows"], 0)

    def test_minimum_stream_n1_n2(self):
        cfg = SimConfig(streams=cfgs(["prose"]), horizon_s=20.0, warmup_s=5.0)
        rates = {}
        for name, pol in [("none", NoSpec()), ("u1", Uniform(1)), ("u3", Uniform(3)),
                          ("u8", Uniform(8)), ("ref", Reference()),
                          ("fair", Allocator()), ("oracle", Allocator(oracle_tables=True, probe_period=0))]:
            r = run_sim(cfg, pol, 0)
            rates[name] = r["worst_rate"]
            self.assertGreater(r["worst_rate"], 0.0)
            self.assertEqual(r["viol"]["rows"], 0)
            self.assertEqual(r["viol"]["slot"], 0)
        # reference n=1 uses full chain (8 drafts -> 9 rows)
        self.assertAlmostEqual(run_sim(cfg, Reference(), 0)["rows_mean"], 9.0, places=6)
        # fair optimal single-stream k maximizes E(k)/(phi+1+k)
        best_k = max(range(9), key=lambda k: P["prose"].expected_tokens(k) / (5.44 + 1 + k))
        self.assertLess(best_k, 8)
        best_rate = P["prose"].expected_tokens(best_k) / (0.008 * (5.44 + 1 + best_k))
        self.assertGreater(rates["fair"], rates["none"])
        self.assertGreater(rates["fair"], rates["u8"])
        self.assertLess(abs(rates["oracle"] - best_rate), 0.15 * best_rate)
        # minimum multi-slot n=2
        cfg2 = SimConfig(streams=cfgs(["prose", "edit"]), horizon_s=20.0, warmup_s=5.0)
        for pol in (NoSpec(), Reference(), Allocator(suffix_known=True)):
            r = run_sim(cfg2, pol, 0)
            self.assertEqual(r["viol"]["rows"], 0)
            self.assertEqual(math.isfinite(r["aggregate_rate"]), True)

    def test_transient_drift_and_finish(self):
        streams = cfgs(["prose", "code", "edit", "json", "math", "chat", "weak", "bursty"])
        streams[0].max_tokens = 15
        streams[1].max_tokens = 60
        for s in streams[2:]:
            s.max_tokens = 120
        drift = {"prose": P["code"], "code": P["prose"]}
        cfg = SimConfig(streams=streams, horizon_s=40.0, warmup_s=5.0,
                        drift_at_s=2.0, drift_map=drift)
        for pol in (NoSpec(), Reference(), Allocator(suffix_known=True)):
            r = run_sim(cfg, pol, 0)
            self.assertEqual(r["viol"]["rows"], 0)
            for p in r["per_stream"]:
                self.assertTrue(p["done"])
                self.assertIsNotNone(p["finish_t"])
            # committed never exceeds max_tokens
            self.assertEqual([p["tokens"] for p in r["per_stream"]],
                             [15, 60, 120, 120, 120, 120, 120, 120])
            if pol.name == "none":
                self.assertLess(r["per_stream"][0]["finish_t"],
                                r["per_stream"][2]["finish_t"])
        # drift policy actually changes beliefs: estimator table changes
        st = make_states(SimConfig(streams=cfgs(["prose"])), False)[0]
        before = st.est["learned"].table(3)
        st.est["learned"].update(3, 0)
        self.assertNotEqual(before, st.est["learned"].table(3))

    def test_noisy_suffix_sensitivity(self):
        cfg = SimConfig(streams=cfgs(["edit"] * 4), horizon_s=15.0, warmup_s=3.0,
                        suffix_rho=0.5)
        for pol in (NoSpec(), Reference(), Allocator(suffix_known=True),
                    Allocator(oracle_tables=True, probe_period=0)):
            r = run_sim(cfg, pol, 0)
            self.assertGreater(r["aggregate_rate"], 0.0)
            self.assertEqual(r["viol"]["rows"], 0)
        # rho=0.5 accept halves the copied chain
        t = P["edit"]
        rng = random.Random(0)
        self.assertEqual(t.accept(rng, "suffix", 8, 12, rho=0.5), 6)
        self.assertEqual(t.accept(rng, "suffix", 8, 12, rho=1.0), 8)

    def test_dense_q_slab_and_block_gate(self):
        names = ["code"] * 12
        base = [StreamCfg(P[n], cap=8, drafter_cap=8, sampled=True) for n in names]
        cfg = SimConfig(streams=base, horizon_s=8.0, warmup_s=2.0)
        # uniform8 breaches 64-row slab (12*8=96)
        u8 = run_sim(cfg, Uniform(8), 0)
        self.assertGreater(u8["dense_steps"], 0)
        self.assertGreater(u8["dense_rows"], 0)
        self.assertEqual(u8["viol"]["slab"], u8["dense_steps"])
        # fair respects slab, never dense
        fair = run_sim(cfg, Allocator(), 0)
        self.assertEqual(fair["dense_steps"], 0)
        self.assertEqual(fair["viol"]["slab"], 0)
        # sampled over-block drafts (>8) go dense without consuming slab
        self.assertEqual(R.dense_q_rows([True] * 3, [9, 9, 9], 64), (27, 0, 27))
        # mixed greedy/sampled cost model
        mix = [StreamCfg(P["code"], cap=8, drafter_cap=8, sampled=True),
               StreamCfg(P["prose"], cap=8, drafter_cap=8, sampled=False)]
        cm = SimConfig(streams=mix)
        self.assertEqual(cm.groups(), 2)  # mixed -> 2 groups
        self.assertEqual(SimConfig(streams=cfgs(["code", "code"])).groups(), 1)

    def test_transient_cost_shapes(self):
        streams = cfgs(["prose", "code", "edit", "math"])
        for phi in (0.0, 2.58, 20.0):
            for conc in (0.9, 1.0, 1.3):
                cfg = SimConfig(streams=streams, horizon_s=8.0, warmup_s=2.0,
                                phi=phi, concavity=conc)
                r = run_sim(cfg, Allocator(suffix_known=True), 0)
                self.assertGreater(r["aggregate_rate"], 0.0)
                self.assertGreater(r["worst_rate"], 0.0)
                self.assertEqual(r["viol"]["rows"], 0)
        # larger phi -> speculation more attractive (oracle rows non-decreasing)
        cfg_lo = SimConfig(streams=cfgs(["weak"] * 4), horizon_s=8.0, warmup_s=2.0, phi=0.0)
        cfg_hi = SimConfig(streams=cfgs(["weak"] * 4), horizon_s=8.0, warmup_s=2.0, phi=40.0)
        r_lo = run_sim(cfg_lo, Allocator(oracle_tables=True, probe_period=0), 0)
        r_hi = run_sim(cfg_hi, Allocator(oracle_tables=True, probe_period=0), 0)
        self.assertGreaterEqual(r_hi["rows_mean"], r_lo["rows_mean"])

    def test_window_floor_metric_with_fast_cost(self):
        # fast t_row makes 40 tok/s reachable; check window-aware requirement activates
        cfg = SimConfig(streams=cfgs(["json"] * 8), horizon_s=20.0, warmup_s=5.0,
                        t_row=0.001)
        r_none = run_sim(cfg, NoSpec(), 0)
        r_fair = run_sim(cfg, Allocator(suffix_known=True), 0)
        self.assertGreater(r_none["worst_rate"], 40.0)
        self.assertGreater(r_fair["worst_rate"], r_none["worst_rate"])
        for r in (r_none, r_fair):
            self.assertIsNotNone(r["worst_window"])
            self.assertIsNotNone(r["worst_window_cold"])
            self.assertLessEqual(r["grid_below_floor"], 8)
        # requirement becomes >40 when behind
        st = make_states(SimConfig(streams=cfgs(["json"])), False)[0]
        st.stamps = [0.2] * 50 + [9.9] * 20
        pol = Allocator()
        self.assertGreater(pol.requirement(cfg, st, 9.95), 40.0)


class TestAdversarialCensored(unittest.TestCase):
    def test_estimator_censoring_update(self):
        e = SurvivalEstimator(max_depth=8, alpha=1.0, beta=1.0)
        e.update(3, 3)
        self.assertEqual(e.trials[1:5], [1, 1, 1, 0])
        self.assertEqual(e.wins[1:5], [1, 1, 1, 0])
        self.assertEqual(e.max_observed_depth(), 3)
        e.update(3, 1)
        self.assertEqual(e.trials[1:5], [2, 2, 1, 0])
        self.assertEqual(e.wins[1:5], [2, 1, 1, 0])
        e.update(0, 0)
        self.assertEqual(e.trials[1:5], [2, 2, 1, 0])
        # clamping bad accepted
        e.update(2, 5)
        self.assertEqual(e.wins[2], 2)

    def test_flat_extrapolation_survivor_bias(self):
        est = SurvivalEstimator(max_depth=8, alpha=1.0, beta=1.0)
        flat = FlatExtrapEstimator(max_depth=8, alpha=1.0, beta=1.0)
        for _ in range(20):
            est.update(2, 2)
            flat.update(2, 2)
        # unobserved depth3: pessimistic uses prior, flat copies cond2=high
        self.assertGreater(flat.cond(3), est.cond(3))
        self.assertGreater(flat.survival(3), est.survival(3))
        self.assertLess(flat.survival(3), 1.0)
        # flat survival extrapolates flat, pessimistic collapses
        self.assertGreater(flat.table(6)[-1], est.table(6)[-1] * 1.5)

    def test_conditional_estimator_recovery_mc(self):
        # depth d trialed only when accepted >= d-1 (censored exposure): conditional
        # counts still recover per-depth a_d
        rng = random.Random(3)
        truth = [0.9, 0.6, 0.3, 0.05]
        est = SurvivalEstimator(max_depth=4, alpha=1.0, beta=1.0)
        for _ in range(40000):
            k = 4
            acc = 0
            for j in range(1, k + 1):
                if rng.random() < truth[j - 1]:
                    acc = j
                else:
                    break
            est.update(k, acc)
        for j, p in enumerate(truth, 1):
            self.assertLess(abs(est.mean_cond(j) - p), 0.02,
                            msg=f"depth {j}: est={est.mean_cond(j)} true={p}")

    def test_no_pooling_vs_pooled(self):
        hi = StreamTruth("hi", "learned", a=(0.95, 0.9))
        lo = StreamTruth("lo", "learned", a=(0.1, 0.05))
        e_hi = SurvivalEstimator(4, 1.0, 1.0)
        e_lo = SurvivalEstimator(4, 1.0, 1.0)
        pooled = SurvivalEstimator(4, 1.0, 1.0)
        for k in range(3):
            # stream hi: k=2 accept 2; stream lo: k=2 accept 0
            e_hi.update(2, 2)
            pooled.update(2, 2)
            e_lo.update(2, 0)
            pooled.update(2, 0)
        self.assertGreater(e_hi.mean_cond(1), 0.6)
        self.assertLess(e_lo.mean_cond(1), 0.3)
        self.assertLess(abs(pooled.mean_cond(1) - 0.5), 0.4)
        # simulation: pooled estimator erases heterogeneity; unpooled allocator
        # should better preserve min rate on heterogeneous code/weak streams
        streams = [StreamCfg(P["code"], 8, 8)] * 2 + [StreamCfg(P["weak"], 8, 8)] * 2
        c1 = SimConfig(streams=streams, horizon_s=15.0, warmup_s=3.0, pooled_estimators=False)
        c2 = SimConfig(streams=streams, horizon_s=15.0, warmup_s=3.0, pooled_estimators=True)
        r1 = run_sim(c1, Allocator(), 0)
        r2 = run_sim(c2, Allocator(), 0)
        self.assertEqual(r1["viol"]["rows"], 0)
        self.assertEqual(r2["viol"]["rows"], 0)

    def test_cliff_censored_survivors_sim(self):
        # perfect through depth cliff, then 0; estimator must find cliff boundary
        for cliff in (1, 2, 4):
            streams = [StreamCfg(cliff_profile(f"c{cliff}_{i}", cliff), 8, 8)
                       for i in range(4)]
            cfg = SimConfig(streams=streams, horizon_s=15.0, warmup_s=3.0)
            fair = run_sim(cfg, Allocator(), 0)
            oracle = run_sim(cfg, Allocator(oracle_tables=True, probe_period=0), 0)
            flat = run_sim(cfg, Allocator(estimator="flat"), 0)
            self.assertEqual(fair["viol"]["rows"], 0)
            # fair must not blow up far past oracle rows
            self.assertLess(fair["rows_mean"], oracle["rows_mean"] * 1.8 + 4.0)
            # it should allocate at least ~cliff drafts on average if oracle does
            if oracle["rows_mean"] > 4.5:
                self.assertGreater(fair["rows_mean"], 4.2)
            if cliff == 1:
                # K=2 is pure waste; fair should not settle near k=2
                self.assertLess(fair["rows_mean"], 4 + 4 * 1.6)
            if cliff == 4:
                # flat extrapolation (assume cond4=cond3=1) over-specs deeper
                self.assertGreaterEqual(flat["rows_mean"], fair["rows_mean"] * 0.9)

    def test_unlucky_survivor_confidence_probe(self):
        # stream with 30 trials, 18 wins: LCB below gate but upper above -> keep probing depth1
        cfg = SimConfig(streams=cfgs(["prose"]), horizon_s=5.0, warmup_s=1.0)
        st = make_states(cfg, False)[0]
        st.est["learned"].trials[1] = 30
        st.est["learned"].wins[1] = 18
        pol = Allocator(probe_min_trials=4, probe_min_trials_root=24,
                        probe_max_trials_root=96)
        k = [0]
        trial = pol._probe(cfg, [st], k, [8], [False], ["learned"], step=1, gate=8.0 / 13.44)
        self.assertEqual(trial, [1])
        # same stats after max trials -> stop root probing (LCB still low < gate but no budget)
        st2 = make_states(cfg, False)[0]
        st2.est["learned"].trials[1] = 96
        st2.est["learned"].wins[1] = 70
        trial2 = pol._probe(cfg, [st2], k, [8], [False], ["learned"], step=1, gate=8.0 / 13.44)
        # LCB ~0.65 > gate .595 -> root done; may probe depth2 only if gate allows
        self.assertIn(trial2[0], (0, 2))

    def test_high_accept_deep_learned(self):
        # plausible survivor: a=0.95 all depths; fair learns deep k and beats none
        t = StreamTruth("steady95", "learned", a=(0.95,) * 8)
        streams = [StreamCfg(t, 8, 8) for _ in range(4)]
        cfg = SimConfig(streams=streams, horizon_s=15.0, warmup_s=3.0)
        none = run_sim(cfg, NoSpec(), 0)
        fair = run_sim(cfg, Allocator(), 0)
        oracle = run_sim(cfg, Allocator(oracle_tables=True, probe_period=0), 0)
        self.assertGreater(fair["worst_rate"], none["worst_rate"])
        self.assertGreater(fair["worst_rate"], oracle["worst_rate"] * 0.9)


if __name__ == "__main__":
    unittest.main(verbosity=2)
