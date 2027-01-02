#!/usr/bin/env python3
"""Unit tests for spec_ablation_sim.py (run: taskset -c 11 python3 -m unittest -v)."""

import contextlib
import io
import random
import unittest

import spec_ablation_sim as sim


class TestPorts(unittest.TestCase):
    def test_dinkelbach_exact(self):
        # Closed form recomputed independently
        k_e, k_t, layers, alpha = 384, 6, 40, 0.5303
        sh = 14505089344.0 / (layers * 18800640.0)
        sp = k_t * (1.0 - alpha) / k_e

        def ub(s, m):
            us = k_e - (k_e - k_t) * (1.0 - sp) ** (m - 1)
            return k_e * (1.0 - (1.0 - us / k_e) ** s)

        th = [(ub(s, 5) - ub(s, 4)) / (sh + ub(s, 5)) for s in range(1, 9)]
        t1 = th[0]
        best8 = max(th)
        self.assertAlmostEqual(sim.dinkelbach_ratio(1), 1.0, places=12)
        self.assertAlmostEqual(sim.dinkelbach_ratio(8), best8 / t1, places=12)
        self.assertAlmostEqual(sim.stream_min_cum_prob(0.30, 1), 0.30, places=12)
        thr8 = sim.stream_min_cum_prob(0.30, 8)
        self.assertAlmostEqual(thr8, 0.30 * best8 / t1, places=12)
        self.assertGreater(thr8, 0.47)
        self.assertLess(thr8, 0.49)
        # Monotone saturation past peak marginal cost
        self.assertAlmostEqual(sim.dinkelbach_ratio(16), sim.dinkelbach_ratio(8), places=12)

    def test_prefix_length_exact(self):
        p = [0.55, 0.42, 0.33, 0.27]
        # cum 0.55*0.42=0.231 < 0.3 on j=1 -> chosen 2
        self.assertEqual(sim.current_prefix_k(4, p, 0.30), 2)
        # threshold 0.48 S=8: 0.55>=.48, .231<.48 -> 2; p=0.4 stops at 1
        self.assertEqual(sim.current_prefix_k(8, [0.4, 0.3, 0.2], 0.4808), 1)
        self.assertEqual(sim.current_prefix_k(8, [0.9] * 8, 0.30), 8)
        self.assertEqual(sim.current_prefix_k(0, [0.9], 0.3), 0)
        self.assertEqual(sim.current_prefix_k(5, [0.9] * 5, 0.0), 5)

    def test_seq_ctrl_observe_cap_port(self):
        c = sim.SeqCtrl()
        self.assertEqual(c.ema_accept, 3.0)
        # active>max_active disables non-suffix drafting
        self.assertEqual(c.draft_cap(8, True, max_active=3, multi_k=2, block=5), 0)
        self.assertEqual(c.draft_cap(8, True, max_active=8, multi_k=2, block=5), 2)
        self.assertEqual(c.draft_cap(1, True, max_active=8, multi_k=2, block=8), 512)
        # 3 zero-accept rows -> backed off, probes 1 every 4 steps
        for _ in range(3):
            c.observe(3, 1)
        self.assertTrue(c.backed_off())
        self.assertEqual(c.draft_cap(8, True, max_active=8, multi_k=2, block=5), 0)
        c.observe(1, 1)
        c.observe(1, 1)
        c.observe(1, 1)
        self.assertEqual(c.backoff_steps, 3)
        self.assertEqual(c.draft_cap(8, True, max_active=8, multi_k=2, block=5), 1)
        # suffix hit at S>max_active gives 16
        c.reject_streak = 0
        c.suffix_hit = True
        self.assertEqual(c.draft_cap(8, True, max_active=3, multi_k=2, block=5), 16)
        c.suffix_hit = False
        # censored perfect 1-draft does not lower EMA above 2
        c2 = sim.SeqCtrl()
        c2.observe(2, 2)
        self.assertEqual(c2.ema_accept, 3.0)


class TestSamAndTree(unittest.TestCase):
    def test_sam_exact_matches_bruteforce(self):
        rng = random.Random(4242)
        for _ in range(400):
            data = [rng.randrange(5) for _ in range(rng.randrange(1, 48))]
            sam = sim.SuffixAutomaton()
            for tok in data:
                sam.extend(tok)
            got_len, got_end, got_cont = sam.longest_previous_occurrence(1, 64)
            exp_len, exp_end, exp_cont = sim.brute_sam_verdict(data, 1)
            self.assertEqual(got_len, exp_len, f"data={data} got={got_len} exp={exp_len}")
            self.assertEqual(got_cont, exp_cont, f"data={data}")
            if got_len:
                self.assertEqual(data[got_end - got_len:got_end], data[-got_len:])

    def test_sam_linear_states_and_long_copy(self):
        sam = sim.SuffixAutomaton()
        pat = [(i * 17 + 3) % 101 for i in range(40)]
        for tok in pat:
            sam.extend(tok)
        self.assertLessEqual(sam.states, 2 * len(pat))
        for tok in pat:
            sam.extend(tok)
        mlen, end, cont = sam.longest_previous_occurrence(1, 64)
        self.assertGreaterEqual(mlen, 40)
        self.assertEqual(cont[:40], pat)
        # "abcabcabc" copies continuation length n-end after matched prefix
        s2 = sim.SuffixAutomaton()
        for t in [1, 2, 3, 1, 2, 3, 1, 2, 3]:
            s2.extend(t)
        ml, en, ct = s2.longest_previous_occurrence(1, 64)
        self.assertEqual((ml, ct), (6, [1, 2, 3]))

    def test_short_match_sam_vs_current_4gram(self):
        # current ngram_draft requires minimum 4 exact tokens; SAM catches 1..3
        sam = sim.SuffixAutomaton()
        hist = [10, 20, 30, 40, 99, 10, 20, 30]
        for t in hist:
            sam.extend(t)
        ml, _, cont = sam.longest_previous_occurrence(1, 16)
        self.assertEqual(ml, 3)
        self.assertEqual(cont[0], 40)
        self.assertEqual(len(cont), 5)

    def test_prompt_repo_prefix_tree(self):
        tree = sim.PromptRepoPrefixTree()
        tree.build([[1, 2, 3, 4, 5], [7, 8, 9], [1, 2, 99]])
        mlen, ext = tree.extend_suffix([4, 5, 7, 8], min_len=2, max_ext=8)
        self.assertEqual(mlen, 2)
        self.assertEqual(ext, [9])
        mlen2, ext2 = tree.extend_suffix([1, 2], min_len=2, max_ext=8)
        self.assertGreaterEqual(mlen2, 2)
        self.assertTrue(ext2 in ([3, 4, 5], [99]))

    def test_ev_adaptive_bruteforce_single_slot(self):
        cm = sim.CostModel()
        s = sim.Simulator(cm)
        prof = sim.PROFILES["prose_chat"]
        rng = random.Random(7)
        st = sim.SessionState()
        for _ in range(20):
            st.append(1)
        for kc in (0.35, 0.55, 0.75, 0.95):
            # force a draw with p0=kc profile constant
            p = [kc] * 8
            dr = {"p": p, "skills": [0.98] * 8, "match_len": 0, "u": [0.5] * 32,
                  "u_branch": 0.5, "u_child": [0.5] * 16, "copy_p": 0.94}
            arm = sim.ARMS["ds2_adaptive"]
            ks, hext = s.choose_adaptive_dual(arm, [st], [dr], True, 1, [{"sam_ext_len": 0}])

            def ratio(k):
                h = [min(0.96, p[d] * 0.985) for d in range(8)]
                ev = sim.ev_linear(k, h)
                vf, vr = s.verify_cost(1, 1 + k)
                dc = s.draft_cost(arm, [k], True, [0])
                dms = sum(dc[x] for x in ("layer", "head", "tail", "sync", "rdma", "other"))
                rb = 0.0
                if k > 0:
                    rej = 1 + k - ev
                    if rej > 0.01:
                        rb = cm.rollback_fixed_ms + cm.rollback_row_ms * rej
                return ev / (vf + vr + dms + rb)

            best = max(range(0, 9), key=ratio)
            self.assertAlmostEqual(ratio(ks[0]), ratio(best), places=12,
                                   msg=f"p0={kc} chosen={ks[0]} best={best}")

    def test_tree_accounting_forced(self):
        cm = sim.CostModel()
        s = sim.Simulator(cm)
        arm = sim.ARMS["ds2_full"]
        st = sim.SessionState()
        # force adaptive to choose k>=1 and tree trigger via p1=0.35
        dr = {"p": [0.35] * 8, "skills": [0.98] * 8, "match_len": 0,
              "u": [0.0, 0.0, 0.99, 0.99, 0.99, 0.99, 0.99, 0.99] + [0.99] * 24,
              "u_branch": 0.0, "u_child": [0.0, 0.0] + [0.99] * 14, "copy_p": 0.94}
        # seed ctrl with hits so adaptive picks k=2
        st.ctrl.hit_ema = [0.6, 0.5, 0.4, 0.3, 0.2, 0.2, 0.2, 0.2]
        st.ctrl.hit_n = [10] * 8
        acc = s.run_step(arm, [st], [dr], True, 0, random.Random(1), [{"sam_ext_len": 0}])
        # Either tree or linear; if tree, verify rows = 1+2k and waste = rows - commits
        if acc.tree_steps:
            self.assertEqual(acc.rows, 1 + 2 * acc.max_k)
            self.assertFalse(acc.engine_linear)
        self.assertEqual(acc.rows - acc.committed, acc.waste_rows)
        self.assertEqual(acc.waste_rows, acc.rows - acc.committed)
        self.assertAlmostEqual(acc.rollback_ms,
                               cm.rollback_fixed_ms * acc.rollback_slots +
                               cm.rollback_row_ms * acc.rollback_rows, places=12)
        if acc.rollback_slots:
            self.assertLess(acc.committed, acc.rows)
        # forced full reject tree: root misses branch
        dr2 = dict(dr)
        dr2["u_branch"] = 0.99
        acc2 = s.run_step(arm, [st], [dr2], True, 1, random.Random(1), [{"sam_ext_len": 0}])
        self.assertEqual(acc2.committed, 1)
        self.assertEqual(acc2.rollback_rows, acc2.rows - 1)
        self.assertEqual(acc2.rollback_slots, 1)


class TestAccounting(unittest.TestCase):
    def _force_draw(self, p, skill, u0, u1):
        u = [0.99] * 32
        u[0], u[1] = u0, u1
        return {"p": [p] * 8, "skills": [skill] * 8, "match_len": 0, "u": u,
                "u_branch": 0.99, "u_child": [0.99] * 16, "copy_p": 0.94}

    def test_linear_step_exact_buckets(self):
        cm = sim.CostModel()
        s = sim.Simulator(cm)
        # build arm that forces K=2: current DSpine2 solo via prefix p high
        arm = sim.ARMS["ds2_cur"]
        st = sim.SessionState()
        dr = self._force_draw(0.95, 0.98, 0.0, 0.0)
        dr["u"] = [0.0] * 32
        # patch p_depth via profile-like p; current K: draft_cap solo->512, prefix threshold .3:
        # p=0.95^8=.663 >=.3 so K=8; cap dspine2_k=8. We test K=8 full accept.
        acc = s.run_step(arm, [st], [dr], True, 0, random.Random(0), [{"sam_ext_len": 0}])
        self.assertEqual(acc.rows, 9)
        self.assertEqual(acc.max_k, 8)
        self.assertEqual(acc.committed, 9)
        self.assertEqual(acc.accepted_drafts, 8)
        self.assertEqual(acc.waste_rows, 0)
        self.assertEqual(acc.rollback_ms, 0.0)
        self.assertAlmostEqual(acc.verify_fixed, cm.target_fixed_ms, places=12)
        self.assertAlmostEqual(acc.verify_rows_ms, cm.target_row_ms * 9, places=12)
        self.assertAlmostEqual(acc.waste_ms, 0.0, places=12)
        self.assertAlmostEqual(acc.total_ms, acc.draft_ms + acc.verify_ms, places=12)
        self.assertAlmostEqual(acc.tok_per_ms, 9.0 / acc.total_ms, places=12)
        # every bucket present
        self.assertGreater(acc.d_layer, 0)
        self.assertGreater(acc.d_head, 0)
        self.assertGreater(acc.d_tail, 0)
        self.assertGreater(acc.d_sync, 0)
        self.assertGreater(acc.d_rdma, 0)

    def test_forced_reject_waste_and_rollback(self):
        cm = sim.CostModel()
        s = sim.Simulator(cm)
        arm = sim.ARMS["ds2_cur"]
        # reject depth 2 (d=1) with K=8
        st = sim.SessionState()
        dr = self._force_draw(0.95, 0.98, 0.0, 0.999)
        acc = s.run_step(arm, [st], [dr], True, 0, random.Random(0), [{"sam_ext_len": 0}])
        self.assertEqual(acc.rows, 9)
        self.assertEqual(acc.committed, 2)  # 1 accepted draft + 1 bonus
        self.assertEqual(acc.accepted_drafts, 1)
        self.assertEqual(acc.waste_rows, 7)
        self.assertEqual(acc.rollback_slots, 1)
        self.assertEqual(acc.rollback_rows, 7)
        self.assertAlmostEqual(acc.rollback_ms, cm.rollback_fixed_ms + cm.rollback_row_ms * 7,
                               places=12)
        self.assertAlmostEqual(acc.waste_ms, cm.target_row_ms * 7, places=12)
        self.assertLessEqual(acc.waste_ms, acc.verify_ms)
        self.assertAlmostEqual(acc.total_ms,
                               acc.draft_ms + acc.verify_ms + acc.rollback_ms, places=12)
        # first depth reject commits only 1
        dr0 = self._force_draw(0.95, 0.98, 0.999, 0.999)
        a0 = s.run_step(arm, [sim.SessionState()], [dr0], True, 0, random.Random(0),
                        [{"sam_ext_len": 0}])
        self.assertEqual(a0.committed, 1)
        self.assertEqual(a0.waste_rows, 8)
        self.assertEqual(a0.rollback_rows, 8)
        self.assertAlmostEqual(a0.rollback_ms, cm.rollback_fixed_ms + cm.rollback_row_ms * 8,
                               places=12)

    def test_suffix_path_zero_draft_and_accounting(self):
        cm = sim.CostModel()
        s = sim.Simulator(cm)
        arm = sim.ARMS["ds2_cur"]
        st = sim.SessionState()
        st.ctrl.ema_accept = 3.0
        dr = self._force_draw(0.9, 0.98, 0.0, 0.0)
        dr["match_len"] = 8
        # current ngram suffix trigger n>=6 -> whole suffix K=8, skips DSpine2 draft
        # u all zeros -> all 8 accepted + bonus = 9 committed
        dr["u"] = [0.0] * 32
        acc = s.run_step(arm, [st], [dr], True, 0, random.Random(0), [{"sam_ext_len": 8}])
        self.assertEqual(acc.suffix_steps, 1)
        self.assertEqual(acc.rows, 9)
        self.assertEqual(acc.committed, 9)
        self.assertEqual(acc.draft_ms, 0.0)
        self.assertAlmostEqual(acc.verify_ms, cm.target_fixed_ms + cm.target_row_ms * 9,
                               places=12)
        self.assertAlmostEqual(acc.total_ms, acc.verify_ms, places=12)

    def test_multi_slot_mixed_k_and_zero_draft(self):
        cm = sim.CostModel()
        s = sim.Simulator(cm)
        arm = sim.ARMS["dfly_cur"]
        sts = [sim.SessionState(), sim.SessionState()]
        # slot0 high confidence k=2, slot1 no drafts via p low and ema/backoff?
        # current dfly uses same p for both; force slot1 suffix? simpler test draft_cost directly
        cost_zero = s.draft_cost(arm, [0, 0], True, [0, 0])
        self.assertEqual(sum(v for k, v in cost_zero.items() if isinstance(v, float)), 0.0)
        cost_mixed = s.draft_cost(arm, [2, 0], True, [0, 0])
        cost_one = s.draft_cost(arm, [2], True, [0, 0])
        # active slot count 1 either way -> identical fixed cost
        self.assertAlmostEqual(cost_mixed["layer"], cost_one["layer"], places=12)
        self.assertAlmostEqual(cost_mixed["tail"], cost_one["tail"], places=12)
        # verify rows sum and committed sum across mixed k via forced draws
        arm_adapt = sim.ARMS["dfly_fix"]
        # one slot draws low p -> k0, other high p -> k>0
        d0 = self._force_draw(0.05, 0.98, 0.0, 0.0)
        d1 = self._force_draw(0.95, 0.98, 0.0, 0.0)
        for st in sts:
            st.ctrl.hit_ema = [0.5] * 8
            st.ctrl.hit_n = [10] * 8
        acc = s.run_step(arm_adapt, sts, [d0, d1], True, 0, random.Random(0),
                         [{"sam_ext_len": 0}, {"sam_ext_len": 0}])
        self.assertEqual(acc.rows, acc.committed + acc.waste_rows)
        self.assertGreaterEqual(acc.rows, 2)
        self.assertAlmostEqual(acc.total_ms,
                               acc.draft_ms + acc.verify_ms + acc.rollback_ms, places=12)

    def test_waste_share_and_rollback_invariants_all_arms(self):
        cm = sim.CostModel()
        simo = sim.Simulator(cm)
        for aname in ("ds2_cur", "ds2_adaptive_sam", "ds2_full", "dfly_cur", "dfly_fix",
                      "dfly_full"):
            r = sim.run_scenario(sim.ARMS[aname], "prose_chat", 2, True, steps=30, seed=9,
                                 cm=cm, sim=simo)
            self.assertAlmostEqual(r.total_ms, sum(d.total_ms for d in r.details), places=9)
            for d in r.details:
                self.assertAlmostEqual(d.total_ms, d.draft_ms + d.verify_ms + d.rollback_ms,
                                       places=9)
                self.assertEqual(d.rows, d.committed + d.waste_rows)
                self.assertLessEqual(d.waste_ms, d.verify_ms + 1e-9)
                self.assertGreaterEqual(d.rollback_rows, 0)
            # deterministic same seed
            r2 = sim.run_scenario(sim.ARMS[aname], "prose_chat", 2, True, steps=30, seed=9,
                                  cm=cm, sim=simo)
            self.assertEqual(r.tok_per_ms, r2.tok_per_ms)
            self.assertEqual(r.committed, r2.committed)


class TestPolicyOutcomes(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cm = sim.CostModel()
        cls.sim = sim.Simulator(cls.cm)
        cls.cache = {}

    def _run(self, arm, prof, s, greedy=True, steps=80):
        key = (arm, prof, s, greedy, steps)
        if key not in self.cache:
            self.cache[key] = sim.run_scenario(
                sim.ARMS[arm], prof, s, greedy, steps=steps, seed=700 + s, cm=self.cm, sim=self.sim,
                max_active=8, multi_k=2, min_cum_prob=0.30,
                mixed_fraction=0.35 if s > 1 else 0.0)
        return self.cache[key]

    def test_dfly_prose_s8_regression_and_repair(self):
        for greedy in (True, False):
            base = self._run("base", "prose_chat", 8, greedy)
            cur = self._run("dfly_cur", "prose_chat", 8, greedy)
            fix = self._run("dfly_fix", "prose_chat", 8, greedy)
            rel = cur.tok_per_ms / base.tok_per_ms - 1.0
            self.assertLess(rel, -0.08, f"expected negative DFly S8 prose, got {rel}")
            self.assertGreater(rel, -0.25)
            # accepted drafts per stream < 1
            self.assertLess((cur.commits_per_step - 8.0) / 8.0, 1.0)
            self.assertGreater(fix.tok_per_ms, base.tok_per_ms)
            self.assertGreater(fix.tok_per_ms, cur.tok_per_ms * 1.15)

    def test_max_active3_disables_s8_dfly_equals_base(self):
        cm = self.cm
        s = sim.Simulator(cm)
        prof = sim.PROFILES["prose_chat"]
        nonly = sim.dataclasses.replace(prof, name="no_sam_ctl", sam_pmf=((0, 1.0),))
        sim.PROFILES[nonly.name] = nonly
        try:
            base = sim.run_scenario(sim.ARMS["base"], nonly.name, 8, True, steps=40, seed=708,
                                    cm=cm, sim=s, max_active=8, multi_k=2)
            off = sim.run_scenario(sim.ARMS["dfly_cur"], nonly.name, 8, True, steps=40, seed=708,
                                   cm=cm, sim=s, max_active=3, multi_k=2)
        finally:
            del sim.PROFILES[nonly.name]
        self.assertEqual(off.commits_per_step, 8.0)
        self.assertEqual(off.rows_per_step, 8.0)
        self.assertAlmostEqual(off.tok_per_ms, base.tok_per_ms, places=12)

    def test_adaptive_beats_current_and_sam_beats_adaptive(self):
        for prof in ("unfamiliar_code", "prose_chat", "math_reasoning", "debug_agentic",
                     "repetitive_edit"):
            for s in (1, 8):
                cur = self._run("ds2_cur", prof, s)
                ad = self._run("ds2_adaptive", prof, s)
                sam = self._run("ds2_adaptive_sam", prof, s)
                self.assertGreaterEqual(ad.tok_per_ms, cur.tok_per_ms * 0.995,
                                        f"{prof}/S{s} adaptive < current")
                self.assertGreaterEqual(sam.tok_per_ms, ad.tok_per_ms * 0.995,
                                        f"{prof}/S{s} SAM < adaptive")

    def test_tree_helps_or_never_hurts_much(self):
        for prof in ("prose_chat", "debug_agentic", "unfamiliar_code"):
            sam = self._run("ds2_adaptive_sam", prof, 8)
            full = self._run("ds2_full", prof, 8)
            self.assertGreaterEqual(full.tok_per_ms, sam.tok_per_ms * 0.97)
        # at least one scenario shows real tree rows and improvement
        r = self._run("ds2_full", "prose_chat", 1)
        self.assertGreater(sum(d.tree_steps for d in r.details), 0)

    def test_dfly_fix_dominates_current(self):
        for prof in ("unfamiliar_code", "prose_chat", "debug_agentic"):
            for s in (1, 8):
                cur = self._run("dfly_cur", prof, s)
                fix = self._run("dfly_fix", prof, s)
                self.assertGreaterEqual(fix.tok_per_ms, cur.tok_per_ms * 1.02,
                                        f"{prof}/S{s} dfly_fix not > cur")

    def test_report_cli_output(self):
        buf = io.StringIO()
        with contextlib.redirect_stdout(buf):
            res = sim.run_matrix(steps=12)
            sim.print_report(res)
        out = buf.getvalue()
        self.assertIn("DFly2 prose S=8 regression check", out)
        self.assertIn("Committed tok/s relative", out)


if __name__ == "__main__":
    unittest.main()
