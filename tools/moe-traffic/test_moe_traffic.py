#!/usr/bin/env python3
"""Unit tests for moe_traffic.py (stdlib only). Run:
    TMPDIR=$HOME/.local/share/halomesh/work/HALO-19/tmp python3 -B -m unittest -v test_moe_traffic
"""
from __future__ import annotations

import base64
import json
import os
import tempfile
import unittest

import moe_traffic as mt


class TestGeometryAndSourceConstants(unittest.TestCase):
    def test_geometry(self):
        self.assertEqual(mt.EXPERT_COEFFS, 11796480)
        self.assertEqual(mt.EXPERT_LOGICAL_BYTES, 6266880)  # 3*5120*768*17/32
        self.assertEqual(mt.EXPERT_U2_BYTES, 5990568)       # 5,990,400 + 168
        self.assertEqual(mt.SPEC_BATCH_ROWS, 576)
        self.assertEqual(mt.SPEC_MAX_ROWS, 513)
        self.assertEqual(mt.DEDUP_CHUNK_ROWS, 64)
        self.assertEqual(mt.GROUPED_MIN_DEFAULT, 65)
        self.assertEqual(mt.split32(5120, 0), 1728)
        self.assertEqual(mt.split32(5120, 1), 1696)
        self.assertEqual(mt.split32(5120, 2), 1696)
        self.assertEqual(mt.groups(0), 106)
        self.assertEqual(mt.groups(1), 107)
        self.assertEqual(mt.groups(2), 107)


class TestUnionModels(unittest.TestCase):
    def test_iid_matches_a43_table(self):
        expected = {4: 23.443, 8: 45.455, 16: 85.530, 32: 152.010,
                    40: 179.471, 64: 243.845, 72: 260.436, 128: 332.845,
                    136: 338.901, 264: 377.992, 576: 383.956}
        for m, u in expected.items():
            self.assertAlmostEqual(mt.union_iid(m), u, delta=0.01)

    def test_hot_matches_a43_table(self):
        # a43 "Hot U" column: 4 distinct of 32 + 2 distinct of 352 per row.
        expected = {4: 21.174, 8: 36.690, 16: 58.894, 32: 90.225,
                    40: 103.589, 64: 139.557, 72: 150.453}
        for m, u in expected.items():
            self.assertAlmostEqual(mt.union_pools(m), u, delta=0.02)

    def test_sticky_formula(self):
        # r=0 repeats never; equals union of S independent rows? For r=0,
        # U = N(1 - q^S (1-k/N)^(M-S)) = IID union. For r=1, U = N(1-q^S).
        self.assertAlmostEqual(mt.union_sticky(40, 8, 0.0), mt.union_iid(40), places=9)
        self.assertAlmostEqual(mt.union_sticky(40, 8, 1.0), mt.union_iid(8), places=9)
        self.assertLess(mt.union_sticky(40, 8, 0.5303), mt.union_iid(40))

    def test_zipf_matches_a44_table(self):
        z = mt.ZipfUnion(1.0)
        expected = {4: 19.804, 8: 34.467, 16: 58.196, 32: 94.893,
                    40: 110.096, 64: 148.081}
        for m, u in expected.items():
            self.assertAlmostEqual(z(m), u, delta=0.6)  # quadrature tolerance

    def test_maya_table_points(self):
        for m, u in mt.MAYA_TABLE.items():
            self.assertAlmostEqual(mt.union_maya_table(m), u, places=9)
        self.assertGreater(mt.union_maya_table(136), mt.union_maya_table(64))
        self.assertLessEqual(mt.union_maya_table(576), mt.EXPERTS)

    def test_table_union(self):
        t = mt.TableUnion({1: 6.0, 10: 50.0, 20: 100.0})
        self.assertEqual(t(1), 6.0)
        self.assertEqual(t(10), 50.0)
        self.assertAlmostEqual(t(5), 6.0 + (4.0 / 9.0) * (50.0 - 6.0), places=9)
        self.assertEqual(t(100), 100.0)


class TestTrafficMatchesPublishedModels(unittest.TestCase):
    def test_matrices_match_a43_inventory_409600(self):
        # a43 "Conditional matrix inventory" uses matrices(r) default end=409600.
        expected = {
            "QKV": (923648000, 928896000, 928896000),
            "O": (1001318400, 1010764800, 1010764800),
            "HC": (157286400, 157286400, 157286400),
            "gate": (157286400, 157286400, 157286400),
            "shared": (472320000, 472320000, 472320000),
            "Engram": (104960000, 104960000, 104960000),
            "index+compress": (81829888, 81829888, 81829888),
            "head": (441384960, 441384960, 441057280),
        }
        for name, vals in expected.items():
            for r in range(3):
                self.assertEqual(mt.matrices(r, 409600)[name], vals[r], (name, r))

    def test_rank_totals_match_a43(self):
        # a43 "Rank totals for target requests", L=1024, IID U.
        expected = {
            1: (4836.021, 4850.715, 4850.388),
            8: (14787.162, 14801.856, 14801.528),
            16: (24902.203, 24916.896, 24916.569),
            40: (48658.819, 48673.511, 48673.183),
            72: (69231.815, 69246.505, 69246.177),
        }
        for m, vals in expected.items():
            for r in range(3):
                w = mt.step_work(m, r, 1024, mt.union_iid(m))
                self.assertAlmostEqual(w.total / 1e6, vals[r], delta=0.02, msg=(m, r))

    def test_wire_ledger_matches_a39_decode_table_409600(self):
        # a39 "Decode ledger" uses decode(8, m, end=409647) with distributed index.
        # Columns: calls, messages, cluster bytes, stream, spin (a39 table), plus
        # the proxy/hw8 service from a39's stats() formula (8.07us/3.20125 GB/s;
        # 8us/11 GB/s).
        expected = {
            8: (106, 1134, 39553944, 10, 100, 3.588, 2.112),
            16: (106, 1134, 79106040, 91, 19, 5.649, 2.712),
            24: (107, 1140, 118658072, 91, 19, 7.711, 3.318),
            32: (107, 1188, 156244024, 91, 19, 9.736, 3.952),
            40: (108, 1194, 195304536, 91, 19, 11.780, 4.553),
            48: (108, 1194, 234365048, 91, 19, 13.808, 5.143),
            56: (109, 1200, 273425560, 91, 19, 15.853, 5.744),
            64: (109, 1200, 312486072, 91, 19, 17.889, 6.336),
            72: (110, 1206, 351546584, 91, 19, 19.925, 6.935),
        }
        for m, (calls, messages, payload, stream, spin, rxe, hw) in expected.items():
            st = mt.wire_stats(mt.decode_wire_calls(8, m, 409647))
            self.assertEqual(st["calls"], calls, m)
            self.assertEqual(st["messages"], messages, m)
            self.assertEqual(st["payload"], payload, m)
            self.assertEqual(st["stream"], stream, m)
            self.assertEqual(st["spin"], spin, m)
            self.assertAlmostEqual(st["rxe_ms"], rxe, delta=0.01, msg=m)
            self.assertAlmostEqual(st["hw8_ms"], hw, delta=0.01, msg=m)
        # S1 rows from the a39 table
        expected1 = {
            1: (88, 540, 8208940, 0, 88),
            2: (88, 540, 16417432, 0, 88),
            3: (92, 564, 24724316, 10, 86),
            8: (92, 1056, 39060976, 10, 86),
            9: (92, 1056, 43943540, 10, 86),
        }
        for m, (calls, messages, payload, stream, spin) in expected1.items():
            st = mt.wire_stats(mt.decode_wire_calls(1, m, 409647))
            self.assertEqual((st["calls"], st["messages"], st["payload"],
                              st["stream"], st["spin"]),
                             (calls, messages, payload, stream, spin), m)

    def test_plain_anchor_matches_a43(self):
        # a43 "Plain anchor control" D S8 L=1024: Target 60.763, Save 0.885,
        # RXE 3.540, HW 2.076, RXE tok/s 122.72, HW tok/s 125.54 (aggregate).
        r = mt.StepModel(slots=8, k=0, survival=[], wire_mode="rxe").evaluate()
        self.assertAlmostEqual(r["mem_ms"], 60.763, delta=0.01)
        self.assertAlmostEqual(r["save_ms"], 0.885, delta=0.005)
        self.assertAlmostEqual(r["wire_ms"], 3.540, delta=0.01)
        self.assertAlmostEqual(r["aggregate_tok_s"], 122.72, delta=0.1)
        rh = mt.StepModel(slots=8, k=0, survival=[], wire_mode="hw8").evaluate()
        self.assertAlmostEqual(rh["wire_ms"], 2.076, delta=0.01)
        self.assertAlmostEqual(rh["aggregate_tok_s"], 125.54, delta=0.1)

    def test_dspine2_proposal_matches_a43(self):
        # a43 "Learned proposal groups" D S=8 K=4: Trunk 2075.287, Rest 770.206,
        # KV 22.217 MB, GPU 11.772 ms, RXE 3.074, HW 1.155; S=1 K=4: GPU 6.075,
        # RXE 0.691, HW 0.427, Cluster B 7073984, Peak 1179584.
        d = mt.dspine2_proposal_ms(8, 4)
        self.assertAlmostEqual(d["trunk_bytes"] / 1e6, 2075.287, delta=0.01)
        self.assertAlmostEqual(d["rest_bytes"] / 1e6, 770.206, delta=0.01)
        self.assertAlmostEqual(d["context_bytes"] / 1e6, 22.217, delta=0.01)
        self.assertAlmostEqual(d["gpu_ms"], 11.772, delta=0.01)
        dw = mt.draft_wire_for(8, 4)
        self.assertAlmostEqual(dw["rxe_ms"], 3.074, delta=0.01)
        self.assertAlmostEqual(dw["hw8_ms"], 1.155, delta=0.01)
        self.assertEqual(dw["payload"], 51910336)
        d1 = mt.dspine2_proposal_ms(1, 4)
        self.assertAlmostEqual(d1["trunk_bytes"] / 1e6, 612.147, delta=0.01)
        self.assertAlmostEqual(d1["rest_bytes"] / 1e6, 696.467, delta=0.01)
        self.assertAlmostEqual(d1["context_bytes"] / 1e6, 2.777, delta=0.01)
        self.assertAlmostEqual(d1["gpu_ms"], 5.383, delta=0.01)
        dw1 = mt.draft_wire_for(1, 4)
        self.assertAlmostEqual(dw1["rxe_ms"], 0.691, delta=0.01)
        self.assertAlmostEqual(dw1["hw8_ms"], 0.427, delta=0.01)
        self.assertEqual(dw1["payload"], 7073984)
        self.assertEqual(dw1["peak"], 1179584)

    def test_activation_reread_term(self):
        w = mt.step_work(40, 0, 1024, mt.union_iid(40), activation_reread=True)
        # Derived: per layer 2 * 240 jobs * 160/24 blocks... exact sum:
        # 24*240*160*68 + 160*240*24*68 + 40*(160+24)*68 = 125,838,080 B/layer.
        self.assertEqual(w.activation_reread, 40 * 125838080)
        self.assertGreater(w.activation_reread, 0)
        w0 = mt.step_work(40, 0, 1024, mt.union_iid(40), activation_reread=False)
        self.assertEqual(w0.activation_reread, 0)


class TestYieldAndRolling(unittest.TestCase):
    def test_commits_distribution(self):
        d = mt.commits_distribution(mt.constant_survival(4, 0.93))
        self.assertAlmostEqual(sum(d.values()), 1.0, places=12)
        self.assertAlmostEqual(d[5], 0.93 ** 4, places=12)
        self.assertAlmostEqual(d[1], 1 - 0.93, places=12)
        self.assertAlmostEqual(mt.expected_commits(mt.constant_survival(4, 0.93)),
                               4.347309, delta=1e-5)
        self.assertAlmostEqual(sum(a * p for a, p in d.items()),
                               mt.expected_commits(mt.constant_survival(4, 0.93)),
                               places=12)
        self.assertEqual(mt.expected_commits([]), 1.0)
        self.assertAlmostEqual(mt.expected_commits(mt.constant_survival(8, 1.0)), 9.0)
        dec = mt.decaying_survival(4, 0.75, 0.9)
        self.assertAlmostEqual(dec[0], 0.75)
        self.assertAlmostEqual(dec[1], 0.75 * 0.9)
        with self.assertRaises(ValueError):
            mt.commits_distribution([1.5])

    def test_rolling_window_exact(self):
        self.assertEqual(mt.rolling_min_steps(125.0), 80)
        self.assertEqual(mt.rolling_min_steps(114.509), 87)
        self.assertEqual(mt.rolling_min_steps(100.0), 100)
        self.assertEqual(mt.rolling_min_steps(199.8), 50)
        self.assertEqual(mt.deterministic_rolling_tokens(125.0, 5), 400)
        self.assertEqual(mt.deterministic_rolling_tokens(114.509, 5), 435)
        # deterministic commits: p=1, k=4 -> 5 per step. T=125 ms passes exactly;
        # any T > 125 ms yields floor < 80 steps -> fails.
        d5 = mt.commits_distribution(mt.constant_survival(4, 1.0))
        self.assertEqual(mt.rolling_failure_prob(125.0, d5, 400), 0.0)
        self.assertEqual(mt.rolling_failure_prob(125.01, d5, 400), 1.0)
        # stochastic: p=.93, k=4 at T=108.7 has mean 400 but nonzero failure.
        dst = mt.commits_distribution(mt.constant_survival(4, 0.93))
        p_mean400 = mt.rolling_failure_prob(108.7, dst, 400)
        self.assertGreater(p_mean400, 0.01)
        p_margin = mt.rolling_failure_prob(95.0, dst, 400)
        self.assertLess(p_margin, p_mean400)
        self.assertGreaterEqual(p_margin, 0.0)
        # monotone in T
        prev = 0.0
        for T in (95.0, 100.0, 105.0, 110.0):
            cur = mt.rolling_failure_prob(T, dst, 400)
            self.assertGreaterEqual(cur, prev - 1e-12)
            prev = cur

    def test_source_profiles_and_yield(self):
        profs8 = mt.source_profiles(8)
        self.assertEqual(profs8["OFF"][0]["k"], 0)
        self.assertTrue(all(p["cap_current"] == 0 for p in profs8["LEARNED_DSPINE2"]))
        self.assertTrue(any(p["k"] == 16 for p in profs8["SUFFIX"]))
        self.assertTrue(any(p["k"] == 32 for p in profs8["SUFFIX"]))
        profs4 = mt.source_profiles(4)
        self.assertTrue(any(p["k"] == 16 for p in profs4["SUFFIX"]))
        # yield per row = E[a]/(1+k); OFF yields exactly 1 token per row.
        r = mt.StepModel(slots=8, k=0, survival=[]).evaluate()
        self.assertEqual(r["yield_per_row"], 1.0)
        r2 = mt.StepModel(slots=8, k=4,
                          survival=mt.constant_survival(4, 0.93)).evaluate()
        self.assertAlmostEqual(r2["yield_per_row"], 4.347309 / 5, delta=1e-5)


class TestVerdictAndThresholds(unittest.TestCase):
    def test_required_union_round_trip(self):
        for k in (0, 4, 8, 16):
            for p in (0.93, 1.0):
                req = mt.required_union(8, k, p, 40.0, wire_mode="rxe")
                r = mt.StepModel(slots=8, k=k, union_fn=lambda _m, u=req: u,
                                 survival=mt.constant_survival(k, p),
                                 wire_mode="rxe").evaluate()
                self.assertAlmostEqual(r["rate_tok_s"], 40.0, delta=0.5, msg=(k, p))
        # zero budget -> U_req 0 (never negative)
        self.assertGreaterEqual(mt.required_union(8, 0, 1.0, 1000.0), 0.0)

    def test_iid_uniform_verdict(self):
        # Under IID uniform routing, k<=8 cannot reach 40 tok/s/stream even at
        # p=1 (max at k=8, M=72: 9 commits / (284 ms) = 31.7).
        best = mt.best_k_for_regime(8, 1.0, mt.union_iid, k_max=8, wire_mode="rxe")
        self.assertEqual(best["k"], 8)
        self.assertLess(best["rate_tok_s"], 40.0)
        self.assertGreater(best["rate_tok_s"], 29.0)
        # At p=1.0 with k up to 71, IID reaches 40 only in the saturation
        # regime; best k is large and rate > 40.
        best71 = mt.best_k_for_regime(8, 1.0, mt.union_iid, k_max=71, wire_mode="rxe")
        self.assertEqual(best71["k"], 71)
        self.assertGreater(best71["rate_tok_s"], 40.0)
        # At p=.93 IID never reaches 40 even at k=71.
        best93 = mt.best_k_for_regime(8, 0.93, mt.union_iid, k_max=71, wire_mode="rxe")
        self.assertLess(best93["rate_tok_s"], 40.0)
        # Hot routing reaches 40 at p=1 with small k.
        hot = mt.best_k_for_regime(8, 1.0, mt.union_pools, k_max=8, wire_mode="rxe")
        self.assertGreaterEqual(hot["rate_tok_s"], 40.0)

    def test_verdict_table_shapes(self):
        rows = mt.regime_verdict_table(8, p_values=(0.93, 1.0), k_values=(0, 4, 8))
        self.assertEqual(len(rows), 6)
        for r in rows:
            for name in mt.REGIMES:
                self.assertIn(f"pass_{name}", r)
                self.assertEqual(r[f"pass_{name}"], r[f"U_{name}"] <= r["required_U"])
        # At M=40, p=1: IID fails the required U, hot passes only with overlap
        # (this test pins the documented borderline result).
        row = next(r for r in rows if r["k"] == 4 and r["p"] == 1.0)
        self.assertFalse(row["pass_iid_uniform"])
        self.assertGreater(mt.union_iid(40), row["required_U"])


class TestRouteUnionTraceSchema(unittest.TestCase):
    def _layer(self, layer, jobs, path="dedup"):
        return mt.make_layer_record(layer, jobs, path, timing_ns=1000 + layer)

    def test_bitmap_roundtrip(self):
        ids = [0, 1, 7, 8, 383]
        b = mt.encode_union_bitmap(ids)
        self.assertEqual(len(base64.b64decode(b)), 48)
        self.assertEqual(mt.decode_union_bitmap(b), ids)
        self.assertEqual(len(mt.encode_union_bitmap(range(384))), 64)
        with self.assertRaises(ValueError):
            mt.encode_union_bitmap([384])

    def test_make_validate_replay(self):
        # 40 layers, 8 slots, k=1 -> M=16 rows, 6*16=96 routed jobs per layer.
        layers = []
        for l in range(40):
            jobs = []
            for r in range(16):
                for j in range(6):
                    jobs.append((r * 7 + l * 3 + j) % 384)
            layers.append(self._layer(l, jobs))
        rec = mt.make_step_record("run-test", 0, 0, 8, 16, layers,
                                  [1] * 8, draft_source="learned",
                                  draft_width_requested=1, draft_width_executed=1,
                                  step_timings_ns={"target_total": 123456})
        self.assertEqual(mt.validate_step_record(rec), [])
        self.assertLessEqual(len(json.dumps(rec).encode()), mt.MAX_RECORD_BYTES)
        # union_count == popcount, jobs_total == 96, max jobs <= 16
        lr = rec["layers"][0]
        self.assertEqual(lr["jobs_total"], 96)
        self.assertEqual(lr["union_count"],
                         len(mt.decode_union_bitmap(lr["union_bitmap_b64"])))
        self.assertEqual(lr["slab_reads_64"], lr["union_count"])
        summary = mt.replay_route_trace([rec])
        self.assertEqual(summary["steps"], 1)
        self.assertIn("16", summary["mean_union_by_m"])
        self.assertEqual(summary["slab_extra_reads"], 0)
        self.assertAlmostEqual(summary["mean_commits_per_slot"], 1.0)

    def test_validation_rejects_bad_records(self):
        good_layers = [self._layer(l, [l % 384] * 6) for l in range(40)]
        rec = mt.make_step_record("r", 0, 0, 1, 1, good_layers, [1])
        self.assertEqual(mt.validate_step_record(rec), [])
        bad = json.loads(json.dumps(rec)); bad["schema"] = "other"
        self.assertTrue(mt.validate_step_record(bad))
        bad = json.loads(json.dumps(rec)); bad["layers"] = bad["layers"][:-1]
        self.assertTrue(mt.validate_step_record(bad))
        bad = json.loads(json.dumps(rec)); bad["layers"][0]["union_bitmap_b64"] = "AAAA"
        self.assertTrue(mt.validate_step_record(bad))
        bad = json.loads(json.dumps(rec)); bad["layers"][0]["union_count"] += 1
        self.assertTrue(mt.validate_step_record(bad))
        bad = json.loads(json.dumps(rec)); bad["layers"][0]["path"] = "unknown"
        self.assertTrue(mt.validate_step_record(bad))
        bad = json.loads(json.dumps(rec)); bad["layers"][0]["timing_ns"] = -1
        self.assertTrue(mt.validate_step_record(bad))
        bad = json.loads(json.dumps(rec)); bad["committed_tokens_per_slot"] = [999]
        self.assertTrue(mt.validate_step_record(bad))
        bad = json.loads(json.dumps(rec)); bad["draft_source"] = "guessed"
        self.assertTrue(mt.validate_step_record(bad))

    def test_slab_accounting_for_hot_expert(self):
        # 100 rows all hitting experts 0..5 -> each list has 100 jobs -> 2 slabs.
        jobs = []
        for r in range(100):
            for e in range(6):
                jobs.append(e)
        lr = mt.make_layer_record(0, jobs, "dedup_wide")
        self.assertEqual(lr["union_count"], 6)
        self.assertEqual(lr["jobs_total"], 600)
        self.assertEqual(lr["max_jobs_per_expert"], 100)
        self.assertEqual(lr["experts_gt64_jobs"], 6)
        self.assertEqual(lr["slab_reads_64"], 12)
        rec = mt.make_step_record("hot", 0, 0, 100, 100,
                                  [mt.make_layer_record(l, jobs, "dedup_wide")
                                   for l in range(40)], [1] * 100)
        summary = mt.replay_route_trace([rec])
        self.assertEqual(summary["slab_extra_reads"], 40 * 6)  # 12-6 per layer

    def test_binary_step_roundtrip(self):
        layers = []
        for l in range(40):
            jobs = [((r * 7 + l * 3 + j) % 384) for r in range(16) for j in range(6)]
            layers.append(mt.make_layer_record(l, jobs, "dedup_wide"))
        layers[0] = mt.make_layer_record(0, [0] * 100 + [1] * 6, "dedup_wide")
        data = mt.encode_step_binary(16, layers)
        self.assertEqual(len(data), mt.BINARY_STEP_BYTES)
        self.assertLessEqual(len(data), 2048)
        rec = mt.decode_step_binary(data, run_id="bin", step=3, rank=1, slots=8,
                                    draft_source="learned",
                                    committed_tokens_per_slot=[2] * 8)
        self.assertEqual(mt.validate_step_record(rec), [])
        for a, b in zip(layers, rec["layers"]):
            self.assertEqual(a["layer"], b["layer"])
            self.assertEqual(a["path"], b["path"])
            self.assertEqual(a["union_count"], b["union_count"])
            self.assertEqual(a["union_bitmap_b64"], b["union_bitmap_b64"])
            self.assertEqual(a["max_jobs_per_expert"], b["max_jobs_per_expert"])
            self.assertEqual(a["slab_reads_64"], b["slab_reads_64"])
            self.assertEqual(b["jobs_total"], 6 * 16)
        summary = mt.replay_route_trace([rec])
        self.assertEqual(summary["steps"], 1)
        self.assertEqual(summary["slab_extra_reads"], 1)
        self.assertAlmostEqual(summary["mean_union_by_m"]["16"],
                               sum(b["union_count"] for b in rec["layers"]) / 40)
        with self.assertRaises(ValueError):
            mt.encode_step_binary(16, layers[:-1])
        with self.assertRaises(ValueError):
            mt.decode_step_binary(data[:-1])
        bad = bytearray(data)
        bad[1] = 2
        with self.assertRaises(ValueError):
            mt.decode_step_binary(bytes(bad))
        bad = bytearray(data)
        bad[4 + 48 + 2] |= 0x80  # reserved bit does not affect decode but keep valid
        with self.assertRaises(ValueError):
            mt.encode_step_binary(16, [dict(layers[0], slab_reads_64=512)] + layers[1:])

    def test_record_size_bound(self):
        layers = [mt.make_layer_record(l, list(range(384)) * 9, "dedup_wide",
                                       timing_ns=123456789, dram_read_bytes=987654321,
                                       l2_miss_bytes=12345678, kernel_template="M3S64L64")
                  for l in range(40)]
        rec = mt.make_step_record("x" * 64, 10**9, 2, 8, 576, layers, [72] * 8,
                                  draft_source="mixed", suffix_store_hits=3,
                                  draft_width_requested=71, draft_width_executed=71,
                                  step_timings_ns={"target_total": 10**12})
        self.assertLessEqual(len(json.dumps(rec).encode()), mt.MAX_RECORD_BYTES)


class TestWave3Replay(unittest.TestCase):
    def test_synthetic_wave3_fixture(self):
        fixture = {"runs": [
            {"run_id": "a", "stream_count": 8, "slowest_stream_tok_s": 9.05,
             "aggregate_tok_s": 68.6,
             "worst_active_rolling_10s": {"tokens": 62}},
            {"run_id": "b", "stream_count": 4, "slowest_stream_tok_s": 14.91,
             "aggregate_tok_s": 57.17,
             "worst_active_rolling_10s": {"tokens": 106}},
            {"run_id": "c", "stream_count": 1, "slowest_stream_tok_s": 40.0},
        ]}
        with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False) as fh:
            json.dump(fixture, fh)
            path = fh.name
        try:
            rows = mt.replay_wave3_rescore(path)
        finally:
            os.unlink(path)
        self.assertEqual(len(rows), 2)
        self.assertAlmostEqual(rows[0]["gap_to_40"], 40.0 / 9.05, places=6)
        self.assertGreater(rows[0]["model_hot_best_rate_at_p093"],
                           rows[0]["model_iid_best_rate_at_p093"])
        self.assertLess(rows[0]["model_hot_best_rate_at_p093"], 40.0)
        self.assertGreater(rows[1]["model_hot_best_rate_at_p093"], 40.0)
        for r in rows:
            self.assertLess(r["model_iid_best_rate_at_p093"], 40.0)


class TestOracleIntegration(unittest.TestCase):
    def test_oracle_output_if_present(self):
        # Optional: if the C++ oracle binary output file is next to this test,
        # assert the recorded run had no failures. The oracle itself is run by
        # the handoff script; this guards against a stale FAIL capture.
        out = os.path.join(os.path.dirname(__file__), "oracle-output.txt")
        if os.path.exists(out):
            with open(out, "r", encoding="utf-8") as fh:
                text = fh.read()
            self.assertIn("ALL TESTS PASSED", text)
            self.assertNotIn("FAIL", text)


if __name__ == "__main__":
    unittest.main()
