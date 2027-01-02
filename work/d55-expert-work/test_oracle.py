"""CPU-only tests for the D55 expert-work oracle (single core, no GPU)."""
from __future__ import annotations

import json
import unittest
from fractions import Fraction

import oracle as o


RAW_MATRIX = 2_088_960
RAW_BUNDLE = 6_266_880
FP8_MATRIX = 3_936_000
FP8_BUNDLE = 11_808_000
BF16_MATRIX = 7_864_320
BF16_BUNDLE = 23_592_960
U2_MATRIX = 1_996_800
U2_BUNDLE = 5_990_400
M1_LAYER = 49_409_280  # 6 routed raw bundles + 1 shared FP8 bundle


def same6(rows: int) -> o.Routing:
    return o.repeated_routing(rows, (1, 2, 3, 4, 5, 6), o.K_EXPERTS, o.K_TOPK)


def same3(rows: int) -> o.Routing:
    return o.repeated_routing(rows, (7, 8, 9), o.K_MTP_EXPERTS, o.K_MTP_TOPK)


def spread_routing(rows: int, experts: int = o.K_EXPERTS, topk: int = o.K_TOPK) -> o.Routing:
    out = []
    for r in range(rows):
        base = (r * 17) % experts
        ids = [(base + j * 23) % experts for j in range(topk)]
        if len(set(ids)) != topk:
            raise AssertionError("fixture collision")
        out.append(ids)
    return o.make_routing(out, experts, topk)


class LayoutTests(unittest.TestCase):
    def test_default_layout_byte_exactness(self):
        layout = o.target_layout("mxfp4_raw")
        rw = layout.matrices(shared=False)
        sw = layout.matrices(shared=True)
        self.assertEqual(len(rw), 3)
        for m in rw:
            self.assertEqual((m.data, m.scale_core), (1_966_080, 122_880))
            self.assertEqual(m.logical_read, RAW_MATRIX)
        self.assertEqual(sum(m.logical_read for m in rw), RAW_BUNDLE)
        for m in sw:
            self.assertEqual((m.data, m.scale_core), (3_932_160, 3_840))
            self.assertEqual(m.logical_read, FP8_MATRIX)
        self.assertEqual(sum(m.logical_read for m in sw), FP8_BUNDLE)

        native = o.draft_layout("mxfp4_raw", native_shared=True)
        bw = native.matrices(shared=True)
        self.assertEqual(bw[0].data, 7_864_320)
        self.assertEqual(bw[0].logical_read, BF16_MATRIX)
        self.assertEqual(sum(m.logical_read for m in bw), BF16_BUNDLE)

    def test_scale_and_alignment_negative_controls(self):
        raw = o.matrix_bytes((768, 5120), "mxfp4_raw")
        fp8 = o.matrix_bytes((768, 5120), "fp8")
        self.assertNotEqual(raw.data, raw.logical_read)  # 0.5 B/weight omits scales
        self.assertEqual(raw.logical_read - raw.data, 122_880)
        self.assertNotEqual(fp8.data, fp8.logical_read)  # FP8 omits block scales
        self.assertEqual(fp8.logical_read - fp8.data, 3_840)
        self.assertNotEqual(o.matrix_bytes((768, 5120), "bf16").logical_read, FP8_MATRIX)

    def test_u2_no_exception_exactness(self):
        layout = o.target_layout("mxfp4_u2", o.U2Directory())
        mats = layout.matrices(shared=False)
        for m in mats:
            self.assertEqual(m.data, 1_966_080)
            self.assertEqual(m.scale_core, 30_720)  # 7680 code words * 4 B
            self.assertEqual(m.scale_aux, 0)
            self.assertEqual(m.lut, 4)
            self.assertEqual(m.header, 56)
            self.assertEqual(m.logical_read, U2_MATRIX)
            self.assertEqual(m.stored_total, 1_996_856)
        self.assertEqual(sum(m.logical_read for m in mats), U2_BUNDLE)
        # Shared expert is still raw FP8, not U2.
        self.assertEqual(sum(m.logical_read for m in layout.matrices(shared=True)),
                         FP8_BUNDLE)

    def test_u2_directory_aux_is_exact_and_can_exceed_raw(self):
        scales = 122_880
        pages = 120
        records = 32 + pages * 32
        self.assertEqual(o.ceil_div(scales, 16) * 4, 30_720)
        self.assertEqual(o.ceil_div(scales, 1024), pages)
        self.assertEqual(o.ceil_div(scales, 32) + 32, records)

        no_exc = o.matrix_bytes((768, 5120), "mxfp4_u2", o.U2Directory())
        sparse = o.matrix_bytes((768, 5120), "mxfp4_u2",
                                o.U2Directory(pages=pages, records=64, values=33,
                                              empty_page_max_span=32))
        self.assertEqual(sparse.scale_aux, 120 * 4 + 64 * 8 + 32)
        self.assertEqual(sparse.logical_read, 1_966_080 + 30_720 + 1_024)

        all_nonempty = o.matrix_bytes((768, 5120), "mxfp4_u2",
                                      o.U2Directory(pages=pages, records=records,
                                                    values=121, empty_page_max_span=0))
        self.assertEqual(all_nonempty.scale_aux, 120 * 4 + (records - 32) * 8 + 120)

        dense = o.matrix_bytes((768, 5120), "mxfp4_u2",
                               o.U2Directory(pages=pages, records=records,
                                             values=scales + 1, empty_page_max_span=0))
        self.assertEqual(dense.scale_aux, 120 * 4 + (records - 32) * 8 + scales)
        self.assertGreater(dense.logical_read, RAW_MATRIX)
        self.assertEqual(RAW_MATRIX, 2_088_960)
        self.assertGreater(no_exc.logical_read, 0)
        # Partial empty last page: only its one record is referenced.
        partial = o.matrix_bytes((1, 32_800), "mxfp4_u2",
                                 o.U2Directory(pages=2, records=64, values=33,
                                               empty_page_max_span=1))
        self.assertEqual(partial.scale_aux, 2 * 4 + (64 - 32 + 1) * 8 + 32)
        with self.assertRaises(ValueError):
            o.matrix_bytes((768, 5120), "mxfp4_u2",
                           o.U2Directory(pages=0, records=1, values=1))

    def test_u2_dense_changes_m1_layer_and_step(self):
        raw = o.target_layout("mxfp4_raw")
        u2 = o.target_layout("mxfp4_u2", o.U2Directory())
        route = same6(1)
        raw_work = o.model_dispatch(raw, route, "m1_persistent")
        u2_work = o.model_dispatch(u2, route, "m1_persistent")
        self.assertEqual(raw_work.logical_bytes, M1_LAYER)
        self.assertEqual(u2_work.logical_bytes, 47_750_400)
        self.assertEqual(u2_work.logical_bytes * 40, 1_910_016_000)
        dense_layout = o.target_layout(
            "mxfp4_u2", o.U2Directory(pages=120, records=32 + 120 * 32,
                                      values=122_881, empty_page_max_span=0))
        self.assertGreater(o.model_dispatch(dense_layout, route, "m1_persistent").logical_bytes,
                           M1_LAYER)


class DispatchTests(unittest.TestCase):
    def test_grouped_513_rows_tiles_padding_and_bytes(self):
        layout = o.target_layout()
        work = o.model_dispatch(layout, same6(513), "grouped")
        self.assertEqual(work.variant, "Rows16")
        self.assertEqual(work.distinct_experts, 6)
        self.assertEqual(work.routed_reads, 198)  # 6 * ceil(513/16)
        self.assertEqual(work.shared_reads, 9)    # ceil(513/64)
        self.assertEqual(work.multiplicity_histogram(), {33: 6})
        self.assertEqual(work.routed_real_rows, 3_078)
        self.assertEqual(work.routed_capacity, 3_168)
        self.assertEqual(work.shared_real_rows, 513)
        self.assertEqual(work.shared_capacity, 576)
        self.assertEqual(work.padded_row_slots, 153)
        self.assertEqual(work.routed_bytes_by_proj, (413_614_080,) * 3)
        self.assertEqual(work.shared_bytes_by_proj, (35_424_000,) * 3)
        self.assertEqual(work.logical_bytes, 1_347_114_240)
        summary = o.public_summary(work)
        self.assertEqual(summary["logical_bytes_by_projection"],
                         {"w1": 449_038_080, "w3": 449_038_080, "w2": 449_038_080})

    def test_expert_rows_boundaries_from_source(self):
        self.assertEqual(o.expert_rows(1024, 384), 16)  # 6m == 16E -> 16
        self.assertEqual(o.expert_rows(1025, 384), 32)  # 16E < 6m < 32E
        self.assertEqual(o.expert_rows(2048, 384), 64)  # 6m == 32E -> 64
        self.assertEqual(o.expert_rows(1, 384), 16)
        self.assertEqual(o.expert_rows(4096, 384), 64)

    def test_grouped_tile_multiplicity_not_decode_count_or_shared_once(self):
        layout = o.target_layout()
        # 4096 rows over all 384 experts: one 64-row tile/expert, shared repeated 64x.
        rows = []
        for r in range(4096):
            ids = [(r % 64) + 64 * j for j in range(6)]
            rows.append(ids)
        routing = o.make_routing(rows, 384, 6)
        work = o.model_dispatch(layout, routing, "grouped")
        self.assertEqual(work.distinct_experts, 384)
        self.assertEqual(work.routed_reads, 384)
        self.assertEqual(work.shared_reads, 64)
        self.assertEqual(work.logical_bytes, 3_162_193_920)
        self.assertGreater(work.shared_reads, 1)

    def test_grouped_m1_bytes_equal_m1_but_padding_differs(self):
        layout = o.target_layout()
        grouped = o.model_dispatch(layout, same6(1), "grouped")
        m1 = o.model_dispatch(layout, same6(1), "m1_persistent")
        self.assertEqual(grouped.logical_bytes, M1_LAYER)
        self.assertEqual(m1.logical_bytes, M1_LAYER)
        self.assertEqual(grouped.padded_row_slots, 153)
        self.assertEqual(m1.padded_row_slots, 0)
        self.assertNotEqual(grouped.mode, m1.mode)

    def test_dedup_variant_selection_exact(self):
        cases_topk6 = {
            1: (4, 16, 16, False), 4: (4, 16, 16, False),
            5: (1, 16, 8, True), 8: (1, 16, 8, True),
            9: (3, 16, 16, True), 16: (3, 16, 16, True),
            17: (3, 64, 32, True), 32: (3, 64, 32, True),
            33: (3, 64, 64, True), 64: (3, 64, 64, True),
        }
        for m, (M, size, limit, split) in cases_topk6.items():
            v = o.dedup_variant(m, 6, False)
            self.assertEqual((v.M, v.Size, v.Limit, v.Split), (M, size, limit, split), m)
        cases_topk3 = {
            1: (4, 16, 16, False), 5: (8, 16, 16, False),
            9: (3, 16, 16, True), 17: (3, 64, 32, True),
            33: (3, 64, 64, True),
        }
        for m, expected in cases_topk3.items():
            v = o.dedup_variant(m, 3, False)
            self.assertEqual((v.M, v.Size, v.Limit, v.Split), expected, m)
        cases_native = {
            1: (4, 16, 16), 5: (8, 16, 16), 9: (16, 16, 16),
            17: (16, 64, 32), 64: (16, 64, 32),
        }
        for m, expected in cases_native.items():
            v = o.dedup_variant(m, 3, True)
            self.assertFalse(v.Split)
            self.assertEqual((v.M, v.Size, v.Limit), expected, m)

    def test_bench_split_k_diverges_but_runtime_rejects_it(self):
        self.assertEqual(o.dedup_variant(5, 6, False, allow_split=True).M, 8)
        self.assertEqual(o.bench_split_shared_projection_reads(5, 6), (1, 1, 1))
        self.assertEqual(o.bench_split_shared_projection_reads(64, 6), (22, 22, 1))
        with self.assertRaises(ValueError):
            o.model_dispatch(o.target_layout(), same6(64), "dedup", allow_split=True)

    def test_dedup_target_distinct_shared_once(self):
        layout = o.target_layout()
        work = o.model_dispatch(layout, same6(64), "dedup")
        self.assertEqual(work.variant, "M3.S64.L64.split1")
        self.assertEqual(work.distinct_experts, 6)
        self.assertEqual(work.routed_reads, 6)
        self.assertEqual(work.shared_reads, 1)
        self.assertEqual(work.multiplicity_histogram(), {1: 6})
        self.assertEqual(work.routed_real_rows, 6 * 64)
        self.assertEqual(work.padded_row_slots, 0)
        self.assertEqual(work.logical_bytes, M1_LAYER)

    def test_dedup_native_bf16_shared_repeats(self):
        native = o.draft_layout(native_shared=True)
        nonnative = o.draft_layout(native_shared=False)
        work_native = o.model_dispatch(native, same3(63), "dedup")
        work_fp8 = o.model_dispatch(nonnative, same3(63), "dedup")
        self.assertEqual(work_native.variant, "M16.S64.L32.split0")
        self.assertEqual(work_native.shared_reads, 4)  # ceil(63/16)
        self.assertEqual(work_native.routed_reads, 3)
        self.assertEqual(work_native.shared_capacity, 64)
        self.assertEqual(work_native.shared_real_rows, 63)
        self.assertEqual(work_native.padded_row_slots, 1)
        self.assertEqual(work_native.logical_bytes, 113_172_480)
        self.assertEqual(work_fp8.shared_reads, 1)
        self.assertEqual(work_fp8.logical_bytes, 30_608_640)
        self.assertEqual(work_fp8.padded_row_slots, 0)
        self.assertEqual(o.model_dispatch(native, same3(64), "dedup").logical_bytes,
                         113_172_480)
        self.assertEqual(o.dedup_variant(9, 3, True).M, 16)

    def test_dispatch_selector_uses_slice_original_not_rows(self):
        self.assertEqual(o.plan_ffn_calls(1, 1), [o.FfnCall("m1_persistent", 1)])
        self.assertEqual(o.plan_ffn_calls(1, 4096), [o.FfnCall("grouped", 1)])
        self.assertEqual(o.plan_ffn_calls(1, 64, 63), [o.FfnCall("dedup", 1)])
        self.assertEqual(o.plan_ffn_calls(64, 64), [o.FfnCall("dedup", 64)])
        self.assertEqual(o.plan_ffn_calls(80, 80), [o.FfnCall("grouped", 80)])
        self.assertEqual(o.plan_ffn_calls(8192, 8192),
                         [o.FfnCall("grouped", 4096), o.FfnCall("grouped", 4096)])
        self.assertEqual(o.plan_ffn_calls(17, 17, grouped_min=17),
                         [o.FfnCall("grouped", 17)])
        self.assertEqual(o.plan_ffn_calls(16, 16, grouped_min=17),
                         [o.FfnCall("dedup", 16)])
        edge = o.ffn_layer_work(o.target_layout(), same6(1), 64, 63)
        self.assertEqual((edge[0].mode, edge[0].variant), ("dedup", "M4.S16.L16.split0"))
        self.assertEqual(edge[0].logical_bytes, M1_LAYER)

    def test_m1_persistent_strict_and_duplicate_negative_control(self):
        layout = o.target_layout()
        m1 = o.model_dispatch(layout, same6(1), "m1_persistent")
        strict = o.model_dispatch(layout, same6(2), "persistent_strict")
        self.assertEqual(m1.logical_bytes, M1_LAYER)
        self.assertEqual(strict.routed_reads, 12)
        self.assertEqual(strict.shared_reads, 2)
        self.assertEqual(strict.distinct_experts, 6)
        self.assertEqual(strict.multiplicity_histogram(), {2: 6})
        self.assertEqual(strict.logical_bytes, 2 * M1_LAYER)
        with self.assertRaises(ValueError):
            o.make_routing([(1, 1, 2, 3, 4, 5)])


class AttributionTests(unittest.TestCase):
    def test_pure_decode_step_and_exact_fraction(self):
        layers = [same6(1) for _ in range(40)]
        per_layer = [o.total_logical_bytes(o.ffn_layer_work(o.target_layout(), r,
                                                           slice_original=1))
                     for r in layers]
        self.assertEqual(per_layer, [M1_LAYER] * 40)
        total = sum(per_layer)
        self.assertEqual(total, 1_976_371_200)
        self.assertEqual(o.per_commit_bytes(total, 1), Fraction(1_976_371_200, 1))
        self.assertEqual(o.per_commit_bytes(10, 4), Fraction(5, 2))
        with self.assertRaises(ValueError):
            o.per_commit_bytes(total, 0)

    def test_verify_513_active_vs_accepted_counterfactual(self):
        layout = o.target_layout()
        routing = same6(513)
        layers = [routing] * 40
        one_commit = o.verify_prefix_attribution(layout, layers, emitted_tokens=1)
        self.assertEqual(one_commit.active_rows, 513)
        self.assertEqual(one_commit.valid_rows, 1)
        self.assertEqual(one_commit.active_bytes, 40 * 1_347_114_240)
        self.assertEqual(one_commit.accepted_counterfactual_bytes, 40 * M1_LAYER)
        self.assertGreater(one_commit.active_bytes, one_commit.accepted_counterfactual_bytes)
        self.assertEqual(one_commit.active_per_commit,
                         Fraction(40 * 1_347_114_240, 1))
        all_accept = o.verify_prefix_attribution(layout, layers, emitted_tokens=513)
        self.assertEqual(all_accept.valid_rows, 513)
        self.assertEqual(all_accept.active_bytes, all_accept.accepted_counterfactual_bytes)
        self.assertEqual(all_accept.active_per_commit,
                         Fraction(40 * 1_347_114_240, 513))

    def test_target_bounds_across_verify_rows(self):
        layout = o.target_layout()
        for rows in (2, 3, 4, 5, 8, 9, 16, 17, 32, 64, 65, 100, 257, 513):
            for routing in (same6(rows), spread_routing(rows)):
                active = o.total_logical_bytes(
                    o.ffn_layer_work(layout, routing, slice_original=rows))
                # Upper bound: no dedup/groups can read more than one M1 row-slot bundle per row.
                self.assertLessEqual(active, rows * M1_LAYER, rows)
                for emitted in (1, max(1, rows // 2), rows):
                    attr = o.verify_prefix_attribution(layout, [routing], emitted)
                    self.assertGreaterEqual(attr.active_bytes,
                                            attr.accepted_counterfactual_bytes,
                                            (rows, emitted))
                    self.assertLessEqual(attr.active_bytes, rows * M1_LAYER)

    def test_mixed_stream_pure_sum_counterexample(self):
        layout = o.target_layout()
        pure = o.total_logical_bytes(o.ffn_layer_work(layout, same6(40),
                                                      slice_original=40))
        self.assertEqual(pure, M1_LAYER)
        combined_work = o.ffn_layer_work(layout, same6(80), slice_original=80)
        self.assertEqual(len(combined_work), 1)
        self.assertEqual(combined_work[0].mode, "grouped")
        combined = combined_work[0].logical_bytes
        self.assertEqual(combined, 211_622_400)
        self.assertEqual(2 * pure, 98_818_560)
        self.assertGreater(combined, 2 * pure)  # mode crossing defeats additive split
        self.assertNotEqual(combined, pure + pure)

    def test_small_verify_equality_and_ratio(self):
        layout = o.target_layout()
        attr = o.verify_prefix_attribution(layout, [same6(9)], emitted_tokens=4)
        self.assertEqual(attr.active_bytes, M1_LAYER)
        self.assertEqual(attr.accepted_counterfactual_bytes, M1_LAYER)
        self.assertEqual(attr.active_per_commit, Fraction(M1_LAYER, 4))
        self.assertEqual(attr.committed_tokens, 4)


class YocoGraphLedgerTests(unittest.TestCase):
    def test_yoco_skips_early_and_kv_only_rows_before_ffn(self):
        spans = o.yoco_spans(layer=39, base=0, count=4096, p0=0, endpoints=[4096])
        self.assertEqual(spans, [(3841, 127, True), (3968, 128, False)])
        # Rows 0..3840 are omitted entirely; ffn sees only the non-kv_only part.
        full_first, full_count, kv_only = spans[1]
        self.assertFalse(kv_only)
        self.assertEqual((full_first, full_count), (3968, 128))
        layout = o.target_layout()
        work = o.ffn_layer_work(layout, same6(full_count),
                                slice_original=4096, slice_offset=full_first)
        self.assertEqual(len(work), 1)
        self.assertEqual(work[0].mode, "grouped")
        self.assertEqual(work[0].routed_reads, 48)
        self.assertEqual(work[0].shared_reads, 2)
        self.assertEqual(work[0].logical_bytes, 324_426_240)
        self.assertEqual(o.yoco_spans(20, 0, 64, 0, [64]), [(0, 64, False)])
        self.assertEqual(o.yoco_spans(30, 0, 64, 0, []), [(0, 64, False)])

    def test_graph_replay_cumulative_matches_eager_but_stale_capture_fails(self):
        layout = o.target_layout()
        route_a = o.make_routing([(1, 2, 3, 4, 5, 6)] * 5, 384, 6)
        route_b = o.make_routing([(10, 20, 30, 40, 50, 60)] * 5, 384, 6)

        eager = o.CumulativeLedger()
        for route in (route_a, route_b):
            for work in o.ffn_layer_work(layout, route, slice_original=5):
                eager.add("target", 0, "verify", work)
        eager_snap = eager.snapshot()

        replay = o.CumulativeLedger()
        graph = o.GraphMoE(replay, "target", 0, "verify", layout, rows=5,
                           slice_original=5)
        graph.capture(capture_routing=route_a)
        graph.replay(route_a)
        graph.replay(route_b)
        self.assertEqual(replay.snapshot(), eager_snap)

        stale = o.CumulativeLedger()
        stale_graph = o.GraphMoE(stale, "target", 0, "verify", layout, rows=5,
                                 slice_original=5)
        stale_graph.capture(capture_routing=route_a)
        stale_graph.replay_stale()
        stale_graph.replay_stale()
        self.assertNotEqual(stale.snapshot(), eager_snap)
        # Same scalar bytes for equal-cardinality routes; identity counters expose staleness.
        self.assertEqual(stale.snapshot()[0], eager_snap[0])
        self.assertNotEqual(stale.snapshot()[1], eager_snap[1])

        # A grouped-skew change also changes scalar bytes, caught by the same cumulative ledger.
        uniform_rows = []
        for r in range(65):
            base = (r * 6) % 384
            uniform_rows.append([(base + j * 37) % 384 for j in range(6)])
        route_u = o.make_routing(uniform_rows, 384, 6)
        route_s = same6(65)
        w_u = o.ffn_layer_work(layout, route_u, slice_original=65)[0]
        w_s = o.ffn_layer_work(layout, route_s, slice_original=65)[0]
        self.assertNotEqual(w_u.logical_bytes, w_s.logical_bytes)

    def test_scratch_overwrite_negative_control_and_boundary_snapshots(self):
        layout = o.target_layout()
        one = o.model_dispatch(layout, same6(1), "m1_persistent")
        scratch_only = [one for _ in range(1)]  # if each layer overwrote scratch
        full = [one for _ in range(40)]
        self.assertNotEqual(sum(w.logical_bytes for w in scratch_only),
                            sum(w.logical_bytes for w in full))

        ledger = o.CumulativeLedger()
        boundary = o.BoundarySnapshots(ledger)
        baseline = ledger.snapshot()
        ledger.add("target", 0, "plain", one)
        boundary.enqueue_copy()
        self.assertEqual(boundary.completed, [])  # no host read before existing sync
        boundary.enqueue_copy()  # second snapshot before sync
        completed = boundary.existing_sync()
        self.assertEqual(len(completed), 2)
        delta1 = o.ledger_delta(completed[0], baseline)
        delta2 = o.ledger_delta(completed[1], completed[0])
        self.assertEqual(delta1[0][("target", 0, "plain", "logical_bytes")], M1_LAYER)
        self.assertEqual(sum(delta2[0].values()), 0)  # no new work between copies

    def test_dual_lane_uses_one_shared_ledger(self):
        layout = o.target_layout()
        ledger = o.CumulativeLedger()
        baseline = ledger.snapshot()
        lane_a = o.ffn_layer_work(layout, same6(128), slice_original=128)[0]
        lane_b = o.ffn_layer_work(layout, same6(127), slice_original=127)[0]
        ledger.add("target", 0, "prefill", lane_a)
        ledger.add("target", 0, "prefill", lane_b)
        after = ledger.snapshot()
        delta = o.ledger_delta(after, baseline)
        self.assertEqual(delta[0][("target", 0, "prefill", "logical_bytes")],
                         lane_a.logical_bytes + lane_b.logical_bytes)
        self.assertGreater(lane_b.logical_bytes, 0)  # lane A-only count misses lane B

    def test_ledger_histogram_and_privacy_summary(self):
        layout = o.target_layout()
        a = o.ffn_layer_work(layout, same6(3), slice_original=3)[0]
        b = o.ffn_layer_work(layout, same6(2), slice_original=2)[0]
        ledger = o.CumulativeLedger()
        baseline = ledger.snapshot()
        ledger.add("target", 0, "plain", a)
        ledger.add("target", 0, "plain", b)
        delta = o.ledger_delta(ledger.snapshot(), baseline)
        # layer0: six experts read once from the 3-row dispatch and once from 2-row.
        self.assertEqual(o.step_distribution(delta[1], "target"), {2: 6})

        route_x = o.make_routing([(1, 2, 3, 4, 5, 6)], 384, 6)
        route_y = o.make_routing([(101, 102, 103, 104, 105, 106)], 384, 6)
        wx = o.model_dispatch(layout, route_x, "m1_persistent")
        wy = o.model_dispatch(layout, route_y, "m1_persistent")
        self.assertNotEqual(wx.per_expert_reads, wy.per_expert_reads)
        sx = o.public_summary(wx, committed_tokens=1)
        sy = o.public_summary(wy, committed_tokens=1)
        self.assertEqual(sx, sy)  # public summary has histograms/counts, not identities
        allowed = {"mode", "variant", "rows", "topk", "routed_expert_reads",
                   "shared_expert_reads", "distinct_routed_experts",
                   "multiplicity_histogram", "routed_real_rows", "routed_row_capacity",
                   "shared_real_rows", "shared_row_capacity", "padded_row_slots",
                   "logical_bytes", "logical_bytes_by_projection",
                   "per_commit_logical_bytes"}
        self.assertEqual(set(sx), allowed)
        text = json.dumps(sx)
        for forbidden in ("expert_id", "token_id", "seq_id", "prompt", "request"):
            self.assertNotIn(forbidden, text)


if __name__ == "__main__":
    unittest.main(verbosity=2)
