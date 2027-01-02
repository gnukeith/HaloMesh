import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import prefill_analysis as p


def ordered_marks() -> dict[str, object]:
    ms = {
        "arrival_ns": 0,
        "prefix_verify_start_ns": 12,
        "prefix_verify_end_ns": 16,
        "enqueued_ns": 18,
        "first_scheduled_ns": 22,
        "prefix_attach_start_ns": 24,
        "prefix_attach_end_ns": 32,
        "first_token_ns": 130,
        "first_visible_ns": 140,
        "checkpoint_publish_start_ns": 200,
        "checkpoint_publish_end_ns": 204,
        "finalize_start_ns": 205,
        "armor_preflight_start_ns": 208,
        "armor_preflight_end_ns": 216,
        "fabric_gate_start_ns": 217,
        "fabric_gate_end_ns": 255,
        "armor_inspect_start_ns": 256,
        "armor_inspect_end_ns": 406,
        "armor_verdict_ns": 410,
        "tool_events_emit_ns": 420,
        "done_ns": 422,
        "eof_ns": 425,
    }
    marks: dict[str, object] = {key: value * 1_000_000 for key, value in ms.items()}
    marks["armor_verdict"] = "Allow"
    return marks


class QuotaTests(unittest.TestCase):
    def test_candidate_ladder_exact(self):
        q131 = p.quota_plan(131_072)
        self.assertEqual(q131.full_pages, 1024)
        self.assertEqual(q131.checkpoint_bytes, 119_383_982)
        self.assertEqual(q131.peak_bytes, 122_113_884)
        self.assertEqual(q131.user_quota_bytes, 268_424_000)
        self.assertEqual(q131.kv_limit_bytes, 1_073_696_000)
        self.assertEqual(q131.pool_pages, 9425)
        self.assertEqual(q131.pool_used_pages, 1024)
        self.assertEqual(q131.quota_deficit_bytes, 0)
        self.assertEqual(q131.quota_deficit_with_lease_bytes, 0)
        self.assertTrue(q131.fits_quota_with_lease)
        self.assertTrue(q131.fits_pool)
        self.assertEqual(q131.pool_remaining_after_checkpoint_bytes, 954_312_018)
        self.assertEqual(q131.pool_remaining_after_lease_bytes, 951_582_116)

        q262 = p.quota_plan(262_144)
        self.assertEqual(q262.full_pages, 2048)
        self.assertEqual(q262.checkpoint_bytes, 236_038_062)
        self.assertEqual(q262.peak_bytes, 238_767_964)
        self.assertTrue(q262.fits_quota_with_lease)
        self.assertEqual(q262.pool_used_pages, 2048)
        self.assertEqual(q262.pool_remaining_after_lease_bytes, 834_928_036)
        self.assertEqual(q262.user_quota_bytes - q262.peak_bytes, 29_656_036)

        q409 = p.quota_plan(409_600)
        self.assertEqual(q409.full_pages, 3200)
        self.assertEqual(q409.page_bytes, 364_544_000)
        self.assertEqual(q409.checkpoint_bytes, 367_273_902)
        self.assertEqual(q409.active_lease_bytes, 2_729_902)
        self.assertEqual(q409.peak_bytes, 370_003_804)
        self.assertEqual(q409.quota_deficit_bytes, 98_849_902)
        self.assertEqual(q409.quota_deficit_with_lease_bytes, 101_579_804)
        self.assertFalse(q409.checkpoint_fits_quota)
        self.assertFalse(q409.fits_quota_with_lease)
        self.assertEqual(q409.minimum_user_quota_bytes, 370_003_804)
        self.assertTrue(q409.fits_pool)
        self.assertEqual(q409.pool_used_pages, 3200)
        self.assertEqual(q409.pool_remaining_after_checkpoint_bytes, 706_422_098)
        self.assertEqual(q409.pool_remaining_after_lease_bytes, 703_692_196)
        self.assertEqual(q409.prefix_slots_required, 1)
        self.assertEqual(q409.prefix_storage_bytes, 401_604_608)
        self.assertTrue(q409.fits_prefix_slots)

    def test_quota_override_boundaries(self):
        exact = p.quota_plan(409_600, user_quota_bytes=370_003_804)
        self.assertTrue(exact.checkpoint_fits_quota)
        self.assertTrue(exact.fits_quota_with_lease)
        self.assertEqual(exact.quota_deficit_bytes, 0)
        self.assertEqual(exact.quota_deficit_with_lease_bytes, 0)

        one_short = p.quota_plan(409_600, user_quota_bytes=370_003_803)
        self.assertTrue(one_short.checkpoint_fits_quota)
        self.assertFalse(one_short.fits_quota_with_lease)
        self.assertEqual(one_short.quota_deficit_bytes, 0)
        self.assertEqual(one_short.quota_deficit_with_lease_bytes, 1)

        recommended = p.quota_plan(409_600, user_quota_bytes=536_870_912)
        self.assertTrue(recommended.fits_quota_with_lease)
        self.assertEqual(recommended.user_quota_bytes - recommended.peak_bytes, 166_867_108)

    def test_installed_4gib_options(self):
        self.assertEqual(p.DEFAULT_NODE_BUDGET_BYTES, 134_217_728_000)
        self.assertEqual(p.installed_kv_limit(), 28_717_728_000)
        self.assertEqual(p.installed_kv_limit() // 4, 7_179_432_000)
        self.assertEqual(p.candidate_diagnostic_node_budget(), 106_573_696_000)
        self.assertEqual(p.DEFAULT_NODE_BUDGET_BYTES - p.candidate_diagnostic_node_budget(), 27_644_032_000)
        self.assertAlmostEqual(28_717_728_000 / 1_073_696_000, 26.746609841146842, places=9)
        self.assertNotEqual(28_717_728_000, 4 * 1_073_696_000)

        q = p.quota_plan(409_600, kv_pool_bytes=p.KV_POOL_DEFAULT_BYTES)
        self.assertEqual(q.kv_limit_bytes, 28_717_728_000)
        self.assertEqual(q.user_quota_bytes, 7_179_432_000)
        self.assertEqual(q.pool_pages, 37_701)
        self.assertEqual(q.pool_used_pages, 3200)
        self.assertTrue(q.fits_quota_with_lease)
        self.assertTrue(q.fits_pool)
        self.assertEqual(q.quota_deficit_bytes, 0)
        self.assertEqual(q.pool_remaining_after_checkpoint_bytes, 28_350_454_098)
        self.assertEqual(q.pool_remaining_after_lease_bytes, 28_347_724_196)

    def test_prefix_arena_is_per_slot_not_per_checkpoint_total(self):
        self.assertEqual(p.PREFIX_BYTES_DSPINE2, 3_137_536)
        self.assertEqual(p.PREFIX_SLOTS, 128)
        self.assertEqual(p.PREFIX_STORAGE_BYTES, 401_604_608)
        self.assertEqual(p.PREFIX_SLOTS * p.PREFIX_BYTES_DSPINE2, p.PREFIX_STORAGE_BYTES)
        self.assertEqual(p.PREFIX_STORAGE_BYTES / 1024**2, 383.0)
        self.assertEqual(p.PREFIX_STORAGE_BYTES * p.PREFIX_SLOTS / 1024**3, 47.875)

    def test_tail_tokens_not_checkpointed(self):
        q = p.quota_plan(409_601)
        self.assertEqual(q.full_pages, 3200)
        self.assertEqual(q.checkpointed_tokens, 409_600)
        self.assertEqual(q.tail_tokens, 1)
        self.assertEqual(q.checkpoint_bytes, 367_273_902)
        self.assertEqual(q.pool_used_pages, 3201)
        self.assertEqual(q.pool_used_bytes, 364_657_920)

    def test_invalid_quota_inputs(self):
        for target in (0, -1, True, "409600", 1_048_577):
            with self.assertRaises(ValueError):
                p.quota_plan(target)
        with self.assertRaises(ValueError):
            p.quota_plan(409_600, user_quota_bytes=0)
        with self.assertRaises(ValueError):
            p.quota_plan(409_600, user_quota_bytes=True)
        with self.assertRaises(ValueError):
            p.quota_plan(409_600, node_budget_bytes=100, backbone_bytes=99, drafter_bytes=2)


class TimeoutTests(unittest.TestCase):
    def test_installed_3600_covers_historical_and_3x(self):
        env = {"HALOMESH_BACKEND_TIMEOUT_SECS": "3600"}
        for required in (60.0, 128.51355666666666, 385.54067):
            plan = p.timeout_plan(env, required)
            self.assertEqual(plan.backend_timeout_secs, 3600.0)
            self.assertEqual(plan.stream_idle_timeout_secs, 3600.0)
            self.assertEqual(plan.stream_keepalive_secs, 15.0)
            self.assertTrue(plan.backend_configured_explicitly)
            self.assertTrue(plan.backend_covers)
            self.assertTrue(plan.stream_idle_covers)
            self.assertTrue(plan.keepalive_below_client_socket_timeout)
            self.assertTrue(plan.ready)
            self.assertEqual(p.assert_cold_timeout_config(env, required), plan)

    def test_default_120_rejected_even_when_nominal_60_fits(self):
        plan = p.timeout_plan({}, 60.0)
        self.assertEqual(plan.backend_timeout_secs, 120.0)
        self.assertEqual(plan.stream_idle_timeout_secs, 120.0)
        self.assertFalse(plan.backend_configured_explicitly)
        self.assertTrue(plan.backend_covers)
        self.assertTrue(plan.stream_idle_covers)
        self.assertFalse(plan.ready)
        with self.assertRaises(ValueError):
            p.assert_cold_timeout_config({}, 60.0)

        three_x = p.timeout_plan({}, 385.54067 / 3.0)
        self.assertFalse(three_x.backend_covers)
        self.assertFalse(three_x.stream_idle_covers)
        self.assertFalse(three_x.ready)

        historical = p.timeout_plan({}, 385.54067)
        self.assertFalse(historical.backend_covers)
        self.assertFalse(historical.ready)

    def test_boundaries_and_derivation(self):
        required = 385.54067 / 3.0
        self.assertFalse(p.timeout_plan({"HALOMESH_BACKEND_TIMEOUT_SECS": "128"}, required).ready)
        self.assertTrue(p.timeout_plan({"HALOMESH_BACKEND_TIMEOUT_SECS": "129"}, required).ready)
        self.assertTrue(p.timeout_plan({"HALOMESH_BACKEND_TIMEOUT_SECS": " 300 "}, required).ready)
        self.assertFalse(p.timeout_plan({"HALOMESH_BACKEND_TIMEOUT_SECS": "300"}, 385.54067).ready)
        self.assertTrue(p.timeout_plan({"HALOMESH_BACKEND_TIMEOUT_SECS": "386"}, 385.54067).ready)

        low = p.timeout_plan({"HALOMESH_BACKEND_TIMEOUT_SECS": "30"}, 60.0)
        self.assertEqual(low.backend_timeout_secs, 30.0)
        self.assertEqual(low.stream_idle_timeout_secs, 120.0)
        self.assertFalse(low.backend_covers)
        self.assertTrue(low.stream_idle_covers)
        self.assertFalse(low.ready)

        slow_client = p.timeout_plan(
            {"HALOMESH_BACKEND_TIMEOUT_SECS": "3600"}, 60.0, client_socket_timeout_secs=10.0
        )
        self.assertFalse(slow_client.keepalive_below_client_socket_timeout)
        self.assertFalse(slow_client.ready)
        non_stream = p.timeout_plan(
            {"HALOMESH_BACKEND_TIMEOUT_SECS": "3600"},
            60.0,
            client_socket_timeout_secs=10.0,
            streaming=False,
        )
        self.assertTrue(non_stream.keepalive_below_client_socket_timeout)
        self.assertTrue(non_stream.ready)

    def test_invalid_timeout_inputs(self):
        for raw in ("0", "-1", "abc", "", "1.5", 3600):
            with self.assertRaises(ValueError):
                p.effective_timeouts({"HALOMESH_BACKEND_TIMEOUT_SECS": raw})
        with self.assertRaises(ValueError):
            p.timeout_plan({}, 0.0)
        with self.assertRaises(ValueError):
            p.timeout_plan({}, -1.0)


class ScheduleTests(unittest.TestCase):
    def test_409k_schedule_targets(self):
        s = p.prefill_schedule(409_600)
        self.assertEqual(s.chunk_tokens, 8192)
        self.assertEqual(s.chunks, 50)
        self.assertEqual(s.full_chunks, 50)
        self.assertEqual(s.tail_chunk_tokens, 0)
        self.assertEqual(s.microbatches, 100)
        self.assertTrue(s.pingpong_enabled)
        self.assertTrue(s.yoco_skip_available)
        self.assertAlmostEqual(s.required_tok_per_s, 6826.666666666667, places=9)
        self.assertAlmostEqual(s.seconds_per_chunk_budget, 1.2, places=9)
        self.assertAlmostEqual(s.three_x_seconds, 128.51355666666666, places=9)
        self.assertAlmostEqual(s.three_x_tok_per_s, 3187.2123892921595, places=9)
        self.assertAlmostEqual(s.historical_stock_seconds, 385.54067, places=9)

    def test_intermediates_and_mixed_paths(self):
        s131 = p.prefill_schedule(131_072)
        self.assertEqual((s131.chunks, s131.microbatches), (16, 32))
        self.assertTrue(s131.pingpong_enabled)
        s262 = p.prefill_schedule(262_144)
        self.assertEqual((s262.chunks, s262.microbatches), (32, 64))
        self.assertTrue(s262.pingpong_enabled)

        mixed = p.prefill_schedule(409_600, solo=False)
        self.assertFalse(mixed.pingpong_enabled)
        self.assertFalse(mixed.yoco_skip_available)
        self.assertEqual(mixed.microbatches, 50)

        small = p.prefill_schedule(409_600, chunk_tokens=512)
        self.assertEqual(small.chunks, 800)
        self.assertFalse(small.pingpong_enabled)
        self.assertEqual(small.microbatches, 800)

        at_min = p.prefill_schedule(409_600, chunk_tokens=1024)
        self.assertEqual(at_min.chunks, 400)
        self.assertTrue(at_min.pingpong_enabled)
        self.assertEqual(at_min.microbatches, 800)

        partial = p.prefill_schedule(10_000)
        self.assertEqual((partial.chunks, partial.full_chunks, partial.tail_chunk_tokens), (2, 1, 1808))
        self.assertFalse(partial.yoco_skip_available)

    def test_invalid_schedule_inputs(self):
        with self.assertRaises(ValueError):
            p.prefill_schedule(0)
        with self.assertRaises(ValueError):
            p.prefill_schedule(409_600, chunk_tokens=0)
        with self.assertRaises(ValueError):
            p.prefill_schedule(409_600, target_seconds=0)
        with self.assertRaises(ValueError):
            p.prefill_schedule(409_600, historical_stock_seconds=0)


class ToolReturnTests(unittest.TestCase):
    def test_budget_and_armor_invariants(self):
        budget = p.tool_return_budget()
        self.assertEqual(len(budget["phases"]), 15)
        self.assertEqual(budget["total_ms"], 475.0)
        self.assertEqual(budget["headroom_ms"], 25.0)
        self.assertTrue(budget["within_budget"])
        self.assertTrue(budget["armor_fail_closed"])
        self.assertTrue(budget["tool_events_withheld_until_verdict"])
        self.assertEqual(budget["worst_case_armor_timeout_ms"], 2100)
        self.assertGreater(budget["worst_case_armor_timeout_ms"], p.TOOL_RETURN_BUDGET_MS)
        self.assertEqual(budget["base_fields_owner"], "HALO-18 Track B Wave-2a")
        self.assertEqual(tuple(budget["hook_fields"]), p.TRACK_C_HOOK_FIELDS)
        for required in (
            "finalize_validate",
            "armor_preflight",
            "fabric_gate",
            "armor_inspect",
            "armor_verdict",
            "tool_events_emit",
        ):
            self.assertIn(required, budget["guard_phases"])
        self.assertNotIn("checkpoint_publish", budget["guard_phases"])
        armor = next(x for x in budget["phases"] if x["key"] == "armor_inspect")
        self.assertEqual(armor["budget_ms"], 150.0)
        self.assertTrue(armor["guard_required"])
        for phase in budget["phases"]:
            self.assertIn("_ns", phase["fields"])
            self.assertTrue(phase["source"])
            self.assertTrue(phase["note"])

    def test_missing_or_invalid_armor_phase_rejected(self):
        for phase in p.TOOL_RETURN_PHASES:
            with self.assertRaises(ValueError):
                p.tool_return_budget(tuple(x for x in p.TOOL_RETURN_PHASES if x.key != phase.key))
        dup = p.TOOL_RETURN_PHASES + (p.TOOL_RETURN_PHASES[0],)
        with self.assertRaises(ValueError):
            p.tool_return_budget(dup)
        negative = tuple(
            p.ToolReturnPhase(x.key, -1.0, x.fields, x.source, x.guard_required, x.note)
            if x.key == "armor_inspect"
            else x
            for x in p.TOOL_RETURN_PHASES
        )
        with self.assertRaises(ValueError):
            p.tool_return_budget(negative)
        over = tuple(
            p.ToolReturnPhase(x.key, 300.0, x.fields, x.source, x.guard_required, x.note)
            if x.key == "armor_inspect"
            else x
            for x in p.TOOL_RETURN_PHASES
        )
        budget = p.tool_return_budget(over)
        self.assertEqual(budget["total_ms"], 625.0)
        self.assertFalse(budget["within_budget"])
        self.assertEqual(budget["headroom_ms"], -125.0)

    def test_phase_mark_schema_uses_halo18_base_and_track_c_hooks(self):
        self.assertEqual(
            p.TRACK_B_BASE_FIELDS,
            ("arrival_ns", "enqueued_ns", "first_scheduled_ns", "first_token_ns", "done_ns", "eof_ns"),
        )
        hooks = [item["hook"] for item in p.TRACK_C_HOOK_SPEC]
        self.assertEqual(tuple(hooks), p.TRACK_C_HOOK_FIELDS)
        self.assertEqual(len(hooks), len(set(hooks)))
        self.assertFalse(set(hooks) & set(p.TRACK_B_BASE_FIELDS))
        for required in (
            "prefix_verify_start_ns",
            "prefix_verify_end_ns",
            "prefix_attach_start_ns",
            "prefix_attach_end_ns",
            "checkpoint_publish_start_ns",
            "checkpoint_publish_end_ns",
            "finalize_start_ns",
            "armor_preflight_start_ns",
            "armor_preflight_end_ns",
            "fabric_gate_start_ns",
            "fabric_gate_end_ns",
            "armor_inspect_start_ns",
            "armor_inspect_end_ns",
            "armor_verdict_ns",
            "armor_verdict",
            "tool_events_emit_ns",
            "first_visible_ns",
        ):
            self.assertIn(required, hooks)
        self.assertEqual(p.REQUIRED_TRACE_SINK_FIELDS, p.TRACK_B_BASE_FIELDS + p.TRACK_C_HOOK_FIELDS)
        for field in p.REQUIRED_TRACE_SINK_FIELDS:
            self.assertNotIn(field, ("t_request_received_ns", "t_enqueued_ns"))
        for item in p.TRACK_C_HOOK_SPEC:
            self.assertTrue(item["where"])
            self.assertTrue(item["measures"])

        derived = p.derive_phase_timings(ordered_marks())
        self.assertEqual(derived["gateway_prep_ms"], 12)
        self.assertEqual(derived["prefix_verify_ms"], 4)
        self.assertEqual(derived["enqueue_dispatch_ms"], 2)
        self.assertEqual(derived["queue_wait_ms"], 4)
        self.assertEqual(derived["prefix_attach_ms"], 8)
        self.assertEqual(derived["delta_prefill_ms"], 98)
        self.assertEqual(derived["cold_prefill_ms"], 98)
        self.assertEqual(derived["decode_generation_to_checkpoint_ms"], 70)
        self.assertEqual(derived["checkpoint_publish_ms"], 4)
        self.assertEqual(derived["finalize_validate_ms"], 3)
        self.assertEqual(derived["armor_preflight_ms"], 8)
        self.assertEqual(derived["fabric_gate_ms"], 38)
        self.assertEqual(derived["armor_inspect_ms"], 150)
        self.assertEqual(derived["armor_verdict_ms"], 4)
        self.assertEqual(derived["tool_events_emit_ms"], 10)
        self.assertEqual(derived["done_eof_ms"], 5)
        self.assertEqual(derived["first_visible_ms"], 140)
        self.assertEqual(derived["done_ms"], 422)
        self.assertEqual(derived["eof_ms"], 425)
        self.assertEqual(derived["tool_return_ms"], 420)
        self.assertEqual(derived["guard_verdict_ms"], 205)
        self.assertEqual(derived["armor_verdict"], "Allow")
        self.assertLess(derived["tool_return_ms"], 500)
        status = p.tool_return_budget_check(derived)
        self.assertTrue(status["within_budget"])
        self.assertEqual(status["violations"], {})

        for missing in p.TRACK_B_BASE_FIELDS + p.TRACK_C_TIMESTAMP_HOOKS + ("armor_verdict",):
            bad = ordered_marks()
            del bad[missing]
            with self.assertRaises(ValueError):
                p.derive_phase_timings(bad)

        bad = ordered_marks()
        bad["armor_verdict_ns"] = bad["armor_inspect_end_ns"] - 1
        with self.assertRaises(ValueError):
            p.derive_phase_timings(bad)

        bad = ordered_marks()
        bad["enqueued_ns"] = bad["prefix_verify_end_ns"] - 1
        with self.assertRaises(ValueError):
            p.derive_phase_timings(bad)

        bad = ordered_marks()
        bad["arrival_ns"] = -1
        with self.assertRaises(ValueError):
            p.derive_phase_timings(bad)

        bad = ordered_marks()
        bad["enqueued_ns"] = True
        with self.assertRaises(ValueError):
            p.derive_phase_timings(bad)

        bad = ordered_marks()
        bad["armor_verdict"] = ""
        with self.assertRaises(ValueError):
            p.derive_phase_timings(bad)

        slow = ordered_marks()
        slow["armor_inspect_end_ns"] = slow["armor_inspect_start_ns"] + 200_000_000
        slow["armor_verdict_ns"] = slow["armor_inspect_end_ns"] + 4_000_000
        slow["tool_events_emit_ns"] = slow["armor_verdict_ns"] + 10_000_000
        slow["done_ns"] = slow["tool_events_emit_ns"] + 2_000_000
        slow["eof_ns"] = slow["tool_events_emit_ns"] + 5_000_000
        slow_derived = p.derive_phase_timings(slow)
        status = p.tool_return_budget_check(slow_derived)
        self.assertFalse(status["within_budget"])
        self.assertIn("armor_inspect_ms", status["violations"])
        self.assertEqual(slow_derived["armor_inspect_ms"], 200)


class MemoryTests(unittest.TestCase):
    def test_candidate_1gib_ledger(self):
        rows = p.rank_memory_ledger(p.KV_POOL_CANDIDATE_BYTES)
        self.assertEqual([r["rank"] for r in rows], [0, 1, 2])
        self.assertEqual([r["total_bytes"] for r in rows], [121_083_374_308, 119_937_334_372, 119_935_254_116])
        self.assertAlmostEqual(rows[0]["headroom_gib"], 9.232320096343756, places=9)
        self.assertAlmostEqual(rows[1]["headroom_gib"], 10.299652960151434, places=9)
        self.assertAlmostEqual(rows[2]["headroom_gib"], 10.301590349525213, places=9)
        self.assertAlmostEqual(rows[0]["predicted_available_gib"], 6.097621917724609, places=9)
        self.assertAlmostEqual(rows[1]["predicted_available_gib"], 7.437309265136719, places=9)
        self.assertAlmostEqual(rows[2]["predicted_available_gib"], 7.5491943359375, places=9)
        self.assertTrue(all(r["os_reserve_ok"] for r in rows))
        self.assertTrue(all(r["headroom_gib"] >= 3.0 for r in rows))
        self.assertTrue(all(r["predicted_available_gib"] >= 3.0 for r in rows))
        self.assertEqual([r["pool_pages"] for r in rows], [9425, 9425, 9425])

    def test_installed_4gib_ledger(self):
        rows = p.rank_memory_ledger(p.KV_POOL_DEFAULT_BYTES)
        self.assertEqual([r["total_bytes"] for r in rows], [124_304_576_228, 123_158_536_292, 123_156_456_036])
        self.assertAlmostEqual(rows[0]["headroom_gib"], 6.232342030853033, places=9)
        self.assertAlmostEqual(rows[1]["headroom_gib"], 7.299674894660711, places=9)
        self.assertAlmostEqual(rows[2]["headroom_gib"], 7.301612284034491, places=9)
        self.assertAlmostEqual(rows[0]["predicted_available_gib"], 3.0976219177246094, places=9)
        self.assertAlmostEqual(rows[1]["predicted_available_gib"], 4.437309265136719, places=9)
        self.assertAlmostEqual(rows[2]["predicted_available_gib"], 4.5491943359375, places=9)
        self.assertTrue(all(r["os_reserve_ok"] for r in rows))
        self.assertEqual([r["pool_pages"] for r in rows], [37_701, 37_701, 37_701])

    def test_invalid_pool(self):
        with self.assertRaises(ValueError):
            p.rank_memory_ledger(2 * 1024**3)


class LadderAndRankingTests(unittest.TestCase):
    def test_candidate_ladder(self):
        env = {"HALOMESH_BACKEND_TIMEOUT_SECS": "3600"}
        rows = p.ladder_plan(env=env)
        self.assertEqual([r["target_tokens"] for r in rows], [131_072, 262_144, 409_600])
        self.assertTrue(rows[0]["quota"]["fits_quota_with_lease"])
        self.assertTrue(rows[1]["quota"]["fits_quota_with_lease"])
        self.assertFalse(rows[2]["quota"]["fits_quota_with_lease"])
        self.assertEqual(rows[2]["quota"]["quota_deficit_with_lease_bytes"], 101_579_804)
        self.assertTrue(all(r["timeout"]["ready"] for r in rows))
        self.assertAlmostEqual(rows[2]["timeout"]["required_seconds"], 128.51355666666666, places=9)
        self.assertAlmostEqual(rows[2]["schedule"]["required_tok_per_s"], 6826.666666666667, places=9)

        default_rows = p.ladder_plan(env={})
        self.assertTrue(all(not r["timeout"]["ready"] for r in default_rows))

    def test_installed_ladder(self):
        env = {"HALOMESH_BACKEND_TIMEOUT_SECS": "3600"}
        rows = p.ladder_plan(env=env, installed_options=True)
        self.assertTrue(all(r["quota"]["fits_quota_with_lease"] for r in rows))
        self.assertTrue(all(r["timeout"]["ready"] for r in rows))
        self.assertEqual(rows[2]["quota"]["user_quota_bytes"], 7_179_432_000)
        self.assertEqual(rows[2]["quota"]["kv_limit_bytes"], 28_717_728_000)
        self.assertEqual(rows[2]["quota"]["pool_pages"], 37_701)

    def test_optimization_ranking(self):
        ranking = p.optimization_ranking()
        self.assertEqual([r["rank"] for r in ranking], [1, 2, 3, 4, 5])
        joined = " ".join(r["area"] for r in ranking).lower()
        for term in ("compute/rdma", "engram", "prefix", "chunk", "instrumentation"):
            self.assertIn(term, joined)
        for row in ranking:
            self.assertTrue(row["mechanism"])
            self.assertTrue(row["evidence"])
            self.assertTrue(row["expected"])
            self.assertTrue(row["lossless"])


if __name__ == "__main__":
    unittest.main()
