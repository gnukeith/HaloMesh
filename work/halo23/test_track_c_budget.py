import copy
import unittest

import track_c_budget as tb

MS = 1_000_000
T0 = 1_000_000_000


def allow_marks(**overrides):
    m = {
        "arrival_ns": T0,
        "prefix_verify_start_ns": T0 + 12 * MS,
        "prefix_verify_end_ns": T0 + 14 * MS,
        "enqueued_ns": T0 + 15 * MS,
        "first_scheduled_ns": T0 + 17 * MS,
        "prefix_attach_start_ns": T0 + 18 * MS,
        "prefix_attach_end_ns": T0 + 24 * MS,
        "first_token_ns": T0 + 104 * MS,
        "first_visible_ns": T0 + 144 * MS,
        "checkpoint_publish_start_ns": T0 + 164 * MS,
        "checkpoint_publish_end_ns": T0 + 164 * MS + 50_000,
        "done_ns": T0 + 164 * MS,
        "finalize_start_ns": T0 + 167 * MS + 50_000,
        "armor_preflight_start_ns": T0 + 169 * MS + 50_000,
        "armor_preflight_end_ns": T0 + 173 * MS + 50_000,
        "fabric_gate_start_ns": T0 + 173 * MS + 50_000,
        "fabric_gate_end_ns": T0 + 193 * MS + 50_000,
        "armor_inspect_start_ns": T0 + 193 * MS + 50_000,
        "armor_inspect_end_ns": T0 + 333 * MS + 50_000,
        "armor_verdict_ns": T0 + 334 * MS + 50_000,
        "armor_verdict": "allow",
        "tool_events_emit_ns": T0 + 337 * MS + 50_000,
        "eof_ns": T0 + 340 * MS + 50_000,
    }
    m.update(overrides)
    return m


def fail_marks(verdict, **overrides):
    m = allow_marks()
    m.pop("tool_events_emit_ns")
    m["armor_verdict"] = verdict
    m["armor_verdict_ns"] = T0 + 334 * MS + 50_000
    m["eof_ns"] = T0 + 336 * MS + 50_000
    m.update(overrides)
    return m


class BudgetTableTests(unittest.TestCase):
    def test_budget_table_is_exact_475_with_25ms_headroom(self):
        budget = tb.tool_return_budget()
        self.assertEqual(budget["total_ms"], 475.0)
        self.assertEqual(budget["headroom_ms"], 25.0)
        self.assertTrue(budget["within_budget"])
        self.assertEqual(len(budget["phases"]), 15)
        keys = [phase["key"] for phase in budget["phases"]]
        self.assertEqual(
            keys,
            [
                "gateway_prep",
                "prefix_verify",
                "enqueue_dispatch",
                "queue_wait",
                "prefix_attach",
                "delta_prefill",
                "decode_generation_to_checkpoint",
                "checkpoint_publish",
                "finalize_validate",
                "armor_preflight",
                "fabric_gate",
                "armor_inspect",
                "armor_verdict",
                "tool_events_emit",
                "done_eof",
            ],
        )
        self.assertEqual(
            budget["guard_phases"],
            [
                "finalize_validate",
                "armor_preflight",
                "fabric_gate",
                "armor_inspect",
                "armor_verdict",
                "tool_events_emit",
            ],
        )
        self.assertEqual(budget["preflight_max_tokens"], 2048)
        self.assertEqual(budget["armor_timeout_ms"], 2000)
        self.assertEqual(budget["armor_cancel_grace_ms"], 100)
        self.assertEqual(budget["worst_case_armor_timeout_ms"], 2100)
        self.assertFalse(budget["worst_case_within_500ms"])
        self.assertTrue(budget["armor_fail_closed"])
        self.assertTrue(budget["tool_events_withheld_until_verdict"])

    def test_checkpoint_publish_row_is_nonblocking_enqueue(self):
        phases = {p.key: p for p in tb.TOOL_RETURN_PHASES}
        row = phases["checkpoint_publish"]
        self.assertEqual(row.budget_ms, 5.0)
        self.assertIn("CheckpointPublisher::try_publish", row.source)
        self.assertIn("Non-blocking enqueue only", row.note)
        self.assertIn("removed from critical path", row.note)

    def test_hook_names_exact_17_and_types(self):
        self.assertEqual(len(tb.TRACK_C_HOOK_FIELDS), 17)
        self.assertEqual(
            tb.TRACK_C_HOOK_FIELDS,
            (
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
            ),
        )
        self.assertEqual(len(tb.TRACK_C_TIMESTAMP_HOOKS), 16)
        self.assertNotIn("armor_verdict", tb.TRACK_C_TIMESTAMP_HOOKS)
        self.assertEqual(
            tb.TRACK_B_BASE_FIELDS,
            (
                "arrival_ns",
                "enqueued_ns",
                "first_scheduled_ns",
                "first_token_ns",
                "done_ns",
                "eof_ns",
            ),
        )
        self.assertEqual(
            tb.TRACK_B_DERIVED_FIELDS,
            ("queue_wait_ns", "queued_ttft_ns", "prefill_wait_ns"),
        )
        self.assertEqual(
            set(tb.REQUIRED_TRACE_SINK_FIELDS),
            set(tb.TRACK_B_BASE_FIELDS) | set(tb.TRACK_C_HOOK_FIELDS),
        )


class AllowPathTests(unittest.TestCase):
    def test_typical_allow_derivation_and_budget(self):
        marks = allow_marks()
        derived = tb.derive_phase_timings(marks)
        self.assertEqual(derived["gateway_prep_ms"], 12)
        self.assertEqual(derived["prefix_verify_ms"], 2)
        self.assertEqual(derived["enqueue_dispatch_ms"], 1)
        self.assertEqual(derived["queue_wait_ms"], 2)
        self.assertEqual(derived["prefix_attach_ms"], 6)
        self.assertEqual(derived["delta_prefill_ms"], 80)
        self.assertEqual(derived["decode_generation_to_checkpoint_ms"], 60)
        self.assertEqual(derived["checkpoint_publish_ms"], 0)
        self.assertEqual(derived["finalize_validate_ms"], 2)
        self.assertEqual(derived["armor_preflight_ms"], 4)
        self.assertEqual(derived["fabric_gate_ms"], 20)
        self.assertEqual(derived["armor_inspect_ms"], 140)
        self.assertEqual(derived["armor_verdict_ms"], 1)
        self.assertEqual(derived["tool_events_emit_ms"], 3)
        self.assertEqual(derived["done_eof_ms"], 3)
        self.assertEqual(derived["post_verdict_eof_ms"], 3)
        self.assertEqual(derived["first_visible_ms"], 144)
        self.assertEqual(derived["tool_return_ms"], 337)
        self.assertEqual(derived["done_ms"], 164)
        self.assertEqual(derived["done_to_eof_ms"], 176)
        self.assertEqual(derived["armor_verdict"], "allow")
        check = tb.tool_return_budget_check(derived)
        self.assertTrue(check["within_budget"], check)
        self.assertEqual(check["tool_return_ms"], 337)
        self.assertEqual(check["headroom_ms"], 163.0)
        self.assertEqual(check["violations"], {})

    def test_done_ns_before_tool_events_emit_is_valid_approved_order(self):
        marks = allow_marks()
        self.assertLess(marks["done_ns"], marks["tool_events_emit_ns"])
        derived = tb.derive_phase_timings(marks)
        self.assertEqual(derived["done_ms"], 164)
        self.assertEqual(derived["post_verdict_eof_ms"], 3)
        self.assertEqual(derived["tool_return_ms"], 337)

    def test_streaming_first_visible_before_finalize_and_tool_only_after_verdict(self):
        # Visible reasoning/content can precede finalize_start.
        marks = allow_marks(first_visible_ns=T0 + 110 * MS)
        self.assertLess(marks["first_visible_ns"], marks["finalize_start_ns"])
        self.assertEqual(tb.derive_phase_timings(marks)["first_visible_ms"], 110)
        # Tool-only output: first visible is the tool delta emitted after Allow.
        tool_only = allow_marks(
            first_visible_ns=T0 + 337 * MS + 50_000,
            eof_ns=T0 + 340 * MS + 50_000,
        )
        self.assertEqual(tb.derive_phase_timings(tool_only)["first_visible_ms"], 337)

    def test_non_streaming_first_visible_at_eof(self):
        marks = allow_marks()
        marks["first_visible_ns"] = marks["eof_ns"]
        derived = tb.derive_phase_timings(marks)
        self.assertEqual(derived["first_visible_ms"], derived["eof_ms"])
        self.assertTrue(tb.tool_return_budget_check(derived)["within_budget"])

    def test_phase_violation_over_budget(self):
        marks = allow_marks(
            armor_inspect_end_ns=T0 + 393 * MS + 50_000,
            armor_verdict_ns=T0 + 394 * MS + 50_000,
            tool_events_emit_ns=T0 + 397 * MS + 50_000,
            eof_ns=T0 + 400 * MS + 50_000,
        )
        derived = tb.derive_phase_timings(marks)
        self.assertEqual(derived["armor_inspect_ms"], 200)
        self.assertEqual(derived["tool_return_ms"], 397)
        check = tb.tool_return_budget_check(derived)
        self.assertFalse(check["within_budget"])
        self.assertIn("armor_inspect_ms", check["violations"])

    def test_tool_return_over_500_rejected_even_if_each_phase_fits(self):
        # Inflate only an unguarded phase beyond its row budget as well.
        marks = allow_marks(
            prefix_verify_start_ns=T0 + 50 * MS,
            prefix_verify_end_ns=T0 + 56 * MS,
            enqueued_ns=T0 + 57 * MS,
            first_scheduled_ns=T0 + 59 * MS,
            prefix_attach_start_ns=T0 + 60 * MS,
            prefix_attach_end_ns=T0 + 66 * MS,
            first_token_ns=T0 + 146 * MS,
            first_visible_ns=T0 + 186 * MS,
            checkpoint_publish_start_ns=T0 + 206 * MS,
            checkpoint_publish_end_ns=T0 + 206 * MS + 50_000,
            done_ns=T0 + 206 * MS,
            finalize_start_ns=T0 + 209 * MS + 50_000,
            armor_preflight_start_ns=T0 + 211 * MS + 50_000,
            armor_preflight_end_ns=T0 + 215 * MS + 50_000,
            fabric_gate_start_ns=T0 + 215 * MS + 50_000,
            fabric_gate_end_ns=T0 + 235 * MS + 50_000,
            armor_inspect_start_ns=T0 + 235 * MS + 50_000,
            armor_inspect_end_ns=T0 + 375 * MS + 50_000,
            armor_verdict_ns=T0 + 376 * MS + 50_000,
            tool_events_emit_ns=T0 + 379 * MS + 50_000,
            eof_ns=T0 + 382 * MS + 50_000,
        )
        derived = tb.derive_phase_timings(marks)
        check = tb.tool_return_budget_check(derived)
        self.assertFalse(check["within_budget"])
        self.assertIn("gateway_prep_ms", check["violations"])
        self.assertIn("prefix_verify_ms", check["violations"])


class OrderingValidationTests(unittest.TestCase):
    def test_missing_and_invalid_marks_rejected(self):
        marks = allow_marks()
        for key in ("arrival_ns", "prefix_attach_start_ns", "armor_verdict", "tool_events_emit_ns"):
            bad = copy.deepcopy(marks)
            bad.pop(key)
            with self.assertRaises(ValueError):
                tb.derive_phase_timings(bad)
        for key in ("arrival_ns", "armor_inspect_end_ns"):
            bad = copy.deepcopy(marks)
            bad[key] = True
            with self.assertRaises(ValueError):
                tb.derive_phase_timings(bad)
            bad[key] = -1
            with self.assertRaises(ValueError):
                tb.derive_phase_timings(bad)
        bad = copy.deepcopy(marks)
        bad["armor_verdict"] = "maybe"
        with self.assertRaises(ValueError):
            tb.derive_phase_timings(bad)

    def test_ordering_violations_rejected(self):
        cases = [
            ("arrival_ns", "prefix_verify_start_ns"),
            ("prefix_verify_start_ns", "prefix_verify_end_ns"),
            ("prefix_verify_end_ns", "enqueued_ns"),
            ("enqueued_ns", "first_scheduled_ns"),
            ("enqueued_ns", "prefix_attach_start_ns"),
            ("prefix_attach_start_ns", "prefix_attach_end_ns"),
            ("first_scheduled_ns", "first_token_ns"),
            ("prefix_attach_end_ns", "first_token_ns"),
            ("first_token_ns", "checkpoint_publish_start_ns"),
            ("checkpoint_publish_start_ns", "checkpoint_publish_end_ns"),
            ("checkpoint_publish_end_ns", "finalize_start_ns"),
            ("done_ns", "finalize_start_ns"),
            ("finalize_start_ns", "armor_preflight_start_ns"),
            ("armor_preflight_start_ns", "armor_preflight_end_ns"),
            ("armor_preflight_end_ns", "fabric_gate_start_ns"),
            ("fabric_gate_start_ns", "fabric_gate_end_ns"),
            ("fabric_gate_end_ns", "armor_inspect_start_ns"),
            ("armor_inspect_start_ns", "armor_inspect_end_ns"),
            ("armor_inspect_end_ns", "armor_verdict_ns"),
            ("armor_verdict_ns", "tool_events_emit_ns"),
            ("tool_events_emit_ns", "eof_ns"),
            ("first_token_ns", "first_visible_ns"),
            ("first_visible_ns", "eof_ns"),
        ]
        base = allow_marks()
        for earlier, later in cases:
            bad = copy.deepcopy(base)
            bad[earlier] = base[later] + 1
            with self.subTest(earlier=earlier, later=later):
                with self.assertRaises(ValueError):
                    tb.derive_phase_timings(bad)

    def test_tool_events_before_allow_rejected(self):
        marks = allow_marks(armor_verdict="deny")
        with self.assertRaises(ValueError):
            tb.derive_phase_timings(marks)
        with self.assertRaises(ValueError):
            tb.validate_tool_event_withholding("deny", True, marks["tool_events_emit_ns"])
        with self.assertRaises(ValueError):
            tb.validate_tool_event_withholding("allow", False, None)
        tb.validate_tool_event_withholding("allow", True, marks["tool_events_emit_ns"])


class FailClosedArmorTests(unittest.TestCase):
    def test_fail_closed_status_mapping(self):
        expected = {
            "deny": 403,
            "denied": 403,
            "over_token_budget": 422,
            "ambiguous_history": 422,
            "unavailable": 503,
            "failed": 503,
            "timed_out": 503,
        }
        for verdict, status in expected.items():
            self.assertEqual(tb.armor_failure_status(verdict), status)
        self.assertIsNone(tb.armor_failure_status("allow"))
        with self.assertRaises(ValueError):
            tb.armor_failure_status("unknown")

    def test_preflight_budget_2048_before_fabric_gate(self):
        ok = tb.preflight_decision(2048)
        self.assertTrue(ok["allowed_to_fabric_gate"])
        self.assertIsNone(ok["verdict"])
        over = tb.preflight_decision(2049)
        self.assertFalse(over["allowed_to_fabric_gate"])
        self.assertEqual(over["verdict"], "over_token_budget")
        self.assertEqual(over["status"], 422)
        with self.assertRaises(ValueError):
            tb.preflight_decision(-1)

    def test_fail_closed_marks_withhold_tool_events_and_report_worst_case_separately(self):
        for verdict in ("deny", "denied", "over_token_budget", "ambiguous_history", "unavailable", "failed", "timed_out"):
            marks = fail_marks(verdict)
            derived = tb.derive_fail_closed_timings(marks)
            self.assertTrue(derived["tool_events_withheld"])
            self.assertIsNone(derived["tool_return_ms"])
            self.assertEqual(derived["armor_verdict"], verdict)
            self.assertEqual(derived["armor_status"], tb.FAIL_CLOSED_STATUS[verdict])
            self.assertEqual(derived["worst_case_armor_timeout_ms"], 2100)
            self.assertFalse(derived["worst_case_within_500ms"])
            self.assertEqual(derived["armor_inspect_ms"], 140)
            self.assertEqual(derived["armor_verdict_ms"], 1)

    def test_preflight_over_budget_failure_skips_fabric_and_inspect(self):
        marks = fail_marks(
            "over_token_budget",
            armor_verdict_ns=T0 + 175 * MS,
            eof_ns=T0 + 177 * MS,
        )
        for key in (
            "fabric_gate_start_ns",
            "fabric_gate_end_ns",
            "armor_inspect_start_ns",
            "armor_inspect_end_ns",
        ):
            marks.pop(key)
        derived = tb.derive_fail_closed_timings(marks)
        self.assertEqual(derived["armor_preflight_ms"], 4)
        self.assertNotIn("fabric_gate_ms", derived)
        self.assertNotIn("armor_inspect_ms", derived)
        self.assertTrue(derived["tool_events_withheld"])

    def test_ambiguous_history_before_preflight_marks(self):
        marks = fail_marks(
            "ambiguous_history",
            armor_verdict_ns=T0 + 170 * MS,
            eof_ns=T0 + 172 * MS,
        )
        for key in (
            "armor_preflight_start_ns",
            "armor_preflight_end_ns",
            "fabric_gate_start_ns",
            "fabric_gate_end_ns",
            "armor_inspect_start_ns",
            "armor_inspect_end_ns",
        ):
            marks.pop(key)
        derived = tb.derive_fail_closed_timings(marks)
        self.assertEqual(derived["armor_verdict"], "ambiguous_history")
        self.assertEqual(derived["armor_status"], 422)
        self.assertNotIn("armor_preflight_ms", derived)
        self.assertTrue(derived["tool_events_withheld"])

    def test_fail_closed_marks_with_tool_emit_rejected(self):
        marks = fail_marks("timed_out")
        marks["tool_events_emit_ns"] = T0 + 2101 * MS
        with self.assertRaises(ValueError):
            tb.derive_fail_closed_timings(marks)
        with self.assertRaises(ValueError):
            tb.derive_phase_timings(marks)

    def test_fail_closed_stage_order_cannot_skip_preflight(self):
        marks = fail_marks("timed_out")
        marks.pop("armor_preflight_start_ns")
        with self.assertRaises(ValueError):
            tb.derive_fail_closed_timings(marks)

    def test_worst_case_armor_report_separate_from_500ms(self):
        report = tb.worst_case_armor_report("timed_out")
        self.assertEqual(report["worst_case_ms"], 2100)
        self.assertFalse(report["within_500ms_budget"])
        self.assertTrue(report["fail_closed"])
        self.assertFalse(report["tool_events_emitted"])
        self.assertEqual(report["status"], 503)
        with self.assertRaises(ValueError):
            tb.worst_case_armor_report("allow")


if __name__ == "__main__":
    unittest.main()
