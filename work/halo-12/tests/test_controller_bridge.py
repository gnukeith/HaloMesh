import copy
import unittest

from matched_harness import schema, workloads
from matched_harness.controller_bridge import (
    ARM_TO_CONTROLLER,
    ControllerInterfaceGap,
    Matched20Bridge,
)
from test_helpers import REV

WL = workloads.workload_by_id("coding_merge_spans")


def _summary(left_arm="ref", right_arm="nospec", *, width=1, requests=None, budget=None, temperature=0.0, schema_name="hm-matched-v2"):
    if budget is None:
        budget = WL.max_new_tokens
    if requests is None:
        requests = []
        for lane in range(width):
            requests.append(
                {
                    "kind": "code",
                    "lane": lane,
                    "prompt_count": len(WL.prompt_token_ids),
                    "baseline_output": 5 + lane,
                    "baseline_finish": "stop",
                    "candidate_output": 7 + lane,
                    "candidate_finish": "stop",
                    "finish_match": True,
                    "result": "token_divergence",
                    "first_divergent_index": 2 + lane,
                    "first_divergent_ordinal": 3 + lane,
                }
            )
    return {
        "schema": schema_name,
        "left": {"arm": left_arm, "kind": "code", "width": width, "temperature": temperature, "budget": budget},
        "right": {"arm": right_arm, "kind": "code", "width": width, "temperature": temperature, "budget": budget},
        "counts": {"identical": 0, "token_divergence": width, "length_divergence": 0, "finish_divergence": 0},
        "requests": requests,
    }


class FakeUnit:
    def __init__(self, profiles=None, error=None):
        self.profiles = profiles or {}
        self.error = error
        self.calls = []

    def arm_profile(self, arm):
        self.calls.append(arm)
        if self.error is not None:
            raise self.error
        if arm in self.profiles:
            return dict(self.profiles[arm])
        base = {"spec_enabled": "1", "spec_max_active": "3", "spec_multi_k": "4", "dspine2_k": None}
        if arm == "nospec":
            return dict(base, spec_enabled="0")
        if arm == "ref":
            return dict(base)
        if arm == "max8":
            return dict(base, spec_max_active="8")
        if arm.startswith("k"):
            return dict(base, spec_max_active="8", spec_multi_k=arm[1:], dspine2_k=arm[1:])
        raise KeyError(arm)


class BridgeCapabilityTests(unittest.TestCase):
    def setUp(self):
        self.bridge = Matched20Bridge(revision=dict(REV))

    def test_arm_mapping_and_profiles(self):
        self.assertEqual(ARM_TO_CONTROLLER, {"drafting_off": "nospec", "suffix_only": "ref", "learned_dspine2_b8": "k8"})
        self.assertEqual(self.bridge.controller_arm("drafting_off"), "nospec")
        self.assertEqual(self.bridge.controller_arm("suffix_only"), "ref")
        self.assertEqual(self.bridge.controller_arm("learned_dspine2_b8"), "k8")
        self.assertEqual(self.bridge.controller_arm("k4"), "k4")
        with self.assertRaises(ControllerInterfaceGap):
            self.bridge.controller_arm("unknown")
        profile = self.bridge.controller_profile("nospec")
        self.assertEqual(profile["spec_enabled"], "0")
        self.assertEqual(profile["spec_max_active"], "3")
        self.assertEqual(profile["spec_multi_k"], "4")
        self.assertIsNone(profile["dspine2_k"])

    def test_capabilities_and_interface_gaps(self):
        capabilities = self.bridge.capabilities()
        self.assertFalse(capabilities["raw_token_ids"])
        self.assertFalse(capabilities["step_metadata"])
        self.assertFalse(capabilities["positive_temp"])
        self.assertFalse(capabilities["draft_state_reset_recorded"])
        self.assertIn("external controller review gate open", capabilities["controller_review_status"])
        self.assertTrue(capabilities["single_toggle"]["drafting_off_vs_suffix_only"])
        self.assertFalse(capabilities["single_toggle"]["suffix_only_vs_learned_dspine2_b8"])
        codes = {gap["code"] for gap in capabilities["gaps"]}
        self.assertEqual(
            codes,
            {
                "raw_token_ids_unavailable",
                "step_metadata_unavailable",
                "positive_temp_unsupported",
                "positive_temp_probe_diagnostic_only",
                "single_toggle_violation_learned",
                "learned_arm_not_in_matched_contract",
                "draft_source_unavailable",
                "draft_state_reset_unrecorded",
                "timings_unavailable",
                "heldout_workload_binding_unverified",
            },
        )

    def test_single_toggle_analysis(self):
        compliant = self.bridge.single_toggle_analysis("drafting_off", "suffix_only")
        self.assertTrue(compliant["compliant"])
        self.assertEqual(compliant["changed"], ["spec_enabled"])
        self.assertEqual(compliant["toggled_setting"], "spec_enabled")
        learned = self.bridge.single_toggle_analysis("suffix_only", "learned_dspine2_b8")
        self.assertFalse(learned["compliant"])
        self.assertEqual(learned["changed"], ["dspine2_k", "spec_max_active", "spec_multi_k"])
        self.assertIsNone(learned["toggled_setting"])
        max8 = self.bridge.single_toggle_analysis("suffix_only", "max8")
        self.assertTrue(max8["compliant"])
        self.assertEqual(max8["toggled_setting"], "spec_max_active")
        with self.assertRaises(ControllerInterfaceGap):
            self.bridge.single_toggle_analysis("ref", "ref")

    def test_injected_unit_module_is_used(self):
        unit = FakeUnit(profiles={"ref": {"spec_enabled": "1", "spec_max_active": "3", "spec_multi_k": "4", "dspine2_k": None}, "nospec": {"spec_enabled": "0", "spec_max_active": "3", "spec_multi_k": "4", "dspine2_k": None}})
        bridge = Matched20Bridge(unit=unit, revision=dict(REV))
        self.assertTrue(bridge.single_toggle_analysis("drafting_off", "suffix_only")["compliant"])
        self.assertEqual(unit.calls, ["nospec", "ref"])
        broken = Matched20Bridge(unit=FakeUnit(error=RuntimeError("bad profile")), revision=dict(REV))
        with self.assertRaises(ControllerInterfaceGap) as ctx:
            broken.controller_profile("ref")
        self.assertEqual(ctx.exception.code, "arm_profile_failed")

    def test_invalid_construction_and_live_calls_fail_closed(self):
        with self.assertRaises(ValueError):
            Matched20Bridge(revision={"manifest_sha256": "a"})
        with self.assertRaises(ValueError):
            Matched20Bridge(revision=dict(REV), target="other")
        with self.assertRaises(ControllerInterfaceGap) as ctx:
            self.bridge.positive_temp_spec()
        self.assertEqual(ctx.exception.code, "positive_temp_unsupported")
        with self.assertRaises(ControllerInterfaceGap) as ctx:
            self.bridge.generate(object())
        self.assertEqual(ctx.exception.code, "live_controller_not_available")


class BridgeDegradeTests(unittest.TestCase):
    def setUp(self):
        self.bridge = Matched20Bridge(revision=dict(REV))

    def test_degrade_single_lane_is_valid_but_incomplete(self):
        summary = _summary("ref", "nospec", width=1)
        records = self.bridge.degrade_summary(summary, workload=WL, pair_id_prefix="F-coding_merge_spans-ref-nospec-0", pair_index=0)
        self.assertEqual(len(records), 1)
        record = records[0]
        schema.validate_record(record)
        self.assertEqual(record["schema_version"], "divergence-record/1")
        self.assertEqual(record["pair_id"], "F-coding_merge_spans-ref-nospec-0")
        self.assertEqual(record["target"], "spellbreak")
        self.assertEqual(record["record_type"], "matched_pair")
        self.assertEqual(record["controls"]["toggled_setting"], "spec_enabled")
        self.assertEqual(record["controls"]["arm_left"], "ref")
        self.assertEqual(record["controls"]["arm_right"], "nospec")
        self.assertEqual(record["controls"]["kind"], "code")
        self.assertEqual(record["controls"]["width"], 1)
        self.assertEqual(record["controls"]["budget"], WL.max_new_tokens)
        self.assertEqual(record["controls"]["temperature"], 0.0)
        self.assertEqual(record["controls"]["controller"]["matched_summary_sha256"], schema.sha256_json(summary))
        self.assertEqual(record["controls"]["controller"]["receipt_ref"], "unrecorded:hm-matched-v2-summary:" + schema.sha256_json(summary))
        self.assertEqual(record["controls"]["reset_evidence"]["per_step_draft_source_logged"], False)
        self.assertEqual(record["controls"]["draft_state_reset"], {"suffix_store": "not_reset", "template_history": "not_reset", "scope_key": "unrecorded:matched20-dev"})
        self.assertFalse(record["sides"]["A"]["raw_token_ids_retained"])
        self.assertIsNone(record["sides"]["A"]["tokens"])
        self.assertEqual(record["sides"]["A"]["label"], "ref")
        self.assertEqual(record["sides"]["A"]["tokens_committed"], 5)
        self.assertEqual(record["sides"]["B"]["tokens_committed"], 7)
        self.assertIsNone(record["comparison"]["greedy_exact_match"])
        self.assertIsNone(record["comparison"]["first_divergent_index"])
        self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
        self.assertEqual(record["comparison"]["result"], "length_divergence")
        self.assertIsNone(record["comparison"]["first_divergent_ordinal"])
        self.assertIsNone(record["comparison"]["positive_temp"])
        for item in ("keyed_divergence_index", "raw_token_ids", "step_logs", "draft_source", "reset_protocol_unconfirmed", "input_truncated"):
            self.assertIn(item, record["comparison"]["missing_evidence"])
        self.assertIn("raw_token_ids", record["extras"]["sides"]["A"]["missing_evidence"])
        bridge_extras = record["extras"]["controller_bridge"]
        self.assertEqual(bridge_extras["lane"], 0)
        self.assertEqual(bridge_extras["lane_count"], 1)
        self.assertEqual(len(bridge_extras["lanes"]), 1)
        keyed = bridge_extras["keyed_first_divergence"]
        self.assertEqual(keyed["first_divergent_index"], 2)
        self.assertEqual(keyed["result"], "token_divergence")
        self.assertEqual(bridge_extras["keyed_first_divergence_by_lane"][0]["first_divergent_index"], 2)
        self.assertEqual(bridge_extras["unknown_controls"]["reset_receipt_ref"], "unrecorded")
        self.assertEqual(bridge_extras["unknown_controls"]["cache_state"], "unrecorded")
        self.assertEqual(bridge_extras["unknown_controls"]["draft_state_reset"], "unrecorded")
        self.assertIn("external controller review gate open", bridge_extras["controller_review_status"])
        self.assertEqual(record["extras"]["identity"]["controller"], "matched20-dev")
        self.assertTrue(record["comparison"]["termination_mismatch"])

    def test_keyed_identical_summary_cannot_claim_parity(self):
        summary = _summary(
            "ref",
            "nospec",
            width=1,
            requests=[
                {
                    "kind": "code",
                    "lane": 0,
                    "prompt_count": len(WL.prompt_token_ids),
                    "baseline_output": 5,
                    "baseline_finish": "stop",
                    "candidate_output": 5,
                    "candidate_finish": "stop",
                    "finish_match": True,
                    "result": "identical",
                    "first_divergent_index": None,
                    "first_divergent_ordinal": None,
                }
            ],
        )
        record = self.bridge.degrade_summary(summary, workload=WL, pair_id_prefix="F-coding_merge_spans-ref-nospec-1", pair_index=1)[0]
        schema.validate_record(record)
        self.assertIsNone(record["comparison"]["greedy_exact_match"])
        self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
        self.assertIn("raw_token_ids", record["comparison"]["missing_evidence"])
        self.assertIsNone(record["extras"]["controller_bridge"]["keyed_first_divergence"]["first_divergent_index"])
        self.assertIsNone(record["comparison"]["result"])
        self.assertFalse(record["comparison"]["termination_mismatch"])

    def test_multi_lane_summary_groups_lanes_under_one_invocation(self):
        summary = _summary("ref", "max8", width=4)
        records = self.bridge.degrade_summary(summary, workload=WL, pair_id_prefix="F-coding_merge_spans-ref-max8-2", pair_index=2, artifact_path="controller/summary.json")
        self.assertEqual(len(records), 1)
        record = records[0]
        schema.validate_record(record)
        self.assertEqual(record["pair_id"], "F-coding_merge_spans-ref-max8-2")
        self.assertEqual(record["controls"]["width"], 4)
        self.assertEqual(record["controls"]["toggled_setting"], "spec_max_active")
        self.assertEqual(record["controls"]["arm_left"], "ref")
        self.assertEqual(record["controls"]["arm_right"], "max8")
        self.assertEqual(record["sides"]["A"]["artifact_path"], "controller/summary.json")
        self.assertEqual(record["sides"]["A"]["artifact_sha256"], schema.sha256_json(summary))
        bridge_extras = record["extras"]["controller_bridge"]
        self.assertEqual(bridge_extras["lane_count"], 4)
        self.assertIsNone(bridge_extras["lane"])
        self.assertIsNone(bridge_extras["keyed_first_divergence"])
        self.assertEqual([lane["lane"] for lane in bridge_extras["lanes"]], [0, 1, 2, 3])
        self.assertEqual(len(bridge_extras["keyed_first_divergence_by_lane"]), 4)
        self.assertEqual(bridge_extras["aggregate"]["result"], "length_divergence")
        self.assertEqual(bridge_extras["aggregate"]["baseline_tokens_committed_sum"], 5 + 6 + 7 + 8)
        self.assertEqual(record["sides"]["A"]["tokens_committed"], 5 + 6 + 7 + 8)
        width8 = self.bridge.degrade_summary(_summary("ref", "max8", width=8), workload=WL, pair_id_prefix="F-x-w8-0", pair_index=0)
        self.assertEqual(len(width8), 1)
        schema.validate_record(width8[0])
        self.assertEqual(width8[0]["extras"]["controller_bridge"]["lane_count"], 8)
        self.assertEqual(len(width8[0]["extras"]["controller_bridge"]["lanes"]), 8)

    def test_nemochonk_target_is_recorded(self):
        bridge = Matched20Bridge(revision=dict(REV), target="nemochonk")
        record = bridge.degrade_summary(_summary(), workload=WL, pair_id_prefix="F-coding_merge_spans-nemo-0", pair_index=0, synthetic=True)[0]
        schema.validate_record(record)
        self.assertEqual(record["target"], "nemochonk")
        self.assertEqual(record["record_type"], "host_fixture")
        self.assertEqual(record["comparison"]["parity_verdict"], "not_run")

    def test_interface_gaps_are_raised_not_hidden(self):
        def rejected(summary, **kwargs):
            with self.assertRaises(ControllerInterfaceGap) as ctx:
                self.bridge.degrade_summary(summary, workload=WL, pair_id_prefix="F-x-reject-0", pair_index=0, **kwargs)
            return ctx.exception.code

        self.assertEqual(rejected(_summary("nospec", "ref", width=1)), "unsupported_matched_arm_pair")
        self.assertEqual(rejected(_summary("ref", "k8", width=1)), "unsupported_matched_arm_pair")
        self.assertEqual(rejected(_summary("ref", "k8", width=4)), "unsupported_matched_arm_pair")
        self.assertEqual(rejected(_summary("ref", "max8", width=1)), "unsupported_matched_arm_pair")
        self.assertEqual(rejected(_summary("nospec", "ref", width=4)), "unsupported_matched_arm_pair")
        self.assertEqual(rejected(_summary("ref", "nospec", width=2)), "unsupported_width")
        self.assertEqual(rejected(_summary("ref", "ref", width=1)), "unsupported_matched_arm_pair")
        bad_right = _summary("ref", "nospec", width=1)
        bad_right["right"]["temperature"] = 0.7
        self.assertEqual(rejected(bad_right), "positive_temp_unsupported")
        bad_left = _summary("ref", "nospec", width=1)
        bad_left["left"]["temperature"] = 0.7
        self.assertEqual(rejected(bad_left), "positive_temp_unsupported")
        bad_shape = _summary("ref", "nospec", width=1)
        bad_shape["left"]["width"] = None
        self.assertEqual(rejected(bad_shape), "malformed_summary")
        duplicate = _summary("ref", "nospec", width=1)
        duplicate["requests"].append(dict(duplicate["requests"][0]))
        self.assertEqual(rejected(duplicate), "lane_coverage_invalid")
        missing = _summary("ref", "nospec", width=1)
        missing["requests"][0]["lane"] = 1
        self.assertEqual(rejected(missing), "lane_coverage_invalid")
        duplicate4 = _summary("ref", "max8", width=4)
        duplicate4["requests"][1]["lane"] = 0
        self.assertEqual(rejected(duplicate4), "lane_coverage_invalid")
        missing4 = _summary("ref", "max8", width=4)
        missing4["requests"] = missing4["requests"][:3]
        self.assertEqual(rejected(missing4), "lane_coverage_invalid")
        self.assertEqual(rejected(_summary(budget=WL.max_new_tokens + 1)), "budget_mismatch")
        bad_count = _summary(
            requests=[
                {
                    "kind": "code",
                    "lane": 0,
                    "prompt_count": len(WL.prompt_token_ids) - 1,
                    "baseline_output": 5,
                    "baseline_finish": "stop",
                    "candidate_output": 7,
                    "candidate_finish": "stop",
                    "finish_match": True,
                    "result": "token_divergence",
                    "first_divergent_index": 2,
                    "first_divergent_ordinal": 3,
                }
            ]
        )
        self.assertEqual(rejected(bad_count), "prompt_count_mismatch")
        self.assertEqual(rejected(_summary(temperature=0.7)), "positive_temp_unsupported")
        self.assertEqual(rejected(_summary(schema_name="other")), "unsupported_summary_schema")
        self.assertEqual(rejected({"schema": "hm-matched-v2"}), "malformed_summary")

    def test_unmapped_finish_reason_is_flagged(self):
        summary = _summary(
            "ref",
            "nospec",
            requests=[
                {
                    "kind": "code",
                    "lane": 0,
                    "prompt_count": len(WL.prompt_token_ids),
                    "baseline_output": 5,
                    "baseline_finish": "mystery",
                    "candidate_output": 7,
                    "candidate_finish": "length",
                    "finish_match": False,
                    "result": "token_divergence",
                    "first_divergent_index": 2,
                    "first_divergent_ordinal": 3,
                }
            ],
        )
        record = self.bridge.degrade_summary(summary, workload=WL, pair_id_prefix="F-x-f-0", pair_index=0)[0]
        schema.validate_record(record)
        self.assertEqual(record["sides"]["A"]["stop_reason"], "error")
        self.assertEqual(record["sides"]["B"]["stop_reason"], "max_tokens")
        self.assertTrue(record["sides"]["B"]["truncated"])
        self.assertEqual(record["comparison"]["result"], "finish_divergence")
        self.assertTrue(record["comparison"]["termination_mismatch"])
        self.assertIn("finish_reason_unmapped", record["extras"]["sides"]["A"]["missing_evidence"])
        self.assertTrue(record["extras"]["controller_bridge"]["lanes"][0]["baseline_finish_unmapped"])
        self.assertIn("stop_reason_A_error", record["comparison"]["missing_evidence"])


if __name__ == "__main__":
    unittest.main()
