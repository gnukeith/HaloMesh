import copy
import json
import unittest

from matched_harness import schema
from test_helpers import make_controls, make_record, make_side, make_step


class SchemaTests(unittest.TestCase):
    def test_valid_greedy_record_validates_and_digest_is_stable(self):
        record = make_record()
        schema.validate_record(record)
        digest = schema.sha256_json(record)
        self.assertEqual(digest, schema.sha256_json(copy.deepcopy(record)))
        self.assertEqual(record["schema_version"], "divergence-record/1")
        self.assertEqual(record["target"], "spellbreak")
        self.assertEqual(record["track"], "F")
        self.assertEqual(record["author_thread"], "HALO-12")

    def test_top_level_fields_and_enums(self):
        record = make_record()
        for track in ("A", "B", "C", "E", "F"):
            record["track"] = track
            schema.validate_record(record)
        record["track"] = "D"
        with self.assertRaises(schema.RecordError):
            schema.validate_record(record)
        record = make_record(synthetic=True)
        for target in ("spellbreak", "nemochonk"):
            record["target"] = target
            schema.validate_record(record)
        record["target"] = "other"
        with self.assertRaises(schema.RecordError):
            schema.validate_record(record)
        record = make_record()
        del record["target"]
        with self.assertRaises(schema.RecordError):
            schema.validate_record(record)
        record = make_record()
        record["extra"] = 1
        with self.assertRaises(schema.RecordError):
            schema.validate_record(record)

    def test_single_toggle_requires_exactly_one_changed_selector(self):
        record = make_record()
        record["controls"]["mode_selectors"]["B"]["spec_max_active"] = 8
        with self.assertRaises(schema.RecordError):
            schema.validate_record(record)
        record = make_record()
        record["controls"]["mode_selectors"]["B"]["spec_enabled"] = 0
        with self.assertRaises(schema.RecordError):
            schema.validate_record(record)

    def test_missing_raw_token_ids_contract(self):
        side_a = make_side(raw_retained=False, tokens=None, tokens_committed=0)
        side_b = make_side(label="suffix_only", run_id="run-b", raw_retained=False, tokens=None, tokens_committed=0)
        record = make_record(side_a=side_a, side_b=side_b)
        schema.validate_record(record)
        self.assertIsNone(record["comparison"]["greedy_exact_match"])
        self.assertIsNone(record["comparison"]["first_divergent_index"])
        self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
        self.assertIn("raw_token_ids", record["comparison"]["missing_evidence"])
        broken = copy.deepcopy(record)
        broken["comparison"]["greedy_exact_match"] = True
        with self.assertRaises(schema.RecordError):
            schema.validate_record(broken)
        broken = copy.deepcopy(record)
        broken["comparison"]["parity_verdict"] = "established"
        with self.assertRaises(schema.RecordError):
            schema.validate_record(broken)
        broken = copy.deepcopy(record)
        broken["comparison"]["first_divergent_index"] = 0
        with self.assertRaises(schema.RecordError):
            schema.validate_record(broken)
        broken = copy.deepcopy(record)
        broken["comparison"]["missing_evidence"] = []
        with self.assertRaises(schema.RecordError):
            schema.validate_record(broken)

    def test_step_fields_strict_and_rev_0334_fields(self):
        step = make_step()
        side_a = make_side(steps=[step], steps_instrumented=True)
        record = make_record(side_a=side_a)
        schema.validate_record(record)
        for missing_field in (
            "verify_row_count",
            "verify_count",
            "rejected_count",
            "journal_restore_count",
            "draft_source",
            "suffix_store_hits",
            "kernel_path",
        ):
            bad_step = dict(step)
            del bad_step[missing_field]
            bad_side = make_side(steps=[bad_step], steps_instrumented=True)
            with self.assertRaises(schema.RecordError):
                make_record(side_a=bad_side)
        bad_step = dict(step, draft_source="suffix_only")
        with self.assertRaises(schema.RecordError):
            make_record(side_a=make_side(steps=[bad_step], steps_instrumented=True))
        bad_step = dict(step, suffix_store_hits=-1)
        with self.assertRaises(schema.RecordError):
            make_record(side_a=make_side(steps=[bad_step], steps_instrumented=True))
        bad_step = dict(step, kernel_path={"gemm": "gemv", "small_gemm": "waves", "moe": "grouped"})
        with self.assertRaises(schema.RecordError):
            make_record(side_a=make_side(steps=[bad_step], steps_instrumented=True))
        bad_step = dict(step, kernel_path={"gemm": "gemv", "small_gemm": "waves", "moe": "grouped", "attention": ""})
        with self.assertRaises(schema.RecordError):
            make_record(side_a=make_side(steps=[bad_step], steps_instrumented=True))

    def test_draft_source_enum_matches_rev_0545(self):
        self.assertEqual(
            schema.DRAFT_SOURCES,
            ("none", "template", "suffix_store", "native_ngram", "learned", "mixed", "unknown"),
        )
        self.assertEqual(schema.SCHEMA_DOC_REVISION, "2026-12-31T05:45Z")
        step = make_step(draft_source="native_ngram")
        record = make_record(side_a=make_side(steps=[step], steps_instrumented=True))
        schema.validate_record(record)
        self.assertIn("unknown", schema.DRAFT_SOURCES)

    def test_controls_draft_state_reset_mandatory(self):
        record = make_record()
        schema.validate_record(record)
        for bad_reset in (
            {"suffix_store": "cleared", "template_history": "reset"},
            {"suffix_store": "cleared", "template_history": "reset", "scope_key": ""},
            {"suffix_store": "reset", "template_history": "reset", "scope_key": "s"},
            {"suffix_store": "cleared", "template_history": "cleared", "scope_key": "s"},
            {"suffix_store": "cleared", "template_history": "reset", "scope_key": "s", "extra": 1},
        ):
            controls = make_controls(reset=bad_reset)
            with self.assertRaises(schema.RecordError):
                make_record(controls=controls)
        for good_reset in (
            {"suffix_store": "empty", "template_history": "reset", "scope_key": "s"},
            {"suffix_store": "cleared", "template_history": "pinned", "scope_key": "scope"},
        ):
            record = make_record(controls=make_controls(reset=good_reset))
            schema.validate_record(record)
        with self.assertRaises(schema.RecordError):
            make_record(
                controls=make_controls(
                    reset={"suffix_store": "not_reset", "template_history": "not_reset", "scope_key": "unrecorded"}
                )
            )

    def test_side_field_strictness(self):
        side = make_side()
        record = make_record(side_a=side)
        schema.validate_record(record)
        extra = dict(side, extra="x")
        with self.assertRaises(schema.RecordError):
            make_record(side_a=extra)
        missing = dict(side)
        del missing["first_visible_ms"]
        with self.assertRaises(schema.RecordError):
            make_record(side_a=missing)
        bad = dict(side, raw_token_ids_retained=False, tokens=[1, 2])
        with self.assertRaises(schema.RecordError):
            make_record(side_a=bad)
        bad = dict(side, tokens_committed=99)
        mismatch_record = make_record(side_a=bad)
        self.assertEqual(mismatch_record["sides"]["A"]["tokens_committed"], 99)
        self.assertIn("tokens_committed_mismatch", mismatch_record["comparison"]["missing_evidence"])
        self.assertEqual(mismatch_record["comparison"]["parity_verdict"], "incomplete")
        established = copy.deepcopy(mismatch_record)
        established["comparison"]["parity_verdict"] = "established"
        with self.assertRaises(schema.RecordError):
            schema.validate_record(established)
        bad = dict(side, steps_instrumented=True, steps=None)
        with self.assertRaises(schema.RecordError):
            make_record(side_a=bad)
        bad = dict(side, steps_instrumented=False, steps=[make_step()])
        with self.assertRaises(schema.RecordError):
            make_record(side_a=bad)
        bad = dict(side, stop_reason="stop")
        with self.assertRaises(schema.RecordError):
            make_record(side_a=bad)
        bad = dict(side, sampling={"mode": "greedy", "temperature": 0.7, "top_p": 1, "seed": 0, "sampler": "g"})
        with self.assertRaises(schema.RecordError):
            make_record(side_a=bad)
        bad = dict(side, sampling={"mode": "positive_temp", "temperature": 0, "top_p": 1, "seed": 0, "sampler": "p"})
        with self.assertRaises(schema.RecordError):
            make_record(side_a=bad)
        for field in ("prompt_tokens_consumed", "truncated_input", "answer_key_match"):
            missing = dict(side)
            del missing[field]
            with self.assertRaises(schema.RecordError):
                make_record(side_a=missing)
        bad = dict(side, answer_key_match="yes")
        with self.assertRaises(schema.RecordError):
            make_record(side_a=bad)
        bad = dict(side, prompt_tokens_consumed=1, truncated_input=False)
        with self.assertRaises(schema.RecordError):
            make_record(side_a=bad)
        truncated = dict(side, prompt_tokens_consumed=1, truncated_input=True)
        record = make_record(side_a=truncated)
        self.assertIn("input_truncated", record["comparison"]["missing_evidence"])
        self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
        broken = copy.deepcopy(record)
        broken["comparison"]["missing_evidence"] = [item for item in broken["comparison"]["missing_evidence"] if item != "input_truncated"]
        with self.assertRaises(schema.RecordError):
            schema.validate_record(broken)
        broken = copy.deepcopy(record)
        broken["comparison"]["parity_verdict"] = "established"
        with self.assertRaises(schema.RecordError):
            schema.validate_record(broken)

    def test_cache_state_validation(self):
        good = {"prefix_cache": "cold", "warm_prefix_tokens": 0, "cold_evidence": "fresh cache; 0 cached"}
        schema.validate_cache_state(good)
        schema.validate_cache_state({"prefix_cache": "warm_prefix_hit", "warm_prefix_tokens": 5, "cold_evidence": ""})
        for bad in (
            {"prefix_cache": "cold", "warm_prefix_tokens": 5, "cold_evidence": "x"},
            {"prefix_cache": "cold", "warm_prefix_tokens": 0, "cold_evidence": ""},
            {"prefix_cache": "warm_prefix_hit", "warm_prefix_tokens": 0, "cold_evidence": ""},
            {"prefix_cache": "warm", "warm_prefix_tokens": 1, "cold_evidence": ""},
            {"prefix_cache": "cold", "warm_prefix_tokens": 0},
            {"prefix_cache": "cold", "warm_prefix_tokens": 0, "cold_evidence": "x", "extra": 1},
        ):
            with self.assertRaises(schema.RecordError):
                schema.validate_cache_state(bad)
        schema.validate_cache_state(good, "prefill_cold")
        schema.validate_cache_state(good, "coding")
        with self.assertRaises(schema.RecordError):
            schema.validate_cache_state(good, "tool_return_warm")
        warm_state = {"prefix_cache": "warm_prefix_hit", "warm_prefix_tokens": 5, "cold_evidence": ""}
        schema.validate_cache_state(warm_state, "tool_return_warm")
        with self.assertRaises(schema.RecordError):
            schema.validate_cache_state(warm_state, "prefill_cold")
        controls = make_controls(cache_state={"prefix_cache": "warm_prefix_hit", "warm_prefix_tokens": 5, "cold_evidence": ""})
        record = make_record(controls=controls)
        schema.validate_record(record)
        bad_controls = make_controls(cache_state={"prefix_cache": "cold", "warm_prefix_tokens": 1, "cold_evidence": "x"})
        with self.assertRaises(schema.RecordError):
            make_record(controls=bad_controls)

    def test_workload_inline_and_file_backed_validation(self):
        record = make_record()
        workload = record["workload"]
        self.assertEqual(workload["prompt_token_count"], len(workload["prompt_token_ids"]))
        self.assertIsNone(workload["prompt_token_ids_file"])
        self.assertIsNone(workload["prompt_token_ids_file_sha256"])
        bad = copy.deepcopy(record)
        bad["workload"]["prompt_token_count"] = 1
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)
        bad = copy.deepcopy(record)
        bad["workload"]["prompt_sha256"] = "0" * 64
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)
        bad = copy.deepcopy(record)
        bad["workload"]["prompt_token_ids_file"] = "workloads/x.json"
        bad["workload"]["prompt_token_ids_file_sha256"] = "f" * 64
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)
        file_backed = copy.deepcopy(record)
        file_backed["workload"]["prompt_token_ids"] = None
        file_backed["workload"]["prompt_token_ids_file"] = "workloads/x.json"
        file_backed["workload"]["prompt_token_ids_file_sha256"] = "f" * 64
        file_backed["sides"]["A"]["prompt_tokens_consumed"] = file_backed["workload"]["prompt_token_count"]
        file_backed["sides"]["B"]["prompt_tokens_consumed"] = file_backed["workload"]["prompt_token_count"]
        schema.validate_record(file_backed)
        bad = copy.deepcopy(file_backed)
        bad["workload"]["prompt_token_ids_file_sha256"] = None
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)
        bad = copy.deepcopy(file_backed)
        bad["workload"]["prompt_token_ids_file"] = ""
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)

    def test_termination_mismatch_rules(self):
        side_a = make_side(tokens=(11, 12), stop_reason="eos")
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=(11, 12), stop_reason="max_tokens", truncated=True)
        record = make_record(side_a=side_a, side_b=side_b)
        self.assertTrue(record["comparison"]["termination_mismatch"])
        self.assertIsNone(record["comparison"]["first_divergent_index"])
        self.assertEqual(record["comparison"]["parity_verdict"], "failed")
        broken = copy.deepcopy(record)
        broken["comparison"]["first_divergent_index"] = 0
        with self.assertRaises(schema.RecordError):
            schema.validate_record(broken)

    def test_positive_temp_established_requires_equivalence_details(self):
        side_a = make_side(sampling={"mode": "positive_temp", "temperature": 0.7, "top_p": 0.95, "seed": 1, "sampler": "cat"})
        side_b = make_side(
            label="suffix_only",
            run_id="run-b",
            sampling={"mode": "positive_temp", "temperature": 0.7, "top_p": 0.95, "seed": 1, "sampler": "cat"},
        )
        spec = {
            "test_id": "t",
            "n_samples": 4,
            "seed": 1,
            "statistic": "tv",
            "threshold": "alpha=0.01",
            "verdict": "pass",
        }
        extras = {
            "positive_temp_details": {"equivalence_established": True, "statistical_evidence_only": False},
        }
        record = make_record(side_a=side_a, side_b=side_b, sampling_mode="positive_temp")
        record["comparison"]["positive_temp"] = spec
        record["comparison"]["parity_verdict"] = "not_run"
        record["extras"].update(extras)
        record["extras"]["positive_temp_details"] = {"equivalence_established": False, "diagnostic_only": True}
        schema.validate_record(record)
        for forbidden in ("established", "failed"):
            record["comparison"]["parity_verdict"] = forbidden
            with self.assertRaises(schema.RecordError):
                schema.validate_record(record)
        record["comparison"]["parity_verdict"] = "not_run"
        record["extras"]["positive_temp_details"]["diagnostic_only"] = False
        with self.assertRaises(schema.RecordError):
            schema.validate_record(record)
        record["extras"]["positive_temp_details"] = {"equivalence_established": True, "diagnostic_only": True}
        with self.assertRaises(schema.RecordError):
            schema.validate_record(record)

    def test_rev_0413_host_fixture_revision_and_step_meta(self):
        record = make_record(synthetic=True)
        schema.validate_record(record)
        self.assertEqual(record["record_type"], "host_fixture")
        self.assertIsNone(record["comparison"]["positive_temp"])
        self.assertEqual(record["comparison"]["parity_verdict"], "not_run")
        bad = copy.deepcopy(record)
        bad["controls"]["revision"]["manifest_sha256"] = "a" * 64
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)
        bad = copy.deepcopy(record)
        bad["extras"]["fixture_model"] = False
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)
        bad = copy.deepcopy(record)
        bad["extras"]["timing_measured"] = True
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)
        bad = copy.deepcopy(record)
        bad["comparison"]["parity_verdict"] = "established"
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)
        bad = copy.deepcopy(record)
        bad["comparison"]["result"] = "identical"
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)
        bad = copy.deepcopy(record)
        bad["comparison"]["positive_temp"] = {
            "test_id": "t",
            "n_samples": 1,
            "seed": 0,
            "statistic": "tv",
            "threshold": "x",
            "verdict": "not_run",
        }
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)

    def test_rev_0413_revision_typing_and_missing_raw_results(self):
        record = make_record()
        schema.validate_record(record)
        bad = copy.deepcopy(record)
        bad["controls"]["revision"]["runtime_git_tree_id"] = "a" * 64
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)
        good = copy.deepcopy(record)
        good["controls"]["revision"]["runtime_commit"] = "f" * 40
        schema.validate_record(good)
        unknown = copy.deepcopy(record)
        unknown["controls"]["revision"]["base_pin_type"] = "unknown"
        unknown["controls"]["revision"]["base_pin"] = None
        schema.validate_record(unknown)
        no_tree = copy.deepcopy(record)
        no_tree["controls"]["revision"]["runtime_tree_sha256"] = None
        with self.assertRaises(schema.RecordError):
            schema.validate_record(no_tree)
        no_tree["comparison"]["missing_evidence"].append("runtime_tree_sha256")
        schema.validate_record(no_tree)
        side_a = make_side(raw_retained=False, tokens=None, tokens_committed=2)
        side_b = make_side(label="suffix_only", run_id="run-b", raw_retained=False, tokens=None, tokens_committed=3)
        missing = make_record(side_a=side_a, side_b=side_b)
        schema.validate_record(missing)
        self.assertIsNone(missing["comparison"]["result"])
        for forbidden in ("identical", "token_divergence"):
            bad = copy.deepcopy(missing)
            bad["comparison"]["result"] = forbidden
            with self.assertRaises(schema.RecordError):
                schema.validate_record(bad)
        for allowed in ("length_divergence", "finish_divergence"):
            good = copy.deepcopy(missing)
            good["comparison"]["result"] = allowed
            schema.validate_record(good)

    def test_rev_0413_step_meta_alignment(self):
        step = make_step()
        side_a = make_side(steps=[step], steps_instrumented=True, artifact_path="artifacts/a.json")
        side_b = make_side(label="suffix_only", run_id="run-b", steps=[step], steps_instrumented=True, artifact_path="artifacts/b.json")
        instrumentation = {"draft_source_by_step": [{"step": 0, "draft_source": "suffix_store", "suffix_store_hits": 2}]}
        record = make_record(
            side_a=side_a,
            side_b=side_b,
            instrumentation_a=instrumentation,
            instrumentation_b=instrumentation,
        )
        schema.validate_record(record)
        good = copy.deepcopy(record)
        good["extras"]["step_meta"] = {"step_kind": ["draft_verify_commit"], "timing_measured": [False]}
        schema.validate_record(good)
        nested = copy.deepcopy(record)
        nested["extras"]["step_meta"] = {"A": {"step_kind": ["draft_verify_commit"]}, "B": {"step_kind": ["draft_verify_commit"]}}
        schema.validate_record(nested)
        bad = copy.deepcopy(record)
        bad["extras"]["step_meta"] = {"step_kind": ["a", "b"]}
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)
        no_steps = make_record()
        no_steps["extras"]["step_meta"] = {"step_kind": []}
        with self.assertRaises(schema.RecordError):
            schema.validate_record(no_steps)

    def test_token_id_validation_and_hashing(self):
        self.assertEqual(schema.sha256_token_ids([1, 2, 3]), schema.sha256_token_ids([1, 2, 3]))
        self.assertNotEqual(schema.sha256_token_ids([1, 2, 3]), schema.sha256_token_ids([1, 2, 4]))
        for bad in ([-1], [1.5], [True], ["1"], [1 << 63]):
            with self.assertRaises(schema.RecordError):
                schema.validate_token_ids(bad)
        schema.validate_token_ids([0, (1 << 63) - 1])

    def test_export_json_schema_mirrors_rev_0336(self):
        exported = schema.export_json_schema()
        json.dumps(exported)
        self.assertEqual(exported["$schema"], "https://json-schema.org/draft/2020-12/schema")
        required_top = exported["required"]
        for field in ("schema_version", "pair_id", "track", "target", "author_thread", "workload", "controls", "sides", "comparison", "extras"):
            self.assertIn(field, required_top)
        self.assertEqual(exported["properties"]["target"]["enum"], ["spellbreak", "nemochonk"])
        self.assertEqual(exported["properties"]["track"]["enum"], ["A", "B", "C", "E", "F"])
        controls_required = exported["properties"]["controls"]["required"]
        self.assertIn("draft_state_reset", controls_required)
        self.assertIn("cache_state", controls_required)
        reset_schema = exported["properties"]["controls"]["properties"]["draft_state_reset"]
        self.assertEqual(reset_schema["required"], ["suffix_store", "template_history", "scope_key"])
        cache_schema = exported["properties"]["controls"]["properties"]["cache_state"]
        self.assertEqual(cache_schema["required"], ["prefix_cache", "warm_prefix_tokens", "cold_evidence"])
        self.assertEqual(cache_schema["properties"]["prefix_cache"]["enum"], ["cold", "warm_prefix_hit"])
        workload_required = exported["properties"]["workload"]["required"]
        for field in ("prompt_token_count", "prompt_token_ids_file", "prompt_token_ids_file_sha256"):
            self.assertIn(field, workload_required)
        self.assertEqual(
            exported["properties"]["workload"]["properties"]["kind"]["enum"],
            ["coding", "edits", "prose", "prefill_cold", "tool_return_warm"],
        )
        side_required = exported["properties"]["sides"]["properties"]["A"]["required"]
        for field in ("prompt_tokens_consumed", "truncated_input", "answer_key_match"):
            self.assertIn(field, side_required)
        step_required = exported["properties"]["sides"]["properties"]["A"]["properties"]["steps"]["oneOf"][0]["items"]["required"]
        for field in schema.STEP_FIELDS:
            self.assertIn(field, step_required)
        step_props = exported["properties"]["sides"]["properties"]["A"]["properties"]["steps"]["oneOf"][0]["items"]["properties"]
        self.assertEqual(step_props["draft_source"]["enum"], list(schema.DRAFT_SOURCES))
        self.assertEqual(
            sorted(step_props["kernel_path"]["required"]),
            sorted(schema.KERNEL_PATH_KEYS),
        )
        self.assertEqual(schema.SCHEMA_DOC_REVISION, "2026-12-31T05:45Z")
        revision_schema = exported["properties"]["controls"]["properties"]["revision"]
        self.assertEqual(revision_schema["required"], list(schema.REVISION_FIELDS))
        self.assertIn("runtime_git_tree_id", revision_schema["properties"])
        self.assertIn("base_pin_type", revision_schema["properties"])
        self.assertIn("host_fixture", exported["properties"]["record_type"]["enum"])
        controls_required = exported["properties"]["controls"]["required"]
        for field in ("arm_left", "arm_right", "kind", "width", "budget", "temperature", "controller", "reset_evidence"):
            self.assertIn(field, controls_required)
        comparison_required = exported["properties"]["comparison"]["required"]
        for field in ("first_divergent_ordinal", "result"):
            self.assertIn(field, comparison_required)
        self.assertIn("record_type", required_top)
        self.assertIn("matched_pair", exported["properties"]["record_type"]["enum"])
        self.assertIn("positive_temp_probe", exported["properties"]["record_type"]["enum"])


class SchemaSemanticBindingTests(unittest.TestCase):
    def _reject(self, record):
        with self.assertRaises(schema.RecordError):
            schema.validate_record(record)

    def test_established_contradictions_are_rejected(self):
        base = make_record()
        schema.validate_record(base)
        self.assertEqual(base["comparison"]["parity_verdict"], "established")
        mutated = copy.deepcopy(base)
        mutated["sides"]["B"]["tokens"][1] = 99
        self._reject(mutated)
        mutated = copy.deepcopy(base)
        mutated["sides"]["B"]["stop_reason"] = "error"
        mutated["comparison"]["missing_evidence"].append("stop_reason_B_error")
        self._reject(mutated)
        mutated = copy.deepcopy(base)
        mutated["comparison"].update(
            {
                "greedy_exact_match": False,
                "first_divergent_index": 1,
                "first_divergent_ordinal": 2,
                "result": "token_divergence",
                "termination_mismatch": False,
                "divergence": {
                    "index": 1,
                    "token_A": 11,
                    "token_B": 99,
                    "class": "undetermined",
                    "confidence": "unverified",
                    "evidence": {},
                },
            }
        )
        self._reject(mutated)
        mutated = copy.deepcopy(base)
        mutated["comparison"].update(
            {
                "greedy_exact_match": False,
                "first_divergent_index": None,
                "first_divergent_ordinal": None,
                "result": "finish_divergence",
                "termination_mismatch": True,
                "divergence": {
                    "index": None,
                    "token_A": None,
                    "token_B": None,
                    "class": "undetermined",
                    "confidence": "unverified",
                    "evidence": {},
                },
            }
        )
        self._reject(mutated)
        mutated = copy.deepcopy(base)
        mutated["sides"]["B"].update({"raw_token_ids_retained": False, "tokens": None, "tokens_committed": 0})
        mutated["comparison"]["missing_evidence"].append("raw_token_ids")
        self._reject(mutated)
        mutated = copy.deepcopy(base)
        mutated["sides"]["B"]["tokens_committed"] = 99
        self._reject(mutated)
        mutated = copy.deepcopy(base)
        mutated["sides"]["B"].update({"stop_reason": "max_tokens", "truncated": True})
        self._reject(mutated)
        mutated = copy.deepcopy(base)
        mutated["comparison"]["greedy_exact_match"] = False
        self._reject(mutated)

    def test_divergence_ordinal_and_count_conflicts_are_rejected(self):
        token_a = make_side(tokens=(11, 99, 13))
        token_b = make_side(label="suffix_only", run_id="run-b", tokens=(11, 12, 13))
        record = make_record(side_a=token_a, side_b=token_b)
        schema.validate_record(record)
        self.assertEqual(record["comparison"]["first_divergent_index"], 1)
        self.assertEqual(record["comparison"]["first_divergent_ordinal"], 2)
        self.assertEqual(record["comparison"]["result"], "token_divergence")
        for field, value in (
            ("first_divergent_ordinal", 3),
            ("first_divergent_ordinal", None),
            ("first_divergent_index", 0),
            ("result", "length_divergence"),
        ):
            bad = copy.deepcopy(record)
            bad["comparison"][field] = value
            self._reject(bad)
        bad = copy.deepcopy(record)
        bad["comparison"]["divergence"]["token_A"] = 12
        self._reject(bad)
        bad = copy.deepcopy(record)
        bad["comparison"]["divergence"]["index"] = 0
        self._reject(bad)

        short_a = make_side(tokens=(11, 12), stop_reason="eos")
        long_b = make_side(label="suffix_only", run_id="run-b", tokens=(11, 12, 13), stop_reason="eos")
        length = make_record(side_a=short_a, side_b=long_b)
        schema.validate_record(length)
        self.assertEqual(length["comparison"]["result"], "length_divergence")
        self.assertEqual(length["comparison"]["first_divergent_index"], 2)
        self.assertIsNone(length["comparison"]["first_divergent_ordinal"])
        bad = copy.deepcopy(length)
        bad["comparison"]["first_divergent_ordinal"] = 3
        self._reject(bad)
        bad = copy.deepcopy(length)
        bad["comparison"]["result"] = "token_divergence"
        self._reject(bad)
        bad = copy.deepcopy(length)
        bad["comparison"]["divergence"]["token_A"] = 11
        self._reject(bad)
        bad = copy.deepcopy(length)
        bad["sides"]["A"]["tokens_committed"] = 3
        self._reject(bad)

    def test_extras_synthetic_bypass_is_forbidden_outside_host_fixture(self):
        record = make_record()
        record["extras"]["synthetic"] = True
        self._reject(record)
        record = make_record()
        record["target"] = "nemochonk"
        record["extras"]["synthetic"] = True
        record["extras"]["identity"] = {}
        record["controls"]["controller"]["matched_summary_sha256"] = None
        self._reject(record)
        from matched_harness import parity

        spec = parity.pre_register_positive_temp("pt-schema", 4, 1, permutations=10, bootstrap=10)
        pt_side = {"mode": "positive_temp", "temperature": 0.7, "top_p": 0.95, "seed": 1, "sampler": "cat"}
        probe = make_record(
            side_a=make_side(sampling=pt_side),
            side_b=make_side(label="suffix_only", run_id="run-b", sampling=pt_side),
            sampling_mode="positive_temp",
            positive_temp_spec=spec,
            positive_temp_samples={"A": [1, 1, 2, 2], "B": [1, 1, 2, 2]},
        )
        schema.validate_record(probe)
        probe["extras"]["synthetic"] = True
        self._reject(probe)
        host = make_record(synthetic=True)
        self.assertEqual(host["record_type"], "host_fixture")
        self.assertIs(host["extras"]["synthetic"], True)
        schema.validate_record(host)

    def test_per_step_draft_source_logged_requires_nonempty_aligned_steps(self):
        record = make_record()
        record["controls"]["reset_evidence"]["per_step_draft_source_logged"] = True
        self._reject(record)
        step = make_step()
        side_a = make_side(steps=[step], steps_instrumented=True)
        side_b = make_side(label="suffix_only", run_id="run-b", steps=[step], steps_instrumented=True)
        instrumentation = {"draft_source_by_step": [{"step": 0, "draft_source": "suffix_store"}]}
        with_steps = make_record(
            side_a=side_a,
            side_b=side_b,
            instrumentation_a=instrumentation,
            instrumentation_b=instrumentation,
        )
        with_steps["extras"]["sides"]["A"]["instrumentation"] = copy.deepcopy(instrumentation)
        with_steps["extras"]["sides"]["B"]["instrumentation"] = copy.deepcopy(instrumentation)
        with_steps["controls"]["reset_evidence"]["per_step_draft_source_logged"] = True
        schema.validate_record(with_steps)
        bad = copy.deepcopy(with_steps)
        bad["extras"]["sides"]["B"]["instrumentation"] = {}
        self._reject(bad)
        bad = copy.deepcopy(with_steps)
        bad["extras"]["sides"]["A"]["instrumentation"]["draft_source_by_step"][0]["draft_source"] = "learned"
        self._reject(bad)
        bad = copy.deepcopy(with_steps)
        bad["sides"]["A"]["steps"] = []
        self._reject(bad)

    def test_established_requires_recorded_refs_and_summary(self):
        for key, value in (
            ("invocation", "unrecorded:invocation"),
            ("receipt_ref", "placeholder:receipt"),
            ("fresh_launch_ref", "unknown:launch"),
            ("restoration_receipt_ref", "synthetic-restoration:x"),
            ("matched_summary_sha256", None),
        ):
            controls = make_controls()
            controls["controller"][key] = value
            with self.assertRaises(schema.RecordError):
                make_record(controls=controls)
        base = make_record()
        bad = copy.deepcopy(base)
        bad["controls"]["controller"]["matched_summary_sha256"] = None
        self._reject(bad)
        side_a = make_side(raw_retained=False, tokens=None, tokens_committed=0)
        side_b = make_side(label="suffix_only", run_id="run-b", raw_retained=False, tokens=None, tokens_committed=0)
        incomplete = make_record(side_a=side_a, side_b=side_b)
        incomplete["controls"]["controller"]["matched_summary_sha256"] = None
        incomplete["comparison"]["missing_evidence"].append("matched_summary_sha256")
        schema.validate_record(incomplete)
        self.assertEqual(incomplete["comparison"]["parity_verdict"], "incomplete")

    def test_exported_json_schema_has_enforceable_cross_field_rules(self):
        exported = schema.export_json_schema()
        self.assertEqual(len(exported["allOf"]), 7)
        self.assertEqual(len(exported["properties"]["sides"]["properties"]["A"]["allOf"]), 2)
        conditions = [rule["if"]["properties"] for rule in exported["allOf"]]
        self.assertIn({"record_type": {"const": "host_fixture"}}, conditions)
        self.assertIn({"record_type": {"const": "matched_pair"}}, conditions)
        self.assertIn({"record_type": {"const": "positive_temp_probe"}}, conditions)
        self.assertIn({"comparison": {"properties": {"result": {"const": "token_divergence"}}, "required": ["result"]}}, conditions)
        self.assertIn({"comparison": {"properties": {"result": {"const": "length_divergence"}}, "required": ["result"]}}, conditions)
        self.assertIn({"comparison": {"properties": {"result": {"const": "finish_divergence"}}, "required": ["result"]}}, conditions)
        self.assertIn({"comparison": {"properties": {"result": {"const": "identical"}}, "required": ["result"]}}, conditions)
        token_rule = next(rule for rule in exported["allOf"] if rule["if"]["properties"].get("comparison", {}).get("properties", {}).get("result", {}).get("const") == "token_divergence")
        self.assertEqual(token_rule["then"]["properties"]["comparison"]["properties"]["first_divergent_ordinal"]["type"], "integer")
        length_rule = next(rule for rule in exported["allOf"] if rule["if"]["properties"].get("comparison", {}).get("properties", {}).get("result", {}).get("const") == "length_divergence")
        self.assertEqual(length_rule["then"]["properties"]["comparison"]["properties"]["first_divergent_ordinal"]["type"], "null")
        side_rules = exported["properties"]["sides"]["properties"]["A"]["allOf"]
        self.assertEqual(side_rules[0]["then"]["properties"]["tokens"]["type"], "array")
        self.assertEqual(side_rules[1]["then"]["properties"]["steps"]["type"], "array")


if __name__ == "__main__":
    unittest.main()
