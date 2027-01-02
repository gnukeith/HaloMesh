import unittest

from matched_harness import runner, schema, workloads
from matched_harness.runner import (
    ARMS,
    ControllerBackend,
    RecoveryControllerRunner,
    RunnerRequest,
    SamplingConfig,
    SideResult,
    SyntheticRunner,
    arm_env,
    arm_selectors,
    diagnostic_selectors,
    kernel_path_for_row_count,
    make_step,
    pair_toggle,
    translate_raw_response,
)
from test_helpers import make_step as helper_step

WL = workloads.workload_by_id("coding_merge_spans")


def _request(**overrides):
    base = dict(
        run_id="run-1",
        target="spellbreak",
        workload_id=WL.id,
        prompt_token_ids=tuple(WL.prompt_token_ids),
        max_new_tokens=WL.max_new_tokens,
        arm="suffix_only",
        selectors=arm_selectors("suffix_only"),
        env=arm_env("suffix_only"),
        sampling=SamplingConfig.greedy(),
        scope_key="scope-1",
    )
    base.update(overrides)
    return RunnerRequest(**base)


class ArmAndSamplingTests(unittest.TestCase):
    def test_arm_selectors_single_toggle_and_provenance(self):
        self.assertEqual(pair_toggle("drafting_off", "suffix_only"), "spec_enabled")
        self.assertEqual(pair_toggle("suffix_only", "learned_dspine2_b8"), "dspine2_k")
        with self.assertRaises(ValueError):
            pair_toggle("drafting_off", "learned_dspine2_b8")
        with self.assertRaises(ValueError):
            pair_toggle("suffix_only", "suffix_only")
        with self.assertRaises(ValueError):
            arm_selectors("unknown")
        for arm in ARMS:
            selectors = arm_selectors(arm)
            self.assertEqual(selectors["spec_max_active"], 3)
            self.assertEqual(selectors["spec_multi_k"], 4)
            self.assertEqual(selectors["suffix_store"], "reset_per_run")
            self.assertEqual(selectors["template_history"], "reset_per_run")
            self.assertEqual(selectors["state_hash_algo"], "sha256-json-v1")
            self.assertIn("explicit", selectors["hip_graphs"])
            self.assertIn("default", selectors["cp_graph"])
            schema.validate_single_toggle(arm_selectors("drafting_off"), arm_selectors("suffix_only"), "spec_enabled")
            env = arm_env(arm)
            self.assertEqual(env["HIP_GRAPHS"], "0")
            self.assertEqual(env["SUFFIX_STORE"], "reset_per_run")
            self.assertEqual(env["STATE_HASH_ALGO"], "sha256-json-v1")
            self.assertNotIn("CP_GRAPH", env)
        diagnostic = diagnostic_selectors("suffix_only", 17)
        self.assertEqual(diagnostic["verify_row_count"], 17)
        with self.assertRaises(ValueError):
            diagnostic_selectors("suffix_only", 0)

    def test_kernel_path_boundaries(self):
        paths = {m: kernel_path_for_row_count(m) for m in (1, 2, 4, 8, 16, 17, 32, 33, 48, 64, 65)}
        self.assertEqual(paths[1]["gemm"], "gemv")
        self.assertEqual(paths[2]["gemm"], "gemm")
        self.assertEqual(paths[16]["gemm"], "gemm")
        self.assertEqual(paths[17]["gemm"], "wmma")
        self.assertEqual(paths[16]["small_gemm"], "waves")
        self.assertEqual(paths[17]["small_gemm"], "bands")
        self.assertEqual(paths[32]["moe"], "fused_dedup")
        self.assertEqual(paths[33]["moe"], "grouped")
        self.assertEqual(len({tuple(sorted(paths[m].items())) for m in (1, 2, 16, 17, 32, 33, 48, 64, 65)}), 7)
        self.assertEqual(paths[2], paths[16])
        self.assertEqual(paths[4], paths[8])
        with self.assertRaises(ValueError):
            kernel_path_for_row_count(0)

    def test_sampling_config_validation(self):
        self.assertEqual(SamplingConfig.greedy().to_dict(), {"mode": "greedy", "temperature": 0.0, "top_p": 1.0, "seed": 0, "sampler": "greedy"})
        pt = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=5, sampler="cat")
        self.assertEqual(pt.with_seed(6).seed, 6)
        with self.assertRaises(ValueError):
            SamplingConfig(mode="greedy", temperature=0.1)
        with self.assertRaises(ValueError):
            SamplingConfig(mode="positive_temp", temperature=0)
        with self.assertRaises(ValueError):
            SamplingConfig(mode="positive_temp", temperature=0.7, top_p=0)
        with self.assertRaises(ValueError):
            SamplingConfig(mode="positive_temp", temperature=0.7, top_p=1.5)
        with self.assertRaises(ValueError):
            SamplingConfig(mode="greedy", seed=-1)
        with self.assertRaises(ValueError):
            SamplingConfig(mode="greedy", sampler="")

    def test_make_step_shape_and_validation(self):
        step = make_step(step=0, committed_token_ids=(11, 12), draft_token_ids=(11, 12), draft_accepted=2, draft_source="suffix_store", suffix_store_hits=2)
        self.assertEqual(tuple(step), schema.STEP_FIELDS)
        self.assertEqual(step["draft_source"], "suffix_store")
        self.assertEqual(step["kernel_path"], {key: "unrecorded" for key in schema.KERNEL_PATH_KEYS})
        with self.assertRaises(ValueError):
            make_step(step=0, draft_source="suffix_only")
        with self.assertRaises(ValueError):
            make_step(step=0, kernel_path={"gemm": "gemv"})

    def test_step_recorder(self):
        recorder = runner.StepRecorder()
        recorder.add(committed_token_ids=(1,), draft_token_ids=(1,), draft_accepted=1, draft_source="template", suffix_store_hits=0)
        recorder.add(committed_token_ids=(2,), draft_source="none")
        steps = recorder.steps()
        self.assertEqual([step["step"] for step in steps], [0, 1])
        schema.validate_steps(steps)


class SyntheticRunnerTests(unittest.TestCase):
    def test_greedy_tokens_deterministic_across_arms_and_repeat_calls(self):
        synthetic = SyntheticRunner(clock=lambda: "2026-12-31T00:00:00.000000Z")
        request_a = _request(run_id="a", arm="drafting_off", selectors=arm_selectors("drafting_off"), env=arm_env("drafting_off"))
        request_b = _request(run_id="b", arm="suffix_only")
        result_a = synthetic.generate(request_a)
        result_a2 = synthetic.generate(request_a)
        result_b = synthetic.generate(request_b)
        self.assertEqual(result_a.tokens, result_a2.tokens)
        self.assertEqual(result_a.tokens, result_b.tokens)
        self.assertEqual(result_a.text, result_a2.text)
        self.assertEqual(result_a.stop_reason, result_b.stop_reason)
        self.assertEqual(result_a.tokens_committed, len(result_a.tokens))
        self.assertTrue(result_a.steps_instrumented)
        self.assertEqual(result_a.missing_evidence, [])
        self.assertEqual(result_a.reset_protocol["scope_key"], "scope-1")
        self.assertEqual(result_a.reset_protocol["suffix_store"], "cleared")
        self.assertEqual(result_a.instrumentation["state_hash_algo"], "sha256-json-v1")
        self.assertTrue(result_a.instrumentation["draft_source_by_step"])
        covered = []
        for step in result_a.steps:
            schema.validate_steps([step])
            covered.extend(step["committed_token_ids"])
        self.assertEqual(covered, result_a.tokens)

    def test_draft_source_per_step_never_assumes_learned_only(self):
        synthetic = SyntheticRunner()
        suffix = synthetic.generate(_request(arm="suffix_only"))
        learned = synthetic.generate(_request(arm="learned_dspine2_b8", selectors=arm_selectors("learned_dspine2_b8"), env=arm_env("learned_dspine2_b8")))
        off = synthetic.generate(_request(arm="drafting_off", selectors=arm_selectors("drafting_off"), env=arm_env("drafting_off")))
        self.assertEqual({step["draft_source"] for step in off.steps}, {"none"})
        self.assertEqual({step["draft_source"] for step in suffix.steps}, {"suffix_store"})
        self.assertTrue(all(step["suffix_store_hits"] > 0 for step in suffix.steps))
        learned_sources = {step["draft_source"] for step in learned.steps}
        self.assertIn("learned", learned_sources)
        self.assertIn("mixed", learned_sources)
        mixed_steps = [step for step in learned.steps if step["draft_source"] == "mixed"]
        self.assertTrue(mixed_steps)
        self.assertTrue(all(step["suffix_store_hits"] == 0 for step in mixed_steps))
        for entry in learned.instrumentation["draft_source_by_step"]:
            if entry["draft_source"] == "mixed":
                self.assertIn("native_sources", entry)
                self.assertNotIn("suffix_store", entry["native_sources"])

    def test_instrumentation_alignment_for_equal_greedy_streams(self):
        synthetic = SyntheticRunner()
        a = synthetic.generate(_request(arm="drafting_off", selectors=arm_selectors("drafting_off"), env=arm_env("drafting_off")))
        b = synthetic.generate(_request(arm="suffix_only"))
        for prefix in range(len(a.tokens) + 1):
            self.assertEqual(a.instrumentation["state_hash_by_prefix"][str(prefix)], b.instrumentation["state_hash_by_prefix"][str(prefix)])
        for position in range(len(WL.prompt_token_ids), len(WL.prompt_token_ids) + len(a.tokens)):
            self.assertEqual(a.instrumentation["routing_by_position"][str(position)], b.instrumentation["routing_by_position"][str(position)])
            self.assertEqual(a.instrumentation["logits_top1_by_position"][str(position)], b.instrumentation["logits_top1_by_position"][str(position)])
            self.assertEqual(a.instrumentation["batch_by_position"][str(position)], b.instrumentation["batch_by_position"][str(position)])

    def test_positive_temp_sampling_deterministic_and_seed_sensitive(self):
        synthetic = SyntheticRunner()
        pt = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=5, sampler="cat")
        first = synthetic.generate(_request(arm="suffix_only", sampling=pt, instrument_steps=False))
        again = synthetic.generate(_request(arm="suffix_only", sampling=pt, instrument_steps=False))
        self.assertEqual(first.tokens, again.tokens)
        tokens = {synthetic.generate(_request(arm="suffix_only", sampling=pt.with_seed(seed), instrument_steps=False)).tokens[0] for seed in range(40)}
        self.assertGreater(len(tokens), 1)
        self.assertFalse(first.steps_instrumented)
        self.assertIsNone(first.steps)

    def test_faults_produce_expected_results(self):
        synthetic = SyntheticRunner(faults={"suffix_only": {"kind": "memory_hold"}})
        result = synthetic.generate(_request())
        self.assertEqual(result.status, "held")
        self.assertEqual(result.stop_reason, "memory_hold")
        self.assertFalse(result.raw_token_ids_retained)
        self.assertIn("raw_token_ids", result.missing_evidence)
        synthetic = SyntheticRunner(faults={"suffix_only": {"kind": "no_raw_token_ids"}})
        result = synthetic.generate(_request())
        self.assertFalse(result.raw_token_ids_retained)
        self.assertIsNone(result.tokens)
        self.assertTrue(result.text)
        self.assertIn("raw_token_ids", result.missing_evidence)
        synthetic = SyntheticRunner(faults={"suffix_only": {"kind": "no_steps"}})
        result = synthetic.generate(_request())
        self.assertFalse(result.steps_instrumented)
        self.assertIsNone(result.steps)
        self.assertIn("step_metadata", result.missing_evidence)
        synthetic = SyntheticRunner(faults={"suffix_only": {"raise": "boom"}})
        with self.assertRaises(RuntimeError):
            synthetic.generate(_request())

    def test_side_result_to_side_exact_fields(self):
        result = SyntheticRunner().generate(_request())
        side = result.to_side(
            label="suffix_only",
            sampling=SamplingConfig.greedy().to_dict(),
            artifact_path="artifacts/x.json",
            artifact_sha256="d" * 64,
        )
        self.assertEqual(
            set(side),
            {
                "label", "run_id", "started_at", "ended_at", "sampling", "tokens",
                "raw_token_ids_retained", "text", "stop_reason", "tokens_committed",
                "prompt_tokens_consumed", "truncated_input", "answer_key_match",
                "truncated", "reasoning_only", "first_visible_ms", "steps_instrumented",
                "steps", "artifact_path", "artifact_sha256",
            },
        )
        self.assertEqual(side["tokens"], result.tokens)
        self.assertEqual(side["tokens_committed"], len(result.tokens))


class RecoveryControllerRunnerTests(unittest.TestCase):
    class FakeBackend:
        def __init__(self, responses, identity=None):
            self.responses = list(responses)
            self.calls = 0
            self._identity = identity or {"model": "fake"}

        def identity(self):
            return dict(self._identity)

        def generate_raw(self, request):
            response = self.responses[min(self.calls, len(self.responses) - 1)]
            self.calls += 1
            if isinstance(response, Exception):
                raise response
            return response

    def test_raw_tokens_retained_and_identity_merge(self):
        backend = self.FakeBackend(
            [
                {
                    "token_ids": [11, 12],
                    "text": "hello",
                    "stop_reason": "eos",
                    "prompt_tokens_consumed": len(WL.prompt_token_ids),
                    "answer_key_match": False,
                    "first_visible_ms": 12.5,
                    "steps": [helper_step(committed=(11, 12), draft=(11, 12), accepted=2, draft_source="suffix_store", suffix_store_hits=2)],
                    "instrumentation": {"draft_source_by_step": [{"step": 0, "draft_source": "suffix_store", "native_sources": ["suffix_store"], "suffix_store_hits": 2}]},
                    "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": "scope-1"},
                    "performance": {"ttft": {"cold_ms": 12.5}},
                    "identity": {"weights_sha256": "e" * 64},
                    "controller_evidence": {
                        "controller": "fake",
                        "invocation": "fake-run",
                        "receipt_reference": "fake-receipt",
                        "fresh_launch_receipt_reference": "fake-launch",
                        "restoration_receipt_reference": "fake-restoration",
                    },
                }
            ]
        )
        adapter = RecoveryControllerRunner(backend)
        result = adapter.generate(_request())
        self.assertEqual(result.status, "completed")
        self.assertTrue(result.raw_token_ids_retained)
        self.assertEqual(result.tokens, [11, 12])
        self.assertTrue(result.steps_instrumented)
        self.assertEqual(result.missing_evidence, [])
        self.assertEqual(result.identity["model"], "fake")
        self.assertEqual(result.identity["weights_sha256"], "e" * 64)
        self.assertEqual(result.answer_key_match, False)
        self.assertEqual(result.prompt_tokens_consumed, len(WL.prompt_token_ids))
        self.assertFalse(result.truncated_input)
        self.assertEqual(adapter.identity["adapter"], "recovery-controller-runner/1.0")
        self.assertEqual(result.attempts, [{"attempt": 1, "status": "completed", "stop_reason": "eos", "error": None}])

    def test_never_infers_token_ids_from_text(self):
        backend = self.FakeBackend(
            [
                {
                    "text": "12",
                    "visible_sha256": "6b51d431df5d7f141cbececcf79edf3dd861c3b4069f0b11661a3eefacbba918",
                    "finish_reason": "stop",
                    "first_visible_ms": 362.3,
                    "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": "scope-1"},
                }
            ]
        )
        result = RecoveryControllerRunner(backend).generate(_request())
        self.assertFalse(result.raw_token_ids_retained)
        self.assertIsNone(result.tokens)
        self.assertEqual(result.text, "12")
        self.assertEqual(result.stop_reason, "eos")
        self.assertIn("raw_token_ids", result.missing_evidence)
        self.assertIn("step_metadata", result.missing_evidence)
        self.assertIsNone(result.steps)

    def test_string_tokens_are_rejected_not_coerced(self):
        raw = {"token_ids": ["12", "13"], "stop_reason": "eos", "text": "12"}
        result = translate_raw_response(raw, request=_request(), run_id="r")
        self.assertFalse(result.raw_token_ids_retained)
        self.assertIsNone(result.tokens)
        self.assertIn("invalid_raw_token_ids", result.missing_evidence)
        self.assertIn("raw_token_ids", result.missing_evidence)

    def test_finish_reason_mapping_and_hold_status(self):
        raw = {"token_ids": [1, 2], "finish_reason": "length", "text": "x", "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": "scope-1"}}
        result = translate_raw_response(raw, request=_request(), run_id="r")
        self.assertEqual(result.stop_reason, "max_tokens")
        self.assertTrue(result.truncated)
        held = translate_raw_response({"status": "held", "stop_reason": "memory_hold"}, request=_request(), run_id="r")
        self.assertEqual(held.status, "held")
        self.assertEqual(held.stop_reason, "memory_hold")
        unmapped = translate_raw_response({"finish_reason": "weird"}, request=_request(), run_id="r")
        self.assertEqual(unmapped.stop_reason, "error")
        self.assertIn("stop_reason_unmapped", unmapped.missing_evidence)

    def test_exception_is_recorded_as_failed_attempt(self):
        backend = self.FakeBackend([RuntimeError("controller died")])
        result = RecoveryControllerRunner(backend).generate(_request())
        self.assertEqual(result.status, "failed")
        self.assertEqual(result.stop_reason, "error")
        self.assertIn("RuntimeError", result.error)
        self.assertFalse(result.raw_token_ids_retained)
        self.assertEqual(len(result.attempts), 1)

    def test_retry_on_memory_hold_retains_all_attempts(self):
        backend = self.FakeBackend(
            [
                {"status": "held", "stop_reason": "memory_hold"},
                {
                    "token_ids": [11],
                    "text": "ok",
                    "stop_reason": "eos",
                    "steps": [helper_step(committed=(11,), draft=(11,), accepted=1, draft_source="suffix_store", suffix_store_hits=1)],
                    "instrumentation": {"draft_source_by_step": [{"step": 0, "draft_source": "suffix_store", "native_sources": ["suffix_store"], "suffix_store_hits": 1}]},
                    "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": "scope-1"},
                },
            ]
        )
        adapter = RecoveryControllerRunner(backend, max_attempts=2, retry_on=("memory_hold",))
        result = adapter.generate(_request())
        self.assertEqual(result.status, "completed")
        self.assertEqual(backend.calls, 2)
        self.assertEqual([row["status"] for row in result.attempts], ["held", "completed"])
        with self.assertRaises(ValueError):
            RecoveryControllerRunner(backend, max_attempts=0)

    def test_invalid_steps_and_reset_protocol_gaps_are_recorded(self):
        backend = self.FakeBackend(
            [
                {
                    "token_ids": [11],
                    "text": "x",
                    "stop_reason": "eos",
                    "steps": [{"step": 0}],
                    "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": "wrong"},
                }
            ]
        )
        result = RecoveryControllerRunner(backend).generate(_request())
        self.assertFalse(result.steps_instrumented)
        self.assertIsNone(result.steps)
        self.assertIn("step_metadata", result.missing_evidence)
        self.assertIn("invalid_step_metadata", result.missing_evidence)
        self.assertIn("scope_key_mismatch", result.missing_evidence)
        self.assertIn("reset_protocol_unconfirmed", result.missing_evidence)

    def test_tokens_committed_mismatch_is_preserved_and_flagged(self):
        raw = {
            "token_ids": [11, 12],
            "tokens_committed": 99,
            "stop_reason": "eos",
            "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": "scope-1"},
        }
        result = translate_raw_response(raw, request=_request(), run_id="r")
        self.assertEqual(result.tokens_committed, 99)
        self.assertIn("tokens_committed_mismatch", result.missing_evidence)
        self.assertEqual(result.missing_evidence.count("tokens_committed_mismatch"), 1)
        side = result.to_side(label="suffix_only", sampling=SamplingConfig.greedy().to_dict(), artifact_path="a", artifact_sha256="d" * 64, prompt_token_count=len(WL.prompt_token_ids))
        self.assertEqual(side["tokens_committed"], 99)
        raw_empty = dict(raw, token_ids=[], tokens_committed=0)
        empty = translate_raw_response(raw_empty, request=_request(), run_id="r2")
        self.assertTrue(empty.raw_token_ids_retained)
        self.assertEqual(empty.tokens, [])
        self.assertEqual(empty.tokens_committed, 0)

    def test_missing_prompt_tokens_consumed_marks_truncated_input(self):
        raw = {
            "token_ids": [11],
            "text": "x",
            "stop_reason": "eos",
            "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": "scope-1"},
        }
        result = translate_raw_response(raw, request=_request(), run_id="r")
        self.assertEqual(result.prompt_tokens_consumed, 0)
        self.assertTrue(result.truncated_input)
        self.assertIn("prompt_tokens_consumed_unreported", result.missing_evidence)
        self.assertIn("input_truncated", result.missing_evidence)
        side = result.to_side(label="suffix_only", sampling=SamplingConfig.greedy().to_dict(), artifact_path="a", artifact_sha256="d" * 64, prompt_token_count=len(WL.prompt_token_ids))
        self.assertEqual(side["prompt_tokens_consumed"], 0)
        self.assertTrue(side["truncated_input"])

    def test_prompt_tokens_consumed_shortfall_sets_truncated_input(self):
        raw = {
            "token_ids": [11],
            "text": "x",
            "stop_reason": "eos",
            "prompt_tokens_consumed": len(WL.prompt_token_ids) - 1,
            "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": "scope-1"},
        }
        result = translate_raw_response(raw, request=_request(), run_id="r")
        self.assertTrue(result.truncated_input)
        self.assertIn("input_truncated", result.missing_evidence)
        full = dict(raw, prompt_tokens_consumed=len(WL.prompt_token_ids))
        result2 = translate_raw_response(full, request=_request(), run_id="r")
        self.assertFalse(result2.truncated_input)
        self.assertNotIn("input_truncated", result2.missing_evidence)

    def test_warm_prefix_request_validation_and_performance(self):
        warm = _request(prefix_cache="warm_prefix_hit", warm_prefix_tokens=5)
        result = SyntheticRunner().generate(warm)
        self.assertEqual(result.performance["prefill"]["cached_tokens"], 5)
        self.assertIsNone(result.performance["prefill"]["cold_prefill_tokens_per_s"])
        self.assertIsNone(result.performance["ttft"]["cold_ms"])
        self.assertIsNotNone(result.performance["ttft"]["warm_prefix_ms"])
        with self.assertRaises(ValueError):
            _request(prefix_cache="cold", warm_prefix_tokens=1)
        with self.assertRaises(ValueError):
            _request(prefix_cache="warm_prefix_hit", warm_prefix_tokens=0)
        with self.assertRaises(ValueError):
            _request(prefix_cache="warm")

    def test_explicit_raw_token_ids_false_discards_tokens(self):
        raw = {
            "token_ids": [11, 12],
            "raw_token_ids_retained": False,
            "stop_reason": "eos",
            "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": "scope-1"},
        }
        result = translate_raw_response(raw, request=_request(), run_id="r")
        self.assertFalse(result.raw_token_ids_retained)
        self.assertIsNone(result.tokens)
        self.assertIn("raw_token_ids", result.missing_evidence)


if __name__ == "__main__":
    unittest.main()
