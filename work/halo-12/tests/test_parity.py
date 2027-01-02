import copy
import unittest

from matched_harness import parity, schema, workloads
from test_helpers import make_controls, make_record, make_side, make_step

WL = workloads.workload_by_id("coding_merge_spans")
PROMPT = list(WL.prompt_token_ids)


def _steps(tokens, *, state_hashes=None, draft_source="suffix_store", verify_row_count=2, verify_count=2, rejected=0, journal=0, kernel_path=None, graph="graph-a"):
    steps = []
    offset = 0
    step_index = 0
    while offset < len(tokens):
        chunk = list(tokens[offset : offset + 2])
        before = f"state-{offset}"
        after = f"state-{offset + len(chunk)}"
        if state_hashes and offset in state_hashes:
            before = state_hashes[offset]
        if state_hashes and offset + len(chunk) in state_hashes:
            after = state_hashes[offset + len(chunk)]
        steps.append(
            make_step(
                step=step_index,
                committed=chunk,
                draft=chunk,
                accepted=len(chunk),
                rejected=rejected,
                rollback=rejected > 0,
                verify_row_count=verify_row_count,
                verify_count=verify_count,
                rejected_count=rejected,
                journal_restore_count=journal,
                draft_source=draft_source,
                suffix_store_hits=len(chunk) if draft_source == "suffix_store" else 0,
                kernel_path=kernel_path,
                graph_id=graph,
                state_hash_before=before,
                state_hash_after=after,
            )
        )
        offset += len(chunk)
        step_index += 1
    return steps


def _instr(tokens, *, state_hashes=None, routing_override=None, logits_override=None, batch_override=None, concurrency=1, row_set=None, kernel_path=None, verify_row_counts=None, omit_logits=False, omit_batch=False, omit_routing=False):
    state = {}
    for prefix_len in range(len(tokens) + 1):
        state[str(prefix_len)] = f"state-{prefix_len}"
    if state_hashes:
        state.update({str(key): value for key, value in state_hashes.items()})
    routing = {}
    logits = {}
    batch = {}
    kernel = {}
    rows = {}
    row_set = list(row_set or [0])
    base_kernel = kernel_path or {"gemm": "gemm", "small_gemm": "waves", "moe": "fused_dedup", "attention": "prefill_paired_qkv"}
    for index, token in enumerate(tokens):
        position = len(PROMPT) + index
        routing[str(position)] = {"row_set": list(row_set), "layers": {"0": [1, 2, 3, 4], "1": [2, 3, 4, 5]}}
        logits[str(position)] = {"top1": token}
        batch[str(position)] = {"batch_id": "b1", "rows": list(row_set), "streams": concurrency}
        kernel[str(position)] = dict(base_kernel)
        rows[str(position)] = 2
    if routing_override:
        for key, value in routing_override.items():
            routing[str(key)] = value
    if logits_override:
        for key, value in logits_override.items():
            logits[str(key)] = value
    if batch_override:
        for key, value in batch_override.items():
            batch[str(key)] = value
    if kernel_path:
        for key in kernel:
            kernel[key] = dict(kernel_path)
    if verify_row_counts:
        for key, value in verify_row_counts.items():
            rows[str(key)] = value
    out = {
        "state_hash_by_prefix": state,
        "routing_by_position": routing,
        "logits_top1_by_position": logits,
        "batch_by_position": batch,
        "concurrency": concurrency,
        "kernel_path_by_position": kernel,
        "verify_row_count_by_position": rows,
        "draft_source_by_step": [{"step": 0, "draft_source": "suffix_store", "native_sources": ["suffix_store"], "suffix_store_hits": 2}],
    }
    if omit_logits:
        out.pop("logits_top1_by_position")
    if omit_batch:
        out.pop("batch_by_position")
    if omit_routing:
        out.pop("routing_by_position")
    return out


def _sides(tokens_a, tokens_b, **step_kwargs):
    side_a = make_side(tokens=tokens_a, steps=_steps(tokens_a, **step_kwargs), steps_instrumented=True)
    side_b = make_side(label="suffix_only", run_id="run-b", tokens=tokens_b, steps=_steps(tokens_b, **step_kwargs), steps_instrumented=True)
    return side_a, side_b


class ParityGreedyTests(unittest.TestCase):
    def test_exact_match_established(self):
        result = parity.compare_greedy(make_side(tokens=(11, 12, 13)), make_side(tokens=(11, 12, 13)), PROMPT)
        self.assertTrue(result["greedy_exact_match"])
        self.assertIsNone(result["first_divergent_index"])
        self.assertFalse(result["termination_mismatch"])
        self.assertEqual(result["parity_verdict"], "established")
        self.assertEqual(result["missing_evidence"], [])
        self.assertEqual(result["fixed_history_token_ids"], PROMPT + [11, 12, 13])

    def test_first_divergent_token_index(self):
        side_a, side_b = _sides((11, 12, 13, 14), (11, 12, 99, 14))
        instr_a = _instr((11, 12, 13, 14))
        instr_b = _instr((11, 12, 99, 14), routing_override={len(PROMPT) + 2: {"row_set": [0], "layers": {"0": [5, 6, 7, 8], "1": [2, 3, 4, 5]}}})
        result = parity.compare_greedy(side_a, side_b, PROMPT, instr_a, instr_b)
        self.assertFalse(result["greedy_exact_match"])
        self.assertEqual(result["first_divergent_index"], 2)
        self.assertEqual(result["divergence"]["token_A"], 13)
        self.assertEqual(result["divergence"]["token_B"], 99)
        self.assertEqual(result["divergence"]["class"], "routing")
        self.assertEqual(result["divergence"]["confidence"], "proven")
        self.assertEqual(result["fixed_history_token_ids"], PROMPT + [11, 12])

    def test_missing_raw_token_ids_never_infers_from_text(self):
        side_a = make_side(raw_retained=False, tokens=None, tokens_committed=0, text="same visible answer")
        side_b = make_side(label="suffix_only", run_id="run-b", raw_retained=False, tokens=None, tokens_committed=0, text="same visible answer")
        result = parity.compare_greedy(side_a, side_b, PROMPT)
        self.assertIsNone(result["greedy_exact_match"])
        self.assertIsNone(result["first_divergent_index"])
        self.assertEqual(result["parity_verdict"], "incomplete")
        self.assertIn("raw_token_ids", result["missing_evidence"])
        self.assertEqual(result["divergence"]["class"], "undetermined")

    def test_similar_text_with_different_tokens_is_not_parity(self):
        side_a = make_side(tokens=(11, 12, 13), text="identical prose answer")
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=(11, 12, 14), text="identical prose answer")
        result = parity.compare_greedy(side_a, side_b, PROMPT)
        self.assertFalse(result["greedy_exact_match"])
        self.assertEqual(result["first_divergent_index"], 2)
        self.assertEqual(result["parity_verdict"], "failed")

    def test_termination_mismatch_clean_stops_fail(self):
        side_a = make_side(tokens=(11, 12), stop_reason="eos")
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=(11, 12), stop_reason="max_tokens", truncated=True)
        result = parity.compare_greedy(side_a, side_b, PROMPT)
        self.assertTrue(result["termination_mismatch"])
        self.assertIsNone(result["first_divergent_index"])
        self.assertFalse(result["greedy_exact_match"])
        self.assertEqual(result["parity_verdict"], "failed")

    def test_termination_mismatch_with_error_is_incomplete(self):
        side_a = make_side(tokens=(11, 12), stop_reason="eos")
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=(11, 12), stop_reason="memory_hold")
        result = parity.compare_greedy(side_a, side_b, PROMPT)
        self.assertTrue(result["termination_mismatch"])
        self.assertEqual(result["parity_verdict"], "incomplete")
        self.assertIn("stop_reason_B_memory_hold", result["missing_evidence"])

    def test_length_divergence_sets_truncated_flag(self):
        side_a = make_side(tokens=(11, 12, 13, 14), stop_reason="eos")
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=(11, 12), stop_reason="eos")
        result = parity.compare_greedy(side_a, side_b, PROMPT)
        self.assertEqual(result["first_divergent_index"], 2)
        self.assertEqual(result["divergence"]["evidence"]["length_divergence"]["shorter"], "B")
        self.assertTrue(result["truncated_flags"]["B"])
        self.assertIn("truncated_output", result["missing_evidence"])
        self.assertIsNone(result["divergence"]["token_B"])
        self.assertEqual(result["divergence"]["token_A"], 13)

    def test_truncated_and_reasoning_only_are_reported(self):
        side_a = make_side(tokens=(11, 12), stop_reason="max_tokens", truncated=True)
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=(11, 12), stop_reason="max_tokens", truncated=True, reasoning_only=True)
        result = parity.compare_greedy(side_a, side_b, PROMPT)
        self.assertEqual(result["parity_verdict"], "established")
        self.assertIn("truncated_output", result["missing_evidence"])
        self.assertIn("reasoning_only", result["missing_evidence"])

    def test_input_truncation_blocks_parity_and_is_reported(self):
        side_a = make_side(tokens=(11, 12), prompt_tokens_consumed=1, truncated_input=True)
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=(11, 12))
        result = parity.compare_greedy(side_a, side_b, PROMPT)
        self.assertTrue(result["greedy_exact_match"])
        self.assertEqual(result["parity_verdict"], "incomplete")
        self.assertIn("input_truncated", result["missing_evidence"])
        record = make_record(side_a=side_a, side_b=side_b)
        self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
        self.assertIn("input_truncated", record["comparison"]["missing_evidence"])
        self.assertTrue(record["sides"]["A"]["truncated_input"])
        self.assertEqual(record["sides"]["A"]["prompt_tokens_consumed"], 1)


class ParityClassificationTests(unittest.TestCase):
    def test_state_restoration_requires_measured_state_mismatch(self):
        tokens_a, tokens_b = (11, 12, 13, 14), (11, 12, 99, 14)
        side_a, side_b = _sides(tokens_a, tokens_b)
        instr_a = _instr(tokens_a)
        instr_b = _instr(tokens_b, state_hashes={2: "different-state"})
        result = parity.compare_greedy(side_a, side_b, PROMPT, instr_a, instr_b)
        self.assertEqual(result["divergence"]["class"], "state_restoration")
        self.assertEqual(result["divergence"]["confidence"], "proven")
        evidence = result["divergence"]["evidence"]
        self.assertFalse(evidence["state_hash"]["equal"])
        self.assertIn("rollback_accounting", evidence)
        self.assertNotIn("rollback_clobber_condition", evidence)

    def test_withdrawn_rollback_clobber_counts_do_not_prove_state_restoration(self):
        tokens_a, tokens_b = (11, 12, 13, 14), (11, 12, 99, 14)
        side_a, side_b = _sides(tokens_a, tokens_b, verify_count=200, rejected=1, journal=1)
        instr_a = _instr(tokens_a, logits_override={len(PROMPT) + 2: {"top1": 13}}, batch_override={len(PROMPT) + 2: {"batch_id": "b1", "rows": [0], "streams": 1}})
        instr_b = _instr(tokens_b, batch_override={len(PROMPT) + 2: {"batch_id": "b2", "rows": [0, 1], "streams": 2}})
        result = parity.compare_greedy(side_a, side_b, PROMPT, instr_a, instr_b)
        self.assertNotEqual(result["divergence"]["class"], "state_restoration")
        self.assertNotIn("rollback_clobber_condition", result["divergence"]["evidence"])
        self.assertEqual(result["divergence"]["evidence"]["rollback_accounting"]["A"]["verify_count"], 200)

    def test_routing_proven_only_when_row_sets_align(self):
        tokens_a, tokens_b = (11, 12, 13, 14), (11, 12, 99, 14)
        side_a, side_b = _sides(tokens_a, tokens_b)
        pos = len(PROMPT) + 2
        instr_a = _instr(tokens_a)
        instr_b = _instr(tokens_b, routing_override={pos: {"row_set": [0], "layers": {"0": [5, 6, 7, 8], "1": [2, 3, 4, 5]}}})
        result = parity.compare_greedy(side_a, side_b, PROMPT, instr_a, instr_b)
        self.assertEqual(result["divergence"]["class"], "routing")
        self.assertEqual(result["divergence"]["confidence"], "proven")
        self.assertIn("routing_diff", result["divergence"]["evidence"])

    def test_routing_across_unequal_row_sets_is_undetermined(self):
        tokens_a, tokens_b = (11, 12, 13, 14), (11, 12, 99, 14)
        side_a, side_b = _sides(tokens_a, tokens_b)
        side_b["steps"][1]["routing_fingerprint"] = "sha256:bb"
        pos = len(PROMPT) + 2
        instr_a = _instr(tokens_a)
        instr_b = _instr(
            tokens_b,
            row_set=[0, 1],
            routing_override={pos: {"row_set": [0, 1, 2], "layers": {"0": [5, 6, 7, 8], "1": [2, 3, 4, 5]}}},
            omit_logits=True,
            omit_batch=True,
        )
        result = parity.compare_greedy(side_a, side_b, PROMPT, instr_a, instr_b)
        self.assertEqual(result["divergence"]["class"], "undetermined")
        self.assertIn("routing_alignment", result["missing_evidence"])
        self.assertFalse(result["divergence"]["evidence"]["routing"]["row_sets_equal"])

    def test_whole_step_routing_fingerprint_across_unequal_row_sets_cannot_prove_routing(self):
        tokens_a, tokens_b = (11, 12, 13, 14), (11, 12, 99, 14)
        side_a, side_b = _sides(tokens_a, tokens_b)
        side_b["steps"][1]["routing_fingerprint"] = "sha256:bb"
        instr_a = _instr(tokens_a, omit_routing=True, omit_logits=True, omit_batch=True)
        instr_b = _instr(tokens_b, omit_routing=True, omit_logits=True, omit_batch=True)
        result = parity.compare_greedy(side_a, side_b, PROMPT, instr_a, instr_b)
        self.assertEqual(result["divergence"]["class"], "undetermined")
        self.assertFalse(result["divergence"]["evidence"]["routing_fingerprint"]["equal"])
        self.assertIn("routing_alignment", result["missing_evidence"])

    def test_arithmetic_proven_with_equal_graph_and_logits_top1_difference(self):
        tokens_a, tokens_b = (11, 12, 13, 14), (11, 12, 99, 14)
        side_a, side_b = _sides(tokens_a, tokens_b)
        instr_a = _instr(tokens_a)
        instr_b = _instr(tokens_b)
        result = parity.compare_greedy(side_a, side_b, PROMPT, instr_a, instr_b)
        self.assertEqual(result["divergence"]["class"], "arithmetic")
        self.assertEqual(result["divergence"]["confidence"], "proven")
        self.assertTrue(result["divergence"]["evidence"]["arithmetic"]["kernel_selection"] is False)

    def test_row_count_kernel_selection_is_arithmetic_even_when_graph_differs(self):
        tokens_a, tokens_b = (11, 12, 13, 14), (11, 12, 99, 14)
        kernel_a = {"gemm": "gemm", "small_gemm": "waves", "moe": "fused_dedup", "attention": "prefill_paired_qkv"}
        kernel_b = {"gemm": "wmma", "small_gemm": "bands", "moe": "fused_dedup", "attention": "prefill_paired_qkv"}
        side_a = make_side(tokens=tokens_a, steps=_steps(tokens_a, verify_row_count=16, kernel_path=kernel_a, graph="graph-gemm-16"))
        side_b = make_side(
            label="suffix_only",
            run_id="run-b",
            tokens=tokens_b,
            steps=_steps(tokens_b, verify_row_count=17, kernel_path=kernel_b, graph="graph-wmma-17"),
        )
        pos = len(PROMPT) + 2
        instr_a = _instr(tokens_a, kernel_path=kernel_a, verify_row_counts={pos: 16})
        instr_b = _instr(tokens_b, kernel_path=kernel_b, verify_row_counts={pos: 17})
        result = parity.compare_greedy(side_a, side_b, PROMPT, instr_a, instr_b)
        self.assertEqual(result["divergence"]["class"], "arithmetic")
        self.assertEqual(result["divergence"]["confidence"], "proven")
        evidence = result["divergence"]["evidence"]
        self.assertTrue(evidence["arithmetic"]["kernel_selection"])
        self.assertEqual(evidence["row_count"], {"A": 16, "B": 17, "equal": False})
        self.assertFalse(evidence["kernel_path"]["equal"])
        self.assertFalse(evidence["graph"]["A"] == evidence["graph"]["B"])

    def test_row_count_kernel_selection_suspected_without_logits(self):
        tokens_a, tokens_b = (11, 12, 13, 14), (11, 12, 99, 14)
        kernel_a = {"gemm": "gemm", "small_gemm": "waves", "moe": "fused_dedup", "attention": "prefill_paired_qkv"}
        kernel_b = {"gemm": "wmma", "small_gemm": "bands", "moe": "fused_dedup", "attention": "prefill_paired_qkv"}
        side_a = make_side(tokens=tokens_a, steps=_steps(tokens_a, verify_row_count=16, kernel_path=kernel_a))
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=tokens_b, steps=_steps(tokens_b, verify_row_count=17, kernel_path=kernel_b))
        pos = len(PROMPT) + 2
        instr_a = _instr(tokens_a, kernel_path=kernel_a, verify_row_counts={pos: 16}, omit_logits=True, omit_batch=True)
        instr_b = _instr(tokens_b, kernel_path=kernel_b, verify_row_counts={pos: 17}, omit_logits=True, omit_batch=True)
        result = parity.compare_greedy(side_a, side_b, PROMPT, instr_a, instr_b)
        self.assertEqual(result["divergence"]["class"], "arithmetic")
        self.assertEqual(result["divergence"]["confidence"], "suspected")
        self.assertIn("logits", result["missing_evidence"])

    def test_graph_difference_without_kernel_evidence_is_not_arithmetic(self):
        tokens_a, tokens_b = (11, 12, 13, 14), (11, 12, 99, 14)
        side_a = make_side(tokens=tokens_a, steps=_steps(tokens_a, graph="graph-a"))
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=tokens_b, steps=_steps(tokens_b, graph="graph-b"))
        instr_a = _instr(tokens_a, omit_batch=True)
        instr_b = _instr(tokens_b, omit_batch=True)
        result = parity.compare_greedy(side_a, side_b, PROMPT, instr_a, instr_b)
        self.assertEqual(result["divergence"]["class"], "undetermined")

    def test_scheduling_proven_and_suspected(self):
        tokens_a, tokens_b = (11, 12, 13, 14), (11, 12, 99, 14)
        side_a = make_side(tokens=tokens_a, steps=_steps(tokens_a, graph="graph-a"))
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=tokens_b, steps=_steps(tokens_b, graph="graph-b"))
        pos = len(PROMPT) + 2
        instr_a = _instr(tokens_a)
        instr_b = _instr(tokens_b, batch_override={pos: {"batch_id": "b-alt", "rows": [1], "streams": 2}})
        result = parity.compare_greedy(side_a, side_b, PROMPT, instr_a, instr_b)
        self.assertEqual(result["divergence"]["class"], "scheduling")
        self.assertEqual(result["divergence"]["confidence"], "proven")
        self.assertIn("schedule", result["divergence"]["evidence"])

        instr_b2 = _instr(tokens_b, omit_batch=True, concurrency=2)
        instr_a2 = _instr(tokens_a, omit_batch=True, concurrency=1)
        result2 = parity.compare_greedy(side_a, side_b, PROMPT, instr_a2, instr_b2)
        self.assertEqual(result2["divergence"]["class"], "scheduling")
        self.assertEqual(result2["divergence"]["confidence"], "suspected")
        self.assertIn("batch_composition", result2["missing_evidence"])

    def test_undetermined_when_steps_and_logits_missing(self):
        side_a, side_b = _sides((11, 12, 13), (11, 12, 99))
        side_a["steps_instrumented"] = False
        side_a["steps"] = None
        side_b["steps_instrumented"] = False
        side_b["steps"] = None
        result = parity.compare_greedy(side_a, side_b, PROMPT)
        self.assertEqual(result["divergence"]["class"], "undetermined")
        self.assertEqual(result["divergence"]["confidence"], "unverified")
        for item in ("step_metadata", "state_hash", "routing_alignment", "logits", "batch_composition"):
            self.assertIn(item, result["missing_evidence"])


class PositiveTempTests(unittest.TestCase):
    def test_pre_register_validation(self):
        spec = parity.pre_register_positive_temp("t", 32, 5, alpha=0.01, equivalence_margin=0.2, permutations=50, bootstrap=50, temperature=0.7, top_p=0.95, sampler="cat")
        self.assertEqual(spec["test_id"], "t")
        self.assertEqual(spec["n_samples"], 32)
        for kwargs in (
            {"test_id": "", "n_samples": 2, "seed": 0},
            {"test_id": "t", "n_samples": 1, "seed": 0},
            {"test_id": "t", "n_samples": 2, "seed": -1},
            {"test_id": "t", "n_samples": 2, "seed": 0, "alpha": 0},
            {"test_id": "t", "n_samples": 2, "seed": 0, "alpha": 1},
            {"test_id": "t", "n_samples": 2, "seed": 0, "equivalence_margin": 0},
            {"test_id": "t", "n_samples": 2, "seed": 0, "equivalence_margin": 1.5},
        ):
            with self.assertRaises(ValueError):
                parity.pre_register_positive_temp(**kwargs)

    def test_pass_without_equivalence_is_statistical_evidence_only(self):
        spec = parity.pre_register_positive_temp("t", 4, 11, alpha=0.01, equivalence_margin=0.05, permutations=200, bootstrap=200, temperature=0.7, top_p=0.95, sampler="cat")
        result = parity.evaluate_positive_temp([1, 1, 1, 1], [1, 1, 1, 2], spec)
        self.assertEqual(result["block"]["verdict"], "pass")
        self.assertFalse(result["details"]["equivalence_established"])
        self.assertTrue(result["details"]["statistical_evidence_only"])
        self.assertEqual(result["parity_verdict"], "incomplete")
        self.assertIn("equivalence_not_established", result["missing_evidence"])
        self.assertAlmostEqual(result["details"]["observed_tv"], 0.25)

    def test_equivalence_test_passes_but_equivalence_is_never_established_here(self):
        spec = parity.pre_register_positive_temp("t", 64, 9, alpha=0.01, equivalence_margin=0.3, permutations=200, bootstrap=200, temperature=0.7, top_p=0.95, sampler="cat")
        samples_a = [1] * 32 + [2] * 32
        samples_b = [1] * 32 + [2] * 32
        result = parity.evaluate_positive_temp(samples_a, samples_b, spec)
        self.assertEqual(result["block"]["verdict"], "pass")
        self.assertFalse(result["details"]["equivalence_established"])
        self.assertTrue(result["details"]["equivalence_test_passed"])
        self.assertTrue(result["details"]["statistical_evidence_only"])
        self.assertEqual(result["parity_verdict"], "incomplete")
        self.assertIn("sampled_parity_not_cleared", result["missing_evidence"])
        self.assertNotIn("equivalence_not_established", result["missing_evidence"])
        self.assertLess(result["details"]["ci95"][1], 0.3)

    def test_fail_when_distributions_differ(self):
        spec = parity.pre_register_positive_temp("t", 20, 3, alpha=0.01, equivalence_margin=0.2, permutations=200, bootstrap=200, temperature=0.7, top_p=0.95, sampler="cat")
        result = parity.evaluate_positive_temp([1] * 20, [2] * 20, spec)
        self.assertEqual(result["block"]["verdict"], "fail")
        self.assertFalse(result["details"]["equivalence_established"])
        self.assertFalse(result["details"]["equivalence_test_passed"])
        self.assertFalse(result["details"]["statistical_evidence_only"])
        self.assertEqual(result["parity_verdict"], "failed")
        self.assertIn("sampled_parity_not_cleared", result["missing_evidence"])

    def test_not_run_when_samples_missing_or_wrong_count(self):
        spec = parity.pre_register_positive_temp("t", 4, 3, permutations=50, bootstrap=50)
        missing = parity.evaluate_positive_temp(None, [1, 2, 3, 4], spec)
        self.assertEqual(missing["block"]["verdict"], "not_run")
        self.assertEqual(missing["parity_verdict"], "incomplete")
        self.assertIn("positive_temp_samples", missing["missing_evidence"])
        wrong = parity.evaluate_positive_temp([1, 2], [1, 2, 3, 4], spec)
        self.assertEqual(wrong["block"]["verdict"], "not_run")
        non_int = parity.evaluate_positive_temp([1, 2, 3, 4], [1, 2, 3, "4"], spec)
        self.assertEqual(non_int["block"]["verdict"], "not_run")

    def test_build_record_positive_temp_keeps_greedy_verdict_separate(self):
        spec = parity.pre_register_positive_temp("pt-test", 64, 9, alpha=0.01, equivalence_margin=0.3, permutations=100, bootstrap=100, temperature=0.7, top_p=0.95, sampler="cat")
        pt_side = {"mode": "positive_temp", "temperature": 0.7, "top_p": 0.95, "seed": 9, "sampler": "cat"}
        side_a = make_side(sampling=pt_side)
        side_b = make_side(label="suffix_only", run_id="run-b", sampling=pt_side)
        samples = {"A": [1] * 32 + [2] * 32, "B": [1] * 32 + [2] * 32}
        record = make_record(side_a=side_a, side_b=side_b, sampling_mode="positive_temp", positive_temp_spec=spec, positive_temp_samples=samples)
        self.assertIsNone(record["comparison"]["greedy_exact_match"])
        self.assertIsNone(record["comparison"]["first_divergent_index"])
        self.assertEqual(record["comparison"]["positive_temp"]["verdict"], "pass")
        self.assertEqual(record["comparison"]["parity_verdict"], "not_run")
        self.assertEqual(record["record_type"], "positive_temp_probe")
        self.assertFalse(record["extras"]["positive_temp_details"]["equivalence_established"])
        self.assertTrue(record["extras"]["positive_temp_details"]["diagnostic_only"])
        self.assertTrue(record["extras"]["positive_temp_details"]["equivalence_test_passed"])
        self.assertIn("positive_temp_probe_diagnostic_only", record["comparison"]["missing_evidence"])

        reasoning_side = make_side(sampling=pt_side, reasoning_only=True)
        reasoning = make_record(side_a=reasoning_side, side_b=side_b, sampling_mode="positive_temp", positive_temp_spec=spec, positive_temp_samples=samples)
        self.assertEqual(reasoning["comparison"]["parity_verdict"], "incomplete")
        self.assertIn("reasoning_only_answers", reasoning["comparison"]["missing_evidence"])

        no_raw = make_side(sampling=pt_side, raw_retained=False, tokens=None, tokens_committed=0)
        missing = make_record(side_a=no_raw, side_b=side_b, sampling_mode="positive_temp", positive_temp_spec=spec, positive_temp_samples=samples)
        self.assertEqual(missing["comparison"]["parity_verdict"], "incomplete")
        self.assertIn("raw_token_ids", missing["comparison"]["missing_evidence"])

    def test_build_record_positive_temp_truncated_input_is_incomplete(self):
        spec = parity.pre_register_positive_temp("pt-trunc", 64, 9, alpha=0.01, equivalence_margin=0.3, permutations=50, bootstrap=50, temperature=0.7, top_p=0.95, sampler="cat")
        pt_side = {"mode": "positive_temp", "temperature": 0.7, "top_p": 0.95, "seed": 9, "sampler": "cat"}
        side_a = make_side(sampling=pt_side, prompt_tokens_consumed=1, truncated_input=True)
        side_b = make_side(label="suffix_only", run_id="run-b", sampling=pt_side)
        samples = {"A": [1] * 32 + [2] * 32, "B": [1] * 32 + [2] * 32}
        record = make_record(side_a=side_a, side_b=side_b, sampling_mode="positive_temp", positive_temp_spec=spec, positive_temp_samples=samples)
        self.assertEqual(record["comparison"]["positive_temp"]["verdict"], "pass")
        self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
        self.assertIn("input_truncated", record["comparison"]["missing_evidence"])

    def test_build_record_positive_temp_not_run_when_samples_missing(self):
        spec = parity.pre_register_positive_temp("pt-missing", 8, 9, alpha=0.01, equivalence_margin=0.2, permutations=50, bootstrap=50, temperature=0.7, top_p=0.95, sampler="cat")
        pt_side = {"mode": "positive_temp", "temperature": 0.7, "top_p": 0.95, "seed": 9, "sampler": "cat"}
        side_a = make_side(sampling=pt_side)
        side_b = make_side(label="suffix_only", run_id="run-b", sampling=pt_side)
        record = make_record(side_a=side_a, side_b=side_b, sampling_mode="positive_temp", positive_temp_spec=spec, positive_temp_samples=None)
        self.assertEqual(record["comparison"]["positive_temp"]["verdict"], "not_run")
        self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
        self.assertIn("positive_temp_samples", record["comparison"]["missing_evidence"])


class BuildRecordTests(unittest.TestCase):
    def test_greedy_record_separates_positive_temp_verdict(self):
        record = make_record()
        self.assertEqual(record["record_type"], "matched_pair")
        self.assertIsNone(record["comparison"]["positive_temp"])
        self.assertFalse(record["extras"]["positive_temp_details"]["equivalence_established"])
        self.assertIn("separate diagnostic records", record["extras"]["positive_temp_details"]["note"])
        self.assertEqual(record["comparison"]["parity_verdict"], "established")
        self.assertEqual(record["comparison"]["result"], "identical")
        self.assertIsNone(record["comparison"]["first_divergent_ordinal"])
        self.assertEqual(record["extras"]["fixed_history_token_ids"], list(WL.prompt_token_ids) + [11, 12, 13])

    def test_greedy_truncated_and_reasoning_flags(self):
        side_a = make_side(tokens=(11, 12), stop_reason="max_tokens", truncated=True, reasoning_only=True)
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=(11, 12), stop_reason="max_tokens", truncated=True)
        record = make_record(side_a=side_a, side_b=side_b)
        self.assertTrue(record["sides"]["A"]["truncated"])
        self.assertTrue(record["sides"]["A"]["reasoning_only"])
        self.assertIn("truncated_output", record["comparison"]["missing_evidence"])
        self.assertIn("reasoning_only", record["comparison"]["missing_evidence"])

    def test_record_digest_stable_and_identity_extras(self):
        record = make_record(target="nemochonk", identity={"model": "nemo", "splits": 6}, synthetic=True)
        self.assertEqual(record["target"], "nemochonk")
        self.assertEqual(record["record_type"], "host_fixture")
        self.assertEqual(record["extras"]["identity"], {"model": "nemo", "splits": 6})
        self.assertEqual(parity.record_digest(record), parity.record_digest(copy.deepcopy(record)))


if __name__ == "__main__":
    unittest.main()
