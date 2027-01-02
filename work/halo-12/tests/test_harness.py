import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from matched_harness import harness, parity, runner, schema, workloads
from matched_harness.harness import StudyConfig, default_synthetic_revision, run_study
from matched_harness.runner import RecoveryControllerRunner, SamplingConfig, SyntheticRunner
from test_helpers import REV, read_json, study_config


class RecordedSyntheticRunner(SyntheticRunner):
    """SyntheticRunner whose controller evidence uses recorded (non-synthetic) refs for binding tests."""

    def _controller_evidence(self, request):
        evidence = SyntheticRunner._controller_evidence(request)
        evidence.pop("synthetic", None)
        run_id = request.run_id
        evidence.update(
            {
                "invocation": f"recorded-invocation:{run_id}",
                "receipt_reference": f"receipt:{run_id}",
                "fresh_launch_receipt_reference": f"launch:{run_id}",
                "restoration_receipt_reference": f"restoration:{run_id}",
                "reset_receipt_reference": f"reset:{run_id}",
                "matched_summary_sha256": schema.sha256_json(
                    {
                        "prompt_token_ids_sha256": schema.sha256_token_ids(list(request.prompt_token_ids)),
                        "max_new_tokens": request.max_new_tokens,
                        "workload_id": request.workload_id,
                        "sampling": request.sampling.to_dict(),
                        "revision": dict(request.revision or {}),
                    }
                ),
            }
        )
        return evidence


def _runtime_revision():
    revision = dict(REV)
    revision["runtime_tree_sha256"] = "b" * 64
    return revision


def _pt_spec(test_id="pt-test", n_samples=256, seed=20261231, margin=0.2, permutations=400, bootstrap=400):
    return parity.pre_register_positive_temp(
        test_id,
        n_samples,
        seed,
        alpha=0.01,
        equivalence_margin=margin,
        permutations=permutations,
        bootstrap=bootstrap,
        temperature=0.7,
        top_p=0.95,
        sampler="synthetic-categorical",
    )


class StudyConfigTests(unittest.TestCase):
    def test_requires_at_least_five_pairs(self):
        with self.assertRaises(ValueError):
            study_config(pair_count=4)
        with self.assertRaises(ValueError):
            study_config(pair_count=0)
        config = study_config(pair_count=5)
        self.assertEqual(config.pair_count, 5)
        self.assertEqual(config.sampling, SamplingConfig.greedy())

    def test_revision_and_target_validation(self):
        with self.assertRaises(ValueError):
            study_config(revision={"manifest_sha256": "a" * 64})
        with self.assertRaises(ValueError):
            study_config(revision={"manifest_sha256": "x" * 64, "runtime_tree_sha256": "b" * 64, "overlay": "none"})
        bad = dict(REV)
        bad["runtime_git_tree_id"] = "not-a-git-tree"
        with self.assertRaises(ValueError):
            study_config(revision=bad, synthetic=False)
        with self.assertRaises(ValueError):
            study_config(target="other")
        with self.assertRaises(ValueError):
            study_config(track="D")
        with self.assertRaises(ValueError):
            study_config(author_thread="")
        with self.assertRaises(ValueError):
            study_config(study_kind="other")
        with self.assertRaises(ValueError):
            study_config(streams=0)
        with self.assertRaises(ValueError):
            study_config(stream_index=-1)

    def test_pairing_validation(self):
        with self.assertRaises(ValueError):
            study_config(pairings=(("drafting_off", "learned_dspine2_b8"),))
        with self.assertRaises(ValueError):
            study_config(pairings=(("suffix_only", "suffix_only"),))
        with self.assertRaises(ValueError):
            study_config(pairings=())
        config = study_config(pairings=(("suffix_only", "learned_dspine2_b8"),))
        self.assertEqual(config.pairings, (("suffix_only", "learned_dspine2_b8"),))

    def test_positive_temp_config_requires_matching_preregistration(self):
        spec = _pt_spec(n_samples=16, permutations=20, bootstrap=20)
        with self.assertRaises(ValueError):
            study_config(sampling_mode="positive_temp")
        with self.assertRaises(ValueError):
            study_config(sampling_mode="greedy", positive_temp_spec=spec)
        good = study_config(sampling_mode="positive_temp", positive_temp_spec=spec)
        self.assertEqual(good.sampling.mode, "positive_temp")
        self.assertEqual(good.sampling.seed, spec["seed"])
        mismatched = dict(spec, temperature=0.5)
        with self.assertRaises(ValueError):
            study_config(
                sampling_mode="positive_temp",
                positive_temp_spec=mismatched,
                sampling=SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=spec["seed"], sampler="synthetic-categorical"),
            )
        bad_spec = dict(spec, n_samples=1)
        with self.assertRaises(ValueError):
            study_config(sampling_mode="positive_temp", positive_temp_spec=bad_spec)
        with self.assertRaises(ValueError):
            study_config(
                sampling_mode="positive_temp",
                positive_temp_spec=spec,
                sampling=SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=spec["seed"] + 1, sampler="synthetic-categorical"),
            )

    def test_diagnostic_config_validation(self):
        with self.assertRaises(ValueError):
            study_config(study_kind="verify_row_count_diagnostic", diagnostic_pairs=((4, 4),))
        with self.assertRaises(ValueError):
            study_config(study_kind="verify_row_count_diagnostic", diagnostic_pairs=((0, 1),))
        with self.assertRaises(ValueError):
            study_config(study_kind="verify_row_count_diagnostic", diagnostic_pairs=((1, 2),), diagnostic_overrides={"C": {}})
        with self.assertRaises(ValueError):
            study_config(study_kind="verify_row_count_diagnostic", diagnostic_pairs=((1, 2),), diagnostic_overrides={"B": "bad"})
        with self.assertRaises(ValueError):
            study_config(study_kind="verify_row_count_diagnostic", diagnostic_pairs=((1, 2),), sampling_mode="positive_temp", positive_temp_spec=_pt_spec(n_samples=16, permutations=20, bootstrap=20))
        config = study_config(study_kind="verify_row_count_diagnostic", diagnostic_pairs=((16, 17),))
        self.assertEqual(config.diagnostic_pairs, ((16, 17),))

    def test_default_synthetic_revision(self):
        first = default_synthetic_revision()
        second = default_synthetic_revision()
        self.assertEqual(first, second)
        for key in ("manifest_sha256", "runtime_git_tree_id", "runtime_commit", "base_pin", "base_pin_type", "diff_sha256", "runtime_tree_sha256"):
            self.assertIsNone(first[key])
        self.assertEqual(first["overlay"], "dev-synthetic-fixture")


class ScheduleTests(unittest.TestCase):
    def test_schedule_warmup_interleaving_and_counterbalancing(self):
        config = study_config(workload_ids=("coding_merge_spans", "prose_active"), pairings=(("drafting_off", "suffix_only"), ("suffix_only", "learned_dspine2_b8")))
        schedule = harness.build_schedule(config)
        warmups = [row for row in schedule if row["warmup"]]
        measured = [row for row in schedule if not row["warmup"]]
        self.assertEqual(len(warmups), 4)
        self.assertEqual(len(measured), 20)
        self.assertTrue(all(row["order"] == "AB" and not row["counterbalanced"] for row in warmups))
        self.assertTrue(all(row["warmup"] for row in schedule[:4]))
        # measured pairs are ordered by pair_index, then pairing, then workload
        self.assertEqual([row["pair_index"] for row in measured], [index for index in range(5) for _ in range(4)])
        for index in range(5):
            group = [row for row in measured if row["pair_index"] == index]
            self.assertEqual({row["order"] for row in group}, {"AB" if index % 2 == 0 else "BA"})
            self.assertEqual([row["workload_id"] for row in group], ["coding_merge_spans", "prose_active", "coding_merge_spans", "prose_active"])
            self.assertEqual([row["pairing"] for row in group], ["drafting_off_vs_suffix_only"] * 2 + ["suffix_only_vs_learned_dspine2_b8"] * 2)
        for row in measured:
            if row["order"] == "AB":
                self.assertEqual(row["execution"][0][0], "A")
                self.assertEqual(row["execution"][1][0], "B")
            else:
                self.assertEqual(row["execution"][0][0], "B")
                self.assertEqual(row["execution"][1][0], "A")
        self.assertTrue(all(row["counterbalanced"] for row in measured))

    def test_execution_order_matches_schedule_and_scope_keys(self):
        class RecordingRunner(SyntheticRunner):
            def __init__(self):
                super().__init__()
                self.requests = []

            def generate(self, request):
                self.requests.append(request)
                return super().generate(request)

        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            config = study_config(warmup=True)
            recording = RecordingRunner()
            summary = run_study(config, recording, outdir=Path(tmp) / "study")
            self.assertEqual(summary["record_count"], 5)
            self.assertEqual(len(recording.requests), 12)  # 6 pairs * 2 sides
            arms = [request.arm for request in recording.requests]
            self.assertEqual(
                arms,
                [
                    "drafting_off", "suffix_only",  # warmup AB
                    "drafting_off", "suffix_only",  # pair 0 AB
                    "suffix_only", "drafting_off",  # pair 1 BA
                    "drafting_off", "suffix_only",
                    "suffix_only", "drafting_off",
                    "drafting_off", "suffix_only",
                ],
            )
            for request in recording.requests:
                self.assertEqual(request.scope_key, f"test-study:{request.run_id.rsplit('-', 2)[0]}:isolated")
                self.assertEqual(request.selectors["suffix_store"], "reset_per_run")
                self.assertEqual(request.selectors["template_history"], "reset_per_run")


class StudyRunTests(unittest.TestCase):
    def test_full_synthetic_study_files_and_summary(self):
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "study"
            config = study_config()
            summary = run_study(config, SyntheticRunner(), outdir=outdir)
            self.assertEqual(summary["schema"], "hm-matched-study-v1")
            self.assertEqual(summary["record_count"], 5)
            self.assertEqual(summary["warmup_record_count"], 1)
            self.assertTrue(summary["synthetic"])
            self.assertTrue(summary["all_four_dimensions_present"])
            self.assertEqual(set(summary["dimensions"]), {"ttft", "decode", "cold_prefill", "parity"})
            for name in ("ttft", "decode", "cold_prefill"):
                self.assertEqual(summary["dimensions"][name]["status"], "missing")
            self.assertEqual(summary["dimensions"]["parity"]["status"], "not_run")
            self.assertEqual(summary["cells"], [])
            self.assertEqual(summary["retention"]["measured_pairs"], 5)
            self.assertEqual(summary["retention"]["runtime_pairs"], 0)
            self.assertEqual(summary["retention"]["host_fixture_pairs"], 5)
            self.assertEqual(summary["retention"]["warmup_pairs_retained"], 1)
            self.assertEqual(summary["retention"]["pairs_incomplete"], 0)
            self.assertEqual(summary["counterbalancing"], {"orders": {"AB": 3, "BA": 2}, "counterbalanced": True})
            self.assertEqual(summary["draft_state_reset_counts"], {"cleared": 6, "empty": 0, "not_reset": 0})
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["host_fixture"], 5)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["greedy_exact_match"], 0)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["missing_raw_token_ids"], 0)
            record_files = sorted((outdir / "records").glob("*.json"))
            warmup_files = sorted((outdir / "warmup").glob("*.json"))
            self.assertEqual(len(record_files), 5)
            self.assertEqual(len(warmup_files), 1)
            index_lines = (outdir / "index.jsonl").read_text(encoding="utf-8").strip().splitlines()
            warmup_index_lines = (outdir / "warmup-index.jsonl").read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(index_lines), 5)
            self.assertEqual(len(warmup_index_lines), 1)
            self.assertEqual(summary["index_sha256"], hashlib.sha256((outdir / "index.jsonl").read_bytes()).hexdigest())
            self.assertEqual(summary["warmup_index_sha256"], hashlib.sha256((outdir / "warmup-index.jsonl").read_bytes()).hexdigest())
            self.assertEqual(summary["schedule_sha256"], hashlib.sha256((outdir / "schedule.json").read_bytes()).hexdigest())
            for line in index_lines:
                row = json.loads(line)
                record_path = outdir / row["file"]
                self.assertTrue(record_path.exists())
                self.assertEqual(row["sha256"], hashlib.sha256(record_path.read_bytes()).hexdigest())
                record = read_json(record_path)
                schema.validate_record(record)
                self.assertEqual(record["record_type"], "host_fixture")
                self.assertEqual(record["comparison"]["parity_verdict"], "not_run")
                self.assertIsNone(record["comparison"]["greedy_exact_match"])
                self.assertIsNone(record["comparison"]["positive_temp"])
                self.assertTrue(record["extras"]["fixture_model"])
                self.assertIs(record["extras"]["reached_runtime_branches"], False)
                self.assertIs(record["extras"]["timing_measured"], False)
                self.assertTrue(record["extras"]["fixture_synthetic_equality"])
                fixture = record["extras"]["fixture_synthetic_comparison"]
                self.assertEqual(fixture["parity_verdict"], "established")
                self.assertTrue(fixture["greedy_exact_match"])
                self.assertEqual(record["controls"]["draft_state_reset"]["suffix_store"], "cleared")
                self.assertEqual(record["controls"]["draft_state_reset"]["template_history"], "reset")
                self.assertIn(":isolated", record["controls"]["draft_state_reset"]["scope_key"])
                self.assertEqual(record["extras"]["study_id"], "test-study")
                self.assertFalse(record["extras"]["warmup"])
                self.assertTrue(record["extras"]["synthetic"])
                self.assertEqual(record["extras"]["options_provenance"]["HIP_GRAPHS"]["provenance"], "explicit in installed options.json")
                for side_label in ("A", "B"):
                    side = record["sides"][side_label]
                    self.assertTrue(side["raw_token_ids_retained"])
                    self.assertTrue(side["steps_instrumented"])
                    self.assertEqual(side["tokens_committed"], len(side["tokens"]))
                    artifact = outdir / side["artifact_path"]
                    self.assertTrue(artifact.exists())
                    self.assertEqual(side["artifact_sha256"], hashlib.sha256(artifact.read_bytes()).hexdigest())
                    artifact_payload = read_json(artifact)
                    self.assertEqual(artifact_payload["result"]["tokens"], side["tokens"])
                self.assertTrue(record["extras"]["draft_source_by_step"]["A"])
                self.assertTrue(record["extras"]["draft_source_by_step"]["B"])
            self.assertTrue(read_json(outdir / "study-summary.json")["all_four_dimensions_present"])
            with self.assertRaises(FileExistsError):
                run_study(config, SyntheticRunner(), outdir=outdir)

    def test_two_pairings_and_learned_arm(self):
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir2 = Path(tmp) / "study2"
            config = study_config(pairings=(("drafting_off", "suffix_only"), ("suffix_only", "learned_dspine2_b8")))
            summary2 = run_study(config, SyntheticRunner(), outdir=outdir2)
            self.assertEqual(summary2["record_count"], 10)
            self.assertEqual(summary2["warmup_record_count"], 2)
            records = [read_json(path) for path in sorted((outdir2 / "records").glob("*.json"))]
            toggles = {record["controls"]["toggled_setting"] for record in records}
            self.assertEqual(toggles, {"spec_enabled", "dspine2_k"})
            learned_records = [record for record in records if record["sides"]["B"]["label"] == "learned_dspine2_b8"]
            self.assertEqual(len(learned_records), 5)
            for record in learned_records:
                schema.validate_record(record)
                selectors_a = record["controls"]["mode_selectors"]["A"]
                selectors_b = record["controls"]["mode_selectors"]["B"]
                changed = [key for key in selectors_a if selectors_a[key] != selectors_b[key]]
                self.assertEqual(changed, ["dspine2_k"])
                self.assertEqual(selectors_b["dspine2_k"], 8)
                self.assertEqual(selectors_b["spec_max_active"], 3)
                self.assertEqual(record["record_type"], "host_fixture")
                self.assertEqual(record["comparison"]["parity_verdict"], "not_run")
                self.assertEqual(record["extras"]["fixture_synthetic_comparison"]["parity_verdict"], "established")
                self.assertIn("mixed", {step["draft_source"] for step in record["sides"]["B"]["steps"]})
            self.assertEqual(summary2["cells"], [])
            self.assertEqual(summary2["retention"]["host_fixture_pairs"], 10)
            self.assertEqual(summary2["retention"]["runtime_pairs"], 0)

    def test_failed_and_held_runs_are_retained(self):
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            failed_dir = Path(tmp) / "failed"
            summary = run_study(study_config(), SyntheticRunner(faults={"suffix_only": {"kind": "error"}}), outdir=failed_dir)
            self.assertEqual(summary["record_count"], 5)
            self.assertEqual(summary["retention"]["sides_completed"], 5)
            self.assertEqual(summary["retention"]["sides_failed"], 5)
            self.assertEqual(summary["retention"]["pairs_incomplete"], 5)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["host_fixture"], 5)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["greedy_incomplete"], 0)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["missing_raw_token_ids"], 0)
            self.assertEqual(summary["cells"], [])
            index_rows = [json.loads(line) for line in (failed_dir / "index.jsonl").read_text().splitlines()]
            self.assertEqual(len(index_rows), 5)
            self.assertTrue(all(row["record_type"] == "host_fixture" and row["parity_verdict"] == "not_run" for row in index_rows))
            arm_row = next(arm for cell in summary["cells"] for arm in cell["arms"].values()) if summary["cells"] else None
            self.assertIsNone(arm_row)

            held_dir = Path(tmp) / "held"
            held_summary = run_study(study_config(), SyntheticRunner(faults={"suffix_only": {"kind": "memory_hold"}}), outdir=held_dir)
            self.assertEqual(held_summary["retention"]["sides_held"], 5)
            self.assertEqual(held_summary["retention"]["sides_failed"], 0)
            self.assertEqual(held_summary["dimensions"]["parity"]["counts"]["host_fixture"], 5)

    def test_divergence_classification_in_records_and_index(self):
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "div"
            summary = run_study(
                study_config(),
                SyntheticRunner(faults={"suffix_only": {"kind": "kernel_selection", "diverge_at": 2}}),
                outdir=outdir,
            )
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["host_fixture"], 5)
            for path in sorted((outdir / "records").glob("*.json")):
                record = read_json(path)
                schema.validate_record(record)
                self.assertEqual(record["record_type"], "host_fixture")
                comparison = record["comparison"]
                self.assertIsNone(comparison["greedy_exact_match"])
                self.assertIsNone(comparison["first_divergent_index"])
                self.assertEqual(comparison["parity_verdict"], "not_run")
                fixture = record["extras"]["fixture_synthetic_comparison"]
                self.assertFalse(fixture["greedy_exact_match"])
                self.assertEqual(fixture["first_divergent_index"], 2)
                self.assertEqual(fixture["parity_verdict"], "failed")
                self.assertEqual(fixture["divergence"]["class"], "arithmetic")
                self.assertEqual(fixture["divergence"]["confidence"], "proven")
                evidence = fixture["divergence"]["evidence"]
                self.assertTrue(evidence["arithmetic"]["kernel_selection"])
                self.assertIn("row_count_diff", evidence["arithmetic"])
            rows = [json.loads(line) for line in (outdir / "index.jsonl").read_text().splitlines()]
            self.assertTrue(all(row["record_type"] == "host_fixture" and row["parity_verdict"] == "not_run" for row in rows))

    def test_runner_without_raw_ids_or_steps_records_incomplete(self):
        class TextOnlyBackend:
            def identity(self):
                return {"model": "text-only-controller"}

            def generate_raw(self, request):
                return {
                    "text": "visible answer that must never be tokenized",
                    "stop_reason": "eos",
                    "first_visible_ms": 42.0,
                    "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": request.scope_key},
                }

        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "degraded"
            adapter = RecoveryControllerRunner(TextOnlyBackend())
            summary = run_study(study_config(), adapter, outdir=outdir)
            self.assertEqual(summary["record_count"], 5)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["host_fixture"], 5)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["missing_raw_token_ids"], 0)
            self.assertEqual(summary["draft_state_reset_counts"]["cleared"], 6)
            for path in sorted((outdir / "records").glob("*.json")):
                record = read_json(path)
                schema.validate_record(record)
                self.assertEqual(record["record_type"], "host_fixture")
                self.assertIsNone(record["comparison"]["greedy_exact_match"])
                self.assertIsNone(record["comparison"]["first_divergent_index"])
                self.assertEqual(record["comparison"]["parity_verdict"], "not_run")
                self.assertIn("raw_token_ids", record["comparison"]["missing_evidence"])
                for label in ("A", "B"):
                    self.assertFalse(record["sides"][label]["raw_token_ids_retained"])
                    self.assertIsNone(record["sides"][label]["tokens"])
                    self.assertFalse(record["sides"][label]["steps_instrumented"])
                    self.assertIsNone(record["sides"][label]["steps"])
                self.assertIn("step_metadata", record["extras"]["sides"]["A"]["missing_evidence"])
                self.assertIn("raw_token_ids", record["extras"]["sides"]["A"]["missing_evidence"])

    def test_unconfirmed_reset_protocol_is_recorded_not_assumed(self):
        class NoResetBackend:
            def identity(self):
                return {"model": "no-reset-controller"}

            def generate_raw(self, request):
                return {"token_ids": [11, 12], "text": "x", "stop_reason": "eos"}

        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "reset"
            summary = run_study(study_config(), RecoveryControllerRunner(NoResetBackend()), outdir=outdir)
            self.assertEqual(summary["draft_state_reset_counts"]["not_reset"], 6)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["controls"]["draft_state_reset"]["suffix_store"], "not_reset")
            self.assertEqual(record["controls"]["draft_state_reset"]["template_history"], "not_reset")
            self.assertIn("reset_protocol_unconfirmed", record["extras"]["sides"]["A"]["missing_evidence"])
            self.assertIn("step_metadata", record["extras"]["sides"]["A"]["missing_evidence"])

    def test_no_steps_fault_keeps_steps_null_and_exact_match(self):
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "nosteps"
            summary = run_study(study_config(), SyntheticRunner(faults={"suffix_only": {"kind": "no_steps"}}), outdir=outdir)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["host_fixture"], 5)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertTrue(record["extras"]["fixture_synthetic_comparison"]["greedy_exact_match"])
            self.assertFalse(record["sides"]["B"]["steps_instrumented"])
            self.assertIsNone(record["sides"]["B"]["steps"])
            self.assertIn("step_metadata", record["extras"]["sides"]["B"]["missing_evidence"])

    def test_nemochonk_target_and_identity_extras(self):
        identity = {
            "model": "nemochonk-flash-422b-a24b-gguf",
            "nemochonk": {"splits": 6, "split_bytes": 248580531456, "projector": "bf16_rank2", "gguf_output_head": True},
        }
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "nemo"
            config = study_config(target="nemochonk", identity=identity)
            self.assertEqual(config.pairings, (("native_drafting_off", "reference_runtime"),))
            summary = run_study(config, SyntheticRunner(model_name="synthetic-nemochonk"), outdir=outdir)
            self.assertEqual(summary["target"], "nemochonk")
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["target"], "nemochonk")
            self.assertEqual(record["extras"]["identity"]["model"], identity["model"])
            self.assertEqual(record["extras"]["identity"]["nemochonk"], identity["nemochonk"])
            self.assertIn("synthetic", record["extras"]["identity"])
            self.assertNotIn("nemochonk_endpoint", record["extras"])


class PositiveTempStudyTests(unittest.TestCase):
    def test_positive_temp_equivalence_study(self):
        n_samples = 64
        spec = _pt_spec(n_samples=n_samples, margin=0.95)
        sampling = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=spec["seed"], sampler=spec["sampler"])
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "pt"
            config = study_config(
                sampling_mode="positive_temp",
                positive_temp_spec=spec,
                sampling=sampling,
                resamples=20,
                synthetic=False,
                revision=_runtime_revision(),
            )
            summary = run_study(config, RecordedSyntheticRunner(), outdir=outdir)
            self.assertEqual(summary["record_count"], 5)
            counts = summary["dimensions"]["parity"]["counts"]
            self.assertEqual(counts["positive_temp_pass"], 5)
            self.assertEqual(counts["positive_temp_diagnostic_only"], 5)
            self.assertEqual(counts["statistical_non_rejection_only"], 5)
            self.assertEqual(counts["equivalence_established"], 0)
            self.assertEqual(counts["greedy_exact_match"], 0)
            self.assertEqual(counts["greedy_not_run"], 0)
            self.assertEqual(counts["host_fixture"], 0)
            self.assertTrue(summary["all_four_dimensions_present"])
            self.assertEqual(summary["dimensions"]["parity"]["status"], "not_run")
            all_scopes = set()
            for path in sorted((outdir / "records").glob("*.json")):
                record = read_json(path)
                schema.validate_record(record)
                comparison = record["comparison"]
                self.assertIsNone(comparison["greedy_exact_match"])
                self.assertIsNone(comparison["first_divergent_index"])
                self.assertEqual(record["record_type"], "positive_temp_probe")
                self.assertEqual(comparison["positive_temp"]["verdict"], "pass")
                self.assertEqual(comparison["parity_verdict"], "not_run")
                self.assertFalse(record["extras"]["positive_temp_details"]["equivalence_established"])
                self.assertTrue(record["extras"]["positive_temp_details"]["diagnostic_only"])
                self.assertTrue(record["extras"]["positive_temp_details"]["equivalence_test_passed"])
                self.assertTrue(record["extras"]["positive_temp_details"]["statistical_evidence_only"])
                self.assertIn("positive_temp_probe_diagnostic_only", comparison["missing_evidence"])
                self.assertIn("sampled_parity_not_cleared", comparison["missing_evidence"])
                self.assertNotIn("equivalence_not_established", comparison["missing_evidence"])
                self.assertEqual(record["extras"]["positive_temp_sample_definition"]["position"], 0)
                self.assertEqual(record["extras"]["binding"]["pair"]["missing"], [])
                for label in ("A", "B"):
                    self.assertEqual(record["sides"][label]["sampling"]["mode"], "positive_temp")
                    self.assertEqual(record["sides"][label]["sampling"]["temperature"], 0.7)
                    self.assertEqual(record["sides"][label]["sampling"]["top_p"], 0.95)
                    extras = record["extras"]["sides"][label]
                    self.assertEqual(extras["positive_temp_sample_count"], n_samples)
                    self.assertEqual(len(extras["positive_temp_seeds"]), n_samples)
                    self.assertEqual(len(extras["positive_temp_samples"]), n_samples)
                    self.assertEqual(len(extras["positive_temp_first_tokens"]), n_samples)
                    self.assertEqual(len(extras["positive_temp_sample_scopes"]), n_samples)
                    self.assertEqual(len(set(extras["positive_temp_sample_scopes"])), n_samples)
                    all_scopes.update(extras["positive_temp_sample_scopes"])
                    self.assertTrue(all(scope.endswith(":isolated") for scope in extras["positive_temp_sample_scopes"]))
                    self.assertEqual(len(extras["positive_temp_controller_evidence"]), n_samples)
                    for sample_index, evidence in enumerate(extras["positive_temp_controller_evidence"]):
                        self.assertEqual(evidence["sampling"]["seed"], extras["positive_temp_seeds"][sample_index])
                        self.assertEqual(evidence["max_new_tokens"], record["workload"]["max_new_tokens"])
                        self.assertIn(f"-s{sample_index}", evidence["receipt_reference"])
                        self.assertIn(f"-s{sample_index}", evidence["fresh_launch_receipt_reference"])
                        self.assertIn(f"-s{sample_index}", evidence["restoration_receipt_reference"])
                        self.assertIn(f"-s{sample_index}", evidence["reset_receipt_reference"])
                    self.assertTrue(extras["positive_temp_sample_evidence"])
                    self.assertTrue(all(item["reset_confirmed"] for item in extras["positive_temp_sample_evidence"]))
                    self.assertTrue(all(item["binding_errors"] == [] for item in extras["positive_temp_sample_evidence"]))
                    self.assertEqual(len(record["extras"]["binding"][label]["sample_controller_evidence"]), n_samples)
                    artifact = read_json(outdir / record["sides"][label]["artifact_path"])
                    self.assertEqual(len(artifact["samples"]), n_samples)
                    self.assertEqual([sample["request"]["probe_sample_index"] for sample in artifact["samples"]], list(range(n_samples)))
                    self.assertEqual([sample["request"]["scope_key"] for sample in artifact["samples"]], extras["positive_temp_sample_scopes"])
                seeds_a = record["extras"]["sides"]["A"]["positive_temp_seeds"]
                seeds_b = record["extras"]["sides"]["B"]["positive_temp_seeds"]
                schedule_row = next(item for item in read_json(outdir / "schedule.json")["schedule"] if item["pair_id"] == record["pair_id"])
                self.assertEqual(seeds_a, schedule_row["positive_temp_seeds"]["A"])
                self.assertEqual(seeds_b, schedule_row["positive_temp_seeds"]["B"])
                self.assertEqual(seeds_a[0], spec["seed"] + (record["controls"]["pair_index"] + 1) * 2 * n_samples)
                self.assertEqual(seeds_b[0], seeds_a[0] + n_samples)
                self.assertFalse(set(seeds_a) & set(seeds_b))
                self.assertFalse(record["sides"]["A"]["steps_instrumented"])
                self.assertIsNone(record["sides"]["A"]["steps"])
            self.assertEqual(len(all_scopes), 5 * 2 * n_samples)
            schedule = read_json(outdir / "schedule.json")["schedule"]
            schedule_seeds = []
            for entry in schedule:
                schedule_seeds.extend(entry["positive_temp_seeds"]["A"])
                schedule_seeds.extend(entry["positive_temp_seeds"]["B"])
            self.assertEqual(len(set(schedule_seeds)), len(schedule_seeds))

    def test_positive_temp_bias_fails(self):
        spec = _pt_spec(test_id="pt-bias", n_samples=64, margin=0.2)
        sampling = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=spec["seed"], sampler=spec["sampler"])
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "bias"
            config = study_config(
                sampling_mode="positive_temp",
                positive_temp_spec=spec,
                sampling=sampling,
                resamples=20,
                synthetic=False,
                revision=_runtime_revision(),
            )
            summary = run_study(
                config,
                RecordedSyntheticRunner(faults={"suffix_only": {"positive_temp_weights": [0.05, 0.15, 0.25, 0.55]}}),
                outdir=outdir,
            )
            counts = summary["dimensions"]["parity"]["counts"]
            self.assertEqual(counts["positive_temp_fail"], 5)
            self.assertEqual(counts["positive_temp_pass"], 0)
            self.assertEqual(counts["positive_temp_diagnostic_only"], 5)
            self.assertEqual(counts["equivalence_established"], 0)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["comparison"]["positive_temp"]["verdict"], "fail")
            self.assertEqual(record["comparison"]["parity_verdict"], "not_run")
            self.assertIn("sampled_parity_not_cleared", record["comparison"]["missing_evidence"])
            self.assertFalse(record["extras"]["positive_temp_details"]["equivalence_test_passed"])
            self.assertFalse(record["extras"]["positive_temp_details"]["equivalence_established"])
            self.assertFalse(record["extras"]["positive_temp_details"]["statistical_evidence_only"])

    def test_positive_temp_synthetic_fixture_is_host_fixture(self):
        spec = _pt_spec(test_id="pt-host-fixture", n_samples=32, margin=0.3, permutations=50, bootstrap=50)
        sampling = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=spec["seed"], sampler=spec["sampler"])
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "pt-fixture"
            config = study_config(sampling_mode="positive_temp", positive_temp_spec=spec, sampling=sampling, resamples=20)
            summary = run_study(config, SyntheticRunner(), outdir=outdir)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["host_fixture"], 5)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["record_type"], "host_fixture")
            self.assertIsNone(record["comparison"]["positive_temp"])
            self.assertEqual(record["comparison"]["parity_verdict"], "not_run")
            self.assertEqual(record["extras"]["fixture_synthetic_probe"]["verdict"], "pass")
            self.assertIs(record["extras"]["fixture_synthetic_probe"]["details"]["equivalence_established"], False)
            self.assertIs(record["extras"]["fixture_synthetic_probe"]["details"]["equivalence_test_passed"], True)
            self.assertIs(record["extras"]["timing_measured"], False)

    def test_positive_temp_failed_sample_is_not_run_incomplete(self):
        spec = _pt_spec(test_id="pt-failed", n_samples=32, margin=0.2, permutations=50, bootstrap=50)
        sampling = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=spec["seed"], sampler=spec["sampler"])
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "failed"
            config = study_config(
                sampling_mode="positive_temp",
                positive_temp_spec=spec,
                sampling=sampling,
                resamples=20,
                synthetic=False,
                revision=_runtime_revision(),
            )
            summary = run_study(config, RecordedSyntheticRunner(faults={"suffix_only": {"kind": "error"}}), outdir=outdir)
            counts = summary["dimensions"]["parity"]["counts"]
            self.assertEqual(counts["positive_temp_not_run"], 5)
            self.assertEqual(summary["retention"]["sides_failed"], 5)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["comparison"]["positive_temp"]["verdict"], "not_run")
            self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
            self.assertIn("positive_temp_samples", record["comparison"]["missing_evidence"])
            self.assertFalse(record["extras"]["positive_temp_details"]["equivalence_test_passed"])
            self.assertFalse(record["extras"]["positive_temp_details"]["equivalence_established"])

    def test_positive_temp_missing_reset_on_later_sample_aggregates_not_reset(self):
        class MissingLaterResetRunner(SyntheticRunner):
            def generate(self, request):
                result = super().generate(request)
                if request.run_id.endswith("-s1"):
                    result.reset_protocol = {}
                    return result.normalize()
                return result

        spec = _pt_spec(test_id="pt-later-reset", n_samples=8, margin=0.3, permutations=50, bootstrap=50)
        sampling = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=spec["seed"], sampler=spec["sampler"])
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "later-reset"
            config = study_config(
                sampling_mode="positive_temp",
                positive_temp_spec=spec,
                sampling=sampling,
                resamples=20,
                synthetic=True,
            )
            summary = run_study(config, MissingLaterResetRunner(), outdir=outdir)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["record_type"], "host_fixture")
            self.assertEqual(record["controls"]["draft_state_reset"]["suffix_store"], "not_reset")
            self.assertEqual(record["controls"]["draft_state_reset"]["template_history"], "not_reset")
            self.assertIn("reset_protocol_unconfirmed", record["extras"]["binding"]["pair"]["missing"])
            self.assertIn("reset_protocol_unconfirmed", record["comparison"]["missing_evidence"])
            self.assertIn("reset_protocol_unconfirmed", record["extras"]["sides"]["A"]["missing_evidence"])
            self.assertIn("reset_protocol_unconfirmed", record["extras"]["sides"]["B"]["missing_evidence"])
            for label in ("A", "B"):
                evidence = record["extras"]["sides"][label]["positive_temp_sample_evidence"]
                self.assertEqual(len(evidence), 8)
                self.assertFalse(evidence[1]["reset_confirmed"])
                self.assertTrue(all(item["reset_confirmed"] for index, item in enumerate(evidence) if index != 1))
                scopes = record["extras"]["sides"][label]["positive_temp_sample_scopes"]
                self.assertEqual(len(set(scopes)), 8)
                self.assertTrue(all(":isolated" in scope for scope in scopes))
            self.assertEqual(summary["draft_state_reset_counts"].get("not_reset"), 6)

    def test_positive_temp_shared_fresh_launch_is_not_independent(self):
        class SharedFreshLaunchRunner(SyntheticRunner):
            def _controller_evidence(self, request):
                evidence = SyntheticRunner._controller_evidence(request)
                evidence["fresh_launch_receipt_reference"] = "launch:shared"
                return evidence

        spec = _pt_spec(test_id="pt-shared-fresh", n_samples=8, margin=0.3, permutations=50, bootstrap=50)
        sampling = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=spec["seed"], sampler=spec["sampler"])
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "shared-fresh"
            config = study_config(
                sampling_mode="positive_temp",
                positive_temp_spec=spec,
                sampling=sampling,
                resamples=20,
                synthetic=True,
            )
            run_study(config, SharedFreshLaunchRunner(), outdir=outdir)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["record_type"], "host_fixture")
            self.assertIn("fresh_launch_not_independent", record["extras"]["binding"]["pair"]["missing"])
            self.assertIn("fresh_launch_not_independent", record["comparison"]["missing_evidence"])
            self.assertIn("fresh_launch_not_independent", record["extras"]["sides"]["A"]["missing_evidence"])
            self.assertIn("fresh_launch_not_independent", record["extras"]["sides"]["B"]["missing_evidence"])
            self.assertEqual(record["extras"]["binding"]["A"]["sample_controller_evidence"][0]["fresh_launch_receipt_reference"], "launch:shared")

    def test_positive_temp_sample_controller_evidence_missing_is_incomplete(self):
        class MissingSampleEvidenceRunner(RecordedSyntheticRunner):
            def generate(self, request):
                result = super().generate(request)
                if request.run_id.endswith("-A-drafting_off-s1"):
                    result.controller_evidence = {}
                    return result.normalize()
                return result

        spec = _pt_spec(test_id="pt-evidence", n_samples=8, margin=0.3, permutations=50, bootstrap=50)
        sampling = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=spec["seed"], sampler=spec["sampler"])
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "evidence"
            config = study_config(
                sampling_mode="positive_temp",
                positive_temp_spec=spec,
                sampling=sampling,
                resamples=20,
                synthetic=False,
                revision=_runtime_revision(),
            )
            summary = run_study(config, MissingSampleEvidenceRunner(), outdir=outdir)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["record_type"], "positive_temp_probe")
            self.assertEqual(record["comparison"]["positive_temp"]["verdict"], "not_run")
            self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
            self.assertIn("controller_evidence_missing", record["extras"]["binding"]["pair"]["missing"])
            self.assertIn("controller_evidence_missing", record["comparison"]["missing_evidence"])
            evidence = record["extras"]["sides"]["A"]["positive_temp_controller_evidence"]
            self.assertEqual(len(evidence), 8)
            self.assertEqual(evidence[1], {})
            self.assertTrue(all(item for index, item in enumerate(evidence) if index != 1))
            self.assertEqual(len(record["extras"]["binding"]["A"]["sample_controller_evidence"]), 8)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["positive_temp_not_run"], 5)


class P5PrefillSupportTests(unittest.TestCase):
    def test_prefill_cold_study_uses_file_backed_prompt_and_cold_cache(self):
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "p5-cold"
            config = study_config(
                study_id="p5-cold-test",
                workload_ids=("prefill_cold_131072",),
                pair_count=5,
                resamples=20,
                synthetic=True,
            )
            summary = run_study(config, SyntheticRunner(), outdir=outdir)
            self.assertEqual(summary["record_count"], 5)
            self.assertTrue(summary["all_four_dimensions_present"])
            for path in sorted((outdir / "records").glob("*.json")):
                record = read_json(path)
                schema.validate_record(record)
                workload = record["workload"]
                self.assertEqual(workload["kind"], "prefill_cold")
                self.assertIsNone(workload["prompt_token_ids"])
                self.assertEqual(workload["prompt_token_count"], 131072)
                self.assertEqual(workload["prompt_token_ids_file"], "workloads/prefill_cold_131072.prompt.json")
                self.assertRegex(workload["prompt_token_ids_file_sha256"], r"^[0-9a-f]{64}$")
                self.assertRegex(workload["prompt_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(record["controls"]["cache_state"]["prefix_cache"], "cold")
                self.assertEqual(record["controls"]["cache_state"]["warm_prefix_tokens"], 0)
                self.assertTrue(record["controls"]["cache_state"]["cold_evidence"])
                for label in ("A", "B"):
                    side = record["sides"][label]
                    self.assertEqual(side["prompt_tokens_consumed"], 131072)
                    self.assertFalse(side["truncated_input"])
                    self.assertIs(side["answer_key_match"], False)
                    self.assertEqual(side["sampling"]["mode"], "greedy")
                p5_eval = record["extras"]["p5_target_evaluation"]
                self.assertEqual(p5_eval["kind"], "prefill_cold")
                self.assertEqual(p5_eval["target_first_visible_ms"], 60000)
                self.assertTrue(p5_eval["A"]["within_target"])
                self.assertTrue(p5_eval["B"]["within_target"])
                artifact = read_json(outdir / record["sides"]["A"]["artifact_path"])
                self.assertIsNone(artifact["request"]["prompt_token_ids"])
                self.assertEqual(artifact["request"]["prompt_token_count"], 131072)
                self.assertEqual(artifact["request"]["prefix_cache"], "cold")
                side_extras = record["extras"]["sides"]["A"]
                self.assertEqual(side_extras["performance"]["prefill"]["cached_tokens"], 0)
                self.assertIsNotNone(side_extras["performance"]["prefill"]["cold_prefill_tokens_per_s"])
                self.assertIn("prefill_cold_131072", record["extras"]["prompt_files"])
            prompt_file = outdir / "workloads" / "prefill_cold_131072.prompt.json"
            self.assertTrue(prompt_file.exists())
            self.assertEqual(prompt_file.stat().st_mode & 0o777, 0o600)
            self.assertEqual(hashlib.sha256(prompt_file.read_bytes()).hexdigest(), record["workload"]["prompt_token_ids_file_sha256"])
            prompt_payload = json.loads(prompt_file.read_text(encoding="utf-8"))
            prompt_ids = prompt_payload["token_ids"] if isinstance(prompt_payload, dict) else prompt_payload
            self.assertEqual(len(prompt_ids), 131072)
            self.assertEqual(summary["dimensions"]["cold_prefill"]["status"], "missing")
            self.assertEqual(summary["dimensions"]["cold_prefill"]["excluded_cached_or_truncated"], 0)
            self.assertEqual(summary["dimensions"]["parity"]["status"], "not_run")
            self.assertEqual(summary["cells"], [])

    def test_tool_return_warm_requires_guarded_warm_hit_and_is_not_counted_as_cold(self):
        cache_state = {"prefix_cache": "warm_prefix_hit", "warm_prefix_tokens": 4096, "cold_evidence": ""}
        cache_details = {"guarded_path": True, "verified_prefix_cache_hit": True}
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            with self.assertRaises(ValueError):
                run_study(study_config(study_id="bad", workload_ids=("tool_return_warm_8192",)), SyntheticRunner(), outdir=Path(tmp) / "bad1")
            with self.assertRaises(ValueError):
                run_study(
                    study_config(study_id="bad", workload_ids=("tool_return_warm_8192",), cache_state=cache_state, cache_details={"guarded_path": True}),
                    SyntheticRunner(),
                    outdir=Path(tmp) / "bad2",
                )
            with self.assertRaises(ValueError):
                run_study(
                    study_config(study_id="bad", workload_ids=("prefill_cold_131072",), cache_state=cache_state, cache_details=cache_details),
                    SyntheticRunner(),
                    outdir=Path(tmp) / "bad3",
                )
            with self.assertRaises(ValueError):
                run_study(
                    study_config(
                        study_id="bad",
                        workload_ids=("tool_return_warm_8192",),
                        cache_state={"prefix_cache": "warm_prefix_hit", "warm_prefix_tokens": 100, "cold_evidence": ""},
                        cache_details=cache_details,
                    ),
                    SyntheticRunner(),
                    outdir=Path(tmp) / "bad4",
                )
            outdir = Path(tmp) / "p5-warm"
            config = study_config(
                study_id="p5-warm-test",
                workload_ids=("tool_return_warm_8192",),
                cache_state=cache_state,
                cache_details=cache_details,
                pair_count=5,
                resamples=20,
                synthetic=True,
            )
            summary = run_study(config, SyntheticRunner(), outdir=outdir)
            self.assertEqual(summary["record_count"], 5)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["workload"]["kind"], "tool_return_warm")
            self.assertEqual(record["workload"]["prompt_token_count"], 8192)
            self.assertEqual(record["controls"]["cache_state"], cache_state)
            self.assertEqual(record["extras"]["cache_details"], cache_details)
            for label in ("A", "B"):
                side = record["sides"][label]
                self.assertEqual(side["prompt_tokens_consumed"], 8192)
                self.assertFalse(side["truncated_input"])
                performance = record["extras"]["sides"][label]["performance"]
                self.assertEqual(performance["prefill"]["cached_tokens"], 4096)
                self.assertEqual(performance["prefill"]["new_prefill_tokens"], 4096)
                self.assertIsNone(performance["prefill"]["cold_prefill_tokens_per_s"])
                self.assertIsNone(performance["ttft"]["cold_ms"])
                self.assertIsNotNone(performance["ttft"]["warm_prefix_ms"])
                self.assertIsNotNone(record["sides"][label]["first_visible_ms"])
                self.assertLess(record["sides"][label]["first_visible_ms"], 500)
            p5_eval = record["extras"]["p5_target_evaluation"]
            self.assertEqual(p5_eval["kind"], "tool_return_warm")
            self.assertEqual(p5_eval["target_first_visible_ms"], 500)
            self.assertTrue(p5_eval["A"]["within_target"])
            self.assertTrue(p5_eval["B"]["within_target"])
            self.assertEqual(summary["dimensions"]["cold_prefill"]["status"], "missing")
            self.assertEqual(summary["dimensions"]["cold_prefill"]["excluded_cached_or_truncated"], 0)
            self.assertEqual(summary["dimensions"]["parity"]["status"], "not_run")
            self.assertEqual(summary["cells"], [])
            self.assertEqual(summary["retention"]["host_fixture_pairs"], 5)
            self.assertTrue((outdir / "workloads" / "tool_return_warm_8192.prompt.json").exists())

    def test_prompt_derived_answer_key_match_is_recorded(self):
        workload = workloads.workload_by_id("prefill_cold_131072")
        marker = workload.task["accepted"][0]

        class MarkerBackend:
            def identity(self):
                return {"model": "marker-controller"}

            def generate_raw(self, request):
                return {
                    "token_ids": [11, 12],
                    "text": marker,
                    "stop_reason": "eos",
                    "prompt_tokens_consumed": len(request.prompt_token_ids),
                    "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": request.scope_key},
                }

        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "p5-key"
            config = study_config(
                study_id="p5-key-test",
                workload_ids=("prefill_cold_131072",),
                pair_count=5,
                resamples=20,
                synthetic=True,
            )
            summary = run_study(config, RecoveryControllerRunner(MarkerBackend()), outdir=outdir)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["host_fixture"], 5)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertIs(record["sides"]["A"]["answer_key_match"], True)
            self.assertIs(record["sides"]["B"]["answer_key_match"], True)
            self.assertIs(record["extras"]["sides"]["A"]["answer_key_match"], True)
            self.assertEqual(record["record_type"], "host_fixture")
            self.assertEqual(record["comparison"]["parity_verdict"], "not_run")
            self.assertEqual(record["extras"]["fixture_synthetic_comparison"]["parity_verdict"], "established")




class HarnessBindingRegressionTests(unittest.TestCase):
    def test_hex_summary_only_runner_cannot_establish_parity(self):
        class HexSummaryOnlyRunner(SyntheticRunner):
            def _controller_evidence(self, request):
                return {"matched_summary_sha256": "a" * 64}

            def _perf(self, **kwargs):
                return {}

            def _reset_protocol(self, request):
                return {"suffix_store": "not_reset", "template_history": "not_reset", "scope_key": request.scope_key or "synthetic-default"}

        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "hex-only"
            config = study_config(pair_count=5, warmup=False, synthetic=False, revision=_runtime_revision())
            summary = run_study(config, HexSummaryOnlyRunner(), outdir=outdir)
            self.assertEqual(summary["record_count"], 5)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["record_type"], "matched_pair")
            self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
            self.assertNotEqual(record["comparison"]["parity_verdict"], "established")
            self.assertEqual(record["controls"]["draft_state_reset"]["suffix_store"], "not_reset")
            missing = record["comparison"]["missing_evidence"]
            for item in (
                "budget_binding_missing",
                "sampling_binding_missing",
                "revision_binding_missing",
                "selectors_binding_missing",
                "cache_state_unobserved",
                "reset_protocol_unconfirmed",
                "fresh_launch_receipt_unrecorded",
                "restoration_receipt_unrecorded",
                "controller_receipt_unrecorded",
                "reset_receipt_unrecorded",
            ):
                self.assertIn(item, missing)
            self.assertIn("matched_summary_sha256", record["extras"]["binding"]["pair"]["missing"])
            self.assertIn("unrecorded", record["controls"]["controller"]["receipt_ref"])
            self.assertIn("unrecorded", record["controls"]["controller"]["fresh_launch_ref"])
            self.assertIn("unrecorded", record["controls"]["controller"]["restoration_receipt_ref"])

    def test_missing_observed_prompt_ids_or_consumed_count_are_rejected(self):
        class MissingPromptObservationRunner(RecordedSyntheticRunner):
            def generate(self, request):
                result = super().generate(request)
                if request.run_id.endswith("-A-drafting_off"):
                    result.observed_prompt_token_ids = None
                    return result.normalize()
                if request.run_id.endswith("-B-suffix_only"):
                    result.prompt_tokens_consumed = len(request.prompt_token_ids) - 1
                    return result.normalize()
                return result

        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "prompt-binding"
            config = study_config(pair_count=5, warmup=False, synthetic=False, revision=_runtime_revision())
            run_study(config, MissingPromptObservationRunner(), outdir=outdir)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
            self.assertIn("prompt_token_ids_unobserved", record["comparison"]["missing_evidence"])
            self.assertIn("prompt_tokens_consumed_mismatch", record["comparison"]["missing_evidence"])
            missing = record["extras"]["binding"]["pair"]["missing"]
            self.assertIn("prompt_token_ids_unobserved", missing)
            self.assertIn("prompt_tokens_consumed_mismatch", missing)

    def test_shared_or_missing_receipts_and_summary_are_rejected(self):
        class SharedRefsRunner(RecordedSyntheticRunner):
            def _controller_evidence(self, request):
                evidence = super()._controller_evidence(request)
                evidence["fresh_launch_receipt_reference"] = "launch:shared"
                evidence["restoration_receipt_reference"] = "restoration:shared"
                evidence["receipt_reference"] = "receipt:shared"
                if request.run_id.endswith("-B-suffix_only"):
                    evidence["matched_summary_sha256"] = "f" * 64
                return evidence

        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "shared"
            config = study_config(pair_count=5, warmup=False, synthetic=False, revision=_runtime_revision())
            run_study(config, SharedRefsRunner(), outdir=outdir)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
            missing = record["extras"]["binding"]["pair"]["missing"]
            self.assertIn("fresh_launch_not_independent", missing)
            self.assertIn("restoration_not_independent", missing)
            self.assertIn("controller_receipt_not_independent", missing)
            self.assertIn("matched_summary_sha256", missing)

    def test_held_attempts_without_success_summary_are_retained(self):
        class NoEvidenceHoldRunner(SyntheticRunner):
            def _controller_evidence(self, request):
                return {}

        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "held"
            config = study_config(
                pair_count=5,
                warmup=False,
                synthetic=False,
                revision=_runtime_revision(),
            )
            summary = run_study(config, NoEvidenceHoldRunner(faults={"*": {"kind": "memory_hold"}}), outdir=outdir)
            self.assertEqual(summary["record_count"], 5)
            self.assertEqual(summary["retention"]["sides_held"], 10)
            self.assertEqual(summary["retention"]["pairs_incomplete"], 5)
            self.assertEqual(len(list((outdir / "records").glob("*.json"))), 5)
            self.assertEqual(len((outdir / "index.jsonl").read_text(encoding="utf-8").strip().splitlines()), 5)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
            self.assertIsNone(record["controls"]["controller"]["matched_summary_sha256"])
            self.assertIn("matched_summary_sha256", record["comparison"]["missing_evidence"])
            self.assertEqual(record["sides"]["A"]["stop_reason"], "memory_hold")
            self.assertEqual(record["sides"]["B"]["stop_reason"], "memory_hold")
            cell = summary["cells"][0]
            for arm in cell["arms"].values():
                self.assertEqual(arm["n_completed"], 0)
                self.assertEqual(len(arm["retained_noncompleted"]), 5)
                self.assertEqual({row["status"] for row in arm["retained_noncompleted"]}, {"held"})
            paired = cell["paired_b_minus_a"]["decode"]["solo_tokens_per_s"]
            self.assertEqual(paired["n_pairs"], 0)
            self.assertIsNone(paired["delta_b_minus_a"]["median"])

    def test_study_config_rejects_duplicate_workloads_and_pairings(self):
        with self.assertRaises(ValueError):
            study_config(workload_ids=("coding_merge_spans", "coding_merge_spans"))
        with self.assertRaises(ValueError):
            study_config(pairings=(("drafting_off", "suffix_only"), ("drafting_off", "suffix_only")))
        with self.assertRaises(ValueError):
            study_config(study_kind="verify_row_count_diagnostic", diagnostic_pairs=((1, 2), (1, 2)))
        pinned = workloads.load_suite()
        with self.assertRaises(ValueError):
            study_config(workloads=(pinned[0], pinned[0]))
        with self.assertRaises(ValueError):
            study_config(workloads=(pinned[0],), workload_ids=("prose_active",))
        with self.assertRaises(ValueError):
            study_config(workloads=("not-a-workload",))

    def test_pinned_workload_is_consumed_by_study(self):
        pinned = workloads.pin_suite_with_tokenizer(workloads.dev_byte_tokenize, "test-pinned-v1")
        workload = pinned[0]
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "pinned"
            config = study_config(
                workloads=(workload,),
                workload_ids=(),
                pair_count=5,
                warmup=True,
                synthetic=True,
            )
            summary = run_study(config, SyntheticRunner(), outdir=outdir)
            self.assertEqual(summary["record_count"], 5)
            self.assertEqual(summary["config"]["supplied_workload_ids"], [workload.id])
            self.assertEqual(summary["config"]["supplied_workload_tokenizers"], ["test-pinned-v1"])
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["workload"]["id"], workload.id)
            self.assertEqual(record["workload"]["prompt_sha256"], workload.prompt_sha256)
            self.assertEqual(record["extras"]["workload"]["tokenizer"], "test-pinned-v1")
            self.assertEqual(record["record_type"], "host_fixture")

    def test_obj3_non_synthetic_study_with_null_runtime_tree_sha256(self):
        revision = dict(REV)
        revision["runtime_tree_sha256"] = None
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            matched_dir = Path(tmp) / "matched"
            matched_config = study_config(pair_count=5, warmup=False, synthetic=False, revision=revision)
            matched_summary = run_study(matched_config, RecordedSyntheticRunner(), outdir=matched_dir)
            self.assertEqual(matched_summary["record_count"], 5)
            matched_record = read_json(sorted((matched_dir / "records").glob("*.json"))[0])
            schema.validate_record(matched_record)
            self.assertEqual(matched_record["record_type"], "matched_pair")
            self.assertIsNone(matched_record["controls"]["revision"]["runtime_tree_sha256"])
            self.assertIn("runtime_tree_sha256", matched_record["comparison"]["missing_evidence"])
            self.assertEqual(matched_record["comparison"]["missing_evidence"].count("runtime_tree_sha256"), 1)
            self.assertEqual(matched_record["extras"]["binding"]["pair"]["missing"], [])

            spec = _pt_spec(test_id="pt-obj3", n_samples=8, margin=0.9, permutations=50, bootstrap=50)
            sampling = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=spec["seed"], sampler=spec["sampler"])
            pt_dir = Path(tmp) / "pt"
            pt_config = study_config(
                sampling_mode="positive_temp",
                positive_temp_spec=spec,
                sampling=sampling,
                pair_count=5,
                warmup=False,
                synthetic=False,
                revision=revision,
                resamples=20,
            )
            pt_summary = run_study(pt_config, RecordedSyntheticRunner(), outdir=pt_dir)
            self.assertEqual(pt_summary["record_count"], 5)
            pt_record = read_json(sorted((pt_dir / "records").glob("*.json"))[0])
            schema.validate_record(pt_record)
            self.assertEqual(pt_record["record_type"], "positive_temp_probe")
            self.assertIsNone(pt_record["controls"]["revision"]["runtime_tree_sha256"])
            self.assertIn("runtime_tree_sha256", pt_record["comparison"]["missing_evidence"])
            self.assertEqual(pt_record["comparison"]["missing_evidence"].count("runtime_tree_sha256"), 1)
            self.assertEqual(pt_record["extras"]["binding"]["pair"]["missing"], [])


class DiagnosticStudyTests(unittest.TestCase):
    def test_verify_row_count_boundary_pairs(self):
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "diag"
            config = study_config(
                study_id="diag-boundary",
                study_kind="verify_row_count_diagnostic",
                diagnostic_pairs=((1, 2), (16, 17), (32, 33), (48, 65), (4, 8)),
                resamples=20,
            )
            summary = run_study(config, SyntheticRunner(), outdir=outdir)
            self.assertEqual(summary["record_count"], 25)
            counts = summary["dimensions"]["parity"]["counts"]
            self.assertEqual(counts["host_fixture"], 25)
            self.assertEqual(counts["greedy_exact_match"], 0)
            for path in sorted((outdir / "records").glob("*.json")):
                record = read_json(path)
                schema.validate_record(record)
                fixture = record["extras"]["fixture_synthetic_comparison"]
                pair = record["extras"]["diagnostic"]["verify_row_counts"]
                self.assertEqual(record["controls"]["toggled_setting"], "verify_row_count")
                selectors_a = record["controls"]["mode_selectors"]["A"]
                selectors_b = record["controls"]["mode_selectors"]["B"]
                changed = [key for key in selectors_a if selectors_a[key] != selectors_b[key]]
                self.assertEqual(changed, ["verify_row_count"])
                self.assertEqual(selectors_a["verify_row_count"], pair["A"])
                self.assertEqual(selectors_b["verify_row_count"], pair["B"])
                self.assertEqual(record["sides"]["A"]["label"], f"verify_row_count_{pair['A']}")
                self.assertEqual(record["sides"]["B"]["label"], f"verify_row_count_{pair['B']}")
                if (pair["A"], pair["B"]) == (4, 8):
                    self.assertEqual(fixture["parity_verdict"], "established")
                    self.assertTrue(fixture["greedy_exact_match"])
                else:
                    comparison = fixture
                    self.assertEqual(comparison["parity_verdict"], "failed")
                    self.assertEqual(comparison["first_divergent_index"], 0)
                    self.assertEqual(comparison["divergence"]["class"], "arithmetic")
                    self.assertEqual(comparison["divergence"]["confidence"], "proven")
                    evidence = comparison["divergence"]["evidence"]
                    self.assertTrue(evidence["arithmetic"]["kernel_selection"])
                    self.assertEqual(evidence["row_count"]["A"], pair["A"])
                    self.assertEqual(evidence["row_count"]["B"], pair["B"])
                    self.assertFalse(evidence["kernel_path"]["equal"])

    def test_state_mismatch_diagnostic_with_rollback_accounting(self):
        with tempfile.TemporaryDirectory(prefix="hm-harness-") as tmp:
            outdir = Path(tmp) / "state"
            config = study_config(
                study_id="diag-state",
                study_kind="verify_row_count_diagnostic",
                diagnostic_pairs=((129, 130),),
                diagnostic_overrides={
                    "B": {
                        "scenario": "state_mismatch",
                        "verify_count": 200,
                        "rejected_count": 1,
                        "journal_restore_count": 1,
                        "diverge_at": 4,
                    }
                },
                resamples=20,
            )
            summary = run_study(config, SyntheticRunner(), outdir=outdir)
            self.assertEqual(summary["record_count"], 5)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["host_fixture"], 5)
            for path in sorted((outdir / "records").glob("*.json")):
                record = read_json(path)
                schema.validate_record(record)
                comparison = record["extras"]["fixture_synthetic_comparison"]
                self.assertEqual(comparison["parity_verdict"], "failed")
                self.assertEqual(comparison["first_divergent_index"], 4)
                self.assertEqual(comparison["divergence"]["class"], "state_restoration")
                self.assertEqual(comparison["divergence"]["confidence"], "proven")
                evidence = comparison["divergence"]["evidence"]
                self.assertFalse(evidence["state_hash"]["equal"])
                self.assertNotIn("rollback_clobber_condition", evidence)
                self.assertEqual(evidence["rollback_accounting"]["B"]["verify_count"], 200)
                self.assertEqual(evidence["rollback_accounting"]["B"]["rejected_count"], 1)
                self.assertEqual(evidence["rollback_accounting"]["B"]["journal_restore_count"], 1)
                step_b = record["sides"]["B"]["steps"][1]
                self.assertEqual(step_b["verify_row_count"], 130)
                self.assertEqual(step_b["verify_count"], 200)
                self.assertEqual(step_b["rejected_count"], 1)
                self.assertEqual(step_b["journal_restore_count"], 1)
                self.assertTrue(step_b["rollback"])


if __name__ == "__main__":
    unittest.main()
