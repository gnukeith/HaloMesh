import copy
import dataclasses
import json
import os
import tempfile
import unittest
from pathlib import Path

from matched_harness import answer_keys, controller_bridge, harness, nemochonk, parity, runner, schema, stats, workloads
from matched_harness.runner import RecoveryControllerRunner, SamplingConfig, SyntheticRunner
from test_helpers import HOST_REV, REV, make_controls, make_record, make_side, make_step, read_json, study_config

WL = workloads.workload_by_id("coding_merge_spans")


def _pt_spec(test_id="pkt17-pt", n_samples=4, seed=17):
    return parity.pre_register_positive_temp(
        test_id,
        n_samples,
        seed,
        alpha=0.01,
        equivalence_margin=0.95,
        permutations=20,
        bootstrap=20,
        temperature=0.7,
        top_p=0.95,
        sampler="synthetic-categorical",
    )


def _pt_sides():
    pt_side = {"mode": "positive_temp", "temperature": 0.7, "top_p": 0.95, "seed": 17, "sampler": "synthetic-categorical"}
    return (
        make_side(label="drafting_off", run_id="run-a", sampling=pt_side),
        make_side(label="suffix_only", run_id="run-b", sampling=pt_side),
    )


class RecordedRunner(SyntheticRunner):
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


def _nemo_observed_env(req):
    return runner.arm_env(req.arm, target="nemochonk")


def _nemo_observed_controls(req):
    return {
        "max_new_tokens": req.max_new_tokens,
        "sampling": req.sampling.to_dict(),
        "selectors": dict(req.selectors),
        "revision": dict(req.revision or {}),
        "cache_state": {
            "prefix_cache": req.prefix_cache,
            "warm_prefix_tokens": req.warm_prefix_tokens,
            "cached_tokens": 0,
        },
    }


def _nemo_lifecycle():
    return dict(
        fresh_launch_receipt_ref=lambda req: f"launch:{req.run_id}",
        restoration_receipt_ref=lambda req: f"restoration:{req.run_id}",
        receipt_ref=lambda req: f"receipt:{req.run_id}",
        reset_boundary_confirmed=True,
        reset_receipt_ref=lambda req: f"reset:{req.run_id}",
        observed_env_provider=_nemo_observed_env,
        observed_controls_provider=_nemo_observed_controls,
    )


class FakeGateway:
    def __init__(self, *, chat_status=200, chat_body=None, ready=None, raise_on=None):
        self.chat_status = chat_status
        self.chat_body = chat_body if chat_body is not None else {
            "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]
        }
        self.ready = ready if ready is not None else {"status": "ready", "backend": True, "armor": True, "audio": False}
        self.raise_on = raise_on

    def __call__(self, method, path, payload, headers):
        if self.raise_on == path:
            raise RuntimeError("transport failure " + "Authorization: " + "Bearer " + "secret-test-key-value" + " api_key=" + "secret-test-key-value")
        if method == "GET" and path == "/health":
            return 200, {"status": "ok"}
        if method == "GET" and path == "/ready":
            return 200, dict(self.ready)
        if method == "GET" and path == "/v1/models":
            return 200, {"object": "list", "data": [{"id": "nemochonk"}]}
        if method == "POST" and path == "/v1/chat/completions":
            return self.chat_status, dict(self.chat_body)
        return 404, {"error": "not_found"}


def _nemo_request(*, arm="native_drafting_off", sampling=None, run_id="nemo-1", scope_key="scope-nemo"):
    return runner.RunnerRequest(
        run_id=run_id,
        target="nemochonk",
        workload_id=WL.id,
        prompt_token_ids=tuple(WL.prompt_token_ids),
        max_new_tokens=WL.max_new_tokens,
        arm=arm,
        selectors=runner.arm_selectors(arm, target="nemochonk"),
        env=runner.arm_env(arm, target="nemochonk"),
        sampling=sampling or SamplingConfig.greedy(),
        scope_key=scope_key,
        prompt_text=WL.prompt,
        revision=dict(REV),
    )


def _bridge_summary(*, width=1, kind="code", budget=None, left_arm="ref", right_arm="nospec", requests=None, workload=WL):
    budget = workload.max_new_tokens if budget is None else budget
    if requests is None:
        requests = []
        for lane in range(width):
            requests.append(
                {
                    "kind": kind,
                    "lane": lane,
                    "prompt_count": len(workload.prompt_token_ids),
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
        "schema": "hm-matched-v2",
        "left": {"arm": left_arm, "kind": kind, "width": width, "temperature": 0.0, "budget": budget},
        "right": {"arm": right_arm, "kind": kind, "width": width, "temperature": 0.0, "budget": budget},
        "counts": {"identical": 0, "token_divergence": width, "length_divergence": 0, "finish_divergence": 0},
        "requests": requests,
    }


class ExportedSchemaTests(unittest.TestCase):
    def _assert_both(self, record):
        schema.validate_record(record)
        schema.validate_exported_schema(record)

    def test_exported_schema_validates_all_record_classes(self):
        self._assert_both(make_record())
        spec = _pt_spec()
        side_a, side_b = _pt_sides()
        self._assert_both(
            make_record(
                side_a=side_a,
                side_b=side_b,
                sampling_mode="positive_temp",
                positive_temp_spec=spec,
                positive_temp_samples={"A": [1, 1, 1, 1], "B": [1, 1, 1, 1]},
            )
        )
        self._assert_both(make_record(synthetic=True))
        bridge = controller_bridge.Matched20Bridge(revision=dict(REV))
        for summary in (
            _bridge_summary(requests=[{
                "kind": "code", "lane": 0, "prompt_count": len(WL.prompt_token_ids),
                "baseline_output": 5, "baseline_finish": "stop", "candidate_output": 5,
                "candidate_finish": "stop", "finish_match": True, "result": "identical",
                "first_divergent_index": None, "first_divergent_ordinal": None,
            }]),
            _bridge_summary(),
            _bridge_summary(requests=[{
                "kind": "code", "lane": 0, "prompt_count": len(WL.prompt_token_ids),
                "baseline_output": 5, "baseline_finish": "stop", "candidate_output": 5,
                "candidate_finish": "length", "finish_match": False, "result": "finish_divergence",
                "first_divergent_index": None, "first_divergent_ordinal": None,
            }]),
        ):
            record = bridge.degrade_summary(summary, workload=WL, pair_id_prefix="F-pkt17-bridge", pair_index=0)[0]
            self._assert_both(record)
        cancelling = _bridge_summary(
            width=4,
            left_arm="ref",
            right_arm="max8",
            requests=[
                {
                    "kind": "code", "lane": lane, "prompt_count": len(WL.prompt_token_ids),
                    "baseline_output": [5, 7, 5, 5][lane], "baseline_finish": "stop",
                    "candidate_output": [7, 5, 5, 5][lane], "candidate_finish": "stop",
                    "finish_match": True, "result": "length_divergence",
                    "first_divergent_index": None, "first_divergent_ordinal": None,
                }
                for lane in range(4)
            ],
        )
        grouped = bridge.degrade_summary(cancelling, workload=WL, pair_id_prefix="F-pkt17-cancel", pair_index=0)
        self.assertEqual(len(grouped), 1)
        self._assert_both(grouped[0])
        self.assertEqual(grouped[0]["sides"]["A"]["tokens_committed"], grouped[0]["sides"]["B"]["tokens_committed"])
        self.assertEqual(grouped[0]["comparison"]["result"], "length_divergence")
        missing_a = make_side(raw_retained=False, tokens=None, tokens_committed=2)
        missing_b = make_side(label="suffix_only", run_id="run-b", raw_retained=False, tokens=None, tokens_committed=3)
        missing = make_record(side_a=missing_a, side_b=missing_b)
        self._assert_both(missing)
        for allowed in ("length_divergence", "finish_divergence"):
            candidate = copy.deepcopy(missing)
            candidate["comparison"]["result"] = allowed
            self._assert_both(candidate)

    def test_exported_schema_and_semantic_reject_contradictions(self):
        missing_a = make_side(raw_retained=False, tokens=None, tokens_committed=2)
        missing_b = make_side(label="suffix_only", run_id="run-b", raw_retained=False, tokens=None, tokens_committed=3)
        missing = make_record(side_a=missing_a, side_b=missing_b)
        bad = copy.deepcopy(missing)
        bad["comparison"]["greedy_exact_match"] = True
        with self.assertRaises(schema.RecordError):
            schema.validate_exported_schema(bad)
        bad = copy.deepcopy(missing)
        bad["comparison"]["result"] = "length_divergence"
        bad["comparison"]["first_divergent_index"] = 0
        with self.assertRaises(schema.RecordError):
            schema.validate_exported_schema(bad)
        bad = copy.deepcopy(missing)
        bad["comparison"]["result"] = "finish_divergence"
        bad["comparison"]["termination_mismatch"] = False
        with self.assertRaises(schema.RecordError):
            schema.validate_exported_schema(bad)
        bad = copy.deepcopy(missing)
        bad["comparison"].update(
            {
                "result": "token_divergence",
                "greedy_exact_match": False,
                "first_divergent_index": 0,
                "first_divergent_ordinal": 1,
                "divergence": {
                    "index": 0, "token_A": 11, "token_B": 12,
                    "class": "undetermined", "confidence": "unverified", "evidence": {},
                },
            }
        )
        with self.assertRaises(schema.RecordError):
            schema.validate_exported_schema(bad)
        same_missing = make_record(
            side_a=make_side(raw_retained=False, tokens=None, tokens_committed=0),
            side_b=make_side(label="suffix_only", run_id="run-b", raw_retained=False, tokens=None, tokens_committed=0),
        )
        same_missing["comparison"].update(
            {
                "result": "finish_divergence",
                "termination_mismatch": True,
                "greedy_exact_match": None,
                "first_divergent_index": None,
                "first_divergent_ordinal": None,
            }
        )
        schema.validate_exported_schema(same_missing)
        with self.assertRaises(schema.RecordError):
            schema.validate_record(same_missing)
        base = make_record()
        equal_length = copy.deepcopy(base)
        equal_length["comparison"].update(
            {
                "greedy_exact_match": False,
                "first_divergent_index": 1,
                "first_divergent_ordinal": None,
                "result": "length_divergence",
                "termination_mismatch": False,
                "divergence": {
                    "index": 1, "token_A": 12, "token_B": 13,
                    "class": "undetermined", "confidence": "unverified",
                    "evidence": {"length_divergence": {"A_len": 3, "B_len": 3, "index": 1}},
                },
            }
        )
        schema.validate_exported_schema(equal_length)
        with self.assertRaises(schema.RecordError):
            schema.validate_record(equal_length)
        equal_finish = copy.deepcopy(base)
        equal_finish["comparison"].update(
            {
                "greedy_exact_match": False,
                "first_divergent_index": None,
                "first_divergent_ordinal": None,
                "result": "finish_divergence",
                "termination_mismatch": True,
            }
        )
        schema.validate_exported_schema(equal_finish)
        with self.assertRaises(schema.RecordError):
            schema.validate_record(equal_finish)


class FailClosedBindingTests(unittest.TestCase):
    def test_tokens_committed_mismatch_preserved_and_downgrades(self):
        side_a = make_side(tokens=(11, 12), tokens_committed=99)
        side_b = make_side(label="suffix_only", run_id="run-b", tokens=(11, 12), tokens_committed=2)
        core = parity.compare_greedy(side_a, side_b, list(WL.prompt_token_ids))
        self.assertIn("tokens_committed_mismatch", core["missing_evidence"])
        self.assertEqual(core["parity_verdict"], "incomplete")
        record = make_record(side_a=side_a, side_b=side_b)
        self.assertEqual(record["sides"]["A"]["tokens_committed"], 99)
        self.assertIn("tokens_committed_mismatch", record["comparison"]["missing_evidence"])
        self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
        schema.validate_exported_schema(record)
        bad = copy.deepcopy(record)
        bad["comparison"]["parity_verdict"] = "established"
        with self.assertRaises(schema.RecordError):
            schema.validate_record(bad)

    def test_semantic_binding_rejects_contradictions(self):
        base = make_record()
        schema.validate_record(base)
        mutations = []
        mutated = copy.deepcopy(base)
        mutated["controls"]["draft_state_reset"] = {
            "suffix_store": "not_reset", "template_history": "not_reset", "scope_key": "scope-1",
        }
        mutations.append(mutated)
        mutated = copy.deepcopy(base)
        mutated["controls"]["draft_state_reset"]["scope_key"] = "unrecorded:scope"
        mutations.append(mutated)
        mutated = copy.deepcopy(base)
        mutated["comparison"]["missing_evidence"].append("reset_protocol_unconfirmed")
        mutations.append(mutated)
        mutated = copy.deepcopy(base)
        mutated["controls"]["budget"] += 1
        mutations.append(mutated)
        mutated = copy.deepcopy(base)
        mutated["sides"]["B"]["sampling"]["seed"] = 1
        mutations.append(mutated)
        mutated = copy.deepcopy(base)
        mutated["controls"]["arm_left"] = "suffix_only"
        mutations.append(mutated)
        mutated = copy.deepcopy(base)
        mutated["comparison"]["parity_verdict"] = "not_run"
        mutations.append(mutated)
        for mutated in mutations:
            with self.assertRaises(schema.RecordError):
                schema.validate_record(mutated)
        allowed = copy.deepcopy(base)
        allowed["comparison"]["missing_evidence"].append("runtime_tree_sha256")
        schema.validate_record(allowed)

    def test_draft_source_unknown_rules(self):
        self.assertIn("unknown", schema.DRAFT_SOURCES)
        self.assertIn("unknown", schema.export_json_schema()["properties"]["sides"]["properties"]["A"]["properties"]["steps"]["oneOf"][0]["items"]["properties"]["draft_source"]["enum"])
        step = make_step(draft_source="unknown")
        instrumentation = {"draft_source_by_step": [{"step": 0, "draft_source": "unknown", "suffix_store_hits": 0}]}
        with self.assertRaises(schema.RecordError):
            make_record(
                side_a=make_side(steps=[step], steps_instrumented=True),
                side_b=make_side(label="suffix_only", run_id="run-b", steps=[step], steps_instrumented=True),
                instrumentation_a=instrumentation,
                instrumentation_b=instrumentation,
            )
        controls = make_controls(
            arm_a="custom_a",
            arm_b="custom_b",
            toggled="drafting",
            selectors_a={"drafting": "custom_a"},
            selectors_b={"drafting": "custom_b"},
        )
        side_extras = {
            "status": "completed",
            "performance": {},
            "missing_evidence": ["draft_source"],
            "instrumentation": instrumentation,
        }
        custom = parity.build_record(
            pair_id="F-pkt17-unknown",
            workload=WL,
            controls=controls,
            side_a=make_side(label="custom_a", steps=[step], steps_instrumented=True),
            side_b=make_side(label="custom_b", run_id="run-b", steps=[step], steps_instrumented=True),
            side_extras_a=side_extras,
            side_extras_b=side_extras,
            arms={"A": "custom_a", "B": "custom_b"},
            pairing="custom_a_vs_custom_b",
            sampling_mode="greedy",
            extra_fields={"wire_draft_source": 3},
            binding_missing=["draft_source"],
        )
        schema.validate_exported_schema(custom)
        no_wire = copy.deepcopy(custom)
        no_wire["extras"].pop("wire_draft_source")
        with self.assertRaises(schema.RecordError):
            schema.validate_record(no_wire)
        no_missing = copy.deepcopy(custom)
        no_missing["comparison"]["missing_evidence"].remove("draft_source")
        with self.assertRaises(schema.RecordError):
            schema.validate_record(no_missing)
        established = copy.deepcopy(custom)
        established["comparison"]["parity_verdict"] = "established"
        with self.assertRaises(schema.RecordError):
            schema.validate_record(established)

    def test_observed_arm_env_binding(self):
        class WrongEnvRunner(RecordedRunner):
            def _controller_evidence(self, request):
                evidence = super()._controller_evidence(request)
                if request.arm == "suffix_only":
                    evidence["observed_env"] = {"SPEC_ENABLED": "wrong"}
                return evidence

        class MissingEnvRunner(RecordedRunner):
            def _controller_evidence(self, request):
                evidence = super()._controller_evidence(request)
                evidence.pop("observed_env", None)
                evidence["observed_env"] = None
                if isinstance(evidence.get("observed_controls"), dict):
                    evidence["observed_controls"] = {
                        key: value for key, value in evidence["observed_controls"].items() if key != "env"
                    }
                return evidence

        with tempfile.TemporaryDirectory(prefix="hm-pkt17-env-") as tmp:
            outdir = Path(tmp) / "wrong"
            config = study_config(pair_count=5, warmup=False, synthetic=False, revision=dict(REV))
            harness.run_study(config, WrongEnvRunner(), outdir=outdir)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
            self.assertIn("arm_env_binding_mismatch", record["comparison"]["missing_evidence"])
            self.assertIn("arm_env_binding_mismatch", record["extras"]["binding"]["pair"]["missing"])
        with tempfile.TemporaryDirectory(prefix="hm-pkt17-env-") as tmp:
            outdir = Path(tmp) / "missing"
            config = study_config(pair_count=5, warmup=False, synthetic=False, revision=dict(REV))
            harness.run_study(config, MissingEnvRunner(), outdir=outdir)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
            self.assertIn("arm_env_unobserved", record["comparison"]["missing_evidence"])

    def test_nemochonk_evidence_does_not_copy_requested_settings(self):
        gateway = FakeGateway()
        runner_obj = nemochonk.NemoChonkRunner(
            model_id="nemochonk", served_model="nemochonk", kv_pool_pages=1, transport=gateway,
        )
        result = runner_obj.generate(_nemo_request())
        evidence = result.controller_evidence
        for key in ("max_new_tokens", "sampling", "selectors", "revision", "cache_state"):
            self.assertNotIn(key, evidence)
        self.assertIsNone(evidence["observed_env"])
        self.assertIsNone(evidence["observed_controls"])
        observed_gateway = FakeGateway(
            ready={
                "status": "ready", "backend": True, "armor": True, "audio": False,
                "observed_env": runner.arm_env("native_drafting_off", target="nemochonk"),
                "observed_controls": {
                    "max_new_tokens": WL.max_new_tokens,
                    "sampling": SamplingConfig.greedy().to_dict(),
                    "selectors": runner.arm_selectors("native_drafting_off", target="nemochonk"),
                    "revision": dict(REV),
                    "cache_state": {"prefix_cache": "cold", "warm_prefix_tokens": 0, "cached_tokens": 0},
                },
            }
        )
        observed_runner = nemochonk.NemoChonkRunner(
            model_id="nemochonk", served_model="nemochonk", kv_pool_pages=1, transport=observed_gateway,
        )
        observed_result = observed_runner.generate(_nemo_request())
        self.assertEqual(observed_result.observed_env, runner.arm_env("native_drafting_off", target="nemochonk"))
        self.assertEqual(observed_result.controller_evidence["observed_controls"]["max_new_tokens"], WL.max_new_tokens)


class SeedAndFreshnessTests(unittest.TestCase):
    def test_positive_temp_seed_schedule_is_lane_cell_slot_disjoint(self):
        spec = _pt_spec(n_samples=4, seed=100)
        sampling = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=100, sampler=spec["sampler"])
        common = dict(
            study_id="pkt17-seeds",
            revision=dict(HOST_REV),
            workload_ids=("coding_merge_spans", "edit_binary_search"),
            pairings=(("drafting_off", "suffix_only"), ("suffix_only", "learned_dspine2_b8")),
            pair_count=5,
            warmup=True,
            sampling_mode="positive_temp",
            positive_temp_spec=spec,
            sampling=sampling,
            synthetic=True,
            resamples=10,
        )
        lane0 = harness.build_schedule(harness.StudyConfig(**common, lane=0))
        lane1 = harness.build_schedule(harness.StudyConfig(**common, lane=1))
        seeds0 = [seed for row in lane0 for side in ("A", "B") for seed in row["positive_temp_seeds"][side]]
        seeds1 = [seed for row in lane1 for side in ("A", "B") for seed in row["positive_temp_seeds"][side]]
        self.assertEqual(len(seeds0), len(set(seeds0)))
        self.assertEqual(len(seeds1), len(set(seeds1)))
        self.assertFalse(set(seeds0) & set(seeds1))
        warmup_cell0 = next(row for row in lane0 if row["warmup"] and row["cell_index"] == 0)
        self.assertEqual(warmup_cell0["positive_temp_seeds"]["A"][0], spec["seed"])
        measured_cell0 = next(row for row in lane0 if not row["warmup"] and row["pair_index"] == 0 and row["cell_index"] == 0)
        self.assertEqual(measured_cell0["positive_temp_seeds"]["A"][0], spec["seed"] + 2 * spec["n_samples"])
        cell1 = next(row for row in lane0 if row["warmup"] and row["cell_index"] == 1)
        slots_per_cell = 6
        self.assertEqual(
            cell1["positive_temp_seeds"]["A"][0],
            spec["seed"] + slots_per_cell * 2 * spec["n_samples"],
        )
        lane_stride = 4 * slots_per_cell * 2 * spec["n_samples"]
        self.assertEqual(lane1[0]["positive_temp_seeds"]["A"][0], spec["seed"] + lane_stride)

    def test_multi_cell_positive_temp_study_runs_and_records_scheme(self):
        spec = _pt_spec(n_samples=2, seed=202)
        sampling = SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=202, sampler=spec["sampler"])
        with tempfile.TemporaryDirectory(prefix="hm-pkt17-cells-") as tmp:
            outdir = Path(tmp) / "study"
            config = study_config(
                study_id="pkt17-cells",
                workload_ids=("coding_merge_spans", "edit_binary_search"),
                pairings=(("drafting_off", "suffix_only"), ("suffix_only", "learned_dspine2_b8")),
                pair_count=5,
                warmup=True,
                sampling_mode="positive_temp",
                positive_temp_spec=spec,
                sampling=sampling,
                synthetic=True,
                resamples=10,
            )
            summary = harness.run_study(config, SyntheticRunner(), outdir=outdir)
            self.assertEqual(summary["record_count"], 20)
            self.assertEqual(summary["warmup_record_count"], 4)
            for path in sorted((outdir / "records").glob("*.json")):
                record = read_json(path)
                schema.validate_record(record)
                schema.validate_exported_schema(record)
                self.assertIn("seed_scheme", record["extras"]["positive_temp_schedule"])
                self.assertIn("cell_index", record["extras"]["positive_temp_schedule"])
                self.assertNotEqual(
                    record["extras"]["positive_temp_sample_definition"]["seed_scheme"],
                    "A: base+0..n-1; B: base+n..2n-1",
                )

    def test_receipt_freshness_global_and_reset_pair_independence(self):
        class SharedArmLaunchRunner(RecordedRunner):
            def _controller_evidence(self, request):
                evidence = super()._controller_evidence(request)
                evidence["fresh_launch_receipt_reference"] = f"launch:{request.arm}"
                return evidence

        with tempfile.TemporaryDirectory(prefix="hm-pkt17-refs-") as tmp:
            outdir = Path(tmp) / "study"
            config = study_config(pair_count=5, warmup=True, synthetic=False, revision=dict(REV))
            harness.run_study(config, SharedArmLaunchRunner(), outdir=outdir)
            warmup_record = read_json(sorted((outdir / "warmup").glob("*.json"))[0])
            self.assertNotIn("fresh_launch_not_independent", warmup_record["extras"]["binding"]["pair"]["missing"])
            measured_record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(measured_record)
            self.assertEqual(measured_record["comparison"]["parity_verdict"], "incomplete")
            self.assertIn("fresh_launch_not_independent", measured_record["comparison"]["missing_evidence"])
            self.assertIn("fresh_launch_not_independent", measured_record["extras"]["binding"]["pair"]["missing"])

        class SharedResetRunner(RecordedRunner):
            def _controller_evidence(self, request):
                evidence = super()._controller_evidence(request)
                evidence["reset_receipt_reference"] = "reset:shared"
                return evidence

        with tempfile.TemporaryDirectory(prefix="hm-pkt17-reset-") as tmp:
            outdir = Path(tmp) / "study"
            config = study_config(pair_count=5, warmup=False, synthetic=False, revision=dict(REV))
            harness.run_study(config, SharedResetRunner(), outdir=outdir)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
            self.assertIn("reset_receipt_not_independent", record["comparison"]["missing_evidence"])
            self.assertIn("reset_receipt_not_independent", record["extras"]["binding"]["pair"]["missing"])


class StatsPurityTests(unittest.TestCase):
    def _perf(self, tokens_per_s=100.0, cold=1000.0, cached=0, truncated=False):
        return {
            "ttft": {"cold_ms": 50.0, "warm_prefix_ms": 20.0, "queued_ms": 2.0},
            "decode": {
                "tokens_per_s": tokens_per_s,
                "concurrent_aggregate_tokens_per_s": tokens_per_s * 2,
                "slowest_stream_tokens_per_s": tokens_per_s * 0.9,
                "rolling_10s_min_tokens": tokens_per_s * 10,
                "itl_p99_ms": 15.0,
                "tokens_per_step": 4.0,
                "ms_per_step": 10.0,
            },
            "prefill": {
                "cold_prefill_tokens_per_s": cold,
                "cached_tokens": cached,
                "new_prefill_tokens": 100,
                "prefill_truncated": truncated,
            },
            "phases_ms": {
                "queue": 2.0, "prefill": 48.0, "draft": 1.0, "verify": 20.0,
                "rollback": 0.0, "commit": 0.5, "first_visible": 50.0, "total": 120.0,
            },
            "resources": {"peak_memory_bytes": 4_000_000_000, "utilization": 0.8},
        }

    def test_cold_eligibility_requires_all_conditions(self):
        side = make_side()
        controls = make_controls()
        perf = self._perf()
        self.assertTrue(stats.cold_eligible(side, "completed", controls, perf))
        self.assertFalse(stats.cold_eligible(side, "failed", controls, perf))
        self.assertFalse(stats.cold_eligible(dict(side, truncated_input=True), "completed", controls, perf))
        warm_controls = make_controls(cache_state={"prefix_cache": "warm_prefix_hit", "warm_prefix_tokens": 4, "cold_evidence": ""})
        self.assertFalse(stats.cold_eligible(side, "completed", warm_controls, perf))
        self.assertFalse(stats.cold_eligible(side, "completed", controls, self._perf(cached=True)))
        self.assertFalse(stats.cold_eligible(side, "completed", controls, self._perf(truncated=True)))
        self.assertFalse(stats.cold_eligible(side, "completed", controls, self._perf(cold=float("nan"))))
        bad_cache = copy.deepcopy(controls)
        bad_cache["cache_state"]["warm_prefix_tokens"] = 1
        self.assertFalse(stats.cold_eligible(side, "completed", bad_cache, perf))

    def test_translate_marks_prefill_truncated_when_input_truncated(self):
        raw = {
            "token_ids": [11, 12],
            "tokens_committed": 2,
            "stop_reason": "eos",
            "prompt_tokens_consumed": 0,
            "reset_protocol": {"suffix_store": "cleared", "template_history": "reset", "scope_key": "scope-1"},
            "performance": {"prefill": {"cached_tokens": 0, "prefill_truncated": False}},
        }
        request = runner.RunnerRequest(
            run_id="r",
            target="spellbreak",
            workload_id=WL.id,
            prompt_token_ids=tuple(WL.prompt_token_ids),
            max_new_tokens=WL.max_new_tokens,
            arm="drafting_off",
            selectors=runner.arm_selectors("drafting_off"),
            env=runner.arm_env("drafting_off"),
            sampling=SamplingConfig.greedy(),
            scope_key="scope-1",
            revision=dict(REV),
        )
        result = runner.translate_raw_response(raw, request=request, run_id="r")
        self.assertTrue(result.truncated_input)
        self.assertIs(result.performance["prefill"]["prefill_truncated"], True)

    def test_paired_estimates_require_verified_matched_attempts(self):
        def record(index, *, perf=None, binding_missing=False, truncated=False):
            item = make_record()
            item["controls"]["pair_index"] = index
            item["pair_id"] = f"F-pkt17-{index}"
            item["extras"]["sides"]["A"]["performance"] = perf or self._perf()
            item["extras"]["sides"]["B"]["performance"] = perf or self._perf()
            if binding_missing:
                item["extras"]["binding"] = {"pair": {"missing": ["fresh_launch_not_independent"]}}
            if truncated:
                item["sides"]["A"]["truncated_input"] = True
                item["comparison"]["missing_evidence"].append("input_truncated")
            return item

        records = [
            record(0),
            record(1, binding_missing=True),
            record(2, truncated=True),
            record(3, perf=self._perf(tokens_per_s=200.0)),
        ]
        summary = stats.aggregate_study(records, config={"study_id": "s"}, resamples=10, seed=1)
        cell = summary["cells"][0]
        self.assertEqual(cell["paired_b_minus_a"]["decode"]["solo_tokens_per_s"]["n_pairs"], 2)
        self.assertEqual(cell["paired_b_minus_a"]["cold_prefill"]["cold_prefill_tokens_per_s"]["n_pairs"], 2)
        self.assertEqual(summary["retention"]["paired_estimates"]["eligible"], 2)
        self.assertEqual(summary["retention"]["paired_estimates"]["excluded"], 2)
        self.assertEqual(summary["retention"]["pairs_incomplete"], 2)
        self.assertIn("binding_missing", summary["retention"]["paired_estimates"]["exclusions"])
        self.assertIn("truncated_input", summary["retention"]["paired_estimates"]["exclusions"])

    def test_record_type_in_cell_key_and_positive_temp_parity_not_measured(self):
        spec = _pt_spec()
        side_a, side_b = _pt_sides()
        pt_record = make_record(
            side_a=side_a,
            side_b=side_b,
            sampling_mode="positive_temp",
            positive_temp_spec=spec,
            positive_temp_samples={"A": [1, 1, 1, 1], "B": [1, 1, 1, 1]},
            pair_id="F-pkt17-pt",
        )
        pt_record["extras"]["sides"]["A"]["performance"] = self._perf()
        pt_record["extras"]["sides"]["B"]["performance"] = self._perf()
        pt_only = stats.aggregate_study([pt_record], config={"study_id": "s"}, resamples=10, seed=1)
        self.assertEqual(pt_only["dimensions"]["parity"]["status"], "not_run")
        self.assertEqual(pt_only["retention"]["pairs_excluded_non_matched_pair"], 1)
        matched = make_record(pair_id="F-pkt17-matched")
        matched["extras"]["sides"]["A"]["performance"] = self._perf()
        matched["extras"]["sides"]["B"]["performance"] = self._perf()
        both = stats.aggregate_study([pt_record, matched], config={"study_id": "s"}, resamples=10, seed=1)
        self.assertEqual(len(both["cells"]), 2)
        self.assertEqual({cell["record_type"] for cell in both["cells"]}, {"matched_pair", "positive_temp_probe"})


class RetentionAndScrubTests(unittest.TestCase):
    def test_held_nonfinite_metric_is_sanitized_and_retained(self):
        class NaNRunner(RecordedRunner):
            def generate(self, request):
                result = super().generate(request)
                if request.arm == "drafting_off":
                    result.status = "held"
                    result.stop_reason = "memory_hold"
                    result.raw_token_ids_retained = False
                    result.tokens = None
                    result.tokens_committed = 0
                    result.performance = {"ttft": {"cold_ms": float("nan")}, "prefill": {"cached_tokens": 0, "prefill_truncated": False}}
                    return result.normalize()
                return result

        with tempfile.TemporaryDirectory(prefix="hm-pkt17-nan-") as tmp:
            outdir = Path(tmp) / "study"
            config = study_config(pair_count=5, warmup=False, synthetic=False, revision=dict(REV))
            summary = harness.run_study(config, NaNRunner(), outdir=outdir)
            self.assertEqual(summary["record_count"], 5)
            self.assertEqual(len((outdir / "index.jsonl").read_text(encoding="utf-8").strip().splitlines()), 5)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            schema.validate_exported_schema(record)
            self.assertIn("non_finite_metric", record["comparison"]["missing_evidence"])
            self.assertIsNone(record["extras"]["sides"]["A"]["performance"]["ttft"]["cold_ms"])
            for path in sorted((outdir / "artifacts").glob("*.json")):
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("NaN", text)
                json.loads(text)

    def test_nemochonk_failed_reference_attempt_still_retained(self):
        def transport(method, path, payload, headers):
            if method == "GET" and path == "/health":
                return 200, {"status": "ok"}
            if method == "GET" and path == "/ready":
                return 200, {"status": "ready", "backend": True, "armor": True, "audio": False}
            if method == "GET" and path == "/v1/models":
                return 200, {"object": "list", "data": [{"id": "nemochonk"}]}
            return 500, {"error": "boom"}

        adapter = nemochonk.NemoChonkRunner(
            model_id="nemochonk",
            served_model="nemochonk",
            kv_pool_pages=1,
            transport=transport,
            reference=None,
            matched_summary_sha256="f" * 64,
            **_nemo_lifecycle(),
        )
        config = harness.StudyConfig(
            study_id="pkt17-nemo-fail",
            revision=dict(REV),
            target="nemochonk",
            workload_ids=("coding_merge_spans",),
            pair_count=5,
            warmup=False,
            resamples=10,
            synthetic=False,
        )
        with tempfile.TemporaryDirectory(prefix="hm-pkt17-nemo-") as tmp:
            outdir = Path(tmp) / "study"
            summary = harness.run_study(config, adapter, outdir=outdir)
            self.assertEqual(summary["record_count"], 5)
            self.assertEqual(len((outdir / "index.jsonl").read_text(encoding="utf-8").strip().splitlines()), 5)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            schema.validate_exported_schema(record)
            self.assertEqual(record["comparison"]["parity_verdict"], "incomplete")
            self.assertIn("reference_identity_missing", record["comparison"]["missing_evidence"])
            self.assertNotIn("reference", record["extras"])

    def test_exception_secrets_are_scrubbed(self):
        class RaisingBackend:
            def identity(self):
                return {"controller": "test"}

            def generate_raw(self, request):
                raise RuntimeError("Authorization: " + "Bearer " + "super-secret-token" + " api_key=" + "super-secret-key")

        request = runner.RunnerRequest(
            run_id="r",
            target="spellbreak",
            workload_id=WL.id,
            prompt_token_ids=tuple(WL.prompt_token_ids),
            max_new_tokens=WL.max_new_tokens,
            arm="drafting_off",
            selectors=runner.arm_selectors("drafting_off"),
            env=runner.arm_env("drafting_off"),
            sampling=SamplingConfig.greedy(),
            scope_key="scope-1",
            revision=dict(REV),
        )
        result = RecoveryControllerRunner(RaisingBackend()).generate(request)
        self.assertNotIn("super-secret-token", result.error)
        self.assertNotIn("super-secret-key", result.error)
        self.assertIn("[redacted]", result.error)

        class RaisingRunner(RecordedRunner):
            _api_key = "runner-secret-key"

            def generate(self, request):
                raise RuntimeError("Authorization: " + "Bearer " + "runner-secret-token" + " api_key=" + "runner-secret-key")

        with tempfile.TemporaryDirectory(prefix="hm-pkt17-scrub-") as tmp:
            outdir = Path(tmp) / "study"
            config = study_config(pair_count=5, warmup=False, synthetic=False, revision=dict(REV))
            harness.run_study(config, RaisingRunner(), outdir=outdir)
            record_text = sorted((outdir / "records").glob("*.json"))[0].read_text(encoding="utf-8")
            self.assertNotIn("runner-secret-token", record_text)
            self.assertNotIn("runner-secret-key", record_text)
            for path in sorted((outdir / "artifacts").glob("*.json")):
                text = path.read_text(encoding="utf-8")
                self.assertNotIn("runner-secret-token", text)
                self.assertNotIn("runner-secret-key", text)
        nemo = nemochonk.NemoChonkRunner(
            model_id="nemochonk",
            served_model="nemochonk",
            kv_pool_pages=1,
            api_key="secret-test-key-value",
            transport=FakeGateway(raise_on="/v1/chat/completions"),
        )
        nemo_result = nemo.generate(_nemo_request())
        self.assertEqual(nemo_result.status, "failed")
        self.assertNotIn("secret-test-key-value", nemo_result.error)
        self.assertNotIn("secret-test-key-value", json.dumps(nemo_result.artifact_payload(_nemo_request()), sort_keys=True))

    def test_answer_key_sandbox_unavailable_is_unverified_none(self):
        original = answer_keys._containment_verified
        answer_keys._containment_verified = lambda: False
        try:
            task = next(task for task in answer_keys.TASKS if task["id"] == "coding_merge_spans")
            result = answer_keys.evaluate_task(task, task["reference_source"])
            self.assertIsNone(result["correct"])
            self.assertTrue(result["unverified"])
            self.assertIn("sandbox unavailable", result["failure_reason"])
            workload_result = workloads.evaluate_workload(WL, WL.task["reference_source"])
            self.assertIsNone(workload_result["correct"])
        finally:
            answer_keys._containment_verified = original


class NemoChonkSmokeTests(unittest.TestCase):
    def _trace(self):
        return lambda req, payload: {
            "source": "halomesh_trace_sink",
            "prompt_token_ids": list(req.prompt_token_ids),
            "prompt_tokens_consumed": len(req.prompt_token_ids),
            "completion_token_ids": [11, 12],
        }

    def test_smoke_certifies_native_greedy_lifecycle_and_rejects_shortcuts(self):
        good = nemochonk.NemoChonkRunner(
            model_id="nemochonk", served_model="nemochonk", kv_pool_pages=1,
            transport=FakeGateway(), trace_provider=self._trace(), **_nemo_lifecycle(),
        )
        smoke = good.run_smoke(_nemo_request())
        self.assertTrue(smoke["smoke_complete"], smoke.get("smoke_errors"))
        self.assertEqual(smoke["status"], "completed")
        self.assertEqual(smoke["parity_verdict"], "not_run")
        reference = {"binary": "llama.cpp", "revision": "rev-1", "flags": {"ctx": 4096}}
        reference_runner = nemochonk.NemoChonkRunner(
            model_id="nemochonk", served_model="nemochonk", kv_pool_pages=1,
            transport=FakeGateway(), trace_provider=self._trace(), reference=reference,
            reference_transport=lambda req: {
                "prompt_token_ids": list(req.prompt_token_ids),
                "prompt_tokens_consumed": len(req.prompt_token_ids),
                "completion_token_ids": [11, 12],
                "finish_reason": "stop",
                "text": "answer",
            },
            **_nemo_lifecycle(),
        )
        ref_smoke = reference_runner.run_smoke(_nemo_request(arm="reference_runtime"))
        self.assertFalse(ref_smoke["smoke_complete"])
        self.assertIn("smoke_requires_native_drafting_off", ref_smoke["smoke_errors"])
        non_greedy = good.run_smoke(
            _nemo_request(sampling=SamplingConfig.positive_temp(temperature=0.7, top_p=0.95, seed=1, sampler="cat"))
        )
        self.assertFalse(non_greedy["smoke_complete"])
        self.assertIn("smoke_requires_greedy", non_greedy["smoke_errors"])
        no_lifecycle = nemochonk.NemoChonkRunner(
            model_id="nemochonk", served_model="nemochonk", kv_pool_pages=1,
            transport=FakeGateway(), trace_provider=self._trace(),
            observed_env_provider=_nemo_observed_env,
            observed_controls_provider=_nemo_observed_controls,
        )
        missing = no_lifecycle.run_smoke(_nemo_request())
        self.assertFalse(missing["smoke_complete"])
        self.assertIn("smoke_reset_protocol_unconfirmed", missing["smoke_errors"])
        self.assertIn("reset_protocol_unconfirmed", missing["missing_evidence"])
        no_consumed = nemochonk.NemoChonkRunner(
            model_id="nemochonk", served_model="nemochonk", kv_pool_pages=1,
            transport=FakeGateway(),
            trace_provider=lambda req, payload: {
                "prompt_token_ids": list(req.prompt_token_ids),
                "completion_token_ids": [11, 12],
            },
            **_nemo_lifecycle(),
        ).run_smoke(_nemo_request())
        self.assertFalse(no_consumed["smoke_complete"])
        self.assertIn("smoke_prompt_consumption_unverified", no_consumed["smoke_errors"])


class BridgeContractTests(unittest.TestCase):
    def test_bridge_rejects_kind_budget_and_lane_kind_violations(self):
        bridge = controller_bridge.Matched20Bridge(revision=dict(REV))
        for kind in ("prefill_cold", "tool_return_warm"):
            summary = _bridge_summary(kind=kind)
            with self.assertRaises(controller_bridge.ControllerInterfaceGap) as ctx:
                bridge.degrade_summary(summary, workload=WL, pair_id_prefix="F-pkt17-kind", pair_index=0)
            self.assertEqual(ctx.exception.code, "unsupported_kind")
        summary = _bridge_summary()
        summary["requests"][0]["kind"] = "prose"
        with self.assertRaises(controller_bridge.ControllerInterfaceGap) as ctx:
            bridge.degrade_summary(summary, workload=WL, pair_id_prefix="F-pkt17-lane", pair_index=0)
        self.assertEqual(ctx.exception.code, "lane_kind_mismatch")
        summary = _bridge_summary()
        summary["requests"][0].pop("kind")
        with self.assertRaises(controller_bridge.ControllerInterfaceGap) as ctx:
            bridge.degrade_summary(summary, workload=WL, pair_id_prefix="F-pkt17-lane", pair_index=0)
        self.assertEqual(ctx.exception.code, "malformed_summary")
        prose_wl = workloads.workload_by_id("prose_active")
        prose_summary = _bridge_summary(kind="prose", workload=prose_wl)
        with self.assertRaises(controller_bridge.ControllerInterfaceGap) as ctx:
            bridge.degrade_summary(prose_summary, workload=prose_wl, pair_id_prefix="F-pkt17-budget", pair_index=0)
        self.assertEqual(ctx.exception.code, "unsupported_budget")
        with self.assertRaises(controller_bridge.ControllerInterfaceGap) as ctx:
            bridge.degrade_summary(_bridge_summary(budget=WL.max_new_tokens + 1), workload=WL, pair_id_prefix="F-pkt17-budget", pair_index=0)
        self.assertEqual(ctx.exception.code, "budget_mismatch")
        summary = _bridge_summary()
        summary["requests"][0]["candidate_finish"] = 3
        summary["requests"][0]["baseline_finish"] = "stop"
        summary["requests"][0]["baseline_output"] = 5
        summary["requests"][0]["candidate_output"] = 5
        record = bridge.degrade_summary(summary, workload=WL, pair_id_prefix="F-pkt17-finish", pair_index=0)[0]
        schema.validate_record(record)
        schema.validate_exported_schema(record)
        self.assertIn("finish_reason_unmapped", record["extras"]["sides"]["B"]["missing_evidence"])


class ConfinementTests(unittest.TestCase):
    def _file_workload(self, relative):
        base = workloads.workload_by_id("tool_return_warm_8192")
        return dataclasses.replace(base, prompt_token_ids_file=relative)

    def test_prompt_file_traversal_and_symlink_escape_refused_before_touching_outside(self):
        with tempfile.TemporaryDirectory(prefix="hm-pkt17-conf-") as tmp:
            root = Path(tmp) / "root"
            root.mkdir(mode=0o700)
            outside = Path(tmp) / "outside.json"
            for relative in ("../outside.json", "nested/../../outside.json", str(outside)):
                workload = self._file_workload(relative)
                with self.assertRaises(ValueError):
                    workload.write_prompt_file(root)
                self.assertFalse(outside.exists())
            outside_dir = Path(tmp) / "outside_dir"
            outside_dir.mkdir(mode=0o755)
            os.chmod(outside_dir, 0o755)
            link = root / "link"
            os.symlink(outside_dir, link)
            workload = self._file_workload("link/prompt.json")
            with self.assertRaises(ValueError):
                workload.write_prompt_file(root)
            self.assertEqual(list(outside_dir.iterdir()), [])
            self.assertEqual(os.stat(outside_dir).st_mode & 0o777, 0o755)

    def test_nested_prompt_file_is_private_and_does_not_chmod_ancestors(self):
        with tempfile.TemporaryDirectory(prefix="hm-pkt17-conf-") as tmp:
            ancestor = Path(tmp) / "ancestor"
            ancestor.mkdir(mode=0o755)
            os.chmod(ancestor, 0o755)
            outdir = ancestor / "out"
            workload = self._file_workload("nested/dir/prompt.json")
            evidence = harness._materialize_prompt_file(workload, outdir)
            self.assertEqual(evidence["path"], "nested/dir/prompt.json")
            path = outdir / "nested" / "dir" / "prompt.json"
            self.assertTrue(path.exists())
            self.assertEqual(os.stat(path).st_mode & 0o777, 0o600)
            self.assertEqual(os.stat(path.parent).st_mode & 0o777, 0o700)
            self.assertEqual(os.stat(ancestor).st_mode & 0o777, 0o755)


if __name__ == "__main__":
    unittest.main()
