import copy
import json
import tempfile
import unittest
from pathlib import Path

from matched_harness import harness, schema, workloads
from matched_harness.nemochonk import (
    NEMOCHONK_SPLIT_DIGESTS,
    NEMOCHONK_TARGET_REVISION,
    NemoChonkRunner,
    build_nemochonk_identity,
)
from matched_harness.runner import RunnerRequest, SamplingConfig, arm_env, arm_selectors
from test_helpers import REV, read_json

WL = workloads.workload_by_id("coding_merge_spans")
PROMPT_TEXT = WL.prompt


def _observed_env(req):
    return arm_env(req.arm, target="nemochonk")


def _observed_controls(req):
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


def _lifecycle_kwargs():
    return dict(
        fresh_launch_receipt_ref=lambda req: f"launch:{req.run_id}",
        restoration_receipt_ref=lambda req: f"restoration:{req.run_id}",
        receipt_ref=lambda req: f"receipt:{req.run_id}",
        reset_boundary_confirmed=True,
        reset_receipt_ref=lambda req: f"reset:{req.run_id}",
        observed_env_provider=_observed_env,
        observed_controls_provider=_observed_controls,
    )


def _nemo_request(*, arm="native_drafting_off", selectors=None, run_id="nemo-run-1", scope_key="scope-nemo-1", prompt_text=PROMPT_TEXT):
    return RunnerRequest(
        run_id=run_id,
        target="nemochonk",
        workload_id=WL.id,
        prompt_token_ids=tuple(WL.prompt_token_ids),
        max_new_tokens=WL.max_new_tokens,
        arm=arm,
        selectors=dict(selectors or arm_selectors(arm, target="nemochonk")),
        env={},
        sampling=SamplingConfig.greedy(),
        scope_key=scope_key,
        prompt_text=prompt_text,
    )


class FakeGateway:
    def __init__(self, *, ready=None, armor=True, models=None, chat_status=200, chat_body=None):
        self.ready = ready if ready is not None else {"status": "ready", "backend": True, "armor": armor, "audio": False}
        self.models = models if models is not None else [{"id": "nemochonk"}]
        self.chat_status = chat_status
        self.chat_body = chat_body if chat_body is not None else {
            "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}]
        }
        self.headers_seen = []
        self.calls = []

    def __call__(self, method, path, payload, headers):
        self.calls.append((method, path))
        if headers:
            self.headers_seen.append(dict(headers))
        if method == "GET" and path == "/health":
            return 200, {"status": "ok"}
        if method == "GET" and path == "/ready":
            return 200, dict(self.ready)
        if method == "GET" and path == "/v1/models":
            return 200, {"object": "list", "data": list(self.models)}
        if method == "POST" and path == "/v1/chat/completions":
            return self.chat_status, dict(self.chat_body)
        return 404, {"error": "not_found"}


def _runner(gateway=None, **kwargs):
    defaults = dict(
        model_id="nemochonk",
        api_key="secret-test-key-value",
        served_model="nemochonk",
        kv_pool_pages=4096,
        transport=gateway or FakeGateway(),
        observed_env_provider=_observed_env,
        observed_controls_provider=_observed_controls,
    )
    defaults.update(kwargs)
    return NemoChonkRunner(**defaults)


class NemoChonkIdentityTests(unittest.TestCase):
    def test_standardized_identity_fields_and_values(self):
        identity = build_nemochonk_identity("nemochonk", 8192)
        self.assertEqual(identity["target_revision"], NEMOCHONK_TARGET_REVISION)
        self.assertEqual(identity["architecture"], "nemochonk")
        self.assertEqual(identity["max_context_tokens"], 1048576)
        self.assertEqual(identity["drafting"], "off")
        self.assertEqual(identity["drafter_bytes"], 0)
        self.assertIs(identity["spec_enabled"], False)
        self.assertIs(identity["vision_enabled"], False)
        self.assertIs(identity["text_mode"], True)
        self.assertEqual(identity["prefix_cache"], "disabled")
        self.assertEqual(identity["output_head"], "gguf_output.weight")
        self.assertEqual(identity["split_digests"], list(NEMOCHONK_SPLIT_DIGESTS))
        self.assertEqual(len(identity["split_digests"]), 6)
        self.assertEqual(identity["kv_pool_pages"], 8192)
        self.assertNotIn("tokenizer_hash_blake3", identity)
        with_tokenizer = build_nemochonk_identity("nemochonk", 8192, tokenizer_hash_blake3="a" * 64)
        self.assertEqual(with_tokenizer["tokenizer_hash_blake3"], "a" * 64)
        with self.assertRaises(ValueError):
            build_nemochonk_identity("nemochonk", None)
        with self.assertRaises(ValueError):
            build_nemochonk_identity("nemochonk", 1, tokenizer_hash_blake3="not-hex")

    def test_identity_required_at_construction_and_served_model_match(self):
        with self.assertRaises(ValueError):
            NemoChonkRunner(model_id="nemochonk", transport=FakeGateway())
        with self.assertRaises(ValueError):
            NemoChonkRunner(model_id="nemochonk", identity=build_nemochonk_identity("other", 1), transport=FakeGateway())


class NemoChonkAdapterTests(unittest.TestCase):
    def test_text_only_response_never_infers_token_ids(self):
        gateway = FakeGateway()
        runner = _runner(gateway)
        result = runner.generate(_nemo_request())
        self.assertEqual(result.status, "completed")
        self.assertEqual(result.text, "answer")
        self.assertEqual(result.stop_reason, "eos")
        self.assertFalse(result.raw_token_ids_retained)
        self.assertIsNone(result.tokens)
        self.assertEqual(result.tokens_committed, 0)
        self.assertFalse(result.steps_instrumented)
        self.assertIsNone(result.steps)
        for item in ("raw_token_ids", "step_logs", "routing_fingerprint", "state_hash", "logits", "draft_source"):
            self.assertIn(item, result.missing_evidence)
        self.assertEqual(result.identity["drafting"], "off")
        self.assertEqual(result.controller_evidence["controller"], "nemochonk-gateway-adapter")

    def test_explicit_trace_provider_retains_raw_ids(self):
        gateway = FakeGateway()
        runner = _runner(gateway, trace_provider=lambda req, payload: {
            "source": "halomesh_trace_sink",
            "prompt_token_ids": list(req.prompt_token_ids),
            "completion_token_ids": [11, 12, 13],
            "prompt_tokens_consumed": len(req.prompt_token_ids),
            "receipt_ref": "trace-receipt-1",
        })
        result = runner.generate(_nemo_request())
        self.assertTrue(result.raw_token_ids_retained)
        self.assertEqual(result.tokens, [11, 12, 13])
        self.assertEqual(result.tokens_committed, 3)
        self.assertEqual(result.prompt_tokens_consumed, len(WL.prompt_token_ids))
        self.assertEqual(result.instrumentation["raw_token_ids_source"], "halomesh_trace_sink")
        self.assertEqual(result.instrumentation["raw_token_ids_receipt_ref"], "trace-receipt-1")
        self.assertNotIn("raw_token_ids", result.missing_evidence)
        self.assertIn("step_logs", result.missing_evidence)
        self.assertIn("step_metadata", result.missing_evidence)

    def test_explicit_response_token_fields_are_used_when_present(self):
        gateway = FakeGateway(chat_body={
            "choices": [{"message": {"content": "answer"}, "finish_reason": "stop"}],
            "prompt_token_ids": list(WL.prompt_token_ids),
            "completion_token_ids": [21, 22],
            "token_ids_source": "private_completion_receipt",
        })
        result = _runner(gateway).generate(_nemo_request())
        self.assertTrue(result.raw_token_ids_retained)
        self.assertEqual(result.tokens, [21, 22])
        self.assertEqual(result.instrumentation["raw_token_ids_source"], "private_completion_receipt")

    def test_prompt_mismatch_and_invalid_trace_fail_closed(self):
        mismatch = _runner(FakeGateway(), trace_provider=lambda req, payload: {
            "prompt_token_ids": list(req.prompt_token_ids)[:-1],
            "completion_token_ids": [11],
        }).generate(_nemo_request())
        self.assertFalse(mismatch.raw_token_ids_retained)
        self.assertIsNone(mismatch.tokens)
        self.assertIn("prompt_token_mismatch", mismatch.missing_evidence)
        invalid = _runner(FakeGateway(), trace_provider=lambda req, payload: {
            "prompt_token_ids": list(req.prompt_token_ids),
            "completion_token_ids": [-1],
        }).generate(_nemo_request())
        self.assertFalse(invalid.raw_token_ids_retained)
        self.assertIn("invalid_trace_token_ids", invalid.missing_evidence)
        erroring = _runner(FakeGateway(), trace_provider=lambda req, payload: (_ for _ in ()).throw(RuntimeError("boom"))).generate(_nemo_request())
        self.assertFalse(erroring.raw_token_ids_retained)
        self.assertIn("trace_provider_error", erroring.missing_evidence)

    def test_drafting_on_selector_is_rejected(self):
        selectors = arm_selectors("native_drafting_off", target="nemochonk")
        selectors["drafting"] = "on"
        result = _runner(FakeGateway()).generate(_nemo_request(selectors=selectors))
        self.assertEqual(result.status, "failed")
        self.assertIn("nemochonk_drafting_off_violation", result.missing_evidence)
        self.assertIn("drafting_not_off", result.missing_evidence)

    def test_gateway_failures_are_held_out_fail_closed(self):
        not_ready = _runner(FakeGateway(ready={"status": "loading", "backend": False, "armor": True, "audio": False})).generate(_nemo_request())
        self.assertEqual(not_ready.status, "failed")
        self.assertIn("gateway_not_ready", not_ready.missing_evidence)
        no_armor = _runner(FakeGateway(armor=False)).generate(_nemo_request())
        self.assertIn("armor_disabled", no_armor.missing_evidence)
        wrong_model = _runner(FakeGateway(models=[{"id": "other"}])).generate(_nemo_request())
        self.assertIn("served_model_mismatch", wrong_model.missing_evidence)
        http_500 = _runner(FakeGateway(chat_status=500, chat_body={"error": "boom"})).generate(_nemo_request())
        self.assertIn("http_status_500", http_500.missing_evidence)
        def chat_transport_error(method, path, payload, headers):
            if method == "GET" and path == "/health":
                return 200, {"status": "ok"}
            if method == "GET" and path == "/ready":
                return 200, {"status": "ready", "backend": True, "armor": True, "audio": False}
            if method == "GET" and path == "/v1/models":
                return 200, {"object": "list", "data": [{"id": "nemochonk"}]}
            return 0, {"error": "transport_error"}

        transport_error = _runner(chat_transport_error).generate(_nemo_request())
        self.assertIn("transport_error", transport_error.missing_evidence)

    def test_unmapped_finish_reason_is_flagged(self):
        gateway = FakeGateway(chat_body={"choices": [{"message": {"content": "x"}, "finish_reason": "mystery"}]})
        result = _runner(gateway).generate(_nemo_request())
        self.assertEqual(result.stop_reason, "error")
        self.assertIn("finish_reason_unmapped", result.missing_evidence)

    def test_reasoning_only_and_max_tokens(self):
        gateway = FakeGateway(chat_body={"choices": [{"message": {"content": "", "reasoning_content": "thinking"}, "finish_reason": "length"}]})
        result = _runner(gateway).generate(_nemo_request())
        self.assertTrue(result.reasoning_only)
        self.assertEqual(result.stop_reason, "max_tokens")
        self.assertTrue(result.truncated)

    def test_credentials_never_recorded(self):
        gateway = FakeGateway()
        runner = _runner(gateway, trace_provider=lambda req, payload: {
            "prompt_token_ids": list(req.prompt_token_ids),
            "completion_token_ids": [11],
        })
        result = runner.generate(_nemo_request())
        payload = result.artifact_payload(_nemo_request())
        serialized = json.dumps(payload, sort_keys=True) + json.dumps(runner.identity, sort_keys=True)
        self.assertNotIn("secret-test-key-value", serialized)
        self.assertTrue(any(headers.get("Authorization") == "Bearer secret-test-key-value" for headers in gateway.headers_seen))
        self.assertNotIn("Authorization", json.dumps(payload, sort_keys=True))

    def test_smoke_helper_is_not_parity(self):
        runner = _runner(FakeGateway(), trace_provider=lambda req, payload: {
            "prompt_token_ids": list(req.prompt_token_ids),
            "prompt_tokens_consumed": len(req.prompt_token_ids),
            "completion_token_ids": [11, 12],
        }, **_lifecycle_kwargs())
        smoke = runner.run_smoke(_nemo_request())
        self.assertTrue(smoke["smoke_only"])
        self.assertTrue(smoke["smoke_complete"])
        self.assertEqual(smoke["status"], "completed")
        self.assertEqual(smoke["parity_verdict"], "not_run")
        self.assertTrue(smoke["raw_token_ids_retained"])
        self.assertEqual(smoke["tokens_committed"], 2)
        self.assertEqual(smoke["identity"]["architecture"], "nemochonk")

    def test_smoke_empty_or_text_only_completion_is_not_complete(self):
        empty_gateway = FakeGateway(chat_body={"choices": [{"message": {"content": ""}, "finish_reason": "stop"}]})
        empty = _runner(empty_gateway).run_smoke(_nemo_request())
        self.assertFalse(empty["smoke_complete"])
        self.assertEqual(empty["status"], "incomplete")
        self.assertEqual(empty["parity_verdict"], "not_run")
        self.assertFalse(empty["raw_token_ids_retained"])
        text_only = _runner(FakeGateway()).run_smoke(_nemo_request())
        self.assertFalse(text_only["smoke_complete"])
        self.assertEqual(text_only["status"], "incomplete")
        self.assertEqual(text_only["parity_verdict"], "not_run")
        error_stop = _runner(
            FakeGateway(chat_body={"choices": [{"message": {"content": "answer"}, "finish_reason": "error"}]}),
            trace_provider=lambda req, payload: {
                "prompt_token_ids": list(req.prompt_token_ids),
                "prompt_tokens_consumed": len(req.prompt_token_ids),
                "completion_token_ids": [11],
            },
        ).run_smoke(_nemo_request())
        self.assertFalse(error_stop["smoke_complete"])
        self.assertEqual(error_stop["status"], "incomplete")
        self.assertEqual(error_stop["parity_verdict"], "not_run")

    def test_reset_requires_boundary_and_recorded_receipts(self):
        base = _runner(
            FakeGateway(),
            fresh_launch_receipt_ref="launch:1",
            restoration_receipt_ref="restoration:1",
            receipt_ref="receipt:1",
            reset_receipt_ref="reset:1",
            reset_boundary_confirmed=False,
        )
        result = base.generate(_nemo_request())
        self.assertEqual(result.reset_protocol["suffix_store"], "not_reset")
        self.assertEqual(result.reset_protocol["template_history"], "not_reset")
        self.assertIn("reset_protocol_unconfirmed", result.missing_evidence)
        self.assertNotIn("reset_receipt_unrecorded", result.missing_evidence)
        no_receipt = _runner(
            FakeGateway(),
            fresh_launch_receipt_ref="launch:1",
            restoration_receipt_ref="restoration:1",
            receipt_ref="receipt:1",
            reset_boundary_confirmed=True,
        )
        missing = no_receipt.generate(_nemo_request())
        self.assertEqual(missing.reset_protocol["suffix_store"], "not_reset")
        self.assertIn("reset_protocol_unconfirmed", missing.missing_evidence)
        self.assertIn("reset_receipt_unrecorded", missing.missing_evidence)
        confirmed = _runner(
            FakeGateway(),
            fresh_launch_receipt_ref="launch:1",
            restoration_receipt_ref="restoration:1",
            receipt_ref="receipt:1",
            reset_receipt_ref="reset:1",
            reset_boundary_confirmed=True,
        ).generate(_nemo_request())
        self.assertEqual(confirmed.reset_protocol["suffix_store"], "cleared")
        self.assertEqual(confirmed.reset_protocol["template_history"], "reset")
        self.assertEqual(confirmed.reset_protocol["scope_key"], "scope-nemo-1")
        self.assertNotIn("reset_protocol_unconfirmed", confirmed.missing_evidence)
        self.assertNotIn("reset_receipt_unrecorded", confirmed.missing_evidence)

    def test_missing_receipts_are_recorded_and_failed_requests_never_claim_reset(self):
        unrecorded = _runner(FakeGateway(), reset_boundary_confirmed=True).generate(_nemo_request())
        self.assertEqual(unrecorded.reset_protocol["suffix_store"], "not_reset")
        for item in ("fresh_launch_receipt_unrecorded", "restoration_receipt_unrecorded", "controller_receipt_unrecorded", "reset_protocol_unconfirmed", "reset_receipt_unrecorded"):
            self.assertIn(item, unrecorded.missing_evidence)
        failed = _runner(
            FakeGateway(ready={"status": "loading", "backend": False, "armor": True, "audio": False}),
            fresh_launch_receipt_ref="launch:1",
            restoration_receipt_ref="restoration:1",
            receipt_ref="receipt:1",
            reset_receipt_ref="reset:1",
            reset_boundary_confirmed=True,
        ).generate(_nemo_request())
        self.assertEqual(failed.status, "failed")
        self.assertEqual(failed.reset_protocol["suffix_store"], "not_reset")
        self.assertEqual(failed.reset_protocol["template_history"], "not_reset")
        self.assertIn("reset_protocol_unconfirmed", failed.missing_evidence)
        self.assertIn("gateway_not_ready", failed.missing_evidence)

    def test_gateway_readiness_is_checked_fresh_every_request(self):
        gateway = FakeGateway()
        runner = _runner(gateway)
        first = runner.generate(_nemo_request(run_id="nemo-run-1"))
        self.assertEqual(first.status, "completed")
        second = runner.generate(_nemo_request(run_id="nemo-run-2"))
        self.assertEqual(second.status, "completed")
        self.assertEqual(gateway.calls.count(("GET", "/health")), 2)
        self.assertEqual(gateway.calls.count(("GET", "/ready")), 2)
        self.assertEqual(gateway.calls.count(("GET", "/v1/models")), 2)
        self.assertEqual(gateway.calls.count(("POST", "/v1/chat/completions")), 2)
        gateway.ready = {"status": "loading", "backend": False, "armor": True, "audio": False}
        third = runner.generate(_nemo_request(run_id="nemo-run-3"))
        self.assertEqual(third.status, "failed")
        self.assertIn("gateway_not_ready", third.missing_evidence)
        self.assertEqual(gateway.calls.count(("GET", "/health")), 3)
        self.assertEqual(gateway.calls.count(("GET", "/ready")), 3)
        self.assertEqual(gateway.calls.count(("GET", "/v1/models")), 2)
        self.assertEqual(gateway.calls.count(("POST", "/v1/chat/completions")), 2)

    def test_trace_prompt_ids_and_consumed_count_are_never_inferred(self):
        no_prompt_ids = _runner(
            FakeGateway(),
            trace_provider=lambda req, payload: {
                "completion_token_ids": [11, 12],
                "prompt_tokens_consumed": len(req.prompt_token_ids),
            },
        ).generate(_nemo_request())
        self.assertFalse(no_prompt_ids.raw_token_ids_retained)
        self.assertIsNone(no_prompt_ids.prompt_tokens_consumed)
        self.assertIn("trace_missing_prompt_token_ids", no_prompt_ids.missing_evidence)
        self.assertIn("raw_token_ids", no_prompt_ids.missing_evidence)
        no_consumed = _runner(
            FakeGateway(),
            trace_provider=lambda req, payload: {
                "prompt_token_ids": list(req.prompt_token_ids),
                "completion_token_ids": [11, 12],
            },
        ).generate(_nemo_request())
        self.assertTrue(no_consumed.raw_token_ids_retained)
        self.assertIsNone(no_consumed.prompt_tokens_consumed)
        self.assertTrue(no_consumed.truncated_input)
        self.assertIn("prompt_tokens_consumed_unreported", no_consumed.missing_evidence)
        self.assertIn("input_truncated", no_consumed.missing_evidence)
        bad_count = _runner(
            FakeGateway(),
            trace_provider=lambda req, payload: {
                "prompt_token_ids": list(req.prompt_token_ids),
                "prompt_tokens_consumed": len(req.prompt_token_ids) - 1,
                "completion_token_ids": [11, 12],
            },
        ).generate(_nemo_request())
        self.assertFalse(bad_count.raw_token_ids_retained)
        self.assertIsNone(bad_count.prompt_tokens_consumed)
        self.assertIn("prompt_tokens_consumed_mismatch", bad_count.missing_evidence)

    def test_reference_runtime_requires_identity_and_transport(self):
        no_transport = _runner(FakeGateway(), reference={"binary": "llama.cpp", "revision": "abc", "flags": {"ctx": 4096}})
        result = no_transport.generate(_nemo_request(arm="reference_runtime"))
        self.assertEqual(result.status, "failed")
        self.assertIn("reference_runtime_unconfigured", result.missing_evidence)
        no_identity = _runner(FakeGateway(), reference_transport=lambda req: {"completion_token_ids": [11], "finish_reason": "stop"})
        result = no_identity.generate(_nemo_request(arm="reference_runtime"))
        self.assertIn("reference_identity_missing", result.missing_evidence)
        reference = {"binary": "llama.cpp", "revision": "rev-1", "flags": {"ctx": 4096, "ngl": 99}}
        runner = _runner(
            FakeGateway(),
            reference=reference,
            reference_transport=lambda req: {
                "prompt_token_ids": list(req.prompt_token_ids),
                "prompt_tokens_consumed": len(req.prompt_token_ids),
                "completion_token_ids": [11, 12, 13],
                "finish_reason": "stop",
                "text": "answer",
            },
        )
        result = runner.generate(_nemo_request(arm="reference_runtime"))
        self.assertEqual(result.status, "completed")
        self.assertTrue(result.raw_token_ids_retained)
        self.assertEqual(result.tokens, [11, 12, 13])
        self.assertEqual(result.reference, reference)
        self.assertEqual(result.prompt_tokens_consumed, len(WL.prompt_token_ids))
        self.assertEqual(result.observed_prompt_token_ids, list(WL.prompt_token_ids))
        self.assertIn("step_logs", result.missing_evidence)
        missing_ids = _runner(
            FakeGateway(),
            reference=reference,
            reference_transport=lambda req: {
                "prompt_tokens_consumed": len(req.prompt_token_ids),
                "completion_token_ids": [11, 12, 13],
                "finish_reason": "stop",
                "text": "answer",
            },
        ).generate(_nemo_request(arm="reference_runtime"))
        self.assertIsNone(missing_ids.prompt_tokens_consumed)
        self.assertIsNone(missing_ids.observed_prompt_token_ids)
        self.assertTrue(missing_ids.truncated_input)
        for item in ("prompt_token_ids", "prompt_tokens_consumed_unreported", "input_truncated"):
            self.assertIn(item, missing_ids.missing_evidence)
        missing_count = _runner(
            FakeGateway(),
            reference=reference,
            reference_transport=lambda req: {
                "prompt_token_ids": list(req.prompt_token_ids),
                "completion_token_ids": [11, 12, 13],
                "finish_reason": "stop",
                "text": "answer",
            },
        ).generate(_nemo_request(arm="reference_runtime"))
        self.assertIsNone(missing_count.prompt_tokens_consumed)
        self.assertTrue(missing_count.truncated_input)
        self.assertIn("prompt_tokens_consumed_unreported", missing_count.missing_evidence)
        self.assertIn("input_truncated", missing_count.missing_evidence)
        unmapped = _runner(
            FakeGateway(),
            reference=reference,
            reference_transport=lambda req: {
                "prompt_token_ids": list(req.prompt_token_ids),
                "prompt_tokens_consumed": len(req.prompt_token_ids),
                "completion_token_ids": [11, 12, 13],
                "finish_reason": "mystery",
                "text": "answer",
            },
        ).generate(_nemo_request(arm="reference_runtime"))
        self.assertEqual(unmapped.stop_reason, "error")
        self.assertIn("finish_reason_unmapped", unmapped.missing_evidence)


class NemoChonkHarnessIntegrationTests(unittest.TestCase):
    def _study(self, tmp, *, tokens_a=(11, 12, 13), tokens_b=(11, 12, 13)):
        gateway = FakeGateway()
        reference = {"binary": "llama.cpp", "revision": "rev-1", "flags": {"ctx": 4096}}
        runner = NemoChonkRunner(
            model_id="nemochonk",
            served_model="nemochonk",
            kv_pool_pages=4096,
            transport=gateway,
            reference=reference,
            reference_transport=lambda req: {
                "prompt_token_ids": list(req.prompt_token_ids),
                "prompt_tokens_consumed": len(req.prompt_token_ids),
                "completion_token_ids": list(tokens_b),
                "finish_reason": "stop",
                "text": "answer",
            },
            trace_provider=lambda req, payload: {
                "source": "halomesh_trace_sink",
                "prompt_token_ids": list(req.prompt_token_ids),
                "completion_token_ids": list(tokens_a),
                "prompt_tokens_consumed": len(req.prompt_token_ids),
            },
            matched_summary_sha256="f" * 64,
            fresh_launch_receipt_ref=lambda req: f"launch-receipt:{req.run_id}",
            restoration_receipt_ref=lambda req: f"restoration-receipt:{req.run_id}",
            receipt_ref=lambda req: f"controller-receipt:{req.run_id}",
            reset_boundary_confirmed=True,
            reset_receipt_ref=lambda req: f"reset-receipt:{req.run_id}",
            observed_env_provider=_observed_env,
            observed_controls_provider=_observed_controls,
            invocation="nemochonk-adapter matched pair",
        )
        config = harness.StudyConfig(
            study_id="nemo-dev-study",
            revision=dict(REV),
            target="nemochonk",
            workload_ids=("coding_merge_spans",),
            pair_count=5,
            resamples=20,
            synthetic=False,
        )
        summary = harness.run_study(config, runner, outdir=Path(tmp) / "study")
        return summary, Path(tmp) / "study"

    def test_nemochonk_matched_study_record_is_schema_valid(self):
        with tempfile.TemporaryDirectory(prefix="hm-nemo-") as tmp:
            summary, outdir = self._study(tmp)
            self.assertEqual(summary["record_count"], 5)
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["target"], "nemochonk")
            self.assertEqual(record["record_type"], "matched_pair")
            self.assertEqual(record["controls"]["arm_left"], "native_drafting_off")
            self.assertEqual(record["controls"]["arm_right"], "reference_runtime")
            self.assertEqual(record["controls"]["toggled_setting"], "runtime")
            self.assertEqual(record["controls"]["kind"], "code")
            self.assertEqual(record["controls"]["temperature"], 0.0)
            self.assertEqual(record["controls"]["controller"]["matched_summary_sha256"], "f" * 64)
            self.assertIn("launch-receipt:", record["controls"]["controller"]["fresh_launch_ref"])
            self.assertEqual(record["controls"]["reset_evidence"]["per_step_draft_source_logged"], False)
            self.assertEqual(record["comparison"]["parity_verdict"], "established")
            self.assertEqual(record["comparison"]["result"], "identical")
            self.assertEqual(record["extras"]["identity"]["architecture"], "nemochonk")
            self.assertEqual(record["extras"]["identity"]["split_digests"], list(NEMOCHONK_SPLIT_DIGESTS))
            self.assertEqual(record["extras"]["reference"], {"binary": "llama.cpp", "revision": "rev-1", "flags": {"ctx": 4096}})
            for label in ("A", "B"):
                self.assertFalse(record["sides"][label]["steps_instrumented"])
                self.assertIsNone(record["sides"][label]["steps"])
                self.assertIn("step_logs", record["comparison"]["missing_evidence"])
                self.assertIn("routing_fingerprint", record["comparison"]["missing_evidence"])
                self.assertIn("state_hash", record["comparison"]["missing_evidence"])
            self.assertNotIn("secret-test-key-value", json.dumps(record, sort_keys=True))

    def test_nemochonk_divergence_is_undetermined_and_unverified(self):
        with tempfile.TemporaryDirectory(prefix="hm-nemo-") as tmp:
            summary, outdir = self._study(tmp, tokens_a=(11, 12, 13), tokens_b=(11, 12, 99))
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["comparison"]["parity_verdict"], "failed")
            self.assertEqual(record["comparison"]["first_divergent_index"], 2)
            self.assertEqual(record["comparison"]["first_divergent_ordinal"], 3)
            self.assertEqual(record["comparison"]["result"], "token_divergence")
            self.assertEqual(record["comparison"]["divergence"]["class"], "undetermined")
            self.assertEqual(record["comparison"]["divergence"]["confidence"], "unverified")
            self.assertIn("logits", record["comparison"]["missing_evidence"])

    def test_nemochonk_schema_rejects_bad_identity_reference_and_steps(self):
        with tempfile.TemporaryDirectory(prefix="hm-nemo-") as tmp:
            _, outdir = self._study(tmp)
            base = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(base)
            bad = copy.deepcopy(base)
            del bad["extras"]["identity"]["split_digests"]
            with self.assertRaises(schema.RecordError):
                schema.validate_record(bad)
            bad = copy.deepcopy(base)
            bad["extras"]["identity"]["api_key"] = "nope"
            with self.assertRaises(schema.RecordError):
                schema.validate_record(bad)
            bad = copy.deepcopy(base)
            bad["extras"]["identity"]["extra_field"] = "invented"
            with self.assertRaises(schema.RecordError):
                schema.validate_record(bad)
            bad = copy.deepcopy(base)
            bad["extras"]["identity"]["architecture"] = "other"
            with self.assertRaises(schema.RecordError):
                schema.validate_record(bad)
            bad = copy.deepcopy(base)
            del bad["extras"]["reference"]
            with self.assertRaises(schema.RecordError):
                schema.validate_record(bad)
            bad = copy.deepcopy(base)
            bad["sides"]["A"]["steps_instrumented"] = True
            with self.assertRaises(schema.RecordError):
                schema.validate_record(bad)
            bad = copy.deepcopy(base)
            bad["comparison"]["missing_evidence"].remove("step_logs")
            with self.assertRaises(schema.RecordError):
                schema.validate_record(bad)
            bad = copy.deepcopy(base)
            bad["controls"]["mode_selectors"]["A"]["drafting"] = "on"
            with self.assertRaises(schema.RecordError):
                schema.validate_record(bad)
            bad = copy.deepcopy(base)
            bad["comparison"]["first_divergent_index"] = 0
            bad["comparison"]["first_divergent_ordinal"] = 1
            bad["comparison"]["greedy_exact_match"] = False
            bad["comparison"]["result"] = "token_divergence"
            bad["comparison"]["divergence"] = {
                "index": 0,
                "token_A": 11,
                "token_B": 99,
                "class": "routing",
                "confidence": "proven",
                "evidence": {"routing_diff": {"x": 1}},
            }
            with self.assertRaises(schema.RecordError):
                schema.validate_record(bad)

    def _run_variant(self, tmp, *, reference_payload=None, trace_payload=None, **runner_kwargs):
        gateway = FakeGateway()
        reference = {"binary": "llama.cpp", "revision": "rev-1", "flags": {"ctx": 4096}}

        def default_reference(req):
            return {
                "prompt_token_ids": list(req.prompt_token_ids),
                "prompt_tokens_consumed": len(req.prompt_token_ids),
                "completion_token_ids": [11, 12, 13],
                "finish_reason": "stop",
                "text": "answer",
            }

        def default_trace(req, payload):
            return {
                "source": "halomesh_trace_sink",
                "prompt_token_ids": list(req.prompt_token_ids),
                "prompt_tokens_consumed": len(req.prompt_token_ids),
                "completion_token_ids": [11, 12, 13],
            }

        defaults = dict(
            model_id="nemochonk",
            served_model="nemochonk",
            kv_pool_pages=4096,
            transport=gateway,
            reference=reference,
            reference_transport=reference_payload if reference_payload is not None else default_reference,
            trace_provider=trace_payload if trace_payload is not None else default_trace,
            matched_summary_sha256="f" * 64,
            fresh_launch_receipt_ref=lambda req: f"launch:{req.run_id}",
            restoration_receipt_ref=lambda req: f"restoration:{req.run_id}",
            receipt_ref=lambda req: f"receipt:{req.run_id}",
            reset_boundary_confirmed=True,
            reset_receipt_ref=lambda req: f"reset:{req.run_id}",
            observed_env_provider=_observed_env,
            observed_controls_provider=_observed_controls,
            invocation="nemochonk adapter variant",
        )
        defaults.update(runner_kwargs)
        runner = NemoChonkRunner(**defaults)
        config = harness.StudyConfig(
            study_id="nemo-variant",
            revision=dict(REV),
            target="nemochonk",
            workload_ids=("coding_merge_spans",),
            pair_count=5,
            warmup=False,
            resamples=20,
            synthetic=False,
        )
        outdir = Path(tmp) / "study"
        harness.run_study(config, runner, outdir=outdir)
        record = read_json(sorted((outdir / "records").glob("*.json"))[0])
        schema.validate_record(record)
        return record

    def test_nemochonk_missing_reset_receipts_or_prompt_ids_cannot_establish(self):
        with tempfile.TemporaryDirectory(prefix="hm-nemo-") as tmp:
            no_boundary = self._run_variant(tmp, reset_boundary_confirmed=False)
            self.assertEqual(no_boundary["comparison"]["parity_verdict"], "incomplete")
            self.assertEqual(no_boundary["controls"]["draft_state_reset"]["suffix_store"], "not_reset")
            self.assertIn("reset_protocol_unconfirmed", no_boundary["comparison"]["missing_evidence"])
            self.assertIn("reset_protocol_unconfirmed", no_boundary["extras"]["binding"]["pair"]["missing"])
        with tempfile.TemporaryDirectory(prefix="hm-nemo-") as tmp:
            no_receipts = self._run_variant(
                tmp,
                fresh_launch_receipt_ref=None,
                restoration_receipt_ref=None,
                receipt_ref=None,
            )
            self.assertEqual(no_receipts["comparison"]["parity_verdict"], "incomplete")
            self.assertEqual(no_receipts["controls"]["draft_state_reset"]["suffix_store"], "not_reset")
            for item in (
                "fresh_launch_receipt_unrecorded",
                "restoration_receipt_unrecorded",
                "controller_receipt_unrecorded",
                "reset_protocol_unconfirmed",
            ):
                self.assertIn(item, no_receipts["comparison"]["missing_evidence"])
        with tempfile.TemporaryDirectory(prefix="hm-nemo-") as tmp:
            no_ref_ids = self._run_variant(
                tmp,
                reference_payload=lambda req: {
                    "prompt_tokens_consumed": len(req.prompt_token_ids),
                    "completion_token_ids": [11, 12, 13],
                    "finish_reason": "stop",
                    "text": "answer",
                },
            )
            self.assertEqual(no_ref_ids["comparison"]["parity_verdict"], "incomplete")
            for item in ("prompt_token_ids", "prompt_tokens_consumed_unreported", "input_truncated", "prompt_token_ids_unobserved"):
                self.assertIn(item, no_ref_ids["comparison"]["missing_evidence"])
            self.assertIn("prompt_token_ids_unobserved", no_ref_ids["extras"]["binding"]["pair"]["missing"])
        with tempfile.TemporaryDirectory(prefix="hm-nemo-") as tmp:
            no_trace_ids = self._run_variant(
                tmp,
                trace_payload=lambda req, payload: {
                    "completion_token_ids": [11, 12, 13],
                    "prompt_tokens_consumed": len(req.prompt_token_ids),
                },
            )
            self.assertEqual(no_trace_ids["comparison"]["parity_verdict"], "incomplete")
            for item in ("trace_missing_prompt_token_ids", "raw_token_ids", "prompt_token_ids_unobserved"):
                self.assertIn(item, no_trace_ids["comparison"]["missing_evidence"])
            self.assertIn("raw_token_ids", no_trace_ids["comparison"]["missing_evidence"])
        with tempfile.TemporaryDirectory(prefix="hm-nemo-") as tmp:
            no_consumed = self._run_variant(
                tmp,
                trace_payload=lambda req, payload: {
                    "prompt_token_ids": list(req.prompt_token_ids),
                    "completion_token_ids": [11, 12, 13],
                },
            )
            self.assertEqual(no_consumed["comparison"]["parity_verdict"], "incomplete")
            for item in ("prompt_tokens_consumed_unreported", "input_truncated", "prompt_tokens_consumed_mismatch"):
                self.assertIn(item, no_consumed["comparison"]["missing_evidence"])

    def test_fake_transport_synthetic_study_is_host_fixture_not_run(self):
        gateway = FakeGateway()
        reference = {"binary": "llama.cpp", "revision": "rev-1", "flags": {"ctx": 4096}}
        runner = NemoChonkRunner(
            model_id="nemochonk",
            served_model="nemochonk",
            kv_pool_pages=4096,
            transport=gateway,
            reference=reference,
            reference_transport=lambda req: {
                "prompt_token_ids": list(req.prompt_token_ids),
                "prompt_tokens_consumed": len(req.prompt_token_ids),
                "completion_token_ids": [11, 12, 13],
                "finish_reason": "stop",
                "text": "answer",
            },
            trace_provider=lambda req, payload: {
                "source": "halomesh_trace_sink",
                "prompt_token_ids": list(req.prompt_token_ids),
                "prompt_tokens_consumed": len(req.prompt_token_ids),
                "completion_token_ids": [11, 12, 13],
            },
            matched_summary_sha256="f" * 64,
            fresh_launch_receipt_ref=lambda req: f"launch:{req.run_id}",
            restoration_receipt_ref=lambda req: f"restoration:{req.run_id}",
            receipt_ref=lambda req: f"receipt:{req.run_id}",
            reset_boundary_confirmed=True,
            reset_receipt_ref=lambda req: f"reset:{req.run_id}",
            observed_env_provider=_observed_env,
            observed_controls_provider=_observed_controls,
            invocation="fake dev transport",
        )
        config = harness.StudyConfig(
            study_id="nemo-fixture",
            revision=harness.default_synthetic_revision(),
            target="nemochonk",
            workload_ids=("coding_merge_spans",),
            pair_count=5,
            warmup=False,
            resamples=20,
            synthetic=True,
        )
        with tempfile.TemporaryDirectory(prefix="hm-nemo-") as tmp:
            outdir = Path(tmp) / "study"
            summary = harness.run_study(config, runner, outdir=outdir)
            self.assertEqual(summary["record_count"], 5)
            self.assertEqual(summary["dimensions"]["parity"]["status"], "not_run")
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["host_fixture"], 5)
            self.assertEqual(summary["dimensions"]["parity"]["counts"]["greedy_exact_match"], 0)
            for name in ("ttft", "decode", "cold_prefill"):
                self.assertEqual(summary["dimensions"][name]["status"], "missing")
            record = read_json(sorted((outdir / "records").glob("*.json"))[0])
            schema.validate_record(record)
            self.assertEqual(record["record_type"], "host_fixture")
            self.assertEqual(record["comparison"]["parity_verdict"], "not_run")
            self.assertIsNone(record["comparison"]["greedy_exact_match"])
            self.assertTrue(record["extras"]["fixture_model"])
            self.assertIs(record["extras"]["reached_runtime_branches"], False)
            self.assertIs(record["extras"]["timing_measured"], False)
            self.assertTrue(record["extras"]["fixture_synthetic_equality"])
            self.assertEqual(record["extras"]["fixture_synthetic_comparison"]["parity_verdict"], "established")
            self.assertIsNone(record["controls"]["revision"]["runtime_git_tree_id"])
            self.assertIsNone(record["controls"]["revision"]["runtime_tree_sha256"])


if __name__ == "__main__":
    unittest.main()
