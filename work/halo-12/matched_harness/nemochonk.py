"""NemoChonk gateway adapter for divergence-record/1 rev 03:57Z (PKT-03).

The gateway is OpenAI-compatible (HALOMESH_BIND, /health, /ready, /v1/models,
/v1/chat/completions) and exposes decoded text only. Raw token IDs are taken
only from an explicit trace-sink / private-completion-receipt provider or
explicit token-ID fields in a private response; visible text is never used to
infer token IDs. No per-step routing, state-hash, logits or draft/verify
counters exist in this revision, so steps_instrumented is always false and
steps is always null. Credentials are never recorded or logged.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

from . import schema
from .runner import STOP_REASON_MAP, SideResult, sanitize_error_text, utc_now

NEMOCHONK_TARGET_REVISION = schema.NEMOCHONK_TARGET_REVISION
NEMOCHONK_FROZEN_COMMIT = "e64d0dc8651635faa1e55995a77edb251b7a90f6"
NEMOCHONK_FROZEN_TREE = "d94b2b5e8e5281e2508cb50e8e93b9a46016db15"
NEMOCHONK_WORKTREE_MANIFEST_SHA256 = "1e34cde9591ebcf6a162caa769ac25812d854252bd745292b1e9628a0aa8e233"
NEMOCHONK_SPLIT_MANIFEST_SHA256 = "3fe89e5f76e59c6092dfdc9e7a89197b26db0cc6826ebc51244c12bf53365a02"
NEMOCHONK_SPLIT_DIGESTS = (
    "0b0c483a0afcb286713e8c46cc2a080dca29a22e1bda2b37b7b731ea73cfc479",
    "bd52bde17d3184dc9941c4648c12d3e5b2b3abb6d3657414554b31f4324aa6ad",
    "51874cb453f30a19f67cbd6676d5dd4d8aef8dab5d27b47bf1bf098dbde07337",
    "72fd67b4ed0183a4243776024d8e04892580181cb56795eb955e7bcacbba730d",
    "c23da3ac1082d06c5b038c823b6b67e55f27e63ae1fff66b994e56efe27500cb",
    "f20ea9ee6567f46f6c25cddee082b9972560d9740a64f9837fe3a7c6c63beb02",
)
NEMOCHONK_RUNTIME_LIB_SHA256 = "b29eb1d04d38eb7d246ec741c907f68adc40eceb569bf516af72ec6f4fd53e6d"
NEMOCHONK_WORKER_SHA256 = "acfcbda2a491c449ba1dc514dd7c186bd1ea809546ac2711d51939d47710c8f3"
NEMOCHONK_GATEWAY_SHA256 = "3b433be7951e62419e1f2a2a98cb059c6f3fb5d6baced9fc9897e456b239dc0d"
NEMOCHONK_DEFAULT_BIND = "127.0.0.1:8080"
NEMOCHONK_DEFAULT_MODEL_ID = "halomesh-model"
NEMOCHONK_NO_INSTRUMENTATION_MISSING = (
    "step_logs",
    "routing_fingerprint",
    "state_hash",
    "logits",
    "draft_source",
)


def build_nemochonk_identity(served_model: str, kv_pool_pages: int, *, tokenizer_hash_blake3: str | None = None) -> dict:
    """Build the standardized PKT-03 identity; never guesses runtime values."""
    if not isinstance(served_model, str) or not served_model:
        raise ValueError("served_model required")
    if type(kv_pool_pages) is not int or kv_pool_pages < 0:
        raise ValueError("actual kv_pool_pages is required and must be a non-negative integer")
    identity = {
        "target_revision": NEMOCHONK_TARGET_REVISION,
        "served_model": served_model,
        "frozen_commit": NEMOCHONK_FROZEN_COMMIT,
        "frozen_tree": NEMOCHONK_FROZEN_TREE,
        "worktree_manifest_sha256": NEMOCHONK_WORKTREE_MANIFEST_SHA256,
        "split_manifest_sha256": NEMOCHONK_SPLIT_MANIFEST_SHA256,
        "split_digests": list(NEMOCHONK_SPLIT_DIGESTS),
        "runtime_lib_sha256": NEMOCHONK_RUNTIME_LIB_SHA256,
        "worker_sha256": NEMOCHONK_WORKER_SHA256,
        "gateway_sha256": NEMOCHONK_GATEWAY_SHA256,
        "architecture": "nemochonk",
        "max_context_tokens": 1048576,
        "kv_pool_pages": kv_pool_pages,
        "text_mode": True,
        "drafting": "off",
        "drafter_bytes": 0,
        "spec_enabled": False,
        "vision_enabled": False,
        "prefix_cache": "disabled",
        "output_head": "gguf_output.weight",
    }
    if tokenizer_hash_blake3 is not None:
        if not isinstance(tokenizer_hash_blake3, str) or not schema._HEX64.fullmatch(tokenizer_hash_blake3):
            raise ValueError("tokenizer_hash_blake3 must be a 64-hex BLAKE3 digest when provided")
        identity["tokenizer_hash_blake3"] = tokenizer_hash_blake3
    return identity


def _normalize_base_url(value: str) -> str:
    base = value.strip().rstrip("/")
    if not base.startswith("http://") and not base.startswith("https://"):
        base = "http://" + base
    return base


def _urllib_transport(base_url: str, api_key: str | None, timeout_s: float):
    def transport(method: str, path: str, payload: dict | None, headers: dict | None = None):
        url = base_url + path
        body = None
        request_headers = {"Accept": "application/json"}
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=True).encode("utf-8")
            request_headers["Content-Type"] = "application/json"
        if api_key:
            request_headers["Authorization"] = "Bearer " + api_key
        if isinstance(headers, dict):
            for key, value in headers.items():
                if str(key).lower() == "authorization":
                    continue
                request_headers[str(key)] = str(value)
        request = urllib.request.Request(url, data=body, headers=request_headers, method=method)
        try:
            with urllib.request.urlopen(request, timeout=timeout_s) as response:
                raw = response.read()
                status = getattr(response, "status", 200)
        except urllib.error.HTTPError as exc:
            raw = exc.read() if hasattr(exc, "read") else b""
            status = exc.code
        except (urllib.error.URLError, TimeoutError, OSError):
            return 0, {"error": "transport_error"}
        try:
            parsed = json.loads(raw.decode("utf-8")) if raw else {}
        except (ValueError, UnicodeDecodeError):
            parsed = {"error": "invalid_json"}
        return int(status), parsed if isinstance(parsed, dict) else {"error": "invalid_body"}

    return transport


def _drafting_off_violations(selectors: dict) -> list[str]:
    violations = []
    if not isinstance(selectors, dict):
        return ["selectors_missing"]
    if selectors.get("drafting") != "off":
        violations.append("drafting_not_off")
    if selectors.get("spec_enabled") not in (False, "false", "0", 0):
        violations.append("spec_enabled_not_false")
    if selectors.get("vision_enabled") not in (False, "false", "0", 0):
        violations.append("vision_enabled_not_false")
    if selectors.get("prefix_cache") != "disabled":
        violations.append("prefix_cache_not_disabled")
    if selectors.get("output_head") != "gguf_output.weight":
        violations.append("output_head_not_gguf")
    return violations


class NemoChonkRunner:
    """Adapter that drives one NemoChonk gateway (drafting off) per request.

    `transport(method, path, payload, headers) -> (status, dict)` may be
    injected for dev tests. `trace_provider(request, response) -> dict | None`
    must return explicit raw IDs captured by HALOMESH_TRACE_SINK_URL or the
    private-completion-receipt mechanism; when absent, raw IDs stay null.
    """

    def __init__(
        self,
        *,
        base_url: str | None = None,
        model_id: str | None = None,
        api_key: str | None = None,
        identity: dict | None = None,
        served_model: str | None = None,
        kv_pool_pages: int | None = None,
        tokenizer_hash_blake3: str | None = None,
        reference: dict | None = None,
        reference_transport=None,
        transport=None,
        trace_provider=None,
        matched_summary_sha256: str | None = None,
        fresh_launch_receipt_ref: str | None = None,
        restoration_receipt_ref: str | None = None,
        receipt_ref: str | None = None,
        invocation: str | None = None,
        reset_boundary_confirmed: bool = False,
        reset_receipt_ref: str | None = None,
        observed_env_provider=None,
        observed_controls_provider=None,
        timeout_s: float = 30.0,
    ):
        self.base_url = _normalize_base_url(base_url or os.environ.get("HALOMESH_BIND") or NEMOCHONK_DEFAULT_BIND)
        self.model_id = model_id or os.environ.get("HALOMESH_MODEL_ID") or NEMOCHONK_DEFAULT_MODEL_ID
        self._api_key = api_key if api_key is not None else os.environ.get("HALOMESH_API_KEY")
        self.timeout_s = float(timeout_s)
        self._transport = transport or _urllib_transport(self.base_url, self._api_key, self.timeout_s)
        self._trace_provider = trace_provider
        self.reference = dict(reference) if isinstance(reference, dict) else None
        self._reference_transport = reference_transport
        self.matched_summary_sha256 = matched_summary_sha256
        self.fresh_launch_receipt_ref = fresh_launch_receipt_ref
        self.restoration_receipt_ref = restoration_receipt_ref
        self.receipt_ref = receipt_ref
        self.invocation = invocation
        self.reset_boundary_confirmed = bool(reset_boundary_confirmed)
        self.reset_receipt_ref = reset_receipt_ref
        self.observed_env_provider = observed_env_provider
        self.observed_controls_provider = observed_controls_provider
        if identity is None:
            if kv_pool_pages is None:
                raise ValueError("kv_pool_pages actual value is required to build NemoChonk identity; never guess")
            identity = build_nemochonk_identity(
                served_model or self.model_id,
                kv_pool_pages,
                tokenizer_hash_blake3=tokenizer_hash_blake3,
            )
        if not isinstance(identity, dict):
            raise ValueError("identity must be an object")
        if identity.get("served_model") != self.model_id:
            raise ValueError("identity.served_model must equal the served model id")
        self._identity = dict(identity)

    @property
    def identity(self) -> dict:
        return dict(self._identity)

    def _auth_headers(self) -> dict | None:
        if self._api_key:
            return {"Authorization": "Bearer " + self._api_key}
        return None

    @staticmethod
    def _resolve_ref(value, request):
        if callable(value):
            try:
                resolved = value(request)
            except Exception:
                return None
            return resolved if isinstance(resolved, str) else None
        if isinstance(value, dict):
            resolved = value.get(request.run_id)
            return resolved if isinstance(resolved, str) else None
        return value if isinstance(value, str) else None

    @staticmethod
    def _resolve_observation(value, request):
        if callable(value):
            try:
                resolved = value(request)
            except Exception:
                return None
            return dict(resolved) if isinstance(resolved, dict) else None
        if isinstance(value, dict):
            if request.run_id in value and isinstance(value[request.run_id], dict):
                return dict(value[request.run_id])
            return dict(value)
        return None

    @staticmethod
    def _extract_observed(payload):
        observed_env = None
        observed_controls = None
        if isinstance(payload, dict):
            if isinstance(payload.get("observed_env"), dict):
                observed_env = dict(payload["observed_env"])
            if isinstance(payload.get("observed_controls"), dict):
                observed_controls = dict(payload["observed_controls"])
            observed = payload.get("observed")
            if isinstance(observed, dict):
                if observed_env is None and isinstance(observed.get("env"), dict):
                    observed_env = dict(observed["env"])
                if observed_env is None and isinstance(observed.get("observed_env"), dict):
                    observed_env = dict(observed["observed_env"])
                if observed_controls is None and isinstance(observed.get("controls"), dict):
                    observed_controls = dict(observed["controls"])
                if observed_controls is None and isinstance(observed.get("observed_controls"), dict):
                    observed_controls = dict(observed["observed_controls"])
        return {"observed_env": observed_env, "observed_controls": observed_controls}

    def _observed_for_request(self, request, gateway_observed=None):
        observed_env = self._resolve_observation(self.observed_env_provider, request)
        observed_controls = self._resolve_observation(self.observed_controls_provider, request)
        if isinstance(gateway_observed, dict):
            if observed_env is None and isinstance(gateway_observed.get("observed_env"), dict):
                observed_env = dict(gateway_observed["observed_env"])
            if observed_controls is None and isinstance(gateway_observed.get("observed_controls"), dict):
                observed_controls = dict(gateway_observed["observed_controls"])
        if observed_env is None and isinstance(observed_controls, dict) and isinstance(observed_controls.get("env"), dict):
            observed_env = dict(observed_controls["env"])
        return observed_env, observed_controls

    def _reset_confirmed(self, request) -> bool:
        fresh = self._resolve_ref(self.fresh_launch_receipt_ref, request)
        reset_ref = self._resolve_ref(self.reset_receipt_ref, request)
        return bool(
            self.reset_boundary_confirmed
            and schema._recorded_ref(fresh)
            and schema._recorded_ref(reset_ref)
        )

    def _reset_protocol(self, request) -> dict:
        scope = request.scope_key or "unrecorded:nemochonk-scope"
        if self._reset_confirmed(request):
            return {"suffix_store": "cleared", "template_history": "reset", "scope_key": scope}
        return {"suffix_store": "not_reset", "template_history": "not_reset", "scope_key": scope}

    def _reset_missing(self, request) -> list[str]:
        if self._reset_confirmed(request):
            return []
        missing = ["reset_protocol_unconfirmed"]
        if not schema._recorded_ref(self._resolve_ref(self.reset_receipt_ref, request)):
            missing.append("reset_receipt_unrecorded")
        return missing

    def _receipt_missing(self, request) -> list[str]:
        missing = []
        if not schema._recorded_ref(self._resolve_ref(self.fresh_launch_receipt_ref, request)):
            missing.append("fresh_launch_receipt_unrecorded")
        if not schema._recorded_ref(self._resolve_ref(self.restoration_receipt_ref, request)):
            missing.append("restoration_receipt_unrecorded")
        if not schema._recorded_ref(self._resolve_ref(self.receipt_ref, request)):
            missing.append("controller_receipt_unrecorded")
        return missing

    def _failed_reset_protocol(self, request) -> dict:
        return {
            "suffix_store": "not_reset",
            "template_history": "not_reset",
            "scope_key": request.scope_key or "unrecorded:nemochonk-scope",
        }

    def _controller_evidence(self, request, *, observed_env=None, observed_controls=None) -> dict:
        fresh = self._resolve_ref(self.fresh_launch_receipt_ref, request)
        restoration = self._resolve_ref(self.restoration_receipt_ref, request)
        receipt = self._resolve_ref(self.receipt_ref, request)
        reset_ref = self._resolve_ref(self.reset_receipt_ref, request)
        evidence = {
            "controller": "nemochonk-gateway-adapter",
            "invocation": self.invocation or "nemochonk gateway chat-completions drafting-off adapter",
            "receipt_reference": receipt or f"unrecorded:nemochonk-request:{request.run_id}",
            "fresh_launch": bool(schema._recorded_ref(fresh)),
            "fresh_launch_receipt_reference": fresh or "unrecorded:nemochonk-fresh-launch",
            "restoration_receipt_reference": restoration or "unrecorded:nemochonk-restoration",
            "observed_env": dict(observed_env) if isinstance(observed_env, dict) else None,
            "observed_controls": dict(observed_controls) if isinstance(observed_controls, dict) else None,
        }
        if self._reset_confirmed(request):
            evidence["reset_receipt_reference"] = reset_ref
        if self.matched_summary_sha256 is not None:
            evidence["matched_summary_sha256"] = self.matched_summary_sha256
        return evidence

    def _failed(
        self,
        request,
        *,
        missing,
        error,
        started,
        text="",
        stop_reason="error",
        tokens=None,
        raw_retained=False,
        instrumentation=None,
        observed_env=None,
        observed_controls=None,
    ):
        missing_all = list(
            dict.fromkeys(
                list(missing)
                + list(NEMOCHONK_NO_INSTRUMENTATION_MISSING)
                + ["reset_protocol_unconfirmed"]
                + self._reset_missing(request)
                + self._receipt_missing(request)
            )
        )
        return SideResult(
            run_id=request.run_id,
            status="failed",
            tokens=tokens,
            raw_token_ids_retained=raw_retained,
            text=text,
            stop_reason=stop_reason,
            tokens_committed=len(tokens) if raw_retained and isinstance(tokens, list) else 0,
            prompt_tokens_consumed=None,
            truncated_input=False,
            answer_key_match=None,
            truncated=False,
            reasoning_only=False,
            first_visible_ms=None,
            steps_instrumented=False,
            steps=None,
            performance={},
            instrumentation=dict(instrumentation or {}),
            reset_protocol=self._failed_reset_protocol(request),
            controller_evidence=self._controller_evidence(
                request, observed_env=observed_env, observed_controls=observed_controls
            ),
            missing_evidence=missing_all,
            identity=self.identity,
            started_at=started,
            ended_at=utc_now(),
            error=sanitize_error_text(error, secrets=(self._api_key,)) if isinstance(error, str) else None,
            raw_finish=None,
            attempts=[],
            reference=self.reference if request.arm == "reference_runtime" else None,
            observed_env=dict(observed_env) if isinstance(observed_env, dict) else None,
        ).normalize()

    def _check_gateway(self):
        def call(method, path):
            try:
                return self._transport(method, path, None, self._auth_headers())
            except Exception as exc:
                return None, {"error": sanitize_error_text(exc, secrets=(self._api_key,))}

        status, health = call("GET", "/health")
        if status is None:
            return {
                "ok": False,
                "missing": ["gateway_transport_error"],
                "gateway": {},
                "error": health.get("error") if isinstance(health, dict) else None,
            }
        if not isinstance(health, dict):
            health = {}
        if status != 200 or health.get("status") != "ok":
            return {"ok": False, "missing": ["gateway_health_failed"], "gateway": {"health_status": status}}
        status, ready = call("GET", "/ready")
        if status is None:
            return {
                "ok": False,
                "missing": ["gateway_transport_error"],
                "gateway": {"health_status": 200},
                "error": ready.get("error") if isinstance(ready, dict) else None,
            }
        if not isinstance(ready, dict):
            ready = {}
        observed = self._extract_observed(ready)
        if status != 200 or ready.get("backend") is not True:
            return {
                "ok": False,
                "missing": ["gateway_not_ready"],
                "gateway": {"health_status": 200, "ready_status": status, "backend": ready.get("backend")},
                "observed": observed,
            }
        gateway = {
            "health_status": 200,
            "ready_status": status,
            "backend": ready.get("backend"),
            "armor": ready.get("armor"),
            "audio": ready.get("audio"),
        }
        status, models = call("GET", "/v1/models")
        if status is None:
            return {
                "ok": False,
                "missing": ["gateway_transport_error"],
                "gateway": gateway,
                "observed": observed,
                "error": models.get("error") if isinstance(models, dict) else None,
            }
        data = models.get("data") if isinstance(models, dict) else None
        listed = [item.get("id") for item in data if isinstance(item, dict)] if isinstance(data, list) else []
        if status != 200 or self.model_id not in listed:
            return {"ok": False, "missing": ["served_model_mismatch"], "gateway": gateway, "observed": observed}
        if ready.get("armor") is not True:
            return {"ok": False, "missing": ["armor_disabled"], "gateway": gateway, "observed": observed}
        return {"ok": True, "missing": [], "gateway": gateway, "observed": observed}

    def _chat_payload(self, request) -> dict:
        if not isinstance(request.prompt_text, str) or not request.prompt_text:
            raise ValueError("prompt_text required for the NemoChonk chat-completions adapter")
        payload = {
            "model": self.model_id,
            "messages": [{"role": "user", "content": request.prompt_text}],
            "max_tokens": int(request.max_new_tokens),
            "temperature": float(request.sampling.temperature),
            "top_p": float(request.sampling.top_p),
            "seed": int(request.sampling.seed),
            "stream": False,
        }
        return payload

    def _extract_raw_ids(self, request, response_payload: dict):
        trace = None
        source = None
        if callable(self._trace_provider):
            try:
                trace = self._trace_provider(request, response_payload)
            except Exception:
                return {"error": "trace_provider_error"}
            if isinstance(trace, dict):
                source = str(trace.get("source") or "trace_sink_or_private_receipt")
        if trace is None and isinstance(response_payload, dict) and (
            "completion_token_ids" in response_payload or "prompt_token_ids" in response_payload
        ):
            trace = response_payload
            source = str(response_payload.get("token_ids_source") or "explicit_response_token_fields")
        if not isinstance(trace, dict):
            return {"present": False}
        prompt_ids = trace.get("prompt_token_ids")
        completion_ids = trace.get("completion_token_ids")
        try:
            if prompt_ids is not None:
                schema.validate_token_ids(prompt_ids, "trace.prompt_token_ids")
            if completion_ids is not None:
                schema.validate_token_ids(completion_ids, "trace.completion_token_ids")
        except schema.RecordError:
            return {"error": "invalid_trace_token_ids"}
        if not isinstance(prompt_ids, list):
            return {"error": "trace_missing_prompt_token_ids"}
        if list(prompt_ids) != list(request.prompt_token_ids):
            return {"error": "prompt_token_mismatch"}
        if not isinstance(completion_ids, list):
            return {"present": False, "prompt_ids": list(prompt_ids)}
        prompt_tokens_consumed = trace.get("prompt_tokens_consumed")
        if prompt_tokens_consumed is None:
            return {
                "present": True,
                "tokens": list(completion_ids),
                "prompt_token_ids": list(prompt_ids),
                "prompt_tokens_consumed": None,
                "prompt_tokens_consumed_unreported": True,
                "source": source,
                "receipt_ref": trace.get("receipt_ref") if isinstance(trace.get("receipt_ref"), str) else None,
            }
        if type(prompt_tokens_consumed) is not int or prompt_tokens_consumed != len(prompt_ids):
            return {"error": "prompt_tokens_consumed_mismatch", "prompt_ids": list(prompt_ids)}
        return {
            "present": True,
            "tokens": list(completion_ids),
            "prompt_token_ids": list(prompt_ids),
            "prompt_tokens_consumed": prompt_tokens_consumed,
            "source": source,
            "receipt_ref": trace.get("receipt_ref") if isinstance(trace.get("receipt_ref"), str) else None,
        }

    def _reference_side(self, request, started):
        if not isinstance(self.reference, dict) or not all(key in self.reference for key in ("binary", "revision", "flags")):
            return self._failed(
                request,
                missing=["reference_identity_missing"],
                error="reference runtime comparison requires extras.reference binary/revision/flags",
                started=started,
            )
        if not callable(self._reference_transport):
            return self._failed(
                request,
                missing=["reference_runtime_unconfigured"],
                error="reference runtime transport is not configured; refusing to pretend the gateway is the reference runtime",
                started=started,
            )
        try:
            raw = self._reference_transport(request)
        except Exception as exc:
            return self._failed(
                request,
                missing=["reference_runtime_error"],
                error=f"reference runtime error: {type(exc).__name__}",
                started=started,
            )
        if not isinstance(raw, dict):
            return self._failed(request, missing=["reference_runtime_error"], error="reference runtime returned invalid payload", started=started)
        tokens = raw.get("completion_token_ids", raw.get("tokens"))
        raw_retained = isinstance(tokens, list) and all(
            type(token) is int and 0 <= token <= schema._MAX_TOKEN_ID for token in tokens
        )
        invalid_token_ids = tokens is not None and not raw_retained
        if not raw_retained:
            tokens = None
        missing = list(NEMOCHONK_NO_INSTRUMENTATION_MISSING)
        if invalid_token_ids:
            missing.append("invalid_raw_token_ids")
        raw_observed = self._extract_observed(raw)
        observed_env, observed_controls = self._observed_for_request(request, raw_observed)
        prompt_ids = raw.get("prompt_token_ids")
        observed_prompt_ids = None
        prompt_consumed = None
        truncated_input = False
        if prompt_ids is not None:
            try:
                schema.validate_token_ids(prompt_ids, "reference.prompt_token_ids")
            except schema.RecordError:
                missing.append("prompt_token_ids_invalid")
                truncated_input = True
            else:
                if list(prompt_ids) != list(request.prompt_token_ids):
                    return self._failed(request, missing=["prompt_token_mismatch"], error="reference prompt token IDs differ from pinned prompt", started=started)
                observed_prompt_ids = list(prompt_ids)
                consumed_raw = raw.get("prompt_tokens_consumed")
                if type(consumed_raw) is int and consumed_raw == len(prompt_ids):
                    prompt_consumed = consumed_raw
                elif consumed_raw is None:
                    missing.append("prompt_tokens_consumed_unreported")
                    truncated_input = True
                else:
                    missing.append("prompt_tokens_consumed_mismatch")
                    truncated_input = True
        else:
            missing.extend(["prompt_token_ids", "prompt_tokens_consumed_unreported"])
            truncated_input = True
        if truncated_input:
            missing.append("input_truncated")
        if not raw_retained:
            missing.append("raw_token_ids")
        finish_raw = raw.get("finish_reason", raw.get("stop_reason"))
        if not isinstance(finish_raw, str) or finish_raw not in STOP_REASON_MAP:
            missing.append("finish_reason_unmapped")
        stop_reason = STOP_REASON_MAP.get(finish_raw, "error") if isinstance(finish_raw, str) else "error"
        text = raw.get("text") if isinstance(raw.get("text"), str) else ""
        missing.extend(self._reset_missing(request))
        missing.extend(self._receipt_missing(request))
        return SideResult(
            run_id=request.run_id,
            status="completed",
            tokens=tokens,
            raw_token_ids_retained=raw_retained,
            text=text,
            stop_reason=stop_reason,
            tokens_committed=len(tokens) if raw_retained else int(raw.get("tokens_committed", 0) or 0),
            prompt_tokens_consumed=prompt_consumed,
            truncated_input=truncated_input,
            answer_key_match=None,
            truncated=stop_reason == "max_tokens",
            reasoning_only=False,
            first_visible_ms=None,
            steps_instrumented=False,
            steps=None,
            performance={},
            instrumentation={"reference_runtime": True},
            reset_protocol=self._reset_protocol(request),
            controller_evidence=self._controller_evidence(
                request, observed_env=observed_env, observed_controls=observed_controls
            ),
            missing_evidence=missing,
            identity=self.identity,
            started_at=started,
            ended_at=utc_now(),
            reference=dict(self.reference),
            observed_prompt_token_ids=observed_prompt_ids,
            observed_env=dict(observed_env) if isinstance(observed_env, dict) else None,
        ).normalize()

    def generate(self, request) -> SideResult:
        if request.target != "nemochonk":
            raise ValueError("NemoChonkRunner requires request.target == 'nemochonk'")
        started = utc_now()
        if request.arm == "reference_runtime" or request.selectors.get("runtime") == "reference-runtime":
            return self._reference_side(request, started)
        violations = _drafting_off_violations(request.selectors)
        if violations:
            return self._failed(
                request,
                missing=["nemochonk_drafting_off_violation"] + violations,
                error="NemoChonk baseline requires drafting off; selectors violate contract",
                started=started,
            )
        try:
            payload = self._chat_payload(request)
        except ValueError as exc:
            return self._failed(request, missing=["prompt_text_missing"], error=str(exc), started=started)
        gateway_check = self._check_gateway()
        gateway_observed = gateway_check.get("observed") if isinstance(gateway_check, dict) else None
        observed_env, observed_controls = self._observed_for_request(request, gateway_observed)
        if not gateway_check["ok"]:
            return self._failed(
                request,
                missing=list(gateway_check["missing"]),
                error=gateway_check.get("error") or "gateway readiness/identity check failed",
                started=started,
                instrumentation={"gateway": dict(gateway_check.get("gateway") or {})},
                observed_env=observed_env,
                observed_controls=observed_controls,
            )
        started_monotonic = time.monotonic()
        try:
            status, body = self._transport("POST", "/v1/chat/completions", payload, self._auth_headers())
        except Exception as exc:
            elapsed_ms = (time.monotonic() - started_monotonic) * 1000.0
            return self._failed(
                request,
                missing=["transport_error"],
                error=sanitize_error_text(f"{type(exc).__name__}: {exc}", secrets=(self._api_key,)),
                started=started,
                instrumentation={"gateway": dict(gateway_check["gateway"]), "raw_token_ids_source": None},
                observed_env=observed_env,
                observed_controls=observed_controls,
            )
        elapsed_ms = (time.monotonic() - started_monotonic) * 1000.0
        instrumentation = {
            "gateway": dict(gateway_check["gateway"]),
            "raw_token_ids_source": None,
        }
        if status != 200:
            return self._failed(
                request,
                missing=[f"http_status_{status}" if status else "transport_error"],
                error=f"gateway returned HTTP {status}" if status else "gateway transport error",
                started=started,
                instrumentation=instrumentation,
                observed_env=observed_env,
                observed_controls=observed_controls,
            )
        if not isinstance(body, dict) or not isinstance(body.get("choices"), list) or not body["choices"]:
            return self._failed(request, missing=["invalid_response"], error="gateway response missing choices", started=started, instrumentation=instrumentation, observed_env=observed_env, observed_controls=observed_controls)
        body_observed = self._extract_observed(body)
        merged_observed = {
            "observed_env": body_observed.get("observed_env") or (gateway_observed or {}).get("observed_env"),
            "observed_controls": body_observed.get("observed_controls") or (gateway_observed or {}).get("observed_controls"),
        }
        observed_env, observed_controls = self._observed_for_request(request, merged_observed)
        choice = body["choices"][0] if isinstance(body["choices"][0], dict) else {}
        message = choice.get("message") if isinstance(choice.get("message"), dict) else {}
        content = message.get("content") if isinstance(message.get("content"), str) else ""
        reasoning = message.get("reasoning_content") if isinstance(message.get("reasoning_content"), str) else ""
        finish_raw = choice.get("finish_reason")
        missing = list(NEMOCHONK_NO_INSTRUMENTATION_MISSING)
        stop_reason = STOP_REASON_MAP.get(finish_raw, "error") if isinstance(finish_raw, str) else "error"
        if not isinstance(finish_raw, str) or finish_raw not in STOP_REASON_MAP:
            missing.append("finish_reason_unmapped")
        trace_info = self._extract_raw_ids(request, body)
        observed_prompt_ids = None
        truncated_input = False
        if trace_info.get("error"):
            missing.append(trace_info["error"])
            tokens = None
            raw_retained = False
            prompt_consumed = None
        elif trace_info.get("present"):
            tokens = trace_info["tokens"]
            raw_retained = True
            prompt_consumed = trace_info.get("prompt_tokens_consumed")
            observed_prompt_ids = list(trace_info.get("prompt_token_ids") or [])
            instrumentation["raw_token_ids_source"] = trace_info.get("source")
            if trace_info.get("receipt_ref"):
                instrumentation["raw_token_ids_receipt_ref"] = trace_info["receipt_ref"]
            if trace_info.get("prompt_tokens_consumed_unreported"):
                missing.append("prompt_tokens_consumed_unreported")
                missing.append("input_truncated")
                truncated_input = True
        else:
            tokens = None
            raw_retained = False
            prompt_consumed = None
            if trace_info.get("prompt_ids") is not None:
                observed_prompt_ids = list(trace_info["prompt_ids"])
                truncated_input = True
                missing.extend(["prompt_tokens_consumed_unreported", "input_truncated"])
        if not raw_retained:
            missing.append("raw_token_ids")
        missing.extend(self._reset_missing(request))
        missing.extend(self._receipt_missing(request))
        reasoning_only = bool(not content and reasoning)
        result = SideResult(
            run_id=request.run_id,
            status="completed",
            tokens=tokens,
            raw_token_ids_retained=raw_retained,
            text=content,
            stop_reason=stop_reason,
            tokens_committed=len(tokens) if raw_retained else 0,
            prompt_tokens_consumed=prompt_consumed,
            truncated_input=truncated_input,
            answer_key_match=None,
            truncated=stop_reason == "max_tokens",
            reasoning_only=reasoning_only,
            first_visible_ms=None,
            steps_instrumented=False,
            steps=None,
            performance={"request_elapsed_ms": elapsed_ms, "non_streaming": True},
            instrumentation=instrumentation,
            reset_protocol=self._reset_protocol(request),
            controller_evidence=self._controller_evidence(
                request, observed_env=observed_env, observed_controls=observed_controls
            ),
            missing_evidence=missing,
            identity=self.identity,
            started_at=started,
            ended_at=utc_now(),
            raw_finish=finish_raw if isinstance(finish_raw, str) else None,
            observed_prompt_token_ids=observed_prompt_ids,
            observed_env=dict(observed_env) if isinstance(observed_env, dict) else None,
        )
        return result.normalize()

    def run_smoke(self, request) -> dict:
        """Single native drafting-off greedy smoke request: identity + completion only, never parity."""
        result = self.generate(request)
        errors = []
        if request.target != "nemochonk":
            errors.append("smoke_target_not_nemochonk")
        if request.arm != "native_drafting_off" or request.selectors.get("runtime") != "halomesh-native":
            errors.append("smoke_requires_native_drafting_off")
        if _drafting_off_violations(request.selectors):
            errors.append("smoke_drafting_off_violation")
        if request.sampling.mode != "greedy" or request.sampling.temperature != 0:
            errors.append("smoke_requires_greedy")
        if request.selectors.get("sampling") not in (None, "greedy"):
            errors.append("smoke_requires_greedy")
        if result.status != "completed":
            errors.append("smoke_not_completed")
        if result.stop_reason not in schema.CLEAN_STOP_REASONS:
            errors.append("smoke_unclean_stop")
        if result.raw_token_ids_retained is not True or not isinstance(result.tokens, list) or not result.tokens:
            errors.append("smoke_raw_token_ids_missing")
        if not isinstance(result.text, str) or not result.text.strip():
            errors.append("smoke_text_missing")
        prompt_ids = list(request.prompt_token_ids)
        if result.prompt_tokens_consumed is None or result.prompt_tokens_consumed != len(prompt_ids):
            errors.append("smoke_prompt_consumption_unverified")
        if result.observed_prompt_token_ids is None or list(result.observed_prompt_token_ids) != prompt_ids:
            errors.append("smoke_prompt_token_ids_unobserved")
        instrumentation = result.instrumentation if isinstance(result.instrumentation, dict) else {}
        gateway = instrumentation.get("gateway") if isinstance(instrumentation.get("gateway"), dict) else {}
        if (
            gateway.get("health_status") != 200
            or gateway.get("ready_status") != 200
            or gateway.get("backend") is not True
            or gateway.get("armor") is not True
        ):
            errors.append("smoke_gateway_readiness_unrecorded")
        if not schema._recorded_ref(instrumentation.get("raw_token_ids_source")):
            errors.append("smoke_raw_token_ids_source_unrecorded")
        evidence = result.controller_evidence if isinstance(result.controller_evidence, dict) else {}
        for key in (
            "fresh_launch_receipt_reference",
            "restoration_receipt_reference",
            "receipt_reference",
            "reset_receipt_reference",
        ):
            if not schema._recorded_ref(evidence.get(key)):
                errors.append(f"smoke_{key}_unrecorded")
        protocol = result.reset_protocol if isinstance(result.reset_protocol, dict) else {}
        reset_ok = (
            protocol.get("suffix_store") in ("empty", "cleared", "reset", "reset_per_run", "isolated")
            and protocol.get("template_history") in ("reset", "pinned", "reset_per_run", "isolated")
            and protocol.get("scope_key") == request.scope_key
            and bool(request.scope_key)
        )
        if not reset_ok:
            errors.append("smoke_reset_protocol_unconfirmed")
        allowed_missing = set(NEMOCHONK_NO_INSTRUMENTATION_MISSING) | {"step_metadata"}
        blocking = [item for item in result.missing_evidence if item not in allowed_missing]
        if blocking:
            errors.append("smoke_missing_evidence")
        smoke_complete = not errors
        if smoke_complete:
            status = "completed"
        elif result.status == "held":
            status = "held"
        else:
            status = "incomplete"
        missing_evidence = list(dict.fromkeys(list(result.missing_evidence) + errors))
        return {
            "smoke_only": True,
            "smoke_complete": smoke_complete,
            "smoke_errors": list(dict.fromkeys(errors)),
            "parity_verdict": "not_run",
            "status": status,
            "raw_token_ids_retained": bool(result.raw_token_ids_retained),
            "tokens_committed": int(result.tokens_committed or 0),
            "stop_reason": result.stop_reason,
            "identity": self.identity,
            "missing_evidence": missing_evidence,
        }
