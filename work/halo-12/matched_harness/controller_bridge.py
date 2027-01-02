"""Compatibility bridge for archived matched20-dev controller summaries.

The archived matched20-dev controller is unfinished and its external
controller review/approval gate remains open; this bridge does not approve it
or rely on it as an approved controller. It only converts an archived
hm-matched-v2 summary (keyed hex-digest token chains, greedy-only sampling;
learned k8 arms change more than one selector) into divergence-record/1 in
degraded form: raw token IDs stay null, keyed divergence indices stay in
extras, lanes are grouped under one invocation, and every interface gap or
unknown control is recorded or raised explicitly. It never launches the
controller or touches a cluster.
"""

from __future__ import annotations

from . import parity, schema
from .runner import STOP_REASON_MAP, HARNESS_VERSION

MATCHED20_SCHEMA = "hm-matched-v2"
CONTROLLER_ARMS = ("ref", "max8", "nospec", "k2", "k4", "k6", "k8")
MATCHED_KINDS = ("code", "edit", "reason", "prose", "mix")
MATCHED_BUDGETS = (256, 512, 1024)
MATCHED_ARM_PAIRS = {
    1: ("ref", "nospec"),
    4: ("ref", "max8"),
    8: ("ref", "max8"),
}
ARM_TO_CONTROLLER = {
    "drafting_off": "nospec",
    "suffix_only": "ref",
    "learned_dspine2_b8": "k8",
}
CONTROLLER_TO_ARM = {value: key for key, value in ARM_TO_CONTROLLER.items()}
DEFAULT_MATCHED20_OPTIONS = {
    "SPEC_ENABLED": "1",
    "SPEC_MAX_ACTIVE": "3",
    "SPEC_MULTI_K": "4",
    "DSPINE2_MIN_CUM_PROB": "0.30",
    "HIP_GRAPHS": "0",
}


class ControllerInterfaceGap(RuntimeError):
    """Raised when the existing controller interface cannot express a contract."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def _static_arm_profile(arm: str, base: dict | None = None) -> dict:
    if arm not in CONTROLLER_ARMS:
        raise ControllerInterfaceGap("unknown_controller_arm", f"arm {arm!r} is not in {CONTROLLER_ARMS}")
    options = dict(DEFAULT_MATCHED20_OPTIONS)
    if isinstance(base, dict):
        options.update({str(key): str(value) for key, value in base.items()})
    spec_enabled = "0" if arm == "nospec" else options["SPEC_ENABLED"]
    spec_max_active = options["SPEC_MAX_ACTIVE"] if arm in ("ref", "nospec") else "8"
    spec_multi_k = arm[1:] if arm.startswith("k") else options["SPEC_MULTI_K"]
    dspine2_k = arm[1:] if arm.startswith("k") else None
    return {
        "spec_enabled": spec_enabled,
        "spec_max_active": spec_max_active,
        "spec_multi_k": spec_multi_k,
        "dspine2_k": dspine2_k,
    }


class Matched20Bridge:
    """Degraded adapter from hm-matched-v2 summaries to divergence-record/1."""

    def __init__(
        self,
        *,
        unit=None,
        revision: dict,
        target: str = "spellbreak",
        author_thread: str = "HALO-12",
        overlay: str | None = None,
        scope_key: str = "unrecorded:matched20-dev",
    ):
        if not isinstance(revision, dict):
            raise ValueError("revision must be an object")
        try:
            schema._validate_revision(revision, "matched_pair", {})
        except schema.RecordError as exc:
            raise ValueError(str(exc)) from exc
        if target not in schema.TARGETS:
            raise ValueError("target must be spellbreak or nemochonk")
        self.unit = unit
        self.revision = dict(revision)
        if overlay is not None:
            self.revision["overlay"] = overlay
        self.target = target
        self.author_thread = author_thread
        self.scope_key = scope_key

    def controller_arm(self, arm: str) -> str:
        if arm in ARM_TO_CONTROLLER:
            return ARM_TO_CONTROLLER[arm]
        if arm in CONTROLLER_ARMS:
            return arm
        raise ControllerInterfaceGap("unknown_arm", f"unknown arm {arm!r}")

    def controller_profile(self, arm: str) -> dict:
        controller_arm = self.controller_arm(arm)
        if self.unit is not None and hasattr(self.unit, "arm_profile"):
            try:
                profile = self.unit.arm_profile(controller_arm)
            except Exception as exc:
                raise ControllerInterfaceGap(
                    "arm_profile_failed", f"unit.arm_profile({controller_arm!r}) raised {type(exc).__name__}"
                ) from exc
            if not isinstance(profile, dict):
                raise ControllerInterfaceGap("arm_profile_failed", "unit.arm_profile did not return a dict")
            return dict(profile)
        return _static_arm_profile(controller_arm)

    def selectors_for_controller_arm(self, arm: str) -> dict:
        profile = self.controller_profile(arm)
        dspine2_k = profile.get("dspine2_k")
        return {
            "spec_enabled": str(profile.get("spec_enabled")),
            "spec_max_active": str(profile.get("spec_max_active")),
            "spec_multi_k": str(profile.get("spec_multi_k")),
            "dspine2_k": "unset" if dspine2_k is None else str(dspine2_k),
            "dspine2_min_cum_prob": DEFAULT_MATCHED20_OPTIONS["DSPINE2_MIN_CUM_PROB"],
            "suffix_fallback": "unrecorded",
            "suffix_store": "not_reset",
            "template_history": "not_reset",
            "hip_graphs": "0 (explicit options.json)",
            "cp_graph": "0 (default; omitted; ordinary-14.py:141)",
            "state_hash_algo": "unrecorded",
        }

    def single_toggle_analysis(self, arm_a: str, arm_b: str) -> dict:
        controller_a = self.controller_arm(arm_a)
        controller_b = self.controller_arm(arm_b)
        if controller_a == controller_b:
            raise ControllerInterfaceGap("same_controller_arm", "matched arms must differ")
        selectors_a = self.selectors_for_controller_arm(controller_a)
        selectors_b = self.selectors_for_controller_arm(controller_b)
        changed = sorted(key for key in selectors_a if selectors_a[key] != selectors_b.get(key))
        compliant = len(changed) == 1
        return {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "controller_arms": [controller_a, controller_b],
            "selectors": {"A": selectors_a, "B": selectors_b},
            "changed": changed,
            "toggled_setting": changed[0] if compliant else None,
            "compliant": compliant,
            "reason": "exactly one selector differs" if compliant else f"multiple selectors differ: {changed}",
        }

    def capabilities(self) -> dict:
        return {
            "controller": "matched20-dev",
            "summary_schema": MATCHED20_SCHEMA,
            "raw_token_ids": False,
            "prompt_token_ids_retained": False,
            "raw_text": False,
            "step_metadata": False,
            "draft_source_per_step": False,
            "verify_row_count_kernel_path": False,
            "draft_state_reset_recorded": False,
            "positive_temp": False,
            "timings": False,
            "answer_key_evaluation": False,
            "controller_review_status": "unfinished; external controller review gate open; not approved by PKT-02/PKT-08/PKT-17",
            "single_toggle": {
                "drafting_off_vs_suffix_only": self.single_toggle_analysis("drafting_off", "suffix_only")["compliant"],
                "suffix_only_vs_learned_dspine2_b8": self.single_toggle_analysis("suffix_only", "learned_dspine2_b8")["compliant"],
            },
            "gaps": self.interface_gaps(),
        }

    def interface_gaps(self) -> list[dict]:
        return [
            {
                "code": "raw_token_ids_unavailable",
                "detail": "hm-matched-v2 token_chains are keyed hex64 digests only; token IDs cannot be recovered and visible text is never used to infer them.",
            },
            {
                "code": "step_metadata_unavailable",
                "detail": "summary has no per-step draft/verify/rollback/graph/routing/state fields, verify_row_count, kernel_path, draft_source or suffix_store_hits.",
            },
            {
                "code": "positive_temp_unsupported",
                "detail": "matched20-dev drive.matched forces greedy temperature 0.0; there is no positive-temp sampling probe or pre-registration hook.",
            },
            {
                "code": "positive_temp_probe_diagnostic_only",
                "detail": "positive-temp probes are separate diagnostic records under rev 03:53Z; this controller cannot run them and they are never matched parity acceptance.",
            },
            {
                "code": "learned_arm_not_in_matched_contract",
                "detail": "the frozen matched contract accepts only width 1 {ref,nospec} and width 4/8 {ref,max8}; learned k-arms are not part of the matched pair contract.",
            },
            {
                "code": "draft_source_unavailable",
                "detail": "summary records no per-step draft_source or suffix_store_hits; draft history cannot be attributed to template, suffix store, native ngram or learned drafting.",
            },
            {
                "code": "single_toggle_violation_learned",
                "detail": "unit.arm_profile('k8') changes spec_max_active (3->8), spec_multi_k (4->8) and dspine2_k (unset->8) together; only nospec vs ref is a single-toggle pair.",
            },
            {
                "code": "draft_state_reset_unrecorded",
                "detail": "summary does not record suffix-store/template-history reset state or the scope key; 0 cached does not prove equal draft history.",
            },
            {
                "code": "timings_unavailable",
                "detail": "summary has no first_visible_ms, phase timings, memory, utilization or per-stream decode metrics.",
            },
            {
                "code": "heldout_workload_binding_unverified",
                "detail": "summary retains prompt_count and keyed prompt_digest only, not prompt token IDs or answer-key metadata; the bridge requires caller-attested workload prompt IDs with matching prompt_count and budget.",
            },
        ]

    def positive_temp_spec(self, *args, **kwargs):
        raise ControllerInterfaceGap(
            "positive_temp_unsupported",
            "matched20-dev cannot run positive-temperature probes; positive-temp parity must stay not_run/incomplete.",
        )

    def generate(self, request):
        raise ControllerInterfaceGap(
            "live_controller_not_available",
            "Matched20Bridge converts archived hm-matched-v2 summaries only; it does not launch hardware or cluster runs.",
        )

    def degrade_summary(
        self,
        summary: dict,
        *,
        workload,
        pair_id_prefix: str,
        pair_index: int,
        order: str = "AB",
        counterbalanced: bool = False,
        artifact_path: str | None = None,
        synthetic: bool = False,
    ) -> list[dict]:
        if not isinstance(summary, dict) or summary.get("schema") != MATCHED20_SCHEMA:
            raise ControllerInterfaceGap(
                "unsupported_summary_schema",
                f"expected schema {MATCHED20_SCHEMA!r}",
            )
        left = summary.get("left")
        right = summary.get("right")
        requests = summary.get("requests")
        if not isinstance(left, dict) or not isinstance(right, dict) or not isinstance(requests, list):
            raise ControllerInterfaceGap("malformed_summary", "summary must carry left, right and requests")
        if order not in schema.ORDERS:
            raise ValueError("order must be AB or BA")
        if type(pair_index) is not int or pair_index < 0:
            raise ValueError("pair_index must be a non-negative integer")
        if not isinstance(pair_id_prefix, str) or not schema._PAIR_ID.fullmatch(pair_id_prefix):
            raise ValueError("pair_id_prefix must be a valid pair_id")
        required_shape = ("arm", "kind", "width", "temperature", "budget")
        for side_name, side_obj in (("left", left), ("right", right)):
            for key in required_shape:
                if key not in side_obj or side_obj[key] is None:
                    raise ControllerInterfaceGap(
                        "malformed_summary",
                        f"{side_name}.{key} is required for a complete matching greedy shape",
                    )
        left_arm = left.get("arm")
        right_arm = right.get("arm")
        if not isinstance(left_arm, str) or not isinstance(right_arm, str):
            raise ControllerInterfaceGap("malformed_summary", "left/right arm missing")
        width = left.get("width")
        right_width = right.get("width")
        if type(width) is not int or width < 1 or type(right_width) is not int or right_width < 1:
            raise ControllerInterfaceGap("malformed_summary", "left/right width missing or invalid")
        if width != right_width:
            raise ControllerInterfaceGap("malformed_summary", "left/right width differ")
        if width not in MATCHED_ARM_PAIRS:
            raise ControllerInterfaceGap(
                "unsupported_width",
                f"controller width {width} is not in the matched contract (widths 1, 4, 8)",
            )
        if left_arm == right_arm:
            raise ControllerInterfaceGap("unsupported_matched_arm_pair", "repeated arm is not a matched pair")
        expected_arms = MATCHED_ARM_PAIRS[width]
        if (left_arm, right_arm) != expected_arms:
            raise ControllerInterfaceGap(
                "unsupported_matched_arm_pair",
                f"width {width} requires ordered arm pair {expected_arms[0]}/{expected_arms[1]}; got {left_arm}/{right_arm}",
            )
        left_kind = left.get("kind")
        right_kind = right.get("kind")
        if left_kind != right_kind:
            raise ControllerInterfaceGap("malformed_summary", "left/right kind differ")
        if left_kind not in MATCHED_KINDS:
            raise ControllerInterfaceGap(
                "unsupported_kind",
                f"controller kind {left_kind!r} is not in the matched contract kinds {MATCHED_KINDS}",
            )
        kind = left_kind
        for side_name, side_obj in (("left", left), ("right", right)):
            temperature = side_obj.get("temperature")
            if isinstance(temperature, bool) or not isinstance(temperature, (int, float)):
                raise ControllerInterfaceGap("malformed_summary", f"{side_name}.temperature must be a number")
            if temperature != 0:
                raise ControllerInterfaceGap(
                    "positive_temp_unsupported",
                    f"{side_name} temperature is not greedy 0.0; positive-temp records need a separate pre-registered test",
                )
            budget = side_obj.get("budget")
            if type(budget) is not int or budget != workload.max_new_tokens:
                raise ControllerInterfaceGap(
                    "budget_mismatch",
                    f"{side_name} summary budget {budget!r} does not match workload max_new_tokens {workload.max_new_tokens}",
                )
        if workload.max_new_tokens not in MATCHED_BUDGETS:
            raise ControllerInterfaceGap(
                "unsupported_budget",
                f"workload budget {workload.max_new_tokens} is not in the matched contract budgets {MATCHED_BUDGETS}",
            )
        analysis = self.single_toggle_analysis(left_arm, right_arm)
        if not analysis["compliant"]:
            raise ControllerInterfaceGap(
                "single_toggle_violation",
                f"controller arms {left_arm}/{right_arm} differ in {analysis['changed']}; "
                "divergence-record/1 requires exactly one toggled setting",
            )
        toggled_setting = analysis["toggled_setting"]
        prompt_count_expected = len(workload.token_ids())
        lane_rows = []
        seen_lanes = set()
        for request in requests:
            if not isinstance(request, dict):
                raise ControllerInterfaceGap("malformed_summary", "request row must be an object")
            prompt_count = request.get("prompt_count")
            if prompt_count != prompt_count_expected:
                raise ControllerInterfaceGap(
                    "prompt_count_mismatch",
                    f"summary prompt_count {prompt_count} does not match workload prompt length "
                    f"{prompt_count_expected}; refusing to attach a different prompt",
                )
            request_kind = request.get("kind")
            if request_kind is None:
                raise ControllerInterfaceGap("malformed_summary", "request kind is required for lane kind binding")
            if not isinstance(request_kind, str) or request_kind not in MATCHED_KINDS:
                raise ControllerInterfaceGap("unsupported_kind", f"lane kind {request_kind!r} is not supported")
            if request_kind != kind:
                raise ControllerInterfaceGap(
                    "lane_kind_mismatch",
                    f"lane kind {request_kind!r} does not match controller arms kind {kind!r}",
                )
            lane = request.get("lane")
            if type(lane) is not int or lane < 0:
                raise ControllerInterfaceGap("malformed_summary", "request lane missing or invalid")
            if lane in seen_lanes:
                raise ControllerInterfaceGap("lane_coverage_invalid", f"duplicate lane {lane}")
            seen_lanes.add(lane)
            baseline_output = request.get("baseline_output")
            candidate_output = request.get("candidate_output")
            if (
                type(baseline_output) is not int
                or baseline_output < 0
                or type(candidate_output) is not int
                or candidate_output < 0
            ):
                raise ControllerInterfaceGap("malformed_summary", "request outputs must be non-negative integers")
            lane_rows.append(
                {
                    "request": request,
                    "lane": lane,
                    "baseline_output": baseline_output,
                    "candidate_output": candidate_output,
                }
            )
        if len(lane_rows) != width or seen_lanes != set(range(width)):
            raise ControllerInterfaceGap(
                "lane_coverage_invalid",
                f"width {width} requires exactly lanes 0..{width - 1}; got {sorted(seen_lanes)} ({len(lane_rows)} requests)",
            )
        lane_rows.sort(key=lambda item: item["lane"])
        summary_sha = schema.sha256_json(summary)
        artifact_sha = summary_sha
        artifact_ref = artifact_path or "embedded:hm-matched-v2-summary"
        lane_payloads = []
        for row in lane_rows:
            request = row["request"]
            lane = row["lane"]
            side_info = {}
            for side_label, finish_key, output_value in (
                ("A", "baseline_finish", row["baseline_output"]),
                ("B", "candidate_finish", row["candidate_output"]),
            ):
                finish_raw = request.get(finish_key)
                finish_unmapped = not isinstance(finish_raw, str) or finish_raw not in STOP_REASON_MAP
                stop_reason = STOP_REASON_MAP.get(finish_raw, "error") if isinstance(finish_raw, str) else "error"
                if finish_unmapped:
                    stop_reason = "error"
                side_info[side_label] = {
                    "finish_raw": finish_raw if isinstance(finish_raw, str) else None,
                    "finish_unmapped": bool(finish_unmapped),
                    "stop_reason": stop_reason,
                    "output": output_value,
                    "truncated": stop_reason == "max_tokens",
                }
            keyed_index = request.get("first_divergent_index")
            keyed_row = {
                "result": request.get("result"),
                "first_divergent_index": keyed_index,
                "first_divergent_ordinal": request.get("first_divergent_ordinal"),
                "baseline_output": row["baseline_output"],
                "candidate_output": row["candidate_output"],
                "finish_match": request.get("finish_match"),
                "note": (
                    "Keyed digest-chain comparison only; raw token IDs were not retained, "
                    "so this index is not a raw token index and is kept out of "
                    "comparison.first_divergent_index."
                ),
            }
            lane_payloads.append(
                {
                    "lane": lane,
                    "kind": kind,
                    "prompt_count": request.get("prompt_count"),
                    "baseline_finish": side_info["A"]["finish_raw"],
                    "baseline_stop_reason": side_info["A"]["stop_reason"],
                    "baseline_output": row["baseline_output"],
                    "baseline_truncated": side_info["A"]["truncated"],
                    "baseline_finish_unmapped": side_info["A"]["finish_unmapped"],
                    "candidate_finish": side_info["B"]["finish_raw"],
                    "candidate_stop_reason": side_info["B"]["stop_reason"],
                    "candidate_output": row["candidate_output"],
                    "candidate_truncated": side_info["B"]["truncated"],
                    "candidate_finish_unmapped": side_info["B"]["finish_unmapped"],
                    "keyed_first_divergence": keyed_row,
                    "raw_token_ids_retained": False,
                }
            )
        stop_mismatch = any(
            item["baseline_stop_reason"] != item["candidate_stop_reason"] for item in lane_payloads
        )
        length_mismatch = any(
            item["baseline_output"] != item["candidate_output"] for item in lane_payloads
        )
        termination_mismatch = bool(stop_mismatch or length_mismatch)
        if stop_mismatch:
            result_kind = "finish_divergence"
        elif length_mismatch:
            result_kind = "length_divergence"
        else:
            result_kind = None
        keyed_indices_present = any(
            item["keyed_first_divergence"]["first_divergent_index"] is not None for item in lane_payloads
        )
        baseline_stops = {item["baseline_stop_reason"] for item in lane_payloads}
        candidate_stops = {item["candidate_stop_reason"] for item in lane_payloads}
        aggregate_stop_a = next(iter(baseline_stops)) if len(baseline_stops) == 1 else "error"
        aggregate_stop_b = next(iter(candidate_stops)) if len(candidate_stops) == 1 else "error"
        baseline_total = sum(item["baseline_output"] for item in lane_payloads)
        candidate_total = sum(item["candidate_output"] for item in lane_payloads)
        baseline_truncated = any(item["baseline_truncated"] for item in lane_payloads)
        candidate_truncated = any(item["candidate_truncated"] for item in lane_payloads)
        base_missing = [
            "raw_token_ids",
            "raw_text",
            "step_logs",
            "draft_source",
            "timings",
            "reset_protocol_unconfirmed",
            "reasoning_only_unrecorded",
            "prompt_tokens_consumed_unreported",
            "input_truncated",
            "cache_state_unverified",
        ]
        side_missing_a = list(base_missing)
        side_missing_b = list(base_missing)
        if any(item["baseline_finish_unmapped"] for item in lane_payloads):
            side_missing_a.append("finish_reason_unmapped")
        if any(item["candidate_finish_unmapped"] for item in lane_payloads):
            side_missing_b.append("finish_reason_unmapped")
        pair_id = pair_id_prefix
        side_a = {
            "label": str(left_arm),
            "run_id": f"{pair_id}-A-{left_arm}",
            "started_at": "unrecorded",
            "ended_at": "unrecorded",
            "sampling": {
                "mode": "greedy",
                "temperature": 0,
                "top_p": 1,
                "seed": 0,
                "sampler": "greedy",
            },
            "tokens": None,
            "raw_token_ids_retained": False,
            "text": "",
            "stop_reason": aggregate_stop_a,
            "tokens_committed": baseline_total,
            "prompt_tokens_consumed": 0,
            "truncated_input": True,
            "answer_key_match": None,
            "truncated": baseline_truncated,
            "reasoning_only": False,
            "first_visible_ms": None,
            "steps_instrumented": False,
            "steps": None,
            "artifact_path": artifact_ref,
            "artifact_sha256": artifact_sha,
        }
        side_b = {
            "label": str(right_arm),
            "run_id": f"{pair_id}-B-{right_arm}",
            "started_at": "unrecorded",
            "ended_at": "unrecorded",
            "sampling": {
                "mode": "greedy",
                "temperature": 0,
                "top_p": 1,
                "seed": 0,
                "sampler": "greedy",
            },
            "tokens": None,
            "raw_token_ids_retained": False,
            "text": "",
            "stop_reason": aggregate_stop_b,
            "tokens_committed": candidate_total,
            "prompt_tokens_consumed": 0,
            "truncated_input": True,
            "answer_key_match": None,
            "truncated": candidate_truncated,
            "reasoning_only": False,
            "first_visible_ms": None,
            "steps_instrumented": False,
            "steps": None,
            "artifact_path": artifact_ref,
            "artifact_sha256": artifact_sha,
        }
        revision_for_record = (
            {
                "manifest_sha256": None,
                "runtime_git_tree_id": None,
                "runtime_commit": None,
                "base_pin": None,
                "base_pin_type": None,
                "diff_sha256": None,
                "runtime_tree_sha256": None,
                "overlay": self.revision["overlay"],
            }
            if synthetic
            else dict(self.revision)
        )
        controls = {
            "toggled_setting": toggled_setting,
            "arm_left": str(left_arm),
            "arm_right": str(right_arm),
            "kind": kind,
            "width": width,
            "budget": workload.max_new_tokens,
            "temperature": 0.0,
            "pair_index": pair_index,
            "order": order,
            "counterbalanced": bool(counterbalanced),
            "revision": revision_for_record,
            "mode_selectors": analysis["selectors"],
            "draft_state_reset": {
                "suffix_store": "not_reset",
                "template_history": "not_reset",
                "scope_key": self.scope_key,
            },
            "cache_state": {
                "prefix_cache": "cold",
                "warm_prefix_tokens": 0,
                "cold_evidence": "unverified: hm-matched-v2 summary does not record prefix-cache state",
            },
            "controller": {
                "invocation": (
                    "drive.py matched <fresh-private-outdir> cohort "
                    f"{left_arm} {right_arm} width {width} kind {kind} budget {workload.max_new_tokens} "
                    "temperature 0.0"
                ),
                "receipt_ref": f"unrecorded:hm-matched-v2-summary:{summary_sha}",
                "matched_summary_sha256": summary_sha,
                "fresh_launch_ref": "unrecorded:hm-matched-v2-summary fresh-launch receipt not retained",
                "restoration_receipt_ref": "unrecorded:hm-matched-v2-summary restoration receipt not retained",
            },
            "reset_evidence": {
                "mechanism": (
                    "unrecorded: hm-matched-v2 summary records no suffix-store/template-history reset mechanism or scope key"
                ),
                "observed_result": (
                    "unrecorded: summary records no reset result; 0 cached does not prove equal draft history"
                ),
                "per_step_draft_source_logged": False,
            },
        }
        bridge_extras = {
            "controller": "matched20-dev",
            "controller_review_status": "unfinished; external controller review gate open; not approved by PKT-02/PKT-08/PKT-17",
            "harness_version": HARNESS_VERSION,
            "source_schema": MATCHED20_SCHEMA,
            "summary_sha256": summary_sha,
            "invocation_id": pair_id,
            "left_arm": left_arm,
            "right_arm": right_arm,
            "lane": lane_payloads[0]["lane"] if width == 1 else None,
            "lane_count": width,
            "lanes": lane_payloads,
            "aggregate": {
                "baseline_tokens_committed_sum": baseline_total,
                "candidate_tokens_committed_sum": candidate_total,
                "termination_mismatch": termination_mismatch,
                "result": result_kind,
                "note": "one invocation groups all lanes; lanes are not independent matched attempts",
            },
            "kind": kind,
            "keyed_first_divergence": (
                lane_payloads[0]["keyed_first_divergence"] if width == 1 else None
            ),
            "keyed_first_divergence_by_lane": [item["keyed_first_divergence"] for item in lane_payloads],
            "prompt_binding": "caller_attested_prompt_count_and_budget_match",
            "unknown_controls": {
                "cache_state": "unrecorded",
                "draft_state_reset": "unrecorded",
                "receipt_ref": "unrecorded",
                "fresh_launch_ref": "unrecorded",
                "restoration_receipt_ref": "unrecorded",
                "reset_receipt_ref": "unrecorded",
                "draft_source": "unrecorded",
                "timings": "unrecorded",
            },
            "missing_evidence": list(base_missing)
            + (["keyed_divergence_index"] if keyed_indices_present else []),
        }
        side_extras_a = {
            "status": "completed",
            "performance": {},
            "missing_evidence": side_missing_a,
            "instrumentation": {},
            "reset_protocol": {},
            "identity": {},
            "error": None,
            "raw_finish": lane_payloads[0]["baseline_finish"] if width == 1 else None,
            "attempts": [],
        }
        side_extras_b = {
            "status": "completed",
            "performance": {},
            "missing_evidence": side_missing_b,
            "instrumentation": {},
            "reset_protocol": {},
            "identity": {},
            "error": None,
            "raw_finish": lane_payloads[0]["candidate_finish"] if width == 1 else None,
            "attempts": [],
        }
        if revision_for_record.get("runtime_tree_sha256") is None:
            for extras_row in (side_extras_a, side_extras_b):
                if "runtime_tree_sha256" not in extras_row["missing_evidence"]:
                    extras_row["missing_evidence"].append("runtime_tree_sha256")
        record = parity.build_record(
            pair_id=pair_id,
            workload=workload,
            controls=controls,
            side_a=side_a,
            side_b=side_b,
            side_extras_a=side_extras_a,
            side_extras_b=side_extras_b,
            arms={"A": str(left_arm), "B": str(right_arm)},
            pairing=f"controller:{left_arm}_vs_{right_arm}",
            sampling_mode="greedy",
            target=self.target,
            track="F",
            author_thread=self.author_thread,
            identity={
                "controller": "matched20-dev",
                "source": "hm-matched-v2-summary",
                "arms": {"A": left_arm, "B": right_arm},
            },
            synthetic=synthetic,
            extra_fields={
                "controller_bridge": bridge_extras,
                "study_kind": "controller_summary_degraded",
            },
        )
        extra_missing = [
            "step_logs",
            "draft_source",
            "prompt_token_ids_unretained_by_controller",
            "reset_protocol_unconfirmed",
            "timings",
            "raw_text",
            "reasoning_only_unrecorded",
            "prompt_tokens_consumed_unreported",
            "input_truncated",
            "cache_state_unverified",
        ] + (["keyed_divergence_index"] if keyed_indices_present else [])
        if revision_for_record.get("runtime_tree_sha256") is None:
            extra_missing.append("runtime_tree_sha256")
        comparison_missing = record["comparison"]["missing_evidence"]
        for item in extra_missing:
            if item not in comparison_missing:
                comparison_missing.append(item)
        if record["record_type"] == "matched_pair":
            record["comparison"]["termination_mismatch"] = termination_mismatch
            record["comparison"]["result"] = result_kind
        schema.validate_record(record)
        return [record]
