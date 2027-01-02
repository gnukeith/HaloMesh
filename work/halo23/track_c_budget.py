"""Track C 475 ms guarded tool-return budget validator (pure stdlib).

Aligns exactly with HALO-18's Track B Wave-2a `RequestTimeline` base fields
(`arrival_ns`, `enqueued_ns`, `first_scheduled_ns`, `first_token_ns`,
`done_ns`, `eof_ns`) and the 17 Track C hook names carried in `extras`.

Ordering convention approved by Rin (HALO-3) and HALO-18:
- `done_ns` is backend generation completion (marked at the top of
  `on_complete`), so it precedes finalize/Armor/tool-event emission on the
  streaming path.
- `tool_return_ms = tool_events_emit_ns - arrival_ns`.
- `done_ms = done_ns - arrival_ns`.
- `post_verdict_eof_ms = eof_ns - tool_events_emit_ns`.
- `tool_events_emit_ns <= done_ns` is NOT an invariant.

Armor stays fail-closed: preflight <= 2,048 packed tokens before FabricGate,
tool events withheld until an Allow verdict, and the worst-case Armor timeout
(2,000 ms + 100 ms cancel grace = 2,100 ms) is reported separately, never
counted inside the 475 ms typical budget.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any, Mapping

TRACK_B_BASE_FIELDS: tuple[str, ...] = (
    "arrival_ns",
    "enqueued_ns",
    "first_scheduled_ns",
    "first_token_ns",
    "done_ns",
    "eof_ns",
)
TRACK_B_DERIVED_FIELDS: tuple[str, ...] = (
    "queue_wait_ns",
    "queued_ttft_ns",
    "prefill_wait_ns",
)

# Exact 17 Track C hook names (16 monotonic-ns timestamps + armor_verdict).
TRACK_C_HOOK_SPEC: tuple[dict[str, str], ...] = (
    {
        "hook": "prefix_verify_start_ns",
        "type": "ns",
        "where": "http.rs chat_completions_inner before prefix cache branch",
        "measures": "Start of gateway prefix claim/software acquire_hit; before enqueued_ns.",
    },
    {
        "hook": "prefix_verify_end_ns",
        "type": "ns",
        "where": "http.rs chat_completions_inner after prefix outcome",
        "measures": "End of gateway prefix lookup/coalesce decision.",
    },
    {
        "hook": "prefix_attach_start_ns",
        "type": "ns",
        "where": "ffi.rs admit_pending before hm_engine_attach_prefix_ex/attach_prefix (HALO-18 ffi proposal)",
        "measures": "Start of live engine prefix attach/divergence scan in worker.",
    },
    {
        "hook": "prefix_attach_end_ns",
        "type": "ns",
        "where": "ffi.rs admit_pending after attach status handling (HALO-18 ffi proposal)",
        "measures": "End of live attach; exposes O(N) token validation/find_prefix/divergence cost.",
    },
    {
        "hook": "checkpoint_publish_start_ns",
        "type": "ns",
        "where": "http.rs on_complete before non-blocking CheckpointPublisher::try_publish",
        "measures": "Start of non-blocking checkpoint enqueue (old synchronous publish_checkpoint removed from critical path).",
    },
    {
        "hook": "checkpoint_publish_end_ns",
        "type": "ns",
        "where": "http.rs on_complete after try_publish returns",
        "measures": "End of O(1) enqueue; 3200-page preflight/copy runs on background publisher worker.",
    },
    {
        "hook": "finalize_start_ns",
        "type": "ns",
        "where": "http.rs SseState::finalize entry (or non-streaming parser start)",
        "measures": "Start of drain/parser finish/validate_parsed_calls before Armor.",
    },
    {
        "hook": "armor_preflight_start_ns",
        "type": "ns",
        "where": "http.rs run_armor worker before armor.preflight_tool_calls",
        "measures": "Start of exact <=2,048 packed d1-2B token preflight plus ambiguous-history check.",
    },
    {
        "hook": "armor_preflight_end_ns",
        "type": "ns",
        "where": "http.rs run_armor worker after preflight_tool_calls returns",
        "measures": "End of preflight; must remain before FabricGate.",
    },
    {
        "hook": "fabric_gate_start_ns",
        "type": "ns",
        "where": "http.rs run_armor worker before FabricGate::acquire_burst_until",
        "measures": "Start of decode-drain / burst acquisition.",
    },
    {
        "hook": "fabric_gate_end_ns",
        "type": "ns",
        "where": "http.rs run_armor worker after acquire_burst_until returns",
        "measures": "End of fabric gate wait; new decodes are blocked while held.",
    },
    {
        "hook": "armor_inspect_start_ns",
        "type": "ns",
        "where": "http.rs run_armor worker before inspect_tool_calls_cancellable",
        "measures": "Start of d1-2B BF16 CPU Tool Armor inspection.",
    },
    {
        "hook": "armor_inspect_end_ns",
        "type": "ns",
        "where": "http.rs run_armor worker after inspect_tool_calls_cancellable returns",
        "measures": "End of Armor inspection.",
    },
    {
        "hook": "armor_verdict_ns",
        "type": "ns",
        "where": "http.rs armor_gate decision mapping",
        "measures": "Time the fail-closed Armor verdict is known; tool events are still withheld.",
    },
    {
        "hook": "armor_verdict",
        "type": "str",
        "where": "http.rs armor_gate same point as armor_verdict_ns",
        "measures": "Verdict/failure label; only 'allow' permits tool-event emission.",
    },
    {
        "hook": "tool_events_emit_ns",
        "type": "ns",
        "where": "http.rs after verdict emits buffered pending_tool_events (streaming) or response build (non-streaming)",
        "measures": "Guarded tool-return end; buffered tool events are emitted only after Allow.",
    },
    {
        "hook": "first_visible_ns",
        "type": "ns",
        "where": "http.rs first visible reasoning/content/tool delta (not role chunk/keepalive); non-streaming at eof",
        "measures": "First visible output, recorded separately from engine first_token_ns.",
    },
)

TRACK_C_HOOK_FIELDS: tuple[str, ...] = tuple(item["hook"] for item in TRACK_C_HOOK_SPEC)
TRACK_C_TIMESTAMP_HOOKS: tuple[str, ...] = tuple(
    item["hook"] for item in TRACK_C_HOOK_SPEC if item["type"] == "ns"
)
REQUIRED_TRACE_SINK_FIELDS: tuple[str, ...] = TRACK_B_BASE_FIELDS + TRACK_C_HOOK_FIELDS

ARMOR_PREFLIGHT_MAX_TOKENS = 2048
ARMOR_TIMEOUT_MS = 2000
ARMOR_CANCEL_GRACE_MS = 100
ARMOR_WORST_CASE_MS = ARMOR_TIMEOUT_MS + ARMOR_CANCEL_GRACE_MS
TOOL_RETURN_BUDGET_MS = 500.0

ALLOWED_VERDICTS = (
    "allow",
    "deny",
    "denied",
    "over_token_budget",
    "ambiguous_history",
    "unavailable",
    "failed",
    "timed_out",
)
FAIL_CLOSED_STATUS: dict[str, int] = {
    "deny": 403,
    "denied": 403,
    "over_token_budget": 422,
    "ambiguous_history": 422,
    "unavailable": 503,
    "failed": 503,
    "timed_out": 503,
}


@dataclass(frozen=True)
class ToolReturnPhase:
    key: str
    budget_ms: float
    fields: str
    source: str
    guard_required: bool
    note: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


TOOL_RETURN_PHASES: tuple[ToolReturnPhase, ...] = (
    ToolReturnPhase(
        "gateway_prep",
        20.0,
        "prefix_verify_start_ns - arrival_ns",
        "http.rs chat_completions_inner",
        False,
        "Auth before body; 16 MiB cap; prompt/tokenize/digest. Requires incremental session token/prefix cache at 409.6k and removing trace_capture second JSON parse/clone.",
    ),
    ToolReturnPhase(
        "prefix_verify",
        5.0,
        "prefix_verify_end_ns - prefix_verify_start_ns",
        "http.rs acquire_hit/acquire_or_coalesce",
        False,
        "Gateway prefix claim/software acquire_hit; live path skips coalescer.",
    ),
    ToolReturnPhase(
        "enqueue_dispatch",
        5.0,
        "enqueued_ns - prefix_verify_end_ns",
        "scheduler.rs submit_async_with_prefix_hints",
        False,
        "Gateway submit/dispatch to scheduler queue; HALO-18 owns enqueued_ns.",
    ),
    ToolReturnPhase(
        "queue_wait",
        5.0,
        "first_scheduled_ns - enqueued_ns",
        "ffi.rs EngineWorker admit_pending",
        False,
        "Queue wait before worker scheduling; HALO-18 owns first_scheduled_ns.",
    ),
    ToolReturnPhase(
        "prefix_attach",
        10.0,
        "prefix_attach_end_ns - prefix_attach_start_ns",
        "ffi.rs admit_pending; engine.cpp hm_engine_attach_prefix_ex",
        False,
        "Live engine attach validates all tokens, find_prefix, divergence O(N); requires parked/cached session fast path.",
    ),
    ToolReturnPhase(
        "delta_prefill",
        100.0,
        "first_token_ns - max(first_scheduled_ns, prefix_attach_end_ns)",
        "ffi.rs worker admit; engine prefill step",
        False,
        "Prefill delta for new tool-result tokens plus first-token step; excludes queue and attach.",
    ),
    ToolReturnPhase(
        "decode_generation_to_checkpoint",
        100.0,
        "checkpoint_publish_start_ns - first_token_ns",
        "engine decode steps; SseState consume_slot; on_complete",
        False,
        "Short tool-call generation plus stream detok/parser/tool-event buffering; assumes <=~8-10 output tokens at >=80-100 tok/s.",
    ),
    ToolReturnPhase(
        "checkpoint_publish",
        5.0,
        "checkpoint_publish_end_ns - checkpoint_publish_start_ns",
        "http.rs on_complete -> CheckpointPublisher::try_publish (background worker does preflight/copy)",
        False,
        "Non-blocking enqueue only; old synchronous publish_checkpoint before tx.send/ring.finish removed from critical path. 3200-page preflight/copy/quota/eviction runs off-path.",
    ),
    ToolReturnPhase(
        "finalize_validate",
        5.0,
        "armor_preflight_start_ns - finalize_start_ns",
        "http.rs SseState::finalize / non-streaming parser",
        True,
        "Drain/parser finish/validate_parsed_calls; tool-call events remain buffered in pending_tool_events.",
    ),
    ToolReturnPhase(
        "armor_preflight",
        10.0,
        "armor_preflight_end_ns - armor_preflight_start_ns",
        "http.rs run_armor; exact <=2,048-token preflight",
        True,
        "Exact <=2,048 packed d1-2B token preflight plus ambiguous-history check; must run before FabricGate.",
    ),
    ToolReturnPhase(
        "fabric_gate",
        40.0,
        "fabric_gate_end_ns - fabric_gate_start_ns",
        "http.rs run_armor; FabricGate::acquire_burst_until",
        True,
        "Waits decode_active==0 and blocks new decodes; one decode step plus 5 ms poll.",
    ),
    ToolReturnPhase(
        "armor_inspect",
        150.0,
        "armor_inspect_end_ns - armor_inspect_start_ns",
        "http.rs run_armor; d1-2B BF16 CPU inspect",
        True,
        "d1-2B BF16 CPU inspection; 150 ms typical allocation, timeout remains 2 s + 100 ms grace and fails closed.",
    ),
    ToolReturnPhase(
        "armor_verdict",
        5.0,
        "armor_verdict_ns - armor_inspect_end_ns",
        "http.rs armor_gate",
        True,
        "Fail-closed verdict mapping and guard drop; tool events still withheld.",
    ),
    ToolReturnPhase(
        "tool_events_emit",
        10.0,
        "tool_events_emit_ns - armor_verdict_ns",
        "http.rs after verdict emits pending_tool_events",
        True,
        "Emit buffered tool events only after Allow; guarded tool-return end.",
    ),
    ToolReturnPhase(
        "done_eof",
        5.0,
        "eof_ns - tool_events_emit_ns",
        "http.rs finish chunk/usage/[DONE]/flush and stream close",
        False,
        "Post-verdict finish/usage/[DONE]/flush to stream close; HALO-18 owns eof_ns. done_ns is reported separately as done_ms = done_ns - arrival_ns (backend completion).",
    ),
)


def tool_return_budget(phases: tuple[ToolReturnPhase, ...] = TOOL_RETURN_PHASES) -> dict[str, Any]:
    keys = [phase.key for phase in phases]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate phase key")
    if any(phase.budget_ms <= 0 for phase in phases):
        raise ValueError("phase budgets must be positive")
    total = sum(phase.budget_ms for phase in phases)
    return {
        "phases": [phase.to_dict() for phase in phases],
        "total_ms": total,
        "headroom_ms": TOOL_RETURN_BUDGET_MS - total,
        "within_budget": total <= TOOL_RETURN_BUDGET_MS,
        "guard_phases": [phase.key for phase in phases if phase.guard_required],
        "armor_fail_closed": True,
        "tool_events_withheld_until_verdict": True,
        "preflight_max_tokens": ARMOR_PREFLIGHT_MAX_TOKENS,
        "armor_timeout_ms": ARMOR_TIMEOUT_MS,
        "armor_cancel_grace_ms": ARMOR_CANCEL_GRACE_MS,
        "worst_case_armor_timeout_ms": ARMOR_WORST_CASE_MS,
        "worst_case_within_500ms": False,
        "base_fields_owner": "HALO-18 Track B Wave-2a",
        "hook_fields": list(TRACK_C_HOOK_FIELDS),
        "note": "Typical streaming-path allocation; Armor worst-case 2,000 ms + 100 ms grace = 2,100 ms is fail-closed and reported separately, never counted inside the 475 ms typical budget.",
    }


def _require_int(marks: Mapping[str, Any], name: str) -> int:
    value = marks[name]
    if not isinstance(value, int) or isinstance(value, bool) or value < 0:
        raise ValueError(f"invalid phase mark {name}")
    return value


def validate_marks(marks: Mapping[str, Any], *, require_armor: bool = True) -> None:
    """Validate exact Track B/C marks and ordering invariants.

    When `require_armor` is False (armor disabled or no tool calls), the six
    Armor marks and armor_verdict are optional; when present they must still
    obey the same ordering.
    """
    base_required = set(TRACK_B_BASE_FIELDS) | {
        "prefix_verify_start_ns",
        "prefix_verify_end_ns",
        "prefix_attach_start_ns",
        "prefix_attach_end_ns",
        "checkpoint_publish_start_ns",
        "checkpoint_publish_end_ns",
        "finalize_start_ns",
        "first_visible_ns",
    }
    armor_required = {
        "armor_preflight_start_ns",
        "armor_preflight_end_ns",
        "fabric_gate_start_ns",
        "fabric_gate_end_ns",
        "armor_inspect_start_ns",
        "armor_inspect_end_ns",
        "armor_verdict_ns",
        "armor_verdict",
        "tool_events_emit_ns",
    }
    required = base_required | (armor_required if require_armor else set())
    missing = sorted(required - set(marks))
    if missing:
        raise ValueError(f"missing phase marks: {missing}")
    for name in sorted(required):
        if name == "armor_verdict":
            continue
        _require_int(marks, name)
    if "armor_verdict" in marks:
        verdict = marks["armor_verdict"]
        if not isinstance(verdict, str) or verdict not in ALLOWED_VERDICTS:
            raise ValueError(f"invalid armor_verdict: {verdict!r}")

    def order(earlier: str, later: str) -> None:
        if marks[later] < marks[earlier]:
            raise ValueError(f"phase order violation: {earlier} > {later}")

    for earlier, later in (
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
        ("first_token_ns", "first_visible_ns"),
        ("first_visible_ns", "eof_ns"),
    ):
        order(earlier, later)
    # HALO-18 marks done_ns at the top of on_complete; checkpoint publish
    # enqueue follows it on the same path. Either ordering relative to
    # done_ns is tolerated as long as done_ns precedes finalize_start_ns.
    order("done_ns", "finalize_start_ns")
    if "tool_events_emit_ns" in marks:
        if marks.get("armor_verdict") != "allow":
            raise ValueError(
                "tool_events_emit_ns is only valid after an allow verdict"
            )
        for earlier, later in (
            ("finalize_start_ns", "armor_preflight_start_ns"),
            ("armor_preflight_start_ns", "armor_preflight_end_ns"),
            ("armor_preflight_end_ns", "fabric_gate_start_ns"),
            ("fabric_gate_start_ns", "fabric_gate_end_ns"),
            ("fabric_gate_end_ns", "armor_inspect_start_ns"),
            ("armor_inspect_start_ns", "armor_inspect_end_ns"),
            ("armor_inspect_end_ns", "armor_verdict_ns"),
            ("armor_verdict_ns", "tool_events_emit_ns"),
            ("tool_events_emit_ns", "eof_ns"),
        ):
            order(earlier, later)


def derive_phase_timings(
    marks: Mapping[str, Any], *, require_armor: bool = True
) -> dict[str, Any]:
    """Derive cold-prefill, queue, guard, first-visible, and tool-return timings."""
    validate_marks(marks, require_armor=require_armor)

    def ms(earlier: str, later: str) -> int:
        return (marks[later] - marks[earlier]) // 1_000_000

    delta_prefill = (
        marks["first_token_ns"]
        - max(marks["first_scheduled_ns"], marks["prefix_attach_end_ns"])
    ) // 1_000_000
    out: dict[str, Any] = {
        "gateway_prep_ms": ms("arrival_ns", "prefix_verify_start_ns"),
        "prefix_verify_ms": ms("prefix_verify_start_ns", "prefix_verify_end_ns"),
        "enqueue_dispatch_ms": ms("prefix_verify_end_ns", "enqueued_ns"),
        "queue_wait_ms": ms("enqueued_ns", "first_scheduled_ns"),
        "prefix_attach_ms": ms("prefix_attach_start_ns", "prefix_attach_end_ns"),
        "delta_prefill_ms": delta_prefill,
        "cold_prefill_ms": delta_prefill,
        "decode_generation_to_checkpoint_ms": ms("first_token_ns", "checkpoint_publish_start_ns"),
        "checkpoint_publish_ms": ms("checkpoint_publish_start_ns", "checkpoint_publish_end_ns"),
        "done_ms": ms("arrival_ns", "done_ns"),
        "done_to_eof_ms": ms("done_ns", "eof_ns"),
        "finalize_validate_ms": ms("finalize_start_ns", "armor_preflight_start_ns")
        if "armor_preflight_start_ns" in marks
        else 0,
        "first_visible_ms": ms("arrival_ns", "first_visible_ns"),
        "eof_ms": ms("arrival_ns", "eof_ns"),
    }
    if "tool_events_emit_ns" in marks:
        if marks.get("armor_verdict") != "allow":
            raise ValueError(
                "use derive_fail_closed_timings for non-allow verdicts"
            )
        out.update(
            {
                "armor_preflight_ms": ms("armor_preflight_start_ns", "armor_preflight_end_ns"),
                "fabric_gate_ms": ms("fabric_gate_start_ns", "fabric_gate_end_ns"),
                "armor_inspect_ms": ms("armor_inspect_start_ns", "armor_inspect_end_ns"),
                "armor_verdict_ms": ms("armor_inspect_end_ns", "armor_verdict_ns"),
                "tool_events_emit_ms": ms("armor_verdict_ns", "tool_events_emit_ns"),
                "done_eof_ms": ms("tool_events_emit_ns", "eof_ns"),
                "post_verdict_eof_ms": ms("tool_events_emit_ns", "eof_ns"),
                "tool_return_ms": ms("arrival_ns", "tool_events_emit_ns"),
                "guard_verdict_ms": ms("finalize_start_ns", "armor_verdict_ns"),
                "armor_verdict": marks["armor_verdict"],
            }
        )
    return out


def validate_fail_closed_marks(marks: Mapping[str, Any]) -> None:
    """Validate a fail-closed Armor outcome: tool events MUST be withheld."""
    base_required = set(TRACK_B_BASE_FIELDS) | {
        "prefix_verify_start_ns",
        "prefix_verify_end_ns",
        "prefix_attach_start_ns",
        "prefix_attach_end_ns",
        "checkpoint_publish_start_ns",
        "checkpoint_publish_end_ns",
        "finalize_start_ns",
        "first_visible_ns",
        "armor_verdict_ns",
        "armor_verdict",
    }
    missing = sorted(base_required - set(marks))
    if missing:
        raise ValueError(f"missing phase marks: {missing}")
    if "tool_events_emit_ns" in marks:
        raise ValueError("fail-closed verdict must withhold tool_events_emit_ns")
    verdict = marks["armor_verdict"]
    if verdict not in ALLOWED_VERDICTS or verdict == "allow":
        raise ValueError(f"expected fail-closed verdict, got {verdict!r}")
    for name in sorted(base_required - {"armor_verdict"}):
        _require_int(marks, name)

    def order(earlier: str, later: str) -> None:
        if later in marks and earlier in marks and marks[later] < marks[earlier]:
            raise ValueError(f"phase order violation: {earlier} > {later}")

    for earlier, later in (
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
        ("first_token_ns", "first_visible_ns"),
        ("first_visible_ns", "eof_ns"),
    ):
        order(earlier, later)
    stage_chain = (
        "armor_preflight_start_ns",
        "armor_preflight_end_ns",
        "fabric_gate_start_ns",
        "fabric_gate_end_ns",
        "armor_inspect_start_ns",
        "armor_inspect_end_ns",
    )
    present = [name for name in stage_chain if name in marks]
    # A fail-closed outcome may stop after any complete stage: authority
    # failure (no stages), preflight over-budget (preflight pair), fabric
    # timeout (preflight+fabric pair), or inspect failure/timeout (all).
    expected = list(stage_chain[: len(present)])
    if present != expected:
        raise ValueError(f"guard marks skipped stage: {present}")
    if len(present) % 2 != 0:
        raise ValueError(f"guard stage incomplete: {present}")
    chain = ["finalize_start_ns", *present, "armor_verdict_ns", "eof_ns"]
    for earlier, later in zip(chain, chain[1:]):
        order(earlier, later)


def derive_fail_closed_timings(marks: Mapping[str, Any]) -> dict[str, Any]:
    validate_fail_closed_marks(marks)

    def ms(earlier: str, later: str) -> int:
        return (marks[later] - marks[earlier]) // 1_000_000

    out: dict[str, Any] = {
        "armor_verdict": marks["armor_verdict"],
        "armor_status": FAIL_CLOSED_STATUS[marks["armor_verdict"]],
        "tool_events_withheld": True,
        "tool_return_ms": None,
        "guard_verdict_ms": ms("finalize_start_ns", "armor_verdict_ns"),
        "worst_case_armor_timeout_ms": ARMOR_WORST_CASE_MS,
        "worst_case_within_500ms": False,
        "eof_ms": ms("arrival_ns", "eof_ns"),
    }
    if "armor_preflight_start_ns" in marks:
        out["armor_preflight_ms"] = ms(
            "armor_preflight_start_ns", "armor_preflight_end_ns"
        )
    if "fabric_gate_start_ns" in marks:
        out["fabric_gate_ms"] = ms("fabric_gate_start_ns", "fabric_gate_end_ns")
    if "armor_inspect_start_ns" in marks:
        out["armor_inspect_ms"] = ms("armor_inspect_start_ns", "armor_inspect_end_ns")
    if "armor_inspect_end_ns" in marks:
        out["armor_verdict_ms"] = ms("armor_inspect_end_ns", "armor_verdict_ns")
    return out


def tool_return_budget_check(
    derived: Mapping[str, Any],
    phases: tuple[ToolReturnPhase, ...] = TOOL_RETURN_PHASES,
) -> dict[str, Any]:
    violations: dict[str, Any] = {}
    for phase in phases:
        key = phase.key + "_ms"
        if key not in derived:
            violations[key] = "missing"
            continue
        value = derived[key]
        if not isinstance(value, int) or value > phase.budget_ms:
            violations[key] = {"measured_ms": value, "budget_ms": phase.budget_ms}
    tool_return = derived.get("tool_return_ms")
    within = (
        isinstance(tool_return, int)
        and tool_return <= TOOL_RETURN_BUDGET_MS
        and not violations
    )
    return {
        "within_budget": within,
        "tool_return_ms": tool_return,
        "budget_ms": TOOL_RETURN_BUDGET_MS,
        "headroom_ms": (TOOL_RETURN_BUDGET_MS - tool_return)
        if isinstance(tool_return, int)
        else None,
        "violations": violations,
    }


def preflight_decision(trusted_plus_calls_tokens: int) -> dict[str, Any]:
    """Exact native-token preflight before FabricGate; fail closed over 2,048."""
    if not isinstance(trusted_plus_calls_tokens, int) or trusted_plus_calls_tokens < 0:
        raise ValueError("invalid token count")
    if trusted_plus_calls_tokens > ARMOR_PREFLIGHT_MAX_TOKENS:
        return {
            "allowed_to_fabric_gate": False,
            "verdict": "over_token_budget",
            "status": FAIL_CLOSED_STATUS["over_token_budget"],
            "tokens": trusted_plus_calls_tokens,
            "limit": ARMOR_PREFLIGHT_MAX_TOKENS,
        }
    return {
        "allowed_to_fabric_gate": True,
        "verdict": None,
        "status": None,
        "tokens": trusted_plus_calls_tokens,
        "limit": ARMOR_PREFLIGHT_MAX_TOKENS,
    }


def validate_tool_event_withholding(
    verdict: str, tool_events_emitted: bool, emit_ns: int | None
) -> None:
    """Tool events MUST stay withheld until an Allow verdict."""
    if verdict not in ALLOWED_VERDICTS:
        raise ValueError(f"invalid armor_verdict: {verdict!r}")
    if verdict == "allow":
        if not tool_events_emitted or emit_ns is None:
            raise ValueError("allow verdict requires tool_events_emit_ns")
        return
    if tool_events_emitted or emit_ns is not None:
        raise ValueError(f"tool events emitted under fail-closed verdict {verdict!r}")


def armor_failure_status(verdict: str) -> int | None:
    if verdict == "allow":
        return None
    if verdict not in FAIL_CLOSED_STATUS:
        raise ValueError(f"unknown fail-closed verdict: {verdict!r}")
    return FAIL_CLOSED_STATUS[verdict]


def worst_case_armor_report(verdict: str = "timed_out") -> dict[str, Any]:
    """Worst-case Armor timeout is fail-closed and reported separately."""
    status = armor_failure_status(verdict)
    if status is None:
        raise ValueError("worst-case timeout must be a fail-closed verdict")
    return {
        "verdict": verdict,
        "status": status,
        "armor_timeout_ms": ARMOR_TIMEOUT_MS,
        "cancel_grace_ms": ARMOR_CANCEL_GRACE_MS,
        "worst_case_ms": ARMOR_WORST_CASE_MS,
        "within_500ms_budget": ARMOR_WORST_CASE_MS <= TOOL_RETURN_BUDGET_MS,
        "fail_closed": True,
        "tool_events_emitted": False,
    }
