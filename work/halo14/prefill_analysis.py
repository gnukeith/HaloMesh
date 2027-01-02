"""Decoupled cold-prefill, KV-checkpoint quota, timeout, and tool-return analysis.

Baseline references are the frozen installed tree e8c43d42 (base db0143ab) plus
live-e8 224f1747 and the guard-04 overlay.  No controller20, cluster, or network
code is imported or executed here.

Sources:
- control-plane/src/prefix.rs:32-43,623-656,697-795
- control-plane/src/scheduler.rs:31,1140-1165
- control-plane/src/main.rs:379-410,446-450
- control-plane/src/http.rs:52-81,674-840,1094-1245,1884,2054-2059,2120-2200
- control-plane/src/ffi.rs:3233-3278,4293-4296,4606-4616
- control-plane/src/trace_sink.rs:28-52
- kernels/runtime/src/engine.cpp:2416-2453
- kernels/runtime/src/runtime_internal.hpp:441-454
- kernels/runtime/src/workspace.cpp:144
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from math import ceil
from typing import Any, Mapping

PAGE_TOKENS = 128
PAGE_PAYLOAD_BYTES = 113_920
RING_STATE_BYTES = 528 * 40 * 128
RING_ALIGNMENT_BYTES = 1_966
ACTIVE_WINDOW_RING_BYTES = RING_STATE_BYTES + RING_ALIGNMENT_BYTES
COMPRESSOR_STATE_BYTES = 24_576
CHECKPOINT_BYTES = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES
ACTIVE_SEQ_STATE_BYTES = ACTIVE_WINDOW_RING_BYTES + COMPRESSOR_STATE_BYTES
KV_PAGE_SLOTS_MAX = 37_701
KV_POOL_DEFAULT_BYTES = 4 * 1024**3
KV_POOL_CANDIDATE_BYTES = 1024**3
PREFIX_SLOTS = 128
PREFIX_BYTES_DSPINE2 = 3_137_536
PREFIX_STORAGE_BYTES = PREFIX_SLOTS * PREFIX_BYTES_DSPINE2
LADDER = (131_072, 262_144, 409_600)
MAX_CONTEXT_TOKENS = 1_048_576
DEFAULT_NODE_BUDGET_BYTES = 134_217_728_000
DEFAULT_BACKBONE_BYTES = 99_000_000_000
DEFAULT_DRAFTER_BYTES = 6_500_000_000
DEFAULT_BACKEND_TIMEOUT_SECS = 120
DEFAULT_STREAM_IDLE_TIMEOUT_SECS = 120
DEFAULT_STREAM_KEEPALIVE_SECS = 15
DEFAULT_COALESCE_TIMEOUT_SECS = 2
DEFAULT_ARMOR_TIMEOUT_MS = 2_000
DEFAULT_SOLO_PREFILL_CHUNK = 8_192
PREFILL_PINGPONG_MIN = 1_024
COLD_TARGET_SECONDS = 60.0
HISTORICAL_COLD_409K_SECONDS = (385.54067, 290.38391, 283.82221, 275_241.94 / 1_000, 376_290.7 / 1_000, 384_445.0 / 1_000)
HISTORICAL_WARM_409K_FIRST_MS = (330.65, 334.33, 352.82, 356.74, 335.96, 330.65)
HISTORICAL_CACHED_FOLLOWUP_409K_FIRST_MS = (432.63, 448.9, 493.52, 441.71, 480.37)
OBSERVED_INSTALLED_MEM_AVAILABLE = (3_326_046_208, 4_764_524_544, 4_884_660_224)
GTT_LIMIT_BYTES = 122 * 1024**3


@dataclass(frozen=True)
class QuotaPlan:
    target_tokens: int
    checkpointed_tokens: int
    tail_tokens: int
    full_pages: int
    page_payload_bytes: int
    page_bytes: int
    checkpoint_bytes: int
    active_lease_bytes: int
    peak_bytes: int
    user_quota_bytes: int
    kv_limit_bytes: int
    pool_bytes: int
    pool_pages: int
    pool_used_pages: int
    pool_used_bytes: int
    pool_remaining_after_checkpoint_bytes: int
    pool_remaining_after_lease_bytes: int
    checkpoint_fits_quota: bool
    fits_quota_with_lease: bool
    quota_deficit_bytes: int
    quota_deficit_with_lease_bytes: int
    minimum_user_quota_bytes: int
    fits_pool: bool
    prefix_slots_required: int
    prefix_storage_bytes: int
    fits_prefix_slots: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class TimeoutPlan:
    backend_timeout_secs: float
    stream_idle_timeout_secs: float
    stream_keepalive_secs: float
    required_seconds: float
    backend_configured_explicitly: bool
    backend_covers: bool
    stream_idle_covers: bool
    keepalive_below_client_socket_timeout: bool
    ready: bool

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class PrefillSchedule:
    target_tokens: int
    chunk_tokens: int
    chunks: int
    full_chunks: int
    tail_chunk_tokens: int
    microbatches: int
    pingpong_enabled: bool
    yoco_skip_available: bool
    target_seconds: float
    required_tok_per_s: float
    seconds_per_chunk_budget: float
    historical_stock_seconds: float
    three_x_seconds: float
    three_x_tok_per_s: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def quota_plan(
    target_tokens: int,
    *,
    kv_pool_bytes: int = KV_POOL_CANDIDATE_BYTES,
    node_budget_bytes: int | None = None,
    backbone_bytes: int = DEFAULT_BACKBONE_BYTES,
    drafter_bytes: int = DEFAULT_DRAFTER_BYTES,
    engram_used_bytes: int = 0,
    user_quota_bytes: int | None = None,
    max_context_tokens: int = MAX_CONTEXT_TOKENS,
) -> QuotaPlan:
    """Return exact gateway checkpoint quota and engine KV-pool accounting."""
    if not isinstance(target_tokens, int) or isinstance(target_tokens, bool):
        raise ValueError("target_tokens must be an int")
    if target_tokens <= 0 or target_tokens > max_context_tokens:
        raise ValueError("target_tokens outside context ceiling")
    if kv_pool_bytes <= 0 or backbone_bytes < 0 or drafter_bytes < 0:
        raise ValueError("invalid memory parameters")
    if node_budget_bytes is None:
        node_budget_bytes = (
            DEFAULT_NODE_BUDGET_BYTES
            if kv_pool_bytes == KV_POOL_DEFAULT_BYTES
            else candidate_diagnostic_node_budget(kv_pool_bytes)
        )
    if node_budget_bytes <= 0:
        raise ValueError("invalid memory parameters")
    if engram_used_bytes < 0:
        raise ValueError("invalid engram usage")
    if backbone_bytes + drafter_bytes + engram_used_bytes > node_budget_bytes:
        raise ValueError("weights exceed node budget")
    kv_limit = node_budget_bytes - backbone_bytes - drafter_bytes - engram_used_bytes
    quota = max(1, kv_limit // 4) if user_quota_bytes is None else user_quota_bytes
    if not isinstance(quota, int) or isinstance(quota, bool) or quota <= 0:
        raise ValueError("invalid user quota")

    full_pages = target_tokens // PAGE_TOKENS
    tail_tokens = target_tokens % PAGE_TOKENS
    checkpointed_tokens = full_pages * PAGE_TOKENS
    page_bytes = full_pages * PAGE_PAYLOAD_BYTES
    checkpoint_bytes = CHECKPOINT_BYTES + page_bytes
    peak_bytes = checkpoint_bytes + ACTIVE_SEQ_STATE_BYTES
    pool_pages = min(KV_PAGE_SLOTS_MAX, kv_pool_bytes // PAGE_PAYLOAD_BYTES)
    pool_used_pages = ceil(target_tokens / PAGE_TOKENS)
    pool_used_bytes = pool_used_pages * PAGE_PAYLOAD_BYTES
    pool_remaining_checkpoint = kv_limit - checkpoint_bytes
    pool_remaining_lease = kv_limit - peak_bytes
    return QuotaPlan(
        target_tokens=target_tokens,
        checkpointed_tokens=checkpointed_tokens,
        tail_tokens=tail_tokens,
        full_pages=full_pages,
        page_payload_bytes=PAGE_PAYLOAD_BYTES,
        page_bytes=page_bytes,
        checkpoint_bytes=checkpoint_bytes,
        active_lease_bytes=ACTIVE_SEQ_STATE_BYTES,
        peak_bytes=peak_bytes,
        user_quota_bytes=quota,
        kv_limit_bytes=kv_limit,
        pool_bytes=kv_pool_bytes,
        pool_pages=pool_pages,
        pool_used_pages=pool_used_pages,
        pool_used_bytes=pool_used_bytes,
        pool_remaining_after_checkpoint_bytes=pool_remaining_checkpoint,
        pool_remaining_after_lease_bytes=pool_remaining_lease,
        checkpoint_fits_quota=checkpoint_bytes <= quota,
        fits_quota_with_lease=peak_bytes <= quota,
        quota_deficit_bytes=max(0, checkpoint_bytes - quota),
        quota_deficit_with_lease_bytes=max(0, peak_bytes - quota),
        minimum_user_quota_bytes=peak_bytes,
        fits_pool=peak_bytes <= kv_limit and pool_used_pages <= pool_pages,
        prefix_slots_required=1,
        prefix_storage_bytes=PREFIX_STORAGE_BYTES,
        fits_prefix_slots=1 <= PREFIX_SLOTS,
    )


def candidate_diagnostic_node_budget(pool_bytes: int = KV_POOL_CANDIDATE_BYTES) -> int:
    """unit.py:99 sets node budget to backbone + drafter + pool pages for cohort20."""
    pages = min(KV_PAGE_SLOTS_MAX, pool_bytes // PAGE_PAYLOAD_BYTES)
    return DEFAULT_BACKBONE_BYTES + DEFAULT_DRAFTER_BYTES + pages * PAGE_PAYLOAD_BYTES


def installed_kv_limit(
    node_budget_bytes: int = DEFAULT_NODE_BUDGET_BYTES,
    backbone_bytes: int = DEFAULT_BACKBONE_BYTES,
    drafter_bytes: int = DEFAULT_DRAFTER_BYTES,
    engram_used_bytes: int = 0,
) -> int:
    """main.rs:379-410 / prefix.rs:170-175; gateway never reserves engram hot."""
    if backbone_bytes + drafter_bytes + engram_used_bytes > node_budget_bytes:
        raise ValueError("weights exceed node budget")
    return node_budget_bytes - backbone_bytes - drafter_bytes - engram_used_bytes


def effective_timeouts(
    env: Mapping[str, str] | None = None,
) -> tuple[float, float, float, bool]:
    """Replicate main.rs:446-450 and http.rs:73-81 timeout defaults."""
    env = {} if env is None else env
    backend = float(DEFAULT_BACKEND_TIMEOUT_SECS)
    idle = float(DEFAULT_STREAM_IDLE_TIMEOUT_SECS)
    keepalive = float(DEFAULT_STREAM_KEEPALIVE_SECS)
    raw = env.get("HALOMESH_BACKEND_TIMEOUT_SECS")
    explicit = raw is not None
    if raw is not None:
        if not isinstance(raw, str):
            raise ValueError("HALOMESH_BACKEND_TIMEOUT_SECS must be a positive integer")
        try:
            secs = int(raw.strip())
        except ValueError as exc:
            raise ValueError("HALOMESH_BACKEND_TIMEOUT_SECS must be a positive integer") from exc
        if secs <= 0:
            raise ValueError("HALOMESH_BACKEND_TIMEOUT_SECS must be a positive integer")
        backend = float(secs)
        idle = max(idle, backend)
    return backend, idle, keepalive, explicit


def timeout_plan(
    env: Mapping[str, str] | None,
    required_seconds: float,
    *,
    client_socket_timeout_secs: float = 40.0,
    streaming: bool = True,
    require_explicit_config: bool = True,
) -> TimeoutPlan:
    """Check server timeouts against a cold-prefill duration requirement."""
    if required_seconds <= 0:
        raise ValueError("required_seconds must be positive")
    backend, idle, keepalive, explicit = effective_timeouts(env)
    backend_covers = backend > required_seconds
    idle_covers = idle > required_seconds
    keepalive_ok = (keepalive < client_socket_timeout_secs) if streaming else True
    ready = (
        backend_covers
        and idle_covers
        and keepalive_ok
        and (explicit or not require_explicit_config)
    )
    return TimeoutPlan(
        backend_timeout_secs=backend,
        stream_idle_timeout_secs=idle,
        stream_keepalive_secs=keepalive,
        required_seconds=required_seconds,
        backend_configured_explicitly=explicit,
        backend_covers=backend_covers,
        stream_idle_covers=idle_covers,
        keepalive_below_client_socket_timeout=keepalive_ok,
        ready=ready,
    )


def assert_cold_timeout_config(
    env: Mapping[str, str] | None,
    required_seconds: float,
    *,
    streaming: bool = True,
) -> TimeoutPlan:
    plan = timeout_plan(env, required_seconds, streaming=streaming, require_explicit_config=True)
    if not plan.ready:
        raise ValueError(
            "cold run timeout configuration is not verified: "
            f"backend={plan.backend_timeout_secs}s idle={plan.stream_idle_timeout_secs}s "
            f"required>{required_seconds}s explicit={plan.backend_configured_explicitly}"
        )
    return plan


def prefill_schedule(
    target_tokens: int,
    *,
    chunk_tokens: int = DEFAULT_SOLO_PREFILL_CHUNK,
    pingpong: bool = True,
    pingpong_min: int = PREFILL_PINGPONG_MIN,
    solo: bool = True,
    yoco_skip: bool = True,
    target_seconds: float = COLD_TARGET_SECONDS,
    historical_stock_seconds: float = HISTORICAL_COLD_409K_SECONDS[0],
) -> PrefillSchedule:
    if target_tokens <= 0 or chunk_tokens <= 0 or target_seconds <= 0:
        raise ValueError("invalid schedule parameters")
    if historical_stock_seconds <= 0:
        raise ValueError("invalid historical baseline")
    chunks = ceil(target_tokens / chunk_tokens)
    full_chunks = target_tokens // chunk_tokens
    tail = target_tokens % chunk_tokens
    effective_chunk = min(chunk_tokens, target_tokens)
    pingpong_used = bool(pingpong and solo and effective_chunk >= pingpong_min)
    microbatches = chunks * (2 if pingpong_used else 1)
    three_x = historical_stock_seconds / 3.0
    return PrefillSchedule(
        target_tokens=target_tokens,
        chunk_tokens=chunk_tokens,
        chunks=chunks,
        full_chunks=full_chunks,
        tail_chunk_tokens=tail,
        microbatches=microbatches,
        pingpong_enabled=pingpong_used,
        yoco_skip_available=bool(yoco_skip and solo and tail == 0),
        target_seconds=target_seconds,
        required_tok_per_s=target_tokens / target_seconds,
        seconds_per_chunk_budget=target_seconds / chunks,
        historical_stock_seconds=historical_stock_seconds,
        three_x_seconds=three_x,
        three_x_tok_per_s=target_tokens / three_x,
    )


TRACK_B_BASE_FIELDS: tuple[str, ...] = (
    "arrival_ns",
    "enqueued_ns",
    "first_scheduled_ns",
    "first_token_ns",
    "done_ns",
    "eof_ns",
)

TRACK_C_HOOK_SPEC: tuple[dict[str, str], ...] = (
    {
        "hook": "prefix_verify_start_ns",
        "where": "http.rs:1201 before prefix cache branch",
        "measures": "Start of gateway prefix claim/software lookup; occurs before enqueued_ns.",
    },
    {
        "hook": "prefix_verify_end_ns",
        "where": "http.rs:1241 after prefix outcome",
        "measures": "End of gateway prefix lookup/coalesce decision.",
    },
    {
        "hook": "prefix_attach_start_ns",
        "where": "ffi.rs:3246/3260 before hm_engine_attach_prefix_ex",
        "measures": "Start of live engine prefix attach/divergence scan in worker.",
    },
    {
        "hook": "prefix_attach_end_ns",
        "where": "ffi.rs:3288-3301 after attach_prefix_ex returns",
        "measures": "End of live attach; exposes O(N) token validation/find_prefix/divergence cost.",
    },
    {
        "hook": "checkpoint_publish_start_ns",
        "where": "http.rs:1287/1513 before publish_checkpoint in on_complete",
        "measures": "Start of completion-path software checkpoint publication after decode tokens.",
    },
    {
        "hook": "checkpoint_publish_end_ns",
        "where": "http.rs:1296/1522 after publish_checkpoint returns",
        "measures": "End of checkpoint publication; exposes prefix.rs:745-792 3200-page preflight/copy under cache lock.",
    },
    {
        "hook": "finalize_start_ns",
        "where": "http.rs:1949 SseState::finalize entry",
        "measures": "Start of drain/parser finish/validate_parsed_calls before Armor.",
    },
    {
        "hook": "armor_preflight_start_ns",
        "where": "http.rs:691 before armor.preflight_tool_calls",
        "measures": "Start of exact <=2,048 packed d1-2B token preflight plus ambiguous-history check.",
    },
    {
        "hook": "armor_preflight_end_ns",
        "where": "http.rs:691 after preflight_tool_calls returns",
        "measures": "End of preflight; must remain before FabricGate.",
    },
    {
        "hook": "fabric_gate_start_ns",
        "where": "http.rs:698 before acquire_burst_until",
        "measures": "Start of decode-drain / burst acquisition.",
    },
    {
        "hook": "fabric_gate_end_ns",
        "where": "http.rs:698 after acquire_burst_until returns",
        "measures": "End of fabric gate wait; new decodes are blocked while held.",
    },
    {
        "hook": "armor_inspect_start_ns",
        "where": "http.rs:706 before inspect_tool_calls_cancellable",
        "measures": "Start of d1-2B BF16 CPU Tool Armor inspection.",
    },
    {
        "hook": "armor_inspect_end_ns",
        "where": "http.rs:706 after inspect_tool_calls_cancellable returns",
        "measures": "End of Armor inspection.",
    },
    {
        "hook": "armor_verdict_ns",
        "where": "http.rs:792-840 armor_gate decision mapping; http.rs:2021 return",
        "measures": "Time the fail-closed Armor verdict is known; tool events are still withheld.",
    },
    {
        "hook": "armor_verdict",
        "where": "same as armor_verdict_ns",
        "measures": "Verdict/failure value (Allow only when armor_final_decision==1).",
    },
    {
        "hook": "tool_events_emit_ns",
        "where": "http.rs:2029-2032 after verdict emits pending_tool_events",
        "measures": "Guarded tool-return end: buffered tool events emitted only after Allow.",
    },
    {
        "hook": "first_visible_ns",
        "where": "first visible SSE content/tool delta (not role chunk/keepalive); http.rs:1765,1883,2029",
        "measures": "First visible output, recorded separately from engine first_token_ns.",
    },
)

TRACK_C_HOOK_FIELDS: tuple[str, ...] = tuple(item["hook"] for item in TRACK_C_HOOK_SPEC)
TRACK_C_TIMESTAMP_HOOKS: tuple[str, ...] = tuple(
    item["hook"] for item in TRACK_C_HOOK_SPEC if item["hook"].endswith("_ns")
)
REQUIRED_TRACE_SINK_FIELDS: tuple[str, ...] = TRACK_B_BASE_FIELDS + TRACK_C_HOOK_FIELDS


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
        "http.rs:1094-1151,1201",
        False,
        "Auth before body; 16 MiB cap; prompt/tokenize/digest; remove trace_capture second JSON parse/clone and require incremental session token cache at 409.6k.",
    ),
    ToolReturnPhase(
        "prefix_verify",
        5.0,
        "prefix_verify_end_ns - prefix_verify_start_ns",
        "http.rs:513-545,1201-1241",
        False,
        "Gateway prefix claim/software acquire_hit; live path skips coalescer; no 2 s coalesce wait on tool return.",
    ),
    ToolReturnPhase(
        "enqueue_dispatch",
        5.0,
        "enqueued_ns - prefix_verify_end_ns",
        "http.rs:1309/1539 submit_async_with_prefix_hints",
        False,
        "Gateway submit/dispatch to scheduler queue; HALO-18 owns enqueued_ns.",
    ),
    ToolReturnPhase(
        "queue_wait",
        5.0,
        "first_scheduled_ns - enqueued_ns",
        "ffi.rs worker admit_pending",
        False,
        "Queue wait before worker scheduling; HALO-18 owns first_scheduled_ns.",
    ),
    ToolReturnPhase(
        "prefix_attach",
        10.0,
        "prefix_attach_end_ns - prefix_attach_start_ns",
        "ffi.rs:3246-3301; engine.cpp:2416-2453",
        False,
        "Live engine attach validates all tokens, find_prefix, divergence O(N); budget requires cached/parked-session fast path.",
    ),
    ToolReturnPhase(
        "delta_prefill",
        100.0,
        "first_token_ns - max(first_scheduled_ns, prefix_attach_end_ns)",
        "ffi.rs worker admit; engine prefill step",
        False,
        "Prefill delta for new tool-result tokens plus first-token step; excludes queue and attach; cold-prefill elapsed uses this same delta.",
    ),
    ToolReturnPhase(
        "decode_generation_to_checkpoint",
        100.0,
        "checkpoint_publish_start_ns - first_token_ns",
        "engine decode steps; SseState consume_slot; on_complete before publish_checkpoint",
        False,
        "Short tool-call generation plus stream detok/parser/tool-event buffering; assumes <=~8-10 output tokens at >=80-100 tok/s; measure completion tokens and fail budget if longer.",
    ),
    ToolReturnPhase(
        "checkpoint_publish",
        5.0,
        "checkpoint_publish_end_ns - checkpoint_publish_start_ns",
        "http.rs:559-593,1284-1304,1510-1534; prefix.rs:710-795",
        False,
        "Synchronous publish_checkpoint before tx.send/ring.finish; 409.6k page preflight copies 3200 blocks even if quota later rejects; move off critical path or skip for live engine cache.",
    ),
    ToolReturnPhase(
        "finalize_validate",
        5.0,
        "armor_preflight_start_ns - finalize_start_ns",
        "http.rs:1949-2008",
        True,
        "Drain/parser finish/validate_parsed_calls; tool-call events remain buffered in pending_tool_events.",
    ),
    ToolReturnPhase(
        "armor_preflight",
        10.0,
        "armor_preflight_end_ns - armor_preflight_start_ns",
        "http.rs:691,792-840",
        True,
        "Exact <=2,048 packed d1-2B token preflight plus ambiguous-history check; must run before FabricGate.",
    ),
    ToolReturnPhase(
        "fabric_gate",
        40.0,
        "fabric_gate_end_ns - fabric_gate_start_ns",
        "http.rs:698; ffi.rs FabricGate::acquire_burst_until",
        True,
        "Waits decode_active==0 and blocks new decodes; one decode step plus 5 ms poll.",
    ),
    ToolReturnPhase(
        "armor_inspect",
        150.0,
        "armor_inspect_end_ns - armor_inspect_start_ns",
        "http.rs:706; ffi.rs:5207-5300; ARMOR_THREADS=14, ARMOR_TIMEOUT_MS=2000",
        True,
        "d1-2B BF16 CPU inspection; 150 ms typical allocation, timeout remains 2 s + 100 ms grace and fails closed.",
    ),
    ToolReturnPhase(
        "armor_verdict",
        5.0,
        "armor_verdict_ns - armor_inspect_end_ns",
        "http.rs:792-840,2021-2025",
        True,
        "Fail-closed verdict mapping and guard drop; tool events still withheld.",
    ),
    ToolReturnPhase(
        "tool_events_emit",
        10.0,
        "tool_events_emit_ns - armor_verdict_ns",
        "http.rs:2029-2032",
        True,
        "Emit buffered tool events only after Armor Allow; guarded tool-return end.",
    ),
    ToolReturnPhase(
        "done_eof",
        5.0,
        "eof_ns - tool_events_emit_ns",
        "http.rs:2033-2053; HALO-18 done_ns/eof_ns",
        False,
        "Finish chunk/usage/[DONE]/flush and stream close; HALO-18 owns done_ns/eof_ns.",
    ),
)

TOOL_RETURN_BUDGET_MS = 500.0


def tool_return_budget(phases: tuple[ToolReturnPhase, ...] = TOOL_RETURN_PHASES) -> dict[str, Any]:
    keys = [phase.key for phase in phases]
    if len(keys) != len(set(keys)):
        raise ValueError("duplicate phase key")
    if any(phase.budget_ms <= 0 for phase in phases):
        raise ValueError("phase budgets must be positive")
    required = {
        "gateway_prep",
        "prefix_verify",
        "enqueue_dispatch",
        "queue_wait",
        "prefix_attach",
        "delta_prefill",
        "decode_generation_to_checkpoint",
        "checkpoint_publish",
        "finalize_validate",
        "armor_preflight",
        "fabric_gate",
        "armor_inspect",
        "armor_verdict",
        "tool_events_emit",
        "done_eof",
    }
    missing = sorted(required - set(keys))
    if missing:
        raise ValueError(f"tool-return phases missing: {missing}")
    total = sum(phase.budget_ms for phase in phases)
    guard_phases = [phase.key for phase in phases if phase.guard_required]
    return {
        "phases": [phase.to_dict() for phase in phases],
        "total_ms": total,
        "headroom_ms": TOOL_RETURN_BUDGET_MS - total,
        "within_budget": total <= TOOL_RETURN_BUDGET_MS,
        "guard_phases": guard_phases,
        "armor_fail_closed": True,
        "tool_events_withheld_until_verdict": True,
        "worst_case_armor_timeout_ms": DEFAULT_ARMOR_TIMEOUT_MS + 100,
        "base_fields_owner": "HALO-18 Track B Wave-2a",
        "hook_fields": list(TRACK_C_HOOK_FIELDS),
        "note": "Budget is a typical streaming-path allocation in HALO-18 monotonic-ns fields plus Track C hook points; Armor worst-case 2 s timeout + 100 ms grace is not bounded by 500 ms and must be reported separately.",
    }


def derive_phase_timings(marks: Mapping[str, Any]) -> dict[str, Any]:
    """Derive cold-prefill, queue, guard, first-visible, and tool-return timings."""
    required = set(TRACK_B_BASE_FIELDS) | set(TRACK_C_TIMESTAMP_HOOKS) | {"armor_verdict"}
    missing = sorted(required - set(marks))
    if missing:
        raise ValueError(f"missing phase marks: {missing}")
    for name in sorted(required - {"armor_verdict"}):
        value = marks[name]
        if not isinstance(value, int) or isinstance(value, bool) or value < 0:
            raise ValueError(f"invalid phase mark {name}")
    if not isinstance(marks["armor_verdict"], (str, int)) or marks["armor_verdict"] == "":
        raise ValueError("invalid armor_verdict")

    def check_order(earlier: str, later: str) -> None:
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
        ("finalize_start_ns", "armor_preflight_start_ns"),
        ("armor_preflight_start_ns", "armor_preflight_end_ns"),
        ("armor_preflight_end_ns", "fabric_gate_start_ns"),
        ("fabric_gate_start_ns", "fabric_gate_end_ns"),
        ("fabric_gate_end_ns", "armor_inspect_start_ns"),
        ("armor_inspect_start_ns", "armor_inspect_end_ns"),
        ("armor_inspect_end_ns", "armor_verdict_ns"),
        ("armor_verdict_ns", "tool_events_emit_ns"),
        ("tool_events_emit_ns", "done_ns"),
        ("done_ns", "eof_ns"),
        ("first_token_ns", "first_visible_ns"),
        ("first_visible_ns", "eof_ns"),
    ):
        check_order(earlier, later)

    def ms(earlier: str, later: str) -> int:
        return (marks[later] - marks[earlier]) // 1_000_000

    delta_prefill = (marks["first_token_ns"] - max(marks["first_scheduled_ns"], marks["prefix_attach_end_ns"])) // 1_000_000
    return {
        "gateway_prep_ms": ms("arrival_ns", "prefix_verify_start_ns"),
        "prefix_verify_ms": ms("prefix_verify_start_ns", "prefix_verify_end_ns"),
        "enqueue_dispatch_ms": ms("prefix_verify_end_ns", "enqueued_ns"),
        "queue_wait_ms": ms("enqueued_ns", "first_scheduled_ns"),
        "prefix_attach_ms": ms("prefix_attach_start_ns", "prefix_attach_end_ns"),
        "delta_prefill_ms": delta_prefill,
        "cold_prefill_ms": delta_prefill,
        "decode_generation_to_checkpoint_ms": ms("first_token_ns", "checkpoint_publish_start_ns"),
        "checkpoint_publish_ms": ms("checkpoint_publish_start_ns", "checkpoint_publish_end_ns"),
        "finalize_validate_ms": ms("finalize_start_ns", "armor_preflight_start_ns"),
        "armor_preflight_ms": ms("armor_preflight_start_ns", "armor_preflight_end_ns"),
        "fabric_gate_ms": ms("fabric_gate_start_ns", "fabric_gate_end_ns"),
        "armor_inspect_ms": ms("armor_inspect_start_ns", "armor_inspect_end_ns"),
        "armor_verdict_ms": ms("armor_inspect_end_ns", "armor_verdict_ns"),
        "tool_events_emit_ms": ms("armor_verdict_ns", "tool_events_emit_ns"),
        "done_eof_ms": ms("tool_events_emit_ns", "eof_ns"),
        "first_visible_ms": ms("arrival_ns", "first_visible_ns"),
        "done_ms": ms("arrival_ns", "done_ns"),
        "eof_ms": ms("arrival_ns", "eof_ns"),
        "tool_return_ms": ms("arrival_ns", "tool_events_emit_ns"),
        "guard_verdict_ms": ms("finalize_start_ns", "armor_verdict_ns"),
        "armor_verdict": marks["armor_verdict"],
    }


def tool_return_budget_check(
    derived: Mapping[str, Any],
    phases: tuple[ToolReturnPhase, ...] = TOOL_RETURN_PHASES,
) -> dict[str, Any]:
    violations = {}
    for phase in phases:
        key = phase.key + "_ms"
        if key not in derived:
            violations[key] = "missing"
            continue
        value = derived[key]
        if not isinstance(value, int) or value > phase.budget_ms:
            violations[key] = {"measured_ms": value, "budget_ms": phase.budget_ms}
    tool_return = derived.get("tool_return_ms")
    within = isinstance(tool_return, int) and tool_return <= TOOL_RETURN_BUDGET_MS and not violations
    return {
        "within_budget": within,
        "tool_return_ms": tool_return,
        "budget_ms": TOOL_RETURN_BUDGET_MS,
        "violations": violations,
    }


def rank_memory_ledger(kv_pool_bytes: int = KV_POOL_CANDIDATE_BYTES) -> list[dict[str, Any]]:
    """Per-rank GTT ledger from workspace/weight/vision/DSpine2/Engram analysis."""
    if kv_pool_bytes not in (KV_POOL_CANDIDATE_BYTES, KV_POOL_DEFAULT_BYTES):
        raise ValueError("only 1 GiB candidate and 4 GiB installed pools are modeled")
    pool_pages = min(KV_PAGE_SLOTS_MAX, kv_pool_bytes // PAGE_PAYLOAD_BYTES)
    pages_bytes = pool_pages * PAGE_PAYLOAD_BYTES
    installed = kv_pool_bytes == KV_POOL_DEFAULT_BYTES
    rows = [
        {
            "rank": 0,
            "weights_aligned": 103_356_039_168,
            "vision_steady": 1_557_708_800,
            "dspine2_caches": 1_041_039_360,
            "workspace_total": 9_522_492_836 if installed else 6_301_290_916,
            "engram_actual": 8_827_296_064,
            "observed_installed_mem_available": OBSERVED_INSTALLED_MEM_AVAILABLE[0],
        },
        {
            "rank": 1,
            "weights_aligned": 103_360_233_472,
            "vision_steady": 30_720,
            "dspine2_caches": 1_023_508_480,
            "workspace_total": 9_522_478_500 if installed else 6_301_276_580,
            "engram_actual": 9_252_285_120,
            "observed_installed_mem_available": OBSERVED_INSTALLED_MEM_AVAILABLE[1],
        },
        {
            "rank": 2,
            "weights_aligned": 103_358_136_320,
            "vision_steady": 30_720,
            "dspine2_caches": 1_023_508_480,
            "workspace_total": 9_522_478_500 if installed else 6_301_276_580,
            "engram_actual": 9_252_302_016,
            "observed_installed_mem_available": OBSERVED_INSTALLED_MEM_AVAILABLE[2],
        },
    ]
    for row in rows:
        total = (
            row["weights_aligned"]
            + row["vision_steady"]
            + row["dspine2_caches"]
            + row["workspace_total"]
            + row["engram_actual"]
        )
        row["total_bytes"] = total
        row["headroom_to_122gib_bytes"] = GTT_LIMIT_BYTES - total
        row["headroom_gib"] = row["headroom_to_122gib_bytes"] / 1024**3
        row["predicted_available_gib"] = (
            row["observed_installed_mem_available"] + (KV_POOL_DEFAULT_BYTES - kv_pool_bytes)
        ) / 1024**3
        row["pool_pages"] = pool_pages
        row["pool_pages_bytes"] = pages_bytes
        row["os_reserve_ok"] = row["headroom_gib"] >= 3.0 and row["predicted_available_gib"] >= 3.0
    return rows


def optimization_ranking() -> list[dict[str, Any]]:
    return [
        {
            "rank": 1,
            "area": "compute/RDMA overlap and collective scheduling",
            "mechanism": "Tune dual-lane pingpong chunks and overlap OutputReduction/RDMA with next GEMM; remove host waits in collectives.cpp/forward.cpp while keeping arithmetic order exact.",
            "evidence": "Installed PREFILL_PINGPONG=1, PINGPONG_MIN=1024, SOLO_PREFILL_CHUNK=8192 (50 chunks at 409.6k); kRdmaMaxPayload 80 MiB and 5,242,880-float reduce chunks; OutputReduction worker Posted/Async paths.",
            "expected": "Primary path to close 385.5 s historical -> <60 s (6,826.67 tok/s; 1.2 s/chunk; 0.6 s/microbatch) and >=3x (128.51 s; 3,187 tok/s); must be phase-measured before claiming a percentage.",
            "lossless": "Same kernels/accumulation order; only scheduling/overlap changes; parity must be proven token-exact.",
        },
        {
            "rank": 2,
            "area": "Engram reads and tiering",
            "mechanism": "Optimize async layer 1/14 NVMe prefetch overlap and tier0 pin/tier1 sizing; rank0 8.5 GiB hot budget pins 8.704 GB family2 leaving only 200,718 tier1 rows/layer, while ranks1/2 get 899,978/899,876.",
            "evidence": "forward.cpp EngramPrefetch; kEngramLandingBytes=71,303,168; kEngramChunkRows=256; ENGRAM_HOT_BYTES rank0 9,126,805,504, ranks1/2 9,663,676,416.",
            "expected": "Reduces layer 1/14 stalls behind embedding/layer0; high leverage for cold 409.6k because every token touches both Engram layers.",
            "lossless": "Preserve exact rows/weights and FP8 GEMM/accumulation; placement/prefetch only.",
        },
        {
            "rank": 3,
            "area": "Prefix/checkpoint quota and long-context attach",
            "mechanism": "Declare verified controller quota (>=370,003,804 B, recommend 512 MiB), move completion-path publish_checkpoint off the response critical path (or skip software checkpoint when live engine cache owns pages), and add incremental session token/prefix cache to avoid O(N) retokenization and full attach/divergence scans on tool return.",
            "evidence": "409.6k checkpoint 367,273,902 B + 2,729,902 B lease; candidate 1 GiB/256 MiB quota deficit 98,849,902 B (101,579,804 B with lease); publish_checkpoint runs before tx.send/ring.finish (http.rs:1284-1304,1510-1534) and preflights 3200 page blocks under cache lock before quota check (prefix.rs:745-792); engine attach_prefix_ex validates/scans all tokens; historical cached_followup first event 432-493 ms with tool_call=false.",
            "expected": "Unblocks 409.6k checkpoint/tool return and protects <500 ms guarded tool-return budget; not a raw cold-prefill speedup.",
            "lossless": "Exact token/page/prefix validation and Armor guard remain; cache only avoids repeated work.",
        },
        {
            "rank": 4,
            "area": "Chunk scheduling and YOCO eligibility",
            "mechanism": "Keep solo full chunks eligible for YOCO skip and pingpong; tune SOLO_PREFILL_CHUNK/PINGPONG_MIN without entering mixed-batch path.",
            "evidence": "forward.cpp target_layers split_prefill requires pingpong && rows>=256 && rows>=pingpong_min && single prefill seq && no images && !spec_verify && all rows kind0; installed chunk 8192, pingpong_min 1024.",
            "expected": "Avoids losing YOCO skip/pingpong on partial or mixed chunks; secondary to overlap but cheap to verify.",
            "lossless": "Scheduling only; exact token parity required.",
        },
        {
            "rank": 5,
            "area": "Phase instrumentation before optimization claims",
            "mechanism": "Attach Track C hook points on top of HALO-18 Track B Wave-2a monotonic-ns base fields (arrival_ns, enqueued_ns, first_scheduled_ns, first_token_ns, done_ns, eof_ns) without competing gateway timestamp edits; separate cold-prefill elapsed from tool-return and first-visible timings.",
            "evidence": "ttft_ms starts at handler entry http.rs:1094 and ends at first emit; trace_sink.rs:28-52 has only ttft_ms and no enqueue timestamp; HALO-18 owns base fields; Track C hooks are prefix_verify/attach, checkpoint_publish, finalize, armor_preflight, fabric_gate, armor_inspect, armor_verdict, tool_events_emit, first_visible.",
            "expected": "Enables attribution of queue vs prefill vs Armor; required for P5 proof and avoids false claims.",
            "lossless": "Observability only; keep off hot path/non-blocking trace queue.",
        },
    ]


def ladder_plan(
    *,
    env: Mapping[str, str] | None = None,
    pool_bytes: int = KV_POOL_CANDIDATE_BYTES,
    user_quota_bytes: int | None = None,
    installed_options: bool = False,
) -> list[dict[str, Any]]:
    """Plan all ladder rungs with exact quota, timeout, and prefill targets."""
    if installed_options:
        node_budget = DEFAULT_NODE_BUDGET_BYTES
        quota = installed_kv_limit(node_budget) // 4 if user_quota_bytes is None else user_quota_bytes
        pool = KV_POOL_DEFAULT_BYTES if pool_bytes == KV_POOL_CANDIDATE_BYTES else pool_bytes
    else:
        pool = pool_bytes
        node_budget = candidate_diagnostic_node_budget(pool)
        quota = user_quota_bytes
    rows = []
    for target in LADDER:
        q = quota_plan(
            target,
            kv_pool_bytes=pool,
            node_budget_bytes=node_budget,
            user_quota_bytes=quota,
        )
        required_seconds = max(COLD_TARGET_SECONDS, HISTORICAL_COLD_409K_SECONDS[0] / 3.0)
        if target != 409_600:
            required_seconds = COLD_TARGET_SECONDS
        tp = timeout_plan(env, required_seconds, require_explicit_config=True)
        schedule = prefill_schedule(target)
        rows.append(
            {
                "target_tokens": target,
                "quota": q.to_dict(),
                "timeout": tp.to_dict(),
                "schedule": schedule.to_dict(),
            }
        )
    return rows
