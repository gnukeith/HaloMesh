#!/usr/bin/env python3
"""D57 synthetic admission, occupancy, draft-budget and rollback model.

Inputs are pinned to review/reference-wave8 (control-plane ffi.rs SHA256
f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b plus the
archived runtime source), review/d46-residency and review/J69-review.md.
No engine, service, GPU, network, tokenizer, model, or target machine is used.
Only source-derived integer/float arithmetic is performed.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import ceil

GIB = 1 << 30
MIB = 1 << 20

PAGE_TOKENS = 128
PAGE_TABLE_STRIDE = 8192
CONTEXT_MAX = 1_048_576
PROMPT = 409_600
MAX_TOKENS = 8_192
KV_PAGE_BYTES = 113_920
KV_PAGE_SLOTS = 37_701
ACTIVE_SEQ_STATE_BYTES = 2_729_902
CHECKPOINT_BYTES = ACTIVE_SEQ_STATE_BYTES

SPEC_MAX_DRAFTS = 512
SPEC_MAX_ROWS = 513
SPEC_BATCH_ROWS = 576
MAX_DRAFT_BLOCK = 8
DSPINE2_K_DEFAULT = 8
DSPINE2_HYBRID_MAX_ROWS = 16
DSPINE2_HYBRID_MAX_DRAFTS = 15
FLOOR = 400
WINDOW_US = 10_000_000
MIXED_GAP_US = 250_000
MIXED_FIXED_US = 2_000
MIXED_HARD_MIN = 16
DEFAULT_DECODE_STEP_US = 70_400
DEFAULT_PREFILL_US_PER_TOK = 1_390
MIN_PREFILL_US_PER_TOK = 10
DEFAULT_STEP_BUDGET_US = 120_000
WAVE8_STEP_BUDGET_US = 250_000
SHORT_PREFILL = 1_024
COLD_PREFILL = 409_600
LIVE_PREFIX_GRANULARITY = 128
LIVE_PREFIX_MIN_TOKENS = 129

ENGRAM_ROW_BYTES = 272
ENGRAM_TIER1_BYTES_PER_ROW = 384
ENGRAM_TIER1_CAP = 10_000_000
ENGRAM_RESERVE = 256 * MIB
MAX_PARKED_SESSIONS_DEFAULT = 128
PREFIX_SLOTS = 128
SCHEDULER_MAX_SEQS = 256
HM_STEP_MAX_SLOTS = 256
DEFAULT_MAX_BATCH_SEQS = 64
HTTP_MAX_TOKENS_LIMIT = 384_000
HTTP_DEFAULT_MAX_TOKENS = 32_768


@dataclass(frozen=True)
class Wave8:
    """Wave-8 deployment knobs named by the study brief."""

    kv_pool_bytes: int = 4 * GIB
    node_budget_bytes: int = 134_217_728_000
    backbone_bytes: int = 99_000_000_000
    drafter_bytes: int = 6_500_000_000
    gateway_engram_hot_bytes: int = 8_053_063_680  # 7.5 GiB
    worker_engram_hot_bytes: int = 8_589_934_592  # 8 GiB
    hip_graphs: bool = True
    dspine2_batch_save: bool = True
    adaptive_mixed_all: bool = True
    spec_enabled: bool = True
    batch_spec_adaptive: bool = True
    spec_max_active: int = 8
    spec_multi_k: int = 3
    dspine2_k: int = DSPINE2_K_DEFAULT
    cp_suffix_max_k: int = 512  # D46 primary; source default is 128
    runtime_suffix_max_k: int = 512
    mixed_prefill_min: int = 128
    mixed_prefill_max: int = 512
    step_budget_ms: int = 250
    solo_prefill_chunk: int = 8_192
    max_context_tokens: int = CONTEXT_MAX
    max_batch_seqs: int = DEFAULT_MAX_BATCH_SEQS
    study_histories: int = 8


WAVE8 = Wave8()


def ceil_div(a: int, b: int) -> int:
    return (a + b - 1) // b


def pad256(n: int) -> int:
    return (n + 255) // 256 * 256


def logical_kv_accounting(cfg: Wave8 = WAVE8) -> dict:
    """Main.rs builds MemoryBudget(node, backbone, drafter); Engram is not reserved."""
    base = cfg.node_budget_bytes - cfg.backbone_bytes - cfg.drafter_bytes
    physical_usable = min(KV_PAGE_SLOTS, cfg.kv_pool_bytes // KV_PAGE_BYTES)
    physical_allocated = (physical_usable + int(cfg.hip_graphs)) * KV_PAGE_BYTES
    if_reserved = base - cfg.gateway_engram_hot_bytes
    return {
        "kv_limit_bytes": base,
        "user_quota_bytes": base // 4,
        "gateway_engram_reserved_actual": 0,
        "kv_limit_if_gateway_reserved_engram_bytes": if_reserved,
        "user_quota_if_gateway_reserved_engram_bytes": if_reserved // 4,
        "physical_usable_pages": physical_usable,
        "physical_usable_bytes": physical_usable * KV_PAGE_BYTES,
        "physical_allocated_bytes_including_guard": physical_allocated,
        "physical_allocation_above_4gib_bytes": physical_allocated - cfg.kv_pool_bytes,
        "physical_2mib_bo_projection_mib": ceil_div(physical_allocated, 2 * MIB) * 2,
        "kv_refcount_and_freelist_bytes": 2 * physical_usable * 4,
    }


def engram_layout_estimate(rows: int = ENGRAM_TIER1_CAP) -> int:
    """Exact LP64 S3-FIFO layout estimate, two Engram layers (D46, source-derived)."""
    ghost = max(1, rows // 4)
    map_entries = 1
    while map_entries < rows * 2 + 8:
        map_entries <<= 1
    ghost_map = 1
    while ghost_map < ghost * 2 + 8:
        ghost_map <<= 1
    per_layer = (rows * 296 + rows * 4 + map_entries * 16
                 + ghost * 24 + ghost * 4 + ghost_map * 16)
    return 2 * per_layer


def engram_occupancy(cfg: Wave8 = WAVE8) -> dict:
    def tier1(hot: int) -> int:
        if hot <= ENGRAM_RESERVE:
            return 0
        return min((hot - ENGRAM_RESERVE) // 2 // ENGRAM_TIER1_BYTES_PER_ROW,
                   ENGRAM_TIER1_CAP)

    rank0_rows, worker_rows = tier1(cfg.gateway_engram_hot_bytes), tier1(cfg.worker_engram_hot_bytes)
    layout = engram_layout_estimate()
    return {
        "gateway_hot_bytes": cfg.gateway_engram_hot_bytes,
        "worker_hot_bytes": cfg.worker_engram_hot_bytes,
        "tier0_pin_rows": 0,  # smallest contiguous layer-1 family exceeds both budgets
        "tier1_rows_rank0": rank0_rows,
        "tier1_rows_workers": worker_rows,
        "layout_estimate_bytes": layout,
        "layout_estimate_gib": layout / GIB,
        "gateway_headroom_bytes": cfg.gateway_engram_hot_bytes - layout,
        "worker_headroom_bytes": cfg.worker_engram_hot_bytes - layout,
        "measured": False,
    }


def completion_budget(prompt: int = PROMPT, max_tokens: int = MAX_TOKENS) -> dict:
    if prompt <= 0 or max_tokens <= 0:
        raise ValueError("prompt and max_tokens must be positive")
    processed_peak = prompt + max_tokens - 1
    pages = ceil_div(processed_peak, PAGE_TOKENS)
    return {
        "prompt": prompt,
        "max_tokens": max_tokens,
        "processed_peak": processed_peak,
        "prompt_plus_max_tokens": prompt + max_tokens,
        "context_ok": prompt + max_tokens <= CONTEXT_MAX,
        "page_table_ok": pages <= PAGE_TABLE_STRIDE,
        "pages_per_stream": pages,
        "payload_bytes_per_stream": pages * KV_PAGE_BYTES,
        "prompt_only_pages": ceil_div(prompt, PAGE_TOKENS),
    }


def eight_stream_budget(cfg: Wave8 = WAVE8) -> dict:
    per = completion_budget()
    need = cfg.study_histories * per["pages_per_stream"]
    usable = min(KV_PAGE_SLOTS, cfg.kv_pool_bytes // KV_PAGE_BYTES)
    return {
        "streams": cfg.study_histories,
        "pages_needed": need,
        "payload_bytes": need * KV_PAGE_BYTES,
        "usable_pages": usable,
        "remaining_pages": usable - need,
        "remaining_bytes": (usable - need) * KV_PAGE_BYTES,
        "fits": need <= usable,
        "lease_bytes": cfg.study_histories * ACTIVE_SEQ_STATE_BYTES,
    }


def physical_fit_limits(max_tokens: int = MAX_TOKENS, usable: int = KV_PAGE_SLOTS) -> dict:
    per = completion_budget(max_tokens=max_tokens)["pages_per_stream"]
    prompt_pages = ceil_div(PROMPT, PAGE_TOKENS)
    max_fit = usable // per
    return {
        "per_stream_pages": per,
        "usable_pages": usable,
        "max_fit_full_budget_streams": max_fit,
        "first_failing_full_budget_stream": max_fit + 1,
        "first_failing_page_1based": usable - max_fit * per + 1,
        "short_pages_for_next_stream": (max_fit + 1) * per - usable,
        "prompt_only_pages_per_stream": prompt_pages,
        "twelve_prompt_only_pages": 12 * prompt_pages,
        "twelve_prompt_only_excess_pages": 12 * prompt_pages - usable,
        "twelve_full_budget_pages": 12 * per,
        "twelve_full_budget_excess_pages": 12 * per - usable,
    }


# ---------------------------------------------------------------------------
# Draft caps and shared allocator (runtime spec.cpp / engine.cpp)
# ---------------------------------------------------------------------------
def spec_verify_plan(draft_count: int, start_pos: int, emitted: int,
                     max_tokens: int) -> tuple[int, int]:
    """Returns (rows V including bonus, draft tokens V-1)."""
    k = min(max(0, draft_count), SPEC_MAX_DRAFTS)
    out_rem = SPEC_MAX_ROWS if max_tokens == 0 else max(0, max_tokens - emitted)
    ctx_rem = max(0, CONTEXT_MAX - start_pos)
    v = min(k + 1, SPEC_MAX_ROWS, ctx_rem, out_rem)
    return v, max(0, v - 1)


def allocate_drafts(limits: list[int], weights: list[float], budget: int) -> list[int]:
    demand = sum(limits)
    if demand <= budget:
        return list(limits)
    granted = [0] * len(limits)
    left = budget
    for i, limit in enumerate(limits):
        if limit and left:
            granted[i] = 1
            left -= 1
    while left:
        best = None
        for i, limit in enumerate(limits):
            if granted[i] == limit:
                continue
            if best is None or weights[i] * (1 + granted[best]) > weights[best] * (1 + granted[i]):
                best = i
        if best is None:
            break
        granted[best] += 1
        left -= 1
    return granted


def draft_cap(active: int, adaptive: bool, max_active: int, multi_k: int,
              suffix_hit: bool, backed_off: bool, probe_due: bool,
              ema_accept: float) -> int:
    if not adaptive or active <= 1:
        return SPEC_MAX_DRAFTS
    if suffix_hit:
        if backed_off:
            return 1 if probe_due else 0
        return SPEC_MAX_DRAFTS if active <= max_active else 16
    if active > max_active:
        return 0
    limit = min(MAX_DRAFT_BLOCK, multi_k)
    if not limit:
        return 0
    if backed_off:
        return 1 if probe_due else 0
    if ema_accept < 1.75:
        return min(limit, 1)
    if ema_accept <= 2.3:
        return min(limit, 2)
    return min(limit, max(2, int(ema_accept * 2)))


def concurrent_suffix_limit(match_len: int, wide: bool) -> int:
    if match_len <= 5:
        return 0
    if match_len <= 9:
        return 31 if wide else 8
    return 32


@dataclass(frozen=True)
class Spec:
    kind: str = "learned"  # learned | suffix_cp | suffix_internal | plain
    match_len: int = 10
    ema_accept: float = 3.0
    backed_off: bool = False
    probe_due: bool = False
    seed_len: int = 1 << 30
    history_span: int = 1 << 30


def effective_drafts(cfg: Wave8, specs: list[Spec], prefill_rows: int = 0,
                     histories: int | None = None, emitted: int = 0,
                     max_tokens: int = MAX_TOKENS, start_pos: int = PROMPT,
                     adaptive: bool | None = None) -> dict:
    """One verification/plan step with explicit mixed occupancy and terminal clipping."""
    adaptive = cfg.batch_spec_adaptive if adaptive is None else adaptive
    if histories is None:
        histories = len(specs) + (1 if prefill_rows > 0 else 0)
    decoders = len(specs)
    if prefill_rows > 0 and decoders > histories - 1:
        raise ValueError("mixed step has at most histories-1 decoders plus one prefill")
    if prefill_rows == 0 and decoders > histories:
        raise ValueError("pure/decode step has at most histories decoders")
    if prefill_rows not in (0, *range(cfg.mixed_prefill_min, cfg.mixed_prefill_max + 1)):
        if prefill_rows > cfg.mixed_prefill_max:
            raise ValueError("prefill rows exceed configured mixed max")

    out_rem = SPEC_MAX_ROWS if max_tokens == 0 else max(0, max_tokens - emitted)
    ctx_rem = max(0, CONTEXT_MAX - start_pos)
    limits: list[int] = []
    suffix_hits: list[bool] = []
    kinds: list[str] = []
    for spec in specs:
        kind = spec.kind
        suffix_hit = False
        limit = 0
        if kind == "suffix_cp" and cfg.runtime_suffix_max_k > 0:
            wide = False  # run_mixed_batch always passes wide=false
            if decoders >= 2:
                cap = min(cfg.cp_suffix_max_k, concurrent_suffix_limit(spec.match_len, wide))
            else:
                cap = cfg.cp_suffix_max_k if spec.match_len >= 4 else 0
            limit = min(cap, cfg.runtime_suffix_max_k, spec.seed_len)
            suffix_hit = limit > 0
        elif kind == "suffix_internal" and cfg.runtime_suffix_max_k > 0 and spec.match_len >= 4:
            cap = SPEC_MAX_DRAFTS if spec.match_len >= 10 else 48 if spec.match_len >= 6 else 24
            n = min(cfg.runtime_suffix_max_k, cap, spec.history_span, spec.seed_len)
            if n >= 6 or (n >= 4 and spec.ema_accept < n):
                limit = n
                suffix_hit = True
            else:
                kind = "learned"
        if kind == "learned":
            active = decoders
            cap = 512 if (active <= 1 and prefill_rows == 0) else draft_cap(
                active, adaptive, cfg.spec_max_active, cfg.spec_multi_k, False,
                spec.backed_off, spec.probe_due, spec.ema_accept)
            limit = min(cap, cfg.dspine2_k)
        if kind in ("suffix_cp", "suffix_internal"):
            cap = 512 if (decoders <= 1 and prefill_rows == 0) else draft_cap(
                decoders, adaptive, cfg.spec_max_active, cfg.spec_multi_k, True,
                spec.backed_off, spec.probe_due, spec.ema_accept)
            limit = min(limit, cap)
        if kind == "plain":
            limit = 0
        # spec_verify_plan clips K+1 rows to context and remaining output.
        limit = min(limit, max(0, out_rem - 1), max(0, ctx_rem - 1))
        limits.append(max(0, limit))
        suffix_hits.append(suffix_hit)
        kinds.append(kind)

    base_rows = prefill_rows + decoders
    if decoders == 0:
        return {"effective": [], "limits": limits, "base_rows": base_rows,
                "budget": None, "prefix_rows": prefill_rows, "total_rows": base_rows}
    if prefill_rows == 0 and decoders == 1:
        return {"effective": limits, "limits": limits, "base_rows": base_rows,
                "budget": SPEC_BATCH_ROWS - 1, "prefix_rows": 0,
                "total_rows": base_rows + limits[0], "suffix_hit": suffix_hits,
                "kinds": kinds}
    if base_rows >= SPEC_BATCH_ROWS or not any(limits):
        return {"effective": [0] * decoders, "limits": limits, "base_rows": base_rows,
                "budget": 0, "prefix_rows": prefill_rows, "total_rows": base_rows,
                "suffix_hit": suffix_hits, "kinds": kinds}
    budget = SPEC_BATCH_ROWS - base_rows
    weights = []
    for spec, limit, suffix_hit in zip(specs, limits, suffix_hits):
        if not adaptive:
            weights.append(1.0)
        elif suffix_hit:
            weights.append(float(max(1, limit)))
        else:
            weights.append(max(1.0, spec.ema_accept))
    granted = allocate_drafts(limits, weights, budget)
    return {
        "effective": granted,
        "limits": limits,
        "base_rows": base_rows,
        "budget": budget,
        "prefix_rows": prefill_rows,
        "total_rows": base_rows + sum(granted),
        "suffix_hit": suffix_hits,
        "kinds": kinds,
        "weights": weights,
    }


# ---------------------------------------------------------------------------
# DSpine2 hybrid extension: global 576-row, shared 16-row, terminal clipping
# ---------------------------------------------------------------------------
def hybrid_resolve(planned_total_rows: int, groups: list[list[dict]],
                   suffix_limit: int = 512) -> dict:
    """Mirror resolve_drafts + Dspine2DraftBudget + finish_hybrid accounting.

    Each slot dict: initial_drafts (plan grant), dspine2_drafts (actual before
    hybrid; <= initial), max_live_drafts (live max_tokens/context cap),
    remaining_output (R=max_tokens-emitted; None for max_tokens=0).
    """
    if planned_total_rows > SPEC_BATCH_ROWS:
        raise ValueError("planned rows exceed 576")
    global_room = SPEC_BATCH_ROWS - planned_total_rows
    all_slots = [slot for group in groups for slot in group]
    hybrid_reserved = sum(1 + slot["initial_drafts"] for slot in all_slots)
    hybrid_used = 0
    total_delta = 0
    history = []
    for group in groups:
        old_rows = sum(1 + slot["initial_drafts"] for slot in group)
        if hybrid_reserved < old_rows:
            raise ValueError("hybrid_reserved underflow")
        hybrid_reserved -= old_rows
        cur_rows = sum(1 + slot["dspine2_drafts"] for slot in group)
        freed = old_rows - cur_rows
        committed = hybrid_used + cur_rows + hybrid_reserved
        hb_global_room = global_room + freed
        hb_hybrid_room = max(0, DSPINE2_HYBRID_MAX_ROWS - committed)
        shared_room = min(max(0, DSPINE2_HYBRID_MAX_ROWS - cur_rows),
                          hb_hybrid_room, hb_global_room)
        extensions = []
        for slot in group:
            k_ds = slot["dspine2_drafts"]
            if slot.get("backed_off", False):
                max_ext = 0
            else:
                if slot.get("remaining_output") is None:
                    seq_room = max(0, SPEC_MAX_ROWS - 1 - k_ds)
                else:
                    rem = max(0, slot["remaining_output"])
                    seq_room = max(0, rem - 1 - k_ds)
                caller_room = max(0, slot["max_live_drafts"] - k_ds)
                max_ext = min(suffix_limit, seq_room, caller_room, shared_room,
                              DSPINE2_HYBRID_MAX_DRAFTS - k_ds)
            ext = max(0, max_ext)
            shared_room -= ext
            extensions.append(ext)
        new_group_rows = cur_rows + sum(extensions)
        if new_group_rows > global_room + old_rows:
            raise ValueError("resolve_drafts global row overshoot")
        total_delta += new_group_rows - old_rows
        global_room = (global_room + old_rows) - new_group_rows
        hybrid_used += new_group_rows
        history.append({"old_rows": old_rows, "cur_rows": cur_rows, "freed": freed,
                        "committed": committed, "extensions": extensions,
                        "new_rows": new_group_rows})
    return {
        "total_rows_after": planned_total_rows + total_delta,
        "global_room_after": global_room,
        "hybrid_used": hybrid_used,
        "group_history": history,
    }


# ---------------------------------------------------------------------------
# Scheduler fallback / EMA arithmetic (ffi.rs / scheduler.rs)
# ---------------------------------------------------------------------------
def ema_update(previous: int, sample: int) -> int:
    return (previous * 9 + sample) // 10


@dataclass
class Ema:
    decode_step_us: int = DEFAULT_DECODE_STEP_US
    prefill_us_per_tok: int = DEFAULT_PREFILL_US_PER_TOK
    decode_tok_per_step_x100: int = 100


def mixed_fixed_and_min(ema: Ema, step_budget_us: int, max_chunk: int, n_decode: int):
    fixed = ema.decode_step_us + MIXED_FIXED_US + ema.prefill_us_per_tok * n_decode
    minimum = fixed + ema.prefill_us_per_tok * MIXED_HARD_MIN
    min_steps = ceil_div(FLOOR * 100, max(ema.decode_tok_per_step_x100, 1))
    return fixed, minimum, min_steps


def can_fit_minimum(ema: Ema, step_budget_us: int = WAVE8_STEP_BUDGET_US,
                    max_chunk: int = 512, n_decode: int = 1) -> bool:
    fixed, minimum, min_steps = mixed_fixed_and_min(ema, step_budget_us, max_chunk, n_decode)
    return (min(max_chunk, SPEC_MAX_ROWS - n_decode) >= MIXED_HARD_MIN
            and minimum <= step_budget_us
            and minimum * min_steps <= WINDOW_US
            and minimum * 2 <= MIXED_GAP_US)


def adaptive_grant(ema: Ema, *, n_decode: int = 1, age_us: int = 0,
                   reserve_tool: bool = True, window_len: int = 0,
                   window_times_age_us: list[int] | None = None,
                   step_budget_us: int = WAVE8_STEP_BUDGET_US,
                   max_chunk: int = 512, cap: int = 512,
                   decode_window_tok_x100: int | None = None) -> int | None:
    """Port of MixedBudget::grant for the fresh/warm and expired-window canaries.

    window_times_age_us entries are ages (us) of recorded decode tokens, oldest
    to newest; empty is a fresh DecodeWindow (frozen clocks are not modeled).
    """
    fixed, minimum, min_steps = mixed_fixed_and_min(ema, step_budget_us, max_chunk, n_decode)
    if minimum * min_steps > WINDOW_US:
        return None
    tok_x100 = ema.decode_tok_per_step_x100 if decode_window_tok_x100 is None else decode_window_tok_x100
    tok_x100 = max(100, min(tok_x100, FLOOR * 100))
    window_tool_cap = minimum + max(0, WINDOW_US - minimum * min_steps) // 2
    if reserve_tool:
        tool = max(minimum, min(fixed + ema.prefill_us_per_tok * 512, step_budget_us,
                                max(0, MIXED_GAP_US - minimum), window_tool_cap))
    else:
        tool = minimum
    extra = max(0, tool - minimum)
    if minimum * min_steps + extra * 2 > WINDOW_US or minimum + tool > MIXED_GAP_US:
        return None
    limit = min(step_budget_us, max(0, MIXED_GAP_US - age_us))
    limit = min(limit, MIXED_GAP_US - tool) if reserve_tool else limit
    times = window_times_age_us or []
    missing = max(0, FLOOR - window_len)
    pace = min(WINDOW_US * tok_x100 // (FLOOR * 100), MIXED_GAP_US)
    if missing == 0:
        limit = min(limit, MIXED_GAP_US)
    else:
        limit = min(limit, pace)
    if times:
        limit = min(limit, max(0, pace - times[-1]))
        if missing > 0:
            elapsed = times[0] + pace
            steps_for = ceil_div((missing - 1) * 100, tok_x100)
            limit = min(limit, max(0, WINDOW_US - elapsed - minimum * steps_for
                                   - extra * min(2, steps_for)))
        for i, age in enumerate(times):
            steps_for = ceil_div((missing + i) * 100, tok_x100)
            limit = min(limit, max(0, WINDOW_US - age - minimum * steps_for
                                   - extra * min(2, steps_for)))
    rows = min(max(0, limit - fixed) // max(1, ema.prefill_us_per_tok), cap)
    return rows if rows >= min(cap, MIXED_HARD_MIN) else None


def fallback_chunk(ema: Ema, remaining: int, request_cap: int = 512,
                   step_budget_us: int = WAVE8_STEP_BUDGET_US,
                   min_chunk: int = 128, max_chunk: int = 512) -> int:
    """mixed_chunk_for_budget + target==cold clamp(1, 16)."""
    headroom = max(0, step_budget_us - ema.decode_step_us)
    if headroom < max(ema.prefill_us_per_tok, MIN_PREFILL_US_PER_TOK):
        budgeted = 0
    else:
        budgeted = min(headroom // max(ema.prefill_us_per_tok, MIN_PREFILL_US_PER_TOK),
                       max(max_chunk, min_chunk))
    floor = min(remaining, min_chunk)
    chunk = max(budgeted, floor)
    chunk = min(chunk, max_chunk, remaining)
    if chunk < remaining and remaining <= max_chunk and remaining - chunk < min_chunk:
        chunk = remaining
    return max(1, min(chunk, request_cap, MIXED_HARD_MIN))


def fresh_vs_warm_ema() -> dict:
    fresh = Ema()
    warm = Ema(10_000, 250, 400)
    warm_strix = Ema(18_600, 615, 400)
    expired = [11_000_000] + [0] * 399
    return {
        "fresh_default": fresh,
        "fresh_can_fit_minimum": can_fit_minimum(fresh),
        "fresh_grant": adaptive_grant(fresh),
        "fresh_fallback_chunk": fallback_chunk(fresh, PROMPT),
        "fresh_rejects_cold": False,  # run_mixed_batch has no EMA/progress terminal path
        "warm_can_fit_minimum": can_fit_minimum(warm),
        "warm_grant": adaptive_grant(warm, age_us=50_000),
        "warm_fallback_chunk": fallback_chunk(warm, PROMPT),
        "warm_strix_grant": adaptive_grant(warm_strix, age_us=50_000),
        "warm_expired_window_grant": adaptive_grant(warm, window_len=400,
                                                    window_times_age_us=expired),
        "warm_expired_can_fit_minimum": can_fit_minimum(warm),
        "warm_expired_action": "pure_decode_yield_then_retry",
    }


# ---------------------------------------------------------------------------
# Prefix and YOCO helpers
# ---------------------------------------------------------------------------
def shared_aligned_prefix_tokens(a: list[int], b: list[int]) -> int:
    limit = max(0, (min(len(a), len(b)) - 1) // LIVE_PREFIX_GRANULARITY) * LIVE_PREFIX_GRANULARITY
    matched = 0
    while matched + LIVE_PREFIX_GRANULARITY <= limit and (
        a[matched:matched + LIVE_PREFIX_GRANULARITY] == b[matched:matched + LIVE_PREFIX_GRANULARITY]
    ):
        matched += LIVE_PREFIX_GRANULARITY
    return matched


def should_defer_for_live_prefix(active_tokens: list[int], active_prefix_tokens: int,
                                 active_prefill_done: bool, active_scope: int,
                                 request_tokens: list[int], request_scope: int,
                                 request_has_images: bool = False) -> bool:
    if (active_prefill_done or active_scope != request_scope or request_has_images
            or len(request_tokens) < LIVE_PREFIX_MIN_TOKENS
            or len(active_tokens) < LIVE_PREFIX_MIN_TOKENS):
        return False
    return shared_aligned_prefix_tokens(active_tokens, request_tokens) > active_prefix_tokens


def mixed_primary_eligible(total: int, adaptive_mixed_all: bool = True) -> bool:
    return total >= (SHORT_PREFILL if adaptive_mixed_all else COLD_PREFILL)


def yoco_can_start(active_len: int, has_other_ready: bool, remaining: int,
                   solo_chunk: int = 8192, prefill_mixed: bool = False,
                   prefill_yoco: bool = False) -> bool:
    full_chunk = not prefill_mixed
    if prefill_yoco:
        return True
    return (full_chunk and ((active_len == 1 and not has_other_ready)
                            or remaining <= solo_chunk))


def yoco_blocks_new_admission(prefill_yoco: bool, prefill_done: bool) -> bool:
    return prefill_yoco and not prefill_done


# ---------------------------------------------------------------------------
# Verification / rollback / terminal simulation
# ---------------------------------------------------------------------------
def greedy_commit_count(rows: int, remaining: int, mismatch: int | None = None,
                        eos_at: int | None = None) -> int:
    limit = min(rows, remaining)
    for r in range(limit):
        if (eos_at is not None and r == eos_at) or (
                mismatch is not None and r == mismatch and r + 1 < rows):
            return r + 1
    return limit


def spec_valid_rows(rows: int, emitted: int) -> int:
    v = emitted
    if v == 0:
        v = 1
    return min(v, rows)


def simulate_verification(prompt: int = PROMPT, max_tokens: int = MAX_TOKENS,
                          k: int = 512, mode: str = "reject_first") -> dict:
    """Page allocation/rollback canary for one stream.

    Prompt prefill allocates ceil(prompt/128) pages and emits token 0.
    Each decode step snapshots existing pages, ensure_pages() for all V rows,
    then commits valid_rows and releases newly acquired pages beyond the page
    containing the last committed row (SpecPages.rollback + device table clear).
    """
    if mode not in ("accept_all", "reject_first", "partial_2"):
        raise ValueError(mode)
    pages = set(range(ceil_div(prompt, PAGE_TOKENS)))
    allocated = len(pages)
    returned = 0
    peak_live = len(pages)
    processed = prompt
    emitted = 1
    steps = 0
    while emitted < max_tokens:
        rows, _ = spec_verify_plan(k, processed, emitted, max_tokens)
        if rows <= 0:
            raise ValueError("verify plan stalled")
        original = set(pages)
        last = (processed + rows - 1) // PAGE_TOKENS
        for logical in range(processed // PAGE_TOKENS, last + 1):
            if logical not in pages:
                pages.add(logical)
                allocated += 1
        peak_live = max(peak_live, len(pages))
        if mode == "accept_all":
            valid = min(rows, max_tokens - emitted)
        elif mode == "reject_first":
            valid = 1
        else:
            valid = min(rows, 3, max_tokens - emitted)  # 2 accepted drafts + bonus
        tail = (processed + valid - 1) // PAGE_TOKENS
        for logical in list(pages):
            if logical > tail and logical not in original:
                pages.remove(logical)
                returned += 1
        processed += valid
        emitted += valid
        steps += 1
    return {
        "mode": mode,
        "k": k,
        "steps": steps,
        "processed_final": processed,
        "emitted_final": emitted,
        "pages_final": len(pages),
        "peak_pages": peak_live,
        "allocated_including_prompt": allocated,
        "decode_allocated": allocated - ceil_div(prompt, PAGE_TOKENS),
        "returned": returned,
        "retained_decode_pages": allocated - returned - ceil_div(prompt, PAGE_TOKENS),
        "journal_pages_bound": 1 + (SPEC_MAX_DRAFTS + PAGE_TOKENS - 1) // PAGE_TOKENS,
        "window_journal_tokens_bound": PAGE_TOKENS,
    }


# ---------------------------------------------------------------------------
# Fresh fallback schedule model (matches Rust mock canary)
# ---------------------------------------------------------------------------
def _pure_prefill_chunk_sequence(remaining: int) -> list[int]:
    chunks = []
    while remaining > 0:
        headroom = WAVE8_STEP_BUDGET_US - DEFAULT_DECODE_STEP_US
        budgeted = min(headroom // DEFAULT_PREFILL_US_PER_TOK, 512)
        floor = min(remaining, 128)
        chunk = min(max(budgeted, floor), 512, remaining)
        if chunk < remaining and remaining <= 512 and remaining - chunk < 128:
            chunk = remaining
        chunks.append(chunk)
        remaining -= chunk
    return chunks


def fresh_fallback_schedule(decode_rate: int = 1) -> dict:
    """Eight independent cold histories with pinned default fresh EMA.

    - First prompt prefills solo in 8192-row chunks.
    - While one decoder is active, every cold mixed prefill is fallback 16 rows.
    - Decoder needs max_tokens-1 decode tokens; mixed steps = ceil(8191/rate).
    - When decoder finishes, the partial prefill completes without decode at the
      default budgeted chunk (129 rows, final tail absorbed below min_chunk).
    """
    if decode_rate <= 0:
        raise ValueError("decode_rate must be positive")
    per = completion_budget()
    decode_tokens = MAX_TOKENS - 1
    mixed_steps_per_stream = ceil_div(decode_tokens, decode_rate)
    prefill_offset_mixed = min(PROMPT, 16 * mixed_steps_per_stream)
    pure_chunks = _pure_prefill_chunk_sequence(max(0, PROMPT - prefill_offset_mixed))
    pure_per_cycle = len(pure_chunks)
    pure_decode_steps = mixed_steps_per_stream
    initial_solo_chunks = ceil_div(PROMPT, 8192)
    total_steps = (initial_solo_chunks
                   + 7 * (mixed_steps_per_stream + pure_per_cycle)
                   + pure_decode_steps)
    decoder_pages = ceil_div(PROMPT + decode_tokens, PAGE_TOKENS)
    prefill_pages = ceil_div(prefill_offset_mixed, PAGE_TOKENS)
    peak_committed_pages = decoder_pages + prefill_pages
    pure_count = Counter()
    for _ in range(7):
        pure_count.update(pure_chunks)
    pure_count[8192] += initial_solo_chunks
    return {
        "streams": 8,
        "decode_rate": decode_rate,
        "completed": 8,
        "terminal_errors": 0,
        "peak_decoders": 1,
        "peak_prefills_active": 8,
        "max_prefill_slots_per_step": 1,
        "max_decode_slots_per_step": 1,
        "max_mixed_chunk": 16,
        "mixed_steps": 7 * mixed_steps_per_stream,
        "pure_prefill_steps": initial_solo_chunks + 7 * pure_per_cycle,
        "pure_decode_steps": pure_decode_steps,
        "initial_solo_chunks": initial_solo_chunks,
        "pure_chunk_counts": dict(sorted(pure_count.items())),
        "peak_committed_pages": peak_committed_pages,
        "peak_committed_bytes": peak_committed_pages * KV_PAGE_BYTES,
        "static_completion_budget_pages": 8 * per["pages_per_stream"],
        "total_steps": total_steps,
    }


def ideal_mixed_peak_decoders(histories: int = 8, decode_rate: int = 1,
                              prefill_chunk: int = 512) -> dict:
    """Best-case prefill duration vs decoder lifetime (no window cooling)."""
    prompts = histories - 1  # first prompt already prefilled before mixed phase
    prefill_steps = ceil_div(PROMPT, prefill_chunk)
    lifetime = ceil_div(MAX_TOKENS - 1, decode_rate)
    starts = [i * prefill_steps for i in range(histories - 1)]  # seq1..seq7 decode starts
    last_end = prompts * prefill_steps
    alive_during_last_prefill = sum(1 for s in starts if last_end - s < lifetime)
    alive_after = sum(1 for s in starts if last_end + 1 - s < lifetime)
    return {
        "histories": histories,
        "decode_rate": decode_rate,
        "prefill_chunk": prefill_chunk,
        "prefill_steps_per_prompt": prefill_steps,
        "decoder_lifetime_steps": lifetime,
        "max_mixed_decoders_plus_one_prefill": min(histories - 1, alive_during_last_prefill),
        "mixed_total_slots": 1 + min(histories - 1, alive_during_last_prefill),
        "pure_decode_decoders": alive_after + 1,
    }


# ---------------------------------------------------------------------------
# Admission vs progress vs memory
# ---------------------------------------------------------------------------
def http_validate_max_tokens(max_tokens: int, prompt: int = PROMPT,
                             limit: int = HTTP_MAX_TOKENS_LIMIT,
                             max_context: int = CONTEXT_MAX) -> str | None:
    if max_tokens == 0:
        return "max_tokens must be positive"
    if max_tokens > limit:
        return "max_tokens exceeds configured limit"
    if prompt + max_tokens > max_context:
        return "prompt plus max_tokens exceeds the configured context window"
    return None


def admission_audit(cfg: Wave8 = WAVE8, streams: int = 8,
                    other_nonreclaimable_pages: int = 0) -> dict:
    acct = logical_kv_accounting(cfg)
    budget = eight_stream_budget(cfg) if streams == cfg.study_histories else None
    per_pages = completion_budget()["pages_per_stream"]
    need_pages = streams * per_pages
    physical_free = acct["physical_usable_pages"] - other_nonreclaimable_pages
    leases = streams * ACTIVE_SEQ_STATE_BYTES
    return {
        "http_validation_409600_8192": http_validate_max_tokens(MAX_TOKENS),
        "http_rejects_max_tokens_0": http_validate_max_tokens(0),
        "http_rejects_max_tokens_384001": http_validate_max_tokens(384_001),
        "scheduler_context_ok": PROMPT + MAX_TOKENS <= cfg.max_context_tokens,
        "scheduler_sequence_limit_ok": streams <= SCHEDULER_MAX_SEQS,
        "scheduler_lease_bytes": leases,
        "scheduler_logical_kv_limit": acct["kv_limit_bytes"],
        "scheduler_leases_fit_logical": leases <= acct["kv_limit_bytes"],
        "scheduler_reserves_physical_pages": False,
        "worker_max_batch_seqs": cfg.max_batch_seqs,
        "worker_max_batch_seqs_ok": streams <= cfg.max_batch_seqs,
        "runtime_step_slots_ok": streams <= HM_STEP_MAX_SLOTS,
        "prefix_and_parked_slots_ok": streams <= PREFIX_SLOTS,
        "physical_need_pages": need_pages,
        "physical_usable_pages": acct["physical_usable_pages"],
        "other_nonreclaimable_pages": other_nonreclaimable_pages,
        "physical_free_pages": physical_free,
        "physical_capacity_pass": need_pages <= physical_free,
        "physical_margin_pages": physical_free - need_pages,
        "physical_shortfall_pages": max(0, need_pages - physical_free),
        "runtime_would_fail_fatally_on_shortfall": need_pages > physical_free,
        "engram": engram_occupancy(cfg),
        "eight_stream": budget,
        "logical_if_gateway_engram_reserved": acct["kv_limit_if_gateway_reserved_engram_bytes"],
        "headroom_projection_from_d46_stale_anchor_gib": 2.9075,
        "headroom_floor_gib": 3.0,
        "headroom_margin_gib_unmeasured": -0.0925,
        "measured_free_memory": False,
    }


def summary() -> dict:
    return {
        "logical": logical_kv_accounting(),
        "engram": engram_occupancy(),
        "eight": eight_stream_budget(),
        "fit": physical_fit_limits(),
        "fresh_rate1": fresh_fallback_schedule(1),
        "fresh_rate4": fresh_fallback_schedule(4),
        "ema": fresh_vs_warm_ema(),
        "ideal_r1_c512": ideal_mixed_peak_decoders(8, 1, 512),
        "ideal_r4_c512": ideal_mixed_peak_decoders(8, 4, 512),
        "admission": admission_audit(),
    }


if __name__ == "__main__":
    import json
    print(json.dumps(summary(), indent=2, default=str))
