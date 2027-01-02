#!/usr/bin/env python3
"""Discrete-event scheduler simulator for 128K concurrent decode + cold prefill.

Models 3x gfx1151 (TP=3) unified-memory clusters running:
- DeepSeek V4.1 Flash 1214 (40 layers, 384 experts top-6, sparse MLA/indexer, YOCO)
- Mistral 5 Flash 422B (92 layers: 40 GDP + 36 MoE + 12 DSA + 4 dense, 512 experts top-10)

All outputs are analytical/simulation projections grounded in pinned config and
ledger constants — NOT measured hardware tok/s.
"""

from __future__ import annotations

import argparse
from collections import deque
from dataclasses import dataclass
import json
import math


@dataclass(frozen=True)
class HardwareSpec:
    name: str
    n_ranks: int
    dram_bw_gbs_cluster: float
    compute_tflops_cluster: float
    overhead_ms: float
    restore_bw_gbs: float = 10.0

    @property
    def bw_per_rank_gbs(self) -> float:
        return self.dram_bw_gbs_cluster / self.n_ranks

    @property
    def tflops_per_rank(self) -> float:
        return self.compute_tflops_cluster / self.n_ranks


@dataclass(frozen=True)
class ModelSpec:
    name: str
    n_layers: int
    yoco_active_layers: int
    yoco_tail_window: int
    n_experts: int
    top_k: int
    # Per-rank decimal GB read per pass (TP=3).
    w_fixed_trunk_rank_gb: float
    w_unembed_rank_gb: float
    w_expert_sum_rank_gb: float
    # Per-rank GFLOP/token for trunk linear/MoE/shared/dense (excluding attn & LM head).
    base_gflop_per_tok_rank: float
    # Per-rank GFLOP/token for LM head projection.
    unembed_gflop_per_tok_rank: float
    # Per-rank bytes read from KV + indexer per sequence at ctx = 131072.
    kv_read_rank_gb_at_128k: float
    # Per-rank attention + indexer GFLOP per query token at ctx = 131072.
    attn_gflop_per_q_at_128k_rank: float
    # Optional speculative draft cost per decode-bearing step (ms) when tau > 1.
    # For non-spec (tau=1, rows_per_stream=1) draft_ms_per_step = 0.
    draft_rank_gb: float
    draft_gflop_rank: float
    routing_skew_alpha: float = 0.0  # 0 = uniform independent routing; >0 = higher expert reuse

    def distinct_experts(self, total_rows: int) -> float:
        if total_rows <= 0:
            return 0.0
        u_ind = self.n_experts * (1.0 - (1.0 - self.top_k / self.n_experts) ** total_rows)
        return max(float(self.top_k), u_ind * (1.0 - self.routing_skew_alpha))


# DeepSeek V4.1 Flash 1214 (TP=3).
# Sources:
# - PERF_LEDGER.md:98,148 (W ≈ 4.10059 + 0.239634*U decimal GB/rank, lossless HMZ3/HMU2/HMF8)
# - THEORY.md (untied LM head 1.324 GB total -> 0.441 GB/rank; pp4096 51.85 TFLOP -> 12.66 GF/tok/rank)
# - ds-stock-config.json (40 layers, 384 experts top-6, kCandidateLayer=20 -> 21/40 YOCO active layers)
# - Sparse KV+index at 128K: 3x 2:1 + 1x 1:1 = 327,680 index-K pos * 68 B = 22.28 MB + 4*512*288 B = 22.87 MB
#   (conservative replicated read per rank). Indexer GFLOP at 128K: 32*128*2*327680 / 3 ≈ 0.89 GF/tok/rank
#   plus layers 24,28,32,36 candidate scan (4*16384*32*128*2 / 3 ≈ 0.18 GF/tok/rank) + top-512 attn ≈ 0.06 GF.
DEEPSEEK_V41 = ModelSpec(
    name="deepseek_v41_flash_1214",
    n_layers=40,
    yoco_active_layers=21,
    yoco_tail_window=128,
    n_experts=384,
    top_k=6,
    w_fixed_trunk_rank_gb=4.10059 - 0.44133,
    w_unembed_rank_gb=0.44133,
    w_expert_sum_rank_gb=0.239634,
    base_gflop_per_tok_rank=12.66,
    unembed_gflop_per_tok_rank=(2.0 * 129280 * 5120) / 1e9 / 3.0,
    kv_read_rank_gb_at_128k=0.02287,
    attn_gflop_per_q_at_128k_rank=1.13,
    # Built-in DSpark (mtp.0..2): ~1.01 GB/rank per THEORY.md section 3.
    draft_rank_gb=1.01,
    draft_gflop_rank=0.95,
)

# Mistral 5 Flash 422B / NemoChonk-Flash-422B-A24B-Preview (TP=3).
# Sources:
# - research128/public/params.json (rev 5941d164: 92 layers = 40 M + 36 E + 12 * + 4 -,
#   dim=5632, vocab=262144, 512 experts top-10, dsa topk=2048, fp8 kv+index, full sharing up to L84)
# - research128/obl/full-a/layout.table:
#   routed_exps = 215.621 GB -> 71.874 GB/rank -> 0.140378 GB/rank per expert slot across 36 layers
#   non_routed excl tok_embd = 29.988 GB -> 9.996 GB/rank (optimistic full TP=3 shard)
#   unembed = 5.214 GB (note layout.table reports 5.214 GB vs 2.953 GB BF16) -> 1.738 GB/rank
#   trunk_fixed = 9.996 - 1.738 = 8.258 GB/rank
#   active routed params = 36*10*2*7168*1536 = 7.927B; active non-routed ≈ 14.994B -> 45.84 GF/tok cluster
#   KV + index at 128K (12 DSA layers, 8 index heads, sharded optimistic TP=3):
#   12 * 131072 * 128 / 3 = 67.11 MB + 12 * 2048 * 512 = 12.58 MB -> 79.69 MB/seq/rank
#   Indexer + top-2048 attn GFLOP at 128K: 12*(8*128*2*131072 + 32*256*4*2048)/1e9/3 = 1.34 GF/tok/rank
MISTRAL_5_FLASH = ModelSpec(
    name="mistral_5_flash_422b",
    n_layers=92,
    yoco_active_layers=92,
    yoco_tail_window=0,
    n_experts=512,
    top_k=10,
    w_fixed_trunk_rank_gb=8.258,
    w_unembed_rank_gb=1.738,
    w_expert_sum_rank_gb=0.140378,
    base_gflop_per_tok_rank=45.84 / 3.0,
    unembed_gflop_per_tok_rank=(2.0 * 262144 * 5632) / 1e9 / 3.0,
    kv_read_rank_gb_at_128k=0.07969,
    attn_gflop_per_q_at_128k_rank=1.34,
    # 1-layer MoE MTP depth=3 estimate: ~1/36 of active routed + 1/92 dense + unembed.
    draft_rank_gb=(0.140378 * 3 * 10 / 36.0) + (8.258 / 92.0) + 1.738,
    draft_gflop_rank=(45.84 / 3.0 / 92.0) * 3.0 + (2.0 * 262144 * 5632) / 1e9 / 3.0,
)

MODELS = {
    DEEPSEEK_V41.name: DEEPSEEK_V41,
    MISTRAL_5_FLASH.name: MISTRAL_5_FLASH,
}


@dataclass(frozen=True)
class StepCost:
    total_ms: float
    mem_ms: float
    cmp_ms: float
    overhead_ms: float
    draft_ms: float
    w_rank_gb: float
    distinct_experts: float


def compute_step_cost(
    hw: HardwareSpec,
    model: ModelSpec,
    decode_streams: int,
    decode_rows_per_stream: int,
    decode_ctx_tokens: int,
    prefill_tokens: int,
    prefill_pos: int,
    *,
    layer_frac: float = 1.0,
    emit_unembed: bool = True,
    include_draft: bool = False,
    charge_overhead: bool = True,
) -> StepCost:
    """Compute roofline step latency (ms) for one TP=3 lockstep step."""
    if not (0.0 < layer_frac <= 1.0):
        raise ValueError(f"layer_frac must be in (0, 1], got {layer_frac}")
    decode_rows = decode_streams * decode_rows_per_stream
    total_rows = decode_rows + prefill_tokens
    if total_rows <= 0:
        return StepCost(0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0)

    u_exp = model.distinct_experts(total_rows)
    w_trunk_gb = layer_frac * (model.w_fixed_trunk_rank_gb + model.w_expert_sum_rank_gb * u_exp)
    w_head_gb = model.w_unembed_rank_gb if emit_unembed else 0.0

    # KV + indexer bytes scale linearly with context length.
    dec_scale = decode_ctx_tokens / 131072.0
    kv_dec_gb = layer_frac * decode_streams * model.kv_read_rank_gb_at_128k * dec_scale
    if prefill_tokens > 0:
        mid_pos = prefill_pos + 0.5 * prefill_tokens
        kv_pre_gb = layer_frac * model.kv_read_rank_gb_at_128k * (mid_pos / 131072.0)
        # Approximate chunked-prefill KV reads across cache pages (one scan per chunk).
        attn_pre_gf = layer_frac * prefill_tokens * model.attn_gflop_per_q_at_128k_rank * (mid_pos / 131072.0)
    else:
        kv_pre_gb = 0.0
        attn_pre_gf = 0.0

    attn_dec_gf = layer_frac * decode_rows * model.attn_gflop_per_q_at_128k_rank * dec_scale
    base_gf = layer_frac * total_rows * model.base_gflop_per_tok_rank
    head_rows = decode_rows + (1 if prefill_tokens > 0 and emit_unembed else 0)
    head_gf = head_rows * model.unembed_gflop_per_tok_rank if emit_unembed else 0.0

    total_gb = w_trunk_gb + w_head_gb + kv_dec_gb + kv_pre_gb
    total_gf = base_gf + attn_dec_gf + attn_pre_gf + head_gf

    mem_ms = (total_gb / hw.bw_per_rank_gbs) * 1000.0
    cmp_ms = (total_gf / hw.tflops_per_rank)  # GF / (TF/s) == ms

    draft_ms = 0.0
    if include_draft and decode_streams > 0:
        # Draft step scales modestly with concurrent streams (shared draft weights + per-stream rows).
        d_mem = ((model.draft_rank_gb + 0.002 * decode_streams) / hw.bw_per_rank_gbs) * 1000.0
        d_cmp = (model.draft_gflop_rank * decode_streams) / hw.tflops_per_rank
        draft_ms = max(d_mem, d_cmp)

    ovh_ms = hw.overhead_ms if charge_overhead else 0.0
    total_ms = max(mem_ms, cmp_ms) + draft_ms + ovh_ms
    return StepCost(
        total_ms=total_ms,
        mem_ms=mem_ms,
        cmp_ms=cmp_ms,
        overhead_ms=ovh_ms,
        draft_ms=draft_ms,
        w_rank_gb=w_trunk_gb + w_head_gb,
        distinct_experts=u_exp,
    )


@dataclass
class PrefillJob:
    job_id: str
    is_tool_return: bool
    arrival_ms: float
    total_tokens: int
    start_pos: int
    restore_kv_bytes_gb: float = 0.0
    overlap_restore: bool = False
    yoco_eligible: bool = False
    done_tokens: int = 0
    layer_group_idx: int = 0
    active_chunk_tokens: int = 0
    restore_remaining_ms: float = 0.0
    first_token_ms: float | None = None
    # b8 latches prefill_yoco when a cold prompt starts solo.
    yoco_latched: bool = False


@dataclass
class StreamState:
    stream_id: int
    ctx_tokens: int
    commit_events: list[tuple[float, float]]  # (time_ms, tokens_committed)


@dataclass(frozen=True)
class PolicyConfig:
    name: str
    mode: str  # "unbounded", "standalone", "piggyback", "b8_mixed", "adaptive_prio", "layered"
    chunk_size: int
    layer_groups: int = 1
    target_group_ms: float = 0.0  # >0 => Gufo-style dynamic layer groups from chunk duration
    short_tool_unsplit: bool = False  # run short (<=512) tool return in 1 step instead of G groups
    mid_group_preempt: bool = False  # hold [C, hidden] activation (~20 MB) to preempt at group boundary
    use_yoco: bool = False
    tool_preempt: bool = False
    piggyback_last_group: bool = False
    overlap_prefix_restore: bool = False
    # Target rolling rate floor for adaptive governor.
    target_tok_s: float = 40.0
    # b8 latency budget knobs.
    b8_step_budget_ms: float = 120.0
    b8_min_chunk: int = 16
    b8_max_chunk: int = 512
    # Adaptive budget knobs.
    adaptive_step_budget_ms: float = 0.0  # 0 => auto-size from tau / target_tok_s


@dataclass(frozen=True)
class SimResult:
    model: str
    policy: str
    c_streams: int
    tau: float
    rows_per_stream: int
    dram_bw_gbs: float
    compute_tflops: float
    overhead_ms: float
    min_rolling_10s_tok_s: float
    slow_stream_count: int
    itl_p99_ms: float
    longest_gap_ms: float
    cold_prefill_wall_s: float
    cold_prefill_tok_s: float
    tool_return_ttft_ms: float
    tool_return_ttft_worst_ms: float
    decode_only_tok_s_per_stream: float
    steps_executed: int
    pass_decode_floor: bool
    pass_tool_500ms: bool
    pass_all: bool
    notes: str = ""


def _ema_update_int(prev: int, sample: int) -> int:
    return (prev * 9 + sample) // 10


def _b8_prefill_chunk_budget(
    headroom_us: int, prefill_us_per_tok: int, min_chunk: int, max_chunk: int, remaining: int
) -> int:
    """Exact mirror of control-plane/core/src/budget.rs::prefill_chunk_budget + ffi.rs wrapper."""
    cost = max(10, prefill_us_per_tok)
    raw = headroom_us // cost
    cap = min(remaining, max_chunk)
    if raw >= cap:
        budgeted = cap
    else:
        floor = 1 if min_chunk == 0 else min_chunk
        budgeted = raw if raw >= floor else min(floor, cap)
    floor_w = min(remaining, min_chunk)
    chunk = min(max(budgeted, floor_w), max_chunk)
    if chunk < remaining <= max_chunk and remaining - chunk < min_chunk:
        return remaining
    return chunk


def _rolling_10s_min_tok_s(
    events: list[tuple[float, float]], t_start_ms: float, t_end_ms: float
) -> float:
    """Exact worst complete 10-second rolling window (never restarted on stalls).

    Uses a two-pointer scan across all boundary positions [t, t+10_000] where
    a token could just have exited the window or entered the window.
    """
    window_ms = 10_000.0
    if t_end_ms - t_start_ms < window_ms:
        total = sum(tok for t, tok in events if t_start_ms <= t <= t_end_ms)
        dur_s = max(1e-6, (t_end_ms - t_start_ms) / 1000.0)
        return total / dur_s

    # Filter relevant events in order.
    pts = [(t, tok) for t, tok in events if t_start_ms <= t <= t_end_ms]
    # Check left endpoints: t_start_ms and (t_i + eps) for every event i,
    # keeping window wholly inside [t_start_ms, t_end_ms].
    max_left = t_end_ms - window_ms
    candidates: list[float] = [t_start_ms, max_left]
    for t, _ in pts:
        # Just after event t leaves the left edge of [w, w + 10s].
        if t_start_ms <= t + 1e-4 <= max_left:
            candidates.append(t + 1e-4)
        # Just before event t enters the right edge.
        left = t - window_ms - 1e-4
        if t_start_ms <= left <= max_left:
            candidates.append(left)
    candidates.sort()

    # Prefix sums for O(N log N) or two-pointer O(N) exact window counts.
    times = [p[0] for p in pts]
    prefix = [0.0]
    acc = 0.0
    for _, tok in pts:
        acc += tok
        prefix.append(acc)

    import bisect

    min_tokens = float("inf")
    for left in candidates:
        right = left + window_ms
        lo = bisect.bisect_left(times, left)
        hi = bisect.bisect_right(times, right)
        cnt = prefix[hi] - prefix[lo]
        if cnt < min_tokens:
            min_tokens = cnt
    return min_tokens / 10.0


def _itl_metrics(events: list[tuple[float, float]]) -> tuple[float, float]:
    """Compute (p99_gap_ms, max_gap_ms) between consecutive delivery events."""
    if len(events) < 2:
        return (0.0, 0.0)
    gaps = [events[i][0] - events[i - 1][0] for i in range(1, len(events))]
    gaps.sort()
    idx = min(len(gaps) - 1, math.ceil(0.99 * len(gaps)) - 1)
    return (gaps[idx], gaps[-1])


def _effective_layer_frac(model: ModelSpec, job: PrefillJob, use_yoco: bool, chunk: int) -> float:
    """Exact YOCO layer fraction for DeepSeek V4.1 Flash (no YOCO on Mistral 5 Flash)."""
    if not use_yoco or model.yoco_active_layers >= model.n_layers or job.is_tool_return:
        return 1.0
    # Layers 0..20 (21/40) run every row; layers 21..39 run only inside the causal cone
    # of total_tokens (at most ~128 * (layer - 20) rows at the tail).
    if job.done_tokens + chunk < job.total_tokens - model.yoco_tail_window * (model.n_layers - model.yoco_active_layers):
        return model.yoco_active_layers / model.n_layers
    # Tail chunk pays late layers proportional to active cone rows.
    kept_layers = model.n_layers - model.yoco_active_layers
    avg_cone = min(chunk, 0.5 * model.yoco_tail_window * kept_layers)
    frac_late = avg_cone / max(1, chunk)
    return (model.yoco_active_layers + kept_layers * frac_late) / model.n_layers


def run_simulation(
    hw: HardwareSpec,
    model: ModelSpec,
    policy: PolicyConfig,
    c_streams: int,
    *,
    tau: float = 1.0,
    rows_per_stream: int = 1,
    ctx_tokens: int = 131072,
    cold_tokens: int = 131072,
    tool_tokens: int = 512,
    pre_ms: float = 5000.0,
    tool_arrival_ms: float = 12000.0,
    post_ms: float = 11000.0,
    max_sim_ms: float = 900_000.0,
) -> SimResult:
    """Simulate C decoding streams at 128K when a cold 128K prefill and a 512-tok tool return arrive."""
    include_draft = tau > 1.0 or rows_per_stream > 1
    decode_only = compute_step_cost(
        hw, model, c_streams, rows_per_stream, ctx_tokens, 0, 0,
        layer_frac=1.0, emit_unembed=True, include_draft=include_draft,
    )
    decode_only_tok_s = (tau / (decode_only.total_ms / 1000.0)) if decode_only.total_ms > 0 else 0.0

    def run_pass(
        t_tool_inject_ms: float,
    ) -> tuple[list[StreamState], PrefillJob, PrefillJob, float, float, int, int, float, list[str]]:
        nonlocal hw, model, policy, c_streams
        streams = [StreamState(i, ctx_tokens, []) for i in range(c_streams)]
        cold_job = PrefillJob(
            job_id="cold_128k",
            is_tool_return=False,
            arrival_ms=pre_ms,
            total_tokens=cold_tokens,
            start_pos=0,
            yoco_eligible=policy.use_yoco and (model.yoco_active_layers < model.n_layers),
        )
        tool_job = PrefillJob(
            job_id="tool_512",
            is_tool_return=True,
            arrival_ms=t_tool_inject_ms,
            total_tokens=tool_tokens,
            start_pos=ctx_tokens,
            # Cached 128K prefix restore (116.7 MB DS / ~0.80 GB M5 optimistic RAM tier).
            restore_kv_bytes_gb=0.1167 if model.name == DEEPSEEK_V41.name else 0.80,
            overlap_restore=policy.overlap_prefix_restore,
        )
        tool_job.restore_remaining_ms = (tool_job.restore_kv_bytes_gb / hw.restore_bw_gbs) * 1000.0

        pending_queue: list[PrefillJob] = []
        injected_cold = False
        injected_tool = False
        t_ms = 0.0
        end_after_cold_ms: float | None = None
        steps = 0
        prefill_cursor = 0
        first_cold_chunk_start_ms: float | None = None
        notes: list[str] = []

        ema_decode_us = 70_400
        ema_prefill_us_per_tok = 1_390
        prefer_prefill = True
        decode_owed = False
        recent_commits: deque[tuple[float, float]] = deque()
        longest_nonpreemptible_ms = 0.0

        def record_decode(ts: float) -> None:
            for s in streams:
                s.commit_events.append((ts, tau))
            recent_commits.append((ts, tau))
            cutoff = ts - 10_000.0
            while recent_commits and recent_commits[0][0] < cutoff:
                recent_commits.popleft()

        def recent_window_tok_s(ts: float) -> float:
            if ts < 10_000.0:
                return decode_only_tok_s
            return sum(tok for _, tok in recent_commits) / 10.0

        def pick_prefill(advance: bool = True) -> PrefillJob | None:
            nonlocal prefill_cursor
            alive = [j for j in pending_queue if j.done_tokens < j.total_tokens]
            if not alive:
                return None
            if policy.tool_preempt:
                tools = [j for j in alive if j.is_tool_return]
                if tools:
                    if policy.mid_group_preempt:
                        return tools[0]
                    # Without a second activation buffer, wait for an active group chunk to finish.
                    mid_cold = [j for j in alive if not j.is_tool_return and j.layer_group_idx > 0]
                    if not mid_cold:
                        return tools[0]
            # Always finish an in-progress layer-group chunk when not mid-group preempted.
            mid = [j for j in alive if j.layer_group_idx > 0]
            if mid:
                return mid[0]
            if len(alive) == 1:
                return alive[0]
            chosen = alive[prefill_cursor % len(alive)]
            if advance:
                prefill_cursor = (prefill_cursor + 1) % len(alive)
            return chosen

        def admit_arrivals(now_ms: float) -> None:
            nonlocal injected_cold, injected_tool
            if not injected_cold and now_ms >= cold_job.arrival_ms:
                pending_queue.append(cold_job)
                injected_cold = True
            if not injected_tool and now_ms >= tool_job.arrival_ms:
                pending_queue.append(tool_job)
                injected_tool = True

        def finish_prefill_chunk(job: PrefillJob, chunk: int, now_ms: float) -> None:
            job.done_tokens += chunk
            job.active_chunk_tokens = 0
            job.layer_group_idx = 0
            if job.done_tokens >= job.total_tokens and job.first_token_ms is None:
                job.first_token_ms = now_ms
                pending_queue.remove(job)

        active_groups_for_job: dict[str, int] = {}

        while t_ms < max_sim_ms:
            admit_arrivals(t_ms)
            if end_after_cold_ms is not None and t_ms >= end_after_cold_ms:
                break
            if cold_job.first_token_ms is not None and tool_job.first_token_ms is not None and end_after_cold_ms is None:
                end_after_cold_ms = t_ms + post_ms

            will_prefill = (policy.mode != "standalone") or prefer_prefill
            if policy.mode == "layered" and decode_owed:
                will_prefill = False
            job = pick_prefill(advance=will_prefill)
            if job is None:
                t_ms += decode_only.total_ms
                record_decode(t_ms)
                steps += 1
                continue

            if job.restore_remaining_ms > 0.0 and not job.overlap_restore:
                t_ms += job.restore_remaining_ms
                job.restore_remaining_ms = 0.0
                continue

            remaining = job.total_tokens - job.done_tokens
            if job.job_id == "cold_128k" and first_cold_chunk_start_ms is None:
                first_cold_chunk_start_ms = t_ms

            if policy.mode == "unbounded":
                seg = min(remaining, 8192)
                lfrac = _effective_layer_frac(model, job, policy.use_yoco, seg)
                cost = compute_step_cost(
                    hw, model, 0, 0, 0, seg, job.start_pos + job.done_tokens,
                    layer_frac=lfrac, emit_unembed=(job.done_tokens + seg >= job.total_tokens),
                    include_draft=False,
                )
                t_ms += cost.total_ms
                longest_nonpreemptible_ms = max(longest_nonpreemptible_ms, cost.total_ms)
                finish_prefill_chunk(job, seg, t_ms)
                steps += 1
                continue

            if policy.mode == "standalone":
                if prefer_prefill:
                    chunk = min(remaining, policy.chunk_size)
                    lfrac = _effective_layer_frac(model, job, policy.use_yoco, chunk)
                    is_last = job.done_tokens + chunk >= job.total_tokens
                    cost = compute_step_cost(
                        hw, model, 0, 0, 0, chunk, job.start_pos + job.done_tokens,
                        layer_frac=lfrac, emit_unembed=is_last, include_draft=False,
                    )
                    t_ms += cost.total_ms
                    longest_nonpreemptible_ms = max(longest_nonpreemptible_ms, cost.total_ms)
                    finish_prefill_chunk(job, chunk, t_ms)
                    prefer_prefill = False
                else:
                    t_ms += decode_only.total_ms
                    record_decode(t_ms)
                    prefer_prefill = True
                steps += 1
                continue

            if policy.mode == "piggyback":
                chunk = min(remaining, policy.chunk_size)
                lfrac = _effective_layer_frac(model, job, policy.use_yoco, chunk)
                cost = compute_step_cost(
                    hw, model, c_streams, rows_per_stream, ctx_tokens,
                    chunk, job.start_pos + job.done_tokens,
                    layer_frac=lfrac, emit_unembed=True, include_draft=include_draft,
                )
                t_ms += cost.total_ms
                longest_nonpreemptible_ms = max(longest_nonpreemptible_ms, cost.total_ms)
                finish_prefill_chunk(job, chunk, t_ms)
                record_decode(t_ms)
                steps += 1
                continue

            if policy.mode == "b8_mixed":
                headroom_us = max(0, int(round(policy.b8_step_budget_ms * 1000.0)) - ema_decode_us)
                chunk = _b8_prefill_chunk_budget(
                    headroom_us, ema_prefill_us_per_tok,
                    policy.b8_min_chunk, policy.b8_max_chunk, remaining,
                )
                # b8 run_mixed_batch disables YOCO (late_flags = 0).
                cost = compute_step_cost(
                    hw, model, c_streams, rows_per_stream, ctx_tokens,
                    chunk, job.start_pos + job.done_tokens,
                    layer_frac=1.0, emit_unembed=True, include_draft=include_draft,
                )
                elapsed_us = max(1, int(round(cost.total_ms * 1000.0)))
                if chunk >= 16:
                    marginal_us = max(0, elapsed_us - ema_decode_us)
                    if marginal_us > 0:
                        sample = min(20_000, max(10, marginal_us // chunk))
                        ema_prefill_us_per_tok = _ema_update_int(ema_prefill_us_per_tok, sample)
                t_ms += cost.total_ms
                longest_nonpreemptible_ms = max(longest_nonpreemptible_ms, cost.total_ms)
                finish_prefill_chunk(job, chunk, t_ms)
                record_decode(t_ms)
                steps += 1
                continue

            if policy.mode == "adaptive_prio":
                headroom_rate = decode_only_tok_s - policy.target_tok_s * 1.05
                cur_rate = recent_window_tok_s(t_ms)
                if not job.is_tool_return and cur_rate < policy.target_tok_s * 1.08 and headroom_rate > 0:
                    t_ms += decode_only.total_ms
                    record_decode(t_ms)
                    steps += 1
                    continue
                chunk = min(remaining, policy.chunk_size)
                lfrac = _effective_layer_frac(model, job, policy.use_yoco, chunk)
                cost = compute_step_cost(
                    hw, model, c_streams, rows_per_stream, ctx_tokens,
                    chunk, job.start_pos + job.done_tokens,
                    layer_frac=lfrac, emit_unembed=True, include_draft=include_draft,
                )
                t_ms += cost.total_ms
                longest_nonpreemptible_ms = max(longest_nonpreemptible_ms, cost.total_ms)
                finish_prefill_chunk(job, chunk, t_ms)
                record_decode(t_ms)
                steps += 1
                continue

            if policy.mode == "layered":
                if decode_owed:
                    t_ms += decode_only.total_ms
                    record_decode(t_ms)
                    decode_owed = False
                    steps += 1
                    continue
                if job.layer_group_idx == 0:
                    job.active_chunk_tokens = min(remaining, policy.chunk_size)
                    chunk = job.active_chunk_tokens
                    lfrac_full = _effective_layer_frac(model, job, policy.use_yoco, chunk)
                    if policy.short_tool_unsplit and job.is_tool_return and remaining <= 512:
                        active_groups_for_job[job.job_id] = 1
                    elif policy.target_group_ms > 0.0:
                        est_full = compute_step_cost(
                            hw, model, 0, 0, 0, chunk, job.start_pos + job.done_tokens,
                            layer_frac=lfrac_full, emit_unembed=False, include_draft=False, charge_overhead=False,
                        ).total_ms
                        g_dyn = max(1, math.ceil(est_full / policy.target_group_ms))
                        active_groups_for_job[job.job_id] = min(policy.layer_groups if policy.layer_groups > 1 else 16, g_dyn)
                    else:
                        active_groups_for_job[job.job_id] = max(1, policy.layer_groups)
                chunk = job.active_chunk_tokens
                g_total = active_groups_for_job.get(job.job_id, max(1, policy.layer_groups))
                lfrac_full = _effective_layer_frac(model, job, policy.use_yoco, chunk)
                g_frac = lfrac_full / g_total
                is_final_group = (job.layer_group_idx == g_total - 1)
                is_last_chunk = (job.done_tokens + chunk >= job.total_tokens)
                pb_here = policy.piggyback_last_group and is_final_group
                cost = compute_step_cost(
                    hw, model,
                    decode_streams=(c_streams if pb_here else 0),
                    decode_rows_per_stream=(rows_per_stream if pb_here else 0),
                    decode_ctx_tokens=(ctx_tokens if pb_here else 0),
                    prefill_tokens=chunk,
                    prefill_pos=job.start_pos + job.done_tokens,
                    layer_frac=g_frac,
                    emit_unembed=(is_final_group and (is_last_chunk or pb_here)),
                    include_draft=(include_draft and pb_here),
                )
                t_ms += cost.total_ms
                longest_nonpreemptible_ms = max(longest_nonpreemptible_ms, cost.total_ms)
                job.layer_group_idx += 1
                if pb_here:
                    record_decode(t_ms)
                    decode_owed = False
                else:
                    decode_owed = True
                if is_final_group:
                    finish_prefill_chunk(job, chunk, t_ms)
                steps += 1
                continue

            raise ValueError(f"Unknown policy mode: {policy.mode}")

        return (streams, cold_job, tool_job, t_ms, end_after_cold_ms or t_ms, steps, ema_prefill_us_per_tok, longest_nonpreemptible_ms, first_cold_chunk_start_ms, notes)

    streams, cold_job, tool_job, t_ms, t_measure_end, steps, ema_prefill_us_per_tok, _, first_cold_start, notes = run_pass(tool_arrival_ms)
    # Adversarial worst-case tool-return run: inject tool return 1 ms AFTER cold_128k
    # actually begins executing its first chunk/group (true worst-case preemption wait).
    adv_inject_ms = (first_cold_start + 1.0) if first_cold_start is not None else (pre_ms + 1.0)
    _, _, tool_adv, adv_t_ms, _, _, _, _, _, _ = run_pass(adv_inject_ms)
    tool_worst_ms = (tool_adv.first_token_ms - tool_adv.arrival_ms) if tool_adv.first_token_ms is not None else (adv_t_ms - tool_adv.arrival_ms)

    # Compute per-stream worst metrics (never pooled or averaged).
    t_measure_start = pre_ms
    if cold_job.first_token_ms is None:
        notes.append("cold_prefill_incomplete")
        cold_wall_s = (t_ms - cold_job.arrival_ms) / 1000.0
        cold_tok_s = cold_job.done_tokens / max(1e-6, cold_wall_s)
    else:
        cold_wall_s = (cold_job.first_token_ms - cold_job.arrival_ms) / 1000.0
        cold_tok_s = cold_job.total_tokens / max(1e-6, cold_wall_s)

    if tool_job.first_token_ms is None:
        notes.append("tool_return_incomplete")
        tool_ttft_ms = t_ms - tool_job.arrival_ms
    else:
        tool_ttft_ms = tool_job.first_token_ms - tool_job.arrival_ms

    slow = 0
    min_stream_rate = float("inf")
    worst_p99 = 0.0
    worst_gap = 0.0
    for s in streams:
        rate = _rolling_10s_min_tok_s(s.commit_events, t_measure_start, t_measure_end)
        p99, mx = _itl_metrics([e for e in s.commit_events if e[0] >= t_measure_start])
        if rate < 40.0:
            slow += 1
        min_stream_rate = min(min_stream_rate, rate)
        worst_p99 = max(worst_p99, p99)
        worst_gap = max(worst_gap, mx)

    if policy.mode == "b8_mixed":
        notes.append(f"final_ema_pre_us={ema_prefill_us_per_tok}")

    pass_dec = slow == 0
    pass_tool = tool_worst_ms < 500.0
    return SimResult(
        model=model.name,
        policy=policy.name,
        c_streams=c_streams,
        tau=tau,
        rows_per_stream=rows_per_stream,
        dram_bw_gbs=hw.dram_bw_gbs_cluster,
        compute_tflops=hw.compute_tflops_cluster,
        overhead_ms=hw.overhead_ms,
        min_rolling_10s_tok_s=round(min_stream_rate, 2),
        slow_stream_count=slow,
        itl_p99_ms=round(worst_p99, 1),
        longest_gap_ms=round(worst_gap, 1),
        cold_prefill_wall_s=round(cold_wall_s, 2),
        cold_prefill_tok_s=round(cold_tok_s, 1),
        tool_return_ttft_ms=round(tool_ttft_ms, 1),
        tool_return_ttft_worst_ms=round(tool_worst_ms, 1),
        decode_only_tok_s_per_stream=round(decode_only_tok_s, 2),
        steps_executed=steps,
        pass_decode_floor=pass_dec,
        pass_tool_500ms=pass_tool,
        pass_all=pass_dec and pass_tool,
        notes=",".join(notes),
    )


def default_policies(model_name: str) -> list[PolicyConfig]:
    chunks = [64, 128, 256, 512, 1024, 2048, 4096]
    pols = [
        PolicyConfig("unbounded_prefill", "unbounded", 8192),
        PolicyConfig("halomesh_b8_mixed", "b8_mixed", 512, tool_preempt=False),
    ]
    for c in chunks:
        pols.append(PolicyConfig(f"standalone_c{c}", "standalone", c, tool_preempt=False))
        pols.append(PolicyConfig(f"piggyback_c{c}", "piggyback", c, tool_preempt=False))
        pols.append(PolicyConfig(f"piggyback_prio_c{c}", "piggyback", c, tool_preempt=True, overlap_prefix_restore=True))
    for c in (512, 1024, 2048, 4096):
        pols.append(PolicyConfig(f"adaptive_prio_c{c}", "adaptive_prio", c, tool_preempt=True, overlap_prefix_restore=True))
    for c in (1024, 2048, 4096):
        for g in (4, 8, 10):
            pols.append(PolicyConfig(
                f"layered_c{c}_g{g}", "layered", c, layer_groups=g,
                short_tool_unsplit=True, mid_group_preempt=True, tool_preempt=True,
                piggyback_last_group=True, overlap_prefix_restore=True,
            ))
            if model_name == DEEPSEEK_V41.name:
                pols.append(PolicyConfig(
                    f"yoco_layered_c{c}_g{g}", "layered", c, layer_groups=g,
                    short_tool_unsplit=True, mid_group_preempt=True, use_yoco=True,
                    tool_preempt=True, piggyback_last_group=True, overlap_prefix_restore=True,
                ))
        pols.append(PolicyConfig(
            f"layered_auto_c{c}_t150", "layered", c, layer_groups=8, target_group_ms=150.0,
            short_tool_unsplit=True, mid_group_preempt=True, tool_preempt=True,
            piggyback_last_group=True, overlap_prefix_restore=True,
        ))
        if model_name == DEEPSEEK_V41.name:
            pols.append(PolicyConfig(
                f"yoco_layered_auto_c{c}_t150", "layered", c, layer_groups=8, target_group_ms=150.0,
                short_tool_unsplit=True, mid_group_preempt=True, use_yoco=True,
                tool_preempt=True, piggyback_last_group=True, overlap_prefix_restore=True,
            ))
    return pols


def main() -> int:
    parser = argparse.ArgumentParser(description="HaloMesh 128K fair chunked-prefill scheduler simulator")
    parser.add_argument("--json-out", type=str, default="", help="Optional path to write full JSON results")
    parser.add_argument("--dram-bw", type=float, default=636.0, help="Cluster aggregate DRAM BW (GB/s)")
    parser.add_argument("--tflops", type=float, default=150.0, help="Cluster effective FP16/BF16 TFLOPS")
    parser.add_argument("--overhead-ms", type=float, default=10.0, help="Per-step RDMA/launch overhead (ms)")
    args = parser.parse_args()

    hw = HardwareSpec("3x_gfx1151", 3, args.dram_bw, args.tflops, args.overhead_ms)
    results: list[dict] = []

    # Primary sweep: both models, tau in {1.0 (non-spec), 4.0 (MTP/DSpark coding), 6.0 (upper bound)}
    # and C_streams in {1, 2, 4, 8}.
    spec_modes = {
        DEEPSEEK_V41.name: [(1.0, 1), (4.0, 6), (6.0, 8)],
        MISTRAL_5_FLASH.name: [(1.0, 1), (3.2, 4)],
    }
    for model_name, model in MODELS.items():
        pols = default_policies(model_name)
        for tau, rows in spec_modes[model_name]:
            for c_streams in (1, 2, 4, 8):
                for pol in pols:
                    res = run_simulation(hw, model, pol, c_streams, tau=tau, rows_per_stream=rows)
                    results.append(res.__dict__)

    # Sensitivity sweep on DeepSeek V4.1 Flash (C_streams=2, tau=4.0, rows=6) across compute & overhead & BW.
    sens_pols = [
        PolicyConfig("halomesh_b8_mixed", "b8_mixed", 512, tool_preempt=False),
        PolicyConfig("piggyback_prio_c256", "piggyback", 256, tool_preempt=True, overlap_prefix_restore=True),
        PolicyConfig("piggyback_prio_c512", "piggyback", 512, tool_preempt=True, overlap_prefix_restore=True),
        PolicyConfig("piggyback_prio_c2048", "piggyback", 2048, tool_preempt=True, overlap_prefix_restore=True),
        PolicyConfig("layered_c2048_g8", "layered", 2048, layer_groups=8, short_tool_unsplit=True, mid_group_preempt=True, tool_preempt=True, piggyback_last_group=True, overlap_prefix_restore=True),
        PolicyConfig("yoco_layered_c2048_g8", "layered", 2048, layer_groups=8, short_tool_unsplit=True, mid_group_preempt=True, use_yoco=True, tool_preempt=True, piggyback_last_group=True, overlap_prefix_restore=True),
    ]
    sensitivity: list[dict] = []
    for bw in (636.0, 730.8):
        for tf in (120.0, 150.0, 180.0):
            for ovh in (5.0, 10.0, 15.0):
                hws = HardwareSpec(f"bw{int(bw)}_tf{int(tf)}_o{int(ovh)}", 3, bw, tf, ovh)
                for pol in sens_pols:
                    res = run_simulation(hws, DEEPSEEK_V41, pol, 2, tau=4.0, rows_per_stream=6)
                    sensitivity.append(res.__dict__)

    # Also test pure warm-prefix TTFT (< 250 ms bar) for 128K hit + 64-token tail while 2 streams decode.
    warm_checks: list[dict] = []
    for model_name, model in MODELS.items():
        for ov in (False, True):
            restore_gb = 0.1167 if model_name == DEEPSEEK_V41.name else 0.80
            restore_ms = 0.0 if ov else (restore_gb / hw.restore_bw_gbs) * 1000.0
            tail_cost = compute_step_cost(hw, model, 2, 1, 131072, 64, 131072, layer_frac=1.0, emit_unembed=True)
            warm_checks.append({
                "model": model_name,
                "overlap_restore": ov,
                "restore_tax_ms": round(restore_ms, 1),
                "tail64_step_ms": round(tail_cost.total_ms, 1),
                "total_warm_ttft_ms": round(restore_ms + tail_cost.total_ms, 1),
            })

    payload = {
        "hardware_default": hw.__dict__,
        "note": "SIMULATION PROJECTION ONLY - NOT MEASURED HARDWARE TOK/S",
        "results": results,
        "sensitivity": sensitivity,
        "warm_prefix_64tok_checks": warm_checks,
    }
    if args.json_out:
        with open(args.json_out, "w", encoding="utf-8") as f:
            json.dump(payload, f, indent=2)
    else:
        print(f"Simulated {len(results)} primary configs + {len(sensitivity)} sensitivity configs.")
        # Print concise highlight table for DeepSeek V4.1 Flash C_streams=2, tau=4.0
        subset = [
            r for r in results
            if r["model"] == DEEPSEEK_V41.name and r["c_streams"] == 2 and r["tau"] == 4.0
            and r["policy"] in (
                "unbounded_prefill", "halomesh_b8_mixed",
                "standalone_c256", "standalone_c512", "standalone_c2048",
                "piggyback_c64", "piggyback_c256", "piggyback_c512", "piggyback_c2048", "piggyback_c4096",
                "piggyback_prio_c512", "adaptive_prio_c2048",
                "layered_c2048_g8", "yoco_layered_c2048_g8",
            )
        ]
        print(f"{'policy':22s} {'min10s':>7s} {'slow':>4s} {'p99_ms':>7s} {'maxgap':>7s} {'cold_s':>7s} {'pre_t/s':>7s} {'tool_w':>8s} {'pass':>5s}")
        for r in subset:
            print(
                f"{r['policy']:22s} {r['min_rolling_10s_tok_s']:7.1f} {r['slow_stream_count']:4d} "
                f"{r['itl_p99_ms']:7.1f} {r['longest_gap_ms']:7.1f} {r['cold_prefill_wall_s']:7.1f} "
                f"{r['cold_prefill_tok_s']:7.1f} {r['tool_return_ttft_worst_ms']:8.1f} {str(r['pass_all']):>5s}"
            )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
