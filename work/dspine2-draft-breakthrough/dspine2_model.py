#!/usr/bin/env python3
"""DSpine2-b8 draft-pass cost, latency, and lossless tau breakthrough simulator.

Compares four configurations at 131,072 context on 3x gfx1151 (Strix Halo,
243.60 GB/s DRAM/rank measured, 32 MiB MALL, RoCE v2 51.22 Gb/s duplex):
  - stock_b8 : eval11 baseline (HALOMESH_HIP_GRAPHS=0, tier1_fusions=1)
  - cand_a   : eval11 + cand_a_delta_vs_eval11.patch (graphs=1, kDecodeRows=1..16,
               72/80 long-ctx graphs, device_error_mirror, pinned_meta,
               select_local M>=6 @131K, fused topk3_dedup_schedule, compact cand score)
  - cand_b1  : cand_a + Tier-0 DSpine2 draft latency elimination (16-seg + 3-seg
               DSpine2 graphs, zero-copy coherent landing buffers, fused D2D gathers,
               ordered=false Pass-1 merge, tail local-argmax 6B inline pick / 12B sampled
               stats, Load::nt on cand_score_shard, save_pred/lm_head overlap,
               Dinkelbach dynamic stopping)
  - cand_b2  : cand_b1 + Tier-1 lossless tau levers using untouched existing weights
               (2-hop chained control, top-2 branching tree with exact mask + Markov
               attenuation, DSpine2+Suffix hybrid extension, and combined dynamic selector)

All formulas derive from HaloMesh-dspine2 source (`dspine2.cpp`, `spec.cpp`,
`forward.cpp`, `runtime_internal.hpp`, `runtime_ops.hip`, `loader.cpp`,
`ops/shard_model.py`) and `cand_a_delta_vs_eval11.patch`.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Callable, Dict, List, Sequence, Tuple

# ---- Architecture constants (runtime_internal.hpp:30-81) ----
HIDDEN = 5120
VOCAB = 129_280
LAYERS = 40
HEADS = 64
HEAD_DIM = 512
QLORA = 1280
KV_DIM = 512
O_GROUPS = 8
GROUP_ROWS = 4096
OLORA = 1024
MOE_INTER = 2304
EXPERTS = 384
TOP_K = 6
HC_MULT = 4
WINDOW = 128
INDEX_HEADS = 32
INDEX_DIM = 128
INDEX_TOPK = 512
CANDIDATE_LAYER = 20
CANDIDATE_BLOCKS = 2048
CANDIDATE_KEYS = CANDIDATE_BLOCKS * 8  # 16,384
ENGRAM_LAYERS = (1, 14)
KV_SOURCE_LAYERS = (2, 8, 14, 20)
INDEX_SOURCE_LAYERS = (2, 8, 14, 20, 24, 28, 32, 36)
ENGRAM_HEAD_DIM = 256
ENGRAM_COLS = 24
ENGRAM_OUT = HIDDEN * (HC_MULT + 1)  # 25,600
KV_LATENT_BYTES = 288
KV_KEY_BYTES = 68
WINDOW_BYTES = 528

MTP_STAGES = 3
MTP_EXPERTS = 128
MTP_TOPK = 3
DSPINE2_BLOCK = 8
DSPINE2_AUX_LAYERS = 4
DSPINE2_AUX_RANK = 1024
DSPINE2_CTX_RANK = 512
DSPINE2_CORE_K = 8192
DSPINE2_TOP_M = 16
DSPINE2_TRANS_RANK = 512
DSPINE2_SPINE_DIM = 512
DSPINE2_TAIL_INTER = 5120
DSPINE2_SPARSE_TOPK = 768
DSPINE2_PASS1_TOPK = 1024
DSPINE2_CTX_WIDTH = WINDOW + DSPINE2_SPARSE_TOPK + DSPINE2_BLOCK  # 904

WORLD_SIZE = 3
RDMA_TWO_ROUND_CUTOFF = 65_536  # bf16_mode() runtime_internal.hpp:112
RDMA_MAX_INLINE = 96
MALL_BYTES = 32 * 1024 * 1024

# ---- Calibrated hardware & software parameters (reconciled with LH-DEC1 AUDIT.md) ----
MEASURED_DRAM_GBPS = 243.60
MEASURED_ROCE_GBPS = 51.22 / 8.0
MEASURED_RTT_US = 8.07
DEFAULT_DRAM_EFF = 0.88
DEFAULT_ZIP3_RATIO = 0.70
DEFAULT_HMU2_SCALE_RATIO = 0.255
DEFAULT_CPU_REDUCE_GBPS = 40.0

DEFAULT_LAUNCH_US = 2.5
DEFAULT_GRAPH_REPLAY_US = 2.0   # single graph node batch dispatch vs eager launch
DEFAULT_SYNC_US = 4.5           # k_signal_seq + coherent host poll turnaround
DEFAULT_STREAM_SYNC_US = 18.0   # blocking hipStreamSynchronize in check_device_error()
DEFAULT_PAGEABLE_COPY_US = 3.5  # pageable std::vector/stack hipMemcpyAsync staging tax
DEFAULT_PINNED_COPY_US = 0.8    # small pinned hipMemcpyAsync overhead (zero driver staging)
DEFAULT_RADIX_SORT_US = 18.0    # 5-pass LSD radix sort over 8x1024 keys on CPU
DEFAULT_MERGE_UNORD_US = 10.0   # 11-bit histogram + nth_element (ordered=False)


def split32_extents(dim: int) -> Tuple[int, int, int]:
    assert dim % 32 == 0
    blocks = dim // 32
    q, r = divmod(blocks, WORLD_SIZE)
    return tuple((q + (1 if i < r else 0)) * 32 for i in range(WORLD_SIZE))  # type: ignore[return-value]


@dataclass(frozen=True)
class HWConfig:
    dram_gbps: float = MEASURED_DRAM_GBPS
    dram_eff: float = DEFAULT_DRAM_EFF
    roce_gbps: float = MEASURED_ROCE_GBPS
    rtt_us: float = MEASURED_RTT_US
    cpu_reduce_gbps: float = DEFAULT_CPU_REDUCE_GBPS
    launch_us: float = DEFAULT_LAUNCH_US
    graph_replay_us: float = DEFAULT_GRAPH_REPLAY_US
    sync_us: float = DEFAULT_SYNC_US
    stream_sync_us: float = DEFAULT_STREAM_SYNC_US
    pageable_copy_us: float = DEFAULT_PAGEABLE_COPY_US
    pinned_copy_us: float = DEFAULT_PINNED_COPY_US
    radix_sort_us: float = DEFAULT_RADIX_SORT_US
    merge_unord_us: float = DEFAULT_MERGE_UNORD_US
    zip3_ratio: float = DEFAULT_ZIP3_RATIO
    hmu2_scale_ratio: float = DEFAULT_HMU2_SCALE_RATIO
    use_hmf8: bool = False
    hmf8_ratio: float = 0.845  # theoretical note only (NOT active in b8/cand-a/cand-b)


@dataclass(frozen=True)
class Workload:
    name: str
    p1: float                  # mean conditional top-1 acceptance prob
    p2: float                  # mean conditional 2nd-choice prob (p1 + p2 <= 1)
    p3: float = 0.0            # mean conditional 3rd-choice prob
    p_tail_decay: float = 0.99 # slight decay with depth for Markov drafting
    off_branch_att: float = 0.88  # DSpine2 tail accuracy retention on non-top1 parent
    chain_2hop_att: float = 0.72  # 2-hop off-distribution stage-2 hidden penalty
    p_suffix_anchor: float = 0.0  # prob suffix match (len>=6) triggers at pos 0
    suffix_anchor_len: float = 12.0  # expected extra accepted tokens on anchor suffix hit
    p_suffix_mid: float = 0.0     # prob suffix match starts at pos j in {1..7} inside DSpine2
    suffix_mid_len: float = 10.0  # expected extra accepted tokens from mid-draft suffix match
    streams: int = 1
    alpha_intra: float = 0.5303   # calibrated so U_seq(8) = 25.00 exact (AUDIT.md anchor)
    greedy: bool = True


# ---- Exact byte accounting ----

def exact_trunk_bytes() -> Dict[str, int]:
    """Exact 3-rank raw tensor byte sum (ops/shard_model.py:1085-1415)."""
    wq_a = QLORA * HIDDEN * 2
    wkv = KV_DIM * HIDDEN * 2
    q_norm = QLORA * 2
    kv_norm = KV_DIM * 2
    sink = HEADS * 4
    wq_b = O_GROUPS * GROUP_ROWS * QLORA * 2
    wo_a = O_GROUPS * OLORA * GROUP_ROWS + (O_GROUPS * OLORA // 32) * (GROUP_ROWS // 32)
    wo_b = HIDDEN * O_GROUPS * OLORA * 2
    gate_w = EXPERTS * HIDDEN * 2
    gate_bias = EXPERTS * 4 * 2
    gate = gate_w + gate_bias
    sh_exp = (2 * MOE_INTER * HIDDEN + HIDDEN * MOE_INTER) + (
        2 * (MOE_INTER // 32) * (HIDDEN // 32) + (HIDDEN // 32) * (MOE_INTER // 32)
    )
    hc_fn = 2 * (24 * HC_MULT * HIDDEN * 4)
    hc_small = 2 * (24 * 4 + 3 * 4)
    norms = 2 * HIDDEN * 2

    comp_wkv = 4 * (KV_DIM * HIDDEN * 2)
    comp_wgate = 3 * (KV_DIM * HIDDEN * 2)
    comp_norm = 4 * (KV_DIM * 2)
    idx_wq_b = 8 * (INDEX_HEADS * INDEX_DIM * QLORA + (INDEX_HEADS * INDEX_DIM // 32) * (QLORA // 32))
    idx_wk = 8 * (INDEX_DIM * KV_DIM * 2)
    idx_wproj = 8 * (INDEX_HEADS * HIDDEN * 2)
    idx_norm = 8 * (INDEX_DIM * 2)
    eng_wkv = 2 * (ENGRAM_OUT * ENGRAM_COLS * ENGRAM_HEAD_DIM +
                   (ENGRAM_OUT // 32) * ENGRAM_COLS * (ENGRAM_HEAD_DIM // 32))
    eng_qk = 2 * (2 * HC_MULT * HIDDEN * 2)
    head = VOCAB * HIDDEN * 2
    final_norm = HIDDEN * 2

    sharded = LAYERS * (wq_b + wo_a + wo_b + sh_exp) + eng_wkv + head
    replicated_1x = (
        LAYERS * (wq_a + wkv + q_norm + kv_norm + sink + gate + hc_fn + hc_small + norms)
        + comp_wkv + comp_wgate + comp_norm + idx_wq_b + idx_wk + idx_wproj + idx_norm
        + eng_qk + final_norm
    )
    zip3_eligible_3r = (
        LAYERS * wq_b + LAYERS * wo_b + head
        + 3 * (LAYERS * (wq_a + wkv + gate_w) + comp_wkv + comp_wgate + idx_wk)
    )
    raw_fp8_3r = LAYERS * (wo_a + sh_exp) + eng_wkv + 3 * idx_wq_b
    raw_fp32_3r = 3 * LAYERS * (hc_fn + hc_small + sink + gate_bias)
    raw_bf16_other_3r = 3 * (idx_wproj + eng_qk + final_norm + comp_norm + idx_norm
                             + LAYERS * (q_norm + kv_norm + norms))
    routed_w_3r = 2 * MOE_INTER * HIDDEN // 2 + HIDDEN * MOE_INTER // 2
    routed_s_3r = 2 * MOE_INTER * (HIDDEN // 32) + HIDDEN * (MOE_INTER // 32)
    return {
        "sharded_1x": sharded,
        "replicated_1x": replicated_1x,
        "total_3r": sharded + 3 * replicated_1x,
        "zip3_eligible_3r": zip3_eligible_3r,
        "raw_fp8_3r": raw_fp8_3r,
        "raw_fp32_3r": raw_fp32_3r,
        "raw_bf16_other_3r": raw_bf16_other_3r,
        "routed_w_3r": routed_w_3r,
        "routed_s_3r": routed_s_3r,
        "routed_expert_3r": routed_w_3r + routed_s_3r,
    }


def exact_dspine2_rank0_bytes(hw: HWConfig, tail_steps: int, bs: int = 1,
                              load_nt_cand: bool = False,
                              branch_width_factor: float = 1.0) -> Dict[str, float]:
    """Per-rank (rank 0, worst-case split32 shard) DRAM & weight bytes for one DSpine2-b8 pass.

    Matches loader.cpp:264-390, ops/shard_model.py:1549-1660, dspine2.cpp:936-1546.
    HMZ3 applies to BF16 matrices with rows>=64, cols>=256, cols%32==0 (shard_model.py:3492).
    """
    r0_hidden = split32_extents(HIDDEN)[0]          # 1728
    r0_aux = split32_extents(DSPINE2_AUX_RANK)[0]   # 352
    r0_ctx = split32_extents(DSPINE2_CTX_RANK)[0]   # 192
    r0_trans = split32_extents(DSPINE2_TRANS_RANK)[0]  # 192
    r0_spine = split32_extents(DSPINE2_SPINE_DIM)[0]   # 192
    r0_core = split32_extents(DSPINE2_CORE_K)[0]    # 2752
    r0_head = split32_extents(VOCAB)[0]             # 43104
    r0_tail = split32_extents(DSPINE2_TAIL_INTER)[0]  # 1728
    r0_groups = 3  # worst-case rank owns 3 of 8 groups on MTP layers

    z3 = hw.zip3_ratio
    f8 = hw.hmf8_ratio if hw.use_hmf8 else 1.0

    # save_predecessor (aux_down/gate/up BF16 HMZ3 + 3x swa_wkv BF16 HMZ3)
    aux_b = (r0_aux * DSPINE2_AUX_LAYERS * HIDDEN + r0_aux * HIDDEN + HIDDEN * r0_aux) * 2 * z3
    swa_b = 3 * (KV_DIM * r0_hidden) * 2 * z3

    # Entry (eh_proj, ctx_down, 7x ctx_up BF16 HMZ3; all_core embed lookup is ~40 KB)
    entry_b = (HIDDEN * 2 * r0_hidden + 7 * DSPINE2_CTX_RANK * 2 * r0_hidden
               + 7 * HIDDEN * r0_ctx) * 2 * z3

    # 3 MTP stages: FP8 attention (replicated wq_a, wkv; group-sharded wq_b, wo_a, wo_b)
    stage_attn_fp8 = (
        QLORA * HIDDEN + (QLORA // 32) * (HIDDEN // 32)
        + KV_DIM * HIDDEN + (KV_DIM // 32) * (HIDDEN // 32)
        + r0_groups * GROUP_ROWS * QLORA + (r0_groups * GROUP_ROWS // 32) * (QLORA // 32)
        + r0_groups * OLORA * GROUP_ROWS + (r0_groups * OLORA // 32) * (GROUP_ROWS // 32)
        + HIDDEN * r0_groups * OLORA + (HIDDEN // 32) * (r0_groups * OLORA // 32)
    ) * f8
    stage_sh_exp = (
        2 * (MOE_INTER // 3) * HIDDEN + HIDDEN * (MOE_INTER // 3)
        + 2 * (MOE_INTER // 96) * (HIDDEN // 32) + (HIDDEN // 32) * (MOE_INTER // 96)
    ) * f8
    stage_hc_fp32 = 2 * 24 * HC_MULT * HIDDEN * 4
    stage_gate = MTP_EXPERTS * HIDDEN * 2 * z3

    # Stage routed top-3 experts per rank (8*bs rows, top-3 of 128)
    u_mtp = expected_distinct_experts_seq(bs * DSPINE2_BLOCK, EXPERTS=MTP_EXPERTS,
                                          topk=MTP_TOPK, alpha=0.5303)
    exp_w_r0 = (2 * MOE_INTER * HIDDEN // 2 + HIDDEN * MOE_INTER // 2) / 3.0
    exp_s_r0 = (2 * MOE_INTER * (HIDDEN // 32) + HIDDEN * (MOE_INTER // 32)) / 3.0 * hw.hmu2_scale_ratio
    stage_routed = u_mtp * (exp_w_r0 + exp_s_r0)

    stages_b = MTP_STAGES * (stage_attn_fp8 + stage_sh_exp + stage_hc_fp32 + stage_gate + stage_routed)

    # 2 Spine hops: read_gate/down/up + core_head_bal + spine_pfx_qkv + write_projs (all BF16 HMZ3)
    hop_read_b = (2 * r0_trans * HIDDEN + HIDDEN * r0_trans) * 2 * z3
    hop_core_b = (r0_core * HIDDEN) * 2  # core_head_bal is UNZIPPED raw BF16 (dspine2.cpp:745,834)!
    hop_qkv_b = 3 * (DSPINE2_SPINE_DIM * r0_hidden) * 2 * z3
    hop_write_b = (HIDDEN * r0_spine) * 2 * z3
    # Soft-embed reads <= 7*16 = 112 rows from core_embed_rep (83.9 MB, partial MALL reuse)
    hop_soft_emb_b = min(bs * 7 * DSPINE2_TOP_M, DSPINE2_CORE_K) * HIDDEN * 2 * 0.40
    spine_b = 2 * (hop_read_b + hop_core_b + hop_qkv_b + hop_write_b + hop_soft_emb_b)

    # Pass-1 head: rank-0 slice of e.w.head (43,104 x 5,120 BF16 HMZ3)
    pass1_head_b = r0_head * HIDDEN * 2 * z3

    # Hoisted tail_gu_h (unzipped raw BF16 in VRAM! dspine2.cpp:749,845)
    tail_gu_h_b = (2 * r0_tail * HIDDEN * 2) if tail_steps > 0 else 0.0

    # Tail loop j=1..tail_steps:
    #   tail_down_proj: 5120 * 1728 * 2 = 17.69 MB raw BF16 (Wait: HMZ3 packed in shard, read via cached loader!)
    tail_down_raw = HIDDEN * r0_tail * 2
    tail_down_cold = tail_down_raw * z3  # stored HMZ3, decoded in linear_bf16_to_f32_cached
    # With tail_gu_h (35.4 MB) just flushed MALL before j=1, j=1 misses MALL cold.
    # Each cand_score_shard reads ~341 owned rows of e.w.head (~2.44 MB compressed).
    # Without Load::nt, cumulative cand reads push tail_down (12.4 MB HMZ3 / 17.7 MB raw) out of 32 MiB MALL near j=6..7!
    cand_per_step_b = (DSPINE2_PASS1_TOPK / WORLD_SIZE) * HIDDEN * 2 * z3 * min(bs, 3) * branch_width_factor
    tail_down_dram = 0.0
    if tail_steps > 0:
        if load_nt_cand:
            # j=1 cold after tail_gu_h flush; j=2..tail_steps stay pinned in 32 MiB MALL!
            tail_down_dram = tail_down_cold * (1.0 + 0.05 * max(0, tail_steps - 1))
        else:
            # Partial eviction as cand_score_shard (Load::normal) accumulates in MALL
            working_set = tail_down_cold
            for j in range(tail_steps):
                if j == 0:
                    tail_down_dram += tail_down_cold
                else:
                    working_set += cand_per_step_b
                    miss_frac = 0.08 if working_set < MALL_BYTES * 0.80 else 0.45
                    tail_down_dram += tail_down_cold * miss_frac

    tail_cand_dram = tail_steps * cand_per_step_b
    tail_gu_e_row_b = tail_steps * bs * (2 * r0_tail * 2)  # 6,912 B/row from 893.6 MB cache

    total_dram = (aux_b + swa_b + entry_b + stages_b + spine_b
                  + pass1_head_b + tail_gu_h_b + tail_down_dram + tail_cand_dram + tail_gu_e_row_b)
    return {
        "aux_swa": aux_b + swa_b,
        "entry": entry_b,
        "stages_dense_fp8": MTP_STAGES * (stage_attn_fp8 + stage_sh_exp),
        "stages_hc_gate": MTP_STAGES * (stage_hc_fp32 + stage_gate),
        "stages_routed_moe": MTP_STAGES * stage_routed,
        "spine_read_qkv_write": 2 * (hop_read_b + hop_qkv_b + hop_write_b + hop_soft_emb_b),
        "spine_core_head_raw": 2 * hop_core_b,
        "pass1_head": pass1_head_b,
        "tail_gu_h_raw": tail_gu_h_b,
        "tail_down_dram": tail_down_dram,
        "tail_cand_dram": tail_cand_dram + tail_gu_e_row_b,
        "tail_gu_e_cache_resident": VOCAB * 2 * r0_tail * 2,
        "total_dram": total_dram,
    }


# ---- Exact correlated routed-expert union model U(M) ----

def expected_distinct_experts_seq(m: float, EXPERTS: int = EXPERTS, topk: int = TOP_K,
                                  alpha: float = 0.5303) -> float:
    """Closed-form Markov persistence union model for ONE sequence of length m.

    Recurrence: U(1) = topk;
      U(t+1) = U(t) + topk * (1 - alpha) * (1 - U(t) / EXPERTS).
    Properties:
      - U(1) == topk exactly (no clamping discontinuity)
      - alpha == 0 reduces to E*(1 - (1 - topk/E)^m) -> U(8)=45.46 (AUDIT.md exact)
      - alpha == 0.5303 gives U(8)=25.00, U(9)=27.64 (AUDIT.md spec anchor)
      - Strictly increasing, strictly concave, bounded in [topk, EXPERTS].
    """
    if m <= 0:
        return 0.0
    if m <= 1.0:
        return float(topk) * m
    p_step = (topk * (1.0 - alpha)) / EXPERTS
    return EXPERTS - (EXPERTS - topk) * ((1.0 - p_step) ** (m - 1.0))


def expected_distinct_experts_batch(streams: int, m_per_stream: float, alpha: float = 0.5303,
                                    experts: int = EXPERTS, topk: int = TOP_K) -> float:
    """Independent concurrent streams, each internally correlated with alpha."""
    u_one = expected_distinct_experts_seq(m_per_stream, experts, topk, alpha)
    p_miss = 1.0 - u_one / experts
    return experts * (1.0 - (p_miss ** streams))


# ---- RDMA collective latency model (anchored to V14 ar_bench, PERF_LEDGER.md:57-61) ----

def rdma_ms(payload_elems: int, fp32_in: bool, bf16_out: bool, hw: HWConfig,
            is_allgather: bool = False, is_inline: bool = False) -> Tuple[float, str, int]:
    if is_inline:
        n_calls = max(1, math.ceil(payload_elems / RDMA_MAX_INLINE))
        return n_calls * (hw.rtt_us * 1e-3 + 0.004), "INLINE", payload_elems
    in_b = payload_elems * (4 if fp32_in else 2)
    out_b = payload_elems * (2 if bf16_out else 4)
    if is_allgather:
        wire_ms = (in_b / (hw.roce_gbps * 1e9)) * 1e3
        return hw.rtt_us * 1e-3 + wire_ms + 0.011, "1R_AG", in_b
    if in_b < RDMA_TWO_ROUND_CUTOFF:
        wire_ms = (in_b / (hw.roce_gbps * 1e9)) * 1e3
        reduce_ms = (in_b / (hw.cpu_reduce_gbps * 1e9)) * 1e3 * 12.6
        return hw.rtt_us * 1e-3 + wire_ms + reduce_ms + 0.0093, "1R", in_b
    p1_b = in_b / 3.0
    p2_b = out_b / 3.0
    wire_ms = ((p1_b + p2_b) / (hw.roce_gbps * 1e9)) * 1e3
    reduce_ms = (in_b / (hw.cpu_reduce_gbps * 1e9)) * 1e3 * 6.0
    fixed_2r_ms = 0.052 if fp32_in else 0.030
    return 2.0 * hw.rtt_us * 1e-3 + wire_ms + reduce_ms + fixed_2r_ms, "2R", int(p1_b + p2_b)


# ---- Exact Speculative Acceptance Math (chain, tree, 2-hop, hybrid) ----

def expected_tau_chain(depth: int, p: float, decay: float = 1.0) -> float:
    """Expected emitted tokens (including bonus token) for a linear chain of `depth` drafts."""
    tau = 1.0
    surv = 1.0
    for j in range(depth):
        surv *= p * (decay ** j)
        tau += surv
    return tau


def expected_tau_tree(nodes: Sequence[Tuple[int, int, float]]) -> float:
    """Exact expected emitted tokens for a speculative draft tree.

    `nodes`: list of (parent_idx, rank_among_siblings, cond_accept_prob) for draft nodes
    excluding the always-emitted anchor bonus token.
      - Root anchor is index -1 (always accepted, contributes 1.0).
      - Under SpecInfer sequential without-replacement verification, if siblings at parent v
        have marginal probabilities q_0, q_1, ..., q_{b-1} under the target distribution
        given path(v), the probability that ANY child of v matches the target draw is
        min(1, sum_i q_i) — mutually exclusive! So E[accepted] = 1 + sum_{node u} P(path(u)).
    """
    prob_reach: List[float] = []
    tau = 1.0
    for parent, _sib_rank, cond_p in nodes:
        p_par = 1.0 if parent == -1 else prob_reach[parent]
        p_u = p_par * cond_p
        prob_reach.append(p_u)
        tau += p_u
    return tau


def build_optimal_tree(budget_drafts: int, p1: float, p2: float, p3: float = 0.0,
                       decay: float = 0.99, off_branch_att: float = 0.88,
                       max_depth: int = 8) -> List[Tuple[int, int, float]]:
    """Greedily pick the `budget_drafts` highest-reach-probability tree nodes (Sequoia-style)."""
    import heapq
    # Each heap entry: (-reach_prob, depth, parent_idx, sib_rank, cond_p, on_top1_lineage)
    cand: List[Tuple[float, int, int, int, float, bool]] = []
    for r, base_p in enumerate((p1, p2, p3)):
        if base_p > 0.0:
            heapq.heappush(cand, (-base_p, 1, -1, r, base_p, r == 0))
    chosen: List[Tuple[int, int, float]] = []
    while cand and len(chosen) < budget_drafts:
        neg_reach, depth, parent, sib_rank, cond_p, on_main = heapq.heappop(cand)
        idx = len(chosen)
        chosen.append((parent, sib_rank, cond_p))
        if depth >= max_depth:
            continue
        reach = -neg_reach
        att = 1.0 if on_main else off_branch_att
        d_fac = decay ** depth
        for r, base_p in enumerate((p1, p2, p3)):
            if base_p <= 0.0:
                continue
            cp = min(0.999, base_p * d_fac * att)
            heapq.heappush(cand, (-reach * cp, depth + 1, idx, r, cp, on_main and r == 0))
    return chosen


def verify_specinfer_tree_lossless(p_target: Sequence[float], q_draft: Sequence[float],
                                   branch_k: int) -> Dict[str, float]:
    """Exact analytic distribution check for SpecInfer without-replacement tree verification.

    Draws `branch_k` distinct children from `q_draft` without replacement; verifies
    sequentially against residual target `p_rem`:
      - accept child c_i with prob min(1, p_rem(c_i) / q_cond_i(c_i))
      - on rejection, update p_rem <- norm(max(0, p_rem - q_cond_i))
    Returns exact marginal output distribution total-variation error vs `p_target`
    for `branch_k` in {1, 2, 3} by exact enumeration over all ordered draws!
    """
    n = len(p_target)
    assert n == len(q_draft) and abs(sum(p_target) - 1.0) < 1e-12 and abs(sum(q_draft) - 1.0) < 1e-12
    assert 1 <= branch_k <= n
    out = [0.0] * n
    total_accept = 0.0

    def rec(depth: int, path_prob: float, rem_mask: List[bool], p_rem: List[float],
            q_mass: float) -> None:
        nonlocal total_accept
        if depth == branch_k or q_mass <= 1e-15:
            # Final fallback: sample from current exact residual target p_rem
            s = sum(p_rem)
            if s > 0:
                for t in range(n):
                    out[t] += path_prob * (p_rem[t] / s)
            return
        for c in range(n):
            if not rem_mask[c] or q_draft[c] <= 0.0:
                continue
            q_cond = q_draft[c] / q_mass
            p_draw = path_prob * q_cond
            alpha = min(1.0, p_rem[c] / q_cond) if q_cond > 0 else 0.0
            # Accept c
            out[c] += p_draw * alpha
            total_accept += p_draw * alpha
            # Reject c: update residual target distribution
            rej_prob = p_draw * (1.0 - alpha)
            if rej_prob > 1e-18:
                # Residual law after removing min(p_rem, q_cond_vec) where q_cond_vec is q_draft/q_mass on rem_mask
                unnorm = [max(0.0, p_rem[t] - (q_draft[t] / q_mass if rem_mask[t] else 0.0)) for t in range(n)]
                z = sum(unnorm)
                if z > 1e-18:
                    next_p = [u / z for u in unnorm]
                    rem_mask[c] = False
                    rec(depth + 1, rej_prob, rem_mask, next_p, q_mass - q_draft[c])
                    rem_mask[c] = True
                else:
                    # Residual empty -> cannot happen if sum(p_rem)=sum(q_cond)=1 and alpha<1
                    out[c] += rej_prob

    rec(0, 1.0, [True] * n, list(p_target), 1.0)
    tv = 0.5 * sum(abs(out[t] - p_target[t]) for t in range(n))
    return {"tv_distance": tv, "accept_prob": total_accept, "out_sum": sum(out)}


def verify_hybrid_onehot_sparse_lossless(p_target: Sequence[float],
                                         draft_tok: int) -> Dict[str, float]:
    """Verify exactness of pending_q_sparse one-hot (count=1, id=d, prob=1.0) for suffix tail."""
    n = len(p_target)
    assert 0 <= draft_tok < n and abs(sum(p_target) - 1.0) < 1e-12
    # Accept with prob min(1, p(d) / 1.0) = p(d)
    acc = p_target[draft_tok]
    out = [0.0] * n
    out[draft_tok] += acc
    # Reject with prob 1 - p(d); residual = max(0, p - delta_d) normalized
    z = sum(p_target[t] for t in range(n) if t != draft_tok)
    if z > 0.0:
        for t in range(n):
            if t != draft_tok:
                out[t] += (1.0 - acc) * (p_target[t] / z)
    tv = 0.5 * sum(abs(out[t] - p_target[t]) for t in range(n))
    return {"tv_distance": tv, "accept_prob": acc, "out_sum": sum(out)}


# ---- Complete DSpine2 Draft Round Breakdown (Part A & B) ----

def dspine2_round_breakdown(variant: str, hw: HWConfig, tail_steps: int = 7,
                            bs: int = 1, greedy: bool = True,
                            tree_widths: Sequence[int] | None = None) -> Dict[str, float | int]:
    """Line-by-line launch, copy, sync, RDMA, CPU, and DRAM accounting for one DSpine2 round."""
    assert variant in ("stock_b8", "cand_a", "cand_b1", "cand_b2")
    rows = bs * DSPINE2_BLOCK
    snd_rows = bs * (DSPINE2_BLOCK - 1)
    is_b = variant in ("cand_b1", "cand_b2")
    is_cand_a = variant in ("cand_a", "cand_b1", "cand_b2")
    load_nt = is_b

    # Tree widths: tail_bs[j-1] is number of parallel active branch states at step j
    if tree_widths is not None:
        eff_tail_steps = len(tree_widths)
        mean_tail_bs = sum(tree_widths) / max(1, eff_tail_steps)
    else:
        eff_tail_steps = tail_steps
        mean_tail_bs = float(bs)

    # 1. GPU kernel launches (exact trace from dspine2.cpp + cand_a patch)
    save_pred_k = 20  # aux(7) + swa(9) + scatter(3) + union(1)
    entry_k = 16      # prepare + embed_core + entry_norm_cat + 2*slice + eh + ctx_down + silu + 7*ctx_up + finish
    # Stage 0: hc_attn(1) + pre_norm(1) + attn(11) + post_norm(1) + hc_ffn(1) + moe + post_norm(1) = 16 + moe
    # Stage 1 & 2 (has_spine=true): hc_attn(1) + attn(11) + hc_post(1) + [spine] + hc_ffn(1) + pre_norm(1) + moe + post_norm(1) = 16 + moe
    # Verified from linear.hip:2385-2450 with tier1_fusions=1:
    #   stock_b8 calls moe_route + dedup_schedule_and_quant + 4x dedup_project + dedup_reduce + gate_w = 8 launches/stage
    #   cand_a fuses moe_route into route_schedule_and_quant = 7 launches/stage (-3 total across 3 stages).
    stage_moe = 7 if is_cand_a else 8
    stages_k = MTP_STAGES * (16 + stage_moe)
    spine_k = 2 * 18  # 2 hops: hc_collapse, rms, gate, down, silu_mul, up, res_add, core_head, topk, soft_emb, rms, 2*slice, q/k/v, alibi, slice, write_proj, write_lift
    if is_b and bs > 1:
        # Fused pack/unpack eliminates bs D2D copies in spine and 14*bs in entry
        entry_k += 2
        spine_k += 2
    pass1_k = 2 + (3 if eff_tail_steps > 0 else 0)  # head + topk_local + hoist_norm + paired GU_h
    tail_k = eff_tail_steps * 4  # step_act + down_proj + rms_align + cand_score_shard

    # Sync flag launches (k_signal_seq<<<1,1>>>)
    # Note: even with local argmax + 6B inline_pick_batch, the CPU must wait for
    # the GPU to finish writing {best_score, best_id} to coherent host memory before
    # posting the inline RDMA exchange, so greedy tail still uses 2 sync_producers/step.
    if is_b:
        sync_flags = 2 + 2 + 6 + 8 + 1 + eff_tail_steps * 2
    else:
        sync_flags = 2 + 2 + 6 + 8 + 1 + eff_tail_steps * 2

    gpu_kernels = save_pred_k + entry_k + stages_k + spine_k + pass1_k + tail_k + sync_flags

    # 2. D2D / H2D / D2H copies (exact trace from dspine2.cpp)
    # stock_b8 & cand_a:
    #   save_pred: 1 D2D (hidden_dst, line 1014)
    #   entry: 0 D2D if bs==1 (all_core), 14*bs D2D if bs>1 (lines 1176, 1187)
    #   spine: 0 D2D if bs==1, 2*bs D2D if bs>1 (line 180)
    #   core_ag x2: 2 D2H each (ids+vals, lines 42-44 -> pageable std::vector!) + 2 H2D each (lines 240-242 -> pageable!)
    #   pass1_ag: 2 D2H (lines 1314-1316 -> pageable!)
    #   tail bulk upload: 1 H2D (line 1448 / cand_a compact -> pageable!)
    #   tail loop: host memcpy inside F32HostReduction::finish (CPU, not hipMemcpy)
    if is_b:
        d2d_copies = 1
        h2d_pageable = 0
        d2h_pageable = 0
        h2d_pinned = 1 + (1 if eff_tail_steps > 0 else 0)  # 128B Dspine2State + optional compact IDs
        d2h_pinned = 0  # coherent zero-copy landing buffers for core_ag, pass1_ag, tail_pick
    else:
        d2d_copies = 1 + (14 * bs if bs > 1 else 0) + (2 * bs if bs > 1 else 0)
        d2h_pageable = 2 * 2 + 2  # 6 pageable D2H (core_ag x2, pass1_ag x1)
        h2d_pageable = 2 * 2 + (1 if eff_tail_steps > 0 else 0)  # 5 pageable H2D
        h2d_pinned = 0
        d2h_pinned = 0

    # 3. Host dispatches (graph replay collapses compute between RDMA calls)
    if is_b:
        # 16 segments for entry+3 stages+2 hops+pass1, 3 for save_pred, 1 per tail step
        host_dispatches = 3 + 16 + eff_tail_steps
        graph_segments = 19 + eff_tail_steps
    else:
        host_dispatches = gpu_kernels + d2d_copies + h2d_pageable + d2h_pageable
        graph_segments = 0

    # 4. RDMA collectives & wire bytes
    p1_bytes_per_rank = rows * DSPINE2_PASS1_TOPK * 8
    items: List[Tuple[str, int, int, bool, bool, bool, bool]] = [
        ("save_aux_up", 1, DSPINE2_BLOCK * HIDDEN, True, True, False, False),
        ("save_swa_wkv3", 1, 3 * DSPINE2_BLOCK * KV_DIM, True, True, False, False),
        ("entry_eh_ctx_down", 1, bs * (HIDDEN + 7 * DSPINE2_CTX_RANK), True, True, False, False),
        ("entry_ctx_up7", 1, snd_rows * HIDDEN, True, True, False, False),
        ("stage_attn_wo_b", 3, rows * HIDDEN, True, True, False, False),
        ("stage_moe_top3", 3, rows * HIDDEN, True, True, False, False),
        ("spine_read_up", 2, snd_rows * HIDDEN, True, True, False, False),
        ("spine_core_ag", 2, snd_rows * 16 * 2, True, False, True, False),
        ("spine_pfx_qkv", 2, 3 * rows * DSPINE2_SPINE_DIM, True, True, False, False),
        ("spine_write_proj", 2, snd_rows * HIDDEN, True, True, False, False),
        ("pass1_ag", 1, p1_bytes_per_rank // 4, True, False, True, False),
    ]
    if eff_tail_steps > 0:
        t_bs = int(round(mean_tail_bs))
        items.append(("tail_down_ar", eff_tail_steps, t_bs * HIDDEN, True, True, False, False))
        if is_b:
            if greedy:
                # 1 single 6-byte inline pick per seq replaces BOTH score_red AR AND agree_inline!
                items.append(("tail_inline_pick", eff_tail_steps, t_bs * 6, False, False, False, True))
            else:
                # 12B inline softmax stats + 6B owner pick (still eliminates 4KB+ FP32 AR!)
                items.append(("tail_stats_inline", eff_tail_steps, t_bs * 12, False, False, False, True))
                items.append(("tail_pick_inline", eff_tail_steps, t_bs * 6, False, False, False, True))
        else:
            items.append(("tail_cand_score_ar", eff_tail_steps, t_bs * DSPINE2_PASS1_TOPK, True, False, False, False))
            items.append(("tail_agree_inline", eff_tail_steps, 68, False, False, False, True))
    # slot-0 inline agreement
    items.append(("slot0_agree_inline", 1, 68, False, False, False, True))

    rdma_total_ms = 0.0
    rdma_wire_bytes = 0
    rdma_colls = 0
    rdma_inline = 0
    tail_rdma_ms = 0.0
    for name, count, elems, f32_in, b16_out, is_ag, is_inl in items:
        one_ms, _, wire_b = rdma_ms(elems, f32_in, b16_out, hw, is_ag, is_inl)
        rdma_total_ms += count * one_ms
        rdma_wire_bytes += count * wire_b
        rdma_colls += count
        if is_inl:
            rdma_inline += count
        if name.startswith("tail_"):
            tail_rdma_ms += count * one_ms

    # 5. DRAM time + overlap accounting
    branch_factor = 1.0 + 0.35 * max(0.0, (mean_tail_bs / max(1, bs)) - 1.0)
    dram_info = exact_dspine2_rank0_bytes(hw, eff_tail_steps, bs=bs, load_nt_cand=load_nt,
                                          branch_width_factor=branch_factor)
    eff_bw = hw.dram_gbps * hw.dram_eff * 1e6  # B/ms
    dram_ms = dram_info["total_dram"] / eff_bw
    # Compact candidate kernel in cand-a removes 2/3 wasted waves in k_dspine2_cand_score_shard
    compact_wave_penalty_ms = 0.0 if is_cand_a else 0.014 * eff_tail_steps

    # CPU Pass-1 merge & selection overhead
    cpu_merge_ms = ((hw.merge_unord_us if (greedy or is_b) else hw.radix_sort_us)
                    + (0.0 if is_b else 1.5 * eff_tail_steps)) * 1e-3
    # Existing overlap in dspine2.cpp:1327-1340: tail_gu_h runs concurrently with Pass-1 AG + CPU merge
    p1_ag_ms = rdma_ms(p1_bytes_per_rank // 4, True, False, hw, is_allgather=True)[0]
    tail_guh_ms = dram_info["tail_gu_h_raw"] / eff_bw
    pass1_overlap_ms = min(tail_guh_ms, p1_ag_ms + cpu_merge_ms)

    # Extra overlap in cand_b1/b2: queue save_predecessor aux+swa BEFORE lm_head inline RTT finishes
    save_pred_overlap_ms = 0.14 if is_b else 0.0

    # Launch, copy, sync, and blocking hipStreamSynchronize
    launch_ms = (
        (graph_segments * hw.graph_replay_us + (host_dispatches - graph_segments) * hw.launch_us) * 1e-3
        if is_b else host_dispatches * hw.launch_us * 1e-3
    )
    copy_ms = (h2d_pageable + d2h_pageable) * hw.pageable_copy_us * 1e-3 + (h2d_pinned + d2h_pinned) * hw.pinned_copy_us * 1e-3
    sync_ms = sync_flags * hw.sync_us * 1e-3
    stream_sync_ms = 0.0 if is_cand_a else hw.stream_sync_us * 1e-3  # cand-a removes check_device_error() hipStreamSynchronize

    total_ms = (dram_ms + compact_wave_penalty_ms + rdma_total_ms + cpu_merge_ms + launch_ms + copy_ms
                + sync_ms + stream_sync_ms - pass1_overlap_ms - save_pred_overlap_ms)
    return {
        "variant": variant,
        "gpu_kernels": gpu_kernels,
        "host_dispatches": host_dispatches,
        "graph_segments": graph_segments,
        "d2d_copies": d2d_copies,
        "h2d_pageable": h2d_pageable,
        "d2h_pageable": d2h_pageable,
        "h2d_pinned": h2d_pinned,
        "d2h_pinned": d2h_pinned,
        "sync_flags": sync_flags,
        "stream_syncs": 0 if is_cand_a else 1,
        "rdma_collectives": rdma_colls,
        "rdma_inline_agrees": rdma_inline,
        "rdma_wire_bytes_per_link": rdma_wire_bytes,
        "dram_bytes_per_rank": int(dram_info["total_dram"]),
        "dram_ms": round(dram_ms, 4),
        "compact_wave_penalty_ms": round(compact_wave_penalty_ms, 4),
        "rdma_ms": round(rdma_total_ms, 4),
        "tail_rdma_ms": round(tail_rdma_ms, 4),
        "cpu_merge_ms": round(cpu_merge_ms, 4),
        "launch_ms": round(launch_ms, 4),
        "copy_ms": round(copy_ms, 4),
        "sync_ms": round(sync_ms, 4),
        "stream_sync_ms": round(stream_sync_ms, 4),
        "pass1_overlap_ms": round(pass1_overlap_ms, 4),
        "save_pred_overlap_ms": round(save_pred_overlap_ms, 4),
        "total_ms": round(total_ms, 4),
        "tail_steps": eff_tail_steps,
    }


# ---- Target Pass Cost Model at 131K (stock_b8, cand_a, cand_b1, cand_b2) ----

def target_pass_ms(variant: str, m_total: int, streams: int, alpha_intra: float,
                   hw: HWConfig, ctx: int = 131_072, greedy: bool = True) -> Dict[str, float]:
    """Target 40-layer pass wall time for batch of `m_total` rows across `streams` sequences."""
    eff_bw = hw.dram_gbps * hw.dram_eff * 1e6
    tb = exact_trunk_bytes()
    zip3_b = (tb["zip3_eligible_3r"] / 3.0) * hw.zip3_ratio
    fp8_b = (tb["raw_fp8_3r"] / 3.0) * (hw.hmf8_ratio if hw.use_hmf8 else 1.0)
    fixed_b = zip3_b + fp8_b + tb["raw_fp32_3r"] / 3.0 + tb["raw_bf16_other_3r"] / 3.0
    shared_dram_ms = fixed_b / eff_bw

    m_per = m_total / max(1, streams)
    u = expected_distinct_experts_batch(streams, m_per, alpha_intra)
    exp_b = (tb["routed_w_3r"] / 3.0) + (tb["routed_s_3r"] / 3.0) * hw.hmu2_scale_ratio
    routed_dram_ms = (LAYERS * u * exp_b) / eff_bw

    # 131K KV + Indexer DRAM
    idx_keys_b = (3 * (ctx // 2) + ctx + 4 * min(ctx, CANDIDATE_KEYS)) * KV_KEY_BYTES
    is_cand_a = variant in ("cand_a", "cand_b1", "cand_b2")
    select_local_active = (2 * m_total >= 20) or (is_cand_a and ctx <= 131_072 + INDEX_TOPK and m_total >= 6)
    raw_logits_rw = m_total * (3 * (ctx // 2) + ctx + 4 * min(ctx, CANDIDATE_KEYS)) * 4 * (
        2 if select_local_active else 6
    )
    logits_frac = 0.0 if m_total <= 8 else (0.35 if m_total <= 12 else 0.70)
    kv_dram_b = (idx_keys_b + raw_logits_rw * logits_frac
                 + 8 * min(m_total * INDEX_TOPK, ctx) * KV_LATENT_BYTES
                 + LAYERS * (WINDOW + m_total) * WINDOW_BYTES * 0.25)
    kv_dram_ms = kv_dram_b / eff_bw

    # Target RDMA (exact 65,536 B cutoff in bf16_mode())
    rdma_total_ms = 0.0
    for count, elems, f32_in, b16_out in (
        (1, m_total * HIDDEN, False, True),
        (2, m_total * ENGRAM_OUT, True, True),
        (40, m_total * HIDDEN, False, True),
        (40, m_total * HIDDEN, True, True),
    ):
        rdma_total_ms += count * rdma_ms(elems, f32_in, b16_out, hw)[0]
    head_inl_calls = math.ceil(m_total / (RDMA_MAX_INLINE // 6)) if greedy else 3
    rdma_total_ms += head_inl_calls * (hw.rtt_us * 1e-3 + 0.004)

    # Target launches + graphs + syncs
    # stock_b8: eager 100% at 131K (decode_shape rejects ctx+M > 512)
    # cand_a/b1/b2: 72/80 stages graphed for solo M in 1..16 (40 FFN + 32 non-indexer attn);
    #               8 indexer source attn stages remain eager!
    can_graph = is_cand_a and streams == 1 and 1 <= m_total <= 16
    select_extra = 0 if select_local_active else 41
    eager_kernels = 974 + select_extra  # tier1=1 baseline @131K (AUDIT.md)
    if can_graph:
        # 72 graphed stages + 8 eager indexer attn stages + embed + 2 engram + head + 84 sync flags
        eager_outside = (eager_kernels - 80 * 11) + 8 * 11
        graph_segs = 72
        launch_ms = (graph_segs * hw.graph_replay_us + eager_outside * hw.launch_us) * 1e-3
    else:
        launch_ms = eager_kernels * hw.launch_us * 1e-3

    # 5 pageable stack H2D in stock_b8 vs pinned_meta in cand_a
    meta_copy_ms = (0.0 if is_cand_a else 5 * hw.pageable_copy_us * 1e-3)
    # 1 blocking hipStreamSynchronize in check_device_error() removed by cand_a
    stream_sync_ms = 0.0 if is_cand_a else hw.stream_sync_us * 1e-3
    sync_ms = 84 * hw.sync_us * 1e-3

    # Tree/M>16 penalty check: M>16 leaves kDecodeRows (no long_attn graph, WMMA transition)
    m_gt16_note = 1.0 if m_total <= 16 else 0.0
    total_ms = (shared_dram_ms + routed_dram_ms + kv_dram_ms + rdma_total_ms
                + launch_ms + meta_copy_ms + stream_sync_ms + sync_ms)
    return {
        "u_per_layer": round(u, 3),
        "shared_dram_ms": round(shared_dram_ms, 4),
        "routed_dram_ms": round(routed_dram_ms, 4),
        "kv_dram_ms": round(kv_dram_ms, 4),
        "rdma_ms": round(rdma_total_ms, 4),
        "launch_sync_ms": round(launch_ms + meta_copy_ms + stream_sync_ms + sync_ms, 4),
        "total_ms": round(total_ms, 4),
        "raw_dram_floor_ms": round((fixed_b + LAYERS * u * exp_b + kv_dram_b) / (hw.dram_gbps * 1e6), 4),
        "graphed": int(can_graph),
        "within_kdecode16": int(m_gt16_note),
    }


def _dinkelbach_best_k(w: Workload, variant: str, hw: HWConfig, max_k: int = 8) -> Tuple[int, float, float]:
    """Choose optimal linear draft count k in 1..max_k maximizing E[tau]/T_step."""
    best = (1, 0.0, 0.0)
    for k in range(1, max_k + 1):
        tau = expected_tau_chain(k, w.p1, w.p_tail_decay)
        m_total = (k + 1) * w.streams
        t_tgt = target_pass_ms(variant, m_total, w.streams, w.alpha_intra, hw, greedy=w.greedy)["total_ms"]
        t_drf = float(dspine2_round_breakdown(variant, hw, tail_steps=max(0, k - 1), bs=w.streams, greedy=w.greedy)["total_ms"])
        t_step = t_tgt + t_drf
        tps = (tau / t_step) * 1000.0
        if tps > best[1]:
            best = (k, tps, tau)
    return best


def simulate_workload(w: Workload, variant: str, hw: HWConfig,
                      mode: str = "default") -> Dict[str, object]:
    """Simulate sustained steady-state decode at 131K for (workload, variant, mode)."""
    bs = w.streams

    if variant == "stock_b8":
        # Stock b8 uses fixed k=8 linear (or suffix at pos 0) with min_cum_prob=0.30
        k_ds = 8
        # min_cum_prob=0.30 cuts off tail steps when p1^j < 0.30 (always >=1)
        tail_ds = 1
        cum = 1.0
        for j in range(1, k_ds):
            cum *= w.p1 * (w.p_tail_decay ** (j - 1))
            if cum < 0.30:
                break
            tail_ds = j
        # Verify M = k_ds + 1 if tail_ds == 7 else tail_ds + 2 (slot 0 + tail_ds + bonus)
        eff_drafts = min(k_ds, tail_ds + 1)
        tau_ds = expected_tau_chain(eff_drafts, w.p1, w.p_tail_decay)
        m_ds = (eff_drafts + 1) * bs
        t_ds = (target_pass_ms("stock_b8", m_ds, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"]
                + float(dspine2_round_breakdown("stock_b8", hw, tail_steps=tail_ds, bs=bs, greedy=w.greedy)["total_ms"]))
        # Pos-0 suffix hit bypasses DSpine2 completely
        tau_suf = 1.0 + w.suffix_anchor_len
        m_suf = min(32, int(round(tau_suf + 3))) * bs
        t_suf = target_pass_ms("stock_b8", m_suf, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"] + 0.05
        p_s = w.p_suffix_anchor
        tau = (1 - p_s) * tau_ds + p_s * tau_suf
        t_step = (1 - p_s) * t_ds + p_s * t_suf
        m_avg = (1 - p_s) * m_ds + p_s * m_suf
        floor_ms = target_pass_ms("stock_b8", m_ds, bs, w.alpha_intra, hw, greedy=w.greedy)["raw_dram_floor_ms"]

    elif variant == "cand_a":
        # Same stopping rule (min_cum_prob=0.30) with cand_a runtime optimizations
        k_ds = 8
        tail_ds = 1
        cum = 1.0
        for j in range(1, k_ds):
            cum *= w.p1 * (w.p_tail_decay ** (j - 1))
            if cum < 0.30:
                break
            tail_ds = j
        eff_drafts = min(k_ds, tail_ds + 1)
        tau_ds = expected_tau_chain(eff_drafts, w.p1, w.p_tail_decay)
        m_ds = (eff_drafts + 1) * bs
        t_ds = (target_pass_ms("cand_a", m_ds, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"]
                + float(dspine2_round_breakdown("cand_a", hw, tail_steps=tail_ds, bs=bs, greedy=w.greedy)["total_ms"]))
        tau_suf = 1.0 + w.suffix_anchor_len
        m_suf = min(32, int(round(tau_suf + 3))) * bs
        t_suf = target_pass_ms("cand_a", m_suf, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"] + 0.05
        p_s = w.p_suffix_anchor
        tau = (1 - p_s) * tau_ds + p_s * tau_suf
        t_step = (1 - p_s) * t_ds + p_s * t_suf
        m_avg = (1 - p_s) * m_ds + p_s * m_suf
        floor_ms = target_pass_ms("cand_a", m_ds, bs, w.alpha_intra, hw, greedy=w.greedy)["raw_dram_floor_ms"]

    elif variant == "cand_b1":
        # cand_a + Tier-0 draft latency elimination + optimal Dinkelbach stopping k*
        k_star, _, tau_ds = _dinkelbach_best_k(w, "cand_b1", hw, max_k=8)
        m_ds = (k_star + 1) * bs
        t_ds = (target_pass_ms("cand_b1", m_ds, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"]
                + float(dspine2_round_breakdown("cand_b1", hw, tail_steps=max(0, k_star - 1), bs=bs, greedy=w.greedy)["total_ms"]))
        tau_suf = 1.0 + w.suffix_anchor_len
        m_suf = min(32, int(round(tau_suf + 3))) * bs
        t_suf = target_pass_ms("cand_b1", m_suf, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"] + 0.05
        p_s = w.p_suffix_anchor
        tau = (1 - p_s) * tau_ds + p_s * tau_suf
        t_step = (1 - p_s) * t_ds + p_s * t_suf
        m_avg = (1 - p_s) * m_ds + p_s * m_suf
        floor_ms = target_pass_ms("cand_b1", m_ds, bs, w.alpha_intra, hw, greedy=w.greedy)["raw_dram_floor_ms"]

    elif variant == "cand_b2":
        # Evaluate sub-modes: "2hop_12", "2hop_16", "tree_12", "tree_16", "hybrid", "default" (combined best legal)
        def eval_2hop(target_drafts: int) -> Tuple[float, float, float]:
            # First B=8 pass + second off-distribution chained pass for remaining drafts
            extra = target_drafts - 8
            tau_1 = expected_tau_chain(8, w.p1, w.p_tail_decay)
            p_surv8 = 1.0
            for j in range(8):
                p_surv8 *= w.p1 * (w.p_tail_decay ** j)
            p2h = w.p1 * w.chain_2hop_att
            tau_2 = tau_1 + p_surv8 * (expected_tau_chain(extra, p2h, w.p_tail_decay) - 1.0)
            m_t = (target_drafts + 1) * bs
            t_drf1 = float(dspine2_round_breakdown("cand_b2", hw, tail_steps=7, bs=bs, greedy=w.greedy)["total_ms"])
            # 2nd pass skips save_pred (~0.9ms) but still runs entry+3stages+2hops+pass1+tail
            t_drf2 = float(dspine2_round_breakdown("cand_b2", hw, tail_steps=max(0, extra - 1), bs=bs, greedy=w.greedy)["total_ms"]) * 0.88
            t_t = target_pass_ms("cand_b2", m_t, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"]
            return tau_2, t_t + t_drf1 + t_drf2, float(m_t)

        def eval_tree(budget_drafts: int) -> Tuple[float, float, float]:
            tree = build_optimal_tree(budget_drafts, w.p1, w.p2, w.p3,
                                      w.p_tail_decay, w.off_branch_att, max_depth=8)
            tau_tr = expected_tau_tree(tree)
            # Compute parallel tail batch widths per depth >= 2
            depths: Dict[int, int] = {}
            node_depth: List[int] = []
            for parent, _, _ in tree:
                d = 1 if parent == -1 else node_depth[parent] + 1
                node_depth.append(d)
                depths[d] = depths.get(d, 0) + 1
            tail_widths = [depths[d] * bs for d in sorted(depths) if d >= 2]
            m_t = (budget_drafts + 1) * bs
            t_drf = float(dspine2_round_breakdown("cand_b2", hw, bs=bs, greedy=w.greedy,
                                                  tree_widths=tail_widths)["total_ms"])
            t_t = target_pass_ms("cand_b2", m_t, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"]
            return tau_tr, t_t + t_drf, float(m_t)

        def eval_hybrid(base_drafts: int = 8) -> Tuple[float, float, float]:
            # DSpine2 linear (or Dinkelbach) extended by suffix match starting inside draft j=1..7
            k_star, _, tau_lin = _dinkelbach_best_k(w, "cand_b1", hw, max_k=base_drafts)
            # When a mid-draft suffix match triggers at expected pos j~3.5 (conditional on surviving to j),
            # append suffix_mid_len extra draft tokens up to M=16 (or M=32 on strong match)!
            surv_mid = (w.p1 ** 2.5)
            extra_m = min(16 - (k_star + 1), int(round(w.suffix_mid_len))) if bs == 1 else min(8, int(round(w.suffix_mid_len)))
            extra_m = max(0, extra_m)
            # If mid-suffix hits, extra tokens accepted ~= min(extra_m, suffix_mid_len) * 0.85
            p_hit_mid = w.p_suffix_mid * surv_mid
            tau_ext = tau_lin + min(extra_m, w.suffix_mid_len) * 0.82
            m_no = (k_star + 1) * bs
            m_yes = (k_star + 1 + extra_m) * bs
            t_drf = float(dspine2_round_breakdown("cand_b2", hw, tail_steps=max(0, k_star - 1), bs=bs, greedy=w.greedy)["total_ms"])
            t_no = target_pass_ms("cand_b2", m_no, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"] + t_drf
            t_yes = target_pass_ms("cand_b2", m_yes, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"] + t_drf + 0.02
            return (1 - p_hit_mid) * tau_lin + p_hit_mid * tau_ext, (1 - p_hit_mid) * t_no + p_hit_mid * t_yes, (1 - p_hit_mid) * m_no + p_hit_mid * m_yes

        if mode == "2hop_12":
            tau_ds, t_ds, m_ds = eval_2hop(11)
        elif mode == "2hop_16":
            tau_ds, t_ds, m_ds = eval_2hop(15)
        elif mode == "tree_5":
            tau_ds, t_ds, m_ds = eval_tree(4)
        elif mode == "tree_6":
            tau_ds, t_ds, m_ds = eval_tree(5)
        elif mode == "tree_7":
            tau_ds, t_ds, m_ds = eval_tree(6)
        elif mode == "tree_8":
            tau_ds, t_ds, m_ds = eval_tree(7)
        elif mode == "tree_9":
            tau_ds, t_ds, m_ds = eval_tree(8)
        elif mode == "tree_12":
            tau_ds, t_ds, m_ds = eval_tree(11)
        elif mode == "tree_16":
            tau_ds, t_ds, m_ds = eval_tree(15)
        elif mode == "hybrid":
            tau_ds, t_ds, m_ds = eval_hybrid(8)
        else:
            # Combined cand_b2: pick best legal M<=16 tree/linear config, then fuse mid-draft suffix!
            candidates = [
                ("lin_best", *_dinkelbach_eval(w, "cand_b1", hw)),
                ("tree_5", *eval_tree(4)),
                ("tree_6", *eval_tree(5)),
                ("tree_7", *eval_tree(6)),
                ("tree_9", *eval_tree(8)),
                ("tree_12", *eval_tree(11)),
                ("tree_16", *eval_tree(15)),
            ]
            # Pick best non-suffix base maximizing tok/s
            best_name, best_tau, best_t, best_m = max(candidates, key=lambda x: x[1] / x[2])
            # Layer mid-draft suffix extension on top of best base when budget allows (M <= 16 solo, <=32 strong)
            surv_mid = w.p1 ** 2.5
            p_hit_mid = w.p_suffix_mid * surv_mid
            headroom = max(0, (24 if w.suffix_mid_len >= 10 else 16) - int(round(best_m / bs)))
            extra_m = min(headroom, int(round(w.suffix_mid_len))) if bs == 1 else min(8, int(round(w.suffix_mid_len)))
            tau_ds = best_tau + p_hit_mid * min(extra_m, w.suffix_mid_len) * 0.82
            t_extra = (target_pass_ms("cand_b2", int(best_m) + extra_m * bs, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"]
                       - target_pass_ms("cand_b2", int(best_m), bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"] + 0.02)
            t_ds = best_t + p_hit_mid * t_extra
            m_ds = best_m + p_hit_mid * extra_m * bs
            mode = f"combined({best_name}+suffix)"

        tau_suf = 1.0 + w.suffix_anchor_len
        m_suf = min(32, int(round(tau_suf + 3))) * bs
        t_suf = target_pass_ms("cand_b2", m_suf, bs, w.alpha_intra, hw, greedy=w.greedy)["total_ms"] + 0.05
        p_s = w.p_suffix_anchor
        tau = (1 - p_s) * tau_ds + p_s * tau_suf
        t_step = (1 - p_s) * t_ds + p_s * t_suf
        m_avg = (1 - p_s) * m_ds + p_s * m_suf
        floor_ms = target_pass_ms("cand_b2", max(1, int(round(m_ds))), bs, w.alpha_intra, hw, greedy=w.greedy)["raw_dram_floor_ms"]
    else:
        raise ValueError(f"unknown variant: {variant}")

    stream_tok_s = (tau / t_step) * 1000.0
    agg_tok_s = stream_tok_s * bs
    return {
        "workload": w.name,
        "variant": variant,
        "mode": mode,
        "streams": bs,
        "greedy": w.greedy,
        "m_avg": round(m_avg, 2),
        "tau_per_stream": round(tau, 3),
        "step_ms": round(t_step, 3),
        "raw_target_floor_ms": round(floor_ms, 3),
        "stream_tok_s": round(stream_tok_s, 2),
        "agg_tok_s": round(agg_tok_s, 2),
    }


def _dinkelbach_eval(w: Workload, variant: str, hw: HWConfig) -> Tuple[float, float, float]:
    k_star, tps, tau = _dinkelbach_best_k(w, variant, hw, max_k=8)
    t_step = (tau / tps) * 1000.0
    return tau, t_step, float((k_star + 1) * w.streams)


def default_workloads() -> List[Workload]:
    return [
        Workload("unfamiliar_prose_greedy", p1=0.48, p2=0.17, p3=0.07, p_suffix_anchor=0.02, suffix_anchor_len=8.0, p_suffix_mid=0.04, suffix_mid_len=6.0, streams=1, greedy=True),
        Workload("unfamiliar_prose_sampled", p1=0.46, p2=0.18, p3=0.07, p_suffix_anchor=0.02, suffix_anchor_len=8.0, p_suffix_mid=0.04, suffix_mid_len=6.0, streams=1, greedy=False),
        Workload("unfamiliar_code_greedy", p1=0.68, p2=0.14, p3=0.05, p_suffix_anchor=0.08, suffix_anchor_len=11.0, p_suffix_mid=0.22, suffix_mid_len=9.0, streams=1, greedy=True),
        Workload("unfamiliar_code_sampled", p1=0.66, p2=0.15, p3=0.05, p_suffix_anchor=0.08, suffix_anchor_len=11.0, p_suffix_mid=0.22, suffix_mid_len=9.0, streams=1, greedy=False),
        Workload("editing_greedy", p1=0.80, p2=0.09, p3=0.03, p_suffix_anchor=0.45, suffix_anchor_len=18.0, p_suffix_mid=0.35, suffix_mid_len=14.0, streams=1, greedy=True),
        Workload("concurrent_c2_code", p1=0.68, p2=0.14, p3=0.05, p_suffix_anchor=0.08, suffix_anchor_len=11.0, p_suffix_mid=0.22, suffix_mid_len=9.0, streams=2, greedy=True),
        Workload("concurrent_c4_code", p1=0.68, p2=0.14, p3=0.05, p_suffix_anchor=0.08, suffix_anchor_len=11.0, p_suffix_mid=0.22, suffix_mid_len=9.0, streams=4, greedy=True),
    ]


def run_all(hw: HWConfig | None = None) -> Dict[str, object]:
    if hw is None:
        hw = HWConfig()
    # Part A/B draft-round comparison
    draft_comp = {
        v: dspine2_round_breakdown(v, hw, tail_steps=7, bs=1, greedy=True)
        for v in ("stock_b8", "cand_a", "cand_b1", "cand_b2")
    }
    draft_comp_sampled = {
        v: dspine2_round_breakdown(v, hw, tail_steps=7, bs=1, greedy=False)
        for v in ("stock_b8", "cand_a", "cand_b1")
    }
    # Part C tree vs chain vs 2-hop vs hybrid sweep on unfamiliar_code_greedy
    code_w = default_workloads()[2]
    part_c_sweep = []
    for label, mode in (
        ("b1_lin_best", "b1"),
        ("b2_2hop_12", "2hop_12"),
        ("b2_2hop_16", "2hop_16"),
        ("b2_tree_5", "tree_5"),
        ("b2_tree_6", "tree_6"),
        ("b2_tree_7", "tree_7"),
        ("b2_tree_8", "tree_8"),
        ("b2_tree_9", "tree_9"),
        ("b2_tree_12", "tree_12"),
        ("b2_tree_16", "tree_16"),
        ("b2_hybrid", "hybrid"),
        ("b2_combined", "default"),
    ):
        v = "cand_b1" if mode == "b1" else "cand_b2"
        r = simulate_workload(code_w, v, hw, mode=mode)
        r["label"] = label
        part_c_sweep.append(r)

    # Alpha-persistence sensitivity: when does a compact tree beat linear chain on 384-expert MoE?
    tree_alpha_sens = []
    for alpha in (0.5303, 0.70, 0.85, 0.92):
        wa = Workload("code_alpha", p1=0.68, p2=0.18, p3=0.05, p_suffix_anchor=0.0, p_suffix_mid=0.0, alpha_intra=alpha, streams=1)
        rl = simulate_workload(wa, "cand_b1", hw)
        rt6 = simulate_workload(wa, "cand_b2", hw, mode="tree_6")
        rt9 = simulate_workload(wa, "cand_b2", hw, mode="tree_9")
        tree_alpha_sens.append({
            "alpha": alpha,
            "u8": round(expected_distinct_experts_seq(8, alpha=alpha), 2),
            "lin_m": rl["m_avg"], "lin_tok_s": rl["stream_tok_s"],
            "tree6_tok_s": rt6["stream_tok_s"], "tree9_tok_s": rt9["stream_tok_s"],
        })

    # Full matrix across all workloads x 4 variants
    matrix = []
    for w in default_workloads():
        for v in ("stock_b8", "cand_a", "cand_b1", "cand_b2"):
            matrix.append(simulate_workload(w, v, hw))

    # M=1 non-spec baseline at 131K for reference speedup math
    m1_nonspec_ms = target_pass_ms("stock_b8", 1, 1, 0.5303, hw, greedy=True)["total_ms"]
    # Theoretical HMF8-enabled sensitivity (NOT active in b8/cand-a/cand-b)
    hw_hmf8 = HWConfig(use_hmf8=True)
    hmf8_code_b2 = simulate_workload(code_w, "cand_b2", hw_hmf8)
    # U(9)=25.0 sensitivity check (alpha=0.5882)
    code_u9 = Workload(
        "unfamiliar_code_greedy_u9_25",
        p1=code_w.p1, p2=code_w.p2, p3=code_w.p3,
        p_suffix_anchor=code_w.p_suffix_anchor, suffix_anchor_len=code_w.suffix_anchor_len,
        p_suffix_mid=code_w.p_suffix_mid, suffix_mid_len=code_w.suffix_mid_len,
        streams=1, alpha_intra=0.5882, greedy=True,
    )
    u9_sens = {v: simulate_workload(code_u9, v, hw) for v in ("stock_b8", "cand_a", "cand_b1", "cand_b2")}
    # U(M) curve check
    u_curve = {
        m: {
            "indep_alpha0": round(expected_distinct_experts_seq(m, alpha=0.0), 2),
            "corr_alpha05303": round(expected_distinct_experts_seq(m, alpha=0.5303), 2),
            "corr_u9_25": round(expected_distinct_experts_seq(m, alpha=0.5882), 2),
            "c2_corr": round(expected_distinct_experts_batch(2, m, alpha=0.5303), 2),
            "c4_corr": round(expected_distinct_experts_batch(4, m, alpha=0.5303), 2),
        }
        for m in (1, 4, 8, 9, 12, 16, 24, 32)
    }
    return {
        "m1_nonspec_131k_ms": m1_nonspec_ms,
        "m1_nonspec_131k_tok_s": round(1000.0 / m1_nonspec_ms, 2),
        "draft_round_greedy_bs1_tail7": draft_comp,
        "draft_round_sampled_bs1_tail7": draft_comp_sampled,
        "dspine2_bytes_r0_tail7": exact_dspine2_rank0_bytes(hw, 7, bs=1, load_nt_cand=False),
        "dspine2_bytes_r0_tail7_nt": exact_dspine2_rank0_bytes(hw, 7, bs=1, load_nt_cand=True),
        "part_c_sweep_unfamiliar_code": part_c_sweep,
        "workload_matrix": matrix,
        "hmf8_sensitivity_code_b2": hmf8_code_b2,
        "u9_25_sensitivity_code": u9_sens,
        "tree_alpha_sensitivity": tree_alpha_sens,
        "u_curve": u_curve,
    }


def main() -> None:
    out = run_all()
    print(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
