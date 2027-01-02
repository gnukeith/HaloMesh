#!/usr/bin/env python3
"""Executable step-time and execution inventory model for HaloMesh b8 decode.

Models DeepSeek-V4.1-Flash-1214 (40 text layers, 384 MXFP4 experts/layer top-6,
2 Engram layers, 8 indexer source layers, 4 KV source layers) + DSpine2-b8
drafter on 3x gfx1151 (Strix Halo, 243.60 GB/s DRAM/rank) over the measured
3-node RoCE v2 triangle (51.22 Gb/s duplex, 7.41 us min RTT).

All counts and byte formulas are traced directly from HaloMesh-dspine2 commit
db0143ab (`kernels/runtime/src/{forward,collectives,cp_graph,dspine2,spec,
engine}.cpp`, `runtime_ops.hip`, `kernels/hip/*.hip`, `ops/shard_model.py`).
"""

from __future__ import annotations

from dataclasses import dataclass
import json
import math
from typing import Dict, List, Tuple

# ---- Architecture constants (runtime_internal.hpp:29-78) ----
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
ENGRAM_COLS_PER_RANK = 8
ENGRAM_OUT = HIDDEN * (HC_MULT + 1)  # 25,600
ENGRAM_ROW_SLOT_BYTES = 264  # 256 B E4M3 + 8 B E8M0 (THEORY.md:28)

MTP_STAGES = 3
MTP_EXPERTS = 128
MTP_TOPK = 3
DSPINE2_BLOCK = 8
DSPINE2_TAIL_INTER = 5120
DSPINE2_AUX_RANK = 1024
DSPINE2_CTX_RANK = 512
DSPINE2_TRANS_RANK = 512
DSPINE2_SPINE_DIM = 512
DSPINE2_CORE_K = 8192
DSPINE2_PASS1_TOPK = 1024

WORLD_SIZE = 3
RDMA_TWO_ROUND_CUTOFF = 65_536  # bf16_mode() runtime_internal.hpp:112
RDMA_MAX_INLINE = 96
KV_LATENT_BYTES = 288
KV_KEY_BYTES = 68
WINDOW_BYTES = 528

# ---- Anchors from task brief & measured hardware (THEORY.md, PERF_LEDGER.md) ----
ANCHOR_FIXED_TRUNK_3R = 14_505_089_344
ANCHOR_ROUTED_EXPERT_3R = 18_800_640
ANCHOR_MTP_SHARED_3R = 800_200_000
ANCHOR_MTP_EXPERT_3R = 18_800_640

# Measured node ceilings (PERF_LEDGER.md:3-8)
MEASURED_DRAM_GBPS = 243.60          # hipMalloc 1 GiB streaming read
MEASURED_ROCE_GBPS = 51.22 / 8.0     # 6.4025 GB/s duplex (node-0 rxe + node-1/2 irdma)
MEASURED_MIN_RTT_US = 7.41           # 64 B RTT
MEASURED_TYP_RTT_US = 8.07           # 64 B RTT
MEASURED_AR_20K_BF16_US = 22.2       # midpoint of 21.38-23.06 us (M=1 attn)
MEASURED_AR_120K_BF16_1R_US = 46.49  # V14 1-round
MEASURED_AR_120K_BF16_2R_US = 52.37  # V14 2-round
MEASURED_AR_120K_FP32_US = 95.8      # V14 M=6 FP32 MoE
MEASURED_NVME_ENG_US = 228.0         # Drive 2 io_uring median (L1=227.0, L14=229.1)

# Sensitivity parameters for unmeasured software overheads (explicitly labeled)
DEFAULT_LAUNCH_US = 2.5       # eager HIP dispatch tax/launch (CPU+CP queue bubble)
DEFAULT_SYNC_US = 4.5         # k_signal_seq + coherent host spin-sync poll turnaround
DEFAULT_STREAM_SYNC_US = 18.0 # full hipStreamSynchronize in check_device_error()
DEFAULT_DRAM_EFF = 0.88       # effective fraction of 243.60 GB/s across mixed kernels
DEFAULT_ZIP3_RATIO = 0.70     # typical BF16 lossless ZipServ3b ratio (DFloat11/ZipServ ~70%)
DEFAULT_HMU2_SCALE_RATIO = 0.255  # 2-bit scale + header/exceptions vs raw 8-bit E8M0


@dataclass(frozen=True)
class ModelConfig:
    """Knobs for hardware, compression, routing, and speculative assumptions."""
    dram_gbps: float = MEASURED_DRAM_GBPS
    dram_eff: float = DEFAULT_DRAM_EFF
    roce_gbps: float = MEASURED_ROCE_GBPS
    rtt_us: float = MEASURED_TYP_RTT_US
    launch_us: float = DEFAULT_LAUNCH_US
    sync_us: float = DEFAULT_SYNC_US
    stream_sync_us: float = DEFAULT_STREAM_SYNC_US
    use_zip3: bool = True
    zip3_ratio: float = DEFAULT_ZIP3_RATIO
    use_hmu2: bool = True
    hmu2_scale_ratio: float = DEFAULT_HMU2_SCALE_RATIO
    tier1_fusions: bool = True
    hip_graphs: bool = False
    cp_graph: bool = False
    correlated_moe_factor: float = 1.0  # 1.0 = independent uniform; <1.0 = shared routes
    cpu_reduce_gbps: float = 40.0       # Zen 5 single/multi-core AVX-512 reduce3 est.
    dspine2_tail_steps: int = 7         # j=1..7 (max 7 when min_cum_prob doesn't stop early)
    dspine2_mall_hit_tail_down: float = 0.85  # fraction of tail_down_proj hits in 32 MiB MALL
    committed_toks_per_step: float = 1.0      # overridden per scenario


def compress_ratio(layer: int) -> int:
    if layer < 2 or layer >= LAYERS:
        return 0
    return 2 if layer < 20 else 1


def is_kv_source(layer: int) -> bool:
    return layer in KV_SOURCE_LAYERS


def is_index_source(layer: int) -> bool:
    return layer in INDEX_SOURCE_LAYERS


def is_engram_layer(layer: int) -> bool:
    return layer in ENGRAM_LAYERS


def expected_distinct_experts(m: int, experts: int = EXPERTS, topk: int = TOP_K,
                              corr_factor: float = 1.0) -> float:
    """E[|union of M top-k draws without replacement per row|], independent across rows."""
    p_not_picked = 1.0 - (topk / experts)
    u_ind = experts * (1.0 - p_not_picked ** m)
    return max(float(topk), u_ind * corr_factor)


def split32_extents(dim: int) -> Tuple[int, int, int]:
    """Mirror ops/shard_model.py split32_extents for world_size=3."""
    assert dim % 32 == 0
    blocks = dim // 32
    q, r = divmod(blocks, 3)
    return tuple((q + (1 if i < r else 0)) * 32 for i in range(3))  # type: ignore[return-value]


def exact_trunk_bytes() -> Dict[str, int]:
    """Exact tensor byte breakdown matching ops/shard_model.py:1085-1415."""
    wq_a = QLORA * HIDDEN * 2
    wkv = KV_DIM * HIDDEN * 2
    q_norm = QLORA * 2
    kv_norm = KV_DIM * 2
    sink = HEADS * 4
    wq_b = O_GROUPS * GROUP_ROWS * QLORA * 2
    wo_a = O_GROUPS * OLORA * GROUP_ROWS + (O_GROUPS * OLORA // 32) * (GROUP_ROWS // 32)
    wo_b = HIDDEN * O_GROUPS * OLORA * 2
    gate_w = EXPERTS * HIDDEN * 2
    gate_bias = EXPERTS * 4 * 2  # bias + bias_vl (F32, not zip3-eligible)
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
        LAYERS * wq_b
        + LAYERS * wo_b
        + head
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


def exact_dspine2_bytes() -> Dict[str, int]:
    """DSpine2-b8 tensor bytes (3-rank raw sum) from loader.cpp:264-390 & shard_model.py."""
    # 3 MTP stages: attention weights are ALL FP8+E8M0 (loader.cpp:304-316)
    mtp_attn_fp8 = (
        QLORA * HIDDEN + (QLORA // 32) * (HIDDEN // 32)
        + KV_DIM * HIDDEN + (KV_DIM // 32) * (HIDDEN // 32)
        + O_GROUPS * GROUP_ROWS * QLORA + (O_GROUPS * GROUP_ROWS // 32) * (QLORA // 32)
        + O_GROUPS * OLORA * GROUP_ROWS + (O_GROUPS * OLORA // 32) * (GROUP_ROWS // 32)
        + HIDDEN * O_GROUPS * OLORA + (HIDDEN // 32) * (O_GROUPS * OLORA // 32)
    )
    sh_exp = (2 * MOE_INTER * HIDDEN + HIDDEN * MOE_INTER) + (
        2 * (MOE_INTER // 32) * (HIDDEN // 32) + (HIDDEN // 32) * (MOE_INTER // 32)
    )
    hc_fn = 2 * (24 * HC_MULT * HIDDEN * 4)
    mtp_gate = MTP_EXPERTS * HIDDEN * 2
    aux = (4 * HIDDEN * DSPINE2_AUX_RANK + HIDDEN * DSPINE2_AUX_RANK + HIDDEN * DSPINE2_AUX_RANK) * 2
    swa = 3 * (KV_DIM * HIDDEN * 2)
    entry = (HIDDEN * 2 * HIDDEN + 7 * DSPINE2_CTX_RANK * 2 * HIDDEN + 7 * HIDDEN * DSPINE2_CTX_RANK) * 2
    spine = (2 * (2 * DSPINE2_TRANS_RANK * HIDDEN + 2 * HIDDEN * DSPINE2_TRANS_RANK)
             + 3 * (DSPINE2_SPINE_DIM * HIDDEN)) * 2
    tail_h = 2 * DSPINE2_TAIL_INTER * HIDDEN * 2  # precomputed tail_gu_h (only hidden half)
    tail_down = HIDDEN * DSPINE2_TAIL_INTER * 2
    core_head = DSPINE2_CORE_K * HIDDEN * 2
    head_3r = VOCAB * HIDDEN * 2
    local_inter_max = split32_extents(DSPINE2_TAIL_INTER)[0]  # 1728
    tail_gu_e_cache_per_rank = VOCAB * 2 * local_inter_max * 2
    return {
        "stages_fp8_attn_3r": 3 * mtp_attn_fp8,
        "stages_sh_exp_3r": 3 * sh_exp,
        "stages_hc_fp32_3r": 3 * hc_fn,
        "stages_gate_bf16_3r": 3 * mtp_gate,
        "aux_bf16_3r": aux,
        "swa_bf16_3r": swa,
        "entry_bf16_3r": entry,
        "spine_bf16_3r": spine,
        "core_head_bf16_3r": core_head,
        "tail_h_bf16_3r": tail_h,
        "tail_down_bf16_3r": tail_down,
        "head_bf16_3r": head_3r,
        "tail_gu_e_cache_per_rank": tail_gu_e_cache_per_rank,
        "core_embed_rep_per_rank": DSPINE2_CORE_K * HIDDEN * 2,
        "mtp_expert_3r": (2 * MOE_INTER * HIDDEN // 2 + HIDDEN * MOE_INTER // 2)
                         + (2 * MOE_INTER * (HIDDEN // 32) + HIDDEN * (MOE_INTER // 32)),
    }


def graph_active(m: int, ctx: int, cfg: ModelConfig, multi_slot: bool = False) -> Tuple[bool, str]:
    """Exact mirror of decode_shape() (runtime_internal.hpp:973) & graph_shape() (forward.cpp:1380)."""
    if multi_slot:
        return False, "disabled: multi-slot"
    if m not in (1, 6, 8, 12, 16):
        return False, f"disabled: M={m} not in {{1,6,8,12,16}}"
    if ctx + m > INDEX_TOPK:
        return False, f"disabled: ctx+M={ctx+m} > kIndexTopK(512)"
    if cfg.cp_graph:
        if cfg.tier1_fusions:
            return False, "rejected: engine.cpp:768 forbids tier1 && cp_graph"
        return True, "cp_graph active"
    if cfg.hip_graphs:
        return True, "80-segment hip_graphs active"
    return False, "disabled: flag off"


def count_target_launches(m: int, ctx: int, cfg: ModelConfig, multi_slot: bool = False) -> Dict[str, int]:
    """Exact per-step GPU kernel launch counts on the target 40-layer trunk."""
    t1 = cfg.tier1_fusions
    g_on, _ = graph_active(m, ctx, cfg, multi_slot)
    pair_qkv = (m <= 16)  # forward.cpp:722 (replicated BF16 wq_a & wkv)
    n_slots = m if multi_slot else 1

    # Embed: fill_zero (hipMemsetAsync, not counted as kernel) + embed_gather + expand_hc
    embed_launches = 2

    engram_launches = 0
    hc_launches = 0
    attn_proj_launches = 0
    comp_idx_launches = 0
    kv_prep_mla_launches = 0
    wo_launches = 0
    moe_launches = 0
    post_norm_launches = 0
    sync_flag_launches = 0

    for layer in range(LAYERS):
        if is_engram_layer(layer):
            # dequant_engram_rows + fp8_gemm(wkv) + engram_gate
            engram_launches += 3
            sync_flag_launches += 1  # allreduce_f32_to_bf16 sync_producer

        # HC attn + HC ffn
        for is_ffn in (False, True):
            if t1 and m <= 16:
                hc_launches += 1  # k_hc_proj_sinkhorn<1..16>
            else:
                hc_launches += (2 if m <= 8 else 3)  # k_hc_proj_split(1) or rows+finish(2) + sinkhorn(1)
            # Pre-RMSNorm: layer 0 attn needs hc_pre_rmsnorm; others fused if t1
            if not t1:
                hc_launches += 1
            elif layer == 0 and not is_ffn:
                hc_launches += 1
            elif not is_ffn and is_engram_layer(layer):
                # L1 and L14 break F1a fusion (forward.cpp:1487: !is_engram_layer(layer+1))
                hc_launches += 1

        # Attention projections (wq_a, wkv, q_norm, kv_norm, rope, quant_window, wq_b)
        if pair_qkv and t1:
            # hm_zip3_gemm_pair_bf16 (1) + qnorm_and_pack_window (1) + wq_b (1)
            attn_proj_launches += 3
        elif pair_qkv:
            # pair (1) + q_norm (1) + wq_b (1) + kv_norm (1) + rope (1) + quant_window (1)
            attn_proj_launches += 6
        else:
            attn_proj_launches += 7

        # Compressor + Indexer
        cr = compress_ratio(layer)
        if is_kv_source(layer):
            # comp_wkv (+ comp_wgate if cr==2) + compress_multi/step + idx_wk + idx_k_norm + rope(k) + rope(lat) + table_fill + pack_pages
            comp_idx_launches += (10 if cr == 2 else 8) if multi_slot else (11 if cr == 2 else 9)
        if is_index_source(layer) and (ctx // max(cr, 1)) > INDEX_TOPK:
            n_keys = (ctx + m) // cr
            if layer > CANDIDATE_LAYER:
                n_keys = CANDIDATE_KEYS
            # idx_wq_b + rope_heads + pack_q_index + idx_wproj + scale_round + fill_index_lengths
            comp_idx_launches += 6
            # table_fill_rows/multi_tables + hm_index_iu8
            comp_idx_launches += 2
            # Selection launches (index.hip:496-639)
            if layer > CANDIDATE_LAYER:
                # compact width <= 16,384 -> single select_local launch
                comp_idx_launches += 1
            elif n_keys <= 16_384:
                comp_idx_launches += 1
            else:
                # L2, L8, L14 (65,536) and L20 (131,072)
                if 2 * m >= 20:
                    # select_local<512, 0, false, true> (non-cooperative streaming!)
                    comp_idx_launches += 1
                else:
                    # select_pass: 4*(histogram + cutoff) + count_tiles + tile_offsets + scatter_tiles = 11
                    comp_idx_launches += 11
                    if layer == CANDIDATE_LAYER:
                        # blocks=true: width=16,384 <= 16,384 -> 1 select_local<512,32,true>
                        comp_idx_launches += 1

        # KV prep + sparse MLA
        if multi_slot:
            reuse = layer > 2 and not is_index_source(layer)
            if t1 and (cr == 0 or reuse):
                kv_prep_mla_launches += 1  # k_multi_kv_window_m1
            else:
                kv_prep_mla_launches += 2  # k_multi_kv + k_multi_window
            kv_prep_mla_launches += 1  # hm_sparse_mla
        elif m == 1:
            kv_prep_mla_launches += (1 if t1 else 3)  # k_decode_kv_prep_m1 vs temp+update+build
            kv_prep_mla_launches += 1  # hm_sparse_mla
        else:
            # 1 < m <= kAttnBatchRows
            kv_prep_mla_launches += (2 if t1 else 4)  # direct+ring_idx vs temp+update+build+shared_idx
            kv_prep_mla_launches += 1  # hm_sparse_mla

        # O projection: unpack_fp8 + wo_a + wo_b
        wo_launches += 3
        sync_flag_launches += 1  # wo_b AR sync_producer

        # FFN: gate_w + MoE
        if m == 1:
            moe_launches += 1 + (3 if t1 else 4)  # gate_w + (route_quant + w13_all + w2_routed)
        else:
            # M=4, 8, 16 -> dedup (forward.cpp:1330: fused_dedup active if t1 || !u2)
            moe_launches += 1 + (6 if t1 else 8)
        sync_flag_launches += 1  # MoE AR sync_producer

        # Post HC (fused with next rmsnorm if t1 and not before Engram)
        # Note: attn post always fuses into ffn_norm; ffn post fuses except L0->L1 and L13->L14
        post_norm_launches += 2  # 2 launches total (either hc_post_collapse_rmsnorm x2 or hc_post x2)

    # Embed sync_producer + Head (1 GEMV or fused head_gemv_argmax) + readback sync_producer
    sync_flag_launches += 2
    head_launches = 1 if t1 else 2

    # Note: cp_graph adds 2 k_cp_transfer kernels per collective (83*2 = 166) if active
    cp_transfer_launches = (83 * 2) if (cfg.cp_graph and g_on) else 0
    # Eager host launches: if 80-segment hip_graphs active, 80 segments are replayed (1 graph launch/segment)
    kernel_total = (
        embed_launches + engram_launches + hc_launches + attn_proj_launches
        + comp_idx_launches + kv_prep_mla_launches + wo_launches + moe_launches
        + post_norm_launches + head_launches + sync_flag_launches + cp_transfer_launches
    )
    host_dispatches = kernel_total
    if cfg.hip_graphs and g_on and not cfg.cp_graph:
        # 80 segment replays + outside-graph launches (embed, engram, head, sync flags)
        host_dispatches = 80 + embed_launches + engram_launches + head_launches + sync_flag_launches
    elif cfg.cp_graph and g_on:
        host_dispatches = 1 + head_launches + 1  # 1 graph replay + head

    return {
        "embed": embed_launches,
        "engram": engram_launches,
        "hc": hc_launches,
        "attn_proj": attn_proj_launches,
        "comp_idx": comp_idx_launches,
        "kv_prep_mla": kv_prep_mla_launches,
        "wo": wo_launches,
        "moe": moe_launches,
        "post_norm": post_norm_launches,
        "head": head_launches,
        "sync_flags": sync_flag_launches,
        "cp_transfers": cp_transfer_launches,
        "total_gpu_kernels": kernel_total,
        "host_dispatches": host_dispatches,
        "graph_active": int(g_on),
        "n_slots": n_slots,
    }


def count_dspine2_draft_launches(bs: int, cfg: ModelConfig, greedy: bool = True) -> Dict[str, int]:
    """Per-step GPU kernel launches for save_predecessor + dspine2_draft_batch."""
    t1 = cfg.tier1_fusions
    tail_steps = max(0, min(7, cfg.dspine2_tail_steps))

    # dspine2_save_predecessor (aux_norm_cat, aux_down, rms, aux_gate, silu_sig_mul, aux_up, add_bf16
    # + 3*(rms, slice, swa_wkv) + 3*swa_residual_scatter + union_l32_l36) + 2 sync_flags
    save_pred = 7 + 9 + 3 + 1 + 2

    # Entry (all_core fast path): prepare + embed_from_core + entry_norm_cat +
    # 2*slice + eh_proj + ctx_down + silu_bf16 + 7*ctx_up + entry_finish + 2 sync_flags
    entry = 1 + 1 + 1 + 2 + 1 + 1 + 1 + 7 + 1 + 2

    # 3 stages: each has hc_attn + attn (wq_a, wkv, qnorm_pack, wq_b, rope_heads, ctx, 3x attn, wo_a, wo_b)
    # + post + hc_ffn + moe (gate, route, dedup_sched, dedup_quant, 4x proj, reduce) + post + 2 sync_flags
    stage_hc = 1 if t1 else 3
    stage_attn = 11 if t1 else 14
    stage_moe = 9  # dspine2_moe_top3 calls hm_moe_decode_dedup_u2 without fused route_schedule
    stages = MTP_STAGES * (2 * stage_hc + stage_attn + stage_moe + 2 + 2)
    # Subtract 1 pre_norm skipped on stage 1/2 when t1
    if t1:
        stages -= 1

    # 2 spine hops (stages 1 & 2): hc_collapse + rms + read_gate + read_down + silu_mul + read_up + res_add
    # + core_head + topk_local + soft_embed + rms + 2*slice + q/k/v + alibi_recur + slice + write_proj + write_lift
    # + 4 sync_flags (3 AR + 1 AG D2H)
    spine_hops = 2 * (18 + 4)

    # Pass-1 head + overlapped tail_hoist_norm + paired GU_h (3 launches) + sync_flag
    pass1 = 2 + (3 if tail_steps > 0 else 0) + 1

    # Tail loop (j=1..tail_steps): tail_step_act + tail_down_proj + tail_rms_align + cand_score_shard + 2 sync_flags
    tail = tail_steps * (4 + 2)

    total = save_pred + entry + stages + spine_hops + pass1 + tail
    return {
        "save_pred": save_pred,
        "entry": entry,
        "stages": stages,
        "spine_hops": spine_hops,
        "pass1": pass1,
        "tail": tail,
        "total_gpu_kernels": total,
        "tail_steps": tail_steps,
        "greedy": int(greedy),
        "bs": bs,
    }


def rdma_collective_ms(payload_elems: int, fp32_in: bool, bf16_out: bool,
                       cfg: ModelConfig, is_allgather: bool = False) -> Tuple[float, str, int]:
    """Latency + wire time (ms) for one 3-node RoCE v2 collective.

    Uses the exact 65,536 B cutoff in bf16_mode() (runtime_internal.hpp:112) and
    is anchored to live V14 ar_bench medians (PERF_LEDGER.md:57-61):
    - M=1 BF16 attn (10,240 B in): 22.2 us (21.38-23.06 us)
    - M=6 BF16 attn (61,440 B in, 1R): 46.49 us; (2R): 52.37 us
    - M=6 FP32 MoE  (122,880 B in, 2R): 95.8 us
    """
    in_b = payload_elems * (4 if fp32_in else 2)
    out_b = payload_elems * (2 if bf16_out else 4)
    if is_allgather:
        wire_ms = (in_b / (cfg.roce_gbps * 1e9)) * 1e3
        return cfg.rtt_us * 1e-3 + wire_ms + 0.011, "1R_AG", in_b

    if in_b < RDMA_TWO_ROUND_CUTOFF:
        wire_ms = (in_b / (cfg.roce_gbps * 1e9)) * 1e3
        # Linear host/verbs/rxe+AVX512 reduce slope calibrated to (10240->22.2us, 61440->46.49us)
        reduce_ms = (in_b / (cfg.cpu_reduce_gbps * 1e9)) * 1e3 * 12.6
        total_ms = cfg.rtt_us * 1e-3 + wire_ms + reduce_ms + 0.0093
        return total_ms, "1R", in_b

    # 2-round RS + AG (calibrated to 122,880 B FP32->BF16 ~= 95.8 us on live V14 triangle)
    p1_b = in_b / 3.0
    p2_b = out_b / 3.0
    wire_ms = ((p1_b + p2_b) / (cfg.roce_gbps * 1e9)) * 1e3
    reduce_ms = (in_b / (cfg.cpu_reduce_gbps * 1e9)) * 1e3 * 6.0
    # FP32->BF16 two-round pays extra rxe/CQ + AVX-512 conversion vs pure BF16 two-round
    fixed_2r_ms = 0.052 if fp32_in else 0.030
    total_ms = 2.0 * cfg.rtt_us * 1e-3 + wire_ms + reduce_ms + fixed_2r_ms
    return total_ms, "2R", int(p1_b + p2_b)


def target_rdma_inventory(m: int, cfg: ModelConfig, greedy: bool = True) -> Dict[str, object]:
    """Exact RDMA collective count, modes, and ms for ONE target decode step."""
    items: List[Tuple[str, int, int, bool, bool, bool]] = [
        # (name, count, elems, fp32_in, bf16_out, is_ag)
        ("embed", 1, m * HIDDEN, False, True, False),
        ("engram_wkv", 2, m * ENGRAM_OUT, True, True, False),
        ("attn_wo_b", 40, m * HIDDEN, False, True, False),
        ("moe_ffn", 40, m * HIDDEN, True, True, False),
    ]
    total_ms = 0.0
    total_wire_bytes_per_link = 0
    total_collectives = 0
    details = []
    for name, count, elems, f32_in, b16_out, is_ag in items:
        one_ms, mode, wire_b = rdma_collective_ms(elems, f32_in, b16_out, cfg, is_ag)
        total_ms += count * one_ms
        total_wire_bytes_per_link += count * wire_b
        total_collectives += count
        details.append({
            "name": name, "count": count, "mode": mode,
            "input_bytes": elems * (4 if f32_in else 2),
            "wire_bytes_per_link": wire_b,
            "one_ms": round(one_ms, 5), "total_ms": round(count * one_ms, 4),
        })
    # Head pick exchange
    if greedy:
        inline_calls = math.ceil(m / (RDMA_MAX_INLINE // 6))
        head_ms = inline_calls * (cfg.rtt_us * 1e-3 + 0.004)
        total_ms += head_ms
        total_collectives += inline_calls
        details.append({
            "name": "head_inline_pick", "count": inline_calls, "mode": "INLINE",
            "input_bytes": m * 6, "wire_bytes_per_link": m * 6,
            "one_ms": round(head_ms / inline_calls, 5), "total_ms": round(head_ms, 4),
        })
    else:
        # Sharded unfiltered sampling: 2-3 inline exchanges (stats, residual, bonus)
        inline_calls = 3
        head_ms = inline_calls * (cfg.rtt_us * 1e-3 + 0.004)
        total_ms += head_ms
        total_collectives += inline_calls
        details.append({
            "name": "head_sharded_inline", "count": inline_calls, "mode": "INLINE",
            "input_bytes": m * 12, "wire_bytes_per_link": m * 12,
            "one_ms": round(head_ms / inline_calls, 5), "total_ms": round(head_ms, 4),
        })
    return {
        "collectives": total_collectives,
        "wire_bytes_per_link": total_wire_bytes_per_link,
        "total_ms": total_ms,
        "sync_producer_count": 84,  # embed(1) + engram(2) + attn(40) + moe(40) + head(1)
        "stream_sync_count": 1,     # check_device_error() forward.cpp:2420
        "details": details,
    }


def dspine2_rdma_inventory(bs: int, cfg: ModelConfig) -> Dict[str, object]:
    """Exact RDMA collectives in save_predecessor + dspine2_draft_batch."""
    rows = bs * DSPINE2_BLOCK
    snd_rows = bs * (DSPINE2_BLOCK - 1)
    tail_steps = max(0, min(7, cfg.dspine2_tail_steps))
    p1_bytes_per_rank = rows * DSPINE2_PASS1_TOPK * 8  # id(4) + val(4)

    items: List[Tuple[str, int, int, bool, bool, bool]] = [
        ("save_aux_up", 1, DSPINE2_BLOCK * HIDDEN, True, True, False),
        ("save_swa_wkv3", 1, 3 * DSPINE2_BLOCK * KV_DIM, True, True, False),
        ("entry_eh_ctx_down", 1, bs * (HIDDEN + 7 * DSPINE2_CTX_RANK), True, True, False),
        ("entry_ctx_up7", 1, snd_rows * HIDDEN, True, True, False),
        ("stage_attn_wo_b", 3, rows * HIDDEN, True, True, False),
        ("stage_moe_top3", 3, rows * HIDDEN, True, True, False),
        ("spine_read_up", 2, snd_rows * HIDDEN, True, True, False),
        ("spine_core_ag", 2, snd_rows * 16 * 2, True, False, True),  # 16*(u32+f32)
        ("spine_pfx_qkv", 2, 3 * rows * DSPINE2_SPINE_DIM, True, True, False),
        ("spine_write_proj", 2, snd_rows * HIDDEN, True, True, False),
        ("pass1_ag", 1, p1_bytes_per_rank // 4, True, False, True),
    ]
    if tail_steps > 0:
        items.extend([
            ("tail_down_ar", tail_steps, bs * HIDDEN, True, True, False),
            ("tail_cand_score_ar", tail_steps, bs * DSPINE2_PASS1_TOPK, True, False, False),
        ])

    total_ms = 0.0
    total_wire = 0
    total_colls = 0
    for _, count, elems, f32_in, b16_out, is_ag in items:
        one_ms, _, wire_b = rdma_collective_ms(elems, f32_in, b16_out, cfg, is_ag)
        total_ms += count * one_ms
        total_wire += count * wire_b
        total_colls += count
    # Inline agreements: slot0 agree + 1 per tail step
    inline_cnt = 1 + tail_steps
    total_ms += inline_cnt * (cfg.rtt_us * 1e-3 + 0.004)
    total_colls += inline_cnt
    # Syncs: save_pred(2) + entry(2) + stages(6) + spine(8) + pass1(1) + tail(2*tail_steps)
    sync_cnt = 19 + 2 * tail_steps
    return {
        "collectives": total_colls,
        "wire_bytes_per_link": total_wire,
        "total_ms": total_ms,
        "sync_producer_count": sync_cnt,
        "stream_sync_count": 1,  # forward.cpp:2466
    }


def decompose_step(m: int, ctx: int = 131_072, cfg: ModelConfig | None = None,
                   draft_bs: int = 1) -> Dict[str, object]:
    """Full 6-bucket step-time decomposition at given (M, ctx)."""
    if cfg is None:
        cfg = ModelConfig()
    eff_bw_B_per_ms = cfg.dram_gbps * cfg.dram_eff * 1e6  # GB/s -> B/ms
    tb = exact_trunk_bytes()
    db = exact_dspine2_bytes()

    # (a) Shared / fixed trunk weights per rank
    zip3_bytes = (tb["zip3_eligible_3r"] / 3.0) * (cfg.zip3_ratio if cfg.use_zip3 else 1.0)
    fixed_per_rank = (
        zip3_bytes
        + tb["raw_fp8_3r"] / 3.0
        + tb["raw_fp32_3r"] / 3.0
        + tb["raw_bf16_other_3r"] / 3.0
    )
    shared_dram_ms = fixed_per_rank / eff_bw_B_per_ms

    # (b) Routed MoE weights per rank across 40 layers
    u_per_layer = expected_distinct_experts(m, EXPERTS, TOP_K, cfg.correlated_moe_factor)
    exp_w_per_rank = tb["routed_w_3r"] / 3.0
    exp_s_per_rank = (tb["routed_s_3r"] / 3.0) * (cfg.hmu2_scale_ratio if cfg.use_hmu2 else 1.0)
    exp_per_rank = exp_w_per_rank + exp_s_per_rank
    routed_bytes_per_rank = LAYERS * u_per_layer * exp_per_rank
    routed_dram_ms = routed_bytes_per_rank / eff_bw_B_per_ms

    # (c) 131K MLA / KV + Indexer DRAM traffic per rank
    # Indexer keys (replicated reads from DRAM on all 8 source layers):
    idx_keys_bytes = (
        3 * (ctx // 2) * KV_KEY_BYTES      # L2, L8, L14
        + 1 * ctx * KV_KEY_BYTES           # L20
        + 4 * min(ctx, CANDIDATE_KEYS) * KV_KEY_BYTES  # L24, L28, L32, L36
    )
    # Logits written + re-read across select_pass passes (only spill past MALL at M>=16; model cold fraction)
    raw_logits_rw = m * (3 * (ctx // 2) + ctx + 4 * min(ctx, CANDIDATE_KEYS)) * 4 * (
        2 if 2 * m >= 20 else 6  # 1 pass vs histogram*4 + count + scatter
    )
    logits_dram_frac = 0.0 if m <= 8 else (0.35 if m <= 12 else 0.70)
    idx_logits_dram_bytes = raw_logits_rw * logits_dram_frac

    # Packed KV latents read on 8 index-source layers (up to 512 selected keys/query row)
    # plus sliding window (128 * 528 B) on 40 layers (largely MALL-cached for small M).
    # Uniqueness approximation: distinct selected latents per layer <= min(M*512, ctx)
    packed_latent_bytes = 8 * min(m * INDEX_TOPK, ctx) * KV_LATENT_BYTES
    window_ring_bytes = LAYERS * (WINDOW + m) * WINDOW_BYTES * 0.25  # partial MALL reuse
    kv_dram_bytes = idx_keys_bytes + idx_logits_dram_bytes + packed_latent_bytes + window_ring_bytes
    kv_dram_ms = kv_dram_bytes / eff_bw_B_per_ms

    # (d) RDMA collective latency + wire time (target)
    t_rdma = target_rdma_inventory(m, cfg, greedy=True)
    rdma_ms = float(t_rdma["total_ms"])

    # (e) Kernel launch / graph / host sync tax (target)
    t_launches = count_target_launches(m, ctx, cfg, multi_slot=(m > 1))
    launch_ms = t_launches["host_dispatches"] * cfg.launch_us * 1e-3
    sync_ms = (
        t_rdma["sync_producer_count"] * cfg.sync_us * 1e-3
        + t_rdma["stream_sync_count"] * cfg.stream_sync_us * 1e-3
    )
    overhead_ms = launch_ms + sync_ms

    # (f) Drafter step cost (DSpine2-b8: save_pred + draft_batch)
    d_launches = count_dspine2_draft_launches(draft_bs, cfg, greedy=True)
    d_rdma = dspine2_rdma_inventory(draft_bs, cfg)
    d_zip_fac = cfg.zip3_ratio if cfg.use_zip3 else 1.0
    d_fixed_3r = (
        db["stages_fp8_attn_3r"]
        + db["stages_sh_exp_3r"]
        + db["stages_hc_fp32_3r"]
        + db["stages_gate_bf16_3r"] * d_zip_fac
        + (db["aux_bf16_3r"] + db["swa_bf16_3r"] + db["entry_bf16_3r"]
           + db["spine_bf16_3r"] + db["core_head_bf16_3r"] + db["tail_h_bf16_3r"]) * d_zip_fac
    )
    # 3 MTP stages x top-3 of 128 experts
    u_mtp = expected_distinct_experts(draft_bs * DSPINE2_BLOCK, MTP_EXPERTS, MTP_TOPK,
                                      cfg.correlated_moe_factor)
    d_exp_per_rank = (db["mtp_expert_3r"] / 3.0) * (0.941 + 0.059 * (cfg.hmu2_scale_ratio if cfg.use_hmu2 else 1.0))
    # Pass-1 full head + tail_down_proj (partially MALL-cached across 7 steps) + random tail head gathers
    d_head_pass1_per_rank = (db["head_bf16_3r"] / 3.0) * d_zip_fac
    d_tail_down_per_rank = (db["tail_down_bf16_3r"] / 3.0) * d_zip_fac
    ts = cfg.dspine2_tail_steps
    d_tail_dram_per_rank = ts * (
        d_tail_down_per_rank * (1.0 - cfg.dspine2_mall_hit_tail_down)
        + (DSPINE2_PASS1_TOPK / 3.0) * HIDDEN * 2 * d_zip_fac * 1.15  # random row overhead
    )
    draft_dram_bytes_per_rank = (
        d_fixed_3r / 3.0
        + MTP_STAGES * u_mtp * d_exp_per_rank
        + d_head_pass1_per_rank
        + d_tail_dram_per_rank
    )
    draft_dram_ms = draft_dram_bytes_per_rank / eff_bw_B_per_ms
    draft_overhead_ms = (
        d_launches["total_gpu_kernels"] * cfg.launch_us * 1e-3
        + d_rdma["sync_producer_count"] * cfg.sync_us * 1e-3
        + d_rdma["stream_sync_count"] * cfg.stream_sync_us * 1e-3
    )
    draft_ms = draft_dram_ms + float(d_rdma["total_ms"]) + draft_overhead_ms

    total_ms = shared_dram_ms + routed_dram_ms + kv_dram_ms + rdma_ms + overhead_ms + draft_ms
    return {
        "M": m,
        "ctx": ctx,
        "u_experts_per_layer": round(u_per_layer, 2),
        "bytes_per_rank": {
            "shared_weights": int(fixed_per_rank),
            "routed_moe": int(routed_bytes_per_rank),
            "kv_and_indexer": int(kv_dram_bytes),
            "drafter_weights": int(draft_dram_bytes_per_rank),
            "total": int(fixed_per_rank + routed_bytes_per_rank + kv_dram_bytes + draft_dram_bytes_per_rank),
        },
        "target_launches": t_launches,
        "draft_launches": d_launches,
        "target_rdma_colls": t_rdma["collectives"],
        "draft_rdma_colls": d_rdma["collectives"],
        "total_sync_producer": t_rdma["sync_producer_count"] + d_rdma["sync_producer_count"],
        "total_stream_sync": t_rdma["stream_sync_count"] + d_rdma["stream_sync_count"],
        "ms": {
            "a_shared_weights_dram": round(shared_dram_ms, 3),
            "b_routed_moe_dram": round(routed_dram_ms, 3),
            "c_kv_indexer_dram": round(kv_dram_ms, 3),
            "d_rdma_target": round(rdma_ms, 3),
            "e_launch_and_sync_target": round(overhead_ms, 3),
            "f_drafter_total": round(draft_ms, 3),
            "f_drafter_dram": round(draft_dram_ms, 3),
            "f_drafter_rdma": round(float(d_rdma["total_ms"]), 3),
            "f_drafter_launch_sync": round(draft_overhead_ms, 3),
            "total_step_ms": round(total_ms, 3),
        },
        "graph_note": graph_active(m, ctx, cfg, multi_slot=(m > 1))[1],
    }


def rank_breakthroughs(cfg: ModelConfig | None = None) -> List[Dict[str, object]]:
    """Quantify Top 5 lossless (Tier 0/1) breakthroughs in wall-ms saved per committed token.

    Anchor scenario: solo coding/chat speculative decode (M=8 verify = DSpine2-b8
    block, ctx=131,072, baseline tau=3.0 committed tok/step, correlated=0.55 for
    same-sequence draft rows vs uniform independent routing).
    """
    if cfg is None:
        cfg = ModelConfig(correlated_moe_factor=0.55)
    base = decompose_step(m=8, ctx=131_072, cfg=cfg, draft_bs=1)
    base_ms = float(base["ms"]["total_step_ms"])
    tau_base = 3.0  # PERF_LEDGER.md reports ~2.4-3.1 DSpark; conservative anchor for DSpine2-b8
    base_ms_per_tok = base_ms / tau_base

    results = []

    # 1. Eliminate DSpine2 21-sync tail loop + device-side candidate pick / fused tail (Tier 0)
    # Collapse 7*(tail_down AR + cand_score AR + inline agree) + 2*stream_sync + 7*k_signal_seq
    # Note: keep 1 final verification handoff; fuse tail_step_act + tail_down + rms_align + cand_score
    # and cut tail steps early via confidence stopping (e.g. avg 3.5 steps instead of 7 -> lossless).
    b1_rdma_cut = base["ms"]["f_drafter_rdma"] * 0.45
    b1_sync_cut = base["ms"]["f_drafter_launch_sync"] * 0.55
    b1_dram_cut = (7 - 3.5) * (exact_dspine2_bytes()["tail_down_bf16_3r"] / 3.0 * 0.70 * 0.15
                               + (DSPINE2_PASS1_TOPK / 3.0) * HIDDEN * 2 * 0.70 * 1.15) / (cfg.dram_gbps * cfg.dram_eff * 1e6)
    b1_step_saved = b1_rdma_cut + b1_sync_cut + b1_dram_cut
    results.append({
        "rank_id": "dspine2_tail_collapse",
        "tier": "Tier 0",
        "title": "Collapse DSpine2-b8 tail loop syncs & early-stop (avg 7->3.5 tail steps + device-side pick)",
        "targets": [
            "kernels/runtime/src/dspine2.cpp:1451-1546",
            "kernels/runtime/src/runtime_ops.hip:4447-4475",
            "kernels/runtime/src/forward.cpp:2420,2466",
        ],
        "step_ms_saved": round(b1_step_saved, 3),
        "ms_per_tok_saved": round(b1_step_saved / tau_base, 3),
        "new_step_ms": round(base_ms - b1_step_saved, 3),
    })

    # 2. Speculative tau lift via checkpoint-matched DFly2/DSpine2 draft acceptance (Tier 1)
    # Moving tau from 3.0 -> 5.0 committed tokens/step cuts ALL amortized target+draft weight reads by 40%!
    tau_new = 5.0
    b2_ms_per_tok_saved = base_ms_per_tok - (base_ms / tau_new)
    results.append({
        "rank_id": "tau_3_to_5_drafter",
        "tier": "Tier 1",
        "title": "Raise lossless acceptance tau 3.0 -> 5.0 (DSpine2-b8 tuned / suffix+template hybrid)",
        "targets": [
            "kernels/runtime/src/spec.cpp:1049-1110",
            "kernels/runtime/src/dspine2.cpp:1346-1445",
        ],
        "step_ms_saved": 0.0,
        "ms_per_tok_saved": round(b2_ms_per_tok_saved, 3),
        "new_step_ms": round(base_ms, 3),
    })

    # 3. Extend lossless compression to raw FP32 hc_fn + raw FP8 wo_a/shared_experts/idx_wq_b/MTP-attn (Tier 0)
    tb = exact_trunk_bytes()
    db = exact_dspine2_bytes()
    # Conservative 15% on FP8 (PERF_LEDGER.md:274 notes 15.5% HMF8 assumption) and 25% on FP32 hc_fn
    fp8_raw_per_rank = (tb["raw_fp8_3r"] + db["stages_fp8_attn_3r"] + db["stages_sh_exp_3r"]) / 3.0
    fp32_hc_per_rank = (tb["raw_fp32_3r"] + db["stages_hc_fp32_3r"]) / 3.0
    bytes_saved_b3 = fp8_raw_per_rank * 0.15 + fp32_hc_per_rank * 0.25
    b3_step_saved = bytes_saved_b3 / (cfg.dram_gbps * cfg.dram_eff * 1e6)
    results.append({
        "rank_id": "lossless_fp8_fp32_pack",
        "tier": "Tier 0",
        "title": "Lossless HMF8/exponent-packed FP8 (wo_a, shared, idx_wq_b, MTP attn) + FP32 hc_fn",
        "targets": [
            "ops/shard_model.py:3492-3560",
            "kernels/runtime/src/loader.cpp:1676-1715",
            "kernels/hip/linear.hip:2640-2726",
        ],
        "step_ms_saved": round(b3_step_saved, 3),
        "ms_per_tok_saved": round(b3_step_saved / tau_base, 3),
        "new_step_ms": round(base_ms - b3_step_saved, 3),
    })

    # 4. Device-driven async RDMA / remove 83 blocking host syncs & enable single-graph decode past 512 ctx (Tier 0)
    # Remove decode_shape() 512-token cap + fuse k_signal_seq + remove pageable H2D + overlap post/norm with RDMA
    t_launches = base["target_launches"]
    # Collapsing 83 host syncs + 83 k_signal_seq + ~320 eager dispatch bubbles via AQL/graph + async RDMA
    b4_launch_saved = (t_launches["host_dispatches"] - 83) * cfg.launch_us * 1e-3
    b4_sync_saved = (base["total_sync_producer"] - 83) * 0.0 + 83 * (cfg.sync_us * 0.55) * 1e-3 + cfg.stream_sync_us * 1e-3
    # Conservative: overlap hides ~15% of target RDMA latency via doorbell/async post
    b4_rdma_overlap = base["ms"]["d_rdma_target"] * 0.15
    b4_step_saved = b4_launch_saved + b4_sync_saved + b4_rdma_overlap
    results.append({
        "rank_id": "graph_over_512_async_rdma",
        "tier": "Tier 0",
        "title": "Lift 512-token HIP graph cap + drop k_signal_seq/host-sync & overlap RDMA post/reduce",
        "targets": [
            "kernels/runtime/src/runtime_internal.hpp:973-978",
            "kernels/runtime/src/forward.cpp:1460-1495,2353-2371",
            "kernels/runtime/src/collectives.cpp:395-434",
            "kernels/runtime/src/cp_graph.cpp:99-179",
        ],
        "step_ms_saved": round(b4_step_saved, 3),
        "ms_per_tok_saved": round(b4_step_saved / tau_base, 3),
        "new_step_ms": round(base_ms - b4_step_saved, 3),
    })

    # 5. MoE route/dedup collapse + predictive cross-layer expert prefetch / hardware Gen4 NIC (Tier 0)
    # Collapse 4-launch dedup_project + 3x M=1->M=8 launch gaps; overlap L(l+1) router/expert metadata + E810 Gen3->Gen4 fix on target
    # Using pure software + runtime levers: cut 83% of MoE non-weight overhead & 131K select_pass (11->1 launch via streaming select_local<512,0> at M=1..9!)
    b5_sel_saved = (3 * 10 + 1 * 11) * cfg.launch_us * 1e-3  # 41 wasted select_pass launches at M<10
    b5_moe_meta_saved = LAYERS * 2 * cfg.launch_us * 1e-3    # fuse dedup_project+shared_long pairs
    # Plus DRAM efficiency lift 0.88 -> 0.94 on MoE + shared weights (K-stagger/prefetch/Gen4 E810)
    bw_old = cfg.dram_gbps * cfg.dram_eff * 1e6
    bw_new = cfg.dram_gbps * min(0.95, cfg.dram_eff + 0.06) * 1e6
    w_bytes = base["bytes_per_rank"]["shared_weights"] + base["bytes_per_rank"]["routed_moe"]
    b5_bw_saved = (w_bytes / bw_old) - (w_bytes / bw_new)
    b5_step_saved = b5_sel_saved + b5_moe_meta_saved + b5_bw_saved
    results.append({
        "rank_id": "moe_fusion_and_131k_select",
        "tier": "Tier 0",
        "title": "Fused dedup MoE + streaming select_local<512,0> at M<10 (131K) + MoE DRAM BW 88%->94%",
        "targets": [
            "kernels/hip/index.hip:626-639",
            "kernels/hip/linear.hip:2418-2462",
            "kernels/hip/attention.hip:395-406",
        ],
        "step_ms_saved": round(b5_step_saved, 3),
        "ms_per_tok_saved": round(b5_step_saved / tau_base, 3),
        "new_step_ms": round(base_ms - b5_step_saved, 3),
    })

    results.sort(key=lambda r: float(r["ms_per_tok_saved"]), reverse=True)
    for i, r in enumerate(results, 1):
        r["rank"] = i
        r["baseline_step_ms"] = base_ms
        r["baseline_ms_per_tok"] = round(base_ms_per_tok, 3)
        r["speedup_pct"] = round(100.0 * float(r["ms_per_tok_saved"]) / base_ms_per_tok, 2)
    return results


def main() -> None:
    cfg_t1 = ModelConfig(tier1_fusions=True, correlated_moe_factor=1.0)
    cfg_t0 = ModelConfig(tier1_fusions=False, correlated_moe_factor=1.0)
    report = {
        "commit_audited": "db0143ab",
        "trunk_bytes": exact_trunk_bytes(),
        "dspine2_bytes": exact_dspine2_bytes(),
        "anchor_diff_bytes": ANCHOR_FIXED_TRUNK_3R - exact_trunk_bytes()["total_3r"],
        "scenarios_131k_tier1_on": [decompose_step(m, 131_072, cfg_t1) for m in (1, 4, 8, 16)],
        "scenarios_131k_tier1_off": [decompose_step(m, 131_072, cfg_t0) for m in (1, 4, 8, 16)],
        "scenarios_256ctx_hip_graphs_on": [
            decompose_step(m, 256, ModelConfig(tier1_fusions=True, hip_graphs=True))
            for m in (1, 4, 8, 16)
        ],
        "scenarios_131k_correlated_spec_m8": decompose_step(
            8, 131_072, ModelConfig(tier1_fusions=True, correlated_moe_factor=0.55)
        ),
        "target_rdma_details_m1_m4_m8_m16": {
            str(m): target_rdma_inventory(m, cfg_t1) for m in (1, 4, 8, 16)
        },
        "top5_breakthroughs_m8_131k_tau3": rank_breakthroughs(),
    }
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
