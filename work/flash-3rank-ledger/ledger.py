#!/usr/bin/env python3
"""Unified 3-rank memory-headroom, kit-reconciliation, MALL-cliff, and lossless
online-softmax reduction ledger for Mistral 5 Flash 422B (NemoChonk-422B-A24B).

Stdlib only. Deterministic. Zero model weights, zero GPU/HIP calls, zero local
paths or secrets. Exact integer byte accounting across LD318, LD320, LH390,
LH391, schema-342, routed-363, rank-376, and target-4.log.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import math
import struct
from collections import OrderedDict
from dataclasses import asdict, dataclass
from typing import Any

# ---- Binary units ----
KiB = 1024
MiB = 1024 ** 2
GiB = 1024 ** 3

# ---- Hardware / cluster sizing constants (sizes only, no BW/FLOPS claims) ----
N_RANKS = 3
NODE_RAM_BYTES = 128 * GiB
OS_RESERVE_BYTES = 3 * GiB
USABLE_NODE_BYTES = NODE_RAM_BYTES - OS_RESERVE_BYTES  # 125 GiB
MALL_BYTES = 32 * MiB  # 33,554,432 B
CACHE_LINE_BYTES = 64
ARENA_ALIGN_BYTES = 2 * MiB  # vision_shard.hpp: kArenaAlignBytes

# ---- Flash-52 + MTP blk.52 published geometry (parent-params.json / schema-342) ----
N_RAW_SUBLAYERS = 92
N_TRUNK_BLOCKS = 52
N_GDP_LAYERS = 40
N_MQA_LAYERS = 12
N_DENSE_FFN_LAYERS = 4
N_MOE_LAYERS = 36
N_MTP_LAYERS = 1

DIM = 5632
DENSE_FF = 22528
VOCAB = 262144
N_STREAMS_HC = 3

GDP_HEADS = 40
GDP_K_DIM = 128
GDP_V_DIM = 64
GDP_UPDATES = 3
CONV_KERNEL = 4
CONV_HIST = CONV_KERNEL - 1  # 3
CONV_WIN = 7                 # observed.hpp kConvWin
GDP_CONV_CH = GDP_HEADS * GDP_K_DIM + GDP_HEADS * GDP_K_DIM * GDP_UPDATES + GDP_HEADS * GDP_V_DIM * GDP_UPDATES  # 28,160
GDP_HEADS_RANK0 = 14         # split_even(40, 3) = [14, 13, 13]

MQA_Q_HEADS = 32
MQA_KV_HEADS = 1
MQA_HEAD_DIM = 256
IDX_HEADS = 8
IDX_DIM = 128
IDX_TOP_K = 2048
PAD_ALIGN = 256

N_EXPERTS = 512
TOP_K_EXPERTS = 10
MOE_LATENT = 1536
MOE_FF = 7168
MXFP4_BLK_ELEMS = 32
MXFP4_BLK_BYTES = 17
BLK32_EXP_BYTES = (
    MXFP4_BLK_ELEMS * (MOE_LATENT * MXFP4_BLK_BYTES // MXFP4_BLK_ELEMS)
    + MOE_LATENT * MXFP4_BLK_BYTES
)
EXPERT_BYTES = (
    MOE_FF * (MOE_LATENT * MXFP4_BLK_BYTES // MXFP4_BLK_ELEMS)
    + MOE_LATENT * (MOE_FF * MXFP4_BLK_BYTES // MXFP4_BLK_ELEMS)
)
assert BLK32_EXP_BYTES == 52_224
assert EXPERT_BYTES == 11_698_176
assert 224 * BLK32_EXP_BYTES == EXPERT_BYTES

# ---- Reconciled exact weight totals (schema-342, LD318, LH390, LH391, routed-363) ----
TRUNK_TOTAL_BYTES = 248_561_258_828
TRUNK_ROUTED_BYTES = N_MOE_LAYERS * N_EXPERTS * EXPERT_BYTES  # 215,620,780,032
TRUNK_EMBD_BYTES = VOCAB * DIM * 2                             # 2,952,790,016
TRUNK_OUTPUT_BYTES = VOCAB * DIM * 2                           # 2,952,790,016
TRUNK_BF16_FIXED_SHARED_LD318 = 26_595_295_232                 # 504 tensors (excl. embd & output)
TRUNK_F32_BYTES = 439_603_532                                  # 770 tensors
TRUNK_NON_ROUTED_REPLICATED_BYTES = 230_768_460                # 586 tensors (INCLUDES 100% of mqa_idx!)
TRUNK_NON_ROUTED_SHARDED_BYTES = 29_756_920_320                # 689 tensors (incl. output.weight)
TRUNK_MQA_IDX_TOTAL_BYTES = 158_429_184                        # 84 tensors, ALL inside NON_ROUTED_REPLICATED!
TRUNK_MQA_IDX_SKIPPED_DENSE_BYTES = 141_115_392                # skipped when kv_cap <= 2048
PROBE_SIM_SHARED_BYTES = 29_846_618_444
GGUF_6SHARDS_TOTAL_BYTES = 248_580_531_456
GGUF_META_PAD_BYTES = 19_272_628

# Exact schema-342 unrotated worst-rank non-routed sharded bytes (routed-363)
NON_ROUTED_SHARDED_FIXED_MAX_BYTES = (
    13_931_737_600 * 14 // 40
    + 1_107_296_256 * 11 // 32
    + 1_107_296_256 * 11 // 32
    + 2_906_652_672 * 75 // 224
    + 2_906_652_672 * 75 // 224
    + 2_030_043_136 * 235 // 704
    + 1_776_287_744 * 59 // 176
    + 2_952_790_016 * 2731 // 8192
    + 622_854_144 // 3
    + 415_309_824 * 171 // 512
)
ROTATION_SLACK_BYTES = 32 * MiB  # conservative routed-363 rotation bound
NON_ROUTED_SHARDED_ROT_MAX_BYTES = -(-TRUNK_NON_ROUTED_SHARDED_BYTES // 3) + ROTATION_SLACK_BYTES

# Exact vocab TP3 shard max rank (87,392 of 262,144 rows)
EMBD_TP3_CEIL_BYTES = -(-TRUNK_EMBD_BYTES // 3)
EMBD_TP3_EXACT_MAX_BYTES = 87392 * DIM * 2  # 2731 * 32 = 87,392

# MTP blk.52 unique GGUF tensors (LH390 + schema-342; excludes 2 trunk aliases)
MTP_ROUTED_BYTES = N_EXPERTS * EXPERT_BYTES  # 5,989,466,112
MTP_BF16_BYTES = 526_254_080                 # 11 tensors
MTP_F32_BYTES = 11_881_472                   # 13 tensors
MTP_NON_ROUTED_BYTES = MTP_BF16_BYTES + MTP_F32_BYTES  # 538,135,552
MTP_UNIQUE_GGUF_BYTES = MTP_ROUTED_BYTES + MTP_NON_ROUTED_BYTES  # 6,527,601,664
MTP_IDX_BYTES = 13_202_432                   # 7 tensors inside MTP_NON_ROUTED_BYTES
MTP_ROUTED_S6_ROT_MAX_BYTES = (171 * 75 + 171 * 75 + 170 * 74) * BLK32_EXP_BYTES  # 1,996,523,520
MTP_ROUTED_RING112_BYTES = N_EXPERTS * 112 * BLK32_EXP_BYTES  # 2,994,733,056

# Vision projector (mmproj BF16, gg-tree.json)
VISION_MMPROJ_BYTES = 3_430_539_264
VISION_TP3_CEIL_BYTES = -(-VISION_MMPROJ_BYTES // 3)

# target-4.log observed native replay constants (4-pos BOS+3, 36 MoE layers, 0 ties)
TARGET4_UNIQUE_SUM = 1133
TARGET4_M4_LOGICAL_BYTES = 43_100_651_852
TARGET4_SERIAL_LOGICAL_BYTES = 136_231_712_048
TARGET4_READ_BYTES = 43_100_658_228
TARGET4_LOW_MEM_AVAIL_BYTES = (3_389_706_240, 4_793_499_648, 4_790_083_584)

# Cache bytes per token per layer
KV_F16_B = (MQA_HEAD_DIM + MQA_HEAD_DIM) * 2   # 1,024 B
IDX_F16_B = IDX_DIM * 2                         # 256 B
IDX_F32_B = IDX_DIM * 4                         # 512 B
KV_FP8S_B = (MQA_HEAD_DIM + MQA_HEAD_DIM) + 16  # 528 B (unverified: no GGUF scales)
IDX_FP8S_B = IDX_DIM + 4                        # 132 B (unverified: no GGUF scales)

# ld272 per-cell metadata (8B pos + 32B 256-seq bitset + 4B marker = 44B/cell)
META_CELL_B = 44

# GDP FP32 state bytes (40L full)
GDP_S_RECT_40L_BYTES = N_GDP_LAYERS * GDP_HEADS * GDP_V_DIM * GDP_K_DIM * 4  # 52,428,800
GDP_S_SQ_40L_BYTES = N_GDP_LAYERS * GDP_HEADS * GDP_K_DIM * GDP_K_DIM * 4    # 104,857,600
GDP_CONV_HIST3_40L_BYTES = N_GDP_LAYERS * GDP_CONV_CH * CONV_HIST * 4        # 13,516,800
GDP_CONV_WIN7_40L_BYTES = N_GDP_LAYERS * GDP_CONV_CH * CONV_WIN * 4          # 31,539,200
GDP_JOURNAL_TOK_40L_BYTES = N_GDP_LAYERS * GDP_HEADS * (GDP_UPDATES * (GDP_K_DIM + GDP_V_DIM + 1) + 1) * 4  # 3,712,000
GDP_JOURNAL_2BANK_M4_40L_BYTES = 2 * 4 * GDP_JOURNAL_TOK_40L_BYTES           # 29,696,000
GDP_OBS_CKPT_40L_BYTES = GDP_S_RECT_40L_BYTES + GDP_CONV_WIN7_40L_BYTES + GDP_JOURNAL_2BANK_M4_40L_BYTES  # 113,664,000
GDP_SNAP5_SQ_40L_BYTES = 5 * (GDP_S_SQ_40L_BYTES + GDP_CONV_HIST3_40L_BYTES)  # 591,872,000

# b8 runtime registered gather pool & RDMA constants
B8_K_GATHER_BYTES = 4096 * 1280 * 2  # 10,485,760 B (10 MiB)
ROCE_PKT_HDR_L1 = 82
ROCE_MSG_HDR = 20
DEFAULT_FRAG_CUSHION_BYTES = 512 * MiB
FLAT_SCRATCH_POOL_BYTES = 2 * GiB
RDMA_CTRL_SIGNALS_BYTES = 16 * MiB

# Double-count bug present in lh391-kit/analyze_lh391.py:640
LH391_DOUBLE_COUNTED_IDX_BYTES = (TRUNK_MQA_IDX_TOTAL_BYTES * 2) // 3  # 105,619,456 B


def ceil_div(a: int, b: int) -> int:
    if b <= 0:
        raise ValueError("divisor must be positive")
    return (a + b - 1) // b if a > 0 else 0


def align_up(x: int, align: int = 64) -> int:
    if x < 0 or align <= 0:
        raise ValueError("x must be >= 0 and align > 0")
    return ((x + align - 1) // align) * align


def pad_up_256(x: int) -> int:
    return align_up(x, PAD_ALIGN) if x > 0 else 0


def pinned_n_kv(used_max_p1: int, kv_cap: int) -> int:
    if used_max_p1 < 0:
        raise ValueError("used_max_p1 must be >= 0")
    if used_max_p1 > kv_cap:
        raise ValueError(f"KvCapacityExceeded: used_max_p1={used_max_p1} > kv_cap={kv_cap}")
    return min(kv_cap, max(PAD_ALIGN, pad_up_256(used_max_p1)))


def rocev2_l1_bytes(payload: int, mtu: int = 4096) -> int:
    if payload <= 0:
        return 0
    pkts = ceil_div(payload, mtu)
    return payload + pkts * ROCE_PKT_HDR_L1 + ROCE_MSG_HDR


def ld272_meta_bytes(n_cells: int, n_layers: int = 1) -> int:
    if n_cells < 0 or n_layers < 0:
        raise ValueError("counts must be non-negative")
    return n_layers * (n_cells * META_CELL_B + ceil_div(n_cells, 64) * 8)


def ld320_arena_breakdown(rank: int, num_experts: int = 36, top_k: int = 10, m: int = 4) -> dict[str, int]:
    """Exact replica of ld320-kit/flash_ld320_harness.hpp make_shard_layout()."""
    if rank not in (0, 1, 2):
        raise ValueError("rank must be 0, 1, or 2")
    if not (1 <= m <= 4) or not (1 <= top_k <= 10) or num_experts < top_k:
        raise ValueError("invalid LD320 geometry")
    n_rank = (2400, 2400, 2368)[rank]
    k_w1 = MOE_LATENT
    n_w2 = MOE_LATENT
    pp1 = (n_rank // 16) * (k_w1 // 32)
    pp2 = (n_w2 // 16) * (n_rank // 32)
    w1_b = num_experts * pp1 * 272
    w2_b = num_experts * pp2 * 272
    x_b = m * k_w1 * 4
    ids_b = m * top_k * 4
    wts_b = m * top_k * 4

    off = 0
    for b in (w1_b, w2_b, x_b, ids_b, wts_b):
        off = align_up(off, 64) + b
    tbase = align_up(off, 64)

    mid_b = m * top_k * n_rank * 4
    slot_b = m * top_k * n_w2 * 4
    out_b = m * n_w2 * 4
    err_b = 64
    toff = 0
    for tb in (mid_b, slot_b, out_b, err_b):
        toff = align_up(toff, 64) + 64
        toff = align_up(toff, 64) + tb
        toff = align_up(toff, 64) + 64
    t_bytes = align_up(toff, 64)
    total = align_up(tbase + t_bytes, 64)
    weight_b = w1_b + w2_b
    return {
        "rank": rank,
        "n_rank": n_rank,
        "num_experts": num_experts,
        "pp1": pp1,
        "pp2": pp2,
        "weight_bytes": weight_b,
        "input_staging_bytes": tbase - weight_b,
        "target_and_guard_bytes": t_bytes,
        "non_weight_staging_bytes": total - weight_b,
        "total_arena_bytes": total,
    }


def reconcile_all_kits() -> dict[str, Any]:
    """Verify exact 0 B residual reconciliation across all source kits."""
    # 1. Trunk 1,348 tensors (two orthogonal partitions -> identical total)
    by_dtype = (
        TRUNK_ROUTED_BYTES
        + TRUNK_EMBD_BYTES
        + TRUNK_OUTPUT_BYTES
        + TRUNK_BF16_FIXED_SHARED_LD318
        + TRUNK_F32_BYTES
    )
    by_split = (
        TRUNK_ROUTED_BYTES
        + TRUNK_EMBD_BYTES
        + TRUNK_NON_ROUTED_REPLICATED_BYTES
        + TRUNK_NON_ROUTED_SHARDED_BYTES
    )
    # 2. LD318 + probe-sim.log exact match
    probe_shared_calc = (
        TRUNK_BF16_FIXED_SHARED_LD318
        + TRUNK_F32_BYTES
        + TRUNK_OUTPUT_BYTES
        - TRUNK_MQA_IDX_SKIPPED_DENSE_BYTES
        + 4 * DIM * 2
    )
    # 2b. Trunk indexer schema exact check (prevents silent drift of double-count term)
    mqa_idx_1l_schema = (
        DIM * 4 * 2
        + DIM * (IDX_HEADS * IDX_DIM) * 2
        + DIM * IDX_HEADS * 4
        + DIM * IDX_DIM * 2
        + IDX_DIM * 4 * 2
    )
    mqa_idx_12l_schema = N_MQA_LAYERS * mqa_idx_1l_schema
    # 3. target-4.log exact match (36 MoE layers, u_sum=1133)
    target4_m4_calc = PROBE_SIM_SHARED_BYTES + TARGET4_UNIQUE_SUM * EXPERT_BYTES
    target4_serial_calc = 4 * (PROBE_SIM_SHARED_BYTES - 4 * DIM * 2) + 4 * DIM * 2 + 1440 * EXPERT_BYTES
    # 4. LH390 MTP blk.52 exact match
    mtp_sum = MTP_ROUTED_BYTES + MTP_BF16_BYTES + MTP_F32_BYTES
    # 5. GGUF 6-shard container exact match
    gguf_calc = TRUNK_TOTAL_BYTES + GGUF_META_PAD_BYTES
    # 6. LD320 rank arenas
    ld320_r0 = ld320_arena_breakdown(0, 36)
    ld320_r2 = ld320_arena_breakdown(2, 36)
    # 7. routed-363 & LH391 139,264 anchor reconciliation
    r363_fixed_no_state = (
        NON_ROUTED_SHARDED_ROT_MAX_BYTES
        + TRUNK_NON_ROUTED_REPLICATED_BYTES
        + EMBD_TP3_CEIL_BYTES
        + (-(-MTP_UNIQUE_GGUF_BYTES // 3))
        + VISION_TP3_CEIL_BYTES
        + GGUF_META_PAD_BYTES
        + FLAT_SCRATCH_POOL_BYTES
    )
    kv_139k = N_MQA_LAYERS * 139_264 * KV_F16_B
    idx_f32_139k = N_MQA_LAYERS * 139_264 * IDX_F32_B
    idx_f16_139k = N_MQA_LAYERS * 139_264 * IDX_F16_B
    mtp_kv_139k = 139_264 * KV_F16_B
    mtp_idx_f32_139k = 139_264 * IDX_F32_B
    mtp_idx_f16_139k = 139_264 * IDX_F16_B
    r363_state = kv_139k + idx_f32_139k + mtp_kv_139k + mtp_idx_f32_139k + (GDP_SNAP5_SQ_40L_BYTES * GDP_HEADS_RANK0) // GDP_HEADS
    lh391_state_no_dup = (
        (kv_139k + idx_f16_139k + 2) // 3
        + (mtp_kv_139k + mtp_idx_f16_139k + 2) // 3
        + N_MQA_LAYERS * 4 + 4
        + (GDP_OBS_CKPT_40L_BYTES * GDP_HEADS_RANK0) // GDP_HEADS
    )
    lh391_state_with_bug = lh391_state_no_dup + LH391_DOUBLE_COUNTED_IDX_BYTES
    routed_ring112 = (TRUNK_ROUTED_BYTES * 3) // 6

    residuals = {
        "trunk_by_dtype_minus_total": by_dtype - TRUNK_TOTAL_BYTES,
        "trunk_by_split_minus_total": by_split - TRUNK_TOTAL_BYTES,
        "probe_shared_minus_log": probe_shared_calc - PROBE_SIM_SHARED_BYTES,
        "target4_m4_minus_log": target4_m4_calc - TARGET4_M4_LOGICAL_BYTES,
        "target4_serial_minus_log": target4_serial_calc - TARGET4_SERIAL_LOGICAL_BYTES,
        "mtp_sum_minus_unique_gguf": mtp_sum - MTP_UNIQUE_GGUF_BYTES,
        "gguf_6shards_minus_total": gguf_calc - GGUF_6SHARDS_TOTAL_BYTES,
        "ld320_r0_minus_report": ld320_r0["total_arena_bytes"] - 141_684_672,
        "ld320_r2_minus_report": ld320_r2["total_arena_bytes"] - 139_799_488,
        "trunk_mqa_idx_minus_schema": TRUNK_MQA_IDX_TOTAL_BYTES - mqa_idx_12l_schema,
    }
    if any(v != 0 for v in residuals.values()):
        raise AssertionError(f"Non-zero kit reconciliation residual: {residuals}")

    return {
        "residuals_bytes": residuals,
        "ld320_r0_u36": ld320_r0,
        "ld320_r2_u36": ld320_r2,
        "anchor_139264_ring112_r363_headroom_b": USABLE_NODE_BYTES - (r363_fixed_no_state + r363_state + routed_ring112),
        "anchor_139264_ring112_lh391_bug_headroom_b": USABLE_NODE_BYTES - (r363_fixed_no_state + lh391_state_with_bug + routed_ring112),
        "anchor_139264_ring112_corrected_headroom_b": USABLE_NODE_BYTES - (r363_fixed_no_state + lh391_state_no_dup + routed_ring112),
        "lh391_double_counted_idx_bytes": LH391_DOUBLE_COUNTED_IDX_BYTES,
    }


@dataclass(frozen=True)
class RankBudget:
    layout: str
    kv_mode: str
    routed_mode: str
    mtp_routed_mode: str
    n_ctx: int
    pinned_cap: int
    concurrent_streams: int
    # Weights (exact worst-rank bytes)
    w_trunk_routed: int
    w_trunk_non_routed_sharded: int
    w_trunk_non_routed_replicated: int
    w_trunk_embd: int
    w_mtp_routed: int
    w_mtp_non_routed: int
    w_vision: int
    w_gguf_meta_pad: int
    # Per-stream runtime state (total across C streams)
    s_trunk_kv: int
    s_trunk_idx: int
    s_trunk_meta: int
    s_trunk_gdp_and_journal: int
    s_mtp_kv: int
    s_mtp_idx: int
    s_mtp_meta: int
    s_mtp_pending_and_ctrl: int
    # RDMA / scratch / staging (itemized, non-overlapping)
    sc_ld320_non_weight: int
    sc_activations_and_logits: int
    sc_idx_scores_1l: int
    sc_rdma_gather_pingpong: int
    sc_cp3_merge_staging: int
    sc_rdma_ctrl_signals: int
    sc_prefill_pool_extra: int
    # Fragmentation & alignment
    frag_arena_align_2m: int
    frag_cushion: int
    # Totals
    weights_total: int
    state_total: int
    scratch_total: int
    frag_total: int
    os_reserve: int
    total_allocated_incl_reserve: int
    headroom_bytes: int
    fits: bool
    quarantined: bool
    note: str


def compute_rank_budget(
    *,
    routed_mode: str,
    kv_mode: str,
    n_ctx: int,
    concurrent_streams: int,
    mtp_routed_mode: str | None = None,
    idx_dtype: str = "f16",
    scales_verified: bool = False,
    vision_tp3: bool = True,
    frag_cushion_bytes: int = DEFAULT_FRAG_CUSHION_BYTES,
    scratch_mode: str = "itemized_plus_prefill_2g",
    use_pinned_m4_cap: bool = True,
) -> RankBudget:
    """Compute exact worst-rank 128 GiB budget with 0 B double-count/omission."""
    if routed_mode not in ("S6_1x", "Ring112_15x", "L1_TP3_fix_1x"):
        raise ValueError(f"unsupported routed_mode: {routed_mode}")
    if kv_mode not in ("replicated_f16", "cp3_f16", "cp3_fp8s_unverified", "replicated_f16_f32idx"):
        raise ValueError(f"unsupported kv_mode: {kv_mode}")
    if idx_dtype not in ("f16", "f32", "fp8s"):
        raise ValueError(f"unsupported idx_dtype: {idx_dtype}")
    if concurrent_streams not in (1, 2, 4):
        raise ValueError(f"concurrent_streams must be 1, 2, or 4 (got {concurrent_streams})")
    if n_ctx <= 0 or n_ctx > 1_048_576:
        raise ValueError(f"invalid n_ctx: {n_ctx}")
    if kv_mode == "cp3_fp8s_unverified" and not scales_verified:
        quarantined = True
    elif kv_mode == "cp3_fp8s_unverified" and scales_verified:
        raise ValueError("FP8+s KV/idx scales are not verified in GGUF metadata")
    else:
        quarantined = False

    if mtp_routed_mode is None:
        mtp_routed_mode = "1.0x" if routed_mode != "Ring112_15x" else "1.5x"
    if mtp_routed_mode not in ("1.0x", "1.5x"):
        raise ValueError(f"unsupported mtp_routed_mode: {mtp_routed_mode}")

    if scratch_mode not in ("decode_only", "itemized_plus_prefill_2g", "flat_2g_r363"):
        raise ValueError(f"unsupported scratch_mode: {scratch_mode}")

    # Pinned M4 round capacity (pos = n_ctx, verify 4 tokens -> used_max_p1 = n_ctx + 4)
    if use_pinned_m4_cap:
        cap = pad_up_256(n_ctx + 4)
    else:
        cap = pad_up_256(n_ctx)

    c = concurrent_streams

    # --- 1. Weights (exact worst-rank, 0 B overlap) ---
    if routed_mode == "S6_1x":
        w_trunk_routed = TRUNK_ROUTED_BYTES // 3
    elif routed_mode == "Ring112_15x":
        w_trunk_routed = (TRUNK_ROUTED_BYTES * 3) // 6
    else:  # L1_TP3_fix_1x (unrotated 75/224 worst rank)
        w_trunk_routed = 75 * N_EXPERTS * N_MOE_LAYERS * BLK32_EXP_BYTES

    w_trunk_nr_sharded = NON_ROUTED_SHARDED_ROT_MAX_BYTES
    # TRUNK_NON_ROUTED_REPLICATED_BYTES already includes 100% of trunk indexer.* (158,429,184 B)!
    w_trunk_nr_repl = TRUNK_NON_ROUTED_REPLICATED_BYTES
    w_trunk_embd = EMBD_TP3_EXACT_MAX_BYTES

    if mtp_routed_mode == "1.0x":
        w_mtp_routed = MTP_ROUTED_S6_ROT_MAX_BYTES
    else:
        w_mtp_routed = MTP_ROUTED_RING112_BYTES

    is_cp3 = kv_mode.startswith("cp3_")
    if is_cp3:
        # Replicate MTP blk.52 indexer (13,202,432 B) while sharding remaining MTP non-routed.
        w_mtp_nr = ceil_div(MTP_NON_ROUTED_BYTES - MTP_IDX_BYTES, 3) + MTP_IDX_BYTES
    else:
        w_mtp_nr = ceil_div(MTP_NON_ROUTED_BYTES, 3)

    w_vision = VISION_TP3_CEIL_BYTES if vision_tp3 else VISION_MMPROJ_BYTES
    w_meta_pad = GGUF_META_PAD_BYTES

    weights_total = (
        w_trunk_routed + w_trunk_nr_sharded + w_trunk_nr_repl + w_trunk_embd
        + w_mtp_routed + w_mtp_nr + w_vision + w_meta_pad
    )

    # --- 2. Per-stream runtime state (scaled by C) ---
    if kv_mode == "cp3_fp8s_unverified":
        kv_b, idx_b = KV_FP8S_B, IDX_FP8S_B
    elif kv_mode == "replicated_f16_f32idx":
        kv_b, idx_b = KV_F16_B, IDX_F32_B
    elif idx_dtype == "f32":
        kv_b, idx_b = KV_F16_B, IDX_F32_B
    else:
        kv_b, idx_b = KV_F16_B, IDX_F16_B

    cells_per_rank = ceil_div(cap, 3) if is_cp3 else cap
    s_trunk_kv = c * N_MQA_LAYERS * cells_per_rank * kv_b
    s_trunk_idx = c * N_MQA_LAYERS * cells_per_rank * idx_b
    s_trunk_meta = c * ld272_meta_bytes(cells_per_rank, N_MQA_LAYERS)
    s_trunk_gdp = c * ((GDP_OBS_CKPT_40L_BYTES * GDP_HEADS_RANK0) // GDP_HEADS)

    # MTP blk.52 has fp8_kv_cache=false (F16 KV always); idxK matches trunk mode.
    s_mtp_kv = c * cells_per_rank * KV_F16_B
    mtp_idx_b = IDX_F32_B if kv_mode == "replicated_f16_f32idx" else (IDX_FP8S_B if kv_mode == "cp3_fp8s_unverified" else idx_b)
    s_mtp_idx = c * cells_per_rank * mtp_idx_b
    s_mtp_meta = c * ld272_meta_bytes(cells_per_rank, N_MTP_LAYERS)
    # pending_h (5632 * 4 = 22,528 B) + 128 B control/verify staging (rounded 64B)
    s_mtp_ctrl = c * (DIM * 4 + 128)

    state_total = (
        s_trunk_kv + s_trunk_idx + s_trunk_meta + s_trunk_gdp
        + s_mtp_kv + s_mtp_idx + s_mtp_meta + s_mtp_ctrl
    )

    # --- 3. RDMA / scratch / staging (itemized, non-overlapping) ---
    ld320_nw = ld320_arena_breakdown(0, 36)["non_weight_staging_bytes"]
    sc_ld320 = c * ld320_nw
    # T=4 HC residual (4*3*5632*4) + dense FFN scratch (2*4*22528*4) + logits (4*262144*4)
    sc_act_logits = c * (4 * N_STREAMS_HC * DIM * 4 + 2 * 4 * DENSE_FF * 4 + 4 * VOCAB * 4)
    sc_idx_scores = c * (4 * cells_per_rank * 4)  # 1L M4 active scorer buffer
    sc_gather = 2 * B8_K_GATHER_BYTES  # ping-pong 2 x 10 MiB registered RDMA gather pool
    # CP3 merge receive staging (3 ranks x (top-2048 65,536 B + FD/chain O,m,l 132,096 B))
    # + q[32,256] F32 AllGather buffer (131,072 B) for 1L M4
    sc_cp3_merge = c * (3 * (4 * IDX_TOP_K * 8 + 4 * MQA_Q_HEADS * (MQA_HEAD_DIM + 2) * 4) + 4 * MQA_Q_HEADS * MQA_HEAD_DIM * 4) if is_cp3 else 0
    sc_rdma_ctrl = RDMA_CTRL_SIGNALS_BYTES

    itemized_decode_scratch = sc_ld320 + sc_act_logits + sc_idx_scores + sc_gather + sc_cp3_merge + sc_rdma_ctrl
    if scratch_mode == "decode_only":
        sc_prefill_extra = 0
    elif scratch_mode == "flat_2g_r363":
        sc_prefill_extra = max(0, FLAT_SCRATCH_POOL_BYTES - itemized_decode_scratch)
    else:
        # Preserve full 2 GiB total prefill/runtime headroom pool (never double-count decode buffers inside 2 GiB)
        sc_prefill_extra = max(0, FLAT_SCRATCH_POOL_BYTES - itemized_decode_scratch)

    scratch_total = itemized_decode_scratch + sc_prefill_extra

    # --- 4. Fragmentation & 2 MiB arena alignment ---
    # Separate arenas: trunk_w, mtp_w, vision_w, gdp_state, scratch/rdma, plus per-stream KV/idx pool
    n_arenas = 5 + c
    frag_align = n_arenas * ARENA_ALIGN_BYTES
    frag_total = frag_align + frag_cushion_bytes

    total_incl_res = weights_total + state_total + scratch_total + frag_total + OS_RESERVE_BYTES
    headroom = NODE_RAM_BYTES - total_incl_res
    assert weights_total + state_total + scratch_total + frag_total + OS_RESERVE_BYTES + headroom == NODE_RAM_BYTES

    layout_label = f"{routed_mode}+{kv_mode}"
    note_parts = []
    if kv_mode == "cp3_fp8s_unverified":
        note_parts.append("QUARANTINED: no GGUF k_cache_s/v_cache_s scales")
    if routed_mode == "Ring112_15x" and mtp_routed_mode == "1.0x":
        note_parts.append("MTP blk.52 routed kept at 1.0x")
    elif routed_mode == "Ring112_15x" and mtp_routed_mode == "1.5x":
        note_parts.append("MTP blk.52 routed also 1.5x Ring112")
    if headroom < 0:
        note_parts.append("NO-FIT")

    return RankBudget(
        layout=layout_label,
        kv_mode=kv_mode,
        routed_mode=routed_mode,
        mtp_routed_mode=mtp_routed_mode,
        n_ctx=n_ctx,
        pinned_cap=cap,
        concurrent_streams=c,
        w_trunk_routed=w_trunk_routed,
        w_trunk_non_routed_sharded=w_trunk_nr_sharded,
        w_trunk_non_routed_replicated=w_trunk_nr_repl,
        w_trunk_embd=w_trunk_embd,
        w_mtp_routed=w_mtp_routed,
        w_mtp_non_routed=w_mtp_nr,
        w_vision=w_vision,
        w_gguf_meta_pad=w_meta_pad,
        s_trunk_kv=s_trunk_kv,
        s_trunk_idx=s_trunk_idx,
        s_trunk_meta=s_trunk_meta,
        s_trunk_gdp_and_journal=s_trunk_gdp,
        s_mtp_kv=s_mtp_kv,
        s_mtp_idx=s_mtp_idx,
        s_mtp_meta=s_mtp_meta,
        s_mtp_pending_and_ctrl=s_mtp_ctrl,
        sc_ld320_non_weight=sc_ld320,
        sc_activations_and_logits=sc_act_logits,
        sc_idx_scores_1l=sc_idx_scores,
        sc_rdma_gather_pingpong=sc_gather,
        sc_cp3_merge_staging=sc_cp3_merge,
        sc_rdma_ctrl_signals=sc_rdma_ctrl,
        sc_prefill_pool_extra=sc_prefill_extra,
        frag_arena_align_2m=frag_align,
        frag_cushion=frag_cushion_bytes,
        weights_total=weights_total,
        state_total=state_total,
        scratch_total=scratch_total,
        frag_total=frag_total,
        os_reserve=OS_RESERVE_BYTES,
        total_allocated_incl_reserve=total_incl_res,
        headroom_bytes=headroom,
        fits=headroom >= 0,
        quarantined=quarantined,
        note="; ".join(note_parts),
    )


def lru_cyclic_hit_rate(working_bytes: int, cache_bytes: int = MALL_BYTES, passes: int = 4) -> float:
    """Exact LRU hit rate for cyclic sequential scan over working_bytes (64 KiB pages)."""
    if working_bytes <= 0 or passes <= 0:
        return 0.0
    quantum = 64 * KiB
    cap_q = cache_bytes // quantum
    n_q = ceil_div(working_bytes, quantum)
    if n_q <= cap_q:
        return (passes - 1) / passes
    lru: OrderedDict[int, None] = OrderedDict()
    hits = 0
    total = 0
    for _ in range(passes):
        for pg in range(n_q):
            total += 1
            if pg in lru:
                hits += 1
                lru.move_to_end(pg)
            else:
                lru[pg] = None
                if len(lru) > cap_q:
                    lru.popitem(last=False)
    return hits / total


def mall_cliff_report() -> list[dict[str, Any]]:
    cases = [
        ("replicated_1L_idxK_f16", 131_072, IDX_F16_B, False),
        ("replicated_1L_idxK_f16", 131_328, IDX_F16_B, False),
        ("cp3_1L_idxK_f16", 131_072, IDX_F16_B, True),
        ("cp3_1L_idxK_f16", 131_328, IDX_F16_B, True),
        ("replicated_1L_idxK_f16", 139_264, IDX_F16_B, False),
        ("cp3_1L_idxK_f16", 139_264, IDX_F16_B, True),
        ("replicated_1L_idxK_f16", 262_144, IDX_F16_B, False),
        ("replicated_1L_idxK_f16", 262_400, IDX_F16_B, False),
        ("cp3_1L_idxK_f16", 262_144, IDX_F16_B, True),
        ("cp3_1L_idxK_f16", 262_400, IDX_F16_B, True),
        ("replicated_1L_idxK_f32", 131_328, IDX_F32_B, False),
        ("cp3_1L_idxK_f32", 131_328, IDX_F32_B, True),
        ("replicated_1L_idxK_fp8s_unver", 131_328, IDX_FP8S_B, False),
        ("cp3_1L_idxK_fp8s_unver", 131_328, IDX_FP8S_B, True),
    ]
    rows = []
    for name, n_kv, elem_b, is_cp3 in cases:
        cells = ceil_div(n_kv, 3) if is_cp3 else n_kv
        wb = cells * elem_b
        rows.append({
            "case": name,
            "n_kv": n_kv,
            "cells_per_rank": cells,
            "bytes_per_rank": wb,
            "mib_per_rank": round(wb / MiB, 4),
            "pct_of_32mib_mall": round(100.0 * wb / MALL_BYTES, 4),
            "fits_mall": wb <= MALL_BYTES,
            "overflow_bytes": max(0, wb - MALL_BYTES),
            "lru_hit4": lru_cyclic_hit_rate(wb, MALL_BYTES, passes=4),
        })
    return rows


# ---- True IEEE-754 binary32 math (libm fmaf/expf) for softmax reduction proof ----
_LIBM = ctypes.CDLL("libm.so.6")
_LIBM.fmaf.argtypes = [ctypes.c_float, ctypes.c_float, ctypes.c_float]
_LIBM.fmaf.restype = ctypes.c_float
_LIBM.expf.argtypes = [ctypes.c_float]
_LIBM.expf.restype = ctypes.c_float


def f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def f32_bits(x: float) -> int:
    return struct.unpack("<I", struct.pack("<f", x))[0]


def bits_f32(u: int) -> float:
    return struct.unpack("<f", struct.pack("<I", u & 0xFFFFFFFF))[0]


def fmaf(a: float, b: float, c: float) -> float:
    return float(_LIBM.fmaf(a, b, c))


def expf(x: float) -> float:
    return float(_LIBM.expf(x))


def online_softmax_step(
    state: tuple[bool, float, float, list[float]],
    s_in: float,
    v_in: list[float],
) -> tuple[bool, float, float, list[float]]:
    """Exact match to observed.hpp:2112-2129."""
    have, max_s, sum_e, acc = state
    s = f32(s_in)
    ms = f32(1.0)
    vs = f32(1.0)
    if not have:
        have = True
        max_s = s
        ms = f32(0.0)
        new_acc = [f32(a) for a in acc]
    elif s > max_s:
        old_m = max_s
        max_s = s
        ms = expf(f32(old_m - max_s))
        new_acc = [f32(a * ms) for a in acc]
    else:
        vs = expf(f32(s - max_s))
        new_acc = [f32(a) for a in acc]
    new_acc = [fmaf(f32(v_in[d]), vs, new_acc[d]) for d in range(len(acc))]
    sum_e = fmaf(sum_e, ms, vs)
    return (have, max_s, sum_e, new_acc)


def finalize_online_softmax(state: tuple[bool, float, float, list[float]]) -> list[float]:
    _, _, sum_e, acc = state
    inv_s = f32(f32(1.0) / sum_e)
    return [f32(a * inv_s) for a in acc]


def merge_flash_decoding_f32(
    partials: list[tuple[bool, float, float, list[float]]],
    hd: int,
) -> tuple[bool, float, float, list[float]]:
    """Parallel FlashDecoding (O, m, l) merge in fixed rank order 0 -> 1 -> 2."""
    have = False
    max_s = f32(0.0)
    sum_e = f32(0.0)
    acc = [f32(0.0)] * hd
    for p_have, p_m, p_l, p_acc in partials:
        if not p_have:
            continue
        if not have:
            have, max_s, sum_e, acc = True, p_m, p_l, list(p_acc)
        elif p_m > max_s:
            scale_old = expf(f32(max_s - p_m))
            acc = [f32(fmaf(acc[d], scale_old, p_acc[d])) for d in range(hd)]
            sum_e = fmaf(sum_e, scale_old, p_l)
            max_s = p_m
        else:
            scale_new = expf(f32(p_m - max_s))
            acc = [fmaf(p_acc[d], scale_new, acc[d]) for d in range(hd)]
            sum_e = fmaf(p_l, scale_new, sum_e)
    return (have, max_s, sum_e, acc)


def run_softmax_reduction_analysis(n_trials: int = 1000) -> dict[str, Any]:
    """Compare Option 1 (seq), Option 2b (parallel FD), Option 2c (contiguous serial chain)."""
    # 1. Exact LH391 witness (equal scores 0.0; values [1.0, 2^-24, 2^-24])
    eps = bits_f32(0x33800000)  # 2^-24
    items_w = [(0.0, [1.0]), (0.0, [eps]), (0.0, [eps])]
    seq_w = (False, f32(0.0), f32(0.0), [f32(0.0)])
    for sc, vv in items_w:
        seq_w = online_softmax_step(seq_w, sc, vv)
    # Parallel FD: rank0={0}, rank1={1,2}
    p0 = online_softmax_step((False, f32(0.0), f32(0.0), [f32(0.0)]), 0.0, [1.0])
    p1 = online_softmax_step((False, f32(0.0), f32(0.0), [f32(0.0)]), 0.0, [eps])
    p1 = online_softmax_step(p1, 0.0, [eps])
    fd_w = merge_flash_decoding_f32([p0, p1], 1)
    # Contiguous serial chain: rank0 passes raw state (have, m, l, acc) to rank1
    ch_w = p0
    for sc, vv in items_w[1:]:
        ch_w = online_softmax_step(ch_w, sc, vv)

    # Note: divide by sum_e=3.0 breaks power-of-2; compare unnormalized acc[0] for exact 0x3f800000/01 witness!
    witness = {
        "seq_acc_hex": f"0x{f32_bits(seq_w[3][0]):08x}",
        "fd_parallel_acc_hex": f"0x{f32_bits(fd_w[3][0]):08x}",
        "cp3_serial_chain_acc_hex": f"0x{f32_bits(ch_w[3][0]):08x}",
        "seq_eq_fd": f32_bits(seq_w[3][0]) == f32_bits(fd_w[3][0]),
        "seq_eq_chain": f32_bits(seq_w[3][0]) == f32_bits(ch_w[3][0]),
    }

    # 2. Deterministic randomized trials (seed fixed, HD=8, K=48 across 3 contiguous ranks)
    rng = 0xD1B54A32D192ED03
    def next_u64() -> int:
        nonlocal rng
        rng = (rng + 0x9E3779B97F4A7C15) & 0xFFFFFFFFFFFFFFFF
        z = rng
        z = ((z ^ (z >> 30)) * 0xBF58476D1CE4E5B9) & 0xFFFFFFFFFFFFFFFF
        z = ((z ^ (z >> 27)) * 0x94D049BB133111EB) & 0xFFFFFFFFFFFFFFFF
        return z ^ (z >> 31)

    def rand_f(scale: float) -> float:
        u = (next_u64() >> 40) / float(1 << 24)
        return f32((2.0 * u - 1.0) * scale)

    hd = 8
    k_cells = 48
    fd_diff_trials = 0
    chain_diff_trials = 0
    max_ulp_fd = 0
    max_abs_fd = 0.0
    for t in range(n_trials):
        # Mix tied, steep, and near-uniform scores plus occasional empty rank shard
        mode = t % 4
        cells = []
        for i in range(k_cells):
            if mode == 1 and 16 <= i < 32:
                continue  # empty middle rank
            sc = f32(0.0) if mode == 2 else rand_f(6.0 if mode == 3 else 2.5)
            vv = [rand_f(2.0) for _ in range(hd)]
            cells.append((i, sc, vv))
        # Ascending sequential reference
        st_seq = (False, f32(0.0), f32(0.0), [f32(0.0)] * hd)
        for _, sc, vv in cells:
            st_seq = online_softmax_step(st_seq, sc, vv)
        out_seq = finalize_online_softmax(st_seq)

        # Split contiguously by cell id into [0..16), [16..32), [32..48)
        shards = [[c for c in cells if c[0] < 16], [c for c in cells if 16 <= c[0] < 32], [c for c in cells if c[0] >= 32]]

        # Option 2b: parallel FlashDecoding merge
        partials = []
        for sh in shards:
            st = (False, f32(0.0), f32(0.0), [f32(0.0)] * hd)
            for _, sc, vv in sh:
                st = online_softmax_step(st, sc, vv)
            partials.append(st)
        out_fd = finalize_online_softmax(merge_flash_decoding_f32(partials, hd))

        # Option 2c: contiguous serial chain r0 -> r1 -> r2
        st_ch = (False, f32(0.0), f32(0.0), [f32(0.0)] * hd)
        for sh in shards:
            for _, sc, vv in sh:
                st_ch = online_softmax_step(st_ch, sc, vv)
        out_ch = finalize_online_softmax(st_ch)

        if any(f32_bits(a) != f32_bits(b) for a, b in zip(out_seq, out_ch)):
            chain_diff_trials += 1
        trial_fd_diff = False
        for a, b in zip(out_seq, out_fd):
            ua, ub = f32_bits(a), f32_bits(b)
            if ua != ub:
                trial_fd_diff = True
                # Same-sign ULP distance (sufficient for small rounding diffs)
                if (ua ^ ub) & 0x80000000:
                    ulp = 0xFFFFFFFF
                else:
                    ulp = abs(ua - ub)
                if ulp > max_ulp_fd:
                    max_ulp_fd = ulp
                d = abs(a - b)
                if d > max_abs_fd:
                    max_abs_fd = d
        if trial_fd_diff:
            fd_diff_trials += 1

    # Wire payloads per layer for M4 (12L trunk):
    # - q AG: each rank sends its Q shard (or worst 11/32 -> 4*11*256*4 = 45,056 B) x 2 peers;
    #   conservative full-row bound uses q_ag_m4_b = 131,072 B.
    # - top-2048 AG: 4 * 2048 * 8 = 65,536 B per rank x 2 peers.
    # - Opt 2b (parallel FD, root-less all-gather of (O,m,l) partials): cluster sends 6 x 132,096 B
    #   (2 x 132,096 B per rank).
    # - Opt 2c (contiguous serial chain r0 -> r1 -> r2, then r2 broadcasts final O only):
    #   cluster sends 2 x 132,096 B (r0->r1, r1->r2) + 2 x 131,072 B (r2->{r0,r1}); peak single-rank
    #   TX is r2 (2 x 131,072 B). Note: if Q is head-sharded 11/11/10, q AG replaces final O bcast
    #   only when each rank keeps its own Q subset; we conservatively count full q AG + final O bcast.
    q_ag_m4_b = 4 * MQA_Q_HEADS * MQA_HEAD_DIM * 4                # 131,072 B
    topk_m4_b = 4 * IDX_TOP_K * 8                                  # 65,536 B
    oml_m4_b = 4 * MQA_Q_HEADS * (MQA_HEAD_DIM + 2) * 4            # 132,096 B
    raw_kv_m4_disjoint_b = 4 * IDX_TOP_K * KV_F16_B                # 8,388,608 B
    q_ag_l1_cluster = 3 * 2 * rocev2_l1_bytes(q_ag_m4_b // 3)      # 3 ranks send 1/3 Q to 2 peers
    topk_l1_cluster = 3 * 2 * rocev2_l1_bytes(topk_m4_b)           # 3 ranks send local top-2048 to 2 peers
    opt2b_oml_l1_cluster = 3 * 2 * rocev2_l1_bytes(oml_m4_b)       # all-gather (O,m,l) partials
    opt2c_oml_l1_cluster = 2 * rocev2_l1_bytes(oml_m4_b) + 2 * rocev2_l1_bytes(q_ag_m4_b)  # r0->r1->r2 + r2->{r0,r1} O
    return {
        "witness": witness,
        "trials": n_trials,
        "fd_parallel_diff_trials": fd_diff_trials,
        "fd_parallel_max_ulp": max_ulp_fd,
        "fd_parallel_max_abs": max_abs_fd,
        "cp3_serial_chain_diff_trials": chain_diff_trials,
        "wire_m4_per_layer_bytes": {
            "q_allgather_payload": q_ag_m4_b,
            "topk_merge_payload": topk_m4_b,
            "oml_hop_payload": oml_m4_b,
            "raw_kv_f16_disjoint_payload": raw_kv_m4_disjoint_b,
            "opt2b_parallel_fd_l1_cluster_per_layer": q_ag_l1_cluster + topk_l1_cluster + opt2b_oml_l1_cluster,
            "opt2c_serial_chain_l1_cluster_per_layer": q_ag_l1_cluster + topk_l1_cluster + opt2c_oml_l1_cluster,
            "opt2c_r0_to_r1_hop_l1": rocev2_l1_bytes(oml_m4_b),
            "opt2c_r2_bcast_o_l1": 2 * rocev2_l1_bytes(q_ag_m4_b),
        },
        "kv_delta_notes_131072_c1_gib": {
            "trunk_12l_kv_only_2_3": (N_MQA_LAYERS * 131_072 * KV_F16_B * 2 / 3) / GiB,
            "trunk_12l_kv_plus_idx_f16_2_3": (N_MQA_LAYERS * 131_072 * (KV_F16_B + IDX_F16_B) * 2 / 3) / GiB,
            "trunk_13l_incl_mtp_kv_idx_f16_2_3": ((N_MQA_LAYERS + 1) * 131_072 * (KV_F16_B + IDX_F16_B) * 2 / 3) / GiB,
            "lh391_mixed_diff_12l_minus_cp3_with_gdp": ((N_MQA_LAYERS * 131_072 * (KV_F16_B + IDX_F16_B)) - ((N_MQA_LAYERS * 131_072 * (KV_F16_B + IDX_F16_B) + 2) // 3 + (GDP_OBS_CKPT_40L_BYTES * GDP_HEADS_RANK0) // GDP_HEADS + N_MQA_LAYERS * 4)) / GiB,
            "true_full_repl_vs_cp3_131328_c1_gib": (
                compute_rank_budget(routed_mode="S6_1x", kv_mode="replicated_f16", n_ctx=131_072, concurrent_streams=1).total_allocated_incl_reserve
                - compute_rank_budget(routed_mode="S6_1x", kv_mode="cp3_f16", n_ctx=131_072, concurrent_streams=1).total_allocated_incl_reserve
            ) / GiB,
        },
    }


def build_matrix(frag_cushion_bytes: int = DEFAULT_FRAG_CUSHION_BYTES) -> list[RankBudget]:
    rows: list[RankBudget] = []
    configs = [
        ("S6_1x", "replicated_f16", "1.0x"),
        ("S6_1x", "cp3_f16", "1.0x"),
        ("Ring112_15x", "replicated_f16", "1.5x"),
        ("Ring112_15x", "cp3_f16", "1.5x"),
        ("Ring112_15x", "cp3_f16", "1.0x"),
        ("S6_1x", "cp3_fp8s_unverified", "1.0x"),
    ]
    for n_ctx in (131_072, 262_144):
        for c in (1, 2, 4):
            for routed_mode, kv_mode, mtp_mode in configs:
                rows.append(
                    compute_rank_budget(
                        routed_mode=routed_mode,
                        kv_mode=kv_mode,
                        n_ctx=n_ctx,
                        concurrent_streams=c,
                        mtp_routed_mode=mtp_mode,
                        frag_cushion_bytes=frag_cushion_bytes,
                    )
                )
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--json", action="store_true", help="Emit full JSON report")
    ap.add_argument("--tables", action="store_true", help="Emit Markdown tables")
    ap.add_argument("--frag-mib", type=int, default=512, help="Fragmentation cushion in MiB (default 512)")
    args = ap.parse_args()
    if args.frag_mib < 0:
        raise SystemExit("--frag-mib must be >= 0")

    frag_b = args.frag_mib * MiB
    recon = reconcile_all_kits()
    matrix = build_matrix(frag_cushion_bytes=frag_b)
    mall = mall_cliff_report()
    softmax = run_softmax_reduction_analysis(1000)

    if args.json:
        print(json.dumps({
            "reconciliation": recon,
            "matrix": [asdict(r) for r in matrix],
            "mall_32mib_cliff": mall,
            "softmax_reduction": softmax,
        }, indent=2))
        return 0

    if args.tables:
        print("| N_ctx (pinned) | C | Layout | MTP routed | Weights (GiB) | State (GiB) | Scratch (GiB) | Frag (GiB) | Total incl. 3 GiB (GiB) | Headroom (GiB) | Status |")
        print("| ---: | ---: | :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |")
        for r in matrix:
            st = "QUARANTINED" if r.quarantined else ("FIT" if r.fits else "NO-FIT")
            print(
                f"| {r.n_ctx:,} ({r.pinned_cap:,}) | {r.concurrent_streams} | `{r.layout}` | {r.mtp_routed_mode} "
                f"| {r.weights_total / GiB:.3f} | {r.state_total / GiB:.3f} | {r.scratch_total / GiB:.3f} "
                f"| {r.frag_total / GiB:.3f} | {r.total_allocated_incl_reserve / GiB:.3f} "
                f"| {r.headroom_bytes / GiB:+.3f} | {st} |"
            )
        return 0

    print("FLASH_3RANK_LEDGER_OK residuals=0")
    print(
        f"ANCHOR_139264_RING112 r363={recon['anchor_139264_ring112_r363_headroom_b'] / GiB:.4f}GiB "
        f"lh391_bug={recon['anchor_139264_ring112_lh391_bug_headroom_b'] / GiB:.4f}GiB "
        f"corrected={recon['anchor_139264_ring112_corrected_headroom_b'] / GiB:.4f}GiB "
        f"dup_removed={recon['lh391_double_counted_idx_bytes']}B"
    )
    print(
        f"SOFTMAX witness seq={softmax['witness']['seq_acc_hex']} "
        f"fd={softmax['witness']['fd_parallel_acc_hex']} "
        f"chain={softmax['witness']['cp3_serial_chain_acc_hex']} "
        f"fd_diff_trials={softmax['fd_parallel_diff_trials']}/{softmax['trials']} "
        f"fd_max_ulp={softmax['fd_parallel_max_ulp']} "
        f"chain_diff_trials={softmax['cp3_serial_chain_diff_trials']}/{softmax['trials']}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
