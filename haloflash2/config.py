"""HaloFlash-2 architecture configuration, presets, TP=3 sharding geometry, and roofline audit.

Pure stdlib (no torch required at import time). Parameter, storage, active-byte, FLOP,
latency, and VRAM equations match research-beyond/scripts/A1_roofline.py to the exact
parameter count while staying owner-independent (all hardware rates are configurable).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

from .safetensors_io import require
from .trace_df2trc2 import (
    KV_SHARED_DIM,
    K_INDEX_TOPK,
    K_WINDOW,
    N_STAGES,
    N_TAPS,
    TARGET_HIDDEN_SIZE,
    TARGET_ID,
    TARGET_TAP_LAYERS,
    TARGET_VOCAB_SIZE,
    TOKENIZER_ID,
    YOCO_INDEX_LAYERS,
    YOCO_KV_LAYER,
)

ARCH_VERSION = "haloflash2-v1"
PRIOR_EARLY_SHORT02_VAL_TAU = 1.538574
MAX_BUDGET_BYTES = 250_000_000

VALID_VOCAB_MODES = frozenset({"shortlist32k", "full_replicated", "full_tp3"})
VALID_SELECTOR_MODES = frozenset({"deterministic_onehot_greedy", "deterministic_onehot_viterbi"})


def split32_extents(dim: int, world_size: int = 3) -> tuple[int, ...]:
    """Exact 32-aligned row/column shard extents mirroring ops/shard_model.py and math.cpp."""
    require(world_size >= 1, "world_size must be >= 1")
    require(dim > 0, "dim must be positive")
    if dim % 32 == 0:
        blocks = dim // 32
        base = blocks // world_size
        rem = blocks % world_size
        return tuple((base + (1 if r < rem else 0)) * 32 for r in range(world_size))
    base = dim // world_size
    rem = dim % world_size
    return tuple(base + (1 if r < rem else 0) for r in range(world_size))


def split32_offsets(dim: int, world_size: int = 3) -> tuple[int, ...]:
    extents = split32_extents(dim, world_size)
    offs: list[int] = []
    cur = 0
    for ext in extents:
        offs.append(cur)
        cur += ext
    return tuple(offs)


def is_fp32_export_param(name: str) -> bool:
    """Small sensitivity-critical gate/bias parameters kept in FP32 at export."""
    return name in ("depth_alpha", "selector.b_h")


@dataclass(frozen=True)
class HaloFlash2Config:
    """Configuration for the 4-layer K=10..16 HaloFlash-2 speculative drafter."""

    name: str = "FullVocab-TP3Head768-BF16"
    hidden_size: int = TARGET_HIDDEN_SIZE
    vocab_size: int = TARGET_VOCAB_SIZE
    k_slots: int = 15  # draft slots K in [10, 16]; block_size = k_slots + 1 (16 at K=15)
    d_model: int = 768
    n_layers: int = 4
    n_heads: int = 12
    d_ff: int = 2048
    n_target_taps: int = N_TAPS
    target_tap_layers: tuple[int, ...] = TARGET_TAP_LAYERS
    d_tap_bottleneck: int = 256
    yoco_kv_layer: int = YOCO_KV_LAYER
    yoco_index_layers: tuple[int, ...] = YOCO_INDEX_LAYERS
    kv_shared_dim: int = KV_SHARED_DIM
    k_window: int = K_WINDOW
    k_index_topk: int = K_INDEX_TOPK
    conv_group_size: int = 16
    selector_rank: int = 256
    selector_topk: int = 16
    selector_mode: str = "deterministic_onehot_greedy"
    d_head: int = 768
    d_emb: int = 768
    vocab_mode: str = "full_tp3"
    shortlist_size: int = 0
    tie_embeddings: bool = True
    tp_ranks: int = 3
    max_total_bytes: int = MAX_BUDGET_BYTES
    allow_any_k: bool = False
    arch_version: str = ARCH_VERSION
    target_id: str = TARGET_ID
    tokenizer_id: str = TOKENIZER_ID

    def __post_init__(self) -> None:
        require(self.arch_version == ARCH_VERSION, f"unsupported arch_version {self.arch_version!r}")
        require(self.hidden_size > 0 and self.vocab_size > 1, "invalid target hidden/vocab dims")
        if self.allow_any_k:
            require(1 <= self.k_slots <= 64, "k_slots must be in [1, 64]")
        else:
            require(10 <= self.k_slots <= 16, f"HaloFlash-2 k_slots must be in [10, 16], got {self.k_slots}")
        require(self.n_layers == N_STAGES, f"HaloFlash-2 requires n_layers={N_STAGES} matching YOCO stages")
        require(self.d_model > 0 and self.n_heads >= 1, "invalid trunk dimensions")
        require(self.d_model % self.n_heads == 0, "d_model must be divisible by n_heads")
        require(self.d_ff > 0 and self.d_head > 0 and self.d_emb > 0, "invalid projection dims")
        require(self.n_target_taps == N_TAPS, f"HaloFlash-2 requires n_target_taps={N_TAPS}")
        require(
            tuple(self.target_tap_layers) == TARGET_TAP_LAYERS,
            f"target_tap_layers must be {TARGET_TAP_LAYERS}, got {self.target_tap_layers}",
        )
        require(self.yoco_kv_layer == YOCO_KV_LAYER, f"yoco_kv_layer must be {YOCO_KV_LAYER}")
        require(
            tuple(self.yoco_index_layers) == YOCO_INDEX_LAYERS,
            f"yoco_index_layers must be {YOCO_INDEX_LAYERS}",
        )
        require(self.d_tap_bottleneck > 0 and self.kv_shared_dim > 0, "invalid tap/KV dims")
        require(self.k_window >= 1 and self.k_index_topk >= 1, "invalid window/topk dims")
        require(
            self.conv_group_size >= 1 and self.d_model % self.conv_group_size == 0,
            f"d_model ({self.d_model}) must be divisible by conv_group_size ({self.conv_group_size})",
        )
        require(self.selector_rank >= 1 and self.selector_topk >= 2, "invalid selector dims")
        require(self.selector_mode in VALID_SELECTOR_MODES, f"bad selector_mode {self.selector_mode!r}")
        require(self.vocab_mode in VALID_VOCAB_MODES, f"bad vocab_mode {self.vocab_mode!r}")
        require(self.tp_ranks >= 1, "tp_ranks must be >= 1")

        if self.vocab_mode == "shortlist32k":
            require(
                0 < self.shortlist_size < self.vocab_size,
                f"shortlist_size must be in (0, {self.vocab_size})",
            )
            require(not self.tie_embeddings, "shortlist32k preset uses untied embeddings")
            require(self.selector_topk <= self.shortlist_size, "selector_topk exceeds shortlist_size")
        else:
            require(self.shortlist_size == 0, "full-vocab zero-OOV modes require shortlist_size == 0")
            require(self.tie_embeddings, "zero-OOV full-vocab presets tie input/output embeddings")
            require(self.d_emb == self.d_head, "tie_embeddings=True requires d_emb == d_head")
            require(self.selector_topk <= self.vocab_size, "selector_topk exceeds vocab_size")
        require(0 < self.max_total_bytes <= MAX_BUDGET_BYTES, "max_total_bytes exceeds 250 MB cap")

    @property
    def block_size(self) -> int:
        """Total parallel block rows: 1 anchor row + K draft mask slots (B=16 at K=15)."""
        return self.k_slots + 1

    @property
    def head_dim(self) -> int:
        return self.d_model // self.n_heads

    @property
    def k_shared_pos(self) -> int:
        return self.k_window + self.k_index_topk

    @property
    def conv_groups(self) -> int:
        return self.d_model // self.conv_group_size

    @property
    def out_vocab(self) -> int:
        return (self.shortlist_size + 1) if self.vocab_mode == "shortlist32k" else self.vocab_size

    @property
    def valid_vocab(self) -> int:
        return self.shortlist_size if self.vocab_mode == "shortlist32k" else self.vocab_size

    @property
    def zero_oov(self) -> bool:
        return self.vocab_mode != "shortlist32k"

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["target_tap_layers"] = list(self.target_tap_layers)
        d["yoco_index_layers"] = list(self.yoco_index_layers)
        return d

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HaloFlash2Config:
        raw = dict(data)
        if "target_tap_layers" in raw:
            raw["target_tap_layers"] = tuple(int(x) for x in raw["target_tap_layers"])
        if "yoco_index_layers" in raw:
            raw["yoco_index_layers"] = tuple(int(x) for x in raw["yoco_index_layers"])
        return cls(**raw)


PRESETS: dict[str, dict[str, Any]] = {
    "full_tp3_768": {
        "name": "FullVocab-TP3Head768-BF16",
        "d_model": 768,
        "n_layers": 4,
        "n_heads": 12,
        "d_ff": 2048,
        "d_tap_bottleneck": 256,
        "kv_shared_dim": 512,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_topk": 16,
        "d_head": 768,
        "d_emb": 768,
        "vocab_mode": "full_tp3",
        "shortlist_size": 0,
        "tie_embeddings": True,
    },
    "full_tied_384": {
        "name": "FullVocab-Tied384-BF16",
        "d_model": 768,
        "n_layers": 4,
        "n_heads": 12,
        "d_ff": 1792,
        "d_tap_bottleneck": 256,
        "kv_shared_dim": 512,
        "conv_group_size": 16,
        "selector_rank": 192,
        "selector_topk": 16,
        "d_head": 384,
        "d_emb": 384,
        "vocab_mode": "full_replicated",
        "shortlist_size": 0,
        "tie_embeddings": True,
    },
    "shortlist32k": {
        "name": "Shortlist32K-BF16",
        "d_model": 768,
        "n_layers": 4,
        "n_heads": 12,
        "d_ff": 2048,
        "d_tap_bottleneck": 256,
        "kv_shared_dim": 512,
        "conv_group_size": 16,
        "selector_rank": 256,
        "selector_topk": 16,
        "d_head": 512,
        "d_emb": 256,
        "vocab_mode": "shortlist32k",
        "shortlist_size": 32768,
        "tie_embeddings": False,
    },
}


def make_preset_config(preset: str, *, k_slots: int = 15, **overrides: Any) -> HaloFlash2Config:
    require(preset in PRESETS, f"unknown HaloFlash-2 preset {preset!r}; choose from {sorted(PRESETS)}")
    kwargs = dict(PRESETS[preset])
    kwargs["k_slots"] = k_slots
    kwargs.update(overrides)
    return HaloFlash2Config(**kwargs)


def estimate_haloflash2(
    cfg: HaloFlash2Config,
    *,
    bw_measured_gbs: float = 243.60,
    bw_draft_eff: float = 0.80,
    mall_bw_gbs: float = 1006.3,
    peak_bf16_tf: float = 50.54,
    launch_ms: float = 0.14,
    tp3_merge_ms: float = 0.08,
    rocm_overhead_gb: float = 1.80,
) -> dict[str, Any]:
    """Exact parameter, storage, FLOP, latency, and VRAM audit matching A1_roofline.py."""
    d = cfg.d_model
    L = cfg.n_layers
    B = cfg.block_size
    out_vocab = cfg.out_vocab
    k_shared = cfg.k_shared_pos

    tap_proj = cfg.n_target_taps * (cfg.hidden_size * cfg.d_tap_bottleneck)
    fc_fuse = (cfg.n_target_taps * cfg.d_tap_bottleneck) * d + d
    depth_gate = L * cfg.n_target_taps + L * d
    cond = tap_proj + fc_fuse + depth_gate

    emb_table = 0 if cfg.tie_embeddings else (out_vocab * cfg.d_emb)
    emb_proj = (cfg.d_emb * d) if cfg.d_emb != d else 0
    slot_pos = B * d

    attn_per_layer = 2 * d * d + 2 * (cfg.kv_shared_dim * d) + d * cfg.kv_shared_dim + 2 * d
    ffn_per_layer = 3 * d * cfg.d_ff
    conv_gates = 2 * cfg.conv_groups
    conv_per_layer = 4 * (2 * d + d * conv_gates)
    trunk = L * (attn_per_layer + ffn_per_layer + conv_per_layer)

    selector = 2 * (cfg.d_head * cfg.selector_rank) + d * cfg.selector_rank + cfg.selector_rank
    head_proj = (d * cfg.d_head) if cfg.d_head != d else 0
    lm_head = out_vocab * cfg.d_head
    head = d + head_proj + lm_head

    total_params = cond + emb_table + emb_proj + slot_pos + trunk + selector + head

    # Export byte count: FP32 for depth_alpha + selector.b_h, BF16 for all other weights.
    fp32_params = L * cfg.n_target_taps + cfg.selector_rank
    shortlist_map_bytes = (cfg.shortlist_size * 4) if cfg.vocab_mode == "shortlist32k" else 0
    export_global_bytes = (total_params - fp32_params) * 2 + fp32_params * 4 + shortlist_map_bytes

    # Per-rank active and storage accounting matching A1_roofline.py.
    trunk_cond_bytes = (cond + emb_proj + slot_pos + trunk + selector + d + head_proj) * 2.0
    head_global_bytes = lm_head * 2.0
    if cfg.vocab_mode == "full_tp3":
        head_per_rank = head_global_bytes / float(cfg.tp_ranks)
        rdma_draft_ms = tp3_merge_ms
    else:
        head_per_rank = head_global_bytes
        rdma_draft_ms = 0.0
    embed_read = cfg.d_emb * 2.0
    shared_kv_bytes = L * k_shared * cfg.kv_shared_dim * 2.0
    storage_per_rank_bytes = trunk_cond_bytes + (emb_table * 2.0) + head_per_rank + shortlist_map_bytes
    active_per_rank_bytes = trunk_cond_bytes + head_per_rank + embed_read

    def flops(n_users: int) -> float:
        rows = n_users * B
        f_cond = 2.0 * n_users * (tap_proj + fc_fuse)
        f_kv_up = 2.0 * L * n_users * k_shared * (2 * cfg.kv_shared_dim * d)
        f_attn_proj = 2.0 * L * rows * (2 * d * d + d * cfg.kv_shared_dim)
        f_attn_qk = 4.0 * L * n_users * B * (k_shared + B) * d
        f_ffn = 2.0 * L * rows * (3 * d * cfg.d_ff)
        f_conv = 2.0 * L * rows * (4 * (2 * d + d * conv_gates))
        head_mult = (1.0 / float(cfg.tp_ranks)) if cfg.vocab_mode == "full_tp3" else 1.0
        f_head = 2.0 * n_users * (B - 1) * (head_proj + lm_head * head_mult)
        f_sel = 2.0 * n_users * (B - 1) * (
            2 * cfg.selector_topk * cfg.d_head * cfg.selector_rank
            + d * cfg.selector_rank
            + cfg.selector_topk * cfg.selector_topk * cfg.selector_rank
        )
        return f_cond + f_kv_up + f_attn_proj + f_attn_qk + f_ffn + f_conv + f_head + f_sel

    flops_b1 = flops(1)
    flops_b7 = flops(7)
    dram_floor_ms = (active_per_rank_bytes / 1e9) / bw_measured_gbs * 1e3
    dram_real_ms = (active_per_rank_bytes / 1e9) / (bw_measured_gbs * bw_draft_eff) * 1e3
    mall_kv_b1_ms = (shared_kv_bytes / 1e9) / mall_bw_gbs * 1e3
    dram_kv_b1_ms = (shared_kv_bytes / 1e9) / (bw_measured_gbs * bw_draft_eff) * 1e3
    dram_kv_b7_ms = (7.0 * shared_kv_bytes / 1e9) / (bw_measured_gbs * bw_draft_eff) * 1e3
    cmp_b1_15_ms = (flops_b1 / 15e12) * 1e3
    cmp_b7_25_ms = (flops_b7 / 25e12) * 1e3

    est_b1_mall_kv_ms = max(dram_real_ms + mall_kv_b1_ms, cmp_b1_15_ms) + rdma_draft_ms + launch_ms
    est_b1_dram_kv_ms = max(dram_real_ms + dram_kv_b1_ms, cmp_b1_15_ms) + rdma_draft_ms + launch_ms
    est_b7_25tf_ms = max(dram_real_ms + dram_kv_b7_ms, cmp_b7_25_ms) + rdma_draft_ms + launch_ms

    sensitivity: dict[str, dict[str, float]] = {}
    for tf in (12.0, 15.0, 25.0, 35.0, peak_bf16_tf):
        c1 = (flops_b1 / (tf * 1e12)) * 1e3
        c7 = (flops_b7 / (tf * 1e12)) * 1e3
        sensitivity[f"{tf:.2f}TF"] = {
            "b1_dram_kv_ms": round(max(dram_real_ms + dram_kv_b1_ms, c1) + rdma_draft_ms + launch_ms, 3),
            "b7_base_ms": round(max(dram_real_ms + dram_kv_b7_ms, c7) + rdma_draft_ms + launch_ms, 3),
            "b7_conservative_ms": round(
                max(dram_real_ms + dram_kv_b7_ms, c7) + (0.40 if cfg.vocab_mode == "full_tp3" else 0.0) + 0.25,
                3,
            ),
        }

    # Training VRAM estimates matching A1_roofline.py (4-block chunked logit workspace).
    logit_ws_gb = (4 * (B - 1) * out_vocab * 4.0 * 3.0) / 1e9
    act_gb = (16 * (L * k_shared * cfg.kv_shared_dim * 2 + B * d * L * 24)) / 1e9
    vram_fp32_gb = (total_params * 16.0) / 1e9 + logit_ws_gb + act_gb + rocm_overhead_gb
    vram_bf16_master_gb = (total_params * 18.0) / 1e9 + logit_ws_gb + act_gb + rocm_overhead_gb
    vram_8bit_gb = (total_params * 10.0) / 1e9 + logit_ws_gb + act_gb + rocm_overhead_gb

    return {
        "name": cfg.name,
        "vocab_mode": cfg.vocab_mode,
        "zero_oov": cfg.zero_oov,
        "k_slots": cfg.k_slots,
        "block_size": B,
        "k_shared_pos": k_shared,
        "total_params": total_params,
        "total_params_M": round(total_params / 1e6, 2),
        "breakdown_params": {
            "cond": cond,
            "emb_untied": emb_table,
            "emb_proj": emb_proj,
            "slot_pos": slot_pos,
            "trunk_conv": trunk,
            "selector": selector,
            "head": head,
        },
        "breakdown_M": {
            "cond": round(cond / 1e6, 2),
            "emb_untied": round(emb_table / 1e6, 2),
            "trunk_conv": round(trunk / 1e6, 2),
            "selector": round(selector / 1e6, 2),
            "head": round(head / 1e6, 2),
        },
        "export_global_bytes": export_global_bytes,
        "storage_per_rank_bytes": int(round(storage_per_rank_bytes)),
        "storage_MB": round(storage_per_rank_bytes / 1e6, 2),
        "active_MB": round(active_per_rank_bytes / 1e6, 2),
        "shared_kv_MB": round(shared_kv_bytes / 1e6, 2),
        "fits_250mb_per_rank": storage_per_rank_bytes <= cfg.max_total_bytes,
        "dram_floor_ms": round(dram_floor_ms, 3),
        "dram_real_ms": round(dram_real_ms, 3),
        "mall_kv_b1_ms": round(mall_kv_b1_ms, 4),
        "dram_kv_b1_ms": round(dram_kv_b1_ms, 4),
        "dram_kv_b7_ms": round(dram_kv_b7_ms, 4),
        "flops_b1_G": round(flops_b1 / 1e9, 2),
        "flops_b7_G": round(flops_b7 / 1e9, 2),
        "rdma_ms": rdma_draft_ms,
        "est_b1_ms": round(est_b1_mall_kv_ms, 3),
        "est_b1_dram_kv_ms": round(est_b1_dram_kv_ms, 3),
        "est_b7_ms": round(est_b7_25tf_ms, 3),
        "compute_sensitivity": sensitivity,
        "vram_fp32_GB": round(vram_fp32_gb, 2),
        "vram_bf16_master_GB": round(vram_bf16_master_gb, 2),
        "vram_8bit_GB": round(vram_8bit_gb, 2),
        "train_vram_estimate_bytes": int(round(vram_fp32_gb * 1e9)),
    }
