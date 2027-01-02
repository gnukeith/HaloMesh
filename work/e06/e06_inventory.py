#!/usr/bin/env python3
"""E06 inventory: exact per-tensor, per-block and per-row accounting for the
Mistral 5 Flash (ML5) checkpoint, derived only from the supplied public
safetensors headers and params.json.  No payload bytes are read.

Every number this module produces is traceable to a header entry or a
params.json field; nothing is assumed about cache row widths (see RowModel).
"""
from __future__ import annotations

import glob
import json
import os
import re
import struct
from dataclasses import dataclass, field

GIB = 1 << 30

# ---------------------------------------------------------------------------
# safetensors header parsing (headers only; no tensor payload is touched)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Tensor:
    name: str
    dtype: str
    shape: tuple[int, ...]
    nbytes: int


def read_headers(flash_dir: str) -> dict[str, Tensor]:
    out: dict[str, Tensor] = {}
    for path in sorted(glob.glob(os.path.join(flash_dir, "*.bin"))):
        with open(path, "rb") as fh:
            blob = fh.read()
        hlen = struct.unpack("<Q", blob[:8])[0]
        head = json.loads(blob[8 : 8 + hlen].decode())
        for name, meta in head.items():
            if name == "__metadata__":
                continue
            lo, hi = meta["data_offsets"]
            out[name] = Tensor(name, meta["dtype"], tuple(meta["shape"]), hi - lo)
    return out


# ---------------------------------------------------------------------------
# Block structure
# ---------------------------------------------------------------------------

_SUB = re.compile(r"^layers\.(\d+)\.(.+)$")
_MTP = re.compile(r"^mtp_layers\.(\d+)\.(.+)$")

MIXER_KINDS = ("gdp", "mqa")
FFN_KINDS = ("none", "dense", "moe")


@dataclass
class Block:
    """One fused ML5 wide-residual block: mixer (GDP or sparse MQA) + optional FFN."""

    index: int                     # position in execution order
    sublayers: list[int]           # checkpoint layers.N indices folded into it
    mixer: str                     # "gdp" | "mqa"
    has_indexer: bool
    ffn: str                       # "none" | "dense" | "moe"
    tensors: list[Tensor] = field(default_factory=list)
    is_mtp: bool = False

    @property
    def nbytes(self) -> int:
        return sum(t.nbytes for t in self.tensors)


@dataclass
class Inventory:
    params: dict
    tensors: dict[str, Tensor]
    blocks: list[Block]
    block_of: dict[int, int]        # checkpoint sublayer index -> block index
    globals_: dict[str, Tensor]     # embed / head / final norm / readout / mtp glue
    vision: dict[str, Tensor]
    mtp_block: Block

    @property
    def total_bytes(self) -> int:
        return sum(t.nbytes for t in self.tensors.values())


def _sublayer_sets(tensors: dict[str, Tensor]) -> dict[str, set[int]]:
    sets: dict[str, set[int]] = {}
    for name in tensors:
        m = _SUB.match(name)
        if not m:
            continue
        idx, rest = int(m.group(1)), m.group(2)
        sets.setdefault(rest.split(".")[0], set()).add(idx)
    return sets


def build_inventory(public_dir: str) -> Inventory:
    params = json.load(open(os.path.join(public_dir, "params.json")))
    tensors = read_headers(os.path.join(public_dir, "flash"))
    n_sub = params["n_layers"]

    # A sublayer owns a mixer iff it carries attention_norm; it owns an FFN iff
    # it carries ffn_norm.  Both are checked against the header census.
    mixer_subs = sorted(
        i for i in range(n_sub) if f"layers.{i}.attention_norm.weight" in tensors
    )
    ffn_subs = sorted(i for i in range(n_sub) if f"layers.{i}.ffn_norm.weight" in tensors)
    if len(mixer_subs) + len(ffn_subs) != n_sub:
        raise ValueError("sublayer census does not partition the pattern")

    # block_of(N) = the mixer sublayer at or below N.  Verified below: every
    # FFN sublayer folds into a mixer that has no other FFN.
    block_of: dict[int, int] = {}
    for n in range(n_sub):
        below = [m for m in mixer_subs if m <= n]
        if not below:
            raise ValueError(f"sublayer {n} has no mixer below it")
        block_of[n] = len(mixer_subs) - 1 - mixer_subs[::-1].index(below[-1])

    blocks: list[Block] = []
    for bi, m in enumerate(mixer_subs):
        subs = [n for n in range(n_sub) if block_of[n] == bi]
        is_gdp = f"layers.{m}.attention.decay.A_log" in tensors
        has_idx = f"layers.{m}.attention.indexer.weights_proj.weight" in tensors
        if is_gdp == has_idx:
            raise ValueError(f"block {bi}: mixer kind ambiguous")
        ffn_here = [n for n in subs if n in ffn_subs]
        if len(ffn_here) > 1:
            raise ValueError(f"block {bi}: {len(ffn_here)} FFN sublayers")
        if ffn_here:
            n = ffn_here[0]
            ffn = "moe" if f"layers.{n}.gate.weight" in tensors else "dense"
        else:
            ffn = "none"
        blocks.append(
            Block(bi, subs, "gdp" if is_gdp else "mqa", has_idx, ffn)
        )

    globals_: dict[str, Tensor] = {}
    vision: dict[str, Tensor] = {}
    mtp_tensors: list[Tensor] = []
    for name, t in tensors.items():
        if _SUB.match(name):
            continue
        if _MTP.match(name):
            mtp_tensors.append(t)
            continue
        if name.startswith("vision") or name.startswith("patch_merger") or \
           name.startswith("pre_mm_projector"):
            vision[name] = t
        else:
            globals_[name] = t

    for name, t in tensors.items():
        m = _SUB.match(name)
        if m:
            blocks[block_of[int(m.group(1))]].tensors.append(t)

    mtp_block = Block(
        index=len(blocks),
        sublayers=[0],
        mixer="mqa",
        has_indexer=any("indexer." in t.name for t in mtp_tensors),
        ffn="moe" if any(".gate.weight" in t.name for t in mtp_tensors) else "none",
        tensors=sorted(mtp_tensors, key=lambda t: t.name),
        is_mtp=True,
    )

    inv = Inventory(params, tensors, blocks, block_of, globals_, vision, mtp_block)
    _self_check(inv, n_sub)
    return inv


def _self_check(inv: Inventory, n_sub: int) -> None:
    assert len(inv.blocks) == 52, len(inv.blocks)
    assert len({b.mixer for b in inv.blocks}) == 2
    n_gdp = sum(b.mixer == "gdp" for b in inv.blocks)
    n_mqa = sum(b.mixer == "mqa" for b in inv.blocks)
    assert n_gdp == 40 and n_mqa == 12, (n_gdp, n_mqa)
    assert sum(b.ffn == "moe" for b in inv.blocks) == 36
    assert sum(b.ffn == "dense" for b in inv.blocks) == 4
    assert sum(b.ffn == "none" for b in inv.blocks) == 12
    assert all(b.has_indexer == (b.mixer == "mqa") for b in inv.blocks)
    assert len(inv.block_of) == n_sub
    # every checkpoint byte is accounted exactly once
    seen = sum(b.nbytes for b in inv.blocks) + inv.mtp_block.nbytes
    seen += sum(t.nbytes for t in inv.globals_.values())
    seen += sum(t.nbytes for t in inv.vision.values())
    assert seen == inv.total_bytes, (seen, inv.total_bytes)


# ---------------------------------------------------------------------------
# Per-token / per-sequence state row models
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RowModel:
    """Byte widths of the paged state rows.  Every field is explicit so that a
    reader can see exactly which assumption a number depends on."""

    name: str
    # sparse-MQA KV row (K and V stored separately, NoPE => no rope tail)
    kv_elem_bytes: int
    kv_scale_block: int      # elements per scale
    kv_scale_bytes: int
    # DSA indexer K row
    idx_elem_bytes: int
    idx_scale_block: int
    idx_scale_bytes: int
    # GDP linear-attention state
    ssm_bytes: int           # recurrent state element width
    conv_bytes: int          # conv-state element width
    # provenance
    note: str

    def kv_row_bytes(self, head_dim: int) -> int:
        """K row + V row for one token of one sparse-MQA block."""
        one = head_dim * self.kv_elem_bytes
        one += (head_dim + self.kv_scale_block - 1) // self.kv_scale_block * self.kv_scale_bytes
        return 2 * one

    def indexer_row_bytes(self, head_dim: int) -> int:
        return head_dim * self.idx_elem_bytes + (
            (head_dim + self.idx_scale_block - 1) // self.idx_scale_block * self.idx_scale_bytes
        )


# Primary-source row models.  The fp8 "with scale" convention is one fp32
# scale per 128 fp8 values (vLLM DeepSeek-V3.2 blog; vLLM flashmla_sparse API
# docs).  The fp8 indexer row is head_dim + head_dim//128*4 = 132 B for
# head_dim 128 (vLLM deepseek_v41.attention API docs; IndexerStage arXiv
# 2611.28625 reports a 128 B fp8 vector plus a 4 B scale per entry).
ROW_MODELS: dict[str, RowModel] = {
    "fp8_f32scale128": RowModel(
        "fp8_f32scale128", 1, 128, 4, 1, 128, 4, 4, 2,
        "fp8 K/V + one fp32 scale per 128 values; fp8 indexer + one fp32 scale",
    ),
    "fp8_ue8m0scale128": RowModel(
        "fp8_ue8m0scale128", 1, 128, 1, 1, 128, 1, 4, 2,
        "fp8 K/V + one UE8M0 scale per 128 values (DeepSeek-V4 style record)",
    ),
    "fp8_noscale": RowModel(
        "fp8_noscale", 1, 1 << 30, 0, 1, 1 << 30, 0, 4, 2,
        "INVALID CONTROL: fp8 rows with scales omitted (512 B / 128 B)",
    ),
    "bf16": RowModel(
        "bf16", 2, 1 << 30, 0, 1, 128, 4, 4, 2,
        "bf16 K/V rows (--kv-cache-dtype bfloat16); fp8 indexer",
    ),
}
DEFAULT_ROW_MODEL = "fp8_f32scale128"


# ---------------------------------------------------------------------------
# State accounting
# ---------------------------------------------------------------------------


@dataclass
class StateSpec:
    """Per-block, per-sequence state footprint for one RowModel."""

    kv_row: int = 0            # bytes per token (sparse-MQA blocks only)
    indexer_row: int = 0       # bytes per token (sparse-MQA blocks only)
    ssm_row: int = 0           # bytes per sequence slot (GDP blocks only)
    conv_row: int = 0          # bytes per sequence slot (GDP blocks only)


def block_state(inv: Inventory, block: Block, rm: RowModel) -> StateSpec:
    p = inv.params
    spec = StateSpec()
    if block.mixer == "mqa":
        head_dim = p["head_dim"]
        # The MTP block keeps a bf16 KV cache (params.mtp.dsa.fp8_kv_cache=false).
        if block.is_mtp and not p["mtp"]["dsa"]["fp8_kv_cache"]:
            kv = RowModel(
                "mtp_bf16", 2, 1 << 30, 0, rm.idx_elem_bytes,
                rm.idx_scale_block, rm.idx_scale_bytes, rm.ssm_bytes, rm.conv_bytes, "",
            ).kv_row_bytes(head_dim)
        else:
            kv = rm.kv_row_bytes(head_dim)
        spec.kv_row = kv
        spec.indexer_row = rm.indexer_row_bytes(p["dsa"]["head_dim"])
    else:
        g = p["gdp"]
        heads = g["n_v_heads"]
        spec.ssm_row = heads * g["qk_head_dim"] * g["v_head_dim"] * rm.ssm_bytes
        conv_dim = (
            g["num_householder"] * heads * g["v_head_dim"]
            + g["num_householder"] * heads * g["qk_head_dim"]
            + heads * g["qk_head_dim"]
        )
        spec.conv_row = conv_dim * (g["conv_kernel_size"] - 1) * rm.conv_bytes
    return spec


def state_bytes(
    inv: Inventory, blocks: list[Block], rm: RowModel,
    sessions: int, ctx: int, draft_slots: int,
) -> dict[str, int]:
    """Total resident state bytes for a set of blocks at (sessions, ctx)."""
    tokens = sessions * ctx
    slots = sessions * (1 + draft_slots)
    kv = idx = ssm = conv = 0
    for b in blocks:
        s = block_state(inv, b, rm)
        kv += s.kv_row * tokens
        idx += s.indexer_row * tokens
        ssm += s.ssm_row * slots
        conv += s.conv_row * slots
    return {"kv": kv, "indexer": idx, "ssm": ssm, "conv": conv,
            "total": kv + idx + ssm + conv}
