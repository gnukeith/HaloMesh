#!/usr/bin/env python3
"""Lossless 3-node TP=3 sharder for HaloMesh.

Copies raw safetensors bytes only: no casts, no transposes, no re-quantization.
Supports DeepSeek-V4.1-Flash-1214 (default) and the DFly2-B6 drafter (--dfly2).

Layout rules are the verified split in THEORY.md and the HaloMesh architecture
notes:
  * attention output groups (8) stay intact; layer l gives rank l % 3 two groups
    and each other rank three, groups in numeric order;
  * routed and shared MoE experts split intermediate channels 768/768/768
    (or any 32-aligned three-way split for a synthetic test spec);
  * embedding columns and LM head rows split with 32-element block alignment;
  * P-plan dense sharding covers wq_a/wkv/ffn.gate/compressor/hc_*_fn while
    keeping rotating 2/3/3 attention groups and replicated indexer.wq_b;
  * Engram hash columns use owner = (head + ngram_idx + 2) % 3, so Layer-1
    4-gram rank 0 owns 2 columns and every rank still owns 8 columns total;
  * each rank's Engram rows are packed into 4 KiB blocks of 15 x 272 B slots
    (256 B weight + 8 B scale + 8 B zero pad, plus 16 B trailing zero pad);
  * text.bin writes all dense (non-routed) tensors first at offset 0, then
    routed experts; --pack-bitexact enables all lossless codecs, --pack-zip3
    selects only smaller HMZ3 linear weights, and --pack-hmu2 selects only
    smaller HMU2 F8_E8M0 scale tensors (combine with --pack-zip3 if desired).
    --repack-zip3 / --repack-hmu2 read existing manifests and sections without
    opening a checkpoint; combine them to repack both codecs. Use .hmidx to
    load packed shards. DFly2 metadata uses the .dfly suffix alongside target
    files.

The manifest stores decimal strings for every offset/length/prime/multiplier so
no consumer parses them through a lossy float.
"""

from __future__ import annotations

import argparse
from bisect import bisect_left
from collections import deque
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
import os
import re
import struct
import sys
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Iterable, Sequence

MANIFEST_VERSION = 2
LAYOUT_ID = "halomesh-shard-v2"
WORLD_SIZE = 3
ALIGNMENT_BYTES = 256
ENGRAM_OWNER_ROTATION = 2

ENGRAM_BLOCK_BYTES = 4096
ENGRAM_ROW_SLOT_BYTES = 272
ENGRAM_ROWS_PER_BLOCK = 15
ENGRAM_WEIGHT_BYTES = 256
ENGRAM_SCALE_BYTES = 8
ENGRAM_SLOT_PAD_BYTES = 8

DTYPE_BYTES = {
    "BF16": 2,
    "F16": 2,
    "F32": 4,
    "F64": 8,
    "I8": 1,
    "F8_E4M3": 1,
    "F8_E8M0": 1,
    "I64": 8,
}

READ_CHUNK_BYTES = 4 * 1024 * 1024


class ShardError(RuntimeError):
    pass


def align_up(value: int, alignment: int = ALIGNMENT_BYTES) -> int:
    return (value + alignment - 1) // alignment * alignment


def _prod(shape: Iterable[int]) -> int:
    result = 1
    for dim in shape:
        result *= int(dim)
    return result


def _is_prime(n: int) -> bool:
    if n < 2:
        return False
    small = (2, 3, 5, 7, 11, 13, 17, 19, 23, 29, 31, 37)
    for p in small:
        if n == p:
            return True
        if n % p == 0:
            return False
    d = n - 1
    s = 0
    while d % 2 == 0:
        d //= 2
        s += 1
    # Deterministic for all 64-bit integers.
    for a in (2, 325, 9375, 28178, 450775, 9780504, 1795265022):
        if a % n == 0:
            continue
        x = pow(a, d, n)
        if x == 1 or x == n - 1:
            continue
        for _ in range(s - 1):
            x = (x * x) % n
            if x == n - 1:
                break
        else:
            return False
    return True


def find_next_prime(start: int, seen: set[int]) -> int:
    candidate = start + 1
    while not _is_prime(candidate) or candidate in seen:
        candidate += 1
    seen.add(candidate)
    return candidate


def compute_engram_primes(
    layer_ids: tuple[int, ...],
    max_ngram_size: int,
    n_heads: int,
    vocab_start: int,
) -> tuple[tuple[int, ...], ...]:
    seen: set[int] = set()
    layers: list[tuple[int, ...]] = []
    for _ in layer_ids:
        flat: list[int] = []
        for _ngram in range(max_ngram_size - 1):
            current = vocab_start - 1
            for _head in range(n_heads):
                current = find_next_prime(current, seen)
                flat.append(current)
        layers.append(tuple(flat))
    return tuple(layers)


def split32(dim: int, world: int = WORLD_SIZE) -> list[int]:
    """Split a 32-aligned dimension; earliest ranks take remainder blocks."""
    if dim <= 0 or dim % 32 != 0:
        raise ShardError(f"dimension {dim} is not a positive multiple of 32")
    blocks = dim // 32
    if blocks < world:
        raise ShardError(f"dimension {dim} has fewer than {world} 32-element blocks")
    base, rem = divmod(blocks, world)
    return [(base + (1 if rank < rem else 0)) * 32 for rank in range(world)]


def split_rows_any(dim: int, world: int = WORLD_SIZE) -> list[int]:
    """Split an arbitrary row count, earliest ranks take the remainder."""
    if dim < world:
        raise ShardError(f"dimension {dim} is smaller than world size {world}")
    base, rem = divmod(dim, world)
    return [base + (1 if rank < rem else 0) for rank in range(world)]


def attention_kv_extents(q_lora: int, wkv_dim: int) -> list[int]:
    """P-plan split of wkv rows that balances combined q+wkv rows per rank."""
    q_ext = split32(q_lora)
    combined = split32(q_lora + wkv_dim)
    return [combined[r] - q_ext[r] for r in range(WORLD_SIZE)]


def group_allocation(layer_index: int) -> dict[int, tuple[int, int]]:
    """Return rank -> (first_group, group_count) for 8 output groups."""
    special = layer_index % WORLD_SIZE
    others = [r for r in range(WORLD_SIZE) if r != special]
    return {
        special: (0, 2),
        others[0]: (2, 3),
        others[1]: (5, 3),
    }


def engram_column_owner(col: int, n_heads: int) -> int:
    ngram_idx, head = divmod(col, n_heads)
    return (head + ngram_idx + ENGRAM_OWNER_ROTATION) % WORLD_SIZE


@dataclass(frozen=True)
class ModelSpec:
    mode: str
    model_id: str
    hidden: int
    vocab: int
    o_groups: int
    heads_per_group: int
    head_dim: int
    q_lora: int
    wkv_dim: int
    o_lora: int
    moe_inter: int
    hc_mult: int
    indexer_heads: int
    indexer_dim: int
    text_layers: int
    mtp_layers: int
    text_experts: int
    mtp_experts: int
    dfly_layers: int
    dfly_experts: int
    vision_blocks: int
    vision_dim: int
    vision_mlp_dim: int
    vision_patch_dim: int
    corr_rel_cols: int
    markov_dim: int
    engram_layer_ids: tuple[int, ...]
    engram_head_dim: int
    engram_n_heads: int
    engram_max_ngram: int
    engram_num_embeddings: tuple[int, ...]
    engram_primes: tuple[tuple[int, ...], ...]
    engram_multipliers: tuple[tuple[int, ...], ...]
    engram_compressed_vocab: int
    engram_raw_vocab: int
    engram_pad_token_id: int
    dspine2_block_size: int = 8
    dspine2_aux_layers: int = 4
    dspine2_aux_rank: int = 1024
    dspine2_ctx_rank: int = 512
    dspine2_core_k: int = 8192
    dspine2_translator_rank: int = 512
    dspine2_spine_dim: int = 512
    dspine2_tail_inter: int = 5120
    dspine2_hops: int = 2

    @property
    def group_rows(self) -> int:
        return self.heads_per_group * self.head_dim

    @property
    def q_out(self) -> int:
        return self.o_groups * self.group_rows

    @property
    def num_heads(self) -> int:
        return self.o_groups * self.heads_per_group

    @property
    def o_out(self) -> int:
        return self.o_groups * self.o_lora

    @property
    def engram_n_cols(self) -> int:
        return (self.engram_max_ngram - 1) * self.engram_n_heads


TARGET_MULTIPLIERS = (
    (76632096046245, 4839876093313, 35959672319349, 73987337458391),
    (67716810739261, 51510806800915, 30921347202721, 82619226485591),
)


def real_target_spec() -> ModelSpec:
    layer_ids = (1, 14)
    primes = compute_engram_primes(layer_ids, 4, 8, 16_000_000)
    expected_rows = (384_006_168, 384_016_682)
    for idx, rows in enumerate(expected_rows):
        if sum(primes[idx]) != rows:
            raise ShardError(f"Engram primes sum mismatch for layer index {idx}")
    return ModelSpec(
        mode="target",
        model_id="deepseek-v4.1-flash-1214",
        hidden=5120,
        vocab=129_280,
        o_groups=8,
        heads_per_group=8,
        head_dim=512,
        q_lora=1280,
        wkv_dim=512,
        o_lora=1024,
        moe_inter=2304,
        hc_mult=4,
        indexer_heads=32,
        indexer_dim=128,
        text_layers=40,
        mtp_layers=3,
        text_experts=384,
        mtp_experts=128,
        dfly_layers=0,
        dfly_experts=0,
        vision_blocks=32,
        vision_dim=1024,
        vision_mlp_dim=5632,
        vision_patch_dim=588,
        corr_rel_cols=16,
        markov_dim=256,
        engram_layer_ids=layer_ids,
        engram_head_dim=256,
        engram_n_heads=8,
        engram_max_ngram=4,
        engram_num_embeddings=expected_rows,
        engram_primes=primes,
        engram_multipliers=TARGET_MULTIPLIERS,
        engram_compressed_vocab=99_092,
        engram_raw_vocab=129_280,
        engram_pad_token_id=2,
    )


def real_dfly2_spec() -> ModelSpec:
    return ModelSpec(
        mode="dfly2",
        model_id="dfly2-b6",
        hidden=5120,
        vocab=129_280,
        o_groups=8,
        heads_per_group=8,
        head_dim=512,
        q_lora=1280,
        wkv_dim=512,
        o_lora=1024,
        moe_inter=2304,
        hc_mult=4,
        indexer_heads=32,
        indexer_dim=128,
        text_layers=0,
        mtp_layers=0,
        text_experts=0,
        mtp_experts=0,
        dfly_layers=3,
        dfly_experts=128,
        vision_blocks=0,
        vision_dim=0,
        vision_mlp_dim=0,
        vision_patch_dim=0,
        corr_rel_cols=16,
        markov_dim=256,
        engram_layer_ids=(),
        engram_head_dim=256,
        engram_n_heads=8,
        engram_max_ngram=4,
        engram_num_embeddings=(),
        engram_primes=(),
        engram_multipliers=(),
        engram_compressed_vocab=99_092,
        engram_raw_vocab=129_280,
        engram_pad_token_id=2,
    )


def real_dspine2_spec() -> ModelSpec:
    return ModelSpec(
        mode="dspine2",
        model_id="dspine2-b8",
        hidden=5120,
        vocab=129_280,
        o_groups=8,
        heads_per_group=8,
        head_dim=512,
        q_lora=1280,
        wkv_dim=512,
        o_lora=1024,
        moe_inter=2304,
        hc_mult=4,
        indexer_heads=32,
        indexer_dim=128,
        text_layers=0,
        mtp_layers=3,
        text_experts=0,
        mtp_experts=128,
        dfly_layers=0,
        dfly_experts=0,
        vision_blocks=0,
        vision_dim=0,
        vision_mlp_dim=0,
        vision_patch_dim=0,
        corr_rel_cols=16,
        markov_dim=256,
        engram_layer_ids=(),
        engram_head_dim=256,
        engram_n_heads=8,
        engram_max_ngram=4,
        engram_num_embeddings=(),
        engram_primes=(),
        engram_multipliers=(),
        engram_compressed_vocab=99_092,
        engram_raw_vocab=129_280,
        engram_pad_token_id=2,
        dspine2_block_size=8,
        dspine2_aux_layers=4,
        dspine2_aux_rank=1024,
        dspine2_ctx_rank=512,
        dspine2_core_k=8192,
        dspine2_translator_rank=512,
        dspine2_spine_dim=512,
        dspine2_tail_inter=5120,
        dspine2_hops=2,
    )


def tiny_target_spec() -> ModelSpec:
    """Small synthetic spec for full byte-copy round-trip tests."""
    layer_ids = (1, 2)
    primes = compute_engram_primes(layer_ids, 4, 8, 12)
    rows = tuple(sum(layer) for layer in primes)
    return ModelSpec(
        mode="target",
        model_id="synthetic-target",
        hidden=160,
        vocab=128,
        o_groups=8,
        heads_per_group=2,
        head_dim=16,
        q_lora=96,
        wkv_dim=96,
        o_lora=64,
        moe_inter=96,
        hc_mult=4,
        indexer_heads=4,
        indexer_dim=32,
        text_layers=3,
        mtp_layers=2,
        text_experts=4,
        mtp_experts=3,
        dfly_layers=0,
        dfly_experts=0,
        vision_blocks=2,
        vision_dim=32,
        vision_mlp_dim=64,
        vision_patch_dim=18,
        corr_rel_cols=4,
        markov_dim=256,
        engram_layer_ids=layer_ids,
        engram_head_dim=256,
        engram_n_heads=8,
        engram_max_ngram=4,
        engram_num_embeddings=rows,
        engram_primes=primes,
        engram_multipliers=((3, 5, 7, 11), (13, 17, 19, 23)),
        engram_compressed_vocab=99_092,
        engram_raw_vocab=129_280,
        engram_pad_token_id=2,
    )


def tiny_dfly2_spec() -> ModelSpec:
    return ModelSpec(
        mode="dfly2",
        model_id="synthetic-dfly2",
        hidden=160,
        vocab=128,
        o_groups=8,
        heads_per_group=2,
        head_dim=16,
        q_lora=64,
        wkv_dim=32,
        o_lora=64,
        moe_inter=96,
        hc_mult=4,
        indexer_heads=4,
        indexer_dim=32,
        text_layers=0,
        mtp_layers=0,
        text_experts=0,
        mtp_experts=0,
        dfly_layers=3,
        dfly_experts=4,
        vision_blocks=0,
        vision_dim=0,
        vision_mlp_dim=0,
        vision_patch_dim=0,
        corr_rel_cols=4,
        markov_dim=256,
        engram_layer_ids=(),
        engram_head_dim=256,
        engram_n_heads=8,
        engram_max_ngram=4,
        engram_num_embeddings=(),
        engram_primes=(),
        engram_multipliers=(),
        engram_compressed_vocab=99_092,
        engram_raw_vocab=129_280,
        engram_pad_token_id=2,
    )


def tiny_dspine2_spec() -> ModelSpec:
    return ModelSpec(
        mode="dspine2",
        model_id="synthetic-dspine2",
        hidden=160,
        vocab=128,
        o_groups=8,
        heads_per_group=2,
        head_dim=16,
        q_lora=64,
        wkv_dim=32,
        o_lora=64,
        moe_inter=96,
        hc_mult=4,
        indexer_heads=4,
        indexer_dim=32,
        text_layers=0,
        mtp_layers=3,
        text_experts=0,
        mtp_experts=4,
        dfly_layers=0,
        dfly_experts=0,
        vision_blocks=0,
        vision_dim=0,
        vision_mlp_dim=0,
        vision_patch_dim=0,
        corr_rel_cols=4,
        markov_dim=256,
        engram_layer_ids=(),
        engram_head_dim=256,
        engram_n_heads=8,
        engram_max_ngram=4,
        engram_num_embeddings=(),
        engram_primes=(),
        engram_multipliers=(),
        engram_compressed_vocab=99_092,
        engram_raw_vocab=129_280,
        engram_pad_token_id=2,
        dspine2_block_size=8,
        dspine2_aux_layers=4,
        dspine2_aux_rank=96,
        dspine2_ctx_rank=96,
        dspine2_core_k=64,
        dspine2_translator_rank=96,
        dspine2_spine_dim=96,
        dspine2_tail_inter=160,
        dspine2_hops=2,
    )


@dataclass(frozen=True)
class TensorMeta:
    name: str
    dtype: str
    stored_shape: tuple[int, ...]
    source_file: str
    source_file_size: int
    data_offset: int
    header_bytes: int
    abs_offset: int
    length: int


class Checkpoint:
    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        if not self.model_dir.is_dir():
            raise ShardError(f"model directory not found: {self.model_dir}")
        shard_files = sorted(
            p for p in self.model_dir.glob("*.safetensors") if p.is_file()
        )
        if not shard_files:
            raise ShardError(f"no .safetensors files in {self.model_dir}")
        partial = sorted(self.model_dir.glob("*.safetensors.part"))
        if partial:
            names = ", ".join(p.name for p in partial)
            raise ShardError(f"incomplete checkpoint files present: {names}")

        index_path = self.model_dir / "model.safetensors.index.json"
        index_weight_map: dict[str, str] | None = None
        if index_path.is_file():
            try:
                index = json.loads(index_path.read_text(encoding="utf-8"))
                index_weight_map = index["weight_map"]
            except (OSError, ValueError, KeyError) as exc:
                raise ShardError(f"invalid index {index_path}: {exc}") from exc
            if not isinstance(index_weight_map, dict) or not index_weight_map:
                raise ShardError(f"index has empty weight_map: {index_path}")
            referenced = set(index_weight_map.values())
            present = {p.name for p in shard_files}
            missing = sorted(referenced - present)
            extra = sorted(present - referenced)
            if missing:
                raise ShardError(f"missing checkpoint shards: {', '.join(missing)}")
            if extra:
                raise ShardError(f"unexpected checkpoint shards: {', '.join(extra)}")

        self.tensors: dict[str, TensorMeta] = {}
        self.source_files: dict[str, dict[str, int | str]] = {}
        for path in shard_files:
            self.source_files[path.name] = self._parse_file(path, index_weight_map)

        if index_weight_map is not None:
            expected_names = set(index_weight_map)
            actual_names = set(self.tensors)
            missing_names = expected_names - actual_names
            extra_names = actual_names - expected_names
            if missing_names:
                sample = sorted(missing_names)[:3]
                raise ShardError(
                    f"checkpoint is missing {len(missing_names)} tensors from index: {sample}"
                )
            if extra_names:
                sample = sorted(extra_names)[:3]
                raise ShardError(
                    f"checkpoint has {len(extra_names)} tensors not in index: {sample}"
                )
            for name, filename in index_weight_map.items():
                meta = self.tensors[name]
                if meta.source_file != filename:
                    raise ShardError(
                        f"tensor {name} mapped to {filename} but found in {meta.source_file}"
                    )

    def _parse_file(self, path: Path, index_weight_map: dict[str, str] | None) -> dict[str, int | str]:
        size = path.stat().st_size
        if size < 8:
            raise ShardError(f"truncated safetensors file: {path}")
        with path.open("rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            if header_len == 0 or header_len > size - 8 or header_len > 512 * 1024 * 1024:
                raise ShardError(f"invalid safetensors header length in {path.name}")
            header_bytes = fh.read(header_len)
        try:
            header = json.loads(header_bytes.decode("utf-8"))
        except (UnicodeDecodeError, ValueError) as exc:
            raise ShardError(f"invalid JSON header in {path.name}: {exc}") from exc
        if not isinstance(header, dict):
            raise ShardError(f"header is not an object in {path.name}")
        data = {k: v for k, v in header.items() if k != "__metadata__"}
        if not data:
            raise ShardError(f"empty tensor map in {path.name}")
        data_start = 8 + int(header_len)
        data_len = size - data_start
        intervals: list[tuple[int, int, str]] = []
        for name, entry in data.items():
            if not isinstance(entry, dict):
                raise ShardError(f"{path.name}: entry {name} is not an object")
            dtype = entry.get("dtype")
            shape = entry.get("shape")
            offsets = entry.get("data_offsets")
            if dtype not in DTYPE_BYTES:
                raise ShardError(f"{path.name}: {name} has unsupported dtype {dtype!r}")
            if (
                not isinstance(shape, list)
                or not shape
                or any(not isinstance(d, int) or isinstance(d, bool) or d <= 0 for d in shape)
            ):
                raise ShardError(f"{path.name}: {name} has invalid shape {shape!r}")
            if (
                not isinstance(offsets, list)
                or len(offsets) != 2
                or any(not isinstance(v, int) or isinstance(v, bool) for v in offsets)
            ):
                raise ShardError(f"{path.name}: {name} has invalid data_offsets {offsets!r}")
            begin, end = offsets
            expected_len = _prod(shape) * DTYPE_BYTES[dtype]
            if begin < 0 or end < begin or end > data_len:
                raise ShardError(f"{path.name}: {name} offsets out of range")
            if end - begin != expected_len:
                raise ShardError(
                    f"{path.name}: {name} length {end - begin} != shape/dtype {expected_len}"
                )
            if name in self.tensors:
                raise ShardError(f"duplicate tensor name {name} in {path.name}")
            if index_weight_map is not None and index_weight_map.get(name) != path.name:
                raise ShardError(f"{name} present in {path.name} outside its index mapping")
            meta = TensorMeta(
                name=name,
                dtype=dtype,
                stored_shape=tuple(shape),
                source_file=path.name,
                source_file_size=size,
                data_offset=begin,
                header_bytes=int(header_len),
                abs_offset=data_start + begin,
                length=end - begin,
            )
            self.tensors[name] = meta
            intervals.append((begin, end, name))
        intervals.sort()
        cursor = 0
        for begin, end, name in intervals:
            if begin != cursor:
                kind = "overlap" if begin < cursor else "hole"
                raise ShardError(f"{path.name}: {kind} before tensor {name}")
            cursor = end
        if cursor != data_len:
            raise ShardError(f"{path.name}: trailing bytes after tensor data")
        return {"size": size, "data_start": data_start, "data_len": data_len}


@dataclass(frozen=True)
class SliceSpec:
    axis: str  # "full" | "row" | "col" | "flat"
    origin: int
    extent: int
    local_origin: int
    local_extent: int


@dataclass
class TensorPlan:
    name: str
    dtype: str
    stored_shape: tuple[int, ...]
    logical_shape: tuple[int, ...]
    section: str
    source_file: str
    source_file_size: int
    source_abs_offset: int
    source_length: int
    replicated: bool
    axis: str
    scale_partner: str | None
    per_rank_slices: list[list[SliceSpec]]
    local_shapes: list[tuple[int, ...]]
    local_lengths: list[int]


@dataclass
class EngramColumnPlan:
    col: int
    ngram_idx: int
    head: int
    owner: int
    prime: int
    offset: int
    local_row_start: int = 0


@dataclass
class EngramRankPlan:
    rank: int
    columns: list[EngramColumnPlan]
    local_rows: int
    blocks: int
    file_size: int


@dataclass
class EngramLayerPlan:
    layer_index: int
    layer_id: int
    columns: list[EngramColumnPlan]
    primes: tuple[int, ...]
    offsets: tuple[int, ...]
    multipliers: tuple[int, ...]
    num_rows: int
    weight_meta: TensorMeta
    scale_meta: TensorMeta
    rank_plans: list[EngramRankPlan]


@dataclass
class ShardPlan:
    spec: ModelSpec
    tensors: dict[str, TensorPlan]
    engram_layers: list[EngramLayerPlan]
    engram_table_names: set[str]


def _scale_partner(name: str, meta_map: dict[str, TensorMeta]) -> str | None:
    if name.endswith(".weight"):
        candidate = name[:-7] + ".scale"
        if candidate in meta_map:
            return candidate
    elif name.endswith(".scale"):
        candidate = name[:-6] + ".weight"
        if candidate in meta_map:
            return candidate
    return None


def _section_for(name: str, mode: str) -> str:
    if mode == "dfly2":
        return "dfly"
    if mode == "dspine2":
        return "dspine2"
    if name.startswith("mtp."):
        return "mtp"
    if name.startswith("vision.") or name.startswith("aligner.") or name in (
        "image_start",
        "image_end",
        "image_newline",
    ):
        return "vision"
    return "text"


def _is_routed_tensor(name: str) -> bool:
    return ".ffn.experts." in name


def _natural_key(name: str) -> tuple:
    parts = re.split(r"(\d+)", name)
    return tuple(
        (0, int(part)) if part.isdigit() else (1, part)
        for part in parts
        if part
    )


def _section_write_order(names: Sequence[str]) -> list[str]:
    """Dense non-routed tensors first (offset 0), then numeric layer/expert order."""
    return sorted(names, key=lambda n: (_is_routed_tensor(n), _natural_key(n)))


def _layer_expert_indices(name: str) -> tuple[int, int]:
    layer = 0xFFFFFFFF
    expert = 0xFFFFFFFF
    m = re.search(r"(?:^|\.)(?:layers|mtp)\.(\d+)\.", name)
    if m:
        layer = int(m.group(1))
    m = re.search(r"\.ffn\.experts\.(\d+)\.", name)
    if m:
        expert = int(m.group(1))
    return layer, expert


def build_plan(spec: ModelSpec, ckpt: Checkpoint) -> ShardPlan:
    if spec.engram_layer_ids:
        if spec.engram_head_dim != ENGRAM_WEIGHT_BYTES or spec.engram_n_heads != 8:
            raise ShardError("Engram layout requires head_dim=256 and n_heads=8")
        if spec.engram_max_ngram != 4:
            raise ShardError("Engram layout requires max_ngram_size=4")

    headers = ckpt.tensors
    plans: dict[str, TensorPlan] = {}
    engram_layers: list[EngramLayerPlan] = []
    engram_table_names: set[str] = set()
    engram_weight_meta: dict[int, TensorMeta] = {}
    engram_scale_meta: dict[int, TensorMeta] = {}

    def req(meta: TensorMeta, dtype: str, shape: Sequence[int]) -> None:
        expected = tuple(int(d) for d in shape)
        if meta.dtype != dtype or meta.stored_shape != expected:
            raise ShardError(
                f"{meta.name}: expected {dtype} {list(expected)}, "
                f"got {meta.dtype} {list(meta.stored_shape)}"
            )

    def replica(meta: TensorMeta, logical_shape: Sequence[int] | None = None) -> TensorPlan:
        elems = _prod(meta.stored_shape)
        sl = SliceSpec("full", 0, elems, 0, elems)
        length = meta.length
        return TensorPlan(
            name=meta.name,
            dtype=meta.dtype,
            stored_shape=meta.stored_shape,
            logical_shape=tuple(logical_shape) if logical_shape is not None else meta.stored_shape,
            section=_section_for(meta.name, spec.mode),
            source_file=meta.source_file,
            source_file_size=meta.source_file_size,
            source_abs_offset=meta.abs_offset,
            source_length=length,
            replicated=True,
            axis="full",
            scale_partner=_scale_partner(meta.name, headers),
            per_rank_slices=[[sl], [sl], [sl]],
            local_shapes=[meta.stored_shape] * WORLD_SIZE,
            local_lengths=[length] * WORLD_SIZE,
        )

    def partition_axis(
        meta: TensorMeta,
        axis: str,
        per_rank_intervals: list[list[tuple[int, int]]],
        logical_shape: Sequence[int] | None = None,
    ) -> TensorPlan:
        if axis not in ("row", "col"):
            raise ShardError(f"internal: bad axis {axis}")
        if len(meta.stored_shape) == 1:
            if axis != "row":
                raise ShardError(f"{meta.name}: 1D tensor cannot be column-sliced")
            rows = meta.stored_shape[0]
            cols = 1
        elif len(meta.stored_shape) == 2:
            rows, cols = meta.stored_shape
        else:
            raise ShardError(f"{meta.name}: axis slice requires 1D or 2D tensor")
        dim = rows if axis == "row" else cols
        itemsize = DTYPE_BYTES[meta.dtype]
        row_bytes = cols * itemsize
        per_rank_slices: list[list[SliceSpec]] = []
        local_shapes: list[tuple[int, ...]] = []
        local_lengths: list[int] = []
        coverage: list[tuple[int, int, int, int]] = []
        for rank in range(WORLD_SIZE):
            chunks = sorted(per_rank_intervals[rank], key=lambda oe: oe[0])
            if not chunks:
                raise ShardError(f"{meta.name}: rank {rank} has no slices")
            local_cursor = 0
            rank_slices: list[SliceSpec] = []
            for origin, extent in chunks:
                if origin < 0 or extent <= 0 or origin + extent > dim:
                    raise ShardError(
                        f"{meta.name}: rank {rank} invalid slice {origin}+{extent} of {dim}"
                    )
                rank_slices.append(SliceSpec(axis, origin, extent, local_cursor, extent))
                local_cursor += extent
                coverage.append((origin, origin + extent, rank, len(rank_slices) - 1))
            per_rank_slices.append(rank_slices)
            if axis == "row" and len(meta.stored_shape) == 1:
                local_shapes.append((local_cursor,))
                local_lengths.append(local_cursor * itemsize)
            elif axis == "row":
                local_shapes.append((local_cursor, cols))
                local_lengths.append(local_cursor * row_bytes)
            else:
                local_shapes.append((rows, local_cursor))
                local_lengths.append(rows * local_cursor * itemsize)
        coverage.sort()
        cursor = 0
        for begin, end, _rank, _idx in coverage:
            if begin != cursor:
                raise ShardError(
                    f"{meta.name}: slices do not cover source exactly ({cursor} vs {begin})"
                )
            cursor = end
        if cursor != dim:
            raise ShardError(f"{meta.name}: slices end at {cursor}, expected {dim}")
        for rank in range(WORLD_SIZE):
            if local_lengths[rank] != _prod(local_shapes[rank]) * itemsize:
                raise ShardError(f"{meta.name}: local length mismatch on rank {rank}")
        return TensorPlan(
            name=meta.name,
            dtype=meta.dtype,
            stored_shape=meta.stored_shape,
            logical_shape=tuple(logical_shape) if logical_shape is not None else meta.stored_shape,
            section=_section_for(meta.name, spec.mode),
            source_file=meta.source_file,
            source_file_size=meta.source_file_size,
            source_abs_offset=meta.abs_offset,
            source_length=meta.length,
            replicated=False,
            axis=axis,
            scale_partner=_scale_partner(meta.name, headers),
            per_rank_slices=per_rank_slices,
            local_shapes=local_shapes,
            local_lengths=local_lengths,
        )

    def split_custom_axis(
        meta: TensorMeta,
        axis: str,
        extents: Sequence[int],
        divisor: int = 1,
        logical_dim: int | None = None,
        logical_shape: Sequence[int] | None = None,
    ) -> TensorPlan:
        dim = meta.stored_shape[0] if axis == "row" else meta.stored_shape[1]
        want = logical_dim if logical_dim is not None else dim * divisor
        if len(extents) != WORLD_SIZE or sum(extents) != want or dim * divisor != want:
            raise ShardError(f"{meta.name}: invalid custom split {list(extents)} of {want}")
        intervals: list[list[tuple[int, int]]] = []
        prefix = 0
        for ext in extents:
            if ext <= 0 or prefix % divisor or ext % divisor:
                raise ShardError(f"{meta.name}: split not divisible by {divisor}")
            intervals.append([(prefix // divisor, ext // divisor)])
            prefix += ext
        return partition_axis(meta, axis, intervals, logical_shape=logical_shape)

    def split32_axis(
        meta: TensorMeta,
        axis: str,
        logical_dim: int,
        divisor: int = 1,
        logical_shape: Sequence[int] | None = None,
    ) -> TensorPlan:
        return split_custom_axis(
            meta,
            axis,
            split32(logical_dim),
            divisor=divisor,
            logical_dim=logical_dim,
            logical_shape=logical_shape,
        )

    def group_axis(
        meta: TensorMeta,
        layer_index: int,
        axis: str,
        units_per_group: int,
    ) -> TensorPlan:
        dim = meta.stored_shape[0] if axis == "row" else meta.stored_shape[1]
        if spec.o_groups * units_per_group != dim:
            raise ShardError(
                f"{meta.name}: {spec.o_groups} groups x {units_per_group} != {dim}"
            )
        alloc = group_allocation(layer_index)
        intervals: list[list[tuple[int, int]]] = []
        for rank in range(WORLD_SIZE):
            start_g, count_g = alloc[rank]
            intervals.append([(start_g * units_per_group, count_g * units_per_group)])
        return partition_axis(meta, axis, intervals)

    def flat_partition(meta: TensorMeta) -> TensorPlan:
        total = _prod(meta.stored_shape)
        itemsize = DTYPE_BYTES[meta.dtype]
        base, rem = divmod(total, WORLD_SIZE)
        parts = [base + (1 if r < rem else 0) for r in range(WORLD_SIZE)]
        if any(p <= 0 for p in parts):
            raise ShardError(f"{meta.name}: too small for flat split")
        slices_per_rank: list[list[SliceSpec]] = []
        local_shapes: list[tuple[int, ...]] = []
        local_lengths: list[int] = []
        origin = 0
        for r in range(WORLD_SIZE):
            extent = parts[r]
            slices_per_rank.append([SliceSpec("flat", origin, extent, 0, extent)])
            local_shapes.append((extent,))
            local_lengths.append(extent * itemsize)
            origin += extent
        if origin != total:
            raise ShardError(f"{meta.name}: flat coverage mismatch")
        return TensorPlan(
            name=meta.name,
            dtype=meta.dtype,
            stored_shape=meta.stored_shape,
            logical_shape=meta.stored_shape,
            section=_section_for(meta.name, spec.mode),
            source_file=meta.source_file,
            source_file_size=meta.source_file_size,
            source_abs_offset=meta.abs_offset,
            source_length=meta.length,
            replicated=False,
            axis="flat",
            scale_partner=_scale_partner(meta.name, headers),
            per_rank_slices=slices_per_rank,
            local_shapes=local_shapes,
            local_lengths=local_lengths,
        )

    text_layer_re = re.compile(r"^layers\.(\d+)\.(.+)$")
    mtp_re = re.compile(r"^mtp\.(\d+)\.(.+)$")
    dfly_layer_re = re.compile(r"^model\.layers\.(\d+)\.(.+)$")
    expert_re = re.compile(r"^ffn\.experts\.(\d+)\.(w1|w2|w3)\.(weight|scale)$")

    def add_routed_expert(meta: TensorMeta, which: str, kind: str, logical_rows: int, hidden: int) -> TensorPlan:
        inter = spec.moe_inter
        if kind == "weight":
            if which in ("w1", "w3"):
                req(meta, "I8", (inter, hidden // 2))
                return split32_axis(meta, "row", inter, 1, logical_shape=(inter, hidden))
            if which == "w2":
                req(meta, "I8", (hidden, inter // 2))
                return split32_axis(meta, "col", inter, 2, logical_shape=(hidden, inter))
        else:
            if which in ("w1", "w3"):
                req(meta, "F8_E8M0", (inter, hidden // 32))
                return split32_axis(meta, "row", inter, 1)
            if which == "w2":
                req(meta, "F8_E8M0", (hidden, inter // 32))
                return split32_axis(meta, "col", inter, 32)
        raise ShardError(f"internal: bad routed expert {which}.{kind}")

    def add_shared_expert(meta: TensorMeta, which: str, kind: str, fp8: bool) -> TensorPlan:
        inter = spec.moe_inter
        hidden = spec.hidden
        if fp8:
            if kind == "weight":
                if which in ("w1", "w3"):
                    req(meta, "F8_E4M3", (inter, hidden))
                    return split32_axis(meta, "row", inter)
                if which == "w2":
                    req(meta, "F8_E4M3", (hidden, inter))
                    return split32_axis(meta, "col", inter)
            else:
                if which in ("w1", "w3"):
                    req(meta, "F8_E8M0", (inter // 32, hidden // 32))
                    return split32_axis(meta, "row", inter, 32)
                if which == "w2":
                    req(meta, "F8_E8M0", (hidden // 32, inter // 32))
                    return split32_axis(meta, "col", inter, 32)
        else:
            if which in ("w1", "w3"):
                req(meta, "BF16", (inter, hidden))
                return split32_axis(meta, "row", inter)
            if which == "w2":
                req(meta, "BF16", (hidden, inter))
                return split32_axis(meta, "col", inter)
        raise ShardError(f"internal: bad shared expert {which}.{kind}")

    def add_attention(
        meta: TensorMeta,
        rest: str,
        layer_index: int,
        wo_a_fp8: bool,
        other_fp8: bool,
    ) -> TensorPlan:
        G = spec.o_groups
        Hg = spec.heads_per_group
        grp_rows = spec.group_rows
        q_lora = spec.q_lora
        o_lora = spec.o_lora
        hidden = spec.hidden
        if rest == "wq_b.weight":
            req(meta, "F8_E4M3" if other_fp8 else "BF16", (G * grp_rows, q_lora))
            return group_axis(meta, layer_index, "row", grp_rows)
        if rest == "wq_b.scale":
            if not other_fp8:
                raise ShardError(f"{meta.name}: unexpected scale for BF16 wq_b")
            req(meta, "F8_E8M0", (G * grp_rows // 32, q_lora // 32))
            return group_axis(meta, layer_index, "row", grp_rows // 32)
        if rest == "wo_a.weight":
            req(meta, "F8_E4M3" if wo_a_fp8 else "BF16", (G * o_lora, grp_rows))
            return group_axis(meta, layer_index, "row", o_lora)
        if rest == "wo_a.scale":
            if not wo_a_fp8:
                raise ShardError(f"{meta.name}: unexpected scale for BF16 wo_a")
            req(meta, "F8_E8M0", (G * o_lora // 32, grp_rows // 32))
            return group_axis(meta, layer_index, "row", o_lora // 32)
        if rest == "wo_b.weight":
            req(meta, "F8_E4M3" if other_fp8 else "BF16", (hidden, G * o_lora))
            return group_axis(meta, layer_index, "col", o_lora)
        if rest == "wo_b.scale":
            if not other_fp8:
                raise ShardError(f"{meta.name}: unexpected scale for BF16 wo_b")
            req(meta, "F8_E8M0", (hidden // 32, G * o_lora // 32))
            return group_axis(meta, layer_index, "col", o_lora // 32)
        if rest == "attn_sink":
            req(meta, "F32", (spec.num_heads,))
            return group_axis(meta, layer_index, "row", Hg)
        use_p = spec.mode == "target"
        if rest == "wq_a.weight":
            req(meta, "F8_E4M3" if other_fp8 else "BF16", (q_lora, hidden))
            return split32_axis(meta, "row", q_lora) if use_p else replica(meta)
        if rest == "wq_a.scale":
            if not other_fp8:
                raise ShardError(f"{meta.name}: unexpected scale for BF16 wq_a")
            req(meta, "F8_E8M0", (q_lora // 32, hidden // 32))
            return split32_axis(meta, "row", q_lora, 32) if use_p else replica(meta)
        if rest == "wkv.weight":
            req(meta, "F8_E4M3" if other_fp8 else "BF16", (spec.wkv_dim, hidden))
            if use_p:
                return split_custom_axis(
                    meta, "row", attention_kv_extents(q_lora, spec.wkv_dim),
                    logical_dim=spec.wkv_dim)
            return replica(meta)
        if rest == "wkv.scale":
            if not other_fp8:
                raise ShardError(f"{meta.name}: unexpected scale for BF16 wkv")
            req(meta, "F8_E8M0", (spec.wkv_dim // 32, hidden // 32))
            if use_p:
                return split_custom_axis(
                    meta, "row", attention_kv_extents(q_lora, spec.wkv_dim),
                    divisor=32, logical_dim=spec.wkv_dim)
            return replica(meta)
        if rest == "q_norm.weight":
            req(meta, "BF16", (q_lora,))
            return replica(meta)
        if rest == "kv_norm.weight":
            req(meta, "BF16", (spec.wkv_dim,))
            return replica(meta)
        if rest == "attn_norm.weight":
            req(meta, "BF16", (hidden,))
            return replica(meta)
        if rest == "ffn_norm.weight":
            req(meta, "BF16", (hidden,))
            return replica(meta)
        if rest == "compressor.norm.weight":
            req(meta, "BF16", (spec.wkv_dim,))
            return replica(meta)
        if rest == "compressor.wgate.weight":
            req(meta, "BF16", (spec.wkv_dim, hidden))
            return split32_axis(meta, "row", spec.wkv_dim) if use_p else replica(meta)
        if rest == "compressor.wkv.weight":
            req(meta, "BF16", (spec.wkv_dim, hidden))
            return split32_axis(meta, "row", spec.wkv_dim) if use_p else replica(meta)
        if rest == "indexer.k_norm.weight":
            req(meta, "BF16", (spec.indexer_dim,))
            return replica(meta)
        if rest == "indexer.weights_proj.weight":
            req(meta, "BF16", (spec.indexer_heads, hidden))
            return replica(meta)
        if rest == "indexer.wk.weight":
            req(meta, "BF16", (spec.indexer_dim, spec.wkv_dim))
            return replica(meta)
        if rest == "indexer.wq_b.weight":
            req(meta, "F8_E4M3", (spec.indexer_heads * spec.indexer_dim, q_lora))
            return replica(meta)
        if rest == "indexer.wq_b.scale":
            req(
                meta,
                "F8_E8M0",
                (spec.indexer_heads * spec.indexer_dim // 32, q_lora // 32),
            )
            return replica(meta)
        raise ShardError(f"{meta.name}: unclassified attention tensor")

    def add_ffn_common(meta: TensorMeta, rest: str, layer_index: int, expert_count: int, fp8_shared: bool) -> TensorPlan | None:
        expert_match = expert_re.match(rest)
        if expert_match:
            eid = int(expert_match.group(1))
            if eid >= expert_count:
                raise ShardError(f"{meta.name}: expert id {eid} outside 0..{expert_count - 1}")
            return add_routed_expert(
                meta,
                expert_match.group(2),
                expert_match.group(3),
                spec.moe_inter,
                spec.hidden,
            )
        use_p = spec.mode == "target"
        if rest == "ffn.gate.weight":
            req(meta, "BF16", (expert_count, spec.hidden))
            if use_p:
                return split_custom_axis(
                    meta, "row", split_rows_any(expert_count), logical_dim=expert_count)
            return replica(meta)
        if rest in ("ffn.gate.bias", "ffn.gate.bias_vl"):
            req(meta, "F32", (expert_count,))
            if use_p:
                return split_custom_axis(
                    meta, "row", split_rows_any(expert_count), logical_dim=expert_count)
            return replica(meta)
        shared_match = re.match(r"^ffn\.shared_experts\.(w1|w2|w3)\.(weight|scale)$", rest)
        if shared_match:
            return add_shared_expert(
                meta, shared_match.group(1), shared_match.group(2), fp8_shared
            )
        if rest == "hc_attn_base" or rest == "hc_ffn_base":
            req(meta, "F32", (24,))
            return replica(meta)
        if rest == "hc_attn_fn" or rest == "hc_ffn_fn":
            req(meta, "F32", (24, spec.hc_mult * spec.hidden))
            if use_p:
                return split_custom_axis(meta, "row", split_rows_any(24), logical_dim=24)
            return replica(meta)
        if rest == "hc_attn_scale" or rest == "hc_ffn_scale":
            req(meta, "F32", (3,))
            return replica(meta)
        return None

    def add_engram_aux(meta: TensorMeta, rest: str, layer_id: int) -> TensorPlan | None:
        if rest == "engram.wkv.weight":
            engram_out = spec.hidden * (spec.hc_mult + 1)
            total_cols = spec.engram_n_cols * spec.engram_head_dim
            req(meta, "F8_E4M3", (engram_out, total_cols))
            intervals: list[list[tuple[int, int]]] = []
            for rank in range(WORLD_SIZE):
                chunks = []
                for col in range(spec.engram_n_cols):
                    if engram_column_owner(col, spec.engram_n_heads) == rank:
                        chunks.append((col * spec.engram_head_dim, spec.engram_head_dim))
                intervals.append(chunks)
            return partition_axis(meta, "col", intervals)
        if rest == "engram.wkv.scale":
            engram_out = spec.hidden * (spec.hc_mult + 1)
            if engram_out % 32:
                raise ShardError(f"{meta.name}: Engram wkv rows not divisible by 32")
            scale_per_col = spec.engram_head_dim // 32
            req(
                meta,
                "F8_E8M0",
                (engram_out // 32, spec.engram_n_cols * scale_per_col),
            )
            intervals = []
            for rank in range(WORLD_SIZE):
                chunks = []
                for col in range(spec.engram_n_cols):
                    if engram_column_owner(col, spec.engram_n_heads) == rank:
                        chunks.append((col * scale_per_col, scale_per_col))
                intervals.append(chunks)
            return partition_axis(meta, "col", intervals)
        if rest in ("engram.q_weight", "engram.k_weight"):
            req(meta, "BF16", (spec.hc_mult, spec.hidden))
            return replica(meta)
        return None

    for name in sorted(headers):
        meta = headers[name]
        if spec.mode == "target":
            if name == "embed.weight":
                req(meta, "BF16", (spec.vocab, spec.hidden))
                plans[name] = split32_axis(meta, "col", spec.hidden)
                continue
            if name == "head.weight":
                req(meta, "BF16", (spec.vocab, spec.hidden))
                plans[name] = split32_axis(meta, "row", spec.vocab)
                continue
            if name == "norm.weight":
                req(meta, "BF16", (spec.hidden,))
                plans[name] = replica(meta)
                continue
            if name in ("image_start", "image_end", "image_newline"):
                req(meta, "BF16", (spec.hidden,))
                plans[name] = flat_partition(meta)
                continue
            if name == "aligner.w1.bias":
                req(meta, "BF16", (spec.hidden,))
                plans[name] = flat_partition(meta)
                continue
            if name == "aligner.w1.weight":
                req(meta, "BF16", (spec.hidden, spec.vision_dim * 9))
                plans[name] = flat_partition(meta)
                continue
            if name == "aligner.w2.bias":
                req(meta, "BF16", (spec.hidden,))
                plans[name] = flat_partition(meta)
                continue
            if name == "aligner.w2.weight":
                req(meta, "BF16", (spec.hidden, spec.hidden))
                plans[name] = flat_partition(meta)
                continue
            if name.startswith("vision."):
                vm = re.match(r"^vision\.blocks\.(\d+)\.(.+)$", name)
                if vm:
                    bid = int(vm.group(1))
                    if bid >= spec.vision_blocks:
                        raise ShardError(f"{name}: vision block id out of range")
                    rest = vm.group(2)
                    shapes = {
                        "attn.wo.bias": ("BF16", (spec.vision_dim,)),
                        "attn.wo.weight": ("BF16", (spec.vision_dim, spec.vision_dim)),
                        "attn.wqkv.bias": ("BF16", (3 * spec.vision_dim,)),
                        "attn.wqkv.weight": ("BF16", (3 * spec.vision_dim, spec.vision_dim)),
                        "mlp.w1.weight": ("BF16", (spec.vision_mlp_dim, spec.vision_dim)),
                        "mlp.w2.weight": ("BF16", (spec.vision_dim, spec.vision_mlp_dim // 2)),
                        "norm1.weight": ("BF16", (spec.vision_dim,)),
                        "norm2.weight": ("BF16", (spec.vision_dim,)),
                    }
                    if rest not in shapes:
                        raise ShardError(f"{name}: unclassified vision block tensor")
                    dt, shp = shapes[rest]
                    req(meta, dt, shp)
                    plans[name] = flat_partition(meta)
                    continue
                if name == "vision.norm.weight":
                    req(meta, "BF16", (spec.vision_dim,))
                    plans[name] = flat_partition(meta)
                    continue
                if name == "vision.patch_embed.proj.bias":
                    req(meta, "BF16", (spec.vision_dim,))
                    plans[name] = flat_partition(meta)
                    continue
                if name == "vision.patch_embed.proj.weight":
                    req(meta, "BF16", (spec.vision_dim, spec.vision_patch_dim))
                    plans[name] = flat_partition(meta)
                    continue
                raise ShardError(f"{name}: unclassified vision tensor")

            m = text_layer_re.match(name)
            if m:
                layer = int(m.group(1))
                rest = m.group(2)
                if layer >= spec.text_layers:
                    raise ShardError(f"{name}: layer index out of range")
                eng = add_engram_aux(meta, rest, layer)
                if eng is not None:
                    if layer not in spec.engram_layer_ids:
                        raise ShardError(f"{name}: Engram tensor on non-Engram layer")
                    plans[name] = eng
                    continue
                if rest == "engram.embed.weight" or rest == "engram.embed.scale":
                    if layer not in spec.engram_layer_ids:
                        raise ShardError(f"{name}: Engram tensor on non-Engram layer")
                    idx = spec.engram_layer_ids.index(layer)
                    rows = spec.engram_num_embeddings[idx]
                    if rest.endswith("embed.weight"):
                        req(meta, "F8_E4M3", (rows, ENGRAM_WEIGHT_BYTES))
                        engram_weight_meta[layer] = meta
                    else:
                        req(meta, "F8_E8M0", (rows, ENGRAM_SCALE_BYTES))
                        engram_scale_meta[layer] = meta
                    engram_table_names.add(name)
                    continue
                if rest.startswith("attn."):
                    plans[name] = add_attention(
                        meta,
                        rest[len("attn."):],
                        layer,
                        wo_a_fp8=True,
                        other_fp8=False,
                    )
                    continue
                if rest.startswith("attn_norm.") or rest.startswith("ffn_norm."):
                    req(meta, "BF16", (spec.hidden,))
                    plans[name] = replica(meta)
                    continue
                ffn = add_ffn_common(meta, rest, layer, spec.text_experts, fp8_shared=True)
                if ffn is not None:
                    plans[name] = ffn
                    continue
                raise ShardError(f"{name}: unclassified text layer tensor")

            m = mtp_re.match(name)
            if m:
                layer = int(m.group(1))
                rest = m.group(2)
                if layer >= spec.mtp_layers:
                    raise ShardError(f"{name}: mtp layer index out of range")
                if rest.startswith("attn."):
                    plans[name] = add_attention(
                        meta,
                        rest[len("attn."):],
                        layer,
                        wo_a_fp8=True,
                        other_fp8=True,
                    )
                    continue
                if rest in ("attn_norm.weight", "ffn_norm.weight"):
                    req(meta, "BF16", (spec.hidden,))
                    plans[name] = replica(meta)
                    continue
                if rest == "main_norm.weight":
                    if layer != 0:
                        raise ShardError(f"{name}: main_norm belongs to mtp.0")
                    req(meta, "BF16", (spec.hidden,))
                    plans[name] = replica(meta)
                    continue
                if rest == "main_proj.weight" or rest == "main_proj.scale":
                    if layer != 0:
                        raise ShardError(f"{name}: main_proj belongs to mtp.0")
                    total_in = spec.mtp_layers * spec.hidden
                    if rest.endswith(".weight"):
                        req(meta, "F8_E4M3", (spec.hidden, total_in))
                        plans[name] = split32_axis(meta, "col", total_in)
                    else:
                        req(meta, "F8_E8M0", (spec.hidden // 32, total_in // 32))
                        plans[name] = split32_axis(meta, "col", total_in, 32)
                    continue
                if rest == "markov_head.embed.weight" or rest == "markov_head.head.weight":
                    if layer != spec.mtp_layers - 1:
                        raise ShardError(f"{name}: markov_head belongs to final mtp layer")
                    if rest.endswith("embed.weight"):
                        req(meta, "BF16", (spec.vocab, spec.markov_dim))
                        plans[name] = split32_axis(meta, "col", spec.markov_dim)
                    else:
                        req(meta, "BF16", (spec.vocab, spec.markov_dim))
                        plans[name] = split32_axis(meta, "row", spec.vocab)
                    continue
                if rest == "confidence_head.proj.weight":
                    if layer != spec.mtp_layers - 1:
                        raise ShardError(f"{name}: confidence_head belongs to final mtp layer")
                    req(meta, "BF16", (1, spec.hidden + spec.markov_dim))
                    plans[name] = replica(meta)
                    continue
                if rest == "norm.weight":
                    req(meta, "BF16", (spec.hidden,))
                    plans[name] = replica(meta)
                    continue
                ffn = add_ffn_common(meta, rest, layer, spec.mtp_experts, fp8_shared=True)
                if ffn is not None:
                    plans[name] = ffn
                    continue
                raise ShardError(f"{name}: unclassified mtp tensor")
            raise ShardError(f"{name}: unclassified target tensor")

        if spec.mode == "dfly2":
            if name == "model.final_norm.weight":
                req(meta, "BF16", (spec.hidden,))
                plans[name] = replica(meta)
                continue
            m = dfly_layer_re.match(name)
            if m:
                layer = int(m.group(1))
                rest = m.group(2)
                if layer >= spec.dfly_layers:
                    raise ShardError(f"{name}: DFly2 layer index out of range")
                if rest.startswith("attn."):
                    plans[name] = add_attention(
                        meta,
                        rest[len("attn."):],
                        layer,
                        wo_a_fp8=False,
                        other_fp8=False,
                    )
                    continue
                if rest in ("attn_norm.weight", "ffn_norm.weight"):
                    req(meta, "BF16", (spec.hidden,))
                    plans[name] = replica(meta)
                    continue
                ffn = add_ffn_common(meta, rest, layer, spec.dfly_experts, fp8_shared=False)
                if ffn is not None:
                    plans[name] = ffn
                    continue
                raise ShardError(f"{name}: unclassified DFly2 layer tensor")

            if name.startswith("model.hidden_correction.attention."):
                rest = name[len("model.hidden_correction.attention."):]
                if rest == "q_in.weight":
                    req(meta, "BF16", (spec.q_lora, 2 * spec.hidden))
                    plans[name] = replica(meta)
                    continue
                if rest == "kv_in.weight":
                    req(meta, "BF16", (spec.wkv_dim, 2 * spec.hidden))
                    plans[name] = replica(meta)
                    continue
                if rest == "q_norm.weight":
                    req(meta, "BF16", (spec.q_lora,))
                    plans[name] = replica(meta)
                    continue
                if rest == "kv_norm.weight":
                    req(meta, "BF16", (spec.wkv_dim,))
                    plans[name] = replica(meta)
                    continue
                if rest == "block_sink":
                    req(meta, "F32", (spec.num_heads,))
                    plans[name] = group_axis(meta, 0, "row", spec.heads_per_group)
                    continue
                if rest == "block_gate.weight":
                    req(meta, "BF16", (spec.num_heads, 2 * spec.hidden))
                    plans[name] = group_axis(meta, 0, "row", spec.heads_per_group)
                    continue
                if rest in ("block_gate_bias", "block_rel_bias"):
                    req(meta, "F32", (spec.num_heads, spec.corr_rel_cols))
                    plans[name] = group_axis(meta, 0, "row", spec.heads_per_group)
                    continue
                plans[name] = add_attention(
                    meta, rest, 0, wo_a_fp8=False, other_fp8=False
                )
                continue

            if name in (
                "model.hidden_correction.embed_norm.weight",
                "model.hidden_correction.hidden_norm.weight",
            ):
                req(meta, "BF16", (spec.hidden,))
                plans[name] = replica(meta)
                continue
            if name in (
                "model.hidden_correction.gate_proj.weight",
                "model.hidden_correction.up_proj.weight",
            ):
                req(meta, "BF16", (spec.hidden, 2 * spec.hidden))
                plans[name] = split32_axis(meta, "row", spec.hidden)
                continue
            if name == "model.hidden_correction.down_proj.weight":
                req(meta, "BF16", (spec.hidden, spec.hidden))
                plans[name] = split32_axis(meta, "col", spec.hidden)
                continue
            if name == "model.mtp_fusion.eh_proj.weight":
                req(meta, "BF16", (spec.hidden, 2 * spec.hidden))
                plans[name] = split32_axis(meta, "col", 2 * spec.hidden)
                continue
            if name in (
                "model.mtp_fusion.enorm.weight",
                "model.mtp_fusion.hnorm.weight",
                "model.mtp_fusion.gate",
            ):
                req(meta, "BF16", (spec.hidden,))
                plans[name] = replica(meta)
                continue
            raise ShardError(f"{name}: unclassified DFly2 tensor")

        if spec.mode == "dspine2":
            if name.startswith("aux_hidden_fusion."):
                rest = name[len("aux_hidden_fusion."):]
                if rest == "l40_norm.weight":
                    req(meta, "BF16", (spec.hidden,))
                    plans[name] = replica(meta)
                    continue
                am = re.match(r"^aux_norms\.(\d+)\.weight$", rest)
                if am and int(am.group(1)) < spec.dspine2_aux_layers:
                    req(meta, "BF16", (spec.hidden,))
                    plans[name] = replica(meta)
                    continue
                if rest == "down.weight":
                    req(meta, "BF16", (spec.dspine2_aux_rank, spec.dspine2_aux_layers * spec.hidden))
                    plans[name] = split32_axis(meta, "row", spec.dspine2_aux_rank)
                    continue
                if rest == "gate.weight":
                    req(meta, "BF16", (spec.dspine2_aux_rank, spec.hidden))
                    plans[name] = split32_axis(meta, "row", spec.dspine2_aux_rank)
                    continue
                if rest == "gate.bias":
                    req(meta, "BF16", (spec.dspine2_aux_rank,))
                    plans[name] = split32_axis(meta, "row", spec.dspine2_aux_rank)
                    continue
                if rest == "up.weight":
                    req(meta, "BF16", (spec.hidden, spec.dspine2_aux_rank))
                    plans[name] = split32_axis(meta, "col", spec.dspine2_aux_rank)
                    continue
                raise ShardError(f"{name}: unclassified DSpine2 aux_hidden_fusion tensor")

            if name.startswith("selected_prefix_bridge."):
                rest = name[len("selected_prefix_bridge."):]
                if rest == "core_ids":
                    req(meta, "I64", (spec.dspine2_core_k,))
                    plans[name] = replica(meta)
                    continue
                if rest in (
                    "fp32_controls.raw_inv_temp",
                    "fp32_controls.read_res_scales",
                    "fp32_controls.write_scales",
                ):
                    req(meta, "F32", (spec.dspine2_hops,))
                    plans[name] = replica(meta)
                    continue
                if rest == "fp32_controls.tail_scales":
                    req(meta, "F32", (3,))
                    plans[name] = replica(meta)
                    continue
                if rest == "fp32_controls.rec_gate_biases":
                    req(meta, "F32", (max(1, spec.dspine2_hops - 1), spec.dspine2_spine_dim))
                    plans[name] = replica(meta)
                    continue
                bm = re.match(r"^(emb_norms|read_norms|state_norms)\.(\d+)\.weight$", rest)
                if bm and int(bm.group(2)) < spec.dspine2_hops:
                    req(meta, "BF16", (spec.hidden,))
                    plans[name] = replica(meta)
                    continue
                bm = re.match(r"^(read_down|read_gate)\.(\d+)\.weight$", rest)
                if bm and int(bm.group(2)) < spec.dspine2_hops:
                    req(meta, "BF16", (spec.dspine2_translator_rank, spec.hidden))
                    plans[name] = split32_axis(meta, "row", spec.dspine2_translator_rank)
                    continue
                bm = re.match(r"^read_up\.(\d+)\.weight$", rest)
                if bm and int(bm.group(1)) < spec.dspine2_hops:
                    req(meta, "BF16", (spec.hidden, spec.dspine2_translator_rank))
                    plans[name] = split32_axis(meta, "col", spec.dspine2_translator_rank)
                    continue
                bm = re.match(r"^write_projs\.(\d+)\.weight$", rest)
                if bm and int(bm.group(1)) < spec.dspine2_hops:
                    req(meta, "BF16", (spec.hidden, spec.dspine2_spine_dim))
                    plans[name] = split32_axis(meta, "col", spec.dspine2_spine_dim)
                    continue
                if rest in ("spine_pfx_q.weight", "spine_pfx_k.weight", "spine_pfx_v.weight"):
                    req(meta, "BF16", (spec.dspine2_spine_dim, spec.hidden))
                    plans[name] = split32_axis(meta, "col", spec.hidden)
                    continue
                if rest in ("tail_h_norm.weight", "tail_embed_norm.weight"):
                    req(meta, "BF16", (spec.hidden,))
                    plans[name] = replica(meta)
                    continue
                if rest in ("tail_gate_proj.weight", "tail_up_proj.weight"):
                    req(meta, "BF16", (spec.dspine2_tail_inter, 2 * spec.hidden))
                    plans[name] = split32_axis(meta, "row", spec.dspine2_tail_inter)
                    continue
                if rest == "tail_down_proj.weight":
                    req(meta, "BF16", (spec.hidden, spec.dspine2_tail_inter))
                    plans[name] = split32_axis(meta, "col", spec.dspine2_tail_inter)
                    continue
                raise ShardError(f"{name}: unclassified DSpine2 bridge tensor")

            m = mtp_re.match(name)
            if m:
                layer = int(m.group(1))
                rest = m.group(2)
                if layer >= spec.mtp_layers:
                    raise ShardError(f"{name}: DSpine2 stage index out of range")
                if rest.startswith("attn."):
                    arest = rest[len("attn."):]
                    if arest == "swa_in_norm.weight":
                        req(meta, "BF16", (spec.hidden,))
                        plans[name] = replica(meta)
                        continue
                    if arest in ("swa_kv_norm.weight", "swa_gate"):
                        req(meta, "BF16", (spec.wkv_dim,))
                        plans[name] = replica(meta)
                        continue
                    if arest == "swa_wkv.weight":
                        req(meta, "BF16", (spec.wkv_dim, spec.hidden))
                        plans[name] = split32_axis(meta, "col", spec.hidden)
                        continue
                    plans[name] = add_attention(
                        meta,
                        arest,
                        layer,
                        wo_a_fp8=True,
                        other_fp8=True,
                    )
                    continue
                if rest in ("attn_norm.weight", "ffn_norm.weight"):
                    req(meta, "BF16", (spec.hidden,))
                    plans[name] = replica(meta)
                    continue
                if rest == "norm.weight":
                    if layer != spec.mtp_layers - 1:
                        raise ShardError(f"{name}: norm belongs to final DSpine2 stage")
                    req(meta, "BF16", (spec.hidden,))
                    plans[name] = replica(meta)
                    continue
                if rest.startswith("mtp_fusion."):
                    if layer != 0:
                        raise ShardError(f"{name}: mtp_fusion belongs to mtp.0")
                    frest = rest[len("mtp_fusion."):]
                    if frest == "eh_proj.weight":
                        req(meta, "BF16", (spec.hidden, 2 * spec.hidden))
                        plans[name] = split32_axis(meta, "col", 2 * spec.hidden)
                        continue
                    if frest in ("enorm.weight", "hnorm.weight", "gate"):
                        req(meta, "BF16", (spec.hidden,))
                        plans[name] = replica(meta)
                        continue
                    raise ShardError(f"{name}: unclassified DSpine2 mtp_fusion tensor")
                if rest == "slot_conv.slot_embed":
                    if layer != 0:
                        raise ShardError(f"{name}: slot_conv belongs to mtp.0")
                    req(meta, "BF16", (spec.hidden, spec.dspine2_block_size - 1))
                    plans[name] = replica(meta)
                    continue
                if rest.startswith("ctx_slot_init."):
                    if layer != 0:
                        raise ShardError(f"{name}: ctx_slot_init belongs to mtp.0")
                    crest = rest[len("ctx_slot_init."):]
                    if crest in ("enorm.weight", "hnorm.weight"):
                        req(meta, "BF16", (spec.hidden,))
                        plans[name] = replica(meta)
                        continue
                    if crest == "down.weight":
                        req(meta, "BF16", ((spec.dspine2_block_size - 1) * spec.dspine2_ctx_rank, 2 * spec.hidden))
                        plans[name] = split32_axis(meta, "col", 2 * spec.hidden)
                        continue
                    um = re.match(r"^up\.(\d+)\.weight$", crest)
                    if um and int(um.group(1)) < spec.dspine2_block_size - 1:
                        req(meta, "BF16", (spec.hidden, spec.dspine2_ctx_rank))
                        plans[name] = split32_axis(meta, "col", spec.dspine2_ctx_rank)
                        continue
                    raise ShardError(f"{name}: unclassified DSpine2 ctx_slot_init tensor")
                ffn = add_ffn_common(meta, rest, layer, spec.mtp_experts, fp8_shared=True)
                if ffn is not None:
                    plans[name] = ffn
                    continue
                raise ShardError(f"{name}: unclassified DSpine2 stage tensor")
            raise ShardError(f"{name}: unclassified DSpine2 tensor")
        raise ShardError(f"internal: unknown mode {spec.mode}")

    # Validate required families are present.
    required: list[str] = []
    if spec.mode == "target":
        required += ["embed.weight", "head.weight", "norm.weight"]
        required += ["image_start", "image_end", "image_newline"]
        required += ["aligner.w1.weight", "aligner.w1.bias", "aligner.w2.weight", "aligner.w2.bias"]
        required += ["vision.norm.weight", "vision.patch_embed.proj.weight", "vision.patch_embed.proj.bias"]
        for b in range(spec.vision_blocks):
            required += [f"vision.blocks.{b}.attn.wqkv.weight", f"vision.blocks.{b}.mlp.w1.weight"]
        for l in range(spec.text_layers):
            required += [
                f"layers.{l}.attn.wq_b.weight",
                f"layers.{l}.attn.wq_a.weight",
                f"layers.{l}.attn.wkv.weight",
                f"layers.{l}.attn_norm.weight",
                f"layers.{l}.ffn_norm.weight",
                f"layers.{l}.ffn.gate.weight",
                f"layers.{l}.ffn.shared_experts.w1.weight",
                f"layers.{l}.hc_attn_base",
                f"layers.{l}.hc_ffn_base",
            ]
            for e in range(spec.text_experts):
                required.append(f"layers.{l}.ffn.experts.{e}.w1.weight")
        for l in range(spec.mtp_layers):
            required += [
                f"mtp.{l}.attn.wq_b.weight",
                f"mtp.{l}.attn_norm.weight",
                f"mtp.{l}.ffn_norm.weight",
                f"mtp.{l}.ffn.gate.weight",
                f"mtp.{l}.hc_attn_base",
                f"mtp.{l}.hc_ffn_base",
            ]
            for e in range(spec.mtp_experts):
                required.append(f"mtp.{l}.ffn.experts.{e}.w1.weight")
        required += [
            "mtp.0.main_proj.weight",
            "mtp.0.main_proj.scale",
            "mtp.0.main_norm.weight",
            f"mtp.{spec.mtp_layers - 1}.norm.weight",
            f"mtp.{spec.mtp_layers - 1}.markov_head.embed.weight",
            f"mtp.{spec.mtp_layers - 1}.markov_head.head.weight",
            f"mtp.{spec.mtp_layers - 1}.confidence_head.proj.weight",
        ]
        for l in spec.engram_layer_ids:
            required += [
                f"layers.{l}.engram.embed.weight",
                f"layers.{l}.engram.embed.scale",
                f"layers.{l}.engram.wkv.weight",
                f"layers.{l}.engram.wkv.scale",
                f"layers.{l}.engram.q_weight",
                f"layers.{l}.engram.k_weight",
            ]
    elif spec.mode == "dfly2":
        required += ["model.final_norm.weight", "model.mtp_fusion.eh_proj.weight"]
        required += [
            "model.hidden_correction.attention.wq_b.weight",
            "model.hidden_correction.attention.wo_a.weight",
            "model.hidden_correction.attention.wo_b.weight",
            "model.hidden_correction.attention.attn_sink",
            "model.hidden_correction.attention.block_gate.weight",
            "model.hidden_correction.attention.block_gate_bias",
            "model.hidden_correction.attention.block_rel_bias",
            "model.hidden_correction.attention.block_sink",
            "model.hidden_correction.attention.q_in.weight",
            "model.hidden_correction.attention.kv_in.weight",
            "model.hidden_correction.gate_proj.weight",
            "model.hidden_correction.up_proj.weight",
            "model.hidden_correction.down_proj.weight",
            "model.hidden_correction.embed_norm.weight",
            "model.hidden_correction.hidden_norm.weight",
        ]
        for l in range(spec.dfly_layers):
            required += [
                f"model.layers.{l}.attn.wq_b.weight",
                f"model.layers.{l}.attn.wo_a.weight",
                f"model.layers.{l}.attn.wo_b.weight",
                f"model.layers.{l}.attn.wq_a.weight",
                f"model.layers.{l}.attn.wkv.weight",
                f"model.layers.{l}.attn_norm.weight",
                f"model.layers.{l}.ffn_norm.weight",
                f"model.layers.{l}.ffn.gate.weight",
                f"model.layers.{l}.ffn.shared_experts.w1.weight",
                f"model.layers.{l}.hc_attn_base",
                f"model.layers.{l}.hc_ffn_base",
            ]
            for e in range(spec.dfly_experts):
                required.append(f"model.layers.{l}.ffn.experts.{e}.w1.weight")
    elif spec.mode == "dspine2":
        required += [
            "aux_hidden_fusion.l40_norm.weight",
            "aux_hidden_fusion.down.weight",
            "aux_hidden_fusion.gate.weight",
            "aux_hidden_fusion.gate.bias",
            "aux_hidden_fusion.up.weight",
            "mtp.0.mtp_fusion.eh_proj.weight",
            "mtp.0.mtp_fusion.enorm.weight",
            "mtp.0.mtp_fusion.hnorm.weight",
            "mtp.0.mtp_fusion.gate",
            "mtp.0.slot_conv.slot_embed",
            "mtp.0.ctx_slot_init.enorm.weight",
            "mtp.0.ctx_slot_init.hnorm.weight",
            "mtp.0.ctx_slot_init.down.weight",
            f"mtp.{spec.mtp_layers - 1}.norm.weight",
            "selected_prefix_bridge.core_ids",
            "selected_prefix_bridge.fp32_controls.raw_inv_temp",
            "selected_prefix_bridge.fp32_controls.read_res_scales",
            "selected_prefix_bridge.fp32_controls.write_scales",
            "selected_prefix_bridge.fp32_controls.tail_scales",
            "selected_prefix_bridge.fp32_controls.rec_gate_biases",
            "selected_prefix_bridge.spine_pfx_q.weight",
            "selected_prefix_bridge.spine_pfx_k.weight",
            "selected_prefix_bridge.spine_pfx_v.weight",
            "selected_prefix_bridge.tail_h_norm.weight",
            "selected_prefix_bridge.tail_embed_norm.weight",
            "selected_prefix_bridge.tail_gate_proj.weight",
            "selected_prefix_bridge.tail_up_proj.weight",
            "selected_prefix_bridge.tail_down_proj.weight",
        ]
        for i in range(spec.dspine2_aux_layers):
            required.append(f"aux_hidden_fusion.aux_norms.{i}.weight")
        for j in range(spec.dspine2_block_size - 1):
            required.append(f"mtp.0.ctx_slot_init.up.{j}.weight")
        for h in range(spec.dspine2_hops):
            required += [
                f"selected_prefix_bridge.emb_norms.{h}.weight",
                f"selected_prefix_bridge.read_norms.{h}.weight",
                f"selected_prefix_bridge.state_norms.{h}.weight",
                f"selected_prefix_bridge.read_down.{h}.weight",
                f"selected_prefix_bridge.read_gate.{h}.weight",
                f"selected_prefix_bridge.read_up.{h}.weight",
                f"selected_prefix_bridge.write_projs.{h}.weight",
            ]
        for l in range(spec.mtp_layers):
            required += [
                f"mtp.{l}.attn.wq_a.weight",
                f"mtp.{l}.attn.wq_a.scale",
                f"mtp.{l}.attn.q_norm.weight",
                f"mtp.{l}.attn.wq_b.weight",
                f"mtp.{l}.attn.wq_b.scale",
                f"mtp.{l}.attn.wkv.weight",
                f"mtp.{l}.attn.wkv.scale",
                f"mtp.{l}.attn.kv_norm.weight",
                f"mtp.{l}.attn.wo_a.weight",
                f"mtp.{l}.attn.wo_a.scale",
                f"mtp.{l}.attn.wo_b.weight",
                f"mtp.{l}.attn.wo_b.scale",
                f"mtp.{l}.attn.attn_sink",
                f"mtp.{l}.attn.swa_in_norm.weight",
                f"mtp.{l}.attn.swa_wkv.weight",
                f"mtp.{l}.attn.swa_kv_norm.weight",
                f"mtp.{l}.attn.swa_gate",
                f"mtp.{l}.attn_norm.weight",
                f"mtp.{l}.ffn_norm.weight",
                f"mtp.{l}.ffn.gate.weight",
                f"mtp.{l}.ffn.gate.bias",
                f"mtp.{l}.ffn.shared_experts.w1.weight",
                f"mtp.{l}.ffn.shared_experts.w1.scale",
                f"mtp.{l}.ffn.shared_experts.w2.weight",
                f"mtp.{l}.ffn.shared_experts.w2.scale",
                f"mtp.{l}.ffn.shared_experts.w3.weight",
                f"mtp.{l}.ffn.shared_experts.w3.scale",
                f"mtp.{l}.hc_attn_base",
                f"mtp.{l}.hc_attn_fn",
                f"mtp.{l}.hc_attn_scale",
                f"mtp.{l}.hc_ffn_base",
                f"mtp.{l}.hc_ffn_fn",
                f"mtp.{l}.hc_ffn_scale",
            ]
            for e in range(spec.mtp_experts):
                required += [
                    f"mtp.{l}.ffn.experts.{e}.w1.weight",
                    f"mtp.{l}.ffn.experts.{e}.w1.scale",
                    f"mtp.{l}.ffn.experts.{e}.w2.weight",
                    f"mtp.{l}.ffn.experts.{e}.w2.scale",
                    f"mtp.{l}.ffn.experts.{e}.w3.weight",
                    f"mtp.{l}.ffn.experts.{e}.w3.scale",
                ]
    missing_required = [n for n in required if n not in headers]
    if missing_required:
        raise ShardError(
            f"checkpoint is missing {len(missing_required)} required tensors: "
            f"{sorted(missing_required)[:5]}"
        )

    # Build Engram table plans.
    if spec.engram_layer_ids:
        expected_engram_names = set()
        for layer_id in spec.engram_layer_ids:
            expected_engram_names.add(f"layers.{layer_id}.engram.embed.weight")
            expected_engram_names.add(f"layers.{layer_id}.engram.embed.scale")
        if engram_table_names != expected_engram_names:
            raise ShardError("Engram table tensor set is incomplete")
        for layer_id in spec.engram_layer_ids:
            if layer_id not in engram_weight_meta or layer_id not in engram_scale_meta:
                raise ShardError(f"Engram layer {layer_id} is missing embed weight/scale")
            idx = spec.engram_layer_ids.index(layer_id)
            primes = tuple(spec.engram_primes[idx])
            if len(primes) != spec.engram_n_cols:
                raise ShardError(f"Engram layer {layer_id} prime count mismatch")
            if sum(primes) != spec.engram_num_embeddings[idx]:
                raise ShardError(f"Engram layer {layer_id} prime sum mismatch")
            offsets_list = []
            cursor = 0
            for p in primes:
                offsets_list.append(cursor)
                cursor += p
            offsets = tuple(offsets_list)
            columns = [
                EngramColumnPlan(
                    col=c,
                    ngram_idx=c // spec.engram_n_heads,
                    head=c % spec.engram_n_heads,
                    owner=engram_column_owner(c, spec.engram_n_heads),
                    prime=primes[c],
                    offset=offsets[c],
                )
                for c in range(spec.engram_n_cols)
            ]
            rank_plans: list[EngramRankPlan] = []
            for rank in range(WORLD_SIZE):
                owned = [col for col in columns if col.owner == rank]
                if len(owned) != spec.engram_n_cols // WORLD_SIZE:
                    raise ShardError(
                        f"Engram layer {layer_id} rank {rank} owns {len(owned)} columns"
                    )
                local_cursor = 0
                rank_cols: list[EngramColumnPlan] = []
                for col in owned:
                    cp = EngramColumnPlan(
                        col=col.col,
                        ngram_idx=col.ngram_idx,
                        head=col.head,
                        owner=col.owner,
                        prime=col.prime,
                        offset=col.offset,
                        local_row_start=local_cursor,
                    )
                    local_cursor += col.prime
                    rank_cols.append(cp)
                blocks = (local_cursor + ENGRAM_ROWS_PER_BLOCK - 1) // ENGRAM_ROWS_PER_BLOCK
                rank_plans.append(
                    EngramRankPlan(
                        rank=rank,
                        columns=rank_cols,
                        local_rows=local_cursor,
                        blocks=blocks,
                        file_size=blocks * ENGRAM_BLOCK_BYTES,
                    )
                )
            engram_layers.append(
                EngramLayerPlan(
                    layer_index=idx,
                    layer_id=layer_id,
                    columns=columns,
                    primes=primes,
                    offsets=offsets,
                    multipliers=tuple(spec.engram_multipliers[idx]),
                    num_rows=spec.engram_num_embeddings[idx],
                    weight_meta=engram_weight_meta[layer_id],
                    scale_meta=engram_scale_meta[layer_id],
                    rank_plans=rank_plans,
                )
            )

    expected = set(plans) | engram_table_names
    if expected != set(headers):
        missing = sorted(set(headers) - expected)
        extra = sorted(expected - set(headers))
        raise ShardError(f"plan coverage error: missing={missing[:3]} extra={extra[:3]}")
    return ShardPlan(
        spec=spec,
        tensors=plans,
        engram_layers=engram_layers,
        engram_table_names=engram_table_names,
    )


def engram_layout_json(spec: ModelSpec) -> dict:
    layers = []
    for idx, layer_id in enumerate(spec.engram_layer_ids):
        primes = list(spec.engram_primes[idx])
        offsets = []
        cursor = 0
        for p in primes:
            offsets.append(cursor)
            cursor += p
        columns = []
        for c in range(spec.engram_n_cols):
            ngram_idx, head = divmod(c, spec.engram_n_heads)
            columns.append(
                {
                    "col": c,
                    "ngram_idx": ngram_idx,
                    "head": head,
                    "owner": engram_column_owner(c, spec.engram_n_heads),
                    "prime": str(primes[c]),
                    "offset": str(offsets[c]),
                }
            )
        layers.append(
            {
                "layer": layer_id,
                "layer_index": idx,
                "num_embeddings": str(spec.engram_num_embeddings[idx]),
                "max_ngram_size": spec.engram_max_ngram,
                "n_heads": spec.engram_n_heads,
                "head_dim": spec.engram_head_dim,
                "compressed_vocab_size": spec.engram_compressed_vocab,
                "raw_vocab_size": spec.engram_raw_vocab,
                "pad_token_id": spec.engram_pad_token_id,
                "multipliers": [str(m) for m in spec.engram_multipliers[idx]],
                "primes": [str(p) for p in primes],
                "offsets": [str(o) for o in offsets],
                "columns": columns,
            }
        )
    return {
        "sharding_rule": "owner = (head + ngram_idx + 2) % 3",
        "block_bytes": ENGRAM_BLOCK_BYTES,
        "row_slot_bytes": ENGRAM_ROW_SLOT_BYTES,
        "rows_per_block": ENGRAM_ROWS_PER_BLOCK,
        "weight_bytes": ENGRAM_WEIGHT_BYTES,
        "scale_bytes": ENGRAM_SCALE_BYTES,
        "slot_pad_bytes": ENGRAM_SLOT_PAD_BYTES,
        "layers": layers,
    }


def summarize_plan(plan: ShardPlan) -> dict:
    rank_payload = [0, 0, 0]
    section_payload = [dict() for _ in range(WORLD_SIZE)]
    for tp in plan.tensors.values():
        for r in range(WORLD_SIZE):
            rank_payload[r] += tp.local_lengths[r]
            section_payload[r][tp.section] = (
                section_payload[r].get(tp.section, 0) + tp.local_lengths[r]
            )
    engram_rows = [[0] * WORLD_SIZE for _ in plan.engram_layers]
    engram_files = [[0] * WORLD_SIZE for _ in plan.engram_layers]
    for li, layer in enumerate(plan.engram_layers):
        for r in range(WORLD_SIZE):
            engram_rows[li][r] = layer.rank_plans[r].local_rows
            engram_files[li][r] = layer.rank_plans[r].file_size
    return {
        "manifest_version": MANIFEST_VERSION,
        "layout": LAYOUT_ID,
        "model": plan.spec.model_id,
        "mode": plan.spec.mode,
        "world_size": WORLD_SIZE,
        "tensor_count": len(plan.tensors) + len(plan.engram_table_names),
        "resident_tensor_count": len(plan.tensors),
        "engram_table_tensor_count": len(plan.engram_table_names),
        "unique_payload_bytes": str(
            sum(tp.source_length for tp in plan.tensors.values())
            + sum(
                layer.weight_meta.length + layer.scale_meta.length
                for layer in plan.engram_layers
            )
        ),
        "ranks": [
            {
                "rank": r,
                "resident_payload_bytes": str(rank_payload[r]),
                "section_payload_bytes": {
                    k: str(v) for k, v in sorted(section_payload[r].items())
                },
                "engram_rows": [
                    str(engram_rows[li][r]) for li in range(len(plan.engram_layers))
                ],
                "engram_file_bytes": [
                    str(engram_files[li][r]) for li in range(len(plan.engram_layers))
                ],
            }
            for r in range(WORLD_SIZE)
        ],
        "engram_layout": engram_layout_json(plan.spec),
    }


def sha256_file(path: Path, chunk: int = READ_CHUNK_BYTES) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        while True:
            block = fh.read(chunk)
            if not block:
                break
            h.update(block)
    return h.hexdigest()


class FileReader:
    def __init__(self, model_dir: Path):
        self.model_dir = model_dir
        self._fds: dict[str, int] = {}

    def pread(self, filename: str, length: int, offset: int) -> bytes:
        fd = self._fds.get(filename)
        if fd is None:
            fd = os.open(self.model_dir / filename, os.O_RDONLY)
            self._fds[filename] = fd
        chunks = []
        remaining = length
        pos = offset
        while remaining > 0:
            try:
                part = os.pread(fd, min(remaining, 64 * 1024 * 1024), pos)
            except OSError as exc:
                raise ShardError(f"read failed on {filename} at {pos}: {exc}") from exc
            if not part:
                raise ShardError(f"unexpected EOF on {filename} at {pos}")
            chunks.append(part)
            remaining -= len(part)
            pos += len(part)
        return b"".join(chunks) if len(chunks) != 1 else chunks[0]

    def close(self) -> None:
        for fd in self._fds.values():
            os.close(fd)
        self._fds.clear()

    def __enter__(self) -> "FileReader":
        return self

    def __exit__(self, *exc) -> None:
        self.close()


class HashWriter:
    """Writes one data file while hashing every byte, including alignment pads."""

    def __init__(self, path: Path, temp_path: Path):
        self.path = path
        self.temp_path = temp_path
        self._fh = temp_path.open("wb")
        self._hash = hashlib.sha256()
        self.size = 0

    def write(self, data: bytes | memoryview | bytearray) -> None:
        view = memoryview(data)
        if view.nbytes == 0:
            return
        self._fh.write(view)
        self._hash.update(view)
        self.size += view.nbytes

    def pad_to_alignment(self, alignment: int = ALIGNMENT_BYTES) -> None:
        pad = (-self.size) % alignment
        if pad:
            self.write(b"\x00" * pad)

    def finish(self) -> str:
        self._fh.flush()
        os.fsync(self._fh.fileno())
        self._fh.close()
        os.replace(self.temp_path, self.path)
        return self._hash.hexdigest()

    def abort(self) -> None:
        try:
            self._fh.close()
        except Exception:
            pass
        try:
            self.temp_path.unlink()
        except FileNotFoundError:
            pass


@dataclass
class TensorWriteResult:
    source_sha256: str
    local_sha256: list[str]
    slice_sha256: list[list[str]]
    destination_offset: list[int]


def _stream_contiguous(
    reader: FileReader,
    meta: TensorMeta,
    src_offset: int,
    length: int,
    write_rank: Callable[[int, memoryview], None],
    src_hash: hashlib._Hash,
    local_hash: hashlib._Hash | None,
    slice_hash: hashlib._Hash | None,
    rank: int | None,
) -> None:
    pos = 0
    while pos < length:
        n = min(READ_CHUNK_BYTES, length - pos)
        chunk = reader.pread(meta.source_file, n, src_offset + pos)
        view = memoryview(chunk)
        if src_hash is not None:
            src_hash.update(view)
        if slice_hash is not None:
            slice_hash.update(view)
        if rank is not None:
            if local_hash is not None:
                local_hash.update(view)
            write_rank(rank, view)
        pos += n


def _transfer_tensor(
    meta: TensorMeta,
    plan: TensorPlan,
    reader: FileReader,
    write_rank: Callable[[int, memoryview], None],
) -> tuple[str, list[str], list[list[str]]]:
    itemsize = DTYPE_BYTES[meta.dtype]
    src_hash = hashlib.sha256()
    local_hashes = [hashlib.sha256() for _ in range(WORLD_SIZE)]
    slice_hashes = [
        [hashlib.sha256() for _ in tp_slices] for tp_slices in plan.per_rank_slices
    ]
    src_offset = meta.abs_offset

    if plan.axis == "full":
        # Replicated: stream once to all three rank files.
        pos = 0
        while pos < meta.length:
            n = min(READ_CHUNK_BYTES, meta.length - pos)
            chunk = reader.pread(meta.source_file, n, src_offset + pos)
            view = memoryview(chunk)
            src_hash.update(view)
            for r in range(WORLD_SIZE):
                local_hashes[r].update(view)
                write_rank(r, view)
            pos += n
        for r in range(WORLD_SIZE):
            slice_hashes[r][0] = local_hashes[r]
        return src_hash.hexdigest(), [h.hexdigest() for h in local_hashes], [
            [h.hexdigest() for h in hs] for hs in slice_hashes
        ]

    if plan.axis == "flat":
        global_slices = []
        for r in range(WORLD_SIZE):
            for idx, sl in enumerate(plan.per_rank_slices[r]):
                global_slices.append((sl.origin, r, idx, sl))
        global_slices.sort(key=lambda item: item[0])
        cursor_bytes = 0
        for origin, rank, idx, sl in global_slices:
            byte_origin = origin * itemsize
            byte_len = sl.extent * itemsize
            if byte_origin != cursor_bytes:
                raise ShardError(f"{meta.name}: flat source coverage error")
            _stream_contiguous(
                reader,
                meta,
                src_offset + byte_origin,
                byte_len,
                write_rank,
                src_hash,
                local_hashes[rank],
                slice_hashes[rank][idx],
                rank,
            )
            cursor_bytes += byte_len
        if cursor_bytes != meta.length:
            raise ShardError(f"{meta.name}: flat length mismatch")
        return src_hash.hexdigest(), [h.hexdigest() for h in local_hashes], [
            [h.hexdigest() for h in hs] for hs in slice_hashes
        ]

    if plan.axis == "row" and len(meta.stored_shape) == 1:
        global_slices = []
        for r in range(WORLD_SIZE):
            for idx, sl in enumerate(plan.per_rank_slices[r]):
                global_slices.append((sl.origin, r, idx, sl))
        global_slices.sort(key=lambda item: item[0])
        cursor_bytes = 0
        for origin, rank, idx, sl in global_slices:
            byte_origin = origin * itemsize
            byte_len = sl.extent * itemsize
            if byte_origin != cursor_bytes:
                raise ShardError(f"{meta.name}: 1D row source coverage error")
            _stream_contiguous(
                reader,
                meta,
                src_offset + byte_origin,
                byte_len,
                write_rank,
                src_hash,
                local_hashes[rank],
                slice_hashes[rank][idx],
                rank,
            )
            cursor_bytes += byte_len
        if cursor_bytes != meta.length:
            raise ShardError(f"{meta.name}: 1D row length mismatch")
        return src_hash.hexdigest(), [h.hexdigest() for h in local_hashes], [
            [h.hexdigest() for h in hs] for hs in slice_hashes
        ]

    rows, cols = meta.stored_shape
    row_bytes = cols * itemsize

    if plan.axis == "row":
        global_slices = []
        for r in range(WORLD_SIZE):
            for idx, sl in enumerate(plan.per_rank_slices[r]):
                global_slices.append((sl.origin, r, idx, sl))
        global_slices.sort(key=lambda item: item[0])
        cursor_rows = 0
        for origin, rank, idx, sl in global_slices:
            if origin != cursor_rows:
                raise ShardError(f"{meta.name}: row source coverage error")
            _stream_contiguous(
                reader,
                meta,
                src_offset + origin * row_bytes,
                sl.extent * row_bytes,
                write_rank,
                src_hash,
                local_hashes[rank],
                slice_hashes[rank][idx],
                rank,
            )
            cursor_rows += sl.extent
        if cursor_rows != rows:
            raise ShardError(f"{meta.name}: row length mismatch")
        return src_hash.hexdigest(), [h.hexdigest() for h in local_hashes], [
            [h.hexdigest() for h in hs] for hs in slice_hashes
        ]

    if plan.axis == "col":
        # Stream source row blocks once; assemble each rank's local row-major tensor.
        local_row_bytes = [
            _prod(plan.local_shapes[r][1:]) * itemsize for r in range(WORLD_SIZE)
        ]
        slice_layout = []
        for r in range(WORLD_SIZE):
            layout = []
            for idx, sl in enumerate(plan.per_rank_slices[r]):
                layout.append(
                    (
                        idx,
                        sl.origin * itemsize,
                        sl.extent * itemsize,
                        sl.local_origin * itemsize,
                    )
                )
            slice_layout.append(layout)
        row_size_bound = max(row_bytes, max(local_row_bytes))
        block_rows = max(1, min(rows, max(1, (4 * 1024 * 1024) // row_size_bound)))
        for row_start in range(0, rows, block_rows):
            n_rows = min(block_rows, rows - row_start)
            raw = reader.pread(meta.source_file, n_rows * row_bytes, src_offset + row_start * row_bytes)
            raw_view = memoryview(raw)
            src_hash.update(raw_view)
            for r in range(WORLD_SIZE):
                local_block = bytearray(n_rows * local_row_bytes[r])
                for j in range(n_rows):
                    src_base = j * row_bytes
                    dst_base = j * local_row_bytes[r]
                    for idx, src_col_byte, nbytes, dst_col_byte in slice_layout[r]:
                        seg = raw_view[src_base + src_col_byte : src_base + src_col_byte + nbytes]
                        slice_hashes[r][idx].update(seg)
                        local_block[dst_base + dst_col_byte : dst_base + dst_col_byte + nbytes] = seg
                block_view = memoryview(local_block)
                local_hashes[r].update(block_view)
                write_rank(r, block_view)
        return src_hash.hexdigest(), [h.hexdigest() for h in local_hashes], [
            [h.hexdigest() for h in hs] for hs in slice_hashes
        ]

    raise ShardError(f"{meta.name}: unknown plan axis {plan.axis}")


@dataclass
class WrittenTensor:
    plan: TensorPlan
    source_sha256: str
    local_sha256: list[str]
    slice_sha256: list[list[str]]
    destination_offset: list[int]
    destination_length: list[int]
    stored_lengths: list[int]
    storage_modes: list[str]
    stored_sha256: list[str]


@dataclass
class EngramRankWritten:
    file_sha256: str
    packed_weight_sha256: str
    packed_scale_sha256: str
    column_weight_sha256: dict[int, str]
    column_scale_sha256: dict[int, str]


def _write_engram_layer(
    layer: EngramLayerPlan,
    reader: FileReader,
    output_dir: Path,
) -> list[EngramRankWritten]:
    """Pack each rank's local Engram rows into 4 KiB blocks, reading source once."""
    weight_meta = layer.weight_meta
    scale_meta = layer.scale_meta
    writers: list[HashWriter] = []
    block_bufs: list[bytearray] = []
    slot_indices = [0] * WORLD_SIZE
    blocks_written = [0] * WORLD_SIZE
    packed_weight_hashes = [hashlib.sha256() for _ in range(WORLD_SIZE)]
    packed_scale_hashes = [hashlib.sha256() for _ in range(WORLD_SIZE)]
    column_weight_hashes: list[dict[int, str]] = [{} for _ in range(WORLD_SIZE)]
    column_scale_hashes: list[dict[int, str]] = [{} for _ in range(WORLD_SIZE)]
    try:
        for rank in range(WORLD_SIZE):
            filename = f"rank{rank}.engram.layer{layer.layer_id}.bin"
            writers.append(HashWriter(output_dir / filename, output_dir / f".{filename}.tmp"))
            block_bufs.append(bytearray(ENGRAM_BLOCK_BYTES))
        chunk_rows = 4096
        for cp in layer.columns:
            owner = cp.owner
            writer = writers[owner]
            block_buf = block_bufs[owner]
            weight_offset = weight_meta.abs_offset + cp.offset * ENGRAM_WEIGHT_BYTES
            scale_offset = scale_meta.abs_offset + cp.offset * ENGRAM_SCALE_BYTES
            col_weight_hash = hashlib.sha256()
            col_scale_hash = hashlib.sha256()
            rows_left = cp.prime
            src_row = 0
            while rows_left > 0:
                n_rows = min(chunk_rows, rows_left)
                w_chunk = reader.pread(
                    weight_meta.source_file,
                    n_rows * ENGRAM_WEIGHT_BYTES,
                    weight_offset + src_row * ENGRAM_WEIGHT_BYTES,
                )
                s_chunk = reader.pread(
                    scale_meta.source_file,
                    n_rows * ENGRAM_SCALE_BYTES,
                    scale_offset + src_row * ENGRAM_SCALE_BYTES,
                )
                col_weight_hash.update(w_chunk)
                col_scale_hash.update(s_chunk)
                packed_weight_hashes[owner].update(w_chunk)
                packed_scale_hashes[owner].update(s_chunk)
                w_view = memoryview(w_chunk)
                s_view = memoryview(s_chunk)
                slot_idx = slot_indices[owner]
                for j in range(n_rows):
                    slot_base = slot_idx * ENGRAM_ROW_SLOT_BYTES
                    block_buf[slot_base : slot_base + ENGRAM_WEIGHT_BYTES] = w_view[
                        j * ENGRAM_WEIGHT_BYTES : (j + 1) * ENGRAM_WEIGHT_BYTES
                    ]
                    block_buf[
                        slot_base + ENGRAM_WEIGHT_BYTES :
                        slot_base + ENGRAM_WEIGHT_BYTES + ENGRAM_SCALE_BYTES
                    ] = s_view[
                        j * ENGRAM_SCALE_BYTES : (j + 1) * ENGRAM_SCALE_BYTES
                    ]
                    slot_idx += 1
                    if slot_idx == ENGRAM_ROWS_PER_BLOCK:
                        writer.write(block_buf)
                        blocks_written[owner] += 1
                        block_buf = bytearray(ENGRAM_BLOCK_BYTES)
                        block_bufs[owner] = block_buf
                        slot_idx = 0
                slot_indices[owner] = slot_idx
                rows_left -= n_rows
                src_row += n_rows
            column_weight_hashes[owner][cp.col] = col_weight_hash.hexdigest()
            column_scale_hashes[owner][cp.col] = col_scale_hash.hexdigest()
        results: list[EngramRankWritten] = []
        for rank in range(WORLD_SIZE):
            rank_plan = layer.rank_plans[rank]
            if slot_indices[rank]:
                writers[rank].write(block_bufs[rank])
                blocks_written[rank] += 1
            if (
                blocks_written[rank] != rank_plan.blocks
                or writers[rank].size != rank_plan.file_size
            ):
                raise ShardError(
                    f"Engram layer {layer.layer_id} rank {rank} block count mismatch"
                )
            results.append(
                EngramRankWritten(
                    file_sha256=writers[rank].finish(),
                    packed_weight_sha256=packed_weight_hashes[rank].hexdigest(),
                    packed_scale_sha256=packed_scale_hashes[rank].hexdigest(),
                    column_weight_sha256=column_weight_hashes[rank],
                    column_scale_sha256=column_scale_hashes[rank],
                )
            )
        writers = []
        return results
    except Exception:
        for writer in writers:
            writer.abort()
        raise


# ---------------------------------------------------------------------------
# Optional bit-exact lossless packing formats (--pack-bitexact)
# ---------------------------------------------------------------------------

UE8M0_PACK_MAGIC = b"HMU2"
UE8M0_PACK_VERSION = 1
ZIPSERV_MAGIC = b"HMZ3"
ZIPSERV_VERSION = 2
MODE_A_MAGIC = b"MDA2"
MODE_A_VERSION = 2
MODE_A_RANK = 32

# hm_hmidx.h binary index constants (little-endian, packed structs).
HMIDX_MAGIC = b"HMID"
HMIDX_VERSION = 1
HMIDX_ENGINE_ABI_VERSION = 2
HMIDX_DIGEST_SHA256 = 1
HMIDX_HEADER_STRUCT = struct.Struct("<4s7I4Q32s32s")
HMIDX_SECTION_STRUCT = struct.Struct("<4I Q 32s Q")
HMIDX_TENSOR_STRUCT = struct.Struct("<5Q12I32s32s")
HMIDX_FLAG_REPLICATED = 0x1
HMIDX_FLAG_SCALE = 0x2
HMIDX_DTYPE_CODES = {
    "BF16": 0, "F16": 1, "F32": 2, "F64": 3, "I8": 4, "F8_E4M3": 5, "F8_E8M0": 6, "I64": 7
}
HMIDX_AXIS_CODES = {"full": 0, "row": 1, "col": 2, "flat": 3}
HMIDX_SECTION_CODES = {"text": 0, "mtp": 1, "vision": 2, "dfly": 3, "dspine2": 4}
HMIDX_STORAGE_CODES = {
    "raw": 0, "ue8m0_2bit": 1, "zipserv3b_bf16": 2, "mode_a_attn": 3
}


def _np():
    try:
        import numpy as np
    except ImportError as exc:
        raise ShardError("--pack-bitexact Mode A requires numpy") from exc
    return np


UE8M0_HEADER_STRUCT = struct.Struct("<4sIQII4Q")


def _build_patch_tables(
    indices: Sequence[int], values: Sequence[int], total: int, value_bytes: int
) -> tuple[bytes, bytes, bytes, int, int, int]:
    """Build GPU hm_scales2/hm_mode_a pages, hm_exceptions and values arrays.

    Pages index 32 exception entries per 1024-value page; empty pages share the
    zero entry at exceptions[0]. Each entry's base is the exclusive prefix
    popcount of exceptions before that 32-value block. Values include a
    trailing sentinel so the GPU patch() helper never reads out of bounds.
    """
    idx_list = [int(i) for i in indices]
    val_list = [int(v) for v in values]
    if len(idx_list) != len(val_list):
        raise ShardError("patch index/value length mismatch")
    if any(idx_list[i] >= idx_list[i + 1] for i in range(len(idx_list) - 1)):
        raise ShardError("patch indices must be strictly ascending")
    block_info: dict[int, list[int]] = {}
    for pos, idx in enumerate(idx_list):
        if idx < 0 or idx >= total:
            raise ShardError("patch index out of range")
        block = idx // 32
        bit = 1 << (idx % 32)
        if block in block_info:
            block_info[block][0] |= bit
        else:
            block_info[block] = [bit, pos]
    if not block_info:
        # No exceptions: omit pages/index/values so consumers can set the
        # GPU directory pointer to null and skip patch() entirely.
        return b"", b"", b"", 0, 0, 0
    blocks_count = (total + 31) // 32
    zero_span = min(32, blocks_count)
    pages_count = (total + 1023) // 1024
    pages = [0] * pages_count
    # The GPU indexes exceptions[pages[p] + block_in_page]; empty pages use
    # pages[p] == 0, selecting this shared zero page of actual block span.
    exceptions: list[tuple[int, int]] = [(0, 0)] * zero_span
    for block in sorted(block_info):
        page = block // 32
        if pages[page] == 0:
            pages[page] = len(exceptions)
            span = min(32, blocks_count - page * 32)
            for bi in range(span):
                current = page * 32 + bi
                if current in block_info:
                    exceptions.append(
                        (block_info[current][0], block_info[current][1])
                    )
                else:
                    exceptions.append((0, bisect_left(idx_list, current * 32)))
    if value_bytes == 1:
        values_bytes = bytes(val_list) + b"\x00"
    elif value_bytes == 2:
        values_bytes = b"".join(struct.pack("<H", v & 0xFFFF) for v in val_list) + (
            b"\x00\x00"
        )
    else:
        raise ShardError("unsupported patch value width")
    pages_bytes = struct.pack(f"<{pages_count}I", *pages) if pages_count else b""
    exc_bytes = b"".join(struct.pack("<II", m, b) for m, b in exceptions)
    return (
        pages_bytes,
        exc_bytes,
        values_bytes,
        pages_count,
        len(exceptions),
        len(values_bytes) // value_bytes,
    )


def pack_ue8m0_2bit(data: bytes) -> bytes:
    """Pack UE8M0 scales into the GPU hm_scales2-compatible layout."""
    n = len(data)
    if n > 0xFFFFFFFF:
        raise ShardError("UE8M0 tensor too large for 2-bit packer")
    try:
        np = _np()
    except ShardError:
        np = None
    words = (n + 15) // 16
    code_bytes = bytearray(words * 4)
    idx_list: list[int]
    val_list: list[int]
    if np is not None and n > 4096:
        arr = np.frombuffer(data, dtype=np.uint8)
        counts = np.bincount(arr, minlength=256)
        lut = np.lexsort((np.arange(256), -counts))[:4].astype(np.uint8)
        code_table = np.zeros(256, dtype=np.uint8)
        in_lut = np.zeros(256, dtype=bool)
        for i, val in enumerate(lut.tolist()):
            code_table[val] = i
            in_lut[val] = True
        codes = code_table[arr].copy()
        escape_mask = ~in_lut[arr]
        codes[escape_mask] = 0
        pad = words * 16 - n
        if pad:
            codes = np.concatenate([codes, np.zeros(pad, dtype=np.uint8)])
        c4 = codes.reshape(-1, 4).astype(np.uint16)
        packed_codes = (
            c4[:, 0] | (c4[:, 1] << 2) | (c4[:, 2] << 4) | (c4[:, 3] << 6)
        ).astype(np.uint8)
        code_bytes[:] = packed_codes.tobytes()
        idx_arr = np.flatnonzero(escape_mask)
        idx_list = idx_arr.tolist()
        val_list = arr[idx_arr].tolist()
        lut_bytes = bytes(lut.tolist())
    else:
        counts = [0] * 256
        for b in data:
            counts[b] += 1
        lut = sorted(range(256), key=lambda v: (-counts[v], v))[:4]
        code_map = {v: i for i, v in enumerate(lut)}
        codes = bytearray((n + 3) // 4)
        idx_list = []
        val_list = []
        for i, b in enumerate(data):
            if b in code_map:
                c = code_map[b]
            else:
                c = 0
                idx_list.append(i)
                val_list.append(b)
            codes[i // 4] |= c << (2 * (i % 4))
        code_bytes[: len(codes)] = codes
        lut_bytes = bytes(lut)
    lut_u32 = struct.unpack("<I", lut_bytes)[0]
    pages_b, exc_b, vals_b, pages_count, exc_count, vals_count = (
        _build_patch_tables(idx_list, val_list, n, 1)
    )
    out = bytearray(
        UE8M0_HEADER_STRUCT.pack(
            UE8M0_PACK_MAGIC,
            UE8M0_PACK_VERSION,
            n,
            lut_u32,
            0,
            words,
            pages_count,
            exc_count,
            vals_count,
        )
    )
    out += code_bytes
    out += pages_b
    out += exc_b
    out += vals_b
    return bytes(out)


def unpack_ue8m0_2bit(packed: bytes) -> bytes:
    if (
        len(packed) < UE8M0_HEADER_STRUCT.size
        or packed[:4] != UE8M0_PACK_MAGIC
    ):
        raise ShardError("invalid UE8M0 packed header")
    (
        magic,
        version,
        n,
        lut_u32,
        reserved,
        codes_words,
        pages_count,
        exc_count,
        vals_count,
    ) = UE8M0_HEADER_STRUCT.unpack_from(packed, 0)
    expected_pages = (n + 1023) // 1024
    no_patches = pages_count == 0 and exc_count == 0 and vals_count == 0
    has_patches = (
        pages_count == expected_pages and exc_count > 0 and vals_count > 0
    )
    if (
        magic != UE8M0_PACK_MAGIC
        or version != UE8M0_PACK_VERSION
        or reserved != 0
        or n > 0xFFFFFFFF
        or codes_words != (n + 15) // 16
        or not (no_patches or has_patches)
    ):
        raise ShardError("invalid UE8M0 packed header fields")
    pos = UE8M0_HEADER_STRUCT.size
    code_len = codes_words * 4
    pages_len = pages_count * 4
    exc_len = exc_count * 8
    vals_len = vals_count
    if pos + code_len + pages_len + exc_len + vals_len != len(packed):
        raise ShardError("bad UE8M0 packed total length")
    codes_raw = packed[pos : pos + code_len]
    pos += code_len
    pages_raw = packed[pos : pos + pages_len]
    pos += pages_len
    exc_raw = packed[pos : pos + exc_len]
    pos += exc_len
    vals = packed[pos : pos + vals_len]
    pages = (
        struct.unpack(f"<{pages_count}I", pages_raw) if pages_count else ()
    )
    exceptions = [
        struct.unpack_from("<II", exc_raw, i * 8) for i in range(exc_count)
    ]
    blocks_n = (n + 31) // 32
    zero_span = min(32, blocks_n)
    if has_patches:
        if exc_count < zero_span or any(
            exceptions[i] != (0, 0) for i in range(zero_span)
        ):
            raise ShardError("UE8M0 zero exception page missing")
        for page_idx, page_base in enumerate(pages):
            span = min(32, blocks_n - page_idx * 32)
            if page_base != 0 and (
                page_base < zero_span or page_base + span > exc_count
            ):
                raise ShardError("UE8M0 page directory out of range")
    lut_bytes = struct.pack("<I", lut_u32)
    try:
        np = _np()
    except ShardError:
        np = None
    if np is not None and n > 4096:
        words_arr = np.frombuffer(codes_raw, dtype="<u4")
        codes = np.empty((codes_words, 16), dtype=np.uint8)
        for k in range(16):
            codes[:, k] = ((words_arr >> (2 * k)) & 3).astype(np.uint8)
        flat_codes = codes.reshape(-1)[:n]
        lut_arr = np.frombuffer(lut_bytes, dtype=np.uint8)
        out = lut_arr[flat_codes].copy()
    else:
        out = bytearray(n)
        for i in range(n):
            word = struct.unpack_from("<I", codes_raw, (i // 16) * 4)[0]
            code = (word >> (2 * (i % 16))) & 3
            out[i] = lut_bytes[code]
        out = bytearray(out)
    total_masks = 0
    if has_patches:
        for page_idx, page_base in enumerate(pages):
            if page_base == 0:
                continue
            span = min(32, blocks_n - page_idx * 32)
            for bi in range(span):
                block = page_idx * 32 + bi
                mask, base = exceptions[page_base + bi]
                if base >= vals_count:
                    raise ShardError("UE8M0 exception base out of range")
                total_masks += mask.bit_count()
                if mask == 0:
                    continue
                for lane in range(32):
                    bit = 1 << lane
                    if (mask & bit) == 0:
                        continue
                    idx = block * 32 + lane
                    if idx >= n:
                        raise ShardError("UE8M0 exception mask beyond tensor")
                    vpos = base + (mask & (bit - 1)).bit_count()
                    if vpos >= vals_count:
                        raise ShardError("UE8M0 exception value out of range")
                    out[idx] = vals[vpos]
        if total_masks != vals_count - 1:
            raise ShardError("UE8M0 exception count mismatch")
    if hasattr(out, "tobytes"):
        return out.tobytes()
    return bytes(out)


def _best_exp_window(counts: Sequence[int]) -> int:
    best_base = 0
    best_cov = -1
    for base in range(250):
        cov = sum(counts[base : base + 7])
        if cov > best_cov:
            best_cov = cov
            best_base = base
    return best_base


ZIPSERV_HEADER_STRUCT = struct.Struct("<4sIQB7xQQ")


def _zipserv3b_pack_py(data: bytes | bytearray) -> bytes:
    n = len(data) // 2
    words = struct.unpack_from(f"<{n}H", data, 0) if n else ()
    hist = [0] * 256
    for u in words:
        hist[(u >> 7) & 0xFF] += 1
    base = _best_exp_window(hist)
    blocks = (n + 31) // 32
    sign_mant = bytearray(n)
    planes = [0] * (blocks * 3)
    prefix_bytes = bytearray(blocks * 4)
    exponents = bytearray()
    esc_count = 0
    for b in range(blocks):
        mask = 0
        block_escapes = 0
        for lane in range(32):
            i = b * 32 + lane
            if i >= n:
                break
            u = words[i]
            exp = (u >> 7) & 0xFF
            sign_mant[i] = (((u >> 15) & 1) << 7) | (u & 0x7F)
            if base <= exp < base + 7:
                code = exp - base
            else:
                code = 7
                block_escapes += 1
                exponents.append(exp)
                esc_count += 1
            if code & 1:
                planes[b * 3] |= 1 << lane
            if code & 2:
                planes[b * 3 + 1] |= 1 << lane
            if code & 4:
                planes[b * 3 + 2] |= 1 << lane
            if code == 7:
                mask |= 1 << lane
        struct.pack_into("<I", prefix_bytes, b * 4, esc_count - block_escapes)
    out = bytearray(
        ZIPSERV_HEADER_STRUCT.pack(
            ZIPSERV_MAGIC, ZIPSERV_VERSION, n, base, blocks, esc_count
        )
    )
    out += sign_mant
    out += struct.pack(f"<{blocks * 3}I", *planes)
    out += prefix_bytes
    out += exponents
    out += b"\x00"
    return bytes(out)


def pack_zipserv3b_bf16(data: bytes | bytearray) -> bytes:
    """Pack BF16 into the GPU hm_zip3 layout (planes/prefix/exponents)."""
    if len(data) % 2 != 0:
        raise ShardError("BF16 tensor length is odd")
    n = len(data) // 2
    if n == 0:
        raise ShardError("empty BF16 tensor")
    try:
        np = _np()
    except ShardError:
        return _zipserv3b_pack_py(data)
    words = np.frombuffer(data, dtype="<u2")
    exp = np.right_shift(words, 7).astype(np.uint8)
    # Chunk the histogram because bincount widens every exponent to a machine integer.
    hist = np.zeros(256, dtype=np.int64)
    for start in range(0, n, 1 << 18):
        hist += np.bincount(exp[start:start + (1 << 18)], minlength=256)
    base = int(np.convolve(hist, np.ones(7, dtype=np.int64), mode="valid").argmax())
    blocks = (n + 31) // 32
    codes = np.zeros(blocks * 32, dtype=np.uint8)
    # Unsigned subtraction wraps exponents below the window into the escape range.
    np.subtract(exp, base, out=codes[:n])
    np.minimum(codes, 7, out=codes)
    planes = np.empty((blocks, 3), dtype="<u4")
    # Gather one bit from each of eight lanes into the high byte. The multiplier
    # shifts lane j by 56 - 7*j, placing its bit at 56 + j without overlap.
    lanes = codes.view("<u8")
    for k in range(3):
        bits = (lanes >> k) & 0x0101010101010101
        packed = (bits * 0x0102040810204080) >> 56
        planes[:, k] = packed.astype(np.uint8).view("<u4")
    escapes = codes == 7
    prefix = _zip3_prefix(np, planes, escapes)
    values = exp[escapes[:n]]
    lo = words.view(np.uint8)
    sign_mant = (lo[::2] & 127) | (lo[1::2] & 128)
    header = ZIPSERV_HEADER_STRUCT.pack(
        ZIPSERV_MAGIC, ZIPSERV_VERSION, n, base, blocks, len(values)
    )
    return b"".join((header, sign_mant, planes, prefix, values, b"\x00"))


def _zip3_prefix(np, planes, escapes):
    if hasattr(np, "bitwise_count"):
        counts = np.bitwise_count(planes[:, 0] & planes[:, 1] & planes[:, 2])
    else:
        counts = escapes.reshape(-1, 32).sum(axis=1, dtype=np.uint8)
    prefix = np.zeros(len(counts), dtype="<u4")
    np.cumsum(counts[:-1], dtype=np.uint32, out=prefix[1:])
    return prefix


def _zipserv3b_unpack_py(
    packed: bytes, n: int, first: int, blocks: int, esc_count: int
) -> bytes:
    pos = ZIPSERV_HEADER_STRUCT.size
    sign_mant = packed[pos : pos + n]
    pos += n
    planes = struct.unpack_from(f"<{blocks * 3}I", packed, pos)
    pos += blocks * 12
    prefix = struct.unpack_from(f"<{blocks}I", packed, pos)
    pos += blocks * 4
    exponents = packed[pos : pos + esc_count + 1]
    words = [0] * n
    for i in range(n):
        b, lane = divmod(i, 32)
        p0 = planes[b * 3]
        p1 = planes[b * 3 + 1]
        p2 = planes[b * 3 + 2]
        code = ((p0 >> lane) & 1) | (((p1 >> lane) & 1) << 1) | (
            ((p2 >> lane) & 1) << 2
        )
        mask = p0 & p1 & p2
        bit = 1 << lane
        exponent = (first + code) & 0xFF
        if mask & bit:
            vpos = prefix[b] + (mask & (bit - 1)).bit_count()
            if vpos >= len(exponents):
                raise ShardError("ZipServ exception value out of range")
            exponent = exponents[vpos]
        sm = sign_mant[i]
        words[i] = (sm & 0x7F) | (exponent << 7) | ((sm & 0x80) << 8)
    return struct.pack(f"<{n}H", *words) if n else b""


def unpack_zipserv3b_bf16(packed: bytes) -> bytes:
    if len(packed) < ZIPSERV_HEADER_STRUCT.size or packed[:4] != ZIPSERV_MAGIC:
        raise ShardError("invalid ZipServ packed header")
    (
        magic,
        version,
        n,
        first,
        blocks,
        esc_count,
    ) = ZIPSERV_HEADER_STRUCT.unpack_from(packed, 0)
    if (
        magic != ZIPSERV_MAGIC
        or version != ZIPSERV_VERSION
        or n == 0
        or first > 249
        or blocks != (n + 31) // 32
    ):
        raise ShardError("invalid ZipServ packed header fields")
    expected = (
        ZIPSERV_HEADER_STRUCT.size + n + blocks * 12 + blocks * 4 + esc_count + 1
    )
    if len(packed) != expected:
        raise ShardError("bad ZipServ total length")
    if packed[-1] != 0:
        raise ShardError("bad ZipServ sentinel")
    pos = ZIPSERV_HEADER_STRUCT.size
    plane_pos = pos + n
    prefix_pos = plane_pos + blocks * 12
    try:
        np = _np()
    except ShardError:
        running = 0
        for b in range(blocks):
            if struct.unpack_from("<I", packed, prefix_pos + 4 * b)[0] != running:
                raise ShardError("ZipServ prefix mismatch")
            p0, p1, p2 = struct.unpack_from("<3I", packed, plane_pos + 12 * b)
            mask = p0 & p1 & p2
            if mask >> min(32, n - 32 * b):
                raise ShardError("ZipServ exception mask beyond tensor")
            running += mask.bit_count()
        if running != esc_count:
            raise ShardError("ZipServ escape count mismatch")
        return _zipserv3b_unpack_py(packed, n, first, blocks, esc_count)
    planes = np.frombuffer(packed, np.uint8, blocks * 12, plane_pos).reshape(blocks, 3, 4)
    prefix = np.frombuffer(packed, "<u4", blocks, prefix_pos)
    exp = np.unpackbits(planes[:, 0], bitorder="little")
    for k in (1, 2):
        exp |= np.unpackbits(planes[:, k], bitorder="little") << k
    escapes = exp == 7
    if escapes[n:].any() or np.count_nonzero(escapes) != esc_count:
        raise ShardError("ZipServ escape count mismatch")
    if not np.array_equal(prefix, _zip3_prefix(np, planes.view("<u4").reshape(-1, 3), escapes)):
        raise ShardError("ZipServ prefix mismatch")
    # Prefixes are canonical, so escapes in flat lane order consume the values in order.
    exp += first
    exp[escapes] = np.frombuffer(packed, np.uint8, esc_count, prefix_pos + blocks * 4)
    sm = np.frombuffer(packed, np.uint8, n, pos)
    raw = np.empty(2 * n, dtype=np.uint8)
    raw[::2] = (sm & 127) | (exp[:n] << 7)
    raw[1::2] = (sm & 128) | (exp[:n] >> 1)
    return raw.tobytes()


class LoraAdapter:
    """Read-only access to lora/adapter_model.safetensors for Mode A packing."""

    def __init__(self, model_dir: Path):
        self.model_dir = Path(model_dir)
        self.path = self.model_dir / "lora" / "adapter_model.safetensors"
        self.meta: dict[str, tuple[str, tuple[int, ...], int, int]] = {}
        self.scale = 1.0
        cfg_path = self.model_dir / "lora" / "adapter_config.json"
        if cfg_path.is_file():
            try:
                cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
                rank = int(cfg.get("r", 32))
                alpha = float(cfg.get("lora_alpha", rank))
                if rank > 0:
                    self.scale = alpha / float(rank)
            except (OSError, ValueError, TypeError):
                self.scale = 1.0
        size = self.path.stat().st_size
        if size < 8:
            raise ShardError("truncated LoRA adapter file")
        with self.path.open("rb") as fh:
            header_len = struct.unpack("<Q", fh.read(8))[0]
            if header_len == 0 or header_len > size - 8:
                raise ShardError("invalid LoRA adapter header length")
            header = json.loads(fh.read(header_len).decode("utf-8"))
        data_start = 8 + int(header_len)
        for name, entry in header.items():
            if name == "__metadata__":
                continue
            dtype = entry.get("dtype")
            shape = tuple(int(d) for d in entry.get("shape", []))
            begin, end = entry.get("data_offsets", [0, 0])
            if dtype != "F32" or len(shape) != 2:
                continue
            self.meta[name] = (dtype, shape, data_start + int(begin), int(end) - int(begin))

    def has_pair(self, layer: int, module: str) -> bool:
        base = f"base_model.model.layers.{layer}.attn.{module}"
        return (base + ".lora_A.weight") in self.meta and (
            base + ".lora_B.weight"
        ) in self.meta

    def pair(self, layer: int, module: str):
        np = _np()
        base = f"base_model.model.layers.{layer}.attn.{module}"
        out = []
        with self.path.open("rb") as fh:
            for suffix in (".lora_A.weight", ".lora_B.weight"):
                dtype, shape, offset, length = self.meta[base + suffix]
                fh.seek(offset)
                raw = fh.read(length)
                if len(raw) != length:
                    raise ShardError("short LoRA adapter read")
                out.append(np.frombuffer(raw, dtype="<f4").reshape(shape).copy())
        a_mat, b_mat = out
        if a_mat.shape[0] != b_mat.shape[1]:
            raise ShardError("LoRA A/B rank mismatch")
        return a_mat, b_mat, self.scale


def load_lora_adapter(model_dir: Path) -> LoraAdapter | None:
    path = Path(model_dir) / "lora" / "adapter_model.safetensors"
    return LoraAdapter(model_dir) if path.is_file() else None


_E4M3_POS_TABLE = None


def _e4m3_table(np):
    global _E4M3_POS_TABLE
    if _E4M3_POS_TABLE is None:
        vals = []
        for code in range(0x7F):
            exp = (code >> 3) & 0xF
            mant = code & 0x7
            if exp == 0:
                v = mant * (2.0 ** -9)
            else:
                v = (1.0 + mant / 8.0) * (2.0 ** (exp - 7))
            vals.append(v)
        _E4M3_POS_TABLE = np.array(vals, dtype=np.float32)
    return _E4M3_POS_TABLE


def _f32_to_bf16_bits(np, vals):
    """Match kernels/hip/formats.hpp bf16(): NaN -> 0x7fc0, RNE otherwise."""
    u = np.ascontiguousarray(vals, dtype=np.float32).view(np.uint32)
    is_nan = (u & 0x7FFFFFFF) > 0x7F800000
    with np.errstate(over="ignore"):
        rounded = ((u + np.uint32(0x7FFF) + ((u >> 16) & np.uint32(1))) >> 16)
    out = rounded.astype(np.uint16)
    if np.any(is_nan):
        out = out.copy()
        out[is_nan] = 0x7FC0
    return out


def _fma32_ordered_delta(np, b_sub, a_sub, rows: int, cols: int):
    """Exact GPU hm::merged order: 32 sequential FP32 FMAs over rank j=0..31.

    float64 holds each float32 product exactly (48-bit significand); adding a
    float32 accumulator and rounding once to float32 matches fmaf for finite
    inputs. Rows are chunked to bound scratch memory.
    """
    delta = np.zeros((rows, cols), dtype=np.float32)
    a64 = np.ascontiguousarray(a_sub, dtype=np.float32).astype(np.float64)
    chunk = max(1, min(rows, 64))
    for r0 in range(0, rows, chunk):
        r1 = min(rows, r0 + chunk)
        b64 = np.ascontiguousarray(b_sub[r0:r1], dtype=np.float32).astype(np.float64)
        d = np.zeros((r1 - r0, cols), dtype=np.float32)
        for j in range(MODE_A_RANK):
            d = (
                b64[:, j : j + 1] * a64[j : j + 1, :] + d.astype(np.float64)
            ).astype(np.float32)
        delta[r0:r1] = d
    return delta


def _quantize_mxfp8(np, w_sub):
    rows, cols = w_sub.shape
    if rows % 32 or cols % 32:
        raise ShardError("Mode A requires 32-aligned tensor slices")
    br, bc = rows // 32, cols // 32
    blocks = w_sub.reshape(br, 32, bc, 32).transpose(0, 2, 1, 3).reshape(br * bc, 32, 32)
    amax = np.max(np.abs(blocks), axis=(1, 2)).astype(np.float32)
    safe = np.maximum(amax.astype(np.float64) / 448.0, 1e-30)
    exp = np.where(amax > 0, np.ceil(np.log2(safe)) + 127.0, 127.0)
    exp = np.clip(exp, 0, 254).astype(np.uint8)
    scale = np.exp2(exp.astype(np.float32) - 127.0).astype(np.float32)
    scaled = (blocks / scale[:, None, None].astype(np.float32)).astype(np.float32)
    table = _e4m3_table(np)
    mag = np.abs(scaled)
    idx = np.clip(np.searchsorted(table, mag, side="left"), 0, 126)
    lo = np.clip(idx - 1, 0, 126)
    choose_lo = np.abs(table[lo] - mag) < np.abs(table[idx] - mag)
    code = np.where(choose_lo, lo, idx).astype(np.uint8)
    code = code | (np.signbit(scaled).astype(np.uint8) << 7)
    codes = code.reshape(br, bc, 32, 32).transpose(0, 2, 1, 3).reshape(rows, cols)
    return codes, exp.reshape(br, bc)


def _decode_mxfp8(np, codes, scales):
    rows, cols = codes.shape
    br, bc = rows // 32, cols // 32
    table = _e4m3_table(np)
    cblocks = codes.reshape(br, 32, bc, 32).transpose(0, 2, 1, 3).reshape(br * bc, 32, 32)
    mag = table[(cblocks & 0x7F).astype(np.uint8)].astype(np.float32)
    sign = np.where((cblocks & 0x80) != 0, -1.0, 1.0).astype(np.float32)
    scale = np.exp2(scales.reshape(br * bc).astype(np.float32) - 127.0).astype(np.float32)
    vals = (mag * sign * scale[:, None, None]).astype(np.float32)
    return vals.reshape(br, bc, 32, 32).transpose(0, 2, 1, 3).reshape(rows, cols)


MODE_A_HEADER_STRUCT = struct.Struct("<4s5I14Q")


def _apply_gpu_patches(np, flat, pages, exceptions, values, total: int) -> None:
    if not pages:
        if exceptions or values:
            raise ShardError("GPU patch arrays present without page directory")
        return
    blocks_n = (total + 31) // 32
    zero_span = min(32, blocks_n)
    if (
        len(exceptions) < zero_span
        or not values
        or any(exceptions[i] != (0, 0) for i in range(zero_span))
    ):
        raise ShardError("GPU patch zero page missing")
    total_masks = 0
    for page_idx, page_base in enumerate(pages):
        if page_base == 0:
            continue
        span = min(32, blocks_n - page_idx * 32)
        if page_base < zero_span or page_base + span > len(exceptions):
            raise ShardError("GPU patch page directory out of range")
        for bi in range(span):
            block = page_idx * 32 + bi
            mask, base = exceptions[page_base + bi]
            if base >= len(values):
                raise ShardError("GPU patch exception base out of range")
            if mask == 0:
                continue
            for lane in range(32):
                bit = 1 << lane
                if (mask & bit) == 0:
                    continue
                idx = block * 32 + lane
                if idx >= total:
                    raise ShardError("GPU patch mask beyond tensor")
                vpos = base + (mask & (bit - 1)).bit_count()
                if vpos >= len(values):
                    raise ShardError("GPU patch value out of range")
                if (int(flat[idx]) & 0x7F80) != 0x7F80:
                    flat[idx] = values[vpos]
            total_masks += mask.bit_count()
    if total_masks != len(values) - 1:
        raise ShardError("GPU patch value count mismatch")


def pack_mode_a_attention(
    local_bytes: bytes,
    rows: int,
    cols: int,
    lora_rank: int,
    lora_scale: float,
    b_sub,
    a_sub,
) -> bytes:
    np = _np()
    if rows <= 0 or cols <= 0 or rows % 32 or cols % 32:
        raise ShardError("Mode A requires positive 32-aligned shapes")
    if lora_rank != MODE_A_RANK or float(lora_scale) != 1.0:
        raise ShardError("Mode A GPU layout requires rank 32 and scale 1.0")
    if len(local_bytes) != rows * cols * 2:
        raise ShardError("Mode A local slice length mismatch")
    b_arr = np.ascontiguousarray(b_sub, dtype=np.float32)
    a_arr = np.ascontiguousarray(a_sub, dtype=np.float32)
    if b_arr.shape != (rows, MODE_A_RANK) or a_arr.shape != (MODE_A_RANK, cols):
        raise ShardError("Mode A factor shape mismatch")
    w_bits = np.frombuffer(local_bytes, dtype="<u2").reshape(rows, cols).copy()
    w_f32 = ((w_bits.astype(np.uint32) << 16).view(np.float32)).reshape(
        rows, cols
    ).copy()
    delta = _fma32_ordered_delta(np, b_arr, a_arr, rows, cols)
    w_sub = (w_f32 - delta).astype(np.float32)
    codes, scales = _quantize_mxfp8(np, w_sub)
    base = _decode_mxfp8(np, codes, scales)
    recon = _f32_to_bf16_bits(np, (base + delta).astype(np.float32))
    mismatch_mask = recon != w_bits
    if np.any(mismatch_mask & ((recon & 0x7F80) == 0x7F80)):
        raise ShardError("Mode A cannot patch nonfinite reconstruction")
    mismatch = np.flatnonzero(mismatch_mask.ravel())
    values = w_bits.ravel()[mismatch]
    pages_b, exc_b, vals_b, pages_count, exc_count, vals_count = (
        _build_patch_tables(mismatch.tolist(), values.tolist(), rows * cols, 2)
    )
    arrays = [
        ("data", codes.astype(np.uint8).tobytes()),
        ("scales", scales.astype(np.uint8).tobytes()),
        ("a", a_arr.astype("<f4").tobytes()),
        ("b", b_arr.astype("<f4").tobytes()),
        ("pages", pages_b),
        ("exc", exc_b),
        ("values", vals_b),
    ]
    header_size = MODE_A_HEADER_STRUCT.size
    body = bytearray()
    offsets: dict[str, int] = {}
    for name, raw in arrays:
        while (header_size + len(body)) % 16:
            body.append(0)
        offsets[name] = header_size + len(body)
        body.extend(raw)
    header = MODE_A_HEADER_STRUCT.pack(
        MODE_A_MAGIC,
        MODE_A_VERSION,
        rows,
        cols,
        MODE_A_RANK,
        0,
        rows * cols,
        (rows // 32) * (cols // 32),
        MODE_A_RANK * cols,
        rows * MODE_A_RANK,
        pages_count,
        exc_count,
        vals_count,
        offsets["data"],
        offsets["scales"],
        offsets["a"],
        offsets["b"],
        offsets["pages"],
        offsets["exc"],
        offsets["values"],
    )
    return header + bytes(body)


def parse_mode_a_attn(packed: bytes) -> dict:
    np = _np()
    if len(packed) < MODE_A_HEADER_STRUCT.size or packed[:4] != MODE_A_MAGIC:
        raise ShardError("invalid Mode A packed header")
    fields = MODE_A_HEADER_STRUCT.unpack_from(packed, 0)
    (
        magic,
        version,
        rows,
        cols,
        rank,
        flags,
        data_len,
        scales_len,
        a_count,
        b_count,
        pages_count,
        exc_count,
        vals_count,
        data_off,
        scales_off,
        a_off,
        b_off,
        pages_off,
        exc_off,
        vals_off,
    ) = fields
    if (
        magic != MODE_A_MAGIC
        or version != MODE_A_VERSION
        or rows <= 0
        or cols <= 0
        or rows % 32
        or cols % 32
        or rank != MODE_A_RANK
        or flags != 0
        or data_len != rows * cols
        or scales_len != (rows // 32) * (cols // 32)
        or a_count != MODE_A_RANK * cols
        or b_count != rows * MODE_A_RANK
    ):
        raise ShardError("invalid Mode A header fields")
    expected_pages = (rows * cols + 1023) // 1024
    no_patches = pages_count == 0 and exc_count == 0 and vals_count == 0
    has_patches = (
        pages_count == expected_pages and exc_count > 0 and vals_count > 0
    )
    if not (no_patches or has_patches):
        raise ShardError("invalid Mode A patch header fields")
    header_size = MODE_A_HEADER_STRUCT.size

    def take(off: int, length: int) -> bytes:
        if off < header_size or off % 16 != 0 or off > len(packed) or (
            length > len(packed) - off
        ):
            raise ShardError("Mode A array offset out of range")
        return packed[off : off + length]

    codes = np.frombuffer(
        take(data_off, data_len), dtype=np.uint8
    ).reshape(rows, cols).copy()
    scales = np.frombuffer(
        take(scales_off, scales_len), dtype=np.uint8
    ).reshape(rows // 32, cols // 32).copy()
    a = np.frombuffer(
        take(a_off, a_count * 4), dtype="<f4"
    ).reshape(MODE_A_RANK, cols).copy()
    b = np.frombuffer(
        take(b_off, b_count * 4), dtype="<f4"
    ).reshape(rows, MODE_A_RANK).copy()
    pages_raw = take(pages_off, pages_count * 4)
    pages = struct.unpack(f"<{pages_count}I", pages_raw) if pages_count else ()
    exc_raw = take(exc_off, exc_count * 8)
    exceptions = [
        struct.unpack_from("<II", exc_raw, i * 8) for i in range(exc_count)
    ]
    vals_raw = take(vals_off, vals_count * 2)
    values = struct.unpack(f"<{vals_count}H", vals_raw)
    return {
        "rows": rows,
        "cols": cols,
        "codes": codes,
        "scales": scales,
        "a": a,
        "b": b,
        "pages": pages,
        "exceptions": exceptions,
        "values": values,
    }


def unpack_mode_a_attn(packed: bytes) -> bytes:
    np = _np()
    view = parse_mode_a_attn(packed)
    rows = view["rows"]
    cols = view["cols"]
    delta = _fma32_ordered_delta(np, view["b"], view["a"], rows, cols)
    base = _decode_mxfp8(np, view["codes"], view["scales"])
    flat = _f32_to_bf16_bits(np, (base + delta).astype(np.float32)).ravel().copy()
    _apply_gpu_patches(
        np,
        flat,
        view["pages"],
        view["exceptions"],
        view["values"],
        rows * cols,
    )
    return flat.astype("<u2").tobytes()


def _try_pack_mode_a(
    name: str, tp: TensorPlan, rank: int, local_bytes: bytes, lora: LoraAdapter
) -> bytes | None:
    m = re.match(r"^layers\.(\d+)\.attn\.(wq_a|wq_b|wkv|wo_b)\.weight$", name)
    if not m or tp.dtype != "BF16" or tp.axis not in ("row", "col"):
        return None
    layer = int(m.group(1))
    module = m.group(2)
    if not lora.has_pair(layer, module):
        return None
    slices = tp.per_rank_slices[rank]
    if len(slices) != 1 or len(tp.local_shapes[rank]) != 2:
        return None
    rows, cols = tp.local_shapes[rank]
    if rows % 32 or cols % 32:
        return None
    a_full, b_full, scale = lora.pair(layer, module)
    if b_full.shape[0] != tp.stored_shape[0] or a_full.shape[1] != tp.stored_shape[1]:
        return None
    sl = slices[0]
    if tp.axis == "row":
        b_sub = b_full[sl.origin : sl.origin + sl.extent, :]
        a_sub = a_full
    else:
        b_sub = b_full
        a_sub = a_full[:, sl.origin : sl.origin + sl.extent]
    if b_sub.shape != (rows, a_full.shape[0]) or a_sub.shape != (a_full.shape[0], cols):
        return None
    if a_full.shape[0] != MODE_A_RANK or float(scale) != 1.0:
        return None
    try:
        return pack_mode_a_attention(
            local_bytes, rows, cols, int(a_full.shape[0]), float(scale), b_sub, a_sub
        )
    except ShardError:
        return None


def _pack_tensor_for_rank(
    name: str, tp: TensorPlan, rank: int, local_bytes: bytes, lora: LoraAdapter | None
) -> tuple[str, bytes]:
    """Never choose a packed mode unless it strictly beats the raw length."""
    raw_len = len(local_bytes)
    if tp.dtype == "F8_E8M0" and raw_len > 0:
        packed = pack_ue8m0_2bit(local_bytes)
        if len(packed) < raw_len:
            return "ue8m0_2bit", packed
    if tp.dtype == "BF16" and raw_len > 0:
        if lora is not None:
            mode_a = _try_pack_mode_a(name, tp, rank, local_bytes, lora)
            if mode_a is not None and len(mode_a) < raw_len:
                return "mode_a_attn", mode_a
        if len(local_bytes) % 2 == 0:
            packed = pack_zipserv3b_bf16(local_bytes)
            if len(packed) < raw_len:
                return "zipserv3b_bf16", packed
    return "raw", local_bytes


def _zip3_eligible(name: str, dtype: str, shape: Sequence[int], section: str) -> bool:
    return (dtype == "BF16" and section != "vision" and len(shape) == 2
            and shape[0] >= 64 and shape[1] >= 256 and shape[1] % 32 == 0
            and name.endswith(".weight") and not name.endswith("embed.weight")
            and "norm" not in name and not name.startswith("vision."))


def _verified_zip3(name: str, raw: bytes | bytearray, digest: str):
    packed = pack_zipserv3b_bf16(raw)
    if len(packed) >= len(raw):
        return "raw", raw
    if hashlib.sha256(unpack_zipserv3b_bf16(packed)).hexdigest() != digest:
        raise ShardError(f"{name}: ZipServ round-trip SHA-256 mismatch")
    return "zipserv3b_bf16", packed


def _verified_hmu2(name: str, raw: bytes | bytearray, digest: str):
    packed = pack_ue8m0_2bit(raw)
    if len(packed) >= len(raw):
        return "raw", raw
    if hashlib.sha256(unpack_ue8m0_2bit(packed)).hexdigest() != digest:
        raise ShardError(f"{name}: HMU2 round-trip SHA-256 mismatch")
    return "ue8m0_2bit", packed


def _ordered_jobs(pool, jobs, worker, tasks):
    """Keep at most jobs tensors in flight, even when the first one is slow."""
    if pool is None:
        for task in tasks:
            yield worker(*task)
        return
    pending = deque()
    for task in tasks:
        pending.append(pool.submit(worker, *task))
        if len(pending) == jobs:
            yield pending.popleft().result()
    while pending:
        yield pending.popleft().result()


def _capture_tensor(reader: FileReader, meta: TensorMeta, tp: TensorPlan):
    buffers = [bytearray() for _ in range(WORLD_SIZE)]
    hashes = _transfer_tensor(meta, tp, reader, lambda r, data: buffers[r].extend(data))
    for r, raw in enumerate(buffers):
        if len(raw) != tp.local_lengths[r]:
            raise ShardError(f"{meta.name}: rank {r} local length mismatch")
    return hashes, buffers


def _pack_checkpoint_tensor(model_dir: Path, meta: TensorMeta, tp: TensorPlan):
    with FileReader(model_dir) as reader:
        hashes, buffers = _capture_tensor(reader, meta, tp)
    _, local_shas, _ = hashes
    stored = [
        _verified_hmu2(meta.name, raw, local_shas[r])
        if tp.dtype == "F8_E8M0"
        else (
            _verified_zip3(meta.name, raw, local_shas[r])
            if _zip3_eligible(meta.name, tp.dtype, tp.local_shapes[r], tp.section)
            else ("raw", raw)
        )
        for r, raw in enumerate(buffers)
    ]
    return hashes, stored


def _hmidx_add_string(
    table: bytearray, cache: dict[str, tuple[int, int]], text: str
) -> tuple[int, int]:
    if text in cache:
        return cache[text]
    if not text or "\x00" in text:
        raise ShardError("empty or NUL-containing index string")
    raw = text.encode("utf-8")
    off = len(table)
    table.extend(raw)
    table.append(0)
    cache[text] = (off, len(raw))
    return cache[text]


def _sha256_bytes(value: str) -> bytes:
    digest = bytes.fromhex(value)
    if len(digest) != 32:
        raise ShardError("invalid SHA-256 digest length")
    return digest


def build_hmidx(manifest: dict, manifest_sha256: str) -> bytes:
    """Encode the same tensor records as the JSON manifest in loader order."""
    rank = manifest["rank"]
    sections = sorted(manifest["sections"], key=HMIDX_SECTION_CODES.__getitem__)
    entries = {e["name"]: e for e in manifest["tensors"]}
    tensor_order = []
    for section in sections:
        names = [n for n, e in entries.items() if e["section"] == section]
        tensor_order.extend(_section_write_order(names))
    if not tensor_order or len(tensor_order) != len(manifest["tensors"]):
        raise ShardError("empty index, duplicate tensor or unknown section")
    strings = bytearray()
    str_cache: dict[str, tuple[int, int]] = {}
    section_blobs = []
    for section in sections:
        info = manifest["sections"][section]
        filename = info["file"]
        noff, nlen = _hmidx_add_string(strings, str_cache, filename)
        section_blobs.append(
            HMIDX_SECTION_STRUCT.pack(
                HMIDX_SECTION_CODES[section],
                noff,
                nlen,
                0,
                int(info["size"]),
                _sha256_bytes(info["sha256"]),
                0,
            )
        )
    tensor_blobs = []
    for tensor_id, name in enumerate(tensor_order):
        entry = entries[name]
        src, dest = entry["source"], entry["destination"]
        layer, expert = _layer_expert_indices(name)
        noff, nlen = _hmidx_add_string(strings, str_cache, name)
        soff, slen = _hmidx_add_string(strings, str_cache, src["file"])
        flags = 0
        if entry["replicated"]:
            flags |= HMIDX_FLAG_REPLICATED
        if entry["dtype"] == "F8_E8M0" or name.endswith(".scale"):
            flags |= HMIDX_FLAG_SCALE
        tensor_blobs.append(
            HMIDX_TENSOR_STRUCT.pack(
                int(src["offset"]),
                int(src["length"]),
                int(dest["offset"]),
                int(dest["length"]),
                int(dest["stored_length"]),
                tensor_id,
                layer,
                expert,
                HMIDX_SECTION_CODES[entry["section"]],
                HMIDX_STORAGE_CODES[dest["storage"]],
                HMIDX_DTYPE_CODES[entry["dtype"]],
                HMIDX_AXIS_CODES[entry["axis"]],
                flags,
                noff,
                nlen,
                soff,
                slen,
                _sha256_bytes(src["sha256"]),
                _sha256_bytes(dest["stored_sha256"]),
            )
        )
    section_offset = HMIDX_HEADER_STRUCT.size
    string_offset = (
        section_offset
        + len(sections) * HMIDX_SECTION_STRUCT.size
        + len(tensor_order) * HMIDX_TENSOR_STRUCT.size
    )
    file_bytes = string_offset + len(strings)
    header = HMIDX_HEADER_STRUCT.pack(
        HMIDX_MAGIC,
        HMIDX_VERSION,
        HMIDX_ENGINE_ABI_VERSION,
        rank,
        WORLD_SIZE,
        HMIDX_DIGEST_SHA256,
        len(sections),
        len(tensor_order),
        len(strings),
        section_offset,
        string_offset,
        file_bytes,
        hashlib.sha256(manifest["model"].encode("utf-8")).digest(),
        _sha256_bytes(manifest_sha256),
    )
    assert len(header) == 128
    return b"".join([header] + section_blobs + tensor_blobs + [bytes(strings)])


def parse_hmidx(data: bytes) -> dict:
    if len(data) < HMIDX_HEADER_STRUCT.size:
        raise ShardError("truncated .hmidx header")
    (
        magic,
        version,
        engine_abi,
        rank,
        world_size,
        digest_alg,
        section_count,
        tensor_count,
        string_bytes,
        section_offset,
        string_offset,
        file_bytes,
        model_sha,
        manifest_sha,
    ) = HMIDX_HEADER_STRUCT.unpack_from(data, 0)
    if (
        magic != HMIDX_MAGIC
        or version != HMIDX_VERSION
        or engine_abi != HMIDX_ENGINE_ABI_VERSION
        or digest_alg != HMIDX_DIGEST_SHA256
        or section_offset != HMIDX_HEADER_STRUCT.size
        or section_count == 0
        or tensor_count == 0
    ):
        raise ShardError("invalid .hmidx header fields")
    expected_tensor_off = section_offset + section_count * HMIDX_SECTION_STRUCT.size
    expected_string_off = (
        expected_tensor_off + tensor_count * HMIDX_TENSOR_STRUCT.size
    )
    if (
        string_offset != expected_string_off
        or file_bytes != string_offset + string_bytes
        or file_bytes != len(data)
    ):
        raise ShardError("invalid .hmidx section/string offsets")
    strings_blob = data[string_offset : string_offset + string_bytes]
    if string_bytes == 0 or strings_blob[-1] != 0:
        raise ShardError(".hmidx string table must be NUL-terminated")

    def get_str(off: int, length: int) -> str:
        if off < 0 or length < 0 or off + length >= len(strings_blob):
            raise ShardError(".hmidx string offset out of range")
        raw = strings_blob[off : off + length]
        if strings_blob[off + length] != 0:
            raise ShardError(".hmidx string missing NUL terminator")
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ShardError(".hmidx string is not UTF-8") from exc

    sections = []
    for i in range(section_count):
        (
            section_code,
            name_off,
            name_len,
            reserved,
            size,
            sha,
            reserved2,
        ) = HMIDX_SECTION_STRUCT.unpack_from(
            data, section_offset + i * HMIDX_SECTION_STRUCT.size
        )
        if reserved != 0 or reserved2 != 0:
            raise ShardError(".hmidx section reserved field nonzero")
        sections.append(
            {
                "section": section_code,
                "file": get_str(name_off, name_len),
                "size": size,
                "sha256": sha.hex(),
            }
        )
    tensors = []
    for i in range(tensor_count):
        unpacked = HMIDX_TENSOR_STRUCT.unpack_from(
            data, expected_tensor_off + i * HMIDX_TENSOR_STRUCT.size
        )
        (
            source_offset,
            source_length,
            destination_offset,
            logical_length,
            stored_length,
            tensor_id,
            layer,
            expert,
            section,
            storage,
            dtype,
            axis,
            flags,
            name_off,
            name_len,
            source_file_off,
            source_file_len,
            source_sha,
            stored_sha,
        ) = unpacked
        tensors.append(
            {
                "tensor_id": tensor_id,
                "name": get_str(name_off, name_len),
                "source_file": get_str(source_file_off, source_file_len),
                "source_offset": source_offset,
                "source_length": source_length,
                "destination_offset": destination_offset,
                "logical_length": logical_length,
                "stored_length": stored_length,
                "layer": layer,
                "expert": expert,
                "section": section,
                "storage": storage,
                "dtype": dtype,
                "axis": axis,
                "flags": flags,
                "source_sha256": source_sha.hex(),
                "stored_sha256": stored_sha.hex(),
            }
        )
    return {
        "version": version,
        "engine_abi": engine_abi,
        "rank": rank,
        "world_size": world_size,
        "digest_alg": digest_alg,
        "model_sha256": model_sha.hex(),
        "manifest_sha256": manifest_sha.hex(),
        "sections": sections,
        "tensors": tensors,
    }


def verify_hmidx(
    spec: ModelSpec,
    rank: int,
    data: bytes,
    plan: ShardPlan,
    manifest: dict,
    manifest_raw_sha256: str,
) -> None:
    parsed = parse_hmidx(data)
    if parsed["rank"] != rank or parsed["world_size"] != WORLD_SIZE:
        raise ShardError(f".hmidx rank {rank} identity mismatch")
    if parsed["model_sha256"] != hashlib.sha256(spec.model_id.encode("utf-8")).hexdigest():
        raise ShardError(f".hmidx rank {rank} model digest mismatch")
    if parsed["manifest_sha256"] != manifest_raw_sha256:
        raise ShardError(f".hmidx rank {rank} manifest digest mismatch")
    expected_sections = sorted(
        manifest["sections"],
        key=lambda s: HMIDX_SECTION_CODES.get(s, 0xFFFFFFFF),
    )
    if len(parsed["sections"]) != len(expected_sections):
        raise ShardError(f".hmidx rank {rank} section count mismatch")
    for desc, section in zip(parsed["sections"], expected_sections):
        info = manifest["sections"][section]
        if (
            desc["section"] != HMIDX_SECTION_CODES[section]
            or desc["file"] != info["file"]
            or str(desc["size"]) != info["size"]
            or desc["sha256"] != info["sha256"]
        ):
            raise ShardError(f".hmidx rank {rank} section descriptor mismatch")
    tensor_order: list[str] = []
    for section in expected_sections:
        names = [n for n, tp in plan.tensors.items() if tp.section == section]
        tensor_order.extend(_section_write_order(names))
    if len(parsed["tensors"]) != len(tensor_order):
        raise ShardError(f".hmidx rank {rank} tensor count mismatch")
    manifest_entries = {e["name"]: e for e in manifest["tensors"]}
    for idx, (desc, name) in enumerate(zip(parsed["tensors"], tensor_order)):
        tp = plan.tensors[name]
        entry = manifest_entries.get(name)
        if entry is None:
            raise ShardError(f".hmidx rank {rank} unknown tensor {name}")
        layer, expert = _layer_expert_indices(name)
        dest = entry["destination"]
        flags = HMIDX_FLAG_REPLICATED if tp.replicated else 0
        if tp.dtype == "F8_E8M0" or name.endswith(".scale"):
            flags |= HMIDX_FLAG_SCALE
        if (
            desc["flags"] != flags
            or desc["tensor_id"] != idx
            or desc["name"] != name
            or desc["source_file"] != tp.source_file
            or desc["source_offset"] != tp.source_abs_offset
            or desc["source_length"] != tp.source_length
            or desc["destination_offset"] != int(dest["offset"])
            or desc["logical_length"] != int(dest["length"])
            or desc["stored_length"] != int(dest["stored_length"])
            or desc["section"] != HMIDX_SECTION_CODES[tp.section]
            or desc["storage"] != HMIDX_STORAGE_CODES[dest["storage"]]
            or desc["dtype"] != HMIDX_DTYPE_CODES[tp.dtype]
            or desc["axis"] != HMIDX_AXIS_CODES[tp.axis]
            or desc["layer"] != layer
            or desc["expert"] != expert
            or desc["source_sha256"] != entry["source"]["sha256"]
            or desc["stored_sha256"] != dest["stored_sha256"]
            or desc["stored_length"] > desc["logical_length"]
        ):
            raise ShardError(f".hmidx rank {rank} tensor descriptor mismatch: {name}")


def _write_metadata(path: Path, payload: bytes) -> str:
    with tempfile.TemporaryDirectory(dir=path.parent) as td:
        tmp = Path(td) / path.name
        with tmp.open("wb") as f:
            f.write(payload)
            f.flush()
            os.fsync(f.fileno())
        os.replace(tmp, path)
    return hashlib.sha256(payload).hexdigest()


def _json_payload(manifest: dict) -> bytes:
    return json.dumps(manifest, sort_keys=True, separators=(",", ":")).encode() + b"\n"


def _write_rank_index(output_dir: Path, manifest: dict, suffix: str) -> dict:
    rank = manifest["rank"]
    stem = f"rank{rank}{suffix}"
    filename = f"{stem}.manifest.json"
    hmidx = f"{stem}.hmidx"
    digest = _write_metadata(output_dir / filename, _json_payload(manifest))
    index_digest = _write_metadata(output_dir / hmidx, build_hmidx(manifest, digest))
    return {"rank": rank, "file": filename, "sha256": digest,
            "hmidx_file": hmidx, "hmidx_sha256": index_digest}


def shard_checkpoint(
    spec: ModelSpec,
    ckpt: Checkpoint,
    plan: ShardPlan,
    output_dir: Path,
    verbose: bool = True,
    pack_bitexact: bool = False,
    pack_zip3: bool = False,
    pack_hmu2: bool = False,
    jobs: int = 1,
) -> dict:
    if jobs < 1 or (pack_bitexact and (pack_zip3 or pack_hmu2)):
        raise ShardError("choose one packing mode and a positive job count")
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    section_names = sorted({tp.section for tp in plan.tensors.values()})
    writers: list[dict[str, HashWriter]] = []
    for rank in range(WORLD_SIZE):
        rank_writers = {}
        for section in section_names:
            filename = f"rank{rank}.{section}.bin"
            rank_writers[section] = HashWriter(
                output_dir / filename, output_dir / f".{filename}.tmp"
            )
        writers.append(rank_writers)

    section_sizes: list[dict[str, int]] = [{} for _ in range(WORLD_SIZE)]
    section_hashes: list[dict[str, str]] = [{} for _ in range(WORLD_SIZE)]
    written: dict[str, WrittenTensor] = {}
    engram_written: dict[tuple[int, int], EngramRankWritten] = {}
    lora = load_lora_adapter(ckpt.model_dir) if pack_bitexact else None

    pool = ProcessPoolExecutor(jobs) if (pack_zip3 or pack_hmu2) and jobs > 1 else None
    try:
        reader = FileReader(ckpt.model_dir)
        try:
            for section in section_names:
                names = _section_write_order(
                    [n for n, tp in plan.tensors.items() if tp.section == section]
                )
                candidates = set()
                if pack_zip3:
                    candidates = {
                        n for n in names
                        if any(_zip3_eligible(n, plan.tensors[n].dtype, shape, section)
                               for shape in plan.tensors[n].local_shapes)
                    }
                if pack_hmu2:
                    candidates |= {
                        n for n in names
                        if plan.tensors[n].dtype == "F8_E8M0"
                        and any(length > 0 for length in plan.tensors[n].local_lengths)
                    }
                tasks = ((ckpt.model_dir, ckpt.tensors[n], plan.tensors[n])
                         for n in names if n in candidates)
                packed = _ordered_jobs(pool, jobs, _pack_checkpoint_tensor, tasks)
                for idx, name in enumerate(names):
                    tp = plan.tensors[name]
                    meta = ckpt.tensors[name]
                    if idx > 0:
                        for r in range(WORLD_SIZE):
                            writers[r][section].pad_to_alignment()
                    offsets = [writers[r][section].size for r in range(WORLD_SIZE)]
                    lengths = [tp.local_lengths[r] for r in range(WORLD_SIZE)]
                    stored_lengths = [0] * WORLD_SIZE
                    storage_modes = ["raw"] * WORLD_SIZE
                    stored_shas = [""] * WORLD_SIZE
                    if name not in candidates and not pack_bitexact:
                        local_lengths = [0] * WORLD_SIZE

                        def write_rank_raw(rank: int, data: memoryview) -> None:
                            writers[rank][section].write(data)
                            local_lengths[rank] += len(data)

                        src_sha, local_shas, slice_shas = _transfer_tensor(
                            meta, tp, reader, write_rank_raw
                        )
                        for r in range(WORLD_SIZE):
                            if local_lengths[r] != tp.local_lengths[r]:
                                raise ShardError(
                                    f"{name}: rank {r} wrote {local_lengths[r]} bytes, "
                                    f"expected {tp.local_lengths[r]}"
                                )
                        stored_lengths = list(local_lengths)
                        stored_shas = list(local_shas)
                    else:
                        if name in candidates:
                            hashes, results = next(packed)
                        else:
                            hashes, buffers = _capture_tensor(reader, meta, tp)
                            results = (
                                _pack_tensor_for_rank(name, tp, r, bytes(raw), lora)
                                for r, raw in enumerate(buffers)
                            )
                        src_sha, local_shas, slice_shas = hashes
                        for r, (mode, stored) in enumerate(results):
                            writers[r][section].write(stored)
                            storage_modes[r] = mode
                            stored_lengths[r] = len(stored)
                            stored_shas[r] = hashlib.sha256(stored).hexdigest()
                    written[name] = WrittenTensor(
                        plan=tp,
                        source_sha256=src_sha,
                        local_sha256=local_shas,
                        slice_sha256=slice_shas,
                        destination_offset=offsets,
                        destination_length=lengths,
                        stored_lengths=stored_lengths,
                        storage_modes=storage_modes,
                        stored_sha256=stored_shas,
                    )
                    if verbose and idx % 5000 == 0 and idx:
                        print(
                            f"  {section}: {idx}/{len(names)} tensors",
                            file=sys.stderr,
                        )
            for layer in plan.engram_layers:
                for rank in range(WORLD_SIZE):
                    if verbose:
                        print(
                            f"  engram layer {layer.layer_id} rank {rank}",
                            file=sys.stderr,
                        )
                results = _write_engram_layer(layer, reader, output_dir)
                for rank in range(WORLD_SIZE):
                    engram_written[(layer.layer_id, rank)] = results[rank]
        finally:
            reader.close()

        for r in range(WORLD_SIZE):
            for section in section_names:
                writer = writers[r][section]
                section_sizes[r][section] = writer.size
                section_hashes[r][section] = writer.finish()
        writers = []
    except Exception:
        for rank_writers in writers:
            for writer in rank_writers.values():
                writer.abort()
        raise
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)

    # Source file hashes for provenance.
    source_files = []
    for name in sorted(ckpt.source_files):
        info = ckpt.source_files[name]
        source_files.append(
            {
                "name": name,
                "size": str(int(info["size"])),
                "sha256": sha256_file(ckpt.model_dir / name),
            }
        )
    layout_json = engram_layout_json(spec)
    model_name = spec.model_id

    suffix = ".dfly" if spec.mode == "dfly2" else (".dspine2" if spec.mode == "dspine2" else "")
    rank_entries = []
    for rank in range(WORLD_SIZE):
        tensors_json = []
        for name in sorted(plan.tensors, key=lambda s: s.encode("ascii")):
            tp = plan.tensors[name]
            wt = written[name]
            entry = {
                "name": name,
                "dtype": tp.dtype,
                "stored_shape": list(tp.stored_shape),
                "logical_shape": list(tp.logical_shape),
                "replicated": tp.replicated,
                "axis": tp.axis,
                "local_shape": list(tp.local_shapes[rank]),
                "section": tp.section,
                "scale_partner": tp.scale_partner,
                "source": {
                    "file": tp.source_file,
                    "offset": str(tp.source_abs_offset),
                    "length": str(tp.source_length),
                    "sha256": wt.source_sha256,
                },
                "destination": {
                    "section": tp.section,
                    "offset": str(wt.destination_offset[rank]),
                    "length": str(wt.destination_length[rank]),
                    "stored_length": str(wt.stored_lengths[rank]),
                    "storage": wt.storage_modes[rank],
                    "sha256": wt.local_sha256[rank],
                    "stored_sha256": wt.stored_sha256[rank],
                },
                "slices": [
                    {
                        "axis": sl.axis,
                        "origin": str(sl.origin),
                        "extent": str(sl.extent),
                        "local_origin": str(sl.local_origin),
                        "local_extent": str(sl.local_extent),
                        "source_slice_sha256": wt.slice_sha256[rank][i],
                    }
                    for i, sl in enumerate(tp.per_rank_slices[rank])
                ],
            }
            tensors_json.append(entry)

        engram_json = []
        for layer in plan.engram_layers:
            rank_plan = layer.rank_plans[rank]
            written_layer = engram_written[(layer.layer_id, rank)]
            filename = f"rank{rank}.engram.layer{layer.layer_id}.bin"
            engram_json.append(
                {
                    "layer": layer.layer_id,
                    "file": filename,
                    "file_size": str(rank_plan.file_size),
                    "file_sha256": written_layer.file_sha256,
                    "packed_weight_sha256": written_layer.packed_weight_sha256,
                    "packed_scale_sha256": written_layer.packed_scale_sha256,
                    "block_bytes": ENGRAM_BLOCK_BYTES,
                    "row_slot_bytes": ENGRAM_ROW_SLOT_BYTES,
                    "rows_per_block": ENGRAM_ROWS_PER_BLOCK,
                    "weight_bytes": ENGRAM_WEIGHT_BYTES,
                    "scale_bytes": ENGRAM_SCALE_BYTES,
                    "slot_pad_bytes": ENGRAM_SLOT_PAD_BYTES,
                    "local_rows": str(rank_plan.local_rows),
                    "blocks": str(rank_plan.blocks),
                    "source": {
                        "weight": {
                            "file": layer.weight_meta.source_file,
                            "offset": str(layer.weight_meta.abs_offset),
                            "length": str(layer.weight_meta.length),
                        },
                        "scale": {
                            "file": layer.scale_meta.source_file,
                            "offset": str(layer.scale_meta.abs_offset),
                            "length": str(layer.scale_meta.length),
                        },
                    },
                    "columns": [
                        {
                            "col": cp.col,
                            "ngram_idx": cp.ngram_idx,
                            "head": cp.head,
                            "prime": str(cp.prime),
                            "global_row_start": str(cp.offset),
                            "global_row_count": str(cp.prime),
                            "local_row_start": str(cp.local_row_start),
                            "local_row_count": str(cp.prime),
                            "block_start": str(cp.local_row_start // ENGRAM_ROWS_PER_BLOCK),
                            "block_end": str(
                                (cp.local_row_start + cp.prime + ENGRAM_ROWS_PER_BLOCK - 1)
                                // ENGRAM_ROWS_PER_BLOCK
                            ),
                            "source_weight_sha256": written_layer.column_weight_sha256[cp.col],
                            "source_scale_sha256": written_layer.column_scale_sha256[cp.col],
                        }
                        for cp in rank_plan.columns
                    ],
                }
            )

        rank_manifest = {
            "manifest_version": MANIFEST_VERSION,
            "layout": LAYOUT_ID,
            "model": model_name,
            "mode": spec.mode,
            "rank": rank,
            "world_size": WORLD_SIZE,
            "alignment_bytes": ALIGNMENT_BYTES,
            "engram_layout": layout_json,
            "sections": {
                section: {
                    "file": f"rank{rank}.{section}.bin",
                    "size": str(section_sizes[rank][section]),
                    "sha256": section_hashes[rank][section],
                }
                for section in section_names
            },
            "tensors": tensors_json,
            "engram_layers": engram_json,
        }
        rank_entries.append(_write_rank_index(output_dir, rank_manifest, suffix))

    top_manifest = {
        "manifest_version": MANIFEST_VERSION,
        "layout": LAYOUT_ID,
        "model": model_name,
        "mode": spec.mode,
        "world_size": WORLD_SIZE,
        "alignment_bytes": ALIGNMENT_BYTES,
        "engram_layout": layout_json,
        "source_files": source_files,
        "rank_manifests": rank_entries,
    }
    _write_metadata(output_dir / f"halomesh_manifest{suffix}.json", _json_payload(top_manifest))
    return top_manifest


# ---------------------------------------------------------------------------
# Verification: reconstruct every tensor from the three rank shards and compare
# SHA-256 against the source safetensors.


def _sha256_direct_tensor(ckpt: Checkpoint, meta: TensorMeta, chunk: int = READ_CHUNK_BYTES) -> str:
    h = hashlib.sha256()
    with (ckpt.model_dir / meta.source_file).open("rb") as fh:
        fh.seek(meta.abs_offset)
        remaining = meta.length
        while remaining > 0:
            block = fh.read(min(chunk, remaining))
            if not block:
                raise ShardError(f"short source read for {meta.name}")
            h.update(block)
            remaining -= len(block)
    return h.hexdigest()


def _decode_packed_shard(mode: str, packed: bytes) -> bytes:
    if mode == "raw":
        return packed
    if mode == "ue8m0_2bit":
        return unpack_ue8m0_2bit(packed)
    if mode == "zipserv3b_bf16":
        return unpack_zipserv3b_bf16(packed)
    if mode == "mode_a_attn":
        return unpack_mode_a_attn(packed)
    raise ShardError(f"unknown packed storage mode: {mode}")


def _slice_hash_local(data: bytes, tp: TensorPlan, rank: int, sl: SliceSpec, itemsize: int) -> str:
    h = hashlib.sha256()
    if tp.axis in ("full", "flat"):
        begin = sl.local_origin * itemsize
        h.update(data[begin : begin + sl.extent * itemsize])
    elif tp.axis == "row":
        if len(tp.stored_shape) == 1:
            begin = sl.local_origin * itemsize
            h.update(data[begin : begin + sl.extent * itemsize])
        else:
            row_bytes = tp.local_shapes[rank][1] * itemsize
            begin = sl.local_origin * row_bytes
            h.update(data[begin : begin + sl.extent * row_bytes])
    elif tp.axis == "col":
        rows = tp.stored_shape[0]
        local_row_bytes = tp.local_shapes[rank][1] * itemsize
        seg_len = sl.extent * itemsize
        for row in range(rows):
            begin = row * local_row_bytes + sl.local_origin * itemsize
            h.update(data[begin : begin + seg_len])
    else:
        raise ShardError(f"{tp.name}: unknown axis {tp.axis}")
    return h.hexdigest()


def _reconstruct_hash_local(
    h: hashlib._Hash, local_blobs: list[bytes], tp: TensorPlan, itemsize: int
) -> None:
    if tp.axis == "full":
        h.update(local_blobs[0])
        return
    segments = []
    for r in range(WORLD_SIZE):
        for idx, sl in enumerate(tp.per_rank_slices[r]):
            segments.append((sl.origin, r, idx, sl))
    segments.sort(key=lambda x: x[0])
    if tp.axis == "flat":
        for _origin, r, _idx, sl in segments:
            begin = sl.local_origin * itemsize
            h.update(local_blobs[r][begin : begin + sl.extent * itemsize])
    elif tp.axis == "row":
        if len(tp.stored_shape) == 1:
            for _origin, r, _idx, sl in segments:
                begin = sl.local_origin * itemsize
                h.update(local_blobs[r][begin : begin + sl.extent * itemsize])
        else:
            row_bytes = tp.stored_shape[1] * itemsize
            for _origin, r, _idx, sl in segments:
                begin = sl.local_origin * row_bytes
                h.update(local_blobs[r][begin : begin + sl.extent * row_bytes])
    elif tp.axis == "col":
        rows = tp.stored_shape[0]
        segs = []
        for origin, r, _idx, sl in segments:
            local_row_bytes = tp.local_shapes[r][1] * itemsize
            segs.append((origin, r, sl.local_origin * itemsize, sl.extent * itemsize,
                         local_row_bytes))
        for row in range(rows):
            for _origin, r, dst_off, nbytes, local_row_bytes in segs:
                begin = row * local_row_bytes + dst_off
                h.update(local_blobs[r][begin : begin + nbytes])
    else:
        raise ShardError(f"{tp.name}: unknown axis {tp.axis}")


def verify_shards(spec: ModelSpec, ckpt: Checkpoint, output_dir: Path, verbose: bool = True) -> dict:
    output_dir = Path(output_dir)
    suffix = ".dfly" if spec.mode == "dfly2" else (".dspine2" if spec.mode == "dspine2" else "")
    top_path = output_dir / f"halomesh_manifest{suffix}.json"
    if suffix and not top_path.exists():
        suffix = ""
        top_path = output_dir / "halomesh_manifest.json"
    if not top_path.is_file():
        raise ShardError(f"missing manifest: {top_path}")
    top = json.loads(top_path.read_text(encoding="utf-8"))
    if top.get("manifest_version") != MANIFEST_VERSION or top.get("layout") != LAYOUT_ID:
        raise ShardError("unexpected manifest version/layout")
    if top.get("mode") != spec.mode or top.get("model") != spec.model_id:
        raise ShardError("manifest model/mode mismatch with requested spec")
    expected_layout = engram_layout_json(spec)
    if top.get("engram_layout") != expected_layout:
        raise ShardError("manifest engram_layout differs from spec")
    plan = build_plan(spec, ckpt)

    rank_entries = top.get("rank_manifests")
    if not isinstance(rank_entries, list) or len(rank_entries) != WORLD_SIZE:
        raise ShardError("top manifest must list 3 rank manifests")
    rank_manifests = []
    rank_manifest_hashes = []
    for r in range(WORLD_SIZE):
        entry = rank_entries[r]
        if entry.get("rank") != r or entry.get("file") != f"rank{r}{suffix}.manifest.json":
            raise ShardError(f"bad rank manifest entry {r}")
        path = output_dir / entry["file"]
        raw = path.read_bytes()
        raw_sha = hashlib.sha256(raw).hexdigest()
        if raw_sha != entry.get("sha256"):
            raise ShardError(f"rank {r} manifest SHA-256 mismatch")
        manifest = json.loads(raw.decode("utf-8"))
        if manifest.get("rank") != r or manifest.get("world_size") != WORLD_SIZE:
            raise ShardError(f"rank {r} manifest header mismatch")
        if manifest.get("mode") != spec.mode or manifest.get("manifest_version") != MANIFEST_VERSION:
            raise ShardError(f"rank {r} manifest mode/version mismatch")
        rank_manifests.append(manifest)
        rank_manifest_hashes.append(raw_sha)

    # Validate the compact binary .hmidx emitted alongside each manifest.
    for r in range(WORLD_SIZE):
        entry = rank_entries[r]
        hmidx_file = entry.get("hmidx_file")
        hmidx_sha = entry.get("hmidx_sha256")
        if not hmidx_file or not hmidx_sha:
            raise ShardError(f"rank {r} top manifest missing .hmidx entry")
        hpath = output_dir / hmidx_file
        if not hpath.is_file():
            raise ShardError(f"missing .hmidx file {hpath.name}")
        hdata = hpath.read_bytes()
        if hashlib.sha256(hdata).hexdigest() != hmidx_sha:
            raise ShardError(f"rank {r} .hmidx SHA-256 mismatch")
        verify_hmidx(spec, r, hdata, plan, rank_manifests[r], rank_manifest_hashes[r])

    # Verify source files match recorded sizes and SHA-256.
    recorded_sources = {e["name"]: e for e in top.get("source_files", [])}
    if set(recorded_sources) != set(ckpt.source_files):
        raise ShardError("manifest source file list differs from checkpoint")
    for name, info in ckpt.source_files.items():
        rec = recorded_sources[name]
        if int(rec["size"]) != int(info["size"]):
            raise ShardError(f"source file size mismatch: {name}")
        if sha256_file(ckpt.model_dir / name) != rec["sha256"]:
            raise ShardError(f"source file SHA-256 mismatch: {name}")

    # Verify section files sizes and full-file SHA-256.
    section_files: dict[tuple[int, str], Path] = {}
    for r in range(WORLD_SIZE):
        sections = rank_manifests[r].get("sections")
        if not isinstance(sections, dict):
            raise ShardError(f"rank {r} manifest missing sections")
        expected_sections = {tp.section for tp in plan.tensors.values()}
        if set(sections) != expected_sections:
            raise ShardError(f"rank {r} section set mismatch")
        for section, info in sections.items():
            path = output_dir / info["file"]
            if not path.is_file():
                raise ShardError(f"missing section file {path}")
            if path.stat().st_size != int(info["size"]):
                raise ShardError(f"section size mismatch: {path.name}")
            if sha256_file(path) != info["sha256"]:
                raise ShardError(f"section file SHA-256 mismatch: {path.name}")
            section_files[(r, section)] = path

    # Validate tensor entry sets/shapes/slices against regenerated plan.
    rank_tensor_maps: list[dict[str, dict]] = []
    for r in range(WORLD_SIZE):
        entries = rank_manifests[r].get("tensors")
        if not isinstance(entries, list):
            raise ShardError(f"rank {r} manifest missing tensors list")
        tmap = {}
        for entry in entries:
            name = entry.get("name")
            if name in tmap:
                raise ShardError(f"rank {r} duplicate tensor {name}")
            if name not in plan.tensors:
                raise ShardError(f"rank {r} manifest has unexpected tensor {name}")
            tmap[name] = entry
        if set(tmap) != set(plan.tensors):
            missing = sorted(set(plan.tensors) - set(tmap))
            raise ShardError(f"rank {r} manifest missing tensors: {missing[:3]}")
        rank_tensor_maps.append(tmap)

    # Open section files for reconstruction reads.
    fds: dict[Path, int] = {}

    def pread_path(path: Path, length: int, offset: int) -> bytes:
        fd = fds.get(path)
        if fd is None:
            fd = os.open(path, os.O_RDONLY)
            fds[path] = fd
        chunks = []
        remaining = length
        pos = offset
        while remaining > 0:
            part = os.pread(fd, min(remaining, 64 * 1024 * 1024), pos)
            if not part:
                raise ShardError(f"unexpected EOF reading {path.name} at {pos}")
            chunks.append(part)
            remaining -= len(part)
            pos += len(part)
        return b"".join(chunks) if len(chunks) != 1 else chunks[0]

    try:
        verified_tensors = 0
        for name in sorted(plan.tensors, key=lambda s: s.encode("ascii")):
            tp = plan.tensors[name]
            meta = ckpt.tensors[name]
            itemsize = DTYPE_BYTES[tp.dtype]
            src_direct = _sha256_direct_tensor(ckpt, meta)
            src_manifest = set()
            entries = []
            for r in range(WORLD_SIZE):
                entry = rank_tensor_maps[r][name]
                entries.append(entry)
                if entry.get("dtype") != tp.dtype:
                    raise ShardError(f"{name}: rank {r} dtype mismatch in manifest")
                if tuple(entry.get("stored_shape", [])) != tp.stored_shape:
                    raise ShardError(f"{name}: rank {r} stored_shape mismatch")
                if tuple(entry.get("logical_shape", [])) != tp.logical_shape:
                    raise ShardError(f"{name}: rank {r} logical_shape mismatch")
                if bool(entry.get("replicated")) != tp.replicated:
                    raise ShardError(f"{name}: rank {r} replicated flag mismatch")
                if entry.get("axis") != tp.axis:
                    raise ShardError(f"{name}: rank {r} axis mismatch")
                if tuple(entry.get("local_shape", [])) != tp.local_shapes[r]:
                    raise ShardError(f"{name}: rank {r} local_shape mismatch")
                if entry.get("section") != tp.section:
                    raise ShardError(f"{name}: rank {r} section mismatch")
                if entry.get("scale_partner") != tp.scale_partner:
                    raise ShardError(f"{name}: rank {r} scale_partner mismatch")
                src_manifest.add(entry["source"]["sha256"])
                expected_slices = tp.per_rank_slices[r]
                got_slices = entry.get("slices", [])
                if len(got_slices) != len(expected_slices):
                    raise ShardError(f"{name}: rank {r} slice count mismatch")
                for sl, gs in zip(expected_slices, got_slices):
                    if (
                        gs.get("axis") != sl.axis
                        or int(gs.get("origin")) != sl.origin
                        or int(gs.get("extent")) != sl.extent
                        or int(gs.get("local_origin")) != sl.local_origin
                        or int(gs.get("local_extent")) != sl.local_extent
                    ):
                        raise ShardError(f"{name}: rank {r} slice metadata mismatch")
                if int(entry["source"]["length"]) != tp.source_length:
                    raise ShardError(f"{name}: rank {r} source length mismatch")
                dest = entry.get("destination", {})
                if int(dest.get("length", -1)) != tp.local_lengths[r]:
                    raise ShardError(f"{name}: rank {r} destination length mismatch")
                storage = dest.get("storage", "raw")
                if storage not in ("raw", "ue8m0_2bit", "zipserv3b_bf16", "mode_a_attn"):
                    raise ShardError(f"{name}: rank {r} unknown storage mode {storage}")
                stored_len = int(dest.get("stored_length", dest.get("length", -1)))
                if stored_len <= 0:
                    raise ShardError(f"{name}: rank {r} invalid stored length")
                if stored_len > int(dest.get("length", -1)):
                    raise ShardError(f"{name}: rank {r} packed storage grew tensor")
                if not isinstance(dest.get("stored_sha256"), str):
                    raise ShardError(f"{name}: rank {r} missing stored_sha256")
            if src_manifest != {src_direct}:
                raise ShardError(f"{name}: manifest source SHA-256 mismatch vs checkpoint")

            # Read actual shard bytes, recompute slice/local hashes, and reconstruct source order.
            local_hashes = [hashlib.sha256() for _ in range(WORLD_SIZE)]
            slice_hashes = [
                [hashlib.sha256() for _ in range(len(tp.per_rank_slices[r]))]
                for r in range(WORLD_SIZE)
            ]
            reconstructed_hash = hashlib.sha256()
            dest_offsets = [int(rank_tensor_maps[r][name]["destination"]["offset"]) for r in range(WORLD_SIZE)]

            def section_path(rank: int) -> Path:
                return section_files[(rank, tp.section)]

            packed_any = any(
                entries[r]["destination"].get("storage", "raw") != "raw"
                for r in range(WORLD_SIZE)
            )
            if packed_any:
                local_blobs = []
                for r in range(WORLD_SIZE):
                    dest = entries[r]["destination"]
                    mode = dest.get("storage", "raw")
                    stored_len = int(dest.get("stored_length", dest.get("length", -1)))
                    raw_blob = pread_path(section_path(r), stored_len, dest_offsets[r])
                    decoded = _decode_packed_shard(mode, raw_blob)
                    if len(decoded) != tp.local_lengths[r]:
                        raise ShardError(
                            f"{name}: rank {r} decoded packed length mismatch")
                    if hashlib.sha256(decoded).hexdigest() != dest["sha256"]:
                        raise ShardError(
                            f"{name}: rank {r} decoded destination SHA-256 mismatch")
                    local_blobs.append(decoded)
                for r in range(WORLD_SIZE):
                    entry = entries[r]
                    for idx, gs in enumerate(entry["slices"]):
                        expected_slice = tp.per_rank_slices[r][idx]
                        got = _slice_hash_local(
                            local_blobs[r], tp, r, expected_slice, itemsize)
                        if got != gs["source_slice_sha256"]:
                            raise ShardError(
                                f"{name}: rank {r} slice {idx} SHA-256 mismatch")
                recon = hashlib.sha256()
                _reconstruct_hash_local(recon, local_blobs, tp, itemsize)
                if recon.hexdigest() != src_direct:
                    raise ShardError(
                        f"{name}: reconstructed SHA-256 != source safetensors")
                verified_tensors += 1
                if verbose and verified_tensors % 5000 == 0:
                    print(
                        f"  verified {verified_tensors}/{len(plan.tensors)} tensors",
                        file=sys.stderr)
                continue

            if tp.axis == "full":
                for r in range(WORLD_SIZE):
                    path = section_path(r)
                    pos = 0
                    while pos < tp.local_lengths[r]:
                        n = min(READ_CHUNK_BYTES, tp.local_lengths[r] - pos)
                        chunk = pread_path(path, n, dest_offsets[r] + pos)
                        local_hashes[r].update(chunk)
                        if r == 0:
                            reconstructed_hash.update(chunk)
                        pos += n
                    slice_hashes[r][0] = local_hashes[r]
                if reconstructed_hash.hexdigest() != src_direct:
                    raise ShardError(f"{name}: reconstructed source SHA-256 mismatch")

            elif tp.axis == "flat":
                global_slices = []
                for r in range(WORLD_SIZE):
                    for idx, sl in enumerate(tp.per_rank_slices[r]):
                        global_slices.append((sl.origin, r, idx, sl))
                global_slices.sort(key=lambda x: x[0])
                for origin, r, idx, sl in global_slices:
                    byte_origin = origin * itemsize
                    byte_len = sl.extent * itemsize
                    local_byte_origin = sl.local_origin * itemsize
                    data = pread_path(
                        section_path(r), byte_len, dest_offsets[r] + local_byte_origin
                    )
                    local_hashes[r].update(data)
                    slice_hashes[r][idx].update(data)
                    reconstructed_hash.update(data)

            elif tp.axis == "row":
                rows = tp.stored_shape[0]
                cols = tp.stored_shape[1] if len(tp.stored_shape) == 2 else 1
                row_bytes = cols * itemsize
                global_slices = []
                for r in range(WORLD_SIZE):
                    for idx, sl in enumerate(tp.per_rank_slices[r]):
                        global_slices.append((sl.origin, r, idx, sl))
                global_slices.sort(key=lambda x: x[0])
                for origin, r, idx, sl in global_slices:
                    local_byte_origin = sl.local_origin * row_bytes
                    byte_len = sl.extent * row_bytes
                    pos = 0
                    while pos < byte_len:
                        n = min(READ_CHUNK_BYTES, byte_len - pos)
                        data = pread_path(
                            section_path(r), n, dest_offsets[r] + local_byte_origin + pos
                        )
                        local_hashes[r].update(data)
                        slice_hashes[r][idx].update(data)
                        reconstructed_hash.update(data)
                        pos += n

            elif tp.axis == "col":
                rows, cols = tp.stored_shape
                local_row_bytes = [
                    _prod(tp.local_shapes[r][1:]) * itemsize for r in range(WORLD_SIZE)
                ]
                segments = []
                for r in range(WORLD_SIZE):
                    for idx, sl in enumerate(tp.per_rank_slices[r]):
                        segments.append(
                            (
                                sl.origin * itemsize,
                                r,
                                idx,
                                sl.local_origin * itemsize,
                                sl.extent * itemsize,
                            )
                        )
                segments.sort(key=lambda s: s[0])
                row_size_bound = max(cols * itemsize, max(local_row_bytes))
                block_rows = max(1, min(rows, max(1, (4 * 1024 * 1024) // row_size_bound)))
                for row_start in range(0, rows, block_rows):
                    n_rows = min(block_rows, rows - row_start)
                    local_blocks = []
                    for r in range(WORLD_SIZE):
                        block = pread_path(
                            section_path(r),
                            n_rows * local_row_bytes[r],
                            dest_offsets[r] + row_start * local_row_bytes[r],
                        )
                        local_blocks.append(memoryview(block))
                        local_hashes[r].update(block)
                    for j in range(n_rows):
                        for src_col_byte, r, idx, dst_col_byte, nbytes in segments:
                            seg = local_blocks[r][
                                j * local_row_bytes[r] + dst_col_byte :
                                j * local_row_bytes[r] + dst_col_byte + nbytes
                            ]
                            slice_hashes[r][idx].update(seg)
                            reconstructed_hash.update(seg)
            else:
                raise ShardError(f"{name}: unknown axis {tp.axis}")

            if reconstructed_hash.hexdigest() != src_direct:
                raise ShardError(f"{name}: reconstructed SHA-256 != source safetensors")
            for r in range(WORLD_SIZE):
                entry = entries[r]
                if local_hashes[r].hexdigest() != entry["destination"]["sha256"]:
                    raise ShardError(f"{name}: rank {r} destination SHA-256 mismatch")
                for idx, gs in enumerate(entry["slices"]):
                    if slice_hashes[r][idx].hexdigest() != gs["source_slice_sha256"]:
                        raise ShardError(f"{name}: rank {r} slice {idx} SHA-256 mismatch")
            if tp.replicated:
                if len({local_hashes[r].hexdigest() for r in range(WORLD_SIZE)}) != 1:
                    raise ShardError(f"{name}: replicated rank copies differ")
            verified_tensors += 1
            if verbose and verified_tensors % 5000 == 0:
                print(f"  verified {verified_tensors}/{len(plan.tensors)} tensors", file=sys.stderr)
    finally:
        for fd in fds.values():
            os.close(fd)

    # Verify Engram packed files and reconstruct both source tables.
    verified_engram_layers = 0
    for layer in plan.engram_layers:
        for r in range(WORLD_SIZE):
            rmanifest = rank_manifests[r]
            matches = [e for e in rmanifest.get("engram_layers", []) if e.get("layer") == layer.layer_id]
            if len(matches) != 1:
                raise ShardError(f"rank {r} manifest missing Engram layer {layer.layer_id}")
            entry = matches[0]
            rank_plan = layer.rank_plans[r]
            if entry.get("local_rows") != str(rank_plan.local_rows) or entry.get("blocks") != str(rank_plan.blocks):
                raise ShardError(f"Engram layer {layer.layer_id} rank {r} row/block metadata mismatch")
            if entry.get("file_size") != str(rank_plan.file_size):
                raise ShardError(f"Engram layer {layer.layer_id} rank {r} file size mismatch")
            if len(entry.get("columns", [])) != len(rank_plan.columns):
                raise ShardError(f"Engram layer {layer.layer_id} rank {r} column count mismatch")
            for cp, ce in zip(rank_plan.columns, entry["columns"]):
                if (
                    ce.get("col") != cp.col
                    or int(ce.get("prime")) != cp.prime
                    or int(ce.get("global_row_start")) != cp.offset
                    or int(ce.get("global_row_count")) != cp.prime
                    or int(ce.get("local_row_start")) != cp.local_row_start
                    or int(ce.get("local_row_count")) != cp.prime
                ):
                    raise ShardError(f"Engram layer {layer.layer_id} rank {r} column metadata mismatch")
            path = output_dir / entry["file"]
            if not path.is_file():
                raise ShardError(f"missing Engram file {path}")
            if path.stat().st_size != rank_plan.file_size:
                raise ShardError(f"Engram file size mismatch: {path.name}")
            actual_sha = sha256_file(path)
            if actual_sha != entry.get("file_sha256"):
                raise ShardError(f"Engram file SHA-256 mismatch: {path.name}")

        # Reconstruct weight and scale in global row order from the packed files.
        recon_weight = hashlib.sha256()
        recon_scale = hashlib.sha256()
        packed_weight_hashes = [hashlib.sha256() for _ in range(WORLD_SIZE)]
        packed_scale_hashes = [hashlib.sha256() for _ in range(WORLD_SIZE)]
        engram_entries: dict[int, dict] = {}
        engram_fds: dict[int, int] = {}
        try:
            for r in range(WORLD_SIZE):
                engram_entries[r] = [
                    e for e in rank_manifests[r]["engram_layers"] if e["layer"] == layer.layer_id
                ][0]
            for cp in layer.columns:
                owner = cp.owner
                rank_plan = layer.rank_plans[owner]
                owner_col = next(c for c in rank_plan.columns if c.col == cp.col)
                first_row = owner_col.local_row_start
                row_count = owner_col.prime
                manifest_entry = engram_entries[owner]
                file_path = output_dir / manifest_entry["file"]
                fd = engram_fds.get(owner)
                if fd is None:
                    fd = os.open(file_path, os.O_RDONLY)
                    engram_fds[owner] = fd
                bucket_weight = hashlib.sha256()
                bucket_scale = hashlib.sha256()
                row = 0
                while row < row_count:
                    local_row = first_row + row
                    block = local_row // ENGRAM_ROWS_PER_BLOCK
                    slot = local_row % ENGRAM_ROWS_PER_BLOCK
                    rows_first = ENGRAM_ROWS_PER_BLOCK - slot
                    need_rows = row_count - row
                    blocks_needed = 1 + max(0, need_rows - rows_first + ENGRAM_ROWS_PER_BLOCK - 1) // ENGRAM_ROWS_PER_BLOCK
                    batch_blocks = min(blocks_needed, 64)
                    block_bytes = os.pread(
                        fd, batch_blocks * ENGRAM_BLOCK_BYTES, block * ENGRAM_BLOCK_BYTES
                    )
                    if len(block_bytes) != batch_blocks * ENGRAM_BLOCK_BYTES:
                        raise ShardError(f"short read in {file_path.name}")
                    rows_this_batch = min(
                        need_rows,
                        rows_first + (batch_blocks - 1) * ENGRAM_ROWS_PER_BLOCK,
                    )
                    for k in range(rows_this_batch):
                        idx = slot + k
                        blk = idx // ENGRAM_ROWS_PER_BLOCK
                        sl = idx % ENGRAM_ROWS_PER_BLOCK
                        base = blk * ENGRAM_BLOCK_BYTES + sl * ENGRAM_ROW_SLOT_BYTES
                        w = block_bytes[base : base + ENGRAM_WEIGHT_BYTES]
                        s = block_bytes[base + ENGRAM_WEIGHT_BYTES : base + ENGRAM_WEIGHT_BYTES + ENGRAM_SCALE_BYTES]
                        pad = block_bytes[base + ENGRAM_WEIGHT_BYTES + ENGRAM_SCALE_BYTES : base + ENGRAM_ROW_SLOT_BYTES]
                        if pad != b"\x00" * ENGRAM_SLOT_PAD_BYTES:
                            raise ShardError(f"non-zero Engram slot pad in {file_path.name}")
                        bucket_weight.update(w)
                        bucket_scale.update(s)
                        recon_weight.update(w)
                        recon_scale.update(s)
                        packed_weight_hashes[owner].update(w)
                        packed_scale_hashes[owner].update(s)
                    row += rows_this_batch
                col_entry = None
                for ce in manifest_entry["columns"]:
                    if ce["col"] == cp.col:
                        col_entry = ce
                        break
                if col_entry is None:
                    raise ShardError("Engram column entry missing")
                if bucket_weight.hexdigest() != col_entry.get("source_weight_sha256"):
                    raise ShardError(
                        f"Engram layer {layer.layer_id} column {cp.col} weight SHA-256 mismatch"
                    )
                if bucket_scale.hexdigest() != col_entry.get("source_scale_sha256"):
                    raise ShardError(
                        f"Engram layer {layer.layer_id} column {cp.col} scale SHA-256 mismatch"
                    )
        finally:
            for fd in engram_fds.values():
                os.close(fd)

        for r in range(WORLD_SIZE):
            if packed_weight_hashes[r].hexdigest() != engram_entries[r].get("packed_weight_sha256"):
                raise ShardError(f"Engram layer {layer.layer_id} rank {r} packed weight SHA-256 mismatch")
            if packed_scale_hashes[r].hexdigest() != engram_entries[r].get("packed_scale_sha256"):
                raise ShardError(f"Engram layer {layer.layer_id} rank {r} packed scale SHA-256 mismatch")
        src_weight_sha = _sha256_direct_tensor(ckpt, layer.weight_meta)
        src_scale_sha = _sha256_direct_tensor(ckpt, layer.scale_meta)
        if recon_weight.hexdigest() != src_weight_sha:
            raise ShardError(f"Engram layer {layer.layer_id} weight reconstruction mismatch")
        if recon_scale.hexdigest() != src_scale_sha:
            raise ShardError(f"Engram layer {layer.layer_id} scale reconstruction mismatch")
        verified_engram_layers += 1

    return {
        "verified": True,
        "model": spec.model_id,
        "mode": spec.mode,
        "tensors": verified_tensors,
        "engram_layers": verified_engram_layers,
    }


def _read_stored(reader: FileReader, filename: str, entry: dict) -> bytes:
    dest = entry["destination"]
    data = reader.pread(filename, int(dest["stored_length"]), int(dest["offset"]))
    if hashlib.sha256(data).hexdigest() != dest["stored_sha256"]:
        raise ShardError(f"{entry['name']}: stored SHA-256 mismatch")
    if dest["storage"] == "zipserv3b_bf16":
        raw = unpack_zipserv3b_bf16(data)
        if len(raw) != int(dest["length"]) or hashlib.sha256(raw).hexdigest() != dest["sha256"]:
            raise ShardError(f"{entry['name']}: ZipServ SHA-256 mismatch")
    elif dest["storage"] == "ue8m0_2bit":
        raw = unpack_ue8m0_2bit(data)
        if len(raw) != int(dest["length"]) or hashlib.sha256(raw).hexdigest() != dest["sha256"]:
            raise ShardError(f"{entry['name']}: HMU2 SHA-256 mismatch")
    return data


def _repack_tensor(path: Path, entry: dict):
    with FileReader(path.parent) as reader:
        raw = _read_stored(reader, path.name, entry)
    return _verified_zip3(entry["name"], raw, entry["destination"]["sha256"])


def _repack_hmu2_tensor(path: Path, entry: dict):
    with FileReader(path.parent) as reader:
        raw = _read_stored(reader, path.name, entry)
    digest = entry["destination"]["sha256"]
    if hashlib.sha256(raw).hexdigest() != digest:
        raise ShardError(f"{entry['name']}: raw SHA-256 mismatch")
    return _verified_hmu2(entry["name"], raw, digest)


def _repack_packed_tensor(path: Path, entry: dict, kind: str):
    if kind == "zip3":
        return _repack_tensor(path, entry)
    return _repack_hmu2_tensor(path, entry)


def _repack_section(
    source: Path,
    output: Path,
    manifest: dict,
    section: str,
    pool,
    jobs: int,
    pack_zip3: bool = True,
    pack_hmu2: bool = False,
):
    info = manifest["sections"][section]
    filename = f"rank{manifest['rank']}.{section}.bin"
    path = source / filename
    if (section not in HMIDX_SECTION_CODES or info["file"] != filename
            or path.stat().st_size != int(info["size"])):
        raise ShardError(f"invalid section file or size: {section}")
    entries = [e for e in manifest["tensors"] if e["section"] == section]
    entries.sort(key=lambda e: int(e["destination"]["offset"]))
    candidates = set()
    end = 0
    for entry in entries:
        name, dest = entry["name"], entry["destination"]
        # Older manifests only record logical length and the raw digest.
        mode = dest.setdefault("storage", "raw")
        offset, length = int(dest["offset"]), int(dest["length"])
        stored = int(dest.setdefault("stored_length", dest["length"]))
        if mode == "raw":
            dest.setdefault("stored_sha256", dest["sha256"])
            if stored != length or dest["stored_sha256"] != dest["sha256"]:
                raise ShardError(f"{name}: inconsistent raw length or SHA-256")
        if (mode not in HMIDX_STORAGE_CODES or dest["section"] != section
                or offset < end or not 0 < stored <= length
                or any(dim <= 0 for dim in entry["local_shape"])
                or offset + stored > int(info["size"])
                or _prod(entry["local_shape"]) * DTYPE_BYTES[entry["dtype"]] != length):
            raise ShardError(f"{name}: invalid tensor layout")
        end = offset + stored
        if mode == "raw":
            if pack_hmu2 and entry["dtype"] == "F8_E8M0":
                candidates.add(name)
            elif pack_zip3 and _zip3_eligible(
                name, entry["dtype"], entry["local_shape"], section
            ):
                candidates.add(name)

    tasks = (
        (path, e, "hmu2" if e["dtype"] == "F8_E8M0" else "zip3")
        for e in entries if e["name"] in candidates
    )
    packed = _ordered_jobs(pool, jobs, _repack_packed_tensor, tasks)
    writer = HashWriter(output / filename, output / f".{filename}.tmp")
    try:
        with FileReader(source) as reader:
            for entry in entries:
                dest = entry["destination"]
                if entry["name"] in candidates:
                    mode, data = next(packed)
                    dest.update(storage=mode, stored_length=str(len(data)),
                                stored_sha256=hashlib.sha256(data).hexdigest())
                else:
                    data = _read_stored(reader, filename, entry)
                writer.pad_to_alignment(16)
                dest["offset"] = str(writer.size)
                writer.write(data)
        info.update(size=str(writer.size), sha256=writer.finish())
    except BaseException:
        writer.abort()
        raise


def _copy_engram(source: Path, stage: Path, rank: int, layer: dict) -> None:
    name = f"rank{rank}.engram.layer{int(layer['layer'])}.bin"
    if layer["file"] != name:
        raise ShardError("invalid Engram filename")
    with (source / name).open("rb") as src, (stage / name).open("xb") as dst:
        digest = hashlib.sha256()
        while chunk := src.read(READ_CHUNK_BYTES):
            digest.update(chunk)
            dst.write(chunk)
        if dst.tell() != int(layer["file_size"]) or digest.hexdigest() != layer["file_sha256"]:
            raise ShardError(f"{name}: size or SHA-256 mismatch")


def _repack_layout(manifest: dict) -> None:
    manifest.update(alignment_bytes=16, manifest_version=MANIFEST_VERSION)
    if manifest["mode"] == "dfly2":
        # DFly2 has no Engram columns, so the legacy ownership rule is immaterial.
        manifest.update(layout=LAYOUT_ID, engram_layout=engram_layout_json(real_dfly2_spec()))
    elif manifest["mode"] == "dspine2":
        manifest.update(layout=LAYOUT_ID, engram_layout=engram_layout_json(real_dspine2_spec()))
    elif manifest["layout"] != LAYOUT_ID and manifest.get("engram_layers"):
        print("warning: legacy Engram ownership preserved. The current HMIDX loader "
              "assumes V2 column ownership. Re-shard from the checkpoint before deployment.",
              file=sys.stderr)


def _repack(
    source: Path,
    output: Path,
    ranks: Sequence[int],
    jobs: int,
    pack_zip3: bool,
    pack_hmu2: bool,
) -> list[dict]:
    if jobs < 1:
        raise ShardError("--jobs must be positive")
    if not pack_zip3 and not pack_hmu2:
        raise ShardError("select at least one repack codec")
    if source.resolve() == output.resolve():
        raise ShardError("--out-dir must differ from --in-dir")
    if not ranks or len(set(ranks)) != len(ranks) or any(r not in range(WORLD_SIZE) for r in ranks):
        raise ShardError("--ranks must be a comma-separated subset of 0,1,2")
    output.mkdir(parents=True, exist_ok=True)
    pool = ProcessPoolExecutor(jobs) if jobs > 1 else None
    results = []
    try:
        with tempfile.TemporaryDirectory(dir=output) as td:
            stage = Path(td)
            for suffix in ("", ".dfly", ".dspine2"):
                paths = [source / f"rank{r}{suffix}.manifest.json" for r in ranks]
                if not any(p.exists() for p in paths):
                    continue
                if not all(p.is_file() for p in paths):
                    raise ShardError("missing requested rank manifest")
                top_path = source / f"halomesh_manifest{suffix}.json"
                top = json.loads(top_path.read_bytes()) if top_path.exists() else None
                rank_entries = []
                for rank, path in zip(ranks, paths):
                    raw = path.read_bytes()
                    manifest = json.loads(raw)
                    if (manifest["rank"] != rank or manifest["world_size"] != WORLD_SIZE
                            or not manifest["sections"] or manifest["manifest_version"] not in (1, 2)
                            or manifest["mode"] not in ("target", "dfly2", "dspine2")
                            or (suffix == ".dfly" and manifest["mode"] != "dfly2")
                            or (suffix == ".dspine2" and manifest["mode"] != "dspine2")):
                        raise ShardError(f"invalid manifest header: {path.name}")
                    if top is not None:
                        records = [e for e in top["rank_manifests"] if e["rank"] == rank]
                        if len(records) != 1 or records[0]["sha256"] != hashlib.sha256(raw).hexdigest():
                            raise ShardError(f"{path.name}: manifest SHA-256 mismatch")
                    _repack_layout(manifest)
                    for section in manifest["sections"]:
                        if (stage / f"rank{rank}.{section}.bin").exists():
                            raise ShardError(f"duplicate section for rank {rank}: {section}")
                        _repack_section(
                            source, stage, manifest, section, pool, jobs,
                            pack_zip3=pack_zip3, pack_hmu2=pack_hmu2,
                        )
                    for layer in manifest.get("engram_layers", []):
                        _copy_engram(source, stage, rank, layer)
                    out_suffix = ".dfly" if manifest["mode"] == "dfly2" else (".dspine2" if manifest["mode"] == "dspine2" else suffix)
                    rank_entries.append(_write_rank_index(stage, manifest, out_suffix))
                results.extend(rank_entries)
                if top is not None:
                    _repack_layout(top)
                    top["rank_manifests"] = rank_entries
                    _write_metadata(stage / f"halomesh_manifest{out_suffix}.json", _json_payload(top))
            if not results:
                raise ShardError("no rank manifests found")
            for path in stage.iterdir():
                os.replace(path, output / path.name)
    finally:
        if pool is not None:
            pool.shutdown(cancel_futures=True)
    return results


def repack_zip3(source: Path, output: Path, ranks: Sequence[int], jobs: int) -> list[dict]:
    return _repack(source, output, ranks, jobs, pack_zip3=True, pack_hmu2=False)


def repack_hmu2(source: Path, output: Path, ranks: Sequence[int], jobs: int) -> list[dict]:
    return _repack(source, output, ranks, jobs, pack_zip3=False, pack_hmu2=True)


def repack_packed(
    source: Path,
    output: Path,
    ranks: Sequence[int],
    jobs: int,
    pack_zip3: bool,
    pack_hmu2: bool,
) -> list[dict]:
    return _repack(source, output, ranks, jobs, pack_zip3=pack_zip3, pack_hmu2=pack_hmu2)


def _cli(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="HaloMesh lossless 3-node sharder")
    parser.add_argument("--model-dir", help="downloaded HF model directory")
    parser.add_argument("--output-dir", help="destination directory for shards and manifests")
    parser.add_argument("--repack-zip3", action="store_true", help="repack existing rank manifests and sections")
    parser.add_argument("--repack-hmu2", action="store_true", help="repack F8_E8M0 scales with lossless HMU2")
    parser.add_argument("--in-dir", type=Path, help="existing shards for --repack-zip3/--repack-hmu2")
    parser.add_argument("--out-dir", type=Path, help="new directory for repacked shards")
    parser.add_argument("--ranks", help="comma-separated ranks to repack (default 0,1,2)")
    parser.add_argument("--dfly2", action="store_true", help="DFly2-B6 drafter sharding mode")
    parser.add_argument("--dspine2", action="store_true", help="DSpine2-B8 drafter sharding mode")
    parser.add_argument("--dry-run", action="store_true", help="header-only plan, writes nothing")
    parser.add_argument("--verify", action="store_true", help="verify existing shards against source")
    packing = parser.add_mutually_exclusive_group()
    parser.add_argument("--jobs", type=int, default=1, help="parallel packed-tensor workers")
    packing.add_argument(
        "--pack-bitexact",
        action="store_true",
        help="enable bit-exact lossless packing (UE8M0 2-bit, ZipServ-3b, Mode A attention)",
    )
    parser.add_argument("--pack-zip3", action="store_true", help="pack only BF16 linear weights with lossless HMZ3")
    parser.add_argument("--pack-hmu2", action="store_true", help="pack only F8_E8M0 scale tensors with lossless HMU2")
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(argv)

    if args.jobs < 1:
        parser.error("--jobs must be positive")
    if args.dfly2 and args.dspine2:
        parser.error("--dfly2 and --dspine2 cannot be combined")
    if args.pack_bitexact and (args.pack_zip3 or args.pack_hmu2):
        parser.error("--pack-bitexact cannot be combined with --pack-zip3 or --pack-hmu2")
    try:
        if args.repack_zip3 or args.repack_hmu2:
            if not args.in_dir or not args.out_dir:
                parser.error("--repack-zip3/--repack-hmu2 requires --in-dir and --out-dir")
            if any((args.verify, args.dry_run, args.model_dir, args.output_dir,
                    args.dfly2, args.dspine2, args.pack_bitexact)):
                parser.error("--repack-zip3/--repack-hmu2 cannot be combined with checkpoint options")
            ranks = sorted(int(r) for r in (args.ranks or "0,1,2").split(","))
            zip3 = args.repack_zip3 or args.pack_zip3
            hmu2 = args.repack_hmu2 or args.pack_hmu2
            print(json.dumps(
                repack_packed(args.in_dir, args.out_dir, ranks, args.jobs, zip3, hmu2),
                indent=2,
            ))
            return 0
        if not args.model_dir or args.ranks or args.in_dir or args.out_dir:
            parser.error(
                "use --model-dir for sharding, or --repack-zip3/--repack-hmu2 for existing shards"
            )
        spec = (
            real_dspine2_spec()
            if args.dspine2
            else (real_dfly2_spec() if args.dfly2 else real_target_spec())
        )
        ckpt = Checkpoint(Path(args.model_dir))
        if args.dry_run:
            plan = build_plan(spec, ckpt)
            print(json.dumps(summarize_plan(plan), indent=2, sort_keys=True))
            return 0
        if not args.output_dir:
            raise ShardError("--output-dir is required unless --dry-run is used")
        output_dir = Path(args.output_dir)
        if args.verify:
            result = verify_shards(spec, ckpt, output_dir, verbose=not args.quiet)
            print(json.dumps(result, indent=2, sort_keys=True))
            return 0
        plan = build_plan(spec, ckpt)
        shard_checkpoint(
            spec, ckpt, plan, output_dir, verbose=not args.quiet,
            pack_bitexact=args.pack_bitexact, pack_zip3=args.pack_zip3,
            pack_hmu2=args.pack_hmu2, jobs=args.jobs)
        print(json.dumps(summarize_plan(plan), indent=2, sort_keys=True))
        return 0
    except (ShardError, OSError, ValueError, KeyError, TypeError, struct.error) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(_cli())
