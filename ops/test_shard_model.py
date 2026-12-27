#!/usr/bin/env python3
"""Tests for ops/shard_model.py (pure stdlib, synthetic round-trips + live dry-run)."""

from __future__ import annotations

from dataclasses import replace
import contextlib
import hashlib
import io
import json
import math
import os
import struct
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Callable

OPS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(OPS_DIR))

import shard_model as sm  # noqa: E402

_DFLY2_ENV = os.environ.get("HALOMESH_TEST_DFLY2_DIR", "")
_DSPINE2_ENV = os.environ.get("HALOMESH_TEST_DSPINE2_DIR", "")
_TARGET_ENV = os.environ.get("HALOMESH_TEST_TARGET_DIR", "")
REAL_DFLY2_DIR = Path(_DFLY2_ENV) if _DFLY2_ENV else None
REAL_DSPINE2_DIR = Path(_DSPINE2_ENV) if _DSPINE2_ENV else None
REAL_TARGET_DIR = Path(_TARGET_ENV) if _TARGET_ENV else None


def deterministic_bytes(name: str, length: int, salt: bytes = b"") -> bytes:
    """Fast deterministic bytes, non-trivial per tensor name."""
    seed = hashlib.sha256(salt + name.encode("utf-8")).digest()
    block = seed * (length // len(seed) + 1)
    if len(block) < length:
        block += seed
    return block[:length]


def write_safetensors_set(
    root: Path,
    tensors: dict[str, tuple[str, tuple[int, ...]]],
    shard_count: int = 3,
    salt: bytes = b"",
    data_fn: Callable[[str, int, str], bytes] | None = None,
) -> Path:
    root.mkdir(parents=True, exist_ok=True)
    names = sorted(tensors)
    shards: list[list[str]] = [[] for _ in range(shard_count)]
    for idx, name in enumerate(names):
        shards[idx % shard_count].append(name)
    weight_map: dict[str, str] = {}
    for sidx, shard_names in enumerate(shards):
        if not shard_names:
            continue
        filename = f"model-{sidx + 1:05d}-of-{shard_count:05d}.safetensors"
        header: dict[str, object] = {}
        payload = bytearray()
        for name in shard_names:
            dtype, shape = tensors[name]
            length = 1
            for d in shape:
                length *= d
            length *= sm.DTYPE_BYTES[dtype]
            if data_fn is not None:
                data = data_fn(name, length, dtype)
            else:
                data = deterministic_bytes(name, length, salt)
            header[name] = {
                "dtype": dtype,
                "shape": list(shape),
                "data_offsets": [len(payload), len(payload) + length],
            }
            payload.extend(data)
            weight_map[name] = filename
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        pad = (-len(header_bytes)) % 8
        header_bytes += b" " * pad
        with (root / filename).open("wb") as fh:
            fh.write(struct.pack("<Q", len(header_bytes)))
            fh.write(header_bytes)
            fh.write(payload)
    (root / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {}, "weight_map": weight_map}, sort_keys=True),
        encoding="utf-8",
    )
    return root


def structured_data(name: str, length: int, dtype: str) -> bytes:
    seed = hashlib.sha256(name.encode("utf-8")).digest()
    if dtype == "BF16":
        n = length // 2
        out = bytearray(length)
        for i in range(n):
            exp = 120 + ((seed[i % 32] + i * 7) % 7)
            mant = (seed[(i * 3) % 32] + i) & 0x7F
            sign = 0x8000 if (seed[(i * 5) % 32] & 1) else 0
            struct.pack_into("<H", out, i * 2, sign | (exp << 7) | mant)
        if n > 10:
            struct.pack_into("<H", out, 10, 0x8001)
        return bytes(out)
    if dtype == "F8_E8M0":
        vals = (120, 121, 122, 123)
        out = bytearray(length)
        for i in range(length):
            if (seed[i % 32] + i) % 97 == 0:
                out[i] = 119
            else:
                out[i] = vals[(seed[i % 32] + i) % 4]
        return bytes(out)
    return deterministic_bytes(name, length)


def decode_u2_like_cpp(packed: bytes) -> bytes:
    """Mirror kernels/runtime/src/loader.cpp unpack_u2 + packed.hpp scale2."""
    if len(packed) < 60:
        raise AssertionError("truncated HMU2")
    (
        magic,
        version,
        n,
        lut,
        reserved,
        words,
        pages_count,
        exc_count,
        vals_count,
    ) = struct.unpack_from("<4sIQII4Q", packed, 0)
    if magic != b"HMU2" or version != 1 or reserved != 0:
        raise AssertionError("bad HMU2 header")
    if words != (n + 15) // 16:
        raise AssertionError("bad HMU2 code count")
    expected_pages = (n + 1023) // 1024
    no_patches = pages_count == 0 and exc_count == 0 and vals_count == 0
    has_patches = pages_count == expected_pages and exc_count > 0 and vals_count > 0
    if not (no_patches or has_patches):
        raise AssertionError("bad HMU2 patch counts")
    pos = sm.UE8M0_HEADER_STRUCT.size
    code_len = words * 4
    pages_len = pages_count * 4
    exc_len = exc_count * 8
    vals_len = vals_count
    if pos + code_len + pages_len + exc_len + vals_len != len(packed):
        raise AssertionError("bad HMU2 length")
    codes = packed[pos : pos + code_len]
    pos += code_len
    pages = struct.unpack_from(f"<{pages_count}I", packed, pos) if pages_count else ()
    pos += pages_len
    exceptions = [
        struct.unpack_from("<II", packed, pos + i * 8) for i in range(exc_count)
    ]
    pos += exc_len
    values = packed[pos : pos + vals_len]
    lut_bytes = struct.pack("<I", lut)
    out = bytearray(n)
    for i in range(n):
        word = struct.unpack_from("<I", codes, (i // 16) * 4)[0]
        code = (word >> (2 * (i % 16))) & 3
        out[i] = lut_bytes[code]
    if has_patches:
        blocks = (n + 31) // 32
        zero_span = min(32, blocks)
        if exc_count < zero_span or any(exceptions[i] != (0, 0) for i in range(zero_span)):
            raise AssertionError("missing HMU2 zero page")
        total_masks = 0
        for page_idx, page_base in enumerate(pages):
            if page_base == 0:
                continue
            if page_idx * 32 >= blocks:
                raise AssertionError("HMU2 page out of range")
            span = min(32, blocks - page_idx * 32)
            if page_base + span > exc_count:
                raise AssertionError("HMU2 page out of range")
            for bi in range(span):
                mask, base = exceptions[page_base + bi]
                if base > vals_count:
                    raise AssertionError("HMU2 base out of range")
                total_masks += mask.bit_count()
                for lane in range(32):
                    bit = 1 << lane
                    if not (mask & bit):
                        continue
                    idx = (page_idx * 32 + bi) * 32 + lane
                    if idx >= n:
                        raise AssertionError("HMU2 mask beyond tensor")
                    vpos = base + (mask & (bit - 1)).bit_count()
                    if vpos + 1 >= vals_count:
                        raise AssertionError("HMU2 value out of range")
                    out[idx] = values[vpos]
        if total_masks != vals_count - 1:
            raise AssertionError("HMU2 mask total mismatch")
    return bytes(out)


def write_safetensors_single(path: Path, tensors: dict[str, tuple[str, tuple[int, ...], bytes]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    header: dict[str, object] = {}
    payload = bytearray()
    for name in sorted(tensors):
        dtype, shape, data = tensors[name]
        header[name] = {
            "dtype": dtype,
            "shape": list(shape),
            "data_offsets": [len(payload), len(payload) + len(data)],
        }
        payload.extend(data)
    header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
    header_bytes += b" " * ((-len(header_bytes)) % 8)
    with path.open("wb") as fh:
        fh.write(struct.pack("<Q", len(header_bytes)))
        fh.write(header_bytes)
        fh.write(payload)


def write_lora_adapter(model_dir: Path, spec: sm.ModelSpec, rank: int = 32) -> None:
    lora_dir = model_dir / "lora"
    lora_dir.mkdir(parents=True, exist_ok=True)
    tensors: dict[str, tuple[str, tuple[int, ...], bytes]] = {}
    modules = (
        ("wq_a", spec.hidden, spec.q_lora),
        ("wkv", spec.hidden, spec.wkv_dim),
        ("wq_b", spec.q_lora, spec.q_out),
        ("wo_b", spec.o_out, spec.hidden),
    )
    for layer in range(spec.text_layers):
        for module, in_dim, out_dim in modules:
            base = f"base_model.model.layers.{layer}.attn.{module}"
            for suffix, shape in (
                (".lora_A.weight", (rank, in_dim)),
                (".lora_B.weight", (out_dim, rank)),
            ):
                count = shape[0] * shape[1]
                seed = hashlib.sha256((base + suffix).encode("utf-8")).digest()
                vals = [
                    0.0005 * ((seed[i % 32] + i * 3) % 19 - 9) for i in range(count)
                ]
                data = struct.pack(f"<{count}f", *vals)
                tensors[base + suffix] = ("F32", shape, data)
    write_safetensors_single(lora_dir / "adapter_model.safetensors", tensors)
    (lora_dir / "adapter_config.json").write_text(
        json.dumps({"r": rank, "lora_alpha": float(rank)}), encoding="utf-8"
    )


def tiny_target_tensors(spec: sm.ModelSpec) -> dict[str, tuple[str, tuple[int, ...]]]:
    t: dict[str, tuple[str, tuple[int, ...]]] = {}
    H = spec.hidden
    V = spec.vocab
    G = spec.o_groups
    Hg = spec.heads_per_group
    grp = spec.group_rows
    q_out = spec.q_out
    o_out = spec.o_out
    inter = spec.moe_inter

    t["embed.weight"] = ("BF16", (V, H))
    t["head.weight"] = ("BF16", (V, H))
    t["norm.weight"] = ("BF16", (H,))
    for name in ("image_start", "image_end", "image_newline"):
        t[name] = ("BF16", (H,))
    t["aligner.w1.bias"] = ("BF16", (H,))
    t["aligner.w1.weight"] = ("BF16", (H, spec.vision_dim * 9))
    t["aligner.w2.bias"] = ("BF16", (H,))
    t["aligner.w2.weight"] = ("BF16", (H, H))
    t["vision.norm.weight"] = ("BF16", (spec.vision_dim,))
    t["vision.patch_embed.proj.bias"] = ("BF16", (spec.vision_dim,))
    t["vision.patch_embed.proj.weight"] = ("BF16", (spec.vision_dim, spec.vision_patch_dim))
    for b in range(spec.vision_blocks):
        p = f"vision.blocks.{b}."
        t[p + "attn.wo.bias"] = ("BF16", (spec.vision_dim,))
        t[p + "attn.wo.weight"] = ("BF16", (spec.vision_dim, spec.vision_dim))
        t[p + "attn.wqkv.bias"] = ("BF16", (3 * spec.vision_dim,))
        t[p + "attn.wqkv.weight"] = ("BF16", (3 * spec.vision_dim, spec.vision_dim))
        t[p + "mlp.w1.weight"] = ("BF16", (spec.vision_mlp_dim, spec.vision_dim))
        t[p + "mlp.w2.weight"] = ("BF16", (spec.vision_dim, spec.vision_mlp_dim // 2))
        t[p + "norm1.weight"] = ("BF16", (spec.vision_dim,))
        t[p + "norm2.weight"] = ("BF16", (spec.vision_dim,))

    def add_attention(prefix: str, text_layer: bool) -> None:
        p = prefix + "attn."
        if text_layer:
            t[p + "wq_b.weight"] = ("BF16", (q_out, spec.q_lora))
            t[p + "wo_a.weight"] = ("F8_E4M3", (o_out, grp))
            t[p + "wo_a.scale"] = ("F8_E8M0", (o_out // 32, grp // 32))
            t[p + "wo_b.weight"] = ("BF16", (H, o_out))
            t[p + "wq_a.weight"] = ("BF16", (spec.q_lora, H))
            t[p + "wkv.weight"] = ("BF16", (spec.wkv_dim, H))
        else:
            t[p + "wq_b.weight"] = ("F8_E4M3", (q_out, spec.q_lora))
            t[p + "wq_b.scale"] = ("F8_E8M0", (q_out // 32, spec.q_lora // 32))
            t[p + "wo_a.weight"] = ("F8_E4M3", (o_out, grp))
            t[p + "wo_a.scale"] = ("F8_E8M0", (o_out // 32, grp // 32))
            t[p + "wo_b.weight"] = ("F8_E4M3", (H, o_out))
            t[p + "wo_b.scale"] = ("F8_E8M0", (H // 32, o_out // 32))
            t[p + "wq_a.weight"] = ("F8_E4M3", (spec.q_lora, H))
            t[p + "wq_a.scale"] = ("F8_E8M0", (spec.q_lora // 32, H // 32))
            t[p + "wkv.weight"] = ("F8_E4M3", (spec.wkv_dim, H))
            t[p + "wkv.scale"] = ("F8_E8M0", (spec.wkv_dim // 32, H // 32))
        t[p + "attn_sink"] = ("F32", (spec.num_heads,))
        t[p + "q_norm.weight"] = ("BF16", (spec.q_lora,))
        t[p + "kv_norm.weight"] = ("BF16", (spec.wkv_dim,))

    def add_ffn(prefix: str, expert_count: int, fp8_shared: bool) -> None:
        p = prefix
        t[p + "ffn_norm.weight"] = ("BF16", (H,))
        t[p + "ffn.gate.weight"] = ("BF16", (expert_count, H))
        t[p + "ffn.gate.bias"] = ("F32", (expert_count,))
        t[p + "ffn.gate.bias_vl"] = ("F32", (expert_count,))
        for w in ("w1", "w3"):
            if fp8_shared:
                t[p + f"ffn.shared_experts.{w}.weight"] = ("F8_E4M3", (inter, H))
                t[p + f"ffn.shared_experts.{w}.scale"] = ("F8_E8M0", (inter // 32, H // 32))
            else:
                t[p + f"ffn.shared_experts.{w}.weight"] = ("BF16", (inter, H))
        if fp8_shared:
            t[p + "ffn.shared_experts.w2.weight"] = ("F8_E4M3", (H, inter))
            t[p + "ffn.shared_experts.w2.scale"] = ("F8_E8M0", (H // 32, inter // 32))
        else:
            t[p + "ffn.shared_experts.w2.weight"] = ("BF16", (H, inter))
        for e in range(expert_count):
            ep = p + f"ffn.experts.{e}."
            t[ep + "w1.weight"] = ("I8", (inter, H // 2))
            t[ep + "w1.scale"] = ("F8_E8M0", (inter, H // 32))
            t[ep + "w3.weight"] = ("I8", (inter, H // 2))
            t[ep + "w3.scale"] = ("F8_E8M0", (inter, H // 32))
            t[ep + "w2.weight"] = ("I8", (H, inter // 2))
            t[ep + "w2.scale"] = ("F8_E8M0", (H, inter // 32))
        for name in ("hc_attn_base", "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"):
            if name.endswith("base"):
                shape = (24,)
            elif name.endswith("fn"):
                shape = (24, spec.hc_mult * H)
            else:
                shape = (3,)
            t[p + name] = ("F32", shape)

    for l in range(spec.text_layers):
        prefix = f"layers.{l}."
        add_attention(prefix, text_layer=True)
        add_ffn(prefix, spec.text_experts, fp8_shared=True)
        t[prefix + "attn_norm.weight"] = ("BF16", (H,))
        if l == 0:
            t[prefix + "attn.compressor.norm.weight"] = ("BF16", (spec.wkv_dim,))
            t[prefix + "attn.compressor.wgate.weight"] = ("BF16", (spec.wkv_dim, H))
            t[prefix + "attn.compressor.wkv.weight"] = ("BF16", (spec.wkv_dim, H))
            t[prefix + "attn.indexer.k_norm.weight"] = ("BF16", (spec.indexer_dim,))
            t[prefix + "attn.indexer.weights_proj.weight"] = ("BF16", (spec.indexer_heads, H))
            t[prefix + "attn.indexer.wk.weight"] = ("BF16", (spec.indexer_dim, spec.wkv_dim))
            t[prefix + "attn.indexer.wq_b.weight"] = (
                "F8_E4M3",
                (spec.indexer_heads * spec.indexer_dim, spec.q_lora),
            )
            t[prefix + "attn.indexer.wq_b.scale"] = (
                "F8_E8M0",
                (spec.indexer_heads * spec.indexer_dim // 32, spec.q_lora // 32),
            )
        if l in spec.engram_layer_ids:
            idx = spec.engram_layer_ids.index(l)
            rows = spec.engram_num_embeddings[idx]
            engram_out = H * (spec.hc_mult + 1)
            t[prefix + "engram.embed.weight"] = ("F8_E4M3", (rows, 256))
            t[prefix + "engram.embed.scale"] = ("F8_E8M0", (rows, 8))
            t[prefix + "engram.wkv.weight"] = (
                "F8_E4M3",
                (engram_out, 24 * 256),
            )
            t[prefix + "engram.wkv.scale"] = ("F8_E8M0", (engram_out // 32, 24 * 8))
            t[prefix + "engram.q_weight"] = ("BF16", (spec.hc_mult, H))
            t[prefix + "engram.k_weight"] = ("BF16", (spec.hc_mult, H))

    for i in range(spec.mtp_layers):
        prefix = f"mtp.{i}."
        add_attention(prefix, text_layer=False)
        add_ffn(prefix, spec.mtp_experts, fp8_shared=True)
        t[prefix + "attn_norm.weight"] = ("BF16", (H,))
        t[prefix + "norm.weight"] = ("BF16", (H,))
        if i == 0:
            total_in = spec.mtp_layers * H
            t[prefix + "main_proj.weight"] = ("F8_E4M3", (H, total_in))
            t[prefix + "main_proj.scale"] = ("F8_E8M0", (H // 32, total_in // 32))
            t[prefix + "main_norm.weight"] = ("BF16", (H,))
        if i == spec.mtp_layers - 1:
            t[prefix + "markov_head.embed.weight"] = ("BF16", (V, spec.markov_dim))
            t[prefix + "markov_head.head.weight"] = ("BF16", (V, spec.markov_dim))
            t[prefix + "confidence_head.proj.weight"] = ("BF16", (1, H + spec.markov_dim))
    return t


def tiny_dfly2_tensors(spec: sm.ModelSpec) -> dict[str, tuple[str, tuple[int, ...]]]:
    t: dict[str, tuple[str, tuple[int, ...]]] = {}
    H = spec.hidden
    G = spec.o_groups
    grp = spec.group_rows
    q_out = spec.q_out
    o_out = spec.o_out
    inter = spec.moe_inter

    t["model.final_norm.weight"] = ("BF16", (H,))
    for l in range(spec.dfly_layers):
        p = f"model.layers.{l}."
        t[p + "attn.wq_b.weight"] = ("BF16", (q_out, spec.q_lora))
        t[p + "attn.wo_a.weight"] = ("BF16", (o_out, grp))
        t[p + "attn.wo_b.weight"] = ("BF16", (H, o_out))
        t[p + "attn.wq_a.weight"] = ("BF16", (spec.q_lora, H))
        t[p + "attn.wkv.weight"] = ("BF16", (spec.wkv_dim, H))
        t[p + "attn.attn_sink"] = ("F32", (spec.num_heads,))
        t[p + "attn.q_norm.weight"] = ("BF16", (spec.q_lora,))
        t[p + "attn.kv_norm.weight"] = ("BF16", (spec.wkv_dim,))
        t[p + "attn_norm.weight"] = ("BF16", (H,))
        t[p + "ffn_norm.weight"] = ("BF16", (H,))
        t[p + "ffn.gate.weight"] = ("BF16", (spec.dfly_experts, H))
        t[p + "ffn.gate.bias"] = ("F32", (spec.dfly_experts,))
        t[p + "ffn.gate.bias_vl"] = ("F32", (spec.dfly_experts,))
        for w in ("w1", "w3"):
            t[p + f"ffn.shared_experts.{w}.weight"] = ("BF16", (inter, H))
        t[p + "ffn.shared_experts.w2.weight"] = ("BF16", (H, inter))
        for e in range(spec.dfly_experts):
            ep = p + f"ffn.experts.{e}."
            t[ep + "w1.weight"] = ("I8", (inter, H // 2))
            t[ep + "w1.scale"] = ("F8_E8M0", (inter, H // 32))
            t[ep + "w3.weight"] = ("I8", (inter, H // 2))
            t[ep + "w3.scale"] = ("F8_E8M0", (inter, H // 32))
            t[ep + "w2.weight"] = ("I8", (H, inter // 2))
            t[ep + "w2.scale"] = ("F8_E8M0", (H, inter // 32))
        t[p + "hc_attn_base"] = ("F32", (24,))
        t[p + "hc_attn_fn"] = ("F32", (24, spec.hc_mult * H))
        t[p + "hc_attn_scale"] = ("F32", (3,))
        t[p + "hc_ffn_base"] = ("F32", (24,))
        t[p + "hc_ffn_fn"] = ("F32", (24, spec.hc_mult * H))
        t[p + "hc_ffn_scale"] = ("F32", (3,))

    hc = "model.hidden_correction.attention."
    t[hc + "q_in.weight"] = ("BF16", (spec.q_lora, 2 * H))
    t[hc + "kv_in.weight"] = ("BF16", (spec.wkv_dim, 2 * H))
    t[hc + "q_norm.weight"] = ("BF16", (spec.q_lora,))
    t[hc + "kv_norm.weight"] = ("BF16", (spec.wkv_dim,))
    t[hc + "wq_b.weight"] = ("BF16", (q_out, spec.q_lora))
    t[hc + "wo_a.weight"] = ("BF16", (o_out, grp))
    t[hc + "wo_b.weight"] = ("BF16", (H, o_out))
    t[hc + "attn_sink"] = ("F32", (spec.num_heads,))
    t[hc + "block_sink"] = ("F32", (spec.num_heads,))
    t[hc + "block_gate.weight"] = ("BF16", (spec.num_heads, 2 * H))
    t[hc + "block_gate_bias"] = ("F32", (spec.num_heads, spec.corr_rel_cols))
    t[hc + "block_rel_bias"] = ("F32", (spec.num_heads, spec.corr_rel_cols))
    t["model.hidden_correction.embed_norm.weight"] = ("BF16", (H,))
    t["model.hidden_correction.hidden_norm.weight"] = ("BF16", (H,))
    t["model.hidden_correction.gate_proj.weight"] = ("BF16", (H, 2 * H))
    t["model.hidden_correction.up_proj.weight"] = ("BF16", (H, 2 * H))
    t["model.hidden_correction.down_proj.weight"] = ("BF16", (H, H))
    t["model.mtp_fusion.eh_proj.weight"] = ("BF16", (H, 2 * H))
    t["model.mtp_fusion.enorm.weight"] = ("BF16", (H,))
    t["model.mtp_fusion.hnorm.weight"] = ("BF16", (H,))
    t["model.mtp_fusion.gate"] = ("BF16", (H,))
    return t


def tiny_dspine2_tensors(spec: sm.ModelSpec) -> dict[str, tuple[str, tuple[int, ...]]]:
    t: dict[str, tuple[str, tuple[int, ...]]] = {}
    H = spec.hidden
    grp = spec.group_rows
    q_out = spec.q_out
    o_out = spec.o_out
    inter = spec.moe_inter

    for i in range(spec.dspine2_aux_layers):
        t[f"aux_hidden_fusion.aux_norms.{i}.weight"] = ("BF16", (H,))
    t["aux_hidden_fusion.l40_norm.weight"] = ("BF16", (H,))
    t["aux_hidden_fusion.down.weight"] = ("BF16", (spec.dspine2_aux_rank, spec.dspine2_aux_layers * H))
    t["aux_hidden_fusion.gate.weight"] = ("BF16", (spec.dspine2_aux_rank, H))
    t["aux_hidden_fusion.gate.bias"] = ("BF16", (spec.dspine2_aux_rank,))
    t["aux_hidden_fusion.up.weight"] = ("BF16", (H, spec.dspine2_aux_rank))

    for l in range(spec.mtp_layers):
        p = f"mtp.{l}."
        t[p + "attn.wq_b.weight"] = ("F8_E4M3", (q_out, spec.q_lora))
        t[p + "attn.wq_b.scale"] = ("F8_E8M0", (q_out // 32, spec.q_lora // 32))
        t[p + "attn.wo_a.weight"] = ("F8_E4M3", (o_out, grp))
        t[p + "attn.wo_a.scale"] = ("F8_E8M0", (o_out // 32, grp // 32))
        t[p + "attn.wo_b.weight"] = ("F8_E4M3", (H, o_out))
        t[p + "attn.wo_b.scale"] = ("F8_E8M0", (H // 32, o_out // 32))
        t[p + "attn.wq_a.weight"] = ("F8_E4M3", (spec.q_lora, H))
        t[p + "attn.wq_a.scale"] = ("F8_E8M0", (spec.q_lora // 32, H // 32))
        t[p + "attn.wkv.weight"] = ("F8_E4M3", (spec.wkv_dim, H))
        t[p + "attn.wkv.scale"] = ("F8_E8M0", (spec.wkv_dim // 32, H // 32))
        t[p + "attn.attn_sink"] = ("F32", (spec.num_heads,))
        t[p + "attn.q_norm.weight"] = ("BF16", (spec.q_lora,))
        t[p + "attn.kv_norm.weight"] = ("BF16", (spec.wkv_dim,))
        t[p + "attn.swa_in_norm.weight"] = ("BF16", (H,))
        t[p + "attn.swa_wkv.weight"] = ("BF16", (spec.wkv_dim, H))
        t[p + "attn.swa_kv_norm.weight"] = ("BF16", (spec.wkv_dim,))
        t[p + "attn.swa_gate"] = ("BF16", (spec.wkv_dim,))
        t[p + "attn_norm.weight"] = ("BF16", (H,))
        t[p + "ffn_norm.weight"] = ("BF16", (H,))
        t[p + "ffn.gate.weight"] = ("BF16", (spec.mtp_experts, H))
        t[p + "ffn.gate.bias"] = ("F32", (spec.mtp_experts,))
        for w in ("w1", "w3"):
            t[p + f"ffn.shared_experts.{w}.weight"] = ("F8_E4M3", (inter, H))
            t[p + f"ffn.shared_experts.{w}.scale"] = ("F8_E8M0", (inter // 32, H // 32))
        t[p + "ffn.shared_experts.w2.weight"] = ("F8_E4M3", (H, inter))
        t[p + "ffn.shared_experts.w2.scale"] = ("F8_E8M0", (H // 32, inter // 32))
        for e in range(spec.mtp_experts):
            ep = p + f"ffn.experts.{e}."
            t[ep + "w1.weight"] = ("I8", (inter, H // 2))
            t[ep + "w1.scale"] = ("F8_E8M0", (inter, H // 32))
            t[ep + "w3.weight"] = ("I8", (inter, H // 2))
            t[ep + "w3.scale"] = ("F8_E8M0", (inter, H // 32))
            t[ep + "w2.weight"] = ("I8", (H, inter // 2))
            t[ep + "w2.scale"] = ("F8_E8M0", (H, inter // 32))
        t[p + "hc_attn_base"] = ("F32", (24,))
        t[p + "hc_attn_fn"] = ("F32", (24, spec.hc_mult * H))
        t[p + "hc_attn_scale"] = ("F32", (3,))
        t[p + "hc_ffn_base"] = ("F32", (24,))
        t[p + "hc_ffn_fn"] = ("F32", (24, spec.hc_mult * H))
        t[p + "hc_ffn_scale"] = ("F32", (3,))
        if l == 0:
            t[p + "mtp_fusion.eh_proj.weight"] = ("BF16", (H, 2 * H))
            t[p + "mtp_fusion.enorm.weight"] = ("BF16", (H,))
            t[p + "mtp_fusion.hnorm.weight"] = ("BF16", (H,))
            t[p + "mtp_fusion.gate"] = ("BF16", (H,))
            t[p + "slot_conv.slot_embed"] = ("BF16", (H, spec.dspine2_block_size - 1))
            t[p + "ctx_slot_init.enorm.weight"] = ("BF16", (H,))
            t[p + "ctx_slot_init.hnorm.weight"] = ("BF16", (H,))
            t[p + "ctx_slot_init.down.weight"] = ("BF16", ((spec.dspine2_block_size - 1) * spec.dspine2_ctx_rank, 2 * H))
            for j in range(spec.dspine2_block_size - 1):
                t[p + f"ctx_slot_init.up.{j}.weight"] = ("BF16", (H, spec.dspine2_ctx_rank))
        if l == spec.mtp_layers - 1:
            t[p + "norm.weight"] = ("BF16", (H,))

    sb = "selected_prefix_bridge."
    t[sb + "core_ids"] = ("I64", (spec.dspine2_core_k,))
    t[sb + "fp32_controls.raw_inv_temp"] = ("F32", (spec.dspine2_hops,))
    t[sb + "fp32_controls.read_res_scales"] = ("F32", (spec.dspine2_hops,))
    t[sb + "fp32_controls.write_scales"] = ("F32", (spec.dspine2_hops,))
    t[sb + "fp32_controls.tail_scales"] = ("F32", (3,))
    t[sb + "fp32_controls.rec_gate_biases"] = ("F32", (max(1, spec.dspine2_hops - 1), spec.dspine2_spine_dim))
    for h in range(spec.dspine2_hops):
        t[sb + f"emb_norms.{h}.weight"] = ("BF16", (H,))
        t[sb + f"read_norms.{h}.weight"] = ("BF16", (H,))
        t[sb + f"state_norms.{h}.weight"] = ("BF16", (H,))
        t[sb + f"read_down.{h}.weight"] = ("BF16", (spec.dspine2_translator_rank, H))
        t[sb + f"read_gate.{h}.weight"] = ("BF16", (spec.dspine2_translator_rank, H))
        t[sb + f"read_up.{h}.weight"] = ("BF16", (H, spec.dspine2_translator_rank))
        t[sb + f"write_projs.{h}.weight"] = ("BF16", (H, spec.dspine2_spine_dim))
    t[sb + "spine_pfx_q.weight"] = ("BF16", (spec.dspine2_spine_dim, H))
    t[sb + "spine_pfx_k.weight"] = ("BF16", (spec.dspine2_spine_dim, H))
    t[sb + "spine_pfx_v.weight"] = ("BF16", (spec.dspine2_spine_dim, H))
    t[sb + "tail_h_norm.weight"] = ("BF16", (H,))
    t[sb + "tail_embed_norm.weight"] = ("BF16", (H,))
    t[sb + "tail_gate_proj.weight"] = ("BF16", (spec.dspine2_tail_inter, 2 * H))
    t[sb + "tail_up_proj.weight"] = ("BF16", (spec.dspine2_tail_inter, 2 * H))
    t[sb + "tail_down_proj.weight"] = ("BF16", (H, spec.dspine2_tail_inter))
    return t


class ShardModelTests(unittest.TestCase):
    def test_pack_and_repack_hmu2_cli(self) -> None:
        spec = replace(sm.tiny_target_spec(), hidden=256, vocab=192)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = write_safetensors_set(
                root / "model", tiny_target_tensors(spec), data_fn=structured_data
            )
            ckpt = sm.Checkpoint(model)
            raw_shards = root / "raw"
            sm.shard_checkpoint(
                spec, ckpt, sm.build_plan(spec, ckpt), raw_shards, verbose=False
            )

            def assert_scale_layout(out_dir: Path, expect_zip3: bool) -> None:
                sm.verify_shards(spec, ckpt, out_dir, verbose=False)
                raw_total = stored_total = 0
                packed_count = 0
                zip3_count = 0
                for r in range(3):
                    manifest = json.loads(
                        (out_dir / f"rank{r}.manifest.json").read_bytes()
                    )
                    section_files = {
                        name: out_dir / info["file"]
                        for name, info in manifest["sections"].items()
                    }
                    for entry in manifest["tensors"]:
                        dest = entry["destination"]
                        if entry["dtype"] == "F8_E8M0":
                            self.assertIn(dest["storage"], ("raw", "ue8m0_2bit"))
                            raw_total += int(dest["length"])
                            stored_total += int(dest["stored_length"])
                            if dest["storage"] == "ue8m0_2bit":
                                packed_count += 1
                                self.assertLess(
                                    int(dest["stored_length"]), int(dest["length"])
                                )
                                with section_files[entry["section"]].open("rb") as fh:
                                    fh.seek(int(dest["offset"]))
                                    blob = fh.read(int(dest["stored_length"]))
                                decoded = decode_u2_like_cpp(blob)
                                self.assertEqual(len(decoded), int(dest["length"]))
                                self.assertEqual(
                                    hashlib.sha256(decoded).hexdigest(),
                                    dest["sha256"],
                                )
                                self.assertEqual(decoded, sm.unpack_ue8m0_2bit(blob))
                        else:
                            if expect_zip3:
                                self.assertIn(
                                    dest["storage"], ("raw", "zipserv3b_bf16")
                                )
                                zip3_count += dest["storage"] == "zipserv3b_bf16"
                            else:
                                self.assertEqual(dest["storage"], "raw")
                self.assertGreater(raw_total, 0)
                self.assertGreater(packed_count, 0)
                self.assertLess(stored_total, raw_total)
                if expect_zip3:
                    self.assertGreater(zip3_count, 0)

            def run_pack_cli(argv: list[str]) -> int:
                original = sm.real_target_spec
                sm.real_target_spec = lambda: spec
                try:
                    with contextlib.redirect_stdout(io.StringIO()):
                        return sm._cli(argv)
                finally:
                    sm.real_target_spec = original

            packed_hmu2 = root / "packed-hmu2"
            self.assertEqual(
                run_pack_cli([
                    "--model-dir", str(model), "--output-dir", str(packed_hmu2),
                    "--pack-hmu2", "--jobs", "2", "--quiet",
                ]),
                0,
            )
            assert_scale_layout(packed_hmu2, expect_zip3=False)

            packed_both = root / "packed-both"
            self.assertEqual(
                run_pack_cli([
                    "--model-dir", str(model), "--output-dir", str(packed_both),
                    "--pack-hmu2", "--pack-zip3", "--jobs", "2", "--quiet",
                ]),
                0,
            )
            assert_scale_layout(packed_both, expect_zip3=True)

            repacked_hmu2 = root / "repacked-hmu2"
            self.assertEqual(
                run_pack_cli([
                    "--repack-hmu2", "--in-dir", str(raw_shards),
                    "--out-dir", str(repacked_hmu2), "--jobs", "2",
                ]),
                0,
            )
            assert_scale_layout(repacked_hmu2, expect_zip3=False)

            repacked_both = root / "repacked-both"
            self.assertEqual(
                run_pack_cli([
                    "--repack-hmu2", "--repack-zip3", "--in-dir", str(raw_shards),
                    "--out-dir", str(repacked_both), "--jobs", "2",
                ]),
                0,
            )
            assert_scale_layout(repacked_both, expect_zip3=True)

            # The repack CLI also accepts --repack-hmu2 with --pack-zip3.
            repacked_alias = root / "repacked-alias"
            self.assertEqual(
                run_pack_cli([
                    "--repack-hmu2", "--pack-zip3", "--in-dir", str(raw_shards),
                    "--out-dir", str(repacked_alias), "--jobs", "2",
                ]),
                0,
            )
            assert_scale_layout(repacked_alias, expect_zip3=True)

            # Tamper a packed HMU2 byte: both verify and repack must fail.
            manifest = json.loads(
                (repacked_hmu2 / "rank0.manifest.json").read_bytes()
            )
            for entry in manifest["tensors"]:
                dest = entry["destination"]
                if dest["storage"] == "ue8m0_2bit":
                    section_path = (
                        repacked_hmu2 / manifest["sections"][entry["section"]]["file"]
                    )
                    with section_path.open("r+b") as fh:
                        fh.seek(int(dest["offset"]))
                        byte = fh.read(1)
                        fh.seek(int(dest["offset"]))
                        fh.write(bytes([byte[0] ^ 0x5A]))
                    with self.assertRaises(sm.ShardError):
                        sm.verify_shards(spec, ckpt, repacked_hmu2, verbose=False)
                    with self.assertRaises(sm.ShardError):
                        sm.repack_hmu2(
                            repacked_hmu2, root / "corrupt-out", [0], 1
                        )
                    break
            else:
                self.fail("no packed HMU2 tensor found")

    def test_repack_zip3_cli(self) -> None:
        spec = replace(sm.tiny_target_spec(), hidden=256, vocab=192)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source, out = root / "source", root / "packed"
            model = write_safetensors_set(root / "model", tiny_target_tensors(spec),
                                         data_fn=lambda name, size, dtype: bytes(size))
            ckpt = sm.Checkpoint(model)
            sm.shard_checkpoint(spec, ckpt, sm.build_plan(spec, ckpt), source, verbose=False)

            def run(dest, *args):
                return subprocess.run(
                    [sys.executable, "-B", str(OPS_DIR / "shard_model.py"), "--repack-zip3",
                     "--in-dir", str(source), "--out-dir", str(dest), "--jobs", "2", *args],
                    capture_output=True, text=True, timeout=60)

            proc = run(out)
            self.assertEqual(proc.returncode, 0, proc.stderr)
            sm.verify_shards(spec, ckpt, out, verbose=False)
            for r in range(3):
                index = sm.parse_hmidx((out / f"rank{r}.hmidx").read_bytes())
                self.assertEqual(index["version"], 1)
                self.assertEqual(index["engine_abi"], 2)
                self.assertEqual(index["digest_alg"], 1)
                self.assertTrue(any(t["storage"] == 2 for t in index["tensors"]))
                for t in index["tensors"]:
                    self.assertEqual(t["destination_offset"] % 16, 0)
                    self.assertLessEqual(t["stored_length"], t["logical_length"])

            selected = root / "single"
            proc = run(selected, "--ranks", "1")
            self.assertEqual(proc.returncode, 0, proc.stderr)
            self.assertFalse((selected / "rank0.hmidx").exists())
            self.assertEqual((out / "rank1.hmidx").read_bytes(),
                             (selected / "rank1.hmidx").read_bytes())
            self.assertNotEqual(run(source).returncode, 0)
            manifest = json.loads((source / "rank1.manifest.json").read_bytes())
            head = next(t for t in manifest["tensors"] if t["name"] == "head.weight")
            with (source / "rank1.text.bin").open("r+b") as f:
                f.seek(int(head["destination"]["offset"]))
                f.write(b"X")
            proc = run(root / "corrupt", "--ranks", "1")
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("SHA-256", proc.stderr)
            self.assertFalse((root / "corrupt" / "rank1.hmidx").exists())

    def test_repack_legacy_and_already_packed_dfly(self) -> None:
        spec = replace(sm.tiny_dfly2_spec(), hidden=256)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = write_safetensors_set(root / "model", tiny_dfly2_tensors(spec),
                                         data_fn=lambda name, size, dtype: bytes(size))
            ckpt = sm.Checkpoint(model)
            sm.shard_checkpoint(spec, ckpt, sm.build_plan(spec, ckpt), root, verbose=False)
            manifest = json.loads((root / "rank0.dfly.manifest.json").read_bytes())
            manifest.update(manifest_version=1, layout="halomesh-shard-v1")
            for entry in manifest["tensors"]:
                for key in ("stored_length", "stored_sha256", "storage"):
                    del entry["destination"][key]
            legacy = root / "legacy"
            legacy.mkdir()
            (legacy / "rank0.manifest.json").write_text(json.dumps(manifest))
            (root / "rank0.dfly.bin").rename(legacy / "rank0.dfly.bin")
            packed = root / "packed"
            sm.repack_zip3(legacy, packed, [0], 1)
            filename = "rank0.dfly.manifest.json"
            manifest = json.loads((packed / filename).read_bytes())
            self.assertEqual(manifest["manifest_version"], 2)
            sm.repack_zip3(packed, root / "again", [0], 1)
            self.assertEqual((packed / filename).read_bytes(), (root / "again" / filename).read_bytes())
            dest = next(e["destination"] for e in manifest["tensors"]
                        if e["destination"]["storage"] == "zipserv3b_bf16")
            dest["sha256"] = "ff" * 32
            (packed / filename).write_text(json.dumps(manifest))
            with self.assertRaisesRegex(sm.ShardError, "ZipServ SHA-256"):
                sm.repack_zip3(packed, root / "bad", [0], 1)

    def test_zip3_selection_and_dfly_coexistence(self) -> None:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            outputs = root / "output"
            models = []
            for spec, tensors in ((sm.tiny_target_spec(), tiny_target_tensors),
                                  (sm.tiny_dfly2_spec(), tiny_dfly2_tensors)):
                spec = replace(spec, hidden=256, vocab=192)
                def data(name, size, dtype):
                    if name == "mtp.1.markov_head.head.weight":
                        return struct.pack("<256H", *(i << 7 for i in range(256))) * (size // 512)
                    return bytes(size)

                model = write_safetensors_set(root / spec.mode, tensors(spec), data_fn=data)
                ckpt = sm.Checkpoint(model)
                models.append((spec, ckpt))
                sm.shard_checkpoint(spec, ckpt, sm.build_plan(spec, ckpt), outputs,
                                    verbose=False, pack_zip3=True, jobs=2)
            for spec, ckpt in models:
                sm.verify_shards(spec, ckpt, outputs, verbose=False)
                suffix = ".dfly" if spec.mode == "dfly2" else (".dspine2" if spec.mode == "dspine2" else "")
                for r in range(3):
                    prefix = f"rank{r}{suffix}"
                    index = sm.parse_hmidx((outputs / f"{prefix}.hmidx").read_bytes())
                    packed = {e["name"] for e in index["tensors"] if e["storage"] == 2}
                    self.assertTrue(all(e["storage"] in (0, 2) for e in index["tensors"]))
                    if suffix:
                        self.assertIn("model.layers.0.attn.wq_a.weight", packed)
                        self.assertTrue(all(e["section"] == 3 for e in index["tensors"]))
                    else:
                        self.assertEqual(packed, {"head.weight"})

    def test_zip3_reference_parity_and_corruption(self) -> None:
        for n in (1, 7, 31, 32, 33, 65, 1025, 65536):
            for data in (structured_data("linear", 2 * n, "BF16"),
                         struct.pack(f"<{n}H", *range(n))):
                expected = sm._zipserv3b_pack_py(data)
                self.assertEqual(sm.pack_zipserv3b_bf16(data), expected)
                _, _, count, first, blocks, escapes = sm.ZIPSERV_HEADER_STRUCT.unpack_from(expected)
                self.assertEqual(sm._zipserv3b_unpack_py(expected, count, first, blocks, escapes), data)
                self.assertEqual(sm.unpack_zipserv3b_bf16(expected), data)
        blob = bytearray(sm.pack_zipserv3b_bf16(bytes(128)))
        for offset in (0, 4, 16, 32, 40 + 64 + 24 + 4, -1):
            blob[offset] ^= 255
            with self.subTest(offset=offset), self.assertRaises(sm.ShardError):
                sm.unpack_zipserv3b_bf16(blob)
            blob[offset] ^= 255

    def test_hmu2_scale_savings_and_cpp_decoder(self) -> None:
        # Routed expert scales average 122,880 bytes with rare escapes.
        n = 122880
        packed_blobs = []
        raw_total = 0
        for k in range(16):
            raw = bytearray(bytes([120, 121, 122, 123]) * (n // 4))
            if k == 0:
                raw[17] = 119
                raw[n - 3] = 125
            raw = bytes(raw)
            packed = sm.pack_ue8m0_2bit(raw)
            self.assertEqual(decode_u2_like_cpp(packed), raw)
            self.assertEqual(sm.unpack_ue8m0_2bit(packed), raw)
            packed_blobs.append(len(packed))
            raw_total += len(raw)
        stored_total = sum(packed_blobs)
        savings = (raw_total - stored_total) / raw_total
        self.assertGreater(savings, 0.748)
        self.assertLess(savings, 0.752)

    def test_pack_helpers_bit_exact_roundtrip(self) -> None:
        scale_small = bytes([120, 121, 120, 122, 123, 121, 120, 77, 120, 119, 121, 121])
        self.assertEqual(
            sm.unpack_ue8m0_2bit(sm.pack_ue8m0_2bit(scale_small)), scale_small
        )
        scale_data = bytearray(bytes([120, 121, 122, 123]) * 64)
        scale_data[17] = 77
        scale_data = bytes(scale_data)
        packed_u = sm.pack_ue8m0_2bit(scale_data)
        self.assertLess(len(packed_u), len(scale_data))
        self.assertEqual(sm.unpack_ue8m0_2bit(packed_u), scale_data)
        large_scale = bytearray(bytes([120, 121, 122, 123]) * 2048)
        large_scale[123] = 42
        large_scale = bytes(large_scale)
        packed_large = sm.pack_ue8m0_2bit(large_scale)
        self.assertLess(len(packed_large), len(large_scale))
        self.assertEqual(sm.unpack_ue8m0_2bit(packed_large), large_scale)

        bf16 = structured_data("pack-bf16", 64 * 2, "BF16")
        packed_z = sm.pack_zipserv3b_bf16(bf16)
        self.assertEqual(sm.unpack_zipserv3b_bf16(packed_z), bf16)
        bf16_large = structured_data("pack-bf16-large", 4096 * 2, "BF16")
        packed_z_large = sm.pack_zipserv3b_bf16(bf16_large)
        self.assertLess(len(packed_z_large), len(bf16_large))
        self.assertEqual(sm.unpack_zipserv3b_bf16(packed_z_large), bf16_large)
        arbitrary = bytes(range(0, 128, 2)) + b"\xff\xff\x00\x80\x7f\x00" * 5
        packed_arb = sm.pack_zipserv3b_bf16(arbitrary)
        self.assertEqual(sm.unpack_zipserv3b_bf16(packed_arb), arbitrary)

        rows, cols, lr = 32, 32, 32
        local = structured_data("mode-a-local", rows * cols * 2, "BF16")
        a = sm._np().array(
            [[0.001 * ((i + 3 * j) % 11 - 5) for j in range(cols)] for i in range(lr)],
            dtype="<f4",
        )
        b = sm._np().array(
            [[0.002 * ((i + 5 * j) % 13 - 6) for j in range(lr)] for i in range(rows)],
            dtype="<f4",
        )
        packed_a = sm.pack_mode_a_attention(local, rows, cols, lr, 1.0, b, a)
        self.assertEqual(sm.unpack_mode_a_attn(packed_a), local)

    def test_gpu_compatible_packed_layouts(self) -> None:
        # UE8M0 as consumed by kernels/hip/packed.hpp scale2().
        scale_small = bytes([120, 121, 120, 122, 123, 121, 120, 77, 120, 119, 121, 121])
        packed = sm.pack_ue8m0_2bit(scale_small)
        (
            magic,
            version,
            n,
            lut,
            reserved,
            codes_words,
            pages_count,
            exc_count,
            vals_count,
        ) = struct.unpack_from("<4sIQII4Q", packed, 0)
        self.assertEqual(magic, b"HMU2")
        self.assertEqual(version, 1)
        self.assertEqual(n, len(scale_small))
        self.assertEqual(reserved, 0)
        self.assertEqual(codes_words, (n + 15) // 16)
        self.assertEqual(pages_count, (n + 1023) // 1024)
        zero_span = min(32, (n + 31) // 32)
        self.assertGreaterEqual(exc_count, zero_span)
        pos = 56
        codes = struct.unpack_from(f"<{codes_words}I", packed, pos)
        pos += codes_words * 4
        pages = struct.unpack_from(f"<{pages_count}I", packed, pos)
        pos += pages_count * 4
        exceptions = [
            struct.unpack_from("<II", packed, pos + i * 8) for i in range(exc_count)
        ]
        pos += exc_count * 8
        values = packed[pos : pos + vals_count]
        self.assertEqual(values[-1], 0)
        for i in range(n):
            code = (codes[i // 16] >> (2 * (i % 16))) & 3
            raw = (lut >> (code * 8)) & 0xFF
            mask, base = exceptions[pages[i // 1024] + (i // 32) % 32]
            bit = 1 << (i % 32)
            vpos = base + (mask & (bit - 1)).bit_count()
            got = values[vpos] if (mask & bit) else raw
            self.assertEqual(got, scale_small[i])

        # ZipServ-3b as consumed by kernels/hip/packed.hpp unzip().
        bf16 = structured_data("pack-bf16", 64 * 2, "BF16")
        packed_z = sm.pack_zipserv3b_bf16(bf16)
        magic, version, n, first, blocks, esc_count = struct.unpack_from(
            "<4sIQB7xQQ", packed_z, 0
        )
        self.assertEqual(magic, b"HMZ3")
        self.assertEqual(version, 2)
        self.assertEqual(n, len(bf16) // 2)
        self.assertEqual(blocks, (n + 31) // 32)
        pos = 40
        sign_mant = packed_z[pos : pos + n]
        pos += n
        planes = struct.unpack_from(f"<{blocks * 3}I", packed_z, pos)
        pos += blocks * 12
        prefix = struct.unpack_from(f"<{blocks}I", packed_z, pos)
        pos += blocks * 4
        exponents = packed_z[pos : pos + esc_count + 1]
        words = [
            struct.unpack_from("<H", bf16, i * 2)[0] for i in range(n)
        ]
        for i, expected in enumerate(words):
            b, lane = divmod(i, 32)
            p0, p1, p2 = planes[b * 3 : b * 3 + 3]
            code = ((p0 >> lane) & 1) | (((p1 >> lane) & 1) << 1) | (
                ((p2 >> lane) & 1) << 2
            )
            mask = p0 & p1 & p2
            bit = 1 << lane
            exponent = (first + code) & 0xFF
            if mask & bit:
                vpos = prefix[b] + (mask & (bit - 1)).bit_count()
                exponent = exponents[vpos]
            sm_byte = sign_mant[i]
            got = (sm_byte & 127) | (exponent << 7) | ((sm_byte & 128) << 8)
            self.assertEqual(got, expected)

        # Mode A as consumed by kernels/hip/packed.hpp merged(): fixed 32-FMA order.
        rows, cols, lr = 32, 32, 32
        local = structured_data("mode-a-local-gpu", rows * cols * 2, "BF16")
        np = sm._np()
        a = np.array(
            [[0.001 * ((i + 3 * j) % 11 - 5) for j in range(cols)] for i in range(lr)],
            dtype="<f4",
        )
        b = np.array(
            [[0.002 * ((i + 5 * j) % 13 - 6) for j in range(lr)] for i in range(rows)],
            dtype="<f4",
        )
        packed_a = sm.pack_mode_a_attention(local, rows, cols, lr, 1.0, b, a)
        view = sm.parse_mode_a_attn(packed_a)
        self.assertEqual(view["codes"].shape, (rows, cols))
        self.assertEqual(view["scales"].shape, (rows // 32, cols // 32))
        self.assertEqual(view["a"].shape, (32, cols))
        self.assertEqual(view["b"].shape, (rows, 32))
        self.assertGreaterEqual(len(view["exceptions"]), 32)
        self.assertEqual(all(e == (0, 0) for e in view["exceptions"][:32]), True)
        self.assertEqual(view["values"][-1], 0)

        def fma32(x: float, y: float, z: float) -> float:
            exact = math.fma(float(x), float(y), float(z))
            return struct.unpack("<f", struct.pack("<f", exact))[0]

        def f32(x: float) -> float:
            return struct.unpack("<f", struct.pack("<f", x))[0]

        def bf16_bits(x: float) -> int:
            u = struct.unpack("<I", struct.pack("<f", x))[0]
            if (u & 0x7FFFFFFF) > 0x7F800000:
                return 0x7FC0
            return ((u + 0x7FFF + ((u >> 16) & 1)) >> 16) & 0xFFFF

        def scale_byte(s: int) -> float:
            if s == 255:
                return float("nan")
            return math.ldexp(1.0, (s if s else -127) - 127) if s else math.ldexp(
                1.0, -127
            )

        def fp8_byte(code: int) -> float:
            m = code & 127
            if m == 127:
                return float("nan")
            if m < 8:
                mag = m * (2.0**-9)
            else:
                mag = (1.0 + (m & 7) / 8.0) * (2.0 ** (((m >> 3) & 0xF) - 7))
            return -mag if (code & 0x80) else mag

        expected_words = [
            struct.unpack_from("<H", local, i * 2)[0] for i in range(rows * cols)
        ]
        pages_a = view["pages"]
        exc_a = view["exceptions"]
        vals_a = view["values"]
        for r in range(rows):
            for c in range(cols):
                i = r * cols + c
                acc = 0.0
                for j in range(32):
                    acc = fma32(view["b"][r, j], view["a"][j, c], acc)
                base_val = f32(
                    f32(fp8_byte(int(view["codes"][r, c])))
                    * f32(
                        scale_byte(
                            int(view["scales"][r // 32, c // 32])
                        )
                    )
                )
                value = bf16_bits(f32(base_val + acc))
                if (value & 0x7F80) == 0x7F80:
                    self.assertEqual(value, expected_words[i])
                    continue
                page_base = pages_a[i // 1024]
                mask, base = exc_a[page_base + (i // 32) % 32]
                bit = 1 << (i % 32)
                vpos = base + (mask & (bit - 1)).bit_count()
                got = vals_a[vpos] if (mask & bit) else value
                self.assertEqual(got, expected_words[i])
        self.assertEqual(sm.unpack_mode_a_attn(packed_a), local)

        # Mode A must never be selected when it is larger than raw BF16.
        spec = sm.tiny_target_spec()
        tp = sm.TensorPlan(
            name="layers.1.attn.wq_a.weight",
            dtype="BF16",
            stored_shape=(96, 160),
            logical_shape=(96, 160),
            section="text",
            source_file="model.safetensors",
            source_file_size=0,
            source_abs_offset=0,
            source_length=96 * 160 * 2,
            replicated=False,
            axis="row",
            scale_partner=None,
            per_rank_slices=[[sm.SliceSpec("row", 0, 32, 0, 32)]],
            local_shapes=[(32, 160)],
            local_lengths=[32 * 160 * 2],
        )

        class _FakeLora:
            def has_pair(self, layer: int, module: str) -> bool:
                return True

            def pair(self, layer: int, module: str):
                return (
                    np.zeros((32, 160), dtype=np.float32),
                    np.zeros((96, 32), dtype=np.float32),
                    1.0,
                )

        local_small = bytes((i * 17 + 3) & 0xFF for i in range(32 * 160 * 2))
        mode, stored = sm._pack_tensor_for_rank(
            tp.name, tp, 0, local_small, _FakeLora()
        )
        self.assertNotEqual(mode, "mode_a_attn")
        if mode != "raw":
            self.assertLess(len(stored), len(local_small))
        else:
            self.assertEqual(len(stored), len(local_small))

        # On a large tensor Mode A is chosen only when strictly smaller and exact.
        big_rows, big_cols = 512, 512
        tp_big = sm.TensorPlan(
            name="layers.1.attn.wq_a.weight",
            dtype="BF16",
            stored_shape=(big_rows, big_cols),
            logical_shape=(big_rows, big_cols),
            section="text",
            source_file="model.safetensors",
            source_file_size=0,
            source_abs_offset=0,
            source_length=big_rows * big_cols * 2,
            replicated=False,
            axis="row",
            scale_partner=None,
            per_rank_slices=[
                [sm.SliceSpec("row", 0, big_rows, 0, big_rows)]
            ],
            local_shapes=[(big_rows, big_cols)],
            local_lengths=[big_rows * big_cols * 2],
        )

        class _BigLora:
            def has_pair(self, layer: int, module: str) -> bool:
                return True

            def pair(self, layer: int, module: str):
                return (
                    np.zeros((32, big_cols), dtype=np.float32),
                    np.zeros((big_rows, 32), dtype=np.float32),
                    1.0,
                )

        big_local = bytes(big_rows * big_cols * 2)
        mode_big, stored_big = sm._pack_tensor_for_rank(
            tp_big.name, tp_big, 0, big_local, _BigLora()
        )
        self.assertEqual(mode_big, "mode_a_attn")
        self.assertLess(len(stored_big), len(big_local))
        self.assertEqual(sm.unpack_mode_a_attn(stored_big), big_local)

    def test_numeric_tensor_order(self) -> None:
        names = [
            "layers.10.ffn.experts.10.w1.weight",
            "layers.10.ffn.experts.2.w1.weight",
            "layers.2.ffn.experts.10.w1.weight",
            "layers.2.ffn.experts.2.w1.weight",
            "embed.weight",
            "norm.weight",
            "layers.10.attn.wq_a.weight",
            "layers.2.attn.wq_a.weight",
        ]
        ordered = sm._section_write_order(names)
        self.assertFalse(sm._is_routed_tensor(ordered[0]))
        self.assertTrue(sm._is_routed_tensor(ordered[-1]))
        dense = [n for n in ordered if not sm._is_routed_tensor(n)]
        routed = [n for n in ordered if sm._is_routed_tensor(n)]
        self.assertIn("embed.weight", dense)
        self.assertLess(
            dense.index("layers.2.attn.wq_a.weight"),
            dense.index("layers.10.attn.wq_a.weight"),
        )
        self.assertLess(
            routed.index("layers.2.ffn.experts.2.w1.weight"),
            routed.index("layers.2.ffn.experts.10.w1.weight"),
        )
        self.assertLess(
            routed.index("layers.2.ffn.experts.10.w1.weight"),
            routed.index("layers.10.ffn.experts.2.w1.weight"),
        )
        self.assertLess(
            routed.index("layers.10.ffn.experts.2.w1.weight"),
            routed.index("layers.10.ffn.experts.10.w1.weight"),
        )

    def test_packed_shard_bitexact_roundtrip(self) -> None:
        spec = sm.tiny_target_spec()
        tensors = tiny_target_tensors(spec)
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = write_safetensors_set(
                root / "model", tensors, shard_count=3, data_fn=structured_data
            )
            write_lora_adapter(model_dir, spec)
            out_dir = root / "out"
            ckpt = sm.Checkpoint(model_dir)
            plan = sm.build_plan(spec, ckpt)
            sm.shard_checkpoint(
                spec, ckpt, plan, out_dir, verbose=False, pack_bitexact=True
            )
            result = sm.verify_shards(spec, ckpt, out_dir, verbose=False)
            self.assertTrue(result["verified"])
            self.assertEqual(result["tensors"], len(plan.tensors))
            modes = set()
            for r in range(3):
                manifest = json.loads((out_dir / f"rank{r}.manifest.json").read_text())
                for entry in manifest["tensors"]:
                    modes.add(entry["destination"]["storage"])
                    stored = int(entry["destination"]["stored_length"])
                    logical = int(entry["destination"]["length"])
                    self.assertLessEqual(stored, logical)
                    if entry["destination"]["storage"] != "raw":
                        self.assertLess(stored, logical)
            self.assertIn("zipserv3b_bf16", modes)
            self.assertIn("ue8m0_2bit", modes)
            self.assertIn("raw", modes)
            # Binary .hmidx emitted alongside each rank manifest and consistent.
            top = json.loads((out_dir / "halomesh_manifest.json").read_text())
            for r in range(3):
                entry = top["rank_manifests"][r]
                hpath = out_dir / entry["hmidx_file"]
                self.assertTrue(hpath.is_file())
                hbytes = hpath.read_bytes()
                self.assertEqual(
                    hashlib.sha256(hbytes).hexdigest(), entry["hmidx_sha256"]
                )
                parsed = sm.parse_hmidx(hbytes)
                self.assertEqual(parsed["rank"], r)
                self.assertEqual(parsed["world_size"], 3)
                self.assertEqual(parsed["engine_abi"], sm.HMIDX_ENGINE_ABI_VERSION)
                manifest = json.loads(
                    (out_dir / f"rank{r}.manifest.json").read_text()
                )
                self.assertEqual(
                    parsed["manifest_sha256"],
                    hashlib.sha256((out_dir / f"rank{r}.manifest.json").read_bytes()).hexdigest(),
                )
                self.assertEqual(len(parsed["tensors"]), len(manifest["tensors"]))
                for desc in parsed["tensors"]:
                    self.assertLessEqual(desc["stored_length"], desc["logical_length"])
                # Tamper with hmidx: verify_shards must fail fast.
                if r == 0:
                    orig = hbytes
                    corrupted = bytearray(hbytes)
                    corrupted[-1] ^= 0xFF
                    hpath.write_bytes(bytes(corrupted))
                    with self.assertRaises(sm.ShardError):
                        sm.verify_shards(spec, ckpt, out_dir, verbose=False)
                    hpath.write_bytes(orig)
            sm.verify_shards(spec, ckpt, out_dir, verbose=False)
            first_section = next(
                iter(json.loads((out_dir / "rank0.manifest.json").read_text())["sections"].values())
            )
            section_path = out_dir / first_section["file"]
            original = section_path.read_bytes()
            corrupted = bytearray(original)
            corrupted[0] ^= 0xFF
            section_path.write_bytes(bytes(corrupted))
            with self.assertRaises(sm.ShardError):
                sm.verify_shards(spec, ckpt, out_dir, verbose=False)
            section_path.write_bytes(original)
            sm.verify_shards(spec, ckpt, out_dir, verbose=False)

    def test_engram_token_map_asset(self) -> None:
        path = OPS_DIR.parent / "kernels" / "transport" / "data" / "engram_token_map.bin"
        self.assertTrue(path.is_file(), f"missing token map asset: {path}")
        raw = path.read_bytes()
        self.assertEqual(len(raw), 129280 * 4)
        self.assertEqual(
            hashlib.sha256(raw).hexdigest(),
            "c60a86322ec17b4142bfef3c57a8d81fb428550cdf487f88a4320cb59fe46481",
        )
        values = struct.unpack("<129280I", raw)
        self.assertEqual(values[2], 2)
        self.assertEqual(max(values), 99091)
        self.assertEqual(len(set(values)), 99092)

    def test_engram_layout_matches_reference(self) -> None:
        spec = sm.real_target_spec()
        self.assertEqual(spec.engram_primes[0][0], 16000057)
        self.assertEqual(spec.engram_primes[0][-1], 16000463)
        self.assertEqual(spec.engram_primes[1][0], 16000477)
        self.assertEqual(spec.engram_primes[1][-1], 16000889)
        self.assertEqual(sum(spec.engram_primes[0]), 384006168)
        self.assertEqual(sum(spec.engram_primes[1]), 384016682)
        self.assertEqual(spec.engram_multipliers[0], (76632096046245, 4839876093313, 35959672319349, 73987337458391))
        self.assertEqual(spec.engram_multipliers[1], (67716810739261, 51510806800915, 30921347202721, 82619226485591))
        layout = sm.engram_layout_json(spec)
        for idx, expected in enumerate(
            ((128001934, 128002200, 128002034), (128005438, 128005700, 128005544))
        ):
            layer = layout["layers"][idx]
            primes = [int(p) for p in layer["primes"]]
            offsets = [int(o) for o in layer["offsets"]]
            self.assertEqual(offsets[0], 0)
            self.assertEqual(offsets[-1] + primes[-1], int(layer["num_embeddings"]))
            for c in range(1, 24):
                self.assertEqual(offsets[c], offsets[c - 1] + primes[c - 1])
            rows = [0, 0, 0]
            counts = [0, 0, 0]
            for col in layer["columns"]:
                owner = sm.engram_column_owner(col["col"], 8)
                self.assertEqual(col["owner"], owner)
                rows[owner] += int(col["prime"])
                counts[owner] += 1
            self.assertEqual(rows, list(expected))
            self.assertEqual(counts, [8, 8, 8])
        self.assertEqual(sm.split32(5120), [1728, 1696, 1696])
        self.assertEqual(sm.split32(129280), [43104, 43104, 43072])
        self.assertEqual(sm.split32(2304), [768, 768, 768])
        self.assertEqual(sm.split32(256), [96, 96, 64])
        self.assertEqual(sm.split32(10240), [3424, 3424, 3392])
        self.assertEqual(sm.group_allocation(0), {0: (0, 2), 1: (2, 3), 2: (5, 3)})
        self.assertEqual(sm.group_allocation(1), {1: (0, 2), 0: (2, 3), 2: (5, 3)})
        self.assertEqual(sm.group_allocation(2), {2: (0, 2), 0: (2, 3), 1: (5, 3)})
        r0_4g = [c for c in range(16, 24) if sm.engram_column_owner(c, 8) == 0]
        self.assertEqual(len(r0_4g), 2)

    def _shard_and_verify(self, spec: sm.ModelSpec, tensors: dict[str, tuple[str, tuple[int, ...]]]) -> list[dict]:
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model_dir = write_safetensors_set(root / "model", tensors, shard_count=3)
            out_dir = root / "out"
            ckpt = sm.Checkpoint(model_dir)
            plan = sm.build_plan(spec, ckpt)
            summary = sm.summarize_plan(plan)
            self.assertEqual(summary["tensor_count"], len(tensors))
            sm.shard_checkpoint(spec, ckpt, plan, out_dir, verbose=False)

            suffix = ".dfly" if spec.mode == "dfly2" else (".dspine2" if spec.mode == "dspine2" else "")
            top = json.loads((out_dir / f"halomesh_manifest{suffix}.json").read_text())
            self.assertEqual(top["manifest_version"], sm.MANIFEST_VERSION)
            self.assertEqual(top["world_size"], 3)
            self.assertEqual(top["engram_layout"], sm.engram_layout_json(spec))
            rank_manifests = []
            for r in range(3):
                raw = (out_dir / f"rank{r}{suffix}.manifest.json").read_bytes()
                self.assertEqual(
                    hashlib.sha256(raw).hexdigest(), top["rank_manifests"][r]["sha256"]
                )
                rank_manifests.append(json.loads(raw))
            # Offsets are decimal strings, tensors sorted in ASCII order, section files exact size.
            for r in range(3):
                m = rank_manifests[r]
                names = [e["name"] for e in m["tensors"]]
                self.assertEqual(names, sorted(names, key=lambda s: s.encode("ascii")))
                for e in m["tensors"]:
                    self.assertIsInstance(e["destination"]["offset"], str)
                    self.assertIsInstance(e["destination"]["length"], str)
                    self.assertIsInstance(e["source"]["offset"], str)
                    self.assertEqual(int(e["destination"]["offset"]) % sm.ALIGNMENT_BYTES, 0)
                    self.assertIsInstance(e["slices"], list)
                    for sl in e["slices"]:
                        self.assertIsInstance(sl["origin"], str)
                        self.assertIsInstance(sl["extent"], str)
                        self.assertEqual(len(sl["source_slice_sha256"]), 64)
                for section, info in m["sections"].items():
                    path = out_dir / info["file"]
                    self.assertEqual(path.stat().st_size, int(info["size"]))
                    entries = [e for e in m["tensors"] if e["section"] == section]
                    max_end = max(
                        int(e["destination"]["offset"])
                        + int(e["destination"].get("stored_length", e["destination"]["length"]))
                        for e in entries
                    )
                    self.assertEqual(max_end, path.stat().st_size)
                    dense = [e for e in entries if sm._is_routed_tensor(e["name"]) is False]
                    routed = [e for e in entries if sm._is_routed_tensor(e["name"])]
                    if dense and routed and section == "text":
                        self.assertEqual(int(min(e["destination"]["offset"] for e in dense)), 0)
                        self.assertLess(
                            max(int(e["destination"]["offset"]) for e in dense),
                            min(int(e["destination"]["offset"]) for e in routed),
                        )
            # Engram balanced columns and 4K packed rows.
            for layer in plan.engram_layers:
                for r in range(3):
                    rp = layer.rank_plans[r]
                    self.assertEqual(len(rp.columns), 8)
                    rows_from_cols = sum(c.prime for c in rp.columns)
                    self.assertEqual(rows_from_cols, rp.local_rows)
                    for a, b in zip(rp.columns, rp.columns[1:]):
                        self.assertLess(a.col, b.col)
                        self.assertEqual(a.local_row_start + a.prime, b.local_row_start)
                    self.assertEqual(rp.file_size % 4096, 0)
                    # Spot-check first block: used slots have 8 zero pad bytes, rest zero.
                    path = out_dir / f"rank{r}.engram.layer{layer.layer_id}.bin"
                    block = path.read_bytes()[:4096]
                    first_col = rp.columns[0]
                    global_first = first_col.offset
                    w_src = ckpt.tensors[layer.weight_meta.name]
                    read_w = sm.FileReader(ckpt.model_dir)
                    try:
                        expected_w = read_w.pread(
                            w_src.source_file, 256, w_src.abs_offset + global_first * 256
                        )
                        expected_s = read_w.pread(
                            layer.scale_meta.source_file,
                            8,
                            layer.scale_meta.abs_offset + global_first * 8,
                        )
                    finally:
                        read_w.close()
                    self.assertEqual(block[0:256], expected_w)
                    self.assertEqual(block[256:264], expected_s)
                    self.assertEqual(block[264:272], b"\x00" * 8)
                    self.assertEqual(block[4080:4096], b"\x00" * 16)

            result = sm.verify_shards(spec, ckpt, out_dir, verbose=False)
            self.assertTrue(result["verified"])
            self.assertEqual(result["tensors"], len(plan.tensors))
            self.assertEqual(result["engram_layers"], len(plan.engram_layers))

            # Tamper with one rank section byte: verify must fail fast.
            first_section = next(iter(rank_manifests[0]["sections"].values()))
            file_path = out_dir / first_section["file"]
            original = file_path.read_bytes()
            corrupted = bytearray(original)
            corrupted[0] ^= 0xFF
            file_path.write_bytes(bytes(corrupted))
            with self.assertRaises(sm.ShardError):
                sm.verify_shards(spec, ckpt, out_dir, verbose=False)
            file_path.write_bytes(original)

            # Tamper with an Engram packed file: verify must fail fast.
            if plan.engram_layers:
                layer = plan.engram_layers[0]
                epath = out_dir / f"rank0.engram.layer{layer.layer_id}.bin"
                orig = epath.read_bytes()
                mod = bytearray(orig)
                mod[0] ^= 0xFF
                epath.write_bytes(bytes(mod))
                with self.assertRaises(sm.ShardError):
                    sm.verify_shards(spec, ckpt, out_dir, verbose=False)
                epath.write_bytes(orig)

            # Self-check restored files verify again.
            sm.verify_shards(spec, ckpt, out_dir, verbose=False)
            return rank_manifests

    def test_tiny_target_roundtrip_and_verify(self) -> None:
        spec = sm.tiny_target_spec()
        tensors = tiny_target_tensors(spec)
        manifests = self._shard_and_verify(spec, tensors)
        # Attention group rotation: layer 1 special rank is rank 1 with 2 groups.
        layer1 = next(
            e for e in manifests[1]["tensors"] if e["name"] == "layers.1.attn.wq_b.weight"
        )
        layer0_rank0 = next(
            e for e in manifests[0]["tensors"] if e["name"] == "layers.1.attn.wq_b.weight"
        )
        self.assertEqual(int(layer1["destination"]["length"]), 2 * 32 * spec.q_lora * 2)
        self.assertEqual(int(layer0_rank0["destination"]["length"]), 3 * 32 * spec.q_lora * 2)
        # Engram wkv slice chunks: 8 per rank, each 256 columns.
        wkv = next(
            e
            for e in manifests[0]["tensors"]
            if e["name"] == "layers.1.engram.wkv.weight"
        )
        self.assertEqual(len(wkv["slices"]), 8)
        self.assertTrue(all(int(sl["extent"]) == 256 for sl in wkv["slices"]))
        self.assertEqual(int(wkv["local_shape"][1]), 8 * 256)
        wkv_scale = next(
            e
            for e in manifests[0]["tensors"]
            if e["name"] == "layers.1.engram.wkv.scale"
        )
        self.assertEqual(len(wkv_scale["slices"]), 8)
        self.assertTrue(all(int(sl["extent"]) == 8 for sl in wkv_scale["slices"]))
        self.assertEqual(int(wkv_scale["local_shape"][1]), 8 * 8)
        self.assertEqual(set(manifests[0]["sections"]), {"text", "mtp", "vision"})
        self.assertTrue(
            {"file", "file_sha256", "columns", "packed_weight_sha256", "packed_scale_sha256"}
            <= set(manifests[0]["engram_layers"][0].keys())
        )

    def test_tiny_dfly2_roundtrip_and_verify(self) -> None:
        spec = sm.tiny_dfly2_spec()
        tensors = tiny_dfly2_tensors(spec)
        manifests = self._shard_and_verify(spec, tensors)
        # Hidden correction is group layer 0: rank 0 gets 2 groups.
        wq = next(
            e
            for e in manifests[0]["tensors"]
            if e["name"] == "model.hidden_correction.attention.wq_b.weight"
        )
        wq_r1 = next(
            e
            for e in manifests[1]["tensors"]
            if e["name"] == "model.hidden_correction.attention.wq_b.weight"
        )
        self.assertLess(int(wq["destination"]["length"]), int(wq_r1["destination"]["length"]))
        # block_gate rows follow the same group split.
        bg0 = next(
            e
            for e in manifests[0]["tensors"]
            if e["name"] == "model.hidden_correction.attention.block_gate.weight"
        )
        self.assertEqual(int(bg0["slices"][0]["extent"]), 2 * 2)  # heads_per_group * 2 groups

    def test_live_dfly2_header_dry_run(self) -> None:
        if REAL_DFLY2_DIR is None or not REAL_DFLY2_DIR.is_dir():
            self.skipTest("HALOMESH_TEST_DFLY2_DIR not set")
        cmd = [
            sys.executable,
            str(OPS_DIR / "shard_model.py"),
            "--model-dir",
            str(REAL_DFLY2_DIR),
            "--dfly2",
            "--dry-run",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["mode"], "dfly2")
        self.assertEqual(summary["tensor_count"], 2392)
        self.assertEqual(summary["unique_payload_bytes"], "8847248264")

    def test_tiny_dspine2_roundtrip_and_verify(self) -> None:
        spec = sm.tiny_dspine2_spec()
        tensors = tiny_dspine2_tensors(spec)
        manifests = self._shard_and_verify(spec, tensors)
        # Verify row/col TP symmetry on aux_hidden_fusion and tail_gate/down.
        aux_down = next(
            e for e in manifests[0]["tensors"] if e["name"] == "aux_hidden_fusion.down.weight"
        )
        aux_up = next(
            e for e in manifests[0]["tensors"] if e["name"] == "aux_hidden_fusion.up.weight"
        )
        self.assertEqual(aux_down["axis"], "row")
        self.assertEqual(aux_up["axis"], "col")
        self.assertEqual(aux_down["local_shape"][0], aux_up["local_shape"][1])
        tail_gate = next(
            e for e in manifests[0]["tensors"] if e["name"] == "selected_prefix_bridge.tail_gate_proj.weight"
        )
        tail_down = next(
            e for e in manifests[0]["tensors"] if e["name"] == "selected_prefix_bridge.tail_down_proj.weight"
        )
        self.assertEqual(tail_gate["axis"], "row")
        self.assertEqual(tail_down["axis"], "col")
        self.assertEqual(tail_gate["local_shape"][0], tail_down["local_shape"][1])
        # Also verify packed HMU2 + ZIP3 bit-exact roundtrip.
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            model = write_safetensors_set(root / "model", tensors, data_fn=structured_data)
            ckpt = sm.Checkpoint(model)
            out = root / "packed"
            sm.shard_checkpoint(
                spec, ckpt, sm.build_plan(spec, ckpt), out, verbose=False,
                pack_hmu2=True, pack_zip3=True,
            )
            res = sm.verify_shards(spec, ckpt, out, verbose=False)
            self.assertTrue(res["verified"])
            self.assertEqual(res["tensors"], len(tensors))
            self.assertTrue((out / "rank0.dspine2.hmidx").is_file())
            # Incomplete DSpine2 checkpoints must fail during planning.
            for omit in (
                "mtp.1.attn.q_norm.weight",
                "mtp.1.ffn.experts.0.w3.scale",
                "mtp.2.hc_ffn_fn",
            ):
                bad = {k: v for k, v in tensors.items() if k != omit}
                bad_dir = write_safetensors_set(root / f"bad-{omit}", bad)
                with self.assertRaises(sm.ShardError):
                    sm.build_plan(spec, sm.Checkpoint(bad_dir))

    def test_live_dspine2_header_dry_run(self) -> None:
        if REAL_DSPINE2_DIR is None or not REAL_DSPINE2_DIR.is_dir():
            self.skipTest("HALOMESH_TEST_DSPINE2_DIR not set")
        cmd = [
            sys.executable,
            str(OPS_DIR / "shard_model.py"),
            "--model-dir",
            str(REAL_DSPINE2_DIR),
            "--dspine2",
            "--dry-run",
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        summary = json.loads(proc.stdout)
        self.assertEqual(summary["mode"], "dspine2")
        self.assertEqual(summary["tensor_count"], 2456)
        self.assertEqual(summary["unique_payload_bytes"], "8335528876")
        self.assertEqual(
            [r["resident_payload_bytes"] for r in summary["ranks"]],
            ["2813001324", "2806251116", "2803727916"],
        )
        self.assertEqual(summary["engram_layout"]["layers"], [])

    def test_real_target_plan_matches_reference_totals(self) -> None:
        if REAL_TARGET_DIR is None:
            self.skipTest("HALOMESH_TEST_TARGET_DIR not set")
        index_path = REAL_TARGET_DIR / "model.safetensors.index.json"
        if not index_path.is_file():
            self.skipTest("target index not present")
        index = json.loads(index_path.read_text())
        spec = sm.real_target_spec()
        H = spec.hidden
        V = spec.vocab
        G = spec.o_groups
        grp = spec.group_rows
        q_out = spec.q_out
        o_out = spec.o_out
        inter = spec.moe_inter

        shapes: dict[str, tuple[str, tuple[int, ...]]] = {}
        shapes["embed.weight"] = ("BF16", (V, H))
        shapes["head.weight"] = ("BF16", (V, H))
        shapes["norm.weight"] = ("BF16", (H,))
        for n in ("image_start", "image_end", "image_newline"):
            shapes[n] = ("BF16", (H,))
        shapes["aligner.w1.bias"] = ("BF16", (H,))
        shapes["aligner.w1.weight"] = ("BF16", (H, spec.vision_dim * 9))
        shapes["aligner.w2.bias"] = ("BF16", (H,))
        shapes["aligner.w2.weight"] = ("BF16", (H, H))
        shapes["vision.norm.weight"] = ("BF16", (spec.vision_dim,))
        shapes["vision.patch_embed.proj.bias"] = ("BF16", (spec.vision_dim,))
        shapes["vision.patch_embed.proj.weight"] = ("BF16", (spec.vision_dim, spec.vision_patch_dim))
        for b in range(spec.vision_blocks):
            p = f"vision.blocks.{b}."
            shapes[p + "attn.wo.bias"] = ("BF16", (spec.vision_dim,))
            shapes[p + "attn.wo.weight"] = ("BF16", (spec.vision_dim, spec.vision_dim))
            shapes[p + "attn.wqkv.bias"] = ("BF16", (3 * spec.vision_dim,))
            shapes[p + "attn.wqkv.weight"] = ("BF16", (3 * spec.vision_dim, spec.vision_dim))
            shapes[p + "mlp.w1.weight"] = ("BF16", (spec.vision_mlp_dim, spec.vision_dim))
            shapes[p + "mlp.w2.weight"] = ("BF16", (spec.vision_dim, spec.vision_mlp_dim // 2))
            shapes[p + "norm1.weight"] = ("BF16", (spec.vision_dim,))
            shapes[p + "norm2.weight"] = ("BF16", (spec.vision_dim,))

        def attn(prefix: str, text_layer: bool) -> None:
            p = prefix + "attn."
            if text_layer:
                shapes[p + "wq_b.weight"] = ("BF16", (q_out, spec.q_lora))
                shapes[p + "wo_a.weight"] = ("F8_E4M3", (o_out, grp))
                shapes[p + "wo_a.scale"] = ("F8_E8M0", (o_out // 32, grp // 32))
                shapes[p + "wo_b.weight"] = ("BF16", (H, o_out))
                shapes[p + "wq_a.weight"] = ("BF16", (spec.q_lora, H))
                shapes[p + "wkv.weight"] = ("BF16", (spec.wkv_dim, H))
            else:
                shapes[p + "wq_b.weight"] = ("F8_E4M3", (q_out, spec.q_lora))
                shapes[p + "wq_b.scale"] = ("F8_E8M0", (q_out // 32, spec.q_lora // 32))
                shapes[p + "wo_a.weight"] = ("F8_E4M3", (o_out, grp))
                shapes[p + "wo_a.scale"] = ("F8_E8M0", (o_out // 32, grp // 32))
                shapes[p + "wo_b.weight"] = ("F8_E4M3", (H, o_out))
                shapes[p + "wo_b.scale"] = ("F8_E8M0", (H // 32, o_out // 32))
                shapes[p + "wq_a.weight"] = ("F8_E4M3", (spec.q_lora, H))
                shapes[p + "wq_a.scale"] = ("F8_E8M0", (spec.q_lora // 32, H // 32))
                shapes[p + "wkv.weight"] = ("F8_E4M3", (spec.wkv_dim, H))
                shapes[p + "wkv.scale"] = ("F8_E8M0", (spec.wkv_dim // 32, H // 32))
            shapes[p + "attn_sink"] = ("F32", (spec.num_heads,))
            shapes[p + "q_norm.weight"] = ("BF16", (spec.q_lora,))
            shapes[p + "kv_norm.weight"] = ("BF16", (spec.wkv_dim,))

        def ffn(prefix: str, nexp: int) -> None:
            p = prefix
            shapes[p + "ffn_norm.weight"] = ("BF16", (H,))
            shapes[p + "ffn.gate.weight"] = ("BF16", (nexp, H))
            shapes[p + "ffn.gate.bias"] = ("F32", (nexp,))
            shapes[p + "ffn.gate.bias_vl"] = ("F32", (nexp,))
            for w in ("w1", "w3"):
                shapes[p + f"ffn.shared_experts.{w}.weight"] = ("F8_E4M3", (inter, H))
                shapes[p + f"ffn.shared_experts.{w}.scale"] = ("F8_E8M0", (inter // 32, H // 32))
            shapes[p + "ffn.shared_experts.w2.weight"] = ("F8_E4M3", (H, inter))
            shapes[p + "ffn.shared_experts.w2.scale"] = ("F8_E8M0", (H // 32, inter // 32))
            for e in range(nexp):
                ep = p + f"ffn.experts.{e}."
                shapes[ep + "w1.weight"] = ("I8", (inter, H // 2))
                shapes[ep + "w1.scale"] = ("F8_E8M0", (inter, H // 32))
                shapes[ep + "w3.weight"] = ("I8", (inter, H // 2))
                shapes[ep + "w3.scale"] = ("F8_E8M0", (inter, H // 32))
                shapes[ep + "w2.weight"] = ("I8", (H, inter // 2))
                shapes[ep + "w2.scale"] = ("F8_E8M0", (H, inter // 32))
            for n in ("hc_attn_base", "hc_attn_fn", "hc_attn_scale", "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"):
                shp = (24,) if n.endswith("base") else (24, spec.hc_mult * H) if n.endswith("fn") else (3,)
                shapes[p + n] = ("F32", shp)

        for l in range(spec.text_layers):
            prefix = f"layers.{l}."
            attn(prefix, True)
            ffn(prefix, spec.text_experts)
            shapes[prefix + "attn_norm.weight"] = ("BF16", (H,))
            shapes[prefix + "attn.compressor.norm.weight"] = ("BF16", (spec.wkv_dim,))
            shapes[prefix + "attn.compressor.wgate.weight"] = ("BF16", (spec.wkv_dim, H))
            shapes[prefix + "attn.compressor.wkv.weight"] = ("BF16", (spec.wkv_dim, H))
            shapes[prefix + "attn.indexer.k_norm.weight"] = ("BF16", (spec.indexer_dim,))
            shapes[prefix + "attn.indexer.weights_proj.weight"] = ("BF16", (spec.indexer_heads, H))
            shapes[prefix + "attn.indexer.wk.weight"] = ("BF16", (spec.indexer_dim, spec.wkv_dim))
            shapes[prefix + "attn.indexer.wq_b.weight"] = ("F8_E4M3", (spec.indexer_heads * spec.indexer_dim, spec.q_lora))
            shapes[prefix + "attn.indexer.wq_b.scale"] = ("F8_E8M0", (spec.indexer_heads * spec.indexer_dim // 32, spec.q_lora // 32))
        for lid in spec.engram_layer_ids:
            idx = spec.engram_layer_ids.index(lid)
            rows = spec.engram_num_embeddings[idx]
            engram_out = H * (spec.hc_mult + 1)
            p = f"layers.{lid}.engram."
            shapes[p + "embed.weight"] = ("F8_E4M3", (rows, 256))
            shapes[p + "embed.scale"] = ("F8_E8M0", (rows, 8))
            shapes[p + "wkv.weight"] = ("F8_E4M3", (engram_out, 24 * 256))
            shapes[p + "wkv.scale"] = ("F8_E8M0", (engram_out // 32, 24 * 8))
            shapes[p + "q_weight"] = ("BF16", (spec.hc_mult, H))
            shapes[p + "k_weight"] = ("BF16", (spec.hc_mult, H))
        for i in range(spec.mtp_layers):
            prefix = f"mtp.{i}."
            attn(prefix, False)
            ffn(prefix, spec.mtp_experts)
            shapes[prefix + "attn_norm.weight"] = ("BF16", (H,))
            shapes[prefix + "norm.weight"] = ("BF16", (H,))
            if i == 0:
                total_in = spec.mtp_layers * H
                shapes[prefix + "main_proj.weight"] = ("F8_E4M3", (H, total_in))
                shapes[prefix + "main_proj.scale"] = ("F8_E8M0", (H // 32, total_in // 32))
                shapes[prefix + "main_norm.weight"] = ("BF16", (H,))
            if i == spec.mtp_layers - 1:
                shapes[prefix + "markov_head.embed.weight"] = ("BF16", (V, spec.markov_dim))
                shapes[prefix + "markov_head.head.weight"] = ("BF16", (V, spec.markov_dim))
                shapes[prefix + "confidence_head.proj.weight"] = ("BF16", (1, H + spec.markov_dim))

        weight_map = index["weight_map"]
        missing_shapes = sorted(set(weight_map) - set(shapes))
        self.assertEqual(missing_shapes[:5], [])
        metas = {}
        for name in weight_map:
            dtype, shape = shapes[name]
            length = 1
            for d in shape:
                length *= d
            length *= sm.DTYPE_BYTES[dtype]
            metas[name] = sm.TensorMeta(
                name=name,
                dtype=dtype,
                stored_shape=tuple(shape),
                source_file=weight_map[name],
                source_file_size=0,
                data_offset=0,
                header_bytes=0,
                abs_offset=0,
                length=length,
            )
        fake_ckpt = type("FakeCkpt", (), {"tensors": metas})()
        plan = sm.build_plan(spec, fake_ckpt)
        summary = sm.summarize_plan(plan)
        self.assertEqual(summary["tensor_count"], 95925)
        self.assertEqual(summary["resident_tensor_count"], 95921)
        self.assertEqual(summary["engram_table_tensor_count"], 4)
        self.assertEqual(
            [r["resident_payload_bytes"] for r in summary["ranks"]],
            ["103777537570", "103792139516", "103769891514"],
        )
        self.assertEqual(
            sum(tp.source_length for tp in plan.tensors.values()),
            311246800200,
        )


if __name__ == "__main__":
    unittest.main()
