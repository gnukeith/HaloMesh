#!/usr/bin/env python3
"""synth.py - strictly synthetic tiny GGUF fixtures with real payload bytes.

Every byte written here is produced by this study from a role tag; no real
weight, no real checkpoint and no conversion of any supplied artifact is
involved.  The fixtures exist to prove that the validator discriminates, not
to say anything about any model's values.

Two declaration styles are produced from the same tiny geometry:
  "manifest" - what a publisher binding manifest could describe: one declared
               tensor per native slot, native dtypes, split conv1d, retention
               logits present.
  "variant"  - the naming and dtypes this study observed in the supplied
               OBLITERATUS captures: fused conv1d, F32 glue, no retention
               logit, an extra hyper-connection mix tensor, MXFP4 slabs.
"""

from __future__ import annotations

import hashlib
import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import contracts as C
import ggufdecl
import validator as V

TINY_PARAMS = {
    "dim": 64, "n_layers": 5, "vocab_size": 32, "n_heads": 4, "head_dim": 16,
    "n_kv_heads": 1, "hidden_dim": 96, "hybrid_layer_pattern": "M*EM-",
    "tied_embeddings": False, "rope_theta": 10000.0, "norm_eps": 1e-5,
    "max_position_embeddings": 128,
    "moe": {"num_experts": 4, "expert_hidden_dim": 128, "expert_latent_dim": 64,
            "num_shared_experts": 1, "num_experts_per_tok": 2, "routed_scale": 1.0},
    "dsa": {"n_heads": 2, "head_dim": 16},
    "gdp": {"n_qk_heads": 2, "n_v_heads": 2, "qk_head_dim": 8, "v_head_dim": 8,
            "num_householder": 1, "conv_kernel_size": 4},
    "residual": {"wide_residual": {"num_residuals": 3}},
    "mtp": {"n_layers": 0},
}

# ggml ids the builder may lay out but the validator must refuse.
BUILD_ONLY_TYPES = {12: ("Q4_K", 256, 144), 24: ("I8", 1, 1)}

# Split conv1d and retention-logit entries a publisher manifest could supply.
MANIFEST_EXTRA = [
    ("ssm_q_conv1d.weight", "attention.q_conv1d.weight", "1:1"),
    ("ssm_k_conv1d.weight", "attention.k_conv1d.weight", "1:1"),
    ("ssm_v_conv1d.weight", "attention.v_conv1d.weight", "1:1"),
    ("hc_attn_retention.weight", "attention_connection.writer.discount.retention_logit", "1:1"),
    ("hc_ffn_retention.weight", "ffn_connection.writer.discount.retention_logit", "1:1"),
]
MANIFEST_MAP = [e for e in V.CANDIDATE_MAP
                if e[0] not in ("ssm_conv1d.weight", "hc_attn_mix.weight",
                                "hc_ffn_mix.weight")] + MANIFEST_EXTRA

# declared ggml type per gguf suffix in the observed variant style
VARIANT_TYPES = {
    "attn_norm.weight": 0, "ffn_norm.weight": 0, "ssm_norm.weight": 0,
    "ssm_a.weight": 0, "ssm_dt.bias": 0, "ssm_conv1d.weight": 0,
    "hc_attn_read.weight": 0, "hc_attn_write.weight": 0, "hc_attn_mix.weight": 0,
    "hc_ffn_read.weight": 0, "hc_ffn_write.weight": 0, "hc_ffn_mix.weight": 0,
    "hc_moe_read.weight": 0, "ffn_gate_inp.weight": 0, "exp_probs_b.bias": 0,
    "ffn_routed_norm.weight": 0, "ffn_pre_exp_norm.weight": 0,
    "indexer.proj.weight": 0, "indexer.k_norm.weight": 0, "indexer.k_norm.bias": 0,
    "indexer.q_norm.weight": 0, "indexer.q_norm.bias": 0,
}


def wire_size(dims: Sequence[int], type_id: int) -> int:
    if type_id in ggufdecl.GGML_TYPES:
        _n, blk, bsz = ggufdecl.GGML_TYPES[type_id]
    else:
        _n, blk, bsz = BUILD_ONLY_TYPES[type_id]
    if dims[0] % blk:
        raise ValueError(f"ne0 {dims[0]} not a multiple of block {blk}")
    rest = 1
    for d in dims[1:]:
        rest *= d
    return (dims[0] // blk) * bsz * rest


def _stream(tag: str, nbytes: int) -> bytes:
    out = bytearray()
    i = 0
    while len(out) < nbytes:
        out += hashlib.sha256(f"{tag}:{i}".encode()).digest()
        i += 1
    return bytes(out[:nbytes])


def bf16_payload(tag: str, count: int, scale: float = 1.0) -> bytes:
    """Deterministic values that are exact in BF16 and stay exact when scaled."""
    raw = _stream(tag, count)
    out = bytearray()
    for i in range(count):
        v = float((raw[i] % 16) - 8) * scale
        out += struct.pack("<f", v)[2:]
    return bytes(out)


def f32_payload(tag: str, count: int) -> bytes:
    raw = _stream(tag, count * 4)
    return raw


def u8_payload(tag: str, count: int) -> bytes:
    return _stream(tag, count)


def mxfp4_payload(tag: str, dims: Sequence[int]) -> bytes:
    nblocks = dims[0] // 32
    per_row = nblocks * 17
    rows = 1
    for d in dims[1:]:
        rows *= d
    return _stream(tag, per_row * rows)


class Builder:
    def __init__(self, alignment: int = 32):
        self.alignment = alignment
        self.kvs: List[Tuple[str, int, object]] = []
        self.tensors: List[Tuple[str, Tuple[int, ...], int, bytes]] = []

    def kv(self, key: str, vtype: int, value):
        self.kvs.append((key, vtype, value))
        return self

    def u32(self, key, v): return self.kv(key, ggufdecl.VT_UINT32, v)
    def i32(self, key, v): return self.kv(key, ggufdecl.VT_INT32, v)
    def u16(self, key, v): return self.kv(key, ggufdecl.VT_UINT16, v)
    def f32(self, key, v): return self.kv(key, ggufdecl.VT_FLOAT32, v)
    def boolean(self, key, v): return self.kv(key, ggufdecl.VT_BOOL, bool(v))
    def string(self, key, v): return self.kv(key, ggufdecl.VT_STRING, v)
    def array(self, key, etype, values): return self.kv(key, ggufdecl.VT_ARRAY, (etype, list(values)))

    def tensor(self, name: str, dims: Sequence[int], type_id: int, payload: bytes):
        if len(payload) != wire_size(dims, type_id):
            raise ValueError(f"{name}: payload {len(payload)} != wire size "
                             f"{wire_size(dims, type_id)}")
        self.tensors.append((name, tuple(dims), type_id, payload))
        return self

    def _encode_kv(self, key: str, vtype: int, value) -> bytes:
        out = bytearray()
        kb = key.encode()
        out += struct.pack("<Q", len(kb)) + kb
        out += struct.pack("<I", vtype)
        if vtype == ggufdecl.VT_STRING:
            b = value.encode()
            out += struct.pack("<Q", len(b)) + b
        elif vtype == ggufdecl.VT_ARRAY:
            etype, values = value
            out += struct.pack("<I", etype) + struct.pack("<Q", len(values))
            for v in values:
                if etype == ggufdecl.VT_STRING:
                    b = v.encode()
                    out += struct.pack("<Q", len(b)) + b
                else:
                    out += _encode_scalar(etype, v)
        else:
            out += _encode_scalar(vtype, value)
        return bytes(out)

    def build(self, path: str, truncate_to: Optional[int] = None) -> dict:
        header = bytearray()
        header += struct.pack("<I", ggufdecl.MAGIC)
        header += struct.pack("<I", ggufdecl.SUPPORTED_VERSION)
        header += struct.pack("<Q", len(self.tensors))
        header += struct.pack("<Q", len(self.kvs))
        for key, vtype, value in self.kvs:
            header += self._encode_kv(key, vtype, value)
        offsets = []
        cursor = 0
        for name, dims, type_id, payload in self.tensors:
            nb = name.encode()
            header += struct.pack("<Q", len(nb)) + nb
            header += struct.pack("<I", len(dims))
            for d in dims:
                header += struct.pack("<Q", d)
            header += struct.pack("<I", type_id)
            header += struct.pack("<Q", cursor)
            offsets.append(cursor)
            cursor += len(payload)
        pad = (-len(header)) % self.alignment
        header += b"\x00" * pad
        data_offset = len(header)
        blob = bytearray(header)
        for _name, _dims, _type, payload in self.tensors:
            blob += payload
        if truncate_to is not None:
            blob = blob[:truncate_to]
        os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
        with open(path, "wb") as fh:
            fh.write(bytes(blob))
        return {"path": path, "data_offset": data_offset, "file_size": len(blob),
                "tensors": len(self.tensors), "kvs": len(self.kvs)}


def _encode_scalar(vtype: int, v) -> bytes:
    fmt = {ggufdecl.VT_UINT8: "<B", ggufdecl.VT_INT8: "<b", ggufdecl.VT_UINT16: "<H",
           ggufdecl.VT_INT16: "<h", ggufdecl.VT_UINT32: "<I", ggufdecl.VT_INT32: "<i",
           ggufdecl.VT_FLOAT32: "<f", ggufdecl.VT_BOOL: "<B", ggufdecl.VT_UINT64: "<Q",
           ggufdecl.VT_INT64: "<q", ggufdecl.VT_FLOAT64: "<d"}[vtype]
    return struct.pack(fmt, v)


# --------------------------------------------------------------------------
# fixture construction
# --------------------------------------------------------------------------
def tiny_geometry() -> Tuple[C.NativeGeometry, List[C.Group]]:
    geo = C.NativeGeometry.from_params(TINY_PARAMS, source="work/me9/synth.py TINY_PARAMS")
    geo.validate()
    return geo, C.native_groups(geo.pattern)


def _native_dtype_to_ggml(dt: str) -> int:
    return {"BF16": 30, "F32": 0}[dt]


def _payload_for(tag: str, dims: Sequence[int], type_id: int, scale: float = 1.0) -> bytes:
    n = 1
    for d in dims:
        n *= d
    if type_id == 30:
        return bf16_payload(tag, n, scale)
    if type_id == 0:
        return f32_payload(tag, n)
    if type_id == 39:
        return mxfp4_payload(tag, dims)
    return u8_payload(tag, wire_size(dims, type_id))


def block_declarations(geo: C.NativeGeometry, groups: List[C.Group], mixer_index: int,
                       name_map, style: str) -> Tuple[List[tuple], Dict[str, str]]:
    """Return (declarations, oracle) for one block."""
    mixers = [g for g in groups if g.is_mixer]
    g = mixers[mixer_index]
    L = f"layers.{g.leader}."
    dense = next((c for c in groups if c.char == "-" and c.leader == g.leader + 1), None)
    expected: Dict[str, C.Expected] = {}
    for e in C.expected_group_tensors(geo, g):
        expected[e.name] = e
    if dense is not None:
        for e in C.expected_group_tensors(geo, dense):
            expected[e.name] = e
    nat_index, gg_index, fam_index = V.index_map(name_map)

    def lookup(suffix):
        if suffix in nat_index:
            return nat_index[suffix]
        for rx, g, rel in fam_index:
            if isinstance(rx, str):
                if suffix == rx:
                    return (g, rel)
            elif rx.match(suffix):
                return (g, rel)
        return None

    decls: List[tuple] = []
    oracle: Dict[str, str] = {}
    emitted = set()
    for name, e in sorted(expected.items()):
        suffix = V._suffix_of(name, L)
        mapped = lookup(suffix) if suffix else None
        if mapped is None:
            continue
        gguf_suffix, rel = mapped
        if rel == "1:1":
            type_id = _native_dtype_to_ggml(e.dtype)
            if style == "variant":
                type_id = VARIANT_TYPES.get(gguf_suffix, type_id)
            dims = tuple(reversed(e.shape))
            tag = f"role:{name}"
            payload = _payload_for(tag, dims, type_id)
            decls.append((f"blk.{mixer_index}.{gguf_suffix}", dims, type_id, payload, tag))
            oracle[name] = hashlib.sha256(payload).hexdigest()
            emitted.add(gguf_suffix)
        elif gguf_suffix in emitted:
            continue
        elif rel == "1:N":
            emitted.add(gguf_suffix)
            names = gg_index[gguf_suffix]
            rows = sum(expected[L + x].shape[0] for x in names if L + x in expected)
            cols = expected[L + names[0]].shape[1]
            type_id = VARIANT_TYPES.get(gguf_suffix, 0) if style == "variant" else 30
            dims = (cols, rows)
            payload = _payload_for(f"role:fused:{gguf_suffix}", dims, type_id)
            decls.append((f"blk.{mixer_index}.{gguf_suffix}", dims, type_id, payload,
                          f"fused:{gguf_suffix}"))
        elif rel == "container":
            emitted.add(gguf_suffix)
            fam = gg_index[gguf_suffix]
            up = "w1" in fam[0]
            dims = ((geo.expert_latent, geo.expert_hidden, geo.n_experts) if up
                    else (geo.expert_hidden, geo.expert_latent, geo.n_experts))
            payload = mxfp4_payload(f"role:slab:{gguf_suffix}", dims)
            decls.append((f"blk.{mixer_index}.{gguf_suffix}", dims, 39, payload,
                          f"slab:{gguf_suffix}"))
    if style == "variant":
        for suffix, dims in (("hc_attn_mix.weight", (3, 3)), ("hc_ffn_mix.weight", (3, 3))):
            if g.is_mixer:
                payload = f32_payload(f"role:extra:{suffix}", 9)
                decls.append((f"blk.{mixer_index}.{suffix}", dims, 0, payload, f"extra:{suffix}"))
    return decls, oracle


def build_fixture(path: str, style: str = "manifest", name_map=None,
                  blocks: Sequence[int] = (0, 1, 2), mutate=None) -> dict:
    """Write one synthetic shard containing the requested blocks."""
    geo, groups = tiny_geometry()
    name_map = name_map if name_map is not None else (
        MANIFEST_MAP if style == "manifest" else V.CANDIDATE_MAP)
    b = Builder()
    mixers = [g for g in groups if g.is_mixer]
    dense_after = {c.leader - 1 for c in groups if c.char == "-"}

    kv_heads = [geo.n_kv_heads if m.char == "*" else 0 for m in mixers]
    ffn_len = [geo.dense_hidden if m.leader in dense_after else 0 for m in mixers]
    exp_len = [geo.expert_hidden if m.moe else 0 for m in mixers]

    b.string("general.architecture", "nemochonk")
    b.string("general.name", "SYNTHETIC TINY FIXTURE - not a checkpoint")
    b.u32("nemochonk.block_count", len(mixers))
    b.u32("nemochonk.context_length", geo.max_position_embeddings)
    b.u32("nemochonk.embedding_length", geo.dim)
    b.u32("nemochonk.attention.head_count", geo.n_heads)
    b.array("nemochonk.attention.head_count_kv", ggufdecl.VT_INT32, kv_heads)
    b.array("nemochonk.feed_forward_length", ggufdecl.VT_INT32, ffn_len)
    b.array("nemochonk.expert_feed_forward_length", ggufdecl.VT_INT32, exp_len)
    b.u32("nemochonk.attention.key_length", geo.head_dim)
    b.u32("nemochonk.attention.value_length", geo.head_dim)
    b.f32("nemochonk.rope.freq_base", geo.rope_theta)
    b.f32("nemochonk.attention.layer_norm_rms_epsilon", geo.norm_eps)
    b.u32("nemochonk.vocab_size", geo.vocab)
    b.u32("nemochonk.expert_count", geo.n_experts)
    b.string("tokenizer.ggml.model", "gpt2")
    b.string("tokenizer.ggml.pre", "synthetic")
    b.array("tokenizer.ggml.tokens", ggufdecl.VT_STRING,
            [f"tok{i}" for i in range(geo.vocab)])
    b.array("tokenizer.ggml.scores", ggufdecl.VT_FLOAT32, [0.0] * geo.vocab)
    b.u32("tokenizer.ggml.bos_token_id", 1)
    b.u32("tokenizer.ggml.eos_token_id", 2)
    b.u32("tokenizer.ggml.unknown_token_id", 0)
    b.u32("tokenizer.ggml.padding_token_id", 3)
    b.u16("split.no", 0)
    b.u16("split.count", 1)
    b.i32("split.tensors.count", 0)   # patched below

    oracle: Dict[str, str] = {}
    all_decls: List[tuple] = []
    for bi in blocks:
        decls, orc = block_declarations(geo, groups, bi, name_map, style)
        all_decls.extend(decls)
        oracle.update(orc)

    # globals
    emb_dims = (geo.dim, geo.vocab)
    all_decls.append(("token_embd.weight", emb_dims, 30,
                      bf16_payload("role:tok_embeddings.weight", geo.dim * geo.vocab),
                      "role:tok_embeddings.weight"))
    all_decls.append(("output.weight", emb_dims, 30,
                      bf16_payload("role:output.weight", geo.dim * geo.vocab),
                      "role:output.weight"))
    all_decls.append(("output_norm.weight", (geo.dim,), 0,
                      f32_payload("role:norm.weight", geo.dim), "role:norm.weight"))
    oracle["tok_embeddings.weight"] = hashlib.sha256(all_decls[-3][3]).hexdigest()
    oracle["output.weight"] = hashlib.sha256(all_decls[-2][3]).hexdigest()
    oracle["norm.weight"] = hashlib.sha256(all_decls[-1][3]).hexdigest()

    if mutate is not None:
        all_decls, oracle, b = mutate(all_decls, oracle, b)

    for name, dims, type_id, payload, _tag in all_decls:
        b.tensor(name, dims, type_id, payload)
    # patch split.tensors.count
    b.kvs = [(k, t, (len(all_decls) if k == "split.tensors.count" else v))
             for k, t, v in b.kvs]
    info = b.build(path)
    info["oracle"] = oracle
    info["style"] = style
    info["blocks"] = list(blocks)
    return info
