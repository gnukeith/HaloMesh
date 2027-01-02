#!/usr/bin/env python3
"""contracts.py - the two declared contracts this study binds against.

native_contract : the required native model contract, derived from
    cycle/public/params.json plus the group rules of the supplied loader
    (cycle/e09/.../hm_ml5_loader.cpp) and cross-checked against the published
    safetensors header captures (cycle/public/flash/*.bin).
obl_contract    : the OBLITERATUS self-contract rules re-implemented from
    cycle/d65/obl_gguf_manifest.hpp, each carrying a file:line citation.

Nothing here reads or interprets payload bytes.  Every rule that comes from a
supplied source keeps its citation so a reviewer can attack it first.
"""

from __future__ import annotations

import json
import os
import struct
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

CYC = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"
ML5_CPP = "e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.cpp"
ML5_H = "e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.h"
D65_HPP = "d65/obl_gguf_manifest.hpp"


def cite(path: str, line: str) -> str:
    return f"{path}:{line}"


# --------------------------------------------------------------------------
# native geometry (params.json)
# --------------------------------------------------------------------------
@dataclass
class NativeGeometry:
    dim: int
    n_layers: int
    vocab: int
    n_heads: int
    head_dim: int
    n_kv_heads: int
    dense_hidden: int
    n_experts: int
    expert_hidden: int
    expert_latent: int
    n_shared_experts: int
    dsa_heads: int
    dsa_head_dim: int
    gdp_qk_heads: int
    gdp_v_heads: int
    gdp_qk_dim: int
    gdp_v_dim: int
    gdp_householder: int
    gdp_conv_k: int
    n_residuals: int
    mtp_layers: int
    pattern: str
    tied_embeddings: bool
    rope_theta: float
    norm_eps: float
    max_position_embeddings: int
    source: str = ""

    @classmethod
    def from_params(cls, doc: dict, source: str = "") -> "NativeGeometry":
        g = doc["gdp"]
        m = doc["moe"]
        d = doc["dsa"]
        return cls(
            dim=doc["dim"], n_layers=doc["n_layers"], vocab=doc["vocab_size"],
            n_heads=doc["n_heads"], head_dim=doc["head_dim"],
            n_kv_heads=doc["n_kv_heads"], dense_hidden=doc["hidden_dim"],
            n_experts=m["num_experts"], expert_hidden=m["expert_hidden_dim"],
            expert_latent=m["expert_latent_dim"],
            n_shared_experts=m["num_shared_experts"],
            dsa_heads=d["n_heads"], dsa_head_dim=d["head_dim"],
            gdp_qk_heads=g["n_qk_heads"], gdp_v_heads=g["n_v_heads"],
            gdp_qk_dim=g["qk_head_dim"], gdp_v_dim=g["v_head_dim"],
            gdp_householder=g["num_householder"], gdp_conv_k=g["conv_kernel_size"],
            n_residuals=doc["residual"]["wide_residual"]["num_residuals"],
            mtp_layers=doc["mtp"]["n_layers"],
            pattern=doc["hybrid_layer_pattern"],
            tied_embeddings=doc["tied_embeddings"],
            rope_theta=doc["rope_theta"], norm_eps=doc["norm_eps"],
            max_position_embeddings=doc["max_position_embeddings"],
            source=source,
        )

    def validate(self) -> None:
        """The loader's own stage-0 rejections (hm_ml5_loader.cpp:216-232)."""
        if len(self.pattern) != self.n_layers:
            raise ValueError("pattern length != n_layers")
        if self.expert_latent % 32 or self.expert_hidden % 32:
            raise ValueError("MXFP4 transport needs expert dims aligned to 32")
        if self.expert_latent % 2 or self.expert_hidden % 2:
            raise ValueError("MXFP4 packing needs even expert dims")
        if self.n_residuals < 1:
            raise ValueError("num_residuals must be >= 1")


# --------------------------------------------------------------------------
# native group rule (hm_ml5_loader.cpp:321-345)
# --------------------------------------------------------------------------
@dataclass
class Group:
    index: int          # group ordinal in pattern order
    leader: int         # pattern position == native "layers.<leader>." prefix
    char: str           # 'M' GDP mixer, '*' MQA mixer, '-' dense-only
    members: int        # 2 when a MoE sublayer follows the mixer

    @property
    def is_mixer(self) -> bool:
        return self.char in ("M", "*")

    @property
    def moe(self) -> bool:
        return self.members == 2


def native_groups(pattern: str) -> List[Group]:
    out: List[Group] = []
    i = 0
    n = len(pattern)
    while i < n:
        c = pattern[i]
        if c in ("M", "*"):
            m = 2 if (i + 1 < n and pattern[i + 1] == "E") else 1
            out.append(Group(len(out), i, c, m))
            i += m
        elif c == "-":
            out.append(Group(len(out), i, c, 1))
            i += 1
        elif c == "E":
            raise ValueError(f"pattern position {i} is 'E' with no preceding mixer")
        else:
            raise ValueError(f"unexpected pattern char {c!r}")
    return out


def mixer_groups(pattern: str) -> List[Group]:
    return [g for g in native_groups(pattern) if g.is_mixer]


# --------------------------------------------------------------------------
# native expected tensors for one group (hm_ml5_loader.cpp:341-561)
# --------------------------------------------------------------------------
@dataclass(frozen=True)
class Expected:
    name: str                  # native published name, "{e}" for expert families
    dtype: str                 # "BF16" | "F32" | "U8"
    shape: Tuple[int, ...]     # native safetensors order
    op: str
    cite: str
    count: int = 1             # >1 only for expert families

    @property
    def is_family(self) -> bool:
        return self.count > 1

    def nbytes(self) -> int:
        itemsize = {"BF16": 2, "F32": 4, "U8": 1}[self.dtype]
        n = 1
        for d in self.shape:
            n *= d
        return n * itemsize


def expected_group_tensors(geo: NativeGeometry, g: Group) -> List[Expected]:
    D, R, H = geo.dim, geo.n_residuals, geo.gdp_householder
    L = f"layers.{g.leader}."
    src = ML5_CPP
    out: List[Expected] = []

    def glue(name, op, n, line):
        out.append(Expected(L + name, "BF16", (n,), op, cite(src, line)))

    def resid3(prefix, line):
        glue(prefix + "reader.read_logit", "resid_read_logit", R, "315")
        glue(prefix + "writer.write_logit", "resid_write_logit", R, "316")
        glue(prefix + "writer.discount.retention_logit", "resid_retention_logit", R, "317")

    if g.is_mixer:
        glue("attention_norm.weight", "attn_norm", D, "349")
        resid3("attention_connection.", "350")

    if g.char == "M":
        qk = geo.gdp_qk_heads * geo.gdp_qk_dim
        vv = geo.gdp_v_heads * geo.gdp_v_dim
        out += [
            Expected(L + "attention.wq.weight", "BF16", (qk, D), "gdp_wq", cite(src, "357-359")),
            Expected(L + "attention.wk.weight", "BF16", (H * qk, D), "gdp_wk", cite(src, "360-362")),
            Expected(L + "attention.wv.weight", "BF16", (H * vv, D), "gdp_wv", cite(src, "363-365")),
            Expected(L + "attention.wo.weight", "BF16", (D, vv), "gdp_wo", cite(src, "366-368")),
            Expected(L + "attention.wo_gate.weight", "BF16", (vv, D), "gdp_wo_gate", cite(src, "369-371")),
            Expected(L + "attention.w_beta.weight", "BF16", (H * geo.gdp_v_heads, D), "gdp_w_beta", cite(src, "372-374")),
            Expected(L + "attention.w_decay.weight", "BF16", (geo.gdp_v_heads, D), "gdp_w_decay", cite(src, "375-377")),
            Expected(L + "attention.q_conv1d.weight", "BF16", (qk, geo.gdp_conv_k), "gdp_q_conv", cite(src, "378-380")),
            Expected(L + "attention.k_conv1d.weight", "BF16", (H * qk, geo.gdp_conv_k), "gdp_k_conv", cite(src, "381-383")),
            Expected(L + "attention.v_conv1d.weight", "BF16", (H * vv, geo.gdp_conv_k), "gdp_v_conv", cite(src, "384-386")),
            Expected(L + "attention.o_norm.weight", "BF16", (vv,), "gdp_o_norm", cite(src, "387-389")),
            Expected(L + "attention.decay.A_log", "BF16", (geo.gdp_v_heads,), "gdp_a_log", cite(src, "390-391")),
            Expected(L + "attention.decay.dt_bias", "BF16", (geo.gdp_v_heads,), "gdp_dt_bias", cite(src, "392-393")),
        ]
    elif g.char == "*":
        q = geo.n_heads * geo.head_dim
        kv = geo.n_kv_heads * geo.head_dim
        out += [
            Expected(L + "attention.wq.weight", "BF16", (q, D), "mqa_wq", cite(src, "399-401")),
            Expected(L + "attention.wk.weight", "BF16", (kv, D), "mqa_wk", cite(src, "402-403")),
            Expected(L + "attention.wv.weight", "BF16", (kv, D), "mqa_wv", cite(src, "404-405")),
            Expected(L + "attention.wo.weight", "BF16", (D, q), "mqa_wo", cite(src, "407-409")),
            Expected(L + "attention.indexer.wq_b.weight", "BF16",
                      (geo.dsa_heads * geo.dsa_head_dim, D), "idx_wq_b", cite(src, "410-412")),
            Expected(L + "attention.indexer.wk.weight", "BF16",
                      (geo.dsa_head_dim, D), "idx_wk", cite(src, "413-415")),
            Expected(L + "attention.indexer.weights_proj.weight", "BF16",
                      (geo.dsa_heads, D), "idx_weights_proj", cite(src, "416-417")),
            Expected(L + "attention.indexer.k_norm.weight", "BF16", (geo.dsa_head_dim,), "idx_knorm_w", cite(src, "418")),
            Expected(L + "attention.indexer.k_norm.bias", "BF16", (geo.dsa_head_dim,), "idx_knorm_b", cite(src, "419")),
            Expected(L + "attention.indexer.q_input_norm.weight", "BF16", (D,), "idx_qnorm_w", cite(src, "420")),
            Expected(L + "attention.indexer.q_input_norm.bias", "BF16", (D,), "idx_qnorm_b", cite(src, "421")),
        ]

    if g.moe:
        glue("ffn_norm.weight", "ffn_norm", D, "425")
        resid3("ffn_connection.", "426")
        out += [
            Expected(L + "gate.weight", "BF16", (geo.n_experts, D), "moe_gate", cite(src, "429-431")),
            Expected(L + "router_biases", "F32", (geo.n_experts,), "moe_router_bias", cite(src, "432-434")),
            Expected(L + "routed_expert_up_proj.weight", "BF16", (D, geo.expert_latent), "moe_latent_up", cite(src, "435-437")),
            Expected(L + "routed_expert_down_proj.weight", "BF16", (geo.expert_latent, D), "moe_latent_down", cite(src, "438-439")),
            Expected(L + "routed_expert_norm.weight", "BF16", (geo.expert_latent,), "moe_latent_norm", cite(src, "440")),
            Expected(L + "shortcut_moe_pre_norm.weight", "BF16", (D,), "moe_shortcut_pre_norm", cite(src, "441")),
            Expected(L + "shortcut_moe_reader.read_logit", "BF16", (R,), "moe_shortcut_read_logit", cite(src, "442")),
            Expected(L + "shared_experts.w1.weight", "BF16", (geo.expert_hidden, D), "shared_w1", cite(src, "444-446")),
            Expected(L + "shared_experts.w2.weight", "BF16", (D, geo.expert_hidden), "shared_w2", cite(src, "447-449")),
        ]
        w1c, w1s = geo.expert_latent // 2, geo.expert_latent // 32
        w2c, w2s = geo.expert_hidden // 2, geo.expert_hidden // 32
        E = L + "experts.{e}."
        out += [
            Expected(E + "w1.weight", "U8", (geo.expert_hidden, w1c), "expert_w1", cite(src, "456-458"), geo.n_experts),
            Expected(E + "w1.weight_scale", "U8", (geo.expert_hidden, w1s), "expert_w1_scale", cite(src, "459-461"), geo.n_experts),
            Expected(E + "w2.weight", "U8", (geo.expert_latent, w2c), "expert_w2", cite(src, "462-464"), geo.n_experts),
            Expected(E + "w2.weight_scale", "U8", (geo.expert_latent, w2s), "expert_w2_scale", cite(src, "465-467"), geo.n_experts),
        ]

    if g.char == "-":
        glue("ffn_norm.weight", "ffn_norm", D, "476")
        resid3("ffn_connection.", "477")
        out += [
            Expected(L + "ffn.ffn.w1.weight", "BF16", (geo.dense_hidden, D), "dense_w1", cite(src, "479-481")),
            Expected(L + "ffn.ffn.w2.weight", "BF16", (D, geo.dense_hidden), "dense_w2", cite(src, "482-484")),
        ]
    return out


# --------------------------------------------------------------------------
# published native declarations (safetensors header captures)
# --------------------------------------------------------------------------
@dataclass
class PublishedTensor:
    name: str
    dtype: str
    shape: Tuple[int, ...]
    capture: str
    data_offsets: Tuple[int, int]


class PublishedHeaders:
    """Header-only safetensors captures: 8-byte LE header length + JSON."""

    def __init__(self, directory: str):
        self.directory = directory
        self.tensors: Dict[str, PublishedTensor] = {}
        self.captures: List[str] = []
        for fn in sorted(os.listdir(directory)):
            path = os.path.join(directory, fn)
            with open(path, "rb") as fh:
                raw = fh.read(8)
                if len(raw) != 8:
                    raise ValueError(f"{fn}: short header length")
                n = struct.unpack("<Q", raw)[0]
                body = fh.read(n)
                if len(body) != n:
                    raise ValueError(f"{fn}: short header body")
            doc = json.loads(body.decode("utf-8"))
            self.captures.append(fn)
            for name, info in doc.items():
                if name == "__metadata__":
                    continue
                if name in self.tensors:
                    raise ValueError(f"duplicate published tensor {name}")
                self.tensors[name] = PublishedTensor(
                    name=name, dtype=info["dtype"],
                    shape=tuple(info["shape"]), capture=fn,
                    data_offsets=tuple(info["data_offsets"]),
                )

    def get(self, name: str) -> Optional[PublishedTensor]:
        return self.tensors.get(name)

    def names_with_prefix(self, prefix: str) -> List[str]:
        return [n for n in self.tensors if n.startswith(prefix)]


# --------------------------------------------------------------------------
# OBLITERATUS self-contract rules (d65/obl_gguf_manifest.hpp)
# --------------------------------------------------------------------------
OBL_EXPECTED_BLOCK_COUNT = 52
OBL_EXPECTED_CONTEXT_LENGTH = 1048576
OBL_EXPECTED_TEXT_SHARDS = 6
OBL_EXPECTED_TEXT_TENSORS = 1348
OBL_EXPECTED_TEXT_BF16 = 506
OBL_EXPECTED_TEXT_F32 = 770
OBL_EXPECTED_TEXT_MXFP4 = 72
OBL_EXPECTED_MXFP4_SLAB_BYTES = 2994733056
OBL_MXFP4_BLOCK_ELEMS = 32
OBL_MXFP4_BLOCK_BYTES = 17
OBL_ROUTED_LATENT = 1536
OBL_ROUTED_INTER = 7168
OBL_ROUTED_EXPERTS = 512
OBL_TEXT_DATA_OFFSETS = (19183840, 1248, 1216, 1248, 26496, 51584)
OBL_MMPROJ_DATA_OFFSET = 18432
OBL_EXPECTED_MMPROJ_TENSORS = 277
OBL_EXPECTED_MMPROJ_BF16 = 212
OBL_EXPECTED_MMPROJ_F32 = 65
OBL_EXPECTED_TEXT_BF16_BYTES = 32500875264
OBL_EXPECTED_TEXT_F32_BYTES = 439603532
OBL_EXPECTED_TEXT_MXFP4_BYTES = 215620780032
OBL_EXPECTED_TEXT_PAYLOAD_BYTES = 248561258828
OBL_EXPECTED_MMPROJ_BF16_BYTES = 3358064640
OBL_EXPECTED_MMPROJ_F32_BYTES = 72456192
OBL_EXPECTED_MMPROJ_PAYLOAD_BYTES = 3430520832
OBL_TEXT_ARCHITECTURE = "nemochonk"
OBL_MMPROJ_ARCHITECTURE = "clip"
OBL_MOE_LAYER_IDS = (3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21, 23, 24, 25,
                     27, 28, 29, 30, 32, 33, 34, 36, 37, 38, 40, 41, 42, 44, 45, 46,
                     48, 49)

OBL_CITES = {
    "block_count": cite(D65_HPP, "89"),
    "context_length": cite(D65_HPP, "90"),
    "text_shards": cite(D65_HPP, "91"),
    "text_tensors": cite(D65_HPP, "92-95"),
    "slab_bytes": cite(D65_HPP, "103"),
    "mxfp4_block": cite(D65_HPP, "123-124"),
    "routed_dims": cite(D65_HPP, "125-127"),
    "moe_ids": cite(D65_HPP, "131-136"),
    "data_offsets": cite(D65_HPP, "115-119"),
    "arch": cite(D65_HPP, "120-121"),
    "mmproj_counts": cite(D65_HPP, "105-107"),
    "text_bytes": cite(D65_HPP, "98-101,1889-1901"),
    "mmproj_bytes": cite(D65_HPP, "108-110,2127-2141"),
    "mmproj_arch": cite(D65_HPP, "119-121"),
    "mmproj_layout": cite(D65_HPP, "1980-1995"),
    "forbidden": cite(D65_HPP, "557-582"),
    "slab_name": cite(D65_HPP, "460-488"),
    "slab_shape": cite(D65_HPP, "967-995"),
    "native_layout": cite(D65_HPP, "1948-1979"),
}

_IDENT_TOKEN_CHARS = set("abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789")
_IDENT_SEPARATORS = set("._-")


def _parse_exact_blk_layer_token(s: str, i: int) -> bool:
    """d65/obl_gguf_manifest.hpp:429-451 - canonical blk.<digits>. token."""
    p = i + 4
    if p >= len(s) or not s[p].isdigit():
        return False
    dstart = p
    layer = 0
    while p < len(s) and s[p].isdigit():
        d = ord(s[p]) - 48
        if layer > (OBL_EXPECTED_BLOCK_COUNT - 1 - d) // 10:
            return False
        layer = layer * 10 + d
        p += 1
    if p - dstart > 1 and s[dstart] == "0":
        return False
    if p >= len(s) or s[p] != ".":
        return False
    return True


def is_forbidden_proposer_ident(s: str) -> bool:
    """Re-implementation of d65 is_forbidden_mtp_ident (case-insensitive)."""
    low = s.lower()
    if low.startswith("mtp") or "mtp_" in low or ".mtp" in low or "_mtp" in low             or "-mtp" in low or "nextn" in low:
        return True
    for i in range(0, len(s) - 3):
        if s[i].lower() == "b" and s[i + 1].lower() == "l" and s[i + 2].lower() == "k" and s[i + 3] == ".":
            if i > 0:
                prev = s[i - 1]
                if prev in _IDENT_TOKEN_CHARS:
                    continue
                if prev not in _IDENT_SEPARATORS:
                    return True
            if not _parse_exact_blk_layer_token(s, i):
                return True
    return False


def parse_routed_slab_name(name: str) -> Optional[Tuple[int, str]]:
    """d65 parse_routed_slab_name -> (layer, 'up'|'down') or None."""
    if not name.startswith("blk."):
        return None
    p = 4
    if p >= len(name) or not name[p].isdigit():
        return None
    dstart = p
    layer = 0
    while p < len(name) and name[p].isdigit():
        d = ord(name[p]) - 48
        if layer > (OBL_EXPECTED_BLOCK_COUNT - 1 - d) // 10:
            return None
        layer = layer * 10 + d
        p += 1
    if p - dstart > 1 and name[dstart] == "0":
        return None
    if p >= len(name) or name[p] != ".":
        return None
    tail = name[p + 1:]
    if tail == "ffn_up_exps.weight":
        return layer, "up"
    if tail == "ffn_down_exps.weight":
        return layer, "down"
    return None


def expected_slab_dims(kind: str) -> Tuple[int, int, int]:
    if kind == "up":
        return (OBL_ROUTED_LATENT, OBL_ROUTED_INTER, OBL_ROUTED_EXPERTS)
    return (OBL_ROUTED_INTER, OBL_ROUTED_LATENT, OBL_ROUTED_EXPERTS)
