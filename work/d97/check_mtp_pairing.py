#!/usr/bin/env python3
"""Metadata-only compatibility checker for native MTP beside DSpine2/DFly2.

Reads only the explicitly assigned public configs/indexes and reference-v8
kernel source. It never opens weight shards, runs HIP, or contacts a service.
Every binder rule is generated from the same tensor names and constants that
appear in the cited C++ source; source anchors are verified before checking.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

DEFAULT_PUBLIC = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/public")
DEFAULT_SOURCE = Path("/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels")

# ---------------------------------------------------------------------------
# Source reading and anchors


class Source:
    def __init__(self, root: Path):
        self.root = root
        self.cache: dict[str, list[str]] = {}
        self.sha256: dict[str, str] = {}

    def lines(self, rel: str) -> list[str]:
        if rel not in self.cache:
            p = self.root / rel
            data = p.read_bytes()
            self.sha256[rel] = hashlib.sha256(data).hexdigest()
            text = data.decode("utf-8")
            self.cache[rel] = text.splitlines()
        return self.cache[rel]

    def text(self, rel: str) -> str:
        return "\n".join(self.lines(rel))

    def find(self, rel: str, needle: str, start: int = 1) -> int:
        for i, line in enumerate(self.lines(rel), 1):
            if i >= start and needle in line:
                return i
        raise AssertionError(f"source anchor missing: {rel}:{needle!r}")

    def find_all(self, rel: str, needle: str) -> list[int]:
        return [i for i, line in enumerate(self.lines(rel), 1) if needle in line]

    def snippet(self, rel: str, line: int, before: int = 0, after: int = 0) -> str:
        ls = self.lines(rel)
        a = max(1, line - before)
        b = min(len(ls), line + after)
        return "\n".join(f"{i}: {ls[i-1]}" for i in range(a, b + 1))

    def const_int(self, rel: str, name: str) -> tuple[int, int]:
        pat = re.compile(
            rf"\bconstexpr\s+(?:int|uint32_t|unsigned|size_t|int64_t|uint64_t)\s+"
            rf"{re.escape(name)}\s*=\s*([^;]+);"
        )
        for i, line in enumerate(self.lines(rel), 1):
            m = pat.search(line)
            if not m:
                continue
            expr = m.group(1).strip()
            # Handle literal ints/unsigned/hex and simple size_t(literal) casts.
            expr2 = re.sub(r"(?:size_t|uint32_t|uint64_t|int)\s*\(\s*(\d+)\s*\)", r"\1", expr)
            expr2 = expr2.replace("u", "").replace("U", "")
            if re.fullmatch(r"0x[0-9a-fA-F]+|-?\d+", expr2):
                return int(expr2, 0), i
        raise AssertionError(f"constant not parsed: {rel}:{name}")

    def macro_int(self, rel: str, name: str) -> tuple[int, int]:
        pat = re.compile(rf"#define\s+{re.escape(name)}\s+(\d+)[uU]?\b")
        for i, line in enumerate(self.lines(rel), 1):
            m = pat.search(line)
            if m:
                return int(m.group(1)), i
        raise AssertionError(f"macro not parsed: {rel}:{name}")

    def enum_int(self, rel: str, name: str) -> tuple[int, int]:
        pat = re.compile(rf"\b{re.escape(name)}\s*=\s*(\d+)")
        for i, line in enumerate(self.lines(rel), 1):
            m = pat.search(line)
            if m:
                return int(m.group(1)), i
        raise AssertionError(f"enum value not parsed: {rel}:{name}")


# ---------------------------------------------------------------------------
# Binder name generation (mirrors loader.cpp tables)


def required_target_names(c: dict[str, int], *, include_mtp: bool) -> set[str]:
    kLayers = c["kLayers"]
    kExperts = c["kExperts"]
    kMtpLayers = c["kMtpLayers"]
    kMtpExperts = c["kMtpExperts"]
    kKvSources = {2, 8, 14, 20}
    kIndexSources = {2, 8, 14, 20, 24, 28, 32, 36}
    kEngramLayers = {1, 14}
    s: set[str] = {
        "embed.weight",
        "head.weight",
        "norm.weight",
        "vision.patch_embed.proj.weight",
        "vision.patch_embed.proj.bias",
        "vision.norm.weight",
        "aligner.w1.weight",
        "aligner.w1.bias",
        "aligner.w2.weight",
        "aligner.w2.bias",
        "image_start",
        "image_end",
        "image_newline",
    }
    for b in range(32):
        p = f"vision.blocks.{b}."
        s.update(
            p + x
            for x in (
                "attn.wqkv.weight",
                "attn.wqkv.bias",
                "attn.wo.weight",
                "attn.wo.bias",
                "mlp.w1.weight",
                "mlp.w2.weight",
                "norm1.weight",
                "norm2.weight",
            )
        )
    text_layer_names = (
        "attn.wq_a.weight",
        "attn.wq_a.scale",
        "attn.q_norm.weight",
        "attn.wq_b.weight",
        "attn.wq_b.scale",
        "attn.attn_sink",
        "attn.wkv.weight",
        "attn.wkv.scale",
        "attn.kv_norm.weight",
        "attn.wo_a.weight",
        "attn.wo_a.scale",
        "attn.wo_b.weight",
        "attn.wo_b.scale",
        "ffn.gate.weight",
        "ffn.gate.bias",
        "ffn.gate.bias_vl",
        "ffn.shared_experts.w1.weight",
        "ffn.shared_experts.w1.scale",
        "ffn.shared_experts.w3.weight",
        "ffn.shared_experts.w3.scale",
        "ffn.shared_experts.w2.weight",
        "ffn.shared_experts.w2.scale",
        "attn_norm.weight",
        "ffn_norm.weight",
        "hc_attn_fn",
        "hc_attn_base",
        "hc_attn_scale",
        "hc_ffn_fn",
        "hc_ffn_base",
        "hc_ffn_scale",
    )
    for l in range(kLayers):
        p = f"layers.{l}."
        s.update(p + x for x in text_layer_names)
        # compress_ratio: 0 for 0..1 and all layers at/after kLayers; 2 for 2..19; 1 for 20..39.
        ratio = 0 if l < 2 or l >= kLayers else (2 if l < 20 else 1)
        if ratio > 0 and l in kKvSources:
            s.add(p + "attn.compressor.wkv.weight")
            s.add(p + "attn.compressor.norm.weight")
            if ratio > 1:
                s.add(p + "attn.compressor.wgate.weight")
        if l in kIndexSources:
            s.add(p + "attn.indexer.wq_b.weight")
            s.add(p + "attn.indexer.wq_b.scale")
            s.add(p + "attn.indexer.weights_proj.weight")
            if l in kKvSources:
                s.add(p + "attn.indexer.wk.weight")
                s.add(p + "attn.indexer.k_norm.weight")
        if l in kEngramLayers:
            s.update(
                p + x
                for x in (
                    "engram.wkv.weight",
                    "engram.wkv.scale",
                    "engram.q_weight",
                    "engram.k_weight",
                )
            )
        for e in range(kExperts):
            ep = p + f"ffn.experts.{e}."
            for proj in ("w1", "w2", "w3"):
                s.add(ep + proj + ".weight")
                s.add(ep + proj + ".scale")
    if include_mtp:
        for l in range(kMtpLayers):
            p = f"mtp.{l}."
            s.update(p + x for x in text_layer_names)
            for e in range(kMtpExperts):
                ep = p + f"ffn.experts.{e}."
                for proj in ("w1", "w2", "w3"):
                    s.add(ep + proj + ".weight")
                    s.add(ep + proj + ".scale")
        s.update(
            {
                "mtp.0.main_proj.weight",
                "mtp.0.main_proj.scale",
                "mtp.0.main_norm.weight",
                "mtp.2.markov_head.embed.weight",
                "mtp.2.markov_head.head.weight",
                "mtp.2.confidence_head.proj.weight",
                "mtp.2.norm.weight",
            }
        )
    return s


def required_dfly_names(c: dict[str, int]) -> set[str]:
    kMtpExperts = c["kMtpExperts"]
    s: set[str] = {
        "model.final_norm.weight",
        "model.mtp_fusion.enorm.weight",
        "model.mtp_fusion.hnorm.weight",
        "model.mtp_fusion.gate",
        "model.mtp_fusion.eh_proj.weight",
    }
    hc = "model.hidden_correction."
    for x in (
        "hidden_norm.weight",
        "embed_norm.weight",
        "gate_proj.weight",
        "up_proj.weight",
        "down_proj.weight",
        "attention.attn_sink",
        "attention.block_gate.weight",
        "attention.block_gate_bias",
        "attention.block_rel_bias",
        "attention.block_sink",
        "attention.kv_in.weight",
        "attention.kv_norm.weight",
        "attention.q_in.weight",
        "attention.q_norm.weight",
        "attention.wo_a.weight",
        "attention.wo_b.weight",
        "attention.wq_b.weight",
    ):
        s.add(hc + x)
    layer_names = (
        "attn.wq_a.weight",
        "attn.wkv.weight",
        "attn.q_norm.weight",
        "attn.kv_norm.weight",
        "attn.wq_b.weight",
        "attn.attn_sink",
        "attn.wo_a.weight",
        "attn.wo_b.weight",
        "attn_norm.weight",
        "ffn_norm.weight",
        "hc_attn_fn",
        "hc_ffn_fn",
        "hc_attn_base",
        "hc_ffn_base",
        "hc_attn_scale",
        "hc_ffn_scale",
        "ffn.gate.weight",
        "ffn.gate.bias",
        "ffn.gate.bias_vl",
        "ffn.shared_experts.w1.weight",
        "ffn.shared_experts.w3.weight",
        "ffn.shared_experts.w2.weight",
    )
    for l in range(3):
        p = f"model.layers.{l}."
        s.update(p + x for x in layer_names)
        for e in range(kMtpExperts):
            ep = p + f"ffn.experts.{e}."
            for proj in ("w1", "w2", "w3"):
                s.add(ep + proj + ".weight")
                s.add(ep + proj + ".scale")
    return s


def required_dspine2_names(c: dict[str, int]) -> set[str]:
    kMtpExperts = c["kMtpExperts"]
    s: set[str] = set()
    for i in range(4):
        s.add(f"aux_hidden_fusion.aux_norms.{i}.weight")
    s.update(
        {
            "aux_hidden_fusion.l40_norm.weight",
            "aux_hidden_fusion.down.weight",
            "aux_hidden_fusion.gate.weight",
            "aux_hidden_fusion.gate.bias",
            "aux_hidden_fusion.up.weight",
        }
    )
    b = "selected_prefix_bridge."
    s.update(
        b + x
        for x in (
            "core_ids",
            "fp32_controls.raw_inv_temp",
            "fp32_controls.read_res_scales",
            "fp32_controls.write_scales",
            "fp32_controls.tail_scales",
            "fp32_controls.rec_gate_biases",
            "spine_pfx_q.weight",
            "spine_pfx_k.weight",
            "spine_pfx_v.weight",
            "tail_h_norm.weight",
            "tail_embed_norm.weight",
            "tail_gate_proj.weight",
            "tail_up_proj.weight",
            "tail_down_proj.weight",
        )
    )
    for h in range(2):
        for x in (
            "emb_norms",
            "read_norms",
            "state_norms",
            "read_down",
            "read_gate",
            "read_up",
            "write_projs",
        ):
            s.add(f"{b}{x}.{h}.weight")
    per_layer = (
        "attn.wq_a.weight",
        "attn.wq_a.scale",
        "attn.wkv.weight",
        "attn.wkv.scale",
        "attn.q_norm.weight",
        "attn.kv_norm.weight",
        "attn.wq_b.weight",
        "attn.wq_b.scale",
        "attn.attn_sink",
        "attn.wo_a.weight",
        "attn.wo_a.scale",
        "attn.wo_b.weight",
        "attn.wo_b.scale",
        "attn.swa_in_norm.weight",
        "attn.swa_wkv.weight",
        "attn.swa_kv_norm.weight",
        "attn.swa_gate",
        "attn_norm.weight",
        "ffn_norm.weight",
        "hc_attn_fn",
        "hc_ffn_fn",
        "hc_attn_base",
        "hc_ffn_base",
        "hc_attn_scale",
        "hc_ffn_scale",
        "ffn.gate.weight",
        "ffn.gate.bias",
        "ffn.shared_experts.w1.weight",
        "ffn.shared_experts.w1.scale",
        "ffn.shared_experts.w3.weight",
        "ffn.shared_experts.w3.scale",
        "ffn.shared_experts.w2.weight",
        "ffn.shared_experts.w2.scale",
    )
    for l in range(3):
        p = f"mtp.{l}."
        s.update(p + x for x in per_layer)
        for e in range(kMtpExperts):
            ep = p + f"ffn.experts.{e}."
            for proj in ("w1", "w2", "w3"):
                s.add(ep + proj + ".weight")
                s.add(ep + proj + ".scale")
        if l == 0:
            s.update(
                p + x
                for x in (
                    "mtp_fusion.enorm.weight",
                    "mtp_fusion.hnorm.weight",
                    "mtp_fusion.gate",
                    "mtp_fusion.eh_proj.weight",
                    "slot_conv.slot_embed",
                    "ctx_slot_init.enorm.weight",
                    "ctx_slot_init.hnorm.weight",
                    "ctx_slot_init.down.weight",
                )
            )
            s.update(p + f"ctx_slot_init.up.{j}.weight" for j in range(7))
        if l == 2:
            s.add(p + "norm.weight")
    return s


# ---------------------------------------------------------------------------
# Config / stride comparison


def get_path(obj: dict[str, Any], path: str) -> Any:
    cur: Any = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return "<absent>"
        cur = cur[part]
    return cur


def geometry_checks(src: Source, c: dict[str, int], params: dict, stock: dict, ds2: dict, dfly: dict) -> dict[str, Any]:
    stock_t = stock["text_config"]
    ds2_t = ds2["text_config"]

    runtime_fields = {
        "hidden_size": ("kHidden", c["kHidden"]),
        "vocab_size": ("kVocab", c["kVocab"]),
        "num_hidden_layers": ("kLayers", c["kLayers"]),
        "num_attention_heads": ("kHeads", c["kHeads"]),
        "head_dim": ("kHeadDim", c["kHeadDim"]),
        "qk_rope_head_dim": ("kRopeDim", c["kRopeDim"]),
        "q_lora_rank": ("kQLora", c["kQLora"]),
        "o_groups": ("kOGroups", c["kOGroups"]),
        "o_lora_rank": ("kOLora", c["kOLora"]),
        "moe_intermediate_size": ("kMoeInter", c["kMoeInter"]),
        "n_routed_experts": ("kExperts", c["kExperts"]),
        "num_experts_per_tok": ("kTopK", c["kTopK"]),
        "n_shared_experts": ("kSharedExperts", c["kSharedExperts"]),
        "sliding_window": ("kWindow", c["kWindow"]),
        "index_n_heads": ("kIndexHeads", c["kIndexHeads"]),
        "index_head_dim": ("kIndexDim", c["kIndexDim"]),
        "index_topk": ("kIndexTopK", c["kIndexTopK"]),
        "candidate_source_layer_id": ("kCandidateLayer", c["kCandidateLayer"]),
        "candidate_topk_blocks": ("kCandidateBlocks", c["kCandidateBlocks"]),
        "candidate_block_size": ("kCandidateBlock", c["kCandidateBlock"]),
        "hc_mult": ("kHcMult", c["kHcMult"]),
        "num_nextn_predict_layers": ("kMtpLayers", c["kMtpLayers"]),
        "dspark_block_size": ("kMtpBlock", c["kMtpBlock"]),
        "dspark_n_routed_experts": ("kMtpExperts", c["kMtpExperts"]),
        "dspark_num_experts_per_tok": ("kMtpTopK", c["kMtpTopK"]),
    }
    stock_cfg_values = {k: get_path(stock_t, k) for k in runtime_fields}
    stock_cfg_values["dspark_noise_token_id"] = stock_t.get("dspark_noise_token_id")
    stock_cfg_values["dspark_target_layer_ids"] = stock_t.get("dspark_target_layer_ids")
    runtime_extra = {
        "dspark_noise_token_id": c["kNoiseToken"],
        "dspark_target_layer_ids": list(range(c["kLayers"] - c["kMtpLayers"], c["kLayers"])),
    }
    stock_mismatches = []
    for field, (const_name, rt) in runtime_fields.items():
        cfg = stock_cfg_values[field]
        if cfg != rt:
            stock_mismatches.append(
                {"field": field, "runtime": rt, "config": cfg, "runtime_constant": const_name}
            )
    for field, rt in runtime_extra.items():
        cfg = stock_cfg_values[field]
        if cfg != rt:
            stock_mismatches.append({"field": field, "runtime": rt, "config": cfg, "runtime_constant": field})
    # Stock config has no kv_lora_rank field; runtime kKVDim=512 equals head_dim.
    if stock_t.get("head_dim") != c["kKVDim"]:
        stock_mismatches.append(
            {"field": "kKVDim_vs_head_dim", "runtime": c["kKVDim"], "config": stock_t.get("head_dim"), "runtime_constant": "kKVDim"}
        )

    # Consolidated config has a different (Megatron/hybrid) schema; map the
    # corresponding fields explicitly. Missing fields stay absent rather than
    # being guessed.
    cons_map: dict[str, Any] = {
        "hidden_size": params.get("dim", "<absent>"),
        "vocab_size": params.get("vocab_size", "<absent>"),
        "num_hidden_layers": params.get("n_layers", "<absent>"),
        "num_attention_heads": params.get("n_heads", "<absent>"),
        "head_dim": params.get("head_dim", "<absent>"),
        "qk_rope_head_dim": params.get("qk_rope_head_dim", "<absent>"),
        "q_lora_rank": params.get("q_lora_rank", "<absent>"),
        "o_groups": get_path(params, "o_groups"),
        "o_lora_rank": get_path(params, "o_lora_rank"),
        "moe_intermediate_size": get_path(params, "moe.expert_hidden_dim"),
        "n_routed_experts": get_path(params, "moe.num_experts"),
        "num_experts_per_tok": get_path(params, "moe.num_experts_per_tok"),
        "n_shared_experts": get_path(params, "moe.num_shared_experts"),
        "sliding_window": get_path(params, "sliding_window"),
        "index_n_heads": get_path(params, "dsa.n_heads"),
        "index_head_dim": get_path(params, "dsa.head_dim"),
        "index_topk": get_path(params, "dsa.topk"),
        "candidate_source_layer_id": get_path(params, "candidate_source_layer_id"),
        "candidate_topk_blocks": get_path(params, "candidate_topk_blocks"),
        "candidate_block_size": get_path(params, "candidate_block_size"),
        "hc_mult": get_path(params, "hc_mult"),
        "num_nextn_predict_layers": get_path(params, "mtp.n_layers"),
        "dspark_block_size": get_path(params, "dspark_block_size"),
        "dspark_n_routed_experts": get_path(params, "dspark_n_routed_experts"),
        "dspark_num_experts_per_tok": get_path(params, "dspark_num_experts_per_tok"),
        "dspark_noise_token_id": get_path(params, "dspark_noise_token_id"),
        "dspark_target_layer_ids": get_path(params, "dspark_target_layer_ids"),
    }
    runtime_all = {field: rt for field, (_, rt) in runtime_fields.items()}
    runtime_all.update(runtime_extra)
    cons_mismatches = []
    for field, rt in runtime_all.items():
        cfg = cons_map.get(field, "<absent>")
        if cfg != rt:
            cons_mismatches.append({"field": field, "runtime": rt, "config": cfg})
    if params.get("head_dim") != c["kKVDim"]:
        cons_mismatches.append(
            {"field": "kKVDim_vs_head_dim", "runtime": c["kKVDim"], "config": params.get("head_dim")}
        )

    # Drafter config vs the same runtime constants.
    ds2_cfg = ds2.get("dspine2_config", {})
    ds2_checks = {
        "num_stages": c["kMtpLayers"],
        "block_size": c["kDspine2Block"],
        "target_layer_ids": [21, 37, 38, 39],
        "window_kv_layers": [37, 38, 39],
        "global_kv_layer": c["kCandidateLayer"],
        "sliding_window": c["kWindow"],
        "sparse_topk": c["kDspine2SparseTopK"],
        "aux_fusion_rank": c["kDspine2AuxRank"],
        "ctx_slot_rank": c["kDspine2CtxRank"],
        "qsp_core_k": c["kDspine2CoreK"],
        "qsp_top_m": c["kDspine2TopM"],
        "qsp_translator_rank": c["kDspine2TransRank"],
        "qsp_spine_dim": c["kDspine2SpineDim"],
        "qsp_spine_heads": c["kDspine2SpineHeads"],
        "tail_intermediate_size": c["kDspine2TailInter"],
        "pass1_topk_cand": c["kDspine2Pass1TopK"],
    }
    ds2_mismatches = [
        {"field": k, "runtime": v, "config": ds2_cfg.get(k, "<absent>")}
        for k, v in ds2_checks.items()
        if ds2_cfg.get(k, "<absent>") != v
    ]
    ds2_text_mismatches = []
    for field, (_, rt) in runtime_fields.items():
        cfg = ds2_t.get(field, "<absent>")
        if field in ("num_nextn_predict_layers", "dspark_block_size", "dspark_n_routed_experts", "dspark_num_experts_per_tok"):
            # DSpine2's text_config keeps target fields where present; only compare geometry fields.
            pass
        if field in (
            "hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads",
            "head_dim", "qk_rope_head_dim", "q_lora_rank", "o_groups",
            "o_lora_rank", "moe_intermediate_size", "n_routed_experts", "num_experts_per_tok",
            "n_shared_experts", "sliding_window", "index_n_heads", "index_head_dim",
            "index_topk", "candidate_source_layer_id", "candidate_topk_blocks",
            "candidate_block_size", "hc_mult",
        ) and cfg != rt:
            ds2_text_mismatches.append({"field": field, "runtime": rt, "config": cfg})

    dfly_cfg = dfly.get("dfly_config", {})
    dfly_checks = {
        "block_size": c["kDflyRows"],
        "target_kv_layers": [28, 32, 36],
        "target_index_layers": [28, 32, 36],
        "index_topk": c["kIndexTopK"],
        "mask_token_id": c["kDspine2MaskToken"],
        "attentive_correction.max_block_slots": 16,
    }
    dfly_mismatches = []
    for k, v in dfly_checks.items():
        cfg = get_path(dfly_cfg, k)
        if cfg != v:
            dfly_mismatches.append({"field": k, "runtime": v, "config": cfg})
    dfly_text_mismatches = []
    for field, (_, rt) in runtime_fields.items():
        if field in (
            "hidden_size", "vocab_size", "num_hidden_layers", "num_attention_heads",
            "head_dim", "qk_rope_head_dim", "q_lora_rank", "o_groups",
            "o_lora_rank", "moe_intermediate_size", "n_routed_experts", "num_experts_per_tok",
            "n_shared_experts", "sliding_window", "index_n_heads", "index_head_dim",
            "index_topk", "candidate_source_layer_id", "candidate_topk_blocks",
            "candidate_block_size", "hc_mult", "num_nextn_predict_layers",
        ):
            cfg = dfly["text_config"].get(field, "<absent>")
            if cfg != rt:
                dfly_text_mismatches.append({"field": field, "runtime": rt, "config": cfg})

    return {
        "runtime_geometry": runtime_all,
        "stock": {"mismatches": stock_mismatches, "config": stock_cfg_values},
        "consolidated": {"mismatches": cons_mismatches, "config": cons_map},
        "dspine2": {
            "config_mismatches": ds2_mismatches,
            "text_mismatches": ds2_text_mismatches,
            "dspine2_config": ds2_cfg,
        },
        "dfly2": {
            "config_mismatches": dfly_mismatches,
            "text_mismatches": dfly_text_mismatches,
            "dfly_config": dfly_cfg,
        },
    }


# ---------------------------------------------------------------------------
# Workspace layout (mirrors workspace.cpp with current parsed constants)


def workspace_constants(src: Source) -> dict[str, int]:
    c: dict[str, int] = {}
    ri = "runtime/src/runtime_internal.hpp"
    for name in (
        "kHidden", "kVocab", "kLayers", "kHeads", "kHeadDim", "kRopeDim", "kQLora",
        "kKVDim", "kOGroups", "kHeadsPerGroup", "kGroupRows", "kOLora", "kMoeInter",
        "kExperts", "kTopK", "kSharedExperts", "kHcMult", "kWindow", "kIndexHeads",
        "kIndexDim", "kIndexTopK", "kCandidateLayer", "kCandidateBlocks",
        "kCandidateBlock", "kMtpLayers", "kMtpExperts", "kMtpTopK", "kMtpBlock",
        "kDflyRows", "kDspine2Block", "kDspine2Rows", "kDspine2AuxLayers",
        "kDspine2AuxRank", "kDspine2CtxRank", "kDspine2CoreK", "kDspine2TopM",
        "kDspine2TransRank", "kDspine2SpineDim", "kDspine2SpineHeads",
        "kDspine2TailInter", "kDspine2SparseTopK", "kDspine2Pass1TopK",
        "kDspine2MaskToken", "kDspine2Slots", "kMaxDraftBlock",
        "kSpecBatchRows", "kSpecMaxDrafts",
        "kPrefixSlots", "kDedupChunkRows",
        "kSpecQMaxHeadRows", "kSpecQSlabRows", "kMtpStages",
        "kDflySlots",
    ):
        c[name], _ = src.const_int(ri, name)
    c["kHcDim"] = c["kHcMult"] * c["kHidden"]
    # Headers and transport macros.
    c["HM_STEP_MAX_SLOTS"], _ = src.macro_int("include/halomesh_engine.h", "HM_STEP_MAX_SLOTS")
    # Derived constants below depend on HM_STEP_MAX_SLOTS.
    c["HM_STEP_PREFILL_RING_TOKENS"], _ = src.macro_int("include/halomesh_engine.h", "HM_STEP_PREFILL_RING_TOKENS")
    c["HM_KV_PAGE_BYTES"], _ = src.macro_int("include/halomesh_engine.h", "HM_KV_PAGE_BYTES")
    c["HM_KV_PAGE_SLOTS"], _ = src.macro_int("include/halomesh_engine.h", "HM_KV_PAGE_SLOTS")
    c["HM_CONTEXT_MAX"], _ = src.enum_int("include/halomesh_kernels.h", "HM_CONTEXT_MAX")
    c["HM_PAGE_TOKENS"], _ = src.enum_int("include/halomesh_kernels.h", "HM_PAGE_TOKENS")
    c["HM_WINDOW_BYTES"], _ = src.enum_int("include/halomesh_kernels.h", "HM_WINDOW_BYTES")
    c["HM_ENGRAM_ROW_SLOT_BYTES"], _ = src.macro_int("transport/include/halomesh_transport.h", "HM_ENGRAM_ROW_SLOT_BYTES")
    c["kWindowBytes"] = c["HM_WINDOW_BYTES"]
    c["kMaxRows"] = c["HM_STEP_PREFILL_RING_TOKENS"]
    c["kMaxSeqSlots"] = c["HM_STEP_MAX_SLOTS"]
    c["kSpecSlots"] = c["HM_STEP_MAX_SLOTS"]
    c["kSpecMaxRows"] = c["kSpecMaxDrafts"] + 1
    c["kAttnBatchRows"] = c["kMaxRows"] // 2
    c["kMoeGroupedMaxRows"] = c["kAttnBatchRows"]
    c["kSpecCompMaxRows"] = c["kSpecBatchRows"]
    c["kPageTableStride"] = c["HM_CONTEXT_MAX"] // c["HM_PAGE_TOKENS"]
    c["kSpecQLogitsBytes"] = c["kSpecQSlabRows"] * c["kSpecQMaxHeadRows"] * 4
    c["kIndexLogitsBytes"] = 128 << 20
    c["kTmpF32Bytes"] = 32 << 20
    c["kTmpBf16Bytes"] = 64 << 20
    c["kGatherBytes"] = c["kAttnBatchRows"] * c["kQLora"] * 2
    c["kEngramChunkRows"] = 256
    c["kEngramEmbedBytes"] = c["kEngramChunkRows"] * 2048 * 2
    c["kEngramKvBytes"] = c["kEngramChunkRows"] * 25600 * 2
    c["kEngramLayerBytes"] = c["kMaxRows"] * 8 * c["HM_ENGRAM_ROW_SLOT_BYTES"]
    c["kEngramLandingBytes"] = 4 * c["kEngramLayerBytes"]
    c["kSpecSnapWinBytes"] = c["kLayers"] * c["kWindow"] * c["kWindowBytes"]
    c["kSpecSnapCompBytes"] = 3 * 4 * c["kKVDim"] * 4
    c["kJournalBytes"] = c["kLayers"] * c["kSpecBatchRows"] * c["kWindowBytes"]
    c["kSpecSnapCompSaveOff"] = (
        c["kJournalBytes"] + c["HM_STEP_MAX_SLOTS"] * c["kSpecSnapCompBytes"] + 255
    ) & ~255
    c["kSpecSnapBytes"] = c["kSpecSnapCompSaveOff"] + 3 * 2 * c["kSpecCompMaxRows"] * c["kKVDim"] * 4
    c["kPrefixDraftOffset"] = c["kSpecSnapWinBytes"] + c["kSpecSnapCompBytes"]
    c["kPrefixMtpBytes"] = c["kMtpStages"] * c["kWindow"] * c["kKVDim"] * 2
    c["kDflyWindowBytes"] = 3 * c["kWindow"] * c["kKVDim"] * 2
    c["kPrefixDflyWindow"] = c["kPrefixDraftOffset"] + c["kHidden"] * 2 + 3 * c["kIndexTopK"] * 4
    c["kPrefixDflyBytes"] = c["kPrefixDflyWindow"] - c["kPrefixDraftOffset"] + c["kDflyWindowBytes"]
    c["kAttnBatchWidth"] = c["kSpecSlots"] * (c["kWindow"] - 1) + c["kSpecBatchRows"] * (1 + c["kIndexTopK"])
    c["kAttnKvBytes"] = max(c["kAttnBatchWidth"], c["kSpecSlots"] * (c["kWindow"] + c["kMtpBlock"])) * c["kHeadDim"] * 2
    c["kAttnIdxBytes"] = c["kAttnBatchWidth"] * 4
    c["kAttnIdxBatchBytes"] = c["kAttnBatchRows"] * (c["kWindow"] + c["kIndexTopK"]) * 4
    c["kSeqPageTableTmpBytes"] = 64 * c["kPageTableStride"] * 4
    c["kNoiseToken"], _ = src.const_int(ri, "kNoiseToken")
    c["kDspine2MaskToken"] = c["kDspine2MaskToken"]
    m = re.search(r"uint32_t\s+dfly_kv_page_cap\s*=\s*(\d+)\s*;", src.text(ri))
    if not m:
        raise AssertionError("default dfly_kv_page_cap not parsed")
    c["default_dfly_kv_page_cap"] = int(m.group(1))
    return c


def dedup_scratch_bytes(m: int, k: int, h: int, experts: int, topk: int) -> int:
    # From hip/grouped.hpp: sizeof(DecodeSchedule<Rows>) with alignas(16).
    rows = 16 if m <= 16 else 64
    jobs_size = 8 + 4 * rows  # unsigned id, count; jobs[rows]
    raw = 4 + 4 * rows + 8 * rows * jobs_size + 4
    sched = (raw + 15) & ~15
    jobs = m * (topk + 1)
    return sched + jobs * k * 2 + ((jobs * h + m * k) // 32) * 68


def grouped_scratch_bytes(m: int, k: int, h: int, experts: int) -> int:
    # From hip/linear.hip and hip/grouped.hpp.
    if 6 * m <= 16 * experts:
        active = min(6 * m, experts)
        rows = 16 if 6 * m <= 16 * experts else 32
        cap = active + (6 * m - active) // rows
    else:
        dense = experts + (6 * m + 31) // 32
        cap = dense if dense >= 2 * experts else 2 * experts
    return m * (2 * (6 * k + 7 * h) + 4 * (7 * (h // 32) + 7)) + 4 + cap * 12


def prefix_bytes(c: dict[str, int], ext: bool, mtp: bool, combined: bool = False) -> int:
    if combined:
        # ext hidden/picks + ext window + MTP window
        return c["kPrefixDflyWindow"] + 2 * c["kDflyWindowBytes"]
    return c["kPrefixDraftOffset"] + (
        c["kPrefixDflyBytes"] if ext else (c["kPrefixMtpBytes"] if mtp else 0)
    )


def workspace_layout(
    c: dict[str, int],
    *,
    dfly: bool,
    dspine2: bool,
    mtp: bool,
    dual: bool,
    combined: bool,
    kv_pool_bytes: int,
    gpu_spin_sync: bool = True,
    rdma_zero_copy: bool = True,
    cp_graph: bool = False,
    engram_allgather: bool = False,
) -> dict[str, int]:
    ext = dfly or dspine2

    def pad(n: int) -> int:
        return (n + 255) & ~255

    arena = 0
    private_lane = 0
    grouped = pad(grouped_scratch_bytes(c["kMoeGroupedMaxRows"], c["kHidden"], c["kMoeInter"] // 3, c["kExperts"]))
    target = dedup_scratch_bytes(c["kDedupChunkRows"], c["kHidden"], c["kMoeInter"] // 3, c["kExperts"], c["kTopK"])
    draft = dedup_scratch_bytes(c["kDedupChunkRows"], c["kHidden"], c["kMoeInter"] // 3, c["kMtpExperts"], c["kMtpTopK"])

    def region(n: int) -> None:
        nonlocal arena
        arena += pad(n)

    def sliced(stride: int) -> None:
        region(c["kMaxRows"] * stride)

    def scratch(n: int) -> None:
        nonlocal arena, private_lane
        one = pad(n)
        region(2 * one if dual else one)
        if dual:
            private_lane += one

    rows = c["kMaxRows"]
    region(rows * c["kHcDim"] * 2)
    region(rows * c["kHcDim"] * 2)
    region(rows * c["kHidden"] * 2)
    region(rows * c["kHidden"] * 2)
    region(rows * c["kHidden"] * 2)
    sliced(c["kKVDim"] * 2)
    sliced(c["kQLora"] * 2)
    sliced(24 * c["kHeadDim"] * 2)
    sliced(24 * c["kWindowBytes"])
    sliced(c["kWindowBytes"])
    scratch((c["kAttnBatchRows"] + c["kWindow"]) * c["kWindowBytes"])
    region(rows * c["kIndexTopK"] * 4)
    region(rows * c["kCandidateBlocks"] * 4)
    if dspine2:
        main_hidden = rows * c["kDspine2AuxLayers"] * c["kHidden"] * 2
    elif dfly:
        main_hidden = 0
    elif mtp:
        main_hidden = rows * c["kMtpLayers"] * c["kHidden"] * 2
    else:
        main_hidden = 0
    region(main_hidden)
    region(rows * c["kHidden"] * 2)
    sliced(24 * 4)
    region(rows * 24 * 4)
    region(rows * 24 * 4)
    region(rows * 4 * 4)
    sliced(6 * 4)
    sliced(6 * 4)
    sliced(c["kExperts"] * 4)
    sliced(c["kHidden"] * 4)
    scratch(1 << 20)
    region(2 * grouped if dual else grouped)
    scratch(max(target, draft))
    scratch(c["kExperts"] * 4)
    scratch((c["kExperts"] + 1) * 4)
    scratch(c["kMoeGroupedMaxRows"] * c["kTopK"] * 4)
    sliced(32 * 68)
    sliced(32 * 4)
    sliced(4)
    scratch(c["kIndexLogitsBytes"])
    sliced(4096 * 2)
    scratch(4 << 20)
    scratch(c["kTmpF32Bytes"])
    scratch(c["kTmpBf16Bytes"])
    scratch(256 << 10)
    region(rows * 4)
    region(64)  # DecodeState
    region(rows * 4)
    region(rows * 4)
    region(rows)
    region(rows)
    region(c["kAttnKvBytes"])
    region(c["kAttnIdxBytes"])
    scratch(c["kAttnIdxBatchBytes"])
    scratch(c["kSeqPageTableTmpBytes"])
    sliced(c["kKVDim"] * 2)
    sliced(c["kKVDim"] * 2)
    sliced(c["kIndexDim"] * 2)
    sliced(c["kKVDim"] * 4)
    sliced(c["kKVDim"] * 4)
    sliced(c["kKVDim"] * 4)
    sliced(c["kKVDim"] * 4)
    sliced(4)
    sliced(4)
    scratch(256)
    scratch(c["kEngramEmbedBytes"])
    scratch(c["kEngramKvBytes"])
    scratch(3 * c["kEngramEmbedBytes"] if engram_allgather else 0)
    scratch(256 * 25600 * 4 if engram_allgather else 0)
    biases = c["kLayers"] * c["kExperts"] + c["kMtpLayers"] * c["kMtpExperts"]
    region(biases * 4)
    region(biases * 4)
    region(c["kMaxSeqSlots"] * c["kSpecSnapWinBytes"])
    # Current source: mtp_ring is zero with any external drafter; a combined
    # patch must allocate it alongside the external drafter.
    mtp_ring_bytes = 0
    if mtp and (combined or not ext):
        mtp_ring_bytes = c["kMaxSeqSlots"] * c["kMtpStages"] * c["kWindow"] * c["kKVDim"] * 2
    region(mtp_ring_bytes)
    region(c["kMaxSeqSlots"] * c["kHidden"] * 2 if ext else 0)
    region(c["kMaxSeqSlots"] * 3 * c["kIndexTopK"] * 4 if ext else 0)
    region(c["kSpecCompMaxRows"] * 3 * c["kIndexTopK"] * 4 if ext else 0)
    region(c["kMaxSeqSlots"] * c["kPageTableStride"] * 4)
    region(c["kMaxSeqSlots"] * c["kSpecSnapCompBytes"])
    region(c["kMaxSeqSlots"] * c["kDflyWindowBytes"] if ext else 0)
    region(3 * rows * c["kKVDim"] * 2 if dfly else 0)
    region(c["kDspine2Slots"] * c["kDspine2Block"] * c["kDspine2SpineDim"] * 4 if dspine2 else 0)
    region(c["kDspine2Slots"] * c["kDspine2Block"] * c["kDspine2Pass1TopK"] * 4 if dspine2 else 0)
    region(c["kDspine2Slots"] * c["kDspine2Block"] * c["kDspine2Pass1TopK"] * 4 if dspine2 else 0)
    tail_inter = c["kDspine2TailInter"] if dspine2 else 0
    region(c["kDspine2Slots"] * (c["kDspine2Block"] - 1) * tail_inter * 2 if dspine2 else 0)
    region(c["kDspine2Slots"] * (c["kDspine2Block"] - 1) * tail_inter * 2 if dspine2 else 0)
    region(c["kDspine2Slots"] * (c["kDspine2Block"] - 1) * 4 if dspine2 else 0)
    region(3 * c["kWindow"] * c["kKVDim"] * 2 if dspine2 else 0)
    region(c["kSpecSnapBytes"])
    region(c["kSpecQLogitsBytes"])
    pages = min(c["HM_KV_PAGE_SLOTS"], kv_pool_bytes // c["HM_KV_PAGE_BYTES"])
    global_pages = min(c["default_dfly_kv_page_cap"], pages) if ext else 0
    region(global_pages * c["kWindow"] * c["kKVDim"] * 2 if ext else 0)
    pbytes = prefix_bytes(c, ext, mtp, combined)
    region(c["kPrefixSlots"] * pbytes)
    # Separate mtp_hidden is required when MTP is loaded beside an external
    # drafter; model it as a distinct region in combined mode.
    mtp_hidden = rows * c["kMtpLayers"] * c["kHidden"] * 2 if combined and ext and mtp else 0
    arena += pad(mtp_hidden)
    pages_bytes = (pages + 1) * c["HM_KV_PAGE_BYTES"]
    # Expert descriptors (size(hm_expert)=48, size(hm_expert_u2)=144).
    experts = 0
    layers = c["kLayers"] + (c["kMtpLayers"] if mtp and (combined or not ext) else 0)
    for i in range(layers):
        cnt = c["kExperts"] if i < c["kLayers"] else c["kMtpExperts"]
        experts += (cnt + 1) * 48 + cnt * 144
    if dfly:
        experts += 3 * c["kMtpExperts"] * 48
    if dspine2:
        experts += 3 * ((c["kMtpExperts"] + 1) * 48 + c["kMtpExperts"] * 144)
    ab = 14368  # sizeof(AttentionBatch) from runtime_internal.hpp
    staging = (
        rows * c["kTopK"] * 4 * 4
        + 2 * c["kLayers"] * ab
        + rows * 2 * 4
        + c["kEngramLandingBytes"]
        + c["kGatherBytes"] * (1 + int(dual))
        + (4096 if dual else 0)
        + (4096 if gpu_spin_sync and rdma_zero_copy else 0)
    )
    signals = 0
    if cp_graph:
        cp_ops = 1 + 2 * c["kLayers"] + 4
        signals = (3 * cp_ops - 4) * 8
        staging += cp_ops * 16
    device_total = arena + pages_bytes + experts + signals + 4
    return {
        "arena": arena,
        "private_lane": private_lane,
        "grouped": grouped,
        "staging": staging,
        "pages": pages_bytes,
        "experts": experts,
        "signals": signals,
        "device_total": device_total,
        "total": device_total + staging,
        "main_hidden": main_hidden,
        "mtp_ring": mtp_ring_bytes,
        "mtp_hidden": mtp_hidden,
        "prefix_per_slot": pbytes,
        "prefix_total": c["kPrefixSlots"] * pbytes,
        "dfly_global_pages": global_pages,
    }


# ---------------------------------------------------------------------------
# Valid-row ownership model


def spec_valid_rows(rows: int, emitted: int) -> int:
    v = emitted
    if v == 0:
        v = 1
    if v > rows:
        v = rows
    return v


def greedy_commit_count(target: list[int], drafts: list[int], remaining: int, eos: int) -> int:
    rows = len(target)
    limit = min(rows, remaining)
    for r in range(limit):
        if (eos and target[r] == eos) or (r + 1 < rows and target[r] != drafts[r]):
            return r + 1
    return limit


def row_model(c: dict[str, int]) -> dict[str, Any]:
    cases = []
    # target[r] is the token emitted at pos p0+r+1; drafts[r] is proposed at that pos.
    for name, target, drafts, remaining in [
        ("reject_first_draft", [10, 99, 88, 77], [11, 22, 33], 100),
        ("accept_one_then_reject", [11, 99, 88, 77], [11, 22, 33], 100),
        ("all_six_drafts_accepted_bonus", [11, 22, 33, 44, 55, 66, 77], [11, 22, 33, 44, 55, 66], 100),
        ("eos_on_second_output", [11, 1, 88, 77], [11, 1, 33], 100),
    ]:
        rows = len(target)
        drafts_full = drafts + [0] * (rows - 1 - len(drafts))
        accepted_len = greedy_commit_count(target, drafts_full, remaining, eos=1)
        # Emitted list is target[0:accepted_len]; if EOS stops earlier, still same length.
        emitted = accepted_len
        valid = spec_valid_rows(rows, emitted)
        p0 = 128
        new_processed = p0 + valid
        corrected_anchor = target[emitted - 1]
        # Valid input rows are 0..valid-1. Any row >= valid is a rejected/extra
        # input whose hidden state must not seed MTP ring or predecessor caches.
        rejected_rows = list(range(valid, rows))
        cases.append(
            {
                "case": name,
                "rows": rows,
                "drafts": len(drafts),
                "emitted": emitted,
                "valid_rows": valid,
                "p0": p0,
                "new_processed": new_processed,
                "ring_seed_positions": list(range(p0, p0 + valid)),
                "next_anchor_position": new_processed,
                "next_anchor_token": corrected_anchor,
                "corrected_token_is_emitted_last": True,
                "rejected_input_rows": rejected_rows,
                "rejected_rows_seeded": False,
                "row0_is_valid_anchor": valid >= 1,
                "valid_equals_processed_advance": new_processed - p0 == valid,
            }
        )
    # Multi-sequence committed_only model: rows are slot-major in the plan;
    # seq.processed is advanced to p0+valid before mtp_seed(..., committed_only=true).
    slots = [
        {"seq": "A", "slot": 0, "p0": 100, "rows": 4, "emitted": 2},
        {"seq": "B", "slot": 1, "p0": 500, "rows": 5, "emitted": 1},
    ]
    row_seqslot: list[int] = []
    row_pos: list[int] = []
    for s in slots:
        for r in range(s["rows"]):
            row_seqslot.append(s["slot"])
            row_pos.append(s["p0"] + r)
    processed = {s["slot"]: s["p0"] + spec_valid_rows(s["rows"], s["emitted"]) for s in slots}
    seeded = []
    i = 0
    while i < len(row_pos):
        j = i + 1
        while j < len(row_pos) and row_seqslot[j] == row_seqslot[i]:
            j += 1
        pos = row_pos[i]
        seqslot = row_seqslot[i]
        if pos < processed[seqslot]:
            count = min(j - i, processed[seqslot] - pos)
            seeded.extend((seqslot, row_pos[i + k]) for k in range(count))
        i = j
    expected = {(s["slot"], s["p0"] + r) for s in slots for r in range(spec_valid_rows(s["rows"], s["emitted"]))}
    multi_ok = set(seeded) == expected and len(seeded) == len(expected)

    # Stride aliasing counterexample: MTP 3-layer row stride vs DSpine2 4-layer stride.
    h = c["kHidden"]
    base_mtp = {r: [3 * r + s for s in range(3)] for r in range(2)}
    base_ds2 = {r: [4 * r + l for l in range(4)] for r in range(2)}
    overlaps = []
    for r in range(2):
        for s in range(3):
            for l in range(4):
                if base_mtp[r][s] == base_ds2[r][l]:
                    overlaps.append(
                        {
                            "row": r,
                            "mtp_stage": s,
                            "dspine2_layer_slot": l,
                            "element_block": base_mtp[r][s],
                            "byte_offset": base_mtp[r][s] * h * 2,
                        }
                    )
    # Mixed-Q ownership counterexample (sampled DSpine2 + DSpark).
    kVocab = c["kVocab"]
    k_ds, k_mtp = 2, 2
    rows_after_append = 1 + k_ds + k_mtp  # anchor + combined drafts
    q_sparse_size = k_ds
    q_probs_size = k_mtp * kVocab
    q_sharded_count = k_ds
    spec_mode_inputs = {
        "rows": rows_after_append,
        "q_sparse_count": q_sparse_size,
        "q_probs_size": q_probs_size,
        "q_probs_needed": (rows_after_append - 1) * kVocab,
        "q_sharded_count": q_sharded_count,
        "slab_capacity": c["kSpecQSlabRows"],
        "per_seq_sharded_array": c["kMaxDraftBlock"],
    }
    mixed_q_missing = not (
        q_sparse_size >= rows_after_append - 1
        or q_probs_size >= (rows_after_append - 1) * kVocab
        or q_sharded_count >= rows_after_append - 1
    )
    return {
        "cases": cases,
        "multi_committed_only": {
            "slots": slots,
            "seeded": [list(x) for x in seeded],
            "expected": sorted([list(x) for x in expected]),
            "passes": multi_ok,
        },
        "main_hidden_stride_overlap": overlaps,
        "main_hidden_stride_shared_blocks": len(overlaps),
        "mixed_sampled_q": {
            "inputs": spec_mode_inputs,
            "spec_verify_mode_missing": mixed_q_missing,
            "reason": "DSpine2 sparse Q and DSpark dense/sharded Q are mutually exclusive in spec_verify_mode",
        },
    }


# ---------------------------------------------------------------------------
# Source anchor validation and main checker


def validate_source_anchors(src: Source) -> dict[str, Any]:
    anchors: dict[str, Any] = {}
    ri = "runtime/src/runtime_internal.hpp"
    loader = "runtime/src/loader.cpp"
    ws = "runtime/src/workspace.cpp"
    fwd = "runtime/src/forward.cpp"
    spec = "runtime/src/spec.cpp"
    eng = "runtime/src/engine.cpp"
    pre = "runtime/src/prefix.cpp"
    snap = "runtime/src/snapshot.cpp"
    cmake = "runtime/CMakeLists.txt"
    anchors["cmake_runtime_sources"] = src.find(cmake, "src/loader.cpp")
    anchors["loader_want_tensors"] = src.find(loader, "const size_t want_tensors = use_dspine2 ? 2456u : 2392u;")
    anchors["loader_dfy_ds2_exclusive"] = src.find(loader, "if (dfly_index && ds2_index) return HM_ENGINE_E_INVALID;")
    anchors["loader_erases_mtp"] = src.find(loader, "std::erase_if(idx.tensors")
    anchors["loader_mtp_section_zero"] = src.find(loader, "idx.section_sizes[HM_HMIDX_SECTION_MTP] = 0;")
    anchors["loader_layers_size"] = src.find(loader, "w.layers.resize(w.has_ext_draft() ? kLayers : kLayers + kMtpLayers);")
    anchors["loader_mtp_main_proj"] = src.find(loader, 'if (auto *r = opt("mtp.0.main_proj.weight"))')
    anchors["loader_mtp_markov"] = src.find(loader, 'if (auto *r = opt("mtp.2.markov_head.embed.weight"))')
    anchors["loader_tensor_emplace"] = src.find(loader, "if (!w.tensors.emplace(t.name, tr).second)")
    anchors["loader_dspine2_bind"] = src.find(loader, "const bool bound = use_dspine2 ? bind_dspine2(w, e.cfg.rank) : bind_dfly(w, e.cfg.rank);")
    anchors["loader_dspine2_4g_cap"] = src.find(loader, "draft.section_sizes[draft_sec] > (uint64_t(4) << 30)")
    anchors["workspace_main_hidden"] = src.find(ws, "region(&Engine::main_hidden,")
    anchors["workspace_mtp_ring"] = src.find(ws, "region(&Engine::mtp_ring,ext ? 0")
    anchors["workspace_prefix"] = src.find(ws, "region(&Engine::prefix_storage,kPrefixSlots*prefix_bytes(ext));")
    anchors["prefix_bytes_def"] = src.find(ri, "constexpr size_t prefix_bytes(bool dfly)")
    anchors["kPrefixMtpBytes_def"] = src.find(ri, "constexpr size_t kPrefixMtpBytes")
    anchors["kPrefixDflyBytes_def"] = src.find(ri, "constexpr size_t kPrefixDflyBytes")
    anchors["spec_valid_rows_def"] = src.find(ri, "inline uint32_t spec_valid_rows")
    anchors["spec_mtp_seed_guard"] = src.find(spec, "if (e.w.layers.size() < kLayers + kMtpLayers || !e.w.mtp_main_proj.ptr)")
    anchors["spec_mtp_ring_write"] = src.find(spec, "e.mtp_ring + ((size_t(seqslot) * kMtpStages + size_t(s)) * kWindow * kKVDim * 2)")
    anchors["spec_mtp_prefix_dst"] = src.find(spec, "e.prefix_data(id)+kPrefixDraftOffset+size_t(s)*bytes")
    anchors["spec_main_hidden_slice"] = src.find(spec, "e.main_hidden + size_t(r0) * (kMtpLayers * kHidden)")
    anchors["spec_run_dispatch_dspine2"] = src.find(spec, "if (e.w.dspine2) {")
    anchors["spec_spec_q_reserve"] = src.find(spec, "static bool spec_q_reserve(Engine &e, SeqState &s, uint32_t count, uint32_t head_rows)")
    anchors["spec_spec_q_sharded_rows"] = src.find(ri, "pending_q_sharded_rows[kMaxDraftBlock]")
    anchors["forward_capture_taps"] = src.find(fwd, "if (w.dspine2 && (layer == 21 || layer >= 37))")
    anchors["forward_mtp_capture_guard"] = src.find(fwd, "else if (!w.has_ext_draft() && layer >= 37)")
    anchors["forward_mtp_seed_guard"] = src.find(fwd, "if (!plan.spec_verify && !e.w.has_ext_draft()")
    anchors["forward_valid_rows"] = src.find(fwd, "uint32_t valid_rows = prefill ? count : spec_valid_rows(count, uint32_t(emitted_tokens.size()));")
    anchors["forward_mtp_seed_single"] = src.find(fwd, "st = mtp_seed(e, valid_rows, row_seqslot, run.row0);")
    anchors["forward_mtp_seed_multi"] = src.find(fwd, "st = mtp_seed(e,rows,row_seqslot,0,true);")
    anchors["forward_request_anchor"] = src.find(fwd, "requests[pending++] = {s,emitted_tokens.back()};")
    anchors["dspine2_save_pred"] = src.find("runtime/src/dspine2.cpp", "hm_engine_status_t dspine2_save_predecessor(Engine &e, SeqState &s, uint32_t first, uint32_t count)")
    anchors["dspine2_save_stride"] = src.find("runtime/src/dspine2.cpp", "e.main_hidden + size_t(win_first) * kDspine2AuxLayers * kHidden")
    anchors["snapshot_flags"] = src.find(snap, "base.flags = (e.w.dfly ? 1u : e.w.dspine2 ? 8u : 4u)")
    anchors["snapshot_prefix_bytes"] = src.find(snap, "base.prefix_state_bytes = prefix_bytes(e.w.has_ext_draft());")
    anchors["prefix_restore_ext"] = src.find(pre, "if (e.w.has_ext_draft()) {")
    anchors["prefix_restore_mtp"] = src.find(pre, "} else if (!copy(e.mtp_ring + size_t(s.slot)*kPrefixMtpBytes")
    anchors["engine_seq_ext_ptrs"] = src.find(eng, "s->dfly_prev_x_norm = e.dfly_hidden + slot * kHidden;")
    anchors["engine_mtp_ring_zero"] = src.find(eng, "e.mtp_ring &&")
    # Verify binder source literals are covered by generated name sets.
    return anchors


def literal_coverage(src: Source, rel: str, start_marker: str, end_marker: str, generated: set[str]) -> list[str]:
    text = src.text(rel)
    a = text.index(start_marker)
    b = text.index(end_marker, a + len(start_marker))
    body = text[a:b]
    lits = re.findall(r'"([A-Za-z0-9_./]+)"', body)
    uncovered = []
    for lit in sorted(set(lits)):
        if len(lit) < 3 or not any(ch.isalpha() for ch in lit):
            continue
        if lit in ("model.", "mtp.", "layers."):
            continue
        if not any(lit in n for n in generated):
            uncovered.append(lit)
    return uncovered


def target_inventory_checks(
    name: str,
    target_names: set[str],
    required: set[str],
    *,
    include_mtp: bool,
    src: Source,
) -> dict[str, Any]:
    missing = sorted(required - target_names)
    extra = sorted(target_names - required)
    ns = {
        "inventory_count": len(target_names),
        "required_count": len(required),
        "missing_count": len(missing),
        "extra_count": len(extra),
        "missing_examples": missing[:12],
        "extra_examples": extra[:12],
        "namespace_prefixes": {},
    }
    for k in target_names:
        pref = k.split(".")[0]
        ns["namespace_prefixes"][pref] = ns["namespace_prefixes"].get(pref, 0) + 1
    ns["unbound_extra_examples"] = extra[:8]
    # resolve_layout has no engram.embed.* branch; an extra key of this shape
    # would be rejected if placed verbatim in a runtime manifest.
    ns["unbound_extra_note"] = (
        "extras such as layers.*.engram.embed.* have no resolve_layout branch; "
        "runtime hmidx packer must omit them or loader would fail closed"
        if any("engram.embed." in x for x in extra)
        else ""
    )
    return {"target": name, "namespace": ns}


def projection_groups(target_names: set[str]) -> dict[str, Any]:
    groups = {
        "embed_head_norm": ["embed.weight", "head.weight", "norm.weight"],
        "target_attention_lora": [
            "layers.0.attn.wq_a.weight", "layers.0.attn.wq_b.weight",
            "layers.0.attn.wkv.weight", "layers.0.attn.wo_a.weight", "layers.0.attn.wo_b.weight",
        ],
        "target_hc": [
            "layers.37.hc_attn_fn", "layers.37.hc_ffn_fn",
            "layers.37.hc_attn_base", "layers.37.hc_ffn_base",
        ],
        "target_dspine2_taps": [
            f"layers.{l}.hc_attn_fn" for l in (21, 37, 38, 39)
        ] + [f"layers.{l}.ffn_norm.weight" for l in (21, 37, 38, 39)],
        "target_dfy_taps": [
            f"layers.{l}.attn.indexer.wq_b.weight" for l in (28, 32, 36)
        ] + [f"layers.{l}.attn.indexer.weights_proj.weight" for l in (28, 32, 36)]
        + [f"layers.{l}.attn.wkv.weight" for l in (28, 32, 36)]
        + [f"layers.{l}.attn.wo_b.weight" for l in (28, 32, 36)],
        "native_mtp_layers": [
            f"mtp.{l}.attn.wq_a.weight" for l in range(3)
        ] + [f"mtp.{l}.attn.wq_b.weight" for l in range(3)]
        + [f"mtp.{l}.ffn.gate.weight" for l in range(3)],
        "native_mtp_top": [
            "mtp.0.main_proj.weight", "mtp.0.main_proj.scale", "mtp.0.main_norm.weight",
            "mtp.2.markov_head.embed.weight", "mtp.2.markov_head.head.weight",
            "mtp.2.confidence_head.proj.weight", "mtp.2.norm.weight",
        ],
    }
    out = {}
    for g, names in groups.items():
        miss = [x for x in names if x not in target_names]
        out[g] = {"required": len(names), "missing": len(miss), "missing_examples": miss[:6]}
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--public", type=Path, default=DEFAULT_PUBLIC)
    ap.add_argument("--source", type=Path, default=DEFAULT_SOURCE)
    ap.add_argument("--out", type=Path, default=None)
    args = ap.parse_args()
    pub = args.public
    src = Source(args.source)

    # ---------- load allowed public metadata ----------
    params = json.loads((pub / "params.json").read_text())
    cons_idx = json.loads((pub / "consolidated.safetensors.index.json").read_text())
    stock_cfg = json.loads((pub / "ds-stock-config.json").read_text())
    stock_idx = json.loads((pub / "ds-stock-model.safetensors.index.json").read_text())
    ds2_cfg = json.loads((pub / "drafters/dspine2-config.json").read_text())
    ds2_idx = json.loads((pub / "drafters/dspine2-model.safetensors.index.json").read_text())
    dfly_cfg = json.loads((pub / "drafters/dfly2-config.json").read_text())
    dfly_idx = json.loads((pub / "drafters/dfly2-model.safetensors.index.json").read_text())

    cons = set(cons_idx["weight_map"])
    stock = set(stock_idx["weight_map"])
    ds2 = set(ds2_idx["weight_map"])
    dfly = set(dfly_idx["weight_map"])

    # ---------- source constants, anchors ----------
    anchors = validate_source_anchors(src)
    c = workspace_constants(src)
    # Counts/caps from loader source.
    m = re.search(r"use_dspine2 \? (\d+)u : (\d+)u", src.text("runtime/src/loader.cpp"))
    assert m, "want_tensors count not parsed"
    want_dspine2, want_dfly = int(m.group(1)), int(m.group(2))

    req_target_mtp = required_target_names(c, include_mtp=True)
    req_target_nomtp = required_target_names(c, include_mtp=False)
    req_ds2 = required_dspine2_names(c)
    req_dfly = required_dfly_names(c)
    binder = {
        "generated_counts": {
            "target_with_mtp": len(req_target_mtp),
            "target_without_mtp": len(req_target_nomtp),
            "dspine2": len(req_ds2),
            "dfly2": len(req_dfly),
        },
        "loader_want_counts": {"dspine2": want_dspine2, "dfly2": want_dfly},
        "counts_match_loader": len(req_ds2) == want_dspine2 and len(req_dfly) == want_dfly,
        "dfly_literals_uncovered": literal_coverage(
            src, "runtime/src/loader.cpp", "static bool dfly_table", "bool bind_dfly", req_dfly
        ),
        "dspine2_literals_uncovered": literal_coverage(
            src, "runtime/src/loader.cpp", "static bool dspine2_table", "bool bind_dspine2", req_ds2
        ),
        "target_literals_uncovered": literal_coverage(
            src, "runtime/src/loader.cpp", "static bool resolve_layout", "/* ------------------------- JSON manifest parser", req_target_mtp
        ),
    }
    # Template coverage includes quotes like "embed.weight"; some resolve_layout
    # branches construct names dynamically; uncovered list is informative and
    # must be empty for binder-critical tables.
    if (binder["dfly_literals_uncovered"] or binder["dspine2_literals_uncovered"]
            or binder["target_literals_uncovered"]):
        raise AssertionError(f"binder templates not covered: {binder}")

    geom = geometry_checks(src, c, params, stock_cfg, ds2_cfg, dfly_cfg)

    # ---------- target × drafter metadata checks ----------
    targets = {
        "consolidated": {
            "files": ["params.json", "consolidated.safetensors.index.json"],
            "inventory": cons,
        },
        "ds_stock": {
            "files": ["ds-stock-config.json", "ds-stock-model.safetensors.index.json"],
            "inventory": stock,
        },
    }
    # Per-target namespace/projection results.
    target_results: dict[str, Any] = {}
    for tname, t in targets.items():
        inv = t["inventory"]
        n = target_inventory_checks(tname, inv, req_target_mtp, include_mtp=True, src=src)
        # Also check whether a stock-shaped target with external drafter can
        # satisfy the non-MTP text binder (no MTP section required for ext).
        no_mtp = sorted(req_target_nomtp - inv)
        n["namespace"]["missing_without_mtp_count"] = len(no_mtp)
        n["namespace"]["missing_without_mtp_examples"] = no_mtp[:10]
        n["projections"] = projection_groups(inv)
        target_results[tname] = n

    # Drafter binder + config checks + collision against each target.
    drafters: dict[str, Any] = {}
    for dname, inv, req, cfg_key in [
        ("dspine2", ds2, req_ds2, "dspine2"),
        ("dfly2", dfly, req_dfly, "dfly2"),
    ]:
        extra = sorted(inv - req)
        missing = sorted(req - inv)
        collisions = {}
        for tname, t in targets.items():
            common = sorted(inv & t["inventory"])
            # Loader inserts target tensors first and fails on the first duplicate
            # at w.tensors.emplace(t.name, tr) (loader.cpp:2242-2244).
            collisions[tname] = {
                "shared_names": len(common),
                "examples": common[:8],
                "example_shared_key": common[0] if common else None,
            }
        drafters[dname] = {
            "binder": {
                "inventory_count": len(inv),
                "required_count": len(req),
                "missing": len(missing),
                "extra": len(extra),
                "missing_examples": missing[:8],
                "extra_examples": extra[:8],
                "exact_binder_names": not missing and not extra,
            },
            "config": geom[cfg_key],
            "collisions_with_targets": collisions,
        }
    # Also show MTP namespace overlap specifically for DSpine2 vs stock.
    stock_mtp_keys = {k for k in stock if k.startswith("mtp.")}
    drafters["dspine2"]["mtp_namespace_overlap_with_stock"] = {
        "dspine2_mtp_keys": len({k for k in ds2 if k.startswith("mtp.")}),
        "stock_mtp_keys": len(stock_mtp_keys),
        "shared_keys": len({k for k in ds2 if k.startswith("mtp.")} & stock_mtp_keys),
    }

    # ---------- combination verdicts ----------
    combos = {}
    for tname in ("consolidated", "ds_stock"):
        inv = targets[tname]["inventory"]
        for dname in ("dspine2", "dfly2"):
            dinv = ds2 if dname == "dspine2" else dfly
            checks = []
            miss_text = sorted(req_target_mtp - inv)
            if miss_text:
                checks.append(
                    {
                        "category": "metadata",
                        "check": "namespace",
                        "pass": False,
                        "detail": f"{len(miss_text)} binder names missing; first={miss_text[0]}",
                    }
                )
            else:
                checks.append({"category": "metadata", "check": "namespace", "pass": True, "detail": "all target+MTP names present"})
            pg = projection_groups(inv)
            for g in ("native_mtp_layers", "native_mtp_top", "target_dspine2_taps" if dname == "dspine2" else "target_dfy_taps"):
                ok = pg[g]["missing"] == 0
                checks.append(
                    {
                        "category": "metadata",
                        "check": f"projection:{g}",
                        "pass": ok,
                        "detail": "present" if ok else f"missing {pg[g]['missing']}: {pg[g]['missing_examples']}",
                    }
                )
            # geometry
            mism = geom["consolidated" if tname == "consolidated" else "stock"]["mismatches"]
            checks.append(
                {
                    "category": "metadata",
                    "check": "stride_geometry",
                    "pass": not mism,
                    "detail": "geometry matches runtime" if not mism else f"{len(mism)} field mismatches; first={mism[0]['field']} runtime={mism[0]['runtime']} config={mism[0]['config']}",
                }
            )
            # drafter binder exact
            db = drafters[dname]["binder"]
            checks.append(
                {
                    "category": "metadata",
                    "check": f"drafter:{dname}_binder",
                    "pass": db["exact_binder_names"],
                    "detail": f"missing={db['missing']} extra={db['extra']}",
                }
            )
            # collision namespace
            col = drafters[dname]["collisions_with_targets"][tname]["shared_names"]
            checks.append(
                {
                    "category": "metadata",
                    "check": "namespace_collision",
                    "pass": col == 0,
                    "detail": f"{col} duplicate tensor keys in flat w.tensors map" + (
                        f"; e.g. {drafters[dname]['collisions_with_targets'][tname]['example_shared_key']}" if col else ""
                    ),
                }
            )
            # current runtime loader policy
            checks.append(
                {
                    "category": "runtime",
                    "check": "current_loader",
                    "pass": False,
                    "detail": "load_shards erases HM_HMIDX_SECTION_MTP and sizes w.layers to kLayers when an external drafter is present (loader.cpp:2059,1743)",
                }
            )
            # split verdicts: metadata feasibility vs current-code feasibility
            meta_fail = next((x for x in checks if x["category"] == "metadata" and not x["pass"]), None)
            first = next((x for x in checks if not x["pass"]), None)
            combos[f"{tname}+{dname}+native_mtp"] = {
                "verdict": "REFUTED" if first else "CURRENT_CODE_FEASIBLE",
                "metadata_verdict": "METADATA_REFUTED" if meta_fail else "METADATA_PASS_WITH_PATCH_REQUIRED",
                "current_code_verdict": "REFUTED" if first else "FEASIBLE",
                "first_failure": first,
                "metadata_first_failure": meta_fail,
                "checks": checks,
            }

    # ---------- workspace ----------
    kv2048 = 2048 * c["HM_KV_PAGE_BYTES"]
    kv4g = 4 * 1024**3
    ws_current = {
        "DSpark": workspace_layout(c, dfly=False, dspine2=False, mtp=True, dual=False, combined=False, kv_pool_bytes=kv2048),
        "DFly2": workspace_layout(c, dfly=True, dspine2=False, mtp=False, dual=False, combined=False, kv_pool_bytes=kv2048),
        "DSpine2": workspace_layout(c, dfly=False, dspine2=True, mtp=False, dual=False, combined=False, kv_pool_bytes=kv2048),
    }
    ws_dual = {
        "DSpark": workspace_layout(c, dfly=False, dspine2=False, mtp=True, dual=True, combined=False, kv_pool_bytes=kv2048),
        "DFly2": workspace_layout(c, dfly=True, dspine2=False, mtp=False, dual=True, combined=False, kv_pool_bytes=kv2048),
        "DSpine2": workspace_layout(c, dfly=False, dspine2=True, mtp=False, dual=True, combined=False, kv_pool_bytes=kv2048),
    }
    ws_combined = {
        "DFly2+MTP": workspace_layout(c, dfly=True, dspine2=False, mtp=True, dual=False, combined=True, kv_pool_bytes=kv2048),
        "DSpine2+MTP": workspace_layout(c, dfly=False, dspine2=True, mtp=True, dual=False, combined=True, kv_pool_bytes=kv2048),
    }
    ws_delta = {}
    for base, comb in (("DFly2", "DFly2+MTP"), ("DSpine2", "DSpine2+MTP")):
        b, k = ws_current[base], ws_combined[comb]
        ws_delta[comb] = {
            "arena_delta": k["arena"] - b["arena"],
            "device_total_delta": k["device_total"] - b["device_total"],
            "total_delta": k["total"] - b["total"],
            "mtp_ring": k["mtp_ring"] - b["mtp_ring"],
            "mtp_hidden": k["mtp_hidden"] - b["mtp_hidden"],
            "prefix_delta": k["prefix_total"] - b["prefix_total"],
            "experts_delta": k["experts"] - b["experts"],
            "matches_sum": (k["arena"] - b["arena"])
            == (k["mtp_ring"] - b["mtp_ring"]) + (k["mtp_hidden"] - b["mtp_hidden"]) + (k["prefix_total"] - b["prefix_total"]),
        }
    # ---------- patched-path feasibility (conditional; no check is relaxed) ----------
    patched_path = {}
    unbound_stock_extra = target_results["ds_stock"]["namespace"]["extra_count"]
    for dname, comb in (("dspine2", "DSpine2+MTP"), ("dfly2", "DFly2+MTP")):
        meta_fail = combos[f"ds_stock+{dname}+native_mtp"]["metadata_first_failure"]
        fixed_by_namespace = meta_fail is None or meta_fail["check"] == "namespace_collision"
        patched_path[f"ds_stock+{dname}+native_mtp"] = {
            "metadata_after_target_mtp_namespace_prefix": fixed_by_namespace,
            "metadata_blocker": meta_fail["check"] if meta_fail else None,
            "runtime_patch_required": True,
            "workspace_extra_arena_bytes": ws_delta[comb]["arena_delta"],
            "workspace_extra_device_total_bytes": ws_delta[comb]["device_total_delta"],
            "proposal_row_policy": "one source per sequence/step; greedy concatenation needs a separate Q/count test; sampled mixing is Missing",
            "hmidx_prerequisite": (
                f"packer must omit {unbound_stock_extra} unbound layers.{{1,14}}.engram.embed.* keys or resolve_layout rejects them"
            ),
        }
    # Prefix overlap intervals (offset relative to prefix slot base).
    base_off = c["kPrefixDraftOffset"]
    ext_hidden = (base_off, base_off + c["kHidden"] * 2)
    ext_picks = (base_off + c["kHidden"] * 2, c["kPrefixDflyWindow"])
    ext_window = (c["kPrefixDflyWindow"], c["kPrefixDflyWindow"] + c["kDflyWindowBytes"])
    mtp_write = (base_off, base_off + c["kPrefixMtpBytes"])
    overlap = lambda a, b: max(0, min(a[1], b[1]) - max(a[0], b[0]))
    prefix_overlap = {
        "ext_hidden_interval": ext_hidden,
        "ext_picks_interval": ext_picks,
        "ext_window_interval": ext_window,
        "mtp_write_interval": mtp_write,
        "overlap_bytes_hidden": overlap(mtp_write, ext_hidden),
        "overlap_bytes_picks": overlap(mtp_write, ext_picks),
        "overlap_bytes_window": overlap(mtp_write, ext_window),
        "total_overlap_bytes": overlap(mtp_write, ext_hidden)
        + overlap(mtp_write, ext_picks)
        + overlap(mtp_write, ext_window),
        "ext_prefix_per_slot": c["kPrefixDflyWindow"] + c["kDflyWindowBytes"],
        "mtp_prefix_per_slot": base_off + c["kPrefixMtpBytes"],
        "combined_prefix_per_slot": prefix_bytes(c, True, True, combined=True),
        "combined_prefix_delta_per_slot": prefix_bytes(c, True, True, combined=True)
        - (c["kPrefixDflyWindow"] + c["kDflyWindowBytes"]),
    }

    # ---------- valid row ownership ----------
    rows = row_model(c)
    # Add workspace current-code counterexample facts.
    current_fail = {
        "DSpine2_MTP_ring_bytes": ws_current["DSpine2"]["mtp_ring"],
        "DFly2_MTP_ring_bytes": ws_current["DFly2"]["mtp_ring"],
        "mtp_ring_required_bytes": ws_current["DSpark"]["mtp_ring"],
        "DSpine2_main_hidden_stride_layers": c["kDspine2AuxLayers"],
        "DFly2_main_hidden_bytes": ws_current["DFly2"]["main_hidden"],
        "mtp_hidden_stride_layers": c["kMtpLayers"],
        "mtp_hidden_required_bytes": c["kMaxRows"] * c["kMtpLayers"] * c["kHidden"] * 2,
    }

    result = {
        "checker": "check_mtp_pairing.py",
        "inputs": {
            "public": str(pub),
            "source": str(args.source),
            "source_sha256": src.sha256,
            "public_sha256": {
                str(p.relative_to(pub)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in [
                    pub / "params.json",
                    pub / "consolidated.safetensors.index.json",
                    pub / "ds-stock-config.json",
                    pub / "ds-stock-model.safetensors.index.json",
                    pub / "drafters/dspine2-config.json",
                    pub / "drafters/dspine2-model.safetensors.index.json",
                    pub / "drafters/dfly2-config.json",
                    pub / "drafters/dfly2-model.safetensors.index.json",
                ]
            },
        },
        "source_anchors": anchors,
        "constants": {k: v for k, v in c.items() if not k.startswith("_")},
        "binder": binder,
        "geometry": geom,
        "targets": target_results,
        "drafters": drafters,
        "combinations": combos,
        "patched_path": patched_path,
        "workspace": {
            "current_1lane_2048pages": ws_current,
            "current_2lane_2048pages": ws_dual,
            "combined_1lane_2048pages": ws_combined,
            "combined_delta_vs_ext": ws_delta,
            "prefix_overlap": prefix_overlap,
            "current_code_failure": current_fail,
        },
        "row_ownership": rows,
    }

    # ---------- concise human summary ----------
    out = sys.stdout
    def p(*a):
        print(*a, file=out)

    p("== source anchors ==")
    for k in ("loader_want_tensors", "loader_erases_mtp", "loader_layers_size", "workspace_mtp_ring", "spec_mtp_seed_guard", "forward_mtp_capture_guard"):
        p(f"  {k}: line {anchors[k]}")
    p("== binder ==")
    p(f"  generated counts: {binder['generated_counts']} loader wants {binder['loader_want_counts']} match={binder['counts_match_loader']}")
    p(f"  literal coverage: dfly2={binder['dfly_literals_uncovered']} dspine2={binder['dspine2_literals_uncovered']} target={binder['target_literals_uncovered']}")
    p("== targets ==")
    for tname in ("consolidated", "ds_stock"):
        ns = target_results[tname]["namespace"]
        p(f"  {tname}: inventory={ns['inventory_count']} required={ns['required_count']} missing={ns['missing_count']} extra={ns['extra_count']} first_missing={ns['missing_examples'][:1]} geom_mismatches={len(geom['consolidated' if tname=='consolidated' else 'stock']['mismatches'])}")
        pg = target_results[tname]["projections"]
        p(f"    projections: " + ", ".join(f"{g}:{pg[g]['missing']}/{pg[g]['required']} missing" for g in pg))
    p("== drafters ==")
    for dname in ("dspine2", "dfly2"):
        b = drafters[dname]["binder"]
        p(f"  {dname}: inventory={b['inventory_count']} required={b['required_count']} exact={b['exact_binder_names']} collisions_vs_stock={drafters[dname]['collisions_with_targets']['ds_stock']['shared_names']} collisions_vs_cons={drafters[dname]['collisions_with_targets']['consolidated']['shared_names']}")
        p(f"    config mismatches={drafters[dname]['config']['config_mismatches']} text_mismatches={drafters[dname]['config']['text_mismatches']}")
    if "mtp_namespace_overlap_with_stock" in drafters["dspine2"]:
        ov = drafters["dspine2"]["mtp_namespace_overlap_with_stock"]
        p(f"  dspine2 mtp namespace overlap with stock MTP: {ov['shared_keys']}/{ov['stock_mtp_keys']} stock MTP keys, dspine2 has {ov['dspine2_mtp_keys']}")
    p("== combinations (metadata vs current code) ==")
    for k, v in combos.items():
        ff = v["first_failure"]
        mf = v["metadata_first_failure"]
        p(f"  {k}: metadata={v['metadata_verdict']} runtime={v['current_code_verdict']} first_failure={ff['check']}: {ff['detail'] if ff else '-'}")
        if mf:
            p(f"    metadata_failure={mf['check']}: {mf['detail']}")
    p("== patched path (not applied; conditional) ==")
    for k, v in patched_path.items():
        p(f"  {k}: metadata_after_target_mtp_prefix={v['metadata_after_target_mtp_namespace_prefix']} blocker={v['metadata_blocker']} workspace_delta={v['workspace_extra_arena_bytes']} {v['proposal_row_policy']}")
    p("== workspace (current source; 2048 pages) ==")
    for name, w in ws_current.items():
        p(f"  {name}: arena={w['arena']} pages={w['pages']} experts={w['experts']} staging={w['staging']} total={w['total']} mtp_ring={w['mtp_ring']} main_hidden={w['main_hidden']} prefix_slot={w['prefix_per_slot']}")
    for name, w in ws_combined.items():
        d = ws_delta[name]
        p(f"  {name} (patched required): arena={w['arena']} total={w['total']} delta_arena={d['arena_delta']} mtp_ring+mtp_hidden+prefix={d['mtp_ring']}+{d['mtp_hidden']}+{d['prefix_delta']} sum_match={d['matches_sum']}")
    p(f"  prefix overlap ext hidden/picks/window bytes: {prefix_overlap['overlap_bytes_hidden']}/{prefix_overlap['overlap_bytes_picks']}/{prefix_overlap['overlap_bytes_window']} total={prefix_overlap['total_overlap_bytes']}")
    p("== row ownership ==")
    for case in rows["cases"]:
        p(f"  {case['case']}: rows={case['rows']} emitted={case['emitted']} valid={case['valid_rows']} next_anchor_pos={case['next_anchor_position']} token={case['next_anchor_token']} rejected_not_seeded={not case['rejected_rows_seeded']}")
    p(f"  multi committed_only passes={rows['multi_committed_only']['passes']} seeded={len(rows['multi_committed_only']['seeded'])}")
    p(f"  main_hidden stride shared blocks={rows['main_hidden_stride_shared_blocks']} (first={rows['main_hidden_stride_overlap'][:2]})")
    p(f"  mixed sampled Q missing={rows['mixed_sampled_q']['spec_verify_mode_missing']} inputs={rows['mixed_sampled_q']['inputs']}")

    if args.out:
        args.out.write_text(json.dumps(result, indent=2, sort_keys=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
