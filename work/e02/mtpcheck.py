#!/usr/bin/env python3
"""mtpcheck - metadata-only compatibility checker for native MTP / drafting contracts.

Reads checkpoint *metadata* only (GGUF headers, safetensors headers/indexes, config JSON).
Never reads tensor data, never executes upstream code, never touches the network.

Verdicts per contract dimension are MATCH / MISMATCH / UNKNOWN. A metadata MATCH is a
necessary condition for compatibility, never a sufficient one: it cannot prove numerical
equivalence, only that the declared contracts do not already contradict each other.

Usage:
  mtpcheck.py scan   --gguf F [--gguf F ...] [--st-header F ...] [--st-index F]
                     [--hf-config F] [--inference-config F] [--params F] [-o META.json]
  mtpcheck.py native META.json              # verify a checkpoint carries its declared MTP head
  mtpcheck.py compare TARGET.json DRAFTER.json
  mtpcheck.py selftest [--fixtures DIR]
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
import re
import struct
import sys
from typing import Any

MATCH, MISMATCH, UNKNOWN = "MATCH", "MISMATCH", "UNKNOWN"

# ---------------------------------------------------------------- readers

_SZ = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}
_FMT = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
_GGML_TYPES = {0: "F32", 1: "F16", 30: "BF16", 39: "MXFP4", 40: "NVFP4", 43: "F8_E4M3"}
_LLAMA_FTYPE = {0: "ALL_F32", 1: "MOSTLY_F16", 30: "MOSTLY_IQ4_XS", 31: "MOSTLY_IQ1_M",
                32: "MOSTLY_BF16", 38: "MOSTLY_MXFP4_MOE", 39: "MOSTLY_NVFP4"}


def sha256_file(path: str, limit: int | None = None) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        while True:
            chunk = fh.read(1 << 20)
            if not chunk:
                break
            h.update(chunk)
            if limit is not None and fh.tell() >= limit:
                break
    return h.hexdigest()


def read_json(path: str) -> Any:
    with open(path, "r", encoding="utf-8") as fh:
        return json.load(fh)


class _HeaderReader:
    """Streaming reader for a container header; hashes exactly the bytes it consumes."""

    def __init__(self, fh):
        self.fh = fh
        self.off = 0
        self.h = hashlib.sha256()

    def take(self, n: int) -> bytes:
        blob = self.fh.read(n)
        if len(blob) != n:
            raise ValueError(f"truncated header at byte {self.off} (wanted {n})")
        self.off += n
        self.h.update(blob)
        return blob

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        return self.take(self.u64()).decode("utf-8", "replace")

    def value(self, t: int):
        if t == 8:
            return self.string()
        if t == 9:
            et, n = self.u32(), self.u64()
            if et == 8:
                return [self.string() for _ in range(n)]
            if et not in _SZ:
                raise ValueError(f"unsupported array element type {et}")
            blob = self.take(_SZ[et] * n)
            return [struct.unpack_from("<" + _FMT[et], blob, i * _SZ[et])[0] for i in range(n)]
        if t not in _SZ:
            raise ValueError(f"unsupported KV type {t}")
        return struct.unpack("<" + _FMT[t], self.take(_SZ[t]))[0]


def read_gguf(path: str) -> dict:
    """Parse a GGUF v3 header: metadata KV + tensor-info table.

    Only the header region is read, so a 45 GB shard costs a few megabytes, not 45 GB.
    """
    with open(path, "rb") as fh:
        r = _HeaderReader(fh)
        if r.take(4) != b"GGUF":
            raise ValueError(f"{path}: not a GGUF file")
        version, tensor_count, kv_count = r.u32(), r.u64(), r.u64()
        kv: dict[str, Any] = {}
        for _ in range(kv_count):
            key = r.string()
            kv[key] = r.value(r.u32())
        tensors = []
        for _ in range(tensor_count):
            name = r.string()
            nd = r.u32()
            dims = [r.u64() for _ in range(nd)]
            tt, toff = r.u32(), r.u64()
            tensors.append({"name": name, "dims": dims, "type": tt, "offset": toff})
        header_end, header_sha256 = r.off, r.h.hexdigest()
    return {"version": version, "kv": kv, "tensors": tensors, "header_end": header_end,
            "header_sha256": header_sha256, "size": os.path.getsize(path)}

def read_st_header(path: str) -> dict:
    """Parse a safetensors header (8-byte length prefix + JSON). Tensor data is not read."""
    with open(path, "rb") as fh:
        prefix = fh.read(8)
        n = struct.unpack("<Q", prefix)[0]
        raw = fh.read(n)
    return json.loads(raw.decode("utf-8"))


def norm_name(name: str) -> str:
    return re.sub(r"[0-9]+", "N", name)


def fingerprint_strings(items: list[str]) -> dict:
    """Hash a whole string array; a prefix hash would hide a tail mismatch."""
    h = hashlib.sha256()
    for s in items:
        h.update(s.encode("utf-8", "surrogatepass"))
        h.update(b"\x00")
    return {"count": len(items), "sha256": h.hexdigest()}


# ---------------------------------------------------------------- contract building

_ALIAS = {
    # HF config.json  ->  canonical
    "hidden_size": "dim",
    "num_hidden_layers": "n_layers",
    "num_attention_heads": "n_heads",
    "num_key_value_heads": "n_kv_heads",
    "num_experts_per_tok": "n_activated_experts",
    "n_routed_experts": "n_routed_experts",
    "num_nextn_predict_layers": "n_mtp_layers",
    "dspark_num_experts_per_tok": "dspark_n_activated_experts",
    "sliding_window": "window_size",
    "max_position_embeddings": "max_position_embeddings",
    "moe_intermediate_size": "moe_inter_dim",
    "qk_rope_head_dim": "rope_head_dim",
    "routed_scaling_factor": "route_scale",
    "scoring_func": "score_func",
}


def canonical_hf_config(cfg: dict) -> dict:
    """Flatten an HF config (possibly nested text_config/vision_config) into canonical keys."""
    out: dict[str, Any] = {}
    text = cfg.get("text_config") if isinstance(cfg.get("text_config"), dict) else {}
    for src in (cfg, text):
        for k, v in src.items():
            if k in ("text_config", "vision_config", "quantization_config"):
                continue
            out[_ALIAS.get(k, k)] = v
    if isinstance(cfg.get("quantization_config"), dict):
        out["quantization_config"] = cfg["quantization_config"]
    if isinstance(cfg.get("vision_config"), dict):
        out["vision_config"] = cfg["vision_config"]
    return out


def build_contract(meta: dict) -> dict:
    """Turn raw scanned metadata into the normalized contract record used by every check."""
    c: dict[str, Any] = {
        "identity": {}, "provenance": {}, "vocab": {}, "positional": {},
        "recurrence": {}, "mtp": {}, "sampling": {}, "tensors": {},
    }
    src = meta.get("source", {})
    c["identity"]["source"] = src
    hf = canonical_hf_config(meta.get("hf_config") or {})
    inf = meta.get("inference_config") or {}
    params = meta.get("params") or {}
    gguf_kv = meta.get("gguf_kv") or {}
    tensors = meta.get("tensors") or []

    # ---- identity / provenance
    c["identity"]["name"] = (gguf_kv.get("general.name") or hf.get("_name_or_path")
                             or params.get("_name") or meta.get("label") or "unknown")
    c["identity"]["architecture"] = (gguf_kv.get("general.architecture")
                                    or (hf.get("architectures") or [None])[0]
                                    or meta.get("architecture") or "unknown")
    c["identity"]["base_model"] = gguf_kv.get("general.base_model.0.name") or hf.get("_base_model")
    c["identity"]["finetune"] = gguf_kv.get("general.finetune")
    c["identity"]["license"] = gguf_kv.get("general.license.name") or gguf_kv.get("general.license")
    c["identity"]["file_type"] = _LLAMA_FTYPE.get(gguf_kv.get("general.file_type"),
                                                     gguf_kv.get("general.file_type"))
    tags = gguf_kv.get("general.tags") or []
    c["provenance"]["tags"] = tags
    c["provenance"]["declared_finetune"] = bool(gguf_kv.get("general.finetune"))
    c["provenance"]["abliterated_tag"] = any(t in ("abliterated", "uncensored", "obliterated")
                                            for t in tags)
    c["provenance"]["declared_dtype"] = (hf.get("dtype") or inf.get("dtype")
                                         or params.get("dtype"))
    c["provenance"]["declared_expert_dtype"] = inf.get("expert_dtype") or params.get("experts_fake_quant")
    c["provenance"]["quantization"] = hf.get("quantization_config")

    # ---- vocab / detokenization
    tok = gguf_kv.get("tokenizer.ggml.tokens")
    merges = gguf_kv.get("tokenizer.ggml.merges")
    if isinstance(tok, list):
        c["vocab"]["token_count"] = len(tok)
        c["vocab"]["tokens_fp"] = fingerprint_strings(tok)
    if isinstance(merges, list):
        c["vocab"]["merge_count"] = len(merges)
        c["vocab"]["merges_fp"] = fingerprint_strings(merges)
    c["vocab"]["vocab_size"] = (gguf_kv.get("nemochonk.vocab_size") or hf.get("vocab_size")
                                or inf.get("vocab_size") or params.get("vocab_size"))
    c["vocab"]["tokenizer_model"] = gguf_kv.get("tokenizer.ggml.model")
    c["vocab"]["pre"] = gguf_kv.get("tokenizer.ggml.pre")
    for key, dst in (("bos", "bos_id"), ("eos", "eos_id"), ("padding", "pad_id"),
                     ("unknown", "unk_id")):
        v = gguf_kv.get(f"tokenizer.ggml.{key}_token_id")
        if v is not None:
            c["vocab"][dst] = v
    for key in ("bos_token_id", "eos_token_id", "pad_token_id"):
        if hf.get(key) is not None:
            c["vocab"][key] = hf[key]
    c["vocab"]["add_bos"] = gguf_kv.get("tokenizer.ggml.add_bos_token")
    c["vocab"]["add_eos"] = gguf_kv.get("tokenizer.ggml.add_eos_token")
    c["vocab"]["special_token_count"] = gguf_kv.get("_special_token_count")
    c["vocab"]["id_shift_vs_tekken"] = gguf_kv.get("_id_shift_vs_tekken")

    # ---- positional
    p = c["positional"]
    p["rope_theta"] = (gguf_kv.get("nemochonk.rope.freq_base") or hf.get("rope_theta")
                       or inf.get("rope_theta") or params.get("rope_theta"))
    rs = hf.get("rope_scaling") or {}
    p["rope_scaling_type"] = rs.get("rope_type")
    p["rope_factor"] = rs.get("factor", inf.get("rope_factor"))
    p["beta_fast"] = rs.get("beta_fast", inf.get("beta_fast"))
    p["beta_slow"] = rs.get("beta_slow", inf.get("beta_slow"))
    p["original_max_position"] = rs.get("original_max_position_embeddings", inf.get("original_seq_len"))
    p["rope_head_dim"] = hf.get("rope_head_dim") or inf.get("rope_head_dim")
    p["head_dim"] = (gguf_kv.get("nemochonk.attention.key_length") or hf.get("head_dim")
                     or inf.get("head_dim") or params.get("head_dim"))
    p["n_heads"] = (gguf_kv.get("nemochonk.attention.head_count") or hf.get("n_heads")
                    or inf.get("n_heads") or params.get("n_heads"))
    p["window_size"] = (gguf_kv.get("nemochonk.attention.sliding_window") or hf.get("window_size")
                        or inf.get("window_size") or params.get("window_size"))
    p["max_position_embeddings"] = (gguf_kv.get("nemochonk.context_length")
                                    or hf.get("max_position_embeddings")
                                    or params.get("max_position_embeddings"))

    # ---- recurrence (linear-attention / GDP state)
    r = c["recurrence"]
    gdp = params.get("gdp") or {}
    r["conv_kernel"] = gguf_kv.get("nemochonk.ssm.conv_kernel") or gdp.get("conv_kernel_size")
    r["group_count"] = gguf_kv.get("nemochonk.ssm.group_count") or gdp.get("n_qk_heads")
    r["state_size"] = gguf_kv.get("nemochonk.ssm.state_size") or gdp.get("qk_head_dim")
    r["time_step_rank"] = gguf_kv.get("nemochonk.ssm.time_step_rank") or gdp.get("n_v_heads")
    r["inner_size"] = gguf_kv.get("nemochonk.ssm.inner_size")
    r["decay_min"] = gguf_kv.get("nemochonk.ssm.decay_min") or (gdp.get("decay") or {}).get("lower_bound")
    r["hyper_connection_count"] = (gguf_kv.get("nemochonk.hyper_connection.count")
                                   or (params.get("residual") or {}).get("wide_residual", {}).get("num_residuals"))
    r["present"] = any(v is not None for v in r.values())

    # ---- tensors
    t = c["tensors"]
    t["count"] = len(tensors)
    dtype_hist: dict[str, int] = {}
    for item in tensors:
        if item.get("dtype"):
            d = item["dtype"]
        elif item.get("type") is not None:
            d = _GGML_TYPES.get(item["type"], str(item["type"]))
        else:
            d = "UNKNOWN"
        dtype_hist[d] = dtype_hist.get(d, 0) + 1
    t["dtype_histogram"] = dict(sorted(dtype_hist.items()))
    pats: dict[str, int] = {}
    for item in tensors:
        pats[norm_name(item["name"])] = pats.get(norm_name(item["name"]), 0) + 1
    t["patterns"] = dict(sorted(pats.items()))
    t["names_sha256"] = hashlib.sha256(
        "\n".join(sorted(item["name"] for item in tensors)).encode()).hexdigest() if tensors else None
    mtp_like = [item["name"] for item in tensors
                if re.search(r"mtp|nextn|next_n|dflash|dspark|markov|confidence|draft", item["name"], re.I)]
    t["mtp_like_count"] = len(mtp_like)
    t["mtp_like_sample"] = sorted(mtp_like)[:12]

    # ---- mtp declaration
    m = c["mtp"]
    m["declared_stages"] = (hf.get("n_mtp_layers") or inf.get("n_mtp_layers")
                            or (params.get("mtp") or {}).get("n_layers"))
    m["declared_depth"] = (params.get("mtp") or {}).get("depth")
    m["block_size"] = hf.get("dspark_block_size") or inf.get("dspark_block_size")
    m["noise_token_id"] = hf.get("dspark_noise_token_id") or inf.get("dspark_noise_token_id")
    m["target_layer_ids"] = hf.get("dspark_target_layer_ids") or inf.get("dspark_target_layer_ids")
    m["markov_rank"] = hf.get("dspark_markov_rank") or inf.get("dspark_markov_rank")
    m["dspark_experts"] = hf.get("dspark_n_routed_experts") or inf.get("dspark_n_routed_experts")
    m["dspark_activated"] = hf.get("dspark_n_activated_experts") or inf.get("dspark_n_activated_experts")
    m["trunk_experts"] = (hf.get("n_routed_experts") or inf.get("n_routed_experts")
                          or params.get("num_experts")
                          or (params.get("moe") or {}).get("num_experts"))
    m["mtp_namespace"] = _mtp_namespace(tensors)
    m["tensors_present"] = t["mtp_like_count"] > 0

    # ---- sampling / RNG
    s = c["sampling"]
    s["norm_strategy"] = (params.get("mtp") or {}).get("norm_strategy")
    s["target_activation_layers"] = (params.get("mtp") or {}).get("target_activation_layers")
    s["mtp_is_moe"] = (params.get("mtp") or {}).get("is_moe")
    s["mtp_dsa"] = (params.get("mtp") or {}).get("dsa")
    return c


def _mtp_namespace(tensors: list[dict]) -> str | None:
    for item in tensors:
        n = item["name"]
        if n.startswith("mtp."):
            return "mtp.<stage>.*"
        if n.startswith("mtp_layers."):
            return "mtp_layers.<i>.*"
        if re.match(r"blk\.[0-9]+\.nextn\.", n):
            return "blk.<i>.nextn.*"
    return None


# ---------------------------------------------------------------- native MTP verification

def state_coupling(c: dict) -> dict:
    """Classify what the drafter needs from the live target, versus what it owns.

    This is the line between a proposal-only algorithm (safe to adopt anywhere) and a
    head that is only meaningful inside the target's own forward pass.
    """
    pats = c["tensors"].get("patterns", {})
    own_embed = any(k.startswith(("mtp.N.embed", "mtp_layers.N.embed")) for k in pats)
    own_head = any(k in ("mtp.N.head.weight", "mtp_layers.N.head.weight") for k in pats)
    trunk_embed = pats.get("embed.weight", 0) + pats.get("tok_embeddings.weight", 0)
    trunk_head = pats.get("head.weight", 0) + pats.get("output.weight", 0)
    m, s = c["mtp"], c["sampling"]
    needs_hidden = bool(m.get("target_layer_ids")) or bool(s.get("target_activation_layers"))
    return {
        "draft_owns_embedding": own_embed,
        "draft_owns_lm_head": own_head,
        "trunk_embedding_tensors": trunk_embed,
        "trunk_head_tensors": trunk_head,
        "needs_target_hidden_states": needs_hidden,
        "target_feature_source": m.get("target_layer_ids") or s.get("target_activation_layers"),
    }


def verify_native_mtp(c: dict) -> dict:
    """Check that a checkpoint really carries the MTP head its metadata declares."""
    out: list[dict] = []
    def add(name: str, verdict: str, detail: str) -> None:
        out.append({"check": name, "verdict": verdict, "detail": detail})

    m, t = c["mtp"], c["tensors"]
    stages = m.get("declared_stages")
    ns = m.get("mtp_namespace")
    if not t.get("count"):
        add("tensor_inventory", UNKNOWN, "no tensor inventory supplied")
        return {"checks": out, "state_coupling": None}
    if not m.get("tensors_present"):
        add("mtp_tensors", MISMATCH, "no mtp/nextn/draft tensors in the inventory")
        return {"checks": out, "state_coupling": None}
    if stages is None:
        add("declared_stages", UNKNOWN, "metadata does not declare a stage count")
        return {"checks": out, "state_coupling": None}

    if ns == "mtp.<stage>.*":
        add("namespace", MATCH, "mtp.<stage>.* (DeepSeek DSpark layout)")
        _verify_dspark(c, add)
    elif ns == "mtp_layers.<i>.*":
        add("namespace", MATCH, "mtp_layers.<i>.* (Mistral consolidated layout)")
        _verify_mistral_mtp(c, add)
    else:
        add("namespace", UNKNOWN, f"unrecognised MTP namespace {ns!r}")
    return {"checks": out, "state_coupling": state_coupling(c)}


def _verify_dspark(c: dict, add) -> None:
    m, t = c["mtp"], c["tensors"]
    pats = t["patterns"]
    stages = m["declared_stages"]
    # every stage must carry the full block
    per_stage = ["attn.attn_sink", "attn.kv_norm.weight", "attn.q_norm.weight",
                 "attn.wkv.weight", "attn.wq_a.weight", "attn.wq_b.weight",
                 "attn.wo_a.weight", "attn.wo_b.weight", "attn_norm.weight", "ffn_norm.weight",
                 "ffn.gate.weight", "ffn.gate.bias", "ffn.gate.bias_vl",
                 "ffn.shared_experts.wN.weight", "ffn.experts.N.wN.weight",
                 "hc_attn_base", "hc_attn_fn", "hc_attn_scale",
                 "hc_ffn_base", "hc_ffn_fn", "hc_ffn_scale"]
    for suffix in per_stage:
        n = pats.get(f"mtp.N.{suffix}", 0)
        if suffix.endswith(".wN.weight"):
            # one entry per (stage, weight matrix): w1/w2/w3 all collapse to wN, so the
            # count must be a positive multiple of the stage count, not equal to it.
            ok = n > 0 and n % stages == 0
            add(f"stage_tensor[{suffix}]", MATCH if ok else MISMATCH,
                f"{n} tensors = {n // stages if stages else 0} per stage over {stages} stages")
        elif n == stages:
            add(f"stage_tensor[{suffix}]", MATCH, f"{n}/{stages} stages")
        else:
            add(f"stage_tensor[{suffix}]", MISMATCH, f"{n} present, {stages} stages declared")
    # expert count per stage
    exp = pats.get("mtp.N.ffn.experts.N.wN.weight", 0)
    w_per_expert = 3  # w1/w2/w3 SwiGLU
    if m.get("dspark_experts"):
        want = stages * m["dspark_experts"] * w_per_expert
        add("dspark_expert_count", MATCH if exp == want else MISMATCH,
            f"{exp} expert weight tensors, expected {want} "
            f"({stages} stages x {m['dspark_experts']} experts x {w_per_expert})")
    # first-stage-only tensors
    for suffix in ("main_proj.weight", "main_norm.weight"):
        n = pats.get(f"mtp.N.{suffix}", 0)
        add(f"first_stage_only[{suffix}]", MATCH if n == 1 else MISMATCH, f"{n} present (want 1)")
    # last-stage-only tensors
    for suffix in ("norm.weight", "markov_head.embed.weight", "markov_head.head.weight",
                   "confidence_head.proj.weight"):
        n = pats.get(f"mtp.N.{suffix}", 0)
        add(f"last_stage_only[{suffix}]", MATCH if n == 1 else MISMATCH, f"{n} present (want 1)")
    # draft stages must not carry the trunk sparse-attention machinery
    for suffix in ("attn.indexer.wq_b.weight", "attn.compressor.wkv.weight"):
        n = pats.get(f"mtp.N.{suffix}", 0)
        add(f"stage_must_not_have[{suffix}]", MATCH if n == 0 else MISMATCH, f"{n} present (want 0)")
    # shared trunk tensors the drafter reuses
    for name in ("embed.weight", "head.weight", "norm.weight"):
        n = pats.get(name, 0)
        add(f"trunk_shared[{name}]", MATCH if n == 1 else MISMATCH, f"{n} present (want exactly 1)")
    if m.get("markov_rank"):
        add("markov_rank_declared", MATCH, f"dspark_markov_rank={m['markov_rank']}")
    if m.get("block_size"):
        add("block_size_declared", MATCH, f"dspark_block_size={m['block_size']}")
    if m.get("noise_token_id") is not None:
        vs = c["vocab"].get("vocab_size")
        ok = vs is None or m["noise_token_id"] < vs
        add("noise_token_in_vocab_range", MATCH if ok else MISMATCH,
            f"noise id {m['noise_token_id']} vs vocab_size {vs}")


def _verify_mistral_mtp(c: dict, add) -> None:
    m, t = c["mtp"], c["tensors"]
    pats = t["patterns"]
    stages = m["declared_stages"]
    if stages != 1:
        add("single_mtp_layer", MISMATCH, f"{stages} MTP layers declared (consolidated layout has one)")
    else:
        add("single_mtp_layer", MATCH, "1 MTP layer, repeated for the declared depth")
    need = ["mtp_layers.N.attention.wq.weight", "mtp_layers.N.attention.wk.weight",
            "mtp_layers.N.attention.wv.weight", "mtp_layers.N.attention.wo.weight",
            "mtp_layers.N.attention.indexer.wq_b.weight",
            "mtp_layers.N.attention.indexer.wk.weight",
            "mtp_layers.N.attention_norm.weight", "mtp_layers.N.ffn_norm.weight",
            "mtp_layers.N.gate.weight", "mtp_layers.N.router_biases",
            "mtp_layers.N.routed_expert_up_proj.weight",
            "mtp_layers.N.routed_expert_down_proj.weight",
            "mtp_layers.N.shared_experts.wN.weight", "mtp_layers.N.experts.N.wN.weight",
            "mtp_linear.weight", "mtp_norm.weight", "mtp_norm_e.weight", "mtp_norm_h.weight"]
    for suffix in need:
        n = pats.get(suffix, 0)
        add(f"tensor[{suffix}]", MATCH if n >= 1 else MISMATCH, f"{n} present")
    exp = pats.get("mtp_layers.N.experts.N.wN.weight", 0)
    if m.get("trunk_experts"):
        want = m["trunk_experts"] * 2  # w1/w2
        add("mtp_expert_count", MATCH if exp == want else MISMATCH,
            f"{exp} expert weights, expected {want}")
    if m.get("declared_depth"):
        add("depth_declared", MATCH, f"mtp.depth={m['declared_depth']}")
    if c["sampling"].get("norm_strategy"):
        add("norm_strategy", MATCH, f"{c['sampling']['norm_strategy']} (enorm/hnorm/eh_proj expected)")


# ---------------------------------------------------------------- comparison

def _cmp(a: Any, b: Any) -> str:
    if a is None or b is None:
        return UNKNOWN
    return MATCH if a == b else MISMATCH


def compare(target: dict, drafter: dict) -> dict:
    rows: list[dict] = []
    def row(dim: str, verdict: str, detail: str) -> None:
        rows.append({"dimension": dim, "verdict": verdict, "detail": detail})

    tv, dv = target["vocab"], drafter["vocab"]
    row("vocab_size", _cmp(tv.get("vocab_size"), dv.get("vocab_size")),
        f"target={tv.get('vocab_size')} drafter={dv.get('vocab_size')}")
    row("token_count", _cmp(tv.get("token_count"), dv.get("token_count")),
        f"target={tv.get('token_count')} drafter={dv.get('token_count')}")
    for key, label in (("tokens_fp", "token_array"), ("merges_fp", "merges_array")):
        a, b = tv.get(key), dv.get(key)
        if a and b:
            row(label, MATCH if a["sha256"] == b["sha256"] else MISMATCH,
                f"sha256 over {a['count']} vs {b['count']} entries")
        else:
            row(label, UNKNOWN, "one side has no array")
    for key in ("bos_id", "eos_id", "pad_id", "unk_id"):
        row(f"tokenizer_{key}", _cmp(tv.get(key), dv.get(key)),
            f"target={tv.get(key)} drafter={dv.get(key)}")
    row("tokenizer_pre", _cmp(tv.get("pre"), dv.get("pre")),
        f"target={tv.get('pre')} drafter={dv.get('pre')}")
    row("add_bos", _cmp(tv.get("add_bos"), dv.get("add_bos")),
        f"target={tv.get('add_bos')} drafter={dv.get('add_bos')}")
    row("add_eos", _cmp(tv.get("add_eos"), dv.get("add_eos")),
        f"target={tv.get('add_eos')} drafter={dv.get('add_eos')}")
    row("id_shift_vs_tekken", _cmp(tv.get("id_shift_vs_tekken"), dv.get("id_shift_vs_tekken")),
        f"target={tv.get('id_shift_vs_tekken')} drafter={dv.get('id_shift_vs_tekken')}")

    tp, dp = target["positional"], drafter["positional"]
    for key in ("rope_theta", "rope_head_dim", "head_dim", "n_heads", "window_size",
                "rope_scaling_type", "rope_factor", "beta_fast", "beta_slow",
                "original_max_position", "max_position_embeddings"):
        row(f"positional_{key}", _cmp(tp.get(key), dp.get(key)),
            f"target={tp.get(key)} drafter={dp.get(key)}")

    tr, dr = target["recurrence"], drafter["recurrence"]
    for key in ("conv_kernel", "group_count", "state_size", "time_step_rank",
                "inner_size", "decay_min", "hyper_connection_count"):
        row(f"recurrence_{key}", _cmp(tr.get(key), dr.get(key)),
            f"target={tr.get(key)} drafter={dr.get(key)}")

    tm, dm = target["mtp"], drafter["mtp"]
    for key in ("declared_stages", "declared_depth", "block_size", "noise_token_id",
                "target_layer_ids", "markov_rank", "mtp_namespace"):
        row(f"mtp_{key}", _cmp(tm.get(key), dm.get(key)),
            f"target={tm.get(key)} drafter={dm.get(key)}")

    tt, dt = target["tensors"], drafter["tensors"]
    row("tensor_names", _cmp(tt.get("names_sha256"), dt.get("names_sha256")),
        "sorted tensor-name inventory hash")
    row("dtype_histogram", _cmp(tt.get("dtype_histogram"), dt.get("dtype_histogram")),
        f"target={tt.get('dtype_histogram')} drafter={dt.get('dtype_histogram')}")

    # provenance gate: any declared modification is disqualifying regardless of metadata agreement
    gate = MATCH
    reasons = []
    for side, c in (("target", target), ("drafter", drafter)):
        pr = c["provenance"]
        if pr.get("declared_finetune"):
            gate = MISMATCH
            reasons.append(f"{side} declares finetune={c['identity'].get('finetune')!r}")
        if pr.get("abliterated_tag"):
            gate = MISMATCH
            reasons.append(f"{side} carries abliterated/uncensored tags")
    row("native_weights_gate", gate, "; ".join(reasons) or "no declared weight modification")

    summary = {MATCH: 0, MISMATCH: 0, UNKNOWN: 0}
    for r in rows:
        summary[r["verdict"]] += 1
    blocking = [r for r in rows if r["verdict"] == MISMATCH]
    return {
        "rows": rows,
        "summary": summary,
        "metadata_compatible": not blocking,
        "note": "A metadata match is necessary, not sufficient: it cannot prove numerical "
                "equivalence or that the acceptance rule preserves the target distribution.",
    }


# ---------------------------------------------------------------- scan driver

def scan(args: argparse.Namespace) -> dict:
    meta: dict[str, Any] = {"source": {}}
    tensors: list[dict] = []
    if args.gguf:
        kv_all: dict[str, Any] = {}
        for path in args.gguf:
            g = read_gguf(path)
            kv_all.update(g["kv"])
            tensors.extend(g["tensors"])
            meta["source"].setdefault("gguf", []).append(
                {"file": os.path.basename(path), "size": g["size"], "version": g["version"],
                 "header_end": g["header_end"], "header_sha256": g["header_sha256"]})
        meta["gguf_kv"] = kv_all
        # count the leading special-token block in the token array
        toks = kv_all.get("tokenizer.ggml.tokens")
        if isinstance(toks, list):
            n = 0
            while n < len(toks) and (toks[n].startswith("<") or toks[n].startswith("[")):
                n += 1
            kv_all["_special_token_count"] = n
    for path in args.st_header or []:
        hdr = read_st_header(path)
        for name, info in hdr.items():
            if name == "__metadata__":
                continue
            tensors.append({"name": name, "dims": list(info.get("shape", [])),
                            "dtype": info.get("dtype")})
        meta["source"].setdefault("st_header", []).append(
            {"file": os.path.basename(path), "sha256": sha256_file(path)})
    for path in args.st_index or []:
        idx = read_json(path)
        wm = idx.get("weight_map", {})
        for name in wm:
            tensors.append({"name": name, "dims": [], "dtype": None})
        meta["source"].setdefault("st_index", []).append(
            {"file": os.path.basename(path), "sha256": sha256_file(path), "tensors": len(wm),
             "metadata": idx.get("metadata")})
    for path, key in ((args.hf_config, "hf_config"), (args.inference_config, "inference_config"),
                      (args.params, "params")):
        if path:
            meta[key] = read_json(path)
            meta["source"][key] = {"file": os.path.basename(path), "sha256": sha256_file(path)}
    if args.id_shift is not None:
        meta.setdefault("gguf_kv", {})["_id_shift_vs_tekken"] = args.id_shift
    meta["tensors"] = tensors
    if args.label:
        meta["label"] = args.label
    if args.architecture:
        meta["architecture"] = args.architecture
    return build_contract(meta)


def tokenizer_shift(gguf_path: str, tekken_head: str) -> dict:
    """Compare a GGUF token array with the head of an upstream tekken.json.

    tekken.json stores {"rank", "token_bytes" (base64), "token_str"}; a GGUF stores the
    same tokens as GPT-2 byte-level strings. Only the entries that parse out of the
    supplied head are compared, so this is a prefix check, not a full tokenizer proof.
    A usable id space shows up as one constant offset with nothing missing.
    """
    g = read_gguf(gguf_path)
    tokens = g["kv"].get("tokenizer.ggml.tokens")
    if not isinstance(tokens, list):
        return {"error": "no tokenizer.ggml.tokens", "single_constant_offset": False}
    with open(tekken_head, "rb") as fh:
        raw = fh.read().decode("utf-8", "replace")
    entries = re.findall(r'\{\s*"rank":\s*(\d+),\s*"token_bytes":\s*"([^"]*)"', raw)
    printable = list(range(33, 127)) + list(range(161, 173)) + list(range(174, 256))
    chars = printable[:]
    extra = 0
    for b in range(256):
        if b not in printable:
            printable.append(b)
            chars.append(256 + extra)
            extra += 1
    byte_to_char = dict(zip(printable, (chr(c) for c in chars)))
    index = {t: i for i, t in enumerate(tokens)}
    offsets: dict[int, int] = {}
    missing = 0
    for rank_s, tb in entries:
        enc = "".join(byte_to_char[x] for x in base64.b64decode(tb))
        j = index.get(enc)
        if j is None:
            missing += 1
            continue
        d = j - int(rank_s)
        offsets[d] = offsets.get(d, 0) + 1
    return {
        "entries_checked": len(entries),
        "missing_in_gguf": missing,
        "offset_histogram": {str(k): v for k, v in sorted(offsets.items(), key=lambda kv: -kv[1])[:8]},
        "single_constant_offset": len(offsets) == 1 and missing == 0,
        "offset": next(iter(offsets)) if len(offsets) == 1 else None,
    }

def check_specials(gguf_path: str, params_path: str) -> dict:
    """Do the ids a checkpoint declares for special tokens land on special tokens?

    A model that declares image_token_id=10 while the token array puts a byte token at
    index 10 is describing a different id space than the container it ships in.
    """
    g = read_gguf(gguf_path)
    tokens = g["kv"].get("tokenizer.ggml.tokens") or []
    ve = (read_json(params_path) or {}).get("vision_encoder") or {}
    rows = []
    for field in ("image_token_id", "image_break_token_id", "image_end_token_id"):
        if field not in ve:
            continue
        tid = ve[field]
        tok = tokens[tid] if isinstance(tid, int) and 0 <= tid < len(tokens) else None
        rows.append({"field": field, "id": tid, "token": tok,
                     "looks_special": bool(tok) and (tok.startswith("<") or tok.startswith("["))})
    return {"rows": rows,
            "all_declared_ids_land_on_special_tokens": bool(rows) and all(r["looks_special"] for r in rows)}

def sublayer_map(params_path: str, headers: list[str]) -> dict:
    """Align a hybrid-layer pattern with the tensor indices that actually carry weights.

    A loader that assumes "tensor index == pattern position" is wrong whenever an FFN
    sublayer is stored under the preceding attention sublayer index.
    """
    pat = (read_json(params_path) or {}).get("hybrid_layer_pattern", "")
    kinds: dict[int, set] = {}
    for path in headers:
        for name in read_st_header(path):
            m = re.match(r"layers\.([0-9]+)\.(.*)", name)
            if not m:
                continue
            idx, rest = int(m.group(1)), m.group(2)
            got = kinds.setdefault(idx, set())
            if rest.startswith("attention.indexer"):
                got.add("indexer")
            elif rest.startswith(("attention.decay", "attention.w_beta", "attention.wo_gate")) or "_conv1d" in rest:
                got.add("gdp")
            elif rest.startswith("attention"):
                got.add("attn")
            elif rest.startswith(("experts", "gate", "router_biases", "routed_expert", "shared_experts")):
                got.add("moe")
            elif rest.startswith("ffn.ffn"):
                got.add("dense")
    rows = [{"pos": i, "letter": ch, "kinds": sorted(kinds.get(i, []))} for i, ch in enumerate(pat)]
    orphaned = [r["pos"] for r in rows if r["letter"] == "E" and "moe" not in r["kinds"]]
    return {
        "pattern_length": len(pat),
        "distinct_tensor_indices": len(kinds),
        "moe_positions_without_own_tensors": orphaned,
        "identity_mapping_holds": not orphaned,
        "rows": rows,
    }

# ---------------------------------------------------------------- selftest

def selftest(fixtures: str) -> int:
    """Every fixture is a corrupted twin of one base contract; each must break exactly one
    dimension and leave the others alone. A checker that cannot see the difference fails."""
    base = read_json(os.path.join(fixtures, "base_target.json"))
    twin = read_json(os.path.join(fixtures, "base_drafter.json"))
    expect = read_json(os.path.join(fixtures, "expectations.json"))
    failures: list[str] = []

    # control: identical contracts must agree everywhere except the provenance gate
    same = compare(base, twin)
    bad = [r for r in same["rows"] if r["verdict"] == MISMATCH]
    if bad:
        failures.append("control pair reported MISMATCH: " + ", ".join(r["dimension"] for r in bad))

    for name, spec in expect["corruptions"].items():
        path = os.path.join(fixtures, f"{name}.json")
        cand = read_json(path)
        res = compare(base, cand)
        got = {r["dimension"] for r in res["rows"] if r["verdict"] == MISMATCH}
        want = set(spec["expect_mismatch"])
        if got != want:
            failures.append(f"{name}: expected {sorted(want)}, got {sorted(got)}")
        if spec.get("expect_unknown"):
            unk = {r["dimension"] for r in res["rows"] if r["verdict"] == UNKNOWN}
            for dim in spec["expect_unknown"]:
                if dim not in unk:
                    failures.append(f"{name}: expected UNKNOWN on {dim}")
    # native-MTP fixtures
    for name, spec in expect.get("native", {}).items():
        cand = read_json(os.path.join(fixtures, f"{name}.json"))
        got = {r["check"]: r["verdict"] for r in verify_native_mtp(cand)["checks"]}
        for check, want in spec.items():
            if got.get(check) != want:
                failures.append(f"{name}: native check {check} expected {want}, got {got.get(check)}")

    for f in failures:
        print("FAIL", f)
    print(f"selftest: {len(expect['corruptions'])} corruptions, "
          f"{len(expect.get('native', {}))} native fixtures, {len(failures)} failures")
    return 1 if failures else 0


def main(argv: list[str]) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("scan")
    s.add_argument("--gguf", action="append")
    s.add_argument("--st-header", action="append")
    s.add_argument("--st-index", action="append")
    s.add_argument("--hf-config")
    s.add_argument("--inference-config")
    s.add_argument("--params")
    s.add_argument("--label")
    s.add_argument("--architecture",
                   help="architecture id when the metadata files do not declare one")
    s.add_argument("--id-shift", type=int,
                   help="verified GGUF-id minus upstream-tokenizer-rank offset")
    s.add_argument("-o", "--out")
    sp = sub.add_parser("specials")
    sp.add_argument("--gguf", required=True)
    sp.add_argument("--params", required=True)
    sl = sub.add_parser("sublayers")
    sl.add_argument("--params", required=True)
    sl.add_argument("--st-header", action="append", required=True)
    k = sub.add_parser("tokshift")
    k.add_argument("--gguf", required=True)
    k.add_argument("--tekken-head", required=True,
                   help="first bytes of an upstream tekken.json (rank/token_bytes entries)")
    n = sub.add_parser("native")
    n.add_argument("meta")
    c = sub.add_parser("compare")
    c.add_argument("target")
    c.add_argument("drafter")
    t = sub.add_parser("selftest")
    t.add_argument("--fixtures", default=os.path.join(os.path.dirname(__file__), "fixtures"))
    args = ap.parse_args(argv)

    if args.cmd == "scan":
        contract = scan(args)
        text = json.dumps(contract, indent=2, sort_keys=True)
        if args.out:
            with open(args.out, "w", encoding="utf-8") as fh:
                fh.write(text + "\n")
        else:
            print(text)
        return 0
    if args.cmd == "specials":
        res = check_specials(args.gguf, args.params)
        print(json.dumps(res, indent=2))
        return 0 if res["all_declared_ids_land_on_special_tokens"] else 1
    if args.cmd == "sublayers":
        res = sublayer_map(args.params, args.st_header)
        print(json.dumps(res, indent=2))
        return 0 if res["identity_mapping_holds"] else 1
    if args.cmd == "tokshift":
        res = tokenizer_shift(args.gguf, args.tekken_head)
        print(json.dumps(res, indent=2))
        return 0 if res["single_constant_offset"] else 1
    if args.cmd == "native":
        res = verify_native_mtp(read_json(args.meta))
        print(json.dumps(res, indent=2))
        return 0 if not any(r["verdict"] == MISMATCH for r in res["checks"]) else 1
    if args.cmd == "compare":
        res = compare(read_json(args.target), read_json(args.drafter))
        print(json.dumps(res, indent=2))
        return 0 if res["metadata_compatible"] else 1
    return selftest(args.fixtures)


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
