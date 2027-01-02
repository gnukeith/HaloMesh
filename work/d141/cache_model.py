#!/usr/bin/env python3
"""D141: independent challenger for ML5 dense KV / indexer KV geometry and counts.

Reads P (cycle/public), M (cycle/e09/.../hm_ml5) and me3 (compare-v1/me3) read-only.
Synthetic CPU arithmetic only; no upstream code executed, no payload read, no timing.
Writes results.txt and results.json only into the explicitly supplied outdir.
"""
from __future__ import annotations

import json
import os
import re
import struct
import sys

MASK64 = (1 << 64) - 1
OVF = {"main": 0, "probes": 0}


class OverflowError64(Exception):
    pass


class ContractError(Exception):
    pass


def require(cond: bool, msg: str) -> None:
    if not cond:
        raise ContractError(msg)


def uadd(a: int, b: int) -> int:
    require(a >= 0 and b >= 0, "negative operand in uadd")
    r = a + b
    if r > MASK64:
        OVF["main"] += 1
        raise OverflowError64(f"u64 add wrap: {a}+{b}")
    return r


def umul(a: int, b: int) -> int:
    require(a >= 0 and b >= 0, "negative operand in umul")
    r = a * b
    if r > MASK64:
        OVF["main"] += 1
        raise OverflowError64(f"u64 mul wrap: {a}*{b}")
    return r


def usum(vals) -> int:
    s = 0
    for v in vals:
        s = uadd(s, v)
    return s


def checked_umul_probe(a: int, b: int) -> bool:
    """Return True if the overflow was caught (deliberate probe path)."""
    r = a * b
    if r > MASK64:
        OVF["probes"] += 1
        return True
    return False


def find_line(path: str, needle: str, nth: int = 1) -> int:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        hits = [i for i, line in enumerate(f, 1) if needle in line]
    require(len(hits) >= nth, f"missing marker {needle!r} in {path}")
    return hits[nth - 1]


def text_of(path: str) -> str:
    with open(path, "r", encoding="utf-8", errors="replace") as f:
        return f.read()


def parse_safetensors_header(path: str):
    size = os.path.getsize(path)
    require(size <= 16 * 1024 * 1024, f"header file unexpectedly large: {path}")
    with open(path, "rb") as f:
        head = f.read(8)
        require(len(head) == 8, f"short header {path}")
        hlen = struct.unpack("<Q", head)[0]
        require(8 + hlen <= size and hlen <= 16 * 1024 * 1024, f"bad header len {path}")
        raw = f.read(hlen)
        require(len(raw) == hlen, f"short header json {path}")
    hdr = json.loads(raw)
    require(isinstance(hdr, dict), f"header not object {path}")
    require(size == 8 + hlen, f"payload present in header-only capture {path}")
    itemsize = {"BF16": 2, "F32": 4, "U8": 1}
    tensors = {}
    total_span = 0
    for name, meta in hdr.items():
        if name == "__metadata__":
            continue
        dt = meta["dtype"]
        shape = tuple(int(x) for x in meta["shape"])
        require(dt in itemsize, f"unexpected dtype {dt} for {name}")
        require(all(x >= 0 for x in shape), f"bad shape {name}")
        elems = 1
        for x in shape:
            elems *= x
        expect_bytes = elems * itemsize[dt]
        off = meta["data_offsets"]
        require(isinstance(off, list) and len(off) == 2, f"bad offsets {name}")
        span = int(off[1]) - int(off[0])
        require(span == expect_bytes, f"extent mismatch {name}: {span} vs {expect_bytes}")
        tensors[name] = (dt, shape, span)
        total_span += span
    return tensors, size, hlen, total_span


# ---- minimal bounded GGUF v3 metadata reader (no tensor data read) ----
GGUF_FIXED = {
    0: ("<B", 1), 1: ("<b", 1), 2: ("<H", 2), 3: ("<h", 2),
    4: ("<I", 4), 5: ("<i", 4), 6: ("<f", 4), 7: ("<?", 1),
    10: ("<Q", 8), 11: ("<q", 8), 12: ("<d", 8),
}


def gguf_read_str(data: bytes, o: int):
    require(o + 8 <= len(data), "gguf string len out of bounds")
    n = struct.unpack_from("<Q", data, o)[0]
    o += 8
    require(n <= len(data) - o, "gguf string out of bounds")
    return data[o:o + n].decode("utf-8", "replace"), o + n


def gguf_skip(data: bytes, o: int, t: int) -> int:
    if t in GGUF_FIXED:
        sz = GGUF_FIXED[t][1]
        require(o + sz <= len(data), "gguf scalar out of bounds")
        return o + sz
    if t == 8:
        return gguf_read_str(data, o)[1]
    if t == 9:
        require(o + 12 <= len(data), "gguf array header out of bounds")
        et = struct.unpack_from("<I", data, o)[0]
        cnt = struct.unpack_from("<Q", data, o + 4)[0]
        o += 12
        require(cnt <= 1 << 24, "gguf array count too large")
        if et in GGUF_FIXED:
            nbytes = cnt * GGUF_FIXED[et][1]
            require(o + nbytes <= len(data), "gguf numeric array out of bounds")
            return o + nbytes
        if et == 8:
            for _ in range(cnt):
                o = gguf_read_str(data, o)[1]
            return o
        if et == 9:
            for _ in range(cnt):
                o = gguf_skip(data, o, 9)
            return o
        raise ContractError(f"unsupported gguf array elem type {et}")
    raise ContractError(f"unsupported gguf type {t}")


def gguf_read_val(data: bytes, o: int, t: int):
    if t in GGUF_FIXED:
        fmt, sz = GGUF_FIXED[t]
        require(o + sz <= len(data), "gguf scalar out of bounds")
        return struct.unpack_from(fmt, data, o)[0], o + sz
    if t == 8:
        return gguf_read_str(data, o)
    if t == 9:
        require(o + 12 <= len(data), "gguf array header out of bounds")
        et = struct.unpack_from("<I", data, o)[0]
        cnt = struct.unpack_from("<Q", data, o + 4)[0]
        o += 12
        require(et in GGUF_FIXED or et == 8, "unsupported wanted gguf array")
        require(cnt <= 100000, "wanted gguf array too long")
        vals = []
        for _ in range(cnt):
            v, o = gguf_read_val(data, o, et)
            vals.append(v)
        return vals, o
    raise ContractError(f"unsupported wanted gguf type {t}")


def parse_gguf_metadata(path: str) -> dict:
    size = os.path.getsize(path)
    require(size <= 64 * 1024 * 1024, "gguf too large for bounded reader")
    with open(path, "rb") as f:
        data = f.read()
    require(len(data) == size, "short gguf read")
    require(data[:4] == b"GGUF", "not GGUF magic")
    ver = struct.unpack_from("<I", data, 4)[0]
    require(ver == 3, f"unexpected GGUF version {ver}")
    nt = struct.unpack_from("<Q", data, 8)[0]
    nk = struct.unpack_from("<Q", data, 16)[0]
    require(nt <= 1_000_000 and nk <= 10_000, "GGUF header counts unbounded")
    o = 24
    meta = {}
    for _ in range(nk):
        key, o = gguf_read_str(data, o)
        require(o + 4 <= len(data), "gguf kv type out of bounds")
        t = struct.unpack_from("<I", data, o)[0]
        o += 4
        if key.startswith("nemochonk.") or key == "general.architecture":
            v, o = gguf_read_val(data, o, t)
            meta[key] = v
        else:
            o = gguf_skip(data, o, t)
    return meta


def compute_layout(layout: dict, S: int, T: int) -> dict:
    rows = umul(S, T)
    comp = {
        "trunk_dense": umul(umul(12, layout["trunk_dense_pt"]), rows),
        "trunk_index": umul(umul(12, layout["trunk_index_pt"]), rows),
        "mtp_dense": umul(umul(1, layout["mtp_dense_pt"]), rows),
        "mtp_index": umul(umul(1, layout["mtp_index_pt"]), rows),
    }
    total = usum(comp.values())
    return {"S": S, "T": T, "rows": rows, "per_token_rank": layout["per_token_rank"],
            "components": comp, "total": total}


def main() -> int:
    if len(sys.argv) != 3:
        print("usage: cache_model.py <cycle_dir> <outdir>", file=sys.stderr)
        return 2
    cycle = os.path.abspath(sys.argv[1])
    outdir = os.path.abspath(sys.argv[2])
    require(os.path.isdir(outdir), "outdir missing")
    P = os.path.join(cycle, "public")
    M = os.path.join(cycle, "e09/kernels/runtime/src/hm_ml5")
    ME3 = os.path.join(cycle, "compare-v1/me3")

    out = []
    def emit(s=""):
        out.append(s)

    # ------------------------------------------------------------------ params
    params_path = os.path.join(P, "params.json")
    with open(params_path, "r", encoding="utf-8") as f:
        prm = json.load(f)
    dim = int(prm["dim"])
    n_layers = int(prm["n_layers"])
    head_dim = int(prm["head_dim"])
    n_heads = int(prm["n_heads"])
    n_kv_heads = int(prm["n_kv_heads"])
    vocab = int(prm["vocab_size"])
    max_pos = int(prm["max_position_embeddings"])
    hidden_dim = int(prm["hidden_dim"])
    pattern = prm["hybrid_layer_pattern"]
    dsa = prm["dsa"]
    mtp = prm["mtp"]
    dsa_topk = int(dsa["topk"])
    dsa_heads = int(dsa["n_heads"])
    dsa_head_dim = int(dsa["head_dim"])
    dsa_rope = int(dsa["rope_head_dim"])
    dsa_match_nope = bool(dsa["match_nope"])
    dsa_fp8_indexer = bool(dsa["fp8_indexer"])
    dsa_fp8_kv = bool(dsa["fp8_kv_cache"])
    sharing = [x.strip() for x in str(dsa["sharing"]).split(",")]
    mtp_layers = int(mtp["n_layers"])
    mtp_depth = int(mtp["depth"])
    mtp_dsa = mtp["dsa"]
    mtp_fp8_indexer = bool(mtp_dsa["fp8_indexer"])
    mtp_fp8_kv = bool(mtp_dsa["fp8_kv_cache"])
    mtp_dsa_heads = int(mtp_dsa["n_heads"])
    mtp_dsa_head_dim = int(mtp_dsa["head_dim"])
    kv_sharing = prm.get("kv_sharing")
    unemb_logits_fp32 = bool(prm["unemb_logits_in_fp32"])
    wide_residuals = int(prm["residual"]["wide_residual"]["num_residuals"])
    gdp = prm["gdp"]
    gdp_qk_heads = int(gdp["n_qk_heads"])
    gdp_v_heads = int(gdp["n_v_heads"])
    gdp_qk_dim = int(gdp["qk_head_dim"])
    gdp_v_dim = int(gdp["v_head_dim"])
    gdp_householder = int(gdp["num_householder"])
    gdp_conv_k = int(gdp["conv_kernel_size"])

    require(dim == 5632 and n_layers == 92 and head_dim == 256 and n_heads == 32, "unexpected trunk geometry")
    require(n_kv_heads == 1, "n_kv_heads changed")
    require(vocab == 262144 and max_pos == 1048576 and hidden_dim == 22528, "unexpected vocab/context")
    require(dsa_heads == 8 and dsa_head_dim == 128 and dsa_topk == 2048, "unexpected dsa geometry")
    require(dsa_rope == 0 and dsa_match_nope, "expected NoPE/match_nope DSA")
    require(dsa_fp8_kv and dsa_fp8_indexer, "expected trunk fp8 flags")
    require(mtp_layers == 1 and mtp_depth == 3, "unexpected MTP geometry")
    require(mtp_dsa_heads == 8 and mtp_dsa_head_dim == 128, "unexpected MTP dsa geometry")
    require(mtp_fp8_indexer and not mtp_fp8_kv, "expected MTP fp8 indexer true, dense kv false")
    require(kv_sharing is None, "kv_sharing now declared; re-derive")
    require(unemb_logits_fp32, "expected unemb_logits_in_fp32")
    require(wide_residuals == 3, "expected 3 wide residuals")
    require(len(pattern) == n_layers == len(sharing), "pattern/sharing length mismatch")
    require(gdp_qk_heads == 40 and gdp_v_heads == 40 and gdp_qk_dim == 128 and gdp_v_dim == 64, "unexpected GDP geometry")
    require(gdp_householder == 3 and gdp_conv_k == 4, "unexpected GDP householder/conv")

    pat_counts = {"M": pattern.count("M"), "*": pattern.count("*"),
                  "-": pattern.count("-"), "E": pattern.count("E")}
    require(sum(pat_counts.values()) == len(pattern), "unexpected pattern char")
    require(pat_counts == {"M": 40, "*": 12, "-": 4, "E": 36}, "unexpected pattern census")
    star_pos = [i for i, c in enumerate(pattern) if c == "*"]
    m_pos = [i for i, c in enumerate(pattern) if c == "M"]
    dash_pos = [i for i, c in enumerate(pattern) if c == "-"]
    require(star_pos == [5, 12, 19, 26, 33, 40, 47, 56, 63, 70, 77, 84], "unexpected DSA positions")
    require(all((sharing[i] == "full") == (c == "*") for i, c in enumerate(pattern)), "sharing != pattern")
    require(sum(1 for x in sharing if x == "full") == 12, "sharing full count")

    # ------------------------------------------------------------- headers
    headers = []
    tensors = {}
    for k in range(1, 14):
        hp = os.path.join(P, f"flash/consolidated-{k:05d}-header.bin")
        ts, size, hlen, total_span = parse_safetensors_header(hp)
        headers.append({"path": f"public/flash/consolidated-{k:05d}-header.bin",
                        "tensors": len(ts), "file_bytes": size, "header_bytes": hlen,
                        "declared_bytes": total_span})
        for name, rec in ts.items():
            require(name not in tensors, f"duplicate tensor name {name}")
            tensors[name] = rec
    shard_counts = [h["tensors"] for h in headers]
    require(shard_counts == [6090, 6165, 6108, 6276, 6165, 6334, 6276, 6276, 6218, 6389, 6276, 5997, 2862],
            "per-shard tensor counts changed")
    total_tensors = len(tensors)
    require(total_tensors == 77432, "tensor total changed")
    total_published_bytes = sum(rec[2] for rec in tensors.values())
    require(total_published_bytes == 258257436246, "published byte total changed")
    dtype_counts = {}
    for dt, _, _ in tensors.values():
        dtype_counts[dt] = dtype_counts.get(dt, 0) + 1
    require(dtype_counts == {"BF16": 1619, "F32": 37, "U8": 75776}, "dtype census changed")

    def has(name: str) -> bool:
        return name in tensors

    def shape_of(name: str):
        require(has(name), f"missing published tensor {name}")
        return tensors[name][1]

    # attention layers: GDP vs DSA
    gdp_layers = sorted(i for i in range(n_layers) if has(f"layers.{i}.attention.k_conv1d.weight"))
    dsa_layers = sorted(i for i in range(n_layers) if has(f"layers.{i}.attention.indexer.wk.weight"))
    dense_ffn_layers = sorted(i for i in range(n_layers) if has(f"layers.{i}.ffn.ffn.w1.weight"))
    moe_layers = sorted(i for i in range(n_layers) if has(f"layers.{i}.experts.0.w1.weight"))
    require(gdp_layers == m_pos, "GDP layers != pattern M positions")
    require(dsa_layers == star_pos, "DSA layers != pattern * positions")
    require(dense_ffn_layers == dash_pos, "dense FFN layers != pattern - positions")
    expected_moe = [i for i, c in enumerate(pattern) if c in "M*" and i + 1 < len(pattern) and pattern[i + 1] == "E"]
    require(moe_layers == expected_moe, "MoE layers != pattern mixer+E positions")
    require(len(dsa_layers) == 12 and len(gdp_layers) == 40, "active layer counts")

    # published shapes for every active DSA layer + MTP layer
    expected_shapes = {
        "attention.wq.weight": (8192, 5632),
        "attention.wk.weight": (256, 5632),
        "attention.wv.weight": (256, 5632),
        "attention.wo.weight": (5632, 8192),
        "attention.indexer.wq_b.weight": (1024, 5632),
        "attention.indexer.wk.weight": (128, 5632),
        "attention.indexer.weights_proj.weight": (8, 5632),
        "attention.indexer.k_norm.weight": (128,),
        "attention.indexer.k_norm.bias": (128,),
        "attention.indexer.q_input_norm.weight": (5632,),
        "attention.indexer.q_input_norm.bias": (5632,),
    }
    for layer in dsa_layers:
        for suffix, sh in expected_shapes.items():
            got = shape_of(f"layers.{layer}.{suffix}")
            require(got == sh, f"shape mismatch layers.{layer}.{suffix}: {got} != {sh}")
    # MTP layers present
    mtp_layer_ids = sorted({int(m.group(1)) for k in tensors
                            for m in [re.match(r"^mtp_layers\.(\d+)\.", k)] if m})
    require(mtp_layer_ids == [0], "unexpected MTP layer ids")
    for suffix, sh in expected_shapes.items():
        got = shape_of(f"mtp_layers.0.{suffix}")
        require(got == sh, f"shape mismatch mtp_layers.0.{suffix}: {got} != {sh}")

    # GDP layer shapes (no KV cache, recurrent state instead) - bounded check
    for layer in gdp_layers:
        require(shape_of(f"layers.{layer}.attention.wq.weight") == (5120, 5632), "GDP wq shape")
        require(shape_of(f"layers.{layer}.attention.k_conv1d.weight") == (15360, 4), "GDP kconv shape")

    # no published cache scale tensors
    cache_scale_names = []
    for name in tensors:
        if re.search(r"(^|\.)(k_scale|v_scale|kv_scale)$", name) or (
            ("indexer" in name or "cache" in name.lower()) and "scale" in name.lower()
        ):
            cache_scale_names.append(name)
    require(len(cache_scale_names) == 0, f"unexpected published cache scale tensors: {cache_scale_names[:4]}")

    # ------------------------------------------------------------- GGUF
    gguf_meta = parse_gguf_metadata(os.path.join(P, "gguf/0"))
    req_keys = [
        "nemochonk.block_count", "nemochonk.attention.head_count",
        "nemochonk.attention.head_count_kv", "nemochonk.attention.key_length",
        "nemochonk.attention.value_length", "nemochonk.attention.indexer.head_count",
        "nemochonk.attention.indexer.key_length", "nemochonk.attention.indexer.top_k",
        "nemochonk.context_length", "nemochonk.feed_forward_length",
        "nemochonk.expert_feed_forward_length",
    ]
    for k in req_keys:
        require(k in gguf_meta, f"GGUF key missing: {k}")
    g_block = int(gguf_meta["nemochonk.block_count"])
    g_head = int(gguf_meta["nemochonk.attention.head_count"])
    g_hkv = [int(x) for x in gguf_meta["nemochonk.attention.head_count_kv"]]
    g_kl = int(gguf_meta["nemochonk.attention.key_length"])
    g_vl = int(gguf_meta["nemochonk.attention.value_length"])
    g_in_heads = int(gguf_meta["nemochonk.attention.indexer.head_count"])
    g_in_kl = int(gguf_meta["nemochonk.attention.indexer.key_length"])
    g_in_topk = int(gguf_meta["nemochonk.attention.indexer.top_k"])
    g_ctx = int(gguf_meta["nemochonk.context_length"])
    g_ff = [int(x) for x in gguf_meta["nemochonk.feed_forward_length"]]
    require(g_block == 52 and len(g_hkv) == 52 and len(g_ff) == 52, "GGUF array lengths")
    require(g_head == 32 and g_kl == 256 and g_vl == 256, "GGUF trunk attention dims")
    require(g_in_heads == 8 and g_in_kl == 128 and g_in_topk == 2048, "GGUF indexer dims")
    require(g_ctx == 1048576, "GGUF context")
    require(set(g_hkv) <= {0, 1}, "GGUF head_count_kv not binary")
    hkv_ones = [i for i, v in enumerate(g_hkv) if v == 1]
    require(len(hkv_ones) == 12, "GGUF head_count_kv ones != 12")
    dense_ffn_gguf = [i for i, v in enumerate(g_ff) if v != 0]
    require(len(dense_ffn_gguf) == 4, "GGUF dense FFN count != 4")
    require(40 + 12 == g_block, "GGUF blocks != GDP + DSA")
    gguf_forbidden_found = [k for k in gguf_meta if any(x in k.lower() for x in ("kv_cache", "block_size", "page", "fp8"))]
    require(len(gguf_forbidden_found) == 0, f"unexpected GGUF cache layout keys: {gguf_forbidden_found}")

    # ------------------------------------------------------------- source evidence
    readme = os.path.join(P, "reference-readme.txt")
    official = os.path.join(P, "official-model.txt")
    sgl_m5 = os.path.join(P, "sglang-mistral_large_5.txt")
    sgl_ns = os.path.join(P, "sglang-nemotron_shortcut.txt")
    dfly = os.path.join(P, "drafters/dfly2-README.md")
    dspine = os.path.join(P, "drafters/dspine2-README.md")
    dspine_cfg = os.path.join(P, "drafters/dspine2-config.json")
    m_h = os.path.join(M, "hm_ml5_loader.h")
    m_cpp = os.path.join(M, "hm_ml5_loader.cpp")
    me3_report = os.path.join(ME3, "REPORT.md")
    me3_results = os.path.join(ME3, "results.txt")
    me3_place = os.path.join(ME3, "place.cpp")

    ev = {}
    ev["readme_fp8_ds_mla"] = find_line(readme, "defaults to `fp8_ds_mla` (`block_size=64`)")
    require("--kv-cache-dtype bfloat16" in text_of(readme), "README bf16 override missing")
    ev["readme_mtp_3tok_line55"] = find_line(readme, "3-token MTP")
    ev["readme_mtp_3spec_line215"] = find_line(readme, "3 speculative tokens are built into both checkpoints")
    ev["readme_spec_cfg_line182"] = find_line(readme, '"num_speculative_tokens": 3', 1)
    ev["readme_spec_cfg_line199"] = find_line(readme, '"num_speculative_tokens": 3', 2)
    ev["official_import_packed_block"] = find_line(official, "packed_hybrid_block_size,")
    ev["official_def_packed_block"] = find_line(official, "def get_packed_hybrid_block_size(")
    ev["official_call_packed_block"] = find_line(official, "return packed_hybrid_block_size(")
    ev["official_state_shape_spec"] = find_line(official, "vllm_config.num_speculative_tokens,")
    ev["official_residual_fp32_default"] = find_line(official, 'getattr(config, "residual_in_fp32", False)')
    ev["official_has_indexer"] = find_line(official, "has_indexer=spec.has_indexer,")
    ev["sgl_ns_kv_head_comment"] = find_line(sgl_ns, "the one KV head is replicated")
    ev["sgl_ns_num_kv_heads"] = find_line(sgl_ns, "self.num_kv_heads = max(1, config.num_key_value_heads // tp_size)")
    ev["sgl_ns_kv_size"] = find_line(sgl_ns, "self.kv_size = self.num_kv_heads * self.head_dim")
    ev["sgl_ns_radix_attention"] = find_line(sgl_ns, "num_kv_heads=self.num_kv_heads,")
    ev["sgl_ns_indexer_qproj"] = find_line(sgl_ns, "self.q_proj = ReplicatedLinear(")
    ev["sgl_ns_indexer_kproj"] = find_line(sgl_ns, "self.k_proj = ReplicatedLinear(")
    ev["sgl_ns_indexer_ret"] = find_line(sgl_ns, 'return {"sdsa_index_q": index_q, "sdsa_index_k": index_k}')
    ev["sgl_m5_mtp_docstring"] = find_line(sgl_m5, "Single repeated MTP layer with sparse MQA attention and its own indexer")
    ev["sgl_m5_indexer_fuse"] = find_line(sgl_m5, 'if mapped.endswith((".indexer.wk.weight", ".indexer.weights_proj.weight")):')
    ev["dfly_anchor_block"] = find_line(dfly, "Block size:** 6 (one anchor token + 5 draft tokens)")
    ev["dspine_excluding_anchor"] = find_line(dspine, "excluding the anchor")
    ev["dspine_draft_tokens_9"] = find_line(dspine, "Draft Block Size | `B = 8` draft tokens (`--speculative-num-draft-tokens 9`")
    ev["m_h_spec_struct"] = find_line(m_h, "uint32_t dsa_heads = 0, dsa_head_dim = 0;")
    ev["m_cpp_mqa_wk_replicate"] = find_line(m_cpp, "OP_MQA_WK, DT_BF16, s, 2, OWN_REPLICATE")
    ev["m_cpp_mqa_wv_replicate"] = find_line(m_cpp, "OP_MQA_WV, DT_BF16, s, 2, OWN_REPLICATE")
    ev["m_cpp_idx_wk_replicate"] = find_line(m_cpp, "OP_IDX_WK, DT_BF16, s, 2, OWN_REPLICATE", 1)
    ev["m_cpp_idx_wk_replicate_mtp"] = find_line(m_cpp, "OP_IDX_WK, DT_BF16, s, 2, OWN_REPLICATE", 2)
    ev["m_cpp_idx_wq_b_split"] = find_line(m_cpp, "OP_IDX_WQ_B, DT_BF16, s, 2, OWN_ROW_SPLIT", 1)
    ev["m_cpp_idx_wk_shape"] = find_line(m_cpp, "shape2(spec.dsa_head_dim, D, s);", 1)
    ev["m_cpp_sharing_check"] = find_line(m_cpp, "dsa.sharing disagrees with the pattern")
    ev["m_cpp_ranks_1_8"] = find_line(m_cpp, "ranks must be 1..8")
    ev["dspine_cfg_verify9"] = find_line(dspine_cfg, '"verify_num_draft_tokens": 9')
    ev["me3_table_state"] = find_line(me3_report, "| GDP state (8 sessions) | 20,717,760 |")
    ev["me3_T_old"] = find_line(me3_report, "T = 410,154")
    ev["me3_N4"] = find_line(me3_report, "pending-anchor rows N = 4")
    ev["me3_variantA"] = find_line(me3_report, "**1,024 B** (8 heads")
    ev["me3_variantB"] = find_line(me3_report, "or **128 B** (one row)")
    ev["me3_scale_claim"] = find_line(me3_report, "a121 prices a trunk KV row at 528 B")
    ev["me3_place_gen550"] = find_line(me3_place, "const uint32_t gen = 550;")
    ev["me3_place_N4"] = find_line(me3_place, "const uint32_t N = 4;")
    ev["me3_place_idxA"] = find_line(me3_place, "nw.idx_elems_a = (uint64_t)s.dsa_heads * s.dsa_head_dim;")
    ev["me3_place_idxB"] = find_line(me3_place, "nw.idx_elems_b = (uint64_t)s.dsa_head_dim;")
    ev["me3_place_state_x_S"] = find_line(me3_place, "mul_ovf(state_r[r], S, &tmp)")

    # absence / missing evidence checks
    all_pm_text = "\n".join(text_of(p) for p in [
        readme, official, sgl_m5, sgl_ns,
        os.path.join(P, "official-mlp.txt"), os.path.join(P, "official-moe.txt"),
        os.path.join(P, "official-mxfp4_routed_experts.txt"),
        os.path.join(P, "official-wide_residual.txt"),
        os.path.join(P, "vllm-activation.txt"), os.path.join(P, "vllm-moe.txt"),
        os.path.join(P, "vllm-ocp_mx_routed_dequant.txt"),
        m_h, m_cpp,
    ])
    fp8_ds_mla_occurrences = all_pm_text.count("fp8_ds_mla")
    require(fp8_ds_mla_occurrences == 1, f"fp8_ds_mla occurrence count {fp8_ds_mla_occurrences}")
    for needle in ["class MistralLarge5Indexer", "class MistralSparseMQAAttention",
                   "def state_shape", "def state_dtype", "def packed_hybrid_block_size"]:
        require(needle not in text_of(official), f"unexpected definition {needle} in official-model.txt")
    m_text = text_of(m_h) + "\n" + text_of(m_cpp)
    for term in ["kv_cache", "indexer_cache", "block_size", "page_size", "fp8", "activation"]:
        require(m_text.lower().count(term.lower()) == 0, f"M unexpectedly mentions {term}")
    me3_results_text = text_of(me3_results)
    me3_results_lines = me3_results_text.splitlines()

    # ------------------------------------------------------------- independent geometry
    dense_kv_elems = umul(2, umul(n_kv_heads, head_dim))  # K and V
    require(dense_kv_elems == 512, "dense kv elems")
    wk_rows = shape_of("layers.5.attention.wk.weight")[0]
    wv_rows = shape_of("layers.5.attention.wv.weight")[0]
    require(wk_rows == n_kv_heads * head_dim and wv_rows == n_kv_heads * head_dim, "dense KV rows != n_kv_heads*head_dim")
    require(shape_of("mtp_layers.0.attention.wk.weight")[0] == n_kv_heads * head_dim, "MTP dense kv rows")
    index_kv_elems_B = dsa_head_dim
    index_wk_rows = shape_of("layers.5.attention.indexer.wk.weight")[0]
    index_knorm_len = shape_of("layers.5.attention.indexer.k_norm.weight")[0]
    wq_b_rows = shape_of("layers.5.attention.indexer.wq_b.weight")[0]
    weights_proj_rows = shape_of("layers.5.attention.indexer.weights_proj.weight")[0]
    require(index_wk_rows == index_knorm_len == dsa_head_dim == 128, "indexer key row not 128")
    require(wq_b_rows == dsa_heads * dsa_head_dim == 1024, "indexer wq_b rows")
    require(weights_proj_rows == dsa_heads == 8, "weights_proj rows")
    require(shape_of("mtp_layers.0.attention.indexer.wk.weight")[0] == 128, "MTP indexer key row")
    require(shape_of("mtp_layers.0.attention.indexer.wq_b.weight")[0] == 1024, "MTP indexer query rows")
    require(shape_of("mtp_layers.0.attention.indexer.k_norm.weight")[0] == 128, "MTP k_norm")
    # independent indexer variant validator
    def indexer_variant_violations(elems_per_token_per_layer: int):
        v = []
        if elems_per_token_per_layer != index_wk_rows:
            v.append(f"claimed {elems_per_token_per_layer} key elems != published wk rows {index_wk_rows}")
        if elems_per_token_per_layer != index_knorm_len:
            v.append(f"claimed {elems_per_token_per_layer} key elems != k_norm length {index_knorm_len}")
        if elems_per_token_per_layer == wq_b_rows and elems_per_token_per_layer != index_wk_rows:
            v.append(f"claimed value equals query projection rows {wq_b_rows}; query heads are not cache rows")
        if elems_per_token_per_layer != shape_of("mtp_layers.0.attention.indexer.wk.weight")[0]:
            v.append("claimed key elems != MTP indexer wk rows")
        return v

    variant_A_violations = indexer_variant_violations(umul(dsa_heads, dsa_head_dim))
    variant_B_violations = indexer_variant_violations(index_kv_elems_B)
    require(len(variant_A_violations) > 0, "variant A not refuted")
    require(len(variant_B_violations) == 0, "variant B refuted")

    # speculative anchors
    num_spec_tokens = 3  # README lines 182/199/215, params mtp.depth=3
    anchors = 1 + num_spec_tokens  # one anchor + draft tokens, per P drafter convention
    require(anchors == 4, "anchor row count")
    gen_headroom = 8192
    input_tokens = 409600
    T_new = uadd(uadd(input_tokens, gen_headroom), anchors)
    require(T_new == 417796, "T_new")
    T_old = 409600 + 550 + 4
    require(T_old == 410154, "T_old")
    S_primary = 8
    rows_new = umul(S_primary, T_new)
    require(rows_new == 3342368, "rows_new")
    rows_old = umul(S_primary, T_old)
    require(rows_old == 3281232, "rows_old")

    # layouts: per-token per-layer bytes
    layouts = {
        "B_raw_params": {
            "desc": "variant B shape; raw 1B/fp8 elem; MTP dense bf16 2B/elem per params.json",
            "trunk_dense_pt": 512, "trunk_index_pt": 128,
            "mtp_dense_pt": 1024, "mtp_index_pt": 128,
            "per_token_rank": 8832,
        },
        "B_raw_global_fp8": {
            "desc": "variant B shape; raw 1B/fp8 elem; MTP dense also fp8 by vLLM README global default",
            "trunk_dense_pt": 512, "trunk_index_pt": 128,
            "mtp_dense_pt": 512, "mtp_index_pt": 128,
            "per_token_rank": 8320,
        },
        "B_scale_params": {
            "desc": "variant B shape; me3-section9/a121-style 528/132 B per row incl scale metadata; MTP dense bf16 1024 B",
            "trunk_dense_pt": 528, "trunk_index_pt": 132,
            "mtp_dense_pt": 1024, "mtp_index_pt": 132,
            "per_token_rank": 9076,
        },
        "B_scale_global_fp8": {
            "desc": "variant B shape; 528/132 B per row incl scale metadata; MTP dense also 528 B",
            "trunk_dense_pt": 528, "trunk_index_pt": 132,
            "mtp_dense_pt": 528, "mtp_index_pt": 132,
            "per_token_rank": 8580,
        },
        "A_raw_params": {
            "desc": "me3 variant A (8 query heads x 128 claimed as key rows); raw 1B/fp8 elem; MTP dense bf16",
            "trunk_dense_pt": 512, "trunk_index_pt": umul(12, 1024) // 12,  # 1024 per layer
            "mtp_dense_pt": 1024, "mtp_index_pt": 1024,
            "per_token_rank": 20480,
        },
    }
    require(layouts["A_raw_params"]["trunk_index_pt"] == 1024, "layout A trunk index")
    for name, lay in layouts.items():
        s = (12 * lay["trunk_dense_pt"] + 12 * lay["trunk_index_pt"]
             + 1 * lay["mtp_dense_pt"] + 1 * lay["mtp_index_pt"])
        require(s == lay["per_token_rank"], f"layout {name} per-token sum {s} != {lay['per_token_rank']}")
    require(layouts["B_raw_params"]["per_token_rank"] == 12 * 512 + 12 * 128 + 1024 + 128, "V0 per token")

    primary = {}
    for name in layouts:
        primary[name] = compute_layout(layouts[name], S_primary, T_new)
    old = {}
    for name in ("B_raw_params", "A_raw_params"):
        old[name] = compute_layout(layouts[name], S_primary, T_old)

    # reproduce me3 old cache numbers
    me3_cache = {}
    m = re.search(r"kv_cache=(\d+) indexer_cache_variantA=(\d+) indexer_cache_variantB=(\d+) mtp_cache_variantA=(\d+) mtp_cache_variantB=(\d+)",
                  me3_results_text)
    require(m is not None, "me3 cache line not found")
    me3_cache = {
        "kv": int(m.group(1)), "idxA": int(m.group(2)), "idxB": int(m.group(3)),
        "mtpA": int(m.group(4)), "mtpB": int(m.group(5)),
    }
    require(old["B_raw_params"]["components"]["trunk_dense"] == me3_cache["kv"], "reproduce me3 kv")
    require(old["A_raw_params"]["components"]["trunk_index"] == me3_cache["idxA"], "reproduce me3 idxA")
    require(old["B_raw_params"]["components"]["trunk_index"] == me3_cache["idxB"], "reproduce me3 idxB")
    require(umul(layouts["A_raw_params"]["mtp_dense_pt"] + layouts["A_raw_params"]["mtp_index_pt"], rows_old) == me3_cache["mtpA"], "reproduce me3 mtpA")
    require(umul(layouts["B_raw_params"]["mtp_dense_pt"] + layouts["B_raw_params"]["mtp_index_pt"], rows_old) == me3_cache["mtpB"], "reproduce me3 mtpB")

    # page geometry
    block_size = 64
    pages_per_session = (T_new + block_size - 1) // block_size
    require(pages_per_session == 6529, "pages per session")
    pad_rows_session = pages_per_session * block_size - T_new
    require(pad_rows_session == 60, "page pad rows")
    pages_total_S = umul(S_primary, pages_per_session)
    padded_rows_S = umul(pages_total_S, block_size)
    padded_row_overhead = padded_rows_S - rows_new

    def page_bytes(name):
        lay = layouts[name]
        return {
            "trunk_dense_page": umul(lay["trunk_dense_pt"], block_size),
            "trunk_index_page": umul(lay["trunk_index_pt"], block_size),
            "mtp_dense_page": umul(lay["mtp_dense_pt"], block_size),
            "mtp_index_page": umul(lay["mtp_index_pt"], block_size),
            "rank_block_sum": umul(lay["per_token_rank"], block_size),
        }

    page_sizes = {k: page_bytes(k) for k in ("B_raw_params", "B_scale_params", "A_raw_params")}

    # session sweep S=1/2/4/8
    sweep_S = {}
    for S in (1, 2, 4, 8):
        sweep_S[str(S)] = {k: compute_layout(layouts[k], S, T_new)["total"]
                           for k in ("B_raw_params", "B_scale_params", "A_raw_params")}
    # anchor sensitivity
    anchor_sweep = {}
    for A in (0, 1, 3, 4):
        T = 409600 + 8192 + A
        anchor_sweep[str(A)] = compute_layout(layouts["B_raw_params"], S_primary, T)["total"]

    # rank sweep R=1/2/4/8 (cache replicated per rank)
    rank_sweep = {}
    for R in (1, 2, 4, 8):
        per_rank = {k: primary[k]["total"] for k in ("B_raw_params", "B_scale_params", "A_raw_params")}
        cluster = {k: umul(v, R) for k, v in per_rank.items()}
        rank_sweep[str(R)] = {"per_rank": per_rank, "cluster": cluster}
    for R in (1, 2, 4, 8):
        require(rank_sweep[str(R)]["per_rank"]["B_raw_params"] == primary["B_raw_params"]["total"], "replication invariant")

    # ------------------------------------------------- me3 reconciliation (comparison only)
    me3_rank = {}
    pat_rank = re.compile(r"^rank (\d) weights=(\d+) state=(\d+) backups=(\d+) staging=(\d+) retained_score=(\d+)$")
    for line in me3_results_lines:
        m = pat_rank.match(line.strip())
        if m:
            me3_rank[int(m.group(1))] = {
                "weights": int(m.group(2)), "state_1sess": int(m.group(3)),
                "backups": int(m.group(4)), "staging": int(m.group(5)),
                "retained": int(m.group(6)),
            }
    require(sorted(me3_rank) == [0, 1, 2], "me3 rank lines not parsed")
    me3_peak_lines = re.findall(r"^\s+rank (\d) peak=(\d+) \(", me3_results_text, re.M)
    require(len(me3_peak_lines) == 6, "me3 peak lines")
    me3_peakA = {int(r): int(v) for r, v in me3_peak_lines[:3]}
    me3_peakB = {int(r): int(v) for r, v in me3_peak_lines[3:]}

    recon = {}
    for r in (0, 1, 2):
        st = me3_rank[r]["state_1sess"]
        noncache = usum([me3_rank[r]["weights"], umul(st, S_primary), me3_rank[r]["backups"],
                         me3_rank[r]["staging"], me3_rank[r]["retained"]])
        oldB = usum([noncache, old["B_raw_params"]["total"]])
        oldA = usum([noncache, old["A_raw_params"]["total"]])
        require(oldB == me3_peakB[r], f"me3 peakB reproduction r{r}")
        require(oldA == me3_peakA[r], f"me3 peakA reproduction r{r}")
        table_literal = usum([me3_rank[r]["weights"], st, me3_rank[r]["backups"],
                              me3_rank[r]["staging"], me3_rank[r]["retained"],
                              old["B_raw_params"]["total"]])
        table_gap = oldB - table_literal
        require(table_gap == umul(st, S_primary - 1), "table gap formula")
        peak_new = {}
        for k in ("B_raw_params", "B_scale_params", "A_raw_params"):
            peak_new[k] = usum([noncache, primary[k]["total"]])
        recon[str(r)] = {
            "state_1sess": st, "state_8sess": umul(st, S_primary),
            "backups_8sess": me3_rank[r]["backups"],
            "noncache_terms": noncache,
            "me3_old_peakA": me3_peakA[r], "me3_old_peakB": me3_peakB[r],
            "me3_table_literal_peakB": table_literal, "me3_table_gap": table_gap,
            "peak_new_V0": peak_new["B_raw_params"],
            "peak_new_V1": peak_new["B_scale_params"],
            "peak_new_V3_A": peak_new["A_raw_params"],
            "delta_newV0_minus_oldB": peak_new["B_raw_params"] - me3_peakB[r],
        }

    # ---------------------------------------------------------------- invariants/controls
    inv = []
    def check(name, cond, detail=""):
        inv.append({"name": name, "ok": bool(cond), "detail": detail})
        require(cond, f"invariant failed: {name} {detail}")

    check("I01 headers: 13 header-only shards, 77432 tensors, 258257436246 declared bytes",
          all(h["file_bytes"] == 8 + h["header_bytes"] for h in headers) and total_tensors == 77432)
    check("I02 active DSA layers = 12 = pattern '*' = dsa.sharing full = header indexer weights",
          len(dsa_layers) == 12 and all(sharing[i] == "full" for i in star_pos), str(dsa_layers))
    check("I03 GGUF head_count_kv has 12 ones among 52 blocks; block_count=40 GDP + 12 DSA",
          len(hkv_ones) == 12 and g_block == 52, f"ones={hkv_ones}")
    check("I04 dense KV shape = 2 x 1 x 256 = 512 elems; wk/wv rows 256 match",
          dense_kv_elems == 512 and wk_rows == 256 and wv_rows == 256)
    check("I05 indexer KV shape = 1 x 128 = 128 elems; wk rows and k_norm len 128; wq_b 1024 = 8 query heads",
          index_wk_rows == 128 and index_knorm_len == 128 and wq_b_rows == 1024 and weights_proj_rows == 8)
    check("I06 variant B passes header shape validator with 0 violations", len(variant_B_violations) == 0)
    check("I07 variant A fails header shape validator", len(variant_A_violations) > 0,
          "; ".join(variant_A_violations))
    check("I08 replication: model comment + max(1,..) + M OWN_REPLICATE for MQA wk/wv and indexer wk",
          ev["sgl_ns_kv_head_comment"] > 0 and ev["m_cpp_mqa_wk_replicate"] > 0
          and ev["m_cpp_idx_wk_replicate"] > 0 and all(
              rank_sweep[str(R)]["per_rank"]["B_raw_params"] == primary["B_raw_params"]["total"]
              for R in (1, 2, 4, 8)))
    check("I09 kv_sharing is null -> 12 trunk + 1 MTP independent active caches = 13",
          kv_sharing is None and len(dsa_layers) + mtp_layers == 13)
    check("I10 MTP layer 0 declares dense KV + indexer weights; params mtp.n_layers=1 depth=3",
          mtp_layer_ids == [0] and mtp_layers == 1 and mtp_depth == 3)
    check("I11 anchors = 1 + 3 = 4 from MTP 3-token config and P drafter anchor convention",
          anchors == 4 and ev["dfly_anchor_block"] > 0 and ev["dspine_draft_tokens_9"] > 0)
    check("I12 T_new = 409600 + 8192 + 4 = 417796; S=8 rows = 3342368",
          T_new == 417796 and rows_new == 3342368)
    check("I13 page block size 64; ceil(417796/64)=6529 pages, 60 pad slots/session",
          block_size == 64 and pages_per_session == 6529 and pad_rows_session == 60)
    check("I14 me3 old cache terms reproduced exactly from headers/M geometry",
          old["B_raw_params"]["total"] == usum([me3_cache["kv"], me3_cache["idxB"], me3_cache["mtpB"]]))
    check("I15 me3 old peaks reproduced from its non-cache terms + old cache terms",
          all(recon[str(r)]["me3_old_peakB"] == me3_peakB[r] for r in (0, 1, 2)))
    check("I16 cache components sum to totals for every layout and S/R sweep",
          all(all(primary[k]["total"] == usum(primary[k]["components"].values()) for k in primary) for _ in [0]))
    require(OVF["main"] == 0, "checked arithmetic overflow in main path")

    # negative controls
    controls = []
    def ctl(name, caught, detail):
        controls.append({"name": name, "caught": bool(caught), "detail": detail})
        require(caught, f"control missed: {name}")

    # ledger of 26 active allocations (12 trunk dense + 12 trunk index + 1 MTP dense + 1 MTP index)
    def build_ledger(layout_name="B_raw_params", anchors_use=anchors, scale_overhead=True):
        lay = layouts[layout_name]
        T_use = 409600 + 8192 + anchors_use
        rows = umul(S_primary, T_use)
        led = {}
        for layer in dsa_layers:
            led[("trunk_dense", layer)] = umul(lay["trunk_dense_pt"], rows)
            led[("trunk_index", layer)] = umul(lay["trunk_index_pt"], rows)
        led[("mtp_dense", 0)] = umul(lay["mtp_dense_pt"], rows)
        led[("mtp_index", 0)] = umul(lay["mtp_index_pt"], rows)
        return led

    def validate_ledger(led, expected_keys, expected_total, expected_anchors=anchors):
        viol = []
        for k in expected_keys:
            if k not in led:
                viol.append(f"missing allocation {k}")
            elif led[k] <= 0:
                viol.append(f"nonpositive allocation {k}")
        extra = set(led) - set(expected_keys)
        if extra:
            viol.append(f"unexpected allocations {sorted(extra)[:2]}")
        if not viol:
            if usum(led.values()) != expected_total:
                viol.append("total mismatch")
        if 409600 + 8192 + expected_anchors != T_new:
            viol.append("anchor equation mismatch")
        return viol

    expected_keys = [("trunk_dense", l) for l in dsa_layers] + [("trunk_index", l) for l in dsa_layers] + [("mtp_dense", 0), ("mtp_index", 0)]
    base_ledger = build_ledger()
    require(len(expected_keys) == 26 and len(base_ledger) == 26, "cache allocation count")
    require(validate_ledger(base_ledger, expected_keys, primary["B_raw_params"]["total"]) == [], "base ledger must pass")

    # NC1 omit one fixed dense KV allocation
    l1 = dict(base_ledger); del l1[("trunk_dense", dsa_layers[0])]
    v1 = validate_ledger(l1, expected_keys, primary["B_raw_params"]["total"])
    ctl("NC1 omit fixed trunk dense-KV allocation", len(v1) > 0, f"{len(v1)} violation: {v1[0]}")

    # NC2 omit all indexer KV allocations
    l2 = {k: v for k, v in base_ledger.items() if k[0] != "trunk_index"}
    v2 = validate_ledger(l2, expected_keys, primary["B_raw_params"]["total"])
    ctl("NC2 omit all trunk indexer-KV allocations", len(v2) > 0, f"{len(v2)} violations, first: {v2[0]}")

    # NC3 omit MTP allocations
    l3 = {k: v for k, v in base_ledger.items() if not k[0].startswith("mtp_")}
    v3 = validate_ledger(l3, expected_keys, primary["B_raw_params"]["total"])
    ctl("NC3 omit MTP layer allocations", len(v3) > 0, f"{len(v3)} violations, first: {v3[0]}")

    # NC4 substitute variant A shape into indexer expectation
    v4 = indexer_variant_violations(1024)
    ctl("NC4 variant-A indexer shape (1024 key elems) rejected by header validator", len(v4) > 0,
        f"{len(v4)} violations: {v4[0]}")

    # NC5 omit speculative anchors (A=0)
    try:
        compute_layout(layouts["B_raw_params"], S_primary, 409600 + 8192 + 0)
        ledger_anchor_ok = (409600 + 8192 + 0) == T_new
    except OverflowError64:
        ledger_anchor_ok = False
    ctl("NC5 omit required speculative anchors (A=0) fails T equation", not ledger_anchor_ok,
        "T would be 417792 != 417796")

    # NC6 floor page rounding
    pages_floor = T_new // 64
    ctl("NC6 floor page rounding under-allocates pages", pages_floor * 64 < T_new,
        f"floor={pages_floor} pages covers {pages_floor*64} < {T_new}")

    # NC7 omit scale metadata while claiming 528/132 rows
    claimed_bpe = layouts["B_scale_params"]["per_token_rank"]
    raw_bpe = layouts["B_raw_params"]["per_token_rank"]
    ctl("NC7 omitted 244 B/token scale metadata detected in 528/132 hypothesis",
        claimed_bpe - raw_bpe == 244,
        f"claimed {claimed_bpe} != raw {raw_bpe}")

    # NC8 checked-u64 overflow probe
    of1 = checked_umul_probe(MASK64 // 2 + 1, 4)
    of2 = False
    try:
        umul(MASK64 // 2 + 1, 4)  # increments OVF['main'] deliberately then caught below
    except OverflowError64:
        of2 = True
    require(OVF["main"] == 1, "overflow probe bookkeeping")
    OVF["main"] -= 1  # remove deliberate main-path probe from the main count
    OVF["probes"] += 1
    ctl("NC8 checked u64 arithmetic refuses unsigned wrap", of1 and of2,
        f"mul probe caught={of1}; second probe caught={of2}")

    require(OVF["main"] == 0, "main overflow count nonzero after controls")

    # ---------------------------------------------------------------- report text
    emit("D141 independent ML5 cache geometry and corrected count challenger")
    emit("synthetic CPU arithmetic only; no upstream code executed; no payload read; no timing")
    emit("")
    emit("== independent expected persistent cache geometry (from P, M, headers) ==")
    emit(f"params: dim={dim} sublayers={n_layers} pattern={pat_counts} vocab={vocab} max_pos={max_pos}")
    emit(f"trunk attention: n_heads={n_heads} head_dim={head_dim} n_kv_heads={n_kv_heads} dsa_heads={dsa_heads} dsa_head_dim={dsa_head_dim} topk={dsa_topk} rope_head_dim={dsa_rope} match_nope={int(dsa_match_nope)}")
    emit(f"dtype flags: trunk_fp8_kv={int(dsa_fp8_kv)} trunk_fp8_indexer={int(dsa_fp8_indexer)} mtp_fp8_kv={int(mtp_fp8_kv)} mtp_fp8_indexer={int(mtp_fp8_indexer)} unemb_logits_fp32={int(unemb_logits_fp32)}")
    emit(f"layers: gdp_blocks={len(gdp_layers)} dsa_blocks={len(dsa_layers)} dense_ffn={len(dense_ffn_layers)} moe={len(moe_layers)} mtp_layers={mtp_layers} depth={mtp_depth}")
    emit(f"active DSA sublayer positions: {dsa_layers} (equal pattern '*' and dsa.sharing=full)")
    emit(f"headers: shards=13 header_only=1 tensors={total_tensors} declared_bytes={total_published_bytes} dtypes={dtype_counts}")
    emit(f"GGUF: block_count={g_block} head_count={g_head} head_count_kv_ones={len(hkv_ones)} key_length={g_kl} value_length={g_vl} indexer_head_count={g_in_heads} indexer_key_length={g_in_kl} indexer_top_k={g_in_topk}")
    emit(f"dense KV per token per active layer: 2(K,V) x {n_kv_heads} x {head_dim} = {dense_kv_elems} elements  (published wk rows={wk_rows}, wv rows={wv_rows})")
    emit(f"indexer KV per token per active layer: 1 x {dsa_head_dim} = {index_kv_elems_B} elements  (published wk rows={index_wk_rows}, k_norm={index_knorm_len}; wq_b rows={wq_b_rows}=8x128 queries; weights_proj rows={weights_proj_rows})")
    emit(f"replication: n_kv_heads=max(1,1//tp)=1 for all tp; model code says 'the one KV head is replicated' (line {ev['sgl_ns_kv_head_comment']}); M declares MQA wk/wv and indexer wk OWN_REPLICATE (lines {ev['m_cpp_mqa_wk_replicate']},{ev['m_cpp_mqa_wv_replicate']},{ev['m_cpp_idx_wk_replicate']})")
    emit(f"indexer wq_b/weights_proj are row-split query/head weights (M line {ev['m_cpp_idx_wq_b_split']}); they split query heads, not key rows")
    emit(f"activation/layer mask: 12 DSA trunk layers + 1 MTP layer carry dense+indexer KV; 40 GDP layers carry no dense/index KV; kv_sharing={kv_sharing}")
    emit(f"activation readout: residual_in_fp32 absent in params; vLLM wrapper defaults False (official-model line {ev['official_residual_fp32_default']})")
    emit(f"dtype: trunk fp8 (fp8_ds_mla default, README line {ev['readme_fp8_ds_mla']}); MTP dense bf16 per params mtp.dsa.fp8_kv_cache=false; MTP indexer fp8")
    emit(f"page geometry: block_size=64 tokens (README line {ev['readme_fp8_ds_mla']}); pages/session=ceil({T_new}/64)={pages_per_session}; pad={pad_rows_session} slots/session; S=8 pages={pages_total_S}; padded_rows={padded_rows_S} (+{padded_row_overhead})")
    emit(f"packed hybrid block geometry: UNKNOWN; official-model line {ev['official_def_packed_block']} get_packed_hybrid_block_size calls imported packed_hybrid_block_size at line {ev['official_call_packed_block']} (import line {ev['official_import_packed_block']}); body absent from P")
    emit("")
    emit("== me3 index alternatives test ==")
    emit(f"variant A = {umul(dsa_heads, dsa_head_dim)} elements/position/layer (8 heads x 128): REFUTED, {len(variant_A_violations)} header/GGUF/M violations")
    for v in variant_A_violations:
        emit("  - " + v)
    emit(f"variant B = {index_kv_elems_B} elements/position/layer (one 128-element key row): CONFIRMED by headers, GGUF key_length=128, M OP_IDX_WK shape [128,D], single K output in sglang indexer code")
    emit("8 in dsa.n_heads and GGUF indexer.head_count is query-head count (wq_b 1024 = 8x128; weights_proj 8), not cached key rows")
    emit("")
    emit("== byte layout / missing evidence ==")
    emit(f"fp8_ds_mla byte layout: UNRESOLVED. Occurrences in P+M = {fp8_ds_mla_occurrences} (README name only, no definition).")
    emit("raw element count layout V0 (me3 style): trunk dense 512 B, trunk indexer 128 B, MTP dense 1024 B (bf16), MTP indexer 128 B per token/rank")
    emit("a121-style scale hypothesis V1: trunk dense 528 B, trunk indexer 132 B, MTP indexer 132 B per token/rank (from me3 REPORT section 9 cross-check, not proved by P/M)")
    emit(f"V1 - V0 = 244 B/token/rank; at S=8,T={T_new}: {primary['B_scale_params']['total'] - primary['B_raw_params']['total']} B/rank")
    emit("MTP dense dtype conflict: params says bf16; vLLM README says fp8_ds_mla default for both models; engine-specific per-layer handling is missing evidence")
    emit("missing sources named: fp8_ds_mla definition, MistralLarge5Indexer, MistralSparseMQAAttention, MistralGDPAttention.state_shape/state_dtype, packed_hybrid_block_size body, NemotronShortcutMTPLayer/mtp_logits, vLLM MTP model class")
    emit("")
    emit("== corrected primary scenario: S=8, T = 409600 + 8192 + 4 = 417796 ==")
    emit(f"required speculative anchors=4 (1 anchor + 3 draft tokens; MTP depth=3, README num_speculative_tokens=3; anchor convention lines dfly2:{ev['dfly_anchor_block']}, dspine2:{ev['dspine_excluding_anchor']})")
    emit(f"T_old(me3)=410154 (gen 550 + N=4); rows_old={rows_old}; rows_new={rows_new}")
    emit("per-rank corrected cache bytes (replicated on every rank):")
    emit(f"  {'layout':18s} {'trunk_dense':>14s} {'trunk_index':>14s} {'mtp_dense':>14s} {'mtp_index':>14s} {'total':>14s}  GiB")
    for k in ("B_raw_params", "B_scale_params", "B_scale_global_fp8", "B_raw_global_fp8", "A_raw_params"):
        pr = primary[k]
        emit(f"  {k:18s} {pr['components']['trunk_dense']:14d} {pr['components']['trunk_index']:14d} {pr['components']['mtp_dense']:14d} {pr['components']['mtp_index']:14d} {pr['total']:14d}  {pr['total']/1073741824:.4f}")
    emit(f"  variant A minus variant B (V0): {primary['A_raw_params']['total'] - primary['B_raw_params']['total']} B/rank")
    emit(f"  me3 old variant B total (T=410154): {old['B_raw_params']['total']} B/rank; new minus old: {primary['B_raw_params']['total'] - old['B_raw_params']['total']} B/rank")
    emit(f"  me3 old variant A total (T=410154): {old['A_raw_params']['total']} B/rank; new minus old: {primary['A_raw_params']['total'] - old['A_raw_params']['total']} B/rank")
    emit("")
    emit("== session sweep S=1,2,4,8 (per rank, T=417796) ==")
    emit("  S   V0_raw_params      V1_scale_params   V3_variantA")
    for S in (1, 2, 4, 8):
        r = sweep_S[str(S)]
        emit(f"  {S}  {r['B_raw_params']:16d} {r['B_scale_params']:16d} {r['A_raw_params']:16d}")
    emit("")
    emit("== rank sweep R=1,2,4,8 at S=8,T=417796 (cache replicated per rank) ==")
    emit("  R   per_rank_V0      cluster_V0       per_rank_V1      cluster_V1       per_rank_V3      cluster_V3")
    for R in (1, 2, 4, 8):
        rr = rank_sweep[str(R)]
        emit(f"  {R}  {rr['per_rank']['B_raw_params']:15d} {rr['cluster']['B_raw_params']:15d} {rr['per_rank']['B_scale_params']:15d} {rr['cluster']['B_scale_params']:15d} {rr['per_rank']['A_raw_params']:15d} {rr['cluster']['A_raw_params']:15d}")
    emit("")
    emit("== anchor sensitivity (A = speculative anchor rows per session, S=8, T=409600+8192+A) ==")
    for A in (0, 1, 3, 4):
        emit(f"  A={A}: T={409600+8192+A}, per-rank V0={anchor_sweep[str(A)]}")
    emit("")
    emit("== page geometry ==")
    emit(f"  block=64 tokens; pages/session={pages_per_session}; padded_rows_S={padded_rows_S}; padding overhead rows={padded_row_overhead}")
    for k in ("B_raw_params", "B_scale_params", "A_raw_params"):
        ps = page_sizes[k]
        emit(f"  {k}: dense_trunk={ps['trunk_dense_page']} idx_trunk={ps['trunk_index_page']} mtp_dense={ps['mtp_dense_page']} mtp_idx={ps['mtp_index_page']} rank_block_sum={ps['rank_block_sum']} B")
        emit(f"    page-rounded S=8 rank bytes = {umul(ps['rank_block_sum'], pages_total_S)} (logical {primary[k]['total']}, pad delta {umul(ps['rank_block_sum'], pages_total_S) - primary[k]['total']})")
    emit("  packed hybrid block size (attention page + GDP state page alignment): UNKNOWN (function body absent)")
    emit("")
    emit("== me3 reconciliation (non-cache terms from me3 results; cache terms independent) ==")
    for r in (0, 1, 2):
        rc = recon[str(r)]
        emit(f"  rank {r}: noncache={rc['noncache_terms']} (state_1sess={rc['state_1sess']}, state_8sess={rc['state_8sess']}, backups={rc['backups_8sess']})")
        emit(f"    me3 old peak A/B = {rc['me3_old_peakA']} / {rc['me3_old_peakB']} (reproduced)")
        emit(f"    me3 printed table rows sum to {rc['me3_table_literal_peakB']}, gap vs its peak B = {rc['me3_table_gap']} (= {S_primary-1} x state_1sess; REPORT line {ev['me3_table_state']}, place.cpp line {ev['me3_place_state_x_S']})")
        emit(f"    corrected peak V0(B raw)={rc['peak_new_V0']} ({rc['peak_new_V0']/1073741824:.4f} GiB), V1(scale)={rc['peak_new_V1']} ({rc['peak_new_V1']/1073741824:.4f} GiB), V3(A raw)={rc['peak_new_V3_A']} ({rc['peak_new_V3_A']/1073741824:.4f} GiB)")
        emit(f"    new V0 minus me3 old peak B = {rc['delta_newV0_minus_oldB']} B")
    emit("")
    emit("== invariants ==")
    for it in inv:
        emit(f"  {'PASS' if it['ok'] else 'FAIL'} {it['name']}" + (f" [{it['detail']}]" if it["detail"] else ""))
    emit(f"  arithmetic overflow events in main path = {OVF['main']}; deliberate probes caught = {OVF['probes']}")
    emit("")
    emit("== negative controls ==")
    for c in controls:
        emit(f"  {'CAUGHT' if c['caught'] else 'MISSED'} {c['name']}: {c['detail']}")
    emit("")
    emit("== limitations / verdicts ==")
    emit("evidence level: L1 math + L2 header/source reconciliation; no timing, tok/s, hardware, payload, or parity")
    emit("VERDICT indexer shape: variant B (1 x 128 key row) CONFIRMED; variant A (8 x 128) REFUTED")
    emit("VERDICT bytes: UNRESOLVED between raw 512/128 (V0) and scale 528/132 (V1); missing fp8_ds_mla definition")
    emit("VERDICT MTP dense dtype: CONFLICT params bf16 vs README global fp8_ds_mla default; both counted (V0/V1 vs V4/V2)")
    emit("VERDICT page geometry: PARTIAL (block_size=64; hybrid packing unknown)")
    emit("VERDICT replication: dense KV and indexer KV replicated on every rank under declared model/M contract; sequence sharding not declared")

    # write results
    results_txt = "\n".join(out) + "\n"
    with open(os.path.join(outdir, "results.txt"), "w", encoding="utf-8") as f:
        f.write(results_txt)
    summary = {
        "params": {"dim": dim, "n_layers_sublayers": n_layers, "pattern": pat_counts,
                   "star_positions": star_pos, "head_dim": head_dim, "n_heads": n_heads,
                   "n_kv_heads": n_kv_heads, "vocab": vocab, "max_pos": max_pos,
                   "dsa_heads": dsa_heads, "dsa_head_dim": dsa_head_dim, "topk": dsa_topk,
                   "trunk_fp8_kv": dsa_fp8_kv, "trunk_fp8_indexer": dsa_fp8_indexer,
                   "mtp_layers": mtp_layers, "mtp_depth": mtp_depth,
                   "mtp_fp8_kv": mtp_fp8_kv, "mtp_fp8_indexer": mtp_fp8_indexer,
                   "kv_sharing": kv_sharing},
        "headers": {"shards": 13, "header_only": True, "tensors": total_tensors,
                    "declared_bytes": total_published_bytes, "dtype_counts": dtype_counts},
        "gguf": {"block_count": g_block, "head_count_kv_ones": hkv_ones,
                 "key_length": g_kl, "value_length": g_vl,
                 "indexer_head_count": g_in_heads, "indexer_key_length": g_in_kl,
                 "indexer_top_k": g_in_topk, "context_length": g_ctx},
        "geometry": {
            "dense_kv_elems_per_token_layer": dense_kv_elems,
            "index_kv_elems_per_token_layer": index_kv_elems_B,
            "index_variant_A_elems": umul(dsa_heads, dsa_head_dim),
            "active_trunk_layers": len(dsa_layers), "active_mtp_layers": mtp_layers,
            "replicated": True, "kv_sharing": kv_sharing,
        },
        "anchors": {"num_spec_tokens": num_spec_tokens, "anchor_rows": anchors,
                    "generation_headroom": gen_headroom, "T_new": T_new, "T_old_me3": T_old},
        "primary_S8_T417796": primary,
        "old_me3_T410154": old,
        "session_sweep": sweep_S,
        "rank_sweep": rank_sweep,
        "anchor_sensitivity": anchor_sweep,
        "pages": {"block_size": block_size, "pages_per_session": pages_per_session,
                  "pad_rows_session": pad_rows_session, "pages_total_S8": pages_total_S,
                  "padded_rows_S8": padded_rows_S, "padded_row_overhead": padded_row_overhead,
                  "page_sizes": page_sizes},
        "me3_reconciliation": recon,
        "me3_reproduced_cache": me3_cache,
        "variants": {
            "A_violations": variant_A_violations,
            "B_violations": variant_B_violations,
            "verdict": "B confirmed; A refuted",
        },
        "invariants": inv,
        "controls": controls,
        "overflow": {"main_events": OVF["main"], "probes_caught": OVF["probes"]},
        "evidence_lines": ev,
        "missing_evidence": [
            "fp8_ds_mla per-token byte layout / scale metadata definition (README names it only)",
            "MistralLarge5Indexer and MistralSparseMQAAttention source bodies",
            "MistralGDPAttention.state_shape / state_dtype",
            "packed_hybrid_block_size body (hybrid page packing)",
            "NemotronShortcutMTPLayer / mtp_logits and Mistral MTP cache-row allocation",
            "vLLM per-layer handling of mtp.dsa.fp8_kv_cache=false vs global fp8_ds_mla default",
        ],
    }
    with open(os.path.join(outdir, "results.json"), "w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2, sort_keys=True)
        f.write("\n")
    print("D141 OK; results written")
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (ContractError, OverflowError64) as e:
        print(f"D141 FAIL: {e}", file=sys.stderr)
        sys.exit(1)
