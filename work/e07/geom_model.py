#!/usr/bin/env python3
"""Independent name -> (dtype, shape) model of the published checkpoint.

Written from the published config.json plus the documented storage layout, not from
the sharder. Used to reconstruct payload bytes without reading any weights.

Storage layout rules (documented, not inferred from the sharder):
  * routed experts are FP4 pairs stored as I8 at k/2 columns with F8_E8M0 scales at
    k/32 columns;
  * FP8 weights are F8_E4M3 with 32x32 ue8m0 scales (F8_E8M0);
  * everything else is BF16 except the F32 control vectors;
  * an attention projection is FP8 when its .scale tensor is published and BF16
    when it is not. The model never converts: it reports what the checkpoint has.
"""
from __future__ import annotations

import re

DTYPE_BYTES = {"BF16": 2, "F16": 2, "F32": 4, "F64": 8, "I8": 1,
               "F8_E4M3": 1, "F8_E8M0": 1, "I64": 8}

# Layout constants that the published config does not carry. They are part of the
# checkpoint's own storage contract and must be stated, not guessed silently.
HC_ROWS = 24          # rows of hc_attn_fn / hc_ffn_fn / hc_attn_base / hc_ffn_base
HC_SCALE_ROWS = 3     # rows of hc_attn_scale / hc_ffn_scale
ENGRAM_WEIGHT_BYTES = 256
ENGRAM_SCALE_BYTES = 8
ENGRAM_SLOT_PAD_BYTES = 8


class ModelError(RuntimeError):
    pass


def _prod(shape):
    n = 1
    for d in shape:
        n *= int(d)
    return n


def tensor_table(names, cfg):
    """Return {name: (dtype, shape)} for every name in the checkpoint index."""
    tc = cfg["text_config"]
    vc = cfg["vision_config"]
    hidden = tc["hidden_size"]
    vocab = tc["vocab_size"]
    heads = tc["num_attention_heads"]
    head_dim = tc["head_dim"]
    q_lora = tc["q_lora_rank"]
    o_lora = tc["o_lora_rank"]
    o_groups = tc["o_groups"]
    grp_rows = (heads // o_groups) * head_dim
    wkv_dim = tc["num_key_value_heads"] * head_dim
    inter = tc["moe_intermediate_size"]
    hc_mult = tc["hc_mult"]
    idx_heads = tc["index_n_heads"]
    idx_dim = tc["index_head_dim"]
    markov = tc["dspark_markov_rank"]
    vdim = vc["hidden_size"]
    vinter = vc["intermediate_size"]
    patch_dim = vc["patch_size"] * vc["patch_size"] * 3
    engram_rows = dict(zip(tc["engram_layer_ids"], tc["engram_num_embeddings"]))
    engram_n_cols = (tc["engram_max_ngram_size"] - 1) * tc["engram_n_heads"]
    engram_head_dim = tc["engram_head_dim"]
    engram_out = hidden * (hc_mult + 1)
    mtp_layers = tc["num_nextn_predict_layers"]
    name_set = set(names)
    out = {}

    def has_scale(name):
        return (name[:-len(".weight")] + ".scale") in name_set

    def attention(prefix, experts):
        def put(suffix, dtype, shape):
            out[prefix + suffix] = (dtype, tuple(shape))
        fp8 = lambda s: has_scale(prefix + "attn." + s + ".weight")
        for proj, shape in (("wq_a", (q_lora, hidden)),
                            ("wq_b", (heads * head_dim, q_lora)),
                            ("wkv", (wkv_dim, hidden)),
                            ("wo_a", (o_groups * o_lora, grp_rows)),
                            ("wo_b", (hidden, o_groups * o_lora))):
            w = prefix + "attn." + proj + ".weight"
            if w not in name_set:
                continue
            if fp8(proj):
                put("attn." + proj + ".weight", "F8_E4M3", shape)
                put("attn." + proj + ".scale", "F8_E8M0",
                    (shape[0] // 32, shape[1] // 32))
            else:
                put("attn." + proj + ".weight", "BF16", shape)
        put("attn.attn_sink", "F32", (heads,))
        put("attn.q_norm.weight", "BF16", (q_lora,))
        put("attn.kv_norm.weight", "BF16", (wkv_dim,))
        put("attn_norm.weight", "BF16", (hidden,))
        put("ffn_norm.weight", "BF16", (hidden,))
        put("ffn.gate.weight", "BF16", (experts, hidden))
        put("ffn.gate.bias", "F32", (experts,))
        put("ffn.gate.bias_vl", "F32", (experts,))
        put("hc_attn_base", "F32", (HC_ROWS,))
        put("hc_ffn_base", "F32", (HC_ROWS,))
        put("hc_attn_fn", "F32", (HC_ROWS, hc_mult * hidden))
        put("hc_ffn_fn", "F32", (HC_ROWS, hc_mult * hidden))
        put("hc_attn_scale", "F32", (HC_SCALE_ROWS,))
        put("hc_ffn_scale", "F32", (HC_SCALE_ROWS,))
        for which, shape in (("w1", (inter, hidden)), ("w3", (inter, hidden)),
                             ("w2", (hidden, inter))):
            put("ffn.shared_experts." + which + ".weight", "F8_E4M3", shape)
            put("ffn.shared_experts." + which + ".scale", "F8_E8M0",
                (shape[0] // 32, shape[1] // 32))
        for e in range(experts):
            for which in ("w1", "w2", "w3"):
                base = "ffn.experts.%d.%s" % (e, which)
                if which == "w2":
                    put(base + ".weight", "I8", (hidden, inter // 2))
                    put(base + ".scale", "F8_E8M0", (hidden, inter // 32))
                else:
                    put(base + ".weight", "I8", (inter, hidden // 2))
                    put(base + ".scale", "F8_E8M0", (inter, hidden // 32))

    def compressor_and_indexer(prefix):
        put = lambda s, d, sh: out.__setitem__(prefix + s, (d, tuple(sh)))
        if prefix + "attn.compressor.norm.weight" in name_set:
            put("attn.compressor.norm.weight", "BF16", (wkv_dim,))
        if prefix + "attn.compressor.wgate.weight" in name_set:
            put("attn.compressor.wgate.weight", "BF16", (wkv_dim, hidden))
        if prefix + "attn.compressor.wkv.weight" in name_set:
            put("attn.compressor.wkv.weight", "BF16", (wkv_dim, hidden))
        if prefix + "attn.indexer.k_norm.weight" in name_set:
            put("attn.indexer.k_norm.weight", "BF16", (idx_dim,))
        if prefix + "attn.indexer.weights_proj.weight" in name_set:
            put("attn.indexer.weights_proj.weight", "BF16", (idx_heads, hidden))
        if prefix + "attn.indexer.wk.weight" in name_set:
            put("attn.indexer.wk.weight", "BF16", (idx_dim, wkv_dim))
        if prefix + "attn.indexer.wq_b.weight" in name_set:
            put("attn.indexer.wq_b.weight", "F8_E4M3", (idx_heads * idx_dim, q_lora))
            put("attn.indexer.wq_b.scale", "F8_E8M0",
                (idx_heads * idx_dim // 32, q_lora // 32))

    built = set()

    def layer_once(prefix, experts):
        if prefix in built:
            return
        built.add(prefix)
        attention(prefix, experts)
        compressor_and_indexer(prefix)

    for name in names:
        if name in out:
            continue
        if name == "embed.weight" or name == "head.weight":
            out[name] = ("BF16", (vocab, hidden))
        elif name in ("norm.weight", "image_start", "image_end", "image_newline"):
            out[name] = ("BF16", (hidden,))
        elif name in ("aligner.w1.bias", "aligner.w2.bias"):
            out[name] = ("BF16", (hidden,))
        elif name == "aligner.w1.weight":
            out[name] = ("BF16", (hidden, vdim * 9))
        elif name == "aligner.w2.weight":
            out[name] = ("BF16", (hidden, hidden))
        elif name == "vision.norm.weight":
            out[name] = ("BF16", (vdim,))
        elif name == "vision.patch_embed.proj.weight":
            out[name] = ("BF16", (vdim, patch_dim))
        elif name == "vision.patch_embed.proj.bias":
            out[name] = ("BF16", (vdim,))
        elif name.startswith("vision.blocks."):
            m = re.match(r"^vision\.blocks\.(\d+)\.(.+)$", name)
            rest = m.group(2)
            table = {
                "attn.wqkv.weight": ("BF16", (3 * vdim, vdim)),
                "attn.wqkv.bias": ("BF16", (3 * vdim,)),
                "attn.wo.weight": ("BF16", (vdim, vdim)),
                "attn.wo.bias": ("BF16", (vdim,)),
                "mlp.w1.weight": ("BF16", (2 * vinter, vdim)),
                "mlp.w2.weight": ("BF16", (vdim, vinter)),
                "norm1.weight": ("BF16", (vdim,)),
                "norm2.weight": ("BF16", (vdim,)),
            }
            if rest not in table:
                raise ModelError("unmodelled vision tensor " + name)
            out[name] = table[rest]
        elif name.startswith("layers."):
            m = re.match(r"^layers\.(\d+)\.(.+)$", name)
            layer, rest = int(m.group(1)), m.group(2)
            prefix = "layers.%d." % layer
            if rest.startswith("engram."):
                if rest == "engram.embed.weight":
                    out[name] = ("F8_E4M3", (engram_rows[layer], ENGRAM_WEIGHT_BYTES))
                elif rest == "engram.embed.scale":
                    out[name] = ("F8_E8M0", (engram_rows[layer], ENGRAM_SCALE_BYTES))
                elif rest == "engram.wkv.weight":
                    out[name] = ("F8_E4M3", (engram_out, engram_n_cols * engram_head_dim))
                elif rest == "engram.wkv.scale":
                    out[name] = ("F8_E8M0",
                                 (engram_out // 32, engram_n_cols * (engram_head_dim // 32)))
                elif rest in ("engram.q_weight", "engram.k_weight"):
                    out[name] = ("BF16", (hc_mult, hidden))
                else:
                    raise ModelError("unmodelled engram tensor " + name)
            else:
                layer_once(prefix, tc["n_routed_experts"])
                if name not in out:
                    raise ModelError("unmodelled text tensor " + name)
        elif name.startswith("mtp."):
            m = re.match(r"^mtp\.(\d+)\.(.+)$", name)
            layer, rest = int(m.group(1)), m.group(2)
            prefix = "mtp.%d." % layer
            if rest in ("main_proj.weight", "main_proj.scale"):
                total_in = mtp_layers * hidden
                out[name] = (("F8_E4M3", (hidden, total_in)) if rest.endswith("weight")
                             else ("F8_E8M0", (hidden // 32, total_in // 32)))
            elif rest in ("main_norm.weight", "norm.weight"):
                out[name] = ("BF16", (hidden,))
            elif rest in ("markov_head.embed.weight", "markov_head.head.weight"):
                out[name] = ("BF16", (vocab, markov))
            elif rest == "confidence_head.proj.weight":
                out[name] = ("BF16", (1, hidden + markov))
            else:
                layer_once(prefix, tc["dspark_n_routed_experts"])
                if name not in out:
                    raise ModelError("unmodelled mtp tensor " + name)
        else:
            raise ModelError("unmodelled tensor " + name)
    out = {k: v for k, v in out.items() if k in name_set}
    missing = sorted(name_set - set(out))
    if missing:
        raise ModelError("names without a model entry: %s" % missing[:5])
    return out


def payload_bytes(table):
    total = 0
    for name, (dtype, shape) in table.items():
        total += _prod(shape) * DTYPE_BYTES[dtype]
    return total


def per_family_bytes(table):
    fam = {}
    for name, (dtype, shape) in table.items():
        if ".ffn.experts." in name:
            key = "routed_experts"
        elif ".engram.embed." in name:
            key = "engram_tables"
        elif name.startswith("vision.") or name.startswith("aligner.") or name in (
                "image_start", "image_end", "image_newline"):
            key = "vision"
        elif name.startswith("mtp."):
            key = "mtp"
        elif ".attn." in name:
            key = "text_attention"
        else:
            key = "text_other"
        fam[key] = fam.get(key, 0) + _prod(shape) * DTYPE_BYTES[dtype]
    return fam
