"""Track C — native Mistral (ML5 / NemoChonk Flash) checkpoint coverage.

The expected published-tensor table is *derived from the assigned source*
(cycle/e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.cpp, Loader::build_expected)
and is then reconciled against the supplied published headers.  No upstream code
is compiled or executed and no payload byte is read.
"""
from __future__ import annotations

import json
import os
import struct

# ---------------------------------------------------------------- source map
LOADER = "hm_ml5_loader.cpp"
HEADER = "hm_ml5_loader.h"

DT_BF16, DT_F32, DT_U8 = "BF16", "F32", "U8"
ITEMSIZE = {DT_BF16: 2, DT_F32: 4, DT_U8: 1}

OWN_REPLICATE, OWN_ROW, OWN_COL, OWN_EXPERT, OWN_UNUSED = (
    "replicate", "row_split", "col_split", "expert_split", "unused")

# Loader limits, each with the source line that defines it.
LIMITS = [
    ("max_header_bytes", 64 << 20, "kMaxHeaderBytes", "hm_ml5_loader.cpp:18"),
    ("max_expected_tensors", 8 << 20, "kMaxTensors", "hm_ml5_loader.cpp:19"),
    ("max_ranks", 8, "ranks must be 1..8", "hm_ml5_loader.cpp:983"),
    ("max_tensor_rank", 4, "rank exceeds the supported rank 4", "hm_ml5_loader.cpp:743"),
    ("dtypes", "BF16|F32|U8", "unsupported dtype", "hm_ml5_loader.cpp:750-753"),
    ("expert_dims_mod32", 0, "MXFP4 transport needs expert dims aligned to 32-element scale blocks",
     "hm_ml5_loader.cpp:229"),
    ("expert_dims_mod2", 0, "MXFP4 packing needs even expert dims", "hm_ml5_loader.cpp:231"),
    ("scale_cols_rule", "weight_cols/16", "scale columns are not weight columns / 16",
     "hm_ml5_loader.cpp:920"),
    ("header_only_fetch", "ST_ERR_STATE", "no payload was published for this shard",
     "hm_ml5_loader.cpp:1283"),
    ("gguf_rejected", "ST_ERR_NOT_SAFETENSORS", "GGUF container rejected; this loader reads Mistral safetensors only",
     "hm_ml5_loader.cpp:688-690"),
    ("vision_binding", "ST_ERR_VISION_UNSUPPORTED", "vision binding is not implemented in this increment",
     "hm_ml5_loader.cpp:890-892"),
]


class Exp:
    __slots__ = ("name", "op", "dtype", "shape", "own", "axis", "unit_kind",
                 "units", "unit_size", "heads", "hdim", "layer", "group",
                 "expert", "forbid_col", "pair")

    def __init__(self, name, op, dtype, shape, own, axis=0, unit_kind=0,
                 units=0, unit_size=0, heads=0, hdim=0, layer=None,
                 group=None, expert=None, forbid_col=False):
        self.name = name
        self.op = op
        self.dtype = dtype
        self.shape = tuple(shape)
        self.own = own
        self.axis = axis
        self.unit_kind = unit_kind
        self.units = units
        self.unit_size = unit_size
        self.heads = heads
        self.hdim = hdim
        self.layer = layer
        self.group = group
        self.expert = expert
        self.forbid_col = forbid_col
        self.pair = None

    def nbytes(self):
        n = 1
        for d in self.shape:
            n *= d
        return n * ITEMSIZE[self.dtype]


def build_expected(params, mtp_layers=None, mtp_as_trunk=False):
    """Derive the expected published table exactly as Loader::build_expected does.

    mtp_as_trunk=True is the deliberate negative control: the MTP block is
    emitted as if it were trunk sublayers, which the real loader would reject.
    """
    D = params["dim"]
    R = params["residual"]["wide_residual"]["num_residuals"]
    H = params["gdp"]["num_householder"]
    n_layers = params["n_layers"]
    pattern = params["hybrid_layer_pattern"]
    moe, dsa, gdp = params["moe"], params["dsa"], params["gdp"]
    vis = params["vision_encoder"]
    n_experts = moe["num_experts"]
    expert_hidden = moe["expert_hidden_dim"]
    expert_latent = moe["expert_latent_dim"]
    n_heads, head_dim, n_kv_heads = params["n_heads"], params["head_dim"], params["n_kv_heads"]
    dense_hidden = params["hidden_dim"]
    dsa_heads, dsa_head_dim = dsa["n_heads"], dsa["head_dim"]
    gq, gv, gqd, gvd = gdp["n_qk_heads"], gdp["n_v_heads"], gdp["qk_head_dim"], gdp["v_head_dim"]
    gck = gdp["conv_kernel_size"]
    if mtp_layers is None:
        mtp_layers = params["mtp"]["n_layers"]
    vl, vh, vi = vis["num_hidden_layers"], vis["hidden_size"], vis["intermediate_size"]
    vc, vp, vm = vis["num_channels"], vis["patch_size"], vis["spatial_merge_size"]

    out = []

    def expect(name, op, dt, shape, own, axis=0, unit_kind=0, units=0,
               unit_size=0, heads=0, hdim=0, layer=None, group=None,
               expert=None, forbid_col=False):
        e = Exp(name, op, dt, shape, own, axis, unit_kind, units, unit_size,
                heads, hdim, layer, group, expert, forbid_col)
        out.append(e)
        return e

    def glue(name, op, n, layer=None, group=None):
        expect(name, op, DT_BF16, (n,), OWN_REPLICATE, layer=layer, group=group)

    def vglue(name, op, n):
        expect(name, op, DT_BF16, (n,), OWN_UNUSED)

    def resid3(pre, layer, group):
        glue(pre + "reader.read_logit", "OP_RESID_READ_LOGIT", R, layer, group)
        glue(pre + "writer.write_logit", "OP_RESID_WRITE_LOGIT", R, layer, group)
        glue(pre + "writer.discount.retention_logit", "OP_RESID_RETENTION_LOGIT", R, layer, group)

    # ---- pattern groups (source: build_expected, "pattern groups") --------
    gs = []
    i = 0
    while i < n_layers:
        c = pattern[i]
        if c in "M*":
            m = 2 if (i + 1 < n_layers and pattern[i + 1] == "E") else 1
            gs.append((i, m))
            i += m
        elif c == "-":
            gs.append((i, 1))
            i += 1
        elif c == "E":
            raise ValueError("pattern position %d is 'E' with no preceding mixer sublayer" % i)
        else:
            raise ValueError("unexpected pattern char %r" % c)

    groups = []
    for gi, (p, members) in enumerate(gs):
        c = pattern[p]
        moe_here = members == 2
        groups.append(p)
        L = "layers.%d." % p

        if c in "M*":
            glue(L + "attention_norm.weight", "OP_ATTN_NORM", D, p, gi)
            resid3(L + "attention_connection.", p, gi)

        if c == "M":
            qk = gq * gqd
            vv = gv * gvd
            expect(L + "attention.wq.weight", "OP_GDP_WQ", DT_BF16, (qk, D), OWN_ROW, 1, 2,
                   gq, gqd, gq, gqd, p, gi)
            expect(L + "attention.wk.weight", "OP_GDP_WK", DT_BF16, (H * qk, D), OWN_ROW, 1, 2,
                   gq, H * gqd, gq, gqd, p, gi)
            expect(L + "attention.wv.weight", "OP_GDP_WV", DT_BF16, (H * vv, D), OWN_ROW, 1, 2,
                   gv, H * gvd, gv, gvd, p, gi)
            expect(L + "attention.wo.weight", "OP_GDP_WO", DT_BF16, (D, vv), OWN_COL, 2, 2,
                   gv, gvd, gv, gvd, p, gi)
            expect(L + "attention.wo_gate.weight", "OP_GDP_WO_GATE", DT_BF16, (vv, D), OWN_ROW, 1, 2,
                   gv, gvd, gv, gvd, p, gi)
            expect(L + "attention.w_beta.weight", "OP_GDP_W_BETA", DT_BF16, (H * gv, D), OWN_ROW, 1, 2,
                   gv, H, gv, 1, p, gi)
            expect(L + "attention.w_decay.weight", "OP_GDP_W_DECAY", DT_BF16, (gv, D), OWN_ROW, 1, 2,
                   gv, 1, gv, 1, p, gi)
            expect(L + "attention.q_conv1d.weight", "OP_GDP_Q_CONV", DT_BF16, (qk, gck), OWN_ROW, 1, 2,
                   gq, gqd, gq, gqd, p, gi)
            expect(L + "attention.k_conv1d.weight", "OP_GDP_K_CONV", DT_BF16, (H * qk, gck), OWN_ROW, 1, 2,
                   gq, H * gqd, gq, gqd, p, gi)
            expect(L + "attention.v_conv1d.weight", "OP_GDP_V_CONV", DT_BF16, (H * vv, gck), OWN_ROW, 1, 2,
                   gv, H * gvd, gv, gvd, p, gi)
            expect(L + "attention.o_norm.weight", "OP_GDP_O_NORM", DT_BF16, (vv,), OWN_ROW, 1, 2,
                   gv, gvd, gv, gvd, p, gi)
            expect(L + "attention.decay.A_log", "OP_GDP_A_LOG", DT_BF16, (gv,), OWN_ROW, 1, 2,
                   gv, 1, gv, 1, p, gi)
            expect(L + "attention.decay.dt_bias", "OP_GDP_DT_BIAS", DT_BF16, (gv,), OWN_ROW, 1, 2,
                   gv, 1, gv, 1, p, gi)
        elif c == "*":
            q = n_heads * head_dim
            kv = n_kv_heads * head_dim
            expect(L + "attention.wq.weight", "OP_MQA_WQ", DT_BF16, (q, D), OWN_ROW, 1, 2,
                   n_heads, head_dim, n_heads, head_dim, p, gi)
            expect(L + "attention.wk.weight", "OP_MQA_WK", DT_BF16, (kv, D), OWN_REPLICATE, layer=p, group=gi)
            expect(L + "attention.wv.weight", "OP_MQA_WV", DT_BF16, (kv, D), OWN_REPLICATE, layer=p, group=gi)
            expect(L + "attention.wo.weight", "OP_MQA_WO", DT_BF16, (D, q), OWN_COL, 2, 2,
                   n_heads, head_dim, n_heads, head_dim, p, gi)
            expect(L + "attention.indexer.wq_b.weight", "OP_IDX_WQ_B", DT_BF16,
                   (dsa_heads * dsa_head_dim, D), OWN_ROW, 1, 2,
                   dsa_heads, dsa_head_dim, dsa_heads, dsa_head_dim, p, gi)
            expect(L + "attention.indexer.wk.weight", "OP_IDX_WK", DT_BF16, (dsa_head_dim, D),
                   OWN_REPLICATE, layer=p, group=gi)
            expect(L + "attention.indexer.weights_proj.weight", "OP_IDX_WEIGHTS_PROJ", DT_BF16,
                   (dsa_heads, D), OWN_ROW, 1, 2, dsa_heads, 1, dsa_heads, 1, p, gi)
            glue(L + "attention.indexer.k_norm.weight", "OP_IDX_KNORM_W", dsa_head_dim, p, gi)
            glue(L + "attention.indexer.k_norm.bias", "OP_IDX_KNORM_B", dsa_head_dim, p, gi)
            glue(L + "attention.indexer.q_input_norm.weight", "OP_IDX_QNORM_W", D, p, gi)
            glue(L + "attention.indexer.q_input_norm.bias", "OP_IDX_QNORM_B", D, p, gi)

        if moe_here:
            glue(L + "ffn_norm.weight", "OP_FFN_NORM", D, p, gi)
            resid3(L + "ffn_connection.", p, gi)
            expect(L + "gate.weight", "OP_MOE_GATE", DT_BF16, (n_experts, D), OWN_REPLICATE, layer=p, group=gi)
            expect(L + "router_biases", "OP_MOE_ROUTER_BIAS", DT_F32, (n_experts,), OWN_REPLICATE, layer=p, group=gi)
            expect(L + "routed_expert_up_proj.weight", "OP_MOE_LATENT_UP", DT_BF16, (D, expert_latent),
                   OWN_ROW, 1, 1, D, 1, 0, 0, p, gi)
            expect(L + "routed_expert_down_proj.weight", "OP_MOE_LATENT_DOWN", DT_BF16, (expert_latent, D),
                   OWN_COL, 2, 1, D, 1, 0, 0, p, gi)
            glue(L + "routed_expert_norm.weight", "OP_MOE_LATENT_NORM", expert_latent, p, gi)
            glue(L + "shortcut_moe_pre_norm.weight", "OP_MOE_SHORTCUT_PRE_NORM", D, p, gi)
            glue(L + "shortcut_moe_reader.read_logit", "OP_MOE_SHORTCUT_READ_LOGIT", R, p, gi)
            expect(L + "shared_experts.w1.weight", "OP_SHARED_W1", DT_BF16, (expert_hidden, D),
                   OWN_ROW, 1, 1, expert_hidden, 1, 0, 0, p, gi)
            expect(L + "shared_experts.w2.weight", "OP_SHARED_W2", DT_BF16, (D, expert_hidden),
                   OWN_COL, 2, 1, expert_hidden, 1, 0, 0, p, gi)
            _experts(expect, L, n_experts, expert_hidden, expert_latent, p, gi)

        if c == "-":
            glue(L + "ffn_norm.weight", "OP_FFN_NORM", D, p, gi)
            resid3(L + "ffn_connection.", p, gi)
            expect(L + "ffn.ffn.w1.weight", "OP_DENSE_W1", DT_BF16, (dense_hidden, D),
                   OWN_ROW, 1, 1, dense_hidden, 1, 0, 0, p, gi)
            expect(L + "ffn.ffn.w2.weight", "OP_DENSE_W2", DT_BF16, (D, dense_hidden),
                   OWN_COL, 2, 1, dense_hidden, 1, 0, 0, p, gi)

    # ---- globals ----------------------------------------------------------
    expect("tok_embeddings.weight", "OP_EMBED", DT_BF16, (params["vocab_size"], D),
           OWN_ROW, 1, 1, params["vocab_size"], 1)
    expect("output.weight", "OP_LM_HEAD", DT_BF16, (params["vocab_size"], D),
           OWN_ROW, 1, 1, params["vocab_size"], 1)
    glue("norm.weight", "OP_FINAL_NORM", D)
    glue("wide_residual_readout.read_logit", "OP_RESID_READOUT", R)

    # ---- MTP --------------------------------------------------------------
    # Source contract: the MTP block carries no wide-residual glue and no
    # shortcut-MoE reader; a checkpoint that publishes them fails completeness.
    if mtp_layers > 0:
        glue("mtp_norm_e.weight", "OP_MTP_NORM_E", D)
        glue("mtp_norm_h.weight", "OP_MTP_NORM_H", D)
        glue("mtp_norm.weight", "OP_MTP_NORM", D)
        expect("mtp_linear.weight", "OP_MTP_EH_PROJ", DT_BF16, (D, 2 * D), OWN_ROW, 1, 1, D, 1)
        for m in range(mtp_layers):
            gi = len(groups) + m
            prefix = ("layers.%d." % (n_layers + m)) if mtp_as_trunk else ("mtp_layers.%d." % m)
            L = prefix
            glue(L + "attention_norm.weight", "OP_ATTN_NORM", D, None, gi)
            q = n_heads * head_dim
            kv = n_kv_heads * head_dim
            expect(L + "attention.wq.weight", "OP_MQA_WQ", DT_BF16, (q, D), OWN_ROW, 1, 2,
                   n_heads, head_dim, n_heads, head_dim, None, gi)
            expect(L + "attention.wk.weight", "OP_MQA_WK", DT_BF16, (kv, D), OWN_REPLICATE, group=gi)
            expect(L + "attention.wv.weight", "OP_MQA_WV", DT_BF16, (kv, D), OWN_REPLICATE, group=gi)
            expect(L + "attention.wo.weight", "OP_MQA_WO", DT_BF16, (D, q), OWN_COL, 2, 2,
                   n_heads, head_dim, n_heads, head_dim, None, gi)
            expect(L + "attention.indexer.wq_b.weight", "OP_IDX_WQ_B", DT_BF16,
                   (dsa_heads * dsa_head_dim, D), OWN_ROW, 1, 2,
                   dsa_heads, dsa_head_dim, dsa_heads, dsa_head_dim, None, gi)
            expect(L + "attention.indexer.wk.weight", "OP_IDX_WK", DT_BF16, (dsa_head_dim, D),
                   OWN_REPLICATE, group=gi)
            expect(L + "attention.indexer.weights_proj.weight", "OP_IDX_WEIGHTS_PROJ", DT_BF16,
                   (dsa_heads, D), OWN_ROW, 1, 2, dsa_heads, 1, dsa_heads, 1, None, gi)
            glue(L + "attention.indexer.k_norm.weight", "OP_IDX_KNORM_W", dsa_head_dim, None, gi)
            glue(L + "attention.indexer.k_norm.bias", "OP_IDX_KNORM_B", dsa_head_dim, None, gi)
            glue(L + "attention.indexer.q_input_norm.weight", "OP_IDX_QNORM_W", D, None, gi)
            glue(L + "attention.indexer.q_input_norm.bias", "OP_IDX_QNORM_B", D, None, gi)
            glue(L + "ffn_norm.weight", "OP_FFN_NORM", D, None, gi)
            expect(L + "gate.weight", "OP_MOE_GATE", DT_BF16, (n_experts, D), OWN_REPLICATE, group=gi)
            expect(L + "router_biases", "OP_MOE_ROUTER_BIAS", DT_F32, (n_experts,), OWN_REPLICATE, group=gi)
            expect(L + "routed_expert_up_proj.weight", "OP_MOE_LATENT_UP", DT_BF16, (D, expert_latent),
                   OWN_ROW, 1, 1, D, 1, 0, 0, None, gi)
            expect(L + "routed_expert_down_proj.weight", "OP_MOE_LATENT_DOWN", DT_BF16, (expert_latent, D),
                   OWN_COL, 2, 1, D, 1, 0, 0, None, gi)
            glue(L + "routed_expert_norm.weight", "OP_MOE_LATENT_NORM", expert_latent, None, gi)
            expect(L + "shared_experts.w1.weight", "OP_SHARED_W1", DT_BF16, (expert_hidden, D),
                   OWN_ROW, 1, 1, expert_hidden, 1, 0, 0, None, gi)
            expect(L + "shared_experts.w2.weight", "OP_SHARED_W2", DT_BF16, (D, expert_hidden),
                   OWN_COL, 2, 1, expert_hidden, 1, 0, 0, None, gi)
            _experts(expect, L, n_experts, expert_hidden, expert_latent, None, gi)

    # ---- vision (published, declared UNUSED by this increment) -------------
    vglue("vision_encoder.ln_pre.weight", "OP_VISION_LN_PRE", vh)
    expect("vision_encoder.patch_conv.weight", "OP_VISION_PATCH_CONV", DT_BF16,
           (vh, vc, vp, vp), OWN_UNUSED)
    for v in range(vl):
        L = "vision_encoder.transformer.layers.%d." % v
        for nm, op in (("attention.wq.weight", "OP_VISION_ATTN_WQ"),
                       ("attention.wk.weight", "OP_VISION_ATTN_WK"),
                       ("attention.wv.weight", "OP_VISION_ATTN_WV"),
                       ("attention.wo.weight", "OP_VISION_ATTN_WO")):
            expect(L + nm, op, DT_BF16, (vh, vh), OWN_UNUSED)
        vglue(L + "attention_norm.weight", "OP_VISION_ATTN_NORM", vh)
        expect(L + "feed_forward.w1.weight", "OP_VISION_FFN_W1", DT_BF16, (vi, vh), OWN_UNUSED)
        expect(L + "feed_forward.w3.weight", "OP_VISION_FFN_W3", DT_BF16, (vi, vh), OWN_UNUSED)
        expect(L + "feed_forward.w2.weight", "OP_VISION_FFN_W2", DT_BF16, (vh, vi), OWN_UNUSED)
        vglue(L + "ffn_norm.weight", "OP_VISION_FFN_NORM", vh)
    expect("patch_merger.merging_layer.weight", "OP_VISION_PATCH_MERGER", DT_BF16,
           (vh, vh * vm * vm), OWN_UNUSED)
    vglue("pre_mm_projector_norm.weight", "OP_VISION_PRE_NORM", vh)
    expect("vision_language_adapter.w_in.weight", "OP_VISION_ADAPTER_IN", DT_BF16, (D, vh), OWN_UNUSED)
    expect("vision_language_adapter.w_out.weight", "OP_VISION_ADAPTER_OUT", DT_BF16, (D, D), OWN_UNUSED)

    return out, groups


def _experts(expect, L, n_experts, expert_hidden, expert_latent, layer, group):
    w1c, w1s = expert_latent // 2, expert_latent // 32
    w2c, w2s = expert_hidden // 2, expert_hidden // 32
    for e in range(n_experts):
        E = L + "experts.%d." % e
        id1 = expect(E + "w1.weight", "OP_EXPERT_W1", DT_U8, (expert_hidden, w1c),
                     OWN_EXPERT, 0, 3, n_experts, 1, 0, 0, layer, group, e, True)
        id1s = expect(E + "w1.weight_scale", "OP_EXPERT_W1_SCALE", DT_U8, (expert_hidden, w1s),
                      OWN_EXPERT, 0, 3, n_experts, 1, 0, 0, layer, group, e, True)
        id2 = expect(E + "w2.weight", "OP_EXPERT_W2", DT_U8, (expert_latent, w2c),
                     OWN_EXPERT, 0, 3, n_experts, 1, 0, 0, layer, group, e, True)
        id2s = expect(E + "w2.weight_scale", "OP_EXPERT_W2_SCALE", DT_U8, (expert_latent, w2s),
                      OWN_EXPERT, 0, 3, n_experts, 1, 0, 0, layer, group, e, True)
        id1.pair, id1s.pair, id2.pair, id2s.pair = id1s, id1, id2s, id2


# ------------------------------------------------------------------ parsing
def parse_capture(path):
    """Parse one safetensors header capture.  Reads the 8-byte length and the
    header JSON only; payload bytes are never touched."""
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        pre = fh.read(8)
        if len(pre) < 8:
            return {"path": path, "error": "shorter than the 8-byte header length"}
        if pre[:4] == b"GGUF":
            return {"path": path, "error": "GGUF container rejected by this loader"}
        hlen = struct.unpack("<Q", pre)[0]
        if hlen == 0 or hlen > (64 << 20):
            return {"path": path, "error": "implausible header length %d" % hlen}
        base = 8 + hlen
        if base > size:
            return {"path": path, "error": "declared header does not fit the file"}
        blob = fh.read(hlen)
        head = json.loads(blob.decode("utf-8"))
    tensors = {}
    ranges = []
    err = None
    for key, info in head.items():
        if key == "__metadata__":
            continue
        dt = info["dtype"]
        shape = tuple(info["shape"])
        lo, hi = info["data_offsets"]
        tensors[key] = (dt, shape, lo, hi)
        ranges.append((lo, hi, key))
        if dt not in ITEMSIZE:
            err = err or ("unsupported dtype %r on %s" % (dt, key))
        if len(shape) > 4:
            err = err or ("rank %d exceeds the supported rank 4: %s" % (len(shape), key))
        n = 1
        for d in shape:
            n *= d
        if hi - lo != n * ITEMSIZE.get(dt, 0):
            err = err or ("declared range %d != shape bytes on %s" % (hi - lo, key))
        if (base + lo) % ITEMSIZE.get(dt, 1) != 0:
            err = err or ("absolute offset not itemsize aligned: %s" % key)
    ranges.sort()
    max_hi = 0
    for lo, hi, key in ranges:
        if max_hi and lo < max_hi:
            err = err or ("overlapping published ranges at %s" % key)
            break
        max_hi = max(max_hi, hi)
    data_len = max_hi
    header_only = not (size > base)
    return {
        "path": path,
        "file_size": size,
        "header_len": hlen,
        "data_base": base,
        "data_len": data_len,
        "header_only": header_only,
        "payload_bytes_present": 0 if header_only else size - base,
        "tensors": tensors,
        "error": err,
    }


def parse_blob(blob):
    """In-memory variant used by the synthetic header-only control."""
    size = len(blob)
    hlen = struct.unpack("<Q", blob[:8])[0]
    base = 8 + hlen
    head = json.loads(blob[8:base].decode("utf-8"))
    tensors = {}
    max_hi = 0
    for key, info in head.items():
        if key == "__metadata__":
            continue
        lo, hi = info["data_offsets"]
        tensors[key] = (info["dtype"], tuple(info["shape"]), lo, hi)
        max_hi = max(max_hi, hi)
    return {
        "file_size": size, "header_len": hlen, "data_base": base, "data_len": max_hi,
        "header_only": not (size > base), "tensors": tensors,
        "payload_short": (base + max_hi) > size,
    }
