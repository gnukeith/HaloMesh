#!/usr/bin/env python3
"""Streaming weight / state / traffic accounting for the Mistral 5 Flash checkpoint.

Reads only safetensors *headers* (never weight data), params.json and the
consolidated index.  Integer arithmetic only; every byte total is exact.
Usage: python3 ml5_account.py <public_dir> [--json out.json]
"""
import json
import os
import re
import struct
import sys
from collections import Counter, defaultdict

ITEMSIZE = {"BF16": 2, "F32": 4, "U8": 1, "F16": 2, "F8_E4M3": 1, "I8": 1}
EXPERT_W = re.compile(r"^(?:mtp_)?layers\.\d+\.experts\.\d+\.w\d\.weight$")
EXPERT_S = re.compile(r"^(?:mtp_)?layers\.\d+\.experts\.\d+\.w\d\.weight_scale$")
GROUP = re.compile(r"^(layers\.\d+|mtp_layers\.\d+)\.")
SHARDNUM = re.compile(r"consolidated-(\d+)")


def read_header(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        hdr = json.loads(fh.read(n))
    hdr.pop("__metadata__", None)
    return hdr


def iter_shards(public, index_names):
    """Yield (real shard filename, header path).  The supplied header blobs are
    named consolidated-000NN-header.bin; the index names them
    consolidated-000NN-of-00013.safetensors, so match on the shard number."""
    by_num = {SHARDNUM.search(n).group(1): n for n in index_names}
    d = os.path.join(public, "flash")
    for fn in sorted(os.listdir(d)):
        if fn.endswith("-header.bin"):
            num = SHARDNUM.search(fn).group(1)
            yield by_num[num], os.path.join(d, fn)


def sublayer_blocks(pattern):
    """Sublayer index -> block index.

    A block is one mixer sublayer ('M' GDP or '*' sparse MQA) plus, when the
    next sublayer is an FFN ('E' MoE or '-' dense), that FFN sublayer.
    Data-driven: the 36 'E' sublayers own no tensors; their MoE tensors are
    stored under the preceding mixer's index.
    """
    blocks, cur = [], -1
    for ch in pattern:
        if ch in "M*":
            cur += 1
        elif ch not in "E-":
            raise ValueError(f"unknown pattern char {ch!r}")
        blocks.append(cur)
    return blocks


def role_of(name, kind):
    if name == "tok_embeddings.weight":
        return "embed"
    if name == "output.weight":
        return "head"
    if name == "norm.weight":
        return "final_norm"
    if name == "wide_residual_readout.read_logit":
        return "readout"
    if name.startswith(("vision_encoder.", "patch_merger.", "pre_mm_projector_norm.",
                        "vision_language_adapter.")):
        return "vision"
    if name.startswith("mtp_") and not name.startswith("mtp_layers."):
        return "mtp_top"
    parts = name.split(".", 2)
    if len(parts) < 3 or parts[0] not in ("layers", "mtp_layers"):
        return "unclassified"
    tail = parts[2]
    if EXPERT_W.match(name):
        return "routed_expert_weight"
    if EXPERT_S.match(name):
        return "routed_expert_scale"
    if "indexer." in tail:
        return "indexer"
    if tail in ("attention_norm.weight", "ffn_norm.weight",
                "shortcut_moe_pre_norm.weight"):
        return "norm"
    if "connection." in tail or tail == "shortcut_moe_reader.read_logit":
        return "connection_logit"
    if tail in ("gate.weight", "router_biases"):
        return "router"
    if tail.startswith("routed_expert_"):
        return "latent_proj"
    if tail.startswith("shared_experts."):
        return "shared_expert"
    if tail.startswith("ffn.ffn."):
        return "dense_ffn"
    if tail.startswith("attention."):
        return "gdp_mixer" if kind == "M" else "mqa_mixer"
    return "unclassified"


def split_aligned(n, align):
    if n % align:
        return None
    b, rem = divmod(n // align, 3)
    return [(b + (1 if r < rem else 0)) * align for r in range(3)]


def split_any(n):
    b, rem = divmod(n, 3)
    return [b + (1 if r < rem else 0) for r in range(3)]


class Plan:
    """TP=3 with uneven, 32-aligned splits where scales exist.  The replicated
    set follows the reference implementation (ReplicatedLinear / GateLinear /
    RMSNorm / indexer), plus wk/wv which cannot split with n_kv_heads == 1."""

    REPLICATED = {"norm", "final_norm", "readout", "connection_logit", "router",
                  "latent_proj", "indexer"}

    def __init__(self, cfg):
        self.cfg = cfg
        self.inter = cfg["moe"]["expert_hidden_dim"]
        self.latent = cfg["moe"]["expert_latent_dim"]
        self.head_split_gdp = split_any(cfg["gdp"]["n_qk_heads"])
        self.head_split_mqa = split_any(cfg["n_heads"])

    def local(self, role, shape, name, dtype):
        """-> ([bytes per rank], note)."""
        it = ITEMSIZE[dtype]
        rows, cols = (list(shape) + [1, 1])[:2]
        elems = 1
        for s in shape:
            elems *= s
        if role in self.REPLICATED:
            return [elems * it] * 3, "replicated"
        if role in ("routed_expert_weight", "routed_expert_scale"):
            # w1 is [inter, latent/2] packed and shards on inter rows; w2 is
            # [latent, inter/2] packed and shards on inter columns.  The scale
            # tensors already carry the /32 in their column count, so the same
            # split applies with no extra divisor.
            parts = split_aligned(self.inter, 32)
            if rows == self.inter:
                return [p * cols * it for p in parts], "row(inter)"
            if rows == self.latent:
                return [rows * cols * p // self.inter * it for p in parts], "col(inter)"
            return None, "unplanned"
        g = self.cfg["gdp"]
        vh, kh, vdim, kdim, n = (g["n_v_heads"], g["n_qk_heads"], g["v_head_dim"],
                                 g["qk_head_dim"], g["num_householder"])
        if role == "gdp_mixer":
            # (heads per householder slot, slots, elements per head).  Every
            # tensor of a layer must use the same per-slot head split, or heads
            # would be mixed across slots.
            leaf = name.split(".")[-2] if name.endswith(".weight") else name.split(".")[-1]
            table = {"wq": (kh, 1, kdim), "wk": (kh, n, kdim), "wv": (vh, n, vdim),
                     "w_beta": (vh, n, 1), "w_decay": (vh, 1, 1),
                     "wo_gate": (vh, 1, vdim), "wo": (vh, 1, vdim),
                     "o_norm": (vh, 1, vdim), "A_log": (vh, 1, 1),
                     "dt_bias": (vh, 1, 1), "q_conv1d": (kh, 1, kdim),
                     "k_conv1d": (kh, n, kdim), "v_conv1d": (vh, n, vdim)}
            if leaf not in table:
                return None, "unplanned"
            heads, slots, per = table[leaf]
            if split_any(heads) != self.head_split_gdp:
                return None, "inconsistent-head-split"
            parts = [slots * h * per for h in self.head_split_gdp]
            if leaf == "wo":
                return [rows * p * it for p in parts], "col(head)"
            return [p * cols * it for p in parts], "row(head)"
        if role == "mqa_mixer":
            leaf = name.split(".")[-2]
            if leaf in ("wk", "wv"):
                return [elems * it] * 3, "replicated(n_kv_heads=1)"
            if leaf not in ("wq", "wo"):
                return None, "unplanned"
            parts = [h * self.cfg["head_dim"] for h in self.head_split_mqa]
            if leaf == "wo":
                return [rows * p * it for p in parts], "col(head)"
            return [p * cols * it for p in parts], "row(head)"
        if role in ("shared_expert", "dense_ffn"):
            if "w1" in name:
                parts = split_aligned(rows, 32) or split_any(rows)
                return [p * cols * it for p in parts], "row"
            parts = split_aligned(cols, 32) or split_any(cols)
            return [rows * p * it for p in parts], "col"
        if role in ("embed", "head"):
            return [p * cols * it for p in split_any(rows)], "row(vocab)"
        if role in ("vision", "mtp_top"):
            return [p * it for p in split_any(elems)], "flat"
        return None, "unplanned"


def main():
    public = sys.argv[1]
    out_json = sys.argv[sys.argv.index("--json") + 1] if "--json" in sys.argv else None
    cfg = json.load(open(os.path.join(public, "params.json")))
    idx = json.load(open(os.path.join(public, "consolidated.safetensors.index.json")))
    wmap, declared = idx["weight_map"], idx["metadata"]["total_size"]
    pattern = cfg["hybrid_layer_pattern"]
    blocks = sublayer_blocks(pattern)
    sub_kind = {f"layers.{i}.": ch for i, ch in enumerate(pattern)}
    sub_kind["mtp_layers.0."] = "*"

    roles = defaultdict(lambda: {"tensors": 0, "bytes": 0, "weight_params": 0,
                                 "scale_elems": 0})
    rank_role = defaultdict(lambda: [0, 0, 0])
    dtype_bytes, shard_bytes = Counter(), Counter()
    group_bytes, group_params, per_block = Counter(), Counter(), Counter()
    seen, shard_ok, expert_shapes, scale_shapes = {}, {}, Counter(), Counter()
    plan, notes, unplanned = Plan(cfg), Counter(), []
    rank_repl = [0, 0, 0]
    trunk_exec_bytes, mtp_exec_bytes = Counter(), Counter()
    rank_trunk_exec, rank_mtp_exec = [0, 0, 0], [0, 0, 0]
    EXEC = {"gdp_mixer", "mqa_mixer", "indexer", "norm", "final_norm", "readout",
            "connection_logit", "router", "latent_proj", "shared_expert", "dense_ffn"}

    for shard, path in iter_shards(public, set(wmap.values())):
        hdr = read_header(path)
        prev, ok = 0, True
        for name in sorted(hdr, key=lambda k: hdr[k]["data_offsets"][0]):
            t = hdr[name]
            o0, o1 = t["data_offsets"]
            shape, dt = t["shape"], t["dtype"]
            nbytes, elems = o1 - o0, 1
            for s in shape:
                elems *= s
            ok &= (nbytes == elems * ITEMSIZE[dt]) and (o0 == prev)
            prev = o1
            seen[name] = shard
            dtype_bytes[dt] += nbytes
            shard_bytes[shard] += nbytes
            pre = next((p for p in sub_kind if name.startswith(p)), None)
            role = role_of(name, sub_kind.get(pre, "?"))
            r = roles[role]
            r["tensors"] += 1
            r["bytes"] += nbytes
            if role == "routed_expert_scale":
                r["scale_elems"] += elems
            else:
                r["weight_params"] += elems * (2 if role == "routed_expert_weight" else 1)
            if role == "routed_expert_weight":
                expert_shapes[tuple(shape)] += 1
            if role == "routed_expert_scale":
                scale_shapes[tuple(shape)] += 1
            if role in EXEC:
                if name.startswith("layers."):
                    trunk_exec_bytes[role] += nbytes
                else:
                    mtp_exec_bytes[role] += nbytes
            m = GROUP.match(name)
            if m:
                group_bytes[m.group(1)] += nbytes
                group_params[m.group(1)] += elems * (
                    2 if role == "routed_expert_weight" else 1) \
                    if role != "routed_expert_scale" else 0
                if m.group(1).startswith("layers."):
                    per_block[blocks[int(m.group(1).split(".")[1])]] += nbytes
            loc, note = plan.local(role, shape, name, dt)
            notes[note] += 1
            if loc is None:
                unplanned.append(name)
                continue
            for i in range(3):
                rank_role[role][i] += loc[i]
                if note.startswith("replicated"):
                    rank_repl[i] += loc[i]
                if role in EXEC:
                    if name.startswith("layers."):
                        rank_trunk_exec[i] += loc[i]
                    else:
                        rank_mtp_exec[i] += loc[i]
        shard_ok[shard] = ok

    total_bytes = sum(dtype_bytes.values())
    weight_params = sum(v["weight_params"] for v in roles.values())
    scale_elems = sum(v["scale_elems"] for v in roles.values())
    rank_static = [sum(rank_role[k][i] for k in rank_role) for i in range(3)]
    groups = sorted(group_bytes, key=lambda s: (s.startswith("mtp"), int(s.split(".")[1])))
    trunk_groups = [g for g in groups if g.startswith("layers.")]
    gblocks = Counter(blocks[int(g.split(".")[1])] for g in trunk_groups)
    per_expert = 11_698_176  # asserted below
    nexp, topk = cfg["moe"]["num_experts"], cfg["moe"]["num_experts_per_tok"]
    moe_layers = sum(1 for c in pattern if c == "E")

    inv = []

    def check(label, cond, detail=""):
        inv.append({"check": label, "pass": bool(cond), "detail": detail})

    check("sum(tensor bytes) == index metadata.total_size",
          total_bytes == declared, f"{total_bytes} vs {declared}")
    check("every header tensor is in the index with the same shard",
          all(wmap.get(k) == v for k, v in seen.items()), f"{len(seen)} tensors")
    check("index has no tensor absent from the headers", set(wmap) == set(seen))
    check("per-shard data ranges contiguous, non-overlapping, size-exact",
          all(shard_ok.values()), str([k for k, v in shard_ok.items() if not v]))
    check("no qscale_weight tensor anywhere (trunk is BF16, not MXFP8)",
          not any("qscale" in k for k in seen))
    check("packed expert shapes are exactly half the logical shapes",
          set(expert_shapes) == {(7168, 768), (1536, 3584)}, str(dict(expert_shapes)))
    check("expert scale width is logical_cols/32",
          set(scale_shapes) == {(7168, 48), (1536, 224)}, str(dict(scale_shapes)))
    check("trunk routed experts = 36 layers x 512 experts x 2 matrices",
          sum(1 for k in seen if EXPERT_W.match(k) and k.startswith("layers."))
          == moe_layers * nexp * 2)
    check("MTP routed experts = 1 x 512 x 2",
          sum(1 for k in seen if k.startswith("mtp_layers.0.experts.")
              and k.endswith(".weight")) == nexp * 2)
    check("router_biases F32, 36 trunk + 1 MTP",
          sum(1 for k in seen if k.endswith("router_biases")) == 37)
    check("56 trunk checkpoint groups collapse to 52 blocks",
          len(trunk_groups) == 56 and len(gblocks) == 52,
          f"groups {len(trunk_groups)} blocks {len(gblocks)}")
    check("exactly 4 blocks receive 2 groups (mixer + dense FFN)",
          sum(1 for v in gblocks.values() if v == 2) == 4)
    check("executed sublayers == 92", len(pattern) == 92)
    check("pattern counts M40 E36 *12 -4",
          Counter(pattern) == Counter({"M": 40, "E": 36, "*": 12, "-": 4}))
    check("every tensor classified", not roles["unclassified"]["tensors"])
    check("every tensor has a 3-rank placement", not unplanned, str(unplanned[:4]))
    check("per-rank static bytes == total + 2 x replicated (replication is 3x)",
          sum(rank_static) == total_bytes + 2 * sum(rank_repl) // 3,
          f"{sum(rank_static)} vs {total_bytes + 2 * sum(rank_repl) // 3}")
    check("one expert is w1+w2+2 scales = 11,698,176 bytes",
          (roles["routed_expert_weight"]["bytes"]
           + roles["routed_expert_scale"]["bytes"]) // (moe_layers + 1) // nexp
          == per_expert)
    check("GDP head split is identical for every GDP tensor",
          "inconsistent-head-split" not in notes)

    # ------------------------------------------------- per-step traffic
    executed_roles = ("gdp_mixer", "mqa_mixer", "indexer", "norm", "final_norm",
                      "readout", "connection_logit", "router", "latent_proj",
                      "shared_expert", "dense_ffn")
    # roles[] mixes the trunk and the MTP draft block, so split them by group.
    trunk = sum(trunk_exec_bytes.values())
    mtp_nonexpert_bytes = sum(mtp_exec_bytes.values())
    per_expert_rank = [0, 0, 0]
    for shape in expert_shapes:
        loc, _ = plan.local("routed_expert_weight", list(shape), "x.w1.weight", "U8")
        for i in range(3):
            per_expert_rank[i] += loc[i]
    for shape in scale_shapes:
        loc, _ = plan.local("routed_expert_scale", list(shape), "x.w1.weight_scale", "U8")
        for i in range(3):
            per_expert_rank[i] += loc[i]

    def union(b):
        """Expected distinct experts per layer under uniform independent
        top-k routing.  Real routing is biased, so this is a model, not a
        measurement; the deterministic bounds are reported alongside."""
        return nexp * (1 - (1 - topk / nexp) ** b)

    batches = (1, 2, 4, 8, 16, 32, 64, 128, 256)
    trunk_rank = [rank_trunk_exec[i] for i in range(3)]
    head_rank = rank_role["head"]
    mtp_trunk = mtp_nonexpert_bytes + roles["mtp_top"]["bytes"]
    step = {
        "trunk_bytes_read_once_per_step": trunk,
        "head_bytes_per_logits_pass": roles["head"]["bytes"],
        "embed_bytes_per_token": cfg["dim"] * 2,
        "per_expert_bytes": per_expert,
        "per_expert_bytes_per_rank": per_expert_rank,
        "mtp_block_bytes_incl_512_experts": group_bytes["mtp_layers.0"],
        "mtp_trunk_plus_top_bytes": mtp_trunk,
        "mtp_depth": cfg["mtp"]["depth"],
        "mtp_bytes_per_draft_step_fixed": mtp_trunk + roles["head"]["bytes"],
        "vision_bytes_not_in_decode_path": roles["vision"]["bytes"],
        "expert_bytes_per_token_no_sharing": topk * moe_layers * per_expert,
        "union_experts_per_layer_expected": {str(b): round(union(b), 2) for b in batches},
        "union_experts_per_layer_bounds": {
            str(b): [topk, min(nexp, topk * b)] for b in batches},
        "cluster_bytes_per_step_expected": {
            str(b): round(trunk + roles["head"]["bytes"]
                          + union(b) * moe_layers * per_expert) for b in batches},
        "cluster_bytes_per_step_bounds": {
            str(b): [trunk + roles["head"]["bytes"] + topk * moe_layers * per_expert,
                     trunk + roles["head"]["bytes"]
                     + min(nexp, topk * b) * moe_layers * per_expert] for b in batches},
        "per_rank_bytes_per_step_expected": {
            str(b): [round(trunk_rank[i] + head_rank[i]
                           + union(b) * moe_layers * per_expert_rank[i])
                     for i in range(3)] for b in batches},
        "bytes_per_token_at_batch": {
            str(b): round((trunk + roles["head"]["bytes"]
                           + union(b) * moe_layers * per_expert) / b) for b in batches},
    }

    # ------------------------------------------------------------- KV/state
    T = 409600
    mqa_layers = sum(1 for c in pattern if c == "*")
    kvd = cfg["head_dim"] * 2
    kv = {"tokens": T, "mqa_layers": mqa_layers,
          "kv_bytes_per_token_fp8": mqa_layers * kvd,
          "kv_bytes_per_token_bf16": mqa_layers * kvd * 2,
          "indexer_bytes_per_token_fp8": mqa_layers * cfg["dsa"]["head_dim"],
          "mtp_kv_bytes_per_token_bf16": kvd * 2,
          "mtp_indexer_bytes_per_token_fp8": cfg["mtp"]["dsa"]["head_dim"]}
    kv["per_session_fp8"] = T * (kv["kv_bytes_per_token_fp8"]
                                 + kv["indexer_bytes_per_token_fp8"])
    kv["per_session_bf16"] = T * (kv["kv_bytes_per_token_bf16"]
                                  + kv["indexer_bytes_per_token_fp8"])
    kv["per_session_fp8_plus_mtp"] = kv["per_session_fp8"] + T * (
        kv["mtp_kv_bytes_per_token_bf16"] + kv["mtp_indexer_bytes_per_token_fp8"])
    g = cfg["gdp"]
    conv_dim = (g["num_householder"] * g["n_v_heads"] * g["v_head_dim"]
                + (g["num_householder"] + 1) * g["n_qk_heads"] * g["qk_head_dim"])
    gdp_layers = sum(1 for c in pattern if c == "M")
    rec = gdp_layers * (g["n_v_heads"] * g["v_head_dim"] * g["qk_head_dim"]
                        + (g["conv_kernel_size"] - 1) * conv_dim)
    state = {"gdp_layers": gdp_layers, "conv_dim": conv_dim,
             "elements_per_seq": rec, "bytes_per_seq_bf16": rec * 2,
             "bytes_per_seq_fp32": rec * 4,
             "note": "state_shape/state_dtype are in gdp.py, not in my inputs"}
    sessions = {}
    for s in (1, 2, 4, 8):
        sessions[str(s)] = {
            "kv_fp8": s * kv["per_session_fp8"],
            "kv_fp8_plus_mtp": s * kv["per_session_fp8_plus_mtp"],
            "kv_bf16": s * kv["per_session_bf16"],
            "recurrent_bf16": s * state["bytes_per_seq_bf16"],
            "recurrent_fp32": s * state["bytes_per_seq_fp32"],
            "weights_rank0_plus_kv_fp8": rank_static[0] + s * kv["per_session_fp8"],
            "weights_rank0_plus_kv_fp8_plus_mtp":
                rank_static[0] + s * kv["per_session_fp8_plus_mtp"],
        }
    scratch = {
        "topk_indices_buffer_8192tok": 8192 * cfg["dsa"]["topk"] * 4,
        "wide_residual_bytes_per_token":
            cfg["dim"] * cfg["residual"]["wide_residual"]["num_residuals"] * 2,
        "logits_fp32_bytes_per_token": cfg["vocab_size"] * 4,
        "router_logits_fp32_bytes_per_token": nexp * 4,
        "gdp_in_proj_bytes_per_token": 30920 * 2,
    }

    # ------------------------------------------------- active-parameter reconciliation
    trunk_params = sum(roles[k]["weight_params"] for k in executed_roles)
    mtp_nonexpert = group_params["mtp_layers.0"] - nexp * 2 * cfg["moe"]["expert_latent_dim"] \
        * cfg["moe"]["expert_hidden_dim"]
    active_experts = topk * moe_layers * 2 * cfg["moe"]["expert_latent_dim"] \
        * cfg["moe"]["expert_hidden_dim"]
    active = {
        "trunk_52_blocks": trunk_params - mtp_nonexpert,
        "plus_10_experts_per_moe_layer": active_experts,
        "subtotal": trunk_params - mtp_nonexpert + active_experts,
        "plus_one_embedding_row": cfg["dim"],
        "plus_output_head": roles["head"]["weight_params"],
        "subtotal_with_head": trunk_params - mtp_nonexpert + active_experts
        + cfg["dim"] + roles["head"]["weight_params"],
        "plus_mtp_block_and_its_10_experts": mtp_nonexpert
        + topk * 2 * cfg["moe"]["expert_latent_dim"] * cfg["moe"]["expert_hidden_dim"],
        "plus_vision_encoder": roles["vision"]["weight_params"],
        "advertised": "24B active",
    }

    # ----------------------------------------------------------- KV traffic
    seq = 409600
    kv_traffic = {
        "indexer_full_scan_per_step": mqa_layers * seq * cfg["dsa"]["head_dim"],
        "sparse_attention_gather_per_token": mqa_layers * cfg["dsa"]["topk"] * kvd,
        "note": "indexer scan assumes every key is scored each step; a blocked "
                "candidate scheme would reduce it and is not in my inputs",
    }
    kv_traffic["per_step_at_batch8"] = (kv_traffic["indexer_full_scan_per_step"]
                                        + 8 * kv_traffic["sparse_attention_gather_per_token"])

    # ------------------------------------------------- 422B reconciliation
    mtp_total_params = group_params["mtp_layers.0"] + roles["mtp_top"]["weight_params"]
    recon = {
        "all_weight_params": weight_params,
        "ue8m0_scale_elements_not_params": scale_elems,
        "minus_mtp_block": weight_params - group_params["mtp_layers.0"],
        "minus_mtp_block_and_mtp_top": weight_params - mtp_total_params,
        "minus_mtp_and_vision": weight_params - mtp_total_params
        - roles["vision"]["weight_params"],
        "advertised_name": "422B total / 24B active",
        "mtp_block_params": group_params["mtp_layers.0"],
        "vision_params": roles["vision"]["weight_params"],
    }

    # ------------------------------------------------------ negative control
    nc = [
        {"claim": "422B params x 2 bytes = 844 GB on disk",
         "rejected_by": "sum(tensor bytes) == 258,257,436,246",
         "value": 422_000_000_000 * 2, "actual": total_bytes},
        {"claim": "422B params x 0.5 bytes (all MXFP4) = 211 GB",
         "rejected_by": "trunk is BF16: 0 qscale tensors, 1,619 BF16 tensors",
         "value": 422_000_000_000 // 2, "actual": total_bytes},
        {"claim": "92 weight-bearing layers",
         "rejected_by": "36 of the 92 sublayers own zero tensors",
         "value": 92, "actual": len(trunk_groups)},
        {"claim": "3 matrices per expert (gated MLP)",
         "rejected_by": "expert tensor count 36x512x2, and ckpt_names=(w1,w2,None)",
         "value": moe_layers * nexp * 3,
         "actual": sum(1 for k in seen if EXPERT_W.match(k) and k.startswith("layers."))},
        {"claim": "tied embeddings",
         "rejected_by": "tok_embeddings.weight and output.weight both present, "
                        "2,952,790,016 bytes each; params.json tied_embeddings=false",
         "value": 1, "actual": 2},
        {"claim": "MXFP8 trunk with qscale_weight scales",
         "rejected_by": "0 qscale tensors in 77,432",
         "value": 1, "actual": 0},
    ]

    report = {
        "checkpoint": {"tensors": len(seen), "bytes": total_bytes,
                       "gib": round(total_bytes / 2 ** 30, 4),
                       "weight_params": weight_params,
                       "scale_elements": scale_elems,
                       "declared_total_size": declared},
        "reconciliation_422B": recon,
        "reconciliation_active": active,
        "kv_traffic": kv_traffic,
        "by_role": {k: v for k, v in sorted(roles.items(), key=lambda x: -x[1]["bytes"])},
        "by_dtype": dict(dtype_bytes),
        "by_shard": {k: shard_bytes[k] for k in sorted(shard_bytes)},
        "by_group": {k: group_bytes[k] for k in groups},
        "block_map": {"sublayers": len(pattern), "blocks": len(gblocks),
                      "trunk_groups": len(trunk_groups),
                      "two_group_blocks": sorted(b for b, c in gblocks.items() if c == 2),
                      "per_block_bytes": {str(b): per_block[b] for b in sorted(per_block)}},
        "per_step": step, "kv": kv, "sessions": sessions,
        "recurrent_state": state, "scratch": scratch,
        "three_rank_plan": {
            "per_rank_static_bytes": rank_static,
            "per_rank_replicated_bytes": rank_repl,
            "imbalance_max_over_min": round(max(rank_static) / min(rank_static), 6),
            "gdp_head_split": plan.head_split_gdp,
            "mqa_head_split": plan.head_split_mqa,
            "expert_inter_split": split_aligned(plan.inter, 32),
            "notes": dict(notes)},
        "negative_control": nc,
        "invariants": inv,
    }
    for k in ("checkpoint", "reconciliation_422B", "reconciliation_active",
              "per_step", "kv", "kv_traffic", "sessions", "recurrent_state",
              "scratch", "three_rank_plan", "negative_control"):
        print(f"== {k}\n{json.dumps(report[k], indent=1)}")
    print("== by_role")
    for k, v in report["by_role"].items():
        print(f"  {k:22s} n={v['tensors']:6d} bytes={v['bytes']:14d} "
              f"params={v['weight_params']:14d} scale={v['scale_elems']:12d}")
    print("== invariants")
    for c in inv:
        print(f"  [{'PASS' if c['pass'] else 'FAIL'}] {c['check']}  {c['detail']}")
    if out_json:
        json.dump(report, open(out_json, "w"), indent=1)
    return 0 if all(c["pass"] for c in inv) else 1


if __name__ == "__main__":
    sys.exit(main())