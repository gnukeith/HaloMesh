#!/usr/bin/env python3
"""Metadata-only inventory of Mistral 5 Flash from the published checkpoint index.

Reads only cycle/public/params.json and consolidated.safetensors.index.json.
Validates integer byte arithmetic against the index's metadata.total_size.
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import re
from pathlib import Path


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("public_dir", type=Path)
    ap.add_argument("--json", dest="json_out", type=Path)
    args = ap.parse_args()

    params = json.loads((args.public_dir / "params.json").read_text())
    index = json.loads(
        (args.public_dir / "consolidated.safetensors.index.json").read_text()
    )
    wm = index["weight_map"]
    total_size = int(index["metadata"]["total_size"])

    H = int(params["dim"])
    V = int(params["vocab_size"])
    E = int(params["moe"]["num_experts"])
    L = int(params["moe"]["expert_latent_dim"])
    I = int(params["moe"]["expert_hidden_dim"])
    D = int(params["hidden_dim"])
    NH = int(params["n_heads"])
    HD = int(params["head_dim"])
    KVH = int(params["n_kv_heads"]) * HD
    gdp = params["gdp"]
    GH = int(gdp["n_qk_heads"])
    GHD = int(gdp["qk_head_dim"])
    GVH = int(gdp["n_v_heads"])
    GVHD = int(gdp["v_head_dim"])
    NHH = int(gdp["num_householder"])
    CK = int(gdp["conv_kernel_size"])
    gdp_val = GVH * GVHD
    gdp_key = GH * GHD
    vis = params["vision_encoder"]
    VH = int(vis["hidden_size"])
    VI = int(vis["intermediate_size"])
    VP = int(vis["patch_size"])
    VC = int(vis["num_channels"])
    VS = int(vis["spatial_merge_size"])
    dsa = params["dsa"]
    IDX_NH = int(dsa["n_heads"])
    IDX_HD = int(dsa["head_dim"])

    # Layer classes are inferred from checkpoint keys, not guessed from the pattern.
    layer_tails: dict[int, set[str]] = collections.defaultdict(set)
    for name in wm:
        m = re.match(r"layers\.(\d+)\.(.+)$", name)
        if m:
            layer_tails[int(m.group(1))].add(m.group(2))
    gdp_layers = {i for i, t in layer_tails.items() if "attention.decay.A_log" in t}
    dsa_layers = {
        i
        for i, t in layer_tails.items()
        if "attention.wq.weight" in t and "attention.decay.A_log" not in t
    }
    dense_layers = {i for i, t in layer_tails.items() if "ffn.ffn.w1.weight" in t}
    moe_layers = {i for i, t in layer_tails.items() if "gate.weight" in t}

    counts: collections.Counter[str] = collections.Counter()
    nbytes: collections.Counter[str] = collections.Counter()
    shapes_seen: dict[str, tuple[str, ...]] = {}

    def add(cat: str, n: int) -> None:
        counts[cat] += 1
        nbytes[cat] += n

    def add_tensor(cat: str, shape: tuple[int, ...], elem: int) -> None:
        n = elem
        for x in shape:
            n *= x
        add(cat, n)
        shapes_seen.setdefault(cat, tuple(str(x) for x in shape) + (f"{elem}B",))

    for name in wm:
        m = re.match(
            r"(mtp_layers\.0\.|layers\.\d+\.)experts\.(\d+)\.(w1|w2)\.(weight|weight_scale)$",
            name,
        )
        if m:
            proj, kind = m.group(3), m.group(4)
            rows, cols = (I, L) if proj == "w1" else (L, I)
            width = cols // 2 if kind == "weight" else cols // 32
            cat = "experts_mtp" if name.startswith("mtp_layers.") else "experts_base"
            # The index stores one tensor per expert; E is the number of such keys.
            add_tensor(cat, (rows, width), 1)
            continue

        m = re.match(r"layers\.(\d+)\.(.+)$", name)
        if m:
            layer_idx, tail = int(m.group(1)), m.group(2)
            if tail in ("attention.decay.A_log", "attention.decay.dt_bias"):
                # Exact total_size check requires checkpoint storage as 2-byte values
                # even though the runtime converts these to FP32 before use.
                add_tensor("gdp_decay_vectors_bf16", (GH,), 2)
                continue
            if tail == "attention.o_norm.weight":
                add_tensor("gdp_o_norm", (gdp_val,), 2)
                continue
            if tail == "attention.q_conv1d.weight":
                add_tensor("gdp_conv", (gdp_key, CK), 2)
                continue
            if tail == "attention.k_conv1d.weight":
                add_tensor("gdp_conv", (NHH * gdp_key, CK), 2)
                continue
            if tail == "attention.v_conv1d.weight":
                add_tensor("gdp_conv", (NHH * gdp_val, CK), 2)
                continue
            if tail == "attention.w_beta.weight":
                add_tensor("gdp_wbeta", (NHH * GH, H), 2)
                continue
            if tail == "attention.w_decay.weight":
                add_tensor("gdp_wdecay", (GH, H), 2)
                continue
            if tail == "attention.wo_gate.weight":
                add_tensor("gdp_wogate", (gdp_val, H), 2)
                continue
            if tail == "attention.wo.weight":
                out = gdp_val if layer_idx in gdp_layers else NH * HD
                add_tensor(
                    "gdp_wo" if layer_idx in gdp_layers else "dsa_wo", (H, out), 2
                )
                continue
            if tail == "attention.wq.weight":
                out = gdp_key if layer_idx in gdp_layers else NH * HD
                add_tensor(
                    "gdp_wq" if layer_idx in gdp_layers else "dsa_wq", (out, H), 2
                )
                continue
            if tail == "attention.wk.weight":
                out = NHH * gdp_key if layer_idx in gdp_layers else KVH
                add_tensor(
                    "gdp_wk" if layer_idx in gdp_layers else "dsa_wk", (out, H), 2
                )
                continue
            if tail == "attention.wv.weight":
                out = NHH * gdp_val if layer_idx in gdp_layers else KVH
                add_tensor(
                    "gdp_wv" if layer_idx in gdp_layers else "dsa_wv", (out, H), 2
                )
                continue
            if tail in (
                "attention_norm.weight",
                "ffn_norm.weight",
                "shortcut_moe_pre_norm.weight",
            ):
                add_tensor("trunk_norms", (H,), 2)
                continue
            if tail in (
                "attention_connection.reader.read_logit",
                "attention_connection.writer.write_logit",
                "attention_connection.writer.discount.retention_logit",
                "ffn_connection.reader.read_logit",
                "ffn_connection.writer.write_logit",
                "ffn_connection.writer.discount.retention_logit",
                "shortcut_moe_reader.read_logit",
            ):
                add_tensor("residual_logits_bf16", (3,), 2)
                continue
            if tail.startswith("attention.indexer."):
                if tail == "attention.indexer.wq_b.weight":
                    add_tensor("dsa_indexer", (IDX_NH * IDX_HD, H), 2)
                elif tail == "attention.indexer.wk.weight":
                    add_tensor("dsa_indexer", (IDX_HD, H), 2)
                elif tail == "attention.indexer.weights_proj.weight":
                    add_tensor("dsa_indexer", (IDX_NH, H), 2)
                elif tail in (
                    "attention.indexer.k_norm.weight",
                    "attention.indexer.k_norm.bias",
                ):
                    add_tensor("dsa_indexer", (IDX_HD,), 2)
                elif tail in (
                    "attention.indexer.q_input_norm.weight",
                    "attention.indexer.q_input_norm.bias",
                ):
                    add_tensor("dsa_indexer", (H,), 2)
                else:
                    raise KeyError(f"unclassified indexer tensor: {name}")
                continue
            if tail in ("ffn.ffn.w1.weight", "ffn.ffn.w2.weight"):
                add_tensor("dense_ffn", (D, H), 2)
                continue
            if tail == "gate.weight":
                add_tensor("moe_gate", (E, H), 2)
                continue
            if tail == "router_biases":
                add_tensor("moe_router_bias_fp32", (E,), 4)
                continue
            if tail == "routed_expert_down_proj.weight":
                add_tensor("moe_latent", (L, H), 2)
                continue
            if tail == "routed_expert_up_proj.weight":
                add_tensor("moe_latent", (H, L), 2)
                continue
            if tail == "routed_expert_norm.weight":
                add_tensor("moe_latent_norm", (L,), 2)
                continue
            if tail in ("shared_experts.w1.weight", "shared_experts.w2.weight"):
                add_tensor("shared_experts", (I, H), 2)
                continue
            raise KeyError(f"unclassified layer tensor: {name}")

        if name in ("tok_embeddings.weight", "output.weight"):
            add_tensor("embed_and_head", (V, H), 2)
            continue
        if name == "norm.weight":
            add_tensor("final_norm", (H,), 2)
            continue
        if name == "wide_residual_readout.read_logit":
            add_tensor("residual_logits_bf16", (3,), 2)
            continue

        if name.startswith("mtp_"):
            mtp_direct = {
                "mtp_layers.0.attention.wq.weight": ("mtp_attention", (NH * HD, H)),
                "mtp_layers.0.attention.wk.weight": ("mtp_attention", (KVH, H)),
                "mtp_layers.0.attention.wv.weight": ("mtp_attention", (KVH, H)),
                "mtp_layers.0.attention.wo.weight": ("mtp_attention", (H, NH * HD)),
                "mtp_layers.0.attention_norm.weight": ("mtp_norms", (H,)),
                "mtp_layers.0.ffn_norm.weight": ("mtp_norms", (H,)),
                "mtp_layers.0.gate.weight": ("mtp_moe", (E, H)),
                "mtp_layers.0.routed_expert_down_proj.weight": ("mtp_moe", (L, H)),
                "mtp_layers.0.routed_expert_up_proj.weight": ("mtp_moe", (H, L)),
                "mtp_layers.0.routed_expert_norm.weight": ("mtp_moe", (L,)),
                "mtp_layers.0.router_biases": ("mtp_moe_bias_fp32", (E,)),
                "mtp_layers.0.shared_experts.w1.weight": ("mtp_moe", (I, H)),
                "mtp_layers.0.shared_experts.w2.weight": ("mtp_moe", (H, I)),
                "mtp_linear.weight": ("mtp_projection", (H, 2 * H)),
                "mtp_norm.weight": ("mtp_norms", (H,)),
                "mtp_norm_e.weight": ("mtp_norms", (H,)),
                "mtp_norm_h.weight": ("mtp_norms", (H,)),
                "mtp_layers.0.attention.indexer.wq_b.weight": (
                    "mtp_indexer",
                    (IDX_NH * IDX_HD, H),
                ),
                "mtp_layers.0.attention.indexer.wk.weight": ("mtp_indexer", (IDX_HD, H)),
                "mtp_layers.0.attention.indexer.weights_proj.weight": (
                    "mtp_indexer",
                    (IDX_NH, H),
                ),
                "mtp_layers.0.attention.indexer.k_norm.weight": (
                    "mtp_indexer",
                    (IDX_HD,),
                ),
                "mtp_layers.0.attention.indexer.k_norm.bias": ("mtp_indexer", (IDX_HD,)),
                "mtp_layers.0.attention.indexer.q_input_norm.weight": (
                    "mtp_indexer",
                    (H,),
                ),
                "mtp_layers.0.attention.indexer.q_input_norm.bias": (
                    "mtp_indexer",
                    (H,),
                ),
            }
            cat, shape = mtp_direct[name]
            add_tensor(cat, shape, 4 if cat.endswith("fp32") else 2)
            continue

        if (
            name.startswith("vision_encoder.")
            or name.startswith("patch_merger.")
            or name.startswith("pre_mm_projector_norm.")
            or name.startswith("vision_language_adapter.")
        ):
            vm = re.match(r"vision_encoder\.transformer\.layers\.\d+\.(.+)", name)
            if vm:
                tail = vm.group(1)
                shapes = {
                    "attention.wq.weight": ("vision_attention", (VH, VH)),
                    "attention.wk.weight": ("vision_attention", (VH, VH)),
                    "attention.wv.weight": ("vision_attention", (VH, VH)),
                    "attention.wo.weight": ("vision_attention", (VH, VH)),
                    "attention_norm.weight": ("vision_norm", (VH,)),
                    "ffn_norm.weight": ("vision_norm", (VH,)),
                    "feed_forward.w1.weight": ("vision_ffn", (VI, VH)),
                    "feed_forward.w2.weight": ("vision_ffn", (VH, VI)),
                    "feed_forward.w3.weight": ("vision_ffn", (VI, VH)),
                }
                cat, shape = shapes[tail]
                add_tensor(cat, shape, 2)
                continue
            direct = {
                "vision_encoder.patch_conv.weight": (
                    "vision_patch",
                    (VH, VC, VP, VP),
                ),
                "vision_encoder.ln_pre.weight": ("vision_norm", (VH,)),
                "pre_mm_projector_norm.weight": ("vision_norm", (VH,)),
                "patch_merger.merging_layer.weight": (
                    "vision_merger",
                    (VH, VH * VS * VS),
                ),
                "vision_language_adapter.w_in.weight": ("vision_adapter", (H, VH)),
                "vision_language_adapter.w_out.weight": ("vision_adapter", (H, H)),
            }
            cat, shape = direct[name]
            add_tensor(cat, shape, 2)
            continue

        raise KeyError(f"unclassified tensor: {name}")

    computed = sum(nbytes.values())
    if computed != total_size:
        print(
            f"FAIL exact byte sum: computed={computed} metadata={total_size} "
            f"diff={computed-total_size}"
        )
        return 1

    layer_class_counts = {
        "gdp_attention_sublayers": len(gdp_layers),
        "dsa_attention_sublayers": len(dsa_layers),
        "dense_ffn_sublayers": len(dense_layers),
        "moe_sublayers": len(moe_layers),
        "all_checkpoint_layer_groups": len(layer_tails),
    }
    shards = collections.Counter(wm.values())

    def gib(x: int) -> float:
        return x / 2**30

    # Per-sublayer byte totals from the exact categories.
    per_layer = {
        "gdp_attention_avg_bytes": sum(
            nbytes[k]
            for k in (
                "gdp_decay_vectors_bf16",
                "gdp_o_norm",
                "gdp_conv",
                "gdp_wbeta",
                "gdp_wdecay",
                "gdp_wogate",
                "gdp_wo",
                "gdp_wq",
                "gdp_wk",
                "gdp_wv",
            )
        )
        // len(gdp_layers),
        "dsa_attention_avg_bytes": (
            nbytes["dsa_wq"] + nbytes["dsa_wk"] + nbytes["dsa_wv"] + nbytes["dsa_wo"]
        )
        // len(dsa_layers)
        + nbytes["dsa_indexer"] // len(dsa_layers),
        "experts_one_layer_bytes": nbytes["experts_base"] // len(moe_layers),
        "moe_non_expert_one_layer_bytes": (
            nbytes["moe_gate"]
            + nbytes["moe_router_bias_fp32"]
            + nbytes["moe_latent"]
            + nbytes["moe_latent_norm"]
            + nbytes["shared_experts"]
        )
        // len(moe_layers),
        "dense_ffn_one_layer_bytes": nbytes["dense_ffn"] // len(dense_layers),
    }
    mtp_total = nbytes["experts_mtp"] + sum(
        v for k, v in nbytes.items() if k.startswith("mtp_")
    )
    summary = {
        "source": {
            "params_sha256": "3221b7d58b504dac6e2761ea38259f5373edddf5edf35be4f7c6245cc1b7fc65",
            "index_sha256": "54cc5c5388dfa8d5158bfc20f8a57fdb749169324e895fe85351d5fa1107130f",
        },
        "tensor_count": len(wm),
        "metadata_total_size": total_size,
        "computed_total_size": computed,
        "exact_match": computed == total_size,
        "total_gib": gib(total_size),
        "continuous_rank_lower_bound_bytes": math.ceil(total_size / 3),
        "continuous_rank_lower_bound_gib": gib(math.ceil(total_size / 3)),
        "shard_count": len(shards),
        "shard_entries": dict(sorted(shards.items())),
        "layer_class_counts": layer_class_counts,
        "category_bytes": dict(sorted(nbytes.items())),
        "category_counts": dict(sorted(counts.items())),
        "category_gib": {k: gib(v) for k, v in sorted(nbytes.items())},
        "per_layer": per_layer,
        "mtp_total_bytes": mtp_total,
        "mtp_total_gib": gib(mtp_total),
        "vision_total_bytes": sum(
            v
            for k, v in nbytes.items()
            if k.startswith("vision_") or k == "vision_norm"
        ),
        "alignment_facts": {
            "vocab_rows": V,
            "vocab_rows_per_rank_exact": V / 3,
            "vocab_row_blocks_32": V // 32,
            "vocab_blocks_mod_3": (V // 32) % 3,
            "hidden_dim": H,
            "hidden_blocks_128": H // 128,
            "hidden_blocks_mod_3": (H // 128) % 3,
            "experts_per_moe_layer": E,
            "experts_mod_3": E % 3,
            "expert_intermediate": I,
            "expert_intermediate_blocks_128": I // 128,
            "expert_intermediate_blocks_mod_3": (I // 128) % 3,
            "shared_intermediate": I,
            "shared_blocks_128": I // 128,
            "shared_blocks_mod_3": (I // 128) % 3,
            "dense_intermediate": D,
            "dense_blocks_128": D // 128,
            "dense_blocks_mod_3": (D // 128) % 3,
            "dsa_q_heads": NH,
            "dsa_q_heads_mod_3": NH % 3,
            "gdp_heads": GH,
            "gdp_heads_mod_3": GH % 3,
            "gdp_householders": NHH,
            "gdp_value_dim": gdp_val,
            "gdp_key_dim": gdp_key,
            "gdp_conv_dim": NHH * gdp_val + (NHH + 1) * gdp_key,
            "dsa_layers": len(dsa_layers),
            "gdp_layers": len(gdp_layers),
            "mtp_layer_tensors": counts["experts_mtp"] + sum(
                counts[k]
                for k in (
                    "mtp_attention",
                    "mtp_indexer",
                    "mtp_norms",
                    "mtp_moe",
                    "mtp_moe_bias_fp32",
                    "mtp_projection",
                )
            ),
        },
    }

    print(json.dumps(summary, indent=2, sort_keys=True))
    if args.json_out:
        args.json_out.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
