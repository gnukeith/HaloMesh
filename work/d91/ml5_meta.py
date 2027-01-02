#!/usr/bin/env python3
"""Build exact ML5 tensor metadata (name, dtype, shape, bytes) from the
published consolidated index + params.json without reading any weight payload
or safetensors header files.

The byte total is verified against index metadata.total_size.
"""
from __future__ import annotations

import json
import re
from pathlib import Path


def build_tensor_meta(public_dir: Path) -> dict[str, tuple[str, tuple[int, ...], int]]:
    params = json.loads((public_dir / "params.json").read_text())
    index = json.loads((public_dir / "consolidated.safetensors.index.json").read_text())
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

    # Infer which sublayers are GDP vs sparse-MQA from index keys.
    base_tails: dict[int, set[str]] = {}
    for name in wm:
        m = re.match(r"layers\.(\d+)\.(.+)$", name)
        if m:
            base_tails.setdefault(int(m.group(1)), set()).add(m.group(2))
    gdp_layers = {i for i, t in base_tails.items() if "attention.decay.A_log" in t}

    meta: dict[str, tuple[str, tuple[int, ...], int]] = {}

    def put(name: str, dtype: str, shape: tuple[int, ...], elem_bytes: int) -> None:
        n = elem_bytes
        for x in shape:
            n *= x
        meta[name] = (dtype, shape, n)

    for name in wm:
        m = re.match(
            r"(mtp_layers\.0\.|layers\.\d+\.)experts\.\d+\.(w1|w2)\.(weight|weight_scale)$",
            name,
        )
        if m:
            proj, kind = m.group(2), m.group(3)
            rows, cols = (I, L) if proj == "w1" else (L, I)
            width = cols // 2 if kind == "weight" else cols // 32
            put(name, "U8", (rows, width), 1)
            continue

        m = re.match(r"layers\.(\d+)\.(.+)$", name)
        if m:
            i, tail = int(m.group(1)), m.group(2)
            if tail in ("attention.decay.A_log", "attention.decay.dt_bias"):
                put(name, "BF16", (GH,), 2)
            elif tail == "attention.o_norm.weight":
                put(name, "BF16", (gdp_val,), 2)
            elif tail == "attention.q_conv1d.weight":
                put(name, "BF16", (gdp_key, CK), 2)
            elif tail == "attention.k_conv1d.weight":
                put(name, "BF16", (NHH * gdp_key, CK), 2)
            elif tail == "attention.v_conv1d.weight":
                put(name, "BF16", (NHH * gdp_val, CK), 2)
            elif tail == "attention.w_beta.weight":
                put(name, "BF16", (NHH * GH, H), 2)
            elif tail == "attention.w_decay.weight":
                put(name, "BF16", (GH, H), 2)
            elif tail == "attention.wo_gate.weight":
                put(name, "BF16", (gdp_val, H), 2)
            elif tail == "attention.wo.weight":
                put(name, "BF16", (H, gdp_val if i in gdp_layers else NH * HD), 2)
            elif tail == "attention.wq.weight":
                put(name, "BF16", (gdp_key if i in gdp_layers else NH * HD, H), 2)
            elif tail == "attention.wk.weight":
                put(name, "BF16", (NHH * gdp_key if i in gdp_layers else KVH, H), 2)
            elif tail == "attention.wv.weight":
                put(name, "BF16", (NHH * gdp_val if i in gdp_layers else KVH, H), 2)
            elif tail in (
                "attention_norm.weight",
                "ffn_norm.weight",
                "shortcut_moe_pre_norm.weight",
            ):
                put(name, "BF16", (H,), 2)
            elif tail in (
                "attention_connection.reader.read_logit",
                "attention_connection.writer.write_logit",
                "attention_connection.writer.discount.retention_logit",
                "ffn_connection.reader.read_logit",
                "ffn_connection.writer.write_logit",
                "ffn_connection.writer.discount.retention_logit",
                "shortcut_moe_reader.read_logit",
            ):
                put(name, "BF16", (3,), 2)
            elif tail == "attention.indexer.wq_b.weight":
                put(name, "BF16", (IDX_NH * IDX_HD, H), 2)
            elif tail == "attention.indexer.wk.weight":
                put(name, "BF16", (IDX_HD, H), 2)
            elif tail == "attention.indexer.weights_proj.weight":
                put(name, "BF16", (IDX_NH, H), 2)
            elif tail in (
                "attention.indexer.k_norm.weight",
                "attention.indexer.k_norm.bias",
            ):
                put(name, "BF16", (IDX_HD,), 2)
            elif tail in (
                "attention.indexer.q_input_norm.weight",
                "attention.indexer.q_input_norm.bias",
            ):
                put(name, "BF16", (H,), 2)
            elif tail in ("ffn.ffn.w1.weight", "ffn.ffn.w2.weight"):
                put(name, "BF16", (D, H), 2)
            elif tail == "gate.weight":
                put(name, "BF16", (E, H), 2)
            elif tail == "router_biases":
                put(name, "F32", (E,), 4)
            elif tail == "routed_expert_down_proj.weight":
                put(name, "BF16", (L, H), 2)
            elif tail == "routed_expert_up_proj.weight":
                put(name, "BF16", (H, L), 2)
            elif tail == "routed_expert_norm.weight":
                put(name, "BF16", (L,), 2)
            elif tail in ("shared_experts.w1.weight", "shared_experts.w2.weight"):
                put(name, "BF16", (I, H), 2)
            else:
                raise KeyError(f"unclassified layer tensor: {name}")
            continue

        if name in ("tok_embeddings.weight", "output.weight"):
            put(name, "BF16", (V, H), 2)
        elif name == "norm.weight":
            put(name, "BF16", (H,), 2)
        elif name == "wide_residual_readout.read_logit":
            put(name, "BF16", (3,), 2)
        elif name.startswith("mtp_"):
            mtp = {
                "mtp_layers.0.attention.wq.weight": ("BF16", (NH * HD, H), 2),
                "mtp_layers.0.attention.wk.weight": ("BF16", (KVH, H), 2),
                "mtp_layers.0.attention.wv.weight": ("BF16", (KVH, H), 2),
                "mtp_layers.0.attention.wo.weight": ("BF16", (H, NH * HD), 2),
                "mtp_layers.0.attention_norm.weight": ("BF16", (H,), 2),
                "mtp_layers.0.ffn_norm.weight": ("BF16", (H,), 2),
                "mtp_layers.0.gate.weight": ("BF16", (E, H), 2),
                "mtp_layers.0.routed_expert_down_proj.weight": ("BF16", (L, H), 2),
                "mtp_layers.0.routed_expert_up_proj.weight": ("BF16", (H, L), 2),
                "mtp_layers.0.routed_expert_norm.weight": ("BF16", (L,), 2),
                "mtp_layers.0.router_biases": ("F32", (E,), 4),
                "mtp_layers.0.shared_experts.w1.weight": ("BF16", (I, H), 2),
                "mtp_layers.0.shared_experts.w2.weight": ("BF16", (H, I), 2),
                "mtp_linear.weight": ("BF16", (H, 2 * H), 2),
                "mtp_norm.weight": ("BF16", (H,), 2),
                "mtp_norm_e.weight": ("BF16", (H,), 2),
                "mtp_norm_h.weight": ("BF16", (H,), 2),
                "mtp_layers.0.attention.indexer.wq_b.weight": (
                    "BF16",
                    (IDX_NH * IDX_HD, H),
                    2,
                ),
                "mtp_layers.0.attention.indexer.wk.weight": ("BF16", (IDX_HD, H), 2),
                "mtp_layers.0.attention.indexer.weights_proj.weight": (
                    "BF16",
                    (IDX_NH, H),
                    2,
                ),
                "mtp_layers.0.attention.indexer.k_norm.weight": ("BF16", (IDX_HD,), 2),
                "mtp_layers.0.attention.indexer.k_norm.bias": ("BF16", (IDX_HD,), 2),
                "mtp_layers.0.attention.indexer.q_input_norm.weight": (
                    "BF16",
                    (H,),
                    2,
                ),
                "mtp_layers.0.attention.indexer.q_input_norm.bias": ("BF16", (H,), 2),
            }
            dtype, shape, elem = mtp[name]
            put(name, dtype, shape, elem)
        elif (
            name.startswith("vision_encoder.")
            or name.startswith("patch_merger.")
            or name.startswith("pre_mm_projector_norm.")
            or name.startswith("vision_language_adapter.")
        ):
            vm = re.match(r"vision_encoder\.transformer\.layers\.\d+\.(.+)", name)
            if vm:
                tail = vm.group(1)
                vis_shapes = {
                    "attention.wq.weight": (VH, VH),
                    "attention.wk.weight": (VH, VH),
                    "attention.wv.weight": (VH, VH),
                    "attention.wo.weight": (VH, VH),
                    "attention_norm.weight": (VH,),
                    "ffn_norm.weight": (VH,),
                    "feed_forward.w1.weight": (VI, VH),
                    "feed_forward.w2.weight": (VH, VI),
                    "feed_forward.w3.weight": (VI, VH),
                }
                put(name, "BF16", vis_shapes[tail], 2)
            elif name == "vision_encoder.patch_conv.weight":
                put(name, "BF16", (VH, VC, VP, VP), 2)
            elif name in (
                "vision_encoder.ln_pre.weight",
                "pre_mm_projector_norm.weight",
            ):
                put(name, "BF16", (VH,), 2)
            elif name == "patch_merger.merging_layer.weight":
                put(name, "BF16", (VH, VH * VS * VS), 2)
            elif name == "vision_language_adapter.w_in.weight":
                put(name, "BF16", (H, VH), 2)
            elif name == "vision_language_adapter.w_out.weight":
                put(name, "BF16", (H, H), 2)
            else:
                raise KeyError(f"unclassified vision tensor: {name}")
        else:
            raise KeyError(f"unclassified tensor: {name}")

    got = sum(v[2] for v in meta.values())
    if got != total_size:
        raise ValueError(f"byte sum mismatch: got {got}, want {total_size}")
    return meta
