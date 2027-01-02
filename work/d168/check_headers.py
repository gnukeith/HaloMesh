#!/usr/bin/env python3
"""D168 header-only geometry audit for Mistral 5 Flash routed W2.

Reads only params.json and the 13 header-only .bin captures (8-byte length +
JSON header, no payload). Does not execute upstream code or inspect weights.
"""
from __future__ import annotations

import argparse
import collections
import glob
import json
import os
import struct
import sys

MAX_HEADER = 16 * 1024 * 1024
MAX_TENSORS = 200_000
DTYPE_BYTES = {"U8": 1, "BF16": 2, "F32": 4}


def fail(msg: str) -> None:
    raise SystemExit(f"FAIL header audit: {msg}")


def read_header(path: str) -> dict:
    size = os.path.getsize(path)
    if size < 8 or size > MAX_HEADER + 8:
        fail(f"bad header file size {size} for {os.path.basename(path)}")
    with open(path, "rb") as f:
        blob = f.read()
    hdr_len = struct.unpack("<Q", blob[:8])[0]
    if hdr_len > len(blob) - 8 or len(blob) != 8 + hdr_len:
        fail(f"file is not header-only (len={len(blob)}, hdr={hdr_len})")
    if hdr_len > MAX_HEADER:
        fail("header length exceeds bound")
    try:
        obj = json.loads(blob[8:].decode("utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        fail(f"invalid JSON: {exc}")
    if not isinstance(obj, dict):
        fail("header JSON root is not an object")
    return obj


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cycle", required=True, help="read-only parent cycle directory")
    args = ap.parse_args()
    cycle = os.path.abspath(args.cycle)
    params_path = os.path.join(cycle, "neurons", "params.json")
    with open(params_path, "r", encoding="utf-8") as f:
        params = json.load(f)

    pattern = params["hybrid_layer_pattern"]
    if len(pattern) != params["n_layers"]:
        fail("pattern length != n_layers")
    # Loader grouping rule: 'M'/'*' followed by 'E' is one 2-member MoE group;
    # '-' is a dense FFN sublayer; other M/* positions have no FFN.
    moe_layers = []
    dense_layers = []
    i = 0
    while i < len(pattern):
        c = pattern[i]
        if c in "M*":
            if i + 1 < len(pattern) and pattern[i + 1] == "E":
                moe_layers.append(i)
                i += 2
                continue
            i += 1
            continue
        if c == "-":
            dense_layers.append(i)
            i += 1
            continue
        fail(f"pattern char {c!r} at {i} has no mixer")
    mtp_layers = int(params["mtp"]["n_layers"])
    expected_main_moe = len(moe_layers)
    if expected_main_moe != 36:
        fail(f"expected 36 main MoE layers, got {expected_main_moe}")
    if dense_layers != [1, 3, 89, 91]:
        fail(f"unexpected dense FFN layers {dense_layers}")
    if mtp_layers != 1:
        fail(f"expected 1 MTP layer, got {mtp_layers}")

    moe = params["moe"]
    n_experts = int(moe["num_experts"])
    k = int(moe["expert_hidden_dim"])
    n = int(moe["expert_latent_dim"])
    if n_experts != 512 or k != 7168 or n != 1536:
        fail(f"unexpected moe geometry experts={n_experts} K={k} N={n}")
    groups = k // 32
    if k % 32 != 0 or groups != 224:
        fail("K is not 224 aligned 32-element blocks")
    w_shape = [n, k // 2]
    s_shape = [n, k // 32]
    w_bytes = n * (k // 2)
    s_bytes = n * (k // 32)

    files = sorted(glob.glob(os.path.join(cycle, "public", "flash", "*.bin")))
    if len(files) != 13:
        fail(f"expected 13 header files, got {len(files)}")
    tensors: dict[str, dict] = {}
    for path in files:
        hdr = read_header(path)
        for name, meta in hdr.items():
            if name == "__metadata__":
                continue
            if len(tensors) >= MAX_TENSORS:
                fail("tensor count exceeds bound")
            if name in tensors:
                fail(f"duplicate tensor {name}")
            if not isinstance(meta, dict):
                fail(f"tensor entry not object: {name}")
            for key in ("dtype", "shape", "data_offsets"):
                if key not in meta:
                    fail(f"missing {key}: {name}")
            if meta["dtype"] not in DTYPE_BYTES:
                fail(f"unexpected dtype {meta['dtype']!r}: {name}")
            offs = meta["data_offsets"]
            shape = meta["shape"]
            if (not isinstance(offs, list) or len(offs) != 2 or
                    not all(isinstance(x, int) and x >= 0 for x in offs) or
                    offs[1] < offs[0]):
                fail(f"bad data_offsets: {name}")
            if not isinstance(shape, list) or not all(isinstance(x, int) and x >= 0 for x in shape):
                fail(f"bad shape: {name}")
            if offs[1] - offs[0] != product(shape) * DTYPE_BYTES[meta["dtype"]]:
                fail(f"offset length != shape product * dtype bytes: {name}")
            tensors[name] = meta

    routed_w2 = []
    routed_w2s = []
    layer_experts: dict[tuple[str, int], set[int]] = collections.defaultdict(set)
    w2_layers_main = set()
    w2_layers_mtp = set()
    for name, meta in tensors.items():
        if ".experts." not in name:
            continue
        parts = name.split(".")
        if parts[0] == "layers" and len(parts) == 6 and parts[2] == "experts":
            kind, layer, expert, rest = "main", int(parts[1]), int(parts[3]), ".".join(parts[4:])
        elif parts[0] == "mtp_layers" and len(parts) == 6 and parts[2] == "experts":
            kind, layer, expert, rest = "mtp", int(parts[1]), int(parts[3]), ".".join(parts[4:])
        else:
            fail(f"unexpected expert tensor name {name}")
        layer_experts[(kind, layer)].add(expert)
        if rest == "w2.weight":
            if meta["dtype"] != "U8" or meta["shape"] != w_shape:
                fail(f"bad routed w2 weight {name}")
            routed_w2.append(name)
            (w2_layers_main if kind == "main" else w2_layers_mtp).add(layer)
        elif rest == "w2.weight_scale":
            if meta["dtype"] != "U8" or meta["shape"] != s_shape:
                fail(f"bad routed w2 scale {name}")
            routed_w2s.append(name)

    if len(routed_w2) != len(routed_w2s):
        fail("routed weight/scale count mismatch")
    for w in routed_w2:
        if w[:-len(".weight")] + ".weight_scale" not in tensors:
            fail(f"missing scale partner for {w}")
    if len(layer_experts) != expected_main_moe + mtp_layers:
        fail(f"expert layer count {len(layer_experts)} != {expected_main_moe + mtp_layers}")
    if w2_layers_main != set(moe_layers):
        fail(f"main MoE layers from headers {sorted(w2_layers_main)} != pattern {moe_layers}")
    if w2_layers_mtp != set(range(mtp_layers)):
        fail(f"MTP layers {sorted(w2_layers_mtp)} != {list(range(mtp_layers))}")
    for key, experts in layer_experts.items():
        if experts != set(range(n_experts)):
            fail(f"layer {key} expert set size {len(experts)} != {n_experts}")

    total_experts = len(routed_w2)
    if total_experts != (expected_main_moe + mtp_layers) * n_experts:
        fail("total expert count mismatch")
    weight_sum = sum(tensors[x]["data_offsets"][1] - tensors[x]["data_offsets"][0] for x in routed_w2)
    scale_sum = sum(tensors[x]["data_offsets"][1] - tensors[x]["data_offsets"][0] for x in routed_w2s)
    if weight_sum != total_experts * w_bytes or scale_sum != total_experts * s_bytes:
        fail("routed W2 byte total mismatch")

    dense_w2 = [x for x in tensors if x.endswith(".ffn.ffn.w2.weight")]
    shared_w2 = [x for x in tensors if x.endswith(".shared_experts.w2.weight")]
    if len(dense_w2) != len(dense_layers) or len(shared_w2) != expected_main_moe + mtp_layers:
        fail("dense/shared W2 count mismatch")
    dense_w2_bytes = sum(tensors[x]["data_offsets"][1] - tensors[x]["data_offsets"][0] for x in dense_w2)
    shared_w2_bytes = sum(tensors[x]["data_offsets"][1] - tensors[x]["data_offsets"][0] for x in shared_w2)
    if dense_w2_bytes != len(dense_layers) * 5632 * 22528 * 2:
        fail("dense W2 byte mismatch")
    if shared_w2_bytes != (expected_main_moe + mtp_layers) * 5632 * 7168 * 2:
        fail("shared W2 byte mismatch")
    all_bytes = sum(meta["data_offsets"][1] - meta["data_offsets"][0] for meta in tensors.values())

    print("params: dim=5632 n_layers=92 hidden_dim=22528 "
          f"pattern_M={pattern.count('M')} pattern_star={pattern.count('*')} "
          f"pattern_E={pattern.count('E')} pattern_dash={pattern.count('-')} "
          f"main_moe={expected_main_moe} dense_ffn={len(dense_layers)} mtp={mtp_layers}")
    print(f"headers: files={len(files)} tensors={len(tensors)} header_only=true")
    print(f"routed_w2: N={n} K={k} groups={groups} experts_per_layer={n_experts} "
          f"experts_total={total_experts} weight_bytes={weight_sum} scale_bytes={scale_sum} "
          f"total_bytes={weight_sum + scale_sum}")
    print(f"w2_context: dense_bf16_layers={len(dense_layers)} dense_bf16_bytes={dense_w2_bytes} "
          f"shared_bf16_layers={len(shared_w2)} shared_bf16_bytes={shared_w2_bytes} "
          f"routed_native_bytes={weight_sum + scale_sum} "
          f"total_w2_bytes={weight_sum + scale_sum + dense_w2_bytes + shared_w2_bytes}")
    print(f"all_tensor_bytes={all_bytes}")
    print("PASS header audit: shapes, pairing, layer pattern, expert counts and byte totals")
    return 0


def product(shape: list[int]) -> int:
    out = 1
    for x in shape:
        out *= x
    return out


if __name__ == "__main__":
    sys.exit(main())
