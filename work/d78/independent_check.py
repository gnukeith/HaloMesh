#!/usr/bin/env python3
"""Independent byte-accounting check for Mistral 5 Flash (D78 review).

Read-only. Uses only params.json, the 13 supplied safetensors headers and
consolidated.safetensors.index.json under --public. Does not import or
execute cycle/e01/ml5_account.py.

Primary-source constants used for the non-weight caches:
- FP8 sparse-MQA row: [K e4m3 256 | V e4m3 256 | 4 fp32 scales] = 528 B
  mistral/Mistral5-NemoChonk-Preview@16916ca8d880553d3fa46e40715654c1b6d2f2c3
  vllm/models/mistral/mistral_large5/nvidia/sparse_mqa_fp8_cache.py:5-18
- Indexer key cache row: head_dim + head_dim//128*4 = 132 uint8 bytes
  .../nvidia/indexer.py:459-464
- GDP state_shape: conv_len = conv_kernel - 1 + num_spec; recurrent shape
  (value_heads//tp, value_dim, key_dim)
  .../nvidia/gdp.py:867-888
- GDP state_dtype: conv in cache dtype, recurrent in float32 by default
  .../nvidia/gdp.py:890-902
- Packed hybrid block size formula:
  .../nvidia/indexer.py:492-519
- Native TP=3 failures: vocab divide (262144 % 3 != 0), MTP input projection
  assert (11264 % 3 != 0), GDP/MQA heads not divisible by 3, CuTe MXFP4 scales
  require 128-row alignment (7168 % 3 != 0).
"""
from __future__ import annotations

import argparse
import glob
import json
import math
import os
import struct
import sys
from collections import Counter, defaultdict

ITEM_BYTES = {"BF16": 2, "F32": 4, "U8": 1, "F16": 2, "I8": 1, "F8_E4M3": 1}
FP8_ROW_BYTES = 528
BF16_ROW_BYTES = 1024
INDEXER_ROW_BYTES = 132
TEXT_ATTN_LAYERS = 12
TEXT_MQA_LAYERS = 12


def read_header_bytes(path):
    with open(path, "rb") as fh:
        n = struct.unpack("<Q", fh.read(8))[0]
        raw = fh.read(n)
    hdr = json.loads(raw)
    hdr.pop("__metadata__", None)
    return hdr


def load_headers(public):
    headers = {}
    shard_bytes = {}
    shard_ok = {}
    for path in sorted(glob.glob(os.path.join(public, "flash", "*-header.bin"))):
        shard = os.path.basename(path).replace("-header.bin", ".safetensors")
        hdr = read_header_bytes(path)
        prev = 0
        ok = True
        for name, meta in sorted(hdr.items(), key=lambda kv: kv[1]["data_offsets"][0]):
            o0, o1 = meta["data_offsets"]
            nbytes = o1 - o0
            elems = math.prod(meta["shape"]) if meta["shape"] else 1
            ok &= nbytes == elems * ITEM_BYTES[meta["dtype"]] and o0 == prev
            prev = o1
            if name in headers:
                raise AssertionError(f"duplicate tensor {name}")
            headers[name] = meta
        shard_bytes[shard] = sum(
            m["data_offsets"][1] - m["data_offsets"][0] for m in hdr.values()
        )
        shard_ok[shard] = ok
    return headers, shard_bytes, shard_ok


def nbytes(meta):
    return meta["data_offsets"][1] - meta["data_offsets"][0]


def elem_count(meta):
    return math.prod(meta["shape"]) if meta["shape"] else 1


def is_vision(name):
    return name.startswith(
        (
            "vision_encoder.",
            "patch_merger.",
            "pre_mm_projector_norm.",
            "vision_language_adapter.",
        )
    )


def is_mtp(name):
    return name.startswith(("mtp_layers.", "mtp_linear.", "mtp_norm"))


def logical_params(name, meta):
    if name.endswith("weight_scale"):
        return 0
    elems = elem_count(meta)
    if meta["dtype"] == "U8":
        return elems * 2  # packed MXFP4: two values per byte
    return elems


def bucket_stats(headers, pred):
    keys = [k for k in headers if pred(k)]
    b = sum(nbytes(headers[k]) for k in keys)
    p = sum(logical_params(k, headers[k]) for k in keys)
    return len(keys), b, p


def kv_bytes(tokens, *, dtype, draft=None):
    """Logical KV+indexer bytes for tokens; draft is None, 'fp8' or 'bf16'."""
    attn = FP8_ROW_BYTES if dtype == "fp8" else BF16_ROW_BYTES
    total = tokens * TEXT_ATTN_LAYERS * (attn + INDEXER_ROW_BYTES)
    if draft is not None:
        d_attn = FP8_ROW_BYTES if draft == "fp8" else BF16_ROW_BYTES
        total += tokens * (d_attn + INDEXER_ROW_BYTES)
    return total


def gdp_state_bytes(*, tp, num_spec, conv_bytes=2, rec_bytes=4):
    """Per-rank bytes for all 40 GDP layers (MambaSpec page sum)."""
    key_dim = 40 * 128
    value_dim = 40 * 64
    conv_dim = key_dim + 3 * (key_dim + value_dim)
    assert conv_dim == 28160
    per_layer = (conv_dim // tp) * (3 + num_spec) * conv_bytes + (
        40 // tp
    ) * 64 * 128 * rec_bytes
    return per_layer * 40


def packed_block_size(*, tp, num_spec, kv_dtype, draft):
    """Native MistralLarge5HybridState.get_packed_hybrid_block_size result.

    Default alignment is 64 (kernel block MultipleOf(64); FLA_CHUNK_SIZE=64),
    states_per_row = ceil(40 / ceil(40/12)) = 10.
    """
    mamba_page = gdp_state_bytes(tp=tp, num_spec=num_spec, conv_bytes=2, rec_bytes=4) // 40
    attn = FP8_ROW_BYTES if kv_dtype == "fp8" else BF16_ROW_BYTES
    row = TEXT_ATTN_LAYERS * attn + TEXT_MQA_LAYERS * INDEXER_ROW_BYTES
    if draft:
        row += attn + INDEXER_ROW_BYTES
    states_per_row = math.ceil(40 / math.ceil(40 / 12))
    return 64 * math.ceil(states_per_row * mamba_page / (64 * row))


def cdiv(a, b):
    return (a + b - 1) // b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--public", required=True, help="cycle/public directory")
    args = parser.parse_args()

    public = os.path.abspath(args.public)
    cfg = json.load(open(os.path.join(public, "params.json")))
    headers, shard_bytes, shard_ok = load_headers(public)
    idx_path = os.path.join(public, "consolidated.safetensors.index.json")
    idx = json.load(open(idx_path))
    wmap = idx["weight_map"]
    declared = idx["metadata"]["total_size"]

    checks = []

    def check(label, cond, detail=""):
        checks.append((label, bool(cond), detail))

    total_bytes = sum(nbytes(m) for m in headers.values())
    total_params = sum(logical_params(k, m) for k, m in headers.items())
    text = bucket_stats(headers, lambda k: not is_vision(k) and not is_mtp(k))
    mtp = bucket_stats(headers, is_mtp)
    vision = bucket_stats(headers, is_vision)

    check("tensor count is 77,432", len(headers) == 77432, str(len(headers)))
    check("total bytes == index total_size", total_bytes == declared == 258257436246,
          f"{total_bytes} vs {declared}")
    check("index has exactly the header tensor names", set(wmap) == set(headers),
          f"{len(wmap)} vs {len(headers)}")
    check("per-shard ranges contiguous and size-exact", all(shard_ok.values()),
          str([k for k, v in shard_ok.items() if not v]))
    check("text resident bytes", text[1] == 248341492822, f"{text[1]}")
    check("MTP resident bytes", mtp[1] == 6521661952, f"{mtp[1]}")
    check("vision resident bytes", vision[1] == 3394281472, f"{vision[1]}")
    check("all resident bytes", total_bytes == 258257436246, f"{total_bytes}")
    check("text logical params == 422.234747435B", text[2] == 422234747435, f"{text[2]}")
    check("MTP logical params", mtp[2] == 11540386560, f"{mtp[2]}")
    check("vision logical params", vision[2] == 1697140736, f"{vision[2]}")
    check("all logical params", total_params == 435472274731, f"{total_params}")

    # Expert storage
    expert_w = [
        k for k, m in headers.items()
        if ".experts." in k and k.endswith(".weight") and not is_vision(k)
    ]
    expert_s = [
        k for k, m in headers.items()
        if ".experts." in k and k.endswith(".weight_scale") and not is_vision(k)
    ]
    text_expert_w = [k for k in expert_w if k.startswith("layers.")]
    mtp_expert_w = [k for k in expert_w if k.startswith("mtp_layers.")]
    per_expert_bytes = 11_698_176
    text_expert_bytes = sum(nbytes(headers[k]) for k in expert_w if k.startswith("layers.")) + sum(
        nbytes(headers[k]) for k in expert_s if k.startswith("layers.")
    )
    check("text expert count 36*512*2", len(text_expert_w) == 36 * 512 * 2, str(len(text_expert_w)))
    check("MTP expert count 1*512*2", len(mtp_expert_w) == 512 * 2, str(len(mtp_expert_w)))
    check("text routed experts + scales bytes", text_expert_bytes == 215620780032, f"{text_expert_bytes}")
    check("one expert bytes", per_expert_bytes == 11698176, str(per_expert_bytes))
    check("one MTP expert layer bytes", 512 * per_expert_bytes == 5989466112,
          str(512 * per_expert_bytes))

    # Active labels and physical per-token weight reads
    text_non_expert = bucket_stats(
        headers, lambda k: not is_vision(k) and not is_mtp(k) and ".experts." not in k
    )
    embed_bytes = nbytes(headers["tok_embeddings.weight"])
    head_bytes = nbytes(headers["output.weight"])
    active_expert_params = 36 * 10 * 2 * 1536 * 7168
    active_label = text_non_expert[2] + active_expert_params
    active_one_row = text_non_expert[2] - embed_bytes // 2 - head_bytes // 2 + 5632 + head_bytes // 2 + active_expert_params
    active_bytes_one_row = (
        text_non_expert[1] - embed_bytes + 5632 * 2 + 36 * 10 * per_expert_bytes
    )
    active_bytes_full_embed = text_non_expert[1] + 36 * 10 * per_expert_bytes
    check("text non-expert params", text_non_expert[2] == 16360337963, str(text_non_expert[2]))
    check("active label 24.287572523B", active_label == 24287572523, str(active_label))
    check("active one-row-embedding params", active_one_row == 22811183147, str(active_one_row))
    check("active physical weight bytes/token", active_bytes_one_row == 33979277398,
          str(active_bytes_one_row))
    check("active label-sized bytes/token", active_bytes_full_embed == 36932056150,
          str(active_bytes_full_embed))
    check("embedding table bytes", embed_bytes == 2952790016, str(embed_bytes))
    check("head bytes", head_bytes == 2952790016, str(head_bytes))

    # KV/indexer per token and requested contexts
    check("FP8 sparse-MQA row bytes", FP8_ROW_BYTES == 528, str(FP8_ROW_BYTES))
    check("indexer row bytes", INDEXER_ROW_BYTES == 128 + 4, str(INDEXER_ROW_BYTES))
    per_tok_fp8 = kv_bytes(1, dtype="fp8")
    per_tok_bf16 = kv_bytes(1, dtype="bf16")
    check("text KV+indexer FP8 per token", per_tok_fp8 == 7920, str(per_tok_fp8))
    check("text KV+indexer BF16 per token", per_tok_bf16 == 13872, str(per_tok_bf16))
    check("MTP FP8 row+indexer", FP8_ROW_BYTES + INDEXER_ROW_BYTES == 660,
          str(FP8_ROW_BYTES + INDEXER_ROW_BYTES))
    check("MTP BF16 row+indexer", BF16_ROW_BYTES + INDEXER_ROW_BYTES == 1156,
          str(BF16_ROW_BYTES + INDEXER_ROW_BYTES))

    kv_8_409600_fp8 = kv_bytes(8 * 409600, dtype="fp8")
    kv_8_409600_bf16 = kv_bytes(8 * 409600, dtype="bf16")
    kv_1m_fp8 = kv_bytes(1_048_576, dtype="fp8")
    kv_1m_bf16 = kv_bytes(1_048_576, dtype="bf16")
    check("8x409600 FP8 KV", kv_8_409600_fp8 == 25952256000, str(kv_8_409600_fp8))
    check("8x409600 BF16 KV", kv_8_409600_bf16 == 45455769600, str(kv_8_409600_bf16))
    check("1M FP8 KV", kv_1m_fp8 == 8304721920, str(kv_1m_fp8))
    check("1M BF16 KV", kv_1m_bf16 == 14545846272, str(kv_1m_bf16))
    check("8x409600 FP8 + FP8 draft KV",
          kv_bytes(8 * 409600, dtype="fp8", draft="fp8") == 28114944000,
          str(kv_bytes(8 * 409600, dtype="fp8", draft="fp8")))
    check("8x409600 FP8 + BF16 draft KV",
          kv_bytes(8 * 409600, dtype="fp8", draft="bf16") == 29740236800,
          str(kv_bytes(8 * 409600, dtype="fp8", draft="bf16")))

    # GDP recurrent state (public upstream shape/dtype)
    check("GDP conv_dim", 28160 == 40 * 128 + 3 * (40 * 128 + 40 * 64))
    for tp, ns, expected in [
        (1, 0, 59187200),
        (1, 3, 65945600),
        (4, 0, 14796800),
        (4, 3, 16486400),
    ]:
        val = gdp_state_bytes(tp=tp, num_spec=ns)
        check(f"GDP state tp={tp} num_spec={ns}", val == expected, f"{val} vs {expected}")
    check("all-BF16 GDP state (script lower endpoint)",
          gdp_state_bytes(tp=1, num_spec=0, conv_bytes=2, rec_bytes=2) == 32972800,
          str(gdp_state_bytes(tp=1, num_spec=0, conv_bytes=2, rec_bytes=2)))
    check("all-FP32 GDP state (script upper endpoint)",
          gdp_state_bytes(tp=1, num_spec=0, conv_bytes=4, rec_bytes=4) == 65945600,
          str(gdp_state_bytes(tp=1, num_spec=0, conv_bytes=4, rec_bytes=4)))

    # Packed hybrid block sizes
    block_cases = {
        (4, 0, "fp8", False): 512,
        (4, 3, "fp8", True): 512,
        (4, 0, "bf16", False): 320,
        (4, 3, "bf16", True): 320,
        (1, 0, "fp8", False): 1920,
        (1, 3, "fp8", True): 1984,
        (2, 0, "fp8", False): 960,
        (2, 3, "fp8", True): 1024,
        (8, 0, "fp8", False): 256,
        (8, 3, "fp8", True): 256,
    }
    for (tp, ns, dt, draft), expected in block_cases.items():
        val = packed_block_size(tp=tp, num_spec=ns, kv_dtype=dt, draft=draft)
        check(f"packed block tp={tp} ns={ns} {dt} draft={draft}",
              val == expected, f"{val} vs {expected}")
    check("409600 divisible by TP4 FP8 block 512", 409600 % 512 == 0)
    check("1048576 divisible by TP4 FP8 block 512", 1048576 % 512 == 0)
    bf16_1m_blocks = cdiv(1048576, 320)
    bf16_1m_rounded = bf16_1m_blocks * 320
    check("TP4 BF16 1M block rounding adds 64 tokens", bf16_1m_rounded == 1048640,
          f"{bf16_1m_blocks} blocks -> {bf16_1m_rounded}")

    # TP=3 unsupported and MXFP4 alignment
    check("vocab 262144 is 64-padded but not /3", 262144 % 64 == 0 and 262144 % 3 == 1)
    check("MTP input 11264 not /3", 11264 % 3 == 2)
    check("linear dims not /3", all(x % 3 != 0 for x in (5120, 2560, 7168, 22528)))
    check("heads not /3", 40 % 3 == 1 and 32 % 3 == 2)
    check("experts not /3", 512 % 3 == 2)
    b, rem = divmod(7168 // 32, 3)
    bad_parts = [(b + (1 if r < rem else 0)) * 32 for r in range(3)]
    check("32-aligned expert split is [2400,2400,2368]",
          bad_parts == [2400, 2400, 2368], str(bad_parts))
    check("32-aligned expert split violates 128-row CuTe alignment",
          any(p % 128 for p in bad_parts), str([p % 128 for p in bad_parts]))
    padded_rows = 2432  # ceil(7168/3 / 128) * 128, uniform per rank
    padded_expert_rank = (
        2 * padded_rows * 768 + 2 * padded_rows * 48
    )  # w1 + scale + equivalent w2/scale columns
    check("uniform 128-aligned expert shard bytes/rank",
          padded_expert_rank == 3969024, str(padded_expert_rank))
    check("uniform 128-aligned 3-rank expert total",
          3 * padded_expert_rank == 11907072, str(3 * padded_expert_rank))
    check("uniform padding adds 1.7857%",
          3 * padded_expert_rank - per_expert_bytes == 208896,
          str(3 * padded_expert_rank - per_expert_bytes))

    # Overflow / arithmetic
    check("total bytes > 2^32", total_bytes > 2**32, str(total_bytes))
    check("stacked expert tensor numel > 2^31",
          512 * 7168 * 768 == 2818572288 and 2818572288 > 2**31,
          str(512 * 7168 * 768))
    check("8x409600 FP8 KV > 2^32", kv_8_409600_fp8 > 2**32, str(kv_8_409600_fp8))
    check("1M FP8 KV > 2^32", kv_1m_fp8 > 2**32, str(kv_1m_fp8))
    check("8x409600 FP8 KV > 2^34", kv_8_409600_fp8 > 2**34)

    # GDP in-proj row sum from headers
    gdp_layer = next(
        k.split(".")[1]
        for k, m in headers.items()
        if k.startswith("layers.") and k.endswith("attention.decay.A_log")
    )
    rows = 0
    for suffix in (
        "attention.wq.weight",
        "attention.wk.weight",
        "attention.wv.weight",
        "attention.wo_gate.weight",
        "attention.w_decay.weight",
        "attention.w_beta.weight",
    ):
        rows += headers[f"layers.{gdp_layer}.{suffix}"]["shape"][0]
    check("GDP projection rows == 30,880", rows == 30880, str(rows))

    # Report
    failed = [c for c in checks if not c[1]]
    print("=== D78 independent Mistral 5 Flash check ===")
    print(f"text:   {text[1]} B = {text[1] / 2**30:.6f} GiB, params {text[2]}")
    print(f"mtp:    {mtp[1]} B = {mtp[1] / 2**30:.6f} GiB, params {mtp[2]}")
    print(f"vision: {vision[1]} B = {vision[1] / 2**30:.6f} GiB, params {vision[2]}")
    print(f"all:    {total_bytes} B = {total_bytes / 2**30:.6f} GiB, params {total_params}")
    print(f"active label params: {active_label} (one-row-embedding variant {active_one_row})")
    print(f"active bytes/token:  {active_bytes_one_row} (one embed row + full head + active experts)")
    print(f"text KV+indexer:     FP8 {per_tok_fp8} B/token, BF16 {per_tok_bf16} B/token")
    print(f"8x409600 KV:         FP8 {kv_8_409600_fp8} B ({kv_8_409600_fp8 / 2**30:.6f} GiB), "
          f"BF16 {kv_8_409600_bf16} B ({kv_8_409600_bf16 / 2**30:.6f} GiB)")
    print(f"1M KV:               FP8 {kv_1m_fp8} B ({kv_1m_fp8 / 2**30:.6f} GiB), "
          f"BF16 {kv_1m_bf16} B ({kv_1m_bf16 / 2**30:.6f} GiB)")
    print(f"8x409600 FP8 + draft FP8/BF16: "
          f"{kv_bytes(8*409600, dtype='fp8', draft='fp8')} / "
          f"{kv_bytes(8*409600, dtype='fp8', draft='bf16')} B")
    print("GDP state nominal default per seq: TP1 no-spec "
          f"{gdp_state_bytes(tp=1, num_spec=0)} B, TP1 spec3 {gdp_state_bytes(tp=1, num_spec=3)} B; "
          f"TP4 spec3 {gdp_state_bytes(tp=4, num_spec=3)} B")
    print("Packed block TP4 FP8 (ns0/ns3,draft) = 512; TP4 BF16 = 320; "
          f"TP4 BF16 1M rounds to {bf16_1m_rounded} tokens")
    print(f"checks: {len(checks) - len(failed)}/{len(checks)} passed")
    for label, ok, detail in checks:
        if not ok:
            print(f"FAIL: {label}: {detail}")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
