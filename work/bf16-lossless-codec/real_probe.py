#!/usr/bin/env python3
"""Audit real BF16 tensors in .safetensors and project Tier-0 codec round time.

Usage:
  python3 real_probe.py MODEL.safetensors [--tensors name1,name2] [--max-weights N]
                         [--all] [--json out.json]
No torch, no GPU, <= ~4x --max-weights bytes resident (default 8M weights = 16 MB).
"""
from __future__ import annotations

import argparse
import heapq
import json
import mmap
import struct
from pathlib import Path

import numpy as np

BLOCK = 4096
SHARED_GB = 29.85
BW_GBS = 636.0
T_RAW_MS = 58.0
OTHER_MS = T_RAW_MS - SHARED_GB / BW_GBS * 1000.0


def parse_safetensors(path: Path):
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n))
        base = 8 + n
    return header, base


def huffman_avg_bits(counts: np.ndarray, limit: int = 16) -> tuple[float, int]:
    hist = [int(x) for x in counts.tolist()]
    n = sum(hist)
    if n == 0:
        return 0.0, 0

    def build(h):
        heap = [(f, i, i) for i, f in enumerate(h) if f]
        if len(heap) == 1:
            return [1 if f else 0 for f in h], 1
        heapq.heapify(heap)
        nxt = 256
        lens = [0] * 256
        while len(heap) > 1:
            f1, _, a = heapq.heappop(heap)
            f2, _, b = heapq.heappop(heap)
            heapq.heappush(heap, (f1 + f2, nxt, nxt))
            # store children in arrays below via map
            children[nxt] = (a, b)
            nxt += 1
        root = heap[0][2]
        stack = [(root, 0)]
        while stack:
            node, d = stack.pop()
            if node < 256:
                lens[node] = max(d, 1)
            else:
                a, b = children[node]
                stack.append((a, d + 1))
                stack.append((b, d + 1))
        return lens, max(lens)

    children = {}
    h = hist[:]
    maxf = max(h)
    cut = 0
    for _ in range(64):
        hh = [max(f, cut) if f else 0 for f in h]
        children.clear()
        lens, ml = build(hh)
        if ml <= limit:
            break
        cut = 1 if cut == 0 else max(cut + 1, cut * 3 // 2)
        if cut > maxf:
            cut = maxf
    avg = sum(lens[i] * hist[i] for i in range(256) if hist[i]) / n
    return avg, ml


def audit_tensor(arr: np.ndarray, name: str) -> dict:
    w = arr.reshape(-1).astype(np.uint16, copy=False)
    if w.size % BLOCK:
        w = w[: (w.size // BLOCK) * BLOCK]
    n = int(w.size)
    if n == 0:
        return {"tensor": name, "n": 0}
    nb = n // BLOCK
    w64 = w.astype(np.uint32)
    exp = (w64 >> 7) & 0xFF
    sign = (w64 >> 15) & 1
    mant = w64 & 0x7F
    hist = np.bincount(exp, minlength=256)
    p = hist[hist > 0] / n
    entropy = float(-(p * np.log2(p)).sum())
    top15 = np.sort(np.argsort(-hist, kind="stable")[:15])
    # BF12: +0 encoded as code15/sm0; everything else with exp not in top15 is outlier.
    inv = np.full(256, 15, dtype=np.uint8)
    inv[top15] = np.arange(15, dtype=np.uint8)
    pos_zero = w64 == 0
    codes = inv[exp]
    outlier = (codes == 15) & (~pos_zero)
    outl_per_block = outlier.reshape(nb, BLOCK).sum(axis=1)
    bf12_bytes = 64 + nb * 8 + nb * (4096 + 2048) + int(outl_per_block.sum()) * 4
    # block raw fallback if 6144+4*cnt >= 8192
    raw_mask = outl_per_block >= 512
    bf12_bytes = (
        64
        + nb * 8
        + int((~raw_mask).sum()) * (4096 + 2048)
        + int(outl_per_block[~raw_mask].sum()) * 4
        + int(raw_mask.sum()) * 8192
    )

    # ZP12: per-block calibrate bias 0..15, mode 1..15 maximizing all-uniform 256-lines.
    lines = n // 256
    best_zl = np.full(nb, -1, dtype=np.int64)
    best_ze = np.full(nb, -1, dtype=np.int64)
    best_mode = np.ones(nb, dtype=np.uint8)
    best_mask = np.zeros(nb, dtype=np.uint32)
    mag = w64 & 0x7FFF
    line_ids = np.arange(lines)
    blk_of_line = line_ids // 16
    flat_blk = np.repeat(np.arange(nb), BLOCK)
    for b in range(16):
        ms = (mag + (b << 7)) & 0x7FFF
        hi = (ms >> 11) & 15
        hi_lines = hi.reshape(lines, 256)
        first = hi_lines[:, 0]
        uniform = (hi_lines == first[:, None]).all(axis=1)
        line_hi = np.where(uniform, first, 16)
        for m in range(1, 16):
            um = line_hi == m
            zl = np.bincount(blk_of_line[um], minlength=nb)
            ze = np.bincount(flat_blk[hi.reshape(-1) == m], minlength=nb)
            better = (zl > best_zl) | ((zl == best_zl) & (ze > best_ze))
            if better.any():
                best_zl[better] = zl[better]
                best_ze[better] = ze[better]
                best_mode[better] = m
                um_line = um.reshape(nb, 16)
                bits = (um_line.astype(np.uint32) << np.arange(16, dtype=np.uint32)).sum(1)
                best_mask[better] = bits[better]
    zero_lines = best_zl.clip(0)
    zp_total_lines = int(lines)
    zp_zero_lines = int(zero_lines.sum())
    zp_stored_lines = 16 - np.array(
        [int(x).bit_count() for x in best_mask.tolist()], dtype=np.int64
    )
    # threshold 85% zero lines => stored <= 2; else block raw
    zraw = zero_lines < 0.85 * 16
    zp_stored_bytes = (
        64
        + nb * 12
        + int((~zraw).sum()) * (4096 + 2048)
        + int(zp_stored_lines[~zraw].sum()) * 128
        + int(zraw.sum()) * 8192
    )
    zp_bits = zp_stored_bytes * 8 / n

    # ZIP3: best 7-window + escapes; per 32-block prefix u16 + 12B planes
    cs = np.cumsum(np.insert(hist, 0, 0))
    cov = cs[7:256] - cs[0:249]
    first = int(np.argmax(cov))
    escapes = int(n - cov[first])
    # block raw fallback
    esc_blocks = (
        ((exp < first) | (exp > first + 6)).reshape(nb, BLOCK).sum(axis=1)
    )
    zraw3 = (5888 + esc_blocks) >= 8192
    zip_bytes = (
        64 + 4 + nb * 8
        + int((~zraw3).sum()) * 5888
        + int(esc_blocks[~zraw3].sum())
        + int(zraw3.sum()) * 8192
    )
    zip_bits = zip_bytes * 8 / n

    # DF11: exact Huffman average on tensor hist + 0.125 offset + 4096B sm / block
    avg_len, maxlen = huffman_avg_bits(hist)
    df_bits = 8.0 + avg_len + (256 + 72 * nb + 64) * 8.0 / n
    if avg_len * BLOCK / 8 + 4160 >= 8192:
        df_bits = 16.0 + 64 * 8 / n

    def proj(bits):
        r = bits / 16.0
        t_ideal = T_RAW_MS - (SHARED_GB / BW_GBS * 1000.0) * (1 - r)
        t_amd = OTHER_MS + (T_RAW_MS - OTHER_MS) * r
        return {
            "ratio": round(r, 4),
            "bits": round(bits, 4),
            "T_ideal_ms": round(t_ideal, 2),
            "T_amdahl_ms": round(t_amd, 2),
            "tok_s_3": round(3.0 / (t_amd / 1000.0), 1),
            "tok_s_4": round(4.0 / (t_amd / 1000.0), 1),
        }

    return {
        "tensor": name,
        "n": n,
        "exp_entropy": round(entropy, 4),
        "zero_frac": round(float(pos_zero.mean()), 6),
        "neg_zero_frac": round(float(((w64 == 0x8000).mean())), 6),
        "subnormal_or_exp0_frac": round(float((exp == 0).mean()), 6),
        "nan_inf_frac": round(float((exp == 255).mean()), 6),
        "top15_cov": round(float(hist[top15].sum() / n), 6),
        "bf12_outlier_frac": round(float(outlier.mean()), 6),
        "zp_line_zero_frac_global": round(zp_zero_lines / max(zp_total_lines, 1), 4),
        "zp_blocks_raw_frac": round(float(zraw.mean()), 4),
        "zip3_first": first,
        "zip3_escape_frac": round(escapes / n, 6),
        "df11_exp_bits": round(avg_len, 4),
        "df11_maxlen": maxlen,
        "codecs": {
            "BF12+CSR": proj(bf12_bytes * 8 / n),
            "ZP12+sparse": proj(zp_bits),
            "ZIP3+HBM3": proj(zip_bits),
            "DF11-Huff": proj(df_bits),
        },
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("model", type=Path)
    ap.add_argument("--tensors", default="")
    ap.add_argument("--max-weights", type=int, default=8_388_608)
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--json", type=Path)
    args = ap.parse_args()
    header, base = parse_safetensors(args.model)
    meta = {k: v for k, v in header.items() if k != "__metadata__"}
    want = [x for x in args.tensors.split(",") if x]
    bf16 = [
        k
        for k, v in sorted(
            meta.items(),
            key=lambda kv: -(kv[1]["data_offsets"][1] - kv[1]["data_offsets"][0]),
        )
        if v["dtype"] == "BF16"
    ]
    if want:
        names = want
    elif args.all:
        names = bf16
    else:
        pref = [k for k in bf16 if "weight" in k or "lm_head" in k]
        names = (pref or bf16)[:8]
    out = []
    with args.model.open("rb") as f:
        mm = mmap.mmap(f.fileno(), 0, access=mmap.ACCESS_READ)
        for name in names:
            if name not in meta:
                print(f"# missing {name}")
                continue
            v = meta[name]
            if v["dtype"] != "BF16":
                print(f"# skip {name} dtype={v['dtype']}")
                continue
            a, b = v["data_offsets"]
            n = min((b - a) // 2, args.max_weights)
            arr = np.frombuffer(mm, dtype="<u2", count=n, offset=base + a)
            r = audit_tensor(arr, name)
            del arr
            r["shape"] = v["shape"]
            out.append(r)
            c = r["codecs"]
            print(
                f"{name[:52]:52s} n={r['n']:>10,} H={r['exp_entropy']:.3f} "
                f"BF12={c['BF12+CSR']['bits']:.3f} ZP={c['ZP12+sparse']['bits']:.3f} "
                f"(lz={r['zp_line_zero_frac_global']*100:.1f}%) "
                f"ZIP3={c['ZIP3+HBM3']['bits']:.3f} DF11={c['DF11-Huff']['bits']:.3f}"
            )
        mm.close()
    if args.json:
        args.json.write_text(json.dumps(out, indent=2) + "\n")


if __name__ == "__main__":
    main()
