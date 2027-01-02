#!/usr/bin/env python3
"""Read-only compressibility audit for native F8_E4M3 weights in a HaloMesh shard.

Computes 4-bit exponent histograms, Shannon entropies, optimal length-limited
canonical Huffman code lengths (max_len <= 8), per-row/per-tensor escape rates,
pair/Markov entropy checks, and estimated HMF8 container sizes without ever
modifying model files or printing raw weight bytes.
"""

from __future__ import annotations

import argparse
import hashlib
import heapq
import json
import math
from collections import Counter
from pathlib import Path
from typing import Sequence

CHUNK_BYTES = 1 << 20
EXP_SYMBOLS = 16
MAX_CODE_LEN = 8
ROW_OFFSET_BYTES = 4
HEADER_BYTES = 64
LANE_COUNT = 32
DEFAULT_BW_RANK_GBS = 243.6
DEFAULT_BW_CLUSTER_GBS = 636.0


def shannon_entropy(counts: Sequence[int]) -> float:
    total = sum(counts)
    if total == 0:
        return 0.0
    ent = 0.0
    for c in counts:
        if c:
            p = c / total
            ent -= p * math.log2(p)
    return ent


def huffman_lengths_unlimited(counts: Sequence[int]) -> list[int]:
    active = [(c, i) for i, c in enumerate(counts) if c > 0]
    n = len(counts)
    lengths = [0] * n
    if len(active) <= 1:
        for _, i in active:
            lengths[i] = 1
        return lengths
    heap: list[tuple[int, int, object]] = []
    uid = 0
    for c, i in active:
        heapq.heappush(heap, (c, uid, i))
        uid += 1
    while len(heap) > 1:
        w1, _, a = heapq.heappop(heap)
        w2, _, b = heapq.heappop(heap)
        heapq.heappush(heap, (w1 + w2, uid, (a, b)))
        uid += 1
    stack = [(heap[0][2], 0)]
    while stack:
        node, depth = stack.pop()
        if isinstance(node, int):
            lengths[node] = depth
        else:
            stack.append((node[0], depth + 1))
            stack.append((node[1], depth + 1))
    return lengths


def huffman_lengths_limited(counts: Sequence[int], max_len: int) -> list[int]:
    """Optimal length-limited prefix code via Package-Merge (Larmore-Hirschberg)."""
    n = len(counts)
    active = sorted((c, i) for i, c in enumerate(counts) if c > 0)
    lengths = [0] * n
    k = len(active)
    if k == 0:
        return lengths
    if k == 1:
        lengths[active[0][1]] = 1
        return lengths
    if (1 << max_len) < k:
        raise ValueError(f"cannot fit {k} active symbols into max_len={max_len}")

    base = [(c, (i,)) for c, i in active]
    pkgs: list[tuple[int, tuple[int, ...]]] = []
    for _ in range(max_len - 1):
        items = sorted(base + pkgs, key=lambda x: x[0])
        pkgs = [
            (items[j][0] + items[j + 1][0], items[j][1] + items[j + 1][1])
            for j in range(0, len(items) - 1, 2)
        ]
    final_items = sorted(base + pkgs, key=lambda x: x[0])
    chosen = final_items[: 2 * (k - 1)]
    for _, syms in chosen:
        for s in syms:
            lengths[s] += 1

    # Sanity check Kraft equality for optimal full tree.
    kraft = sum(1 << (max_len - l) for l in lengths if l > 0)
    assert kraft == (1 << max_len), f"Kraft mismatch: {kraft} != {1 << max_len}"
    assert max(lengths) <= max_len
    return lengths


def build_exp_lookup() -> bytes:
    return bytes((b >> 3) & 15 for b in range(256))


def build_sm_lookup() -> bytes:
    return bytes((((b >> 4) & 8) | (b & 7)) for b in range(256))


def count_bytes_table(data: bytes) -> dict[int, int]:
    return Counter(data)


def bits_for_hist(hist: Sequence[int], lengths: Sequence[int]) -> int:
    return sum(c * l for c, l in zip(hist, lengths))


def container_size_bytes(
    row_exp_bits: Sequence[int],
    k: int,
    per_row_align_bytes: int = 4,
    include_header: bool = True,
) -> tuple[int, int]:
    """Return (packed_bytes, escaped_rows) for one tensor using row-level raw escape."""
    rows = len(row_exp_bits)
    sm_bytes = (rows * k) // 2
    raw_row_exp_bytes = k // 2
    meta_bytes = (HEADER_BYTES if include_header else 0) + rows * ROW_OFFSET_BYTES
    total_exp_bytes = 0
    escaped_rows = 0
    for bits in row_exp_bits:
        coded_bytes = (bits + 7) // 8
        aligned = ((coded_bytes + per_row_align_bytes - 1) // per_row_align_bytes) * per_row_align_bytes
        if aligned >= raw_row_exp_bytes:
            total_exp_bytes += raw_row_exp_bytes
            escaped_rows += 1
        else:
            total_exp_bytes += aligned
    return meta_bytes + sm_bytes + total_exp_bytes, escaped_rows


def analyze_shard(manifest_path: Path, verify_sha256: bool) -> dict[str, object]:
    shard_dir = manifest_path.parent
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    f8_tensors = [t for t in manifest["tensors"] if t["dtype"] == "F8_E4M3"]
    tmap = {t["name"]: t for t in manifest["tensors"]}

    exp_lut = build_exp_lookup()
    sm_lut = build_sm_lookup()

    section_stats: dict[str, dict[str, object]] = {}
    for sec in ("text", "mtp"):
        section_stats[sec] = {
            "tensors": 0,
            "bytes": 0,
            "byte_hist": [0] * 256,
            "exp_hist": [0] * EXP_SYMBOLS,
            "sm_hist": [0] * 16,
            "pair_exp_hist": [0] * 256,
            "trans_hist": [[0] * EXP_SYMBOLS for _ in range(EXP_SYMBOLS)],
            "row_huff_total_bytes": 0,
            "row_huff_total_escaped_rows": 0,
            "row_huff_total_escaped_tensors": 0,
            "row_huff_lane_total_bytes": 0,
            "row_huff_lane_escaped_tensors": 0,
            "row_huff_lane36_total_bytes": 0,
            "row_huff_lane36_escaped_tensors": 0,
            "row_huff_quad12_total_bytes": 0,
            "row_huff_quad12_escaped_tensors": 0,
            "per_row_cb_sampled_rows": 0,
            "per_row_cb_sample_raw_bytes": 0,
            "per_row_cb_sample_bytes": 0,
            "per_row_cb_sample_esc_rows": 0,
            "total_rows": 0,
            "scale_bytes": 0,
            "scale_hist": [0] * 256,
            "blk32_range_sum": 0,
            "blk32_count": 0,
            "blk32_uniq_sum": 0,
            "blk32_fit2_count": 0,
            "blk32_fit3_count": 0,
            "sha_checked": 0,
            "sha_failed": 0,
            "tensor_rows": [],
            "pair_bits_sum": 0,
            "pair_count": 0,
            "exp_raw_bytes_saved_ideal_8": 0,
        }

    open_files: dict[str, object] = {}
    try:
        for t in f8_tensors:
            sec = t["section"]
            if sec not in section_stats:
                raise ValueError(f"unexpected section: {sec}")
            st = section_stats[sec]
            n, k = int(t["local_shape"][0]), int(t["local_shape"][1])
            dst = t["destination"]
            offset = int(dst["offset"])
            length = int(dst["length"])
            assert length == n * k, f"{t['name']}: length {length} != {n}*{k}"
            assert k % LANE_COUNT == 0, f"{t['name']}: k={k} not multiple of {LANE_COUNT}"

            bin_path = shard_dir / f"rank{manifest['rank']}.{sec}.bin"
            if sec not in open_files:
                open_files[sec] = open(bin_path, "rb")
            fh = open_files[sec]
            fh.seek(offset)

            # Read tensor stream in bounded chunks; accumulate per-tensor and per-row histograms.
            t_byte_hist = [0] * 256
            t_exp_hist = [0] * EXP_SYMBOLS
            t_pair_hist = [0] * 256
            t_trans = [[0] * EXP_SYMBOLS for _ in range(EXP_SYMBOLS)]
            row_exp_hists: list[list[int]] = []
            hasher = hashlib.sha256() if verify_sha256 else None

            remaining = length
            row_exp_buf = bytearray()
            row_idx = 0
            blk_range_sum = 0
            blk_uniq_sum = 0
            blk_fit2 = 0
            blk_fit3 = 0
            blk_count = 0

            while remaining > 0:
                to_read = min(CHUNK_BYTES, remaining)
                chunk = fh.read(to_read)
                if len(chunk) != to_read:
                    raise IOError(f"short read on {bin_path} for {t['name']}")
                if hasher is not None:
                    hasher.update(chunk)
                remaining -= to_read

                for byte_val, c in count_bytes_table(chunk).items():
                    t_byte_hist[byte_val] += c
                    t_exp_hist[exp_lut[byte_val]] += c
                    st["sm_hist"][sm_lut[byte_val]] += c

                row_exp_buf.extend(chunk.translate(exp_lut))
                full_rows = len(row_exp_buf) // k
                for r in range(full_rows):
                    base = r * k
                    row_exps = bytes(row_exp_buf[base : base + k])
                    rh = [row_exps.count(s) for s in range(EXP_SYMBOLS)]
                    row_exp_hists.append(rh)

                    if (row_idx & 63) == 0:
                        for j in range(0, k, 2):
                            t_pair_hist[(row_exps[j] << 4) | row_exps[j + 1]] += 1
                        for j in range(1, k):
                            t_trans[row_exps[j - 1]][row_exps[j]] += 1
                        for j in range(0, k, 32):
                            grp = row_exps[j : j + 32]
                            mn = min(grp)
                            mx = max(grp)
                            rng = mx - mn
                            blk_range_sum += rng
                            blk_uniq_sum += len(set(grp))
                            if rng <= 3:
                                blk_fit2 += 1
                            if rng <= 7:
                                blk_fit3 += 1
                            blk_count += 1
                    row_idx += 1
                del row_exp_buf[: full_rows * k]

            assert not row_exp_buf and row_idx == n

            if hasher is not None:
                st["sha_checked"] += 1
                if hasher.hexdigest() != dst["sha256"]:
                    st["sha_failed"] += 1
                    raise ValueError(f"sha256 mismatch on {t['name']}")

            # Scale partner stats (small: <= 51,200 bytes per tensor)
            sp = tmap[t["scale_partner"]]
            sdst = sp["destination"]
            sp_sec = sp["section"]
            sp_path = shard_dir / f"rank{manifest['rank']}.{sp_sec}.bin"
            if sp_sec not in open_files:
                open_files[sp_sec] = open(sp_path, "rb")
            sfh = open_files[sp_sec]
            sfh.seek(int(sdst["offset"]))
            sbytes = sfh.read(int(sdst["length"]))
            st["scale_bytes"] += len(sbytes)
            for byte_val, c in count_bytes_table(sbytes).items():
                st["scale_hist"][byte_val] += c

            # Aggregate global histograms for section
            st["tensors"] += 1
            st["bytes"] += length
            st["total_rows"] += n
            for i in range(256):
                st["byte_hist"][i] += t_byte_hist[i]
                st["pair_exp_hist"][i] += t_pair_hist[i]
            for i in range(EXP_SYMBOLS):
                st["exp_hist"][i] += t_exp_hist[i]
                for j in range(EXP_SYMBOLS):
                    st["trans_hist"][i][j] += t_trans[i][j]
            st["blk32_range_sum"] += blk_range_sum
            st["blk32_uniq_sum"] += blk_uniq_sum
            st["blk32_fit2_count"] += blk_fit2
            st["blk32_fit3_count"] += blk_fit3
            st["blk32_count"] += blk_count

            # Optimal length-limited <= 8 Huffman for this tensor
            lens_lim = huffman_lengths_limited(t_exp_hist, MAX_CODE_LEN)
            lens_unl = huffman_lengths_unlimited(t_exp_hist)

            row_exp_bits = [bits_for_hist(rh, lens_lim) for rh in row_exp_hists]
            packed_bytes, esc_rows = container_size_bytes(row_exp_bits, k, per_row_align_bytes=4)
            # Whole-tensor raw escape (bounded expansion <= HEADER_BYTES = 64 B)
            if packed_bytes >= length:
                effective_bytes = length + HEADER_BYTES
                esc_tensor = 1
            else:
                effective_bytes = packed_bytes
                esc_tensor = 0

            # Also estimate per-lane-stream overhead for wave32 parallel decoding:
            # (a) 32 * uint16_t = 64 B/row + 4 B row_base (or 64 B/row direct)
            # (b) 32 * uint8_t lane lengths + 4 B row_base = 36 B/row (padded 1B per lane, 4B row)
            # (c) 8-quad (4 lanes/stream) * uint8_t + 4 B row_base = 12 B/row
            row_coded_bytes_sum = sum((b + 7) // 8 for b in row_exp_bits)
            raw_row_exp_bytes_val = k // 2
            sm_total_bytes = (n * k) // 2

            def lane_variant(meta_per_row: int, lane_align: int) -> int:
                exp_sum = 0
                for b in row_exp_bits:
                    # Conservative worst-case rounding: up to lane_align-1 bytes per stream * streams
                    # For exact byte streams (lane_align=1), avg 0.5B * 32 = +16B padding per row.
                    streams = 32 if meta_per_row >= 36 else 8
                    cb = (b + 7) // 8 + (streams * lane_align // 2)
                    exp_sum += raw_row_exp_bytes_val if cb >= raw_row_exp_bytes_val else cb
                return HEADER_BYTES + n * meta_per_row + sm_total_bytes + exp_sum

            lane68_bytes = lane_variant(68, 1)
            st["row_huff_lane_total_bytes"] += min(lane68_bytes, length + HEADER_BYTES)
            if lane68_bytes >= length:
                st["row_huff_lane_escaped_tensors"] += 1

            lane36_bytes = lane_variant(36, 1)
            st["row_huff_lane36_total_bytes"] += min(lane36_bytes, length + HEADER_BYTES)
            if lane36_bytes >= length:
                st["row_huff_lane36_escaped_tensors"] += 1

            quad12_bytes = lane_variant(12, 1)
            st["row_huff_quad12_total_bytes"] += min(quad12_bytes, length + HEADER_BYTES)
            if quad12_bytes >= length:
                st["row_huff_quad12_escaped_tensors"] += 1
            _ = row_coded_bytes_sum

            # Per-row codebook alternative (16 nibbles = 8 B codebook + 4 B offset), sampled every 16th row
            raw_row_exp_bytes = k // 2
            for ri in range(0, len(row_exp_hists), 16):
                rh = row_exp_hists[ri]
                rl = huffman_lengths_limited(rh, MAX_CODE_LEN)
                rb = (bits_for_hist(rh, rl) + 7) // 8
                rb_aligned = ((rb + 3) // 4) * 4
                st["per_row_cb_sampled_rows"] += 1
                st["per_row_cb_sample_raw_bytes"] += k
                if 8 + rb_aligned >= raw_row_exp_bytes:
                    st["per_row_cb_sample_bytes"] += ROW_OFFSET_BYTES + raw_row_exp_bytes + raw_row_exp_bytes
                    st["per_row_cb_sample_esc_rows"] += 1
                else:
                    st["per_row_cb_sample_bytes"] += ROW_OFFSET_BYTES + raw_row_exp_bytes + 8 + rb_aligned

            st["row_huff_total_bytes"] += effective_bytes
            st["row_huff_total_escaped_rows"] += esc_rows
            st["row_huff_total_escaped_tensors"] += esc_tensor

            exp_bits_lim = bits_for_hist(t_exp_hist, lens_lim)
            exp_bits_unl = bits_for_hist(t_exp_hist, lens_unl)
            pair_h = shannon_entropy(t_pair_hist) / 2.0
            st["pair_bits_sum"] += pair_h * length
            st["pair_count"] += length
            st["exp_raw_bytes_saved_ideal_8"] += (4 * length - exp_bits_lim) // 8

            st["tensor_rows"].append(
                {
                    "name": t["name"],
                    "shape": [n, k],
                    "raw_bytes": length,
                    "packed_bytes": effective_bytes,
                    "escaped_tensor": bool(esc_tensor),
                    "escaped_rows": esc_rows,
                    "exp_entropy": round(shannon_entropy(t_exp_hist), 4),
                    "exp_huff_unl_bpw": round(exp_bits_unl / length, 4),
                    "exp_huff_8_bpw": round(exp_bits_lim / length, 4),
                    "exp_huff_8_max_len": max(lens_lim),
                    "exp_huff_unl_max_len": max(lens_unl),
                    "packed_total_bpw": round((effective_bytes * 8) / length, 4),
                    "nan_count": t_byte_hist[0x7F] + t_byte_hist[0xFF],
                    "neg_zero_count": t_byte_hist[0x80],
                    "pos_zero_count": t_byte_hist[0x00],
                    "pair_exp_h_per_w": round(pair_h, 4),
                }
            )
    finally:
        for fh in open_files.values():
            fh.close()

    # Combine text + mtp into readable summary
    def summarize_section(sec: str) -> dict[str, object]:
        st = section_stats[sec]
        total_b = int(st["bytes"])
        eh = st["exp_hist"]
        bh = st["byte_hist"]
        smh = st["sm_hist"]
        lens8 = huffman_lengths_limited(eh, MAX_CODE_LEN)
        lens_unl = huffman_lengths_unlimited(eh)
        # Markov conditional entropy H(E_i | E_{i-1}) from sampled rows
        trans = st["trans_hist"]
        trans_total = sum(sum(r) for r in trans)
        cond_ent = 0.0
        if trans_total:
            for prev_row in trans:
                rc = sum(prev_row)
                if rc:
                    cond_ent += (rc / trans_total) * shannon_entropy(prev_row)
        pair_ent = shannon_entropy(st["pair_exp_hist"]) / 2.0
        bc = int(st["blk32_count"])
        raw_saved = total_b - int(st["row_huff_total_bytes"])
        return {
            "tensors": st["tensors"],
            "rows": st["total_rows"],
            "raw_bytes": total_b,
            "sha_checked": st["sha_checked"],
            "sha_failed": st["sha_failed"],
            "nan_0x7f": bh[0x7F],
            "nan_0xff": bh[0xFF],
            "pos_zero_0x00": bh[0x00],
            "neg_zero_0x80": bh[0x80],
            "subnormals_pos": sum(bh[0x01:0x08]),
            "subnormals_neg": sum(bh[0x81:0x88]),
            "unique_bytes_used": sum(1 for c in bh if c > 0),
            "full_byte_entropy_bpw": round(shannon_entropy(bh), 4),
            "exp_entropy_bpw": round(shannon_entropy(eh), 4),
            "sm_entropy_bpw": round(shannon_entropy(smh), 4),
            "pair_exp_entropy_per_w_sampled": round(pair_ent, 4),
            "markov_cond_exp_entropy_sampled": round(cond_ent, 4),
            "global_huff_unl_exp_bpw": round(bits_for_hist(eh, lens_unl) / total_b, 4),
            "global_huff_unl_max_len": max(lens_unl),
            "global_huff_8_exp_bpw": round(bits_for_hist(eh, lens8) / total_b, 4),
            "global_huff_8_lengths": lens8,
            "exp_hist": eh,
            "sm_hist": smh,
            "scale_bytes": st["scale_bytes"],
            "scale_entropy_bpw": round(shannon_entropy(st["scale_hist"]), 4),
            "blk32_sampled": bc,
            "blk32_avg_exp_range": round(st["blk32_range_sum"] / bc, 4) if bc else 0.0,
            "blk32_avg_uniq_exps": round(st["blk32_uniq_sum"] / bc, 4) if bc else 0.0,
            "blk32_fit_2bit_frac": round(st["blk32_fit2_count"] / bc, 4) if bc else 0.0,
            "blk32_fit_3bit_frac": round(st["blk32_fit3_count"] / bc, 4) if bc else 0.0,
            "hmf8_per_tensor_cb_row_bytes": st["row_huff_total_bytes"],
            "hmf8_per_tensor_cb_row_bpw": round(st["row_huff_total_bytes"] * 8 / total_b, 4),
            "hmf8_per_tensor_cb_saved_bytes": raw_saved,
            "hmf8_per_tensor_cb_saved_pct": round(100.0 * raw_saved / total_b, 3),
            "hmf8_escaped_rows": st["row_huff_total_escaped_rows"],
            "hmf8_escaped_tensors": st["row_huff_total_escaped_tensors"],
            "hmf8_per_lane_bytes": st["row_huff_lane_total_bytes"],
            "hmf8_per_lane_bpw": round(st["row_huff_lane_total_bytes"] * 8 / total_b, 4),
            "hmf8_per_lane_escaped_tensors": st["row_huff_lane_escaped_tensors"],
            "hmf8_per_lane36_bytes": st["row_huff_lane36_total_bytes"],
            "hmf8_per_lane36_bpw": round(st["row_huff_lane36_total_bytes"] * 8 / total_b, 4),
            "hmf8_per_lane36_saved_bytes": total_b - st["row_huff_lane36_total_bytes"],
            "hmf8_per_lane36_saved_pct": round(100.0 * (total_b - st["row_huff_lane36_total_bytes"]) / total_b, 3),
            "hmf8_per_lane36_escaped_tensors": st["row_huff_lane36_escaped_tensors"],
            "hmf8_quad12_bytes": st["row_huff_quad12_total_bytes"],
            "hmf8_quad12_bpw": round(st["row_huff_quad12_total_bytes"] * 8 / total_b, 4),
            "hmf8_quad12_saved_bytes": total_b - st["row_huff_quad12_total_bytes"],
            "hmf8_quad12_saved_pct": round(100.0 * (total_b - st["row_huff_quad12_total_bytes"]) / total_b, 3),
            "hmf8_quad12_escaped_tensors": st["row_huff_quad12_escaped_tensors"],
            "hmf8_per_row_cb_sampled_rows": st["per_row_cb_sampled_rows"],
            "hmf8_per_row_cb_sample_bpw": round(
                st["per_row_cb_sample_bytes"] * 8 / st["per_row_cb_sample_raw_bytes"], 4
            )
            if st["per_row_cb_sample_raw_bytes"]
            else 0.0,
            "hmf8_per_row_cb_sample_esc_rows": st["per_row_cb_sample_esc_rows"],
            "ideal_exp_only_saved_bytes": st["exp_raw_bytes_saved_ideal_8"],
            "best_tensors": sorted(st["tensor_rows"], key=lambda x: x["packed_total_bpw"])[:5],
            "worst_tensors": sorted(st["tensor_rows"], key=lambda x: -x["packed_total_bpw"])[:5],
            "tensor_rows": st["tensor_rows"],
        }

    text_sum = summarize_section("text")
    mtp_sum = summarize_section("mtp")

    comb_raw = text_sum["raw_bytes"] + mtp_sum["raw_bytes"]
    comb_packed = text_sum["hmf8_per_tensor_cb_row_bytes"] + mtp_sum["hmf8_per_tensor_cb_row_bytes"]
    comb_saved = comb_raw - comb_packed
    text_saved_gb = text_sum["hmf8_per_tensor_cb_saved_bytes"] / 1e9
    mtp_saved_gb = mtp_sum["hmf8_per_tensor_cb_saved_bytes"] / 1e9

    return {
        "manifest": str(manifest_path),
        "rank": manifest["rank"],
        "world_size": manifest["world_size"],
        "text": text_sum,
        "mtp": mtp_sum,
        "combined_rank": {
            "raw_bytes": comb_raw,
            "packed_bytes": comb_packed,
            "saved_bytes": comb_saved,
            "saved_pct": round(100.0 * comb_saved / comb_raw, 3),
            "packed_bpw": round(comb_packed * 8 / comb_raw, 4),
        },
        "projected_3_rank_assuming_rank0_x3": {
            "text_saved_gb": round(text_saved_gb * 3, 4),
            "mtp_saved_gb": round(mtp_saved_gb * 3, 4),
            "total_saved_gb": round((text_saved_gb + mtp_saved_gb) * 3, 4),
            "text_ms_saved_per_rank_243_6gbs": round(text_saved_gb / DEFAULT_BW_RANK_GBS * 1000.0, 4),
            "mtp_ms_saved_per_rank_243_6gbs": round(mtp_saved_gb / DEFAULT_BW_RANK_GBS * 1000.0, 4),
            "text_ms_saved_cluster_636gbs": round((text_saved_gb * 3) / DEFAULT_BW_CLUSTER_GBS * 1000.0, 4),
            "mtp_ms_saved_cluster_636gbs": round((mtp_saved_gb * 3) / DEFAULT_BW_CLUSTER_GBS * 1000.0, 4),
        },
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--manifest",
        type=Path,
        default=Path("/home/user/models/sharded/deepseek-v41-1214/rank0.manifest.json"),
    )
    parser.add_argument("--no-sha256", action="store_true")
    parser.add_argument("--json-out", type=Path, default=None)
    args = parser.parse_args()

    res = analyze_shard(args.manifest, verify_sha256=not args.no_sha256)

    def print_sec(label: str, s: dict[str, object]) -> None:
        print(f"=== {label} ===")
        print(
            f"  tensors={s['tensors']} rows={s['rows']} raw={s['raw_bytes']:,} B "
            f"sha_checked={s['sha_checked']} sha_failed={s['sha_failed']}"
        )
        print(
            f"  special bytes: NaN(0x7F)={s['nan_0x7f']} NaN(0xFF)={s['nan_0xff']} "
            f"+0={s['pos_zero_0x00']} -0={s['neg_zero_0x80']} "
            f"sub+={s['subnormals_pos']} sub-={s['subnormals_neg']} "
            f"unique_bytes={s['unique_bytes_used']}/256"
        )
        print(
            f"  entropy (bpw): full_byte={s['full_byte_entropy_bpw']} "
            f"exp4={s['exp_entropy_bpw']} sm4={s['sm_entropy_bpw']} "
            f"pair_exp_sampled={s['pair_exp_entropy_per_w_sampled']} "
            f"markov_cond_sampled={s['markov_cond_exp_entropy_sampled']}"
        )
        print(
            f"  global Huff: unl={s['global_huff_unl_exp_bpw']} (max={s['global_huff_unl_max_len']}) "
            f"lim8={s['global_huff_8_exp_bpw']} lens8={s['global_huff_8_lengths']}"
        )
        print(f"  exp_hist[0..15]: {s['exp_hist']}")
        print(
            f"  scales: {s['scale_bytes']:,} B entropy={s['scale_entropy_bpw']} bpw"
        )
        print(
            f"  blk32 (sampled={s['blk32_sampled']}): avg_range={s['blk32_avg_exp_range']} "
            f"avg_uniq={s['blk32_avg_uniq_exps']} fit2bit={s['blk32_fit_2bit_frac']} "
            f"fit3bit={s['blk32_fit_3bit_frac']}"
        )
        print(
            f"  HMF8 (per-tensor CB + row-escape + 4B/row off): "
            f"{s['hmf8_per_tensor_cb_row_bytes']:,} B ({s['hmf8_per_tensor_cb_row_bpw']} bpw), "
            f"saved={s['hmf8_per_tensor_cb_saved_bytes']:,} B ({s['hmf8_per_tensor_cb_saved_pct']}%), "
            f"esc_rows={s['hmf8_escaped_rows']}/{s['rows']}, esc_tensors={s['hmf8_escaped_tensors']}/{s['tensors']}"
        )
        print(
            f"  HMF8 (32-lane +68B/row, est +16B pad): {s['hmf8_per_lane_bytes']:,} B "
            f"({s['hmf8_per_lane_bpw']} bpw), esc_tensors={s['hmf8_per_lane_escaped_tensors']}/{s['tensors']}"
        )
        print(
            f"  HMF8 (32-lane +36B/row, est +16B pad): {s['hmf8_per_lane36_bytes']:,} B "
            f"({s['hmf8_per_lane36_bpw']} bpw), saved={s['hmf8_per_lane36_saved_bytes']:,} B "
            f"({s['hmf8_per_lane36_saved_pct']}%), esc_tensors={s['hmf8_per_lane36_escaped_tensors']}/{s['tensors']}"
        )
        print(
            f"  HMF8 (8-quad +12B/row, est +4B pad): {s['hmf8_quad12_bytes']:,} B "
            f"({s['hmf8_quad12_bpw']} bpw), saved={s['hmf8_quad12_saved_bytes']:,} B "
            f"({s['hmf8_quad12_saved_pct']}%), esc_tensors={s['hmf8_quad12_escaped_tensors']}/{s['tensors']}"
        )
        print(
            f"  HMF8 (per-row CB +8B/row, sampled 1/16): "
            f"{s['hmf8_per_row_cb_sample_bpw']} bpw, "
            f"esc_rows={s['hmf8_per_row_cb_sample_esc_rows']}/{s['hmf8_per_row_cb_sampled_rows']}"
        )
        print("  best 5 tensors:")
        for row in s["best_tensors"]:
            print(
                f"    {row['name']} {row['shape']} expH={row['exp_entropy']} "
                f"h8={row['exp_huff_8_bpw']} tot={row['packed_total_bpw']} bpw "
                f"esc_rows={row['escaped_rows']} esc_t={row['escaped_tensor']}"
            )
        print("  worst 5 tensors:")
        for row in s["worst_tensors"]:
            print(
                f"    {row['name']} {row['shape']} expH={row['exp_entropy']} "
                f"h8={row['exp_huff_8_bpw']} tot={row['packed_total_bpw']} bpw "
                f"esc_rows={row['escaped_rows']} esc_t={row['escaped_tensor']}"
            )

    print_sec("TEXT (fixed trunk)", res["text"])
    print_sec("MTP", res["mtp"])
    print("=== COMBINED RANK ===")
    print(f"  {res['combined_rank']}")
    print("=== 3-RANK PROJECTION (assuming rank0 x3) ===")
    print(f"  {res['projected_3_rank_assuming_rank0_x3']}")

    if args.json_out is not None:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
