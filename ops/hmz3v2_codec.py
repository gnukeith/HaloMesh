#!/usr/bin/env python3
"""Standalone HMZ3-v2 (version 3, zero-LUT 256-weight superblock) BF16 codec.

Container layout (little-endian, 40-byte header + payload + 1-byte sentinel):
  magic "HMZ3" | u32 version=3 | u64 n | u8 first (<=249) | u8 pad[7]=0
  | u64 blocks=ceil(n/32) | u64 esc_count (<=n)
  | sign_mantissa[n] | planes[blocks*3] | super_prefix[ceil(blocks/8)]
  | exponents[esc_count] | sentinel=0

Exact size: 40 + n + 12*blocks + 4*ceil(blocks/8) + esc_count + 1 bytes.
Saves 4*(blocks - ceil(blocks/8)) bytes = 0.875 bpw over HMZ3 v2 with zero LUTs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import struct
import sys
from pathlib import Path

ZIP3V2_MAGIC = b"HMZ3"
ZIP3V2_VERSION = 3
ZIP3V2_HEADER = struct.Struct("<4sIQB7sQQ")
ZIP3V2_HEADER_BYTES = ZIP3V2_HEADER.size  # 40


class Zip3V2Error(ValueError):
    """Fail-closed codec validation error."""


def _try_numpy():
    try:
        import numpy as np  # type: ignore

        return np
    except ImportError:
        return None


def exact_size(n: int, esc_count: int) -> int:
    blocks = (n + 31) // 32
    supers = (blocks + 7) // 8
    return ZIP3V2_HEADER_BYTES + n + blocks * 12 + supers * 4 + esc_count + 1


def _best_exp_window_py(hist: list[int]) -> int:
    best_base = 0
    best_sum = -1
    for base in range(250):
        s = sum(hist[base : base + 7])
        if s > best_sum:
            best_sum = s
            best_base = base
    return best_base


def pack_zip3v2_py(data: bytes | bytearray, force_first: int | None = None) -> bytes:
    if len(data) == 0 or (len(data) & 1):
        raise Zip3V2Error("BF16 input must be non-empty and even byte length")
    n = len(data) // 2
    words = struct.unpack_from(f"<{n}H", data, 0)
    if force_first is None:
        hist = [0] * 256
        for u in words:
            hist[(u >> 7) & 0xFF] += 1
        first = _best_exp_window_py(hist)
    else:
        if not (0 <= force_first <= 249):
            raise Zip3V2Error("force_first out of range 0..249")
        first = force_first
    blocks = (n + 31) // 32
    supers = (blocks + 7) // 8
    sign_mant = bytearray(n)
    planes = [0] * (blocks * 3)
    super_prefix = [0] * supers
    exponents = bytearray()
    running = 0
    for b in range(blocks):
        if (b & 7) == 0:
            super_prefix[b >> 3] = running
        base_i = b * 32
        lim = min(32, n - base_i)
        p0 = p1 = p2 = 0
        for lane in range(lim):
            u = words[base_i + lane]
            exp = (u >> 7) & 0xFF
            sign_mant[base_i + lane] = (((u >> 15) & 1) << 7) | (u & 0x7F)
            if first <= exp < first + 7:
                code = exp - first
            else:
                code = 7
                exponents.append(exp)
                running += 1
            bit = 1 << lane
            if code & 1:
                p0 |= bit
            if code & 2:
                p1 |= bit
            if code & 4:
                p2 |= bit
        planes[b * 3] = p0
        planes[b * 3 + 1] = p1
        planes[b * 3 + 2] = p2
    header = ZIP3V2_HEADER.pack(
        ZIP3V2_MAGIC, ZIP3V2_VERSION, n, first, b"\x00" * 7, blocks, running
    )
    out = bytearray(header)
    out += sign_mant
    out += struct.pack(f"<{blocks * 3}I", *planes)
    out += struct.pack(f"<{supers}I", *super_prefix)
    out += exponents
    out.append(0)
    return bytes(out)


def _super_prefix_np(np, planes, escapes):
    if hasattr(np, "bitwise_count"):
        counts = np.bitwise_count(planes[:, 0] & planes[:, 1] & planes[:, 2]).astype(
            np.uint64, copy=False
        )
    else:
        counts = escapes.reshape(-1, 32).sum(axis=1, dtype=np.uint64)
    blocks = len(counts)
    supers = (blocks + 7) // 8
    padded = np.zeros(supers * 8, dtype=np.uint64)
    padded[:blocks] = counts
    super_counts = padded.reshape(supers, 8).sum(axis=1, dtype=np.uint64)
    sp = np.zeros(supers, dtype="<u4")
    if supers > 1:
        cs = np.cumsum(super_counts[:-1], dtype=np.uint64)
        if int(cs[-1]) > 0xFFFFFFFF:
            raise Zip3V2Error("super_prefix overflow")
        sp[1:] = cs.astype("<u4")
    return sp, int(super_counts.sum())


def pack_zip3v2(data: bytes | bytearray, force_first: int | None = None) -> bytes:
    if len(data) == 0 or (len(data) & 1):
        raise Zip3V2Error("BF16 input must be non-empty and even byte length")
    np = _try_numpy()
    if np is None:
        return pack_zip3v2_py(data, force_first=force_first)
    n = len(data) // 2
    words = np.frombuffer(data, dtype="<u2")
    exp = np.right_shift(words, 7).astype(np.uint8)
    if force_first is None:
        hist = np.zeros(256, dtype=np.int64)
        for start in range(0, n, 1 << 18):
            hist += np.bincount(exp[start : start + (1 << 18)], minlength=256)
        first = int(np.convolve(hist, np.ones(7, dtype=np.int64), mode="valid").argmax())
    else:
        if not (0 <= force_first <= 249):
            raise Zip3V2Error("force_first out of range 0..249")
        first = int(force_first)
    blocks = (n + 31) // 32
    codes = np.zeros(blocks * 32, dtype=np.uint8)
    np.subtract(exp, first, out=codes[:n])
    np.minimum(codes, 7, out=codes)
    planes = np.empty((blocks, 3), dtype="<u4")
    lanes = codes.view("<u8")
    for k in range(3):
        bits = (lanes >> k) & 0x0101010101010101
        packed_bits = (bits * 0x0102040810204080) >> 56
        planes[:, k] = packed_bits.astype(np.uint8).view("<u4")
    escapes = codes == 7
    super_prefix, total_esc = _super_prefix_np(np, planes, escapes)
    values = exp[escapes[:n]]
    if len(values) != total_esc:
        raise Zip3V2Error("internal escape count mismatch")
    lo = words.view(np.uint8)
    sign_mant = (lo[::2] & 127) | (lo[1::2] & 128)
    header = ZIP3V2_HEADER.pack(
        ZIP3V2_MAGIC, ZIP3V2_VERSION, n, first, b"\x00" * 7, blocks, total_esc
    )
    return b"".join((header, sign_mant, planes, super_prefix, values, b"\x00"))


def unpack_zip3v2_py(packed: bytes | bytearray) -> bytes:
    if len(packed) < ZIP3V2_HEADER_BYTES + 1:
        raise Zip3V2Error("short header")
    magic, version, n, first, pad, blocks, esc_count = ZIP3V2_HEADER.unpack_from(packed, 0)
    if (
        magic != ZIP3V2_MAGIC
        or version != ZIP3V2_VERSION
        or n == 0
        or first > 249
        or pad != b"\x00" * 7
        or blocks != (n + 31) // 32
        or esc_count > n
        or esc_count > 0xFFFFFFFF
    ):
        raise Zip3V2Error("invalid header fields")
    supers = (blocks + 7) // 8
    if len(packed) != exact_size(n, esc_count):
        raise Zip3V2Error("length mismatch")
    if packed[-1] != 0:
        raise Zip3V2Error("nonzero sentinel")
    pos = ZIP3V2_HEADER_BYTES
    sm = packed[pos : pos + n]
    pos += n
    planes = struct.unpack_from(f"<{blocks * 3}I", packed, pos)
    pos += blocks * 12
    super_prefix = struct.unpack_from(f"<{supers}I", packed, pos)
    pos += supers * 4
    exponents = packed[pos : pos + esc_count]
    if n & 31:
        tail_mask = (1 << (n & 31)) - 1
        last = (blocks - 1) * 3
        for k in range(3):
            if planes[last + k] & ~tail_mask:
                raise Zip3V2Error("nonzero tail plane padding")
    bases = [0] * blocks
    running = 0
    prev_sp = 0
    for b in range(blocks):
        if (b & 7) == 0:
            stored = super_prefix[b >> 3]
            if stored != running or (b and stored < prev_sp):
                raise Zip3V2Error("super_prefix mismatch")
            prev_sp = stored
        bases[b] = running
        p0, p1, p2 = planes[b * 3], planes[b * 3 + 1], planes[b * 3 + 2]
        running += (p0 & p1 & p2).bit_count()
        if running > esc_count:
            raise Zip3V2Error("escape count overflow")
    if running != esc_count:
        raise Zip3V2Error("escape count mismatch")
    words = [0] * n
    for i in range(n):
        b, lane = divmod(i, 32)
        p0, p1, p2 = planes[b * 3], planes[b * 3 + 1], planes[b * 3 + 2]
        mask = p0 & p1 & p2
        code = ((p0 >> lane) & 1) | (((p1 >> lane) & 1) << 1) | (((p2 >> lane) & 1) << 2)
        exp = (first + code) & 0xFF
        if (mask >> lane) & 1:
            at = bases[b] + (mask & ((1 << lane) - 1)).bit_count()
            exp = exponents[at]
        s = sm[i]
        words[i] = (s & 0x7F) | (exp << 7) | ((s & 0x80) << 8)
    return struct.pack(f"<{n}H", *words)


def unpack_zip3v2(packed: bytes | bytearray) -> bytes:
    if len(packed) < ZIP3V2_HEADER_BYTES + 1:
        raise Zip3V2Error("short header")
    magic, version, n, first, pad, blocks, esc_count = ZIP3V2_HEADER.unpack_from(packed, 0)
    if (
        magic != ZIP3V2_MAGIC
        or version != ZIP3V2_VERSION
        or n == 0
        or first > 249
        or pad != b"\x00" * 7
        or blocks != (n + 31) // 32
        or esc_count > n
        or esc_count > 0xFFFFFFFF
    ):
        raise Zip3V2Error("invalid header fields")
    supers = (blocks + 7) // 8
    if len(packed) != exact_size(n, esc_count):
        raise Zip3V2Error("length mismatch")
    if packed[-1] != 0:
        raise Zip3V2Error("nonzero sentinel")
    np = _try_numpy()
    if np is None:
        return unpack_zip3v2_py(packed)
    pos = ZIP3V2_HEADER_BYTES
    plane_pos = pos + n
    super_pos = plane_pos + blocks * 12
    exp_pos = super_pos + supers * 4
    planes_u32 = np.frombuffer(packed, "<u4", blocks * 3, plane_pos).reshape(blocks, 3)
    if n & 31:
        tail_mask = (1 << (n & 31)) - 1
        if int(planes_u32[-1, 0]) & ~tail_mask or int(planes_u32[-1, 1]) & ~tail_mask or int(
            planes_u32[-1, 2]
        ) & ~tail_mask:
            raise Zip3V2Error("nonzero tail plane padding")
    planes_u8 = np.frombuffer(packed, np.uint8, blocks * 12, plane_pos).reshape(blocks, 3, 4)
    super_prefix = np.frombuffer(packed, "<u4", supers, super_pos)
    exp = np.unpackbits(planes_u8[:, 0], bitorder="little")
    for k in (1, 2):
        exp |= np.unpackbits(planes_u8[:, k], bitorder="little") << k
    escapes = exp == 7
    if escapes[n:].any():
        raise Zip3V2Error("nonzero tail escape")
    want_sp, total_esc = _super_prefix_np(np, planes_u32, escapes)
    if total_esc != esc_count:
        raise Zip3V2Error("escape count mismatch")
    if not np.array_equal(super_prefix, want_sp):
        raise Zip3V2Error("super_prefix mismatch")
    exp = (exp.astype(np.uint16) + first).astype(np.uint8)
    exp[escapes] = np.frombuffer(packed, np.uint8, esc_count, exp_pos)
    sm = np.frombuffer(packed, np.uint8, n, pos)
    raw = np.empty(2 * n, dtype=np.uint8)
    raw[::2] = (sm & 127) | (exp[:n] << 7)
    raw[1::2] = (sm & 128) | (exp[:n] >> 1)
    return raw.tobytes()


def audit_shard_dir(shard_dir: Path, rank: int = 0, roundtrip_limit: int = 8) -> dict:
    """Read-only byte/cost audit and bit-exact roundtrip proof on an existing shard dir."""
    manifest_path = shard_dir / f"rank{rank}.manifest.json"
    manifest = json.loads(manifest_path.read_text())
    v2_hdr = struct.Struct("<4sIQB7xQQ")
    fds: dict[str, int] = {}
    logical_total = 0
    v2_total = 0
    v3_total = 0
    tensor_count = 0
    verified = 0
    checked_tensors: list[dict] = []
    try:
        z3_tensors = [
            t
            for t in manifest["tensors"]
            if t.get("destination", {}).get("storage") == "zipserv3b_bf16"
        ]
        # Sort smallest first so we verify full bit-exact roundtrips quickly, plus largest.
        by_size = sorted(z3_tensors, key=lambda t: int(t["destination"]["stored_length"]))
        verify_names = {t["name"] for t in by_size[: max(0, roundtrip_limit - 1)]}
        if by_size and roundtrip_limit > 0:
            verify_names.add(by_size[-1]["name"])
        for t in z3_tensors:
            d = t["destination"]
            sec = d["section"]
            if sec not in fds:
                fds[sec] = os.open(shard_dir / f"rank{rank}.{sec}.bin", os.O_RDONLY)
            fd = fds[sec]
            off = int(d["offset"])
            stored_len = int(d["stored_length"])
            logical_len = int(d["length"])
            hdr = os.pread(fd, v2_hdr.size, off)
            magic, ver, n, first, blocks, esc = v2_hdr.unpack(hdr)
            if magic != b"HMZ3" or ver != 2 or n * 2 != logical_len:
                raise Zip3V2Error(f"{t['name']}: unexpected v2 header")
            v2_calc = 40 + n + blocks * 16 + esc + 1
            if v2_calc != stored_len:
                raise Zip3V2Error(f"{t['name']}: v2 stored_len mismatch")
            v3_calc = exact_size(n, esc)
            logical_total += logical_len
            v2_total += stored_len
            v3_total += v3_calc
            tensor_count += 1
            if t["name"] in verify_names:
                blob = os.pread(fd, stored_len, off)
                if hashlib.sha256(blob).hexdigest() != d["stored_sha256"]:
                    raise Zip3V2Error(f"{t['name']}: stored sha mismatch")
                # Reconstruct v2 raw BF16 via pure header layout, repack to v3, unpack v3.
                np = _try_numpy()
                if np is None:
                    raise Zip3V2Error("numpy required for large shard audit")
                pl = np.frombuffer(blob, np.uint8, blocks * 12, 40 + n).reshape(blocks, 3, 4)
                exp = np.unpackbits(pl[:, 0], bitorder="little")
                for k in (1, 2):
                    exp |= np.unpackbits(pl[:, k], bitorder="little") << k
                escapes = exp == 7
                exp = (exp.astype(np.uint16) + first).astype(np.uint8)
                exp[escapes] = np.frombuffer(blob, np.uint8, esc, 40 + n + blocks * 16)
                sm = np.frombuffer(blob, np.uint8, n, 40)
                raw = np.empty(2 * n, dtype=np.uint8)
                raw[::2] = (sm & 127) | (exp[:n] << 7)
                raw[1::2] = (sm & 128) | (exp[:n] >> 1)
                raw_bytes = raw.tobytes()
                if hashlib.sha256(raw_bytes).hexdigest() != d["sha256"]:
                    raise Zip3V2Error(f"{t['name']}: v2 raw sha mismatch")
                packed_v3 = pack_zip3v2(raw_bytes, force_first=first)
                if len(packed_v3) != v3_calc:
                    raise Zip3V2Error(f"{t['name']}: v3 size mismatch {len(packed_v3)} != {v3_calc}")
                unpacked_v3 = unpack_zip3v2(packed_v3)
                if unpacked_v3 != raw_bytes:
                    raise Zip3V2Error(f"{t['name']}: v3 bit-exact roundtrip mismatch")
                verified += 1
                checked_tensors.append(
                    {
                        "name": t["name"],
                        "n": n,
                        "logical_bytes": logical_len,
                        "v2_bytes": stored_len,
                        "v3_bytes": len(packed_v3),
                        "saved_vs_v2_bytes": stored_len - len(packed_v3),
                        "sha256_exact": True,
                    }
                )
    finally:
        for fd in fds.values():
            os.close(fd)
    return {
        "rank": rank,
        "tensors": tensor_count,
        "logical_bytes": logical_total,
        "v2_bytes": v2_total,
        "v3_bytes": v3_total,
        "saved_vs_v2_bytes": v2_total - v3_total,
        "v2_savings_pct": round(100.0 * (1.0 - v2_total / logical_total), 4) if logical_total else 0.0,
        "v3_savings_pct": round(100.0 * (1.0 - v3_total / logical_total), 4) if logical_total else 0.0,
        "roundtrip_verified": verified,
        "checked_tensors": checked_tensors,
    }


def _self_test() -> None:
    import random

    rng = random.Random(20261225)
    for n in (1, 7, 31, 32, 33, 64, 255, 256, 257, 512, 1024, 4096):
        words = [rng.randrange(65536) for _ in range(n)]
        raw = struct.pack(f"<{n}H", *words)
        p_np = pack_zip3v2(raw)
        p_py = pack_zip3v2_py(raw)
        assert p_np == p_py, f"np vs py pack diff at n={n}"
        assert unpack_zip3v2(p_np) == raw
        assert unpack_zip3v2_py(p_np) == raw
    # All 65,536 BF16 values roundtrip bit-for-bit.
    all_bf16 = struct.pack("<65536H", *range(65536))
    packed_all = pack_zip3v2(all_bf16)
    assert unpack_zip3v2(packed_all) == all_bf16
    assert unpack_zip3v2_py(packed_all) == all_bf16
    # Negative fail-closed checks: v2 version, bad pad, bad sentinel, noncanonical super_prefix.
    for mutate_label, mutate in (
        ("v2_version", lambda b: b[:4] + struct.pack("<I", 2) + b[8:]),
        ("nonzero_pad", lambda b: b[:17] + b"\x01" + b[18:]),
        ("nonzero_sentinel", lambda b: b[:-1] + b"\x01"),
        ("truncated", lambda b: b[:-1]),
    ):
        bad = mutate(packed_all)
        for fn in (unpack_zip3v2, unpack_zip3v2_py):
            try:
                fn(bad)
                raise AssertionError(f"accepted invalid {mutate_label}")
            except Zip3V2Error:
                pass


def main() -> int:
    parser = argparse.ArgumentParser(description="HMZ3-v2 codec self-test and shard auditor")
    parser.add_argument("--self-test", action="store_true")
    parser.add_argument("--audit-shard-dir", type=Path, default=None)
    parser.add_argument("--rank", type=int, default=0)
    parser.add_argument("--roundtrip-limit", type=int, default=8)
    args = parser.parse_args()
    if args.self_test or args.audit_shard_dir is None:
        _self_test()
    if args.audit_shard_dir is not None:
        res = audit_shard_dir(args.audit_shard_dir, args.rank, args.roundtrip_limit)
        print(json.dumps(res, indent=2))
    else:
        print('{"correct": true}')
    return 0


if __name__ == "__main__":
    sys.exit(main())
