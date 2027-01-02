"""BX16: a fixed-width, bit-exact BF16 container for wave32 decode.

Layout, one container per tensor of n_rows x n_cols BF16 words:

  header 128 B            fixed fields, u64 offsets, crc32 of everything after it
  palette 256 B           lut[code] = exponent byte; lut[0] is the escape marker
  escape base 4 B/block   index of the block's first escape in the escape array
  digit plane 64*b B/blk  code_bits per weight, LSB first, 8 weights -> b bytes
  sign/mantissa W B       one byte per weight: (sign << 7) | mantissa
  escape array 1 B/esc    raw exponent byte of every escaped weight, weight order

code_bits b is a per-tensor constant. The palette is either a contiguous
exponent window (palette_kind 0, so a kernel can compute lut[code] as
base + code - 1 and skip the table) or an explicit frequency-ranked set
(palette_kind 1). palette_kind 2 is a whole-tensor raw fallback.

Sign and mantissa are stored verbatim, never interpreted. +0, -0, subnormals,
both infinities and every NaN payload differ only in those two fields plus the
exponent byte, and all three are stored exactly, so the container is bit-exact
for all 65536 patterns by construction.
"""
import struct
import zlib

import numpy as np

MAGIC = b"BX16"
VERSION = 1
HEADER = 128
LUT_BYTES = 256
KIND_WINDOW = 0
KIND_EXPLICIT = 1
KIND_RAW = 2
ALIGN_PLANE = 64
ALIGN_SMALL = 16

_HDR = struct.Struct("<4s9I7QI28x")
assert _HDR.size == HEADER


def _align(value, multiple):
    return (value + multiple - 1) // multiple * multiple


def split(words):
    """Split BF16 words into exponent bytes and sign/mantissa bytes."""
    words = np.asarray(words, dtype=np.uint16)
    exp = ((words >> 7) & 0xFF).astype(np.uint8)
    sm = (((words >> 8) & 0x80) | (words & 0x7F)).astype(np.uint8)
    return exp, sm


def join(exp, sm):
    """Recompose BF16 words from exponent and sign/mantissa bytes.

    A BF16 word is sign:1 | exponent:8 | mantissa:7, so the exponent field owns
    word bit 7 while the packed sign/mantissa byte keeps its sign in its own
    bit 7. OR-ing the byte in directly collides those two bits, so the sign is
    moved to word bit 15 explicitly.
    """
    exp = np.asarray(exp, dtype=np.uint16)
    sm = np.asarray(sm, dtype=np.uint16)
    return ((exp << 7) | (sm & 0x7F) | ((sm & 0x80) << 8)).astype(np.uint16)


def pack_digits(digits, b):
    """Pack a flat code array, 8 codes -> exactly b bytes, LSB first."""
    digits = np.asarray(digits, dtype=np.uint8)
    if b == 8:
        return np.ascontiguousarray(digits).tobytes()
    groups = digits.reshape(-1, 8).astype(np.uint64)
    acc = np.zeros(len(groups), dtype=np.uint64)
    for i in range(8):
        acc |= groups[:, i] << np.uint64(i * b)
    wide = acc.astype("<u8").view(np.uint8).reshape(-1, 8)
    return np.ascontiguousarray(wide[:, :b]).tobytes()


def unpack_digits(plane, b, count):
    """Inverse of pack_digits for the first `count` codes."""
    if b == 8:
        return np.frombuffer(plane, dtype=np.uint8, count=count).copy()
    groups = count // 8
    wide = np.zeros((groups, 8), dtype=np.uint8)
    wide[:, :b] = np.frombuffer(plane, dtype=np.uint8,
                                count=groups * b).reshape(groups, b)
    acc = wide.view("<u8").reshape(-1)
    mask = np.uint64((1 << b) - 1)
    out = np.empty((groups, 8), dtype=np.uint8)
    for i in range(8):
        out[:, i] = ((acc >> np.uint64(i * b)) & mask).astype(np.uint8)
    return out.reshape(-1)


def block_candidates(n_cols):
    """Block sizes a wave32 lane mapping can use, widest first."""
    out = []
    for candidate in (n_cols // 32, 512, 256, 128, 64, 32):
        if candidate >= 32 and n_cols % candidate == 0 and candidate not in out:
            out.append(candidate)
    return out


def palette_choices(hist):
    """Yield (bits, kind, base, lut, escapes) for every palette worth trying."""
    total = int(hist.sum())
    ranked = [int(e) for e in np.argsort(-hist, kind="stable") if hist[e]]
    for b in range(1, 9):
        room = (1 << b) - 1
        lut = np.zeros(LUT_BYTES, dtype=np.uint8)
        for code, e in enumerate(ranked[:room], start=1):
            lut[code] = e
        escapes = total - int(hist[ranked[:room]].sum()) if ranked else total
        yield b, KIND_EXPLICIT, 0, lut, escapes
    for b in range(1, 9):
        room = (1 << b) - 1
        start = max(range(0, 256 - room + 1),
                    key=lambda s: (int(hist[s:s + room].sum()), -s))
        lut = np.zeros(LUT_BYTES, dtype=np.uint8)
        for code in range(1, room + 1):
            lut[code] = start + code - 1
        yield b, KIND_WINDOW, start, lut, total - int(hist[start:start + room].sum())


def layout(n_rows, n_cols, block, bits, escapes):
    """Offsets and total size of a non-raw container, exactly as encode writes."""
    words = n_rows * n_cols
    n_blocks = words // block
    lut_off = HEADER
    base_off = _align(lut_off + LUT_BYTES, ALIGN_PLANE)
    digit_off = base_off + _align(4 * n_blocks, ALIGN_SMALL)
    sm_off = _align(digit_off + words * bits // 8, ALIGN_PLANE)
    esc_off = sm_off + _align(words, ALIGN_PLANE)
    total = _align(esc_off + escapes, ALIGN_PLANE)
    return {"lut": lut_off, "base": base_off, "digit": digit_off,
            "sm": sm_off, "esc": esc_off, "total": total}


def raw_size(n_rows, n_cols):
    return _align(HEADER + _align(n_rows * n_cols * 2, ALIGN_PLANE), ALIGN_PLANE)


def plan(exp, n_rows, n_cols, block_weights=None):
    """Pick the cheapest (block, bits, palette) for these exponent bytes."""
    hist = np.bincount(np.asarray(exp, dtype=np.uint8), minlength=256).astype(np.int64)
    best = None
    for block in ([block_weights] if block_weights else block_candidates(n_cols)):
        if not block or block < 32 or n_cols % block or block % 8:
            continue
        lane = block == n_cols // 32
        for bits, kind, base, lut, escapes in palette_choices(hist):
            total = layout(n_rows, n_cols, block, bits, escapes)["total"]
            # Prefer a lane-aligned block when the size difference is noise.
            key = (total - (1 if lane else 0), bits, -block)
            if best is None or key < best[0]:
                best = (key, block, bits, kind, base, lut, escapes, total)
    raw = raw_size(n_rows, n_cols)
    if best is None or raw <= best[7]:
        return {"kind": KIND_RAW, "block": 0, "bits": 0, "base": 0,
                "lut": np.zeros(LUT_BYTES, dtype=np.uint8), "escapes": 0,
                "size": raw, "n_rows": n_rows, "n_cols": n_cols, "n_blocks": 0}
    _, block, bits, kind, base, lut, escapes, total = best
    return {"kind": kind, "block": block, "bits": bits, "base": base, "lut": lut,
            "escapes": escapes, "size": total, "n_rows": n_rows,
            "n_cols": n_cols, "n_blocks": n_rows * n_cols // block}


def encode(words, n_rows, n_cols, block_weights=None):
    """Encode n_rows x n_cols BF16 words (flat, row-major) into a container."""
    words = np.asarray(words, dtype=np.uint16)
    if words.size != n_rows * n_cols:
        raise ValueError("word count does not match the declared shape")
    exp, sm = split(words)
    chosen = plan(exp, n_rows, n_cols, block_weights)
    if chosen["kind"] == KIND_RAW:
        body = np.ascontiguousarray(words, dtype="<u2").tobytes()
        body += bytes(_align(len(body), ALIGN_PLANE) - len(body))
        return _finish(chosen, body, {"sm": HEADER}, HEADER + len(body))

    block, bits, lut = chosen["block"], chosen["bits"], chosen["lut"]
    room = (1 << bits) - 1
    code_of = np.full(LUT_BYTES, -1, dtype=np.int16)
    for code in range(1, room + 1):
        code_of[lut[code]] = code
    known = code_of[exp] >= 0
    codes = np.where(known, code_of[exp], 0).astype(np.uint8)
    escaped = ~known
    if int(escaped.sum()) != chosen["escapes"]:
        raise ValueError("escape count disagrees with the plan")

    n_blocks = chosen["n_blocks"]
    base = np.zeros(n_blocks, dtype=np.uint32)
    if escaped.any():
        starts = np.arange(n_blocks) * block
        base[:] = np.cumsum(escaped)[starts] - escaped[starts]
    digits = pack_digits(codes, bits)
    esc_bytes = np.ascontiguousarray(exp[escaped]).tobytes()
    base_bytes = np.ascontiguousarray(base, dtype="<u4").tobytes()

    off = layout(n_rows, n_cols, block, bits, chosen["escapes"])
    body = bytearray(off["total"] - HEADER)
    body[off["lut"] - HEADER:off["lut"] - HEADER + LUT_BYTES] = lut.tobytes()
    body[off["base"] - HEADER:off["base"] - HEADER + len(base_bytes)] = base_bytes
    body[off["digit"] - HEADER:off["digit"] - HEADER + len(digits)] = digits
    body[off["sm"] - HEADER:off["sm"] - HEADER + sm.size] = sm.tobytes()
    body[off["esc"] - HEADER:off["esc"] - HEADER + len(esc_bytes)] = esc_bytes
    return _finish(chosen, bytes(body), off, off["total"])


def _finish(chosen, body, off, total):
    head = bytearray(HEADER)
    _HDR.pack_into(head, 0, MAGIC, VERSION, chosen["n_rows"], chosen["n_cols"],
                   chosen["block"], chosen["n_blocks"], chosen["bits"],
                   chosen["kind"], chosen["base"], chosen["escapes"],
                   off.get("base", 0), off.get("digit", 0), off.get("sm", 0),
                   off.get("esc", 0), off.get("lut", 0), total,
                   chosen["n_rows"] * chosen["n_cols"] * 2, zlib.crc32(body))
    return bytes(head) + body


def parse(container):
    """Validate a container and return its header fields plus the body."""
    if len(container) < HEADER or container[:4] != MAGIC:
        raise ValueError("not a BX16 container")
    f = _HDR.unpack_from(container, 0)
    if f[1] != VERSION:
        raise ValueError(f"unsupported version {f[1]}")
    if f[15] != len(container):
        raise ValueError("container length disagrees with its header")
    body = container[HEADER:]
    if zlib.crc32(body) != f[17]:
        raise ValueError("body checksum mismatch")
    if f[16] != 2 * f[2] * f[3]:
        raise ValueError("declared shape disagrees with raw byte count")
    return {"n_rows": f[2], "n_cols": f[3], "block": f[4], "n_blocks": f[5],
            "bits": f[6], "kind": f[7], "base": f[8], "escapes": f[9],
            "base_off": f[10], "digit_off": f[11], "sm_off": f[12],
            "esc_off": f[13], "lut_off": f[14], "total": f[15],
            "raw_bytes": f[16], "body": body}


def decode(container):
    """Decode a container back to flat row-major BF16 words."""
    f = parse(container)
    n, block, bits = f["n_rows"] * f["n_cols"], f["block"], f["bits"]
    if f["kind"] == KIND_RAW:
        return np.frombuffer(f["body"], dtype="<u2", count=n).astype(np.uint16)
    if n % block or block % 8 or n % 8:
        raise ValueError("block size is not a multiple of 8 weights")
    body = f["body"]
    lut = np.frombuffer(body, dtype=np.uint8, count=LUT_BYTES,
                        offset=f["lut_off"] - HEADER)
    base = np.frombuffer(body, dtype="<u4", count=f["n_blocks"],
                         offset=f["base_off"] - HEADER)
    codes = unpack_digits(body[f["digit_off"] - HEADER:], bits, n)
    sm = np.frombuffer(body, dtype=np.uint8, count=n, offset=f["sm_off"] - HEADER)
    escaped = codes == 0
    if int(escaped.sum()) != f["escapes"]:
        raise ValueError("escape count disagrees with the digit plane")
    exp = lut[codes]
    if escaped.any():
        esc = np.frombuffer(body, dtype=np.uint8, count=f["escapes"],
                            offset=f["esc_off"] - HEADER)
        view = escaped.reshape(-1, block)
        rank = np.cumsum(view, axis=1) - 1
        idx = (base.reshape(-1, 1) + np.where(view, rank, 0)).reshape(-1)
        if int(idx[escaped].max()) >= f["escapes"] or int(base[0]):
            raise ValueError("escape base table disagrees with the escape array")
        # Gather only at escaped positions: a block with no escapes points one
        # past the end of the array.
        exp = np.where(escaped, esc[np.where(escaped, idx, 0)], exp).astype(np.uint8)
    return join(exp, sm)
