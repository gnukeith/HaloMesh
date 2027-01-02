"""Track D — OBLITERATUS NemoChonk-Flash GGUF coverage.

The admission contract is read from the assigned source
(cycle/d65/obl_gguf_manifest.hpp) and re-implemented here as an independent
checker.  Only header bytes are parsed; no tensor payload byte is read.
"""
from __future__ import annotations

import os
import re
import struct

# ---- constants transcribed from obl_gguf_manifest.hpp (line numbers cited) --
GGUF_MAGIC = 0x46554747          # :68
GGUF_VERSION = 3                 # :69
DEFAULT_ALIGNMENT = 32           # :70
MAX_ALIGNMENT = 1 << 20          # :77
MAX_DIMS = 4                     # :78
MAX_ARRAY_DEPTH = 4              # :79
MAX_METADATA_KVS = 16384         # :81
MAX_TENSORS_PER_SHARD = 8192     # :82
MAX_KEY_BYTES = 512              # :83
MAX_TENSOR_NAME_BYTES = 256      # :84
MAX_STRING_BYTES = 16 << 20      # :85
MAX_ARRAY_ELEMS = 2 << 20        # :86

EXPECTED_BLOCK_COUNT = 52        # :89
EXPECTED_CONTEXT_LENGTH = 1048576  # :90
EXPECTED_TEXT_SHARDS = 6         # :91
EXPECTED_TEXT_TENSORS = 1348     # :92
EXPECTED_TEXT_BF16 = 506         # :93
EXPECTED_TEXT_F32 = 770          # :94
EXPECTED_TEXT_MXFP4 = 72         # :95
EXPECTED_MXFP4_UP = 36           # :96
EXPECTED_MXFP4_DOWN = 36         # :97
EXPECTED_TEXT_BF16_BYTES = 32500875264      # :98
EXPECTED_TEXT_F32_BYTES = 439603532         # :99
EXPECTED_TEXT_MXFP4_BYTES = 215620780032    # :100
EXPECTED_TEXT_PAYLOAD_BYTES = 248561258828  # :101
EXPECTED_TEXT_FILE_BYTES = 248580531456     # :102
EXPECTED_MXFP4_SLAB_BYTES = 2994733056      # :103
EXPECTED_MMPROJ_TENSORS = 277    # :105
EXPECTED_MMPROJ_BF16 = 212       # :106
EXPECTED_MMPROJ_F32 = 65         # :107
EXPECTED_MMPROJ_BF16_BYTES = 3358064640     # :108
EXPECTED_MMPROJ_F32_BYTES = 72456192        # :109
EXPECTED_MMPROJ_PAYLOAD_BYTES = 3430520832  # :110
EXPECTED_MMPROJ_FILE_BYTES = 3430539264     # :111
EXPECTED_TEXT_DATA_OFFSETS = [19183840, 1248, 1216, 1248, 26496, 51584]  # :115-118
EXPECTED_MMPROJ_DATA_OFFSET = 18432         # :119
EXPECTED_TEXT_ARCH = "nemochonk"            # :120
EXPECTED_MMPROJ_ARCH = "clip"               # :121
MXFP4_BLOCK_ELEMS = 32           # :123
MXFP4_BLOCK_BYTES = 17           # :124
ROUTED_LATENT = 1536             # :125
ROUTED_INTER = 7168              # :126
ROUTED_EXPERTS = 512             # :127
EXPECTED_MOE_LAYER_IDS = [3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21,
                           23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37, 38,
                           40, 41, 42, 44, 45, 46, 48, 49]           # :131-137
ROUTED_SLABS_PER_SHARD = 15      # :494
ROUTED_SLAB_SHARDS = 5           # :495

TYPE_LAYOUT = {0: ("F32", 1, 4), 30: ("BF16", 1, 2), 39: ("MXFP4", 32, 17)}  # :178-183, :286-304

VT = {0: "u8", 1: "i8", 2: "u16", 3: "i16", 4: "u32", 5: "i32", 6: "f32",
      7: "bool", 8: "str", 9: "arr", 10: "u64", 11: "i64", 12: "f64"}
SCALAR_SIZE = {0: 1, 1: 1, 2: 2, 3: 2, 4: 4, 5: 4, 6: 4, 7: 1, 10: 8, 11: 8, 12: 8}


# ---- zero-splicing rule, transcribed from is_forbidden_mtp_ident (:557-582) --
def _is_ident_token_char(c):
    return c.isalnum()


def _is_ident_separator(c):
    return c in "._-"


def _parse_exact_blk_layer_token(s, i):
    """blk.<digits>. with a literal trailing dot; idx must be < 52."""
    j = i + 4
    k = j
    while k < len(s) and s[k].isdigit():
        k += 1
    if k == j:
        return False
    if k >= len(s) or s[k] != ".":
        return False
    if s[j] == "0" and k - j > 1:
        return False          # leading-zero numeric alias fails closed
    idx = int(s[j:k])
    return idx < EXPECTED_BLOCK_COUNT


def is_forbidden_mtp_ident(s):
    low = s.lower()
    if low.startswith("mtp") or "mtp_" in low or ".mtp" in low or "_mtp" in low \
            or "-mtp" in low or "nextn" in low:
        return True
    for i in range(0, len(s) - 3):
        if low[i] == "b" and low[i + 1] == "l" and low[i + 2] == "k" and s[i + 3] == ".":
            if i > 0:
                prev = s[i - 1]
                if _is_ident_token_char(prev):
                    continue
                if not _is_ident_separator(prev):
                    return True
            if not _parse_exact_blk_layer_token(s, i):
                return True
    return False


# ------------------------------------------------------------------ parsing
class Reader:
    def __init__(self, buf, pos=0):
        self.b = buf
        self.o = pos

    def u32(self):
        v = struct.unpack_from("<I", self.b, self.o)[0]
        self.o += 4
        return v

    def u64(self):
        v = struct.unpack_from("<Q", self.b, self.o)[0]
        self.o += 8
        return v

    def raw(self, n):
        v = self.b[self.o:self.o + n]
        self.o += n
        return v


def _read_value(r, t, depth=0):
    """Return (summary, ok).  Arrays are summarised, never materialised."""
    if t in SCALAR_SIZE:
        raw = r.raw(SCALAR_SIZE[t])
        if t == 7:
            return (raw[0] in (0, 1), raw[0] in (0, 1))
        if t in (6,):
            return (struct.unpack("<f", raw)[0], True)
        if t == 12:
            return (struct.unpack("<d", raw)[0], True)
        if t in (1, 3, 5, 11):
            return (int.from_bytes(raw, "little", signed=True), True)
        return (int.from_bytes(raw, "little"), True)
    if t == 8:
        n = r.u64()
        if n > MAX_STRING_BYTES:
            return (None, False)
        return (r.raw(n).decode("utf-8", "replace"), True)
    if t == 9:
        if depth + 1 > MAX_ARRAY_DEPTH:
            return (None, False)
        et = r.u32()
        n = r.u64()
        if n > MAX_ARRAY_ELEMS:
            return (None, False)
        if et in SCALAR_SIZE:
            r.raw(n * SCALAR_SIZE[et])
            return (("array", VT.get(et, et), n), True)
        if et == 8:
            total = 0
            for _ in range(n):
                ln = r.u64()
                if ln > MAX_STRING_BYTES:
                    return (None, False)
                r.raw(ln)
                total += ln
            return (("array", "str", n, total), True)
        if et == 9:
            for _ in range(n):
                v, ok = _read_value(r, 9, depth + 1)
                if not ok:
                    return (None, False)
            return (("array", "arr", n), True)
        return (None, False)
    return (None, False)


def parse_gguf(path):
    size = os.path.getsize(path)
    with open(path, "rb") as fh:
        buf = fh.read()
    out = {"path": path, "file_size": size, "errors": []}
    if len(buf) < 24:
        out["errors"].append("truncated")
        return out
    r = Reader(buf, 4)
    magic = struct.unpack_from("<I", buf, 0)[0]
    if magic != GGUF_MAGIC:
        out["errors"].append("bad_magic")
        return out
    ver = r.u32()
    if ver != GGUF_VERSION:
        out["errors"].append("bad_version")
    nt = r.u64()
    nkv = r.u64()
    if nkv > MAX_METADATA_KVS:
        out["errors"].append("count_limit_exceeded(metadata_kv)")
    if nt > MAX_TENSORS_PER_SHARD:
        out["errors"].append("count_limit_exceeded(tensors)")
    kvs = {}
    for _ in range(nkv):
        klen = r.u64()
        if klen > MAX_KEY_BYTES:
            out["errors"].append("count_limit_exceeded(key_bytes)")
            return out
        key = r.raw(klen).decode("utf-8", "replace")
        if key in kvs:
            out["errors"].append("duplicate_key:%s" % key)
        t = r.u32()
        if t not in VT:
            out["errors"].append("invalid_value_type")
            return out
        val, ok = _read_value(r, t)
        if not ok:
            out["errors"].append("invalid_value:%s" % key)
            return out
        kvs[key] = (VT[t], val)
    tensors = []
    for _ in range(nt):
        nlen = r.u64()
        if nlen > MAX_TENSOR_NAME_BYTES:
            out["errors"].append("count_limit_exceeded(tensor_name_bytes)")
            return out
        name = r.raw(nlen).decode("utf-8", "replace")
        nd = r.u32()
        if nd > MAX_DIMS or nd == 0:
            out["errors"].append("bad_dims:%s" % name)
            return out
        dims = [r.u64() for _ in range(nd)]
        ty = r.u32()
        off = r.u64()
        tensors.append({"name": name, "dims": dims, "type": ty, "offset": off})
    align = DEFAULT_ALIGNMENT
    if "general.alignment" in kvs:
        a = kvs["general.alignment"][1]
        if isinstance(a, int) and a > 0 and (a & (a - 1)) == 0 and a <= MAX_ALIGNMENT:
            align = a
        else:
            out["errors"].append("bad_alignment")
    end = r.o
    data_offset = (end + align - 1) & ~(align - 1)
    out.update({
        "version": ver, "tensor_count": nt, "kv_count": nkv, "kvs": kvs,
        "tensors": tensors, "header_end": end, "alignment": align,
        "data_offset": data_offset,
        "header_only": size == data_offset,
        "payload_bytes_present": max(0, size - data_offset),
    })
    return out


def tensor_bytes(t):
    lay = TYPE_LAYOUT.get(t["type"])
    if lay is None:
        return None
    _, be, bb = lay
    n = 1
    for d in t["dims"]:
        n *= d
    if n % be:
        return None
    return (n // be) * bb


def routed_slab_ordinal(layer, kind):
    if kind not in ("up", "down"):
        return None
    if layer not in EXPECTED_MOE_LAYER_IDS:
        return None
    return EXPECTED_MOE_LAYER_IDS.index(layer) * 2 + (0 if kind == "up" else 1)


def expected_routed_slab_pin(layer, kind):
    o = routed_slab_ordinal(layer, kind)
    if o is None:
        return None
    shard = o // ROUTED_SLABS_PER_SHARD
    in_shard = o - shard * ROUTED_SLABS_PER_SHARD
    return shard, in_shard * EXPECTED_MXFP4_SLAB_BYTES


ROUTE_RE = re.compile(r"^blk\.(\d+)\.ffn_(up|down)_exps\.weight$")
