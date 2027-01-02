#!/usr/bin/env python3
"""ggufdecl.py - fail-closed GGUF v3 *declaration* parser (header only).

Scope: parses the wire header of a GGUF v3 file (magic, version, counts,
metadata key/values, tensor descriptors) and derives the data-section start.
It never interprets payload bytes unless a caller explicitly asks for a
bounded payload read through GgufFile.read_payload(), which refuses any read
that is not fully inside the file.

Supported ggml type ids are only the ones the supplied OBLITERATUS contract
declares (d65/obl_gguf_manifest.hpp:44-46, itself citing llama.cpp
gguf-py/gguf/constants.py): F32=0 (1 elem, 4 B), BF16=30 (1, 2), MXFP4=39
(32, 17).  Every other type id is refused with an explicit code instead of
being guessed, so an unsupported type can never be silently bound.

No third-party imports; deterministic; single file.
"""

from __future__ import annotations

import os
import struct
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

MAGIC = 0x46554747  # "GGUF" little endian
SUPPORTED_VERSION = 3
DEFAULT_ALIGNMENT = 32

# Wire caps.  Mirrors the hostile-input caps of the supplied parser
# (d65/obl_gguf_manifest.hpp:78-88) so this parser cannot be used to walk a
# hostile header further than the reference one allows.
MAX_METADATA_KVS = 16384
MAX_TENSORS_PER_SHARD = 8192
MAX_KEY_BYTES = 512
MAX_TENSOR_NAME_BYTES = 256
MAX_STRING_BYTES = 16 * 1024 * 1024
MAX_ARRAY_ELEMS = 2 * 1024 * 1024
MAX_ARRAY_DEPTH = 4
MAX_DIMS = 4
MAX_HEADER_BYTES = 64 * 1024 * 1024

# ggml type table: id -> (name, block_elems, block_bytes)
GGML_TYPES: Dict[int, Tuple[str, int, int]] = {
    0: ("F32", 1, 4),
    30: ("BF16", 1, 2),
    39: ("MXFP4", 32, 17),
}

VT_UINT8, VT_INT8, VT_UINT16, VT_INT16 = 0, 1, 2, 3
VT_UINT32, VT_INT32, VT_FLOAT32, VT_BOOL = 4, 5, 6, 7
VT_STRING, VT_ARRAY, VT_UINT64, VT_INT64, VT_FLOAT64 = 8, 9, 10, 11, 12

_SCALAR_FMT = {
    VT_UINT8: ("<B", 1),
    VT_INT8: ("<b", 1),
    VT_UINT16: ("<H", 2),
    VT_INT16: ("<h", 2),
    VT_UINT32: ("<I", 4),
    VT_INT32: ("<i", 4),
    VT_FLOAT32: ("<f", 4),
    VT_BOOL: ("<B", 1),
    VT_UINT64: ("<Q", 8),
    VT_INT64: ("<q", 8),
    VT_FLOAT64: ("<d", 8),
}


class GgufError(Exception):
    """Fail-closed parse error with a stable machine code."""

    def __init__(self, code: str, detail: str):
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


@dataclass
class TensorInfo:
    name: str
    dims: Tuple[int, ...]          # GGUF order: ne[0] is the fastest axis
    type_id: int
    offset: int                    # relative to the data section
    index: int = 0

    @property
    def type_name(self) -> str:
        t = GGML_TYPES.get(self.type_id)
        return t[0] if t else f"UNSUPPORTED({self.type_id})"

    @property
    def n_elements(self) -> int:
        n = 1
        for d in self.dims:
            n *= d
        return n

    def nbytes(self) -> int:
        """Byte size of the tensor payload, or raise for unsupported types."""
        t = GGML_TYPES.get(self.type_id)
        if t is None:
            raise GgufError("unsupported_type",
                            f"tensor {self.name!r} declares ggml type {self.type_id}")
        _, blk, bsz = t
        ne0 = self.dims[0] if self.dims else 1
        if ne0 % blk != 0:
            raise GgufError("bad_block_layout",
                            f"tensor {self.name!r} ne0={ne0} not a multiple of block {blk}")
        rest = 1
        for d in self.dims[1:]:
            rest *= d
        return (ne0 // blk) * bsz * rest


@dataclass
class Kv:
    key: str
    vtype: int
    value: Any = None               # scalar value, or None for arrays
    array_type: Optional[int] = None
    array_len: Optional[int] = None
    array_bytes: Optional[int] = None  # bytes consumed by the array payload
    array_first: Optional[Any] = None
    array_last: Optional[Any] = None
    array_values: Optional[List[Any]] = None   # retained only for small scalar arrays

    def describe(self) -> str:
        if self.vtype == VT_ARRAY:
            return f"array<{self.array_type}>[{self.array_len}]"
        return f"{self.vtype}:{self.value!r}"


@dataclass
class GgufHeader:
    path: str
    file_size: int
    version: int
    tensor_count: int
    kv_count: int
    alignment: int
    header_end: int
    data_offset: int
    kvs: List[Kv] = field(default_factory=list)
    tensors: List[TensorInfo] = field(default_factory=list)

    def kv(self, key: str) -> Optional[Kv]:
        for k in self.kvs:
            if k.key == key:
                return k
        return None

    def kv_value(self, key: str) -> Any:
        k = self.kv(key)
        return None if k is None else k.value

    def tensor(self, name: str) -> Optional[TensorInfo]:
        for t in self.tensors:
            if t.name == name:
                return t
        return None

    @property
    def payload_present_bytes(self) -> int:
        """Bytes of payload physically present in the file (0 when header only)."""
        return max(0, self.file_size - self.data_offset)

    @property
    def declared_payload_bytes(self) -> int:
        total = 0
        for t in self.tensors:
            total += t.nbytes()
        return total


class _Cursor:
    def __init__(self, buf: bytes, limit: int):
        self.buf = buf
        self.pos = 0
        self.limit = limit

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > self.limit:
            raise GgufError("truncated",
                            f"need {n} bytes at offset {self.pos}, limit {self.limit}")
        out = self.buf[self.pos:self.pos + n]
        self.pos += n
        return out

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self, max_bytes: int, what: str) -> str:
        n = self.u64()
        if n > max_bytes:
            raise GgufError("count_limit_exceeded",
                            f"{what} length {n} exceeds cap {max_bytes}")
        raw = self.take(n)
        try:
            return raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise GgufError("invalid_string", f"{what} is not valid utf-8: {exc}")


MAX_RETAINED_ARRAY = 8192


def _read_value(cur: _Cursor, vtype: int, depth: int, key: str):
    """Return (scalar, array_type, array_len, array_bytes, first, last, values)."""
    if vtype == VT_STRING:
        return cur.string(MAX_STRING_BYTES, f"metadata {key!r} string"), None, None, None, None, None, None
    if vtype == VT_ARRAY:
        if depth >= MAX_ARRAY_DEPTH:
            raise GgufError("invalid_array_depth", f"metadata {key!r} nests deeper than {MAX_ARRAY_DEPTH}")
        etype = cur.u32()
        count = cur.u64()
        if count > MAX_ARRAY_ELEMS:
            raise GgufError("count_limit_exceeded",
                            f"metadata {key!r} array has {count} elements, cap {MAX_ARRAY_ELEMS}")
        start = cur.pos
        first = last = None
        retain = depth == 0 and etype != VT_STRING and count <= MAX_RETAINED_ARRAY
        values: Optional[List[Any]] = [] if retain else None
        for i in range(count):
            v, _, _, _, _, _, _ = _read_value(cur, etype, depth + 1, key)
            if i == 0:
                first = v
            last = v
            if values is not None:
                values.append(v)
        return None, etype, count, cur.pos - start, first, last, values
    fmt = _SCALAR_FMT.get(vtype)
    if fmt is None:
        raise GgufError("invalid_value_type", f"metadata {key!r} declares value type {vtype}")
    raw = cur.take(fmt[1])
    val = struct.unpack(fmt[0], raw)[0]
    if vtype == VT_BOOL and val not in (0, 1):
        raise GgufError("invalid_bool", f"metadata {key!r} bool byte {val}")
    return val, None, None, None, None, None, None


def _align_up(value: int, alignment: int) -> int:
    if alignment <= 0:
        raise GgufError("bad_alignment", f"alignment {alignment} must be positive")
    return (value + alignment - 1) // alignment * alignment


def parse_header(path: str, max_header_bytes: int = MAX_HEADER_BYTES) -> GgufHeader:
    """Parse a GGUF v3 header.  Raises GgufError on any contract violation."""
    try:
        st = os.stat(path)
    except OSError as exc:
        raise GgufError("io", f"cannot stat {path}: {exc}")
    if not os.path.isfile(path):
        raise GgufError("io", f"not a regular file: {path}")
    file_size = st.st_size
    with open(path, "rb") as fh:
        buf = fh.read(min(file_size, max_header_bytes))
    if len(buf) < 24:
        raise GgufError("truncated", f"file {path} has {len(buf)} bytes, need >= 24")

    cur = _Cursor(buf, len(buf))
    magic = cur.u32()
    if magic != MAGIC:
        raise GgufError("bad_magic", f"magic 0x{magic:08x} != 0x{MAGIC:08x}")
    version = cur.u32()
    if version != SUPPORTED_VERSION:
        raise GgufError("bad_version", f"version {version} != {SUPPORTED_VERSION}")
    tensor_count = cur.u64()
    kv_count = cur.u64()
    if kv_count > MAX_METADATA_KVS:
        raise GgufError("count_limit_exceeded",
                        f"metadata kv count {kv_count} exceeds cap {MAX_METADATA_KVS}")
    if tensor_count > MAX_TENSORS_PER_SHARD:
        raise GgufError("count_limit_exceeded",
                        f"tensor count {tensor_count} exceeds cap {MAX_TENSORS_PER_SHARD}")

    kvs: List[Kv] = []
    seen_keys = set()
    alignment = DEFAULT_ALIGNMENT
    for _ in range(kv_count):
        key = cur.string(MAX_KEY_BYTES, "metadata key")
        if key in seen_keys:
            raise GgufError("duplicate_key", f"metadata key {key!r} appears twice")
        seen_keys.add(key)
        vtype = cur.u32()
        val, atype, alen, abytes, first, last, values = _read_value(cur, vtype, 0, key)
        kv = Kv(key=key, vtype=vtype, value=val, array_type=atype,
                array_len=alen, array_bytes=abytes, array_first=first,
                array_last=last, array_values=values)
        if key == "general.alignment":
            if vtype != VT_UINT32:
                raise GgufError("bad_alignment", "general.alignment is not uint32")
            alignment = val
            if alignment == 0 or (alignment & (alignment - 1)) != 0:
                raise GgufError("bad_alignment", f"general.alignment {alignment} is not a power of two")
        kvs.append(kv)

    tensors: List[TensorInfo] = []
    seen_names = set()
    for i in range(tensor_count):
        name = cur.string(MAX_TENSOR_NAME_BYTES, "tensor name")
        if name in seen_names:
            raise GgufError("duplicate_tensor", f"tensor name {name!r} appears twice")
        seen_names.add(name)
        ndim = cur.u32()
        if ndim == 0 or ndim > MAX_DIMS:
            raise GgufError("bad_dims", f"tensor {name!r} declares {ndim} dims")
        dims = tuple(cur.u64() for _ in range(ndim))
        if any(d == 0 for d in dims):
            raise GgufError("bad_dims", f"tensor {name!r} has a zero dim {dims}")
        type_id = cur.u32()
        offset = cur.u64()
        tensors.append(TensorInfo(name=name, dims=dims, type_id=type_id,
                                  offset=offset, index=i))

    header_end = cur.pos
    data_offset = _align_up(header_end, alignment)
    if data_offset > file_size:
        raise GgufError("truncated",
                        f"data section start {data_offset} is beyond file size {file_size}")
    return GgufHeader(path=path, file_size=file_size, version=version,
                      tensor_count=tensor_count, kv_count=kv_count,
                      alignment=alignment, header_end=header_end,
                      data_offset=data_offset, kvs=kvs, tensors=tensors)


def tensor_spans(hdr: GgufHeader) -> List[Tuple[TensorInfo, int, int]]:
    """(tensor, abs_lo, abs_hi) for every declared tensor, fail-closed on overflow."""
    out = []
    for t in hdr.tensors:
        n = t.nbytes()
        lo = hdr.data_offset + t.offset
        hi = lo + n
        if hi < lo:
            raise GgufError("overflow", f"tensor {t.name!r} span overflows")
        out.append((t, lo, hi))
    return out


def read_payload(path: str, lo: int, hi: int, cap: int) -> bytes:
    """Bounded payload read.  Refuses anything outside the physical file."""
    st = os.stat(path)
    if lo < 0 or hi < lo or hi > st.st_size:
        raise GgufError("payload_unavailable",
                        f"requested [{lo},{hi}) outside file size {st.st_size}")
    if hi - lo > cap:
        raise GgufError("payload_too_large", f"requested {hi - lo} bytes, cap {cap}")
    with open(path, "rb") as fh:
        fh.seek(lo)
        data = fh.read(hi - lo)
    if len(data) != hi - lo:
        raise GgufError("payload_unavailable", "short read")
    return data
