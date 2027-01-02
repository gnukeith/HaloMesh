"""Pure-Python/NumPy atomic Safetensors I/O with IEEE-754 BF16 exactness and SHA-256 verification.

Zero pickle, zero external dependencies beyond NumPy + stdlib. Seamlessly bridges to
PyTorch tensors when torch is available while remaining fully runnable on CPU-only
Python+NumPy validation hosts.
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import sys
import tempfile
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

_MAX_HEADER_BYTES = 64 * 1024 * 1024


def require(condition: bool, message: str) -> None:
    if not condition:
        raise ValueError(message)


def sha256_bytes(data: bytes | bytearray | memoryview) -> str:
    return hashlib.sha256(data).hexdigest()


def sha256_file(path: Path | str) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fp32_to_bf16_u16(arr: np.ndarray) -> np.ndarray:
    """Convert FP32 array to IEEE-754 BF16 stored as little-endian uint16 (RNE)."""
    x = np.ascontiguousarray(arr, dtype=np.float32)
    u32 = x.view(np.uint32)
    # Preserve quiet NaNs; round-to-nearest-even for all finite and infinite values.
    is_nan = (u32 & np.uint32(0x7FFFFFFF)) > np.uint32(0x7F800000)
    lsb = (u32 >> np.uint32(16)) & np.uint32(1)
    rounded = u32 + np.uint32(0x7FFF) + lsb
    out = (rounded >> np.uint32(16)).astype(np.uint16)
    if np.any(is_nan):
        out = np.where(is_nan, ((u32 >> np.uint32(16)) | np.uint32(0x0040)).astype(np.uint16), out)
    return np.ascontiguousarray(out, dtype=np.uint16)


def bf16_u16_to_fp32(u16: np.ndarray) -> np.ndarray:
    """Expand BF16 raw uint16 bits losslessly into FP32."""
    raw = np.ascontiguousarray(u16, dtype=np.uint16)
    u32 = raw.astype(np.uint32) << np.uint32(16)
    return np.ascontiguousarray(u32.view(np.float32), dtype=np.float32)


def bf16_round_fp32(arr: np.ndarray) -> np.ndarray:
    """Round FP32 values through BF16 (exact RNE) and return FP32."""
    return bf16_u16_to_fp32(fp32_to_bf16_u16(arr))


def bf16_u16_isfinite(u16: np.ndarray) -> bool:
    raw = np.ascontiguousarray(u16, dtype=np.uint16)
    return bool(np.all((raw & np.uint16(0x7F80)) != np.uint16(0x7F80)))


class RawTensor:
    """Typed Safetensors tensor payload (supports BF16 without requiring torch)."""

    __slots__ = ("dtype", "shape", "data")

    def __init__(self, dtype: str, shape: tuple[int, ...], data: np.ndarray) -> None:
        require(dtype in _ST_SPECS, f"unsupported safetensors dtype {dtype!r}")
        np_dt, _ = _ST_SPECS[dtype]
        arr = np.ascontiguousarray(data, dtype=np_dt)
        require(tuple(arr.shape) == tuple(shape), f"shape mismatch: {arr.shape} vs {shape}")
        if dtype == "BF16":
            require(bf16_u16_isfinite(arr), "nonfinite BF16 tensor")
        elif dtype == "F32":
            require(bool(np.all(np.isfinite(arr))), "nonfinite F32 tensor")
        self.dtype = dtype
        self.shape = tuple(int(d) for d in shape)
        self.data = arr

    def as_fp32(self) -> np.ndarray:
        if self.dtype == "BF16":
            return bf16_u16_to_fp32(self.data)
        return np.ascontiguousarray(self.data, dtype=np.float32)

    def raw_bytes(self) -> bytes:
        return self.data.tobytes(order="C")

    @property
    def nbytes(self) -> int:
        _, elem_size = _ST_SPECS[self.dtype]
        return math.prod(self.shape) * elem_size


_ST_SPECS: dict[str, tuple[np.dtype, int]] = {
    "BF16": (np.dtype("<u2"), 2),
    "F32": (np.dtype("<f4"), 4),
    "I32": (np.dtype("<i4"), 4),
    "I64": (np.dtype("<i8"), 8),
    "U8": (np.dtype("u1"), 1),
}


def as_raw_tensor(value: Any, *, dtype: str | None = None) -> RawTensor:
    """Convert RawTensor, NumPy ndarray, or PyTorch tensor into validated RawTensor."""
    if isinstance(value, RawTensor):
        if dtype is not None and value.dtype != dtype:
            if dtype == "BF16":
                return RawTensor("BF16", value.shape, fp32_to_bf16_u16(value.as_fp32()))
            if dtype == "F32":
                return RawTensor("F32", value.shape, value.as_fp32())
            np_dt, _ = _ST_SPECS[dtype]
            return RawTensor(dtype, value.shape, value.data.astype(np_dt))
        return value

    if isinstance(value, np.ndarray):
        if dtype == "BF16":
            if value.dtype == np.uint16:
                return RawTensor("BF16", value.shape, value)
            return RawTensor("BF16", value.shape, fp32_to_bf16_u16(value.astype(np.float32)))
        if dtype is not None:
            np_dt, _ = _ST_SPECS[dtype]
            return RawTensor(dtype, value.shape, value.astype(np_dt))
        if value.dtype == np.float32:
            return RawTensor("F32", value.shape, value)
        if value.dtype == np.int32:
            return RawTensor("I32", value.shape, value)
        if value.dtype == np.int64:
            return RawTensor("I64", value.shape, value)
        if value.dtype == np.uint8:
            return RawTensor("U8", value.shape, value)
        raise ValueError(f"unsupported numpy dtype {value.dtype!r}; pass explicit dtype")

    # Optional PyTorch tensor without importing torch globally.
    if hasattr(value, "detach") and hasattr(value, "cpu") and hasattr(value, "dtype"):
        t = value.detach().cpu().contiguous()
        t_dtype_str = str(t.dtype)
        shape = tuple(int(s) for s in t.shape)
        if t_dtype_str == "torch.bfloat16":
            import torch  # local import only when value is a torch.Tensor

            raw_u8 = t.view(torch.uint8).numpy()
            arr = np.frombuffer(raw_u8.tobytes(), dtype="<u2").reshape(shape).copy()
            rt = RawTensor("BF16", shape, arr)
        elif t_dtype_str == "torch.float32":
            rt = RawTensor("F32", shape, t.numpy().copy())
        elif t_dtype_str == "torch.int32":
            rt = RawTensor("I32", shape, t.numpy().copy())
        elif t_dtype_str == "torch.int64":
            rt = RawTensor("I64", shape, t.numpy().copy())
        elif t_dtype_str == "torch.uint8":
            rt = RawTensor("U8", shape, t.numpy().copy())
        else:
            raise ValueError(f"unsupported torch dtype {t.dtype!r}")
        return as_raw_tensor(rt, dtype=dtype)

    raise TypeError(f"unsupported tensor type {type(value).__name__}")


def raw_tensor_to_torch(rt: RawTensor) -> Any:
    """Convert RawTensor into an exact CPU torch.Tensor (requires torch)."""
    import torch

    raw = bytearray(rt.raw_bytes())
    if rt.dtype == "BF16":
        return torch.frombuffer(raw, dtype=torch.bfloat16, count=math.prod(rt.shape)).reshape(rt.shape).clone()
    if rt.dtype == "F32":
        return torch.frombuffer(raw, dtype=torch.float32, count=math.prod(rt.shape)).reshape(rt.shape).clone()
    if rt.dtype == "I32":
        return torch.frombuffer(raw, dtype=torch.int32, count=math.prod(rt.shape)).reshape(rt.shape).clone()
    if rt.dtype == "I64":
        return torch.frombuffer(raw, dtype=torch.int64, count=math.prod(rt.shape)).reshape(rt.shape).clone()
    if rt.dtype == "U8":
        return torch.frombuffer(raw, dtype=torch.uint8, count=math.prod(rt.shape)).reshape(rt.shape).clone()
    raise ValueError(f"unsupported dtype {rt.dtype!r}")


def write_safetensors(
    path: Path | str,
    tensors: Mapping[str, Any],
    *,
    metadata: Mapping[str, str] | None = None,
) -> int:
    """Write standard Safetensors file atomically (O_EXCL + fsync + mode 0600)."""
    require(sys.byteorder == "little", "little-endian host required")
    require(bool(tensors), "cannot write empty safetensors file")

    header: dict[str, Any] = {}
    if metadata:
        header["__metadata__"] = {str(k): str(v) for k, v in metadata.items()}

    payload_chunks: list[bytes] = []
    offset = 0
    for key in sorted(tensors):
        require(key != "__metadata__", "reserved safetensors key")
        rt = as_raw_tensor(tensors[key])
        raw = rt.raw_bytes()
        expected_len = rt.nbytes
        require(len(raw) == expected_len, f"byte length mismatch for {key}")
        header[key] = {
            "dtype": rt.dtype,
            "shape": list(rt.shape),
            "data_offsets": [offset, offset + expected_len],
        }
        payload_chunks.append(raw)
        offset += expected_len

    header_bytes = json.dumps(header, separators=(",", ":"), sort_keys=True).encode("utf-8")
    require(len(header_bytes) < _MAX_HEADER_BYTES, "safetensors header exceeds size cap")
    out_path = Path(path)
    with out_path.open("xb") as f:
        f.write(struct.pack("<Q", len(header_bytes)))
        f.write(header_bytes)
        for chunk in payload_chunks:
            f.write(chunk)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(out_path, 0o600)
    return 8 + len(header_bytes) + offset


def read_safetensors(path: Path | str) -> tuple[dict[str, RawTensor], dict[str, str]]:
    """Read and strictly validate a Safetensors file into RawTensors (zero pickle)."""
    require(sys.byteorder == "little", "little-endian host required")
    file_path = Path(path)
    require(not file_path.is_symlink(), "symlinked safetensors file forbidden")
    data = file_path.read_bytes()
    require(len(data) >= 8, "truncated safetensors file")
    header_len = struct.unpack_from("<Q", data, 0)[0]
    require(0 < header_len < _MAX_HEADER_BYTES and 8 + header_len <= len(data), "bad safetensors header")
    header = json.loads(data[8 : 8 + header_len].decode("utf-8"))
    require(isinstance(header, dict), "invalid safetensors header json")

    meta = header.pop("__metadata__", {})
    require(isinstance(meta, dict), "invalid safetensors metadata")
    data_start = 8 + header_len
    data_len = len(data) - data_start

    spans: list[tuple[int, int, str]] = []
    tensors: dict[str, RawTensor] = {}
    for key, info in header.items():
        require(isinstance(info, dict), f"bad tensor header for {key}")
        st_dtype = info["dtype"]
        shape = tuple(int(s) for s in info["shape"])
        begin, end = info["data_offsets"]
        require(st_dtype in _ST_SPECS, f"unsupported safetensors dtype {st_dtype!r}")
        np_dt, elem_size = _ST_SPECS[st_dtype]
        count = math.prod(shape)
        expected_len = count * elem_size
        require(
            type(begin) is int
            and type(end) is int
            and 0 <= begin <= end <= data_len
            and (end - begin) == expected_len,
            f"bad data_offsets for {key}",
        )
        spans.append((begin, end, key))
        arr = np.frombuffer(data, dtype=np_dt, count=count, offset=data_start + begin).reshape(shape).copy()
        tensors[key] = RawTensor(st_dtype, shape, arr)

    spans.sort()
    cursor = 0
    for begin, end, key in spans:
        require(begin == cursor, f"gap or overlap in safetensors layout at {key}")
        cursor = end
    require(cursor == data_len, "trailing bytes in safetensors payload")
    return tensors, {str(k): str(v) for k, v in meta.items()}


def read_safetensors_selected(
    path: Path | str,
    keys: Sequence[str],
) -> tuple[dict[str, RawTensor], dict[str, str]]:
    """Read only selected tensor keys without loading untouched shards/payloads."""
    require(sys.byteorder == "little", "little-endian host required")
    require(bool(keys), "keys must be non-empty")
    file_path = Path(path)
    require(not file_path.is_symlink(), "symlinked safetensors file forbidden")
    file_size = file_path.stat().st_size
    require(file_size >= 8, "truncated safetensors file")

    with file_path.open("rb") as f:
        header_len = struct.unpack("<Q", f.read(8))[0]
        require(
            0 < header_len < _MAX_HEADER_BYTES and 8 + header_len <= file_size,
            "bad safetensors header",
        )
        header = json.loads(f.read(header_len).decode("utf-8"))
        require(isinstance(header, dict), "invalid safetensors header json")
        meta = header.pop("__metadata__", {})
        require(isinstance(meta, dict), "invalid safetensors metadata")
        data_start = 8 + header_len
        data_len = file_size - data_start

        tensors: dict[str, RawTensor] = {}
        for key in keys:
            require(key in header, f"missing tensor key {key!r} in {file_path.name}")
            info = header[key]
            require(isinstance(info, dict), f"bad tensor header for {key}")
            st_dtype = info["dtype"]
            shape = tuple(int(s) for s in info["shape"])
            begin, end = info["data_offsets"]
            require(st_dtype in _ST_SPECS, f"unsupported safetensors dtype {st_dtype!r}")
            np_dt, elem_size = _ST_SPECS[st_dtype]
            count = math.prod(shape)
            expected_len = count * elem_size
            require(
                type(begin) is int
                and type(end) is int
                and 0 <= begin <= end <= data_len
                and (end - begin) == expected_len,
                f"bad data_offsets for {key}",
            )
            f.seek(data_start + begin)
            raw = f.read(expected_len)
            require(len(raw) == expected_len, f"short read for {key}")
            arr = np.frombuffer(raw, dtype=np_dt, count=count).reshape(shape).copy()
            tensors[key] = RawTensor(st_dtype, shape, arr)

    return tensors, {str(k): str(v) for k, v in meta.items()}


def write_json_atomic_file(path: Path, payload: Mapping[str, Any]) -> None:
    text = json.dumps(payload, indent=2, sort_keys=True, allow_nan=False) + "\n"
    with path.open("x", encoding="utf-8") as f:
        f.write(text)
        f.flush()
        os.fsync(f.fileno())
    os.chmod(path, 0o600)


def copy_verified_checkpoint(src_dir: Path | str, dest_dir: Path | str) -> dict[str, Any]:
    """Copy an exported checkpoint atomically and verify SHA-256 hashes."""
    src = Path(src_dir).resolve()
    dest = Path(dest_dir).resolve()
    require(not dest.exists(), f"refusing to overwrite {dest}")
    manifest = json.loads((src / "checkpoint.json").read_text(encoding="utf-8"))
    with tempfile.TemporaryDirectory(dir=dest.parent, prefix=".hf2-best-") as tmp:
        os.chmod(tmp, 0o700)
        stage = Path(tmp) / "ready"
        stage.mkdir(mode=0o700)
        for filename in ("config.json", "model.safetensors", "checkpoint.json"):
            src_file = src / filename
            dst_file = stage / filename
            shutil.copyfile(src_file, dst_file)
            os.chmod(dst_file, 0o600)
        require(sha256_file(stage / "config.json") == manifest["sha256"]["config.json"], "copy config sha mismatch")
        require(
            sha256_file(stage / "model.safetensors") == manifest["sha256"]["model.safetensors"],
            "copy weights sha mismatch",
        )
        stage.rename(dest)
    return manifest
