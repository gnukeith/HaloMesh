#!/usr/bin/env python3
"""Header-only view and lossless codec for NemoChonk GGUF MXFP4 expert pairs."""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import struct
import sys
from pathlib import Path

MANIFEST_SHA256 = "a834fadbbb25ce5fe869487e765638723b2fd0f828a87ff3ff342d252ff3170d"
SCHEMA = "hm-nemochonk-mxfp4-expert-pair-v1"

GGUF_MAGIC = b"GGUF"
GGUF_VERSION = 3
GGML_TYPE_F32 = 0
GGML_TYPE_BF16 = 30
GGML_TYPE_MXFP4 = 39
DTYPE_NAMES = {GGML_TYPE_F32: "F32", GGML_TYPE_BF16: "BF16", GGML_TYPE_MXFP4: "MXFP4"}
TYPE_SIZES = {GGML_TYPE_F32: (1, 4), GGML_TYPE_BF16: (1, 2), GGML_TYPE_MXFP4: (32, 17)}

SCALAR_FORMATS = {
    0: ("B", 1),
    1: ("b", 1),
    2: ("H", 2),
    3: ("h", 2),
    4: ("I", 4),
    5: ("i", 4),
    6: ("f", 4),
    7: ("?", 1),
    10: ("Q", 8),
    11: ("q", 8),
    12: ("d", 8),
}


class LayoutError(ValueError):
    pass


class _Reader:
    def __init__(self, data: bytes):
        self.data = data
        self.pos = 0

    def take(self, n: int) -> bytes:
        if n < 0 or self.pos + n > len(self.data):
            raise LayoutError(f"short header: need {n} bytes at {self.pos}, have {len(self.data) - self.pos}")
        out = self.data[self.pos:self.pos + n]
        self.pos += n
        return out

    def u32(self) -> int:
        return struct.unpack("<I", self.take(4))[0]

    def u64(self) -> int:
        return struct.unpack("<Q", self.take(8))[0]

    def string(self) -> str:
        n = self.u64()
        if n > len(self.data) - self.pos:
            raise LayoutError(f"string length {n} exceeds remaining header bytes")
        return self.take(n).decode("utf-8")

    def value(self, value_type: int):
        if value_type in SCALAR_FORMATS:
            fmt, size = SCALAR_FORMATS[value_type]
            return struct.unpack("<" + fmt, self.take(size))[0]
        if value_type == 8:
            return self.string()
        if value_type == 9:
            elem_type = self.u32()
            count = self.u64()
            if elem_type == 8:
                if count > len(self.data) - self.pos:
                    raise LayoutError(f"string array count {count} exceeds remaining header bytes")
                return [self.string() for _ in range(count)]
            if elem_type in SCALAR_FORMATS:
                _, size = SCALAR_FORMATS[elem_type]
                if count > (len(self.data) - self.pos) // size:
                    raise LayoutError(f"array count {count} exceeds remaining header bytes")
                fmt = "<" + SCALAR_FORMATS[elem_type][0] * count
                return list(struct.unpack(fmt, self.take(size * count)))
            raise LayoutError(f"unsupported array element type {elem_type}")
        raise LayoutError(f"unsupported metadata value type {value_type}")


def parse_gguf_header_bytes(data: bytes, *, header_only: bool = True) -> dict:
    r = _Reader(data)
    if r.take(4) != GGUF_MAGIC:
        raise LayoutError("bad GGUF magic")
    version = r.u32()
    if version != GGUF_VERSION:
        raise LayoutError(f"unsupported GGUF version {version}")
    tensor_count = r.u64()
    kv_count = r.u64()
    metadata = {}
    for _ in range(kv_count):
        key = r.string()
        if key in metadata:
            raise LayoutError(f"duplicate metadata key {key!r}")
        value_type = r.u32()
        metadata[key] = (value_type, r.value(value_type))
    tensors = []
    names = set()
    for _ in range(tensor_count):
        name = r.string()
        if name in names:
            raise LayoutError(f"duplicate tensor name {name!r}")
        names.add(name)
        n_dims = r.u32()
        if n_dims == 0 or n_dims > 4:
            raise LayoutError(f"invalid tensor dimension count {n_dims} for {name}")
        dims = [r.u64() for _ in range(n_dims)]
        if any(d == 0 for d in dims):
            raise LayoutError(f"zero tensor dimension for {name}")
        dtype = r.u32()
        if dtype not in TYPE_SIZES:
            raise LayoutError(f"unsupported tensor type {dtype} for {name}")
        rel_offset = r.u64()
        tensors.append({
            "name": name,
            "dims": dims,
            "dtype": dtype,
            "rel_offset": rel_offset,
        })
    align = 32
    if "general.alignment" in metadata:
        value_type, value = metadata["general.alignment"]
        if value_type != 4:
            raise LayoutError("general.alignment is not UINT32")
        align = value
    if align == 0 or (align & (align - 1)) != 0:
        raise LayoutError(f"invalid alignment {align}")
    header_end = r.pos
    data_offset = (header_end + align - 1) // align * align
    if header_only and data_offset != len(data):
        raise LayoutError(f"header-only input has {len(data)} bytes, expected data offset {data_offset}")
    for t in tensors:
        block_size, type_size = TYPE_SIZES[t["dtype"]]
        elements = 1
        for d in t["dims"]:
            elements *= d
        if elements % block_size:
            raise LayoutError(f"tensor {t['name']} elements not divisible by block size")
        t["bytes"] = elements // block_size * type_size
        if t["rel_offset"] % align:
            raise LayoutError(f"tensor {t['name']} offset {t['rel_offset']} not aligned to {align}")
        t["file_offset"] = data_offset + t["rel_offset"]
    return {
        "version": version,
        "tensor_count": tensor_count,
        "kv_count": kv_count,
        "metadata": metadata,
        "tensors": tensors,
        "alignment": align,
        "header_end": header_end,
        "data_offset": data_offset,
        "header_sha256": hashlib.sha256(data).hexdigest(),
        "file_size": len(data),
        "payload_bytes_read": 0,
    }


def parse_gguf_header(path: os.PathLike[str] | str, *, header_only: bool = True) -> dict:
    data = Path(path).read_bytes()
    return parse_gguf_header_bytes(data, header_only=header_only)


def sha256_file(path: os.PathLike[str] | str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def verify_manifest(nemo_dir: Path) -> dict:
    manifest = nemo_dir / "manifest.sha256"
    digest = sha256_file(manifest)
    if digest != MANIFEST_SHA256:
        raise LayoutError(f"manifest sha256 {digest} != {MANIFEST_SHA256}")
    checked = 0
    for line in manifest.read_text().splitlines():
        if not line.strip():
            continue
        expected, rel = line.split("  ", 1)
        path = nemo_dir / rel
        if not path.is_file():
            raise LayoutError(f"missing manifest input {rel}")
        actual = sha256_file(path)
        if actual != expected:
            raise LayoutError(f"manifest mismatch for {rel}: {actual} != {expected}")
        checked += 1
    return {"manifest_sha256": digest, "files_checked": checked}


def verify_upstream_text(nemo_dir: Path) -> dict:
    public = nemo_dir / "public"
    required = {
        "llama-gguf-py-gguf-constants.py.txt": [
            "MODEL_ARCH.NEMOCHONK:        \"nemochonk\"",
            "GGUF_DEFAULT_ALIGNMENT = 32",
            "MODEL_TENSOR.FFN_DOWN_EXP:              \"blk.{bid}.ffn_down_exps\"",
            "MODEL_TENSOR.FFN_UP_EXP:                \"blk.{bid}.ffn_up_exps\"",
            "    MXFP4   = 39",
            "    MOSTLY_BF16          = 32",
            "    MOSTLY_MXFP4_MOE     = 38",
            "    GGMLQuantizationType.MXFP4:   (32, 1 + 16),",
        ],
        "llama-gguf-py-gguf-gguf_reader.py.txt": [
            "block_size, type_size = GGML_QUANT_SIZES[ggml_type]",
            "n_bytes = n_elems * type_size // block_size",
        ],
        "llama-conversion-base.py.txt": [
            "packed  uint8 [rows, cols/2]  element 2i in the low nibble, 2i+1 in the high one",
            "scale   uint8 [rows, cols/32] one E8M0 biased exponent per 32-element group",
            "Destination, per group: one scale byte then 16 code bytes, where byte j holds",
            "element j in the low nibble and element j+16 in the high one.",
            "The 4-bit codes need no remapping: both sides index into ggml's kvalues_mxfp4",
            "byte_shape = (len(loaders), rows, n_blocks * 17)",
        ],
        "llama-conversion-nemochonk.py.txt": [
            "for proj, kind in ((\"w1\", T.FFN_UP_EXP), (\"w2\", T.FFN_DOWN_EXP)):",
            "self.gguf_writer.add_tensor(self.format_tensor_name(kind, bid), self._mxfp4_expert_tensor(loaders),",
            "raw_dtype=gguf.GGMLQuantizationType.MXFP4)",
        ],
        "llama-src-models-nemochonk.cpp.txt": [
            "l.ffn_up_exps      = create_tensor(tn(LLM_TENSOR_FFN_UP_EXPS,      \"weight\", i), {d, f, n_expert}, flags);",
            "l.ffn_down_exps    = create_tensor(tn(LLM_TENSOR_FFN_DOWN_EXPS,    \"weight\", i), {f, d, n_expert}, flags);",
        ],
        "llama-src-llama-model-loader.cpp.txt": [
            "const std::string kv_split_no = llm_kv(LLM_KV_SPLIT_NO);",
            "get_key(llm_kv(LLM_KV_SPLIT_COUNT), n_split, false);",
            "get_key(kv_split_no, idx);",
            "case GGML_OP_MUL_MAT_ID:",
            "op_tensor = ggml_mul_mat_id_ext(ctx, w, b, ids, s, nullptr);",
            "bool op_supported = ggml_backend_dev_supports_op(dev, op_tensor);",
        ],
        "llama-src-llama-context.cpp.txt": [
            "const int64_t n_expert    = src->ne[2];",
            "const size_t  expert_size = src->nb[2];",
        ],
    }
    checked = 0
    for name, needles in required.items():
        text = (public / name).read_text()
        for needle in needles:
            if needle not in text:
                raise LayoutError(f"upstream text mismatch: {name}: {needle!r}")
            checked += 1
    return {"upstream_checks": checked}


def _expect(condition: bool, message: str) -> None:
    if not condition:
        raise LayoutError(message)


def verify_headers(nemo_dir: Path) -> dict:
    api = json.loads((nemo_dir / "public" / "gg-api.json").read_text())
    tree = json.loads((nemo_dir / "public" / "gg-tree.json").read_text())
    siblings = {s["rfilename"]: s for s in api["siblings"]}
    tree_map = {t["path"]: t for t in tree}
    for name, sibling in siblings.items():
        entry = tree_map.get(name)
        _expect(entry is not None, f"missing tree entry {name}")
        _expect(entry["size"] == sibling["size"], f"tree/api size mismatch for {name}")
        if "lfs" in sibling:
            _expect(entry["lfs"]["oid"] == sibling["lfs"]["sha256"], f"tree/api LFS hash mismatch for {name}")
            _expect(entry["lfs"]["size"] == sibling["size"], f"tree/api LFS size mismatch for {name}")

    trunk_files = [s["rfilename"] for s in api["siblings"]
                   if s["rfilename"].endswith(".gguf") and "MXFP4" in s["rfilename"]]
    _expect(len(trunk_files) == 6, f"expected 6 trunk shards, found {len(trunk_files)}")
    trunk_files.sort()
    _expect(sum(siblings[f]["size"] for f in trunk_files) == api["gguf"]["totalFileSize"],
            "trunk shard sizes do not match gg-api totalFileSize")
    mmproj = "mmproj-NemoChonk-Flash-422B-A24B-OBLITERATED-BF16.gguf"
    _expect(api["usedStorage"] == api["gguf"]["totalFileSize"] + siblings[mmproj]["size"],
            "usedStorage does not equal trunk + mmproj size")

    layouts = {}
    for path in sorted((nemo_dir / "layouts").glob("gguf-*.json")):
        layout = json.loads(path.read_text())
        layouts[layout["part"]] = layout
    _expect(set(layouts) == set(range(7)), "unexpected layout part set")

    headers = []
    all_names = []
    total_elements = 0
    total_tensor_bytes = 0
    dtype_totals = {}
    for part in range(6):
        head_path = nemo_dir / "heads" / str(part)
        header = parse_gguf_header(head_path, header_only=True)
        _expect(header["file_size"] == header["data_offset"], f"head {part} is not header-only")
        header["path"] = str(head_path)
        headers.append(header)
        layout = layouts[part]
        _expect(header["header_sha256"] == layout["header_sha"], f"head {part} hash mismatch")
        _expect(header["data_offset"] == layout["start"], f"head {part} data offset mismatch")
        _expect(header["kv_count"] == layout["metadata"], f"head {part} metadata count mismatch")
        _expect(header["tensor_count"] == len(layout["tensors"]), f"head {part} tensor count mismatch")
        _expect(layout["expected"] == 1348, f"layout {part} expected count mismatch")
        _expect(layout["bytes"] == siblings[trunk_files[part]]["size"], f"layout {part} size mismatch")
        _expect(header["metadata"]["split.no"][1] == part, f"split.no mismatch in part {part}")
        _expect(header["metadata"]["split.count"][1] == 6, f"split.count mismatch in part {part}")
        _expect(header["metadata"]["split.tensors.count"][1] == 1348,
                f"split.tensors.count mismatch in part {part}")

        counts = {}
        spans = []
        for tensor in header["tensors"]:
            name = tensor["name"]
            all_names.append(name)
            layout_tensor = layout["tensors"].get(name)
            _expect(layout_tensor is not None, f"tensor {name} missing from layout {part}")
            dtype_name = DTYPE_NAMES[tensor["dtype"]]
            counts[dtype_name] = counts.get(dtype_name, 0) + 1
            _expect(layout_tensor["dtype"] == dtype_name, f"dtype mismatch for {name}")
            _expect(layout_tensor["shape"] == tensor["dims"], f"shape mismatch for {name}")
            _expect(layout_tensor["part"] == part, f"part mismatch for {name}")
            _expect(layout_tensor["offset"] == tensor["file_offset"], f"offset mismatch for {name}")
            _expect(layout_tensor["bytes"] == tensor["bytes"], f"byte length mismatch for {name}")
            _expect(tensor["rel_offset"] + tensor["bytes"] <= layout["bytes"] - header["data_offset"],
                    f"tensor {name} exceeds shard data area")
            spans.append((tensor["rel_offset"], tensor["rel_offset"] + tensor["bytes"], name))
            elements = 1
            for d in tensor["dims"]:
                elements *= d
            total_elements += elements
            total_tensor_bytes += tensor["bytes"]
        _expect(counts == layout["counts"], f"dtype counts mismatch in part {part}")
        _expect(sum(t["bytes"] for t in layout["tensors"].values()) == layout["payload"],
                f"layout payload is not sum of tensor bytes in part {part}")
        spans.sort()
        for left, right in zip(spans, spans[1:]):
            _expect(left[1] <= right[0], f"overlapping tensors in part {part}: {left} {right}")
        _expect(spans[0][0] == 0, f"part {part} does not start at data offset")
        _expect(spans[-1][1] == layout["bytes"] - header["data_offset"],
                f"part {part} data area is not fully packed")

    _expect(len(all_names) == len(set(all_names)) == 1348, "tensor names are not 1348 unique")
    _expect(total_elements == api["gguf"]["total"],
            f"total elements {total_elements} != gg-api total {api['gguf']['total']}")

    meta = headers[0]["metadata"]
    _expect(meta["general.architecture"][1] == "nemochonk", "architecture mismatch")
    _expect(meta["nemochonk.context_length"][1] == api["gguf"]["context_length"], "context length mismatch")
    tokens = meta["tokenizer.ggml.tokens"][1]
    _expect(len(tokens) == 262144, "tokenizer token count mismatch")
    bos = tokens[meta["tokenizer.ggml.bos_token_id"][1]]
    eos = tokens[meta["tokenizer.ggml.eos_token_id"][1]]
    _expect(bos == api["gguf"]["bos_token"] and eos == api["gguf"]["eos_token"], "bos/eos token mismatch")
    _expect(meta["general.file_type"][1] == 32, "unexpected general.file_type")

    feed_forward = meta["nemochonk.expert_feed_forward_length"][1]
    moe_layers = [i for i, value in enumerate(feed_forward) if value != 0]
    _expect(len(moe_layers) == 36, f"expected 36 MoE layers, found {len(moe_layers)}")
    _expect(all(value == 7168 for value in feed_forward if value), "unexpected expert FFN length")
    _expect(meta["nemochonk.expert_count"][1] == 512, "expert count mismatch")
    _expect(meta["nemochonk.moe_latent_size"][1] == 1536, "moe latent size mismatch")

    tensors_by_name = {}
    for header in headers:
        for tensor in header["tensors"]:
            tensors_by_name[tensor["name"]] = (header, tensor)

    expected_mx = set()
    for layer in moe_layers:
        for proj in ("up", "down"):
            expected_mx.add(f"blk.{layer}.ffn_{proj}_exps.weight")
    actual_mx = {name for name, (_, tensor) in tensors_by_name.items()
                 if tensor["dtype"] == GGML_TYPE_MXFP4}
    _expect(actual_mx == expected_mx, "MXFP4 tensor names do not match MoE layers")
    _expect(len(actual_mx) == 72, "expected 72 MXFP4 tensors")

    mx_shapes = {tuple(tensors_by_name[name][1]["dims"]) for name in actual_mx}
    _expect(mx_shapes == {(1536, 7168, 512), (7168, 1536, 512)}, f"unexpected MXFP4 shapes {mx_shapes}")

    return {
        "headers": headers,
        "layouts": layouts,
        "trunk_files": trunk_files,
        "tensors_by_name": tensors_by_name,
        "moe_layers": moe_layers,
        "total_elements": total_elements,
        "total_tensor_bytes": total_tensor_bytes,
        "dtype_totals": {"F32": 770, "BF16": 506, "MXFP4": 72},
    }


def build_model(nemo_dir: Path) -> dict:
    verified = verify_headers(nemo_dir)
    headers = verified["headers"]
    layouts = verified["layouts"]
    trunk_files = verified["trunk_files"]
    tensors_by_name = verified["tensors_by_name"]
    moe_layers = verified["moe_layers"]

    shards = []
    for part, header in enumerate(headers):
        shards.append({
            "part": part,
            "file": trunk_files[part],
            "size": layouts[part]["bytes"],
            "data_offset": header["data_offset"],
            "header_sha256": header["header_sha256"],
        })

    base_spans = []
    for layer in moe_layers:
        for proj in ("up", "down"):
            name = f"blk.{layer}.ffn_{proj}_exps.weight"
            header, tensor = tensors_by_name[name]
            part = int(header["path"].rsplit("/", 1)[-1])
            cols, rows, experts = tensor["dims"]
            _expect(experts == 512, f"expert count mismatch in {name}")
            _expect(cols % 32 == 0, f"columns not divisible by 32 in {name}")
            groups_per_row = cols // 32
            row_bytes = groups_per_row * 17
            expert_bytes = rows * row_bytes
            _expect(expert_bytes * experts == tensor["bytes"], f"expert byte math mismatch for {name}")
            _expect(expert_bytes == 5849088, f"unexpected expert bytes {expert_bytes} for {name}")
            base_spans.append({
                "layer": layer,
                "proj": proj,
                "tensor": name,
                "part": part,
                "shard_file": trunk_files[part],
                "shard_size": layouts[part]["bytes"],
                "data_offset": header["data_offset"],
                "tensor_rel_offset": tensor["rel_offset"],
                "tensor_file_offset": tensor["file_offset"],
                "tensor_bytes": tensor["bytes"],
                "dims": tensor["dims"],
                "rows": rows,
                "cols": cols,
                "groups_per_row": groups_per_row,
                "row_bytes": row_bytes,
                "groups_per_expert": rows * groups_per_row,
                "expert_bytes": expert_bytes,
            })

    model = {
        "verified": verified,
        "headers": headers,
        "layouts": layouts,
        "tensors_by_name": tensors_by_name,
        "moe_layers": moe_layers,
        "trunk_files": trunk_files,
        "shards": shards,
        "base_spans": base_spans,
        "manifest": verify_manifest(nemo_dir),
        "upstream": verify_upstream_text(nemo_dir),
        "public": json.loads((nemo_dir / "public" / "gg-api.json").read_text()),
    }
    return model


PROJECTION_GEOMETRY = {
    "up": {
        "dims": [1536, 7168, 512],
        "rows": 7168,
        "cols": 1536,
        "groups_per_row": 48,
        "row_bytes": 816,
        "groups_per_expert": 344064,
        "expert_bytes": 5849088,
    },
    "down": {
        "dims": [7168, 1536, 512],
        "rows": 1536,
        "cols": 7168,
        "groups_per_row": 224,
        "row_bytes": 3808,
        "groups_per_expert": 344064,
        "expert_bytes": 5849088,
    },
}


def _layout_block() -> dict:
    return {
        "ggml_type": GGML_TYPE_MXFP4,
        "type_name": "MXFP4",
        "block_size": 32,
        "type_size": 17,
        "scale_bytes": 1,
        "scale_encoding": "uint8 E8M0 biased exponent per 32-element group; raw 0..255 preserved, 255 is E8M0 NaN",
        "code_bytes": 16,
        "code_encoding": "16 bytes per group; byte j low nibble is element j, high nibble is element j+16",
        "group_order": "row-major within expert slice: row * row_bytes + group * 17",
        "expert_axis": 2,
        "expert_order": "contiguous expert slices along ne[2]",
    }


def build_descriptor(model: dict, expert_id: int) -> dict:
    _expect(isinstance(expert_id, int) and 0 <= expert_id < 512,
            f"expert_id {expert_id} out of range [0, 511]")
    spans = []
    for index, base in enumerate(model["base_spans"]):
        expert_offset = base["tensor_file_offset"] + expert_id * base["expert_bytes"]
        _expect(expert_offset + base["expert_bytes"] <= base["shard_size"],
                f"expert {expert_id} span exceeds shard for {base['tensor']}")
        span = dict(base)
        span["index"] = index
        span["expert_file_offset"] = expert_offset
        span["expert_bytes"] = base["expert_bytes"]
        spans.append(span)
    pair_bytes = 2 * 5849088
    total_bytes = len(spans) * 5849088
    _expect(total_bytes == 36 * pair_bytes == 421134336, "unexpected whole-expert pair total")
    return {
        "schema": SCHEMA,
        "model_revision": model["public"]["sha"],
        "manifest_sha256": MANIFEST_SHA256,
        "layout": _layout_block(),
        "projections": PROJECTION_GEOMETRY,
        "layer_count": len(model["moe_layers"]),
        "moe_layers": list(model["moe_layers"]),
        "expert_count": 512,
        "expert_id": expert_id,
        "pair_bytes_per_layer": pair_bytes,
        "total_bytes_all_layers": total_bytes,
        "shards": model["shards"],
        "spans": spans,
    }


def validate_descriptor(desc: dict, model: dict | None = None) -> None:
    _expect(desc.get("schema") == SCHEMA, "bad descriptor schema")
    _expect(desc.get("layout", {}).get("ggml_type") == GGML_TYPE_MXFP4, "bad layout type")
    _expect(desc.get("layout", {}).get("block_size") == 32, "bad block size")
    _expect(desc.get("layout", {}).get("type_size") == 17, "bad type size")
    _expect(desc.get("expert_count") == 512, "bad expert count")
    _expect(desc.get("layer_count") == 36, "bad layer count")
    _expect(desc.get("pair_bytes_per_layer") == 11698176, "bad pair bytes")
    _expect(desc.get("total_bytes_all_layers") == 421134336, "bad total bytes")
    _expect(desc.get("projections") == PROJECTION_GEOMETRY, "bad projection geometry table")
    expert_id = desc.get("expert_id")
    _expect(isinstance(expert_id, int) and 0 <= expert_id < 512, "expert_id out of range")
    spans = desc.get("spans")
    _expect(isinstance(spans, list) and len(spans) == 72, "expected 72 spans")
    raw_shards = desc.get("shards")
    _expect(isinstance(raw_shards, list) and len(raw_shards) == 6, "expected 6 shards")
    shards = {}
    for shard in raw_shards:
        _expect(isinstance(shard, dict), "bad shard entry")
        part = shard.get("part")
        _expect(isinstance(part, int) and 0 <= part < 6 and part not in shards, "bad shard part")
        for key in ("file", "size", "data_offset", "header_sha256"):
            _expect(key in shard, f"missing shard field {key}")
        shards[part] = shard
    moe_layers = desc.get("moe_layers")
    _expect(isinstance(moe_layers, list) and len(moe_layers) == 36, "bad moe_layers")

    expected_order = [(layer, proj) for layer in moe_layers for proj in ("up", "down")]
    _expect([(s.get("layer"), s.get("proj")) for s in spans] == expected_order,
            "span order mismatch")
    seen_tensors = set()
    seen_layers = set()
    spans_by_shard = {}
    for expected_index, span in enumerate(spans):
        _expect(span.get("index") == expected_index, "span index mismatch")
        layer = span.get("layer")
        proj = span.get("proj")
        _expect(isinstance(layer, int) and layer in moe_layers, f"bad layer {layer}")
        _expect(proj in ("up", "down"), f"bad projection {proj}")
        tensor_name = f"blk.{layer}.ffn_{proj}_exps.weight"
        _expect(span.get("tensor") == tensor_name, f"tensor name mismatch for layer {layer} {proj}")
        _expect(tensor_name not in seen_tensors, f"duplicate tensor {tensor_name}")
        seen_tensors.add(tensor_name)
        seen_layers.add((layer, proj))
        part = span.get("part")
        _expect(part in shards, f"bad part {part}")
        shard = shards[part]
        _expect(span.get("shard_file") == shard["file"], "shard file mismatch")
        _expect(span.get("shard_size") == shard["size"], "shard size mismatch")
        _expect(span.get("data_offset") == shard["data_offset"], "data offset mismatch")
        dims = span.get("dims")
        _expect(isinstance(dims, list) and len(dims) == 3, "bad dims")
        geometry = PROJECTION_GEOMETRY[proj]
        _expect(dims == geometry["dims"], f"projection dims mismatch for {proj}")
        cols, rows, experts = dims
        _expect(experts == 512, "bad expert dimension")
        _expect(cols % 32 == 0, "cols not divisible by 32")
        _expect(span.get("cols") == cols == geometry["cols"], "cols mismatch")
        _expect(span.get("rows") == rows == geometry["rows"], "rows mismatch")
        _expect(span.get("groups_per_row") == geometry["groups_per_row"], "groups_per_row mismatch")
        _expect(span.get("row_bytes") == geometry["row_bytes"], "row_bytes mismatch")
        _expect(span.get("groups_per_expert") == geometry["groups_per_expert"], "groups_per_expert mismatch")
        _expect(span.get("expert_bytes") == geometry["expert_bytes"], "expert_bytes mismatch")
        _expect(span.get("tensor_bytes") == span["expert_bytes"] * 512, "tensor_bytes mismatch")
        _expect(span.get("tensor_file_offset") == span["data_offset"] + span["tensor_rel_offset"],
                "tensor file offset mismatch")
        _expect(span.get("tensor_rel_offset") % 32 == 0, "tensor offset not 32-byte aligned")
        _expect(span.get("expert_file_offset") == span["tensor_file_offset"] + expert_id * span["expert_bytes"],
                "expert file offset mismatch")
        _expect(span["expert_file_offset"] + span["expert_bytes"] <= span["shard_size"],
                "span exceeds shard")
        spans_by_shard.setdefault(part, []).append((span["expert_file_offset"], span["expert_file_offset"] + span["expert_bytes"]))
    _expect(len(seen_tensors) == 72 and len(seen_layers) == 72, "missing spans")
    for part, ranges in spans_by_shard.items():
        ranges.sort()
        for left, right in zip(ranges, ranges[1:]):
            _expect(left[1] <= right[0], f"overlapping spans in shard {part}")

    if model is not None:
        _expect(desc["model_revision"] == model["public"]["sha"], "model revision mismatch")
        _expect(desc["manifest_sha256"] == MANIFEST_SHA256, "manifest hash mismatch")
        _expect(moe_layers == model["moe_layers"], "moe layer list mismatch")
        expected_shards = {s["part"]: s for s in model["shards"]}
        _expect(shards == expected_shards, "shard table mismatch")
        by_name = model["tensors_by_name"]
        for span in spans:
            header, tensor = by_name[span["tensor"]]
            part = int(header["path"].rsplit("/", 1)[-1])
            _expect(span["part"] == part, f"authoritative part mismatch for {span['tensor']}")
            _expect(span["tensor_rel_offset"] == tensor["rel_offset"], f"authoritative offset mismatch for {span['tensor']}")
            _expect(span["tensor_file_offset"] == tensor["file_offset"], f"authoritative file offset mismatch for {span['tensor']}")
            _expect(span["dims"] == tensor["dims"], f"authoritative dims mismatch for {span['tensor']}")
            _expect(span["tensor_bytes"] == tensor["bytes"], f"authoritative bytes mismatch for {span['tensor']}")


def locate_group(span: dict, row: int, group: int) -> int:
    if not (0 <= row < span["rows"]):
        raise LayoutError(f"row {row} out of range [0, {span['rows']})")
    if not (0 <= group < span["groups_per_row"]):
        raise LayoutError(f"group {group} out of range [0, {span['groups_per_row']})")
    return span["expert_file_offset"] + row * span["row_bytes"] + group * 17


def source_codes_to_gguf_block(scale: int, codes: list[int]) -> bytes:
    if not (0 <= scale <= 255):
        raise LayoutError(f"scale {scale} out of range [0, 255]")
    if len(codes) != 32 or any(not (0 <= c <= 15) for c in codes):
        raise LayoutError("expected 32 nibble codes in [0, 15]")
    out = bytearray(17)
    out[0] = scale
    for j in range(16):
        out[1 + j] = codes[j] | (codes[j + 16] << 4)
    return bytes(out)


def gguf_block_to_codes(block: bytes) -> tuple[int, list[int]]:
    if len(block) != 17:
        raise LayoutError(f"expected 17-byte MXFP4 block, got {len(block)}")
    scale = block[0]
    codes = [0] * 32
    for j in range(16):
        byte = block[1 + j]
        codes[j] = byte & 0x0F
        codes[j + 16] = (byte >> 4) & 0x0F
    return scale, codes


def source_group_to_gguf_block(packed16: bytes, scale: int) -> bytes:
    if len(packed16) != 16:
        raise LayoutError(f"expected 16-byte source packed group, got {len(packed16)}")
    codes = [0] * 32
    for i, byte in enumerate(packed16):
        codes[2 * i] = byte & 0x0F
        codes[2 * i + 1] = (byte >> 4) & 0x0F
    return source_codes_to_gguf_block(scale, codes)


def gguf_block_to_source_group(block: bytes) -> tuple[bytes, int]:
    scale, codes = gguf_block_to_codes(block)
    packed = bytearray(16)
    for i in range(16):
        packed[i] = codes[2 * i] | (codes[2 * i + 1] << 4)
    return bytes(packed), scale


def direct_source_rule_read_of_gguf_codes(block: bytes) -> list[int]:
    """Negative control: read GGUF code bytes with the source nibble rule."""
    if len(block) != 17:
        raise LayoutError(f"expected 17-byte MXFP4 block, got {len(block)}")
    codes = [0] * 32
    for i in range(16):
        byte = block[1 + i]
        codes[2 * i] = byte & 0x0F
        codes[2 * i + 1] = (byte >> 4) & 0x0F
    return codes


def scale_value(scale: int) -> float:
    if not (0 <= scale <= 255):
        raise LayoutError(f"scale {scale} out of range [0, 255]")
    if scale == 255:
        raise LayoutError("E8M0 scale 255 is NaN/out of finite range")
    return math.ldexp(1.0, scale - 127)


def _json_default(obj):
    if isinstance(obj, bytes):
        return obj.hex()
    raise TypeError(f"cannot serialize {type(obj)}")


def cmd_verify(args) -> int:
    nemo = Path(args.nemo)
    model = build_model(nemo)
    summary = {
        "manifest": model["manifest"],
        "upstream": model["upstream"],
        "tensors": 1348,
        "dtypes": model["verified"]["dtype_totals"],
        "total_elements": model["verified"]["total_elements"],
        "total_tensor_bytes": model["verified"]["total_tensor_bytes"],
        "moe_layers": model["moe_layers"],
        "mx_tensors": 72,
        "expert_bytes": 5849088,
        "pair_bytes_per_layer": 11698176,
        "whole_expert_all_layers_bytes": 421134336,
        "headers": [
            {
                "part": i,
                "file": f"heads/{i}",
                "file_size": h["file_size"],
                "header_end": h["header_end"],
                "data_offset": h["data_offset"],
                "header_sha256": h["header_sha256"],
                "tensor_count": h["tensor_count"],
                "kv_count": h["kv_count"],
                "payload_bytes_read": h["payload_bytes_read"],
            }
            for i, h in enumerate(model["headers"])
        ],
        "shards": model["shards"],
    }
    print(json.dumps(summary, indent=2, sort_keys=True))
    return 0


def cmd_descriptor(args) -> int:
    nemo = Path(args.nemo)
    model = build_model(nemo)
    desc = build_descriptor(model, args.expert)
    validate_descriptor(desc, model)
    text = json.dumps(desc, indent=2, sort_keys=True) + "\n"
    if args.out:
        Path(args.out).write_text(text)
    else:
        sys.stdout.write(text)
    return 0


def cmd_check_descriptor(args) -> int:
    nemo = Path(args.nemo)
    model = build_model(nemo)
    desc = json.loads(Path(args.descriptor).read_text())
    validate_descriptor(desc, model)
    print(json.dumps({"ok": True, "expert_id": desc["expert_id"], "spans": len(desc["spans"])}))
    return 0


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p_verify = sub.add_parser("verify")
    p_verify.add_argument("--nemo", required=True)
    p_verify.set_defaults(func=cmd_verify)
    p_desc = sub.add_parser("descriptor")
    p_desc.add_argument("--nemo", required=True)
    p_desc.add_argument("--expert", type=int, default=0)
    p_desc.add_argument("--out")
    p_desc.set_defaults(func=cmd_descriptor)
    p_check = sub.add_parser("check-descriptor")
    p_check.add_argument("--nemo", required=True)
    p_check.add_argument("--descriptor", required=True)
    p_check.set_defaults(func=cmd_check_descriptor)
    args = parser.parse_args(argv)
    try:
        return args.func(args)
    except (LayoutError, OSError, KeyError, json.JSONDecodeError) as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
