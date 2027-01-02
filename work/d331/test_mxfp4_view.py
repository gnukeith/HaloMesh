#!/usr/bin/env python3
"""Synthetic and header-only tests for mxfp4_view.py."""
from __future__ import annotations

import copy
import json
import math
import os
import struct
import unittest
from pathlib import Path

import mxfp4_view as mv

NEMO = Path(os.environ.get(
    "NEMO_DIR",
    "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/nemo-c6d17ad5",
))


def _minimal_header(kvs=(), tensors=(), alignment=32, extra=b"") -> bytes:
    out = bytearray(b"GGUF")
    out += struct.pack("<IQQ", 3, len(tensors), len(kvs))
    for key, value_type, payload in kvs:
        key_bytes = key.encode("utf-8")
        out += struct.pack("<Q", len(key_bytes)) + key_bytes
        out += struct.pack("<I", value_type) + payload
    for name, dims, dtype, rel_offset in tensors:
        name_bytes = name.encode("utf-8")
        out += struct.pack("<Q", len(name_bytes)) + name_bytes
        out += struct.pack("<I", len(dims))
        out += b"".join(struct.pack("<Q", dim) for dim in dims)
        out += struct.pack("<IQ", dtype, rel_offset)
    end = len(out)
    data_offset = (end + alignment - 1) // alignment * alignment
    out += b"\0" * (data_offset - end)
    out += extra
    return bytes(out)


class TestNemoChonkLayout(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model = mv.build_model(NEMO)
        cls.desc0 = mv.build_descriptor(cls.model, 0)
        cls.desc511 = mv.build_descriptor(cls.model, 511)

    def test_manifest_headers_layouts_public_upstream(self):
        manifest_lines = [line for line in (NEMO / "manifest.sha256").read_text().splitlines() if line.strip()]
        self.assertEqual(self.model["manifest"]["manifest_sha256"], mv.MANIFEST_SHA256)
        self.assertEqual(self.model["manifest"]["files_checked"], len(manifest_lines))
        self.assertEqual(self.model["upstream"]["upstream_checks"], 29)

        headers = self.model["headers"]
        self.assertEqual(len(headers), 6)
        for part, header in enumerate(headers):
            self.assertEqual(header["file_size"], header["data_offset"])
            self.assertEqual(header["payload_bytes_read"], 0)
            self.assertLessEqual(header["header_end"], header["data_offset"])
            data = (NEMO / "heads" / str(part)).read_bytes()
            self.assertTrue(all(b == 0 for b in data[header["header_end"]:header["data_offset"]]))
        self.assertEqual(sum(h["tensor_count"] for h in headers), 1348)
        self.assertEqual(self.model["verified"]["total_elements"], 422234747987)
        self.assertEqual(self.model["verified"]["total_tensor_bytes"], 248561258828)
        self.assertEqual(self.model["public"]["sha"], "c6d17ad5429a9aa29b7e0e7808e4c2673e24c2e6")
        self.assertEqual(self.model["public"]["gguf"]["totalFileSize"], 248580531456)
        self.assertEqual(self.model["public"]["gguf"]["architecture"], "nemochonk")
        self.assertEqual(self.model["public"]["gguf"]["context_length"], 1048576)
        self.assertEqual(self.model["public"]["gguf"]["bos_token"], "<s>")
        self.assertEqual(self.model["public"]["gguf"]["eos_token"], "</s>")
        self.assertEqual(self.model["verified"]["dtype_totals"], {"F32": 770, "BF16": 506, "MXFP4": 72})
        self.assertEqual(len(self.model["moe_layers"]), 36)
        self.assertEqual(self.model["moe_layers"], [
            3, 4, 5, 7, 8, 9, 11, 12, 13, 15, 16, 17, 19, 20, 21,
            23, 24, 25, 27, 28, 29, 30, 32, 33, 34, 36, 37, 38,
            40, 41, 42, 44, 45, 46, 48, 49,
        ])
        self.assertEqual(headers[0]["metadata"]["general.file_type"][1], 32)
        part_mx = {0: 15, 1: 15, 2: 15, 3: 15, 4: 12, 5: 0}
        for part in range(6):
            header = headers[part]
            count = sum(1 for t in header["tensors"] if t["dtype"] == mv.GGML_TYPE_MXFP4)
            self.assertEqual(count, part_mx[part])
        self.assertEqual(self.model["layouts"][4]["payload"], 44949395724)
        self.assertEqual(self.model["layouts"][4]["bytes"] - self.model["layouts"][4]["start"], 44949397984)
        self.assertEqual(self.model["layouts"][5]["payload"], 23927879744)
        self.assertEqual(self.model["layouts"][5]["bytes"] - self.model["layouts"][5]["start"], 23927884480)

    def test_descriptor_first_last_expert_per_part_and_all_experts(self):
        for desc in (self.desc0, self.desc511):
            mv.validate_descriptor(desc, self.model)
            self.assertEqual(len(desc["spans"]), 72)
            self.assertEqual(desc["pair_bytes_per_layer"], 11698176)
            self.assertEqual(desc["total_bytes_all_layers"], 421134336)
            self.assertEqual(desc["layer_count"], 36)
            self.assertEqual(desc["expert_count"], 512)
        for base in self.model["base_spans"]:
            e0 = base["tensor_file_offset"]
            e511 = base["tensor_file_offset"] + 511 * base["expert_bytes"]
            self.assertEqual(e0, base["data_offset"] + base["tensor_rel_offset"])
            self.assertEqual(e511 + base["expert_bytes"], base["tensor_file_offset"] + base["tensor_bytes"])
            self.assertLessEqual(e511 + base["expert_bytes"], base["shard_size"])
            self.assertEqual(base["expert_bytes"], 5849088)
            self.assertEqual(base["tensor_bytes"], 512 * 5849088)
            for expert in range(512):
                offset = base["tensor_file_offset"] + expert * base["expert_bytes"]
                self.assertGreaterEqual(offset, base["tensor_file_offset"])
                self.assertLessEqual(offset + base["expert_bytes"],
                                     base["tensor_file_offset"] + base["tensor_bytes"])

        for part in range(6):
            spans = [s for s in self.model["base_spans"] if s["part"] == part]
            if part == 5:
                self.assertEqual(spans, [])
                continue
            spans.sort(key=lambda s: s["tensor_rel_offset"])
            first, last = spans[0], spans[-1]
            self.assertEqual(first["tensor_rel_offset"], 0)
            self.assertEqual(first["tensor_file_offset"], self.model["shards"][part]["data_offset"])
            last_e511 = last["tensor_file_offset"] + 511 * last["expert_bytes"]
            self.assertEqual(last_e511 + last["expert_bytes"],
                             last["tensor_file_offset"] + last["tensor_bytes"])
            self.assertLessEqual(last_e511 + last["expert_bytes"], last["shard_size"])
            if part in (0, 1, 2, 3):
                self.assertEqual(last_e511 + last["expert_bytes"], last["shard_size"])
            self.assertEqual(self.desc0["spans"][0]["expert_file_offset"],
                             self.model["base_spans"][0]["tensor_file_offset"])

        for span in self.desc0["spans"]:
            self.assertEqual(mv.locate_group(span, 0, 0), span["expert_file_offset"])
            self.assertEqual(mv.locate_group(span, span["rows"] - 1, span["groups_per_row"] - 1),
                             span["expert_file_offset"] + span["expert_bytes"] - 17)
        up = next(s for s in self.desc0["spans"] if s["proj"] == "up")
        down = next(s for s in self.desc0["spans"] if s["proj"] == "down")
        self.assertEqual((up["rows"], up["cols"], up["groups_per_row"], up["row_bytes"]), (7168, 1536, 48, 816))
        self.assertEqual((down["rows"], down["cols"], down["groups_per_row"], down["row_bytes"]), (1536, 7168, 224, 3808))
        self.assertEqual(up["groups_per_expert"], 344064)
        self.assertEqual(down["groups_per_expert"], 344064)

    def test_codec_lossless_and_direct_read_mismatch(self):
        asymmetric = list(range(16)) + list(range(15, -1, -1))
        constant = [7] * 32
        for scale in range(256):
            for codes in (asymmetric, constant):
                packed = bytes(codes[2 * i] | (codes[2 * i + 1] << 4) for i in range(16))
                block = mv.source_group_to_gguf_block(packed, scale)
                self.assertEqual(len(block), 17)
                self.assertEqual(block[0], scale)
                got_scale, got_codes = mv.gguf_block_to_codes(block)
                self.assertEqual(got_scale, scale)
                self.assertEqual(got_codes, codes)
                got_packed, got_scale2 = mv.gguf_block_to_source_group(block)
                self.assertEqual((got_packed, got_scale2), (packed, scale))
                direct = mv.direct_source_rule_read_of_gguf_codes(block)
                if codes is asymmetric:
                    self.assertNotEqual(direct, codes)
                    self.assertEqual(direct, [codes[0], codes[16], codes[1], codes[17],
                                              codes[2], codes[18], codes[3], codes[19]] + direct[8:])
                else:
                    self.assertEqual(direct, codes)
                self.assertEqual(mv.source_codes_to_gguf_block(scale, codes), block)

        signed_zero = [0x0 if i % 2 == 0 else 0x8 for i in range(32)]
        signed_zero[0], signed_zero[16] = 0x0, 0x8
        signed_zero[1], signed_zero[17] = 0x8, 0x0
        packed = bytes(signed_zero[2 * i] | (signed_zero[2 * i + 1] << 4) for i in range(16))
        block = mv.source_group_to_gguf_block(packed, 127)
        self.assertEqual(mv.gguf_block_to_codes(block), (127, signed_zero))
        self.assertEqual(mv.gguf_block_to_codes(block)[1][0], 0x0)
        self.assertEqual(mv.gguf_block_to_codes(block)[1][16], 0x8)
        self.assertEqual(mv.gguf_block_to_codes(block)[1][1], 0x8)
        self.assertEqual(mv.gguf_block_to_codes(block)[1][17], 0x0)
        tie_codes = [0x0, 0x8, 0x1, 0x9, 0x3, 0xB, 0x7, 0xF] * 4
        packed = bytes(tie_codes[2 * i] | (tie_codes[2 * i + 1] << 4) for i in range(16))
        self.assertEqual(mv.gguf_block_to_codes(mv.source_group_to_gguf_block(packed, 1)), (1, tie_codes))
        for code in range(16):
            codes = [code] * 32
            block = mv.source_codes_to_gguf_block(254, codes)
            self.assertEqual(mv.gguf_block_to_codes(block), (254, codes))
        self.assertEqual(mv.scale_value(0), math.ldexp(1.0, -127))
        self.assertEqual(mv.scale_value(127), 1.0)
        self.assertEqual(mv.scale_value(254), math.ldexp(1.0, 127))
        with self.assertRaises(mv.LayoutError):
            mv.scale_value(255)
        with self.assertRaises(mv.LayoutError):
            mv.scale_value(-1)
        with self.assertRaises(mv.LayoutError):
            mv.scale_value(256)
        with self.assertRaises(mv.LayoutError):
            mv.source_codes_to_gguf_block(256, asymmetric)
        with self.assertRaises(mv.LayoutError):
            mv.source_codes_to_gguf_block(1, asymmetric[:-1])
        with self.assertRaises(mv.LayoutError):
            mv.source_codes_to_gguf_block(1, [0] * 31 + [16])
        with self.assertRaises(mv.LayoutError):
            mv.gguf_block_to_codes(b"\0" * 16)
        with self.assertRaises(mv.LayoutError):
            mv.source_group_to_gguf_block(b"\0" * 15, 1)

    def test_malformed_and_swapped_spans_rejected(self):
        base = copy.deepcopy(self.desc0)
        mv.validate_descriptor(base, self.model)

        def rejected(mutator):
            desc = copy.deepcopy(base)
            mutator(desc)
            with self.assertRaises(mv.LayoutError):
                mv.validate_descriptor(desc, self.model)

        def swap_whole(a, b):
            def fn(desc):
                s = desc["spans"]
                s[a], s[b] = s[b], s[a]
                for i, span in enumerate(s):
                    span["index"] = i
            return fn

        def swap_fields(a, b, fields):
            def fn(desc):
                for field in fields:
                    desc["spans"][a][field], desc["spans"][b][field] = (
                        desc["spans"][b][field], desc["spans"][a][field])
            return fn

        rejected(swap_whole(0, 1))
        rejected(swap_fields(0, 1, ["expert_file_offset"]))
        rejected(swap_fields(0, 1, ["tensor_file_offset", "tensor_rel_offset"]))
        rejected(swap_fields(0, 1, ["tensor", "dims", "rows", "cols", "groups_per_row",
                                    "row_bytes", "groups_per_expert", "expert_bytes"]))
        rejected(lambda d: d["spans"][0].__setitem__("expert_file_offset", d["spans"][0]["expert_file_offset"] + 1))
        rejected(lambda d: d["spans"][0].__setitem__("expert_file_offset", d["spans"][0]["expert_file_offset"] + 5849088))
        rejected(lambda d: d["spans"][0].__setitem__("expert_bytes", 5849089))
        rejected(lambda d: d["spans"][0].__setitem__("tensor_file_offset", d["spans"][0]["tensor_file_offset"] + 32))
        rejected(lambda d: d["spans"][0].__setitem__("part", 1))
        rejected(lambda d: d["spans"][0].__setitem__("shard_size", d["spans"][0]["shard_size"] - 1))
        rejected(lambda d: d["spans"][0].__setitem__("dims", [7168, 1536, 512]))
        rejected(lambda d: d["spans"][0].__setitem__("proj", "gate"))
        rejected(lambda d: d["spans"][0].__setitem__("tensor", "blk.4.ffn_up_exps.weight"))
        rejected(lambda d: d["spans"][0].__setitem__("layer", 0))
        rejected(lambda d: d.__setitem__("expert_id", 512))
        rejected(lambda d: d.__setitem__("expert_id", -1))
        rejected(lambda d: d.__setitem__("spans", d["spans"][:-1]))
        rejected(lambda d: d["spans"].__setitem__(1, copy.deepcopy(d["spans"][0])))
        rejected(lambda d: d.__setitem__("schema", "wrong"))
        rejected(lambda d: d["layout"].__setitem__("ggml_type", 30))
        rejected(lambda d: d["layout"].__setitem__("block_size", 64))
        rejected(lambda d: d["projections"]["up"].__setitem__("row_bytes", 815))
        rejected(lambda d: d["moe_layers"].__setitem__(0, 0))
        rejected(lambda d: d["shards"][0].pop("file"))

        valid = _minimal_header()
        self.assertEqual(mv.parse_gguf_header_bytes(valid, header_only=True)["tensor_count"], 0)
        bad_magic = b"GGUX" + valid[4:]
        with self.assertRaises(mv.LayoutError):
            mv.parse_gguf_header_bytes(bad_magic, header_only=True)
        bad_version = valid[:4] + struct.pack("<I", 2) + valid[8:]
        with self.assertRaises(mv.LayoutError):
            mv.parse_gguf_header_bytes(bad_version, header_only=True)
        with self.assertRaises(mv.LayoutError):
            mv.parse_gguf_header_bytes(valid[:12], header_only=True)
        with self.assertRaises(mv.LayoutError):
            mv.parse_gguf_header_bytes(valid + b"x", header_only=True)
        align3 = _minimal_header(
            kvs=[("general.alignment", 4, struct.pack("<I", 3))],
            alignment=3,
        )
        with self.assertRaises(mv.LayoutError):
            mv.parse_gguf_header_bytes(align3, header_only=True)
        huge_key = b"GGUF" + struct.pack("<IQQ", 3, 0, 1) + struct.pack("<Q", 1 << 63)
        with self.assertRaises(mv.LayoutError):
            mv.parse_gguf_header_bytes(huge_key, header_only=True)
        huge_array = (b"GGUF" + struct.pack("<IQQ", 3, 0, 1)
                      + struct.pack("<Q", 1) + b"x" + struct.pack("<I", 9)
                      + struct.pack("<IQ", 0, 1 << 63))
        with self.assertRaises(mv.LayoutError):
            mv.parse_gguf_header_bytes(huge_array, header_only=True)
        bad_tensor = _minimal_header(tensors=[("x", [32], 999, 0)])
        with self.assertRaises(mv.LayoutError):
            mv.parse_gguf_header_bytes(bad_tensor, header_only=True)
        bad_dims = _minimal_header(tensors=[("x", [0, 32], 39, 0)])
        with self.assertRaises(mv.LayoutError):
            mv.parse_gguf_header_bytes(bad_dims, header_only=True)

    def test_descriptor_json_roundtrip_and_cli_contract(self):
        text = json.dumps(self.desc0, sort_keys=True)
        restored = json.loads(text)
        mv.validate_descriptor(restored, self.model)
        self.assertEqual(restored, self.desc0)
        with self.assertRaises(mv.LayoutError):
            mv.build_descriptor(self.model, 512)
        with self.assertRaises(mv.LayoutError):
            mv.build_descriptor(self.model, -1)
        with self.assertRaises(mv.LayoutError):
            mv.locate_group(self.desc0["spans"][0], -1, 0)
        with self.assertRaises(mv.LayoutError):
            mv.locate_group(self.desc0["spans"][0], 0, -1)
        with self.assertRaises(mv.LayoutError):
            mv.locate_group(self.desc0["spans"][0], self.desc0["spans"][0]["rows"], 0)
        with self.assertRaises(mv.LayoutError):
            mv.locate_group(self.desc0["spans"][0], 0, self.desc0["spans"][0]["groups_per_row"])


if __name__ == "__main__":
    unittest.main()
