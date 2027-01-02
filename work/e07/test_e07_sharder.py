#!/usr/bin/env python3
"""E07 synthetic test of the real sharder admission path. No weights are read.

Inputs are read-only: cycle/e05 (shard_model.py, gate.py, sanitized bundles) and
cycle/public (ds-stock config and index). Shapes come from work/e07/geom_model.py,
which is derived from the published config, not from the sharder.

Run: taskset -c 11 python3 work/e07/test_e07_sharder.py
"""
import gc
import json
import os
import re
import struct
import sys
import tempfile
import unittest
from pathlib import Path

HERE = Path(__file__).resolve().parent
CYCLE = Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(CYCLE / "e05"))

import geom_model as gm  # noqa: E402
import gate  # noqa: E402
import shard_model as sm  # noqa: E402

CFG = json.loads((CYCLE / "public/ds-stock-config.json").read_text())
PUB_INDEX = json.loads((CYCLE / "public/ds-stock-model.safetensors.index.json").read_text())
STOCK_NAMES = sorted(PUB_INDEX["weight_map"])
TARGET_BUNDLE = json.loads((CYCLE / "e05/bundles/target.json").read_text())
STOCK_BUNDLE = json.loads((CYCLE / "e05/bundles/stock.json").read_text())
TARGET_NAMES = sorted(TARGET_BUNDLE["names"])
CONSOLIDATED = json.loads((CYCLE / "public/consolidated.safetensors.index.json").read_text())
CONSOLIDATED_NAMES = sorted(CONSOLIDATED["weight_map"])

SPEC = sm.real_target_spec()
DFLY_SPEC = sm.real_dfly2_spec()


class MetaCheckpoint:
    """Metadata-only stand-in. build_plan reads exactly one attribute: .tensors."""

    def __init__(self, table):
        self.tensors = {
            name: sm.TensorMeta(
                name=name, dtype=dtype, stored_shape=tuple(shape),
                source_file="model-00001-of-00048.safetensors", source_file_size=0,
                data_offset=0, header_bytes=0, abs_offset=0,
                length=gm._prod(shape) * gm.DTYPE_BYTES[dtype],
            )
            for name, (dtype, shape) in table.items()
        }


TARGET_TABLE = gm.tensor_table(TARGET_NAMES, CFG)
STOCK_TABLE = gm.tensor_table(STOCK_NAMES, CFG)
_PLAN = None


def target_plan():
    global _PLAN
    if _PLAN is None:
        _PLAN = sm.build_plan(SPEC, MetaCheckpoint(TARGET_TABLE))
    return _PLAN


def with_entry(table, name, dtype, shape):
    out = dict(table)
    out[name] = (dtype, tuple(shape))
    return out


def without_entry(table, name):
    out = dict(table)
    out.pop(name)
    return out


def shard_sizes(bundle):
    tree = {e["path"]: e for e in (bundle.get("tree") or [])}
    return sum(e["size"] for p, e in tree.items()
               if re.match(r"^model-\d+-of-\d+\.safetensors$", p))


def codes(result):
    return {f["code"] for f in result["findings"] if f["severity"] == "blocking"}


class TestByteAccounting(unittest.TestCase):
    def test_model_reproduces_published_stock_total_to_the_byte(self):
        self.assertEqual(gm.payload_bytes(STOCK_TABLE), PUB_INDEX["metadata"]["total_size"])

    def test_sharder_agrees_with_independent_model(self):
        plan = target_plan()
        summary = sm.summarize_plan(plan)
        self.assertEqual(int(summary["unique_payload_bytes"]), gm.payload_bytes(TARGET_TABLE))

    def test_stale_index_total_size_is_exactly_the_native_bf16_promotion(self):
        declared = TARGET_BUNDLE["index_metadata"]["total_size"]
        model = gm.payload_bytes(TARGET_TABLE)
        dropped = sorted(set(STOCK_TABLE) - set(TARGET_TABLE))
        self.assertEqual(len(dropped), 160)
        dropped_bytes = sum(gm._prod(STOCK_TABLE[n][1]) * gm.DTYPE_BYTES[STOCK_TABLE[n][0]]
                            for n in dropped)
        promoted = [n for n in TARGET_TABLE
                    if n.endswith(".weight")
                    and n[:-7] + ".scale" in set(STOCK_NAMES)
                    and n[:-7] + ".scale" not in set(TARGET_NAMES)]
        self.assertEqual(len(promoted), 160)
        gain = sum(gm._prod(TARGET_TABLE[n][1]) * gm.DTYPE_BYTES[TARGET_TABLE[n][0]]
                   - gm._prod(STOCK_TABLE[n][1]) * gm.DTYPE_BYTES[STOCK_TABLE[n][0]]
                   for n in promoted)
        self.assertEqual(gain - dropped_bytes, model - gm.payload_bytes(STOCK_TABLE))
        self.assertEqual(declared - model, -(gain - dropped_bytes))

    def test_pinned_tree_matches_model_within_header_overhead(self):
        stock_overhead = shard_sizes(STOCK_BUNDLE) - gm.payload_bytes(STOCK_TABLE)
        target_overhead = shard_sizes(TARGET_BUNDLE) - gm.payload_bytes(TARGET_TABLE)
        self.assertEqual(stock_overhead, 10689944)
        self.assertEqual(target_overhead, 10676008)
        self.assertLess(target_overhead, stock_overhead)
        self.assertLess(stock_overhead - target_overhead, 160 * 128)

    def test_only_text_attention_bytes_differ(self):
        fs, ft = gm.per_family_bytes(STOCK_TABLE), gm.per_family_bytes(TARGET_TABLE)
        for key in ("engram_tables", "routed_experts", "mtp", "vision", "text_other"):
            self.assertEqual(fs[key], ft[key], key)
        self.assertEqual(ft["text_attention"] - fs["text_attention"], 3718809600)


class TestSharderAdmission(unittest.TestCase):
    def test_pinned_name_set_is_admitted_with_identity_names(self):
        plan = target_plan()
        self.assertEqual(set(plan.tensors) | plan.engram_table_names, set(TARGET_NAMES))
        self.assertEqual(len(plan.tensors), 95921)
        self.assertEqual(sorted(plan.engram_table_names),
                         ["layers.1.engram.embed.scale", "layers.1.engram.embed.weight",
                          "layers.14.engram.embed.scale", "layers.14.engram.embed.weight"])
        sections = {}
        for name, tp in plan.tensors.items():
            sections[tp.section] = sections.get(tp.section, 0) + 1
        self.assertEqual(sections, {"text": 93254, "mtp": 2401, "vision": 266})

    def test_no_dtype_conversion_and_scale_partner_rules(self):
        plan = target_plan()
        for name, tp in plan.tensors.items():
            self.assertEqual(tp.dtype, TARGET_TABLE[name][0], name)
            self.assertEqual(tuple(tp.stored_shape), tuple(TARGET_TABLE[name][1]), name)
            if tp.dtype == "BF16" and name.endswith(".weight"):
                self.assertIsNone(tp.scale_partner, name)
            if tp.dtype == "F8_E4M3":
                self.assertIsNotNone(tp.scale_partner, name)
        bf16_attn = [n for n in plan.tensors
                     if re.match(r"^layers\.\d+\.attn\.(wq_a|wq_b|wkv|wo_b)\.weight$", n)]
        self.assertEqual(len(bf16_attn), 160)
        for n in bf16_attn:
            self.assertEqual(plan.tensors[n].dtype, "BF16")
            self.assertIsNone(plan.tensors[n].scale_partner)

    def test_stock_profile_is_rejected_not_converted(self):
        with self.assertRaises(sm.ShardError) as ctx:
            sm.build_plan(SPEC, MetaCheckpoint(STOCK_TABLE))
        self.assertIn("unexpected scale for BF16", str(ctx.exception))
        gc.collect()

    def test_scale_without_fp8_weight_is_rejected(self):
        table = with_entry(TARGET_TABLE, "layers.0.attn.wq_a.scale", "F8_E8M0", (40, 160))
        with self.assertRaises(sm.ShardError) as ctx:
            sm.build_plan(SPEC, MetaCheckpoint(table))
        self.assertIn("unexpected scale for BF16 wq_a", str(ctx.exception))
        gc.collect()

    def test_fp8_weight_without_scale_is_rejected(self):
        table = with_entry(TARGET_TABLE, "layers.0.attn.wq_a.weight", "F8_E4M3", (1280, 5120))
        with self.assertRaises(sm.ShardError):
            sm.build_plan(SPEC, MetaCheckpoint(table))
        gc.collect()

    def test_wrong_dtype_is_rejected(self):
        table = with_entry(TARGET_TABLE, "layers.0.attn.wq_a.weight", "F32", (1280, 5120))
        with self.assertRaises(sm.ShardError) as ctx:
            sm.build_plan(SPEC, MetaCheckpoint(table))
        self.assertIn("expected BF16", str(ctx.exception))
        gc.collect()

    def test_missing_required_tensor_is_rejected(self):
        table = without_entry(TARGET_TABLE, "layers.7.attn.wq_b.weight")
        with self.assertRaises(sm.ShardError) as ctx:
            sm.build_plan(SPEC, MetaCheckpoint(table))
        self.assertIn("missing", str(ctx.exception))
        gc.collect()

    def test_unknown_tensor_is_rejected(self):
        table = with_entry(TARGET_TABLE, "layers.0.attn.mystery.weight", "BF16", (8, 8))
        with self.assertRaises(sm.ShardError) as ctx:
            sm.build_plan(SPEC, MetaCheckpoint(table))
        self.assertIn("unclassified", str(ctx.exception))
        gc.collect()

    def test_wrong_architecture_names_are_rejected(self):
        wrong_family = {n: ("BF16", (8,)) for n in CONSOLIDATED_NAMES[:64]}
        with self.assertRaises(sm.ShardError):
            sm.build_plan(SPEC, MetaCheckpoint(wrong_family))
        gc.collect()

    def test_drafter_and_target_paths_are_separate(self):
        with self.assertRaises(sm.ShardError):
            sm.build_plan(DFLY_SPEC, MetaCheckpoint(TARGET_TABLE))
        gc.collect()
        dfly_names = json.loads((CYCLE / "e05/bundles/dfly.json").read_text())["names"]
        with self.assertRaises(sm.ShardError):
            sm.build_plan(SPEC, MetaCheckpoint({n: ("BF16", (8,)) for n in dfly_names}))
        gc.collect()


class TestThreeRankGeometry(unittest.TestCase):
    def test_slices_tile_every_source_tensor_exactly(self):
        plan = target_plan()
        for name, tp in plan.tensors.items():
            itemsize = gm.DTYPE_BYTES[tp.dtype]
            if tp.replicated:
                for r in range(sm.WORLD_SIZE):
                    self.assertEqual(tp.local_lengths[r], tp.source_length, name)
                continue
            seen = []
            for r in range(sm.WORLD_SIZE):
                for sl in tp.per_rank_slices[r]:
                    seen.append((sl.origin, sl.extent, r))
            seen.sort()
            cursor = 0
            for origin, extent, _ in seen:
                self.assertEqual(origin, cursor, name)
                cursor += extent
            if tp.axis == "row":
                dim = tp.stored_shape[0]
            elif tp.axis == "col":
                dim = tp.stored_shape[1]
            else:
                dim = gm._prod(tp.stored_shape)
            self.assertEqual(cursor, dim, name)
            self.assertEqual(sum(tp.local_lengths), tp.source_length, name)
            self.assertTrue(all(l % itemsize == 0 for l in tp.local_lengths), name)

    def test_local_length_matches_local_shape(self):
        plan = target_plan()
        for name, tp in plan.tensors.items():
            itemsize = gm.DTYPE_BYTES[tp.dtype]
            for r in range(sm.WORLD_SIZE):
                self.assertEqual(tp.local_lengths[r],
                                 gm._prod(tp.local_shapes[r]) * itemsize, name)

    def test_attention_groups_rotate_two_three_three(self):
        plan = target_plan()
        grp_rows = SPEC.group_rows
        for layer in range(SPEC.text_layers):
            tp = plan.tensors["layers.%d.attn.wq_b.weight" % layer]
            owned = {}
            for r in range(sm.WORLD_SIZE):
                groups = []
                for sl in tp.per_rank_slices[r]:
                    self.assertEqual(sl.origin % grp_rows, 0)
                    self.assertEqual(sl.extent % grp_rows, 0)
                    groups.extend(range(sl.origin // grp_rows,
                                        (sl.origin + sl.extent) // grp_rows))
                owned[r] = sorted(groups)
            special = layer % sm.WORLD_SIZE
            self.assertEqual(len(owned[special]), 2, layer)
            for r in range(sm.WORLD_SIZE):
                if r != special:
                    self.assertEqual(len(owned[r]), 3, (layer, r))
            self.assertEqual(sorted(sum(owned.values(), [])), list(range(SPEC.o_groups)))

    def test_engram_columns_and_rows_partition_the_published_table(self):
        plan = target_plan()
        published = CFG["text_config"]["engram_num_embeddings"]
        for idx, layer in enumerate(plan.engram_layers):
            self.assertEqual(sum(rp.local_rows for rp in layer.rank_plans), published[idx])
            for rp in layer.rank_plans:
                self.assertEqual(len(rp.columns), SPEC.engram_n_cols // sm.WORLD_SIZE)
                self.assertEqual(rp.file_size,
                                 rp.blocks * sm.ENGRAM_BLOCK_BYTES)
                self.assertEqual(rp.blocks,
                                 (rp.local_rows + sm.ENGRAM_ROWS_PER_BLOCK - 1)
                                 // sm.ENGRAM_ROWS_PER_BLOCK)

    def test_rank_payloads_stay_within_one_percent(self):
        summary = sm.summarize_plan(target_plan())
        totals = [int(r["resident_payload_bytes"]) for r in summary["ranks"]]
        self.assertEqual(len(totals), 3)
        self.assertLess(max(totals) - min(totals), max(totals) // 100)
        resident = sum(totals)
        unique_resident = gm.payload_bytes(TARGET_TABLE) - sum(
            layer.weight_meta.length + layer.scale_meta.length
            for layer in target_plan().engram_layers)
        self.assertGreaterEqual(resident, unique_resident)


def write_safetensors(path, entries, tail=b"", header_patch=None):
    header, blobs, offset = {}, [], 0
    for name, dtype, shape, data in entries:
        header[name] = {"dtype": dtype, "shape": list(shape),
                        "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        blobs.append(data)
    if header_patch:
        header_patch(header)
    blob = json.dumps(header).encode()
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(blob)))
        fh.write(blob)
        for b in blobs:
            fh.write(b)
        fh.write(tail)


class TestCheckpointParserRejectsPayloadMismatch(unittest.TestCase):
    """Real Checkpoint parser on tiny synthetic files. No model weights."""

    def _dir(self, entries=None, index=None, tail=b"", header_patch=None, extra=None):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        write_safetensors(root / "model-00001-of-00001.safetensors",
                          entries if entries is not None
                          else [("a.weight", "BF16", (4, 4), b"\x00" * 32)],
                          tail=tail, header_patch=header_patch)
        if index is not None:
            (root / "model.safetensors.index.json").write_text(json.dumps(index))
        for name in (extra or []):
            (root / name).write_bytes(b"")
        return root

    def test_accepts_a_well_formed_file(self):
        root = self._dir()
        ckpt = sm.Checkpoint(root)
        self.assertEqual(ckpt.tensors["a.weight"].length, 32)

    def test_rejects_length_that_contradicts_shape(self):
        root = self._dir(header_patch=lambda h: h["a.weight"].__setitem__("shape", [4, 8]))
        with self.assertRaises(sm.ShardError) as ctx:
            sm.Checkpoint(root)
        self.assertIn("!= shape/dtype", str(ctx.exception))

    def test_rejects_offsets_out_of_range(self):
        root = self._dir(header_patch=lambda h: h["a.weight"].__setitem__(
            "data_offsets", [0, 4096]))
        with self.assertRaises(sm.ShardError) as ctx:
            sm.Checkpoint(root)
        self.assertIn("offsets out of range", str(ctx.exception))

    def test_rejects_trailing_bytes(self):
        root = self._dir(tail=b"\x00" * 16)
        with self.assertRaises(sm.ShardError) as ctx:
            sm.Checkpoint(root)
        self.assertIn("trailing bytes", str(ctx.exception))

    def test_rejects_hole_between_tensors(self):
        root = self._dir(entries=[("a.weight", "BF16", (4, 4), b"\x00" * 32),
                                  ("b.weight", "BF16", (4, 4), b"\x00" * 32)],
                         tail=b"\x00" * 32,
                         header_patch=lambda h: h["b.weight"].__setitem__(
                             "data_offsets", [64, 96]))
        with self.assertRaises(sm.ShardError) as ctx:
            sm.Checkpoint(root)
        self.assertIn("hole", str(ctx.exception))

    def test_rejects_unsupported_dtype(self):
        root = self._dir(header_patch=lambda h: h["a.weight"].__setitem__("dtype", "U8"))
        with self.assertRaises(sm.ShardError) as ctx:
            sm.Checkpoint(root)
        self.assertIn("unsupported dtype", str(ctx.exception))

    def test_rejects_missing_shard(self):
        root = self._dir(index={"weight_map": {"a.weight": "model-00002-of-00002.safetensors"}})
        with self.assertRaises(sm.ShardError) as ctx:
            sm.Checkpoint(root)
        self.assertIn("missing checkpoint shards", str(ctx.exception))

    def test_rejects_unexpected_shard(self):
        root = self._dir(index={"weight_map": {"a.weight": "model-00001-of-00001.safetensors"}},
                         extra=["model-00002-of-00002.safetensors"])
        with self.assertRaises(sm.ShardError) as ctx:
            sm.Checkpoint(root)
        self.assertIn("unexpected checkpoint shards", str(ctx.exception))

    def test_rejects_index_mapping_mismatch(self):
        root = self._dir(index={"weight_map": {"a.weight": "model-00009-of-00009.safetensors",
                                               "b.weight": "model-00001-of-00001.safetensors"}})
        with self.assertRaises(sm.ShardError):
            sm.Checkpoint(root)

    def test_rejects_incomplete_download(self):
        root = self._dir(extra=["model-00001-of-00001.safetensors.part"])
        with self.assertRaises(sm.ShardError) as ctx:
            sm.Checkpoint(root)
        self.assertIn("incomplete checkpoint files", str(ctx.exception))

    def test_stale_index_total_size_is_not_read_by_the_sharder(self):
        root = self._dir(index={"weight_map": {"a.weight": "model-00001-of-00001.safetensors"},
                                "metadata": {"total_size": 999999999}})
        ckpt = sm.Checkpoint(root)
        self.assertEqual(ckpt.tensors["a.weight"].length, 32)


class TestGateIdentity(unittest.TestCase):
    def test_pinned_target_is_blocked_only_by_the_stale_size_field(self):
        result = gate.evaluate(TARGET_BUNDLE, gate.TRACK)
        self.assertEqual(result["verdict"], "FAIL")
        self.assertEqual(codes(result), {"INDEX_TOTAL_SIZE_INCONSISTENT"})
        original = gate.CHECK_INDEX_SIZE
        try:
            gate.CHECK_INDEX_SIZE = False
            relaxed = gate.evaluate(TARGET_BUNDLE, gate.TRACK)
        finally:
            gate.CHECK_INDEX_SIZE = original
        self.assertEqual(relaxed["verdict"], "PASS")

    def test_wrong_tokenizer_is_rejected(self):
        bundle = json.loads(json.dumps(TARGET_BUNDLE))
        bundle["blobs"]["tokenizer.json"] = "0" * 40
        result = gate.evaluate(bundle, gate.TRACK)
        self.assertIn("TOKENIZER_IDENTITY_MISMATCH", codes(result))

    def test_wrong_revision_is_rejected(self):
        bundle = json.loads(json.dumps(TARGET_BUNDLE))
        bundle["repo"]["revision"] = "b" * 40
        result = gate.evaluate(bundle, gate.TRACK)
        self.assertIn("LINEAGE_MISMATCH", codes(result))

    def test_wrong_architecture_is_rejected(self):
        bundle = json.loads(json.dumps(TARGET_BUNDLE))
        bundle["config"]["architectures"] = ["LlamaForCausalLM"]
        result = gate.evaluate(bundle, gate.TRACK)
        self.assertIn("FAMILY_MISMATCH", codes(result))

    def test_missing_tensor_is_rejected(self):
        bundle = json.loads(json.dumps(TARGET_BUNDLE))
        bundle["names"].remove("layers.0.attn.wq_b.weight")
        result = gate.evaluate(bundle, gate.TRACK)
        self.assertIn("REQUIRED_NAME_MISSING", codes(result))

    def test_payload_digest_conflict_is_rejected(self):
        bundle = json.loads(json.dumps(TARGET_BUNDLE))
        bundle["local_digests"]["model.safetensors.index.json"]["git_blob_sha1"] = "0" * 40
        result = gate.evaluate(bundle, gate.TRACK)
        self.assertIn("PROVENANCE_CONFLICT", codes(result))

    def test_local_file_outside_the_pinned_tree_is_rejected(self):
        bundle = json.loads(json.dumps(TARGET_BUNDLE))
        bundle["local_digests"]["model-00001-of-00048.safetensors"] = {
            "bytes": 1, "git_blob_sha1": "0" * 40, "sha256": "0" * 64}
        result = gate.evaluate(bundle, gate.TRACK)
        self.assertIn("PROVENANCE_CONFLICT", codes(result))

    def test_pinned_digest_conflict_control_is_rejected(self):
        bundle = json.loads((CYCLE / "e05/bundles/target_digest_conflict.json").read_text())
        result = gate.evaluate(bundle, gate.TRACK)
        self.assertIn("PROVENANCE_CONFLICT", codes(result))

    def test_proposed_and_pinned_drafters_are_not_admitted(self):
        for name in ("dfly.json", "dspine2.json"):
            bundle = json.loads((CYCLE / "e05/bundles" / name).read_text())
            result = gate.evaluate(bundle, gate.TRACK)
            self.assertEqual(result["verdict"], "FAIL", name)
            self.assertIn("DRAFTER_TARGET_LINEAGE_MISMATCH", codes(result), name)


if __name__ == "__main__":
    unittest.main(verbosity=2)
