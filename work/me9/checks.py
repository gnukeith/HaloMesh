#!/usr/bin/env python3
"""checks.py - structural checks that surround the per-tensor binding verdicts.

Every check returns a record with an explicit status: PASS, FAIL, or
UNAVAILABLE.  UNAVAILABLE is never a pass: it means the declarations or the
payload needed to decide were not supplied.
"""

from __future__ import annotations

import os
import struct
from typing import Dict, List, Optional, Sequence, Tuple

import contracts as C
import ggufdecl
import validator as V

STATUS_PASS = "PASS"
STATUS_FAIL = "FAIL"
STATUS_UNAVAILABLE = "UNAVAILABLE"


def _rec(name: str, status: str, detail: str, **extra) -> dict:
    out = {"check": name, "status": status, "detail": detail}
    out.update(extra)
    return out


def declared_byte_sums(gset: V.GgufSet) -> Tuple[Dict[int, int], List[str]]:
    """Declared payload bytes per ggml type id, from declarations only."""
    sums: Dict[int, int] = {}
    problems: List[str] = []
    for t, _si in gset.tensors.values():
        try:
            n = t.nbytes()
        except ggufdecl.GgufError as exc:
            problems.append(f"{t.name}: {exc.code}: {exc.detail}")
            continue
        sums[t.type_id] = sums.get(t.type_id, 0) + n
    return sums, problems


def _byte_evidence(sums: Dict[int, int]) -> dict:
    out = {ggufdecl.GGML_TYPES[tid][0]: n for tid, n in sorted(sums.items())}
    out["total"] = sum(sums.values())
    return out


# --------------------------------------------------------------------------
# block layout: GGUF per-block evidence vs the native pattern
# --------------------------------------------------------------------------
def expected_block_layout(geo: C.NativeGeometry, groups: List[C.Group]) -> List[dict]:
    mixers = [g for g in groups if g.is_mixer]
    dense_after = {c.leader - 1 for c in groups if c.char == "-"}
    out = []
    for i, g in enumerate(mixers):
        out.append({
            "block": i,
            "native_layer": g.leader,
            "mixer_kind": "gdp" if g.char == "M" else "mqa",
            "moe": g.moe,
            "dense_attached": g.leader in dense_after,
        })
    return out


def observed_block_layout(gset: V.GgufSet, geo: C.NativeGeometry) -> List[dict]:
    kv_heads = gset.meta_array("nemochonk.attention.head_count_kv") or []
    ffn_len = gset.meta_array("nemochonk.feed_forward_length") or []
    exp_len = gset.meta_array("nemochonk.expert_feed_forward_length") or []
    out = []
    for b in gset.blocks():
        dec = gset.block_tensors(b)
        kinds = {
            "has_ssm": any(s.startswith("ssm_") for s in dec),
            "has_indexer": any(s.startswith("indexer.") for s in dec),
            "has_router": "ffn_gate_inp.weight" in dec,
            "has_dense_ffn": "ffn_up.weight" in dec and "ffn_down.weight" in dec,
        }
        k = dec.get("attn_k.weight")
        out.append({
            "block": b,
            "meta_kv_heads": kv_heads[b] if b < len(kv_heads) else None,
            "meta_ffn_length": ffn_len[b] if b < len(ffn_len) else None,
            "meta_expert_ffn_length": exp_len[b] if b < len(exp_len) else None,
            "attn_k_dims": list(k[0].dims) if k else None,
            **kinds,
        })
    return out


def check_block_layout(gset: V.GgufSet, geo: C.NativeGeometry,
                       groups: List[C.Group]) -> dict:
    exp = expected_block_layout(geo, groups)
    obs = observed_block_layout(gset, geo)
    problems: List[str] = []
    internal: List[str] = []
    if len(obs) != len(exp):
        problems.append(f"declared {len(obs)} blocks, native pattern has {len(exp)} mixers")
    by_block = {o["block"]: o for o in obs}
    for e in exp:
        o = by_block.get(e["block"])
        if o is None:
            problems.append(f"block {e['block']} missing")
            continue
        want_kv = geo.n_kv_heads if e["mixer_kind"] == "mqa" else 0
        if o["meta_kv_heads"] is not None and o["meta_kv_heads"] != want_kv:
            problems.append(f"block {e['block']}: kv heads {o['meta_kv_heads']} != {want_kv}")
        if e["mixer_kind"] == "mqa" and not o["has_indexer"]:
            problems.append(f"block {e['block']}: native MQA mixer but no indexer tensors")
        if e["mixer_kind"] == "gdp" and not o["has_ssm"]:
            problems.append(f"block {e['block']}: native GDP mixer but no ssm tensors")
        if e["mixer_kind"] == "gdp" and o["has_indexer"]:
            problems.append(f"block {e['block']}: indexer tensors on a GDP mixer")
        if e["moe"] != o["has_router"]:
            problems.append(f"block {e['block']}: router presence {o['has_router']} != {e['moe']}")
        if e["dense_attached"] != o["has_dense_ffn"]:
            problems.append(f"block {e['block']}: dense ffn {o['has_dense_ffn']} != {e['dense_attached']}")
        if e["moe"]:
            want_exp = geo.expert_hidden
            if o["meta_expert_ffn_length"] != want_exp:
                problems.append(f"block {e['block']}: expert ffn {o['meta_expert_ffn_length']} != {want_exp}")
        else:
            if o["meta_expert_ffn_length"] not in (0, None):
                problems.append(f"block {e['block']}: expert ffn declared on a non-MoE block")
        if o["has_router"] and o["meta_expert_ffn_length"] in (0, None):
            internal.append(f"block {e['block']}: router tensors but no expert ffn metadata")
        if (o["meta_ffn_length"] or 0) > 0 and not o["has_dense_ffn"]:
            internal.append(f"block {e['block']}: ffn length metadata without dense ffn tensors")
        if o["has_dense_ffn"] and not (o["meta_ffn_length"] or 0) > 0:
            internal.append(f"block {e['block']}: dense ffn tensors without ffn length metadata")
    status = STATUS_FAIL if problems else (STATUS_FAIL if internal else STATUS_PASS)
    return _rec("block_layout", status,
                f"{len(exp)} native mixer groups vs {len(obs)} declared blocks; "
                f"{len(problems)} binding mismatches, {len(internal)} internal inconsistencies",
                problems=problems[:40], internal=internal[:40],
                expected=exp[:4], observed=obs[:4])


# --------------------------------------------------------------------------
# tokenizer and position evidence
# --------------------------------------------------------------------------
def _as_f32(x: float) -> float:
    return struct.unpack("<f", struct.pack("<f", x))[0]


def check_tokenizer(gset: V.GgufSet, geo: C.NativeGeometry) -> dict:
    recs = []
    problems = []
    vocab_kv = gset.meta_value("nemochonk.vocab_size")
    tokens = gset.meta.get("tokenizer.ggml.tokens")
    scores = gset.meta.get("tokenizer.ggml.scores")
    ttypes = gset.meta.get("tokenizer.ggml.token_type")
    if vocab_kv is None:
        recs.append(_rec("vocab_size_kv", STATUS_UNAVAILABLE, "nemochonk.vocab_size not declared"))
    elif vocab_kv != geo.vocab:
        problems.append(f"declared vocab {vocab_kv} != native {geo.vocab}")
    if tokens is None:
        recs.append(_rec("tokens_array", STATUS_UNAVAILABLE, "tokenizer.ggml.tokens not declared"))
    elif tokens.array_len != geo.vocab:
        problems.append(f"tokens array has {tokens.array_len} entries, native vocab {geo.vocab}")
    if scores is not None and tokens is not None and scores.array_len != tokens.array_len:
        problems.append("scores array length != tokens array length")
    if ttypes is not None and tokens is not None and ttypes.array_len != tokens.array_len:
        problems.append("token_type array length != tokens array length")
    for key in ("tokenizer.ggml.model", "tokenizer.ggml.bos_token_id",
                "tokenizer.ggml.eos_token_id"):
        if gset.meta.get(key) is None:
            recs.append(_rec(key, STATUS_UNAVAILABLE, f"{key} not declared"))
    emb = gset.tensors.get("token_embd.weight")
    out = gset.tensors.get("output.weight")
    if emb is None or out is None:
        recs.append(_rec("embedding_tensors", STATUS_UNAVAILABLE,
                         "token_embd.weight or output.weight not declared"))
    else:
        want = (geo.dim, geo.vocab)
        for nm, t in (("token_embd.weight", emb[0]), ("output.weight", out[0])):
            if tuple(t.dims) != want:
                problems.append(f"{nm} dims {list(t.dims)} != {list(want)}")
        if geo.tied_embeddings and emb[0].offset != out[0].offset:
            problems.append("native declares tied embeddings but the two tensors differ")
    status = STATUS_FAIL if problems else STATUS_PASS
    return _rec("tokenizer_evidence", status,
                f"native vocab {geo.vocab}; declared vocab {vocab_kv}; "
                f"tokens {tokens.array_len if tokens else None}",
                problems=problems, sub=recs,
                bos=gset.meta_value("tokenizer.ggml.bos_token_id"),
                eos=gset.meta_value("tokenizer.ggml.eos_token_id"),
                unk=gset.meta_value("tokenizer.ggml.unknown_token_id"),
                pad=gset.meta_value("tokenizer.ggml.padding_token_id"),
                model=gset.meta_value("tokenizer.ggml.model"),
                pre=gset.meta_value("tokenizer.ggml.pre"))


def check_position(gset: V.GgufSet, geo: C.NativeGeometry) -> dict:
    problems = []
    ctx = gset.meta_value("nemochonk.context_length")
    if ctx is None:
        return _rec("position_evidence", STATUS_UNAVAILABLE,
                    "nemochonk.context_length not declared")
    if ctx != geo.max_position_embeddings:
        problems.append(f"context {ctx} != native max_position_embeddings "
                        f"{geo.max_position_embeddings}")
    base = gset.meta_value("nemochonk.rope.freq_base")
    if base is None:
        problems.append("rope.freq_base not declared")
    elif _as_f32(base) != _as_f32(geo.rope_theta):
        problems.append(f"rope freq base {base} != native rope_theta {geo.rope_theta}")
    eps = gset.meta_value("nemochonk.attention.layer_norm_rms_epsilon")
    if eps is None:
        problems.append("attention rms epsilon not declared")
    elif _as_f32(eps) != _as_f32(geo.norm_eps):
        problems.append(f"rms epsilon {eps} != native norm_eps {geo.norm_eps}")
    key_len = gset.meta_value("nemochonk.attention.key_length")
    val_len = gset.meta_value("nemochonk.attention.value_length")
    if key_len != geo.head_dim or val_len != geo.head_dim:
        problems.append(f"key/value length {key_len}/{val_len} != native head_dim {geo.head_dim}")
    status = STATUS_FAIL if problems else STATUS_PASS
    return _rec("position_evidence", status,
                f"context {ctx} vs native {geo.max_position_embeddings}; "
                f"rope base {base} vs {geo.rope_theta}; rms eps {eps} vs {geo.norm_eps} "
                f"(floats compared as float32)",
                problems=problems)


# --------------------------------------------------------------------------
# proposer exclusion
# --------------------------------------------------------------------------
def check_proposer_exclusion(gset: V.GgufSet, geo: C.NativeGeometry,
                             groups: List[C.Group]) -> dict:
    bad_names = [n for n in gset.tensors if C.is_forbidden_proposer_ident(n)]
    bad_keys = [k for k in gset.meta if C.is_forbidden_proposer_ident(k)]
    mixers = [g for g in groups if g.is_mixer]
    block_count = gset.meta_value("nemochonk.block_count")
    problems = []
    if bad_names:
        problems.append(f"{len(bad_names)} proposer identifiers in tensor names: {bad_names[:4]}")
    if bad_keys:
        problems.append(f"{len(bad_keys)} proposer identifiers in metadata keys: {bad_keys[:4]}")
    if block_count is None:
        problems.append("nemochonk.block_count not declared")
    elif block_count != len(mixers):
        problems.append(f"block_count {block_count} != native mixer count {len(mixers)}")
    status = STATUS_FAIL if problems else STATUS_PASS
    return _rec("proposer_exclusion", status,
                f"{len(bad_names)} forbidden tensor names, {len(bad_keys)} forbidden keys, "
                f"block_count {block_count} vs {len(mixers)} native mixers",
                problems=problems,
                cite=C.OBL_CITES["forbidden"],
                native_mtp_layers=geo.mtp_layers,
                note=("the native contract declares an MTP block; a no-mtp variant cannot "
                      "satisfy the whole native contract even when the trunk binds"))


# --------------------------------------------------------------------------
# payload availability
# --------------------------------------------------------------------------
def check_payload_availability(gset: V.GgufSet) -> dict:
    rows = []
    problems = []
    for si, h in enumerate(gset.shards):
        try:
            spans = ggufdecl.tensor_spans(h)
        except ggufdecl.GgufError as exc:
            problems.append(f"shard {si}: {exc.code}: {exc.detail}")
            continue
        end = max((hi for _t, _lo, hi in spans), default=h.data_offset)
        present = max(0, h.file_size - h.data_offset)
        declared = end - h.data_offset
        header_only = h.file_size == h.data_offset
        complete = end <= h.file_size
        rows.append({"shard": si, "file_size": h.file_size, "data_offset": h.data_offset,
                     "declared_payload_bytes": declared, "payload_present_bytes": present,
                     "header_only": header_only, "complete": complete})
        if not header_only and not complete:
            problems.append(f"shard {si}: declared payload ends at {end} > file size {h.file_size}")
    if problems:
        status = STATUS_FAIL
    elif rows and all(r["header_only"] for r in rows):
        status = STATUS_UNAVAILABLE
    else:
        status = STATUS_PASS
    return _rec("payload_availability", status,
                "; ".join(f"shard {r['shard']}: {r['payload_present_bytes']} of "
                          f"{r['declared_payload_bytes']} payload bytes present"
                          f"{' (header only)' if r['header_only'] else ''}" for r in rows),
                shards=rows, problems=problems)


# --------------------------------------------------------------------------
# OBLITERATUS self-contract (d65 pinned values)
# --------------------------------------------------------------------------
def check_obl_self_contract(gset: V.GgufSet) -> dict:
    problems = []
    if len(gset.shards) != C.OBL_EXPECTED_TEXT_SHARDS:
        problems.append(f"{len(gset.shards)} text shards != {C.OBL_EXPECTED_TEXT_SHARDS}")
    counts = {0: 0, 30: 0, 39: 0}
    for t, _si in gset.tensors.values():
        counts[t.type_id] = counts.get(t.type_id, 0) + 1
    if len(gset.tensors) != C.OBL_EXPECTED_TEXT_TENSORS:
        problems.append(f"{len(gset.tensors)} tensors != {C.OBL_EXPECTED_TEXT_TENSORS}")
    if counts.get(30, 0) != C.OBL_EXPECTED_TEXT_BF16:
        problems.append(f"{counts.get(30, 0)} BF16 != {C.OBL_EXPECTED_TEXT_BF16}")
    if counts.get(0, 0) != C.OBL_EXPECTED_TEXT_F32:
        problems.append(f"{counts.get(0, 0)} F32 != {C.OBL_EXPECTED_TEXT_F32}")
    if counts.get(39, 0) != C.OBL_EXPECTED_TEXT_MXFP4:
        problems.append(f"{counts.get(39, 0)} MXFP4 != {C.OBL_EXPECTED_TEXT_MXFP4}")
    bsums, bproblems = declared_byte_sums(gset)
    problems += bproblems
    for tid, want in ((30, C.OBL_EXPECTED_TEXT_BF16_BYTES),
                      (0, C.OBL_EXPECTED_TEXT_F32_BYTES),
                      (39, C.OBL_EXPECTED_TEXT_MXFP4_BYTES)):
        got = bsums.get(tid, 0)
        if got != want:
            problems.append(f"declared {ggufdecl.GGML_TYPES[tid][0]} payload {got} B "
                            f"!= pinned {want} B")
    total = sum(bsums.values())
    if total != C.OBL_EXPECTED_TEXT_PAYLOAD_BYTES:
        problems.append(f"declared payload total {total} B != pinned "
                        f"{C.OBL_EXPECTED_TEXT_PAYLOAD_BYTES} B")
    for si, h in enumerate(gset.shards):
        if si < len(C.OBL_TEXT_DATA_OFFSETS) and h.data_offset != C.OBL_TEXT_DATA_OFFSETS[si]:
            problems.append(f"shard {si} data offset {h.data_offset} != "
                            f"{C.OBL_TEXT_DATA_OFFSETS[si]}")
        arch = gset.meta.get("general.architecture")
        if si == 0:
            if arch is None or arch.value != C.OBL_TEXT_ARCHITECTURE:
                problems.append("shard 0 architecture is not nemochonk")
        else:
            if any(kv.key == "general.architecture" for kv in h.kvs):
                problems.append(f"shard {si} declares general.architecture")
    # routed slab identity: layer, kind, shard, relative offset
    slabs = []
    for name, (t, si) in gset.tensors.items():
        parsed = C.parse_routed_slab_name(name)
        if parsed is None:
            continue
        layer, kind = parsed
        if layer not in C.OBL_MOE_LAYER_IDS:
            problems.append(f"{name}: layer {layer} is not a pinned MoE block")
        if tuple(t.dims) != C.expected_slab_dims(kind):
            problems.append(f"{name}: dims {list(t.dims)} != {list(C.expected_slab_dims(kind))}")
        if t.type_id != 39:
            problems.append(f"{name}: type {t.type_name} is not MXFP4")
        ord_ = C.OBL_MOE_LAYER_IDS.index(layer) * 2 + (0 if kind == "up" else 1)
        want_shard = ord_ // 15
        want_off = (ord_ % 15) * C.OBL_EXPECTED_MXFP4_SLAB_BYTES
        if si != want_shard:
            problems.append(f"{name}: in shard {si}, pinned shard {want_shard}")
        if t.offset != want_off:
            problems.append(f"{name}: offset {t.offset}, pinned {want_off}")
        slabs.append({"name": name, "layer": layer, "kind": kind, "shard": si,
                      "offset": t.offset, "bytes": t.nbytes()})
    if len(slabs) != C.OBL_EXPECTED_TEXT_MXFP4:
        problems.append(f"{len(slabs)} routed slabs != {C.OBL_EXPECTED_TEXT_MXFP4}")
    status = STATUS_FAIL if problems else STATUS_PASS
    return _rec("obl_self_contract", status,
                f"{len(gset.tensors)} tensors ({counts.get(30,0)} BF16 / {counts.get(0,0)} F32 / "
                f"{counts.get(39,0)} MXFP4), {len(slabs)} routed slabs pinned",
                problems=problems[:40],
                cites=[C.OBL_CITES["text_tensors"], C.OBL_CITES["slab_shape"],
                       C.OBL_CITES["native_layout"], C.OBL_CITES["moe_ids"],
                       C.OBL_CITES["text_bytes"]],
                declared_bytes=_byte_evidence(bsums),
                sample_slabs=slabs[:4])


# --------------------------------------------------------------------------
# shard completeness (partial shards)
# --------------------------------------------------------------------------
def check_shard_completeness(gset: V.GgufSet) -> dict:
    problems = []
    declared_count = None
    declared_tensors = None
    for si, local in enumerate(gset.shard_meta):
        no = local.get("split.no")
        cnt = local.get("split.count")
        tot = local.get("split.tensors.count")
        if no is None or cnt is None:
            problems.append(f"shard {si}: split.no/split.count not declared")
            continue
        if no.value != si:
            problems.append(f"shard {si}: declares split.no {no.value}")
        if declared_count is None:
            declared_count = cnt.value
        elif cnt.value != declared_count:
            problems.append(f"shard {si}: split.count {cnt.value} != {declared_count}")
        if tot is not None:
            declared_tensors = tot.value
    if declared_count is not None and declared_count != len(gset.shards):
        problems.append(f"split.count {declared_count} but {len(gset.shards)} shards supplied")
    if declared_tensors is not None and declared_tensors != len(gset.tensors):
        problems.append(f"split.tensors.count {declared_tensors} but {len(gset.tensors)} "
                        f"tensors declared")
    status = STATUS_FAIL if problems else STATUS_PASS
    return _rec("shard_completeness", status,
                f"{len(gset.shards)} shards supplied, split.count {declared_count}, "
                f"split.tensors.count {declared_tensors}, {len(gset.tensors)} tensors parsed",
                problems=problems)


# --------------------------------------------------------------------------
# routed slab block axis (permutation hazard)
# --------------------------------------------------------------------------
def check_routed_slab_axis(gset: V.GgufSet, geo: C.NativeGeometry) -> dict:
    problems = []
    rows = []
    for name, (t, si) in sorted(gset.tensors.items()):
        parsed = C.parse_routed_slab_name(name)
        if parsed is None:
            continue
        _layer, kind = parsed
        want = ((geo.expert_latent, geo.expert_hidden, geo.n_experts) if kind == "up"
                else (geo.expert_hidden, geo.expert_latent, geo.n_experts))
        permuted = (want[1], want[0], want[2])
        same_bytes = None
        if t.type_id in ggufdecl.GGML_TYPES:
            blk = ggufdecl.GGML_TYPES[t.type_id][1]
            bsz = ggufdecl.GGML_TYPES[t.type_id][2]
            def size(d):
                return (d[0] // blk) * bsz * d[1] * d[2]
            same_bytes = size(want) == size(permuted)
        rows.append({"name": name, "dims": list(t.dims), "required": list(want),
                     "permuted_dims": list(permuted), "permutation_preserves_bytes": same_bytes})
        if tuple(t.dims) != want:
            problems.append(f"{name}: dims {list(t.dims)} != required block-axis order {list(want)}"
                            + ("; the permuted declaration has the same byte size" if same_bytes else ""))
    if not rows:
        return _rec("routed_slab_axis", STATUS_UNAVAILABLE, "no routed slabs declared")
    status = STATUS_FAIL if problems else STATUS_PASS
    return _rec("routed_slab_axis", status,
                f"{len(rows)} routed slabs checked against the native in/out axis order",
                problems=problems[:20], sample=rows[:4])


def check_obl_mmproj(gset: V.GgufSet) -> dict:
    """d65/obl_gguf_manifest.hpp:105-107,119-121,1980-1995 - projector self-contract."""
    problems = []
    arch = gset.meta_value("general.architecture")
    if arch != C.OBL_MMPROJ_ARCHITECTURE:
        problems.append(f"architecture {arch!r} != {C.OBL_MMPROJ_ARCHITECTURE}")
    if len(gset.shards) != 1:
        problems.append(f"{len(gset.shards)} projector shards supplied")
    else:
        if gset.shards[0].data_offset != C.OBL_MMPROJ_DATA_OFFSET:
            problems.append(f"data offset {gset.shards[0].data_offset} != {C.OBL_MMPROJ_DATA_OFFSET}")
    counts = {}
    for t, _si in gset.tensors.values():
        counts[t.type_id] = counts.get(t.type_id, 0) + 1
    if len(gset.tensors) != C.OBL_EXPECTED_MMPROJ_TENSORS:
        problems.append(f"{len(gset.tensors)} tensors != {C.OBL_EXPECTED_MMPROJ_TENSORS}")
    if counts.get(30, 0) != C.OBL_EXPECTED_MMPROJ_BF16:
        problems.append(f"{counts.get(30, 0)} BF16 != {C.OBL_EXPECTED_MMPROJ_BF16}")
    if counts.get(0, 0) != C.OBL_EXPECTED_MMPROJ_F32:
        problems.append(f"{counts.get(0, 0)} F32 != {C.OBL_EXPECTED_MMPROJ_F32}")
    if counts.get(39, 0):
        problems.append("projector declares MXFP4 tensors")
    bsums, bproblems = declared_byte_sums(gset)
    problems += bproblems
    for tid, want in ((30, C.OBL_EXPECTED_MMPROJ_BF16_BYTES),
                      (0, C.OBL_EXPECTED_MMPROJ_F32_BYTES)):
        got = bsums.get(tid, 0)
        if got != want:
            problems.append(f"declared {ggufdecl.GGML_TYPES[tid][0]} payload {got} B "
                            f"!= pinned {want} B")
    total = sum(bsums.values())
    if total != C.OBL_EXPECTED_MMPROJ_PAYLOAD_BYTES:
        problems.append(f"declared payload total {total} B != pinned "
                        f"{C.OBL_EXPECTED_MMPROJ_PAYLOAD_BYTES} B")
    bad = [n for n in gset.tensors if C.is_forbidden_proposer_ident(n)]
    if bad:
        problems.append(f"proposer identifiers in projector: {bad[:4]}")
    status = STATUS_FAIL if problems else STATUS_PASS
    return _rec("obl_mmproj", status,
                f"{len(gset.tensors)} projector tensors ({counts.get(30,0)} BF16 / "
                f"{counts.get(0,0)} F32), architecture {arch!r}",
                problems=problems,
                cites=[C.OBL_CITES["mmproj_counts"], C.OBL_CITES["mmproj_arch"],
                       C.OBL_CITES["mmproj_layout"], C.OBL_CITES["mmproj_bytes"]],
                declared_bytes=_byte_evidence(bsums))


# --------------------------------------------------------------------------
# is there any declared GGUF -> native name map in the supplied inputs?
# --------------------------------------------------------------------------
GGUF_NAME_TOKENS = ("attn_q.weight", "attn_k.weight", "attn_output.weight",
                    "ffn_gate_inp.weight", "exp_probs_b.bias", "ssm_conv1d.weight",
                    "token_embd.weight")
NATIVE_NAME_TOKENS = ("attention.wq.weight", "attention.wk.weight", "router_biases",
                      "routed_expert_up_proj.weight", "shared_experts.w1.weight")


def scan_for_declared_map(dirs: Sequence[str], max_bytes: int = 8 * 1024 * 1024) -> dict:
    """PASS means no supplied file binds a GGUF tensor name to a native name."""
    gguf_only = []
    both = []
    scanned = 0
    for d in dirs:
        for root, _dirs, files in os.walk(d):
            for fn in sorted(files):
                path = os.path.join(root, fn)
                try:
                    if os.path.getsize(path) > max_bytes:
                        continue
                    with open(path, "rb") as fh:
                        blob = fh.read()
                except OSError:
                    continue
                scanned += 1
                text = blob.decode("utf-8", errors="ignore")
                g = [tok for tok in GGUF_NAME_TOKENS if tok in text]
                n = [tok for tok in NATIVE_NAME_TOKENS if tok in text]
                rel = os.path.relpath(path, d)
                if g and n:
                    both.append({"file": rel, "gguf": g[:3], "native": n[:3]})
                elif g:
                    gguf_only.append({"file": rel, "gguf": g[:3]})
    return _rec("declared_map_absent", STATUS_PASS if not both else STATUS_FAIL,
                f"{scanned} supplied files scanned; {len(both)} bind a GGUF name to a native "
                f"name; {len(gguf_only)} mention GGUF names without native names",
                candidate_maps=both[:20], gguf_name_mentions=gguf_only[:20])
