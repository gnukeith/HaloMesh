#!/usr/bin/env python3
"""validator.py - binding validator: GGUF declarations vs the native contract.

A binding is reported BOUND only when a declared GGUF tensor fills a required
native slot with the native dtype, the native shape in the native axis order,
a byte span inside the file, and an identity proof from an externally supplied
digest oracle.  Anything else is refused or reported unproven.  Nothing here
converts, repacks, re-quantises or invents a value.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

import contracts as C
import ggufdecl

BLK_RE = re.compile(r"^blk\.(\d+)\.(.+)$")

# Metadata that legitimately repeats per shard and must not be merged globally.
PER_SHARD_KEYS = frozenset({"split.no", "split.count", "split.tensors.count"})

# Derived in this study; not declared by any supplied source.  Each entry is
# (gguf suffix, native suffix or list of suffixes, relation).  relation:
#   "1:1"       one declared tensor <-> one native slot
#   "1:N"       one declared tensor would have to fill several native slots
#   "container" one declared slab would have to fill a weight/scale family
#   "unmapped"  the declared tensor has no native slot
CANDIDATE_MAP: List[Tuple[str, object, str]] = [
    ("attn_q.weight", "attention.wq.weight", "1:1"),
    ("attn_k.weight", "attention.wk.weight", "1:1"),
    ("attn_v.weight", "attention.wv.weight", "1:1"),
    ("attn_output.weight", "attention.wo.weight", "1:1"),
    ("attn_gate.weight", "attention.wo_gate.weight", "1:1"),
    ("ssm_beta.weight", "attention.w_beta.weight", "1:1"),
    ("ssm_alpha.weight", "attention.w_decay.weight", "1:1"),
    ("ssm_norm.weight", "attention.o_norm.weight", "1:1"),
    ("ssm_a.weight", "attention.decay.A_log", "1:1"),
    ("ssm_dt.bias", "attention.decay.dt_bias", "1:1"),
    ("ssm_conv1d.weight", ["attention.q_conv1d.weight", "attention.k_conv1d.weight",
                           "attention.v_conv1d.weight"], "1:N"),
    ("attn_norm.weight", "attention_norm.weight", "1:1"),
    ("hc_attn_read.weight", "attention_connection.reader.read_logit", "1:1"),
    ("hc_attn_write.weight", "attention_connection.writer.write_logit", "1:1"),
    ("hc_attn_mix.weight", None, "unmapped"),
    ("indexer.attn_q_b.weight", "attention.indexer.wq_b.weight", "1:1"),
    ("indexer.attn_k.weight", "attention.indexer.wk.weight", "1:1"),
    ("indexer.proj.weight", "attention.indexer.weights_proj.weight", "1:1"),
    ("indexer.k_norm.weight", "attention.indexer.k_norm.weight", "1:1"),
    ("indexer.k_norm.bias", "attention.indexer.k_norm.bias", "1:1"),
    ("indexer.q_norm.weight", "attention.indexer.q_input_norm.weight", "1:1"),
    ("indexer.q_norm.bias", "attention.indexer.q_input_norm.bias", "1:1"),
    ("ffn_norm.weight", "ffn_norm.weight", "1:1"),
    ("hc_ffn_read.weight", "ffn_connection.reader.read_logit", "1:1"),
    ("hc_ffn_write.weight", "ffn_connection.writer.write_logit", "1:1"),
    ("hc_ffn_mix.weight", None, "unmapped"),
    ("ffn_gate_inp.weight", "gate.weight", "1:1"),
    ("exp_probs_b.bias", "router_biases", "1:1"),
    ("ffn_latent_up.weight", "routed_expert_up_proj.weight", "1:1"),
    ("ffn_latent_down.weight", "routed_expert_down_proj.weight", "1:1"),
    ("ffn_routed_norm.weight", "routed_expert_norm.weight", "1:1"),
    ("ffn_pre_exp_norm.weight", "shortcut_moe_pre_norm.weight", "1:1"),
    ("hc_moe_read.weight", "shortcut_moe_reader.read_logit", "1:1"),
    ("ffn_up_shexp.weight", "shared_experts.w1.weight", "1:1"),
    ("ffn_down_shexp.weight", "shared_experts.w2.weight", "1:1"),
    ("ffn_up_exps.weight", ["experts.{e}.w1.weight", "experts.{e}.w1.weight_scale"], "container"),
    ("ffn_down_exps.weight", ["experts.{e}.w2.weight", "experts.{e}.w2.weight_scale"], "container"),
    ("ffn_up.weight", "ffn.ffn.w1.weight", "1:1"),
    ("ffn_down.weight", "ffn.ffn.w2.weight", "1:1"),
]


def index_map(name_map: Sequence[Tuple[str, object, str]]):
    """Return (native suffix -> (gguf suffix, relation), gguf suffix -> native list,
    [(regex, gguf suffix, relation)] for expert families)."""
    nat: Dict[str, Tuple[str, str]] = {}
    gg: Dict[str, object] = {}
    fam: List[Tuple[object, str, str]] = []
    for g, n, rel in name_map:
        gg[g] = n
        if isinstance(n, str):
            nat[n] = (g, rel)
        elif isinstance(n, list):
            for x in n:
                if "{e}" in x:
                    marker = re.escape("{e}")
                    rx = re.compile("^" + re.escape(x).replace(marker, "([0-9]+)") + "$")
                    fam.append((rx, g, rel))
                    fam.append((x, g, rel))
                else:
                    nat[x] = (g, rel)
    return nat, gg, fam


NATIVE_TO_GGUF, GGUF_TO_NATIVE_LIST, FAMILY_INDEX = index_map(CANDIDATE_MAP)


def parse_blk_name(name: str) -> Optional[Tuple[int, str]]:
    m = BLK_RE.match(name)
    if not m:
        return None
    digits = m.group(1)
    if len(digits) > 1 and digits[0] == "0":
        return None
    return int(digits), m.group(2)


@dataclass
class GgufSet:
    shards: List[ggufdecl.GgufHeader]
    tensors: Dict[str, Tuple[ggufdecl.TensorInfo, int]] = field(default_factory=dict)
    meta: Dict[str, ggufdecl.Kv] = field(default_factory=dict)
    shard_meta: List[Dict[str, ggufdecl.Kv]] = field(default_factory=list)

    @classmethod
    def load(cls, paths: Sequence[str]) -> "GgufSet":
        shards = [ggufdecl.parse_header(p) for p in paths]
        tensors: Dict[str, Tuple[ggufdecl.TensorInfo, int]] = {}
        meta: Dict[str, ggufdecl.Kv] = {}
        shard_meta: List[Dict[str, ggufdecl.Kv]] = []
        for si, h in enumerate(shards):
            for t in h.tensors:
                if t.name in tensors:
                    raise ggufdecl.GgufError(
                        "duplicate_tensor", f"{t.name} appears in more than one shard")
                tensors[t.name] = (t, si)
            local: Dict[str, ggufdecl.Kv] = {}
            for kv in h.kvs:
                local[kv.key] = kv
                if kv.key in PER_SHARD_KEYS:
                    continue
                if kv.key in meta:
                    raise ggufdecl.GgufError(
                        "duplicate_key", f"metadata {kv.key} appears in more than one shard")
                meta[kv.key] = kv
            shard_meta.append(local)
        return cls(shards=shards, tensors=tensors, meta=meta, shard_meta=shard_meta)

    def block_tensors(self, block: int) -> Dict[str, Tuple[ggufdecl.TensorInfo, int]]:
        out = {}
        for name, (t, si) in self.tensors.items():
            parsed = parse_blk_name(name)
            if parsed and parsed[0] == block:
                out[parsed[1]] = (t, si)
        return out

    def blocks(self) -> List[int]:
        seen = set()
        for name in self.tensors:
            parsed = parse_blk_name(name)
            if parsed:
                seen.add(parsed[0])
        return sorted(seen)

    def meta_value(self, key: str):
        kv = self.meta.get(key)
        return None if kv is None else kv.value

    def meta_array(self, key: str):
        kv = self.meta.get(key)
        return None if kv is None else kv.array_values


@dataclass
class Verdict:
    native: str
    code: str
    detail: str
    gguf: Optional[str] = None
    native_dtype: Optional[str] = None
    native_shape: Optional[Tuple[int, ...]] = None
    gguf_type: Optional[str] = None
    gguf_dims: Optional[Tuple[int, ...]] = None
    native_bytes: Optional[int] = None
    covered_bytes: Optional[int] = None
    gguf_bytes: Optional[int] = None
    cite: Optional[str] = None
    count: int = 1

    def to_json(self) -> dict:
        return {k: (list(v) if isinstance(v, tuple) else v)
                for k, v in self.__dict__.items()}


def _suffix_of(native_name: str, mixer_prefix: str) -> Optional[str]:
    if native_name.startswith(mixer_prefix):
        return native_name[len(mixer_prefix):]
    if native_name.startswith("layers."):
        return native_name.split(".", 2)[2]
    return None


def _prod(xs: Sequence[int]) -> int:
    n = 1
    for x in xs:
        n *= x
    return n


def bind_group(gset: GgufSet, geo: C.NativeGeometry, groups: List[C.Group],
               mixer_index: int, oracle: Optional[Dict[str, str]] = None,
               payload_cap: int = 8 * 1024 * 1024,
               allow_payload: bool = True,
               name_map: Optional[Sequence[Tuple[str, object, str]]] = None) -> dict:
    """Bind one GGUF block to one native mixer group plus an attached dense group."""
    nat_index, gg_index, fam_index = index_map(
        name_map if name_map is not None else CANDIDATE_MAP)

    def lookup(suffix):
        if suffix in nat_index:
            return nat_index[suffix]
        for rx, g, rel in fam_index:
            if isinstance(rx, str):
                if suffix == rx:
                    return (g, rel)
            elif rx.match(suffix):
                return (g, rel)
        return None

    mixers = [g for g in groups if g.is_mixer]
    g = mixers[mixer_index]
    L = f"layers.{g.leader}."
    dense_group = next((c for c in groups
                        if c.char == "-" and c.leader == g.leader + 1), None)

    expected: Dict[str, C.Expected] = {}
    for e in C.expected_group_tensors(geo, g):
        expected[e.name] = e
    if dense_group is not None:
        for e in C.expected_group_tensors(geo, dense_group):
            expected[e.name] = e

    declared = gset.block_tensors(mixer_index)
    units: List[Tuple[str, C.Expected, Optional[Tuple[str, str]]]] = []
    families: Dict[str, List[str]] = {}
    for name, e in sorted(expected.items()):
        suffix = _suffix_of(name, L)
        mapped = lookup(suffix) if suffix else None
        if mapped is None:
            units.append((name, e, None))
        elif mapped[1] == "container":
            families.setdefault(mapped[0], []).append(name)
        else:
            units.append((name, e, mapped))

    one_to_one: Dict[str, List[str]] = {}
    for name, _e, mapped in units:
        if mapped and mapped[1] == "1:1":
            one_to_one.setdefault(mapped[0], []).append(name)

    verdicts: List[Verdict] = []
    used_suffixes = set()

    def refuse(name, e, code, detail, gguf=None, info=None, native_bytes=None,
               gguf_bytes=None, count=None):
        verdicts.append(Verdict(
            native=name, code=code, detail=detail, gguf=gguf,
            native_dtype=e.dtype, native_shape=e.shape,
            gguf_type=(info.type_name if info is not None else None),
            gguf_dims=(info.dims if info is not None else None),
            native_bytes=(e.nbytes() if native_bytes is None else native_bytes),
            covered_bytes=e.nbytes() * e.count,
            gguf_bytes=gguf_bytes, cite=e.cite,
            count=(e.count if count is None else count)))

    for name, e, mapped in units:
        if mapped is None:
            refuse(name, e, "REFUSED_NO_CANDIDATE",
                   "no declared GGUF tensor is mapped to this native slot")
            continue
        gguf_suffix, rel = mapped
        used_suffixes.add(gguf_suffix)
        t = declared.get(gguf_suffix)
        gname = f"blk.{mixer_index}.{gguf_suffix}"

        if rel == "1:N":
            need = [L + x for x in gg_index[gguf_suffix]]
            need_elems = sum(_prod(expected[n].shape) for n in need if n in expected)
            if t is None:
                refuse(name, e, "REFUSED_MISSING", f"no {gname} declaration")
                continue
            info, _si = t
            got = info.nbytes() if info.type_id in ggufdecl.GGML_TYPES else None
            refuse(name, e, "REFUSED_FUSED",
                   (f"one declared tensor {gname} would have to fill {len(need)} native "
                    f"slots {need}; declared elements {_prod(info.dims)} vs required "
                    f"{need_elems} (a split is a conversion)"),
                   gguf=gname, info=info, gguf_bytes=got)
            continue

        if len(one_to_one.get(gguf_suffix, [])) > 1:
            refuse(name, e, "REFUSED_AMBIGUOUS",
                   (f"{gname} is the only candidate for {len(one_to_one[gguf_suffix])} "
                    f"native slots {one_to_one[gguf_suffix]}"))
            continue

        if t is None:
            refuse(name, e, "REFUSED_MISSING", f"no {gname} declaration")
            continue
        info, si = t
        if info.type_id not in ggufdecl.GGML_TYPES:
            refuse(name, e, "REFUSED_UNSUPPORTED_TYPE",
                   f"declared ggml type id {info.type_id} is outside the supported set",
                   gguf=gname, info=info)
            continue
        gtype = ggufdecl.GGML_TYPES[info.type_id][0]
        want = tuple(reversed(e.shape))
        if gtype != e.dtype:
            refuse(name, e, "REFUSED_DTYPE",
                   (f"declared {gtype} but the native slot is {e.dtype}; bridging needs a "
                    f"precision conversion"),
                   gguf=gname, info=info, gguf_bytes=info.nbytes())
            continue
        if tuple(info.dims) != want:
            code = ("REFUSED_ORIENTATION" if sorted(info.dims) == sorted(want)
                    else "REFUSED_SHAPE")
            refuse(name, e, code,
                   (f"declared dims {list(info.dims)} vs required native order {list(want)}"
                    + ("; same element count, different binding"
                       if code == "REFUSED_ORIENTATION" else "")),
                   gguf=gname, info=info, gguf_bytes=info.nbytes())
            continue
        if info.nbytes() != e.nbytes():
            refuse(name, e, "REFUSED_SHAPE",
                   f"declared {info.nbytes()} bytes vs native {e.nbytes()}",
                   gguf=gname, info=info, gguf_bytes=info.nbytes())
            continue

        hdr = gset.shards[si]
        lo = hdr.data_offset + info.offset
        hi = lo + info.nbytes()
        if not allow_payload:
            refuse(name, e, "COMPATIBLE_UNPROVEN",
                   "payload reads are disabled for this input set (declarations only)",
                   gguf=gname, info=info, gguf_bytes=info.nbytes())
            continue
        if hi > hdr.file_size:
            refuse(name, e, "COMPATIBLE_UNPROVEN",
                   f"payload unavailable: declared span [{lo},{hi}) is not inside the "
                   f"file of {hdr.file_size} bytes",
                   gguf=gname, info=info, gguf_bytes=info.nbytes())
            continue
        if oracle is None or name not in oracle:
            refuse(name, e, "COMPATIBLE_UNPROVEN",
                   "no identity oracle entry for this native slot",
                   gguf=gname, info=info, gguf_bytes=info.nbytes())
            continue
        try:
            data = ggufdecl.read_payload(hdr.path, lo, hi, payload_cap)
        except ggufdecl.GgufError as exc:
            refuse(name, e, "COMPATIBLE_UNPROVEN",
                   f"payload read refused: {exc.code}", gguf=gname, info=info,
                   gguf_bytes=info.nbytes())
            continue
        digest = hashlib.sha256(data).hexdigest()
        if digest != oracle[name]:
            refuse(name, e, "REFUSED_IDENTITY",
                   f"payload sha256 {digest[:16]}... != oracle {oracle[name][:16]}...",
                   gguf=gname, info=info, gguf_bytes=info.nbytes())
            continue
        verdicts.append(Verdict(
            native=name, code="BOUND",
            detail="declared tensor fills the native slot and matches the identity oracle",
            gguf=gname, native_dtype=e.dtype, native_shape=e.shape,
            gguf_type=gtype, gguf_dims=info.dims, native_bytes=e.nbytes(),
            covered_bytes=e.nbytes() * e.count,
            gguf_bytes=info.nbytes(), cite=e.cite, count=e.count))

    for gguf_suffix, members in sorted(families.items()):
        used_suffixes.add(gguf_suffix)
        fam = gg_index[gguf_suffix]
        gname = f"blk.{mixer_index}.{gguf_suffix}"
        per_expert = 0
        slot_count = 0
        for pat in fam:
            e = expected.get(L + pat) or expected.get(L + pat.replace("{e}", "0"))
            if e is not None:
                per_expert += e.nbytes()
                slot_count += e.count
        rep_name = L + fam[0]
        rep = expected.get(L + fam[0]) or expected.get(L + fam[0].replace("{e}", "0"))
        if rep is None:
            rep = next((expected[m] for m in members), None)
        covered = per_expert * geo.n_experts
        t = declared.get(gguf_suffix)
        if t is None:
            verdicts.append(Verdict(
                native=rep_name, code="REFUSED_MISSING",
                detail=f"no {gname} declaration for {slot_count} native slots",
                gguf=gname, native_dtype=rep.dtype if rep else None,
                native_shape=rep.shape if rep else None,
                native_bytes=per_expert, covered_bytes=covered,
                cite=rep.cite if rep else None, count=slot_count))
            continue
        info, _si = t
        declared_per_expert = None
        if info.type_id in ggufdecl.GGML_TYPES and len(info.dims) == 3:
            declared_per_expert = info.nbytes() // info.dims[2]
        same = declared_per_expert == per_expert
        verdicts.append(Verdict(
            native=rep_name, code="REFUSED_CONTAINER",
            detail=(f"declared slab {gname} stores {info.type_name} blocks inline while the "
                    f"native contract requires separate weight and scale tensors; per-expert "
                    f"declared bytes {declared_per_expert} vs native pair bytes {per_expert} "
                    f"({'equal, so the difference is a pure byte de-interleave' if same else 'different'}"
                    f" - a conversion either way)"),
            gguf=gname, native_dtype=rep.dtype if rep else None,
            native_shape=rep.shape if rep else None, gguf_type=info.type_name,
            gguf_dims=info.dims, native_bytes=per_expert, covered_bytes=covered,
            gguf_bytes=declared_per_expert, cite=rep.cite if rep else None,
            count=slot_count))

    extras = sorted(s for s in declared if s not in used_suffixes)
    codes = [v.code for v in verdicts]
    if any(c.startswith("REFUSED") for c in codes):
        group_code = "REFUSED"
    elif codes and all(c == "BOUND" for c in codes):
        group_code = "BOUND"
    else:
        group_code = "UNPROVEN"
    return {
        "block": mixer_index,
        "native_layer_prefix": L,
        "dense_attached_layer": dense_group.leader if dense_group else None,
        "required_slots": len(expected),
        "required_tensors": sum(e.count for e in expected.values()),
        "verdicts": [v.to_json() for v in verdicts],
        "unmapped_declared": extras,
        "group_verdict": group_code,
        "counts": {c: codes.count(c) for c in sorted(set(codes))},
    }
