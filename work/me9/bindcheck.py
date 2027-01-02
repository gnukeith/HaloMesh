#!/usr/bin/env python3
"""bindcheck.py - run the real verdict and the synthetic control matrix.

Usage:  python3 bindcheck.py [--out report.json]

Real inputs are read as declarations only; payload reads are disabled for
them.  Synthetic fixtures are written under work/me9/synth and are the only
files whose payload bytes are ever read back.
"""

from __future__ import annotations

import hashlib
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import checks as K
import contracts as C
import ggufdecl
import synth as S
import validator as V

HERE = os.path.dirname(os.path.abspath(__file__))
CYC = C.CYC


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def input_record(path: str, role: str, evidence: str) -> dict:
    return {"path": os.path.relpath(path, CYC), "role": role, "evidence_class": evidence,
            "bytes": os.path.getsize(path), "sha256": sha256_file(path)}


# --------------------------------------------------------------------------
# native contract derivation check
# --------------------------------------------------------------------------
def check_contract_derivation(geo: C.NativeGeometry, groups, pub: C.PublishedHeaders) -> dict:
    expected = {}
    for g in groups:
        for e in C.expected_group_tensors(geo, g):
            if e.is_family:
                for i in range(e.count):
                    expected[e.name.replace("{e}", str(i))] = e
            else:
                expected[e.name] = e
    published = [n for n in pub.tensors if n.startswith("layers.")]
    missing = sorted(set(expected) - set(published))
    extra = sorted(set(published) - set(expected))
    bad = []
    for name, e in expected.items():
        p = pub.get(name)
        if p is None:
            continue
        if p.dtype != e.dtype or tuple(p.shape) != tuple(e.shape):
            bad.append({"name": name, "derived": [e.dtype, list(e.shape)],
                        "published": [p.dtype, list(p.shape)]})
    status = K.STATUS_PASS if not (missing or extra or bad) else K.STATUS_FAIL
    return K._rec("native_contract_derivation", status,
                  f"{len(expected)} derived trunk tensors vs {len(published)} published; "
                  f"{len(missing)} missing, {len(extra)} extra, {len(bad)} dtype/shape mismatches",
                  missing=missing[:10], extra=extra[:10], mismatches=bad[:10],
                  published_captures=len(pub.captures),
                  published_total=len(pub.tensors))


# --------------------------------------------------------------------------
# real run
# --------------------------------------------------------------------------
def classify_shards(gguf_dir: str):
    text, mmproj = [], []
    for fn in sorted(os.listdir(gguf_dir), key=lambda s: int(s)):
        path = os.path.join(gguf_dir, fn)
        hdr = ggufdecl.parse_header(path)
        keys = {kv.key for kv in hdr.kvs}
        (text if "split.count" in keys else mmproj).append(path)
    return text, mmproj


def real_run() -> dict:
    inputs = []
    params_path = CYC + "/public/params.json"
    inputs.append(input_record(params_path, "native geometry", "SUPPLIED_DECLARATION"))
    with open(params_path) as fh:
        geo = C.NativeGeometry.from_params(json.load(fh), source="public/params.json")
    geo.validate()
    groups = C.native_groups(geo.pattern)
    mixers = [g for g in groups if g.is_mixer]

    pub = C.PublishedHeaders(CYC + "/public/flash")
    for fn in sorted(os.listdir(CYC + "/public/flash")):
        inputs.append(input_record(os.path.join(CYC, "public/flash", fn),
                                   "published native header capture", "SUPPLIED_DECLARATION"))

    text_paths, mmproj_paths = classify_shards(CYC + "/public/gguf")
    for p in text_paths + mmproj_paths:
        inputs.append(input_record(p, "OBLITERATUS GGUF capture", "SUPPLIED_DECLARATION"))
    for rel, role in (("e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.cpp", "native loader source"),
                      ("e09/kernels/runtime/src/hm_ml5/hm_ml5_loader.h", "native loader header"),
                      ("d65/obl_gguf_manifest.hpp", "OBLITERATUS self-contract source")):
        inputs.append(input_record(os.path.join(CYC, rel), role, "SUPPLIED_SOURCE"))

    gset = V.GgufSet.load(text_paths)
    mmproj_set = V.GgufSet.load(mmproj_paths) if mmproj_paths else None

    derivation = check_contract_derivation(geo, groups, pub)
    first_moe = next(i for i, g in enumerate(mixers) if g.moe)

    checks = [
        derivation,
        K.check_block_layout(gset, geo, groups),
        K.check_routed_slab_axis(gset, geo),
        K.check_tokenizer(gset, geo),
        K.check_position(gset, geo),
        K.check_proposer_exclusion(gset, geo, groups),
        K.check_shard_completeness(gset),
        K.check_payload_availability(gset),
        K.check_obl_self_contract(gset),
        K.scan_for_declared_map([CYC + "/e09", CYC + "/d65", CYC + "/public"]),
    ]

    if mmproj_set is not None:
        checks.append(K.check_obl_mmproj(mmproj_set))

    first_attention = V.bind_group(gset, geo, groups, 0, allow_payload=False)
    first_routing = V.bind_group(gset, geo, groups, first_moe, allow_payload=False)

    provenance = {
        "general.name": gset.meta_value("general.name"),
        "general.basename": gset.meta_value("general.basename"),
        "general.size_label": gset.meta_value("general.size_label"),
        "general.version": gset.meta_value("general.version"),
        "general.finetune": gset.meta_value("general.finetune"),
        "general.base_model.0.name": gset.meta_value("general.base_model.0.name"),
        "general.base_model.0.organization": gset.meta_value("general.base_model.0.organization"),
        "general.base_model.0.repo_url": gset.meta_value("general.base_model.0.repo_url"),
        "general.license.name": gset.meta_value("general.license.name"),
        "evidence_class": "SUPPLIED_DECLARATION",
        "note": ("provenance is recorded separately from the structural verdict; it is a "
                 "policy gate, not a geometry result"),
    }

    def quantify(res):
        compat = [v for v in res["verdicts"] if v["code"] == "COMPATIBLE_UNPROVEN"]
        refused = [v for v in res["verdicts"] if v["code"].startswith("REFUSED")]
        return {
            "required_slots": res["required_slots"],
            "required_tensors": res["required_tensors"],
            "compatible_unproven_slots": len(compat),
            "compatible_unproven_tensors": sum(v["count"] for v in compat),
            "compatible_unproven_bytes": sum(v["covered_bytes"] or 0 for v in compat),
            "refused_slots": len(refused),
            "refused_tensors": sum(v["count"] for v in refused),
            "refused_bytes": sum(v["covered_bytes"] or 0 for v in refused),
        }

    def blockers(res):
        out = {}
        for v in res["verdicts"]:
            if v["code"].startswith("REFUSED"):
                out.setdefault(v["code"], []).append(v["native"])
        return {k: sorted(set(v)) for k, v in sorted(out.items())}

    def needs_identity(res):
        return sorted(v["native"] for v in res["verdicts"]
                      if v["code"] == "COMPATIBLE_UNPROVEN")

    quant = {"first_attention": quantify(first_attention),
             "first_routing": quantify(first_routing)}

    next_step = {
        "identity_oracle_needed_for_first_attention": needs_identity(first_attention),
        "identity_oracle_needed_for_first_routing": needs_identity(first_routing),
        "identity_oracle_bytes": (quant["first_attention"]["compatible_unproven_bytes"]
                                  + quant["first_routing"]["compatible_unproven_bytes"]),
        "structural_blockers_first_attention": blockers(first_attention),
        "structural_blockers_first_routing": blockers(first_routing),
        "provenance_gate": ("the variant declares a finetune of the published base model; "
                            "under the native-weights rule this is a policy decision, kept "
                            "separate from the structural verdict"),
    }

    gate = next((v for v in first_routing["verdicts"] if v["native"].endswith("gate.weight")), None)
    bias = next((v for v in first_routing["verdicts"] if v["native"].endswith("router_biases")), None)

    return {
        "inputs": inputs,
        "next_step": next_step,
        "geometry": {
            "dim": geo.dim, "n_layers": geo.n_layers, "vocab": geo.vocab,
            "mixer_groups": len(mixers), "moe_groups": sum(1 for g in mixers if g.moe),
            "dense_groups": sum(1 for g in groups if g.char == "-"),
            "first_moe_block": first_moe,
            "first_moe_native_layer": mixers[first_moe].leader,
            "mtp_layers": geo.mtp_layers,
            "context": geo.max_position_embeddings,
        },
        "checks": checks,
        "first_attention": first_attention,
        "first_routing": first_routing,
        "variant_provenance": provenance,
        "quantification": {
            "first_attention": quant["first_attention"],
            "first_routing": quant["first_routing"],
            "router_gate_native_bytes": gate["native_bytes"] if gate else None,
            "router_bias_native_bytes": bias["native_bytes"] if bias else None,
        },
    }


# --------------------------------------------------------------------------
# synthetic control matrix
# --------------------------------------------------------------------------
def _find(decls, name):
    for i, d in enumerate(decls):
        if d[0] == name:
            return i
    raise KeyError(name)


def mut_swap_identity(decls, oracle, b):
    i, j = _find(decls, "blk.0.attn_q.weight"), _find(decls, "blk.0.attn_k.weight")
    n, di, ti, pi, tagi = decls[i]
    n2, dj, tj, pj, tagj = decls[j]
    if di != dj or ti != tj:
        raise ValueError("identity control needs identical shapes")
    decls[i] = (n, di, ti, pj, tagi)
    decls[j] = (n2, dj, tj, pi, tagj)
    return decls, oracle, b


def mut_wrong_scale(decls, oracle, b):
    i = _find(decls, "blk.0.attn_q.weight")
    n, dims, ti, _p, tag = decls[i]
    count = 1
    for d in dims:
        count *= d
    decls[i] = (n, dims, ti, S.bf16_payload(tag, count, scale=2.0), tag)
    return decls, oracle, b


def mut_permute(decls, oracle, b):
    i = _find(decls, "blk.0.attn_q.weight")
    n, dims, ti, _p, tag = decls[i]
    ndims = tuple(reversed(dims))
    count = 1
    for d in ndims:
        count *= d
    decls[i] = (n, ndims, ti, S.bf16_payload(tag, count), tag)
    return decls, oracle, b


def mut_unsupported_type(decls, oracle, b):
    i = _find(decls, "blk.0.attn_q.weight")
    n, dims, _ti, _p, tag = decls[i]
    count = 1
    for d in dims:
        count *= d
    decls[i] = (n, dims, 24, S.u8_payload(tag, count), tag)
    return decls, oracle, b


def mut_missing(decls, oracle, b):
    i = _find(decls, "blk.0.ssm_dt.bias")
    decls.pop(i)
    return decls, oracle, b


def mut_dtype(decls, oracle, b):
    i = _find(decls, "blk.0.attn_q.weight")
    n, dims, _ti, _p, tag = decls[i]
    count = 1
    for d in dims:
        count *= d
    decls[i] = (n, dims, 0, S.f32_payload(tag, count), tag)
    return decls, oracle, b


def mut_proposer(decls, oracle, b):
    dims = (64, 16)
    decls.append(("blk.52.attn_q.weight", dims, 30,
                  S.bf16_payload("role:proposer", 64 * 16), "role:proposer"))
    b.string("nextn.block_count", "1")
    b.kvs = [(k, t, (v + 1 if k == "nemochonk.block_count" else v)) for k, t, v in b.kvs]
    return decls, oracle, b


def mut_vocab(decls, oracle, b):
    out = []
    for k, t, v in b.kvs:
        if k == "nemochonk.vocab_size":
            v = v - 1
        elif k == "tokenizer.ggml.tokens":
            v = (v[0], v[1][:-1])
        out.append((k, t, v))
    b.kvs = out
    return decls, oracle, b


def mut_context(decls, oracle, b):
    b.kvs = [(k, t, (64 if k == "nemochonk.context_length" else v)) for k, t, v in b.kvs]
    return decls, oracle, b


def mut_layout(decls, oracle, b):
    dims = (64, 16)
    decls.append(("blk.0.indexer.attn_k.weight", dims, 30,
                  S.bf16_payload("role:indexer", 64 * 16), "role:indexer"))
    out = []
    for k, t, v in b.kvs:
        if k == "nemochonk.attention.head_count_kv":
            v = (v[0], [1] + list(v[1])[1:])
        out.append((k, t, v))
    b.kvs = out
    return decls, oracle, b


def mut_slab_permute(decls, oracle, b):
    i = _find(decls, "blk.1.ffn_up_exps.weight")
    n, dims, ti, _p, tag = decls[i]
    ndims = (dims[1], dims[0], dims[2])
    decls[i] = (n, ndims, ti, S.mxfp4_payload(tag, ndims), tag)
    return decls, oracle, b


def mut_partial_shards(decls, oracle, b):
    b.kvs = [(k, t, (2 if k == "split.count" else v)) for k, t, v in b.kvs]
    return decls, oracle, b


def run_fixture(name, path, style, name_map, target_block, mutate=None,
                use_oracle=True, keep_payload_bytes=None, expect=None):
    try:
        return _run_fixture(name, path, style, name_map, target_block, mutate,
                            use_oracle, keep_payload_bytes, expect)
    except Exception as exc:  # a control that cannot even be evaluated is a failure
        return {"fixture": name, "style": style, "target_block": target_block,
                "expectation": expect, "ok": False, "error": f"{type(exc).__name__}: {exc}"}


def _run_fixture(name, path, style, name_map, target_block, mutate, use_oracle,
                 keep_payload_bytes, expect):
    info = S.build_fixture(path, style=style, name_map=name_map, mutate=mutate)
    if keep_payload_bytes is not None:
        with open(path, "r+b") as fh:
            fh.truncate(info["data_offset"] + keep_payload_bytes)
    gset = V.GgufSet.load([path])
    geo, groups = S.tiny_geometry()
    oracle = info["oracle"] if use_oracle else None
    res = V.bind_group(gset, geo, groups, target_block, oracle=oracle,
                       name_map=name_map, payload_cap=1 << 20)
    check_map = {
        "block_layout": K.check_block_layout(gset, geo, groups),
        "tokenizer_evidence": K.check_tokenizer(gset, geo),
        "position_evidence": K.check_position(gset, geo),
        "proposer_exclusion": K.check_proposer_exclusion(gset, geo, groups),
        "shard_completeness": K.check_shard_completeness(gset),
        "payload_availability": K.check_payload_availability(gset),
        "routed_slab_axis": K.check_routed_slab_axis(gset, geo),
    }
    observed = {
        "group_verdict": res["group_verdict"],
        "codes": sorted({v["code"] for v in res["verdicts"]}),
        "checks": {k: v["status"] for k, v in check_map.items()},
        "file_bytes": os.path.getsize(path),
    }
    ok = True
    if expect:
        if "group_verdict" in expect and res["group_verdict"] != expect["group_verdict"]:
            ok = False
        for code in expect.get("codes", []):
            if code not in observed["codes"]:
                ok = False
        for cname, status in expect.get("checks", {}).items():
            if check_map[cname]["status"] != status:
                ok = False
    return {"fixture": name, "style": style, "target_block": target_block,
            "expectation": expect, "observed": observed, "ok": ok,
            "verdicts": res["verdicts"], "unmapped_declared": res["unmapped_declared"]}


def synthetic_matrix(outdir: str) -> list:
    os.makedirs(outdir, exist_ok=True)
    rows = []

    def p(n):
        return os.path.join(outdir, f"{n}.gguf")

    rows.append(run_fixture("baseline_manifest_block0_oracle", p("b0"), "manifest",
                            S.MANIFEST_MAP, 0, expect={"group_verdict": "BOUND"}))
    rows.append(run_fixture("baseline_manifest_block0_no_oracle", p("b0_nooracle"),
                            "manifest", S.MANIFEST_MAP, 0, use_oracle=False,
                            expect={"group_verdict": "UNPROVEN"}))
    rows.append(run_fixture("control_wrong_identity", p("c_identity"), "manifest",
                            S.MANIFEST_MAP, 0, mutate=mut_swap_identity,
                            expect={"group_verdict": "REFUSED", "codes": ["REFUSED_IDENTITY"]}))
    rows.append(run_fixture("control_wrong_scale", p("c_scale"), "manifest",
                            S.MANIFEST_MAP, 0, mutate=mut_wrong_scale,
                            expect={"group_verdict": "REFUSED", "codes": ["REFUSED_IDENTITY"]}))
    rows.append(run_fixture("control_permuted_dims", p("c_perm"), "manifest",
                            S.MANIFEST_MAP, 0, mutate=mut_permute,
                            expect={"group_verdict": "REFUSED", "codes": ["REFUSED_ORIENTATION"]}))
    rows.append(run_fixture("control_unsupported_type", p("c_type"), "manifest",
                            S.MANIFEST_MAP, 0, mutate=mut_unsupported_type,
                            expect={"group_verdict": "REFUSED",
                                    "codes": ["REFUSED_UNSUPPORTED_TYPE"]}))
    rows.append(run_fixture("control_missing_tensor", p("c_missing"), "manifest",
                            S.MANIFEST_MAP, 0, mutate=mut_missing,
                            expect={"group_verdict": "REFUSED", "codes": ["REFUSED_MISSING"]}))
    rows.append(run_fixture("control_dtype_mismatch", p("c_dtype"), "manifest",
                            S.MANIFEST_MAP, 0, mutate=mut_dtype,
                            expect={"group_verdict": "REFUSED", "codes": ["REFUSED_DTYPE"]}))
    rows.append(run_fixture("control_proposer_injection", p("c_proposer"), "manifest",
                            S.MANIFEST_MAP, 0, mutate=mut_proposer,
                            expect={"checks": {"proposer_exclusion": "FAIL"}}))
    rows.append(run_fixture("control_wrong_vocab", p("c_vocab"), "manifest",
                            S.MANIFEST_MAP, 0, mutate=mut_vocab,
                            expect={"checks": {"tokenizer_evidence": "FAIL"}}))
    rows.append(run_fixture("control_wrong_context", p("c_ctx"), "manifest",
                            S.MANIFEST_MAP, 0, mutate=mut_context,
                            expect={"checks": {"position_evidence": "FAIL"}}))
    rows.append(run_fixture("control_wrong_block_layout", p("c_layout"), "manifest",
                            S.MANIFEST_MAP, 0, mutate=mut_layout,
                            expect={"checks": {"block_layout": "FAIL"}}))
    rows.append(run_fixture("control_partial_shards", p("c_partial"), "manifest",
                            S.MANIFEST_MAP, 0, mutate=mut_partial_shards,
                            expect={"checks": {"shard_completeness": "FAIL"}}))
    rows.append(run_fixture("control_truncated_payload", p("c_trunc"), "manifest",
                            S.MANIFEST_MAP, 0, keep_payload_bytes=8,
                            expect={"group_verdict": "UNPROVEN",
                                    "checks": {"payload_availability": "FAIL"}}))
    rows.append(run_fixture("control_slab_axis_permutation", p("c_slabperm"), "manifest",
                            S.MANIFEST_MAP, 1, mutate=mut_slab_permute,
                            expect={"group_verdict": "REFUSED",
                                    "codes": ["REFUSED_CONTAINER"],
                                    "checks": {"routed_slab_axis": "FAIL"}}))
    rows.append(run_fixture("variant_style_block0", p("v0"), "variant",
                            V.CANDIDATE_MAP, 0,
                            expect={"group_verdict": "REFUSED",
                                    "codes": ["REFUSED_FUSED", "REFUSED_NO_CANDIDATE",
                                              "REFUSED_DTYPE"]}))
    rows.append(run_fixture("variant_style_block1_routing", p("v1"), "variant",
                            V.CANDIDATE_MAP, 1,
                            expect={"group_verdict": "REFUSED",
                                    "codes": ["REFUSED_DTYPE", "REFUSED_CONTAINER"]}))
    rows.append(run_fixture("manifest_block1_routing", p("m1"), "manifest",
                            S.MANIFEST_MAP, 1,
                            expect={"group_verdict": "REFUSED",
                                    "codes": ["REFUSED_CONTAINER"]}))
    return rows


def main(argv):
    out_path = os.path.join(HERE, "report.json")
    if "--out" in argv:
        out_path = argv[argv.index("--out") + 1]
    real = real_run()
    synth = synthetic_matrix(os.path.join(HERE, "synth"))
    summary = {
        "real_checks": {c["check"]: c["status"] for c in real["checks"]},
        "first_attention_verdict": real["first_attention"]["group_verdict"],
        "first_routing_verdict": real["first_routing"]["group_verdict"],
        "synthetic_controls_total": len(synth),
        "synthetic_controls_ok": sum(1 for r in synth if r["ok"]),
        "synthetic_controls_failed": [r["fixture"] for r in synth if not r["ok"]],
    }
    report = {"study": "me9", "generated_by": "bindcheck.py", "summary": summary,
              "real": real, "synthetic": synth}
    with open(out_path, "w") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
    print(json.dumps(summary, indent=1, sort_keys=True))
    return 0 if not summary["synthetic_controls_failed"] else 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
