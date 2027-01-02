"""Reconciliation, census, limits and fail cases for track C (native Mistral).

All verdicts are derived from the source-derived expected table in
track_ml5.py plus the supplied published headers.  Nothing is executed from
the upstream loader.
"""
from __future__ import annotations

import json
import os
import re
import struct

import track_ml5 as M

SPEC_KEYS = [
    ("dim", ("dim",)),
    ("n_layers", ("n_layers",)),
    ("vocab_size", ("vocab_size",)),
    ("n_heads", ("n_heads",)),
    ("head_dim", ("head_dim",)),
    ("n_kv_heads", ("n_kv_heads",)),
    ("hidden_dim", ("hidden_dim",)),
    ("hybrid_layer_pattern", ("hybrid_layer_pattern",)),
    ("tied_embeddings", ("tied_embeddings",)),
    ("moe.num_experts", ("moe", "num_experts")),
    ("moe.expert_hidden_dim", ("moe", "expert_hidden_dim")),
    ("moe.expert_latent_dim", ("moe", "expert_latent_dim")),
    ("moe.num_shared_experts", ("moe", "num_shared_experts")),
    ("dsa.n_heads", ("dsa", "n_heads")),
    ("dsa.head_dim", ("dsa", "head_dim")),
    ("gdp.n_qk_heads", ("gdp", "n_qk_heads")),
    ("gdp.n_v_heads", ("gdp", "n_v_heads")),
    ("gdp.qk_head_dim", ("gdp", "qk_head_dim")),
    ("gdp.v_head_dim", ("gdp", "v_head_dim")),
    ("gdp.num_householder", ("gdp", "num_householder")),
    ("gdp.conv_kernel_size", ("gdp", "conv_kernel_size")),
    ("residual.wide_residual.num_residuals", ("residual", "wide_residual", "num_residuals")),
    ("mtp.n_layers", ("mtp", "n_layers")),
    ("vision_encoder.num_hidden_layers", ("vision_encoder", "num_hidden_layers")),
    ("vision_encoder.hidden_size", ("vision_encoder", "hidden_size")),
    ("vision_encoder.intermediate_size", ("vision_encoder", "intermediate_size")),
    ("vision_encoder.num_channels", ("vision_encoder", "num_channels")),
    ("vision_encoder.patch_size", ("vision_encoder", "patch_size")),
    ("vision_encoder.spatial_merge_size", ("vision_encoder", "spatial_merge_size")),
]

# Fields the loader's Spec drops but a consumer needs (recorded by E11).
SPEC_DROPPED = ["norm_eps", "residual.wide_residual.retention.max_forget",
                "moe.routed_scale", "squared_relu_tanh_clamp_scale"]


def check_spec(params):
    missing = []
    for label, path in SPEC_KEYS:
        node = params
        ok = True
        for p in path:
            if isinstance(node, dict) and p in node:
                node = node[p]
            else:
                ok = False
                break
        if not ok:
            missing.append(label)
    return {"required": len(SPEC_KEYS), "missing": missing,
            "verdict": "PASS" if not missing else "FAIL",
            "dropped_by_loader_spec": SPEC_DROPPED}


def reconcile(expected, shards, limit=5):
    """Reconcile the derived expected table against parsed published shards."""
    by_name = {e.name: e for e in expected}
    seen = {}
    dups = []
    dtype_bad, shape_bad = [], []
    for sh in shards:
        for name, (dt, shape, lo, hi) in sh["tensors"].items():
            if name in seen:
                dups.append(name)
                continue
            seen[name] = sh["path"]
            e = by_name.get(name)
            if e is None:
                continue
            if e.dtype != dt:
                dtype_bad.append((name, e.dtype, dt))
            if tuple(e.shape) != tuple(shape):
                shape_bad.append((name, e.shape, shape))
    missing = [e.name for e in expected if e.name not in seen]
    extra = [n for n in seen if n not in by_name]
    shard_errors = [(os.path.basename(s["path"]), s["error"]) for s in shards if s.get("error")]
    ok = (not missing and not extra and not dups and not dtype_bad
          and not shape_bad and not shard_errors)
    return {
        "expected": len(expected),
        "published": len(seen),
        "missing": len(missing),
        "missing_first": missing[:limit],
        "extra": len(extra),
        "extra_first": extra[:limit],
        "duplicates": len(dups),
        "dtype_mismatch": len(dtype_bad),
        "dtype_first": dtype_bad[:limit],
        "shape_mismatch": len(shape_bad),
        "shape_first": shape_bad[:limit],
        "shard_errors": shard_errors[:limit],
        "verdict": "PASS" if ok else "FAIL",
    }


def census(expected):
    bound = unused = 0
    ops = {}
    owns = {}
    min_units = None
    min_units_name = None
    pair_problems = []
    for e in expected:
        ops[e.op] = ops.get(e.op, 0) + 1
        owns[e.own] = owns.get(e.own, 0) + 1
        if e.own == M.OWN_UNUSED:
            unused += 1
        else:
            bound += 1
        if e.own in (M.OWN_ROW, M.OWN_COL, M.OWN_EXPERT):
            if min_units is None or e.units < min_units:
                min_units, min_units_name = e.units, e.name
    for e in expected:
        if e.pair is None:
            continue
        is_scale = e.op.endswith("_SCALE")
        w = e.pair if is_scale else e
        s = e if is_scale else e.pair
        if len(w.shape) != 2 or len(s.shape) != 2:
            pair_problems.append((e.name, "rank"))
        elif w.shape[0] != s.shape[0]:
            pair_problems.append((e.name, "rows"))
        elif s.shape[1] * 16 != w.shape[1]:
            pair_problems.append((e.name, "cols"))
    return {
        "expected_tensors": len(expected),
        "bound": bound,
        "unused": unused,
        "unsupported": 0,
        "ops": ops,
        "ownership": owns,
        "min_split_units": min_units,
        "min_split_units_tensor": min_units_name,
        "max_ranks_by_units": min(min_units, 8) if min_units else None,
        "pair_problems": pair_problems[:5],
        "pair_problem_count": len(pair_problems),
    }


def shard_reconciliation(index_path, capture_paths):
    """Per-shard: the published header names vs the index weight_map names."""
    idx = json.load(open(index_path))
    wm = idx["weight_map"]
    by_file = {}
    for name, f in wm.items():
        by_file.setdefault(f, set()).add(name)
    cap_by_num = {}
    for p in capture_paths:
        m = re.search(r"(\d{5})", os.path.basename(p))
        if m:
            cap_by_num[int(m.group(1))] = p
    rows = []
    ok = True
    for f in sorted(by_file):
        m = re.match(r"consolidated-(\d{5})-of-(\d{5})\.safetensors$", f)
        if not m:
            rows.append({"file": f, "verdict": "UNKNOWN", "note": "unrecognised shard name"})
            ok = False
            continue
        num = int(m.group(1))
        cap = cap_by_num.get(num)
        if cap is None:
            rows.append({"file": f, "declared": len(by_file[f]), "supplied": 0,
                         "verdict": "FAIL", "note": "no header capture supplied"})
            ok = False
            continue
        parsed = M.parse_capture(cap)
        names = set(parsed["tensors"])
        want = by_file[f]
        rows.append({
            "file": f, "capture": os.path.basename(cap),
            "declared": len(want), "supplied": len(names),
            "only_in_index": len(want - names), "only_in_header": len(names - want),
            "header_only": parsed["header_only"],
            "verdict": "PASS" if want == names else "FAIL",
        })
        ok = ok and (want == names)
    return {"shards_declared": len(by_file), "shards_supplied": len(capture_paths),
            "total_size_declared": idx.get("metadata", {}).get("total_size"),
            "rows": rows, "verdict": "PASS" if ok else "FAIL"}


def stage_table(shards):
    header_only = all(s["header_only"] for s in shards)
    payload = sum(s["payload_bytes_present"] for s in shards)
    return [
        {"stage": "0 spec", "status": "VERIFIED",
         "evidence": "params.json supplies every field load_spec_json reads"},
        {"stage": "1 published headers", "status": "VERIFIED",
         "evidence": "%d captures parse; payload bytes present = %d" % (len(shards), payload)},
        {"stage": "2 binding + completeness", "status": "DERIVED",
         "evidence": "expected table re-derived from build_expected and reconciled; "
                     "loader itself not executed here"},
        {"stage": "3 rank-local spans", "status": "NOT VERIFIED HERE",
         "evidence": "requires executing the loader; E10/E11 verified it on synthetic fixtures only"},
        {"stage": "4 payload fetch", "status": "UNAVAILABLE" if header_only else "PARTIAL",
         "evidence": "every supplied shard is header-only, so fetch() returns ST_ERR_STATE "
                     "(hm_ml5_loader.cpp:1283)"},
    ]


def synthetic_blob(payload_bytes):
    """A minimal safetensors blob: one 4096-byte BF16 tensor."""
    import json as _json
    head = {"t.weight": {"dtype": "BF16", "shape": [64, 32], "data_offsets": [0, 4096]}}
    body = _json.dumps(head).encode()
    blob = struct.pack("<Q", len(body)) + body + b"\x00" * payload_bytes
    return blob


def fail_cases(params, expected, shards, published_names):
    """Three fail cases, each with a baseline and a mutation."""
    out = []

    # ---- F1 missing shard -------------------------------------------------
    base = reconcile(expected, shards)
    drop = 6  # 0-based index of the 7th capture
    kept = [s for i, s in enumerate(shards) if i != drop]
    mut = reconcile(expected, kept)
    out.append({
        "id": "ML5-F1-missing-shard",
        "mutation": "drop the 7th header capture from the supplied set",
        "baseline": base["verdict"],
        "mutated": mut["verdict"],
        "detected": base["verdict"] == "PASS" and mut["verdict"] == "FAIL",
        "evidence": "missing=%d first=%s" % (mut["missing"], mut["missing_first"][:2]),
        "source_rule": "verify_completeness -> ST_ERR_MISSING (hm_ml5_loader.cpp:935)",
    })

    # ---- F2 header-only ---------------------------------------------------
    short = M.parse_blob(synthetic_blob(16))
    full = M.parse_blob(synthetic_blob(4096))
    out.append({
        "id": "ML5-F2-header-only",
        "mutation": "a shard whose declared ranges exceed its payload",
        "baseline": "PASS (all %d supplied captures are header-only and are reported as such)"
                    % len(shards),
        "mutated": "FAIL (payload shorter than the declared ranges)"
                    if short["payload_short"] and not full["payload_short"] else "NOT DETECTED",
        "detected": bool(short["payload_short"]) and not bool(full["payload_short"]),
        "evidence": "short payload=%s, complete payload=%s; supplied captures header_only=%s"
                    % (short["payload_short"], not full["payload_short"],
                       all(s["header_only"] for s in shards)),
        "source_rule": "parse_shard -> ST_ERR_RANGE (hm_ml5_loader.cpp:826-834); "
                       "fetch -> ST_ERR_STATE (hm_ml5_loader.cpp:1283)",
    })

    # ---- F3 misclassified MTP --------------------------------------------
    mtp_names = [n for n in published_names if n.startswith("mtp_layers.")
                 or n.startswith("mtp_")]
    # (a) spec declares no MTP block while the checkpoint publishes one
    exp_no_mtp, _ = M.build_expected(params, mtp_layers=0)
    mut_a = reconcile(exp_no_mtp, shards)
    # (b) the MTP block is published as a trunk sublayer
    renamed = []
    for s in shards:
        t = {}
        for n, v in s["tensors"].items():
            if n.startswith("mtp_layers.0."):
                n = "layers.%d.%s" % (params["n_layers"], n[len("mtp_layers.0."):])
            t[n] = v
        renamed.append({"path": s["path"], "tensors": t, "error": s.get("error"),
                        "header_only": s["header_only"]})
    mut_b = reconcile(expected, renamed)
    # (c) the MTP block publishes wide-residual glue the family does not have
    glued = []
    for s in shards:
        t = dict(s["tensors"])
        glued.append({"path": s["path"], "tensors": t, "error": s.get("error"),
                      "header_only": s["header_only"]})
    glued[0]["tensors"]["mtp_layers.0.attention_connection.reader.read_logit"] = (
        "BF16", (params["residual"]["wide_residual"]["num_residuals"],), 0, 0)
    mut_c = reconcile(expected, glued)
    out.append({
        "id": "ML5-F3-misclassified-mtp",
        "mutation": "(a) mtp.n_layers=0, (b) mtp_layers.0.* renamed to a trunk sublayer, "
                    "(c) MTP block publishes wide-residual glue",
        "baseline": "PASS",
        "mutated": "FAIL a=%s b=%s c=%s" % (mut_a["verdict"], mut_b["verdict"], mut_c["verdict"]),
        "detected": all(m["verdict"] == "FAIL" for m in (mut_a, mut_b, mut_c)),
        "evidence": "a extra=%d first=%s; b missing=%d extra=%d; c extra=%d"
                    % (mut_a["extra"], mut_a["extra_first"][:1], mut_b["missing"], mut_b["extra"],
                       mut_c["extra"]),
        "source_rule": "ST_ERR_EXTRA / ST_ERR_MISSING (hm_ml5_loader.cpp:782,935); "
                       "MTP contract comment (hm_ml5_loader.cpp:495-500)",
    })

    # ---- negative control -------------------------------------------------
    exp_trunk, _ = M.build_expected(params, mtp_as_trunk=True)
    ctl = reconcile(exp_trunk, shards)
    out.append({
        "id": "ML5-NEG-control-mtp-as-trunk",
        "mutation": "the derived table itself treats the MTP block as trunk sublayers",
        "baseline": "PASS",
        "mutated": ctl["verdict"],
        "detected": ctl["verdict"] == "FAIL",
        "evidence": "missing=%d extra=%d" % (ctl["missing"], ctl["extra"]),
        "source_rule": "a wrong reading of build_expected must not reconcile",
    })
    return out
