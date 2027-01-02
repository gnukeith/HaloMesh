"""Reconciliation, limits and fail cases for track D (OBLITERATUS GGUF)."""
from __future__ import annotations

import os

import track_gguf as G


def census(shards):
    per = []
    tot = {"F32": 0, "BF16": 0, "MXFP4": 0, "other": 0}
    bytes_tot = {"F32": 0, "BF16": 0, "MXFP4": 0}
    names = []
    for s in shards:
        c = {"F32": 0, "BF16": 0, "MXFP4": 0, "other": 0}
        b = {"F32": 0, "BF16": 0, "MXFP4": 0}
        for t in s["tensors"]:
            lay = G.TYPE_LAYOUT.get(t["type"])
            if lay is None:
                c["other"] += 1
                tot["other"] += 1
                continue
            c[lay[0]] += 1
            tot[lay[0]] += 1
            nb = G.tensor_bytes(t)
            if nb is not None:
                b[lay[0]] += nb
                bytes_tot[lay[0]] += nb
            names.append(t["name"])
        per.append({"path": os.path.basename(s["path"]), "tensors": len(s["tensors"]),
                    "counts": c, "bytes": b,
                    "split_no": s["kvs"].get("split.no", (None, None))[1],
                    "split_count": s["kvs"].get("split.count", (None, None))[1],
                    "split_tensors": s["kvs"].get("split.tensors.count", (None, None))[1],
                    "data_offset": s["data_offset"], "file_size": s["file_size"],
                    "header_only": s["header_only"], "errors": s["errors"]})
    return {"per_shard": per, "totals": tot, "bytes": bytes_tot,
            "names": names, "unique_names": len(set(names))}


def contract(shards, mmproj):
    """Reconcile the supplied headers against the D65 pinned contract."""
    text = [s for s in shards]
    c = census(text)
    m = census([mmproj])
    problems = []

    # --- shard identity ---------------------------------------------------
    if len(text) != G.EXPECTED_TEXT_SHARDS:
        problems.append("native layout requires exactly 6 text shards, got %d" % len(text))
    for i, s in enumerate(text):
        if s["kvs"].get("split.no", (None, None))[1] != i:
            problems.append("shard %d split.no mismatch" % i)
        if s["kvs"].get("split.count", (None, None))[1] != G.EXPECTED_TEXT_SHARDS:
            problems.append("shard %d split.count mismatch" % i)
        if s["kvs"].get("split.tensors.count", (None, None))[1] != G.EXPECTED_TEXT_TENSORS:
            problems.append("shard %d split.tensors.count mismatch" % i)
        has_arch = "general.architecture" in s["kvs"]
        arch = s["kvs"].get("general.architecture", (None, None))[1]
        if i == 0 and (not has_arch or arch != G.EXPECTED_TEXT_ARCH):
            problems.append("native layout: shard 0 general.architecture must be nemochonk")
        if i > 0 and has_arch:
            problems.append("native layout: shard %d must not declare general.architecture" % i)
        if s["data_offset"] != G.EXPECTED_TEXT_DATA_OFFSETS[i]:
            problems.append("shard %d data offset %d != pinned %d"
                            % (i, s["data_offset"], G.EXPECTED_TEXT_DATA_OFFSETS[i]))
    if mmproj["kvs"].get("general.architecture", (None, None))[1] != G.EXPECTED_MMPROJ_ARCH:
        problems.append("mmproj architecture mismatch")
    if mmproj["data_offset"] != G.EXPECTED_MMPROJ_DATA_OFFSET:
        problems.append("mmproj data offset mismatch")

    # --- geometry ---------------------------------------------------------
    bc = text[0]["kvs"].get("nemochonk.block_count", (None, None))[1]
    if bc != G.EXPECTED_BLOCK_COUNT:
        problems.append("block_count %r != %d" % (bc, G.EXPECTED_BLOCK_COUNT))
    cl = text[0]["kvs"].get("nemochonk.context_length", (None, None))[1]
    if cl != G.EXPECTED_CONTEXT_LENGTH:
        problems.append("context_length %r != %d" % (cl, G.EXPECTED_CONTEXT_LENGTH))

    # --- tensor and byte census ------------------------------------------
    if sum(c["totals"].values()) != G.EXPECTED_TEXT_TENSORS:
        problems.append("text tensor total %d != %d" % (sum(c["totals"].values()),
                                                       G.EXPECTED_TEXT_TENSORS))
    if c["totals"]["BF16"] != G.EXPECTED_TEXT_BF16:
        problems.append("text BF16 %d != %d" % (c["totals"]["BF16"], G.EXPECTED_TEXT_BF16))
    if c["totals"]["F32"] != G.EXPECTED_TEXT_F32:
        problems.append("text F32 %d != %d" % (c["totals"]["F32"], G.EXPECTED_TEXT_F32))
    if c["totals"]["MXFP4"] != G.EXPECTED_TEXT_MXFP4:
        problems.append("text MXFP4 %d != %d" % (c["totals"]["MXFP4"], G.EXPECTED_TEXT_MXFP4))
    if c["bytes"]["BF16"] != G.EXPECTED_TEXT_BF16_BYTES:
        problems.append("text BF16 bytes %d != %d" % (c["bytes"]["BF16"], G.EXPECTED_TEXT_BF16_BYTES))
    if c["bytes"]["F32"] != G.EXPECTED_TEXT_F32_BYTES:
        problems.append("text F32 bytes %d != %d" % (c["bytes"]["F32"], G.EXPECTED_TEXT_F32_BYTES))
    if c["bytes"]["MXFP4"] != G.EXPECTED_TEXT_MXFP4_BYTES:
        problems.append("text MXFP4 bytes %d != %d" % (c["bytes"]["MXFP4"], G.EXPECTED_TEXT_MXFP4_BYTES))
    if m["totals"]["BF16"] + m["totals"]["F32"] != G.EXPECTED_MMPROJ_TENSORS:
        problems.append("mmproj tensor total mismatch")
    if m["bytes"]["BF16"] != G.EXPECTED_MMPROJ_BF16_BYTES:
        problems.append("mmproj BF16 bytes mismatch")
    if m["bytes"]["F32"] != G.EXPECTED_MMPROJ_F32_BYTES:
        problems.append("mmproj F32 bytes mismatch")

    # --- routed slab pins -------------------------------------------------
    seen = {}
    slab_problems = []
    per_shard_slabs = {}
    for i, s in enumerate(text):
        n = 0
        for t in s["tensors"]:
            mo = G.ROUTE_RE.match(t["name"])
            if not mo:
                if t["type"] == 39:
                    slab_problems.append("mxfp4 tensor not a routed slab: %s" % t["name"])
                continue
            layer, kind = int(mo.group(1)), mo.group(2)
            n += 1
            pin = G.expected_routed_slab_pin(layer, kind)
            if pin is None:
                slab_problems.append("unexpected routed layer %d" % layer)
                continue
            shard, rel = pin
            if shard != i:
                slab_problems.append("%s pinned to shard %d but found in %d" % (t["name"], shard, i))
            if t["offset"] != rel:
                slab_problems.append("%s offset %d != pinned %d" % (t["name"], t["offset"], rel))
            want_dims = ([G.ROUTED_LATENT, G.ROUTED_INTER, G.ROUTED_EXPERTS] if kind == "up"
                         else [G.ROUTED_INTER, G.ROUTED_LATENT, G.ROUTED_EXPERTS])
            if list(t["dims"]) != want_dims:
                slab_problems.append("%s dims %s != %s" % (t["name"], t["dims"], want_dims))
            if G.tensor_bytes(t) != G.EXPECTED_MXFP4_SLAB_BYTES:
                slab_problems.append("%s bytes != pinned slab bytes" % t["name"])
            key = (layer, kind)
            if key in seen:
                slab_problems.append("duplicate routed slab %s" % t["name"])
            seen[key] = i
        per_shard_slabs[i] = n
    for i in range(G.ROUTED_SLAB_SHARDS):
        total = G.EXPECTED_MXFP4_UP + G.EXPECTED_MXFP4_DOWN
        start = i * G.ROUTED_SLABS_PER_SHARD
        want = min(G.ROUTED_SLABS_PER_SHARD, max(0, total - start))
        if per_shard_slabs.get(i, 0) != want:
            slab_problems.append("shard %d has %d slabs, pinned %d"
                                 % (i, per_shard_slabs.get(i, 0), want))
    if len(seen) != G.EXPECTED_MXFP4_UP + G.EXPECTED_MXFP4_DOWN:
        slab_problems.append("routed slabs seen %d != 72" % len(seen))
    problems.extend(slab_problems[:8])

    # --- zero splicing ----------------------------------------------------
    mtp_hits = []
    for s in text + [mmproj]:
        for t in s["tensors"]:
            if G.is_forbidden_mtp_ident(t["name"]):
                mtp_hits.append(t["name"])
        for k in s["kvs"]:
            if G.is_forbidden_mtp_ident(k):
                mtp_hits.append("kv:" + k)
    if mtp_hits:
        problems.append("forbidden mtp idents: %s" % mtp_hits[:4])

    # --- payload ----------------------------------------------------------
    payload = {
        "header_only_all": all(s["header_only"] for s in text + [mmproj]),
        "payload_bytes_present": sum(s["payload_bytes_present"] for s in text + [mmproj]),
        "declared_text_file_bytes": G.EXPECTED_TEXT_FILE_BYTES,
        "declared_mmproj_file_bytes": G.EXPECTED_MMPROJ_FILE_BYTES,
        "supplied_bytes": sum(s["file_size"] for s in text + [mmproj]),
    }
    return {
        "text_shards": len(text),
        "census": {"totals": c["totals"], "bytes": c["bytes"],
                   "mmproj_totals": m["totals"], "mmproj_bytes": m["bytes"],
                   "per_shard": c["per_shard"]},
        "routed_slabs_seen": len(seen),
        "per_shard_slabs": per_shard_slabs,
        "mtp_hits": mtp_hits[:8],
        "payload": payload,
        "problems": problems,
        "verdict": "PASS" if not problems else "FAIL",
    }


def limits(shards):
    rows = []
    for s in shards:
        rows.append({
            "path": os.path.basename(s["path"]),
            "kv_count": s["kv_count"],
            "kv_cap": G.MAX_METADATA_KVS,
            "tensor_count": s["tensor_count"],
            "tensor_cap": G.MAX_TENSORS_PER_SHARD,
            "max_name_bytes": max((len(t["name"].encode()) for t in s["tensors"]), default=0),
            "name_cap": G.MAX_TENSOR_NAME_BYTES,
            "max_dims": max((len(t["dims"]) for t in s["tensors"]), default=0),
            "dim_cap": G.MAX_DIMS,
            "types": sorted({G.TYPE_LAYOUT.get(t["type"], ("?", 0, 0))[0] for t in s["tensors"]}),
            "errors": s["errors"],
        })
    return rows


def fail_cases(text, mmproj):
    out = []
    base = contract(text, mmproj)

    # ---- F1 missing shard -------------------------------------------------
    kept = [s for i, s in enumerate(text) if i != 3]
    mut = contract(kept, mmproj)
    out.append({
        "id": "GGUF-F1-missing-shard",
        "mutation": "drop text shard 3 from the supplied set",
        "baseline": base["verdict"],
        "mutated": mut["verdict"],
        "detected": base["verdict"] == "PASS" and mut["verdict"] == "FAIL",
        "evidence": "; ".join(mut["problems"][:3]),
        "source_rule": "split.no/split.count contract and routed-slab pins "
                       "(obl_gguf_manifest.hpp:91-92,494-535)",
    })

    # ---- F2 header-only ---------------------------------------------------
    declared_ok = True
    for i, s in enumerate(text):
        for t in s["tensors"]:
            nb = G.tensor_bytes(t) or 0
            if s["data_offset"] + t["offset"] + nb > s["file_size"]:
                declared_ok = False
    naive = all(s["data_offset"] + 0 <= G.EXPECTED_TEXT_FILE_BYTES for s in text)
    out.append({
        "id": "GGUF-F2-header-only",
        "mutation": "admit the supplied captures as payload-complete",
        "baseline": "header-only: %s (payload bytes present = %d)"
                    % (base["payload"]["header_only_all"], base["payload"]["payload_bytes_present"]),
        "mutated": "REJECTED" if not declared_ok else "NOT DETECTED",
        "detected": (not declared_ok) and base["payload"]["header_only_all"],
        "evidence": "every declared tensor span ends past the observed file size; a checker "
                    "that trusts the pinned total (%d B) instead of the observed size would "
                    "admit it (naive=%s)" % (G.EXPECTED_TEXT_FILE_BYTES, naive),
        "source_rule": "parser-sealed source facts and trusted_file_sizes "
                       "(obl_gguf_manifest.hpp:9-25, D65 REPORT repair 1/2)",
    })

    # ---- F3 misclassified MTP --------------------------------------------
    injected = dict(text[5])
    injected["tensors"] = list(text[5]["tensors"]) + [
        {"name": "blk.52.attn_q.weight", "dims": [5632, 5120], "type": 30, "offset": 0}]
    injected["kvs"] = dict(text[5]["kvs"])
    injected["kvs"]["nemochonk.nextn_predict_layers"] = ("u32", 3)
    mut_shards = text[:5] + [injected]
    mut = contract(mut_shards, mmproj)
    bc_mut = dict(text[0])
    bc_mut["kvs"] = dict(text[0]["kvs"])
    bc_mut["kvs"]["nemochonk.block_count"] = ("u32", 53)
    mut_bc = contract([bc_mut] + text[1:], mmproj)
    out.append({
        "id": "GGUF-F3-misclassified-mtp",
        "mutation": "inject a blk.52 tensor plus a nextn metadata key, and set block_count=53",
        "baseline": base["verdict"],
        "mutated": "FAIL idents=%s / block_count=%s" % (mut["verdict"], mut_bc["verdict"]),
        "detected": mut["verdict"] == "FAIL" and mut_bc["verdict"] == "FAIL",
        "evidence": "mtp hits: %s; problems: %s"
                    % (mut["mtp_hits"][:3], "; ".join(mut_bc["problems"][:2])),
        "source_rule": "zero splicing: is_forbidden_mtp_ident and block_count "
                       "(obl_gguf_manifest.hpp:49-56,557-582,89)",
    })

    # ---- negative control -------------------------------------------------
    # Rename an existing tensor (counts and bytes unchanged) and add a metadata
    # key, so only the zero-splicing rule can reject the shard.
    ctl_shard = dict(text[5])
    ctl_tensors = [dict(t) for t in text[5]["tensors"]]
    victim = None
    for t in ctl_tensors:
        if not G.ROUTE_RE.match(t["name"]):
            victim = t
            break
    victim["name"] = "blk.52.attn_q.weight"
    ctl_shard["tensors"] = ctl_tensors
    ctl_shard["kvs"] = dict(text[5]["kvs"])
    ctl_shard["kvs"]["nemochonk.nextn_predict_layers"] = ("u32", 3)
    ctl_shards = text[:5] + [ctl_shard]
    on = contract(ctl_shards, mmproj)
    saved = G.is_forbidden_mtp_ident
    try:
        G.is_forbidden_mtp_ident = lambda s: False
        ctl = contract(ctl_shards, mmproj)
    finally:
        G.is_forbidden_mtp_ident = saved
    out.append({
        "id": "GGUF-NEG-control-splicing-disabled",
        "mutation": "rename one tensor to blk.52.*, add a nextn metadata key, then disable "
                    "the zero-splicing rule",
        "baseline": "rule on: %s (%s)" % (on["verdict"], "; ".join(on["problems"][:1])),
        "mutated": "rule off: %s" % ctl["verdict"],
        "detected": on["verdict"] == "FAIL" and ctl["verdict"] == "PASS",
        "evidence": "counts and bytes are unchanged by the rename, so only the splicing rule "
                    "can reject it; with the rule off the same shard passes",
        "source_rule": "the rule, not the census, is what rejects a spliced MTP",
    })
    return out
