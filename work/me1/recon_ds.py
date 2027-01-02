"""Reconciliation, coverage, limits and fail cases for track A (DeepSeek stock)."""
from __future__ import annotations

import os
import re
import struct

import track_ds as D
from srcrules import Source


def skeleton(name):
    n = re.sub(r"\d+", "#", name)
    return n


def coverage(names, grammar, binder, k_layers, k_mtp_layers):
    bindable = unbound = 0
    unbound_skel = {}
    out_of_range = []
    not_referenced = {}
    for n in names:
        st, detail = D.classify(n, grammar)
        if st == "bindable":
            bindable += 1
        else:
            unbound += 1
            unbound_skel[skeleton(n)] = unbound_skel.get(skeleton(n), 0) + 1
        li = D.layer_index(n)
        if li is not None:
            kind, idx = li
            if (kind == "layers" and idx >= k_layers) or (kind == "mtp" and idx >= k_mtp_layers):
                out_of_range.append(n)
        if not D.binder_referenced(n, binder):
            not_referenced[skeleton(n)] = not_referenced.get(skeleton(n), 0) + 1
    return {
        "names": len(names),
        "bindable": bindable,
        "unbound": unbound,
        "unbound_skeletons": dict(sorted(unbound_skel.items(), key=lambda kv: -kv[1])[:12]),
        "out_of_range_layers": len(out_of_range),
        "out_of_range_first": out_of_range[:3],
        "not_binder_referenced": sum(not_referenced.values()),
        "not_binder_referenced_skeletons":
            dict(sorted(not_referenced.items(), key=lambda kv: -kv[1])[:12]),
    }


def set_compare(expected, published, limit=5):
    exp = set(expected)
    pub = set(published)
    missing = sorted(exp - pub)
    extra = sorted(pub - exp)
    return {"expected": len(exp), "published": len(pub),
            "missing": len(missing), "missing_first": missing[:limit],
            "extra": len(extra), "extra_first": extra[:limit],
            "verdict": "PASS" if not missing and not extra else "FAIL"}


def engram_token_map(path, k_vocab, compressed_vocab):
    size = os.path.getsize(path)
    want = k_vocab * 4
    if size != want:
        return {"path": path, "bytes": size, "expected_bytes": want, "verdict": "FAIL"}
    with open(path, "rb") as fh:
        blob = fh.read()
    vals = struct.unpack("<%dI" % k_vocab, blob)
    bad = sum(1 for v in vals if v >= compressed_vocab)
    distinct = len(set(vals))
    return {"path": path, "bytes": size, "entries": k_vocab,
            "values_out_of_range": bad, "distinct": distinct,
            "required_distinct": compressed_vocab,
            "verdict": "PASS" if bad == 0 and distinct == compressed_vocab else "FAIL"}


def stage_table(index, supplied_files):
    return [
        {"stage": "published index", "status": "VERIFIED",
         "evidence": "%d names, %d shard files, total_size %s"
                     % (len(index["names"]), len(index["files"]), index["total_size"])},
        {"stage": "published shard headers", "status": "UNAVAILABLE",
         "evidence": "%d shard files supplied; dtype/shape/offset/alignment cannot be checked"
                     % supplied_files},
        {"stage": "HMIDX + JSON manifest", "status": "UNAVAILABLE",
         "evidence": "no rank{r}.hmidx and no manifest in the supplied inputs; the v8 loader "
                     "reads HMIDX (magic HMID, 128-byte header) plus a JSON manifest, not "
                     "safetensors"},
        {"stage": "v8 manifest name gate", "status": "DERIVED",
         "evidence": "resolve_layout grammar extracted from source and applied to the "
                     "published names"},
        {"stage": "v8 bind", "status": "NOT VERIFIED HERE",
         "evidence": "requires an HMIDX; binder literals extracted and compared only"},
        {"stage": "Engram table files", "status": "PARTIAL",
         "evidence": "token map supplied and checked; the two Engram layer files are not"},
    ]


def manifest_limits(loader_path):
    s = Source(loader_path)
    return [
        {"rule": "manifest rank must equal the loading rank", "cite": s.cite("mrank != rank")},
        {"rule": "world_size must be 3 when present", "cite": s.cite("mworld != 3")},
        {"rule": "duplicate tensor names are rejected", "cite": s.cite("seen_names.emplace")},
        {"rule": "unknown dtype is rejected", "cite": s.cite("dtype == DType::OTHER")},
        {"rule": "section must be one of text/mtp/vision/dfly/dspine2",
         "cite": s.cite("HM_ENGINE_E_LOAD", 6)[-2:]},
        {"rule": "axis must be full/row/col/flat", "cite": s.cite('axis == "flat"')},
        {"rule": "storage must be raw/ue8m0_2bit/zipserv3b_bf16/mode_a_attn",
         "cite": s.cite('storage == "mode_a_attn"')},
        {"rule": "raw storage requires stored_length == logical_length",
         "cite": s.cite("t.stored_len != t.logical_len")},
        {"rule": "logical length must equal local_rows*local_cols*itemsize",
         "cite": s.cite("want != t.logical_len")},
        {"rule": "destination offset must be 16-byte aligned and inside its section",
         "cite": s.cite("(t.dest_off & 15u) != 0")},
        {"rule": "dfly/dspine2 tensors must agree with the source table on shapes, slice "
                 "origins and extent", "cite": s.cite("resolve_dspine2(rank, t, false)")},
        {"rule": "expert tensors must name their scale partner",
         "cite": s.cite("scale_partner")},
        {"rule": "an unknown name fails the load", "cite": s.cite("resolve_layout(name, rank, t)")},
        {"rule": "the manifest must declare at least one tensor",
         "cite": s.cite("out->tensors.empty()")},
        {"rule": "resolve_layout does not bound-check the layer index",
         "cite": s.cite('std::atoi(name.substr(7, dot - 7).c_str())')},
        {"rule": "the text MTP block is bound only when no external drafter is loaded",
         "cite": ["%s:1743" % loader_path, "runtime_internal.hpp:1043"]},
    ]


def fail_cases(dfly_index, dfly_expected, ds_names, grammar, k_layers, k_mtp_layers):
    out = []

    # ---- F1 missing shard -------------------------------------------------
    files = sorted(dfly_index["files"])
    victim = files[1]
    dropped = set(dfly_index["files"][victim])
    kept = [n for n in dfly_index["names"] if n not in dropped]
    base = set_compare(dfly_expected, dfly_index["names"])
    mut = set_compare(dfly_expected, kept)
    out.append({
        "id": "DS-F1-missing-shard",
        "mutation": "drop shard %s from the dfly2 index" % victim,
        "baseline": base["verdict"],
        "mutated": mut["verdict"],
        "detected": base["verdict"] == "PASS" and mut["verdict"] == "FAIL",
        "evidence": "missing=%d first=%s" % (mut["missing"], mut["missing_first"][:2]),
        "source_rule": "dfly_table requires every name (loader.cpp:77-186); "
                       "build_model_table fails on a missing tensor (loader.cpp:1737-1740)",
    })

    # ---- F2 header-only ---------------------------------------------------
    out.append({
        "id": "DS-F2-header-only",
        "mutation": "not constructible: the track supplies no shard header at all",
        "baseline": "index only",
        "mutated": "NOT APPLICABLE",
        "detected": None,
        "evidence": "0 header captures are supplied, so the header-only distinction cannot "
                    "arise; the equivalent gap is that no shard file exists at all, which "
                    "F1 already covers",
        "source_rule": "n/a",
    })

    # ---- F3 misclassified MTP --------------------------------------------
    m = mtp_misclassification(ds_names, grammar, k_layers, k_mtp_layers)
    out.append({
        "id": "DS-F3-misclassified-mtp",
        "mutation": "publish mtp.0.* as layers.%d.* (the trunk layer index past kLayers)" % k_layers,
        "baseline": "bindable",
        "mutated": "grammar says %s, layer bound says out of range (%d names)"
                    % (",".join(m["grammar_after"]), m["out_of_range_after"]),
        "detected": m["detected"],
        "evidence": "%s; first=%s" % (m["note"], m["first"][:1]),
        "source_rule": "resolve_layout parses the layer index with atoi and does not bound "
                       "check it (loader.cpp:520-527); the binder bounds layers to kLayers "
                       "(runtime_internal.hpp:40, loader.cpp:1743)",
    })
    return out


def mtp_misclassification(ds_names, grammar, k_layers, k_mtp_layers):
    renamed = []
    for n in ds_names:
        if n.startswith("mtp.0."):
            renamed.append("layers.%d.%s" % (k_layers, n[len("mtp.0."):]))
        else:
            renamed.append(n)
    st_before = [D.classify(n, grammar)[0] for n in ds_names if n.startswith("mtp.0.")]
    st_after = [D.classify(n, grammar)[0] for n in renamed if n.startswith("layers.%d." % k_layers)]
    oor = [n for n in renamed if D.layer_index(n) == ("layers", k_layers)]
    return {
        "renamed": len(oor),
        "grammar_before": sorted(set(st_before)),
        "grammar_after": sorted(set(st_after)),
        "out_of_range_after": len(oor),
        "first": oor[:2],
        "detected": (set(st_after) == {"bindable"}) and len(oor) > 0,
        "note": "resolve_layout accepts the renamed names (no layer bound check), so the "
                "manifest gate alone does not catch a misclassified MTP block; only the "
                "binder's kLayers bound would",
    }
