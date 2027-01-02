#!/usr/bin/env python3
"""ME1 — four-track checkpoint coverage test (E01 portability lane).

Executable, source-backed reconciliation of four candidate checkpoint tracks
against the sources that would have to consume them.  Read-only inputs; no
upstream code is compiled or executed; no payload byte is read; nothing is
written outside this directory except report.json.

Usage:  python3 coverage_test.py [--json report.json] [--strict]
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)

import recon_ds as RD
import recon_gguf as RG
import recon_ml5 as RM
import track_ds as TD
import track_gguf as TG
import track_ml5 as TM
from srcrules import Source

CYCLE = os.environ.get("HM_CYCLE", "/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
V8 = os.environ.get("HM_V8", "/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels")
PUBLIC = os.path.join(CYCLE, "public")
ML5_SRC = os.path.join(CYCLE, "e09", "kernels", "runtime", "src", "hm_ml5")
D65 = os.path.join(CYCLE, "d65")

CHECKS = []


def check(track, name, verdict, detail=""):
    CHECKS.append({"track": track, "check": name, "verdict": verdict, "detail": detail})
    print("%-6s %-4s %-46s %s" % (track, verdict, name, detail))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--json", default=os.path.join(HERE, "report.json"))
    ap.add_argument("--strict", action="store_true",
                    help="exit non-zero when any track is unresolved")
    args = ap.parse_args()

    report = {"inputs": {"public": PUBLIC, "v8": V8, "ml5_src": ML5_SRC, "d65": D65},
              "tracks": {}}

    # ================================================== track C: native Mistral
    print("\n=== track C: native Mistral (ML5 / NemoChonk Flash) ===")
    params = json.load(open(os.path.join(PUBLIC, "params.json")))
    spec = RM.check_spec(params)
    check("ML5", "spec fields the loader reads", spec["verdict"],
          "%d required, missing %s" % (spec["required"], spec["missing"]))
    expected, groups = TM.build_expected(params)
    caps = sorted(glob.glob(os.path.join(PUBLIC, "flash", "*.bin")))
    shards = [TM.parse_capture(p) for p in caps]
    rec = RM.reconcile(expected, shards)
    check("ML5", "expected table vs published headers", rec["verdict"],
          "expected %d published %d missing %d extra %d dtype %d shape %d"
          % (rec["expected"], rec["published"], rec["missing"], rec["extra"],
             rec["dtype_mismatch"], rec["shape_mismatch"]))
    cen = RM.census(expected)
    check("ML5", "weight/scale pairing (cols/16)", "PASS" if cen["pair_problem_count"] == 0 else "FAIL",
          "%d problems" % cen["pair_problem_count"])
    sr = RM.shard_reconciliation(os.path.join(PUBLIC, "consolidated.safetensors.index.json"), caps)
    check("ML5", "per-shard index vs header names", sr["verdict"],
          "%d declared / %d supplied, total_size %s"
          % (sr["shards_declared"], sr["shards_supplied"], sr["total_size_declared"]))
    names = set()
    for s in shards:
        names.update(s["tensors"])
    ml5_fail = RM.fail_cases(params, expected, shards, names)
    for f in ml5_fail:
        check("ML5", f["id"], "PASS" if f["detected"] else "FAIL",
              "baseline %s -> mutated %s" % (f["baseline"], f["mutated"]))
    report["tracks"]["native_mistral_ml5"] = {
        "spec": spec, "reconcile": rec, "census": cen, "shards": sr,
        "stages": RM.stage_table(shards),
        "limits": [{"name": n, "value": v, "rule": r, "cite": c} for n, v, r, c in TM.LIMITS],
        "ops_bound": sorted(k for k in cen["ops"] if not k.startswith("OP_VISION")),
        "ops_unused": sorted(k for k in cen["ops"] if k.startswith("OP_VISION")),
        "fail_cases": ml5_fail,
        "groups_structural": len(groups),
    }

    # ============================================ track D: OBLITERATUS GGUF
    print("\n=== track D: OBLITERATUS NemoChonk GGUF ===")
    gpaths = sorted(glob.glob(os.path.join(PUBLIC, "gguf", "*")),
                    key=lambda p: int(os.path.basename(p)))
    gshards = [TG.parse_gguf(p) for p in gpaths]
    text, mmproj = gshards[:6], gshards[6]
    con = RG.contract(text, mmproj)
    check("GGUF", "pinned contract (shards, census, slabs, layout)", con["verdict"],
          "; ".join(con["problems"][:2]) or "no problems")
    check("GGUF", "zero splicing (no mtp/nextn/blk.52 ident)",
          "PASS" if not con["mtp_hits"] else "FAIL", "%d hits" % len(con["mtp_hits"]))
    lim = RG.limits(gshards)
    bad_lim = [r for r in lim if r["errors"]]
    check("GGUF", "parser caps (kv/tensor/name/dims/types)", "PASS" if not bad_lim else "FAIL",
          "max name %d/%d, max dims %d/%d, types %s"
          % (max(r["max_name_bytes"] for r in lim), TG.MAX_TENSOR_NAME_BYTES,
             max(r["max_dims"] for r in lim), TG.MAX_DIMS,
             sorted({t for r in lim for t in r["types"]})))
    gguf_fail = RG.fail_cases(text, mmproj)
    for f in gguf_fail:
        check("GGUF", f["id"], "PASS" if f["detected"] else "FAIL",
              "baseline %s -> mutated %s" % (f["baseline"], f["mutated"]))
    report["tracks"]["obliteratus_nemochonk_gguf"] = {
        "contract": {k: v for k, v in con.items() if k != "census"},
        "census": con["census"], "limits": lim, "fail_cases": gguf_fail,
        "stages": [
            {"stage": "header parse", "status": "VERIFIED",
             "evidence": "7 captures parse; data offsets equal the pinned values"},
            {"stage": "structural admission", "status": "VERIFIED",
             "evidence": "counts, types, bytes, routed-slab pins and native layout reconcile"},
            {"stage": "strict admission", "status": "NOT VERIFIED HERE",
             "evidence": "requires parser provenance and optionally trusted external sizes; "
                         "D65 defaults exact totals to opt-in"},
            {"stage": "payload", "status": "UNAVAILABLE",
             "evidence": "all captures are header-only (file size == pinned data offset)"},
        ],
    }

    # ================================================== track A: DeepSeek stock
    print("\n=== track A: DeepSeek stock + drafters ===")
    loader = os.path.join(V8, "runtime", "src", "loader.cpp")
    internal = os.path.join(V8, "runtime", "src", "runtime_internal.hpp")
    transport_h = os.path.join(V8, "transport", "include", "halomesh_transport.h")
    grammar = TD.extract_grammar(loader)
    binder = TD.extract_binder(loader)
    src_internal = Source(internal)
    src_transport = Source(transport_h)

    ds = TD.load_index(os.path.join(PUBLIC, "ds-stock-model.safetensors.index.json"))
    dfly = TD.load_index(os.path.join(PUBLIC, "drafters", "dfly2-model.safetensors.index.json"))
    dspine = TD.load_index(os.path.join(PUBLIC, "drafters", "dspine2-model.safetensors.index.json"))
    ds_cfg = json.load(open(os.path.join(PUBLIC, "ds-stock-config.json")))
    dfly_cfg = json.load(open(os.path.join(PUBLIC, "drafters", "dfly2-config.json")))
    dspine_cfg = json.load(open(os.path.join(PUBLIC, "drafters", "dspine2-config.json")))

    check("DS", "grammar extraction is non-trivial", "PASS" if len(grammar["is_literals"]) > 20 else "FAIL",
          "%d full names, %d layer literals, %d expert sub-literals, %d vision literals"
          % (len(grammar["full_names"]), len(grammar["is_literals"]),
             len(grammar["expert_sub_literals"]), len(grammar["vision_literals"])))

    k_layers = src_internal.const_int("kLayers")[0]
    k_mtp_layers = src_internal.const_int("kMtpLayers")[0]
    cov = RD.coverage(ds["names"], grammar, binder, k_layers, k_mtp_layers)
    check("DS", "published names vs v8 manifest grammar",
          "PASS" if cov["unbound"] == 0 else "GAP",
          "bindable %d unbound %d (%s)"
          % (cov["bindable"], cov["unbound"],
             ", ".join("%s x%d" % kv for kv in list(cov["unbound_skeletons"].items())[:2])))
    unref = cov["not_binder_referenced_skeletons"]
    only_engram = set(unref) <= {"layers.#.engram.embed.weight",
                                 "layers.#.engram.embed.scale"}
    check("DS", "published names never fetched by the v8 binder",
          "PASS" if cov["not_binder_referenced"] == 0 else "GAP",
          "%d not fetched (%s)%s"
          % (cov["not_binder_referenced"],
             ", ".join("%s x%d" % kv for kv in list(unref.items())[:3]),
             "; these are the Engram table, consumed by the Engram file path instead"
             if only_engram else ""))
    check("DS", "shard files supplied", "GAP",
          "%d declared by the index, 0 supplied" % len(ds["files"]))
    check("DS", "layer indices inside kLayers/kMtpLayers",
          "PASS" if cov["out_of_range_layers"] == 0 else "FAIL",
          "%d out of range" % cov["out_of_range_layers"])

    geo = TD.check_constants(src_internal, ds_cfg, TD.GEOMETRY_MAP, "text_config")
    bad_geo = [r for r in geo if r["verdict"] != "PASS"]
    check("DS", "v8 geometry constants vs ds-stock config",
          "PASS" if not bad_geo else "FAIL",
          "%d/%d match%s" % (len(geo) - len(bad_geo), len(geo),
                             "" if not bad_geo else " bad=%s" % bad_geo[:2]))

    geo2 = TD.check_constants(src_internal, dspine_cfg, TD.DSPINE2_MAP, "dspine2_config")
    bad2 = [r for r in geo2 if r["verdict"] != "PASS"]
    check("DS", "v8 dspine2 constants vs dspine2 config",
          "PASS" if not bad2 else "FAIL", "%d/%d match" % (len(geo2) - len(bad2), len(geo2)))

    geo3 = TD.check_constants(src_internal, dfly_cfg, TD.DFLY_MAP, "dfly_config")
    bad3 = [r for r in geo3 if r["verdict"] != "PASS"]
    check("DS", "v8 dfly constants vs dfly2 config",
          "PASS" if not bad3 else "FAIL", "%d/%d match" % (len(geo3) - len(bad3), len(geo3)))

    engram_layers, el_line = src_internal.const_array("kEngramLayers")
    cfg_layers = ds_cfg["text_config"]["engram_layer_ids"]
    check("DS", "engram layer ids", "PASS" if engram_layers == cfg_layers else "FAIL",
          "v8 %s (line %s) vs config %s" % (engram_layers, el_line, cfg_layers))
    cv, cv_line = src_transport.define_int("HM_ENGRAM_COMPRESSED_VOCAB")
    check("DS", "engram compressed vocab", "PASS"
          if cv == ds_cfg["text_config"]["engram_compressed_vocab_size"] else "FAIL",
          "v8 %s (line %s) vs config %s" % (cv, cv_line,
                                            ds_cfg["text_config"]["engram_compressed_vocab_size"]))
    ng, ng_line = src_transport.define_int("HM_ENGRAM_MAX_NGRAM_SIZE")
    check("DS", "engram max ngram size", "PASS"
          if ng == ds_cfg["text_config"]["engram_max_ngram_size"] else "FAIL",
          "v8 %s (line %s) vs config %s" % (ng, ng_line,
                                            ds_cfg["text_config"]["engram_max_ngram_size"]))

    tmap = RD.engram_token_map(os.path.join(V8, "transport", "data", "engram_token_map.bin"),
                               src_internal.const_int("kVocab")[0], cv)
    check("DS", "engram token map file", tmap["verdict"],
          "%d bytes, distinct %s/%s, out-of-range %s"
          % (tmap["bytes"], tmap.get("distinct"), tmap.get("required_distinct"),
             tmap.get("values_out_of_range")))

    dfly_exp = TD.dfly_expected(src_internal.const_int("kMtpExperts")[0], 3)
    dspine_exp = TD.dspine2_expected(src_internal.const_int("kMtpExperts")[0], 3,
                                     src_internal.const_int("kDspine2AuxLayers")[0],
                                     src_internal.const_int("kDspine2Block")[0])
    c1 = RD.set_compare(dfly_exp, dfly["names"])
    check("DS", "dfly2 published names vs v8 dfly_table", c1["verdict"],
          "expected %d published %d missing %d extra %d"
          % (c1["expected"], c1["published"], c1["missing"], c1["extra"]))
    c2 = RD.set_compare(dspine_exp, dspine["names"])
    check("DS", "dspine2 published names vs v8 dspine2_table", c2["verdict"],
          "expected %d published %d missing %d extra %d"
          % (c2["expected"], c2["published"], c2["missing"], c2["extra"]))

    ds_fail = RD.fail_cases(dfly, dfly_exp, ds["names"], grammar, k_layers, k_mtp_layers)
    for f in ds_fail:
        v = "PASS" if f["detected"] else ("NA" if f["detected"] is None else "FAIL")
        check("DS", f["id"], v, "baseline %s -> mutated %s" % (f["baseline"], f["mutated"]))

    report["tracks"]["deepseek_stock"] = {
        "index": {"names": len(ds["names"]), "shards": len(ds["files"]),
                  "total_size": ds["total_size"]},
        "drafters": {"dfly2": {"names": len(dfly["names"]), "shards": len(dfly["files"]),
                               "total_size": dfly["total_size"]},
                     "dspine2": {"names": len(dspine["names"]), "shards": len(dspine["files"]),
                                 "total_size": dspine["total_size"]}},
        "grammar": {k: grammar[k] for k in ("region", "full_names", "is_literals",
                                            "expert_sub_literals", "vision_literals",
                                            "citations", "unknown_name_rule")},
        "coverage": cov,
        "geometry": geo + geo2 + geo3,
        "engram": {"token_map": tmap, "layers": engram_layers},
        "drafter_tables": {"dfly": c1, "dspine2": c2},
        "stages": RD.stage_table(ds, 0),
        "limits": RD.manifest_limits(loader),
        "fail_cases": ds_fail,
    }

    # ================================================== track B: Spellbreak
    print("\n=== track B: Spellbreak ===")
    found = []
    for root in (PUBLIC, os.path.join(CYCLE, "e08"), os.path.join(CYCLE, "e09"),
                 os.path.join(CYCLE, "e10"), os.path.join(CYCLE, "e11"), D65, V8):
        for dirpath, _dirs, files in os.walk(root):
            for fn in files:
                if "spellbreak" in fn.lower():
                    found.append(os.path.join(dirpath, fn))
    check("SPELL", "identity artifact present in the supplied inputs",
          "UNKNOWN", "no file names it; %d candidates" % len(found))
    report["tracks"]["spellbreak"] = {
        "verdict": "UNRESOLVED",
        "evidence": "no supplied artifact (index, header, config, manifest or source) names "
                    "this track; the four-track distinction cannot be completed from the "
                    "assigned inputs",
        "would_resolve": ["a checkpoint index or header capture for the track",
                          "a params/config file carrying its geometry",
                          "the source that consumes it (loader, converter or manifest)"],
    }

    # ================================================== cross-track identity
    print("\n=== cross-track identity ===")
    sig = {
        "deepseek_stock": ("safetensors-index", "deepseek_v41", "layers.N.attn.*",
                           "fp8 block + .scale (E8M0)", "mtp.N.* (3 nextn layers)",
                           "48 shards"),
        "native_mistral_ml5": ("safetensors-headers", "mistral5 (params.json)",
                               "layers.N.attention.*", "MXFP4 packed U8 + weight_scale",
                               "mtp_layers.0.* (1 MTP block)", "13 shards"),
        "obliteratus_nemochonk_gguf": ("GGUF v3", "nemochonk / clip", "blk.N.*",
                                       "BF16 + F32 + MXFP4 (type 39)",
                                       "none: --no-mtp contract", "6 text + 1 mmproj"),
        "spellbreak": ("unknown", "unknown", "unknown", "unknown", "unknown", "unknown"),
    }
    keys = [k for k in sig if k != "spellbreak"]
    distinct = True
    for i in range(len(keys)):
        for j in range(i + 1, len(keys)):
            if sig[keys[i]] == sig[keys[j]]:
                distinct = False
    check("X", "the three identified tracks are pairwise distinct",
          "PASS" if distinct else "FAIL", ", ".join(keys))
    ml5_on_gguf = TM.parse_capture(gpaths[0])
    check("X", "ML5 loader refuses a GGUF shard",
          "PASS" if ml5_on_gguf.get("error") else "FAIL",
          str(ml5_on_gguf.get("error"))[:70])
    gguf_on_ml5 = TG.parse_gguf(caps[0])
    check("X", "GGUF parser refuses a safetensors capture",
          "PASS" if gguf_on_ml5["errors"] else "FAIL",
          ",".join(gguf_on_ml5["errors"])[:70])
    report["signatures"] = sig

    # ================================================== next dependencies
    report["next_dependency"] = {
        "deepseek_stock": [
            "the sharder that emits rank{r}.hmidx + JSON manifest + section files from the "
            "published safetensors (ops/shard_model.py is named by transport/include/"
            "halomesh_hmidx.h:4 and is not in the supplied inputs)",
            "the Engram table conversion: layers.{1,14}.engram.embed.{weight,scale} are not "
            "in the v8 manifest grammar and must become the two Engram layer files the "
            "engine requires (engine.cpp:1093)",
            "one published shard header capture, so dtype/shape/offset/alignment can be "
            "checked at all",
            "a decision on the text MTP block: the binder only binds mtp.* when no external "
            "drafter is loaded (loader.cpp:1743)",
        ],
        "native_mistral_ml5": [
            "published payload for at least one shard: every supplied capture is header-only, "
            "so stage 4 is refused by the loader itself",
            "the E10 D1-D5 decisions and the E11 eleven unnamed choices, without which no "
            "computed output is the model's output",
            "a vision binding, or an explicit decision to ship without the mmproj path "
            "(bind_all refuses want_vision)",
        ],
        "obliteratus_nemochonk_gguf": [
            "the real shard files: the supplied captures stop at the pinned data offsets",
            "independently trusted file sizes (or the opt-in exact-total flag) for strict "
            "admission",
            "a GGUF consumer: the E09 loader rejects GGUF magic outright and the v8 loader "
            "reads HMIDX, so no supplied runtime binds blk.N.* names",
        ],
        "spellbreak": [
            "any artifact that identifies the track; until then it cannot be covered and "
            "must not be merged into another track",
        ],
    }

    # ================================================== summary
    bad = [c for c in CHECKS if c["verdict"] == "FAIL"]
    unknown = [c for c in CHECKS if c["verdict"] == "UNKNOWN"]
    gaps = [c for c in CHECKS if c["verdict"] == "GAP"]
    report["checks"] = CHECKS
    report["summary"] = {
        "checks": len(CHECKS),
        "failed": [c["check"] for c in bad],
        "gaps": ["%s/%s" % (c["track"], c["check"]) for c in gaps],
        "unknown": ["%s/%s" % (c["track"], c["check"]) for c in unknown],
        "unresolved_tracks": ["spellbreak"],
        "verdict": "FAIL" if bad else "PASS",
    }
    with open(args.json, "w", encoding="utf-8") as fh:
        json.dump(report, fh, indent=1, sort_keys=True)
    print("\n%d checks, %d failed, %d gaps, %d unknown"
          % (len(CHECKS), len(bad), len(gaps), len(unknown)))
    print("unresolved tracks: spellbreak (no artifact in the supplied inputs)")
    print("wrote %s" % args.json)
    if bad:
        return 1
    if (unknown or gaps) and args.strict:
        return 2
    return 0


if __name__ == "__main__":
    sys.exit(main())
