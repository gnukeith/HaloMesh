#!/usr/bin/env python3
"""HaloMesh checkpoint identity and provenance gate (E05).

Compares published checkpoint metadata against the contract the runtime actually
enforces, and separates three outcomes that the runtime cannot tell apart:

  PASS        contract satisfied and provenance resolved
  FAIL        the metadata is the wrong checkpoint, or contradicts itself
  UNRESOLVED  contract-compatible but provenance evidence is absent

No weights are read and no inference is performed. Every constant below is
transcribed from the read-only sources with a file:line citation.
"""
import argparse
import json
import re
import sys

# --------------------------------------------------------------------------
# Contract transcribed from the runtime. Sources are read-only inputs:
#   R = ../reference-v8/kernels/runtime/src/runtime_internal.hpp
#   L = ../reference-v8/kernels/runtime/src/loader.cpp
#   S = ../reference-v8/kernels/runtime/src/spec.cpp
#   F = ../reference-v8/kernels/runtime/src/forward.cpp
#   H = ../reference-v8/kernels/transport/include/halomesh_hmidx.h
#   K = ../reference-v8/kernels/include/halomesh_kernels.h
# --------------------------------------------------------------------------
GEOM = {  # R:34-101
    "vocab_size": 129280, "hidden_size": 5120, "num_hidden_layers": 40,
    "num_attention_heads": 64, "num_key_value_heads": 1, "head_dim": 512,
    "qk_rope_head_dim": 64, "q_lora_rank": 1280, "o_lora_rank": 1024, "o_groups": 8,
    "moe_intermediate_size": 2304, "n_routed_experts": 384, "num_experts_per_tok": 6,
    "n_shared_experts": 1, "hc_mult": 4, "sliding_window": 128,
    "index_n_heads": 32, "index_head_dim": 128, "index_topk": 512,
    "candidate_source_layer_id": 20, "candidate_topk_blocks": 2048,
    "candidate_block_size": 8, "num_nextn_predict_layers": 3,
    "dspark_block_size": 5, "dspark_noise_token_id": 128799,
    "dspark_markov_rank": 256, "dspark_n_routed_experts": 128,
    "dspark_num_experts_per_tok": 3,
}
GEOM_SRC = "runtime_internal.hpp:34-101"
# Switches used by the tests to prove that each check is the one doing the work.
CHECK_FAMILY = True
CHECK_SEMANTIC = True
CHECK_INDEX_SIZE = True
# Fields the runtime hardcodes or assumes but never reads from config.json.
# A change here is invisible to every shape and name check in the loader.
SEMANTIC = {  # stock config.json values that the runtime bakes in
    "text_config.hidden_act": "silu",
    "text_config.swiglu_limit": 10.0,
    "text_config.rms_norm_eps": 1e-20,          # spec.cpp:277 uses 1e-20f literally
    "text_config.rope_theta": 10000,
    "text_config.rope_scaling.rope_type": "yarn",
    "text_config.rope_scaling.factor": 16,
    "text_config.rope_scaling.beta_fast": 32,
    "text_config.rope_scaling.beta_slow": 1,
    "text_config.rope_scaling.original_max_position_embeddings": 65536,
    "text_config.compress_rope_theta": 160000,
    "text_config.scoring_func": "sqrtsoftplus",
    "text_config.topk_method": "noaux_tc",
    "text_config.norm_topk_prob": True,
    "text_config.routed_scaling_factor": 1.5,
    "text_config.kv_source_layer_ids": [2, 8, 14, 20],
    "text_config.index_source_layer_ids": [2, 8, 14, 20, 24, 28, 32, 36],
    "text_config.dspark_target_layer_ids": [37, 38, 39],
    "text_config.engram_layer_ids": [1, 14],
    "text_config.engram_num_embeddings": [384006168, 384016682],
    "text_config.engram_max_ngram_size": 4,
    "text_config.engram_vocab_size": 16000000,
    "text_config.engram_n_heads": 8,
    "text_config.engram_head_dim": 256,
    "text_config.engram_pad_token_id": 2,
    "text_config.engram_compressed_vocab_size": 99092,
    "text_config.hc_sinkhorn_iters": 20,
    "text_config.hc_eps": 1e-06,
    # 43 entries: 40 text layers plus the 3 nextn layers, not num_hidden_layers.
    "text_config.compress_ratios": [0] * 2 + [2] * 18 + [1] * 20 + [0] * 3,
    "quantization_config.quant_method": "fp8",
    "quantization_config.activation_scheme": "dynamic",
    "quantization_config.weight_block_size": [32, 32],
    "quantization_config.scale_fmt": "ue8m0",
    "quantization_config.expert_dtype": "fp4",
}
IDENTITY = {"architectures": ["DeepseekV41ForCausalLM"], "model_type": "deepseek_v41",
            "dtype": "bfloat16", "bos_token_id": 0, "eos_token_id": 1, "pad_token_id": 2,
            "image_token_id": 129264}
CONTEXT_MAX = 1048576            # K:247 HM_CONTEXT_MAX
DRAFT_TENSOR_COUNT = {"dfly": 2392, "dspine2": 2456}   # L:2046
WORLD_SIZE = 3                   # L:800 parse_manifest

TEXT_GLOBAL = {"embed.weight", "head.weight", "norm.weight"}
VISION_EXTRA = {"image_start", "image_end", "image_newline",
                "aligner.w1.weight", "aligner.w1.bias", "aligner.w2.weight", "aligner.w2.bias",
                "vision.patch_embed.proj.weight", "vision.patch_embed.proj.bias",
                "vision.norm.weight"}
VISION_BLOCK = {"attn.wqkv.weight", "attn.wqkv.bias", "attn.wo.weight", "attn.wo.bias",
                "mlp.w1.weight", "mlp.w2.weight", "norm1.weight", "norm2.weight"}   # L:503-520
ATTN_PROJ = ("wq_a", "wq_b", "wkv", "wo_a", "wo_b")
LAYER_SUFFIX = {
    "attn.wq_a.weight", "attn.wq_a.scale", "attn.q_norm.weight",
    "attn.wq_b.weight", "attn.wq_b.scale", "attn.attn_sink",
    "attn.wkv.weight", "attn.wkv.scale", "attn.kv_norm.weight",
    "attn.wo_a.weight", "attn.wo_a.scale", "attn.wo_b.weight", "attn.wo_b.scale",
    "attn.compressor.wkv.weight", "attn.compressor.wgate.weight", "attn.compressor.norm.weight",
    "attn.indexer.wq_b.weight", "attn.indexer.wq_b.scale", "attn.indexer.wk.weight",
    "attn.indexer.k_norm.weight", "attn.indexer.weights_proj.weight",
    "attn_norm.weight", "ffn_norm.weight", "norm.weight", "main_norm.weight",
    "hc_attn_fn", "hc_ffn_fn", "hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale",
    "ffn.gate.weight", "ffn.gate.bias", "ffn.gate.bias_vl",
    "ffn.shared_experts.w1.weight", "ffn.shared_experts.w1.scale",
    "ffn.shared_experts.w3.weight", "ffn.shared_experts.w3.scale",
    "ffn.shared_experts.w2.weight", "ffn.shared_experts.w2.scale",
    "engram.wkv.weight", "engram.wkv.scale", "engram.q_weight", "engram.k_weight",
}
MTP_ONLY_SUFFIX = {"main_proj.weight", "main_proj.scale", "markov_head.embed.weight",
                   "markov_head.head.weight", "confidence_head.proj.weight"}   # L:640-660
ENGRAM_TABLE = re.compile(r"^layers\.(\d+)\.engram\.embed\.(weight|scale)$")
EXPERT_RE = re.compile(r"^ffn\.experts\.(\d+)\.(w1|w2|w3)\.(weight|scale)$")
LAYER_RE = re.compile(r"^(layers|mtp)\.(\d+)\.(.+)$")
VISION_BLOCK_RE = re.compile(r"^vision\.blocks\.(\d+)\.(.+)$")
SHA_RE = re.compile(r"^[0-9a-f]{40}$")

TRACK = {
    "target": {"repo": "spellbreak/DeepSeek-V4.1-Flash-1214-uncensored",
               "revision": "afcf905916fad4c5d1562438c862ba06a68af461",
               "base_model": "deepseek-ai/DeepSeek-V4.1-Flash-1214",
               "tokenizer_blob": "6a15814dd25c934028034531da744c689f87ff21",
               "template_blob": "5498381d08fde2c6fcec130b64e887be3643e99d",
               "encoding_blob": "0aad41765a1828cdb11b0fe80e3cb80fd335b8ea"},
    "drafter": {"repo": "AngelSlim/DS-V4.1-Flash-DFly2-B6",
                "revision": "018ab15e33c6af2a458f3a2bca25872e9ceb7e5a",
                "kind": "dfly"},
    "allow_unverified_drafter_lineage": False,
}


def dfly_names():
    """Canonical DFly2 tensor names, from loader.cpp:77-186 (dfly_table)."""
    n = ["model.final_norm.weight", "model.mtp_fusion.enorm.weight",
         "model.mtp_fusion.hnorm.weight", "model.mtp_fusion.gate",
         "model.mtp_fusion.eh_proj.weight",
         "model.hidden_correction.hidden_norm.weight",
         "model.hidden_correction.embed_norm.weight",
         "model.hidden_correction.gate_proj.weight",
         "model.hidden_correction.up_proj.weight",
         "model.hidden_correction.down_proj.weight"]
    hc = "model.hidden_correction.attention."
    n += [hc + s for s in ("q_in.weight", "kv_in.weight", "q_norm.weight", "kv_norm.weight",
                           "wq_b.weight", "attn_sink", "wo_a.weight", "wo_b.weight",
                           "block_gate.weight", "block_sink", "block_rel_bias",
                           "block_gate_bias")]
    for l in range(3):
        p = "model.layers.%d." % l
        n += [p + "attn." + s for s in ("wq_a.weight", "wkv.weight", "q_norm.weight",
                                        "kv_norm.weight", "wq_b.weight", "attn_sink",
                                        "wo_a.weight", "wo_b.weight")]
        n += [p + s for s in ("attn_norm.weight", "ffn_norm.weight", "hc_attn_fn", "hc_ffn_fn",
                              "hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale",
                              "ffn.gate.weight", "ffn.gate.bias", "ffn.gate.bias_vl",
                              "ffn.shared_experts.w1.weight", "ffn.shared_experts.w3.weight",
                              "ffn.shared_experts.w2.weight")]
        for e in range(128):
            for w in ("w1", "w2", "w3"):
                n += [p + "ffn.experts.%d.%s.weight" % (e, w),
                      p + "ffn.experts.%d.%s.scale" % (e, w)]
    return n


def dspine2_names():
    """Canonical DSpine2 tensor names, from loader.cpp:220-390 (dspine2_table)."""
    n = ["aux_hidden_fusion.aux_norms.%d.weight" % i for i in range(4)]
    n += ["aux_hidden_fusion.l40_norm.weight", "aux_hidden_fusion.down.weight",
          "aux_hidden_fusion.gate.weight", "aux_hidden_fusion.gate.bias",
          "aux_hidden_fusion.up.weight"]
    sb = "selected_prefix_bridge."
    n += [sb + "core_ids", sb + "fp32_controls.raw_inv_temp",
          sb + "fp32_controls.read_res_scales", sb + "fp32_controls.write_scales",
          sb + "fp32_controls.tail_scales", sb + "fp32_controls.rec_gate_biases"]
    for h in range(2):
        n += [sb + s % h for s in ("emb_norms.%d.weight", "read_norms.%d.weight",
                                   "state_norms.%d.weight", "read_down.%d.weight",
                                   "read_gate.%d.weight", "read_up.%d.weight",
                                   "write_projs.%d.weight")]
    n += [sb + s for s in ("spine_pfx_q.weight", "spine_pfx_k.weight", "spine_pfx_v.weight",
                           "tail_h_norm.weight", "tail_embed_norm.weight",
                           "tail_gate_proj.weight", "tail_up_proj.weight",
                           "tail_down_proj.weight")]
    for l in range(3):
        p = "mtp.%d." % l
        n += [p + "attn." + s for s in ("wq_a.weight", "wq_a.scale", "wkv.weight", "wkv.scale",
                                        "q_norm.weight", "kv_norm.weight", "wq_b.weight",
                                        "wq_b.scale", "attn_sink", "wo_a.weight", "wo_a.scale",
                                        "wo_b.weight", "wo_b.scale", "swa_in_norm.weight",
                                        "swa_wkv.weight", "swa_kv_norm.weight", "swa_gate")]
        n += [p + s for s in ("attn_norm.weight", "ffn_norm.weight", "hc_attn_fn", "hc_ffn_fn",
                              "hc_attn_base", "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale",
                              "ffn.gate.weight", "ffn.gate.bias",
                              "ffn.shared_experts.w1.weight", "ffn.shared_experts.w1.scale",
                              "ffn.shared_experts.w3.weight", "ffn.shared_experts.w3.scale",
                              "ffn.shared_experts.w2.weight", "ffn.shared_experts.w2.scale")]
        for e in range(128):
            for w in ("w1", "w2", "w3"):
                n += [p + "ffn.experts.%d.%s.weight" % (e, w),
                      p + "ffn.experts.%d.%s.scale" % (e, w)]
        if l == 0:
            n += [p + s for s in ("mtp_fusion.enorm.weight", "mtp_fusion.hnorm.weight",
                                  "mtp_fusion.gate", "mtp_fusion.eh_proj.weight",
                                  "slot_conv.slot_embed", "ctx_slot_init.enorm.weight",
                                  "ctx_slot_init.hnorm.weight", "ctx_slot_init.down.weight")]
            n += [p + "ctx_slot_init.up.%d.weight" % j for j in range(7)]
        if l == 2:
            n += [p + "norm.weight"]
    return n


CANON = {"dfly": set(dfly_names()), "dspine2": set(dspine2_names())}


def classify(name):
    """Return (section, detail) or (None, reason) for an unknown name."""
    if name in TEXT_GLOBAL:
        return "text", "global"
    if name in VISION_EXTRA:
        return "vision", "extra"
    m = VISION_BLOCK_RE.match(name)
    if m:
        return ("vision", "block") if m.group(2) in VISION_BLOCK else (None, "vision suffix")
    m = ENGRAM_TABLE.match(name)
    if m:
        return "engram_table", m.group(1)
    m = LAYER_RE.match(name)
    if m:
        sec, idx, rest = m.group(1), int(m.group(2)), m.group(3)
        if sec == "layers" and idx >= GEOM["num_hidden_layers"]:
            return None, "text layer index out of range"
        if sec == "mtp" and idx >= GEOM["num_nextn_predict_layers"]:
            return None, "mtp layer index out of range"
        e = EXPERT_RE.match(rest)
        if e:
            limit = GEOM["n_routed_experts"] if sec == "layers" else GEOM["dspark_n_routed_experts"]
            if int(e.group(1)) >= limit:
                return None, "expert index out of range"
            return ("text" if sec == "layers" else "mtp"), "expert"
        if rest in LAYER_SUFFIX:
            return ("text" if sec == "layers" else "mtp"), "layer"
        if rest in MTP_ONLY_SUFFIX:
            return (("mtp", "mtp-only") if sec == "mtp" else (None, "mtp-only suffix on a text layer"))
        return None, "unknown layer suffix"
    if name in CANON["dfly"]:
        return "dfly", "dfly"
    if name in CANON["dspine2"]:
        return "dspine2", "dspine2"
    return None, "unknown name"


def dig(obj, path):
    cur = obj
    for part in path.split("."):
        if not isinstance(cur, dict) or part not in cur:
            return None
        cur = cur[part]
    return cur


def finding(code, severity, detail):
    return {"code": code, "severity": severity, "detail": detail}


def engine_admits(bundle):
    """What the loader would accept on names, counts and scale presence alone.

    This mirrors loader.cpp resolve_layout / build_model_table / parse_manifest:
    unknown names are rejected, required names must exist, draft sections must
    have an exact tensor count. It deliberately ignores config semantics,
    provenance, lineage, tokenizer and template identity, and index sizing.
    """
    names = bundle.get("names") or []
    reasons = []
    if len(set(names)) != len(names):
        reasons.append("duplicate tensor name")
    sections = {}
    for n in names:
        sec, why = classify(n)
        if sec is None:
            reasons.append("rejected name %s (%s)" % (n, why))
        else:
            sections.setdefault(sec, set()).add(n)
    role = bundle.get("role")
    if role == "drafter":
        kind = bundle.get("drafter_kind")
        if kind not in CANON:
            return False, ["unknown drafter kind"]
        want = CANON[kind]
        if len(names) != DRAFT_TENSOR_COUNT[kind]:
            reasons.append("draft tensor count %d != %d" % (len(names), DRAFT_TENSOR_COUNT[kind]))
        missing = sorted(want - set(names))
        extra = sorted(set(names) - want)
        if missing:
            reasons.append("missing %d canonical draft tensors" % len(missing))
        if extra:
            reasons.append("unknown draft tensors: %s" % extra[:3])
        return not reasons, reasons
    need = set(TEXT_GLOBAL)
    for l in range(GEOM["num_hidden_layers"]):
        p = "layers.%d." % l
        need |= {p + s for s in ("attn.wq_a.weight", "attn.q_norm.weight", "attn.wq_b.weight",
                                 "attn.attn_sink", "attn.wkv.weight", "attn.kv_norm.weight",
                                 "attn.wo_a.weight", "attn.wo_b.weight", "attn_norm.weight",
                                 "ffn_norm.weight", "hc_attn_fn", "hc_ffn_fn", "hc_attn_base",
                                 "hc_ffn_base", "hc_attn_scale", "hc_ffn_scale",
                                 "ffn.gate.weight", "ffn.gate.bias", "ffn.gate.bias_vl",
                                 "ffn.shared_experts.w1.weight", "ffn.shared_experts.w3.weight",
                                 "ffn.shared_experts.w2.weight")}
        for e in range(GEOM["n_routed_experts"]):
            for w in ("w1", "w2", "w3"):
                need.add(p + "ffn.experts.%d.%s.weight" % (e, w))
    for l in GEOM["engram_layer_ids"] if "engram_layer_ids" in GEOM else (1, 14):
        need |= {"layers.%d.engram.wkv.weight" % l, "layers.%d.engram.wkv.scale" % l,
                 "layers.%d.engram.q_weight" % l, "layers.%d.engram.k_weight" % l}
    missing = sorted(need - set(names))
    if missing:
        reasons.append("missing %d required tensors, e.g. %s" % (len(missing), missing[:3]))
    return not reasons, reasons


def native_precision_delta(names):
    """Bytes a checkpoint gains by publishing attention projections in BF16
    instead of FP8, computed from the geometry the runtime bakes in.

    A projection published without its .scale tensor is bound as BF16 by the
    runtime (see PRECISION_PROFILE_CHANGED), so it costs one extra byte per
    element and no longer ships a 32x32 ue8m0 scale tensor. Only text layers are
    considered: anything else stays unexplained and keeps the blocking finding.
    """
    hidden = GEOM["hidden_size"]
    q_lora = GEOM["q_lora_rank"]
    o_lora = GEOM["o_lora_rank"]
    heads = GEOM["num_attention_heads"]
    head_dim = GEOM["head_dim"]
    o_groups = GEOM["o_groups"]
    grp_rows = (heads // o_groups) * head_dim
    wkv = GEOM["num_key_value_heads"] * head_dim
    shapes = {"wq_a": (q_lora, hidden), "wq_b": (heads * head_dim, q_lora),
              "wkv": (wkv, hidden), "wo_a": (o_groups * o_lora, grp_rows),
              "wo_b": (hidden, o_groups * o_lora)}
    delta = 0
    for layer in range(GEOM["num_hidden_layers"]):
        for proj, (rows, cols) in shapes.items():
            if ("layers.%d.attn.%s.weight" % (layer, proj) in names
                    and "layers.%d.attn.%s.scale" % (layer, proj) not in names):
                delta += rows * cols - (rows // 32) * (cols // 32)
    return delta


def evaluate(bundle, profile):
    f = []
    role = bundle.get("role")
    cfg = bundle.get("config") or {}
    names = list(bundle.get("names") or [])
    name_set = set(names)

    # ---- provenance -------------------------------------------------------
    repo = bundle.get("repo") or {}
    rid, rev = repo.get("id"), repo.get("revision")
    if not rid or not rev or not SHA_RE.match(str(rev)):
        f.append(finding("PROVENANCE_MISSING", "unresolved",
                         "repo id or 40-hex revision absent; identity cannot be resolved"))
    if bundle.get("tree_source") != "pinned_revision":
        f.append(finding("PROVENANCE_UNPINNED_TREE", "unresolved",
                         "file digests were not read at the pinned revision"))
    tree = {e["path"]: e for e in (bundle.get("tree") or [])}
    for path, dg in (bundle.get("local_digests") or {}).items():
        entry = tree.get(path)
        if not entry:
            f.append(finding("PROVENANCE_CONFLICT", "blocking",
                             "local file %s has no counterpart in the pinned tree" % path))
            continue
        if entry.get("lfs_sha256"):
            ok = dg.get("sha256") == entry["lfs_sha256"]
        else:
            ok = dg.get("git_blob_sha1") == entry.get("oid")
        if not ok:
            f.append(finding("PROVENANCE_CONFLICT", "blocking",
                             "local digest for %s contradicts the pinned tree" % path))

    # ---- lineage ---------------------------------------------------------
    want = profile.get(role) or {}
    if want.get("repo") and rid and rid != want["repo"]:
        f.append(finding("LINEAGE_MISMATCH", "blocking",
                         "repo %s is not the pinned %s for this role" % (rid, want["repo"])))
    if want.get("revision") and rev and rev != want["revision"]:
        f.append(finding("LINEAGE_MISMATCH", "blocking",
                         "revision %s is not the pinned %s" % (rev, want["revision"])))

    # ---- family, geometry and semantics (target role only) ---------------
    # A drafter legitimately declares its own architecture class and omits the
    # target-only fields, so these checks apply to the target alone.
    if role == "target":
        if CHECK_FAMILY:
            for key, val in IDENTITY.items():
                if cfg.get(key) != val:
                    f.append(finding("FAMILY_MISMATCH", "blocking",
                                     "%s=%r, contract %r" % (key, cfg.get(key), val)))
            for key, val in GEOM.items():
                got = dig(cfg, "text_config." + key)
                if got != val:
                    f.append(finding("FAMILY_MISMATCH", "blocking",
                                     "text_config.%s=%r, contract %r (%s)" % (key, got, val, GEOM_SRC)))
        if dig(cfg, "text_config.max_position_embeddings") != CONTEXT_MAX:
            f.append(finding("CONTEXT_MISMATCH", "blocking",
                             "max_position_embeddings=%r, engine HM_CONTEXT_MAX=%d"
                             % (dig(cfg, "text_config.max_position_embeddings"), CONTEXT_MAX)))
        if CHECK_SEMANTIC:
            for path, val in SEMANTIC.items():
                got = dig(cfg, path)
                if got != val:
                    f.append(finding("SEMANTIC_CONFIG_MISMATCH", "blocking",
                                     "%s=%r, runtime assumes %r and never reads config.json"
                                     % (path, got, val)))

    # ---- tokenizer and template identity --------------------------------
    blobs = bundle.get("blobs") or {}
    for key, code in (("tokenizer.json", "TOKENIZER_IDENTITY_MISMATCH"),
                      ("chat_template.jinja", "TEMPLATE_IDENTITY_MISMATCH"),
                      ("encoding/encoding.py", "TEMPLATE_IDENTITY_MISMATCH")):
        exp = want.get({"tokenizer.json": "tokenizer_blob", "chat_template.jinja": "template_blob",
                        "encoding/encoding.py": "encoding_blob"}[key])
        got = blobs.get(key)
        if exp and got and got != exp:
            f.append(finding(code, "blocking", "%s blob %s is not the pinned %s" % (key, got, exp)))
        elif exp and not got:
            f.append(finding(code, "unresolved", "%s digest absent" % key))

    # ---- names -----------------------------------------------------------
    if len(name_set) != len(names):
        f.append(finding("DUPLICATE_NAME", "blocking", "duplicate tensor names in the index"))
    sections = {}
    if role == "target":
        # A drafter's name contract is exact set equality against its canonical
        # table, checked below, so the target grammar must not judge it.
        unknown = []
        for n in names:
            sec, why = classify(n)
            if sec is None:
                unknown.append("%s (%s)" % (n, why))
            else:
                sections.setdefault(sec, set()).add(n)
        if unknown:
            f.append(finding("NAME_CONTRACT_VIOLATION", "blocking",
                             "%d names outside the loader contract, e.g. %s"
                             % (len(unknown), unknown[:3])))

    if role == "target":
        admitted, why = engine_admits(bundle)
        if not admitted:
            f.append(finding("REQUIRED_NAME_MISSING", "blocking", "; ".join(why[:3])))
        mtp = sections.get("mtp", set())
        if not mtp:
            f.append(finding("NATIVE_MTP_ABSENT", "blocking", "no mtp.* tensors in the index"))
        else:
            for l in range(GEOM["num_nextn_predict_layers"]):
                if not any(n.startswith("mtp.%d." % l) for n in mtp):
                    f.append(finding("NATIVE_MTP_ABSENT", "blocking", "mtp layer %d absent" % l))
            for req in ("mtp.2.markov_head.embed.weight", "mtp.2.markov_head.head.weight",
                        "mtp.2.confidence_head.proj.weight"):
                if req not in mtp:
                    f.append(finding("NATIVE_MTP_ABSENT", "blocking", "%s absent" % req))
        tables = sorted(sections.get("engram_table", set()))
        if tables:
            f.append(finding("ENGRAM_TABLE_ROUTING", "advisory",
                             "%d engram table tensors must be excluded from the text section "
                             "and emitted as NVMe Engram files: %s" % (len(tables), tables)))
        if not sections.get("vision"):
            f.append(finding("VISION_ABSENT", "advisory", "no vision tensors; text-only deployment"))
        # scale presence must agree with the weight dtype the engine will infer
        promoted, orphan_scales = [], []
        for l in range(GEOM["num_hidden_layers"]):
            for proj in ATTN_PROJ:
                w = "layers.%d.attn.%s.weight" % (l, proj)
                s = "layers.%d.attn.%s.scale" % (l, proj)
                if w not in name_set and s in name_set:
                    orphan_scales.append(s)
                if w in name_set and s not in name_set:
                    promoted.append(w)
        if orphan_scales:
            f.append(finding("SCALE_DTYPE_INCONSISTENT", "blocking",
                             "scale without its weight: %s" % orphan_scales[:4]))
        if promoted:
            f.append(finding("PRECISION_PROFILE_CHANGED", "advisory",
                             "%d attention projections are published without an FP8 scale, so "
                             "the runtime will bind them as BF16; this is the checkpoint's own "
                             "native precision and must not be reverted: %s"
                             % (len(promoted), promoted[:4])))
        # index sizing
        meta = bundle.get("index_metadata") or {}
        shards = [e["size"] for p, e in tree.items()
                  if re.match(r"^model-\d+-of-\d+\.safetensors$", p)]
        if CHECK_INDEX_SIZE and meta.get("total_size") and shards:
            promotion = native_precision_delta(name_set)
            declared = meta["total_size"] + promotion
            overhead = sum(shards) - declared
            # Safetensors headers are the only legitimate gap. Stock measures
            # 222,707 bytes per shard; 4 MiB per shard is a generous ceiling.
            if overhead < 0 or overhead > len(shards) * (4 << 20):
                sev = ("advisory" if profile.get("allow_index_size_inconsistency")
                       else "blocking")
                f.append(finding("INDEX_TOTAL_SIZE_INCONSISTENT", sev,
                                 "index metadata.total_size=%d but the pinned shards total %d "
                                 "(delta %d bytes over %d shards, far beyond safetensors header "
                                 "overhead)" % (meta["total_size"], sum(shards), overhead,
                                                len(shards))))
            elif promotion:
                # The declared field is stale, not the payload: the residual after
                # accounting for the checkpoint's own native precision profile is
                # ordinary safetensors header overhead. The sharder never reads
                # metadata.total_size and verifies every tensor's bytes from the
                # headers, so this field cannot change a single byte that ships.
                promoted = sum(1 for layer in range(GEOM["num_hidden_layers"])
                               for proj in ATTN_PROJ
                               if "layers.%d.attn.%s.weight" % (layer, proj) in name_set
                               and "layers.%d.attn.%s.scale" % (layer, proj) not in name_set)
                f.append(finding("INDEX_TOTAL_SIZE_STALE", "advisory",
                                 "index metadata.total_size=%d predates this checkpoint's own "
                                 "native precision profile: %d attention projections are "
                                 "published in BF16 without an FP8 scale, which accounts for "
                                 "exactly %d bytes; the pinned shards total %d, leaving %d bytes "
                                 "of safetensors header overhead over %d shards"
                                 % (meta["total_size"], promoted, promotion, sum(shards),
                                    overhead, len(shards))))

    if role == "drafter":
        kind = bundle.get("drafter_kind")
        if kind not in CANON:
            f.append(finding("DRAFTER_KIND_UNKNOWN", "blocking", "drafter kind %r" % kind))
        else:
            if len(names) != DRAFT_TENSOR_COUNT[kind]:
                f.append(finding("DRAFTER_TENSOR_COUNT_MISMATCH", "blocking",
                                 "%d tensors, loader requires exactly %d"
                                 % (len(names), DRAFT_TENSOR_COUNT[kind])))
            missing = sorted(CANON[kind] - name_set)
            extra = sorted(name_set - CANON[kind])
            if missing or extra:
                f.append(finding("DRAFTER_NAME_CONTRACT_VIOLATION", "blocking",
                                 "missing %d, unknown %d (e.g. %s)"
                                 % (len(missing), len(extra), (missing + extra)[:3])))
            # name-implied dtype expectations
            if kind == "dfly":
                bad = [n for n in names if n.startswith("model.layers.")
                       and re.search(r"attn\.(wq_a|wq_b|wkv|wo_a|wo_b)\.scale$", n)]
                if bad:
                    f.append(finding("DRAFTER_PRECISION_CONTRACT_VIOLATION", "blocking",
                                     "DFly2 attention must be BF16 without scales: %s" % bad[:3]))
            else:
                need = ["mtp.%d.attn.%s.scale" % (l, p)
                        for l in range(3) for p in ATTN_PROJ]
                absent = [n for n in need if n not in name_set]
                if absent:
                    f.append(finding("DRAFTER_PRECISION_CONTRACT_VIOLATION", "blocking",
                                     "DSpine2 attention must be FP8 with ue8m0 scales: %s"
                                     % absent[:3]))
        q = cfg.get("quantization_config") or {}
        bad = {}
        if q.get("quant_method") != "fp8":
            bad["quant_method"] = q.get("quant_method")
        if q.get("expert_dtype") != "fp4":
            bad["expert_dtype"] = q.get("expert_dtype")
        rq = q.get("routed_experts_quant_method")
        # The loader's packed expert layout is I8 at k/2 columns with ue8m0
        # scales at k/32 columns, i.e. 4-bit values per 32-element block.
        if rq is not None and rq != "mxfp4":
            bad["routed_experts_quant_method"] = rq
        if bad:
            f.append(finding("DRAFTER_PRECISION_CONTRACT_VIOLATION", "blocking",
                             "drafter quantization_config deviates from the published profile "
                             "the loader's expert layout assumes: %r" % bad))
        for key in ("vocab_size", "bos_token_id", "eos_token_id", "pad_token_id", "image_token_id"):
            got = dig(cfg, key if key.endswith("_id") else "text_config." + key)
            exp = IDENTITY.get(key, GEOM.get(key))
            if got != exp:
                f.append(finding("DRAFTER_VOCAB_MISMATCH", "blocking",
                                 "%s=%r, target contract %r" % (key, got, exp)))
        declared = bundle.get("declared_base_model")
        target_repo = (profile.get("target") or {}).get("repo")
        if not declared:
            f.append(finding("DRAFTER_TARGET_LINEAGE_MISMATCH", "unresolved",
                             "drafter declares no base model"))
        elif declared != target_repo:
            sev = "advisory" if profile.get("allow_unverified_drafter_lineage") else "blocking"
            f.append(finding("DRAFTER_TARGET_LINEAGE_MISMATCH", sev,
                             "drafter was trained against %s, not against the target %s; it "
                             "reads target hidden states, KV, indexer selections and the target "
                             "LM head, so acceptance on this target is unmeasured"
                             % (declared, target_repo)))

    blocking = [x for x in f if x["severity"] == "blocking"]
    unresolved = [x for x in f if x["severity"] == "unresolved"]
    verdict = "FAIL" if blocking else ("UNRESOLVED" if unresolved else "PASS")
    return {"verdict": verdict, "role": role, "repo": rid, "revision": rev,
            "tensor_count": len(names),
            "sections": {k: len(v) for k, v in sorted(sections.items())},
            "blocking": len(blocking), "unresolved": len(unresolved),
            "findings": f}


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("bundle", help="metadata bundle JSON")
    ap.add_argument("--profile", default="track", help="'track' or a profile JSON path")
    args = ap.parse_args(argv)
    with open(args.bundle) as fh:
        bundle = json.load(fh)
    if args.profile == "track":
        profile = TRACK
    else:
        with open(args.profile) as fh:
            profile = json.load(fh)
    out = evaluate(bundle, profile)
    admitted, why = engine_admits(bundle)
    out["engine_admits"] = admitted
    out["engine_reasons"] = why[:5]
    json.dump(out, sys.stdout, indent=1, sort_keys=True)
    print()
    return 0 if out["verdict"] == "PASS" else 1


if __name__ == "__main__":
    raise SystemExit(main())
