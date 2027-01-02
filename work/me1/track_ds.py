"""Track A — DeepSeek stock (and its two drafters) coverage against the v8 loader.

The v8 runtime does not read safetensors: it reads a per-rank HMIDX binary plus
a JSON manifest.  This module extracts the closed name grammar from the
assigned source (review/reference-v8/kernels/runtime/src/loader.cpp) and
classifies the published checkpoint names against it.
"""
from __future__ import annotations

import json
import os
import re

from srcrules import Source

# --------------------------------------------------------------- containers
HMIDX_MAGIC = "HMID"
HMIDX_HEADER_BYTES = 128
HMIDX_SECTION_BYTES = 64
HMIDX_TENSOR_BYTES = 152
HMIDX_SECTIONS = ["text", "mtp", "vision", "dfly", "dspine2"]
STORAGE_CODES = ["raw", "ue8m0_2bit", "zipserv3b_bf16", "mode_a_attn"]
AXIS_CODES = ["full", "row", "col", "flat"]

LAYER_RE = re.compile(r"^(layers|mtp)\.(\d+)\.(.+)$")
EXPERT_RE = re.compile(r"^ffn\.experts\.(\d+)\.(.+)$")
VISION_RE = re.compile(r"^vision\.blocks\.(\d+)\.(.+)$")


def load_index(path):
    with open(path, "r", encoding="utf-8") as fh:
        d = json.load(fh)
    wm = d["weight_map"]
    files = {}
    for name, f in wm.items():
        files.setdefault(f, []).append(name)
    return {"path": path, "names": list(wm), "weight_map": wm, "files": files,
            "total_size": d.get("metadata", {}).get("total_size")}


# ------------------------------------------------------------------ grammar
def extract_grammar(loader_path):
    s = Source(loader_path)
    lo, hi = s.region("static bool resolve_layout(", "t.axis = axis;")
    full = s.literals(r'name == "([^"]+)"', lo, hi)
    is_lit = s.literals(r'\bis\("([^"]+)"\)', lo, hi)
    sub_lit = s.literals(r'sub == "([^"]+)"', lo, hi)
    vis_lit = s.literals(r'name\.find\("([^"]+)"\)', lo, hi)
    prefix_lines = [i + 1 for i in range(lo, hi) if 'rfind("layers."' in s.lines[i]
                    or 'rfind("mtp."' in s.lines[i] or 'rfind("ffn.experts."' in s.lines[i]]
    return {
        "source": loader_path,
        "region": [lo + 1, hi],
        "full_names": sorted({v for _, v in full}),
        "is_literals": sorted({v for _, v in is_lit}),
        "expert_sub_literals": sorted({v for _, v in sub_lit}),
        "vision_literals": sorted({v for _, v in vis_lit}),
        "prefix_rule_lines": prefix_lines,
        "citations": {
            "full": ["%s:%d" % (loader_path, n) for n, _ in full[:3]],
            "is": ["%s:%d" % (loader_path, n) for n, _ in is_lit[:3]],
            "sub": ["%s:%d" % (loader_path, n) for n, _ in sub_lit[:3]],
            "vision": ["%s:%d" % (loader_path, n) for n, _ in vis_lit[:3]],
        },
        "unknown_name_rule": s.cite("return false;", 4),
    }


def extract_binder(loader_path):
    s = Source(loader_path)
    full = s.literals(r'(?:get|opt)\("([^"]+)"\)')
    suf = s.literals(r'(?:get|opt)\([A-Za-z_][A-Za-z_0-9]* \+ "([^"]+)"\)')
    return {"full": sorted({v for _, v in full}), "suffix": sorted({v for _, v in suf}),
            "citations": ["%s:%d" % (loader_path, n) for n, _ in (full[:2] + suf[:2])]}


def classify(name, grammar):
    """Return (status, detail).  Status is one of bindable / unbound."""
    if name in grammar["full_names"]:
        return "bindable", "full name"
    vm = VISION_RE.match(name)
    if vm and any(lit in name for lit in grammar["vision_literals"]):
        return "bindable", "vision block"
    m = LAYER_RE.match(name)
    if not m:
        return "unbound", "no layers./mtp. prefix and not a full name"
    _, _, rest = m.groups()
    if rest in grammar["is_literals"]:
        return "bindable", "layer tensor"
    em = EXPERT_RE.match(rest)
    if em and em.group(2) in grammar["expert_sub_literals"]:
        return "bindable", "routed expert"
    return "unbound", "rest %r is not in the resolve_layout grammar" % rest


def layer_index(name):
    m = LAYER_RE.match(name)
    if not m:
        return None
    return m.group(1), int(m.group(2))


def binder_referenced(name, binder):
    """True when build_model_table fetches this name (loader.cpp:1737-1930).

    The binder builds routed-expert names with a computed expert index, so the
    ffn.experts.<n>.<sub> shape is matched against the same suffix literals.
    """
    if name in binder["full"]:
        return True
    m = LAYER_RE.match(name)
    if m:
        rest = m.group(3)
        if rest in binder["suffix"]:
            return True
        em = EXPERT_RE.match(rest)
        if em and em.group(2) in binder["suffix"]:
            return True
    vm = VISION_RE.match(name)
    if vm and vm.group(2) in binder["suffix"]:
        return True
    return False


# ------------------------------------------------------- expected name sets
def dfly_expected(k_mtp_experts=128, layers=3):
    """Names required by dfly_table (loader.cpp:77-186).  Keys carry the
    "model." prefix the table adds."""
    out = set()
    out |= {"model.final_norm.weight", "model.mtp_fusion.enorm.weight",
            "model.mtp_fusion.hnorm.weight", "model.mtp_fusion.gate",
            "model.mtp_fusion.eh_proj.weight"}
    hc = "model.hidden_correction."
    out |= {hc + "hidden_norm.weight", hc + "embed_norm.weight", hc + "gate_proj.weight",
            hc + "up_proj.weight", hc + "down_proj.weight"}
    hca = hc + "attention."
    out |= {hca + n for n in ("q_in.weight", "kv_in.weight", "q_norm.weight", "kv_norm.weight",
                              "wq_b.weight", "attn_sink", "wo_a.weight", "wo_b.weight",
                              "block_gate.weight", "block_sink", "block_rel_bias",
                              "block_gate_bias")}
    for l in range(layers):
        p = "model.layers.%d." % l
        out |= {p + "attn." + n for n in ("wq_a.weight", "wkv.weight", "q_norm.weight",
                                          "kv_norm.weight", "wq_b.weight", "attn_sink",
                                          "wo_a.weight", "wo_b.weight")}
        out |= {p + "attn_norm.weight", p + "ffn_norm.weight",
                p + "hc_attn_fn", p + "hc_ffn_fn", p + "hc_attn_base", p + "hc_ffn_base",
                p + "hc_attn_scale", p + "hc_ffn_scale",
                p + "ffn.gate.weight", p + "ffn.gate.bias", p + "ffn.gate.bias_vl",
                p + "ffn.shared_experts.w1.weight", p + "ffn.shared_experts.w3.weight",
                p + "ffn.shared_experts.w2.weight"}
        for e in range(k_mtp_experts):
            ep = p + "ffn.experts.%d." % e
            for proj in ("w1", "w3", "w2"):
                out.add(ep + proj + ".weight")
                out.add(ep + proj + ".scale")
    return out


def dspine2_expected(k_mtp_experts=128, layers=3, aux_layers=4, block=8):
    """Names required by dspine2_table (loader.cpp:220-390).  No prefix."""
    out = set()
    for i in range(aux_layers):
        out.add("aux_hidden_fusion.aux_norms.%d.weight" % i)
    out |= {"aux_hidden_fusion.l40_norm.weight", "aux_hidden_fusion.down.weight",
            "aux_hidden_fusion.gate.weight", "aux_hidden_fusion.gate.bias",
            "aux_hidden_fusion.up.weight"}
    sb = "selected_prefix_bridge."
    out |= {sb + "core_ids", sb + "fp32_controls.raw_inv_temp",
            sb + "fp32_controls.read_res_scales", sb + "fp32_controls.write_scales",
            sb + "fp32_controls.tail_scales", sb + "fp32_controls.rec_gate_biases"}
    for h in range(2):
        out |= {sb + "emb_norms.%d.weight" % h, sb + "read_norms.%d.weight" % h,
                sb + "state_norms.%d.weight" % h, sb + "read_down.%d.weight" % h,
                sb + "read_gate.%d.weight" % h, sb + "read_up.%d.weight" % h,
                sb + "write_projs.%d.weight" % h}
    out |= {sb + "spine_pfx_q.weight", sb + "spine_pfx_k.weight", sb + "spine_pfx_v.weight",
            sb + "tail_h_norm.weight", sb + "tail_embed_norm.weight",
            sb + "tail_gate_proj.weight", sb + "tail_up_proj.weight",
            sb + "tail_down_proj.weight"}
    for l in range(layers):
        p = "mtp.%d." % l
        out |= {p + "attn." + n for n in (
            "wq_a.weight", "wq_a.scale", "wkv.weight", "wkv.scale", "q_norm.weight",
            "kv_norm.weight", "wq_b.weight", "wq_b.scale", "attn_sink", "wo_a.weight",
            "wo_a.scale", "wo_b.weight", "wo_b.scale", "swa_in_norm.weight",
            "swa_wkv.weight", "swa_kv_norm.weight", "swa_gate")}
        out |= {p + "attn_norm.weight", p + "ffn_norm.weight",
                p + "hc_attn_fn", p + "hc_ffn_fn", p + "hc_attn_base", p + "hc_ffn_base",
                p + "hc_attn_scale", p + "hc_ffn_scale",
                p + "ffn.gate.weight", p + "ffn.gate.bias"}
        for proj in ("w1", "w3", "w2"):
            out.add(p + "ffn.shared_experts." + proj + ".weight")
            out.add(p + "ffn.shared_experts." + proj + ".scale")
        for e in range(k_mtp_experts):
            ep = p + "ffn.experts.%d." % e
            for proj in ("w1", "w3", "w2"):
                out.add(ep + proj + ".weight")
                out.add(ep + proj + ".scale")
        if l == 0:
            out |= {p + "mtp_fusion.enorm.weight", p + "mtp_fusion.hnorm.weight",
                    p + "mtp_fusion.gate", p + "mtp_fusion.eh_proj.weight",
                    p + "slot_conv.slot_embed", p + "ctx_slot_init.enorm.weight",
                    p + "ctx_slot_init.hnorm.weight", p + "ctx_slot_init.down.weight"}
            for j in range(block - 1):
                out.add(p + "ctx_slot_init.up.%d.weight" % j)
        if l == 2:
            out.add(p + "norm.weight")
    return out


# --------------------------------------------------------------- constants
GEOMETRY_MAP = [
    ("kHidden", "hidden_size"),
    ("kVocab", "vocab_size"),
    ("kLayers", "num_hidden_layers"),
    ("kHeads", "num_attention_heads"),
    ("kHeadDim", "head_dim"),
    ("kQLora", "q_lora_rank"),
    ("kOLora", "o_lora_rank"),
    ("kOGroups", "o_groups"),
    ("kMoeInter", "moe_intermediate_size"),
    ("kExperts", "n_routed_experts"),
    ("kHcMult", "hc_mult"),
    ("kIndexHeads", "index_n_heads"),
    ("kIndexDim", "index_head_dim"),
    ("kIndexTopK", "index_topk"),
    ("kTopK", "num_experts_per_tok"),
    ("kWindow", "sliding_window"),
    ("kMtpLayers", "num_nextn_predict_layers"),
    ("kMtpExperts", "dspark_n_routed_experts"),
    ("kMtpTopK", "dspark_num_experts_per_tok"),
]

DSPINE2_MAP = [
    ("kDspine2Block", "block_size"),
    ("kDspine2AuxRank", "aux_fusion_rank"),
    ("kDspine2CtxRank", "ctx_slot_rank"),
    ("kDspine2CoreK", "qsp_core_k"),
    ("kDspine2TransRank", "qsp_translator_rank"),
    ("kDspine2SpineDim", "qsp_spine_dim"),
    ("kDspine2SpineHeads", "qsp_spine_heads"),
    ("kDspine2TailInter", "tail_intermediate_size"),
    ("kDspine2SparseTopK", "sparse_topk"),
    ("kDspine2Pass1TopK", "pass1_topk_cand"),
]

DFLY_MAP = [
    ("kDflyRows", "block_size"),
    ("kDflySlots", "attentive_correction.max_block_slots"),
]


def dig(cfg, path):
    node = cfg
    for p in path.split("."):
        if isinstance(node, dict) and p in node:
            node = node[p]
        else:
            return None
    return node


def check_constants(src, cfg, table, cfg_root="text_config"):
    rows = []
    for const, field in table:
        val, line = src.const_int(const)
        want = dig(cfg, field) if cfg_root is None else dig(cfg.get(cfg_root, {}), field)
        rows.append({"constant": const, "source_value": val, "source_line": line,
                     "config_field": field, "config_value": want,
                     "verdict": "PASS" if (val is not None and want == val) else "FAIL"})
    return rows
