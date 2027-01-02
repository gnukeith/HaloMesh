#!/usr/bin/env python3
"""Extract exact function/block text from pinned y10 base/candidate dspine2.cpp."""
import pathlib, re, sys

Y10 = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y10")
OUT = pathlib.Path(__file__).resolve().parent / "gen"
OUT.mkdir(exist_ok=True)

def find_block(src, needle, open_ch="{", close_ch="}"):
    i = src.index(needle)
    # start at first open after needle
    j = src.index(open_ch, i + len(needle) - 1)
    depth = 0
    k = j
    state = "code"
    while k < len(src):
        c = src[k]
        n = src[k + 1] if k + 1 < len(src) else ""
        if state == "code":
            if c == "/" and n == "/":
                state = "line"; k += 2; continue
            if c == "/" and n == "*":
                state = "block"; k += 2; continue
            if c == '"':
                state = "str"
            elif c == "'":
                state = "chr"
            elif c == open_ch:
                depth += 1
            elif c == close_ch:
                depth -= 1
                if depth == 0:
                    return src[i:k + 1]
        elif state == "line":
            if c == "\n": state = "code"
        elif state == "block":
            if c == "*" and n == "/": state = "code"; k += 2; continue
        elif state == "str":
            if c == "\\": k += 2; continue
            if c == '"': state = "code"
        elif state == "chr":
            if c == "\\": k += 2; continue
            if c == "'": state = "code"
        k += 1
    raise RuntimeError("unclosed " + needle)

def func(src, signature_head, name=None, newname=None):
    i = src.index(signature_head)
    # include return type prefix up to '{'
    j = src.index("{", i)
    depth, k = 0, j
    state = "code"
    while k < len(src):
        c = src[k]; n = src[k+1] if k+1 < len(src) else ""
        if state == "code":
            if c == "/" and n == "/": state="line"; k+=2; continue
            if c == "/" and n == "*": state="block"; k+=2; continue
            if c == '"': state="str"
            elif c == "'": state="chr"
            elif c == "{": depth += 1
            elif c == "}":
                depth -= 1
                if depth == 0:
                    body = src[i:k+1]
                    if newname:
                        body = body.replace(name, newname, 1)
                    return body
        elif state == "line":
            if c == "\n": state="code"
        elif state == "block":
            if c == "*" and n == "/": state="code"; k+=2; continue
        elif state == "str":
            if c == "\\": k+=2; continue
            if c == '"': state="code"
        elif state == "chr":
            if c == "\\": k+=2; continue
            if c == "'": state="code"
        k += 1
    raise RuntimeError("unclosed fn " + signature_head)

cand = (Y10 / "candidate/runtime/src/dspine2.cpp").read_text()
base = (Y10 / "base/runtime/src/dspine2.cpp").read_text()

parts = []
parts.append("// auto-extracted exact text from pinned y10 candidate/base dspine2.cpp\n")
parts.append(func(cand, "uint64_t dspine2_mix64("))
parts.append("\n")
parts.append(func(cand, "hm_engine_status_t dspine2_allgather_topk("))
parts.append("\n")
parts.append(func(cand, "hm_engine_status_t dspine2_select_token("))
parts.append("\n")
parts.append(func(cand, "hm_engine_status_t dspine2_pass1_prefix_lengths("))
parts.append("\n")
parts.append(func(cand, "void dspine2_update_greedy_active("))
parts.append("\n")
parts.append(func(cand, "void dspine2_merge_topk("))
parts.append("\n")
# base reference merge/allgather renamed
parts.append(func(base, "void dspine2_merge_topk(", "dspine2_merge_topk", "ref_dspine2_merge_topk"))
parts.append("\n")
bg = func(base, "hm_engine_status_t dspine2_allgather_topk(", "dspine2_allgather_topk",
          "ref_dspine2_allgather_topk")
bg = bg.replace("dspine2_merge_topk(", "ref_dspine2_merge_topk(")
parts.append(bg)
parts.append("\n")
# candidate staging block exact (from `const bool live_trim` through closing brace of sync guard)
s0 = cand.index("    const bool live_trim = max_count")
s1 = cand.index("    // Overlap independent tail_h_norm", s0)
stage_block = cand[s0:s1].rstrip() + "\n"
parts.append("struct StageInfo { bool live_trim; uint32_t live_rows; size_t live_n; bool ok; };\n")
parts.append("static int stage_cand_exact(Engine &e, uint32_t bs, uint32_t max_count,\n"
             "                          uint32_t rows, uint32_t k_cand, StageInfo &out) {\n"
             "    const size_t p1_n = size_t(rows) * k_cand;\n"
             "    auto stream = static_cast<hipStream_t>(nullptr);\n"
             + stage_block +
             "    out = {live_trim, live_rows, live_n, true};\n    return HM_ENGINE_OK;\n}\n\n")
# candidate tail-packing block exact lines 1971..1991
t0 = cand.index("    for (uint32_t j = 1u; j < eff_max_count; ++j) {")
t1 = cand.index("    if (compact_cand) {", t0)
tail_block = cand[t0:t1]
parts.append("struct TailPackOut { std::array<uint32_t, kDspine2Block> off{}, cnt{}; "
             "std::array<bool, kDspine2Block> invalid{}; uint32_t total = 0; };\n")
parts.append("static TailPackOut pack_tail_exact(Engine &e, uint32_t bs, uint32_t eff_max_count,\n"
             "                                  const uint8_t *target_k, bool compact_cand) {\n"
             "    const uint32_t k_cand = kDspine2Pass1TopK;\n"
             "    std::array<uint32_t, kDspine2Block> step_compact_off{}, step_compact_cnt{};\n"
             "    std::array<bool, kDspine2Block> step_has_invalid{};\n"
             "    uint32_t compact_total = 0;\n"
             + tail_block +
             "    return {step_compact_off, step_compact_cnt, step_has_invalid, compact_total};\n}\n")

(OUT / "dspine2_extract.inc").write_text("".join(parts))

# mutant prefix (loop all 8 instead of max_k)
pref = func(cand, "hm_engine_status_t dspine2_pass1_prefix_lengths(")
assert "for (uint32_t j = 0; j < max_k; ++j) {" in pref
pref_mut = pref.replace("dspine2_pass1_prefix_lengths", "mut_prefix_to_8", 1)
pref_mut = pref_mut.replace("for (uint32_t j = 0; j < max_k; ++j) {",
                            "for (uint32_t j = 0; j < kDspine2Block; ++j) {", 1)
(OUT / "mut_prefix.inc").write_text(pref_mut + "\n")

# mutant merge drop-last
mrg = func(cand, "void dspine2_merge_topk(")
assert "for (uint32_t r = 0; r < rows; ++r) {" in mrg
mrg_mut = mrg.replace("dspine2_merge_topk", "mut_merge_drop_last", 1)
mrg_mut = mrg_mut.replace("for (uint32_t r = 0; r < rows; ++r) {",
                          "for (uint32_t r = 0; r + 1u < rows; ++r) {", 1)
(OUT / "mut_merge.inc").write_text(mrg_mut + "\n")

print("extracted", {p.name: p.stat().st_size for p in sorted(OUT.glob('*.inc'))})
