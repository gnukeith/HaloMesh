#!/usr/bin/env python3
"""D294: bind composed F20+D263+D278+D266 candidate and extract exact slices."""
import hashlib, json, pathlib, re

ROOT = pathlib.Path(__file__).resolve().parent
W = ROOT.parent
OUT = W / "out"
CYC = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
F20 = CYC / "pinned" / "f20"
CAND = W / "base" / "candidate"
V1 = CYC / "compare-v1"
V = CYC.parent / "reference-v8" / "kernels"
EXPECTED = "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a"

def sha_bytes(b): return hashlib.sha256(b).hexdigest()
def sha_file(p): return sha_bytes(pathlib.Path(p).read_bytes())

def find_anchor(lines, needle, start=0):
    hits = [i for i in range(start, len(lines)) if needle in lines[i]]
    if len(hits) != 1: raise SystemExit(f"anchor {needle!r} hits={len(hits)}")
    return hits[0]

def scan_braces(text, open_index):
    depth, i, n = 0, open_index, len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i); i = n if j < 0 else j + 1; continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            if j < 0: raise SystemExit("unterminated comment")
            i = j + 2; continue
        if c in "\"'":
            q = c; i += 1
            while i < n:
                if text[i] == "\\": i += 2; continue
                if text[i] == q: i += 1; break
                i += 1
            continue
        if c == "{": depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0: return i + 1
        i += 1
    raise SystemExit("unmatched brace")

def extract_braced(path, anchor, include_else=False):
    p = pathlib.Path(path); text = p.read_text(); lines = text.splitlines(keepends=True)
    li = find_anchor(lines, anchor)
    off = sum(len(x) for x in lines[:li])
    oi = text.find("{", off + lines[li].find(anchor))
    if oi < 0: raise SystemExit(f"no brace {anchor!r}")
    end = scan_braces(text, oi)
    if not include_else:
        m = re.match(r"\s*;", text[end:])
        if m: end += m.end()
    if include_else:
        tail = text[end:]; m = re.match(r"\s*else\s*\{", tail)
        if m:
            eo = end + tail.find("{"); end = scan_braces(text, eo)
    slice_text = text[off:end]
    return {"path": str(p.relative_to(W)), "anchor": anchor,
            "start_line": li + 1, "end_line": text.count("\n", 0, end) + 1,
            "sha256_source": sha_file(p), "sha256_slice": sha_bytes(slice_text.encode()),
            "text": slice_text}

def extract_lines(path, anchor, stop_strip="};"):
    p = pathlib.Path(path); text = p.read_text(); lines = text.splitlines(keepends=True)
    li = find_anchor(lines, anchor); end = li
    while end < len(lines) and lines[end].strip() != stop_strip: end += 1
    if end >= len(lines): raise SystemExit(f"no stop after {anchor!r}")
    slice_text = "".join(lines[li:end + 1])
    return {"path": str(p.relative_to(W)), "anchor": anchor, "start_line": li + 1,
            "end_line": end + 1, "sha256_source": sha_file(p),
            "sha256_slice": sha_bytes(slice_text.encode()), "text": slice_text}

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = F20 / "manifest.sha256"
    got = sha_file(manifest)
    if got != EXPECTED: raise SystemExit(f"f20 manifest hash mismatch {got}")
    types_src = CAND / "runtime/src/runtime_internal.hpp"
    funcs_src = CAND / "runtime/src/forward.cpp"
    spec_src = CAND / "runtime/src/spec.cpp"
    coll_src = CAND / "runtime/src/collectives.cpp"
    prefix_src = CAND / "runtime/src/prefix.cpp"
    math_src = CAND / "runtime/src/math.cpp"
    types = [
        extract_braced(types_src, "struct TokenHistory {"),
        extract_braced(types_src, "struct SampleParams {"),
        extract_braced(types_src, "struct PrefixScope {"),
        extract_braced(types_src, "struct PrefixKey {"),
        extract_braced(types_src, "struct PrefixRequest {"),
        extract_braced(types_src, "struct PrefixCheckpoint {"),
        extract_braced(types_src, "struct RowPlan {"),
        extract_braced(types_src, "struct SlotMeta {"),
        extract_braced(types_src, "struct StepPlan {"),
        extract_braced(types_src, "struct HeadRows {"),
        extract_braced(types_src, "struct Run {"),
        extract_braced(types_src, "struct Fabric {"),
        extract_braced(types_src, "struct TokenSink {"),
        extract_braced(types_src, "struct Rng {"),
    ]
    funcs = [
        extract_braced(spec_src, "static inline uint64_t mix64(uint64_t x)"),
        extract_braced(spec_src, "bool spec_greedy(const SampleParams &sp)"),
        extract_braced(prefix_src, "bool PrefixRequest::valid() const"),
        extract_braced(prefix_src, "bool chain_page(PrefixDigest &digest"),
        extract_braced(prefix_src, "uint32_t reserve_prefix(Engine &e, const SeqState &s)"),
        extract_braced(prefix_src, "void pin_prefix(Engine &e, const SeqState &s, uint32_t id)"),
        extract_braced(spec_src, "void TokenHistory::grow(uint32_t slot, bool index)"),
        extract_braced(spec_src, "void TokenHistory::append(uint32_t token, bool index,"),
        extract_braced(math_src, "void split32_extents(int dim, int out[3])"),
        extract_braced(coll_src, "hm_engine_status_t inline_pick_batch(Engine &e,"),
        extract_braced(funcs_src, "void TokenSink::emit(SeqState &s, unsigned slot, uint32_t token)"),
        extract_braced(funcs_src, "static dec_cap::DecisionRecord build_decision(Engine &e,"),
        extract_braced(funcs_src, "hm_engine_status_t greedy_verify_picks(Engine &e,"),
        extract_braced(spec_src, "SpecVerifyMode spec_verify_mode("),
        extract_braced(types_src, "template<class Sample>"),
        extract_braced(math_src, "uint64_t Rng::next()"),
        extract_braced(math_src, "double Rng::uniform01()"),
        extract_braced(math_src, "uint32_t sample_distribution(const std::vector<double> &probs, Rng &rng)"),
        extract_braced(prefix_src, "void share_prefix(Engine &e, SeqState &s, uint32_t id)"),
        extract_braced(prefix_src, "hm_engine_status_t restore_prefix(Engine &e, SeqState &s, const SlotMeta &slot)"),
    ]
    fwd_mix = extract_braced(funcs_src, "static uint64_t mix64(uint64_t x)")
    fwd_filt = extract_braced(funcs_src, "Rng filtered_rng(uint64_t seed, uint64_t step, uint32_t sequence, uint32_t position)")
    fwd_mix["text"] = fwd_mix["text"].replace("static uint64_t mix64(", "static uint64_t fwd_mix64(")
    fwd_filt["text"] = fwd_filt["text"].replace("mix64(", "fwd_mix64(")
    fwd_rng_text = fwd_mix["text"] + "\n" + fwd_filt["text"]
    prepare = extract_braced(funcs_src, "hm_engine_status_t prepare(unsigned *picks, bool exchange)")
    note_decision = extract_lines(funcs_src, "auto note_decision = [&](SeqState &s, unsigned slot_i, uint32_t row, uint32_t tok,")
    dec_trace = extract_braced(funcs_src, "auto dec_trace = [&](uint32_t row, uint32_t tok, uint32_t i)")
    spec_emit = extract_braced(funcs_src, "if (!prefill && spec_telem_on) {", include_else=True)
    spec_emit["text"] = dec_trace["text"] + "\n" + spec_emit["text"]

    plain_text = funcs_src.read_text(); plain_lines = plain_text.splitlines(keepends=True)
    guard = find_anchor(plain_lines, "if (!(plan.rows[r].flags & 2u)) continue;")
    start = guard
    while start >= 0 and "for (uint32_t r = 0; r < rows; ++r) {" not in plain_lines[start]: start -= 1
    if start < 0: raise SystemExit("plain loop header not found")
    offset = sum(len(x) for x in plain_lines[:start]); open_at = plain_text.find("{", offset)
    end = scan_braces(plain_text, open_at)
    plain_loop = {"path": str(funcs_src.relative_to(W)), "anchor": "plain loop",
                  "start_line": start + 1, "end_line": plain_text.count("\n", 0, end) + 1,
                  "sha256_source": sha_file(funcs_src),
                  "sha256_slice": sha_bytes(plain_text[offset:end].encode()),
                  "text": plain_text[offset:end]}
    assign_hit = find_anchor(plain_lines, "e.dec_picks.assign(size_t(rows), dec_cap::PickTrace{});")
    if_hit = assign_hit
    while if_hit >= 0 and "if (dec_capture_on) {" not in plain_lines[if_hit]: if_hit -= 1
    if if_hit < 0: raise SystemExit("dec_picks init if not found")
    offset = sum(len(x) for x in plain_lines[:if_hit]); open_at = plain_text.find("{", offset)
    end = scan_braces(plain_text, open_at)
    init_dec = {"path": str(funcs_src.relative_to(W)), "anchor": "init_dec",
                "start_line": if_hit + 1, "end_line": plain_text.count("\n", 0, end) + 1,
                "sha256_source": sha_file(funcs_src),
                "sha256_slice": sha_bytes(plain_text[offset:end].encode()),
                "text": plain_text[offset:end]}

    (OUT / "extracted_types.inc").write_text("\n\n".join(x["text"].rstrip() for x in types) + "\n")
    (OUT / "extracted_funcs.inc").write_text("\n\n".join(x["text"].rstrip() for x in funcs) + "\n" + fwd_rng_text)
    (OUT / "extracted_prepare.inc").write_text(prepare["text"])
    (OUT / "extracted_note_decision.inc").write_text(note_decision["text"])
    (OUT / "extracted_spec_emit.inc").write_text(spec_emit["text"])
    (OUT / "extracted_plain_loop.inc").write_text(plain_loop["text"])
    (OUT / "extracted_init_dec_picks.inc").write_text(init_dec["text"])

    binding = {
        "f20_manifest_sha256": got,
        "candidate_files": {str(p.relative_to(W)): sha_file(p) for p in [
            types_src, funcs_src, spec_src, coll_src, prefix_src, math_src,
            CAND / "runtime/src/decision_capture.hpp", CAND / "runtime/src/spec_telemetry.hpp",
            CAND / "include/halomesh_engine.h", CAND / "include/halomesh_kernels.h",
            CAND / "transport/include/halomesh_transport.h"]},
        "patch_inputs": {str(p.relative_to(W)): sha_file(p) for p in sorted((W / "patch").glob("*"))},
        "d272_adapter": sha_file(W / "src/rank_evidence_adapter.hpp"),
        "d289_header": sha_file(W / "src/logit_compare.hpp"),
        "types": types, "funcs": funcs, "prepare": prepare, "note_decision": note_decision,
        "spec_emit": spec_emit, "plain_loop": plain_loop, "init_dec": init_dec,
    }
    (OUT / "extracted_binding.json").write_text(json.dumps(binding, indent=1) + "\n")
    inputs = [
        V1 / "d263/REPORT.md", V1 / "d263/src/verify.py", V1 / "d263/src/controls.cpp",
        V1 / "d266/REPORT.md", V1 / "d266/harness.cpp", V1 / "d266/verify.py",
        V1 / "d272/REPORT.md", V1 / "d272/rank_evidence_adapter.hpp",
        V1 / "d278/REPORT.md", V1 / "d289/REPORT.md", V1 / "d289/src/logit_compare.hpp",
        V1 / "d241/REPORT.md", V1 / "md6/REPORT.md",
        CYC / "pinned/f20/manifest.sha256",
        CAND / "runtime/src/forward.cpp", CAND / "runtime/src/collectives.cpp",
        CAND / "runtime/src/spec.cpp", CAND / "runtime/src/prefix.cpp",
        CAND / "runtime/src/math.cpp", CAND / "runtime/src/runtime_internal.hpp",
        CAND / "runtime/src/decision_capture.hpp", CAND / "runtime/src/spec_telemetry.hpp",
        V / "runtime/src/collectives.cpp", V / "runtime/src/math.cpp",
        V / "runtime/src/forward.cpp", V / "runtime/src/spec.cpp",
        V / "runtime/src/runtime_internal.hpp",
    ]
    (OUT / "inputs.sha256").write_text("".join(f"{sha_file(p)}  {p}\n" for p in inputs if p.exists()))
    print(f"extracted {len(types)} types, {len(funcs)} funcs, prepare/note/emit/plain/init; f20 {got[:8]}")

if __name__ == "__main__":
    main()
