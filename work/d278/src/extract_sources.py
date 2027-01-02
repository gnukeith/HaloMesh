#!/usr/bin/env python3
"""Extract exact f20 candidate source slices into work/d263/out for the host harness.

Read-only on the pinned f20 candidate. Writes only under work/d263/out.
"""
import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent
W = ROOT.parent
OUT = W / "out"
CYC = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
F20 = CYC / "pinned" / "f20"
BASE = ROOT.parent / "base" / "candidate"
DELTA = ROOT.parent / "delta"
CAND = BASE
V = CYC.parent / "reference-v8" / "kernels"
V1 = CYC / "compare-v1"
def src(rel):
    d = DELTA / rel
    return d if d.exists() else BASE / rel

EXPECTED_F20_MANIFEST = "5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a"

def sha_bytes(b):
    return hashlib.sha256(b).hexdigest()

def sha_file(p):
    return sha_bytes(pathlib.Path(p).read_bytes())

def find_anchor(lines, needle, start=0):
    hits = [i for i in range(start, len(lines)) if needle in lines[i]]
    if len(hits) != 1:
        raise SystemExit(f"anchor {needle!r} hits={len(hits)}")
    return hits[0]

def scan_braces(text, open_index):
    """Return index just after the matching close brace, skipping comments/strings."""
    depth = 0
    i = open_index
    n = len(text)
    while i < n:
        c = text[i]
        if c == "/" and i + 1 < n and text[i + 1] == "/":
            j = text.find("\n", i)
            i = n if j < 0 else j + 1
            continue
        if c == "/" and i + 1 < n and text[i + 1] == "*":
            j = text.find("*/", i + 2)
            if j < 0:
                raise SystemExit("unterminated comment")
            i = j + 2
            continue
        if c in "\"'":
            quote = c
            i += 1
            while i < n:
                if text[i] == "\\":
                    i += 2
                    continue
                if text[i] == quote:
                    i += 1
                    break
                i += 1
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    raise SystemExit("unmatched brace")

def extract_braced(path, anchor, include_else=False):
    p = pathlib.Path(path)
    text = p.read_text()
    lines = text.splitlines(keepends=True)
    li = find_anchor(lines, anchor)
    offset = sum(len(x) for x in lines[:li])
    open_at = text.find("{", offset + lines[li].find(anchor))
    if open_at < 0:
        raise SystemExit(f"no brace after anchor {anchor!r}")
    end = scan_braces(text, open_at)
    if not include_else:
        m = re.match(r"\s*;", text[end:])
        if m:
            end += m.end()
    if include_else:
        tail = text[end:]
        m = re.match(r"\s*else\s*\{", tail)
        if m:
            else_open = end + tail.find("{")
            end = scan_braces(text, else_open)
    slice_text = text[offset:end]
    start_line = li + 1
    end_line = text.count("\n", 0, end) + 1
    return {
        "path": str(p.relative_to(W)),
        "anchor": anchor,
        "start_line": start_line,
        "end_line": end_line,
        "sha256_source": sha_file(p),
        "sha256_slice": sha_bytes(slice_text.encode()),
        "text": slice_text,
    }

def extract_lines(path, anchor, stop_strip="};"):
    p = pathlib.Path(path)
    text = p.read_text()
    lines = text.splitlines(keepends=True)
    li = find_anchor(lines, anchor)
    end = li
    if stop_strip is None:
        end = li
    else:
        while end < len(lines) and lines[end].strip() != stop_strip:
            end += 1
        if end >= len(lines):
            raise SystemExit(f"no stop {stop_strip!r} after {anchor!r}")
    slice_text = "".join(lines[li:end + 1])
    return {
        "path": str(p.relative_to(W)),
        "anchor": anchor,
        "start_line": li + 1,
        "end_line": end + 1,
        "sha256_source": sha_file(p),
        "sha256_slice": sha_bytes(slice_text.encode()),
        "text": slice_text,
    }

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = F20 / "manifest.sha256"
    got_manifest = sha_file(manifest)
    if got_manifest != EXPECTED_F20_MANIFEST:
        raise SystemExit(f"f20 manifest hash mismatch: {got_manifest}")

    types_src = src("runtime/src/runtime_internal.hpp")
    funcs_src = src("runtime/src/forward.cpp")
    spec_src = src("runtime/src/spec.cpp")
    coll_src = src("runtime/src/collectives.cpp")
    prefix_src = src("runtime/src/prefix.cpp")
    math_src = src("runtime/src/math.cpp")

    types = [
        extract_braced(types_src, "struct TokenHistory {"),
        extract_braced(types_src, "struct SampleParams {"),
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
    # TokenSink in runtime_internal.hpp contains a forward Engine&; brace scan fine.
    funcs = [
        extract_braced(spec_src, "static inline uint64_t mix64(uint64_t x)"),
        extract_braced(spec_src, "bool spec_greedy(const SampleParams &sp)"),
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

    # Plain emission loop: locate the emitting loop by its guard line, then the
    # nearest preceding for-loop header.
    plain_text = funcs_src.read_text()
    plain_lines = plain_text.splitlines(keepends=True)
    guard = find_anchor(plain_lines, "if (!(plan.rows[r].flags & 2u)) continue;")
    start = guard
    while start >= 0 and "for (uint32_t r = 0; r < rows; ++r) {" not in plain_lines[start]:
        start -= 1
    if start < 0:
        raise SystemExit("plain loop header not found")
    offset = sum(len(x) for x in plain_lines[:start])
    open_at = plain_text.find("{", offset)
    end = scan_braces(plain_text, open_at)
    plain_loop = {
        "path": str(funcs_src.relative_to(W)),
        "anchor": "for (uint32_t r = 0; r < rows; ++r) {  // emitting loop before guard",
        "start_line": start + 1,
        "end_line": plain_text.count("\n", 0, end) + 1,
        "sha256_source": sha_file(funcs_src),
        "sha256_slice": sha_bytes(plain_text[offset:end].encode()),
        "text": plain_text[offset:end],
    }
    # init_dec: anchor by the dec_picks.assign line; include the enclosing if block.
    assign_hit = find_anchor(plain_lines, "e.dec_picks.assign(size_t(rows), dec_cap::PickTrace{});")
    if_hit = assign_hit
    while if_hit >= 0 and "if (dec_capture_on) {" not in plain_lines[if_hit]:
        if_hit -= 1
    if if_hit < 0:
        raise SystemExit("dec_picks init if not found")
    offset = sum(len(x) for x in plain_lines[:if_hit])
    open_at = plain_text.find("{", offset)
    end = scan_braces(plain_text, open_at)
    init_dec = {
        "path": str(funcs_src.relative_to(W)),
        "anchor": "if (dec_capture_on) { ... dec_picks.assign ... }",
        "start_line": if_hit + 1,
        "end_line": plain_text.count("\n", 0, end) + 1,
        "sha256_source": sha_file(funcs_src),
        "sha256_slice": sha_bytes(plain_text[offset:end].encode()),
        "text": plain_text[offset:end],
    }

    (OUT / "extracted_types.inc").write_text("\n\n".join(x["text"].rstrip() for x in types) + "\n")
    (OUT / "extracted_funcs.inc").write_text("\n\n".join(x["text"].rstrip() for x in funcs) + "\n" + fwd_rng_text)
    (OUT / "extracted_prepare.inc").write_text(prepare["text"])
    (OUT / "extracted_note_decision.inc").write_text(note_decision["text"])
    (OUT / "extracted_spec_emit.inc").write_text(spec_emit["text"])
    (OUT / "extracted_plain_loop.inc").write_text(plain_loop["text"])
    (OUT / "extracted_init_dec_picks.inc").write_text(init_dec["text"])

    binding = {
        "f20_manifest_sha256": got_manifest,
        "f20_manifest_file_sha256": sha_file(manifest),
        "candidate_files": {
            str(p.relative_to(W)): sha_file(p)
            for p in [types_src, funcs_src, spec_src, coll_src, prefix_src, math_src,
                      src("runtime/src/decision_capture.hpp"),
                      src("runtime/src/spec_telemetry.hpp"),
                      BASE / "include/halomesh_engine.h",
                      BASE / "include/halomesh_kernels.h"]
        },
        "fwd_rng": {"mix": fwd_mix, "filtered": fwd_filt},
        "types": types,
        "funcs": funcs,
        "prepare": prepare,
        "note_decision": note_decision,
        "spec_emit": spec_emit,
        "plain_loop": plain_loop,
        "init_dec": init_dec,
    }
    (OUT / "extracted_binding.json").write_text(json.dumps(binding, indent=1) + "\n")

    # Inputs manifest for the assignment.
    inputs = [
        V1 / "d241/REPORT.md", V1 / "d241/PLAN.md", V1 / "d241/verify.py",
        V1 / "d242/REPORT.md", V1 / "d242/PLAN.md", V1 / "d242/host_control.cpp",
        V1 / "d236/REPORT.md", V1 / "d236/PLAN.md",
        V1 / "d236/validate_frames_v5.py", V1 / "d236/supplement.sha256",
        V1 / "d253/REPORT.md", V1 / "d253/PLAN.md", V1 / "d253/integrate.py",
        V1 / "d253/events.py", V1 / "d253/controls.py", V1 / "d253/supplement.sha256",
        V1 / "mf8/REPORT.md", V1 / "mf8/run.sh", V1 / "mf8/manifest.sha256",
        CYC / "pinned/f20/manifest.sha256", CYC / "pinned/f20/candidate.patch",
        CAND / "runtime/src/forward.cpp", CAND / "runtime/src/collectives.cpp",
        CAND / "runtime/src/spec.cpp", CAND / "runtime/src/prefix.cpp",
        CAND / "runtime/src/math.cpp", CAND / "runtime/src/runtime_internal.hpp",
        CAND / "runtime/src/decision_capture.hpp", CAND / "runtime/src/spec_telemetry.hpp",
        CAND / "include/halomesh_engine.h", CAND / "include/halomesh_kernels.h",
        CAND / "runtime/tests/test_spec_telemetry.cpp",
        CAND / "runtime/tests/test_spec_telemetry_f10.cpp",
        CAND / "runtime/tests/test_step_profile.cpp",
    ]
    inputs += [DELTA / "runtime/src/decision_capture.hpp",
               DELTA / "runtime/src/forward.cpp",
               DELTA / "runtime/src/spec_telemetry.hpp"]
    (OUT / "inputs.sha256").write_text(
        "".join(f"{sha_file(p)}  {p}\n" for p in inputs if p.exists()))
    print(f"extracted {len(types)} types, {len(funcs)} funcs, prepare, note_decision, "
          f"spec_emit, plain_loop, init_dec; f20 manifest {got_manifest}")

if __name__ == "__main__":
    main()
