#!/usr/bin/env python3
"""Extract exact f19 candidate source slices into work/d241/out for the host harness.

Read-only on the pinned f19 candidate. Writes only under work/d241/out.
"""
import hashlib
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent
OUT = ROOT / "out"
CYC = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle")
F19 = CYC / "pinned" / "f19"
CAND = F19 / "candidate"
V = CYC.parent / "reference-v8" / "kernels"
V1 = CYC / "compare-v1"

EXPECTED_F19_MANIFEST = "555b701914b87bfbe56cd230ab68b5df6d8361975831781afefdc7e0b1736c67"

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
        "path": str(p.relative_to(CAND)),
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
        "path": str(p.relative_to(CAND)),
        "anchor": anchor,
        "start_line": li + 1,
        "end_line": end + 1,
        "sha256_source": sha_file(p),
        "sha256_slice": sha_bytes(slice_text.encode()),
        "text": slice_text,
    }

def main():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = F19 / "manifest.sha256"
    got_manifest = sha_file(manifest)
    if got_manifest != EXPECTED_F19_MANIFEST:
        raise SystemExit(f"f19 manifest hash mismatch: {got_manifest}")

    types_src = CAND / "runtime/src/runtime_internal.hpp"
    funcs_src = CAND / "runtime/src/forward.cpp"
    spec_src = CAND / "runtime/src/spec.cpp"
    coll_src = CAND / "runtime/src/collectives.cpp"
    prefix_src = CAND / "runtime/src/prefix.cpp"
    math_src = CAND / "runtime/src/math.cpp"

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
    ]
    # TokenSink in runtime_internal.hpp contains a forward Engine&; brace scan fine.
    funcs = [
        extract_braced(spec_src, "static inline uint64_t mix64(uint64_t x)"),
        extract_braced(spec_src, "bool spec_greedy(const SampleParams &sp)"),
        extract_braced(spec_src, "void TokenHistory::grow(uint32_t slot, bool index)"),
        extract_braced(spec_src, "void TokenHistory::append(uint32_t token, bool index)"),
        extract_braced(math_src, "void split32_extents(int dim, int out[3])"),
        extract_braced(coll_src, "hm_engine_status_t inline_pick_batch(Engine &e,"),
        extract_braced(funcs_src, "void TokenSink::emit(SeqState &s, unsigned slot, uint32_t token)"),
        extract_braced(funcs_src, "static dec_cap::DecisionRecord build_decision(Engine &e,"),
        extract_braced(funcs_src, "hm_engine_status_t greedy_verify_picks(Engine &e,"),
        extract_braced(prefix_src, "void share_prefix(Engine &e, SeqState &s, uint32_t id)"),
        extract_braced(prefix_src, "hm_engine_status_t restore_prefix(Engine &e, SeqState &s, const SlotMeta &slot)"),
    ]
    prepare = extract_braced(funcs_src, "hm_engine_status_t prepare(unsigned *picks, bool exchange)")
    note_decision = extract_lines(funcs_src, "auto note_decision = [&](SeqState &s, unsigned slot_i, uint32_t row, uint32_t tok,")
    spec_emit = extract_braced(funcs_src, "if (!prefill && spec_telem_on) {", include_else=True)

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
        "path": str(funcs_src.relative_to(CAND)),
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
    while if_hit >= 0 and "if (e.spec_telemetry.enabled()) {" not in plain_lines[if_hit]:
        if_hit -= 1
    if if_hit < 0:
        raise SystemExit("dec_picks init if not found")
    offset = sum(len(x) for x in plain_lines[:if_hit])
    open_at = plain_text.find("{", offset)
    end = scan_braces(plain_text, open_at)
    init_dec = {
        "path": str(funcs_src.relative_to(CAND)),
        "anchor": "if (e.spec_telemetry.enabled()) { ... dec_picks.assign ... }",
        "start_line": if_hit + 1,
        "end_line": plain_text.count("\n", 0, end) + 1,
        "sha256_source": sha_file(funcs_src),
        "sha256_slice": sha_bytes(plain_text[offset:end].encode()),
        "text": plain_text[offset:end],
    }

    (OUT / "extracted_types.inc").write_text("\n\n".join(x["text"].rstrip() for x in types) + "\n")
    (OUT / "extracted_funcs.inc").write_text("\n\n".join(x["text"].rstrip() for x in funcs) + "\n")
    (OUT / "extracted_prepare.inc").write_text(prepare["text"])
    (OUT / "extracted_note_decision.inc").write_text(note_decision["text"])
    (OUT / "extracted_spec_emit.inc").write_text(spec_emit["text"])
    (OUT / "extracted_plain_loop.inc").write_text(plain_loop["text"])
    (OUT / "extracted_init_dec_picks.inc").write_text(init_dec["text"])

    binding = {
        "f19_manifest_sha256": got_manifest,
        "f19_manifest_file_sha256": sha_file(manifest),
        "candidate_files": {
            str(p.relative_to(CAND)): sha_file(p)
            for p in [types_src, funcs_src, spec_src, coll_src, prefix_src, math_src,
                      CAND / "runtime/src/decision_capture.hpp",
                      CAND / "runtime/src/spec_telemetry.hpp",
                      CAND / "include/halomesh_engine.h",
                      CAND / "include/halomesh_kernels.h"]
        },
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
        V1 / "d222/REPORT.md", V1 / "d222/PLAN.md", V1 / "d222/capture_delta.patch",
        V1 / "d222/src/decision_capture.hpp", V1 / "d222/src/d222_fixture.cpp",
        V1 / "d222/extra.sha256", V1 / "d222/manifest.sha256",
        V1 / "md6/REPORT.md", V1 / "md6/PLAN.md",
        V1 / "mf1/INTERFACE.md", V1 / "mf1/REPORT.md", V1 / "mf1/tap_plan.json",
        CYC / "pinned/f19/manifest.sha256", CYC / "pinned/f19/candidate.patch",
        CAND / "runtime/src/forward.cpp", CAND / "runtime/src/collectives.cpp",
        CAND / "runtime/src/spec.cpp", CAND / "runtime/src/prefix.cpp",
        CAND / "runtime/src/math.cpp", CAND / "runtime/src/runtime_internal.hpp",
        CAND / "runtime/src/decision_capture.hpp", CAND / "runtime/src/spec_telemetry.hpp",
        CAND / "include/halomesh_engine.h", CAND / "include/halomesh_kernels.h",
        V / "runtime/src/forward.cpp", V / "runtime/src/collectives.cpp",
        V / "runtime/src/spec.cpp", V / "runtime/src/prefix.cpp",
        V / "runtime/src/runtime_internal.hpp",
    ]
    (OUT / "inputs.sha256").write_text(
        "".join(f"{sha_file(p)}  {p}\n" for p in inputs))
    print(f"extracted {len(types)} types, {len(funcs)} funcs, prepare, note_decision, "
          f"spec_emit, plain_loop, init_dec; f19 manifest {got_manifest}")

if __name__ == "__main__":
    main()
