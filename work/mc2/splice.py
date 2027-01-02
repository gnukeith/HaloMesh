#!/usr/bin/env python3
"""Build the four source-bound dist-index arms from the pinned c13 inputs.

Every emitted block is real text taken from pinned/c13 (base or candidate).
Provenance (source file, line range, sha256) is written to arms/provenance.txt.
The script fails loudly when an anchor is missing or ambiguous: no silent
fallback, no retyped code.
"""
import hashlib, os, re, sys, difflib

PIN = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c13"
BASE = os.path.join(PIN, "base/runtime/src")
CAND = os.path.join(PIN, "candidate/runtime/src")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "arms")

prov = []
def note(name, path, lo, hi, text):
    h = hashlib.sha256(text.encode()).hexdigest()
    prov.append((name, os.path.relpath(path, PIN), lo + 1, hi + 1, h, len(text.splitlines())))
    return text

def load(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read().split("\n")

def find(lines, anchor, what, nth=0):
    hits = [i for i, l in enumerate(lines) if anchor in l]
    if len(hits) <= nth:
        raise SystemExit("anchor not found (%s): %r" % (what, anchor))
    return hits[nth]

def block(lines, start_anchor, what, end_anchor=None, nth=0):
    """Exact text from start_anchor to end_anchor (inclusive) or to the
    brace-matched end of the statement that starts at start_anchor."""
    s = find(lines, start_anchor, what, nth)
    if end_anchor is not None:
        e = find(lines[s:], end_anchor, what + "/end")
        return s, s + e, "\n".join(lines[s:s + e + 1])
    depth, i, in_str, in_chr, in_com = 0, s, False, False, False
    started = False
    while i < len(lines):
        l = lines[i]
        j = 0
        while j < len(l):
            c = l[j]
            two = l[j:j + 2]
            if in_com:
                if two == "*/":
                    in_com = False; j += 2; continue
                j += 1; continue
            if in_str:
                if c == "\\":
                    j += 2; continue
                if c == '"':
                    in_str = False
                j += 1; continue
            if in_chr:
                if c == "\\":
                    j += 2; continue
                if c == "'":
                    in_chr = False
                j += 1; continue
            if two == "//":
                break
            if two == "/*":
                in_com = True; j += 2; continue
            if c == '"':
                in_str = True; j += 1; continue
            if c == "'":
                in_chr = True; j += 1; continue
            if c == "{":
                depth += 1; started = True
            elif c == "}":
                depth -= 1
                if started and depth == 0:
                    return s, i, "\n".join(lines[s:i + 1])
            j += 1
        i += 1
    raise SystemExit("unterminated block (%s)" % what)

def one_line(lines, anchor, what):
    i = find(lines, anchor, what)
    return i, i, lines[i]

def sub1(text, old, new, what):
    if text.count(old) != 1:
        raise SystemExit("substitution %s: expected 1 occurrence, got %d" % (what, text.count(old)))
    return text.replace(old, new)

# ---------------------------------------------------------------- functions
fb = load(os.path.join(BASE, "forward.cpp"))
fc = load(os.path.join(CAND, "forward.cpp"))

def func(lines, path, tag):
    s = find(lines, "static hm_engine_status_t index_queries_dist(Engine &e, unsigned layer, unsigned base,", tag)
    e = find(lines, "static hm_engine_status_t index_queries(", tag + "/end")
    text = "\n".join(lines[s:e]).rstrip() + "\n"
    return note(tag, path, s, e - 1, text), s, e

F_BASE, _, _ = func(fb, os.path.join(BASE, "forward.cpp"), "fn_base")
F_CAND, _, _ = func(fc, os.path.join(CAND, "forward.cpp"), "fn_candidate")

# candidate blocks used by the arms
s, e, WIRE = block(fc, "    // Only a single-run batch can be compared against one step YocoPlan, and only",
                   "wire_decl", "                             !(yoco && !batch && yoco->late_dead(base + row, count));")
note("cand_wire_decl", os.path.join(CAND, "forward.cpp"), s, e, WIRE)
s, e, DEADSTATUS = block(fc, "    // A dead chunk's blocks never reach the wire, so validate_chunk_frames cannot",
                         "dead_status", "    uint32_t dead_status = 0;")
note("cand_dead_status", os.path.join(CAND, "forward.cpp"), s, e, DEADSTATUS)
s, e, DEADVAL = block(fc, "        if (candidates && !wire_blocks && !local_status && my_rows) {", "dead_validate")
note("cand_dead_validate", os.path.join(CAND, "forward.cpp"), s, e, DEADVAL)
s, e, FRAMELINES = block(fc, "        const size_t frame_words = cp.byte_lengths[me] / sizeof(uint32_t);",
                         "frame_lines", "        const uint32_t frame_status = local_status | dead_status;")
note("cand_frame_lines", os.path.join(CAND, "forward.cpp"), s, e, FRAMELINES)
s, e, SIG_TAIL = block(fc, "        bool candidates, unsigned cap, const AttentionBatch *batch, unsigned slot,",
                       "sig_tail", "        const YocoPlan *yoco) {")
note("cand_sig_tail", os.path.join(CAND, "forward.cpp"), s, e, SIG_TAIL)

# ---------------------------------------------------------------- arm: skips (base + candidate skip blocks)
skips = F_BASE
skips = sub1(skips,
             "        bool candidates, unsigned cap, const AttentionBatch *batch, unsigned slot) {",
             SIG_TAIL, "skips/signature")
skips = sub1(skips, "    const uint32_t me = root.cfg.rank;",
             WIRE + "\n    const uint32_t me = root.cfg.rank;", "skips/wire_decl")
skips = sub1(skips, "    const uint32_t n_chunks = dist_idx::chunk_count(count, candidates, kGatherBytes);",
             "    const uint32_t n_chunks = dist_idx::chunk_count(count, wire_blocks, kGatherBytes);",
             "skips/chunk_count")
skips = sub1(skips, "        if (!dist_idx::build_chunk_plan(count, candidates, c, kGatherBytes, cp))",
             "        if (!dist_idx::build_chunk_plan(count, wire_blocks, c, kGatherBytes, cp))",
             "skips/build_plan")
skips = sub1(skips, "            if (candidates) {\n                blk_src = tok_src + size_t(my_rows) * kIndexTopK;",
             "            if (wire_blocks) {\n                blk_src = tok_src + size_t(my_rows) * kIndexTopK;",
             "skips/stage_blocks")
skips = sub1(skips, "    for (uint32_t c = 0; c < n_chunks; ++c) {",
             DEADSTATUS + "\n    for (uint32_t c = 0; c < n_chunks; ++c) {", "skips/dead_status")
skips = sub1(skips, "        auto *local_frame = reinterpret_cast<uint32_t *>(e.gather_buf + cp.byte_offsets[me]);",
             DEADVAL + "\n        auto *local_frame = reinterpret_cast<uint32_t *>(e.gather_buf + cp.byte_offsets[me]);\n" + FRAMELINES,
             "skips/dead_validate+frame")
skips = sub1(skips,
             "        if (!dist_idx::pack_frame(candidates, local_status, my_rows, tok_src, blk_src,\n"
             "                                  local_frame, cp.byte_lengths[me] / sizeof(uint32_t)))",
             "        if (!dist_idx::pack_frame(wire_blocks, frame_status, my_rows, tok_src, blk_src,\n"
             "                                  local_frame, frame_words))",
             "skips/pack_call")
skips = sub1(skips,
             "            peers[p].blocks = candidates ? slot_ptr + size_t(dist_idx::per_rank_cap(true)) * kIndexTopK\n"
             "                                         : nullptr;",
             "            peers[p].blocks = wire_blocks ? slot_ptr + size_t(dist_idx::per_rank_cap(true)) * kIndexTopK\n"
             "                                         : nullptr;",
             "skips/peer_blocks")
skips = sub1(skips, "            candidates, me, lengths.data(), cp, e.gather_buf, kGatherBytes, peers);",
             "            wire_blocks, me, lengths.data(), cp, e.gather_buf, kGatherBytes, peers);",
             "skips/validate")
skips = sub1(skips, "                (candidates &&\n                 hipMemcpyAsync(e.cand_ids + dst_off * kCandidateBlocks, peers[p].blocks,",
             "                (wire_blocks &&\n                 hipMemcpyAsync(e.cand_ids + dst_off * kCandidateBlocks, peers[p].blocks,",
             "skips/upload_blocks")

# ---------------------------------------------------------------- arm: mapped (candidate minus skip blocks)
mapped = F_CAND
mapped = sub1(mapped, WIRE, "    const bool wire_blocks = candidates;", "mapped/wire_decl")
mapped = sub1(mapped, DEADSTATUS + "\n", "", "mapped/dead_status")
mapped = sub1(mapped, DEADVAL + "\n", "", "mapped/dead_validate")
mapped = sub1(mapped, "        const uint32_t frame_status = local_status | dead_status;",
              "        const uint32_t frame_status = local_status;", "mapped/frame_status")

# ---------------------------------------------------------------- shim slices (real declarations)
rb = load(os.path.join(BASE, "runtime_internal.hpp"))
rc = load(os.path.join(CAND, "runtime_internal.hpp"))
sc = load(os.path.join(CAND, "schedule.cpp"))
eng = load(os.path.join(PIN, "base/include/halomesh_engine.h"))
ker = load(os.path.join(PIN, "base/include/halomesh_kernels.h"))

def const_line(lines, path, anchor, name, emit=None):
    s, e, txt = one_line(lines, anchor, name)
    note(name, path, s, e, txt)
    m = re.search(r"constexpr\s+(\w+)\s+%s\s*=\s*([^;]+);" % re.escape(name), txt)
    if not m:
        raise SystemExit("cannot parse constant " + name)
    return (emit or "constexpr %s %s = %s;" % (m.group(1), name, m.group(2).strip())) + "  // " + txt.strip()

def stmt(lines, path, anchor, name):
    """Exact text of a statement starting at anchor, up to its terminating ';'."""
    s = find(lines, anchor, name)
    i = s
    while i < len(lines) and ";" not in lines[i]:
        i += 1
    if i >= len(lines):
        raise SystemExit("unterminated statement " + name)
    t = "\n".join(lines[s:i + 1])
    note(name, path, s, i, t)
    return t

head = []
shim = []
for anchor, name in [("constexpr int kQLora = ", "kQLora"),
                     ("constexpr int kLayers = ", "kLayers"),
                     ("constexpr int kWindow = ", "kWindow"),
                     ("constexpr int kIndexTopK = ", "kIndexTopK"),
                     ("constexpr int kCandidateLayer = ", "kCandidateLayer"),
                     ("constexpr int kCandidateBlocks = ", "kCandidateBlocks"),
                     ("constexpr uint32_t kSpecBatchRows = ", "kSpecBatchRows"),
                     ("constexpr uint32_t kSpecCompMaxRows = ", "kSpecCompMaxRows")]:
    shim.append(const_line(rb, os.path.join(BASE, "runtime_internal.hpp"), anchor, name))
for anchor, name, emit in [
        ("constexpr int kMaxRows = ", "kMaxRows", None),
        ("constexpr int kMaxSeqSlots = ", "kMaxSeqSlots", None),
        ("constexpr uint32_t kAttnBatchRows = ", "kAttnBatchRows", None),
        ("constexpr size_t kGatherBytes = ", "kGatherBytes", None),
        ("constexpr unsigned kPrefixTargets = ", "kPrefixTargets", None)]:
    shim.append(const_line(rb, os.path.join(BASE, "runtime_internal.hpp"), anchor, name, emit))
s, e, t = one_line(rb, "using PrefixCuts = ", "PrefixCuts")
note("PrefixCuts", os.path.join(BASE, "runtime_internal.hpp"), s, e, t)
shim.append(t.strip())
def scalar(lines, path, name):
    """Find `name = <expr>` on a real source line and return (line, value)."""
    pat = re.compile(r"\b%s\s*=\s*([^;,]+)" % re.escape(name))
    for i, l in enumerate(lines):
        m = pat.search(l)
        if m:
            note(name, path, i, i, l)
            return l, m.group(1).strip()
    raise SystemExit("scalar not found: " + name)

_, v = scalar(rb, os.path.join(BASE, "runtime_internal.hpp"), "kEosId")
shim.append("constexpr uint32_t kEosId = %s;" % v)
_, v = scalar(rb, os.path.join(BASE, "runtime_internal.hpp"), "kPrefixSlots")
shim.append("constexpr uint32_t kPrefixSlots = %s;" % v)
_, v = scalar(rb, os.path.join(BASE, "runtime_internal.hpp"), "kNoPrefix")
shim.append("constexpr uint32_t kNoPrefix = %s;" % v)
s, e, t = block(rb, "inline int compress_ratio(int layer) {", "compress_ratio")
note("compress_ratio", os.path.join(BASE, "runtime_internal.hpp"), s, e, t)
shim.append(t)
for anchor, name in [("struct RowPlan {", "RowPlan"), ("struct SampleParams {", "SampleParams"),
                     ("struct PrefixRequest {", "PrefixRequest"), ("struct SlotMeta {", "SlotMeta"),
                     ("struct StepPlan {", "StepPlan")]:
    s, e, t = block(rb, anchor, name)
    note(name, os.path.join(BASE, "runtime_internal.hpp"), s, e, t)
    shim.append(t)
s, e, t = one_line(rb, "    std::vector<uint32_t> pages;", "SeqState.pages")
note("SeqState.pages", os.path.join(BASE, "runtime_internal.hpp"), s, e, t)
s, e, t = one_line(eng, "#define HM_STEP_MAX_SLOTS", "HM_STEP_MAX_SLOTS")
note("HM_STEP_MAX_SLOTS", os.path.join(PIN, "base/include/halomesh_engine.h"), s, e, t)
head.append("constexpr unsigned HM_STEP_MAX_SLOTS = %s;" % re.search(r"(\d+)u", t).group(1))
s, e, t = one_line(eng, "#define HM_STEP_PREFILL_RING_TOKENS", "HM_STEP_PREFILL_RING_TOKENS")
note("HM_STEP_PREFILL_RING_TOKENS", os.path.join(PIN, "base/include/halomesh_engine.h"), s, e, t)
head.append("constexpr unsigned HM_STEP_PREFILL_RING_TOKENS = %s;" % re.search(r"(\d+)u", t).group(1))
s, e, t = one_line(eng, "#define HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS", "HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS")
note("HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS", os.path.join(PIN, "base/include/halomesh_engine.h"), s, e, t)
head.append("constexpr uint32_t HM_STEP_LATE_FLAG_SKIP_LATE_LAYERS = %s;" % re.search(r"(\d+)u", t).group(1))
s, e, t = one_line(ker, "enum { HM_CONTEXT_MAX", "HM_CONTEXT_MAX")
note("HM_CONTEXT_MAX", os.path.join(PIN, "base/include/halomesh_kernels.h"), s, e, t)
head.append("constexpr int HM_CONTEXT_MAX = %s;" % re.search(r"HM_CONTEXT_MAX\s*=\s*(\d+)", t).group(1))
s, e, t = one_line(ker, "HM_PAGE_TOKENS", "HM_PAGE_TOKENS")
note("HM_PAGE_TOKENS", os.path.join(PIN, "base/include/halomesh_kernels.h"), s, e, t)
head.append("constexpr int HM_PAGE_TOKENS = %s;" % re.search(r"HM_PAGE_TOKENS\s*=\s*(\d+)", t).group(1))

# PrefixPins: real definition if present, else a documented stand-in with the
# same element type and indexing used by StepPlan::pinned/pin.
pins = None
for path in (os.path.join(BASE, "runtime_internal.hpp"), os.path.join(PIN, "base/runtime/src/pipeline.hpp"),
             os.path.join(PIN, "base/include/halomesh_engine.h")):
    if not os.path.exists(path):
        continue
    ls = load(path)
    for i, l in enumerate(ls):
        if re.search(r"(using|typedef)\s+.*PrefixPins", l) or l.strip().startswith("struct PrefixPins"):
            pins = (path, i, i, l)
            break
    if pins:
        break
if pins:
    note("PrefixPins", pins[0], pins[1], pins[2], pins[3])
    head.append(pins[3].strip())
else:
    head.append("// stand-in: StepPlan only uses prefix_pins[id/64] & (uint64_t(1) << (id%64))")
    head.append("using PrefixPins = std::array<uint64_t, 16>;")

# ---------------------------------------------------------------- yoco slice (candidate)
yoco = []
s, e, t = one_line(rc, "constexpr int kIndexSources[8] = ", "kIndexSources")
note("kIndexSources", os.path.join(CAND, "runtime_internal.hpp"), s, e, t)
yoco.append(t.strip())
s, e, t = block(rc, "constexpr bool is_index_source(int layer) {", "is_index_source")
note("is_index_source", os.path.join(CAND, "runtime_internal.hpp"), s, e, t)
yoco.append(t)
s, e, t = block(rc, "constexpr int first_compact_index_layer() {", "first_compact_index_layer")
note("first_compact_index_layer", os.path.join(CAND, "runtime_internal.hpp"), s, e, t)
yoco.append(t)
s, e, t = one_line(rc, "constexpr int kCompactIndexLayer = ", "kCompactIndexLayer")
note("kCompactIndexLayer", os.path.join(CAND, "runtime_internal.hpp"), s, e, t)
yoco.append(t.strip())
s, e, t = block(rc, "constexpr bool index_sources_in_range() {", "index_sources_in_range")
note("index_sources_in_range", os.path.join(CAND, "runtime_internal.hpp"), s, e, t)
yoco.append(t)
yoco.append(stmt(rc, os.path.join(CAND, "runtime_internal.hpp"),
               "static_assert(index_sources_in_range(),", "static_assert_index_sources"))
yoco.append(stmt(rc, os.path.join(CAND, "runtime_internal.hpp"),
               "static_assert(kCandidateLayer < kLayers && is_index_source(kCandidateLayer),",
               "static_assert_candidate_layer"))
yoco.append(stmt(rc, os.path.join(CAND, "runtime_internal.hpp"),
               "static_assert(kCompactIndexLayer > kCandidateLayer && kCompactIndexLayer < kLayers &&",
               "static_assert_compact_layer"))
s, e, t = block(rc, "constexpr unsigned yoco_cone_begin(unsigned layer, unsigned end) {", "yoco_cone_begin")
note("yoco_cone_begin", os.path.join(CAND, "runtime_internal.hpp"), s, e, t)
yoco.append(t)
s, e, t = block(rc, "static_assert([] {", "cone_containment_static_assert")
note("cone_containment_static_assert", os.path.join(CAND, "runtime_internal.hpp"), s, e, t)
yoco.append(t)
s, e, t = block(rc, "struct YocoPlan {", "YocoPlan")
note("YocoPlan", os.path.join(CAND, "runtime_internal.hpp"), s, e, t)
yoco.append(t)
s, e, t = block(sc, "YocoPlan::YocoPlan(const StepPlan &plan, unsigned start, unsigned prefix, bool enabled, const PrefixCuts &cuts) : p0(start) {",
               "YocoPlan_ctor")
note("YocoPlan_ctor", os.path.join(CAND, "schedule.cpp"), s, e, t)
yoco.append(t)
s, e, t = block(sc, "bool YocoPlan::late_dead(unsigned row, unsigned count) const {", "YocoPlan_late_dead")
note("YocoPlan_late_dead", os.path.join(CAND, "schedule.cpp"), s, e, t)
yoco.append(t)
s, e, t = block(sc, "void YocoPlan::Spans::add(unsigned first, unsigned stop, bool kv_only) {", "YocoPlan_Spans_add")
note("YocoPlan_Spans_add", os.path.join(CAND, "schedule.cpp"), s, e, t)
yoco.append(t)
s, e, t = block(sc, "YocoPlan::Spans YocoPlan::spans(unsigned layer, unsigned base, unsigned count) const {", "YocoPlan_spans")
note("YocoPlan_spans", os.path.join(CAND, "schedule.cpp"), s, e, t)
yoco.append(t)

# ---------------------------------------------------------------- preflight
eng_src = load(os.path.join(BASE, "engine.cpp"))
s, e, t = block(eng_src, "static uint32_t fabric_preflight_mode(const Engine &e) {", "base_fabric_preflight_mode")
note("base_fabric_preflight_mode", os.path.join(BASE, "engine.cpp"), s, e, t)
with open(os.path.join(OUT, "base_preflight.inc"), "w", encoding="utf-8") as f:
    f.write(t + "\n")

# base preflight handshake: the real block that compares the two peer records
s, e, t = block(eng_src, "    /* Verify drafter/vision topology agrees across all 3 ranks",
                "base_preflight_handshake")
if "HM_ENGINE_E_PROTOCOL" not in t or "exchange_inline" not in t:
    raise SystemExit("base_preflight_handshake: unexpected block")
note("base_preflight_handshake", os.path.join(BASE, "engine.cpp"), s, e, t)
with open(os.path.join(OUT, "base_preflight_block.inc"), "w", encoding="utf-8") as f:
    f.write(t + "\n")

# the types that block needs, taken verbatim from the pinned base tree
types = []
s, e, t = one_line(eng_src, "static constexpr uint32_t kCmdReady = ", "base_kCmdReady")
note("base_kCmdReady", os.path.join(BASE, "engine.cpp"), s, e, t)
types.append(t)
eh = load(os.path.join(PIN, "base/include/halomesh_engine.h"))
s, e, t = block(eh, "typedef enum {", "hm_engine_status_enum")
if "HM_ENGINE_E_PROTOCOL" not in t:
    raise SystemExit("hm_engine_status_enum: unexpected block")
note("hm_engine_status_enum", os.path.join(PIN, "base/include/halomesh_engine.h"), s, e, t)
types.append(t)
th = load(os.path.join(PIN, "base/transport/include/halomesh_transport.h"))
for anchor, name in [("#define HM_RDMA_LINKS ", "HM_RDMA_LINKS"),
                     ("#define HM_RDMA_INLINE_MAX_BYTES ", "HM_RDMA_INLINE_MAX_BYTES")]:
    s, e, t = one_line(th, anchor, name)
    note(name, os.path.join(PIN, "base/transport/include/halomesh_transport.h"), s, e, t)
    types.append(t)
s, e, t = block(th, "typedef struct hm_rdma_inline_exchange {", "hm_rdma_inline_exchange_t")
note("hm_rdma_inline_exchange_t", os.path.join(PIN, "base/transport/include/halomesh_transport.h"), s, e, t)
types.append(t)
with open(os.path.join(OUT, "base_preflight_types.inc"), "w", encoding="utf-8") as f:
    f.write("\n".join(types) + "\n")

# ---------------------------------------------------------------- write
os.makedirs(OUT, exist_ok=True)
arms = {"arm_original": F_BASE, "arm_skips": skips, "arm_mapped": mapped, "arm_both": F_CAND}
for name, text in arms.items():
    with open(os.path.join(OUT, name + ".inc"), "w", encoding="utf-8") as f:
        f.write(text)
    for other, ref in (("base", F_BASE), ("candidate", F_CAND)):
        d = difflib.unified_diff(ref.split("\n"), text.split("\n"),
                                 "fn_" + other, name, lineterm="", n=1)
        with open(os.path.join(OUT, "%s.vs_%s.diff" % (name, other)), "w", encoding="utf-8") as f:
            f.write("\n".join(d) + "\n")
with open(os.path.join(OUT, "shim_types.inc"), "w", encoding="utf-8") as f:
    f.write("\n".join(head + shim) + "\n")
with open(os.path.join(OUT, "yoco_candidate.inc"), "w", encoding="utf-8") as f:
    f.write("\n".join(yoco) + "\n")

with open(os.path.join(OUT, "provenance.txt"), "w", encoding="utf-8") as f:
    f.write("# block  source  first_line  last_line  sha256  lines\n")
    for name, path, lo, hi, h, n in prov:
        f.write("%-34s %-42s %5d %5d %s %4d\n" % (name, path, lo, hi, h, n))
    f.write("\n# emitted arms\n")
    for name, text in arms.items():
        f.write("%-34s sha256=%s lines=%d\n" % (name, hashlib.sha256(text.encode()).hexdigest(),
                                                len(text.splitlines())))
print("arms written to", OUT)
for name, text in arms.items():
    print("  %-14s %5d lines  sha256=%s" % (name, len(text.splitlines()),
                                            hashlib.sha256(text.encode()).hexdigest()[:16]))
print("provenance blocks:", len(prov))
