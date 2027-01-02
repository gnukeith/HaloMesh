#!/usr/bin/env python3
"""Extract verbatim source blocks from the pinned C09 inputs and from the C10 delta.

Each block is emitted into tests/generated/sources.hpp together with its origin path,
its first line and its line count. test_preflight.cpp re-reads the origin file at run
time and compares that slice with the compiled-in text, so the tests can only ever
exercise code that is byte-identical to the pinned source.
"""
import hashlib
import pathlib
import sys

PIN = pathlib.Path("/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c09")
CAND = PIN / "candidate"
WORK = pathlib.Path(__file__).resolve().parent.parent
ENG = CAND / "runtime/src/engine.cpp"
WENG = WORK / "src/engine.cpp"
RINT = CAND / "runtime/src/runtime_internal.hpp"
XHDR = CAND / "transport/include/halomesh_transport.h"
XSRC = CAND / "transport/src/rdma_fabric.cpp"
COLL = CAND / "runtime/src/collectives.cpp"
SCHED = CAND / "runtime/src/schedule.cpp"
EHDR = CAND / "include/halomesh_engine.h"

# name, origin, start marker, end marker, must_follow, extra lines
#   end marker None  -> single line (the start marker line)
#   end marker "}"   -> first following line that is exactly "}" (column 0)
BLOCKS = [
    ("engine_constants", ENG, "static constexpr uint32_t kPlanMagic",
     "static constexpr uint64_t kCmdTimeoutNs", None, 0),
    ("preflight_mode_pinned", ENG, "static uint32_t fabric_preflight_mode(const Engine &e) {",
     "}", None, 0),
    ("readiness_signature_pinned", ENG,
     "static uint32_t fabric_readiness_signature(const Engine &e) {", "}", None, 0),
    ("preflight_mode_fixed", WENG, "// Bits 4..15 carry the layer-20 dist-index wire identity",
     "}", None, 0),
    ("readiness_signature_fixed", WENG,
     "static uint32_t fabric_readiness_signature(const Engine &e) {", "}", None, 0),
    ("barrier_record_pinned", ENG, "const uint32_t mode_bits = fabric_preflight_mode(e);",
     "ex.length = sizeof(pre);", None, 0),
    ("barrier_record_fixed", WENG, "const uint32_t mode_bits = fabric_preflight_mode(e);",
     "ex.length = sizeof(pre);", None, 0),
    ("preflight_reject", ENG,
     "if (peer[0] != kCmdReady || peer[1] != mode_bits) return HM_ENGINE_E_PROTOCOL;",
     None, None, 0),
    ("readiness_reject", ENG,
     "if (ph[0] != kCmdReady || ph[1] != cfg.qps_per_peer || ph[2] != signature) "
     "return HM_ENGINE_E_PROTOCOL;", None, None, 0),
    ("const_spec_batch_rows", RINT, "constexpr uint32_t kSpecBatchRows = 576;", None, None, 0),
    ("const_spec_slots", RINT, "constexpr uint32_t kSpecSlots = HM_STEP_MAX_SLOTS;",
     None, None, 0),
    ("const_pick_bytes", RINT, "constexpr uint32_t kPickBytes = sizeof(float)+sizeof(uint16_t);",
     None, None, 0),
    ("const_inline_picks", RINT,
     "constexpr uint32_t kInlinePicks = HM_RDMA_INLINE_MAX_BYTES/kPickBytes;", None, None, 0),
    ("define_step_max_slots", EHDR, "#define HM_STEP_MAX_SLOTS 256u", None, None, 0),
    ("engine_status_enum", EHDR, "typedef enum {", "} hm_engine_status_t;",
     "HM_ENGINE_OK = 0,", 0),
    ("define_inline_max_bytes", XHDR, "#define HM_RDMA_INLINE_MAX_BYTES 96u", None, None, 0),
    ("define_rdma_links", XHDR, "#define HM_RDMA_LINKS 2u", None, None, 0),
    ("define_tag_op_inline", XHDR, "#define HM_RDMA_TAG_OP_INLINE 3u", None, None, 0),
    ("transport_status_enum", XHDR, "typedef enum hm_transport_status {",
     "} hm_transport_status_t;", None, 0),
    ("inline_state_struct", XHDR, "typedef struct hm_rdma_inline_state {",
     "} hm_rdma_inline_state_t;", None, 0),
    ("inline_exchange_struct", XHDR, "typedef struct hm_rdma_inline_exchange {",
     "} hm_rdma_inline_exchange_t;", None, 0),
    ("tag_field_masks", XSRC, "constexpr uint32_t kSlotFieldMask = 0xffu;",
     "constexpr uint32_t kOpFieldMask = 0x3u;", None, 0),
    ("tag_encode", XSRC, "uint32_t hm_rdma_tag_encode(", "}", None, 0),
    ("tag_decode", XSRC, "void hm_rdma_tag_decode(", "}", None, 0),
    ("inline_init", XSRC, "void hm_rdma_inline_init(", "}", None, 0),
    ("inline_accept", XSRC, "hm_transport_status_t hm_rdma_inline_accept(", "}", None, 0),
    ("inline_ready", XSRC, "int hm_rdma_inline_ready(", "}", None, 0),
    ("inline_consume", XSRC, "hm_transport_status_t hm_rdma_inline_consume(", "}", None, 0),
    ("define_prefill_ring_tokens", EHDR, "#define HM_STEP_PREFILL_RING_TOKENS 8192u",
     None, None, 0),
    ("define_rdma_world_size", XHDR, "#define HM_RDMA_WORLD_SIZE 3u", None, None, 0),
    ("const_max_rows", RINT, "constexpr int kMaxRows = HM_STEP_PREFILL_RING_TOKENS;",
     None, None, 0),
    ("const_kqlora", RINT, "constexpr int kQLora = 1280;", None, None, 0),
    ("const_attn_batch_rows", RINT, "constexpr uint32_t kAttnBatchRows = kMaxRows / 2;",
     None, None, 0),
    ("const_gather_bytes", RINT, "constexpr size_t kGatherBytes = size_t(kAttnBatchRows)*kQLora*2;",
     None, None, 0),
    ("gather_table_validation", COLL, "size_t total = 0;",
     "                return HM_ENGINE_E_PROTOCOL;",
     "for (unsigned r = 0; r < HM_RDMA_WORLD_SIZE; ++r) {", 0),
    ("const_klayers", RINT, "constexpr int kLayers = 40;", None, None, 0),
    ("const_kwindow", RINT, "constexpr int kWindow = 128;", None, None, 0),
    ("const_compact_index_layer", RINT, "constexpr int kCompactIndexLayer = 24;",
     None, None, 0),
    ("const_prefix_targets", RINT, "constexpr unsigned kPrefixTargets = 8;", None, None, 0),
    ("yoco_active", RINT, "bool active() const { return size != 0; }", None, None, 0),
    ("yoco_begin", RINT, "static constexpr unsigned begin(unsigned layer, unsigned end) {",
     "return page > distance ? page-distance : 0;",
     "unsigned distance = (kLayers-layer)*kWindow;", 1),
    ("yoco_private_members", RINT, "unsigned p0, endpoints[kPrefixTargets+2]{}, size = 0;",
     None, None, 0),
    ("yoco_late_dead_decl", RINT, "bool late_dead(unsigned row, unsigned count) const;",
     None, None, 0),
    ("yoco_late_dead", SCHED, "bool YocoPlan::late_dead(unsigned row, unsigned count) const {",
     "}", None, 0),
]

GLOBAL_BLOCKS = ["define_step_max_slots", "define_prefill_ring_tokens", "engine_status_enum",
                 "define_inline_max_bytes", "define_rdma_links", "define_rdma_world_size",
                 "define_tag_op_inline", "transport_status_enum",
                 "inline_state_struct", "inline_exchange_struct"]
GATHER_CONST_BLOCKS = ["const_max_rows", "const_kqlora", "const_attn_batch_rows",
                       "const_gather_bytes"]
XPORT_BLOCKS = ["tag_field_masks", "tag_encode", "tag_decode", "inline_init", "inline_accept",
                "inline_ready", "inline_consume"]
RUNTIME_CONST_BLOCKS = ["const_pick_bytes", "const_inline_picks", "const_spec_batch_rows",
                        "const_spec_slots"]


def extract(path, start_marker, end_marker, must_follow, extra):
    lines = path.read_text().splitlines()
    first = None
    for i, line in enumerate(lines):
        if start_marker not in line:
            continue
        if must_follow is not None and (i + 1 >= len(lines) or must_follow not in lines[i + 1]):
            continue
        first = i
        break
    if first is None:
        raise SystemExit(f"{path}: start marker not found: {start_marker!r}")
    if end_marker is None:
        last = first
    elif end_marker == "}":
        last = None
        for j in range(first, len(lines)):
            if lines[j] == "}":
                last = j
                break
        if last is None:
            raise SystemExit(f"{path}: closing brace not found after {start_marker!r}")
    else:
        last = None
        for j in range(first, len(lines)):
            if end_marker in lines[j]:
                last = j
                break
        if last is None:
            raise SystemExit(f"{path}: end marker not found: {end_marker!r}")
    last += extra
    return first, lines[first:last + 1]


def esc(text):
    return text.replace("\\", "\\\\").replace('"', '\\"').replace("\n", "\\n")


def main():
    bodies, records = {}, []
    for name, path, start, end, follow, extra in BLOCKS:
        first, block = extract(path, start, end, follow, extra)
        text = "\n".join(block) + "\n"
        bodies[name] = text
        records.append((name, str(path), first + 1, len(block), text))
        digest = hashlib.sha256(text.encode()).hexdigest()
        print(f"{digest}  {name:28s} {path}:{first + 1}+{len(block)}", file=sys.stderr)

    out = ["// GENERATED by tests/extract_sources.py -- do not edit by hand.",
           "#pragma once",
           '#include "../engine_stub.hpp"',
           "#include <cstddef>",
           "#include <cstdint>",
           "#include <cstdlib>",
           "#include <cstring>",
           "#include <string>",
           "#include <unordered_map>",
           "",
           "struct ExtractRecord {",
           "    const char *name;",
           "    const char *origin;",
           "    unsigned first_line;  // 1-based",
           "    unsigned line_count;",
           "    const char *text;",
           "};",
           "",
           "inline const ExtractRecord kExtracts[] = {"]
    for name, origin, first_line, count, text in records:
        out.append(f'    {{"{name}", "{esc(origin)}", {first_line}u, {count}u, "{esc(text)}"}},')
    out.append("};")
    out.append(f"inline constexpr unsigned kExtractCount = {len(records)}u;")
    out.append("")

    def emit(name, indent=""):
        for line in bodies[name].splitlines():
            out.append((indent + line) if line else "")

    for name in GLOBAL_BLOCKS:
        emit(name)
        out.append("")

    out.append("namespace hm_xport {")
    for name in XPORT_BLOCKS:
        emit(name)
        out.append("")
    out.append("}  // namespace hm_xport")
    out.append("")

    out.append("namespace hm_gather_consts {")
    for name in GATHER_CONST_BLOCKS:
        emit(name)
    out.append("}  // namespace hm_gather_consts")
    out.append("")

    out.append("namespace hm_collective {")
    out.append("using namespace hm_gather_consts;")
    out.append("")
    out.append("// The local table validation of allgather_index_chunk, verbatim.")
    out.append("static hm_engine_status_t gather_tables_valid(")
    out.append("    const size_t offsets[HM_RDMA_WORLD_SIZE], const size_t bytes[HM_RDMA_WORLD_SIZE]) {")
    emit("gather_table_validation")
    out.append("    return HM_ENGINE_OK;")
    out.append("}")
    out.append("}  // namespace hm_collective")
    out.append("")

    out.append("namespace hm_yoco {")
    for name in ("const_klayers", "const_kwindow", "const_compact_index_layer",
                 "const_prefix_targets"):
        emit(name)
    out.append("")
    out.append("// Only the members late_dead reads, and only the accessibility is relaxed")
    out.append("// (public here so the probe can populate them). late_dead itself is verbatim.")
    out.append("struct YocoPlan {")
    emit("yoco_active")
    emit("yoco_begin")
    emit("yoco_late_dead_decl")
    emit("yoco_private_members")
    out.append("};")
    out.append("")
    emit("yoco_late_dead")
    out.append("}  // namespace hm_yoco")
    out.append("")

    out.append("namespace hm_runtime_consts {")
    for name in RUNTIME_CONST_BLOCKS:
        emit(name)
    out.append("}  // namespace hm_runtime_consts")
    out.append("")

    out.append("using namespace hmrt;")
    out.append("using namespace hm_runtime_consts;")
    out.append("")
    out.append("namespace hm_common {")
    emit("engine_constants")
    out.append("")
    out.append("struct ReadinessCfg { uint32_t qps_per_peer; };")
    out.append("")
    out.append("// The barrier rejection predicates, verbatim from engine.cpp.")
    out.append("static hm_engine_status_t preflight_reject(const uint32_t peer[2], "
               "uint32_t mode_bits) {")
    emit("preflight_reject", "    ")
    out.append("    return HM_ENGINE_OK;")
    out.append("}")
    out.append("")
    out.append("static hm_engine_status_t readiness_reject(const uint32_t ph[5], "
               "const ReadinessCfg &cfg, uint32_t signature) {")
    emit("readiness_reject", "    ")
    out.append("    return HM_ENGINE_OK;")
    out.append("}")
    out.append("}  // namespace hm_common")
    out.append("")

    out.append("namespace hm_prefix {")
    out.append("using namespace hm_common;")
    out.append("")
    emit("preflight_mode_pinned")
    out.append("")
    emit("readiness_signature_pinned")
    out.append("}  // namespace hm_prefix")
    out.append("")

    out.append("namespace hm_fixed {")
    out.append("using namespace hm_common;")
    out.append("")
    emit("preflight_mode_fixed")
    out.append("")
    emit("readiness_signature_fixed")
    out.append("}  // namespace hm_fixed")
    out.append("")

    out.append("namespace hm_barrier {")
    out.append("using namespace hm_common;")
    out.append("")
    out.append("// The preflight record construction, verbatim, compiled so the record length")
    out.append("// and the patched static_assert are checked by the compiler and at run time.")
    out.append("static uint32_t preflight_record_pinned(const Engine &e) {")
    out.append("    using namespace hm_prefix;")
    out.append("    hm_rdma_inline_exchange_t ex{};")
    emit("barrier_record_pinned")
    out.append("    return ex.length;")
    out.append("}")
    out.append("")
    out.append("static uint32_t preflight_record_fixed(const Engine &e) {")
    out.append("    using namespace hm_fixed;")
    out.append("    hm_rdma_inline_exchange_t ex{};")
    emit("barrier_record_fixed")
    out.append("    return ex.length;")
    out.append("}")
    out.append("}  // namespace hm_barrier")
    out.append("")
    out.append(f'inline const char *const kBarrierRecordPinned = "{esc(bodies["barrier_record_pinned"])}";')
    out.append(f'inline const char *const kBarrierRecordFixed = "{esc(bodies["barrier_record_fixed"])}";')
    out.append("")

    target = WORK / "tests/generated/sources.hpp"
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(out) + "\n")
    print(f"wrote {target} ({target.stat().st_size} bytes)", file=sys.stderr)


if __name__ == "__main__":
    main()
