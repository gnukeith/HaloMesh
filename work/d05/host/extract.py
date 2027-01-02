#!/usr/bin/env python3
"""Extract verbatim text from the D05 candidate and from read-only reference-v8.

Every range is copied byte for byte between two unique anchor lines. The
manifest records the source SHA-256, the resolved line range and the SHA-256 of
the extracted text, so a reviewer can re-derive it without trusting this script.
An anchor that is missing or ambiguous fails the run.
"""
import hashlib, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
CAND = os.path.join(HERE, "..", "proto")
V8 = "/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels"
OUT = os.path.join(HERE, "..", "out")

# (output, root, source, start anchor, start offset, end anchor, end offset, what)
# Offsets are relative to the anchor line and inclusive.
RANGES = [
    # ---- candidate: shipped operand branches -------------------------------
    ("cand_gemv.inc", CAND, "hip/linear.hip",
     "            Eight v = load<Eight>(x + start * 32 + j * 8);", 1,
     "                quant_strip(a[j / 4], j % 4, v, err);", 0,
     "gemv conversion, stock and operand branches"),
    ("cand_small.inc", CAND, "hip/linear.hip",
     "            float sx;", 0,
     "                for (int i = 0; i < 16; i++) a[i] = round_e4m3(expand(a[i]) * inv);", 1,
     "small_gemm conversion, stock and operand branches"),
    ("cand_gemm.inc", CAND, "hip/linear.hip",
     "                    if constexpr (sizeof...(Operand)) {", 0,
     "                    a[b].data.put_strip(r, q, v);", 0,
     "gemm conversion, stock and operand branches"),
    ("cand_producer.inc", CAND, "runtime/src/runtime_ops.hip",
     "__global__ void k_dequant_engram_operand(const uint8_t *payload, uint16_t *operand,", 0,
     "__global__ void k_engram_gate(const uint16_t *x, const uint16_t *kv, const uint16_t *qw,", -1,
     "operand producer kernel"),
    # ---- reference-v8: stock text the candidate must match ------------------
    ("v8_common.inc", V8, "hip/common.hpp",
     "__device__ inline void reject(uint32_t *err, hm_status_t code = HM_NONFINITE) {", 0,
     "__device__ inline void store(void *y, hm_dtype_t type, size_t i, float v, uint32_t *err) {", -1,
     "hm::reject"),
    ("v8_fragment.inc", V8, "hip/common.hpp",
     "using BfFragment = short __attribute__((ext_vector_type(16)));", 0,
     "// Each strip stores eight BF16 values per row.", -1,
     "BfFragment and other_half"),
    ("v8_types.inc", V8, "hip/linear.hip",
     "using Eight = unsigned short __attribute__((ext_vector_type(8)));", 0,
     "// Internal launch arguments keep all base fields accessible.", -1,
     "Eight Fragment Acc Words4 Pair"),
    ("v8_peak.inc", V8, "hip/linear.hip",
     "template <int Count, class Vector> __device__ inline float peak(Vector v, uint32_t *err) {", 0,
     "constexpr unsigned gemv_capacity = 160;", -1,
     "peak"),
    ("v8_group.inc", V8, "hip/linear.hip",
     "constexpr unsigned gemv_capacity = 160;", 0,
     "// LLVM folds adjacent fmaf calls on widened FP16 back to dot2acc.", -1,
     "gemv_capacity and Group"),
    ("v8_quant_strip.inc", V8, "hip/linear.hip",
     "template <bool Shuffle = false>", 0,
     "// Eight waves amortize the long activation row over twice as many outputs.", -1,
     "quant_strip"),
    ("v8_small.inc", V8, "hip/linear.hip",
     "            Fragment a = b ? fetch_activation(x, row + b * 16 + lane, half, m, blocks, z, groups)", 2,
     "            for (int i = 0; i < 16; i++) a[i] = round_e4m3(expand(a[i]) * inv);", 0,
     "small_gemm stock conversion"),
    ("v8_gemm.inc", V8, "hip/linear.hip",
     "                    float high = peak<8>(v, err);", 0,
     "                    a[b].data.put_strip(r, q, v);", 0,
     "gemm stock conversion"),
    ("v8_fetch_off.inc", V8, "hip/linear.hip",
     "        size_t offset = (size_t(row) * groups * blocks + z) * 32 + half * 16;", 0,
     "        size_t offset = (size_t(row) * groups * blocks + z) * 32 + half * 16;", 0,
     "fetch_activation plane offset"),
    ("v8_gemm_off.inc", V8, "hip/linear.hip",
     "                size_t off = (r * groups * blocks + z + b) * 32 + 8 * q;", 0,
     "                size_t off = (r * groups * blocks + z + b) * 32 + 8 * q;", 0,
     "gemm fetch_panel plane offset"),
    ("v8_producer.inc", V8, "runtime/src/runtime_ops.hip",
     "__global__ void k_dequant_engram(const uint8_t *payload, uint16_t *out, const DecodeState *decode,", 0,
     "__global__ void k_engram_gate(const uint16_t *x, const uint16_t *kv, const uint16_t *qw,", -1,
     "stock producer kernel"),
    ("v8_ops_helpers.inc", V8, "runtime/src/runtime_ops.hip",
     "__device__ __forceinline__ uint32_t bits(float x) {", 0,
     "__device__ __forceinline__ uint8_t encode4(float x) {", -1,
     "ops bits real expand bf16 e8m0 fp8"),
    # ---- candidate: shape guard, chunk walk and slice ----------------------
    ("cand_guard.inc", CAND, "hip/linear.hip",
     "    if (!valid(c) || !aligned(operand) || !scale || !aligned(w.data) || !w.scales ||", 0,
     "    constexpr unsigned n = hm::operand_n, blocks = hm::operand_k / 32;", -1,
     "operand entry guard"),
    ("cand_slice.inc", CAND, "runtime/src/runtime_internal.hpp",
     "struct ProjectionSlice {", 0,
     "// Physical cuts stay on the absolute 4096 grid, including after a cache hit.", -1,
     "ProjectionSlice launch and tile"),
    ("cand_tile.inc", CAND, "runtime/src/forward.cpp",
     "        const auto tile = source.tile(r0,chunk);", 0,
     "        const auto tile = source.tile(r0,chunk);", 0,
     "apply_engram tile"),
    ("cand_cnt.inc", CAND, "runtime/src/forward.cpp",
     "        const bool use_ag = engram_ag::eligible(", -1,
     "        const bool use_ag = engram_ag::eligible(", -1,
     "apply_engram chunk count"),
    ("cand_launch.inc", CAND, "runtime/src/forward.cpp",
     "        // Guarded selection: the operand plane serves the unpadded projection", 5,
     "        // Guarded selection: the operand plane serves the unpadded projection", 5,
     "apply_engram guarded launch count"),
    ("v8_util.inc", V8, "hip/common.hpp",
     "inline bool aligned(const void *p, unsigned n = 16) {", 0,
     "__device__ inline void reject(uint32_t *err, hm_status_t code = HM_NONFINITE) {", -1,
     "aligned overlaps valid_output valid"),
    ("v8_valid_signal.inc", V8, "runtime/src/pipeline.hpp",
     "inline bool valid_signal(uint64_t value, uint64_t expected) {", 0,
     "struct PipeSignals {", -1,
     "valid_signal"),
]

WHOLE = [
    ("(included directly)", CAND, "hip/engram_operand.hpp", "operand header"),
    ("(included directly)", V8, "hip/formats.hpp", "formats"),
    ("(included directly)", V8, "include/halomesh_kernels.h", "kernel API"),
]

# Stock launch rules, derived mechanically from the launcher text. The three
# conditions are copied verbatim; the template arguments on the launch lines
# they guard are read from the same source and asserted.
RULES = [
    ("    unsigned cols = gemm_cols(m, n);", "cols", None),
    ("            if (blocks >= 64 && m <= 32)", "waves", "small_gemm<EightBit, "),
    ("        if (m > 16)", "bands", "launch_small.template operator()<"),
    ("    if (blocks < 32)", "lanes", "run.template operator()<"),
]


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def load(root, rel):
    path = os.path.join(root, rel)
    with open(path, "r", encoding="utf-8") as f:
        return path, f.readlines()


def anchor(lines, text, path):
    hits = [i for i, l in enumerate(lines) if text in l]
    if len(hits) != 1:
        sys.exit("anchor %r matched %d lines in %s" % (text, len(hits), path))
    return hits[0]


def main():
    os.makedirs(OUT, exist_ok=True)
    man, src = [], {}
    for out, root, rel, s_text, s_off, e_text, e_off, what in RANGES:
        path, lines = load(root, rel)
        src.setdefault((root, rel), sha(path))
        lo = anchor(lines, s_text, path) + s_off
        hi = anchor(lines, e_text, path) + e_off
        if hi < lo:
            sys.exit("empty range for %s" % out)
        text = "".join(lines[lo:hi + 1])
        if not text.endswith("\n"):
            text += "\n"
        with open(os.path.join(OUT, out), "w", encoding="utf-8") as f:
            f.write("// ---- %s:%d-%d  %s\n%s" % (rel, lo + 1, hi + 1, what, text))
        man.append("%-20s %-28s %5d-%-5d %-42s src=%s out=%s"
                   % (out, rel, lo + 1, hi + 1, what, src[(root, rel)][:16],
                      hashlib.sha256(text.encode()).hexdigest()[:16]))

    # Stock rules: locate each condition, then read the guarded launch lines.
    path, lines = load(V8, "hip/linear.hip")
    src.setdefault((V8, "hip/linear.hip"), sha(path))
    got = {}
    for text, key, needle in RULES:
        i = anchor(lines, text, path)
        if needle is None:
            got[key] = (i, text.strip(), None)
            continue
        # The first guarded launch is the true branch, the second is the false
        # branch; both template arguments are read from the source text.
        vals = []
        for line in lines[i + 1:i + 16]:
            if needle in line:
                tail = line.split(needle, 1)[1]
                digits = ""
                for c in tail:
                    if not c.isdigit():
                        break
                    digits += c
                vals.append(int(digits))
            if len(vals) == 2:
                break
        if len(vals) != 2:
            sys.exit("could not read both branches of %r" % text)
        got[key] = (i, text.strip(), vals)
    rules = [
        "// Derived from hip/linear.hip launch_gemm/launch_gemv. Conditions are",
        "// verbatim; the two branch values are the template arguments read from",
        "// the guarded launch lines at the offsets in out/manifest.txt.",
        "struct StockRules { unsigned cols, lanes, waves, bands; };",
        "static StockRules stock_rules(unsigned m, unsigned n, unsigned blocks) {",
        "    StockRules r{};",
        "    unsigned cols = gemm_cols(m, n);",
        "    r.cols = cols;",
        "    if (blocks < 32) r.lanes = %d; else r.lanes = %d;"
        % (got["lanes"][2][0], got["lanes"][2][1]),
        "    if (cols == 16) {",
        "        if (blocks >= 64 && m <= 32) r.waves = %d; else r.waves = %d;"
        % (got["waves"][2][0], got["waves"][2][1]),
        "        if (m > 16) r.bands = %d; else r.bands = %d;"
        % (got["bands"][2][0], got["bands"][2][1]),
        "    }",
        "    return r;",
        "}",
    ]
    with open(os.path.join(OUT, "v8_stock_rules.inc"), "w", encoding="utf-8") as f:
        f.write("\n".join(rules) + "\n")
    man.append("%-20s %-28s derived  %-42s src=%s"
               % ("v8_stock_rules.inc", "hip/linear.hip",
                  "launch_gemm/launch_gemv conditions and branch values",
                  src[(V8, "hip/linear.hip")][:16]))
    for key, val in got.items():
        man.append("    rule %-6s line %-5d %r %s"
                   % (key, val[0] + 1, val[1], val[2:] if len(val) > 2 else ""))

    for label, root, rel, what in WHOLE:
        man.append("%-20s %-28s WHOLE   %-42s sha256=%s"
                   % (label, rel, what, sha(os.path.join(root, rel))))
    with open(os.path.join(OUT, "manifest.txt"), "w", encoding="utf-8") as f:
        f.write("\n".join(man) + "\n")
    print("\n".join(man))


if __name__ == "__main__":
    main()
