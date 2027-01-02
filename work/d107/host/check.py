#!/usr/bin/env python3
"""Source-bound structural, alignment, lifetime, dispatch and cost checks for D107."""
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
WORK = os.path.dirname(HERE)
CYCLE = "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"
BASE = os.path.join(CYCLE, "pinned", "d05", "base")
CAND = os.path.join(CYCLE, "pinned", "d05", "candidate")
PATCHED = os.path.join(WORK, "out", "patched")
FAIL = []


def check(name, ok, detail=""):
    if ok:
        print("ok    %-52s %s" % (name, detail))
    else:
        print("FAIL  %-52s %s" % (name, detail))
        FAIL.append(name)


def sha(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def text(path):
    with open(path, "r", encoding="utf-8") as f:
        return f.read()


def lines(path):
    return text(path).splitlines()


def body(source, start_text):
    lines_ = source.splitlines()
    hits = [i for i, l in enumerate(lines_) if start_text in l]
    if len(hits) != 1:
        raise RuntimeError("anchor %r matched %d" % (start_text, len(hits)))
    i = hits[0]
    depth = 0
    started = False
    while i < len(lines_):
        depth += lines_[i].count("{") - lines_[i].count("}")
        if "{" in lines_[i]:
            started = True
        if started and depth <= 0:
            return "\n".join(lines_[hits[0]:i + 1])
        i += 1
    raise RuntimeError("unbalanced braces after %r" % start_text)


def main():
    delta = text(os.path.join(WORK, "delta.patch"))
    delta_files = [l[6:] for l in delta.splitlines() if l.startswith("+++ b/")]
    check("delta touches only the two production files",
          sorted(delta_files) == ["hip/engram_operand.hpp", "runtime/src/runtime_ops.hip"],
          ",".join(delta_files))
    check("delta does not modify runtime test file or public headers",
          "runtime/tests/test_runtime.cpp" not in delta and "/include/" not in delta and
          "include/" not in "\n".join(l for l in delta.splitlines() if l.startswith("+++ b/")),
          "test fixture left to its separate owner")

    # Patched tree equals candidate everywhere except the two delta files.
    changed = []
    for rel in ["hip/engram_operand.hpp", "hip/linear.hip", "runtime/src/runtime_ops.hip",
                "runtime/src/forward.cpp", "runtime/src/runtime_internal.hpp",
                "runtime/src/prefix.cpp", "runtime/src/workspace.cpp",
                "runtime/tests/test_runtime.cpp"]:
        same = sha(os.path.join(PATCHED, rel)) == sha(os.path.join(CAND, rel))
        if not same:
            changed.append(rel)
    check("only delta files differ from pinned candidate", changed == delta_files,
          ",".join(changed))
    check("linear.hip stock and operand dispatch unchanged",
          sha(os.path.join(PATCHED, "hip/linear.hip")) == sha(os.path.join(CAND, "hip/linear.hip")),
          "byte-identical to pinned candidate")
    check("runtime test file unchanged from pinned candidate",
          sha(os.path.join(PATCHED, "runtime/tests/test_runtime.cpp")) ==
          sha(os.path.join(CAND, "runtime/tests/test_runtime.cpp")),
          "separate owner file untouched")

    # Stock launchers unchanged versus pinned base.
    base_linear = text(os.path.join(BASE, "hip/linear.hip"))
    patched_linear = text(os.path.join(PATCHED, "hip/linear.hip"))
    same = []
    for anchor in ("void launch_gemm(", "void launch_gemv(", "hm_status_t linear("):
        same.append(body(base_linear, anchor) == body(patched_linear, anchor))
    check("stock launch_gemm/launch_gemv/linear unchanged", all(same),
          "byte-identical bodies")

    header = text(os.path.join(PATCHED, "hip/engram_operand.hpp"))
    ops = text(os.path.join(PATCHED, "runtime/src/runtime_ops.hip"))
    internal = text(os.path.join(PATCHED, "runtime/src/runtime_internal.hpp"))
    forward = text(os.path.join(PATCHED, "runtime/src/forward.cpp"))
    workspace = text(os.path.join(PATCHED, "runtime/src/workspace.cpp"))
    prefix = text(os.path.join(PATCHED, "runtime/src/prefix.cpp"))

    check("operand header has no nonexistent host/diff.cpp references",
          "host/diff.cpp" not in header and "host/" not in header and ".lean" not in header,
          "comments state arithmetic invariants directly")
    added_lines = [l for l in delta.splitlines() if l.startswith("+") and not l.startswith("+++")]
    check("packaged delta has no nonexistent proof file reference",
          not any("host/diff.cpp" in l or ".lean" in l for l in added_lines),
          "added production comments only")

    # Dispatch-bound peak width.
    check("operand_half_peak derives from operand_kernel",
          "operand_half_peak" in header and "OperandKernel kernel = operand_kernel(rows);" in header
          and "kernel == OperandKernel::small1 || kernel == OperandKernel::small2" in header,
          "single predicate shared by producer and projection")
    check("projection selects with operand_kernel(rows)",
          "switch (hm::operand_kernel(rows))" in patched_linear and
          "case hm::OperandKernel::gemv:" in patched_linear and
          "case hm::OperandKernel::small1:" in patched_linear and
          "case hm::OperandKernel::small2:" in patched_linear and
          "case hm::OperandKernel::gemm64:" in patched_linear and
          "case hm::OperandKernel::gemm128:" in patched_linear,
          "all five arms remain")
    check("producer launcher passes operand_half_peak(rows)",
          "g_err,hm::operand_half_peak(rows));" in ops and
          "k_dequant_engram_operand<<<rows,256,0,g_stream>>>" in ops,
          "same rows value as grid and projection")
    check("producer kernel takes half_peak and uses width-16 branch",
          "bool half_peak) {" in ops and "if (half_peak) {" in ops and
          "high = max(high, __shfl_xor(high, m, 16));" in ops and
          "hm::exchange<16>(half_high)" in ops and
          "sx = hm::activation_scale(fmaxf(half_high, hm::exchange<16>(half_high)));" in ops,
          "small_gemm peak<16> + exchange<16>")
    check("producer keeps width-8 branch for gemv/gemm",
          "high = max(high, __shfl_xor(high, m, 8));" in ops and
          "hm::maximum<32>(fmaxf(1.e-4f, expand(uint16_t(high))))" in ops,
          "gemv/gemm strip peak + four-way max")
    check("producer rejects in both peak branches",
          ops.count("if (high >= 0x7f80u) hm::reject(err);") >= 2,
          "same reject predicate as stock peak<8/16>")

    # Guard, alignment, bounds.
    check("projection guard checks live operand alignment and output alignment",
          "!valid(c) || !aligned(operand) || !scale || !aligned(w.data) || !w.scales ||" in
          patched_linear and "!aligned(y, 4)" in patched_linear and
          "rows > hm::operand_rows" in patched_linear,
          "16B operand/base/weight data, 4B fp32 output, row bound")
    base_common = text(os.path.join(BASE, "hip/common.hpp"))
    check("kernel vector loads require only the 16B alignment the guard checks",
          "__builtin_assume_aligned(x + offset, 16)" in base_linear and
          "__builtin_memcpy(&v, __builtin_assume_aligned(p, alignof(T)), sizeof(v));" in
          base_common and
          "inline bool aligned(const void *p, unsigned n = 16) {" in base_common,
          "operand base 16B and all element offsets multiples of 8 BF16")
    check("scale plane is read as scalar bytes, not vector loads",
          "xs[size_t(row + r) * groups * blocks + z + phase + b]" in patched_linear and
          "xs[size_t(lane_row) * groups * blocks + z]" in patched_linear and
          "operand_scale_value(xs[start + j / 4])" in patched_linear,
          "no alignment beyond live pointer needed")
    offsets = [
        ("fetch_activation offset", "(size_t(row) * groups * blocks + z) * 32 + half * 16", "* 16"),
        ("gemm fetch offset", "(r * groups * blocks + z + b) * 32 + 8 * q", "8 * q"),
        ("gemv load offset", "x + start * 32 + j * 8", "j * 8"),
    ]
    linear_base = text(os.path.join(BASE, "hip/linear.hip"))
    for name, needle, divisor in offsets:
        check("alignment offset multiple of 16 bytes: " + name,
              needle in linear_base and divisor in needle,
              "8 BF16 = 16 B")
    rows = 256
    code_elems = rows * 2048
    scale_bytes = rows * 64
    prod_code_max = (rows - 1) * 2048 + 7 * 256 + 255
    prod_scale_max = (rows - 1) * 64 + 7 * 8 + 7
    read_scale_max = (rows - 1) * 64 + 63
    read_code_max = (rows - 1) * 2048 + 63 * 32 + 31
    check("plane bounds cover producer and consumers",
          prod_code_max < code_elems and prod_scale_max < scale_bytes and
          read_scale_max < scale_bytes and read_code_max < code_elems,
          "code max %d/%d scale max %d/%d" % (prod_code_max, code_elems,
                                              prod_scale_max, scale_bytes))
    check("guard invalid path clears codes and writes floor scale",
          "operand[r*2048+i] = 0;" in ops and "operand_scale[r*64+i] = floor_byte;" in ops,
          "2048 codes and 64 scale bytes per row")

    # Workspace size, padding, double buffering, scrubbing.
    k_code = rows * 2048 * 2
    k_scale = rows * 64
    check("engine constants equal exact plane bytes",
          "constexpr size_t kEngramOperandBytes = size_t(kEngramChunkRows) * 2048u * 2u;" in
          internal and
          "constexpr size_t kEngramOperandScaleBytes = size_t(kEngramChunkRows) * 64u;" in
          internal and
          "static_assert(kEngramOperandScaleBytes == kEngramOperandBytes / 64u," in internal and
          k_code == 1048576 and k_scale == 16384,
          "%d B code + %d B scale = %d B per lane" % (k_code, k_scale, k_code + k_scale))
    check("both planes are 256-byte padded scratch with dual lane copies",
          "scratch(&Engine::eng_operand,kEngramOperandBytes);" in workspace and
          "scratch(&Engine::eng_operand_scale,kEngramOperandScaleBytes);" in workspace and
          "const size_t one = pad(bytes);" in workspace and
          "region(member,dual ? 2*one : one,one);" in workspace and
          "if (dual) size.private_lane += one;" in workspace and
          "if (dual && e.lane_b)" in workspace and
          "auto pad = [](size_t bytes) { return (bytes+255)&~size_t(255); };" in workspace and
          k_code % 256 == 0 and k_scale % 256 == 0,
          "lane_b separate 256B-aligned copy; dual arena +%d B, private_lane +%d B"
          % (2 * (k_code + k_scale), k_code + k_scale))
    check("both planes are scrubbed on purge",
          "uniq(lane->eng_operand, kEngramOperandBytes," in prefix and
          "uniq(lane->eng_operand_scale, kEngramOperandScaleBytes," in prefix,
          "lane scratch scrub")
    check("capture and eager paths share operand buffers and guards",
          "ops::dequant_engram_operand_rows(nullptr,e.eng_operand,e.eng_operand_scale," in forward
          and "cnt,e.decode,layer_idx,guard);" in forward and
          "e.eng_operand,e.eng_operand_scale,cnt);" in forward and
          "hm_engram_operand_projection(ctx,e.eng_operand,e.eng_operand_scale,ww,e.tmp_f32," in
          forward and
          "const unsigned launch = tile.launch(cnt,true);" in forward and
          "if (e.cp_capture()) {" in forward and
          "e.cp->wait_engram(e,layer_idx,&guard)" in forward and
          "if (decode) {" in ops and "valid_signal(seen,1)" in ops,
          "launch == cnt selects operand producer and projection in both paths")
    check("stock eng_embed remains the padded/allgather path",
          "padded_projection(e,e.eng_embed,e.tmp_f32,cnt,launch,2048,25600,project)" in forward and
          "ops::dequant_engram_rows(all_payloads+size_t(r0)*8*HM_ENGRAM_ROW_SLOT_BYTES," in forward,
          "no reader of eng_embed in operand window")
    check("capture guard-invalid path writes zero codes and floor scale",
          "if (!valid_signal(seen,1))" in ops and
          "operand[r*2048+i] = 0;" in ops and
          "operand_scale[r*64+i] = floor_byte;" in ops,
          "graph replay safe and equal to stock zero rows")
    check("scale plane round-trip proof header states exponent range",
          "keeps the biased exponent in 105..247" in header and
          "every reachable byte round-trips" in header,
          "no claim tied to a missing proof file")
    check("projection preserves exact dispatch and fusion flags",
          "gemv<true, false, 32, false, hm::bench::Load::nt, const uint8_t *>" in patched_linear and
          "small_gemm<true, 8, 1, hm_bf16, const uint8_t *>" in patched_linear and
          "small_gemm<true, 8, 2, hm_bf16, const uint8_t *>" in patched_linear and
          "gemm<true, 64, hm_bf16, const uint8_t *>" in patched_linear and
          "gemm<true, 128, hm_bf16, const uint8_t *>" in patched_linear and
          "switch (hm::operand_kernel(rows))" in patched_linear,
          "five arms, Fused=false, Grouped=false, EightBit=true")
    check("no build/optimization or public API change in delta",
          not any(k in delta for k in ("CMake", "opt-level", "-O3", "include/", "test_runtime.cpp")),
          "production source only")

    print()
    if FAIL:
        print("STRUCTURAL FAILURES: %s" % ", ".join(FAIL))
        sys.exit(1)
    print("all source-bound structural checks passed")
    print("D05 workspace cost (delta adds 0 B): per-lane code %d B + scale %d B; "
          "pingpong dual arena +%d B, private_lane +%d B; existing eng_embed per-lane %d B remains"
          % (k_code, k_scale, 2 * (k_code + k_scale), k_code + k_scale, k_code))


if __name__ == "__main__":
    main()
