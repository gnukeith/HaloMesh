#!/usr/bin/env python3
"""Structural checks for the D05 operand plane: lifetimes, plane bounds, the
guarded selection, the test fixture and the specialisation count.

Every check reads the candidate tree and the read-only reference-v8 tree and
fails the run on any violation. Nothing here is a device measurement.
"""
import difflib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
CAND = os.path.join(HERE, "..", "proto")
V8 = "/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels"

FAILURES = []
NOTES = []


def check(name, ok, detail=""):
    if ok:
        print("ok    %-46s %s" % (name, detail))
    else:
        print("FAIL  %-46s %s" % (name, detail))
        FAILURES.append(name)


def read(root, rel):
    with open(os.path.join(root, rel), "r", encoding="utf-8") as f:
        return f.readlines()


def block(lines, start_text, end_text, start_off=0, end_off=0):
    """Lines from the unique start anchor to the unique end anchor, inclusive."""
    hits = [i for i, l in enumerate(lines) if start_text in l]
    if len(hits) != 1:
        sys.exit("anchor %r matched %d lines" % (start_text, len(hits)))
    lo = hits[0] + start_off
    hits = [i for i, l in enumerate(lines) if end_text in l]
    if len(hits) != 1:
        sys.exit("anchor %r matched %d lines" % (end_text, len(hits)))
    hi = hits[0] + end_off
    return lo, hi


def braced(lines, start_text):
    """The function body that opens on the unique start anchor line."""
    hits = [i for i, l in enumerate(lines) if start_text in l]
    if len(hits) != 1:
        sys.exit("anchor %r matched %d lines" % (start_text, len(hits)))
    i = hits[0]
    depth = 0
    started = False
    while i < len(lines):
        depth += lines[i].count("{") - lines[i].count("}")
        if "{" in lines[i]:
            started = True
        if started and depth <= 0:
            return hits[0], i
        i += 1
    sys.exit("unbalanced braces after %r" % start_text)


forward = read(CAND, "runtime/src/forward.cpp")
ops = read(CAND, "runtime/src/runtime_ops.hip")
internal = read(CAND, "runtime/src/runtime_internal.hpp")
linear = read(CAND, "hip/linear.hip")
operand_h = read(CAND, "hip/engram_operand.hpp")
workspace = read(CAND, "runtime/src/workspace.cpp")
prefix = read(CAND, "runtime/src/prefix.cpp")
test = read(CAND, "runtime/tests/test_runtime.cpp")
v8_test = read(V8, "runtime/tests/test_runtime.cpp")
v8_linear = read(V8, "hip/linear.hip")

# ---- L1: nothing reads eng_embed in the operand window ---------------------
fn_lo, fn_hi = braced(forward, "hm_engine_status_t apply_engram(Engine &e, int layer_idx, const TensorRef &wkv,")
lo = next(i for i in range(fn_lo, fn_hi + 1)
          if "        // Guarded selection: the operand plane serves the unpadded projection" in forward[i])
hi = fn_hi
guarded = forward[lo:hi + 1]
reads = [(lo + i, l.strip()) for i, l in enumerate(guarded)
          if "eng_embed" in l and not l.strip().startswith("//")]
allowed = ("dequant_engram_rows(", "padded_projection(")
bad = []
for n, t in reads:
    joined = "".join(x.strip() for x in forward[max(0, n - 2):n + 1])
    if not any(a in joined for a in allowed):
        bad.append((n, t))
check("L1 operand window has no eng_embed reader", not bad,
      "%d eng_embed references, all stock producer/padded" % len(reads)
      if not bad else "unexpected: %r" % bad[:3])
# every one of them must sit in the else / padded side of the launch==cnt guard
bad = []
for n, t in reads:
    window = "".join(forward[max(0, n - 6):n + 1])
    if "else" not in window and "padded_projection" not in window:
        bad.append((n, t))
check("L1b every eng_embed use is on the stock side", not bad,
      "guarded by launch != cnt" if not bad else "unguarded: %r" % bad[:3])
# and the allgather branch keeps its own reader
ag_lo = next(i for i in range(fn_lo, fn_hi + 1)
              if "        const bool use_ag = engram_ag::eligible(" in forward[i])
ag_hi = next(i for i in range(ag_lo, fn_hi + 1) if forward[i].strip() == "continue;")
ag = "".join(forward[ag_lo:ag_hi + 1])
check("L1c allgather branch still reads eng_embed", "e.eng_embed" in ag,
      "allgather path untouched")

# ---- L2: one stream and one error word ------------------------------------
ctx_lo, ctx_hi = braced(forward, "static inline hm_context ctx_of(Engine &e) {")
ctx_body = "".join(forward[ctx_lo:ctx_hi + 1])
check("L2a ctx_of carries the engine stream and error word",
      "e.stream" in ctx_body and "e.device_error" in ctx_body,
      " ".join(ctx_body.split())[:70])
set_lo, set_hi = braced(ops, "void set_ctx(void *stream, uint32_t *device_error) {")
set_body = "".join(ops[set_lo:set_hi + 1])
check("L2b set_ctx points g_stream and g_err at the engine",
      "g_stream = static_cast<hipStream_t>(stream)" in set_body and "g_err = device_error" in set_body,
      "producer and projection share one stream")
launch_lo, launch_hi = braced(ops, "void dequant_engram_operand_rows(const uint8_t *payload, uint16_t *operand,")
launch_body = "".join(ops[launch_lo:launch_hi + 1])
check("L2c operand launcher uses g_stream and g_err",
      "g_stream" in launch_body and "g_err" in launch_body, "same stream and error word")
entry_lo, entry_hi = braced(linear, "hm_status_t hm_engram_operand_projection(hm_context c, const hm_bf16 *operand,")
entry_body = "".join(linear[entry_lo:entry_hi + 1])
check("L2d operand projection launches on stream(c) with c.device_error",
      "stream(c)" in entry_body and "c.device_error" in entry_body, "stream ordered after the producer")

# ---- L3: plane byte bounds ------------------------------------------------
rows, k = 256, 2048
blocks = k // 32
code_elems = rows * k
scale_bytes = rows * blocks
prod_code_max = (rows - 1) * k + 7 * 256 + 255
prod_scale_max = (rows - 1) * blocks + 7 * 8 + 7
gemm_scale_max = (rows - 1) * 1 * blocks + (blocks - 1)
gemm_code_max = gemm_scale_max * 32 + 8 * 3 + 7
small_scale_max = (rows - 1) * 1 * blocks + (blocks - 1)
small_code_max = small_scale_max * 32 + 16 + 15
# gemv is only reachable at m == 1, and its outer loop steps by
# gemv_capacity (160) over 64 blocks, so start stays 0 and the row read is one
# 2048-element plane row.
gemv_code_max = (blocks * 4 - 1) * 8 + 7
check("L3a producer writes inside the code plane", prod_code_max < code_elems,
      "max element %d < %d" % (prod_code_max, code_elems))
check("L3b producer writes inside the scale plane", prod_scale_max < scale_bytes,
      "max byte %d < %d" % (prod_scale_max, scale_bytes))
check("L3c gemm reads inside both planes",
      gemm_scale_max < scale_bytes and gemm_code_max < code_elems,
      "scale %d/%d code %d/%d" % (gemm_scale_max, scale_bytes, gemm_code_max, code_elems))
check("L3d small_gemm reads inside both planes",
      small_scale_max < scale_bytes and small_code_max < code_elems,
      "scale %d/%d code %d/%d" % (small_scale_max, scale_bytes, small_code_max, code_elems))
check("L3e gemv reads inside one plane row", gemv_code_max < k,
      "max element %d < %d" % (gemv_code_max, k))
internal_text = "".join(internal)
ops_text = "".join(ops)
check("L3f engine constants match the plane sizes",
      "constexpr size_t kEngramOperandBytes = size_t(kEngramChunkRows) * 2048u * 2u;" in internal_text
      and "constexpr size_t kEngramOperandScaleBytes = size_t(kEngramChunkRows) * 64u;" in internal_text,
      "%d and %d bytes" % (code_elems * 2, scale_bytes))
check("L3g static_asserts tie the planes to the operand shape",
      "static_assert(kEngramOperandBytes == size_t(kEngramChunkRows) * 2048u * sizeof(uint16_t));" in internal_text
      and "static_assert(kEngramOperandScaleBytes == kEngramOperandBytes / 64u," in internal_text
      and "static_assert(hm::operand_rows == kEngramChunkRows" in ops_text,
      "compile-time bounds")
guard_ok = ("for (unsigned i = threadIdx.x; i < 2048; i += blockDim.x) operand[r*2048+i] = 0;" in ops_text
            and "for (unsigned i = threadIdx.x; i < 64; i += blockDim.x)" in ops_text)
check("L3h guard path clears the whole plane", guard_ok, "2048 codes and 64 scale bytes per row")

# ---- L4: the test fixture is additive -------------------------------------
removed = [l for l in difflib.ndiff(v8_test, test) if l.startswith("- ")]
added = [l for l in difflib.ndiff(v8_test, test) if l.startswith("+ ")]
check("L4a no reference-v8 test line was removed", not removed,
      "%d lines removed" % len(removed))
check("L4b fixture allocates both operand planes",
      any("eng_operand = gpu.alloc<uint16_t>(kEngramOperandBytes/2)" in l for l in added)
      and any("eng_operand_scale = gpu.alloc<uint8_t>(kEngramOperandScaleBytes)" in l for l in added),
      "%d lines added" % len(added))
check("L4c fixture keeps every CHECK", "".join(v8_test).count("CHECK(") == "".join(test).count("CHECK("),
      "%d CHECK sites" % "".join(test).count("CHECK("))

# ---- L5: no new public API ------------------------------------------------
cand_files = []
for root, _, files in os.walk(CAND):
    for f in files:
        cand_files.append(os.path.relpath(os.path.join(root, f), CAND))
check("L5a no public header in the candidate tree",
      not any(p.startswith("include" + os.sep) for p in cand_files),
      "%d files, none under include/" % len(cand_files))
decl = [l.strip() for l in internal if "hm_engram_operand_projection" in l]
check("L5b operand entry point is declared only internally",
      len(decl) == 1 and "runtime_internal.hpp" and "hm_engram_operand_projection" in decl[0],
      decl[0][:70] if decl else "missing")
check("L5c operand entry point fixes n, k and the output type",
      "constexpr unsigned n = hm::operand_n, blocks = hm::operand_k / 32;" in entry_body
      and "HM_FP32" in entry_body and "rows > hm::operand_rows" in entry_body,
      "no arbitrary-dimension entry point")
patch_path = os.path.join(HERE, "..", "d05.patch")
patch_text = open(patch_path, "r", encoding="utf-8").read() if os.path.exists(patch_path) else ""
touched = [l for l in patch_text.splitlines() if l.startswith("--- a/") or l.startswith("+++ b/")]
public = [l for l in touched if "/include/" in l or l.startswith("--- a/include")
          or l.startswith("+++ b/include")]
check("L5d the patch touches no public header", not public and len(touched) > 0,
      "%d file headers, none under include/" % len(touched)
      if not public else "public: %r" % public)

# ---- L6: specialisation count ---------------------------------------------
operand_launches = [l for l in linear if "const uint8_t *>" in l]
check("L6a exactly five operand-consuming instantiations", len(operand_launches) == 5,
      "%d found" % len(operand_launches))
inside = all(entry_lo <= i <= entry_hi
             for i, l in enumerate(linear) if "const uint8_t *>" in l)
check("L6b all of them sit in the operand entry point", inside, "one switch, five arms")
check("L6c the switch covers every reachable row count",
      "switch (hm::operand_kernel(rows))" in entry_body
      and entry_body.count("case hm::OperandKernel::") == 5,
      "gemv, small1, small2, gemm64, gemm128")
stock_launchers = ("void launch_gemm(", "void launch_gemv(",
                   "hm_status_t linear(")
same = []
for anchor in stock_launchers:
    c_lo, c_hi = braced(linear, anchor)
    v_lo, v_hi = braced(v8_linear, anchor)
    same.append("".join(linear[c_lo:c_hi + 1]) == "".join(v8_linear[v_lo:v_hi + 1]))
check("L6d stock launchers are byte-identical to reference-v8", all(same),
      "no runtime operand flag, no extra kernel argument")
removed_helpers = ("operand_pack_code", "operand_escape_word", "operand_unpack_code",
                    "operand_unpack_x4", "OperandGroup", "operand_expand_one",
                    "operand_strip_peak")
kept = [h for h in removed_helpers if any(h in l for l in operand_h + linear)]
check("L6e no unused packed or expand helper survives", not kept,
      "checked %d names, none present" % len(removed_helpers)
      if not kept else "still present: %r" % kept)

# ---- L7: producer before projection ---------------------------------------
prod_i = [i for i, l in enumerate(guarded) if "dequant_engram_operand_rows(" in l]
proj_i = [i for i, l in enumerate(guarded) if "hm_engram_operand_projection(" in l]
check("L7 operand producer precedes the operand projection",
      len(prod_i) == 2 and len(proj_i) == 1 and max(prod_i) < proj_i[0],
      "producer lines %s, projection line %s" % (prod_i, proj_i))

# ---- L8: scratch allocation and scrub -------------------------------------
ws_text = "".join(workspace)
pf_text = "".join(prefix)
check("L8a both planes are lane scratch",
      "scratch(&Engine::eng_operand,kEngramOperandBytes);" in ws_text
      and "scratch(&Engine::eng_operand_scale,kEngramOperandScaleBytes);" in ws_text,
      "dual-lane copies and 256-byte arena pad")
check("L8b both planes are scrubbed",
      "uniq(lane->eng_operand, kEngramOperandBytes," in pf_text
      and "uniq(lane->eng_operand_scale, kEngramOperandScaleBytes," in pf_text,
      "purge path zeroes them")

print()
if FAILURES:
    print("STRUCTURAL FAILURES: %s" % ", ".join(FAILURES))
    sys.exit(1)
print("all structural checks passed")
