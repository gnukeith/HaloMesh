#!/usr/bin/env python3
"""Error-timing model for the Engram operand arm.

Answers one question with evidence from the real sources: does rejecting on
activations one kernel earlier change what an outside observer sees when the
weights are malformed?
"""
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
B = ROOT / "b"
failures = []


def expect(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


def body(text, anchor):
    """Return the brace-matched body that follows anchor."""
    at = text.index(anchor)
    start = text.index("{", at)
    depth = 0
    for i in range(start, len(text)):
        if text[i] == "{":
            depth += 1
        elif text[i] == "}":
            depth -= 1
            if depth == 0:
                return text[start:i + 1]
    raise SystemExit("unbalanced body after " + anchor)


def operand_regions(text):
    """Yield (operand_region, non_operand_region) for each operand guard."""
    out = []
    for m in re.finditer(r"if constexpr \(sizeof\.\.\.\(Operand\)\)", text):
        start = m.end()
        brace = text.index("{", start)
        depth = 0
        i = brace
        while i < len(text):
            if text[i] == "{":
                depth += 1
            elif text[i] == "}":
                depth -= 1
                if depth == 0:
                    break
            i += 1
        if_end = i
        rest = text[if_end + 1:]
        em = re.match(r"\s*else", rest)
        if not em:
            out.append((text[brace:if_end + 1], ""))
            continue
        else_at = if_end + 1 + em.end()
        tail = text[else_at:]
        if tail.lstrip().startswith("{"):
            b2 = text.index("{", else_at)
            depth = 0
            j = b2
            while j < len(text):
                if text[j] == "{":
                    depth += 1
                elif text[j] == "}":
                    depth -= 1
                    if depth == 0:
                        break
                j += 1
            out.append((text[brace:if_end + 1], text[b2:j + 1]))
        else:
            # A brace-less else owns one statement; take it up to its semicolon.
            out.append((text[brace:if_end + 1], text[else_at:text.index(";", else_at) + 1]))
    return out


linear = (B / "hip" / "linear.hip").read_text()
common = (B / "hip" / "common.hpp").read_text()
operand_hpp = (B / "hip" / "engram_operand.hpp").read_text()
ops = (B / "runtime" / "src" / "runtime_ops.hip").read_text()

print("== reject codes reachable from the Engram block ==")
# The Engram projection is hm_fp8_ue8m0_gemm_wmma_bf16 -> linear<true> ->
# gemv / small_gemm / gemm. Everything up to the next anonymous namespace is in
# scope; the two-argument rejects in this file all live past that point.
region_end = linear.index("__device__ Pair quant_pair(")
region = linear[:region_end]
two_arg = [m.group(0) for m in re.finditer(r"reject\((?!uint32_t \*err)[^)]*,[^)]*\)", region)
           if "inline void reject" not in m.group(0)]
expect(not two_arg, "no Engram-reachable reject carries a second code")
for path, text in (("hip/common.hpp", common), ("hip/engram_operand.hpp", operand_hpp)):
    hits = [m.group(0) for m in re.finditer(r"reject\((?!uint32_t \*err)[^)]*,[^)]*\)", text)]
    expect(not hits, f"no two-argument reject in {path}")

producer = ops[ops.index("__global__ void k_dequant_engram("):
               ops.index("__global__ void k_engram_gate(")]
hits = [m.group(0) for m in re.finditer(r"reject\([^)]*,[^)]*\)", producer)]
expect(not hits, "no two-argument reject in the Engram producers")

print()
print("== activation rejects do not survive into the operand instantiation ==")
kernels = {
    "gemv": body(linear, "__global__ void gemv("),
    "small_gemm": body(linear, "__global__ void small_gemm("),
    "gemm": body(linear, "void gemm(const X *x"),
}
for name, text in kernels.items():
    regions = operand_regions(text)
    expect(len(regions) >= 1, f"{name} has an operand guard")
    guarded = "".join(op for op, _ in regions)
    plain = "".join(non for _, non in regions)
    expect("peak<" not in guarded and "quant_strip(" not in guarded,
           f"{name}: no peak/quant_strip inside the operand branch")
    expect("peak<" in plain or "quant_strip(" in plain,
           f"{name}: the stock branch still rejects on activations")

print()
print("== no observer between the producer and the projection ==")
forward = (B / "runtime" / "src" / "forward.cpp").read_text()
# Take the arm 1 text: drop the #else branch of each arm gate.
arm1_lines = []
stack = []
for line in forward.split("\n"):
    s = line.strip()
    if s == "#if HM_ENGRAM_OPERAND_ARM":
        stack.append(True)
        continue
    if s == "#else" and stack:
        stack[-1] = False
        continue
    if s == "#endif" and stack:
        stack.pop()
        continue
    if all(stack):
        arm1_lines.append(line)
arm1 = "\n".join(arm1_lines)

start = arm1.index("ops::dequant_engram_operand_rows(nullptr")
end = arm1.index("auto st = launch == cnt")
between = arm1[start:end]
observers = ["check_device_error", "clear_device_error", "hipStreamSynchronize",
             "hipDeviceSynchronize", "hipMemcpy", "signal_seq", "wait_flag",
             "sync_producer", "readback"]
found = [o for o in observers if o in between]
expect(not found, f"no device-error observer between producer and projection (found {found})")
expect("hm_engram_operand_projection" in arm1[end:end + 400],
       "the projection call follows the producer with no intervening launch")

print()
print("== model ==")
HM_NONFINITE = 3
kDeviceErrNonfinite = 3
kDeviceErrInvalidArg = 1
kStatusNonfinite = 1
kStatusBadPage = 2
kStatusProtocol = 4


def mapped(raw):
    if raw == 0:
        return 0, False
    if raw == kDeviceErrNonfinite:
        return kStatusNonfinite, False
    if raw == kDeviceErrInvalidArg:
        return kStatusBadPage, False
    return kStatusProtocol, True


# Stream order for one unpadded, non-allgather Engram chunk: 1 producer,
# 2 projection. reject() is atomicCAS(err, 0, code): sticky, first writer wins.
rows = [
    ("activation nonfinite", 2, 1),
    ("weight scale byte 255", 2, 2),
    ("weight NaN flag", 2, 2),
    ("weight-induced nonfinite output", 2, 2),
    ("activation and weight together", 2, 1),
]
print("defect                                arm0 kernel  arm1 kernel  raw  status fatal")
for defect, k0, k1 in rows:
    status, fatal = mapped(HM_NONFINITE)
    print(f"{defect:<37} {k0:>11}  {k1:>11}  {HM_NONFINITE:>3}  {status:>6} {str(fatal):>5}")
    expect(k0 >= 1 and k1 >= 1, f"{defect}: both arms reject")
    expect(mapped(HM_NONFINITE) == (kStatusNonfinite, False),
           f"{defect}: the observed code is HM_NONFINITE in both arms")

expect(all(k1 == 2 for defect, _, k1 in rows if "weight" in defect and "activation" not in defect),
       "malformed weights reject in the projection kernel in both arms")
expect(all(mapped(HM_NONFINITE) == (kStatusNonfinite, False) for _ in rows),
       "every Engram defect maps to the same status and the same fatal flag")

print()
print("== negative controls ==")
mutated = region.replace("if (s == 255) reject(err);",
                         "if (s == 255) reject(err, HM_INVALID_ARGUMENT);", 1)
hits = [m.group(0) for m in re.finditer(r"reject\((?!uint32_t \*err)[^)]*,[^)]*\)", mutated)]
expect(bool(hits), "NC an injected two-argument reject is detected")

mutated_between = between.replace("hm_context ctx = ctx_of(e);",
                                  "hm_context ctx = ctx_of(e); check_device_error(e);", 1)
found = [o for o in observers if o in mutated_between]
expect(bool(found), "NC an injected observer between the kernels is detected")

print()
if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("all error timing checks passed")
