#!/usr/bin/env python3
"""Arm gate check for the Engram operand build-time selector.

Evaluates only "#if HM_ENGRAM_OPERAND_ARM" in the patched sources and proves
  D1: arm 0 reduces byte-for-byte to the pinned base text,
  D2: arm 1 reduces byte-for-byte to the pinned d07 candidate text,
in every file that carries dispatch, allocation or numerics. Every other
preprocessor conditional is passed through verbatim, so a file with no arm gate
is reproduced unchanged and cannot pass by accident.
"""
import hashlib
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parent.parent
BASE = ROOT / "base.orig"
CAND = ROOT / "a"
PATCHED = ROOT / "b"

# The files that decide which kernel runs, what is allocated and what is scrubbed.
GATED = ["runtime/src/forward.cpp", "runtime/src/workspace.cpp",
         "runtime/src/prefix.cpp"]
# Declaration-only files: no dispatch, no allocation, reported but not gated.
DECLARED = ["runtime/src/runtime_internal.hpp", "runtime/CMakeLists.txt"]

failures = []


def digest(text):
    return hashlib.sha256(text.encode()).hexdigest()[:16]


def preprocess(text, arm):
    """Resolve "#if HM_ENGRAM_OPERAND_ARM" only. Any other conditional is data."""
    out = []
    stack = []  # [kind, taken]; kind is "ARM" or "OTHER"
    for line in text.split("\n"):
        s = line.strip()
        if s.startswith("#"):
            body = s[1:].strip()
            if body.startswith("if"):
                cond = body[2:].strip()
                if cond == "HM_ENGRAM_OPERAND_ARM":
                    stack.append(["ARM", arm])
                    continue
                stack.append(["OTHER", True])
                out.append(line)
                continue
            if body.startswith("else"):
                if not stack:
                    raise SystemExit("unbalanced #else")
                if stack[-1][0] == "ARM":
                    stack[-1][1] = not stack[-1][1]
                    continue
                out.append(line)
                continue
            if body.startswith("endif"):
                if not stack:
                    raise SystemExit("unbalanced #endif")
                kind = stack.pop()[0]
                if kind == "ARM":
                    continue
                out.append(line)
                continue
        if all(frame[1] for frame in stack):
            out.append(line)
    if stack:
        raise SystemExit("unbalanced conditional")
    return "\n".join(out)


def expect(ok, what):
    print(("PASS  " if ok else "FAIL  ") + what)
    if not ok:
        failures.append(what)


def compare(tag, patched_text, base_text, cand_text):
    arm0 = preprocess(patched_text, 0)
    arm1 = preprocess(patched_text, 1)
    expect(arm0 == base_text,
           f"{tag}: D1 arm 0 == pinned base (arm0 {digest(arm0)} base {digest(base_text)})")
    expect(arm1 == cand_text,
           f"{tag}: D2 arm 1 == pinned d07 candidate (arm1 {digest(arm1)} cand {digest(cand_text)})")
    return arm0, arm1


print("== gated files ==")
for rel in GATED:
    patched = (PATCHED / rel).read_text()
    base_text = (BASE / rel).read_text()
    cand_text = (CAND / rel).read_text()
    compare(rel, patched, base_text, cand_text)

print()
print("== declared non-dispatch deltas ==")
for rel in DECLARED:
    patched = (PATCHED / rel).read_text()
    base_text = (BASE / rel).read_text()
    cand_text = (CAND / rel).read_text()
    same_as_cand = patched == cand_text
    same_as_base = patched == base_text
    print(f"INFO  {rel}: equals candidate={same_as_cand} equals base={same_as_base} "
          f"sha {digest(patched)}")
    expect(not same_as_base, f"{rel}: carries the arm declaration")

print()
print("== negative controls ==")

# NC1: without the gate the candidate text cannot reduce to base.
rel = "runtime/src/workspace.cpp"
cand_text = (CAND / rel).read_text()
base_text = (BASE / rel).read_text()
expect(preprocess(cand_text, 0) != base_text,
       "NC1 ungated candidate does not reduce to base")

# NC2: drop the workspace gate and arm 0 must stop matching base.
patched = (PATCHED / rel).read_text()
mutated = patched.replace("#if HM_ENGRAM_OPERAND_ARM\n", "", 1).replace(
    "#endif\n    scratch(&Engine::eng_kv_bf16", "    scratch(&Engine::eng_kv_bf16", 1)
expect(mutated != patched, "NC2 mutation applied")
expect(preprocess(mutated, 0) != base_text,
       "NC2 removed workspace gate is detected")

# NC3: break the arm 1 branch and arm 1 must stop matching the candidate.
rel = "runtime/src/forward.cpp"
patched = (PATCHED / rel).read_text()
cand_text = (CAND / rel).read_text()
mutated = patched.replace("if (launch == cnt)\n                ops::dequant_engram_operand_rows(",
                         "if (launch != cnt)\n                ops::dequant_engram_operand_rows(", 1)
expect(mutated != patched, "NC3 mutation applied")
expect(preprocess(mutated, 1) != cand_text,
       "NC3 inverted arm 1 predicate is detected")

# NC4: an arm value outside {0,1} must be refused by the declaration.
decl = (PATCHED / "runtime/src/runtime_internal.hpp").read_text()
expect('#error "HM_ENGRAM_OPERAND_ARM must be 0' in decl,
       "NC4 runtime_internal.hpp refuses an out-of-range arm")

print()
if failures:
    print(f"{len(failures)} check(s) failed")
    sys.exit(1)
print("all arm gate checks passed")
