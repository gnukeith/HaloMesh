#!/usr/bin/env python3
"""Build the test-only patch for pinned y16 runtime tests.

Usage: python3 make_patch.py <pinned_y16_dir> <new_test.inc> <out_dir>
Writes <out_dir>/patched_test_runtime.cpp and <out_dir>/y16-tests.patch.
"""
import difflib
import pathlib
import sys

pin = pathlib.Path(sys.argv[1])
inc = pathlib.Path(sys.argv[2])
out = pathlib.Path(sys.argv[3])
out.mkdir(parents=True, exist_ok=True)

rel = "runtime/tests/test_runtime.cpp"
src = (pin / "candidate" / rel).read_text()
assert (pin / "base" / rel).read_text() == src, "base and candidate test files differ"

body = inc.read_text()
anchor = "static void test_dspine2_early_stop_and_resolve_compact() {"
assert src.count(anchor) == 1, "anchor not unique"
patched = src.replace(anchor, body + "\n" + anchor)

reg = "    test_dspine2_runtime_and_lossless();\n"
assert patched.count(reg) == 1, "registration anchor not unique"
patched = patched.replace(reg, reg + "    test_dspine2_merge_unordered_sequence();\n")

(out / "patched_test_runtime.cpp").write_text(patched)
diff = difflib.unified_diff(
    src.splitlines(keepends=True),
    patched.splitlines(keepends=True),
    fromfile="a/" + rel,
    tofile="b/" + rel,
    n=3,
)
(out / "y16-tests.patch").write_text("".join(diff))
print("patched bytes", len(patched), "patch lines", sum(1 for _ in (out / "y16-tests.patch").open()))
