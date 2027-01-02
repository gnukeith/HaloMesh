#!/usr/bin/env python3
"""Emit a CPU-checkable translation unit from a shipped .hip source.

Two mechanical transformations, both documented in REPORT.md:
  * <<<...>>> launch configuration is deleted (no CPU compiler can parse it);
  * asm(...); statements are deleted (their "v" constraint is a VGPR on
    AMDGPU and an SSE register on x86, so a CPU front end rejects them).
Nothing else in the source is touched, so every template, type and call in
the patched region is still checked.
"""
import re, sys
src, out = sys.argv[1], sys.argv[2]
text = open(src).read()
text, n1 = re.subn(r"<<<[^>]*>>>", "", text)
text, n2 = re.subn(r"asm\s*(?:volatile\s*)?\([^;]*\);", ";", text)
open(out, "w").write('#include "prelude.hpp"\n' + text)
print(f"launch configurations removed: {n1}; asm statements removed: {n2}")
