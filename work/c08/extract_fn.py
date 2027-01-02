#!/usr/bin/env python3
"""Extract index_queries_dist verbatim from a forward.cpp and emit a host
translation unit that typechecks it against typecheck_stub.hpp."""
import sys

src, out = sys.argv[1], sys.argv[2]
lines = open(src).read().split("\n")
start = next(i for i, l in enumerate(lines)
             if l.startswith("static hm_engine_status_t index_queries_dist("))
depth = 0
opened = False
end = None
for i in range(start, len(lines)):
    depth += lines[i].count("{") - lines[i].count("}")
    opened = opened or "{" in lines[i]
    if opened and depth == 0:
        end = i
        break
assert end is not None, "unbalanced braces"
body = "\n".join(lines[start:end + 1])
prelude = '#include "typecheck_stub.hpp"\n#include "dist_index.hpp"\n'
prelude += '#include <array>\n#include <cstdio>\n#include <cstring>\n'
epilogue = "int main() { auto *fp = &hmrt::index_queries_dist; (void)fp; return 0; }\n"
open(out, "w").write(prelude + "namespace hmrt {\n" + body + "\n} // namespace hmrt\n" + epilogue)
print(f"extracted {end - start + 1} lines from {src} line {start + 1}")
