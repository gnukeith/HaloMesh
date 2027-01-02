#!/usr/bin/env python3
# Extract exact candidate/base dspine2_merge_topk units from pinned y16 sources.
from pathlib import Path
import sys

root = Path(sys.argv[1])
out = Path(sys.argv[2])
cand = (root / "candidate/runtime/src/dspine2.cpp").read_text()
base = (root / "base/runtime/src/dspine2.cpp").read_text()

def grab(src, start_marker, end_marker):
    a = src.index(start_marker)
    b = src.index(end_marker, a)
    return src[a:b]

cand_unit = grab(cand,
    "// Return the first row that needs generic filtering",
    "hm_engine_status_t dspine2_init_caches")
base_unit = grab(base,
    "void dspine2_merge_topk(",
    "hm_engine_status_t dspine2_init_caches")

mutants = {
    "mut_thresh_nomask": [("const uint64_t thresh = K[rank_need] & ~1ULL;",
                           "const uint64_t thresh = K[rank_need];")],
    "mut_keep_off1": [("size_t kc = 0, bc = 0;", "size_t kc = 1, bc = 0;")],
    "mut_no_highid": [("exceptional |= (id >> 31) | uint32_t",
                       "exceptional |= uint32_t")],
    "mut_narrow_shift": [("kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};",
                          "kNarrowShift[5] = {41u, 31u, 20u, 9u, 0u};")],
    "mut_compact_le": [("w += (((k >> sh) & mask) == d);",
                        "w += (((k >> sh) & mask) <= d ? 1u : 0u);")],
    "mut_narrow_rank": [("rank_need -= below;", "rank_need -= 0;")],
    "mut_boundary_rev": [("for (uint32_t i = 0; i < m && w < keep; ++i) {\n                const uint64_t k = BND[i];",
                          "for (uint32_t i = m; i > 0 && w < keep; --i) {\n                const uint64_t k = BND[i - 1];")],
    "mut_nth_off": [("size_t rank_need = need_bnd - 1u;", "size_t rank_need = need_bnd;")],
}

parts = []
parts.append("// generated from pinned y16; do not edit\n")
parts.append("namespace base_ref {\n" + base_unit + "\n}\n")
parts.append("namespace cand {\n" + cand_unit + "\n}\n")
for name, reps in mutants.items():
    txt = cand_unit
    for old, new in reps:
        assert old in txt, (name, old, txt.count(old))
        txt = txt.replace(old, new, 1)
    parts.append(f"namespace {name} {{\n{txt}\n}}\n")
out.write_text("".join(parts))
print("wrote", out, len(cand_unit), len(base_unit))
