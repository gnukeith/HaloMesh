#!/usr/bin/env python3
# Extract verbatim base/y16/d166 merge units and selected mutants from pinned y16.
from pathlib import Path
import sys

root = Path(sys.argv[1])          # pinned y16 root (read-only)
patched_path = Path(sys.argv[2])  # work/d166/runtime/src/dspine2.cpp
out = Path(sys.argv[3])           # work/d166/funcs.inc
scrub_out = Path(sys.argv[4])     # work/d166/scrub.inc

base_src = (root / "base/runtime/src/dspine2.cpp").read_text()
y16_src = (root / "candidate/runtime/src/dspine2.cpp").read_text()
d166_src = patched_path.read_text()
ri_src = (root / "candidate/runtime/src/runtime_internal.hpp").read_text()
eng_src = (root / "candidate/runtime/src/engine.cpp").read_text()

def grab(src, start_marker, end_marker):
    a = src.index(start_marker)
    b = src.index(end_marker, a)
    return src[a:b]

base_unit = grab(base_src, "void dspine2_merge_topk(", "hm_engine_status_t dspine2_init_caches")
y16_unit = grab(y16_src, "// Return the first row that needs generic filtering",
                "hm_engine_status_t dspine2_init_caches")
d166_unit = grab(d166_src, "// Return the first row that needs generic filtering",
                 "hm_engine_status_t dspine2_init_caches")
scrub_fn = grab(eng_src, "void scrub_host_staging(Engine &e, bool dma_safe) {",
                "// Teardown must not block forever")
scrub_vec = grab(ri_src, "// Zero full retained vector/string capacity without out-of-size UB.",
                 "inline void scrub_host_string")

assert d166_unit != y16_unit

def mutate(src, old, new):
    assert src.count(old) == 1, (src.count(old), old[:80])
    return src.replace(old, new, 1)

mutants = {}
mutants["mut_no_subnormal"] = mutate(
    d166_unit,
    "                const uint32_t mant = raw & 0x007fffffu;\n"
    "                exceptional |= (id >> 31) | uint32_t(exp == 0x7f800000u) |\n"
    "                               uint32_t(exp == 0u && mant != 0u);",
    "                exceptional |= (id >> 31) | uint32_t(exp == 0x7f800000u);")
mutants["mut_no_fast_wipe"] = mutate(
    d166_unit,
    "~WipeGuard() { explicit_bzero(keys, bytes); }",
    "~WipeGuard() { (void)keys; (void)bytes; }")
mutants["mut_no_tls_wipe"] = mutate(
    d166_unit,
    "        ~TlsWipeGuard() {\n"
    "            note();\n"
    "            if (keys_used) explicit_bzero(keys.data(), keys_used * sizeof(uint64_t));\n"
    "            if (keep_used) explicit_bzero(keep_buf.data(), keep_used * sizeof(uint64_t));\n"
    "            if (tmp_used) explicit_bzero(tmp_buf.data(), tmp_used * sizeof(uint64_t));\n"
    "            if (bnd_used) explicit_bzero(bnd_buf.data(), bnd_used * sizeof(uint64_t));\n"
    "            keys.clear();\n"
    "            keep_buf.clear();\n"
    "            tmp_buf.clear();\n"
    "            bnd_buf.clear();\n"
    "        }",
    "        ~TlsWipeGuard() {\n"
    "            (void)keys; (void)keep_buf; (void)tmp_buf; (void)bnd_buf;\n"
    "            (void)keys_used; (void)keep_used; (void)tmp_used; (void)bnd_used;\n"
    "            keys.clear();\n"
    "            keep_buf.clear();\n"
    "            tmp_buf.clear();\n"
    "            bnd_buf.clear();\n"
    "        }")
mutants["mut_no_fb_wipe"] = mutate(
    d166_unit,
    "                ~FbWipeGuard() {\n"
    "                    if (!entries.empty())\n"
    "                        explicit_bzero(entries.data(), entries.size() * sizeof(Entry));\n"
    "                }",
    "                ~FbWipeGuard() { (void)entries; }")
mutants["mut_throw_after_keys"] = mutate(
    d166_unit,
    "        if (high_id) {\n            // Fallback for synthetic IDs >= 2^31",
    "        if (rows == 1u && k_per_rank == 1024u) throw std::bad_alloc();\n"
    "        if (high_id) {\n            // Fallback for synthetic IDs >= 2^31")
mutants["mut_order"] = mutate(
    d166_unit,
    "            unpack_key(KEEP[i], id, v);",
    "            unpack_key(KEEP[keep - 1u - i], id, v);")
mutants["mut_sign"] = mutate(
    d166_unit,
    "                const uint32_t nz = (raw == 0x80000000u) ? 1u : 0u;",
    "                const uint32_t nz = 0u;")
mutants["mut_tie"] = mutate(
    d166_unit,
    "            for (uint32_t i = 0; i < m && w < keep; ++i) {\n"
    "                const uint64_t k = BND[i];",
    "            for (uint32_t i = 0; i < m && w < keep; ++i) {\n"
    "                const uint64_t k = BND[m - 1u - i];")
mutants["mut_rank"] = mutate(
    d166_unit,
    "                rank_need -= below;",
    "                rank_need -= 0;")
mutants["mut_highid"] = mutate(
    d166_unit,
    "                exceptional |= (id >> 31) | uint32_t(exp == 0x7f800000u) |",
    "                exceptional |= uint32_t(exp == 0x7f800000u) |")
mutants["mut_thresh_nomask"] = mutate(
    d166_unit,
    "            const uint64_t thresh = K[rank_need] & ~1ULL;",
    "            const uint64_t thresh = K[rank_need];")
mutants["mut_narrow_shift"] = mutate(
    d166_unit,
    "    static constexpr unsigned kNarrowShift[5] = {42u, 31u, 20u, 9u, 0u};",
    "    static constexpr unsigned kNarrowShift[5] = {41u, 31u, 20u, 9u, 0u};")

parts = []
parts.append("// generated from pinned y16 and work/d166 patched source; do not edit\n")
parts.append("static constexpr uint32_t kDspine2Pass1TopK = 1024;\n")
parts.append(scrub_vec)
parts.append("namespace base_ref {\n" + base_unit + "\n}\n")
parts.append("namespace y16 {\n" + y16_unit + "\n}\n")
parts.append("namespace d166 {\n" + d166_unit + "\n}\n")
for name, txt in mutants.items():
    parts.append(f"namespace {name} {{\n{txt}\n}}\n")
out.write_text("".join(parts))
scrub_out.write_text("// generated from pinned y16 candidate engine.cpp; do not edit\n" + scrub_fn)
print("wrote", out, "units:", len(d166_unit), "base:", len(base_unit),
      "mutants:", len(mutants), "scrub:", len(scrub_fn))
