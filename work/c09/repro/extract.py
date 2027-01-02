#!/usr/bin/env python3
"""Extract the modified production functions verbatim from one kernels tree and
emit a host translation unit that compiles against repro/sim.hpp.

Every extracted block is copied byte for byte from the source; nothing is retyped.
The YocoPlan pieces go into a per-variant namespace so variants can never share
symbols, and each variant is linked into its own binary so the differing
dist_index.hpp headers can never be mixed at link time.
"""
import os, sys

def scan_block(lines, start):
    depth, opened, i = 0, False, start
    while i < len(lines):
        line, j = lines[i], 0
        while j < len(line):
            c = line[j]
            if c == '/' and j + 1 < len(line) and line[j + 1] == '/':
                break
            if c == '/' and j + 1 < len(line) and line[j + 1] == '*':
                j = line.find('*/', j + 2)
                if j < 0:
                    break
                j += 2
                continue
            if c in '"\'':
                q, j = c, j + 1
                while j < len(line):
                    if line[j] == '\\':
                        j += 2
                        continue
                    if line[j] == q:
                        break
                    j += 1
                j += 1
                continue
            if c == '{':
                depth += 1
                opened = True
            elif c == '}':
                depth -= 1
                if opened and depth == 0:
                    return i
            j += 1
        i += 1
    raise SystemExit("unbalanced braces")

def grab(path, prefix, required=True):
    lines = open(path).read().split("\n")
    hits = [i for i, l in enumerate(lines) if l.startswith(prefix)]
    if not hits:
        if required:
            raise SystemExit(f"{path}: no line starting with {prefix!r}")
        return None
    if len(hits) != 1:
        raise SystemExit(f"{path}: {len(hits)} lines start with {prefix!r}")
    end = scan_block(lines, hits[0])
    return "\n".join(lines[hits[0]:end + 1])

def main():
    name, fwd, hdr, sched, internal, outdir = sys.argv[1:7]
    dist = grab(fwd, "static hm_engine_status_t index_queries_dist(")
    ystruct = grab(internal, "struct YocoPlan {")
    yctor = grab(sched, "YocoPlan::YocoPlan(")
    ylate = grab(sched, "bool YocoPlan::late_dead(", required=False)
    kcompact = None
    for l in open(internal).read().split("\n"):
        if l.startswith("constexpr int kCompactIndexLayer"):
            kcompact = l
            break
    if ylate and not kcompact:
        raise SystemExit(f"{internal}: late_dead present without kCompactIndexLayer")

    sig = dist.split("{", 1)[0]
    has_yoco = "const YocoPlan *yoco" in sig
    arg = ", static_cast<const hmrt::v_%s::YocoPlan *>(yoco)" % name if has_yoco else ""
    late_body = ("return p ? static_cast<const hmrt::v_%s::YocoPlan *>(p)->late_dead(row, count)"
                 " : false;" % name) if ylate else "return false;  // this variant has no late_dead"

    src = ['#include "sim.hpp"', '#include "dist_index.hpp"', "",
           "namespace hmrt {", "namespace v_%s {" % name]
    if kcompact:
        src.append(kcompact)
    src += [ystruct, yctor]
    if ylate:
        src.append(ylate)
    src += ["} // namespace v_%s" % name,
            "using namespace v_%s;" % name,
            dist,
            "} // namespace hmrt", "",
            "hm_engine_status_t run_variant(Engine &e, unsigned layer, unsigned base,",
            "                            unsigned row, unsigned count, unsigned n, unsigned cr,",
            "                            unsigned stride, bool candidates, unsigned cap,",
            "                            const AttentionBatch *batch, unsigned slot,",
            "                            const void *yoco) {",
            "    return hmrt::index_queries_dist(e, layer, base, row, count, n, cr, stride,",
            "                                    candidates, cap, batch, slot%s);" % arg,
            "}",
            "void *make_plan_variant(const StepPlan &plan, unsigned start, unsigned prefix,",
            "                        bool enabled) {",
            "    PrefixCuts cuts{};",
            "    return new hmrt::v_%s::YocoPlan(plan, start, prefix, enabled, cuts);" % name,
            "}",
            "bool late_dead_variant(const void *p, unsigned row, unsigned count) {",
            "    %s" % late_body,
            "}",
            "size_t kHostScratchWords_variant() { return hmrt::dist_idx::kHostScratchWords; }",
            "uint32_t kPad_variant() { return hmrt::dist_idx::kPad; }",
            "uint32_t boundary_variant(uint32_t rows, uint32_t i) {",
            "    return hmrt::dist_idx::boundary(rows, i);",
            "}",
            ""]
    os.makedirs(outdir, exist_ok=True)
    open(os.path.join(outdir, f"{name}.cpp"), "w").write("\n".join(src))
    print(f"{name}: dist={dist.count(chr(10)) + 1}L yoco_param={has_yoco} "
          f"late_dead={'yes' if ylate else 'no'} kCompact={'yes' if kcompact else 'no'}")

main()
