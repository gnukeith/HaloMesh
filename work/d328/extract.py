#!/usr/bin/env python3
"""D328 source-bound slices: pinned y24 base and y24 + candidate.patch."""
from pathlib import Path
import hashlib, os, sys

arm, out = sys.argv[1], Path(sys.argv[2])
cycle = Path(os.environ.get("CYCLE", "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"))
assert arm in ("base", "cand")

PIN = ("y24", "9389fbc6239fbb561340bf4fa51899d00c69384cccef8d55d894756038d02f56")
tag, man_hash = PIN
pin = cycle / "pinned" / tag

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p, d):
    if sha(p) != d: raise SystemExit(f"input hash mismatch: {p}")

check(pin / "manifest.sha256", man_hash)
for line in (pin / "manifest.sha256").read_text().splitlines():
    h, name = line.split("  ", 1)
    check(pin / name, h)

root = pin / "candidate" if arm == "base" else Path(os.environ["D328_ROOT"])
base = pin / "base"
out.mkdir(parents=True, exist_ok=True)

def lines(p, a, b, rename=None, tag=None):
    data = "".join(p.read_text().splitlines(True)[a-1:b])
    if rename:
        for old, new in rename: data = data.replace(old, new)
    return f'#line {a} "{tag or p.name}"\n' + data

def func(p, needle, rename=None, tag=None):
    ls = p.read_text().splitlines(True)
    hits = [i for i, l in enumerate(ls) if l.lstrip().startswith(needle)]
    if len(hits) != 1: raise SystemExit(f"{needle}: {len(hits)} matches in {p}")
    i = hits[0]
    depth, started = 0, False
    for j in range(i, len(ls)):
        depth += ls[j].count("{") - ls[j].count("}")
        started = started or "{" in ls[j]
        if started and depth == 0:
            data = "".join(ls[i:j+1])
            if rename:
                for old, new in rename: data = data.replace(old, new)
            return f'#line {i+1} "{tag or p.name}"\n' + data
    raise SystemExit(f"unbalanced {needle} in {p}")

def fixture(t): return t.replace("Engine &", "Fixture &").replace("DraftRunner &", "FixtureRunner &")

# Normal production slices are identical between base and candidate; use the
# pinned base paths so added lines in the candidate do not shift #line anchors.
# Only the new flush helper is extracted from the patched candidate tree.
src = pin / "candidate" / "runtime" / "src"
psrc = root / "runtime" / "src"
spec, dsp, eng = src / "spec.cpp", src / "dspine2.cpp", src / "engine.cpp"

(out / "types.inc").write_text(lines(src / "runtime_internal.hpp", 1514, 1521))

logic = []
logic.append(func(spec, "static inline uint64_t mix64("))
logic.append(func(spec, "bool spec_greedy("))
logic.append(fixture(func(spec, "void spec_q_release(")))
logic.append(func(spec, "SpecVerifyMode spec_verify_mode("))
logic.append(func(spec, "SpecVerifyPlan spec_verify_plan("))
logic.append(func(spec, "void TokenHistory::grow("))
logic.append(func(spec, "void TokenHistory::append("))
logic.append(func(spec, "uint32_t ngram_draft("))
logic.append(func(spec, "uint32_t ngram_draft_extended("))
logic.append(fixture(func(spec, "void allocate_drafts(")))
logic.append(fixture(func(spec, "static void pack_drafts(")))
logic.append(fixture(func(spec, "hm_engine_status_t plan_drafts(")))
logic.append(fixture(func(spec, "hm_engine_status_t propose_batch(")))
logic.append(fixture(func(spec, "hm_engine_status_t resolve_drafts(")))
logic.append(fixture(func(spec, "hm_engine_status_t run_drafts_budgeted(")))
logic.append(lines(dsp, 24, 31))
logic.append(fixture(func(dsp, "hm_engine_status_t dspine2_select_token(")))
logic.append(fixture(func(dsp, "hm_engine_status_t dspine2_pass1_prefix_lengths(")))
logic.append(func(dsp, "void dspine2_update_greedy_active("))
logic.append(func(dsp, "double dspine2_stream_min_cum_prob("))
logic.append(fixture(func(dsp, "hm_engine_status_t dspine2_hybrid_suffix_extend(")))
logic.append(fixture(func(dsp, "hm_engine_status_t dspine2_agree_error_and_payload(")))
logic.append(func(dsp, "static uint32_t dspine2_merge_topk_unordered_fast("))
logic.append(func(dsp, "void dspine2_merge_topk("))
logic.append(func(base / "runtime/src/dspine2.cpp", "void dspine2_merge_topk(",
                  rename=[("void dspine2_merge_topk(", "void dspine2_merge_topk_base(")],
                  tag="base/dspine2.cpp"))
logic.append(lines(src / "prefix.cpp", 10, 19))
logic.append(lines(src / "math.cpp", 19, 27))
logic.append(lines(eng, 1499, 1684))
logic.append(fixture(func(eng, "static hm_engine_status_t batch_draft_counts(")))
decl = ("hm_engine_status_t run_drafts_budgeted(Fixture &, const DraftBatch &, uint64_t, "
        "Dspine2DraftBudget &, Dspine2GroupGate * = nullptr);\n")
(out / "logic.inc").write_text(decl + "".join(logic))

(out / "slotplan.inc").write_text(lines(eng, 1866, 1892))

math = []
math.append(lines(src / "math.cpp", 191, 336))
math.append("""#line 409 "math.cpp"
static void exact_exp_into(const float *logits, double *out, int n, double inv_t, double maxv) {
    for (int i = 0; i < n; ++i) out[i] = std::exp(double(logits[i]) * inv_t - maxv);
}
""")
math.append(lines(src / "math.cpp", 428, 672))
math.append(lines(src / "math.cpp", 674, 705))
(out / "math.inc").write_text("".join(math))

fwd = lines(src / "forward.cpp", 496, 506)
fwd = fwd.replace("static uint64_t mix64", "static uint64_t fwd_mix64")
fwd = fwd.replace("Rng(mix64(mix64(seed ^ step)", "Rng(fwd_mix64(fwd_mix64(seed ^ step)")
(out / "forward.inc").write_text(fwd)

(out / "consts.inc").write_text('#line 23 "engine.cpp"\nstatic constexpr uint32_t kPlanMagic = 0x484D5035u;\n')

text = (src / "dspine2_group_gate.hpp").read_text()
ls = []
for l in text.splitlines(True):
    if l.startswith("#ifndef HM_DSPINE2") or l.startswith("#define HM_DSPINE2") \
       or l.startswith("#endif") or l.startswith('#include "runtime_internal.hpp"') \
       or l.startswith("#include <bit>") or l.startswith("namespace hmrt {") \
       or l.startswith("} // namespace hmrt"):
        continue
    ls.append(l)
gate = fixture("".join(ls))
if "uint32_t(e.w.dspine2)" in gate: raise SystemExit("unexpected unpatched type expression in y24")
if "uint32_t(bool(e.w.dspine2))" not in gate: raise SystemExit("expected bool type expression in y24")
gate = "#define D328_GATE 1\n" + ("// D328 source: pinned/y24/candidate/runtime/src/dspine2_group_gate.hpp\n") + gate
if arm == "cand":
    flush = func(psrc / "forward.cpp", "hm_engine_status_t flush_deferred_callbacks(")
    gate = "#define D328_AUTHORITY 1\n" + gate + "\n" + flush
(out / "gate.inc").write_text(gate)

digests = []
for p in (spec, dsp, src / "runtime_internal.hpp", eng,
          src / "dspine2_group_gate.hpp", src / "forward.cpp"):
    if p.exists(): digests.append(f"{sha(p)}  {p.relative_to(pin / 'candidate')}")
if arm == "cand":
    for p in (psrc / "runtime_internal.hpp", psrc / "forward.cpp", psrc / "engine.cpp"):
        digests.append(f"{sha(p)}  patched/{p.name}")
(out / "sources.sha256").write_text("\n".join(digests) + "\n")
print("extract", arm, out)
