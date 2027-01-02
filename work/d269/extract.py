#!/usr/bin/env python3
"""Source-bound slices for D269: orig(Y21), mb4(Y21+two-phase gate), new(Y21+D161 gate)."""
from pathlib import Path
import hashlib, os, sys

arm, out = sys.argv[1], Path(sys.argv[2])
cycle = Path(os.environ.get("CYCLE", "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"))
pin = cycle / "pinned/y21"
here = Path(__file__).resolve().parent
assert arm in ("orig", "mb4", "new")

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p, d):
    if sha(p) != d: raise SystemExit(f"input hash mismatch: {p}")

# Pin Y21 manifest and its contents before reading.
check(pin / "manifest.sha256", "a52b7fdd24c1ecadf0aaec499d22e0f3a5d6f1506e8d46633e5fa1af31651a17")
for line in (pin / "manifest.sha256").read_text().splitlines():
    h, name = line.split("  ", 1)
    check(pin / name, h)

root = {"orig": pin / "candidate", "mb4": here / "mb4", "new": here / "new"}[arm]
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
    # include leading static/inline line containing needle itself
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

src = root / "runtime/src"
spec, dsp, eng = src / "spec.cpp", src / "dspine2.cpp", src / "engine.cpp"

# Fixture config knobs copied verbatim from runtime_internal.hpp 1514-1521 (Y21 unchanged).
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
        "Dspine2DraftBudget &, Dspine2GroupGate * = nullptr);\n") if arm != "orig" else \
       "hm_engine_status_t run_drafts_budgeted(Fixture &, const DraftBatch &, uint64_t, Dspine2DraftBudget &);\n"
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

gate = ""
if arm != "orig":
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
(out / "gate.inc").write_text(("#define D269_GATE 1\n" + gate) if arm != "orig" else "")

digests = []
for p in (spec, dsp / "dspine2.cpp", dsp / "runtime_internal.hpp", eng,
          dsp / "dspine2_group_gate.hpp"):
    if p.exists(): digests.append(f"{sha(p)}  {p.relative_to(root)}")
(out / "sources.sha256").write_text("\n".join(digests) + "\n")
print("extract", arm, out)
