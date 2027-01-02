#!/usr/bin/env python3
"""D325 source-bound slices: orig=pinned y21, mb4=pinned mb4, y23=pinned y23."""
from pathlib import Path
import hashlib, os, sys

arm, out = sys.argv[1], Path(sys.argv[2])
cycle = Path(os.environ.get("CYCLE", "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"))
here = Path(__file__).resolve().parent
assert arm in ("orig", "mb4", "y23")

PINS = {
    "orig": ("y21", "a52b7fdd24c1ecadf0aaec499d22e0f3a5d6f1506e8d46633e5fa1af31651a17"),
    "mb4": ("mb4", "5dd3bd38c5dffe074f3387a6513b8b76237161d671c15221336d966d5f55d24c"),
    "y23": ("y23", "1a497df45b8bb369a41676d5222bd8873f548d90ec0fa5f09be918fed8736610"),
}
tag, man_hash = PINS[arm]
pin = cycle / "pinned" / tag
base_pin = cycle / "pinned" / "y21"

def sha(p): return hashlib.sha256(p.read_bytes()).hexdigest()
def check(p, d):
    if sha(p) != d: raise SystemExit(f"input hash mismatch: {p}")

check(pin / "manifest.sha256", man_hash)
for line in (pin / "manifest.sha256").read_text().splitlines():
    h, name = line.split("  ", 1)
    check(pin / name, h)

root = pin / "candidate"
if arm == "mb4" and os.environ.get("D325_MB4_ROOT"):
    root = Path(os.environ["D325_MB4_ROOT"])
base = base_pin / "base"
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

src = root / "runtime/src"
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
    # D325 real-type fix: real ModelWeights::dspine2 is std::unique_ptr<Dspine2W>;
    # uint32_t(e.w.dspine2) is ill-formed, uint32_t(bool(e.w.dspine2)) is required.
    old = "uint32_t(e.w.dspine2)"
    new = "uint32_t(bool(e.w.dspine2))"
    if old not in gate: raise SystemExit("expected real-type expression not found in gate")
    gate = gate.replace(old, new)
    gate = ("// D325 source: pinned/" + tag + "/candidate/runtime/src/dspine2_group_gate.hpp\n"
            "// D325 real-type fix at line 84: uint32_t(bool(e.w.dspine2))\n") + gate
(out / "gate.inc").write_text(("#define D325_GATE 1\n" + gate) if arm != "orig" else "")

digests = []
for p in (spec, dsp, src / "runtime_internal.hpp", eng,
          src / "dspine2_group_gate.hpp", src / "forward.cpp"):
    if p.exists(): digests.append(f"{sha(p)}  {p.relative_to(root)}")
(out / "sources.sha256").write_text("\n".join(digests) + "\n")
print("extract", arm, out)
