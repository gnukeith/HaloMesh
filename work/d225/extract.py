#!/usr/bin/env python3
"""Build source-bound slices for d225 from pinned y20 candidate/base."""
from pathlib import Path
import os, sys

import hashlib
out = Path(sys.argv[1])
cycle = Path(os.environ.get("CYCLE", "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"))
pin = cycle / "pinned/y20"
def same(p, digest):
    if hashlib.sha256(p.read_bytes()).hexdigest() != digest:
        raise SystemExit(f"input hash mismatch: {p}")
same(pin / "manifest.sha256",
     "8d4acbe2ecc0dee8768435ad846d61fd8ce0e0d446a82f07952c72d67cbca1e1")
same(pin / "candidate.patch",
     "f8d396741467082bfa0666b309684136873e8e5e30ee7f44133ab7047cad6bb0")
for line in (pin / "manifest.sha256").read_text().splitlines():
    sha, name = line.split("  ")
    same(pin / name, sha)
cand = pin / "candidate/runtime/src"
base = pin / "base/runtime/src"


def lines(root, file, a, b, rename=None, tag=None):
    data = "".join((root / file).read_text().splitlines(True)[a - 1 : b])
    if rename:
        for old, new in rename:
            data = data.replace(old, new)
    return f'#line {a} "{tag or file}"\n' + data


def fixture(t):
    return t.replace("Engine &", "Fixture &").replace("DraftRunner &", "FixtureRunner &")


# Fixture config knobs copied verbatim from runtime_internal.hpp 1514-1521.
(out / "types.inc").write_text(lines(cand, "runtime_internal.hpp", 1514, 1521))

logic = []
logic.append(lines(cand, "spec.cpp", 12, 19))  # spec mix64
logic.append(fixture(lines(cand, "spec.cpp", 24, 38)))  # spec_greedy, spec_q_release
logic.append(lines(cand, "spec.cpp", 188, 216))  # verify_mode, verify_plan
logic.append(lines(cand, "spec.cpp", 944, 998))  # TokenHistory grow/append, ngram_draft
logic.append(lines(cand, "spec.cpp", 1000, 1076))  # ngram_draft_extended
logic.append(fixture(lines(cand, "spec.cpp", 1096, 1472)))  # alloc/pack/plan/propose/resolve/run_budgeted
logic.append(lines(cand, "dspine2.cpp", 24, 31))  # dspine2_mix64
logic.append(fixture(lines(cand, "dspine2.cpp", 323, 380)))  # select_token
logic.append(fixture(lines(cand, "dspine2.cpp", 382, 424)))  # pass1_prefix_lengths
logic.append(lines(cand, "dspine2.cpp", 426, 439))  # update_greedy_active
logic.append(lines(cand, "dspine2.cpp", 441, 467))  # stream_min_cum_prob
logic.append(fixture(lines(cand, "dspine2.cpp", 469, 590)))  # hybrid_suffix_extend
logic.append(fixture(lines(cand, "dspine2.cpp", 592, 622)))  # agree_error_and_payload
logic.append(lines(cand, "dspine2.cpp", 625, 769))  # unordered fast
logic.append(lines(cand, "dspine2.cpp", 771, 1010))  # y20 merge (fast+generic)
logic.append(lines(base, "dspine2.cpp", 624, 813,
                   rename=[("void dspine2_merge_topk(", "void dspine2_merge_topk_base(")],
                   tag="base/dspine2.cpp"))
logic.append(lines(cand, "prefix.cpp", 10, 19))  # PrefixRequest::valid
logic.append(lines(cand, "math.cpp", 19, 27))  # split32_extents/offset
logic.append(lines(cand, "engine.cpp", 1499, 1684))  # push32/rd32/plan words/valid/parse
logic.append(fixture(lines(cand, "engine.cpp", 1688, 1726)))  # batch_draft_counts
(out / "logic.inc").write_text("".join(logic))

(out / "slotplan.inc").write_text(lines(cand, "engine.cpp", 1866, 1892))

math = []
math.append(lines(cand, "math.cpp", 191, 336))  # Rng + sample_logits
math.append("""#line 409 "math.cpp"
// Scalar branch of exact_exp_into (same per-element exp, same scalar sum order).
static void exact_exp_into(const float *logits, double *out, int n, double inv_t, double maxv) {
    for (int i = 0; i < n; ++i) out[i] = std::exp(double(logits[i]) * inv_t - maxv);
}
""")
math.append(lines(cand, "math.cpp", 428, 672))  # build_distribution
math.append(lines(cand, "math.cpp", 674, 705))  # sample_distribution + engram hist
(out / "math.inc").write_text("".join(math))

fwd = []
t = lines(cand, "forward.cpp", 496, 506)
t = t.replace("static uint64_t mix64", "static uint64_t fwd_mix64")
t = t.replace("Rng(mix64(mix64(seed ^ step)", "Rng(fwd_mix64(fwd_mix64(seed ^ step)")
(out / "forward.inc").write_text(t)

# Constants used by plan_build_words (engine.cpp:23).
(out / "consts.inc").write_text(
    '#line 23 "engine.cpp"\nstatic constexpr uint32_t kPlanMagic = 0x484D5035u;\n'
)
print("extract ok", out)
