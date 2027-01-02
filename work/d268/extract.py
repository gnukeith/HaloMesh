#!/usr/bin/env python3
"""Source-bound slice builder for D268 (Y21 candidate + Y20/v8 controls)."""
from pathlib import Path
import hashlib
import os
import sys

OUT = Path(sys.argv[1])
CYCLE = Path(os.environ.get("CYCLE", "/tmp/hm-delivery-study.CoKUaGGX/review/cycle"))
Y21 = CYCLE / "pinned/y21"
Y20 = CYCLE / "pinned/y20"
V = CYCLE.parent / "reference-v8/kernels"

Y21_MANIFEST = "a52b7fdd24c1ecadf0aaec499d22e0f3a5d6f1506e8d46633e5fa1af31651a17"
Y21_PATCH = "1e60300649ac8ec1f445ba2e8c7e57db80c01cb083722910a0bcaf0cb61f0167"
Y20_MANIFEST = "8d4acbe2ecc0dee8768435ad846d61fd8ce0e0d446a82f07952c72d67cbca1e1"
Y20_PATCH = "f8d396741467082bfa0666b309684136873e8e5e30ee7f44133ab7047cad6bb0"


def sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def same(p: Path, digest: str, label: str = "") -> None:
    if not p.is_file():
        raise SystemExit(f"missing input: {p} {label}")
    got = sha(p)
    if got != digest:
        raise SystemExit(f"input hash mismatch: {p} {label}: {got} != {digest}")


def verify_pin(pin: Path, manifest_sha: str, patch_sha: str) -> None:
    same(pin / "manifest.sha256", manifest_sha, "manifest")
    same(pin / "candidate.patch", patch_sha, "patch")
    for line in (pin / "manifest.sha256").read_text().splitlines():
        dig, name = line.split("  ", 1)
        same(pin / name, dig, "manifest entry")


verify_pin(Y21, Y21_MANIFEST, Y21_PATCH)
verify_pin(Y20, Y20_MANIFEST, Y20_PATCH)

# Reference-v8 kernels used for extraction/control must equal y21 base (manifest bound).
for rel in [
    "runtime/src/spec.cpp", "runtime/src/engine.cpp", "runtime/src/forward.cpp",
    "runtime/src/math.cpp", "runtime/src/prefix.cpp", "runtime/src/dspine2.cpp",
    "runtime/src/runtime_internal.hpp",
]:
    same(V / rel, sha(Y21 / "base" / rel), f"V vs y21 base {rel}")

CAND = Y21 / "candidate"
BASE = Y21 / "base"
Y20C = Y20 / "candidate"


def lines(root: Path, rel: str, a: int, b: int, first_sub: str, last_sub: str,
          rename=None, tag=None) -> str:
    raw = (root / rel).read_text().splitlines(True)
    if a < 1 or b > len(raw) or a > b:
        raise SystemExit(f"bad range {rel}:{a}-{b}")
    chunk = raw[a - 1 : b]
    first = chunk[0].strip()
    last = chunk[-1].strip()
    if first_sub not in first:
        raise SystemExit(f"first-line anchor mismatch {rel}:{a}: {first!r} !~ {first_sub!r}")
    if last_sub not in last:
        raise SystemExit(f"last-line anchor mismatch {rel}:{b}: {last!r} !~ {last_sub!r}")
    data = "".join(chunk)
    if rename:
        for old, new in rename:
            if old not in data:
                raise SystemExit(f"rename target absent: {old!r} in {rel}:{a}-{b}")
            data = data.replace(old, new)
    return f'#line {a} "{tag or rel}"\n' + data


def fixture(text: str) -> str:
    return text.replace("Engine &", "Fixture &").replace("DraftRunner &", "FixtureRunner &")


# ------------------------------------------------------------------ types
(OUT / "types.inc").write_text(
    lines(CAND, "runtime/src/runtime_internal.hpp", 1514, 1521,
          "uint64_t kv_generation = 0;", "uint32_t shortlist = 4096")
)

# ------------------------------------------------------------------ logic (y21)
logic = []
logic.append(lines(CAND, "runtime/src/spec.cpp", 12, 19,
                   "static inline uint64_t mix64(uint64_t x)", "}",
                   tag="spec.cpp"))
logic.append(fixture(lines(CAND, "runtime/src/spec.cpp", 24, 38,
                           "bool spec_greedy(", "}", tag="spec.cpp")))
logic.append(lines(CAND, "runtime/src/spec.cpp", 188, 216,
                   "SpecVerifyMode spec_verify_mode(", "}", tag="spec.cpp"))
logic.append(lines(CAND, "runtime/src/spec.cpp", 944, 998,
                   "void TokenHistory::grow(", "}", tag="spec.cpp"))
logic.append(lines(CAND, "runtime/src/spec.cpp", 1000, 1076,
                   "uint32_t ngram_draft_extended(", "}", tag="spec.cpp"))
logic.append(fixture(lines(CAND, "runtime/src/spec.cpp", 1096, 1472,
                           "void allocate_drafts(", "}", tag="spec.cpp")))
logic.append(fixture(lines(CAND, "runtime/src/spec.cpp", 1474, 1523,
                           "hm_engine_status_t run_drafts(Engine &e", "}", tag="spec.cpp")))

# y21 candidate dspine2 (selector and consumers)
logic.append(lines(CAND, "runtime/src/dspine2.cpp", 24, 31,
                   "inline uint64_t dspine2_mix64(", "}", tag="dspine2.cpp"))
logic.append(fixture(lines(CAND, "runtime/src/dspine2.cpp", 325, 382,
                           "hm_engine_status_t dspine2_select_token(", "}",
                           tag="dspine2.cpp")))
logic.append(fixture(lines(CAND, "runtime/src/dspine2.cpp", 384, 426,
                           "hm_engine_status_t dspine2_pass1_prefix_lengths(", "}",
                           tag="dspine2.cpp")))
logic.append(lines(CAND, "runtime/src/dspine2.cpp", 428, 441,
                   "void dspine2_update_greedy_active(", "}", tag="dspine2.cpp"))
logic.append(lines(CAND, "runtime/src/dspine2.cpp", 443, 469,
                   "double dspine2_stream_min_cum_prob(", "}", tag="dspine2.cpp"))
logic.append(fixture(lines(CAND, "runtime/src/dspine2.cpp", 471, 592,
                           "hm_engine_status_t dspine2_hybrid_suffix_extend(", "}",
                           tag="dspine2.cpp")))
logic.append(fixture(lines(CAND, "runtime/src/dspine2.cpp", 594, 624,
                           "hm_engine_status_t dspine2_agree_error_and_payload(", "}",
                           tag="dspine2.cpp")))
logic.append(lines(CAND, "runtime/src/dspine2.cpp", 627, 778,
                   "static uint32_t dspine2_merge_topk_unordered_fast(", "}",
                   tag="dspine2.cpp"))
logic.append(lines(CAND, "runtime/src/dspine2.cpp", 780, 1030,
                   "void dspine2_merge_topk(", "}", tag="dspine2.cpp"))

# Y20 control selector (renamed symbols; same public shape without max_depth).
y20_fast_rename = [
    ("static uint32_t dspine2_merge_topk_unordered_fast(",
     "static uint32_t dspine2_merge_topk_unordered_fast_y20("),
]
y20_merge_rename = [
    ("dspine2_merge_topk_unordered_fast(", "dspine2_merge_topk_unordered_fast_y20("),
    ("void dspine2_merge_topk(", "void dspine2_merge_topk_y20("),
]
logic.append(lines(Y20C, "runtime/src/dspine2.cpp", 625, 769,
                   "static uint32_t dspine2_merge_topk_unordered_fast(", "}",
                   rename=y20_fast_rename, tag="y20/dspine2.cpp"))
logic.append(lines(Y20C, "runtime/src/dspine2.cpp", 771, 1010,
                   "void dspine2_merge_topk(", "}", rename=y20_merge_rename,
                   tag="y20/dspine2.cpp"))

# Original v8/base generic unordered selector control (y21 base == V).
v8_rename = [("void dspine2_merge_topk(", "void dspine2_merge_topk_v8(")]
logic.append(lines(BASE, "runtime/src/dspine2.cpp", 624, 813,
                   "void dspine2_merge_topk(", "}", rename=v8_rename, tag="v8/dspine2.cpp"))

logic.append(lines(CAND, "runtime/src/prefix.cpp", 10, 19,
                   "bool PrefixRequest::valid() const", "}", tag="prefix.cpp"))
logic.append(lines(CAND, "runtime/src/math.cpp", 19, 27,
                   "void split32_extents(", "}", tag="math.cpp"))
logic.append(lines(CAND, "runtime/src/engine.cpp", 1499, 1684,
                   "static void push32(", "}", tag="engine.cpp"))
logic.append(fixture(lines(CAND, "runtime/src/engine.cpp", 1688, 1726,
                           "static hm_engine_status_t batch_draft_counts(", "}",
                           tag="engine.cpp")))
(OUT / "logic.inc").write_text("".join(logic))

# Slot-plan body (engine.cpp:1866-1892), same production branch as D225.
(OUT / "slotplan.inc").write_text(
    lines(CAND, "runtime/src/engine.cpp", 1866, 1892,
          "plan.slots.push_back(meta);", "plan.slots[slot_index].token_count = count;",
          tag="engine.cpp")
)
(OUT / "consts.inc").write_text(
    lines(CAND, "runtime/src/engine.cpp", 23, 23,
          "static constexpr uint32_t kPlanMagic", "kPlanMagic", tag="engine.cpp")
)

# ------------------------------------------------------------------ math
math = []
math.append(lines(CAND, "runtime/src/math.cpp", 191, 336,
                  "uint64_t Rng::next()", "}", tag="math.cpp"))
math.append("""#line 409 "math.cpp"
// Scalar branch of exact_exp_into (same per-element exp, same scalar sum order).
static void exact_exp_into(const float *logits, double *out, int n, double inv_t, double maxv) {
    for (int i = 0; i < n; ++i) out[i] = std::exp(double(logits[i]) * inv_t - maxv);
}
""")
math.append(lines(CAND, "runtime/src/math.cpp", 428, 672,
                  "void build_distribution(", "}", tag="math.cpp"))
math.append(lines(CAND, "runtime/src/math.cpp", 674, 704,
                  "uint32_t sample_distribution(", "}", tag="math.cpp"))
(OUT / "math.inc").write_text("".join(math))

# ------------------------------------------------------------------ forward
fwd = lines(CAND, "runtime/src/forward.cpp", 496, 506,
            "static uint64_t mix64(uint64_t x)", "}", tag="forward.cpp")
fwd = fwd.replace("static uint64_t mix64", "static uint64_t fwd_mix64")
fwd = fwd.replace("Rng(mix64(mix64(seed ^ step)", "Rng(fwd_mix64(fwd_mix64(seed ^ step)")
fwd = fwd.replace("uint64_t mix64(uint64_t x)", "uint64_t fwd_mix64(uint64_t x)")
(OUT / "forward.inc").write_text(fwd)

# Verbatim verify_one_row lambda body from V/y21 forward.cpp:3133-3201.
ver = lines(CAND, "runtime/src/forward.cpp", 3133, 3201,
            "auto verify_one_row = [&](uint32_t j, uint32_t &out_tok,",
            "};", tag="forward.cpp")
(OUT / "verify_one_row.inc").write_text(ver)

# Verbatim forward.cpp source range 3133-3230 for reference/binding audit.
(OUT / "verify_loop.inc").write_text(
    lines(CAND, "runtime/src/forward.cpp", 3133, 3230,
          "auto verify_one_row = [&](uint32_t j, uint32_t &out_tok,",
          "continue;", tag="forward.cpp")
)

print("extract ok", OUT)
