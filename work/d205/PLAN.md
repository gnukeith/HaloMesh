# D205 PLAN - independent integer rounding oracle for the fused E4M3 mask

Scope: numerical engineering only. Work in `work/d205` of isolated worktree
`/workspace/HaloMesh`, core 5,
exclusive lock `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5`, one job,
[Local workflow details omitted.]
All reads of pinned inputs are read-only; nothing outside `work/d205` is edited.

## Dispatch and question

D205 asks whether the fused E4M3 active mask (and its E8M0 scale, E4M3 codes,
decoded activation values, and nonfinite flag) in `Q/d186/d169_bridge.hpp`
(`quantize_bf16_group`, `e4m3_encode`, `e4m3_decode`, `routed_activation_bf16`
rounding points) agrees with an independent integer-arithmetic oracle over:

- all finite BF16 code inputs (65,280 codes: signed zeros, 254 subnormals,
  65,024 normals; NaN/Inf excluded from the finite sweep and handled only as
  named corner policy cases);
- all E4M3 adjacent midpoints (126 positive magnitudes, exact ties and
  `nextafter` neighbors, both signs, plus 0, 448, >448, Inf, NaN);
- grouped 32-value shared-peak cases (position of peak, mixed signs, tails
  `used < 32`, zero groups, subnormal-scale boundary, huge-scale cases).

Rival to disprove: a mask derived before the E4M3 rounding point (raw/BF16
non-zero mask) is equivalent to the post-rounding mask. The bridge emits the
mask from the decoded E4M3 code; any finite BF16 lane whose scaled magnitude
rounds to E4M3 zero while its pre-rounding value is non-zero is a rival false
live bit.

Disqualifiers for the implementation under test (any one fails the handoff):
hidden non-zero (decoded magnitude non-zero with mask bit 0, or mask bit set
for a zero decoded value), spurious error/nonfinite flag on finite inputs, or
incorrect E8M0 scale code. Any first real mismatch must be reported with exact
input, expected vs observed, and a boundary regression test.

## Inputs (read-only, hashes bound in inputs.sha256)

- `Q/d186/d169_bridge.hpp` sha256
  `22eb869c9daac84d5622c3bc78c6be856a3d6340ee83e03acf3f91f6ae737d70` -
  implementation under test (Q/d186 manifest verified).
- `Q/d186/REPORT.md`, `PLAN.md`, `d186_producer.hip`, `d186_test.cpp`,
  `results.txt`, `results_clang.txt`, `results_san.txt` - producer claims and
  host model; treated as claims until checked against source.
- `Q/e224/*` (manifest verified, 16 entries), in particular the old
  `d169_bridge.hpp`, `d169_hip.hpp`, `d175_bf16_gfx1151.hip`,
  `w1v3_union_mask.patch`, `a139_rec_mask.patch`, `w2.hip`, `dense.hip`,
  `d5.hip`, `reference.hip`, `panels.log`, `d168_mapper.hpp`, `test_d169.cpp`,
  `manifest.sha256`, `inputs.sha256` - source-of-truth excerpts for the fused
  mask/consumer contract (source only; no HIP compile/run).
- `P/params.json` - `squared_relu_tanh_clamp_scale = 16.0`, routed geometry
  (`N=1536`, `K=7168`, `G=224`, `mxfp4`, 512 experts, top-10).
- `P/official-mlp.txt`, `P/official-moe.txt`,
  `P/official-mxfp4_routed_experts.txt`, `P/official-wide_residual.txt`,
  `P/official-model.txt` - primary excerpt of the official activation and
  MXFP8 quantize contract. No other public/private files read.

Policies verified absent: no HIP build/execution, no Rust/Cargo, no network,
no real weights/payloads, no tracked edits, no commits. Compilation/run uses
`flock -x .../limits/5 taskset -c 5`, `ulimit -c 0 -f 16384`,
`TMPDIR=work/d205`, `PYTHONDONTWRITEBYTECODE=1`, C++ flags
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`.

## Hypothesis H and falsifier

H: `d169_bridge.hpp` is bit-exact with an independent integer oracle for every
finite BF16 input and E4M3 midpoint: exact shared peak over used lanes, exact
E8M0 scale (smallest E8M0 power of two covering `peak/448`, with code 0 =
`2^-127`), exact E4M3 round-to-nearest-even at all ties, exact decoded F32
bits (signed zeros preserved), post-rounding mask, and no spurious nonfinite
flag; the BF16 relu-square path (F32 square then BF16 RNE) equals exact integer
BF16 multiply rounding.

Falsifier: the first finite BF16 code, E4M3 midpoint, or grouped corner where
the bridge differs from the integer oracle in scale, code, decoded bits, mask
bit, or nonfinite flag; or any case where the pre-rounding-mask rival differs
from the oracle mask and the bridge agrees with the rival, or a hidden nonzero
/ spurious error / incorrect scale exists. Exact first witness, expected vs
observed, and a regression test are required. If no mismatch exists, the
falsifier fails to falsify H and the oracle plus negative controls are handed
to the D202 integrator.

## Independent oracle design (integer arithmetic where exact)

`d205_oracle.hpp` (no dependency on `d169_bridge.hpp`, integer core):

- BF16 <-> exact integer significand/exponent (`value = m * 2^e`), exact
  magnitude ordering, exact F32 bit layout helpers.
- Exact BF16 relu-square: negative/zero -> BF16 `+0`; positive finite -> exact
  integer square rounded to BF16 RNE (handles normal/subnormal/overflow).
- Exact E4M3 grid: decode all 256 codes to exact values/F32 bits (NaN policy
  separate); exact encode from F32 bits by integer distance comparison to the
  127 finite magnitudes with tie-to-even code, saturation >448 -> `0x7f|sign`.
- Exact E8M0 from BF16 peak: integer search over E8M0 codes using
  `peak <= 7 * 2^(e-121)` (code 0 special `2^-127`), plus exact emulation of
  the official FP32 formula `peak * fl32(1/448)` by integer F32 multiply to
  expose any FP32-constant-vs-exact-rational discrepancy.
- Exact group quantize for 32 BF16 lanes: shared peak over `used` finite lanes
  (NaN policy matched explicitly and documented), scale, exact F32/exact scaled
  value, clamp `[-448,448]`, exact code/decoded/mask/nonfinite.
- Exact E8M0 decode and inverse; audit of `e8=254` unreachable from finite
  BF16 inputs and decode `2^127`.

`d205_test.cpp` (compiles against read-only `Q/d186/d169_bridge.hpp`):

1. Codec: all 256 E4M3 codes; all 126 adjacent midpoints (exact, `nextafter`
   down/up, both signs); 448/nextafter; >448; Inf/NaN; all grid points.
2. BF16 square rounding: all 65,280 finite BF16 codes as clamped relu input,
   exact integer square vs the F32-square-then-BF16-RNE used by the bridge.
   (Tanh output equality is NOT assumed or tested against a second libm.)
3. Quantizer exhaustive single-value/peak sweep: all 65,280 finite BF16 codes
   as `used=1` and as lane-0/31 shared-peak groups; compare scale/codes/
   decoded/mask/nonfinite; count signed-zero codes, E4M3 subnormals,
   saturation codes, active/inactive counts, reachable scale range.
4. E4M3-midpoint end-to-end: for all 126 midpoints and both signs, construct a
   BF16 lane exactly equal to `midpoint * 2^k` with shared peak
   `448 * 2^k` (BF16 exact) so `v` lands on the exact tie; verify tie-to-even
   code, decoded value, mask and scale through `quantize_bf16_group`.
5. Grouped corner cases: all ±0 mixes (distinct signed zero outcomes), NaN
   lanes (documented policy), tail `used=0..32` with nonzero tail garbage,
   peak at each of 32 lane positions, BF16 subnormal/scale boundary
   `peak = 7*2^-121` and neighbors, max finite BF16 peak, power-of-two
   multiples of 448, clamp ±448 endpoints, signed symmetry sweep.
6. Rival mask-before-rounding sweep: count all finite BF16 lanes (under shared
   peak sweep) where pre-rounding nonzero differs from post-rounding mask;
   report the minimal witness and a boundary regression test; verify bridge
   matches post-rounding oracle and has zero hidden nonzeros/errors/scales.
7. Negative controls (mutants): pre-rounding mask, tie-away-from-zero, wrong
   signed zero, scale off-by-one, truncation instead of RNE, and NaN peak
   handling. Each mutant must be rejected by the oracle check (two-edit proof
   that the check catches plausible defects).
8. Optional minimal producer integration check: synthetic small whole-expert
   shape with `produce_bridge`, oracle fed with bridge's own activated BF16
   codes (so tanh is not compared), verify output scale/act/mask/nonfinite
   parity, skipped-slot clearing, and tail bits.

## Ambiguities to resolve from excerpts

A1. Official `1.0 / 448.0` is a Python/Triton scalar applied to an FP32
tensor; C++ uses `1.0f / 448.0f`. Resolve by exhaustively comparing exact
rational scale, integer-emulated official FP32 formula, and bridge for all
BF16 peaks; report any difference.
A2. Subnormal-product round-up exception (`exponent==0 && mantissa<=0x400000`):
prove/check it equals exact ceil for every finite BF16 peak, including the
`peak=7*2^-121` (`2^-127` product) boundary.
A3. Official inverse formula `((254-e8)<<23)` yields 0 for `e8=254` though
`e8m0_decode(254)=2^127`; prove `e8=254` unreachable from any finite BF16 peak
(max reachable e8=246) and note the latent contract edge.
A4. NaN propagation in `tl.minimum`/`tl.maximum` and `tl.max` is not specified
in the excerpt (explicit `PropagateNan.ALL` appears only for relu). Finite
sweep is exact; NaN policy differences are reported as excerpt ambiguity, and
the bridge's flag/NaN path is fail-safe (sets nonfinite error), not silent.
A5. Device `tanhf` rounding vs host double tanh is not testable here; no
transcendental equality is assumed. Activation clamp BF16 rounding and square
are checked as exact rounding points given a BF16 clamp output; device tanh
parity remains explicitly open for the coordinator.
A6. Signed zero: `-0 * +0 = -0`, E4M3 code `0x80`, decoded `-0.0f`, mask
inactive; `+0` -> `0x00`. Count and verify distinct signed zeros.
A7. Saturation: official clamp to `[-448,448]` means the encoder receives only
in-range values for finite inputs; max finite codes `0x7e/0xfe`; `e4m3_encode`
values `>448` return NaN code by contract (tested, not reachable after clamp
for finite inputs).

## Cost, limits, expected outcome

Compile one small C++20 binary (~1-2 s), run exhaustive loops (~5-20 s,
<50 MiB RSS, no scratch beyond binary). No HIP, no cargo, no network, no
weights. Expected: exhaustive agreement (H holds) or a precise first witness
disqualifying the bridge/rival; either way the oracle header and regression
test are handed to D202 with exact command, hashes, and observed counts.

## Deliverables

`PLAN.md`, `d205_oracle.hpp`, `d205_test.cpp`, `run.sh`, `results.txt` (and
any clang/gcc cross-check), `REPORT.md`, `inputs.sha256`, `manifest.sha256`.
Everything under `work/d205`; removal of that directory removes the lane.
