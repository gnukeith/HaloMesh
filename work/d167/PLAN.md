# D167 PLAN - w2.hip preserve_zero guard on native W2 input codewords

## Question / decision
A139 `w2.hip:46-64` sets per-group `preserve_zero` when any nonzero `|x| < 2^-102`
and from then reads+FMAs every dead j. Is that guard (a) sufficient and (b) necessary
for bit-exact output vs dense on ACTUAL native activation codewords + legal E8M0/asc
scales, all 4 denorm mode combos; and what is the smallest strictly safe guard/threshold
(and its physical-read cost)?

## Native codeword sets (from root docs / d142 / d147 / d150)
- routed MXFP8 encoded: x = E4M3 code value (nonneg k*2^-9, k=0..229376, <=448),
  asc = E8M0 scale 2^(s-127) (s 0..254; s=0 group q=0 in fused quantizer).
- routed already-scaled: x = code*scale (4 significant bits, min nonzero 2^-135 for
  s=1), asc=1 (or residual asc); BF16 pre-quant activation nonneg min subnormal 2^-133.
- dense/shared BF16 W2: x,w both BF16 (E2M1 decode is only w2.hip routed path; noted
  separately because x-only exponent guard cannot cover BF16 weight underflow).
- general A139 contract: arbitrary finite FP32 x incl negative tiny subnormal.

## Model / invariant to prove + exhaustively test
A skip is exact iff no state-changing FMA is omitted: before first tiny x, p starts +0
and all products/sums on a lattice L>=2^-126 (normal), so p in {+0, normals}; an FMA
with x=+-0 and any E2M1 nibble/mode returns p unchanged (p normal/+0 unaffected by
in/out flush; +0+(-0)=+0 RN). Once tiny x sets guard, all later j execute = dense.
Test transitions exhaustively: all 4 modes x 16 nibbles x all reachable p classes
lattice/subnormal/-0/+0 across native x grids (all E4M3 codes x exponents, BF16,
general exponent bins), then full 32-j group state DP and full w2.hip vs dense on
minimal witnesses + randomized/edges; negative controls: no guard, old zero-fill,
threshold too low/high, guard reset per pair, x=-0 tag, out/in flush.

## Simplification candidates
- encoded E4M3+asc: nonzero x>=2^-9 -> guard statically dead; omit guard (or claim only).
- already-scaled 4-bit grid / BF16 grid: threshold can be native-specific
  2^-122 (E4M3*2^s, spacing E-3 * 1/2 >=2^-126) / 2^-118 (BF16) instead of general 2^-102;
  check min/max all exponent fields, subnormal x.
- physical reads: count extra dead-byte reads when guard fires by exponent bin; compare
  skipping dead (only while safe), current per-group guard, per-pair guard, and
  validity under invalid-mask/tail tags.

## Artifacts
`guard.cpp` (strict FP, includes a139/w2.hip copy verified by sha), `guard.py` maybe
for enumeration, `run.sh` locked core 5 + limits, results.txt, checksums, REPORT.md.
No HIP build/hardware/network/checkout edits. Failures preserved.
