# D183 PLAN — low-register 2-row unmasked HMNL dense W2 (G_MAX=224)

Assignment: E neuron engineer, core 1, Q/e224 + Q/a139 + Q/d168.

## Decision

Does a tile-64 / two-row-per-lane unmasked HMNL dense kernel keep e224
`dense.hip`'s exact per-row arithmetic/validation while dropping VGPRs from
108 into the <=40..64 class (2–3 blocks/CU vs 1 on 8-wave blocks)?

## Inputs / pinned bodies

- `e224/dense.hip`: 4 rows/lane, tile128, grid ceil(N/128), p[4][4]+sum[4],
  shared 8x128, 32-bit scale word, 16-bit nibble load; cross-built 108 VGPR.
- `e224/reference.hip` (=a139 w2.hip minus `<224>` instantiation): 2 rows/lane,
  tile64, masked with skip/preserve_zero, shared 8x64, 16-bit scale, 8-bit
  nibble; 36 VGPR.
- `e224/w2.hip`: same body with `<224>` explicit instantiation.
- `d168`: whole-expert G=224 record geometry N=1536, K=7168, 224 groups;
  mapper packs HMNL v1 scales ss=ceil128(N), nibble cols cs=128*ceil256(N).

## Candidate (work/d183/w2_dense2.hip)

- Same namespace error tags {shape1,activity2,scale4,result8}, same atomicOr
  after one barrier, same uniform early shape exit; grid ceil(N/64), block256.
- Stage: lane l owns rows tile*64+2l, +1. Load uint16 scale, uint8 nibble byte.
  p[2][4], sum[2], unroll 8, same q=(j/2)%4, same v=(p0+p1)+(p2+p3),
  term=(v*asc)*ws, sum+=term, same finish tree (v0+v2)+(v1+v3) with
  partial[8][64], col=t/2+(t%2)*32.
- No mask pointer/load/branch; unconditional FMAs -> identical signed zero
  and order to dense.hip per row.
- Validation exact: asc check, scale byte!=255, mag>=inf or (mag!=0 && j>=used),
  output nonfinite reject. Dense4's scale check covers a 128-row supertile;
  candidate covers own 64 rows plus, on the one unpaired last low tile when
  ceil(N/64) is odd, its 64-row sibling padding scales (one extra b16 load).
- G_MAX=224 explicit instantiation, HIP guard/pragmas as e224.

## Experiment

- `check.cpp` CPU staged replay of all three included bodies (dense_orig,
  reference_orig, candidate), independent scalar table/ldexp model, 4
  input/output flush modes, exact u32 bit compare of y and error status.
- Tests: signed-zero witness, crafted p-tree and (v*asc)*ws/mul-order rounding
  witnesses, full N=1536 G=224 K=7168 U=1/2 all-live/dead/single/random/
  conservative masks, odd N tails (1,31,37,63,64,65,127,129,1535), odd K tails
  incl 7160 and all 1..32, shape/fault controls, padding-sibling scale fault,
  stale-output bounds.
- Mutants (sed on candidate, each must fail): row-pair swap, p-tree flatten,
  finish-tree swap, mul-order swap, missing tail-j check, missing inf check,
  asc mantissa check drop, high-byte scale check drop, result nonfinite check
  drop, padding sibling check drop, grid divisor 128.
- Quantify full-native wave-LDG/act/FMA counts, 32B sectors, issue/occupancy
  breakpoints for wave32 512 VGPR/SIMD granule8 (2x16 max waves/SIMD=32/CU),
  1 barrier + release/acquire ordering, extra bytes/instructions dense2 vs
  dense4 and vs sparse. No HIP build (coordinator cross-compiles).

## Falsifier / disposition

Reject if any fixture bit status differs from dense.orig (or from sparse on
valid live masks), or if cross-build >64 VGPR (no occupancy win) / spills.
Measured scope: synthetic CPU L3 parity + L1 ISA counts; no device timing.
Next: coordinator cross-build `<224>`, read vgpr_count/spills, then matched
full-work device differential/timing (dense4 vs dense2 vs sparse).
