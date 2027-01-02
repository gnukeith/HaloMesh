# D206 PLAN — does D184's signed-zero witness survive native E4M3+E8M0 scaling?

## Decision / falsifier

Question: under D186's exact W2 operands — `act = decode_E4M3(code)` (finite grid,
min nonzero `2^-9`, signed zero allowed), separate `asc = E8M0(code 0..254)`,
`ws = E8M0(code 0..254)`, E2M1 weights, post-rounding active mask + force mask —
does e224's matched skip-zero/no-replay produce a different bit pattern from the
full-lane dense reference in any of the 4 DAZ/FTZ modes?

Falsifier for the scope proof: one legal `(x, w, mask, asc, ws, mode)` case
where `dense != noreplay` (bits or status). Also test a mutation that folds scale
before the FMA (the only way D184's `x=2^-126` operand can appear).

## Exact domains

- E4M3FN codes 0..126 magnitudes (7 subnormals + 119 normals, max 448) x sign,
  plus signed zero; code 0x7f NaN as nonfinite control. `e4m3_nonzero` is mask.
- E2M1 16 codes (incl `-0`, `+0`); E8M0 codes 0..254 (0 -> `2^-127`, 1..254 ->
  `2^(s-127)`), 255 rejected/control.
- Modes 0=DAZ+FTZ, 1=FTZ, 2=DAZ, 3=no-flush; per-op input/output flush wrappers
  identical to d184: `flush_in if bit0==0`, `flush_out if bit1==0`.
- Arithmetic: e224 4 FMA chains `q=(j/2)%4`, `v=(p0+p1)+(p2+p3)`,
  `term=(v*asc)*ws` (scale AFTER multiply, not moved), `sum+=term` per wave
  `g mod 8`, finish tree `(p0+p4)...`. Dense=all 32 lanes; guard=live||preserve
  (`|x|<2^-102`); noreplayME10=`x!=0 || force`; liveonly=mask.

## Executable artifacts (all in work/d206, one core lock 6)

1. `d206.cpp` exact bit-level host oracle (strict FP, MXCSR FTZ/DAZ cleared):
   - exhaustive single-lane FMA dead-lane no-op + p-grid invariant over all
     E4M3 signed values, all 16 E2M1, modes, boundary p;
   - exhaustive group-v dense/guard/noreplay equality over E4M3 subnormal/signed
     zero sweep + 2-lane/4-chain mixed groups;
   - full 255x255 asc/ws sweep x v boundary grid x 4 modes for term table and
     separate-vs-folded-scale divergence count;
   - exhaustive term/wave/finish signed-zero transitions;
   - structured/random full-kernel legal G in {1,2,17,24,224}, force/tail/signed
     zero/E8M0 extreme placements, all 4 modes;
   - D184 witness literal (expect mismatch as BF16 control), D186 quantizer
     py/cpp replay on it (expect collapse to zero code/scale0), native mapped
     G17 wave skeleton, and scale-before-FMA mutation witnesses (M1 fold asc,
     M2 fold asc*ws) with legal E4M3 code1 (`2^-9`) x E8M0 code10 (`2^-117`).
2. `run.sh`: verify 5 Q manifests, compile `-std=c++20 -O3 -DNDEBUG -Wall -Wextra
   -Werror -fno-fast-math -ffp-contract=off`, run under
   `flock -x .../limits/6 taskset -c 6`, ulimit -c 0 -f 16384,
   TMPDIR=work/d206; capture observed.txt + timing/RSS.
3. `oracle_check.py`: independent Fraction/stdlib check of witness/mutation rows
   against C++ dumped JSON; cross-check D184 raw witness output against Q/d184
   oracle functions; checks exact hashes/inputs.

## Proof to write in REPORT

- `P` invariant: p chains ∈ `{+0} ∪ 2^-10 Z` normal; never -0/subnormal/mode
  dependent; dead `±0` lane is exact no-op for all w/±0/modes -> v same dense vs
  skip; post-dot scale identical -> bitwise equality all modes. Guard condition
  `mag < 25<<23` never fires (`min |x|=2^-9 bits 0x3b000000 > 0x0c800000`).
- D184 literal `x=2^-126` unreachable: not E4M3 grid; producer quantizer gives
  scale code0/inv0/code0 on those groups.
- Mutation shows survivor exactly when scale moves before FMA (then guard
  threshold on per-lane scaled x triggers and D184 G17 signs return).
- Preconditions for E: separate scale after dot + E4M3 decoded act + post-
  rounding active mask + force + valid codes, scale255/NaN/tail guards kept.
