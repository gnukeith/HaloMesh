# D206 REPORT — D184 signed-zero witness under native E4M3 + separate E8M0 scale

## Verdict

**The literal D184 G17 witness does not survive D186 native operands; the
dense-vs-no-replay gap is structurally dead in the 4-chain p tree and reappears
the moment scale is folded before the FMA.**

- Literal D184 `x=2^-126`: not on the E4M3 grid (`e4m3_encode(2^-126)=0x00`,
  decode `+0`). Through D186's producer/quantizer all 17 groups become
  `scale=code0 (2^-127), inv=0, act=+0, active=0`; W2 output is `00000000` in
  all 4 modes (no signed-zero state at all).
- Native legal wave skeleton (`act=1.0 code0x38`, `asc=ws=2^-63 code64`)
  reaches D184's `+0 / -0 / -2^-127` partials and `00000000` output in modes
  0/1/2 (mode3 `81600000` vs D184 `81c00000`), but `dense = guard = noreplay`
  in every mode (legal=1, bad=0).
- Scale-before-FMA mutation (`xs=x*asc` before FMA, `term=v*ws`) with legal
  `act=2^-9 (E4M3 code1)` and `asc=2^-117 (E8M0 code10)` gives `xs=2^-126`:
  **dense/guard = `00000000`, noreplay = `80000000` in modes 0/1/2; all
  `81c00000` in mode3** — exact D184 outputs/modes with code-legal operands.

## Exact finite domain (native legal operands)

Let `X` be E4M3FN decoded finite values (254 signed: 7 subnormal mags
`m*2^-9`, 119 normal mags, ±0; `min nonzero = 2^-9 = 0x3b000000`, max 448
`0x43e00000`), `W` the 16 E2M1 codes (incl `±0`, min nonzero 0.5), and
`A=Ws=E8M0 0..254` → positive `{2^-127} ∪ {2^(s-127)}` (code0 is the only
subnormal scale; code255 rejected/bad-scale). Modes: 0=DAZ+FTZ,1=FTZ,2=DAZ,3=none,
per op: `flush_in` bit0==0, `flush_out` bit1==0.

1. **Guard is statically false.** e224 `preserve_zero |= mag!=0 && mag<25<<23`
   (`2^-102`). Every nonzero E4M3 magnitude has bits `>=0x3b000000 >
   0x0c800000`; NaN mag `0x7fc00000` also false. `CODEC preserve_would_fire=0`
   over 254/254 round-tripped signed finite codes.
2. **p invariant.** Four chains `q=(j/2)%4`, p starts `+0`, `p'=fma(x,w,p)`.
   Products are `0` (signed) or `|x*w|∈[2^-10,2688]`, exact multiples of
   `2^-10`, hence normal FP32. By induction on RN:
   - `x=±0` (or `w=±0`): `fma(±0,w,p)=p` for every valid `p` (`+0` included:
     `+0 + -0 = +0`); dead/zero lane is an exact no-op for all 16 w and all
     modes.
   - `p=+0`, nonzero product: nonzero grid; exact cancellation of nonzero
     terms / `p=-prod` gives `+0`; opposite-zero add never produces `-0`.
   - Therefore `p ∈ P = {+0} ∪ {k·2^-10 : |p|≥2^-10 normal}`, **never `-0`,
     never subnormal**, and all 4 modes give identical p/FMA because inputs
     & outputs are normal/+0 (`FMA_INV 406400 checks, mode_diff=0`).
3. **v invariant.** `v=(p0+p1)+(p2+p3)` ∈ `{+0} ∪ 2^-10·Z, |v|≤86016`
   (32·6·448), never `-0`/subnormal, mode-independent (`SUBNORMAL_SWEEP
   16256`, `PAIR_CHAIN 209792`, both 0 diff over all E4M3 subnormal/zero
   sign combos + 4-chain mixed groups).
4. **Term scale after dot.** `term=(v*asc)*ws`, both positive powers of two.
   Sign(term)=sign(v) or `+0` when v=+0; zeroness under DAZ/FTZ is determined
   only by v=0, scale codes, and mode. Moving order to `(v*ws)*asc` or
   `v*(asc*ws)` changes **13,524–74,200 of 1,235,475** cells/mode
   (`TERM_GRID`), so keep `(v*asc)*ws`; it does not affect dense-vs-skip.
5. **Sum/finish identical.** Same terms per group for dense/guard/liveonly/
   no-replay ⇒ same wave sums (g mod 8 ascending) and finish tree
   `(v0+v2)+(v1+v3)`. Dense only differs by executing dead `±0` lanes /
   live zero force lanes, which are p-no-ops. Exhaustive wave seq length4
   (12^4×4 = 82,944) and finish tree (6^8×4 = 6,718,464) show exact signed-zero/
   subnormal propagation (`FINISH_TREE fail=0`); kernel search 1580 legal
   trials G∈{1,2,17,24,224}, force/tail/signed-zero/extreme scales:
   `25,280 policy·mode cases, diff=0`, nonbad 20,936 + overflow status 4,344.
   **Proof scope: all N rows independent (same p[2][4] per lane), any G,
   tails/force; dense ≡ guard ≡ no-replay ≡ liveonly bitwise+status.**

### TERM_GRID (255×255 scales × 19 v reps × 4 modes = 1,235,475/mode)

| mode | +0 | -0 | +sub | -sub | +norm | -norm | special | ord `(v*ws)*asc` diff | ord `v*(asc*ws)` diff |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 143314 | 78289 | 0 | 0 | 429111 | 429111 | 155650 | 23392 | 31464 |
| 1 | 141782 | 76757 | 0 | 0 | 430643 | 430643 | 155650 | 26360 | 33060 |
| 2 | 119665 | 54640 | 23649 | 23649 | 429111 | 429111 | 155650 | 25268 | 74200 |
| 3 | 114031 | 49006 | 24542 | 24542 | 433852 | 433852 | 155650 | 13524 | 25930 |

Extreme placements (`EXTREME_TERM`, v=±1): `asc=0` collapses to ±0 under
DAZ modes (0/2) and to `±2^-127` under modes1/3; `ws=0` survives only outside
DAZ (mode3 `(1·2^127)·2^-127=1.0`; mode0/2 `±0`); `254×254` → `±inf`
(result bad=8, no write). Signed zero is never created from nonzero v with a
+0 scale unless mode flush/DAZ.

## D184 mapping / controls (executed)

| case | mode0 | mode1 | mode2 | mode3 |
|---|---|---|---|---|
| D184 raw dense/guard | `00000000/0` | `00000000/0` | `00000000/0` | `81c00000/0` |
| D184 raw noreplay | `80000000/0` | `80000000/0` | `80000000/0` | `81c00000/0` |
| MAPPED legal dense/guard/noreplay | `00000000/0` | `00000000/0` | `00000000/0` | `81600000/0` |
| MUT_FOLD_ASC/BOTH dense/guard | `00000000/0` | `00000000/0` | `00000000/0` | `81c00000/0` |
| MUT_FOLD_ASC/BOTH noreplay | `80000000/0` | `80000000/0` | `80000000/0` | `81c00000/0` |

- `D184_PRODUCER`: `total_active=0 distinct_scales=1 scale_code=0`, all modes
  `00000000/00000000`; `D186_REACH` confirms BF16 `0x2000` → routed activation
  `0x0080` before quantization; `D186_QUANT` `0x0080` peak → code0/inv0/active0.
- `MUT_EXT`: `ac=10,wc=127` is the only clear gap row (`diff_dn=1` modes0/1/2;
  mode3 all `81c00000`); `ac=0/1` collapse, `ac=10,wc=254` → normal `c1400000`
  all equal, `ac=254` rows overflow/DAZ-controlled, all dense==noreplay.
- Edge controls: tail `K_live=31` with `-0` tail lane equal (`3f800000/0`);
  forced live `-0` lane equal (`3f800000/0`, bad0); `ws=255` all policies
  `7f800000 bad=12 written=0` (scale+result, no write).

## Scale-before-FMA mutation (exact source diff)

`mutation_w2.patch` (verified applied to a copy of Q/e224/w2.hip, sha
`78342355...`): keep original x for validation; compute
`x = __fmul_rn(xr, asc[a])`, `preserve_zero` on **xmag**, FMA uses `x`,
post-dot `term = v * ws`. Host oracle `FOLD_ASC` is bit-identical to this
patch; `FOLD_BOTH` also folds ws into x (`xs=(x*asc)*ws`, term=v) — same
G17 witness outputs above.

## Valid preconditions to E (separate-scale e224 body)

1. **P1 grid**: `act[j] = decode_E4M3(code)` finite, code nonzero ⇔ active bit;
   ±0 both signs; NaN code 0x7f → nonfinite/active error path. Do not feed raw
   F32/BF16/pre-scaled mid as act.
2. **P2 mask/tail**: union mask = active | force; nonzero code ⇒ bit1;
   `j>=used` tail bits 0, tail act +0 (or ±0); force may add zero-live lanes
   (still no-op in p; keep for scale255/error parity).
3. **P3 scales**: typed E8M0 codes 0..254 separate, `asc=decode(code)`
   (`0→2^-127`), `ws=decode(code)`; reject/force code255 (`bad scale+result`,
   no write). Order `term=(v*asc)*ws`; do **not** pre-multiply, combine, or
   reorder scales across the dot multiply unless you also re-do the guard.
4. **P4 guard**: under P1–P3 `preserve_zero` is statically 0 → delete the
   compare/or and replay; keep `live` skip + force, validation, 4-chain/tree/
   wave8/finish order, `+0` init, result nonfinite flag. No replay needed;
   dense reference bit-equal all 4 modes.
5. **P5 if folding scale before FMA (mutation)**: evaluate guard threshold on
   the folded `xs` (old `25<<23` triggers on `xs=2^-126` witness; full scaled
   grid narrow thresholds are d167 `5<<23` E4M3 / `9<<23` mixed BF16), keep
   mask from E4M3 code, and re-run the dense/guard/no-replay table; without
   recomputing guard on xs, guard==no-replay also drops the clear lane.

## Cost, limits, next named test

- `bash run.sh`: manifests+inputs verified (24 files), strict g++ compile
  (`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
  -ffp-contract=off`), lock6/taskset6; d206 runs **0.20 s**, **4,472 KiB** RSS,
  observed 154 lines, Python exact cross-check 84 checks pass; full compile+run
  wall 2.89 s, max child RSS 344,092 KiB (g++), scratch <120 KiB.
- Host FP32 wrapper model, no HIP/hardware; modes modeled per op (DAZ/FTZ both
  orderings); `panels.log` mode3 metadata still unpinned (d184); no real
  weights/perf claim. Next named test: coordinator E cross-build `w2.hip` +
  `mutation_w2.patch` on gfx1151 and compare dense/guard/no-replay modes on the
  exact G17 vectors (D184 raw, MAPPED, FOLD_ASC code1/asc10) with explicit
  `-fno-gpu-flush-denormals-to-zero -Xclang -fdenormal-fp-math-f32=ieee`.
- Artifacts in `work/d206`: `d206.cpp`, `oracle_check.py`, `run.sh`,
  `mutation_w2.patch`, `inputs.sha256`, `checksums.sha256`, `observed.txt`,
  `run.log`, `time.txt`, `total_time.txt`, `PLAN.md`, `REPORT.md`.
