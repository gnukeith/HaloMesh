# D167 REPORT — a139 `preserve_zero` guard vs native W2 codewords

## Verdict (preliminary challenge, L1+L2+L3 host)

`w2.hip:46-64` is **sufficient** on valid native inputs under all 4 denorm mode
combos, is **necessary only when some flush mode is active (modes 0/1/2)**, and
is **not tight**: threshold `2^-102` is the exact FP32-full-mantissa boundary;
native grids need only `2^-118` (BF16) or `2^-122` (E4M3*scale), and the
Blackwell encoded `E4M3 code + E8M0 asc` representation never triggers it at
all (`x>=2^-9`). Guard reads are real: on a 10%-live block with all live x tiny,
group guard loads ~23.3/32 vs 3.2 live (11.5/32 per-chain guard, 3.2 encoded).

## Native codeword sets and exact grid thresholds

| set (root docs + d142/d147/d150) | grid spacing / min nonzero | unsafe below | exact `mag < T` |
|---|---|---|---|
| all finite FP32 (a139 general) | spacing `2^(E-23)`, product `/2` | `E<-102` | `25<<23` = `2^-102` |
| E4M3 code value before asc (`official-mxfp4:165`, `wide_residual:91-100`) | `2^-9` min, 4 sig bits | none (`2^-9 >>`) | guard statically false |
| E4M3*2^(s-127) already-scaled (s 0..246 finite) | 4 sig bits: `2^(E-3)`, `/2` | `E<-122` | `5<<23` = `2^-122` |
| routed/dense BF16 activation (`official-moe:195-199`, `mlp:33-35`) | 8 sig bits: `2^(E-7)`, `/2` | `E<-118` | `9<<23` = `2^-118` |
| mixed BF16 + scaled E4M3 | union | BF16 bound | `9<<23` = `2^-118` |

Executable grid scan (`results.txt`): max unsafe exponent field 4/8/24 for
e4_scaled/bf16/general, safe ef 5/9/25; cancellation witnesses all
`diff=0x80400000` (negative subnormal -2^-127):
`x=0x02000000,x2=0x02100000` (e4), `0x04000000,0x04010000` (bf16),
`0x0c000000,0x0c000001` (FP32). Runtime reach check over all BF16 y through
published `16*tanh(y/16).to(bf16)->relu->square->bf16`: 8,697 outputs, min
`0x0001`, 127 positive subnormals, 0 `-0`; witness words `1.0`, `1.015625`,
`2^-126` all reachable (note `0x3f81=1.0078125` is not an output; used `0x3f82`).

## Proof/invariant + exhaustive evidence

Before first tiny x, `p=+0`; every product/sum is a multiple of `2^-126`
(normal lattice) in all 4 modes. Dead-valid x=±0: `fma(±0,w,p)=p` for p=+0 or
normal, all 16 nibbles/modes (e.g. `+0+(-0)=+0` RN); only p subnormal/-0 can
change (flush to ±0, or dead `+0` flips `-0->+0`). Once `mag!=0 && mag<T`,
monotone `preserve_zero` executes every later j = dense. Raw `x=-0` never sets
it but pre-tiny p cannot be -0, so tag is safe.

Executed:
- `INVARIANT checks=801338 closure=22101760 failures=0`: all 126 E4M3 codes,
  2095 unique finite E4M3*scale values, 32,640 positive BF16, FP32 boundaries;
  all modes ×16 nibbles × safe p samples; branchless predicate exact over
  boundaries + 800k random.
- chain BFS 8 j-steps × all 4 modes, live-small+dead-zero transitions:
  84.7M/24.2M/84.7M/25.4M transitions, 0 mismatches; mode cap 422,827 states.
- 48 random full-kernel cases (N 1/2/17/31/65/129, G 1/2/3/9/17/75, U1/2,
  random tail K, scales 0/110..140/253, 4 styles) ×4 modes: 0 diffs.
- pinned a139 `test.cpp` vs pinned `w2.hip`: `PASS bitwise cases=224 rows=146356`.

## Minimal native witnesses (all N=1,G=17,K=544,U=1; one row)

Wave w=1..7: group w term `+2^-126` (`x=1.0,w+1,asc=2^-126,sc=127`), group w+8
term `-(1+1/64)2^-126` (`x=1.015625,w-1,asc=2^-126`); sum `-2^-132` subnormal
(or `-0` out-flush). Wave0: g0/g8 same pair, g16 sign-flip: 4 chains `j=2q`
live `x=2^-126,w=-0.5` -> `p=-2^-127`; `j=2q+1` dead weight `+1` (wk0).
- wk0 (BF16 min normal direct product): guard ref +0 (dead +1 read flushes to
  +0), no-guard tree -> term -0 -> partial wave0 -0.
- wk1: `j=0..7` live pairs `(+0.5*2^-119)+(-0.5*1.0078125*2^-119)=-2^-127`.
- wk2 (already-scaled E4M3, asc=1): `0.5*2^-123 - 0.5*1.125*2^-123=-2^-127`.
- finish pairs partial[w]+partial[w+4]; waves1..7 are -0/-subnormal, so wk delta
  survives: **dense/kernel `00000000`, no-guard `80000000` in modes 0/1/2;
  mode3 no-flush both `81080000`** (guard is irrelevant in pure mode3).

A139's general witness (`x=0xbf800001`, lane `-2^-149`, G=24) is *not* needed:
all above x/asc/sc are native-reachable E4M3/BF16/E8M0 values. It also proves
mode2-only `in` flush case; M0/M1 out-flush need same construction.

## Negative controls / thresholds (logs/v*.log; run.sh reruns all)

| VAR | guard line | wk0 | wk1 BF16 | wk2 E4M3 | result |
|---|---|---|---|---|---|
| 0 | original `2^-102` | PASS | PASS | PASS | exit0 |
| 1 | no update (always skip) | -0 | -0 | -0 | exit1 fail9 |
| 2 | `1<<23`=2^-126 | -0 | -0 | -0 | exit1 fail9 |
| 3 | `3<<23`=2^-124 | PASS | -0 | -0 | exit1 fail6 |
| 5 | `5<<23`=2^-122 | PASS | **-0** | PASS | exit1 fail3 (only pure E4M3 safe) |
| 9 | `9<<23`=2^-118 | PASS | PASS | PASS | exit0 |
| 7 | branchless range `(mag-1)<((25<<23)-1)` | PASS | PASS | PASS | exit0 |

## Encoded vs already-scaled + denorm requirement

52 configs (s=0..246, N=2,G=1/9, 4 modes): pre-scaling `x=code*scale,asc=1`
matches encoded `x=code,asc=scale` **bit-exact in mode3 only**; modes0/1/2
differ 7,6,7 / 7,4,7 rows at s=0,1,2,7 (flush at product/acc vs post-dot scale).
Contract-only `asc=2^-149` differs even mode3: enc `00000001` (=2^-149) vs
scaled `00000000` (each `.5*2^-149` RNE->0). Also DAZ `fmul(v,asc)` flushes
`asc=0x00400000` (2^-127, E8M0 scale0) to 0 in modes0/2; encoded group becomes 0
while pre-scaled normal x survives. => bridge must pick one representation and
pin MODE.FP_DENORM; do not call them interchangeable. Encoded path keeps guard
dead (best). Already-scaled needs T5 (E4M3 only) or T9 (with BF16).

## Physical reads (per 32-block group, load+FMAs; worst all live tiny)

single live j0: encoded 1, T122 group 32, per-chain 8, no-guard 1; even-live-4:
group 32, per-chain 32, no-guard4; tiny j31:1. Legal E4M3-scaled values below
threshold: T102 3091/31122 (9.93%), T118 1075 (3.45%), T122 616 (1.98%),
encoded 0. iid live p (all live tiny): p=.05/.1/.2/.5 => group guard
16.68/23.31/28.0/31.0 reads vs live 1.6/3.2/6.4/16.0 (per-chain
6.42/11.5/18.68/28.0). Guard adds one compare/or per j + one group register;
triggers read dead suffix including scales already always read.

## Strictly safe simplification to E

1. Native routed Blackwell bridge: pass **encoded E4M3 code + E8M0 asc**; then
   `x>=2^-9`, guard never fires -> delete `preserve_zero` (keep scale/mask/tail/
   nonfinite checks; exact skip proof above). This is the only change that saves
   reads *and* guard ops.
2. If already-scaled/mixed: use branchless `preserve_zero |= (mag - 1u) <
   ((T-1u));` with T=`9<<23` (mixed/BF16, 3.45% trigger) or T=`5<<23` (pure
   E4M3-scaled, 1.98%); keep T=`25<<23` only for arbitrary FP32 contract. T≤
   `2^-124` misses native ef4/ef8 cancellation (witnesses wk1/wk2).
3. Optional: per-pair `preserve_zero[4]` (q=(j/2)%4) is exact (chains
   independent) and cuts single-live-tiny group reads 32->8; costs 4 flags/idx.
4. Mode3-only target (no input/output flush) needs no guard for E2M1 products;
   modes 0/1/2 need it. BF16 W2 needs weight-floor guard (d150 safe_min_exp /
   prior -0 chain check), x-only threshold is NOT sufficient there.

## Commands / artifacts / scope

`cd work/d167 && bash run.sh` (one core 5 lock, `ulimit -c 0 -f 16384`,
`-std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -Werror`).
Artifacts: `PLAN.md`, `guard.cpp`, `w2.hip` (sha==a139-extra), `a139_test_ref.cpp`,
`run.sh`, `results.txt`, `results_v0.txt`, `controls_summary.txt`, `logs/*.log`,
`checksums.sha256`. Inputs pin: a139 w2 `c1a786ce...`, a139 test `786c...`,
d150 `01c1...`, d142/d147 hashes in shell history not needed; root docs read.
No HIP build/hardware/network/checkout edit. Limits: 3.1s/29 MiB RSS; CPU mode
model is per-op `in/out flush`, not silicon; GPU tanh 1-Ulp/MXFP8 quantizer
scale-tie and actual MODE.FP_DENORM remain unknown; no model weights/speed claim.
