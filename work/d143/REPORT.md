# D143 REPORT — bounded W2-input aggregate counter after native rounding

Pin `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`.
Work `work/d143`, core 1 (`flock limits/1` + `taskset -c 1`), dev CPU only, synthetic
inputs, sources read-only. Evidence **L3 host prototype** (no GPU compile/time).

## Decision

Use one 86 B `W2AggEntry` per expert slot + 104 B header = **3544 B fixed dispatch**
(<=40 slots), streamed 32 cols/block with 100 B fold state, no K-mask and no raw value,
token row, prompt or expert-id persisted. It reproduces an independent per-column oracle
byte-for-byte on **708 checks, 0 failures** (K=64/160/2400/7552, C=1/2/4/8, 4 native
modes, fuzz, overflow). At U=40,K=2400 it replaces 111,200 B of mask/glist/count/order
meta with 3,544 B (**31.4x less reader traffic**, 107,656 B/dispatch saved). Producer
host cost is fold ~3.6-4.3 us/entry (nearly C-independent; 32-iter run scan dominates)
plus native tick ~2.2 us C=1 -> ~16.7 us C=8 if done as a separate mid pass; fused in
the existing 8-lane builder it is 0 extra launches, 0 extra mid loads, +3.58 KiB shared
+one-thread G-step fold + xor-shfl block reduce. If W2 still needs glists, it is additive
telemetry only (~3.5 KiB write + ~fold ALU); effort pays only when reader is
decision-only or autotune-only. GPU cycles/occupancy remain unknown (D148 A/B).

Hypothesis vs rival:
- H: counts (A/H8/H16/H32/F32/occ/runs) are enough for window/skip-policy decisions;
  streaming fold fits beside builder loads; 3.5 KiB replaces 111 KiB meta.
- Rival: native MXFP8 rounding is the expensive part and gated v4 still needs
  counts+glists (2.56 KiB +96 KiB), so aggregate is additive; thread0 fold/shared raise
  occupancy cost. Evidence below bounds reader win and measures ALU; GPU time open.

Conditional total gain from reader-only replacement: `1/(1-f+f/s+h)` with `s=31.4`
(meta/counter bytes), reader phase fraction f, added step fraction h (fixed overlap):
| f | h=0 | h=0.02 | h=0.05 |
|---:|---:|---:|---:|
| 0.05 | 1.051x | 1.029x | 0.998x |
| 0.10 | 1.107x | 1.083x | 1.049x |
| 0.25 | 1.319x | 1.285x | 1.238x |
| 0.50 | 1.938x | 1.866x | 1.767x |
Break-even h at f=.1 is 0.0968. (Formula conditional; no phase fraction is measured
here, never multiply by wall guesses.)

## Real tap / native rounding (pinned refs)

- official-moe.txt:195-199 (`clamped_relu2`: clamp cast BF16 -> relu -> square BF16) and
  vllm-activation.txt:421-423 same; official-mlp.txt:32-35 dense Triton: clamp/relu/
  square FP32 -> one BF16 store cast.
- official-mxfp4_routed_experts.txt:165 `activation_quant_key=kMxfp8Dynamic`: routed MXFP4
  W2 operand = E4M3(bf16_act/peak) per token/32 with UE8M0 scale (prior/w2_skip_model
  quantize_group formula, reused as `mxfp8_block_round32`).
- HaloMesh tap points: v4 builder already loads `mid` f32 per (t,g,4 cols) in
  `relu2_bitmask_build_v4_kernel:788-820`; dense builder `bf16_relu2_w2_v2_build_active_kernel:326-349`.
  Counter placed there: cast mid->BF16 (+block E4M3 round for MXFP8), keep existing
  raw mask/force/order untouched.

Rounding measurements (`run.log`):
- `ROUND_SWEEP bf16_inputs=65536 zero_partition_diff=0 value_diff=448 mid_cast_zero_diff=0`:
  dense store-cast vs MoE clamp-cast zero partition identical on every BF16 input; values
  differ on 448/65536 (1 ulp) but zero word never.
- `ROUND_MXFP8 blocks=400 value_diff=161 zero_word_diff=0 block_union_diff=0`; paired
  counter entry K=2400 C=4 16 seeds: 0 diffs. So E4M3 block rounding adds ~no zero
  partition change on this distribution (paired union delta <=0.4 pp); fiducial BF16 cast
  sufficient for zero counts, exact MXFP8 helper kept in header for value-level parity.

## Oracle parity + faults (`run.log`)

Command:
```
g++ -std=c++20 -O2 -ffp-contract=off -fno-fast-math -Wall -Wextra -o w2agg_proto w2agg_proto.cpp
taskset -c 1 ./w2agg_proto > run.log 2>&1   # (under flock limits/1, ulimit -c0 -v460800 -f16384)
```
`RESULT: PASS checks=708 failures=0`, clean build zero warnings.
- Oracle parity 332 checks: 4 K x 4 C x 4 modes x 2 configs + 200 fuzz, full `memcmp`
  of 86 B entry. K=7552 C=8 = 60,416 operands/entry.
- Signed zero: `negzero_pos=84`; +0 vs -0 only `negzero` differs; mutant `bits==0`
  overcounts A 128 vs 127 (test fails on mutant). -0 is inactive, counted separately.
- Nonfinite: A=6 active incl NaN/+Inf/-Inf/sNaN, `nonfinite_pos=5`, flag set; mutant
  NaN-as-zero undercounts. MXFP8 NaN block reject=1, `rej=1` flag + nonfinite still
  active (`block_union_diff`/reject test). +Inf W1 logit -> 256 finite, -Inf -> +0,
  NaN -> qNaN (official tanh/relu semantics, tested).
- Stale fault: 0xAA unopened -> bad magic; sealed reuse/double begin/commit-unstarted ->
  stale/in-progress; short/extra block -> blockcount/order+shape; stale tail after
  shrinking U=4->1: rehashed stale byte -> `kErrZeroBytes`; all **10,632/10,632**
  single-byte xor flips rejected; recomputed-checksum C_hist/total/run-bucket/shape
  corruptions rejected by invariants; carry across blocks merges 64, unreset next entry
  block rejected (`kErrBlockOrder`).
- Privacy: two different aligned 8-runs (128..135 vs 376..383, rho-symmetric zero runs)
  give byte-identical 3544 B dispatch; magnitudes 1.0 vs 7.25 give identical payload;
  no pointers (`trivially_copyable`, `standard_layout`).
- Reader loss: run-bucket MAE **6.286 length units** on `{100,50,20,10,5,2,1}` (max
  exact 100, 64+ bucket=1); saturation K=8192 C=8 `sumpos=65535` true 65536 loss=1
  flagged, safe K=8160 C=8 sumpos 65280 clean; mask loss witness above + re-read cost
  C*K*4 = 9.6/38.4/76.8 KB at C=1/4/8 vs 86 B slot.

## Synthetic 1/2/4/8 occupancy unions (K=2400, 8 experts each, paired seeds)

Stored counters in `run.log` `SYNTH` lines (all 24 rows: 2 modes x {iid, corr .5,
clustered} x C={1,2,4,8}); `occ` is per-column occupancy hist; overlap=`(sumpos-A)/sumpos`;
runs are per-expert mean. Selected MXFP8 rows (BF16_MOE within 0.5 pp; paired):

| C | cfg | perpos act | union A/K | overlap/sumpos | occ1..C | H8/K8 | H32/K32 | F32/K32 | runs a/z | max a/z | A min..max | analytic A / H32 |
|---:|---|---:|---:|---:|---|---:|---:|---:|---|---:|---|---|
| 1 | iid | .435 | .435 | 0 | .435 | .9925 | 1.000 | .000 | 596/596 | 8.8/11.8 | 1023..1067 | 1044.4 / 75.0 |
| 2 | iid | .436 | .682 | .219 | .491,.191 | 1.000 | 1.000 | .000 | 524/523 | 17.5/6.6 | 1602..1656 | 1637.2 / 75.0 |
| 4 | iid | .437 | .902 | .484 | .312,.370,.186,.035 | 1.000 | 1.000 | .037 | 213/212 | 57.6/3.2 | 2157..2173 | 2158.0 / 75.0 |
| 8 | iid | .435 | .990 | .715 | .062,.173,.271,.256,.155,.059,.013,.0015 | 1.000 | 1.000 | .730 | 24.1/23.5 | 361.0/1.2 | 2363..2383 | 2374.9 / 75.0 |
| 1 | corr.5 | .443 | .443 | 0 | .443 | .992 | 1.000 | .000 | 585/585 | 9.0/12.2 | 1052..1078 | 1062.0 / 75.0 |
| 2 | corr.5 | .435 | .599 | .312 | .328,.271 | .999 | 1.000 | .000 | 575/574 | 17.0/8.0 | 1429..1451 | 1634.3 / 75.0 |
| 4 | corr.5 | .437 | .744 | .575 | .222,.195,.171,.156 | 1.000 | 1.000 | .000 | 451/451 | 24.2/5.9 | 1766..1806 | 2158.7 / 75.0 |
| 8 | corr.5 | .435 | .850 | .756 | .134,.130,.118,.107,.102,.096,.082,.080 | 1.000 | 1.000 | .005 | 302/302 | 34.2/4.1 | 2015..2063 | 2375.0 / 75.0 |
| 1 | cluster | .275 | .275 | 0 | .275 | .5825 | .5867 | .000 | 353/354 | 8.8/71.4 | 638..668 | 658.8 / 75.0 |
| 4 | cluster | .276 | .454 | .589 | .125,.112,.109,.107 | .5867 | .5867 | .002 | 256/257 | 23.9/66.2 | 1071..1112 | 1741.1 / 75.0 |
| 8 | cluster | .277 | .512 | .769 | .070,.069,.067,.065,.067,.060,.059,.054 | .5875 | .5883 | .012 | 171/172 | 44.0/65.6 | 1221..1243 | 2220.8 / 75.0 |

Stored vs synthetic vs unknown:
- **Stored** = counter tallied from generated operand bits; equals oracle (checked each row).
- **Synthetic analytic** = independent-column formula from marginal p (`A=K(1-(1-p)^C)`,
  `H32=G(1-(1-p)^{32C})`): matches iid (~<1%), overpredicts A/H32 under rho=.5 (-18/-54%
  at C=4/8) and clustered (H32 61.5 vs 75; analytic cannot see block structure).
- **Unknown / real** = checkpoint distribution unmeasured here. Only external a45 three-row
  union: 26,837/100,352 dead cols (26.7%), 16/12,544 empty 8-groups, 0/3,136 empty
  32-groups across 14 experts (K=7168). Our rho=.5 C=4 row (~15% dead) brackets it between
  iid (9.8%) and rho=.5 C=8 (15%) vs clustered (48.8%); no claim on real layer/expert.
- Mixed batch U=8 C={8,4,4,2,2,2,1,1}: `C_hist=[0,2,3,0,2,0,0,0,1]`,
  A_sum=12650, sumpos=25821, H32_sum=600, runs 3897/3895; verifies dispatch totals.

## Overhead accounting (host 3.0-4.5 GHz Ryzen 9800X3D, core1; ns/entry, median 5)

Final `run.log` (4 repeated runs showed ±30-50% jitter under shared dev host; ranges from
the 3 earlier repeats in brackets):

| C | mode | act from logits | mid round pass | pack | fold | stream pack+fold | oracle | fold/stream | read B |
|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|
| 1 | mxfp8 | 12,247 | 2,205 [2.1-3.0k] | 990 [1.0-1.5k] | 4,306 [4.0-8.0k] | 9,486 [6.1-9.9k] | 8,136 | 0.45 | 9,600 |
| 2 | mxfp8 | 40,972 | 4,219 [4.2-6.0k] | 2,711 [1.9-3.0k] | 3,936 [3.9-8.0k] | 5,967 [6.0-11.4k] | 6,049 | 0.66 | 19,200 |
| 4 | mxfp8 | 48,035 | 8,365 [8.4-10.7k] | 3,954 [4.0-6.4k] | 3,839 [3.8-7.3k] | 7,694 [7.7-10.1k] | 8,263 | 0.50 | 38,400 |
| 8 | mxfp8 | 110,650 | 16,726 [16.7-18.9k] | 8,467 [8.5-10.1k] | 3,599 [3.6-3.9k] | 12,538 [12.5-16.5k] | 14,777 | 0.29 | 76,800 |
| 4 | bf16_moe | 47,719 | 5,571 [5.7-6.3k] | - | - | 7,679 [7.7-9.8k] | - | - | 38,400 |

- `BENCH_FIXED reset_ns=11 seal_ns=2755 verify_ns=3022 dispatch_bytes=3544
  meta_U40_K2400_bytes=111200`. Reader save: 107,656 B/dispatch = 31.4x;
  per 36-MoE-layer M=4 pass ~3.9 MB less meta.
- Separate pass cost = act/mid_round + stream (e.g. C=4 MXFP8 8.4+7.7=16.1 us/entry host;
  C=1 2.2+? or 12.2+9.5 if from logits) plus 0 extra launch if fused. Fused builder
  incremental = mid_round ALU inside x4 loop + occ pack/5 xor-shfl + fold (stream-pack
  ~4-9 us); extra DRAM bytes = 86 B entry + 3544 B dispatch write, 0 extra reads.
- ALU shape: fold per 32-block: occupancy bit-slice 4C ripple+9 popc/mask (~5C+36),
  groups ~12, 32-iter run scan ~160 ops, packing ~10 => ~220 ops/block (~16.5k/entry
  K=2400), matches ~4 us; make SWAR run lengths if GPU thread0 ~G*220 cycles hurts.
- Cost of failure: `agg=null` is exact old path; v4 tid0 fold runs while 255 threads wait
  at barrier -> worst-case ~G*220 ALU ops critical tail per CTA (~16.5k ops K=2400).
  If GPU A/B shows >2% builder hit, run fold across tid<G lanes/SWAR runs or keep
  masks/glists authoritative; verify failure drops only the metric record, not W2.

## Placement patch / interface

`placement/w2agg_placement.patch` (37,320 B, 880 lines) applied cleanly with `patch -p1`
to pinned bases (sha pins in INTERFACE.md); patched specs compiled and both original
host suites passed: v4 `TESTS_PASS`, bf16 `ALL_TESTS_PASS`, zero warnings (host only,
HIP compile unverified). Hunk summary:
- new `w2agg_spec.hpp` at HIP root; include `../w2agg_spec.hpp` in v4 + bf16 specs.
- v4 `relu2_bitmask_build_v4_kernel` trailing `agg, agg_mode`; per token native bits,
  MXFP8 peak xor-shfl/inv/E4M3, packed occ bytes, `s_occb[G][5]/s_cmask/s_negz/s_nfin/
  s_rej` (+3584 B shared), chunk0 write, tid0 `fold32_hist` stream to `agg->e[z]`;
  launch appends `stream, agg=null, agg_mode=1`, validates/arms `seen_mask`, caller
  seals+verifies post-stream. Invalid agg returns `hipErrorInvalidValue` (fail fast).
- dense `bf16_relu2_w2_v2_build_active_kernel<T>`: BF16-cast mask -> `__ballot` union,
  per-r `__ballot/popc` occ hist, xor-reduce nfin/negz, lane0 fold -> `agg->e[0]`;
  launch appends `stream, agg=null`, arms U=1.
- exact placement/recipes/handoff in `INTERFACE.md`: E wires begin/commit/seal/verify
  per dispatch keyed epoch+slot, C_hist/totals aggregation, opaque masks still default;
  D148 runs GPU parity + A/B cycles/occupancy then SWAR/parallel fold, u32 widen only
  if K*C>65535, real tap calibration.

## Negative findings / unknowns

- E4M3 dynamic quant did not move zero partition vs BF16 on tested distribution (0/400
  block zero-word diffs); don't bank extra skip from MXFP8 rounding.
- Aggregates cannot reconstruct columns/positions: mirrored-run witness byte-identical
  3544 B with different masks; need re-read C*K*4 B (76.8 KB C=8) if list needed.
- 64+ run bucket loses length resolution (MAE 6.3 length units); max exact saves worst.
- `sumpos/negzero/nonfinite` u16 saturates at K*C>65535 (loss 1 at K=8192 C=8, flagged);
  safe for K<=7552,C<=8 (max 60416); widen if any real shape exceeds.
- Run scan is serial 32-step per block (~80% fold ns on host); no GPU time here.
- L3 host/simulation only; unknown real checkpoint zero density/clustering, unknown GPU
  builder increment, unknown whether decision reader really drops masks+glists (depends
  E consumer). All synthetic distributions/seeds fixed and all rows in `run.log`.
- `ml_redflag_scan.py --files w2agg_proto.cpp w2agg_spec.hpp`: 1 CHECK `seed=1000`
  parity loop fixed deterministic seeds (all cases run; no best-seed selection) -> justified.

## Checksums / repro

`w2agg_spec.hpp 1d0f468884aa1eaa59bc68ccb8231172b5687c6a48f5c1f328132185237ad429`
`w2agg_proto.cpp c8bad8ccb2f05e38b1ecd5ebb4a84644ceadadc6e570001a52b0a2ef0f2af22a`
`placement/w2agg_placement.patch a4cc43192838e08a21c9f714c3edfff755bcb2651e0867b18285810353f8dc07`
`run.log 683ab409711852c86b098f90051d6976e7b86d71f8649532f32d56f877b4b7b0`
`inputs.sha256 2425db18ef4c93c6f3c5f9f5a4c14ca4bf48f5422d5d3669b61794a795881fbb`
(manifest.sha256 lists all deliverables; allowed input hashes verified `sha256sum -c inputs.sha256`.)
Repro: see command above; patch check `patch -p1 -N --dry-run < placement/w2agg_placement.patch`
from a tree with `relu2_w2_v4/` and `bf16_relu2_w2_v2/` copies of pinned sources.
