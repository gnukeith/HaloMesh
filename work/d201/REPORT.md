# D201 REPORT: shared immutable W2 read plans at N=1536 K=7168 G=224

## Disposition
**NO-GO for standalone immutable read-plan reuse across matching live masks** at
whole-expert W2 N=1536 K=7168 G=224 for M=1,2,4,8 rows sharing one expert.
In the exact host prototype, sharing a plan across equal 224-word mask vectors
saves only plan-creation metadata, which is at most ~0.1-0.2% of complete W2
step work and is below timing noise; on dense/unique/drifted masks the plan
path is slower than the current per-row `w2.hip` scan (1.2-1.8x slower on host
scalar simulation). The strongest alternative is **exact mask-equality row
grouping with shared weight-nibble payload reads** while recomputing distinct
activations, activation scales, weight scales and FP32 sums per row; it wins
strongly on repeated masks (0.17-0.57x baseline time for M=2/4/8) but is a
payload/grouping win, not a plan-object win. For no-plan sparse/dead masks,
direct `ctz` scanning of the row mask word is the strongest alternative
(0.066x baseline on dead; ~0.95-0.99x on held-out d25).

No hazard was observed in the exact implementation: 272 parity/negative/error
checks passed, all three deliberate negative controls changed the FP32 result.
Any implementation that ignores a mask bit, skips exact compare, reuses a live
activation/scale/sum, suppresses validation, or drops the `preserve_zero`
fallback is an immediate NO-GO.

## Scope, inputs, and evidence level
- Assignment: Core 1, work/d201, E neuron team. D193 owns descriptor-list
  construction; this study tests only whether sharing plans pays.
- Read-only inputs verified against Q/e224/manifest.sha256:
  - `w2.hip` sha256 `e1e8fa99869dd7ee6f7768e0fc84b2cb64aff9b0fdef1ce9a92c44f5bfe12760`
  - `d168_mapper.hpp` sha256 `0d752be78ac5624305d6ab04afeaec41739d6f3c2e31868e75825e9fa36490ec`
  - `a139_rec_mask.patch` sha256 `a59290f1edef277d22412cfc24fd4dcc4de5efc558f2eba9716e6128169f1f40`
  - `w1v3_union_mask.patch` sha256 `e91a0347637774332568fed7daec2fab66a7161323e0c5e5534f30a5fdaa70ea`
- Evidence level: **L3 host prototype** (CPU C++20, scalar FP32 RN replay of
  `w2.hip`, synthetic HMNL record built with `d168_mapper.hpp`; no HIP/target
[Local workflow details omitted.]
  claim and not L4-L7 qualification.
- Artifacts are relative to `work/d201/`: `prototype.cpp`, `run.sh`,
  `analyze.py`, `full.log`, `analysis.txt`, `prototype`, `PLAN.md`, this file,
  `checksums.sha256`.

## Current path and geometry
`w2.hip` `hm_nm::stage` assigns each wave `g mod 8`; each lane owns two output
rows `n=64*tile+2*lane`. For every slot, group `g`, and `j=0..31` it loads the
mask word, extracts bit `j`, validates activation/scale, and conditionally
reads `block[ss + j*cs + n/2]` before two `__fmaf_rn`s. For N=1536, G=224,
K=7168=G*32, HMNL geometry is `ss=1536, cs=768, stride=26112, body=5,849,088 B,
record=5,849,216 B`.

Per row, current scan repeats the 32-bit mask scan for 768 output lane-pairs:
- 5,505,024 mask-bit decisions and 5,505,024 activation loads per row;
- 172,032 mask-word loads, 172,032 weight-scale `uint16` loads, 172,032 `asc`
  loads per row;
- live weight-byte touches = `768 * popcount(mask)` per row;
- complete M-row step repeats all of it per row, even for equal masks.

## Hypothesis, rival, break-even
- Hypothesis: exact reuse of an immutable 224-word-mask plan across equal
  masks saves enough repeated decision/metadata work to pay at M=2/4/8.
- Rival (confirmed): plan creation is amortized over 768 lane-pairs, so it is
  negligible in the complete W2 step; lookup hashing/exact compare + metadata
  read overhead can exceed the saved creation. Break-even for plan-build work
  only, with M rows sharing one mask, G=224, offsets ~G+1 words, live=L:
  shared build + `(M-1)` lookups (hash G + compare G) beats M per-row builds
  roughly when `(M/(M-1))*G < (G+1)+L`:
  - M=2: L > ~223 live bits (~3.1% density)
  - M=4: L > ~74 live bits (~1.0% density)
  - M=8: L > ~31 live bits (~0.43% density)
  This only decides plan-build work. Complete step work is dominated by
  768*live execution entries plus validation/scales/FMA, so the maximum
  possible total saving from sharing plan objects is ~0.1-0.2%; measured
  shared_whole vs row_plan differences are within run-to-run spread.
- Strongest alternatives tested:
  1. `direct_ctz`: per-row validation once, then per-lane direct `ctz` scan of
     the row's own mask word (no plan create/lookup/metadata).
  2. `shared_word`: per-32-bit-word exact plan cache (handles one-bit drift and
     repeated words across groups; open-addressing exact key compare).
  3. `shared_grouped`: exact whole-vector equality grouping, one shared plan
     per group, and one shared weight-nibble read per `(g,j,lane)` applied to
     all rows in the group. Distinct activations, `asc` scales, weight scales
     (still read/checked per row), and FP32 sums are recomputed per row.

## Exactness, negative controls, invalidation
All correctness checks are in `full.log` (`CORRECTNESS checks=272 failures=0`):
- Bitwise `y` bits and per-row error flags match the included `w2.hip` host
  replay for all deliberate and held-out scenarios at M=1,2,4,8 across
  `direct_ctz`, `row_plan`, `shared_whole`, `shared_word`, `shared_grouped`.
- Exceptional inputs preserve parity: dead nonzero activation raises
  `activity`; zero/non-power-of-two/Inf `asc` raises `scale`; weight scale 255
  raises `scale`; tiny activation below `25<<23` triggers the exact
  per-group `preserve_zero` fallback and matches bits; nonfinite output raises
  `result`.
- Per-row validation is done once per row; mask/act/asc/sc/sums are never
  cached or shared across rows. `shared_grouped` only shares the weight nibble
  byte load; `scale_bytes` and `asc_bytes` in WORK lines are identical to
  baseline per row.
- Invalidation test: per-step mode invalidates every step; persistent tag
  mode invalidates on expert, version, or generation change; generation is
  treated as request boundary so no user data or plan crosses requests.
- Negative controls (each detects changed FP32 result):
  - `NEG ignore_bit`: grouping that ignores the one drifted bit changed 935
    outputs, max abs delta 21.0851.
  - `NEG drop_live`: dropping one live plan entry changed 1536 outputs, max
    abs delta 863.047.
  - `NEG reuse_live`: reusing matching row0 activation/scale for row1 changed
    1536 outputs, max abs delta 995.569.

## Timing and work results (host CPU, core 1, median of 5 interleaved runs)
Ratios are median time / `baseline_scan` median time; lower is better. Full
table for all 10 scenarios x M=1,2,4,8 x 6 methods is in `analysis.txt` and
raw `METHOD`/`WORK` lines in `full.log`.

| scenario | M | direct_ctz | row_plan | shared_whole | shared_word | shared_grouped |
|---|---:|---:|---:|---:|---:|---:|
| all_active | 1 | 1.712 | 1.752 | 1.754 | 1.750 | 1.758 |
| all_active | 2 | 1.712 | 1.743 | 1.727 | 1.735 | 0.565 |
| all_active | 4 | 1.709 | 1.742 | 1.771 | 1.758 | 0.366 |
| all_active | 8 | 1.708 | 1.781 | 1.758 | 1.759 | 0.302 |
| dead | 8 | 0.066 | 0.077 | 0.076 | 0.079 | 0.067 |
| repeated_d50 | 2 | 1.313 | 1.345 | 1.346 | 1.362 | 0.487 |
| repeated_d50 | 8 | 1.308 | 1.345 | 1.346 | 1.361 | 0.219 |
| one_bit_drift_d50 | 8 | 1.287 | 1.313 | 1.331 | 1.349 | 1.312 |
| unique_d50 | 8 | 1.297 | 1.335 | 1.339 | 1.326 | 1.319 |
| ho_repeated_d25 | 2 | 0.985 | 1.011 | 1.015 | 1.038 | 0.385 |
| ho_repeated_d25 | 8 | 0.971 | 1.008 | 0.991 | 1.015 | 0.172 |
| ho_repeated_d75 | 8 | 1.551 | 1.573 | 1.565 | 1.587 | 0.261 |
| ho_unique_d25 | 8 | 0.975 | 0.960 | 0.966 | 0.993 | 0.982 |
| ho_unique_d75 | 8 | 1.552 | 1.602 | 1.596 | 1.629 | 1.584 |
| ho_drift_d50 | 8 | 1.354 | 1.404 | 1.378 | 1.361 | 1.360 |

Selected complete-step work counts (M=8):
- `all_active` baseline: bit_dec=44,040,192, act_loads=44,040,192,
  mask_loads=1,376,256, nibble_bytes=44,040,192, scale_bytes=2,752,512,
  asc_bytes=5,505,024. `shared_whole`: lookup_words=3,360, lookup_cmp=7,
  create_words=224, create_entries=7,168, unique=1, plan_peak=71,840 B;
  execution still bit_dec=44,040,192, nibble_bytes=44,040,192. `shared_grouped`:
  bit_dec/plan_entries=5,505,024 (8x reduction), nibble_bytes=5,505,024 (8x),
  act_loads=44,097,536, scale_bytes=2,752,512, asc_bytes=5,505,024 unchanged
  per row.
- `repeated_d50` M=8 baseline: bit_dec=44,040,192, nibble_bytes=22,013,952.
  `shared_whole`: lookup_words=3,360, lookup_cmp=7, create_words=224,
  create_entries=3,583, unique=1; execution bit_dec=22,013,952,
  nibble_bytes=22,013,952. `shared_grouped`: bit_dec/plan_entries=2,751,744,
  nibble_bytes=2,751,744; act_loads=22,071,296, scale/asc unchanged.
- `dead` M=8 baseline: bit_dec=44,040,192, act_loads=44,040,192,
  nibble_bytes=0. `direct_ctz`: bit_dec=57,344, act_loads=57,344, no plan.
  `shared_whole`: lookup_words=3,360, lookup_cmp=7, create_entries=0, unique=1;
  plan_peak=71,840 B; no weight nibble traffic.
- `one_bit_drift_d50` M=8: `shared_whole` unique=8, create_entries=28,671,
  lookup_words=1,792, lookup_cmp=28; `shared_word` unique=231,
  create_entries=3,709, plan_peak=33,792 B (vs 71,840 B), but timing is not
  better (1.349 vs 1.331x baseline) because per-word lookup/indirection adds
  cost during execution.
- Peak plan metadata: 71,840 B whole-vector plans (M=8), 105,472 B word-plan
  table/index (M=8 unique words), both tiny vs record 5,849,216 B. Process
  peak RSS: 15,432 KiB (`PEAK_RSS_KIB`), under 450 MiB. No real weights used.

## Interpretation
1. **Plan sharing alone does not pay.** At N=1536 each plan is consumed by 768
   lane-pairs; plan creation/lookup is ~1/768 of execution work. Exact equality
   lookup (hash + full 224-word compare) and plan metadata reads cancel the
   small create saving on repeated masks; on dense/unique masks plan execution
   is slower than the compiler-optimized fixed-32 `w2.hip` loop. The host
   numbers and the work arithmetic agree: no M=1..8 case gives a meaningful
   shared-plan-only win.
2. **One-bit drift breaks whole-vector sharing.** `one_bit_drift` rows are all
   unique under 224-word exact equality (unique=8); per-word plans recover
   metadata/creation savings (231 vs 8 plans, 3,709 vs 28,671 entries) but do
   not beat baseline time.
3. **The real lever is payload/row grouping, not plan objects.** If rows have
   exactly equal whole masks, reading each live weight nibble once and applying
   it to all rows' distinct activations/scales/sums cuts weight payload traffic
   and plan-entry iterations by group size R. This gives 2.1-5.8x host time
   reduction on repeated d25/d50/d75 at M=8, and 1.8-2.7x at M=2. Dead masks
   have zero nibble traffic, so grouping cannot help there; direct `ctz` wins.
4. **Strongest alternative choice.** `shared_grouped` is the strongest
   qualified alternative when exact whole-mask groups exist; `direct_ctz` is
   the strongest no-plan alternative for sparse/dead/unique masks. Per-word
   plans are useful only for memory/creation bounds under one-bit drift, not
   for time at this geometry.

## Hazards / no-go conditions
- Any hash-only grouping without full 224-word exact compare can group
  one-bit-drift rows; the `NEG ignore_bit` control shows changed FP32 output.
- Any shortcut that skips per-row validation of dead nonzero activations or
  exceptional scales violates the no-suppressed-input contract; error-flag
  parity tests cover this.
- Skipping the `preserve_zero` per-group fallback can change signed-zero /
  subnormal rounding; the tiny-act parity test requires exact fallback.
- Reusing live activations/scales/sums across matching masks changes FP32
  output (`NEG reuse_live`); only mask-derived read metadata/payload may be
  shared.
- Cross-request plan reuse is forbidden here; generation change must
  invalidate. Persistent cache is not recommended for this geometry (no
  meaningful plan-only win).

## Limitations / unknowns
- Host CPU scalar simulation is not GPU timing: L2/DRAM cache behavior,
  wave32 occupancy, VGPR pressure, instruction scheduling, and coalescing can
  change magnitudes. No target or HIP build was run; no actual speed claim is
  made.
- Synthetic HMNL record only (no real weights/payloads); one whole expert
  record per resident; K-shard 75/75/74 is not qualified and was not used.
- Fixed-capacity `WholePlan` struct reserves K entry bytes per plan; a compact
  variable-length arena could reduce plan memory but would not change the
  execution-dominated conclusion. Peak RSS includes setup mapping copies.
- No cross-patch timing inference; no model invocation; no D193 descriptor-list
  integration. Future isolated hardware protocol: build exact patched w2.hip
  on dev machine, verify bitwise parity on synthetic masks, then measure
  matched repeated-mask groups with fixed clocks/power, recording nibble
  traffic, L2 hit rate, and complete step time including grouping/lookup.

## Reproduce
```bash
cd work/d201
./run.sh
```
`run.sh` pins core 1 with the assigned exclusive lock, compiles with
`-std=c++20 -O3 -march=native -ffp-contract=off -fno-fast-math -DNDEBUG`,
runs the full prototype (seed 4121 deliberate + held-out stream), and writes
`full.log` and `analysis.txt`. Input hashes are verified in
`checksums.sha256` / manifest; artifact hashes are in `checksums.sha256`.
