# D248 REPORT — Eliminate decision work that cannot affect the next token

**Disposition for coordinator A: REJECT.** Tested the alternative "after the first
impossible continuation is known, skip the remaining pure host distribution
construction, packing, selection or synchronization" against V's strongest already-
short-circuited baseline. All 128 correctness/adversarial checks and 4 negative
controls pass; all 88 timing cells have identical state, exchange geometry and
packet lengths. However there is **no reduction** against baseline in the legal
sharded, greedy multi/single, one-hot, and sequential lossless branches, nor in the
full-accept and last-rejection controls. A small conditional critical-path reduction
appears only in cyclic general lossless first/middle rejection (about 1.6-3.4% for
unfiltered bs=2/3/8 full depth, about 16% for filtered bs=1, and larger only on
partial offers g=4/g=7 first rejection), plus the forced dense-q fallback prebuild
branch that is not reached by the legal bs<=8 depth<=8 normal path. D230 owns merge-only
optimization; no merge code was touched.

Evidence level: **L1 source math + L2 deterministic simulation + L3 host witness
timing**. No GPU, RDMA, model weights, native payload, service, network, or engine
edit.

## 1. Inputs, pins, missing inputs

All referenced inputs were accessible at outset; **no missing input**.

| Input | Check |
|---|---|
| `Q/p7` | manifest verifies rc=0 |
| `Q/d220` | manifest verifies rc=0 |
| `Q/d179` | manifest verifies rc=0; `inputs.sha256` present and verifies rc=0 |
| `Q/a154` | manifest verifies rc=0 |
| `Q/agreement` | manifest verifies rc=0 |
| `V = reference-v8/kernels`, `V/runtime/src/forward.cpp` | sha256 `49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718` |
| `cycle/pinned/y20` | manifest sha256 `8d4acbe2ecc0dee8768435ad846d61fd8ce0e0d446a82f07952c72d67cbca1e1`, verifies rc=0 |
| y20 candidate vs V | `forward.cpp` byte-identical; candidate differs only `dspine2.cpp` and `test_runtime.cpp` |
| `inputs.sha256` | 26 read-only inputs verified before and after run |

## 2. Executable witness and command

Artifacts in `work/d248`: `PLAN.md`, `d248.cpp`, `run.sh`, `inputs.sha256`,
`results.txt`, `REPORT.md`, `manifest.sha256`.

```sh
cd work/d248
bash run.sh
```

`run.sh` sets `ulimit -c 0 -f 16384 -v 665600`, `TMPDIR=$PWD`,
`PYTHONDONTWRITEBYTECODE=1`, verifies y20 manifest and `inputs.sha256` before and
after, compiles and runs under
`flock -x .../cycle/limits/6 taskset -c 6` with
`g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`,
writes `results.txt`, removes the binary.

Observed: exit 0; `SUMMARY checks_passed=132 checks_failed=0 timing_cells=88
reduced=13 no_reduction=75 invalid=0`; `CHECKS failures=0; RESULT: REJECT`.
One complete `bash run.sh` (compile + all checks + 88 cells x 15 paired repeats)
took **76.56 s**, peak RSS **316,912 KiB** including g++ compile. `results.txt` is
38,091 bytes, sha256
`69cb92f0e300f3f903e1168faa819380b5d996134811b62f43ec2cda7cc27cbb`.

`d248.cpp` reads pinned V and y20 source at runtime and aborts on any missing,
changed or ambiguous source anchor/literal. Extracted pins printed in `results.txt`:
`kVocab=129280`, `kMaxRows=8192`, `kAttnBatchRows=4096`, `kGatherBytes=10485760`,
`kMaxBatchLogitsRows=20`, `kSpecBatchRows=576`, `kMaxDraftBlock=8`,
`kDspine2Block=8`, `kSpecQSlabRows=64`, `kMaxShardedRuns=64`, `kMaxShardedRows=128`,
`kInlinePicks=16`, `kPickBytes=6`, `kRdmaInlineMaxBytes=96`, `kWorld=3`,
`kHeadChunkRows=256`, `kIndexLogitsBytes=134217728`, `spec_max_active=3`,
`spec_multi_k=2`, `dspine2_k=8`, `suffix_limit=128`, `adaptive=1`,
`dspine2_min_cum_prob=0.30`.

## 3. Production branch and side-effect map before pruning

Source locations in `V/runtime/src`:

| Branch | Production behavior / side effects | Baseline short-circuit | Candidate skip |
|---|---|---|---|
| `G-multi` | `HeadProjection::prepare` greedy argmax readback then `inline_pick_batch` rank vote over all rows in `kInlinePicks=16` chunks (`forward.cpp:2290-2335, collectives.cpp:859-905`); `greedy_commit_count` (`runtime_internal.hpp:1664-1670`) | commit scan stops at first mismatch/EOS; exchange packets/votes already done for all rows | none: skipping exchange chunks would change packets/rank votes |
| `G-single` | `prepare(..., exchange=false)` then `greedy_verify_picks` chunks (`forward.cpp:527-545`) | chunk loop stops after first mismatch/EOS | none: already short-circuited; chunk vote cannot be skipped without changing packets |
| `O` one-hot | `verify_one_hot` calls `projection.sample` per row (`runtime_internal.hpp:1636-1650`); filtered sample does gather + `build_distribution` + `sample_distribution` + `agree_token` | stops immediately at mismatch/EOS | none: already row-short-circuited |
| `S` sharded unfiltered | qualifies runs (`forward.cpp:2368-2410`); `row_stats` loop computes `logits_verify_stats` D2H + `exchange_softmax_stats` for **all vrows** (`2433-2453`); acceptance loop breaks per run at first rejection (`2494-2535`); residual/bonus tasks only for rejection row or full-accept last row | acceptance/residual/bonus already stop per run; legal bs<=8 rows all in one head chunk (`head_chunk`, `runtime_internal.hpp:896-905`) | strict candidate skips nothing before rejection is known; after acceptance loop no work remains for later rows |
| `L-seq` general sequential | `pending_q_probs` prebuild loop (`forward.cpp:3103-3114`); chunk gather; per-row `verify_one_row`; sequential loop sets `stop` at first mismatch/EOS (`3213-3228`) | target p distribution/residual already skipped after `stop`; only q prebuild is earlier | none for sparse q; dense fallback `L-qdefer` defers q build |
| `L-cyc` general cyclic | `gather_full_logits_batch_owned` then `cyclic_verify_exchange` (`forward.cpp:3203-3212`, `runtime_internal.hpp:2594-2643`): each rank computes **all owned rows** (`j=first_j; j<g; j+=3`) before exchange; replay stops at first rejection/EOS/remaining | replay stops after exchange, but pre-exchange owned rows after a local rejection are still computed | local skip of later owned rows after this rank's earlier rejection/EOS/budget-unreachable row; same exchange length/rounds, placeholder for unreachable slots |
| `L-qdefer` dense fallback | prebuilds q distribution for every draft before target verify (`forward.cpp:3103-3114`) | q prebuild does all drafts even if row 0 rejects | keep every q gather packet; defer `build_distribution` until row reached; skip later q builds |
| Prefill / cancel / rollback / state | prefill samples 1 row (`forward.cpp:3079-3090`); `kind==3` cancel `seq_reset` (`2781-2783`); `spec_valid_rows` rollback (`3240-3255`); sink/state updates (`3299-3305`); partial-offer resize (`spec.cpp:1332-1349`) | unchanged | candidate does not touch these side effects |

The witness also extracts the draft-side partial-offer controls (`dspine2.cpp:385-439,
2027-2077`; `spec.cpp:1332-1349`) to verify partial offers/unequal depths and does not
touch D230's merge (`dspine2_merge_topk`).

## 4. Correctness, adversarial paths and negative controls

`results.txt` contains 128 `CHECK ... status=PASS` plus 4 `CONTROL ... status=FAIL_EXPECTED`
(0 failures), covering:

- Legal shapes `bs=1,2,3,8` (`bs=8` forced config) x patterns full/first/middle/last,
  EOS first/middle/last, budget clip; filtered and unfiltered; `L-cyc`, `S`, `G-multi`,
  `G-single`, `O`, `L-seq`, `L-qdefer`.
- Partial offers: unequal depths `{1,3,6,8,2,5,7,4}` across 8 slots with mixed
  rejection/EOS/clip patterns; cancellation slot mixed with decode slots.
- Adversarial cross-rank paths: three `peer_link` permutations; invalid draft token
  before and after rejection; exchange geometry/early-return controls.
- Compared exactly: committed token order, emitted/processed counts, finished/EOS,
  rollback `valid_rows`, draft/pending state, history tail, reachable-row RNG draws
  and next-step RNG keys, per-rank status, exchange call counts/lengths.
- Negative controls detected as expected: token-state mutation; healthy vs mismatched
  `ExchangeLog` early-return detection; source-extracted constant check.

## 5. Paired host-boundary timing (15 pairs per cell, critical path = max over 3 ranks)

Complete data in `results.txt` `TIMING_CSV`/`VERDICT` sections. Key rows
(microseconds; `saved_med` is paired critical-path saving; `q25` is paired lower
quartile; negative q25 or equal work units means no robust reduction):

| Branch/cell | work base->cand | base crit med | cand crit med | saved med (q25) | ratio | disposition |
|---|---:|---:|---:|---:|---:|---|
| L-cyc bs1 full unfiltered | 9->9 | 3629.7 | 3667.1 | +7.9 (-122.1) | 0.998 | NO_REDUCTION |
| L-cyc bs1 first unfiltered | 9->7 | 3744.2 | 3710.5 | +44.1 (-25.3) | 0.988 | NO_REDUCTION (q25 crosses 0) |
| L-cyc bs1 middle unfiltered | 9->8 | 3825.5 | 3629.6 | +186.0 (-1.7) | 0.952 | NO_REDUCTION (q25 crosses 0) |
| L-cyc bs1 last unfiltered | 9->9 | 3809.4 | 3754.3 | +82.9 (-0.9) | 0.979 | NO_REDUCTION |
| L-cyc bs2 first unfiltered | 18->14 | 7442.6 | 7389.6 | +113.9 (-5.7) | 0.984 | NO_REDUCTION |
| L-cyc bs2 middle unfiltered | 18->16 | 7571.2 | 7425.0 | +202.3 (+132.3) | 0.973 | REDUCED |
| L-cyc bs3 first unfiltered | 27->21 | 11379.0 | 10974.8 | +384.1 (+70.2) | 0.966 | REDUCED |
| L-cyc bs3 middle unfiltered | 27->24 | 11090.0 | 10911.4 | +185.1 (+43.5) | 0.984 | REDUCED |
| L-cyc bs8 first unfiltered | 72->56 | 30247.2 | 29237.2 | +935.7 (+564.4) | 0.969 | REDUCED |
| L-cyc bs8 middle unfiltered | 72->64 | 30049.3 | 29146.2 | +844.3 (+405.6) | 0.972 | REDUCED |
| L-cyc bs1 first filtered | 9->7 | 389.8 | 326.7 | +63.5 (+60.4) | 0.837 | REDUCED |
| L-cyc bs1 middle filtered | 9->8 | 389.5 | 326.3 | +64.0 (+59.9) | 0.836 | REDUCED |
| L-cyc bs1 depth3 first (g=4) | 4->3 | 3648.9 | 1864.1 | +1799.2 (+1678.7) | 0.512 | REDUCED |
| L-cyc bs1 depth6 first (g=7) | 7->5 | 4510.0 | 1945.9 | +2578.0 (+2480.8) | 0.429 | REDUCED |
| L-qdefer forced full | 75->51 | 40361.1 | 23774.5 | +16353.4 (+15822.6) | 0.588 | REDUCED (forced fallback) |
| L-qdefer forced first | 30->6 | 19888.9 | 4221.4 | +15968.6 (+15297.3) | 0.208 | REDUCED (forced fallback) |
| S bs1/bs8 all patterns | equal | 2.2-16.1 | 2.2-18.5 | noise, q25 <= 0 | 0.81-1.11 | NO_REDUCTION |
| G-multi bs1/bs8 all patterns | equal | 575.9-580.2 (bs1) | 575.6-580.5 | ~0 | ~1.000 | NO_REDUCTION |
| G-single all patterns | equal | 577.9-579.4 | 578.0-579.7 | ~0 | ~1.000 | NO_REDUCTION |
| O all patterns | equal | 147.6-1284.4 | 145.6-1287.3 | ~0 | ~1.000 | NO_REDUCTION |
| L-seq bs1 all patterns | equal | 1953-9651 | 1965-9789 | q25 <= 0 | ~0.99-1.00 | NO_REDUCTION |

Interpretation:

- **Sharded unfiltered S is already at the strongest short-circuit**: for legal
  `bs<=8`, `n_vrows<=72` rows fit one head chunk (`head_chunk` cap 256), so the
  all-row stats exchange cannot be pruned before the acceptance loop without changing
  packet rounds/geometry; after the exchange, acceptance/residual/bonus already stop
  per run. Work units are equal and paired differences are noise (2-18 us boundary).
- **Greedy multi/single, one-hot, sequential lossless**: baseline already stops at
  first mismatch/EOS; no pure remaining host distribution work exists. Candidate is
  identical or would change packets/rank votes.
- **Cyclic general lossless**: local pruning reduces aggregate work (e.g., bs=8 first
  72->56 units) and gives modest critical-path reductions on first/middle rejection for
  bs=2/3/8 unfiltered (~1.6-3.4%) and filtered bs=1 (~16%). It gives **no reduction**
  on full accept or last-rejection controls (work equal), and at bs=1 unfiltered
  full-depth first/middle the paired q25 crosses zero (not robust). Larger reductions
  occur only for uneven rank row splits (partial offers g=4/g=7 first rejection), and
  the candidate replaces unreachable exchange decision slots with `{0,0}` placeholders:
  packet length/rounds and all consumed decisions are unchanged, but bytes of
  unreachable slots are not byte-identical to baseline. If "without changing packets"
  requires byte-identical payloads, this candidate also fails that constraint.
- **L-qdefer dense fallback**: deferring `build_distribution` while keeping every q
  gather packet reduces critical path 41-79%, but this branch requires
  `pending_q_sharded` plus a sharded-handled miss (`run.count > 9` or
  `pending_q_sharded_count < run.count-1` or >64 runs/>128 vrows); it is not reached
  by the legal bs<=8 depth<=8 normal sharded path (`spec_q_reserve`/`forward.cpp:2381-2384`).

## 6. Cost, uncertainty and gaps

- L3 host witness only. Device row merge, target rows, device `logits_verify_stats`,
  residual/bonus kernels, RDMA wire latency, tokenizer/callback and state storage are
  not executed or timed. Host witness absolute microseconds are not engine tok/s or
  TTFT; no 3x or whole-step claim.
- Production `build_distribution` uses `ExpPool` multi-threaded `exact_exp_into` when
  `n>=4096` and hardware concurrency >1 (`math.cpp:342-424`); the witness reimplements
  the same math single-threaded to respect the single-core lock. Multi-threaded
  production distribution construction could shrink the skipped host fraction.
- Synthetic logits/templates (accept/reject/EOS/bonus) and sparse/dense q are bounded
  fixtures, not real model distributions; filtered timing uses `top_k=40` hot-set
  path; real hot-set sizes/logit shapes differ.
- Sharded device stats compute is precomputed outside the timed host boundary (as a
  device-kernel stand-in); sharded boundary timing includes host packing, exchange
  copies/combine, acceptance, residual/bonus host work and state assembly.
- Timing excludes tokenizer/callback text work and fixture logits generation; those
  are identical between arms or workload input. No hidden warmup; each paired arm
  executes fresh local buffers/state inside the timed boundary. `bs=8` cells require
  forced config (`adaptive=0`/`spec_max_active=8`) per d220/d179.
- No target parity, native weights, or cluster/hardware access.

## 7. Integration and named next test for coordinator A

- Keep V unchanged. Do not integrate the cyclic placeholder skip as a general
  replacement: it is rejected on no reduction across the majority of legal branches
  and controls, and its unreachable-slot payload differs from baseline bytes.
- If coordinator A wants the scoped cyclic partial-offer win (g=4/g=7 first rejection)
  or the forced dense-q fallback deferral, require a separate reviewed change with
  byte-exact packet semantics decision and a gated host-only A/B on the real
  `forward.cpp` verification boundary using matched synthetic fixtures and actual
  three-rank exchange stubs before any target timing.
- Named next test: gated host-only A/B of actual `forward.cpp` cyclic/shared verify
  boundary on legal `bs=1/2/3/8`, depth 8, first/middle/last rejection with real
  exchange stubs; D230 remains the owner of any merge-only optimization.
