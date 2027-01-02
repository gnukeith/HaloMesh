# A03 — recovering full exact target selections without projecting or exchanging every verification row

Lane A03, CPU 2, development machine only. No hardware, no network, no engine target built,
[Local workflow details omitted.]
`upstream/{DeepInfer,atlas,exllamav3}` (read-only, never executed).

## Verdict

1. **There is no exact target-head elimination available.** The head weight is read once
   per step for *all* verification rows, because the head projection is weight-bandwidth
   bound for every row count the engine uses. Removing rows does not remove a weight
   touch; chunking *adds* one.
2. **Deferred / chunked row elimination is bit-exact, but only inside one kernel family.**
   For a head tile of m <= 16 rows (raw bf16 or zip3), a row's logits do not depend on how
   many other rows share the tile. That is proven from source and confirmed numerically
   (T1, T2). For m >= 17 the head switches to the WMMA tile family, whose per-row
   arithmetic is selected from the tile shape; deferral is not established exact there.
   A solo verify step is 9 rows (safe). Eight sessions at 9 rows each is 72 rows (unsafe).
3. **Even where it is exact, deferral is a large net loss.** On the measured gate matrix it
   trades 2.80 extra head tiles (1178 MiB of extra weight traffic per rank at bf16) for
   1.29 fewer gathered rows (0.64 MiB). That is a 1853x net loss in bytes, plus 2.8 extra
   collective round trips, and it saves **zero** host work — the ordinary path already
   stops processing rows at the first rejection and only over-gathers.
4. **The one real saving in this area is not target-head elimination and already exists.**
   `verify_sharded_unfiltered_batch` keeps the row on the device for unfiltered sampled
   verification. Its cost is a contract fork, not a bug: on my model it emits a different
   token sequence from the host double path in 459 of 720 scenarios.
5. **A proposal-only shortcut is rejected with evidence** (645 of 720 scenarios diverge).
   It must never be reported as target-head elimination.

## What the v8 path actually does

From `kernels/runtime/src/forward.cpp` and `spec.cpp` (checksums in the artifact section):

- `HeadRows::build` (`runtime_internal.hpp:871`) collects every emitting row. A verify slot
  contributes V = min(K+1, kSpecMaxRows, ctx_rem, out_rem) rows; the learned-draft path caps
  K at `kMaxDraftBlock` = 8, so V <= 9.
- `HeadProjection::load` (`forward.cpp:2265`) projects the whole tile in one call:
  `linear_bf16_to_f32(e, x_norm, e.w.head, current.count, e.index_logits)`. The head is
  vocab-sharded, `head_rows` = 43104 of `kVocab` = 129280, `kHidden` = 5120.
- Selection branches on `spec_verify_mode`:
  - Greedy: `logits_local_argmax` for every row, then `inline_pick_batch` (6 B/row,
    16 rows per inline exchange), then `greedy_commit_count` short-circuits at the first
    mismatch. Every row is projected and every pick exchanged.
  - One-hot: `verify_one_hot` walks rows and breaks at the first mismatch, but
    `projection.sample` re-projects a tile whenever the row leaves the cached chunk.
  - Lossless, unfiltered q, sharded q: `verify_sharded_unfiltered_batch`
    (`forward.cpp:2352`) exchanges only softmax stats, residual sums and picked tokens.
    No row is gathered.
  - Lossless, filtered (top-k / top-p) or dense/sparse q: `gather_full_logits_batch` moves
    g = min(want-r0, avail, kMaxBatchLogitsRows = 20) full rows to the host, then per row
    `build_distribution` (full vocab, double), an accept test, a full-vocab residual and
    `sample_distribution`. `use_cyclic_spec_verify` splits the *host work* three ways and
    exchanges 8 B/row of decisions, but the allgather still moves every row of the chunk.
- `spec_valid_rows` then rolls back KV, window, journal and engram state for invalidated
  successors.

The over-gather is real and is the only thing deferral would remove: the gather happens
before the per-row loop, so a rejection at row 0 still pays for all V rows on the wire.

## The exactness gate, and why it is the whole question

`dense.hip` selects arithmetic from the tile row count:

- `dense_rows<M>` (`dense.hip:89`) keeps four FMA chains per row, visits k-groups in the
  order `gidx(step) = (step + shift) % (k/8)` with `shift = (row*8) % groups`, and reduces
  with `dense_sum` then a 32-lane butterfly. `shift` depends only on the *output column*,
  never on m, so the per-row accumulation order is m-independent.
- The one M-dependent branch is the final reduction: `sum_wave` for M <= 8 and a
  `__shfl_xor` loop for M > 8 (`dense.hip:211-218`). Both are XOR 16, 8, 4, 2, 1 with a
  single IEEE add per level, so they are the same tree. **T1: 200000 random 32-lane
  vectors, 0 bitwise differences.**
- `pipeline` differs between M == 1 and M > 1, and zip3 uses a separate `escape_pipe` loop
  for M <= 6, but both fetch the same bytes at the same group index and both end in
  `unzip8_core` with the same arguments (`packed.hpp:115`, `dense.hip:37`). Values are
  preserved.
- `cached_k` is 256, so the head (k = 5120) never takes the `Cached` variant, which is the
  only path that would zero `shift`.
- **T2: at the real k = 5120, 360 comparisons across m = 1..16, 0 bitwise differences in a
  row's logits.**
- `launch_prefill` routes m <= 16 to `launch_rows` and m >= 17 to `prefill_tile` /
  `dense_tile` (WMMA). `head_chunk` (`runtime_internal.hpp:899`) balances tiles inside a
  step precisely so that "a 1..16 row tail cannot change the GEMM accumulation order from
  WMMA to the small-row GEMV implementation" — the codebase already treats tile row count
  as part of the arithmetic contract. It cannot equalise across steps or across
  concurrency.

**T7** (tile shapes from the constants): solo decode 1 row and solo verify 9 rows stay in
`dense_rows`; 2 sessions x 9 rows and everything above land in the WMMA family. So deferral
changes the kernel family exactly in the regime the shared goals target (eight sessions).

**T3** measures what a k-association change costs. Against a double reference, the
`dense_rows` model is within 1.25e-6 and a WMMA-shaped model within 6.67e-6; the two
models differ by up to 7.15e-6. On near-duplicate column pairs the argmax flips in 22% of
pairs whose double-precision top-2 gap is in [1e-7, 1e-6), 1.3% in [1e-6, 1e-5), and 0%
above 1e-5. The WMMA model is a *model*, not the shipped kernel; the transferable result is
the sensitivity threshold, not the bits.

An exact tie is safe in a way a near tie is not: two columns see identical arithmetic, so
an exact logit tie stays exact and the lowest-id rule decides identically. A near tie below
~1e-5 is where a family change can move the selection. Whether such gaps occur depends on
the real head — specifically on whether it contains duplicate or near-duplicate rows, which
is plausible given the compressed token map in this model family and is checkable offline
from the shard.

## Gate matrix results

720 randomized scenarios over 12 configurations (unfiltered T=1.0 and T=0.7, top_k=8,
top_p=0.9, top_k=32 + top_p=0.95, exact logit tie, one-ulp near tie, EOS inside the
drafts, max_tokens=2, sparse proposal q, low and high acceptance), 2..9 rows each, compared
bitwise on the emitted token sequence:

| comparison | mismatching scenarios |
|---|---|
| deferred / chunked (chunk 1,2,3) vs ordinary | 0 / 720 |
| deferred protocol-error-detection differences | 0 / 720 |
| greedy deferred vs greedy ordinary | 0 / 720 |
| device float32 vs host double | 459 / 720 |
| proposal-only shortcut vs ordinary | 645 / 720 |
| sequential-RNG counterfactual vs ordinary | 499 / 720 |

Two of these need naming precisely.

- **Position-indexed RNG is what makes row elimination exact.** `forward.cpp:3139` seeds
  each row from `(seed, step_id, seq_id, emitted + r)`, so a row's draw depends on nothing
  about earlier rows. Replacing that with one sequential stream — a common engine design —
  makes deferral diverge in 499 of 720 scenarios. Any deferral proposal must state that it
  preserves per-row RNG independence, not just per-row arithmetic.
- **Deferral weakens protocol-error detection.** Rows after a rejection are never checked,
  so a bad draft id or an inconsistent sparse-q row in an invalidated row would go
  undetected. My matrix found 0 differences because the generator produces valid rows; the
  exposure is structural and should be closed by validating every row before elimination.

## Weight touches versus rows, synchronisation and cache

Mean per step over the gate matrix (V mean 5.37, emitted mean 3.80):

| strategy | tiles (weight touches) | rows projected | rows gathered | rows processed | host vocab elems | syncs |
|---|---|---|---|---|---|---|
| ordinary (v8 host, filtered) | 1.00 | 5.09 | 5.09 | 3.80 | 16896 | 1.00 |
| deferred chunk=1 | 3.80 | 3.80 | 3.80 | 3.80 | 16896 | 3.80 |
| deferred chunk=2 | 2.16 | 4.06 | 4.06 | 3.80 | 16896 | 2.16 |
| deferred chunk=3 | 1.63 | 4.26 | 4.26 | 3.80 | 16896 | 1.63 |
| greedy ordinary | 1.00 | 5.37 | 0 | 5.37 | 0 | 1.00 |
| greedy deferred | 2.98 | 2.98 | 0 | 2.98 | 0 | 1.00 |
| device float32 (sharded) | 1.00 | 5.37 | 0 | 4.00 | 0 | 5.21 |

Byte accounting at the real geometry (`head_rows` 43104 x `kHidden` 5120 = 220.7 M params
per rank; one gathered row = 129280 x 4 B = 505.0 KiB):

- One head tile is **420.9 MiB** at bf16 (85.5 MiB at zip3, 3.25 bit/weight assumed). The
  head's storage is shard-dependent (`loader.cpp:1702`, `native_zip3`), so both are shown.
- One head tile is worth **854 gathered rows** at bf16, **173** at zip3.
- A whole verify step moves at most 9 rows, i.e. **1.05%** of one bf16 tile.
- Deferral at chunk 1 costs 2.80 extra tiles = 1178 MiB to save 1.29 rows = 0.64 MiB:
  **1853x net loss** (376x at zip3). Chunk 3, the best case, is still **648x** net loss.
- Host work is unchanged by deferral. The ordinary path already processes only 3.80 of 5.09
  rows; it merely over-gathers.
- Synchronisation: chunk 1 adds 2.8 round trips per step. The device-float32 path removes
  all row gathering but needs 5.21 round trips per step, so its win depends entirely on the
  row-gather bandwidth to round-trip-latency ratio, which I cannot measure here.

Measured host cost at the real vocabulary, on this development CPU (not the cluster):

- `build_distribution` unfiltered: 0.881 ms/row
- residual + `sample_distribution`: 0.228 ms/row
- `build_distribution` top_k=32 + top_p=0.95: 1.799 ms/row
- a 9-row unfiltered verify step: 9.99 ms of host work

That host cost is the largest per-row term in the sampled filtered path, and deferral does
not touch it. Moving it to the device does — and that is the existing sharded path, with
the 459/720 contract fork attached.

## Head share of a decode step (estimate, not measured)

Routed experts per token: 40 layers x 6 experts x 3 x 5120 x 2304 = 8.49 G params, i.e.
2.83 G per rank; at `UE8M0_2BIT` that is 707.8 MB per rank per token. The head is 441.4 MB
(bf16) or 89.7 MB (zip3). So the head is roughly **11-38% of a decode step's weight bytes**
before attention weights are counted. It is touched exactly once per step for all rows, so
per *emitted* token it is 1/(A+1) tiles. The only lever that reduces head cost per emitted
token is a longer accepted prefix — the drafting lane, not this one.

## Penalties

v8 has no penalties. `SampleParams` (`runtime_internal.hpp:388`) is temperature, top_p,
top_k, seed, max_tokens, eos_token_id, flags, and a repository-wide search finds no
repetition, frequency, presence or logit-bias term. The upstream engine for this model
family applies a *static* decode blacklist (`logits.index_fill_(-1, blacklist, -inf)` in
`deepinfer/model_executor/layers/target_sampling.py:247`). A static per-index mask commutes
with deferral and is therefore safe. A history-dependent penalty would not: it makes row r's
selection depend on tokens accepted from rows 0..r-1, so a row projected before its
predecessors are known cannot be selected exactly. If penalties are ever added, the
ordinary path's semantics (all rows selected independently, or sequentially) must be pinned
before any deferral claim is made.

## Upstream corroboration

- `DeepInfer` treats batch-composition-independent results as an explicit, slower opt-in:
  `DEEPINFER_BATCH_INVARIANT=1` switches on `use_deterministic_algorithms` and disables
  fused projections, and `eval/run_eval.py:74` describes it as "results independent of batch
  composition (slower)". Tile-shape-dependent numerics are the default in this model family.
- `DeepInfer` has a device-side exact rank CDF over the full 129280 vocabulary,
  `sum_smaller_probs`, with equal probabilities ordered by column index — the same tie rule
  as v8's host path. That is the mechanism that makes device-side selection viable without
  moving the row.
- `exllamav3`'s dynamic sparse LM head answers the **drafter's** argmax from a candidate
  subset and counts target tokens outside the subset as misses. It is a proposal-side
  approximation with an explicit miss counter. It is the concrete example of the thing that
  must not be relabelled as target elimination.

## Limitations and what is not established

- T3's WMMA-shaped accumulation is a model. It establishes a sensitivity threshold, not the
  shipped kernel's bits.
- T2 covers one output column at a time at the real k, not a full 43104-column tile. The
  claim is per-element, so it composes, but it is not a full-tile bitwise test.
- The gate matrix runs at n = 4096 for throughput; the semantics under test do not depend on
  n except through the `maxv - 18` hot-set threshold, and T6 runs at the real 129280.
- No hardware number is claimed. Every byte and round-trip figure is either arithmetic from
  source constants or a development-CPU timing.
- The head's storage (bf16 vs zip3) is not determinable from the runtime source alone; both
  cases are carried through.
- The real distribution of top-2 logit gaps is unknown, so the practical frequency of
  family-change flips cannot be stated.

## Future isolated hardware protocol (no cluster change, no deployment)

1. **Decide the gate.** On one node, with a fixed head shard and a fixed x tile, project the
   head at m in {1, 2, 4, 8, 9, 16, 17, 32, 72} and dump raw FP32 logits for a fixed column
   set. Compare bitwise. If m <= 16 agrees and m >= 17 does not, the gate in this report is
   confirmed and deferral is confined to solo verification.
2. **Measure the gap distribution.** Over a real decode stream, log the per-row top-2 logit
   gap. The fraction below 1e-5 is the practical exposure to any family change.
3. **Check for duplicate head rows.** Offline from the shard: count columns that are
   bit-identical or within 1e-5 of another. Non-zero makes exact ties real and makes the
   family-change risk concrete.
4. **Only then** evaluate the device-side filtered path, with the 459/720 fork measured as
   the accepted cost of the contract change.

## Command, checksums, artifacts

Build and run (single job, assigned core, no network):

```
g++ -O2 -std=c++20 -fno-fast-math -ffp-contract=off -Wall -Wextra -o a03 a03.cpp
taskset -c 2 ./a03 > final_run.txt
```

Artifacts, relative to the worktree root:

- `work/a03/PLAN.md`
- `work/a03/a03.cpp` — sha256 `039a792add24ab97345f875e3089a6255cc9472209de1c4ce0ec7ea485ec902e`
- `work/a03/final_run.txt` — sha256 `2fb544eda9a9ac95835b670b609f668d86de91703416a72c3f55870dff7f7977`

Read-only inputs inspected (sha256):

- `reference-v8/kernels/runtime/src/forward.cpp` `49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718`
- `reference-v8/kernels/runtime/src/spec.cpp` `3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c`
- `reference-v8/kernels/runtime/src/math.cpp` `ce7a3619a374b1409b6b5b7fb9348360ed0d0d0e574ec2ef470564c4e2544711`
- `reference-v8/kernels/runtime/src/runtime_internal.hpp` `aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c`
- `reference-v8/kernels/runtime/src/runtime_ops.hip` `891af0af8897c3b757b8dd909f43ba1d3b7467be61fe0ba15da0b31056213cf3`
- `reference-v8/kernels/hip/dense.hip` `6c007d2a1772bd1728a1d24b6a1e0f1143c0962bce10f33ccbdcc50e8e1ceac1`

## Retention

The ordinary path stays the fallback. The prototype prints a verdict per strategy so a
rejected strategy stays rejected in the record: the proposal-only shortcut and the
sequential-RNG variant are both retained as negative findings.