# mc5 | Split-bank ratio-two KV | 2026-12-30 | preliminary, same contract

**L1 arithmetic and L3 host differential only. No HIP build, no hardware, no
elapsed time.** The patch is a source change to the supplied v8 kernels plus a
CPU test that compiles and runs the shipped kernel bodies. Nothing here
measures speed, and nothing here qualifies a 3x cold-prefill claim.

## Decision

Ship a source-only `-p1` patch that lets a ratio-two lane which outgrew the
shared bank keep the dense latent prefix the shared-bank path already builds and
put only the tail in `tmp_bf16`, with a second KV base selected by slot in the
MLA consumer. Retain the original `LongKvBatch` loop for every shape the new
path does not cover. No new environment knob, no new engine flag, no new
fallback path.

## Original and strongest qualified references

* **Original.** v8 `forward.cpp` private path: `attention_kv_build_batch` into
  `tmp_bf16` for 64-row batches, `LongKvBatch` geometry, `hm_sparse_mla` per
  batch. Every picked occurrence of a group is expanded again.
* **Strongest qualified alternative.** A108's owner-directory election: 22.749x
  modeled transactions at saturated overlap but 1.058x on scatter, worse than
  v8 on disjoint picks, and it needs atomics, a directory, a reset kernel and a
  4.5 MB index footprint inside a 10 MB scratch.
* **Chosen.** A108's split bank. It has no overlap test, no atomics, no
  directory, no sort and no change to key order. A108 measured 1.996x on
  scatter, 1.969x on disjoint panels, 4.581x coherent and 9.815x saturated for
  the last lane in a 4 MiB, 64 B, 8-way, 16-block cache model.

## Mechanism

Per lane at ratio two, with `win_span = cnt + 127` and `n_run = (w_end+1)/2`:

    bank [0, win_span)        window rows      rebuilt every layer
    bank [win_span, split)    dense latent     rebuilt only when !reuse
    tmp  [0, overflow)        tail latent      rebuilt every layer
    tmp  [overflow*512, ...)  tail signed map  rebuilt every layer
    split = win_span + dense  = kSoloKvWidth when a tail exists
    slots = split + overflow  = win_span + n_run

The consumer selects a base with `attention_row(cache, kv_hi, kv_split, k)`.
Slot numbers stay lane-global, so `split_kv_index` is `shared_kv_index` with the
map lookup split across the two maps. Key order, tile order, every WMMA, the
rescale, the ordered denominator sum and the epilogue are untouched.

## Conditions for a total improvement

For exposed fraction `f`, local elapsed ratio `r` and added cost `a`,
3x needs `f(1-1/r) >= 2/3 + a`. With A108's modeled `r` on the last lane:

| overlap | modeled r | 1-1/r | f needed at a = 0 |
|---|---:|---:|---:|
| disjoint panels | 1.969 | 0.492 | 1.355 (impossible) |
| scatter | 1.996 | 0.499 | 1.336 (impossible) |
| coherent | 4.581 | 0.782 | 0.853 |
| saturated | 9.815 | 0.898 | 0.742 |

The displaced work is 83.6% of all latent unpacks by count, but that is a count
share, not a time share: QK, PV, the selector, projections, MoE, RDMA and
sampling are untouched. **No measured `f`, `r`, bandwidth or compute rate
exists, so this patch does not support a 3x cold-prefill claim.** The honest
statement is a large reduction in redundant expansion whose realized value is
cache-dependent.

## Exact accounting at the default 409,600-token prompt

Reproduce with `./build/counts 409600`. 100 lanes, 40 layers, 50 aligned
8,192-row steps, two 4,096-row lanes, `kv_unpack_reuse=1`, `yoco_skip=1`,
`pingpong=1`, solo text prefill.

| quantity | v8 private path | split bank |
|---|---:|---:|
| spans | 396 (lanes 79..100, layers 2..19) | 396 |
| latent unpacks | 830,472,192 | 19,858,806 |
| window unpacks | 4,840,704 | 1,672,308 |
| latent page-read bytes | 239,175,991,296 | 5,719,336,128 |
| latent write bytes | 850,403,524,608 | 20,335,417,344 |
| signed-map write bytes | 0 | 86,124,456 |
| launches | 50,688 | 51,084 |

Count ratio 41.819x. Net traffic removed 1,063.5 GB, added 0.086 GB.
Compulsory page-read bytes are **unchanged** at 61,813,555,200: the union of
addressed lines is identical, only the repetition disappears. Attention key
reads are identical because `batch.stride` and the key order do not change.

The tail is rebuilt on every one of the 18 ratio-two layers because `tmp_bf16`
is `index_scratch`; the dense prefix is rebuilt only at layers 2, 8 and 14.

## Added cost

* 396 extra launches, +0.78% on the displaced spans.
* 86.1 MB of signed-map writes.
* Two pointer selects per key fetch in the MLA inner loop, amortized over the
  four 32 B fragments a key load already issues.
* A wave whose 16 keys straddle the split issues two address streams. A108
  modeled this; it is not measured here.
* The dense bank expands groups no query selects. Its page reads are exactly the
  union, so this adds no compulsory traffic, but it does add writes.

## Test

`taskset -c 11 ./build/split_bank_test all` compiles `LongKvBatch`,
`long_attention_rows`, `shared_kv_index`, `split_kv_layout`,
`split_kv_index`, `attention_row`, `gather_latent`,
`k_attn_kv_build_batch`, `k_attn_kv_split_build` and `k_split_kv_indices`
verbatim from the patched tree (`extract.py`, checksummed) and runs the two
arms against one page pool, comparing the resolved 8-channel fingerprint of
every `(row, column)` in the same order.

| case | keys | mismatches | err batch/split |
|---|---:|---:|---|
| causal-lane100 (tail 45,023) | 2,621,440 | 0 | 0/0 |
| causal-lane79 (tail 2,015) | 2,621,440 | 0 | 0/0 |
| disjoint-lane100 | 2,621,440 | 0 | 0/0 |
| duplicate-lane79 | 2,621,440 | 0 | 0/0 |
| missing-pages | 2,621,440 | 0 | 0/0 |
| malformed-unselected | 2,621,440 | 0 | 0/0 |
| malformed-selected | 2,621,440 | 16, all masked | 9/9 |
| stale-generation | 1 column | split masks, batch reads a stale page | 0/0 |

474 checks, 0 failures, 45.3 s, 399 MB peak RSS, one core.
Layout checks cover all 100 lanes: the tail map starts one row stride past the
tail rows, tail plus map fit `tmp_bf16`, `split` equals `kSoloKvWidth` exactly
when a tail exists, and a doubled map stride would overflow `tmp_bf16`.
Dual-lane checks confirm each lane's dense part fits its own half of the
attention arena and that the scratch is duplicated per lane.
The reuse case confirms the dense prefix and its map survive untouched while the
window rows, the tail rows and the tail map are rebuilt.

## Disproof and negative controls

`python3 mutate.py` injects one defect at a time into a scratch copy and
requires the test to fail. Five of five fail as required, zero holes:

    drop-two-base-select     TEST_FAILED_AS_REQUIRED
    drop-available-guard     TEST_FAILED_AS_REQUIRED
    ignore-overflow-map      TEST_FAILED_AS_REQUIRED
    wrong-tail-map-offset    TEST_FAILED_AS_REQUIRED
    skip-tail-on-reuse       TEST_FAILED_AS_REQUIRED

`python3 source_audit.py`: 27 checks, 0 failures. It pins the environment knob
set at 35 names, the two-base helper as the only cache address in the MLA
kernels, the `hm_sparse_mla` validation, the tail map stride, the retained
original loop, the explicit gate, the absence of any new sync, copy or
allocation, exactly two new kernels and two new host wrappers, and no new file
or include.

## Negative results and known divergences

* **A pick past the row's completed groups is masked by the split bank and read
  by the private path.** The causal producer cannot emit one. When a stale
  physical page happens to map there, the split bank is strictly safer. This is
  a real behavioural difference and is asserted, not hidden.
* **A selected malformed scale raises `HM_NONFINITE` in both arms before
  attention runs, but the split bank also masks the column** while the private
  path leaves a NaN row addressable. The device error makes the step fail
  either way.
* **An unselected malformed dense row does not reject.** This matches the
  existing dense path and is required, because the split bank expands groups no
  query selects.
* **First-error precedence can differ** when several distinct faults race in
  one launch. `reject` is a first-writer `atomicCAS`, so the existing code has
  the same nondeterminism.
* **Ratio one is not enabled.** The same kernel would serve ratio-one lanes
  whose tail fits `tmp_bf16`, but A108's evidence is ratio-two only. That is a
  one-term gate change, deliberately not taken.
* **A larger tile is not universally better.** A108 measured the 64-row
  schedule beating the 128-row one at 16 MiB with 64 interleaved blocks, so this
  patch keeps the original 64-row batches and does not merge attention launches.

## What is not verified

No HIP compile, no device execution, no ISA or register-spill inspection, no
occupancy, no measured misses or writebacks, no elapsed time, no logits, no
greedy or sampled trajectory, no concurrency, no tails. The patch replay is
exact against a fresh copy of the input, and that is the strongest statement
about the source. The numeric helpers the test runs are the shipped ones; the
page pool, the window fixture, the pick generator and the two-pass `__any`
emulation are test scaffolding.

## Evidence level

L1 for the counts and byte volumes (exact arithmetic on the shipped geometry).
L3 for the address, sentinel and order behaviour (host execution of the shipped
kernel bodies). L2 for cache traffic, and only by citation to A108. No L4, L5,
L6 or L7.

## Next named consumer

C01 cold prefill, through the coordinator. The smallest next step after paired
review is A108's protocol on one immutable 4,096-row ratio-two lane: compare
page, index, status, accumulator, output, continuation, logits and RNG bits
against unmodified v8 before any speed claim, then measure misses, writebacks,
stalls, occupancy, divergence and scratch on all ranks with randomized paired
controls across real overlap distributions.

## Files

* `patch/split-bank-ratio2.patch` - 7 files, +156/-7, `-p1` against
  `reference-v8/kernels`.
* `split_bank_test.cpp`, `counts.cpp`, `extract.py`, `mutate.py`,
  `source_audit.py`, `run.sh`, `PLAN.md`.
* `build/` - logs, `checksums.txt`, `inputs.sha256`, `patch_replay.txt`.

Run `./run.sh` from `work/mc5`. It takes the exclusive lock on
`limits/11`, pins core 11, sets `ulimit -c 0 -f 16384 -v 900000`, and
regenerates every artifact. Patch replay against a fresh copy of the input is
exact (`PATCH_REPLAY_EXACT=1`).

## Checksums

    88166b968cc219c6e701656ab2566096db54d24996b9ebe4b9526a2075bb5d62  PLAN.md
    2e9a511a38331d43b49d5f2994dc7b664a21c49d096406fa6573e18887df6d20  extract.py
    1fd6aee9ce06abc47785c0f69db5f47a06859382f19bf189d6f186ad654652bc  split_bank_test.cpp
    fcdd30743678dacf36e86fc0faba5bb43da8a9d6a2e707b8cccc77298b44a418  counts.cpp
    298af4eb354433506371204938003300adf3a65f72c9130521847dd3a7907686  mutate.py
    fe11e884d9868215bd909796f2a413990c681d6a10009c86e801bc5d0a58f682  source_audit.py
    e92f0d56fc9dc5a6c864a9057d59c56df295e828debdf453b51591964b32a191  run.sh
    2d459668533afe811711b7769fc13ebb59a50b4cb81d5148c8fbcef169324298  patch/split-bank-ratio2.patch
    7bd0ef4a588bd94752c4654e83656d1959475ef432842f14a33600596fca1f0f  build/extracted.inc
    ad5423e18cfcda5af5866ef2f5450dd93f194b470d3d7e3f7dadb09e9c0de874  build/parity.log
    6995d5c462d612f993c2f4599fb7ff73930e694e34c466bf9b38ba2e86b4d3e6  build/counts.log
    4b07bcf69eb4becebb38bd1f015615d5a78d28217b6717aa03d88a17f0cc8ea7  build/audit.log
    e70557306f3b492df78de978e6629596fd24c274fa29701b758b82eed23346e5  build/mutations.log

The 127 input-tree hashes are in `build/inputs.sha256`.
