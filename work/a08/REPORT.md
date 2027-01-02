# A08 | Bounded positive top-k compact exchange for speculative P and Q

**A runnable host candidate that is bit-exact against the unmodified native samplers, with a
430x reduction in application bytes per vocabulary row. It is not a decode win.** At the archived
shapes the vocabulary exchange is at most a few tenths of a percent of a decode cycle, so the
byte saving cannot produce the 3x target. The exactness result is the deliverable; the byte table
is a cost model, not a measurement.

Preliminary L1 math + L3 host prototype. No HIP, no device, no network, no target, no repo edit, no
[Local workflow details omitted.]

## 1. What was built

`a08_compact.hpp` (224 lines) is the candidate. It does not re-implement a sampler. It

1. scans a rank's own shard, detects `NaN`/`+inf`, and selects the local first `min(k, width)`
   entries under the **native** total order `(double(logit)*inv_t descending, id ascending)`;
2. packs them as `12`-byte header + `6`-byte records into a fixed stride, so the existing symmetric
   all-gather primitive carries the payload unchanged;
3. validates every received block (stride, tag, `kcap`, flags, offset range, offset uniqueness,
   payload finiteness) and rebuilds the union in ascending global id;
4. hands the union to the **unmodified** native `build_distribution` / `sample_logits` and scatters
   the result back to global ids.

The header carries a reserved exception flag. A sender that sees `NaN` or `+inf` anywhere in its
shard sets the flag and sends **zero** records, so no prefix is ever selected on an exception and
every rank sees the same flag and runs the original path.

## 2. Why it is exact for `0 < k < V`

`build_distribution` with `keep < n` never reads `sum_all`: the `keep < n` branch
(`math.cpp:528-574`) only materialises the hot set, and the fallback (`math.cpp:633-672`) only reads
the first `keep` sorted entries. `sample_logits` is the same (`math.cpp:228-335`). Therefore the
result depends on the row only through `maxv`, the global first `k` entries under the native order,
and the parameters. Two facts close the argument:

* every global top-`k` entry is inside its own shard's local top-`k`, because otherwise that shard
  would hold `k` strictly better entries and the entry would not be global top-`k`;
* `|hot_union| >= k` if and only if `|hot_full| >= k`, because the global top-`k` is contained in both
  the union and the full hot set. The native hot branch and the native fallback branch are therefore
  selected identically.

Both branches are exercised: rows whose hot set is larger than `k` (tied winners, flat rows, rows
exactly on the `maxv-18` cut) and rows whose hot set is smaller than `k` (`-inf` tails, `k=4096`
against a three-entry hot set).

## 3. Integration points

| Path | Native site | Replacement |
|---|---|---|
| Target P, speculative verify | `forward.cpp:3137` | one call building `p_probs` from the compact union |
| Draft Q, dense CPU | `spec.cpp:645` | one call building `prob` from the compact union |
| Direct filtered draw | `forward.cpp:575` | `sample_logits` over the union, index mapped back to a global id |

The verify lambda, the commit loop and the draft draw are otherwise untouched. The candidate keeps
the same collective and the same phase count; only the payload changes. No new transport primitive
is required. The cyclic decision exchange (`runtime_internal.hpp:2584-2645`) is not touched: it
carries 8-byte decisions and is unchanged by this work.

The harness proves the first two by compiling the **verbatim** native text and redirecting only the
single distribution-building call. `run.sh` asserts that the candidate text differs from the native
text in exactly three diff lines (two removed, one added) for both the verify lambda and the draft
draw, so the test cannot silently drift away from the native code.

## 4. States where the compact exchange is inapplicable

* `top_k == 0` — the `SampleParams` default (`runtime_internal.hpp:388-396`) and the sharded-Q
  rebuild (`forward.cpp:3112` passes `top_k=0, top_p=1`). `keep == n`, so the full row is required.
* `top_k >= V` — `keep == n` again.
* `temperature <= 0` or non-finite — greedy; in production this never reaches a host sampler
  (`forward.cpp:553-557` uses the device argmax).
* `NaN` or `+inf` in any local shard — collective exception, original path. `-inf` is **not** an
  exception: it is inert for `keep < n` and is proven exact, including an all-`-inf` row.
* Inactive rows — carried as a fixed header, contribute nothing, are never sampled.
* Sparse Q (DSPINE2) and sharded unfiltered Q — already compact, and the sharded route uses
  different arithmetic that must stay.
* Deterministic (suffix / n-gram) drafts — no proposal distribution exists; only target rows move.
* Shard width `>= 65536` — the `uint16` local offset would not be exact.
* Malformed packets — protocol error and abort, never a silent divergence.
* The single-owner reconstruction escape is **not** implemented here.

## 5. Demand under actual default settings

This is the decisive practical finding, and it is partly outside my assigned inputs.

* The engine has no `top_k` default: it copies the caller's value verbatim
  (`engine.cpp:2751-2752`), and `SampleParams{}` defaults to `top_k = 0`.
* Unfiltered sampling (`top_k == 0` and `top_p` outside `(0,1)`) never reaches a host vocabulary
  gather at all: `sample_row` takes the device Gumbel path (`forward.cpp:558-567`) and
  `spec_unfiltered` selects the sharded device proposal path (`runtime_internal.hpp:1621-1623`).
* The dense CPU Q path exists exactly when the row is filtered (`spec.cpp:630,643`), so:
  `top_k == 0` with `0 < top_p < 1` runs the dense path but is **not** compact-eligible;
  `0 < top_k < V` is the only eligible configuration.
* With `adaptive` on (default) and more than `spec_max_active = 3` live streams, `draft_cap` returns
  0 (`runtime_internal.hpp:665`), so there are no trained proposals and no Q exchange at all.

So under the engine's own defaults the candidate has **zero demand**. Whether the shipped gateway
sets a positive strict `top_k` is unknown from my inputs: `reference-v8/control-plane` is not in my
assigned read set. That single fact decides whether this work is live or dead, and it should be
answered before anything else is spent on it.

## 6. Bytes over full cycles

Application bytes per decode step, summed over the 6 directed links, including decision and
`agree_token` traffic, for the shipped defaults (`adaptive` on, `spec_max_active` 3,
`spec_multi_k` 2, `dspark_k` 5, `suffix_limit` 128):

| shape | rows | phases | baseline | k=8 | k=64 | k=512 | k=4096 | ratio@64 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| solo, dspark_k=5 | 11 | 7 | 11,376,736 | 4,056 | 26,232 | 203,640 | 1,622,904 | 433.7x |
| 2 streams, adaptive cap 2 | 10 | 6 | 10,342,496 | 3,696 | 23,856 | 185,136 | 1,475,376 | 433.5x |
| 3 streams, adaptive cap 2 | 15 | 8 | 15,513,744 | 5,544 | 35,784 | 277,704 | 2,213,064 | 433.5x |
| 8 streams, no trained draft | 8 | 16 | 8,274,112 | 3,072 | 19,200 | 148,224 | 1,180,416 | 430.9x |
| 8 streams, ngram n=4 | 40 | 80 | 41,370,560 | 15,360 | 96,000 | 741,120 | 5,902,080 | 430.9x |

* Baseline per row is `8V = 1,034,240` B, because `hm_rdma_allgather_bytes` sends each rank's block
  to both peers even in the owner-gather path (`collectives.cpp:787-822`).
* Break-even is `k = 28,727`; above that the compact payload is larger than the full row.
* Per-rank staging for a 20-row gather falls from 10,342,400 B to 23,760 B at `k=64`.
* **Phase count is unchanged.** Only the payload shrinks, so this cannot reduce latency by itself.
* The device-to-host read of the local shard (`4*width` per row per rank) is unchanged; removing it
  would need a device-side top-k that reproduces the FP64 key exactly.

## 7. Why this is not a decode win

One solo cycle moves 11 rows = 11,376,736 B. At 25 GB/s that is about 0.45 ms of a ~150 ms cycle at
the archived 39.37 tok/s solo prose figure, i.e. at most ~0.3%, and the phase count does not change.
The 3x decode target must come from somewhere else. I am reporting a byte and memory result with an
exactness proof, not a speedup, and no hardware claim is made.

## 8. Evidence

Command, from this directory:

```
taskset -c 3 bash run.sh
```

`run.sh` verifies twelve pinned SHA-256 hashes, extracts the native text, asserts the three-line
delta, builds with `-O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, runs on core 3 and
deletes every generated artifact on exit. GCC 16.2.1. Observed output:

```
real-vocab cases=9
control mutations caught=4
exact row checks=426926 compact=769465 ineligible=172331 exception=3 cycles=118100 invalid_q=1
rejections by row: 62760 24572 2280 0 0 0 0 0  bonus=1146
```

The same binary was also built with `-fsanitize=undefined -fsanitize-undefined-trap-on-error` and
passed with identical counters.

What the checks cover:

* **426,926 exact row comparisons** of raw probability bytes, the direct-draw token and the RNG
  state, against the native full-row call. Grids: exhaustive 6-token rows over
  `{-1000,-19,-1,0}` and over `{-0.0,+0.0,-1,-19}`, temperatures `{1e-8,1,2}`, `k {1,2,3,5}`,
  `p {0,0.5,0.95,nextafter(1,0)}`, seeds `{0,13}`; signed-zero and duplicate rows at `n` in
  `{9,12,96,128,192}`; nine real-vocabulary hostile rows at `V=129280` with the true Block32 split
  `43104/43104/43072`, temperatures `{1e-5,0.7,1,2}`, `k {1,2,37,64,512,4096}`,
  `p {0,0.5,0.95,nextafter(1,0)}`.
* **118,100 full cycles** with three proposals, the verbatim verify lambda and the verbatim commit
  loop, including EOS, a token cap, dense Q, a real-vocabulary cycle at the default draft depth, a
  fallback row and an invalid proposal that must return `HM_ENGINE_E_PROTOCOL`. Rejections at rows
  0, 1 and 2 and 1,146 bonus draws were all observed.
* **Hostile cases**: 80 tied winners with a signed zero on one shard, tie groups straddling both
  shard boundaries, a flat row, a `-inf` tail, an all-`-inf` row, a row entirely on the `maxv-18`
  cut, and `NaN`/`+inf` at five positions including both shard edges.
* **Packet validation**: out-of-range offset, duplicate offset, wrong plan tag, divergent `top_k`,
  `NaN` payload, union below `k`, and an inactive row.
* **Four control mutations that must fail**: reducing the union to exactly `k` and calling the
  ordinary sampler with `n == k`; ordering signed zeros by raw bits; descending id on ties; a short
  record count. Plus two further controls: the padding guard, and a sorted-key draw order.
* A positive result worth recording: drawing from the union in ascending id order reproduces the
  native token for all 64 seeds tried, because every entry a full row adds outside the support is
  `+0.0` and cannot change an ordered sum. Drawing in sorted key order does not, and the harness
  asserts that too.

## 9. A defect the differential caught

The first run failed with `ROW MISMATCH n=128 T=1 k=4 p=0 ... first differing id=33`. The bounded
selection kept the first entries instead of the best ones: `std::push_heap` with the reversed
comparator puts the *best* element at the root, so nothing was ever evicted. The candidate now uses
the native comparator directly, which keeps the worst element at the root. This is recorded because
it is the evidence that the differential discriminates on the real code path, not only on the
synthetic controls.

## 10. Limitations

* L3 only. No device, no link, no timing. The byte table is arithmetic on the shipped constants.
* The small-vocabulary grids use a row-style split, because the engine cannot shard a vocabulary
  below 32 columns. The real-vocabulary rows use the true Block32 layout.
* The cyclic owner assignment and decision exchange are not modelled; the verbatim sequential commit
  loop is the oracle. The candidate does not touch that path.
* The candidate still materialises a full `V`-length probability vector locally. The compact draw is
  proven exact but is not what the shipped candidate does.
* No claim about real-arithmetic distributional equality, about `temp > 0` parity across routes, or
  about any existing sampled-parity question in the archived measurements.

## 11. Next evidence gate

1. Answer the demand question: what `top_k` and `top_p` does the shipped gateway actually send? If
   it is unfiltered, this work is dead and should be dropped.
2. If it is filtered with a strict `top_k`, measure the exposed time of the vocabulary phase on one
   authorized target, interleaved, at 1/2/4/8 streams, cold/warm/queued, with p50/p99 ITL and the
   slowest rolling ten seconds. Expect it to be inside noise.
3. Only then consider a device-side top-k that reproduces the FP64 key exactly; anything that
   changes the key is contract-breaking and must not be enabled silently.
4. Independent review remains required and is not performed here.

## 12. Artifacts

```
d4db2c22fa058158c4f2eedbb6b7c88086be2b4fa94e2424801eaaef9539f51f  a08_compact.hpp
86ecb926f64c65d5117050beafc0556c8baf23aaff520aa16f96d13b4dcd5d51  a08_test.cpp
ae6f9454460221d8d64bf22adf3e2268f6b4cd1ca0d7e1742d65c59eeba19d3b  run.sh
ae7dd00e10a7bc175711e9cc45d403fc7a67b4ea4f75e7deb4b2bfb975d6c75f  PLAN.md
```