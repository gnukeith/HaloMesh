# A62 | Deferred sampling under changing batch schedules

Deferred sampling matched ordinary execution on all 288 comparisons and 21
fallback controls. Immediate blocks matched the delivered sequences in 79/288
and the ordered callback positions in 0/288. These are finite CPU results.
No engine change, measured speedup or approval follows.

Run from the worktree root with the absolute supplied review directory in REVIEW.

```sh
taskset -c 3 bash work/a62-deferred/run.sh "$REVIEW"
```

GCC 16.2.1, C++20. The runner extracts the original host sample_row, mix64
and filtered_rng from reference-v8 kernels/runtime/src/forward.cpp:496-506,
550-579 and links math.cpp:191-336. Every reached target uses full-width
sample_row, including greedy. A61 coupling.cpp:32-77,230-272 supplies synthetic
prefix-sensitive logits, compact draft draws and CPU substitutes for rank
operations. There are 12 active entries across three ranks, finite padding
and one forced EOS fixture. The draft uses the same synthetic family plus
the stated perturbation. Zero perturbation is an optimistic control.
D52's residual verifier is outside this ordinary-draw comparison.

## Observations

Each perturbation reuses 96 ordinary references, 1,152 draws, including
192 prefill draws. Seeds 0 through 7, three sampling modes and four
scenarios are specified in PREREG.md. Each comparison reruns the policy
independently. Step, slot, stream and cumulative index define callback order.
The full event also checks token, flags and sink result. State includes
processed inputs, pending output, history, keys, delivery and terminal
status after each batch. The first four result columns count matching runs. The last two count tokens.

| Immediate perturbation | Delivered | Engine tokens | Keys | Order / full event / state | Excess after cancel request | Suppressed after rejection |
|---|---:|---:|---:|---:|---:|---:|
| 0 | 24 | 16 | 0 | 0 / 0 / 0 | 72 | 48 |
| 0.5 | 24 | 16 | 0 | 0 / 0 / 0 | 44 | 37 |
| 2 | 31 | 23 | 7 | 0 / 0 / 0 | 23 | 14 |

Immediate delivery matched 72/96 greedy, 0/96 unfiltered and 7/96 filtered
runs. Even seven matching per-stream key histories did not recover callback
order. In the rejection scenario 25/72 delivered sequences matched and only
1/72 engine histories matched. A closed sink rejects one delivery, then
suppresses later deliveries in that batch while the engine advances. This
models control-plane/src/ffi.rs:1802-1826,1840-1861,3822-3827 and
forward.cpp:2732-2754. Fatal protocol errors are outside the test.

| Method, perturbation | Groups | Target rows | Draws | Unused rows | Draft draws | Hits | Hits with shifted step |
|---|---:|---:|---:|---:|---:|---:|---:|
| Ordinary | 1152 | 1152 | 1152 | 0 | 0 | 0 | 0 |
| Immediate, 0 | 504 | 1320 | 1272 | 48 | 816 | 0 | n/a |
| Immediate, 0.5 | 665 | 1744 | 1233 | 511 | 1079 | 0 | n/a |
| Immediate, 2 | 771 | 2093 | 1189 | 904 | 1322 | 0 | n/a |
| Deferred, 0 | 519 | 1359 | 1152 | 207 | 840 | 633 | 160 |
| Deferred, 0.5 | 675 | 1790 | 1152 | 638 | 1115 | 477 | 112 |
| Deferred, 2 | 788 | 2132 | 1152 | 980 | 1344 | 364 | 81 |

A group is one stream's construction of 1 to 4 target rows. Each row was
built serially. Deferred avoided 1,474 fresh groups over the three sweeps.
It saved zero target rows or draws and wasted 1,825 rows. The test additionally
recomputed one fresh row per hit to compare every byte, excluded from those
algorithm counts. No GPU launches, weight reads or time savings are inferred.
Each FP32 row is 517,120 bytes. Peak live row payload was 3,619,840 bytes
deferred (seven rows during refill), 2,068,480 immediate and 517,120 ordinary.
This excludes verification, sampler scratch, prefix copies, KV and allocator costs.

## Conditions and limits

A arrives first. B becomes eligible after A's first decode. Cancellation is
polled between batches before admitting B, and consumes a step. A pending
cancellation can therefore be observed late by an immediate block. Otherwise
both streams can be active. Previous delivered outputs and the current step
control order and batch width. The ordinary sweep had 103 dual and 135
single selections while both were eligible. This is a synthetic policy using
the successful-batch clock and polling distinction in ffi.rs:2723,3270-3299,
3889-3895,4681-4694. It does not execute Rust or simulate service time.

A shifted predicted step alone leaves a raw causal row valid here. Always
sample using the current step and ordinary sampler. The first mismatch commits
the actual output and discards its suffix. Every other unconsumed entry is
private and discarded on stop, retirement or invalidation. A's first reusable
entry was separately evicted or altered in position, prefix, state generation,
sampler mode, target/draft role or width for each mode at seed zero. All 3
evictions and 18 invalid entries forced one ordinary step, with 84 discarded
rows across these controls. An initial eviction test incorrectly refilled a
block. A new assertion caught this and the corrected run passed. Mutations
retaining the last tentative prefix or drawing on the predicted step failed.

Inductively, equal visible history gives the same deterministic schedule here.
Equal row bytes, sampler, authoritative key and processed state then give
the same next event. Only the reached input prefix becomes processed. The
last output stays pending. This premise requires trusted row provenance,
identical projection bits and errors, matching stream generation, model,
layout, rank mapping, sampler settings and state. Metadata alone cannot
detect payload corruption. The test never establishes device
equivalence, rank failure handling, real KV/window/page/Engram rollback
(forward.cpp:3240-3305), concurrent arrivals, TTFT, prefill or decode speed.

Clang 23.1.8 with address and undefined-behavior sanitizers repeated the
same counts. GCC lacked its sanitizer runtime. Scan findings were confined
to the private temporary build cleanup, the declared seed sweep, matching
A61 compiler flags, aggregate reporting and the requested experiment file.
