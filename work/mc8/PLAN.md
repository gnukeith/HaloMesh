# mc8 PLAN — unconventional Engram prefill: are future-chunk row IDs knowable early?

Assignment C8 (coordinator C lane). Development only. One core, one job, lock 7.
Inputs: V = reference-v8/kernels, H = reference-v8/control-plane, compare-v1/mc1.
Nothing committed, nothing deployed, no engine or control-plane source edited,
[Local workflow details omitted.]

## 1. Decision this study must settle

For a cold 409,600-token history, can the Engram row IDs of an *uncached future
chunk* be known before the previous layer or the previous chunk has run, and if
so, which stages still sit on the first-token path anyway?

The answer decides whether Engram NVMe reads can be made to lead GPU compute
instead of trailing it. That is an ordering question, not a bandwidth question,
so it is decidable from source plus an exact count replay.

## 2. Current full path and cost, read from source

Cold request -> control plane (H) -> `hm_engine_step` -> `forward.cpp`:

1. `forward.cpp:2904-2918` stage row metadata (5 async H2D copies).
2. `forward.cpp:2920-2946` host-side n-gram hash for **both** Engram layers,
   all rows of the step, all 24 columns, then keep the 8 rank-local columns.
3. `forward.cpp:2948` `e.prefetch.post(rows)` wakes one worker thread.
4. `forward.cpp:2952` `target_layers` runs the model; at model layer 1 and
   model layer 14 `apply_engram` waits per 256-row chunk
   (`forward.cpp:407`, `forward.cpp:457`).
5. Worker: `forward.cpp:294-325` gathers Engram layer 1 **to completion**, then
   Engram layer 14, sequentially, on one thread, one reader each.
6. `engram_io.cpp:1637-2034` progressive gather: per-row Tier-0 peek, Tier-1
   S3-FIFO lookup, enqueue; sort by (row,index); group by 4 KiB block; sort
   blocks by (earliest consumer chunk, block); io_uring READ_FIXED at
   queue depth; scatter; publish chunks in order; **publish Tier-1 only after
   the whole gather returns** (`engram_io.cpp:2020-2029`).

Cost structure that matters: the number of *steps* is set by the control plane,
not by Engram. Solo prefill may use up to 8192 rows/step
(`MAX_PREFILL_RING_CHUNK`); mixed prefill under decode load is capped at 512
(`HM_MIXED_PREFILL_CHUNK_MAX`). Each step pays a fixed Engram exposure before
its first 256-row chunk can run.

## 3. Work to remove

Nothing is removed from the engine. This study removes *uncertainty*:

- Prove or refute the row-ID dependency claim from source.
- Count the compulsory read set, duplicate work, in-flight bytes, late rows and
  alias failures for a legal replay of the real submission order.
- Price the one ordering change that would let reads lead the step.

## 4. Assumptions, stated before measuring

A1. Row IDs are a pure function of the compressed token id, the previous three
    compressed token ids of the same sequence, and the pad id. Source:
    `math.cpp:170-189`, `math.cpp:689-697`, and the transport twin
    `engram_io.cpp:1033-1084`. No hidden state, no activations, no position
    counter beyond the three-token history.
A2. The token map is unavailable (no model data), so a synthetic map is built
    that satisfies the source's own `distinct == compressed_vocab` check
    (`engram_io.cpp:985-999`). Row ids stay uniform over each column's prime
    range, which is what the real map produces.
A3. Token streams are synthetic. Cold histories are independent per session.
A4. The device is modelled, not measured: per-read latency L and queue depth QD.
    No NVMe, no target, no timing claim.
A5. The consumer is modelled: per-model-layer step compute S and per-chunk
    Engram node compute Gc. Both unknown here; results are reported as counts
    plus a break-even statement, never as speed.

## 5. Conditional end-to-end opportunity

If A1 holds, the whole 409,600-token read set for both Engram layers is
computable at tokenization time. Then the only reason reads trail compute is
submission order. Leading the step by a bounded row window would move the
first-chunk reads of step k+1 into step k's compute. The opportunity is
conditional on the GPU producing more compute per step than the first chunk's
read set costs, which is exactly what the replay measures as a break-even.

## 6. Counterargument to my own hypothesis

The control plane already bounds decode stalls by capping mixed prefill at 512
rows, and blocks are already ordered by earliest consumer chunk, which is close
to earliest-deadline-first. So the ordering may already be near optimal and the
exposure may be a pure device-throughput fact that no reordering can hide. The
replay must be able to say that, and the all-unique control must be able to
show the counting machinery is not manufacturing the effect.

## 7. Minimal disproof

If the replay shows that a lead window leaves late rows and first-chunk stall
unchanged at every parameter point, or if a source re-read shows a row-ID input
that depends on layer activations, the hypothesis is dead. The first is
testable here; the second is already excluded by A1's source reading, and the
replay re-derives the hash independently to check it.

## 8. Exactness

The replay recomputes row ids with the source's own constants and arithmetic
(uint64 multiply, XOR, modulo by the column prime, offset add) and the source's
own local-row mapping (`forward.cpp:2937-2939`). No floating point anywhere in
the id path, so the replay is bit-exact by construction. Counts are integers.

## 9. Independent validation

- The hash is re-implemented from the published constants and cross-checked
  against the transport's independent state machine semantics
  (`engram_io.cpp:1049-1058` blocked/pad rule) on a small token prefix.
- Block grouping and earliest-chunk ordering are re-implemented from
  `engram_io.cpp:1737-1774` and checked against a brute-force oracle.
- All-unique control: no duplicates and no shared blocks by construction, so
  compulsory reads must equal requests. If it does not, the counters are wrong.

## 10. Future isolated hardware protocol (not run here)

On an authorized node: measure 4 KiB random-read latency and IOPS at QD 16/64/128
on the dedicated Engram NVMe, and one step's GPU time at 512 and 8192 rows.
Substitute those for L, QD, S, Gc and re-run this replay unchanged. That
converts the L2 result into an L4 component result. No such run is authorized now.

## 11. Retention and fallback experiment

Retention: the replay keeps every counter and prints one line per arm, so a
later arm can be compared without rerunning earlier ones. Fallback: if the lead
window cannot be represented within the existing landing buffer, the fallback
experiment is a two-job window using the *existing* double buffer
(`runtime_internal.hpp:1189`) rather than a new allocation.

## 12. Evidence level

L1 for the dependency derivation and the exact counts. L2 for anything that
uses the device or consumer model. No L3+ claim is made.
