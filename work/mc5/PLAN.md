# mc5 | C5 split-bank ratio-two KV | 2026-12-30 | preliminary, same contract

Inputs: V = cycle/reference-v8/kernels (read-only copy in `base/`), cycle/a108.
Work: `work/mc5` only. One writer. Core 11, one job, no HIP/Cargo, no network.

## Current full path and cost

Solo text prefill, 409,600 tokens, 50 aligned 8,192-row steps, two 4,096-row
lanes, `kv_unpack_reuse=1`, `yoco_skip=1`, `pingpong=1` (all defaults).
`do_attention_layer` (forward.cpp) picks one of three shapes per run:

* shared bank, `total_width = win_span + n_run <= kSoloKvWidth` (164,000);
* `LongKvBatch` private build into `tmp_bf16` (`attention_kv_build_batch`);
* one row at a time.

For ratio two (layers 2..19) `win_span = 4,223` and `n_run = 2,048 L` for lane
`L`, so lanes 1..78 fit the shared bank and lanes 79..100 do not. Those 22
lanes x 18 layers rebuild 64 batches x (191 window + 64x512 private picks)
= 2,109,376 expanded slots each, of which 2,097,152 are latent unpacks that a
dense bank would produce once per group. That is 830,472,192 latent unpacks
against a union of at most 22 x 18 x 204,800 = 81,100,800 distinct groups.

## Work to remove

Keep the dense build the shared-bank path already performs, and move only the
tail that does not fit in the lane bank into `tmp_bf16`:

    bank   [0, win_span)          window rows      (rebuilt every layer)
    bank   [win_span, split)      dense latent     (rebuilt at 2, 8, 14 only)
    tmp    [0, overflow)          overflow latent  (rebuilt every layer)
    split  = win_span + dense     = kSoloKvWidth
    overflow = n_run - dense

The consumer selects a base by slot (`k < kv_split`). No election, no atomics,
no overlap test, no sort, no change to key order or to any reduction.

## Assumptions

1. `e.tmp_bf16` is `e.index_scratch`; index work finishes before the build and
   nothing writes `tmp_bf16` between the build and the last attention launch.
2. The existing `reuse` predicate (`UnpackedRows::update`) already protects the
   dense latent region: pages are packed only at layers 2/8/14/20, all of which
   are index sources, and the source id is constant inside a reuse chain.
3. Each lane owns `kSoloKvWidth` bank rows and its own `tmp_bf16` copy.
4. The causal producer never emits a pick value `>= available`.

## Conditional end-to-end opportunity

Logical latent unpacks on the 22 late ratio-two lanes fall from 830,472,192 to
19,858,806 (41.82x count). Compulsory page-read bytes are unchanged; only the
repeated expansion disappears. For exposed fraction `f`, local ratio `r` and
added cost `a`, 3x needs `f(1-1/r) >= 2/3 + a`. `f` and `r` are unmeasured.

## Counterargument

The dense bank reads groups no query selects, so on fully disjoint picks the
transaction ratio collapses toward 1x and the two-base select adds work to every
key fetch. A cache large enough to hold the private scratch also defeats it.

## Minimal disproof

Compile the shipped mapping source on the host and compare the split-bank index
list and resolved KV bytes against `LongKvBatch` for identical inputs. Any
difference in a selected slot, in a sentinel, or in key order refutes it.

## Exactness

Same physical latent bytes, same scale group, same signed sentinels, same key
order, same kernel and same reduction. Only the slot number changes.

## Independent validation

[Local workflow details omitted.]

## Future isolated hardware protocol

One immutable 4,096-row ratio-two lane; compare page, index, status,
accumulator, output, continuation, logits and RNG bits before any speed claim.

## Retention and fallback experiment

Keep v8 unchanged. The original `LongKvBatch` loop stays for ratio one and for
ratio-two lanes whose overflow exceeds `tmp_bf16`; no new flag, no new
fallback path, no global switch.
