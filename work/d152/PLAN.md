# D11 plan: exact reuse of active-index schedules

Scope: development CPU only, core 10, one writer, `work/d152` only. No hardware, network,
services, checkout edits, commits, or delegation. Synthetic inputs only.

## Decision

Does a per-user cache of the active-index schedule (effective masks, per-neuron active-group
lists, counts, balanced pair order), updated from live activations every call without caching
live values, preserve native MXFP4 W2 greedy/sampled bits and beat (a) materializing the list
per call, (b) 32/64/128-bit blocked mask reads, and (c) 32/64/128-element blocked weight reads,
after charging scan, lookups, partial updates, eviction/invalidation, cancellation and storage?

## Original path and cost

Native Mistral ML5 routed W2 (TP3 shard: `N=1536`, `K=2400`, `G=75` MXFP4 32-element blocks,
top_k=10, non-gated clamped-ReLU^2). Public references: `official-mlp.txt`,
`official-moe.txt`, `official-mxfp4_routed_experts.txt`, `params.json`; implementation contract:
`neurons/src/relu2_w2_v4/relu2_w2_v4_spec.hpp` and `w1_relu2_fused_v3_spec.hpp`.

Per call and compact route entry `z` (expert, active token rows `C`):

1. Scan `C*K` live FP32 activations, apply static non-finite `force_masks[g]`, and compute the
   global `unsafe_mask` from inputs with exponent field 0/255 or `< safe_min_exp[g*32+j]`.
   `effective_mask[g] = active_word | force_mask[g]`, then all `effective_mask[g]` are ORed
   with `unsafe_mask` (v4 signed-zero/exception guard).
2. Materialize `counts[32]`, ascending `glists[32*G]`, and stable snake-balanced `order[16]`.
3. W2 consumer: per output tile of 128 rows and per neuron, iterate active groups ascending
   with strict FP32 FMA, then reduce 32 neuron chains in fixed step-16/8/4/2/1 tree order.
   Only active (group, neuron) terms are read and computed.

The v4 builder is one entry-scaled scan + list materialization per call. W2 reads/computes are
`N/128` tile repeats of the same schedule, so schedule-build work is tiny relative to W2 work.

## Hypothesis vs rival

H1 (D11): a per-user, per-(layer, expert, metadata-epoch) cache can reuse the schedule. Because
magnitudes may change while zero positions stay fixed, the effective mask (including unsafe
escalation) must be recomputed from live values every call; only derived indices are cached.
Key-matched full masks reuse all lists; partial mask changes reuse unchanged neuron lists
(partial repeat groups), rebuild changed neuron lists in a staging buffer, recompute pair
order, and atomically commit. Lookup is a bounded direct-mapped per-user table. Invalidation
uses epoch/user clear; cancellation discards staging and never exposes a partial entry.

Rivals:
- R0: materialize masks, glists, counts, order every call; no cache state.
- R1: 32/64/128-bit blocked reads of the group-major effective mask; no glist materialization;
  extract active groups in ascending order per neuron.
- R2: 32/64/128-element blocked weight reads (1/2/4 MXFP4 groups); if any bit in a group block
  is active, read/compute all 32 neurons in the block; skip only wholly inactive blocks.
- R3 (fallback if H1 falsified): emit `active|force|unsafe` group-major masks inside the fused
  W1+clamped-ReLU^2 producer (wave ballot over the 32 output neurons), then consume with
  blocked mask reads. No separate W2 scan, no live-value cache, no cross-call state.

H1 conditions for a complete-work win: schedule-stage savings must exceed lookup, delta,
staging/commit, and cache-footprint costs on every relevant workload, and W2 consumer cost must
not grow. Cold, all-masks-change, cancellation and invalidation are charged, not omitted.

Counterargument: every call still requires a full live activation scan because unsafe
escalation depends on exponents, and W2 active-weight work is orders of magnitude larger than
schedule construction. Real cross-call mask repeats may be rare; privacy forbids cross-user
sharing; direct-mapped key lookup cannot help when masks change.

## Falsifiable conditions

- Exactness: bitwise output and error-flag mismatch against canonical dense W2, or any
  order/glists/order permutation mismatch, or stale reuse across magnitude/unsafe changes,
  invalidation, cancellation, or cross-user access falsifies any use of that schedule.
- Minimal disproof of naive reuse: a constant-zero-pattern, changed-magnitude witness where a
  zero-mask-only cache produces `-0` vs canonical `+0` (signed-zero guard).
- Performance: H1 is rejected if complete matched entry-call work is slower than R0 or R1/R2
  on cold/all-masks-change/partial-repeat workloads, or if its best-case schedule-only saving
  cannot move end-to-end W2 work materially. For a schedule-phase fraction `f` reduced at
  speed `s` with added cost `h`, total speedup is `1/(1-f+f/s+h)`; 3x requires `f>=2/3` even at
  `s=inf,h=0`. W2 omission itself has a 2x byte ceiling on this model, so schedule reuse cannot
  reach 3x; it can only be a small incremental constant.

## Exactness and validation

- Standalone C++20 host prototype with synthetic weights/activations only. Independent
  canonical dense reference computes all `g` and `j` in ascending order with strict noncontract
  FP32 FMA, v4 E2M1/UE8M0 decode (including scale 0/253/254/255 and canonicalized nibble 8),
  fixed tree reduction, and error flags.
- Tests: v4 builder glue fixture, exhaustive small-shape fuzz over C=1..4 and G=1..5, signed
  zero witness, constant masks with changed magnitudes (safe hit and unsafe escalation miss),
  partial repeat groups, all masks change, cold misses, lookups/collisions, invalidation,
  cancellation at each stage, per-user privacy, naive zero-mask cache negative control,
  non-staged in-place cancellation negative control, reversed-order negative control.
- Timing: full realistic `N=1536,K=2400,G=75,U=10` synthetic shape on one host CPU core,
  warmup + repeated matched calls, median and spread; schedule stage isolated and complete
  consumer work. Report L3 host timings only; no hardware speed claim. Charge persistent cache
  bytes, staging bytes, invalidation scrub, cold setup, canceled work, and proposed-producer
  metadata/classification/ballot cost.

## Assumptions and limits

- Native MXFP4 routed W2 only; shared/dense BF16 and non-TP3 G differ and are not measured.
- TP3 rank W2 width `G=75`; full `G=224` has the same scaling and only changes schedule size.
- Host FP32 IEEE semantics (`-ffp-contract=off -fno-fast-math`); RDNA MODE.FP_DENORM hardware
  behavior not measured. v4 signed-zero/unsafe escalation contract is applied; a hardware test
  must cover all denorm modes.
- Read-only supplied pin mismatch: `neurons/prior/w2_skip_model.cpp` observed SHA-256
  `d53bfeed09636bb306295e560409c317445a6b6c30e530bf4391e2daa2dfec8d`, not assignment pin
  `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`; manifest agrees with
  observed hash. It is not executed; only the read-only contract was inspected.

## Future isolated hardware protocol and retention

Development GPU host only (never compute nodes): synthetic packed experts, parity gate across
all four denorm modes, cold-cache AB/BA interleaved runs of builder and consumer, host-side
timed complete work with cache hit/miss/cancel workloads, and blocked-read variants. Retain only
if bit-exact and net positive on complete work with all overheads; otherwise use R3 (producer
fused masks + blocked reads) or R0 (per-call materialized list), with reference dense path as
fallback. Stop before deployment; independent review required separately.
