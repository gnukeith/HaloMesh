# D69 blind review plan

Scope: review `cycle/a63/` against read-only `reference-v8/kernels`; CPU core 10; no network; no edits outside `work/d69/`.

## Full path and cost being challenged
- Cold solo prefill: 409,647 tokens, aligned 8192-row steps (50 full + 47 tail), split into 4096-row lanes, distributed index enabled on three ranks.
- Existing dense index path: per owner chunk, page-table fill + v2 iu8 score/maxima launch + selector (3 launches/chunk). Dense score arena is 128 MiB; selector scratch bound is 36 MiB; page-table staging is 64 rows of 8192 words.
- Proposal: replace dense score/mask stores with emitted eight-key maxima, rank 512 blocks, replay at most 4096 scores per query, rank 512 tokens; optionally omit layer-20 block IDs on slices with no compact reader and exchange token-only frames.

## Work to remove
- No production or input edits. Remove all temporary test artifacts in this directory before reporting; retain only PLAN.md, review scripts/tests, and REPORT.md requested by the review role.

## Assumptions to verify, not accept
- Eligible calls: exactly layers 2/8/14 (and dead layer 20 extension), n >= 65,536 groups, original and replacement chunks use v2 launch (`m >= 9`), no observable block output.
- Arena cap `min(4096, floor(128 MiB / (4 * max(ceil(n/8), 4096))))` is the only new resource bound; table access can use row zero of a single slot table; 512 IDs/row fits scratch.
- Unpinned top-512 blocks by maximum then earlier block suffice for top-512 tokens; newest-block pin is not needed except for live layer-20 candidate exchange.
- Dead layer-20 slices are exactly those with no compact full-reader overlap across layers 24/28/32/36 and all YOCO endpoints.
- Frame planner/packer/validator and synchronization counts match actual `dist_index.hpp`, `collectives.cpp`, and `forward.cpp`.

## Conditional end-to-end opportunity and counterargument
- Opportunity: 8x smaller peak arena per row may allow larger chunks and fewer launches/stores; replay adds at most 4096 scores/row.
- Counterargument: launch multiplier is 4/new chunk versus 3/old chunk; small-row calls can get worse; replay introduces scattered page-table lookups, partial-block masking, and extra operand traffic; exactness depends on preserving v2 FP32 association and full error behavior.

## Minimal disproof / falsifying tests
- Own independent v2 score oracle from actual expression order (heads, K groups, half exchange, group addition) including FMA-association sensitivity notes; test dense vs unpinned block replay on exhaustive tiny ties, signed zero, partial blocks, n not divisible by 8, nonfinite losers, bad/permuted pages.
- Own counts simulator from source formulas; compare a63 counts and flag per-call launch regressions (e.g., 47-row tail at long context).
- Test alternate YOCO endpoint sets (prompt tail, prefix targets, cuts, emitting rows), head counts/dimensions where source is fixed vs variable, and realistic chunk lengths 47, 512, 1024, 2048, 4096, 8192, plus non-8-multiple lengths.

## Exactness criteria
- Same ordered 512 instance IDs (ascending absolute IDs, padded `-1`), same tie/zero/NaN/inf rejection, same sticky error propagation, same page validation and non-owner rejection, no invalid page read, no changed arithmetic order or contraction relative to dense v2.
- Frame validation and pin rules must remain exact; mismatched rank mode must fail closed.

## Independent validation
- Compile only a small host C++ check of `reference-v8/kernels/runtime/src/dist_index.hpp` (read-only include), plus Python oracle/counts tests run under `taskset -c 10`.
- No GPU, RDMA, target, commits, or production changes.

## Future isolated hardware protocol
- Prototype behind private flag only; compare baseline vs replay vs short-frame vs combined on identical prompts/seeds; require bitwise per-rank packed state, ordered IDs, error statuses, captures, logits, greedy and sampled parity; then measure cold/warm/queued TTFT, cold prefill by length, solo/concurrent decode, slowest-stream and p99, recording exposed scoring/replay/staging waits.

## Retention and fallback experiment
- Retain proposal only if source-bound oracle/counts pass and a private prototype can fall back to original dense/pinned path per call and per layer-20 slice with no protocol mismatch. Reject extension on any mismatched frame plan, lost pin on live layer 20, per-call launch regression with no expected traffic benefit, or changed ordered IDs/errors.
