# ma12 plan — permanent regression test for the y16 unordered merge sequence

## Decision and scope
Close the a138 finding 2 regression gap on pin `pinned/y16` (manifest `f5fa3508…`, patch
`0a006bcc…`): the six existing merge calls in `runtime/tests/test_runtime.cpp` check an
unordered winner **set** or presence only, so a reversed fast-path sequence still passes them
while the sampled consumer sees a different proposal. I add one permanent test-only patch to
`runtime/tests/test_runtime.cpp` plus one registration line in `main()`. The production file
`runtime/src/dspine2.cpp` is owned by a separate engineer and is not touched here.

## Current path and cost
Pass-1 host merge `dspine2_merge_topk` (unordered, K=1024, rows 8..128) feeds
`dspine2_select_token` (sampled and greedy) and `dspine2_pass1_prefix_lengths`. The sampled
path builds a distribution over the merged array **positionally** and draws an index, so the
unordered sequence is a consumer-visible contract, not an internal detail. No speed claim is
made or needed here; this is a correctness lock.

## Work to remove
Nothing is removed. The gap is coverage, so the change is additive and test-only.

## Assumptions
1. The documented unordered contract is: best score first, ties by lower id, `-0.0` and
   `+0.0` in one tie class, grouped by coarse score bucket (sign, exponent, top two mantissa
   bits), input order inside each group, sentinel fill for the tail.
2. The order inside the `n_valid <= 64` nth_element branch and inside the high-id fallback is
   unspecified, so those rows are compared as a (id, score-bit) multiset, never as a sequence.
3. The test must compile and pass identically on the base tree (generic only) and on the
   candidate tree, because the candidate must not change any original result.

## Conditional opportunity and counterargument
None claimed. Counterargument to my own approach: an oracle that restates the contract could in
principle agree with a wrong implementation. It cannot silently pass here, because the host
proof runs the same test body against the untouched base implementation, so a wrong oracle
fails on base. The oracle also uses a different algorithm (value-space total order plus coarse
grouping) from the merge (packed-key histogram plus nth_element).

## Minimal disproof
Build the new test body against four implementations on the host: base generic, candidate,
candidate with the fast-path output order reversed, candidate with signed-zero handling broken
(two independent mutants). Required result: base and candidate pass with an identical output
digest; both mutants fail. Additionally run the two existing unordered checks from the pinned
test file against the same mutants and record that they still pass, which is the gap being
closed.

## Exactness
Every output position is compared as (id, raw score bits), so subnormals and signed zeros are
exact. No floating-point arithmetic is introduced into the comparison other than the oracle's
value ordering of finite inputs.

## Independent validation
The test uses only interfaces that already exist in the pinned test file
(`dspine2_merge_topk`, `dspine2_select_token`, `Engine`, `SeqState`,
`SeqState::SparseQRow`, `Rng`, `kDspine2Pass1TopK`). No new helper name is introduced at
file scope and no internal state is read. Verification is L3 host CPU only.

## Future isolated hardware protocol
None. A separately authorized HIP build of `test_runtime` on a dev machine would run the same
registration line; this lane adds no device, fabric or service work.

## Retention and fallback
If the host proof cannot make the mutants fail, the test is not delivered; the fallback is the
current pinned coverage plus the a138 report. Nothing is written outside `work/ma12`.
