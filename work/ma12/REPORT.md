# ma12 report — permanent regression test for the y16 unordered merge sequence

## Decision
**Deliver the test-only patch `y16-tests.patch`.** It closes the a138 finding 2 coverage gap on
pin `pinned/y16` (manifest `f5fa3508e4e0adf921e03919ccaebe478432db94393268a4490575993b49c1db`,
patch `0a006bcc34e71ec1e141ff96fcd4ce4c1dff4c830ac2e42324cc8a146fcb6282`, 253/253 manifest
lines verified). It touches exactly one file, `runtime/tests/test_runtime.cpp`, adds one test
function and one registration line, and adds **no** production change. Evidence level is L3 host
CPU only. No approval, merge or deployment is implied.

## Deliverable
- Patch: `y16-tests.patch`, +210 lines, one file, no deletions.
- New test: `test_dspine2_merge_unordered_sequence()`, inserted before
  `test_dspine2_early_stop_and_resolve_compact()`.
- Registration, added in `main()` directly after the existing call:

      test_dspine2_runtime_and_lossless();
      test_dspine2_merge_unordered_sequence();

- The patch applies forward and reverse, byte-exact, to scratch copies of both the base and the
  candidate tree, and the production file `runtime/src/dspine2.cpp` is not referenced.

## What it covers
Every output position of every row is compared as (id, raw score bits), so subnormals and signed
zeros are exact. Expected sequences are rebuilt from the documented contract, never from the
merge: best score first, ties by lower id, `-0.0f` and `+0.0f` in one tie class, grouped by
coarse score bucket (sign, exponent, top two mantissa bits), input order inside a group, sentinel
tail.

| Row kind | Content | What it pins |
| --- | --- | --- |
| 0 | disjoint per-rank shards, random scores | full unordered sequence, score bits, sampled consumer |
| 1 | one id twice as `+0.0f` and `-0.0f`, shuffled, cutoff inside a pair | signed-zero tie class across the cutoff |
| 2 | NaN, `+Inf`, `-Inf` and `UINT32_MAX` mixed into a wide row | exceptional row, fast path must defer and resume |
| 3 | all sentinel | empty row, sentinel fill |
| 4 | one id `0x80000001` | high-id generic fallback, multiset only |
| 5 | four distinct scores | wide boundary bucket, heavy ties, multi-digit narrowing |

| Shape (k_per_rank, k_out, rows) | Branch boundary |
| --- | --- |
| 1024, 1024, 6 | fast path, all six row kinds, resume after exceptional rows |
| 22, 64, 2 | `k_out` at the width guard, generic histogram branch |
| 22, 65, 2 | `k_out` one above the guard, fast path |
| 22, 66, 2 | `k_out == 3 * k_per_rank`, whole-row input order |
| 1025, 1024, 1 | `k_per_rank` above the 1024 cap |
| 1024, 1025, 1 | `k_out` above the 1024 cap |
| 21, 40, 1 | `n_valid <= 64` selection branch, multiset only |
| 1024, 1024, 0 | zero rows, no write |

The sampled consumer is the real `dspine2_select_token` with a fixed seed. For every row whose
order is defined, the test requires the same token, the same probability and the same positional
sparse row from the merged row and from the contract sequence, plus greedy agreement.

## Host proof
One core (7), one job, no HIP, no device, no service. The harness extracts the base and candidate
merge, `dspine2_select_token`, `build_distribution`, `sample_distribution` and `Rng`
verbatim from the pin, pastes the delivered test body verbatim, and compiles with the repo flags
(`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`). Peak RSS was
5,128 KiB. Full output is in `results.txt`.

| Implementation | New test | Existing pinned unordered checks |
| --- | --- | --- |
| base generic | pass, digest `1ec72f81b3363bb7` | pass, digest `5e850a87d14732f5` |
| candidate | pass, digest `1ec72f81b3363bb7` | pass, digest `5e850a87d14732f5` |
| candidate, fast output order reversed | **fail** | pass, digest `4d055ac832e3f879` |
| candidate, signed zero dropped when decoding | **fail** | fail |
| candidate, unmasked boundary threshold | **fail** | pass, digest `5e850a87d14732f5` |

Generic and candidate produce identical results: the new-test digest and the existing-check digest
both match exactly. The three mutants are source mutations of the extracted fast path only.

## Consumer sensitivity
`probe_consumer` rebuilds row 0 of the first shape and runs the real consumer on the merged row
and on the same row reversed:

    sampled forward=300 prob=0.0009218372813333003
    sampled reversed=86889 prob=0.0062956834763115491
    greedy forward=44086 reversed=44086

The sampled proposal changes and the greedy pick does not, which is the same asymmetry a138
reported. A set or presence check therefore cannot protect the sampled path.

## Negative results kept
1. The existing pinned unordered checks do **not** notice the reversed sequence: they still pass
   while the merged output digest changes from `5e850a87d14732f5` to `4d055ac832e3f879`.
2. They also do not notice the unmasked boundary threshold: the digest stays
   `5e850a87d14732f5`, so a `±0` tie at the cutoff is currently unprotected.
3. They do catch a lost sign of zero in the score bits, so that part of the gap was already
   covered.
4. My first oracle was wrong: it split the boundary bucket into below-threshold and equal groups
   even when the whole bucket is kept. Base failed at `k_out=65` until the contract was corrected
   to copy the whole bucket in input order.
5. My first fixture did not catch the unmasked-threshold mutant, because the cutoff landed on the
   `+0.0f` half of a pair. Making the head count even moved the cutoff onto the `-0.0f` half and
   the mutant now fails.

## Limits
- The delivered body has not been compiled inside the real `test_runtime` target, because that
  needs a HIP build, which this lane forbids. It was compiled verbatim with the same warning and
  floating-point flags in the host harness, and uses only interfaces already present in the pinned
  test file: `dspine2_merge_topk`, `dspine2_select_token`, `Engine`, `SeqState`,
  `SeqState::SparseQRow`, `Rng`, `kDspine2Pass1TopK`, `CHECK`. No new file-scope helper name
  and no internal state is used.
- The oracle restates the contract, so it could in principle agree with a wrong implementation. It
  cannot pass silently here, because the same body is run against the untouched base
  implementation, which fails if the oracle is wrong.
- The order inside the `n_valid <= 64` selection branch and inside the high-id fallback is
  unspecified by the implementation, so those rows are compared as a (id, score bit) multiset and
  no consumer assertion is made on them.
[Local workflow details omitted.]

## Reproduce
    cd work/ma12
    ./run.sh /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y16 7

## Artifacts
`PLAN.md`, `y16-tests.patch`, `new_test.inc`, `patched_test_runtime.cpp`, `harness.cpp`,
`probe_consumer.cpp`, `gen.py`, `gen_variants.py`, `make_patch.py`, `run.sh`,
`verify_patch.sh`, `funcs.inc`, `variants.inc`, `test_body.inc`, `existing_body.inc`,
`check_macro.inc`, `units.sha256`, `results.txt`, `harness`, `probe`, `SHA256SUMS`.

## Handoff
Next consumer is coordinator A. The production file `runtime/src/dspine2.cpp` is owned by a
separate engineer and is untouched. A fresh independent pair still has to review the resulting
pin under `review policy` before anything is merged or deployed.
