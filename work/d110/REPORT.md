# d110 REPORT: permanent tests for binary32 floor and sharded owner selection

## Result

Delivered a minimal additive unified `-p1` test-only patch `d110.patch` against the pinned d106
candidate tree. It changes only `runtime/tests/test_runtime.cpp`:

- All four existing `select_sharded_owner` callers now assert `== HM_ENGINE_OK`.
- A new section 6 covers production `sample_target_f32_floor` and `select_sharded_owner`:
  - direct binary32 floor examples and an exponent grid across all 255 exponents including
    subnormals, exact equality, round-up-above-midpoint zones, and invalid targets leaving `out`
    bitwise untouched;
  - owner selection equality at cumulative rank boundaries, `u = 0, -0, 1`, `FLT_MAX`, subnormal
    weights/local sums, and rejected invalid inputs leaving `owner`/`local_target` untouched;
  - equal-mass draft/bonus and residual boundary `u = 0.5 - 2^-53` (floor keeps token 0, nearest
    rounding skips it; exact `u = 0.5` advances to token 1);
  - known current full-vocabulary draft/bonus/residual float-accumulation divergence witnesses on
    `pl[0]=0, pl[1]=-17, ql[2]=0`: pins floor target `0x3f7fffff` and double reference `1`, and
    asserts `token < 2 && token != reference` without asserting the divergent token as required.
- No production file, existing score threshold, or sampler parity claim was changed.

## Verification

Command (run from `work/d110`):

```bash
./run.sh
```

Observed output summary (g++ 16.2.1 and clang 23.1.8, CPU 9, `ulimit -v 819200`, one job):

- Pinned inputs verified: `manifest.sha256` OK, `candidate.patch` OK, 253 files OK.
- Exact reconstruction: `base + candidate.patch + d110.patch == candidate + d110.patch`;
  only `runtime/tests/test_runtime.cpp` differs from pinned candidate.
- Exact source extraction from the fully patched tree compiled and passed under both compilers:
  `d110 permanent tests passed`.
- Mutations generated from extracted `prod.inc`; all killed:
  - `nearest` (drop `if (double(f) > target) f = std::nextafterf(f, 0.0f);`): first failure
    `tests.inc:21: CHECK failed: sample_target_f32_floor(std::nextafter(double(flt_max), 0.0), out) && fbits(out) == 0x7f7ffffeu`
  - `equality` (`>` -> `>=`): first failure
    `tests.inc:17: CHECK failed: sample_target_f32_floor(1.0, out) && fbits(out) == 0x3f800000u`
  - `errorprop` (all seven `return HM_ENGINE_E_INVALID;` in `select_sharded_owner` replaced by
    `return HM_ENGINE_OK;`): first failure
    `tests.inc:175: CHECK failed: rejected(good_w, good_ls, std::numeric_limits<double>::quiet_NaN())`
  - `okprop` (final `return HM_ENGINE_OK;` replaced by `return HM_ENGINE_E_INVALID;`): first failure
    `tests.inc:71: CHECK failed: select_sharded_owner(w, ls, 0.0, owner, target) == HM_ENGINE_OK && owner == 0 && fbits(target) == 0u`

## Checksums (sha256)

Pinned inputs:
- `manifest.sha256`: `20c86e92bcc395f8022662d3a51c4ee59466aec37f76a78cbc1d7a4f72686374`
- `candidate.patch`: `ddac646acdd2629d3966878ba22fe3bc4c626b9bd6ebea0c8d33ca852a62d748`
- candidate `runtime/tests/test_runtime.cpp`:
  `2642743b670dfabec3d2eb5c31335dc8701f1b3bdd1d4fae0be4a5c749eb0cfa`
- candidate `runtime/src/collectives.cpp`:
  `ff0da9ff4b21b7e2d8d6be610ff002be17f5c16b026097baa03712e1e6946182`

Patched tree `runtime/tests/test_runtime.cpp`:
`30fbb3751c8387132cb511b94abbbefe487543f22496fcfda4c5d6627c6f11dd`

Artifacts in `work/d110/`:
- `d110.patch`: `3f4c95548318da2d37c88f47fc18707d82e40cbb8815e3c4d744b154ed947906`
- `run.sh`: `9263c571e2dc0ac00c1bc200cf1eadff89f9f1458238fce0cd0970eb45403313`
- `extract.py`: `0bdefaaf38f94298a23d49a72562a943c2c02a6417789c8130ed2c7eb3f8d774`
- `check.cpp`: `5f2e024893c38c20ad514f160c4a5c7e54037662ee5406bb2cf6f56fc4718b46`
- `PLAN.md`: `b44a8f6aee6b9d852f5b6f65ccf6fc094fc7aea9642c3d0122b7e40342f69846`

Extracted snippets verified by `run.sh`:
- `prod.inc` `5480886401251f891383945726a36fa4733650b3e471fd94a82b19f841fe5651`
- `tests.inc` `7b1d29821563f5e8c7d585f32e4722ee26c585ef2f00b6a8ba1d03835b6f7be2`

## Assumptions and floating-point behavior

- IEEE-754 binary32 (`FLT_MANT_DIG == 24`) and binary64 (`DBL_MANT_DIG == 53`),
  round-to-nearest-even host FP; tests use `-fno-fast-math -ffp-contract=off`.
- `sample_target_f32_floor` contract: for target in `[0, FLT_MAX]`, return the greatest binary32
  `<= target`; for `target == 0` including `-0.0`, return `+0.0f`; otherwise reject and do not write
  `out`. Tests verify `out <= target`, successor `> target` (unless `out == FLT_MAX`), and identical
  strict comparison results for neighboring binary32 candidates.
- `select_sharded_owner` validation contract: reject non-finite/out-of-range `u_unit`,
  non-finite/negative `w`, non-finite/negative `local_sum`, `w > 0` with `local_sum <= 0`, and
  non-positive/non-finite total with `HM_ENGINE_E_INVALID` without writing `owner`/`local_target`.
- Accumulation witness fixture `pl[kVocab]` uses `-1000.f` filler; double `exp(-1000.0)` underflows
  to 0 for the combine weight on ranks 1/2, leaving `g.sum_v == 1.0`. Float stats sum
  `1 + exp(-17)` collapses to `1.0f` in the existing simulation reduction. The pinned witnesses are
  current behavior, not a claim of full sampler parity.

## Negative findings / remaining risk

1. Full `runtime_tests` target was not built or run (HIP/Cargo prohibited in this role). The new
   section and the four modified call sites were extracted from the fully patched tree and compiled
   in a host harness; integration into the complete `test_runtime.cpp` translation unit is not
   directly compiled here.
2. The four existing callers' `HM_ENGINE_OK` checks are verified by exact extraction/text matching,
   not by executing section 3's full simulation loops here.
3. Production caller propagation in `runtime/src/spec.cpp` and `runtime/src/forward.cpp` was checked
   by exact text extraction in `extract.py` (three call sites retain `if (st != HM_ENGINE_OK) return st;`),
   but those HIP-facing paths were not compiled or executed. The runtime mutation `errorprop` covers
   `select_sharded_owner`'s own error-status return, not caller dispatch.
4. The accumulation divergence witnesses intentionally pin the current divergence relationship
   (`token != reference` for the three known `u` draws). If float accumulation or the reference
   implementation is later fixed, those assertions will fail and must be updated deliberately; the
   test never asserts the divergent token as required parity.
5. `extract.py` anchors on exact source snippets/lines of pinned d106; a future change to the
   `sim_*` helper block or to production text will require updating extraction anchors.
6. No hardware, network, weights, private content, HIP/Cargo, commits, global edits, or agents were
   used. No production code changed.

## Non-applicable frontier fields

Bytes, launch/synchronization rounds, overhead, extrapolation, lifetime, fallback, and hardware
protocol are unchanged/not applicable: this is a test-only patch. The permanent test block adds only
bounded host CPU FP checks (~2040 floor boundary probes per run plus three witness samples) and two
`kVocab` float vectors (~1.04 MiB total) in the witness block. Future end-to-end validation, if
authorized, is a full prebuilt dev-machine `runtime_tests` run (never on compute nodes); no 3x
performance claim is made.
