# d110 PLAN: permanent tests for binary32 floor and sharded owner selection

## Scope and inputs (read-only)
- Pinned d106 candidate tree: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/d106/candidate`.
- Pinned hashes: `manifest.sha256` sha256 `20c86e92...`; `candidate.patch` sha256 `ddac646a...`.
- Production d106 patch already changes `runtime/src/collectives.cpp`, `runtime/src/runtime_internal.hpp`,
  `runtime/src/spec.cpp`, `runtime/src/forward.cpp`.
- `runtime/tests/test_runtime.cpp` (sha256 `2642743b...`) still has four calls to
  `select_sharded_owner` that ignore the new `hm_engine_status_t` return, and has no permanent test of
  `sample_target_f32_floor` or invalid-input non-mutation.

## Current full path / cost
- `select_sharded_owner` computes `total = w[0]+w[1]+w[2]`, traverses 3 ranks, clamps `rem/w[owner]`,
  then calls `sample_target_f32_floor(frac * double(local_sum[owner]))`.
- Sampling kernels compare `inc > local_target` on binary32 CDF boundaries. A round-to-nearest
  narrowing upward turns a target below a bucket boundary into the boundary itself and skips buckets.
- Production validation returns `HM_ENGINE_E_INVALID`; production callers in `spec.cpp` and
  `forward.cpp` propagate it.
- The four existing test callers in `test_runtime.cpp` discard the return status. Existing section 3
  still tests sampling equivalence with thresholds `exact_matches >= 90` / `res_matches >= 90`; these
  thresholds are not weakened.

## Work to add (test-only, additive)
- Unified `-p1` patch against `pinned/d106/candidate` touching only `runtime/tests/test_runtime.cpp`.
- Check `== HM_ENGINE_OK` at all four existing `select_sharded_owner` call sites.
- Add permanent deterministic tests covering:
  - `sample_target_f32_floor`: exact representable equality, round-up-above-half-ULP boundary
    (nearest-rounding mutant differs), 0/-0, subnormal (`FLT_TRUE_MIN`, `DBL_TRUE_MIN`), `FLT_MAX`,
    invalid inputs leaving `out` untouched.
  - `select_sharded_owner`: draft/bonus and residual equal-mass boundary `u = 0.5 - 2^-53` where
    nearest rounding skips a bucket; exact-equality boundaries; subnormal sums/weights; owner
    boundary at cumulative weight equality; rejected invalid inputs leaving `owner` and
    `local_target` untouched.
  - Known current float-accumulation divergence witnesses (draft/bonus/residual seeds and tiny-tail
    double sum): pin the correct floor target and record the divergence without asserting the
    divergent sampled token as required behavior; do not claim full sampler parity.

## Assumptions
- IEEE-754 binary32/binary64, round-to-nearest, `FLT_MANT_DIG == 24`, `DBL_MANT_DIG == 53`;
  compilation with `-fno-fast-math -ffp-contract=off`.
- Local host CPU 9, one job, 800 MiB virtual memory limit, no HIP/Cargo/network/hardware/weights.
- Exact source extraction from the fully patched scratch tree is the verification seam because a
  full `runtime_tests` build is not permitted in this role.

## Conditional end-to-end opportunity and counterargument
- Opportunity: permanent tests catch a regression from binary32 floor to nearest rounding and catch
  silent swallowing of invalid-input statuses in the test callers.
- Counterargument: host extraction tests the functions and test logic, not the HIP sampling kernels
  or production `spec.cpp`/`forward.cpp` dispatch; it does not prove end-to-end sampler parity.

## Minimal disproof / negative controls
- Mutate production floor to nearest rounding only (drop `if (double(f) > target)` correction):
  permanent test assertions must fail.
- Mutate floor correction from `>` to `>=` (equality mutant): exact-value assertions must fail.
- Mutate production validation/error propagation (e.g. return `HM_ENGINE_OK` on invalid input or
  remove error return): rejected-invalid assertions must fail.
- Mutate production caller error propagation in a scratch extracted copy: check source-level
  propagation assertions / harness mutation run fails as expected.
- If any mutant passes the permanent tests, the tests are insufficient and must be strengthened.

## Exactness contract
- For every accepted target `q`, `out` is binary32 with `double(out) <= q` and either `out == FLT_MAX`
  with `q <= FLT_MAX` or `double(nextafterf(out, +inf)) > q`; for every binary32 `c` tested,
  `(c > out) == (double(c) > q)`.
- For rejected inputs, status is exactly `HM_ENGINE_E_INVALID` and output references are bitwise
  untouched.
- On equal-mass draft/bonus/residual boundary, floor target is `nextafterf(1,0)` (or
  `nextafterf(0.5,0)` for residual), selecting token 0; exact `u=0.5` selects token 1.
- Do not require divergent output as correct; only floor/target/status invariants are required.

## Independent validation
- Apply patch to scratch copy of pinned candidate with `patch --fuzz=0 -p1`; verify exact
  reconstruction of candidate + patch.
- Extract production functions and new permanent test body verbatim from patched tree; compile and
  run with `g++` and `clang++` under `taskset -c 9`, `ulimit -v 819200`, `ulimit -f 16384`, one job.
- Record checksums, commands, and mutation outputs in REPORT.md.

## Future isolated hardware protocol
- Not performed here. Later, on an authorized dev/build machine only (never compute nodes), build
  `runtime_tests` with the pinned repository and run it against mock RDMA fixtures; compare greedy
  and sampled parity on native weights separately. No cluster/service/hardware changes.

## Retention and fallback
- Retain patch `d110.patch`, test harness, mutation results and REPORT.md under `work/d110/`.
- If patch fails exact source extraction or any required mutant survives, fix the test patch before
  reporting. No production edits, no commits, no global writes.
