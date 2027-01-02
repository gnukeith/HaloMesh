# d116 blind review plan — V03 (sharded threshold floor + validation)

Inputs verified: pinned/v03 manifest SHA 059bd18a..., patch 71cd8108..., 126 base/candidate
files all match manifest, patch reconstructs candidate byte-exact. Only read pinned/v03,
cycle instructions, skills, worktree rules. Work confined to work/d116; CPU core 4, 800 MiB,
ulimit -f 16384, no HIP build/device.

Claims to test:
1. `sample_target_f32_floor` is a true binary32 floor over [0, FLT_MAX], leaves out
   untouched on reject (NaN/Inf/neg/>FLT_MAX).
2. Strict kernel comparisons `inc > local_target`, guard `tile_end > local_target`, and
   host `rem < w[r]` are double-exact for binary32 targets/weights (same-contract).
3. Real GPU kernel (`runtime_ops.hip` 1800-1970) uses Hillis-Steele warp scan + warp/tile
   accumulate, not the serial tile sum in test_runtime.cpp 6604-6700; find witnesses where
   simulator vs real scan vs double reference disagree (minimal 4-token logits [0,-17,-17,0]).
4. Dense finite nonuniform 3-rank fixture: floor fixes RNE threshold skips (old code
   ~sum(0.5 ulp/boundary) mass) but leaves float stats/scan vs double `build_distribution`
   mismatch; quantify both, including residual path.
5. Validation/status/rank symmetry: all 3 call sites check status; invalid inputs
   rejected identically; production callers cannot trigger E_INVALID after exchange/combine
   checks; one-rank failure aborts collective step (fatal fabric state, teardown wipes rows).
6. Perf: old vs new select ns/call, floor cast/nextafter branches.
7. Tests: can candidate test block assertions fail on mutation (RNE control, scan-sim
   control)? Check witness_u are real 2^-53 grid values; candidate simulator omission.

Artifacts: candidate_fns.inc (exact sed extract lines 929-1006 candidate collectives),
base_fn.inc (base 956-978), native_diff.cpp, run.sh, out logs. No writes outside d116
(except /tmp/halomesh scratch allowed for patch reconstruct, already used/cleanup later).
