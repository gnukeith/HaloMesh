# d109 review plan — local CDF threshold floor

## Inputs and hashes
- Source: pinned d106 candidate (base + candidate.patch). Manifest verified with `sha256sum -c`.
- Candidate patch `ddac646...`; manifest `20c86e9...`.
- Scope: `select_sharded_owner` floor narrowing, status propagation, validation, all 3 production callers (spec draft, verify bonus, verify residual).

## Mechanism / invariant
- Kernel hit test is `w>0 && binary32 inc > local_target`.
- For real q = frac*local_sum in [0,FLT_MAX], binary32 floor F(q) gives:
  for every binary32 c: `c > q  <=>  c > F(q)` (adjacent floats, exact when q=f32).
- Old round-to-nearest can map q to ceil(q), dropping the bucket where inc==ceil(q). Floor keeps it.

## Witnesses / checks
1. Direct API table: exact f32, halfway +/-, subnormal, 0/-0, FLT_MAX/predecessor, +inf/NaN/negative, u endpoints/out-of-range, invalid weights/sums/overflow/zero total, outputs untouched on failure.
2. Source-level exhaustive-ish grid: sample q values around floats (ulp offsets), verify floor formula vs bit-adjacent oracle across exponents incl subnormal and FLT_MAX.
3. Host mirror of k_logits_sample_shard (256 tile, warp scan, running) + residual kernel driven by exact extracted candidate/base `select_sharded_owner` and `sample_target_f32_floor`. Compare old vs new on boundary-constructed logits; measure random stress lost-bucket rate, fallback, and compare to exact double q oracle (`inc > q`).
4. Mutants: round-to-nearest, ceil, trunc (toward zero), floor+1ulp, no-validation, swapped owner order; verify controls fail.
5. Caller/RNG/isolation audit: seed/draw counts unchanged, owner/status same on all ranks, sparse path untouched, error returns before device use.
6. Hot-path cost microbenchmark (`select` new vs base, ~millions iterations; floor/nextafter branch cost).
7. End-to-end parity limitation: measured mismatch due stats-vs-sample sum order and double reference probabilities, separate from pointwise threshold exactness.
8. Compile exact extracted bodies with release flags (`-O3 -DNDEBUG -Wall -Wextra -Werror -std=c++20 -fno-fast-math -ffp-contract=off`) under taskset 9, 1 job, 800 MiB, ulimit.

## Deliverables
- `REPORT.md`, `witness.cpp`, extraction scripts/checksums, run logs.
