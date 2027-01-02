# REPORT — RC1 sharded strict-CDF threshold narrowing (reference-v8)

[Local workflow details omitted.]
reference-v8 inputs were read-only. No HIP/Cargo/network/service/config/global,
hardware, weights, logs, deployments or agents were used. Source tree unchanged.

## Core result

**Yes — RC1 is real.** `collectives.cpp::select_sharded_owner` computed the
binary64 local draw threshold `frac * double(local_sum[owner])` and narrowed it
with `float(...)` (round-to-nearest) before passing it into the three sharded
sampling paths whose kernels compare strict `>` against binary32 CDF boundaries.
Whenever RN rounded upward, the threshold exceeded the exact binary64 draw and
lost/mis-picked a float bucket boundary. `spec.cpp:132`, `forward.cpp:2532`
(bonus), and `forward.cpp:2589` (residual) all share this one host function.
The production fallback paths use binary64 CDFs + strict `<` and are not RC1.

**Minimal production correction** (`rc1.patch`, 4 files, 132 lines, no kernel
or struct-layout change):

- Add `runtime_internal.hpp` declaration and `collectives.cpp`
  `bool sample_target_f32_floor(double target, float &out)`: for finite
  `target in [0, FLT_MAX]`, returns the greatest binary32 value `<= target`
  (canonical `+0.0f` for `±0`; IEEE binary32 subnormals preserved); otherwise
  returns `false` without modifying `out`.
- `select_sharded_owner` now returns `hm_engine_status_t`: validates finite
  nonnegative weights/sums, finite `u_unit in [0,1]`, finite positive total,
  positive selected owner, and converts the threshold with
  `sample_target_f32_floor`; outputs are written only on `HM_ENGINE_OK`, else
  `HM_ENGINE_E_INVALID`. No silent clamp/default/fallback remains.
- Three production call sites propagate the status (`spec.cpp:132-135`,
  `forward.cpp:2532-2535`, `forward.cpp:2589-2593`). No RNG draw count/order,
  weights, stats, normalization, kernel, fallback condition, or buffer layout
  changed.

**Exactness (ideal and finite):** For every binary32 boundary `b` and finite
`y in [0, FLT_MAX]`, `b > floor_f32(y) <=> b > y`. Proof: if `y` is binary32
both sides are strict comparison with `y`; otherwise `floor_f32(y) < y <
next_f32(floor_f32(y))`, and no binary32 lies in `(floor_f32(y), y]`. The
helper test also checks the greatest-float invariant directly:
`double(f) <= y < double(nextafterf(f, +inf))`. This holds for subnormals,
signed zero, and `FLT_MAX`. It is a *threshold* identity only; it does not make
the kernel's binary32 CDF equal a binary64 distribution (RC2).

**Patch SHA-256:**
`3a1dbb6211c609599b73ce51e777aac9563f8563e83c4a59b82df7b5f75a7e7c  rc1.patch`

## Call-site inventory (reference-v8 -> patched)

| Path | Real call site | Uniform draw | Correction |
|---|---|---|---|
| Draft sharded | `spec.cpp:132` in `draft_sample_sharded_depth` (`spec.cpp:621`, `spec.cpp:904` callers) -> `logits_sample_shard` `spec.cpp:150` / `runtime_ops.hip:1800-1872` | `rng.uniform01()` once per seq/depth | checked status |
| Bonus sharded | `forward.cpp:2532` (`verify_sharded_unfiltered_batch`, last verify row) -> `logits_sample_shard` `forward.cpp:2707` / `runtime_ops.hip:1800-1872` | `vrng.uniform01()` once per bonus row | checked status |
| Residual sharded | `forward.cpp:2589` -> `logits_sample_residual` `forward.cpp:2620` / `runtime_ops.hip:1893-1970` | acceptance `vrng.uniform01()`; on rejection second draw stored `u_res` at `forward.cpp:2527` | checked status; GPU branch still only when finite positive total; error no longer falls into CPU path |
| Residual CPU fallback | `forward.cpp:2586` condition false -> `forward.cpp:2639-2674` | uses stored `u_res`, no extra draw | unchanged; separate double path |
| Verify dense/sparse bonus & residual fallback | `forward.cpp:3103-3200` (`sample_distribution` at 3170/3193/3198) | original draw sequence | unchanged |
| Host draft fallback / non-sharded | `spec.cpp:645-650`, `spec.cpp:927-932`; DSpark/Dfly `dspine2.cpp:363-375,410`; `forward.cpp:574` (`sample_logits`) and Gumbel path | original | unchanged, double host paths |
| Kernel no-hit fallback | `runtime_ops.hip:1861-1870`, `1960-1969` last positive/0 | none | unchanged |

`run.sh` statically audits: exactly 4 `.cpp` lines containing
`select_sharded_owner(` (1 definition + 3 calls), all 3 calls status-checked,
no `local_target = float(` left, and `uniform01()` / `sample_distribution(`
counts equal baseline vs patched in all five source files.

## Verification executed (all after last edit)

Command (from `work/d106/`):
`timeout 120 taskset -c 9 ./run.sh` (script itself sets `ulimit -v 819200`,
`ulimit -f 16384`, `taskset -c 9`, one job; exit `rc=0`, real 4.89 s).
Raw output: `test_output.txt`.

1. **Original tests unmodified**: reference-v8
   `kernels/runtime/tests/test_runtime.cpp:240-488` (`legacy_distribution` +
   `test_sampling`) extracted verbatim and run against verbatim patched
   `collectives.cpp:929-1006` and production `math.cpp` host functions
   (`build_distribution`/`sample_logits`/`sample_distribution`/`Rng`).
   `ORIGINAL_SAMPLING_TESTS_OK`. Only harness deviation: production
   `exact_exp_into` parallelizes independent exp terms (`math.cpp:418-425`);
   harness uses the identical scalar expression per `out[i]` (same deviation as
   v01, whose T0 checked serial==formula; no sum order changed).
2. **Direct production-bound C++ regression** (`rc1_regression.cpp`): includes
   generated `prod_patched.hpp` extracted verbatim by hash-pinned `run.sh`
   from patched `collectives.cpp`, `runtime_internal.hpp`, `math.cpp`, and
   mix64 bodies from patched `forward.cpp`/`spec.cpp`; kernel comparison logic
   is CPU emulation cited to `runtime_ops.hip:76-101,1717-1970`. Results:
   - T1 floor helper: exact binary32 values, subnormal gaps and midpoint
     round-up witnesses, signed zero canonicalization, `FLT_MAX` largest-sum
     witness, monotonicity, 4096 low subnormal patterns, boundary lemma over
     ~4k random boundaries × curated/random targets incl. ±inf/NaN, and
     invalid inputs (`NaN`, `±inf`, negative, `-denorm`, `>FLT_MAX`) leaving
     output untouched: OK.
   - T2 `select_sharded_owner`: valid owner/fallback (`u=1`), signed-zero
     weights/sums, inactive `w=0/local_sum>0`, subnormal `local_sum`
     midpoint witness (`target=0` vs old RN `min_sub`), `FLT_MAX` largest-sum
     witness (`u=1-2^-53`: RN=`FLT_MAX`, floor=`nextafterf(FLT_MAX,0)`),
     invalid `u/w/local_sum/`inconsistent/zero-total inputs return
     `HM_ENGINE_E_INVALID` with sentinels unchanged: OK.
   - T3 known witnesses and baseline counts reproduced exactly from v01
     baseline (`baseline_v01.txt`):
     - flat draft seed 261 (`u=0x3faf69f2c5fd40f0`, owner 0): RN target
       `0x45f7e000` -> 7932; floor target `0x45f7dfff` -> 7931; production
       dense `sample_distribution` -> 7931. 400k loop: RN mismatch 371,
       floor mismatch 0 (v01 T2: 371 / 0).
     - flat bonus seed 398 (`u=0x3fc1bc93ff358a08`, owner 0): RN `0x468bf400`
       -> 17914; floor -> 17913; dense -> 17913. 400k: RN 374, floor 0
       (v01 T3: 374 / 0).
     - residual seed 16166 (`u_res=0x3fe07effff091f41`, owner 1): RN
       `0x3e28a000` -> 63345; floor -> 63330; dense -> 63330. 400k: RN 14,
       floor 0 (v01 T4: 14 / 0).
     - non-flat lattice draft seed 8656 (`u=0x3fc3b3fff616d1d8`, owner 0): RN
       `0x449da000` -> 18915; floor -> 18900; dense -> 18900. 400k: RN 26,
       floor 0 (v01 T8: 26 / 0).
   - **RC2 negative control (unresolved)**: hostile row 256 unit logits + rest
     `-17.32868f`, production stats + production patched select; `sum_v =
     256.00256824358718` vs true double `256.00384521484375` (relative loss
     `4.98809e-06`, `local_sum[0]=256.0`). Floor target equals exact no-cast
     boundary selection, yet over 4,000,000 bonus draws floor mismatches dense
     double sampling **2568** times (old RN 2548; RN can accidentally match
     under RC2), known witness seed 28 `u=0.83983218228075895`: production
     floor emulator token 214 vs dense token 215, confirmed by production
     `sample_distribution`. Thus RC1 is fixed; sampled parity is **not**
     claimed and RC2 remains open.
   - Residual underflow fallback: `p` token `T=43210` at `-120`, `q` at
     `-1000`; production build + kernel residual weights give r_sums `[0,0,0]`
     (`total==0`) -> existing `forward.cpp:2586` CPU dense fallback picks
     token 43210. Hot-path kernel result unchanged; no new fallback path.
   - FTZ distinction: host `expf(-90) = 0x1.1d85p-130` is a nonzero binary32
     subnormal; `sample_target_f32_floor` preserves `0x1p-149`; an explicit
     FTZ model flushes subnormal weights to zero (empty boundary set, picks
     fallback token 0, while old RN target `2*min_sub` picks token 2). No host
     FTZ emulation or compensation, and no weight/sum rescaling was added;
     device FTZ behavior is unobserved here and not claimed fixed.

3. **Baseline probe** (`baseline_v01.txt`): supplied read-only
   `cycle/v01/v01_probe.cpp` compiled with g++ and run on CPU 9 under the same
   limits; it exited 124 (180 s timeout) during T11's slow per-seed dense scan
   after printing all T0-T10 results and T11 sum_v; no failure of the supplied
   probe is implied. Its known witnesses and flat/lattice/residual counts are
   the constants asserted above.

## Checksums

- `rc1.patch`:
  `3a1dbb6211c609599b73ce51e777aac9563f8563e83c4a59b82df7b5f75a7e7c`
- `rc1_regression.cpp`:
  `efd1ab1db2777957d6d8c0677a4b6d185353d94ea905bd729d2d4c5384f91b91`
- `run.sh`:
  `5a68877f52f4ebcbdf96845e75cce8548b04f446b03f51cd059ccd497773861a`
- `orig.sha256` / `patched.sha256` pin the 8 reference/patched files
  (`collectives.cpp`, `forward.cpp`, `spec.cpp`, `runtime_internal.hpp`,
  `math.cpp`, `runtime_ops.hip`, `test_runtime.cpp`, `halomesh_engine.h`);
  `run.sh` refuses to run on any hash mismatch. Patched hashes:
  `collectives.cpp ff0da9ff...`, `forward.cpp 07f95303...`,
  `spec.cpp 6555c96d...`, `runtime_internal.hpp 32ac1b95...`; `math.cpp`,
  `runtime_ops.hip`, `test_runtime.cpp`, `halomesh_engine.h` unchanged.

## Cost, bytes, assumptions, limitations

- **Cost/bytes:** host adds one bounds/finite check loop + one float narrowing
  (+ at most one `nextafterf` when RN rounds up) per sharded sampled row, on
  the same existing stack/parameter buffers. Struct sizes/ABI, kernel code,
  launch count, sync rounds, RDMA bytes, extra speculation, allocation/lifetime
  unchanged. No device hot-path work added. Cannot improve decode/prefill
  speed; no 3x/i.e. performance claim is made or measurable under this
  correctness-only assignment. Greedy path (`spec_greedy`) bypasses this code.
  No hardware timing or model quality claim.
- **Assumptions:** host IEEE binary64/binary32, host `expf`/`nextafterf`
  (g++ 16.2.1 `-fno-fast-math -ffp-contract=off`), default RN; kernel CPU
  emulation follows `runtime_ops.hip` line order but is not compiled HIP.
- **Rescales:** none added; weights, stats sums, normalizations (`inv_z_p`,
  `inv_z_q`, `sum_v`) and `local_sum` untouched. Existing RC2 reduction loss
  still propagates through those rescales and through residual/verify host
  probabilities.
- **Fallback:** existing CPU/GPU-total-zero fallback remains; correction never
  silently routes invalid RC1 input to fallback (returns
  `HM_ENGINE_E_INVALID` and callers propagate). Host fallback double paths use
  `sample_distribution`, unaffected by RC1.
- **Blockers/limits:** no HIP build/device run allowed, so device FTZ and exact
  device kernel behavior are unmeasured; RC2 (FP32 stats reduction/prefix
  order) and any other sampled-parity gaps remain unresolved; independent
[Local workflow details omitted.]
  requested by me. No merge/approval/deploy performed. Future isolated
  hardware protocol is in `PLAN.md` (build on assigned dev machine only,
  compare host IEEE binary32 CDF vs device tokens, inspect FTZ separately,
  keep RC2/fallback distinct).

## Artifacts (relative to this worktree)

`work/d106/PLAN.md`, `REPORT.md`, `rc1.patch`, `rc1_regression.cpp`, `run.sh`,
`orig.sha256`, `patched.sha256`, `test_output.txt`, `baseline_v01.txt`.
Generated binaries/temp dirs removed; `run.sh` recreates and deletes its own
temporary directory on each run.
