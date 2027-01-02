# Stage 4 Independent Pre-Deploy Review — `spellbreak-a30b` (Reviewer B)

- **Verdict: `APPROVE`**
- Date: 2026-12-30
- Scope: `spellbreak-a30b` delta on top of approved `spellbreak-a30` (base `fb57e40b`)
- Containment: read-only artifacts, CPU 6 pinned (`taskset -c 6`), zero tracked edits, scratch under `/tmp` removed on exit.

## 1. Artifact Pins (start == end)

| Artifact | Mode | Bytes | SHA-256 (start == end) |
|---|---:|---:|---|
| `spellbreak_a30b_delta_vs_a30.patch` | 644 | 11,172 | `7600bc3c32303a6303253e33fe18d13e7e184fd40e0d9f9809680b614e50395c` |
| `spellbreak_a30b_overlay_vs_fb57e40b.patch` | 644 | 63,464 | `c01e67ad25c4949e754dba20942b20fa47b80afbfbfc3f9e108ce229ec330a6a` |
| `build-runtime/libhalomesh_runtime.so` | **0555** | 12,456,384 | `dbbd4ad842175d0d62ad0e5b9219c6991a4c390147f5dd9734feaef4184ab6bb` |
| `build-kernels/libhalomesh_kernels.so` | **0555** | 10,701,048 | `c007e58042856d3df97349c59cfd16d836d82644d2afa1440c0afbf8c5ad3da5` |
| `test_spellbreak_a30b_host.cpp` | 644 | 13,690 | `04531f00dddf3926a26230cedfb9154f96d63c653f147c1e8aa6392c935e5485` |

Both `.so` files are `0555`; patches/test are `0644` (matches the lab listing). `libhalomesh_kernels.so` is byte-identical (`cmp`) to `spellbreak-a30`'s pinned kernels `.so` (`c007e580…`).

### Provenance / tree identity (verified independently in `/tmp` scratch)

- `fb57e40b` tree = `ef445c964e536d1dc0f74ee2c003d8d855071e31`; `git archive fb57e40b` + `spellbreak_a30b_overlay_vs_fb57e40b.patch` (`git apply -C3 --whitespace=error`) produces a tree **byte-identical** to `spellbreak-a30b-cross/src/` (excluding `.git`, `build`, `target`; `diff -rq` exit 0).
- `fb57e40b` + `spellbreak_tier0_vs_fb57e40b.patch` == `spellbreak-a30-cross/src/` (`diff -rq` exit 0).
- `spellbreak-a30-cross/src/` + `delta` == `spellbreak-a30b-cross/src/` (`diff -rq` exit 0); reverse `delta` on a30b == a30 (`diff -rq` exit 0).
- Delta stats: 5 files, `+30 / -79` = **-49 net LOC** (`engine.cpp` 2/8, `forward.cpp` 1/9, `runtime_internal.hpp` 8/41, `spec.cpp` 2/5, `test_runtime.cpp` 17/16).
- **Zero drift vs `spellbreak-a30`** in `control-plane/` (excl. `target`), `kernels/hip/`, `kernels/include/`, `kernels/transport/` (all `diff -rq` clean).
- `src/.git` in a30b-cross is an empty stub repo (no commits); provenance verified via archive+apply above, not via its HEAD.
- `nm -D --defined-only` runtime exports **identical** (20 `hm_engine_*` symbols) between a30 and a30b; undefined dynamic symbol sets also identical.

## 2. `sharded_softmax_prob` parity vs GPU kernels

- GPU `k_logits_softmax_stats` / `k_logits_verify_stats` (`runtime_ops.hip:1652,1693`): `v = x * inv_t` in **float32**, `m = block_max(v)`, `sum += expf(row[c]*inv_t - m)`, `out_max=m`, `out_sum=block_sum(sum)`; bad on `isnan(v) || (isinf(v) && v>0)`; `m` computed from the same float32 multiply. Both compiled `-fno-fast-math -ffp-contract=off` (`kernels/runtime/CMakeLists.txt:64-65`).
- Host helper (`runtime_internal.hpp:1299-1304`):
  - fails closed to `0.0` on `!isfinite(logit)`, `!isfinite(max_v)`, `!(sum_v > 0.0)` (catches `<=0` and NaN), and overflowed `scaled` (`!isfinite(logit * inv_t)`);
  - `const float scaled = logit * inv_t;` then `exp(double(scaled) - double(max_v)) / sum_v`.
- Monotonicity proof: `max_v == global_max == max_c(float(row[c]*inv_t))` across ranks (`combine_sharded_softmax_stats`, `collectives.cpp:638`), so `scaled <= max_v` → exponent `<= 0` → `exp <= 1.0`. Argmax rank contributes `expf(0)=1.0f`, so `local_sum >= 1.0f`, `sum_v >= 1.0` (`w_r = local_sum_r * exp(max_r - global_max)`, argmax rank weight = `local_sum_r` exactly), hence `q_d <= 1.0`. Sharp peaks now yield exact `1.0`.
- Call sites:
  - `spec.cpp:170-173` (`draft_sample_sharded_depth`): `out_logits[k]` raw float logit from `k_logits_sample_shard`, `inv_t[k]` same float passed in `SoftmaxStatsParams`, `globals[k].max_v/sum_v` from `exchange_softmax_stats`. Fail-closed `if (!(qd > 0.0 && qd <= 1.0)) return HM_ENGINE_E_PROTOCOL;` **intact**.
  - `forward.cpp:1968-1969` (`verify_sharded_unfiltered_batch`): `ps.draft_logit` = raw row logit from `k_logits_verify_stats` owner shard, `qr.inv_t_p` same float passed in `h_sp`, `ps.max_v/sum_v` from `exchange_softmax_stats`. `dq.q_d`/`dq.sum_q` protocol guard intact at `1961-1963`.
- Other `std::exp` host softmax paths (`math.cpp:240,379,421`, `build_distribution`/`exact_exp_into`) compute `maxv` and scaling in `double` over the full row, so `<=1` inherently; not fed float32 sharded `max_v`. No remaining double-promoted sharded softmax scaling.

### Defect #2 cleanup & DFly2 preservation

- Zero references to `SuffixStats`, `suffix_stats`, `verify_drafts` anywhere in `a30b-cross/src/` (code + tests); `test_runtime.cpp` `test_suffix_backoff` section 5 updated to `available_drafts() == 16u` + `draft_cap(8,true) == 0u`, sections 1-4/6 unchanged. Remaining `trim` hits are unrelated `runtime_internal.hpp:1569` slice math.
- `batch_draft_counts` / `step_plan_build` use `s->available_drafts()` (engine.cpp:1176,1320); `draft_cap` A19 backoff/EMA untouched.
- DFly2 preserved: `kDflyRows = 6` (`runtime_internal.hpp:64`, `static_assert(kDflyRows == 6 …)` line 638), `shortlist = 4096` (`runtime_internal.hpp:1214`), `HALOMESH_DFLY_SHORTLIST_K` env parse (`engine.cpp:730`), `shortlist` plumbed to snapshot/ops. None touched by delta.

## 3. ISA audit, binary hygiene, cross build

- Fresh `audit_isa.py -v gfx1151` on a `/tmp` copy of `libhalomesh_runtime.so` (ROCm LLVM `/usr/lib64/rocm/llvm/bin`, `taskset -c 6`): exit 0
  - `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 912, 'images': 7, 'wmma': 2104, 'bpermute': 4371, 'bfi': 2069}`
  - 912-kernel verbose body is **identical** to pinned `runtime-isa.log` (`diff` clean).
- `ldd` runtime: `libamdhip64.so.7`, `libibverbs.so.1`, `libcrypto.so.4`, `libstdc++`, `libm`, `libgcc_s`, `libc` (+ HSA/DRM transitive) — expected set, no stray deps. Kernels `.so`: `libamdhip64` + stdlib only.
- `strings` PII/path scan on both `.so`: **0** matches for `/home/`, `/Users/`, `user`, private IPs, emails. Patch/test files: 0 PII/em-dash/path hits; patches ASCII LF (no CR).
- `spellbreak-a30b-cross.log`: GCC **16.2.1** Release build, **10/10 ctest pass** (`runtime_tests` included), artifact SHA lines match pins, `SPELLBREAK_A30B_CROSS=PASS`. Only message is a benign `CMake Warning` for unused `-DHALOMESH_GPU_ARCH`; `CMakeCache.txt` confirms actual `TARGET_GPU_ARCH=gfx1151`.
- Direct `runtime_tests` re-run from `/tmp` fails at `test_runtime.cpp:545` only because `HM_TEST_BUILD_DIR` is now read-only (`ofstream` cannot create temp `.hmidx`); environmental, not a test failure. Pinned ctest log records the pass when writable.

## 4. Host test (`-DEXPECT_A30B`) — GCC 16 / Clang 23, CPU 6

Compiled `test_spellbreak_a30b_host.cpp` + `math.cpp` + `collectives.cpp` with `-std=c++20 -O2 -DEXPECT_A30B -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -ffunction-sections -fdata-sections -Wl,--gc-sections` (no stubs needed):

- **GCC 16.2.1**: build clean (0 warnings), run exit 0
  `peak=20/25/40 T=0.6 -> status=0 qd=1.000000000000 pick=43881`; `ALL spellbreak-a30b host checks PASSED`
- **Clang 23.1.8**: build clean, run exit 0 — identical output.
- **RED control on `spellbreak-a30`** (same test, no `EXPECT_A30B`): both compilers `status=9 qd=0.000000000000 pick=0`, exit 1 at line 276; with `-DEXPECT_A30B` both `static_assert`s fail (`suffix_stats`, `verify_drafts`). Confirms test detects both defects.

## Non-blocking notes

1. `spellbreak-a30b-cross.log` prints a harmless CMake warning for unused `HALOMESH_GPU_ARCH` (real cache key is `TARGET_GPU_ARCH=gfx1151`); cleanup nit for framing scripts only.
2. Re-running `runtime_tests` in a `0555` build dir fails the temp-index test at line 545; run from a writable copy if re-qualifying.
3. `verify_sharded_unfiltered_batch` host `p_d` (double `exp`/`sum_v`) vs GPU residual `expf(...)*inv_z_p` has pre-existing ~1-ULP float/double difference; unchanged by this delta and not protocol-relevant.

## Cleanup

`/tmp/rv-a30b-*` scratch removed; stray background grep killed; `git status --short` shows only untracked `work/`. End-state SHA-256/mode for all 5 artifacts re-verified == start pins.
