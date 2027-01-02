# Stage 4 Security & Pre-Deploy Review: `dsa_m4_splitk_bench` (Reviewer B)

Artifact: `round-aa-cross/dsa_m4_splitk/` (read-only audit)
Scope: identity/ISA/side effects, memory/hang/barrier safety, parity/error-flag coverage, timing honesty, safe run command.

**Verdict: APPROVE** (no blocking findings; 4 non-blocking hardening/coverage notes below).

## 1. Identity, ISA, Side Effects

SHA-256 (all match expected):

| Artifact | SHA-256 |
|---|---|
| `dsa_m4_splitk_bench` | `5f94ddc9ca2dfec952e77b083dd19e3521d61b6cff49cf105662f7ddd6699604` |
| `dsa_m4_splitk_spec.hpp` | `fd1271edc2d4c8df68966b1eb6a3340a7079184bde3f10e8ec8785c7d109edc8` |
| `dsa_m4_splitk_gfx1151.hip` | `7a90ac77bdf46415e77662d281e826782514d4ead2bb3655c04fa4a4a7d3d04a` |
| `dsa_m4_splitk_bench.hip` | `1d935c2d8de3aff821c5b1bc74388797667e360e4f4a4fa13ba146fbcdbe5888` |

`audit_isa.py gfx1151 ./dsa_m4_splitk_bench -v` with `PATH=/usr/lib64/rocm/llvm/bin:$PATH` passes: **9 kernels, 1 image, wave32, 0 spills, 0 scratch/private stack, 0 FP64** (`wmma=0, bpermute=0, bfi=4`). Matches checked-in `audit.log` line for line.

| Kernel | VGPR | SGPR | LDS B | Notes |
|---|---:|---:|---:|---|
| `splitk_attn<F16>` | 58 | 26 | 16,420 | 4 DPP adds, 4 `v_cvt_f32_f16`, LDS tile + 2 barriers/tile |
| `splitk_attn<FP8<256>>` | 60 | 26 | 16,420 | same layout, branchless E4M3 scale path |
| `splitk_merge` | 12 | 24 | 4 | 128x128 grid/block, left fold |
| `cp3_merge` | 13 | 19 | 0 | fixed S=3, counts check compiled out |
| legacy M4 F16 / FP8 | 61 | 40 | 29,748 / 29,812 | unchanged baseline |
| legacy M1 F16 / FP8 | 45 | 38 | 39,240 / 39,368 | unchanged baseline |
| `flush_cache` | 4 | 6 | 0 | 1 word/thread, 64 MiB |

ISA assembly spot checks: `v_add_f32_dpp` x8 (4 per attn template), `v_cvt_i32_f32` x2 (truncating exp reduction), `v_rcp_f32`+`v_div_fixup_f32` x6 (correctly-rounded divide), `v_mul_f32`/`v_fma_f32`/`v_fmac_f32` only, no `_f64`. 4 barriers in attn (init error, plan validation, loader->compute, compute->next tile).

Linkage/side effects:
- `ldd`: `libamdhip64.so.7`, `libstdc++`, `libm`, `libgcc_s`, `libc`; all runtime deps (`libhsa-runtime64`, `libdrm*`, `libelf`, `libnuma`, `libz`, `libzstd`) resolve, no missing libs.
- `nm -uC`: only HIP runtime (`Malloc/Free/Memcpy/Memset/Event*/GetLastError/GetDevice/GetDeviceProperties/LaunchKernel/Synchronize`), stdio/math/alloc/chrono/mem*. **No** `socket/connect/system/popen/exec/fopen/open/write`, **no** `hipDeviceReset`, **no** `hipLaunchCooperativeKernel`, no non-default stream creation.
- `strings`: zero `/home/`, username, email, IP, or absolute source/build paths; only relative debug names (`dsa_m4_splitk_bench.hip`) and system glibc debug note paths. No temp/URL/secret strings.
- All HIP calls are wrapped in `HIP(...)` / `hip_check`; kernel launch errors checked immediately with `hipGetLastError()`. Shape checks `__builtin_trap()` fail fast on wrong arch/block/grid.

Host suite re-run (CPU 2, GCC 16.2, `-std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off`, `ulimit -v 524288`): 32 lines, exit 0, all Split-K/legacy/CP3 pins and negative controls PASS, identical to artifact REPORT values.

## 2. Memory, Bounds, Hang Safety

Exact peak explicit allocation (re-derived from struct sizes, matches binary's `peak_mib`):

| Format | Device base (incl 64 MiB flush) | Host accounted | Printed peak | Worst live peak (neg controls incl split2) |
|---|---:|---:|---:|---:|
| F16 U=8192 | 75.40 MiB | 15.18 MiB | 90.58 MiB | ~90.8 MiB |
| FP8-row U=8192 | 71.46 MiB | 11.24 MiB | 82.70 MiB | ~82.9 MiB |

- Dominant live items: 64 MiB flush, 8.0 MiB F16 KV, 2.52 MiB split states, ~0.38 MiB ranks, ~1.5 MiB host vectors, ~2.65 MiB extra negative-control `split2`. Actual peak is **< 91 MiB**, well below 150 MiB assert and >11x below 1 GiB.
- Minor accounting omission: `lists` (~32 KiB) stays live and is not in `host_bytes`; assertion margin is huge, so harmless.
- Bounds: `n <= M*K` and sorted/causal/unique plan validated on device before tile loop; `bounds` endpoints/monotonic checked per block; tile loader `load_r<cnt<=8`, `load_elem<=508` (518/512 elems, block idx 0/1 for FP8<256>); Q exact `N*D`; state `split*N+tok*H+head`, counts `tok*S+split`, merge `r*N+i`, cols `0..255`; ranks `3*N`. All vector strides preserve 8/16-byte alignment needed by `uint2`/`float4`/`float2` (F16 stride 1024, FP8 stride 520, `State` stride 1032, even column stores only).
- Barriers/divergence: attn's 4 barriers are uniformly reached by all 1024 threads; `s_err`/`lo`/`hi`/`cnt` are block-uniform; empty split skips the entire tile loop (also uniform). Merge has one barrier only under `CHECK_COUNTS=true`, and all early returns are block-uniform (`s_bad`, identical state load, all-empty). Legacy attention similarly returns only on block-uniform conditions and has 4 barriers/tile. No spin/cooperative waits.
- Loop bounds: plan validation ≤8 iters/thread at U=8192 S=20; tile loop ≤ceil(split/8); inner ≤8; merge S=20/3; legacy ≤ceil(n/B); flush exactly 1 word/thread. No unbounded loops.
- Negative controls on GPU cover causal invalid, F16 K inf / V inf / Q NaN, FP8 K scale 0/NaN, FP8 V scale 0, empty plan (`attn ok, merge empty`), empty-split identity; all `d_err` readbacks checked.
- Cleanup: all normal paths run RAII `~Buffer()` -> checked `hipFree` for every buffer; verified by scope structure. See F1 for failure-exit caveat.

## 3. Parity and Timing Integrity

Parity gate (per format/U, before timing):
- Host emulator + exact host pins match; GPU `split_d/counts_d/merged_d/out_d` poisoned with `0x5a` then byte-compared (`memcmp`) against host emulator outputs, plus FNV pin equality. So unwritten bytes cannot hide.
- New Split-K output also checked `<= 2e-5` vs uninterrupted host FP32 and FP64 references. Host tests show actual max ~3.5e-7 (FP32) and ~5.4e-8 (FP64); all 8 benchmark pins match.
- Legacy M4 + M1x4 GPU states/out byte-exact vs legacy emulator; repeated Split-K run byte-equal (determinism); CP3 merge byte-exact vs host CP3 and regroup tolerance.
- `d_err` cleared before every parity/negative/timed launch and read after sync; zero expected on parity/timing, exact bit expectations on negative controls. No error-flag gaps for reachable attention paths (count>K caught at merge, nonfinite states caught both kernels).

Timing:
- `timed()` does `flush_cache` (full 64 MiB, 16,777,216 threads, 1 word each) + `hipDeviceSynchronize()` **before every launch**, zeroes `d_err`, then records start/launch/stop/sync/read_error. 4 warmup pairs + 12 sampled pairs; even pairs `M1x4, M4, attn, merge, CP3`, odd pairs reversed (6 AB + 6 BA samples/arm); median reported for event and wall.
- Both `attn` and `merge` are individually timed and printed, and total = sum of the two event medians + sum of wall medians; no arm dropped, no hidden merge cost. `speedup_vs_M4/M1` uses that total. See F2 for sum-of-medians nuance.
- Event interval measures kernel only after flush+memset; wall includes launch/event sync and excludes flush by clock placement. All sampled launches re-check `d_err==0`.

Runtime estimate: host refs/emulator ~3.5-4.5B scalar ops across 8 cases (~10-20 s at ~250M ops/s on one core), GPU timing ~80 launches/case including 64 MiB flushes (~0.3-0.4 s/case), negative controls small. Typical **15-35 s**, safe timeout **180 s**; stdout 26 lines (8 x 3 + 2 negative lines), exit 0 required.

## 4. Findings

Blocking: **none**.

Non-blocking:
- **F1 (Low, cleanup on abort):** `require()`/`hip_check()` call `std::exit(EXIT_FAILURE)`, bypassing `~Buffer()` `hipFree` on mismatch/API failure; OS/HIP process teardown reclaims context and all normal paths free. Only matters if binary is embedded in a longer-lived process.
- **F2 (Low, timing definition):** `splitk_total` is median(attn)+median(merge), not median of paired attn+merge sums, and excludes one inter-kernel launch gap vs back-to-back pipeline. Both components are printed and error-checked, so direction/bias is small and transparent; do not quote total as a single paired median.
- **F3 (Low, GPU fixture coverage):** F16 fixture exponent is 14/15 and scores are moderate, so GPU parity does not hit F16 subnormal inputs or `splitk_exp` deep-subnormal products; host tests cover all 65,536 halves and 1M exp samples. Same IEEE opcodes on GPU, so low risk, just not silicon-exercised by this fixture.
- **F4 (Low, API hardening):** merge counts/state validation accepts any finite `sum > 0`; a synthetic subnormal sum would make `1/sum = inf` and normalized outputs nonfinite without setting `nonfinite` (only `a0/a1/sum` checked after write). Unreachable from attn output (nonempty sum >= 1 or NaN/invalid), and `max_abs_f32` is NaN-insensitive due `std::max` order but exact byte parity + finite host gates prevent false PASS. Add `finite_bits(out)`/`sum >= 1` if merge becomes public API.

## 5. Verdict and Safe CLI

**APPROVE**

From the artifact directory (no args, no files written, fail-fast arch check, do not impose `ulimit -v` on HIP runtime):

```sh
timeout 180 nice -n 19 ionice -c 3 taskset -c 2 ./dsa_m4_splitk_bench
```

Expected: exit 0, 26 stdout lines, each case prints `legacy_state/legacy_out`, `parity=PASS ... max32/max64/cp3_vs_full/deterministic=1`, and `splitk_attn/splitk_merge/splitk_total/CP3_merge` event+wall us; U=2048 also prints `negative ... causal=PASS nan_inf=PASS empty_plan=PASS empty_split=PASS`. Peak host+GPU ~91 MiB, typical runtime 15-35 s.
