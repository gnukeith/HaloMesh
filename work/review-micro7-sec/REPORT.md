# Stage 4 Security & Pre-Deploy Review (Reviewer B, independent review)

Artifact: `bf16_relu2_w2_v2_bench` (`LD-DEC5` saturated uint4 + Split-K v2 rewrite)
Mode: read-only artifact audit, all CPU work pinned to CPU 2 (`nice -n 19 ionice -c 3 taskset -c 2`). No `ssh`, `scp`, `hipcc`, `hw-runs/`, GPU device, or weight file touched. Only this untracked report written.

## 1. Identity, Hygiene, ISA Audit

### Hashes (all match expected)
| File | SHA-256 |
|---|---|
| `bf16_relu2_w2_v2_bench` | `798611605b023e18ad7f98c867d4c099e35f24ec1f5dd27ae9f00dd058e49254` |
| `bf16_relu2_w2_v2_spec.hpp` | `f9a757623fcc6dc893652f47b8b61fcf9723afcd8ec49cebcdc097784d57f820` |
| `bf16_relu2_w2_v2_gfx1151.hip` | `049bcf10ae78f97b0dc28f939d25fd6943c2bc9c827d0771d720972c879aa79b` |
| `bf16_relu2_w2_v2_bench.hip` | `195b1b7d6695740dbf2453a8a027eb2b8b7763016ef8b007e9881dac85bbbeb4` |

Host test source (for reference): `test_bf16_relu2_w2_v2.cpp` = `e5fbf09200a840f3f72a1d0e1698ad05286d0a7acb3b9eefc87efa95045e6f14`.

### `audit_isa.py gfx1151 ./bf16_relu2_w2_v2_bench -v`
Needs `/usr/lib64/rocm/llvm/bin` on PATH. Fresh run output is byte-identical to `audit.log`:
- `kernels=17, images=1, wmma=0, bpermute=0, bfi=0`
- All 17: `wavefront_size=32`, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0`, `uses_dynamic_stack=false`, `group_segment_fixed_size=0`
- Max VGPR 51 (dense T=4), max SGPR 40 (gated T=4). No scratch/private/LDS instructions (`grep` for `scratch_`, `ds_`, `lds`, `sts` = 0). No FP64 instruction (only filename string contains `f64`).
- HIPCC assembly (`...-gfx1151.s`): 17/17 `.amdhsa_float_denorm_mode_32 3`, 17/17 `.amdhsa_wavefront_size32 1`, 17/17 group/private segment 0.
- Weights: 28 `global_load_b128`, every one `off slc dlc`; 40 `global_store_b128` partial/y stores.
- Math: 306 instruction slots with `v_dual_fmac_f32` (493 ops) + 67 `v_fmac_f32_e32`; 0 WMMA/bpermute/BFI (plain vector FMA path).
- Metadata names/args/launch shape match source: flush, builder T1..4, dense T1..4, gated T1..4, reduce T1..4.

### Dynamic / static / strings
- ELF 64-bit PIE x86-64, non-setuid 755, `GNU_STACK RW` (NX), `GNU_RELRO`, `.comment` = ROCm clang 22.0.0 + GCC 16.2.1/LLD 22 only.
- `ldd`: `libamdhip64.so.7`, `libstdc++`, `libm`, `libgcc_s`, `libc` (+ transitive HSA/DRM/ELF/NUMA/z/zstd). No custom rpath/runpath.
- `nm -uC`: only HIP runtime (`hipMalloc/Free/Memcpy/Memset/Event*/DeviceSynchronize/GetLastError/GetDeviceCount/GetDevicePropertiesR0600/SetDevice/LaunchKernel`, `__hipRegister*`), libc/libstdc++ (`strcmp`, `strtol`, `printf/fprintf/fflush`, `fmaf`, `new/delete`, exceptions). Zero: `hipDeviceReset`, `hipLaunchCooperativeKernel`, `hipStream*`, `dlopen`, `getenv`, `socket/connect`, `fopen/open/write`, `system/popen/exec/fork`, `time/clock`.
- `strings`: zero `/home/`, `/Users/`, hostnames, network URLs, file paths (only loader/glibc debug strings + `stdout/stderr`). Format strings match source.

## 2. Memory, Bounds, Free Path

### Exact explicit peak at default `--flush-mb 64`
| K | GPU `device_alloc_bytes` | Host `host_peak_bytes` | Total | MiB |
|---:|---:|---:|---:|---:|
| 7552 | 153,948,600 B | 1,782,192 B | 155,730,792 B | 148.516 |
| 2432 | 96,173,880 B | 1,679,152 B | 97,853,032 B | 93.320 |

Re-derived cell by cell: `w_col 5632*K*2` + `force ceil(K/32)*4` + `x 4K*4 (16K)` + `list 4K` + `count/d_err 8` + `partial 16*4*5632*4 = 1,441,792` + `y 2*4*5632*4 = 180,224` + flush `64 MiB`. Host bound includes 128-col slab `1,441,792` + x + force + list + y pair + oracle partial `16*4*32*4 = 8,192`; actual concurrent live heap in `trial_point` is only ~0.34 MB (slab is freed before trials, `dev_list` scope ends before y vectors), so bound is safely conservative.
- `--flush-mb` hard cap 128; at 128 MiB: K=7552 total 212.516 MiB, K=2432 157.320 MiB (< 300). `static_assert` covers default 64; parser enforces cap 128 before any alloc. `--flush-mb 0` intentionally skips flush alloc/launch.
- Alloc failure path: pointers pre-initialized null; `ok = ok && hip_ok(...)` short-circuits later mallocs only after failure, `release()` frees whatever succeeded and nulls all pointers. `DeviceBuffers::~DeviceBuffers` and `Events::~Events` run on every return/exception path (`hipFree`/`hipEventDestroy` on all non-null handles). No leak path.

### Bounds / OOB / Split-K
- Builder: K multiple 128; loop `k0 += 128`, per stripe `k0+j*32+lane <= K-1`; force index `k>>5 < ceil(K/32)`; x index `t*K+k`; list capacity K, max writes K; count write lane 0. Exact.
- Dense: host grid `(ceil(tiles/4),16,1)`, block 128; `tile >= row_tiles` early return covers extra waves (N=5632 tiles=22, grid.x=6 -> waves 22/23 return). `row0 = tile*256+lane*8 <= 5624`, uint4 covers rows +0..7 (<=5631). Pair loop `k+1 < k1`, tail `k<k1`; `k1 = (s+1)*K/16 = K` for s=15. 16 B alignment: N=5632 and row0 divisible by 8 BF16; partial float4 alignment N/row0 divisible by 4. `partial` index = `(s*T+t)*N+row0`, max < S*T*N.
- Gated: `count > K` sets `kErrList` and returns before list read; `lower_bound` max 16 steps (log2(7552)<13) returns `[0,count]`; `i+1<hi` pair + tail bounded by `hi<=count<=K`; replay `[k0,k1)` bounded; same row/partial bounds. Residual trust: no per-entry `entry_k < K` check inside gated (assumes builder list); unreachable in this binary because list is produced by builder and bit-compared to host plan before timing. Defense-in-depth only.
- Build kernel validates shape/block/grid/alignment/wave32; dense/gated/reduce validate shape/split/grid/block/alignment; `d_err` null rejected by launcher and kernel returns before deref when err != 0. Reduce grid.x=44, row guard `row>=N`; tree recursion depth 4, stride `T*N`, max offset `S*T*N-1`.
- Flush: `n = flush_mb*262144` u32; `blocks=min(ceil(n/256),4096)`, threads 256, strided loop `< n`; writes `buf[0]` only if non-null (n>0). Bounded.
- CLI: `strtol`, full-string parse, range `0..4096`, missing/unknown/negative/overflow rejected before device init; `--flush-mb >128` rejected; `reps==0` coerced to 1; `--help` exits 0 before device call. Tested `--help`, `--flush-mb 129`, `--reps -1`, `--bogus 3`, `--reps` all correct and no device access.
- Device guard: rejects non-gfx1151 arch and warpSize != 32; no silent fallback.

## 3. Parity, Cold Flush, Timing Protocol

- Builder list: `count` + full `memcmp` against `build_active_list_host`, plus `build_err == 0`; `d_err` memset 0 before build, before parity, before warmup/timed; read back after build, after parity, after timed (`err_host`/`err_timed` must be 0).
- Dense vs gated: both runs cold-flushed, full `T*N` (22,528 outputs) bitwise compare via `f32_to_bits`; plus `oracle_subset_diffs` on rows 0..15 and 5616..5631 for every token and both arms, recomputing exact Split-K partials with `w2v2_fma` and `splitk_reduce_tree<16>` from the same `bench_weight`/`bench_activations` fixture. All mismatches fail before timing (`verdict=FAIL`, nonzero exit).
- Fixture active counts match report: T=4 s=.85 rho=.70 -> 1844 (K=7552), 601 (K=2432); T=1 -> 1099 / 376 (verified with exact copy of bench fixture code).
- Timing: `cold_flush_raw` (64 MiB read+write accumulate kernel, sync) before every parity/warmup/timed launch. `timed_cold`: flush+sync -> `hipEventRecord(start)` -> launch -> `hipGetLastError` -> `hipEventRecord(stop)` -> `hipEventSynchronize(stop)` -> elapsed, checked >0/finite. Events not covering flush.
- AB/BA: per rep `dense_first = !(r&1)`, two-arm loop toggles dense/gated execution order; medians and means printed; both `dense_proj_ms` and total `dense_ms` + reduce shown, gated build/proj/reduce shown.
- Workload: 24 points/shard x 2 = 48 POINTs; 65 flush+sync per point (5 parity + 10 warmup + 50 timed) = 3120 flushes = ~390 GiB flush traffic (~1.7 s at 230 GB/s), plus upload/fixture ~0.5-1 s, kernels/readbacks ~0.3 s, launch/sync ~0.2-0.4 s. Realistic wall ~3-5 s default.
- Independent host suite compiled GCC 16.2.1 (`-O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`) and run pinned CPU 2: `ALL_TESTS_PASS`, 65,536 patterns, proof 1,245,184 checks, sweep 732 cases/884,736 outputs 0 diffs, FULL K=2432 active=601 diffs=0, FULL K=7552 active=1844 diffs=0.

## Findings

- Blocker: none.
- Low / doc drift: `REPORT.md` SGPR table came from offline clang (max 38); linked hipcc binary is +2 SGPR everywhere (max 40), still <=64/106 and matching `audit.log`. Report file list mentions `mock_hip/` and `run.sh` not present in this round directory. Report math uses 1844/601 while default sweep fixture prints those for T=4 but model's 24-point average includes other sparsity combos; labels already say modeled estimates.
- Low / defense-in-depth: gated kernel only bounds `count<=K`, not each `entry_k<K`; safe for this binary's builder-generated, host-verified list.
- Note: `audit_isa.py` needs `/usr/lib64/rocm/llvm/bin` in PATH; otherwise `llvm-objdump` FileNotFoundError. Audit itself passes.

## Exact Safe CLI

```bash
cd /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/bf16_relu2_w2_v2
nice -n 19 ionice -c 3 taskset -c 2 ./bf16_relu2_w2_v2_bench --reps 10 --warmup 2 --flush-mb 64
```

Expected: `BENCH_DEVICE arch=gfx1151...`, `SHARD` x2, 48 `POINT ... verdict=PASS`, `SWEEP_END parity=PASS`, rc 0. Optional fast sanity: `--reps 2 --warmup 1 --flush-mb 64` (same 48 points, ~2 s). Re-run ISA gate on deployed binary: `PATH=/usr/lib64/rocm/llvm/bin:$PATH python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py gfx1151 ./bf16_relu2_w2_v2_bench -v`.

## Verdict

APPROVE
