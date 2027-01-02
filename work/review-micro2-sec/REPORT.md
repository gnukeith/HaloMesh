# Stage 2/3 Pre-Deploy Review — `dsa_m4_bench` (Reviewer B)

Artifact dir: `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/dsa_m4/`
Reviewed: `dsa_m4_bench` + `dsa_m4_spec.hpp` + `dsa_m4_gfx1151.hip` + `dsa_m4_bench.hip`
Date: 2026-12-29 · Read-only (no edits to artifact dir, no hipcc, no SSH/GPU)

## Verdict: **APPROVE**

- **Peak explicit GPU memory:** **72.88 MiB** (`76,423,172 B`, F16 U=8192; includes 64 MiB flush buffer). FP8<256> peak **68.94 MiB** (`72,292,388 B`). Runtime/code-object overhead adds only a few MiB; total process RSS ~150–300 MiB → huge headroom vs 4.7 GiB avail / 3.0 GiB floor.
- **Peak host heap:** **~9.6 MiB** (`10,039,296 B`, F16, incl. verify temp; conservative `lists` capacity 4096). Stack ≤ ~4 KiB.
- **Safe CLI (no args; stdout/stderr only; ~20–50 s wall, bounded):**

```bash
cd /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/dsa_m4 && \
timeout 180s nice -n 19 ionice -c 3 taskset -c 11 ./dsa_m4_bench 2>&1 | tee run.log
```

(Or without `timeout`/`tee`; process only writes stdout/stderr, opens no user files, no stdin.)

---

## 1. Hash / deps / PII / syscalls / ISA

- **SHA-256:** `021678d467abcfb0c1e140ecd8f60acd71d87b7831ed466bace76fec65d8ba35` — **exact match** to expected.
- **NEEDED:** `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` only. Transitive ldd: `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libelf.so.1`, `libdrm.so.2`, `libnuma.so.1`, `libz.so.1`, `libzstd.so.1` (standard ROCm/HSA stack). No rocblas/rccl/curl/etc.
- **Undefined symbols:** only HIP 4.2 (`hipMalloc/Memcpy/Memset/Free`, `hipEvent*`, `hipLaunchKernel`, `hipDeviceSynchronize`, `hipGetLastError`, `hipGetDevice*`) + `hip_6.0` `hipGetDevicePropertiesR0600`; libc `printf/puts/fprintf/exit/expf/fmaf/mem*`; libstdc++/chrono/alloc. **Zero** `hipDeviceReset`, `hipLaunchCooperativeKernel`, no `system/popen/exec*/fork/socket/connect/open/write/unlink/chmod/mmap` wrappers, no network/URL strings.
- **PII / paths:** grep `/home|user|/Users|email|URL` in binary strings + `.debug_str/.debug_line_str` + all three sources = **zero hits**. Only debug info present is distro crt `atexit.c` (`/usr/src/debug/glibc-.../stdlib`), no project/user path. (`audit.log`/`clang.out` in dir contain the absolute build path, but these are logs, not the shipped binary; binary is clean.) No `.debug_*` for user sources.
- **ISA audit (`audit_isa.py gfx1151 dsa_m4_bench`) reproduced:**
  `6 kernels, 1 image, wave32, wmma=0, bpermute=0, bfi=5`; zero spills, zero scratch, zero FP64; static LDS 39,368 B (m1) / 29,812 B (m4) / 0 (merge) — all ≤ 64 KiB default (no opt-in needed); VGPR 61/45/41 max ×1024 threads = 62,464 ≤ 65,536. Matches `audit.log` exactly. `v_rcp_f32` + `v_div_scale/fmas/fixup` standard correctly-rounded div expansion.

## 2. Memory, bounds, safety

**Exact allocation ledger** (one benchmark at a time, buffers freed at scope exit; `flush` outer-scope 64 MiB):

| Buffer | Bytes | Notes |
|---|---:|---|
| `flush` (unsigned, 16 Mi words) | 67,108,864 | 64 MiB, shared across all 8 benchmarks |
| `cache<F16>` (rows=8196×1024) | 8,392,704 | FP8<256>: 4,261,920 |
| `query` / `result` (128×256 f32) | 131,072 ×2 | |
| `one` / `four` (8192×Entry=8 B) | 65,536 ×2 | max u=8192 |
| `states` (128×1032) | 132,096 | `State` = (256+2)×4 |
| `ranks` (384×1032) | 396,288 | |
| `error` | 4 | |
| **Total F16** | **76,423,172 (72.883 MiB)** | **Total FP8: 72,292,388 (68.943 MiB)** |

Host F16: `kv` 8,392,704 + 3×f32 tensors 393,216 + 5N `State` 660,480 + `plan`/`singles` 131,072 + lists 65,536 + verify temp 396,288 = **10,039,296 B (9.574 MiB)**.

- **No hang/spin:** every loop bounded. `attention`: `base += B` (B=8 T=4, B=16 T=1) with `n ≤ T*K` validated in-kernel (`n<0 || n>T*K` → error flag); max 1024 iters (T=4,u=8192) / 128 (T=1). `merge`: fixed `r<3`, grid 128×32. `flush`: grid `65536×256`, 1 word/thread. No `while`, no spinlocks, no cross-CTA sync.
- **Barrier safety:** `__syncthreads()` inside uniform `base` loop; only early return inside loop is `if (failed)` on shared flag *after* a `__syncthreads()` → uniform. Good.
- **Launch geometry guarded:** `shape()` trap on mismatch; launches are `(1,512)`, `(1,1024)`, `(128,32)`; host pre-check `gfx1151` + `warpSize==32` + `maxThreadsPerBlock>=1024` (`__launch_bounds__(1024)`). Failure → trap/error flag, never silent wrong output.
- **No reset/cooperative:** confirmed by source + symbol table. `hipFree` in `~Buffer()`, `hipEventDestroy` both events on normal exit. (Minor: on `FAIL` `std::exit` skips RAII, relies on process teardown — safe for live worker, no persistent state.)

## 3. Timing honesty

- **Flush:** 64 MiB RMW `flush_cache<<<65536,256>>>` + `hipGetLastError` + **`hipDeviceSynchronize()`** before *every* timed launch. Timed window starts after sync.
- **Measurement:** `event` = `hipEventRecord(start) → launch → hipEventRecord(stop) → hipEventSynchronize(stop) → hipEventElapsedTime`; `wall` = steady_clock around same window. `check_error()` (4 B D2H memcpy) occurs after `after` timestamp → excluded from both wall/event. Uses median of exactly 12 recorded reps (asserted `v.size()==12`).
- **Warmup + AB/BA:** pairs `-4..11` = 4 warmup pairs unrecorded + 12 recorded; even pair = baseline→fused, odd = fused→baseline (6/6 balanced). `merge` always third per pair (not AB/BA-swapped — minor, it's an independent 128-block launch; fine).
- **Bit-exact gate before timing (per format × U):**
  - `gate(baseline)`: resets state/result to `0xff`, 4× `dsa_m1_kernel`, checks device flag, FNV+memcmp of raw `State` and normalized output vs CPU `dsa_m1_ref` (`expf`/`fmaf` host oracle).
  - `gate(fused)`: same for fused M4 vs same CPU ref.
  - Partition check: 3 plan slices → 3 fused kernels into `ranks`, exact FNV+memcmp vs CPU `dsa_m4_fused_emu` with `out=nullptr`.
  - `gate(merge)`: CPU `cp3_merge_serial` + `normalize`, exact check vs GPU CP3.
  - `parity=PASS` printed only after all 4 gates; any mismatch → `FAIL` + `exit(1)` with **no timing line**. Also verifies CPU `make_union` plan size == U, and `expected` CPU baseline itself succeeds.
- **Output format:** `F16 U=... M1x4_event_us/wall_us M4_... CP3_merge_...` per line, 16 lines total (F16+FP8-row × U=2048,2970,5120,8192).

## 4. Residual notes (non-blocking)

1. `u=2970` intentionally exercises duplicate cross-list picks (`shared=1740`, 1232 tail picks into 1230 slots → merged masks), matches spec comment.
2. `lists` vectors grow without reserve → capacity 4096 accounted in host peak.
3. On `FAIL`/HIP error, `std::exit` skips `hipFree`; ROCr tears down process at exit, no cross-run leak.
4. `merge` not order-swapped (AB/BA only for M1x4 vs M4); 12-rep median makes this negligible.
5. Expected wall dominated by single-thread CPU oracle (~2×268 MFLOP + ~0.5 M `expf` per benchmark ×8); tens of seconds, `timeout 180s` is ample safety margin.

**APPROVE — 72.88 MiB explicit GPU peak / ~9.6 MiB host heap; sha `021678d4…d8ba35` verified.**
