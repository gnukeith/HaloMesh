# LN-REV-MICRO20B: Independent Stage 4 Re-Review (Reviewer A, independent reviewer) of `w13_bm64_v2b` (`LD-DEC27`)

## Verdict

**APPROVE**

All host-harness blockers from `LN-REV-MICRO20` and `LA-REV-MICRO20` are fixed in both source and the compiled `gfx1151` ELF binary (`w13_bm64_v2_bench`), while every device-kernel line, the spec header, and the upstream patch remain byte-identical to the cleared `w13_bm64_v2` baseline.

Approved CLI command:

```bash
./w13_bm64_v2_bench --reps 10 --warmup 2 --flush-mb 64
```

## What this change does

`w13_bm64_v2b` replaces only the host benchmark harness and host test suite around the already-cleared Routed U2 W13 BM64 LDS stage-reuse kernels (`Arm A` stock 52,608 B LDS vs. `Arm B` phased 35,072 B LDS). It extracts host orchestration helpers into `w13_bm64_v2_host.hpp`, fixes the memory pre-check to use peak single-shape residency rather than summing shapes, scopes all five persistent `DevBuf` owners so destructors run before the leak check and `{"correct":true}`, hoists `d_err` clearing out of `timed_run` so sticky device errors survive warmup and reps, tightens CLI parsing, preserves chronological `samples_ms` ordering, and fixes the Clang FP-contraction and scale-254 overflow tests in `test_w13_bm64_v2.cpp`.

## Changes and why

| File | What changed | Why |
|---|---|---|
| `w13_bm64_v2_host.hpp` | New pure-C++20 header with `compute_mem_plan`, strict `parse_u32_strict` / `parse_bench_options`, `MemTracker`, `DevBuf`, `StickyError`, chronological `summarize`, and `run_timing_loop` | Separates host harness invariants from HIP so unit tests run directly under GCC and Clang sanitizers |
| `w13_bm64_v2_bench.hip` | Adds `#include "w13_bm64_v2_host.hpp"` (line 35) and replaces only the host harness (from line 495 onward); zero device-kernel lines touched | Fixes pre-check math (`max` shape), scopes all 5 persistent `DevBuf`s before leak check, hoists `d_err` clear before warmup, and adds `-DW13_HOST_STUB` CPU E2E hooks |
| `test_w13_bm64_v2.cpp` | Adds `#pragma STDC FP_CONTRACT OFF` under Clang + `volatile float prod` for separate rounding, changes scale-254 overflow LUT `0x7e7e7e7eu` to `0xfefefefeu`, and asserts `scale_u8(254) == 0x1p127f` and `err == kHmNonfinite` | Passes Clang `-O1`/`-O2` ASan+UBSan without `-ffp-contract=off` and proves scale-254 overflow actually trips `kHmNonfinite` |
| `test_w13_bm64_v2_host.cpp` | New 121-check host harness test suite | Directly tests memory plan boundaries, scoped leak teardown, strict CLI rejection, sticky error retention, and chronological sample preservation |
| `hoststub/hip/hip_runtime.h` | New CPU-only HIP stub header | Lets the real `main()` in `w13_bm64_v2_bench.hip` build and run end-to-end under Clang ASan+UBSan on CPU |
| `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` | Unchanged (`cmp -s` byte-identical to `v2`) | Keeps cleared upstream patch untouched |
| `w13_bm64_v2_spec.hpp` | Unchanged (`cmp -s` byte-identical to `v2`) | Keeps cleared spec and CPU bit-exact oracle untouched |

## Findings

- **Blocking:** None.
- **Should fix:** None.
- **Informational (non-blocking):**
  1. `w13_bm64_v2_bench.hip:499` (`fail`) interpolates CLI error text into `{"error":"%s","correct":false}` without JSON quote escaping. Acceptable here because CLI argv is local operator input on a standalone microbenchmark binary and the process immediately fails closed with exit code 1.
  2. `w13_bm64_v2_host.hpp:143` (`MemTracker::would_exceed`) computes `current + bytes >= kMemLimitBytes`. Safe for every reachable caller (all sizes are small bounded multiples well under 256 MiB); generic reuse would prefer `bytes >= kMemLimitBytes || current >= kMemLimitBytes - bytes`.

## Verification Evidence (All Commands Pinned to CPU 1 via `taskset -c 1`)

### 1. Locked Integrity, Modes, and `START == END == PINNED`

Target directory: `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/w13_bm64_v2b/` (read-only, untouched).
`sha256sum -c SHA256SUMS` passed 8/8 OK at START and 8/8 OK at END after temp cleanup. All 8 files matched pinned SHA-256 and exact modes (`0555`/`0444`):

| File | Mode | START == END == PINNED SHA-256 |
|---|---|---|
| `w13_bm64_v2_bench` | `0555` | `ec6ebcb56074ef897dcfd13700006727a1124694ad337e4e9e8ef5d08928b1fb` |
| `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` | `0444` | `952e070361f548ee388017127ee2eeb6c532d1543649a9899e11fd6f466248ec` |
| `w13_bm64_v2_spec.hpp` | `0444` | `5dd2f0c436471a3ee706d2722d0ce7148c1a6258c3a095f5071bdf15e7f21fd4` |
| `w13_bm64_v2_host.hpp` | `0444` | `a06db0fba5dd7f684aa3cce8d7ce0e83be97707a28adbe25e539bcccc64b359c` |
| `w13_bm64_v2_bench.hip` | `0444` | `2abfe7b9953f3ffc23a46883ea619dc01f0cda69d63132d0e2aee318511b3f9f` |
| `test_w13_bm64_v2.cpp` | `0444` | `905b9c53d16e8a39d342ff712fae2af142b044e7c493f666f93158e704eefca0` |
| `test_w13_bm64_v2_host.cpp` | `0444` | `a4be08c10166b02fd92faac7b490b6a2d2f76df393e2a22af8594a951d269377` |
| `hoststub/hip/hip_runtime.h` | `0444` | `826036e50e4e134c673457832a06080fcf2dc2b4018e42cc5cc970f8199095f3` |

### 2. Device Invariance vs. `w13_bm64_v2`

- `cmp -s` vs. `w13_bm64_v2`: `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` = IDENTICAL; `w13_bm64_v2_spec.hpp` = IDENTICAL.
- `diff -u w13_bm64_v2/w13_bm64_v2_bench.hip w13_bm64_v2b/w13_bm64_v2_bench.hip`: only hunk before `// Host harness` is `@@ -32,6 +32,7 @@` adding `#include "w13_bm64_v2_host.hpp"`. All remaining hunks start at `@@ -491,16 +492,11 @@` (host harness only).
- Byte slice from `namespace w13bench {` to `// Host harness` (18,798 bytes): identical SHA-256 `a1cd92be0ebbee5a2e935287d7310187ed260d51a8fa1959a3bff76ef87ad198` in both `v2` and `v2b`. Zero device-kernel lines changed.

### 3. Fresh ISA Audit and x86-64 `llvm-objdump` Verification (on `/tmp/rev-micro20b-a` copy)

`PATH="/usr/lib64/rocm/llvm/bin:$PATH" taskset -c 1 python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 /tmp/rev-micro20b-a/w13_bm64_v2_bench`:

| Kernel | VGPR | SGPR | LDS (B) | WMMA | BPERMUTE | BFI |
|---|---:|---:|---:|---:|---:|---:|
| `flush_kernel` | 8 | 11 | 0 | 0 | 0 | 0 |
| `w13_bm64_kernel<true>` (Arm B) | 154 | 43 | 35072 | 32 | 0 | 0 |
| `w13_bm64_kernel<false>` (Arm A) | 176 | 40 | 52608 | 32 | 0 | 0 |

Result: `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 3, 'images': 1, 'wmma': 64, 'bpermute': 0, 'bfi': 0}`.

x86-64 `llvm-objdump -d -C` on `main()` (`0x14460`) and `timed_run` lambda (`0x16ee0`) confirmed all three required binary fixes directly in machine code:

1. **Pre-check uses `max` single shape before any HIP/device call (`0x144c3..0x144ed`, `0x167e3..0x16809`):**
   - Computes `persistent = (flush_mb << 20) + (arena_experts * 0x3cf000) + 0xdc08` (`3,993,600` per expert + `56,328` for table/sink/d_err/count).
   - Compares `persistent` against `0x9c8dba0` (`164,158,368 = 251,658,240 - 87,499,872`), constant-folding `max_shape` (`M=4096`) to `0x5372460` (`87,499,872 B`).
   - At defaults (`arena_experts=20, flush_mb=64`): `persistent = 147,037,192 B`, `total = 234,537,064 B < 251,658,240 B` (not `300,115,616 B`). Rejects (`jae 0x167e3`) before `hipGetDevicePropertiesR0600@plt` (`0x1450f`) and before any `hipMalloc@plt`.
2. **All 5 persistent `DevBuf` destructors run before leak check and before `{"correct":true}` (`0x1655c..0x166e7`):**
   - Immediately after the Phase 2 loop ends (`0x15590 -> 0x1655c`), `main()` frees and subtracts from `tracker.current` (`(%rsp)`) in reverse declaration order:
     1. `d_err` (`0xc0(%rsp)`, `count * 4`) at `0x1655c..0x1658a`
     2. `flush_sink` (`0x160(%rsp)`, `count * 4`) at `0x1658d..0x165bb`
     3. `flush_buf` (`0x178(%rsp)`, `count * 16`) at `0x165be..0x165ec`
     4. `table` (`0x130(%rsp)`, `count * 144`) at `0x165ef..0x16624`
     5. `arena` (`0x1b0(%rsp)`, `arena_bytes`) at `0x16639..0x16663`
   - Prints the `mem_peak_bytes` / `mem_current_bytes` JSON line (`0x166a6`, format string verified at `.rodata` `0x1671`), destroys `ev_begin` and `ev_end` (`0x166b3`, `0x166c8`), checks `cmpq $0x0, (%rsp); jne 0x16a4a` (`memory leak detected`, verified at `0x189a`), and only then executes `puts("{\"correct\":true}")` (`0x166e0..0x166e7`, verified at `0x1b43`).
3. **`d_err` clear hoisted once per shape before warmup, absent from `timed_run`:**
   - In `main()` at `0x15695..0x156a6` (once per `(m, routing)` shape, strictly before the warmup loop at `0x157a0..0x157b9`): `hipMemsetAsync(d_err.p, 0, 4, 0)`.
   - In `main::'lambda'(bool)::operator()(bool) const` (`0x16ee0..0x170df`): contains only two `hipMemsetAsync` calls, both with `0xA5` (`0x16f0a` for `d.mid.p`, `0x16f30` for `d.mid_scale.p`), followed by `flush_kernel`, `hipEventRecord(ev_begin)`, `launch_kernel`, `hipEventRecord(ev_end)`, `hipEventSynchronize(ev_end)`, `hipEventElapsedTime`, and positive-finite check. Zero `d_err` clears inside `timed_run`.
   - After the warmup and AB/BA loops finish, `0x15bc5..0x15bda` reads `final_err` via `hipMemcpy` D2H and fails (`device error after timing runs`, verified at `0x1e58`) if nonzero.

### 4. Host Unit Tests and Hoststub E2E Matrix (on `/tmp/rev-micro20b-a` copy)

Toolchains: `g++ (GCC) 16.2.1 20261029`, `clang version 23.1.8`.
Sanitizers: `-fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g` with `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1` and `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`. No `-ffp-contract=off` flag used on any build.

| Test Suite / Build | Standalone | Track 1 (`cand-c-v4b-cross`) | Track 2 (`spellbreak-c-v2-cross`) |
|---|---:|---:|---:|
| `test_w13_bm64_v2.cpp` GCC `-O2 -Wall -Wextra -Werror` | 34,311 / 0 | 190,463 / 0 | 190,463 / 0 |
| `test_w13_bm64_v2.cpp` Clang `-O1` ASan+UBSan | 34,311 / 0 | 190,463 / 0 | 190,463 / 0 |
| `test_w13_bm64_v2.cpp` Clang `-O2` ASan+UBSan | 34,311 / 0 | 190,463 / 0 | 190,463 / 0 |
| `test_w13_bm64_v2_host.cpp` GCC `-O2 -Wall -Wextra -Werror` | 121 / 0 | n/a | n/a |
| `test_w13_bm64_v2_host.cpp` Clang `-O1` ASan+UBSan | 121 / 0 | n/a | n/a |
| `test_w13_bm64_v2_host.cpp` Clang `-O2` ASan+UBSan | 121 / 0 | n/a | n/a |

Hoststub end-to-end execution of real `main()` in `w13_bm64_v2_bench.hip` compiled with Clang `-O2 -Wall -Wextra -Werror` ASan+UBSan (`-DW13_HOST_STUB`):
- `--reps 10 --warmup 2 --flush-mb 64`: rc 0, `props=1 mallocs=89 frees=89 launches=156`, `mem_peak_bytes=234534568` (`223.670 MiB`), `mem_current_bytes=0`, `{"correct":true}`.
- `--flush-mb 128`: rc 1, `plan 301645928 B >= 251658240 B`, `props=0 mallocs=0 frees=0 launches=0`.
- `--reps 10x`, `--bogus 1`, `--reps 0`, `--arena-experts 65`: all rc 1, `props=0 mallocs=0 frees=0 launches=0`.
- `W13_STUB_REJECT_LAUNCH=12 --reps 2 --warmup 1` (warmup Arm A error) and `W13_STUB_REJECT_LAUNCH=15 --reps 2 --warmup 1` (rep 0 Arm B error): both rc 1 with `{"error":"device error after timing runs","correct":false}`.
- `--reps 20 --warmup 0`: 12/12 emitted kernel arms preserved non-monotonic chronological `samples_ms` while `median_ms`, `min_ms`, and `max_ms` matched the sorted copy.

### 5. Binary Hygiene and Security Audit

- **Audit depth:** Quick review of all touched host entry points (`parse_bench_options`, `compute_mem_plan`, `MemTracker`, `DevBuf`, `timed_run`) and binary hygiene.
- **Entry points reviewed:** 4/4 CLI options (`--reps`, `--warmup`, `--flush-mb`, `--arena-experts`) plus 2 stub-only test env vars (`W13_STUB_STATS`, `W13_STUB_REJECT_LAUNCH`, excluded from the GPU binary).
- **`strings -a` on `w13_bm64_v2_bench`:** Zero hits for `user`, `/home/`, `/Users/`, `/tmp/`, `/build`, private LAN/Tailscale IPs, or personal hostnames.
- **`readelf -d` on `w13_bm64_v2_bench`:** No `RPATH`, no `RUNPATH`, `FLAGS_1: PIE`, only standard `NEEDED` libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`).
- **`ldd` on `w13_bm64_v2_bench`:** All shared dependencies resolve cleanly under `/lib64/`.

### 6. Performance Integrity (`perf_redflag_scan.py`)

Ran `perf_redflag_scan.py --files` on `w13_bm64_v2_host.hpp` and `w13_bm64_v2_bench.hip` (35 hits: 16 HIGH, 19 CHECK):
- 16 HIGH hits (all in `w13_bm64_v2_bench.hip`):
  - Lines 627, 628, 630, 631, 632, 634, 803, 821, 824: one-time H2D setup outside timed region. **Justified**.
  - Lines 670, 671: `#if defined(W13_HOST_STUB)` CPU stub only; compiled out of the real GPU binary. **False positive for GPU binary**.
  - Lines 711, 712, 713: Phase 1 parity D2H readback before timing. **Justified**.
  - Line 866 (`hipEventSynchronize(ev_end)`): strictly after `ev_end` to measure per-launch event elapsed time. **Justified**.
  - Line 875 (`hipMemcpy(&final_err, ...)`): one-time per-shape post-loop sticky-error check. **Justified**.
- 19 CHECK hits:
  - Line 172 (`atomicCAS`): unchanged cold-path non-finite error latch in device `reject_dev`. **Justified**.
  - Lines 500, 501, 751, 781, 837, 845, 879, 887, 888, 895, 903 (`bench.hip`) and line 148 (`host.hpp`): host JSON/stderr reporting outside timed region. **Justified**.
  - Lines 738, 740 (`hipMalloc`/`hipFree`): one-time persistent and per-shape setup/teardown hooks, never inside `timed_run`. **Justified**.
  - Lines 877, 885, 898 (`FP64_IN_KERNEL`): host `double` arithmetic for GFLOP/TFLOPS/MiB reporting; `audit_isa.py` confirms 0 FP64 instructions in device code. **False positive**.
  - Line 199 (`host.hpp`): comment mentioning `atomicCAS` in pure host header. **False positive**.

## Containment & Cleanup

- Zero modifications to tracked repository files, global configs/skills, or `/workspace/HaloMesh-DSpine-study-20261228/`.
- Zero calls to `hipcc`, `ssh`, `scp`, `cargo`, GPU execution, or `hw-runs/`.
- `/tmp/rev-micro20b-a` deleted and verified absent (`TMP_ABSENT_OK`).
- Report written strictly to untracked `work/review-micro20b-a/REPORT.md`.
