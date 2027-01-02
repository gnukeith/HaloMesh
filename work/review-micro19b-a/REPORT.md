[Local workflow details omitted.]

**Verdict: APPROVE**

**Approved CLI command:**
```bash
./index_tile16_v2_bench --m 16,32,64 --n 65536,131072,262144,409600,409647 --reps 10 --warmup 2 --flush-mb 64
```

## What this change does
`index_tile16_v2b` fixes all five host-harness defects raised during Stage 4 review of `index_tile16_v2` without touching a single device kernel line. The host harness now charges the strict `< 240 MiB` budget before allocating host buffers, pre-validates every requested shape across all four simultaneous host+device lifetimes before opening a HIP stream, runs unsliced `grid.y > 1` GPU parity (`m=17` and `m=32`), uses distinct Arm A (`0xA5`) and Arm B (`0x5A`) poison bytes so shared missing stores cannot cancel out, enforces strict ASCII decimal CLI parsing, drops dead `DevBuf::copy_to`, and turns HIP cleanup errors into a sticky gate failure.

## Changes and why
| Area / file | What changed | Why |
|---|---|---|
| `index_tile16_v2_vs_cand_c_v4b.patch` | Unchanged (byte-identical to v2) | Preserves cleared kernel patch |
| `index_tile16_v2_spec.hpp` | Unchanged (byte-identical to v2) | Preserves cleared CPU bit-exact oracle |
| `index_tile16_v2_bench.hip` | Host-only fixes: `HostBuf` pre-charge via `unique_ptr<T[]>`, exact 4-lifetime `shape_peaks`/`precheck_shape` + early `validate_requested_shapes`, unsliced `{17,131}`/`{32,4096}` parity, `kPoisonA=0xA5`/`kPoisonB=0x5A`, strict `parse_u32_span`, removed `DevBuf::copy_to`, sticky `hip_cleanup_errors()` gate, `#ifndef IDX16_BENCH_NO_DEVICE` mock include guard | Closes all 5 v2 host-harness findings while leaving all 3 GPU kernels untouched |
| `test_index_tile16_v2.cpp` | Added 5 host-harness test sections (231 total checks) | Verifies budget order, exact precheck boundaries, distinct poison, strict CLI grammar, unsliced grid math, and cleanup failure gating |
| `mock_hip/hip/hip_runtime.h` | Added host-only mock header for GCC/Clang unit tests | Allows testing the real host harness under GCC and Clang ASan+UBSan without HIP |
| `index_tile16_v2_bench` | Rebuilt binary with fixed host harness and identical gfx1151 kernel ISA | Ships the verified fixes |

## Findings
- **Blocking:** None.
- **Should fix:** None.
- **Informational (non-blocking):**
  1. `index_tile16_v2_bench` is built `with debug_info, not stripped`. Verified via `strings -a` and `readelf -p .debug_str` that zero personal usernames, `/home/`, or `/tmp/` paths appear anywhere in the binary or debug strings.
  2. `run_timing` holds two small `std::vector<float>` timing arrays (`ta`, `tb`) outside `MemTracker`; with `--reps` capped at `10000`, worst-case untracked timing vectors are 80 KiB (0.08 MiB) compared to 26.9 MiB headroom on the default sweep (peak 213,091,208 B vs 251,658,240 B limit).

## Checklist Evidence

### 1. Pinned SHA-256 (`START == END == PINNED`) and file modes
Target directory: `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/index_tile16_v2b/`

| File | Mode | Bytes | SHA-256 (`START == END == PINNED`) | `SHA256SUMS` |
|---|---:|---:|---|---|
| `index_tile16_v2_bench` | `0555` | 106,512 | `9bf2b6752a0808d00abc3ab982ceafed8562a343e7af0d70243368d34d229dd5` | OK |
| `index_tile16_v2_vs_cand_c_v4b.patch` | `0444` | 11,229 | `0f31eb85550c0c9ae8b3eeb08ddd06aa4cfcc3430639b030af3cfbf292a23c90` | OK |
| `index_tile16_v2_spec.hpp` | `0444` | 26,117 | `711b41d254b4f8fd5d731251e73e14134256e03fac0d240890adacb351501cb7` | OK |
| `index_tile16_v2_bench.hip` | `0444` | 69,794 | `27a32a42b00f3fad44a1cf4094e37d85e715cf0b7fd2481faceb8b60a6bedec7` | OK |
| `test_index_tile16_v2.cpp` | `0444` | 41,741 | `3428f55d89d5d4205317301d32cd1530547d7b59ab07b43eb65970da4cadc4f5` | OK |
| `mock_hip/hip/hip_runtime.h` | `0444` | 5,333 | `984870ec771b54b8b3c2aef8a8b58eabdd68504d605a7914eee8baeec74d07d3` | OK |

Programmatic end-of-run check confirmed `ALL_6_PINNED_SHA_AND_MODES_EXACT_MATCH=OK` and `sha256sum -c SHA256SUMS` passed 6/6.

### 2. Byte-identity vs `index_tile16_v2` and zero device line changes
- `cmp -s` confirmed `index_tile16_v2_vs_cand_c_v4b.patch` (`PATCH_IDENTICAL=YES`) and `index_tile16_v2_spec.hpp` (`SPEC_IDENTICAL=YES`) are byte-identical to `index_tile16_v2/`.
- Byte comparison of all four device code segments in `index_tile16_v2_bench.hip` vs v2 confirmed zero device lines changed:
  - Shared device helpers (`Bytes` through `exchange`): 4,142 bytes, identical (`sha256=3244fd7bab7901b21623e90ed71e366449d88f11affc6ef7526caf610e2666c0`).
  - `namespace arm_a`: 5,914 bytes, identical (`sha256=9543e2078bdb6c3cb528a4220f5b235688acc5a5851b4a28f5f9aa814225f33b`).
  - `namespace arm_b`: 8,756 bytes, identical (`sha256=20787ed45a589bb52927ff1e798c15ed61094f1f57ecce82d1cf9202bed0b6a3`).
  - `bench_flush_kernel`: 679 bytes, identical (`sha256=306cfb43e1cce84bc25b24e465304582d8e45815b45cbc438cda95cf1ab85d05`).
- Only preprocessor guards (`#ifndef IDX16_BENCH_NO_DEVICE` / `#endif`) were wrapped around the device sections for host-mock unit compilation.
- Extracted `gfx1151` device offload bundle disassembly (`llvm-objdump -d`) showed zero instruction differences vs v2 across all three kernels.

### 3. Fresh ISA audit and x86-64 disassembly verification
Ran `audit_isa.py -v gfx1151` strictly on the `/tmp/rev-micro19b-a/index_tile16_v2_bench` copy with `/usr/lib64/rocm/llvm/bin` on `PATH`:
- `bench_flush_kernel`: `10 VGPR / 14 SGPR / 1024 LDS / 0 WMMA / 0 BPERMUTE / 0 BFI`
- `arm_a::index_tile<16u, false, true, 1u, ...>`: `111 VGPR / 40 SGPR / 27072 LDS / 8 WMMA / 0 BPERMUTE / 12 BFI`
- `arm_b::index_tile_v2<16u, false, true, 1u, ...>`: `144 VGPR / 39 SGPR / 19392 LDS / 8 WMMA / 0 BPERMUTE / 24 BFI`
- Summary: `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 3, 'images': 1, 'wmma': 16, 'bpermute': 0, 'bfi': 36}`.
- Diff against `audit.log` (path normalized): `AUDIT_MATCHES_LOG=YES`.

Verified x86-64 disassembly of `/tmp/rev-micro19b-a/index_tile16_v2_bench` via `llvm-objdump -d`:
- **`HostBuf<T>::alloc` charge-before-allocate ordering (all 3 instantiations):**
  - `HostBuf<unsigned char>::alloc` (`0x15c70`): checks `nbytes > 0xeffffff` (`0x15ccb`) and `cur >= 0xf000000 - nbytes` (`0x15cd4..0x15cdf`), updates `tr.cur` and `tr.peak` (`0x15ce1..0x15ced`), and only then invokes `operator new[]@plt` (`0x15cf9`) and `memset@plt` (`0x15d09`). Exception handler (`0x15d99..0x15dee`) subtracts `nbytes` from `tr.cur` and returns `false`.
  - `HostBuf<unsigned int>::alloc` (`0x151c0`) and `HostBuf<float>::alloc` (`0x15e00`): guard `count > SIZE_MAX/4` (`shrq $0x3e`), enforce `< 0x0f000000` and update `tr.cur`/`tr.peak` (`0x15253..0x1525f` and `0x15e93..0x15e9f`) strictly before `operator new[]@plt` (`0x1526b` and `0x15eab`), with identical catch-block rollback.
- **`precheck_shape` (`0x0f730`), `validate_requested_shapes` (`0x0f7e0`), and `main` (`0x13396..0x134d9`, `0x136d9..0x1370e`):**
  - `precheck_shape` computes exact `I = 2308*m + 68*n` (`imulq $0x904`), `L = 4*m`, `W = 4*(n + ((n+7)>>3))`, `F = max(16, flush_mb << 20) + 4`, takes max of all 4 simultaneous lifetimes via `cmovaq`, and returns `peak < 0x0f000000` (`setb %al`).
  - `main` calls `parse_options` (`0x133a0`), then immediately runs inlined `validate_requested_shapes` (`0x133ad..0x134bb`). Any `(m, n)` with peak `>= 0x0f000000` jumps directly to `0x136d9` (prints `SIZE_BUDGET FAIL` and returns `1`) BEFORE `hipStreamCreate@plt` (`0x134d9`) or any `HostBuf`/`DevBuf` allocation.
  - Dynamic confirmation via host-mock executable compiled with `-DMOCK_TRAP_ALLOC` (aborts if `hipMalloc` is ever entered):
    - `--m 54500 --n 1`: exit `1`, `SIZE_BUDGET FAIL M=54500 N=1 estimated=318899004 limit=251658240`, zero allocations.
    - `--m 94 --n 444746 --flush-mb 0`: exit `1`, `estimated=251658240` (exact boundary rejected).
    - `--m 16 --n 65536 --flush-mb 256`: exit `1`, `estimated=277647500`.

### 4. Host-harness fix verification (source + binary disassembly)
- **Unsliced `grid.y > 1` GPU parity:** `main` calls `run_unsliced_case(17, 131, ...)` (`0x13505..0x13512`) and `run_unsliced_case(32, 4096, ...)` (`0x13524..0x13531`) between `run_edge_suite` and `run_sweep_parity`. `launch_arm_a` (`0xc2f9..0xc30f`) and `launch_arm_b` pass `grid.x = (p.n + 63) >> 6` and `grid.y = (p.m + 15) >> 4` with unrebased `p.m`, launching `grid=(3,2)` for `m=17` and `grid=(64,2)` for `m=32`. Both arms write separate buffers, compare raw words with `parity_words_match`, and run `validate_slice` on both.
- **Distinct poison bytes:** `kPoisonA = 0xA5` and `kPoisonB = 0x5A` confirmed in source and binary disassembly of both `parity_shape` (`0xd451`/`0xd4a2` `movl $0xa5`, `0xd580`/`0xd59b` `movl $0x5a`) and `run_unsliced_case` (`0x118bb`/`0x118f1` `movl $0xa5`, `0x1198c`/`0x119ba` `movl $0x5a`).
- **Strict decimal CLI parser:** `parse_u32_span` (`0x0ee20`) accepts only ASCII `'0'..'9'` (`leal -0x3a(%r9), %r10d; cmpb $-0xa, %r10b; jb fail`) and checks `v > max_value` per digit. Mock CLI runs rejected `" 16"`, `"+16"`, `"-16"`, `"16x"` with exit code `2`.
- **Removed unused `DevBuf::copy_to`:** `grep` on source files and `nm -C` / `strings -a` on binary returned zero occurrences (`ZERO_COPY_TO_IN_SOURCES`, `ZERO_COPY_TO_IN_BINARY`).
- **Surfaced HIP cleanup failures:** Disassembly confirmed `DevBuf::~DevBuf` (`0x14242`), `EventGuard::~EventGuard` (`0x15743`), and `StreamGuard::~StreamGuard` (`0x15863`) all increment `hip_cleanup_errors()::count` (`0x194c4`) on non-zero return while continuing teardown. `main` calls `hipStreamDestroy` explicitly (`0x13599`) before loading `0x194c4` (`0x135d4`), folding `count == 0` into the final pass predicate (`0x135dc..0x135e3`), printing `HIP_CLEANUP FAIL count=%d` (`0x137fe`) if nonzero, and returning `1`.

### 5. Unit tests, sanitizers, and binary hygiene
Executed on `/tmp/rev-micro19b-a` copy (CPU 11):
- **GCC** (`g++ -std=c++20 -O2 -Wall -Wextra -Werror test_index_tile16_v2.cpp`): 0 warnings, `SUMMARY checks=231 failures=0 verdict=PASS`.
- **Clang ASan+UBSan** (`clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer test_index_tile16_v2.cpp` with `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`): 0 warnings, 0 sanitizer/leak diagnostics, `SUMMARY checks=231 failures=0 verdict=PASS`.
- **Full-file Clang host syntax check** (`clang++ -x c++ -std=c++20 -O2 -Wall -Wextra -Werror -fsyntax-only -DIDX16_HOST_MOCK_ONLY index_tile16_v2_bench.hip`): `CLANG_FULL_SYNTAX_OK`.
- **Approved CLI parsing and precheck check:** Confirmed `parse_options` and `validate_requested_shapes` accept `--m 16,32,64 --n 65536,131072,262144,409600,409647 --reps 10 --warmup 2 --flush-mb 64` (all 15 shapes, max peak 213,091,208 B < 251,658,240 B).
- **Binary hygiene (`index_tile16_v2_bench`):**
  - `strings -a`: `0` `user`, `0` `/home/`, `0` `/tmp`.
  - `readelf -p .debug_str`: `ZERO_MATCHES_IN_DEBUG_STR` for usernames, `/home/`, `/Users/`, `/tmp/`, or email `@`.
  - `readelf -d`: PIE executable, 5 standard `NEEDED` libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`), zero `RPATH`/`RUNPATH`.
  - `ldd`: all shared libraries resolved cleanly from `/lib64/`.
  - Source PII/secret scan across all 5 source files: `ZERO_PII_IN_SOURCES`.

## Security Audit Coverage
- **Depth:** Quick pre-deploy review of touched host-harness entry points and binary artifacts.
- **Entry points reviewed:** 1/1 (`main` -> `parse_options`: `--m`, `--n`, `--reps`, `--warmup`, `--flush-mb`, `--help`/`-h`).
- **Checks applied:** Input validation, integer overflow (`count > SIZE_MAX / sizeof(T)` and 64-bit `shape_peaks`), resource exhaustion/OOM (`< 240 MiB` enforced before allocation and before HIP stream init), teardown error handling, secrets/PII hygiene.
- **Skipped sections (N/A):** Auth/authz, SQL/command/XSS/SSRF/path traversal (no network, database, shell exec, or file paths opened by the benchmark binary).
- **Findings:** 0 Critical, 0 High, 0 Medium, 0 Low.

## Engine Perf Integrity Slowdown Scan
Ran `perf_redflag_scan.py --files` on the 5 source files in `/tmp/rev-micro19b-a`:
- Result: 114 hits (25 HIGH, 89 CHECK) across 4 files; **0 hits** in `index_tile16_v2_vs_cand_c_v4b.patch`.
- Triage: **All 114 hits Justified.** Every `HOST_SYNC` / `BLOCKING_COPY` / `ALLOC_IN_PATH` / `LOGGING_IN_PATH` hit is in host setup, parity readback, warmup/event completion outside the timed kernel window, diagnostic error paths, unit tests, or mock HIP stubs. Every device hit (`atomicCAS`, `#pragma unroll 1`, `__syncthreads()`) is inside the byte-identical v2 kernels already cleared by ISA audit.
- **Not verified here:** GPU runtime execution and live `gfx1151` speedup/parity numbers (explicitly forbidden under dev-machine containment; cleared to run on target GPU with the approved CLI command).

## Containment and Cleanup Proof
- Every shell command executed under `taskset -c 11` (verified `current affinity list: 11`).
- Zero invocations of `hipcc`, `ssh`, `scp`, `cargo`, GPU execution, or `hw-runs/`.
- Zero writes to tracked repo files, global configs/skills, or `/workspace/HaloMesh-DSpine-study-20261228/`.
- Temporary working copy `/tmp/rev-micro19b-a` deleted and verified absent (`TMP_ABSENT_OK`).
- End SHA-256 and file modes re-verified identical to start and pinned values.
