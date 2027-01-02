# LN-REV-MICRO19C: Stage 4 Delta Re-Review (Reviewer A, independent reviewer) of `index_tile16_v2c`

## Verdict

**APPROVE**

`index_tile16_v2c` cleanly closes the host allocation guard gap found in `index_tile16_v2b`. All 16 added lines in `index_tile16_v2_bench.hip` are host-only `if (!f.ok) return false;` guards immediately following `Fixture` construction in `run_edge_suite`, device code and ISA outputs are unchanged from `v2b`, every `Fixture::Fixture` call in compiled x86-64 `run_edge_suite` branches to teardown and `return false` before indexing any buffer when `!f.ok`, and all 261 checks pass under GCC `-O2 -Wall -Wextra -Werror` and Clang `-O2` ASan+UBSan.

## Approved CLI Command

```sh
./index_tile16_v2_bench --m 16,32,64 --n 65536,131072,262144,409600,409647 --reps 10 --warmup 2 --flush-mb 64
```

## What this change does

In `index_tile16_v2b`, 16 of the 18 `Fixture` scopes in `run_edge_suite` did not check `f.ok` before running buffer edits (`f.q[...]`, `f.keys[...]`, `f.weights[...]`, `f.lengths[...]`, `f.table[...]`) or `memcpy` on `f.keys.ptr()`. If a host `HostBuf` allocation failed inside `Fixture`'s constructor, `v2b` would index a null pointer and hit undefined behavior before `run_edge_case` or `DeviceInputs::upload` checked `f.ok`. `index_tile16_v2c` inserts `if (!f.ok) return false;` right after each of those 16 `Fixture` constructions and adds a regression test (`test_edge_suite_bad_alloc_guards`) that injects single-shot `std::bad_alloc` failures across all 5 buffer slots (`query`, `keys`, `weights`, `lengths`, `page_table`).

## Changes and why

| File | What changed vs `index_tile16_v2b` | Why |
|---|---|---|
| `index_tile16_v2_bench.hip` | Insert-only delta: `+16` lines, all identical `if (!f.ok) return false;` in host `run_edge_suite` (lines 1096-1251); `0` lines deleted, `0` device lines touched | Prevent null-pointer indexing / UB if `HostBuf::alloc` fails during `Fixture` setup |
| `test_index_tile16_v2.cpp` | Added `idx16_test` single-shot `operator new[]` fault injector, deterministic mock D2H stub for `run_edge_suite`, and `test_edge_suite_bad_alloc_guards` (baseline + 5 buffer slots) | Prove `run_edge_suite` cleanly aborts with balanced `MemTracker` and HIP alloc/free counts on allocation failure |
| `index_tile16_v2_bench` | Rebuilt binary incorporating the 16 host guards; extracted AMDGPU `.text` disassembly and ELF notes match `v2b` identically | Ship guarded host binary without altering device kernels |
| `index_tile16_v2_vs_cand_c_v4b.patch` | Byte-identical to `v2b` (`cmp -s`) | No kernel/patch delta |
| `index_tile16_v2_spec.hpp` | Byte-identical to `v2b` (`cmp -s`) | No spec delta |
| `mock_hip/hip/hip_runtime.h` | Byte-identical to `v2b` (`cmp -s`) | No mock HIP delta |

## Verification Evidence (all commands pinned via `taskset -c 11`)

### 1. SHA-256 Integrity and File Modes (`START == END == PINNED`)

Locked target: `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/index_tile16_v2c/`

`sha256sum -c SHA256SUMS` passed `6/6 OK` at both START and END, and `stat -c "%a %n"` confirmed exact modes:

| File | Mode | START == END == PINNED SHA-256 |
|---|---|---|
| `index_tile16_v2_bench` | `0555` | `962199c7bf5f3e7c4284959bda4b50252f631f43d352f4e0df526df2b6908d2b` |
| `index_tile16_v2_vs_cand_c_v4b.patch` | `0444` | `0f31eb85550c0c9ae8b3eeb08ddd06aa4cfcc3430639b030af3cfbf292a23c90` |
| `index_tile16_v2_spec.hpp` | `0444` | `711b41d254b4f8fd5d731251e73e14134256e03fac0d240890adacb351501cb7` |
| `index_tile16_v2_bench.hip` | `0444` | `37ffdc60839d643f77e1756080436f719911bbc33ac8bcd25735798f0471c7df` |
| `test_index_tile16_v2.cpp` | `0444` | `752f6739efc125128b35f0c748a006f782e6c9604d5be5211b2b8597ffa5915f` |
| `mock_hip/hip/hip_runtime.h` | `0444` | `984870ec771b54b8b3c2aef8a8b58eabdd68504d605a7914eee8baeec74d07d3` |

### 2. Delta Audit vs `index_tile16_v2b`

- `cmp -s` confirmed `index_tile16_v2_vs_cand_c_v4b.patch`, `index_tile16_v2_spec.hpp`, and `mock_hip/hip/hip_runtime.h` are byte-identical to `v2b`.
- `diff -u` on `index_tile16_v2_bench.hip` vs `v2b` produced `16` added lines (`        if (!f.ok) return false;`) and `0` deleted lines.
- All device code in `index_tile16_v2_bench.hip` ends at line 709 (`bench_flush_kernel`, with `arm_a` and `arm_b` kernels ending at line 512); all 16 added lines fall between lines 1096 and 1251 inside host-only `run_edge_suite`.
- Full context check of every `Fixture` construction in `index_tile16_v2_bench.hip` (21 source call sites total):
  - 18 in `run_edge_suite` (2 pre-existing guards at lines 1108/1131 + 16 new guards): all 18 guard immediately on `!f.ok` before any buffer fill or edit.
  - 3 outside `run_edge_suite` (lines 1449 `run_sweep_parity`, 1509 `run_unsliced_case`, 1629 `run_timing`): all 3 call only `f.fill_flat(...)` (which self-guards with `if (!ok) return;`) and immediately check `if (!f.ok) return false;` before `in.upload(f, ...)` (which also checks `if (!f.ok) return false;`). Zero unchecked `f.*` accesses remain.

### 3. ISA Audit, AMDGPU Diff, and x86-64 Disassembly (on `/tmp/rev-micro19c-a` copy)

- Fresh `python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 /tmp/rev-micro19c-a/index_tile16_v2_bench` (with `/usr/lib64/rocm/llvm/bin` on `PATH`):
  - `10 14 1024 0 0 0 idx16_bench::bench_flush_kernel(...)`
  - `111 40 27072 8 0 12 void idx16_bench::arm_a::index_tile<16u, false, true, 1u, unsigned int*, unsigned int*>(...)`
  - `144 39 19392 8 0 24 void idx16_bench::arm_b::index_tile_v2<16u, false, true, 1u, unsigned int*, unsigned int*>(...)`
  - `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 3, 'images': 1, 'wmma': 16, 'bpermute': 0, 'bfi': 36}`
  - Exact match to `audit.log` (which differs from `v2b/audit.log` only in the build directory path string).
- Extracted AMDGPU `gfx1151` code object comparison vs `v2b`: `llvm-objdump -d --mcpu=gfx1151` `.text` disassembly has 0 instruction differences (only the input filename header line differs) and `llvm-readelf -n` ELF notes have 0 diff lines.
- x86-64 `objdump -d` on `_ZN11idx16_bench14run_edge_suiteERNS_10MemTrackerEP12ihipStream_t` (`984` lines):
  - Enumerated all `21` `Fixture::Fixture(...)` call sites (17 single blocks + 4 unrolled `sources` loop iterations).
  - 20/21 sites (`#1`..`#20`) immediately test `0xe8(%rsp)` (`f.ok`) via `cmpb $0x1, 0xe8(%rsp); jne ed9d` (17 sites) or `cmpb $0x0, 0xe8(%rsp); je ed9d` (3 sites at `0xe7f4`, `0xe996`, `0xec04`), where `0xed9d` calls `Fixture::~Fixture()`, executes `xor %eax,%eax`, and returns `false` before any buffer indexing.
  - Site `#21` (`0xed47`, final `rows_m17_two_row_blocks` block) clears `%ebp` at `0xed2e` (`xor %ebp,%ebp`) before the constructor call, immediately tests `cmpb $0x1, 0xe8(%rsp); jne ed8f`, and at `0xed8f` calls `Fixture::~Fixture()`, moves `%ebp` (`0`) into `%eax`, and jumps to epilogue `0xeda9` (`ret`) without touching any fixture buffer.
  - Result: 21/21 compiled `Fixture` call sites in `run_edge_suite` verified safe.

### 4. Host Unit and Sanitizer Tests (on `/tmp/rev-micro19c-a` copy)

- GCC (`g++ (GCC) 16.2.1 20261029`):
  - `g++ -std=c++20 -O2 -Wall -Wextra -Werror test_index_tile16_v2.cpp -o test_gcc && ./test_gcc`
  - Result: exit `0`, `EDGE_ALLOC_GUARDS slots=5 injected=5 null_edits=0`, `SUMMARY checks=261 failures=0 verdict=PASS`.
- Clang (`clang version 23.1.8`) ASan+UBSan:
  - `clang++ -std=c++20 -O2 -Wall -Wextra -Werror -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer test_index_tile16_v2.cpp -o test_clang_san && ./test_clang_san`
  - Result: exit `0`, `EDGE_ALLOC_GUARDS slots=5 injected=5 null_edits=0`, `SUMMARY checks=261 failures=0 verdict=PASS`, 0 ASan/UBSan/LSan diagnostics.
- Clang syntax check on `.hip`:
  - `clang++ -x c++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror -DIDX16_HOST_MOCK_ONLY -I mock_hip index_tile16_v2_bench.hip`
  - Result: exit `0`, 0 warnings (`SYNTAX_ONLY_OK`).
- RED verification (confirming the new test catches `v2b` without the guards):
  - Compiled `v2c`'s `test_index_tile16_v2.cpp` against `v2b`'s `index_tile16_v2_bench.hip` under Clang ASan+UBSan in `/tmp/rev-micro19c-a/red_v2b`.
  - Result: exit `1` on the first injected slot (`HostBuf alloc(34816) failed`), firing UBSan `runtime error: applying non-zero offset 6932 to null pointer`.

### 5. ELF Hygiene and PII Check

- `strings -a index_tile16_v2_bench`: `0` hits for `user` (and `0` hits for `/home/` or `/Users/`).
- `readelf -d index_tile16_v2_bench`: `0` `RPATH` or `RUNPATH` entries. Standard `NEEDED` libraries only (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`), `FLAGS_1: PIE`.

## Engine Performance Integrity

- Slowdown scan: `0` device lines modified, `0` timing loop lines modified, AMDGPU `.text` disassembly and `audit_isa.py` resource counts (`144/39/19392/8`, `111/40/27072/8`, `10/14/1024/0`, 0 spills/scratch/FP64) are identical to `v2b`.
- No syncs, blocking copies, allocations, locks, logging, or silent fallbacks added to any hot path.
- Not verified in this review (prohibited by containment): on-GPU timing run (deferred to approved cluster execution using the CLI command above).

## Findings

- **Blocking:** None.
- **Should fix:** None.
- **Nits:** None.

## Containment and Cleanup

- All shell commands ran pinned to CPU 11 (`taskset -c 11`, verified `pid ... affinity list: 11`).
- No forbidden tools (`hipcc`, `ssh`, `scp`, `cargo`, GPU runs) were invoked, and `hw-runs/` was untouched.
- Locked directory `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/index_tile16_v2c/` was not modified (`START == END == PINNED`).
- `/tmp/rev-micro19c-a` was deleted and verified absent (`TMP_ABSENT_OK`).
- Report written strictly to untracked `work/review-micro19c-a/REPORT.md`.
