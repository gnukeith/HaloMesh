# Stage 4 Re-Review Report: `index_2049_v2` (LN-REV-MICRO15B)

- **Reviewer:** Independent Stage 4 Re-Review (Reviewer A, an independent reviewer)
- **Target directory (`0555`):** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/index_2049_v2/`
- **Prior directory (`0555`):** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/index_2049/`
- **Verdict:** **APPROVE**

## What this change does

`index_2049_v2` updates only `index_2049_bench.hip` and rebuilds `index_2049_bench` to fix all four harness defects raised against v1 (`LN-REV-MICRO15` / `LDU-REV-MICRO15`). The specification, HIP kernels, embedded `gfx1151` device fatbin, and host unit test suite are byte-identical to v1. Every fix is verified in both the `diff -u` source and the x86-64 disassembly of a temporary copy of the compiled `index_2049_bench` binary.

## Changes and why

| Area / file | What changed | Why |
|---|---|---|
| `index_2049_bench.hip:115-124` (`HostBuf::alloc`) | Checks `count > SIZE_MAX / sizeof(T)` and calls `tr.add(req)` before `data.assign(count, T{})`. | Prevents over-budget or overflowing host allocations from occurring before the 240 MiB cap rejects them. |
| `index_2049_bench.hip:196,628` (`parity_case`, `run_sweep`) | Scales `d_scratch.alloc` by `size_t(m) * idx2049::baseline_scratch_words(n)`. | Fixes out-of-bounds GPU writes in the multi-row (`m > 1`, `n > 16384`) baseline radix path. |
| `index_2049_bench.hip:210-256` (`parity_case`) | Adds `0xA5` `hipMemsetAsync` poisoning (checked via `check_hip`) on `d_block_max`, `d_out_scores`, `d_out_idx`, and `d_scratch` before each respective parity launch. | Stops stale device output or scratch data from masking missed writes across consecutive parity passes. |
| `index_2049_bench.hip:693-698` (`run_sweep`) | Reads `d_err` back into a fail-closed `sweep_err` (`kInvalidArgument`) after the timed loop and aborts if `sweep_err != kOk`. | Ensures `correct=1` is never printed if any warmup or timed sweep launch records a device runtime error. |
| `index_2049_spec.hpp`, `index_2049_gfx1151.hip`, `test_index_2049.cpp` | Unchanged (verified byte-identical to v1 via `cmp`). | Preserves the audited math contract, wave32 kernels, and host tests untouched. |

## Verdict

**APPROVE.** All four v1 findings (Blocking #1, Blocking #2, Should-Fix #3, Should-Fix #4) are cleanly fixed in `index_2049_bench.hip` and confirmed in the compiled `index_2049_bench` binary. No new blocking defects, hot-path regressions, ISA violations, or privacy leaks were introduced. Ready for silicon parity and timing using the safe CLI command below.

## Checklist verification (all run on CPU 0 via `taskset -c 0`)

### 1. Pinned SHA-256 integrity, permissions, and v1 byte-identity

Directory `index_2049_v2` has mode `0555`; `index_2049_bench` has mode `0555`; all four source files have mode `0444`. Start SHA-256 == End SHA-256 == Pinned SHA-256 for all 5 files (`sha256sum -c SHA256SUMS` passed 5/5 OK):

| File | Mode | Start == End == Pinned SHA-256 | v1 comparison |
|---|---|---|---|
| `index_2049_bench` | `0555` | `3a67365b7ac0bc504a6a11fe6b583b80b0694b3da4cdec1a449871112aba3db1` | Rebuilt for v2 host fixes; `.hip_fatbin` (`65,656 B`, SHA-256 `73fbcb59717f9cb969cb90090a12bf5c68dec3203018483da8933ce2b91dbb0d`) is byte-identical to v1 |
| `index_2049_spec.hpp` | `0444` | `125197d75a3e8ae08584982bd8759a4007eb7de8b13a3371116647966f48c3bf` | Byte-identical (`cmp -s`) |
| `index_2049_gfx1151.hip` | `0444` | `50e0401e96992a03c16bd67510d31f6c09e628ca250ad18f49f33b921c42fc9f` | Byte-identical (`cmp -s`) |
| `index_2049_bench.hip` | `0444` | `31904426f01678f9503dd4229fcf6b408864710480258532ffc60ffb5f2042f2` | 5 targeted hunks verified via `diff -u` |
| `test_index_2049.cpp` | `0444` | `1eed63286e84edefcc55f2a3bc750d0902d217202024a5d9f25cab77bdaa92e2` | Byte-identical (`cmp -s`) |

### 2. Verification of all 4 v1 findings (source + x86-64 disassembly of `/tmp` copy)

1. **Blocking #1 (`d_scratch` multi-row sizing): FIXED & VERIFIED**
   - Source: `index_2049_bench.hip:196` (`parity_case`) and `index_2049_bench.hip:628` (`run_sweep`) both pass `size_t(m) * idx2049::baseline_scratch_words(n)` to `d_scratch.alloc`. These are the only two `d_scratch` allocation sites, and the stride matches `2u + tiles * 256u` in `index_2049_gfx1151.hip:531,554,586,611,650`.
   - Binary (`objdump -dC`):
     - `parity_case` (`0x16d74..0x16d98`): computes `(((n + 0x3ff) >> 2) & 0x3fffff00) | 2` into `%edx` (`baseline_scratch_words(n)`), then `0x16d89: imul %r12, %rdx` (`size_t(m)` in `%r12`), then calls `DevBuf<unsigned int>::alloc` (`0x21fa0`).
     - `run_sweep` (`0x1ff87..0x1ffb3`): loads `m` (`0x44(%rsp)`) into `%eax` and `n` (`0x48(%rsp)`) into `%edx`, computes `baseline_scratch_words(n)` into `%edx`, then `0x1ffa2: imul %rax, %rdx`, then calls `DevBuf<unsigned int>::alloc` (`0x21fa0`).
   - Memory budget check with multi-row scratch: at `n=409647, m=9, flush_mb=64`, `d_scratch` is `3.524 MiB` and exact peak tracked memory during `run_sweep -> parity_case` is `110.100 MiB` (`115,447,976 B`); at `n=524288, m=9, flush_mb=64`, peak is `122.774 MiB` (`128,737,528 B`); at `n=409647, m=9, flush_mb=128`, peak is `174.100 MiB` (`182,556,840 B`). All stay well under the `240 MiB` cap (`kMemLimit`).

2. **Blocking #2 (`0xA5` device buffer poisoning in `parity_case`): FIXED & VERIFIED**
   - Source: `index_2049_bench.hip:210-256` defines `poison(ptr, nbytes, what)` calling `check_hip(hipMemsetAsync(ptr, 0xA5, nbytes, stream), what)` and invokes it on all 9 target buffers before their respective launches:
     - `block_max_extract`: `d_block_max` (line 220)
     - `select_2048_full`: `d_out_scores`, `d_out_idx`, `d_scratch` (lines 229-231)
     - `select_2048_shortlist`: `d_out_scores`, `d_out_idx` (lines 241-242; preserves `d_block_max` input from extract)
     - `select_2048_e2e`: `d_block_max`, `d_out_scores`, `d_out_idx` (lines 252-254)
   - Traced `baseline_histogram_kernel` and `baseline_cutoff_kernel` at `shift == 24u`: neither reads pre-existing `state[0]`, `state[1]`, or histogram words before overwriting them, so `0xA5` scratch poisoning is both safe and catches any uninitialized-scratch bug.
   - Binary (`objdump -dC`): poison lambda at `0x18400` executes `mov $0xa5, %esi; call hipMemsetAsync@plt`, checks `eax != 0`, logs via `hipGetErrorString`/`fprintf` on failure, and returns `false`. All 9 call sites (`0x16f30`, `0x16fff`, `0x17022`, `0x1704b`, `0x17140`, `0x17163`, `0x1725e`, `0x17281`, `0x172a4`) pass the expected `.rodata` labels (`0x21f0`, `0x2049`, `0x2315`, `0x1c05`, `0x25c3`, `0x2712`, `0x1f3a`, `0x247f`, `0x2071`) and branch to failure cleanup if `al == 0`. None of these calls occur inside the timed `run_sweep` loop.

3. **Should-Fix #3 (`HostBuf::alloc` overflow + pre-allocation budget check): FIXED & VERIFIED**
   - Source: `index_2049_bench.hip:115-124` checks `count > std::numeric_limits<size_t>::max() / sizeof(T)` and `tr.add(req)` before calling `data.assign(count, T{})`, setting `bytes = req` and `tracker = &tr` afterward.
   - Binary (`objdump -dC`): both `HostBuf<float>::alloc` (`0x22240`) and `HostBuf<unsigned int>::alloc` (`0x22120`) test `count >> 62` (`shr $0x3e, %rax` at `0x2229b` / `0x2217b`) and check `req` + `tr.cur` against `0xf000000` (`240 MiB`) before invoking `std::vector::_M_fill_assign` (`0x222e9` / `0x221c9`).

4. **Should-Fix #4 (`run_sweep` post-loop `d_err == kOk` check): FIXED & VERIFIED**
   - Source: `index_2049_bench.hip:693-698` initializes `sweep_err = idx2049::kInvalidArgument`, copies `d_err` back via `d_err.copy_to(&sweep_err, 1)` after all timed reps complete, and prints `"sweep runtime error n=%u m=%u err=%u\n"` and returns `false` if `sweep_err != idx2049::kOk` (before `correct=1` is printed). `d_err` is zeroed once before precompute/warmup/timed reps (`line 633`), and device `reject()` is strictly sticky (`0 -> code` or `kNonfinite -> kInvalidArgument`), so any runtime error across precompute, warmup, or timed reps is caught.
   - Binary (`objdump -dC`): `0x2046f` initializes `0x4c(%rsp)` to `1`, `0x20489` calls `DevBuf<unsigned int>::copy_to`, `0x20496..0x2049e` tests `sweep_err != 0` and branches to `0x20f88` (`fprintf` with `.rodata` `0x2495` and `false` return) before median calculation and CSV output.

### 3. ISA audit, dynamic links, privacy, and slowdown scan

- **ISA audit (`PATH=/usr/lib64/rocm/llvm/bin:$PATH python3 .../kernels/tests/audit_isa.py -v gfx1151 /tmp/rev-micro15b/index_2049_bench`):**
  - **PASS:** `10` kernels, `1` image, `gfx1151`, `wave32`, `0` VGPR/SGPR spills, `0` scratch (`private_segment_fixed_size = 0`, `uses_dynamic_stack = false`), `0` FP64, `0` WMMA, `12` `ds_bpermute_b32`, `0` `v_bfi_b32`.
  - Peak resources: `52` VGPR (`select_2048_shortlist_kernel`), `25,692 B` LDS (`select_2048_full_cta_kernel` and `select_2048_shortlist_kernel`; `2 x 25,692 = 51,384 B <= 64 KiB`).
  - Zero cooperative kernel launches (`hipLaunchCooperativeKernel` absent from `nm -C` and `strings`).
- **Dynamic linkage (`ldd` on `/tmp` copy):** standard system libraries only (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libelf.so.1`, `libdrm.so.2`, `libnuma.so.1`, `libz.so.1`, `libzstd.so.1`).
- **Privacy / PII scan (`strings`, `readelf -p .comment -p .debug_str -p .debug_line_str`, fatbin byte scan, and grep across all 4 source files):** 0 hits for `/home/`, `/Users/`, personal usernames, emails, private LAN IPs, or VPN IPs.
- **Slowdown scan (`perf_redflag_scan.py` on v2 `index_2049_bench.hip`, diff-scoped hits):**
  - `d_err.copy_to(&sweep_err, 1)` (`index_2049_bench.hip:694`): **Justified** (4-byte readback executed once per shape after the timed loop ends).
  - `std::fprintf(stderr, "sweep runtime error ...")` (`index_2049_bench.hip:696`): **Justified** (cold error-abort path outside the timed loop).
  - `hipMemsetAsync(..., 0xA5, ...)` (`index_2049_bench.hip:212`): **Justified** (untimed parity gate only; zero hot-path or timed-window impact).

## Blocking / Should fix / Nits

- **Blocking:** None.
- **Should fix:** None.
- **Nits:** None.

## Not verified here

- Live GPU execution, silicon parity, and timing on target `gfx1151` hardware were intentionally not run per containment rules (no `ssh`, `scp`, `hipcc`, GPU access, or `hw-runs/` interaction).

## Safe CLI command for silicon verification

Verify the binary digest on the target `gfx1151` host before running the default parity + sweep workload (peak tracked memory `110.100 MiB < 240 MiB` cap; runs all 46 edge parity cases + 6 sweep parity/timing shapes):

```bash
sha256sum -c <<< "3a67365b7ac0bc504a6a11fe6b583b80b0694b3da4cdec1a449871112aba3db1  ./index_2049_bench" && \
./index_2049_bench --n 409600,409647 --m 1,4,9 --reps 10 --warmup 2 --flush-mb 64
```

## Cleanup

- Deleted `/tmp/rev-micro15b/` (binary copies) and verified it no longer exists.
- No files were modified in `index_2049_v2/`, tracked repo files, or global configs. Only `work/review-micro15b-a/REPORT.md` was written in the review worktree.
