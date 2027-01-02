# Stage 4 Re-Review (Reviewer B): `index_2049_v2` (`LDU-REV-MICRO15B`)

[Local workflow details omitted.]
fixes against `index_2049`.
Scope: `research128/flash/round-aa-cross/index_2049_v2/`
CPU work pinned with `taskset -c 3`; zero `ssh`/`scp`/`hipcc`/GPU/tracked edits; only this untracked report written.

## Verdict: APPROVE

All three micro-fix groups are present in source and match the x86-64 binary. ISA audit is clean and matches `audit.log` exactly.

## 1. Hashes / modes / v1 identity (start == end)

All five SHA-256s matched the pinned values at start and end; `index_2049_bench` is mode `0555` and `SHA256SUMS` verifies 5/5 OK.

```
3a67365b7ac0bc504a6a11fe6b583b80b0694b3da4cdec1a449871112aba3db1  index_2049_bench
125197d75a3e8ae08584982bd8759a4007eb7de8b13a3371116647966f48c3bf  index_2049_spec.hpp
50e0401e96992a03c16bd67510d31f6c09e628ca250ad18f49f33b921c42fc9f  index_2049_gfx1151.hip
31904426f01678f9503dd4229fcf6b408864710480258532ffc60ffb5f2042f2  index_2049_bench.hip
1eed63286e84edefcc55f2a3bc750d0902d217202024a5d9f25cab77bdaa92e2  test_index_2049.cpp
```

- `cmp` vs `index_2049/`: `index_2049_spec.hpp`, `index_2049_gfx1151.hip`, `test_index_2049.cpp` IDENTICAL. (`REPORT.md` and `audit.log` also identical.)
- `diff -u` v1 -> v2 `index_2049_bench.hip`: only the intended hunks (+26 / -9 lines):
  `HostBuf::alloc` pre-check, two `size_t(m) * baseline_scratch_words(n)` scratch allocs, `poison` lambda + 9 calls, `run_sweep` `d_err` readback. No other source changes.

## 2. Diff audit (source + x86-64 disasm)

### 2a. `HostBuf::alloc` pre-check
- Source: `count > max()/sizeof(T)` rejects first, then `req = count * sizeof(T)`, `tr.add(req)` before `data.assign`, `bytes = req` (no longer `capacity()*sizeof(T)`), tracker set only on success.
- Disasm `HostBuf<u32>::alloc` @ `0x22178`: `shr $0x3e` overflow reject (`count >= 2^62`), `lea (,%r15,4),%r12` (`req`), budget checks `cmp $0x3bfffff` + `kMemLimit - req` before `_M_fill_assign`, then stores `r12` into `bytes` and tracker; matches source. `release()` subtracts stored `bytes`.

### 2b. `size_t(m) * baseline_scratch_words(n)` both sites
- `parity_case` @ `0x16d74`: computes `stride = ((n + 0x3ff) >> 2) & 0x3fffff00 | 2` in `edx`, then `0x16d89 imul %r12,%rdx` (64-bit, `r12 = m` zero-extended from `esi`) into `DevBuf<u32>::alloc` (`d_scratch`).
- `run_sweep` @ `0x1ff87`: `eax = m` (`0x44(%rsp)`), `edx = n` (`0x48(%rsp)`), same stride formula, then `0x1ffa2 imul %rax,%rdx` (64-bit `m * stride`) into `DevBuf<u32>::alloc` (`d_scratch`).
- Both match kernel stride `2u + tiles*256u` and per-row `size_t(r)*stride`, so rows `r>0` no longer run past the allocation.

### 2c. `0xA5` poisoning before all parity launches
- `poison` lambda @ `0x18400`: `if (nbytes == 0) return true; hipMemsetAsync(ptr, 0xA5, nbytes, stream)` (`mov $0xa5,%esi`), same `stream` as launches and `wait_stream()` follows each launch.
- 9 inlined poison calls in `parity_case`, all before their launch:
  - extract: `d_block_max` (1)
  - full: `d_out_scores`, `d_out_idx`, `d_scratch` (3)
  - shortlist: `d_out_scores`, `d_out_idx` (2); `d_block_max` carried from extract and checked word-for-word
  - e2e: `d_block_max`, `d_out_scores`, `d_out_idx` (3)
- `DevBuf::bytes` and new `HostBuf::bytes = req` are full byte sizes; no zero-length skips on exercised shapes.

### 2d. `run_sweep` `d_err == kOk` readback
- `d_err` memset once before precompute `block_max_extract`; all warmup/reps launches write through `reject()` (`atomicCAS`, `kInvalidArgument` wins over `kNonfinite`, never clears to `kOk`), so any error persists.
- Disasm @ `0x2046f`: `sweep_err = 1` (init `kInvalidArgument`), `copy_to(&sweep_err, 1)` (`edx=1`), `test %r8d; jne 0x20f88` -> prints `sweep runtime error n=... m=... err=...` and returns false before median/CSV print. Readback sits after all reps, outside `hipEvent` window.

## 3. Fresh ISA audit + hygiene (CPU 3, on `/tmp` copy)

```
$ taskset -c 3 env PATH="/usr/lib64/rocm/llvm/bin:$PATH" \
    python3 .../scratch/native/src/kernels/tests/audit_isa.py -v gfx1151 index_2049_bench
exit 0; diff vs index_2049_v2/audit.log = empty (exact match)
gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 10, 'images': 1, 'wmma': 0, 'bpermute': 12, 'bfi': 0}
```

Per-kernel VGPR/SGPR/LDS: extract 5/16/0, full_cta 32/23/25692, shortlist 52/38/25692, hist 12/18/1024, cutoff 6/14/1024, count_tiles 8/18/0, tile_offsets 17/19/0 (12 bpermute), scatter 9/22/0, sort 16/14/16384, flush 7/14/1024. All wave32, 0 spills/scratch/FP64.

Hygiene: `ldd` only expected libs (`libamdhip64.so.7`, `libstdc++`, `libm`, `libgcc_s`, `libc`, HSA/drm/elf/numa/z/zstd); `strings` path/PII scan 0 hits; source PII scan 0 hits; `cleanup/scripts/find_litter.py --all` on the 4 source files: `Total candidates: 0`.

## Findings

- Blocking: none.
- Should-fix: none.
- Notes (non-blocking): `HostBuf::alloc` charges `tr` before `data.assign` (a `bad_alloc` would abort anyway); `DevBuf::alloc` still multiplies without an overflow guard, bounded by CLI caps/240 MiB check. `index_2049_v2/REPORT.md` is byte-identical to v1, so the v2 harness fixes are only visible in the diff (no functional impact).

## Cleanup

`/tmp/rev-micro15b-sec/` removed (verified absent); only this report written; worktree has no tracked edits.
