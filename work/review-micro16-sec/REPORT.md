# Stage 4 Pre-Deploy Review (Reviewer B): `flash_prefill_mxfp4_bench` (`LDU-REV-MICRO16`)

Independent independent review review of `research128/flash/round-aa-cross/flash_prefill_mxfp4_wmma/`.
CPU work pinned with `taskset -c 3`; ELF/disasm on `/tmp/rev-micro16-sec` copy; zero `ssh`/`scp`/`hipcc`/GPU/tracked edits; only this untracked report written.

## Verdict: APPROVE

No blocking or should-fix findings. All five digests and modes hold start == end, fresh `audit_isa.py -v gfx1151` matches `audit.log` byte for byte (fused = 87 VGPR / 20 SGPR / 9216 B LDS / 8 WMMA, 0 spills/scratch/FP64/bpermute), all 5 `.kd` descriptors are IEEE + RN + denorm-preserve, LDS indexing and barriers are sound, the harness tracks 229.066 MiB tracked peak (229.133 MiB static bound) `< 240 MiB` with pre-allocation checks and poison before every parity arm, and host tests pass on GCC 16.2.1 and Clang 23.1.8 UBSan (604 B identical, mutant check fails as expected).

## 1. Hashes / modes (start == end == pinned)

| file | sha256 | perms |
|---|---|---|
| `flash_prefill_mxfp4_bench` | `4e805e59f0d65f4aa48ba454e038a6dad23412d319f0b8c946f13577cfc1a862` | `555` |
| `flash_prefill_mxfp4_spec.hpp` | `6e5b8d4dd33741b4095ca15ad9b9cb08f1f1e02632ba1c1080935634c00b7561` | `444` |
| `flash_prefill_mxfp4_gfx1151.hip` | `94f5b41592210858ed9e8b3733361f5b48ed7a2cd2c6467ba01bd39b068bf098` | `444` |
| `flash_prefill_mxfp4_bench.hip` | `95ffc1519873b24b9184c82826bb4a5f06f8f91fd6aebdd3a620bafd0fdaf6d3` | `444` |
| `test_flash_prefill_mxfp4.cpp` | `f6a5496e48e274b63ede2db7f841c2ebe5d05b771db02c14aef36e057cf8272e` | `444` |

Directory is `555`; `sha256sum -c SHA256SUMS` = 5/5 OK; start snapshot vs end `sha256sum` = empty diff.

## 2. ISA / `.kd` / disassembly (CPU 3, `/tmp` copy)

```
$ taskset -c 3 env PATH="/usr/lib64/rocm/llvm/bin:$PATH" \
    python3 .../scratch/native/src/kernels/tests/audit_isa.py -v gfx1151 flash_prefill_mxfp4_bench
VGPR SGPR LDS  WMMA KERNEL
27   14   0    0    dequant_mxfp4_to_bf16_kernel
90   16   8192 8    bf16_wmma_gemm_kernel
87   20   9216 8    mxfp4_wmma_relu2_kernel
13   9    0    0    relu2_act_kernel
7    14   1024 0    bench_flush_kernel
exit 0; diff vs delivered audit.log = empty; summary {'kernels': 5, 'images': 1, 'wmma': 16, 'bpermute': 0, 'bfi': 0}
```

All 5 descriptors (64 B `.kd` objects in `gpu/img.0.hipv4-amdgcn-amd-amdhsa--gfx1151`), decoded against `AMDHSAKernelDescriptor.h`:

| kernel | group B | private | kernarg | `rsrc1` | `denorm32/16_64` | `round32/16_64` | ieee | dx10 | wgp/memord/fwd | wave32 | dyn stack |
|---|---:|---:|---:|---|---|---|---:|---:|---|---:|---:|
| dequant | 0 | 0 | 32 | `0xe0af0003` | 3 / 3 | 0 / 0 | 1 | 1 | 1/1/1 | 1 | 0 |
| gemm A | 8192 | 0 | 36 | `0xe0af000b` | 3 / 3 | 0 / 0 | 1 | 1 | 1/1/1 | 1 | 0 |
| fused B | 9216 | 0 | 44 | `0xe0af000a` | 3 / 3 | 0 / 0 | 1 | 1 | 1/1/1 | 1 | 0 |
| relu2 | 0 | 0 | 24 | `0xe0af0001` | 3 / 3 | 0 / 0 | 1 | 1 | 1/1/1 | 1 | 0 |
| flush | 1024 | 0 | 280 | `0xe0af0000` | 3 / 3 | 0 / 0 | 1 | 1 | 1/1/1 | 1 | 0 |

Descriptor `group_segment_fixed_size` matches metadata (`0/8192/9216/0/1024`), `kcp=0x0408` (wave32 + kernarg SGPR ptr).

Disassembly checks (`llvm-objdump -d --mcpu=gfx1151`):
- Fused kernel 6037 instructions, fast K32 block 186 (15 header + 171 body), slow decode 506/507; counts match REPORT.md. 8 `ds_load_b32` LUT loads, 16 `ds_load_b128` A loads, 2 `ds_store_b128`, 8 `v_wmma`.
- LUT init (`s_lut`): 2-iteration carry-mask loop, `ds_store_b32 v4, v7` at `0x4620`, addr `tid*4+0x2000` then `+0x200` (128 words), 256 entries total, signs/magnitudes correct for bytes `tid`/`tid+128` (hi-half sign via `+0x8000`, nibble 0/8 zeroed by `vcc_lo`/`s4`). `s_waitcnt lgkmcnt(0)` at `0x46f8` retires all LUT stores before loop.
- Fused barrier order: `ds_store_b128` A-stage `0x49a0/0x49a8` -> `s_waitcnt lgkmcnt(0)` `0x49b0` -> `s_barrier` `0x49b4` -> first LUT read `0x56e8`, first A load `0x597c`. No `buffer_gl0_inv` in gemm/fused (only flush's 9 reduction barriers).
- LUT bounds: addr = `offset:8192` + `(byte & 0xff) << 2` (or `>>6,14,22 & 0x3fc`), so `[8192, 9216)` 4-B aligned, exactly the 1024 B table; A slot = `(b&1)<<12`, A loads at `+0/256/512/768` and `+1024..1792` (khalf 0), `+2048..2816` and `+3072..3840` (khalf 1) on `l16*16`/`l16^2*16`/`l16^4*16`/`l16^6*16`, max `slot*4096 + 3840 + 16 = 8192`; disjoint from LUT. Slot `b+2` overwrite is fenced by `s_waitcnt lgkmcnt(0)` before each WMMA and the `b+1` barrier.
- Arm A: stores `0x38d4/0x38dc` -> waitcnt `0x3900` -> barrier `0x3908` -> first load `0x3990`; same offset pattern with `s9=(b&1)<<12`, max 8192 = LDS. Dequant/relu2 no LDS, vector loads/stores align-checked (`K%32`, `N%64`, `count%4`).

## 3. Harness & memory safety

- Budget (all buffers at `M=256,N=7552,K=5632,flush=64`): GPU `193,124,352 B` = 184.178 MiB; host `47,138,816 B` = 44.955 MiB; `kTotalBoundBytes=240,263,168` = 229.133 MiB, `static_assert < 240 MiB`. Actual tracked peak (host 47,073,280 + dev 193,120,260) = `240,193,540 B` = 229.066 MiB, 10.934 MiB under cap. Host test prints `gpu=184.178 host=44.955 total=229.133 cap=240.000`.
- `HostBuf::alloc` / `DevBuf::alloc`: `release()` first, `tr.add(nbytes)` before `new`/`hipMalloc`, `tr.sub` on failure, tracker only on success; `MemTracker::add` rejects `bytes >= limit || cur > limit - bytes`. Static shape constants cap all sizes (max `42,532,864` elements).
- Multi-row/large shapes: buffers sized at kMax, grid caps validated (`M<=65535`, `N<=65535*64`, `N*K<=2^31`, dequant blocks `<=41536`, relu2 `blocks<=0x7FFFFFFF`, grid.y `<=65535`); `wrow` `16*kMaxK` with `nthreads<=16`, `r_abs` clamps out-of-range M rows to `M-1`, epilogue guards `row<M`; no per-shape under-allocation.
- Poison before every parity launch (`hipMemset` + `hipDeviceSynchronize`, rejects null/0): EXACT `w_bf16 0xFF, y0 0xFF, y1 0xAA` -> Arm A; `y0 0x55` -> Arm B. SPECIAL `w_bf16 0xFF, y1 0xFF, y0 0xAA` -> Arm A; `y0 0x55` -> Arm B. TIMING `y1 0xFF, y0 0xAA` -> Arm A; `y0 0x55` -> Arm B. Timing `w_bf16` is fully overwritten by dequant and stale data is still detected via `timed_ab` (no-op mock in REPORT fails with full counts).
- `sat_add_u32`: `max` sentinels + carry test, used by `diff_bits_u32`, CPU ref per-thread + join sums; `diff_bits_u32` raw u32 bit compare.
- `parse_args` actual binary (CPU 3): `--help`/`-h` rc 0; `--reps 0|-1|1001|abc|""`, missing value, `--warmup 1001`, `--flush-mb 65|64x`, `--bogus 5` all rc 2 `BENCH_ARG_ERROR ...`; strict digit parse with `(hi-d)/10` overflow clamp, ranges 1..1000 / 0..1000 / 0..64.
- Error checks: launch helpers return `hipGetLastError()`; `time_arm` ends `hipEventSynchronize` + `hipEventElapsedTime` + `hipGetLastError("post-arm error check")`; warmup ends `hipDeviceSynchronize`; all readbacks `check_hip`.
- Hygiene: `ldd`/`readelf -d` only `libamdhip64.so.7`, `libstdc++`, `libm`, `libgcc_s`, `libc` (no RPATH/RUNPATH). 50 undefined dyn syms = HIP (Malloc/Free/Memcpy/Memset/DeviceSynchronize/Stream-less Event*/Launch/Register) + stdc++/libm/libc/thread; zero socket/exec/fork/system/popen/dlopen/reset/cooperative. `strings` and 4-source scan: 0 `/home/`, path, email, IP, URL, secret hits. `find_litter.py --all` on 4 sources: 0 candidates.

## 4. Host tests (CPU 3, `/tmp` copy)

```
g++ 16.2.1 -std=c++20 -O2 -Wall -Wextra -Werror -> rc 0, stderr 0 B, stdout 604 B
  DECODE ... fast_tested=64256 special_tested=1280 fast_on_special_mismatch=687
  RELU2 ... max_ulp_double=1 hash_relu2=0x6c32e107fa8f3d7d
  WMMA_SIM ... exact_mismatch=0 partial_mismatch=0 special_ab_diffs=0 fast_wrong_diffs=185 order_difference=1
  MISC validators_ok=1 sat_add_ok=1 diff_ok=1 ... total_bound_mib=229.133 cap_mib=240.000
  HOST_TESTS_PASS
g++ + -ffp-contract=off -fno-fast-math -> byte-identical 604 B
clang++ 23.1.8 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
  -fsanitize=undefined -fno-sanitize-recover=all -fdenormal-fp-math=ieee -> rc 0, stderr 0 B, byte-identical 604 B
two-edit mutant (scale_is_slow drops sc==1): rc 1, TEST_FAIL fast parity + slow classification (failures=2)
```

Matches REPORT.md stdout byte for byte.

## Findings

- Blocking: none.
- Should-fix: none.
- Nits (non-blocking):
  - `a_bytes`/`b_bytes` are logical traffic (weights counted once); for `M=256` (`grid.x=4`) actual weight reads are ~4x before L2/MALL, so `mem_us_b`/`dram_pct` are optimistic for large M. REPORT labels them logical, so honest.
  - Odd `--reps`: AB/BA alternates per rep with A first on rep 0, so odd counts slightly bias order; default 10 is balanced.
  - `HostBuf/DevBuf` `n*sizeof(T)` has no overflow guard, unreachable here since all call sites are fixed `<=42.5M` elements.
  - `d.sink` is never zeroed before `atomicXor`; value is unused so harmless.
- Not verified here (GPU-only): silicon parity/timing is enforced at run time by `exact_a/b`, `exact_ab`, `special_ab`, `timed_ab`, poison and `speed_ok` gates; no GPU execution was run in this review.

## Cleanup

`/tmp/rev-micro16-sec/` removed (verified absent); target hashes/perms re-verified after review; only this untracked report written.
