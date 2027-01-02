# Review B — Stage 2/3/4 Pre-Deploy Security & Correctness Review

**Target:** `LD-DEC8` fused MXFP4 `W1` + squared-ReLU + `__ballot` bitmask, gfx1151
**Artifact dir:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/w1_relu2_fused/`
**Date:** 2026-12-30
**Reviewer:** Reviewer B (independent read-only review; CPU checks pinned to CPU 2)
**Final verdict: `APPROVE`** — 0 critical, 0 high, 0 medium; 5 low/info notes, all non-blocking.

---

## 0. Pinned artifact integrity (start == end)

SHA-256 verified before any inspection and again after all inspection/cleanup:

| Artifact | Mode | Bytes | SHA-256 (start & end identical) |
|---|---:|---:|---|
| `w1_relu2_fused_bench` | `0555` | 128,088 | `84d074ae4fbeb91762b49c686206026256185edce04bd1e04d3af199b5e18f77` |
| `w1_relu2_fused_spec.hpp` | `0644` | 35,832 | `274383474ebc0d67ca183ca095a0810b83b787ebd4855e605e3147e4738348fc` |
| `w1_relu2_fused_gfx1151.hip` | `0644` | 24,887 | `24d333323de49b6f0e2d13fe27751fcf51a39a47742fb5baeed44a3a50fce25d` |
| `w1_relu2_fused_bench.hip` | `0644` | 43,031 | `7ab760639371fd5134cb221d4facfc805a07e744cc27ee889e968fa20a29803c` |

`sha256sum -c SHA256SUMS` → all 4 OK. `audit.log` in the dir is byte-identical to our re-run except the printed path (we invoked with relative `./w1_relu2_fused_bench`):
`w1_relu2_fused_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 4, 'images': 1, 'wmma': 0, 'bpermute': 42, 'bfi': 20}`.
Extra files in dir beyond pinned 4: `test_w1_relu2_fused.cpp`, `REPORT.md`, `audit.log`, `SHA256SUMS`. No `mock_hip/` or `run.sh` remain (cleaned up before pin; not referenced by binary).

No `/home/` string, no PII, no hostname/IP in the binary or the 3 sources.

---

## 1. ISA audit (`audit_isa.py -v gfx1151`)

Command (exit 0):
```
PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" \
  nice -n 19 ionice -c 3 taskset -c 2 \
  python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 ./w1_relu2_fused_bench
```
Output:
```
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
63 66 0 0 21 10 w1fused::w1_relu2_fused_kernel(...)
62 54 0 0 21 10 w1fused::w1_relu2_unfused_kernel(...)
22 32 0 0 0 0 w1fused::w1_bitmask_build_kernel(...)
6 9 0 0 0 0 (anonymous namespace)::w1_flush_kernel(unsigned int*, unsigned int)
w1_relu2_fused_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 4, 'images': 1, 'wmma': 0, 'bpermute': 42, 'bfi': 20}
```

- **4 kernels / 1 image** (`image.0.hipv4-amdgcn-amd-amdhsa--gfx1151` only; no host-only or foreign-arch image), all **wave32**, `s_endpgm` present in each kernel, no device functions/out-of-line code.
- **Max VGPR = 63 (<= 64)**, max SGPR = 66 (wave32 gfx1151 limit 106; rsrc2 user SGPR = 2). VGPR granulation in descriptor: fused/unfused 7 → 64 VGPR, builder 2 → 24, flush 0 → 8.
- **LDS = 0** in all kernels (`group_segment_fixed_size=0`, `ds_read`/`ds_write` = 0; `ds_bpermute_b32` uses the shuffle pipe without an LDS allocation).
- **Spills/scratch/private = 0**: `vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0`, `uses_dynamic_stack=false`; no `scratch_*`, `s_setpc_b64`, `s_swappc_b64`; no `_f64`/FP64 ops (only "f64" text match is the ELF header line).
- **Denormal/IEEE metadata**: the linked v5 `.note` YAML does not print `amdhsa_float_denorm_mode_32`/`amdhsa_ieee_mode` keys, so I decoded `compute_pgm_rsrc1` from each kernel's `.kd` descriptor (offsets from `/usr/lib64/rocm/llvm/include/llvm/Support/AMDHSAKernelDescriptor.h`):

| Kernel | `.kd` rsrc1 | VGPR gran | `FLOAT_DENORM_MODE_32` | `FLOAT_DENORM_MODE_16_64` | `ENABLE_IEEE_MODE` | `DX10_CLAMP` | `WGP_MODE` | props |
|---|---:|---:|---:|---:|---:|---:|---:|---|
| fused | `0xe0af0007` | 7 (64) | **3 = FLUSH_NONE (IEEE)** | **3** | **1** | 1 | 1 | `0x0408` → wave32=1, dyn_stack=0 |
| unfused | `0xe0af0007` | 7 (64) | **3** | **3** | **1** | 1 | 1 | `0x0408` → wave32=1 |
| builder | `0xe0af0002` | 2 (24) | **3** | **3** | **1** | 1 | 1 | `0x0408` → wave32=1 |
| flush | `0xe0af0000` | 0 (8) | **3** | **3** | **1** | 1 | 1 | `0x0408` → wave32=1 |

  So denormal mode is IEEE-preserve, not FTZ (required for scale-0 `2^-128` subnormal weights and fast-path `0.5 * 2^-126`). REPORT's "metadata reports 3 / IEEE 1" is semantically true; evidence is rsrc1 bits 16-17=3 and bit 23=1.

- **Disassembly census** (gfx1151): 56 `global_load_b128`, 41 `global_load_b32`, 1 `global_load_b64`, 2 `global_load_u16`, 16 `global_load_u8`, 38 `global_store_b32`, 42 `ds_bpermute_b32`, 0 `v_wmma`, 0 `ds_read/ds_write`, 0 scratch, 0 f64. Tanh constants present 10× each per instantiation (`0x411051ec`=9.02f, `0x3f317200`,`0x35bfbe8e` Cody-Waite ln2, poly constants, `0x3fb8aa3b`, `0x37d00d01`), scale-0 constants `0x1f800000`/`0x20000000` present, canonical NaN `0x7fc00000` present. Binary device code matches pinned `spec.hpp` (reproduced descriptor/counts from a scratch recompile with the REPORT flags).

---

## 2. Binary security & hygiene

### 2.1 ELF / libraries / symbols
- `file`: ELF 64-bit PIE, dynamically linked, BuildID `237f6522…`, not stripped (tiny debug info = one glibc startup CU; no source/comp_dir paths). No setuid. Device `.comment`: `clang version 22.0.0.rocm` + LLD 22.0.0.
- `ldd`: only `linux-vdso`, `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, plus HSA/DRM/elf/numa/z/zstd transitive deps. **No libcurl/openssl/socket stack.**
- `nm -uC` (complete list): `__cxa_*`, `fflush`, `fmaf`, `fprintf`, `fwrite`, `hipDeviceSynchronize`, `hipEvent{Create,Destroy,ElapsedTime,Record,Synchronize}`, `hipFree`, `hipGetDeviceCount`, `hipGetDevicePropertiesR0600`, `hipGetLastError`, `hipLaunchKernel`, `hipMalloc`, `hipMemcpy`, `hipMemset`, `hipSetDevice`, `__hip(Push|Pop)CallConfiguration`, `__hipRegister*`, `__isoc23_strtol`, `llround`, `memcpy/memmove/memset`, `printf`, `puts`, `stderr/stdout`, `strcmp`, `new/delete`, `std::__throw_length_error`, `std::terminate`, unwind symbols.
  - **Zero** `open/fopen/exec/system/popen/fork/dlopen/getenv/socket/connect/curl/ssl`, **zero** `hipDeviceReset`/`hipStreamDestroy`/`hipDestroy*`, **zero** cooperative launch. Process only reads argv, writes stdout/stderr, allocates bounded HIP buffers, runs kernels + events.
- `strings`/raw byte scan: `/home/`=0, `user`=0, `Projects`=0, `framework-3`=0, IP literals=0, `api_key/Bearer/BEGIN/secret/token/ssh`=0. Output strings only: `BENCH_*`, `RESULT`, `SPECIAL`, `SWEEP_*`, CLI help. Sources similarly clean (only generic `research128/...` doc-path comments).

### 2.2 CLI parser (bounded; 11 pre-HIP paths executed locally)
Defaults `reps=10`, `warmup=2`, `flush_mb=64`. `strtol(base 10)`, reject `v<0 || v>4096`, trailing garbage, missing value, unknown flag, `--reps <1`, `--flush-mb >128`. Executed checks:

| argv | result |
|---|---|
| `--help` | usage, rc 0 (also `--flush-mb 128 --help` → rc 0) |
| `--reps 0` / `--reps -1` / `--reps 4097` / `--reps abc` | `BENCH_ARG_BAD`, rc 1 |
| `--flush-mb 129` / `--flush-mb 128x` | `BENCH_ARG_BAD`, rc 1 |
| `--reps` / `--bogus` | `BENCH_ARG_MISSING`, rc 1 |
| `--bogus 5` | `BENCH_ARG_UNKNOWN`, rc 1 |

All three knobs bounded: `reps ∈ [1,4096]`, `warmup ∈ [0,4096]`, `flush_mb ∈ [0,128]`. Allocations are compile-time constants except flush buffer `flush_mb MiB`; `flush_u32 = flush_mb*MiB/4` ≤ 33,554,432 (uint32 safe). Vectors reserved ≤ 4096 → 16 KiB each.
Loop bounds: flush kernel `gx=min(ceil(n/256),1024)`, stride `gx*256`, ≤128 iters/thread at 128 MiB; fused/unfused outer `b=0..G-1` (G=48), inner `half=0..7` (`#pragma unroll 1`) + 4 unrolled jj; builder `g=0..G-1` (75); route builder fixed 40; gcd mult loop terminates (odd +2 mod 2400 hit coprime ≤ few iters); no recursion (`has_recursion=0` on all 4).

### 2.3 Wave32 ballot / shuffle / uniforms / OOB
- **Uniformity**: `ng = blockIdx.x*4 + wave` is wave-uniform; `if (ng>=NG) return` whole wave; `z=blockIdx.y`, `if (z>=U) return` block-uniform; `switch(C)` uniform (same route entry); `__any(scale_bad)` wave-uniform branch; all lanes execute `__ballot_sync` / `wave32_or_reduce`; no lane-divergent early return before ballots (`C` switch returns only after ballots; `ng/entry_err` returns uniform). Builder `z` wave-uniform, `if (z>=U) return` wave-uniform.
- **`__ballot_sync(0xFFFFFFFFull, pred)`**: compiler uses HIP `amd_warp_sync_functions.h` (adjust mask to 0xFFFFFFFF, waterfall check one iteration since uniform full mask, then `__ballot(pred) & 0xFFFFFFFF`). SASS:
  - active: `v_cmp_neq_f32_e64 s, 0, a_t` OR-combined over t (unordered-not-equal ⇒ true for NaN too, matching `a != 0.0f`), e.g. CT=4 `s5/s7/s6/s8` OR'd (0x5048-0x50B4), CT=1 `s3 = v_cmp_neq_f32_e64 0, v1`.
  - force: CT=4 `v_cmp_lg_f32(Inf, a_t)` AND-combined then `xor -1` = any `+Inf/NaN`; CT=1 `v_cmp_nlg_f32(+Inf,a)`; both exact for a≥0 square (`-0`/`-Inf` unreachable from `max(0,c)^2`; y=NaN returns canonical qNaN via early ordered compare like `v_cmpx_o` probe). `force_e[ng]` loaded once and ORed in lane-0 store path (`global_load_b32` → `v_or_b32`). Lane-0 only stores `active_mask[z*NG+ng]`, `force_mask[z*NG+ng]`.
- **Shuffle LUT**: lane holds `w1_decode_e2m1_bits(lane&15)`; per nibble `v_bfe 4` then `v_lshlrev 2` (lane*4) then `ds_bpermute_b32`, i.e. lane `nib` (0..15) supplies canonical E2M1 bits; matches `w1_weight_fast_bits(nib,sc)` with scale `bits_to_f32(sc<<23)` and strict `v_mul_f32`. 4 shuffles/chunk × 4 CT instantiations + 5 reduce = 21 static bpermutes/kernel.
- **`wave32_or_reduce`**: 5 `ds_bpermute` with xor 16/8/4/2/1, OR; `v_cmp_gt_i32 32` clamp; gated by `__any(local_err)`, lane-0 `atomicOr` (CAS loop only on error paths).
- **Alignment/launch contract**: fused checks block=128, grid_x≥ceil(N/4/32/4)=19 ≤65535, grid_y≥U, grid_z=1, U∈1..40, ptr align x16/nibbles16/scales4/force4/route8/mid4/masks4/err4(+null ok), N%32; dim checks M∈1..4, top_k∈1..10, M*top_k≤40, N,K∈[32,8192] mult 32, num_experts≤0xFFFE. Builder checks its own grid_x≥ceil(U/4), block=128, grid_y=z=1, Kmid mult32, U∈1..40, alignments + `compact_dim_error`. Runtime `wave32_ok_dev()` guarded by `__builtin_amdgcn_wavefrontsize()==32`; compile `#error` if `__AMDGCN_WAVEFRONT_SIZE__ != 32`.
- **Bounds math**: nibble expert = `NG*G*512 = 75*48*512 = 1,843,200`; kernel max offset `(74*48+47)*512 + 31*16 + 15 = 1,843,199`; scale max `(74*48+47)*32+31 = 115,199`; prefetch only `b+1<G`; x chunk max `b*32+28..31 < K` (K%32=0, xp aligned 16 because row stride 1536*4 and kbase%4=0); mid `neuron< N`, `row = m*top_k+slot ≤ M*top_k-1 ≤ 39`; masks/force `z<U≤40`, `ng<75`. Host mirror vectors sized `[36|40][...]`; fixture offsets verified ≤ `1,958,399`. Route builder rejects `reserved!=0`, mask==0/>M bits, slot≥top_k, eid≥experts; `kNoExpert` requires clean entry.
- **RAII**: `DeviceBuffers` frees all 10 pointers on every return (including `return 1` mid-special and partial-alloc fail); `EventPair` destroys created events. `hipFree(nullptr)` ignored; no `hipDeviceReset`.

---

## 3. Peak memory accounting vs 200 MiB cap & live-worker safety

Compile-time budget (`static_assert(kGpuTotalMax + kHostBound < 200 MiB)`), recomputed independently:

| Component | Bytes |
|---|---:|
| nibbles `36*1,843,200` | 66,355,200 |
| scales `36*115,200` | 4,147,200 |
| x `4*1536*4` | 24,576 |
| mid `40*2400*4` | 384,000 |
| force_static `36*75*4` | 10,800 |
| 2 masks `2*40*75*4` | 24,000 |
| route 320 + err 4 (+12 bound slack ⇒ `kGpuSmall=336`) | 324 / 336 |
| flush 64 MiB / 128 MiB | 67,108,864 / 134,217,728 |
| **GPU actual (64 / 128)** | **138,054,964 / 205,163,828** (bound 138,054,976 / 205,163,840 = 195.66 MiB) |
| Host vectors actual (expert 1,958,400 + 3 mid 1,152,000 + 7 masks 84,000 + force 10,800 + x 24,576) | 3,229,776 (~3.08 MiB) |
| Host bound incl route/slack `kHostBound` | 3,234,192 (3.084 MiB) |
| Extra host `reps` vectors ≤ `2*4096*4` | ≤32,768 |

Totals vs `200 MiB = 209,715,200 B`:

| `--flush-mb` | Explicit total | Margin to 200 MiB | % of framework-3 4.6 GiB avail (4,710.4 MiB) |
|---:|---:|---:|---:|
| **64 (default/recommended)** | **141,289,168 B = 134.744 MiB** (actual 134.740) | 68,426,032 B = 65.26 MiB | 2.86 % |
| 128 (max) | 208,398,032 B = 198.744 MiB | 1,317,168 B = 1.256 MiB | 4.22 % |

- `size_budget_*` printed at end is the worst-case compile constant (`gpu=195.66 host=3.08 total=198.74`) regardless of runtime `--flush-mb`; actual at 64 is 134.74 MiB.
- **framework-3 live worker**: explicit GPU+host at 64 MiB leaves ~4,575 MiB of MemAvailable; even max 128 leaves ~4,512 MiB. HIP runtime/lib/driver overhead (tens of MiB host; queues/scratch; on APU BO pages map to GTT/VRAM) is not in the printed budget, so **run with `--flush-mb 64`** (65 MiB headroom under 200), not 128 (1.26 MiB explicit headroom; runtime overhead would push observed RSS past 200). No host `ulimit -v` (HSA/HIP reserves large VA; would break init on some nodes). Alloc failures are fail-fast `BENCH_HIP_ERROR malloc_*`, exit 1.
- Each point ~0.36 ms (M=4,U=36) / ~0.10 ms (M=1,U=10) GPU timed work; total GPU time across warmup+timed+builder ≈ 1–2 s; CPU oracle/fixture build single-thread ≈ 10–30 s (dominated by 8 sweep points × full oracle + 2 special); whole run ≈ 15–40 s, `timeout 300` comfortable.

---

## 4. Lossless math / masks / benchmark honesty

### 4.1 Host suite reproduced independently (CPU 2, `-O2 -std=c++20 -ffp-contract=off -fno-fast-math`)
Copied `test_w1_relu2_fused.cpp` + `w1_relu2_fused_spec.hpp` to `/tmp`, built GCC 16.2.1 (`ulimit -v 1 GiB`) and Clang 23.1.8 `-fsanitize=undefined -fno-sanitize-recover=all`; **byte-identical logs**, all pass:
```
DECODE pairs=4096 mismatches=0 special_scale_flags_ok=1
ACTIVATION specials_ok=1 max_ulp_double=1 max_ulp_libm=1 neg_zero=0 hash_tanh=0x3f46d5d7f70ad7f2 hash_relu2=0x18c041085a4284cd
PACK small_mismatches=0 flash_mismatches=0 flash_bytes=1958400
SMALL N=128 K=128 U=12 mid_elems=5120 C1to4_mismatch=0 ref_dense_mismatch=0 w2_mask_mismatch=0 err=0
NEGATIVE_CONTROLS ok
SPECIAL_SCALES err=0x0e scale_nan=1 input_nf=1 compute_nf=1 mid_nan=1 mid_zero=1 no_negzero=1 mask_mismatch=0
FULL M=1 U=10 N=2400 K=1536 s=0.85 rows=10 active_bits=3600 mask_mismatch=0 err=0
FULL M=4 U=36 N=2400 K=1536 s=0.85 rows=40 active_bits=12960 mask_mismatch=0 err=0
ALL_TESTS_PASS
```
Matches REPORT.md exactly.

### 4.2 Decode & special scales
- Exhaustive `256 scales × 16 nibbles = 4096` vs `weight_from_panel`/`decode_e2m1_f32`: 0 mismatches, flags OK.
- nibble 0/8 canonicalize to `+0.0f` (`sign=(m!=0)?…:0`, `eb=(m==0)?0:…`). Fast LUT lane `l&15`: `m<2 ? m*0.5 : (252+m)<<22` with sign; slow `w1_weight_bits` same magnitude/sign.
- scale 0: `(e*2^-64)*2^-63`; exact for min `e=0.5` → `2^-128` subnormal (0x00200000? bits exponent0 mantissa 2^21), preserved because denorm mode 3; matches fast/slow/host.
- scale 253/254: `e*2^126/2^127`; small e finite, overflow nibble 7/15 (`±6`) → `±Inf` + `kErrNonFiniteCompute`; slow path only (bad scale forces whole wave slow via `__any(w1_scale_bad)`), good scales in same wave slow-path produce identical bits/no flags.
- scale 255 → canonical `0x7FC00000` + `kErrScaleNaN`; nonfinite check excludes 255 so compute flag comes from epilogue.
- Special fixture: scales `{0,253,254,255}` injected at `(ng0..,b0..,lane)` with overflow nibbles 7/15 and canonical 0/8, random finite 120..125; both `(M=4,U=36)` and `(M=1,U=10)`.

### 4.3 Activation (`mid`)
- `y=+0,-0,<0 finite → +0` (`r=(c>0)?c:+0`; `a=r*r`); `y=±Inf → 256.0f (0x43800000)` / `+0`; `y=qNaN/sNaN/negNaN → 0x7FC00000` early `is_nan_f32`; `FLT_MAX→256`, `-FLT_MAX→+0`, denormal underflow→+0; no `-0.0` ever. Tanh shared strict FP32 (poly `<0.5`, Cody-Waite exp + TwoSum + div residual `≥0.5`, saturate `≥9.02`), max 1 ULP vs double/glibc, specials exact; constants verified in SASS.
- Reduction: exact `acc=0`; `b=0..G-1`, `half=0..7`, `jj=0..3` = k ascending; `wv=mul(e,scale)` then `__fmaf_rn(wv,x,acc)` per token; matches host `fmaf` ascending; `-ffp-contract=off -fno-fast-math`, strict intrinsics on device, host fmaf/mul/div strict; denorm IEEE both sides. Shared `w1_run_task<CT,kFused>` for unfused/fused ⇒ mid identical by construction, plus parity gate.

### 4.4 Masks & errors
- active bit = `a != 0.0f` across C tokens (NaN true); force = nonfinite `a` (or `-0`) across tokens OR `force_static[eid][ng]`; ballot lane l = neuron `32*ng+l`; direct store `[z*NG+ng]`. Builder body uses identical mapping (`k=(g<<5)+lane`, `m0=mid+row*Kmid`, Kmid=N=2400), `fw = ballot(force)|force_e[g]`.
- `active|force == build_w2_v2_masks_host(oracle mid)` at every point (`mask_diffs` + host `w2_mask_mismatch=0`); LLVM/ISA `v_cmp_neq_f32`/`v_cmp_nlg/lg(Inf,·)` semantics verified via scratch SASS probe (`k_act`/`k_ballot`), including NaN→canonical `0x7fc00000` early branch.
- Error bits: kernel nonfinite x scan all K active rows (`kErrNonFiniteInput`), weight slow path (`kErrScaleNaN`, `kErrNonFiniteCompute`), epilogue `!finite(y)||!finite(a)` (`kErrNonFiniteCompute`), launch/dim/route checks; host reference mirrors exactly; special expected `0x0e` (scaleNaN|inputNF|computeNF) both configs.

### 4.5 Benchmark honesty
- Sweep `(M=4,U=36)` then `(M=1,U=10)`, `s∈{0,0.70,0.85,0.90}`.
- Per timed launch (both arms + builder): `flush_and_sync()` = `w1_flush_kernel` over 64/128 MiB write stream (all words, coalesced; 64 MiB > 32 MiB MALL + L2) then `hipDeviceSynchronize()` **before** `hipEventRecord(start)`; kernel(s) then `hipEventRecord(stop)` + `hipEventSynchronize(stop)` + `hipEventElapsedTime`. Events outside flush; builder timed with same flush/sync before every launch.
- Arms: `unfused = w1_relu2_unfused_kernel + w1_bitmask_build_kernel` (2 launches in one interval), `fused = w1_relu2_fused_kernel`; AB/BA alternates (`r&1`: BA); `warmup=2` each of unfused/builder/fused before reps; median + mean printed; `build_ms` mean standalone builder; `saved_ms = u_med - f_med`; `*_gbps = U*1,958,400 B / (ms*1e6)` (correct GB/s decimal).
- Parity gate runs before warmup/timing at every point: zero mid/masks/err → unfused then fused (zeroed each arm) → sync → copy back → bit-diff vs CPU oracle (`f32_to_bits` exact), unfused-vs-fused direct, `(a|f)` vs W2 v2 ref, `-0` count, err diffs; fixture exact `round(s*N)` zeros & active popcount = `U*(N-round(s*N))`. Special phase 2 points asserts `diffs.ok()` + covered error bits. `SWEEP_END parity=PASS` only if all; exit 0 only if `rc_ok && all_parity_ok && special_ok`.
- Fixture: positive x 0.001..0.01675, active neurons nibbles 1..7 positive, inactive 9..15 negative, scales 116..118 ⇒ exact zeros/popcounts; s=0 all active. Route M=4: experts 0..3 C=2 (rows 0/36,1/37,2/38,3/39), 32 experts C=1; covers all 40 rows; M=1 rows 0..9. Mid write races none (distinct `(m,slot)` rows).

---

## 5. Findings (none block deploy)

| ID | Sev | Finding | Impact / action |
|---|---|---|---|
| L1 | Low | Sweep `parity_ok` does not assert `err_oracle/err_unfused/err_fused == 0` (only GPU-vs-oracle equality; special asserts `0x0e`). | Sweep fixture is mathematically all-finite (scales 116..118, finite positive x), and `err_*` printed; expect `0` on every RESULT line — eyeball it. No functional risk. |
| L2 | Low | `strtol("")` accepts empty value as 0 for `--warmup ""` / `--flush-mb ""` (unlike `--reps ""` → reject v<1). | Bounded/harmless; `--warmup 0`/`--flush-mb 0` are legal anyway. No action. |
| L3 | Info | Defensive `-0.0f` force bit means `active|force` would differ from W2 `ballot(mid!=0)|force_static` if mid ever contained `-0` (activation never emits it; bench checks oracle mid). | Matches REPORT qualifier "every output this activation can produce"; host negative control covers `-0` separation. No action. |
| L4 | Info | REPORT says "metadata reports `amdhsa_float_denorm_mode_32 3`, `amdhsa_ieee_mode 1`"; v5 `.note` YAML omits those keys in the linked bundle. | Verified instead in each `.kd` `compute_pgm_rsrc1` (denorm32=3, denorm16_64=3, IEEE=1). Wording only. |
| L5 | Info | `--flush-mb 128` explicit total 198.74 MiB is only 1.26 MiB under 200; runtime/HIP context/BO mapping not in printed budget; `size_budget_*` always prints worst-case 198.74 even at 64. | **Use `--flush-mb 64`** on framework-3 (134.74 MiB explicit, 65 MiB headroom; prints 198.74 as compile-time bound). 128 still OK on isolated host for cache-flush sensitivity check if wanted. |

---

## 6. Explicit verdict + exact safe CLI invocation

**APPROVE** — the binary matches all four pinned SHAs before/after, is 4 gfx1151 kernels in 1 image / wave32 / max VGPR 63 / 0 LDS / 0 spills/scratch/FP64 / IEEE denorm+IEEE mode, has no forbidden syscalls/libs/PII, bounds CLI and allocations, matches the spec bit-for-bit on host proof suite + exhaustive decode + special values, and the AB/BA harness flushes+syncs before every timed launch with a hard CPU-vs-GPU + unfused-vs-fused + W2-mask parity gate.

Exact safe invocation for isolated single-node run on `framework-3` (default flush 64, ~15–40 s, exit 0 required):

```bash
cd /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/w1_relu2_fused
set -o pipefail
nice -n 19 ionice -c 3 timeout 300 \
  ./w1_relu2_fused_bench --reps 10 --warmup 2 --flush-mb 64 \
  2>&1 | tee /tmp/w1_relu2_fused_framework3_$(date +%s).log
```

Do **not** add `ulimit -v` (HIP/HSA reserves large VA). Do not raise to `--flush-mb 128` on the live-worker node. Expected acceptance contract:
- `BENCH_DEVICE arch=gfx1151 N=2400 K=1536 NG=75 G=48 arena=36 flush_mb=64 reps=10 warmup=2`
- 8 `RESULT` lines: `M=4 U=36` then `M=1 U=10`, `s=0.00/0.70/0.85/0.90`; every line `mid_diffs=0/0 active_diffs=0/0 force_diffs=0/0 uf_f_diffs=0/0/0/0 mask_diffs=0 err_oracle=0 err_unfused=0 err_fused=0 verdict=PASS`; `zero_frac≈s`, `active_frac≈1-s`; `build_ms≈0.05–0.07`, `fused_ms < unfused_ms`, `fused_gbps≈190–215`.
- 2 `SPECIAL` lines: `M=4 U=36` and `M=1 U=10`, `err_oracle=0x0e err_unfused=0x0e err_fused=0x0e err_bits_ok=1`, all diffs 0, `verdict=PASS`.
- `SWEEP_END parity_points=10 parity=PASS size_budget_gpu_mib=195.66 size_budget_host_mib=3.08 size_budget_total_mib=198.74` (actual runtime alloc 134.74 MiB explicit at flush 64)
- process exit code `0`. Any `FAIL`/nonzero exit → stop, capture log, no rerun until triaged.

---

## 7. Containment / cleanup evidence
- Study dir + `dspine2` never written (only read; scratch copies in `/tmp/halomesh/reviewB_*`).
- No `ssh/scp/hipcc`/GPU run/`hw-runs` touched; local compiles/reads/audit pinned `nice -n 19 ionice -c 3 taskset -c 2`.
- End SHA-256 all 4 artifacts byte-identical to start (table §0); `/tmp/halomesh` scratch deleted; `git status --short` shows only `?? work/`.
