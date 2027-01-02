# Pre-Deploy Review — `w1_relu2_fused_v2_bench` (`LD-DEC12`)

[Local workflow details omitted.]
Date: 2026-12-30
Target dir (read-only): `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/w1_relu2_fused_v2/`
Host: dev box, all local CPU work pinned `nice -n 19 ionice -c 3 taskset -c 7`

## VERDICT: **APPROVE**

No critical, high, or medium defects. Zero SHA drift, ISA audit reproduces the
claimed numbers exactly, `.kd` modes are IEEE + denorm-preserve, decode/activation
math is bit-exact across all 4,096 `(nibble, scale)` pairs and all special
values, AB/BA timing has 64 MiB flush + sync before every launch, and explicit
peak is 134.77 MiB at `--flush-mb 64` (< 200 MiB compile-time bound).
Four cosmetic/low notes only (end of report).

---

## 1. Pinned artifacts — SHA-256 start/end (identical) + mode

Verified before any check and again after all checks (nothing in the study dir
was written; mtimes unchanged):

| File | SHA-256 | Match | Mode |
|---|---|---|---|
| `w1_relu2_fused_v2_bench` | `6dee5ae7e8f3e0a7c93851229f1cdefd5ca07faea1b9ee3ef80657c551e6509d` | YES | `0555` |
| `w1_relu2_fused_v2_spec.hpp` | `e5c09e390167a578cff406151a22e81583265760e255a97f0676fddc164d43ff` | YES | `0644` |
| `w1_relu2_fused_v2_gfx1151.hip` | `5de045e219071a6c1d63d69434013481358e86a87be4d9e51788a0806edd081f` | YES | `0644` |
| `w1_relu2_fused_v2_bench.hip` | `af0476e3afd9bcd48e34e506585d5b9200156e6c1c183b9f1ab8da4c8a161ac5` | YES | `0644` |

`SHA256SUMS` and `audit.log` in the dir match these hashes and the reproduced
audit output below.

## 2. Offline ISA audit (reproduced on CPU 7)

Command run:
```
PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" \
  nice -n 19 ionice -c 3 taskset -c 7 \
  python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 w1_relu2_fused_v2_bench
```

Output (exact):
```
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
42 96 0 0 0 10 w1fused_v2::w1_relu2_fused_v2_kernel(...)
42 87 0 0 0 10 w1fused_v2::w1_relu2_unfused_v2_kernel(...)
22 32 0 0 0 0 w1fused_v2::w1_bitmask_build_v2_kernel(...)
6 9 0 0 0 0 (anonymous namespace)::w1_flush_kernel(unsigned int*, unsigned int)
w1_relu2_fused_v2_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 4, 'images': 1, 'wmma': 0, 'bpermute': 0, 'bfi': 20}
```

Matches checklist: 4 kernels, 1 image, wave32, max 42 VGPR, `bpermute = 0`,
`0` LDS / spills / scratch / FP64 / WMMA. `BFI = 20` (10 each W1 kernel) is the
`bits_to_f32(bits(t) | sign)` sign-insert in tanh, not decode.

### Kernel descriptor (`.kd`) decode — all 4 kernels

Decoded directly from the extracted gfx1151 bundle's 64-byte `.kd` objects
(offsets per `llvm/Support/AMDHSAKernelDescriptor.h`: `rsrc1@48`, `rsrc2@52`,
`kernel_code_properties@56`):

| Kernel | vgpr | sgpr | gseg/pseg | round32 | denorm32 | denorm16_64 | dx10_clamp | ieee | wave32 | dynstack |
|---|---:|---:|---|---:|---:|---:|---:|---:|---:|---:|
| `w1_relu2_fused_v2_kernel` | 42 | 96 | 0/0 | 0 (RN) | **3** | 3 | 1 | **1** | 1 | 0 |
| `w1_relu2_unfused_v2_kernel` | 42 | 87 | 0/0 | 0 (RN) | **3** | 3 | 1 | **1** | 1 | 0 |
| `w1_bitmask_build_v2_kernel` | 22 | 32 | 0/0 | 0 (RN) | **3** | 3 | 1 | **1** | 1 | 0 |
| `w1_flush_kernel` | 6 | 9 | 0/0 | 0 (RN) | **3** | 3 | 1 | **1** | 1 | 0 |

`kcp = 0x0408` on all 4 (`ENABLE_WAVEFRONT_SIZE32=1`, `USES_DYNAMIC_STACK=0`),
`vgpr_spill_count=0`, `sgpr_spill_count=0` in metadata. `denorm_f32=3` =
`FLOAT_DENORM_MODE_FLUSH_NONE`, `ieee_mode=1` = `ENABLE_IEEE_MODE` (RN, no FTZ).

### Hot-loop / SASS sanity (fused kernel)

- CT=1 fast-decode loop (`0x7fe0..0x87a8`, back-edge `0x87d4->0x7bcc`; whole
  block loop `0x7bcc..0x87d8` = 502 insns incl. inlined slow path):
  **270 vector ops** in the fast body = avg 8.44 vec/weight:
  `32× (v_and_or_b32 + v_bfe_u32 + v_cmp_lt_u32 + v_mul_lo_u32 + v_lshl_add_u32
  + v_cndmask)` decode, `32× v_mul_f32` scale, `32× v_fmac_f32` (22 + 5 dual);
  `2× s_load_b512` for 32 uniform x floats; `1× global_load_b128 + 1×
  global_load_u8` prefetch issued at loop head (`0x7c20/0x7c28`) and waited at
  loop tail (`0x87ac/0x87c0`, after 270 vec ops, fully hidden). Zero
  `ds_bpermute`, zero LDS, zero branches inside decode (mask-select
  `v_cndmask`, not exec branches).
- Fast/slow scale dispatch: `v_add_nc 0xffffff03` + `v_cmp_gt_u32 0xffffff04`
  + `s_cbranch_vccz` (wave-uniform) → slow path only if any lane has
  `sc==0 || sc>=253`; matches `w1_scale_bad`.
- `atomicOr` lowers to a lane-0-only (`v_mbcnt == 0`) `global_atomic_cmpswap_b32`
  retry loop: one site per kernel, correct atomic RMW, no hot-path atomics.
- No `ds_read/ds_write`, `flat_*`, `scratch_*`, `v_wmma`, `f64`, or
  `global_atomic` outside the error-flag site. `v_div_scale/rcp/fmas/fixup`
  sequences present only in the 4 CT epilogues (exact `__fdiv_rn` in tanh).

## 3. Binary security / hygiene

- ELF: 64-bit PIE (`DYN`, `FLAGS_1 PIE`), NX stack (`GNU_STACK RW`), `GNU_RELRO`,
  no RPATH/RUNPATH. `.comment`: clang 22.0.0.rocm, LLD 22.0.0, GCC 16.2.1.
- `ldd`: only `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`,
  `libgcc_s.so.1`, `libc.so.6` (plus standard hsa/drm/elf/numa/z/zstd transitive);
  all system `/lib64`.
- `nm -uC` (full set): libc/libstdc++ (`fflush fprintf fwrite printf puts
  __isoc23_strtol strcmp fmaf llround memcpy memmove memset new/delete throw
  __cxa_* __libc_start_main`), HIP runtime (`hipMalloc/Free/Memcpy/Memset/
  GetDeviceCount/GetDeviceProperties/SetDevice/GetLastError/LaunchKernel/
  DeviceSynchronize/EventCreate/Record/Synchronize/ElapsedTime/Destroy,
  __hipPush/PopCallConfiguration, __hipRegisterFatBinary/Function,
  __hipUnregisterFatBinary`). **Zero** `open/openat/fopen/socket/connect/exec*/
  system/popen/dlopen/getenv/hipDeviceReset/hipLaunchCooperativeKernel/
  hipStream*`; no network, files, or process exec.
- `strings -a`: **zero** `/home/`, username, project/study paths, hostnames,
  emails, IPs, URLs. Only basename `w1_relu2_fused_v2_bench.hip` + glibc crt
  debug paths (`/usr/src/debug/glibc-...`). No secret/PII leakage.
- CLI bounds/empty-string tested on the real binary (parse exits before HIP):
  `--reps ""`, `--warmup ""`, `--flush-mb ""` → `BENCH_ARG_BAD ...=`, rc 1;
  `--reps 0/-1/4097/abc/5x` → `BENCH_ARG_BAD`, rc 1; `--flush-mb 129/128x` →
  rc 1; `--bogus 5` → `BENCH_ARG_UNKNOWN`, rc 1; `--reps` alone →
  `BENCH_ARG_MISSING`, rc 1; `--flush-mb 0 --warmup 0 --reps 4096 --help` →
  usage rc 0. `strtol` rejects `end==val` (empty) and `*end!='\0'` (junk),
  clamps `0..4096`, flush cap `128`, reps `>=1`.

### Source memory-safety / OOB / alignment / uniform-CF audit

- Validators (`w1_fused_bad_launch`, `w1_unfused_bad_launch`,
  `w1_bitmask_build_bad_launch`, `w1_dim_error`) run before any pointer math;
  check `N%32==0`, `K%32==0`, `N,K<=8192`, `U in 1..40`, `M in 1..4`,
  `top_k in 1..10`, `num_experts in 1..0xFFFE`, `grid_x >= ceil(U*NG/4)`,
  `grid_x<=65535`, `grid_y=grid_z=1`, `block=128x1x1`, pointer alignments
  `x/nibbles 16`, `scales/force/mid/masks/err 4`, `route 8`. Misaligned/invalid
  `err_flag` is skipped by `flag_error_dev` (never written).
- Bounds: `task < U*NG`; `z<U`, `ng<NG`; `eid<num_experts` (or clean `0xFFFF`
  sentinel returns before loads); `rows<40`, `tok<4` (slot `<top_k`, `o=m*top_k
  + slot < 40`); nibble offset `eid*nibble_bytes + ng*G*512 + b*512 + lane*16`,
  last block ends exactly at `NG*G*512 == nibble_bytes`; scale ends at
  `NG*G*32 == scale_bytes`; mid `rows*N + neuron < 40*N`; masks `z*NG+ng <
  40*NG`; `force_e = force_static + eid*NG` sized `arena*NG`; bitmask builder
  `m0..m3` pointers only built from `rows[0..C-1]`, `G*32==Kmid`, `z<U`.
- Alignment: all weight `uint4` loads are `ng*G*512 + b*512 + lane*16`, 16-B
  aligned (and base 16-aligned, expert stride 1,958,400 % 16 == 0); x scalar
  loads 4-B aligned; mid/masks 4-B aligned. `w1_load_u4` `assume_aligned(16)` is
  backed by the validator + layout strides.
- Uniform control flow: switch(C) is wave-uniform (`entry`/`tok`/`rows`
  wave-uniformized via `readfirstlane`); `__any(scale_bad)` is wave-uniform;
  every `__ballot_sync(0xFFFFFFFF, ...)` is reached with all 32 lanes active
  (fused epilogue after unrolled token loop; builder loop; error reduce only
  under uniform `__any(local_err)`); route/dim/launch/sentinel/`task>=total`
  early returns are whole-wave; error writes gated to `lane==0` (+ atomicOr).
- Host bench `DeviceBuffers` allocates exactly the fixed-size buffers
  (`36*1,843,200`, `36*115,200`, `x 4*1536*4`, route 320, mid `40*2400*4`,
  force `36*75*4`, 2 masks `40*75*4`, err 4, flush `MiB`), frees all in
  `release()` (partial-alloc safe); `HostBuffers` vectors sized to the same
  bounds; `ids` reserved `M*top_k<=40`; timing vectors reserved `reps<=4096`.
  No unbounded loop/index from CLI; all loops fixed or `reps/warmup`.

## 4. Exact lossless math audit

- **E2M1 branchless VALU decode** (`w1_e2m1_valu_bits`):
  `base = ((nib&8)<<28)+0x3F000000`, `a=m*base`, `b=(m<<22)+base`,
  `mask=(m<2)`. All 16 nibbles: `m=0 → 0x00000000` for both nibble 0 and 8
  (canonical +0, matches `weight_from_panel`/`w1_weight_fast_bits`); `m=1 →
  ±0.5`; `m=2..7 → ±1,±1.5,±2,±3,±4,±6` (252+m = 0x3F..0x40 exponent pattern).
  Verified exhaustively vs `v1ref` + `w1_decode_e2m1_bits`.
- **All 4,096 `(nibble, scale)` pairs**: `w1_weight_bits` vs
  `weight_from_panel` and verbatim v1 decoder → 0 mismatches incl. scale 127.
  Fast path `w1_e2m1_valu_f32(nib) * 2^(sc-127)` == `w1_weight_fast_bits` for
  all `16×252` scales 1..252 (max E2M1 `6*2^125` finite; min `0.5*2^-126=2^-127`
  exact subnormal).
- **Special scales**: `0` = two-step `*2^-64 * 2^-63` (exact, no error);
  `253/254` overflow to ±Inf for large mantissa (`sc!=255` sets
  `kErrNonFiniteCompute`, zero mantissa stays `+0`); `255` returns canonical
  `0x7FC00000` and sets only `kErrScaleNaN` (no compute-nf double-count).
  Kernel fast/slow dispatch uses the same `sc==0||sc>=253` predicate.
- **Activation**: `c=16*tanh(y/16)` (`y*0.0625` exact), `r=(c>0)?c:0`,
  `a=r*r`; NaN→`0x7FC00000`; ±0/−finite→`+0`; +Inf/FLT_MAX→`256.0`
  (`0x43800000`); never `-0`. Tanh: odd poly `<0.5`, Cody-Waite exp + TwoSum
  `(1-e)/(1+e)` + residual div for `[0.5, 9.02)`, exact ±1 for `>=9.02`;
  sign restored by OR (`v_bfi`), ±0/±Inf/NaN exact. Test swept 400k floats
  (200k random bits + 200k dense `[0,10]`): max 1 ULP vs double and 1 ULP vs
  glibc `tanhf`, hashes `hash_tanh=0x3f46d5d7f70ad7f2`
  `hash_relu2=0x18c041085a4284cd` (stable across GCC/Clang/UBSan).
- **Accumulation order**: CT=1 fast unroll x/y/z/w halves = k ascending
  0..31; CT=2..4 rotation wi=0..3, half=0/1, jj=0..3 = ascending; slow path
  half=0..7 = ascending; one `__fmaf_rn(w, x, acc)` per k per active token;
  host oracle uses `fmaf` with `-ffp-contract=off -fno-fast-math` and denorm
  IEEE → bit-exact with GPU mode (`denorm32=3, ieee=1`). Host
  `FAST_PATH_EMULATION` mirrors CT=4 order vs reference: 0 mismatches.
- **Masks**: fused `active = ballot(a!=0 for any active token)`,
  `force = ballot(!finite||-0) | force_static[eid][ng]`;
  unfused builder computes identical from `mid`; `active|force ==
  build_w2_v2_masks_host` contract (NaN != 0 is true → active+force; -0 not
  active but forced; static force bits OR'd). Special fixture `N=96,K=96`
  proves NaN/0/+inf/-inf/subnormal/-0/inf/sNaN + scales 0/253/254/255:
  mid/mask bit-identical ref↔dense, `err=0x0e`, no -0.
- **Error bits**: kernel flags `kErrScaleNaN(0x2)`, `kErrNonFiniteInput(0x4`
  scan all K×CT), `kErrNonFiniteCompute(0x8)` (weight Inf / y,a nonfinite),
  `kErrRouteTable(0x80)`; reduced per wave via 8-bit ballot OR then lane0
  atomicOr; matches oracle bit-for-bit.

### Bench timing / gates

- AB/BA alternate per rep (`r&1`), `flush_and_sync()` launches
  `w1_flush_kernel` over the full 64 MiB buffer + `hipDeviceSynchronize()`
  **before every timed arm** (and before every build timing rep); events on
  default stream bracket 1 launch (fused) or 2 launches (unfused W1+builder);
  stop event synchronized + elapsed; medians over `reps`, standalone builder
  mean. Warmups run before timing (flush+sync flushes their tail).
- Sweep gate: `ParityDiffs::ok()` (mid/active/force vs oracle, unfused-vs-fused
  mid/active/force/err, w2 mask, neg-zero, err diffs) **and** fixture exact
  zero/active counts **and** `err_oracle==err_unfused==err_fused==0`.
  Special gate: same parity + exact `0x0e` (`ScaleNaN|NonFiniteInput|
  NonFiniteCompute`) for all three. Any failure flips verdict/exit 1.

### Explicit memory budget (recomputed independently)

| Scope | `--flush-mb 128` (max) | `--flush-mb 64` (run) |
|---|---:|---:|
| GPU (nibbles+scales+x+mid+force+2 masks+route/err/slack+flush) | 205,163,840 B (195.659 MiB) | 138,054,976 B (131.659 MiB) |
| Host live bound (packed expert 1,958,400 + 3 mid 1,152,000 + 7 masks 84,000 + force 10,800 + x 24,576 + route 320 + ids 160 + 2 timing vecs @4096 32,768 + 64) | 3,263,088 B (3.112 MiB) | same |
| **Total** | **208,426,928 B = 198.771 MiB < 200 MiB** | **141,318,064 B = 134.771 MiB** |

`static_assert(kGpuTotalMax + kHostBound < 200 MiB)` enforces it at compile time.
`SWEEP_END` should print `size_budget_gpu_mib=195.66 size_budget_host_mib=3.11
size_budget_total_mib=198.77` (max-128 values) regardless of run flush.

## 5. Host test suite (CPU 7, read-only source)

Built out-of-tree in `/tmp/halomesh` (removed after) with:
`-std=c++20 -Wall -Wextra -Wpedantic -Wshadow -Werror -ffp-contract=off
-fno-fast-math` (+ `-fdenormal-fp-math=ieee` for clang; UBSan clang adds
`-fsanitize=undefined -fno-sanitize-recover=all`).
Toolchains: GCC 16.2.1, Clang 23.1.8. GCC, Clang, and Clang-UBSan logs are
**byte-identical** (`cmp`) and contain:

```
DECODE pairs=4096 mismatches=0 special_scale_flags_ok=1 v1_weight_mismatches=0 v1_fast_mismatches=0 v1_nibble_mismatches=0
ACTIVATION specials_ok=1 max_ulp_double=1 max_ulp_libm=1 neg_zero=0 hash_tanh=0x3f46d5d7f70ad7f2 hash_relu2=0x18c041085a4284cd
PACK small_mismatches=0 flash_mismatches=0 flash_bytes=1958400
SMALL N=128 K=128 U=12 mid_elems=5120 C1to4_mismatch=0 ref_dense_mismatch=0 w2_mask_mismatch=0 err=0
NEGATIVE_CONTROLS ok
SPECIAL_SCALES err=0x0e scale_nan=1 input_nf=1 compute_nf=1 mid_nan=1 mid_zero=1 no_negzero=1 mask_mismatch=0
FAST_PATH_EMULATION N=64 K=64 C=4 mismatches=0
FULL M=1 U=10 N=2400 K=1536 s=0.85 rows=10 active_bits=3600 mask_mismatch=0 err=0
FULL M=4 U=36 N=2400 K=1536 s=0.85 rows=40 active_bits=12960 mask_mismatch=0 err=0
ALL_TESTS_PASS
```

## 6. Findings

No blocking (CRITICAL/HIGH/MEDIUM) issues. Non-blocking notes:

1. **LOW / cosmetic** — CLI unknown flag with non-numeric/missing value reports
   `BENCH_ARG_BAD` / `BENCH_ARG_MISSING` instead of `BENCH_ARG_UNKNOWN`
   (`--bogus x`, `--bogus` alone). Still exits 1 with a clear message.
2. **LOW / cosmetic** — `median_of()` sorts `unfused_ms`/`fused_ms` in place
   before `mean_of()` sums them in double; mean value is mathematically the same
   (last-bit sum-order difference only). `unfused_mean/fused_mean` are display
   fields; medians/speedup unaffected.
3. **INFO** — `w1_launch_*` early-returns `hipSuccess` on `U==0` without
   writing `err_flag`; kernel itself rejects `U==0` with `kErrLaunchContract|
   kErrInvalidDim`. Bench never passes `U==0` (`U=10/36` fixed).
4. **INFO** — `s_load_b512` x loads are uniform by contract (`readfirstlane`
   route/tok/rows); if a future caller feeds lane-divergent route entries the
   scalar-x assumption must be revisited (documented in `REPORT.md`).

## 7. Exact safe target invocation (`framework-3`, isolated)

Pre-run hash check (expected `6dee5ae7...`) then default 10 reps / 2 warmup /
64 MiB flush (explicit peak **134.77 MiB** total incl. host bound):

```bash
cd /path/to/w1_relu2_fused_v2
sha256sum w1_relu2_fused_v2_bench   # must print 6dee5ae7e8f3e0a7c93851229f1cdefd5ca07faea1b9ee3ef80657c551e6509d
./w1_relu2_fused_v2_bench --reps 10 --warmup 2 --flush-mb 64
```

- Expected: 1 `BENCH_DEVICE` line, 8 `RESULT` lines (`M=4 U=36` then `M=1
  U=10`; `s=0.00/0.70/0.85/0.90`) each with `mid_diffs=0/0 active_diffs=0/0
  force_diffs=0/0 uf_f_diffs=0/0/0/0 mask_diffs=0 err_oracle=0 err_unfused=0
  err_fused=0 verdict=PASS`, 2 `SPECIAL` lines with `err_*=0x0e
  err_bits_ok=1 ... verdict=PASS`, and `SWEEP_END parity_points=10 parity=PASS
  size_budget_gpu_mib=195.66 size_budget_host_mib=3.11
  size_budget_total_mib=198.77`; exit code 0.
- Run time is dominated by the single-thread CPU oracle parity prep (~1.5B
  FMAs over 10 points), allow ~1-3 min; memory ~135 MiB.
- Do **not** add `--flush-mb 128` unless the node is free (still bounded at
  198.77 MiB, but 64 MiB already exceeds gfx1151 MALL/L2).

## 8. Containment

- Study dir and `HaloMesh-dspine2/` were opened read-only; pins/SHAs/mtimes
  unchanged at end.
- No `ssh`, `scp`, `hipcc`, GPU launch, or `hw-runs/` access. All CPU compiles/
  runs pinned to CPU 7 (`nice 19 ionice -c 3 taskset -c 7`).
- All `/tmp/halomesh/rev12*` scratch removed. Report written only to
  `./work/review-micro12-sec/REPORT.md`; worktree git status shows only `?? work/`.
