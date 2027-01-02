# LD-DEC29: `flash_prefill_dsa_wmma` (Mistral 5 Flash TP=3 DSA prefill, gfx1151)

Untracked deliverables in `work/flash-prefill-dsa-wmma/`; no tracked files touched.

**Geometry confirmed from `dsa_m4_splitk_spec.hpp` + `.hip`:** `H=32` heads/rank,
`D=256`, `K=2048` selected keys/token, one shared compressed K/V row (`2*D`
values) per selected position across **all 32 heads** of a token. Row layouts
match byte-for-byte: `F16=1024B`, `FP8<256>=520B`, `FP8<128>=528B`; `score =
dot * 2^-4 + 0`; deterministic `splitk_exp`/`splitk_step`/`splitk_combine`.

## 1. Kernel design

**Why WMMA works for arbitrary per-row sparse lists (no union):** tile the
`16` heads of one head-group as WMMA M, selected keys as WMMA N, output dims as
PV WMMA N. Every key tile serves 16 heads at once, exact list order, any
`idx[m][0..n)`, `M >= 1`; `shared_tile` (`tile_indices[m/16]`) is a second
index mode sharing the same kernel body.

**Arm B (`flash_prefill_dsa_wmma_kernel<Row,SHARED>`):**
- CTA = 2 waves (64 thr), grid `2*M*S` ordered `((m, s), hg)` so hg pair (and
  consecutive tile tokens) share KV in L2/MALL.
- wave 0: stage Q once (`32x16` 16B strips = 8 KiB), per 16-key block do
  16x `v_wmma_f32_16x16x16_f16_w32` QK (`16 heads x 256D`), DPP-tree block
  max/sum (`ror8,xor1,xor2,ror4`), deterministic `splitk_exp`, P->F16 RNE into
  512B LDS `s_p`, alpha into 64B `s_alpha`, PV dims 0..127 + epilogue.
- wave 1: helps load V while wave 0 does softmax (after QK barrier), PV dims
  128..255, epilogue. 3 barriers/block + 1 end barrier = 16-key pipeline:
  `K load -> barrier -> QK -> barrier -> (softmax || V load) -> barrier -> PV`.
- LDS union: `s_q` 8192 + `s_buf` (K strip / V transpose) 8192 + `s_p` 512 +
  `s_alpha` 64 + `s_bad` 4 = **16,964 B**.
- K load = direct 16B strip copy (F16) or 8-e4m3 decode + `v_cvt_f16_f32`
  (FP8, scale validity `s>0 && bits(s)<inf` -> NaN); V load scatters 8 half
  per chunk into `s_v[dim][key]` so PV B-frag is contiguous 32B.
- Block softmax: `alpha = exp(m_old - new_max)` (fixed one real bug: first
  draft used `block_max`), `p = exp(s - new_max)`, `l = fma(l, alpha, sum_p)`,
  `acc *= alpha` then PV WMMA; nonfinite score row -> `l=NaN, alpha=1, p=0`;
  all-masked block skipped; OOB `<-1`/`>=rows` -> `invalid`, `-1` pad skipped;
  empty -> `empty`, nonfinite -> `nonfinite`.
- Split-K `S` (bench uses 1 and 4): contiguous 16-key block bounds; writes
  `State[s][m*H+h]` (`{max,sum}`, 256 dims), `flash_prefill_dsa_merge_kernel`
  (64 thr/CTA, grid `M*H`, left fold `splitk_join/combine`, 2 dims x 2 halves
  per thread) normalizes and validates. Empty splits write identity `{−inf,0}`.

**Arm A (`flash_prefill_dsa_dpp_kernel<Row>`):** 512 threads (16 waves) per
token, 2 heads/wave, 16-lane DPP dot exactly matching
`dsa_m4_splitk` `splitk_dot_lanes` + serial `splitk_step/combine`; 8-key F32
KV tile in LDS (16 KiB) decoded once per row. Bit-identical to
`arm_a_emu` and <=1.8e-7 vs serial FP32 (host).

**F16 vs BF16 WMMA:** `v_wmma_f32_16x16x16_f16_w32` (`__fp16` ext16). F16
exactly represents F16 KV + E4M3 values and gives 10-bit Q/P mantissas; avoids
the known gfx1151 BF16-WMMA subnormal FTZ. Bench still probes actual F16 WMMA
subnormal V and P inputs (`SUB_PROBE`) and prints `preserved|ftz`; host emu
assumes preserved. Main timing fixture stays normal-range.

## 2. Offline gfx1151 ISA audit (ROCm LLVM 22, `--cuda-device-only -S`, -O3)

| Kernel | VGPR | SGPR | LDS (B) | priv | scratch | wave |
|---|---:|---:|---:|---:|---:|---|
| `wmma<F16,{tile,row}>` | 136 | 37 | 16,964 | 0 | 0 | wave32 |
| `wmma<FP8<256>,{tile,row}>` | 141 | 39 | 16,964 | 0 | 0 | wave32 |
| `wmma<FP8<128>,{tile,row}>` | 143 | 39 | 16,964 | 0 | 0 | wave32 |
| `dpp<F16>` | 65 | 21 | 16,388 | 0 | 0 | wave32 |
| `dpp<FP8<256>/<128>>` | 65 | 23 | 16,388 | 0 | 0 | wave32 |
| `merge` | 12 | 21 | 0 | 0 | 0 | wave32 |
| `bench_flush` | 7 | 12 | 1,024 | 0 | 0 | wave32 |

F64 instructions in device asm: **0**; `scratch_load/store`: **0**; WMMA f16
opcodes: 54 static (9/variant: 1 QK loop body + 8 PV unrolled, 24 runtime/block);
DPP f32: 180 static.

Occupancy: WMMA CTA = 2 waves; LDS 16,964 B -> **7 CTAs/WGP = 14 waves/WGP =
7 waves/SIMD** (LDS cap; VGPR 136-143 allows 10 waves/SIMD). DPP: 16 waves/CTA,
65 VGPR (alloc 72) -> wave-slot cap 2 CTAs/WGP = 16 waves/SIMD full.
`#pragma unroll 1` on Q-stage + QK loop was the spill fix: 256 VGPR/536B
scratch -> 136-143 VGPR/0 scratch.

## 3. Verification evidence (CPU 9 only, no hipcc/GPU/ssh)

- Host tests `test_flash_prefill_dsa.cpp`:
  - GCC 16 `-O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off
    -fno-fast-math`: exit 0, `HOST_TESTS_PASS`.
  - Clang 23 `-O2`: exit 0, stdout byte-identical (`cmp`).
  - Clang `-O1 -g -fsanitize=address,undefined -fno-sanitize-recover=all`,
    `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`: exit 0, 0 stderr bytes,
    stdout byte-identical.
  - Coverage: exhaustive 65,536 half + 256 e4m3 vs independent refs; 200k
    f32->f16 RNE vs `_Float16` + ties/overflow; 100k `splitk_exp` (max rel
    7.46e-8, max ulp 1); DPP tree uniformity/order; A vs serial FP32 <=1.79e-7
    (K=2048 F16), A/B vs FP64, B vs A <=3.34e-5 (F16 K=2048, FP8 <=9.3e-6);
    row/tile, M={1,4,16}, n={1,7,16,33,256,2048}, `-1` padding, tails,
    duplicates, S=4 and S=7 empty splits (B4 vs B1 <=9e-5), deterministic
    repeat, sharp peak (B == V_peak exact), OOB rows/-2 -> invalid, n=0/all -1
    -> empty, Q NaN / K Inf / V Inf / FP8 bad scales 0,-1,+inf,NaN / e4m3 NaN
    -> nonfinite, n>K invalid.
  - Mutations: e4m3 `2^-9 -> 2^-8` fails (`e4m3 mismatch x=0x01`); f16 tie
    `(q0&1) -> (q0|1)` fails (`f16 rne mismatch`); WMMA alpha wrong-formula
    mutation fails 40+ cases.
- Output cal lines: FNV pins `K=2048 F16 A=4b1fe5ac74eb2c9d` (matches dsa DPP
  lane order), `B=30bdd74af1b0bc75`; `max_B_vs_A=3.335e-05`; sharp `0.000`.
- `.hip` syntax: Clang `-x hip --offload-host-only` and `--offload-device-only
  --offload-arch=gfx1151 -nogpulib` clean on both `.hip` files.
- **Mock-HIP + emu-dispatch bench flow** (host-only compile of the real bench,
  fake `hipLaunchKernel` calls the same spec emus + fake A=2.0/B1=1.0/B4=1.5ms
  events, flush 64 MiB): `--reps 1 --warmup 0 --flush-mb 64` -> exit 0, 0
  stderr, 78 `verdict=PASS` lines, `SHARP` 0.0, `SUB_PROBE` preserved,
  `SIZE_BUDGET tracked_peak_mib=143.250 cap_mib=240.000`,
  `BENCH_SUMMARY formats=3 modes=2 Ms=4 cases=24 parity=PASS speed=PASS`.
  CLI: `--help` 0, `--reps 0`/`--reps abc` exit 2.
- Literal bench flow: poison A=0x55, B1=0x33, B4=0x66, states=0x77; sticky
  `d_err` allocated with buffers, cleared before warmup, never reset in reps;
  warm_err/end_err printed; all four poisons compared; A/B emu full at M=16,
  spot {0,M/2,M-1} at M=32/64/128; FP64 token0 ref; OOB/empty/Q-NaN/K-Inf/
  V-Inf/FP8-bad-scale/e4m3-NaN/tile-OOB; sticky err proof; sharp M=16 row+tile;
  subnormal V/P probes.

## 4. Benchmark run (real silicon command, not run here per containment)

```sh
hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror \
  -ffp-contract=off -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  -fhip-fp32-correctly-rounded-divide-sqrt --offload-arch=gfx1151 -I. \
  -o flash_prefill_dsa_bench flash_prefill_dsa_bench.hip -lamdhip64
./flash_prefill_dsa_bench --reps 10 --warmup 2 --flush-mb 64
```
(`--reps N --warmup N --flush-mb N`, strict digits, `--help`). 24 RESULT lines
= 3 formats x {row, tile} x M={16,32,64,128}; AB/BA/B4 rotation each rep, flush
before every timed launch, event median/min/max. Metrics: us, FLOPs
`4*M*H*D*n`, TF/s + %59.4 peak, logical/unique-DRAM GB/s + %212, roofline
`max(flops/59.4T, unique_bytes/212G)`, speedups vs Arm A, all parity errors.

Roofline intuition (model, NOT measured): per token `4*32*256*2048 = 67.1M`
FLOP -> 1.13 us @59.4T; F16 KV unique 2 MiB -> 9.9 us @212 GB/s (row mode),
FP8-row 1.07 MiB -> 5.0 us; tile mode divides unique bytes by 16 rows -> compute
bound. Arm A issue estimate ~8-10 us/token (2M wave-inst/token), Arm B ~90-250k
wave-inst/token incl FP8 decode. Expect B1 ~2-4x row (DRAM/dispatch bound),
~4-6x tile; B4 (S=4) fixes M=16/32 tail CTAs (2*M*S=128-256 CTAs vs 32-64)
at ~2-5% state+merge traffic (M=128 S=4 state 16.9 MiB ~0.16 ms vs ~0.4 ms
tile attention, more at row). Next levers: 4-wave CTA (8 CTAs/WGP possible with
same 16.9KB? no, 4 waves share one KV better for tile mode: load K/V once for
4 tokens x 2 hg), LUT e4m3 decode, double-buffer K/V (`s_buf` 2x8KB stays
<=32KB if P aliases? 16+16+0.5=32.5KB just over), P in regs transpose.

## 5. Red-flag scans

`perf_redflag_scan.py --files <4 files>`: 124 hits, all triaged:
- `FP64_IN_KERNEL` (49): **False positive** - host `double` stats/FP64 ref/
  printf in bench only; device asm `_f64` count = 0.
- `ATOMIC_OR_VOLATILE` (18): **Justified** - cold-path `atomicOr` error flags +
  `asm volatile("" : "+v"(acc[t]))` scheduling barrier keeping PV WMMA order
  and 0 spills.
- `BARRIER_ADDED` (13): **Justified** - 3/block CTA pipeline barriers + end
  barrier; bench event/sync/flush framing.
- `LOGGING_IN_PATH` (34): **False positive** - bench/test stdout only.
- `ALLOC_IN_PATH` (2): **False positive** - `HostBuf/DevBuf` pre-alloc once.
- `KERNEL_CHECKS` (3): **False positive** - launch-shape `trap` guards.
- `UNROLL_OFF` (2): **Justified** - unroll 1 on Q-stage/QK cut 256 VGPR/536B
  scratch -> 136-143 VGPR/0 scratch (measured).
- `WAVE64` (3): **False positive** - `-mno-wavefrontsize64` flag/comments.
- ml_redflag_scan: `NAN_MASK` x8 in tests only, deliberate NaN tests (FP).

`find_litter.py work/flash-prefill-dsa-wmma`: **0 candidates**; `git status`:
only `?? work/`; `/tmp/halomesh/lddec29` scratch deleted.

## 6. Files (SHA-256)

| File | SHA-256 |
|---|---|
| `flash_prefill_dsa_spec.hpp` | `48904f908f4d04abbbdb86d19f8ca379ca176faca10181041e06418e184e32ed` |
| `flash_prefill_dsa_gfx1151.hip` | `8a6375e1eca36fef5f817993a81a21803266f89aebc0a64876c50facba311cc4` |
| `flash_prefill_dsa_bench.hip` | `c15a39a19f162d713cb588784805a3fe68d384a2baea5eab6f3eeb8251fa2d64` |
| `test_flash_prefill_dsa.cpp` | `d023ecbd8a498333ca3d220c12a944bbde5403c96e8c395ca36b00b4e94b8349` |

Not run here: real-silicon parity/timing/subnormal observation (needs GPU/hipcc
per section 4); bench gates it end-to-end (exit non-zero on any mismatch/
slower-than-A).
