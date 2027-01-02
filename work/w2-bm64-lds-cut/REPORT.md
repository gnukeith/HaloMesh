# LD-DEC28 implementation report: Routed U2 W2 BM64 LDS cut (35,072 -> 26,112 B, 3 -> 5 CTAs/WGP)

Scope: `kernels/hip/linear.hip` (`grouped_project<false,false,64,Panel::padded>`, U2 + raw).
Containment: no tracked edits, no `hipcc`, no GPU, no `ssh/scp/cargo`, no `hw-runs/`. All commands pinned `taskset -c 7`; all deliverables under `work/w2-bm64-lds-cut/`.

## Result

- Stock: `a[4]+weights[4]` = **35,072 B LDS**, 32 static WMMA, runtime-isa **130 VGPR / 44 SGPR**, 3 CTAs/WGP = 6 waves/SIMD.
- Cut: `a[3]+weights[3]` = **26,112 B LDS** (`-8,960 B`, `-25.6%`), 24 static WMMA, 0 private scratch, 15 vs 11 barriers per 24-block CTA.
- Occupancy math (512 B granule, 128 KiB/WGP): `ceil512(26,112)=26,112`; `floor(131,072/26,112)=5` CTAs/WGP (5x=130,560 <= 131,072) = **10 waves/SIMD** (+66.7% vs 6). Needs `V <= 144` for 10 waves: stock is 130, cut drops `next_x[4]`/`next_scale[4]` to `[3]` and does 3/4 the unrolled live block working set. Offline clang-22 gfx1151 asm shows cut uses **49 fewer VGPR** than stock (raw 204->155, U2 234->185), 0 scratch; hipcc count still to confirm on dev build host.
- 0-ULP: identical K32 `b=0,1,2` order, identical `lo+hi` WMMA pairs, `rintf` at every K32, `p*sx` then `fmaf(s,sw,total)`, identical U2 `unpack_scale2` + 255 reject, identical BF16 epilogue `store` + nonfinite reject.

## LDS byte math

| Buffer | Count | Bytes each | Stock | Cut |
|---|---:|---:|---:|---:|
| `BfTile<64>` payload | 8 | 4,096 | 32,768 | (6 stages) 24,576 |
| Act scale `float[2][32]` | 4 / 3 | 256 | 1,024 | 768 |
| Weight scale `float[64]` | 4 / 3 | 256 | 1,024 | 768 |
| Padding `u32[8]` | 8 / 0 | 32 | 256 | 0 |
| **Total** | | | **35,072** | **26,112** (=51x512) |

Thresholds: 4 CTA <=32,768 B (cut slack 6,656 B); 5 CTA <=26,112 B (cut exact: 5x26,112=130,560); 6 CTA needs <=21,504 B and V<=120 (not reachable without dropping scales/decode, so 5 CTA is the clean max).

Why depth 3 (not depth 2 / depth 4):
- Depth 4 zero-pad = `8*4,352=34,816 B` still >32,768: would require moving scales out of LDS.
- Depth 2 (`a[2]+w[2]`, 17,408 B) allows 6 CTA only if V<=120 and doubles chunks/barriers (12 chunks -> 23 barriers vs 11); prior W13 stream experiment showed depth-2/barrier blowup regresses badly.
- Depth 3 divides 24 blocks exactly (8 chunks), hits 26,112 B exact, and adds only **+4 barriers/CTA** (15 vs 11, +36%).

## Schedule + zero-pad swizzle

Per chunk `z += 3`:
1. load `next_x[3]`/`next_scale[3]` from global (issued before top sync like stock);
2. `if(z) sync_lds()` retires previous compute reads;
3. threads with `slot=t%4 < 3` (`wc=t/4`) unpack U2 code + decode 16B FP4 -> 2 fragments + scale into `weights[slot]`; `192/256` threads active (**no wasted global 16B loads**; t%4==3 skips fetch too);
4. store 3 activation strips/scales into `a[0..2]`; `sync_lds()`;
5. prefetch `fetch(z+3)` into `next_w` (1 load/thread, same 16B/row/block coalescing);
6. compute `b=0,1,2` in ascending K order; epilogue unchanged.

Zero-pad bank stagger (replaces 32 B padding):
- `strip row = strip_row(r,j) ^ (2*stage)` shifts each stage by 2x16 B = 32 B = 8 banks (same as `+32 B` padding).
- scale index `c ^ (8*stage)` shifts by 8 banks (same as stock `+8*b` banks).
- Both are involutions, so store and read use the same addressing; per-quarter weight staging is 6 active lanes -> 6 distinct 16 B groups (no-swizzle would be 3-way; verified in `check_bank_invariants`); weight scales 6 distinct banks; activation strip staging 8 distinct groups; activation scale keeps stock 2-way row-pair profile.

## Lifetime / barriers

Slots: `a[0..2]`, `weights[0..2]`. Barrier A (`if(z)`): retires prior chunk compute reads before next chunk writes. Barrier B (post-stage): publishes writes before reads. Checker runs 1..25 blocks; stock barriers `2*ceil(b/4)-1`, cut `2*ceil(b/3)-1`; 24 blocks: 11 vs 15. Mutations: drop A -> WAR; drop B -> read-before-barrier-after-write; both mutations detected for both stock and cut.

## Patch

`w2_bm64_lds_cut_vs_cand_c_v4b.patch` (7,210 B, `kernels/hip/linear.hip` only):
- adds `W2Stage`/`W2Act` (4,352 B each), swizzle helpers, `grouped_w2_cut()` right after `grouped_tile()`;
- `grouped_project` dispatch: `if constexpr (!First && !Shared && Rows==64 && Layout==Panel::padded)` -> `grouped_w2_cut` when `blockIdx.y < count`; W13/Shared/BM16/32/compact paths untouched.
- Applies clean standalone to Track1 and Track2, and stacks in both orders with `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` on both trees (`git apply --check -C3 --whitespace=error`).

## CPU verification (all run on CPU 7)

Exact commands:
```
g++ -std=c++20 -O2 -Wall -Wextra -Werror test_w2_bm64_v2.cpp -o t && ./t
clang++ -std=c++20 -O1 -g -fsanitize=address,undefined ... test_w2_bm64_v2.cpp -o t && ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=halt_on_error=1 ./t
clang++ -std=c++20 -O2 -g -fsanitize=address,undefined ... (same)
g++ -std=c++20 -O2 -Wall -Wextra -Werror -DW2_SPEC_USE_UPSTREAM -I. -I<track>/kernels/include -I<track>/kernels/hip test_w2_bm64_v2.cpp -o t && ./t
clang++ -x hip --cuda-host-only -fsyntax-only --offload-arch=gfx1151 -std=c++20 -O2 -Wall -Wextra -Werror w2_bm64_v2_bench.hip
```
Observed:
- GCC `-O2`: **34,872 checks, 0 failures**.
- Clang `-O1` ASan+UBSan (leaks on): **34,872 checks, 0 failures**.
- Clang `-O2` ASan+UBSan (leaks on): **34,872 checks, 0 failures**.
- Upstream Track1 (`cand-c-v4b-cross`): **120,544 checks, 0 failures**.
- Upstream Track2 (`spellbreak-c-v2-cross`): **120,544 checks, 0 failures**.
- Patched `linear.hip` host HIP syntax check both tracks: exit 0.

Coverage: exact struct sizes/occupancy/barriers/bank profiles; lifetime + 8 dropped-barrier mutations; primitives + upstream sweeps; K32 rint/order/fma counterexamples + crafted H/1/1/0 order mutation + no-rint + wrong-swizzle mutation; U2 all LUT bytes/positions/exception pages/patch-to-255; ragged rows/blocks/widths/starts; production W2 shape hidden=768,k=5120; full multi-tile problem with distinct 0xA5/0x5A poison; hand check 2048 -> `0x4500`; NaN/Inf activation/scale/LUT255; `scale(254)=2^127` (`0x7f000000`, LUT `0xfefefefe`) finite + overflow reject; CLI strict parser/dupes/bounds/help; budget reserve-before-allocate/leak ordering; sticky first-wins error; exact plan peak `233,821,864 B`.

## Offline clang-22 device asm audit (not hipcc)

Command:
```
/usr/lib64/rocm/llvm/bin/clang++ -x hip --cuda-device-only --offload-arch=gfx1151 \
  -nogpulib -std=c++20 -O3 -DHM_TARGET_WGPS=20 -Ikernels/include -Ikernels/hip \
  -S kernels/hip/linear.hip -o linear.s
```
| kernel | LDS | private | VGPR | static WMMA | static rint |
|---|---:|---:|---:|---:|---:|
| stock raw | 35,072 | 0 | 204 | 32 | 128 |
| stock U2 | 35,072 | 0 | 234 | 32 | 128 |
| cut raw | **26,112** | 0 | **155** | 24 | 96 |
| cut U2 | **26,112** | 0 | **185** | 24 | 96 |

(Bench standalone: Arm A 35,072 B/218 VGPR, Arm B 26,112 B/169 VGPR, private 0.)

## Bench harness (`w2_bm64_v2_bench.hip`)

- Shapes: M=1024/2048/4096, hidden=768 (K=768, 24 blocks), N=5120, E=384, TopK=6, balanced+skewed (tiles 384 / 408,440,568).
- Output slots folded into <=4096-row batches (M1024: 2, M2048: 3, M4096 balanced 6 / skewed 7 batches); total tiles/CTAs/weight reads identical; grid.x=80 always.
- Strict `<240 MiB` combined device+host tracker:
  - persistent exact: arena20 39,936,000 + table 55,296 + flush 67,108,864 + sink 1,024 + err 4 = **107,101,188 B**;
  - max shape (M=4096 skewed, 568 tiles): shape_dev **82,156,196** + parity host (outA 41,943,040 + chunkB 2,621,440) -> **plan peak 233,821,864 B (222.990 MiB)**, slack **17,836,376 B (17.010 MiB)**; assert tracker.peak <= plan.
  - `HostBuf`/`DevBuf` both reserve before allocating; all persistent owners + phases in inner `{}` so destructors release before `tracker.current != 0` leak check.
- Parity: one `hipMemsetAsync(d_err,0)` per shape before warmup/parity; Arm A poison 0xA5, Arm B poison 0x5A; full memcmp over every batch row/col + zero sentinel survival; sticky d_err checked after parity and after timing (never reset inside timed loop).
- Timing: flush 64 MiB, events around batch launch loop, warmup 2, AB/BA reps 10, chronological `samples_ms` preserved, median/min/max + TFLOPS; `--reps/--warmup/--flush-mb/--arena-experts` strict whole-token parser, duplicates rejected, `--help`.
- Build/run on dev host:
```
hipcc --offload-arch=gfx1151 -std=c++20 -O3 w2_bm64_v2_bench.hip -o w2_bm64_v2_bench
./w2_bm64_v2_bench --reps 10 --warmup 2 --flush-mb 64
```
- Acceptance asserts: Arm A shared in [35,072,35,584] & >32,768; Arm B shared in [26,112,26,624] & <=32,768; private=0; maxThreads>=256.

## Red-flag scans

- `ml_redflag_scan.py --files ...`: **7 CHECK, 0 HIGH**. All false positives: `NAN_MASK` = the mandated `isfinite`/reject semantics mirroring `store`/`bf16`; `SUBSET` = synthetic 1000/100-byte budget-limits in unit test.
- `perf_redflag_scan.py --files ...`: **17 HIGH, 32 CHECK**. Disposition: `DEBUG_BUILD` (2) = test build comment false positive; `BLOCKING_COPY`/`HOST_SYNC` (17+3) = init/parity-only host setup/compare, outside timed loop (timed path only flush + events); `FP64` (3) = host `printf`/FLOP math false positive, no double in device code; `LOGGING` = host JSON/help only; `ATOMIC` = existing first-wins err CAS; `BARRIER_ADDED` = intended depth-3 pipeline (+4/CTA, lifetime-proved necessary); `ALLOC_IN_PATH` = load-time only. `patch` scan clean.

## Deliverables

| File | Bytes | SHA-256 |
|---|---:|---|
| `w2_bm64_lds_cut_vs_cand_c_v4b.patch` | 7,210 | `54dca56648e6fa1c62e3ecd64f6b859200b5d715efbaab4e02b82b84519317e4` |
| `w2_bm64_v2_spec.hpp` | 47,443 | `f7174a5d48d6e5703721aadfd7c1cb8f6e0ca1df66ee069767a2b0403af81fd4` |
| `w2_bm64_v2_bench.hip` | 45,275 | `ca3b2e746645b8a8e5cc6b3bd39ba469debf0c18634bca41dfd2fc8d39281d11` |
| `test_w2_bm64_v2.cpp` | 32,278 | `b15fedaf0f02c4fbbcffda1fdae5b5b143378d16c75d2dceb9382ff42a7945c5` |

## Next gate (dev build host + GPU)

1. Cross-compile `linear.hip` with the real toolchain, confirm `grouped_project<false,false,64,padded,U2>` LDS `26,112 B` and `VGPR <= 144` (target ~120-130, 0 spills; clang22 delta says -49).
2. Run `w2_bm64_v2_bench --reps 10 --warmup 2 --flush-mb 64`; gate Arm B >= Arm A on all 6 shapes and verify `correct:true` + numRegs/shared print.
3. Then 400K cold prefill ABBA + exact greedy parity on both tracks.
