# LDU-REV-MICRO17: Independent Stage 4 Pre-Deploy Review (Reviewer B)

Track 3 `flash_prefill_ffn_bench` (`LD-DEC21`), gfx1151. CPU 7 pinned for every command. No `hipcc`, `ssh`, `scp`, `cargo`, GPU, or `hw-runs/` access.

## Verdict

**APPROVE**

No blocking correctness, barrier, race, memory, or hygiene findings. Two low-severity documentation mismatches in the locked `REPORT.md` (numbers only, not the binary or `audit.log`). Safe CLI command:

```bash
./flash_prefill_ffn_bench --reps 10 --warmup 2 --flush-mb 64
```

Run from the locked artifact directory on the compute node. Expect exit 0, 84 stdout lines, empty stderr, and final line `BENCH_SUMMARY shapes=8 modes=7 cases=56 parity=PASS speed=PASS verdict=PASS`.

## 1. Integrity and permissions (START == END == PINNED)

`stat -c "%a %n"` at start and end: dir `0555`, `flash_prefill_ffn_bench` `0555`, all `.hpp`/`.hip`/`.cpp`/`REPORT.md`/`audit.log`/`SHA256SUMS` `0444`.

`sha256sum -c SHA256SUMS` at start and end: all five `OK`.

Start and end `sha256sum`:

```text
d882d6575ea700371c3e5ebaa0e8ddcf7d3b89a1883ccbd69c230ba90f2c52e4  flash_prefill_ffn_bench
39acb70931f85f2323a454c33c7e7c584961a8b99825eb0b4bf688385c023c5e  flash_prefill_ffn_spec.hpp
f26f44763ebebf024fe21ba407b36fdb4535c53549cbbfd3130ba76204722277  flash_prefill_ffn_gfx1151.hip
41edd4b0eff990d2abdec9642aa783691bae9d22baff0f0f472988d4ba741994  flash_prefill_ffn_bench.hip
63715f0c9e2773f3f476481eb335e50e8ed0c1ab2020973306bb6e790ae982a1  test_flash_prefill_ffn.cpp
```

All match the pinned hashes.

## 2. Independent gfx1151 ISA and `.kd` audit (copy in `/tmp/rev-micro17-sec`)

```text
VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
27 14 0 0 0 0 flashprefill::dequant_mxfp4_to_bf16_kernel(...)
90 16 8192 8 0 0 flashprefill::bf16_wmma_gemm_kernel(...)
18 9 0 0 0 0 flashprefill::relu2_bf16_act_kernel(...)
89 24 9216 8 0 0 flashprefill::mxfp4_w1_relu2_bf16_tilemask_kernel(...)
88 25 9216 8 0 0 flashprefill::mxfp4_w2_wmma_skip_kernel(...)
7 14 1024 0 0 0 (anonymous namespace)::bench_flush_kernel(...)
/tmp/rev-micro17-sec/flash_prefill_ffn_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 6, 'images': 1, 'wmma': 24, 'bpermute': 0, 'bfi': 0}
```

`diff -u audit.log audit_fresh.log`: only the image path line differs (`/home/user/flash_prefill_ffn_bench` vs `/tmp/rev-micro17-sec/flash_prefill_ffn_bench`); all 6 kernel resource lines and the summary line are byte-identical. `same_kernel_lines=True`.

Disassembly (`llvm-objdump -d --mcpu=gfx1151` on the extracted `hipv4-amdgcn-amd-amdhsa--gfx1151` image):

- 0 `_f64` ops, 0 `scratch`/`private` refs, 0 `bpermute`, 0 `v_bfi`, 0 spills (`vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0`, `uses_dynamic_stack=false` for all 6 kernels).
- Wave32 in metadata `.wavefront_size: 32`, `workgroup_processor_mode: 1`, and `kernel_code_properties=0x0408` (bit 10 `ENABLE_WAVEFRONT_SIZE32=1`, bit 11 `USES_DYNAMIC_STACK=0`).
- WMMA sites: 8 each in Arm A gemm, W1 fused, W2 skip = 24. `s_barrier` per kernel: 0, 1, 0, 1, 1, 9 (flush reduction).
- Static instruction counts by address line: dequant 439, gemm 685, relu2 1273, W1 6379, W2 1517, flush 162. (REPORT.md table says 1288 / 6435 / 1518 and 17 VGPR for relu2; see Nits.)

`.kd` decoded from device `.rodata` using `AMDHSAKernelDescriptor.h` offsets (rsrc1 at +48, rsrc2 +52, kcp +56):

| kernel | rsrc1 | round32 | round16_64 | denorm32 | denorm16_64 | ieee | wave32 | dyn_stack | grp bytes |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| dequant | `0xe0af0003` | 0 | 0 | 3 | 3 | 1 | 1 | 0 | 0 |
| armA_gemm | `0xe0af000b` | 0 | 0 | 3 | 3 | 1 | 1 | 0 | 8192 |
| relu2 | `0xe0af0002` | 0 | 0 | 3 | 3 | 1 | 1 | 0 | 0 |
| W1_fused | `0xe0af000b` | 0 | 0 | 3 | 3 | 1 | 1 | 0 | 9216 |
| W2_skip | `0xe0af000a` | 0 | 0 | 3 | 3 | 1 | 1 | 0 | 9216 |
| flush | `0xe0af0000` | 0 | 0 | 3 | 3 | 1 | 1 | 0 | 1024 |

All match required `ieee=1, round32=0, denorm32=3, denorm16_64=3`.

### W2 skip barrier safety (proved from disassembly)

Offsets relative to W2 (`0xf100`):

- LUT init: two `ds_store_b32` passes at `0x0120` (offset 8192), then `s_waitcnt lgkmcnt(0)` at `0x0764` + single `s_barrier` at `0x0768`.
- Loop: entry `0x071c` (`s_lshl s21, s17, 12` slot), `ds_store_b128` at `0x0754`/`0x075c`, waitcnt `0x0764`, `s_barrier` `0x0768`.
- After barrier: `0x076c s_cbranch_vccz -> 0x1460` (fast LUT path; `s1=-1` set at `0x0734`). Slow path `0x0770..0x145c` sets `s1=0` at `0x13e8` then falls into `0x1460`; `0x1460 s_and vcc,exec,s1; 0x1464 cbranch_vccz -> 0x166c`, so slow path skips LUT and merges at `0x166c` with full exec. Fast path runs `ds_load_b32 offset:8192` at `0x14a4..0x1514` (8 LUT loads), exits via `s_cbranch_vccz 129 -> 0x166c`.
- `b`/`have`/slot are all scalar SGPR state: initial mask skip at `0x01c0..0x0214` loads mask byte with scalar address `s[12:13] + v1(0)` into `v2`; `s_cmp_lt/eq/ge` + `s_cselect` + `s_cbranch_vccz/nz` only; loop mask scan `0x1724..0x1758` same scalar address/per-byte load; next-block exit `0x1758/0x1774/0x17f8 -> 0x051c`; slot toggle `s_xor s17,1` at `0x057c`; loop continue/exit `0x0580 s_and vcc,exec,s1` (s1 = `b>=G`, scalar) + `0x0718 s_cbranch_vccnz -> 0x17fc` epilogue.
- Therefore every thread in all 4 waves sees identical `w2_finite`, `b`, `have`, `nxt`, `slot`, and barrier entries; no thread can skip `s_barrier` while another enters it. `w2_finite==0` forces every block (no mask skip), matching Arm A ascending K.

W1 barrier (`0x04b8`) and Arm A (`0x3f0c` in full file) are unconditional inside the K loop; LUT stores precede `s_waitcnt lgkmcnt(0)` + barrier and all 8 LUT `ds_load_b32 offset:8192` sites in W1 are at `0x11e4..0x1254`, after the barrier.

### `atomicOr` / `tile_nz` mapping and race safety

- W1 epilogue compiles wave-wide ANY votes from SGPR ballot masks (`v_cmp_ne_u32_e64 s0/s1/s4,0,v...` at `0x99b8/0xb698/0xd378` and `vcc` for m=3), converted to bits 1/2/4/8 into `s0=tile_nibble`; lane gate `0x8a88 v_cmp_eq v52(lane),0` + AND with `tile_nibble!=0`; one `global_atomic_or_b32 v1(word byte offset), v0(nibble<<(4*idx)), s[10:11](tile_nz)` at `0x8ae4`.
- Word/shift express `(idx>>3)*4` and `tile_nibble << ((idx&7)*4)`: disasm `v1=(idx>>1)&~3`, `v0=tile_nibble << (4*idx)` (hardware shift masks to low 5 bits, so same as `<<((idx&7)*4)`).
- Independent Python sweep over `N=64..4096` step 64 and `g=0..7` proved W1 nibble word/shift maps to byte `g*G+k16/2` with hi/lo nibble `k16&1`, and never overruns `tile_nz_required_bytes`: `layout_mapping_bad=0`. Max shift 28; all words < 4096 B.
- `launch_mxfp4_w1_relu2_bf16_tilemask` calls `hipMemsetAsync(tile_nz,0,mask_bytes,stream)` before the kernel on the same stream. Same stream then runs W2, so W1 atomics are complete and visible to W2 (kernel-boundary ordering). Within W1, `(blockIdx.x=g, blockIdx.y, wave)` gives unique nibble index `g*(N/16)+(by*4+wave)`, so nibble writes are disjoint; when `G=N/32` is not a multiple of 4 (e.g. N=192) two `blockIdx.x` groups share a word, handled by `atomicOr`. Partial trailing word bytes past `mask_bytes` are never read by W2 (`bx*G+b < groups*G = mask_bytes`). For all 8 bench shapes `mask_bytes` is 4-aligned (224/236 × groups = 224..944, mod4=0).

### Tile coverage and tails

- `idx = g*(N_mid/16) + k16`; byte view `g*G + b`, low nibble `k16=2b` (khalf 0), high nibble `k16=2b+1` (khalf 1), nibble bits mblk 0..3. Verified exhaustively by layout script and host `MASK` test.
- M tail: `groups=ceil(M/64)`; W1 epilogue only sets `nz` for `row < M`, so padding mblks in the last group stay 0 bits (host test M=160 checks `b160[4]=0x20`, `b160[5]=0`; partial-M M=17 poison test leaves padded H/Y sentinels untouched). W2 computes padded mblks with clamped `r_safe=M-1` in separate WMMA mblks, writes only `row < M`. N_mid tail is rejected by `gemm_dim_error` (`N%64==0`), so 64x32 mask-byte coverage is complete.

## 3. Hostile correctness, memory, and harness audit

### Guard and fixtures

- `scales_all_finite_for_skip` rejects any `sc >= 253`; bench computes it from the exact host `scales` array it uploads. Device branch `if (w2_finite)` compiles to scalar loop; `w2_finite==0` executes every block with true +0 A tiles (0*Inf/NaN preserved).
- `SPECIAL_H`: rows 0/1 `0x11` isolated (b>=1 zero, sc 120), rows 2..4 `0x77` sc 253/254/255; test enforces row0/1 nonzero distinct every M row and row4 `0x7fc0`.
- `SPECIAL_Y`: W1 clean rows 0/1 `0x11` sc0/1 isolated, row2 `0x77` sc140, last 32 W1 rows `0xFF` sc120 -> last K32 H block +0; W2 rows 0..4 b0 `{0,1,253,254,255}`, guard rows 16..63 last block sc `{255,254,253}` `0x77`; `w2_finite=0`. Mock sweep prints `guard_block_zero=1 w2_finite=0 guard_nan_bad=M*48 finite_bad=0` (e.g. M=64: 3072), ratio check present. Host sim negative control `bug_ignore_guard` gives 3072 raw-bit diffs; `sp_y_fallback=1`; exact fixture prints `w2_finite=1`.
- Poisoning: `poison_common` memsets `w_bf16` 0xFF full 85 MB, Y alias 0x55 `M*Nout*4`, `h_bf16` 0xAA, `tile_nz` required bytes 0xFF, `y_a` 0x55; `d.flush`/`d.sink` zeroed after alloc. Mock sweep shows poison survives no-op kernels and parity fails (`h_a_diffs=M*Nmid`, `y_a_ref_diffs=M*Nout`, `mask_diffs=mask_bytes`), proving the gate is discriminative.
- Arm B Y alias prefix: max `M*Nout*4` = 5,767,168 B < `w_bf16` 85,065,728 B.

### Memory accounting and CLI

Independent Python budget using spec constants:

```text
gpu 211853328 202.03907775878906
host 36251648 34.572265625
total 248104976 236.61134338378906
tracked 247973904 236.48634338378906
cap 251658240
```

`HostBuf::alloc` and `DevBuf::alloc` call `tr.add(nbytes)` before `new[]`/`hipMalloc` and subtract on failure; `MemTracker::add` fails on overflow (`cur > limit - bytes`). `kMaxFlushMb=64`, `parse_args` pins `--flush-mb 0..64`, total bound = 236.611 MiB < 240 MiB with 3.389 MiB headroom. Slack 128 KiB covers untracked timing vectors (max 16 KiB) and thread part vector.

Mock host compile (`clang++ -x c++ -O2 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`, mock `<hip/hip_runtime.h>` in temp only):

- `--help` exit 0 prints usage.
- `--reps {0,-1,1001,abc,missing}`, `--warmup 1001`, `--flush-mb {65,64x}`, `--bogus 5` all exit 2 with `BENCH_ARG_ERROR ...`.
- Full mock sweep `--reps 1 --warmup 0 --flush-mb 1`: exit 1 (expected no-op parity/speed FAIL), 84 stdout lines, 0 stderr, `SIZE_BUDGET ... tracked_peak_mib=173.486`. Default flush 64 (`--reps 1 --warmup 0`): 84 lines, 0 stderr, `SIZE_BUDGET gpu_bound_mib=202.039 host_bound_mib=34.572 total_bound_mib=236.611 tracked_peak_mib=236.486 cap_mib=240.000`. All 8 EXACT lines `h_pre_zero=0 h_pre_sat=0 h_pre_active=M*Nmid w2_finite=1`; all SPECIAL_Y `guard_block_zero=1 ... w2_finite=0`.
- `time_arm` checks `hipGetLastError()` after elapsed; `run_shape` and `main` add post-shape, final `hipDeviceSynchronize`, and final `hipGetLastError`. `run_arm_*` check every launch return.
- Diffs use `sat_add_u32` (saturates at 0xFFFFFFFF, no wrap-to-zero): `diff_bits_u32`, `scan_h_and_mask`, `compare_y_to_ref`, `compare_y_ab`, host diff helpers. `parse_u32_strict` rejects empty/null/non-digits/plus/minus/overflow/out-of-range.

### Host tests (GCC -O2 and Clang ASan+UBSan)

Commands (CPU 7, temp copy):

```bash
g++ -std=c++20 -O2 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math test_flash_prefill_ffn.cpp -o test_gcc
./test_gcc > out_gcc.txt 2> err_gcc.txt        # exit 0, stderr empty
clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
  -fsanitize=undefined,address -fno-sanitize-recover=all -fno-omit-frame-pointer \
  -fdenormal-fp-math=ieee test_flash_prefill_ffn.cpp -o test_san
ASAN_OPTIONS=detect_leaks=1 ./test_san > out_san.txt 2> err_san.txt  # exit 0, stderr empty
cmp out_gcc.txt out_san.txt   # exit 0
```

Exact output (both identical): `DECODE ... slow_mismatch=0 fast_mismatch=0 fast_tested=64256 special_mismatch=0 special_tested=1280 fast_on_special_mismatch=687 bf16_rne_mismatch=0`; `RELU2 ... max_ulp_double=1 tanh_ulp_mismatch=0 hash_relu2=0x6c32e107fa8f3d7d`; `MASK layout_bad=0 oracle_ok=1 stats_valid=8 stats_zero=6 m160_bytes=6`; `WMMA_SIM exact_shapes=3 exact_h_mismatch=0 exact_mask_mismatch=0 exact_y_mismatch=0 exact_y_ab=0 sp_h_mismatch=0 sp_mask_mismatch=0 sp_sub_bad=0 sp_nan_bad=0 sp_y_ab=0 sp_y_mask_bad=0 sp_y_fallback=1 sp_y_guard_bad=0 sp_y_finite_bad=0 sp_y_ratio_bad=0 sp_y_guard_bug_diffs=3072 skip_parity_bad=0 skip_zero_blocks=3 checker_bad=0 checker_exec=2 order_difference=1`; `CAL_EXACT dense_bad=0 dense_min=45.81 dense_max=95.04`; `CAL_TIMING timing_bad=0 dense_min=82.20 dense_max=98.91`; `CAL_UNIF K1536={84.5,90.0,95.3} K5632={85.9,90.4,95.0} unif_bad=0`; `CAL_STRUCT dense_N7552 dead50=119/236 dead75=178/236 dead75_k16=354/472 struct_bad=0`; `CAL_SPECIAL sc0_h=0x02a1 sc1_h=0x03a1 fast_sc0_h=0x0000 fast_sc1_h=0x0000 sub_bad=0 fast_sub_bad=0`; `MISC validators_ok=1 parse_ok=1 sat_add_ok=1 diff_ok=1 gpu_bound_mib=202.039 host_bound_mib=34.572 total_bound_mib=236.611 cap_mib=240.000 tracked_buffers_mib=236.486`; `HOST_TESTS_PASS`.

### Binary hygiene

- `readelf -h`: ELF64 PIE, x86-64, little-endian. `ldd`: only system libs (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, plus system HSA/DRM/elf/numa/z/zstd). `readelf -d`: no RPATH/RUNPATH. Interpreter `/lib64/ld-linux-x86-64.so.2`.
- `strings -a` scans (host + device image) for `/home`, `user`, `Projects`, `HaloMesh`, `/tmp`, IPv4, emails, key prefixes: 0 hits. Only `/usr/src/debug/glibc...` and `/lib64/ld-linux...` from system debug info; `.comment` = clang 22.0.0.rocm / LLD 22 / GCC 16.2.1; no private host/path/secret. Source scan: no `/home`/private host/secret; `REPORT.md` only mentions placeholder `/tmp/...` and `/tmp/ffn_dec21/` cleanup.

## Findings

### Blocking
None.

### Should fix (documentation only, non-blocking)
1. Locked `REPORT.md` line 144 prints `17 9 0 0 0 0 flashprefill::relu2_bf16_act_kernel` while `audit.log` (and fresh audit) print `18 9 ...`. Line 262 `MISC` test prints `18`; only the table is stale.
2. Locked `REPORT.md` lines 158-160 static instruction counts (1288 / 6435 / 1518) do not match direct `llvm-objdump` address counts on the pinned binary (1273 / 6379 / 1517). Opcode counts (`wmma`, `barrier`, LDS, permlanex, atomic_or) match exactly; binary hashes and audit script output match.

### Nits
None affecting behavior.

## Cleanup

- `/tmp/rev-micro17-sec/` deleted; `test ! -e` => `TMP_ABSENT_OK`.
- No tracked repo edits, no global config/skill edits, no processes left (none started in background). Locked artifact dir never written (copied only).
- End pins: all five SHA-256 equal start (see section 1), `sha256sum -c SHA256SUMS` all OK, dir `0555`, bench `0555`, sources `0444`.
- Report written only to untracked `work/review-micro17-sec/REPORT.md` (tracked `git status` clean; only this untracked report appears).
