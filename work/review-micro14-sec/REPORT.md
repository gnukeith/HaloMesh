# LDU-REV-MICRO14: Reviewer B (Stage 4) for `w1_relu2_fused_v3_bench` (LD-DEC18)

## Verdict

**APPROVE** (no blocking findings). Digests/permissions hold, offline gfx1151 ISA matches the claimed table and `.kd` has IEEE denorm-preserve mode, host tests pass clean on GCC and Clang UBSan, hygiene is clean, and the explicit memory bound is 199.18 MiB `< 200 MiB` with the `static_assert` matching actual allocations. Four non-blocking nits below.

## 1. Digest + permissions (start == end == pinned)

| File | SHA-256 | Perm | Match |
|---|---|---|---|
| `w1_relu2_fused_v3_bench` | `7c888c26...c49c5b67f` | `0555` | yes |
| `w1_relu2_fused_v3_spec.hpp` | `1febf7e5...125bef64` | `0444` | yes |
| `w1_relu2_fused_v3_gfx1151.hip` | `d6cd30c2...f357093d7` | `0444` | yes |
| `w1_relu2_fused_v3_bench.hip` | `b6ed12f8...d92ceb42` | `0444` | yes |
| `test_w1_relu2_fused_v3.cpp` | `819d0643...947aef29` | `0444` | yes |

Dir mode `0555`, start and end identical, `SHA256SUMS` matches all five, target untouched (all work on `/tmp/rev-micro14-sec` copy). End hashes/permissions re-verified after all checks.

## 2. Independent ISA audit + disassembly spot-check

`llvm-objdump --offloading` extracts exactly 1 gfx1151 image. `audit_isa.py -v gfx1151` on `/tmp` copy, exit 0:

```
39 96 2048 0 0 10 w1_relu2_fused_v3_kernel
39 87 2048 0 0 10 w1_relu2_unfused_v3_kernel
22 32 0    0 0 0  w1_bitmask_build_v3_kernel
42 96 0    0 0 10 v2_fused_baseline_kernel
 6  9 0    0 0 0  w1_flush_kernel
{"kernels": 5, "images": 1, "wmma": 0, "bpermute": 0, "bfi": 30}
```

Metadata (`llvm-readelf -n`): all 5 wave32, `sgpr_spill_count=0`, `vgpr_spill_count=0`, `private_segment_fixed_size=0`, `uses_dynamic_stack=false`; fused/unfused `group_segment_fixed_size=2048`.

Disassembly (independent of report):
- **`ds_load_b64`**: 28 in fused kernel (16 in CT=1 hot block loop, 4 each in CT=2/3/4 word loops), 0 `ds_bpermute_b32`, 0 WMMA, 0 `_f64`/`scratch_` anywhere. CT=1 loop `0x8594..0x88ac` = 145 lines, 86 `v_` lines, 16 `ds_load_b64`, 13 `s_waitcnt`, 16 `s_delay_alu`; CT=2/3/4 word loops = 57/33, 68/39, 77/47 lines/VALU with +4 LDS each. Matches REPORT table exactly. CT=1 inner loop has 0 global loads (weights in outer loop `global_load_b128`, x via `s_load_b256` scalar path). Each `ds_load_b64` is `byte<<3` indexed into the 2 KiB `s_lut`, followed by `v_mul_f32` scale and `v_fmac_f32` ascending-k chain.
- **LDS init + sync**: two `ds_store_b64` (tid*8 and +1024 B = all 256 entries), then `s_waitcnt lgkmcnt(0)` + **exactly one `s_barrier`** in the whole kernel (`s_barrier` count = 1), before per-wave `task>=total` early returns. No barrier in hot loop.
- **Denorm/rounding in `.kd`** (offset 48 `compute_pgm_rsrc1 = 0xe0af0004`): `FLOAT_DENORM_MODE_32=3` (FLUSH_NONE), `FLOAT_DENORM_MODE_16_64=3`, `ROUND_MODE_32=0`, `ROUND_MODE_16_64=0`, `ENABLE_IEEE_MODE=1`; `group=2048`, `private=0`, `kernarg=352`, `vgpr_count=39`, `sgpr_count=96`. Same `.kd` mode bits on v2 baseline (rsrc1 `0xe0af0005`).

## 3. Security / hygiene

- `ldd`: only `libamdhip64`, `libstdc++`, `libm`, `libgcc_s`, `libc` (+ standard ROCm/HSA/drm/elf/numa/z/zstd transitives). No network/TLS/exec libraries.
- `nm -D -u`: only HIP runtime (`hipMalloc/Free/Memcpy/Memset/DeviceSynchronize`, events, `hipLaunchKernel`, device props/count, `hipSetDevice`, fatbin register) + libc/`libstdc++` basics. **No** `system/popen/exec/fork/socket/connect/dlopen/hipDeviceReset/hipLaunchCooperativeKernel`.
- `strings` + source grep across all 5 deliverables for `/home/`, `/root/`, `/Users/`, username, hostnames, private IPs, URLs, ssh/scp, keys/secrets/passwords: **zero hits**. Binary strings only `BENCH_*` / usage text.
- No cooperative-launch path: all three launchers use plain `hipLaunchKernelGGL` on grid `(ceil(tasks/4),1,1)`, block 128; syncs are host bench wrappers only, zero sync in kernel body.

## 4. Memory budget, sat_add, poison, CLI

**Budget (`--flush-mb 128`, `--reps 4096`)** (compiled constants against `spec.hpp`):
- `kGpuTotalMax = 205,163,840 B` (195.659 MiB): nibbles 66,355,200 + scales 4,147,200 + x 24,576 + mid 384,000 + force 10,800 + 2*12,000 masks + `kGpuSmall` 336 + flush 134,217,728. Actual `hipMalloc` sum = 205,163,828 B (route 320 + err 4 < `kGpuSmall` 336, so 12 B conservative). No other `hipMalloc` exists.
- `kHostBound = 3,687,792 B` (3.517 MiB): expert 1,958,400 + 4 mid 1,536,000 + 9 masks 108,000 + force 10,800 + x 24,576 + 2*320 route + 40*4 ids + 3*4096*4 timing + 64 slack. Actual peak = 3,687,728 B (HostBuffers has exactly 1 pack pair, 4 mid, 9 mask, force, x; only 1 route table is live per phase so 2-route term is conservative; `ids.reserve(40)`, timing vectors `reserve(args.reps)`).
- Sum `208,851,632 B = 199.176 MiB < 200 MiB` (209,715,200; margin 863,568 B). `static_assert(kGpuTotalMax + kHostBound < 200u * kMiB)` present. Printed `195.66 / 3.52 / 199.18` matches; default 64 MiB flush = 135.176 MiB.

**`sat_add_u32`** (lines 466-470): sticky `0xFFFFFFFF` sentinel + `s < a` wrap check; boundary test (0, 0xFFFFFFFE+1, 0x80000000+0x80000000, 0x7FFFFFFF+0x7FFFFFFE, sentinel inputs) passes.

**`poison_parity_outputs` / `prepare_parity_arm`** (667-677): 0xFF-fills full `mid`, `active_mask`, `force_mask`, zeroes `err`, `hipDeviceSynchronize()` before each of the 3 arms (v2, unfused+builder, v3). Readback compares only `M*top_k*N` / `U*75` but buffers are fully poisoned so no stale-byte pass for a no-op/partial kernel. Nit 1: the 3 poison `hipMemset` returns are cast `(void)` (err memset + sync are checked).

**`parse_args`** (487-535): extracted and run on CPU 3. Defaults 10/2/64; bounds accepted 1/0/0 and 4096/4096/128; rejects exit 2 with `BENCH_ARG_*` for `--reps 0,-1,4097,abc,10x,'',missing`, `--warmup 4097,-1`, `--flush-mb 129,-1,128x,missing`, `--bogus 5`, `--bogus`, stray `extra`, `999...` overflow; `--help`/`-h` exit 0. `strtol` full-string parse rejects trailing junk; `+5` accepted (benign).

## 5. Host test run (CPU 3, `/tmp` copy)

- `taskset -c 3 g++ -std=c++20 -O2 -Wall -Wextra -Werror test_w1_relu2_fused_v3.cpp -o test_gcc_exact`: build rc 0, 0 stderr bytes; run rc 0, 0 stderr bytes.
- `taskset -c 3 clang++ -std=c++20 -O1 -g -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math -fsanitize=undefined -fno-sanitize-recover=all -fno-omit-frame-pointer ...`: build/run rc 0, 0 stderr bytes.
- Both stdouts byte-identical (`cmp`), 10 lines, equal to the REPORT block verbatim, ending `HOST_TESTS_PASS`. Also built g++ with `-ffp-contract=off -fno-fast-math`, same output. Coverage: exhaustive 4096 decode + 256x252 LUT proof, tanh/relu2 specials+ULP+hashes, pack roundtrip, small dense oracle vs host ref, route/launch/misalignment negatives, special scales 0/253/254/255 + NaN/Inf inputs (`err=0x0e`), v3 fast/slow order emulation, full Flash M=1/U=10 and M=4/U=36 with exact zero/active counts.

## Non-blocking findings / nits

1. **`w1_relu2_fused_v3_bench.hip:667` `poison_parity_outputs` drops `hipMemset` return codes.** A failed poison memset would let the v3 arm inherit the unfused arm's identical golden bytes (masking a no-op v3). Valid ptrs/sizes make this unlikely, and `prepare_parity_arm` still checks err memset + sync. Fix: return `bool` and `bench_hip_ok` each memset.
2. **`w1_relu2_fused_v3_bench.hip:1332` speed gate is strict `v3_med < v2_med` with no margin/CI.** Fine for a 2-arm AB/BA median with printed `a_min/a_max/b_min/b_max`, but a sub-1% noise win passes `speed_ok=1`; read `speedup` and spread on the target run before treating it as a real win.
3. **`test_w1_relu2_fused_v3.cpp:400,554,712,814,1144` summary printf fields are hardcoded zeros/`ok`** (e.g. `mask_mismatch=0`) rather than counter-derived. `check()` still increments `g_failures` and main exits 1 on any failure, so the verdict is honest; a log scraper reading only the line could be fooled. Fix: print the counters.
4. **REPORT.md:25-26 wording** says `16 waves/SIMD occupancy (<= 96 VGPR, SGPR not occupancy-limiting)`; metadata is 39 VGPR (40 granule) / 96 SGPR, so the parenthetical swapped VGPR/SGPR. Occupancy arithmetic is not part of this audit; fix the text and check wave-count on silicon if quoted.

Also noted (not a defect): `SWEEP_END` prints `parity_points=%u` but does not assert `== 10`; loops are fixed 2x4 + 2 so any early exit sets `rc_ok=false` and exits 1 anyway.

## Cleanup

`/tmp/rev-micro14-sec` removed; target dir never modified; only this untracked report written.
