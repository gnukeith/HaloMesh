# Stage 4 Pre-Deploy Review Report (Reviewer A, an independent reviewer): `index_513_bench`

## Verdict

**APPROVE**

The standalone `gfx1151` microbenchmark binary `index_513_bench` (`SHA-256: 567239181aa9b929b437544ce218a25e02004fe03fc12ef515ea6c7b9b14b61e`) passes all Stage 2, 3, and 4 pre-deploy checks with zero Critical, High, or Medium findings. All 17 embedded `gfx1151` kernels are wave32 with 0 spills, 0 scratch, 0 FP64, and `<= 44,120 B` LDS; the binary has no network, filesystem-write, exec, `hipDeviceReset`, or cooperative-kernel symbols and zero PII or local-path strings; peak tracked allocation is `264.814 MiB` at `M=72` (`242.501 MiB` at `M=64`), keeping total footprint with ROCm overhead under `0.7 GiB` (`>= 3.8 GiB` free headroom); real GPU bit-exact parity is enforced before timing; and timing is honest with a 64 MiB cache flush before every launch and strict AB/BA alternation.

### Exact Safe CLI Invocations

Full default sweep (`N in {131072, 409600, 524288}`, `M in {1, 8, 9, 16, 64, 72}`, tracked peak `264.814 MiB <= 300 MiB`, estimated wall time 1.5 to 4 s, conservative bound `< 10 s`):

```sh
./index_513_bench --n 131072,409600,524288 --m 1,8,9,16,64,72 --reps 10 --warmup 2 --flush-mb 64
```

Production-capped `M <= 64` sweep (tracked peak `242.501 MiB <= 300 MiB`, extra `22.3 MiB` RAM headroom, estimated wall time 1.5 to 3.5 s):

```sh
./index_513_bench --n 131072,409600,524288 --m 1,8,9,16,64 --reps 10 --warmup 2 --flush-mb 64
```

---

## What This Artifact Does

`index_513_bench` is a standalone `gfx1151` GPU parity gate and microbenchmark for `LD-DEC7` (`A09` exact 513-block shortlist top-512 token selection) compared against the production dense radix selector (`hm_select_tiled_with_maxima` / `select_scores` with `HM_TARGET_WGPS=20`). On startup, it runs 16 single-row GPU edge parity cases and 2 multi-row GPU parity cases against a CPU reference, then sweeps `(N, M)` points by first checking bit-exact GPU parity on every row, warming up, and measuring baseline vs shortlist with `hipEventElapsedTime` using AB/BA alternation and a 64 MiB cache flush before each launch.

---

## 1. SHA-256, Provenance & ISA Audit

### Artifact Digest Verification (Start and End)

Every file matched its expected SHA-256 at both the start and end of the review (verified read-only on CPU 6):

| Artifact | Start SHA-256 | End SHA-256 | Expected Match |
|---|---|---|---|
| `index_513_bench` | `567239181aa9b929b437544ce218a25e02004fe03fc12ef515ea6c7b9b14b61e` | `567239181aa9b929b437544ce218a25e02004fe03fc12ef515ea6c7b9b14b61e` | EXACT |
| `index_513_spec.hpp` | `466826f3b13f71b40b399625924c6d6e71df752bba6d6803df152498f89e1041` | `466826f3b13f71b40b399625924c6d6e71df752bba6d6803df152498f89e1041` | EXACT |
| `index_513_gfx1151.hip` | `fcf64b01d0fb00cbd386f31281975351fbd3927e0322365f56ac7169d46a1251` | `fcf64b01d0fb00cbd386f31281975351fbd3927e0322365f56ac7169d46a1251` | EXACT |
| `index_513_bench.hip` | `edae2be367c42d6f8e2a189f5e525c430df9795001ae0ae7c859266cb8cdedf6` | `edae2be367c42d6f8e2a189f5e525c430df9795001ae0ae7c859266cb8cdedf6` | EXACT |
| `index_513_bench-hip-amdgcn-amd-amdhsa-gfx1151.out` | `301875f5e1a6164abd850391ce350193e7662bb6d928c4eca75ebf3376018bd4` | `301875f5e1a6164abd850391ce350193e7662bb6d928c4eca75ebf3376018bd4` | EXACT |

### Embedded ELF & Build Provenance

- Offload bundle extraction via `llvm-objdump --offloading` produced a single device code object (`image.0.hipv4-amdgcn-amd-amdhsa--gfx1151`, 164,184 B) that is byte-for-byte identical (`cmp` exit 0, SHA-256 `301875f5e1a6164abd850391ce350193e7662bb6d928c4eca75ebf3376018bd4`) to `index_513_bench-hip-amdgcn-amd-amdhsa-gfx1151.out`.
- Preprocessed `.hipi` intermediates confirm only `index_513_bench.hip`, `./index_513_gfx1151.hip`, and `./index_513_spec.hpp` were compiled alongside system/ROCm headers, with zero local user paths.
- `.comment` confirms `clang version 22.0.0.rocm` and `LLD 22.0.0`. Release mode (`-DNDEBUG`) is confirmed: zero `__assert_fail` references and zero assert strings exist in `index_513_bench`.
- Note on `file` reporting `with debug_info, not stripped`: `readelf -p .debug_str` confirms `.debug_info` comes solely from system glibc startup (`abi-note.c` / `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`), not from user source code.

### Independent ISA Audit (`audit_isa.py gfx1151 index_513_bench -v`)

Summary line: `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 17, 'images': 1, 'wmma': 0, 'bpermute': 12, 'bfi': 0}`.

All 17 kernels satisfy `wavefront_size=32`, `uses_dynamic_stack=false`, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0`, zero `_f64` instructions, zero `scratch_*` instructions, and zero `s_trap` / `s_sendmsg` instructions:

| Kernel | VGPR | SGPR | LDS (B) | BPERMUTE | Notes |
|---|---:|---:|---:|---:|---|
| `baseline_block_maxima_kernel` | 9 | 16 | 0 | 0 | Tiled maxima fallback |
| `baseline_histogram_kernel` | 15 | 34 | 1,024 | 0 | Tiled baseline |
| `baseline_cutoff_kernel` | 6 | 12 | 1,024 | 0 | Tiled baseline |
| `baseline_count_tiles_kernel` | 13 | 30 | 0 | 0 | Tiled baseline |
| `baseline_tile_offsets_kernel` | 22 | 18 | 0 | 12 | Wave32 `__shfl_up`/`__shfl` |
| `baseline_scatter_tiles_kernel` | 9 | 38 | 0 | 0 | Tiled baseline |
| `index_513_shortlist_kernel` | 25 | 43 | 44,120 | 0 | 67.3% of 65,536 B workgroup LDS limit |
| `emit_peaks_kernel` | 9 | 16 | 0 | 0 | Mirrors production `emitted_key` |
| `bench_fill_scores_kernel` | 8 | 19 | 0 | 0 | GPU deterministic fill |
| `bench_flush_kernel` | 7 | 14 | 1,024 | 0 | 64 MiB cache flush |
| `baseline_select_local_kernel<256,16,true,false>` | 56 | 46 | 8,232 | 0 | Local block `B<=4096` |
| `baseline_select_local_kernel<256,16,false,false>` | 56 | 45 | 8,232 | 0 | Local token `N<=4096` |
| `baseline_select_local_kernel<512,32,true,false>` | 88 | 78 | 16,456 | 0 | Local block `B<=16384` |
| `baseline_select_local_kernel<512,32,false,false>` | 88 | 77 | 16,456 | 0 | Local token `N<=16384` |
| `baseline_select_local_kernel<256,16,false,true>` | 57 | 50 | 8,232 | 0 | Combined `N<=4096` |
| `baseline_select_local_kernel<512,32,false,true>` | 89 | 82 | 16,456 | 0 | Combined `N<=16384` |
| `baseline_select_local_kernel<512,0,false,true>` | 30 | 46 | 16,456 | 0 | Combined streaming (`2*M>=20`) |

- `index_513_shortlist_kernel` uses `25 VGPR`, `43 SGPR`, `max_flat_workgroup_size=256`, and `44,120 B` static LDS (`11,030 * 4 B`), well within the `65,536 B` (64 KiB) per-workgroup addressable limit and `131,072 B` (128 KiB) WGP physical LDS on `gfx1151` (21,416 B workgroup margin; 2 CTAs fit per WGP).

---

## 2. Safety, Memory Budget & GPU Hang Audit

### Binary Linkage, Symbols & Strings

- `ldd` and `readelf -d`: links only `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, and `libc.so.6`. Zero `RPATH` or `RUNPATH` entries.
- `nm -uC`: only HIP runtime calls (`hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemsetAsync`, `hipStreamCreate`, `hipStreamDestroy`, `hipStreamSynchronize`, `hipEventCreate`, `hipEventDestroy`, `hipEventRecord`, `hipEventSynchronize`, `hipEventElapsedTime`, `hipLaunchKernel`, `hipGetLastError`, `hipGetErrorString`, fatbin registration) plus standard C/C++ I/O (`printf`, `fprintf`, `fwrite`), `exit`, `strtoul`, memory ops, and exception support.
  - Zero socket/network symbols (`socket`, `connect`, `bind`, `send`, `recv`).
  - Zero filesystem/process symbols (`open`, `fopen`, `unlink`, `rename`, `mkdir`, `exec*`, `fork`, `system`, `popen`, `dlopen`). `fwrite` comes solely from compiler-optimized constant `fprintf(stderr, ...)` calls.
  - Zero `hipDeviceReset`, `hipSetDevice`, or `hipLaunchCooperativeKernel`.
[Local workflow details omitted.]
- CLI input validation (`index_513_bench.hip:515-565`): `parse_list` and `parse_u32` reject empty strings, trailing commas, non-digits, zero values where invalid, negative numbers (unsigned wrap exceeds `max_value`), and out-of-range values (`n <= 2^20`, `m <= 65535`, `reps <= 10000`, `warmup <= 10000`, `flush_mb` capped at `256`).

### Exact Peak GPU `hipMalloc` and Host Heap Memory Budget

All per-`(N, M)` device and host buffers are RAII-scoped inside the inner sweep loop (`DevBuf`, `HostBuf`, `StreamGuard`, `EventGuard`) and released at the end of every shape and on every error exit. `run_edge_suite` finishes and frees all of its allocations before `run_sweep` allocates `d_flush`.

| Phase / Configuration | Explicit GPU `hipMalloc` (MiB) | Tracked Host Heap (MiB) | Total Tracked (MiB) | Untracked Host (MiB) | Margin Under 300 MiB Cap |
|---|---:|---:|---:|---:|---:|
| Edge single-row peak (`N=524288`) | 2.770 | 0.270 | 3.039 | 4.529 | 296.961 MiB |
| Edge multi-row peak (`N=131072, M=9`) | 6.363 | 4.676 | 11.039 | 2.562 | 288.961 MiB |
| Sweep `N=409600, M=64, flush=64` | 202.751 | 1.250 | 204.001 | 0.020 | 95.999 MiB |
| Sweep `N=409600, M=72, flush=64` | 220.095 | 1.407 | 221.501 | 0.020 | 78.499 MiB |
| Sweep `N=524288, M=64, flush=64` (`--m 1,8,9,16,64` peak) | 241.251 | 1.250 | 242.501 | 0.020 | 57.499 MiB |
| Sweep `N=524288, M=72, flush=64` (default peak) | 263.407 | 1.407 | 264.814 | 0.020 | 35.186 MiB |

Exact breakdown at default peak (`N=524288, M=72, flush_mb=64`):
- `d_flush` (67,108,864 B) + `d_sink` (4 B) = `67,108,868 B` (64.000 MiB)
- `d_scores` (`72 * 524,288 * 4`) = `150,994,944 B` (144.000 MiB)
- `d_peaks` (`72 * 65,536 * 4`) = `18,874,368 B` (18.000 MiB)
- `d_scratch` (`72 * 131,074 * 4`) = `37,749,312 B` (36.001 MiB)
- `d_pos_b` + `d_pos_s` (`2 * 72 * 512 * 4`) = `294,912 B` (0.281 MiB)
- `d_blk_b` + `d_blk_s` (`2 * 72 * 2,048 * 4`) = `1,179,648 B` (1.125 MiB)
- `d_lengths` (288 B) + `d_err_b` (4 B) + `d_err_s` (4 B) = `296 B`
- Tracked host copies (`h_pos_b/s`, `h_blk_b/s`, `h_lengths`, `h_err`) = `1,475,112 B` (1.407 MiB)
- Total tracked = `277,677,204 B = 264.814 MiB` (`0.259 GiB`).

Including typical ROCm/HIP runtime and KFD/HSA process overhead (`0.25` to `0.40 GiB`), total memory usage stays at `~0.51` to `0.66 GiB` (`< 0.7 GiB`), leaving `>= 3.8 GiB` free on a target node with `>= 4.5 GiB` available headroom.

### Kernel Hang, Barrier, LDS, Overflow & Edge-Case Audit

- **Loop bounds:** Every loop in all 17 kernels is statically or input-bounded (`items = ceil(width / 256) <= 4096`, 4 radix passes, 8 waves, 256 bins, `kTile = 1024`). Zero spinlocks, zero polling loops, zero recursion, zero cooperative launches.
- **Barrier and wavefront uniformity:** Every `sync_lds()` / `__syncthreads()` and `__ballot()` across all 17 kernels is CTA-uniform / full-wavefront-uniform. In `index_513_shortlist_kernel`: `r >= m` is block-uniform; `radix_cutoff` loop exit reads CTA-uniform `sh.state[0..1]`; `sh.bad` is only read after `sync_lds()` following all `atomicCAS(&sh.bad, 0u, 1u)` updates; `sel_count`, `short_count`, `eff`, `pin`, `sh.short_blocks[short_count - 1] == pin`, and `local_done` are all CTA-uniform.
- **LDS bounds (`ShortlistShared`, 44,120 B):**
  - `bins[8][256]` (8,192 B), `sel_key[2048]` (8,192 B), `sel_id[2048]` (8,192 B), `short_blocks[513]` (2,052 B), `cand_key[4104]` (16,416 B), `own[256]` (1,024 B), `totals[8]` (32 B), `state[4]` (16 B), `bad` (4 B).
  - `sel_count <= 2048`, `short_count <= 513`, `full_blocks <= 512`, `last_span = eff - pin * 8 in [1, 8]`, `cand_count = full_blocks * 8 + last_span <= 4104 = kShortlistKeys`. All LDS and global accesses are strictly in-bounds.
- **Packed counter & address overflow checks:**
  - `wave_winners` packs `above` in bits 0..15 (`<= 2048`) and `min(ties, rank)` in bits 16..31. Across `kWaves = 8`, `8 * 2048 = 16,384 < 65,536` (and across 16 waves in combined baseline, `16 * 2048 = 32,768 < 65,536`). No 16-bit or 32-bit wraparound.
  - All multi-row buffer indexing uses 64-bit `size_t(r) * n` / `size_t(r) * blocks`.
- **Special float and boundary handling:**
  - `+0.0f` and `-0.0f` both map to `0x80000000u`.
  - `-Inf` (`0xff800000u`) maps to `0` (excluded, not an error).
  - `+Inf` and all quiet/signaling NaNs of both signs map to `UINT32_MAX` and trigger `kNonfinite = 3`.
  - Any non-pin block with a non-finite score receives `peak == UINT32_MAX`, is selected into `sel_key`, sets `sh.bad = 1`, and triggers the full reachable-score scan fallback. Any non-finite score inside the pinned trailing block (`pin`) is detected during candidate gather, sets `sh.bad = 1`, and triggers the full scan fallback.
  - Incomplete trailing blocks (`N % 8 != 0`, e.g., `409603` with `last_span = 3`, `65537` with `last_span = 1`), `len < n` with NaN/`+Inf` beyond `len`, `len == 0`, and `len > n` (`kInvalidArgument = 1`, effective scan width `n`) all match production `selection.hpp` / `index.hip`.

---

## 3. Exact Parity & Benchmark Honesty Audit

### Exactness Proof & Production Match

- On any valid finite row, `pin = (eff - 1) / 8` has `peak = UINT32_MAX` and occupies 1 of the 513 shortlist slots; the remaining 512 slots hold the top 512 non-pin blocks under `(peak desc, block_id asc)`. Every excluded block `E` is strictly beaten by 512 disjoint non-pin blocks, each containing at least one witness token that strictly beats every token in `E` under `(key desc, token_id asc)`. Hence no excluded block can contain a top-512 token.
- Direct comparison against production `kernels/hip/selection.hpp` and `kernels/hip/index.hip` confirms identical constants (`HM_TARGET_WGPS=20`, `HM_TOP_TOKENS=512`, `HM_TOP_BLOCKS=2048`, `HM_CONTEXT_MAX=1048576`), identical `score_key`/`matches`/`select_bin`/`block_key`/`winner_count`/`wave_winners`/`kept_before`, and identical dispatch threshold (`n <= 40960u || 2u * m >= 20` -> combined `select_local`, else separate `select_pass`).
- Real GPU parity checks run before any timing:
  - 16 single-row edge cases (`409603` mixed/zero_signs/neg_inf/ties/high_distinct/block_ties/pos_inf/pin_quiet_nan/signaling_nan/neg_signaling_nan/nan_beyond_len/len_gt_n; `409600` pos_inf; `524288` signaling_nan_pin/zero_signs/high_distinct) verified against CPU `emitted_peaks` and `production_reference_dense`.
  - 2 multi-row cases (`131072, M=9` separate tiled+local path; `65537, M=16` combined streaming path) verified against CPU `production_reference_dense` on every row.
  - All 18 sweep points verify bit-exact equality between GPU `baseline` and GPU `shortlist` on every token ID (`M * 512`), every block ID (`M * 2048`), both error flags (`== 0`), and strict ascending format (`verify_format`) before warmup and timing.

### Benchmark Honesty Verification

- Host disassembly of `idx513_bench::timed_call` (`0x33550`) confirms exact call order: `launch_flush` -> `hipEventRecord(start)` -> (`launch_baseline` or `launch_shortlist`) -> `hipEventRecord(stop)` -> `hipEventSynchronize` -> `hipEventElapsedTime`.
- Device disassembly of `bench_flush_kernel` confirms live `global_load_b32` reads over the full `64 MiB` buffer (2x the 32 MiB `gfx1151` MALL), LDS XOR reduction, and `global_atomic_xor_b32` to `d_sink`, preventing dead-code elimination.
- Strict AB/BA alternation (`base_first = (rep & 1u) == 0`), 2 warmups, 10 timed reps, reporting median, min, max, and `correct: true`.
- End-to-end scope: in production (`hm_index_iu8_with_maxima` -> `hm_select_tiled_with_maxima`), block peaks are emitted fused inside `index_tile<..., Emit=true>` before selection. Both `launch_baseline` and `launch_shortlist` consume the exact same pre-emitted `d_peaks` buffer from cold DRAM after the 64 MiB flush, and `index_513_shortlist_kernel` times all four phases end-to-end (top-2048 block radix over `d_peaks`, LDS top-513 shortlist, cold DRAM gather of up to 4,104 candidate logits, and LDS top-512 emit). `emit_peaks_kernel` runs once outside the timed loop as input setup shared identically by both sides, which faithfully isolates the selection stage.

### Wall-Time Estimate

Across the default 18 shapes (`reps=10`, `warmup=2`, `flush_mb=64`):
- Total GPU memory traffic (432 64-MiB flushes + conservative 6-pass baseline + shortlist): `94.27 GB` (`0.445 s` at 212 GB/s; `1.885 s` even at 50 GB/s).
- Total kernel launches: `~2,772` plus `396` stream/event syncs (`< 1 s`).
- Edge parity suite CPU reference + GPU checks (~9.1M floats) plus ROCm cold init: `~0.8 to 2.0 s`.
- **Estimated wall time:** `1.5 to 4 s` typical (`< 10 s` conservative upper bound, well under the `90 s` limit).

---

## 4. Red-Flag Scan Dispositions

- `ml_redflag_scan.py` (3 source files): 0 HIGH, 4 CHECK.
  - `CHECK SEED` (`index_513_bench.hip:644`): **Justified** (deterministic per-`(N, M)` input seed; every shape runs and is reported, no cherry-picking).
  - `CHECK SUBSET` (`index_513_gfx1151.hip:242, 565`, `index_513_spec.hpp:99`): **False positive** (top-k radix `limit` initialization, not dataset subsampling).
- `perf_redflag_scan.py` (3 source files): 5 HIGH, 49 CHECK.
  - `HIGH BLOCKING_COPY` (`index_513_bench.hip:97, 101, 138`) and `HIGH HOST_SYNC` (`index_513_bench.hip:225, 595`): **Justified** (benchmark harness setup, parity readback, and `hipEventSynchronize` outside the timed GPU interval; zero copies or syncs inside any kernel).
  - `CHECK LOGGING_IN_PATH` / `CHECK ALLOC_IN_PATH` (`index_513_bench.hip`): **Justified** (CLI reporting, parity failure prints, and per-shape setup/teardown outside timed intervals).
  - `CHECK BARRIER_ADDED` / `CHECK ATOMIC_OR_VOLATILE` (`index_513_gfx1151.hip`, `index_513_bench.hip:201, 204`): **Justified** (required LDS histogram/reduction barriers, `atomicAdd` bin counters, and `atomicCAS` error/bad-row flags).

---

## 5. Non-Blocking Findings (Should Fix Before Production Integration)

No Critical, High, or Medium findings. Four Low/Info observations apply only if this code is later promoted into `kernels/hip/index.hip` or reused:

1. **LOW (`index_513_gfx1151.hip:646-654`): Benign same-value WAR race on `sh.state[0..1]` at `radix_cutoff` exit.**
   - Detail: After `sync_lds()` on line 646, waves read `sh.state[0..1]`; on loop exit, thread 0 immediately writes back the identical `(prefix, rank)` values to `sh.state[0..1]` (lines 651-652) before the trailing `sync_lds()`.
   - Hardware check: Inspected compiled AMDGCN ISA (`0x7250..0x72d8`); both old and new aligned 32-bit LDS words are bit-identical and followed by `s_barrier` before `cta_scatter` reads `sh.state[0..1]`. Safe on this compiled binary.
   - Suggested fix for production integration: return `Cutoff{prefix, rank}` directly from `radix_cutoff` to `cta_scatter` and drop the post-loop store.
2. **LOW (`index_513_bench.hip:107-115`): `HostBuf::alloc` calls `data.assign` before `tr.add(bytes)`.**
   - Detail: Safe here because larger `DevBuf::alloc` calls always precede `HostBuf::alloc` and enforce the 300 MiB cap first, and `HostBuf::alloc` immediately shrinks on failure.
   - Suggested fix if reused: check `tr.add(count * sizeof(T))` before allocating `data`.
3. **LOW (`index_513_bench.hip:795` vs `32`): Boundary check `mem.peak >= kMemLimit` vs `cur > kMemLimit - bytes`.**
   - Detail: `MemTracker::add` allows hitting `300 MiB` exactly while `main` rejects `>= 300 MiB`. Not hit (`264.814 MiB` max default). Align both to `>` if reused.
4. **INFO (`index_513_gfx1151.hip:690`): Production integration parity note.**
   - Standalone `index_513_shortlist_kernel` emits `block_ids` only (omitting optional `uint8_t *blocks` mask from `hm_selection`). Any future integration into `kernels/hip/index.hip` must either populate `p.blocks` when non-null or restrict dispatch to `p.blocks == nullptr`.
