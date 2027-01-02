# Independent Stage 2/3 Pre-Deploy Review (Reviewer A): `relu2_w2_v2_bench`

- **Verdict:** **`APPROVE`** (for isolated single-node execution on idle target desktop with `--reps 10 --warmup 2 --flush-mb 64`)
- **Artifact:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/relu2_w2_v2/relu2_w2_v2_bench`
- **Verified SHA-256:** `312da1536e7d3f3a0df20edd8119ac3fe159ebd9461ea3e4220ee64a34dba647` (exact match to expected)
- **Exact Peak App Memory (GPU + Host):** **`135.923 MiB`** (`132.187 MiB` GPU `hipMalloc` + `3.736 MiB` peak host heap during `upload_weights`; `136.730 MiB` including the `0.807 MiB` ELF binary; **~286 to 386 MiB** total including ROCm HIP/HSA runtime overhead, well below the `1.0 GiB` flag limit and safe against the `3.0 GiB` MemAvailable hard floor)
- **Exact Safe CLI Invocation:**
  ```bash
  timeout 60 ./relu2_w2_v2_bench --reps 10 --warmup 2 --flush-mb 64
  ```

---

## What this artifact does

`relu2_w2_v2_bench` is a standalone `gfx1151` microbenchmark (`LD-DEC4`) for the Mistral 5 Flash TP3 rank-0 `down_proj` (`W2`) shard (`N = 1536`, `K = 2400`, `G = 75`, 36-expert arena). It evaluates a coalesced neuron-major v2 MXFP4 layout (lossless byte permutation of native E2M1 nibbles and UE8M0 scales) across two verify-window route fixtures (`M=4, U=36` and `M=1, U=10`, `top_k=10`) and seven exact-zero sparsity points (`s` in `{0.00, 0.50, 0.70, 0.85, 0.90, 0.95, 1.00}`), running an on-GPU dense-vs-gated bit-exact parity gate and alternating AB/BA cold-MALL timed measurements preceded by a 64 MiB flush kernel.

---

## Check 1: Binary Integrity, Provenance, ISA Audit, and WGP Launch Bounds

### SHA-256 and Provenance
- `sha256sum` on `relu2_w2_v2_bench`: `312da1536e7d3f3a0df20edd8119ac3fe159ebd9461ea3e4220ee64a34dba647` (exact match).
- Binary mtime (`2026-12-30 00:01:08.336 UTC`) is strictly newer than all three source files (`relu2_w2_v2_bench.hip` and `relu2_w2_v2_gfx1151.hip` at `00:00:48.949 UTC`, `relu2_w2_v2_spec.hpp` at `00:00:57.668 UTC`).
- Extracted `gfx1151` offload bundle from `relu2_w2_v2_bench` has identical SHA-256 (`0465d34c4e329ae4558192c394387bf8f74418d117f0a22cea37150b290ff848`) to `relu2_w2_v2_bench-hip-amdgcn-amd-amdhsa-gfx1151.out`, and all distinguishing markers (`v2_scale_word_bad`, `v2_weight_fast_bits`, `build_err_host`, `copy_build_err`, `launch_flush_build`) are present in both device and host `.hipi` files.
- Host binary undefined symbol table (`nm -uC`) contains only standard C/C++ runtime and HIP runtime APIs (`hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemset`, `hipEvent*`, `hipLaunchKernel`, `hipDeviceSynchronize`, `hipGetLastError`, `hipGetDeviceCount`, `hipGetDevicePropertiesR0600`, `hipSetDevice`). Zero `hipLaunchCooperativeKernel`, zero networking, zero shell/exec calls, zero file writes.

### Independent `audit_isa.py -v gfx1151` Output
Command run pinned to CPU 6 (`nice -n 19 ionice -c 3 taskset -c 6`):
```text
PATH="/usr/lib64/rocm/llvm/bin:$PATH" python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/relu2_w2_v2/relu2_w2_v2_bench
```

Result (exit 0):
| Kernel | VGPR | SGPR | LDS (B) | WMMA | BPERMUTE | BFI | Wave | Spills / Scratch / FP64 | LLVM `gfx1151` Occupancy |
|---|---:|---:|---:|---:|---:|---:|---:|---|---:|
| `relu2_w2_v2_dense_kernel` | 128 | 76 | 8192 | 0 | 0 | 0 | 32 | 0 / 0 / 0 | 10 waves/SIMD |
| `relu2_w2_v2_gated_kernel` | 120 | 88 | 8192 | 0 | 0 | 0 | 32 | 0 / 0 / 0 | 12 waves/SIMD |
| `relu2_bitmask_build_kernel` | 27 | 31 | 4096 | 0 | 20 | 0 | 32 | 0 / 0 / 0 | 16 waves/SIMD |
| `relu2_flush_kernel` | 6 | 9 | 0 | 0 | 0 | 0 | 32 | 0 / 0 / 0 | 16 waves/SIMD |

### AMDHSA FP32 Contract and Legal WGP Launch Bounds (Correction to Prompt Note)
- **IEEE FP32 mode confirmed in ELF kernel descriptors:** All 4 kernels emit `.amdhsa_float_round_mode_32 0` (RN), `.amdhsa_float_denorm_mode_32 3` (IEEE preserve input and output denormals, no FTZ), `.amdhsa_ieee_mode 1`, `.amdhsa_workgroup_processor_mode 1` (WGP mode), `.uses_dynamic_stack: false`, and `.private_segment_fixed_size: 0`.
- **Correction on VGPR occupancy math:** The review prompt noted `128/120 = 4 waves/SIMD on gfx1151 WGP`. That `4 waves/SIMD` figure assumes a 512-VGPR/SIMD file, which is not `gfx1151`. On Strix Halo (`gfx1151`, RDNA 3.5), each SIMD32 has a **1536-VGPR file** (192 KiB/SIMD) with 24-VGPR wave32 allocation granularity:
  - `128` VGPRs rounds up to `144` allocated VGPRs -> `floor(1536 / 144) = 10 waves/SIMD` (confirmed directly by LLVM's `; Occupancy: 10` in the compiled `.s`).
  - `120` VGPRs allocates `120` VGPRs -> `floor(1536 / 120) = 12 waves/SIMD` (confirmed directly by LLVM's `; Occupancy: 12`).
- **WGP launch bounds are strictly legal for all 4 kernels:**
  - `dense` / `gated` / `bitmask_build`: `.max_flat_workgroup_size = 128`, launched with `block = (128, 1, 1)` (4 waves/WG = 1 wave/SIMD per WGP). `VGPR <= 256`, `SGPR <= 106`, `LDS <= 8192 B` (out of 64 KiB addressable/WG and 128 KiB physical/WGP; 8 KiB/WG allows up to 16 WGs/WGP, so VGPRs cap at 10 WGs/WGP dense and 12 WGs/WGP gated).
  - `relu2_flush_kernel`: `.max_flat_workgroup_size = 1024`, launched with `block = (256, 1, 1)`.
- **Hot-loop ISA inspection:** Disassembly confirms VOPD dual-issue (`v_dual_mul_f32`, `v_dual_fmac_f32`, `v_dual_cndmask_b32`), non-contracted `v_mul_f32` followed by `v_fmac_f32`, coalesced `global_load_u16` (64 B/wave), `global_load_b32` (128 B/wave), `ds_load_b128`/`ds_store_b128`, and `global_store_b128`. The single `global_atomic_cmpswap_b32` loop in `dense`/`gated` sits exclusively on the cold `if (local_err != kErrNone)` exit path immediately before `s_endpgm`.

---

## Check 2: Exact Peak Host + GPU Memory Allocation (`--reps 10 --warmup 2 --flush-mb 64`)

Constants from `relu2_w2_v2_bench.hip:33-38` and `relu2_w2_v2_spec.hpp:64-68`: `kN = 1536`, `kK = 2400`, `kG = 75`, `kExpertArena = 36`, `kMaxRows = 40`, `kMaxU = 40`.

### GPU Allocations (`DeviceBuffers::alloc`, `relu2_w2_v2_bench.hip:135-177`)
| Buffer | Formula | Exact Bytes | MiB |
|---|---|---:|---:|
| `v2_nibbles` | `36 * (1536/2) * 2400` | `66,355,200` | `63.2812` |
| `v2_scales` | `36 * 1536 * 75` | `4,147,200` | `3.9551` |
| `force` | `36 * 75 * 4` | `10,800` | `0.0103` |
| `mid` | `40 * 2400 * 4` | `384,000` | `0.3662` |
| `route` | `sizeof(CompactRouteTable)` | `320` | `0.0003` |
| `masks` | `40 * 75 * 4` | `12,000` | `0.0114` |
| `counts` | `40 * 32 * 2` | `2,560` | `0.0024` |
| `glists` | `40 * 32 * 75` | `96,000` | `0.0916` |
| `out_dense` | `40 * 1536 * 4` | `245,760` | `0.2344` |
| `out_gated` | `40 * 1536 * 4` | `245,760` | `0.2344` |
| `err` | `4` | `4` | `0.0000` |
| `flush` | `64 * 1024 * 1024` | `67,108,864` | `64.0000` |
| **GPU Total (exact)** | | **`138,608,468`** | **`132.1873`** |
| **GPU Total (4 KiB page-rounded)** | | **`138,625,024`** | **`132.2031`** |

### Host Allocations (`upload_weights` vs Sweep)
Peak host heap occurs during `upload_weights` (`relu2_w2_v2_bench.hip:208-212`), after `db.alloc()` and before the sweep vectors are allocated (these local vectors are freed on return):
- `upload_weights` host vectors (`scales` 115,200 + `nibbles` 1,843,200 + `v2_nibbles` 1,843,200 + `v2_scales` 115,200 + `force` 300): **`3,917,100 B` (`3.7356 MiB`)**.
- Sweep host vectors (`mid_host` 384,000 + `dense_out_host` 245,760 + `gated_out_host` 245,760 + `masks_host` 12,000 + `counts_host` 2,560 + `ids` 160 + `dense_ms`/`gated_ms` 80): **`890,320 B` (`0.8491 MiB`)**.
- Executable binary on disk: **`845,736 B` (`0.8066 MiB`)**.

### Combined Unified-Memory Footprint
- **Exact Peak Explicit GPU + Host App Memory:** `138,608,468 + 3,917,100 = 142,525,568 B` = **`135.923 MiB`** (`136.730 MiB` including binary image).
- **Estimated Total Peak incl. ROCm HIP/HSA Runtime Context (~150 to 250 MiB):** **~286 to 386 MiB (~0.28 to 0.38 GiB)**.
- **Memory Gate Status:** **PASS** (well below the `1.0 GiB` flag threshold; leaves ~4.2 to 4.3 GiB free out of ~4.6 GiB MemAvailable vs the 3.0 GiB hard floor).

---

## Check 3: Correctness, Layout, OOB, Replay, Flush, Parity, and Wall-Time Audit

| Audit Item | Result | Verification Evidence |
|---|---|---|
| Kernel grid/block bounds | **PASS** | `dense`/`gated`: `grid=(12,1,U)`, `block=(128,1,1)` (`U` in `{36,10}`). `bitmask_build`: `grid=(ceil_div(U,4),1,1)` = `(9,1,1)` / `(3,1,1)`, `block=(128,1,1)`. `flush`: `grid=(1024,1,1)`, `block=(256,1,1)`. All launch validators match actual launch geometry. |
| LDS size (`<= 8 KiB`) & barrier safety | **PASS** | `dense`/`gated`: `s_cj[4*4*128]` = `8192 B` (`8 KiB`); Phase 1 accesses are disjoint per `(wave, lane)`, single uniform `__syncthreads()` outside `if (lane_valid)`. `bitmask_build`: `s_masks[4][256]` = `4096 B` (`4 KiB`); wave-uniform entry branch keeps `EXEC=0xFFFFFFFF` during `__shfl_xor`, single uniform `__syncthreads()` outside `if (active)`. |
| OOB & alignment guards | **PASS** | `row0 >= N` and `lane_valid = (row0 + 4*lane) < N` guarantee all 4 rows `< N` since `N % 32 == 0`. All `v2_load_u16_as_u32` pointers are 2-byte aligned (64 B coalesced/wave) and `v2_load_u32` pointers are 4-byte aligned (128 B coalesced/wave). `v2_eval_gated_leaf` loop indices traced across `count = 0, 1, 2, 3, 4, 5, ..., G` with zero over-reads of `list[]`. Disjoint output rows `o_t` verified for both `M=4, U=36` (40 unique slots) and `M=1, U=10` (10 unique slots). |
| v2 nibble/scale layout equivalence to native MXFP4 | **PASS** | `dense_nibble_byte_index`/`shift` verified as exact 32-element bijection; `pack_w2_v2_layout` vs kernel `v2_load_u16_as_u32`/`v2_load_u32` addressing verified with **0 diffs** across full `N=128, K=64` round-trip test. Byte count invariant (`1,958,400 B/expert`). |
| Branchless decode & fast normal-scale path (`E8M0 1..252`) | **PASS** | Exhaustive Python IEEE-754 check across all 4,096 `(sc, nib)` pairs: **0 bit diffs** and **0 error-flag diffs** between `weight_from_panel` and `v2_weight_bits`; across all 4,032 `(sc 1..252, nib)` pairs: **0 bit diffs** for `v2_weight_fast_bits` and **0 overflows** (exact overflow scales verified as `{253, 254}`, NaN at `255`, FTZ-safe subnormal scaling at `0`). `v2_scale_word_bad` verified with **0 mismatches** across 20,736 boundary words + 100,000 random 32-bit words. |
| Exact tree order & signed-zero / NaN replay | **PASS** | `v2_wave_pass` + `v2_phase2_store_token` match `tree_reduce32_host` in exact reduction tree and left/right operand order. `v2_needs_replay` + `force_masks` proved airtight for `+0`, `-0`, subnormal underflow to `-0`, exact cancellation, `±Inf`, and `qNaN`/`sNaN` payloads; stress-tested in Python (`libm.so.6` `fmaf`) over 15,000 adversarial trials (5,000 mixed Inf/NaN/subnormal + 10,000 targeted signed-zero/cancellation trials): **0 bit diffs, 0 error-flag diffs**. |
| `db.err` check right after `bitmask_build` | **PASS** | `relu2_w2_v2_bench.hip:395-409` synchronizes and copies `db.err` to `build_err_host` immediately after `relu2_launch_bitmask_build`, before `hipMemset(db.err, 0, 4u)` resets `db.err` for parity, and gates `parity_ok = (pdiff == 0u && err_host == 0u && build_err_host == 0u)`. |
| 64 MiB cold-MALL flush before every timed build & kernel launch | **PASS** | `relu2_flush_kernel` (64 MiB R+W = 128 MiB DRAM traffic, 2x the 32 MiB MALL) runs before `ev_start` for every timed `dense` launch, every timed `gated` launch (alternating AB/BA per rep), and every timed `bitmask_build` launch (`relu2_w2_v2_bench.hip:466-475, 509-519`). |
| Parity gate | **PASS (with scope note below)** | Bit-exact GPU v2-dense vs GPU v2-gated parity (`pdiff == 0`, `err_host == 0`, `build_err_host == 0`) runs across all 14 `(M, s)` points and drives exit code (`return (rc == 0 && all_parity_ok) ? 0 : 1`). |
| Bounded wall time (`< 60s`) | **PASS** | 14 points x (30 flushes x 128 MiB + 13 dense + 13 gated + 11 build) = ~0.5 to 1.0 s GPU time + ~0.5 s CPU `upload_weights` + ~1 to 2 s ROCm init = **~2 to 4 s** total (< 7% of the 60 s limit). |
| Static slowdown / ML integrity / privacy scans | **PASS** | `ml_redflag_scan.py`: 0 hits. `perf_redflag_scan.py`: 69 hits, all verified false positives or justified (host setup `hipMalloc`/`hipFree`, host-only `double` stats, host CLI `printf`, wave64 `#error`/comment guard, cold-path error `atomicOr`, required LDS `__syncthreads`). Zero PII, private IPs, or secrets in source files. |

---

## Findings

### Blocking
None.

### Should Fix / Non-Blocking Observations (No Blocker for Isolated Bench Run)
1. **`relu2_w2_v2_bench.hip:405-443` (Parity scope disclosure):** The benchmark checks bit-exact parity between GPU `relu2_w2_v2_dense_kernel` and GPU `relu2_w2_v2_gated_kernel` on normal scales (`120..125`) and positive finite `mid`. It does not invoke the CPU canonical reference (`run_w2_canonical_dense_entry_host` in `relu2_w2_v2_spec.hpp`) at runtime, nor does it exercise the `sc in {0, 253, 254, 255}` slow path or signed-zero/NaN replay inside the bench binary. Because our independent ISA and mathematical audit verified that GPU v2-dense matches the canonical dense reference, this does not block running the microbenchmark, but a dedicated CPU-vs-GPU parity test covering special scales and signed-zero/NaN inputs should run before kernel integration into `kernels/hip/`.
2. **`relu2_w2_v2_bench.hip:397-416` (Error short-circuit hygiene):** If `build_err_host != 0u`, the loop still proceeds to launch `relu2_launch_w2_v2_gated` on uninitialized `db.counts`/`db.glists` before failing `parity_ok`. Unreachable with the benchmark's hardcoded valid configs (`M in {4,1}`, `U in {36,10}`, `K=2400`), so non-blocking for this binary; future edits should skip the gated launch on `build_err_host != 0u` or zero-init `db.counts`/`db.glists`.
3. **`relu2_w2_v2_bench.hip:284` (CLI `--flush-mb` cap):** The CLI parser permits `--flush-mb` up to `4096` (4 GiB), which would exceed the target host's 3.0 GiB MemAvailable floor if misinvoked. Always pass `--flush-mb 64` explicitly.
4. **Minor hygiene notes (non-blocking):**
   - `relu2_w2_v2_spec.hpp:489` uses `#if 1` with closing `#endif  // !__HIP_DEVICE_COMPILE__` (verified via `llvm-readelf -sW` that no host helpers leaked into the device ELF).
   - `relu2_w2_v2_gfx1151.hip:19` comment states `keep VGPRs <= 64`, whereas compiled VGPR counts are `128` (dense) and `120` (gated) (legal, 10/12 waves/SIMD on `gfx1151`).
   - `relu2_w2_v2_gfx1151.hip:213, 231` computes `off0 = g0 * N` and `off0 << 4` in `uint32_t` (safe up to `N <= 1,048,575`, over 680x above Flash `N=1536`, but should use `size_t` if ever generalized).
   - `relu2_w2_v2_bench.hip:533` reports `build_ms` as mean only (dense/gated report both median and mean).
   - Aggressive `__forceinline__` across `switch(C)` yields `238 KiB` (`dense`) and `534 KiB` (`gated`) kernel binaries; harmless for correctness and memory, though worth checking for I-cache overhead if measured throughput trails expectations.

---

## Verdict & Safe Execution Command

- **Verdict:** **`APPROVE`**
- **Peak Memory (`--reps 10 --warmup 2 --flush-mb 64`):** **`135.923 MiB`** exact explicit app allocations (`132.187 MiB` GPU + `3.736 MiB` host peak), **~286 to 386 MiB** total including ROCm runtime overhead (safe against `1.0 GiB` cap and `3.0 GiB` free RAM floor).
- **Exact Safe CLI Invocation:**
  ```bash
  timeout 60 ./relu2_w2_v2_bench --reps 10 --warmup 2 --flush-mb 64
  ```
