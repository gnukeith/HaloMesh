# Independent Stage 2/3 Pre-Deploy Review (Reviewer A)

**Scope:** Read-only audit of 6 standalone cross-compiled `gfx1151` GPU microbenchmark binaries prior to isolated single-node execution on an idle target desktop (~4.62 GiB `MemAvailable`, 3.0 GiB hard floor, live inference service untouched).

**Focus:** Correctness, GPU/host memory safety, peak memory budget, lossless bit-exact parity, ISA compliance (`wave32`, 0 spills, 0 scratch, 0 FP64, 0 `hipLaunchCooperativeKernel`), timing honesty, and cleanup/side-effect isolation.

---

## Executive Summary & Per-Binary Verdict Table

**Result: 3 `APPROVE`, 3 `BLOCK`.**

- **Approved for isolated execution:** `gdp_m4_bench`, `relu2_bitmask_w2_bench`, `hmf8_bench` (peak buffers 79 to 253 MiB; ~230 to 403 MiB total including ~150 MiB ROCm/HIP runtime overhead).
- **Blocked (do not run on target node until fixed and rebuilt):**
  1. `bf12_csr_bench`: compiled ISA has an inverted `blockIdx.x < ceil_div(N,8)` guard that kills every block of every kernel (guaranteed `kErrLaunchContract` failure + bogus timings), a host-side dereference of device pointer `*p.d_err` on error paths, an unsynchronized `hipMemcpyAsync` host use-after-free, and ~914 MiB live buffers (~1.06 GiB with runtime) with no CLI shape cap.
  2. `zeroscan_probe`: guaranteed to false-fail its own 0-ULP parity gate (`d_mid >= 99` bit diffs out of 3,840 `mid` floats, `verdict=FAIL`) because the host runs glibc `std::tanh` while the device runs ROCm OCML `tanhf`, plus zero `hipFree` calls.
  3. `df11_bench`: clean kernels and parity harness, but unbounded peak live buffers hit **887.4 MiB** (507.7 MiB transient host peak during `pack()` reallocation) at hardcoded `n=22528, k=5632` with zero CLI arguments, pushing total unified-memory footprint to **~1.04 to 1.10 GiB** with ROCm runtime overhead (exceeding the 1.0 GiB gate).

| # | Binary | SHA-256 Match | ISA Audit (`gfx1151`) | Peak Buffers (Host + GPU) | Est. Total w/ ROCm (~150 MiB) | Est. Wall Time | Verdict | Safe CLI Command | Blockers (if any) |
|---|---|---|---|---:|---:|---:|---|---|---|
| 1 | `df11_bench` | YES (`6881f867...`) | PASS (3 kernels, 0 spills/scratch/FP64) | **887.4 MiB** (419.4 H + 468.0 G) | **~1,037 MiB (>1.0 GiB)** | ~8-15 s | **BLOCK** | N/A (no CLI flags) | Unbounded >1.0 GiB unified memory at hardcoded `n=22528` because host `w` (242 MiB) and `blob` (176.6 MiB cap) stay live during GPU allocs (`df11_bench.hip:87-100`). |
| 2 | `bf12_csr_bench` | YES (`c5444938...`) | PASS (6 kernels, 0 spills/scratch/FP64) | **914.0 MiB** (424.6 H + 489.3 G) | **~1,064 MiB (>1.0 GiB)** | N/A (broken) | **BLOCK** | N/A (broken kernel) | (1) `grid_x = blockIdx.x < ceil_div(N,8)` always true in all 6 kernels (`bf12_csr_gfx1151.hip:217,225,300,308`, ISA-proven); (2) host `*p.d_err` deref of device ptr (`:421,444,469,493`); (3) async H2D freed without sync (`bf12_csr_bench.hip:186-212`); (4) >1.0 GiB at `22528x5632` with no CLI shape cap. |
| 3 | `relu2_bitmask_w2_bench` | YES (`a40be405...`) | PASS (4 kernels, 0 spills/scratch/FP64) | **205.0 MiB** (5.6 H + 199.4 G) | **~355 MiB** | ~1-2 s | **APPROVE** | `./relu2_bitmask_w2_bench --reps 10 --warmup 2 --flush-mb 64` | None (non-blocking notes below). |
| 4 | `gdp_m4_bench` | YES (`f50da1fe...`) | PASS (6 kernels, 0 spills/scratch/FP64) | **78.6 MiB** (5.8 H + 72.8 G) | **~229 MiB** | ~0.5-1.5 s | **APPROVE** | `./gdp_m4_bench` | None (non-blocking notes below). |
| 5 | `zeroscan_probe` | YES (`b7a3757a...`) | PASS (4 kernels, 0 spills/scratch/FP64) | **0.46 MiB** (0.24 H + 0.22 G) | **~150 MiB** | <0.1 s | **BLOCK** | N/A (guaranteed FAIL) | (1) Guaranteed parity false-fail (`>=99/3840` `mid` bit diffs, max 3 ULP) from host glibc `std::tanh` vs device OCML `tanhf` under 0-ULP gate (`zeroscan_mxfp4_spec.hpp:232-240`, `zeroscan_mxfp4_gfx1151.hip:546-554`); (2) zero `hipFree` calls (`:496-558`). |
| 6 | `hmf8_bench` | YES (`68a44751...`) | PASS (7 kernels, 0 spills/scratch/FP64) | **252.8 MiB** (94.5 H + 158.2 G) | **~403 MiB** | ~5-10 s | **APPROVE** | `./hmf8_bench` | None (non-blocking Should-Fix on unpoisoned `dy` reuse between `raw` and `packed` warmup checks at `hmf8_bench.hip:270-277`). |

---

## Global Verification Summary (All 6 Binaries)

All verification commands were pinned to CPU 6 (`nice -n 19 ionice -c 3 taskset -c 6`), strictly read-only, with zero `hipcc` invocations and zero GPU/SSH access.

1. **SHA-256 checksums:** All 6/6 binaries matched their expected SHA-256 digests verbatim.
2. **Independent `audit_isa.py -v gfx1151`:** All 6/6 binaries exited `0` (`wavefront_size=32`, `uses_dynamic_stack=false`, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `private_segment_fixed_size=0`, zero `*_f64*` or `scratch_*` instructions).
3. **Device FP mode & build integrity:** Across all 6 binaries, the embedded AMDGCN device ELF matched the corresponding `*-gfx1151.out` byte-for-byte, no source file was newer than its compiled binary, and every kernel descriptor had `.amdhsa_float_denorm_mode_32 3`, `.amdhsa_ieee_mode 1`, `.amdhsa_dx10_clamp 1`, `.amdhsa_wavefront_size32 1`.
4. **Side-effect & cooperative-launch symbol audit (`llvm-nm -u`, `llvm-readelf -d`):** All 6 binaries link only `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`. Zero imports of `hipLaunchCooperativeKernel`, file I/O (`open`/`fopen`/`creat`/`unlink`/`mkdir`), sockets (`socket`/`bind`/`listen`/`connect`), or process execution (`system`/`popen`/`exec`/`fork`).

---

## Detailed Per-Binary Audits

### 1. `df11_bench` -> **BLOCK**

- **Binary:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/df11/df11_bench`
- **SHA-256:** `6881f8677307eda3950c81dcc755a76219ad481831497d55071ef22bb8740832` (MATCH)
- **Sources:** `/workspace/HaloMesh-DSpine-study-20261228/lab/la-dec1-df11-gfx1151/` (`df11_gfx1151_spec.hpp`, `df11_gfx1151.hip`, `df11_bench.hip`). Note: the spec file is named `df11_gfx1151_spec.hpp` (not `df11_spec.hpp`), confirmed via `.hipi` preprocessor markers.
- **ISA audit (`audit_isa.py -v gfx1151`):** PASS.
  - `evict`: 4 VGPR, 6 SGPR, 0 B LDS
  - `df11::gemv4<true>`: 34 VGPR, 17 SGPR, 4096 B LDS (2048 B `lut[1024]` + 2048 B `xs[512]`), 20 `ds_bpermute_b32`
  - `df11::gemv4<false>`: 28 VGPR, 16 SGPR, 2048 B LDS (`xs[512]`), 20 `ds_bpermute_b32`
  - 0 spills, 0 scratch, 0 FP64, 0 `s_trap`, 32 `v_fma_f32`, 0 `v_fmac_f32`.

#### Blocking Finding
1. **Unbounded unified-memory footprint exceeds 1.0 GiB with no CLI flags (`df11_bench.hip:87-100,153-159`).**
   - `int main()` hardcodes `{5632, 7168, 8192, 22528}` with `k = 5632` and accepts no CLI arguments.
   - Inside `bench(22528)`, host vectors `w` and `blob` remain live in scope for the entire duration of the GPU allocations and timing loop:
     - Host `w`: `22528 * 5632 * 2 B` = **242.00 MiB**
     - Host `blob` (~10.68 bpw per `clang.out` `gauss03`): **161.54 MiB** used, **176.62 MiB** `std::vector` capacity (no `reserve()` in `pack()`, so doubling realloc transiently holds old + new = **264.94 MiB**, giving a **507.71 MiB** transient host peak during `pack()`)
     - Host `x`, `y`, `expected`: **0.78 MiB**
     - GPU `raw`: **242.00 MiB**
     - GPU `packed`: **161.54 MiB**
     - GPU `flush`: **64.00 MiB**
     - GPU `dx`, `dy`, `lut`, `errors`: **0.43 MiB**
   - **Simultaneous live buffers:** `419.40 MiB (host) + 467.97 MiB (GPU)` = **887.37 MiB** (872.29 MiB excluding vector slack). Adding ~100 to 180 MiB of ROCm/HIP/HSA runtime overhead and H2D staging pushes `MemAvailable` consumption to **~990 to 1,070 MiB (~1.04 GiB)** on a desktop with only 1.62 GiB above its 3.0 GiB floor.
   - **Fix:** Immediately release host `w` and `blob` after uploading `raw` and `packed` (`w.clear(); w.shrink_to_fit(); blob.clear(); blob.shrink_to_fit();` right after `df11_bench.hip:99`), and optionally add `--max-n` / `--flush-mb` CLI flags. That alone drops live buffers from **887.4 MiB** down to **468.0 MiB** (~618 MiB w/ ROCm).

#### Correctness, Parity, Timing & Minor Notes (Clean)
- **Kernel & bitstream safety:** `Reader` lookahead (`df11_gfx1151_spec.hpp:130-143`) is bounded by `pack()`'s trailing zero guard word (`:206`) and `validate()`'s exact bitstream consumption check (`:243-244`). `xs` cooperative load and `update` strides (`df11_gfx1151.hip:44-61`) align cleanly across all 4 tokens.
- **Parity & timing:** Strongest per-rep verification: poisons `dy` to `0xff` and zeroes `errors` before every launch, runs 64 MiB `evict` flush + `hipDeviceSynchronize()`, interleaves AB/BA across 4 warmups + 12 reps, verifies `err == 0` and exact `std::memcmp` + FNV64 against independent CPU `reference()` on every single launch.
- **Minor notes (non-blocking):** `df11_gfx1151.hip:25` (`rows - 1`) lacks a `rows == 0` guard in the kernel itself (safe in bench since `rows >= 5632`); host CPU `reference()` was compiled without `-mfma` (980M `callq fmaf@PLT` calls across the 4 shapes), taking ~8 to 15 s CPU+GPU wall time (bounded <30 s).

---

### 2. `bf12_csr_bench` -> **BLOCK**

- **Binary:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/bf12_csr/bf12_csr_bench`
- **SHA-256:** `c5444938e78a10e7c359664b3b37cd38ed84f660714e01a6dbd33feb4e327ee4` (MATCH)
- **Sources:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/bf12_csr/` (`bf12_csr_spec.hpp`, `bf12_csr_gfx1151.hip`, `bf12_csr_bench.hip`).
- **ISA audit (`audit_isa.py -v gfx1151`):** PASS on register/wavefront rules (6 kernels, 25 to 38 VGPR, 23 to 48 SGPR, 5124 or 8208 B LDS, 0 spills, 0 scratch, 0 FP64, 0 `s_trap`), **but functional ISA audit caught a fatal launch-guard bug in all 6 kernels.**

#### Blocking Findings
1. **CRITICAL (Level-4 ISA-proven): Inverted `blockIdx.x` vs `gridDim.x` guard kills every CTA in all 6 kernels (`bf12_csr_gfx1151.hip:217,225,300,308`).**
   - Both `bf12_csr_gemv_kernel` (`:217,:225`) and `raw_bf16_gemv_kernel` (`:300,:308`) declare `const uint32_t grid_x = blockIdx.x;` and then test `grid_x < ceil_div_u32(N, kWavesPerCta)` inside `bad_launch`.
   - The host launchers (`:425,:473`) launch `gx = ceil_div_u32(N, kWavesPerCta)` blocks, so every launched block satisfies `0 <= blockIdx.x < ceil_div_u32(N, kWavesPerCta)`. Thus `bad_launch` is **always true for every block**.
   - Confirmed directly in the compiled `gfx1151` binary disassembly of both `bf12_csr_gemv_kernel<4u, true>` and `raw_bf16_gemv_kernel<4u, true>`: `s2` (system SGPR `workgroup_id_x`) is compared via `s_cmp_le_u32 s2, s8` (`s8 = (N-1)>>3 = ceil_div(N,8) - 1`), which unconditionally branches to `.LBB1_81` -> `.LBB1_83` (`v_mov_b32_e32 v6, 2` = `kErrLaunchContract` -> `atomicOr` -> return) without computing or storing a single output float.
   - Worse, `bf12_csr_bench.hip:267-339` does not abort when `!parity_ok`, so it proceeds to time empty instant-return kernels across all 4 shapes and emits bogus throughput figures before printing `BENCH_VERDICT FAIL`.
   - **Fix:** Check `gridDim.x < ceil_div_u32(N, kWavesPerCta)` (not `blockIdx.x`) in both kernels, and abort immediately if `!parity_ok`.
2. **CRITICAL (Host segfault on error path): Host-side dereference of device pointer `p.d_err` (`bf12_csr_gfx1151.hip:421,444,469,493`).**
   - In `launch_bf12_csr_gemv` and `launch_raw_bf16_gemv`, validation and launch error paths execute `*p.d_err |= v;` / `*p.d_err |= kErrLaunchContract;` on the host CPU even though `p.d_err` is a `hipMalloc` device pointer (`bf12_csr_bench.hip:185`). On gfx1151 without XNACK/HMM, this segfaults the host process.
   - **Fix:** Never dereference `p.d_err` on host; return the error bitmask (and/or use `hipMemcpy` if writing device memory is required).
3. **HIGH (Use-after-free hazard): Host vectors freed after `hipMemcpyAsync` without stream synchronization (`bf12_csr_bench.hip:186-212`).**
   - Lines 186-188 enqueue `hipMemcpyAsync` from pageable host vectors `w`, `cont`, `hx`; lines 210-212 immediately free those vectors via `.swap()` without calling `hipStreamSynchronize(stream)`.
   - **Fix:** Call `hipStreamSynchronize(stream)` (or synchronous `hipMemcpy`) before releasing `w`, `cont`, and `hx`.
4. **HIGH (Peak memory >1.0 GiB without CLI shape bound, `bf12_csr_bench.hip:163-212,390-395`).**
   - On `22528x5632` (hardcoded, cannot be skipped via CLI), before lines 210-212 free host memory, live buffers are: host `w` (242.00 MiB) + `cont` (~182.55 MiB at ~0.2% outliers) + `hx` (0.09 MiB) = **424.64 MiB**, plus GPU `d_w` (242.00 MiB) + `d_c` (~182.55 MiB) + `d_flush` (64.00 MiB) + `d_x`/`d_yr`/`d_yp`/`d_err` (0.78 MiB) = **489.33 MiB**.
   - **Simultaneous live buffers:** **913.97 MiB** (~1,064 MiB w/ ROCm runtime; even `--flush-mb 1` leaves ~851 MiB buffers / ~1.00 GiB total).
   - **Fix:** Allocate/upload/free `w` before allocating `cont` (or stream-copy and free `w` before `d_c`), and add a `--max-n` CLI filter.
5. **MEDIUM (Parity harness gaps):** `d_yr` and `d_yp` are never `hipMemset`ted before parity launches (`bf12_csr_bench.hip:183-184`), bench never runs the CPU oracle `reference_matmul_raw`, and `main()` omits a `gfx1151`/`wave32` device check.

---

### 3. `relu2_bitmask_w2_bench` -> **APPROVE**

- **Binary:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/relu2_w2/relu2_bitmask_w2_bench`
- **SHA-256:** `a40be405468a29810172ae89630ad895d02a7b88e2d8d5e0c1d0cfa0854e71a0` (MATCH)
- **Sources:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/relu2_w2/` (`relu2_bitmask_w2_spec.hpp`, `relu2_bitmask_w2_gfx1151.hip`, `relu2_bitmask_w2_bench.hip`).
- **ISA audit (`audit_isa.py -v gfx1151`):** PASS.
  - `relu2_w2_dense_kernel`: 36 VGPR, 40 SGPR, 0 B LDS, 50 `ds_bpermute_b32`, 10 `v_fma_f32`
  - `relu2_w2_gated_kernel`: 43 VGPR, 93 SGPR, 8192 B LDS, 20 `v_fma_f32`
  - `relu2_bitmask_build_kernel`: 29 VGPR, 34 SGPR, 4096 B LDS, 20 `ds_bpermute_b32`, 1 `s_barrier`
  - `relu2_flush_kernel`: 6 VGPR, 9 SGPR, 0 B LDS
  - 0 spills, 0 scratch, 0 FP64, 0 `s_trap`, 0 `v_fmac_f32`.
- **Peak memory budget (SAFE):**
  - Host peak: **5.60 MiB** during per-expert `upload_weights` (**0.85 MiB** during sweep).
  - GPU peak: **199.42 MiB** (`panels` 67.24 + `nm_nibbles` 63.28 + `nm_scales` 3.96 + `flush` 64.00 + `mid`/`out_dense`/`out_gated`/`glists`/`masks`/`force`/`counts`/`route`/`err` 0.94 MiB).
  - **Combined Host + GPU buffers:** **205.03 MiB** (~355 MiB w/ ROCm runtime), well below 600 MiB.
- **Correctness, safety & parity:**
  - Verified all grid/block bounds (`w2_dense_bad_launch`, `w2_gated_bad_launch`, `bitmask_build_bad_launch`), pointer alignments, OOB guards (`N % 32 == 0` guarantees `row0 + lane < N`), and barrier uniformity in `relu2_bitmask_build_kernel` (all 128 threads reach `__syncthreads()` at `:506`).
  - Verified mathematical bit-identity between `relu2_w2_gated_body`'s nested `(jj, b4, b8, b16)` reduction tree + `d0=c0+c2, d1=c1+c3, e=d0+d1` and `tree_reduce32_wave`'s `16, 8, 4, 2, 1` XOR butterfly, plus the signed-zero dense replay guard (`w2_leaf_needs_dense_replay`) and offline non-finite `force_masks`.
  - Parity checks exact 0-bit diff across all `40 * 1536` floats (`out_dense` and `out_gated` zeroed before parity) + `err_host == 0` across all 12 `(M, U, s)` points.
  - Timing: 64 MiB read+write flush kernel on default stream before every timed launch, AB/BA interleaved per rep, 2 warmups + 10 reps. Est. wall time: **~1 to 2 s**.
- **Non-blocking Should-Fix notes:**
  1. `relu2_bitmask_w2_bench.hip:456-461`: `hipMemset(db.err, 0, 4u)` clears `db.err` after `relu2_launch_bitmask_build` before reading it (a bad build would still be caught by `pdiff` against dense, except in degenerate cases).
  2. `relu2_bitmask_w2_bench.hip:585-596`: `build_ms` is measured hot-L2 (back-to-back without flush) and discards `bench_hip_ok` on `build_start`/`build_stop`/`relu2_launch_bitmask_build` inside that sub-block (`hipEventSynchronize` and `hipEventElapsedTime` are still checked). Remember to include `build_ms` when evaluating end-to-end gated vs dense latency.
  3. `relu2_bitmask_w2_bench.hip:180`: `db.flush` is not `hipMemset`ted before first read in `relu2_flush_kernel` (harmless for cache eviction).
  4. `relu2_bitmask_w2_bench.hip:330`: prints `prop.gcnArchName` without rejecting non-`gfx1151` devices (kernel still checks `wave32_ok_dev()`).
- **Safe deterministic CLI:**
  ```bash
  ./relu2_bitmask_w2_bench --reps 10 --warmup 2 --flush-mb 64
  ```
  (Do not pass huge `--flush-mb` values; CLI allows up to 4096.)

---

### 4. `gdp_m4_bench` -> **APPROVE**

- **Binary:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/gdp_m4/gdp_m4_bench`
- **SHA-256:** `f50da1fe6b65072185cdffcf7e635da47b779a6f140c85b7bba243c889e6f847` (MATCH)
- **Sources:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/gdp_m4/` (`gdp_m4_spec.hpp`, `gdp_m4_gfx1151.hip`, `gdp_m4_bench.hip`).
- **ISA audit (`audit_isa.py -v gfx1151`):** PASS.
  - `gdp_m1_kernel`: 54 VGPR, 21 SGPR, 256 B LDS, 44 `ds_bpermute_b32`
  - `gdp_commit_kernel`: 54 VGPR, 23 SGPR, 0 B LDS, 20 `ds_bpermute_b32`
  - `gdp_m4_fused_kernel<{0,1,2}>`: 58 to 61 VGPR, 26 to 34 SGPR, 1024 B LDS, 44 `ds_bpermute_b32`
  - `flush_cache`: 4 VGPR, 6 SGPR, 0 B LDS
  - 0 spills, 0 scratch, 0 FP64. Disassembly verified `1.0f / sqrtf(...)` expands to full 0.5-ULP IEEE-754 `v_sqrt_f32` + Newton rounding correction + `v_div_scale`/`v_rcp_f32`/`v_div_fmas_f32`/`v_div_fixup_f32` with subnormal rescaling (exact 0-ULP match with host `sqrtss`/`divss`), and `1.0f / sqrtf(128.0f)` emits identical `0x3db504f3` on host and device.
- **Peak memory budget (SAFE):**
  - Host peak (`H=40`): **5.82 MiB** (`Batch`, `base`, `ref`, `rows`, `expected`, `compare` copy).
  - GPU peak (`H=40`): **72.81 MiB** (`flush` 64.00 + `saves` 5.00 + `histories` 1.29 + `state` 1.25 + `cache`/`raw`/`hist`/`out`/`norm` 1.27 MiB).
  - **Combined Host + GPU buffers:** **78.63 MiB** (~229 MiB w/ ROCm runtime).
- **Correctness, safety & parity:**
  - Enforces `gfx1151` and `warpSize == 32` at startup (`gdp_m4_bench.hip:195`).
  - Verified all pointer alignments (`Row` `alignas(16)`, `Tile::load`/`store` 16-B aligned), `history()`/`advance()` bounds, and 16-lane subgroup isolation in `wave_dot<16>` (`__shfl_xor(..., 16)`).
  - Strongest parity suite of the 6 binaries: poisons `out`, `saves`, and `histories` to `0xff`, then verifies bit-exact `std::memcmp` + FNV64 against CPU `gdp_step_m4` and `gdp_step_m1` across all 3 head counts (`40, 14, 13`), all 3 fixture modes (zeros, subnormal `denorm_min` / `-0.0` / `FLT_MAX`, random), and all 5 accept counts (`a = 0..4`), checking outputs, base-state immutability, committed states, checkpoints, and conv histories.
  - Timing: `reset()` + 64 MiB `flush_cache` + `hipDeviceSynchronize()` before every timed launch, AB/BA interleaved, 4 warmups + 12 reps, `hipEvent` + host wall medians. Est. wall time: **~0.5 to 1.5 s**.
- **Non-blocking note (for future engine integration):**
  - `gdp_m4_gfx1151.hip:22,146` uses `__builtin_trap()` (`s_trap 2`, 6 sites in binary) for invalid grid/block/`a` checks. Unreachable on all bench launches (`h in {40,14,13}`, `threads=512`, `a in 0..4`), so safe for this standalone bench; replace with a sticky device error flag before integrating into a live serving runtime so malformed calls cannot fault a shared GPU queue.
- **Safe deterministic CLI:**
  ```bash
  ./gdp_m4_bench
  ```

---

### 5. `zeroscan_probe` -> **BLOCK**

- **Binary:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/ldaa1/zeroscan_probe`
- **SHA-256:** `b7a3757a1022d288f207654c2e2a7d99611070543cd4ec0d5fb9b0cc77a3edde` (MATCH)
- **Sources:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/ldaa1/` (`zeroscan_mxfp4_spec.hpp`, `zeroscan_mxfp4_gfx1151.hip` compiled with `-DZEROSCAN_BUILD_PROBE`).
- **ISA audit (`audit_isa.py -v gfx1151`):** PASS (4 kernels: `zeroscan_w1_kernel` 36 VGPR / 42 SGPR, `zeroscan_w2_kernel` 36 VGPR / 40 SGPR, `zeroscan_combine_kernel` 10 VGPR / 30 SGPR, `zeroscan_compact_kernel` 4 VGPR / 30 SGPR; all 0 B LDS, 0 spills, 0 scratch, 0 FP64, 0 `s_trap`).
- **Peak memory budget:** **0.46 MiB** combined buffers (0.24 MiB host + 0.22 MiB GPU; ~150 MiB w/ ROCm runtime). Wall time <0.1 s.

#### Blocking Findings
1. **CRITICAL (Level-4 ISA & exact fixture simulation proven): Guaranteed parity false-fail (`verdict=FAIL`, exit 1) due to host `std::tanh` vs device OCML `tanhf` mismatch on 0-ULP comparison (`zeroscan_mxfp4_spec.hpp:232-240`, `zeroscan_mxfp4_gfx1151.hip:546-554`).**
   - `tanh_f32()` calls device `tanhf(x)` on GPU and glibc `std::tanh(x)` on host.
   - Disassembly of `zeroscan_w1_kernel` shows device `tanhf` inlines ROCm OCML's two-branch approximation:
     - `|arg| < 0.625f` (`0x3f200000`): degree-9 Horner polynomial (`0xbbbac73d`, `0x3ca908c9`, `0xbd5c1c4e`, `0x3e088382`, `0xbeaaaa99`, pure `v_mul_f32`/`v_fma_f32`).
     - `|arg| >= 0.625f`: `1.0f - 2.0f * v_rcp_f32(1.0f + v_exp_f32(2|arg|*log2(e)))` (raw 1-ULP `v_exp_f32` and raw 1-ULP `v_rcp_f32`).
   - Simulating the **exact** `zeroscan_probe` fixture (`M=4, top_k=10, U=36, K_w1=64, N_w1=96, N_w2=48`, seeds `0x1111`/`0x3333`) with the exact disassembled OCML instructions produces **99 bit diffs out of 3,840 `mid` floats** (max 3 ULP). Even on the pure deterministic polynomial branch (`|arg| < 0.625f`, zero hardware transcendental uncertainty), token 0, slot 1, row 51 (`total=7.925048828125`, `arg=0.4953155517578125`) produces host `0x42573280` vs device `0x42573282` (2 ULP after squaring).
   - Because `zeroscan_mxfp4_gfx1151.hip:549-550` requires `d_mid == 0 && d_slot == 0 && d_out == 0 && fnv_h == fnv_d`, `zeroscan_probe` is guaranteed to print `verdict=FAIL` and exit `1` on real `gfx1151` hardware, invalidating it as a parity probe.
   - **Fix:** Either use an identical shared polynomial/rational `tanh` implementation on both host and device if 0-ULP bit parity is required, or split the probe gate into bounded ULP tolerance for `tanhf`-derived `mid` plus 0-ULP bit-exact checks for `zeroscan_compact_kernel`, `zeroscan_w2_kernel` (fed identical `mid`), and `zeroscan_combine_kernel`.
2. **MEDIUM (Resource hygiene): Zero `hipFree` calls (`zeroscan_mxfp4_gfx1151.hip:496-558`).**
   - Allocates 11 device buffers via `hipMalloc` and never calls `hipFree` (`hipFree` is absent from dynamic imports). Reclaimed on process exit, so not a persistent leak, but should be wrapped in RAII or freed cleanly before returning.
3. **LOW (Missing runtime guard & uninitialized outputs):**
   - `main()` does not check `hipGetDeviceProperties` (`gfx1151`, `warpSize == 32`), and `dmid`/`dslot`/`dout` are never zeroed before launch (safe only because the hardcoded `ids` fixture has no `-1` padding).

---

### 6. `hmf8_bench` -> **APPROVE**

- **Binary:** `/workspace/HaloMesh-DSpine-study-20261228/research128/b8-hmf8-cross/hmf8_bench`
- **SHA-256:** `68a44751d497d34ee1bd8f03f6e349f1bd878423b3029e2cddc3907ef9e38e34` (MATCH)
- **Sources:** `/workspace/HaloMesh-DSpine-study-20261228/research128/b8-hmf8-cross/` (`hmf8_spec.hpp`, `hmf8_gfx1151.hip`, `hmf8_bench.hip`).
- **ISA audit (`audit_isa.py -v gfx1151`):** PASS.
  - `flush_cache_kernel`: 12 VGPR, 10 SGPR, 0 B LDS
  - `hmf8_gemv_kernel<1, {true,false}>`: 40/23 VGPR, 28/18 SGPR, 512/0 B LDS
  - `hmf8_gemv_kernel<4, {true,false}>`: 59/53 VGPR, 42/22 SGPR, 512/0 B LDS
  - `hmf8_gemv_kernel<8, {true,false}>`: 87/75 VGPR, 46/24 SGPR, 512/0 B LDS
  - 0 spills, 0 scratch, 0 FP64, 0 `s_trap`, 169 `v_fma_f32`, 0 `v_fmac_f32`.
  - Disassembly of all 6 GEMV kernels confirmed 2 `s_barrier`s in every `Packed=true` variant, clean `row < rows` guard (`v_cmpx_gt_u32_e64`), unconditional `global_store_b32` for every valid row across all `M` outputs, and `global_atomic_cmpswap_b32` error reporting.
- **Peak memory budget (SAFE):**
  - Worst shape `text_engram_25600x2048` (`M=8`, ~6.855 bpw per `clang.out`):
    - Host during `pack()` (while only 64.5 MiB GPU `FlushState` exists): **118.80 MiB** (+ 64.5 MiB GPU = 183.3 MiB).
    - Host during `bench_shape_m<8>`: `raw` (50.00 MiB) + `packed` (42.88 MiB) + `scales` (0.05 MiB) + `x`/`oracle`/`out` (1.60 MiB) = **94.52 MiB**.
    - GPU during `bench_shape_m<8>`: `flush` (64.50 MiB) + `d_raw` (50.00 MiB) + `d_packed` (42.88 MiB) + `d_scales`/`dx`/`dy`/`err` (0.86 MiB) = **158.24 MiB**.
  - **Combined Host + GPU buffers:** **252.75 MiB** (~403 MiB w/ ROCm runtime), well below 600 MiB.
- **Correctness, safety & parity:**
  - Verified exact OCP FP8 E4M3 decode (`e4m3_to_f32`), branchless NaN detector (`fp8_nan_flags_u32`), E8M0 scaling (`e8m0_scale`), coalesced `sm_word_byte_offset` including partial-stripe `5120x768` (`blocks = 24 < 32`), and bitstream refill bounds (`load_u32_unaligned` max 3-byte overshoot covered by `kTrailerBytes = 4` zero trailer; `bits_in < 32` implies `bits_in + 32 <= 63 < 64`).
  - Runs `test_device_nan_rejection` on both raw and packed kernels for E4M3 `0x7F` NaN and E8M0 `255` NaN scale before benchmarking.
  - Compares both `raw` and `packed` against CPU `emulate_gemv_raw<M>` with exact `std::memcmp` + FNV64 across all 6 shapes and `M in {1, 4, 8}`, synced via `hipEventSynchronize(ev_stop)` before D2H copy.
  - Timing: 64 MiB `flush_cache_kernel` + `hipStreamSynchronize` before every timed launch, AB/BA interleaved across 4 warmups + 12 pairs, reporting both physical and effective GB/s plus GPU event and host wall medians. Est. wall time: **~5 to 10 s** (1.40B host `fmaf@PLT` calls across 6 shapes x `M=1,4,8` + ~0.6 s GPU, well under 30 s).
- **Non-blocking Should-Fix notes:**
  1. **Unpoisoned `dy` reuse between `raw` and `packed` parity checks (`hmf8_bench.hip:228,270-277`):** `dy` is not poisoned (`hipMemset(dy.ptr, 0xff, ...)`) before `run_once(false)` or between `run_once(false)` (`raw`) and `run_once(true)` (`packed`). On this compiled binary, disassembly proves `hmf8_gemv_kernel<{1,4,8}, true>` has no early-exit bug and writes every valid output row unconditionally (and `test_device_nan_rejection` independently exercises the packed kernel), so it is safe to run as-is. In the next edit, poison `dy` with `0xff` before each parity launch so `verify_out("packed")` cannot pass vacuously on a future regression.
  2. `hmf8_bench.hip:338`: `main()` logs `prop.gcnArchName` and `prop.warpSize` without rejecting non-`gfx1151` / non-wave32 targets at runtime.
  3. `hmf8_bench.hip:21`: `kRankBandwidthGBs = 243.6` is a hardcoded denominator for `*_bw_pct` display fields only (does not affect timing or raw GB/s).
- **Safe deterministic CLI:**
  ```bash
  ./hmf8_bench
  ```

---

## Recommended Isolated Execution Order (Approved Binaries Only)

Run sequentially (never concurrently) to keep peak unified-memory delta <= ~403 MiB (`MemAvailable` stays >= ~4.2 GiB, well above the 3.0 GiB hard floor):

1. `./gdp_m4_bench` (~79 MiB buffers / ~229 MiB total, ~0.5-1.5 s)
2. `./relu2_bitmask_w2_bench --reps 10 --warmup 2 --flush-mb 64` (~205 MiB buffers / ~355 MiB total, ~1-2 s)
3. `./hmf8_bench` (~253 MiB buffers / ~403 MiB total, ~5-10 s)

Hold `df11_bench`, `bf12_csr_bench`, and `zeroscan_probe` until their blockers above are fixed, rebuilt on the dev host, re-audited via `audit_isa.py`, and re-reviewed under Stage 4 (fix invalidates prior sign-off).
