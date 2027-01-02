# Stage 4 Pre-Deploy Review Report (Reviewer A, an independent reviewer)

- **Artifact:** `dsa_m4_splitk_bench` (`LD-DEC3`, 40-CU Split-K FlashDecoding rewrite of DSA `M=4` for `gfx1151`)
- **Review Scope:** Independent Stage 2/3/4 static, binary, ISA, mathematical, memory, safety, and benchmark-honesty audit (read-only against the target artifact; zero target-node access, zero `hipcc` calls, zero edits to tracked files)
- **Audit Depth:** Pre-deploy binary + source + disassembly + mathematical verification
- **Verdict:** **APPROVE** (approved for standalone `gfx1151` microbenchmark execution; see non-blocking production-integration follow-ups below)

---

## Executive Summary

`dsa_m4_splitk_bench` passes every Stage 2, 3, and 4 pre-deploy safety, provenance, ISA, memory, correctness, and benchmark-honesty gate for a standalone `gfx1151` microbenchmark run.

All four artifact SHA-256 digests matched the expected hashes at both the start and the end of this review. The embedded AMDGCN code object matches the standalone `.out` ELF byte-for-byte, the `.hip_fatbin` section matches the `.hipfb` bundle byte-for-byte, and `audit_isa.py` plus independent `.kd` descriptor decoding confirm 9 wave32 kernels, 1 GPU image, zero spills, zero scratch, zero FP64, IEEE FP32 round-to-nearest-even with denorms preserved, and legal occupancy with LDS at most 39,368 B (16,420 B for the new Split-K attention kernels, fitting 2 CTAs per WGP across all 40 CUs).

The binary is a minimal PIE executable importing only standard HIP and C/C++ runtime symbols, with zero network, filesystem-write, subprocess, `hipDeviceReset`, `hipLaunchCooperativeKernel`, or PII/path leaks. Peak combined explicit GPU `hipMalloc` (78.00 MiB) and host heap (14.78 MiB) is 92.79 MiB (0.091 GiB), leaving well over 4.0 GiB free on a 4.6 GiB `MemAvailable` node. Every kernel parity gate, negative control, 64 MiB cache flush, AB/BA alternation, and `attn + merge` combined timing metric is compiled cleanly into the binary with zero shortcuts. Total runtime is estimated at 5 to 17 seconds, comfortably under 60 seconds.

No blocking issues were found. One minor non-blocking hygiene issue (`split_counts` written identically by both head groups without a `blockIdx.x == 0` guard) is hardware-benign on `gfx1151` for this microbenchmark, and should be guarded before integrating the kernel into production `kernels/hip/`.

---

## 1. SHA-256, Provenance & ISA Audit

### 1.1 SHA-256 Integrity (Start and End of Review)

| File | Expected SHA-256 | Start Check | End Check | Status |
|---|---|---|---|---|
| `dsa_m4_splitk_bench` | `5f94ddc9ca2dfec952e77b083dd19e3521d61b6cff49cf105662f7ddd6699604` | Match | Match | PASS |
| `dsa_m4_splitk_spec.hpp` | `fd1271edc2d4c8df68966b1eb6a3340a7079184bde3f10e8ec8785c7d109edc8` | Match | Match | PASS |
| `dsa_m4_splitk_gfx1151.hip` | `7a90ac77bdf46415e77662d281e826782514d4ead2bb3655c04fa4a4a7d3d04a` | Match | Match | PASS |
| `dsa_m4_splitk_bench.hip` | `1d935c2d8de3aff821c5b1bc74388797667e360e4f4a4fa13ba146fbcdbe5888` | Match | Match | PASS |
| Embedded AMDGCN ELF vs `.out` | `dacf216d9136eb839d5f9841d4f8af11e689a220c2016276d34df4435629ef68` | Match (`cmp -s`, 88,688 B) | Match | PASS |

### 1.2 Build Provenance
- Extracted `.hip_fatbin` section (92,784 B) matches saved `.hipfb` byte-for-byte.
- Extracted `image.0.hipv4-amdgcn-amd-amdhsa--gfx1151` (88,688 B) matches saved `dsa_m4_splitk_bench-hip-amdgcn-amd-amdhsa-gfx1151.out` byte-for-byte (`cmp -s`).
- Device and host `.hipi` preprocessed streams match the exact source lines of `dsa_m4_splitk_spec.hpp`, `dsa_m4_splitk_gfx1151.hip`, and `dsa_m4_splitk_bench.hip` (only preprocessor whitespace collapse on aligned declarations).
- Host `main` opcode sequence in `dsa_m4_splitk_bench` matches saved host `.o` identically (149/149 instructions).
- Host `.s` confirms strict FP semantics (`-ffp-contract=off`): zero SSE/AVX FMA contractions (`vfmadd`/`vfmsub`: 0), explicit `fmaf@PLT` calls (224), plain `mulss`/`addss` preserved.
- Toolchain metadata: `clang version 22.0.0.rocm`, `LLD 22.0.0`.

### 1.3 Independent `audit_isa.py` and `.kd` Descriptor Audit
Command run (pinned to CPU 6 with ROCm LLVM on `PATH`):
`audit_isa.py gfx1151 dsa_m4_splitk_bench -v` exited 0:
`gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 9, 'images': 1, 'wmma': 0, 'bpermute': 0, 'bfi': 4}`

Independent `.rodata` `.kd` descriptor decoding and disassembly audit across all 9 kernels:

| Kernel | Max Threads | Wave | VGPR Used (Alloc / Gran) | SGPR | LDS (B) | Scratch / Spills | FP64 | IEEE / Denorm32 / Round32 | Max Waves/SIMD (`gfx1151`) |
|---|---|---|---|---|---|---|---|---|---|
| `dsa_m4_splitk_attn_kernel<F16>` | 1024 | 32 | 58 (72 / g=7) | 26 | 16,420 | 0 / 0 | 0 | 1 / 3 / 0 | 16 (2 CTAs/WGP, 40 CTAs/GPU) |
| `dsa_m4_splitk_attn_kernel<FP8<256>>` | 1024 | 32 | 60 (72 / g=7) | 26 | 16,420 | 0 / 0 | 0 | 1 / 3 / 0 | 16 (2 CTAs/WGP, 40 CTAs/GPU) |
| `dsa_m4_splitk_merge_kernel` | 128 | 32 | 12 (24 / g=1) | 24 | 4 | 0 / 0 | 0 | 1 / 3 / 0 | 16 (legal for 128-CTA grid) |
| `dsa_cp3_merge_kernel` | 128 | 32 | 13 (24 / g=1) | 19 | 0 | 0 / 0 | 0 | 1 / 3 / 0 | 16 (legal for 128-CTA grid) |
| `flush_cache` | 1024 | 32 | 4 (24 / g=0) | 6 | 0 | 0 / 0 | 0 | 1 / 3 / 0 | 16 |
| `legacy::dsa_m4_fused_kernel<F16>` | 1024 | 32 | 61 (72 / g=7) | 40 | 29,748 | 0 / 0 | 0 | 1 / 3 / 0 | 16 (1 CTA launched) |
| `legacy::dsa_m4_fused_kernel<FP8<256>>` | 1024 | 32 | 61 (72 / g=7) | 40 | 29,812 | 0 / 0 | 0 | 1 / 3 / 0 | 16 (1 CTA launched) |
| `legacy::dsa_m1_kernel<F16>` | 512 | 32 | 45 (next_free=97, g=12) | 38 | 39,240 | 0 / 0 | 0 | 1 / 3 / 0 | 12 (needs 4 waves/SIMD, legal) |
| `legacy::dsa_m1_kernel<FP8<256>>` | 512 | 32 | 45 (next_free=97, g=12) | 38 | 39,368 | 0 / 0 | 0 | 1 / 3 / 0 | 12 (needs 4 waves/SIMD, legal) |

Key ISA verifications:
- Every `.kd` descriptor sets `wave32=1`, `round32=0`, `round16_64=0`, `denorm32=3`, `denorm16_64=3`, `dx10_clamp=1`, `ieee=1`, `wgp=1`, `mem_ordered=1`, `forward_progress=1`.
- Note on `legacy::dsa_m1_kernel`: actual max VGPR used in disassembly is `v44` (45 VGPRs, matching `.vgpr_count: 45`), while LLVM padded `.amdhsa_next_free_vgpr` to 97 (`gran=12`, 12 waves/SIMD on `gfx1151`'s 1536-VGPR SIMD file with 24-VGPR wave32 allocation blocks) to match the LDS-capped occupancy of 12 waves/SIMD. A single 512-thread CTA uses 4 waves/SIMD (16 waves per WGP), so occupancy is completely legal.
- `dsa_m4_splitk_merge_kernel` and `dsa_cp3_merge_kernel` emit full IEEE 754 correctly-rounded FP32 division (`v_div_scale_f32`, `v_rcp_f32_e32`, `v_fma_f32`, `v_fmac_f32`, `v_div_fmas_f32`, `v_div_fixup_f32`), matching host `divss`.
- `dsa_m4_splitk_attn_kernel` emits `global_store_b64` exclusively for `State::out` (0 `global_store_b128`), respecting `offsetof(State, out) = 8` and `sizeof(State) = 1032` (8-byte aligned, not 16-byte aligned for even state indices).
- Explicit `add(mul(p, 0x1p-4f), 0.0f)` is preserved as `v_mul_f32 0x3d800000` + `v_add_f32 0, ...` + `v_cmp_class_f32(..., 0x1f8)` (exact finite check), confirming strict non-fast-math codegen.

---

## 2. Safety, Memory Budget & Side-Effect Audit

### 2.1 Dynamic Dependencies, Symbols, and Strings
- `readelf -d`: PIE executable with 5 direct `NEEDED` libraries: `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`.
- `nm -uC` and full host call-graph scan:
  - Present HIP calls: `hipGetDevice`, `hipGetDevicePropertiesR0600`, `hipMalloc`, `hipFree`, `hipMemcpy`, `hipMemset`, `hipLaunchKernel`, `hipGetLastError`, `hipGetErrorString`, `hipDeviceSynchronize`, `hipEventCreate`, `hipEventDestroy`, `hipEventRecord`, `hipEventSynchronize`, `hipEventElapsedTime`, fatbin registration/unregistration.
  - Confirmed **ABSENT**: `hipDeviceReset`, `hipLaunchCooperativeKernel`, `hipHostRegister`, `socket`/`connect`, `open`/`fopen`/`unlink`, `system`/`popen`/`exec*`, `getenv`.
- `strings -a` + `.debug_str` + `.debug_line_str` scan: zero PII, zero local user paths, zero private IPs, zero personal hostnames. (Only standard distro CRT debug reference `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib` from `atexit.c`.)
- `main()` takes no CLI arguments, reads no environment variables directly, writes no files, and outputs strictly to `stdout`/`stderr`.

### 2.2 Exact Peak Memory Budget
Constants: `M=4`, `H=32`, `N=128`, `D=256`, `K=2048`, `kRows=8196`, `kS=20`, `sizeof(F16)=1024 B`, `sizeof(FP8<256>)=520 B`, `sizeof(State)=1032 B`, `sizeof(Entry)=8 B`, `flush=64.00 MiB`.

| Case | Base GPU `hipMalloc` | Neg-Control GPU Extra | Peak GPU `hipMalloc` | Peak Host Heap (incl. `to_host` temp) | Combined Explicit Peak |
|---|---|---|---|---|---|
| `F16 U=2048` | 75.36 MiB | +2.65 MiB | **78.00 MiB** | **14.78 MiB** | **92.79 MiB** |
| `F16 U=8192` | 75.40 MiB | 0.00 MiB | 75.40 MiB | 14.83 MiB | 90.23 MiB |
| `FP8-row U=2048` | 71.42 MiB | +2.65 MiB | 74.06 MiB | 10.84 MiB | 84.91 MiB |
| `FP8-row U=8192` | 71.46 MiB | 0.00 MiB | 71.46 MiB | 10.89 MiB | 82.35 MiB |

- Each `benchmark()` call owns its `Buffer<T>` allocations via RAII and calls `hipFree` before the next case starts; only the single 64.00 MiB `flush` buffer lives across cases.
- Combined explicit peak is **92.79 MiB (0.091 GiB)**, enforced in-binary by `require(peak_mib < 150.0)`.
- Including typical ROCm/HSA userspace runtime overhead (~200 to 350 MiB), total footprint stays under **0.45 GiB** (well below the 1.0 GiB ceiling), leaving **>= 4.1 GiB free** on a ~4.6 GiB `MemAvailable` node (comfortably above the >= 3.0 GiB margin).

### 2.3 Kernel Bounds, Synchronization, Math, and Resource Cleanup
- **Loop bounds and array indexing:** Verified across `dsa_m4_splitk_attn_kernel`, `dsa_m4_splitk_merge_kernel`, `dsa_cp3_merge_kernel`, `flush_cache`, and both `legacy` kernels.
  - `dsa_m4_splitk_attn_kernel` validates `S >= 1`, `0 <= n <= 8192`, `rows >= 4`, `0 <= p0 <= rows - 4`, `0 <= lo <= hi <= n`, `bounds[0] == 0`, `bounds[S] == n`, and every `plan[k]` entry (`0 <= pos < rows`, `1 <= mask < 16`, strict `pos` monotonicity across `k - 1` including split boundaries, causal `pos <= p0 + ctz(mask)` with `mask != 0` guaranteed before `__builtin_ctz`).
  - `qbase` (`max idx 32767 < 32768`), `s_kv[8][512]` (`load_r in 0..7`, `load_elem in 0..508` step 4), `split_states[S * N]` (`max idx S*N - 1`), `split_counts[M * S]` (`max idx 4*S - 1`), `merged[N]`, `out[N * D]`, and `flush[16777216]` (`65536 * 256 == 16777216`) are all strictly in bounds with verified natural alignment.
- **`__syncthreads()` uniformity:** Verified in both source and compiled AMDGCN disassembly:
  - `dsa_m4_splitk_attn_kernel`: all 4 `s_barrier` instructions execute with full `EXEC` restored and scalar-uniform loop exit (`s_cmp_ge_i32 s7, s19`), including when `lo == hi` (empty split) or `cnt < 8` (partial tile).
  - `dsa_m4_splitk_merge_kernel`: 1 uniform `s_barrier` after `s_bad` validation; early returns in the merge loop occur after all barriers.
  - `dsa_cp3_merge_kernel`: 0 barriers.
  - `legacy` kernels: all 6 barriers uniform inside the tile loop; early returns strictly block-uniform.
- **DPP 16-lane reduction math:**
  - Branch `if (!(s_mask[r] & token_bit)) continue;` uses `token_bit = 1u << ((tid >> 8) & 3)`, which is constant across all 32 lanes of every wave32 (`tid >> 5` constant). Thus all 4 DPP ops execute with `EXEC = 0xffffffff`.
  - Sequence `row_ror:8` (`n^8`) -> `quad_perm:[1,0,3,2]` (`n^1`) -> `quad_perm:[2,3,0,1]` (`n^2`) -> `row_ror:4` (flips bit 2 between the two 8-lane equivalence classes already invariant under bits 0, 1, and 3) produces bit-identical sums across all 16 lanes in each row by IEEE FP32 addition commutativity. Independently verified over 5,000 random and adversarial cancellation FP32 trials (0 lane bit differences).
- **Numerical primitives (independently verified in Python with `libm::fmaf`):**
  - `half()` and `half_lo`/`half_hi` NaN canonicalization: 0 mismatches across all 65,536 `uint16_t` inputs.
  - `e4m3()`: 0 mismatches across all 256 `uint8_t` inputs against OCP FP8 E4M3FN.
  - `splitk_exp()`: tested across 208,022 points over `(-104, 0)` plus subnormal onset (`-88.72`), `-2^-25`, `-104.0`, `+-0.0`, `+-inf`, `NaN`; `max_ulp = 1`, zero exponent-range violations in `n1 + 127` and `n2 + 127`.
- **Resource cleanup:** Every `Buffer<T>` frees via RAII `hipFree` (all constructed with `n > 0`), and `hipEventDestroy(start/stop)` executes at the end of every `benchmark()` call. Fatal `require()`/`HIP()` failures call `std::exit(EXIT_FAILURE)` immediately without throwing across destructors.

---

## 3. Correctness & Benchmark Honesty Audit

### 3.1 Real GPU Parity & Error-Readback Gates
Confirmed present and active in both source and compiled host binary (`12 bcmp@plt`, `59 hipMemcpy@plt`, `81 hipMemset@plt`, `24 hipDeviceSynchronize@plt`):
- **Device output poisoning:** Every output buffer (`split_d`, `counts_d`, `merged_d`, `out_d`) is poisoned with `0x5a` via `hipMemset` before parity and determinism launches, eliminating stale-buffer false passes.
- **Error-word verification:** `error_d` is zeroed before every launch, read back from GPU via `hipMemcpy(..., hipMemcpyDeviceToHost)`, and checked against `0u` (or the exact expected error mask in negative controls) on every parity, determinism, timing, and negative-control launch.
- **Legacy parity:** Legacy M4 and Legacy M1x4 GPU outputs are compared byte-for-byte (`std::memcmp == 0`) against the host reference AND against each other, printing `legacy_state` and `legacy_out` hashes for cross-checking against prior runs.
- **Split-K parity and pins:** `split_d`, `counts_d`, `merged_d`, and `out_d` from real GPU runs are compared byte-for-byte against host emulators AND against `kSplitKPins` FNV-1a hashes, plus checked `<= 2.0e-5` max abs error against both uninterrupted FP32 and FP64 references.
- **Determinism & CP3 parity:** Re-runs `splitk_attn` + `splitk_merge` from `0x5a`-poisoned buffers and asserts identical hashes; verifies `dsa_cp3_merge_kernel` byte-exact against host CP3 reference and `<= 2.0e-5` against full Split-K output.
- **Negative controls (`U=2048`, `F16` and `FP8-row`):** Verifies causal violation (`invalid`), K/V/Q/scale Inf/NaN/0 (`nonfinite` / `invalid`), empty plan (`ok` then `empty`), and empty split insertion at split 10 (byte-exact identity after `0x5a` poisoning).

### 3.2 Benchmark Honesty & Wall-Time Estimate
- **Cache flush & synchronization:** Every single timed launch is preceded by `flush_cache<<<65536, 256>>>` over 64.00 MiB (2x the 32 MiB MALL, 128 MiB read+write traffic) followed by `hipDeviceSynchronize()`.
- **AB/BA alternation:** 4 warmup pairs (`-4..-1`) + 12 measured pairs (`0..11`), alternating forward (`M1x4, M4, splitk_attn, splitk_merge, CP3_merge`) and reverse order on even/odd iterations. Reports exact 12-sample medians for both `hipEventElapsedTime` and host `steady_clock` wall time.
- **Honest `attn + merge` accounting:** Prints `splitk_attn`, `splitk_merge`, and `splitk_total = at + mg` for both GPU event and host wall time, and computes `speedup_vs_M4` and `speedup_vs_M1` against `splitk_total` (never hiding merge time). Note that flushing 64 MiB between `attn` and `merge` forces `merge` to read the 2.52 MiB `split_d` cold from DRAM (conservative relative to back-to-back inference where `split_d` stays hot in MALL; only the ~2 to 5 us stream inter-kernel dispatch gap is unmeasured in event time, while wall time conservatively double-counts host sync).
- **Estimated total wall time:**
  - Host CPU reference passes across 8 cases: ~1.5 to 4.0 s (pessimistic ~8.0 s).
  - 640 timed launches (8 cases x 16 pairs x 5 kernels) + 640 x 64 MiB flushes (~0.5 to 1.5 s) + legacy M1x4/M4 1-CU runs (~1.5 to 5.0 s) + Split-K/CP3 runs (<0.1 s) + parity/negative controls + HIP init (~0.5 to 2.0 s).
  - **Typical total wall time:** ~5.1 s. **Pessimistic bound:** ~17.0 s (comfortably `< 60 s`).

---

## 4. Findings Summary

### Blocking Findings
None.

### Non-Blocking / Should-Fix Before Production Integration
1. **`dsa_m4_splitk_gfx1151.hip:278` (Redundant concurrent store to `split_counts`):**
   - `if (pair2 == 0 && lane2 == 0) split_counts[tok2 * S + split2] = count;` executes in both `blockIdx.x == 0` and `blockIdx.x == 1`. Both CTAs compute the exact same `count` and issue an identical aligned 32-bit `global_store_b32` with no reader until the subsequent merge kernel, so it is hardware-benign on `gfx1151` for this standalone microbenchmark.
   - Before integrating into `kernels/hip/`, change to `if (blockIdx.x == 0 && pair2 == 0 && lane2 == 0)` to eliminate the formal C++/HIP memory-model data race and cut redundant global stores in half.
2. **`dsa_m4_splitk_gfx1151.hip:189` (Template assumption on `FP8<Block>`):**
   - `const int bidx = load_elem / Row::block_elems;` assumes 4 contiguous elements share one scale block (`Row::block_elems % 4 == 0`). Valid for `FP8<256>` (compiled) and `FP8<128>` (header); add `static_assert(Row::block_elems % 4 == 0);` before reusing for arbitrary block sizes.
3. **`dsa_m4_splitk_gfx1151.hip:355` (Synthetic subnormal `s.sum` in `merge_body`):**
   - For all valid attention states `s.sum >= 1.0f`, so `inv = 1.0f / s.sum <= 1.0f` cannot overflow `mul(a0, inv)`. If `dsa_cp3_merge_kernel` is later exposed as a generic merge primitive taking arbitrary caller states, check `finite_bits` on normalized outputs when `out != nullptr`.
4. **`dsa_m4_splitk_bench.hip:515-538` (Legacy host `libm` dependency, fail-closed):**
   - Legacy M4/M1 bit-exact verification compares GPU `device_exp` (glibc 2.44 `__expf_fma`) against runtime `libm.so.6::expf`. On any mismatched `libm`, the binary fails closed on `FAIL legacy M4 state`; Split-K itself uses `splitk_exp` on both host and GPU and has zero `libm` dependency.

---

## 5. Verdict & Exact Safe CLI Invocation

**VERDICT: APPROVE**

After staging the verified binary on the target `gfx1151` compute node in an isolated temporary directory, verify its SHA-256 checksum matches before executing, and run with a hard `timeout` bound:

```bash
echo "5f94ddc9ca2dfec952e77b083dd19e3521d61b6cff49cf105662f7ddd6699604  dsa_m4_splitk_bench" | sha256sum -c - && \
LC_ALL=C timeout --signal=TERM --kill-after=10s 90s ./dsa_m4_splitk_bench
```

Remove the temporary staged binary after capturing stdout/stderr logs.
