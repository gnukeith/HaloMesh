# Stage 2/3 Pre-Deploy Review (Reviewer A): `bf16_relu2_w2_bench` (`LA-DEC5`)

- **Verdict:** **APPROVE**
- **Reviewer:** Reviewer A (Correctness, Memory Bounds, Lossless Parity & ISA)
- **Artifact:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/bf16_relu2_w2/bf16_relu2_w2_bench`
- **Verified Binary SHA-256:** `579c45309ae4937dfdb9a4503ea90bd7e4410739d276dd503c0d6cd608372d41` (exact match)
- **Exact Peak Explicit Allocation (GPU + Host):** **211.70 MiB** (`221,984,856` bytes: `211.39 MiB` GPU + `0.32 MiB` Host; `<= 250 MiB` cap, `< 0.5 GiB` incl. ROCm overhead)
- **Estimated Wall Time (Idle Strix Halo, Zen 5 + gfx1151):** **~11 to 18 s** (conservative upper bound `< 30 s`, well under `90 s`)
- **Review Depth:** Full binary + ISA + source audit (read-only, pinned to CPU 9)

## What this binary does

`bf16_relu2_w2_bench` is a standalone gfx1151 HIP microbenchmark for `LA-DEC5`, testing exact-zero `squared_relu` sparsity combined with lossless `BF12+CSR` column-major BF16 weight compression on `down_proj` (`w2`) across two per-rank shard shapes (`N=5632, K=7552` for dense FFNs and `N=5632, K=2432` for shared experts). For 44 total `(K, T, s, rho)` trials (`T in {1,2,3,4}`), it benchmarks three interleaved arms (`dense`, `sparse`, and `bf12`) with a 64 MiB cache flush before every timed launch (including compaction) and checks exact bit-for-bit IEEE FP32 output parity against a CPU `std::fma` reference on every warmup and measured repetition.

## Verdict

**APPROVE** for isolated single-node execution on an idle gfx1151 target desktop (`~4.6 GiB` MemAvailable, `3.0 GiB` hard floor, live worker untouched). Zero blocking correctness, memory-bound, ISA, security, or lossless-parity defects were found in the compiled binary or source files.

### Exact Safe CLI Invocation

`main()` takes no CLI arguments and validates device 0 (`gfx1151`, `warpSize == 32`) before allocating GPU memory. Stage the binary to a temporary path on the target node (for example `/tmp/bf16_relu2_w2_bench`), verify its SHA-256 and `MemAvailable >= 3.0 GiB`, run under a 90 s timeout, and remove the staged binary afterward:

```bash
sha256sum -c <<< '579c45309ae4937dfdb9a4503ea90bd7e4410739d276dd503c0d6cd608372d41  /tmp/bf16_relu2_w2_bench' \
  && awk '/^MemAvailable:/ { exit ($2 < 3145728) }' /proc/meminfo \
  && timeout -k 5 90 /tmp/bf16_relu2_w2_bench
```

Clean up `/tmp/bf16_relu2_w2_bench` immediately after capturing stdout/stderr.

---

## 1. Binary Identity, Provenance & ISA Audit

### SHA-256 Checksums (verified on CPU 9)

| File | SHA-256 |
|---|---|
| `bf16_relu2_w2_bench` | `579c45309ae4937dfdb9a4503ea90bd7e4410739d276dd503c0d6cd608372d41` (matches expected) |
| `bf16_relu2_w2_spec.hpp` | `22555a0bb715bcb5656dafa6caf9db4ac85a450f23620adb6eb41c2ea4bef276` |
| `bf16_relu2_w2_gfx1151.hip` | `59d2cdb3d4573eb8d060a1016ec4b1b0338c2068570c51b1aa4d4e61c0d84dc3` |
| `bf16_relu2_w2_bench.hip` | `7f6ae6296e126b4d80b2dd40462aa03ac1ef621c38a1b498af905f1d9ea119ec` |
| `audit.log` | `ad6cd6876a38972a10151cfe5b743fb2b0cdcf84134de869b133ca5cf4636a1c` |

Provenance cross-checks:
- Extracted the embedded HIP code object directly from `bf16_relu2_w2_bench` via `llvm-objdump --offloading`: `cmp` confirmed an exact byte-for-byte match with `bf16_relu2_w2_bench-hip-amdgcn-amd-amdhsa-gfx1151.out`.
- Verified non-macro code lines of `bf16_relu2_w2_spec.hpp`, `bf16_relu2_w2_gfx1151.hip`, and `bf16_relu2_w2_bench.hip` against `bf16_relu2_w2_bench-hip-amdgcn-amd-amdhsa-gfx1151.hipi`, and confirmed compiled host constants in `bench<7552u>()` and `bench<2432u>()` match the source exactly.
- Verified dynamic dependencies (`readelf -d`): only `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`. Zero sanitizer/assert symbols, zero file I/O, zero networking, zero thread/process spawning.
- Verified zero `hipLaunchCooperativeKernel`: `nm -uC` shows only `hipLaunchKernel`, and `strings` returns zero matches for `Cooperative`.

### Independent `audit_isa.py` Run (Exit 0)

Command run (pinned via `nice -n 19 ionice -c 3 taskset -c 9`):
```bash
PATH="/usr/lib64/rocm/llvm/bin:$PATH" python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 /workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/bf16_relu2_w2/bf16_relu2_w2_bench
```

Result: **PASS** (exit 0; matches `audit.log` byte-for-byte):
- **17 kernels**, **1 gfx1151 image**, all **wave32** (`wavefront_size: 32`, `workgroup_processor_mode: 1`).
- **VGPRs:** `4` to `16` (max `16` in `build_active_neurons_kernel<4u>`; all projection kernels `6` to `13`).
- **SGPRs:** `6` to `36`.
- **LDS:** `0` across all 17 kernels.
- **Spills / Scratch / Dynamic Stack / FP64:** `0` VGPR spills, `0` SGPR spills, `private_segment_fixed_size: 0`, `uses_dynamic_stack: false`, `0` FP64 instructions, `0` `scratch_*` instructions, `0` WMMA / bpermute / bfi.
- **IEEE Float Control (`.kd` descriptors verified across all 17 kernels):** `.amdhsa_ieee_mode 1`, `.amdhsa_float_denorm_mode_32 3` (IEEE preserve denormals), `.amdhsa_float_round_mode_32 0` (round-to-nearest-even), no fast-math attributes in device or host bitcode.
- **Disassembly check across all 17 kernels:** Exact `v_fma_f32` count equals `T` (`1, 2, 3, 4`) in every dense, sparse, and BF12 projection kernel, with zero `v_mad_f32`, `v_fmac_f32`, `v_mul_f32`, `v_add_f32`, or `v_sub_f32` instructions, and exact `2*T` `v_cmp_class_f32(..., 32)` (`-0.0`) guards in every sparse and BF12 kernel.

---

## 2. Exact Peak Host + GPU Memory Allocation

`bench<7552>()` allocates, runs all 22 trials, and calls `hipFree(flush)` and `hipFree(d)` (plus destroys `std::unique_ptr<Results>`) before `bench<2432>()` begins, so the two shapes never overlap.

### `K = 7552` (Global Peak)

`Device<7552>` has zero internal padding bytes:

| Buffer | Location | Exact Bytes | MiB |
|---|---|---:|---:|
| `Device.raw` (`uint16_t[5632 * 7552]`) | GPU | 85,065,728 | 81.1250 |
| `Device.sm` (`uint8_t[5632 * 7552]`) | GPU | 42,532,864 | 40.5625 |
| `Device.nib` (`uint8_t[5632 * 7552 / 2]`) | GPU | 21,266,432 | 20.2813 |
| `Device.lut` (`uint8_t[16]`) | GPU | 16 | 0.0000 |
| `Device.ptr` (`uint32_t[7553]`) | GPU | 30,212 | 0.0288 |
| `Device.csr` (`uint32_t[3 * 7552]`) | GPU | 90,624 | 0.0864 |
| `Device.negative` (`uint32_t[5632 * 7552 / 32]`) | GPU | 5,316,608 | 5.0703 |
| `Device.force` (`uint32_t[7552 / 32]`) | GPU | 944 | 0.0009 |
| `Device.list` (`uint32_t[7552]`) | GPU | 30,208 | 0.0288 |
| `Device.count` (`uint32_t`) | GPU | 4 | 0.0000 |
| `Device.x` (`float[4 * 7552]`) | GPU | 120,832 | 0.1152 |
| `Device.y` (`float[4 * 5632]`) | GPU | 90,112 | 0.0859 |
| **`sizeof(Device<7552>)`** | **GPU** | **154,544,584** | **147.3852** |
| `flush` (`64 MiB`) | GPU | 67,108,864 | 64.0000 |
| **Total Explicit GPU (`K = 7552`)** | **GPU** | **221,653,448** | **211.3852** |
| `Results` (`cpu[22528] + gpu[22528] + list[7552] + ms[3][12]`) | Host | 210,576 | 0.2008 |
| `x` (`std::vector<float>`, max `T = 4`, `4 * 7552` floats) | Host | 120,832 | 0.1152 |
| **Total Explicit Host (Trial Phase, `K = 7552`)** | **Host** | **331,408** | **0.3161** |
| **Exact Peak Explicit Buffers (Trial Phase, `K = 7552`)** | **GPU + Host** | **221,984,856** | **211.7013** |

Cross-checks:
- Verified directly against immediate constants compiled into `bench<7552u>()` in `bf16_relu2_w2_bench`: `hipMalloc` #1 = `0x93629c8` (`154,544,584`), `device` = `0xd3629c8` (`221,653,448`), `host` = `0x50e90` (`331,408`), `total` = `0xd3b3858` (`221,984,856`).
- Phase 1 (`populate<7552>`) runs before `flush` (`64 MiB`) is allocated: `Device<7552>` (`147.39 MiB`) + temporary 128-column slab host buffers (`row`, `Packed`, `transpose`: `~4,057,620` bytes = `3.87 MiB`) = **`151.25 MiB`**. Even in the hypothetical worst case where glibc retained all `3.87 MiB` from `populate()` into Phase 2, total explicit memory would be **`215.57 MiB`** (still `34.43 MiB` below the `250 MiB` cap).
- `K = 2432` peak (verified in binary `bench<2432u>()`): `116,938,568` bytes (`111.5213 MiB`) GPU + `249,488` bytes (`0.2379 MiB`) Host = **`117,188,056` bytes (`111.7592 MiB`)**.
- Total footprint including typical ROCm/HIP/HSA/KFD runtime overhead (`~100 to 200 MiB`): `~310 to 420 MiB` (`< 0.5 GiB`), leaving `~4.1 to 4.3 GiB` MemAvailable out of `~4.6 GiB` (well above the `3.0 GiB` hard floor).

---

## 3. Correctness, Bounds, Parity, Cache Flush & Wall-Time Audit

| Check | Status | Verified Evidence |
|---|---|---|
| Kernel launch grids & blocks | PASS | Verified in both source (`bf16_relu2_w2_bench.hip`) and host disassembly (`objdump -d`): `flush_cache` `<<<131072, 128>>>` (`16,777,216` u32 = exact `64 MiB`); `build_active_neurons_kernel<1..4>` `<<<1, 32>>>` (1 wave32); all 12 W2 projection kernels `<<<44, 128>>>` (`44 * 128 = 5632 == N` exact). |
| Buffer & OOB guards | PASS | Every array index verified strictly in bounds across `K in {7552, 2432}`, `T in {1..4}`, `s in {0..1}`: `raw[N*K]`, `sm[N*K]`, `nib[N*K/2]`, `lut[16]`, `ptr[K+1]`, `csr[3*K]`, `negative[N*K/32]`, `force[K/32]`, `list[K]`, `x[4*K]`, `y[4*N]`, `flush[16777216]`. Max flat index `7551 * 5632 + 5631 = 42,532,863 < 2^31` (no uint32 overflow). Zero-active edge case (`s=1.0`, `live=0`) verified safe in both `hipMemcpy`/`memcmp` and GPU kernels (`*a.count == 0`). |
| `build_active_neurons_kernel<T>` compaction | PASS | Single wave32 stripe loop (`k = lane; k < K; k += 32`), checking `bit(col_nonfinite, k)` and `bits(x[t*K + k]) != 0` (so `-0.0f` is NOT skipped). Uses 32-bit `__ballot(mask != 0)` and `__popc(live & ((1u << lane) - 1))` with `lane in [0, 31]` (no shift UB). Compiled GFX11 assembly verified: `v_add_co_u32` uses `s0` for carry so `vcc_lo` is preserved across the store branch for `s_bcnt1_i32_b32`; lane 0 writes exact `*count = base`; `entry(k, mask) = k | (mask << 16)` fits cleanly (`k <= 7551 < 65536`, `mask <= 15`). |
| Signed-zero (`-0.0`) repair bitmap (`gap()`) | PASS | Columns are skipped only when finite (`!col_nonfinite`) and all `T` activations are exact `+0.0f` (`bits(x) == 0`). Under IEEE-754 RN, `fma(finite, +0.0f, acc)` changes `acc` iff `acc == -0.0f` and the weight sign bit is `0` (clearing `-0.0f` to `+0.0f`). `gap()` guards on `bits(acc) == 0x80000000u` (compiled to `v_cmp_class_f32(..., 32)`), reads only `negative[(k*N + r)/32]` (never weight payloads), and uses exact `(k*N + r) % 32 == r % 32` since `N = 5632 = 176 * 32`. Verified in `bf16_col_sparse_w2_kernel<4>` assembly that `first` (`s15`) is copied to `s19` per token and never clobbered across `t = 0..3`. |
| CSR lookup bounds & BF12 decode | PASS | `populate()` encodes 128-column slabs, runs full `validate(p, row)` against raw BF16 on every slab, asserts identical `lut` and `p.csr.size() == 3 * B`, and relocates `ptr[0..128]` by `+3 * base` into `d->ptr[K+1]` (`0 .. 3*K`). `decode()` checks `code != 15` (`lut[0..14]`), else binary-searches `[ptr[k], ptr[k+1])` with `mid = lo + (hi - lo) / 2` strictly inside `[0, 3*K)` and guaranteed termination. `s_load_b64` on `ptr[k..k+1]` is 4-byte DWORD aligned with even SGPR pair `s[28:29]`, valid on GFX11 SMEM. |
| `hipError` handling | PASS | Audited all 27 HIP API call sites in `bf16_relu2_w2_bench.hip`: 100% wrapped in `hip_check()` (prints `hipGetErrorString` to stderr and exits with code 1), including `hipGetLastError()` immediately after every kernel launch. |
| 64 MiB cache flush & timing honesty | PASS | `begin_cold()` launches `flush_cache` (`64 MiB` RMW = `128 MiB` traffic, `2x` Strix Halo's `32 MiB` MALL) + `hipGetLastError()` + `hipDeviceSynchronize()` + `hipEventRecord(start)` before **every** timed launch: once before `build_active_neurons_kernel<T>` (for `arm=1,2`) and again before the projection kernel (for `arm=0,1,2`). Arm order interleaves `0,1,2` and `2,1,0` across `warm=4` + `reps=12`; `ms` requires `std::isfinite(ms) && ms > 0`; `d->y` and `d->count` are `0xff`-poisoned before each arm. |
| CPU bit-exact parity gate | PASS | Every single warmup and measured repetition (`704 * 3 = 2,112` projection runs and `1,408` compaction runs) checks `count == live`, `std::memcmp` of `d->list`, and `std::memcmp(out.cpu, out.gpu, T * N * sizeof(float))` against CPU `std::fma`, aborting immediately on any single-bit mismatch. |
| Bounded wall time (`< 90 s`) | PASS | Measured 1x `(K=7552, T=4)` CPU reference loop compiled identically (`clang++ -O3 -march=x86-64`, calling glibc IFUNC `fmaf@plt`) on Zen 5 CPU 9: `0.2064 s` -> `~5 to 6 s` across all 44 trials (`K=7552` + `K=2432`). Adding `populate()` (`~1 to 2 s`), `3,520` `flush_cache` launches (`440 GiB` RMW @ `150 to 200 GB/s`: `~2.3 to 3.2 s`), `2,112` W2 projections (`~1.5 to 5 s`), and launch/sync/ROCm init (`~1 to 2 s`) yields **`~11 to 18 s`** expected wall time (`< 30 s` conservative bound, well under `90 s`). |

---

## 4. Static Red-Flag Scan Dispositions

Ran both `performance/scripts/perf_redflag_scan.py` and `integrity/scripts/ml_redflag_scan.py` on `bf16_relu2_w2_spec.hpp`, `bf16_relu2_w2_gfx1151.hip`, and `bf16_relu2_w2_bench.hip`:

- **`perf_redflag_scan.py` (23 hits: 9 HIGH, 14 CHECK):**
  - 9 HIGH (`BLOCKING_COPY` at `bench.hip:38,103,105,127,131,142,165`; `HOST_SYNC` at `bench.hip:109,115`): **Justified.** Host-side harness setup, pre-arm `0xff` poisoning, cache-flush drain before `hipEventRecord(start)`, stop-event sync after timed kernel, and D2H readback for the mandatory CPU bit-exact parity check. Zero syncs or copies inside timed windows or in `bf16_relu2_w2_gfx1151.hip`.
  - 4 CHECK (`FP64_IN_KERNEL` at `bench.hip:76,77,170,176`): **False positive.** Host-only probability/correlation loop parameters (`double s`, `double rho`); 0 FP64 instructions in device code verified by `audit_isa.py`.
  - 5 CHECK (`LOGGING_IN_PATH` at `bench.hip:15,147,152,154,158`): **Justified.** Benchmark CLI stderr/stdout reporting outside timed loops.
  - 4 CHECK (`ALLOC_IN_PATH` at `bench.hip:161,164,181,182`): **Justified.** One-time `hipMalloc`/`hipFree` per `bench<K>()` shape, outside trial/rep loops.
  - 1 CHECK (`UNROLL_OFF` at `bf16_relu2_w2_gfx1151.hip:46`, `#pragma unroll 1`): **Justified.** Bounds VGPR usage on the dynamic outer `k` loop (`<= 13` VGPRs, 0 spills, high occupancy) while the inner `t = 0..T-1` loop is fully unrolled.
- **`ml_redflag_scan.py` (2 hits: 0 HIGH, 2 CHECK):**
  - `NAN_MASK` at `bench.hip:118` (`require(std::isfinite(ms) && ms > 0, "invalid timer");`): **False positive.** Fail-fast validity assertion that aborts on invalid timer values; never masks or drops bad runs.
  - `SEED` at `spec.hpp:286` (`unsigned seed = 187;`): **Justified.** Single fixed deterministic seed shared identically across all 3 arms and the CPU reference for reproducibility.

---

## 5. Non-Blocking Observations (For Future Production Integration)

1. **Synthetic bench fixture does not stress `col_nonfinite` or `-0.0f` gap repair on GPU:** `sample()` generates exponents in `[115, 132]` and `activations()` generates non-negative values (`+0.0f` or `v*v`), so `bf16_relu2_w2_bench` exercises the fast-path `v_cmp_class_f32` branch and 3-escape CSR lookups, while non-finite columns and `-0.0f` gap repair are currently verified by the offline CPU suite (`gcc.out`/`clang.out`/`san.out`: 560 cases, 65,536 patterns, 0 mismatches). When promoting these kernels into `kernels/hip/`, add a dedicated GPU parity test covering `NaN`/`Inf` columns and `-0.0f` accumulators.
2. **Median-only output:** `bf16_relu2_w2_bench.hip:152` prints the median of 12 reps without spread/IQR/min/max; record spread if promoting measurements into a formal A/B gate.
3. **`d->list` poisoning:** `d->count` and `d->y` are poisoned with `0xff` before each arm, while `d->list` is not. Safe here because `d->count` is poisoned to `0xffffffff` and checked against `live` before every sparse/BF12 launch, and `build_active_neurons_kernel` is identical for both arms.
4. **Library hardening before engine integration:** Before integrating `bf16_relu2_w2_gfx1151.hip` into production `kernels/hip/`, add `__launch_bounds__` and row/wave guards (`if (r >= N) return;`) in case a caller passes non-multiple-of-128 `N`, and avoid relying on `x86-64` `fmaf@plt` if host reference checks are reused in CI.
