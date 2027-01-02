# LH-DEC34: Exact FP32 Rank-3 Chunkwise WY Gated DeltaNet (`flash_prefill_gdp_wy`)

## Summary

This package implements an exact FP32 Rank-3 Chunkwise WY prefill kernel (`flash_prefill_gdp_wy`) targeting `gfx1151` wave32 for Mistral 5 Flash TP=3 rank 0 geometry (`H=14`, `K=128`, `V=64`, `R=3`, `C=704`, `l2_eps=1e-6f`, `rms_eps=1e-5f`, `floor_log=-20.0f`). It covers 40 of 52 layers (76.9%) in both Stock and OBLITERATUS GGUF weights with zero weight modification and zero BF16/FP16 state truncation.

Because this run was strictly CPU-only (no `hipcc`, no SSH/SCP, no GPU execution), all CPU algebra, stability, edge-case, sanitizer, mutation, and mock-header syntax checks passed here. Actual `hipcc` compilation, ISA audit (VGPR/SGPR/LDS/spills/FP64), and on-silicon AB/BA timings remain to be executed on the build/target machine using the exact command below.

## Exact Rank-3 Chunkwise WY Derivation

For a chunk starting at token `t0 = c * B` with `B = 16` tokens (`L = R * B = 48` rank-1 micro-steps `u = 3*t + r`, `t in [0, 15]`, `r in [0, 2]`), tail slots `t >= len_c` are zero-padded with `g_t = 0`, `beta_{t,r} = 0`, `k_{t,r} = 0`, and `v_{t,r} = 0`:

1. Per-token decay factor: `d_t = exp(g_t)` where `g_t = clamp(a_h * softplus(alpha_{t,h} + bias_h), -20.0f, 0.0f)` and `a_h < 0`.
2. Let cumulative log-decay be `G_u = sum_{i=0}^{t} g_i <= 0` (identical across `r = 0, 1, 2` within token `t`).
3. Define strictly lower-triangular `A` (`48 x 48`):
   - `A[u, w] = b_u * E[tu, tw] * dot(K_u, K_w)` for `0 <= w < u < 48`, else `0`.
   - `E[tu, tw] = prod_{i=tw+1}^{tu} d_i` (algebraically equal to `exp(G_u - G_w)` for `w <= u`), with `E[t, t] = 1.0f`.
   - `D_pre[t] = prod_{i=0}^{t} d_i` (algebraically equal to `exp(G_u)`).
4. Solve unit lower-triangular `(I + A) * T = I` (`48 x 48`) using exact 5-level block-doubling inversion:
   - Level 0: 16 parallel closed-form `3 x 3` diagonal blocks (`t10 = -a10`, `t21 = -a21`, `t20 = a21 * a10 - a20`).
   - Levels 1..4: `T_{10} = -(T_{11} * (A_{10} * T_{00}))` for block sizes `3, 6, 12, 24` (9 barriers total in Stage 1 instead of 47 serial rows).
5. Form WY factors:
   - `W_u = sum_{w<=u} T[u, w] * (b_w * D_pre[w/3]) * K_w` (`[48, 128]`, stored transposed in `ChunkWork::wq_t[128][0..47]`).
   - `U_u = sum_{w<=u} T[u, w] * (b_w * V_w)` (`[48, 64]`, stored transposed in `ChunkWork::u_t[64][48]`).
   - `Q_s[t] = (inv_sqrt_k * D_pre[t]) * q_t` (`[16, 128]`, stored transposed in `ChunkWork::wq_t[128][48..63]`).
   - `M_qk[u, t] = (inv_sqrt_k * E[t, u/3]) * dot(K_u, q_t)` for `u <= 3*t + 2`, else `0` (`[48, 16]`).
   - `K_dec[u] = E[15, u/3] * K_u` (`[48, 128]`).
   - `d_chunk = D_pre[15]`.
6. By induction on `u = 0..47`, `(I + A) * Delta = diag(b) * V - diag(b * D_pre) * (K @ S_0^T)`, so:
   - `Delta = U - W @ S_0^T` (`[64, 48]` in LDS)
   - `core_t = S_0 @ Q_s[t]^T + Delta @ M_qk[:, t]` (`[64, 16]`)
   - `out_t = rmsnorm(core_t * gate_t) * norm_h`
   - `S_next = d_chunk * S_0 + Delta @ K_dec` (`[64, 128]`)

## Numerical Stability Proof

1. **Zero overflow at `g_t = -20.0f`:** Every factor `d_t = exp(g_t)` lies in `[exp(-20), 1]`. Both `E[tu, tw] = prod_{i=tw+1}^{tu} d_i` and `D_pre[t] = prod_{i=0}^{t} d_i` stay in `[0, 1]` and underflow smoothly to `0.0f` rather than dividing `exp(G_u) / exp(G_w)` (`0/0 = NaN`).
2. **Avoiding mantissa loss near `G ~ -320`:** When 14 tokens have `g = -20.0f` (`G_13 = -280.0f`), token 14 has `g = 0.0f`, and token 15 has `g = -1e-4f`, subtracting `G_15 - G_14` suffers rounding against FP32 ULP `3.05e-5` at magnitude `280`. Computing `E[tu, tw]` directly by multiplying `d_tok[i]` preserves full 24-bit precision on `E[15, 14] = d_tok[15]` and cuts Stage 1 `expf` calls from 136 down to 16 per chunk (8.5x fewer SFU ops).
3. **Unconditional bound on `T = (I + A)^{-1}`:** Because `||K_m||_2 <= 1` (`l2_eps = 1e-6f`), `b_m in [0, 1]`, and `d_m in (0, 1]`, each rank-1 operator `I - b_m K_m K_m^T` has eigenvalues in `[0, 1]` and spectral norm `<= 1`. Submultiplicativity plus Cauchy-Schwarz bounds every entry `|T[i, j]| <= 1.0` for all `i, j`. Verified empirically across random, collinear, alternating-sign, rotating-2D, and greedy adversarial unit keys (`max|T| = 1.000000`, block-doubling residual `|(I+A)T - I|_inf = 8.702e-08`).
4. **Subnormal state preservation:** When `g_t = 0.0f` (`d_t = 1.0f`) and `beta = 0.0f`, `A = 0`, `T = I`, `W = 0`, `U = 0`, `Delta = 0`, and `S_next = 1.0f * S_0 + 0.0f = S_0` bit-exactly, including `FLT_TRUE_MIN` (`denorm_min`). Verified bit-exact on mode 4 (all heads) and mode 2 (head 3).

## Structural GPU Design (`gfx1151`, wave32)

- **Arm A (Strong Baseline):** `arm_a_prepare_kernel` (`grid=(M, H)`, 128 threads/CTA, 4 waves) + `arm_a_seq_kernel` (`grid=(H)`, 512 threads/CTA, 16 waves, 4 V-rows/wave, register-blocked `SeqTile` matching `gdp_m4_gfx1151.hip`, 16-token mini-batched RMSNorm in 4 KiB LDS).
- **Arm B (Chunkwise WY):**
  - **Super-chunking (`SUPER_CHUNKS = 8`, 128 tokens):** Caps `ChunkWork` at `8 * 14 * 76,816 B = 8.20 MiB` regardless of `M` (2.6x smaller than Arm A's `21.11 MiB` `Row` cache at `M=512`, and O(1) memory at 400K prefill). `8.20 MiB` fits almost 4x inside the 32 MiB Infinity Cache (MALL).
  - **Stage 1 (`wy_stage1_kernel`):** `grid=(nc, H)` (up to 112 CTAs across 40 CUs), 256 threads/CTA (8 waves), `28,356 B` LDS (`27.69 KiB <= 32 KiB`), fuses `conv1d + silu + l2norm + E/D_pre + M_qk + A + block-inv T + W_T + U_T + K_dec` with zero intermediate `Row` buffer.
  - **Stage 2 (`wy_stage2_kernel`):** `grid=(H, V/V_TILE) = (14, 8) = 112 CTAs` across 40 CUs (2.8 CTAs/CU vs 14/40 active CUs in Arm A), 128 threads/CTA (4 waves), `9,604 B` LDS (`9.38 KiB <= 32 KiB`). Streams `S[V_TILE, 128]` in VGPRs across up to 8 chunks, coalesces global loads on `wq_t` and `k_dec`, and keeps `Delta_lds` in LDS with zero cross-lane shuffles (`0` `ds_bpermute` instructions in Stage 2).
  - **Stage 3 (`wy_rmsnorm_kernel`):** `grid=((M*H + 7)/8)`, 128 threads/CTA, in-place exact `wave_dot<16>` RMSNorm over `[M, H, V]` with finite checks.
- **Note on Roofline & Traffic:** This report makes no measured DRAM bandwidth or GPU tok/s claims because no GPU run occurred. At `H=14, M=512`, `raw` is `19.25 MiB`, and `plan_bench_budget` reports `host = 26.41 MiB`, `dev = 119.73 MiB`, `total = 146.14 MiB` (`< 240 MiB` limit with `64 MiB` cache flush buffer).

## Harness Hygiene Checklist (Stage 4)

- Whole-run `< 240 MiB` (`251,658,240 B`) preflight check (`plan_bench_budget`) with overflow-checked arithmetic runs BEFORE the first host or device allocation; `H=40, M=512` is rejected pre-alloc.
- All persistent buffers live inside an inner lambda scope; `MemTracker::current == 0` and `TeardownStatus` (`hipFree`, `hipEventDestroy`, `hipStreamDestroy`) are verified after scope exit even on failure paths.
- Six pairwise-distinct quiet-NaN poison words (`0x7fc15501u`, `0x7fc23302u`, `0x7fc36603u`, `0x7fc47704u`, `0x7fc58805u`, `0x7fc69906u`) applied asynchronously via GPU `poison_u32_kernel` (no stack-local pageable `hipMemcpyAsync` UAF risk). `nonfinite == 0` and `poison_hits == 0` enforced on `out`, `s`, and `hist`.
- `hipMemsetAsync(d_err, 0, ...)` hoisted once per shape before warmup; never cleared inside timed reps. Clean fixtures are re-uploaded after the 12/12 fail-closed error tests (`alpha` NaN/+Inf/-Inf, `a` 0/-0/+0.25, `raw`/`state`/`beta`/`gate`/`norm`/`hist` NaN).
- Strict whole-token `parse_u32_strict` CLI parser (`--h`, `--m`, `--reps`, `--warmup`, `--flush-mb`, `--skip-error-tests`).
- `#pragma clang fp contract(off)` guards exact arithmetic in `flash_prefill_gdp_spec.hpp` and `flash_prefill_gdp_gfx1151.hip`.
- Honest reporting labels Arm A recurrence-only as `arm_a_seq_warm_us` separately from the cold-MALL interleaved AB/BA pair (`arm_a_e2e_us` vs `arm_b_wy_us`).

## Build Command (For Build Machine Only, Not Run Here)

```bash
hipcc -std=c++20 -O3 --offload-arch=gfx1151 -ffp-contract=off \
  -Wall -Wextra -Werror \
  work/flash-prefill-gdp-wy/flash_prefill_gdp_bench.hip \
  -o work/flash-prefill-gdp-wy/flash_prefill_gdp_bench
```

Then run the ISA audit (confirm wave32, 0 spills, 0 scratch, 0 FP64) before any cluster run:

```bash
python3 kernels/tests/audit_isa.py gfx1151 work/flash-prefill-gdp-wy/flash_prefill_gdp_bench
```

## Verification Results (CPU 13 Only)

### 1. Unit, Oracle, Parity, Stability, Error, Budget, Poison & CLI Suite

All 3 builds ran `taskset -c 13` with `-std=c++20 -Wall -Wextra -Werror -ffp-contract=off` and passed `264/264` checks:
- **GCC `-O2`:** PASS (`264` checks)
- **Clang `-O1` ASan+UBSan+LSan:** PASS (`264` checks, 0 leaks/UB)
- **Clang `-O2` ASan+UBSan+LSan:** PASS (`264` checks, 0 leaks/UB)

Key observed numbers (printed by `test_flash_prefill_gdp.cpp`):
- Oracle parity vs `gdp_m4_spec.hpp` `evaluate()` / `commit_state()` (modes 0, 1, 2): Arm A CPU bit-exact (`0.0`), Arm B CPU `<= 1e-5` on `out` and `s`, bit-exact on `hist` and mode 2 head 3 subnormal state.
- `invert_unit_lower_48` residual: `8.702e-08`, `max|T| = 1.000000`.
- Parity matrix (`H=14`, `M in {1, 16, 17, 31, 64, 128, 256, 512}`, all 7 modes `0..6` = 56 cases):
  - Modes 0, 1, 3 (`g=-20`), 4 (`g=0, beta=0` subnormal), 5 (adversarial collinear keys), 6 (`14x -20, 0, -1e-4` jump): **`max_out_strict = 3.099e-06`** (tol `1e-5`), **`max_s = 1.296e-06`** (tol `1e-5`), `hist` bit-exact (`0.0`), `nonfinite = 0`.
  - Mode 2 (`gate[1] = 1000.0f`, `raw[2] = 1e15f`): **`max_out_mode2 = 5.907e-05`** (tol `1e-4`), **`max_s <= 1.296e-06`** (tol `1e-5`), head 3 subnormal state bit-exact. Independent FP64 check on the worst element (`M=128, mode=2, t=0, h=0, v=1`): `rms_inv = 301.27`, `gate = 1000`, `|core_seq - f64| = 6.012e-11`, `|core_wy - f64| = 2.536e-10`. Even sequential FP32 differs from FP64 by `1.132e-05` at that element due to `1.88e5x` scaling of near-zero `core[1] = -2.853e-06`.
- Budget planner (`H=14, M=512, flush=64 MiB`): `host = 26.41 MiB`, `dev = 119.73 MiB`, `total = 146.14 MiB` (`< 240 MiB`), `ArmB_work = 8.20 MiB` vs `ArmA_rows = 21.11 MiB`.

### 2. Mutation Tests (in `/tmp` copy only)

- Mutation 1 (`wy_sub(U[u][v], ws)` -> `wy_add(U[u][v], ws)`): **KILLED**
- Mutation 2 (`E[tu - 1][tw] * d_tok[tu]` -> `1.0f`): **KILLED**

### 3. Mock-Header Host Syntax Check (NOT `hipcc`)

Passing `flash_prefill_gdp_gfx1151.hip` and `flash_prefill_gdp_bench.hip` (with `<<<...>>>` stripped and a mock `<hip/hip_runtime.h>` in `/tmp`) through `clang++ -std=c++20 -O2 -Wall -Wextra -Werror -Wno-unknown-pragmas -Wno-unused-parameter -Wno-unused-variable -ffp-contract=off -fsyntax-only` caught one real `-Werror,-Wformat` mismatch (`flush_bytes / 1048576ULL` with `%zu` at `flash_prefill_gdp_bench.hip:528`), which was fixed to `flush_bytes / size_t(1048576)`. Re-run passed with 0 errors and 0 warnings.

## Red-Flag & Litter Scans

1. **`perf_redflag_scan.py --files ...`:** 116 hits (9 HIGH, 107 CHECK)
   - `HOST_SYNC` (9 HIGH, `bench.hip`): Justified. All 9 are `hipStreamSynchronize` / `hipEventSynchronize` outside timed `ev_start..ev_stop` regions (parity verification, pre-event cache flush completion, and event measurement). Zero syncs exist in `flash_prefill_gdp_gfx1151.hip`.
   - `ALLOC_IN_PATH` (2 CHECK, `bench.hip`): Justified. Setup/teardown in `DevBuf::alloc` and `~DevBuf` once per shape outside timed loops.
   - `FP64_IN_KERNEL` (22 CHECK, `bench.hip`): False positive. All 22 are host-only `median_of` / FLOP accounting helpers; zero `double` or untyped float literals exist in `flash_prefill_gdp_gfx1151.hip` or the device region of `flash_prefill_gdp_spec.hpp` (verified via dedicated regex scan).
   - `LOGGING_IN_PATH` (27 CHECK `bench.hip`, 12 CHECK `test_*.cpp`): Justified. Host CLI/parity reporting outside kernel timed regions.
   - `ATOMIC_OR_VOLATILE` (15 CHECK, `gfx1151.hip`): Justified. Error-path-only `atomicOr` (`local_err != ERR_NONE`), zero atomic traffic on valid inputs.
   - `BARRIER_ADDED` (22 CHECK, `gfx1151.hip`): Justified. Uniform CTA `__syncthreads()` protecting LDS phases in Stage 1, Stage 2, and Arm A.
   - `KERNEL_CHECKS` (5 CHECK, `gfx1151.hip`): Justified. One `__builtin_trap()` launch-shape invariant check per kernel entry (matching `gdp_m4_gfx1151.hip`).
   - `UNROLL_OFF` (2 CHECK, `gfx1151.hip`): Justified. Both are in Arm A (`arm_a_seq_kernel`), matching `gdp_m4_gfx1151.hip` to prevent code bloat. Zero in Arm B.
2. **`ml_redflag_scan.py --files ...`:** 33 hits (0 HIGH, 33 CHECK)
   - `NAN_MASK` (18 CHECK `gfx1151.hip`, 9 CHECK `spec.hpp`, 1 CHECK `test_*.cpp`): Justified. Fail-closed finiteness validation (flags `ERR_NONFINITE` or throws `std::domain_error`; never masks/drops NaNs silently) and poison-word NaN test check.
   - `PLACEHOLDER` (1 CHECK, `gfx1151.hip:398`): False positive. Comment text `"temporarily holds raw normalized K"`.
   - `SEED` (2 CHECK `spec.hpp`, 2 CHECK `test_*.cpp`): Justified. Deterministic LCG fixture seeds (`7001u`, `10007u + ...`, `99991u`), reported consistently across all runs.
3. **`find_litter.py`:** `Total candidates: 0`.
4. **PII / `/home/` / em-dash / FP64 literal grep:** 0 hits across `spec.hpp`, `gfx1151.hip`, and `bench.hip`.

## Not Verified (Out of Scope / Containment)

- `hipcc` compilation targeting `gfx1151`.
- AMDGPU ISA audit (VGPR/SGPR counts, LDS allocation, 0 spills, 0 scratch, 0 FP64, `v_dual_fmac_f32` pairing).
- On-silicon GPU parity and AB/BA timing measurements at `M = 64, 128, 256, 512`.

## SHA-256 Digests

```text
aa851b4a04c8962171754277af1ea12c6cfc13a5fbe9d2ad50252bb6f03ad058  work/flash-prefill-gdp-wy/flash_prefill_gdp_spec.hpp
9de5da88c82bbaf5bbd144e3dafa7d86b26b355905dd16885deb3c717b19e5b1  work/flash-prefill-gdp-wy/flash_prefill_gdp_gfx1151.hip
a13c14dcd857ba0ef9ecc05c4a5b6c50705355a7c5755a5a5cdce934e10c5893  work/flash-prefill-gdp-wy/flash_prefill_gdp_bench.hip
62abf163c8b0a694f4b4f81c8ebf863af29fe282c851066b19a8c8527a8a5afc  work/flash-prefill-gdp-wy/test_flash_prefill_gdp.cpp
```
