# Independent Stage 2/3/4 Pre-Deploy Review: `flash_combined_layer_bench` (`LD-DEC11`)

[Local workflow details omitted.]
**Target:** `flash_combined_layer_bench` (`LD-DEC11`), Combined Mistral 5 Flash Full-Layer `gfx1151` GPU Benchmark
**Target Node:** `framework-3` (`MemAvailable ~4.6 GiB`, live `halomesh-worker.service`, explicit GPU+host budget `234.66 MiB < 256 MiB`)
**Audit Depth:** Standard + Pre-Deploy Stage 2/3/4 (binary provenance, ISA/descriptor verification, symbol/string hygiene, memory/bounds audit, pipeline timing honesty, parity gate audit, CPU host test execution, and static red-flag scans)

## Verdict

**`BLOCK`**

Do **not** push or run the pinned binary (`19a006a1066663a9794df6d5acde0f7659c8223a56118fe6dc590fb81b763106`) on `framework-3`. While the binary's provenance, `gfx1151` wave32 ISA, `.kd` IEEE/denorm descriptors, binary hygiene, and memory budget (`234.66 MiB`) all pass cleanly, the audit caught **three blocking defects** (1 Critical guaranteed runtime parity failure, 2 High benchmark-honesty and parity-gate defects):

1. **Critical (`capture_arm` vs `v3_bridge_kernel`):** `v3_bridge_kernel` writes only `glists[0 .. cnt - 1]`, `d.bridge_glists` is never zeroed, and `capture_arm` compares all `24,000` bytes against zero-padded host reference `st.w2.glists`. Reproduced on CPU: even with zero-initialized GPU memory, the benchmark is guaranteed to fail parity on the second config (`s=0.90`, `1,200` tail byte diffs) and exit 1; with dirty GPU pages from `hipMalloc`, it fails immediately on the first config (`s=0.85`, `20,400` tail byte diffs).
2. **High (`launch_layer_body` Arm A baseline handicap):** Arm A executes `w1_launch_bitmask_build` inside its timed window even though Arm A runs dense MXFP4 W2 (`relu2_launch_w2_v3_dense`), which never consumes `active_mask` or `force_mask`. That injects dead work into the baseline and inflates the reported Arm B speedup.
3. **High (`run_parity_config` unpoisoned output buffers):** Arm B runs immediately after Arm A into the exact same GPU output buffers (`proj`, `latent`, `shared_in`, `dsa_q`, `mid`, `active_mask`, `force_mask`, `slot_out`, `shared_out`, `gdp_out`, `layer_out`) with zero poisoning or clearing between arms. Any silent partial-write or no-op defect in Arm B is masked by Arm A's golden outputs still sitting in VRAM.

Per Stage 4 (Fix-Invalidates-Review), all three blocking findings must be fixed, cross-compiled on the dev host with `hipcc`, re-audited with `audit_isa.py`, and independently re-reviewed before any push to `framework-3`.

---

## What this benchmark does

`flash_combined_layer_bench` chains the verified Mistral 5 Flash `gfx1151` micro-kernels into two full-layer benchmarks (DSA attention + MoE FFN, and GDP recurrence + MoE FFN) at `M in {1, 4}`, `U_dsa in {2048, 8192}`, and `s in {0.85, 0.90, 0.95}`, using a shared `U=10` routed expert union (`top_k=10`) and a single shared Q/O weight slot (`[5632, 5632]`) so peak explicit GPU + host memory stays at `234.66 MiB < 256 MiB`. Before timing each configuration in AB/BA interleaved cold-MALL order (`64 MiB` flush + sync before every timed launch), it runs an A32 M1==M4 Split-K probe and a per-config GPU parity check against canonical CPU references.

---

## Blocking Findings

### 1. [CRITICAL] Guaranteed runtime parity failure from unwritten tail in `d.bridge_glists` (Level 4: Reproduced)

- **Locations:**
  - `flash_combined_layer_gfx1151.hip:256-264` (`v3_bridge_kernel`)
  - `flash_combined_layer_bench.hip:336` (`DeviceBuffers::alloc_all`)
  - `flash_combined_layer_bench.hip:997-1010` (`capture_arm`)
  - `flash_combined_layer_spec.hpp:585` (`w2_v3_reference_config`)
- **Failure scenario:**
  1. In `v3_bridge_kernel`, thread `tid < 32` compacts active group indices into `list[0 .. cnt - 1]` and writes `counts[z * 32 + tid] = cnt`. It does not zero `list[cnt .. G - 1]` (where `G = 75`).
  2. `DeviceBuffers::alloc_all()` allocates `d.bridge_glists` (`10 * 32 * 75 = 24,000` bytes) via `hipMalloc` and never calls `hipMemset` on it anywhere in `flash_combined_layer_bench.hip`.
  3. `w2_v3_reference_config()` zero-initializes the entire `24,000`-byte `o.glists` vector (`o.glists.assign(size_t(U) * 32u * G, 0u)`).
  4. `capture_arm()` reads all `24,000` bytes (`out.bridge_glists = read_dev(d.bridge_glists, bg, "bridge_glists")`) and runs full-buffer `vec_diff(out.bridge_glists, bg_ref)`. By contrast, `capture_arm()` at lines 1025-1036 checks `d.shared_list` only over `[0 .. out.shared_count - 1]`.
  5. When `main()` runs `s=0.85` followed by `s=0.90` on `DSA M=4 U=2048`, active neurons per expert drop from `360` to `240`, so `cnt` shrinks for every lane `j`, leaving stale non-zero group indices from `s=0.85` in `d.bridge_glists[cnt_90 .. cnt_85 - 1]`.
- **Reproduced evidence (CPU simulation of `v3_bridge_kernel` write pattern + `capture_arm` `vec_diff` against `make_w1_expert` / `w2_v3_reference_config`):**
  ```text
  REPRO_CASE1_ZERO_INIT: s=0.85 diffs=0, s=0.90 diffs=1200 (out of 24000 bytes)
  REPRO_CASE2_DIRTY_INIT: s=0.85 diffs=20400 (out of 24000 bytes)
  ```
  On `framework-3`, the binary will abort with `PARITY arm=B ... bridge=1200 ... verdict=FAIL` -> `BENCH_FAIL parity mismatch` (exit 1) on the second config even if `hipMalloc` happens to return zero pages, or immediately on the first config (`bridge=20400`) if KFD/TTM hands back reused dirty pages.
- **Suggested fix:**
  In `capture_arm()` (`flash_combined_layer_bench.hip:997-1010`), validate every `out.bridge_counts[z * 32 + j] <= G` and compare `bridge_glists` only over the active prefix `[0 .. cnt - 1]` for each `(z, j)` pair:
  ```cpp
  uint32_t gl_diff = 0u;
  constexpr size_t G = relu2w2::kFlashRankBlocks[0];
  for (size_t z = 0u; z < fc::kExpertUnion; ++z) {
      for (size_t j = 0u; j < 32u; ++j) {
          const uint16_t cnt = out.bridge_counts[z * 32u + j];
          const uint16_t ref_cnt = bc_ref[z * 32u + j];
          if (cnt != ref_cnt || cnt > G) {
              gl_diff = 0xFFFFFFFFu;
              break;
          }
          const size_t base = (z * 32u + j) * G;
          for (size_t i = 0u; i < cnt; ++i)
              if (out.bridge_glists[base + i] != bg_ref[base + i]) ++gl_diff;
      }
      if (gl_diff == 0xFFFFFFFFu) break;
  }
  df.bridge = vec_diff(out.bridge_masks, bm_ref) +
              vec_diff(out.bridge_counts, bc_ref) + gl_diff;
  ```
  Combine this with poisoning `d.bridge_glists` before parity capture (Blocking #3) so any bug failing to write `[0 .. cnt - 1]` is caught without adding any zeroing overhead inside the timed `v3_bridge_kernel`.

### 2. [HIGH] Dead work inside timed Baseline (Arm A): `w1_launch_bitmask_build` runs even though Arm A uses dense W2 (Level 3: Traced)

- **Locations:**
  - `flash_combined_layer_bench.hip:732-745` (`launch_layer_body`, Stage 4)
  - `flash_combined_layer_bench.hip:756-760` (`launch_layer_body`, Stage 6)
  - `flash_combined_layer_bench.hip:978-988` (`capture_arm`), `flash_combined_layer_bench.hip:1049-1050` (`ab_direct_diff`)
- **Failure scenario:**
  In `launch_layer_body()`, Arm A (baseline) launches `w1fused::w1_launch_unfused(...)` **and then immediately launches `w1fused::w1_launch_bitmask_build(...)`** inside the timed `[start, stop]` event window (`mark(3)` to `mark(4)`). Stage 5 is skipped for Arm A, and Stage 6 launches dense `relu2_launch_w2_v3_dense(...)`, which takes no `active_mask` or `force_mask` argument. Neither Stage 7 (dense shared BF16 W2) nor Stage 8 (`residual_add_kernel`) reads `active_mask` or `force_mask` either.
  As a result, Arm A pays both dense W2 and an unused standalone bitmask-builder launch (10 waves across 3 blocks reading up to `40 * 2400 * 4 = 384 KiB` of `d.mid` sequentially over 75 groups). Stage 7 (Shared BF16 W2) handles this correctly by running `launch_build_active_t` only in Arm B; Stage 4 does the opposite and artificially handicaps Arm A, inflating `A_ms` and `speedup = A_ms / B_ms`.
- **Suggested fix:**
  Remove `w1fused::w1_launch_bitmask_build(...)` from Arm A in `launch_layer_body()` (`flash_combined_layer_bench.hip:738-741`), guard the `d.active_mask` / `d.force_mask` readback in `capture_arm()` (`lines 978-988`) with `if (arm == kCombined)`, and drop `a.active`/`a.force` from `ab_direct_diff()` (`lines 1049-1050`). Update header comments and `REPORT.md` accordingly.

### 3. [HIGH] Parity gate loophole: Arm B runs into unpoisoned buffers holding Arm A's golden outputs (Level 3: Traced)

- **Locations:**
  - `flash_combined_layer_bench.hip:618-630` (`setup_arm`)
  - `flash_combined_layer_bench.hip:1059-1071` (`run_parity_config`)
  - `flash_combined_layer_bench.hip:1109-1163` (`run_a32_probe`)
- **Failure scenario:**
  `run_parity_config()` runs Arm A first, populating `d.proj`, `d.latent`, `d.shared_in`, `d.dsa_q`, `d.mid`, `d.active_mask`, `d.force_mask`, `d.slot_out`, `d.shared_out`, `d.gdp_out` (and `d.dsa_out`/`d.dsa_merged` for `M=1`), and `d.layer_out` with exact golden values. Immediately afterward, `setup_arm(..., kCombined, ...)` updates only `d.qo_slot`, `d.errs`, and `d.gdp_state`/`d.gdp_hist`, leaving all output and intermediate buffers untouched. If any Arm B kernel silently drops writes (partial grid, early exit, dropped mask/slot store), `capture_arm()` reads back Arm A's stale golden values and reports `0` diffs (`PASS`). Similarly, `run_a32_probe()` reuses `d.dsa_split`, `d.dsa_counts`, `d.dsa_ranks`, `d.dsa_merged`, and `d.dsa_out` across `dense=false` and `dense=true` without poisoning.
- **Suggested fix:**
  Add a `poison_parity_outputs(DeviceBuffers& d)` helper (`hipMemset` with `0xFF`, which is NaN for `float` and out-of-range for integer counts/indices) and call it in `run_parity_config()` immediately before Arm A and immediately before Arm B, and in `run_a32_probe()` before each `dense` case. Keep it strictly outside `timed_arm()` and `breakdown_arm()`.

---

## Should Fix (Medium / Low)

1. **Medium (`flash_combined_layer_bench.hip:1346-1370`, `1214-1236`): No timing spread reported alongside medians.**
   `run_config()` computes `median_of(a_ms)` and `median_of(b_ms)` and discards min/max/IQR/p95; `breakdown_arm()` also records only 1 single pass per arm. On a shared node (`framework-3` running `halomesh-worker.service`), printing `A_min`/`A_max` (or IQR/p95) in `RESULT` makes contention spikes visible instead of hiding them behind a bare median.
2. **Low (`flash_combined_layer_gfx1151.hip:33-142, 267-286`): Missing defensive zero-divisor and null-pointer guards in newly written glue/fill kernels.**
   `v3_bridge_kernel` has thorough pointer/alignment/dimension/wave32 checks, whereas `qo_raw_fill_kernel`, `qo_packed_sm_fill_kernel`, `qo_packed_nib_fill_kernel`, `shared_w2_fill_kernel`, `prep_kernel`, and `residual_add_kernel` do not guard against `K == 0`, `k_pad == 0`, `N == 0`, `mixer_mod == 0` (integer divide-by-zero), `T > kMaxWindowTokens`, or null pointers (`q_out` is checked in `prep_kernel`, other pointers are not). All current call sites in `flash_combined_layer_bench.hip` pass valid non-zero compile-time constants, so this cannot fire in the current binary, but adding early-return guards is cheap and prevents UB on reuse.
3. **Low (`flash_combined_layer_bench.hip:78-84, 285`): `std::exit(1)` on error bypasses `~DeviceBuffers()` RAII destructor.**
   Normal exit cleanly runs `~DeviceBuffers()` (`hipFree` on all 43 owned pointers) and destroys `ev_start`/`ev_stop`. Fatal error exits (`HIP(...)`, `bench_fail(...)`) call `std::exit(1)`, skipping stack destructors and relying on Linux/KFD process teardown. Throwing an exception caught in `main()` ensures RAII cleanup runs on all paths.

---

## Verification Checklist Evidence

### 1. Provenance, Start/End SHA-256, ISA & `.kd` Descriptors: **PASS**

All four pinned artifacts under `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_combined_layer/` were read-only verified at review start and review end with zero drift:

| File | Mode | Size (B) | Start SHA-256 | End SHA-256 | Match |
|---|---:|---:|---|---|---|
| `flash_combined_layer_bench` | `0555` | `595328` | `19a006a1066663a9794df6d5acde0f7659c8223a56118fe6dc590fb81b763106` | `19a006a1066663a9794df6d5acde0f7659c8223a56118fe6dc590fb81b763106` | Exact |
| `flash_combined_layer_spec.hpp` | `0644` | `36436` | `4eef1d0f9335c0399542485ee6c9d93a457b4478ae202a60314f11bac230bbbe` | `4eef1d0f9335c0399542485ee6c9d93a457b4478ae202a60314f11bac230bbbe` | Exact |
| `flash_combined_layer_gfx1151.hip` | `0644` | `25629` | `015d791859206675f81cba33341cc23acaf3015c77f42e75f0be225bf47fe8a0` | `015d791859206675f81cba33341cc23acaf3015c77f42e75f0be225bf47fe8a0` | Exact |
| `flash_combined_layer_bench.hip` | `0644` | `65412` | `b06c35f410e8fd270752ee992df9de18634148dbf7907737ca9e299fbf28baef` | `b06c35f410e8fd270752ee992df9de18634148dbf7907737ca9e299fbf28baef` | Exact |

- **ISA audit reproduced** (`PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" python3 .../audit_isa.py -v gfx1151 .../flash_combined_layer_bench`):
  `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 44, 'images': 1, 'wmma': 0, 'bpermute': 415, 'bfi': 28}`.
- **Unbundled `gfx1151` code object (`.hip_fatbin` copied to `/tmp`, deleted on exit):**
  - Target bundle: single device target `hipv4-amdgcn-amd-amdhsa--gfx1151`.
  - All `44` unique `.kd` kernel descriptors (`88` total entries across `.dynsym` + `.symtab`) parsed directly from ELF `.rodata`: **0 mismatches**; every kernel has `float_denorm_mode_32 = 3` (IEEE, no FTZ), `float_denorm_mode_16_64 = 3`, `enable_ieee_mode = 1`, `enable_dx10_clamp = 1`, `float_round_mode_32 = 0` (RN), `wavefront_size32 = 1`, `private_segment_fixed_size = 0`, `uses_dynamic_stack = 0`.
  - `.text` disassembly checks: `0` `s_setreg` instructions (FP mode never altered at runtime), `0` FP64 instructions, full IEEE correctly-rounded FP32 divide (`v_div_scale_f32` + `v_rcp_f32` + `v_div_fmas_f32` + `v_div_fixup_f32`) and `v_sqrt_f32` confirmed in all DSA/GDP/W1 division and sqrt paths.
  - Compiler `.comment`: `clang version 22.0.0.rocm`, `Linker: LLD 22.0.0`.

### 2. Binary Hygiene & Security: **PASS**

- **`ldd` / `readelf -d`:** Only 5 direct `NEEDED` libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`); zero `RPATH` / `RUNPATH`.
- **`nm -uC`:** Minimal libc/libm/libstdc++/HIP runtime imports only. Zero `system`, `popen`, `exec*`, `fork`, `socket`, `connect`, `bind`, `listen`, `dlopen`, `fopen`/`open`/`write`/`unlink`/`chmod`, `hipLaunchCooperativeKernel`, or `hipDeviceReset`.
- **`strings -a` & `.debug_info`:** Zero `/home/`, zero usernames, zero private IPs, zero hostnames, zero URLs, zero secrets or PII. `file` reports `with debug_info, not stripped` solely because Fedora's static glibc `atexit.c` startup object carries minimal DWARF pointing to `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`; no user source paths exist in `.debug_*` or `.strtab`.
- **Privacy scanner:** `ops/check_privacy.py --files ...` across all 4 source/test files + `REPORT.md` exited 0 with zero hits.

### 3. Memory Budget & Live `framework-3` Safety: **PASS (with 2 Low notes above)**

- **Exact GPU allocations (`DeviceBuffers::alloc_all()`):** `212,504,020 B` (`202.660 MiB`, `4,100 B` below `kGpuBytes = 212,508,120 B = 202.663 MiB`), including the `64 MiB` MALL flush buffer. `alloc_all()` enforces `allocated <= kGpuBytes` at runtime.
- **Exact Host peak accounting:** Computed across all live host containers at worst-case peak (`DSA M=4 U=8192 s=0.95` parity capture: `kv_host 8.13 MiB`, `gp 2.15 MiB`, 3 live `StageRef`s `3.00 MiB`, `DsaRef 3.21 MiB`, `da_data+db_data 2.42 MiB`, `capture_arm` readback temps `2.89 MiB`, `meta+hid 0.19 MiB`) = **`21.99 MiB`** (`<= 32.00 MiB` host bound). Peak during GDP M=1 build with all 6 `StageRef`s live + `make_w2_v3_expert` temp = `19.42 MiB`.
- **Total explicit GPU + host bound:** `246,062,552 B` = `234.66 MiB < 240 MiB < 256 MiB`, leaving `> 4.3 GiB` headroom on `framework-3`.
- **CLI bounds:** `--reps` (`1..1000`), `--warmup` (`0..1000`), `--flush-mb` (`1..64`); invalid, out-of-range, missing-value, or unknown flags exit 2 before touching HIP.
- **Device & trap safety:** `main()` enforces `gfx1151`, `warpSize == 32`, `maxThreadsPerBlock >= 1024`. All 7 kernels containing `__builtin_trap()` (`s_trap 2`) (`dsa_legacy` x2, `dsa_m4_splitk` x3, `gdp` x2) were verified at every launch site to receive exact matching `gridDim`/`blockDim`. Max LDS across all 44 kernels is `39,240 B` (`dsa_legacy::dsa_m1_kernel`), well under `gfx1151`'s `65,536 B` per-workgroup limit.
- **`v3_bridge_kernel` barrier/math audit:** `kMaxBlocks = 256 == kBuildThreads`, so `if (tid < G)` covers all groups; `v3_shfl_xor_u32` executes uniformly across all 32 lanes outside `if (g < G)` within disjoint 8-lane sub-groups; all 3 `__syncthreads()` are reached uniformly by every thread after early-error returns; skipping 4-neuron chunks with `((active >> j0) & 0xFu) == 0u` is lossless because `w1_relu2_fused_kernel` guarantees every non-`+0.0f` `mid` value sets a bit in `w1_active | w1_force` under `denorm_f32=3`.

### 4. Combined Pipeline Honesty & Parity: **FAIL (Blocking #1, #2, #3)**

- **What passed:**
  - `v3_bridge_kernel` (including `safe_min_exp` underflow/nonfinite escalation) and `w2v2::launch_build_active_t` are both inside the timed Combined (Arm B) event window (`launch_layer_body`, `mark(4)..mark(5)` and `mark(6)..mark(7)`).
  - `flush_and_sync()` (`64 MiB` read+write MALL flush + `hipDeviceSynchronize()`) runs before every timed launch and breakdown pass.
  - Genuine AB/BA alternation (`a_first = ((r & 1u) == 0u)`) across `args.reps` iterations, after `args.warmup` cold-flushed AB/BA warmups.
  - Explicit scope disclosures in `REPORT.md` and stdout (`U=10` shared route, `[5632, 5632]` Q/O slot, rank-0 `14`-head GDP, `M=1` legacy DSA/GDP, `M=1 U=8192` skipped for `K=2048` limit, and `[40-layer single-rank layer sum; excludes RDMA collectives & LM head]`).
  - All 16 error words checked in parity, timed runs, breakdown, and A32 probe.
- **What failed:** Blocking #1 (`bridge_glists` tail diff guarantees runtime failure), Blocking #2 (dead `w1_launch_bitmask_build` inside Arm A timed window), Blocking #3 (unpoisoned shared output buffers between Arm A and Arm B in `run_parity_config`).

### 5. CPU Host Tests & Red-Flag Scans (Pinned to CPU 1): **PASS**

- **Host suite (`test_flash_combined_layer.cpp`) compiled and run on CPU 1:**
  - GCC (`g++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`): exit 0, `HOST_TESTS_PASS`.
  - Clang (`clang++ -O2 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`): exit 0, stdout byte-identical to GCC (`diff -u` empty).
  - Clang UBSan (`clang++ -O1 -g -fsanitize=undefined -fno-sanitize-recover=all ...`): exit 0, stdout byte-identical to GCC (`diff -u` empty).
- **`performance` red-flag scan (`perf_redflag_scan.py --files ...`):** `149` hits (`42 HIGH`, `107 CHECK`) across 4 files, all dispositioned:
  - `HIGH HOST_SYNC` (17 hits, `bench.hip`): **Justified** (1 comment at line 21; remaining 16 are cold-MALL flush syncs, one-time weight/route upload syncs, parity/A32 capture syncs, and post-event syncs, zero syncs inside `launch_layer_body` or between `ev_start` and `ev_stop`).
  - `HIGH BLOCKING_COPY` (24 hits, `bench.hip`): **Justified** (setup uploads, parity readbacks, and post-rep 64-byte error-word readbacks; zero copies inside `launch_layer_body` or timed event windows).
  - `HIGH DEBUG_BUILD` (1 hit, `bench.hip:26`): **False positive** (regex matched `-DNDEBUG` in build command comment).
  - `CHECK WAVE64` (1 hit, `bench.hip:28`): **False positive** (comment quoting `-mno-wavefrontsize64`, confirmed wave32 by `audit_isa.py`).
  - `CHECK FP64_IN_KERNEL` (44 hits, `bench.hip` / `spec.hpp`): **False positive** (host-only `double` timing/budget/sparsity math; zero FP64 in device code confirmed by `audit_isa.py` and `.text` disassembly).
  - `CHECK LOGGING_IN_PATH` (37 hits, `bench.hip` / `test_*.cpp`): **Justified** (host CLI/summary printing outside timed GPU windows; zero device printf).
  - `CHECK ALLOC_IN_PATH` (2 hits, `bench.hip:275,282`): **Justified** (one-time startup `hipMalloc` and teardown `hipFree` in `DeviceBuffers`, never in timed loop).
  - `CHECK BARRIER_ADDED` (9 hits, `gfx1151.hip`): **Justified** (3 required LDS syncs in `v3_bridge_kernel`, 6 required LDS syncs in legacy DSA baseline).
  - `CHECK ATOMIC_OR_VOLATILE` (11 hits, `gfx1151.hip` / `spec.hpp`): **Justified** (error-flag `atomicOr`, LDS `s_unsafe` `atomicOr` once per unsafe group, rematerialization `asm volatile` in legacy DSA, host `volatile float` anti-reassociation in `fc_add`).
  - `CHECK KERNEL_CHECKS` (1 hit, `gfx1151.hip:314`): **Justified** (`__builtin_trap()` in `dsa_legacy::shape()`, verified unreachable at all call sites).
  - `CHECK UNROLL_OFF` (2 hits, `gfx1151.hip:401,414`): **Justified** (legacy DSA baseline register-pressure control matching upstream `dsa_m4` baseline).
- **`integrity` red-flag scan (`ml_redflag_scan.py --files ...`):** `7 CHECK` hits (`0 HIGH`), all dispositioned:
  - `CHECK NAN_MASK` (4 hits): **Justified** (device non-finite error flagging in `dsa_legacy` and host finiteness assertions in `test_flash_combined_layer.cpp`, zero NaN swallowing).
  - `CHECK SEED` (3 hits): **Justified** (fixed deterministic fixture seeds for reproducible CPU/GPU parity, not seed cherry-picking).

---

## Safe CLI Invocation (ONLY AFTER Fixing Blocking #1-#3, Rebuilding, and Re-Approval)

Do **not** run the currently pinned binary (`19a006a1...`) on `framework-3`. Once Blocking #1, #2, and #3 are fixed, cross-built on the dev machine with `hipcc`, re-audited with `audit_isa.py`, and independently re-approved under Stage 4, the safe isolated CLI invocation on `framework-3` is:

```sh
./flash_combined_layer_bench --reps 10 --warmup 2 --flush-mb 64
```

(Optional quick verification run first after re-approval: `./flash_combined_layer_bench --reps 5 --warmup 2 --flush-mb 64`.)

---

## Coverage Notes

- **Files audited in full:** `flash_combined_layer_spec.hpp` (840 lines), `flash_combined_layer_gfx1151.hip` (604 lines), `flash_combined_layer_bench.hip` (1560 lines), `test_flash_combined_layer.cpp` (430 lines), `REPORT.md` (264 lines), `audit.log`, `SHA256SUMS`, plus all 6 included upstream spec + `.hip` headers (`bf12_csr`, `bf16_relu2_w2_v2`, `dsa_m4_splitk`, `gdp_m4`, `relu2_w2_v3`, `w1_relu2_fused`) and `audit_isa.py`.
- **Checks not run (per containment rules):** No `hipcc` compilation, no GPU execution, no SSH/SCP to `framework-3`, no execution under `hw-runs/`.
- **Containment check:** Read-only directories untouched (start == end SHA-256 on all 4 pinned files); only `./work/review-micro11-a/REPORT.md` written in this worktree; all `/tmp` scratch dirs cleaned up on exit.
