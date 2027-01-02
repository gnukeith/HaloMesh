[Local workflow details omitted.]

- **Task ID:** LN-REV-MICRO20 (Reviewer A, an independent reviewer, independent of separate review author `LD-DEC23`)
- **Target:** Track 1/2 `w13_bm64_v2_bench` (0-ULP `Routed U2 W13 BM64` LDS stage reuse `52,608 -> 35,072 B`)
- **Artifact Directory:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/w13_bm64_v2`
- **Verdict:** **`BLOCK`** (do not deploy the currently pinned `w13_bm64_v2_bench` binary to cluster nodes)

---

## What this change does

This package implements and benchmarks LDS stage reuse for the `Routed U2 W13 BM64` grouped MoE prefill kernel (`grouped_project<First=true, Shared=false, Rows=64, Panel::padded>`). Instead of staging both `W1` and `W3` weight panels in LDS at once (`52,608 B`, capping occupancy at 2 CTAs/WGP on Strix Halo's 128 KiB WGP LDS), it serializes `W1` (`q=0`) and `W3` (`q=1`) through a single shared depth-4 weight panel (`35,072 B`, lifting occupancy to 3 CTAs/WGP, or 6 waves/SIMD) separated by CTA-uniform barriers.

The core kernel transformation, `gfx1151` device ISA, barrier synchronization, 0-ULP math, and upstream patch are completely solid. However, the standalone benchmark binary `w13_bm64_v2_bench` has **two independent, guaranteed runtime `exit(1)` bugs in `main()`** (both directly proven in the compiled x86-64 disassembly): the `MemTracker` pre-check sums all three `M` shapes instead of taking the max (`286.21 MiB >= 240 MiB` on defaults), and the final `tracker.current != 0` leak check executes before the persistent `DevBuf` destructors run. The compiled binary cannot complete a single run on any hardware with any valid arguments.

## Changes and why

| Area / file | What changed | Why | Review status |
|---|---|---|---|
| `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` | Adds `grouped_columns2`, `fetch_plane`, `stage_plane`, `stage_activations`, and `phased_weights` path for `First && !Shared && Layout == Panel::padded && Rows == 64` in `kernels/hip/linear.hip` | Cuts static LDS `52,608 -> 35,072 B` (2 -> 3 CTAs/WGP) while keeping exact K32 WMMA + `rint` + U2 scale order | **PASS** (cleanly applies to both `cand-c-v4b-cross/src` and `spellbreak-c-v2-cross/src`) |
| `w13_bm64_v2_bench` (device code object `device.co`) | Compiled `gfx1151` kernels `w13_bm64_kernel<false>` (Arm A stock), `w13_bm64_kernel<true>` (Arm B phased), and `flush_kernel` | Standalone A/B microbenchmark binary for `gfx1151` | **Device ISA PASS / Host `main()` BLOCKED** |
| `w13_bm64_v2_bench.hip` | Standalone HIP harness with `MemTracker` `< 240 MiB` guard, `0xA5` poison parity check, and interleaved AB/BA timing | Verifies 0-ULP parity and measures speedup on `M in {1024, 2048, 4096}` balanced/skewed | **BLOCKED** (2 guaranteed `exit(1)` bugs in `main()`, plus 1 medium `d_err` reset issue) |
| `w13_bm64_v2_spec.hpp` | Pure C++20 LDS layout mirror, occupancy model, bank-conflict checker, LDS lifetime checker, and CPU bit-exact oracle | Independent offline verification of layouts, barriers, and 0-ULP math | **PASS** |
| `test_w13_bm64_v2.cpp` | Host unit test suite for layout, lifetime mutations, primitives, U2 scale patching, parity, and `NaN`/`Inf` | Verifies spec and cross-checks against upstream `formats.hpp` and `packed.hpp` | **Should fix** (2 Clang `-ffp-contract=on` failures; 1 wrong hex constant `0x7e` vs `0xfe`) |

---

## Verdict

**`BLOCK`**. Do not push the pinned `w13_bm64_v2_bench` binary to cluster nodes. The device kernel (`w13_bm64_kernel<true>`) and upstream patch (`w13_bm64_lds_reuse_vs_cand_c_v4b.patch`) pass every ISA, `.kd`, barrier-safety, math, and hygiene check with zero defects, so only the host harness (`w13_bm64_v2_bench.hip`) and two host test issues (`test_w13_bm64_v2.cpp`) need fixes, followed by a clean dev-machine rebuild and Stage 4 re-review.

---

## Blocking Findings

### 1. `w13_bm64_v2_bench.hip:802-816`: `MemTracker` pre-check sums all three `M` shapes instead of taking the max, causing guaranteed `exit(1)` at startup on default CLI args

- **Severity:** CRITICAL (blocks deploy; binary aborts before `hipGetDeviceProperties` on default args)
- **Verification level:** Level 4 (verified directly in source math AND compiled x86-64 disassembly of `main()` in `/tmp/rev-micro20-a/w13_bm64_v2_bench`)
- **Failure scenario:**
  In Phase 1 and Phase 2, `ShapeDev d = alloc_shape(tracker, h, table);` is scoped inside the inner `for (int routing = 0; routing < 2; ++routing)` loop (`w13_bm64_v2_bench.hip:892,914`), so only one `M` (`1024`, `2048`, or `4096`) is allocated on the GPU at a time. Actual peak runtime memory occurs at `M=4096, skewed=1`: `234,534,568 B` (`223.670 MiB < 240 MiB`).

  However, lines 803-811 sum all three shapes (`1024 + 2048 + 4096 = 7168`) into `plan`:
  - `arena_bytes` (default `arena_experts = 20`): `20 * 3,993,600 = 79,872,000 B` (`76.172 MiB`)
  - `flush_bytes` (default `--flush-mb 64`): `64 * 1,048,576 = 67,108,864 B` (`64.000 MiB`)
  - `+ 4096`: `4,096 B`
  - Sum of `m_list = {1024, 2048, 4096}`: `153,130,656 B` (`0x92096a0`, `146.037 MiB`)
  - **Total `plan`:** `300,115,616 B` (`286.213 MiB >= 251,658,240 B = 240.000 MiB`)

  Confirmed directly in the compiled binary's `main()` disassembly:
  ```asm
  1483f: shlq  $0x14, %rax               # flush_bytes = 64 << 20 = 0x4000000
  14843: imull $0x3cf000, %ecx, %r12d    # arena_bytes = 20 * 3993600 = 0x4c2c000
  1484a: leaq  (%r12,%rax), %rdx         # rdx = 0x8c2c000 (146,980,864)
  1484e: addq  $0x1000, %rdx             # rdx = 0x8c2d000 (146,984,960)
  14855: cmpq  $0x5df6960, %rdx          # 0x5df6960 = 240 MiB - 0x92096a0 = 98,527,584
  1485c: jae   0x169ab <main+0x24eb>     # ALWAYS TAKEN for defaults!
  ...
  169ab: addq  $0x92096a0, %rdx          # restores plan = 300,115,616
  169cf: leaq  ..., %rdi                 # "MemTracker pre-check failed" (0x1b70)
  169d6: callq 0x173b0 <fail>            # exits with code 1
  ```
  Even via CLI overrides on this binary, `arena_bytes + flush_bytes < 98,523,488 B` (`93.96 MiB`) prevents keeping both a 64 MiB MALL flush and an arena above the 32 MiB MALL (`--flush-mb 64` forces `--arena-experts <= 7`, i.e., `26.66 MiB < 32 MiB` MALL).

  **Secondary pre-check omission in the same block (`w13_bm64_v2_bench.hip:803`):** The hardcoded `+ 4096` omits the persistent `table` (`384 * 144 = 55,296 B`), `flush_sink` (`1,024 B`), `d_err` (`4 B`), and per-shape `d.count` (`4 B`), totaling `56,328 B`. Simply changing `plan += ...` to `max` while keeping `+ 4096` yields `234,484,832 B` (`223.622 MiB`), which underestimates the actual runtime peak (`234,534,568 B = 223.670 MiB`) by `49,736 B`.

- **Suggested fix:**
  Compute the exact persistent footprint and the max single-shape footprint across `m_list`:
  ```cpp
  size_t persistent = size_t(arena_experts) * kExpertStride +
                      size_t(kE) * sizeof(hm_expert_u2) + flush_bytes +
                      256 * sizeof(unsigned) + 2 * sizeof(u32);
  size_t max_shape = 0;
  for (unsigned m : m_list) {
      size_t shape = size_t(m) * kK * 2 + size_t(2) * m * kBlocks * 4; // out
      shape += size_t(6) * m * kH * 2;                                 // mid
      shape += size_t(6) * m * (kH / 32) * 4;                          // mid_scale
      shape += size_t(2) * 6 * m * 4;                                  // jobs + routes
      shape += size_t(kE + (6 * m + 63) / 64 + 8) * sizeof(ExpertTile);
      if (shape > max_shape) max_shape = shape;
  }
  size_t plan = persistent + max_shape; // 234,537,064 B (223.672 MiB >= 223.670 MiB actual)
  ```

### 2. `w13_bm64_v2_bench.hip:972`: `if (tracker.current != 0) fail("memory leak detected")` runs while all 5 persistent `DevBuf` objects are still alive, causing guaranteed `exit(1)` on every run

- **Severity:** CRITICAL (blocks deploy; binary can never exit 0 or print `{"correct":true}` under any arguments)
- **Verification level:** Level 4 (verified directly in source scoping AND compiled x86-64 disassembly of `main()` at `0x167ad..0x16858` and `0x16bf2`)
- **Failure scenario:**
  `arena`, `table`, `flush_buf`, `flush_sink`, and `d_err` are declared directly in `main()`'s top-level block (`w13_bm64_v2_bench.hip:858-885`), so their `~DevBuf()` destructors (which call `tracker->release(...)` and decrement `tracker.current`) do not run until after `return 0;` at line 975. At line 972, `tracker.current` is always `arena_bytes + 55,296 + flush_bytes + 1,024 + 4` (`147,037,188 B` at default flags, strictly `> 0` for all valid flags).

  Confirmed directly in the compiled binary's `main()` disassembly:
  ```asm
  167a0: callq 0x18570 <hipEventDestroy@plt>
  ...
  167ad: cmpq  $0x0, 0x20(%rsp)          # checks tracker.current != 0
  167b3: jne   0x16bf2 <main+0x2732>     # ALWAYS TAKEN!
  167b9: leaq  ..., %rdi                 # "{\"correct\":true}" (0x1982) -- UNREACHABLE
  167c0: callq 0x18550 <puts@plt>
  167c5: ... callq 0x18460 <hipFree@plt> # first ~DevBuf() runs AFTER line 972!
  ...
  16bf2: leaq  ..., %rdi                 # "memory leak detected" (0x1737)
  16bf9: callq 0x173b0 <fail>            # exits with code 1
  ```
- **Suggested fix:**
  Put `arena`, `table`, `flush_buf`, `flush_sink`, `d_err`, Phase 1, and Phase 2 inside an inner `{ ... }` scope block inside `main()` (after `MemTracker tracker;` and `hipEventCreate`), so all 5 `DevBuf` destructors finish and drop `tracker.current` to `0` before printing `mem_current_bytes` and checking `if (tracker.current != 0) fail("memory leak detected");`.

---

## Should Fix Findings

### 3. `w13_bm64_v2_bench.hip:908,935-937`: Phase 2 clears `d_err` inside every `timed_run`, so `final_err` only checks the last launch

- **Severity:** MEDIUM
- **Verification level:** Level 3 (traced)
- **Failure scenario:** `timed_run` executes `hipMemsetAsync(d_err.p, 0, sizeof(u32), 0)` before each launch, while `final_err` is read once after all `2*warmup + 2*reps` launches complete. For default `reps = 10`, the final iteration (`r = 9`, odd) runs Arm B then Arm A, so `final_err` only inspects that single final Arm A launch and ignores any error raised during warmup or any Arm B timing rep.
- **Suggested fix:** Hoist `check(hipMemsetAsync(d_err.p, 0, sizeof(u32), 0));` out of `timed_run` to run once per `(m, routing)` shape before the warmup loop. `reject_dev` uses sticky `atomicCAS(err, 0u, code)`, so any error across all warmup and timed launches will be preserved and detected by `final_err`.

### 4. `test_w13_bm64_v2.cpp:440-445`: Clang ASan+UBSan fails `k32_rounding_and_scale_order` (`fused != separate`, `separate == 0.0f`) under default `-ffp-contract=on`

- **Severity:** MEDIUM
- **Verification level:** Level 4 (ran under `clang++ 23.1.8` at both `-O1` and `-O2`)
- **Failure scenario:** `float separate = (s * w) - 1.0f;` is contracted into a single FMA instruction by Clang's default `-ffp-contract=on`, yielding `-0x1p-46f == fused` instead of `0.0f` and failing 2 checks (`TOTAL: 34308 checks, 2 failures`, exit code 1). Compiling with `-ffp-contract=off` passes all `34,308` standalone checks and `190,460` upstream-cross-checked assertions with 0 failures and 0 ASan/UBSan/LSan errors.
- **Suggested fix:** Add `#pragma STDC FP_CONTRACT OFF` in `test_k32_rounding_and_scale_order` (or split through `volatile float prod = s * w; float separate = prod - 1.0f;`) so `clang++ -fsanitize=address,undefined` passes without special FP-contract flags.

### 5. `test_w13_bm64_v2.cpp:744-750`: Finite-overflow test uses LUT byte `0x7e` (`scale = 0.5f`) instead of `0xfe` (`scale = 2^127`)

- **Severity:** LOW
- **Verification level:** Level 3 (traced exact UE8M0 exponent math)
- **Failure scenario:** The comment states `// Finite overflow through weight scale 254 (2^127) and large activations.`, but line 747 writes `0x7e7e7e7eu`. Because `0x7e = 126` and IEEE FP32 exponent bias is `127`, `scale_u8(0x7e) = 2^(126-127) = 0.5f`, not `2^127` (`254 = 0xfe`). As a result, this test never exercises the overflow path.
- **Suggested fix:** Change `0x7e7e7e7eu` to `0xfefefefeu` on lines 747-748 and assert `par.err_stock == kHmNonfinite` alongside `par.parity_ok && par.error_ok`.

---

## Nits

1. **`w13_bm64_v2_bench.hip:783-795`:** CLI flags use `std::atoi`, which silently accepts trailing garbage (for example `--reps 10abc` parses as `10`) and overflows with UB on out-of-range ints. Switch to `std::strtoll` with end-pointer and range checks, and include `[--arena-experts 20]` in the usage message on line 794.
2. **`w13_bm64_v2_bench.hip:877-878` (scope note):** The standalone GPU harness sets `hm_scales2` `pages/exceptions/values = nullptr`, so it benchmarks the unpatched U2 LUT scale branch (the patched U2 code path is still compiled into `device.co` and bit-exact verified by `test_w13_bm64_v2.cpp` against real `packed.hpp`).

---

## Detailed Checklist Verification Evidence

### 1. Artifact Integrity & Permissions (START == END == PINNED)

Verified via `stat -c "%a %n"` and `sha256sum -c SHA256SUMS` pinned to CPU 4 (`taskset -c 4`):
- Directory mode: `555` (`/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/w13_bm64_v2`)
- `w13_bm64_v2_bench` (`555`): `bacffb8cffbcaa7fbafdcc653fa612e690f30e9620d6b48b37a2e53d4de069e7` (OK)
- `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` (`444`): `952e070361f548ee388017127ee2eeb6c532d1543649a9899e11fd6f466248ec` (OK)
- `w13_bm64_v2_spec.hpp` (`444`): `5dd2f0c436471a3ee706d2722d0ce7148c1a6258c3a095f5071bdf15e7f21fd4` (OK)
- `w13_bm64_v2_bench.hip` (`444`): `4557fb744253a9b5ac50a2b55d213597bed039dbee5f3e9125cc0af0cd13e527` (OK)
- `test_w13_bm64_v2.cpp` (`444`): `7a035a1010a7f6171d11f896f4bdc30041bc0e02d49857733dd748093d65a669` (OK)

### 2. Independent `gfx1151` ISA, `.kd` Metadata, and Mechanical LDS Barrier Proof

- **`audit_isa.py -v gfx1151`** on `/tmp/rev-micro20-a/w13_bm64_v2_bench`:
  ```text
  VGPR SGPR LDS WMMA BPERMUTE BFI KERNEL
  8 11 0 0 0 0 w13bench::flush_kernel(HIP_vector_type<unsigned int, 4u> const*, unsigned int*, unsigned int)
  154 43 35072 32 0 0 void w13bench::w13_bm64_kernel<true>(w13bench::BenchParams, unsigned int*)
  176 40 52608 32 0 0 void w13bench::w13_bm64_kernel<false>(w13bench::BenchParams, unsigned int*)
  /tmp/rev-micro20-a/w13_bm64_v2_bench gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 3, 'images': 1, 'wmma': 64, 'bpermute': 0, 'bfi': 0}
  ```
  Diff against pinned `audit.log`: identical except for the `/tmp/rev-micro20-a/...` copy path on the summary line.
- **`.kd` kernel descriptor verification** (decoded directly from `.rodata` + `.note` of extracted `device.co`):
  - `w13_bm64_kernel<true>.kd` (`0xf40`): `group_seg_size=35072`, `private_seg_size=0`, `vgpr_count=154`, `sgpr_count=43`, `vgpr_spill_count=0`, `sgpr_spill_count=0`, `wavefront_size=32`, `workgroup_processor_mode=1`, `rsrc1=0xe0af001b`, `rsrc2=0x00000184`, `rsrc3=0x000003f0`, `props=0x0408` -> `float_mode=0xf0` (`round32=0`, `round16_64=0`, `denorm32=3`, `denorm16_64=3`), `ieee=1`, `dx10_clamp=1`, `wgp_mode=1`, `mem_ordered=1`, `fwd_progress=1`, `wave32=1`.
  - `w13_bm64_kernel<false>.kd` (`0xf80`): `group_seg_size=52608`, `private_seg_size=0`, `vgpr_count=176`, `sgpr_count=40`, `rsrc1=0xe0af001e`, identical `float_mode=0xf0`, `ieee=1`, `wave32=1`.
- **Instruction counts from `llvm-objdump -d -C --mcpu=gfx1151`:**
  - `w13_bm64_kernel<true>`: `3,491` insns, `32` `v_wmma_f32_16x16x16_bf16`, `4` `s_barrier`, `20` `ds_store_*` (`5` `q=0` weights + `10` `q=0` activations + `5` `q=1` weights), `120` `ds_load_*` (`+24` vs `<false>`'s `96` due to reading `a[0..3]` once per projection phase), `144` `v_rndne_f32`, `0` FP64, `0` `bpermute`, `0` `bfi`, `0` `scratch_*`.
  - Occupancy math: `round_up(35072, 512) = 35328 B`, `floor(131072 / 35328) = 3` CTAs/WGP (`6` waves/SIMD vs `4` waves/SIMD stock, `+50%`), VGPR ceiling at `154` VGPRs = `round_up(154, 24) = 168`, `floor(1536 / 168) = 9` waves/SIMD (`4` CTAs/WGP), so VGPRs do not bottleneck 3 CTAs/WGP.
- **Mechanical CFG barrier & LDS hazard proof on `w13_bm64_kernel<true>`:**
  - All entry guards before K-loop (`0x231c` `count == 0`, `0x2324` `blockIdx.y >= count`, `0x25c0` `p.k < 32`) branch on CTA-uniform SGPRs.
  - All 4 `s_barrier` sites inside K-loop (`0x2844..0x4368`):
    1. `0x29b0` (L460): guarded solely by CTA-uniform `s_cmp_eq_u32 s28, 0` (`z == 0`), preceded by `s_waitcnt lgkmcnt(0)` (`0x29ac`) and full `exec_lo` restore (`0x29a0`). On every back-edge (`z += 4`, cannot wrap `u32` because `blocks = p.k / 32 <= 2^27 - 1`), `z > 0` so every wave hits `0x29b0` before `q=0` overwrites `weights[0]` and `a[0..3]`.
    2. `0x2f10` (L649): unconditionally post-dominates K-loop entry (`bypass_to_back=False, bypass_to_epilogue=False`), preceded by `s_waitcnt lgkmcnt(0)` (`0x2f04`) and full `exec_lo` restore (`0x2ef4`). Publishes `q=0` `weights[0]` (`[0x4480, 0x8900)`) and `a[0..3]` (`[0x0000, 0x4480)`).
    3. `0x36d4` (L985): unconditionally post-dominates K-loop entry (`bypass_to_back=False, bypass_to_epilogue=False`), preceded by `s_waitcnt lgkmcnt(0)` (`0x36d0`) and full `exec_lo` restore (`0x36c8`). Retires all `q=0` reads from `weights[0]` before `q=1` writes into `weights[0]`.
    4. `0x3b70` (L1137): unconditionally post-dominates K-loop entry (`bypass_to_back=False, bypass_to_epilogue=False`), preceded by `s_waitcnt lgkmcnt(0)` (`0x3b6c`). Publishes `q=1` `weights[0]` before `q=1` compute reads `weights[0]` and `a[0..3]`.
  - Graph reachability proof across all `3,491` instructions:
    - RAW (`ds_store` -> `ds_load` without `s_barrier`): **0 hits**.
    - WAR (`ds_load` -> `ds_store` without `s_barrier`, with `z > 0` back-edge invariant): **0 hits**.
    - WAW (`q0_w` -> `q1_w` and `q1_w` -> `q0_w` without `s_barrier`): **0 hits**.
    - Unwaited `ds_store` or `ds_load` reaching `s_barrier` without `s_waitcnt lgkmcnt(0)`: **0 hits**.
  - Register liveness proof: `next_w[0]` (`v[1:4], v68`) and `next_w[1]` (`v[5:8], v70`) are strictly disjoint and never clobbered between prefetch (`0x2fb8..0x2fc0` / `0x3c0c..0x3c14`) and consumption; loop scalars `s2, s8, s9, s18, s28, s29` are preserved across all phases.

### 3. Exact 0-ULP Math, Patch Applicability & Harness Audit

- **Patch check:** `git apply --check -C3 --whitespace=error` passed cleanly on fresh `/tmp` copies of BOTH:
  - `/workspace/HaloMesh-DSpine-study-20261228/research128/cand-c-v4b-cross/src` (`CAND_APPLY_CHECK_OK`, `CAND_APPLY_OK`)
  - `/workspace/HaloMesh-DSpine-study-20261228/research128/spellbreak-c-v2-cross/src` (`SPELL_APPLY_CHECK_OK`, `SPELL_APPLY_OK`)
  - Verified `grouped_tile` lines 1525-1820 are byte-for-byte identical between both upstream trees.
- **Arm A / Arm B / Upstream parity:**
  - Verified `w13_bm64_kernel<false>` matches stock `grouped_project<true, false, 64, Panel::padded>` (U2) from `cand-c-v4b-cross/src/kernels/hip/linear.hip`, and `w13_bm64_kernel<true>` matches the patched `phased_weights` branch verbatim.
  - Verified `formats.hpp`, `packed.hpp`, `common.hpp`, `wave.hpp`, `grouped.hpp`, and `halomesh_kernels.h` structs/helpers match the standalone mirrors token-for-token.
  - Verified `phased_weights` only activates for `First && !Shared && Layout == Panel::padded && Rows == 64` (guarded by `static_assert(!phased_weights || (columns == 2 && depth == 4 && projections == 2))`); all other `grouped_tile` instantiations remain on the unchanged `else` branch.
- **0-ULP math & poison proof:**
  - Exact K32 `v_rndne_f32` rounding, exact `(p * sx)` followed by `fmaf(s, sw, acc)` U2 scale order, exact `finish_hidden`/`projected_swiglu`/`maximum<16>`/`round_e4m3` epilogue.
  - `0xA5A5` poison non-collision proven: `round_e4m3` outputs always have low 4 bits `== 0` (bottom 5 bits `== 0` for subnormals), whereas `0xA5A5 & 0xF == 5 != 0`; `mx_group_scale(sc)` is always a positive power of two (low 23 bits `== 0`), so it can never equal `0xA5A5A5A5`.
  - Useful FLOPs formula `24.0 * m * kH * kK` and TFLOPS `useful_flops / (median_ms * 1e9)` verified exact (`6 * m` jobs * `2` projections * `2 * H * K` FLOPs).
  - 64-bit `size_t` pointer arithmetic verified across all kernel and host offset calculations.
  - **Bench harness failures:** Blocking #1 (`MemTracker` pre-check sums all 3 `m_list` shapes -> `286.21 MiB >= 240 MiB`), Blocking #2 (`tracker.current != 0` leak check runs before persistent `DevBuf` destructors), and Should fix #1 (Phase 2 per-rep `d_err` reset).

### 4. Independent Host Tests & Binary Hygiene (CPU 4)

- **GCC `16.2.1` `-std=c++20 -O2 -Wall -Wextra -Werror` (standalone):** PASS (`34,308` checks, `0` failures).
- **GCC `16.2.1` `-std=c++20 -O2 -Wall -Wextra -Werror -DW13_SPEC_USE_UPSTREAM`:** PASS (`190,460` checks, `0` failures against real `formats.hpp` and `packed.hpp`).
- **Clang `23.1.8` `-std=c++20 -O1/-O2 -g -Wall -Wextra -Werror -fsanitize=address,undefined` (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, default `-ffp-contract=on`):** **FAIL** (`34,308` checks, `2` failures at `test_w13_bm64_v2.cpp:443,445`: `fused != separate`, `separate == 0.0f`; `0` ASan/UBSan/LSan errors). See Should fix #4.
- **Clang `23.1.8` ASan+UBSan with `-ffp-contract=off` (standalone):** PASS (`34,308` checks, `0` failures, `0` ASan/UBSan/LSan errors).
- **Clang `23.1.8` ASan+UBSan with `-ffp-contract=off -DW13_SPEC_USE_UPSTREAM`:** PASS (`190,460` checks, `0` failures, `0` ASan/UBSan/LSan errors).
- **Binary hygiene (`/tmp/rev-micro20-a/w13_bm64_v2_bench` and `device.co`):**
  - `ldd`: clean standard ROCm/system shared libs (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`, `libhsa-runtime64.so.1`, `libdrm_amdgpu.so.1`, `libelf.so.1`, `libdrm.so.2`, `libnuma.so.1`, `libz.so.1`, `libzstd.so.1`).
  - `readelf -h`: ELF64, x86-64, DYN (PIE).
  - `strings -a` on both host binary and extracted `device.co`: **0 hits** for `/home/`, `user`, private IPs, hostnames, tokens, secrets, or `HaloMesh-DSpine`.
  - `.debug_str` / `.debug_line_str` contain only system glibc CRT `atexit.c` metadata (`/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`).

### 5. Security, Privacy & Red-Flag Scans

- **Security audit coverage (Quick pre-deploy review, 3/3 entry points reviewed):**
  1. `main(argc, argv)` CLI parser (`w13_bm64_v2_bench.hip:780-797`): reviewed; bounded checks present, `atoi` trailing-junk nit noted.
  2. `w13_bm64_kernel` / `flush_kernel` device entry points (`w13_bm64_v2_bench.hip:330-485`): reviewed; all global reads/writes bounds-checked (`count`, `blockIdx.y`, `row < tile.rows`, `c < n`, `b < blocks`, `col < n`), 64-bit offsets used, non-finite inputs fail-closed via `reject_dev`.
  3. `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` (`grouped_tile`): reviewed; preserves all bounds/error checks from stock `linear.hip`.
  - Skipped checklists (not applicable to offline standalone HIP kernel benchmark): web/HTTP/auth/CSRF/XSS/SQLi/SSRF/cloud/LLM-prompt.
- **`perf_redflag_scan.py`** (`48` hits: `14 HIGH`, `34 CHECK` across 3 files):
  - `14 HIGH` (`13` `BLOCKING_COPY`, `1` `HOST_SYNC` in `w13_bm64_v2_bench.hip:688-947`): **Justified** (host harness setup, parity readback, and timed `hipEventSynchronize`; none inside any GPU kernel or hot inference loop).
  - `15 CHECK` `LOGGING_IN_PATH` (`test_w13_bm64_v2.cpp`, `w13_bm64_v2_bench.hip`): **Justified** (host test/benchmark JSON output and stderr diagnostics; zero device printing).
  - `2 CHECK` `ALLOC_IN_PATH` (`w13_bm64_v2_bench.hip:538,545`): **Justified** (host `MemTracker` `hipMalloc`/`hipFree` outside timing loops).
  - `3 CHECK` `FP64_IN_KERNEL` (`w13_bm64_v2_bench.hip:949,957,969`): **False positive** (host `main()` FLOPs/MiB reporting; confirmed 0 FP64 instructions in `device.co`).
  - `2 CHECK` `ATOMIC_OR_VOLATILE` (`w13_bm64_v2_bench.hip:171`, `w13_bm64_v2_spec.hpp:542`): **Justified** (cold-path sticky error flag `atomicCAS(err, 0u, code)` only on non-finite or scale-255 error, identical to stock `linear.hip`).
  - `12 CHECK` `BARRIER_ADDED` (`w13_bm64_v2_spec.hpp:322-844`): **Justified** (CPU LDS lifetime checker model verifying the exact 4 required barriers of the phased schedule).
- **`ml_redflag_scan.py`** (`6` hits: `0 HIGH`, `6 CHECK` across 3 files):
  - `6 CHECK` `NAN_MASK` (`test_w13_bm64_v2.cpp:336`, `w13_bm64_v2_bench.hip:175,471,927`, `w13_bm64_v2_spec.hpp:547,893`): **False positive / Justified** (strict fail-closed `!isfinite(...) -> reject_dev(err) / fail(...)` error detection, never silent NaN masking; line 336 in `test_w13_bm64_v2.cpp` filters random `u32` bit patterns to finite inputs for finite-domain primitives while testing `NaN`/`Inf` separately in `test_nan_inf`).
- **Not verified (by containment rule):** No GPU execution, no `hipcc` compilation, no SSH/cluster access.

---

## Required Fixes Before Re-Review & Approval

1. Fix **Blocking #1** (`w13_bm64_v2_bench.hip:802-816`) to use `persistent + max_shape` across `m_list` (including `table`, `flush_sink`, `d_err`, `count` = `234,537,064 B = 223.672 MiB < 240 MiB`).
2. Fix **Blocking #2** (`w13_bm64_v2_bench.hip:858-975`) by scoping the 5 persistent `DevBuf` objects inside `{ ... }` so they destruct before `if (tracker.current != 0) fail("memory leak detected");`.
3. Fix **Should fix #3, #4, #5** (hoist `d_err` clear out of `timed_run`, fix Clang FP-contract sensitivity in `test_w13_bm64_v2.cpp:440-445`, fix `0x7e7e7e7eu -> 0xfefefefeu` in `test_w13_bm64_v2.cpp:747-748`).
4. Rebuild `w13_bm64_v2_bench` on the dev machine, re-lock `0555`/`0444` + `SHA256SUMS` + `audit.log`, and submit for fresh Stage 4 independent re-review (Fix-Invalidates-Review Rule).

**Safe CLI command (if approved):** None for the currently pinned binary (`BLOCK` verdict; binary exits with code 1 at startup and at teardown). After the fixes above pass Stage 4 re-review, the intended command is `./w13_bm64_v2_bench --reps 10 --warmup 2 --flush-mb 64`.

---

## Cleanup & End Integrity Proof

- **Temp directory:** deleted `/tmp/rev-micro20-a` -> `TMP_ABSENT_OK`
- **Tracked repo status:** `git diff --stat` empty (0 tracked changes); `git status --short --branch` shows only untracked `?? work/` (`work/review-micro20-a/REPORT.md`).
- **End permissions (`stat`):** dir `555`, `w13_bm64_v2_bench` `555`, `.patch`/`.hpp`/`.hip`/`.cpp` `444` (unchanged).
- **End checksums (`sha256sum -c SHA256SUMS`, 5/5 OK, `END == START == PINNED`):**
  - `w13_bm64_v2_bench`: `bacffb8cffbcaa7fbafdcc653fa612e690f30e9620d6b48b37a2e53d4de069e7`
  - `w13_bm64_lds_reuse_vs_cand_c_v4b.patch`: `952e070361f548ee388017127ee2eeb6c532d1543649a9899e11fd6f466248ec`
  - `w13_bm64_v2_spec.hpp`: `5dd2f0c436471a3ee706d2722d0ce7148c1a6258c3a095f5071bdf15e7f21fd4`
  - `w13_bm64_v2_bench.hip`: `4557fb744253a9b5ac50a2b55d213597bed039dbee5f3e9125cc0af0cd13e527`
  - `test_w13_bm64_v2.cpp`: `7a035a1010a7f6171d11f896f4bdc30041bc0e02d49857733dd748093d65a669`
- **Final Verdict:** **`BLOCK`**
