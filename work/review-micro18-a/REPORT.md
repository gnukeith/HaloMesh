# Stage 4 Independent Pre-Deploy Review: `track4_obl_gpu_bench` (`LH-DEC29`)

- **Task ID:** `LN-REV-MICRO18`
[Local workflow details omitted.]
- **Target Artifact Dir:** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/track4_obl_gpu_bench`
- **Verdict:** **`BLOCK`**

## What this change does

`track4_obl_gpu_bench` folds all four Stage-1 hardening fixes from `LN-REV-TRACK4-PROTO-V2` into `obl_tp2_page_router.hpp` and `obl_tp2_verifier.hpp`, adds a C++20 GPU/host contract and exact CPU oracle (`track4_obl_gpu_spec.hpp`), implements seven `gfx1151` wave32 HIP kernels (`track4_obl_gpu_gfx1151.hip` plus `bench_flush_kernel`), and packages them into a standalone parity-first and interleaved AB/BA benchmark binary (`track4_obl_gpu_bench`, compiled from `track4_obl_gpu_bench.hip`) alongside a 7.14M-check host test suite (`test_track4_obl_gpu.cpp`).

Most of the engineering is solid: all four Stage-1 hardening fixes hold up, the zero-FP64 integer IEEE-754 binary64 math passes 17.79M independent adversarial checks bit-for-bit, all seven compiled kernels run wave32 with zero spills, zero scratch, zero FP64 instructions, and clean IEEE `.kd` flags (`ieee=1, round32=0, denorm32=3`), and the binary has clean library dependencies and zero private path or secret leaks.

However, inspecting the actual `gfx1151` disassembly caught a real, blocking numerical defect in the compiled binary: `sharded_softmax_fp32_kernel` (`0x497c`) and `sharded_softmax_bf16_kernel` (`0x5588`) contracted Pass 2's `x * inv_t - cta_max` into a single fused `v_fma_f32`, while Pass 1 and target-logit scaling use non-FMA `v_mul_f32`. That breaks the mathematical invariants `sum_exp >= 1.0f` and `p_exact <= 1.0f`, causing false `GStatus::NonFinite (10)` aborts on realistic peaked FP32 and BF16 LLM logits (such as `30.0f` or `12.0f` at the benchmark's own default `temp = 0.6f`), and silently distorting `p_exact` on large logits when `x * inv_t` rounds down.

## Verdict

**`BLOCK`** deployment of the current `track4_obl_gpu_bench` binary (`add33573...`). Fix the unintended FMA contraction in `sharded_softmax_partial_impl` (add `-ffp-contract=off` to `hipcc` plus `#pragma clang fp contract(off)` in source), add a sharp-peak FP32/BF16 parity case (`peak = 30.0f` and `12.0f`, background `-10.0f`, `temp = 0.6f`) to `track4_obl_gpu_bench.hip`, address the Should-Fix items below while rebuilding, re-run `audit_isa.py` and `llvm-objdump` to confirm `v_mul_f32` + `v_sub_f32`, and resubmit for Stage 4 re-review.

---

## Blocking Findings

### 1. `track4_obl_gpu_gfx1151.hip:260-261` and `track4_obl_gpu_bench.hip:5`: Unintended `v_fma_f32` contraction in `sharded_softmax_fp32_kernel` (`0x497c`) and `sharded_softmax_bf16_kernel` (`0x5588`) breaks `sum_exp >= 1.0f` and `p_exact <= 1.0f`

- **Severity:** High / Blocking (Lossless Integrity & Correctness)
- **Verification level:** Level 4 (verified directly in compiled `gfx1151` disassembly and reproduced in standalone C++ on CPU 1)
- **Compiled `gfx1151` ISA evidence:**
  - Pass 1 max (`sharded_softmax_fp32_kernel` at `0x454c`, `sharded_softmax_bf16_kernel` at `0x5158`): `v_mul_f32_e32 v4, s7, v4` (separate IEEE-754 RNE multiply, NO FMA).
  - Target logit scaling (`sharded_softmax_fp32_kernel` at `0x4d3c`): `v_mul_f32_e32 v3, s7, v4` (separate IEEE-754 RNE multiply, NO FMA).
  - Pass 2 `expf(scaled - cta_max)` (`sharded_softmax_fp32_kernel` at `0x497c`, `sharded_softmax_bf16_kernel` at `0x5588`): `v_fma_f32 v11, s7, v11, -v1` (fused multiply-add, single rounding of `exact(x * inv_t) - cta_max`).
  - Cause: `track4_obl_gpu_bench.hip:5` compiled with `hipcc --offload-arch=gfx1151 -std=c++20 -O3 ...` without `-ffp-contract=off`, and `track4_obl_gpu_gfx1151.hip` does not disable FP contraction in source. Meanwhile, the host test suite and CPU oracle (`oracle_sharded_softmax_partial_f32`) were compiled with `-ffp-contract=off`.
- **Failure scenario A (false fail-closed `GStatus::NonFinite = 10` on valid peaked LLM logits):**
  - Take the benchmark's own default `temp = 0.6f` (`inv_t = 1.0f / 0.6f = 0x3fd55555`) and a sharp logit row where the winning token is `peak = 30.0f` (`0x41F0`, exact in both BF16 and FP32) and the remaining `131,071` logits are `-10.0f` (standard confident decoding step):
    1. Pass 1 (`v_mul_f32`): `cta_max = fl(30.0f * inv_t) = 50.0f` (`0x42480000`, rounded UP from exact `49.9999988079...`).
    2. Pass 2 (`v_fma_f32`): `d_peak = fmaf(30.0f, inv_t, -50.0f) = -1.1920929e-6f < 0`.
    3. `expf(-1.1920929e-6f) = 0.999998808f`, giving `gsum = 0.999998808f < 1.0f`.
    4. In `sharded_softmax_reduce3_kernel`, `target_scaled = fl(30.0f * inv_t) = 50.0f = gmax`, so `expf(target_scaled - gmax) = expf(0.0f) = 1.0f`, and `p_exact = 1.0f / 0.999998808f = 1.000001192f > 1.0f`.
    5. `track4_obl_gpu_gfx1151.hip:431` checks `p_exact > 1.0f` and aborts a valid finite row with `GStatus::NonFinite (10)`.
  - Identical false abort occurs at `peak = 12.0f` (`0x4140`, exact in BF16 and FP32): `d_peak = -4.768e-7f`, `sum = 0.999999523f`, `p_exact = 1.000000477f > 1.0f`.
- **Failure scenario B (silent probability corruption without fail-closed error):**
  - When `peak * inv_t` rounds DOWN on a large finite logit (e.g. `x = 1e7f`, `temp = 0.6f`), `v_fma_f32` yields `+0.2693024f > 0`, making `expf(+0.2693) = 1.30905` and silently corrupting a solo peak's `p_exact` to `0.7639` instead of `1.0000` (a 23.6% probability error that passes `0.0f <= p_exact <= 1.0f`).
- **Why existing parity tests missed it:** `track4_obl_gpu_bench.hip:912` only planted `peak = 20.0f` (which happens to round DOWN by `+4.77e-7` at `temp = 0.6f`) and `peak = 12.0f` against uniform `[-12, +12]` background logits (whose 131,071 terms add enough mass to hide the `-4.77e-7` deficit in `sum_exp`).
- **Mathematical proof that disabling contraction restores the invariant:** With separate IEEE-754 RNE `v_mul_f32` and `v_sub_f32`, the maximizing logit in every non-empty shard satisfies `scaled == cta_max`, `scaled - cta_max == 0.0f`, and `::expf(0.0f) == 1.0f` (verified directly in the compiled `gfx1151` `::expf` sequence at `0x4988..0x49e0`). By monotonicity of IEEE-754 RNE addition, `sum_exp >= 1.0f` on every non-empty shard, so `gsum >= 1.0f`, `target_scaled <= gmax`, `expf(target_scaled - gmax) <= 1.0f`, and `0.0f <= p_exact <= 1.0f` holds unconditionally for all finite inputs.
- **Suggested fix:**
  1. Add `-ffp-contract=off` to the `hipcc` build command (`track4_obl_gpu_bench.hip:5`).
  2. Guard `sharded_softmax_partial_impl` (`track4_obl_gpu_gfx1151.hip:257`) directly in source so non-contraction cannot regress if build flags change (note: `__fmul_rn` in ROCm Clang's `__clang_hip_math.h:271` falls back to `x * y` unless `OCML_BASIC_ROUNDED_OPERATIONS` is defined, so use the pragma + compiler flag):
     ```cpp
     #if defined(__clang__)
     #pragma clang fp contract(off)
     #endif
     ```
     (Verified to compile with zero warnings under `-O3 -Wall -Wextra -Werror` on GCC 16.2.1, Clang 23.1.8, and ROCm Clang 22.)
  3. Add sharp-peak FP32 and BF16 parity tests (`peak = 30.0f` and `12.0f`, background `-10.0f`, `temp = 0.6f`) to `run_softmax_and_soa_parity_suite` in `track4_obl_gpu_bench.hip`.

---

## Should-Fix Findings

### 1. `track4_obl_gpu_gfx1151.hip:378,425,433,455` and `track4_obl_gpu_spec.hpp:899,946,954,974-975`: Inconsistent error-precedence merges (`Invalid(1) > Protocol(9) > NonFinite(10)`)
- **Failure scenario (reproduced in `adv_test.cpp`):**
  - Probe A: Stream 0 has `Protocol(9)` on step 0 (`q == 0`) and `NonFinite(10)` on step 1. GPU `reject_err(err, ...)` preserves `d_err = 9`, but GPU `sum.status` (`if (sum.status != kGStatusInvalid) sum.status = kGStatusNonFinite`) and CPU oracle `global_err` / `sum.status` downgrade `9` to `10`, causing GPU `d_err` (`9`) to disagree with CPU oracle `global_err` (`10`).
  - Probe B: Stream 0 has `Invalid(1)` on step 0 (`draft_id` mismatch) and `Protocol(9)` on step 1 (`q == 0`). GPU preserves `sum.status = 1`, while CPU oracle (`track4_obl_gpu_spec.hpp:974`) unconditionally writes `sum.status = acc_st`, downgrading `1` to `9`.
- **Suggested fix:** Define one shared `T4_HD inline uint32_t t4_err_rank(uint32_t code)` and `t4_merge_status(uint32_t cur, uint32_t next)` helper in `track4_obl_gpu_spec.hpp` and use it for `sum.status`, `global_err`, and `reject_err`.

### 2. `track4_obl_gpu_gfx1151.hip:354-365` and `track4_obl_gpu_bench.hip:947-985`: Defense-in-depth device guard for `k_draft` / `num_streams` in `sharded_softmax_reduce3_kernel` and GPU OOV `target_id >= V` test
- **Context:** LLVM `PromoteAlloca` promoted `StreamAcceptSummary sum{}` (`28 B`) into `896 B` of LDS (`32 lanes * 28 B`). All calls in `track4_obl_gpu_bench.hip` go through `launch_sharded_softmax_reduce3`, which enforces `num_streams <= 16` and `k_draft <= 4`, keeping `sum.accepted_ids[accepted_count++]` in `[0..3]`. However, inside `sharded_softmax_reduce3_kernel` itself, only `num_soa_chunks` is validated. If a future caller invokes the kernel directly with `k_draft > 4`, `accepted_ids[4]` would alias `rejected_step` or cross into lane `s+1`'s LDS slice.
- **Suggested fix:** Add `if (num_streams == 0u || num_streams > kMaxStreams || k_draft == 0u || k_draft > kMaxDraftPos) { if (s == 0u) reject_err(err, kGStatusInvalid); return; }` at kernel entry, and add a `target_id = kVocabTotal` GPU parity case to `run_softmax_and_soa_parity_suite` (host oracle check passed in `adv_test.cpp`, GPU bench currently omits it).

### 3. `track4_obl_gpu_bench.hip:651-718`: `d_shard` freed at end of each rank iteration before explicit `hipStreamSynchronize(stream)`
- **Context:** Inside `check_softmax_parity_case`, `DevBuf d_shard` goes out of scope at the end of each rank loop iteration while `sharded_softmax_*_kernel` was launched asynchronously on `stream`. On ROCm HIP this does not cause a use-after-free because `hipFree` performs an implicit `hipDeviceSynchronize()` (verified in `/usr/include/hip/hip_runtime_api.h:4568`), though `DevBuf::~DevBuf()` discards `hipFree`'s return status.
- **Suggested fix:** Call `check_hip(hipStreamSynchronize(stream), "sync softmax shard")` before `d_shard` leaves scope (or keep per-rank buffers alive until the pipeline sync).

### 4. `track4_obl_gpu_bench.hip:515-527, 540-599, 1012-1022`: Enforce `MemTracker::add` strictly BEFORE host allocation
- **Context:** `build_paged_pool_from_contig(...)` allocates `paged` (`~25.24 MiB` at `S=16, L=409647`) before `mem.add(host_paged_bytes)` checks the 240 MiB cap, and `g_bal8_shuf` (`S=4`, ~12.5 MiB) plus the small edge/error cases use raw `std::vector`s not registered in `MemTracker`. Peak actual memory stays well below 240 MiB with `--flush-mb 64` (~177 MiB tracked, ~185 MiB actual), and `--flush-mb 128` fails closed cleanly at `d_pools` before `hipMalloc`.
- **Suggested fix:** Reserve `host_paged_bytes` in `MemTracker` before calling `build_paged_pool_from_contig` and route `g_bal8_shuf` through `HostBuf`.

### 5. `track4_obl_gpu_bench.hip:1280` and `REPORT.md:52,61-68`: Report timing spread for softmax and align `REPORT.md` LDS counts with compiled ISA
[Local workflow details omitted.]
- **Suggested fix:** Add min/max fields to the `RESULT softmax` print line and update `REPORT.md` after rebuilding.

---

## Nits

1. **`track4_obl_gpu_spec.hpp:208` (`t4_f64_mul_rne_bits`):** Guard `(a_bits & 0x7FFFFFFFFFFFFFFFull) == 0ull || (b_bits & 0x7FFFFFFFFFFFFFFFull) == 0ull` so a direct caller passing `-0.0` (`0x8000000000000000`) cannot hit `t4_clz64_nz(0)` UB (`t4_accept_token_f64bits` already blocks this strictly).
2. **`audit.log:9`:** Contains an absolute `/home/user/...` path echoed by `audit_isa.py`. Zero private paths exist in the binary or any source file; keep `audit.log` out of tracked git history.

---

## Detailed Verification Ledger

### 1. Pinned Artifact Integrity & Permissions (Start == End == Pinned)

Directory `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/track4_obl_gpu_bench` verified `0555` (`dr-xr-xr-x`). All files verified via `stat -c "%a %F %s %n"`, `sha256sum -c SHA256SUMS`, and explicit `sha256sum`:

| Artifact | Mode | Pinned & Observed SHA-256 | Match |
|---|---:|---|---|
| `track4_obl_gpu_bench` | `0555` | `add33573e6abac23c1fd5e188f7087794d21832fa1c944cd5862780dee7e2398` | OK |
| `obl_tp2_page_router.hpp` | `0444` | `6570d56b5559a2ddc7acc6edca7f860b7669c84a8aa873f7a040e769accd0720` | OK |
| `obl_tp2_verifier.hpp` | `0444` | `33ba440bc6e1559f11f2b775d5c62bdb4644c75bc5df493324d31be4f554f96d` | OK |
| `track4_obl_gpu_spec.hpp` | `0444` | `715eb8091f80e15ee870408c68b4277e3756d791b734d0109ff80d90294c7ae0` | OK |
| `track4_obl_gpu_gfx1151.hip` | `0444` | `0e63de6260129ecde733c2b02e5072bdeb78b40bca79008e6d99aca8c484101c` | OK |
| `track4_obl_gpu_bench.hip` | `0444` | `729214dc588a959b2fdfbe134254bc080ffb01886447307607fb8a5e9cf0cd1b` | OK |
| `test_track4_obl_gpu.cpp` | `0444` | `24e84918a676c87e78b1dacd60678187ffbfae6de67972873d95126a412fa719` | OK |

### 2. Independent `gfx1151` ISA & `.kd` Audit

Command run on `/tmp/rev-micro18-a/track4_obl_gpu_bench` pinned to CPU 1:
`PATH="/usr/lib64/rocm/llvm/bin:$PATH" taskset -c 1 python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 /tmp/rev-micro18-a/track4_obl_gpu_bench`

- **Diff against `audit.log`:** Identical on all 7 kernel rows and summary counts (`{'kernels': 7, 'images': 1, 'wmma': 0, 'bpermute': 20, 'bfi': 12}`); only the binary path on the final summary line differs.
- **`.kd` descriptor decode** (verified offsets against `/usr/lib64/rocm/llvm/include/llvm/Support/AMDHSAKernelDescriptor.h`, `COMPUTE_PGM_RSRC1_OFFSET = 48`, `KERNEL_CODE_PROPERTIES_OFFSET = 56`):

| Kernel | VGPR | SGPR | LDS (B) | Priv (B) | Spills | FP64 | Barriers | `ieee` | `round32` | `denorm32` | `wave32` |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `g_contig_block_max_kernel` | 7 | 15 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 3 | 1 |
| `g_paged_block_max_kernel` | 5 | 21 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 3 | 1 |
| `sharded_softmax_fp32_kernel` | 26 | 23 | 72 | 0 | 0 | 0 | 3 | 1 | 0 | 3 | 1 |
| `sharded_softmax_bf16_kernel` | 26 | 23 | 72 | 0 | 0 | 0 | 3 | 1 | 0 | 3 | 1 |
| `sharded_softmax_reduce3_kernel` | 29 | 49 | 896 | 0 | 0 | 0 | 0 | 1 | 0 | 3 | 1 |
| `verify_soa_proposal_f64bits_kernel` | 19 | 18 | 0 | 0 | 0 | 0 | 0 | 1 | 0 | 3 | 1 |
| `bench_flush_kernel` | 7 | 14 | 1024 | 0 | 0 | 0 | 9 | 1 | 0 | 3 | 1 |

- **Disassembly checks:**
  - Zero FP64 instructions (`*f64*`), zero `scratch_*` instructions, zero `flat_*` instructions across all 7 kernels (3,734 lines of disassembly scanned by mnemonic).
  - `verify_soa_proposal_f64bits_kernel` (408 instructions): confirmed strictly integer `v_mad_u64_u32` / `v_bfi_b32` / `v_lshlrev_b64` / `v_lshrrev_b64` / `v_cmp_*_u64`, **0 FP64 instructions**, **0 LDS**, **0 scratch**.
  - `sharded_softmax_fp32_kernel` & `sharded_softmax_bf16_kernel`: 3 `s_barrier` instructions (`0x46bc`, `0x48f4`, `0x4ac4` in FP32), all CTA-uniformly reached; LDS offsets strictly in `[0..71]` (`sh_bad[8]` at `0..31`, `sh_val[8]` at `32..63`, `sh_row_bad` at `64`, `sh_max` at `68`). **FMA defect found at `0x497c` / `0x5588` (`v_fma_f32 v11, s7, v11, -v1`).**
  - `sharded_softmax_reduce3_kernel`: 896 B LDS holds per-lane `StreamAcceptSummary` (`v23 = tid * 28`, 32 lanes max, zero cross-lane sharing so 0 barriers is race-free).
  - `g_contig_block_max_kernel` & `g_paged_block_max_kernel`: `ds_swizzle_b32 offset:swizzle(SWAP,4)` + `v_max_u32_dpp quad_perm:[2,3,0,1]` + `v_mov_b32_dpp quad_perm:[1,0,3,2]`, zero LDS, zero barriers, 64-bit buffer offset math verified.

### 3. Math, Security, & Hardening Audit

- **Stage-1 hardening fixes (`diff -u` vs `/workspace/HaloMesh-DSpine-study-20261228/lab/track4-obl-tp2-proto-v2/`):**
  - `#1a` (`obl_tp2_page_router.hpp:1225-1255`): `entries.reserve` overflow-clamped to `scores.size()`; `start`/`end` widened to `uint64_t` in both loops. **VERIFIED.**
  - `#1b` (`obl_tp2_page_router.hpp:1124-1176`): All 3 frame headers, vector sizes, flags, and sentinels validated before `merged.reserve(total_valid_count)`. **VERIFIED.**
  - `#2` (`obl_tp2_page_router.hpp:507-524`): `acquire_reader` verifies `m.logical_page < st->pages.size() && st->pages[m.logical_page] == h` (with `PageHandle::operator==` defaulting across all 3 fields `owner, slot, generation`), blocking same-tenant unrelated sessions while allowing forked sessions. **VERIFIED.**
  - `#3` (`obl_tp2_verifier.hpp:453-512, 665-675, 1006-1012`): `RejectionRequest` reuses offset 12 for `rejected_draft_id` (wire size unchanged at `24 + V * 8`), validated in encode/decode and `Rank1ProposerHost::handle_rejection` against `d.draft_ids[req.step_j]`. **VERIFIED.**
  - `#4a` (`obl_tp2_page_router.hpp:384-388`): `fork_session` zeroes `out_binding = {}` at entry. **VERIFIED.**
  - `#4b` (`obl_tp2_verifier.hpp:44-118, 599-610, 718-736, 827-845, 921-939, 1074-1082`): Pre-allocated `FixedTokenBuffer`, `remaining() < needed` capacity check returning `EngineStatus::Capacity` in `validate_commit` on all 3 ranks, preserved through `verify_round`, infallible `noexcept` `commit_validated`. **VERIFIED.**
- **`g_paged_block_max_kernel` vs `g_contig_block_max_kernel`:** Tail mask at `L = 409,647` avoids reading tail padding (`tok < seq_len`) and avoids writing partial-tail block slots (`gb < total_blocks`); `owner >= 3`, `handle >= pool_pages`, `out_slot >= out_pages_cap` fail closed with `Invalid(1)`; `NaN`/`+inf` fail closed with `NonFinite(10)`; `-inf` maps to `0`, `+-0.0f` canonicalizes to `+0.0f`. **VERIFIED.**
- **Zero-FP64 binary64 helpers (`t4_f32_to_f64_bits`, `t4_f64_mul_rne_bits`, `t4_accept_token_f64bits`):** Exact algebraic & rounding verification + 17.79M adversarial checks (see below). **VERIFIED.**
- **Bench harness:** 64-bit buffer offsets everywhere; `0xA5` poison before every parity kernel launch; `hipGetLastError()` on every launch; CLI validation bounds `--reps <= 10000` (`> 0`), `--warmup <= 10000`, `--flush-mb` capped at `128`; interleaved AB/BA timing in `run_g_timing` and `run_softmax_timing`; static `kBudgetPhase1TotalBytes = 189.74 MiB` and `kBudgetPhase2TotalBytes = 160.01 MiB < 240 MiB`. (See Should-Fix #3, #4, #5 for minor gaps.)

### 4. Independent Host Tests & Adversarial Verification (CPU 1)

| Suite | Compiler / Flags | Result |
|---|---|---|
| `test_track4_obl_gpu.cpp` | `g++ 16.2.1 -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off` (`ulimit -v 4194304`) | Exit 0, `7,142,279` checks PASSED |
| `test_track4_obl_gpu.cpp` | `clang++ 23.1.8 -std=c++20 -O1 -g ... -fsanitize=undefined -fno-sanitize-recover=all` | Exit 0, `7,142,279` checks PASSED |
| `test_track4_obl_gpu.cpp` | `clang++ 23.1.8 -std=c++20 -O1 -g ... -fsanitize=address,undefined -fno-sanitize-recover=all` (`detect_leaks=1:halt_on_error=1`) | Exit 0, `7,142,279` checks PASSED, 0 leaks |
| `test_track4_obl_gpu.cpp` | GCC & Clang `-Wpedantic -Wshadow -Wsign-conversion -Wcast-qual -Wundef -Werror -fsyntax-only` | Exit 0, 0 warnings |
| Independent `adv_test.cpp` | GCC `-O2` strict FP & Clang ASan+UBSan (`detect_leaks=1:halt_on_error=1`) | Exit 0, `17,791,262` checks PASSED: exhaustive `16,777,214` binary32 subnormals in `t4_f32_to_f64_bits`; exact ties-to-even, sticky bit 0, subnormal-to-normal carry (`0x000FFFFFFFFFFFFF -> DBL_MIN`), `shift=53..128` sweep, overflow, and 1M random pairs in `t4_f64_mul_rne_bits`; full `5,832`-case `18^3` Cartesian product of `t4_accept_token_f64bits` vs `accept_token`; `target_id = 131072 >= V` fail-closed `Invalid(1)`; plus live repro of Blocking #1 (FMA abort) and Should-Fix #1 (precedence downgrade) |

### 5. Binary Hygiene & Static Red-Flag Scans

- **`readelf -h`:** ELF64 x86-64 PIE (`DYN`).
- **`readelf -d` / `ldd`:** Only 5 `NEEDED` libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`); zero `RPATH`/`RUNPATH`; zero unintended dependencies.
- **`strings -a` privacy/secret scan on binary:** `BINARY_STRINGS_CLEAN` (zero `/home/user/`, `/Users/`, `/tmp/`, emails, private IPs, or secrets).
- **`perf_redflag_scan.py` (97 hits across 6 source files):**
  - `obl_tp2_page_router.hpp` `HIGH DEBUG_BUILD` (1): **False positive** (comment text `// Reference replicated-G ...`).
  - `track4_obl_gpu_gfx1151.hip` `CHECK ATOMIC_OR_VOLATILE` (2): **Justified** (`atomicCAS` in `reject_err`, cold error path only).
  - `track4_obl_gpu_gfx1151.hip` `CHECK BARRIER_ADDED` (1): **Justified** (non-HIPCC `__syncthreads()` fallback; HIP builds use `__work_group_barrier`).
  - `track4_obl_gpu_bench.hip` `HIGH BLOCKING_COPY` (2), `HIGH HOST_SYNC` (7), `CHECK ALLOC_IN_PATH` (3), `CHECK FP64_IN_KERNEL` (29), `CHECK LOGGING_IN_PATH` (43): **Justified / False positive** (host-only benchmark harness, `double` host oracle, and setup/readback outside `hipEventRecord` timed intervals; zero FP64 in device ISA).
  - `test_track4_obl_gpu.cpp` `CHECK LOGGING_IN_PATH` (9): **Justified** (host test runner output).
- **`ml_redflag_scan.py` (26 hits across 6 source files):**
  - `obl_tp2_page_router.hpp` (1), `obl_tp2_verifier.hpp` (23), `track4_obl_gpu_spec.hpp` (1) `CHECK NAN_MASK`: **False positive** (these are fail-closed non-finite detectors returning `NonFinite`/`Protocol`, never `nan_to_num` masking).
  - `test_track4_obl_gpu.cpp` (1) `CHECK SUBSET`: **False positive** (`printf` format string `limit=240.00 MiB`).
- **`find_litter.py --all`:** 0 candidates in all 6 C++ / HIP source files (the 4 hits in `/tmp/rev-micro18-a` were only `audit.log`, `audit_independent.log`, `REPORT.md`, and the empty host offload bundle extracted into `/tmp`).

---

## Security Coverage Notes

- **Audit depth:** Pre-deploy Stage 4 review covering all 7 compiled kernels, 6 source files, CLI argument parsing (`parse_options`), router session/page isolation, verifier 3-rank commit/rejection codecs, memory budget bounds (`< 240 MiB`), and binary ELF hygiene.
- **Entry points reviewed:** 100% (all 7 GPU kernels, all 6 host launchers, CLI `main`/`parse_options`, router public API, verifier codecs & `verify_round`).
- **Skipped/Out of scope:** Live GPU hardware execution, `hipcc` compilation, RDMA `libibverbs`, NVMe `io_uring`, and `hw-runs/` (forbidden by containment rules).

---

## Next Steps Before Re-Review

1. Patch `track4_obl_gpu_gfx1151.hip` (add `#pragma clang fp contract(off)` in `sharded_softmax_partial_impl`, unify error-rank merging, add kernel-entry bounds check on `num_streams`/`k_draft`), `track4_obl_gpu_spec.hpp` (unify error-rank merging + `-0.0` guard), and `track4_obl_gpu_bench.hip` (add `-ffp-contract=off` to build command, add sharp-peak `30.0f`/`12.0f` and `target_id >= V` parity tests, explicit sync before freeing `d_shard`, pre-alloc `MemTracker::add`, and softmax min/max spread).
2. Recompile `track4_obl_gpu_bench` on the build host with `-ffp-contract=off` and re-run `audit_isa.py -v gfx1151` + `llvm-objdump` to verify `v_mul_f32` + `v_sub_f32` replaces `v_fma_f32` in `sharded_softmax_fp32_kernel` and `sharded_softmax_bf16_kernel`.
3. Re-pin SHA-256 checksums and submit the updated artifact for Stage 4 re-review (fix invalidates prior sign-off).
