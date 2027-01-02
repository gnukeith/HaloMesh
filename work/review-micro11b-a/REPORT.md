# Stage 4 Independent Pre-Deploy Re-Review Report (Reviewer A, an independent reviewer)

- **Target:** `flash_combined_layer_v2/flash_combined_layer_bench` (`LD-DEC13`, re-review of `LN-REV-MICRO11` fixes)
- **Pinned artifact directory (read-only):** `/workspace/HaloMesh-DSpine-study-20261228/research128/flash/round-aa-cross/flash_combined_layer_v2/`
- **Verdict:** **`BLOCK`**

## What this change does
`flash_combined_layer_v2` keeps `flash_combined_layer_spec.hpp` and `flash_combined_layer_gfx1151.hip` byte-identical to v1 and modifies `flash_combined_layer_bench.hip` (plus adds a host prefix test in `test_flash_combined_layer.cpp`) to close the three `LN-REV-MICRO11` blockers: prefix-only `bridge_glists` parity checking, removing the unused `w1_launch_bitmask_build` from dense Arm A, and `0xFF`-poisoning all layer output/intermediate buffers before parity and A32 probe runs. It also tightens `parse_args` to reject empty strings and adds `a_min`/`a_max`/`b_min`/`b_max` spread fields to `RESULT` lines.

## Changes and why
| File | What changed | Why | Status |
|---|---|---|---|
| `flash_combined_layer_spec.hpp` | Byte-identical to v1 (`cmp` exit 0) | Keep spec contract pinned | PASS |
| `flash_combined_layer_gfx1151.hip` | Byte-identical to v1 (`cmp` exit 0) | Keep device kernels pinned | PASS |
| `flash_combined_layer_bench.hip` | Prefix check on `bridge_glists` with `cnt == ref_cnt && cnt <= G` (`lines 1075-1097`) | Close Blocker #1 | **BLOCK** (32-bit wraparound hides single-lane count mismatch) |
| `flash_combined_layer_bench.hip` | Removed `w1_launch_bitmask_build` from Arm A (`lines 788-804`), gated `w1_masks` check to Arm B (`lines 1045-1057`), dropped `active`/`force` from `ArmData`/`ab_direct_diff` | Close Blocker #2 | PASS |
| `flash_combined_layer_bench.hip` | Added `poison_parity_outputs` (`lines 360-386`) before Arm A, Arm B (`lines 1166, 1171`), and each A32 `dense` pass with `dsa_q` re-upload (`lines 1220-1222`) | Close Blocker #3 | PASS |
| `flash_combined_layer_bench.hip` | Added `end == val` check in `parse_args` (`line 140`) and `a_min`/`a_max`/`b_min`/`b_max` in `RESULT` (`lines 1521-1559`) | Reject empty CLI args and report timing spread | PASS |
| `test_flash_combined_layer.cpp` | Added `bridge_glist_prefix_diff` and `test_bridge_glist_prefix` (`lines 297-372`) | Unit-test prefix-only diff contract | PASS (runs clean, but did not test the `df.bridge` sum expression) |

## Verdict
**BLOCK.** Do not deploy `flash_combined_layer_v2/flash_combined_layer_bench` (`07070c80b8cc9a5bf4f5e93f15fa47ecb5d9d76ad1fe2409c342fe38351ea5b7`). Blockers #2 and #3, `parse_args`, `RESULT` spread, ISA audit, binary hygiene, and host tests all pass, but the Blocker #1 fix in `capture_arm` introduces a `uint32_t` wraparound bug that turns any single-lane `bridge_counts` corruption (including an out-of-range or poisoned `0xFFFF` count) with intact `bridge_masks` into `df.bridge == 0u` (`PASS`). Fix the 4-line addition, add a combined-sum regression assertion to `test_bridge_glist_prefix`, rebuild, re-audit ISA/SHAs, and re-review.

## Blocking Findings

### 1. `flash_combined_layer_bench.hip:1079-1097`: `uint32_t` wraparound turns single-lane `bridge_counts` failure (`gl_diff = 0xFFFFFFFFu`) into `df.bridge == 0u` (PASS)

- **Evidence level:** Level 4 (verified in source, verified in compiled binary x86-64 disassembly, and reproduced with compiled C++ test).
- **Root cause:** In `capture_arm` (`flash_combined_layer_bench.hip:1079-1097`):
  ```cpp
  uint32_t gl_diff = 0u;
  for (size_t z = 0u; z < fc::kExpertUnion; ++z) {
      for (size_t j = 0u; j < 32u; ++j) {
          const size_t lane = z * 32u + j;
          const size_t cnt = out.bridge_counts[lane];
          const size_t ref_cnt = bc_ref[lane];
          if (cnt != ref_cnt || cnt > G) {
              gl_diff = 0xFFFFFFFFu;
              break;
          }
          ...
      }
      if (gl_diff == 0xFFFFFFFFu) break;
  }
  df.bridge = vec_diff(out.bridge_masks, bm_ref) +
              vec_diff(out.bridge_counts, bc_ref) + gl_diff;
  ```
  All three summands are `uint32_t`. The compiled binary (`objdump -dC`) emits wrapping 32-bit `add` instructions directly into `df.bridge` (offset `0x18` of `ArmDiffs`):
  ```text
  6d95d: bf ff ff ff ff    mov $0xffffffff,%edi      # gl_diff = 0xFFFFFFFFu
  ...
  6daf3: 01 f9             add %edi,%ecx             # vec_diff(masks) + gl_diff
  6daf5: 01 f1             add %esi,%ecx             # + vec_diff(counts)
  6daff: 89 48 18          mov %ecx,0x18(%rax)       # df.bridge
  ```
- **Failure scenario:** Whenever `out.bridge_masks` matches `bm_ref` (`vec_diff == 0u`) and **exactly one lane** has a wrong count (`cnt != ref_cnt`, e.g., `cnt = ref_cnt + 1`, `cnt = ref_cnt - 1`, or a poisoned/unwritten `cnt = 0xFFFF > G`), `vec_diff(out.bridge_counts, bc_ref)` returns `1u` and the prefix loop sets `gl_diff = 0xFFFFFFFFu`. Their unsigned 32-bit sum wraps modulo 2^32: `0u + 1u + 0xFFFFFFFFu == 0u`, so `df.bridge` is stored as `0u` and `ArmDiffs::ok()` treats the bridge check as `PASS`.
  - Concrete end-to-end false pass: at 85% to 95% sparsity, if `v3_bridge_kernel` increments one lane's `counts[lane]` to `ref_cnt + 1` with an extra group whose neuron has `mid == +0.0f` and finite weights, `fma(w, +0.0f, acc)` preserves `slot_out` and `layer_out` bit-for-bit, so the entire parity gate prints `PARITY arm=B ... bridge=0 ... verdict=PASS` and `BENCH_VERDICT PASS` on a broken bridge kernel.
  - Even when a single lane fails to store `counts[lane]` and leaves `0xFFFF` from `poison_parity_outputs` behind, `df.bridge` wraps to `0u` instead of flagging the bridge failure.
- **Repro output (GCC `-O3 -std=c++20`, exact `vec_diff` + `capture_arm` loop):**
  ```text
  bad_cnt=6 m_diff=0 c_diff=1 gl_diff=0xffffffff -> df.bridge=0
  bad_cnt=4 m_diff=0 c_diff=1 gl_diff=0xffffffff -> df.bridge=0
  bad_cnt=65535 m_diff=0 c_diff=1 gl_diff=0xffffffff -> df.bridge=0
  ```
- **Why host tests missed it:** `test_bridge_glist_prefix()` in `test_flash_combined_layer.cpp:355-370` asserts `bridge_glist_prefix_diff(...) == 0xFFFFFFFFu` in isolation without combining it with `vec_diff(masks) + vec_diff(counts)` as `capture_arm` does.
- **Suggested fix:** Never add a `0xFFFFFFFFu` sentinel into a `uint32_t` sum. Guard the sentinel explicitly (or use a saturating `sat_add_u32` helper):
  ```cpp
  const uint32_t m_diff = vec_diff(out.bridge_masks, bm_ref);
  const uint32_t c_diff = vec_diff(out.bridge_counts, bc_ref);
  df.bridge = (m_diff == 0xFFFFFFFFu || c_diff == 0xFFFFFFFFu ||
               gl_diff == 0xFFFFFFFFu)
                  ? 0xFFFFFFFFu
                  : (m_diff + c_diff + gl_diff);
  ```
  (Since `m_diff <= 750`, `c_diff <= 320`, and `gl_diff <= 24000`, the non-sentinel sum is bounded by `25070 << UINT32_MAX` and cannot overflow.) Also add a case in `test_bridge_glist_prefix()` checking the combined `df.bridge` expression when `m_diff == 0` and `c_diff == 1` (`cnt = ref_cnt + 1`, `cnt = ref_cnt - 1`, and `cnt = 0xFFFF`).

## Should Fix (Non-Blocking)
1. **`flash_combined_layer_bench.hip:992` (`capture_arm`, DSA Split-K counts size check):**
   `if (counts.size() != dref->h_counts.size()) { md += 0xFFFFFFFFu; }` has the same `+= 0xFFFFFFFFu` wraparound hazard if `md == 1u`. It is currently unreachable because both vectors have length `kDsaSplits * dsa::M`, so it is non-blocking, but replace `md += 0xFFFFFFFFu;` with `md = 0xFFFFFFFFu;` (or use the same `sat_add_u32` helper across `capture_arm`) while fixing Blocking #1.

## Detailed Checklist Verification

### 1. Pinned Artifact Integrity (Start & End SHA-256 + Modes + Byte-Identity)
All target files are regular files (no symlinks). `sha256sum -c SHA256SUMS` returned `OK` for all 4 tracked artifacts, and start/end SHA-256 digests matched identically:

| File | Mode | Size (B) | Expected SHA-256 | Start & End SHA-256 | Status |
|---|---:|---:|---|---|---|
| `flash_combined_layer_bench` | `0555` | 599,512 | `07070c80b8cc9a5bf4f5e93f15fa47ecb5d9d76ad1fe2409c342fe38351ea5b7` | Match (start & end) | PASS |
| `flash_combined_layer_spec.hpp` | `0644` | 36,436 | `4eef1d0f9335c0399542485ee6c9d93a457b4478ae202a60314f11bac230bbbe` | Match (start & end; `cmp` byte-identical to v1) | PASS |
| `flash_combined_layer_gfx1151.hip` | `0644` | 25,629 | `015d791859206675f81cba33341cc23acaf3015c77f42e75f0be225bf47fe8a0` | Match (start & end; `cmp` byte-identical to v1) | PASS |
| `flash_combined_layer_bench.hip` | `0644` | 68,690 | `f7a49a38cabaae5435b149ecb909c5c1c0a3c0981a5eb51786a98ef2fd6d78b5` | Match (start & end) | PASS |
| `test_flash_combined_layer.cpp` | `0644` | 24,285 | (unpinned) | `a30024a744b238c6616cbb5249abc07e3c26f3ee7bd56fd46136c8d8c8e02980` (unchanged) | Recorded |

### 2. ISA Audit & Binary Hygiene (`audit_isa.py`, `ldd`, `readelf`, `strings`)
- **ISA audit command (CPU 1):**
  `PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 .../flash_combined_layer_v2/flash_combined_layer_bench`
- **Result:** Exit 0. Exact match with `audit.log`:
  `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 44, 'images': 1, 'wmma': 0, 'bpermute': 415, 'bfi': 28}`.
- **ELF dynamic links (`ldd`, `readelf -d`):** Only standard system libraries (`libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6`); zero `RPATH`/`RUNPATH`.
- **Debug sections (`readelf -p .debug_str -p .debug_line_str`):** Only glibc startup (`atexit.c` from `/usr/src/debug/glibc-2.44-2.fc45.x86_64/stdlib`); zero user build paths.
- **PII / path hygiene (`strings -a` on binary + `grep -rnE` on v2 sources):** Zero `/home/`, username, `Users/`, or private IP strings (`192.168.*`, `100.*`, `10.*`).
- **Binary matches v2 source:** Verified `a_min=%.5f a_max=%.5f b_min=%.5f b_max=%.5f` in binary strings, `end == val` check in `main` (`0x5cfcb`), zero calls to `w1_bitmask_build` anywhere in the binary, and all 3 calls to `poison_parity_outputs` (`0x5fca8`, `0x64dcd`, `0x64e54`).

### 3. Prior `LN-REV-MICRO11` Blockers & Additional v2 Checks
- **Blocker #1 (`bridge_glists` prefix comparison):** **FAILED (see Blocking #1 above).** Prefix loop itself correctly checks `cnt != ref_cnt || cnt > G` and compares `[0 .. cnt - 1]`, ignoring poisoned tail `[cnt .. G - 1]`, but summing `gl_diff` (`0xFFFFFFFFu`) into `uint32_t df.bridge` wraps single-lane count mismatches back to `0u`.
- **Blocker #2 (remove `w1_launch_bitmask_build` from Arm A):** **CLOSED.** Removed from `launch_layer_body` (`lines 788-804`); `grep` confirms 0 occurrences in `flash_combined_layer_bench.hip` and `objdump -dC` confirms 0 calls anywhere in the binary. `w1_masks` verification runs only for `arm == kCombined` (`lines 1045-1057`), and `ArmData`/`ab_direct_diff` drop `active`/`force`. (Note: `w1_bitmask_build_kernel` remains among the 44 device kernels emitted only because the pinned upstream header `w1_relu2_fused_gfx1151.hip` defines it as a non-template `__global__` function; it is never launched.)
- **Blocker #3 (`poison_parity_outputs`):** **CLOSED.** Poisons all 23 device output/intermediate buffers with `0xFF` using exact allocated byte counts (`lines 360-386`, including `gdp_hist` as the tail of `gdp_state` in `kGdpStateBytes`). Audited all 6 upstream `.hip` kernel files to verify zero read-before-write hazards on poisoned buffers:
  - `bf12_csr_gfx1151.hip`, `prep_kernel`, `w1_relu2_fused_gfx1151.hip`, `relu2_w2_v3_gfx1151.hip`, `residual_add_kernel`: direct stores over full active ranges (`active_mask`/`force_mask` use direct `=`, not `atomicOr`).
  - `bf16_relu2_w2_v2_gfx1151.hip`: `build_active` directly stores `*count_ptr = base` (not `atomicAdd`), and `gated`/`capture_arm` read `shared_list` only over `[0 .. count - 1]`.
  - `dsa_m4_splitk_gfx1151.hip`: `dsa_m4_splitk_attn_kernel` unconditionally writes `{neg_inf, 0}`, zeroed `out[0..255]`, and `count = 0` even for empty splits (including A32 rank 1 splits 1 and 2).
  - `gdp_m4_gfx1151.hip`: `setup_arm` restores full `gdp_state` and `gdp_hist` (`gp.base.s` and `gp.base.hist`, matching `kGdpStateBytes`) after `poison_parity_outputs`.
  - `run_a32_probe` (`lines 1220-1222`, binary `0x5fca8` -> `0x5fcc4` -> `0x5fce5`): re-uploads full `d.dsa_q` (`0x20000` bytes = `kDsaQBytes`) and zeroes `d.errs` immediately after `poison_parity_outputs` before each `dense` pass.
  - Strictly outside timed/breakdown paths (`objdump -dC` confirms 0 calls in `timed_arm`, `breakdown_arm`, or `launch_layer_body`).
- **`parse_args` & `RESULT` spread:** **PASS.** `parse_args` rejects `""` and whitespace-only values via `end == val` (`line 140`, binary `0x5cfcb`). `RESULT` computes `std::minmax_element` on non-empty `a_ms`/`b_ms` (`args.reps >= 1`) and prints `a_min`, `a_max`, `b_min`, `b_max` with matching format specifiers (`lines 1521-1559`).

### 4. Red-Flag Scans (Perf & ML Integrity)
- **`perf_redflag_scan.py --files flash_combined_layer_bench.hip`:** 142 whole-file hits (65 `HIGH`, 77 `CHECK`).
  - Added v2 `HIGH` hits: 23 `BLOCKING_COPY` (`hipMemset` in `poison_parity_outputs`), 1 `BLOCKING_COPY` (`hipMemcpy(d.dsa_q)` in `run_a32_probe`). **Justified:** strictly outside timed/breakdown loops (parity setup only).
  - Pre-existing `HIGH` hits (`HOST_SYNC` in parity/flush/setup, `BLOCKING_COPY` in `read_dev`/uploads, `DEBUG_BUILD` matching `-DNDEBUG` comment): **Justified / False positive** (bench harness setup/readback and cold MALL flush; none inside `launch_layer_body`).
  - `CHECK` hits (`FP64_IN_KERNEL` on host `double` timing/sparsity vars, `LOGGING_IN_PATH` on host `printf`, `ALLOC_IN_PATH` in `alloc_all`, `WAVE64` in `-mno-wavefrontsize64` comment): **False positive** (all host code or comments; `audit_isa.py` confirms 0 FP64 and wave32 across all 44 device kernels).
- **`ml_redflag_scan.py --files flash_combined_layer_bench.hip test_flash_combined_layer.cpp`:** 3 `CHECK` hits (0 `HIGH`): 1 `SEED` (deterministic host unit test vector `test_flash_combined_layer.cpp:138`), 2 `NAN_MASK` (`require(std::isfinite(v))` assertions in `test_flash_combined_layer.cpp:391,486`). **Justified / False positive** (assertions fail-closed on non-finite values; no rows dropped or masked).

### 5. Host Unit Tests (`test_flash_combined_layer.cpp`, CPU 1)
Compiled and executed cleanly with zero warnings (`-Wall -Wextra -Werror -ffp-contract=off -fno-fast-math`) under GCC 16.2.1, Clang 23.1.8, and Clang 23.1.8 UBSan (`-fsanitize=undefined -fno-sanitize-recover=all`), producing byte-identical stdout across all three builds:
```text
FLASH_COMBINED_LAYER_HOST_TESTS
BUDGET gpu_bytes=212508120 host_bound=33554432 total_bytes=246062552 total_mib=234.66
QO lut_head=122 inv130=15 layout_bytes=47624448 csr=1 small_raw_pk_diffs=0
W1W2 U=10 zeros=86400 active_pop=2400 w2_hash=d72f2fc591e4269d bridge_mismatch=0 underflow_groups=4
BRIDGE_PREFIX poisoned_tail=0 stale_tail=0 corrupted_prefix=1 count_mismatch=1 count_gt_G=1
SHARED_W2 active=365 zeros=2067 hash=5528ce742625c028 sample_rows=4 parity=0
RESIDUAL hash=17a2dc6deaac2b45 negative_control=1
A32 dense=0 M1_M4_diffs=0 hash=2dc8fe567a0772d4
A32 dense=1 M1_M4_diffs=0 hash=364a716c96ae58e6
GDP h=4 M1_M4_diffs=0 hash=7c0a889594cf466e
HOST_TESTS_PASS
```

## Safe CLI Invocation (After Fixing Blocking #1, Rebuilding, and Re-Approving)
Do **not** deploy or run the current v2 binary (`07070c80b8cc9a5bf4f5e93f15fa47ecb5d9d76ad1fe2409c342fe38351ea5b7`). Once Blocking #1 is fixed in `flash_combined_layer_bench.hip`, the regression test is added to `test_flash_combined_layer.cpp`, the binary is rebuilt on the dev host, and Stage 4 re-review approves the new SHA-256, the safe compute-node invocation is:
```bash
./flash_combined_layer_bench --reps 10 --warmup 2 --flush-mb 64
```
(Valid bounds enforced by `parse_args`: `--reps 1..1000`, `--warmup 0..1000`, `--flush-mb 1..64`; peak explicit GPU + host budget is `234.66 MiB < 240 MiB`.)
