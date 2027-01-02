# flash_combined_layer_v4

## Result

Implemented `flash_combined_layer_v4` on top of the approved
`flash_combined_layer_v3` contract, with two upgrades:

1. **40-CU Split-K FlashDecoding for `M=1` DSA (`U=2048`)**: Arm B `M=1` now
   launches `dsa_m1_splitk_attn_kernel` (grid `(2, 20) = 40` CTAs of 256
   threads) followed by `dsa_m1_splitk_merge_kernel` instead of the legacy 1-CU
   `dsa_m1_kernel`. The M=1 path uses the same 16-lane DPP dot tree,
   `splitk_exp`/`splitk_step`/`splitk_combine` arithmetic, deterministic
   `split_bounds` weighting (`2*popcount(mask)+1`) and left-fold split merge as
   `dsa_m4_splitk`. Arm A `M=1` still runs the legacy `dsa_m1_kernel` as the
   honest baseline.
2. **Arm B `W1` switched to `w1_relu2_fused_v2`**: Arm B launches
   `w1fused_v2::w1_launch_fused` (0 `ds_bpermute`, 42 VGPRs in the approved v2
   build). Arm A remains on the untouched `w1fused::w1_launch_unfused` v1
   baseline with no dead bitmask-build launch.

No `hipcc`, GPU execution, SSH/SCP, model weights, or tracked/global edits were
used in this environment. Host verification was run pinned to CPU 10 and passed
under GCC 16.2.1, Clang 23.1.8, and Clang 23.1.8 UBSan with byte-identical
stdout ending in `HOST_TESTS_PASS`.

The prior v3 silicon baseline cited in the task brief (`M=4` 40-layer
`2.55x-4.67x`, `M=1` `1.16x-1.20x`, `M=1` DSA legacy `2.525 ms`, `M=4` Split-K
DSA `0.112 ms`) is a parent measurement, not re-measured here. The exact build
command below is ready for the real-silicon parity and timing gate.

## Files and SHA-256

| File | SHA-256 |
|---|---|
| `flash_combined_layer_v4_spec.hpp` | `83dc7343c7005c5bd6c8035757858071eac6d48fb7a6e75e768b83ce469222c1` |
| `flash_combined_layer_v4_gfx1151.hip` | `2738857bd7ed2f09ebb19fb70ea247ce259997a5950c263dd33f9ce991fdd66d` |
| `flash_combined_layer_v4_bench.hip` | `ac40151bbd2f0b42548639a1c472c070b5714128cedad4908c98cfda2f6493e9` |
| `test_flash_combined_layer_v4.cpp` | `170c798c3dc4179c2763e6aab6f86aab061937a5e7fabd9a213faf033b8e9fef` |

`REPORT.md` cannot embed its own digest; its SHA-256 is reported in the final
handoff message.

## Implementation notes

### M=1 Split-K DSA

- `flash_combined_layer_v4_gfx1151.hip` adds:
  - `dsa_m1_splitk_attn_kernel<Row>`: grid `(H/16, S) = (2, 20)` at `U=2048`,
    block 256 threads = 8 waves. Each wave owns two heads (one per 16-lane row)
    of the single token, so each CTA covers 16 heads x 1 token. It loads the
    same `kTile=8` F32-decoded K/V tiles into LDS and runs the same DPP dot
    reduction and `splitk_step`/`splitk_combine` update sequence as
    `dsa_m4_splitk_attn_kernel`. Split states are laid out
    `[split * H + head]`; counts are `[split]`.
  - `merge_body_m1<CHECK_COUNTS>` plus `dsa_m1_splitk_merge_kernel` and
    `dsa_m1_cp3_merge_kernel`: the same left-fold merge (`P0..P(S-1)`) as the
    M=4 merge kernel, over `H=32` head states with 128 threads per head
    (4 waves, 2 contiguous dims per lane). `CHECK_COUNTS` validates each split
    count and the total `<= K`; the CP3 variant merges 3 rank states.
  - Host launch wrappers `launch_dsa_m1_splitk_attn`,
    `launch_dsa_m1_splitk_merge`, `launch_dsa_m1_cp3_merge`.
- `flash_combined_layer_v4_spec.hpp` adds the matching host contract:
  `dsa_m1_plan_valid`, `dsa_m1_splitk_attn_emu`, `dsa_m1_splitk_merge_emu`,
  and `dsa_m1_splitk_emu`.
- `A32Schedule` adds `m1_splitk_plan(...)` and `m1_splitk(...)`.
  `m1_splitk_plan` derives each `(rank, token)` M=1 plan and fixed cuts from
  the M=4 union plan's `split_bounds` result, preserving the exact per-token
  split membership and left-fold merge order. `m1_splitk` runs the M=1 Split-K
  emulator per rank/token and then the 3-rank CP3 merge.
- Layer `M=1` A32 canonical identity is bit-exact (`M1_M4_diffs = 0`,
  `M1SplitK_M4_diffs = 0`, `GPU_M1_diffs = 0`, `GPU_M4_diffs = 0`).
- Layer `U=2048` M=1 uses `split_bounds(plan_m1, kDsaSplits)` with single-token
  mask `1` (weight 3); the M=4 union plan at `U=2048` has mask `0xF` (weight 9),
  so four of the 19 internal boundaries differ by one row. The bench parity
  gate therefore verifies Arm B M=1 bit-exactly against its M=1 Split-K host
  reference (output, split states, merged states, counts) and within `2e-5`
  of the legacy serial M=1 reference. The host test also verifies that M=1 and
  M=4 Split-K produce bit-identical split states, merged states, counts and
  output when given identical fixed split bounds (`U=128`), and runs the full
  production `U=2048` M=1 accuracy check against the legacy serial reference.
- Memory: M=1 reuses the existing `kDsaTotalBytes` allocations because
  `S*H <= S*N`, `S <= S*M`, `H <= N`, and `H*D <= N*D`. The explicit budget is
  unchanged at `234.66 MiB < 240 MiB` (and `< 256 MiB`).

### W1 v2 swap

- Arm B `launch_layer_body` now calls `w1fused_v2::w1_launch_fused` using the
  shared 320-byte route buffer, with compile-time `static_assert`s proving the
  v1 and v2 `CompactRouteEntry`/`CompactRouteTable` size, alignment and field
  offsets are identical.
- Arm A still calls `w1fused::w1_launch_unfused` and performs no bitmask-build
  launch or bridge work.
- The host suite verifies:
  - exhaustive 4096 `(scale, nibble)` decode parity between v1 and v2,
    including scales `0, 253, 254, 255`, nibble `8 -> +0`, the VALU decode, and
    fast-path multiply;
  - deterministic activation parity (`tanh` and squared-ReLU clamp) across
    special values and a 4096-point grid;
  - full-geometry host oracle parity at `M=4` (`U=10`) and `M=1` (`U=10`):
    zero mid/active/force diffs between `w1_reference_config` and
    `w1_v2_reference_config`.

### Preserved v3 Stage-4 hardening

- `sat_add_u32` wraps every multi-term diff sum in `capture_arm` and
  `ab_direct_diff`, including the new M=1 Split-K output/split/merged/count
  comparisons and count-mismatch sentinel path. `test_sat_add_u32` and the
  existing `test_bridge_glist_prefix` combined-sum assertions cover the helper.
- `bridge_glists` comparison remains prefix-only after validating every count
  against the reference and `G`.
- `poison_parity_outputs` is called before both parity arms and before both
  the M=4 and M=1 GPU A32 probe runs.
- Arm A has zero dead bitmask-build launches and Arm A W1 stays the v1
  unfused baseline.
- `parse_args` rejects empty values via `end == val` and enforces all bounds.
- `RESULT` reports `a_min/a_max/b_min/b_max` spread fields.
- `< 240 MiB` and `< 256 MiB` `static_assert`s and the budget check remain.
- One intentional parity-gate adjustment: `run_parity_config`'s
  `compare_mixer` is now true only for GDP layers. DSA `M=1` Arm A (legacy
  serial dot/exp) vs Arm B (Split-K DPP tree/1-ulp exp) differs numerically
  within `2e-5`, exactly like DSA `M=4`; each arm is still bit-exact against
  its own canonical mixer reference and all non-mixer arm vectors remain
  bit-exact.

## Exact build commands

Define `STUDY_ROOT` as the read-only include root containing the shared
subdirectories `bf12_csr`, `dsa_m4_splitk`, `gdp_m4`, `relu2_w2_v3`,
`bf16_relu2_w2_v2`, `w1_relu2_fused`, and `w1_relu2_fused_v2`; run from this
deliverable directory.

```bash
hipcc -O3 -DNDEBUG -std=c++20 -Wall -Wextra -Werror -ffp-contract=off \
  -fno-fast-math -fno-gpu-flush-denormals-to-zero \
  -Xclang -fdenormal-fp-math-f32=ieee -mno-wavefrontsize64 \
  -fhip-fp32-correctly-rounded-divide-sqrt \
  --offload-arch=gfx1151 \
  -I"$STUDY_ROOT" -I. \
  -o flash_combined_layer_v4_bench flash_combined_layer_v4_bench.hip \
  -lamdhip64
```

Host test builds used for verification (CPU 10, exact required flags):

```bash
g++ -O3 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
  -I. -I"$STUDY_ROOT" test_flash_combined_layer_v4.cpp -o test_gcc
clang++ -O3 -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
  -fdenormal-fp-math=ieee -I. -I"$STUDY_ROOT" test_flash_combined_layer_v4.cpp -o test_clang
clang++ -O1 -g -std=c++20 -Wall -Wextra -Werror -ffp-contract=off -fno-fast-math \
  -fdenormal-fp-math=ieee -fsanitize=undefined -fno-sanitize-recover=all \
  -fno-omit-frame-pointer -I. -I"$STUDY_ROOT" \
  test_flash_combined_layer_v4.cpp -o test_ubsan
```

## Verification run here

Host test stdout was byte-identical across GCC 16.2.1, Clang 23.1.8 and
Clang 23.1.8 UBSan (`cmp` clean, exit 0 for all three):

```text
FLASH_COMBINED_LAYER_HOST_TESTS
BUDGET gpu_bytes=212508120 host_bound=33554432 total_bytes=246062552 total_mib=234.66
QO lut_head=122 inv130=15 layout_bytes=47624448 csr=1 small_raw_pk_diffs=0
W1W2 U=10 zeros=86400 active_pop=2400 w2_hash=d72f2fc591e4269d bridge_mismatch=0 underflow_groups=4
W1_V2_ORACLE M=4 mid_diffs=0 active_diffs=0 force_diffs=0 hash=a5800b1c0dd1c943
W1_V2_ORACLE M=1 mid_diffs=0 active_diffs=0 force_diffs=0 hash=e2821fa00a27b42f
W1_V2_PARITY decode_pairs=4096 nib_mismatches=0 weight_mismatches=0 fast_mismatches=0 act_mismatches=0 act_hash=7cfc8d1a5b2754e9
SAT_ADD simple=1 overflow=1 sentinel=1 combined=bridge_prefix
BRIDGE_PREFIX poisoned_tail=0 stale_tail=0 corrupted_prefix=1 count_mismatch=1 count_gt_G=1 combined_count_plus=4294967295 combined_count_minus=4294967295 combined_poison=4294967295
SHARED_W2 active=365 zeros=2067 hash=5528ce742625c028 sample_rows=4 parity=0
RESIDUAL hash=17a2dc6deaac2b45 negative_control=1
M1_SPLITK U2048 b1=103 b3=307 b10=1024 b20=2048 U128 out_diffs=0 split_diffs=0 merged_diffs=0 count_diffs=0 U2048_legacy_ok=1 hash=a4857a1af2036bae u2048_hash=385531bae87cac0d
A32 dense=0 M1_M4_diffs=0 M1SplitK_M4_diffs=0 hash=2dc8fe567a0772d4
A32 dense=1 M1_M4_diffs=0 M1SplitK_M4_diffs=0 hash=364a716c96ae58e6
GDP h=4 M1_M4_diffs=0 hash=7c0a889594cf466e
HOST_TESTS_PASS
```

Additional checks:

- Mock-HIP host-path syntax check of `flash_combined_layer_v4_gfx1151.hip` and
  `flash_combined_layer_v4_bench.hip` with `clang++ -x c++ -std=c++20
  -fsyntax-only -D__HIPCC__ -Wall -Wextra -Werror` on CPU 10:
  `MOCK_HIP_SYNTAX_PASS`. This checks host-side parsing, kernel launch
  argument types/counts and template instantiation; it is not a substitute for
  the `hipcc` device build.
- `ml_redflag_scan.py --files ...`: 7 `CHECK` hits, 0 `HIGH`:
  - `NAN_MASK` (3 hits): fail-closed `std::isfinite` / `finite_bits` checks on
    test outputs and copied v3 device error paths. False positive.
  - `SEED` (4 hits): deterministic fixture hashes in copied v3 contract code
    and test input generation. Justified: single deterministic fixture, no
    seed sweep or cherry-picking.
- `perf_redflag_scan.py --files flash_combined_layer_v4_bench.hip`: all hits
  are pre-existing v3 host-side logging, host `double` timing math, host
  sync/copy setup, parity capture and `-DNDEBUG` build-comment patterns outside
  the timed kernel path. No new hot-path sync, block copy, logging, FP64 device
  math or fallback was added; the new M=1 kernels use only FP32 operations.
- `find_litter.py .`: 0 candidates.
- Containment: only untracked `work/flash-combined-layer-v4/` was written;
  `git status --short` shows only `?? work/`; no tracked files or global config
  changed. PII/path scan over all delivered sources found no home-directory
  paths or PII strings. Scratch directories/files under the temporary
  filesystem created for verification were removed before handoff.
