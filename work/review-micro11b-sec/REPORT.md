# Stage 4 Pre-Deploy Re-Review — Reviewer B: `flash_combined_layer_v2` (`LD-DEC13`, `LN-REV-MICRO11` fixes)

Verdict: **APPROVE** — no blocking findings, no SHA drift, all 3 `LN-REV-MICRO11` blockers fixed in `flash_combined_layer_bench.hip` only, spec + device header byte-identical to v1.

Containment: study dir and v1 dir read-only (no writes). No `ssh`/`scp`/`hipcc`/GPU run/`hw-runs/`. All compile/test/audit/CLI steps pinned `nice -n 19 ionice -c 3 taskset -c 4`. Scratch under `/tmp/halomesh/rev-micro11b` removed before exit.

## 1. Pinned artifacts: start == end SHA-256, mode, hygiene

| Artifact | Required SHA-256 | Start | End | Mode |
|---|---|---|---|---|
| `flash_combined_layer_bench` | `07070c80b8cc9a5bf4f5e93f15fa47ecb5d9d76ad1fe2409c342fe38351ea5b7` | match | match | `0555` |
| `flash_combined_layer_spec.hpp` | `4eef1d0f9335c0399542485ee6c9d93a457b4478ae202a60314f11bac230bbbe` | match | match | `0644` |
| `flash_combined_layer_gfx1151.hip` | `015d791859206675f81cba33341cc23acaf3015c77f42e75f0be225bf47fe8a0` | match | match | `0644` |
| `flash_combined_layer_bench.hip` | `f7a49a38cabaae5435b149ecb909c5c1c0a3c0981a5eb51786a98ef2fd6d78b5` | match | match | `0644` |

`v2/SHA256SUMS` matches all 4 hashes. `diff -q` v1 vs v2: `flash_combined_layer_spec.hpp` rc=0, `flash_combined_layer_gfx1151.hip` rc=0 (byte-identical; v1 hashes `4eef...` / `015d...`). v1 `flash_combined_layer_bench.hip` was `b06c35f4...`, binary `19a006a1...` — v2 changes are bench-only.

### ISA audit (reproduced)
Command (CPU 4):
```
PATH="/usr/lib64/rocm/llvm/bin:/opt/rocm/bin:$PATH" nice -n 19 ionice -c 3 taskset -c 4 \
  python3 /workspace/HaloMesh-dspine2/kernels/tests/audit_isa.py -v gfx1151 \
  .../flash_combined_layer_v2/flash_combined_layer_bench
```
- rc=0; output is **byte-identical to stored `v2/audit.log`** (`diff -u` rc=0).
- Summary: `gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 44, 'images': 1, 'wmma': 0, 'bpermute': 415, 'bfi': 28}`.
- Table rows = 44; all expected combined + upstream kernels present, including `v3_bridge_kernel` (22 VGPR/42 SGPR/1028 LDS/3 BFI), `prep_kernel` (7/21), `residual_add_kernel` (12/23), split-K attn/merge/cp3, GDP, W1 fused/unfused/bitmask, W2 v3 dense/gated, shared v2.
- `w1fused::w1_bitmask_build_kernel` still compiled in image (22/32) but no longer launched from timed Arm A (`grep w1_launch_bitmask_build` in bench = 0 hits).

### Binary hygiene
- `file`: ELF 64-bit LSB PIE x86-64, dynamically linked, BuildID `7714f7ab...`, `with debug_info, not stripped` (non-blocking; no private paths).
- `ldd` clean: `libamdhip64.so.7`, `libstdc++.so.6`, `libm.so.6`, `libgcc_s.so.1`, `libc.so.6` (+ transitive HSA/DRM/elf/zstd/numa resolved in `/lib64`). `readelf -d` NEEDED list matches.
- `strings -a` private-path scan (`/home/`, `/root`, `/tmp/`, `user`, `10.x`, `192.168`, `halo`, `dspine`, `work/`): **0 hits**. Only source unit basename `flash_combined_layer_bench.hip`; HIP macro stringification embeds expressions (e.g. `hipMemset(d.bridge_glists, ...)`), normal and path-free.
- Binary confirms v2 features present: `a_min=%.5f a_max=%.5f b_min=%.5f b_max=%.5f`, `poison_parity_outputs` symbol.

## 2. Diff review v1 -> v2 `flash_combined_layer_bench.hip`

Only 10 hunks, all in-scope:
1. Header comments drop "standalone bitmask builder" from Arm A (type 1 + type 2). Cosmetic, matches code.
2. **CLI empty string**: `end == nullptr || end == val || *end != '\0' || v < 0 || v > 100000`. `end == val` rejects `""` (and all-digit-less input like `" "`, `"abc"`). Bounds per flag unchanged (`--reps 1..1000`, `--warmup 0..1000`, `--flush-mb 1..64`).
3. **`poison_parity_outputs(DeviceBuffers&)`**: memset 0xFF over all layer outputs/intermediates — `proj, latent, shared_in, dsa_q, mid, active_mask, force_mask, bridge_masks/counts/glists, slot_out, shared_partial, shared_out, layer_out, shared_list, shared_count, dsa_split/counts/merged/out/ranks, gdp_state (incl. hist tail), gdp_out`. Sizes match allocations/spec constants (`kGdpStateBytes` = state + hist, `gdp_hist` tail of same alloc; `kDsaQBytes = N*D*4`; `shared_list = kSharedK*4`; `shared_count = 4`). Inputs (`hid, keep_bits, route, qo_slot, shared_force, weights, dsa_kv/entries/bounds, a32_kv, gdp_cache/raw/norm`) intentionally not poisoned, so cached `ensure_config_gpu` uploads are not invalidated.
4. **Arm A dead builder removed** from `launch_layer_body` baseline branch: only `w1_launch_unfused` now (dense W2 v3 never reads masks, so no dependency). Arm B keeps `w1_launch_fused` -> bridge -> gated W2.
5. `ArmData::active/force` removed; `capture_arm` reads/compares `active_mask/force_mask` only for `arm == kCombined`; `ab_direct_diff` drops active/force. No dangling refs.
6. **Prefix-only `bridge_glists` check**: verifies `cnt == bc_ref[lane]` and `cnt <= G` (`G = relu2w2::kFlashRankBlocks[0] = 75`, consistent with `kFlashW2K = 2400`, `kBridgeGlistsBytes = U*32*75`) for every `z*32+j` lane, then compares `glists[lane*G + 0..cnt-1]` vs ref; count mismatch/overflow sets `0xFFFFFFFF`, plus existing full `vec_diff(counts, bc_ref)` and masks compare. Matches `v3_bridge_kernel` which only writes `list[0..cnt-1]` (tail untouched; `kNoExpert` branch zeroes all, cnt=0), and gated v3 W2 reads `list[i]` only `i<cnt`. No out-of-bounds indices (`lane*G+cnt <= bg`).
7. **Poison call sites**: `run_parity_config` before `setup_arm(kBaseline)` and before `setup_arm(kCombined)`; `run_a32_probe` inside `for (dense : {false,true})` before each pass. In A32 probe `dsa_q` upload moved to **after** poison (`hipMemset 0xFF` then `hipMemcpy d.dsa_q`, then errs memset); `a32_kv` not poisoned and uploaded once. Confirmed zero call sites inside `timed_arm` / `breakdown_arm` (grep: only lines 1166, 1171, 1220) — strictly outside timed loops.
8. New `RESULT` fields `a_min/a_max/b_min/b_max` via `minmax_element` on `a_ms/b_ms` (non-empty since reps>=1). No timing behavior change; warmup/AB/BA parity loop untouched.
9. No changes to `timed_arm`/`breakdown_arm` body, memory budget, kernel launches (other than removed Arm A builder), or A32/parity comparisons otherwise.

False-failure audit of poison vs unwritten gaps: QO/prep/GEMV write `M*N`/`M*H*D` exactly the captured prefixes; split-K attn/merge/cp3 write all states/counts (empty split writes `neg_inf/0` state + count 0; A32 tokens non-empty); M=1 legacy m1 captures match written `H*D`/`H` states; W1/W2 write active slot rows 10 (M=1) / 40 (M=4); shared_list tail not compared; unused M=4 tail bytes not read. No legitimate unwritten bytes are captured except the now-prefix-only glists tails.

## 3. Host test suite (`test_flash_combined_layer.cpp`) on CPU 4

Build flags (v1 recipe): `-std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror -D_GLIBCXX_ASSERTIONS -march=native`, includes `-I<round-aa-cross> -I<v2>`, `ulimit -v 1048576`.

- GCC 16.2.1: build rc=0, 0 stderr bytes; run rc=0.
- Clang 23.1.8: build rc=0, 0 stderr bytes; run rc=0.
- Clang 23.1.8 UBSan (`-O1 -g -fsanitize=undefined -fno-sanitize-recover=all`): build rc=0, 0 stderr; run rc=0.
- stdout byte-identical across all 3 (`cmp` rc=0), 790 bytes, SHA-256 `baaede36e602277fe4296ef63054e9342843eb7a9f4571c961dcfef9e85b3f03`.
- Includes new v2 test mirroring prefix contract: `BRIDGE_PREFIX poisoned_tail=0 stale_tail=0 corrupted_prefix=1 count_mismatch=1 count_gt_G=1` (poisoned/stale tail ignored, corrupted prefix caught, count mismatch and `cnt>G` rejected).
- Other lines unchanged from v1: BUDGET 212508120/33554432/234.66 MiB, QO, W1W2, SHARED_W2, RESIDUAL, A32 dense=0/1, GDP, `HOST_TESTS_PASS`.
- Extra: offline ROCm clang 22.0.0 `-x hip --offload-host-only` and `--offload-device-only --offload-arch=gfx1151` `-fsyntax-only` both rc=0 with 0 output bytes (no hipcc/GPU).

## 4. CLI behavior (actual v2 binary, CPU 4; parse-only, exits before HIP device calls)

| Args | rc | Output |
|---|---|---|
| `--reps ""` | 2 | `BENCH_ARG_BAD --reps=` |
| `--warmup ""` | 2 | `BENCH_ARG_BAD --warmup=` |
| `--flush-mb ""` | 2 | `BENCH_ARG_BAD --flush-mb=` |
| `--reps abc` | 2 | `BENCH_ARG_BAD --reps=abc` |
| `--reps " "` | 2 | `BENCH_ARG_BAD --reps= ` |
| `--reps +5abc` | 2 | `BENCH_ARG_BAD --reps=+5abc` |
| `--reps 0` / `--reps 1001` | 2 | `BENCH_ARG_BAD ... (1..1000)` |
| `--warmup 1001` | 2 | `BENCH_ARG_BAD ... (0..1000)` |
| `--flush-mb 0` / `65` | 2 | `BENCH_ARG_BAD ... (1..64)` |
| `--reps` (no value) | 2 | `BENCH_ARG_MISSING --reps` + usage |
| `--unknown 1` | 2 | `BENCH_ARG_UNKNOWN --unknown` |
| `--help` | 0 | usage |

Minor non-blocking: `strtol` still accepts leading whitespace (`--reps " 5"` -> 5) and `+5`; no security/contract impact.

## 5. Safe target invocation (dev-build / cluster node run)

```
# on the cluster node, from the staged v2 artifact directory
./flash_combined_layer_bench --reps 10 --warmup 2 --flush-mb 64
```

Quick smoke if desired: `./flash_combined_layer_bench --reps 3 --warmup 1 --flush-mb 64`. Pass criteria: exit 0, `BENCH_VERDICT PASS`, all `PARITY ... verdict=PASS` (arm A & B, M=4/1, s=.85/.90/.95), all `PARITY_AB ... diffs=0`, `A32 dense=0/1 ... verdict=PASS`, `SKIP layer=dsa M=1 U=8192 ...`, `RESULT` now includes `a_min/a_max/b_min/b_max`. Invalid args exit 2 (no GPU init); parity/timed errors exit 1.

## Non-blocking notes
- v1 `REPORT.md` prose still says Arm A includes standalone builder; v2 dir has no updated REPORT.md (out of pinned bench-only scope). Timing `w1` stage for A no longer includes builder as intended.
- Binary retains debug_info (599 KB, no PII/paths); acceptable for stage-4 artifact, can strip for shipping if desired.
- `--reps " 5"` whitespace tolerance from `strtol` (empty string is rejected as required).

## Recommended next step: **APPROVE Stage 4 deploy/run**
