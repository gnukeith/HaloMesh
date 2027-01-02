# D87 independent preliminary review: d04 Engram operand patch

## Verdict
Active-path arithmetic, layout and indexing survive host exhaustive and adversarial checks. No error-free mismatch was found between the patched producer/consumers and the stock `gemv`/`small_gemm`/`gemm` math. The patch is not ready to merge as-is: an existing GPU test breaks on null new buffers, the unused packed arm contains undefined shift behavior, the producer keeps a dead duplicate output write and a duplicate 1 MiB buffer, and no HIP compile, device parity or hardware speed/benefit exists yet. Evidence level is L1/L3 only.

## Inputs and artifacts
Read-only inputs used: cycle `d04/d04.patch` and `../reference-v8/kernels/`.
- `d04.patch` SHA256: `4fa5ded7763078fb2da671032a20e319af14b329ca18fdda1cd93c942d9ae7bb`
- Reference `hip/formats.hpp` SHA256: `345477d29bb5c3efbe6d4840e652ce84704443dda711e418a645ca72efadb666`
- Reference `runtime/tests/test_runtime.cpp` SHA256: `2642743b670dfabec3d2eb5c31335dc8701f1b3bdd1d4fae0be4a5c749eb0cfa`
- Patch applies cleanly to all 8 touched files (dry run and real apply in private scratch).
- Patched file checksums are in `work/d87/out/static.log` and `work/d87/out/patched_sha.txt`.
- Artifacts: `work/d87/PLAN.md`, `work/d87/detector.cpp`, `work/d87/run_detector.sh`, `work/d87/out/detector.log`, `work/d87/out/static.log`.
- Inputs were not modified.

## What the patch changes
- Producer `k_dequant_engram_operand` keeps the stock BF16 dequant output and additionally writes a pre-rounded operand plane (BF16 codes of `round_e4m3(expand(v) * inv)`) plus a one-byte biased exponent scale per 32-value group.
- `gemv` (M=1), `small_gemm` (M<=32) and `gemm` (M>32) gain an `Operand` template branch that reads the operand and scale planes instead of computing peak, `activation_scale`, `inverse_activation_scale` and `round_e4m3` per output tile.
- `apply_engram` takes the operand path only when no allgather and `tile.launch(cnt,true) == cnt`; padded clipped tiles use stock `dequant_engram_rows` plus `padded_projection`. Allgather and non-Engram callers are unchanged.
- Workspace adds `eng_operand` (1 MiB) and `eng_operand_scale` (16 KiB) per lane; prefix revocation scrubs both for both lanes; public API `hm_fp8_ue8m0_linear_operand_bf16` is added.

## Detector command and core results
Command: `work/d87/run_detector.sh` (rebuilds the patch in a private temp dir, compiles on host with `g++ -std=c++20 -O2 -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`, runs on core 9 under 512 MiB `ulimit -v`). Exit 0, 26,228,912 checks, 0 failures (`work/d87/out/detector.log`).

Verified on host against the stock formulas from reference `linear.hip` and `runtime_ops.hip`:
- 261,120 finite single-element group cases (all 65,536 BF16 codes in four strip positions for each of `gemv`, `small_gemm`, `gemm`) and 8,355,840 rounding comparisons: scales, inverses and rounded operand codes are bit-identical; all-zero group scale equals `operand_floor_byte()`.
- Exhaustive scale-byte range is exactly 105..247, every byte in that range is reachable, byte round-trip is bit-exact, and bytes 0/255 are unreachable for finite inputs. This confirms the header claim.
- 200,000 random groups over full 16-bit patterns: zero mismatches in reject condition, scale, inverse or operand rounding.
- All 254 finite E4M3FN encodings are emitted by `round_e4m3` over valid `(value, scale)` pairs; every emitted operand has zero low mantissa nibble and converts BF16 -> FP16 exactly. `round_e4m3` inputs were restricted to the valid |x*inv| <= 448 domain guaranteed by the group peak.
- Nonfinite inputs (Inf, qNaN, sNaN, NaN plus finite max mixes): reject condition matches stock for all three consumers in every tested group; 67 of 1,134 adversarial groups showed a different `small_gemm` scale while both paths had already latched an error (NaN in one 8-strip with finite large value in the same 16-half; stock `peak<16>` takes integer max before floor, producer floors per 8-strip). `gemv` and `gemm` scales matched even under error. Error code and invalidation are preserved.
- Producer/dequant values match the runtime expression on all 65,536 `(fp8, e8m0)` cases tested with reject parity.
- Mapping and bounds: producer 256-thread group/strip/scale indices cover 2048 values and 64 scales exactly once; `gemv` load mapping for blocks 1..321; `small_gemm` scale reads for all active rows/groups and floor for masked rows; `gemm` Cols 64/128 scale writer uniqueness, stage/phase group match, active reads and bounds for blocks 1..66, rows up to 129. 200,000 random valid source slices produced 595,724 chunks (474,707 operand, 121,017 padded), every `cnt` in 1..256, no underflow or overflow.
- Workspace buffer delta: +1,064,960 B per lane (1 MiB operand plus 16 KiB scale, padded), +2,129,920 B dual arena. Distinct scratch regions, aligned; prefix scrub covers both lanes; CP graph decode rows take the operand path with stable pointers; padded path uses stock kernels.

Source-level numbers verified: `gemv` grid.x 3200, `small_gemm` 1600, `gemm` Cols64 400, Cols128 200 (n=25600, blocks=64). Actual enabled plane is 65 B/group, not the 33 B/group packed plane advertised in the header.

## Findings

### Blocking
1. **Existing GPU test `test_engram_pipeline` breaks** (`../reference-v8/kernels/runtime/tests/test_runtime.cpp:5054-5096`).
   Failure: the test constructs `ReductionOracle gpu` without workspace layout, allocates only `e.eng_embed`, `e.eng_kv_bf16`, `e.tmp_f32` (lines 5064-5066), and calls `apply_engram` with rows=515, base=7. `prompt_shape` falls back to `{515}`, so `apply_engram` chunks of 256/256/3 rows all satisfy `tile.launch(cnt,true) == cnt`; every chunk takes the operand branch (`forward.cpp:453-480`), calls `dequant_engram_operand_rows` with null `e.eng_operand` and `e.eng_operand_scale` (kernel writes null at `runtime_ops.hip:788,795,796`), then `hm_fp8_ue8m0_linear_operand_bf16` returns invalid (`linear.hip:695-696`), yielding `HM_ENGINE_E_HIP` against `CHECK(... == HM_ENGINE_OK)` at test line 5086. Fix: update the test to allocate/assign both new buffers (or deliberately exercise both paths) and add parity coverage for M buckets, padded and guard-invalid cases.

### Should fix
2. **Unused packed arm is dead and contains shift UB** (`hip/engram_operand.hpp:73-95,103-108`).
   `operand_pack_code` is never called outside the header (0 references for `operand_pack_code`, `operand_unpack_code`, `operand_unpack_x4`, `operand_escape_word`, `operand_expand_one`, `operand_strip_peak`, `OperandGroup`). At line 82, `ef < 118u` with nonzero magnitude underflows `ef - 118u` and shifts a 32-bit value by a huge count (C++ UB); 30,206 BF16 codes below 2^-9 have this shape. The header also fails standalone syntax check because `reject` is undeclared (`engram_operand.hpp:51`), and `host/diff.cpp` claimed at lines 44-46 is absent from the patch and reference tree. The claim at lines 11-14 that two planes are defined so the trade-off can be measured is unsupported: only the 65 B/group plane is wired. Delete the dead packed arm, `OperandGroup`, `operand_strip_peak` and `operand_expand_one` (or fix the guard and prove them); do not advertise an unmeasured 33 B plane.
3. **Producer duplicates an unused BF16 output and buffer** (`runtime_ops.hip:788` writes `out`, line 796 writes `operand`; `workspace.cpp:110-112`).
   In the operand branch, `apply_engram` projects from `e.eng_operand` (`forward.cpp:479-482`); `e.eng_embed` is not read anywhere else on that path (the only other readers are the allgather and padded branches, which call stock `dequant_engram_rows`). The 1 MiB `eng_embed` store per chunk plus the duplicate 1 MiB `eng_operand` buffer are waste. Store the rounded plane in `e.eng_embed` (or skip `out` via a flag/null) and drop `eng_operand`, keeping the 16 KiB scale plane. That halves producer stores and removes +1,064,960 B/lane workspace.
4. **Unverified codegen and generic-path risks**.
   - `runtime_ops.hip` compiles with `-fno-fast-math -ffp-contract=off` (`runtime/CMakeLists.txt:63-65`); kernel objects including `linear.hip` compile without those flags (`CMakeLists.txt:31-33`). Arithmetic moved between TUs; host parity is proven but device codegen parity (including denormal/NaN max and inline asm) is not.
   - Three kernels gain default `= nullptr` parameters (`hip/linear.hip:206,364,520`); baseline contains no default kernel parameter, and no HIP compile was permitted here. Confirm hipcc accepts them and that the extra implicit 8-byte argument does not change generic-instruction/register allocation.
   - `gemv` Operand still converts every BF16 operand to FP16 per block (`linear.hip:230-232`); `small_gemm`/`gemm` read `xs` as unpipelined global loads inside the inner loop before `sync_lds` (`linear.hip:393-395,576-579`). No hardware timing exists; a slowdown on generic or FP8 paths is possible despite removing rounding work.
   - Allgather-enabled chunks bypass the operand path entirely (`forward.cpp:400-449`; default `HALOMESH_ENGRAM_ALLGATHER_EMBED` is 0 at `engine.cpp:1149`, but opt-in with rows>=64 uses stock kernels). Padded clipped tiles also stay stock by design.
5. **Public API precondition gap** (`hip/linear.hip:695-700,738-747`).
   `hm_fp8_ue8m0_linear_operand_bf16` checks only that `xs` is nonnull; it does not validate scale bytes (0..255) or operand finiteness on direct callers. Consumer Operand kernels never call `peak`; nonfinite operands reach output and are caught by `store`, but invalid scale byte 0 (reconstructed +0) produces silent zero outputs. The runtime producer never emits such values (range 105..247 verified), so runtime is safe; document the contract or add a cheap producer-side/API check and tests.

### Low / notes
6. Nonfinite error-path divergence in `small_gemm`: 67/1,134 adversarial groups produced a different scale under latched `HM_NONFINITE` (see detector result). Both paths reject; no error-free path changes. Document that operand bytes are unspecified once device_error is set.
7. Comment accuracy: `engram_operand.hpp:32-34` range claim is verified; `linear.hip:738-741` "no activation conversion" and header line 56 "no arithmetic on the operand" overstate gemv, which still expands/rounds through FP16 conversion.
8. Workspace layout test bound: `runtime/tests/test_runtime.cpp:3573` checks `private_lane < 300 MiB`; adding 1,064,960 B per lane leaves roughly 35 MiB margin from the scratch declarations (schedule struct aside), so the bound is not expected to fail, but the test was not executed (no HIP).

## Retention and fallback
Keep the operand concept only after fixing the test, deleting the dead packed arm, removing the duplicate output/buffer, and passing HIP compile/ISA parity plus an isolated hardware A/B and bitwise parity gate. Fallback is already safe: stock `dequant_engram_rows` plus stock projections remain unchanged for padded, allgather and non-Engram paths; the `operand=false` template path can be selected without touching weights or outputs.

## Limitations
No HIP compilation, no device execution, no hardware timings, no network, no full test suite. Host detector models device math with IEEE float ops and `fmaxf` maxNum semantics; GPU codegen, wave-size behavior and NaN payload differences require the coordinator's codegen/hardware pass.
