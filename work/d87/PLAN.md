# D87 review plan: d04 Engram operand patch

## Scope and inputs
- Read-only inputs: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/d04/d04.patch`,
  `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/`.
- All work under `work/d87/`. Host-only C++ detector, taskset core 9, no HIP compile,
  no hardware, no network, no input edits.
- Role: independent preliminary review of the practical implementation and a blind
  adversarial detector for its exactness claims.

## Current full path and cost
- Engram dequant (`k_dequant_engram`) writes a BF16 row `[rows, 2048]` from packed
  payload (`fp8(p[d]) * e8m0(p[256+d/32])`, rounded to BF16).
- Projection (`wkv`: N=25600, K=2048, blocks=64) dispatches:
  - M=1: `gemv` (256 threads = 8 output columns/block, grid.x=3200). Every block
    recomputes peak<8> -> maximum<4> -> activation_scale -> inverse -> round_e4m3
    for the same 64 groups/row.
  - M=2..32: `small_gemm` (grid.x=1600 blocks of 16 columns; Waves=8/4 split K).
    Each block recomputes peak<16> -> exchange<16> scale -> round_e4m3.
  - M=33..64: `gemm` Cols=64 (grid.x=400); M>64: `gemm` Cols=128 (grid.x=200).
    Each block recomputes peak<8> -> maximum<4>/shfl width 4 -> round_e4m3.
- Allgather path (`use_ag`) and padded path (`padded_projection`) are separate stock
  paths; non-Engram callers share the same `gemv`/`small_gemm`/`gemm` templates.

## Patch under review
- Producer `k_dequant_engram_operand` (256 threads/row) writes the same BF16 `out`
  plus a pre-expanded operand plane (BF16 codes of `round_e4m3(expand(v)*inv)`,
  64 B/group) and a 1 B/group biased-exponent scale plane (`operand_scale_byte`).
- Consumers gain `Operand` template branches: gemv loads operand BF16 -> FP16 pairs
  and reads one scale byte per group; small_gemm/gemm read scale bytes and feed
  pre-rounded BF16 straight to WMMA; no peak/round conversion.
- forward.cpp uses the operand path only when no allgather and `tile.launch(cnt,true)
  == cnt`; otherwise stock dequant + padded/stock projection. Workspace adds
  eng_operand (1 MiB) and eng_operand_scale (16 KiB) per lane; prefix scrub adds
  both; public API `hm_fp8_ue8m0_linear_operand_bf16`.

## Work to remove (intended) and assumptions
- Intended: remove per-output-tile activation peak/scale/round work (3200/1600/400/
  200x per row) from Engram consumers.
- Assumptions to verify:
  1. Producer scale matches stock consumers bit-for-bit for all finite BF16 inputs,
     rejects exactly for nonfinite, and exponent-byte round-trip is exact.
  2. Producer `round_e4m3` output equals stock consumer rounding for every 16-bit
     input and every reachable scale (so BF16 operand expand -> FP16/WMMA exact).
  3. Scale byte range 105..247 has no collisions with 0/255; dtype/layout aligns.
  4. Padded/allgather/non-Engram paths are unchanged; masking uses floor scale.
  5. Workspace buffers are distinct/aligned/alive for the whole graph; prefix scrub
     covers both lanes; graph capture embeds stable pointers.
  6. Wave/block-size assumption (256 threads, 32-lane groups, width-8/32 shuffles).
  7. No new build/link failure; existing tests still pass; generic kernels not
     slowed/degraded by added parameter or branches.

## Conditional end-to-end opportunity and counterargument
- Opportunity only if consumer conversion work is on the critical path of the
  projection kernels; M=1 reads one BF16 row per block against 16 KiB of FP8 weights,
  while M=64..128 reads 64-row activations per block across 200-400 x-tiles.
- Counterargument: the new plane adds 1 B/group scale reads (1.6% of activation
  bytes), producer still writes the unused BF16 `out` (64 B/group) in the operand
  path, adds an unprefetched global scale load inside gemm's inner loop, adds an
  extra pointer kernel arg to all generic instantiations, and the packed 33 B/group
  arm advertised in the header is not wired. No hardware measurement is allowed
  here, so end-to-end gain is unproven.

## Minimal disproof (blind)
- Compile a host C++ detector from the patched `engram_operand.hpp` + reference
  `formats.hpp`/dequant arithmetic modeling stock and new kernels bit-exactly:
  - exhaustive all 65536 BF16 values for peak/floor/scale/byte round-trip and
    round_e4m3 producer vs consumer equality;
  - adversarial groups: zeros, signed zero, subnormals, max finite, NaN, Inf,
    exponent-boundary values, partial 8-lane strips, odd block counts, row/group
    masks, synthetic payload/scale bytes including 255/0;
  - packed-arm UB check (`operand_pack_code` on ef<118; runtime tripwire);
  - static checks: patch applies, dead symbols unused, existing test setup lacks
    new buffers, kernel arg/additions.
- Any mismatch in output bits, error condition, or scale proves a defect.

## Exactness / independent validation
- Host arithmetic uses IEEE RNE float ops matching `-fno-fast-math
  -ffp-contract=off` device build; distinguish ideal math from finite-precision
  and NaN/Inf device maxNum semantics.
- No HIP compilation or hardware timing here (coordinator owns codegen comparison).
- Detector outputs command, checksums, counts, failures; negative findings preserved.

## Future isolated hardware protocol (owner-run, out of scope now)
- After HIP codegen review: record ISA diff/registers/LDS for gemv/small_gemm/gemm
  Operand=false vs true; golden bitwise parity on random/adversarial payloads at
  M=1,2,16,32,33,64,65,128,256 including padded, allgather, guard-invalid, nonfinite;
  then A/B hardware timing with noise-aware medians and correct=true.

## Retention / fallback
- Retain only if bitwise parity and real consumer win survive; otherwise fall back
  to stock conversion path (`operand=false`) which is untouched. Delete unused
  packed-arm/`OperandGroup`/`operand_strip_peak` dead code before merge.
