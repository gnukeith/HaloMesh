# D07 independent review plan (work/d115)

Pinned inputs: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/d07` (manifest `f678b9e7…f143`, patch `badf08b1…f88`). All paths below relative to that payload unless noted.

## Full path / current cost
Unpadded Engram layer: `apply_engram` -> `dequant_engram_rows` (2048 BF16/row = 8×272B slot) -> `hm_fp8_ue8m0_gemm_wmma_bf16` (n=25600,k=2048) -> reduce/gate.
Stock projection repeats peak+`activation_scale`+`round_e4m3` on 2048 activations in every output-column tile:
- rows=1 gemv: 3200 blocks × 2048 = 6.55M rounds/row (64B scale vs 4096B operand, +1.56% read if cached).
- rows 17..32 small_gemm: 1600 x-tiles × rows_rounded × 2048 rounds.
- rows 33..64 gemm64: 400 x-tiles × 64 × 2048.
- rows 65..256 gemm128: 200 x-tiles × 64 × y-tiles × 2048.
Patch writes rounded code BF16 (uint16 high-half of `round_e4m3`) + 1 exponent byte per 32 group in producer; projection reads code+byte and skips peak/round. Kernel count/sync unchanged; writer +1/64 B per 64B (1.56%), consumer +1/64 read (1.56%) and 64B scale plane/row. Producer cost = stock dequant + once-per-group max/scale/round + 64B scale store. Workspace +1,064,960 B/lane (1,048,576 code + 16,384 scale).

## Work to remove / verify
1. Producer arithmetic == stock `bf16(fp8*e8m0)`; scale encode `bits(sx)>>23` exact bijection on reachable exps 105..247 (finite BF16 peak in [1e-4, 3.39e38]); floor byte 105.
2. Consumer A/scale bit equality per active dispatch: gemv/gemm width-8 strips→max4, small_gemm width-16 halves→exchange16. Rows 1,2..16,17..32,33..64,65..256 map exactly to stock `linear<true>` rules (Waves=8 at blocks=64; gemm_cols n=25600).
3. Masked row/group: stock zero strip yields code 0, scale 2^-22; operand must read floor byte not OOB poison. Check r==m and z==64 boundaries.
4. Guard stale: codes 0 + scale 105 for every row; live guard uses `decode->engram[layer]`; error set both paths.
5. Nonfinite/mixed: width-8 vs width-16 partition changes invalid-group scale (NaN+big finite); check bitwise incl reject set for every row class; test in-tree only covers rows=1 nonfinite.
6. Workspace/lifetime/rollback/scrub: two new pointers per lane, dual-lane disjoint copies in workspace_layout, null unless ws; prefix fallback scrub; workspaced scrub range; no persistent cache/state.
7. Forward selection: `launch==cnt` only; padded launch keeps stock eng_embed producer+projection; allgather path keeps embed; overlap writes rows 0..cnt-1 each chunk stream-ordered; cp capture guard same.

## Hypotheses / counterarguments
- H1 exact parity (all shapes/finite+extreme+masked) -> verify with CPU model.
- H2 width/floor/layout mutation breaks parity; in-tree finite fixture blind to width -> adverse controls.
- H3 perf only incremental: compute saved per tile vs 1.56% traffic+scale load; gemm/small bound by weight+operand streaming; falsify 3x by roofline count; gate on hardware per rows class (TTFT/decode/prefill).
- H4 privacy gap if scrub covers only win path; found covered by [gate_ids,gate_bias_buf) + explicit uniq fallback.

## Minimal disproof / independent validation
Self-contained C++ CPU check `work/d115/d07_check.cpp` models stock dequant + all 5 projection shapes bitwise (float32 strict, -ffp-contract=off), enumerates all 256 rows classes, all 32640 BF16 magnitudes for scale, extreme 105/247, adversarial NaN/inf placements, poison OOB, stale guard, fixture blind spot. Mutants: wrong width, transposed scale index, unrounded code, wrong floor, sign/scale/inverse, strip shuffle, OOB mask, stale scale. Expect baseline PASS, controls FAIL.

## Hardware protocol (future, isolated, no run here)
Same harness stock vs operand on gfx1151: rows {1,2,16,17,32,33,64,65,100,256}, full n=25600; A/B interleaved ≥7 runs; report projection kernel + full apply_engram TTFT/decode/gate; keep only if no shape regress >1% and parity bitwise. Rollback = 7-file revert, scratch fields null, no format/cache migration.
