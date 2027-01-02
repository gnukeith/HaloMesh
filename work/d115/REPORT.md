# D07 independent review — Engram operand plane + projection reuse (`work/d115`)

## Revision verified
Pinned root `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/d07` (read-only), base+candidate trees.

| Item | SHA256 / check |
|---|---|
| `manifest.sha256` | `f678b9e72260988874d67d2d7409cab974051efcc930cb47d6a4dbfa25a6f143` |
| `candidate.patch` | `badf08b1f0d954fa5c33080dcc659ba0d7748b33d19511955a279e08d1cd0f88` |
| `sha256sum -c manifest.sha256` | **OK**, 254 entries = 126 `base/` + 127 `candidate/` + 1 `candidate.patch` |
| `base + candidate.patch -p1` vs `candidate/` | `diff -rq` **EXACT_MATCH** (8 files changed; log `pinned_verify.log`) |

Changed paths: new `hip/engram_operand.hpp`; `hip/linear.hip`; `runtime/src/{forward.cpp,prefix.cpp,runtime_internal.hpp,runtime_ops.hip,workspace.cpp}`; `runtime/tests/test_runtime.cpp`. No other diff.

## What it does (actual source trace)
- **Producer** `runtime/src/runtime_ops.hip:768-811`: same `bf16(fp8*e8m0)` slot decode as stock `732-749`; per 32-value group computes active-width peak (`__shfl_xor` width16+`exchange<16>` for small kernels, width8+`maximum<32>` for gemv/gemm), rejects `high>=0x7f80`, stores `round_e4m3(expand(v)*inv)` as BF16 code at `[r*2048+g*32+i]` and `bits(sx)>>23` from lane0 at `[r*64+col*8+warp]`. Stale guard writes code0 + floor byte demand; live guard reads `decode->engram[layer]`; blockDim!=256 fails closed.
- **Consumer** `hip/linear.hip:234-243` (gemv FP16 pair widen), `397-410` (small half fragments, lane-row scale), `580-603` (gemm q0 scale per tile row/group), dispatch `730-767` uses same five shapes as stock `linear<true>`: gemv=1, small1=2..16, small2=17..32, gemm64=33..64, gemm128=65..256 (Waves=8, blocks=64; `gemm_cols(_,25600)` checked for all 256 rows). Masked row/group uses floor 105; scale plane stride `row*64+g`.
- **Selection** `forward.cpp:451-486`: operand+operand projection iff `launch==cnt`; `tile.launch(cnt,true)` returns `cnt` when `cnt>=original` or `cnt>64`, else pads to `min(original,65)` and uses stock embed producer+stock `padded_projection`. All-gather branch unchanged (`408-449`, stock embed). `overlap` chunk writes plane rows 0..cnt-1 then projects on same stream.
- **Storage/privacy** `workspace.cpp:111-112` two per-lane scratch planes (+1,048,576 B code +16,384 B scale =1,064,960 B/lane, dual-lane disjoint); `prefix.cpp:587-590` fallback scrub; with `e.ws` the new planes fall in `zero_span(gate_ids, gate_bias_buf)` (workspace order `gate_ids:69` .. `eng_*:110-115` .. `gate_bias_buf:117`). No cache/key/cross-request state; tests allocate both planes in `test_engram_pipeline` (`5064-5068`).

## Executable CPU proof (`work/d115`)
Build: `g++ -O2 -std=c++20 -ffp-contract=off -fno-fast-math -Wall -Wextra -o d07_check d07_check.cpp`. Run: `ulimit -f 16384; (ulimit -v 819200; taskset -c 4 ./d07_check)` (script `run_all.sh`; logs `baseline.log`, `controls.log`, `mut_*.log`).

| Check | Baseline result |
|---|---|
| Dispatch map rows 1..256 vs stock `linear<true>` | 0 mismatches |
| `ProjectionSlice::launch` over original 1..4096 × live 1..min(orig,256) | 260,064 padded, 755,616 operand partial (`live<orig,live>64`), bad=0 |
| Scale codec exhaustive BF16 mags 0..0x7f7f | exp range 105..247, round-trip bits exact, floor=105, inv normal; E4M3 grid/FP16 exact 0 bad |
| Producer/consumer fragments+scales **rows 1..256** (finite fixture incl zero/subnormal/max/sign/col+row patterns) | 0 mismatches |
| Adversarial NaN/Inf/mixed rows 1..256, bad-width control | 0 mismatches; width flip differs m=1,17,33,65 |
| Guard live/stale 8 shapes | 0 mismatch; stale code0/byte105/error set |
| Output bits n=512 ×12 shapes + n=25600 m=1,17 | 0 mismatches (part/group accumulation and weights same kernel order model) |
| Blind spot demo | in-tree 17-row finite fixture width8 vs16 **equal=1**; adversarial 17-row **differs=1** |

### Adverse controls (all must fail; all rc=1)
| Mutant | failures | first discriminator |
|---|---:|---|
| `wrong_width` (flip 8↔16 peak) | 256 | adv m=1 g0 scale `7b000000` vs `34800000` |
| `scale_transpose` (col↔warp index) | 534 | finite m=1 g1 scale `34800000` vs `3a000000` |
| `unrounded` (store BF16 v not E4M3 code) | 534 | m=1 g0 i1 code `8000` vs `8001` |
| `sign_drop` | 534 | m=1 g0 i1 code `8000` vs `0000` |
| `floor_zero` (floor byte 0) | 34,694 | masked m=2 r2 scale `34800000` vs 0 |
| `stale_keep_scale` (guard stale leaves scale) | 8 | staleguard m=1 scale `34800000` vs `77000000` |
| `oob_read` (read xs for r>=m) | 259 | poisoned m=2 r2 scale `34800000` vs `77000000` |
| `half_swap` (small 16-half swap) | 72 | m=2 g2 code `3b00` vs `0000` |
| `strip_rotate` (gemm 8-strip rotate) | 458 | m=33 g2 code `3b00` vs `3ea0` |
| `pair_swap` (gemv pair order) | 4 | m=1 g2 code `3b00` vs `3c00` |
| `inv_bug` (254→253 exponent) | 534 | m=1 g2 i1 code `bb80` vs `bb00` |
| `no_clamp` (drop 1e-4 clamp) | 551 | zero group scale floor vs 0 |

## Line findings (pinned `candidate/...`)
1. **No blocking correctness finding.** All five kernel shapes, mask boundaries, stale/live guard, mixed nonfinite scale+code bit parity, scale 105/247 extremes verified. Evidence: section above.
2. **Should-fix test gap (low risk):** `runtime/tests/test_runtime.cpp:5228-5246` only tests nonfinite at `rows=1` (gemv width8). It never exercises `half_peak=true` `small1/small2` reject width nor gemm64/128 reject path; finite fixture (`5107-5117`) cannot discriminate width (`BLINDSPOT equal=1`). Add one `rows=17` row with NaN in half0 + 2.85e38 BF16 (`fp8=126,e8m0=246`) in strip1 of same half, and `rows=65` gemm128; assert stock/operand projection status AND (optionally) byte/plane equality. CPU control `wrong_width` proves this fails today when width flips.
3. **Should-fix test gap (low risk):** no in-tree `apply_engram` case with `launch!=cnt` (padded fallback). `test_engram_pipeline` rows 515 aligned offset0 hits `launch==cnt` on all three chunks; geometry shows fallback only `live<=64 && live<original` (prefix-trim offset/pipe). Add one trimmed/prefix slice and compare stock padded vs operand chunk outputs; code path is existing base path (`forward.cpp:485`) and verified only by trace/geometry here.
4. **Dead/defensive code (nit):** `runtime_ops.hip:774-777` `blockDim.x!=256` is unreachable from sole launcher `5247` (always 256) and rejects with default `HM_NONFINITE`; pick `HM_INVALID_ARGUMENT` or compile-time comment. `linear.hip:585` group clause `z+phase+b<blocks` is never false for fixed k=64/depth2/stages2 (row clause is exercised); mirrors stock fetch mask, harmless. `engram_operand.hpp:16-17` comment claims common/wave required but header only includes `formats.hpp` (works because it does not use them; linear includes common first). `operand_scale(Plane...)` supports >1 yet fold returns last; only 0/1 used. No unused function/path otherwise.
5. **Performance honesty (qualification):** CPU counts (`PERF` in `baseline.log`) show conversion rounds removed per output tile: 3200× gemv, 1600–12800× small, 400–776× gemm64, 200–394× gemm128; producer adds m×2048 rounds once + m×64 B write; consumer adds exactly 64 B/row/x-tile scale reads = **+1.56%** operand bytes (L1 line covers 64 groups) and unchanged kernel count/barriers/LDS. This is incremental, not 3× step; falsify on gfx1151 A/B per rows {1,2,16,17,32,33,64,65,100,256} full n=25600 + apply_engram TTFT/decode/prefill/gate parity; reject if any >1% regression or padded path counts. No benchmark claim is accepted from this CPU model.
6. **Privacy/rollback/workspace:** both planes scrubbed on both `e.ws` and fallback, dual-lane disjoint, no cache/format migration; rollback = revert 8 files, scratch fields null. `kEngramReserve`/allocator budget unaffected meaningfully (+2.13 MiB dual).
7. **Weights/status:** kernel validation `linear.hip:733-735` matches fixed-shape contract (rows1..256, 16B operand/weight, 4B y, scale nonnull); weight scale 255/FP8 NaN reject paths unchanged; invalid rows 0/257 return `HM_INVALID_ARGUMENT`.

## Independent source disposition
**PASS on source/bitwise semantics, no blocking findings.** Producer/consumer alignment, all 256 row dispatches, masks, guard, mixed nonfinite widths, scale codec, scrub, workspace and rollback hold in exact CPU model + source trace; 12/12 mutants caught. Not yet hardware/L4–L6 qualified and not a paired/final approval: require the paired the operator review plus gfx1151 A/B gate above; add findings 2–3 tests opportunistically.
