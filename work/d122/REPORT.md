# D09 blind independent review — Engram operand precomputation

## Verdict

**CPU/source disposition: PASS (no valid-caller correctness blocker).** Bitwise conversion parity holds for all
rows=1..256 / all 5 dispatch shapes / every 32-value group; kernel scale+data indexing covers each live (row,group)
exactly once and every masked row/group uses floor 105 without touching the plane; OFF path is semantically stock;
ticket/guard and CP replay args are consistent; workspace +2.13 MB dual, scrub added; rollback = rebuild OFF.

**Findings that remain (none block the arm on valid caller):**

1. **Low — synthetic error-word delta (missing weights + invalid activation).** In `forward.cpp:463-496` ON runs
   `dequant_engram_operand_rows` before `hm_engram_operand_projection` validates `ww`. Stock producer never rejects
   activation NaN/inf; stock projection does, but is never launched when `ww` is null/misaligned (`linear()` returns
   `HM_INVALID_ARGUMENT` first). ON producer **does** reject (`runtime_ops.hip:798,803`) before the same
   `HM_INVALID_ARGUMENT`. Result: both return `HM_ENGINE_E_HIP`, but stock device_error stays 0 while ON leaves
   `HM_NONFINITE(3)`. Not reachable through loader (loader requires `engram.wkv.weight/scale`,
   `loader.cpp:1870-1877`, `setup_engram_wkv_peers` validates when AG on) — synthetic/partial engine only. If strict
   parity is wanted, validate `ww` before the producer in `apply_engram` (also saves the wasted producer).
2. **Low/test — mixed padded+unpadded `apply_engram` and CP capture/replay not exercised ON.** `test_engram_pipeline`
   rows=515 takes chunks 256/256/3 (all `launch==cnt`); `test_cp_graph` only stubs `wait_engram`/`reduce`. Source trace
   says padded branch is stock producer→`padded_projection(eng_embed,launch)` and CP has shape-fixed `rows`/`half_peak`,
   but one clipped-prefix (live<=64, launch=min(orig,65)) + CP replay test would close the wiring gap.
3. **Info — OFF still compiles the 5 operand instantiations.** `hip/linear.hip` has no `HM_ENGRAM_OPERAND_ARM` guard, so
   kernel archive size/compile changes even OFF (runtime path/workspace truly stock). Harmless unless baseline must be
   byte-identical; no runtime behavior change (verified OFF probe + source trace).
4. **Info — direct projection is internal/synthetic-only.** Arbitrary scale byte 0 maps to `0.0` (producer range is
   105..247; stock `scale(0)=2^-127`), byte 255→+inf; codes are assumed bf16 E4M3 codes. Never call outside producer.
5. **Unverified by mandate:** no HIP build/ISA (regs/spills), no GPU execution, no timing. Expected: same 1 producer +
   1 projection launch/shape, +64 B scale read per row (4096→4160 B, +1.56%), producer ALU/scale write added, projection
   conversion removed per output tile (200..3200x/row). End-to-end gain must be measured, not assumed.

## Inputs / provenance

- `manifest.sha256` digest `f50d1527133b8e062869e412b0e904b0ff315ced199f3cac4febfda99b552db7`; `sha256sum -c` 254/254 OK
  (`manifest_check.out`, rc 0).
- `candidate.patch` digest `eeb841d5a6448b7f696bb710892c13db050839979692907abce9c8159121dd9a` (10 files, +791/-23).
- Replay: copy `base` → `work/d122/replay`, `patch -p1 < candidate.patch` → 10 files patched; `diff -qr . candidate`
  = 0 lines (`d122_replay_diff.txt`, apply log `d122_replay_apply.log`). Worktree source untouched (`git status` only `?? work/`).

## What changed

| File | Change |
|---|---|
| `hip/engram_operand.hpp` (new) | shape consts 256×25600×2048; scale-byte link `exp=bits>>23`; floor byte 105; dispatch mirror `operand_kernel`/`operand_half_peak` |
| `hip/linear.hip` | templated trailing `Operand... plane` on `gemv`/`small_gemm`/`gemm`; operand branches load codes + byte scale, masked rows/groups floor; new `hm_engram_operand_projection` 5-shape launch |
| `runtime/src/runtime_ops.hip` | `k_dequant_engram_operand` one block/row/256 threads; 8/16 width peak; reject; invalid guard zero+floor; `dequant_engram_operand_rows` |
| `runtime/src/forward.cpp` | ON: `launch==cnt` → operand producer+projection, else stock producer+`padded_projection`; CP + direct + overlap paths covered |
| `runtime_internal.hpp` | macro default 0/validation, declaration, plane constants, Engine ptrs, `dequant_engram_operand_rows` decl |
| `workspace.cpp`/`prefix.cpp` | ON-only scratch 1 MiB+16 KiB per lane; both added to lane scrub `uniq` |
| `runtime/CMakeLists.txt` | option default OFF, dir macro + explicit hipcc `-D`, host both-arm test |
| `runtime/tests/test_runtime.cpp` | `test_engram_operand_differential`: poison planes/tails, all shapes, live/guard/layer, nonfinite/width, invalid args |
| `runtime/tests/test_engram_operand_arm.cpp` (new) | host geometry/byte-roundtrip/dispatch/peak-width checks in both arms |

## Independent CPU differential + controls (`d09_cpu_diff.cpp`, g++ `-O2 -fno-fast-math -ffp-contract=off`)

Command (core4, 800 MiB): see `d09_cpu_diff.cpp`; output `d09_cpu_diff.out`:

```
cases=3328 rejects=2560 nonrejects=768 fails=0 controls=40 caught=40 width_dist=10
```

Covered:
- **Scale byte:** all positive BF16 magnitudes `0..0x7f80` + inf → `activation_scale` byte in 105..247 and
  `operand_scale_value(byte)` bit-exact.
- **Conversion parity:** rows 1..256 × random finite, edge codes/scales (0/1/7/8/126/254/255, signed zero, subnorm),
  NaN-scale/overflow/NaN strip, 8 `kind3` placements (NaN strip0/2, big strip1/3, scale255/254/116). Producer
  (byte→decode→inv→`round_e4m3`) equals stock projection (`sx` float→inv→`round_e4m3`) codes/scales/reject **0 diff**.
  Width rule proven: rows1=width8, 2..32=width16, 33..64=gemm64 width8, 65..256=gemm128 width8. An explicit
  NaN-strip0+0.21875-strip1 payload differs width8(116/0x43e0) vs width16(105/0x4960) in all 10 sampled rows (`width_dist=10`).
- **Index maps (all rows 1..256):** dispatch == `rows==1?gemv : cols16?(rows>16?small2:small1) : cols64?gemm64:gemm128`;
  producer writes every code/scale once; gemv `j/4`/`j*8`; small `lane_row*64+z` + both halves (z=wave+8k); gemm
  `(row+r)*64+z+b`, `r=src+i*stride`, strip q; every live (row,group) scale read exactly once (q=0/scale writer), all 4
  data strips covered, max indices in plane; masked row/group uses floor 105 no xs read; `launch()` predicate checked
  orig/live 1..256: unpadded iff live>=orig||live>64, padded launch=min(orig,65)≥live (65 at clip).
- **Output smoke:** identical codes/sx → identical fp32 accumulation/invariance; real arithmetic paths unchanged.
- **Adverse mutations (block starts n=1,2,16,17,32,33,64,65,100,256):** no-write (scale=ff/code=ffff), wrong peak width,
  swapped scale/code corruption → **40/40 caught**; plus width_dist 10/10.
- **Shipped host test:** g++ `-DHM_ENGRAM_OPERAND_ARM=0` and `=1` both pass (`test_arms.out`).
- **Workspace probe (actual `workspace_layout`, stubs only moe byte formulas matching `linear.hip:1536/2488`):**
  - OFF: single lane private 0 (scratch sum), dual private 275,607,552, arena 4,191,394,048/4,765,581,312.
  - ON: single +1,064,960 arena; dual private 276,672,512 (+1,064,960), arena 4,192,459,008/4,767,711,232;
    margin to 300 MiB test assert = 37,900,288 B both drafters. `private_lane+grouped` invariant stays exact.

## Exactness / width / mask trace (source)

- Producer v is bit-identical stock (`bf16(fp8(p[d])*e8m0(p[256+d/32]))`); `round_e4m3(expand(v)*inv)` stores BF16 code.
- **Width16 (rows2..32):** `shfl_xor 1,2,4,8 width16` = 16-value halves; `exchange<16>` = other half; matches
  `small_gemm peak<16>` + `exchange<16>` (`linear.hip:356-357/405-406`), including NaN-half floor vs finite-half max.
- **Width8 (rows1,33..256):** `shfl_xor 1,2,4 width8` per 8-strip; `maximum<32>` combines 4 strips; matches
  `quant_strip peak<8>+maximum<4>` and `gemm peak<8>+max4/Cols128 shfl-4` (`linear.hip:182-188,590-597`).
- **Masks:** small masked lane uses `Fragment{}`/zero + `operand_floor_byte()=105` == stock `peak16(zeros)`→floor.
  gemm masked row/group: `next_x=Eight{}` + floor 105 == stock peak8(zeros)→floor; `b/phase=0` depth2/stages2 at blocks64.
- **Projection scale index:** gemv `xs[j/4]`; small `xs[lane_row*64+z]`; gemm `xs[(row+r)*64+z+b]` q==0 writer.
  `groups=1`, `blocks=64`, `n=25600`, `stride=Cols/2`, `chunks=64/stride`; every tile row covered.
- **Reduction order:** dot/WMMA/store/ordered/sum_wave untouched; only a-strip values+scale source changes. Operand
  branch in gemv widens BF16 code→FP16 Pair exactly like stock `expand(round)*_Float16`; small/gemm reuse raw BF16
  code exactly like stock `round_e4m3` output. No atomics/cross-CTA/cross-request state added.
- **Error/ticketing:** producer guard load/`valid_signal(seen,1)` same; invalid zeros codes+sets 64 scales 105 and
  `hm::reject` (same code as stock); stock projection on zero row yields same zero+105 output (test `same`). Producer
  nonfinite reject shifts detection earlier; final `HM_NONFINITE` same when projection launches. CP graph bakes rows/bool
  fixed per shape and `e.decode->engram[layer]` pointer; `half_peak` matches shape.

## OFF / ON / mixed & lifetime

- OFF: `forward.cpp:469-483,498-500` stock lines; no workspace bytes, no scrub, no new calls; Engine gains two null
  pointers only. ON all unpadded chunks operand; any padded chunk (`cnt<=64<orig`) stock embed + padded copy. Overlap
  ping-pong only reuses `tmp_f32`/reduction as stock; operand planes not read by reduction.
- Scratch: `eng_operand` 256×2048×2=1MiB, `scale` 16KiB, 256-padded, dual lane offset; `prefix.cpp:588-591` scrubs
  both lanes; no snapshot/disk format; no cache. `kEngramChunkRows==hm::operand_rows` static_assert in
  `runtime_ops.hip:751-756`, workspace size test safe (37.9MB margin).

## Source disposition

| File | Disposition |
|---|---|
| `hip/engram_operand.hpp` | PASS — byte roundtrip all bf16; floor 105; dispatch exact 1..256; helper clean |
| `hip/linear.hip` | PASS — parity/index/mask verified; no Dispatch drift; WMMA order untouched |
| `runtime_ops.hip` | PASS — width matches dispatch, 256-thread guard, invalid-ticket zero+floor, error code same |
| `forward.cpp` | PASS valid caller; low synthetic error-word delta (finding 1); padded path stock; CP args fixed |
| `runtime_internal.hpp` | PASS — macro default/validation, constants, ptrs; ABI internal only |
| `workspace.cpp` | PASS — 1.015625 MiB/lane (+2.03125 dual), margin 37.9 MB |
| `prefix.cpp` | PASS — both lane planes scrubbed with other-lane dedup |
| `runtime/CMakeLists.txt` | PASS — OFF default, all targets see same macro, explicit hipcc -D; top-level kernels always compile function (finding 3) |
| `tests/test_engram_operand_arm.cpp` | PASS host both arms; constants/roundtrip/dispatch |
| `tests/test_runtime.cpp` | PASS strong poison/no-write/cross-plane/tail/guard/layer/nonfinite/width/invalid; gaps: padded+mixed, CP replay (finding 2) |

## Rollback / next gates

Rollback: configure `-DHALOMESH_ENGRAM_OPERAND_ARM=OFF` (default) and rebuild runtime; kernel archive can stay (unused),
or revert patch; no persistent format/weights changes. Not deployed/approved. Next: gfx1151 clean Release+host ASan,
ISA spill scan (expect slight reg drop, verify), run `HALOMESH_TEST_GPU=1 test_runtime` both arms (bitwise `same`), add
padded+CP test, then 4-dim A/B (TTFT/decode/prefill/parity) on rows 1..16, 32/33/65/100/256/4096 with cold/warm/overlap.

Artifacts (all `work/d122/`): `PLAN.md`, `REPORT.md`, `d09_cpu_diff.cpp|.out`, `test_arms.out`, `ws_probe.cpp|_on.out|_off.out`,
`manifest_check.out`, `d122_replay_apply.log`, `d122_replay_diff.txt`, `replay/`.
