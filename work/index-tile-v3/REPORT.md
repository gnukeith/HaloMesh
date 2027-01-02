# LD-DEC33 Phase B: `index_tile_v3` (128 keys x 32 rows, 0-LDS partial)

0-ULP bit-exact dense scoring for `index_tile<16, false, Emit, 1>`
(`hm_index_iu8_with_maxima`). Each wave owns 16 keys x all 32 heads, two rows
share one barrier via a pair query double buffer, and keys load straight into
VGPRs once per 32-row block. LDS drops 19,392 -> 19,712 B (partial removed, key
staging removed, 4 query slots added); barriers/key-row drop 4x.

## Scope and containment

- Deliverables only under untracked `work/index-tile-v3/` (all shell commands
  pinned with `taskset -c 8`; no `hipcc`, `ssh`, `scp`, `cargo`, GPU or
  `hw-runs/` access).
- No tracked files, global configs, or study tree files modified.
- Extra files: `index_tile_v3_vs_index_tile16_v2c.patch` (delta on top of v2c)
  and `mock_hip/hip/hip_runtime.h` (host syntax/unit-test mock, identical hash
  to v2c's mock).

## Phase 0/1 ceiling and tax map (gfx1151)

| Metric | Baseline | Floor | Ratio | Tax |
|---|---:|---:|---:|---|
| Stock `index_tile<16>` M64 N409647 | 13.602 ms / 15.79 TOP/s | 3.61 ms / 59.4 TOP/s | 0.266 | 8 WMMA per wave-row + partial LDS handoff |
| `index_tile16_v2c` same shape | 10.204 ms / 21.05 TOP/s | 3.61 ms / 59.4 TOP/s | 0.354 | ~29 instr/WMMA; 1 barrier/64 keys-row; partial load/store + group skew; query unpack/key 2x |
| v3 target (same contract) | **32-40 TOP/s** (5.4-6.7 ms) | 59.4 TOP/s | 0.54-0.67 | issue: scale FMA 12 instr/WMMA; barrier 4x lower |

DRAM check M64 N409647: unique keys 55.7 MB (2 row blocks) + logits 104.9 MB
+ maxima 13.1 MB + 139 KB q = 173.8 MB -> 0.82 ms at 212 GB/s. Query is
re-read per x tile (420 MB v3 vs 839 MB v2, 139 KB working set -> L2), AI =
214.7 GOP / 0.174 GB = 1234 OP/B. Compute-bound.

Per-wave-row instruction estimate (16 columns; v3 pair amortizes prefetch over
2 rows):

| Block | stock/v2 per 8 WMMA | v3 per 16 WMMA |
|---|---:|---:|
| WMMA | 8 | 16 |
| query/qs/weight LDS b128 | 18 | 36 |
| scale: cvt + mul + fma (`d*qs`, `*ks`, `+sum`) | 96 | 192 |
| weight: fmax + fma | 16 | 32 |
| invalid fcmp/or | ~12 | ~24 |
| exchange16 + final add + logit/max store | ~16 | ~21 |
| query prefetch loads + 4 `index_bytes` + stores | ~60 | ~60 |
| control/barrier | ~12 | ~10 |
| **Total / WMMA** | **~238 / 8 = 29.8** | **~391 / 16 = 24.4** |

Secondary wins: barriers per key-row 1/64 -> 1/256 (4x), query global/unpack
per key 2x lower (2,048 B over 128 keys), key map/locate + VGPR reload per 32
rows vs 16 (2x), group0/group1 emitter skew and partial LDS latency removed.

## Patch architecture (`index_tile_v3_vs_cand_c_v4b.patch`)

1. **128 keys x 32 rows CTA, 8 waves**. Wave `w = t/32` is also query fragment
   `j = w`; `lane = t%16` is its key column `col = w*16 + lane`; `sub = w/4`,
   `col_in_sub = (w%4)*16 + lane`. `half = (t/16)%2` is WMMA head parity.
   Each wave loops `g = 0..1` (heads 0..15, 16..31), keeping `key_reg[8]`
   (32 VGPR) and `ks_reg[4]` live across all rows.
2. **Zero-LDS partial**: for each group `tg = ((0 + e0)+...+e7)`, then
   `tg += exchange<16>(tg)` (half0 = even + odd). Final
   `out = total[1] + total[0]` = `partial1 + partial0`, exact legacy operand
   order including NaN payloads and signed zeros.
3. **Pair query double buffer**: `query[2][2][8][32]` (16,384 B),
   `qs[2][2][4][2][2][8]` (2,048 B), `weights[2][2][2][2][8]` (512 B).
   Prologue fetches pair 0 raw, builds base/lengths, unpacks pair 0, one
   barrier. Each pair prefetches rows `r+2,r+3` raw into 4x`u32`+2 scales+2
   weights overlapped with compute, unpacks to `pb^1`, one barrier per 2 rows.
   Last pair skips the trailer barrier (rows=32: 16 barriers vs v2 32+init).
4. **Direct-to-VGPR key cache**: `base[2][32]` / `lengths[2][32]` per 64-key
   sub-tile (so page source 2/8/14's 64-row pages never cross); `reload_keys`
   reads `fragment(src + col_in_sub*68)` + scales for `col<count` else zeros,
   cached on `(src, count > cached_len)`; no key LDS, no reload barrier.
   Valid-count load means unreachable keys are never read (bounds-checked in
   spec).
5. **Emission**: every wave's 16 half0 lanes cover all 128 cols; 8-lane
   `exchange<4/2/1>` blocks align to global `pos/8`; inactive rows emit in a
   prepass; sub with `len=0` masks logit to `-INF` (matches legacy dead 64-tile)
   while other sub computes; `emitted_key(high, pos/8, min(lengths,n))` and
   pinned last block `UINT32_MAX` preserved.
6. **Dispatch/grid**: legacy body moved to `index_tile_legacy`; dense `Rows=16`
   calls `index_tile16_v3<Emit>` with grid `ceil(n/128) x ceil(m/32)`. Compact
   (`candidate_ids`), Rows=4/8, and `index_iu8` unchanged. `Emit=false`
   compiles out maxima/score_key/lengths reads.

### LDS / VGPR / ISA budget

| Array | Bytes |
|---|---:|
| `base[2][32]` ptrs | 512 |
| `lengths[2][32]` | 256 |
| `query[2][2][8][32]` Bytes(16) | 16,384 |
| `qs[2][2][4][2][2][8]` | 2,048 |
| `weights[2][2][2][2][8]` | 512 |
| **Total** | **19,712** (rounded 19,968 <= 21,504) |

- Expected VGPR: v2c 144 + pair raw prefetch (+2), total[2] (+1), pair index
  regs -> **144-160**, zero spills/scratch/FP64; 16 static IU8 WMMAs, wave32.
  6 CTAs/WGP if VGPR <=144/168 gate; 5 CTAs/WGP otherwise, LDS allows 6.
- Expected TOP/s: v2c 21.0 -> **32-40** (1.5-1.9x v2, 2.1-2.5x stock); floor
  if issue-only is ~1.17x, barrier/partial/latency balance adds 1.3-1.6x.
  Acceptance on real silicon: `v3_TOP_s >= 30`, `v3_vs_v2 >= 1.35`.

## Fused kernel diff vs v2c

- v2: 16-row/64-key, `key[8][64]+ks[4][64]` LDS staging, `partial[2][64]`
  LDS write/read + group skew, 2 query slots, 1 barrier/row, 16 static WMMAs
  across 8 waves (8/wave).
- v3: 32-row/128-key, no key LDS, no partial LDS, 4 query slots (2-row pair),
  1 barrier/2 rows, 16 WMMAs/wave (32 per pair); per-key bytes/WMMA work same,
  per-key query unpack+barrier+key-map/locate halves or quarters.
- Delta file `index_tile_v3_vs_index_tile16_v2c.patch` applies on a v2c-patched
  tree; main patch applies directly on `cand-c-v4b`/`spellbreak-c-v2`.

## Spec + tests

`index_tile_v3_spec.hpp` models legacy 16x64 CTA (`emulate_legacy`), composites
4 legacy tiles into a 32x128 region, and models the exact v3 pair pipeline +
key cache (`emulate_v3`), plus `verify_layout_v3()`:
- WMMA `(head,col)` 32x128 bijection; loader/qs/weight covers + 6D layout
  round-trip; emitter 128 cols + xor1/2/4 block closure; pair slot read/write
  never alias; wave/sub ownership.
- `test_sum_order` mirrors `(h_even+h_odd)` exchange then `g1+g0`; NaN payload
  left-operand check (`0x7fc00011` preserved with runtime asm barrier).
- Fold proof: 256 UE8M0 x 1,048,577 d = 268,435,712 cases bit-equal; forbidden
  into-ks overflow / pre-multiply 0*Inf NaN checks.
- Fused + non-fused, m17/n131, m11/n129 tiny scales, ragged/null rows,
  L=409647 tail (bx=3200 start=409600, 47 logits/6 blocks, block5 pinned),
  q/k scale255, +Inf sum, weights +/-Inf/NaN, distinct NaN payloads, 4 page
  sources, locate failure pinned, ties, `Emit=false` (maxima mask all zero).
- Host harness guards: `reserve` budget error before alloc, exact peak
  formula (+12 B for 3 error words; worst default 213,091,212 B / 203.22 MiB;
  parity 206,020,104 B), boundary shapes 500922/500923, poison A=0xA5/B=0x5A,
  strict CLI, unsliced grid math (m33 32+1, m64 4096), sticky teardown gate,
  5 `std::bad_alloc` slots (query/keys/weights/lengths/page_table) all fired
  once with tracker 0 + balanced HIP.

### Verification commands and observed results (CPU 8)

```sh
cd work/index-tile-v3
clang++ -x c++ -std=c++20 -fsyntax-only -Wall -Wextra -Werror \
  -DIDX16_HOST_MOCK_ONLY index_tile_v3_bench.hip
# exit 0, 0 warnings

g++ -std=c++20 -O2 -Wall -Wextra -Werror test_index_tile_v3.cpp -o /tmp/halomesh/index-tile-v3/gcc-test
/tmp/halomesh/index-tile-v3/gcc-test
# SUMMARY checks=223 failures=0 verdict=PASS (exit 0)
# FOLD ... checked=268435712 ok=1
# ADVERSARIAL d=2 legacy=0x44000000 folded=0x44000000 into_ks=0x7f800000 pre_zero=0xffc00000
# LAYOUT_V3 checks=5904 ok=1
# SUM_ORDER tg0=0x3f800000 tg1=0x3ec00000 out=0x3fb00000 nan=0x7fc00011
# SMALL_VALID fused=2516 nonfused=2516 m11=1606
# RAGGED values=4640 err=0 ; TAIL n=409647 bx=3200 valid_cols=47 err=0 ok=1
# PAGES src=0..3 values=4884 ok=1 ; PAGES locate_fail err=1
# TIES values=4736 ; EMIT_FALSE values=2144
# HOST_BUDGET worst=213091212 parity0=206020104 eq=251658240 ok
# UNSLICED g16=(3,3) v3=(2,2) missing_row_caught=1
# EDGE_ALLOC_GUARDS slots=5 injected=5 null_edits=0
# EDGE weight_nan_payloads logit0_bits=0x7fc00002 err=3

clang++ -std=c++20 -O2 -g -Wall -Wextra -Werror \
  -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer \
  test_index_tile_v3.cpp -o /tmp/halomesh/index-tile-v3/clang-test
ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 \
UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1 /tmp/halomesh/index-tile-v3/clang-test
# SUMMARY checks=223 failures=0 verdict=PASS (exit 0, 0 ASan/UBSan/LSan lines)
```

Production v3 region extracted from the patched file and instantiated
`<true>/<false>` against the mock: `clang++ -x c++ -std=c++20 -fsyntax-only
-Wall -Wextra -Werror ... prod_check.cpp` -> exit 0.

Patch checks:
```
(cd tmp/cand && git apply --check -C3 --whitespace=error .../index_tile_v3_vs_cand_c_v4b.patch)  # OK
(cd tmp/spell && git apply --check -C3 --whitespace=error .../index_tile_v3_vs_cand_c_v4b.patch) # OK
# reapply on fresh cand -> cmp byte-identical to patched source
# v2c base + v2c.patch + v3_vs_v2c.patch --check: cand OK, spell OK
```

## Bench design (`index_tile_v3_bench.hip`)

- 3 arms: legacy `index_tile<16>` (stock), `index_tile_v2<16>` (v2c),
  `index_tile_v3<Emit>`. Interleaved A/B/C reps (rotating start), 64 MiB flush
  before every timed launch, warmup 2, reps 10, median/min/max + TOP/s.
- Parity order: 21 edge cases (same 23 total with 2 unsliced = 21+2):
  edge list identical to v2c plus distinct NaN payloads in
  `weight_neg_inf_nan` (`weights[16/17]` qNaN payloads; group1/payload order).
  Unsliced shapes `{33,131},{64,4096}` ensure `grid.y=2` for both geometry
  arms, rows 32+1 tail and 2 full blocks; raw-word compare legacy vs v2 vs v3
  with A/B poison; host validator checks -INF/maxima/pins.
- 15 sweep shapes M={16,32,64} x N={65536,131072,262144,409600,409647}
  parity slices are 32 rows (v3 row block) so v2/legacy run 2 y-blocks inside
  each slice; every launch checks err==0.
- Output: `RESULT M= N= legacy_ms= v2_ms= v3_ms= v3_vs_v2= v3_vs_legacy=
  legacy_TOP_s= v2_TOP_s= v3_TOP_s= ... correct=1`, `SIZE_BUDGET`,
  `BENCH_SUMMARY min_v3_vs_v2 geomean_v3_vs_v2 geomean_v3_vs_legacy verdict`.
- Build/run on build host:
```sh
hipcc --offload-arch=gfx1151 -std=c++20 -O3 -DNDEBUG index_tile_v3_bench.hip -o index_tile_v3_bench
taskset -c 8 ./index_tile_v3_bench
python3 kernels/tests/audit_isa.py gfx1151 ./index_tile_v3_bench
```
  Gate: VGPR <=168 (prefer <=144), SGPR <=64, LDS 19,712 B (round 19,968),
  0 spill/scratch/FP64, 16 IU8 WMMA, wave32; `verdict=PASS`, min
  v3/v2 >= 1.0 (target 1.35), v3_TOP_s 30-40.

## Red-flag scans

- `perf_redflag_scan.py --files ...`: 25 HIGH (all bench H2D/D2H + sync in
  parity/timing setup/timing event sync; justified: cold-launch timing needs
  event sync and chunked readback, not kernel path), 91 CHECK (host logging,
  alloc at setup, FP64 classified in host `top_s`/geomean, `#pragma unroll 1`
  in stock loop, atomicCAS reject, 2 flush-kernel syncthreads; false positives
  / unchanged stock). Kernel hot path: 0 new syncs/allocs/logging/FP64; waits
  only 1 sync per pair + 1 prologue.
- `ml_redflag_scan.py --files ...`: 53 CHECK NAN_MASK only (intentional
  `invalid`/err reject preserving legacy nonfinite contract + validator);
  0 HIGH. No test weakening, no hiding: edge + sweep parity raw-word compares
  run in same binary before timing.

## Not measured / next levers

- No GPU run here: actual VGPR/LDS/TOP/s must be confirmed by lead orchestrator.
- If VGPR lands >168: drop `wr` to 1 row (rows sequential) saves ~4 regs, or
  move `wr` pair prefetch after row0 compute. If WMMA issue starves, hoist all
  4 `b` WMMAs for g0/g1 ahead of scale math (needs +8 `Dot` regs, only if
  VGPR headroom). If Rows=64 wins for large N: base/lengths +768 B -> 20,480 B
  still <=21,504; for M=16/32 no row gain, only M=64 prologue halves (test
  option, current 32 avoids small-N CTA tail quantization).

## Cleanup

Scratch `/tmp/halomesh/index-tile-v3` removed after final checks; worktree has
only untracked `work/index-tile-v3/`. No processes/branches/global changes.

## SHA-256

```text
b3033cd6bd9ce101b8c6923dba5e0b793c788efecf914a3ff05f6d9dd0a2a728  index_tile_v3_vs_cand_c_v4b.patch
9375128eba0422636228fa3324d59914ff2d66c6c5ba3599cadfb92e680bd41e  index_tile_v3_vs_index_tile16_v2c.patch
010cd2bba0bb51ebc26d15d5aba3daa07e6aaea5cc1ebcfe62f3d16677859d4f  index_tile_v3_spec.hpp
def253de2c27b58008098e49f14c579856175c235b65cb4a1cf65449ff9b0243  index_tile_v3_bench.hip
f64ca1111f992ebd422d02ca847c739784eff689bd69a334facdec3739420607  test_index_tile_v3.cpp
984870ec771b54b8b3c2aef8a8b58eabdd68504d605a7914eee8baeec74d07d3  mock_hip/hip/hip_runtime.h
```
