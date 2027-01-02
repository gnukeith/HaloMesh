# LD-DEC23 implementation report: Routed U2 W13 BM64 LDS stage reuse

[Local workflow details omitted.]
Scope: `kernels/hip/linear.hip` (`grouped_tile` / `grouped_project`, U2 routed W13 BM64).

Containment: no tracked repo files edited; no `hipcc`, `ssh`, `scp`, `cargo`, GPU access, or `hw-runs/` access. All compilation and test runs used host `g++`/`clang++` pinned to `taskset -c 6`. Deliverables live under untracked `work/w13-bm64-lds-reuse/`.

## Result

- Stock `grouped_project<true,false,64u,Panel::padded,U2<hm_moe_grouped>>`: **175 VGPR / 62 SGPR / 52,608 B LDS / 32 static WMMA / 256 threads** (2 CTAs/WGP, 4 waves/SIMD).
- Patched kernel: **35,072 B LDS** (-17,536 B, 33.3%) by serializing the W1 and W3 projection phases over one shared depth-4 weight panel behind barriers that retire every read before the next write. Predicted residency: **3 CTAs/WGP, 6 waves/SIMD (+50%)** on 128 KiB WGP LDS.
- Non-persistent 64-row pass, K32 rounding (`v_rndne_f32`), scale/accumulation order, and the depth-4 (K=128) prefetch pipeline are preserved; every per-output FP operation sequence is identical to stock. The CPU oracle verifies bit-exact equality of all FP32 accumulators, quantized `mid` outputs, `mid_scale`, and error state for stock vs patched schedules, including ragged tiles, partial K chunks, patched U2 scales, and NaN/±inf cases.
- `Routed W2 BM64` is unchanged at **35,072 B** (still 3 CTAs/WGP); exact byte analysis and the 4-CTA/WGP requirement are documented below. The projection union does not apply to a single-projection kernel.
- Not verified here (environment-forbidden): hipcc compile resource counts (VGPR/SGPR/spills) and real-silicon speed. `w13_bm64_v2_bench.hip` is the standalone gfx1151 harness for that next gate.

## 1. Baseline resource facts (cand-c-v4b-cross)

From `cand-c-v4b-cross/runtime-isa.log` (same figures cited by A42/independent reviewer audit for v6):

| Kernel | Line | VGPR | SGPR | LDS B | Static WMMA | Threads |
|---|---:|---:|---:|---:|---:|---:|
| `grouped_project<true,false,64u,padded,hm_moe_grouped>` | 718 | 175 | 41 | 52,608 | 32 | 256 |
| `grouped_project<true,false,64u,padded,U2<hm_moe_grouped>>` | 737 | 175 | 62 | 52,608 | 32 | 256 |
| `grouped_project<false,false,64u,padded,hm_moe_grouped>` (W2) | 729 | 129 | 38 | 35,072 | 32 | 256 |
| `grouped_project<false,false,64u,padded,U2<hm_moe_grouped>>` (W2) | 740 | 130 | 44 | 35,072 | 32 | 256 |

## 2. Exact LDS byte budget and residency proof

Every panel is 4,384 B: `BfTile<64>` (4 strips x 64 rows x 16 B) = 4,096 B, scales = 64 floats = 256 B, padding = 8 words = 32 B.

Stock W13 BM64 (`First=true, Shared=false, Rows=64, Panel::padded`):

| Buffer | Count | Bytes each | Total |
|---|---:|---:|---:|
| `a[4]` (`ActTile`: 4,096 data + 256 scale + 32 pad) | 4 | 4,384 | 17,536 |
| `weights[2][4]` (`Tile<64>`: 4,096 data + 256 scale + 32 pad) | 8 | 4,384 | 35,072 |
| **Total** | **12** | | **52,608** |

Patched W13 BM64 (`planes = 1`):

| Buffer | Count | Bytes each | Total |
|---|---:|---:|---:|
| `a[4]` | 4 | 4,384 | 17,536 |
| `weights[1][4]` (shared by W1 phase then W3 phase) | 4 | 4,384 | 17,536 |
| **Total** | **8** | | **35,072** |

Occupancy model (WGP LDS = 128 KiB = 131,072 B; allocation granule 512 B; 4 SIMDs/WGP; 8 warps/CTA):

- Stock: `ceil512(52,608) = 52,736 B`; `floor(131,072 / 52,736) = 2 CTAs/WGP` -> 16 warps/WGP -> **4 waves/SIMD**.
- Patched: `ceil512(35,072) = 35,328 B`; `floor(131,072 / 35,328) = 3 CTAs/WGP` -> 24 warps/WGP -> **6 waves/SIMD (+50%)**.
- 3-CTA/WGP threshold: largest 512-multiple <= 131,072/3 = 43,690.67 is **43,520 B** (3 x 43,520 = 130,560 <= 131,072; 3 x 44,032 = 132,096 > 131,072). `35,072 <= 43,520` with 8,448 B slack.
- 4-CTA/WGP threshold: **32,768 B** (4 x 32,768 = 131,072).

VGPR analysis:

- Formula: `waves/SIMD = min(16, floor(1536 / roundup(VGPR, 24)))`, `CTAs/WGP = floor(4 * waves/SIMD / 8)`.
- Stock `V = 175` -> `roundup(175,24) = 192` -> `floor(1536/192) = 8 waves/SIMD` -> VGPR allows 4 CTAs/WGP; **LDS (2 CTAs/WGP) is the sole binding limit**.
- 3 CTAs/WGP needs `waves/SIMD >= 6` -> `roundup(V,24) <= 256` -> **`V <= 240`** (`V = 240 -> 6 waves -> 3 CTAs`; `V = 241 -> roundup 264 -> 5 waves -> 2 CTAs`).
- The patch adds no new long-lived arrays or accumulators. Live state is identical to stock: `result[2][2][8]` (32 regs), `next_w[2][1]` (2 x 20 B), `next_x[4]` (4 x 16 B), `next_scale[4]` (4 regs). The second weight-plane index disappears; per-projection temporaries are unchanged. Expected VGPR stays near 175 and must stay `<= 240` to retain 3 CTAs/WGP (and `<= 256` to avoid spills under the 256-VGPR cap).
- `hipcc` was forbidden, so the compiled VGPR/SGPR/spill count for the patch is **not measured here**. The bench prints `hipFuncGetAttributes` (`sharedSizeBytes`, `numRegs`, `localSizeBytes`) and fails if `localSizeBytes != 0` or LDS bounds are violated. Note the task's `<= 168 VGPR` target is stricter than required: any `V <= 240` keeps 3 CTAs/WGP; the stock kernel is already 175.

Bank-conflict invariants (checked at compile time and runtime by `w13_bm64_v2_spec.hpp`):

- `padding[8]` retained: stage stride 4,384 B ≡ 32 B mod 128 B = 8 banks; 4 stages spread across banks 0/8/16/24.
- Weight scale staging: 8 rows x 4 stages per warp write 32 distinct banks (one scalar write per bank).
- Activation strip staging: each 8-lane hardware quarter writes 8 distinct 16-B bank groups (all 32 banks); identical to stock.
- Activation scale staging keeps the stock 2-way row-pair profile (`scale[0][k]` and `scale[1][k]` are 32 banks apart); no conflict is made worse.
- No new LDS accesses added; data strip layout `strip_row(r, j) = r ^ 2j` is unchanged.

## 3. Patch design

Diff: `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` (235 lines, `kernels/hip/linear.hip` only).

1. New helper `grouped_columns2<Shared, W>`: extracts the existing `columns == 2` body verbatim (WMMA lo+hi pair for `c0`/`c1`, `rint` at K32 for `!Shared`, `p * sx`, `fmaf(s, sw, result)`). No arithmetic reordering.
2. `constexpr bool phased_weights = First && !Shared && Layout == Panel::padded && Rows == 64;` with `static_assert(columns == 2 && depth == 4 && projections == 2)`. `planes = phased_weights ? 1 : projections`; `__shared__ W weights[planes][depth]`.
3. Non-phased instantiations (W2, Shared BM64, BM16/32, compact layouts) keep the original schedule, loop nesting, barriers, prefetch and LDS size. The only shared-code change is inlining the same staging/fetch/compute statements through lambdas/helper.
4. Phased W13 schedule per K=128 chunk (`z += 4`):
   - load `next_x[4]` / `next_scale[4]` (unchanged);
   - `[z > 0] sync_lds()` (A: retire previous W3 reads of `a` and the shared panel);
   - `q = 0`: stage W1 into `weights[0][0..3]` (U2 unpack_scale2 as before) + stage activations; `sync_lds()` (B2); prefetch W1(z+128); compute W1 for `b = 0..3` in ascending order;
   - `sync_lds()` (C: retire every W1 read before W3 overwrites the panel);
   - `q = 1`: stage W3 into `weights[0][0..3]`; `sync_lds()` (D); prefetch W3(z+128); compute W3 for `b = 0..3` in ascending order.
   - Barriers: 3 on z=0, 4 per later chunk (stock: 1 on z=0, 2 per later chunk). Inactive waves (`base >= tile.rows || col >= n`) still stage and hit all barriers; their compute is skipped by a guard instead of `continue` (a `continue` inside the projection loop would deadlock the later barriers).
5. Prefetch latency: W1(z+128) is fetched after q=0 staging and consumed at next chunk's q=0 staging (>= full 32-WMMA chunk window). W3(z+128) is fetched after q=1 staging and consumed at next chunk's q=1 staging (>= full 32-WMMA chunk window plus next chunk's q=0 work). Global activation loads sit at the same position as stock.
6. Scope: also benefits non-U2 routed W13 BM64 (`hm_moe_grouped` line 718) since it is the same template instantiation; W2 and Shared kernels unaffected.

## 4. Bit-exact parity proof

For output element `(q, j, row, col)` in stage `b` of chunk `z`:

- Stock computes, for `b = 0,1,2,3` within each chunk:
  1. `p = wmma(lo_row, w_col_half0, 0)`
  2. `p = wmma(hi_row, w_col_half1, p)`
  3. `p_i = rint(p_i)` (`!Shared`, K32 boundary)
  4. `s_i = p_i * sx_i`
  5. `result[q][j][i] = fmaf(s_i, sw, result[q][j][i])`
- Patched computes the identical five steps for the same `b` in the same ascending order within each chunk and each `q`; only the outer interleaving of the two independent accumulators `result[0]` and `result[1]` changes. `result[0]` and `result[1]` write disjoint memory and are never mixed until the epilogue (`finish_hidden(result[0][..], result[1][..], route)`), which is unchanged.
- Operand bits are identical: staging decodes the same FP4 bytes with `IntegerDot=true`, the same U2 scale bytes (`unpack_scale2`), and the same activation BF16 values/scales into byte-identical `Tile<64>`/`ActTile` panels.
- Epilogue (`finish_hidden`, `maximum<16>`, `activation_scale`, `mx_group_scale`, `round_e4m3`, `mid_scale`/`mid` stores) is byte-for-byte unchanged.

Note on K32 rounding: E2M1 weights with `IntegerDot=true` decode to integer multiples of 512 (verified: 0, ±512, ..., ±6144) and E4M3-grid activations are multiples of 2^-9, so exact IEEE FP32 products are integers. gfx1151 WMMA can still leave low fractional bits (per `formats.hpp`), which is why `rint` is mandatory in hardware; both arms retain it at the identical points. The CPU oracle's mutation test uses fractional BF16 inputs to prove that dropping `rint` or reversing K32 stage order is detected bitwise in the raw FP32 accumulators (crafted chunk H/1/1/0 gives H vs H+2).

Scale-order preservation: `(rint(p) * sx) * sw` (then fused add) is kept. Unit tests include kernel-domain counterexamples where `(p*sx)*sw != p*(sx*sw)` (min activation scale `2^-32` times `scale(0) = 2^-127`: `(2^100 * 2^-32) * 2^-127 = 2^-59` finite vs `2^100 * (2^-32 * 2^-127) = 0`) and where fused `fmaf(s, sw, -1)` differs from separate multiply-subtract.

## 5. Aliasing / lifetime invariants and CPU oracle

`w13_bm64_v2_spec.hpp` (pure C++20):

- Byte-exact mirrors of `BfTile<64>`, `ActTile`, `Tile<64>`, `StockW13Shared` (52,608 B), `V2W13Shared` (35,072 B), `StockW2Shared` (35,072 B), with `static_assert` on every size, occupancy threshold, VGPR cap, and bank invariant.
- `LdsLifetimeChecker`: per-byte epoch model. Rule: every write-after-read and write-after-write to shared bytes requires an intervening barrier, and every read requires an intervening barrier after its producing write. Slot maps come from the real struct offsets; V2's 8 slots reuse the same addresses as stock's first 8 (`a[0..3]`, `weights[0][0..3]`) and drop stock's second projection plane.
- `run_lifetime_schedule`: runs stock (`2*chunks - 1` barriers) and phased (`4*chunks - 1` barriers) schedules; verifies phased is hazard-free and that dropping any of the four barriers (top, staging, projection, W3 staging) produces a violation (checked in tests).
- CPU field-exact oracle: mirrors `bits/real/expand/bf16/scale/perm/fp4_bf16<IntegerDot=true>/round_e4m3/activation_scale/inverse_activation_scale/mx_group_scale/swiglu/projected_swiglu/finish_hidden/patch/unpack_scale2/maximum<16>` and simulates all 256 threads, the real LDS layouts, precedence/scale indexing, K32 rint, stage prefetch, barriers and epilogue. WMMA is modeled as fused FP32 accumulation of 16 BF16 products (deterministic; stock and V2 issue identical WMMA pairs on identical fragments per output).
- `compare_cta` runs stock and phased on 0xA5-poisoned output buffers and compares bit-for-bit: raw FP32 accumulators (256 threads x 2 projections x 2 columns x 8 rows), quantized `mid`, `mid_scale`, error code, poison coverage, and lifetime reports.

## 6. Routed W2 BM64 exact bytes (4 CTAs/WGP not reached by this patch)

W2 BM64 (`First=false, Shared=false, Rows=64, padded`) has one projection:

| Buffer | Count | Bytes each | Total |
|---|---:|---:|---:|
| `a[4]` | 4 | 4,384 | 17,536 |
| `weights[1][4]` | 4 | 4,384 | 17,536 |
| **Total** | **8** | | **35,072** |

- Residency unchanged: 3 CTAs/WGP (35,072 x 3 = 105,216 <= 131,072; 35,072 x 4 = 140,288 > 131,072).
- 4 CTAs/WGP requires LDS <= **32,768 B**; deficit = **2,304 B** = 8 x (256 scale + 32 padding). Payload alone is 8 x 4,096 = **32,768 B exactly**, so reaching 4 CTAs/WGP requires zero LDS bytes for scales and padding (moving both activation and weight scales out of LDS, or storing fewer than 8 live panels).
- The projection union does not reduce a single-projection kernel. A candidate follow-up is a two-phase staging with 6 panels (`a[4]+w[2]` or `a[2]+w[4]` = 26,304 B <= 32,768 B; VGPR 130 allows 10 waves/SIMD, >= 8 needed for 4 CTAs/WGP) at the cost of +2 barriers per chunk and half-chunk prefetch staggering. That changes the pipeline materially (the prior 144-VGPR / 26,112 B streaming variant regressed +43% on gfx1151), so it is left out of this single-purpose patch and needs its own silicon ABBA run. `w13_bm64_v2_spec.hpp` static-asserts the exact W2 budget and 4-CTA threshold.

## 7. Deliverables and SHA-256

All under `work/w13-bm64-lds-reuse/`:

| File | Bytes | SHA-256 |
|---|---:|---|
| `w13_bm64_lds_reuse_vs_cand_c_v4b.patch` | 11,556 | `952e070361f548ee388017127ee2eeb6c532d1543649a9899e11fd6f466248ec` |
| `w13_bm64_v2_spec.hpp` | 41,510 | `5dd2f0c436471a3ee706d2722d0ce7148c1a6258c3a095f5071b15e7f21fd4` |
| `w13_bm64_v2_bench.hip` | 41,827 | `4557fb744253a9b5ac50a2b55d213597bed039dbee5f3e9125cc0af0cd13e527` |
| `test_w13_bm64_v2.cpp` | 32,851 | `7a035a1010a7f6171d11f896f4bdc30041bc0e02d49857733dd748093d65a669` |
| `REPORT.md` | this file | (self-reference omitted) |

## 8. Verification evidence (CPU 6 only)

### 8.1 Patch applies cleanly to both trees

```
cd /tmp/w13bm64-check-a   # clean copy of cand-c-v4b-cross/src/kernels/hip/linear.hip
git apply --check -C3 --whitespace=error .../w13_bm64_lds_reuse_vs_cand_c_v4b.patch
CHECK_A_OK
cd /tmp/w13bm64-check-b   # clean copy of spellbreak-c-v2-cross/src/kernels/hip/linear.hip
git apply --check -C3 --whitespace=error .../w13_bm64_lds_reuse_vs_cand_c_v4b.patch
CHECK_B_OK
```

### 8.2 Host HIP-mode syntax/type check (clang++, not hipcc)

```
clang++ -x hip --cuda-host-only -fsyntax-only --offload-arch=gfx1151 -std=c++20 \
  -DHM_TARGET_WGPS=20 -I.../cand-c-v4b-cross/src/kernels/include -I.../kernels/hip \
  linear.hip(patched)   # exit 0, zero diagnostics
clang++ -x hip --cuda-host-only -fsyntax-only --offload-arch=gfx1151 -std=c++20 \
  -O2 -Wall -Wextra -Werror w13_bm64_v2_bench.hip   # exit 0, zero diagnostics
```

A deliberate undeclared identifier injected into the phased branch of either file is caught by this check, confirming the phased instantiations are actually being type-checked. This is a host-side parse/type check, not a GPU compile.

### 8.3 Tests

GCC `-O2 -Wall -Wextra -Werror`:

```
layout_and_budget                PASS (73 checks so far)
lifetime_checker                 PASS (115 checks so far)
primitives                       PASS (286 checks so far)
k32_rounding_and_scale_order     PASS (318 checks so far)
u2_scale_unpacking               PASS (33593 checks so far)
stock_vs_v2_parity               PASS (33842 checks so far)
oracle_hand_check                PASS (34245 checks so far)
nan_inf                          PASS (34308 checks so far)
TOTAL: 34308 checks, 0 failures
elapsed=1.19s
```

Clang ASan+UBSan (`-fsanitize=address,undefined`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`, `UBSAN_OPTIONS=halt_on_error=1:print_stacktrace=1`):

```
TOTAL: 34308 checks, 0 failures
elapsed=2.20s
```

GCC with `-DW13_SPEC_USE_UPSTREAM` cross-checking the ported primitives against the real `formats.hpp` and `packed.hpp` (all 256 scale bytes, exhaustive 16-bit FP4 patterns, 5,000 random float sweeps for `bf16`/`round_e4m3`/`activation_scale`/`inverse_activation_scale`/`swiglu`/`projected_swiglu`, patched `unpack_scale2` over 4,096 scales):

```
TOTAL: 190460 checks, 0 failures
elapsed=1.29s
```

Test coverage summary:

- `layout_and_budget`: exact struct sizes (4096/4384/52608/35072), occupancy math (2->3 CTAs/WGP, 4->6 waves/SIMD, 43,520 and 32,768 thresholds), VGPR cap formula (175/192/193/240/241), W2 exact gap (2,304 B), bank-conflict invariants, slot aliasing addresses.
- `lifetime_checker`: stock and phased hazard-free for 1..4 chunks; barrier/read/write counts; 6 barrier-drop mutations all detected with the expected rule.
- `primitives`: golden values, power-of-two scale invariants, `round_e4m3` grid/bounds, `finish_hidden` NaN/inf rejection; upstream header cross-check.
- `k32_rounding_and_scale_order`: round-to-nearest-even at 0.5 boundaries, scale-order counterexamples, fused-fma counterexample, `maximum<16>` reduction.
- `u2_scale_unpacking`: all 256 LUT values x 16 positions x 4 codes, exception patches (mask bit order, base+popcount, page indexing), full oracle run with patches enabled.
- `stock_vs_v2_parity`: ragged tile rows (1,3,7,16,17,31,32,63,64), partial chunks (blocks 1,2,3,5), ragged widths (hidden 32/64/96/128, inactive half-wave columns), real V4.1 shape (K=5120, H=768, 64-row + 16-row + shifted 64-row tiles, starts 0/64/384/704), non-grid BF16 parity, mutation sensitivity (reversed K32 stage order H vs H+2; missing K32 rint).
- `oracle_hand_check`: deterministic 1x32 single-block case matching hand-computed 4096 -> 2048 -> swiglu -> E4M3/scale outputs bit-for-bit and untouched poison bytes.
- `nan_inf`: NaN/±inf activations, routes, activation scales, U2 scale byte 255 (reject + NaN scale), finite overflow with scale 254; stock/V2 parity, error equality and poison coverage.

## 9. gfx1151 standalone benchmark (`w13_bm64_v2_bench.hip`)

- Build: `hipcc --offload-arch=gfx1151 -std=c++20 -O3 w13_bm64_v2_bench.hip -o w13_bm64_v2_bench`.
- Flags: `--reps 10 --warmup 2 --flush-mb 64` (defaults match the task).
- Shape matrix: M in {1024, 2048, 4096}, K=5120, H=768, E=384, balanced and skewed routing (balanced = 16/32/64 rows per expert, 384 tiles; skewed hot/warm/cold = 408/440/568 tiles with up to 1,024 rows on a hot expert).
- Queries `hipFuncGetAttributes` for both kernels: asserts Arm A static LDS in [52,608, 52,736], Arm B static LDS in [35,072, 43,520], `localSizeBytes == 0` (no spills), prints `numRegs` and `maxThreadsPerBlock`.
- `< 240 MiB` `MemTracker` pre-check: planned worst case 234,484,832 B = **223.62 MiB** < 240 MiB (limit 251,658,240 B, slack 17.17 MB). Every `hipMalloc` re-checks `current + bytes < limit`.
  - Compact scratch (`out[m,k] + 2 scale planes`, `mid[6m,H]`, `mid_scale[6m,H/32]`) instead of the full `GroupedScratch` 6m*K reservation; the compared kernel only reads `out[src]` for `src < m`.
  - 20-expert weight arena (79,872,000 B = 76.17 MiB) with all 384 expert descriptors aliased modulo 20; per-expert stride 3,993,600 B is 24x the 32 MiB MALL, so tiles still stream from DRAM.
- 0xA5 poisoning of `mid` and `mid_scale` before every launch (parity and timed runs); parity asserts zero 0xA5 values remain and compares full buffers byte-for-byte plus error flag.
- Phase 1 runs parity for every shape/routing before any timing; Phase 2 runs warmup then interleaved AB/BA reps, each sample preceded by poison + 64 MiB flush sweep, timed with HIP events; emits per-arm median/min/max, useful TFLOPS (`24*M*H*K` FLOP = 2 projections x 6M rows x 2HK), samples, final `{"correct":true}`.
- Host-side HIP-mode type check passed with `-Wall -Wextra -Werror`. **Not compiled with hipcc and not run on hardware** per containment rules.

## 10. Limitations / next gate

1. Compiled VGPR/SGPR/spill counts and real speed are unmeasured (hipcc/GPU forbidden). Next gate: build `linear.hip` with hipcc on the dev build host, confirm LDS `35,072 B` and VGPR `<= 240` (target near 175, 0 spills), then run `w13_bm64_v2_bench.hip` and the 400K cold prefill ABBA with exactness checks.
2. Trade-off to watch on silicon: +2 barriers per K=128 chunk for W13 (4 vs 2; +80 barriers per CTA over K=5120) and double activation-fragment LDS reads in the compute phase (q=1 re-reads `a[b]`). These are offset by 6 vs 4 waves/SIMD; the barrier count is the main regression risk if occupancy does not convert.
3. Empty `a[4]` staging reads for partial chunks and the `if (z + b >= blocks) break` behavior are unchanged.
4. `Routed W2 BM64` 4-CTA/WGP (<= 32,768 B) remains open; exact accounting and the 26,304 B two-phase option are in section 6.
