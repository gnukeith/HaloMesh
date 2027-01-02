# D04 PLAN | compute-once Engram activation operand, producer + consumer kernel prototype

Preliminary only. L3 host prototype plus source-level accounting. No device, no network,
no approval, no production edit. Reference tree: `../reference-v8/kernels` (read-only).

## 1. Current full path and cost

Engram projection, v8, `apply_engram` (`runtime/src/forward.cpp:368-475`):

1. `ops::dequant_engram_rows` -> `k_dequant_engram` (`runtime/src/runtime_ops.hip:731-749`,
   launched `<<<rows,256>>>` at `:5177-5179`). Per row, 8 slots of
   `HM_ENGRAM_ROW_SLOT_BYTES` = 272 (`transport/include/halomesh_transport.h:572`,
   256 E4M3 + 8 UE8M0 + 8 pad). Writes 2048 BF16 to `e.eng_embed`.
2. `hm_fp8_ue8m0_gemm_wmma_bf16(ctx, x, w, HM_FP32, cnt, 25600, 2048)`
   (`forward.cpp:463`), `blocks = 2048/32 = 64`, `linear<true>` (`hip/linear.hip:635-651`).
3. That consumer re-derives the activation operand once per output-column tile:
   - `m == 1`: `gemv<true,false,32>`, 256 threads, 8 columns/block, `grid.x = 3200`,
     `quant_strip` (`linear.hip:179-196`, called `:223`).
   - `m <= 32`: `small_gemm<true,8,Bands>`, `grid.x = 1600`, inline `:375-379`.
   - `m in 33..64`: `gemm<true,64>`, `grid.x = 400`, inline `:546-559`.
   - `m >= 65`: `gemm<true,128>`, `grid.x = 200`, inline `:546-559`.
   Repetition factors 3200 / 1600 / 400 / 200 per row group, matching the A65 table.
   `gemm_cols` (`hip/formats.hpp:32-37`) and `ProjectionSlice::launch`
   (`runtime_internal.hpp:1861-1872`) select the branch.
4. Group conversion itself: `peak<8|16>` (`linear.hip:70-77`) -> 15-bit integer magnitude max,
   `reject` if `>= 0x7f80`, `fmaxf(1e-4f, expand(high))`; 4-lane `maximum<4>` or
   `__shfl_xor` tree; `activation_scale` / `inverse_activation_scale`
   (`formats.hpp:174-180`); `round_e4m3` (`formats.hpp:184-189`) per element.
   The WMMA paths keep the 16-bit BF16 code; `gemv` widens to `_Float16` pairs.

## 2. Work to remove

The consumer recomputes `peak` + `activation_scale` + `round_e4m3` from the same 32 BF16
values in every output tile. Those three are pure functions of the 32 values, independent of
output column, weight, peer and user. Move them to the producing wave, store the already
rounded operand once, and let each consumer tile load it.

Two candidate operand planes, both per 32-value group:

- **Pre-expanded**: 32 BF16 codes + 1 biased exponent byte = 65 B/group.
- **Packed**: 32 signed E4M3 codes + 1 biased exponent byte = 33 B/group.

Stock read is 64 B/group plus the conversion. No cache, no cross-user or cross-request reuse,
no lookup table, no weight change, no non-Engram caller touched.

## 3. Assumptions

- `sx` is always a normal positive power of two, so one biased exponent byte reproduces it
  bit-exactly. To be proved, not assumed.
- `round_e4m3` output for the Engram producer's value space is always an E4M3 grid point,
  `+-0`, `+-0x7f80` or `0x7fc0`. To be proved by exhaustive sweep.
- Device and host agree on `fmaxf`, `fabsf`, `+`, `-`, `*`, `bits`/`real` for these
  operands. `hip/*.hip` is built without `-fno-fast-math` and without `-ffp-contract=off`
  (`kernels/CMakeLists.txt:31`); `runtime_ops.hip` is built with both
  (`runtime/CMakeLists.txt:63-66`). Neither conversion site contains a multiply-add, so
  contraction cannot apply. To be stated as a residual risk, not hidden.
- `maximum<4>` and the `__shfl_xor` tree are exact maxes here because every strip peak is
  `>= 1e-4` and never NaN. To be checked over the whole input space.
- `padded_projection` (`forward.cpp:23-40`) copies `x` with a fixed 2048-element stride.
  For the Engram call `launch == cnt` whenever `tile.offset == 0`, so the padded branch is
  normally unreachable; the prototype keeps it on the stock path regardless.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: remove ~11 source-level FP/bit operations per activation element from a loop
that repeats 200-3200 times, i.e. from every output tile of a 25600-column projection.
Pre-expanded costs +1 B/group of read traffic and 0 decode operations, so it is a strict
improvement over stock on both axes. Packed saves 31 B/group but needs decode arithmetic.

Counterargument, and it is the decisive one for the packed arm: `fp8_bf16x4`
(`formats.hpp:160-170`) plus a per-lane zero mask is itself ~6-9 operations per element,
because adding the group exponent to a zero code corrupts signed zero. So packed may remove
little arithmetic while adding an escape branch for non-finite groups. If so, the only packed
advantage is bytes, which only pays if a 4096 B activation row does not stay resident across
200-3200 blocks. A65 left exactly this open (`a65/REPORT.md:33`).

## 5. Minimal disproof

1. Host differential on the verbatim conversion sources: stock consumer conversion versus
   pre-expanded decode versus packed decode, over the Engram producer's actual output space.
   Zero-bit tolerance on all 32 operand codes and on the scale.
2. If any input in the producer's reachable space makes either arm differ from stock, the arm
   is dead. Sweep all 2^8 x 2^8 (E4M3, UE8M0) singletons, all 2^16 BF16 magnitudes, and random
   32-value groups including all-zero, signed-zero, subnormal, inf and NaN mixes.
3. Mutants must be caught: dropped zero sign, dropped 1e-4 floor, dropped carry in
   `activation_scale`, cross-group exponent aliasing, unrounded operand, plain float max
   instead of the 15-bit magnitude max.

## 6. Exactness

Zero-bit tolerance on the 32 operand codes, the group scale, the `err` flag and the number
of `reject` calls that matter (`reject` is `atomicCAS(err,0,code)`, so only the first
writer is observable). No change to `dot`, `accumulate`, WMMA order, partial sums, final
casts, rank order, launch geometry, guard handling or cancellation. New planes are per-lane
per-chunk scratch owned exactly like `eng_embed` (`workspace.cpp:35-39,110`), fully
overwritten on every producer launch including the guard-failure path.

## 7. Independent validation

`host/diff.cpp` compiles the actual `hip/formats.hpp` unmodified plus verbatim extracted
line ranges of `hip/linear.hip` and `runtime/src/runtime_ops.hip` (manifest of ranges plus
SHA-256 of each source). It does not execute WMMA, `fdot2`, `dot`, `accumulate` or the
launch path; those are untouched by the patch, so their exactness is by construction. Blind
review including independent reviewer remains outstanding and is not mine to grant.

## 8. Future isolated hardware protocol

Single rank first. Freeze source, weights, clocks, graphs and power. Interleave
control/candidate/control, at least ten trials, paired 95% intervals. Shapes 1/4/8/16/17/32/
33/64/65/255/256 rows, clipped tiles, cold masks, signed zeros, subnormals, invalid bytes,
two isolated principals, miss-only workload. Measure conversion instructions in ISA, LDS
occupancy, DRAM and cache bytes, and the whole Engram stage. Keep the control if a stage saves
20% with a positive paired bound and no full-path metric regresses.

## 9. Retention and fallback experiment

Two independent switches: producer writes the operand plane, consumer reads it. With either
off the path is byte-identical to stock. Rollback is one flag plus deleting two scratch
planes; the BF16 row keeps being produced, so the allgather and padded branches are unaffected.
A/B the four arms one change at a time: stock, pre-expanded, packed, both planes off.
