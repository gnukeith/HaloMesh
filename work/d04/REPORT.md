# D04 | compute-once Engram activation operand: producer and consumer kernel prototype

Evidence level **L3**: host prototype plus source-level accounting. No device, no
network, no approval, no production edit, no commit. Nothing here qualifies a
performance claim.

## 1. Verdict

**The proposal survives as an exact transformation.** The Engram consumer currently
recomputes `peak -> activation_scale -> round_e4m3` for the same 32 activation values
once per output-column tile, which is 3200, 1600, 400 or 200 times per row depending on
the shape. Those three steps depend on no output column, weight, peer or user, so the
producing wave can run them once and store the already rounded operand.

- **Pre-expanded operand plus one scale byte** is the smallest patch and is strictly no
  worse than stock on both axes: it reads 65 B per group instead of 64 B and performs
  no per-element arithmetic at all (about 3 operations per group for the range mask and
  the scale decode). This is the arm wired into the kernel patch.
- **Packed operand plus one scale byte** halves the read to 33 B per group but needs a
  decode of about 6 operations per element plus an escape path for non-finite groups.
  It is exact on the host, but it is **not** wired into the kernel patch, because the
  byte saving only pays if the row does not stay resident across 200 to 3200 blocks, and
  only a device run can settle that.
- The choice between the two arms is **bytes versus arithmetic**. Both are exact; the
  arithmetic difference is roughly 14 operations per element (stock) against 0
  (pre-expanded) against about 6 (packed).
- Three real defects were found and fixed while building this, one of them a wrong
  result in the first draft of the patch (section 6).

## 2. What is in this directory

| path | what |
|---|---|
| `PLAN.md` | the plan written before the work: path, cost, assumptions, disproof |
| `proto/engram_operand.hpp` | the operand header: scale byte, strip peak, expand, pack, unpack, floor byte |
| `proto/mkpatch.py` | copies the read-only tree, applies 23 anchored edits, emits the diff |
| `out/d04.patch` | the kernel patch: 8 files, +307/-38 |
| `host/extract.py` | verbatim line-range extraction plus a SHA-256 manifest |
| `host/shim.hpp` | HIP stand-ins so the verbatim device sources run on the CPU |
| `host/diff.cpp` | the differential: reference shapes, candidate arms, mutants, index check |
| `host/run.sh` | extract, build, run; the harness exit status is the result |
| `out/diff.log` | the differential output |
| `out/manifest.txt` | every extracted range with its source and text SHA-256 |
| `out/syntax.log` | the offline front-end checks and the device-pass probe |
| `CROSS_COMPILE.md` | what the coordinator must run to get object code |

## 3. The path being shortened

In `../reference-v8/kernels`, `apply_engram` (`runtime/src/forward.cpp:368-475`) does:

1. `ops::dequant_engram_rows` runs `k_dequant_engram`
   (`runtime/src/runtime_ops.hip:731-749`, launched `<<<rows,256>>>` at `:5177-5179`).
   Each row is 8 slots of `HM_ENGRAM_ROW_SLOT_BYTES` = 272 bytes: 256 E4M3 values,
   8 UE8M0 scales, 8 pad (`transport/include/halomesh_transport.h:572`). It writes 2048
   BF16 values into `e.eng_embed`.
2. `hm_fp8_ue8m0_gemm_wmma_bf16(ctx, x, w, HM_FP32, cnt, 25600, 2048)`
   (`forward.cpp:463`) runs `linear<true>` (`hip/linear.hip:635-651`) with
   `blocks = 2048/32 = 64`.
3. That consumer re-derives the operand once per output tile: `m == 1` uses
   `gemv<true,false,32>` with 256 threads, 8 columns per block, `grid.x = 3200` and
   `quant_strip` (`linear.hip:179-196`, called at `:223`); `m <= 32` uses
   `small_gemm<true,8,Bands>` with `grid.x = 1600` and the inline conversion at
   `:375-379`; `m` in 33..64 uses `gemm<true,64>` with `grid.x = 400`; `m >= 65` uses
   `gemm<true,128>` with `grid.x = 200`, both with the inline conversion at `:547-558`.
4. The conversion itself is `peak<8|16>` (`linear.hip:70-77`), a 15-bit integer
   magnitude maximum, `reject` when it reaches `0x7f80`, then `fmaxf(1e-4f, expand(high))`,
   a 4-lane `maximum<4>` or a `__shfl_xor` tree, `activation_scale` /
   `inverse_activation_scale` (`formats.hpp:174-180`) and `round_e4m3`
   (`formats.hpp:184-189`) per element.

## 4. The prototype

**Producer.** `k_dequant_engram_operand` in `runtime/src/runtime_ops.hip` keeps the stock
decode and lane assignment (thread `d` owns element `d` of a 256-value column, so one
32-value group is exactly one wave32) and adds, once per group: an 8-lane integer
magnitude maximum, the same `reject` condition, the 1e-4 floor applied per 8-value strip,
`hm::maximum<32>` over the four floored strip peaks, `activation_scale`,
`inverse_activation_scale` and `round_e4m3`. It writes the rounded operand to
`e.eng_operand` and one biased exponent byte to `e.eng_operand_scale`.

**Consumer.** A new public entry `hm_fp8_ue8m0_linear_operand_bf16` plus a
`bool Operand` / `const uint8_t *xs` template parameter on `gemv`, `small_gemm` and
`gemm`. With `Operand` false every existing call site is unchanged. The Engram call
passes the two planes instead of the BF16 row.

**Scratch.** Two new per-lane planes, allocated with the same `scratch(...)` treatment
as `eng_embed` and added to `scrub_lane_scratch` (`runtime/src/prefix.cpp`) so
cancellation and lane reassignment still erase them:
`kEngramOperandBytes` = 256 x 2048 x 2 = 1,048,576 B and
`kEngramOperandScaleBytes` = 256 x 64 = 16,384 B, about 2.03 MiB per engine with the
dual-lane allocation.

**What is deliberately absent.** No cache, no key, no lookup, no eviction, no
cross-request or cross-user state, no weight change, no change to any non-Engram caller,
no extra launch (the existing `dequant_engram_rows` call is replaced, not added to).

## 5. Results

Host differential, `taskset -c 1`, clang++ 23.1.8,
`-std=c++20 -O2 -ffp-contract=off -fno-fast-math`, seed 4. Full output in `out/diff.log`.

| check | result |
|---|---|
| S0 `operand_strip_peak` against verbatim `peak<8>` | 0 mismatches over all 65,536 BF16 values; 0 peak-class violations; the scale byte stays in 105..247 and round-trips exactly |
| S0b packed decode against v8's other E4M3 decode `hm::fp8` | 0 mismatches over 254 finite codes; the 2 NaN encodings are excluded by design |
| S1 stock producer over 4 rows | nonzero 8165, non-finite 194, `err` 0 |
| S1 guard-invalid path | row fully zeroed, 0 violations, `err` 3 |
| S1 guard-valid path | identical to the direct path in 0 values |
| G1 singleton sweep over the whole BF16 space | 65,536 groups, 0 pre-expanded, 0 packed, 256 escapes, 0 wrong escapes |
| G2 producer-reachable groups | 163,840 groups, 0 and 0, 40,595 escapes, 0 wrong |
| G3 random and structured specials | 200,000 groups, 0 and 0, 54,866 escapes, 0 wrong |
| G4 two-element interaction | 3,164,841 groups, 0 and 0, 35,480 escapes, 0 wrong |
| **total** | **3,594,217 groups, 0 operand-bit mismatches, 0 structural failures** |
| S4 scale-plane index | 420,096 cases, 0 mismatches, 187,072 masked cases, 331,616 mutant detections |

Both arms are bit-identical to stock in all three consumer shapes, on the FP16 codes for
the `gemv` shape and on the BF16 codes for the two WMMA shapes. The vectorised packed
decode agrees with the scalar one everywhere. Every group that contains a non-finite
value is detected by the packed arm's escape, and no finite group is.

## 6. Defects found and fixed

1. **Wrong result in the first draft (fixed).** In `small_gemm` each lane owns its own
   row of the band, so the scale index must carry the lane. The first draft used
   `xs[(row + b * 16) * blocks + z]`, which reads another row's scale for 15 of the 16
   lanes. It is now
   `xs[size_t(row + b * 16 + lane) * groups * blocks + z]`. The host differential could
   not see this, because it compares operand values per group, not the consumer's index
   arithmetic; that gap is now closed by S4.
2. **Reads outside the plane (fixed).** The stock fetch masks a row or group that is out
   of range and substitutes zeros. The first draft read the scale byte unconditionally,
   which can run past the plane when a tile extends beyond the row capacity. Both WMMA
   shapes now mask the scale read the same way and take `operand_floor_byte()`, which is
   bit-identical to the scale a zero strip produces in stock.
3. **Wasted work on the padded path (fixed).** The padded branch copies a fixed
   2048-element stride and keeps the stock conversion, so it must not pay for the operand
   plane either. `tile.launch(cnt,true)` is now computed before the producer and the
   producer is only switched when `launch == cnt`.

S4 is the check that would have caught the first defect: its `small_gemm` mutant is
exactly the lane term dropped, and it is detected 331,616 times in total with the two
mutants. S4 also caught a wrong assumption in its own first version (192 false
mismatches from ignoring the strip offset inside a `gemv` group), which is why the
assertion now includes `(j % 4) * 8`.

## 7. Exactness

- Zero-bit tolerance on all 32 operand codes, the group scale and the error word, over
  3,594,217 groups.
- The scale byte reproduces `activation_scale` exactly for every reachable peak,
  including an infinite peak (which lands on byte 247) and a NaN-peaked strip (which
  lands on 105, because `fmaxf(1e-4f, NaN)` is `1e-4f`).
- A single 32-lane maximum for the group peak would be **wrong**: a NaN in one strip
  makes `fmaxf(1e-4f, NaN)` hide that strip's magnitude, so the producer applies the
  floor per 8-value strip exactly as the consumer does. This is a trap, not a detail.
- `reject` is `atomicCAS(err, 0, code)` (`hip/common.hpp:41-43`) and every reject in this
  path uses the default `HM_NONFINITE`, so only the first writer is observable. The
  producer's `g_err` and the consumer's `c.device_error` are the same word:
  `ops::set_ctx` sets `g_err = device_error` (`runtime_ops.hip:4584,4600`) and
  `ctx_of(e)` returns `{e.stream, e.device_error}` (`forward.cpp:16`).
- The order of every sum, partial sum, cast, LDS layout and launch is untouched: the
  patch adds no arithmetic to `dot`, `fdot2`, `accumulate`, the WMMA calls or the store
  path.

**Not executed on the host:** the WMMA intrinsics, `dot`, `fdot2`, `accumulate`, the LDS
staging and the launch path. Their exactness is by construction, because the patch does
not touch those lines. The patched `Operand` branches themselves are also not executed
on the host; S4 mirrors their index expressions and checks them against the stock
offset formulas extracted verbatim from `linear.hip:285` and `:528`.

## 8. Disclosed behaviour differences

- **The reject for a non-finite group moves one launch earlier.** It still writes
  `HM_NONFINITE` into the same error word, on the same stream, and nothing reads that
  word between the producer launch and the projection launch (`apply_engram` reads it
  only at batch completion, `forward.cpp:770`). The operand plane for such a group is
  bit-identical to what stock's consumer would have produced.
- **The allgather path is untouched.** When `engram_ag::eligible` selects the RDMA
  allgather branch, the BF16 row is still produced and allgathered and the three
  per-rank projections still recompute. Covering it would need per-rank operand planes
  and is out of scope here.
- **The padded branch stays on the stock conversion** and now also skips the producer's
  extra work.
- **The producer fails fast if the launcher is changed.** It requires 256 threads per
  row and rejects otherwise, instead of reading the scale bytes as data. The launcher is
  unchanged (`<<<rows,256>>>`).
- `linear` returns `HM_INVALID_ARGUMENT` if the operand path is asked for with a null
  scale plane or with a fused up-projection, so there is no silent fallback.

## 9. Hot-path tradeoffs

Per 32-value group, from the source text (counts are derived, not measured):

| arm | bytes read | operand arithmetic | producer extra write per row |
|---|---|---|---|
| stock | 64 B | about 14 operations per element | none |
| pre-expanded | 65 B | 0 per element, about 3 per group | 4,160 B |
| packed | 33 B | about 6 per element, plus an escape branch | 2,112 B |

- The saving is multiplied by the repetition factor of the shape: 3200 (`gemv`,
  `m == 1`), 1600 (`small_gemm`, `m <= 32`), 400 (`gemm`, 64 columns) or 200 (`gemm`,
  128 columns) per row.
- Pre-expanded is a strict improvement over stock on both axes, which is why it is the
  arm in the patch. Its cost is 4,160 extra bytes written once per row and about 2.03 MiB
  of extra per-lane scratch.
- Packed is the byte-lean alternative: it roughly halves the operand traffic and the
  producer write, but the consumer pays a decode and must handle the escape, which
  re-reads the BF16 row. It is exact on the host and is not wired in.
- The first formulation of the packed arm was wrong and more expensive: it added the
  group exponent back with a per-lane non-zero mask. The operand the consumer uses is
  already divided by the group scale, so it is itself an E4M3 grid point and the packed
  code needs no exponent arithmetic and no zero mask. This materially improves the
  packed cost model that A65 left open.
- Non-finite operands are escaped inside the packed codes as the E4M3 NaN encoding,
  detected with the existing `fp8_nan_flags` idiom: no second plane and no reserved
  exponent byte.

## 10. Negative controls

Every mutant must be detected, and all ten are (`out/diff.log`):

| mutant | detected | mismatches |
|---|---|---|
| zero-sign-dropped | yes | 15,658 |
| peak-floor-dropped | yes | 57,986 |
| scale-carry-dropped | yes | 19,413 |
| cross-group-exponent-alias | yes | 138,340 |
| operand-not-rounded | yes | 98,735 |
| plain-float-group-max | yes | 714 |
| packed-escape-ignored | yes | 1,462 |
| scale-byte-off-by-one | yes | 69,536 |
| scale-plane-dropped | yes | 137,819 |
| fixed-2^-9-grid-rounding | yes | 62,016 |

Plus the two index mutants in S4 (the lane term dropped in `small_gemm`, the phase and
range mask dropped in `gemm`), detected 331,616 times in total.

## 11. Limitations

- No device measurement exists, so there is no percentage of any ceiling and no
  qualification. This is L3.
- The operation counts are read off the source text, not measured.
- The patch has been through the front end only, for the gfx1151 device pass and for the
  host translation units. Object code, register pressure, occupancy and instruction
  selection are unverified; see `CROSS_COMPILE.md`.
- The host harness models the producer's reduction with a 4-lane maximum over the four
  strip peaks, which is equivalent to the kernel's 32-lane maximum only because every
  strip peak is at least 1e-4 and never NaN. S0 checks that class over the whole BF16
  space.
- `cycle/a65/REPORT.md` was read; `cycle/a65/reuse.py` was not.
- Independent review, including independent reviewer, is outstanding and is not mine to grant.

## 12. Future isolated-hardware protocol

Single rank first. Freeze source, weights, clocks, graphs and power. Interleave
control and candidate with at least ten trials and paired 95% intervals. Shapes 1, 4,
8, 16, 17, 32, 33, 64, 65, 255 and 256 rows, plus clipped tiles, cold masks, signed
zeros, subnormals, invalid bytes, two isolated principals and a miss-only workload.
Measure conversion instructions in the ISA, LDS occupancy, DRAM and cache bytes, and the
whole Engram stage. Keep the candidate only if the stage saves 20% with a positive
paired bound and no full-path metric regresses. Report all four contract dimensions
together: TTFT (cold, warm-prefix, queued under decode load), decode tok/s (solo,
aggregate, slowest-stream floor, ITL p99), cold prefill tok/s and exact lossless parity
for greedy and `temp > 0` sampled output.

## 13. Fallback and rollback

Two independent switches: the producer writes the operand plane, the consumer reads it.
With either off the path is byte-identical to stock. Rollback is one flag plus deleting
two scratch planes; the BF16 row keeps being produced, so the allgather and padded
branches are unaffected. A/B the four arms one change at a time: stock, pre-expanded,
packed, both planes off.

## 14. Reproduce

```sh
cd work/d04
python3 -I -B proto/mkpatch.py     # proto/v8/ and out/d04.patch
sh host/run.sh                     # extract, build, run; exit status is the result
```

`sh host/run.sh` exits non-zero if any mismatch, any structural failure, or any mutant
goes undetected. The syntax checks are in `CROSS_COMPILE.md`.

Checksums (sha256):

```
cd694c641ded006f1b9b632c94b66bdf79cac41ceed36eb411c15e285fbfc71d  PLAN.md
c5955d469a1e19e54333d759559a2c4b7c61e2e928ff93541ad18a6777170477  proto/engram_operand.hpp
44dcdcc44f3cf6c8b0674560c4df9ea8d5f110555f00c5af8009f6a958b0655c  proto/mkpatch.py
fc76dd04047ca1b44c44d9e2426975ab5e5e9bcc12bb376f166aa7a19cba540e  host/extract.py
7fa28739ee3148e2c5bff6eb366adb4b8b4621c4dcaaa5024ab39bf9178f3153  host/shim.hpp
eb934d37f5bcf6d8a743385eb0d1d136b8288ae626f5aa724f526ff18b64b659  host/diff.cpp
908d4156a9ed084a9bb4809066257e043bfd4fc55f9a5df36d7d887db74d8416  host/run.sh
4fa5ded7763078fb2da671032a20e319af14b329ca18fdda1cd93c942d9ae7bb  out/d04.patch
13e7e7b99f331656dddb8856d0c8715d93de1d36f3cd5f286875cbab73ca2733  out/diff.log
50463260d97597ca2cc4d824f751affd26aebaa9a0f9997a18d5bd0f9c215ddf  out/manifest.txt
ae06ad3d79bc9f6e05be0850ba5ce846627886e71916b3b70aa18b1ab16720ff  out/syntax.log
```
