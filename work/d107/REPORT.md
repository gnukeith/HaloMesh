# D107 D05 correction report

## Result

D05 operand conversion now uses the peak width of the exact active projection
dispatch. Stock `small_gemm` combines peaks per 16-value half; stock `gemv` and
`gemm` (Cols 64 and 128) combine peaks per 8-value strip. The producer now
matches that choice through `hm::operand_half_peak(rows)`, so the operand plane
codes and scale bytes equal stock conversion for finite groups, rejected groups
with NaN/Inf mixtures, masked rows and guard-invalid rows. Accepted output
divergence was already absent; the rejected-group intermediate divergence is
removed without changing weights, precision, dispatch or tests.

## Minimal delta against `cycle/pinned/d05/candidate`

`delta.patch` touches exactly two production files:

- `hip/engram_operand.hpp`
  - Replaces the two comments referencing the nonexistent `host/diff.cpp` with
    the actual exponent-range invariant (105..247) and a lockstep requirement
    for the stock launchers.
  - Adds `operand_half_peak(rows)`, derived from the same `operand_kernel(rows)`
    predicate used by `hm_engram_operand_projection`: true only for `small1`
    and `small2` (rows 2..32), false for `gemv` (rows 1) and `gemm64/gemm128`
    (rows 33..256).
- `runtime/src/runtime_ops.hip`
  - Adds one trailing `bool half_peak` argument to `k_dequant_engram_operand`.
  - When true, reduces raw BF16 magnitude bits with `__shfl_xor(..., 16)` per
    16-value half, rejects at `>= 0x7f80`, applies
    `fmaxf(1.e-4f, expand(high))` and combines with
    `fmaxf(half_high, hm::exchange<16>(half_high))` before `activation_scale`.
    This is the stock `small_gemm` conversion peak arithmetic.
  - When false, keeps the existing 8-lane strip reduction and
    `hm::maximum<32>` four-strip maximum, matching stock `gemv`/`gemm`.
  - `dequant_engram_operand_rows` passes `hm::operand_half_peak(rows)`.

Not touched: `runtime/tests/test_runtime.cpp` (separate owner), `hip/linear.hip`
(byte-identical to pinned candidate), public headers, CMake/build flags, weight
loading, precision, dispatch arms, or optimization paths. Delta SHA-256
`bf7015d88b583fca86502cc62c06e81cb543b2f9a0e0fe0606b725da7d83d845`.

Patched source SHA-256:

- `hip/engram_operand.hpp`:
  `258e7cc04385bbeb2f997c63687660c4cdb5d718c38d125a23afbfecc480011b`
- `runtime/src/runtime_ops.hip`:
  `26e31f4283285bedc1d8d6f7db8094092520aa4f676e321d96b45b0e4632776c`

## Root cause, floating point behavior and first failure

Stock scale computation for one 32-value BF16 group:

- `gemv` (`quant_strip`) and `gemm`: `peak<8>` per 8-value strip returns
  `fmaxf(1.e-4f, expand(strip_max_bits))`, then max over 4 strips.
- `small_gemm`: `peak<16>` per 16-value half returns
  `fmaxf(1.e-4f, expand(half_max_bits))`, then
  `fmaxf(high, exchange<16>(high))`.

For finite values `expand` is monotonic, so both paths equal
`fmaxf(1e-4, expand(max magnitude bits over 32 values))` and commute with the
1e-4 floor. A NaN magnitude is `>= 0x7f81`; `fmaxf(1e-4, NaN)` returns 1e-4, so
a 16-value half containing NaN hides any Inf or larger finite in the other strip
of that half. Width-8 keeps the other strip's value. The candidate producer
always used width-8 and stored one byte, so its operand `small_gemm` branch
produced a different scale and different `round_e4m3` codes on those rejected
groups, though both paths set `HM_NONFINITE` and accepted outputs never differed.

Deterministic host witness (from `S3 witness`):

- Finite group: width-8 and width-16 scales/codes equal (`YES`).
- Rejected group: strip 0 `0x7fc0` (NaN), strip 1 `0x7f7f` (max finite), half 1
  `0x3c00`: width-8 scale byte `247` (2^120), width-16 scale byte `112`, first
  code difference at index `8`, both stock paths reject with `HM_NONFINITE`
  (`3/3`). `S3a`/`S3b`/`S3c` negative controls show feeding a width-8 plane to
  operand `small_gemm` is caught on all `4356 + 6128 + 6948` split groups and
  never on finite groups.

Scale byte invariant: peak after the stock floor is in `[1e-4, +inf]`;
`activation_scale` produces biased exponents in `105..247`, and
`operand_scale_value(byte)` round-trips every one of the 65536 16-bit BF16
magnitudes and `+inf` bit for bit (`S0`: `bad 0 out-of-range 0 floor 105`).
Zero/masked-row/guard-invalid inputs convert to zero codes with the same
`activation_scale(fmaxf(1e-4, 0))` byte in both widths.

## Verification run (CPU only, no HIP build, no hardware)

Command run from `work/d107`:

```sh
taskset -c 3 ./host/run.sh 4
```

`run.sh` applies `delta.patch` to a private copy of the pinned candidate, checks
pinned manifest hashes, extracts verbatim source snippets, runs structural
checks, compiles the host harness with clang++ C++20 `-O2 -ffp-contract=off
-fno-fast-math` as one job on core 3, and runs it under `ulimit -f 16384` and
`ulimit -v 819200` (800 MiB). Seed 4 and seed 17 both exited 0 with
`TOTAL failures 0`; each run takes about 1 second.

Observed summary (`seed 4`):

- `S0` scale byte round-trip over 65536 values: bad 0, out-of-range 0, floor 105.
- `S1` producer over all 19 transition row counts (1,2,3,15..18,31..34,63..66,
  127,128,255,256; first and last block row each): 2368 groups, 1853 invalid,
  515 finite, bad 0, finite-reject-bad 0, invalid-code-bad 0.
- `S1` wrong-width controls: old-small (`half_peak=false` on rows 2,17,32)
  caught 3/3 invalid transition rows, 0 finite mismatches; flipped-gemm caught
  3/3 invalid rows, 0 finite mismatches.
- `S2` guard-invalid, good-guard replay and block-size fail-fast: 0 violations.
- `S3a` all 12^4 strip-maximum classes (20736 groups, 4096 finite, 16640
  invalid): 0 shape/stock/operand/scale failures; 4356 NaN splits; 4356
  wrong-plane catches; 0 finite wrong catches.
- `S3b` all 256 invalid BF16 codes at all 32 positions with finite and mixed
  NaN/Inf fillers: 16384 invalid groups, 0 failures; 6128 NaN splits caught.
- `S3c` 20000 random/special groups (11816 invalid): 0 failures; 6948 splits
  caught.
- `S3d` exhaustive 65536 BF16 singleton sweep with both signs: 0 failures.
- `S4` dispatch and prefix chunk walk all rows 1..256: 0 mismatches; arms
  used gemv/small1/small2/gemm64/gemm128 = 1/15/16/32/192; 214 chunks, 132
  operand chunks, m 1..256; 0 walk violations.
- `S5` entry guard/alignment: 0 violations (accepts aligned, rejects null,
  row 0/257, unaligned operand/y, missing scales, invalid context).
- `S6` masked scale reads and row-stride/group-alias index controls: gemm 576
  cases (279 live), small 768 cases (472 live), 0 live violations; each index
  control produced 243/279/464/472 mismatches.
- `S7` plane content mutants (scale byte +/-1, unrounded code, next-group
  alias): all detected; stock branches unaffected (`stock_ok=YES`).

## Alignment, fusion, capture, double buffering, size and memory costs

- Live pointer alignment: `hm_engram_operand_projection` checks 16-byte
  `aligned(operand)`, 16-byte `aligned(w.data)`, non-null `scale`/`w.scales`,
  4-byte `aligned(y)` and `1 <= rows <= 256`. All operand element offsets
  (`(row*groups*blocks + z)*32 + half*16`, `*32 + 8*q`, `start*32 + j*8`) are
  multiples of 8 BF16 elements (16 bytes). Scale reads are scalar bytes. The
  engine allocates both planes through `scratch` on a 256-byte padded hipMalloc
  arena; pingpong `lane_b` gets its own copy at `base+one`.
- Lifetime: `launch == cnt` selects operand producer and operand projection
  together; padded/allgather chunks keep stock `eng_embed`. Both operand planes
  are scrubbed on purge via `uniq` in `prefix.cpp`.
- Fusion/dispatch: the operand entry point keeps the five stock arms with
  `Fused=false`, `Grouped=false`, `EightBit=true`, same grid/block/LDS values;
  stock `launch_gemm`, `launch_gemv` and `linear` bodies are byte-identical to
  pinned base. Engram projections are not Tier1 eager-fusion candidates, so no
  fused path is bypassed. Native weights and precision are untouched.
- Capture: CP graph capture uses the same operand/scale pointers, `cnt`,
  `decode`, guard and error word as eager execution; `half_peak` is a fixed
  kernel argument per captured shape and equals that shape's projection
  dispatch. Guard-invalid capture replay writes zero codes and floor scale,
  matching stock zero rows.
- Double buffering: pingpong dual lanes own disjoint operand/scale scratch via
  `workspace_layout`; the `overlap` path reuses one buffer per lane on the
  ordered stream, so no reader overlaps the next producer.
- Size and memory cost: D05 planes are 1,048,576 B code + 16,384 B scale =
  1,064,960 B per lane (both multiples of 256, no padding). Pingpong dual adds
  2,129,920 B to the workspace arena and 1,064,960 B to `private_lane`; existing
  `eng_embed` stays at 1,048,576 B per lane because padded/allgather chunks
  still use it. This correction delta adds 0 B of workspace memory. Producer
  kernel arguments gain one `bool` (nominal 1 byte in kernarg); launch and
  synchronization rounds are unchanged: one producer kernel plus one
  projection kernel per chunk, no extra launches, syncs, copies or fallbacks.

## Limitations / not verified

- No HIP build, device execution, hardware measurement, benchmark gate,
  deployment, network, service change, commit, review or agents were performed,
  per assignment. No hardware speed claim is made; the extra uniform branch and
  bool kernarg are unmeasured on device.
- Host controls model the collectives and conversion arithmetic, not WMMA
  accumulation. Because operand plane codes and scales are bitwise equal to the
  active stock conversion, downstream WMMA inputs are identical for accepted and
  rejected groups; device parity remains a future isolated hardware check.
- The permanent runtime test file is owned separately and was not modified.
- Falsifiable 3x condition (not measured here): at a fixed Engram layer shape,
  eliminating repeated conversion would need to remove at least two thirds of
  the measured projection path cost while keeping output bit parity and memory
  budget; this correction only removes the rejected-group divergence and does
  not assert that condition.

## Artifacts

Relative to `work/d107`:

- `PLAN.md` : plan and invariants
- `delta.patch` : minimal delta against `cycle/pinned/d05/candidate`
- `host/run.sh` : orchestrates extraction, checks, host compile, bounded run
- `host/extract.py` : verbatim source extraction and SHA-256 manifest
- `host/check.py` : source-bound structural/alignment/capture/cost checks
- `host/diff.cpp`, `host/shim.hpp` : executable host differential

Re-run with `cd work/d107 && taskset -c 3 ./host/run.sh 4`; generated `out/`
is recreated from the pinned inputs and delta.
