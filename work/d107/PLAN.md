# D05 correction plan

## Scope and inputs

Owner: D05 correction only. Sole output tree: `work/d107` in this T3 worktree.
Read-only inputs: `cycle/pinned/d05/{base,candidate,manifest.sha256,candidate.patch,apply.log}` and
`cycle/d05/host/*`. No hardware, HIP build, network, service, config, global edit, commit, review,
or agent.

Baseline source is `cycle/pinned/d05/candidate` (SHA-256 pinned by
`cycle/pinned/d05/manifest.sha256`). Stock reference is `cycle/pinned/d05/base`, which differs
from the candidate only in the D05 patch files.

## Current full path and cost

`apply_engram` (runtime/src/forward.cpp:368) walks chunks of up to 256 rows. The stock path:
1. `dequant_engram_rows` launches `k_dequant_engram` (rows blocks, 256 threads, 8 columns per
   block), writing the BF16 row `eng_embed[rows,2048]` (1 MiB per lane).
2. The projection launches `hm_fp8_ue8m0_gemm_wmma_bf16` for `(m=rows,n=25600,k=2048)`.
   The conversion branch in every kernel recomputes peak, scale and `round_e4m3` per group for
   every output tile: 3200, 1600, 400 or 200 times per row.

D05 candidate adds `eng_operand[rows,2048]` (1,048,576 B per lane) plus
`eng_operand_scale[rows,64]` (16,384 B per lane), and a projection entry point
`hm_engram_operand_projection` that selects one of five specialisations (gemv, small_gemm
Bands 1/2, gemm Cols 64/128).

## Defect to remove

Stock conversion peak widths differ by active dispatch:
- gemv and gemm (Cols 64 and 128): `peak<8>` per 8-value strip, then max over 4 strips.
- small_gemm (rows 2..32): `peak<16>` per 16-value half, then `fmaxf` with `exchange<16>`.

For finite groups both reductions give the same scale and codes. For rejected groups (a group
containing NaN/Inf), a NaN in one 8-value strip hides a finite or Inf magnitude in another strip
of the same 16-value half in `small_gemm` because `peak<16>` takes the 16-value raw-bits maximum
and `fmaxf(1e-4, NaN)` returns `1e-4`. The gemv/gemm width-8 path keeps the other strip's value.

The candidate producer always uses the width-8 rule, stores one scale byte per 32-value group,
and both operand consumers read that byte. Therefore the candidate operand small_gemm branch
produces intermediate codes and scale that can differ from stock small_gemm on rejected groups
on mixed NaN/finite input. Accepted outputs do not diverge because the producer/consumer error
word rejects the batch; the intermediate difference is still real and violates the equal
operand contract. The existing host differential deliberately exempted this class with its
`nan_split` expectation, so that control must be replaced, not relaxed.

## Minimal fix

- Add a dispatch-bound predicate in `hip/engram_operand.hpp`,
  `operand_half_peak(rows)`, defined from `operand_kernel(rows)`: true only for the two
  small_gemm specialisations (rows 2..32), false for gemv (rows 1) and gemm 64/128 (rows
  33..256). The projection entry point already selects its kernel with the same `operand_kernel`
  function.
- In `k_dequant_engram_operand`, take that predicate as one trailing kernel argument. For
  `half_peak`, reduce the raw magnitude bits with `__shfl_xor(..., 16)` per 16-lane half, reject
  when any half peak is >= 0x7f80, then apply `fmaxf(1.e-4f, expand(...))` and
  `fmaxf(half, hm::exchange<16>(half))` before `activation_scale`, matching stock small_gemm
  bit for bit. Otherwise keep the existing 8-lane strip reduction and `maximum<32>`, matching
  stock gemv/gemm bit for bit. The same scale byte and `round_e4m3` expression follow in both
  modes.
- Pass `hm::operand_half_peak(rows)` from `dequant_engram_operand_rows`, so the producer's peak
  width and resulting scale bytes are bound to the exact dispatch that will run for that chunk.
- Correct the two references to the nonexistent `host/diff.cpp` in `hip/engram_operand.hpp`
  with the actual arithmetic invariant and a lockstep requirement on the stock launchers.
- Do not touch `runtime/tests/test_runtime.cpp` (separate owner), `hip/linear.hip` stock
  launchers, weights, precision, public headers, build flags, or optimization paths.

## Invariants and floating-point behavior

- Scale byte: group scale is a positive normal power of two. Peak is >= 1e-4 and <= +inf, so
  `activation_scale` produces biased exponents 105..247; `operand_scale_value(byte)` reproduces
  the FP32 bits exactly. NaN peaks map through `fmaxf(1.e-4, NaN)` to the 1e-4 floor (byte 105);
  +inf maps to exponent 247.
- Finite groups: both peak widths compute `fmax(1e-4, expand(max magnitude bits))` over the same
  32 values (floor is monotonic and commutes with max), so scale and codes are equal.
- Invalid groups: width-8 strip returns are `{finite>=1e-4, +inf, 1e-4-for-NaN}` combined by
  max over 4 strips; width-16 half returns combine over 2 halves. The dispatch-bound producer
  uses exactly the active consumer's width, so rejected groups also match stock bit for bit.
- Guard-invalid path writes zero codes and `operand_floor_byte()` for every row and group; both
  stock widths on zeros yield the same 1e-4 scale, so this remains exact for both modes.
- Masked rows in gemm/small_gemm use `operand_floor_byte()`, matching stock zero fragments.
- No FP contraction or reassociation change: both stock and operand paths evaluate the same
  `round_e4m3(expand(v) * inverse_activation_scale(sx))` expression; host controls compile with
  `-ffp-contract=off -fno-fast-math`.

## Alignment, lifetime, capture, double buffering, size and cost checks

- Alignment: operand plane base is 16-byte checked in `hm_engram_operand_projection`; all vector
  loads in gemv/small_gemm/gemm consume 8-element (16-byte) or 16-element (32-byte) offsets from
  the plane base; scale is read as individual bytes, so no alignment requirement beyond a live
  pointer. Workspace `scratch` pads every region to a 256-byte boundary from a hipMalloc arena
  and gives pingpong lane_b its own copy at `base+one`.
- Lifetime and fallback: the caller selects the operand path only when `launch == cnt`; padded
  and allgather chunks keep the stock BF16 producer and stock projection. Nothing reads
  `eng_embed` in the operand window; both operand buffers are scrubbed on the prefix purge path.
- Capture: the CP graph capture path passes the same operand pointers, `cnt`, guard, and error
  word as the eager path; kernel arguments including the new mode flag are fixed per captured
  shape, and the shape's row count selects the same mode as its projection kernel.
- Double buffering: `overlap` reuses one operand buffer per lane on the ordered stream; pingpong
  dual lanes each own disjoint operand/scale scratch via `workspace_layout`.
- Fusion: the Engram projection is not part of Tier1 eager fusion; stock dispatch is
  `Fused=false, Grouped=false, EightBit=true` and the operand entry point preserves exactly those
  template arguments, grid dimensions, block sizes and LDS size.
- Cost: +1,048,576 B operand plane + 16,384 B scale plane (both exact multiples of 256, so no
  padding) per lane; pingpong dual allocates two copies per scratch: +2,097,152 B and +32,768 B
  in the arena and +1,064,960 B to `private_lane`. Existing `eng_embed` (1 MiB per lane) stays
  allocated because padded/allgather chunks still use it. No extra kernel launch: the producer
  launch remains one kernel per chunk and projection remains one kernel per chunk.

## Minimal disproof and controls

- Executable source-bound host harness under `work/d107/host` compiles verbatim extracted stock
  and patched source snippets on CPU (no HIP), with a SHA-256 manifest of inputs and extracted
  text.
- Discriminating negative controls:
  1. Old behavior: call the producer with width-8 mode when the active dispatch for rows 2..32
     is small_gemm (and width-16 when rows are gemv/gemm). The test must report mismatches on
     rejected mixed NaN/finite groups and zero mismatches on finite-only groups, proving the old
     code is caught and explaining why the previous finite/shape controls missed it.
  2. Plane mutations (scale byte +-1, unrounded code, row stride 63, next-group alias) must be
     detected by operand consumers and never leak into stock consumers.
  3. Guard, block-size, dispatch-boundary, plane-bounds and memory-layout checks must fail when
     the corresponding invariant is violated.
- Exhaustive conversion coverage: all segment maximum classes across the four 8-value strips
  (including 0, subnormal, small/large finite, max finite, +inf, signaling/quiet/max NaN) for
  both width modes and all four shape paths, plus all 65536 16-bit BF16 scale round-trips,
  finite random groups and deterministic mixed NaN/finite witnesses at every shape transition
  row count (1, 2, 16, 17, 32, 33, 64, 65, 256).

## Independent validation and future hardware protocol

- This correction is CPU-only source-bound verification. Independent paired review under
  `review policy` is required before acceptance; no self-approval and no reviewers spawned
  here.
- Future isolated hardware protocol (not run here): on the dev/build machine only, build a
  release HIP target, run kernel-level bitwise parity of stock vs operand projection on finite
  and invalid groups for rows 1..256 (compare FP32 outputs and device_error), then run
  `test_engram_pipeline` on device and measure prefill/decode parity, launch count, and memory.
  No compute-node builds and no hardware in this assignment.

## Retention and fallback experiment

- Retention: keep the dispatch-bound producer only if source-bound host equality passes for
  finite and rejected groups on all five dispatch paths and offsets, all guard/alignment/capture
  paths remain intact, and independent review finds no regression.
- Fallback: if a rejected group still differs under any dispatch, the fallback is the stock BF16
  producer and stock projection when `launch != cnt` or on detected mismatch. The existing
  `launch != cnt` guard already provides this fallback; no silent runtime fallback is added to
  the mathematical path.
