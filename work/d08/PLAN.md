# PLAN.md — d08: build-time A/B arm for the Engram operand plane

Assignment: minimal research-only mechanism that restores ordinary dispatch,
allocation and numerics in the default build, keeps the pinned d07 operand arm
selectable for controlled A/B on identical shapes, adds no runtime config, adds
no dead code or duplicated large path, and does not depend on enabling any
unrelated fusion. Inputs: review policy, frontier.md, brief.md, this
worktree's rules, and cycle/pinned/d07 only.

## 1. Current full path and cost (read from source, not guessed)

`runtime/src/forward.cpp::apply_engram` (candidate lines 368-497) per chunk of
`cnt <= kEngramChunkRows = 256` rows:

1. wait: `prefetch.wait(layer, base+r0+cnt)`, or `cp->wait_engram` in capture mode.
2. producer: `ops::dequant_engram_rows` -> one `k_dequant_engram<<<rows,256>>>`
   writing the BF16 row plane `eng_embed` (`256 x 2048` BF16).
3. projection: `hm_fp8_ue8m0_gemm_wmma_bf16` -> `tmp_f32`, kernel picked by
   `gemm_cols(m,n)` (`hip/formats.hpp:32`).
4. reduce (`cp->reduce` or `allreduce_f32_to_bf16`) -> `eng_kv_bf16`, then `engram_gate`.

Pinned d07 replaces steps 2 and 3 with `k_dequant_engram_operand` plus
`hm_engram_operand_projection` whenever `launch == cnt`, and reserves two extra
planes per lane in `runtime/src/workspace.cpp`.

Measured reservation added by d07 per lane (`scratch()` pads to 256 B and
allocates `dual ? 2*one : one`):

| plane | bytes | padded |
|---|---|---|
| `eng_operand` | 256*2048*2 = 1,048,576 | 1,048,576 |
| `eng_operand_scale` | 256*64 = 16,384 | 16,384 |

Ping-pong dual lanes: 2,129,920 B arena plus 1,064,960 B `private_lane`.

## 2. Work to remove

This is a measurement instrument, not a speed mechanism. It removes the
unconditional coupling of an experimental arm to normal execution and the
unconditional per-lane reservation. It adds **0 tok/s by construction** and no
claim of speed may be read into it. No kernel, no arithmetic, no launch count and
no optimisation is changed in either arm.

## 3. Exact assumptions

- A1. `ProjectionSlice::launch` (`runtime_internal.hpp:1879`) and
  `ProjectionSlice::tile` are pure `constexpr` functions of `(original, offset,
  live, fp8)`; hoisting or gating their call site cannot change behaviour.
- A2. `ops::set_ctx` (`runtime_ops.hip:4660`) sets the thread-local `g_stream`
  and `g_err`; `forward_execute` and the ping-pong `compute` lambda both call it
  with the same engine whose `ctx_of(...)` is used for the projection, so the
  producer and the projection are enqueued on one stream.
- A3. `hm::reject` (`hip/common.hpp:41`) is `atomicCAS(err, 0u, code)`: sticky,
  first writer wins. Every Engram-reachable reject uses the default
  `HM_NONFINITE`; the only other code in the tree is
  `reject(err, HM_INVALID_ARGUMENT)` in `hip/attention_tile.hpp:15`, which is
  outside the Engram block.
- A4. No host read and no device-side mirror of `device_error` is enqueued
  between the Engram producer and the Engram projection: the only intervening
  statements are `ctx_of`, the `wkv` handle and the `project` lambda.
- A5. The weight-side rejects (`s == 255` at `linear.hip:67`, `v.code == 255` at
  `linear.hip:493`, `in.scale == 255` at `linear.hip:360,387`, the nonfinite
  epilogue at `linear.hip:277,630`) sit outside every
  `if constexpr (sizeof...(Operand))` region, so both arms reject identically on
  malformed weights.
- A6. `cnt <= kEngramChunkRows` always (`chunk = kEngramChunkRows`,
  `cnt = min(tile.original - tile.offset, rows - r0)`), so the operand
  projection's `rows > hm::operand_rows` bound cannot fire in production.
- A7. `uniq` in `prefix.cpp` is `if (p && p != p0) zero_dev(p, n)`, so a null
  plane is a no-op; gating it is behaviour-preserving.
- A8. The build-time macro is directory-scoped in `runtime/CMakeLists.txt`, so
  every translation unit that includes `runtime_internal.hpp` in one build sees
  the same value, and every rank loads the same `libhalomesh_runtime.so`.

## 4. Conditional end-to-end opportunity and counterargument

The d07 arm's opportunity is one conversion pass per 32-value activation group
instead of one per output-column tile. Whether that is worth anything is
unmeasured here and is exactly what this instrument exists to measure.
Counterargument to the arm itself: `engram_ag::eligible` bypasses it entirely
whenever allgather is ready and `rows >= min_rows` (default 64), so a naive A/B
with allgather enabled compares two identical paths and will read as "no effect".

## 5. Minimal disproof

The mechanism is wrong if any of these hold, and each is checked executably:

- D1. Arm 0 does not reduce to the pinned base text in the gated files.
- D2. Arm 1 does not reduce to the pinned d07 candidate text in the gated files.
- D3. Arm 0 reserves any operand plane byte.
- D4. The two arms select different kernels for a shape where the arm is bypassed.
- D5. A rank-local divergence of the arm is not detected by the checker.

## 6. Exactness

Arm 0 launches the base producer and the base projection with the base
arguments and allocates the base arena, so greedy and sampled outputs are
bit-identical to base by construction (same kernels, same order, same inputs).
Arm 1 is the pinned d07 candidate text, whose own differential test is
unchanged and still compiled.

## 7. Independent validation

No HIP build, no hardware and no reviewer of my own is authorised. Validation is
(a) a host extraction that preprocesses the real patched sources and compares
them against base and candidate, (b) a layout planner over the real constants,
(c) a dispatch planner over the real `ProjectionSlice` and `engram_ag::eligible`,
(d) cross-rank agreement, (e) negative controls. Paired independent review under
review policy remains mandatory and is not mine to request.

## 8. Future isolated hardware protocol

Build two artefacts from one commit with `-DHALOMESH_ENGRAM_OPERAND_ARM=OFF` and
`=ON`, same `TARGET_GPU_ARCH`, same weights, same shapes, `engram_allgather_embed`
pinned off and then on, interleaved A/B/A/B, >= 5 measured runs per side, report
TTFT cold/warm/queued, decode solo/concurrent/slowest-stream/ITL p99, cold
prefill short and long, and exact greedy plus temp>0 parity. Nothing is deployed
by this patch.

## 9. Retention and fallback experiment

Retain only if the arm shows a measured, reproduced win on the four-dimensional
contract with exact parity. Fallback is `-DHALOMESH_ENGRAM_OPERAND_ARM=OFF`,
which is the default and needs no source change. `PERF_LEDGER.md` is not touched
here because no measurement was taken.
