# c09 — combine c05-r2 (dead-block wire) with c08 (direct frame) against pristine v8

## 0. Base and inputs (all read-only, verified)

Base = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels` (v8 kernels only; the v8
gateway is a *different* baseline from B8/wave8 and is not conflated here).

| file | sha256 |
|---|---|
| runtime/src/dist_index.hpp | 3096e654fba7dd8eb1a1b8935c353a6ef9a3c0dd310170e239d891cc2078b3e8 |
| runtime/src/forward.cpp | 49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718 |
| runtime/src/runtime_internal.hpp | aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c |
| runtime/src/schedule.cpp | d79114df96ad668d8490edee3700014c4be031dd3e6ac7fd9d13b86b2388364a |
| runtime/src/collectives.cpp | db5700ca38c1e8fe116a91acafdd25becccc9a254ee1882e1dfca899abeda356 |
| runtime/src/engine.cpp | eb9c89ef5e40ffde99cbb50b4823812b1f2629c07af6baf882927bf2a618c5b8 |

The first four match `c08/sources.sha256` byte for byte, so c05-r2 and c08 share one base.

**-p level: 1, rooted at `kernels/`.** Both patches carry `a/runtime/src/...`; `patch -p1`
applies cleanly, `-p2` fails (`can't find file to patch`).

## 1. Current full path and cost (per `index_queries_dist` call, per chunk)

Pristine v8 `forward.cpp:710-857`. For layer 20 (`candidates`) with `my_rows` owned rows:

1. `index_queries_chunk` scores this rank's own rows on device.
2. One D2H of `my_rows*512` words into `dist_idx_buf` slot 0, plus `my_rows*2048` words for
   blocks, then `hipStreamSynchronize`.
3. Host `pack_frame` memcpy-repacks tokens+blocks into `gather_buf`.
4. `allgather_index_chunk` (blocking RDMA).
5. `validate_chunk_frames` repacks peer slices into slots 0/1.
6. H2D uploads of peer tokens (+blocks).
7. A trailing `hipStreamSynchronize` when another chunk follows.

So per chunk: **1 D2H pair + 1 host repack + 1 H2D pair + 2 stream syncs**, and the ID payload
crosses device->host->wire. `gather_buf` (10 MiB) and both peer slots are reused across chunks.

## 2. Work to remove

- c08 removes step 2 and step 3: the device scatters its own IDs straight into the mapped wire
  frame with `hipMemcpy2DAsync` D2D; the host only stamps per-row status words.
- c05-r2 removes the block payload from the wire entirely when `YocoPlan::late_dead` proves no
  compact layer (24/28/32/36) indexes those rows this step, shrinking the layer-20 stride from
  10244 B to 2052 B/row and raising `per_rank_cap` from 341 to 1703 rows/chunk.
- c08 also drops the trailing sync, moving the fence to just after each round's frame production.

## 3. The conflict (this is why a hand merge is required)

Both patches rewrite the same `forward.cpp` chunk loop. Measured, not assumed:

- c05-r2 then c08: c08 `forward.cpp` hunk #2 **FAILS**.
- c08 then c05-r2: c05-r2 `forward.cpp` hunks #3,#4,#5 **FAIL**.

Worse, c08 hunk #1 *succeeds* on top of c05-r2 and inserts its own
`n_chunks = chunk_count(count, candidates, ...)` while c05-r2 keeps
`n_chunks = chunk_count(count, wire_blocks, ...)` — a redeclaration, i.e. a naive two-step apply
does not even compile. `dist_index.hpp`, `runtime_internal.hpp` and `schedule.cpp` merge cleanly
in either order (verified by dry-run offsets).

## 4. Assumptions the combination depends on

1. `allgather_index_chunk` is complete on return, so `gather_buf` may be overwritten by the next
   round's D2D. **Verified**: `collectives.cpp:632` either calls `gather_bytes` synchronously or
   `post_host_gather` + `wait_ready`.
2. `e.dist_idx_buf` has no reader outside `index_queries_dist`. **Verified**: only
   `forward.cpp:715/791/821`, `engine.cpp:690/705` (init) and `engine.cpp:325` (scrub, already
   gated by `dma_safe`).
3. Every rank computes the same `wire_blocks`, so all three post identical offsets and lengths.
   Inherited from c05-r2; `yoco` comes from the broadcast `StepPlan`. Not re-derived here.
4. `late_dead` is sound (no compact layer reads layer 20's blocks for those rows). Inherited from
   c05-r2; **not** re-proved here — listed as remaining exposure.
5. `lengths[i] <= kMaxContext` always, so `validate_chunk_frames`'s `len > kMaxContext` hard
   return is unreachable. **Verified** from the guard at `forward.cpp:726` plus
   `HM_CONTEXT_MAX == kMaxContext == 1048576`.

## 5. The merge-specific hazard this task exists to find

c08's `produce` lambda is written against a base with no `wire_blocks`: it uses `candidates` for
the frame stride and for the block scatter. In the combined patch `candidates` may be true while
`wire_blocks` is false (a dead chunk). Keeping `candidates` there would write a 2561-word row into
a 513-word frame — a **buffer overrun and a divergent wire format**. Every stride, plan, pack, stamp,
validate and upload decision must key off `wire_blocks`, never `candidates`.

## 6. Conditional end-to-end opportunity, and the counterargument

Joint per-chunk accounting (never summed across the two patches) is in REPORT.md §4. The honest
counterargument: c05-r2's saving is a *wire byte* saving that only exists when `late_dead` is true,
and c08's saving is a *host staging* saving that exists always. They do not multiply: c08 removes the
D2H+repack of a payload that c05-r2 has already stopped putting on the wire in the dead case. In the
dead case the surviving D2H is c05-r2's own block-validation staging, which c08 does not remove and
which costs `ceil(my_rows/426)` extra syncs. Net: the combined patch is *not* strictly better than
c08 alone on the dead path.

## 7. Minimal disproof

Compile the **actual** patched `index_queries_dist` (extracted verbatim, not retyped) against a CPU
HIP stub that models a stream as an ordered op queue and lets H2D uploads stay in flight. Then show
the harness fails on a mutant that keeps `candidates` for the stride, on a mutant that drops the
publication fence, and on a mutant that stages dead-chunk blocks into slot 1 before the fence.

## 8. Exactness

- Frame bytes: `stamp_frame_status` + device scatter must equal `pack_frame` byte for byte.
- Status path: nonzero status still pads the whole frame and reads no ID.
- Diagnostics: the `local=0x%x` field must keep its pristine value. c05-r2 as written folds a dead
  chunk's local block violation into `local_status`, which would print `local=0x4` where pristine
  prints `local=0x0`. The combined patch keeps a separate `dead_status` for the frame word only.
- No silent fallback, no re-quantisation, no weight or precision change, no test touched.

## 9. Independent validation

A read-only reviewer must re-run `repro/run.sh` and re-derive the mutant table. This lane produces
no approval, no device claim and no merge.

## 10. Future isolated hardware protocol

Not runnable here (no HIP, no device, no network). On a dev machine with a real gfx1151 target:
(a) `hipMemcpy2DAsync` D2D into the coherent `gather_buf` must be confirmed on the actual
allocator, (b) `ibv_reg_mr` of `gather_buf` must tolerate a device-side write before the fence,
(c) A/B the four variants with the perf gate at decode/prefill/TTFT shapes.

## 11. Retention and fallback experiment

Keep pristine, c05-r2, c08 and combined as four separate units; the harness runs all four on the
same call specs and diffs wire bytes, return codes and stderr. Fallback is *not* a runtime path:
if the combination fails a check it is rejected, never silently downgraded.
