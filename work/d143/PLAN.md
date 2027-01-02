# D143 PLAN — bounded W2-input aggregate counter after native rounding

Task pin: `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`
(isolated work/d143, core 1, one runnable C++20 host prototype; sources read-only).

## Current path and cost (what the counter replaces)

Real W2 tap, pinned sources:
- Routed MXFP4: `official-moe.txt:195-199` `clamped_relu2` rounds the *clamped* value to
  BF16, then relu/square in BF16; `official-mxfp4_routed_experts.txt:165` sets
  `activation_quant_key=kMxfp8Dynamic`, so the operand entering W2 is
  `e4m3(bf16_act * inv_scale)` per 32-block with UE8M0 scale (`prior/w2_skip_model.cpp:193-228`).
- Dense/shared BF16: `official-mlp.txt:32-35` computes clamp/relu/square in FP32 and casts once
  at store to BF16.
- HaloMesh v4 builder (`src/relu2_w2_v4/...gfx1151.hip:788-820`) already streams each
  32-column block of `mid` with 8 lanes x 4 cols over C<=4 token rows, produces `active_word`
  (union), `unsafe_word`; then writes `masks[G], counts[32], glists[32*G], order[16]` per entry.
  No occupancy histogram, run structure, aligned-group counts, or cross-position reuse is
  retained; raw `mid != 0` is the predicate, not the native rounded operand.

Per-entry producer reads: C*K*4 B `mid` (K=2400 routed rank29.6 KB at C=0? C=1=9.6 KB,
C=4=38.4 KB, C=8=76.8 KB) + ~100 B metadata writes. Per U=40 entry dispatch stores
masks 40*75*4=12 KB + glists 40*32*75=96 KB + counts/order 3.2 KB = ~111 KB at K=2400
(K=7552: ~340 KB). Reader traffic and mask/glist construction is the recurring cost.

## Work to remove / bounded design

Persist only fixed-width counts per expert slot (no columns, token rows, values, masks):
- One `W2AggEntry` (all u16 except C/slot/flags; 84 B) per expert slot:
  - `occ[9]` = columns active in exactly r=0..8 positions (cross-position reuse);
  - `A`=union active, `sumpos`=sum_r r*occ[r] (overlap = sumpos-A);
  - `H8,H16,H32` nonempty aligned groups, `F8,F32` full groups;
  - active/zero run count, max, 8-bucket length histogram (`1,2,3,4-7,8-15,16-31,32-63,64+`);
  - `negzero_pos`, `nonfinite_pos`, `reject_blocks` in flags, `blocks`.
- One `W2AggDispatch` (~3.5 KiB fixed max 40 slots): magic/epoch/seq, U/K, sealed flag,
  C histogram, totals, FNV-1a 64 checksum over sealed payload.
- Streaming `fold32` uses one 32-col block at a time (8 per-position words + block scalars,
  4-bit bit-sliced occupancy sum + bit-loop runs with 1 carry). O(1) state, no K mask ever
  materialized or stored. Mode transforms turn raw W1 logits (or raw fp32 mid) into the exact
  W2 operand bits: `RAW_F32`, `BF16_DENSE` (one cast), `BF16_MOE` (cast clamp, square BF16),
  `MXFP8` (BF16_MOE + per-32 UE8M0/E4M3 round; rejects nonfinite block like quantize_group).

## Assumptions and counterargument

- Assumes front-end has C<=8 token rows for one expert in a window (synthetic 1/2/4/8; real
  current builder C<=4); >8 clamps to bucket 8+ with flag or errors (interface: C<=8).
- Assumes W1 logits are already computed in FP32/BF16 and the tap never changes W2 arithmetic.
- Rival explanation for any "free" counter: if fused in the existing builder the register/ALU
  cost still sits on the same wave (FP32 MXFP8 block max + E4M3 rounding is not free), and if
  the reader needs exact column/position lists it cannot reconstruct them from counts and must
  keep/pay masks or re-read mid. We measure both costs and state the lost information.

## Conditional end-to-end opportunity

If one 32-col fold costs ~100-200 ns/entry on CPU and GPU registers allow it inside the
existing bitmask_build wave (0 extra launches, 0 extra mid loads), the fixed dispatch payload
shrinks ~111 KB -> 3.5 KiB (K=2400,U=40) for decision-only readers; weight-skip decisions
(use group skip vs dense, choose M-window) get exact union H8/H16/H32 + occupancy/reuse
without reading masks. If MXFP8 E4M3 adds zeros over BF16, H32/F32/R stats expose it.
Condition for total improvement: decision reader only consumes counts AND GPU builder extra
ALU < saved mask/glist build+read traffic. If W2 still needs glists, counter is additive cost
(~+8-15% builder ALU, no DRAM) and only pays as telemetry/autotune.

## Minimal disproof / negative controls

- Independent naive oracle (per-column occ array, scans) over K=64..7552, C=1/2/4/8, 4 modes;
  byte-compare every entry field, flag and totals. Any mismatch fails.
- Signed-zero: +0 vs -0 swapped; oracle agrees; mutant `bits==0` must differ on negzero input.
- Nonfinite: NaN/+-Inf injected in logits/mid; NaN active+flagged, MXFP8 block reject flagged,
  no silent zero; mutant reject->zeros must differ.
- Stale/torn state: 0xAA-filled unopened dispatch rejected; double begin/sealed reuse rejected;
  short block count rejected; stale carry (reuse state without begin) differs from fresh;
  FNV flip rejected; epoch mismatch rejected.
- Reader loss: saturation at K*C>65535 flagged; run-bucket 64+ error measured; mask/glists
  irrecoverable -> re-read charge measured; stored vs analytic independent synthetic vs
  external a45 three-row reference clearly separated (real checkpoint unknown).

## Exactness, validation, delivery

C++20 `-O2 -ffp-contract=off -fno-fast-math -Wall -Wextra`, host only, synthetic data.
Tests: oracle parity, native mode pipeline, signed zero, nonfinite, stale faults, privacy
layout (constant size/no masks/identical bytes for distinct inputs with same counts), synthetic
C=1/2/4/8 occupancy table, overhead microbench + op/byte accounting, reader loss.
Deliverables in work/d143: w2agg_spec.hpp, w2agg_proto.cpp, INTERFACE.md, placement patch
against pinned relu2_w2_v4 spec+hip (+dense tap line), REPORT.md, manifest/inputs sha256, log.
Future hardware protocol: one kernel variant with `agg` optional; verify counter==oracle on
synthetic fixture on GPU, time builder with/without agg at C=1/4, report extra cycles/entry
and DRAM bytes; fallback = keep masks/glists, counter is nullable out-param.
