# D143 interface + placement handoff (coordinator E / D148)

Pin: `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`.
Header: `w2agg_spec.hpp` (POD, host+device, no STL, no allocations).

## Stored aggregate (only these bytes are persisted)

`W2AggEntry` 86 B (slot ordinal, no expert id / token id / mid values / masks):

| field | bytes | meaning |
|---|---:|---|
| `occ[0..8]` | 18 | columns active in exactly r positions (union at r>=1; reuse histogram) |
| `run_act[0..7]`, `run_zero[0..7]` | 16+16 | run-length hist edges 1,2,3,4-7,8-15,16-31,32-63,64+ |
| `A`, `sumpos` | 4 | union active cols; sum r*occ[r]; overlap=`sumpos-A` |
| `H8,H16,H32` | 6 | nonempty aligned 8/16/32-col groups |
| `F8,F32` | 4 | full aligned 8/32-col groups |
| `runs_act,runs_zero,max_act,max_zero` | 8 | counts + exact longest runs |
| `negzero_pos,nonfinite_pos` | 4 | (pos,col) -0 and exp==255 operands |
| `blocks,reject_blocks,flags` | 6 | K/32; MXFP8 rejected blocks; bit flags |
| `C,slot,reserved` | 4 | occupancy 0..8, ordinal 0..39, 0 |

`W2AggDispatch` 3544 B fixed (<=40 entries = 3440 B + 104 B header):
`magic,version,epoch,seq,K,U,state,started_mask(u64),seen_mask(u64),C_hist[9],flags,
header_reserved[3],union_A_sum,sumpos_sum,H32_sum,runs_act_sum,runs_zero_sum,checksum(u64),
e[40]`. Checksum = FNV-1a 64 over header-before-checksum + full `e[40]`; verifier also
rechecks every entry invariant, recomputes header totals/C_hist, and requires `e[U..39]`
all zero (stale-tail guard). Saturation sets `kEFlagOverflow`/`kDFlagAnyOverflow`.
Safe bounds for the real shapes: K=2400/7168/7552 and C<=8 have K*C<=60416 < 65535
(no saturation); saturation starts K*C>65535 (e.g. K=8192,C=8, loss 1 flagged).

## Producer API (streaming, O(1) state, no K-mask)

```c++
w2agg::dispatch_begin(&d, epoch, seq, K);          // zeroes 3544 B, state=open
w2agg::entry_begin(st, z, C, K);
for g in 0..K/32-1:
  // words path (host/tests): per-position active words act[t], block scalars
  w2agg::fold32_words(st, act, C, negz_n, nfin_n, reject);
  // or histogram path (device): union word + 9-bin occ hist + scalars
  w2agg::fold32_hist(st, union_w, occ_hist9, negz_n, nfin_n, reject);
w2agg::entry_end(st, &e);                          // flush carry, invariants, saturate
w2agg::entry_register(&d, z, C); w2agg::entry_commit(&d, z, e);
w2agg::dispatch_seal(&d, U);                       // totals + checksum, state=sealed
err = w2agg::dispatch_verify(&d);                  // 0 only if intact/sealed/current
```
Fault semantics: 0xAA/garbage -> `kErrBadMagic`; sealed/open/started reuse ->
`kErrStale`/`kErrInProgress`; out-of-order/extra block -> `kErrBlockOrder`; short entry ->
`kErrBlockCount`+Shape; missing slot -> `kErrMissingSlot`; torn byte -> `kErrChecksum`;
rehashed semantic/tail corruption -> `kErrInvariant`/`kErrZeroBytes`. `epoch`/`seq` are
caller dispatch ordinals stored in header for metrics keying, not wall-clock.

Native operand modes (`w2agg_proto.cpp`):
- `RAW_F32`: exact `relu2_f32` mid (research v4 builder raw predicate).
- `BF16_DENSE`: `bf16(relu2_f32(y))` (official-mlp single store cast).
- `BF16_MOE`: `bf16(relu2_bf16cast(y))` (official-moe/vllm activation: clamp cast BF16 then square).
- `MXFP8`: BF16_MOE then per-token/32-block UE8M0+E4M3 round (`mxfp8_block_round32`,
  same formula as prior/w2_skip_model.cpp quantize_group); any nonfinite token-block rejects
  block (`reject_g`, copied bf16 values, nonfinite still active).
- Mid-buffer tap helper `round_mid_vals(MXFP8,...)`: BF16 cast mid then block round
  (for v4 builder which only has `mid` FP32). Verified: zero-word identical to exact
  MoE path over 400 blocks; counter entry identical over 16 K=2400 C=4 seeds; BF16
  dense-vs-measure zero partition 0/65536 over every BF16 input (value diffs 448/65536).

## Placement patch — `placement/w2agg_placement.patch` (apply -p1 at HIP root)

Pinned bases: `relu2_w2_v4_spec.hpp` sha 9e8cad7a..., `relu2_w2_v4_gfx1151.hip`
sha 6518a28c..., `bf16_relu2_w2_v2_spec.hpp` sha f9a75762...,
`bf16_relu2_w2_v2_gfx1151.hip` sha 049bcf10.... Adds `w2agg_spec.hpp` at root and
`#include "../w2agg_spec.hpp"` in both specs. `patch -p1` dry/applied clean; both pinned
host test suites compile & pass against the patched specs (v4 `TESTS_PASS`,
bf16 `ALL_TESTS_PASS`). HIP compile/run is not done here (no compiler/device): L2 patch.

1. `relu2_bitmask_build_v4_kernel` (v4 hip):
   - new trailing args `W2AggDispatch* agg, uint32_t agg_mode` (0=BF16 cast, 1=MXFP8,
     2=raw). Null agg => exact old path; extra `if (agg != nullptr)` branches off.
   - inside existing `for g` (8-lane chunk covers 32 cols, 4 cols/lane) per token compute
     native bits (cast; MXFP8 peak via xor-shfl max + 4-lane E4M3 round + reject),
     accumulate packed byte occ, union word `cw`, negz/nfin counts; xor-shfl reduce across
     lane&7 chunk; chunk0 writes `s_cmask[g], s_occb[g][0..4], s_negz[g], s_nfin[g], s_rej[g]`.
   - existing raw `s_masks`/unsafe/force/order untouched.
   - after `s_masks` complete, `tid==0` folds blocks g ascending via `entry_begin/fold32_hist/
     entry_end` (~100 B state in one thread) and writes `agg->e[z]`; errors go to err_flag.
   - launch wrapper appends `hipStream_t stream=nullptr, W2AggDispatch* agg=nullptr,
     uint32_t agg_mode=1u` (existing call sites unchanged); host validates magic/version/
     state==open/K/started==0/seen==0/U<=40/agg_mode<=2, arms `seen_mask=(1<<U)-1`
     before launch; caller calls `dispatch_seal(agg,U)` + `dispatch_verify` after the stream
     completes. Invalid agg returns `hipErrorInvalidValue` (no fallback). No global atomics;
     each CTA writes disjoint `e[z]` (86 B).
2. `bf16_relu2_w2_v2_build_active_kernel<T>` (BF16 trunk/shared W2):
   - appends `W2AggDispatch* agg=nullptr`; per j-block native `bf16(x)` mask -> union
     `__ballot`, occ hist via `__ballot/popc` per r, negz/nfin xor-reduce; lane0 folds
     `fold32_hist` across the K/128 x 4 sequence; lane0 writes `agg->e[0]`.
   - `launch_build_active_t<T>`/`launch_build_active` append `agg=nullptr`; host arms
     `seen_mask=1`, kernel writes slot0; caller seals U=1 (K=2432/7552 TP ranks).
3. Costs placed: 0 extra launches; 0 extra `mid` DRAM reads (piggybacks existing loads);
   extra ALU = native round per (t,col) + occ packing + xor-shfl 5 scalars/block + one-thread
   fold (G=75 steps: ~32-iter run scan dominates); new shared = 3584 B v4 (s_cmask 1 KiB,
   s_occb 1.25 KiB, nfin/negz 1 KiB, rej 0.25 KiB) + ~200 B state/entry. Null agg adds
   one uniform branch per block (predicted branch-off) — GPU timing unmeasured (D148).

## Reader recipes

- active cols `A`; overlap/reuse `sumpos-A`, `overlap/sumpos`; occ hist `occ[r]`;
  dead aligned groups `K/32-H32`, `K/8-H8`; run counts/max/buckets; per-expert union across
  slots at C=r is `C_hist[r]`, sum `union_A_sum`, `H32_sum`.
- Decision-only reader loads 3544 B vs masks/glists 111200 B (U=40,K=2400) = 31.4x less.
  Exact column/position lists are NOT recoverable: mask-loss witness two mirrored
  8-runs at 128..135 vs 376..383 give byte-identical dispatch and different masks; re-read
  cost is C*K*4 B (9.6/38.4/76.8 KB at C=1/4/8 for K=2400). Run-length buckets fold
  >=64 runs: bucket MAE 6.286 on lengths {100,50,20,10,5,2,1}, max exact=100.

## Handoff

- **Coordinator E**: use `dispatch_begin/entry_*/dispatch_seal/verify` around each W2
  dispatch (epoch=layer/step ordinal; seq=monotonic), key metrics by epoch+slot ordinal,
  reject reader if verify!=0; aggregate model metrics by C_hist and totals; for dense/shared
  U=1 slot0. Counter is nullable: keep old masks/glists authoritative until GPU A/B.
- **D148**: (1) HIP compile + GPU oracle parity for patched v4/dense kernels on synthetic
  `mid` fixtures (run both agg=null and agg nonnull, compare agg live vs host oracle);
  (2) time v4 builder with/without agg at C=1/2/4 K=2400, DRAM bytes identical, report
  cycles/entry + shared/occupancy; (3) decide run scanning parallelization (cur 32-iter
  thread0 loop ~80% of fold ns; split per-wave partial runs if serial tail hurts);
  (4) widen sumpos/negzero/nonfinite to u32 if K*C>65535 ever appears (only K<=7552 needed
  now); (5) real checkpoint calibration: build counter into replay tap after native
  rounding and compare stored vs synthetic/unknown (a45 three-row union dead 26.7%,
  empty 8-groups 16/12544=0.127%, empty 32-groups 0/3136 — real checkpoint still unknown).
