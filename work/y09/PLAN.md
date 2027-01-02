# Y09 PLAN — exact live-row tail for ragged independent S8 decode

Lane: y09. Scope: `dspine2_draft_batch` Pillar-3 serial tail only
(`reference-v8/kernels/runtime/src/dspine2.cpp`, `runtime_ops.hip`,
`runtime_internal.hpp`). Read-only inputs: `../reference-v8`, `cycle/{y07,y04,d102,dspine-source}`.
[Local workflow details omitted.]

## 1. Current full path and cost (read from source, not measured)

`dspine2_draft_batch` runs a serial tail over `j = 1 .. eff_max_count-1`
(`eff_max_count = max_b target_k[b] <= kDspine2Block = 8`). Every step is sized by
`bs = batch.size`, never by the number of slots still live:

| per step j | today | reads | live-only would be |
|---|---|---|---|
| `dspine2_tail_step_act` | `bs` blocks | `gh/uh[b][j-1]`, `prev_toks[b]` | `m_j` blocks |
| `tail_down_proj` GEMM + FP32 AllReduce | `bs*kHidden` = `bs*20480 B` in, `bs*10240 B` BF16 out | `act_buf` | `m_j*kHidden` |
| `dspine2_tail_rms_align` | `bs` blocks | `x_norm[b][j]`, `rms[b][j-1]` | `m_j` blocks |
| score shard + `F32HostReduction` | `bs*k_cand` = `bs*4096 B` | compact entries | `m_j*k_cand` |
| select + inline agreement | live only | — | unchanged |

Live set at step j is `active_mask & {b : j < target_k[b]}`. The score *entries* are
already filtered statically (`if (compact_cand && j < target_k[b])`), so the score
kernel is not the waste. The waste is: the down-proj GEMM + AllReduce, the score
AllReduce padding, both per-row kernels, and the host id staging — all sized by `bs`.
For `bs=8`, one step moves `8*(20480+10240+4096) = 278 528 B`; a ragged profile with
`m = 7,5,4,3,2,1,1` moves `23/56 = 41 %` of that.

Round count is **not** reducible: each step is a serial dependency
(GU_e[prev_tok] -> down-proj -> rms -> score -> select -> agree). 7 steps stay 7 steps.

## 2. Work to remove

Dead rows only, and only their bytes/FLOPs:
1. `bs - m_j` rows of `tail_down_proj` GEMM + its FP32->BF16 AllReduce payload.
2. `bs - m_j` rows of the score AllReduce payload (today they are transported zeros).
3. `bs - m_j` blocks of `tail_step_act` and `tail_rms_align`.
4. Host `memcpy` of `k_cand` ids into `dspine2_step_ids_pin` for rows with
   `j >= target_k[b]` (never read in the compact path).

Nothing else changes: no kernel, no tile, no threshold, no offset of a live row.

## 3. Mechanism

A per-step dense row plan `plan.row[d] = b` over the live set, `m = popcount`.
Row *inputs* stay at their canonical addresses and are read through the map
(`b = plan.row[d]`); row *outputs* are written dense (`d`). Only two kernels gain a
by-value `Dspine2RowMap` argument; the compact score entries carry the dense index in
their existing 4-bit batch field, so the score kernel is untouched.

## 4. Assumptions (each checked against source, each falsifiable)

A1 `live_mask_j = active_mask & {b : j < target_k[b]}` is identical on all ranks.
   Source: `target_k` is adopted from rank 0 in sampled mode (`agreed_k`), and equals
   `batch.slots[b].count` in greedy; `active_mask` is the agreed `StepAgree` payload.
A2 `live_mask_j != 0` whenever the loop body runs. Source: the post-step check
   `agreed.active_mask & ~allowed` with `allowed <= {b : j < target_k[b]}` forces
   `active_mask <= target_mask_j`.
A3 `dense_rows<M>` per-row output is M-invariant. Source: `acc[r]` chains are
   per-row; weight fetch order depends only on the output column and lane; the final
   cross-lane tree is the XOR 16/8/4/2/1 butterfly in both the `M<=8` (`sum_wave`) and
   `M>8` (`__shfl_xor`) branches; `dense_sum` is shared; non-finite sums are rejected,
   not stored.
A4 The AllReduce is elementwise and payload-size invariant. Source: `reduce3` computes
   `rank_add(rank_add(a,b),c)` with rank-ordered operands in one-round, two-round and
   RS/AG; scalar and AVX-512 RNE are bit-identical (`hm_rdma_f32_to_bf16_rne` vs
   `pack_rne`); chunking only changes which elements take the scalar tail.

## 5. Conditional end-to-end opportunity and counterargument

Win = `beta*DeltaBytes / (alpha*Rounds + beta*Bytes)` where `alpha` is per-round
latency and `beta` per-byte cost. **3x on the tail phase requires the tail collectives
to be bandwidth-dominated, not latency-dominated** (`beta*Bytes >> alpha*Rounds`).
That is unmeasured here. If the 7-step chain is latency-bound, this patch is
incremental (bytes and FLOPs only) and the real lever is round elimination, which this
contract forbids. Counterargument to my own claim: with `m_j` small the payload shrinks
but the round trip does not, so p99 ITL barely moves.

## 6. Minimal disproof

A CPU differential that runs the original and the patched tail on the same mirrored
arithmetic and requires bit-identical tokens, probabilities, masks, statuses and RNG
draws. It must fail on a deliberately mis-mapped candidate (entries keep the original
row index) and on a near tie broken by a reordered reduction.

## 7. Exactness

No re-quantization, no precision change, no threshold change, no tie-break change, no
RNG change, no status-code weakening. The one deliberate strengthening is a plan digest
carried in the existing 96-byte `StepAgree` payload: a rank whose locally derived plan
disagrees with the owner's now returns `HM_ENGINE_E_PROTOCOL` instead of silently
running a differently sized collective.

## 8. Independent validation

Two fresh blind reviewers under `review policy`, same pinned revision, same
artifact set, no self-approval. Not requested by me.

## 9. Future isolated hardware protocol (not run here)

Dev machine: build v8 with the patch, run `kernels/tests` + `runtime/tests`, then on an
isolated node measure per-step collective bytes and step time for uniform K8, uniform
K3 and a ragged profile, A/B interleaved, median of >=5, `correct:true` from greedy
parity. Gate on all three shapes.

## 10. Retention and fallback

Retention: keep only if bit-exact parity holds and the ragged shape does not regress
uniform K8. Fallback: `compact_cand == false` (non-zero-copy or pipe) runs the original
full-`bs` tail unchanged, so the patch cannot regress that path. Compile-time switch
`kDspine2TailLiveRows` in the plan header allows an A/B without editing the loop.
