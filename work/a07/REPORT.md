# A07 REPORT — segmented DSpine2/DFly2 draft-stage execution

Role: independent investigator, CPU 3, decode mechanism, no policy retuning. Lane `work/a07/` only.
Inputs: `../reference-v8/kernels` (read-only), `cycle/brief.md`. No device, no network, no engine edits,
no worker change, no exposed knob change, no approvals, no commits.

## 1. Answer

**Yes for a shape-locked subset, no for naive row shrinking.**

A session that offers `count = c` tokens consumes only rows `0..c-1` of its 8 padded rows
(`k_dspine2_prepare` fills rows 1..7 with `kDspine2MaskToken`, runtime_ops.hip:3793; the tail reads
sender row `j` for draft `j`, dspine2.cpp:1991). Rows `c..7` are computed through the whole 3-stage
backbone and never read. Removing them is bit-exact **only** if no M-sensitive call changes shape.

* **Tier 1 (recommended candidate):** add a device-side `keep[]` early exit to four row-proportional
  kernels — `k_dspine2_scores`, `k_dspine2_normalize`, `k_dspine2_attn_out`,
  `k_dspine2_topk_local`. Grid, M, collectives and layouts unchanged. **0 signature mismatches over
  3,846,794 retained-row-site samples.**
* **Naive row shrinking (dropping padded rows from the GEMM/hc/MoE calls too): REFUTED.** 144,565
  variant changes and 2,602,745 M-only changes over the same sweep.
* **Tier 2 (compacted pass-1 rows + shrunk row-scaled collectives): not worth it.** It adds 0.4 pp over
  Tier 1 (1095.3 MB vs 1104.1 MB on the ragged case) and needs a row map threaded through four host
  functions. Drop it.

## 2. Where the padded-row tax actually is

The obvious suspect is wrong. At M <= 64 the draft GEMMs are weight-bandwidth-bound, so their cost is
M-invariant and dropping rows buys nothing there. The row-proportional terms are:

| Term | Padded bs=8, ragged {8,8,8,4,2,1,1,1} | Share |
|---|---|---|
| attention context re-reads | 2034.0 MB | 95.7% |
| `k_dspine2_topk_local` radix passes | 73.7 MB | 3.5% |
| row-scaled FP32 AllReduce | 15.3 MB | 0.7% |
| pass-1 D2H + 3-rank AllGather | 2.0 MB | 0.1% |

Each (session, slot, 4-head group) block reads the whole `kDspine2ContextWidth = 904`-row context
(runtime_ops.hip:3933-3946 and 4016-4031), i.e. `groups_per_slot` times per query row per stage, in
both the scores and the PV kernel. Padded query slots pay that in full and are never read.

## 3. Exactness results

| Claim | Verdict | Artifact |
|---|---|---|
| RNG stream cannot move under a segmented plan | **PROVED** | `[1]`; key is `f(seed, step_id, seq_id, emitted, depth)` (dspine2.cpp:373, spec.cpp:129) — no batch position, no row |
| Shrinking the context block-row tail is bit-exact | **PROVED** | `[2]`; padded block rows carry `-INFINITY`, `expf(-inf-peak) == 0.0f` exactly, `+0.0f` is exact, and `attn_out` skips them via `(r-glob_end) > slot`. Numerically bitwise-equal for keep=1..8 |
| Compacting tail sessions is bitwise exact | **PROVED** | `[2b]`; bf16 `tail_step_act` + `tail_rms_align` chain with the real index formulas, padded vs compacted, bitwise identical |
| Tier 1 changes no retained row's (variant, M, offset) | **PROVED** | `[3]`; 20,680 plans, 0 mismatches |
| Naive shrinking preserves arithmetic | **REFUTED** | `[3]`, `[4]`; see section 4 |
| Sorting the DSpine2 batch by count is free | **REFUTED** | `[5]`; see section 5 |
| GEMM per-output-element K order is M-independent | **UNVERIFIED** | no split-K `atomicAdd` in hip/linear.hip, but the tiling was not read. Tier 1 does not rely on it |
| MoE dedup is order-invariant under a changed row set | **UNVERIFIED** | dedup groups rows by expert (dspine2.cpp:84-110). Blocks any MoE row shrinking |

## 4. Counterexamples at real shape thresholds

Smallest plans that cross each threshold, from `[4]` (`v` = variant bits, `M` = rows handed to the kernel):

| Threshold | Smallest crossing plan | Padded | Naive |
|---|---|---|---|
| `rows == 1` GEMV vs GEMM (forward.cpp:57-88) | bs=1, counts {1} | rows 8, backbone v=3 M=8 | rows 1, v=7 M=1 |
| `rows <= 16` fused hc + fused MoE (dspine2.cpp:1662, 76) | bs=3, counts {1,1,1} | rows 24, v=0 M=24 | rows 3, v=3 M=3 |
| `snd_rows <= 16` paired GU_h (dspine2.cpp:1772) | bs=3, counts {2,1,1} | snd 21, spine v=2 M=21 | snd 1, v=5 M=1 |
| `bs == 1` ctx_up solo path (dspine2.cpp:1614) | bs=3, counts {2,1,1} | bs 3, entry v=0 | bs 1, entry v=1 |
| `bs > 1` hop compaction (dspine2.cpp:186) | bs=2, counts {8,1} | bs 2, spine v=3 | bs 1, spine v=1 |

Correction to an earlier reading: `ProjectionSlice::launch` (runtime_internal.hpp:1863) **never pads M in
the draft path**, because every dspine2 call site omits `original` and the default is 0
(runtime_internal.hpp:1985-1990), so `live >= original` is always true. The 16/17 and 64/65 padding
thresholds belong to the prefill path, not to the draft stage. A naive plan therefore hands the GEMM
M=3, not M=17.

## 5. A pre-existing hazard the plan must respect

`dspine2_u_state` is indexed by **batch position**, not by session
(`base = b * kDspine2Block * kDspine2SpineDim`, runtime_ops.hip:4217), and it carries across hops and
steps. `DflyBatch::add` sorts slots by count descending (runtime_internal.hpp:773) but
`Dspine2Batch::add` does not (811). Porting DFly2's sort to DSpine2 makes session 101 read lane 2
instead of lane 1 — a silent state swap, demonstrated in `[5]`. Any reordering must permute
`dspine2_u_state` with the batch. Note this also means the *current* engine's state lane depends on
batch composition, which is worth a separate look by F01.

## 6. Cost vs the strongest existing path

Strongest existing DSpine2 path = today's code: `eff_max_count` step cut (dspine2.cpp:1822),
`active_mask` early break (1969), and `compact_cand` (1924) which already skips idle sessions in the
candidate scoring. Modelled structural bytes (not time):

| Case | Padded (today) | Tier 1 | Tier 2 | Tier 1 saving |
|---|---|---|---|---|
| 8 sessions, all count=8 | 2125.0 MB | 2125.0 MB | 2125.0 MB | **0.0%** |
| 8 sessions, ragged {8,8,8,4,2,1,1,1} | 2125.0 MB | 1104.1 MB | 1095.3 MB | 48.0% |
| 8 sessions, short {2,2,2,2,1,1,1,1} | 2123.8 MB | 411.4 MB | 397.9 MB | 80.6% |
| 2 sessions, ragged {8,1} | 531.2 MB | 300.7 MB | 298.7 MB | 43.4% |
| 1 session, count=1 | 265.5 MB | 34.9 MB | 33.1 MB | 86.8% |

DFly2 for comparison: `dfly_draft_batch` already launches its tail head GEMM with `M = live(j)`
(spec.cpp:878-885) and `live(depth)` is a prefix after the sort (`[6]`, verified). The padding left in
DFly2 is its backbone at `size*6` rows; I did not verify DFly2 backbone row-independence.

Separate exact, zero-risk item: the entry `ctx_up` block and `dspine2_spine_hop` issue
`7*(2*bs) + bs` D2D `hipMemcpyAsync` per draft batch (dspine2.cpp:1620-1636, 186-193) — 120 for bs=8.
These are pure data movement, so one gather plus one scatter each is byte-identical and removes ~116
async launches. This needs no row dropping and no shape change.

## 7. What limits this result

* **The win is conditional on ragged or short offers.** If the scheduler offers `count = 8` for every
  session, `padded_rows == kept_rows` and the saving is exactly 0.0%. The opportunity depends on the
  offer policy owned by B01, not on this lane.
* **Bytes are not time.** The 904-row context is re-read 6 times per query row and 8 sessions put
  7.4 MB in flight, which is near L2 size on this class of part. If the context is largely L2-resident,
  the 95.7% term collapses and Tier 1 is not worth its complexity. This is the single decisive unknown.
* `local_heads` is 16 or 24 depending on rank (`n_groups * 8`, loader.cpp:128), so the attention term
  moves by 2/3.
* MoE row shrinking stays blocked; that is where a further ~23% of expert traffic sits, but it needs a
  bit-exactness measurement first.

## 8. Future isolated hardware protocol (not authorized here)

Dev machine, cross-targeting the cluster arch, one job, frozen weights, one fixed ragged batch:
1. Run the padded plan and Tier 1 on the same batch; compare per-retained-row bitwise outputs of
   `attn_kv`, `scores`, `dspine2_cand_ids/vals` and the `dspine2_u_state` lanes.
2. Measure the draft stage alone, warm, >= 5 runs, interleaved A/B, with clocks and power logged.
3. Read the L2 hit rate for `attn_kv` during `k_dspine2_scores`; that number decides whether Tier 1
   ships.
Only step 3 can move this from L2/L3 to L4.

## 9. Retention and fallback

Retain `work/a07/` only. Fallback experiment: if the L2 measurement shows the context is resident,
drop Tier 1 rather than ship it, and keep only the D2D copy batching from section 6.

## 10. Reproduce

```
cd work/a07
g++ -O2 -std=c++20 -Wall -Wextra -o seg_check seg_check.cpp
taskset -c 3 ./seg_check > seg_check.out
```

Exit 0, `ALL CHECKS PASSED (0 failed checks)`.

| File | sha256 |
|---|---|
| seg_plan.hpp | 756520ca4f4af85a859cee76e6383e1b7796e429a7fa25bf62b7e52cfb7ed3ca |
| seg_check.cpp | 095eac59c95252ced252381c069616ba3e8fcb384e319b223fdadb184587dcbe |
| seg_check.out | c2dca09b89547b3ae36c51adba2a623ff0a51c868bb039ca6f026c1c88730c55 |
| PLAN.md | b5a6e1617b47175fb7fa89dc93c91f2b0a1308ce78831d7e694309279fa9b42e |

## 11. Dependencies and dissent

* Depends on B01 for the offer-count distribution; without it the size of this opportunity is unknown.
* Dissent recorded: Tier 2 and MoE row shrinking are deliberately not proposed. Both are smaller than
  their complexity, and MoE is not proven exact.
* No self-approval. Independent review required, including independent reviewer.
