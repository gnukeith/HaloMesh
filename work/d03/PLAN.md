# D03 PLAN — can one whole dependency round be removed from three-rank small decode?

## Correction log (written after inspecting the implementation)

- 2026-12-30, first draft: "the embedding table is replicated and peers send zeros, so the embed
  collective can be dropped for free." **Wrong.** `kernels/runtime/src/loader.cpp:485-489` shards
  `embed.weight` by columns (`gr=kVocab`, `gc=kHidden`, `lc=split32_extents(kHidden)[rank]`,
  `co=split32_offset(kHidden,rank)`, `axis=2`), so each rank holds one third of the columns.
  `forward.cpp:2069-2077` zero-fills the full-width row and gathers only the rank's own slice into
  it, so the collective is a real allgather of disjoint column slices: the canonical sum of three
  partials with disjoint support reconstructs the row. Candidate E2 as written is void; the
  corrected option E2' (replicate all three slices, assemble locally) is in section 2.
- 2026-12-30, first draft: "B removes 84 of 167 rounds at M = 8." Off by one. The measured
  count is 83 (embed 1, attention 40, FFN 40, engram 2). Corrected below; the simulator, not the
  arithmetic, is the reference.
- Everything else in this plan survived inspection unchanged.

Lane: D03, CPU 8 only, one job, scratch under `work/d03/`. No targets, devices, network, listeners, agents, commits.
Inputs (read-only): `../reference-v8` (proposed v8 kernels) and its transport; cycle `public/` not needed.
Input checksums (sha256):
- `kernels/transport/src/rdma_fabric.cpp` 03b94f504e643188e5bd1513fdd07de7ef0f76b552cd9b028ac656314f781e59
- `kernels/transport/src/reduce3.hpp` b801f7ec36111668358463b492a2d208e8b2dd40ecdbb1dd166b4f050a661024
- `kernels/transport/include/halomesh_transport.h` 0acd887dbe9355de75745cbb933aab2ddabecb997f3c592e05082b5568f32ce2
- `kernels/runtime/src/forward.cpp` 49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718
- `kernels/runtime/src/collectives.cpp` db5700ca38c1e8fe116a91acafdd25becccc9a254ee1882e1dfca899abeda356
- `kernels/runtime/src/runtime_internal.hpp` aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c

## 1. Current full path and cost (from the actual callsites)

One decode step = one sequence of blocking collectives. Every rank issues the same sequence, so
the sequence numbers, slots and tags line up; each collective is a barrier on both peers.

Per step, rows = M (M = 1 solo, M = 8 for eight sessions), kHidden = 5120, 40 layers:

| # | Callsite (reference-v8) | Payload (logical FP32) | Mode chosen by `bf16_mode` | Dependency rounds |
|---|---|---|---|---|
| 1 | `forward.cpp:2069` embed_rows, `OutputReduction` | M*5120*4 | BF16 in/out; two-round when M*5120*2 >= 65536 (M >= 7) | 1 (M<=6) / 2 |
| 2 | `forward.cpp:1483` attention output `OutputReduction` | M*5120*4 | BF16 in/out; two-round when M >= 7 | 1 / 2 |
| 3 | `forward.cpp:1521` FFN/MoE output `OutputReduction` | M*5120*4 | FP32 in, BF16 out; two-round when M*5120*4 >= 65536 (M >= 4) | 1 / 2 |
| 4 | `forward.cpp:1845` -> `apply_engram:472` layers 1 and 14 | M*25600*4 | FP32 in, BF16 out; two-round when M*25600*4 >= 65536 (M >= 1) | 2 |
| 5 | `collectives.cpp:859` `inline_pick_batch` (greedy / unfiltered) | 6 B per row, <= 16 rows | inline mailbox | 1 |

Rounds per step: M = 1 -> 1 + 80 + 4 + 1 = 86. M = 8 -> 2 + 160 + 4 + 1 = 167.
The transport's own `one_round_threshold_bytes` (43008) is not used by the runtime; the runtime
picks the mode in `runtime_internal.hpp:144` (`bf16_mode`) before `hm_rdma_engine_acquire_ex`.

## 2. Work to remove

Two candidates, both "one whole dependency round", both value-preserving by construction:

- **B (transport): one-round instead of two-round.** `HM_RDMA_MODE_ONE_ROUND_*` already exists and
  computes the same canonical rank-major sum `((p0+p1)+p2)` in FP32 with a single BF16 RNE, which is
  what `PREFILL_RS_BF16_AG` / `PREFILL_BF16_RS_AG` produce after their phase-2 forward. So B removes
  the phase-2 wait (one round per collective) at the price of P/3 (BF16) or P/2 (FP32 in, BF16 out)
  extra bytes per link. At M = 1 it removes 2 of 86 rounds (engram); at M = 8 it removes 83 of 167.
- **E2' (callsite): drop the embedding collective by replicating the table.** The table is
  column-sharded, so the round does carry information; removing it means every rank holds all three
  column slices (`kVocab*kHidden*2` = 1,323,827,200 B total instead of about 441 MB per rank) and
  assembles the row locally with the same canonical sum, which is what the simulator's `embed_local`
  variant does. Removes 1 round per step (2 at M >= 7). Bit-exact because the same `reduce3` runs on
  the same three slices (`-0.0 + +0.0 = +0.0` and sNaN quieting included), which the simulator checks.
  Cost: about 0.88 GB of extra weights per rank. Reported as an option, not a recommendation.

## 3. Assumptions

- Three ranks, two RC links each, 4 QPs per link, per-QP FIFO ordering, independent lanes, one CQ
  per link, WRITE_WITH_IMM with the tag in the immediate data, data visible before the recv CQE.
- All ranks run the same program and the same sizes (lockstep), as v8 requires.
- No measured link bandwidth or round latency is available to me; every timing statement stays
  symbolic in (L = cost of one dependency round, BW = per-link bandwidth).

## 4. Conditional end-to-end opportunity and counterargument

Removing k of N rounds on the critical path can save at most k/N of the step, whatever a round
costs: 1/86 = 1.2 % for one round at M = 1, 83/167 = 49.7 % for B at M = 8. The real saving is
(k/N) x (round share of the step), and the round share is unmeasured. B only wins if
L > extra_bytes / BW, i.e. if the phase-2 round costs more than the extra wire time; the current
switch point (65536 B) implies L*BW ~= 21.8 KiB for BF16 in/out and 32.8 KiB for FP32 in, BF16 out
(for example L = 1.75 us or 2.62 us at 12.5 GB/s). Counterargument:
if the fabric really delivers L*BW below that, two-round is already the better choice for M >= 4 and
the only removable rounds at M = 1 are E2' and the two engram phase-2 rounds.

## 5. Minimal disproof

Byte-level simulator, one collective at a time: any published byte that differs between the actual
mode and one-round, any rank that publishes different bytes for the same seq, any read before
arrival, any stale write into a reused slot, or any run that does not finish under an adversarial
schedule kills the candidate. Also kill it if the round count does not actually fall.

## 6. Exactness

Independent reference: canonical `((p0+p1)+p2)` with the documented NaN rule
(`rank_add` keeps the first NaN operand), single BF16 RNE, compared byte for byte with what each
rank publishes, on data that contains NaNs with distinct payloads, +-0, +-inf and subnormals.
FP order, values, visibility (result published only after both peers' data arrived, and for
two-round only after phase 2) and completion (SQ retirement before slot reuse) are asserted.

## 7. Independent validation

The simulator drives the real v8 state machines (`hm_rdma_rx_begin` / `hm_rdma_rx_accept`,
`hm_rdma_inline_*`, `hm_rdma_plan_tiles`, `hm_rdma_shard_bounds`, `hm_rdma_stripe_plan`,
`hm_rdma_credit_ok`, `hm_rdma_ring_slot_reusable`, `hm_rdma_signal_next`) and the real scalar
`reduce3`, extracted verbatim with line ranges, instead of a re-implementation. It is still a
model of the wire, not hardware, so it can prove byte equality and deadlock freedom under the stated
assumptions, and nothing about speed.

## 8. Future isolated hardware protocol (not run here)

On the three nodes, with one collective size at a time and no model: time one-round versus two-round
for M in {1, 2, 4, 8, 16} with the GPU stream fenced, record L and the achieved per-link bytes/s, and
compare published bytes between the two modes. That is the only measurement that can settle the
break-even; it needs owner approval and the pre-deploy gate.

## 9. Retention and fallback

If B loses on hardware, keep `bf16_mode` as is; E2' is independent of the fabric and can stay on its
own. If E2' is dropped, the embedding collective returns unchanged. Nothing in this lane edits the
engine; the simulator and its outputs are the only artefacts.
