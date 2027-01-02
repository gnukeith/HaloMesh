# d171 blind review plan — y17 greedy DSpine2 tail gather

Inputs (verified): pinned/y17 manifest 3b57a3eb…cec9, candidate.patch 8ff72762…2d88;
replay onto base gives 0-line diff vs candidate tree.

Full path: dspine2_draft_batch tail loop (j=1..eff-1) does
1) tail_step_act, 2) down_proj OutputReduction (bf16 allreduce) + rms_align,
3) compact/full shard score kernel writes rank-owned dots into dense [bs, k_cand],
4) stock F32HostReduction dense FP32 allreduce (3-rank reduce3) -> host select on
   each rank -> rank0 inline agreement of toks/active_mask.
Candidate (greedy only): once-per-engine 20B inline head-shard vote, per-step counts
of owned positions, pack owned dots into original order, hm_rdma_allgather_bytes
one-round to all ranks, rank0 rebuilds rank-order canonical (reduce3) dense scores,
rank0 selects, existing inline agreement carries toks+layout digest; peers skip pack
select but still update draft metadata from agreement. Sampled unchanged.

Remove: 3x wire amplification of dense allreduce (each rank sends full 4*bs*k bytes
to 2 peers = 6*payload vs 2*total_owned≈2*payload), two-round mode at bs=16, dense
vector_reduce3 on all 3 ranks, and peer host select. Added: O(bs*k) host pack each
rank + O(bs*k) reconstruct rank0, planning scan overlaps kernel, inline vote amortized.

Falsifiable tests (CPU L3 semantics, actual candidate headers + actual collectives.o):
- bitwise dense parity: full reduce3 over compact/full kernel outputs vs gather
  rebuild (incl -0/+0, inf, q/sNaN, invalid id, unowned gap, nonuniform/zero shards,
  bs 1..16, partial ran_mask, inactive rows, repeated steps/stale thread_local).
- engine agreement: nonuniform partition, overlap/zero/gap fallback, capability
  vote fallback, once-per-engine inline count, repeated calls, later flip error,
  corrupt tag/wire, digest mismatch vs permuted ordered-ids silent case.
- transport participant: zero-slice rank, all-zero step, offsets/bytes disjoint,
  local src in dst (in-place), packet count/wire bytes per step.
- actual collectives.cpp: sync_producer_stream same/other stream ordering (producer
  written at sync), dspine2_greedy_gather_bytes slot/vote path and fallback errors.
- whole-loop model vs stock: 3-rank simulated draft steps, token parity, wire/phase
  counts; privacy grep no payload logs; dead-code/unused scan; rollback = patch -R.
- negative controls: baseline dense allreduce differs? (equal is requirement; control
  is disabling gather -> stock path, plus deliberately mutating pack order/digest to
  show harness detects a 1-value/bit flip and digest blind spot).

Verdict after evidence. No source edits to candidate.
