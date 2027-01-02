# D230 PLAN · skip unconsumed Pass-1 merge rows in Y20

Inputs checked: Q/p7 manifest fab897… ok (`sha256sum -c`), Q/agreement manifest ok,
V dspine2.cpp 648462…, pinned/y12 65f119…/a60de…, pinned/y20 32d16…/8d06… manifests ok.
Lock core 9, one-job, TMPDIR=work/d230, ulimit -c 0 -f 16384.

## Live set (pass-1 caller, y20 candidate)
Caller computes `max_count=max slots[b].count` before gather/merge. Rows are
`(b,j), b<bs, j<8`. Later host/GPU reads:
- prefix (`dspine2_pass1_prefix_lengths`): sampled only, slot b reads j=0..target_k[b]-1 (break),
  target_k[b]<=count[b]<=max_count.
- slot0 select/sparse Q: row (b,0).
- tail pack loop: every j=1..eff_max_count-1 copies row (b,j) for ALL b into step_ids,
  compact scan/scatter only live b `j<target_k[b]`; noncompact score_shard reads ids for all b,
  selection only `j<target_k[b]` and active_mask. eff_max_count<=max_count.
- ordered/spine: separate allgather call rows=bs*7, default max_depth=8; all rows live.
- rejected/verify/graph/cancellation: consume copied drafts/sparse rows, never merged staging;
  next call overwrites live rows, dead rows remain poison. No consensus change (batch counts
  and merged values identical on all ranks; final decisions unchanged).
=> Pre-merge safe bound: all (b,j) with j < max_count; rows j>=max_count unwritten/poison.
Stronger post-prefix bound j<eff_max_count exists but needs staged caller (not minimal y20 delta);
we test variable counts/max_count and measure max_count path.

## Delta
Minimal y20 delta: plumb `max_depth` default 8 through allgather/merge (same as y12), clamp;
fast helper loops blockwise r0+=8, r in [r0, r0+min(depth,rows-r0)); generic loop step
`next_row` skips dead tail of each block (ordered/k_out<=64/fallback paths). Zero behavior/
output change for live rows, dead rows untouched; ordered default full-row path identical.

## Witness + tests
Independent witness (mmap PROT_NONE dead rows + poison mutations + exact live sequence):
prefix, slot0+sparse select, compact/noncompact tail pack+score, rejected verify, ordered spine,
graph-style replay, depth transition/cancel reset, sentinel/error & high-id live rows; live
mutation must change output/error, dead mutation must not. Deterministic tests (no fuzz) added
to test_runtime delta.

## Benchmark / reject
Host fixture arms: v8-full, y20-full, y12-generic-skip, path=y20-skip, gather-only floor.
Include full deinterleave gather + counts/max scan bookkeeping + merge + output checks.
Patterns: exact finite, ties/signed zero, sentinel/error poison, live exception/high-id.
bs={1,2,4,8}, variable per-slot counts (depth 1..8, ragged max=8), paired median + q25/q75/p95,
48 balanced order blocks, two runs. Reject if path paired median saving vs y20 vanishes after
gather+bookkeeping or any live row/sequence/consumer mismatch.
