# Y10 compact-Pass1 wire candidate review (cycle pinned y10)
# Read-only inputs: /tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/y10/{base,candidate}
# Writable: work/d118 only. CPU 4, one job, <=800 MiB, bounded.

## Baseline (BASE = 50affcf7^ / pinned y10 base)
Pass-1 per rank in `dspine2_draft_batch` (bs slots, rows=8*bs, k_cand=1024):
- D2H: 2 linear hipMemcpyAsync, total rows*1024*8 B (bs*64 KiB)
- Wire: allgather_equal_bytes per_rank = rows*1024*8 B (bs*64 KiB; bs=16 -> 1 MiB/rank, 3 MiB payload)
- CPU merge: rows=8*bs rows * 3072 keys, output 8*bs*1024
- Consumers read only j<count[b]<=max_count (slot0 j=0, prefix j<count, tail j<eff<=max_count)

## Y10 change
- stage packed [b*max_count+j] via 2D copy (if max_count<8) or linear (==8)
- wire/merge live_rows=bs*max_count; spread out to b*8+j via period=max_count gap=8-max_count
- capability bit 5 in fabric_preflight_mode exact-match preflight

## Ceiling / gain
Wire/D2H/merge row factor = 8/max_count (max_count=1: 8x; 2: 4x; 4: 2x; 7: 1.14x; 8: 1x).
Only when ALL slots in the greedy/sampled subgroup have count<8; adaptive multi_k=2 or
tail/limit steps benefit; default full-K non-adaptive batch max_count=8 -> zero traffic win.
Tail GEMMs unchanged (snd_rows=bs*7), no extra collective, sync_producer count unchanged.

## Invariants to falsify (production-bound CPU harness: real pinned functions extracted)
I1 stage/merge exact bytes/order equal base for j<max_count (ids+float bits, ordered/unordered)
I2 untouched j>=max_count never consumed (slot0, prefix_lengths, tail cast/compact, step selects)
I3 slot0 + tail sampled draws/sparse Q exact same tokens/probs for fixed seeds; losing entry changes
   prefix length in both equally
I4 stale pins across max=8 -> 1 -> 4 -> 8 never bleed into consumers
I5 error propagation (2D/linear copy failure, sync fail, capacity)
I6 rank skew max_count/bs: wire len or layout mismatch MUST be detected -> reject (no silent wrong)
I7 mixed revision rejected at preflight (bit5 exact compare) before init/steps
I8 mutants (gap8, nospread, linear+trim, srcpitch=trim, valoff=p1n, drop-last, stale extra tail,
   prefix-to-8, row reverse) each fail at least one assertion; baseline 0 diffs.

## Bounds
CPU host shim only (no HIP build/GPU timing); transport allgather modeled with strict per-rank len
check + equal-length skew case; build_distribution host scalar equivalent (merge/select/prefix exact
source-extracted). No claim of end-to-end tok/s; only pass1 bytes/rows/launch counts.
