# D204 PLAN — route -> published record -> D182 slot join before dispatch

Assignment: E critical engineering, owner `work/d204` only, core 4 lock
(`flock -x <cycle>/limits/4 taskset -c 4`), one job, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` in work/d204/scratch, <=650 MiB RSS,
<=64 MiB generated payload, no payloads/network/HIP/Cargo/agents/edits.
Q=`<cycle>/compare-v1`; pinned inputs: `Q/d185/d185_bridge.hpp`,
`Q/d182/w2_planner.hpp`, `Q/d187/d187_router.hpp`, `Q/e224/d168_mapper.hpp`,
`Q/e224/w2.hip`, `M/hm_ml5_loader.{h,cpp}` (all manifests checked first).

## Decision (one join, minimal adapter)
`d204_join.hpp` namespace `d204::Join` owns only route-row -> D185 published
slot -> D182 planner slot mapping + publication gate:
- `bind_window(window, block_id, WindowBinding&)` recomputes the rank's row
  list from `window.experts` (z asc, entries asc) and requires
  `window.ranks[rank].launch_{z,wslot,gslot,rec}` equal it; `rec=(local_rec<<16)|z`;
  `expert_rank/local_rec` == D185 `Table.start/count` (171/171/170). Resolves
  `Table::slot(rank, bi, expert)`, requires published/gen>=1/len 5,849,216,
  parses 128 B HMNL header; seals/keeps the D182 planner slot s with
  `Planner::load(s,expert,loader)` (deep CRC/FNV/D168) and on first seal
  `memcmp` == D185 record bytes + equal digest. Captures
  `RowStamp{s,z,expert,local_rec,wslot,gslot,gen,ptr,digest}`.
- hot `check(stamps, phase=pre|post)`: O(rows), no record body. Per row:
  table slot published/gen==stamp.gen/ptr==stamp.ptr/n; parse 128 B header
  (magic/version/rank/N=1536/G=224/K=7168/stride fields/CRC); header digest==
  stamp.digest; planner state Ready + expert + arena header digest==stamp.digest;
  `window.ranks[rank]` row fields unchanged (drift/route-rec).
- `begin_step`: pre-check -> build `Batch` (row masks = run union mask, act per
  gslot, asc=1.0) -> `Planner::begin(Fast8)` -> `Launch` (24xS, block 256,
  shared 2048, lay=arena). `sim_rows` runs d187 `w2_record_slot` on
  `launch.lay + s*rec`; gather row -> `y_global[gslot]`; inverse = d187
  `scatter_inverse`. `drain_step`: `complete`, post-check; output gate true
  only if `Ok && y_ready && post-check Ok`; otherwise caller's output array/
  epoch untouched (no output publication).

## Falsifier / required cases
- **Refutation:** if `begin_step`/`Launch` accepts a record whose header digest
  != stamp (two valid records swapped in two published slots, or two valid
  planner arena rows swapped, or bind after swap), the launch y differs from
  per-expert oracle bits -> join refuted. Proper join must reject with
  DigestMismatch/ArenaMismatch/SealMismatch before `begin`, byte count 0.
- **Two-record inversion:** rank0 slots (0,local0) <-> (170,local170) swap
  pointers; both `validate_record(deep=true)`+D182 header pass; join rejects;
  naive `Planner::begin` after arena swap launches and differs on both rows.
- **Valid duplicated route:** M=4 topk=6 all 6 experts -> U=6,C=4,S=24;
  rows per rank 8, same record repeated 4x, union mask per z; per-slot bits ==
  independent oracle; inverse slot order exact.
- **Stale publication:** bind gen1; commit gen2 + finalize frees gen1 (old
  ptr never deref), digest changed via one payload byte -> reject
  StalePublication; rebind gen2 reloads and matches new oracle. Mid-flight
  commit between begin and complete -> post-check refuses publish.
- **Generation rollback:** gen2 stamp survives gen3 commit+rollback (ABA exact
  ptr/gen/digest -> accept); gen3 stamp vs rollback to gen2 -> reject; pointer
  swap same gen -> reject.
- **Cancellation/error:** cancel -> complete Cancelled/y_ready 0/gate false,
  slots Ready/healthy, next step publishes; cancel+stream err / kernel err ->
  fault/dirty/gate false, recover requires zeroize; counts preserved.
- **Wrong rank:** rank0 plan row for 171/341 -> Rank; header rank field mutated
  + CRC re-valid (deep valid record!) -> Header; cross-rank 170-record in rank1
  slot -> Seal/Digest; table span/count tamper -> Partition; boundary
  ownership `170->(r0,l170) 171->(r1,l0) 341->(r1,l170) 342->(r2,l0)`.
- **Counts invariant:** every failure path restores/asserts `owned=171/171/170`
  (512 total), table published count, boundary slot gen/ptr/pub, planner
  resident count, plan row counts 1/2/1 for [170,171,341,342].
- **Edges:** unpublished expert, unknown block, malformed rec/row order,
  corrupt magic/CRC, scale255 seal reject, empty rank window, arena bad.

## Price (logical bytes & measured L3 host)
Per row: join pre 128B table hdr + 8B arena digest =136; post 136; D182 begin
128B hdr + 896B asc =1024 -> **1296 B/row** vs full record scan 5,849,216 B
(header 128 + FNV64 body 5,849,088) = **4,513x** fewer record bytes.
Benchmark S=40 window (M=8 topk=5, 16/16/8 rows): hot step incl. 3×
check+begin+stub-y(6KB/row)+complete+post+gather+inverse+publish vs same with
per-row full_scan; plus single-row join vs full_scan vs `verify_slot`.
No warmup/exclusion; report ns/step, bytes, RSS, scratch, gcc/clang/ASan.
Allocation/zeroize/gen-rollback/rollback freed pointer under ASan.

## Negative controls (mutants must fail named marker)
skip digest compare; skip gen compare; skip rank/header check; skip post
check; skip planner-arena digest; skip rankplan rec/owner check. Plus naive
launch witness prints `REFUTE wrong_record`.

## Handoff
Coordinator E: include `d204_join.hpp` + `test_d204.cpp` proof; wire each rank
`Join` per (rank,layer block) with capacity>=max rows (16 prod win4; win8 U<=80
needs >=27 rows) into coordinator's launch wrapper; next named test =
cross-build <224> with this join's Launch on gfx1151 3-rank, exact device
differential + stale/cancel fault injection.
