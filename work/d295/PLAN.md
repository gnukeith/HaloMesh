# D295 PLAN — lease -> route/dispatch -> checked residual consumer

## Decision
Does D273's single-copy resident lease API survive handoff through D281's
route/dispatch and a checked residual consumer with exact outputs/states, while
full-copy checked control pays copy bytes and persistent leases pay release stalls?

## Current path / gap
- D273 `Runner` holds per-flight `LeasedJoin` table leases + `LeasedD5` row leases
  through replay/drain and releases at `complete`; published `dest[3]` is flat y.
- D281 consumes `y` with no provenance: `build_partials` (slot order, rank partial
  `dst=fadd(dst,fmul(w,y))`) -> ME16 `F32_F32` Asc `((p0+p1)+p2)` -> ME14 norm/up/
  shared/write -> D262 read. There is no lease/tag handed to dispatch or tail.
- Missing API: `RowStamp`/`D5Stamp` carry expert/rec/gslot/gen/digest/ptr but no
  layer/group; consumer takes raw `y`. Minimal adapter `d295` adds `RowTag`
  (layer/group/epoch/rank/expert/rec/gen/digest/ptr + consumer lease copies) and
  `Wire`; legacy stamps alone accept a wrong-layer same-shape row, so guard needed.

## Work to remove / test
- Synthetic 224-group (`N=1536,K=7168,G=224,topk=4`, 8 whole experts, 3 ranks
  171/171/170) cases:
  `T1_disjoint`, `T2_disjoint`, `T2_shared` (same entries both tokens),
  `T8_mixed` (2 windows: shared tokens, disjoint tokens, cross-window reuse).
- Arm A `persistent_lease`: hold D273 flight/route/D5 leases + acquire consumer
  table/D5 lease handles per row, validate at dispatch and before/after residual
  tail; zero record/y copies.
- Arm B `full_copy_checked`: D273 `Variant::Copy` snapshots HMNL+D5 flight rows,
  dispatch copies y rows, checks snapshot digests; no live lease during dispatch/
  tail; measured extra bytes + 0 stalls.
- Same accumulation order/counts/wire (`F32_F32` partials `[R][T][1536]` bytes,
  latent F32 `[T][1536]`), same tail (`ME14::join` reference exact stage diff 0,
  D262 read + indep diff 0). Compare outputs FNV, state (table/d5/dest digests,
  gen, active leases/refs), counts, release stalls, copy bytes, peak lease meta.

## Negative / edge controls (all execute)
swapped expert, wrong layer (legacy stamp ambiguous + adapter guard), wrong owner,
stale completion (old epoch + old generation lease/tag after reuse), failure after
partial publication (rank0 pending + rank1 stream/kernel fault -> whole window zero
pub, consumer state unchanged, refill exact), invalid scale (asc 0/inf/weight255),
route mismatch (tag/plan mismatch + gslot permutation). Old generation retained
across reuse: A->B gen2 commit blocked while leased, B refill exact, old gen1
lease/tag rejected StaleLease/StaleGen, rollback restores gen1 bytes/refill A exact.
Mutant builds disable layer guard + consumer slot/tag checks to prove failure load.

## Falsifier / cost
Falsified if persistent vs copy outputs/states/wire/counts differ, or any defect
not rejected before consumption, or copy has fewer checks/bytes without paying
copy, or lease stalls not 2/0. Evidence L3 synthetic host only; no native parity,
device timing, model speed or real payload claim. ME17 owns arithmetic only.
Locks: `flock -x cycle/limits/4 taskset -c 4`; ulimit -c 0 -f 16384 -v 665600.
