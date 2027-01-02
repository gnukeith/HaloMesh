# D240 PLAN — actual arm order + inter-pair journal accounting (core 9, D)

Scope: `scratch/md1/src/md1_controller.py` only `journal_state`/journal helpers and
`run_comparison` creation/closure. Base = `cycle/pinned/md5b/candidate` (md1 hash
`7ad555b4…0e7d`, d188 already present). No manifest/fixture/stream/gate changes.

## Current defects (a146 F4 + md5 req 3/5/6)

1. Journal always writes `slot=baseline` then `slot=candidate` for every pair, while
   generated placement is AB on even pairs and BA on odd (`res["order"]`); arm records
   omit actual arm label, cache epoch, event extents, and observed gap delta.
2. Negative control candidate slot journals `arm=y12` although generated candidate run
   is `arm=original`.
3. No journal record for `interruption_between_pairs`, only declared intra-arm `ns`.
4. `journal_state` accepts lone `run_close`, mismatched `run_id`, duplicate/out-of-order
   lease epochs, unbound arm open/close, and forged/missing/redundant records.
5. `pairs` reaches `range(pairs)` / `evaluate_pair` before any type/cap check.

## Change

- Emit per pair, in actual execution order: `lease_open(epoch=p)`, for each slot:
  `arm_open(pair,order,slot,arm,epoch,start_ns)` + `arm_close(...,status,start_ns,end_ns)`.
  Between the two arms emit `interruption(scope=arms,pair,order,from_slot,to_slot,ns,delta)`
  with `delta = second.start_ns - first.end_ns` (equals `observed_interruption_ns`).
  After `lease_close`, before the next pair, emit `interruption(scope=pairs,pair,next_pair,ns,delta)`
  with `delta = next_pair_min_start - prev_pair_max_end`. `run_close` keeps `run_id,outcome`.
- Add `journal_expected(...)`/`journal_verify(...)` binding every record field to
  generated `results` (order, arm label, cache epoch, extents, observed delta, status,
  outcome); `run_comparison` verifies written records equal expected before returning.
- Rewrite `journal_state` as a strict state machine: run_open→runs→run_close(run_id match,
  single close), sequential lease epochs, exact pair parity AB/BA + slot order + arm label
  (negative→original) + epoch 2p+1/2p+2, open/close identity equality, interruption delta
  equality and `ns>0, delta>=ns`, inter-pair gap required before pair>0, reject forged,
  missing, redundant, partial-start, wrong-epoch, zero/negative-gap, post-close records.
- Validate `pairs` is a real int in `1..rules["plan"]["pairs"]` before mkdir/journal/build.

## Falsifier

Baseline copy fails: AB/BA journal order/label/epoch/delta, missing pair gap, lone/mismatch
close accept, zero-gap rename accepted. Patched passes all new checks, original 41 md1
tests, d188 16 checks, valid AB/BA/negative/positive controls, and interruption at every
record boundary. No tolerance/verdict changes: zero/negative gap still returns invalid
pairs (d188), but its journal is not strictly closed.
