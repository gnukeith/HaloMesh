# D216 PLAN — eliminate streaming gather rereads without deferring first useful read

Assignment C D216, owner `work/d216` only, lock 5, core 5. Private development study.
Inputs (read-only): Q=`review/cycle/compare-v1/mc13` originals, patch, harness and
`new_gather.inc`; Q/mc8; V=`review/reference-v8/kernels/transport/src/engram_io.cpp`.
[Local workflow details omitted.]

## 1. Decision this study must settle

MC13 streams per chunk but issues a **top-up reread** whenever a later chunk
references a block whose first read already completed and whose staging slot was
recycled. The discriminating case is `dup8192`: baseline 547 blocks, MC13 2,531
submitted reads (+1,984 top-ups).

Can a bounded retained-representative/completed-block reuse scheme in
`gather_8col_progressive_impl` remove those rereads while keeping:

- the original block submit set/bytes and first-occurrence order,
- byte-identical row/flat landing buffers at every chunk,
- identical `ready_rows`, callbacks, statuses, cancel/timeout layout checks,
- identical Tier-0/Tier-1 state,
- first useful read/chunk at MC13 speed, and
- bounded staging/peak bytes and acceptable host work?

## 2. Hypothesis and strongest competitor

- **H0 (control):** V originals (`orig/`) — whole-step prepare, one read per
  distinct block, first read late at 8192 rows.
- **H1 (strongest competitor):** MC13 (`mc13/`) — per-chunk streaming, early
  first read, cross-chunk dedupe map, late refs while in-flight, top-up reread
  after completion/eviction.
- **H2 (candidate):** stream exactly as MC13, but retain a **bounded pool of
  validated completed blocks owned by the reader** (fixed page cap, not the
  mutable staging slots). Later-chunk references to a retained block scatter
  from the owned copy directly during chunk preparation, with no new read and
  no pending-count inflation. If the pool is full or the block was not retained,
  fall back to MC13's top-up path. Eviction is explicit; the staging operand is
  never reused as a retained pointer.

## 3. Falsifiers (any one rejects the candidate)

- F1. Any strict-suite difference vs original V: status, final/published
  `ready_rows`, callback sequence, cancel flag, landing bytes/digests,
  per-chunk digests, oracle bad count, Tier-1 state digest, first-occurrence
  submit order, or distinct block set.
- F2. Submitted bytes/blocks exceed original V's distinct block set on cold,
  bound, or dup fixtures (reread not eliminated / hidden amplification).
- F3. Error/cancel/timeout path hides an error, returns a different exact
  status, publishes a chunk after error/cancel, or leaves an in-flight read.
- F4. Retained data is read through a stale/recycled staging slot, or a
  colliding block in another chunk/scattered row gets wrong bytes.
- F5. Peak retained/staging bytes are unbounded or exceed the stated cap.
- F6. First useful submit/chunk is materially deferred vs MC13, or added host
  work makes cold/bound/dup worse after overhead (no benefit).
- F7. Strict C++20 build fails or a negative mutant is not caught.

## 4. Exactness plan

Keep MC13's ordered `prog_reqs`, per-chunk run merge and Tier-1 publish.
For each later-chunk reference to an already-completed block:
1. look up the bounded retained pool by block;
2. on hit, validate the slot pad via the same scatter helper and copy the row
   payload into the sink; no pending increment;
3. on miss, use MC13's existing top-up read path.
Retain only pages that passed trailing-pad and per-request slot-pad validation;
never retain on short/error/bad-pad reads. Clear all retained state at gather
entry/exit; no cross-step lifetime. Bound by a named fixed page constant,
charge `capacity * BLOCK_BYTES` + tags in peak bytes.

## 5. Edge/failure fixtures

Existing MC13 suite plus targeted additions: stale-slot reuse with qd/staging
pressure, duplicate rows within and across chunks, colliding blocks in
different chunks, capacity overflow/eviction fallback, cancel before/first/
middle/last publish and from callback, short read/error/bad pad at first and
later offsets, timeout, bad layout before/after absorbed reads, poisoned
reader with/without reads, null reader, Tier-0, Tier-1 (including eviction and
small capacity), row and flat sinks, odd/single/partial chunks, qd variants.

## 6. Measurement plan (L3 dev CPU; L2 model where named)

Rebuild orig, MC13 and D216 under strict
`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`
with `flock -x .../limits/5 taskset -c 5`, synthetic io_uring only.
Charge per arm/fixture: peak RSS, reader vector + retained bytes, submitted
blocks/bytes, first submit, chunk-0 publishable virtual time, total host work,
wall time, total virtual makespan. Retain cold512/cold8192, bound512/bound8192,
dup512/dup8192, at >=7 interleaved pairs, every rep printed including cold
rep 0. Keep a negative mutant (broken retention/eviction) that the suite must
catch.

## 7. Deliverable to coordinator C

`REPORT.md`, smallest source delta against MC13, runnable build/replay command,
input/output hashes, all statuses, expected vs observed, negative controls,
cost/uncertainty, gaps, integration note and named next test.
