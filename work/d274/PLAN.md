# D274 PLAN — retain first publication while evicting repeated Engram reads

Assignment C D274, owner `work/d274` only, lock 6/core 6. Private development study.
Q = `review/cycle/compare-v1`; V = `review/reference-v8/kernels`.
Inputs read-only: Q/d216-ready (orig, mc13, d216, harness/build/compare scripts),
Q/d217 (upfront source and failure matrix), Q/mc13 inputs, V/transport/src/engram_io.cpp,
[Local workflow details omitted.]
no tracked edits, no commits.

## 1. Decision this study settles

D216 removed duplicate-8192 top-up rereads (MC13 2,531 -> 547) at the cost of:
- residual boundary/cold reads (bound8192 4,357 vs original 4,096; cold8192 65,272 vs 65,266),
- slower first chunk publication (page copies and row-table recording before chunk 0),
- a 4 MiB page pool + 256 KiB row table footprint,
- no ahead-of-use layout validation (late bad row still publishes earlier chunks).

Can a structurally independent, bounded scheme keep first publication and early
first submit while removing repeated reads, adding ahead-of-use validation with
zero callbacks on a malformed suffix, preserving submit order, landing bytes,
callbacks, statuses, cleanup and exactness?

Candidate direction H2: **compact retirement index**:
- retire completed blocks in a bounded per-request/block index that services a
  later chunk reference directly from still-valid sink payload or retired staging
  without copying whole pages before publication;
- no duplicate occurrence expansion: one compact record per request/block group,
  no per-occurrence hash insertion;
- ahead-of-use validation of the full request layout before any submit/callback
  (zero reads/callbacks on malformed suffix), measured as its own cost.
The exact candidate structure is selected only after reproducing D216 controls
and measuring reuse distance/capacity on exact fixtures.

Controls required:
- `orig`: unchanged V gather (whole-step prepare).
- `mc13`: streaming baseline (no retention, no upfront).
- `upfront`: d217 up-front validation on MC13.
- `d216`: d216-ready retention (no upfront).
- `d274`: candidate (with ahead-of-use validation).

## 2. Falsifiers (any one rejects the candidate)

F1 Exactness: any difference from orig/MC13 on success paths in status, final
   `ready_rows`, published callback sequence, cancel flag, landing digest/per-chunk
   digests, oracle payload check, Tier-1 state digest, distinct submitted block set
   or first-occurrence submit order.
F2 Malformed suffix: any invalid row after chunk 0 submits a read, scatters rows,
   invokes a callback, leaves partial publication, or poisons a reusable reader.
F3 Ordering/cleanup: first-occurrence read order changes, reader state after
   success/failure/cancel/retry differs, or an in-flight/retired slot is left stale.
F4 Cost displacement: first consumed chunk, first submit, setup, total host clock or
   footprint regresses without compensating read reduction; bounded RSS/scratch.
F5 Read accounting: extra repeated reads exceed D216 or bytes differ unexpectedly;
   capacity-boundary duplicates must be measured and accounted.
F6 Failure/retry: first submit failure, last submit failure, short/error/bad-pad/bad-slot,
   cancellation and retry on the same reader must match documented base/upfront behavior.
F7 Negative control: a deliberately broken candidate (wrong payload/index) must be
   caught by the oracle/suite.

## 3. Measurements (L3 dev CPU; synthetic io_uring boundary only)

Strict `clang++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off`; all compiles/computes under
`flock -x .../limits/6 taskset -c 6`; `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d274`.

Per arm/fixture charge: setup time, first submit, first consumed chunk (real host
time at callback + modeled virtual clock), total host clock, wall, footprint
(reader vectors + retained/map bytes + RSS), submitted blocks/bytes, distinct
blocks, submit order hash, callback order, oracle/scatter, capacity-boundary
duplicates, first/last submit failure and retry. Fixtures same as Q/d216:
cold512/cold8192, bound512/bound8192, dup512/dup8192, dupx8192, allsame512,
collide512/collide8192, evict8192, onechunk256, odd300, tiny1, plus ordered early
publication/capacity-boundary and malformed-suffix cases. At least 7 interleaved
pairs (unchanged vs upfront vs D216 vs candidate) with rep 0 cold retained.

## 4. Exactness and edge plan

Keep existing mc13/d216 51/69-case assertions (status, ready sequence, sink/tier1,
oracle, distinct/offfirst). Add:
- ordered early publication: chunk callbacks in strict order with each chunk
  byte-correct at callback time (snapshot digest at callback);
- duplicates spanning capacity boundary (reuse after index full/evicted);
- malformed suffix at chunk 1 first/last row and chunk 1 middle after pub0 would
  have fired: zero callbacks, zero reads, zero scatter, clean retry;
- first and last submit_sqes failure (EIO/EINTR/partial) and next-call retry;
- cancel at each publish, short/error/bad trailing pad/bad slot pad, timeout.
Negative mutant on candidate must fail oracle/compare.

## 5. Deliverables

`PLAN.md`, `REPORT.md`, minimal `d274.patch` against MC13-patched V tree (also
state relation to D216/upfront), harness source and build/run/compare/measure
scripts, raw logs and hashes in `manifest.sha256`, exact reproduction command,
evidence levels, gaps, named next test for coordinator C. D259 owns combining
existing patches; this study returns a standalone minimal alternative.
