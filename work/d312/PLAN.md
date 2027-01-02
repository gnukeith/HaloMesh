# D312 PLAN — exact future-use predicate + selective copy at completion

Owner `work/d312` only, lock 4 / core 4. Q = `review/cycle/compare-v1`.
Private development study; no real device/storage/io_uring, no network, no
[Local workflow details omitted.]

## 1. Decision this study settles

Does adding the smallest exact per-block future-use predicate to the existing
full-row validation scan, and copying a completed page into the bounded owned
pool only when that block still needs page bytes in a later chunk, produce one
source that:

1. keeps d274's zero-copy/streaming first-chunk path for cold/sparse/far/alias
   workloads (no speculative copy of singleton blocks);
2. removes d274's top-up rereads on dense duplicate/capcross/evict workloads
   by retaining exactly the future-used pages at completion (never after slot
   recycle);
3. matches both actual D302 source versions (`combined` = d259, `d274`) on all
   strict correctness/order/cleanup/fault/retry/corrupt-offset checks; and
4. improves the critical path (first callback) and whole call without a total
   regression versus `combined` and `d274`, or is rejected and reported.

Inputs read-only: Q/d302/{src,harness,PLAN,REPORT}, Q/d259, Q/d274, Q/d217,
Q/d216-ready, V=`review/reference-v8/kernels` (transport/src). Input manifests
verified at start.

## 2. Arms and hypothesis

- `orig` = unchanged V.
- `upfront` = D217 MC13 + up-front validation.
- `combined` = actual D302/d259 source (D216 retention + D217 upfront).
- `d274` = actual D302/d274 source (retirement index + upfront).
- `futuse` = candidate on the d274 base: exact future-use predicate built in
  the existing validation scan, selective page copy at CQE completion before
  publish/recycle, no new runtime knob, no post-recycle read.
- Negative controls: corrupt `sqe->off` mutants of combined, d274 and futuse;
  plus stale-page/row mutants if needed.

Hypothesis H: exact future-use retention keeps d274's first-chunk cost on
cold/sparse/far/hitmix (no copy) while matching combined's exact distinct-block
read set on dup/evict/capcross, beating both on at least one critical metric
with no strict diff and no whole-call regression.

Rival R: any selective copy still pays the full early page copy before the
first callback on dense reuse (dup/capcross), so first-chunk regresses versus
d274; if whole-call gain does not compensate or cold predicate cost regresses
first-chunk, reject.

## 3. Falsifiers (any one rejects the candidate)

- F1 strict parity: any strict status/ready/pub_seq/callback/oracle/sink/tier1/
  distinct/offfirst/submit-order/reader-state/cancel/next-retry diff versus
  combined and d274 on the D302 92-case suite at qd 1/64/128 and the 163-call
  fault matrix; any oracle_bad or cb_bad.
- F2 malformed suffix/corrupt offset: any submit, callback, scatter, partial
  publication, stale slot, or failed next valid call on bad layout; corrupt
  offset mutant must still be caught.
- F3 post-recycle safety: any page copy or scatter from a staging slot after it
  was recycled (stale-page mutant / suite / faults must catch; no slot reused
  while its page is pending copy).
- F4 lossless reads: dup8192 must be <= d274's 1067 reads (target 547) and
  never worse than combined on dense cases; cold/bound/far/hitmix reads not
  worse than d274; extra bytes must equal 4096*subs.
- F5 cost: report alloc count/bytes, page/vec bytes, time before first callback
  (first_submit, first_consumed, chunk0_vnow, early copy bytes/entries) and
  whole call (host/wall/vnow) separately for both latency models and qd
  1/64/128; reject if total call or critical path regresses without
  compensating read reduction.
- F6 build/limits: strict C++20 flags, no warnings/suppressions, bounded RSS
  (<650 MiB) and scratch, one core/lock, bounded fixtures.

## 4. Measurement plan

Reuse D302 harness/faults_harness in `work/d312` with paths/lock retargeted to
`work/d312` and `limits/4` core 4. Add candidate accounting fields only where
the existing harness needs them (new reader vectors counted honestly).
Bounded paired runs: qd 1/64/128 suite/faults; measure mode at L=0 and L=100000
for cold512/8192, bound512/8192, dup512/8192, dupx, collide, evict, capcross,
faralias, allsame, early512_c64, hitmix, with interleaved rounds (rep0 cold
kept), plus scan mode. Record raw logs and checksums.

## 5. Deliverables

PLAN.md (unedited), REPORT.md, candidate source + minimal diff, build/run
scripts, raw logs, input/output hashes, exact repro commands, negative and
edge controls, gaps, and named next test for coordinator C. Return tested
[Local workflow details omitted.]
