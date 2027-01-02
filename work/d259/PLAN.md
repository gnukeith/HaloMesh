# D259 PLAN: integrate D217 up-front layout validation with D216 one-read reader

Assignment C D259, owner `work/d259` only, lock 1, core 1. Private development
study. Inputs read-only: Q=`review/cycle/compare-v1`; Q/d216, Q/d216-ready,
Q/d217, Q/mc13; V=`review/reference-v8/kernels` (`transport/src`).
No network, agents, approvals, real I/O, hardware, tracked edits, or commits.
Only synthetic in-memory io_uring boundary. Artifacts stay under `work/d259`.

## 1. Decision this study settles

Does combining D216's bounded one-read retention reader with D217's up-front
row-bound validation produce one source that:

1. passes all 69 D216 cases at qd 1/64/128 against original V and D216,
   catches both D216 stale-retention negative controls,
   and survives failure on first/last submit plus retry;
2. returns `HM_TRANSPORT_E_BAD_LAYOUT` for an invalid late row with zero reads
   submitted, zero callbacks, zero publication and zero downstream buffer/state
   damage, leaving the reader reusable for the next valid request;
3. restores original V's read set for `dup8192`, including fault injection;
4. counts and reports early publication cost, host overhead, owned buffers and
   every leftover reread across all fixture types on synthetic I/O; and
5. is compared on equal flags against original V, D216 alone, and up-front-only.

## 2. Hypothesis and competitors

- H0 control: V original whole-step gather (`orig`).
- H1: D216 alone (`d216`, bounded retained pages + bounded row representatives).
- H2: MC13 streaming + D217 up-front bounds pass (`upfront`).
- H3 candidate: D216 source + D217 up-front bounds pass at the same pre-read
  point (`combined`).

Hypothesis: the up-front scan is additive and independent of retention, so H3
matches H1's read set/bytes/landing/Tier-1 state on valid calls, matches H2's
zero-submit/zero-callback invalid-layout behavior, and adds only the measured
bounds-scan cost before first submit.

## 3. Falsifiers (any one rejects H3)

- F1. Any strict-suite difference vs original V or D216 on any of the 69 cases
  at qd 1/64/128, or either D216 stale-control mutant is not caught.
- F2. Invalid late layout produces any submit, callback, publication, scattered
  row, changed sink, failed reader, or a failing next valid call.
- F3. First or last submit failure/retry differs from original V in a way that
  leaves a stale slot/reader or fails a next valid request.
- F4. `dup8192` success or fault read set/count differs from original V.
- F5. Any adversarial case invokes a callback on an invalid layout, partially
  publishes, fails a next valid request that original V serves, or submits an
  extra read where original V does not.
- F6. Owned buffers are unbounded or exceed the stated D216 caps, or leftover
  rereads/early-publication/host cost regress without being reported.
- F7. Strict C++20 build fails or a negative control is not detected.

## 4. Exactness and measurement plan

- Build all arms with `clang++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror
  -fno-fast-math -ffp-contract=off` (strict, no suppressions), one core 1 under
  exclusive lock 1, `ulimit -c 0 -f 16384`, `TMPDIR=work/d259`.
- D216 69-case suite (original harness, extended only with a real-time chunk-0
  publish timestamp) at qd 1/64/128 for orig/upfront/d216/combined; compare
  combined vs orig and vs d216; regenerate both stale mutants from combined and
  prove the suite catches them.
- D217 adversarial matrix/minimal/reentry on orig/upfront/d216/combined with the
  D217 fake boundary, extended for HM_HAS_RETAIN accounting, explicit failure
  on first and last submit call plus retry, `dup8192` fault/retry cases, and
  invalid-late-layout zero-damage checks.
- Measure 7+ interleaved rounds (cold rep 0 kept) at latency 0 and 100000 ns for
  cold/bound/dup 512 and 8192: first submit, chunk-0 publish, host, wall,
  submitted reads/bytes, distinct blocks, leftover rereads, owned buffer
  capacities/used, peak RSS. Separate L3 host timing from L2 device-model
  virtual time.
- Deliver combined source, zero-offset unified delta against V (verified by
  applying to a copy of V with `patch -p1` and byte comparison), run scripts,
  raw outputs, checksums and REPORT.md to coordinator C only.
