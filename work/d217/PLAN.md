# d217 PLAN — failure matrix for streaming Engram gather against the real caller

Assignment D217 (coordinator C lane), core 6, lock 6. Development only.
Inputs: Q = `review/cycle/compare-v1`, `Q/mc13` patch/harness/orig,
`V = review/reference-v8/kernels` (`transport/src`, `runtime/src/forward.cpp`).
No real I/O, no network, no HIP/Rust/Cargo, no devices, no target, no commits,
no checkout source edits. All artifacts live in `work/d217`.

## 1. Decision this study settles

Can the streaming gather (`mc13_engram_streaming.patch`) be trusted to fail and
cancel safely against the real caller, or is there a smallest linked
counterexample in the syscall-boundary failure matrix? Two concrete questions
are delegated by coordinator C:

1. **Failure equivalence.** Across non-OK layout, read faults, interrupted
   submission, partial completion, late duplicates/top-ups, malformed slots,
   timeout/cancel, callback abort at every publish position, and reuse of the
   reader on the next call, does the streaming arm match the original arm in:
   return status, callback sequence, reads submitted/drained, partial
   publication, reader state (`failed`, ring heads/tails, slot map, vectors),
   and what the real caller can consume?
2. **Up-front validation option.** If a late bad layout lets the streaming arm
   issue reads/publish chunks before failing where the original fails with
   zero reads and zero callbacks, what is the measured first-submit cost of
   adding an up-front `row < row_limit()` pass to the streaming arm?

D216 owns top-up optimisation; this study does not change the top-up scheme.
It only tests how top-up reads interact with faults and failure paths.

## 2. Current full path and cost, read from source

- `V/transport/src/engram_io.cpp:1637-2034` is the original
  `gather_8col_progressive_impl`. It validates every row before any sort or
  submit, so a bad row anywhere returns `HM_TRANSPORT_E_BAD_LAYOUT` with zero
  SQEs and zero callbacks.
- `mc13` patches it (`mc13_gather.patch`, `mc13_reader.patch`) to prepare one
  chunk per loop iteration inside the submit/reap loop, with a cross-chunk
  block map, late-reference list, top-up read path, and a final merge for
  Tier-1. `prepare_chunk(c)` now validates `row < r->row_limit()` only for the
  chunk it is preparing, after earlier chunks may already have submitted reads
  and completed/scattered pages.
- The only real runtime caller is `V/runtime/src/forward.cpp:317-324`
  (`EngramPrefetch::start` worker). Its publish callback (`forward.cpp:300-316`)
  exposes intermediate chunks `n < total` via `ready[layer]`, withholds the
  last chunk until `gather` returns `HM_TRANSPORT_OK`, and `update_ready` sets
  `ready = -1` on any failure. `apply_engram` (`forward.cpp:407,457`) waits on
  `prefetch.wait(layer, end)`, which returns false on `ready < 0` before
  consuming `payloads`. `CpProgram::replay` waits on `wait_engram` signals;
  graph-capture path does not call the progressive gather.
- mc13's own suite already recorded `fault/badlayout` as `base subs=0` vs
  `cand subs=64` with `cand scattered=64`, contradicting its REPORT §7.1
  wording that the 64 reads are "drained without scattering". That is the
  starting point, not yet the full failure matrix.

## 3. Work to remove / avoid

- Do not re-run or modify mc13's measurement work or D216's top-up redesign.
- Do not use real files, `open`/`pread`/`io_uring` syscalls, sleeps for real
  storage, network, or target code. The harness replaces `syscall()` with a
  bounded in-memory fake `io_uring_enter` and includes the real
  `engram_io.cpp` under test.
- Do not remove any mc13 suite case or assertion. Keep the existing suite and
  add a failure-matrix mode plus an up-front-validation arm.

## 4. Assumptions stated before testing

A1. The fake `io_uring` boundary models SQEs/CQEs exactly enough to control
    submission return counts, completion order, short/error results, bad
    trailing/slot padding, malformed CQE user_data, and late duplicate CQEs.
A2. `forward.cpp` never dereferences `payloads` after `gather` returns non-OK;
    intermediate chunks already exposed by the publish callback can be
    consumed by the caller while the gather is still running. This is the
    caller contract to test, not to change.
A3. A reader is single-threaded and not reentrant: the callback runs on the
    gather thread. Reentrant use of the same reader from `on_chunk` is tested
    as a contract boundary, not assumed safe.
A4. Synthetic row content and faults are not a model payload or hardware
    claim. All results are L1/L2 host-protocol evidence only.
A5. `HM_TRANSPORT_E_BAD_LAYOUT` from `prepare_chunk` does not set
    `r->failed`; read/short/IO/timeout errors do. Reader reuse after any
    non-OK status must be measured, not assumed.

## 5. Conditional end-to-end opportunity and counterargument

The streaming change's benefit is earlier first submit (mc13 measured
7.01 ms -> 0.148 ms at 8192 rows). An up-front validation pass preserves the
early-submit win only if one contiguous 65,536-row bounds scan costs much less
than the removed whole-step sort. If the scan adds a material fraction of the
first-submit budget, the bounded alternative is to accept late BAD_LAYOUT with
a documented reader-state/failed rule and drain guarantee. Counterargument:
the up-front pass is redundant in the real engine because row ids come from
`engram_hash_row` + pure offset; if the failure matrix finds no caller-visible
difference beyond already-accepted non-OK behavior, the pass may not earn its
cost. The measurement decides the cost, not the assumption.

## 6. Minimal disproof (falsifier)

Any one of these kills the "failure-safe as-is" claim:

- F1. On any non-OK path, the streaming arm returns a different status from
  the original for the same fault/fixture, or leaves a submitted read
  undrained / a slot busy / a stale CQE that is misinterpreted by the next
  call on the same reader.
- F2. The streaming arm publishes a chunk before its rows are fully scattered
  and correct, or invokes callbacks in a sequence that can expose unready data
  to the real `forward.cpp` caller.
- F3. The streaming arm returns non-OK but leaves the reader reusable while
  the ring still contains in-flight or queued work from the failed call
  (slot-reuse counterexample), or reentrant use corrupts state without a clear
  contract rejection.
- F4. A malformed slot (CQE slot out of range/inactive, or nonzero slot pad)
  is accepted, misattributed, or changes behavior vs the original.
- F5. An injected read fault on a top-up read makes the streaming arm fail
  where the original succeeds, with no documented contract distinction.
- F6. The up-front validation option cannot preserve zero-read BAD_LAYOUT or
  costs an unacceptable first-submit fraction (measured, not guessed).

## 7. Exactness

Integer-only protocol test. Compare status, callback `ready_rows` sequence,
`ready_rows` final, published chunk bytes at each callback, total submissions,
submitted offsets/lengths, completions drained, pending reads after return,
reader `failed`, ring `sq_head/tail`, `cq_head/tail`, slot map, vector
contents/capacities, and next-call result. Use an absolute oracle for every
scattered slot (row identity + payload bytes), independent of the other arm.
Synthetic fault fixtures are deterministic and bounded.

## 8. Independent validation

- Build original and streaming arms from the same harness, same compiler
  flags (`-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
  -ffp-contract=off`), differing only in the included source.
- Keep mc13's existing `suite` mode as a regression control.
- Add negative controls: deliberate stale-slot/misattribution mutant or a
  known failing fault must be caught by the harness assertions (two-edit
  check on the checker).
- Re-run determinism check.

## 9. Future isolated hardware protocol (not run here)

Only after coordinator C accepts the protocol result: run the same matrix on
an authorized dev node with real io_uring against a bounded synthetic fixture
file on the dedicated NVMe, injecting `EINTR`/short reads via controlled
fault layers, and measure real completion drain and slot reuse. Not authorized
here.

## 10. Retention and fallback experiment

Retain the harness, per-case raw outputs for original/streaming/upfront,
comparison, timing reps, and checksums. Fallback if up-front validation is
rejected: a documented drain-on-error rule plus setting `r->failed` for any
post-submit BAD_LAYOUT/timeout path, measured against original. The harness
must be able to replay both the counterexample and the safe variant.
