# B06 | D67 decode history: abandoned preparation plus intervening successful step

Preliminary implementation for Department B, CPU 2. No approval, no deployment, no
[Local workflow details omitted.]
work/b06/ in this worktree.

## Result

One cumulative patch against the **unmodified** Wave 8 control plane: D67's three
ffi.rs hunks byte-identical, plus a four-line correction in scheduler.rs. It closes
the A76 blocking finding. The same harness, the same tests and the same read-only
inputs give red on stock Wave 8, red on D67, green on D67+B06, and zero mismatches
over an exhaustive 8^5 trace enumeration.

## The defect

DecodeWindow::begin_step stored the *prepared* id and cleared on a gap relative to
it. A preparation that is later abandoned still stored the id, and only successful
engine calls consume ids, so a standalone or purge cancel could consume that same id
without the decoder. The next preparation then saw the stored id exactly one behind,
the gap test passed, and pre-gap history survived although the decoder had missed a
successful step. D67 made this reachable for ordinary mixed batches and kept it
across repeated preparations.

## The correction

scheduler.rs only. The authoritative id is now the last **successful nonterminal
participation**, and it advances nowhere else:

    pub(crate) struct DecodeWindow { step: u64, last_ok: u64, times: VecDeque<Instant> }

    begin_step:  if self.last_ok.checked_add(1) != Some(step) { self.times.clear(); }
                 self.step = step;                    // unchanged
    record:      ... existing ring work ...
                 self.last_ok = self.step;

A preparation therefore never advances the authority, so an abandoned preparation
cannot mask a later successful step, and preparing one id twice stays idempotent
because last_ok did not move. Clearing still happens inside begin_step, which runs
before the grant, so the grant always reads post-gap history. No ffi.rs change
beyond D67, no public ABI change (DecodeWindow is pub(crate)), no safety or timeout
change, no change to FLOOR, WINDOW or MIXED_GAP.

Net source delta beyond D67: one field, one comparison, one assignment, three
comment lines. DecodeWindow is only ever built with DecodeWindow::default()
(ffi.rs:3752, ffi.rs:6329, and the scheduler.rs tests), so the new field breaks no
construction site. Cost: 8 bytes per active sequence, at most 2 KiB at
HM_STEP_MAX_SLOTS = 256.

## Evidence

Command, from this directory:

    taskset -c 2 python3 -B run.py

Inputs are pinned by inputs.sha256 and verified before anything runs; they match the
A76 digests exactly. patch -p1 -F0 (zero fuzz) is used for every variant. Toolchain:
rustc 1.100.0, Python 3.15.2, serial --test-threads=1, no Cargo.

| Variant | Exit | Passed | Failed | Exhaustive mismatching traces |
|---|---:|---:|---:|---:|
| stock (unmodified Wave 8) | 101 | 9 | 4 | 26339 |
| d67 (stock + D67) | 101 | 10 | 3 | 1260 |
| b06 (stock + this patch) | 0 | 13 | 0 | 0 |

The two red counts reproduce the independent A76 figures (Wave 8 26339, D67 1260)
exactly, which is an outside check on the harness rather than on the fix.

Failing tests, and what each one proves:

* b06_abandoned_preparation_plus_intervening_step is the reproducer. On D67 it fails
  at kind=A cancel=true with left 1, right 0: an abandoned adaptive staging followed
  by a standalone cancel leaves one phantom sample, and the grant returns None
  instead of Some((0, 51)). On stock it fails earlier, at kind=A cancel=false with
  left 0, right 1, because stock is not idempotent across a repeated preparation. On
  B06 all four cells hold: without an intervening step the history survives, with one
  it is gone, for both adaptive and ordinary mixed.
* b06_exhaustive_ledger runs 32768 length-five traces over pure, ordinary mixed,
  adaptive mixed, interruption, yield, abandoned adaptive staging, abandoned ordinary
  staging and a successful non-participating step, compared against a ledger written
  from the contract rather than from the implementation. D67 mismatches on 1260
  traces, all of them at preparation, and 1000 of them still wrong after the commit.
  B06 mismatches on none.
* b06_repeated_preparation_and_intervening_ids: on D67 one intervening successful
  step still returns Some((0, 512)) against a full ring instead of Some((0, 51)); on
  stock a repeated abandoned preparation wrongly erases.
* b06_every_path_records_participation is red on stock only; it guards the D67 fixes
  that this patch must preserve.

Preserved unchanged in all three variants: the five original scheduler.rs tests.
Also green on B06: terminal handling for zero, sink rejection, length, stop and
position overflow on all four paths; the 400-entry ring length and eviction order;
the yield path preparing one id twice; and an isolated -Dwarnings build of the
patched DecodeWindow and MixedBudget region with every item exercised
(evidence/b06-lint.log).

## Harness fidelity and limits

Real excerpts, taken by anchor rather than by line number so the patch may shift
lines: DecodeWindow, MixedBudget, adaptive_chunk, apply_track, batch_token_callback,
BatchSinkCtx, SeqTrack, HmTokenEvent, TokenSink, EmaState and the original
scheduler.rs tests. Which preparations and recordings exist is derived from the
source under test and printed by b06_source_evidence, so the worker model tracks the
variant instead of hard-coding it.

Substituted: a deterministic record clock, a bounded synthetic sink, minimal
sequence and result types, flush without speculator work, and path selection, step
outcomes, slot order and id advancement. The worker loop, cancel and staging
execution and timing attribution were traced in source, not executed. This is a
bounded host model, not an integrated engine run, and no admission feasibility, EMA
evolution or real engine call is modelled. Piggybacked cancels are not modelled
separately: they ride inside the decoder's own call_engine_step and so consume no
extra id.

## Not claimed

No speed, TTFT, prefill, decode, p99, slowest-stream, parity, memory-residency or
hardware result. No tok/s number was produced or is implied. The grant values in the
tests are fixed-budget fixtures, not predictions. Frequency of the abandoned
preparation on a live engine is unknown.

## Performance contract

| Item | Value |
|---|---|
| Speed measured | none; not authorized and not possible on this lane |
| Benchmark gate | not run; there is no build to gate |
| Hot-path additions | none; one u64 store in record and one comparison in begin_step, both per step |
| Syncs, copies, allocations, locks, logging | none added |
| Fast paths disabled or routed around | none |
| Shape regressions | none; the ring length and eviction tests are unchanged and green |

## Dissent and dependencies

The contract implemented is the one A76 requested: clear on a gap relative to the
last successful participation. If product intent were continuous lifetime history
across standalone cancels, this patch would be wrong, but that reading is not
available today because ordinary standalone cancels already erase history through the
id gap. Either interpretation requires identical treatment with and without a failed
preparation, which this patch gives.

Independent of B05: this change only decides *when* history is cleared, not what the
scheduling policy does with it. It touches no policy, no timeout and no safety gate.
Independent review, including independent reviewer, is still required; nothing here is self-approved.

## Artifacts

| File | SHA-256 |
|---|---|
| b06_decode_window.patch | 9956533864d4b600d9dfd987fdce973886d44a097cfbd2b50b0daf3e943dcc67 |
| proof.rs | c2a5183604904bd3143d965ba8c8fdf6acf5c01fe28809d942ad5a1ca0c302a2 |
| run.py | f1dc15ca7a11db72228cdf047a6fe5cb0ce1ed85cc029a53ce53b78cc06cca2e |
| inputs.sha256 | 0ee6b446cca8e94b074c1a59ae91c8d9cd63ee1e839f327efb7154d0cc2413e7 |
| PLAN.md | eca69e5c53be6654891c6d824c4f789813831e8463c91607b3bda401449b91bb |
| evidence/summary.txt | 69ea86e9b19ceca170a341c864d32f51c07f9a31361236caf59bfe1c7a6ce000 |
| evidence/stock.log | 05bab6523735e56b3bbea364948a916f7a2d587ec627084611cc15fc71d6821f |
| evidence/d67.log | 6f4c6201b0e1d5a1e047f0df39d3a1f71dad06e8cf0086770d1beb55bc0e3228 |
| evidence/b06.log | 6632287e6f61549880276f627d8e05295b207819d0f61b4f7d1e8b7a007b225a |
| evidence/b06-lint.log | 1d24708cfde4a242149671c972faab7445e68a6af8037a2bd131e1b6180ba392 |

Pinned read-only inputs: d67_decode_window.patch
b99c9d01f757203293c43d231199aafe08197d9db553bc6e51d719183a5bbd36,
ffi.rs f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b,
scheduler.rs 7f115609e94dd11e87c0b2a1aec3838d22efe4dac5cfae27856ee18e78baf0e9.
All disposable build trees were removed; the driver asserts it left no scratch behind.
