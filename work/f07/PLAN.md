# F07 plan (independent review of cycle/r4)

Deviation, stated plainly: this plan was written after the two input files were read
and after the first counterexample was constructed, not before. The brief asks for it
before substantial work; the ordering was not followed.

## Lane
Read-only reviewer for cycle/r4/delivery_bounds.py and cycle/r4/test_audit.py.
Synthetic cases only. No archive, no private data, no external directory, no symlink,
no CLI entry point, no network, no hardware, no approval.

## Current path and cost
The audit turns archived client rows into a per-client upper bound on the minimum
tokens per disjoint 10 s window inside a common active interval. It is a refutation
instrument only: it can show a 400-token rolling floor was missed, it cannot certify
one was met.

## Work to remove
Nothing in the inputs. Inputs are copied to work/f07/src and verified by sha256;
all work happens on the copies.

## Assumptions under test
1. ttft_ms is the time of the first content event, not the first SSE event.
2. ttft_ms and total_ms are rounded to 0.01 ms; decode_s to 0.0001 s.
3. duration_s is rounded to 0.01 s (implied by the +/-5 ms tolerance, never stated).
4. The eligible rolling span is anchored at the first event and ends at an observed event.

## Conditional opportunity
If all four hold, the window-count math is sound and the audit is a cheap, exact
refutation tool. If any fails, the reported lower bound can exceed the truth and
produce a floor finding that is not real.

## Minimal disproof
Construct a two-stream case whose true common active interval is just under a
multiple of 10 s while the audit's computed interval is just over it, and show the
audit emits all_below_floor for streams that can meet the floor.

## Exactness
Integer nanoseconds throughout; no float enters the window count. Verified by a
20000-case randomized property check.

## Independent validation
f07_blind.py, f07_property.py, f07_archive_ce.py, plus a regression run of the
authors' own 29 tests. CPU 7, one job, TMPDIR closed inside work/f07/tmp.

## Future isolated hardware protocol
None. This lane is a static and synthetic review.

## Retention and fallback experiment
Keep the three counterexamples as fixtures. If the coordinator cannot confirm the
client's rounding precision, the count bound must be reported as unusable rather
than as evidence.