# F07 review report: cycle/r4 delivery_bounds.py and test_audit.py

Reviewer lane F07, CPU 7, synthetic cases only. No archive, private data, external
directory, symlink, network, hardware or approval was used. The real CLI lookup was
not run. Inputs were copied to work/f07/src and verified by sha256; the inputs were
not modified.

## Verdict

The window-count arithmetic is correct, and the R3 defects (float rounding, bool/int,
duplicate trace identity) are genuinely fixed: the authors' own 29 tests pass and a
20000-case randomized property check found no unsoundness when the documented
assumptions hold.

But the count bound rests on three input assumptions the file cannot verify, and its
only internal cross-check is about 100 times too coarse to detect their violation.
Three synthetic cases each produce a **false floor finding**: the audit reports
all_below_floor for streams that can meet the 400-token floor. The first needs no
rounding violation at all. The finding survives the full inspect_archive pipeline,
not just overlap().

Treat any all_below_floor / any_below_floor result as unusable until the client's
event and rounding definitions are confirmed from the harness source.

## Soundness conditions

reported lower = min_i(first_lo_i + span_i) - max_i(first_hi_i)
true lower     = min_i(F_i + S_i) - max_i(F_j)

The reported value is a valid lower bound exactly when, for every stream:
(a) first_lo_i <= F_i, (b) span_i <= S_i, (c) first_hi_i >= F_i,
where F_i is the true first content event and S_i the true scored span.
Every counterexample below violates exactly one of these.

## Counterexamples

### CE1 (most important): the first SSE event is not a content token
Stream B emits a header at t=0 and its first content token 5 s later. The client
times TTFT, decode_s and the rate from the header, which is exactly what a client
that measures "first SSE" does. No rounding assumption is violated.
- True common active interval: 15.01 s, 1 disjoint window. 550 tokens can meet 400.
- Audit: windows=2, worst_count_upper=[275, 275], all_below_floor=True.
- The same result comes out of inspect_archive on a full synthetic archive.

The code claims content-event overlap ("Bound content-event overlap", scope string
"Client text/reasoning event overlap") but can only observe SSE-event overlap. Its
own field name first_sse_rel_ms, required equal to ttft_ms, is evidence that the
client's TTFT is SSE-based. Nothing in the file establishes that the first chunk
carried a token. The audit even counts the signature of this condition
(sse_chunks != completion_tokens, here 4 vs 550) and then proceeds anyway.
The tail is hedged ("Its last event may be earlier ... if the helper truncated");
the head is not hedged at all.

### CE2: duration_s rounding precision is undocumented
The +/-5 ms tolerance implies duration_s is rounded to 0.01 s. No comment says so;
the comment documents only TTFT, elapsed and decode. If the client rounds duration_s
to 0.1 s, span_i can exceed S_i by up to 45 ms.
- True common interval 19.99 s (1 window); audit reports 2 windows and
  all_below_floor=True for two 550-token streams.

### CE3: coarser TTFT and decode rounding in the same direction
TTFT stored to whole ms and decode_s to 0.001 s, both undershooting the true first
event. The audit's interval becomes [F-405us, F-400us], which excludes F.
- True common interval 19.9997 s (1 window); audit reports common_min_ns exactly
  20000000000, i.e. exactly 2 windows, and all_below_floor=True. The whole error is
  300 us.

## The rate guard cannot detect any of this

The rate check looks like a cross-validation of the first-event interval. It is not.
The reported rate is rounded to 2 decimals, so on a 25 s stream it resolves about
5.7 ms of duration, not the 55 us the tolerances claim. A row whose true first event
sits 395 us outside the computed interval passes with identical rate bounds
(21.96 on both sides). The only endpoint check that is genuinely load-bearing is
abs(end - start - total_ms) <= 5000 ns, because it compares two independently
stored values.

## Limits

1. cold_arrival can never produce a count bound. The unscored row has span 0, so
   min(ends_lo) collapses onto its own first event and lower <= 0 always. Two fully
   overlapping 100 s streams report windows=0. That is conservative, but it must not
   be read as evidence about cold arrival in either direction.
2. A mixed case with any non-eligible row also always yields windows=0.
3. graph_flag_changed is asserted from absent evidence. With master.log lines that
   carry no hip_graphs token, both arms report hip_graphs=None and the pair still
   emits graph_flag_changed=False. Unknown is reported as "unchanged".
4. Anti-duplication is exact-match only. One added ts_ms field per trace record plus
   shifted client times defeats seen_traces, used_rows, used_ids and seen_clients at
   once. The copy is then compared against its original as an independent arm with
   first_differences=[None, None] and no exclusions. This matters for any L6
   independence claim.
5. Blocking risks that turn the whole archive into "No verdict" rather than a partial
   result: globally unique request_id across all trace files; the sampling dict must
   equal a fixed 4-key dict exactly, so one extra logged field such as max_tokens
   aborts; every master.log line containing "Staging binaries" must fullmatch one
   regex; one non-nested steady cohort pair aborts the entire archive including
   unrelated well-formed arms.
6. Per-pair lists carry no session key. first_differences, changed_length and the
   rest follow the smaller case's stream_results order, not prompt order, and no
   prompt id or index is emitted. An entry cannot be mapped back to a session.
7. unpaired_smaller is structurally always 0, because require(left.keys() <=
   right.keys()) guarantees len(pairs) == len(left). It looks like a measurement
   and cannot vary.
8. matched counts key-multiset matches, not verified request identity. The scope
   string hedges this, but the field name invites over-reading.
9. Mode and model labels are published as sha256 of short strings. That is not
   anonymisation; the labels are trivially recoverable by dictionary.
10. Uncaught exception classes in the CLI entry point: RecursionError and
    MemoryError are not in the except tuple, so a pathological document produces a
    traceback instead of "No verdict".
11. Scope gaps: the audit covers only the 400-token count. It does not test the
    40 tok/s floor, the 100 tok/s solo target, ITL p99, TTFT, or the 409,600-token
    input requirement. any_below_floor must not be read as covering those.

## What holds

- R3 fixes verified: natural() rejects bool and float; time_ns rejects bool;
  eligible_10s is type-checked as bool; token ids reject bool and non-integers;
  sampling temperature/top_p/top_k are type-checked so the dict equality cannot be
  satisfied by False/True; request_id, trace-record, trace-file and client-file
  identity are all deduplicated.
- No float enters the window count: lower, span and windows are integer nanoseconds.
- Under the documented roundings with ttft equal to the first content event,
  20000 randomized cases gave 0 cases with common_min_ns above truth, 0 with windows
  above truth, 0 floor findings not forced by the truth, and 0 rejections by the
  audit. The arithmetic is not the problem.
- The tail hedge and the duration <= end - first_lo + 5 ms check together prevent a
  span anchored at request start from inflating the bound when TTFT is large.

## Not checked

The real archive, the client harness that produced these fields, and the trace
schema in production. The three rounding assumptions cannot be verified from the two
files under review, and I did not look outside them.

## Reproduction

    cd work/f07
    export TMPDIR=$PWD/tmp
    taskset -c 7 python3 f07_blind.py        # 11 findings
    taskset -c 7 python3 f07_property.py     # 20000-case soundness property
    taskset -c 7 python3 f07_archive_ce.py   # CE1 through inspect_archive
    cd src && taskset -c 7 python3 -m unittest -v test_audit   # authors' 29 tests, OK

Inputs, unmodified:
b7cf49a8257b441dc4894eaa8fe9902f75907b5d5a86ad982d172e07b59b8c45  delivery_bounds.py
c07d405ef27433287307b1fc5ad5e71814026359d2efc4be98b07dac74fa51bb  test_audit.py