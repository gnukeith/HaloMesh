# F13 implementation plan: compact truthful F12 telemetry fix

## Current full path and cost
- Baseline: `frontier-review/telemetry-kernels` runtime tests `test_step_profile`,
  `test_spec_telemetry`, `test_spec_telemetry_f10`.
- F12 patch adds delivery/timing fields to step frames, aggregate slots/generations,
  summaries and `aggregate_end`.
- Reproduced with the original `test_spec_telemetry.cpp` compiled from the read-only
  test path against the patched header: 5 failures at lines 170, 616, 617, 2000, 2004.
  Ordinary 7-slot concurrency aggregate grew past `kInlineAggregateBytes` (12288) and
  split gratuitously; the max realistic split summary grew from 3963 to 4176 bytes,
  over the existing 4096 bound.
- F12's own build harness copy hid this by compiling copied tests beside a base
  `spec_telemetry.hpp` in three cases; every build here uses explicit `-I` to the
  scratch patched header and `-MM` dependency checks.

## Work to remove / compact
- Remove unconditional zero-valued per-slot/generation additions:
  `partial_streams`, `partial_unreached`, and per-row `delivered_*` fields are omitted
  when zero (the existing census convention: absent means all-zero), emitted with full
  names whenever nonzero. Include `delivered_unattempted` alongside the other three
  callback outcomes so every callback distinction exists per row too.
- Keep step record delivery fields (`delivered_*`, including explicit zeros/nulls) and
  run-wide `delivery`/`callback_ms`/`phase_scope` full names unchanged on step frames,
  ordinary inline aggregates, details and `aggregate_end` (F12 harness exact substrings
  stay valid).
- For a split aggregate summary only, write the full F12 suffix first; if the summary
  would exceed the existing 4096-byte framing bound, rewrite it with compact documented
  aliases that preserve every value and the timing scope. No field is dropped; the
  terminal `aggregate_end` still carries the full names.

## Assumptions
- Old readers ignore additive fields and still see every pre-F12 field unchanged.
- Omission of zero-valued new optional fields means zero, matching the existing census
  contract; unknown delivery for failed/cancelled step records remains explicit `null`.
- The 4096 summary bound is an existing test/framing gate; it is not raised, and the
  12288 inline threshold is untouched.

## Conditional opportunity and counterargument
- Opportunity: keep all telemetry honest while restoring ordinary inline aggregates and
  max summary <=4096, with no hot-path allocations or timing changes.
- Counterargument: compact aliases in the rare oversized summary are a second schema;
  mitigate by keeping them documented, exact-value, only on the summary frame, and by
  keeping full names in `aggregate_end` and inline frames. If a reviewer rejects even
  that alias, fallback is to move split-summary delivery/timing to `aggregate_end` only;
  not chosen because summary-only overflow would lose fields silently.

## Minimal disproof
- A failing test must show either (a) ordinary concurrency aggregate splits, (b) split
  summary >4096, (c) a nonzero callback/partial field disappears, or (d) full names lost
  on step/inline/end. Existing failures are the initial disproof; new adverse-framing
  tests and `-MM` dependency checks guard regressions.

## Exactness
- No weight/numeric/inference path changes. JSON integers/floats use the same
  saturating counters and fixed formatting. No probability or timing math changes.

## Independent validation
- Build/run exact original `test_step_profile`, `test_spec_telemetry`,
  `test_spec_telemetry_f10`, D90 `review_regression.cpp` + `validate_frames.py`,
  F12 real TokenSink slice tests, negative controls and slow callback test, plus new
  adverse framing tests. One job, taskset CPU 8, bounded output, scratch under
  `work/f13/`.

## Future isolated hardware protocol (if ever deployed)
- Not authorized here. Any future target validation must run on dev build host only,
  keep telemetry disabled zero-overhead, verify no HIP/network/compute-node actions,
  compare exact frame JSON/ledger under controlled overflow, and use independent review.

## Retention and fallback experiment
- Retain the delta against F12 with sha256; fallback commit is F12 state. If compact
  summary alias fails review, revert summary-only compact branch and move split-summary
  new fields to the terminal frame only, re-run the same suite.
