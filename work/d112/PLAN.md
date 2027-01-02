# D112 PLAN — exact v1-compatible split-summary framing

## Scope / ownership
- Owned writable path: `work/d112/` only. One job, CPU 6, bounded RAM/files.
- Read-only inputs: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/{f14,f13,d90,f12-repro}`, `reference-v8`.
[Local workflow details omitted.]

## Current full path and cost
- `spec_telemetry.hpp` writes an inline aggregate when the full frame is `<= kInlineAggregateBytes` (12288).
- Otherwise it writes a split aggregate: a summary frame bounded by `kMaxSplitSummaryBytes` (4096), then ordered detail frames (`kind` in v1: `by_S`, `slot`, `generation`), then `aggregate_end`.
- F12 added delivery/callback fields. F13 added compact split-summary aliases (`delivery` keys `a/r/s/u/n/i/ok`, `cb`, `phase_scope="batch_nonadd;no_cb"`) when full names exceed 4096, and omitted zero-valued slot/generation additions. F13 does not re-check the compact summary size: `long_mixed` 2048/8192 emit 4150/4210-byte summaries, violating the 4096 framing contract.
- F14 bounds byte size by adding a fifth detail kind `kind:"bucket"` for the 5 bucket groups. The unchanged original validator (`d90/validate_frames.py`) accepts only `by_S`, `slot`, `generation`; the 5 new frames fail with `bad detail kind 'bucket'`.
- Aggregate summary carries: base totals/timings/health/positions/censuses, optional `delivery` (full or compact), `by_S:{}`, `buckets:{5 groups}`, `slots:[]`, `generations:[]`.

## Work to remove / replace
- Start from F13: reverse `f14/delta_f14_vs_f13.patch` on `f14/spec_telemetry.hpp` at `work/d112/f13base/runtime/src/spec_telemetry.hpp`.
- Do not add a new detail kind; do not change the validator, tests, quotas, or the 4096 byte cap.
- Candidate work: lossless sizing/elimination of redundant summary bytes only where v1 explicitly supports it, plus an exact size check so any unrepresentable case fails explicitly and accountably.

## Assumptions / opportunity / counterargument
- Assumption: every v1 frame must be `<=4096` bytes, and every nonzero value must remain present/reconstructible in the v1 frame set; absent fields are only allowed where v1 documents absence (e.g. zero-valued census objects / zero-valued F12 slot additions).
- Opportunity: F13 compact summary is over cap by only ~54 bytes (2048) / ~114 bytes (8192). If schema-supported lossless reductions exist, ordinary long runs fit; otherwise detect overflow and fail closed.
- Counterargument: maybe no schema-supported reduction exists for the worst case; then the correct result is an explicit failure (`summary_missing++`, `summary_written:false`, drain not ok, no oversized frame), preserving all cases that do fit. Must prove the lower bound with a minimal counterexample/scale sweep.

## Minimal disproof / experiments
1. Verify F13 base reproduces 4150/4210-byte summaries on `long_mixed.cpp`.
2. Measure exact summary field cost and identify candidate v1-explicit optional/redundant bytes.
3. Test candidate lossless reductions against original validator, f13 adverse framing, d90 regression, and independent reconstruction of bucket values.
4. Construct worst-case counter-scale sweep (1..20 digits, saturated counters) to locate the exact fit/fail boundary and prove whether any v1 summary can fit.
5. Run the formerly failing large stream through `d90/validate_frames.py` and reconstruct all bucket/group values.

## Exactness
- Preserve u64 integer formatting (`%llu`/strtoull exact), `%.6f` doubles computed from ns with the same units (`ms`, `committed_per_ms`), all bucket names (`1`, `2`, `3-4`, `5-8`, `9+`), metadata, ledger accounting, detail indices/totals, and `summary_written` semantics.
- No rounding or field truncation; no silent omission of nonzero values.

## Validation / reporting
- Provide executable artifacts under `work/d112/` with negative controls, run on CPU 6 under bounded limits, record commands/checksums/results in `REPORT.md`.
- Independent paired review belongs to the coordinator; not self-approved, no merge/deploy.

## Future isolated hardware / retention / fallback
- Host-only CPU correctness task; no hardware or cluster protocol applies.
- Keep all work in owned scratch; no production integration here. Fallback on unrepresentable summary: explicit failure accounting, never an oversized or schema-breaking frame.
