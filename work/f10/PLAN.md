# F10 plan — delivery honesty in spec_telemetry (department F, correctness lane)

[Local workflow details omitted.]

## Current full path / cost
Telemetry is header-only and off the token path: `build_step` runs once per engine step, aggregate emit once per 128 steps, drain once at shutdown, sink start once at init. Engine call sites (engine.cpp:1302, 1572, 2131, 2181-2182) ignore every emit return value and fail fast on a rejected `start_output_fd`. So the defects below cost nothing in tok/s; they cost truth. No performance claim is made or needed here, and no hot-path (per-token/per-layer) code is touched.

## Work to remove (each independently reproduced on the F08 base)
1. `emit_aggregate_impl` returns `summary_ok` only. A split aggregate whose detail chunks dropped and/or whose terminator never reached the sink still reports success, and `drain_ok` in the final diagnostic inherits that claim.
2. `build_step` early-returns on an otherwise empty step (`record_count == 0 && status == 0 && !draft_work`) and throws `scratch.invalid` away, so refused `add_stream`/`note_cancel` capacity refusals and unmatched completions vanish from the census, the aggregate and the diagnostic, while the monotonic `invalid_streams` counter still says they happened.
3. `OutputSink::start` calls `stop()` and `clear_counters()` before `validate_output_fd`. A rejected restart closes the descriptor the sink owns, erases the delivered-record ledger, and drops `configured`/`exclusive_owner`, so health and the published diagnostic disagree.
4. The drain result is published by `emit_aggregate_impl` before `drain_written` is assigned, so the snapshot published by the drain itself can carry the previous drain verdict.

## Assumptions
- `invalid_streams` keeps meaning "refused streams" only (existing test pins `invalid_streams == 1` with one refused stream plus one orphan completion); unmatched completions stay in `InvalidCensus::unmatched_completions`.
- The terminator frame keeps reporting the split census as of just before its own delivery (F08 documented contract, existing test pins `end_written:0,end_missing:0` inside a delivered terminator).
- An empty step still emits no step line and adds nothing to `total` (existing `test_non_emitting_plain_decode`).

## Conditional end-to-end opportunity and counterargument
Opportunity: a consumer that reads `drain_ok`/`final_diagnostics` can trust "the whole aggregate arrived" or see exactly which part did not. Counterargument: the honest verdict is stricter, so callers that treated "summary arrived" as success now see false; the engine ignores these returns, so no control flow changes. Any consumer that needs the old looser meaning must read `split_census()`/`detail_dropped` explicitly.

## Minimal disproof
Red tests on the F08 base, before any edit: (a) drain under one-summary-packet headroom must return false and `drain_ok` false with `end_missing == 1`; (b) drain where details drop but the terminator lands must return false; (c) a refused `add_stream` plus an orphan `complete_stream` on an empty step must show up in `invalid_census()` and in the aggregate's `"invalid"` object; (d) a rejected restart on an active sink must leave the active descriptor open, the ledger intact and the rejected descriptor owned by the caller; (e) full delivery must still return true.

## Exactness
No weight, precision, sampling or arithmetic change. Only bookkeeping verdicts and census folding. Greedy/sampled semantics untouched.

## Independent validation
Existing F08 suite (`test_spec_telemetry`, 108440 checks) must stay green except where it pins the refuted claim; any such conflict is reported, not edited. D84 `hostile_test.cpp` is read-only input and its "current behavior" CHECKs are expected to fail after the fix; that conflict is reported, not edited. New F10 tests run red on F08 and green on F10.

## Future isolated hardware protocol
None required: no GPU, RDMA, NVMe or node involvement. Everything is process-local AF_UNIX socketpair + tmpfile.

## Retention and fallback experiment
Keep the patch minimal and behaviour-preserving where the contract is not refuted. Fallback experiment if the strict verdict proves too strict for a consumer: scope the completeness verdict to the terminal drain only, leaving periodic returns as "summary emitted" — not implemented here, recorded as an option in REPORT.md.
