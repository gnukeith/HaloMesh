# D84 PLAN — spec telemetry candidate (v8 + combined + f08)

Inputs (read-only): `../reference-v8/kernels` → copy in `src/`, `combined_delta_vs_v8.patch`, then `f08/f08_spec_telemetry.patch`.

Full path/cost: forward.cpp validates plan → note_cancel(kind3) → add_stream per emitting decode run → HostPhase Draft/Proposal/Verify/Rollback → complete_stream/complete_plain → engine run_step finalize_step_queued(+status) / maybe_emit_periodic_queued(128) → split aggregate summary/details/end → release_fabric workspace_free → emit_drain_queued(complete=drained) → stop_output final diag. Canary split threshold = 12,288 B; record cap 65,536 B; sink is nonblocking SOCK_SEQPACKET 2 attempts, EAGAIN drops frame without poisoning sink.

Work to remove: untruthful terminal/failed/cancel/refused accounting, self-unreported split terminator, post-final state churn.

Assumptions: summary fits when details/end can EAGAIN; alloc_gen/slot is heartbeat identity; kind3 never has rows; normal states are fallible.

Conditional opportunity: single dual-ledger (executed vs planned-unverified/invalid) + cum split census fits schema v1 additively; would remove old "silent zero" ambiguity without locks/alloc in disabled path.

Counterargument: census split across step-local vs run-cumulative, terminal return value still summary-only, sink start wipes ledger, and planned cancel API is uncalled.

Minimal disproof: hostile H1 (fill queue to one summary packet, emit drain: summary arrives, end missing, drain_ok=1/end_missing=1), H2 (empty ok step drops refused/unmatched census), H3 (failed restart zeroes health), H4/H5 (self-count + cancel slot semantics).

Exactness: counts only; no sampling. Validation: existing test_spec_telemetry (108,440 checks), test_step_profile (28 run), plus hostile harness with controls (probe full split emits end + split success; H1 partial queue). Future hardware: none needed (host-only); on cluster verify drain under blocked consumer then resume/stop. Retention: keep F08 ledger + cold note paths; fix drain return/end handling and census flush before early return optionally. Fallback: summary_ok-only drain_ok is what exists; fix by tracking end_ok/failed.
