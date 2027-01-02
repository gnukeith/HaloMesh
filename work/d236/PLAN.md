# d236 PLAN — v2 consumer delta on d194 v4 (MF8 producer → strict reader)

Assigned lock/core 4. Sole writable: `work/d236` (isolated worktree). Inputs read-only: `compare-v1/{mf8,mf6c,d194/candidate,d140,mf3,d165}`, `cycle/pinned/f15`.

## Falsifier
A v2 reader delta over d194 v4 is disproved if (a) any v1 history's report/exit moves (except the deliberate v2-schema acceptance), (b) any incoherent v2 history is accepted (schema/key placement, census identity, drain-vs-step, snapshot-vs-drain, failed-record observed fold, accepted_uncommitted identity, wrong generation, truncation/empty), (c) an interruption/cancelled/unknown-callback/unattributed count is delivered as clean-eligible or folded to zero, or (d) totals disagree with the real MF8 host truth (`committed`, `calls`, `ack`, `refused`) or mf6c EXPECTED consumer reads.

## Delta contract (earliest incompatible field → verdict)
1. `schema`: v1 (no v2 key) vs v2 (≥1 of `interrupted`,`prefill`,`observed`,`accepted_uncommitted`). v1+v2key → `v2_key_on_v1` ERROR; v2+no key → `bad_schema` ERROR; misplaced/unknown v2 key → ERROR.
2. top-level `interrupted`/`prefill` censuses: exact keys `{streams,committed,accepted,refused,suppressed,unattempted,unknown[,accepted_uncommitted]}`; types uint; identity `committed + accepted_uncommitted == a+r+s+u`; streams==0 → no facts; absent AU = legacy MF6 v2 (0). Fail → errors.
3. failed record `observed`: exact keys `{committed,accepted,refused,suppressed,unattempted,unknown[,accepted_uncommitted]}`; only failed records; sums fold into step `interrupted`; unobserved failed = unknown (not 0); verify-side actuals stay null/unknown.
4. run totals (drain): `total_committed = committed + interrupted.committed + prefill.committed`; drain interrupted == sum steps interrupted; prefill >= step prefill (extra must be explained by pure-prefill unrecorded step); a110 `total_committed + accepted_uncommitted == a+r+s+u` across completed+interrupted+prefill; snapshot interrupted_*/prefill_*/slot_prefill match drain; compact snapshot keys closed.
5. verdict: `errors > loss > clean`; clean telemetry exit 0 even with unknown/accounted interruption; `performance_eligible=false` for any interrupted stream (even all delivered), cancelled/failed, unknown callback, accepted_uncommitted, unattributed interrupted, unknown commits, incomplete delivery, unproven completion. `task_success` always null.

## Harness (separate v1 and v2 controls)
- Real MF8 producer: rebuild f15+mf2+mf6c+mf8, d165 extract+host; run modes normal/throw/prefill/refuse/cancel/split/mixed/append_throw/malformed/dup/reentry etc.
- V1 controls: mf3 37 suite (base+patched), d140 8 modes + mutations, v4-vs-v5 differential on every v1 capture (old keys verdict/findings/accounting/eligibility identical).
- V2 controls: mf6c EXPECTED fixtures (v2 throw6/throw0/prefill/reentry6/replay + v1 normal/split/missing/refuse2 + negatives), real MF8 host truth, plus synthetic mutations: truncated/mid-frame/no-newline, cancelled, wrong generation, inconsistent counters, delivery loss, combined, zero-length, accepted_uncommitted, unattributed/unmatched, misplaced keys.
- Every case asserts subprocess exit code, verdict, capture_validity, task_success, eligibility and totals.
