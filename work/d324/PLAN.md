# D324 PLAN - join full original-history and output witnesses in one comparison

Owner `work/d324` only; lock/core 7; one job; coordinator F is integration owner/consumer.
Synthetic CPU only; no hardware/network/shared edits/deployment/approvals/messages/delegation.
Inputs verified at outset (all manifests + supplements rc=0; no missing input):
`Q/d309`, `Q/d308`, `Q/d307`, `Q/d294`, `Q/d289`, `Q/d278`, `Q/d263`, `Q/d266`, `Q/d272`,
`Q/d241`, `md6`, and `cycle/pinned/f20` (manifest
`5f8cee64b24b73c9f060687bcae5654b7c0ec7f1829aaf4935f25af0672e235a`).

## Decision / falsifier
Build one fixture-side comparison joining D309's streaming original-history witness
(`ordered_inputs/history_state`: original `[0,len)` in fixed chunks, actual coordinate
`5+abs_pos`, request/reuse/append/ring fields, explicit Unknown for missing/stale/short/
inconsistent evidence) with D308's delivery/stop/unknown fields (frame/stream completeness,
refused/truncated markers, ordered per-output callback outcomes, delivery census, per-decision
stop settings, final state) over the unchanged F20+D263+D278+D266 extracted source. No F20
library file is modified.

Independently reproduce red legacy D307 witnesses first:
- history: flip at 100 on 409600 returns false EQUAL; flip at 400000 returns alias 6789;
- output: shared vs independent callbacks returns false EQUAL; refused frames return false EQUAL;
- stop: `eos_id` difference returns false EQUAL.
Then the joined comparator must:
1. Replace legacy ring-rebuilt history with the D309 witness whenever the joined path is used;
   missing witness vectors/rows/source, stale/cancelled observers and short fetches return
   UNKNOWN, never fall back to legacy `hist_tokens` and never return EQUAL.
2. Retain every D308 completeness/delivery/stop/final/unknown control and its explicit
   mismatch-vs-unavailable distinction; missing evidence is never defaulted to zero.
3. Preserve fixed stage order and earliest location by actual row ordinal/absolute coordinate:
   state(ordered_inputs/active_mask/epoch/history/request/reuse/append/ring/sampling_mode) ->
   rank_evidence -> logits -> selection_draw -> commit_cancel -> completeness -> delivery ->
   stop_settings -> final_state. Multiple simultaneous faults return the earliest location by
   that contract and by ascending row ordinal within a stage.

Falsifier: any false EQUAL on missing history, same-ring different original at 0/100/400000/
last, wrong coordinate (including 6789), missing/unknown frame/callback/stop/final evidence,
duplicated or late status, simultaneous-fault precedence violation, any regression in D294
integrated 23 / D307 29 / D308 15 / D309 99+ controls, raw-data leak, or budget/RSS breach.
Also identify the smallest remaining false equal after the join, with a pinned reproducer and
measured cost. D317 owns separate upstream ordinal joins.

## Artifact / verification
`src/` composed from pinned D309 source + D308 patch (fuzz=0) + D324 join/tests
(`integrated.hpp`, `d324_tests.hpp`, `history_stream_adapter.hpp`, unchanged
`logit_compare.hpp`/`rank_evidence_adapter.hpp`, D307/D308/D309 suites), `patch/` D324 delta,
`run.sh` reproducing manifests/compose/build/run/verifiers under
`flock -x .../limits/7 taskset -c 7` with fixed C++ flags, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, aggregate-only outputs. Named next test for coordinator F:
integrate the join patch and residual-false-equal pin into the next composed revision.
