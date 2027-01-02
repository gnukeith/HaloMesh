# D269 PLAN — one-phase canonical gate in the production path and D225 caller

Owner `work/d269`, lock/core 1, single job, no commits/network/targets. Read-only inputs:
Q/d161 (`candidate.patch`, `gate_host.cpp`), Q/mb4, Q/d225, Q/agreement, V pinned Y21
(`manifest.sha256` `a52b7fdd24c1ecadf0aaec499d22e0f3a5d6f1506e8d46633e5fa1af31651a17`),
`runtime/src/{engine.cpp,spec.cpp,dspine2.cpp,forward.cpp}`. Q = `compare-v1`.

## Current path / cost
Y21 candidate (`pinned/y21/candidate`) carries the fast unordered merge and max_depth skip;
`spec.cpp` has no admission gate. D225's caller models a central `Gate::decide` object
instead of the production gate and leaves the hybrid suffix exchange disconnected. D161
replaces MB4's two-phase (96 B inline header + variable `80*bs` B allgather body) with one
fixed 296-word/1184 B equal-byte allgather per publish, plus exact 84 B hybrid lanes
(old 32 B digest). The original path has zero gate exchanges but lets a divergent rank
enter a group alone or silently emit wrong tokens.

## Work to remove / add
Remove D225's central `Gate` oracle, `gate_admit`, and manual `mock_runner` mirror of
`run_drafts_budgeted`; drive the actual extracted production `propose_batch`,
`resolve_drafts`, `run_drafts_budgeted`, `dspine2_group_admit/close`, `dspine2_gate_record`,
and `dspine2_hybrid_suffix_extend` over a three-rank transport model that only moves bytes
(no equality decision). Add the Y21 production delta (gate header + spec.cpp + runtime_internal
+ exact hybrid lanes), keep Y21's merge and all original D225 checks.

## Assumptions
A1 every participating rank executes the same source and scope sequence; A2 a missing peer
never posts and ends in the unchanged collective timeout (`engine.cpp:1323`, 1 s); A3 a
local refusal before group entry must be published as a terminal record; A4 synthetic host
tests are L1/L2/L3 evidence only.

## Minimal falsifier
Any non-unanimous status, any group entry by a rank when all three gate records were not
identical and error-free, any projection/packet/merge/hybrid/inner work on a gate refusal,
any silent token loss in the permutation case, any timeout/status change against the
original or MB4 on the fault matrix, or any D225 original check failure rejects the delta.

## Exactness
Gate compares fixed canonical words with `memcmp` on all three allgather records; no digest
and no central oracle. Hybrid lanes compare the exact token list. Native weights, sampler
laws, rollback, callbacks and all original checks are untouched.

## Validation
Two compilers (g++/clang++) on identical source-bound slices; three arms (`orig` = pinned
Y21, `mb4` = Y21 + two-phase gate, `new` = Y21 + D161 one-phase gate + exact hybrid);
all 8 rounding triples, narrower owner, disjoint suffix hits, reversed slot mapping,
equal seq with unequal anchor, pre-entry/terminal refusal, late local error, unavailable
peer; counters for exchanges, bytes, host ns; source hash manifest; `patch --dry-run
--fuzz=0` zero-offset check of `candidate.patch` against pinned Y21.

## Opportunity / counterargument / retention
One phase removes one rendezvous per group and one per terminal at the cost of a larger
fixed record (+928 B at bs=2, +1088 B terminal) and exact hybrid +52 B; if RTT/queueing is
not dominant this can lose. Retain only if all agreement/fault checks hold and original
checks stay intact; fallback is Y21 without the gate (`gate == nullptr` / original arm).
No hardware protocol or speed claim is made here; coordinator owns cross-build and the
future isolated three-node fault matrix.
