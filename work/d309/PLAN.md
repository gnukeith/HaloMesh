# D309 PLAN — exact streaming full-history witness at ordered_inputs/history_state

Owner `work/d309` only; lock/core 1; one job; coordinator F is integration owner/consumer.
Synthetic CPU only; no HIP/Cargo/network/target/commits; inputs read-only:
`Q/d307(coord retargeted)`, d294, d289, d278, d263, d266, d272, d241, md6, `pinned/f20`
(all manifests + supplements rc=0 at outset; no missing input).

## Decision / falsifier
Reproduce D307 unchanged: old D294 `IntRow.hist_tokens` rebuild from `history.at(i)`
returns false EQUAL for flip@100 on 409600 (ring alias) and MISMATCH local 6789 for
flip@400000 (`5 + 400000 % 65536`). H1: new adapter binds one witness per decision at
the ordered_inputs/history_state edge and streams original `[0,end)` in fixed 1024-word
chunks from the authoritative source (no digest/suffix equality, no materialized 409600
vector) over both arms:
- observer presence/fresh/cancel, ordinal (plan row + emitted), chain_state==1;
- request (scope,target,id,cuts[7]); actual physical reuse (reused tokens=slot.pos,
  pages count+exact page ids, prefix_start/end);
- 5-word history header; append span (begin,count) + exact appended tokens against
  source; exact streamed original tokens at absolute coordinate `5 + abs_pos`;
  ring-snapshot consistency on the visible suffix (base ring + row append prefix).
Coordinate = 5+abs_pos everywhere (400000 -> 400005, never 6789). Short fetch/unknown/
stale/missing evidence -> UNKNOWN; definite field/word difference -> MISMATCH.

Falsifier: any EQUAL on same-ring/different-original (0/100/400000/last), request/
reuse/pages/append/ordinal/ring-difference, any wrong local coordinate, any EQUAL on
unknown/stale/cancelled observer, or peak RSS/cost not bounded.

## Artifact
`src/history_stream_adapter.hpp` (new adapter), minimal integrated.hpp hook
`compare_integrated_stream` (`-DD309_HISTORY_STREAM` patch file), `src/d309_tests.hpp`
(controls + 72-decision/8-stream burst + real extracted reserve/pin/restore fork/cancel),
`run.sh` retargeted from d307 coord.sh to lock/core 1 (d307_tests.hpp unchanged; D307
results diffed field-wise against pinned `out/d307_pinned_results.jsonl` modulo timing).
Outputs: aggregate JSONL/summary/checksums only; no raw inputs/frames.
