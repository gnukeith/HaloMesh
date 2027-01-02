# D307 PLAN — worst-case joined synthetic diagnostic completeness and cost

Owner `work/d307` only; lock/core 10; one job; coordinator F consumer. Synthetic CPU only,
no instrumentation/service/HIP/target/commits. Inputs checked at outset: Q/d294(+src/patch),
d289, d278, d263, d266, d272, d241, md6 manifests/supplements all present and verified rc=0;
V/runtime/src present (27 files). No missing input; no other workspace read.

## Decision / falsifier
D294's 23 integrated cases mostly exercise one decision. Test whether the same integrated
comparator (D289 logits + D272 evidence + D266 history + D263/D278 emitted DecisionRecord/smp
+ commit/cancel) stays complete and bounded under:
1. a legal 8-stream x (8 drafts + bonus) burst = 72 plan rows, mixed greedy/sampled/sharded/
   correction/EOS outcomes, shared vs independent callbacks, sequence termination;
2. 409600 original histories (HM_CONTEXT_MAX vs TokenHistory 65536 ring);
3. the full 65536-byte telemetry frame bound with mixed outcomes, absent peer, missing GPU
   word, late rejection and preserved rank order;
4. a simulated bounded 165/120 cold/cached first-divergence window.

Hypothesis H1: compare_integrated returns EQUAL only when every bound field is present and
equal, MISMATCH/UNKNOWN at the earliest true stage/coordinate otherwise, within 450 MiB,
bounded fixed buffers, and without emitting raw IDs/scores/prompt/seeds/frame data.
Rival: D294's wrapper drops or aliases a required field (ring-wrapped 409600 history,
refused decisions treated as zero rows, callback delivery census/termination params unbound)
and returns a false EQUAL, or reports a false/wrong-coordinate difference.

Minimal disproof: any EQUAL on two arms that differ in a bound required field, or any
UNKNOWN/MISMATCH on equal arms, under the legal burst; report the first such witness with
exact coordinates, memory/copies, and whether the 165/120 diagnostic fits a bounded window.
Keep every guard; no raw IDs/scores/prompt/seeds/frame data in artifacts (aggregate
verdicts, coordinates, counts, sizes only; synthetic data in memory).

## Artifact
`src/d307_tests.hpp` + copied D294 source-extracted harness, built from f20+D263+D278+D266
pinned composition with `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off`; run via `bash run.sh` under `flock -x .../limits/10 taskset -c 10`,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=out`, <450 MiB.
Report expected vs observed, negative/edge controls, cost, gaps, named next test for F.
