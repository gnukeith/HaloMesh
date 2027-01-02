# D317 PLAN — exact multi-frame ordinal join for paired prefix replay

Owner `work/d317` only; lock/core 10; one job; coordinator F is integration owner/consumer.
[Local workflow details omitted.]
Read first: `wave-c.md`, `wave-b.md`, `brief.md`, `review policy`, `frontier.md`,
[Local workflow details omitted.]
Inputs verified accessible at outset (all present, no missing): `Q/d307`, `d294`, `d289`,
`d278`, `d263`, `d266`, `d272`, `d241`, `md6`, `d306`, `cycle/pinned/f20`; every named
`manifest.sha256` (and nonempty `supplement.sha256`) passed `sha256sum -c --quiet`; f20
manifest hash is `5f8cee64...e235a`. No other workspace opened.

## Decision / falsifier
D307's 165/120 window test rebuilt one single-row arm per local ordinal with local
ordinal=0 and compared each independently. It did not join decisions across frames, did not
preserve cumulative original history, did not bind per-stream callback/completion census,
and D294's comparator is stage-major across rows, so a later-ordinal state difference can
hide an earlier-ordinal logit difference.

Test an own multi-frame ordinal join over synthetic paired prefix replays:
- cold: 166 decisions (global ordinals 0..165), warm/cached: 121 decisions (0..120);
- three ranks per ordinal, actual `SpecTelemetry` frames partitioned into bursts of at
  most 72 rows per frame (legal limit), with different partitions and rank progress
  between arms, plus frame/row permutation;
- cumulative original history (base/restored prefix + all prior emitted tokens) and
  per-ordinal callback/completion evidence arriving after step frames;
- exact key `(run, seq_id, alloc_gen, ordinal, rank)` with `emitted_in_run == ordinal`;
  repeated sequence IDs across frames/ordinals are distinct ordinals; duplicate keys,
  missing earlier rows, missing ranks (per-rank silence), prefix reuse claims, EOS,
  completion and callback differences are explicit outcomes.

Hypothesis H1: the join returns EQUAL only when every global ordinal 0..N-1 has all three
ranks, valid keys, equal full history/reuse, equal rank evidence, bitwise-equal three-shard
logits, equal selection/draw, callback/completion and EOS evidence, and otherwise returns
the globally earliest ordinal's genuine MISMATCH or prior UNKNOWN at the exact coordinate.
Rival: naive single-step/local-ordinal or stage-major comparison, or a join keyed by
`seq_id` alone, drops/misorders rows, accepts a false EQUAL on callback/prefix/EOS
differences, or reports a later-ordinal difference before an earlier one.

Minimal disproof: any false EQUAL on two arms differing in a bound field; any wrong
global ordinal/stage/rank/local; any false difference on permuted/repartitioned equal
arms; any memory growth beyond the bounded fixture; any raw score/history/frame data in
outputs. Positive boundary: cold mismatch first at 165 (rank 2 local 43071), warm mismatch
first at 120 (rank 0 local 17), and equal arms through those ordinals. Negative boundary:
earlier mismatches at 164/119, missing earlier row/rank, duplicate key, prefix reuse-only
difference, callback/completion difference, EOS difference, 73-row illegal frame, and
later-state vs earlier-logits ordering all report their exact earlier outcome.

## Artifact
`work/d317`: copied D307/D294 source-extracted harness (preserves D294 integrated 23 cases
and D307 29 cases unchanged), plus `src/d317_join.hpp` + `src/d317_tests.hpp`; actual
frames generated in memory via `SpecTelemetry` and parsed; synthetic fixture data never
written to disk; outputs only aggregate verdicts, coordinates, counts, sizes, timing/RSS.
Build with `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`
under `flock -x .../cycle/limits/10 taskset -c 10`, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=out`, RSS target <450 MiB.
Deliver REPORT.md with expected vs observed, all statuses, negative/edge controls, exact
cost/uncertainty, gaps, integration and named next test for F. No fixes to D308/D309
fields; own multi-frame join only.
