# d165 PLAN — independent MF6 observation challenge (F consumer)

Core 4, one lock (`flock -x .../limits/4 taskset -c 4`), own tree only. Inputs read-only:
`pinned/f15`, `compare-v1/{a110,mf2,mf3,mf6c,d140}`. No source edits in inputs; two working
copies in `src/mf2tree` (F15+MF2, negative control) and `src/mf6tree` (F15+MF2+MF6 producer patch).

## Current full path / cost

`TokenSink::emit` (forward.cpp:2835) now counts `stream->accepted/refused/suppressed/unattempted`
per commit and `unknown` in the callback catch; `committed` increments after `history.append`.
`StreamObservation` (forward.cpp:3193) arms a zeroed `StreamCensus` per stream, calls
`complete_stream/complete_plain` (or `publish` on failure/throw) and `StepLock` finalizes under
`step_mu` on unwind. Active per-commit cost = 1 branch + 1 increment (accepted) + 1 increment
(committed); per-stream = reset 28 B + publish/fold; disabled = existing pointer test. No alloc,
lock, sync or extra clock beyond the callback time already taken.

## Work to remove (what must be proved by an independent oracle, not the author's)

1. Every committed token belongs to exactly one census bucket and one record/category:
   completed record / failed record `observed` / `interrupted` without record (orphan) / `prefill`.
2. Frame-local schema: v1 no v2 keys; v2 has >=1 v2 key (`interrupted`/`prefill`/failed `observed`).
3. Step fold: totals = fold of records + observed/orphan exact; `surfaces` (`interrupted`/`prefill`)
   vs record sum tells "apparently clean totals but unrecorded stream".
4. Step/drain/snapshot totals agree; host truth (per-stream history, calls/ack/refused/prefill
   calls, sink delivery, callback_ns) matches; unknown stays separate from committed.
5. Overflow (record table 256, generation table 256, dropped step), malformed `s->slot`, cancelled
   record, kind3 row, no callback, mixed prefill/decode, reentry refusal and clean reentry after a
   handled malformed step must not silently clean or leak `sink.stream`/run totals into the next step.
6. Escaping exceptions: callback throw, non-callback append throw after accepted callback, tokenizer
   throw before callback; exact census vs host history/callback invocation.

## Hypothesis vs rival

H: MF6's per-event counters make throw/prefill/reentry exact; only record attribution/schema
edges (orphan/malformed/cancel/kind3/overflow/split-details) can look clean or misclassify.
Rival: an incomplete/overflowed census can also poison the next step or claim clean when a record
sum disagrees. Oracle computes both; matrix includes reentry_orphan (second step runs) and
reentry_throw/prefill_throw (second call refused E_RDMA).

## Minimal disproof / negative controls

- MF2 (no observation) must fail throw/prefill/malformed/prefill-cancel host totals; MF6 must pass
  the core totals (or show the exact named residual).
- Pinpoint mutations: mutate one passed MF6 capture per invariant (schema, record fold, observed
  delivery identity, unknown/zero, orphan count, snapshot, v2-detail-no-key) and require the oracle
  to reject with the exact code; clean captures stay clean.
- `mf6c/test/mf6_account.py`-style "totals only" view recorded next to strict oracle to show which
  cases look clean there.

## Overhead

Bench both binaries on identical `normal` steps (2 decode slots x4 rows) telemetry on and off,
pinned core 4, 3 repeats; report ns/step and ns/commit, observed delta only (no speed claim).

## Exactness / evidence

Host slices verbatim (`extract.py`), same flags `-std=c++20 -O3 -DNDEBUG -fno-fast-math
-ffp-contract=off -Wall -Wextra -Werror`. L3 host + L2 synthetic fixtures + L1 equations.
Future isolated hardware protocol unchanged: gate capture with oracle then snapshot; no real
workload here. Retention: keep MF2 negative tree and mutation suite; fallback for v2 consumer is
to reject detail/end frames without keys until fixed.

## Deliver

`extract.py host.cpp oracle.py run.sh` -> `results.json`, `evidence.txt`, logs, checksums, REPORT.
