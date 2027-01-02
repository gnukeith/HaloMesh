# PLAN.md — D280: Join the existing stream reader to the independent observer

Assignment D280, critical D engineering, owner `work/d280` only, lock 4, core 4.
[Local workflow details omitted.]
network, services, credentials, target/hardware access, live client, raw traces, or
controller changes. Evidence level L1 source reading + L2 offline synthetic byte/state
simulation only. Nothing here is qualified, authorized, or a speed/parity claim.

## 0. Inputs verified at outset

All named inputs were accessible before work; nothing was missing and no other
workspace was opened or modified:

- `Q/d267` manifest OK: 94-test SSE client adapter, `sse_client_adapter.py`,
  `d267_selfcheck.py`, `REPORT.md`.
- `Q/d239` manifest OK: independent observer ledger adapter and fixture.
- `Q/md7` manifest OK: integrated predicate / observer binding / three-rank cohort.
- `Q/md6`, `Q/d235`, `Q/d234` manifests OK (read for source anchors and controls).
- `H/src` (review/reference-v8/control-plane/src) readable: `http.rs`, `ffi.rs`,
  `wire.rs`, `prefix.rs`, `scheduler.rs`; `V/runtime/src` read for `engine.cpp`,
  `forward.cpp`, `runtime_internal.hpp` anchors only.
- Common briefs `cycle/compare-v1/{brief.md,wave-b.md,wave-c.md,events.md}` and
  parent `cycle/{brief.md,frontier.md,review policy}` read. No pinned input
  was edited.

## 1. Decision and scope

Produce one offline, source-bound **joined client receipt** that joins the existing
D267 H-shape SSE stream reader to the D239 independent observer ledger and invokes
the MD7 observer predicate where compatible. It must preserve exactly what the
existing client can know about:

1. **completion** — terminal state, finish reason, DONE/finish counts, trailing
   bytes, stream digest, and whether an independent observer closed the attempt;
2. **receipt ordinal** — the explicit 1-based client receipt ordinal supplied for
   the synthetic exchange (for example 1 = cold first receipt, 2 = cached
   followup), bound into the observer identity and preserved without invention;
3. **local reasoning vs visible timing** — client-local receipt nanoseconds for
   first role, first reasoning, first content, first visible, first tool, finish,
   usage and DONE, with coalescing and ordering preserved.

It must keep **separate** the three kinds of absent evidence:

- **rank identity** — absent from SSE and from `HmTokenEvent`;
- **physical prefix / geometry** — only server usage claims and an ambiguous cached
  header are observable; executed rows, physical restored rows, and prompt identity
  digest are absent;
- **resumed callback** — callback ordinal/base/seq/step/engine time are absent from
  SSE; `cached_tokens` is prefix metadata, not callback resume.

The adapter never treats a service string (`/health`, `/ready`, model string,
completion ID, or arbitrary `observer_close.receipt_id` string) as proof. A
synthetic enriched valid case may succeed only when all of the following hold:
the D267 SSE stream is strictly `COMPLETE`, the receipt ordinal is valid, a real
D239 ledger close (validated by the actual `d239_adapter.evaluate_attempt`
predicate and MD7's compatible observer gate) is bound to the client receipt
digest, and the explicitly synthetic enrichment attests rank, physical geometry,
resumed callback, delivery order and exact output equality. Such a result is
`ELIGIBLE_SYNTHETIC_JOINED_ONLY`, `synthetic_only=true`, `authorized=false`,
`qualified=false`, L2.

## 2. Hypothesis vs rival

H1: Joining the unmodified D267 SSE reader with the D239 observer predicate
preserves completion, receipt ordinal, and local reasoning-vs-visible timing, keeps
rank/physical-prefix/callback absences distinct, still denies every no-evidence or
malformed exchange, and succeeds only on a synthetic enriched case whose observer
close is genuinely bound to the client receipt.

Rival H2: A clean SSE stream with usage/finish/DONE plus an observer-like string is
enough for the joined decision, or the join can merge the three absent evidence
classes without losing the refusal reason.

## 3. Falsifier (minimal disproof)

H1 is disproved if any of these hold:

- F1 the unmodified D267 baseline accepts a clean no-evidence stream or health-only
  evidence, or the joined adapter accepts it without an actual D239 observer close;
- F2 completion and disconnection at the same final byte are classified the same, or
  a complete stream's final frame is mistaken for a partial trailing frame;
- F3 coalesced delta frames lose text/counts/timing or fail to mark shared receipt
  time;
- F4 a no-text or reasoning-only stream is accepted as complete with visible output;
- F5 a legal zero count (cached=0 or reasoning=0) is rejected, or a duplicate usage
  count is accepted;
- F6 a reversed cold/followup receipt-ordinal or geometry order is accepted as valid,
  or a timing reversal is silently rewritten;
- F7 an output or geometry mismatch between SSE and enrichment is accepted;
- F8 a missing rank (or duplicate/missing observer close) is accepted, or the three
  absence classes are merged so a refusal no longer names its precise source field;
- F9 the synthetic enriched valid case fails despite all required evidence, or an
  invented/service-string observer close passes.

## 4. Required test matrix (positive and adverse)

1. Unmodified D267 baseline: clean no-evidence SSE still `DENY_INSUFFICIENT_OBSERVABLE`;
   health-only still `DENY_SERVICE_HEALTH_ONLY`; joined no-evidence run denies.
2. Completion vs disconnection at the same final byte value: complete DONE frame
   ending `\n\n` vs same bytes cut to one trailing `\n` (same last byte `\n`) ->
   `COMPLETE` vs `DISCONNECTED` with `disconnect_incomplete_trailing_frame`.
3. Coalesced deltas in one byte chunk: text/counts preserved, `coalesced_chunk_count`
   > 0, first reasoning/visible share chunk receipt time, reason recorded.
4. No text and reasoning-only: both `MISSING_VISIBLE`, only reasoning-only carries
   `reasoning_only_cap`.
5. Legal zero counts (cached_tokens=0, reasoning_tokens=0) accepted; duplicate usage
   frames rejected as `COUNT_ERROR:duplicate_usage`; zero completion rejected.
6. First cold / followup reversal: cold receipt ordinal 1 and cached followup ordinal
   2 succeed in order; reversed order/geometry is denied with a precise reason; a
   visible-before-reasoning timing reversal is preserved, not rewritten.
7. Mismatch: output text mismatch and geometry mismatch (executed rows) denied; SSE
   vs enrichment mismatch denied.
8. Missing rank: enrichment missing rank 1 denied; duplicate rank denied.
9. Synthetic enriched valid case: complete stream + receipt ordinal + D239 observer
   close bound to client receipt digest + MD7 compatible observer gate + synthetic
   enrichment attests all five items -> `ELIGIBLE_SYNTHETIC_JOINED_ONLY`.
10. Refusal records bounded evidence and names the precise existing source field
    that would be necessary for each absent class (source anchors in H/V).

## 5. Cost and bounds

Pure Python, standard library, one core, one job, small synthetic byte streams only.
Run under `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/4 taskset -c 4`,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, private `TMPDIR=work/d280/out`.
Generated observer fixtures are tiny (a few KiB each) and removed after the run;
only bounded receipts and a summary are retained. No raw traces are emitted.

## 6. Integration and named next test

Artifacts: `d280_join.py` (adapter), `test_d280.py` (positive/adverse controls),
`run.sh`, `inputs.sha256`, `PLAN.md`, `REPORT.md`, bounded `out/joined_receipts.json`
and `out/summary.txt`.

Named next test for coordinator D: run the joined adapter against one authorized real
client SSE capture plus a real independent observer ledger close bound to the client
receipt digest, and require the same absence/refusal classes until the named existing
source fields (`Engine.cfg.rank`, `BatchResult.cache_hit_tokens` /
`PrefixAttach.matched_tokens`, `ActiveSeq.emitted_base` / `HmTokenEvent.seq_id`,
`step_id`, `index`) are actually exposed and captured. Do not promote this synthetic
L2 result to reference eligibility.
