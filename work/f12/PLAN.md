# F12 plan - token delivery honesty in spec telemetry

Scope: SMALL production telemetry correction against the supplied
`telemetry-kernels` snapshot (read-only). All artifacts under `work/f12`.
No engine source in this worktree is touched; no HIP build, no device, no
[Local workflow details omitted.]

## 1. Current full path and cost (read from source, not memory)

Token path, per step, rank 0 (`runtime/src/forward.cpp`):

1. `TokenSink::emit` (forward.cpp:2835) is the only token delivery point.
   It invokes the client callback only while
   `!engine.cfg.rank && callback && status == HM_ENGINE_OK`.
   A non-zero callback return latches `status = HM_ENGINE_E_PROTOCOL`; every
   later emit still commits the token (`++s.emitted`, history append, EOS) but
   skips the callback. The engine keeps that status: `finish()` returns
   `sink.status` and `run_step` finalizes telemetry with the real status.
2. Speculative path (forward.cpp ~3545): `for (tok : emitted_tokens) { sink.emit(...); ++committed; }`
   then `complete_stream(telemetry_slot, observation, rollback, s->alloc_gen)`.
3. Plain path (forward.cpp ~3612): one `sink.emit` then `complete_plain(...)`.
4. `spec_telem::HostPhase verify_phase` (forward.cpp:3112) spans target layers,
   sampling, rollback **and the emit/callback block**; `verify_phase.stop()` is at
   forward.cpp:3575. So client callback wall time is charged to `verify_ms`, and
   because the phase is one shared batch scope, a slow callback in slot *i* also
   inflates the verify time attributed to slots *i+1..n*.

What telemetry records today (`spec_telemetry.hpp`): `committed` counts
`sink.emit` calls, i.e. **model commits**, per slot and per slot-generation.
Nothing separates that from what the client actually accepted. A stream whose
callbacks were all refused or suppressed is reported exactly like a fully
delivered one, and `committed` is the number every downstream rate
(`committed_per_ms`) is built from.

## 2. Work to remove

- The conflation of model commits with delivered callbacks.
- Callback wall time inside the verify phase (all slots, not just the first).

Nothing is removed from the engine hot path: no emit is reordered, no return
code is altered, no logging, no allocation.

## 3. Assumptions

- A1: `sink.emit` call count == model commits (verified in source, both paths).
- A2: "suppressed" means rank 0 with a non-null callback and a latched refusal.
  A non-zero rank or a null callback never had a callback to suppress and is not
  counted as suppression (documented, not silently folded into refused).
- A3: only the client callback call itself is excluded from verify; detokenizer
  text building stays charged to verify and is reported as an unsupported cost.
- A4: a stream that never completes (engine error mid-loop) has unknown
  delivery and is not folded into the delivery census.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: for a session whose client callback is slow (backpressure, SSE
flush) the reported verify phase currently contains that wall time; removing it
makes `verify_ms` a decode-cost number instead of a client-cost number, and
the new `delivery` census makes "committed 400 tokens" falsifiable when the
client accepted 0. Counterargument: none of this speeds anything up; it only
makes the numbers true. It is a measurement correction, not a performance
change, and it must not be sold as one.

## 5. Minimal disproof

An executable test that drives the real `TokenSink::emit` body with a stub
callback that refuses at a chosen index must show, on the **unpatched** header,
that telemetry cannot distinguish the run from a fully delivered one (test
fails), and on the patched header that it can (test passes).

## 6. Exactness

Counters are exact integers, saturating adds only. No floating point is
introduced; existing ms conversions stay `ns_to_ms`. Byte-level: frames are
compared against independently computed expectations, not against telemetry's
own arithmetic.

## 7. Independent validation

- supplied `test_spec_telemetry`, `test_spec_telemetry_f10`,
  `review_regression` (D90) run unmodified against base and patched headers;
- new `f12_delivery` test with injection controls and negative controls
  (a deliberately wrong variant must fail);
- real `TokenSink::emit` source slice compiled verbatim from the supplied
  `forward.cpp`, not a paraphrase.

## 8. Future isolated hardware protocol

Not applicable to this patch: no device, no timing claim on hardware. The only
timing claim is bookkeeping (callback ns moved out of verify).

## 9. Retention and fallback experiment

Retention: keep the patch only if all three supplied suites stay green with
zero assertion edits and the new test discriminates base vs patched.
Fallback: revert to the supplied header; the base binaries in `out/` stay
green and are the rollback evidence.
