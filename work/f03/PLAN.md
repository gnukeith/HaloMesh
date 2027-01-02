# PLAN.md — F03 blind review of the d64 offline workload benchmark

[Local workflow details omitted.]

## Inputs (read-only, never modified)
- `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/brief.md` (program brief)
- `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/d64/workload_eval.py`
  sha256 `562fa5a1188d1d0779e34e3543c5fff12994ed9875f65391dd85e2cb43fe6089` (matches assignment)
- `.../d64/test_workload_eval.py` (claims only; not trusted)
- `.../reference-wave8/control-plane/` (v3d gateway: `src/wire.rs`, `src/http.rs`, `src/session.rs`,
  `src/template.rs`, `tests/fixtures/tokenizer_parity.json`)

## Current full path / cost
The harness qualifies a request by (a) parsing an SSE stream into reasoning/visible/tool channels,
(b) validating the final text or tool call against a per-workload contract, (c) requiring
`usage` and `[DONE]`, and (d) computing "exact" token timing **only** from a server-supplied
`token_ticks` array. Session windows and the rolling-10 s floor are derived from those ticks.
Cost of the review path: static reading of ~3.9k lines plus ~5.1k lines of gateway SSE code,
plus a pure-Python probe run.

## Work to remove (what would make the qualification honest)
1. Server-asserted token time that is never cross-checked against delivery.
2. Response identity (`id`/`model`/`created`) never read, so "one completion per request" is unverified.
3. A client-side synthetic tokenizer/framing used to *predict* the server's `prompt_tokens`,
   which the mock then echoes back.
4. Session identifiers that the real gateway rejects.

## Assumptions
- `reference-wave8/control-plane` is the v3d gateway the benchmark is meant to run against.
- `tokenizer_parity.json` is genuine v3d tokenizer output (its own description says
  transformers AutoTokenizer, DeepSeek-V4.1).

## Conditional end-to-end opportunity and counterargument
If the four items above were closed, this harness could become a real qualification gate for
"one completion per request", channel timing and per-session windows. Counterargument: the
gateway emits no per-token timestamps at all, so the timing half of the gate cannot be closed by
harness work alone — it needs a gateway-side, client-clock-anchored token event.

## Minimal disproof (what I will try to break)
Feed synthetic `RawStream`s to the harness's own pure functions and try to make a
*wrong* stream qualify: ticks detached from delivery, ticks attached to the wrong channel,
dropped/duplicated frames, mutated response identity, and a real-tokenizer prompt count.
Any stream that returns `status == "PASS"` with `exact_token_timing == True` while being
wrong is a false pass.

## Exactness
No numerical tolerance is involved except the rolling-window floor. I re-derive the floor with
an independent brute-force oracle rather than trusting `worst_window`.

## Independent validation
My probes import the implementation read-only with bytecode writing disabled, under a
`sys.addaudithook` guard that raises on any socket, subprocess or out-of-scratch file write.
No generated output is executed; no HTTP client is constructed.

## Future isolated hardware protocol (not authorized now)
Would require the gateway to emit per-token events on a clock the client can anchor, plus a
client-generated request id echoed in every chunk. Until then the timing claims stay at L1/L2.

## Retention and fallback experiment
If a probe cannot be built for a claim, the claim is recorded as unobservable rather than
assumed. Fallback evidence for the tokenizer gap is the v3d parity fixture, not a live run.
