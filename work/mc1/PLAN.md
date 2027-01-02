# mc1 PLAN — cold request -> reasoning -> first visible output (N = 409,600)

Scope: trace the real cold path in H (`reference-v8/control-plane`) paired with V
(`reference-v8/kernels`), cross-checked against G (`reference-wave8/control-plane`)
and W (`reference-wave8/kernels`). Deliver an executable dependency test that
counts work on the path to the first visible byte, per arm, with mutations.
No speed claim. Evidence level target: L1 (math) + L2 (work-count simulation)
grounded in read source. No L3 timing, no hardware.

## 1. Current full path (read from source, not assumed)

Streaming request, live prefix cache on (both kernels export
`hm_engine_attach_prefix_ex`, so `uses_live_prefix_cache()` is true):

1. `http.rs:1028 chat_completions` -> authenticate, body, JSON, validate.
2. `http.rs:1056 build_prompt` -> tokenize whole prompt (O(N)).
3. `http.rs:1057 trace_capture` -> optional `plan.tokens.clone()` (O(N), off by default).
4. `http.rs:1112 observe_prefix_divergence` -> `min(N/128, 256)` BLAKE3 page digests (bounded).
5. `http.rs:1130 template_plan` -> `DsmlTemplatePlan::build`, only when
   `supports_seed_drafts()`; `HALOMESH_SPEC_ENABLED` defaults to **false** (`main.rs:292`).
6. `http.rs:1146 acquire_hit` -> `acquire_for_key` (radix walk + O(matched) verify + per-page compare).
7. `scheduler.rs:1226 submit_async_with_prefix_hints` -> queue push.
8. `ffi.rs:3464 admit_pending` -> `parked_matches` (tool arm), engine
   `attach_prefix_ex`, speculator `commit_tokens`, `session_hasher`, `cohort_key`, tail copy.
9. `ffi.rs:4277 run_prefill_batch` -> chunks of `solo_prefill_chunk` (4096) or
   `budget_chunk`; first token only after `offset + chunk == total`.
10. `ffi.rs:944 RingSink::emit` -> ring -> `http.rs:1704 process_events` ->
    reasoning/content SSE frames (**first visible output**).
11. Completion: `ffi.rs:3134 park_seq` -> `http.rs:1244 on_complete` ->
    `publish_checkpoint` -> `ring.finish` -> `http.rs:1830 finalize` ->
    `armor_gate` -> `emit_tool_event` (**first visible tool call**).

## 2. Work to remove (hypothesis)

H1: the control-plane software prefix cache is dead in live mode. `admit_pending`
discards `job.prefix_tokens` when the engine attach symbol exists
(`ffi.rs:3609-3614`), and live-mode accounting ignores `matched_tokens`
(`http.rs` cached_tokens + `x-halomesh-cached-tokens`). So `acquire_hit` on the
arrival path and `publish_checkpoint` on the completion path are removable.

Rival R1: the named lever (drafter setup) is the blocker. Expected to fail:
`DsmlTemplatePlan::build` is O(1) in N and off by default.

## 3. Assumptions

- Streaming arm; 409,600 independent input tokens per session; S=1,2,4,8.
- Serial arrival->admission->prefill chain as written (no overlap modelled).
- Work is counted in units (tokens hashed/compared/copied, page allocations,
  prefill tokens/steps, mutex holds), never converted to seconds.

## 4. Conditional end-to-end opportunity

Only the exposed control-plane fraction changes. Prefill fraction is unmeasured
here, so no total is claimed. Per the directive, a change to one exposed phase
fraction f at speed s with added cost h gives 1/(1-f+f/s+h); with f unknown and
unmeasured, the honest output is the work-count delta, not a ratio.

## 5. Minimal disproof

If `admit_pending` used `job.prefix_tokens` in live mode, or if live-mode
accounting consumed `matched_tokens`, H1 is false. Both checked in source.

## 6. Exactness

No weights, no kernels, no numerics touched. Removal is a control-flow
condition; visible token sequence is unchanged.

## 7. Independent validation

Negative controls inside the executable: (a) early visibility before Tool Armor
must trip the guard-ordering invariant; (b) omitting next-turn state in the
non-live arm must cost a full re-prefill on the next turn.

## 8. Future isolated hardware protocol

Measure `acquire_hit` and `publish_checkpoint` wall time at N=409,600 on a dev
machine with the real tokenizer and cache, then compare against prefill time.

## 9. Retention and fallback

If removal regresses anything, keep the software path behind
`!backend_uses_live_prefix_cache()` (the condition already exists).

## 10. Deliverables

`work/mc1/dep_test.cpp`, `run.sh`, `results.txt`, `SHA256SUMS`, `REPORT.md`.