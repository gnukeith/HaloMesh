# D237 PLAN — bind the tool-return path to engine reuse and delivery

Lane F, critical. Private development study; no commits, no tracked edits, no model,
tokenizer, network, HIP, Cargo or live run. Sole writable destination `work/d237`.
Assigned lock/core 5 (`flock -x .../limits/5 taskset -c 5`).

## Inputs checked at outset (all accessible, manifests verified OK)

- `H` = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/control-plane`
- `V` = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`
- `Q/events.md`, `Q/mf1` (manifest OK), `Q/mf8` (manifest OK), `Q/d194`
  (manifest OK), `Q/a117` (manifest OK). No input missing.

## Decision

Whether the actual tool-return path binds **physical engine reuse and executed rows**
to **delivered reasoning/visible output and successful completion**, instead of
accepting a metadata attach count (`PrefixAttach.matched_tokens` / engine
`out_matched_tokens`) as proof of reuse. Coordinator F is the integration owner and
consumer.

## Current path and cost (source read, no live run)

1. H `http.rs:508 acquire_hit` / `prefix.rs:873 acquire_for_key` return a
   `PrefixHit`; `PrefixAttach { matched_tokens, page_ids }` is metadata only.
2. H `ffi.rs:2175 submit_async_inner` seeds `job.prefix_tokens` from the software
   cache; `ffi.rs:3464 admit_pending` either resumes a parked engine sequence
   (`ffi.rs:3056 parked_matches`, `matched_prefix = parked.total_len`) or calls the
   live engine `hm_engine_attach_prefix_ex` (`ffi.rs:3624`) and validates only that
   `matched < input_len` and `matched % 128 == 0` (`ffi.rs:3681`). It does **not**
   observe physical restore.
3. H `ffi.rs:4277 run_prefill_batch` schedules only the tail
   `input_tokens[prefix_tokens..]`, setting `slot.pos = prefix_tokens + extra`,
   `FIRST_PREFILL` only for fresh sequences, and `total_prompt_tokens` only when
   fresh. The engine (`V engine.cpp:1728 step_plan_build`, `V forward.cpp:2756
   forward_execute`) maps `slot.pos`/`processed` and either restores a live
   checkpoint (`V prefix.cpp:767 restore_prefix`) or replays the parked token
   (`V engine.cpp:1851 parked/replay`). `V forward.cpp:2732 TokenSink::emit` sends
   callbacks; H `ffi.rs:1793 batch_token_callback` validates step/slot/index and
   calls the sink.
4. H `http.rs:1690 process_events` emits `Reasoning` then `Content`; tool call
   events are held in `pending_tool_events` until `armor_gate` (`http.rs:758`,
   `http.rs:1894-1910`) allows them. `http.rs:1830 finalize` then emits finish/usage,
   and `finish_reason_for` (`http.rs:836`) is `tool_calls`/`length`/`stop`.
   Events.md: truncated or reasoning-only caps cannot establish task success.
5. H `ffi.rs:2314 finish_result` reports `cache_hit_tokens = self.prefix_tokens`
   (metadata) even if physical rows were missing/short. That is the gap this witness
   binds.

## Work to remove / witness target

- A metadata attach count alone must not qualify a cached replay. The witness pairs
  H scheduled state and V executed state at every stage and rejects when physical
  restore rows, executed row coverage, callback index, reasoning/visible ordering,
  guard decision, or completion does not match the scheduled shape.
- Required shape: `932 scheduled / 768 attached / 164 expected new input`
  (`768 + 164 = 932`, `768 = 6 * 128`). Fresh live attach executes 164 rows;
  parked tool-return replay executes 164 new rows plus 1 replay row = 165 rows.
- Forced faults: missing restore (0 physical rows), short restore (512 physical
  rows), checkpoint evicted during admission delay, abort before engine step,
  denied tool call, reasoning-only output, truncated length output, reseeded parked
  session, and changed prefix under the same session key.

## Assumptions

- Synthetic token IDs, page metadata, text fragments and logical monotonic clocks
  only; no tokenizer/model/network/GPU. Synthetic sessions never qualify a real run.
- H/V line references are read-only anchors; the C++ witness models the exact
  predicates/equations at those anchors in CPU code. Rust test binds real H public
  APIs and source anchors; it is delivered for coordinator compilation, not built here.

## Hypothesis vs rival

- H: binding physical restore + executed rows + callback/reasoning/visible/guard/
  completion stages rejects every injected fault while accepting the unchanged
  happy path, including the 932/768/164 cached replay shape.
- Rival: checking only `attached == 768` (or H `cache_hit_tokens == 768`) is enough.
  The witness includes this as the strongest competitor and asserts it accepts the
  fault cases while the bound witness rejects them.

## Minimal disproof / falsifier

The witness fails if any injected missing/short restore, eviction during delay,
abort, denied tool, reasoning-only or truncated output is accepted as successful
delivery; or if the attached-count-only competitor rejects any fault it is expected
to miss; or if the unchanged control (live attach or parked replay) is rejected; or
if a denied tool produces an execution event or the guard deadline is altered.

## Exactness / controls

- Exact integer token/page/row arithmetic only; no floats, no speed claim.
- Original unchanged control: live attach 932/768/164 and parked replay 932/768/164
  with valid restore and allowed tool receipt.
- Negative controls: missing/short restore, eviction delay, abort, denied tool,
  reasoning-only, truncated length, different prefix under same session.
- Edge control: non-granular attach (not multiple of 128) falls back to full prefill.
- Every compilation/run under lock/core 5, `ulimit -c 0 -f 16384`,
  `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d237/scratch`.

## Deliverables

`PLAN.md` (this file), `witness.cpp`, `run.sh`, `tool_return_binding.rs` (coordinator
compilation test), `REPORT.md`, `checksums.txt` (input hashes + artifact hashes).
Named next consumer: coordinator F, to measure real caller fields listed in REPORT.
