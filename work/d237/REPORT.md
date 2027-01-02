# D237 REPORT — bind the tool-return path to engine reuse and delivery

Lane F, critical. Private development study in `work/d237` of the isolated
checkout. No tracked edits, commits, model, tokenizer, network, GPU, HIP, Cargo,
or live run. Assigned lock/core 5. Coordinator F is the integration owner and
consumer.

## Decision

The actual tool-return path must qualify delivery on **physical engine reuse and
executed row coverage**, not on the metadata attach count
(`PrefixAttach.matched_tokens` / engine `out_matched_tokens`). A witness that
checks only `attached == 768` (or H `cache_hit_tokens == 768`) falsely accepts a
missing or short physical restore, an evicted checkpoint during admission delay,
an abort, a denied tool, reasoning-only output and length truncation. The bound
witness rejects all of them while accepting the unchanged live-attach and parked
replay controls with the exact `932 scheduled / 768 attached / 164 expected new
input` shape.

No approval or speed claim is made. Evidence level is L2 simulation plus L1
source-bound arithmetic; the Rust test is delivered for coordinator compilation
[Local workflow details omitted.]

## Inputs and manifests (all accessible, checked OK)

- `H` = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/control-plane`
- `V` = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`
- `Q/events.md`, `Q/mf1`, `Q/mf8`, `Q/d194`, `Q/a117`
- `(cd Q/{mf1,mf8,d194,a117} && sha256sum -c --quiet manifest.sha256)` all OK
  before and after the run. Source hashes are bound in `inputs.sha256`
  (17 entries: H/V anchors, Cargo.toml, events.md, four input manifests).

## Real-scope trace (source read, no live execution)

| Stage | H control-plane scope | V kernels scope | Witness event |
|---|---|---|---|
| Prefix lookup / attach metadata | `prefix.rs:873 acquire_for_key`, `prefix.rs:1468 PrefixHit`, `http.rs:508 acquire_hit`, `ffi.rs:2175 submit_async_inner`, `ffi.rs:3609-3687` | `engine.cpp:2556 hm_engine_attach_prefix_ex`, `prefix.cpp:704 find_prefix` | `prefix_lookup_sw`, `engine_prefix_lookup`, `engine_attach`, `attach_call` |
| Parked tool-return resume | `ffi.rs:3056 parked_matches`, `ffi.rs:3464 admit_pending` (`matched_prefix = parked.total_len`, `emitted_base = parked.emitted_total`) | live `SeqState` with `processed == history_end - 1` | `parked_lookup`, `parked_resume`, `resumed_engine_generation` |
| Actual physical restore | metadata only (`ffi.rs:2314 finish_result` reports `cache_hit_tokens = self.prefix_tokens`) | `engine.cpp:1728 step_plan_build` pins pending prefix; `forward.cpp:2790` calls `prefix.cpp:767 restore_prefix`; `prefix.cpp:754 share_prefix`; physical copies of page table/window/comp/draft | `restore_prefix` (expected and physical rows) |
| Scheduled vs executed rows | `ffi.rs:4277 run_prefill_batch` schedules `input_tokens[prefix_tokens..]`; `slot.pos = prefix_tokens + extra`; `FIRST_PREFILL` only when fresh; `total_prompt_tokens` only when fresh | `engine.cpp:1851-1855` parked/replay decision; `engine.cpp:1900-1950` row build; `forward.cpp:2865` history replay check; `forward.cpp:3294/3361` processed update | `scheduled_rows`, `plan_rows`, `executed_rows/new/replay/abs_pos` |
| Guarded tool receipt | `wire.rs:1047 build_armor_authority` excludes tool output; `http.rs:640 run_armor`, `http.rs:758 armor_gate`; tool events held in `pending_tool_events` until `http.rs:1894-1910` allow | no tool execution in V | `guard_decision`, `guarded_tool_receipt`, `tool_execution`, `tool_result_receipt`, `armor_authority_excludes_tool_result` |
| First engine callback | `ffi.rs:1793 batch_token_callback` validates step/slot/seq/index/flags; `ffi.rs:3819 apply_track` | `forward.cpp:2732 TokenSink::emit` (event index `s.emitted`, flags, step id) | `engine_callback`, `first_engine_callback` |
| First reasoning / first visible | `http.rs:1690 process_events` (`Reasoning` then `Content`; tool events pending); `wire.rs:1694-2120 OutputParser` | synthetic detokenized text from callback | `first_reasoning`, `first_visible_response`, `parser_*` |
| Successful completion | `http.rs:836 finish_reason_for`, `http.rs:1830 finalize`; `events.md`: truncated/reasoning-only caps cannot establish task success | `forward.cpp` terminal/eos and processed update | `completion`, `task_success` |

## Witness result — expected vs observed

Command: `bash work/d237/run.sh` (input hashes, manifests, compile and run under
lock/core 5, `ulimit -c 0 -f 16384`, `TMPDIR=work/d237/scratch`). Exit code 0.
Compiled with GCC 16.2.1 `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror
-fno-fast-math -ffp-contract=off`.

Observed (`observed.txt`):

```
PASS live_attach_control scheduled=932 attached=768 expected_new=164 physical=768 executed=164 replay=0 task_success=1
PASS parked_replay_control scheduled=932 attached=768 expected_new=164 physical=767 executed=165 replay=1 task_success=1
PASS missing_restore_rejected attached=768 physical=0 bound_accept=0 attached_only_accept=1
PASS short_restore_rejected attached=768 physical=512 bound_accept=0 attached_only_accept=1
PASS admission_delay_ok delay_ns=50000000 callback_after_attach_ns=51000000
PASS admission_delay_evicted_rejected attached=768 status_ok=0 bound_accept=0 attached_only_accept=1
PASS abort_rejected attached=768 callback=0 bound_accept=0 attached_only_accept=1
PASS denied_tool_no_execution tool_delivered=0 executions=0 guard_deadline_unchanged=1
PASS reseeded_session_ok attached=768 expected_new=164 seed=23 max_tokens_applied=20 visible_len=15
PASS different_prefix_same_session_rejected attached=0 expected_new=932 executed=932 bound_accept=1
PASS reasoning_only_rejected reasoning=1 visible=0 task_success=0 bound_accept=0
PASS truncated_length_rejected visible=1 task_success=0 bound_accept=0
PASS nongranular_attach_edge 767->0 932->0 768->768
ALL D237 WITNESS CONTROLS PASSED
```

### Exact shape and row accounting

- `932 scheduled = 768 attached + 164 expected new input` (`768 = 6 * 128`
  pages; `static_assert` in `witness.cpp`).
- **Live attach control** (`live_attach_control`): turn 1 prompt 832 captures a
  768-token checkpoint; turn 2 prompt 932 (832 + 4 emitted + 96 tool result)
  attaches 768, restores 768 physical rows, schedules and executes 164 new rows
  at abs positions 768..931, `replay_rows=0`, `executed_rows=164`.
- **Parked replay control** (`parked_replay_control`): turn 1 prompt 764 emits 4
  tokens -> parked `total_len=768`, engine `processed=767`,
  `history_end=768`; turn 2 prompt 932 resumes the parked sequence, attaches 768,
  schedules 164 new tokens, executes 1 replay row (abs 767) + 164 new rows =
  165 rows, `physical_kv_rows_before=767`. This binds the
  `engine.cpp:1851-1855` parked/replay rule and the difference between scheduled
  new input (164) and executed rows (165).
- **Missing/short physical restore**: attach metadata still reports 768 and H's
  `cache_hit_tokens` path still sees 768; physical restored rows are 0 or 512.
  The bound witness rejects (`bound_accept=0`); the attached-count-only
  competitor accepts (`attached_only_accept=1`). The witness deliberately models
  a silent restore bug (status OK with short physical rows) so the binding is not
  merely trusting the engine error status; real V `restore_prefix` also fails
  closed with `HM_ENGINE_E_HIP`/`HM_ENGINE_E_PROTOCOL` on copy or page-size drift.
- **Admission delay**: 50 ms delay after attach is included in caller clock
  (`callback_after_attach_ns=51000000`) and kept separate from engine time; with
  intact checkpoint the turn succeeds. Evicting the checkpoint during the delay
  fails closed (`status_ok=0`, `bound_accept=0`) while attached-only accepts.
- **Abort**: after attach metadata 768, before engine step, no callback, no
  reasoning/visible, no completion, no tool receipt/execution; bound rejects,
  attached-only accepts.
- **Denied tool**: `armor_final_decision(2, has_calls=true, verdict=SoftDeny,
  failure=0) == 0`; zero `guarded_tool_receipt`/`tool_execution`, guard timeout
  remains 2000 ms. Allowed tool receipt/execution appears only after allow.
- **Reseeded session**: same parked prefix (768), new seed 23; parked match is
  token-hash based, `apply_sampling` receives `emitted_base=4` and
  `max_tokens=4+16=20`, output changes to `reseeded answer`; bound accepts.
- **Different prefix under same session key**: parked hash mismatch, old 768 is
  not reused, old sequence is orphan-cancelled; fallback attaches only matching
  640-token checkpoint and executes 292 new rows; bound accepts.
- **Reasoning-only / truncated length**: callbacks and reasoning happen, but no
  visible answer or `finish_reason=length`; `task_success=0`, bound rejects,
  attached-only accepts. Matches `events.md` rule.
- **Non-granular attach edge**: H `ffi.rs:3681` check rejects matched 767 or
  matched == input_len (falls back to full prefill), keeps 768.

## What F must measure from a real caller (exact contract)

All timestamps must be captured in one caller monotonic domain (never subtract
across engine/rank clocks; cross-clock handoffs are causal edges only):

1. **Ingress**: request body receipt, authenticated user/scope, prompt token
   length (scheduled = 932 in this shape), tool-result receipt time and ingest
   time into the next turn prompt.
2. **Prefix metadata**: H software `PrefixHit.matched_tokens`/`cache_hit_tokens`
   and `page_ids.len()`; engine `hm_engine_attach_prefix_ex` `out_matched_tokens`;
   parked session `parked.total_len`, `emitted_total`, and match/mismatch result.
   Record these separately from physical restore.
3. **Physical restore (required new engine-side measurement)**: for live attach,
   from `V prefix.cpp:767 restore_prefix` / `forward_execute` record expected
   prefix rows (`cp.pages.size() * 128`), copied page-table/window/comp/draft
   rows, copy status, and `s.processed` before the step. For parked resume,
   record engine `processed`, `history_end`, and whether the replay row was
   consumed. H has no API returning restored rows today, so F must obtain this
   from engine instrumentation or a shadow harness; **do not infer it from the
   attached count**.
4. **Scheduled vs executed rows**: H `input_len`, `prefix_tokens`, `total`,
   `slot.pos`, `slot.flags` (`FIRST_PREFILL`/`LAST_CHUNK`/`EMIT`),
   `slot.total_prompt_tokens`; engine plan row count, min/max abs_pos, replay
   row count, executed new-row count, `s.processed` after step. Required
   identities:
   - `scheduled == attached + expected_new` (`932 == 768 + 164`);
   - live attach: `physical_restored_rows == attached`,
     `executed_new == expected_new`, `executed_total == expected_new`,
     `first_new_abs_pos == attached`;
   - parked replay: `physical_kv_rows_before == attached - 1`,
     `replay_rows == 1`, `executed_new == expected_new`,
     `executed_total == expected_new + 1`, first row abs_pos == attached - 1.
5. **Guard and tool receipt**: guard decision code/time, `armor_gate_timeout`
   observed unchanged, whether tool call was delivered (`guarded_tool_receipt`)
   and executed (`tool_execution`). A denied tool must have zero delivery and
   zero execution. Tool result content must never enter `ArmorAuthority`
   (`wire.rs:1047`). Do not mutate the guard deadline or shorten timeout.
6. **Delivery stages**: first engine callback (H `batch_token_callback` accepted,
   event index relative to `emitted_base` contiguous, slot/seq/step match), first
   reasoning chunk, first visible content/tool-call chunk, finish/usage/DONE and
   completion time. Check `first_callback <= first_reasoning <= first_visible <=
   completion` and measure admission delay separately (idle/wait vs engine active).
7. **Success gate**: status OK, parser finished, armor allowed, `finish_reason ==
   stop`, non-empty visible answer for final task success (or validated tool call
   for an intermediate turn that is followed by a tool-return turn). Reasoning-only
   caps and `finish_reason == length` are not task success. For rolling delivery,
   apply `events.md` rules (≥40 committed tok/s and ≥400 tokens in every complete
   rolling 10 s of active decode, actual delivery times, stalls/censoring).
8. **Fault/edge controls on the real caller**: missing/short physical restore
   (instrumented fault or shadow harness), checkpoint eviction during admission
   delay, abort before engine step, denied tool (must never execute), reseeded
   session (new seed/step identity, prefix reuse allowed), changed prefix under
   the same session key (must not reuse old prefix). Do not run these on a real
   model; use the offline witness until coordinator authorization.

## Cost and uncertainty

- Compile + run: sub-second CPU, tiny memory; no binaries retained by `run.sh`.
- Synthetic clocks: live attach turn 2 shows 1 ms synthetic step; parked replay
  shows 1 ms prefill + 3×0.5 ms decode; admission delay test shows 50 ms caller
  delay + 1 ms step = 51 ms to first callback. These are logical fixture times,
  **not speed measurements**.
- No native arithmetic, tokenizer, model, GPU, HIP, network, weights, or real
  workload was used. Synthetic sessions never qualify a real run.
- Rust test `tool_return_binding.rs` was written against H public APIs and source
  anchors but **not compiled/run** in this assignment; status NOT VERIFIED until
  coordinator compiles it in the control-plane crate.
- H/V line anchors were read from the pinned inputs; V physical restore rows are
  not exposed by the current public C ABI, so real caller measurement needs
  instrumentation or a shadow harness as stated above.

## Negative and edge controls / mutation check

- Bound check is load-bearing: removing the physical-row checks in
  `bound_accept` makes the witness fail with `FAIL bound witness rejects fault`
  (exit 1) on the missing/short restore controls.
- Attached-count-only competitor is explicitly asserted to accept every fault
  where attached metadata remains 768; this is the strongest relevant competitor.
- Allowed tool receipt/execution is checked to occur once only after armor
  allow; denied tool has zero receipt/execution events; abort has zero tool
  events; guard deadline remains 2000 ms.
- Non-granular attach edge and different-prefix-same-session edge pass.
- Original unchanged controls (live attach, parked replay) pass both bound and
  attached-only checks.

## Gaps / what was not done

- Did not compile or run the Rust test (no Cargo/Rust builds in this role).
- Did not build or run HIP/engine binaries; witness is CPU source-bound model.
- Did not measure real caller latency, throughput, rolling delivery, native
  parity, or task success on a model; no speed or qualification claim.
[Local workflow details omitted.]
- Did not execute any denied tool or change guard deadline/timeout.

## Integration and named next test for coordinator F

Deliverables are in `work/d237`:

- `witness.cpp` — minimal offline paired state witness (H + V state model).
- `run.sh` — verifies input hashes/manifests, compiles and runs under lock/core 5.
- `tool_return_binding.rs` — source-bound Rust test for `control-plane/tests/`
  (coordinator compilation; tests PrefixCache 932/768/164 metadata, OutputParser
  ordering/tool events, SessionHasher seed-independence, armor denial, FFI
  constants/layout, and H source anchors).
- `inputs.sha256`, `observed.txt`, `checksums.txt`, `PLAN.md`, `REPORT.md`.

Named next test (coordinator F): compile and run `tool_return_binding.rs` in the
H control-plane crate; then run one authorized real-caller paired tool-return
session through H/V with engine-side instrumentation recording physical restore
rows, plan rows/abs_pos, callback index base, first reasoning/visible times,
guard decision and completion. Use the identities in "What F must measure" as
the acceptance gate; reject any result whose only cache evidence is the attached
count. Keep original behavior and fail closed on any missing/short restore.
