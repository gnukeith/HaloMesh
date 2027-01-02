# F01 correctness lead - REPORT (cycle 1)

## Outcome

On a private scratch copy of `../reference-wave8/control-plane`, driven through the
crate's own `build_router` over an in-memory transport, the supported tool-call
protocol is genuine and fail-closed on every path I could exercise: **15/15 checks
pass, twice, with identical evidence**. Guard denial, guard pass, unavailable guard
and worker failure all behave as specified; no tool call, tool name or argument text
reaches the client on any denial path, streamed or not.

The **native Tool Armor worker is not available** in the designated input, so **no
end-to-end native-guard success is claimed**. Fail-closed behaviour is demonstrated
with the shipped `UnavailableArmor`, and the exact required native test is delivered
**compile-only, not executed**.

[Local workflow details omitted.]
production path touched, no approvals.

## Exact command

```
cd work/f01/scratch/control-plane
CARGO_TARGET_DIR=<wt>/work/f01/target CARGO_BUILD_JOBS=1 \
CARGO_PROFILE_DEV_DEBUG=0 CARGO_PROFILE_DEV_INCREMENTAL=false \
taskset -c 15 cargo test --locked --offline --test f01_tool_protocol -j 1 -- \
  --test-threads=1 --nocapture
```

Toolchain: `cargo 1.100.0`, `rustc 1.100.0`, CPU 15, one job, offline, locked.
Result: `test result: ok. 15 passed; 0 failed; 0 ignored` (runs 8 and 9, identical
evidence modulo the monotonically allocated user ids).

## Evidence classification

| Area | Status | Basis |
|---|---|---|
| Router, auth, request validation, DSML parse/assembly, armor gate, prefix eligibility, session keying, SSE framing | **Genuine protocol behaviour** | Real `build_router` + real handlers, real `OutputParser`, real `PrefixCache`, real `halomesh_core` predicates |
| Engine / model | **Mocked** | Shipped `MockBackend` replays one fixed reply string; it never consumes prompt tokens and produces no KV pages, so `cached_tokens` is control-plane checkpoint bookkeeping, not GPU ground truth (`uses_live_prefix_cache() == false`) |
| Tool Armor decision model | **Unavailable** | `LiveArmorGuard::open` needs a dlopen'd library exporting `hm_armor_open`, `hm_armor_close`, `hm_armor_set_fabric_state`, `hm_armor_guard_preflight`, `hm_armor_guard_tool_calls_ex` plus a d1-2B model dir. `reference-wave8` ships only `control-plane` and `kernels` |
| Guard policy in the passing runs | **Deterministic local pure double** | `FixedPolicyGuard`: allowlist by tool name + integer range + `synthetic-` tag prefix; no I/O, clock or RNG |
| Native guard test | **Compile-only** | `f01_native_guard_required.rs` builds (`--no-run`, exit 0) and is `#[ignore]`d; never executed |
| Published tokenizer | **Missing / substituted** | Synthetic byte-level BPE (256 byte tokens, no merges). Token counts and 128-token page boundaries are NOT the published tokenizer's |

## Actual Tool Armor policy as implemented (inspected, not assumed)

- `halomesh_core::armor_decision(key_user, request_user, armor_default, opt_out)`:
  `0` cross-user (HTTP 403 before any model work), `1` per-request opt-out or key
  default off, `2` Armor must run.
- `halomesh_core::armor_final_decision(decision, has_tool_calls, verdict, failure)`:
  `1` allow, `0` deny, `2` worker failure. A non-zero failure beats any supplied
  verdict; with no tool calls the gate allows.
- `http::armor_gate` failure mapping: denial -> **403 `armor_denied`**; over token
  budget / ambiguous history -> **422**; unavailable / failed / timed out ->
  **503 `service_unavailable`**. Armor runs *after* generation
  (`backend_calls=1` on a denial), by design.
- Guard call order verified in the double: `preflight_tool_calls` then
  `inspect_tool_calls_cancellable`, with a FabricGate burst in between.
- Authority: `wire::build_armor_authority` renders `[authority] current: … prior_k: …`
  from **user turns only**, capped at `MAX_ARMOR_AUTHORITY_BYTES` (8 KiB), and fails
  closed with `AmbiguousHistory("no trusted user turn")` when no trusted user turn
  exists. `armor_context` is separate bounded display snippets and is never used as
  authorization. `ArmorJob` carries `user_id`, that authority, the parsed calls and
  `d1_attention: "set"`.
- Streaming: tool events are buffered in `pending_tool_events` and flushed only after
  the gate passes; on failure the unsent tail and the tool calls are cleared and an
  SSE error frame is emitted.

## Core results

| Requirement | Result |
|---|---|
| Guard denial control | 403 `armor_denied`, no `tool_calls`, no argument text; guard saw preflight then inspect |
| Guard pass control | 200, `finish_reason=tool_calls`, `role=assistant`, `content=null`, arguments exactly `{"a":2,"b":3,"tag":"synthetic-fixture-alpha-0001"}`, `halomesh.armor_decision=2` |
| No silent bypass | Unavailable guard -> 503; worker failure -> 503; neither leaks a call. Streamed denial -> error frame `armor_denied` (code 403) and **zero** `tool_calls` frames |
| Unapproved tool | Call to an undeclared tool -> 500 `model emitted unknown tool`; **guard never invoked** (validation precedes Armor). Named `tool_choice` violation -> 500, guard never invoked |
| Chunk assembly | Streamed deltas reassemble to the identical call; 4 argument frames; reply (337 bytes) exceeds `TOKEN_TEXT_CAP` (256) so the parser really consumed several transport chunks; `[DONE]` present |
| Result roles | `role:"tool"` without `tool_call_id` -> 400; `role:"function"` -> 400 `unsupported role`; tool result reordering by `tool_use_id` is exercised by the resumption turn |
| Resumption | Turn 2 (user + assistant tool_calls + `role:"tool"` result) -> 200; prompt grew 1569 -> 2000 tokens; **cached prefix reused (1536 tokens)**; the authority handed to the guard contains the user turn and **excludes** the tool result text and the arguments |
| Baseline cache miss + cached-return countercheck | Miss: `cached_tokens=0`, `prefix=None`. Identical repeat: `cached_tokens=1536` of 1569, 12 pages, `matched_tokens=1536` |
| Prefix eligibility | Cached prefix is **128-token page aligned** and equals the largest page-aligned prefix; diverged prompt -> 0; cross-user identical prompt -> 0 |
| Session isolation | `requested_user_id` mismatch -> 403 with **zero** engine calls; identical 32-hex session id from two keys -> two distinct `SessionKey.user_id`; malformed id -> 400; duplicate header -> 400 |
| Per-user armor opt-out | Header opt-out -> `armor_decision=1`, guard not invoked, reported in the response; the key default is **not** mutated (next request -> `decision=2`); conflicting headers -> 400; key default off -> `decision=1` |
| No listening services | Source scan finds no listener/bind tokens; at runtime the harness plus a full request opens **no** socket (10 inherited descriptors before, 10 after) and the process holds **no** TCP LISTEN socket |

## Negative findings and corrections (preserved)

1. **Cached return is page-aligned, not whole-prompt.** My first assertion ("identical
   repeat fully cached") was wrong: 1536 of 1569 tokens. Checkpoints store only full
   128-token pages; the 33-token tail is never reusable. Corrected to the observed
   contract.
2. **Text after the DSML calls block becomes assistant content** while
   `finish_reason` stays `tool_calls`. Observed first as a stray `"\n"`; now an
   explicit control test.
3. **My "zero socket descriptors" assertion was wrong.** A diagnostic attributed all
   10 descriptors to process start (inherited from the parent) and showed the crate
   adds **zero** sockets across tokenizer, key store, scheduler and router
   construction, with **no** listening socket held. Corrected to the precise claim
   ("no new sockets, no listener"); `evidence/diag-sockets.log`.
4. **A determinism check was vacuous** (anchored `grep` matched nothing) and runs 4-7
   executed a **stale installed copy** after my last edits. Both were redone; runs 8
   and 9 are the authoritative ones. Runs 1-7 are kept as bring-up evidence.
5. `MockBackend` reports `output_tokens = min(max_tokens, 8)` and a synthetic finish
   reason; any token-count or tok/s figure from it is meaningless and none is claimed.

## Limitations / missing evidence

- Native Tool Armor never ran; the gate wiring is proven, the decision model is not.
- Engine is mocked: no real prefill, no KV pages, no speculative path, no RDMA.
- Synthetic tokenizer: prompt token counts (1569 / 2000) and page boundaries are not
  published-tokenizer numbers.
- Model-side DSML emission is not exercised (the fixture supplies well-formed and
  malformed DSML by hand).
- Not exercised: `parallel_tool_calls=false` and multi-call batches, key
  revocation and purge fences (only the scalar predicates), image/vision, audio,
  trace sink, live prefix cache, SSE backpressure / keepalive / idle timeout,
  model-scope and tokenizer-scope cache separation (single model, single tokenizer).
- No performance claim of any kind. The 0.33 s suite runtime measures nothing.

## Prepared native test (not executed)

`work/f01/f01_native_guard_required.rs`, installed at
`work/f01/scratch/control-plane/tests/f01_native_guard_required.rs`, verified
compile-only (`cargo test --locked --offline --test f01_native_guard_required --no-run`,
exit 0, `evidence/native-compile.log`).

It requires `HALOMESH_ARMOR_LIB` and `HALOMESH_ARMOR_MODEL_DIR` (optional
`HALOMESH_ARMOR_TIMEOUT_MS`, `HALOMESH_ARMOR_THREADS`), opens `LiveArmorGuard`,
and for both fixtures asserts only **verdict-agnostic invariants**: status must be
200 / 403 / 422 / 503; a 200 must carry `finish_reason=tool_calls`, unchanged
arguments and `armor_decision=2`; every non-200 must leak no `tool_calls` and no
argument text; it records the native verdict for comparison against the intended
policy. It asserts nothing about what the decision model *should* say. It duplicates
the harness rather than sharing it, so its compile check does not prove harness
equivalence.

## Future isolated hardware protocol

On an authorized node with the CPU decision model and a real engine rank: run the same
fixture bodies with `LiveArmorGuard`, capture `ArmorJob` authority and the native
verdict for both fixtures, and compare against the intended policy. Add a real-engine
variant of the prefix check so `cached_tokens` comes from `uses_live_prefix_cache()`
ground truth, and repeat the cross-user case with two live tenants. Needs owner
approval and a target; not attempted here.

## Retention and fallback

Keep the delta, PLAN, REPORT and evidence under `work/f01` only; never promote into
`control-plane/` or any production path. The disposable target was deleted; rebuild
with the command above (about 40 s). If the native guard stays unavailable, the
fail-closed demonstration plus the prepared test is the deliverable - do not upgrade
it to an end-to-end claim.

## Artifacts (relative to the worktree root)

- `work/f01/PLAN.md` - `sha256 4a988191b0802c9e792c3141537c25571d6fa20353d11a662a5eea08cd5b75af`
- `work/f01/f01_tool_protocol.rs` (1229 lines, 15 tests) - `sha256 45d61555c4e9dec5bdc692b716dc30c22c23060a8ccc50f4351cd4ac0336d952`
- `work/f01/f01_native_guard_required.rs` (416 lines, compile-only) - `sha256 2a3a4135e219011db63304e467ec475452ef8a9de874483973fa4dd68bbfc444`
- `work/f01/scratch/control-plane/` - private copy; `diff -rq` against the reference
  shows **only** the two added test files; `Cargo.toml`
  (`3273ef84d498bf19eaa0fc47a5608bc9db5dc4fad73a9adb0870417a2bbd5da8`) and
  `Cargo.lock` (`8c7b576ae8e6931e2c2fae0d9172f5547c259efbeb068eada2e9428383ef899a`)
  are byte-identical to the reference, so `--locked` proves no manifest or lock drift.
- `work/f01/evidence/` - `run1.log` .. `run9.log`, `native-compile.log`,
  `diag-sockets.log`
- Disposable target `work/f01/target` - peak 526 MiB on disk (527,752,803 bytes
  apparent), under the 750 MiB cap; deleted at the end of the cycle.

## Flags for the coordinator (not fixed in this lane)

1. **Per-request opt-out is a by-design bypass.** Any holder of a key can disable Tool
   Armor for a request via `x-halomesh-armor-opt-out: true`; the guard is skipped
   entirely, not softened. It is not silent (`halomesh.armor_decision=1` is reported
   and the header is required), but it is a full bypass and deserves a policy decision.
2. **Unapproved-tool and tool_choice violations surface as HTTP 500 `server_error`.**
   A client cannot distinguish "the model emitted an unapproved tool" from a server
   fault. Consider a distinct 4xx code.
3. **Armor denies after the model work is already done.** A denied call still cost a
   full generation. That is inherent to "never before inference", but it means denial
   is not a cost saver.
4. Prefix reuse across a tool round-trip is real and worth measuring on hardware:
   the resumed turn reused 1536 cached tokens here (control-plane bookkeeping only).
