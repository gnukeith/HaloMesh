# F01 correctness lead - PLAN (cycle 1)

Lane: verify a genuine supported tool-call protocol on a private scratch copy of
`../reference-wave8/control-plane`, driven through its own in-process HTTP router
with a synthetic backend. CPU 15, one job, offline locked cargo, disposable target.

## Current full path / cost
Client -> `POST /v1/chat/completions` -> `build_router` -> `chat_completions`:
authenticate (hashed key, `key_admit`) -> armor opt-out header -> body -> `ChatRequest`
-> `resolve_max_tokens`/`resolve_sampling`/`resolve_format_options`/`validate_tool_choice`
-> `halomesh_core::armor_decision` (0 = cross-user 403) -> `build_prompt`
(role whitelist, `tool_call_id` requirement, tool_result reorder, `ArmorAuthority`)
-> prefix eligibility (`observe_prefix_divergence`, `acquire_or_coalesce` ->
`PrefixCache::acquire_for_key` + `halomesh_core::cache_entry_admit`/`purge_fence_blocks`)
-> scheduler -> `Backend` -> `OutputParser` (DSML tool calls) -> `validate_parsed_calls`
-> `armor_gate` (`armor_final_decision`) -> response or SSE chunks.
Cost of the path itself is irrelevant here: this lane measures *protocol truth*, not tok/s.

## Work to remove
Nothing in the engine. This lane only adds an out-of-tree test delta in a scratch
copy; no production path, no reference input, no manifest or lockfile change.

## Assumptions
1. The published tokenizer is not an authorized input, so a synthetic byte-level
   BPE `tokenizer.json` (256 byte tokens, no merges) stands in. It round-trips
   arbitrary UTF-8 exactly, so prompt tokens stay deterministic and meaningful,
   but token counts and 128-token page boundaries are NOT the published tokenizer's.
2. `MockBackend` replays a fixed reply string; it is a synthetic engine, not a model.
3. No native Tool Armor worker exists in the designated input (`LiveArmorGuard` needs
   a CPU decision-model shared library), so the guard is a deterministic local pure
   policy double plus the shipped `UnavailableArmor`.

## Conditional end-to-end opportunity and counterargument
If the delta shows the guard gate is genuinely fail-closed on every path, a real
deployment can rely on Tool Armor without a silent-bypass path. Counterargument:
a policy double proves the *gate wiring*, not the *decision model*; a native worker
could still return Allow for a call the intended policy denies.

## Minimal disproof
Any one of: (a) a tool call reaches the client while `armor_final_decision` != 1;
(b) `UnavailableArmor` yields a 2xx with `tool_calls`; (c) a cross-user prefix hit;
(d) streamed deltas that do not reassemble into the non-streamed call;
(e) a `role:"tool"` turn accepted without `tool_call_id`.

## Exactness
No weight, precision, sampling or distribution claim is made. The pure tool function
is integer addition over synthetic arguments; assertions are on protocol fields only.

## Independent validation
Every scenario has a paired control (deny vs pass, unavailable vs available,
miss vs hit, same-user vs cross-user, stream vs non-stream). Checksums of the delta
and of the untouched manifest/lockfile are recorded.

## Future isolated hardware protocol
Run the same delta against a real `LiveArmorGuard` and a real engine rank: same
fixture bodies, same assertions, plus `armor_decision`/`authority` capture from the
native worker. Requires an authorized target and a CPU decision-model build.

## Retention and fallback experiment
If the native guard is unavailable (expected), the delta must demonstrate fail-closed
behaviour and ship the exact required native test as a prepared, unexecuted artifact.
Fallback: keep the delta in `work/f01` only; never promote it into a production path.
