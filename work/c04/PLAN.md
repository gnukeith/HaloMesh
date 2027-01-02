# C04 PLAN — tool-return pre-token work and exact prefix reuse

Lane: CPU 7. Scope: v3d gateway prefix cache + v7b backend snapshots/restore + parked sessions,
as seen from the *tool result return* path. Read-only sources: `../reference-wave8`
(v3d control plane + v7b kernels), `../reference-v8` (not used; different gateway),
[Local workflow details omitted.]

## 1. Current full path (what actually runs before token 0 on a tool return)

Gateway `chat_completions` (control-plane/src/http.rs:1028) in order:

1. `authenticate` (:353) — header only.
2. `read_body` + `serde_json::from_slice` (:1035) — full body parse.
3. `TraceCapture` (:1060) — **second full `serde_json::from_slice(&body)`** plus
   `plan.tokens.clone()`, only when a trace sink is configured.
4. `build_prompt` (wire.rs:1076) — rebuild the whole canonical prompt string and
   **re-tokenize every token of the conversation**, then `encode_verified_boundaries`.
5. `observe_prefix_divergence` (prefix.rs:318) — up to 256 BLAKE3 page digests
   (DIVERGENCE_PAGE_CAP) taken **under the global prefix-cache mutex**; result is telemetry only
   (`record_prefix_lookup`, `x-halomesh-prefix-first-diff-page`).
6. `DsmlTemplatePlan::build` (template.rs:31) — tokenizes markers/continuations; only needed at
   the first draft step.
7. `acquire_or_coalesce` (:931) → `acquire_hit` (:508) → `acquire_for_key` (prefix.rs:851).
   On a miss it computes `prefix_digest(tokens,...)` over **all** tokens for the coalesce key.
8. scheduler submit → `ffi.rs` worker → `parked_matches` (ffi.rs:3075) → `restore_prefix`
   (kernels/runtime/src/prefix.cpp:763) or fresh sequence.

Backend: page granularity `kWindow = 128`; `prefix_target(count) = ((count-1)/128)*128`;
`kPrefixSlots = 128`; `kPrefixTargets = 8`; cuts come only from `prefix_boundaries`, which
`build_prompt` fills from `system_tools_page` alone (wire.rs:1595) — at most one extra cut.

## 2. Work that can be removed or deferred (candidates, to be measured)

| id | task | verdict to test |
|----|------|-----------------|
| R1 | second full JSON parse of the body for TraceCapture | removable (reuse parsed `request`, or parse off-path) |
| R2 | `plan.tokens.clone()` for TraceCapture | removable (share/Arc) |
| R3 | `observe_prefix_divergence` under the cache lock | deferrable — telemetry only, no token depends on it |
| R4 | `prefix_digest` over all tokens on a coalesce miss | removable/deferrable — waiter re-checks `acquire_hit` with its own tokens, so a bounded digest is safe but costs a bounded wait |
| R5 | **re-tokenizing the stable prefix on a tool return** | removable — replace with a byte-level proof over the canonical prompt prefix + splice cached ids |
| R6 | `DsmlTemplatePlan::build` | deferrable to first draft step |
| R7 | `publish_checkpoint` (page clones + per-page BLAKE3 + cache lock) | deferrable until after the response is flushed |
| R8 | re-prefilling the assistant tool-call message | removable only if a frontier checkpoint (prompt+generated) exists — **it does not** |

## 3. Assumptions

- The v3d gateway + v7b backend snapshots are the deployed shape; I read them as source of truth
  and do not run them.
- "Tool return" means an OpenAI-style follow-up whose `messages` end with the assistant
  `tool_calls` turn plus one or more `role:"tool"` results.
- The client echoes back what the gateway returned (`tool_calls_json` returns the parser's raw
  `arguments` string; `reasoning_content` is returned but clients often drop it).
- `serde_json` is built with `preserve_order`, so argument key order survives a round trip.

## 4. Conditional opportunity and counterargument

If a tool return can be served from a *frontier* checkpoint (prompt + generated tokens), the
prefill work on that turn drops from `(L mod 128) + |assistant| + |tool result|` to
`1 replay token + |tool result|`. At the brief's 409,600-token shape with a few-hundred-token
tool result, that is a large multiple on the tool-return TTFT.

Counterargument, and it is the reason this is only L2: exact reuse is only available when the
re-serialized assistant turn is **token-identical** to what the model emitted. I have already
found one deterministic break in the source: `build_prompt` renders non-string tool parameters
through `to_json` (Python-style `", "` / `": "` separators), while the parser preserves the
model's raw non-string text verbatim (wire.rs:2003-2012). `[true,false]` therefore comes back as
`[true, false]`. Any such difference fails `parked_matches` and falls back to re-prefilling the
whole assistant message. So the opportunity is conditional on the *shape of the tool arguments*,
not just on engineering.

## 5. Minimal disproof

A CPU model that (a) reproduces the exact framing of wire.rs, (b) reproduces the page/checkpoint
arithmetic of prefix.rs and prefix.cpp, and (c) feeds it adversarial but realistic tool returns.
If exact reuse survives every realistic variant, R8/R5 are worth prototyping. If it fails on
ordinary tool calls (non-string arguments, dropped reasoning, client re-serialization), the
frontier checkpoint is worth much less than it looks, and the honest answer is "fix the
serializer first".

## 6. Exactness

Every claim is about token identity and byte counts, not about model quality. The model must
never emit a token that the reference path would not emit: it only decides *how many* tokens must
be prefilled and *whether* a cached state is admissible, using the same predicates the real code
uses (owner/model/tokenizer/image fingerprint, `owner_key_id`, `armor_enabled`, purge fence,
page alignment, `prefix_len < input_len`, rolling state hash).

## 7. Independent validation

The model ships a control: a deliberately wrong variant (reuse without the exactness predicate)
must be caught by the checker. Each reported number is reproducible by re-running one command on
one core. Reviewer (independent reviewer) is not available to me; I record what a blind reviewer would need.

## 8. Future isolated hardware protocol

Only after an independent review: measure on one node (a) time from tool-result arrival to
engine submit with and without R1-R7, (b) tokens prefilled on a real tool return with and without
a frontier checkpoint. Not authorized here.

## 9. Retention and fallback

The model's outputs are small and regenerable; scratch stays under `work/c04/`. If the exactness
predicate fails, the fallback is the existing prefix path (checkpoint at prompt tokens), which is
already what v3d does and what gufo documents as "a checkpoint before each answer".
