# C04 REPORT — tool-return pre-token work and exact prefix reuse

Lane: CPU 7. Level: **L2 (simulation on a synthetic CPU model)**. Nothing here is a
hardware measurement and no number below may be quoted as tok/s or as a speedup.
[Local workflow details omitted.]

Command (one core, deterministic):

    cd work/c04 && taskset -c 7 python3 c04_run.py --json c04_results.json

Result: **45/45 checks pass**, and a mutation test (exactness predicate removed)
turns the control check red, so the checker discriminates rather than passing
vacuously.

| artifact | bytes | sha256 |
|---|---:|---|
| `PLAN.md` | 6616 | 43df27fbc66ce8c1ac1932cb44488e4f6fa3c2a4ce746cc9301d2c8f4786af6a |
| `c04_core.py` | 22175 | effb0873d80d014882705cb083193ed15d4a77766bbfeec351e5bdd3d599f603 |
| `c04_cache.py` | 29535 | 74656a9698a5d1edfc4cc00cd9d8d03e168fbecac4c33139ff0bc48d82f836d1 |
| `c04_run.py` | 30756 | 909d9d1cb24a02e59ec7f28db18a0d5552d6a903eb617096fae1541a577d3ea9 |
| `c04_results.json` | 12426 | 9675a38a36542660a252f525f47c34495facbf2008fa3a6b6025f3a9a2c36a6c |

---

## 1. Headline

1. **Exact reuse through the real tool-call/result framing is achievable, but it
   is conditional on the shape of the tool arguments and on client behaviour.**
   Five of twelve realistic variants reuse exactly; seven do not. Every failure is
   deterministic and traceable to a specific line, not to bad luck.
2. **The tool-return path re-prefills the whole assistant turn today.** The
   gateway publishes a checkpoint at *prompt* tokens only
   (http.rs:1218 and :1425 pass `plan.tokens`), and the v7b backend captures
   prefix slots only during prefill (forward.cpp:2794 iterates `kind != 1`).
   Nothing anywhere checkpoints prompt+generated. gufo, a public engine with the
   same problem, explicitly keeps the finished request's frontier "including
   generated tokens" — HaloMesh does not.
3. **A parked session removes that cost, but it is opt-in and it is the only
   mechanism that does.** `parked_matches` (ffi.rs:3075) resumes at
   `total_len = input_len + generated`, so the tool return prefills
   `1 replay token + the tool result`.
4. **The warm-pin API that exists to protect a checkpoint across a tool round
   trip is never called from the serving path.** `pin_warm`/`release_warm`
   (prefix.rs:988/1028) are implemented and unit-tested, and appear nowhere in
   `http.rs`, `scheduler.rs` or `ffi.rs`. A checkpoint is therefore evictable
   for the entire duration of the tool round trip; the model shows the tool
   return then falls back to a cold prefill.

---

## 2. The pre-token path, as it actually runs

`chat_completions` (http.rs:1028) before the first token:

| # | step | source |
|---|---|---|
| 1 | `authenticate` | http.rs:353 |
| 2 | `read_body` + `serde_json::from_slice` | http.rs:1035 |
| 3 | `TraceCapture` — **a second full parse of the same body** plus `plan.tokens.clone()` | http.rs:1060-1090 |
| 4 | `build_prompt` — rebuild the canonical string and **re-tokenize every token of the conversation** | wire.rs:1076 |
| 5 | `observe_prefix_divergence` — up to 256 BLAKE3 page digests **under the global cache mutex** | prefix.rs:318 |
| 6 | `DsmlTemplatePlan::build` — tokenizes markers, only needed at the first draft step | template.rs:31 |
| 7 | `acquire_or_coalesce` → `acquire_for_key`; on a miss, `prefix_digest` over **all** tokens | http.rs:931, prefix.rs:851 |
| 8 | scheduler → `parked_matches` → `restore_prefix` or fresh sequence | ffi.rs:3075, prefix.cpp:763 |

Backend constants: `kWindow = 128`, `kPrefixSlots = 128`, `kPrefixTargets = 8`,
`prefix_target(count) = ((count-1)/128)*128` (runtime_internal.hpp:56/483/575).
The gateway fills `prefix_boundaries` from `system_tools_page` alone
(wire.rs:1595), so `select_cuts` normally yields at most one extra cut.

**The two caches disagree by one page.** For a page-aligned prompt of 409,600
tokens the gateway checkpoint covers all 409,600, but the backend's capture
target is 409,472, because `prefix_target` needs a strictly larger count. The
model reproduces this as a 128-token gap on every path. The gateway's
`PrefixAttach.matched_tokens` is only a pre-estimate: `attach_prefix_ex`
overrides it with the backend's own match (ffi.rs:3701).

---

## 3. Which pre-token tasks can be removed or deferred

| id | task | verdict | why |
|---|---|---|---|
| R1 | second full JSON parse for `TraceCapture` | **removable** | only builds a trace payload; the parsed `request` is already in hand. Only costs anything when a trace sink is configured. |
| R2 | `plan.tokens.clone()` for `TraceCapture` | **removable** | same reason; share the vector instead of copying 1.6 MB. |
| R3 | `observe_prefix_divergence` | **deferrable** | telemetry only (`record_prefix_lookup`, `x-halomesh-prefix-first-diff-page`). No token depends on it, yet it runs under the cache mutex before submit. |
| R4 | `prefix_digest` over all tokens on a coalesce miss | **removable with a bounded digest** | a waiter re-checks `acquire_hit` with its own tokens, so a collision is safe and only costs a bounded wait. |
| R5 | re-tokenizing the stable prefix | **removable with a redesign** | replace the token-level proof with a byte-level proof over the canonical prompt prefix plus a splice of cached ids. The parked path still needs `input_tokens` today, so this is a design change, not a flag. |
| R6 | `DsmlTemplatePlan::build` | **deferrable** | only needed at the first draft step. |
| R7 | `publish_checkpoint` | **deferrable** | runs after generation but takes the cache lock, clones every page's tokens and hashes each page; move it after the response is flushed. |
| R8 | re-prefilling the assistant tool-call turn | **not removable today** | needs a frontier checkpoint at prompt+generated, which does not exist in v3d/v7b. |

Measured on this core, at a 409,600-token shape (model values, L2):

| quantity | measured |
|---|---:|
| body parse (814,792 B, 601 messages) | 0.6 ms |
| extra cost of parsing it twice (R1) | 0.6 ms |
| token vector copy (R2) | 0.3 ms |
| 256 page digests (R3) | 2.1 ms |
| blake2b over 1.66 MB of token bytes | 2.2 ms (≈740 MB/s) |
| model tokenizer over 200 KB | 163 ms (≈486k tok/s) |

The tokenizer row is the largest candidate by far and it is **not** the real
tokenizer: it is a longest-match stand-in. The real cost of tokenizing 409,600
tokens on the tool-return path is **unmeasured** and is the single biggest open
number in this lane. I am not going to guess it.

---

## 4. Exact reuse through real framing — proven and refuted

The model reproduces wire.rs byte for byte and then asks the only question that
matters: are the first `total_len` tokens of the tool-return prompt identical to
prompt+generated?

| variant | text identical | tokens identical | parked reuse |
|---|---|---|---|
| canonical | yes | yes | **yes** |
| two tool calls | yes | yes | **yes** |
| non-string integer `42` | yes | yes | **yes** |
| string param containing quotes and `<` | yes | yes | **yes** |
| model emits 3 newlines before the calls block | yes | yes | **yes** |
| non-string array `[true,false]` | no | no | no |
| non-string object `{"a":1}` | no | no | no |
| non-string padded number `0.10` | no | no | no |
| model emits 1 newline before the calls block | no | no | no |
| client drops `reasoning_content` | no | no | no |
| client re-serializes `arguments` | no | no | no |
| client drops `tool_calls` | no | no | no |

Three mechanisms decide this, all read from source:

1. **The parser preserves non-string parameter text verbatim** (wire.rs:2007-2012:
   `serde_json::from_str` validates, then `trimmed.to_owned()` keeps the raw
   text). **The renderer does not**: `to_json` re-serializes with Python-style
   `", "` and `": "` separators (wire.rs:452/465). So `[true,false]` comes back
   as `[true, false]`, `{"a":1}` as `{"a": 1}`, and `0.10` as `0.1`. String
   parameters survive because they are rendered raw.
2. **The parser strips exactly one trailing `"\n\n"` before the calls marker**
   (wire.rs:1852-1856), because `build_prompt` re-adds it. That single trim is
   what makes the canonical round trip byte-exact, and it makes 3 newlines exact
   too — but a single newline is not repaired, and no amount of reuse logic can
   hide that.
3. **`serde_json` is built with `preserve_order`** (Cargo.toml:24), so argument
   key order survives the round trip. This is load-bearing: with sorted keys the
   canonical case would break as soon as a tool has two parameters.

Correction made during the work, from evidence rather than assumption: my first
draft treated `<think>`, `` and `｜DSML｜` as ordinary text. The read-only
parity fixture shows they are single added-token ids
(`"<think>reason<｜DSML｜ calls>"` → `[128821, 86512, 128822, 30, 128825, 10699, 32]`),
so those boundaries are merge-proof in the real tokenizer. The model was fixed
before any result was reported.

---

## 5. True cold / warm / tool return, kept separate

At the brief's 409,600-token shape, tokens that must be prefilled:

| assistant turn | tool result | cold | warm prefix path | parked tool return |
|---:|---:|---:|---:|---:|
| 200 | 300 | 410,100 | 628 | 301 |
| 2,000 | 500 | 412,100 | 2,628 | 501 |
| 20,000 | 2,000 | 431,600 | 22,128 | 2,001 |

The warm prefix path is `(L_prev − restore_pos) + assistant + tool result`, where
the first term is 1..128 tokens. The parked path is `1 + tool result`. The gap is
the assistant turn, and it grows with reasoning length — which is exactly the
shape a coding agent produces.

Restoring a 409,600-token prefix moves **3,150,336 bytes** (3,200 page-table
entries + 2,703,360 window ring + 24,576 compressor + 409,600 DFly drafter state).
The `share_prefix` tail (up to 32,768 tokens) is re-appended as **history only**
(prefix.cpp:750-760); it is not KV rows and costs no prefill.

---

## 6. Correctness checks (all verified, all in the model)

- **page boundary** — `token_len` is always a multiple of 128 and `tail_len` is the
  remainder; `restore_prefix` refuses an unaligned `slot.pos` and refuses an
  already-processed sequence; the backend target sits one page below a
  page-aligned prompt.
- **namespace separation** — a different owner, model or tokenizer hash never sees
  a checkpoint; backend slots are scope-keyed; `page_access_allowed` also checks
  the owner bits inside the page id.
- **authorization** — a revoked key raises `AccessDenied`; `dispatch_gate` refuses
  a cross-user dispatch and a revoked key; `parked_matches` refuses a different
  `owner_key_id`, a changed `armor_enabled`, a different scope, and a request that
  is not strictly longer than the parked prefix.
- **invalidation** — a purge keeps a leased checkpoint, fences new leases and
  blocks inserts; the last lease drop reclaims; an outstanding hold keeps the
  fence armed even when nothing is left, and only `finish_purge_user` clears it.
- **suffix work** — the 32,768-token tail is history, the replay token is one row,
  and the page chain covers exactly the aligned prefix.
- **cancellation** — a cancelled turn publishes no checkpoint and parks nothing; a
  parked entry whose prefix was edited is refused, while a pure append is accepted.
- **eviction across a tool round trip** — the checkpoint is evictable while the
  tool runs, and the tool return then has nothing to reuse.

---

## 7. Framing safety (negative finding, and it is a real one)

`reject_literal_image_token` (wire.rs:541-548) rejects **only** the image token.
No equivalent guard exists for `<｜Assistant｜>`, `<｜end▁of▁sentence｜>` or
`<｜User｜>`. The model confirms that a tool result containing those strings places
**real special tokens** into the prompt (2 `<｜Assistant｜>` tokens where the
conversation has 1). Tool output is attacker-influenced in exactly the workloads
this engine targets. I am reporting this as an observation from the source and the
model, not as an approved fix.

---

## 8. Public sources read (local snapshots, read-only, not executed)

- **gufo** `cc8a9bf5b535a0092a792d7c1238849bcbdcc888` — `docs/cache.md`: "the
  session that answered it still holds its state, including the tokens it
  generated, so nothing needs restoring"; "Clients usually drop the model's
  reasoning ... Gufo expects this and keeps a checkpoint before each answer";
  "Finished requests retain their exact executed frontier ... including generated
  tokens"; `cache_miss_reason` diagnostics. Directly comparable to this lane;
  gufo keeps **both** the pre-answer checkpoint and the generated frontier, v3d
  keeps only the first.
- **FreeToken** `36ef113b9733b5b7464d7fdcf4b01a43e7b22fd6` — `docs/models.md:205`:
  a prompt resumes "at the end of a finished request, or at a tool-call anchor
  (`--enable-special-token-ckpt`)"; each such point holds 1,040 window tokens and
  19 convolution rows (174 MiB). Independent evidence that anchoring at a tool
  call is a shipped mechanism, with a per-anchor cost.
- **lemonade** `f3fbf79f1a9b597130554910b369d8959c749987` — `docs/guide/telemetry.md:211`
  reports `cached_tokens` and `ttft_ms` per request, and :326-333 takes a session id
  from the body or headers. A gateway can carry the session id and report reuse
  without owning a cache; HaloMesh's `x-halomesh-prefix-first-diff-page` is a
  non-standard substitute for the same signal.

---

## 9. Limitations, stated plainly

- **L2 only.** No hardware, no engine, no real tokenizer. Nothing here qualifies
  as an improvement.
- The synthetic tokenizer is **3.8x coarser** than the real one (11.91 vs 3.164
  bytes/token on the parity fixture). This affects token *counts* in the framing
  experiments, not the identity verdicts and not the page arithmetic, which uses
  explicit token counts.
- Hashes are blake2b standing in for BLAKE3; only equality matters to every
  decision in the model.
- The measured cost rows are Python on one core. They bound *relative* work, not
  the gateway's real latency.
- The multimodal parked path is not modelled (`parked_matches` returns a refusal
  for it rather than guessing).
- `kMtpStages` was not resolved, so the MTP drafter restore size is unverified;
  the DFly path is the modelled one.

## 10. What a blind reviewer should do

Re-derive the framing rules from `wire.rs` independently and check the twelve
variants; check that `publish_checkpoint` receives `plan.tokens` and not
prompt+generated; grep for `pin_warm` outside `prefix.rs` and its tests; and
confirm that removing the state-hash check turns the control red (it does).

**No self-approval.** Nothing here is ready to build. The independent review gate
in `ops/AGENTS.md` has not been run, no cluster node was touched, and the two
design changes with real upside (a frontier checkpoint and a byte-level prefix
proof) are proposals, not results.
