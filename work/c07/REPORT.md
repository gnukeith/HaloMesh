# C07 REPORT - Committed Frontier Ledger (CFL)

Lane C07. Read-only sources: `../reference-wave8` (v3d control plane + v7b kernels);
Gufo at `cycle/upstream/gufo`, revision `cc8a9bf5b535a0092a792d7c1238849bcbdcc888`,
read without executing. No network, no devices, no approvals, no cargo.

## 1. Outcome

A narrowly scoped control-plane state machine exists, is tested, and every guard in it
is proven load-bearing. It does **not** deliver 3x decode or 3x prefill, and it is not
claimed to. Its measured effect in the synthetic model is that a continuation which
would otherwise fall back to a prompt-end checkpoint attaches 384 tokens deeper out of
900 (section 6). Evidence level: L1 math, L2 simulation, L3 host prototype. Nothing here
is an L6 result.

## 2. What already exists, so nothing is duplicated

Checked first, as required. reference-wave8 already has two reuse mechanisms:

- **Session parking.** `control-plane/src/ffi.rs:3153-3231` (`park_seq`) keeps the live
  engine sequence and records `total_len = input_len + count`, `emitted_total`, a rolling
  BLAKE3 `state_hash`, `owner_key_id` and `armor_enabled`. `ffi.rs:3075-3151`
  (`parked_matches`) admits a continuation only when `request.input_tokens[..total_len]`
  hashes exactly to `parked.state_hash`. `kernels/runtime/src/engine.cpp:1748-1768`
  resumes by replaying the single pending emitted token into KV and prefilling the delta.
  This already covers prompt **plus** committed assistant tokens, at token granularity,
  for a live parked sequence.
- **Page-aligned prefix checkpoints.** `kernels/runtime/src/forward.cpp:2793-2820` chains
  a SHA-256 page digest and captures a checkpoint **only inside prefill runs**
  (`kind != 1` is skipped) and only at `end <= seq.prefix_end`, `end % kWindow == 0`.
  `prefix.cpp:718-761` requires `cp.token_end == cp.pages.size() * kWindow`.
  `control-plane/src/wire.rs:1593-1598` supplies exactly one boundary today: the
  page-aligned system/tools boundary.

The ledger therefore adds nothing on the parked path. `Ledger::hold` returns `None`
whenever parking already matches (`parked_hit`), and the test
`hold_defers_to_the_existing_session_parking_path` pins that.

## 3. The gap, and the loss paths that reach it

Parking covers prompt plus assistant tokens only while the parked sequence survives.
Every one of these drops to a checkpoint that stops at prompt end:

| Loss path | Evidence |
| --- | --- |
| Tool latency at or above the TTL | `session.rs:117` `DEFAULT_SESSION_TTL_SECS = 300`; `ffi.rs:2872-2887` expires on `now - last_used >= ttl`, and `last_used` is set once at park (`ffi.rs:3227`) |
| Parked capacity eviction | `ffi.rs:3198-3211`, LRU at `session_max_parked`, default 128 |
| No session header | `http.rs:410-432` returns `None`, so `park_on_finish` is false |
| Key rotation | `ffi.rs:3084` `parked.owner_key_id != owner_key_id` |
| Armor opt-out toggled | `ffi.rs:3085` `parked.armor_enabled != request.armor_enabled` |
| Armor denial | `ffi.rs:1374-1377`, `5003` `discard_parked_session` |
| Revocation | `ffi.rs:2889-2905` `purge_parked_user` |
| Non-canonical re-render | `ffi.rs:3091-3095` exact hash over a freshly tokenized prefix |

That last one is structural, not incidental: `control-plane/src/wire.rs:1560-1578`
**re-renders the message list and re-tokenizes it**. The native token IDs the engine
emitted last turn are never spliced in, so the parked hash can only match when
`encode(render(messages))` reproduces the native IDs exactly.

## 4. The state machine

One record per `(user_id, key_id, scope, tokenizer, conversation)`. It owns one quantity
the engine does not have, the **committed frontier**:

    F = floor(min(processed, published) / 128) * 128

`processed` is the KV row count (`state.processed` in `hm_runtime_parked_state_t`),
`published` is the count of tokens the sink actually accepted. States: `Building`,
`Committed`, `Held`, `Dead(Cancelled | Purged | Expired | Revoked | Superseded |
ArmorDenied)`. Transitions: `begin`, `note`, `seal`, `hold`, `release`, `cancel`,
`purge`, `revoke`, `expire`, `supersede`, `armor_denied`. A hold carries the record
generation it was taken against.

Two digests per committed page, 64 bytes total: a token chain mirroring
`prefix.cpp:693-698` (`SHA256(prev || 128 LE token ids)`) and a rendered-byte chain over
the engine detokenizer output. Both are recomputed from the continuation at hold time.

### Guards, each proven load-bearing

| Guard | Mutation | Oracle violations |
| --- | --- | --- |
| byte-exact native token IDs | `token_exact_off` | 3 |
| rendered prefix equality | `render_equal_off` | 13 |
| generation | `generation_off` | 4 |
| owner identity (scope, tokenizer) | `owner_off` | 4 |
| Tool Armor parity | `armor_off` | 4 |
| committed state before a hold | `committed_off` | 683 |
| cap by published tokens | `cap_published_off` | 520 |
| cap by KV rows | `cap_processed_off` | 486 |
| always leave a tail token | `tail_token_off` | 8 |
| never expire a held frontier | `expire_held_on` | 144 |
| scrub and never reuse a dead frontier | `revive_dead_on` | 3693 |
| revocation is terminal for a key | `revoke_reversible_on` | 3335 |
| no images on the prefix path | `allow_images_on` | 15 |

Strict policy: **0 violations** over 752 turns, 79 successful attaches and 1025 refusals.

### Two findings the harness forced out

1. **A real hole in my first draft.** The oracle reported `live_record_for_revoked_key`
   under the strict policy. A revoked key with no surviving record could begin a new
   frontier, because `begin` only inspected an existing record. Fixed by checking
   `revoked_keys` before any record lookup. This is the kind of bug the mutation harness
   exists to find, and it was found by the strict run, not by a mutation.
2. **Rendered-prefix equality is not redundant, but only barely.** With a deterministic
   detokenizer, byte-exact IDs imply rendered equality, so the render guard subsumes the
   token guard for every ordinary id change: `token_exact_off` alone produced 0 violations
   until the model gained two distinct native IDs that detokenize to identical bytes
   (opaque, added or byte-fallback tokens). That is the only input class where the
   byte-exact guard fires and the render guard does not. Both guards are kept: the token
   chain is the one the engine itself enforces through `find_prefix`, so keeping it means
   the control plane can refuse without touching the engine.

## 5. Post-rollback valid KV through the committed frontier only

There is no rollback ABI in reference-wave8. `kind == 3` cancels and resets
(`forward.cpp:2716-2719`); the only rollback is transactional inside one step
(`forward.cpp:3179-3209`). So the frontier is never reached by rewinding a live sequence.
It is reached by opening a **fresh** sequence attached at F, which is what
`hm_engine_attach_prefix_ex` already does (`engine.cpp:2462-2498`, and it requires the
sequence id to be absent). KV is then valid through exactly F and nothing beyond it.

`engine_slot_pressure_can_only_shallow_the_attach_never_deepen_it` fills all 128 prefix
slots with unrelated scopes and asserts `matched == 0 <= attach_at` and
`processed == 0`. The ledger frontier is an upper bound; the engine prefix index is the
authority. `divergence_never_attaches_past_the_first_differing_page` sweeps the divergence
position and asserts the engine never attaches past `floor(d / 128) * 128`.

## 6. Measured effect in the model

`reference_runtime_captures_nothing_past_prompt_end`: a 300-token prompt plus a
400-token assistant turn plus a 200-token tool result.

| Arm | Deepest checkpoint | Tokens re-prefilled |
| --- | --- | --- |
| reference-wave8 capture policy | 256 (prompt-end page) | 644 of 900 |
| proposed decode-time committed capture | 640 | 260 of 900 |

`gap_tokens=384 of 900`. Scale that honestly: with a 409,600-token prompt and a
600-token assistant turn, the committed frontier is at most about 512 tokens past the
prompt-end page, roughly 0.125 % of the prompt. Using the archived client measurement of
283.822 s for a cold 409,647-token first event (about 1,443 prompt tokens/s, an archived
observation, not a fresh measurement), 512 tokens is about 0.35 s. **This is not a 3x
lever and does not move the 409,600-token target.** Its value is that it converts a total
loss on the eight loss paths in section 3 into a partial loss.

## 7. Memory

`memory_accounting_uses_measured_constants`, at a 410,112-token committed frontier
(3,204 pages):

| Component | Bytes |
| --- | --- |
| Ledger page digests, 64 B per page | 205,056 |
| Engine host checkpoint (`cp.tail` 32,768 tokens + `cp.pages`) | 143,888 |
| One engine prefix slot, `prefix_bytes(true)` | 3,137,536 |
| KV pages, shared by refcount, **no new bytes** | 364,999,680 |

`pin_prefix` (`prefix.cpp:743-748`) refcounts pages the sequence already owns, so
deepening a checkpoint inside one sequence costs no KV page bytes. The scarce resource is
the 128-slot ceiling (`kPrefixSlots`, `runtime_internal.hpp:483`) and the 8-capture
per-run budget (`kPrefixTargets`, `:484`). `prefix_bytes(true)` is derived in
`cfl.rs` from `kSpecSnapWinBytes + kSpecSnapCompBytes + kPrefixDflyBytes`.

## 8. Minimal engine contract this needs

reference-wave8 cannot capture a checkpoint at an assistant-token page boundary, because
`forward.cpp:2794-2795` skips every non-prefill run and the page digest chain is only
advanced up to `prefix_end`. The prototype models both policies. The contract addition is:

1. advance the page digest chain at every page boundary during decode, not only up to
   `prefix_end`;
2. allow a capture at a page boundary reached during decode, only when
   `processed == history.end`, `processed % 128 == 0` and `processed <= published`, so no
   draft, rolled-back or unpublished token can enter a checkpoint;
3. keep `find_prefix`, `restore_prefix` and the `cp.token_end == pages * 128` invariant
   unchanged.

Item 2 is the safety-critical one: capture must happen after verification commits, never
on a speculative row.

## 9. Gufo comparison (read only, not executed)

Gufo already does the thing C07 proposes, and does more of it.

- `docs/cache.md:25-41`: checkpoints are positions; a request resumes from the longest
  checkpoint whose tokens are an exact prefix; hybrid recurrent state cannot be cut back.
  `:61-63`: it keeps a checkpoint before each answer, which is HaloMesh's prompt-end target.
- `docs/cache.md:133-137`: "Finished requests retain their exact executed frontier when
  the budgets allow it, including generated tokens"; two recent covered turn ends stay
  eligible as edit fallbacks; superseded history leaves before conversation frontiers.
- `src/runtime/cache/checkpoint.hpp:182-187`: `CheckpointPurpose { kPrompt, kGenerated,
  kGrid, kLearned }`.
- `src/serving/text/component_text_cache.cpp:3875-3916` and `:4018-4022`: the frontier
  capture runs when `live.size() > prompt.size()`, sets `generated_frontier = true`,
  `capture_tokens = live`, `purpose = kContinuation`, synchronously when another entry is
  busy and otherwise on an idle thread after commit.
- `component_text_cache.cpp:2115-2140`: `completed = valid_rows / rows_per_chunk *
  rows_per_chunk`, so only complete chunks are shared and the partial tail is a separate
  payload. Same shape as C07's page-aligned frontier.
- `component_text_cache.cpp:3943-3947`: `reply_starts` / `reply_ends` record
  `prompt.size()`, `live.size() - 1` and `live.size()`, the frontier with and without the
  final token. C07 reaches the same end with `min(processed, published)`.
- `src/serving/text/frontier_text.hpp:15-45` and `frontier_text.cpp:48-120`:
  `FrontierTextEnd` / `TrimEdges` align a re-rendered prompt to a frontier at text level,
  honouring template whitespace trim edges. `src/ext/text.hpp:60-99` states it plainly:
  "The host may then rewrite a replayed answer to the tokens a live frontier sampled for
  that text (#1154)". `component_text_cache.cpp:3283-3427` is the rewrite, with `covered`
  and `exact_depth` guards.
- `src/ext/continuation.hpp:20-33`: ordered `ContinuationInputPrefix` identities so a
  checkpoint before a new image keeps its own identity.

**Where C07 deliberately differs.** Gufo rewrites the incoming prompt's tokens to the
frontier's tokens when the rendered text matches. Under HaloMesh's lossless contract that
changes the tokens the model consumes and therefore the output distribution, so C07
refuses it and requires byte-exact native IDs **and** rendered-prefix equality. Gufo also
keeps a live session for the cheapest case (`docs/cache.md:37-41`), the same role as
HaloMesh's parked sequence. Gufo has both tiers; HaloMesh has one.

## 10. Exactness

No weights, precision, sampling, security or Tool Armor change. The ledger only chooses an
attach position the engine's own chained-digest lookup would accept, and refuses anything
it cannot prove. It never rewrites continuation tokens. Tool Armor is preserved three ways:
`armor_enabled` parity is required at hold, an Armor denial kills the record and scrubs it,
and a later turn may start a fresh frontier but never inherits the denied one.

## 11. Limitations and unknowns

- L1 to L3 only. No hardware, no engine, no model, no live inference.
- The engine contract in section 8 does not exist in reference-wave8; the prototype models
  it. The engine change is specified, not implemented or measured.
- **How often a real re-render is byte-identical is unknown.** I could not measure it: no
  live inference and no real prompts are in scope. The state machine is correct either way,
  but the size of the win depends entirely on this number.
- The tokenizer is synthetic. The opaque-ID pair (259, 260) is a modelled hazard, not a
  token pair observed in the deployed tokenizer.
- The `shortfall` branch (engine attach shallower than the ledger frontier) fired 0 times
  in the random model; it is covered by the deterministic slot-pressure test instead.
- Retention is costed, not policed. Which frontiers to keep under the 128-slot ceiling needs
  measurement on real traffic.
- No independent review. The brief requires one, including independent reviewer; none was available here.
- The prefix cache refuses image tokens (`engine.cpp:2478-2479`), so image turns stay on
  the parked path. That is a real limit on coverage.

## 12. Repro

    cd work/c07
    rustc --edition 2021 --test -o build/cfl_tests src/tests.rs
    taskset -c 5 ./build/cfl_tests --test-threads=1 --nocapture

`rustc 1.100.0 (0ef1bc386 2026-11-09)`, one job, CPU 5, no cargo, no network.
Result: `20 passed; 0 failed`. Output is deterministic; two consecutive runs differ only
in the reported wall clock.

| Artifact | Lines | SHA-256 |
| --- | --- | --- |
| `work/c07/PLAN.md` | 137 | `bea8fe892d4ecb01ccf9c96dddee4ffd501e7f32b0b73954b90f6676b583b7f7` |
| `work/c07/src/cfl.rs` | 967 | `9cb71d0a4e3d2397fa1cce311febff14747bd22a4578371ddcdc22e7a45590ff` |
| `work/c07/src/tests.rs` | 808 | `56007c16bc33754e59dd6780828c20e09938dba8ec4bb02a1d29fb6748f16353` |
| `work/c07/logs/final.log` | - | `39aba4c9c66a69e3abdc127c35a2448cf3d6cbacd5dcd01f3c8f63d0e5039c73` |

## 13. Fallback

Every refusal returns `None` and the existing cold or prefix path runs unchanged. The
ledger is additive: with all guards on and no capture contract in the engine, it degrades
to the prompt-end checkpoint that reference-wave8 already produces.
