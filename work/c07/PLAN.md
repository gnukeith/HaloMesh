# C07 PLAN — Committed Frontier Ledger (CFL)

Lane: C07. Sources: `../reference-wave8` (v3d control plane + v7b kernels), read-only.
Gufo read-only at `cycle/upstream/gufo` @ `cc8a9bf5b535a0092a792d7c1238849bcbdcc888`.
No network, no devices, no approvals, no cargo. Host prototype only.

## 1. Current full path and cost (measured from source, not from hardware)

Tool return, as implemented today in `reference-wave8`:

1. `control-plane/src/http.rs:410-432` builds a `SessionRequest` with
   `park_on_finish: true` whenever the `x-halomesh-session-id` header parses.
2. `control-plane/src/wire.rs:1560-1613` re-renders the whole message list into a
   prompt string and re-tokenizes it with `tokenizer.encode(&prompt)`. The native
   token IDs the engine emitted last turn are **not** spliced in.
3. `control-plane/src/ffi.rs:3153-3231` (`park_seq`) keeps the live engine
   sequence and records `total_len = input_len + count`, `emitted_total`,
   `state_hash` (rolling BLAKE3 over committed tokens), owner key id and
   `armor_enabled`.
4. `control-plane/src/ffi.rs:3075-3151` (`parked_matches`) admits a continuation
   only if `request.input_tokens[..total_len]` hashes **exactly** to
   `parked.state_hash`. On any mismatch the parked sequence is cancelled
   (`ffi.rs:3535-3542`) and the continuation falls back to
   `attach_prefix_ex` (`ffi.rs:3644-3703`).
5. `kernels/runtime/src/engine.cpp:1748-1768` resumes by replaying the single
   pending emitted token into KV (`replay`), then prefilling the delta.
6. `kernels/runtime/src/forward.cpp:2793-2820` chains the page digest and captures
   a prefix checkpoint **only inside prefill runs** (`kind != 1` is skipped) and
   only at `end <= seq.prefix_end`, `end % kWindow == 0`.
   `kernels/runtime/src/prefix.cpp:718-761` requires
   `cp.token_end == cp.pages.size() * kWindow`, so a checkpoint is page-aligned.
7. `control-plane/src/wire.rs:1593-1598` supplies exactly **one** boundary today:
   the page-aligned system/tools boundary.

So a checkpoint exists at prompt-end page boundaries, and a *live parked sequence*
covers prompt + emitted tokens at token granularity. Nothing in between exists.

### Loss paths where the tool return loses everything

| Loss path | Evidence |
| --- | --- |
| Tool latency >= TTL | `session.rs:117` `DEFAULT_SESSION_TTL_SECS = 300`; `ffi.rs:2872-2887` expires on `now - last_used >= ttl`, and `last_used` is set once at park (`ffi.rs:3227`) |
| Parked capacity eviction | `ffi.rs:3198-3211` LRU-evicts at `session_max_parked` (default 128) |
| No session header | `http.rs:410-432` returns `None`, so `park_on_finish` is false |
| Key rotation / different key id | `ffi.rs:3084` `parked.owner_key_id != owner_key_id` |
| Armor opt-out toggled | `ffi.rs:3085` `parked.armor_enabled != request.armor_enabled` |
| Armor denial | `ffi.rs:1374-1377`, `5003` `discard_parked_session` |
| Revocation | `ffi.rs:2889-2905` `purge_parked_user` |
| Non-canonical re-render | `ffi.rs:3091-3095` exact hash over re-tokenized prefix |

Every one of these drops to a checkpoint that stops at prompt end. At 409,600
input tokens the archived client measurement is 283.822 s (v6) to 385.541 s
(stock B8) for a cold 409,647-token first event, i.e. roughly 1,062 to 1,443
prompt tokens/s. That is an archived client observation, not a fresh measurement.

## 2. Work to remove

The gap is not "no reuse"; it is that reuse past prompt end is available **only**
through a per-session live sequence with an exact whole-prefix hash. The proposal
is a narrowly scoped control-plane state machine — the Committed Frontier Ledger —
that owns one extra quantity the engine does not have: the **committed frontier**,

    F = floor(min(processed, published) / 128) * 128

where `processed` is KV rows (`state.processed`) and `published` is the count of
tokens the sink actually accepted. It records per-page digests for `[0, F)` and
requests checkpoints at those page boundaries, so a tool return can attach at the
deepest byte-exact committed page even when the parked sequence is gone.

The ledger must **not** duplicate `park_seq`/`parked_matches`: when a parked
sequence matches, the ledger defers to it and does nothing.

## 3. Assumptions

- A1. `hm_engine_attach_prefix_ex` chain digest (`prefix.cpp:693-698`) is the
  byte-exactness oracle; the ledger recomputes it independently.
- A2. The engine cannot truncate a live sequence to an arbitrary position. There
  is no rollback ABI: `kind == 3` cancels and resets (`forward.cpp:2716-2719`),
  and the only rollback is transactional inside one step
  (`forward.cpp:3179-3209`). So "post-rollback valid KV through the committed
  frontier only" must be delivered by **attaching a fresh sequence at F**, never by
  rewinding the parked one.
- A3. Decode-time capture is not available in reference-wave8. The ledger therefore
  needs a minimal engine contract addition; the prototype models both policies.
- A4. Images cannot use the prefix path: `engine.cpp:2478-2479` rejects
  `kImageToken` in `attach_prefix_ex`.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: for a tool return that loses the parked sequence, attach at F instead
of at the prompt-end page. Tokens re-prefilled fall from `input_len - P` to
`input_len - F`, where P is the prompt-end page boundary.

Counterargument, stated plainly: for a long prompt the committed assistant pages
are a small fraction of context. With a 409,600-token prompt and a 600-token
assistant turn, F - P is at most 512 tokens, i.e. about 0.125 % of the prompt. The
ledger does **not** deliver 3x decode or 3x prefill. Its value is that it converts
a *total* loss (TTL expiry, eviction, key rotation, no session header, non-canonical
re-render) into a *partial* loss, and it does so at near-zero KV page cost because
`pin_prefix` (`prefix.cpp:743-748`) refcounts pages already owned by the sequence.

## 5. Minimal disproof

If, on a continuation whose re-rendered prefix diverges from the native IDs at
token d, the ledger ever attaches at a page boundary past `floor(d/128)*128`, or
ever attaches a frontier above `floor(min(processed, published)/128)*128`, the
design is wrong. The randomized model test asserts exactly that, and a mutation
harness proves each guard fails when disabled.

## 6. Exactness

No weights, precision, sampling or Tool Armor change. The ledger only chooses an
attach position that the engine's own chained-digest lookup would accept, and it
refuses anything it cannot prove byte-exact. It never rewrites the continuation's
tokens. Gufo's `AlignToLiveFrontier` does rewrite them; that is contract-breaking
here and is rejected (see REPORT).

## 7. Independent validation

Standalone Rust, `rustc --test`, one job, `taskset -c 5`. Deterministic PRNG
model-based test with an external oracle plus a mutation harness that must produce
violations. No cargo, no network, no engine, no GPU.

## 8. Future isolated hardware protocol

L4 would need, on cluster nodes, an A/B where arm A parks only and arm B parks plus
captures committed pages, with identical requests, `taskset`, and a fixed
409,600-token prompt. Not authorized here.

## 9. Retention and fallback experiment

Retention is a pure function of the ledger: per-record cost is
`pages * 32 B` (page digests) plus one engine prefix slot
(`prefix_bytes(true) = 3,137,536 B`, already reserved across
`kPrefixSlots = 128`) plus host `cp.tail` (`<= 32,768 * 4 B`) and
`cp.pages` (`token_end/128 * 4 B`). Held records are never evicted. Fallback:
any refusal returns `None` and the existing cold/prefix path runs unchanged.
