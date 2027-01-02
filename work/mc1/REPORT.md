# mc1 REPORT — cold request → reasoning → first visible output at N = 409,600

Assignment C1. Development only. Nothing committed, nothing deployed, no engine
[Local workflow details omitted.]

## Decision

**One exact removable dependency:** in live prefix-cache mode the control-plane
software prefix cache is dead work on both ends of the turn.

- `http.rs:1150 acquire_hit(...)` runs on the arrival path even when
  `backend_uses_live_prefix_cache()` is true, and its `PrefixAttach` is
  discarded at admission (`ffi.rs:3609-3614`: when `attach_prefix` /
  `attach_prefix_ex` is present, `job.prefix_tokens` is replaced by the
  engine's own match). Its `matched_tokens` is also unused in live-mode
  accounting (`http.rs` `cached_tokens` and `x-halomesh-cached-tokens`).
- `http.rs:1434 publish_checkpoint(...)` runs inside `on_complete` **before**
  `http.rs:1453 ring_for_task.finish(...)`, so the next turn's checkpoint is
  built between this turn's last engine token and this turn's first visible
  tool call.

Both stacks are in live mode: `W` and `V` both export
`hm_engine_attach_prefix_ex` (`engine.cpp:2455/2549`), and
`ffi.rs:5284/5147` sets `prefix_cache_enabled` from that symbol, so
`uses_live_prefix_cache()` is true. G and H agree; the `false` at
G `ffi.rs:1329` is the `Backend` **trait default**, not the `FfiBackend`
override at G `ffi.rs:4952`, which is identical to H.

Smallest next implementation: gate both call sites on
`!state.scheduler.backend_uses_live_prefix_cache()`. Same contract, no added
cost, no fallback path, no output change.

## Hypothesis vs rival

- **H1 (kept):** the software prefix cache is dead in live mode; removing it
  deletes work from the arrival path and the completion path.
- **R1 (rejected, the lever named in the assignment):** drafter setup is the
  first-token blocker. `DsmlTemplatePlan::build` (`template.rs:36`) is O(1) in
  N — at most 8 short tokenizations, `.take(2)` tools — and it does not even
  run by default because `HALOMESH_SPEC_ENABLED` defaults to false
  (`main.rs:292`). Moving it off the path removes 256 tokenized tokens at
  N = 409,600 and nothing else.

## Measured work counts (units, not time)

Cold, streaming, live mode, N = 409,600. Full tables in `results.txt`.

| Path | Counter | Baseline | Remove software cache | Δ |
|---|---|---|---|---|
| first visible (cold) | mutex_holds | 1 | 0 | −1 |
| first visible (warm) | tok_compared | 1,638,400 | 409,600 | −1,228,800 |
| first visible (warm) | tok_copied | 3,200 | 0 | −3,200 |
| first visible tool call (cold) | tok_copied | 2,048,000 | 0 | −2,048,000 |
| first visible tool call (cold) | page_allocs | 3,200 | 0 | −3,200 |
| first visible tool call (cold) | hash_calls | 6,657 | 257 | −6,400 |
| first visible tool call (cold) | tok_hashed | 852,096 | 32,896 | −819,200 |
| first visible tool call (cold) | tok_compared | 409,600 | 0 | −409,600 |
| first visible tool call (cold) | mutex_holds | 2 | 0 | −2 |

The same publish also reserves `CHECKPOINT_BYTES + 3200 × 113,920 =
367,273,902` bytes from the shared control-plane KV budget (`prefix.rs:708`,
`prefix.rs:621 reserve_bytes`, `POOL_KV`) — the same `MemoryBudget` the
scheduler's `AdmissionLease::reserve_kv` draws on (`main.rs:395` builds one
budget for both). Eight 409,600-token sessions therefore park ~2.94 GB of that
budget in checkpoints the engine never consults. Whether that blocks admission
depends on `HALOMESH_NODE_BUDGET_BYTES`, which is not in my inputs — stated as
a conditional blocker, not a measured one.

## Arms

| Arm | first-visible prefill_tok | prefill_steps | Notable extra on the first-token path |
|---|---|---|---|
| cold | 409,600 | 100 (chunk 4096) | 256 capped divergence digests, 1 cache mutex hold |
| cold_tool | 409,600 | 100 | same; tool call adds the completion chain |
| cold_session | 409,600 | 100 | +409,600 hashed tokens (admission session hasher) |
| cold_spec_on | 409,600 | 100 | +256 tokenized (drafter), +65,600 copied (suffix tail) |
| warm_cache | 64 | 1 | +1,228,800 compared (software acquire) |
| queued_cold | 409,600 | 1,600 (chunk 256) | +1 idle wait, +128 compared (defer scan) |
| tool_result | 64 | 1 | +409,600 hashed, +409,664 compared (`parked_matches`) |

The queued-cold arm shows the real cost of queueing: the same 409,600 tokens
take 16× more engine steps because `budget_chunk` drops the chunk from 4096 to
256 under decode load (`ffi.rs:4277`).

## Mutations

1. **Drafter setup off the first-token path** — `cold_spec_on` drops 256
   tokenized tokens; every other counter is identical. Not a lever.
2. **Omitted next-turn state** (`publish_checkpoint` removed) — in live mode
   `next_turn_prefill` is unchanged (warm 64 → 64; cold 409,600 → 409,600).
   In the non-live control arm it goes 64 → 409,664, a full re-prefill. This is
   the discriminating result: the checkpoint is worth 409,600 tokens of
   next-turn prefill when the engine does not own the KV, and exactly nothing
   when it does.
3. **Early visibility before Tool Armor** — trips the guard invariant in both
   tool arms and changes nothing on the first-visible path, because
   `process_events` (`http.rs:1690-1703`) already streams reasoning and content
   before the gate; only tool-call events are held in `pending_tool_events`
   until `finalize` (`http.rs:1896` gate, `http.rs:1918` emit). Rejected: it is
   a safety violation, not a speed lever.

## Blockers that are not removable

- `parked_matches` (`ffi.rs:3056`) re-hashes `input_tokens[..prefix_len]` —
  409,600 tokens of BLAKE3 — plus a 409,664-token `contains(&IMAGE_TOKEN_ID)`
  scan, on the tool-result arm's first-token path. It is the security check
  that authorizes resuming parked KV. Not movable without executing engine
  work on unverified state.
- `armor_gate` before `emit_tool_event`. Fail-closed by design.

## Conditions for total improvement

Per the directive, a change to one exposed phase fraction f at speed s with
added cost h gives 1/(1−f+f/s+h). Here h = 0 and the removed phase disappears
(s → ∞), so the total improves by 1/(1−f) **only if f > 0**, where f is the
control-plane CPU fraction of the cold first-token critical path. f is
unmeasured in this study; the archived 283.822 s cold first event at 409,647
tokens is not a phase breakdown and is not used here. No speed is claimed.

## Disproof

H1 is false if admission consumes `job.prefix_tokens` in live mode, or if
live-mode accounting consumes `matched_tokens`. Both were read:
`ffi.rs:3609-3614` and the `cached_tokens` / header branches in `http.rs`.
Neither consumes them.

## Negative results

- Drafter setup is not on the critical path in any meaningful way.
- Early visibility before Tool Armor buys nothing and breaks the guard.
- The software cache cannot be removed unconditionally: E6 shows the non-live
  arm loses next-turn reuse entirely.

## Overhead

Zero added work. The removal deletes two call sites; no new lock, copy,
allocation, sync or fallback is introduced. `PrefixLease` pinning disappears
with `acquire_hit`, which is correct because the pinned entry is never read.

## Evidence level

**L1 (arithmetic on source-derived constants) + L2 (work-count simulation of
the dependency graph).** Not L3: no host timing of the real path was run, and
none was authorized. Not L4+. No engine change was made, so the
[Local workflow details omitted.]
that skill is the slowdown scan, and this change removes work rather than
adding any.

## Reproduce

```
bash work/mc1/run.sh
```

Builds with `g++ -O2 -std=c++17 -Wall -Wextra` and runs under
`flock -x .../cycle/limits/5 taskset -c 5`, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/mc1`. Exit 0 only if all six
expected outcomes hold, including the two negative controls.

## Artifacts (relative to `work/mc1/`)

`PLAN.md`, `dep_test.cpp`, `run.sh`, `results.txt`, `SHA256SUMS`, `REPORT.md`.

## Limitations

- Engine-side retention created by this turn is not modelled, so
  `next_turn_prefill` for live cold arms is an upper bound.
- `armor_gate` and the CPU decision model are unmodelled external dependencies.
- Request body bytes and JSON parsing are not counted; no body is in the packet.
- The 409,600-token figure is the primary history size; the diagnostics at
  131,072 and 262,144 were not run because every counter here is linear in N
  except the 256-page divergence cap and the 65,536-token suffix cap.

## Handoff

- **To C:** the dependency graph and the two exact call sites are in
  `dep_test.cpp` (`build_graph`, `node_work`) with source citations; the
  removal condition is `!backend_uses_live_prefix_cache()`.
- **To the coordinator:** one removable dependency identified, one rival
  rejected with numbers, two blockers named, three mutations run with a
  discriminating control. No approval implied; paired independent review under
  `review policy` remains mandatory before anything is merged.