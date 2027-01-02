# C10 — layer-20 wire-contract identity in the fabric preflight

Assignment: smallest real correction to the **preflight** for C09. A source review found
that pinned `base` and pinned C09 `candidate` advertise the same protocol 7 and pass an
identical readiness barrier while their layer-20 dist-index frames differ.

Scope: implementation only. Writes confined to `work/c10`. Pinned sources untouched.
No network, no HIP, no services, no configuration, no delegates, no approval.

## 1. Current full path and cost (measured from source, not guessed)

Startup path, `runtime/src/engine.cpp:hm_engine_connect_fabric`:

1. `hm_rdma_engine_bootstrap` / `handshake_one_link` (transport) — RDMA-level only.
2. `workspace_init`.
3. **Preflight barrier**, `engine.cpp:1364-1384`: every rank posts
   `pre[2] = {kCmdReady, fabric_preflight_mode(e)}` — **8 bytes** — and rejects unless
   `peer[0] == kCmdReady && peer[1] == mode_bits` for both peers.
4. `fill_gate_biases`, `dspine2_init_caches`, `vision_gather_weights`, `setup_engram`,
   `setup_engram_wkv_peers` — all exchange payloads.
5. **Readiness barrier**, `engine.cpp:1418-1447`: `hdr[5] = {kCmdReady, qps_per_peer,
   fabric_readiness_signature(e), engram col masks}` — 20 bytes.
6. `e.fabric_ready = true`.

`fabric_preflight_mode` (`engine.cpp:1222-1227`) publishes only:
`dfly | dspine2<<1 | vision<<2 | engram_allgather_embed<<3 | (7u<<16)`.
Bits 4..15 and 24..31 are free. `(7u<<16)` is the Stage-3 `kCmdRevoke` version — it has
nothing to do with the dist-index frame contract.

`fabric_readiness_signature` (`engine.cpp:1229-1249`) hashes ~40 option words including
`e.dist_index`, but **no term that changes between base and C09**.

C09's patch touches exactly four files (`diff -rq base candidate`):
`dist_index.hpp`, `runtime_internal.hpp`, `schedule.cpp`, `forward.cpp`.
`engine.cpp` is **byte-identical** between base and candidate. Therefore both barriers
produce identical words on both builds.

Cost of the gap: none at runtime — the barrier is free. The cost is a **silent
incompatible-payload admission**, which is unbounded.

## 2. The divergence, from the actual code

`forward.cpp:756-758` (C09 only):

    const bool wire_blocks = candidates &&
                             !(yoco && !batch && yoco->late_dead(base + row, count));

Every downstream decision in C09 follows `wire_blocks`, not `candidates`:
`chunk_count(count, wire_blocks, kGatherBytes)`, `build_chunk_plan(count, wire_blocks, ...)`,
`stride_bytes(wire_blocks)`, `validate_chunk_frames(wire_blocks, ...)`,
`peers[p].blocks`, and the peer upload. Base always uses `candidates`.

For 4096 rows at layer 20 (verified by test against the real header):

| | stride/row | per-rank cap | rounds | 3-rank bytes |
|---|---|---|---|---|
| full (`candidates`/base) | 2561 words = 10244 B | 341 | **5** | 3 x 1366 x 10244 |
| dead-wire (C09 dead chunk) | 513 words = 2052 B | 1703 | **1** | 3 x 1366 x 2052 |

So a base rank and a C09 rank in one cluster post a **different number of collective
rounds**, different strides and different `byte_offsets` for the same logical exchange.
Nothing downstream can detect that: `validate_chunk_frames` derives its expectations from
the receiver's own plan.

## 3. Work to remove

Add a **feature-scoped wire-contract identity** to the preflight word, derived from the
contract itself rather than from a hand-bumped counter, and make it impossible for a build
that predates the field to match.

## 4. Assumptions

- All three ranks run the same `engine_connect_fabric` sequence (true: single call site,
  `worker_config.hpp:121`).
- The preflight barrier is the earliest point at which *this* contract can be negotiated.
  The RDMA bootstrap precedes it but cannot know about layer-20 frames; `diff -rq` shows
  `transport/` is identical between base and C09, so bootstrap cannot deadlock first.
- `late_dead` is derived from the broadcast `StepPlan` (`forward.cpp:3009`), so same-version
  ranks agree on `wire_blocks`. Version skew is the case in scope.

## 5. Conditional end-to-end opportunity and counterargument

Opportunity: fail closed at the first barrier, before any incompatible payload and before
readiness is granted. Zero hot-path cost (computed once at connect, 8-byte record
unchanged).

Counterargument: an 8-byte record cannot carry a full 32-bit digest in the free bits.
Accepted — see §7. The base-vs-C09 case is deterministic, not probabilistic, because the
field is static_asserted non-zero while a pre-field build publishes 0 in the same bits.

## 6. Minimal disproof

Pre-fix: build a base rank and a C09 rank with identical `Engine` option state, run the
**actual** `fabric_preflight_mode` and `fabric_readiness_signature` from pinned
`engine.cpp`, and show both words are equal while the **actual** `chunk_count` /
`build_chunk_plan` from the two headers disagree (5 rounds vs 1). If they are equal and
the plans differ, the bug is real. Post-fix the same harness must reject.

## 7. Exactness and the schema-size constraint (hard evidence)

`transport/src/rdma_fabric.cpp:2029-2040`:

    return state->mailbox_ready[mailbox] != 0 &&
           state->mailbox_seq[mailbox] == seq &&
           state->mailbox_len[mailbox] == byte_len ? 1 : 0;

`hm_rdma_inline_ready` requires the peer's sent length to equal the local expected
length **exactly**. Growing the preflight record from 8 to 12 bytes would therefore turn a
deterministic `HM_ENGINE_E_PROTOCOL` rejection into a 30-second
`wait_links` timeout on both sides. The record stays at 8 bytes; the identity goes into
the free bits of `mode_bits`. `HM_RDMA_INLINE_MAX_BYTES` is 96, so 8 bytes is well inside
the cap either way.

## 8. Independent validation

Reusable C++ tests that compile the **actual** handshake functions (verbatim line ranges
extracted from the pinned files, SHA-256 pinned) and the **actual** `dist_index.hpp` of
each of the three variants (pinned base, pinned C09, C09 + this delta). No reimplementation
of the identity or of the frame planner.

## 9. Future isolated hardware protocol

Not applicable: no HIP, no cluster, no service. The change is a startup-barrier word.

## 10. Retention and fallback experiment

Retention: the delta is 2 files. Fallback: revert `work/c10/delta.patch`; the preflight word
returns to the pinned value and the tests' fixed-variant assertions fail, which is the
intended signal.
