# Plan: explicit preflight capability for dead-chunk candidate-block elision

## Current path and cost

- `runtime/src/engine.cpp` builds an 8-byte preflight record `{kCmdReady, mode_bits}`
  in `engine_connect_fabric`, exchanges it once with both peers via `exchange_inline`,
  then requires each peer's command word and mode word to equal the local values.
- Base and the pinned `c09` candidate emit identical `fabric_preflight_mode` bits:
  bits 0..3 are `dfly`, `dspine2`, `vision`, `engram_allgather`; bits 16..18 are
  Stage-3 rev 7. Bits 4..15 and 19..31 are reserved.
- On a dead 4096-row layer-20 dist-index call, base frames all candidate blocks and
  needs five allgather rounds (`dist_idx::chunk_count(4096, true) == 5`). Candidate
  elides the blocks from the wire (`wire_blocks == false`) and needs one round
  (`dist_idx::chunk_count(4096, false) == 1`). A mixed pair passes preflight today
  and then disagrees on chunk count, stride and round layout.

## Work to remove

No numeric or scheduling work changes. Remove the preflight blind spot by
advertising the wire-incompatible capability in reserved bit 4, preserving record
length, handshake order, prior flags and fail-fast rejection. Do not hash the
contract into `fabric_readiness_signature`.

## Assumptions

- Bit 4 is reserved and unused in base/candidate `fabric_preflight_mode`.
- All existing preflight fields stay unchanged: dynamic flags bits 0..3, Stage-3
  rev 7 at bits 16..18, 8-byte record, command word first.
- Transport already rejects differing inline record lengths (`hm_rdma_inline_ready`
  requires `mailbox_len == byte_len`); runtime checks must still reject bad peer
  command, mode, size and null buffers.

## Conditional end-to-end opportunity and counterargument

Setting the capability bit unconditionally also rejects a mixed old/new cluster
when dist-index is disabled, where the wire would not actually diverge. That is the
safer fail-fast choice: preflight is a revision gate, not a per-call optimization
gate; silently allowing mixed builds would leave a path that later hangs if an
option changes. The counterargument is to gate the bit on `e.dist_index`, but that
would make defaults identical and weaken mixed-revision detection. Choose the
unconditional explicit capability bit.

## Minimal disproof

A host C++ test compiled from the production header (no HIP):
- candidate mode differs from legacy mode only by bit 4;
- prior flags bits 0..3 and revision bits 16..18 are preserved;
- equal new/new and legacy/legacy peers pass;
- mixed old/new peers, flag mismatch, wrong command, swapped words, wrong record
  size, null peers and second-peer rejection all fail;
- dead 4096-row layer-20 framing still proves 5 legacy rounds vs 1 candidate round.
Mutation tests break each production control (bit removed/moved, revision changed,
size/order changed, checks dropped) and require the test to fail.

## Exactness

No numerics, weights, distribution, defaults, fallback or model behavior change.
Only the preflight capability word changes. No changes to `schedule.cpp` or
`runtime_internal.hpp`; no edits to `test_runtime.cpp`.

## Independent validation

Run the host test with `g++` on CPU 14 (`taskset -c 14`), one job, bounded memory;
run mutation checks against copies of the header. Future hardware validation is a
3-rank preflight test on a dev build, then paired review; none is run here.

## Retention and fallback

Retain the explicit capability bit and permanent host test. Failure path remains
`HM_ENGINE_E_PROTOCOL` with no fallback or downgrade.
