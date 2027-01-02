# D287 PLAN: ownership and release isolation for D275 kv_used residue

[Local workflow details omitted.]
no tracked or pinned edits, no commits. Inputs read-only: `Q/d275-ready`,
`Q/d275`, `Q/d251b-ready`, `Q/d258-ready`, `Q/b-worker`, and
`H = ../reference-v8/control-plane` (`src/ffi.rs`, `src/scheduler.rs`,
`src/session.rs`, plus the shared-budget source `src/prefix.rs` needed to
resolve the unit). All input manifests and `H` source hashes checked at outset.

## Scope

D287 is ownership and release only. The six D275 failures split into:
- three `kv_used` failures (`3413422` vs `0`): D287 owns this question;
- the remaining order/step-batch and first-visible failures: D288 owns those,
  with no memory edits from D287.

D287 must not weaken tests, reset any counter, or call an outstanding owner
released. A production patch is allowed only if a real worker lease or parked
session leak is proven.

## Source-derived unit check

`H/src/prefix.rs`:
- `RING_STATE_BYTES = 528 * 40 * 128 = 2703360`
- `RING_ALIGNMENT_BYTES = 1966`
- `ACTIVE_WINDOW_RING_BYTES = 2705326`
- `COMPRESSOR_STATE_BYTES = 24576`
- `CHECKPOINT_BYTES = ACTIVE_SEQ_STATE_BYTES = 2729902`
- `PAGE_TOKENS = 128`, `PAGE_PAYLOAD_BYTES = 113920`
- 768-token checkpoint has 6 full pages, tail 0:
  `2729902 + 6 * 113920 = 3413422`.

`H/src/scheduler.rs` reserves `ACTIVE_SEQ_STATE_BYTES` per admitted sequence
in the shared `MemoryBudget` `POOL_KV`. `H/src/prefix.rs` reserves
`CHECKPOINT_BYTES + new_page_count * PAGE_PAYLOAD_BYTES` for a checkpoint in
the same `MemoryBudget` `POOL_KV`. `MemoryBudget::kv_used()` is the sum of both.
D275 passes the same `budget` Arc to `Scheduler` and `PrefixCache`.

## Hypothesis / rival

- H1 (fixture incomplete cleanup): `3413422` is the still-present 768-token
  prefix checkpoint measured after `scheduler.purge_user(9)` and before the
  fixture's `release_checkpoint` / `cache.purge_user(9)`. Worker admission
  leases are already released. No production patch.
- H2 (real worker retained work): one `AdmissionLease` or parked entry remains
  owned after `scheduler.purge_user(9)` or after completion/cancel/broken
  admission. That would show `scheduler.running() != 0` and/or the admission
  unit `2729902` in `kv_used`, requiring a minimal worker patch.
- H3 (stale handle): an acquired prefix checkpoint keeps `refcount > 0`; a
  cache purge alone cannot reclaim it. The owner remains outstanding until
  `release_checkpoint` drops the last reference. Counter reset is rejected.

## Falsifier

H1 is falsified if, with the fixture checkpoint explicitly released and purged,
`kv_used` remains `2729902` (or any nonzero admission unit) after all owners
complete/purge and `scheduler.running() == 0`. H2 is falsified if every normal,
parked-purge, cancel, closed-queue and broken-engine path returns `running=0`
and exact `kv_used=0` after releasing all owned handles. H3 is falsified if
`cache.purge_user(9)` releases bytes while `checkpoint_refcount > 0`.

## Artifacts in `work/d287`

1. `d287_state_calendar.py` + `run.sh`: deterministic independent integer
   ownership calendar derived from the source constants and lifecycle above.
   Covers D275 control, actual session-identity outcome, refused returning,
   cancel returning, stale checkpoint purge/release, cleanup/reuse, and
   closed/broken admission. Includes leak mutations that must be detected.
2. `d287_ownership_probe.rs` + `d287-ownership-probe.patch`: additive Rust
   integration probe for the coordinator (no Cargo run here) that records exact
   counters before/after release, each owner purge return, checkpoint refcount
   and page counts, closed/broken admission, stale checkpoint cleanup/reuse.
   It does not modify any D275 test or assertion.
3. `REPORT.md`, `calendar.out`, `manifest.sha256`, `hashes.txt`.

## Command

`bash work/d287/run.sh` (uses `flock -x .../limits/1`, `taskset -c 1`,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD`).

## Next consumer

Coordinator B: verify manifests, run the Rust probe additively against H+MB8,
and apply no production patch unless the probe shows a nonzero admission unit
or a retained parked entry after release/purge.
