# mf8 PLAN — MF6 producer delta repair (producer side only, consumer = coordinator F)

Core 10, one job, `flock -x .../limits/10 taskset -c 10`. Inputs read-only: `pinned/f15`,
`compare-v1/{a110,mf2,mf3,mf6c,d140,d165}`. Nothing outside `work/mf8` is written.

## Exact pin under repair

`mf2tree = pinned/f15/candidate + mf2/patch/mf2_producer_accounting.patch`
`mf6tree = mf2tree + mf6c/patch/mf6_producer_observation.patch` (both `patch --fuzz=0`, rc=0)
`mf8tree = mf6tree + patch/mf8_producer_repair.patch` (this delta, single file)

## Decision

D165 (independent, core 4) reproduced 8 named edges on the MF6 producer. Five of them are
producer-side defects this delta repairs; the rest are capacity/ABI limits that must stay.

## Current full path / cost

`TokenSink::emit` (forward.cpp:2835) counts per-commit census; `StreamObservation`
(forward.cpp:3193) arms/publishes per stream; `note_stream_observed` /
`note_prefill_stream` / `add_stream` / `complete_stream` (spec_telemetry.hpp:1725-1930)
decide attribution; `write_slot` / `write_step_line` / aggregate writers (2182-2580) decide
the frame schema. Per-commit active cost today: 1 branch + 2 increments. Per-stream: arm reset
+ publish/complete. No new hot-path work is added except one exception landing pad around
`history.append` (measured, see REPORT).

## Work to remove (defect -> minimal producer change)

1. **v2 split schema + sticky state** — `write_aggregate_end` / `write_by_s_detail` /
   `write_slot_detail` / `write_gen_detail` declare `schema_id(run_v2())` but write no v2
   key, and `run_v2()` is run-sticky, so a later clean aggregate is poisoned. Fix: a frame
   declares the schema of the keys it actually carries; those four frames carry none, so they
   declare v1. No run-sticky state remains in the schema decision.
2. **Malformed slot attribution** — `add_stream` refuses an out-of-range slot, then
   `note_stream_observed` finds no record and still folds the facts into `interrupted`
   with no record and no `invalid.unmatched` increment. Fix: an observation with no planned
   record is counted in `invalid.unmatched` and attributed to a record whose identity and
   planned work are `null` (impossible attribution => null, never a plausible key, never a
   plausible zero). Capacity exhausted => record cannot be created; the facts stay
   unattributed and are disclosed by `invalid.unmatched`.
3. **Duplicate (slot, alloc_gen)** — two records may share one identity; the reader cannot
   tell which stream a record belongs to. Fix: `add_stream` marks every record sharing an
   identity as identity-unknown; the frame writes `"slot":null,"alloc_gen":null` for them.
   Internal order-based attribution and per-slot aggregates are unchanged.
4. **Interrupted append** — `accepted` is counted before `history.append`; when the append
   throws, the census claims a delivery that never became a commit and the a110 identity
   breaks silently. Fix: an explicit `accepted_uncommitted` bucket (callback returned 0, token
   never appended) inside the v2 census blocks, so
   `committed + accepted_uncommitted == accepted + refused + suppressed + unattempted` and no
   fact is erased or redefined.
5. **Kind-3 cancellation** — the plain path classifies `meta.kind != 0` as prefill while the
   callback flag uses `kind == 1`, so a cancelled row that carries a token is booked as
   prefill. The real plan builder never creates rows for a kind-3 slot
   (engine.cpp:1915 `plan.slots.push_back(meta); continue;`), so a kind-3 row is a malformed
   plan: reject it with `HM_ENGINE_E_PROTOCOL` **before** arming the census, through the real
   `hm_engine_step_batch` status boundary.

## Assumptions / rival

H: all five are producer-side and repairable without touching v1 keys or consumers.
Rival: the malformed-slot/duplicate facts cannot be represented without a new v1 field.
Rejected: null identity + null planned work is already the v1 vocabulary for an unidentifiable
record (`note_cancel_impl`), and `invalid.unmatched` already exists for "no planned record".

## Minimal disproof / negative control

- D165 matrix + oracle, unchanged, on mf2 / mf6 / mf8 trees. mf6 must still reproduce the
  named codes; mf8 must clear the repaired ones and keep the capacity ones.
- Clean-run byte identity: MF2 vs MF8 frame streams `cmp`-equal (v1 untouched).
- Producer-side fixture (new, `test/mf8_fixture.cpp`) through `hm_engine_step_batch` status
  boundaries, discriminating on mf6 (fails) vs mf8 (passes).
- 11 D165 pinpoint mutations stay green on the repaired tree.

## Exactness / evidence

L3 host slices of the real producer units (extract.py verbatim regions) + L2 synthetic matrix +
L1 fold equations. No HIP, no Cargo, no network, no weights, no service. Overhead measured on
core 10 with the D165 bench, reported as observed delta only.

## Retention / fallback

Keep mf2 (negative control), mf6 (failing old repro) and the mutation suite. A v2 consumer that
does not implement `accepted_uncommitted` still reads every v1 key unchanged; a consumer that
requires the old a110 identity will now see the append case named instead of silent.
