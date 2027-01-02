# D123 report: compact Pass-1 shape safety (Y10)

## Verdict

**H0 (zero-extra-round shape safety from the existing plan broadcast) is REFUTED.**
The existing `StepPlan` broadcast does not determine the ordered
`Dspine2Batch` shape used by `dspine2_draft_batch()`. A fixed 96-byte
`exchange_inline` agreement before every agreed drafting group and one
terminal sentinel is implemented in `incremental.patch`. Compact wire is used
only after exact shape agreement; otherwise the changed path fails closed
before any variable-size collective or keeps the unchanged eager wire.

No approvals, deployments, cluster operations, HIP/Cargo builds, devices,
services, agents, global edits, or external inputs were used.

## Inputs and checksums

Pinned input `cycle/pinned/y10` manifest was verified with
`sha256sum -c manifest.sha256` (all `base/`, `candidate/`, and
`candidate.patch` entries `OK`). SHA-256:

```text
f17fe1c0506c20d61db0576af0c5767034011b764e0912ee3e51a11c0540a394  manifest.sha256
50affcf7d034bac69f3f7b73a5ebc7c10c11db42ce6a23211d7507779e73697b  candidate.patch
3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c  candidate/runtime/src/spec.cpp
5eca5ac9ae64e0f36bb0f847213049e3e5f4d8a1f983e489929bb0e7078dfac0  candidate/runtime/src/dspine2.cpp
1b613cec8ebe445004f9135c01febb1feb0f3c913ce998c2c5ac985e450d8eef  candidate/runtime/src/engine.cpp
ef16266eeb824c06f048cf3fde09087b0868b67da4f6eabd688d9c5caf715dba  candidate/runtime/src/runtime_internal.hpp
49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718  candidate/runtime/src/forward.cpp
```

## Conditions and disproof

### Compact wire requires exact shared ordered shape

For a `Dspine2Batch` of `bs` slots with local depth
`max_count = max(batch.slots[b].count)`:

- Eager Pass-1 slice per rank: `bs * 8 * 1024 * 8` bytes.
- Y10 compact slice per rank: `bs * max_count * 1024 * 8` bytes
  (`dspine2.cpp:39-55`, `1754-1755`, `1771-1772`, `1826-1829`).
- Before Pass-1, `dspine2_draft_batch()` already performs variable-size
  entry reductions sized by `rows = bs * 8` (`dspine2.cpp:1556`, `1592`,
  `1615`). The earliest variable-size collective is therefore before Pass-1,
  not only in the Pass-1 AllGather.
- Merge writes packed rows back using `out_row_period=max_count` and
  `out_row_gap=8-max_count` (`dspine2.cpp:66-67`, `626-820` in pinned
  source). Equal byte counts with different `(bs, max_count)` or different
  ordered slot/count mappings still silently misalign rows; equal bytes do
  not imply shape safety.

Required shared state across all three ranks before any `dspine2_draft_batch`
collective: `bs`, `max_count`, ordered slot identity/count/anchor,
greedy mode, draft step, active-stream count, and no divergent local
preflight/offer state. Only then is compact wire and row remapping sound.

### Why the plan broadcast does not provide it (source evidence)

1. **Offer step / historical sampling parameters are not in `StepPlan`.**
   `plan_build_words()` serializes slot `seq_id`, `pos`, `token_count`,
   `deferred`, current `slot.sp`, `draft_source`, and rows
   (`engine.cpp:1506-1569`). It does not serialize local `Offer::step`, local
   historical `Offer::sp`, local `active_streams`, or local offer presence.
   `resolve_drafts()` sorts and groups by `offer.step` and overwrites local
   sampling state with `offer.sp` before drafting
   (`spec.cpp:1193-1198`, `1264-1317`). `run_drafts_budgeted()` then splits
   groups by `spec_greedy(seq.sp)` and chunks at 16 slots
   (`spec.cpp:1431-1469`). `propose_batch()` uses the same local path
   (`spec.cpp:1203-1224`).
2. **Live grants are local in the non-deferred path.**
   With `suffix_limit == 0`, `plan_drafts()` computes quotas and
   `pack_drafts()` from local `SeqState`, EMA/backoff/active throttling
   (`spec.cpp:1160-1200`, `1203-1224`). The next plan does not exist yet.
   `active_streams` and local counts can change `bs`/`max_count`.
3. **Order and greedy grouping can diverge while the plan is byte-identical.**
   Different local offer steps/historical `offer.sp` values produce different
   group counts/order; even when `bs`/`max_count` coincide, swapped rows
   silently corrupt merge output.
4. **Rank-local failures and zero offers.**
   `resolve_drafts()` returns `HM_ENGINE_E_PROTOCOL` locally on missing/bad
   offers (`spec.cpp:1245-1257`) and returns `HM_ENGINE_OK` immediately when
   `n == 0` (`spec.cpp:1261`). `propose_batch()` returns immediately when
   `batch.size == 0` (`spec.cpp:1213`). Without agreement, one rank can return
   while peers enter `dspine2_draft_batch()` collectives; this is a hang or
   extra-collective divergence, not a safe no-op.
5. **Preflight does not establish shape.**
   Y10 `fabric_preflight_mode()` bit 5 only identifies the Y10 wire revision
   (`engine.cpp:1222-1231`); it cannot distinguish per-step runtime shapes.
   In addition, old Y10 and a patched peer both set bit 5, so a mixed
   revision would pass unchanged preflight and then desynchronize; the patch
   adds bit 6 to fail mixed revisions at readiness.

These are independent of the relative ordering of `offer_step`/`plan_step`
values; the harness covers both deferred-resolve and immediate-propose
constructions with identical shared plans.

## Incremental patch (`incremental.patch`)

Files changed/added relative to pinned candidate:

- `runtime/src/dspine2_shape.hpp` (new): pure integer/raw-bit 96-byte shape
  record encoder/decoder, exact descriptor equality (status byte voted
  separately), two-lane 128-bit digest over extra per-slot state.
- `runtime/src/spec.cpp`: `Dspine2ShapeGuard` using existing
  `exchange_inline` fixed 96-byte records, status vote, exact descriptor
  comparison, per-group exchange, terminal sentinel exchange, no unilateral
  early return on guarded paths.
- `runtime/src/dspine2.cpp`: `shape_agreed` parameter; compact wire is enabled
  only when `shape_agreed && max_count && max_count < 8`; eager branch and all
  existing checks unchanged.
- `runtime/src/runtime_internal.hpp`: internal signatures/defaults.
- `runtime/src/forward.cpp`: production `forward_execute()` calls
  `resolve_drafts(..., true)` and `propose_batch(..., true)` in coordinated
  mode.
- `runtime/src/engine.cpp`: adds preflight capability bit 6 (keeps bit 5 and
  all existing checks).

### Agreement protocol and rounds

- `Dspine2ShapeGuard::group()` runs before each prospective
  `dspine2_draft_batch()` call. Exact fields in the 96-byte record:
  magic/version, phase, present/greedy flags, ordinal, `bs`, `max_count`,
  `active_streams`, `draft_step`, and 16 packed `(plan_slot, count, anchor)`
  entries. Digest additionally covers `seq_id`, `pos`, raw `SampleParams` bits,
  `suffix_hit`, `pending_draft_count`, and current plan step.
- A rank with no next group sends `present=0`; a rank with a local preflight
  error sends its explicit status. Status bytes are voted first (all ranks
  return the same nonzero code); descriptors are compared next; every rank
  returns the same `HM_ENGINE_E_PROTOCOL` on mismatch. No rank executes a
  dspine2 collective alone.
- Deferred resolve phase: if the plan has at least one deferred slot, `G`
  groups use `G` group exchanges plus one terminal exchange = `G+1` rounds.
  If the plan has no deferred slots, the guard skips (0 rounds).
- Immediate propose phase (`suffix_limit == 0`): `G+1` exchanges, including one
  terminal exchange when `G == 0` (minimum 1 extra round per immediate draft
  phase).
- Worst-case structural bounds: deferred `G <= 256` (one call minimum per
  slot, `kSpecSlots=256`), so `<=257` rounds; immediate `G <= 17` with the
  two-mode/16-slot chunking for 256 slots, so `<=18` rounds. Each extra round
  is one 96-byte inline record per rank sent through `exchange_inline` to both
  peers; no hardware latency was measured.
- Added cost is rounds/bytes only; no new allocation/copy beyond the stack
  record and the existing plan-slot lookup loop (at most 16×256 integer
  comparisons per guarded group).

### Eager wire and checks

`live_trim = shape_agreed && max_count && max_count < kDspine2Block` leaves:
- `max_count == 8`: unchanged eager full-row wire.
- Direct/uncoordinated callers (`coordinated=false` default for
  `propose_batch`/`resolve_drafts`, `shape_agreed=false` default for
  `dspine2_draft_batch`, `run_drafts_budgeted` without guard): unchanged eager
  wire, no new exchange.
- All existing producer sync, D2H staging, `dspine2_topk_local`, merge,
  selection, prefix, tail, hybrid suffix, and error checks remain.

### No new floating-point-environment assumptions

Shape records use integer fields and raw copied FP bit patterns
(`memcpy` temperature/top_p bits). The greedy classification bit is the
existing `spec_greedy()` result rather than a new FP comparison. If peers
differ in FP environment such that their actual greedy bit or SP bits differ,
the descriptor/digest mismatch fails rather than assuming a shared fenv. No
fenv changes are made by the patch or harness.

## Executable CPU differential

Artifacts under `work/d123`:

- `incremental.patch` — sha256
  `b6141b2bd796f4b421c2131b49fa4322f8a96baba59b898d08d105476ce479f2`
- `scratch/runtime/src/dspine2_shape.hpp` — sha256
  `1db67983ea7074afca7768976fc1d86c9139d859b4b7db655c89161ab69412a1`
- `harness/shape_harness.cpp` — sha256
  `dc25eb25c3911ffddada02c1c708ee4f6f547ef013c236fb51dea0e415fb54dd`
- `run_harness.sh` — sha256
  `596bb98967cf909eb64bfdf320f309b7ab92b7e1ed1d9593d0f5d66a9f72110b`
- `harness_output.txt` — sha256
  `c1afb8c6992983de44250fdb0bd23ebf3a228e8ce0303a8bb7b28242eaa4b7d7`

Command (one job, assigned core 10, 800 MiB limit, 16 MiB file limit):

```bash
cd work/d123 && ./run_harness.sh
```

Observed result: exit `0`, empty stderr, stdout ends:

```text
[PASS] all 17 scenarios and negative controls completed
```

The harness is source-driven:

- verifies the pinned manifest;
- extracts the real `dspine2_merge_topk()` from pinned
  `runtime/src/dspine2.cpp` with `awk`;
- compiles the patched `runtime/src/dspine2_shape.hpp` from the scratch copy
  and uses its encode/decode/descriptor/digest functions;
- checks the pinned source constants (`kDspine2Block=8`,
  `kDspine2Slots=16`, `kPass1TopK=1024`, `kVocab=129280`, `kSpecSlots=256`,
  `kSpecBatchRows=576`) and verifies the preflight bit 5/6 markers in the
  source/patched files;
- runs the real merge function on both eager and compact rank slices and
  compares merged IDs and FP bit patterns against a logical per-slot
  reference.

### Selected differential results

```text
scenario                          phase      G(r0/r1/r2) same agreement rounds compact/eager bytes(r0)  outcome
equal_greedy_bs1_d2               deferred   1/1/1       1    OK         2      16384 / 65536          compact matches eager; naive compact OK
equal_mixed_modes_active_bs3      deferred   2/2/2       1    OK         3      57344 / 196608         compact matches eager; greedy+sampled groups
historical_sp_greedy_split        deferred   1/2/1       0    PROTOCOL   1      0 / 0                  descriptor mismatch; no wire
historical_sp_digest_only         deferred   1/1/1       0    PROTOCOL   1      0 / 0                  raw top_p bit diff caught by digest
offer_step_split                  deferred   1/2/1       0    PROTOCOL   1      0 / 0                  offer.step grouping divergence
order_swap_same_shape             immediate  1/1/1       0    PROTOCOL   1      0 / 0                  naive compact bytes equal but merge output corrupt
live_grants_mismatch              immediate  1/1/1       0    PROTOCOL   1      0 / 0                  per-rank live grant max_count divergence
active_count_shape_divergence     immediate  1/1/1       0    PROTOCOL   1      0 / 0                  active count changes batch shape
active_count_only_mismatch        immediate  1/1/1       0    PROTOCOL   1      0 / 0                  active_streams caught even with same bs/max
rank_local_missing_offer          deferred   1/0/1       0    PROTOCOL   1      0 / 0                  status vote; no unilateral dspine2 entry
rank_local_preflight_load         deferred   1/0/1       0    LOAD(5)    1      0 / 0                  same non-protocol status on all ranks
no_deferred_zero_offers           deferred   0/0/0       1    OK         0      0 / 0                  guard skipped (0 extra rounds)
immediate_all_empty               immediate  0/0/0       1    OK         1      0 / 0                  one terminal sentinel round
immediate_zero_group_one_rank     immediate  1/0/1       0    PROTOCOL   1      0 / 0                  sentinel vs group mismatch before wire
equal_bytes_different_bs_max      immediate  1/1/1       0    PROTOCOL   1      0 / 0                  equal product bytes caught by exact bs/max/order
max_count_8_eager_unchanged       deferred   1/1/1       1    OK         2      0 / 65536              eager wire unchanged
prefix_match_then_missing_group   immediate  2/1/2       0    PROTOCOL   2      24576 / 65536          first group safe; mismatch before second group
```

Every row above uses the same `Plan` object on all three ranks; rows with
`same_schedule=0` are simultaneous counterexamples to a plan-only (zero
exchange) compact decision. Negative controls also verified:
- status byte is excluded from descriptor equality, while `max_count` mismatch
  changes the descriptor;
- real `dspine2_merge_topk()` detects the order-swap corruption in naive
  compact merging (not tautological);
- eager (`naive_eager`) and naive Y10 (`naive_y10`) outcomes are recorded
  alongside agreement results; in equal-shape cases naive Y10 and eager agree,
  while in mismatch cases naive Y10 either fails on byte mismatch or silently
  corrupts merged output.

## Affected comparison paths

1. **Deferred resolve path** (`suffix_limit != 0`, `plan.spec_verify`):
   `step_plan_build` -> plan broadcast -> `forward_execute`
   `resolve_drafts(..., coordinated=true)` -> `run_drafts_budgeted` ->
   `Dspine2ShapeGuard::group/finish` -> `dspine2_draft_batch`.
   Compact only after exact agreement; all-deferred-none skips guard.
2. **Immediate propose path** (`suffix_limit == 0`):
   `forward_execute` end `finish()` -> `propose_batch(..., coordinated=true)` ->
   `plan_drafts` local live grants -> `run_drafts_budgeted` -> guard ->
   `dspine2_draft_batch`. A terminal sentinel round is paid even for empty
   batches.
3. **Uncoordinated/direct callers** (default arguments, tests/fabric-parity
   direct calls, direct `run_drafts_budgeted`): guard inactive,
   `shape_agreed=false`, original eager wire retained; no new collectives.
4. **Preflight**: patched peers advertise bit 5|6; old Y10 peers advertise bit
   5 only, so mixed revisions fail readiness before any drafter collective.
5. **Non-dspine2 drafters** (DFly2/DSpark/suffix paths) are unaffected by the
   Y10 compact wire guard.

## Limitations / preserved dissent

- H0 is false; if reviewers prefer plan-format expansion instead of runtime
  agreement, this patch does not change plan serialization. The agreement is
  deliberately fail-closed for any local-shape mismatch rather than trying to
  fall back to eager wire on a partially divergent group.
- CPU harness does not compile or run the actual HIP runtime, CUDA/HIP
  kernels, RDMA fabric, or hardware timing. It measures structural bytes and
  rounds only; no tok/s or hardware-latency claim is made.
- The 128-bit digest over extra state is a two-lane FNV-style hash, not a
  cryptographic proof against adversarial collisions. Wire-shape safety does
  not depend on the digest: exact shape fields are bytewise compared. The
  digest additionally closes historical SP/position/seq differences in the
  tested state space.
- Hardware/GPU resource failures inside `dspine2_draft_batch()` collectives
  remain existing fatal paths; the guard preflights local shape/buffer/load
  state and status-votes it, but cannot make an arbitrary device fault
  collective-safe.
- No hardware, service, cluster, or full-build validation was permitted in
  this cycle.

## Next executable step

On an authorized development/build machine (not here): apply
`work/d123/incremental.patch` to a fresh pinned-Y10 candidate copy with
`patch -p1`, add the harness cases to the regular runtime tests if desired,
and compile/run the existing runtime test target plus the new shape cases
before any fabric test. Then, only after independent review and authorization,
run the isolated 3-rank hardware protocol with the fault-injection cases
(divergent offer steps/historical SP/order/counts/zero groups/rank-local
load failure), confirm bit-6 preflight rejects mixed revisions, confirm every
mismatch returns the same error on all ranks before post-guard collectives,
confirm matching cases match eager merge bit-for-bit, and measure added inline
round latency on the target fabric. No approval is claimed here.
