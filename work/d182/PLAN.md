# D182 PLAN — whole-expert 224-group W2 host planner

Assignment: E neuron D182, core 0, work/d182 in the assigned worktree only,
`flock -x <cycle>/limits/0 taskset -c 0`, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` inside this work folder, <=650 MiB RSS,
<=64 MiB scratch, no actual kernel launches, no HIP/Cargo, no network, no
weights, no edits outside `work/d182`, no commits.

Read-only inputs (checksums in `inputs.sha256`, verified by `run.sh`):

- `compare-v1/e224`: `d168_mapper.hpp` (HMNL v1 packing + deep validation),
  `w2.hip` (`hm_w2_nm_fast8<224>`), `dense.hip` (`hm_w2_dense<224>`),
  `d5.hip` (`hm_w2_d5_fast8<224>`). `d169_bridge.hpp`/`d169_hip.hpp` are
  references for the earlier W1/W2 ring contract, not compiled.
- `e09/kernels/runtime/src/hm_ml5`: `hm_ml5_loader.h`, `.cpp`, `hm_ml5_json.h`
  (actual native loader ownership, spans, `fetch`, shard/span rules).
- Common briefs: `compare-v1/brief.md`, `wave-b.md`, `neurons/brief.md`,
  `events.md`, `review policy`, `frontier.md`. D168/D167/D142 reports
  bound the layout, scale/denormal semantics and unresolved backend gaps.

[Local workflow details omitted.]

## Decision

Implement one reusable, header-only host planner (`w2_planner.hpp`, namespace
`hm_w2p`) that bridges actual `hml5::Loader` rank-local whole-expert W2 spans
(OP_EXPERT_W2 / OP_EXPERT_W2_SCALE, OWN_EXPERT_SPLIT) to the three Q/e224
kernels: `Fast8` (`hm_w2_nm_fast8<224>`), `Dense` (`hm_w2_dense<224>`) and
`D5` (`hm_w2_d5_fast8<224>`). One whole native expert is one resident record:
no K-shard (75/75/74 changes output bits and is not qualified), no new layout,
no arithmetic change, no tolerance, no fallback, no silent model scan on the
hot path. Reuse D168's pinned `ShardMapper`/`validate_panel` for HMNL v1 and the
existing D5-MX 1088B-tile layout from `d5.hip` for D5.

The planner owns slot lifetime, validation and the host state machine, and
returns typed launch descriptors only (`begin` -> `Launch`; the caller would
launch; `complete` checks status/completion). No launch is performed here.

## Compact typed interface

- `Config {rank, capacity, layout, arena*, arena_bytes}`; `open` validates
  128B arena alignment, capacity `1..65535` (gridDim.y bound), checked
  `capacity*record_bytes`, zeroes the arena, allocates staging.
- `bind(loader, LayerKey{layer, group})`: scans loader metadata once, requires
  production geometry `expert_latent=1536`, `expert_hidden=7168` (224 groups),
  ranks=3, `n_experts<=512`, verifies every expected expert weight+scale pair
  in that layer/group: owner formula `512 -> 171/171/170` (same contiguous
  `base/rem` split as M `shard_ranks`), binding `OWN_EXPERT_SPLIT`,
  `unit_kind=3`, `unit_count=n_experts`, `BS_BOUND`, `split_axis=0`,
  reciprocal `pair`, tensor shape/dtype/size/range/alias, whole contiguous span
  (`run_count=1`, `run_bytes=total_bytes=off_hi-off_lo`, `file_off=abs_lo`),
  flags (`SP_SCALE` only on scale; reject `SP_STRIDED/SP_ALIAS/SP_REPLICATED`),
  span extent inside shard `data_base..data_base+data_len`. Stores per-owned-
  expert `(span_index, span snapshot)` for O(1) stale-span detection.
- `load(slot, expert, loader)`: requires an owned expert and an Empty slot;
  re-checks O(1) loader rank/span-count plus exact span snapshot (StaleSpan),
  fetches weight+scale via `loader.fetch` into a zeroed staging buffer, packs
  one whole-expert record, deep-validates HMNL (CRC, strides, padding, FNV) or
  D5 by construction+in-stream FNV, rejects any weight scale byte 255 (Scale),
  copies/seals, and zeroes staging (+ temp record for HMNL). Failure zeroes the
  destination slot and staging; the slot stays Empty.
- `begin(kernel, Batch{slots, masks, act, asc, y, err, dense_threshold},
  Launch&)`: O(slots) state/handle checks, O(1) buffer pointer/alignment/
  overlap/size checks, one `err==0` check, per-active-slot HMNL 128B header+CRC
  recheck (CorruptHeader -> latch fault + slot Dirty), `asc` power-of-two/non-
  zero/finite check O(slots*G) (Scale, no state change), then constructs `Launch`:
  - Fast8: HMNL record; grid `(24, S, 1)`, block `(256,1,1)`, shared 2048,
    args `(lay, masks, act, asc, y, N=1536, G=224, K_live=7168, err)`.
  - Dense: HMNL record; grid `(12, S, 1)`, block `(256,1,1)`, shared 4096,
    args `(lay, act, asc, y, N=1536, G=224, K_live=7168, err)`; no masks.
  - D5: D5-MX record; grid `(24, S, 1)`, block `(256,1,1)`, shared 2048,
    `dense_threshold` 1..33 required, args include masks and threshold.
  Slots are contiguous `0..S-1`, all Ready; one dispatch in flight per planner.
- `cancel(epoch)`: marks the in-flight dispatch cancelled; still requires
  `complete` (drain). `complete(epoch, stream_err)`: validates epoch, reads
  `*err`, returns `Outcome{status, epoch, y_ready}`. Success -> slots Ready,
  `y_ready=true`. Cancellation with zero errors -> `Cancelled`, `y_ready=false`,
  slots Ready (record never written by kernel). Stream error -> `Launch`;
  kernel status bits `1/2/4/8` map to `Geometry/Activity/Scale/Result`,
  combined/unknown -> `Kernel` with `kernel_err`; any fault -> slots Dirty,
  planner fault latched, `y_ready=false`.
- `zeroize(slot)`: refuses InFlight; secure-zeroes record bytes; Ready/Dirty ->
  Empty. `recover()`: fails `Recovery` while any dispatch is InFlight or any
  slot is Dirty; succeeds only after zeroization, clearing the fault latch.
  `close()`/destructor zeroes the whole arena and staging.
- `verify_slot(slot)`: optional deep diagnostic (recompute HMNL body FNV/header
  CRC/scale-255 or D5 digest); never called on the hot path.

## Costs (exact formulas, to be measured/verified in tests)

- Per expert native: 5,849,088 B (`5,505,024` weight + `344,064` scale).
- HMNL record: `128 + 224*(1536+32*768) = 5,849,216 B`; D5 record:
  `align128(1536*224*17) = 5,849,088 B` (no header).
- Slot arena: `capacity*record_bytes`. Peak pack extras (one load):
  - HMNL: staging 5,849,088 + D168 mapper scratch 26,112 + temp record
    5,849,216 = 11,724,416 B beyond arena (interface copy; counted).
  - D5: staging 5,849,088 + block/group scratch 1,088+1,024 = 5,851,200 B.
- Hot validation per dispatch: HMNL `S*(128 + 4*224)` = `1,024*S` bytes;
  D5 `S*4*224` = `896*S` bytes. No record body, native bytes, model experts or
  layers are scanned on the hot path; O(1) pointers/ranges + O(S) state +
  O(S*G) asc. Kernel record-read ceiling is `S*record_bytes` (5.85 MB/slot),
  so host hot bytes are <=0.0175% (HMNL) / 0.0153% (D5) of one record per slot.
- Sealed-once (per load) cost includes loader pread 5,849,088, HMNL map traffic
  5,849,088 read + 5,849,216 write, D168 deep validate 5,849,216 read,
  scale-255 scan 344,064 read, temp->slot copy 5,849,216 read+write, and
  zeroization writes (staging 5,849,088 + temp 5,849,216). D5 fetch+pack reads
  native once and writes record once, FNV in-stream, staging zeroized.

## Rival / disproof / tests

Rival: re-validate every record body (D168 deep FNV over 5.85 MB) on each
dispatch to catch arbitrary post-seal body mutation. Disproof: hot validation
cost would be O(active records * 5.8 MB) (e.g., 40 slots = 234 MB per step)
instead of <=41 KB, and still cannot prevent TOCTOU against a mutating device
without immutability. We instead seal body once, enforce record immutability
while resident/in-flight, recheck only the 128B HMNL header+CRC and asc hot,
catch body mutation at the device status tag / optional `verify_slot`, and
prove by test that post-seal body-byte mutation is accepted by `begin`
(no body scan) while `verify_slot` catches it, and header mutation is rejected
by `begin` with CorruptHeader/latch/dirty/recovery.

Permanent CPU fault tests (`test_d182.cpp`, g++ + clang++ + ASan/UBSan):
1. Native metadata 512-expert loader: bind per rank asserts 171/171/170 owned
   experts and contiguity; rejects wrong dims/ranks, missing/duplicate/extra
   spans, wrong op/own/axis/unit/pair, non-whole span (run_count/total),
   wrong flags (stride/alias/replicated/missing scale), owner mismatch,
   unpaired tensors, extent outside shard, wrong layer/group; header-only
   loader binds but load fails closed (no payload).
2. Real synthetic payload fixture (n_experts=3; generated bytes only, private
   temp file <64 MiB): load whole expert into HMNL and D5 slots, check header/
   digest/layout bytes against an independent D5 byte oracle, verify staging
   zeroization observable via slot zeroization, exact costs.
3. Faults: corrupt HMNL header (magic/CRC/stride/rank) at dispatch; stale span
   (mutate live span/file_off/count/loader ranks after bind); invalid scale
   (native scale byte 255 at seal; invalid asc 0/-0/-1/1.5/NaN/Inf/non-pow2
   at begin; kernel scale=4 at complete); kernel activity/result/shape/OR bits;
   stream error; cancellation before/without dispatch, double cancel, cancel
   then drain, cancel+error precedence; recovery failure (recover with
   in-flight, with Dirty slot, zeroize InFlight); stale epoch completion.
4. Geometry fail-closed: capacity 0/overflow/>65535, arena null/misaligned/
   short, S=0/S>capacity, layout/kernel mismatch, grid/block/shared exact for
   all three kernels, dense_threshold bounds, null/misaligned/overlapping
   buffers, non-zero err_flag, slots not Ready, sparse/non-contiguous slots.
5. Measured host cost: timed begin+complete loop for S=1/2/4/8 vs deep
   verify_slot; no hidden warmup/exclusions; report bytes formula and elapsed
   ns/step; RSS/scratch bounds asserted; no speed claim.

Mutation negative controls in `run.sh` (each must fail with a named marker):
disable HMNL header check, skip scale-255 scan, no-op record zeroization,
skip stale-span comparison.

Evidence level: L1 source/math + L3 host CPU tests. No GPU/HIP build, no device
parity, no real weights, no inference speed claim. Next consumer: Coordinator
E, to decide whether to adopt this typed planner/contract for the 224-group
whole-expert W2 path (and authorize a later real-launch/cross-build gate), or
reject the seal-once/header-hot split; no production change is made here.
