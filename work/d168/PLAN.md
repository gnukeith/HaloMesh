# D168 PLAN — published routed W2 -> A139 HMNL panels

Assignment: E neuron original implementation, lane `work/d168`, own worktree only,
core 7, one job, `flock -x <cycle>/limits/7 taskset -c 7`, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR` inside this folder, <=650 MiB RSS, <=64 MiB
scratch. Read-only inputs only: `neurons/` root text + source, M loader
(`e09/kernels/runtime/src/hm_ml5/`), `public/flash/*-header.bin` (headers only, no
weights), and `compare-v1/{a139,d145-recheck,d142}`. No hardware, HIP build,
network, payload inspection, services, delegation, tracked/checkout edits or
commits. Host tests use only generated synthetic bytes.

## Decision

Build and test one streaming, byte-invertible mapper from the published routed W2
layout to A139 HMNL v1 panels, with deep validation, inverse, corruption controls,
A139 kernel host replay error-tag checks and memory accounting. **Production stays
blocked** if M loader cannot supply the device contract: 3-rank K-shard alignment
75/75/74 (G=75,75,74; K_live=2400,2400,2368) is not produced by the loader, the
loader assigns whole experts 171/171/170 to 3 ranks, and no supplied source
defines a cross-rank reduction order matching native full-K W2. Conditional
options are tested separately and do not enable production.

## Current path and cost (from supplied headers/source, no payloads)

- Published routed W2 per expert: `w2.weight` U8 [1536, 3584] = 5,505,024 B;
  `w2.weight_scale` U8 [1536, 224] = 344,064 B; total 5,849,088 B. Low nibble is
  k=2q, high nibble k=2q+1; 16 packed bytes and one E8M0 scale per 32-element
  block; scales are linear [N, K/32] in the published transport (official serving
  uses a different CuTe 6D scale layout).
- P flash headers: 37 MoE layers (36 pattern pairs + 1 MTP layer), 512 experts
  each = 18,944 routed W2 experts, every weight [1536, 3584] U8 and scale
  [1536, 224] U8 verified by header audit; packed routed W2 bytes
  110,805,123,072 (main 36 layers 107,810,390,016; MTP 2,994,733,056). Whole
  checkpoint tensor byte total 258,257,436,246; routed W2 is 42.90% of it.
- Native K=7168 = 224 groups of 32. A139 `hm_w2_nm_fast8<75>` accepts only
  `1<=G<=75` and `32(G-1)<K_live<=32G` per slot (`w2.hip:92-102`). Therefore one
  full native expert cannot be one A139 record; the natural 3-rank split is
  [75,75,74] groups.
- M loader binds every expert tensor `OWN_EXPERT_SPLIT` with `unit_count=512`
  (`hm_ml5_loader.cpp:451-466`, MTP at 562-577); `shard_ranks(3)` gives ranks
  171/171/170 experts and one full-tensor span per expert (`1063-1078,1195-1200`).
  It refuses `OWN_COL_SPLIT` on expert scale tensors (`856-863`), so aligned
  per-group K shards are unrepresentable; any column split would also be byte-
  unaligned for weight (3584/3 -> 1195,1195,1194 bytes, not 16-byte groups).
  Header-only captures cannot fetch payload (`1276-1297`, `ST_ERR_STATE`).

## Work to remove / keep minimal

No second engine layout, no weight re-encoding, no alternate arithmetic, no
tolerance, no fallback, no full native mirror for conversion. One mapper source
with one layout definition; one test program with an independent dense oracle,
A139 host replay, corruption controls and memory table; one header-only audit.
Do not change any input or engine source.

## Assumptions and contract

- Input is the published linear transport layout from the safetensors headers:
  row-major weights [N, K/2] and linear scales [N, G_total]; not the CuTe swizzled
  serving layout. All 256 scale byte values including 0 and 255 are preserved by
  the mapper (255 is rejected later by A139 kernel as `scale`).
- Output is HMNL v1 per rank record: 128 B header (magic/version/hdr/align/flags/
  rank/N/G/K_live/body_size/strides/FNV64 body/CRC32 first 120 B), then G blocks;
  each block = scale section padded to 128 B + 32 nibble columns padded to 128 B
  (row-pair nibbles low even row, high odd row); all section/tail padding zero.
- Geometry K-shard rule: groups split contiguously by balanced ranks; production
  224 groups / 3 ranks = 75,75,74; K_live per shard = 2400,2400,2368; each shard
  keeps full N=1536 rows. Synthetic cases allow tail K within the last shard.
- Where the source is silent (cross-rank reduction order, native Blackwell/Hopper
  kernel math, target FP denorm mode), treat as unknown and block production.

## Conditional opportunity and counterargument

If an authorized loader/TP contract supplies aligned K-shard native slices and
defines the reduction, the mapper makes A139 panels byte-exact with +384 B/expert
headers (main 36-layer layout 107,817,467,904 B; +MTP 110,812,397,568 B). Streaming
one block at a time avoids a second full-expert native mirror: working set beyond
persistent destination is one 26,112 B block scratch (N=1536). Counterargument:
the loader currently gives full 224-group experts, `w2.hip` has no header/CRC/FNV
validation, A139 partials use local `g%8` wave grouping so 3-shard partials are
not generally bit-identical to a full 224-group fast8 reduction, and total
persistent memory is ~100 GiB; no speed or parity claim is possible without
defined native semantics and hardware measurements. Hence block production.

## Minimal disproof / negative controls

- Any byte mismatch in native -> panel -> native (including random tail nibbles,
  scale 0/255, odd N high nibble zero, section padding zero) fails the lane.
- Any corrupted header field, reserved byte, length, stride, CRC, FNV, padding
  byte, odd-N high nibble, or payload byte must be rejected by the named check;
  shallow validation accepting a payload flip is the expected negative control
  while deep validation rejects it and kernel output changes.
- Any A139 error tag (`shape=1`, `activity=2`, `scale=4`, `result=8`) mismatch
  against the source replay fails. Full native G=224 called with `<75>` must
  return `shape`; sharded 75/75/74 records must satisfy the kernel bounds.
- If loader rank simulation still yields 171/171/170 whole experts and no
  aligned 75/75/74 K spans, or no source defines reduction, production remains
  blocked regardless of mapper correctness.

## Exactness, validation and lifetimes

Strict host FP (`-ffp-contract=off -fno-fast-math`, explicit add/mul/fma in the
A139 replay), bitwise comparisons only. Mapper is byte-level exact and does not
interpret scales except preservation. Validation checks all HMNL v1 fields,
expected rank/N/G/K_live, exact length, zero padding, odd-N pad, header CRC32 and
optional deep body FNV64; inverse refuses unvalidated/deep-invalid input before
writing output. Publish sequence: build into private staging, run full validation
and byte-exact inverse comparison against source, only then publish; on any
failure clear staging, keep old layout untouched, no retry/fallback. Inputs and
published panels are immutable until dispatch completion; native storage is
reclaimed only after validation.

## Independent validation

`check_headers.py` independently parses params.json and all 13 P flash header
JSONs (bounds-checked, no payload) and prints tensor counts/shapes/byte totals.
`d168_mapper_test.cpp` uses its own synthetic generator, independent dense row
oracle, A139 kernel host replay (source `w2.hip` included read-only) and fault
matrix. Tests cover synthetic N (1..1536, odd/even), G (1..75 and split totals),
K_live tails, U slots, 4 FP denorm modes, exception tags, 75/75/74 rank splits,
all padding/corruption classes, streaming scratch bound and all-layer memory
counts. Host replay is L3 only; no device/HIP claim.

## Future isolated hardware protocol (not run)

Coordinator E cross-builds unchanged `w2.hip` on the dev/build machine after
loader/TP/reduction contract is fixed; device differential compares exact bits
against this host oracle for every slot/rank and all scale/activity/result tags;
then matched dense control and full-work measurements. No cluster push before
independent paired review and explicit authorization.

## Retention / fallback / deliverables

All artifacts stay in `work/d168`; no engine edits. If mapping/validation fails,
fallback is the unchanged native published path with no panel switch. Removing
`work/d168` removes everything. Deliverables: `PLAN.md`, `d168_mapper.hpp`,
`d168_mapper_test.cpp`, `check_headers.py`, `run.sh`, `results.txt`, `REPORT.md`,
`manifest.sha256`, `inputs.sha256`; no binaries or scratch retained.
