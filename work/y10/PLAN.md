# Y10 PLAN - Pass-1 ships and merges only rows at depth < max_count

Lane Y10. Inputs read-only: `../reference-v8/kernels`, `cycle/a09`, `cycle/y07`.
Writes only under `work/y10/`. CPU only, one job, taskset core 1, 800 MiB.
[Local workflow details omitted.]

## Current full path

`dspine2_draft_batch` (dspine2.cpp:1746-1792), per drafter step:

1. `linear_bf16_to_f32(e, e.x_norm, e.w.head, rows, e.index_logits)`, `rows = bs * 8`.
2. `ops::dspine2_topk_local(... rows ...)` -> `dspine2_cand_ids/vals`, `[rows][1024]`.
3. Linear D2H of **all** `rows * 1024` ids and vals into `dspine2_pkt_local_pin`.
4. `sync_producer(e, uint32_t(p1_n))`.
5. `dspine2_allgather_topk(... rows, k_cand, ..., ordered=false, already_synced=true)`:
   AllGather of `rows*1024*8` bytes per rank (x3 on the wire), then a host merge of
   `rows` rows of `3*1024` keys into `dspine2_merged_ids_pin/vals_pin`.
6. Consumers read `merged_*` at row `(b*8 + j) * 1024`:
   slot-0 select (`j = 0`), sampled prefix stopping (`j < count[b]`),
   tail packing (`j < eff_max_count`, all `b`).

## Work to remove

Rows with `j >= max_count = max_b count[b]` are transported (D2H + 3x RDMA) and
merged on the host, then never read. `eff_max_count <= max_count` and
`count[b] <= max_count`, so the consumed set is exactly `j < max_count`.
Removed work = `bs * (8 - max_count)` rows of D2H, wire and merge. Nothing else.

## Assumptions

- `bs` and every `count[b]` are already required to be equal on all 3 ranks: the
  existing AllGather sends `rows*1024*8` equal bytes, and the tail loop's collective
  count is `eff_max_count`. So `max_count` is locally known and equal everywhere and
  no new collective is needed to agree the packet length.
- The Pass-1 merge is row-independent (per-row `keys/keep_buf/tmp_buf/bnd_buf` cleared
  per row, `hist` memset per row), so a row's output depends only on that row's input.
- `sizeof(float) == sizeof(uint32_t)` for the strided copy (already implied by the
  existing `n*4 + n*4` packet).

## Conditional end-to-end opportunity and counterargument

Per-rank Pass-1 payload `bs*max_count*1024*8` instead of `bs*8*1024*8`; wire x3.
Savings factor `8/max_count`: 1.0 at `max_count = 8` (nothing saved, nothing lost),
2x at 4, 4x at 2, 8x at 1. Counterargument: when every session already drafts 8 deep
the saving is exactly zero, and this is a *packet/merge* saving, not a token-rate claim.
No timing is claimed here; the coordinator times the original host merge separately.
The device work (GEMM rows, `topk_local`) is untouched, so no GPU time is saved.

## Minimal disproof

A CPU differential that merges the same synthetic 3-rank packet two ways (original over
all `bs*8` rows; patched over `bs*max_count` packed rows) and requires bit equality
of every live row plus bit-unchanged poison in every dead row. It must fail if the
destination mapping, the period, the gap, or the packet length is wrong.

## Exactness

For each live row the three ranks' 1024 (id, val) pairs are the same bytes as before,
in the same order; the merge is deterministic and row-local; the destination row is
`(b*8 + j)` in both cases. Therefore every consumed row is bit-identical. RNG,
error paths, `sync_producer` count, spin policy, capacity rejects and tests unchanged.

## Independent validation

Source-bound harness: the test extracts `dspine2_merge_topk` and the live-row plan
textually from the patched `dspine2.cpp` and from pristine reference-v8, so the
comparison cannot drift from the engine. Plus a static enumeration of every
`dspine2_merged_*_pin` read site in the patched tree.

## Future isolated hardware protocol (not run here)

Cross-build the patch on the dev machine, run the existing runtime tests, then on
isolated hardware A/B one workload with `count[b] < 8` and one with `count[b] == 8`,
asserting identical greedy tokens and measuring Pass-1 wall time.

## Retention and fallback experiment

Keep the change only if the differential is bit-exact and the preflight bit makes a
mixed revision fail closed. Fallback is the unpatched file: the patch is a pure
reduction of packet rows and reverts by deleting three hunks.
