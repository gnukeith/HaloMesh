# d164 REPORT — layer-20 KV/global writes decoupled from live-suffix query/FFN/residual

Assignment C unconventional primary engineering, compare-v1, core 3, work/d164 only.
Inputs read-only: V=`reference-v8/kernels`, pinned/c17, compare-v1/{a113,mc1,mc2}.
Nothing committed, deployed, timed on hardware, or checked with HIP/Rust/Cargo.
Consumer: C / coordinator for the next cycle review.

## 1. Decision

**Yes for the decoupled class.** At layer 20 (`kCandidateLayer`) the KV-source and
global index writes for every old row depend only on layer-20 input `x_norm`
(layer-19 residual output): `gather_topk(wkv)` + `pack_window` (window KV),
`project_compressor` + `hm_compress` + `comp_key` + `rope_apply` + `ensure_pages` +
`dfly_global_kv_store` + `hm_kv_pack_pages` (global source-20 KV and index keys). They
do not depend on layer-20 Q, index scoring/selection (`topk_pos`, `cand_ids`),
attention, WO, FFN or the residual update.

Existing causal-cone coverage already slices only layers 21..39: V
`runtime_internal.hpp:1743-1765` (`YocoPlan`), `schedule.cpp:80-99` (`spans` returns
one full span for `layer <= kCandidateLayer`), `forward.cpp:1839-2050` (`target_stage`,
`do_late_kv_prologue` at `forward.cpp:1034-1047`). c17 adds `late_dead`
(`schedule.cpp:60-66`) which only elides layer-20 candidate-block wire/validation for
dead chunks. No existing path avoids layer-20 query/FFN/residual work for old rows.

Patch behavior (when YocoPlan is active and the batch is eligible):
- Source-only rows still execute normalize, wkv/pack_window, compressor, index-key
  generation, page allocation/packing, DFly global store and window-ring updates in
  row order.
- Full layer-20 query/attention/WO/FFN/residual runs only for rows consumed by layer
  21's processed spans: union over sorted endpoints `E` of
  `[max(0, begin(21,E) - (kWindow-1)), E)`.
- All layer-20 derived state for old rows (global KV pages, index keys, window ring,
  candidate blocks needed by compact layers, captures, draft state) is preserved.

## 2. Original and strongest qualifying references

- **Original**: V as pinned, default runtime options (`HALOMESH_YOCO_SKIP=1` default,
  `HALOMESH_DIST_INDEX=0`, `HALOMESH_V16_PAIR_QKV=1`, tier1 off).
- **Original no-cone control**: V with `HALOMESH_YOCO_SKIP=0`.
- **Original with dist-index enabled**: V with `HALOMESH_DIST_INDEX=1`, showing the
  pre-c17 distributed-index wire path.
- **Strongest qualifying mode**: pinned/c17 candidate with `HALOMESH_YOCO_SKIP=1`,
  `HALOMESH_DIST_INDEX=1`, world size 3, solo prefill, tier1 off. It adds c17's
  shared index table and dead-block wire elision/direct frame; layer-20 query, FFN
  and residual still run on all 409600 rows.
- **Candidate**: V + `patch/layer20_decouple.patch` and, for strongest-mode
  comparison, c17 + `patch/layer20_decouple_c17.patch`.

## 3. Hypothesis versus rival and exact patch

- **H1 (kept)**: layer-20 KV/global writes can stay on the full batch with their
  original shapes while query/attention/WO/FFN/residual moves to live-suffix rows.
- **Rival R1**: prefix captures, future decode/spec continuation, draft seeds or
  layer-21 kv_only window rows need layer-20 hidden output of old rows. State
  simulator checks captures, ring snapshots, draft taps, decode and speculative
  verify continuation.
- **Rival R2**: clipping live rows changes reduction shape. Patch keeps all source
  projections at full-batch runs, keeps the original non-paired path (falls back to
  the original full path when `prompt_shape(...).original <= 16` where paired QKV can
  apply), and reuses `prompt_shape`/`ProjectionSlice` (`launch`/`tile` preserve the
  16/17 BF16 WMMA boundary, FP8 64/65 split-K boundary and 4096-block/grouped tile
  offsets; see `test_projection_slices` in test_runtime). `hc_post` fused/separate
  kernels use the same FMA/XOR order by construction (`hip/ops.hip`,
  `runtime_ops.hip:595-634`).
- **Rival R3**: old-row candidate blocks/index keys are needed. Source pass writes
  all index keys; compact-layer live rows are inside the layer-20 live set, so their
  candidate blocks are produced. Negative control drops source-only KV/index keys and
  fails parity.

Patch files:
- `patch/layer20_decouple.patch` (322 lines against V)
- `patch/layer20_decouple_c17.patch` (323 lines against c17 candidate)
- Adds `YocoPlan::layer20(base,count)`, adds `query_only`/`packed_rows` to
  `do_attention_layer`, adds `do_layer20_source` (full-batch KV/index source),
  and target_stage dispatch. Fallback to the original path for `!yoco.active()`,
  `e.pipe`/`e.owner`, `shape>=0`, `cp_capture`, multi-run batch, row0!=0,
  non-text slot, image rows, `spec_verify`, and `original <= 16`.

## 4. Executable artifact and reproduction

Host harness from extracted actual planner text (SHA-256 provenance in
`extracted/provenance.txt`): V `YocoPlan`/`schedule.cpp`, c17
`YocoPlan`/`schedule.cpp` + `dist_index.hpp`, and both patched planners. No external
code execution, no HIP, no hardware, no network.

Run from the worktree (script sets `TMPDIR`, `PYTHONDONTWRITEBYTECODE=1`,
`ulimit -c 0 -f 16384 -v 665600`, and uses `flock -x .../limits/3 taskset -c 3`):

```sh
cd work/d164 && ./run.sh
```

Observed final run: exit 0, `peak=278004 KiB` for the whole `run.sh` (compile+run,
max RSS under 650 MiB), harness-only peak earlier `77948 KiB`; `results.txt` holds
all output. `run.err` was empty on the final run (malformed checks are printed to
stdout/results, not stderr).

## 5. Planner checks and cases

Planner invariants (V, c17, d164, c17+d164): **2222 checks, 0 failures**. For every
chunk of every scenario: source/full spans cover the batch with no gap/overlap;
`layer20` full rows equal the union of layer 21 processed rows and the direct
endpoint formula; inactive plans return one full span. Constructor adverse cases:
28/28 rejected/inactive (late_flags=0, spec_verify, image rows, image row kind,
decode slot, two slots, zero prompt) with full-span fallback.

State simulator (bit-exact symbolic model around actual planner): compares
persistent state digest (global KV pages 2/8/14/20 validity+values, layer-20 index
keys, all 40 layer rings, compressor state, capture ring snapshots, draft xnorm
captures, seed snapshots, progress), intermediate hidden trace for all live rows,
prefill outputs, decode continuation output and 4-row speculative verification
continuation, plus exact failure status/row.

| case | coverage | result |
|---|---|---|
| `endpoint_aligned` (E=4096) | emitting endpoint, no cuts/prefix | PASS parity V/d164 + c17/c17d164 |
| `endpoint_unaligned` (E=3975) | non-page endpoint, cut 1024, prefix 3968 | PASS both |
| `endpoint_emit_gap` (E=10000) | cut 3456, emitting row abs 3499, prefix 9984, leading/live/trailing spans, decode+spec continuation | PASS both |
| `nonaligned_chunks` (E=69650) | chunks 2051/7925/4096/8192, 4 cuts, prefix 69632, decode+spec continuation | PASS both (31 split steps) |
| `ragged_small` (E=4096) | chunks 16/100/3980 across chunk boundaries | PASS both |
| `small_fallback` (E=4100) | final 4-row block `original=4<=16` falls back | PASS, fallback gate observed |
| `image_fallback` | `n_image_rows=1` and row kind=2 | PASS, split_steps=0 |
| `spec_plan` | `spec_verify=1` prefill plan | PASS, split_steps=0 |
| `malformed_dead` | nonfinite hidden at layer-20 input row 100 | both reject layer=20 ffn=0 op=normalize row=100 |
| `malformed_live` | nonfinite hidden at row 2000 | both reject layer=20 ffn=0 op=normalize row=2000 |
| `poison_dead_l20` | candidate poisons skipped layer-20 output rows after FFN, plus continuation | PASS, no leak |
| `max_endpoints` | 10 endpoints (7 cuts + prefix + total + emitting row) | PASS both |
| `full_409600` | 100 x 4096 chunks, endpoint 409600 | PASS both, 100 split steps |

Malformed hidden values fail closed at the same stage/row because the source prepass
normalizes all batch rows before skipping any query work.

## 6. Negative controls (7/7 detected)

| control | expected failure | observed |
|---|---|---|
| drop layer-20 global KV for source-only rows | missing old KV pages | detected (arm failed during later live read) |
| drop layer-20 index keys for source-only rows | missing compact index keys | detected |
| drop layer-20 ring update on source-only spans | ring order/window stale | detected |
| use `begin(21,E)` instead of `begin(21,E)-127` | missing 127-row lookback | detected: hidden_trace mismatch (`3525715768299617850 != 12993066536921162779`) |
| drop layer-20 FFN on live rows | live residual wrong | detected: state_digest mismatch |
| prewrite ring before live attention | ring clobbers earlier windows | detected |
| drop layer-20 index query on live rows | missing topk/candidate blocks | detected |

Observation from the boundary control: dropping the 127-row layer-21 kv_only lookback
band changes live intermediate hidden states (`hidden_trace`) but did not change the
final state digest or endpoint output in this model because the difference band never
reaches the last 128 rows referenced by endpoint captures/final ring or the emitting
row. The patch keeps these rows to preserve exact hidden/reduction behavior; this is
recorded as a negative/open observation, not exploited.

## 7. Actual 409600 logical counters (not throughput)

Scenario: 409,600-token prompt, 100 x 4096 chunks, endpoint E=409600, no cuts/prefix.
Counters are logical row/call/byte counts computed from the actual planner and
c17 `dist_index.hpp`; **no throughput prediction, no elapsed-time evidence**.

| counter | V_orig_default | V_no_cone | V_dist_default | C17_strong | D164_candidate |
|---|---:|---:|---:|---:|---:|
| layers0_19_full_rows (20 layers) | 8,192,000 | 8,192,000 | 8,192,000 | 8,192,000 | 8,192,000 |
| layer20_source_rows | 409,600 | 409,600 | 409,600 | 409,600 | 409,600 |
| layer20_full_query_rows | 409,600 | 409,600 | 409,600 | 409,600 | **2,559** |
| layer20_full_attn_rows | 409,600 | 409,600 | 409,600 | 409,600 | **2,559** |
| layer20_wo_rows | 409,600 | 409,600 | 409,600 | 409,600 | **2,559** |
| layer20_ffn_rows | 409,600 | 409,600 | 409,600 | 409,600 | **2,559** |
| layer20_residual_rows | 409,600 | 409,600 | 409,600 | 409,600 | **2,559** |
| layer20_index_query_rows | 409,600 | 409,600 | 409,600 | 409,600 | **2,559** |
| layer20_candidate_block_rows | 409,600 | 409,600 | 409,600 | 409,600 | **2,559** |
| layer20_q_projection_rows | 409,600 | 409,600 | 409,600 | 409,600 | **2,559** |
| layer20_source_normalize_rows | 409,600 | 409,600 | 409,600 | 409,600 | 409,600 |
| layer20_source_wkv_rows | 409,600 | 409,600 | 409,600 | 409,600 | 409,600 |
| layer20_source_pack_window_rows | 409,600 | 409,600 | 409,600 | 409,600 | 409,600 |
| layer20_source_comp_kv_rows | 409,600 | 409,600 | 409,600 | 409,600 | 409,600 |
| layer20_source_comp_key_rows | 409,600 | 409,600 | 409,600 | 409,600 | 409,600 |
| layer20_source_pages_rows | 409,600 | 409,600 | 409,600 | 409,600 | 409,600 |
| layer20_source_ikey_rows | 409,600 | 409,600 | 409,600 | 409,600 | 409,600 |
| layer20_ring_update_rows | 12,800 | 12,800 | 12,800 | 12,800 | 12,928 |
| layer20_table_fill_rows | 409,600 | 409,600 | 409,600 | 0 | 0 |
| layer20_dist_calls | 0 | 0 | 93 | 93 | **1** |
| layer20_dist_rounds | 0 | 0 | 465 | 97 | **3** |
| layer20_dist_wire_posted_bytes | 0 | 0 | 3,902,226,432 | 815,218,688 | **26,214,396** |
| layer20_dist_wire_received_bytes | 0 | 0 | 7,804,452,864 | 1,630,437,376 | **52,428,792** |
| layer20_dist_validate_wire_rows | 0 | 0 | 380,928 | 380,928 | **2,559** |
| layer20_dist_dead_validate_rows | 0 | 0 | 0 | 376,832 | **0** |
| layer20_dist_dead_validate_d2h_bytes | 0 | 0 | 0 | 3,087,007,744 | **0** |
| layers21_39_kv_only_rows | 2,413 | 0 | 2,413 | 2,413 | 2,413 |
| layers21_39_full_rows | 24,320 | 7,782,400 | 24,320 | 24,320 | 24,320 |
| layers21_39_index_query_rows | 5,120 | 1,638,400 | 5,120 | 5,120 | 5,120 |

**Candidate vs strongest C17_strong (deltas):** layer-20 full query/attn/WO/FFN/
residual/index/candidate-block/Q rows all `409,600 -> 2,559 (-407,041, -99.375%)`;
dist calls `93 -> 1`; rounds `97 -> 3`; posted wire bytes
`815,218,688 -> 26,214,396 (-789,004,292)`; received wire
`1,630,437,376 -> 52,428,792`; wire-validated rows `380,928 -> 2,559`; dead-block
local validation rows `376,832 -> 0` and its D2H bytes `3,087,007,744 -> 0`.
Required source/KV work stays at `409,600` rows for every source counter. Overhead:
ring tail-update rows `12,800 -> 12,928 (+128)`, and one extra span launch/ring
update call path on split chunks (not timed).

Existing coverage note: V with yoco enabled already removed layers 21..39 dead work
(`7,782,400 -> 24,320` full rows, `0 -> 2,413` kv_only rows) and V_orig vs C17
shared table removes `409,600` layer-20 page-table fill rows (plus layers 2/8/14 not
tabulated here). D164 targets the previously untouched layer-20 query/FFN/residual
class.

## 8. Conditions for total improvement and evidence level

Per directive, one exposed phase fraction `f` at relative speed `s` with added cost
`h` gives `1/(1-f+f/s+h)` under fixed overlap. `f` is unmeasured here; no elapsed
complete matched work, native model parity, or hardware measurements exist. `h` is
counted only as +128 ring-update rows (and extra span bookkeeping), not time. A 3x
whole-request gain would require `f(1-1/s)-h >= 2/3`, which this study cannot
evaluate. **Evidence level: L1 source/arithmetic + L2 planner/state simulation.**
No L3/L4 timing or silicon parity is claimed.

## 9. Limitations and next consumer

- No HIP build or device execution was authorized; patch syntax/semantic review is
  source-based. A dev-machine build must still compile and run the existing device
  tests (`test_runtime`, `test_index_shared`, `test_dist_index_caller`,
  `fabric_preflight`) and check bit-identical outputs on real kernels.
- Simulator models persistent state and live hidden dependencies with deterministic
  hashes, not exact BF16/FP8 arithmetic; `ProjectionSlice`/fused-epilogue exactness
  is argued from source contracts (`test_projection_slices`, `hc_post` comments) and
  needs L3 device parity confirmation.
- Phase fraction `f` and slowdown/overlap effects are unknown; no throughput claim.
- Next named consumer: C / coordinator for independent paired review and a future
  authorized dev-machine L3 parity/usefulness check. Full artifact checksums:
  `manifest.sha256`; detailed counters and logs: `results.txt`.
