# A22 Phase A: Lossless Multi-Run (2..8-Stream) FFN HIP Graph Caching

## Summary

A22 Phase A implements bounded, exact-key HIP graph capture and replay for the 40 FFN stages of multi-run (`R in {2, 4, 8}`) decode batches stacked on Candidate A v2 (`db0143abed1c91c5c69f984f0cd69f7df934949d` + `cand_a_v2_overlay_vs_b8.patch`).

Solo graphs, the CP graph path, all 40 attention stages, all 8 index stages, RDMA collectives, Engram I/O, and rollback logic remain untouched in behavior. Admission is opt-in via `HALOMESH_MULTIRUN_FFN_GRAPHS=1` (default `0`), disabled unconditionally when `HALOMESH_HIP_GRAPHS=0` or `HALOMESH_CP_GRAPH=1`, and hard-bounded to one executable cell per `(fabric_slot, layer)` (`40 * fabric_slots` cells; 80 cells for 2 fabric slots, capped at `64 * 40 = 2560`).

All 14 dedup multi-run matrix shapes (`T in [2, 64]`) are admitted. The single grouped matrix shape (`8x9`, `T=72`) and all `T >= grouped_min` (`65`) batches are explicitly excluded (`MrFfnDenyReason::GroupedPath`) because `hm_moe_route_topk6_fp32` issues `hipMemsetAsync` on `e.moe_counts` (`kernels/hip/ops.hip:283`), which remains uncaptured until qualified on `gfx1151`.

## Artifact Digests (SHA-256)

| Artifact | Lines | SHA-256 |
|---|---:|---|
| Base commit (`b8`) | - | `db0143abed1c91c5c69f984f0cd69f7df934949d` |
| Input `cand_a_v2_overlay_vs_b8.patch` | - | `3fd287f12ba95630f7809ae304c1d7761888a71e80c0b2bbe0285eef551508ac` |
| `a22_ffn_graphs_delta_vs_cand_a_v2.patch` | 925 | `635510cfe8adeae3f0d0abd700c1733dfc16b639fb3817de5f1e92b8f6999911` |
| `a22_ffn_graphs_overlay_vs_b8.patch` | 14454 | `9436f2a9d0c30084a53246d6100fd18a1aa2b8f7b9d81b2c0001db398587b7f4` |
| `test_a22_multirun_ffn_host.cpp` | 522 | `bd5d86b27fdbb7c0226885ca8f5933cabaf5920dcc47982a0b30a6592091c798` |
| Patched `kernels/runtime/src/multirun_ffn_graph.hpp` | 496 | `70ee4868691d2f0a7b40177706dc759c26f560dbd026d4f827e55980906ef089` |

Git blob IDs (Candidate A v2 -> A22 Phase A):

- `kernels/runtime/src/multirun_ffn_graph.hpp`: `(new)` -> `4c1aa2a33a7e8bca0cd60e8f9641d881e0c42110`
- `kernels/runtime/src/runtime_internal.hpp`: `be7324487c58ff7d50bf31063129593380a76251` -> `40ee846c8c3f0d5a77a3a222e26bb3c7f3170fbb`
- `kernels/runtime/src/engine.cpp`: `02f7f0491ac9693bdb36dc66755d9bce3ca835b5` -> `a5e4e4aab72e98ad898dcf3efa65196c54437b16`
- `kernels/runtime/src/forward.cpp`: `c946bdaea1996d1bf87222c04201489275debab2` -> `f5a5a0d91c54484b397232945c60afffc3e4c338`

Patch verification:

- `git apply --check --whitespace=error-all` and reverse `--check` passed for both patches.
- No staging prefixes remain in any `diff --git`, `---`, or `+++` header.
- `diff -ruN` confirmed `b8 + cand_a_v2 + delta == b8 + overlay == patched tree` byte-for-byte.

## Runtime Toggle and Lifecycle Contract

- `HALOMESH_MULTIRUN_FFN_GRAPHS` (`0` or `1`, default `0`): parsed in `runtime_options()` via the existing strict integer parser (rejects empty, out-of-range, and trailing junk).
- Included in `fabric_readiness_signature()` right after `e.hip_graphs` so all three ranks must match at startup.
- `HALOMESH_HIP_GRAPHS=0` or `HALOMESH_CP_GRAPH=1` skips allocating `e.mr_ffn_graphs` and disables admission completely (`MrFfnDenyReason::Disabled` / `CpOn`).
- `e.mr_ffn_graphs` is created once at `engine_connect_fabric()` with monotonic `e.mr_ffn_epoch` (never wraps; `UINT64_MAX` fails closed with `HM_ENGINE_E_PROTOCOL`).
- Shape conflicts in an occupied `(fabric_slot, layer)` cell never evict or destroy executables during an unfenced step; they run the unchanged eager path and increment `stats.miss_conflict`.
- A `slot.tx` pointer mismatch against an occupied cell with the same epoch, slot, layer, and shape returns `HM_ENGINE_E_PROTOCOL` immediately (`MrFfnLookup::TxMismatch`).
- `purge_rank()` calls `disable_admission()` immediately on entry, fences if resident executables exist and streams are quiescent, destroys every executable via `DecodeGraph::reset_checked()`, advances `e.mr_ffn_epoch` monotonically, and leaves admission disabled if any sync, precondition, epoch, or destroy fails.
- `workspace_free()` destroys every executable via `DecodeGraph::reset_checked()` after the existing stream quiesce/sync check and resets `e.mr_ffn_graphs`.

## 40-Layer FFN Capture-Safety Audit

Every backbone layer `0..39` in `kernels/runtime/src/loader.cpp:1844-1869` is an MoE layer (`experts_count == 384`, `moe_topk == 6`, shared expert at index `384`). There are zero dense FFN layers in the 40-layer backbone. `check_mr_ffn_layer()` still rejects any layer with `hc_ffn_rows != 24`, non-replicated `hc_ffn_fn`, non-replicated or FP8 `gate_w`, `experts_count != 384`, `moe_topk != 6`, null `experts_dev`, or null `gate_bias_all`.

| Layers | Special Flags | Engram Inside FFN? | Index Layer Affects FFN? | Capture Status (`T in [2, 64]`) | Notes |
|---|---|---|---|---|---|
| 0 | None | No | No | Captured | `is_engram_layer(layer+1)` only skips post-FFN fuse outside the captured lambda |
| 1 | `is_engram_layer(1)` | No | No | Captured | `apply_engram` runs only when `!ffn` (`forward.cpp:1441`); swaps `cur` bank and clears `normalized`, both keyed |
| 2 | `is_kv_source`, `is_index_source` | No | No | Captured | KV/index logic runs only when `!ffn` |
| 3..7 | None | No | No | Captured | Identical MoE FFN path |
| 8 | `is_kv_source`, `is_index_source` | No | No | Captured | KV/index logic runs only when `!ffn` |
| 9..12 | None | No | No | Captured | Identical MoE FFN path |
| 13 | None | No | No | Captured | `is_engram_layer(layer+1)` only skips post-FFN fuse outside the captured lambda |
| 14 | `is_engram_layer(14)`, `is_kv_source`, `is_index_source` | No | No | Captured | `apply_engram` runs only when `!ffn`; `buffer_b` and `normalized` are both keyed |
| 15..19 | None | No | No | Captured | Identical MoE FFN path |
| 20 | `is_kv_source`, `is_index_source` | No | No | Captured | KV/index logic runs only when `!ffn` |
| 21..23 | None | No | No | Captured | `hc_mean` runs only when `!ffn` (`forward.cpp:1489`) |
| 24 | `is_index_source` | No | No | Captured | Index logic runs only when `!ffn` |
| 25..27 | None | No | No | Captured | Identical MoE FFN path |
| 28 | `is_index_source` | No | No | Captured | Index logic runs only when `!ffn` |
| 29..31 | None | No | No | Captured | Identical MoE FFN path |
| 32 | `is_index_source` | No | No | Captured | Index logic runs only when `!ffn` |
| 33..35 | None | No | No | Captured | Identical MoE FFN path |
| 36 | `is_index_source` | No | No | Captured | Index logic runs only when `!ffn` |
| 37..39 | None | No | No | Captured | `hc_mean` runs only when `!ffn`; final norm runs outside captured lambda |

### Inside-Capture Dependency Audit (Pointers, Scalars, Buffers, Scratch)

| Step in FFN Lambda | Reads / Writes | Stability & Keying Proof |
|---|---|---|
| `ops::hc_proj_sinkhorn` (`T in [2..16]`, `tier1=1`, `replicated=1`, `rows=24`) | Reads `cur` (`h_bf16` or `h_bf16_b`), `L.hc_ffn_{fn,scale,base}`; writes `e.hc_mix`, `e.hc_ffn24`, `e.hc_partial`, `e.hc_counters`, `e.device_error` | `buffer_b` and `tier1` in key; `hc_counters[0..24]` self-reset to 0 before return (`runtime_ops.hip:286,307`); no host collective or memset |
| `project_hc` + `hm_mhc_sinkhorn_fp32` (unfused) | `T in [2..8]`: `k_hc_proj_split` (self-resets `counters[0..23]` at `runtime_ops.hip:204`); `T in [9..64]`: `k_hc_proj_rows` + `k_hc_proj_finish` (no counters); then `sinkhorn` | `replicated=1` guarantees no `allgather_columns` host collective; fixed workspace pointers only |
| `ops::hc_pre_rmsnorm` (only when `!batch.normalized`) | Reads `cur`, `e.hc_attn24` (`base==0`), `L.ffn_norm`; writes `e.x_norm`, `e.device_error` | `normalized` and `buffer_b` in key; fixed workspace pointers |
| `linear_bf16_to_f32` (gate) | Reads `e.x_norm`, `L.gate_w`; writes `e.gate_logits`, `e.device_error` | `gate_w.replicated && dtype != F8`; `source.original == n && source.offset == 0` ensures `ProjectionSlice::launch == n` (never calls `padded_projection` or `hipMemsetAsync`); `dense.hip` launches pure kernels only |
| `ops::moe_route` (only when `!fused_dedup`) | Reads `e.gate_logits`, `L.gate_bias_all`, `L.gate_bias_vl_all`, `e.row_kind_dev`; writes `e.gate_ids`, `e.gate_routes` | Text-only gate (`n_image_rows==0`, all `row.kind==0`); fixed workspace addresses; pure kernel launch |
| `hm_topk6_dedup_schedule[_u2]` or `hm_moe_decode_dedup[_u2]` | Reads `e.x_norm`, `L.experts_dev` / `L.experts_u2_dev` (including shared expert at index 384), `e.gate_ids`, `e.gate_routes`, `L.gate_bias_all`, `e.moe_dedup_scratch`; writes `partial` (`slot.tx` when `mapped=1`, else `e.moe_f32` sized `kMaxRows*kHidden*4`) | `T in [2..64]`, `base==0`, `offset==0`, `kDedupChunkRows==64` guarantees exactly 1 tile iteration with `tile.original == T >= 2`, so `hm_moe_persistent_fast*` is never called; `build_schedule` and `dedup_quant` overwrite schedule/input slots before reads; `u2`, `tier1`, `mapped`, `tx`, `counts` all in key; zero `hipMemsetAsync` or host sync |
| Excluded: `OutputReduction::begin/finish`, `sync_producer`, RDMA allreduce, `hc_post`, `record_consumed` | Run strictly outside the captured lambda | Same boundary as solo FFN graphs (`forward.cpp:1533-1594`) |

Notes:

- `kernels/hip/linear.hip:29` caches `HALOMESH_TIER1_FUSIONS` in a function-local `static const` on first `launch_dedup` call. Under normal startup `engine_connect_fabric` freezes `e.tier1_fusions` once from the same env var; tests must not mutate `HALOMESH_TIER1_FUSIONS` mid-process.
- `e.moe_f32` is allocated via `sliced(&Engine::moe_f32, kHidden*4)` (`workspace.cpp:72`), which allocates `kMaxRows * kHidden * 4` bytes, so `mapped=false` safely holds `T <= 64`.
- No sequence KV pointer, `DecodeState`, `page_table_dev`, `window_ring`, `comp_state`, `topk_pos`, `picks`, or Engram buffer pointer is referenced inside any captured FFN stage.
- Compile-time `static_assert`s in `runtime_internal.hpp` bind `kMrFfnLayers == kLayers`, `kMrFfnMaxFabricSlots == HM_RDMA_MAX_SLOTS`, `kMrFfnMaxSeqSlots == kMaxSeqSlots`, `kMrFfnContextMax == HM_CONTEXT_MAX`, `kMrFfnMaxRows == kDedupChunkRows`, `kMrFfnMaxRows <= min(kSpecBatchRows, kAttnBatchRows, kMaxRows)`, `kMrFfnExperts == kExperts`, `kMrFfnTopK == kTopK`, and `kMrFfnMaxRows * kHidden * sizeof(float) <= kRdmaMaxPayload`.

### Explicit Exclusion Predicates

Any failing predicate exits Phase A cleanly to the unchanged Candidate A v2 eager path (with explicit `MrFfnStats` counter):

- `HALOMESH_HIP_GRAPHS=0` or `HALOMESH_MULTIRUN_FFN_GRAPHS=0` (`Disabled`)
- `HALOMESH_CP_GRAPH=1` (`CpOn`), `e.pipe != nullptr` (`PipeOn`), `yoco.active()` (`YocoActive`), `dual || parts.ordered || parts.cut != rows` (`DualOrOrdered`)
- `e.plan.n_image_rows != 0` or any `row.kind != 0` (`ImageRows`), `e.plan.spec_replay != 0` (`SpecReplay`)
- `!replicated_decode(e.weights())` (`NotReplicated`)
- `e.tier1_fusions && !HM_TIER1_EAGER_FUSIONS` (`Tier1Mismatch`)
- `e.grouped_min != 65` (`BadGroupedMin`)
- `runs.size() != slots` or `runs.size() not in {2, 4, 8}` (`BadRuns`)
- `T >= 65` including `8x9=72` (`GroupedPath`, excludes `hipMemsetAsync` in `hm_moe_route_topk6_fp32`)
- `T < 2`, `T > 72`, `count == 0`, `count > 9`, or `sum(counts) != T` (`BadRows`)
- `!verify && count > 1` (`VerifyMismatch`)
- Non-contiguous rows, `base != 0`, `offset != 0`, `live != rows`, `original != rows`, `plan_slot != i` (`NonContiguous`)
- Inactive/out-of-range `seqslot` (`BadSlot`), duplicate `seqslot` or `seq_id` (`DuplicateSlotOrSeq`)
- `deferred`, `!pos_matches_processed`, invalid plan (`InvalidPlan`), pending prefix capture (`ActiveCapture`), attached prefix (`PrefixAttached`), context overflow (`ContextOverflow`)
- Layer missing MoE geometry, non-replicated HC/gate, FP8 gate, `hc_ffn_rows != 24`, null `experts_dev` or `gate_bias_all` (`BadLayer`)
- Non-FFN stage (`NotFfnStage`), `engram_in_stage` (`EngramInStage`), invalid residual bank pointer (`BadBuffer`), invalid epoch/slot/tx (`BadEpoch` / `BadSlot` / `BadTx`)

## Modeled Launch Savings vs Candidate A v2

Source: cross-checked with `launch_model.py` from the A22 study lab (reference Tier-1 profile, per rank per target step, zero memsets on all 14 admitted shapes). Candidate A v2 executes all multi-run FFN stages eagerly (`0` graph launches). Modeled ms assume 4 to 10 us per avoided host kernel launch and ignore capture, warmup sync, and overlap; actual latency is unmeasured.

| R | M | T | Status | Tier-1 ON: A (eager) | Net A saved | Modeled ms | Tier-1 OFF: A (eager) | Net A saved | Modeled ms |
|---:|---:|---:|---|---:|---:|---:|---:|---:|---:|
| 2 | 1 | 2 | Admitted | 320 | 280 | 1.120-2.800 | 480 | 440 | 1.760-4.400 |
| 2 | 2 | 4 | Admitted | 320 | 280 | 1.120-2.800 | 480 | 440 | 1.760-4.400 |
| 2 | 4 | 8 | Admitted | 320 | 280 | 1.120-2.800 | 480 | 440 | 1.760-4.400 |
| 2 | 8 | 16 | Admitted | 320 | 280 | 1.120-2.800 | 520 | 480 | 1.920-4.800 |
| 2 | 9 | 18 | Admitted | 440 | 400 | 1.600-4.000 | 520 | 480 | 1.920-4.800 |
| 4 | 1 | 4 | Admitted | 320 | 280 | 1.120-2.800 | 480 | 440 | 1.760-4.400 |
| 4 | 2 | 8 | Admitted | 320 | 280 | 1.120-2.800 | 480 | 440 | 1.760-4.400 |
| 4 | 4 | 16 | Admitted | 320 | 280 | 1.120-2.800 | 520 | 480 | 1.920-4.800 |
| 4 | 8 | 32 | Admitted | 440 | 400 | 1.600-4.000 | 520 | 480 | 1.920-4.800 |
| 4 | 9 | 36 | Admitted | 440 | 400 | 1.600-4.000 | 520 | 480 | 1.920-4.800 |
| 8 | 1 | 8 | Admitted | 320 | 280 | 1.120-2.800 | 480 | 440 | 1.760-4.400 |
| 8 | 2 | 16 | Admitted | 320 | 280 | 1.120-2.800 | 520 | 480 | 1.920-4.800 |
| 8 | 4 | 32 | Admitted | 440 | 400 | 1.600-4.000 | 520 | 480 | 1.920-4.800 |
| 8 | 8 | 64 | Admitted | 440 | 400 | 1.600-4.000 | 480 | 440 | 1.760-4.400 |
| 8 | 9 | 72 | Excluded (`GroupedPath`, 40 memsets) | 480 | 0 | 0 | 480 | 0 | 0 |

## Host Verification Results (CPU 10, `nice -n 19 ionice -c 3`)

1. `test_a22_multirun_ffn_host.cpp` (compiled against patched `kernels/runtime/src/multirun_ffn_graph.hpp` with `-std=c++20 -Wall -Wextra -Wpedantic -Werror -fno-fast-math -ffp-contract=off`):
   - GCC 16.2.1 (`-O2`): `PASS a22_multirun_ffn_host: 1120 distinct keys, all guards & lifecycle checks OK`
   - Clang 23.1.8 (`-O2`): `PASS a22_multirun_ffn_host: 1120 distinct keys, all guards & lifecycle checks OK`
   - Clang 23.1.8 (`-O1 -g -fsanitize=address,undefined -fno-omit-frame-pointer`): `PASS a22_multirun_ffn_host: 1120 distinct keys, all guards & lifecycle checks OK`
   - GCC 16.2.1 (`-O2 -fsanitize=undefined -fsanitize-undefined-trap-on-error`): `PASS a22_multirun_ffn_host: 1120 distinct keys, all guards & lifecycle checks OK`
2. Negative controls (mutation testing against `multirun_ffn_graph.hpp`):
   - `PASS mutations: 32/32 killed` (covers `hip_graphs`, `multirun_ffn_graphs`, `cp`, `pipe`, `yoco`, `dual/ordered`, `image`, `replicated`, `grouped_min`, `grouped_path`, `verify_mismatch`, duplicate slot/seq, active capture, prefix, Engram-in-stage, non-FFN stage, layer experts/topk, FP8 gate, all 12 key fields, `TxMismatch`, and failed-purge disable).
3. Host syntax checks (`-std=c++20 -fsyntax-only -D__HIP_PLATFORM_AMD__ -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`):
   - Passed GCC and Clang on `engine.cpp`, `forward.cpp`, `workspace.cpp`, `prefix.cpp` (re-checked GCC on `engine.cpp` and `forward.cpp` after removing unused `<optional>`).
   - Passed GCC on `collectives.cpp`, `dspine2.cpp`, `spec.cpp`.
4. Existing host-compilable unit tests (`kernels/runtime/tests/`):
   - `vision_exact`: PASS
   - `test_vision_dpp_v2`: PASS
   - `test_vision_v1b`: PASS
   - `test_vision_paired`: PASS
   - `test_vision_fused_independent`: PASS
5. Patch-line red-flag scan:
   - Only two `hipStreamSynchronize` additions exist in the delta, both strictly off steady-state replay:
     - `forward.cpp`: cold Step-1 `pending_warm` warmup fence (only when `pending_warm_count > 0`, paired with `drain_reduction` and `check_device_error`).
     - `engine.cpp`: `purge_rank()` non-strict purge fence (only when `can_retire && !main_stream_synced && executable_count() > 0`).
   - Zero heap allocations, locks, sleeps, logging, `hipMemcpy`, or `hipMemset` added to hot replay paths.

Reproduce host test after applying either patch:

```sh
nice -n 19 ionice -c 3 taskset -c 10 g++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror \
  -fno-fast-math -ffp-contract=off -I<patched-tree>/kernels/runtime/src \
  work/a22-multirun-ffn-graphs/test_a22_multirun_ffn_host.cpp -o /tmp/test_a22 && \
  nice -n 19 ionice -c 3 taskset -c 10 /tmp/test_a22 && rm -f /tmp/test_a22
```

## Pending Verification (`hipcc` Cross-Build & `gfx1151` Hardware)

Host testing cannot validate HIP graph capture, runtime linking, or device memory/latency. The following remain unverified:

1. Cross-compiling `libhalomesh_runtime.so`, `halomesh_worker`, and `runtime_tests` with `hipcc --offload-arch=gfx1151` (both `HALOMESH_TIER1_EAGER_FUSIONS=0` and `=1`) and running `ctest` / `runtime_tests` / `fabric_parity` (including `HALOMESH_MULTIRUN_FFN_GRAPHS` env parsing tests).
2. Verifying HIP graph capture and replay node lists on `gfx1151` for all 14 admitted shapes (`T in [2..64]`), both `mapped=true/false`, `u2=true/false`, `normalized=true/false`, `buffer_b=true/false`, and both fabric slots, confirming `hipStreamBeginCapture` / `hipGraphInstantiate` / `hipGraphLaunch` succeed without hidden errors.
3. Exact lossless parity on real weights across greedy and `temp > 0` sampled decoding (matching Candidate A v2 token-for-token and deterministic RNG draws), plus alternating fabric slots, ragged `M`, `T=16/17`, `T=64/65`, `HALOMESH_HIP_GRAPHS=0`, `HALOMESH_CP_GRAPH=1`, forced `TxMismatch`, capture failure, purge, revoke, and teardown leak checks.
4. Measuring executable byte residency high-water across repeated warm, conflict, purge, and destroy cycles on `gfx1151` before adding any byte-budget cap.
5. Full four-dimensional performance A/B gate (`HALOMESH_MULTIRUN_FFN_GRAPHS=0` vs `=1`): TTFT (cold, warm-prefix, queued under decode load), decode tok/s (solo, concurrent aggregate, slowest-stream floor, ITL p99), short-to-long cold prefill tok/s, and exact lossless parity.
6. Separate qualification of `hipMemsetAsync` inside `hm_moe_route_topk6_fp32` (`kernels/hip/ops.hip:283`) on `gfx1151` if capturing `8x9=72` (grouped path) is pursued later.
