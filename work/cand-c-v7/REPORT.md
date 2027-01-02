# Track 1 `cand-c-v7` Report: Batched `dspine2_save_predecessor`

## Summary

`cand-c-v7` stacks cleanly on `cand-c-v4b` (no `engram_allgather_embed`) and adds opt-in batched multi-run predecessor saving behind `HALOMESH_DSPINE2_BATCH_SAVE` (default `0`, so default execution is unchanged from `cand-c-v4b`).

When enabled on multi-stream steps with 2 or more eligible windows (for example `S = 8` decode or spec-verify), `dspine2_save_predecessor_batch` packs all live rows into chunks of up to 128 rows and runs:
- One `aux_down`, one `aux_gate`, one `aux_up`, and one aux `OutputReduction` (`allreduce_f32_to_bf16`) per chunk instead of per stream.
- Three `swa_wkv` GEMMs (one per stage) and one SWA `OutputReduction` per chunk instead of `3 * S` GEMMs and `S` AllReduces.
- For `S = 8` with `K = 4` (`M = 40`) or `K = 8` (`M = 72`), all 8 streams fit in a single chunk: `16 -> 2` RDMA AllReduces and `8x -> 1x` weight reads, with zero new HIP kernels.

## Files Touched in Delta (`cand-c-v4b` -> `cand-c-v7`)

Strictly under `kernels/runtime/` (5 files, `+583 / -14` lines). Zero edits to `control-plane/`, `kernels/hip/`, `kernels/include/`, or `kernels/transport/`.

- `kernels/runtime/src/dspine2_save_batch.hpp` (new, 246 lines): pure C++20, zero-heap-allocation header implementing `parse_bool_flag`, overflow-safe `max_chunk_rows`, `swa_slice_elem_offset`, `plan_save_windows`, and cursor-based `next_chunk`.
- `kernels/runtime/src/runtime_internal.hpp` (+8 lines): adds `bool dspine2_batch_save = false;` on `Engine`, `struct Dspine2SaveRequest`, and declares `dspine2_save_predecessor_batch`.
- `kernels/runtime/src/engine.cpp` (+5 lines): parses `HALOMESH_DSPINE2_BATCH_SAVE` strictly (`nullptr` -> `false`, `"0"`, `"1"`, rejects everything else including `"01"` or trailing spaces) and hashes `uint32_t(e.dspine2_batch_save)` into `fabric_readiness_signature` so ranks cannot mismatch collective counts.
- `kernels/runtime/src/dspine2.cpp` (+265 lines): implements `dspine2_save_predecessor_batch`, keeping `dspine2_save_predecessor` untouched and delegating straight to it when `win_count <= 1`.
- `kernels/runtime/src/forward.cpp` (+59 / -14 lines): wires all three call sites when `e.w.dspine2 && e.dspine2_batch_save`:
  1. `dspine2_pre_save` (`forward.cpp:2888`, prefill in mixed spec-verify steps).
  2. Deferred `!prefill` spec-verify decode saves (`forward.cpp:3210` collected into `pending_dspine2_saves`, flushed at `forward.cpp:3242` right after the `for (const auto &run : runs)` loop and before `finish()`).
  3. Post-emit non-spec steps (`forward.cpp:3295`).

## Design Details & Subtle Edge Cases

- **Contiguous vs gapped windows:** When all slices in a chunk are contiguous (`slice[j].win_first == slice[j-1].win_first + slice[j-1].win_n`), `dspine2_aux_norm_cat`, `hm_rmsnorm_bf16` (L40), and `add_bf16` run once over `[first_row, total_n)`. When rejected spec-verify rows create gaps, those three local zero-weight ops run per slice into/from packed `dst_off`, while `aux_down`, `aux_gate`, `aux_up`, both AllReduces, and `swa_wkv[0..2]` stay batched in one shot.
- **Zero new HIP kernels via SWA layout:** `linear_bf16_to_f32` writes `[stage=0..2][total_n][kKVDim]`, so window slice `dst_off` of stage `s` is already contiguous at `swa_all + (size_t(s) * total_n + dst_off) * kKVDim` (`swa_slice_elem_offset`). `dspine2_swa_residual_scatter` runs directly per slice with `e.row_pos_dev + sl.win_first`.
- **Mapped RDMA output lifetime (`record_consumed`):**
  - Aux: `record_consumed(e)` runs once after all `add_bf16` calls finish reading `delta` (when `delta != e.attn_out_x`).
  - SWA: `record_consumed(e)` runs once after the entire slice loop finishes all `dspine2_swa_residual_scatter` calls reading `swa_all` (when `swa_all != e.dspine2_swa_tmp`), even if a subsequent `hipMemcpyAsync` errors out mid-loop.
- **Same-slot capture and YOCO ordering:** Slices run in exact `(run, frame, capture..., tail?)` order. Prefix captures copy `dfly_window` to `prefix_data(id) + kPrefixDflyWindow` and run `dspine2_union_l32_l36` before any later frame on the same slot scatters over `dfly_window`. When `tail_n == 0` and a capture coincided with the final row, `prefix_data(last_cap_id) + kPrefixDraftOffset` is copied to `s.dfly_prev_x_norm` after that capture's `hidden_dst` write.
- **Deferred spec-verify safety:** In `forward.cpp`, `valid_spec_batch` enforces unique `seq_id` per slot, and `window_restore_span` only restores `e.window_ring[s->slot]`. Nothing inside the `for (const auto &run : runs)` loop reads `s->dfly_prev_*`, `e.dfly_window`, `e.main_hidden`, or `e.dfly_topk_save`. Deferring `!prefill` saves until after the loop gives every slot its rolled-back `window_ring` and lets all `S` decode runs batch together.
- **Error handling (no silent fallbacks):** Fails fast with `HM_ENGINE_E_PROTOCOL` on null `seq`, invalid slot, out-of-bounds rows, `id >= kPrefixSlots`, non-increasing capture `end` (avoiding unsigned wraparound), or `row >= kSpecCompMaxRows`; `HM_ENGINE_E_LOAD` on bad `aux_*` or `swa_wkv` shapes or null workspace pointers; `HM_ENGINE_E_CAPACITY` on request/window overflow or `max_chunk_rows == 0`.
- **Zero hot-path heap allocation:** `descs`, `cap_flat`, `win_plan`, `chunk`, and `forward.cpp` `saves` arrays live on the stack (`kMaxSaveRequests = 256`, `kMaxSaveWindows = 320`, `kMaxChunkSlices = 320`).
- **Two runtime differences to monitor on live silicon A/B:**
  1. `kernels/hip/dense.hip:690` dispatches `m <= 16` via `launch_rows` and `m > 16` via `persistent_prefill` / `dense_tile<16>` / `prefill<...>`. As noted in `kernels/hip/bench_v3.hpp:50`, `v_wmma_f32_16x16x16_bf16` accumulator ordering can differ by about 1 ULP in FP32 (~`4.77e-7`), which can flip a rare BF16 rounding tie. Live A/B parity must verify greedy and `temp > 0` sampled equivalence.
  2. `kernels/runtime/src/collectives.cpp:124` uses coherent `gpu_spin_sync` when `count <= 65536` and `hipStreamSynchronize` above that threshold. At `S = 8, K = 4` (`total_n = 40`), aux AllReduce is `204,800` elems (one `hipStreamSynchronize` instead of 8 spin-syncs + 8 RDMA barriers) and SWA AllReduce is `61,440` elems (still on `gpu_spin_sync`).

## Workspace Capacity Proof

Per chunk of `total_n` rows with `kHidden = 5120`, `kKVDim = 512`, `kDspine2AuxLayers = 4`, `aux_rank_local <= 1024`, `max_swa_cols <= 5120`:

| Buffer | Capacity | Per-row usage | Max rows |
|---|---|---|---|
| `e.tmp_bf16` (`kTmpBf16Bytes`) | 67,108,864 B (64 MiB) | `((4 + 3) * 5120 + 2 * 1024 + 5120) * 2 = 86,016` B (TP=3 worst case: 76,544 B) | 780 (876 on TP=3) |
| `e.tmp_f32` (`kTmpF32Bytes`) | 33,554,432 B (32 MiB) | `max(5120, 3 * 512) * 4 = 20,480` B (sequential aux then SWA) | 1,638 |
| `e.attn_out_x` | `8192 * 5120 * 2` B (80 MiB) | `5120 * 2 = 10,240` B | 8,192 |
| `OutputReduction` (`kChunkElems`) | `20,971,520` floats (80 MiB) | `max(5120, 3 * 512) = 5,120` floats | 4,096 |
| `e.dspine2_swa_tmp` | `3 * 128 * 512 * 2 = 393,216` B (384 KiB) | `3 * 512 * 2 = 3,072` B | **128** |

`max_chunk_rows(limits)` returns `128`, capped by `e.dspine2_swa_tmp` (384 KiB, `kWindow = 128`). Even at `S = 8` with `kDspine2HybridMaxRows = 16` (`total_n = 128`), all 8 streams fit in one chunk without overflow in both `mapped = true` and `mapped = false` modes. Both reduction element counts (`total_n * 5120` and `3 * total_n * 512`) are always multiples of 32. All `e.tmp_bf16` slice pointers stay at least 64-byte aligned on TP=3 (`split32_extents(1024)` yields multiples of 32).

## Read-Only Audit: `kDspine2HybridMaxRows`

`kDspine2HybridMaxRows` is currently `16` (`runtime_internal.hpp:86`) and is **not** changed in `cand-c-v7`:
- `runtime_internal.hpp:2569-2574` hard-caps it with `static_assert(kDspine2HybridMaxRows <= 18u);` because `cyclic_verify_exchange` packs `RowDecision local_dec[6]` (48 B) into one `HM_RDMA_INLINE_MAX_BYTES` exchange per rank across `HM_RDMA_WORLD_SIZE = 3` (`3 * 6 = 18`).
- Widening past `18` would require chunking `cyclic_verify_exchange` inline exchanges and updating `dspine2.cpp:496` stack arrays (`ext_toks[kDspine2Slots][kDspine2HybridMaxDrafts]`) plus `test_runtime.cpp:8051-8514` assertions.
- Leaving it untouched keeps `cand-c-v7` strictly isolated for clean A/B attribution of `HALOMESH_DSPINE2_BATCH_SAVE`.

## Verification Results (Host CPU 3 Only)

### Unit, Adversarial, Sanitizer & Mutation Matrix

Command base: `taskset -c 3` on `work/cand-c-v7/test_dspine2_save_batch.cpp` against `dspine2_save_batch.hpp`:
- GCC `-std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`: `1791 checks, 0 failures`.
- Clang `-std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=undefined` (`UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1`): `1791 checks, 0 failures`.
- Clang `-std=c++20 -O1 -g -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -fsanitize=address,undefined` (`ASAN_OPTIONS=detect_leaks=1:halt_on_error=1`): `1791 checks, 0 failures`.
- Mutation checks (each confirmed failing loudly):
  1. Corrupted `swa_slice_elem_offset` formula: caught (4 failures).
  2. Removed `contiguous` check: caught (2 failures).
  3. Unbounded `take = rem` in `next_chunk`: caught (2 failures).

Covered cases: `HALOMESH_DSPINE2_BATCH_SAVE` parser (unset/`"0"`/`"1"`/10 invalid strings), `max_chunk_rows` production/TP=3/tight-buffer/zero/overflow bounds, `swa_slice_elem_offset` math, empty input, `S = 1..8` contiguous (`per_run` in `{1, 5, 9}`, `mapped` in `{false, true}`), gapped `S = 8` uneven `spec_verify` partial accepts (`allocated={5,9,5,9,6,5,9,5}`, `valid={1,4,5,2,6,3,9,1}`), `win_n > 128` clamping (`220 -> 128`), mixed decode+prefill with multiple captures and final-row capture (`tail_n == 0`) plus skipped `count == 0`, same-slot consecutive YOCO frames with wrap-around `pos % 128`, multi-chunk and intra-window splitting (`cap` in `{1, 7, 37, 100, 128}`), and invalid capture order / zero window / offset overflow / plan overflow / `max_rows == 0`.

### Patch Algebra & Drift Checks

- `git apply --check -C3 --whitespace=error` forward and reverse of `cand_c_v7_delta_vs_cand_c_v4b.patch` on `cand-c-v4b`: PASS.
- `git apply --check -C3` forward and reverse of `cand_c_v7_overlay_vs_b8.patch` on `db0143ab`: PASS.
- `diff -ruN --exclude=.git` between `(db0143ab + cand-c-v4b + delta)` and `(db0143ab + overlay)`: empty (byte-identical).
- Reversing `delta` from `v7` matches `cand-c-v4b`: empty (`diff -ruN` clean).
- Zero drift vs `cand-c-v4b` in `control-plane/`, `kernels/hip/`, `kernels/include/`, `kernels/transport/`.
- Zero `engram_allgather_embed` in delta.
- Zero `/home/`, `/tmp/`, or personal usernames in delta or test source.

### Static Red-Flag Scans

- `ml_redflag_scan.py --base HEAD~1`: no red flags found.
- `perf_redflag_scan.py --base HEAD~1`: no red flags found.

## Not Verified Here (Containment Boundary)

- `hipcc` cross-compilation of `dspine2.cpp`, `engine.cpp`, `forward.cpp`, and `test_runtime.cpp` was not run because this task forbids `hipcc` and GPU access.
- Live cluster A/B benchmark (`HALOMESH_DSPINE2_BATCH_SAVE=0` vs `1`), greedy/sampled parity, and mandatory pre-deploy independent review gate remain to be run on the build/cluster pipeline.

## Deliverable Checksums

| File | Lines | SHA-256 |
|---|---|---|
| `cand_c_v7_delta_vs_cand_c_v4b.patch` | 705 | `57f8ad178128f2c16eaab2b5fb398cfd72cc5cd3cda08c59606fab204665372a` |
| `cand_c_v7_overlay_vs_b8.patch` | 22896 | `73cab0c370c2a97593b250ddb19adc90d9b210bb2efe09ffb7a82dcd3ed2500c` |
| `test_dspine2_save_batch.cpp` | 850 | `ee80f835ec39ab3d5c7cccf9a116fce5b6de55c6e02af7708c30cafc04a6f64f` |
