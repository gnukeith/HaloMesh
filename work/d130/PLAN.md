# D130 — independent challenge to the split-bank prefill recurrence

2026-12-30. Role: C independent challenger, no review authority. Inputs only: `V = /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels` and `cycle/a108`. Allowed write: `work/d130` only. Core 6 lock; one native CPU job; no source edits, commits, network, devices, agents.

## Decision / question

Can a108's alternative dense split bank replace the default v8 private `LongKvBatch` path for late ratio-two prefill lanes while preserving byte-exact required state and continuation through scattered, repeated, boundary-straddling queries, tile exhaustion, and speculative rejection? Find the smallest counterexample and the largest supported domain; state conditions for a >=3x elapsed win and the next test for C and the coordinator.

## Baseline traced in V (read-only)

- Geometry: `runtime_internal.hpp:40-60` (40 layers, head dim 512, window 128, top-k 512, KV sources 2/8/14/20, index sources 2/8/14/20/24/28/32/36); `327-350` (`compress_ratio`: ratio 2 on layers 2-19; `kv_owner`: 2/8/14/20; `is_index_source`).
- Arena: `runtime_internal.hpp:190-232` gives `kAttnBatchWidth = 256*127 + 576*513 = 328000`, `kSoloKvWidth = 164000`, `LongKvBatch` (64-row tiles, `span`, `max_picks`, `stride`, `slots`); `238-263` gives 64 MiB `tmp_bf16`, `kTmpF32Bytes=32 MiB`, `kIndexScratchBytes=36 MiB`, `kAttnIdxBatchBytes=4096*640*4`, bank map sizes. `workspace.cpp:22-39,87-101,163-169` places per-lane bank/map and aliases `index_scratch = tmp_bf16`.
- Default dispatch: `forward.cpp:1106-1118` computes `stable`, per-lane `unpacked`/`serial_second` tags, and `reuse = tag.update(layer,seq,start,rows)`; `workspace.cpp:5-11` reuses only next layer, non-index source, next > 2, same tag. `forward.cpp:1172-1187` builds `window_tmp`, copies prefix captures, updates ring; `1198-1229` compression and comp capture; `1231-1260` page packing; `1300-1305` index queries; `1323-1354` shared-bank path; `1379-1407` private 64-row batch path: `selected = stable && cnt*640 <= 164000` is false for late 4096/2048 lanes, so it passes `kv_batch = tmp_bf16` and `selected && reuse = false` to `attention_kv_build_batch`. Default therefore rebuilds private picks every layer on the late long path.
- Kernel/status behavior: `runtime_ops.hip:1025-1075` (`unpack_window_row`, `unpack_latent_row`, `zero_kv_row`, deferred `gather_latent` with `kInvalidScale`), `1370-1530` (`k_attn_kv_build_batch` private layout; window slots then row-private pick slots; missing page -> zero + idx -1; malformed scale immediate reject HM_NONFINITE), `5328-5431` wrappers. `runtime_internal.hpp:2298,2316-2327` signed `shared_kv_index` and `kInvalidScale=-2`.
- Attention arithmetic ordering: `hip/attention_prefill.hpp:31,64-118` processes 64-key tiles, visible keys in index order, online softmax/denominator/PV per tile; `hip/pages.hpp:39-62` row-pair key equality and index validation. Re-partitioning the same visible keys across 64-key tile boundaries can change BF16 probability rounding and FP32 rescale order even when the key sequence is identical.
- Speculation/rollback: `forward.cpp:3090-3290`; `3244-3273` restores `window_restore_span` (per-layer ring slots past `valid_rows`), restores comp snapshot and recomputes only valid rows, rolls back pages via `SpecPages`, rolls back Engram history; next step starts at `p0+valid_rows`. `spec.cpp:444-448` + `runtime_ops.hip:1980-1995` rebuild `attn_kv`/indices for draft context. Tags reset at every `target_layers` (`forward.cpp:2100-2101`) and every ordered tile (`2188-2190`).

## a108 proposal under test

For a late ratio-two lane (4096 rows, per-lane bank `kSoloKvWidth=164000`): retain `4,223` window slots (lane window union) + `159,777` dense latent slots in the lane's existing bank; rebuild overflow and signed map in `tmp_bf16` after all index users finish; fetch from bank vs overflow by slot with a two-base load; refresh dense prefix at KV/index source layers 2/8/14 and reuse only across the five immediate successors (3-7, 9-13, 15-19); rebuild window every layer; never persist overflow across layers; no cross-step reuse. At N=409600, overflow = 204800 + 4223 - 164000 = 45023 slots; 45023*1028 = 46,283,644 B.

## Hypotheses / rivals

- **H1 (supported domain, to test):** Under a single-run text prefill, eager `stable`, ratio-two layers, immediate successor `next==layer+1`, same `(slot,start,count,lane,kv_source)` and causal selector, full-window rows (`p0>=127` so all rows have 128 windows), matching window+tile layout (or `p0>=1024` full width 640), overflow bytes <=64 MiB, reset tags at refresh/step/lane/tile and explicit signed-map/error handling, the split fetch is byte-identical to the default private fetch for every visible key; persistent state (ring, comp_state, pages, prefix captures) and post-rejection continuation are byte-identical.
- **R1 (layout/tile counterexample):** A fixed 128-window bulk index layout pads rows with `pos<127` (`row.windows<128`), shifting picks from default offset `row.windows` to 128 across 64-key tile boundaries (e.g., pos 100: 101 -> 128), changing online softmax tile grouping; exact byte parity is not guaranteed unless per-row window count and batch stride/tile boundaries match, or the split is restricted to `p0>=127`.
- **R2 (tile exhaustion):** With span 4223/cap 164000/stride 1028, minimal lane end 450,116 gives n=225058, overflow=65281, bytes=67,108,868 = 64 MiB + 4 B. Supported domain ends at lane end 450,114 (65280, 67,107,840 B). Full `HM_CONTEXT_MAX=1,048,576` needs 374,717,308 B. Must fall back explicitly or use another layout.
- **R3 (error contract):** Selected malformed scale on a108-style deferred dense map returns HM_INVALID_ARGUMENT (`shared_kv_index`/`visible`), while the replaced default private batch rejects HM_NONFINITE (`unpack_latent_row`). Unless the split preserves HM_NONFINITE for selected malformed rows, error parity fails; unselected malformed rows must not reject.
- **R4 (stale reuse / lifetime):** Reusing dense prefix across source refresh (2->8->14), reusing window across layers, reusing overflow after FFN/apply_wo_a overwrites `tmp_bf16`, reusing tags across shape/step/lane/rollback, or building overflow before `index_scratch` finishes must be detectable and wrong.
- **R5 (producer/sentinel domain):** Malformed positive future IDs behave differently on default private path (no availability check) vs shared map (`group<available` masks to -1). Causality must be a precondition; missing pages/sentinel -1 must stay distinct from valid zero rows.
- **Cost rival:** Dense all-group build cost n at each source and overflow at every successor is data-independent; coherent/repeated queries have a much smaller selected union and could do better with a selected-union bitmap/compact overflow map. The dense table also raises active `tmp_bf16` from 33,750,016 B (default 64-row tile) to 46,283,644 B (+12,533,628 B), and bulk attention activates the full 10,485,760 B `attn_idx_batch` instead of 163,840 B.

## Executable artifact

`work/d130/splitbank.cpp` (self-contained C++20, deterministic bounded generators). It will:
1. Recompute exact constants, LongKvBatch/default peak scratch, a108 initial/overflow counts over lanes 79-100, and capacity boundary including the +4 B counterexample.
2. Build full-geometry (4096-row, end 409600) logical/default-private vs split index/slot/base/status comparisons for scattered, repeated/coherent, boundary-straddling (bank/overflow boundary slots 159776/159777, page group boundaries, duplicate picks), and early-lane layout cases.
3. Materialize the actual 46,283,644 B overflow region (+map) and check byte parity of all 45023 overflow rows against canonical group rows; compare representative default private tiles byte-for-byte to split fetches; check window rows and signed map.
4. Simulate layer recurrence 2-19 with source refresh at 2/8/14, prefix reuse on 5 successors, window rebuild every layer, overflow rebuild after poisoning, and count builds; include two-lane 8192-boundary and lane-half isolation.
5. Simulate missing-page, malformed unselected/selected (error code), future-positive-ID cases; count negative controls for stale prefix/window/overflow/shape/map and index-scratch alias ordering.
6. Simulate persistent state (`window_ring`, `comp_state`, page table/written rows, prefix captures) over a late lane and two-lane boundary, then a spec-verify batch with rejection (`valid_rows=count-?`, page boundary, odd continuation start) and verify byte-identical rollback and next-step continuation; negative controls omit rollback/journal/recompute or reuse cross-step scratch.
7. Report peak scratch arithmetic/address ranges and exact file/dir limits.

## Verification / limits

Run under exclusive lock core 6, e.g.:
`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/6 taskset -c 6 sh -c 'ulimit -c 0 -f 16384; export TMPDIR="$PWD"; ./run.sh'`
`run.sh` compiles the single embedded/own C++20 source with `-O2 -fno-fast-math -ffp-contract=off`, runs, removes any temporary binary, preserves output in `results.txt`. No upstream code is executed. Limits: 1 core, 1 job, RSS <650 MiB (target <100 MiB), disk scratch <64 MiB, `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`.

Evidence levels: L1 arithmetic, L2 CPU byte/memory model and semantic differential. No L3+ host GPU/HIP, no native execution, no speed measurement. No approvals.

## Improvement conditions (conditional)

For elapsed fraction f exposed on the slowest rank, local phase speedup r, added cost fraction a, steady 3x requires `f(1 - 1/r) >= 2/3 + a` (speedup `1/(1 - f + f/r + a)`). At zero overhead: f>=66.7%; r=4.581 -> f>=85.28%; r=9.815 -> f>=74.23%; r=41.82 -> f>=68.30%; scatter r=1.996 needs f>1 (impossible). No measured f/r/a exists. Next test: C to implement selected-union dense addressing (build only selected groups using a bitmap/epoch; compact selected overflow map; preserve error code and window/tile layout), compare against dense all-group and default under scatter/repeated/boundary, 450,116 exhaustion, and spec rollback; if a single 4096-row lane schedule is allowed, test full 328000-slot bank (209023 fits, no overflow at 409600) and/or enlarged bank (+46103 B per group? 45023*1024=46,103,552 B + map 180,092 B per lane) for memory/cache trade. Coordinator: require full-path measured f, r, a on slowest rank before any 3x claim; retain default on context beyond supported capacity; paired independent review remains mandatory.

## Retention

Keep `work/d130/{PLAN.md,splitbank.cpp,run.sh,results.txt,REPORT.md,manifest.sha256}`; no source edits, no commits, no files outside work/d130. Clean temporary compiled binary in run.sh.
