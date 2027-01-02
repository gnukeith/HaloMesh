# D316 REPORT — split-prefill propagation across 3 ranks (V vs C21)

**Verdict (L2 source-extracted host harness + L3 host timing, CPU only):**
- C21 immediate build/remap error on rank2 **fail-stops rank2 locally** (0 consumer calls/stale reads). Peers have fresh local rows but stage-5 reduction sees `post=0b011`, `ack=0`, `missing_post=0b100`, `done_missing=0b111`, `timeout=0b011` → both return `E_RDMA`; rank2 returns `E_HIP`; rank0 callback **not emitted**.
- **First unprotected edge:** async/delayed build device error (launch returned OK, `device_error` set asynchronously) lets rank2 run 10 remaps + 10 split attention launches, read **all 640 rows / 409,600 cols stale** (layer4 gen2→layer5 expected gen3), post its poisoned TP reduction: stage5 `ack=0b111`; rank0/1 remain `OK`, rank2 only turns `E_HIP` at end-of-layers `check_device_error`; rank0 emits callback with poisoned aggregate (`cb=1, cb_poison=1, stale_use=1`).
- Absent rank2: `post=0b011`, `missing_post=0b100`, `timeout=0b011`, no callback; rank2 host is `UNKNOWN`. Ack-withheld control: `post=0b111`, `ack=0`, `missing_post=0`, `done_missing=0b111`, `timeout=0b111` — completion evidence differs from missing post.
- V original ignores immediate build status (void wrapper): rank2 host `OK/OK/OK`, 64 stale rows/40,960 stale cols (first 64-row batch), stage5 `ack=0b111`, rank0 callback poisoned. V delayed: rank2 ends `E_HIP`, same stale + ack + poisoned callback.

## Extracted real chain (C21 candidate; V identical base except split)
- `runtime_internal.hpp:2438-2503` `SplitKvRun::run()`: `attention_kv_build_split` (5480 wrapper) status check → per-chunk `split_kv_indices` (5491 wrapper) status checks → per-chunk `hm::hm_sparse_mla_split` (`hip/attention.hip:428-432`, `launch_attention<true>`: `valid_attention`, launch only).
- `forward.cpp:1381-1432` split request/guard (`SplitKvPlan`), `st = run.run(); if (st != OK) return st;`; eager tail `forward.cpp:1527-1545` (`unpack_fp8`, `apply_wo_a`, `wo_b`, `allreduce_bf16_inplace`). Caller stage gate `target_stage` `st = launch(nullptr); if (st != OK) return st;`; `target_layers` returns st; `forward_execute:3036` rank-local `check_device_error(e)`; rank0 only `forward.cpp:2783` `!rank && callback && status==OK` → `TokenSink::emit`.
- Transport: `collectives.cpp:228-233` eager `run()` synchronous `hm_rdma_engine_allreduce`; `engine.cpp:1323` `collective_timeout_ns=1s`; `engine.cpp:34` cmd/heartbeat 5s. Eager has no pipe produced/done metadata before `acquire/run`.
- V: `reference-v8/.../forward.cpp:1383-1417` per-batch loop ~10× (64-row chunks), `attention_kv_build_batch` void (dup from `runtime_ops.hip:5424`), consumer `hm_sparse_mla` at 1412; end check 2987.
- `extract_peer_chain.py` slices exact C21 `LongKvBatch`/`SplitKv`/`SplitKvRun` and C21/V caller bodies into `peer_chain.inc`; `run.sh` regenerates + `cmp`s it.

## Scenario matrix (`results.txt`, deterministic g++==clang++)
Columns: `host r0/r1/r2`, stale rows r0/r1/r2, stage5 `post/ack/missPost/missDone/timeout`, callback/cb_poison/stale_use.

| arm | case | host | stage5 post/ack/missing/done/timeout | stale rows | cb / poison / use |
|---|---|---|---|---|---|
| C21 | all_success | OK/OK/OK | 7/7/0/0/0 | 0/0/0 | 1/0/0 |
| C21 | imm build rank2 L5 | E_RDMA/E_RDMA/E_HIP | 3/0/4/7/3 | 0/0/0 | 0/0/0 |
| C21 | imm remap#2 rank2 L5 | E_RDMA/E_RDMA/E_HIP | 3/0/4/7/3 | 0/0/0 | 0/0/0 |
| C21 | delayed build rank2 L5 | OK/OK/E_HIP | 7/7/0/0/0 | 0/0/640 (409,600 cols) | 1/1/1 |
| C21 | absent rank2 | E_RDMA/E_RDMA/UNKNOWN | stage4 3/0/4/7/3 | 0/0/0 | 0/0/0 |
| C21 | ack withheld control | E_RDMA/E_RDMA/E_RDMA | stage4 7/0/0/7/7 | 0/0/0 | 0/0/0 |
| V | all_success | OK/OK/OK | 7/7/0/0/0 | 0/0/0 | 1/0/0 |
| V | imm rank2 L5 | OK/OK/OK | 7/7/0/0/0 | 0/0/64 (40,960 cols) | 1/1/1 |
| V | delayed rank2 L5 | OK/OK/E_HIP | 7/7/0/0/0 | 0/0/64 (40,960 cols) | 1/1/1 |
| V | absent rank2 | E_RDMA/E_RDMA/UNKNOWN | stage4 3/0/4/7/3 | 0/0/0 | 0/0/0 |

Expected vs observed: all 43 assertions pass; no stale consumer/use in success/immediate/remap/absent/ack-fault; delayed C21 exposes exact stale consumer + cross-rank poisoned ack/callback. C21 calls/layer=1 build+10 remap+10 attend=21; V=10 build+0 remap+10 attend=20 (same 10 consumers; +1 producer wrapper/layer on split).

## Cost / host overhead
- Peer harness g++ release: **0.04-0.05 s wall, 25,028 KiB RSS** (D298 run 21.1-25.0 s, 218,892 KiB; bounds 450 MiB).
- Additive fit `test_split_peer_chain.cpp` (191 LOC) + 1-line `fit.patch` CMake list: **22 checks, 0.02 s, 23,092 KiB**; compiles `-Werror` against C21 headers; `patch --dry-run` applies.
- Stub route microbench (4k iters, same mock, no data-check loop): C21 **171-212 ns/layer** vs V **5.3 ns/layer**; this is CPU wrapper/plan/chunk loop cost, not GPU launch time; +1 producer wrapper and 1 extra launch/layer vs V batch path. Logical timeout is 1 s (`collective_timeout_ns`), no real sleep; chip launch latency/host driver not measured.

## D298 preservation / controls
Unmodified `Q/d298/d298.cpp` compiled/run on lock 9: stdout byte-identical to pinned `results.txt`, **147/147 PASS**. Negative/edge controls: absent peer, ack-withheld (posts complete, done missing), remap#2 immediate, V silent-OK immediate, plus V/C21 all-success. No source tracked edits, no HIP build, no real RDMA/weights/target.

## Gaps / uncertainty
- CPU mocks model cache rows as generations + indices exact `split_kv_index`; no GPU kernel timing/faults beyond `device_error` bit; no 512-word attention arithmetic; peers' 1 s timeout is logical, and real transport may return `E_RDMA`/timeout ordering from driver.
- `check_device_error` mirrors host-mapped/gpu-spin paths from `collectives.cpp:1141-1175` as a rank-local bool; exact `hipStreamSynchronize` behavior not run. V has same end check but no split remap; V stale count first batch only because per-batch builds later overwrite fresh rows.
- Victory requires actual device 3-rank fault injection + lossless TTFT/prefill parity; no speedup claim here. Creation-time C21 base==V for route/collective/engine/attention anchors.

## Integration / next named test
Drop `test_split_peer_chain.cpp` into `runtime/tests` + apply `fit.patch` (CMake one-line list). Artifacts: `PLAN.md`, `REPORT.md`, `d316.cpp`, `extract_peer_chain.py`, `peer_chain.inc`, `test_split_peer_chain.cpp`, `fit.patch`, `run.sh`, `inputs.sha256`, `results.txt`, `manifest.sha256`. Reproduce `bash work/d316/run.sh` (lock 9/taskset 9; regenerates inc, g++/clang++ cmp results, fit, D298 cmp).
First unprotected seam: `runtime_ops.hip:5480-5498` returns launch-only OK; `SplitKvRun::run` never checks `device_error` before consumers, and `forward.cpp:3036` is rank-local/end-step. Named next test: **`next-c-c21-split-status-exchange`** — add 1-word status in the existing per-stage TP reduction result (OR rank device_error before peer ack) and extend fit delayed case to require `rank0_host != OK && !callback` while immediate/absent keep 0 stale + timeout masks; then device run 3 ranks fault injection (build, remap#2, delayed device_error, kill rank) measuring matched TTFT/prefill/decode + zero poisoned callbacks.
