# Stage 4 Pre-Deploy Review (Reviewer B): Track 1 `cand-c-v7` (`LH-DEC31`)

[Local workflow details omitted.]
Candidate: `cand-c-v7` = `cand-c-v4b` + `dspine2_save_predecessor_batch` behind `HALOMESH_DSPINE2_BATCH_SAVE` (default `0`)
Worktree: `experiment/candc7-stage4-review` @ `b57436c52299ba973a1c7a84e73e5d15824e40fd`
Pinned dir: `research128/cand-c-v7-cross` (all commands CPU-pinned with `taskset -c 2`)

## Verdict

**APPROVE.** No blocking correctness, security, or privacy defect was found. The flag-off path is source-identical to `cand-c-v4b` (one readiness-hash term aside), all capacities hold with computed headroom, chunking is rank-deterministic (max chunk rows is fixed at 128 on every rank), mapped RDMA slots are recorded exactly once per finish including mid-loop error exits, and the gapped/deferred/prefix-capture ordering matches the scalar reference. Three non-blocking notes: readiness signature changes at flag=0 (mixed v4b/v7 handshake rejects), hard 320-window / 256-frame caps return `HM_ENGINE_E_CAPACITY` at very high concurrency, and live silicon A/B parity/perf still must run.

[Local workflow details omitted.]

[Local workflow details omitted.]

## 1. Artifacts, patches, drift, ABI

### Pinned hashes (START, all match PINNED)

| Artifact | Mode | SHA-256 |
|---|---|---|
| `runtime/libhalomesh_runtime.so` | `555` | `81eb041062aabf4719e2463c2e596b96ba8a6546d788d228fb2ad492d6931dc7` |
| `kernel/libhalomesh_kernels.so` | `555` | `eda081b98a1a75d136a3a0656983d693fea617e08c13589f4f006d2058f81606` |
| `cand_c_v7_delta_vs_cand_c_v4b.patch` | `644` | `57f8ad178128f2c16eaab2b5fb398cfd72cc5cd3cda08c59606fab204665372a` |
| `cand_c_v7_overlay_vs_b8.patch` | `644` | `73cab0c370c2a97593b250ddb19adc90d9b210bb2efe09ffb7a82dcd3ed2500c` |
| `test_dspine2_save_batch.cpp` | `644` | `ee80f835ec39ab3d5c7cccf9a116fce5b6de55c6e02af7708c30cafc04a6f64f` |

`sha256sum -c artifacts.sha256` (run in candidate dir): 5/5 OK. `stat`: runtime `.so` 555, kernel `.so` 555. Kernel `.so` SHA is byte-identical to `cand-c-v4b` (zero new HIP kernels).

`sources.sha256` checked from candidate `src/`: 458 OK, 0 FAILED (458 lines). Candidate `src/` has 458 files excluding build artifact `kernels/build/libhalomesh_kernels.a`; v4b has 457; only new source file is `kernels/runtime/src/dspine2_save_batch.hpp`. `kernels/build` is not tracked in `sources.sha256`.

### Patch algebra (all in `/tmp/rev-candc7-sec`, byte diffs counted with `diff -ruN`)

| Check | Result |
|---|---|
| `git apply --check -C3 --whitespace=error` delta on v4b | PASS |
| apply delta to v4b copy vs `cross/src` | 0 diff lines |
| reverse check/apply delta on `cross/src` vs v4b copy | PASS, 0 diff lines |
| `git apply --check -C3` overlay on `db0143ab` (`git archive`) | PASS |
| apply overlay to `db0143ab` vs `cross/src` | 0 diff lines |
| reverse check/apply overlay on `cross/src` vs `db0143ab` | PASS, 0 diff lines |
| `(b8 + v4b + delta) == (b8 + overlay) == cross/src` | holds (v4b+delta 0 diff, b8+overlay 0 diff) |
| drift v4b vs v7 aside from delta | exactly 5 files, all `kernels/runtime/src/` (`dspine2.cpp`, new `dspine2_save_batch.hpp`, `engine.cpp`, `forward.cpp`, `runtime_internal.hpp`) |
| delta numstat | `+583 / -14`, 5 files; `engram_allgather_embed` count 0 |
| privacy regex on delta + test (`/home/`, `/tmp/`, user, RFC1918/CGNAT) | 0 hits |

### C ABI

`nm -D --defined-only` on v4b vs v7 runtime `.so`: identical, diff 0 lines, 22 exported symbols total (all `hm_engine_*`). The new `dspine2_save_predecessor_batch` is local-hidden (`readelf -sW`: `LOCAL FUNC`), and `strings` contains `HALOMESH_DSPINE2_BATCH_SAVE`, confirming the pinned `.so` came from the delta. `runtime.map` untouched.

## 2. ISA audit (fresh run on `/tmp/rev-candc7-sec/libhalomesh_runtime.so`)

```
cd cand-c-v7-cross/src/kernels
PATH=/usr/lib64/rocm/llvm/bin:$PATH taskset -c 2 python3 tests/audit_isa.py -v gfx1151 /tmp/rev-candc7-sec/libhalomesh_runtime.so
```

Exit 0. Summary line:

`/tmp/rev-candc7-sec/libhalomesh_runtime.so gfx1151 wave32, zero spills, scratch and FP64 {'kernels': 1065, 'images': 7, 'wmma': 2104, 'bpermute': 5028, 'bfi': 2375}`

1067 log lines = header + 1065 kernels + summary. Also audited pinned kernel `.so`: 829 kernels, wave32, zero spills/scratch/FP64 (`{'images': 6, 'wmma': 2020, 'bpermute': 4530, 'bfi': 1997}`). Candidate `runtime-isa.log` differs from v4b log only in the embedded path line; counts identical.

## 3. Hostile code audit

### 3.1 Workspace capacities vs `workspace.cpp`

Real constants: `kHidden=5120`, `kKVDim=512`, `kWindow=128`, `kMaxRows=8192`, `kDspine2AuxLayers=4`, `kDspine2AuxRank=1024`, `kTmpF32Bytes=32 MiB`, `kTmpBf16Bytes=64 MiB`, `kRdmaMaxPayload=4096*5120*4 = 80 MiB` (`kChunkElems=20,971,520` floats), `dspine2_swa_tmp=3*128*512*2 = 393,216 B` (`workspace.cpp:137-138`), `attn_out_x=kMaxRows*5120*2` (`workspace.cpp:52`).

Batch `max_chunk_rows` (`dspine2_save_batch.hpp:109-136`) per row: bf16 `(7*5120 + 2*aux_rank + max_swa_cols)*2`, f32 `max(5120,3*512)*4 = 20,480 B`, attn `5120*2 B`, swa `3*512*2 = 3,072 B`. Actual TP=3 split widths (`split32_extents`): `aux_rank={352,352,320}`, `swa_cols={1728,1696,1696}`.

| Buffer | Capacity | Per-row (TP3 rank0 worst) | Rows fitting | Binding? |
|---|---|---|---|---|
| `e.tmp_bf16` | 67,108,864 B | 76,544 B (guard max 86,016 B) | 876 (guard 780) | no |
| `e.tmp_f32` | 33,554,432 B | 20,480 B | 1,638 | no |
| `e.attn_out_x` | 83,886,080 B | 10,240 B | 8,192 | no |
| RDMA chunk elems | 20,971,520 floats | 5,120 floats | 4,096 | no |
| `e.dspine2_swa_tmp` | 393,216 B | 3,072 B | **128** | yes |

`max_chunk_rows` returns 128 on all ranks for all valid shapes (verified by bounds: `hidden=5120` fixed, `aux_rank <= 1024` validated at `dspine2.cpp:1306`, `swa cols <= hidden` validated at `1312-1315`; guard arithmetic gives bf16 rows 780 > 128). That makes chunk boundaries and collective element counts (`total_n*5120`, `3*total_n*512`) rank-identical. Slice layout matches capacity formula exactly: `aux_cat(4H) + l40(H) + a(gR) + g(gR) + fused(H) + x_in(H) + x_slice(max_swa_cols)`; f32 aux phase (`total_n*H`) then SWA phase (`3*total_n*512`) are sequential, matching `max(H,3*512)`.

Slice pointer alignment on TP3: `total_n*(4H)*2`, `total_n*H*2`, `total_n*aux_rank*2` with `H*2=10240`, `352*2=704=11*64`, `320*2=640=10*64`, and 256-byte padded workspace start: all ≥64 B aligned.

Prefix slot: `prefix_bytes(true)` (`runtime_internal.hpp:489-496`) = draft offset + `H*2` + `3*512*4` + `kDflyWindowBytes`; batch writes hidden at `+kPrefixDraftOffset`, union l32/l36 (3*512*4) at `+kPrefixDraftOffset+H*2`, ring at `kPrefixDflyWindow + stage*(kDflyWindowBytes/3)`: exactly fills slot, no overlap.

`e.row_pos_dev` reads `[sl.win_first, sl.win_first+sl.win_n)`, validated request bounds against `e.plan.rows.size()` (`dspine2.cpp:1267`), plan rows capped at `kMaxRows` at parse (`engine.cpp:1500`, `forward.cpp:2693`). `slot` validated `0..kMaxSeqSlots-1` (`dspine2.cpp:1265`); `id < kPrefixSlots` (`1276`); row overflow `start+count` checked (`1270`); `win_first`/`tail` arithmetic overflow-safe (`plan_save_windows:154-157,173,187,197`).

### 3.2 `lane_b`

`init_lanes` (`engine.cpp:659-670`) copies only a subset of options and does NOT copy `dspine2_batch_save` (default false on lane_b). That is safe today: `lane_b` is only used in `dual_prefill` (`forward.cpp:1940-1990`) for `target_stage` compute, never `forward_execute`/save; all `e.dspine2_batch_save` reads (`forward.cpp:2889,3211,3295`) are on the owner engine. Workspace binding assigns `tmp_bf16/tmp_f32` second copies and shared `attn_out_x/dspine2_swa_tmp` pointers to lane_b (`workspace.cpp:27-28,162-173`), and `tmp_*_bytes` are set for both lanes. Note: if lane_b ever executes saves, add `b.dspine2_batch_save = e.dspine2_batch_save` (currently dead path).

### 3.3 `fabric_readiness_signature` and rank consistency

`engine.cpp:1092-1094` parses env strictly (`nullptr`/`0`/`1` only; rejects `""`, `"01"`, spaces, `"true"`, etc.) during `engine_connect_fabric` before `workspace_init` (`1173`); invalid returns `HM_ENGINE_E_INVALID` (fail closed, no silent fallback). `engine.cpp:1128` mixes `uint32_t(e.dspine2_batch_save)` into FNV signature exchanged in readiness barrier `1302-1318`; peers compare `hdr[2]` and reject mismatched env with `HM_ENGINE_E_PROTOCOL` before any step. **Nuance:** because the extra term is unconditional, flag=0 still changes the 32-bit signature vs v4b (`hdr[2]` differs), so mixed v4b/v7 ranks fail readiness even at 0. Same-binary ranks agree. Rank chunk plan is identical (max_rows 128, plan from replicated `e.plan` + replicated captures); SWA shard widths differ per rank but only affect local GEMM cols, not chunking or reduction counts.

### 3.4 `record_consumed` lifetime and error exits

Aux (`dspine2.cpp:1384-1406`): `begin(overlap=true)` defers acquire; `dest(tmp_f32)` stays scratch; `finish` acquires/copies/runs. Mapped (`delta != e.attn_out_x`) -> `record_consumed(e)` after all `add_bf16` reads; unmapped `copy_result` records explicit slot inside finish and outer skips. Same as scalar.

SWA (`1409-1508`): finish writes result then slice loop reads `swa_all` via `swa_slice_elem_offset` in all scatters; union/topk/hidden copies do not touch `swa_all`. Mapped `record_consumed(e)` runs once after the loop; on any break (`hidden` memcpy, ring memcpy, `row >= kSpecCompMaxRows`), it still runs and original `st` is preserved (`if (st == HM_ENGINE_OK) st = rst`), then error returned. No acquire happens inside slice loop, so `last_acquired_slot` is still the SWA slot. Unmapped `copy_result` records and outer skips. Error before `finish` has no slot acquired (deferred). Good.

### 3.5 Ordering: pre_save / deferred / post_emit, gaps, clamping, capture/YOCO

* `pre_save` (`forward.cpp:2888-2916`) collects all nonzero-kind runs (one prefill max in valid spec batch) across `yoco.spans(kLayers-1,...)`, skipping `kv_only`, calls batch once before verify; scalar order same.
* Deferred decode (`2979-2982,3210-3218,3242-3246`): collects `{s, run.row0, valid_rows}` for `!prefill && has_ext_draft`, flushes right after run loop before `finish()`/`propose_batch`. `valid_spec_batch` enforces unique `seq_id` per slot (`engine.cpp:1455-1456`), and `window_restore_span` only writes `window_ring[s->slot]` (`forward.cpp:3175`). Nothing in loop reads `dfly_prev_*`, `dfly_window`, `main_hidden`, `dfly_topk_save`; `sink.emit` touches history/emitted only; `observe` touches stats only. Captures are cleared at 2954 before loop in both scalar and batch. Flush sees identical `s.captures` and per-slot restored `window_ring`.
* `post_emit` (`3292-3317`) runs for non-spec dspine2 after emits/processed; same point as scalar; `capture_prefix` after it unchanged.
* `win_n > 128` clamps via `min(span_end-cut, kWindow)` and `min(count-cut,kWindow)` (`plan_save_windows:169,182`); tail starts at `first+count-tail_n`; scalar `run_window` matches (`dspine2.cpp:1205,1225`).
* Gapped spec windows: `chunk.contiguous` only true when `slice_first == prev.win_first+prev.win_n` (`next_chunk:225-226`); false path runs aux norm_cat/rmsnorm/add per slice into `dst_off`, while GEMMs/reductions stay packed. `fused_out/x_in/slice_cols/linear` operate on packed `[total_n]`; scatter offset `(stage*total_n+dst_off)*kv` matches `linear` stage stride `stage*total_n*kv` and `swa_all` layout. Verified against kernel sources (`k_dspine2_aux_norm_cat` row-major `[r][4][H]`, `k_slice_cols` row-major, `k_dspine2_swa_residual_scatter` per-row `pos%128`, `k_dspine2_silu_sigmoid_mul` row stride cols, `add_bf16` flat).
* Same-slot YOCO/captures: slices processed in plan/request order; for each `win_end`, hidden draft copied from `fused_out[dst_off+win_n-1]`, prefix ring copied after all 3 stage scatters, prefix topk union runs; `is_req_last` copies last-capture hidden when `tail_n==0` and runs final topk union from `dfly_topk_save[row]` (spec) or self-union; `dfly_prev_pos/valid` set after. Scalar does hidden then capture-loop ring/union then tail/final; same data dependencies and stream order. Wraparound `pos%128` matches.
* `lane_b`, `spec_verify` topk row bound `row >= kSpecCompMaxRows` checked (`1488`), fail closed.
* `HALOMESH_DSPINE2_BATCH_SAVE=0`: `forward.cpp` branches fall through to the exact v4b scalar loops; `dspine2_save_predecessor` body untouched (delta only adds include and batch after line 1247); parse sets false; only observable difference is readiness signature `hdr[2]` hash term noted above. `=1` with `win_count==1` delegates to scalar (`1295-1302`), matching v4b.

## 4. Tests, sanitizers, mutations, scans

All run on CPU 2, binaries copied to `/tmp/rev-candc7-sec`.

| Check | Result |
|---|---|
| GCC `g++ 16.2.1 -std=c++20 -O2 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off test_dspine2_save_batch.cpp` | compile OK; `1791 checks, 0 failures` |
| Clang `clang++ 23.1.8 -O1 -g -Wall -Wextra -Werror ... -fsanitize=address,undefined -fno-sanitize-recover=all`, `ASAN_OPTIONS=detect_leaks=1:halt_on_error=1 UBSAN_OPTIONS=print_stacktrace=1:halt_on_error=1` | compile OK; `1791 checks, 0 failures`, exit 0 |
| `runtime_tests` (copied, no `HALOMESH_TEST_GPU`, fixture env unset) | exit 0; `runtime_tests: all checks passed`; expected negative-test RDMA/pipe log lines only |
| Mutation A: corrupt `swa_slice_elem_offset` | 4 failures (exit 1) |
| Mutation B: drop contiguous check | 2 failures (exit 1) |
| Mutation C: unbounded `take = rem` | 2 failures (exit 1) |
| `perf_redflag_scan.py --base HEAD` on temp v4b->v7 git repo | 0 hits |
| `ml_redflag_scan.py --base HEAD` same | 0 hits |

`runtime_tests` covers `dspine2_save_predecessor` baseline (`save_predecessor` at test_runtime.cpp:2723) but no batch-specific runtime test exists; the dedicated header/sim test covers S=1..8 mapped/unmapped, gapped spec verify, clamp 220->128, mixed decode+prefill + tail_n==0, same-slot YOCO wraparound, caps {1,7,37,100,128}, error paths. Test gaps noted below.

## Findings (all non-blocking)

**F1 (Low, observation): flag=0 changes readiness hash** (`engine.cpp:1128`). Mixed v4b/v7 cluster rejects at readiness even when both behave identically; all-v7 ranks agree. If zero-downtime mixed-version rolling deploy matters, hash the term only when true (`if (e.dspine2_batch_save) signature=(signature^1u)*16777619u;`). Current behavior is fail-closed, safe.

**F2 (Low/Medium, capacity cliff): fixed plan caps** (`dspine2_save_batch.hpp:13-15`, `dspine2.cpp:1255,1277,1292`, `forward.cpp:2896,3212,3301`). Max 256 requests (matches `HM_STEP_MAX_SLOTS`), 256 collected frames per forward call, 320 windows/capture entries. Typical S=8 has ≤72 windows; overflow returns `HM_ENGINE_E_CAPACITY` (no truncation). Reachable only in extreme batches: e.g., >35 streams each with 8 captures (9 windows), or >256 YOCO frames in one plain/pre_save batch, or 256 streams with >64 captures total. Suggest raising to `HM_STEP_MAX_SLOTS*(kPrefixTargets+1)` (2304) if control plane can batch >35 captured streams, or split plan into multiple batch calls on `E_CAPACITY`.

**F3 (Nit, minimalism): dead fields** (`dspine2_save_batch.hpp:51,61`): `FrameTailPlan::req_index` and `SaveWindowPlanStorage::req_count` are written/defaulted but never read. Delete or use.

**F4 (Nit, test fidelity):** sim does not model unmapped `copy_result` internal `record_consumed` counts (sim reports 0, real calls finish->copy_result per chunk), multi-chunk mapped=false, 320/256 overflow boundary, or forward.cpp collection loops; no HIP-level test of batch vs scalar yet (live A/B needed).

**F5 (Perf, live A/B gate):** flag=1 drops stride sync cliff: `sync_producer_impl` uses GPU spin for count<=65536, else `hipStreamSynchronize` (`collectives.cpp:124`). S=8 K=4: aux 204,800 elems -> hipStreamSynchronize (1/chunk vs 8 scalar spins), SWA 61,440 -> spin; K=8 total_n=72: SWA 110,592 -> also hipStreamSynchronize. GEMM m goes 5/9 -> 40/72/128 (dense m<=16 `launch_rows` vs >16 WMMA; ULP tie risk disclosed). Must gate live greedy + sampled parity and cold/warm/queued TTFT + solo/aggregate decode + prefill + RAM under `S=1..8`, K=4/8.

**F6 (Info, lane_b):** if lane_b ever calls forward/save, copy `dspine2_batch_save` in `init_lanes` (`engine.cpp:659-670`); today no read there.

## Cleanup proof

* Temporary dir `/tmp/rev-candc7-sec` and `/tmp/rev-sources-check.log` removed: `ls -d /tmp/rev-candc7-sec` -> absent, `TMP_ABSENT_OK`. (`/tmp/rev-candc7-a` is another reviewer's pre-existing dir, untouched.)
* Worktree `git status --porcelain=v1`: only `?? work/` (the mandated untracked `work/review-candc7-sec/REPORT.md`); `git status --porcelain=v1 --untracked-files=no` -> 0 lines, tracked tree clean; HEAD still `b57436c52299ba973a1c7a84e73e5d15824e40fd`.
* End pinned hashes == START == PINNED:
  * runtime `81eb041062aabf4719e2463c2e596b96ba8a6546d788d228fb2ad492d6931dc7` mode 555
  * kernel `eda081b98a1a75d136a3a0656983d693fea617e08c13589f4f006d2058f81606` mode 555
  * delta `57f8ad178128f2c16eaab2b5fb398cfd72cc5cd3cda08c59606fab204665372a`
  * overlay `73cab0c370c2a97593b250ddb19adc90d9b210bb2efe09ffb7a82dcd3ed2500c`
  * test `ee80f835ec39ab3d5c7cccf9a116fce5b6de55c6e02af7708c30cafc04a6f64f`
  * `sha256sum -c artifacts.sha256`: 5/5 OK.
* No `hipcc`, `ssh`, `scp`, `cargo`, GPU, or `hw-runs/` access; no tracked repo/global skill/candidate edits.

**APPROVE**
