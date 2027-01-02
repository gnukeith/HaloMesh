# C09 independent blind review — unreachable block exchange + direct mapped frames

## 1. Pinned evidence

Commands run in `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/pinned/c09`:

- `sha256sum manifest.sha256` = `9fc05aa21741ee95263307fd944c10c6308ab75699883e4a450d73e13310386f`
- `sha256sum candidate.patch` = `4f15f23f7a941f8e07ebd19b4fd873e0656ed150d41b100ec65c6854361970e2`
- `sha256sum -c manifest.sha256`: all base/candidate files + patch OK (apply.log: 4 files).
- Patch only touches `runtime/src/{dist_index.hpp,runtime_internal.hpp,schedule.cpp,forward.cpp}`; **0 test hunks, 0 ledger/benchmark hunks**.

Artifacts (all under `work/d103/`): `PLAN.md`, `review_test.cpp`, `review_test`, `run.log`.
Run: `taskset -c 0`, `ulimit -v 819200`, `ulimit -f 16384`; RSS 356,840 KiB; 98.9 s; `TOTAL_FAILURES=0`.

## 2. What changed (and why)

1. `YocoPlan::late_dead` (`schedule.cpp:59`) says `[p0+row, p0+row+count)` misses every compact cone `[begin(24,E),E)`.
2. Layer20 solo-YOCO call with `late_dead` uses half stride 513w/2052B (tokens only), still validates own blocks in 426-row slices in second peer slot, folds protocol into row status, omits peer block H2D (`forward.cpp:757-762,846-908`). Live uses cap341/full 2561w/10244B.
3. All dist calls (incl. layers 2/8/14 and live layer20) use `hipMemcpy2DAsync` D→mapped gather_buf at frame stride for payload, then host stamps status words (`forward.cpp:775-796,870-877`, `dist_index.hpp:200-215`). Nonzero status still `pack_frame` pads whole frame.
4. `validate_block_list` extracted byte-identical (`dist_index.hpp:229-235,284`); chunked own-block validation (`4660`/`validate_chunk_frames`).

## 3. Liveness / order / causality (independent derivation)

`begin(layer,E) = max((E/128*128) - (40-layer)*128, 0)`. For `E`, `begin(24)=page-2048`, `begin(28)=page-1536`, `32=page-1024`, `36=page-512`; therefore `begin(24) <= begin(28) <= begin(32) <= begin(36)`, cone `[begin(24),E) ⊇ [begin(28),E) ⊇ ...`. `spans(L,base,count)` live (non-kv_only) parts are exactly `[begin(L,E),E)` clipped to `[p0+base,p0+base+count)` for each endpoint `E ∈ {total, cuts>p0, prefix>p0, emit abs+1}` sorted. `late_dead` overlap test `hi>begin24(E) && lo<E` is the exact complement of union live compact spans. This held for all 180 randomized endpoint/p0/prefix/emit/spec/image/late/slot plans and all call windows (harness calls actual `YocoPlan`).

**Only compact readers exist**: `is_index_source` dense set is {2,8,14,20,24,28,32,36}; `index_queries` assigns compact=`layer>20`, so compact dist reader layers are 24/28/32/36 (`forward.cpp:1051-1054,1361,1205`). Dense layer20 call spans whole tile `[base,base+count)` (`schedule.cpp:81-83`), so `late_dead(base+row,count)` checks the whole call; serial tiles/dual lanes pass their `batch.start` and stay rank-identical. DFly shortlist overwrites `cand_ids[0..n*k)` before reading (`spec.cpp:852-883`), not layer20 blocks; `dspine2` uses separate `dspine2_cand_ids`. Layers 28/32/36 `save_predecessor` read taps/topk, not cand_ids. Dead remote `cand_ids` genuinely unread.

**Fence/publication order**
| Round | GPU enqueue | Fence/host | RDMA/host read |
|---|---|---|---|
| c=0 | `produce(cp0)` D2D payload; raw_err D2H | one `hipStreamSynchronize` (shared by produce+raw_err; retires prior call H2D from peer slots) | stamp status; D2H block slices if dead (each copies then sync); allgather memcpy local slice to tx |
| c>0 | previous H2D peer enqueue then `produce(cp)` on same stream (disjoint rows); sync retires prior H2D | sync payload; dead slice D2H+sync; stamp | allgather; validate reads wire; H2D peers; last chunk leaves H2D in-stream as base |
No producer/status overlap (sync between). Dead slice D2H writes second peer slot only after prior H2D reads retired. Empty slice writes status word0. Last chunk ordering unchanged from base. Base syncs=2*n_chunks; candidate live=n_chunks; candidate dead=n_chunks+max_rank ceil(own/426).

**Rank agreement**: wire mode derives from broadcast `plan` + `first_seq.prefix_end/cuts`, both set identically from broadcast `SlotMeta.prefix` in `restore_prefix` (`prefix.cpp:767-773`; words encoded `engine.cpp:1549,1656`); `e.yoco_skip/e.dist_index` are in fabric readiness signature (`engine.cpp:1237-1238`), so mixed env rejected. `batch==nullptr` is same single-run path all ranks. Cap/offset/length derive solely from broadcast count+wire. All 3 ranks validate same gstat, same fatal flag.

## 4. Validation, failure, defaults, modes, bounds, security

- **Dead validation**: owner rows across all chunks = all rows once; `lengths[cp.row_lo[me]+done+i]` index verified incl. `done`; `validate_block_list` same len=0 pad, ascending, `<n_blocks`, newest pin `(len-1)/8`. Bad block→dead_status bit4→pack_frame pads half frame, every row/empty word carries bit; all ranks validate protocol & E_HIP & set fabric_fatal. Bad page/nonfinite/invalid/unknown raw bits keep base fatal/nonfatal split; `local=0` preserved for block-only failure (base also local=0). Ranks validating local_status nonzero skip blocks exactly as base.
- **Harness fault parity** (all gstat/fatal/local bits equal): dead 4096 slice2 order/pad/pin/range, last row pin, bad token rank1, bad page rank2, nonfinite/invalid/unknown raw, empty trailing slice (5110 rows: 1704/1703/1703, chunk2 rank0 1 row, rank1/2 empty), half-stride bad token, live mismatch free.
- **Defaults/reachability**: `HALOMESH_DIST_INDEX=0`, `HALOMESH_YOCO_SKIP=1` (`engine.cpp:1148,1209`). Omission needs env dist=1 + slot kind1 + `late_flags bit0` + total>0 + single slot + no spec_verify/image + all rows kind0 + n_groups≥32768/rows≥prefill4 + planar n>512. Direct live path runs for all dist calls. YOCO active modes exercised: cold chunks, cuts (live cones at cut-2048..cut, dead gaps), prefix/prefix_end, emitting row, arbitrary p0/unaligned; inactive fallback full wire/wire parity: decode/spec, multi-slot, images, late0, multiple emit overflow, spec_verify. No omission outside solo-YOCO.
- **Bounds**: `kBlockStageRows=426` (>=341); 426*2048=872448 <= kPeerSlotWords 872960; half token 1703*512=871936 <= 872960; full peer 341*(512+2048)=872960 exact. Worst dead 8192: 2 chunks, max rank 2731 rows → 7 slices; live 9 chunks; empty slices valid. `stamp` empty/rows bounds + `SIZE_MAX/sw`; all source offsets inside `[0,8192)`; `produce` rows0 skips copy. `validate_block_list` old len=0/>tables behavior identical.
- **Security**: device IDs still strict-validated before peer H2D; direct D2D cannot bypass token/block/pad/pin; allgather still checks disjoint offsets/lengths; no new allocation except fixed scratch reuse; no log/PII change; malicious rank with different caps fails offsets/lengths/status; `frame_status` masks via status checks.

## 5. Performance attribution (source + harness; no silicon claim)

For dead call `count R` own≈R/3:
- Wire bytes: `10244*R` → `2052*R` (80% down); chunks ceil((R/3)/341) → ceil((R/3)/1703); rank stages ceil(own/426).
- `R=4096`: base chunks5/syncs10/wire 41,959,424 → cand1/5/8,404,992 (5.0x fewer bytes, syncs 10→5).
- `R=2048 live`: 3 chunks both, syncs6→3, wire equal 20,979,716, frame byte-parity true; removes CPU pack memcpy/T0 D2H token readback per chunk.
- E=409647 prompt, 4096-row steps (no cuts): 99/101 steps dead at layer24; wire total 4.196GB→0.875GB, 79.2% down (layer20 only).
- Dead validation savings: per rank wires half, `validate_chunk_frames` scans tokens all + blocks own only; CPU words 41.9MB→19.6MB for R4096, but serial 4/7 D2H slices add sync/latency. First failure costs ≤one 426-row (3.4MB) slice scan; bad block line still `local=0`.
- **Limitation**: whole-call check misses partial dead calls. E=32768: only eligible layer20 step [28672,32768) has live [30720,32768), so `wire=false` never triggers → **0% wire saving at 32768 prompt**; E36864 gives first fully-dead eligible step [28672,32768). Straddling last step also full. Splitting layer20 call at `begin24` or per-chunk row conjunct could recover.
- Cold vs incremental: cold long prompt benefits as above; cuts/prefix create 2048-token live cones around each endpoint and dead gaps; single-token decode live path saves pack/sync but pays 2D copy setup per row (unmeasured).

## 6. Findings (priority order)

**Should fix before merge**
1. `schedule.cpp:55-56` — comment says “`begin()` shrinks as layer rises”; **false**: `begin` grows (24→page-2048, 28→page-1536); cone shrinks. Fix wording so the containment proof reads right.
2. `runtime_internal.hpp:61` vs `:66` — `kCompactIndexLayer=24` is a hand-copied magic number with no `static_assert`/derivation from `is_index_source`/`kIndexSources`. A future sparse-index schedule change silently stale-reads blocks. Derive min compact index layer or static_assert against source list + test.
3. No tests in patch: `test_yoco` (`test_runtime.cpp:5128`) only spans/ring; `test_dist` only eligibility/options. Add: `late_dead == spans complement` (cuts/prefix/emit/microbatch), stamp==pack bytes, dead 5110 empty-slice + bad slice2 pin/order, page/nonfinite/fatal parity, live frame parity. Reviewer harness `work/d103/review_test.cpp` is a ready donor.

**Performance decision needed**
4. `forward.cpp:761-762` whole-call liveness loses E=32768 crossover (0 saving) and last straddling step; consider split at begin24 or chunk-level mask if measurements show TTFT loss.
5. `forward.cpp:787-795` uses `hipMemcpy2DAsync(D2D)` to mapped coherent host with pitches 2052/10244 and `frame+1` offset; `forward.cpp:846-868` serial 426-row D2H+sync. No rocket/measure in patch; gfx1151 2D SDMA/stride efficiency and sync latency are unknown. Keep fallback `HALOMESH_DIST_INDEX=0`; A/B cold 32K/40K/65K/409K, cuts/resume, decode8/spec, four-metric ledger.

**Nits**
6. `forward.cpp:890-895`: block-only dead failure prints `local=0x0 raw_err=0` (same as base but now `dead=0x4` known); optionally print dead status to shorten diagnosis.
7. `forward.cpp:781-795`: on sticky nonfinite/invalid raw error, `produce` already copied IDs before raw_err map; only error-path waste (pack overwrites), harmless.

## 7. Harness/mutation evidence

`review_test.cpp` includes pinned `runtime_internal.hpp`, `dist_index.hpp`, links pinned `schedule.cpp`:
- stamp parity rows0/1/2/341/426/1703 both strides with poisoned status words: 0 fail.
- 180 randomized plans, half/tile/small/random call windows: `late_dead==span complement`, base/cand ret/gstat/fatal, live/owner hashes, live & dead wire byte-parity (vs pack): 0 fail.
- targeted: dead4096 chunks/slices/wire bytes, slice2 faults, last-row pin, token/page/raw errors, 5110 empty trailing slice success+3 faults, mixed straddle, half direct live+bad tok, cuts/prefix/emit cones, all inactive gates.
- mutations all caught: L28 cone(1), dead-boundary(1), dropped `done` length index(3), first-slice-only(1), drop dead_status(1), stamp row0 only(6), produce full pitch(4), stamp full pitch(5). Baseline diff 0.

## 8. Disposition / unknowns / next checks

**Disposition: source correctness PASS (no blocking functional mismatch found; live frame byte-identical, dead outputs/status parity, liveness proof exact); merge hold for findings 1-3; hardware benefit unproven.** No hardware authorization.

[Local workflow details omitted.]
