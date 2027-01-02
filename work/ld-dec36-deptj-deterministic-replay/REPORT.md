# LD-DEC36 | Root-cause audit and deterministic replay protocol

Scope: archived traces under `research128/hw-runs`, source audit of
`research128/cand-c-v7b-cross/src` (DSpine2 build, abbreviated `S/`) and
`research128/spellbreak-c-v2-cross/src` (DFly2 build, abbreviated `F/`),
plus the replay harness in this directory.

## 1. Short answer

The archived greedy drift is not one bug. The dominant term is a
**row-count-dependent kernel/reduction switch**: the same row changes FP32
summing tree when the step has 1 row, 5 rows, 17 rows, or 40 rows. That switch
sits in dense projections (`gemv` vs `small_gemm` vs WMMA `gemm`, Bands/Waves),
MoE dedup (`M=1/3/4`, `Size=16/64`, short/long list dispatch), attention
(`attention` vs `attention_heads<16/32>` vs `attention_prefill`), index
(`index_tile<4/8/16>` vs `index_iu8`), and head chunking (`head_chunk` total
rows). Draft length K changes every step's target M, so even a lossless
speculator moves target rows across those buckets.

Three secondary mechanisms are real and observed too:

1. **Drafter predecessor / batch-save shape**: `DSPINE2_BATCH_SAVE=1` packs
   windows from several streams into one GEMM (`total_n`), while `0` runs one
   window at a time. That changes draft hidden states, hence K, hence target M.
   Wave 7 bs0 vs bs1 differs on 16/16 distinct steady prompts (28/28 stream
   slots), earliest token 20, median 76.
2. **Scheduler composition jitter**: decode slot set/order and mixed prefill
   row counts depend on arrival/admission and cohort sort; suffix/template
   seeds and adaptive K depend on committed history and EMA acceptance. Same S
   can still vary run to run.
3. **Track difference DSpine2 vs DFly2**: same target weights/tokenizer/prompt
   template, different drafter checkpoints and a different runtime/kernel
   build (`TIER1_FUSIONS=1` on D vs `0` on F, plus D-only `topk3` and
   `query_tile` compact change). Solo drift 53/6/21/41 is explained by
   different K/verify row shapes plus build kernel diffs, not by different base
   weights.

RDMA all-reduce is **not** a cause: `reduce3` sums every element as
`(rank0 + rank1) + rank2` with fixed operand order and no atomics; worker pool
splits only contiguous index ranges (`S/kernels/transport/src/reduce3.hpp:32-35,82,237-258`,
`S/kernels/transport/src/rdma_fabric.cpp:3826-3855`). Split-K `shared_split`
exists but decode passes `allow_split=false` (`S/kernels/hip/linear.hip:2425-2430,2477-2483`).
`build_schedule` LDS `atomicAdd` only assigns list slots; per-row math uses
`order[r]` and list contents, not list index (`linear.hip:1945,2352-2356`).

## 2. Archived greedy divergence inventory

Token IDs are read from `fw1-trace.jsonl`; `fd` = first differing completion
token index (0-based), `same` = equal. Warmup "Reply OK" (33/37 tok) never
differs. Solo trace `4d` prompts: 72-token prose, 5657-token edit, 409647
cold Kiln, 409698 cached tool-return.

### 2.1 Solo (`S=1`, temp=0)

| Pair | Common prompts | Differences (prompt tokens: fd) |
|---|---:|---|
| Any DSpine2 vs any DFly2 (5 D builds x 5 F builds, 25 pairs) | 4 or 5 | `72:53`, `5657:6`, `409647:21`, `409698:41` (last when present) |
| DSpine2 `v4-v3c` vs `v4b-v3c`, `v5-bm128`, `v6-engram-ag`, `v6-headroom` | 5 | `409698:137` only |
| DSpine2 later builds among themselves (`v4b`, `v5`, `v6`, `v6-headroom`) | 4 or 5 | 0 |
| DFly2 `a30` vs `base`, `a30b`, `c-v2-engram-ag`, `c-v2-embed0` | 4 | `409647:163` only |
| DFly2 `base` vs `a30b`, `c-v2-engram-ag`, `c-v2-embed0` | 4 or 5 | 0 |

Exact trace anchors: `cluster-ab-checkpoint-20261230/cand-c-v4-v3c-logs`, 
`cluster-ab-wave3-v4b-20261230/cand-c-v4b-v3c-logs`,
`cluster-ab-wave4-20261230/cand-c-v5-bm128-4d-logs`,
`cluster-ab-wave5-20261230/cand-c-v6-engram-ag-4d-logs`,
`cluster-ab-wave7-20261230/cand-c-v6-engram-ag-headroom-4d-logs`,
`cluster-ab-spellbreak-20261230/spellbreak-base-logs`,
`cluster-ab-wave2-20261230/spellbreak-a30-logs`,
`cluster-ab-wave4-20261230/spellbreak-a30b-logs`,
`cluster-ab-wave5-20261230/spellbreak-c-v2-engram-ag-logs`,
`cluster-ab-wave6-20261230/spellbreak-c-v2-embed0-k2-logs`.

Note: archived runs have no identical solo-vs-concurrent prompt (solo 4d uses
different prompts from steady streams). Wave 9 Test C closes that gap.

### 2.2 Same build, same steady prompt across S=2/4/8

Every steady trace repeats each prompt at S=2, S=4, S=8. Format below:
`slot: fd(S2 vs S4), fd(S2 vs S8)`; prose slot length 83 tokens, edit slot
length 934 tokens. A dash means only two occurrences (S4 vs S8 or S2 vs S8).

| Trace | Prose s0 | Prose s1 | Prose s2 | Prose s3 | Edit s0 | Edit s1 | Edit s2 | Edit s3 |
|---|---|---|---|---|---|---|---|---|
| wave3 v4b-v3c | 59,59 | 42,20 | 97 | 31 | 102,55 | 42,42 | 84 | 55 |
| wave3 v4b-max8 | 20,20 | 20,24 | 93 | 20 | 42,42 | 37,37 | 41 | 55 |
| wave3 stock-b8-steady | 59,20 | 61,146 | 20 | 85 | 66,66 | 316,170 | 55 | 55 |
| wave4 v5-v3d-multi8 | 44,68 | 20,20 | 119 | 20 | 42,42 | 55,67 | 55 | 55 |
| wave4 spellbreak-a30b | 20,20 | 24,20 | 20 | 60 | 15,158 | 66,55 | 41 | 66 |
| wave5 v6-clean-k6 | 59,59 | 20,20 | 24 | 20 | 42,42 | 55,67 | 55 | 55 |
| wave5 v6-clean-k8-p15 | 59,59 | 42,20 | 54 | 141 | 55,102 | 55,66 | 55 | 55 |
| wave5 spellbreak-c-v2-engram | 20,59 | 42,42 | 20 | 141 | 42,42 | 69,55 | 41 | 115 |
| wave6 v4b-v3d-k1 | 20,59 | 20,57 | 20 | 20 | 42,42 | 37,37 | 54 | 146 |
| wave6 v4b-v3d-k2 | 66,66 | 94,20 | 20 | 20 | 42,42 | 55,55 | 69 | 55 |
| wave6 v4b-v3d-k3 | 49,49 | 57,57 | 119 | 20 | 42,42 | 37,37 | 54 | 55 |
| wave6 spellbreak-c-v2-embed0-k2 | 20,59 | 42,24 | 20 | 61 | 172,163 | 55,55 | 41 | 73 |
| wave7 v7-bs0-k4 | 67,59 | 20,20 | 93 | 20 | 163,102 | 55,67 | 76 | 41 |
| wave7 v7-bs1-k4 | 59,20 | 93,24 | 93 | 20 | 163,55 | 158,66 | 41 | 55 |
| wave7 v7-bs1-max3 | 49,20 | 20,20 | 59 | 20 | 102,116 | 67,67 | 41 | 70 |
| wave8 v7b-a22m1-k3 | 44,44 | 20,20 | 107 | 20 | 224,100 | 37,37 | 69 | 84 |

Every trace has 8/8 duplicate prompts diverging or equal per the table; no
trace is exact across S. Earliest observed same-build drift is token **20**.

### 2.3 Cross arm steady pairs (28 matched stream-slots = 16 distinct prompts)

| Pair | Diff / matched slots | fd min / median / max |
|---|---:|---|
| v3c stock max3 vs v4b max8 | 16/16 prompts (28/28 slots) | 20 / 56 / 322 |
| v3c D max3 vs v4b max8 | 16/16 prompts (28/28 slots) | 20 / 64 / 355 |
| v4b max8 vs spellbreak-a30b max8 | 16/16 (28/28) | 20 / 54.5 / 144 |
| v6-k6 max8 vs v6-k8-p15 max8 | 16/16 (28/28) | 20 / 63.5 / 242 |
| v7 bs0 max8 vs bs1 max8 | 16/16 (28/28) | 20 / 76 / 203 |
| v7 bs1 max8 vs bs1 max3 | 16/16 (28/28) | 20 / 54.5 / 114 |
| v6-k6 max8 vs F c-v2 max8 | 16/16 (28/28) | 20 / 55 / 530 |
| v4b-k2 max8 vs F c-v2-embed0-k2 max8 | 16/16 (28/28) | 20 / 55 / 164 |
| v7b-a22m1-k3 vs v7-bs1-k4 | 16/16 (28/28) | 20 / 54.5 / 182 |

The A43 report table lines 125-165 matches these counts (28/28 stream slots).

## 3. Code-level root-cause inventory

### A. Shape-dependent arithmetic (all paths)

1. **Dense linear dispatch by M and K blocks**:
   - `m==1` GEMV vs `m>1` GEMM: `linear_bf16_to_bf16/f32` call `hm_*_gemv`
     at `rows==1` else `hm_*_gemm` (`S/kernels/runtime/src/forward.cpp:55-89`),
     then `linear()` dispatches `m==1` -> `launch_gemv` else `launch_gemm`
     (`S/kernels/hip/linear.hip:645-648`).
   - `launch_gemm`: `Cols=16` -> `small_gemm<Waves=8 or 4, Bands=1/2>` with
     WMMA over K chunks strided by `Waves`; `Cols=64/128` -> `gemm` tile over
     64 rows and `depth`/`stages` panels (`linear.hip:350-405,495-589,591-616`).
     `Waves` and `Bands` change the final reduction tree (`partial[...][Waves]`
     then sum `j=0..Waves-1`, `linear.hip:390-405`). Threshold `blocks>=64 &&
     m<=32` switches Waves 8->4 (`linear.hip:602-607`), and `m>16` switches
     Bands 1->2 (`linear.hip:609-612`). `gemm_cols`, `m`, `blocks` all matter.
   - `ProjectionSlice::launch` pads clipped rows to original bucket (`limit=16`
     BF16, `64` FP8) so YOCO/second-stream clipping keeps shape
     (`S/kernels/runtime/src/runtime_internal.hpp:1851-1861`,
     `forward.cpp:45,77`), but a genuinely smaller step still switches bucket.
   - `paired` QKV runs only when `slice.original<=16`; else two separate
     projections (`forward.cpp:942-991`).

2. **MoE dedup bucket and list split** (target and draft):
   - `launch_dedup` selects template by `p.m`: `m<=4 -> M=4`; `5..8 topk6
     !allow_split -> M=1,Size16,Limit8`; `9..16 -> M=3,Size16`;
     `17..32 -> M=3,Size64`; `33..64 -> M=3,Size64,Limit64`
     (`linear.hip:2451-2463`), with `split = M<=3` and `short_cap=1..3`
     (`linear.hip:2387-2388`).
   - `dedup_shared_long` routes short lists (`<=3` with 2x capacity) and
     medium lists (`<=7` with 2x capacity) to different `dedup_rows` rows/
     capacity than long lists (`linear.hip:2241-2253`). `dedup_rows` sums
     per-lane K chunks via `sum_wave` and quantizes hidden per 32 cols
     (`linear.hip:2048-2137`); changing `Capacity`, `Rows`, `M`, or `Size`
     changes each row's summation order.
   - `dedup_reduce` adds a row's partials in declared topk order then adds
     shared (`linear.hip:2348-2356`). The partials are already shape/list
     dependent, so this fixed tail does not restore parity.
   - Fused route+schedule+quant vs separate schedule+quant (`tier1`):
     `fused_dedup = (tier1_fusions || !u2) && rows>=2 && original<=16`, and
     `fused_m1 = tier1 && rows==1 && original==1`
     (`forward.cpp:1505-1552`). D runs `TIER1_FUSIONS=1`; F overrides to `0`
     (`run_3node_arm.sh:153-155,183,264`). `route_schedule_and_quant` builds
     schedule with `Size=16` even on Size=64 paths (`linear.hip:2394-2399` vs
     separate `2403-2412`).
   - `shared_split` Split-K uses 2 blocks x M rows and fixed
     `p.partial[i]+p.partial[2*size+i]` combine (`linear.hip:1124-1180`);
     only benchmark passes `allow_split=true`.

3. **Attention kernel thresholds**:
   - `hm_sparse_mla` routes `m>16 && heads>16 && width>=256` to
     `attention_prefill` (`S/kernels/hip/attention.hip:380-407`);
     otherwise `attention_keys(m,heads)` returns 16 for `m>=16`, 32 for
     `m<16` (`S/kernels/hip/pages.hpp:14-17`), selecting
     `attention_heads<16/32>` vs scalar `attention`. Scalar `attention` sums
     scores with 8 waves (`attention.hip:26-84`); `attention_heads` uses WMMA
     + 4-way partial transpose and different softmax order
     (`attention.hip:125-300`); `attention_prefill` has another order
     (`attention_prefill.hpp:23-...`).
   - Multi-run concurrent decode (`runs.size()>1`) takes
     `ops::attention_kv_build_multi` + one `hm_sparse_mla` with
     `pa.m=rows` (`forward.cpp:1027-1086,1394-1407`); solo takes per-run
     `cnt` loops (`forward.cpp:1102-1392`). So the *same* stream's row is
     computed in a different `pa.m` bucket and shared-bank path when S>1.
   - `long_attention_rows` also forces 32-row tiles near boundaries
     (`runtime_internal.hpp:202-209`, `forward.cpp:1300-1311`).

4. **Index selection**:
   - `hm_index_iu8` uses `rows=1` special `index_iu8` vs
     `index_tile<4/8/16>` (`S/kernels/hip/index.hip:564-600`); `query_tile`
     differs for compact candidates (`index.hip:588-596`: `m<16 ? 8 : 16`
     vs D's `m<=4 ? 4 : m<=8 ? 8 : 16` in F build `index.hip` diff at 588).
   - `hm_select_tiled` thresholds by `p.m` (`index.hip:855-875`); tie/cutoff
     ordering deterministic but index logits FP order changes with `Rows`.

5. **Head logits + chunking**:
   - `HeadRows` includes only emitting rows (`forward.cpp:2977`,
     `runtime_internal.hpp:867-888`), so total head rows = step emitting rows,
     which changes with S/K/draft acceptance.
   - `head_chunk(row,total,width)` balances chunks by `total` and 256-row cap
     (`runtime_internal.hpp:895-903`); `HeadProjection::load` runs
     `linear_bf16_to_f32` over `current.count` rows (`forward.cpp:2205-2220`).
     Total emitting rows changes GEMM bucket and row chunk assignment.
   - `prepare` chooses fused `head_gemv_local_argmax` when
     `tier1 && head.size<=16 && head_rows==head.rows ...` else linear+argmax
     (`forward.cpp:2232-2257`). Solo single-stream verify calls
     `greedy_verify_picks` reading precomputed scores (`forward.cpp:3021-3028`,
     `462-482`); multi-stream verify calls `greedy_commit_count(target,drafts)`
     (`forward.cpp:3021-3025`, `runtime_internal.hpp:1654-1660`). Same argmax
     semantics, different batch total/chunk.

6. **Prefill/graph shape coupling**:
   - `ProjectionSlice` / `prompt_slice` preserves 4096 block shape including
     cached prefix trim (`runtime_internal.hpp:1866-1900`); YOCO spans call
     `prompt_shape` (`forward.cpp:1804`), so mixed prefill chunks (128..512
     rows) and decode rows in one step (`ffi.rs:4038-4180`) shift M for all
     rows.
   - Solo HIP graph cache keyed by exact `rows` 1..16 (`runtime_internal.hpp:1195-1203`,
     `forward.cpp:1581-1591,1882-1907`); rows>16 falls back eager, `MR FFN`
     graph key uses rows + mode (`forward.cpp:1698-1705`). Graph replay uses
     same kernels but makes shape choice sticky by rows bucket.

### B. Speculative K, predecessor, and rollback (SPEC=0 vs SPEC=1)

1. **K varies per step/stream, so M=K+1 varies**:
   - Solo bypasses adaptive multi-K: `draft_cap` returns `kSpecMaxDrafts`
     (512) when `active<=1` (`runtime_internal.hpp:653-663`); actual count is
     min(pending drafts, remaining, cap) in `plan_drafts`/`resolve_drafts`
     (`S/kernels/runtime/src/spec.cpp:1144-1190, 1240-1360`). D learned block =
     8 (`kDspine2Block`), DFly rows = 6 (`kDflyRows`, `runtime_internal.hpp:69-70,758-810`);
     suffix seeds up to `HALOMESH_SUFFIX_MAX_K=512` (run script 181).
   - Multi-stream: `spec_max_active=3`, `spec_multi_k=4` (run script 183)
     limits active K; `allocate_drafts` weights by `ema_accept` and remaps
     actual pending count (`spec.cpp:1096-1118,1160-1190,1318-1345`).
   - Every K change changes target rows M=K+1 and therefore all buckets in A.

2. **Drafter predecessor depends on batch packing/stream count**:
   - DFly: `save_predecessor` picks `row=first+count-1` from
     `dfly_staged/x_norm/dfly_topk_save` (`forward.cpp:2159-2198`), called
     pre-prefill or post-verify at committed row (`forward.cpp:2892-2916,
     3214-3222`). Pack window fused vs separate writes `dfly_staged`
     (`forward.cpp:875-895,956-962`).
   - DSpine2 scalar: `run_window(win_first,win_n)` up to 128 rows calls
     `linear_*` with `win_n` (`dspine2.cpp:1114-1245`). Batch save:
     `dspine2_save_predecessor_batch` uses scalar only when
     `win_plan.win_count==1`; otherwise packs `total_n` rows across windows and
     calls the same linears with `total_n` (`dspine2.cpp:1250-1345,1377-1422`).
     That changes predecessor hidden -> drafts -> K -> target M. Archived
     bs0 vs bs1 differs 28/28 stream slots (`wave7`).
   - Draft batch itself is S-dependent: `Dspine2Batch::rows() = size*8`
     (`runtime_internal.hpp:804-806`, `dspine2.cpp:1527,1767`);
     `DflyBatch::rows() = size*6` sorted by depth
     (`runtime_internal.hpp:758-792`, `spec.cpp:749-900`). Draft logits/heads
     use `linear/gemm` buckets too (`spec.cpp:768-900`,
     `dspine2.cpp:118-250,170-...`), so even draft proposals change with S.

3. **Rollback path audit** (what is restored, what is not):
   - Snapshots pages, Engram hist, comp_state per verify run
     (`forward.cpp:2773-2786`); restore: window ring journal
     (`forward.cpp:3180-3181`, kernel `runtime_ops.hip:963-973,5220-5224`;
     `journal_restore_count` clamps to `kWindow=128`, fixes wrap slots),
     comp_state + replay of valid compressor rows (`forward.cpp:3184-3193`),
     page release beyond kept page boundary (`forward.cpp:3195-3199`,
     `SpecPages::rollback` `runtime_internal.hpp:1700-1716`), Engram history
     (`forward.cpp:3200-3212`), MTP seed for committed-only rows
     (`forward.cpp:3223-3225`, `spec.cpp:250-315`), DFly/DSpine2 predecessor
     save at `valid_rows` (`forward.cpp:3214-3221,3247-3250`).
   - `s->processed += valid_rows`; emitted tokens append via `TokenSink`
     (`forward.cpp:2670-2695,3226-3237`); rejects restore only rows past
     `valid_rows=spec_valid_rows(count,emitted)` (`runtime_internal.hpp:1661-1665`,
     `forward.cpp:3175`). Verified: no obvious rollback leak; first-order
     spec drift is still M-shape (row0 of a K+1 verify batch vs M=1 plain).
   - Caveat to test in Wave 9: `dfly_topk_save`/`dfly_staged` are overwritten
     by next step, but `save_predecessor` for DFly reads `e.x_norm+row` after
     head/predecessor; if head chunk or post-norm overwrote row slice in
     mixed batch, predecessor leaks. Also `spec_q_probs` / `pending_q_sparse`
     vs `pending_q_sharded` selection can change verification math
     (unfiltered vs filtered distribution paths, `forward.cpp:3038-3137`).

### C. Control-plane arrival/order/suffix coupling

1. `run_decode_batch` collects active prefills-done in `active` order, sorts
   by `(cohort, admission index)` (`S/control-plane/src/ffi.rs:3863-3899`);
   `active` order changes when sequences finish via `swap_remove`
   (`ffi.rs:3225`) or admit in different arrival order (`ffi.rs:3730`).
   `cohort_key` sorts same-prefix users together (`ffi.rs:1028-1034,3877`).
   Batch row count `n_decodes` sets M for every row.
2. `run_mixed_batch` puts prefill chunk at slot 0 + decodes at 1..n
   (`ffi.rs:4038-4180`), so prefill chunk size (budget/EMA/age timing,
   `ffi.rs:3997-4028`, `MixedBudget`) changes total M and every decode row
   bucket. `HALOMESH_MIXED_BATCH=1`, `HM_STEP_BUDGET_MS=250` (run script 261-262).
3. Suffix/template seeds: `seed_drafts_for` queries shared speculator history
   (`ffi.rs:3384-3435`), trims `max_k` by active count
   (`ffi.rs:3401-3412`, `concurrent_suffix_limit` `2262-2270`), commits
   emitted tokens (`ffi.rs:3372-3377`) and even request input tokens
   (`ffi.rs:3702`); speculator scope is `(user,model,tokenizer)`
   (`speculation.rs:12-35,221-260`). Run order changes suffix hits -> K -> M.
4. Adaptive hints: CP `DrrPlanner` picks `k_star` from acceptance EMA and
   `fairness_lead_cap` (`scheduler.rs:314-332,524-573`); runtime adaptive
   `draft_cap` backs off/probes (`runtime_internal.hpp:653-680`) and
   `DraftQuota` weights by `ema_accept` (`spec.cpp:1096-1118`). Acceptance
   flips with FP shape, feedback loop changes future K/M.

### D. Track 1 (DSpine2) vs Track 2 (DFly2) identity

- **Same target weights**: both run shards `/var/lib/rufyxinfer/models/deepseek-v41-1214-zip3-u2/rank{0,1,2}.{hmidx,text.bin,mtp.bin,vision.bin}`
  (`run_3node_arm.sh:165-168,238-241`), same tokenizer path
  (`.../deepseek-v41-1214/tokenizer.json`, 235), same `HALOMESH_MODEL_ID`,
  same prompt template (`build_prompt`, `control-plane/src/wire.rs:1076`),
  same sampling defaults (`resolve_sampling` temp default 1.0, top_p 1.0,
  `wire.rs:236-251`); archived prompts hash-identical across tracks.
- **Different drafters**: D loads `dspine2-b8-zip3-u2/rank*.dspine2.{hmidx,bin}`
  with `DSPINE2_MIN_CUM_PROB=0.30`, `DSPINE2_K=8` default
  (`run_3node_arm.sh:148-151`, `runtime_internal.hpp:69-104,1509`);
  F loads `dfly2-spellbreak-v2e-zip3/rank*.dfly.{hmidx,bin}` with
  `DFLY_SHORTLIST_K=4096`, `kDflyRows=6`, `kMtpBlock=5`
  (`run_3node_arm.sh:153-155`, `runtime_internal.hpp:69-70,758-792`).
  Loader binds `mtp` + `dspine2` (`selected_prefix_bridge`, core/head tables)
  in D (`S/kernels/runtime/src/loader.cpp:217-...`, `bind_dspine2`) vs `dfly`
  section in F (`loader.cpp:77-190,1795-1815,1987`). Shared `mtp.*` is DSpark
  fallback when external drafter absent (`spec.cpp:250-350`).
- **Different target kernel behavior**: D runtime v7b has `TIER1_FUSIONS=1`,
  `topk3_dedup_schedule`, D-only `query_tile` compact branch
  (`S/kernels/hip/index.hip:588-596`), D-only DSpine2 save/gather code; F
  runtime c-v2 has `TIER1_FUSIONS=0`, `topk3` absent, Engram allgather path,
  fused schedule template differences (`F/kernels/hip/linear.hip` diff at
  1976-2032,2367-2510). Thus D solo vs F solo can differ at fixed prompt even
  before draft K shape, and at different token positions (53/6/21/41).

## 4. Wave 9 controlled protocol

Run all arms fresh process per config; pin harness to core 6
(`taskset -c 6`). Keep trace sink on (`HALOMESH_TRACE_SINK_URL=http://127.0.0.1:18081/api/ingest`
already in `run_3node_arm.sh:267`) and copy `/tmp/hm-bench/trace.jsonl` as
`$WAVE9/<arm>/trace.jsonl`; harness `--trace-file` tails live file and matches
by messages/seed/content (response id intentionally differs from trace id).
Store JSON verdicts under `hw-runs/wave9-*`. Use same prompt file across arms
(copy archived 4d prompts plus 8 steady prompts; `max_tokens=64`).

Harness CLI shape (ready to copy on framework-1 loopback):

```bash
taskset -c 6 python3 det_replay_verify.py \
  --base-url http://127.0.0.1:18080 \
  --model deepseek-v4.1-flash-1214 \
  --api-key "$KEY" --trace-file /tmp/hm-bench/trace.jsonl --trace-wait 3.0 \
  --prompts-file prompts.json --max-tokens 64 --timeout 600
```

Note: current gateway ignores `logprobs`/`top_logprobs` fields (not in
`ChatRequest` `wire.rs:82-127` and response `http.rs:889-930`), so harness
will report `logprobs_available:false` until an opt-in debug field returns
top-k values; it still dumps exact token-ID drift position + prompt. For
top-k margin at first diff, add temporary env-gated debug (see below).

### A. Build A vs Build B, SPEC=0, S=1, temp=0

Arm env: `HALOMESH_SPEC_ENABLED=0`, `HALOMESH_SUFFIX_MAX_K=0`,
`HALOMESH_CP_SUFFIX_MAX_K=1`, `HALOMESH_BATCH_SPEC_ADAPTIVE=0`,
`HALOMESH_MIXED_BATCH=0` (isolate pure decode), `HALOMESH_HIP_GRAPHS=1`
(both builds same), fresh gateway/workers.

```bash
# Build A
python3 det_replay_verify.py --test a ... --record wave9/a_spec0.json
# Build B (restart fresh process)
python3 det_replay_verify.py --test a ... --baseline wave9/a_spec0.json \
  --candidate-label buildB --json-out wave9/a_compare.json
```

Gate: `status=pass`, `token_ids_compared==prompts`, 100.000% exact. If fail:
`divergences[i].position` + `prompt_id` pinpoints first token; run with
`--trace-file` means `unit=token_id`.

### B. SPEC=0 vs SPEC=1, fixed S=1, temp=0 (rollback exactness)

Same build (use v7b DSpine2 and c-v2 DFly2 separately). Fresh process per side;
keep trace. Sub-runs:

- B0: `SPEC_ENABLED=0`, capture baseline `b_spec0.json`.
- B1: `SPEC_ENABLED=1`, `SUFFIX_MAX_K=0`, `BATCH_SPEC_ADAPTIVE=0`,
  `DSPINE2_K=8` (or `DFLY_SHORTLIST_K=4096`), compare.
- B2: same as B1 but `DSPINE2_K=1` (small K bucket) to separate K=1 row0
  shape from rollback.
- B3: repeat B1 with fresh process and compare against B1 capture to expose
  suffix/state history only.

```bash
python3 det_replay_verify.py --test b ... --record wave9/b_spec0.json
# restart with SPEC_ENABLED=1
python3 det_replay_verify.py --test b ... --baseline wave9/b_spec0.json \
  --candidate-label spec1 --json-out wave9/b_compare.json
```

Interpretation:
- Pass B1: verification/rollback bit-exact at this build/step shapes.
- Fail B1 at first token of a verify step (position pattern aligned with K+1
  acceptance blocks): row 0 M=K+1 vs M=1 bucket; compare B2 K=1 to separate.
- Fail only after a rejection/bonus position: rollback/KV/predecessor state.
  Instrument first diff: dump per-step `plan.rows.size()`, per-slot
  `run.count`, `spec_drafts`, `head.size`, dedup `p.m`, attention `pa.m`,
  kernel bucket/env, and pre-head logits top-2 margin (`forward.cpp:2216,2244`);
  if margin > 1e-3 it is a state bug, if margin ~1e-4..1e-6 it is shape FP.

### C. Synchronized barrier S=2/4/8 vs S=1 solo, temp=0

Fresh process, `SPEC_ENABLED=0` first (pure target batching), then repeat with
`SPEC_ENABLED=1` + `SUFFIX_MAX_K=0`, `BATCH_SPEC_ADAPTIVE=0`; prompts = 8
fixed distinct prompts; `--repeats 3 --solo-repeats 2 --stream-counts 2,4,8`,
`--max-tokens 32`, `--trace-file /tmp/hm-bench/trace.jsonl`, `taskset -c 6`.

```bash
taskset -c 6 python3 det_replay_verify.py --test c ... --json-out wave9/c.json
```

Gates in JSON:
- `gates.run_to_run_determinism`: solo repeats + same-S repeats exact.
  False -> scheduler batch composition/arrival jitter or suffix/drafter state.
- `gates.solo_parity`: S vs solo exact. False with determinism True ->
  deterministic batch-shape FP (expected ~token 20+); `diagnosis` says
  `deterministic_batch_size_sensitive`.
- `same_S_repeat_divergences` lists S/repeat/slot/pos; inspect with cp trace
  per-request order. If same-S differs, test with `MIXED_BATCH=0`,
  `SUFFIX_MAX_K=0`, `HIP_GRAPHS=0`, `TIER1_FUSIONS=0` to isolate.
- `cross_S_divergences` compares S2/S4/S8 same prompt; `solo_parity_divergences`
  includes solo/concurrent token IDs.

### D. temp=0.7 multi-seed parity (SPEC=0 vs SPEC=1 and base vs cand)

Fresh process per side, `--temperature 0.7 --top-p 1.0 --samples 400
--d-prompt-count 2 --d-max-tokens 4 --seed-base 0 --permutations 400
--alpha 0.01`; trace captures tokens; harness computes per-position + pooled
token chi-square (df/cells/min expected), two-sample KS, TV + TV permutation,
and logprob scalar KS/top-k TV if response provides logprobs.

```bash
python3 det_replay_verify.py --test d ... --record wave9/d_spec0.json
# restart with SPEC_ENABLED=1
python3 det_replay_verify.py --test d ... --baseline wave9/d_spec0.json \
  --candidate-label spec1 --json-out wave9/d_compare.json
```

Gate: `status=pass` means no token/logprob test below Bonferroni
`alpha/n_tests`; `significant_tests` names biased position/token/logprob
stat. Archive only had one sampled repeat temp 0.6 seed 42 (report line 15),
so this is the first real distribution gate.

## 5. Harness and tests

Files (all untracked under `work/ld-dec36-deptj-deterministic-replay/`):

- `det_replay_verify.py`: stdlib-only client (`urllib`) for
  `POST /v1/chat/completions`, strict response schema validation, trace
  matching for exact `completion_token_ids`, Test A/B/D capture/compare,
  Test C `threading.Barrier(S+1)` launch with repeats/solo ref, exact
  chi-square (incomplete gamma), two-sample KS, TV + permutation, logprob
  tests, JSON verdict + CLI exit codes 0/1/2.
- `test_det_replay_verify.py`: local `ThreadingHTTPServer` mock with trace
  writer, logprobs toggle, 400 fallback, schema error, batch-vs-solo mock,
  arrival jitter mock, bias distribution mock. 10 tests.

Verified command:

```bash
cd work/ld-dec36-deptj-deterministic-replay
taskset -c 6 python3 -m unittest -v test_det_replay_verify.py
# Ran 10 tests in 1.339s, OK (5 consecutive green runs on core 6)
```

Test coverage summary:
- exact capture+compare pass, flip at pos 5 detects pos 5 + top_logprobs;
- Test B spec drift pos 3 fail then same pass;
- 400 logprobs fallback + malformed schema exit 2;
- Test C batch mock: repeats exact, solo parity false pos 12, diagnosis
  deterministic_batch_size_sensitive; jitter mock: determinism false pos 4;
- Test D bias 0.15 shift: `biased=True`, chi2 p~1.1e-4, TV>0.05, KS<0.01,
  logprob KS/TV significant; clean same-weight pass `biased=False`.

Cleanup: only these 3 files remain in this work dir; `/tmp/halomesh` analysis
scripts removed before handoff.

## 6. Fixed-first-diff decisions

| Observation | Root cause bucket | First fix to test |
|---|---|---|
| S repeat differs same prompt | CP slot/composition + suffix K + predecessor | sort slots deterministic, disable suffix/template seeds, freeze active set via barrier; rerun C |
| S repeat exact, S vs solo fd ~20+ | M bucket FP order (linear/dedup/attn/index/head) | force fixed row bucket per row (`ProjectionSlice` style 17/65 padding), fixed head chunk, finite-row dedup path independent of list count; re-run A/B/C |
| Solo SPEC0 vs SPEC1 drift early in verify | M=K+1 bucket + K decision | compare K=1 vs K=8 / `BATCH_SPEC_ADAPTIVE=0`; check margin at first diff; normalize dedup/linear row templates by launch bucket |
| bs0 vs bs1 steady drift | batch save `total_n` vs scalar `win_n` + predecessor hidden | force batch save chunks to per-window `win_n` shape or pad per request; compare B and C |
| DSpine2 vs DFly2 solo 53/6/21/41 | different drafter K + tier1/build kernel diffs | run D build with `TIER1_FUSIONS=0`, DFLY drafter or forced K same; compare A with same drafter |
| bias only in D distribution | sampler/residual/q-probs | inspect `verify_one_row` acceptance residual (`forward.cpp:3068-3137`) and `logits_sample_shard` |
