# D46 correction — arm-1 8×409,600 admission, residency, and per-session prediction

Source-only study; no targets/SSH/network/HIP/cargo/GPU, no raw logs or `hw-runs`, no user material, no commits/deploy/global edits. All numbers are source-derived arithmetic or explicitly labelled estimates/projections; no fresh device or host memory measurement was taken. Executable model and 32 tests: `work/d46-residency/residency_model.py`, `work/d46-residency/test_d46_residency.py` (`taskset -c 0 python3 -m unittest -v test_d46_residency.py`: 32 passed).

Pins and path shorthand:
- Base control plane: `HaloMesh-dspine2` at `db0143abed1c91c5c69f984f0cd69f7df934949d` + `lab/cand-c-v3d/cand_c_v3d_overlay_vs_b8.patch`. `CP/...` below means that composed tree; line numbers are for the patched file.
- Runtime: `research128/cand-c-v7b-cross/src/kernels`; `RT/runtime/src/...` and `RT/transport/...` are relative to it.
- Bare runtime filenames (`workspace.cpp`, `runtime_internal.hpp`, `spec.cpp`, `engine.cpp`, `forward.cpp`, `dspine2.cpp`, `prefix.cpp`, `snapshot.cpp`, `schedule.cpp`, `dist_index.hpp`, `multirun_ffn_graph.hpp`) mean `RT/runtime/src/<file>`; `halomesh_engine.h` means `RT/include/halomesh_engine.h`; `rdma_fabric.cpp`/`engram_io.cpp` mean `RT/transport/src/...`; `halomesh_transport.h` means `RT/transport/include/...`. Bare `main.rs`/`http.rs`/`scheduler.rs`/`prefix.rs`/`ffi.rs`/`session.rs` mean `CP/src/...`; `speculation.rs` means `CP/src/speculation.rs`. `lab/...` paths are relative to the study root.

## 1. What D40 got wrong for arm 1

| Setting | D40 assumption (solo-204 template/defaults) | Actual arm-1 value used here | Source |
|---|---|---|---|
| Physical KV pool | 1 GiB (`1,073,741,824`) | `4,294,967,296` both gateway/worker | `CP/src/main.rs:38,264`; `RT/runtime/src/worker_config.hpp:64` |
| Logical budget inputs | node `106,573,741,824`; matched 1 GiB | node `134,217,728,000`, backbone `99,000,000,000`, drafter `6,500,000,000` | `CP/src/main.rs:381-383,397-401` |
| Engram hot bytes | 8.5/9/9 GiB | gateway `8,053,063,680` (7.5 GiB), workers `8,589,934,592` (8 GiB) | `CP/src/main.rs:265,313`; `CP/src/ffi.rs:5413`; `RT/runtime/src/worker_config.hpp:62,120` |
| Spec policy | adaptive 1, max_active 3, multi_k 4 | adaptive 1, `SPEC_MAX_ACTIVE=8`, `SPEC_MULTI_K=3` | `CP/src/main.rs:292`; `RT/runtime/src/engine.cpp:1083,1089-1090` |
| Graphs/indices | `HIP_GRAPHS=0`, dist/multirun off | `HIP_GRAPHS=1`, `DIST_INDEX=1`, `MULTIRUN_FFN_GRAPHS=1`, `DSPINE2_BATCH_SAVE=1` | `RT/runtime/src/engine.cpp:1076,1079-1080,1116` |
| Mixed flag | default off (`ADAPTIVE_MIXED_ALL=0`) | `ADAPTIVE_MIXED_ALL=1` | `CP/src/main.rs:296`; `CP/src/ffi.rs:4046-4078` |
| Batch/chunk budget | max batch 64, mixed 128..512, 250 ms, solo 8192 | same; explicitly confirmed | `CP/src/main.rs:111-121,124-187`; `CP/src/ffi.rs:78-94,116` |
| Quota / snapshot | default 1 GiB logical quota; snapshot dir set | no user quota override; no prefix snapshot dir | `CP/src/main.rs:385,402-408`; `RT/runtime/src/snapshot.cpp:688-702` |

Not listed in the arm-1 prompt: suffix caps, `HALOMESH_DSPINE2_K`, pingpong, user scope count, request `max_tokens`. Model uses D40-launcher suffix caps 512/512 as primary and source defaults 128/128 as an explicit variant; source defaults `DSPINE2_K=8` (`RT/runtime/src/engine.cpp:1088`), `PREFILL_PINGPONG=1` (`engine.cpp:1071-1084,1130`) and `MAX_CONTEXT_TOKENS=1,048,576` (`CP/src/main.rs:242-252`). `HALOMESH_DSPINE2_BATCH_SAVE=1` has no persistent heap allocation in the model; its batch arrays are stack locals in `RT/runtime/src/forward.cpp:2888-2908,3238-3255`.

## 2. Logical vs physical KV, dynamic limits, and first hard gate

### 2.1 Logical/physical mismatch and Engram accounting

`MemoryBudget::new` stores `engram_used=0`, and `kv_limit()` subtracts only weight terms plus `engram_used` (`CP/src/prefix.rs:84-94,168-173`). `main.rs` builds the budget and quota from node/backbone/drafter only (`CP/src/main.rs:397-408`); no production code calls `Scheduler::reserve_engram_hot_cache` (`CP/src/scheduler.rs:1111-1116`; only tests/API). The gateway Engram env is passed only to the rank-0 runtime fabric config (`CP/src/main.rs:265,313`; `CP/src/ffi.rs:5397-5413`; runtime rank 0 `RT/runtime/src/engine.cpp:1028-1029`), while ranks 1/2 use their own worker env (`worker_config.hpp:62,120`; gateway engine is rank 0: `CP/src/ffi.rs:56,111,5345-5348`).

- Actual gateway logical `kv_limit = 134,217,728,000 - 99,000,000,000 - 6,500,000,000 = 28,717,728,000 B` (26.745468 GiB).
- Default user quota = `kv_limit / 4 = 7,179,432,000 B` (6.686367 GiB).
- If the gateway reserved its Engram bytes, logical `kv_limit = 20,664,664,320 B` (19.245468 GiB), quota `5,166,166,080 B` (4.811367 GiB). Still 4.8× the physical usable pool; default user quota is still larger than the entire physical pool.
- Physical per-rank pool: `min(37,701, 4 GiB/113,920) = 37,701` usable pages = `4,294,897,920 B` (`RT/runtime/src/workspace.cpp:141`; `halomesh_engine.h:24-25`). `HIP_GRAPHS=1` allocates one guard page: `(37,701+1)*113,920 = 4,295,011,840 B`, 44,544 B above the env 4 GiB; the 2 MiB GTT BO alignment projection is 4098 MiB (`workspace.cpp:145`; `engine.cpp:842`). The guard page is not in `kv_free_pages`/`kv_page_refcount` (`prefix.cpp:42-48`), so usable pages remain 37,701.
- Software checkpoint charge for a full 409,600-token prompt is `CHECKPOINT_BYTES 2,729,902 + 3200*113,920 = 367,273,902 B` (`CP/src/prefix.rs:32-43,778-790`). Default quota retains `floor(7,179,432,000/367,273,902) = 19` such checkpoints (14 if Engram were reserved); 8 fit with `2,938,191,216 B`. `publish_checkpoint` silently stops after quota/budget failures (`CP/src/http.rs:554-588`), so software quota is soft, not execution admission.
- Active admission leases charge only `ACTIVE_SEQ_STATE_BYTES = 2,729,902 B/seq`: 8 = `21,839,216 B` (0.51% of the physical usable pool). `Scheduler::submit_async_with_prefix_hints` reserves this after `admit_sequences` (`CP/src/scheduler.rs:31,1333-1347`); no physical page reservation exists.

### 2.2 Dynamic limits at arm 1

- Worker active sequences: `HALOMESH_MAX_BATCH_SEQS=64`, clamped to `1..=256` (`CP/src/main.rs:111-121`; `CP/src/ffi.rs:116,3484-3502`). Scheduler sequence capacity `DEFAULT_MAX_SEQS=256` (`CP/src/scheduler.rs:38,1083-1090`). Runtime step/seq slots `HM_STEP_MAX_SLOTS=256` (`halomesh_engine.h:16`).
- Prefix slots 128 (`runtime_internal.hpp:483`); parked sessions default 128, TTL 300 s (`CP/src/session.rs:117-118`). Snapshot preload defaults 64 files/512 MiB only when `HALOMESH_PREFIX_SNAPSHOT_DIR` is set (`runtime_internal.hpp:1338-1339`; `snapshot.cpp:533-586,688-702`); unset here, so 0 preload and 0 host buffer.
- Context 1,048,576 tokens (`CP/src/main.rs:242-252`; `http.rs:56,1098-1105`); HTTP default `max_tokens=32,768`, limit 384,000 (`http.rs:71-72`). Scenario uses explicit 8,192; the 32,768 default is tested as sensitivity.
- Page table 8,192 pages/seq (`runtime_internal.hpp:136`); staged rows 8,192 (`halomesh_engine.h:20`); mixed prefill hard bounds 16..512, actual configured 128..512 (`CP/src/ffi.rs:78-84`; `main.rs:137-163`); solo chunk 8,192 (`main.rs:175-187`); step budget 250 ms (`main.rs:124-135`).
- Spec verification: `kSpecBatchRows=576`, `kSpecMaxDrafts=512`, `kSpecMaxRows=513`, `kMaxDraftBlock=8`, `kDspine2HybridMaxRows=16`, probe every 4 steps (`runtime_internal.hpp:86,102,110,123-129`); DSpine2 drafter limit 8 (`engine.cpp:1088`); 16 DSpine2 draft slots (`runtime_internal.hpp:85` in struct area); 8 RDMA ring slots (`transport/include/halomesh_transport.h:66`; `rdma_fabric.cpp:2910-2911` has no env override).
- HTTP body cap 16 MiB (`http.rs:69`) and max prompt 1,048,576 (`http.rs:73`); no conflict with a 409,600-token prompt unless the JSON body exceeds 16 MiB.

### 2.3 Admission result and first hard dependency

All source admission gates pass for 8 independent 409,600-token histories with `max_tokens=8,192`: `first_hard_gate` returns no hard failure. Specifically:

- Context and page table: `409,600+8,192=417,792 <= 1,048,576`; exact pages/stream `ceil((409,600+8,192-1)/128) = 3,264 <= 8,192` (`spec.cpp:202-216`; `forward.cpp:3230-3232`). The source page bound follows from prefill emitting token 0 and decode advancing `processed` only by accepted/emitted rows: `processed_peak = prompt + max_tokens - 1`; transient verification rows obey `processed + V <= prompt + max_tokens - 1` (`spec.cpp:205-216`; `forward.cpp:2667-2689,3175-3229`; `runtime_internal.hpp:1700-1715`). The old +9 rollback constant is not source-derived; D46 parameterizes `rollback_tokens` with default 0 and tests that verify rows add no pages.
- Physical KV: 8 streams need `26,112` pages = `2,974,679,040 B`; usable `37,701` pages, margin `11,589` pages = `1,320,218,880 B`. **The physical pool is not the gate at 8.**
- Logical active leases/bookkeeping: 8×2,729,902 = 21,839,216 B pass; 8 software checkpoints 2,938,191,216 B retain (soft) in both actual and Engram-reserved quota.
- Worker/scheduler/slot limits: 8 <= 64 batch seqs, 256 scheduler seqs, 256 step slots, 128 prefix slots, 128 parked slots.

**First direct source capacity dependency on scale:** physical KV pages. With 8,192 `max_tokens`, 11 streams (35,904 pages, 1,797 spare) fit; the 12th fails at its page 1,798 (`short_pages=1,467`). With omitted `max_tokens` default 32,768, each stream needs 3,456 pages (`ceil((409,600+32,768-1)/128)`); only 10 streams fit (34,560 pages, 3,141 spare), and the 11th fails at its page 3,142. Exhaustion is runtime-fatal (`ensure_pages` returns `E_CAPACITY` or `E_HIP` if `fabric_fatal`, `forward.cpp:531-543`; `acquire_page` returns `UINT32_MAX` when no free/reclaimable page, `prefix.cpp:665-698`). Gateway admission cannot see this because it reserves only the 2.73 MB lease. Host RAM headroom is **not** a source admission gate; see §4 projection.

Cold arrivals: zero common 128-token aligned prefix gives no deferral and all 8 are admitted (`ffi.rs:2521-2530,3454-3477,3484-3502`). A shared aligned prefix causes followers to defer (`should_defer_for_live_prefix` requires shared > active prefix and both inputs >=129 tokens). Live prefix cache lookup/engine checkpoint matching remains strict-shorter/full page chain (`prefix.cpp:700-716`; prompt target `floor((P-1)/128)*128`).

### 2.4 Actual `ADAPTIVE_MIXED_ALL=1` and window-tracking corrections

- With the flag on, mixed primary eligibility is `total >= 1,024` rather than only `>=409,600` (`CP/src/ffi.rs:4046-4078`; `CP/src/main.rs:296`). For 8×409,600, every unfinished prompt is eligible, so a cold primary exists throughout mixed steps until prefills finish.
- `run_mixed_batch` clears `cold` if the chosen prefill has `prefill_yoco` (`ffi.rs:4171`). `prefill_yoco` is only set by `run_prefill_batch` on a non-final YOCO chunk (`ffi.rs:4444-4453,4577-4579`); with 8 active prefills `can_yoco` only triggers on the final ≤8192 chunk, which is final and does not leave `prefill_yoco=true`. Thus the YOCO-tracking blind spot is not exercised by 8×409,600 in the 8-active mixed path; it still exists in general when a `prefill_yoco` stream is chosen.
- Mixed steps call `window.begin_step` and `window.record` only when `cold.is_some()` (`ffi.rs:4181,4402-4404`). With flag on and ≥1024-token prefills, mixed decode windows are tracked. Pure decode calls `record_if_active` with no `begin_step` (`ffi.rs:3900-3976`; `scheduler.rs:664-690`), so after transitioning from mixed to pure decode the window step id is stale and pure-decode steps are not tracked. With flag off, any mixed batch lacking a ≥409,600 prompt (e.g. mid-size prompts) also had `begin_step` skipped; actual flag closes that specific case.
- `run_mixed_batch` always stages/decodes with `wide=false` (`ffi.rs:4245`); `wide` (2–3 greedy pure decoders, suffix cap 31 for match 6–9) is only in `run_decode_batch` (`ffi.rs:3900-3904`). At S=8 `wide` is false regardless.

## 3. Projected per-rank allocations: source-exact vs estimate/reported

Projected rank ledger (`ACTUAL_ARM1`; bytes unless noted; `runtime_fixed_ledger` + corrected Engram layout). All items exclude native model weights and gateway Rust/Armor process allocations.

| Component | Rank 0 | Ranks 1/2 | Class/source |
|---|---:|---:|---|
| Workspace arena (DSpine2, pingpong dual) | 5,130,211,840 | 5,130,197,504 | source layout arithmetic, `RT/runtime/src/workspace.cpp:15-174`; pieces include 256-slot rings/page table/comp, prefix storage 401,604,608, `dfly_global_kv` 268,435,456 |
| Staging total (incl. Engram landing 71,303,168, 2×gather 20,971,520) | 94,284,288 | 94,284,288 | source formula `workspace.cpp:153-156`; host allocations in `engine.cpp:816-826` / `forward.cpp:231-240` |
| KV pool usable pages | 4,294,897,920 | 4,294,897,920 | exact `37,701*113,920`; `workspace.cpp:141-145` |
| KV guard page (allocated, not usable) | 113,920 | 113,920 | exact `HIP_GRAPHS=1`; `workspace.cpp:141-145`; `engine.cpp:842` |
| KV allocation total | 4,295,011,840 | 4,295,011,840 | exact source allocation (2 MiB BO projection 4098 MiB) |
| KV refcount/free vectors | 301,608 | 301,608 | exact `2*37,701*4`; `prefix.cpp:42-48` (guard excluded) |
| DSpine2 caches | 1,041,041,408 | 1,023,510,528 | exact source sizes (`dspine2.cpp:898-917`; rank share) |
| DSpine2 host stage + reserves | 9,371,648 | 9,371,648 | source exact layout: 3,080,192 + 6,291,456 (`dspine2.cpp:929-955`; `runtime_internal.hpp:96-100`) |
| RDMA fixed pools/aux | 2,684,657,664 | 2,684,657,664 | exact source: 4×8×80 MiB + 10×4096 + 64×4096 (`rdma_fabric.cpp:2989-3040`; `halomesh_transport.h:64-75`) |
| Expert descriptors + error | 3,024,916 | 3,024,916 | reported peak-176 loader-b ledger (3,024,912 + 4 B error), not re-derived |
| Dist-index host scratch | 13,967,360 | 13,967,360 | exact 2 Engines × 6,983,680 (`engine.cpp:679,692`; `dist_index.hpp:66-70`) |
| MrFfn table host storage (mode 1) | 33,280 | 33,280 | exact LP64 layout: 8×40 cells×104 B (`engine.cpp:1223-1228`; `multirun_ffn_graph.hpp:226-248,395-403,439-451`) |
| Decode/long-attn graph handle vectors | 245,760 | 245,760 | exact pointer storage 15,360×16 B (`engine.cpp:1221-1222`; `runtime_internal.hpp:1197,1225`); driver graph objects excluded |
| Snapshot host buffer | 0 | 0 | unset `PREFIX_SNAPSHOT_DIR` (`snapshot.cpp:688-702`) |
| Engram fixed extras (reader staging 524,288 + token map 517,120 + prefetch IDs 2,097,152) | 3,138,560 | 3,138,560 | source exact constants (`engine.cpp:965-980,1031`; `engram_io.cpp:833-881`; `runtime_internal.hpp:1072`) |
| **Fixed subtotal (excludes Engram cache, weights)** | **13,275,290,172** | **13,257,744,956** | exact arithmetic + one reported item |
| Engram cache anon bytes | 7,482,177,280 | 7,482,177,280 | source-layout estimate (below); same tier1 capacity on all ranks |
| **Projected subtotal incl Engram estimate (excl weights)** | **20,757,467,452** | **20,739,922,236** | mixed; not a fresh RSS sample |

Notes:
- **Engram policy at actual hot bytes:** with 7.5 GiB and 8 GiB, budget after 256 MiB reserve is below the smallest contiguous Layer-1 family (~32,000,210+ rows ×272 B ≈8.704 GB), so `engram_policy` pins **0 Tier-0 rows on every rank** and caps Tier-1 at 10,000,000 rows/layer (`engine.cpp:984-1006`; `runtime_internal.hpp:243-244`; `hm_engram_cache_create` cap `engram_io.cpp:1205`). All ranks therefore get `capacity=10,000,000`, `ghost=2,500,000`, `map` 33,554,432 entries, `ghost_map` 8,388,608 entries. Corrected LP64 struct layout: `CacheSlot=296 B` (290 rounded to 8), `GhostEntry=24 B` (20 rounded to 8; D40 used 20), `TableEntry=16 B`; OpenMap rounds `2*capacity+8` up to power of two (D40 used raw min). Per layer: `2,960,000,000 + 40,000,000 + 536,870,912 + 60,000,000 + 10,000,000 + 134,217,728 = 3,741,088,640 B`; two layers = `7,482,177,280 B` = 6.968321 GiB (`engram_io.cpp:409-510,1196-1250`; `halomesh_transport.h:572,661-677`). This is an estimate for vector capacities/allocator rounding, not measured RSS.
- **Calibration check:** the same corrected layout at D40's old 8.5/9/9 GiB budgets gives 8.240743 / 8.699046 / 8.699061 GiB, within 0.00005 GiB of reported peak-176 anon 8.2407/8.6990/8.6991; D40's old raw-min layout undercounted the actual 10M-row case by 562,176,768 B (0.524 GiB).
- Budget headroom left inside the config hot allowances: rank0 `8,053,063,680 - 7,482,177,280 = 570,886,400 B`; ranks1/2 `1,107,757,312 B`. `DSPINE2_MIN_CUM_PROB` default 0.30 can make actual drafts shorter than caps (`dspine2.cpp:441-465,1799-1806`); no allocation change.
- `DSPINE2_BATCH_SAVE=1` does not add persistent heap in this model; `DIST_INDEX=1` and `MULTIRUN_FFN_GRAPHS=1` additions are in the ledger above. D40's `kv_refcount` 8 B guard-vector overcount is corrected.

## 4. Headroom projection (explicitly unmeasured/stale anchor)

`lab/peak-review-120/REPORT.md` anchor is Native-B postlow base `4.788281 GiB` at 1024 MiB pool, Engram 8.5/9/9 GiB, `HIP_GRAPHS=0`, snapshot unset (`lab/peak-review-120/REPORT.md:145-147`; also D40 model constant). Adjusting that stale anchor to arm 1:

| Term | Value (GiB) | Basis |
|---|---:|---|
| Stale anchor postlow base | +4.788281 | reported/derived anchor, not remeasured |
| KV pool 2 MiB BO delta 1024→4098 MiB | -3.001953 | 3074/1024; raw allocation delta -3.000084 |
| Engram rank0 8.5→7.5 GiB | +1.272422 | corrected source-layout estimate 8.240743→6.968321 GiB freed |
| New fixed host additions vs anchor (dist 13,967,360 + mrFfn 33,280 + graph handles 245,760 B) | -0.013268 | exact source sizes |
| 8-stream dynamic host delta | -0.137982 | seq states 7,340,544; prefix checkpoints 1,150,944; triple token vector 39,321,600; one-user SuffixSpeculator 21,495,808 (estimate); 8 software checkpoints 78,848,000 (estimate); snapshot 0 |
| **Projected rank-0 remaining** | **2.907500** (raw allocation variant 2.909369) | **projection only** |
| 3 GiB floor margin | **-0.092500 GiB** | unmeasured projection |

Do **not** call this measured headroom or a source admission gate. Residual uncertainty dominates the 0.0925 GiB margin:
- Peak-review-120 itself reports a `+1.990 GiB` extra rank-0-only settled residual and a `1.231 GiB` rank-0 activity drop (`lab/peak-review-120/REPORT.md:1-31,120-130`); anchor conditions differ (pool, Engram, graphs, no snapshot, quota retained 0 vs actual 8 checkpoints).
- Actual user/scope count is not specified: 8 distinct speculator scopes would lower the projection by ~0.140 GiB vs 1 user. Greedy vs sampled seq state differs by ~0.00073 GiB.
- SuffixSpeculator 21,495,808 B/user and software-cache 9,856,000 B/checkpoint are source-scaled estimates, not fresh heap traces; Engram 7,482,177,280 B is a layout estimate; graph exec/IBV/QP/allocator overheads and Armor/vision/audio configs are not in the ledger. Graph and RDMA driver allocations could move the projection materially; actual host/DRM sample was not taken.
- If actual suffix caps are source defaults 128 (not 512), memory is unchanged; S=1 CP/internal long caps become 128, S=2/4 internal long caps fall to 128 (S=8 internal stays 71), while S≥2 CP caps (32/8) are unchanged.

## 5. Effective K for S=1,2,4,8 and changed adaptive states

Source mechanics:
- CP seed caps per batch (`CP/src/ffi.rs:2271-2280,3404-3452`): active decodes ≥2 template match cap 32; suffix match ≤5→0, 6–9→31 if wide (only 2–3 greedy pure decode, `ffi.rs:3900-3904`) else 8, ≥10→32; active 1 uses CP `max_spec` and speculation graded continuation cap (12/48/256/512: `speculation.rs:165-172`). CP seeds are `hm_engine_seed_drafts` bounded to 512 (`engine.cpp:2742-2757`) and `apply_external_seed(e,s,e.suffix_limit)` bounds by runtime `HALOMESH_SUFFIX_MAX_K` (`spec.cpp:1078-1090`; `engine.cpp:1091`).
- Runtime internal ngram suffix fallback is separate when CP seed absent: `ngram_draft` best match <6→cap24, 6–9→48, ≥10→512; adopts if returned count ≥6 or ≥4 with `ema_accept<count` (`spec.cpp:976-998,1159-1177`). It is not subject to CP's 32/8 concurrent cap. D40's S=8 table omitted this path.
- `SeqState::draft_cap` (`runtime_internal.hpp:653-674`): `!adaptive || active<=1` →512; suffix hit backed off→1 on probe due (`backoff_steps%4==3`) else0, else 512 if `active<=max_active` else16; learned active>max_active→0, limit=min(8,multi_k), backed off→probe 1/0, EMA <1.75→1, ≤2.3→2, else min(limit,max(2,int(2*EMA))). `backed_off = reject_streak>=3 || (reject_streak && ema<1.25)` (`runtime_internal.hpp:626-651`).
- Verification recount: `batch_draft_counts` counts decode slots only; if `n_slots<2` it skips (`engine.cpp:1594-1596`); active = count of decode slots; count=min(available_drafts,draft_cap); `spec_verify_plan` bounds rows by 513/context/remaining output; then `allocate_drafts` shares `576 - prefill_rows - decodes` with weights `suffix? k : ema_accept` (if adaptive) or 1 (`engine.cpp:1599-1630`; `spec.cpp:1078-1131`; `runtime_internal.hpp:711-718`). Proposal uses `576 - max(active,requests)` (`spec.cpp:1185-1200`).
- Learned proposals with suffix enabled are deferred DSpine2 offers; `resolve_drafts` runs the draft model and can extend learned pending drafts via `dspine2_hybrid_suffix_extend` within a shared **16-row** cap across learned groups (`engine.cpp:1784`; `spec.cpp:1228-1485`; `dspine2.cpp:469-536,1884-1912`). It does not extend CP/internal suffix hits. Confidence stopping can reduce actual drafts below caps.

### 5.1 Pure decode (actual adaptive=1, max_active=8, multi_k=3, dspine2_k=8, suffix limit 512 assumed; enough context/output/history continuation; all S sessions same class)

| Prediction class | S=1 | S=2 | S=4 | S=8 |
|---|---:|---:|---:|---:|
| Learned, EMA≥2.3 (default 3.0) | 8 | 3 | 3 | 3 |
| Learned, EMA 1.75..2.3 | 8 | 2 | 2 | 2 |
| Learned, EMA <1.75 | 8 | 1 | 1 | 1 |
| Learned backed off (not probe / probe due) | 8 (active=1 ignores) | 0 / 1 | 0 / 1 | 0 / 1 |
| CP external suffix, long match (S1 ≥16; S≥2 ≥10) | 512 | 32 | 32 | 32 |
| CP external suffix, S1 match 10–15 | 256 | — | — | — |
| CP external suffix, match 6–9 | 48 | 31 wide* / 8 nonwide | 8 | 8 |
| CP external suffix, match 4–5 | 12 | 0 | 0 | 0 |
| Runtime internal suffix, best match ≥10 | 512 | 287 | 143 | 71 |
| Runtime internal suffix, best match 6–9 | 48 | 48 | 48 | 48 |
| Runtime internal suffix, best match 4–5 | 24 | 24 | 24 | 24 |

`*` wide 31 only for S=2/3 pure decode and all greedy; mixed or S≥4 uses 8. At S=2/4/8, runtime internal ≥10 hits the 576-row allocator (budgets 574/572/568): values 287/143/71 are per-session when all S request the same weight; a single internal-suffix stream in a mixed-class batch can take more. S=1 pure bypasses `batch_draft_counts` budget but stays ≤513 rows; S=1 ignores adaptive/max_active/multi_k/backoff/EMA caps (learned still bounded by `DSPINE2_K=8`; suffix by CP/runtime limits). With source-default suffix caps 128/128: S=1 CP and internal long become 128; S=2 CP stays32, internal128; S=4 CP32, internal128; S=8 CP32, internal71.

D40's old S=8 statement (suffix truncated to 16, learned 0) is only the `SPEC_MAX_ACTIVE=3` regime. Actual max_active=8 keeps CP suffix 32 (match≥10; 8 for 6–9) and learned 3; max_active=3 gives suffix 16 and learned 0 at S=4/8, while S=2 stays ≤3 and S=1 ignores the cutoff.

### 5.2 Mixed prefill+decode steps (one prefill chunk C, S decoders)

Budget `B = 576 - C - S`; if `C + S >= 576` or no draft requested, verification is disabled and all decode K=0 (still not an admission failure). At S=8, `C=512` leaves B=56 drafts across all decoders; all-suffix internal/CP demand and learned adaptive-off demand exceed 56 and are shared by `allocate_drafts(kSpecBatchRows - prefill - decodes)` (`engine.cpp:1627-1630`).

Actual S=8 across mixed chunk range (all S sessions same class; nonwide):

| C | B | CP suffix long | Internal suffix ≥10 | Learned adaptive on (K3) | Learned adaptive off (base K8) |
|---:|---:|---:|---:|---:|---:|
| 128 | 440 | 32 | 55 | 3 | 8 |
| 256 | 312 | 32 | 39 | 3 | 8 |
| 384 | 184 | 23 | 23 | 3 | 8 |
| 512 | 56 | 7 | 7 | 3 | 7 |

Other S at C=512 (worst mixed prefill): S=1 B=63: CP/internal long 63, CP match6–9 48, learned 8; S=2 B=62: CP32/internal long 31, CP8 8, learned3=3, learned8-off=8; S=4 B=60: CP32/internal long 15, CP8 8, learned3=3, learned8-off=8. S=8 CP match6–9 (limit8) also becomes 7 at C=512; internal match6–9 (48) becomes 31/15/7 at S=2/4/8. Mixed weight sharing between classes uses suffix weight=limit and learned weight=EMA (or 1 when adaptive off); all results can be reproduced by `effective_draft_caps`.

### 5.3 Changed adaptive states and DSpine2 hybrid extension

| State | Learned S=1/2/4/8 | CP suffix S=1/2/4/8 (long) | Internal suffix S=1/2/4/8 (long) |
|---|---|---|---|
| Actual adaptive=1, max_active=8, multi=3 | 8 / 3 / 3 / 3 | 512 / 32 / 32 / 32 | 512 / 287 / 143 / 71 |
| `BATCH_SPEC_ADAPTIVE=0` (same suffix caps) | 8 / 8 / 8 / 8 | 512 / 32 / 32 / 32 | 512 / 287 / 143 / 71 |
| adaptive=1, max_active=3 | 8 / 3 / 0 / 0 | 512 / 32 / 16 / 16 | 512 / 287 / 16 / 16 |
| adaptive=1, multi_k=0 | 8 / 0 / 0 / 0 | unchanged | unchanged |
| adaptive=0 mixed C=512 at S=8 | 7 | 7 (all demand >56) | 7 |

Backoff/EMA only apply when `adaptive=1` and active>1: backed-off suffix hits return 1/0 on probe-due/other steps even above `max_active`; backed-off learned streams return 0 above `max_active`, else 1/0 on probe-due/other steps. At S=1 caps ignore backoff; adaptive off ignores backoff and max_active/multi_k/EMA. Hybrid suffix extension (needs runtime suffix limit >0, only learned deferred offers; shared 16 rows): S1 learned K8 has 7 drafts room → max 15 drafts (16 rows); S2 adaptive K3 each has initial 8 rows/8 room → order-dependent upper bound [11,3] (total rows16); S4 K3 each initial rows16 → room0; S8 K1 each initial rows16 → room0; S8 K3 initial rows32 → room0; adaptive off S2 K8 each rows18 → room0. Backed-off adaptive streams get no hybrid extension. These are upper caps, not observed K; DSpine2 confidence stopping and ngram match availability can reduce actual pending drafts.

## 6. Residual uncertainty and limits of this study

- No device/host measurement: all allocation totals except the one reported peak-176 descriptor item are source-arithmetic/layout estimates; graph driver memory, IBV/QP metadata, malloc/vector capacity overhead, and actual model-weight residency are not measured. `HEADROOM` is a projection from a stale anchor, not a pass/fail hardware measurement.
- Arm-1 suffix caps, user scope count, `max_tokens` per request, `HALOMESH_DSPINE2_K`, pingpong, prefix boundaries/system-tool cuts, Armor/vision/audio settings, and parked sessions were not enumerated. Model shows sensitivity where relevant; system-tool boundaries could add engine checkpoint cuts (up to `kPrefixTargets=8` per stream, pages shared, extra host tail ≈143,868 B each).
- Runtime internal suffix path, DSpine2 confidence stop, per-session EMA/backoff state, and mixed-class allocator weights make K path-dependent; table values are caps/examples, not measured per-step grants or accepted tokens.
- Python model executed only; Rust/C++ were not compiled (no cargo/hipcc), and ABI header/map composition was not independently rechecked here beyond applying the v3d control-plane patch and reading the v7b runtime tree.
- Source line numbers refer to the composed v3d control-plane and v7b runtime; do not treat this report as an independent hardware review or approval.
