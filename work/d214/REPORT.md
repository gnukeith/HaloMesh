# D214 | C | 2026-12-30 | CPU core 3

[Local workflow details omitted.]

**Deliverables.** `PLAN.md`, `d214_lifecycle.cpp`, compiled `d214_lifecycle`, `results.txt`, this report.
- Source `d214_lifecycle.cpp` sha256 `805c0f421bfc927c4b874e77a41af91aff0fe15b564cd3536b2f4b882ca982b0`
- Binary `d214_lifecycle` sha256 `d9d30b1d4442a7baac10a11480b0a76e88c4b158d40c326aedfa4519b77d4abe`
- Output `results.txt` sha256 `c9c6492b0ab897538c3a41ecc98be1b5b6979997e53449ccaa15ede3f3287345`
- `PLAN.md` sha256 `676609204cc7c3326db816e44aff1932c5ebb38fba224838d6e869c0844c4f71`
- `RESULT checks=2523 fails=0 PASS`; deterministic rerun (`cmp` identical); run wall 0.05 s, max RSS 66,032 KiB, 1 core, TMPDIR=work/d214, `ulimit -c 0 -f 16384`.

**Repro command** (from `work/d214`, host only):
```sh
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3 taskset -c 3 \
  g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off \
  d214_lifecycle.cpp -o d214_lifecycle
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/3 taskset -c 3 ./d214_lifecycle > results.txt
```

## 1. What was modeled

One immutable expanded BF16 shadow of **source-2** (ratio-2) packed latent rows, keyed by `(physical page, row in 0..63)` exactly as `hm::locate`/`gather_latent` address it. Complete ratio-2 group `g` (positions `2g, 2g+1`) is appended once at layer 2 after `hm_kv_pack_pages`, then read by attention layers 2..7. D213's append bank was **not** implemented.

Exact host fixtures mirror V/C19 arithmetic bit-for-bit: `hm::fp4`, `hm::fp8`, `hm::encode4`, `hm::encode8`, `hm::bf16` (round-to-nearest-even), `hm::pack_latent` (`cache.hip` compressed pack over 256 lanes / 32 E4M3 scales) and `runtime_ops.hip::unpack_latent_row` (288 packed bytes -> 512 BF16 + `kInvalidScale` marker). An independent scalar decoder (`independent_unpack`, FP4 table + `ldexp` scale + separate BF16 rounding) matched all 9 synthetic content rows bit-for-bit; all 9 expanded rows are pairwise distinct and distinct from zero/invalid rows. Invalid scale codes `{0,127,128,255}` produce `0x7fc0` for the affected 16-value block and `malformed=true`; zero packed bytes produce all `0x7fc0` + malformed.

Bounded state: 2 sequence slots, 3 physical pages (real 64 rows/page addressing), 8 active group indices (`G=8`) at three real anchors: `0`, `327416` (C19 fixture: group 163708 = page 2557 row 60; boundary 327424 = 327416+8 -> page 2558), `405504` (a156 page-aligned anchor). Prior prefix is an explicit seeded prefix/snapshot; older rows outside the active group window are not modeled as banked. BFS explores all allowed transitions per scenario with canonical state equality, depth cap, and state cap (all listed scenarios ended at depth cap; state cap never hit).

Transitions implemented: `create` (V `seq_lookup` slot reuse/epoch, partial page seed at unaligned anchors), `append1/2/4` (ensure_pages LIFO free stack + pack row + bank pending append + carry), `publish` (release/fence publication), `spec2_keep1` / `spec4_keep2` (`spec_valid_rows` + `SpecPages::rollback` + comp-state replay + bank invalidation), `cancel_reset` (`seq_reset`: release page refs, free slot, wipe per-slot state, bank memory untouched), `capture_prefix`/`fork_prefix` (`pin_prefix`/`share_prefix`, refcounts), `snapshot_restore` (V `snapshot.cpp` preload: acquire free page, DMA copied packed rows, side metadata survives), `retire_prefix` (`discard_prefix`/`snapshot_retire` refs), `scrub_row` (purge/out-of-band page zeroing without pack or bank update), `remap_scratch` (C19 `tmp_bf16`/`attn_idx_batch` overwrite; aliased-payload variant), `dist_step` (3-rank distributed index/group step in forward/reverse rank completion and abort/failure order patterns; published-before-fail and unpublished-fail; processed/carry rewind on abort).

Oracle: in every reached state, for both lanes, layers 2..7, every live sequence, every causal query group, authoritative rematerialization reads current `seq.page_table -> (phys,row) -> current packed bytes -> exact unpack_latent_row` (missing page = zero row/`idx=-1`; invalid scale = `kInvalidScale` error). Bank candidate views: same-lane pending (stream order), committed entry, and cross-lane torn view (pending metadata/tag + committed or zero payload). Stale = guard accepts a view whose result (exact 512-word BF16 bytes or status) differs from authoritative rematerialization.

Observer/guard atoms: `seq_id`, `slot`, `seq_epoch` (sequence/slot incarnation), `kv_gen` (`plan.kv_generation`; caller-supplied, runtime never compares it), `group+logical_page`, `complete/range`, `page_epoch` (page allocation incarnation), `write_seq` (packed row write sequence), `content_tag` (recorded packed-row content id == current row content id), `owned_storage` (payload not in layer scratch), `publish_current` (fresh visible committed/pending state with no invisible pending), `valid_commit` (live + committed step), `invalid_status` (recorded malformed status == current source status), `exact_bytes` (semantic compare).

## 2. Falsifiers (expected vs observed)

- **F1 (single-dimension guard suffices): REFUTED.** Every single-dimension guard accepts at least one distinguishable stale use; see §3. `exact_bytes` is the only single-attribute semantic guard that blocks all explored stale views, and it costs the rematerialize comparison.
- **F2 (minimal multi-atom set): CONFIRMED by exhaustive bounded hitting set over 28 unique witness clauses.** Minimum cheap guard size is **3**: `{content_tag, owned_storage, publish_current}`. All 3 minimal hitting sets (cheap atoms, excluding semantic exact compare):
  1. `content_tag + owned_storage + publish_current` (size 3)
  2. `seq_epoch + owned_storage + publish_current + invalid_status` (size 4)
  3. `page_epoch + owned_storage + publish_current + invalid_status` (size 4)
  Removing content compare from the atom vocabulary (`stored_metadata_only`) gives minimum size **4**, only those two sets (2)/(3). Any claimed set missing a needed atom fails a mutation trace in §4.
- **F3 (failing mutation per needed guard): CONFIRMED.** Full chosen set blocks all 28 clauses in every scenario; removing each atom produces a shortest accepted stale trace (table §4). `exact_bytes` alone blocks all 28 clauses.
- **F4 (append-bank reduction on real positions/statuses; memory price):** On identical cold real positions, layers 2..7, one source, append-bank does 204,800 distinct expansions once vs V 277,103,616 / 283,133,952 and C19 95,502,336 / 72,609,792 latent-row expansions across the three arms (§6); exact byte/event/memory accounting below. This is a **logical producer-work result**, not a speed claim. Memory price: 210,534,400 B persistent for one source at 409,600 tokens including 4 B/group map (a156 `single source bytes` matches exactly), or 2,470,772,736 B if statically shadowing the full 37,701-page pool.
- **F5 (model too weak): REFUTED.** Unguarded and naive-guarded stale uses were found in every explored scenario: lanes 3,099 states/depth 4; rollback 15,053/depth 5; lifecycle 8,213/depth 5; dist 1,705/depth 4; remap 961/depth 4; lifecycle 405504 486/depth 4; seeded snapshot 585/depth 3. No scenario hit the state cap.

## 3. Single-dimension guard challenge

Clean/global shortest stale uses (all scenarios; seeded snapshot scenario setup is stated in §4):

| Guard | Shortest trace | Depth | View / category | False atoms (cheap) | Expected vs observed |
|---|---|---|---:|---|---|
| `seq_only = {seq_id,slot}` | seeded: `[snapshot_restore(cap0,seq2)]`; clean: `[create(1); append2(slot0,lane0,c0)]` | 1 seeded / 2 clean | committed / wrong_payload (seeded); torn_pending / wrong_payload (clean) | `seq_epoch+page_epoch+content_tag`; `publish_current` | seeded diff word 1: exp `0xbfb0` obs `0xbf40`; clean diff word 0: exp `0x8000` obs `0x0000` |
| `seq_epoch_only` | `[create(1); append2(slot0,lane0,c0)]` | 2 | torn_pending / wrong_payload | `publish_current` | diff word 0 exp `0x8000` obs `0x0000` |
| `page_epoch_only` | same | 2 | torn_pending / wrong_payload | `publish_current` | same |
| `write_seq_only` | seeded `[snapshot_restore(cap0,seq2)]`; clean same torn | 1 / 2 | committed / wrong_payload | `seq_epoch+page_epoch+content_tag`; clean `publish_current` | seeded word 1 `0xbfb0` vs `0xbf40` (side write_seq survived DMA) |
| `kv_gen_only` (`plan.kv_generation`) | `[snapshot_restore(cap0,seq2)]` | 1 | committed / wrong_payload | `seq_epoch+page_epoch+content_tag` | same |
| `position_only = {group+logical_page, complete/range}` | `[snapshot_restore(cap0,seq2)]` | 1 | committed / wrong_payload | `seq_epoch+page_epoch+content_tag` | same |
| `content_tag_only` | `[create(1); append2(slot0,lane0,c0)]` | 2 | torn_pending / wrong_payload | `publish_current` | pending metadata/tag is the new row; old committed payload is zero row |
| `exact_bytes_only` | — | — | accepts_stale=0 | none (semantic cost = rematerialize compare) | blocks all clauses |
| unguarded / self-content only | `[snapshot_restore(cap0,seq2)]` | 1 | committed / wrong_payload | `seq_epoch+page_epoch+content_tag` | word 1 `0xbfb0` vs `0xbf40` |

Composite challenges also all fail within the bounded model:
`seq+epoch`, `seq+epoch+position`, `position+write_seq`, `page_epoch+content`, `write_seq+publish` each accept at least one witness (`results.txt` lines 135-139). For example `write_seq+publish` accepts the seeded snapshot witness because DMA preserves side `write_seq`; `page_epoch+content` accepts the two-lane torn witness because both match metadata while payload is unpublished.

**Important interpretation of `content_tag`:** it is only sound if the compared tag is derived from the **current packed row bytes** (288 B read/hash per lookup) or maintained atomically on every write path that changes packed bytes, including `hm_kv_pack_pages`, snapshot DMA copy, purge/scrub zeroing, and SplitKv/remap scratch boundaries. If a side tag is only updated by `hm_kv_pack_pages`, snapshot DMA/scrub can leave a stale side tag matching the stale bank entry and `content_tag` becomes unsound; use the stored-metadata set `{seq_epoch or page_epoch, owned_storage, publish_current, invalid_status}` (plus explicit invalidation hooks) instead, reading at minimum the 32 E4M3 scale bytes for `invalid_status`.

## 4. Minimal guard set: failing mutation per needed atom

Chosen minimal set `{content_tag, owned_storage, publish_current}` (full set blocks all 28 clauses; each removal accepts stale):
- Remove `content_tag` -> depth 1 `[snapshot_restore(cap0,seq2)]`, committed, wrong_payload, diff word 1 `0xbfb0`/`0xbf40`, false atoms `seq_epoch+page_epoch+content_tag` (also depth 3 `[create(1); append2(slot0,c0); scrub_row(slot0,gi0)]`, local_pending, missed_error, exp `0x7fc0` obs `0x8000`, false `content_tag+invalid_status`).
- Remove `owned_storage` -> depth 3 `[create(1); append2_alias(slot0,c0); remap_scratch(overwrite tmp_bf16/attn_idx_batch)]`, local_pending, wrong_payload, diff word 1 `0xbfb0`/`0x4010`, false atom `owned_storage` only.
- Remove `publish_current` -> depth 2 `[create(1); append2(slot0,lane0,c0)]`, torn_pending_meta_old_payload, wrong_payload, diff word 0 `0x8000`/`0x0000`, false atom `publish_current` only.

Stored-metadata-only minimal set `{seq_epoch, owned_storage, publish_current, invalid_status}` (or `page_epoch` in place of `seq_epoch`) also blocks all 28 clauses; mutations:
- Remove `seq_epoch`/`page_epoch` -> depth 1 `[snapshot_restore(cap0,seq2)]`, false atoms `seq_epoch+page_epoch+content_tag`.
- Remove `owned_storage` -> remap depth 3.
- Remove `publish_current` -> torn lanes depth 2.
- Remove `invalid_status` -> scrub depth 3 `[create(1); append2(slot0,c0); scrub_row(slot0,gi0)]`, missed_error, `content_tag+invalid_status`.

Seeded snapshot setup (not counted in its depth 1): at real boundary 327424, capture code-0 prefix; old tenant reuse `seq_id=2/slot 0` writes code-1 rows and cancels; snapshot preload reuses the freed LIFO page, copies captured packed bytes into rows 60..63, preserves old side `write_seq`; new seq `seq_id=2`, slot 0, epoch 3 reads old committed bank entry (old write_seq matches, old page_epoch/seq_epoch/content differ; `seq_id` matches `2` and slot matches `0`).

## 5. Lifecycle hazard coverage (witnesses from BFS + deterministic tests)

- **Append / carry:** only odd-ended pairs complete; incomplete odd carry is never appended (`test 1`, `odd_carry_641`: 320 complete groups, 1 carry, 0 carry expansions). One complete group append leaves pending until published; same-lane pending is stream-ordered, cross-lane pending is torn until publish (`test 2`).
- **Rollback:** `spec2_keep1` witness depth 4 `[create(1); spec2_keep1(slot0,lane0,c0,0); publish(lane0); append1(slot0,lane0,c1)]`, committed_behind_pending, wrong_payload, false `write_seq+content_tag+publish_current+valid_commit`; depth 2 torn `[create(1); spec4_keep2(...)]` false `publish_current`. Rollback test (`test 6`) verifies spec entry is marked live=0, processed rewinds to 1, next append completes group with new content; old rolled-back row must never be served. Rollback also releases newly allocated pages beyond kept page and restores comp carry/table (`SpecPages::rollback`, `window_restore_span`, `compression_step` replay). `valid_commit` is optional if fresh publish/content/version checks exist, but rollback invalidation alone is not sufficient.
- **Prefix fork / share:** shared prefix pages are read-only and their bank rows are valid for a forked sequence even with a different `seq_id` (`test 10`): content/page_epoch/write_seq/publish guards accept and produce matching bytes; `seq_id+slot` guard misses (safe rematerialize but loses cross-sequence reuse). Shared page refcounts increment (`pin_prefix`/`share_prefix`); new writes beyond boundary allocate new pages so physical-page keying avoids cross-tenant collisions (`test 11`); a logical-group-keyed bank would collide at the same local group and require seq/epoch/content guards. Fork after cancel and scrub adds witnesses with `seq_id+seq_epoch+publish_current` etc. (`results.txt` clause list).
- **Slot reuse / cancellation:** `seq_reset` releases page refs, frees slot, wipes per-slot rings/comp_state/page table (`seq_lookup`/`seq_reset`), but bank memory is untouched. Reuse with same `seq_id`/slot across snapshot restore gives depth-1 stale (seq_id/slot match; seq_epoch/page_epoch/content differ; write_seq matches). Cancellation of an in-flight/failed step leaves uncommitted entries; `dist_step` cancellation/failure witnesses use `publish_current+valid_commit` (see below).
- **Snapshot / restore:** `snapshot.cpp` preload allocates free pages and DMA-copies packed bytes without `hm_kv_pack_pages`; it sets refcount=1 and `cp.pages`, but does not update per-row bank write metadata. Modeled old entry vs new DMA row differs in content/page_epoch/seq_epoch while side `write_seq` matches; `write_seq_only` guard fails (`test 3`).
- **Remap / SplitKv scratch:** C19 `SplitKvRun` uses `tmp_bf16` as overflow expanded rows + signed map and `attn_idx_batch` for staged remapped indices; `tmp_bf16` is also the generic/index scratch and never survives a layer (`runtime_internal.hpp` 2335-2338, `forward.cpp` 1402-1404, `SplitKvRun::run` 2447-2490). Modeled aliased payload is poisoned by `remap_scratch`; only `owned_storage`/exact detect it (`test 5`, BFS depth 3, false atom `owned_storage` only). Staging-order test (`test 9`): for the real C19 fixture 10 chunks, correct order (all chunk remaps status-checked before first consumer) yields 0 consumers on any remap failure; interleaved mutation exposes 9 consumers before a last-chunk failure. Layout boundary `max_overflow=65280` rows (65,280*(512*2+4) <= 64 MiB), +1 unusable.
- **Two lanes in flight:** Lanes scenario models cross-lane pending/torn read; `cache_boundary` records lane A's cache event and lane B waits (`forward.cpp` 924-937; `PipeTurns` in `pipeline.hpp`; release/acquire precedent `k_signal_seq`/`k_wait_flag` 925-940). Removing/incomplete bank publication yields the depth-2 torn witness; including bank writes in the existing layer-2 pack kernel/event costs no additional fence; a separate stream requires publication release before consumer acquire.
- **Distributed success/failure orders:** modeled 3-rank steps with success/reverse order, published-before-fail and unpublished-abort patterns; failure witnesses: depth 3 `[create(1); append2(slot0,c0); dist_step(...pattern3)]` false `publish_current+valid_commit`, and `[create(1); dist_step(...pattern2); append2(slot0,c1)]` false `write_seq+content_tag+publish_current+valid_commit`. Real distributed path validates local pages for all rows, packs frames, validates all peer frames (`dist_index.hpp` 164-214, `forward.cpp` 814-826), and C19 disables split on distributed index-source layers (`forward.cpp` 1393-1397). C19 real fixture `p0=327416,count=640` is distributed-eligible at layer 2 (so layer 2 takes batch route), split-eligible at layers 3..7; `p0=405504,count=4096`, `p0=409600,count=1024`, `p0=327416,count=641` show the same gate.
- **Missing page / invalid scale / scrub:** missing page expected zero row + `idx=-1` with no error (`gather_latent`, `zero_kv_row`), no packed read, bank lookup must miss (unit `test 12`, status line); invalid scale markers decoded exactly for `{0,127,128,255}` (all `0x7fc0`, malformed, selected error, unselected safe). `scrub_row` zeroes a live packed row without side metadata change: expected `kInvalidScale` error, bank stale valid row gives `missed_error`, false `content_tag+invalid_status`; `write_seq` still matches.

## 6. Append vs rematerialize on identical real positions and statuses

**Cross-check control:** `cold_arm` reproduces a156's published V and C18 per-layer `dense_rows`/`pick_slots` for layers 2..7 on all three arms (4096 pingpong, 8192 pingpong, 4096 serial) exactly (`a156 cross-check ... OK`, compiled-in expected arrays from `results.txt`). Note V reuse tag (`UnpackedRows::update`, `workspace.cpp` 8-13; `forward.cpp` 1107-1116, cleared per step at 2100-2101) makes layers 3..7 skip shared dense latent rows but **not** per-batch pick-slot expansion; C19 `SplitKvRun` has no reuse across layers and its layer-2 distributed gate forces batch on layer 2 for large prefills, while layers 3..7 use split.

**Cold solo arms, layers 2..7, 409,600 real positions** (`results.txt`):
| Arm | V latent rows | C19 latent rows | V bytes (288 R + 1024 W) | C19 remaps | Append rows | Append bytes (read/write) | Publish batches / existing dual boundaries |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4096 pingpong | 277,103,616 | 95,502,336 | 79,805,841,408 R / 283,754,102,784 W | 6,720 | 204,800 | 58,982,400 R / 209,715,200 W | 200 / 1,200 |
| 8192 pingpong | 283,133,952 | 72,609,792 | 81,542,578,176 R / 289,929,166,848 W | 7,040 | 204,800 | 58,982,400 R / 209,715,200 W | 100 / 600 |
| 4096 serial | 283,133,952 | 72,609,792 | 81,542,578,176 R / 289,929,166,848 W | 7,040 | 204,800 | 58,982,400 R / 209,715,200 W | 100 / 0 |

Append-bank producer accounting: 204,800 distinct complete groups once (204,800*288 R = 58,982,400 B packed read; *1024 W = 209,715,200 B expanded write; assumed 32 B/group metadata = 6,553,600 B). Attention latent key reads are unchanged by either design: 1,286,879,576,064 B over six layers on the 409,600 cold sequence (sum over positions of `min((pos+1)/2,512)` * 1024 B * 6); bank saves producer expansion/scratch writes and dedup, not attention key reads. V/C19 window rows are not counted here (separate 528 B window format).

**Real C19 fixture/anchors** (`results.txt`):
| Fixture p0/cnt | win_span / n_run / layout (dense,overflow,split,slots) | batch_rows / chunks | layer2 dist / split / layers3-7 split | V latent rows | C19 latent rows / remaps | Append rows / bytes | attention latent reads/layer |
|---|---:|---:|---|---:|---:|---:|---:|
| 327416/640 | 767 / 164028 / (163233,795,164000,164795) | 329,590 / 10 | yes / no / yes | 1,966,080 | 1,147,820 / 50 | 320 / 92,160 R, 327,680 W | 335,544,320 B |
| 405504/4096 | 4223 / 204800 / (159777,45023,164000,209023) | 2,109,376 / 64 | yes / no / yes | 12,582,912 | 3,121,152 / 320 | 2,048 / 589,824 R, 2,097,152 W | 2,147,483,648 B |
| 409600/1024 | 1151 / 205312 / (162849,42463,164000,206463) | 527,344 / 16 | yes / no / yes | 3,145,728 | 1,550,848 / 80 | 512 / 147,456 R, 524,288 W | 536,870,912 B |
| 327416/641 | 768 / 164028 / (163232,796,164000,164796) | 330,230 / 11 | yes / no / yes | 1,969,152 | 1,148,332 / 55 | 320 / 92,160 R, 327,680 W | 336,068,608 B |

`327416/640` agrees with C19 `test_split_kv.cpp`: win_span 767, dense 163233, overflow 795, split = kSoloKvWidth 164000, slots 164795, chunks 10; `split_rows*2 = 329,590 <= batch_rows`; layer 2 cannot split because distributed index eligibility holds for `is_prefill`, rows 640>=4, n_groups 164,028>=32,768, world_size 3, rank 0; layers 3..7 split.

**Status costs** (identical model positions, `results.txt` status lines):
- Cold complete 409,600: 204,800 complete groups, 0 carry/invalid/missing/rollback/cancel/dist-fail/fork; append 204,800 expansions vs V 277.1M..283.1M / C19 72.6M..95.5M.
- Odd carry (`327416/641`): 320 groups + 1 carry; carry never appended/expanded; append 320 vs V 1,969,152 / C19 1,148,332.
- Invalid scale row: 1 row, 288 B read + 1024 B write (both append and remat must expand once to know/output marker), selected -> error (`kInvalidScale`), unselected -> no consumer; bank stores 1024 B + marker and must reject if guard lacks `content_tag`/`invalid_status` or version/epoch. 4 invalid code probes pass exact fixture.
- Missing page: 1 row, 0 packed read, 1024 B zero row written, `idx=-1`, no error; bank lookup must miss; stale bank row 1024 B would be a distinguishable `missing_mismatch`.
- Rollback `spec2_keep1`: spec expands/appends 1 group (288 R + 1024 W) then invalidates; recompute expands/appends 1 group (288 R + 1024 W); 1 live group, 1 wasted expansion (1312 B); must not serve stale spec row.
- Cancelled/dist-failed step: 1 group attempted (288 R + 1024 W), committed 0, uncommitted bank 1, retry 1 group; wasted 1312 B.
- Prefix fork bounded (4 shared prefix groups, 2 sequences): append 4 groups once (1,152 R + 4,096 W) and fork re-expands 0; both sequences read shared rows (1024 B each); illustrative per-seq/per-layer remat without dedup = 62,976 B (bounded fixture only).
- Scrub live row: 0 packed read/expanded write, expected invalid-scale error, stale bank row 1024 B; `content_tag|invalid_status` guard needed.
- Snapshot DMA live page: 1 row copied via DMA (288 B packed copied), no expansion write by snapshot path; stale bank row 1024 B; side `write_seq` preserved; `seq_epoch|page_epoch|content_tag` guard needed.
- Publish/fence: one append batch publish per layer-2 run (cold 4096 dual 200, 8192 dual 100, 4096 serial 100); existing dual cache boundaries for layers 2..7 = 1200 / 600 / 0 lane-boundaries. Minimum extra fence events = 0 if bank payload write is folded into current `hm_kv_pack_pages` / layer-2 stream before `cache_boundary` and existing `PipeTurns` boundary; a separate stream needs release publish per append batch + acquire/event wait per lane boundary. Release before publication and acquire/guard before use are mandatory model ordering (failing mutation = omit publish/fence -> torn/old payload accepted without `publish_current`).

**Memory price** (bytes per rank; no headroom assumed):
| Item | Bytes | Basis |
|---|---:|---|
| Expanded bank logical, 409,600 positions, one source | 209,715,200 | 204,800 groups * 1024 B |
| + 4 B/group map (a156 `single source`) | 210,534,400 | matches a156 exactly |
| + assumed 32 B/group guard metadata | 6,553,600 | layout-dependent (8-32 B => 1.6-6.55 MB) |
| Page-indexed shadow (live 3,200 pages) | 209,715,200 | 3,200 * 64 rows * 1024 B |
| Page-indexed shadow full 37,701-page pool | 2,470,772,736 | 37,701 * 64 * 1024 B |
| V existing `attn_kv` budget / solo lane | 335,872,000 / 167,936,000 | `kAttnBatchWidth` 328,000 * 512 * 2; `kSoloKvWidth` 164,000 * 1024 |
| C19 generic `tmp_bf16` per lane | 67,108,864 | `kTmpBf16Bytes = 64 MiB` |
| Three sources incl map (a156 extension bound) | 631,603,200 | 3 * 210,534,400 |
| Eight sequences three sources | 5,052,825,600 | a156 bound |

No speedup claim: attention reads remain ~1.287e12 B over layers 2..7 cold; bank trades persistent memory (200 MiB per full-length source, or up to 2.30 GiB static page shadow) for eliminating repeated producer unpack/scratch writes and pick-slot duplication. Actual cost depends on cache residency, write coalescing, and whether bank replaces part of existing `attn_kv` (not assumed). **Unknowns:** hardware bandwidth/TTFT/prefill/decode/queue timings, actual GPU kernel cost of guard/tag checks, cache behavior, and publish latency; these require paired reviewed trials.

## 7. Source anchors (read from pinned inputs)

V (`reference-v8/kernels`):
- Page allocation/refcounts/pages: `runtime/src/forward.cpp:596-609` (`ensure_pages`); `runtime/src/prefix.cpp:42-55` (`init_pages`,`release_page`), `:688-695` (`acquire_page`), `:747-765` (`pin_prefix`,`share_prefix`), `:767-790` (`restore_prefix`); `include/halomesh_kernels.h:245-248` (`HM_KV_PAGE_BYTES=113920`, 320 rows, `HM_LATENT_BYTES=288`, `HM_KEY_BYTES=68`, `HM_PAGE_KEY_OFFSET=92160`); `hip/pages.hpp:77-92` (`ratio`,`complete`,`locate`).
- Compressor / pack / latent expansion: `runtime/src/forward.cpp:1192-1274` (ratio-2 compression, carries, `ensure_pages`, `hm_kv_pack_pages`); `runtime/src/runtime_ops.hip:1036-1048` (`unpack_latent_row`), `:1054-1076` (`gather_latent`, deferred invalid marker); `hip/cache.hip:11-67` (`group`,`pack_pages`), `:99-106` (`hm_kv_pack_pages`); `hip/formats.hpp:68,84,191,226,232` (`bf16`,`fp4`,`fp8`,`encode8`,`encode4`).
- Reuse tag / attention build: `runtime/src/runtime_internal.hpp:197-233` (`UnpackedRows`, `long_attention_rows`, `LongKvBatch`), `:2298-2326` (`kInvalidScale`, `valid_latent_scale`, `shared_kv_index`); `runtime/src/workspace.cpp:8-13` (`UnpackedRows::update`); `runtime/src/forward.cpp:1105-1116` (stable/reuse tag), `:1323-1414` (shared vs selected vs batch routes), `:2100-2101` (tag cleared per step); `runtime/src/runtime_ops.hip:915-924` (`k_shared_kv_indices`), `:1396-1442` (`k_attn_kv_build`), `:1488-1531` (`k_attn_kv_build_batch`), `:5328-5335` / `:5424-5431` (host wrappers).
- Rollback / capture / revert: `runtime/src/runtime_internal.hpp:1671-1676` (`spec_valid_rows`), `:1710-1728` (`SpecPages::rollback`); `runtime/src/forward.cpp:2846-2849` (spec snapshots), `:3240-3264` (rollback window/comp/page table); `runtime/src/engine.cpp:867-935` (`seq_lookup` slot init/reuse), `:936-948` (`seq_reset`).
- Snapshot/scrub: `runtime/src/snapshot.cpp:554-584` (`preload`: free page allocation, DMA copy, refcount=1), `:745-755` (`snapshot_retire` generation); `runtime/src/prefix.cpp:298-322` (`purge_prefixes` `scrub_runs`/`zero_dev`); `runtime/src/engine.cpp:1508-1511,1608,1735` (`kv_generation` serialize/parse/copy); `include/halomesh_engine.h:69,87` (`kv_generation` field, unused by runtime compute).
- Two lanes/fence/distributed: `runtime/src/forward.cpp:924-937` (`cache_boundary`), `:859-879` (`index_queries` distribution predicate), `:814-826` (`pack_frame`,`validate_chunk_frames`); `runtime/src/pipeline.hpp:57-102` (`PipeTurns`); `runtime/src/dist_index.hpp:164-214`; `runtime/src/runtime_ops.hip:925-940` (`k_signal_seq`,`k_wait_flag` release/acquire); `runtime/src/runtime_internal.hpp:1444,1447,1457,1459` (`tmp_bf16`,`topk_pos`,`attn_idx_batch`,`comp_latent` scratch pointers), `:1359` (`comp_state`).

C19 (`cycle/pinned/c19/candidate`):
- `runtime/src/runtime_internal.hpp:2335-2358` (`SplitKv` comment/layout/overflow bound), `:2369-2400` (`SplitKvPlan`,`split_kv_plan`), `:2403-2420` (`split_kv_index`), `:2428-2491` (`SplitKvRun` staging/consumer order; tmp scratch aliasing; "Nothing is reused across layers").
- `runtime/src/forward.cpp:1383-1430` (split request/distributed gate, `tmp_bf16`/`attn_idx_batch` wiring); `runtime/src/runtime_ops.hip:1534-1575` (`k_attn_kv_split_build`,`k_split_kv_indices`), `:5467-5485` (host launch wrappers); `runtime/tests/test_split_kv.cpp`, `runtime/tests/test_split_kv_faults.cpp` (layout/fault families; independent comparator only, not run).

## 8. Lifecycle tests for C (in `d214_lifecycle.cpp`, all execute on every run)

0. Exact format fixtures (`make_fixtures`; runs before scenarios): 9 packed rows vs independent scalar decode bit equality, pairwise-distinct expanded rows, valid scale codes, invalid codes 0/127/128/255, zero row.
1. Odd carry/complete-only append, pending visibility, publish transition fresh view (`test 1`).
2. Two-lane torn publish: false mask `publish_current|exact`; all other atoms true; publish fixes (`test 2`).
3. Snapshot DMA: page reuse with old tenant same seq_id/slot; write_seq preserved and matches; seq_epoch/page_epoch/content_tag differ; write_seq-only and seq_id+slot guards accept stale; content/page guards reject (`test 3`).
4. Scrub live row: write_seq matches, expected invalid error, content_tag/invalid_status reject; write_seq alone fails (`test 4`).
5. Remap scratch aliasing: owned vs alias; before poison only owned false (bytes match), after poison only owned_storage/exact detect (`test 5`).
6. Rollback invalidation: spec pending live=0, recompute content, torn committed view (`test 6`).
7. Slot reuse after cancel: seq_id+slot alone accepts stale; seq_epoch/page_epoch/write_seq/content catch (`test 7`).
8. Prefix fork/snapshot restore lifecycle: shared refcounts, new page allocation, snapshot new page/DMA semantics (`test 8`).
9. SplitKv staging/order test (10 chunks, all-fail positions, interleaved mutation exposes 9 consumers, max_overflow 65280 boundary) (`test 9`).
10. Prefix fork shared-page reuse accepted by content/page/write/publish guards; seq-only guard misses (`test 10`).
11. Physical-page-keyed isolation of two live sequences; logical-group key collision negative control (`test 11`).
12. Missing page expected MISSING zero/`-1`; stale accepted bank row rejected by oracle (`test 12`).
13. Guard solver tests (main): all single-dimension guards fail; exact oracle blocks all; chosen 3-atom set blocks all 28 clauses; every needed-atom removal produces a stale witness; stored-metadata 4-atom alternatives and their mutations; composite guards fail.
14. Real position controls (main): a156 V/C18 layers 2..7 exact per-layer cross-check on 3 arms; C19 fixture `327416/640` layout/chunks/dist split gate; overflow/layout boundary; memory/a156 single-source equality asserts; all status cost lines.

## 9. Negative/edge controls, gaps, uncertainty

- Negative controls: unguarded/self-content stale accepted; every single-dimension guard accepted stale; every needed atom removal accepted stale; interleaved SplitKv staging mutation exposed 9 consumers vs 0 correct; logical-group-key collision negative control; scrub/snapshot/torn/remap negative controls; forged invalid scale probes; odd carry and missing page.
- Positive/independent controls: independent scalar unpack bit equality; a156 published V/C18 per-layer counts exact; real C19 fixture layout/chunks; exact semantic guard blocks all; full minimal guard set blocks all explored states.
- Gaps: host bounded model only (L1/L2), no real GPU/HIP execution, no native weights, no timing/bandwidth measurement, no full 409,600-position state-space traversal (cold counts computed analytically from V/C19 schedules; BFS bounded to active group window). Prior prefix outside active window is seeded, not simulated. `content_tag` cost depends on whether tag is read/hashed from current packed bytes (288 B/lookup) or maintained as side metadata on every page-bytes write/DMA/scrub; 32 B/group metadata is an explicit layout assumption (range 8-32 B). Missing page causal stale requires out-of-band table inconsistency; query picker is assumed able to select any causal group (worst case selector). Timing/roofline/qualified hardware comparison remains unknown; no speed claim.
- Integration / named next test for coordinator C: adopt the guard schema + publish/fence invariant into a C19/C18-expanded prototype only after independent review; named next test: `next-c-expanded-shadow-prototype`: build a host/GPU prototype of the chosen physical-page shadow or per-slot logical bank with the 3-atom content set (or 4-atom stored set), run this executable's lifecycle suite plus a matched frozen-input parity/benchmark trial (native greedy/sampled parity, TTFT/prefill/decode/queued/concurrent, exact byte traffic and memory), comparing V tag reuse, C19 split, and the bank.
