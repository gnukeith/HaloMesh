# eval8 = eval7 + LD314/316/317/319/321 — Independent Security & Cross-Patch Audit

**Work dir:** `/workspace/HaloMesh/review-eval8`
**Composed postimage:** `/workspace/HaloMesh/review-eval8/composed`
**Combined diff (eval7→eval8):** `/workspace/HaloMesh/review-eval8/combined_vs_eval7.diff`
**Verdict: `APPROVE_WITH_REBASE_FIXES`**
- All 5 patches compose **cleanly in order** (no rejects/fuzz; only line offsets in `engine.cpp` after LD316/LD319). Diff is 6 files, +65/-15, 227 diff lines.
- Two small non-conflict rebase edits are required/recommended before the eval8 hardware test pass:
  1. **LD314 residual finish-clobber guard** (`prefix.rs:1365`, 1 condition; latent raw-API fail-open, production hidden by `LocalPurgeHold`+admin lock).
  2. **`fabric_parity.cpp:321` expectation** `(length-1)/kWindow*kWindow` (old `length/kWindow*kWindow` fails exact multiples after LD321).
  Both are in `rebase_fixes.diff`; applied to fresh `composed` via `patch --dry-run` clean.
- Composed LD321 real-source host harness: **11093 checks, 0 failures**; composed LD316 teardown: **ALL_TEARDOWN_OK**; composed LD317 mode A: **LD317_MODE_OK**; LD314 extracted Rust suite: **49/49 + new clobber witness**.

## 1. Pins / Identity

| Input | SHA-256 / commit | Check |
|---|---|---|
| Base `HaloMesh-dspine2` HEAD | `db0143abed1c91c5c69f984f0cd69f7df934949d` | exact |
| eval7 `overlay.patch` | `c57cad563eea3d521323fe4e1e3646dcd8419175a27913fa4b4c3712101a834c` | exact |
| eval7 postimages `host-a/src` | restored from eval7 host-a/src (433 files) | exact |
| LD314 `fix.diff` | `e3b58bccb95c61bbda517a0f8f7f9532201ee9869338d859cc5ecabf6a9cf931` | exact |
| LD316 `fix.patch` | `a166d48198d4f3db08289b0f16bb1fa856a5cc8678b190681d1f0511c7f7c0e6` | exact |
| LD317 `p1_retire_sync.patch` | `9b22784dc90bc7e8b95e2dce6749925271762e51742f1a5093367799e8a46164` | exact |
| LD319 `minimal_fix.patch` | `47f488a25f390039408ec9b48398c29a4da83848cd4f84fcad333469780a7f24` | exact |
| LD321 `minimal_fix.patch` | `c297e66d4e48c6e0a94267f70ec001f5449198dff2d10ee8f40e8ced9a5dd24d` | exact |
| `REVIEW_STAGE2A.md` | `1b3d55c1387069a1b491f131432fba195e4f184654e347c9d8d05cec8e105759` | exact |
| Combined eval7→eval8 diff | `0d0d8833f231863c2d9e19e52d701ef8cccedbaf6712cdee9bfd35965e2ae26a` (227 lines) | generated |

Composed file hashes:
```
control-plane/src/prefix.rs                 7bbcdc98ca60a21db1ebd5d60552f48d36313d7d373f5321f5eedbc511786eb9 (2-line LD314 only)
kernels/runtime/src/engine.cpp              016c830f3a2917cc55c03b022af8c22e6c2d126aa684928df58e0044afe2c396
kernels/runtime/src/prefix.cpp              b98fde3f5a532d62f5d69836e9aebfb09464c9c07a69b084d35601d3e6e204d4
kernels/runtime/src/runtime_internal.hpp    9acb736150d6081e5903100bb6e55e45cf80e126d083b14bf593ee801d25d75a
kernels/runtime/src/schedule.cpp            d79114df96ad668d8490edee3700014c4be031dd3e6ac7fd9d13b86b2388364a
kernels/runtime/src/snapshot.cpp            2988a952879d9897eb0ee32d0d71b597bf92ce36ae0b318836b07c975fc4243a
```

## 2. Apply-Order Conflict Table

Script: `compose.sh` (uses `patch -p1 --no-backup-if-mismatch --forward`). All dry-runs CLEAN.

| # | Patch | File / hunk | Dry-run / applied at | Conflict / rebase needed |
|---|---|---|---|---|
| 1 | LD314 | `control-plane/src/prefix.rs` 1299,1310 | offsets 0 / 0 (lines 1302,1313) | none |
| 2 | LD316 | `kernels/runtime/src/engine.cpp` 287,425 | offsets 0 / 0 (287,434) | none |
| 3 | LD317 | `kernels/runtime/src/snapshot.cpp` 335,419,444,483,717 | offsets 0 all (338,422,449,489,732) | none |
| 4 | LD319 | `prefix.cpp` 644,720 | offsets 0 (645,724) | none |
| 4 | LD319 | `engine.cpp` 2249 | **offset +19** → 2268 (LD316 +19 lines above) | none, offset only |
| 5 | LD321 | `runtime_internal.hpp` 526 | offset 0 (529) | none |
| 5 | LD321 | `engine.cpp` 2318 | **offset +20** → 2338 (LD316 +19, LD319 +1) | none, offset only |
| 5 | LD321 | `schedule.cpp` 23 | offset 0 (26) | none |

No `.rej`; no fuzz. `git diff --check` clean. GNU patch left an `engine.cpp.orig` backup only on offset application; removed (`--no-backup-if-mismatch` avoids it). Required **rebase edits are test/logic follow-ups, not hunk conflicts**: see `rebase_fixes.diff`.

## 3. Cross-Patch Interaction Verdicts

### 3.1 LD319 + LD321 (`prefix.cpp`, `schedule.cpp`, `runtime_internal.hpp`, `engine.cpp:2341`)
- **`cp.tail` bound proof:** `prefix.cpp:725-735`: `token_end = s.history.end`, `first = max(s.history.begin, token_end - min(32768, token_end))`; `tail.size() = token_end - first ≤ min(32768, token_end) ≤ token_end`; `share_prefix` (`:751`) `begin = token_end - tail.size() ≥ 0` -> **no uint32 underflow**. Tail built in a local vector **before** touching `cp`; only noexcept moves/POD copies follow (`cp.tail=move`, key/token_end/eng_hist, `plan.pin`), so `reserve_prefix` is strong-exception-safe; if local `tail.reserve/push` throws, `cp` is untouched and `hm_engine_step_batch` catch latches `fabric_fatal` (`engine.cpp:2271`).
- **Partial-slot cleanup:** `reclaim(e,true)` returns either `pages.empty()` slot or clears victim via `discard_prefix` (`cp={}`); `reserve_prefix` scrubs old `cp.tail` before replacing; `eng_hist` 3/3 overwritten. `reclaim` failure sets `fabric_fatal` + `UINT32_MAX` (`:674-678`), so `reserve_prefix` doesn't write; `acquire_page` terminates.
- **Exact 131072/262144:** `prefix_target(131072)=130944 (1023 pages)`, `262144→262016 (2047)`, `256→128`, `524288→524160`; `find_prefix` loop `n*kWindow < count` (`:703`) matches `n=1023/2047`; `restore_prefix` requires `cp.token_end == cp.pages.size()*128 == slot.pos` (`:772-773`) holds. Replay tail is 128 rows; warm history `begin=98176/229248`, `hist_len=32897` (composed harness PARITY lines). Cuts cutoff `end >= prefix_target(count)` (`schedule.cpp:26`) dedups target & old aligned endpoint (`CUTS nz=0`, `CAPTURE target_caps=1`).
- **Cross-tenant:** match key is `(scope, chain digest pages)`, scope tenant; stale tail cleared before move; dma-unsafe strict revoke scrubs tail + zeros `eng_hist` (`prefix.cpp:648-649`); pages released only after GPU wipe+fence. **No new cross-tenant path.**
- **Executable evidence:** `check_eval8_interactions.py` (stale partial tail 256→new tail; scope A/B miss/hit; tail bounds; dirty strict scrub). Real C++ composed harness (`ld321_composed_build/out.log`): `SUMMARY build=fixed checks=11093 failures=0`, 8 cancellation scenarios, YOCO ratios, MTP/DFly/DSpine2 state parity.
- **One residual documented non-leak:** LD321 warm history is tail-truncated (32768) vs cold 65536 capacity window; target logits/state parity equal, n-gram draft availability can differ (`NGRAM cold=128 warm=0` in kit). Not token leak; TTFT/draft only.

### 3.2 LD316 + LD317 (`engine.cpp:290-298,437-446`, `snapshot.cpp:338-340,423-433,490-514,732-745`)
- **Event state:** `active`/`active_needs_record` set under `c.mutex` on first D2H part (`:423-433`); retire under same mutex records `hipEventRecord(copied)` exactly once if `active_needs_record`, flips `retire_recorded=true`, waits both lanes, clears `active` (`:732-744`); writer after job sync reads+clears `retire_recorded` under mutex (`:494-503`), **then** `hipEventSynchronize(copied)` **before** `busy=false` (`:504-510`) -> next job cannot re-record before consume. Copy submitted before retire is fenced (event after FIFO copies on snap stream); copy after retire sees bumped `generation` (`:424`) -> no un-fenced lane reuse.
- **Teardown:** clean path joins writer + checks stream query + bzero/free 32MiB + destroy stream/event in `cleanup_after_writer` (`:370-386`) before `snapshot_shutdown` true -> LD316 `hipMemsetAsync(ws)+hipMemsetAsync(kv)+hipStreamSynchronize` then `hipFree` (`engine.cpp:437-446,505,521`). Detached/`!snap_idle` path returns early before device frees (`:364-387`), so writer’s raw `prefix_storage/kv_pages/dfly_global_kv` and `files` stay alive via writer `shared_ptr<Core>`; `cleanup_on_writer_exit` set before detach (`:621,651`) and writer lambda calls cleanup/retain (`:691-696`). No UAF, no double-free (cleanup idempotent via `cleaned_up`), bounded 2s deadlines unchanged; LD317 adds only event sync after stream sync (fake-HIP fault mode T4 verified destroy only after complete).
- **Residual (carried Stage2A):** `!snap_idle` still returns `dma_safe` (`engine.cpp:387`), not unconditional false; safe today because early return skips all `hipFree`/engine frees (memory leak instead of UAF) and RDMA destroy is unused by writer. Stage2A A-2b post-shutdown chunk/rename window still exists (`snapshot.cpp:424` generation only; `stop_flag` checked only top wait `:473`; shutdown doesn’t bump generation `:602-635`).
- **Executable evidence (composed):** `ld316_composed_build/td.log`: `ALL_TEARDOWN_OK mode=FIXED` (A_B_FULL/C_EARLY/D_WORKER_E_WORKER/F_SNAPSHOT clean, zero pinned/ws/kv at free once); `ld317_composed_build/A.log`: `LD317_MODE_OK mode=A`; `check_eval8_interactions.py` LD317 one-record/experiment/no-consume negative control.

### 3.3 LD314 + LD319 + LD317 vs eval7 / REVIEW_STAGE2A
- **Fixed:**
  - LD314 abort/keep stale token marker preservation (`prefix.rs:1302,1313`) -> F2 witnesses pass (`check_eval8_interactions`: abort→keep t2, stale keep t1→keep t2).
  - LD319 prefix half-slot (`T1/T3` exception => fatal/health 4/no partial; direct reuse clears 0xAA tail; returned HIP already fatal `engine.cpp:1841-1846`), dma-unsafe strict `eng_hist` scrub (`prefix.cpp:648-649`).
  - LD317 removes per-copy event re-record (0 per page; 1/eviction) and closes T3 early-sync fence; LD316 zeroes all 6 pinned host staging + whole ws + kv allocation clean path.
  - Stage2A A-1 holds in composed: `snapshot_retire` accepts `hipErrorNotReady` (`:734`) + `reclaim` honors `discard_prefix=false` (`prefix.cpp:674-678`).
- **Still remaining fail-open / half-slot / stale (evidence below):**
  - **E8-S1 [MEDIUM latent fail-open]** `finish_purge_user` still unconditional `finished_purge.insert(owner, token)` (`prefix.rs:1365`): `B1 B2 F2 F1 K2` -> `marker=1, pending=False, keep(t2) armed=False`; guard `if token>=*ok || !finished_purge.contains_key` -> `marker=2, keep armed=True, failed=2` while all 49 existing checks still pass. Production masked (`LocalPurgeHold::finish` holds cache mutex across finish→keep/clear `http.rs:2287-2306`; `admin_user_lock` per owner).
  - **Stage2A A-4 [HIGH carried]** streaming flush-before-error: `http.rs:1752` finalize drains before `take_result`; `next_bytes` `:1925/:1935` drains on done/notify -> unread cancelled tokens egress after Err.
  - **Stage2A A-5 [MEDIUM carried]** `step_plan_build` kind3 erases pending maps/vision cancel (`engine.cpp:1580-1607`) and `seq_lookup(...,true)` creates SeqState (`:1617`) before later slot validation can return nonfatal E_CAPACITY/PROTOCOL (`:1628,1646,1696...`); LD319 only closes exception half.
  - **Stage2A A-2b/2c, A-3a/3b, F5 carried** (table §5).
  - **E8-S3 [LOW]** `hm_engine_attach_prefix_ex` catch `:2346-2348` returns capacity w/o fatal; no slot/token mutation (divergence baseline/clock only); optional latch.
  - **E8-S4 [LOW]** LD316 clean success verified; `scrub != hipSuccess` branch `:451-457` skips ws/kv memsets then frees nonzero (`:505,:521`) (fault path only).
  - **No weakened test**: zero test hunks among 5 patches; extracted 49/49 eval7 prefix tests pass; `test_prefix_boundaries` target 24960 & `test_prefix_cache` matched 384 unchanged. **Stale test:** `fabric_parity.cpp:321` must change to `(length-1)/kWindow*kWindow`; no tracked regression tests for new fixes (kits external; strict native test F3 gap).

### 3.4 Hot-path integrity
| Patch | New inference-thread work | Lock | Alloc | Blocking sync | Log |
|---|---|---|---|---|---|
| LD314 | none (admin/HTTP + `PrefixCache` mutex path) | 0 | 0 | 0 | 0 |
| LD316 | none (teardown only) | 0 | 0 | 1 `hipStreamSynchronize` teardown only | only `report_cleanup` error |
| LD317 | `transfer` **-1 `hipEventRecord`/page**; retire `<=1` async `hipEventRecord` + existing query/both-lane waits | same timed_mutex; writer run adds 2nd short guard to clear busy | 0 | 0 on lane threads; writer adds 1 `hipEventSynchronize`/recorded eviction before busy=false | 0 new |
| LD319 | `reserve_prefix` local vector alloc (≤8 captures/request, max 128KiB; prefill page boundary) + old tail scrub | 0 | ≤1 vector/reserve | 0 | 0 (catch store) |
| LD321 | inline `prefix_target` arithmetic in attach/select_cuts | 0 | 0 | 0 | 0 |

Decode per-token loop untouched (no GEMM/attention/sampling edits). LD317’s writer sync is on snapshot writer thread; retire record is async; no new host sync in `run_step`/decode.

## 4. Minimal Rebase Fixes (`rebase_fixes.diff`)

```diff
--- a/control-plane/src/prefix.rs
+++ b/control-plane/src/prefix.rs
@@ -1362,8 +1362,11 @@
         self.reclaim_purged_owner(owner)?;
         self.release_purge_token(owner, token);
-        self.finished_purge.insert(owner, token);
         let ok = self.ok_gen.entry(owner).or_insert(0);
+        // A stale older finish must not clobber a newer open rollback marker.
+        if token >= *ok || !self.finished_purge.contains_key(&owner) {
+            self.finished_purge.insert(owner, token);
+        }
         *ok = (*ok).max(token);
--- a/kernels/runtime/tests/fabric_parity.cpp
+++ b/kernels/runtime/tests/fabric_parity.cpp
@@ -318,7 +318,7 @@
                 auto cold = prefill(e,tokens,chunk,scope,++id,0);
                 auto tail = tokens;
                 if (!(length%kWindow)) tail.push_back(37);
-                auto hot = prefill(e,tail,chunk,scope,++id,length/kWindow*kWindow);
+                auto hot = prefill(e,tail,chunk,scope,++id,(length-1)/kWindow*kWindow);
```

Optional hardening (not included): in `hm_engine_attach_prefix_ex` catch (`engine.cpp:2346-2348`), `if (eng) eng->fabric_fatal.store(true, std::memory_order_release);` mirroring `hm_engine_step_batch` catch so any OOM in divergence/emplace fails closed (currently only baseline slot/clock updated; no slot/token leak).

## 5. Security/Open-Gap Table

| ID | Sev | File:line (composed) | Finding |
|---|---|---|---|
| E8-S1 | MEDIUM latent | `control-plane/src/prefix.rs:1365` | Older `finish_purge_user` clobbers newer open rollback marker; B1 B2 F2 F1 K2 loses t2 fence; fixed by rebase diff; production atomic. |
| E8-S2 | MEDIUM test | `kernels/runtime/tests/fabric_parity.cpp:92,321` | Exact-multiple hot expectation stale vs 130944/262016; update to `(length-1)/kWindow*kWindow`; output parity itself unchanged. |
| E8-S3 | LOW | `kernels/runtime/src/engine.cpp:2346-2348` | Attach ex catch returns capacity nonfatal; only divergence baseline/next clock changed; no half prefix slot; optional fatal. |
| E8-S4 | LOW fault-path | `kernels/runtime/src/engine.cpp:437-446,451-457,505,521` | LD316 wipes ws/kv only if `scrub_vision==OK`; failed scrub frees nonzero `ws/kv`; clean path verified zero. |
| E8-S5 | INFO hygiene | `kernels/runtime/src/snapshot.cpp:449-459` | DoneGuard clears `active_needs_record` but not `retire_recorded`; unreachable in current single-thread run loop (consumed before busy=false/exit); clear anyway for future early-exit safety. |
| E8-S6 | INFO | `control-plane/src/prefix.rs:1318-1321,1365` | Stale marker can outlive prune until next begin/clear; fail-closed, one map entry/owner; `purge_gen_entries` intentionally excludes it. |
| S2A-A2b | MEDIUM | `snapshot.cpp:424,602-635` | `shutdown` sets stop/clears queue but no gen bump/stop check in transfer; detached writer can finish current 32MiB chunks + rename `.hmps` after destroy (`Core` alive so memory safe). Strict purge bump path exists (`:761-784`). |
| S2A-A2c | LOW window | `snapshot.cpp:618-622,641-651` | `cleanup_on_writer_exit` store still after releasing timed_mutex/wait timeout; writer can exit/lambda see false in tiny window; `~Core` retries cleanup (`:388-391`) so leak only if stream query busy. |
| S2A-A3a | HIGH | `ffi.rs:4208,4248-4253,4351-4354`; `engine.cpp:387,1274-1277,2234` | `RTLD_NOW|RTLD_LOCAL` no `RTLD_NODELETE`; `LiveRuntimeBackend` drops `inner` before `_lib`; detached snap (`dma_safe=true`) deletes engine then dlclose; retained worker (`false`) dlclose with live thread -> SIGSEGV. |
| S2A-A3b | MEDIUM | `engine.cpp:344-345,372-374,390-391,473`; `collectives.cpp:267-268`; `cp_graph.cpp:133` | Poison only in `fabric_fatal`; `CpProgram::progress` waits `prefetch->wait`, `prefetch.stop()` after `stop_prefill_worker_bounded` only on `!fatal` clean path -> 2s timeout strand. |
| S2A-A4 | HIGH egress | `http.rs:1752,1925,1935` | SSE drains unread tokens before `take_result`/Err -> cancelled/revoked partial tokens egress before error frame. |
| S2A-A5 | MEDIUM | `engine.cpp:1580-1607,1617-1629,1646` | Nonfatal returned `step_plan_build` error leaves rank0-only SeqState / kind3 side-map+vision-cancel side effects; LD319 catch only closes exception branch. |
| F5 | LOW | `snapshot.cpp:587-598,607,694` | Orphan snapshot `Core` reaped only next `shutdown`; no timer/atexit. |
| F3 | LOW coverage | repo tests | No tracked native test for strict 3-rank vote/scrub/retire; new 5 fixes validated only by external kits; add `fabric_parity` update above. |
| E8-S7 | INFO | `snapshot.cpp:146` | Snapshot layout revision stays `1`; old eval7 full-page `.hmps` preload (e.g. 131072) becomes match-miss under short target until recapture; safe fresh-dir precondition. |

**Strict C++ revoke fail-open check:** no fail-open found in `purge_prefixes`/`purge_rank`/`dispatch_scope_op`: snapshot drain fail -> `zero_dev` refuses (`prefix.cpp:274-277`) -> E_HIP; dma-unsafe -> PROTOCOL; transport votes/health/dispatch catch (`engine.cpp:2422-2440,2049-2125`) latch fatal; Rust `status_is_fatal`/`health` sets `broken`, `fail_closed=true` (`ffi.rs:3853-3905`).

## 6. Executable Checks (all CPU 2, `prlimit --as=536870912 --core=0 --cpu=90 -- nice -n 19 taskset -c 2`)

```bash
# 1) tiny self-contained interaction check (LD314 finish clobber + LD319/321 bounds + LD317 event)
python3 check_eval8_interactions.py   # RESULT PASS; composed clobber witness + guarded fix witness

# 2) exact LD314 extracted Rust suite + review finish-clobber test (rustc --test -C opt-level=0)
./h_comp --nocapture deterministic_suite review_finish_clobber   # 49/49 suite PASS; review FAIL marker=1 pending=False armed=False
./h_guard2 --nocapture deterministic_suite review_finish_clobber # 49/49 suite PASS; review PASS marker=2 armed=True failed=2

# 3) composed real-C++ LD321/LD319 host harness (prefix.cpp+schedule.cpp+spec.cpp unpatched composed)
g++ -std=c++20 -O0 ... ld321_host.cpp prefix.o schedule.o spec.o -lcrypto -> ./host
./host  # SUMMARY build=fixed checks=11093 failures=0

# 4) composed LD316 teardown harness (test_teardown -DLD316_FIXED includes composed engine/prefix/snapshot/workspace/...)
./td_fixed | grep ALL_TEARDOWN_OK   # ALL_TEARDOWN_OK mode=FIXED; before_after pinned/ws/kv=0 once

# 5) composed LD317 fake-HIP mode A
./A.bin A | grep LD317_MODE_OK      # LD317_MODE_OK mode=A
```

Artifacts: `check_eval8_interactions.py/.out`, `ld314_composed.out`, `ld314_guarded.out`, `ld314_guarded2.out`, `ld321_composed_build/out.log`, `ld316_composed_build/td.log`, `ld317_composed_build/A.log`, `compose.sh`, `rebase_fixes.diff`, `combined_vs_eval7.diff`.

## 7. Open Gaps / Out-of-Scope
- GPU/HIP/3-rank runtime behavior not run (dev-only); LD321 TTFT/page-spill numbers from host model, LD316 device scratch disproof not run, LD317 real gfx1151 event latency/NotReady fraction script defined in kits.
- LD321 cross-request seeded sampling identity remains existing `step_id/seq_id` dependence (reported in LD321 report), not solved by patch.
- Stage2A items above need owner triage if eval8 wants full Area A signoff; none are regressions from these 5 patches except S2A dependencies remain as in eval7.
- `fabric_parity.cpp` + optional attach catch + E8-S1 guard are the only recommended diffs before eval8 build/test; `rebase_fixes.diff` covers S1/S2.
