# LN171 eval7 teardown + eval8 composition audit (independent, CPU13)

Work dir: `/workspace/HaloMesh/.audit-ln171`
Outputs:
- `/workspace/HaloMesh/.audit-ln171/out/AUDIT_REPORT.md`
- `/workspace/HaloMesh/.audit-ln171/out/composition_LN171_LD316_LD317_LD319.patch`
- `/workspace/HaloMesh/.audit-ln171/out/verification.txt`

## Verdict

**`APPROVE_WITH_COMPOSITION_FIX`**

- LN171 itself is semantically sound for the teardown invariants (all 12 claims pass independent source read + re-run of M1/M2/M3 + composed harness).
- Do **not** stage by applying the four kits sequentially: LD317 `p1_retire_sync.patch` produces **3 conflicts in `snapshot.cpp`** (transfer check, run tail). Use the clean 6-file composition patch above (`+305/-93` across 6 runtime files, applies `-p1` on `host-a/src`, GCC+Clang `-Werror` clean, LN171 T1..T6c pass on composed tree).
- One pre-staging gate: normal `exit(0)` with a detached writer / retained worker is a real C++ atexit race (Finding F1). Add `fflush` + `_exit(0)` to rank worker normal exit and control-plane graceful exit (or a runtime detached/live-thread latch checked before `exit`).
- Optional hardening before build: make `EngramPrefetch::current` snapshotted/atomic or scrub both slots in ExitGuard when `cleanup_state != kMainOwns` (F2); add `if (rows == 0) continue;` in worker loop (F4).

## 1. Kit integrity and zero-fuzz apply

- `SHA256SUMS` file digest = `c0c21454b0e50f1b2401e5d2a9b80edf2ddef434b8cf450f3d940eecfa5bbd37` (matches prompt).
- `sha256sum -c SHA256SUMS`: 8/8 OK. `minimal_fix.diff` sha256 `162f5b022b64664404c1802e45f4a9ed7656c152fc26b0d40bbecb46b527ce9c`, 584 lines; measured diffstat **+249/-84** across 5 files (engine +33/-11, forward +66/-19, runtime_internal +73/-0, snapshot +75/-54, snapshot.hpp +2/-0).
- `patch -p4 --dry-run` onto clean `eval7` copies: all 27 hunks apply with **0 fuzz / 0 offsets**, then `patch -p4` clean.
- Re-ran `verify_handoff_model.py`: M1 eval7 94 states/2 violations -> fix 96/0; M2 18/3 -> 17/0; M3 relaxed 94/6 -> seq_cst 82/0.

## 2. LN171 claim audit (fixed line numbers = `src171/...`)

### 2.1 `SnapshotFiles::close_publication()` + generation (snapshot.cpp:185-233, 607-608)
- `close_publication()` sets `closed=true; ++generation` under `publication`. `save()` reads `closed`+ticket at entry under the same mutex; pre-rename rechecks `!closed && ticket==generation` under the same mutex. `purge()` also bumps `generation` under `publication`.
- No post-destroy publish: once shutdown calls `close_publication`, any save either returns false at entry (no writing_scope/temp) or loses at pre-rename, unlinks temp, and returns false. Dequeue-before-save ABA is closed by the entry `closed` check.
- No post-destroy D2H: `Core::transfer` (snapshot.cpp:430-434) checks `stop || stop_flag || generation[job.id]!=job.generation` under `c.mutex` before every `hipMemcpyAsync`; shutdown stores `stop_flag` at :608 before any wait; `run()` also treats `stop_flag`/gen bump as cancelled at :514-515. Already-issued chunk is drained by `hipStreamSynchronize`; no new chunks after close/stop.
- Metadata: `scrub_job` (:337-342) zeros `pages` capacity, `key` (40 B), `meta` (3584 B), then `job={}`; used in cleanup (:386), run after sync (:521), retire (:751), drain (:802), purge (`SnapshotStore::scrub_job` call sites). `SaveGuard` zeros 32 MiB stage unless `pull_failed` (then cleanup retries after stream quiesce).
- Residual (pre-existing, low): if `unlinkat(temp)` fails for a reason other than ENOENT a `.hmps.tmp.<pid>` can remain; stack copies `h`/`meta` live until writer thread exits (bounded by thread exit, not heap-persistent). Not a post-destroy publish.

### 2.2 Snapshot `cleanup_state` + `CleanupHandoff` (snapshot.cpp:370, 615-626, 690-704)
- State machine is monotonic: writer `CAS(0->1)`; main handoff `exchange(2)`. Exactly one side cleans:
  - writer CAS wins -> main exchange returns `prev=1` -> main joins writer, then main `cleanup_after_writer()` / retain_orphan.
  - main exchange wins -> writer CAS fails -> writer `cleanup_after_writer()`; if stream busy `retain_orphan(core)` while writer still holds shared_ptr; main returns false without touching cleanup.
- No ABA: state only 0->1 or 0/1->2; no reset after start. No double-free/double cleanup: cleanup guarded by `cleaned_up`; `retain_orphan` happens only after failed cleanup with Core still pinned. No lost scrub: `kWriterExited` is only written after `run()` returns; `hand_off_to_writer` joins on `prev==1` before returning true.
- Timeout paths both handled: `try_lock_until` fail -> handoff; `stopped.wait_until` fail -> unlock then handoff. `shutdown_started` serializes handoff. `reap_orphans` hoisted to `snapshot_shutdown` (`:751`) now reaps with snapshots disabled; `~Core` fallback only runs when no writer/shared owner left.
- M1 96 states, 0 violations. Note report naming: code enum is `kWorkerScrubs=2` (`snapshot.cpp:368`), not `kWriterOwns`; same value.

### 2.3 `EngramPrefetch::request_cancel()` + `stop_bounded()` (runtime_internal.hpp:1035-1082, 1114-1143; forward.cpp:250-361)
- Cancel wake: `cancel=1` + `ready.fetch_or(INT_MIN)` makes `Job::wait` see n<0 and return false; `update_ready`/publish CAS only write while `cur>=0`, so sign-bit is sticky. Wakes `CpProgram::progress` even if gather is stuck. `request.wait(0)` + CAS 0->UINT32_MAX wakes idle worker.
- Dekker: worker bottom `request.store(0, seq_cst); ... stop_requested.load(seq_cst)` (forward.cpp:322-324) vs main `stop_requested.store(true, seq_cst); CAS(request, seq_cst)` (runtime_internal:1052-1055) is a valid seq_cst store-load handshake; worker top loads are acquire then stop acquire, which is enough on top of the seq_cst bottom (verified M3; one harmless zero-row enter race in F4).
- Landing DMA safety: `dma_safe` is passed false in every retention/failure branch; only `stop_bounded(..., true)` after stream sync or wedged path with `worker_stopped && dma_safe` can free/scrub landing. Timeout path never frees/scrubs landing directly; sets `scrub_landing_on_exit` (release) only if dma_safe, then exchange `kWorkerScrubs` (acq_rel), so a failing worker CAS synchronizes-with main exchange and sees the flag before `scrub_payloads_in_place()` (in-place `explicit_bzero`, no HIP from NVMe thread). If worker CAS won (`prev=1`), main joins and calls `stop()` which zeros/frees only if dma_safe. No `landing` free/zero while `!dma_safe`.
- Job scrub: `scrub_job_ids(current^1)` (timeout main) + ExitGuard `scrub_job_ids(current)` (worker) covers both slots for single-producer serialized teardown; done path scrubs 0 and 1 after join; retry `!joinable` scrubs 0/1. Retention `!worker_stopped`/`!streams_synced` call `stop_bounded(..., false)` so ids scrub while landing preserved (T6b/T6c confirm ids_nz=0, landing preserved).
- `current` answer: the **NVMe worker never flips `current`**; `next()` flips it on producer thread (forward.cpp:330-335). Between main `stop_bounded` and worker ExitGuard both only read `current`, so no data race in the normal serialized ABI path. If destroy races a live step call (C ABI has no `step_mu` in `hm_engine_destroy`), plain `current` read/write is a race and main can scrub the wrong inactive slot; F2. Also `scrub_job_ids` takes `slot & 1`.
- `!worker.joinable()` + dma_safe false scrubs ids and preserves landing; retry with dma_safe true calls `stop()` -> zeros+frees. `scrub_payloads_in_place` skips spans inside landing (already zeroed) and zeros external test_landing slices.
- Double-free: landing set null only in `stop`; `stop_bounded` timeout doesn't free; second call sees !joinable / done and calls stop once. No double free in composed harness.

### 2.4 `engine_release_fabric` `if (e.fabric.rdma)` (engine.cpp:1282)
- `workspace_free(e)==true` proves: `hb_thread` joined before workspace_free; `compute_lane.stop()` joined; prefill worker exited+joined (or absent); prefetch worker exited+joined (or absent, threshold `prefetch_stopped`); main/lane_b streams either fully synchronized+freed (clean path) or `hipStreamQuery==success` (`dma_safe` retention path); snapshot Core has no RDMA handles/threads (only its own c.stream + raw GPU ptrs). `e.worker`/prefetch/CpProgram are the only other `hm_rdma_*` callers.
- So `fabric_fatal==true && !snap_idle && dma_safe==true` destroys RDMA only after all threads are joined and streams queried idle; snapshot writer can still use `prefix_storage/kv_pages/dfly_global_kv` (intentionally kept alive by retention branch) but never RDMA. No race found; R3c leak fixed. Note `fabric_fatal` + wedged stream returns false before destroy.

### 2.5 Hot-path performance integrity (LN171)
- Main decode/prefill: `next`, `post`, `Job::wait`, `apply_engram`, `snapshot_publish` unchanged. No added locks/allocs/syncs/logging on main thread.
- NVMe worker thread (per step): one `stop_requested` seq_cst load at loop end; per chunk publish/update CAS instead of store + one cancel acquire load; no lock/alloc/sync/log. `Engine`/`EngramPrefetch` constant-size atomics + mutex/cv (~200 B per Engine, once).
- Snapshot writer/teardown only: `scrub_job` adds two bzeros (key/meta) on top of existing `job={}` on retire/drain/cleanup; `transfer` one atomic load under existing mutex; `save` boolean. No decode/prefill regression. Teardown logs only on failure paths.

## 3. Composition

### Textual
- `snapshot.cpp` LN171+LD317: `git merge-file` rc=3, **3 conflicts**, all resolved in composed patch:
  1. transfer (`src171/snapshot.cpp:430-439` vs LD317 `p1` hunk 2): combine `stop || stop_flag || generation` guard with LD317 removal of per-copy `hipEventRecord` + `active_needs_record=true` after active change.
  2. run post-sync (`src171/snapshot.cpp:511-533`): combine LD317 `consume_event=retire_recorded; retire_recorded=false;` + event sync before `busy=false`, with LN171 `done_id/done_gen`, `scrub_job(job)`, `cancelled = stop||stop_flag||gen!=`.
  3. merged run tail second mutex `busy=false` (same hunk).
  Fields (`active_needs_record/retire_recorded` after `copied`), DoneGuard reset, retire record block auto-merge clean.
- `engine.cpp` LN171+LD316+LD319: **0 conflicts** (`git merge-file` rc=0 twice). Hunks: LD316 scrub_host_staging pinned z; LN171 workspace_free/release_fabric/remove prefetch.stop; LD316 post-scrub_vision hipMemset ws/kv + sync; LD319 catch `fabric_fatal.store`. Diffstat +53/-11.
- `prefix.cpp` LD319 only (LN171/LD316/LD317 untouched): +12/-6.
- Composed tree syntax: GCC 16.2.1 + Clang 23.1.8 `-std=c++20 -O0 -Wall -Wextra -Werror -fsyntax-only` all 8 TUs PASS. Composed LN171 harness T1..T6c all rc=0, same observations.

### Composition table

| File / hunk | LN171 | LD316 | LD317 | LD319 | Conflict | Semantic result |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `engine.cpp:287` scrub_host_staging | – | +9 pinned bzeros under dma_safe | – | – | none | Applies before LN171 workspace_free; retention paths still scrub pinned when dma_safe (improvement). |
| `engine.cpp:340-496` workspace_free | poison/cancel uncond; bounded prefetch in all branches; remove late stop | +memset ws/kv + sync after scrub_vision | – | – | none | LD316 wipe runs only on clean success (after prefetch joined); retention early-returns keep ws/kv allocations (no nonzero-at-free); LD316 host staging bzeros run in LN171 retention. `hipStreamSynchronize` is extra teardown sync (bounded by prior synced stream). |
| `engine.cpp:1298` engine_release_fabric | destroy RDMA whenever rdma | – | – | – | none | Composes with LD319 fatal latch: exception -> fatal -> workspace_free quiesces -> RDMA destroy (no leak). |
| `engine.cpp:2290` step catch | – | – | – | +fabric_fatal | none | Fail-closed exception; teardown takes fatal path; poison/cancel now unconditional. |
| `snapshot.cpp:185-233` save/closed | closed entry+rename | – | – | – | none | LD317 no touch. |
| `snapshot.cpp:352` Core fields | cleanup_state | – | active_needs_record/retire_recorded | – | merged clean | Orthogonal. |
| `snapshot.cpp:430-439` transfer | stop_flag+gen guard | – | drop per-copy record, set active_needs_record | – | **C1** | Keep LN171 early abort before memcpy; record only on retire. If stop aborts before first copy, active_needs_record stays false; retire only records if active==id. |
| `snapshot.cpp:460` DoneGuard | – | – | reset active_needs_record | – | none | Clean. |
| `snapshot.cpp:505-533` run tail | scrub_job + cancelled stop/gen | – | consume_event + hipEventSynchronize + busy=false 2nd lock | – | **C2/C3** | Event sync after stream sync, before busy=false; LN171 scrub_job covers key/meta; DoneGuard writer_done only after event sync; shutdown wait 2s can now include event sync, detach path remains same and safe. |
| `snapshot.cpp:615-666` shutdown | cleanup_state/handoff/close | – | – | – | none | Writer event sync outside c.mutex -> no lock ordering change. |
| `snapshot.cpp:690` writer lambda | CleanupHandoff | – | consumes events in run | – | none | cleanup destroys copied event after stream query; retire_recorded cleared before run returns always. |
| `snapshot.cpp:742-766` retire | scrub_job | – | lazy record + lane waits | – | none | Safe: retired flag consumed end-of-job; retry reuses recorded event. |
| `prefix.cpp` revoke/reserve | – | – | – | tail scrub + move + eng_hist | none | LN171 `wipe_engine_host_maps` cp={} independent; LD319 now adds one local `std::vector tail` alloc/move per `reserve_prefix` capture instead of reusing cp.tail capacity (minor prefix-capture alloc regression, not decode). |

## 4. Findings (severity ranked)

1. **F1 (High / pre-staging gate): normal `exit(0)` races detached writer or retained worker.**
   - Detach: `src171/snapshot.cpp:624,698`; prefetch timeout retain: `src171/runtime_internal.hpp:1074`, `src171/engine.cpp:400,445`; worker retain: `src171/engine.cpp:400`.
   - Exit paths: `eval7/.../worker_config.hpp:129-136` (`return 0` -> libc exit on success; only fatal uses `_exit(1)`); `control-plane/src/main.rs:509-512` (`std::process::exit(1)` / `Ok(())`).
   - Detached writer can be inside `EVP_DigestUpdate`/`hipStreamSynchronize`/LD317 `hipEventSynchronize`; retained prefill worker can be inside `hipEventSynchronize(produced)`/RDMA. `exit(0)` runs `OPENSSL_cleanup` + ROCr/HSA fini while those threads run; `-z,nodelete` stops unmap but not atexit/fini. Result: rare SEGV/ABORT/hang at clean stop only when 2s teardown path taken. Fix: `fflush(nullptr)` then `_exit(0)` in rank worker success path and control-plane graceful exit (or runtime live/detached latch -> `_exit`); add report test #3 on silicon. Not a steady-state correctness issue, but a real graceful-shutdown blocker for eval8 staging.
2. **F2 (Medium latent API race): plain `uint32_t current` is read by teardown/worker and written by `next()` without atomics.**
   - `src171/runtime_internal.hpp:1064,1070,1115-1116,1135`; `src171/forward.cpp:263,288,330-335`.
   - Serialized FFI/rank path: safe and both slots covered (main current^1 + ExitGuard current; worker does not flip it). If `hm_engine_destroy` races a step (no `step_mu` in destroy), main can read stale current and miss the slot producer just switched to, plus race ids writes. Cheap fix: `std::atomic<uint32_t> current` or store posted slot; or ExitGuard scrub both slots when CAS fails.
3. **F3 (Low): `stop()` re-enters 2s wait then unbounded `worker.join()`.**
   - `src171/forward.cpp:343-350`, `runtime_internal.hpp:1112`. `workspace_free` timeout path never calls `stop()` (bounded + retain), so production destroy is bounded; manual delete after hung gather/`~EngramPrefetch` blocks forever. Split `stop_bounded` from destructor fallback or document.
4. **F4 (Low): zero-row worker enter on stop wake race.**
   - `src171/forward.cpp:285-288` vs `runtime_internal.hpp:1052-1055`: SC interleaving where worker reads request=0, stop=false before main writes both enters `gather(rows=0)`; usually trivial, but a transport that blocks on 0-row submit would convert idle stop into 2s timeout/retention. Add `if (rows == 0) continue;` (or recheck stop after load).
5. **F5 (Low/residual): cancel/stop handshake is one-shot.** `request_cancel()` sets `cancel=1` permanently; reset only in `start()` (`forward.cpp:249`). Retained Engine retry destroy is fine (T6a), but reusing an Engine after failed destroy would make every step E_LOAD. FFI never reuses; note in contract.
6. **F6 (Low/residual): snapshot save tmp unlink failure leaves `.hmps.tmp.<pid>` with header/meta (`snapshot.cpp:235-238`); pre-existing.** `close_publication` doesn't sweep tmp; not a publish (load only reads `.hmps` final names).

## 5. Answer to exit(0) vs `_exit`

Yes, real and worth fixing before staging: any 2s-timeout/fatal-wedge teardown can leave a detached snapshot writer (OpenSSL/HIP) or retained worker (HIP/RDMA) live when libc runs atexit/fini. Keep `fflush` (logs/metrics) then `_exit(0)` on graceful rank-worker/control-plane exit, or expose runtime `live_background_threads()`/`hm_engine_destroy` return and `_exit` when nonzero. `worker_config.hpp` already does this for fatal (`_exit(1)`); extend to success/control-plane graceful path.
