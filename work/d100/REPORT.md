# REPORT.md — d100 independent review: telemetry output lifetime

## Verdict

**Not confirmed for any admissible caller or documented C ABI lifetime ordering.**
No `engine.cpp` delta was produced: the conditional gate ("if confirmed") was not met.
`spec_telemetry.hpp` and `forward.cpp` were not edited; source inputs were read-only.

**Overall confidence: 0.90.**
- **0.99** for the concrete in-tree drivers: the Rust `FfiBackend` joins its sole engine
  worker before `hm_engine_destroy`; the C++ worker calls setup/step/destroy on one
  thread; open-failure destroys occur before any step is possible.
- **0.85** for interpreting the C ABI header as forbidding concurrent destroy/step:
  the headers never explicitly say "thread-safe destroy", but `hm_engine_destroy`
  deletes the `Engine` without refcounting, only `hm_engine_health` is documented
  lock-free, the callback is documented as synchronous on the orchestrator thread, and
  the inner transport ABI explicitly declares its handle single-threaded.

**Disproof (what would overturn this verdict):** an in-tree or documented supported
caller ordering in which `hm_engine_destroy` reaches `engine_release_fabric` while
`hm_engine_step_batch`/`run_step` is still executing, or an explicit ABI guarantee that
destroy may run concurrently with other calls. The finite-state test below shows that
such an ordering would expose a real telemetry hazard; it does not find such an
ordering under the current contract.

## Evidence: source path

### The underlying unsynchronized output (confirmed latent hazard)
- `SpecTelemetry` owns `std::unique_ptr<SpecState>` with `OutputSink` (`spec_telemetry.hpp:1196-1235`, `1029-1190`); there is no mutex around `state_`, `sink.fd`, `active`,
  `final_published`, or the counters.
- `OutputSink::submit` checks `active`, checks `failed`, then calls
  `safe_fd_write(fd, ...)` (`spec_telemetry.hpp:1124-1166`). `OutputSink::stop`
  closes `fd` and clears `active` (`spec_telemetry.hpp:1168-1175`).
  A concurrent `stop_output()` and `finalize_step_sink()` are a data race and allow
  stale-fd send after close.
- `stop_output()` publishes the terminal diagnostic snapshot once
  (`spec_telemetry.hpp:2533-2538`), while `finalize_step_sink()` later calls
  `publish_diag()` (`spec_telemetry.hpp:2350-2362`), incrementing
  `post_final_publishes` and overwriting the terminal snapshot if overlap occurs.

### Engine synchronization at the suspected pair
- `run_step` (`telemetry-kernels/runtime/src/engine.cpp:2116-2187`) holds `step_mu`
  for the entire step (`engine.cpp:2121`), executes `begin_step` under `step_mu`
  (`engine.cpp:2123-2124`), holds `fabric_mu` only for plan broadcast + image/forward
  execution (`engine.cpp:2144-2174`), then after releasing `fabric_mu` still holds
  `step_mu` while calling `finalize_step_queued` and `maybe_emit_periodic_queued`
  (`engine.cpp:2176-2184`).
- `engine_release_fabric` (`engine.cpp:1561-1586`) takes no `step_mu`. On healthy
  rank 0 it takes `fabric_mu` only for `kCmdShutdown` (`engine.cpp:1567-1570`), then
  calls `workspace_free`, `emit_drain_queued`, and `stop_output` (`engine.cpp:1571-1573`).
  Thus `fabric_mu` does **not** serialize the post-`fabric_mu` telemetry tail.
- `hm_engine_destroy` is the only call site of `engine_release_fabric`
  (`engine.cpp:2600-2607`). It deletes the `Engine` only when release returns true.
  `engine_release_fabric` itself has no `step_mu` acquisition (`engine.cpp:1561-1586`).
- Therefore, **if** `hm_engine_destroy` were called concurrently with an in-flight
  `run_step` on a healthy rank 0, there is a reachable schedule where the step releases
  `fabric_mu`, teardown acquires `fabric_mu` for shutdown, completes
  `workspace_free`, and executes `emit_drain_queued`/`stop_output` while the step still
  owes `finalize_step_queued`/maybe_emit (and before the step returns). A fatal or
  non-rank-0 path that skips the `fabric_mu` shutdown exchange has an even wider overlap.

### Concrete Rust FFI driver (reference-v8/control-plane)
- `FfiBackend` fields include `ctx`, `step_batch`, `engine_health`, `destroy`, `queue`,
  and `worker: Mutex<Option<JoinHandle<()>>>` (`ffi.rs:1878-1905`).
- `start_worker` creates exactly one `halomesh-engine` thread
  (`ffi.rs:2114-2166`). `submit_async_inner` queues jobs after starting that worker
  (`ffi.rs:2175-2215`); `call_engine_step` is called only by `EngineWorker` on that
  thread (`ffi.rs:2673-2710`).
- `FfiBackend::drop` (`ffi.rs:1914-1949`) does in order:
  1. `queue.shutdown()` (`ffi.rs:1927`);
  2. take the worker handle and `join()` it (`ffi.rs:1928-1940`), unless the last `Arc`
     is dropped on the worker thread itself; in that branch it logs and returns without
     destroy (`ffi.rs:1934-1938`);
  3. only after join, call `destroy(self.ctx)` (`ffi.rs:1941-1948`).
  The SAFETY comment states every call into the engine runs on that single thread and
  `Drop` joins it before destroying the handle (`ffi.rs:1907-1912`, `2225-2228`).
- `is_available(&self)` calls only `hm_engine_health`, documented as lock-free
  (`ffi.rs:4787-4802`; `runtime/include/halomesh_runtime.h:176-178`). It cannot overlap
  `FfiBackend::drop`
  because the `Arc` keeps the backend alive while `&self` is borrowed.
- Open-failure paths:
  - `create` failure destroys only a non-null engine before any handoff (`ffi.rs:5222-5227`);
  - `load_shards` failure destroys before connect/fabric setup (`ffi.rs:5248-5254`);
  - `connect_fabric` failure destroys before `FfiBackend` is constructed
    (`ffi.rs:5277-5283`). `engine_connect_fabric` can configure telemetry during
    `runtime_options` (`engine.cpp:1216-1304`) before later setup failures, but it cannot
    have launched an orchestrated `run_step` because `hm_engine_connect_fabric` has not
    returned to the control plane. Thread-creation failure can leave only the C++
    prefill worker, which does not call `spec_telemetry` (`collectives.cpp:259-339`).
- Shutdown in `main.rs`: `begin_shutdown` only closes the queue
  (`ffi.rs:4804-4806`), `rt.shutdown_timeout(2s)` drains Tokio, then the owner `Arc` is
  dropped and the process waits on the drop signal (`main.rs:562-596`). If a strong ref
  remains, `FfiBackend::drop` is not entered; if it is dropped, its join/destroy order
  above applies. `LiveRuntimeBackend` declares `inner: FfiBackend` before
  `_lib: DlLibrary` (`ffi.rs:5113-5116`), so normal field drop runs `FfiBackend::drop`
  before `DlLibrary::drop` (`ffi.rs:5010-5017`).
- Worker panic/fatal-shutdown path: `EngineWorker::run` catches unwind at the thread
  boundary (`ffi.rs:2158-2166`), marks `broken`, closes/drains the queue, and returns;
  `FfiBackend::drop` still joins that thread before `destroy`. A worker-thread self-drop
  explicitly skips `destroy` rather than racing it (`ffi.rs:1934-1938`).

### Concrete C++ worker driver
- `worker_config.hpp:49-135` creates the engine, loads shards, connects fabric, calls
  `run(eng)`, and only then calls `hm_engine_destroy(eng)` on the same thread. Failure
  paths before `run` destroy on that same thread. `hm_engine_run_worker_loop` is the
  single loop; on ranks 1/2 `run_step` is not called in this process, and the orchestrator
  rank 0 is a different `Engine` process/handle with its own telemetry output.
- C ABI headers: `hm_token_cb_t` is "Called synchronously on the orchestrator thread
  during hm_engine_step_batch" (`halomesh_engine.h:211`), and `hm_engine_step_batch`
  "Blocks the caller (orchestrator thread)" (`halomesh_engine.h:278-283`). Only
  `hm_engine_health` is documented as a lock-free concurrent probe
  (`runtime/include/halomesh_runtime.h:176-178`). The transport ABI explicitly says
  "Engine handle is
  single-threaded; caller serializes..." (`halomesh_transport.h:12-13`).
- `engine_release_fabric` returning false (`workspace_free` did not quiesce/drain) stops
  telemetry and then `hm_engine_destroy` returns without deleting the `Engine`
  (`engine.cpp:1575-1577`, `2602-2605`). This happens after the caller thread has
  finished its step loop (or after the Rust worker join), not concurrently with
  `run_step`.

## Reproducer and results

**Command (CPU only, assigned core 3, one job, bounded):**

```bash
# from the worktree root; HM_CYCLE_DIR points at the allowed review cycle directory
HM_CYCLE_DIR="<review>/cycle" bash work/d100/reproducer/run.sh
```

Inside `run.sh`: `ulimit -f 16384`, `ulimit -v 460800`, `taskset -c 3`, `g++ -std=c++20 -O2 -Wall -Wextra -Werror` (no Cargo, HIP, network, devices). Observed exit code 0, 2.34s.

### `reproducer/lifecycle_fsm.cpp` — finite-state model
- Base admissible Rust lifecycle: telemetry on and off, `99` reachable states each,
  **no hazard** (`engine_release_fabric` never overlaps active `run_step`; destroy always
  follows worker exit for a started worker; open-failure destroys have no step).
- Worker-thread self-drop branch: skips join/destroy; safe (`3` states).
- Open-failure paths (create/load/connect/thread-spawn failure, telemetry configured):
  safe (`6` states).
- **Negative control 1** (mutant removes the join-before-destroy requirement): hazard
  found in `96` states: `engine_release_fabric active while run_step is active`. Trace:
  `api_start -> api_submit -> api_end -> drop_arc -> drop_arc -> worker_begin_step ->
  drop_queue_shutdown -> drop_take_handle -> MUTANT drop_join WITHOUT worker exit ->
  drop_destroy_start`. The test can fail when the source guarantee is broken.
- **Negative control 2** (mutant makes worker self-drop call destroy): hazard found:
  `self-drop entered destroy/stop while run_step is active`.
- **Negative control 3** (mutant allows a step before connect failure returns):
  hazard found: `open-failure destroy overlaps a step that should not exist`.
- **Counterfactual direct-C-API overlap** (existing locks, healthy rank 0): hazard
  found in `69` states. Minimal trace:
  `step: precheck -> lock step_mu -> begin_step telemetry -> step_plan_build -> lock
  fabric_mu -> forward_execute telemetry -> unlock fabric_mu (still holds step_mu) ->
  release: join hb -> lock fabric_mu -> exchange kCmdShutdown -> unlock fabric_mu ->
  workspace_free -> emit_drain_queued + stop_output` while the step is still pending its
  `finalize_step_queued`/`maybe_emit_periodic_queued` tail. This is the exact latent
  window, but it is only reachable if the caller violates the lifetime rule by invoking
  destroy concurrently with an active step.

### `reproducer/telemetry_overlap_probe.cpp` — actual header, unmodified
- Serialized control (`finalize_step_sink` completes before `stop_output`):
  frame delivered on the original seqpacket, terminal snapshot final and loss-consistent,
  `post_final_publishes=0`.
- Non-admissible overlap (`stop_output` called while `finalize_step_sink` is blocked at
  the `send()` boundary, implemented with `-Wl,--wrap=send`): `stop_output` closes the
  output fd and publishes a terminal snapshot with `loss_consistent=false`; after the
  blocked send is released, the fd number has been redirected to an unrelated socketpair
  and the telemetry step frame is delivered there; `finalize_step_sink` then rewrites the
  terminal snapshot (`post_final_publishes=1`, `records_written=1`, consistent again).
  Observed flags: `stop_time_loss_inconsistent=1 reused_fd=1 stolen_frame=1
  post_final_publishes=1`. This proves the consequence of overlap, not that the
  admissible callers create it.

### Lock-order result
- Current lock sites: `run_step` (`step_mu -> fabric_mu`, `engine.cpp:2121,2144`);
  `dispatch_scope_op` (`step_mu -> fabric_mu`, `engine.cpp:2788-2789`);
  `vision_slice` -> `vision_command` (`step_mu -> fabric_mu`, `engine.cpp:2745,78-84`);
  `hb_thread` (`fabric_mu` only, try-lock, `engine.cpp:1543-1550`);
  `engine_release_fabric` (`fabric_mu` only, `engine.cpp:1567-1570`); all other mutating
  C API methods take only `step_mu` (`engine.cpp:2689-2693`, `2726`, `2828-2832`,
  `2852`, `2883`, `2904`, `2972`, `2996`). The graph is acyclic and every pair is
  deadlock-free in the bounded lock-state model.
- Negative control adding the reverse edge `fabric_mu -> step_mu` detects a cycle and a
  pairwise deadlock (`run_step` vs reverse-edge op).
- Conditional lock candidate `step_mu -> fabric_mu` (if teardown were ever serialized by
  `step_mu`) is also acyclic in the lock-order model, but would block teardown on a
  hung step; in the Rust driver the worker join already waits for the step before
  destroy. It is not applied because no admissible overlap was found and it would not
  make concurrent destroy valid (it would still leave `workspace_free`/delete racing
  another caller).

## Exact confidence and disproof conditions

- **Confidence 0.90** that the alleged race is not a fault for any admissible caller in
  the supplied sources.
- Disproof conditions, each of which would make the concern confirmed:
  1. a supported C API/ABI statement or consumer calling `hm_engine_destroy` concurrently
     with `hm_engine_step_batch` on the same handle;
  2. any concrete Rust path where `FfiBackend::drop` calls `destroy` without having
     joined a worker that can call `step_batch` (for example, removing the join, making
     the self-drop branch call destroy, or returning a backend before a failing connect
     can no longer start a step);
  3. any non-worker path invoking `run_step` on the same `Engine` while teardown runs.
- The FSM is a finite structural model, not a timing measurement; it assumes C++ object
  lifetime (no use after destroy) as the ABI contract. If the coordinator instead
  declares concurrent destroy an admissible ABI operation, the counterfactual model and
  probe show the telemetry race is real, but a complete fix needs an ABI/lifetime change
  beyond an `engine.cpp`-only lock.

## Adjacent observation (out of assigned lane, not fixed)
- On a real `workspace_free` failure (`engine.cpp:1575-1577`), `hm_engine_destroy`
  returns without freeing `Engine`/RDMA, while Rust `FfiBackend::drop` treats destroy as
  complete (`ffi.rs:1941-1948`) and `LiveRuntimeBackend` then drops `_lib` (`DlLibrary::drop`,
  `ffi.rs:5010-5017`). If a C++ prefill/snapshot/prefetch thread is still alive in the
  library, `dlclose` could unload code still executing. Telemetry output is already
  stopped before the early return, so this is not the assigned telemetry lifetime race;
  it needs a separate ABI/lifetime review and no patch was attempted here.

## Artifacts, checksums, limitations

Relative artifact paths:
- `work/d100/PLAN.md`
- `work/d100/REPORT.md`
- `work/d100/reproducer/lifecycle_fsm.cpp`
- `work/d100/reproducer/telemetry_overlap_probe.cpp`
- `work/d100/reproducer/run.sh`

SHA-256 (artifacts):
- `PLAN.md`: `2329b6cf25db30b0d7ad109ab559fa4f71c5ee64c40f5ee39997679c16ff1755`
- `reproducer/lifecycle_fsm.cpp`: `2e629045bedf3ab28aa81be6ecc53a21d99c85e37e4a8a97fc5d8871c02a556f`
- `reproducer/telemetry_overlap_probe.cpp`: `5d422b8fc6713eb49c486340306a437e0561b8232a671e32994fd191707509ef`
- `reproducer/run.sh`: `20d4069d58e670176e32a64505bb30b70eb69fe8abe5776831d9a2843d173f51`

SHA-256 (read-only evidence inputs):
- `telemetry-kernels/runtime/src/engine.cpp`: `398b6e08ec89a3a6982107a0c096d8211dd9244d347110614c2b383d35ab509c`
- `telemetry-kernels/runtime/src/spec_telemetry.hpp`: `d2e0094af82047766682ade08b32939ee1abcf66ce713b651bf1b97dcf3b10dd`
- `telemetry-kernels/runtime/src/runtime_internal.hpp`: `4444b477d0a63cb45e31e0500368eb6a02756b0799165b4fb7bb51c257d07879`
- `telemetry-kernels/runtime/src/forward.cpp`: `26f3047c2f2055ec3c8102e3bb8cde68be4d97dcff358829efa31b21f5fb0e11`
- `reference-v8/control-plane/src/ffi.rs`: `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334`
- `reference-v8/control-plane/src/main.rs`: `7c8e6f9fcdda7b7255e023883178dca40a63ece6180968f4ac0d0924054d3c89`

Limitations:
- No HIP/device/network execution; no Cargo build; no hardware measurements.
- The finite-state model encodes the synchronization and lifetime rules from the cited
  source; it is not a proof of C++ compiler memory ordering or of uninspected external
  C ABI consumers.
- The real-header probe proves the latent sink behavior only under the non-admissible
  concurrent ordering; it does not claim an in-tree caller can trigger it.
