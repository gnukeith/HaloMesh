# PLAN.md — d100 independent review: telemetry output lifetime

## Assignment and boundaries
- Independent read-only review of the alleged telemetry output lifetime race between
  `engine_release_fabric` and `run_step`.
- Allowed inputs only: `telemetry-kernels/` and `reference-v8/control-plane/` source.
- Writable destination only: `work/d100/` in this worktree. No input edits.
- CPU only, assigned core 3 (`taskset -c 3`); no devices, network, HIP, Cargo, other
  agents, global edits, signoffs, commits, or deployments.

## Claim under test
`SpecTelemetry::state_`/`OutputSink` is unsynchronized. `engine_release_fabric`
(`telemetry-kernels/runtime/src/engine.cpp:1561-1586`) calls
`emit_drain_queued(...)` and `stop_output()`; `run_step`
(`engine.cpp:2116-2187`) calls `begin_step`, `finalize_step_queued`,
`maybe_emit_periodic_queued`, and indirect telemetry through `forward_execute`.
If those two paths can run concurrently for the same `Engine`, the sink can be
stopped while a step still writes/finalizes it.

## Current path and cost
- `run_step` holds `step_mu` for the whole step and acquires `fabric_mu` only for
  broadcast + `execute_and_clear_images` (`engine.cpp:2144-2174`). Its final
  `finalize_step_queued`/`maybe_emit_periodic_queued` calls happen after releasing
  `fabric_mu`, while `step_mu` is still held (`engine.cpp:2176-2184`).
- `engine_release_fabric` takes no `step_mu`. On healthy rank 0 it takes `fabric_mu`
  only for `kCmdShutdown`, then calls `workspace_free`, then drains and stops output.
  `fabric_mu` therefore does not cover the step's post-`fabric_mu` telemetry tail.
- `OutputSink::submit` and `OutputSink::stop` mutate/read `fd`, `active`, and counters
  without a lock (`spec_telemetry.hpp:1029-1190`). A real overlap would be a data race
  and could send on a closed/reused descriptor or corrupt the final diagnostic ledger.
- `hm_engine_destroy` is the only caller of `engine_release_fabric`
  (`engine.cpp:2600-2607`); it deletes the `Engine` only if release returns true.
- Concrete Rust driver: all engine calls are dispatched to one `halomesh-engine`
  thread (`reference-v8/control-plane/src/ffi.rs:1907-1950, 2130-2166, 2673-2710`);
  `FfiBackend::drop` shuts the queue, joins that thread, then calls `destroy`
  (`ffi.rs:1914-1949`). `is_available` calls only lock-free `hm_engine_health`.
  Open-failure paths call `destroy` before any step worker exists (`ffi.rs:5210-5287`).
  `LiveRuntimeBackend` drops `inner` before `_lib`. `main.rs:562-596` drains the
  Tokio runtime and drops the owner before waiting on the drop signal.
- Concrete C++ worker path: `worker_config.hpp:49-135` creates, connects, runs one
  loop, then destroys sequentially on one thread.

## Work to remove
- Remove the assumption that the existence of `fabric_mu` serializes all telemetry
  output with `engine_release_fabric`; it does not cover the step tail.
- Do not add a lock or patch merely to defend an unsupported concurrent-destroy
  ordering. A patch is produced only if an admissible caller/contract ordering
  actually lets `engine_release_fabric` overlap `run_step`.

## Ranked hypotheses / falsifiable predictions
1. **H1 — serialization suffices (likely):** Rust worker join, open-failure ordering,
   self-drop skip, and single-threaded C++ worker prevent overlap in every admissible
   ordering. Model must show no reachable overlap; negative mutant removing join must
   expose one.
2. **H2 — failure-path gap:** a failure ordering (panic/fatal shutdown, queue close,
   failed open, failed `workspace_free`) breaks the join/order guarantee. Model must
   produce a concrete admissible trace where release overlaps step.
3. **H3 — C API permits concurrent destroy/step:** despite no in-tree caller doing it,
   the public ABI contract allows calling `hm_engine_destroy` concurrently with
   `hm_engine_step_batch`. Model of engine locks must then show the post-`fabric_mu`
   telemetry tail race; however this would also race `workspace_free` and Engine
   deletion, so a telemetry-only lock would not make the usage valid.

## Assumptions
- `std::mutex` is non-recursive; lock order in current code is `step_mu -> fabric_mu`.
- C object lifetime requires no API call, including destroy, to overlap another call on
  the same handle unless explicitly documented; only `hm_engine_health` is documented
  as a lock-free concurrent probe.
- `FfiBackend::drop` runs only when the last `Arc` is gone; `Drop`'s self-thread branch
  skips destroy rather than racing it.
- `engine_release_fabric` returning false is a real failure path: telemetry is already
  stopped, Engine/RDMA are intentionally retained, and `hm_engine_destroy` returns.

## Conditional opportunity and counterargument
- Opportunity (only if H2/H3 confirmed): a minimal `engine.cpp`-only change could put
  telemetry drain/stop and `workspace_free` under the existing `step_mu`, preserving
  the existing lock order and error-visible drain/stop. Counterargument: holding
  `step_mu` can block teardown on a wedged step; if H3 were truly supported, a
  telemetry lock would still leave `workspace_free`/`delete` racing a concurrent
  caller. The correct fix for H3 would be an ABI lifetime contract/refcount change,
  not an engine.cpp-only lock.
- If H1 holds, the correct action is no engine.cpp delta.

## Minimal disproof / exactness
- Disproof of H1: any concrete in-tree caller ordering where `hm_engine_destroy`
  reaches `engine_release_fabric` while `run_step` is still executing, or a C ABI
  statement that promises concurrent destroy safety.
- Exactness: finite-state BFS over encoded admissible orderings using the source
  synchronization rules; no timing, floating-point, or hardware assumption. Lock-order
  graph checked for cycles, with deliberate cycle negative control.
- All claims are structural; no simulation is presented as hardware speed.

## Independent validation and control plan
- Build one CPU-only C++ finite-state test (`reproducer/lifecycle_fsm.cpp`) that:
  1. exhaustively checks the admissible Rust/C++ lifecycle model for overlap;
  2. checks the engine mutex wait-for graph for cycles;
  3. runs negative mutants: remove join -> must find overlap; permit concurrent
     destroy/step with existing locks -> must find telemetry-tail overlap; add reverse
     lock edge `fabric_mu -> step_mu` -> must find deadlock cycle.
- Run with `g++ -std=c++20 -O2 -Wall -Wextra -Werror`, `taskset -c 3`, `ulimit -f 16384`,
  bounded output. Also build a small real-header timing control only if needed to show
  the sink is unsynchronized under a non-admissible overlap.
- Future isolated hardware protocol: none required for this lifetime verdict; if a
  runtime integration test is later wanted, use a CPU mock step/destroy harness, not
  devices or HIP. Retention: keep source/reproducer/REPORT.md; delete binaries/logs.

## Deliverables
- `work/d100/PLAN.md`
- `work/d100/reproducer/lifecycle_fsm.cpp` (+ run script)
- `work/d100/REPORT.md` with exact commands, checksums, relative paths, confidence, and
  disproof; isolated `engine.cpp` delta only if a fault is confirmed.
