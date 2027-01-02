# D328 REPORT — fail-closed callback authority across ranks (pinned Y24)

Critical A engineering · owner `work/d328` · lock/core 8 · L3 host synthetic only.
Decision: **D325 red reproduces on pinned Y24**. A minimal callback authority
using the existing worker idle-heartbeat completion report (rank 0 buffers
external callbacks during `forward_execute`, then does one existing
`kCmdHeartbeat` inline exchange before flushing) closes client exposure for
every fault that fails a rank before it completes the step: baseline rank 0
returned OK and delivered 6 callbacks while rank 2 failed and never committed;
candidate returns RDMA error, latches fatal, and delivers 0 callbacks. It adds
**one inline round per successful step (12 B/rank, 36 B total)**, measured host
median **+28.2 µs/step** (synthetic fixture, not device). It does **not** create
all-rank common knowledge: an asymmetric failure or late DMA *inside* the
authority exchange still leaves rank 0 flushing tokens while rank 2 latches
fatal. However, all ranks have already committed that step before entering the
authority exchange, so those flushed tokens are state-consistent (client
atomicity for committed tokens); rank 0 learns rank 2 is fatal only on the next
step, which fails closed. Another ACK would only move the same window.

## 1. Inputs, pins, reproduce

All referenced inputs were present/readable at outset and verified with
`sha256sum -c --quiet manifest.sha256`:
`Q/{d325,d269,d305,p10}`, `cycle/pinned/{mb4,y21,y23,y24}`,
`V=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/runtime/src`,
`H=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/control-plane/src`.
Y24 manifest hash: `9389fbc6239fbb561340bf4fa51899d00c69384cccef8d55d894756038d02f56`.
Y24 already contains the real-type fix `uint32_t(bool(e.w.dspine2))` at
`pinned/y24/candidate/runtime/src/dspine2_group_gate.hpp:84` (no D325 manual
fix needed). No missing inputs.

Reproduce (lock 8, core 8, ulimit, TMPDIR=this folder, g++ 16.2.1 and
clang++ 23.1.8, `-std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off -pthread`):

    cd work/d328 && bash run.sh

`run.sh` verifies all input manifests, copies pinned y24 candidate, applies
`candidate.patch` with `--fuzz=0`, extracts source-bound slices for `base` and
`cand`, builds both compilers per arm, runs under `flock -x limits/8 taskset -c
8`, diffs normalized logs (identical for g++/clang++), writes
`results-{base,cand}.txt`, then runs 31-step clean cost mode into
`cost-{base,cand}.txt`. Both arms end `failures=0`: base
`digest=3606437a7b14d42b checks=76`, cand
`digest=c7d92b1b20f74022 checks=86`.

## 2. Focused source delta (`candidate.patch`)

Applies cleanly to pinned y24 candidate (`patch -p1 --fuzz=0`, zero offset):

* `runtime/src/runtime_internal.hpp`: adds `DeferredTokenEvent` + per-step
  `Engine::deferred_callbacks`, optional `TokenSink::deferred` pointer, and
  `flush_deferred_callbacks` declaration.
* `runtime/src/forward.cpp`: `TokenSink::emit` still advances rank-local
  `emitted`/history identically on every rank, but on rank 0 with a deferred
  buffer it copies the event/text into `deferred` instead of invoking the
  external callback; adds `flush_deferred_callbacks` (invokes callbacks in
  order, clears buffer, returns `HM_ENGINE_E_PROTOCOL` on first rejection).
* `runtime/src/engine.cpp`: adds `confirm_step_completion` =
  `exchange_cmd(e, kCmdHeartbeat, 0, 0, ...)` (the existing command exchange;
  workers only re-enter their loop-top `exchange_cmd(..., idle_worker=true)`
  after `execute_and_clear_images` + `snapshot_publish` return OK). In
  `run_step`, after `execute_and_clear_images` and `snapshot_publish`, rank 0
  performs this one exchange and flushes buffered callbacks only if both
  succeeded; on any failure the buffer is cleared and rank 0 sets
  `fabric_fatal` and returns the error.

No worker protocol message, new command, or ACK-of-ACK is added. Workers keep
`cb=nullptr`, so they never buffer or invoke external callbacks. The host
fixture extracts production `dspine2_group_gate.hpp`, `propose_batch`,
`resolve_drafts`, `run_drafts_budgeted`, `dspine2_draft_batch` mock selectors/
agreement/packet/hybrid, and the patched `flush_deferred_callbacks`; the
authority exchange is modelled as the same 12-byte `kCmdHeartbeat` inline
exchange over `GateWire` with per-rank fatal latch and deadline ordering.

## 3. What H actually observes (source-traced, no Rust build)

H (`control-plane`) has no per-rank completion channel. It observes only:

* `hm_engine_step_batch` return status from **rank 0** and rank-0 token
  callbacks (`ffi.rs:1793-1863`; `batch_token_callback` emits to the sink
  immediately, has no cancel or peer-status check).
* `hm_engine_health` **rank-0-local** lock-free probe (`engine.cpp:2879-2885`:
  reads rank-0 `fabric_ready`/`fabric_fatal`). `call_engine_step`
  (`ffi.rs:2677-2704`) calls health only when status != 0; `is_available`
  (`ffi.rs:4788-4803`) polls it and `main.rs:517-536` exits on broken after a
  500 ms ticker. It never sees rank 1/2 state directly.
* `park_seq`/`parked_matches` (`ffi.rs:3134-3193,3056-3132`) store/resume only
  after `Ok` and check `scope_hash`, `owner_key_id`, `armor_enabled`, state
  hash/images. `admit_pending` (`ffi.rs:3464-3492`) rejects broken/revoked/
  cancelled jobs. Cancel is applied only at loop top (`ffi.rs:4681`), after an
  in-flight step's callbacks have already been delivered.

Consequence in baseline: rank 0 status 0 + callbacks 6 while rank 2 failed ->
H completes the request (even terminal Length in `terminal_step_then_request`)
and can park a session, `h_broken=0`, `h_health=0`; next request fails later.
Candidate: rank 0 status 4 + health 4 -> `h_broken=1`, zero callbacks; H fails
closed and rejects subsequent requests.

## 4. Controls and fault matrix (g++ == clang++; full traces in results-*)

Status/commit/cb are per rank 0/1/2; `h_cb` is callbacks delivered to H;
`h_unsafe` = `h_cb>0` while any rank did not commit or state diverged.

### Controls preserved (both arms)
* `clean_deferred` 2 steps: `0/0/0` ent `1/1/1` commits `2/2/2` cb `6/6/6`
  state_eq 1 h_cb 6; cand `auth_r=1 auth_b=36` per step, base 0.
* `out_of_order_eager`: `9/9/9` ent 0 cb 0 h_cb 0.
* `reversed_slot_eager`: `9/9/9` ent 0 cb 0 h_cb 0.
* `mismatch_anchor` (group disagreement): `9/9/9` ent 0 cb 0 h_cb 0.
* `late_local_error`: `9/9/9` ent `1/1/1` cb 0 h_cb 0.
* `empty_group_integrated`: `9/9/9` ent 0 cb 0 h_cb 0.
* `DIRECT empty-group` / `mixed-empty`: `9/9/9`, sealed `9/9/9`, rounds 1, ord
  0, events 3.
* `abort_gate_group_before_retry` / `launch_timeout_gate_group_retry`: `4/4/4`
  ent 0 cb 0 h_cb 0, step 2 stays `4/4/4`, `red=0`.

### Discriminating cases

| case | arm | status | commits | h_cb | h_st / health / broken | auth | disposition |
|---|---|---|---|---|---|---:|---|
| `asym_terminal_resolve` | base | `0/0/4` | `2/2/0` | 6 | 0/0/0 | 0 | D325 red reproduced: H gets 6 tokens, rank2 never committed, state_eq 0, h_unsafe 1 |
| `asym_terminal_resolve` | cand | `4/4/4` | `2/2/0` | 0 | 4/4/1 | calls 1, to 2 | fail-closed: no callbacks, H broken; state divergence remains internally |
| `asym_terminal_resolve_rank0` | base | `4/0/0` | `0/2/2` | 0 | 4/4/1 | 0 | no H tokens; peers commit |
| `asym_terminal_resolve_rank0` | cand | `4/4/4` | `0/2/2` | 0 | 4/4/1 | calls 1, to 2 | fail-closed |
| `asym_terminal_resolve_retry` | both | step1 red; step2 `4/4/4` | 0 | 0 | 4/4/1 | — | subsequent request fails closed; state divergence persists |
| `asym_propose_terminal_retry` | both | `4/4/4` | 0 | 0 | 4/4/1 | — | fail-stop before callbacks |
| `asym_propose_terminal_after_cb_retry` | both | step1 clean cb6/h_cb6; step2 `4/4/4` | 0 | 0 | 4/4/1 | step1 1 | previous-step callbacks equal; next step fails closed |
| `late_dma_terminal_resolve_retry` | base | `0/0/4` | `2/2/0` | 6 | 0/0/0 | 0 | red reproduced |
| `late_dma_terminal_resolve_retry` | cand | `4/4/4` | `2/2/0` | 0 | 4/4/1 | calls 1, to 2 | fail-closed |
| `authority_ack_asym_after_data` | cand | `0/0/4` | `2/2/2` | 6 | 0/0/0 | calls 1, b24 | residual final-ACK asymmetry: all ranks committed step, state_eq 1, h_unsafe 0; rank0 does not know rank2 fatal until next step (`4/4/4`, h_cb 0) |
| `authority_ack_lost_before_flush` | cand | `4/4/4` | `2/2/2` | 0 | 4/4/1 | calls 1, to 2 | lost final ACK before flush: fail-closed, loses a fully committed step |
| `authority_ack_late_dma` | cand | `0/0/4` | `2/2/2` | 6 | 0/0/0 | calls 1, to 1 | late DMA in authority exchange: same residual class; all ranks committed, tokens valid, next step fails |
| `authority_ack_launch_timeout` | cand | `4/4/4` | `2/2/2` | 0 | 4/4/1 | calls 1, to 2 | fail-closed |
| `terminal_step_then_request` | base | `0/0/4` | `2/2/0` | 6 | 0/0/0 | 0 | H sees terminal Length (terms 2) and completes despite rank2 failure; next request `4/4/4` |
| `terminal_step_then_request` | cand | `4/4/4` | `2/2/0` | 0 | 4/4/1 | calls 1, to 2 | fail-closed, no completion/park |
| `callback_reject_after_authority` | base | `9/0/0` | `1/2/2` | 1 | 9/0/0 | 0 | partial H token then error; state_eq 0 |
| `callback_reject_after_authority` | cand | `9/0/0` | `2/2/2` | 1 | 9/0/0 | 1, b36 | all ranks committed state_eq 1; H still gets 1 token then error (client partial-stream gap, not rank authority) |
| `asym_gate_group` | both | `4/4/4` | 0 | 0 | 4/4/1 | — | admission work divergence `entries=1/1/0` remains (authority does not fix wasted work) |
| `late_dma_gate_group` | both | `4/4/4` | 0 | 0 | 4/4/1 | — | same admission divergence, no callbacks |

H source-traced edge outputs (`H stale_owner ...`): parked owner mismatch is
rejected with orphan cancel and 0 callbacks; revoked owner is `KeyRevoked` with
0 callbacks; cancel before admission is rejected with 0 callbacks; cancel
in-flight still emits callbacks before the loop-top cancel at `ffi.rs:4681`.
These are L2 source-traced model assertions, not a Rust build.

## 5. Exact round, bytes, and host cost

* Clean step authority: **1 inline round**, **12 B/rank**, **36 B total**
  (`auth_r=1 auth_b=36`), no new worker message.
* `cost-base.txt` (final run): 31 clean steps (no excluded warmups), median
  **2148.3 µs**, min 2029.0, max 2821.1; isolated 12 B exchange round median
  24.1 µs (min 22.6, max 30.4).
* `cost-cand.txt` (final run): 31 clean steps, median **2158.2 µs**, min
  2094.9, max 2825.5; isolated round median 23.0 µs (min 21.4, max 48.7).
  Delta **+9.9 µs/step (~0.46%)** on this host synthetic fixture; an earlier
  identical run measured +28.2 µs (~1.36%), so the step delta is within the
  ~24 µs isolated round cost plus host noise. This includes the extra thread
  rendezvous and callback buffering, not device/fabric latency. Unfavorable
  cases (rank failure before authority) cost one model timeout (~8 ms fixture;
  production `kCmdTimeoutNs` is 5 s) and zero callbacks. No speed claim for the
  target.

## 6. Impossibility, common knowledge, and remaining gaps

* **No infinite ACK regress**: a second ACK after the authority exchange would
  have the same asymmetric-final-ACK failure window. Under lost last
  acknowledgment, finite exchanges cannot give all-rank common knowledge.
  What the single authority exchange gives is **client atomicity for committed
  tokens**: if a peer fails before committing the step, it never reaches the
  exchange and rank 0 fails closed with zero callbacks; if a peer fails *inside*
  the exchange after data, it already committed the same step state, so rank 0's
  flushed tokens match all-rank committed state (verified `commits=2/2/2`,
  `state_eq=1`, `h_unsafe=0`). What is not achieved is rank 0 knowing the peer
  latched fatal until the next step (`authority_ack_asym_after_data` step 2
  fails closed).
* **Hidden state divergence**: on pre-authority failures rank 0/1 advance
  local state while rank 2 does not (`state_eq=0`); H broken prevents
  subsequent requests, but no rollback/repair occurs. Requires restart/recovery
  or a transactional state restore; next prerequisite beyond callback
  authority.
* **Cancellation**: H checks cancel only at next loop top (`ffi.rs:4681`), so an
  in-flight step still delivers callbacks in both arms; the rank authority does
  not fix cancellation timing. Next prerequisite: H-side cancel check before
  sink emit/commit or a cancellation barrier that discards buffered callbacks.
* **Stale owner / revocation**: H already rejects parked owner mismatches and
  revoked keys at admission (`parked_matches`, `job.authorized`), but a
  mid-step revocation has no callback-flush fence; tokens already committed
  before cancel/revoke control is processed. Next prerequisite: bind callback
  flush to authorization epoch/revocation barrier.
* **Callback rejection / sink failure**: both arms expose a partial stream
  before the error (`callback_reject_after_authority`: h_cb=1 then status 9);
  candidate keeps all ranks' committed state equal, baseline does not. Whole
  client-response atomicity for streaming would require buffering the entire
  response or idempotent retry, not just per-step rank authority.
* **Admission/group work divergence**: `asym_gate_group` still runs group work
  on peers (`entries=1/1/0`) before timing out; authority prevents callbacks
  but not wasted work; needs early fatal/worker-health propagation at group
  admission.
* **Model limits**: L3 host synthetic only; no HIP/ROCm, RDMA hardware, native
  weights, model parity, tokenizer, real client, TTFT or decode tok/s. Transport
  model reproduces per-rank sequence/fatal/deadline/ready ordering and late
  observer delivery, not CQ error codes, multi-QP stripes, monitor thread or
  real 1 s/5 s timeouts. H is a source-traced C++ model, not compiled Rust.
  `late_dma` models target-rank late readiness (peers see data immediately), so
  in the authority exchange it behaves as residual final-ACK asymmetry after
  all ranks committed. Next named test for coordinator A: integrate the buffer +
  post-step heartbeat authority into the real `run_step`/worker loop and run
  this matrix on the isolated three-node fabric with injected one-sided
  post-data/timeout errors; separately add H cancel-before-sink-commit,
  revocation-epoch flush, and restart/state-recovery tests.

## 7. Artifacts and hashes

`PLAN.md`, `REPORT.md`, `candidate.patch`, `caller.hpp`, `d328.cpp`,
`extract.py`, `run.sh`, `results-{base,cand}.txt`, `cost-{base,cand}.txt`,
`inputs.sha256`, `local.sha256`, `manifest.sha256`. Commit nothing; no tracked
files changed; no inputs edited.

[Local workflow details omitted.]

`ml_redflag_scan.py --files d328.cpp caller.hpp extract.py run.sh candidate.patch`
reported 3 hits: `run.sh:23` `trap 'rm -rf -- "$b"' EXIT` **Justified** (removes
only the private `mktemp -d` build directory created in TMPDIR=this folder);
`caller.hpp:1155` deterministic synthetic seed **Justified** (D325 fixture
seed, same seed both arms, no seed selection reported); `caller.hpp:1859`
`!std::isfinite(z)` **False positive** (existing D325 production-transcribed
verify guard, not weakened). No eval/test/threshold changes, no hidden
subsets; all 31 cost steps and all matrix cases are reported.
