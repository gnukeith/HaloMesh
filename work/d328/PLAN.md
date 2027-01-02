# D328 PLAN — fail-closed callback authority across ranks (pinned Y24)

Owner `work/d328` (isolated checkout), lock/core 8, one job, CPU host only.
Q = `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`.
Read-only inputs: `Q/{d325,d269,d305,p10}`,
`cycle/pinned/{mb4,y21,y23,y24}`,
`V=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/runtime/src`,
`H=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/control-plane/src`.
No network, hardware, deployment, approvals, messages, delegation or commits.

## Decision / hypothesis

D325's asymmetric final completion reproduces on pinned Y24 (real type
`std::unique_ptr<Dspine2W>` fixed at line 84). In the baseline, rank 0 returns
OK and invokes external `TokenSink::emit` callbacks while a peer fails after
data at the terminal gate (or late local verification); H (`ffi.rs`) observes
only rank-0 `hm_engine_step_batch` status, rank-0 token callbacks, and
rank-0-local `hm_engine_health` (called only on non-zero status or 500 ms
`is_available` polling), so H streams/commits tokens while the peer did not
commit.

Hypothesis: a minimal fail-closed callback authority can be built from the
existing worker completion report (workers only re-enter the existing idle
heartbeat/command exchange after `forward_execute` + `snapshot_publish` return
OK). Buffer rank-0 external callbacks during `forward_execute`; after rank 0
finishes its own step, perform one existing `kCmdHeartbeat` inline exchange
with the workers (no new worker command/message); flush buffered callbacks only
if that exchange returns OK and rank 0's step returned OK. Any rank failure
before reaching the exchange leaves no heartbeat -> rank 0 timeout/fatal and
zero callbacks.

Rival: no finite exchange can establish all-rank common knowledge under a lost
last acknowledgment; a single post-step authority round only moves the
asymmetric final-ACK window to the authority round. Discriminator: test
asymmetric failure *inside* the authority exchange and distinguish (a) client
atomicity — all ranks already committed the step before the exchange, so
flushed tokens are state-consistent on every rank — from (b) all-rank common
knowledge — rank 0 cannot know a peer latched fatal on the final ACK without an
infinite ACK regress; next step fails closed and the residual requires an
atomic commit/failure detector or idempotent client commit.

## Minimal falsifier

Any of:
1. Pinned Y24 baseline does not reproduce rank-0 OK + external callbacks while
   rank 2 returns error with divergent state (D325 red).
2. Candidate exposes a callback when any rank returned error before committing
   the step (including lost final ACK before flush, late DMA, group
   disagreement, rank-2 local error), or a subsequent request proceeds after a
   failed step.
3. Candidate breaks any existing negative control (clean deferred, mismatch,
   empty group, reversed slot, out-of-order eager, late local error gated
   refusal, abort/launch-timeout bounded fail-stop).
4. Candidate adds more than one extra round per step, or its clean-step cost is
   not measured/accounted.

## Cases required by dispatch

Clean controls; baseline D325 red (`asym_terminal_resolve` rank2/rank0, late DMA
terminal, late local error, group disagreement); lost last acknowledgment
before and after callback flush (authority round abort-before, asymmetric
after-data, late DMA; post-flush sink failure / next-step failure); group
disagreement; stale owner (H parked owner/key mismatch and revocation);
cancellation (before admission and in-flight); hidden state divergence and
subsequent request; exact authority round count and bytes plus per-step host
cost (median/spread, no device claim); H observation model bound to H source
lines (no Rust/Cargo build).

## Deliverable

`PLAN.md`, `REPORT.md`, source-bound `extract.py`, `caller.hpp`, `d328.cpp`,
`candidate.patch` (focused production delta vs pinned y24 candidate),
`run.sh`, raw `results-*.txt`, `inputs.sha256`, `local.sha256`,
`manifest.sha256`. Every claim is L3 host synthetic only; no device, RDMA
hardware, weights, model parity, TTFT or decode speed claim. Next named test:
integrate the callback buffer + post-step heartbeat authority into the real
worker loop and run the asymmetric-final-ACK matrix on the isolated three-node
fabric; separately add H-side cancel-before-sink-commit and stale-owner tests.
