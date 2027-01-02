# D325 PLAN — worker agreement before and after the final collective

Owner `work/d325` (isolated checkout), lock/core 8, one job, CPU host only.
Q = `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1`.
Read-only inputs: `Q/{d269,d305,p10}`, `cycle/pinned/{mb4,y21,y23}`,
`V=/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels/{runtime/src,transport}`.
No network, hardware, deployment, approvals, messages, delegation or commits.

## Decision / hypothesis

The pinned y23 one-phase gate (`dspine2_group_gate.hpp`) proves only that the
three published records are byte-equal when every rank's `allgather_equal_bytes`
returns OK. Real transport (`collectives.cpp:720-735`,
`rdma_fabric.cpp:4262-4356,4662-4996`) can return a non-OK status on one rank
while the same bytes were already delivered to peers, can deliver DMA completion
after a rank's deadline, can abort or time out a launch, and latches
`fatal_status` per rank only. The terminal gate is called *after* group work and,
in the deferred production path, `resolve_drafts` returns before target
verification/callbacks; `propose_batch`'s terminal gate runs *after* callbacks
(`forward.cpp:2732-2752,2772,3036-3039,3295-3322,3407`). Hypothesis: a
one-sided transport return at the gate or at the final collective leaves peers
committed/callback-delivered while the failing rank is not, or leaves transport
sequence/fatal state divergent on the next step. That red cannot be repaired by
narrower packing; if callbacks/commits diverge, it requires a gateway/worker
protocol change (commit/ack after the final collective or worker-health
propagation), not only a gate record change.

Rival: every injected fault is fail-stop symmetric (all ranks see the same
non-OK status before any callback/commit), so the gate is sufficient and no
protocol change is required.

## Minimal falsifier

Any scenario where, at the same step and before any callback, rank statuses,
gate decisions/ordinals, group entry work, local committed state (`state_hash`,
`processed`, `emitted`) or rank-0 external callback count differ across ranks,
or where a rank returns OK and enters the next step while another rank is
fatal/error; OR any injected fault that stays symmetric fail-stop with no
callback/commit divergence. The first divergence is recorded by collective
ordinal/sequence, channel, status and delivered-data bit.

## Controls that must stay intact

* Clean original (`y21`, no gate) deferred 2-step: `0/0/0`, equal callbacks/state.
* Known original failure preserved: `0/0/9` (`entries=1/1/0`) on the `y21`
  out-of-order eager control (and/or UUN rounding control).
* Mismatch control: clean transport with rank-2 anchor mismatch -> gated arms
  `9/9/9`, `entries=0/0/0`, callbacks 0; original arm records its own outcome.
* Empty group (all ranks empty, and mixed empty/terminal vs group): gated
  `9/9/9`, no work, no ordinal advance, no callbacks.
* Launch timeout: bounded symmetric fail-stop (no callbacks/commits).
* Faults before the terminal gate are expected to be caught by the terminal
  gate if it is clean; faults at the terminal gate itself and after callbacks
  are the discriminator.

## Injection matrix (three-rank host, source-anchored)

Transport model mirrors real ordering: separate allgather (`next_seq`) and
inline (`next_inline_seq`) sequences per rank, per-rank `fatal_status` latch,
payload delivered only when ready, deadline checked after poll/ready as in
`wait_links` (`rdma_fabric.cpp:966-982`). Injected at semantic call kinds:

1. `asym_after_data` at gate group admission, packet, inner agreement, hybrid,
   resolve-terminal gate, propose-terminal gate (rank 2; peers OK, data present).
2. `late_dma` (rank 2 sees peer data after deadline; peers complete) at gate
   group/terminal and hybrid.
3. `abort` before/after data at gate group/terminal.
4. `launch_timeout` before data at gate group/terminal.
5. `empty_group` direct production gate call and integrated terminal-vs-group.
6. `next_step_retry`: repeat clean step after each red fault, record transport
   sequence/fatal/status/callback divergence.

Arms: `orig` = pinned y21 (no gate), `mb4` = pinned mb4 (two-phase gate),
`y23` = pinned y23 (one-phase gate + exact hybrid). Our copy of the extracted
gate fixes the real-type expression at y23/mb4 gate line 84:
`uint32_t(bool(e.w.dspine2))`; the harness uses a `std::unique_ptr` member like
real `ModelWeights::dspine2` and includes a compile-fail check for the unfixed
expression.

## Deliverable

`PLAN.md`, `REPORT.md`, source-bound `extract.py`, `caller.hpp`, `d325.cpp`,
`run.sh`, raw `results.txt`/per-arm logs, `inputs.sha256`, `manifest.sha256`.
Every claim is L3 host synthetic only; no device, RDMA hardware, weights,
model parity, TTFT or decode speed is claimed. Next named test: run the same
injections against real `hm_rdma_allgather_bytes`/`hm_rdma_engine_exchange_inline`
on the isolated three-node fabric with injected completion/deadline skew.
