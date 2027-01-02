# mb4 REPORT — explicit per-group admission on the V full-packet dspine2 path

Critical · candidate vs baseline · coordinator · L1 math + L2 source-bound simulation + L3 host
dispatch over a modelled transport. No hardware, no model, no network, no device, no timing.
Original comparison arm: clean V (`review/reference-v8/kernels`, byte-identical to
`cycle/pinned/y12/base` for every file touched). Strongest qualified reference for the group
shape question: `compare-v1/agreement` (host barrier gate) and `compare-v1/d127` (96-byte shape
guard challenger). Neither is a long-session hardware reference; none exists.

## Decision

Keep the gate as a candidate, not as a merge. On the 15-step two-lane control and 18 fault
families in both dispatch paths it turns every divergence the baseline lets through into one
unanimous decline **before** any group work, at a framing cost of 448 B per rank per step at two
slots (0.34% of the group's own Pass-1 packet) and two extra rendezvous per group. It cannot stop
a rank that never posts: that case still ends in the transport's fatal timeout, but with no rank
inside a group. Nothing here measures speed, TTFT or decode.

## Replay

    cd work/mb4 && ./run.sh          # all seven arms, g++ and clang++, one core, lock 4

`run.sh` verifies the pinned Y12 manifest and records the V checksums, extracts the real
functions with `extract.py`, compiles each arm twice and compares the two logs byte for byte,
then writes `manifest.sha256`. Every arm reports `checks_failed=0` and identical g++/clang++
logs. Peak RSS 44 MiB, wall time under one second per arm.

## What the candidate is

`candidate.patch` (509 lines) adds `runtime/src/dspine2_group_gate.hpp` and threads one scope
object through `propose_batch`, `resolve_drafts` and `run_drafts_budgeted` in
`runtime/src/spec.cpp`, plus one forward declaration and one default argument in
`runtime/src/runtime_internal.hpp`. It applies cleanly to V and to the Y12 full-packet
candidate (`patch -p1 --dry-run`, both OK). No token, weight, kernel, sampler or wire length
changes; `dspine2_draft_batch` is untouched.

Before each group every rank publishes one record: a fixed 96-byte header on the existing inline
exchange (magic, kind, status, ordinal, step, phase, runner kind, world size, bs, rows, greedy,
max_count, active streams, the four budget fields, suffix_limit, suffix_min, min_cum_prob bits,
the config bits that select code paths, the three head-shard predicates, body word count), then
the exact per-slot body on the existing equal-byte allgather whose length the header round already
agreed. Every rank compares all three records with `memcmp` and takes the same decision. The
head shard range is deliberately excluded: it is rank-local by design, only its path-selection
predicates must agree. Every exit from a scope publishes exactly one record at the current
ordinal, and a sealed gate answers later calls with the agreed status.

## What the control had to prove

The harness recompiles the real `propose_batch`, `resolve_drafts`, `run_drafts_budgeted`,
`plan_drafts`, `pack_drafts`, `allocate_drafts`, `ngram_draft*`, `TokenHistory`,
`batch_draft_counts`, `dspine2_update_greedy_active`, `dspine2_stream_min_cum_prob` and the
Pass-1 packet length formula, with only the engine type renamed. The transport is a model of what
`transport/src/rdma_fabric.cpp` does: an inline exchange needs every live peer on the same
consecutive sequence with the same length; an equal-byte allgather rejects a received length that
differs from the receiver's expectation; a missing or desynchronised peer ends in a fatal fabric.
The decision is recomputed from the observed records, independently of the gate code, and the
published descriptor is compared with the group that actually ran.

Baseline (unpatched V), 34 cases, 19 of them broken:

* **7 cases diverge silently and every rank reports success** (`status=0/0/0`, `entered=1/1/1`,
  descriptors differ): a changed sampler seed, a changed step id, a permuted request order and
  two rounding-mode splits. No error, no fatal, different drafts.
* **8 cases put two ranks inside a group the third rank declined** (`entered=1/1/0`,
  `fatal=1`): an inconsistent predecessor, a cancelled sequence, a missing peer, a suffix-limit
  change. The peers block in the group collective until the transport gives up.
* **2 cases enter on all three ranks with different packet lengths** (`fatal=1`): a sampler mode
  change moves a slot into the other greedy class.
* **2 cases return different statuses without any transport error**: a rank that fails inside the
  group while its peers return success.

Candidate, same cases: every divergence declines unanimously (`status=9/9/9`) with zero group
entries. A rank that fails *inside* a group is agreed at the next ordinal, so its peers do not
enter a further group. A rank with no work publishes its terminal record, so its peers decline
instead of working alone. All-empty and two-group scopes stay clean. The crafted digest collision
below is declined.

## The 15-step control and the cost of framing

History `222231122321212`, two lanes, k=2, cap=3, adaptive, threshold 0.30, run in both
configurations (suffix 128 = deferred offers + `resolve_drafts`; suffix 0 = eager
`propose_batch`). Framing measured from the modelled wire, per rank per step:

| shape | gate rounds | gate bytes | group Pass-1 bytes | framing share |
|---|---|---|---|---|
| 2 slots, 1 group | 4 | 448 | 131072 | 0.34% |
| 8 slots, 1 group | 4 | 928 | 524288 | 0.18% |
| 2 groups of 1 slot each | 6 | 544 | 131072 | 0.42% |

Header 96 B = `HM_RDMA_INLINE_MAX_BYTES`; body 80 B per slot; two rendezvous per group (one
inline, one equal-byte allgather) and one per scope. A group contains roughly twenty collective
sites (`dspine2.cpp` 1549, 1585, 1608, the three stage attentions, the two spine hops, the MoE
reductions, the Pass-1 allgather, the slot-0 agreement, one AllReduce + score reduction +
agreement per tail step, the hybrid exchange), several of them overlapped through
`OutputReduction`'s deferred path, so the share of *serialised* latency cannot be stated here.

## Negative controls (source mutations of the candidate, each must fail)

* **digest** — the exact comparisons replaced by the 64-bit FNV-1a word digest that
  `dspine2_hybrid_suffix_extend` already uses. A birthday search over 2^20 candidate seeds finds
  a pair whose two adjacent seed words collide (`digest0 == digest2`, descriptors differ in
  exactly words 11 and 12). The digest gate **admits** it: all three ranks enter and return
  success with different sampler seeds. The exact gate declines the same input. This is why the
  record is compared, not hashed.
* **noterminal** — the terminal record removed: a rank with no work returns OK while its peers
  block in the gate and the fabric goes fatal.
* **stale** — the per-slot descriptor built once per scope: the published record no longer
  describes the group that ran.
* **noorder** — ordinal, step and phase words zeroed: a step-id divergence is admitted.
* **ready** — status-only comparison (the agreement study's "ready bit"): a seed divergence is
  admitted.

## First failure the existing transport cannot prevent

`silent` (a rank that declines without publishing): in the candidate the two live ranks publish
their gate record, wait, and end `HM_ENGINE_E_RDMA` with the fabric fatal and **zero** group
entries; in the baseline the same fault leaves them **inside** a group (`entered=1/1/0`,
`fatal=1`). So the transport cannot keep a peer out of a group — it only reports the mismatch
after entry — and no amount of gate logic can bound the wait for a rank that never posts. That is
the enforceable contract: no rank enters a group unless all three published an identical,
error-free, same-ordinal group record.

## Conditions, limits and what is not established

* Evidence is L1/L2/L3. Nothing here is a speed, TTFT or decode result; the four-dimensional
  contract cannot be filled without hardware.
* The transport is modelled, not real RDMA; the group's internal collectives are modelled as one
  equal-byte allgather per group.
* A decline after entry (device or HIP failure inside a group) is agreed only at the next ordinal.
* A custom `DraftRunner` contributes no per-group record; the production call site
  (`forward.cpp:2772`) uses the default runner.
* A config divergence that changes *which* scopes run (eager vs deferred) sits above the gate and
  is caught only by the transport.
* The gate is inert without a connected fabric and for non-dspine2 drafters, so single-node
  behaviour is unchanged.
* `plan_drafts` can in principle give rank 0 a group the workers skip
  (`e.cfg.rank && s->external_source`, spec.cpp:1161); the gate turns that into an agreed
  decline instead of a desynchronised collective. Unverified on the real engine.
* `dspine2_hybrid_suffix_extend` still compares its produced tokens through a 64-bit FNV-1a
  digest; this candidate does not touch it.

## Retention, fallback and next consumer

Retain as a candidate if the coordinator wants the asymmetric-outcome class closed; the fallback
is the default `gate == nullptr`, which is exactly the baseline arm. Next named consumer: the
coordinator, to decide (a) whether a per-group preflight status should also cover device and
resource checks, (b) whether the hybrid token digest should become an exact exchange, and (c)
whether the descriptor should extend to custom runners. A hardware protocol is required before
any cost claim: repeat the fault matrix on three nodes with the real fabric and measure the added
round-trip per group at 2, 8 and 16 slots against TTFT and decode.

## Artifacts

`PLAN.md`, `candidate.patch`, `dspine2_group_gate.hpp` (in `scratch/src/runtime/src/`),
`extract.py`, `gate_host.cpp`, `run.sh`, `results.txt`, `results-<arm>-{g++,clang++}.txt`,
`manifest.sha256`. Inputs were never edited; nothing was committed.
