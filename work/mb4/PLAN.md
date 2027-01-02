# mb4 PLAN — explicit per-group admission on the V full-packet dspine2 path

Scope: one candidate, source level, on V (= `review/reference-v8/kernels`, byte-identical to
`cycle/pinned/y12/base` for every file touched). Private copy under `scratch/src`; inputs are never
edited; nothing is committed; no HIP, Cargo, network, device or agent use. Core 4, one job, lock
`cycle/limits/4`.

## 1. Current full path and cost (read from source, not assumed)

One *group* is one `dspine2_draft_batch` call: up to `kDspine2Slots` (16) slots, `rows() = size *
kDspine2Rows` (8), formed in `run_drafts_budgeted` (spec.cpp) by splitting a `DraftBatch` into a
greedy pass and a sampled pass, 16 slots per group. Both dispatch paths funnel through it:

* eager: `propose_batch` (forward.cpp:3036) -> `plan_drafts(defer_step=0)` -> `run_drafts_budgeted`.
* deferred: `propose_batch` with `defer_step=step` only records offers; `resolve_drafts`
  (forward.cpp:2772) groups the surviving offers by `offer.step` and calls `run_drafts_budgeted`
  once per offer step with a shared budget.

Inside a group the collectives are: 2 entry AllReduces, 3 stages of attention/spine/MoE reductions,
the Pass-1 full-packet allgather (`allgather_equal_bytes`, `rows*1024*8` B per rank = 131072 B at
bs=2), then per tail step one AllReduce, one FP32 score reduction and one 96-byte inline agreement
(`dspine2_agree_error_and_payload`), then the hybrid suffix exchange. No group-level agreement
exists: the group shape is whatever each rank built locally.

What the transport can and cannot do (read in `transport/src/rdma_fabric.cpp`):

* `exchange_inline` is a blocking 3-way rendezvous on a consecutive per-engine sequence and a
  *fixed length* (`hm_rdma_inline_ready` requires `mailbox_len == byte_len`); a missing peer ends in
  `set_fatal(..., RDMA_TIMEOUT)` after `collective_timeout_ns` (default 20 ms).
* `hm_rdma_allgather_bytes` validates only the *local* geometry; the receiver later rejects a
  chunk whose `byte_len` differs from its own expectation (`validate_chunk` -> TAG_MISMATCH -> fatal).

So a shape or participation mismatch is detected, but only *after* the peers have posted: the
transport cannot keep a peer out of a group. That is the gap this candidate closes.

## 2. Work removed / added

Removed: nothing on the hot path. Added: one admission record per group, published before any group
work, plus one terminal record per scope. Two rounds per group: a fixed 96-byte header on the
existing inline exchange, then the exact per-slot body on the existing equal-byte allgather whose
length the header round already agreed. No new primitive, no allocation, no digest.

The record is compared word for word (`memcmp`), never through a hash: header 24 words, body 20
words per slot in group order (seq_id, slot, pos, anchor, count, previous/picks presence, per-slot
draft cap, temperature/top_p bits, top_k, seed, max_tokens, eos, flags, pending_draft_count,
processed, emitted, suffix_hit/backed_off/finished/active/dfly_prev_valid). Header also carries the
scope identity (step, phase, ordinal, kind, status) and the live config that selects code paths
(suffix_limit, suffix_min, min_cum_prob bits, adaptive, rdma_zero_copy, pipe, tier1_fusions,
dspine2_k, spec_multi_k, spec_max_active, and the three head-shard predicates used by
`compact_cand`). The head shard geometry itself is deliberately excluded: it is rank-local by
design, only its path-selection predicates must agree.

## 3. Assumptions

A1 every rank runs the same binary and the same scope sequence (eager vs deferred is a config
decision taken above the gate); A2 a rank that can post does post — a rank that cannot (crash,
disconnected fabric, mixed revision that changes control flow) is outside the enforceable set and
ends in the existing transport timeout; A3 group composition is meant to be rank-symmetric (it must
be, or today's collectives would desynchronise).

## 4. Conditional end-to-end opportunity and counterargument

The gate adds no speed. Its value is that a decline becomes unanimous *before* entry, so a
divergent rank cannot leave two peers inside a group collective or let one rank return success
while the others work. Counterargument: it adds 2 rounds per group and one per scope on the
critical path of every draft step, i.e. a TTFT and decode cost for a property that today's
transport already enforces late, at the price of a fatal fabric. The candidate is therefore worth
keeping only if (a) the framing cost is negligible against the group's own traffic and (b) it
removes a class of asymmetric outcomes rather than only converting hangs into clean errors. Both are
measured here in bytes and rounds; no timing is claimed.

## 5. Minimal disproof

A host harness that compiles the *real* extracted `propose_batch`, `resolve_drafts`,
`run_drafts_budgeted`, `plan_drafts`, `pack_drafts`, `allocate_drafts`, `ngram_draft*`,
`batch_draft_counts` and the new gate header against a 3-rank fixture and a transport model that
reproduces the two properties above (same length + consecutive sequence, fatal on timeout or
length mismatch). Checks, per step and per rank: (I1) all ranks return the same status, (I2) no rank
entered a group unless all three records at that ordinal were identical, error-free group records,
(I3) entered group sets are identical, (I4) equal record counts. If the baseline arm already
satisfies I1-I4 on every fault, the gate is unnecessary and the candidate is rejected.

## 6. Exactness

No token, weight, kernel or sampler path changes. The gate only reads state and returns a decision;
the group's own computation is byte-identical (the harness compares the tokens each rank's shim
produced, and the Pass-1 packet length from the real formula).

## 7. Independent validation

Two compilers (g++ and clang++) on identical sources and flags, logs compared byte for byte; source
checksums for every extracted file; a baseline arm (unpatched V) and five source mutations of the
candidate (digest compare, no terminal record, stale record, no order words, status-only compare)
that must each fail a specific check.

## 8. Future isolated hardware protocol (not run here)

On three nodes with the real fabric: repeat the fault matrix with a real `exchange_inline` and
`allgather_equal_bytes`, measure the added round-trip latency per group at bs=2/8/16 and the
end-to-end effect on TTFT and decode tok/s with the gate on and off. Only then can the cost side of
the four-dimensional contract be stated.

## 9. Retention and fallback

Keep if I1-I4 hold on every fault where the baseline fails at least one, and the framing cost stays
under 1% of the group's own Pass-1 traffic. Fallback: `gate == nullptr` (the parameter default)
restores today's behaviour exactly; the baseline arm is that code path.
