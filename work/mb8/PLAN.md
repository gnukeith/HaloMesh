# PLAN — mb8 (Department B implementation owner · cohort finish reserve)

Scope: an **isolated patch to the real engine loop** in H (`reference-v8/control-plane/src/ffi.rs`,
pinned sha256 `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334`) plus a **separate
[Local workflow details omitted.]
network, no edits to any input or to the worktree source. The coordinator compiles independently.
Nothing here is a speed claim.

Inputs (read-only): H = reference-v8/control-plane, V = reference-v8/kernels,
compare-v1/{mb7, mb7-replay, cold-v2, a141, d155}. Lock 11, one job, no build.

## 1. Current full path / cost (traced from source)

`EngineWorker::run` (H ffi.rs:4513-4730) admits jobs (`admit_pending`, ffi.rs:3464-3766, which stamps
`progress_at = lease.admitted_at` at 3501/3731), then dispatches exactly one of three shapes:

* pure prefill -> `run_prefill_batch` (ffi.rs:4277-4448): **one prefill slot**, no progress check,
  no deadline check, chunk = `min(remaining, solo_prefill_chunk)`.
* prefill + decode -> `run_mixed_batch` (ffi.rs:4038-4275): **one prefill slot** + n decode slots,
  gated by `MixedBudget::grant` (scheduler.rs:737-790).
* decode only -> `run_decode_batch` (ffi.rs:3858-3949).

The cold-cohort refusal is a *transition* defect, not a selection defect: the instant any sequence
sets `prefill_done` it becomes a decoder, `has_decode && has_prefill` routes every remaining cold
prefill into `run_mixed_batch`, and `adaptive_chunk`/`MixedBudget::grant` refuse it
(`limit = step.min(MIXED_GAP - age)` with `age` = the whole solo phase; plus the floor precheck
`minimum * 400 + 2 * extra > 10 s` with the un-warmed 70.4 ms decode estimate). cold-v2/cohort.rs
asserts 1 completion and 7 terminal refusals; mb7-replay/rows-1.txt reproduces it for all four
controls, with 107 pure grants instead of 100 — **0 fewer refusals and 7 x 4096 rows of lost work**.

## 2. Work to remove

Nothing is removed from any input. The patch changes three *decisions* inside the pure regime only:
whether a completing chunk may be dispatched now, whether a completed sequence joins the decoder set
now, and when a held cohort is released. Chunk sizing, staging, slot limits, cancellation, YOCO,
resume, leases, the mixed gate, the decode floor and every refusal stay byte-identical. The shipped
chunk expression is extracted into one helper so the reserve and the dispatch cannot diverge.

## 3. Assumptions (each flagged in the artifact)

A1. "Cold" = `total >= COLD_PREFILL` (409,600), the same predicate `oldest_cold` already uses.
A2. The reserve applies only in the pure regime (`!has_decode`); a decoder keeps the shipped dispatch.
A3. `prefill_done` is deferred, never forged: the engine call, the slot, the flags and the emitted
    token are exactly the shipped ones; only the decoder-set membership is delayed.
A4. Costs stay parameters. The fixture injects EMA values and lease ages and asserts *structure*
    (who is granted, what is refused, what is emitted), never a rate.
A5. `sample_row` seeds with `step_id` (V forward.cpp:550-556), so any reordering changes the
    sampled realisation while the greedy argmax path is untouched. This is a cost, not a claim.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: hold every cold sequence's final chunk until the admitted cohort has no prompt rows
left, so no cold prefill ever meets the mixed gate with a stale clock; then release the cohort into
one decode batch. In the cold-v2 shape that is 800 pure grants, 8 x 8192 commits and **0 refusals**
instead of 100 grants, 1 stream and 7 refusals.

Counterargument (must stay visible): this is a *service trade*, not a free win. The first token of
the whole cohort moves from pure step 100 to pure step 800; the pure path enforces no 250 ms
progress rule, so the patch widens a pre-existing hole from 100 to 800 steps; a non-cold arrival or
any decoder releases the hold and the remaining cold sequences are refused exactly as in the
reference, after consuming rows the reference would never have spent. A single joint step that
finishes all eight at once is **not** available: see section 5.

## 5. Minimal disproof

1. The patch must apply cleanly to the pinned `src/ffi.rs` (`git apply --check`, no fuzz).
2. Real-loop fixture: 8 simultaneous cold sequences — if any admitted cold sequence is refused, or
   if any dispatched prefill differs from the shipped (pos, count, flags) sequence for that
   sequence, the reserve is refuted.
3. Negative controls in the same fixture: a non-cold admission must leave the shipped dispatch
   untouched (all-loss); a truncated observation must produce no deadline refusal (censored); a
   cancellation plus re-entry must still cancel and re-admit; the mixed gate's warm-age grid must
   still return `[51, 51, 50, 16, None, None]`.
4. Executable condition for the joint single-step finish: `HeadRows` gathers every emitting row of a
   plan and `head_chunk` projects them together, so `head_rows` changes from 1 to M and the
   projection switches from the M=1 GEMV entry to the GEMM entry. `model.py` evaluates that
   predicate; if it ever returns false for a joint finish, the joint call is not provably equivalent.

## 6. Exactness

No arithmetic changes. No floating point added. Chunk sizes, `token_count as u16`, ring counts,
`pos` range checks, `HM_STEP_FLAG_FIRST_PREFILL`/`LAST_CHUNK`/`EMIT`, YOCO `late_flags`, the
mixed gate's integer `MixedBudget` and `DecodeWindow` are untouched. Every engine call the patched
loop makes is byte-identical to a call the shipped loop makes for the same sequence.

## 7. Independent validation

Coordinator-side: `cargo build --release`, `cargo test`, `cargo fmt --check`,
`cargo clippy --all-targets -- -D warnings` on a private copy with both patches applied, plus the
existing pure-prefill assertions in `tests/live_components.rs` and the `ffi.rs` unit tests. This lane
compiles nothing; `model.py` is the only executable evidence produced here.

## 8. Future isolated hardware protocol (not run here)

Dev machine, real engine, fresh process: 8 x 409,600 cold requests; record arrival, reservation,
admission, first grant, last grant, first token and completion per sequence, plus measured step
durations, with and without the patch. Compare refusal count, first-token step and the rolling
delivery floor. No cluster, no deployment.

## 9. Retention and fallback

Fallback is a one-hunk revert of the three call sites (selection, deferred completion, release); the
helpers then become dead code and must be deleted with them. If the coordinator's build or any
existing test fails, revert and report — the patch is additive and touches no other file.
