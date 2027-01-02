# PLAN — mb7 (Department B implementation owner · isolated Rust patch for the actual loop)

Scope: a **small, isolated patch to the real engine loop** in H (`reference-v8/control-plane/src/ffi.rs`,
pinned sha256 `f4f33493…aa334`) plus a **separate real-loop Rust test**. Output: `work/mb7` only.
[Local workflow details omitted.]
The coordinator compiles independently. Nothing here is a speed claim.

Inputs (read-only): H = reference-v8/control-plane, V = reference-v8/kernels,
compare-v1/{cold-v1, cold-v2, mb6}. Core 5 lock; one job; no build.

## 1. Current full path / cost (traced from source)

Request -> `Scheduler::submit_async_with_prefix_hints` (H scheduler.rs) plans a chunk, `admit_sequences`,
builds `AdmissionLease` (`admitted_at = Instant::now()`), reserves KV, pushes onto the FFI `JobQueue`.
`EngineWorker::run` (H ffi.rs:4707-4727 dispatch) pops into `active` while
`active.len() < max_batch_seqs` and dispatches:

* decode+prefill -> `run_mixed_batch` (slot 0 prefills, slots `1..1+n` decode)
* decode only -> `run_decode_batch`
* prefill only -> `run_prefill_batch` (one prefill slot per step, ring 8192, solo chunk 4096)

Two properties of the shipped pure path drive the cold-cohort refusal cascade
(mb6 S1: 1 completes, 7 terminally rejected; cold-v1/cold-v2 reproduce it):

1. **Selection monopoly.** `choose_prefill(active, cursor, has_decode=false, None)` sorts
   `(seq.prefill_offset == 0, remaining)`, and `false < true`, so a sequence that already holds a
   grant beats every sequence that has none. One 409,600-token prompt takes all 100 pure steps
   (cold-v2 asserts exactly that: 100 grants, all to the leader).
2. **No pure-prefill progress accounting.** `progress_at` is stamped only in `run_mixed_batch`
   (H ffi.rs:4239). `run_prefill_batch` never stamps it, so a cohort that prefilled solo reaches the
   first mixed attempt with `age` = the whole solo phase; `adaptive_chunk` then computes
   `limit = min(step, 250 ms - age) = 0`, `MixedBudget::grant` returns `None`, and the cold sequence is
   **terminally rejected** ("mixed prefill cannot meet decode or progress deadline").

## 2. Work to remove

Nothing is removed from any input. The patch replaces two *decisions* inside `run_prefill_batch`
only: which sequence takes the pure step, and whether real progress is accounted. Chunk sizing,
staging, slot limits, cancellation, YOCO, resume, leases, the mixed gate, the decode floor and every
refusal stay byte-identical.

## 3. Assumptions (each flagged in the artifact)

A1. "Initial grant" = the first grant a sequence receives after admission (`prefill_offset == 0`).
A2. The pure regime is `!has_decode`; `full_chunk` then bounds any staged chunk by
    `solo_prefill_chunk` (the balanced-split carve-out only lowers it), so
    `remaining > solo_prefill_chunk` **proves** the candidate needs another step.
A3. Costs stay parameters. The test injects `EmaState` values and lease ages; it asserts *structure*
    (who is granted, when progress is stamped, what is refused), never a rate. Feasibility at
    synthetic costs is not measured timing.
A4. `c = 1` committed token per decode step, as H's slack arithmetic hardcodes.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: every admitted sequence gets its initial grant inside the first `n_active` pure steps
instead of after the monopolizer's ~100 steps, and every pure grant is accounted, so the mixed gate
sees honest ages instead of a manufactured whole-phase age.

Counterargument (must stay visible): this does **not** make a full-length cohort servable. After the
initial grants the shipped "finish the most advanced sequence first" order resumes, and a 4096-row
solo step cannot fit `n_pre` grants inside 250 ms at any plausible per-row cost. The tail monopoly
and the mixed-path refusal remain; the patch only stops starving admission and stops hiding progress.
mb6's necessary conditions (`m*D <= W`, `r_cap >= 16`) are untouched and still decide feasibility.

## 5. Minimal disproof

1. The patch must apply cleanly to the pinned `src/ffi.rs` (checked here with `git apply --check`).
2. Real-loop test: 8 simultaneous cold sequences — if any admitted sequence still has no grant after
   `n_active` pure steps, the interleave is refuted.
3. Negative controls in the same test: a failed stage, an exhausted step id and a failed engine step
   must leave `progress_at` and `prefill_offset` untouched; a stale age must still be refused by the
   mixed gate. If any of those pass, the patch is loosening something and is refuted.

## 6. Exactness

No arithmetic changes. No floating point added. Chunk sizes, `token_count as u16`, ring counts,
`pos` range checks, `HM_STEP_FLAG_FIRST_PREFILL`/`LAST_CHUNK`/`EMIT`, YOCO `late_flags` and the
mixed gate's integer `MixedBudget` are untouched.

## 7. Independent validation

Coordinator-side: `cargo build --release`, `cargo test`, `cargo fmt --check`,
`cargo clippy --all-targets -- -D warnings` on a private copy with this patch applied, plus the two
existing pure-prefill assertions in `tests/live_components.rs`. This lane compiles nothing.

## 8. Future isolated hardware protocol (not run here)

Dev machine, real engine, fresh process: 8 x 409,600 cold requests; record arrival / reservation /
admission / first grant / last grant per sequence and measured step durations. Compare the first-grant
spread and the count of mixed refusals with and without the patch. No cluster, no deployment.

## 9. Retention and fallback

Fallback is a one-hunk revert of the selection override plus a one-line removal of the stamp; both are
listed in REPORT.md. If the coordinator's build or any existing test fails, revert and report — the
patch is additive and touches no other file.
