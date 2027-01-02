# REPORT — mb7 · Department B implementation owner · isolated Rust patch for the actual loop

Development research only. Nothing here is approved, merged, deployed or measured.
[Local workflow details omitted.]
worktree source. **This lane compiled and ran nothing**; every claim below is source-level (L1)
plus a text-level patch check. The coordinator compiles independently.

Inputs (read-only): H = `reference-v8/control-plane`, V = `reference-v8/kernels`,
`compare-v1/{cold-v1, cold-v2, mb6}`.

## 1. Decision this answers

The shipped pure-prefill path lets **one full-length prompt take every pure step** while other
admitted sequences hold no grant at all, and it **never accounts pure-prefill progress**, so the
cohort reaches the mixed gate with an age equal to the whole solo phase and is terminally refused
(mb6 S1: 1 completes, 7 rejected; cold-v1/cold-v2 reproduce it and assert it).

This patch changes exactly two decisions inside `EngineWorker::run_prefill_batch` (H `src/ffi.rs`):

1. **Selection** — when the shipped candidate provably needs another step and an admitted,
   eligible sequence has no grant yet, the step goes to the oldest such sequence
   (`initial_grant_interleave`, new helper).
2. **Accounting** — after the engine step returns success, the sequence that actually consumed
   rows gets `progress_at = Instant::now()`, exactly as `run_mixed_batch` already does.

Nothing else changes: no chunk math, no staging, no slot limits, no cancellation, no resume, no
YOCO predicate, no lease, no deadline, no floor, no refusal, no assertion, no tool check, no
default prior.

## 2. The patch

`work/mb7/mb7-loop.patch` — 3 hunks, +66/-0 lines against H `src/ffi.rs`.

* **Hunk 1** — new `fn initial_grant_interleave(&self, active, chosen, has_decode) -> Option<usize>`.
  Returns `None` (shipped order, byte-identical behaviour) whenever: a decoder exists; the ring
  staging extension is absent; the candidate already runs latency-budgeted mixed chunks
  (`prefill_mixed`); an in-progress YOCO prefill exists (it must still finish solo); the candidate
  holds no grant yet (it cannot be monopolizing); or **the candidate can finish in this step**
  (`remaining <= solo_prefill_chunk`, an upper bound on any chunk the full-chunk path stages — the
  balanced-split carve-out only lowers it, so the guard never delays a completing sequence).
  Otherwise it returns the oldest (`progress_at`, then `seq_id`) eligible sequence with
  `prefill_offset == 0`, `!prefill_done`, `terminal.is_none()`, `!prefill_yoco` and `total > 0`
  (the last one keeps the rule from handing a step to a sequence with nothing left to stage;
  the shipped order's own behaviour there is unchanged).
* **Hunk 2** — call site: `let chosen = self.initial_grant_interleave(active, chosen, has_decode).unwrap_or(chosen);`
  immediately after `choose_prefill`, before `seq_id`/`cursor`/chunk math.
* **Hunk 3** — `active[chosen].progress_at = Instant::now();` after `complete_staged_cancels()`,
  `prefill_offset` and the YOCO/last-chunk bookkeeping, i.e. **after** a successful engine step.

Fail-closed by construction: the stamp is unreachable from the four early-return paths
(`peek_step_id` exhaustion, ABI position range, staging failure, engine-step failure), and the
interleave cannot select a terminal, cancelled, YOCO or already-granted sequence.

## 3. What it does *not* do (no silent loosening, stated explicitly)

* **The tail monopoly stays.** Once every admitted sequence holds its initial grant, the shipped
  "finish the most advanced sequence first" order resumes (deliberate: it avoids round-robin TTFT
  inflation). The patch does not turn the pure phase into a round-robin.
* **No deadline is reset or relaxed.** `MIXED_GAP`, `MixedBudget`, `DecodeWindow`, the 400/10 s
  floor, `begin_step`, the mixed refusal and its message are untouched. `progress_at` advances only
  after rows were really consumed by a successful step — the same rule `run_mixed_batch` already
  applies. A refusal still consumes no engine step and still re-stamps nothing.
* **No lease, refusal, assertion or tool check is touched.** `AdmissionLease`, `tool_reserved`,
  `armor_enabled`, the dispatch gate, `debug_assert!`s and every existing test file are unmodified.
* **No default prior changed.** `LatencyBudget::default()`, `EmaState::default()`,
  `DEFAULT_SOLO_PREFILL_CHUNK` and all `halomesh_core` helpers are untouched; the test injects EMA
  values the way cold-v1 already does.

## 4. Where the source cannot honor the goals — and what this patch does instead

| # | Gap in the source | Why the patch cannot close it | Fail-closed behaviour |
|---|---|---|---|
| G1 | `run_prefill_batch` performs **no** progress-deadline check (mb6 S1 measures 100 latent violations of the 250 ms rule on 4096-row solo steps). | Adding a terminal refusal there would change shipped behaviour and risk the existing full-chunk assertion. | Not added. Ages are made honest instead, so the *existing* mixed gate enforces against real progress. |
| G2 | At `solo_prefill_chunk = 4096`, `n_pre` grants cannot fit in 250 ms: 8 sequences need `R <= 250 ms / (8 x 4096) = 7.6 us/row`. | The source's own chunk shape forbids it, and the patch must not change chunk math. | No bypass. The mixed gate still refuses, and the refusal is reported, not hidden. |
| G3 | The mixed gate's floor precheck charges every one of the 400 floor commits a minimum mixed step (mb6 §3). | Out of scope for this lane; it is a gate-arithmetic question, not a loop question. | Untouched. |
| G4 | `DecodeWindow::begin_step` clears the floor history on a non-consecutive step. | Not a scheduling lever; mb6 §10.4 forbids using it. | The patch never calls it and never touches a decode window. |
| G5 | Feasibility at synthetic costs is not timing. mb6's necessary conditions (`m*D <= W`, `r_cap >= 16`) still decide whether a cohort is servable at all. | No measurement is authorized here. | Reported as a condition, never as a speed claim. |
| G6 | An interleaved initial grant can enable YOCO for a sequence the shipped order would have served later under the mixed path. | `can_yoco` is the shipped predicate; changing it would change numerical shape. | The predicate is untouched; the wider exposure is disclosed here rather than hidden. |

## 5. Separate real-loop test

`work/mb7/mb7_loop_test.rs` (also delivered as `work/mb7/mb7-loop-test.patch`, which appends it
inside `#[cfg(test)] mod tests` of `src/ffi.rs`, after `mb7-loop.patch`). Five tests, all driving
the production `EngineWorker` methods against a synchronous mock engine:

| test | covers | discriminating assertion |
|---|---|---|
| `mb7_pure_prefill_interleaves_initial_grants` | **cold simultaneous** (8 x 409,600) | after 8 pure steps all 8 sequences hold a 4096-row initial grant in EDF order; the 9th step falls back to the shipped order; every granted sequence has `progress_at > anchor` |
| `mb7_interleave_keeps_finishing_and_yoco_prefills` | guards | a candidate that finishes in this step is not delayed; an in-progress YOCO prefill still runs solo |
| `mb7_failed_pure_steps_never_account_progress` | **failed step** (x3) | staging failure, exhausted step id and engine-step failure record **no** grant and stamp **no** progress; the engine-step failure aborts the work |
| `mb7_mixed_gate_and_stale_age_are_unchanged` | **mixed**, **stale age** | a 251 ms age is still refused with the shipped message, 0 engine steps and **no** re-stamp; a fresh age grants exactly the 51 rows H's own fixture produces |
| `mb7_cancellation_and_reentry_keep_admission_honest` | **cancellation**, **reentry** | an ungranted cancel needs no engine cancel and is never interleaved back; a touched sequence cancels through the engine; a re-entering request carries a **new** reservation anchor and is eligible again |

Negative controls live inside the tests: moving the stamp before the engine step fails
`mb7_failed_pure_steps_never_account_progress`; dropping the "can finish" guard fails
`mb7_interleave_keeps_finishing_and_yoco_prefills`; re-stamping on refusal fails
`mb7_mixed_gate_and_stale_age_are_unchanged`.

## 6. Deliberate invalidation of two input artifacts

`compare-v1/cold-v1/cohort.rs` and `compare-v1/cold-v2/cohort.rs` **assert the defect**: 100 pure
grants all to one leader, then terminal `"deadline"` outcomes for the rest. The patch changes those
trajectories by design (initial grants interleave; ages become honest). They are inputs, not source
tests, and must be re-baselined rather than used as regression gates. No source assertion was
changed: the two pure-prefill assertions in `tests/live_components.rs` are protected by the
"candidate can finish in this step" guard and by the YOCO guard (their prompts are 10,000 and 4,352
tokens against `solo_prefill_chunk` 8192, and same-scope waiters are not in `active`).

## 7. Verification actually performed here

* Pinned input check: the scratch copy of H `src/ffi.rs` hashes to
  `f4f334933201e6c261fdf951282232e2d1381b189e49fce6bee4462a5baaa334`, identical to
  `compare-v1/cold-v2/inputs.sha256`.
* `git apply --check` + apply of `mb7-loop.patch`, then `mb7-loop-test.patch`, on a private copy of
  the pinned file; the result is byte-identical to the intended file (both patches apply cleanly,
  no fuzz, no offsets).
* Brace/paren/bracket balance of the test file; 5 `#[test]` functions.
* Manual source review of every symbol the patch and test touch.

**Not performed:** compilation, `cargo test`, `cargo fmt --check`, `cargo clippy`, any run of the
loop. Formatting is best-effort rustfmt-shaped; run `cargo fmt` before `fmt --check`.

## 8. Reproduce (coordinator, on a dev/build machine, private copy of H)

```
cp -r reference-v8/control-plane /tmp/mb7-cp
cd /tmp/mb7-cp
git apply work/mb7/mb7-loop.patch
git apply work/mb7/mb7-loop-test.patch
cargo fmt
cargo build --release
cargo test mb7_ -- --nocapture
cargo test
cargo clippy --all-targets -- -D warnings
```

## 9. Evidence level and next named consumer

**L1** for the two behavioural rules and the guard analysis; **L0** for the test (written, not run).
Not L2, not L3 — nothing was executed. Next consumer: the coordinator's independent build plus the
B-lead measurement protocol in `PLAN.md` §8 (8 x 409,600 cold, first-grant spread and mixed
refusal count, with and without the patch). Revert is two hunks: delete the `let chosen = ...`
override and the `progress_at` stamp (the helper then becomes dead code and must be deleted too).
