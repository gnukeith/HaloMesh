# D311 PLAN: disprove starvation freedom of D301 short reservations under replenishment

[Local workflow details omitted.]

## Decision under test
D301 marks a short newcomer (`total < COLD_PREFILL`) admitted while `cohort_finish_reserved(active)` is true as `deferred`. It keeps an active slot and admission lease but is skipped by dispatch until `release_deferred` sees no non-deferred cold prefill (`total >= COLD_PREFILL`, `!prefill_done`, `terminal.is_none()`). Test whether sustained staggered replacements of cold prefill streams can keep that predicate true forever, starving the short newcomer after admission and violating a finite first-visible/total-completion deadline. Compare against the unchanged H+MB8 control and H+MB8+D301 controls at capacity8 and default64, with cold generation lengths 8192 and 409600 modeled with actual prefill cuts, valid-resume vs mismatched-history returning prompts, repeated arrivals near finish, and a cancellation.

## Rival / counterargument
- H1 (starvation): D301's deferral has no aging/deadline escape; `has_unfinished_cold` requires only one non-deferred cold prefill. Repeated staggered cold arrivals (and, at active capacity, one cancellation to recycle a slot) keep `deferred=true` indefinitely. First visible and total completion have no finite bound; a long newcomer would also enter no decode window while deferred. This rejects D301 if exercised.
- R1 (bounded fairness): active capacity or cold prefill release eventually forces `release_deferred`, bounding the wait. Test under both finite replacement bursts and sustained replacement chains, including cancellation-free and cancellation-recycled schedules.
- R2 (control artifact): observed starvation is a model bug or an H+MB8 behavior. Reject if the calibrated H+MB8 controls (D288/D301: 809, 881, None/815, cold8 deadline, D301 11-case rows) do not reproduce, or if H+MB8 shows the same newcomer starvation without D301.

## Falsifier
D311 result is falsified if any of:
1. D301 has a finite bound on first-visible and total completion under an adversarial sustained cold-replacement schedule with no hidden refusal, and the bound is identical for capacity8/default64 and valid/mismatched prefixes.
2. `deferred` clears while a non-deferred cold prefill remains, or dispatch runs a deferred sequence; or D301 changes `progress_at`/deadline constants/TTL/lease lifetime.
3. Any tested control differs from the D301/D288 source-derived rows, or H+MB8 itself exhibits the same short-newcomer starvation without the D301 delta.
4. Any 399 rolling floor, indefinite wait beyond the cut, incorrect/double lease, deadline reset, hidden refusal, or model/source divergence appears in the mechanism.

## Work
1. `d311_model.py` + `run.sh`: independent integer event model of H+MB8 and H+MB8+D301 worker order (orphan flush, expiry, cancel, drain, admit, release_deferred, dispatch), with configurable initial cold cohort, staggered replacement arrivals, cancellations, capacity8/default64, 8192/409600 generation, valid/mismatched returning prompts, actual 4096 solo cuts and 16-token mixed cuts; lease ledger, `progress_at` check, rolling-floor/count audit, exact first-visible/total tails, minimal counterexample and cutoff witnesses.
2. `d311_replenishment_starvation.rs`: additive Rust integration test for coordinator B compilation against real Scheduler + FfiBackend + EngineWorker mock. Expected red/green rows and exact assertions documented in REPORT.md; no Cargo run here.
3. `REPORT.md`, `manifest.sha256`, `inputs.sha256`, model outputs, hashes. Preserve all original controls; no production patch.

## Command
`bash work/d311/run.sh` (locks `limits/3`, `taskset -c 3`, `ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD`).

## Evidence, cost, limits
L2 deterministic event model plus L0 compile-ready Rust test. No assumed elapsed claims: rolling-floor and deadline statements are in logical batches/event counts, with the scheduler's 400/10 s rule marked as a modeling assumption only if timed. Next named consumer: coordinator B, to compile the additive test on H+MB8 and H+MB8+D301, verify red/green discrimination, and decide rejection/redesign of D301. No hardware/model/native speed claim. Retention: keep only work/d311 artifacts; no scratch outside it, no pinned edits.
