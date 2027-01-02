# d155 challenger plan

Decision: test whether H (`review/reference-v8/control-plane`) plus `compare-v1/mb7/mb7-loop.patch` keeps service semantics, clock origins, workload-shape assumptions, and >=400 client tokens in every complete 10 s active-decode window across the named transitions. Inputs fixed: H gateway, mb7-loop.patch, cold-v2/cohort.rs, compare-v1/events.md; no other reports.

Current path/cost: `run_prefill_batch` selection plus new `initial_grant_interleave`; new unconditional per-seq `progress_at = Instant::now()` after a successful pure prefill step; `admit_pending` sets `progress_at` from `lease.admitted_at`; mixed admission uses `oldest_cold`, `MixedBudget::grant`, and `DecodeWindow::record/slack`; `DecodeWindow` is timestamped on the engine worker after step return, while client receipt occurs through a separate ring/SSE path.

Work to remove or challenge: claim that the patch is selection-only and cannot affect mixed admission/refusal; claim that 400 is preserved by worker-step timestamps; hidden assumptions that every step emits one token and that EMA/shape and pure-step clock continuity hold.

Assumptions: integer-nanosecond clock; single EngineWorker; step duration and emissions are external deterministic inputs; production reachability is filtered against H code paths and ABI/config bounds (per-slot tokens <=8, solo chunk 4096, cold >=409600, default scheduler/hardware paths where relevant).

Conditional end-to-end opportunity and counterargument: if interleave only changes order and all clocks denote last completed progress, fairness may improve without changing semantics. Counterargument: `progress_at` is shared by pure-prefill freshness and mixed 250 ms deadline; one long selected pure-prefill step can age another cold sequence, and worker post-step timestamps are not client delivery timestamps.

Minimal disproof: search for shortest reachable transition sequence with either (a) a cold prefill rejected after a legitimate new arrival/tool return/interleaved pure step, or (b) a complete 10 s client window with <400 tokens while engine/internal history indicates on-time or never runs a mixed check, or (c) wrong clock origin (stale lease/parked/return/progress reset) changing acceptance/refusal. Record engine completions and client receipts separately.

Exactness: mirror H's integer comparisons, `<=` boundaries, saturating subtraction, chunk/grant floors, active selection keys, pending-cancel packing, and step-id window reset. Use Python integers only for time; no floats in decision logic. Model only reachable engine behaviors and flag abstract transitions that need a mock-only clock or impossible token count.

Independent validation: deterministic replay from serialized event schedule; negative control showing property holds when the problematic branch/condition is removed or timing is kept within bound; checksums for inputs and artifacts.

Future isolated hardware protocol: none here. No hardware, network, Cargo, checkout edits, or delegation. If a schedule is approved, coordinator B translates it to a real Rust unit/integration test in owned work, measures engine vs client timestamps, and runs under the existing isolated protocol.

Retention and fallback: keep the executable model, shortest schedules, and REPORT.md under `work/d155`; no engine edits. If no executable disproof is found in bounds, report bounded absence, not proof.
