# PLAN — D251 · prefix lease lifecycle across held/cancelled cohort

[Local workflow details omitted.]

## Inputs checked at outset
- Q/b-worker manifest (all nine entries) OK after restored PLAN.md.
- Q/d232, Q/d233, Q/d172, Q/a155, Q/mb8, Q/d237 manifests OK; d237/supplement.sha256 OK for tool_return_binding.rs.
- H = reference-v8/control-plane: H.sha256 matches all listed sources, including src/ffi.rs, src/scheduler.rs, src/prefix.rs. Lock limits/0 and core 0 accessible.
- No missing referenced input.

## Decision / falsifier
Claim under test: a returning 932-token tool stream with 768 attached prefix tokens keeps its prefix lease and admission lease alive across the MB8 held cohort at call 799 (7 prior cold completions), releases each lease exactly once on attach/cancel/early-return/client-disconnect/pending cancellation, uses the new turn's admitted_at for progress/deadline, resumes without restart (no FIRST_PREFILL, 164 new rows at pos 768), emits first visible text, then expires parked state and reuses the admission slot with live-page/quota accounting balanced.

Baselines: H (no cohort reserve) and MB8 (held final chunks). Strongest competitor: checking only attached==768 or counting a deadline refusal/cancel as success. Falsifiers: leaked page/lease reference, stale parked lease timestamp used as deadline, fake prefix reuse without live pages or resume, any missed/refused session counted as success, duplicate release, missing first visible text, or restart/full-prefill instead of parked resume. Also report denial/delay of existing sessions and charge every failure.

## Artifacts
- `lifecycle_witness.py`: executable CPU differential lifecycle witness for H and MB8 baselines plus negative mutants.
- `d251-test.patch`: additive Rust test delta for coordinator compilation against H+MB8 (real EngineWorker mock caller, PrefixCache/AdmissionLease paths, owner/key separation, quota/pages, deadline, release once, first visible text, no-restart, expiry/reuse).
- `REPORT.md`, `inputs.sha256`, `manifest.sha256`, `observed.txt`.
- Run under `flock -x .../limits/0 taskset -c 0` with ulimit/TMPDIR inside work/d251. No Cargo/Rust execution in this lane.

## Next named consumer
Coordinator B: compile/run additive Rust tests on private H+MB8 build, compare observed output with witness, then decide whether any production lifecycle change is required. No approval or speed claim.
