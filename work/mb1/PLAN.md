# PLAN — mb1 (Department B, concurrent cold-cohort admission)

Scope: reconstruct, from source only, what the shipped control planes actually do to
8 simultaneous sessions of 409,600 independent cold input tokens plus generation,
cancellation and reentry; and replay it on CPU with no assumed throughput.
Inputs (read-only): G = reference-wave8/control-plane, H = reference-v8/control-plane,
[Local workflow details omitted.]
no devices, no builds of upstream code.

## 1. Current full path / cost (traced, not assumed)

Request -> Scheduler::submit (DRR plan, choose_prefill_chunk, AdmissionLease, KV reserve)
-> FfiBackend queue -> EngineWorker loop -> {run_prefill_batch | run_mixed_batch |
run_decode_batch} -> call_engine_step -> EMA update -> terminal drain / park.

Cold classification: `COLD_PREFILL = 409_600`, `SHORT_PREFILL = 1_024`
(H/src/ffi.rs:2271-2272). A sequence with `total >= COLD_PREFILL` is "cold" and is
the only thing the mixed budget gate protects.

Estimated prefill cost model (the engine's own, H/src/scheduler.rs:759-764):
`fixed = decode_ema + MIXED_FIXED_US(2000) + row*(n_decoders)`,
`cost(rows) = fixed + row*rows`, `minimum = cost(16)`.
Row = `ema.prefill_us_per_tok`, decode = `ema.decode_step_us`.

Admission gate (H/src/scheduler.rs:771-778): refuse the grant when
`minimum*FLOOR + extra*2 > WINDOW` (FLOOR=400, WINDOW=10 s) or
`minimum + tool > MIXED_GAP` (250 ms). Refusal is terminal:
H/src/ffi.rs:4085-4089 sets `active[cold].terminal = Rejected(...)`, no requeue.

## 2. Work to remove

Nothing is removed from any input. The deliverable is a read-only reconstruction plus a
replay that reproduces the decision arithmetic bit-for-bit, so the refusal/queue/starvation
question is answered by execution rather than by reading.

## 3. Assumptions (all flagged in the artifact)

A1. Costs are parameters, never asserted hardware speeds. D (decode step) and R (prefill
    per token) are inputs; every result is reported as invariant or conditional.
A2. EMA priors are the shipped constants unless a scenario explicitly seeds a warm engine.
A3. `request.prefill_chunk` is 512 for all eight (submission path:
    choose_prefill_chunk(pending, decode_reserved, 8192, 512) then min with the DRR
    planned chunk, both capped at 512).
A4. Distinct scope hashes, no images, no shared prefix: no live-prefix deferral.

## 4. Conditional end-to-end opportunity and counterargument

Opportunity: if the mixed gate were feasible, the seven remaining cold sessions would be
prefilled round-robin at <= 512 rows per step while every decoder keeps its 400-token /
10 s floor, and the mixed->pure transition would occur when the last cold sequence
finishes. Counterargument: the gate's own arithmetic (`minimum*400 <= 10 s`, i.e. a
25 ms step ceiling) is not reachable from the shipped decode prior (70.4 ms) at any
measured prefill cost, so the feasible branch may be unreachable on a fresh engine.
That is the hypothesis under test, not a conclusion.

## 5. Minimal disproof

Replay with the shipped priors; if any cold sequence other than the solo-prefilled one
ever receives a grant, or if any mixed engine step runs before the first refusal, the
"unreachable on a fresh engine" claim is false. Both are counted explicitly.

## 6. Exactness

Integer arithmetic transcribed from source (u64 microseconds, saturating ops). No
floating point in the decision path except `step_budget_ms -> us` rounding, which is
reproduced as `round(ms*1000)` at the default 120.0 -> 120000.

## 7. Independent validation

Negative control 1 (impossible reserve): force the tool reservation branch where
`minimum + tool > MIXED_GAP`; the gate must refuse and must not grant.
Negative control 2 (discriminating mutation): replay the same inputs with the
FLOOR*WINDOW test deleted; the harness must report a different outcome, proving the
check is the discriminator and not decoration.

## 8. Future isolated hardware protocol (not run here)

On a dev machine with the real engine: fresh process, eight 409,600-token cold requests,
record first-grant step ids, engine step count before the first refusal, and the EMA at
the first mixed attempt. No cluster, no deployment.

## 9. Retention and fallback

Keep every scenario's raw output and the checksums. If a scenario cannot be reproduced,
report it as unreproduced rather than dropping it.
