# PLAN — D96 independent mathematical challenge (Department B)

## Scope and constraints
- Owned write area: `work/d96/` only. Allowed read-only inputs: `cycle/{a67,b05,b06,b07,d88}` and sibling `reference-wave8/control-plane`.
- CPU 14 only (`taskset -c 14`), one bounded job at a time, `lean -j1`; no Cargo, network, services, devices, hardware, or edits to shared inputs.
- Deliver: weakest sufficient assumptions for (1) per-stream 400-token rolling-10s floor and (2) progress of minimum cold chunks; mechanized Lean core; checked separating counterexamples + exact integer CPU replay; conservative real-scheduler correction grounded in `reference-wave8/control-plane/src/{ffi.rs,scheduler.rs}`.

## Current full path and cost (from source)
- B07 prototype (`cycle/b07/src/debt.rs`, `sim2.rs`) keeps B05's exact past bound (`stream_t_max`) and replaces the future bound with `stream_debt_max`: for each ring entry (and startup bill), charge `ceil(owed * rate_den / rate_num) * c_cheap`; grant only if `rows_before(debt_max) >= min_rows` (16-row minimum) and gap/step/cap gates pass.
- It is **not wired** into `reference-wave8/control-plane`: the real mixed path uses `DecodeWindow` + `MixedBudget::grant`/fallback (`ffi.rs:3839-4423`, `scheduler.rs:655-844`). Stock lacks D67/B06 `begin_step` calls on pure and non-cold mixed paths, clears history on step-id gaps (`scheduler.rs:664-670`), records only cold mixed decoders (`ffi.rs:4403`), and never records the prefill-emitted offer token.
- B07 simulation uses a separate visible-token ring that includes the offer token (`sim2.rs:Stream::push`), fixed per-step token delivery `b`, and omits non-participating decoders from the guard. Real `run_mixed_batch` caps `decode_indices` at `HM_STEP_MAX_SLOTS - 1` while prefilling (`ffi.rs:4163-4170`), so one or more live decoders can be omitted from the min guard; B06 clears their history on return.

## Work to remove / replace
- Do not use per-step duty pacing as the only floor gate (B05 Exact defers minimum chunks forever at 1 token/step).
- Do not use uncertified past realized acceptance rate as a certified future delivery bound.
- Do not treat `min_rows`/fallback clamps (`.max(floor)`, `.clamp(1, CHUNK_MIN)`, `adaptive_fallback_cap`) as permission to force prefill chunks when the rolling guard fails.
- Do not discard rolling history on ordinary missed steps; do not omit the offer token or never-offered streams from the obligation domain.

## Assumptions to test
- **Delivery assumptions** (about emitted/accepted tokens and observation):
  - D0 offer trace: first visible token (prefill offer) and all subsequent tokens are recorded with true timestamps; no unrecorded terminal/missed delivery; streams never silently reset while live.
  - D1 current step: actual tokens delivered to each participating stream in this step >= planned `b`.
  - D2 future rate: for every future prefix length `m` needed by the certificate, cumulative tokens >= `ceil`-rate requirement; i.e. cumulative `m` steps * rate_den >= m * rate_num (or exact `ceil(owed*den/num)` sufficient delivery).
  - D3 scope: every live admitted/offered stream is included in the obligation set; never-offered admitted streams are a progress obligation, not censored as vacuous.
- **Producer assumptions** (about time/cost):
  - P1 pure/cheap step cost <= `c_cheap`; P2 mixed step finishing with `r` rows <= `now + fixed + err + r*row`; P3 timestamps/clocks monotone, no untracked pause between decision and finish; P4 certified upper bounds genuinely cover all active-set sizes/batching/fabric waits; P5 static gates (`row>0`, gap `MIXED_GAP=250ms`, step budget) admit the minimum chunk.
  - Progress additionally needs positive headroom: at a cold decision, `debt_max - now >= fixed + err + min_rows*row`; for a full/offered ring whose latest token is at `now`, this requires `fixed + err + min_rows*row <= W - steps_for_rate(FLOOR-b, rate)*c_cheap` (strict-startup margin applies where the startup bill binds). Faster actual pure steps do **not** unlock a first grant when this fails: the latest token's deadline is `now+W` and the debt bound reserves `steps_for_rate(FLOOR-b,rate)*c_cheap` regardless of past pure speed (verified negative control). After grants, pure steps at cost <= c_cheap let old slow intervals age out and restore the same base headroom; fair cold selection is required.

## Conditional end-to-end opportunity and counterargument
- Opportunity: a conservative real correction (exact per-stream rolling ledger over all live streams, include offer token, preserve history across missed steps, gate every prefill path including non-adaptive/fallback, remove forced minimum clamps) can safely admit min chunks whenever certified slack exists, while deferring (not falsely forcing) under tight bounds.
- Counterargument: the same correction still cannot guarantee minimum-chunk progress under certified floor feasibility alone. A feasible certified service with `c_cheap` near 25 ms/token has no room for the mixed-step overhead; B07 defers forever, and making the actual pure step faster does not help because the debt bound still reserves future steps at `c_cheap` from the latest token's `now+W` deadline. Bursty past speculation makes realized average an unsafe future rate unless D2 is guaranteed. Excluding live decoders from the min guard or censoring offer/never-started streams can make zero reported violations coexist with real floor violation or no progress.

## Minimal disproof / separating experiments
1. **Progress separation (certified, no violation, zero grants)**: exact integer replay with `W=10_000_000_000`, `FLOOR=400`, `b=1`, `c_cheap=24_990_000 ns`, `margin=0`, `fixed=27_990_000`, `row=1_000_000`. `floor_feasible` true (`400*c=9.996s <= 10s`), but gap slack `W-399*c=28.99ms` leaves only 1 row after `fixed`, below 16; repeated pure steps keep the same slack; cold chunk never granted. Control with slightly lower `c_cheap` crosses to a grant.
2. **Bursty speculation / rate**: past bursts give realized rate > future delivery (e.g. 2 tokens/step past, 1 token/step future at certified per-step cost); B07 labels `Certified` from realized history and its future bound over-charges speed; exact trace check shows floor miss / impossible catch-up under future delivery below D2. Control with future delivery >= rate passes.
3. **Offer censoring**: prefill token at `offer` is visible in real trace but omitted by `DecodeWindow`; replay both (a) ring omits offer token while count includes it -> `len_ok` refuses; (b) count/ring reset at first decode token -> startup deadline shifts from `offer+W` to `t1+W`, allowing a window with 399 actual tokens. Control recording offer token passes.
4. **Missed steps / active-set**: reproduce B06 `begin_step` gap clear and slot-cap omission; show cleared ring loses old obligations / `len_ok` fails, and omitted decoder's deadline is absent from `min` over `decodes` so a mixed grant delays it past due. Control retaining history and including all live streams prevents the grant/refusal mismatch.
5. **Initial empty / never-started**: margin=0 startup `debt_max` allows rank399 at `offer+W` inclusive while exact criterion requires strict `<`; never-offered admitted stream has `violated=0` under B07's evaluator despite zero tokens. Controls with strict startup bound and mandatory offer/progress check.

## Exactness, finite precision, validation
- All replay arithmetic in integer nanoseconds/Naturals; no floats. Lean model uses Nat and integer division/ceiling exactly matching Rust `u128` semantics within checked domains; `lean -j1` and `#print axioms` check no `sorry`/custom axioms.
- Independent validation: Python replay is written from the mathematical specification, not copied from Rust; second checker uses brute-force rolling-window counts; negative controls mutate each assumption one at a time and must flip verdict.
- Future isolated hardware protocol: not run here (no device/hardware). Any later target validation must measure actual per-step pure/mixed durations and accepted token distributions, keep native weights/precision exact, run interleaved workload with 8 sessions/409,600-token inputs, and gate on per-stream min rolling window, slowest stream, TTFT, and exact token parity against stock; acceptance data cannot select proposals causally.
- Retention/fallback: retain the conservative exact guard/defer behavior; if certified bounds/rate cannot be proven, label estimate/refuse and never force a prefill grant that could break the floor; no silent RDMA/GPU/CPU fallback.
