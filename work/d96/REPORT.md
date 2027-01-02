# REPORT — D96 independent mathematical challenge (Department B)

## Result
- Mechanized Lean core: `work/d96/RollingCore.lean` — compiles with `lean -j1`; only standard axioms (`propext`, `Classical.choice`, `Quot.sound`); concrete separation theorems are axiom-free. No `sorry`.
- Exact integer CPU replay: `work/d96/replay.py` — exit 0 under `taskset -c 14`; five separating scenarios and controls all verified; exhaustive small-trace checker control agrees on 3,431 pairs.
- Main finding: B07's debt certificate is sound for the 400-token rolling floor under explicit **delivery** and **producer** assumptions, but those are stronger than its tests assume: past realized acceptance is not a future delivery bound, a missed/omitted/left-censored token can hide an obligation, and certified floor feasibility alone does not guarantee progress of a 16-row cold chunk. A conservative real correction is listed in §4.

## 1. Weakest sufficient assumptions (floor safety)

### Model and B07 certificate
Constants: `W = 10_000_000_000 ns`, `FLOOR = 400`, `CHUNK_MIN = 16`, `MIXED_GAP = 250_000_000 ns`. For a stream with visible tokens at times `t_0 <= ... <= t_{n-1}`, A67/B05 effective bills (integer ns) are:
- startup bill (while `n < FLOOR`): rank `FLOOR` must land `< offer + W` (use inclusive effective due `offer + W - 1`, or `offer + W - margin` with `margin >= 1`);
- per-token bill for token `i` at `t_i` (last `FLOOR` ring entries): rank `i + FLOOR + 1` must land `<= t_i + W` (when due before stop), with tied timestamps counting separately.

B07 `stream_debt_max` (cycle/b07/src/debt.rs:83-151) computes, for each such bill with `owed = max(0, rank - (n+b))`, `bound = due - ceil(owed * rate_den / rate_num) * c_cheap`, and rejects the whole state if any `charge > due`. `decide_debt` (debt.rs:220-276) grants `r` rows only if `r <= min(rowsBefore(t_max), rowsBefore(debt_max), rowsBefore(now+gap), rowsBefore(now+step_budget), cap)` and `r >= min_rows`.

### Delivery assumptions (tokens / observation)
- **D0 trace completeness**: every visible token, including the prefill-emitted first token at `offer`, is recorded once at its true delivery time; terminal-step tokens up to `stop` are accounted for; no live stream's history is silently cleared on a missed step. A stream that never gets an offer is not treated as vacuously satisfying a floor—it is a progress failure.
- **D1 current step**: if B07 plans `b` tokens for the current step, actual tokens delivered in that step are `beta >= b`. Bursty speculation with `beta > b` only helps; `beta < b` invalidates the rank-discharge assumption in `t_max`/`debt_max`.
- **D2 future delivery**: for every open bill with `owed` tokens remaining, over the next `m = stepsForRate(owed, num, den)` stream steps, cumulative delivered tokens are at least `owed`. A convenient uniform sufficient condition is: for every `m` in that horizon, `cumulative(m) * rate_den >= m * rate_num` (proved in Lean: `delivery_from_rate_bound`). This must hold for the future, not merely be inferred from a past average.
- **D3 scope**: all live nonterminal offered streams (including decoders omitted from the current batch by slot caps or starvation controls) are in the health/deadline/debt minimum. Omitting one lets a grant delay it past its deadline (slot witness, §3).

### Producer assumptions (time / cost)
- **P1 cheap step**: each unguarded pure/cheap step that the debt certificate plans on finishes within `c_cheap` of its start/previous finish.
- **P2 mixed step**: a mixed step granted `r` rows with upper parameters `fixed,row,err` finishes at most `now + fixed + err + r*row`.
- **P3 clock/timestamp**: decision uses the actual start time; recorded token timestamps are true finish times; no untracked pause occurs between decision and finish. Real `Instant::now()` calls at ffi.rs:4144/4376/4403 must be collapsed into one completion timestamp and any staging/fabric/queue delay must be covered by the producer bound.
- **P4 certified bounds**: `c_cheap`, `fixed`, `row`, `err`, and the rate/delivery bound are certified worst-case bounds for all active-set sizes/batching/fabric waits. EMAs (`EmaState` in ffi.rs:2717-2740) are estimates, not certified upper bounds; real `DecodeWindow::slack`/`MixedBudget` uses EMA values (`scheduler.rs:693-740,782-840`) and cannot justify `Basis::Certified`.
- **P5 static gates**: `row > 0`; `fixed + err + min_rows*row <= min(MIXED_GAP, step_budget)`; `cap` and request cap admit `min_rows` (or the short tail); health is Clean and `debt_max` is not REJECT.
- **Startup strictness**: B07's startup due `offer + W - margin` with `<=` requires `margin >= 1 ns` (or explicitly subtract 1) to satisfy A67's strict first window. B05 `stream_t_max` already uses `due - 1` (`rolling.rs:197-203`).

### Mechanized Lean results (`work/d96/RollingCore.lean`)
Proved in integer `Nat`:
- `stepsForRate_mul_ge`, `stepsForRate_le`: exact ceiling/least-step semantics;
- `delivery_from_rate_bound`: D2 rational cumulative condition implies `owed <= listSum delivs`;
- `debt_certificate_sound`: if future durations `durs` satisfy every `d <= c`, `m = stepsForRate owed num den`, `f + m*c <= D`, and future deliveries sum to at least `owed`, then `finishAfter f durs <= D` and `owed <= listSum delivs`;
- `debt_certificate_from_rate`: combines D2 rate bound with the certificate;
- `rowsBefore_spec` and `producer_and_grant_fit`: `r <= rowsBefore(debtMax,...)` with `r > 0` and actual finish `<= now+fixed+err+r*row` implies actual finish `<= debtMax`;
- `current_step_discharges`: `b <= beta` and rank `<= n+b` gives rank `<= n+beta`.

**Multi-step nuance**: a single certificate assumes *all* future steps in its horizon cost `<= c_cheap`. In a policy trace, a future mixed step may cost more than `c_cheap`; safety then requires that every such mixed step is itself gated by `rowsBefore(debtMax)` for **all** open bills and re-establishes the invariant (plus actual delivery `beta >= b`). Unguarded pure steps between decisions must satisfy P1 and D2, or themselves be guarded. New bills created by later tokens require the long-run feasibility condition `stepsForRate(FLOOR, rate)*c_cheap + margin <= W` (`floor_feasible`) for the planning rate.

## 2. Progress of minimum cold chunks

Let `C_min = fixed + err + min_rows * row` (with `min_rows = cap.min(CHUNK_MIN)`), and let `S = stepsForRate(FLOOR - b, rate_num, rate_den)`. In `stream_debt_max`, for a full ring whose latest entry is at `t_last <= now`, the latest-token bill contributes `(t_last + W) - S*c_cheap`; hence
`debt_max - now <= (t_last - now) + W - S*c_cheap <= W - S*c_cheap`.
A grant requires `C_min <= debt_max - now`. Therefore, at a state with `t_last = now`, a **necessary** headroom condition is
`C_min <= W - S*c_cheap`
(with startup margin subtracted where the startup bill binds; for `b=1, rate=1`, `S=399`, so `C_min <= W - 399*c_cheap = c_cheap + (W - 400*c_cheap)`).

`floor_feasible` only requires `stepsForRate(FLOOR, rate)*c_cheap + margin <= W`; it does **not** imply the headroom condition. For `b=1, rate=1` it only requires `400*c_cheap + margin <= W`, while progress needs the extra overhead `C_min - c_cheap <= W - 400*c_cheap` (approximately). Concrete separation: `c_cheap = 24_990_000`, `margin=0`, `fixed=27_990_000`, `row=1_000_000`, `min_rows=16`: `floor_feasible` is true (`400*c = 9.996 s <= 10 s`), but `W - 399*c = 28.99 ms < C_min = 43.99 ms`; `rowsBefore = 1 < 16`, so B07 returns Defer on every step; cold never gets its 16-row tail and is never offered. Faster actual pure steps (`24 ms` vs certified `24.99 ms`) do **not** fix this (negative control: latest bill still has deadline `now+W` and reserves `399*c_cheap`; the actual pure cost does not raise `debt_max-now`). After a grant, pure steps with cost `<= c_cheap` can let earlier slow mixed intervals age out of the 400-token ring; faster pure steps can shorten that recovery, but cannot overcome the base headroom threshold.

Under the following assumptions, minimum chunks recur and cold work completes:
1. D0–D3 and P1–P5 above (health Clean, certified bounds, delivery maintained).
2. Headroom `C_min <= debt_max - now` at least once per recovery window; if the ring's last `<= FLOOR` steps are pure/cheap steps with `d <= c_cheap` and delivery rate `>= rate`, then after at most `ceil(FLOOR/b)` pure steps old mixed intervals leave the ring and the base slack `W - S*c_cheap` returns. If the headroom condition holds for every live decoder (the minimum over all streams), the next cold decision grants `min_rows` (or the tail `cap`).
3. Fair cold selection while any cold input remains (round-robin in sim2.rs:353-359; `select_adaptive_primary`/`choose_prefill` in real ffi.rs:4035-4078,3988-4033) and `prefill_chunk`/cap/ring-room static gates admit the chunk. Each grant advances `prefilled` by at least `min(C, remaining)`; finitely many grants complete each admitted cold stream and emit its offer token.
4. No forced grant when the guard fails (see §4). If `floor_feasible` is false or `debt_max` rejects, B07 correctly returns Deny/refuses; that is not progress, and must be surfaced rather than bypassed.

**Bursty speculation / rate**: B07 sim2 computes `rate()` as the average of `b_hist` over up to 400 past steps (`sim2.rs:196-207`), including zeros for excluded steps, and marks `Certified` whenever `certified && rate_realized` (debt.rs:245). Past bursts do not certify future delivery: with `c=25.1 ms`, past `2 tokens/step` gives `floor_feasible` true and a certified `Grant 16`, while future `1 token/step` at the same producer cost gives exact `min_window=398` and missed deadlines (control future `2 tokens/step` gives `min_window=796`). A future delivery condition D2 (or a guaranteed lower bound, e.g. 1 token per participating step) is required; past acceptance cannot select/certify future rate.

## 3. Separating counterexamples and exact CPU replay

All numbers below are exact integer ns from `work/d96/replay.py` (exit 0). The replay implements the A67/B05/B06/B07 arithmetic independently, with a brute-force window checker control (3,431 small trace/threshold pairs agree with `deadlines_hold`).

| Case | Control | Separating fault |
|---|---|---|
| Progress headroom (`progress`) | `c=24_000_000`: `floor_feasible=true`, 1 grant, `cold_remaining=0`, `never_offered=0`, D `min_window=415` | `c=24_990_000`: `floor_feasible=true`, 1,200 deferrals, 0 grants, `cold_remaining=16`, `never_offered=1`, D `min_window=400` (floor held, cold stalled) |
| Faster producer negative control (`progress.faster_producer_still_stuck`) | same certified `c_cheap=24_990_000` but actual pure step `24 ms` (producer slack `0.99 ms`): still 0 grants, `never_offered=1`, D `min_window=416` | shows producer speed alone does not unlock first grant |
| Bursty speculation (`bursty`) | same past/decision state (`Grant 16`, `Certified`, `debt_bound=9_974_900_000`), future 2 tokens/step: `deadlines=true`, `min_window=796` | future 1 token/step, same producer durations/stop `15_034_900_000`: `deadlines=false`, `min_window=398` |
| Producer overshoot (`producer_overshoot`) | `c=24_500_000`, `now=9_775_500_000`, `fixed=34_500_000`, `rows=190`, boundary `10_000_000_000`; future 399 cheap steps land at due `19_775_500_000`, `min_window=400`, `deadlines=true` | producer overshoots bound by `1 ms` (`fault_finish=10_001_000_000`): final `19_776_500_000`, `min_window=399`, `deadlines=false` |
| Offer censoring (`offer`) | trace with offer token recorded: `t_max=10_000_000_000`; at `now=9 s` with `fixed=8 ms`, max finish `10_000_000_000`, 992-row bound prevents late token | actual trace `[0, 9s×399, 10s+1ns]`: exact `deadlines=false`, `min_window=399`; real ring without offer at `count=400,len=399`: `health=Refused`, `debt=REJECT`; after full ring `(len=400,count=401)` health `Clean`; if offer is re-based to first decode token `9 s`, decision is `Grant 16 Certified` |
| Missed step / window clear (`missed_active`) | retaining history: health `Overdue`, rows `0` | B06 gap clear at step 402 empties 400-entry ring; after one record `len=1`; visible count401 gives `health=Refused`; resetting count gives `Clean`; exact trace with late token `10.001 s`: `min_window=399` |
| Active-set slot omission (`missed_active` slot) | D2 included with D1 (`n_dec=2`, fixed `9 ms`): rows `1 < 16`, decision `Defer`; pure step `9.990 s < t_max 9.999999999 s` | D2 omitted (`n_dec=1`): D1 decision `Grant 16`, mixed finish `10.008 s > D2 t_max`; D2 exact `min_window=398`, `deadlines=false` |
| Startup equality / never-started (`initial_never`) | strict bound `W-1=9_999_999_999`; 400 tokens at `W-1` pass (`min_window=400`) | margin0 `debt_max=10_000_000_000` allows rank399 at `offer+W` inclusive; exact trace rejects (`min_window=399`); never-offered stream has filtered `violated=0` while admission-based `min_window=0` |

`initial_never` and Lean `startup_and_window_separation` also verify `lenOk 399 400 = false`, `lenOk 400 401 = true`, and `gapClears 400 402 = true`.

## 4. Conservative real scheduler correction (grounded in reference-wave8)

The real control plane (`../reference-wave8/control-plane`) is **not** B07 and has stock defects plus ungated/forced paths. Minimal conservative correction:

1. **Keep B06/D67 step-participation fix; add a separate exact floor ledger.** Stock `run_decode_batch` has no `window.begin_step(step_id)` before `record_if_active` (ffi.rs:3878-3982; compare ffi.rs:3973-3976), and stock mixed `begin_step`/`record` are only on the cold branch (ffi.rs:4171-4182, 4402-4404). The B06 patch (`cycle/b06/b06_decode_window.patch`) and D88 tests (`cycle/d88/tests.rs`) fix step-id/participation recording for v3d, including missed-step clear tests. Do not weaken those existing tests or `DecodeWindow::begin_step` clearing (`scheduler.rs:664-667`). For the 400-token floor, maintain a separate per-stream integer-timestamp ledger (or an explicit `offer_time` + non-clearing rolling history fed from every visible token) so a cancelled/missed/slot-excluded step cannot erase obligations; reset only on a genuinely new/resumed request, and include terminal-step tokens while `stop`.
2. **Record the offer token.** `run_mixed_batch` calls `apply_track`/`commit_slot_emitted` for the chosen prefill (ffi.rs:4387-4388) but only loops window recording over `decode_indices` (ffi.rs:4389-4405); `run_prefill_batch` also records no window (ffi.rs:4581-4582). This left-censors token 0: during the first 400 tokens `len_ok` fails if count includes the offer token; after 400 decode tokens `len_ok` passes with token 0 gone, and rebasing `offer` to the first decode token delays the startup deadline (offer witness). Record token 0 at prefill final-chunk completion (at the same timestamp as `apply_track`) or carry an explicit offer timestamp and include it in every window/bill calculation.
3. **Guard all live streams, not just scheduled decoders.** `decode_indices` is capped at `HM_STEP_MAX_SLOTS - 1` while prefilling (ffi.rs:4156-4164), and `adaptive_chunk` passes only `decodes = decode_indices` to `MixedBudget::grant` (ffi.rs:4095-4123, 4190-4192; also `run_decode_batch` caps at ffi.rs:3883-3890). A live decoder omitted by slot cap is absent from the min guard; the slot witness shows a `Grant 16` delaying D2 past its deadline. Either guarantee all live offered decoders fit every step (admission cap) or include every live stream's `stream_health`/`t_max`/`debt_max` in the minimum and refuse/defer mixed prefill if any omitted stream could miss its deadline. On admission/session changes, update the ledger scope immediately (including queued/starvation-excluded live streams).
4. **Gate every prefill path while decoders exist; remove forced minimum grants.**
   - `adaptive_fallback_cap` ends with `fit.min(max_chunk).max(floor)` (ffi.rs:4080-4092), forcing at least 16 rows even when budget `fit < floor`; remove the `.max(floor)` and reject/yield if `fit` cannot fund an admissible chunk.
   - In `run_mixed_batch`, if `adaptive_chunk` returns `None`, the fallback branch can grant `remaining.min(cap).clamp(1, HM_MIXED_PREFILL_CHUNK_MIN)` for `target == cold` (ffi.rs:4226-4227), or use `budget_chunk` without the rolling guard for other/non-adaptive/YOCO paths (ffi.rs:4223-4224, 4233-4241). Gate all of these through the exact rolling guard (including cold `None`/`prefill_yoco` filtered at ffi.rs:4171). If the guard returns no admissible rows, run a pure decode step (or surface Deny/Violated) rather than forcing a chunk. `min_rows` must be `cap.min(CHUNK_MIN)` and the grant must be `min(rows_from_guard, cap)`; never clamp up to 16.
   - `run_prefill_batch` (ffi.rs:4412-4468) with `has_decode` true—reachable when mixed mode is disabled or no stage callback (worker loop ffi.rs:4843-4865)—runs a prefill step with no decode slots and no rolling guard. Either forbid mixed-disabled prefill steps while live decoders exist, or gate their delay with the same exact guard; do not silently let a solo prefill pause age decoders.
   - `MixedBudget::grant` age/tool limits (`scheduler.rs:794-840`) use `MIXED_GAP - age`; if `age >= MIXED_GAP`, the current code falls into the fallback branch above. Replace fallback with defer/pure decode or an explicit refusal, never a forced chunk.
5. **Do not certify estimates or past acceptance.** `EmaState` values (`decode_step_us`, `prefill_us_per_tok`, `decode_tok_per_step_x100`) are updated from observed elapsed times (ffi.rs:2717-2740) and are point estimates; `DecodeWindow::slack`/`MixedBudget` use them in `steps_for`/`pace` (`scheduler.rs:693-740`). B07 `rate()` is a past average over `b_hist` (sim2.rs:196-207). For a floor guarantee, use a certified upper bound on every step duration and a guaranteed lower-bound delivery rate (at minimum 1 token per nonterminal participating decode slot; cumulative D2 if >1 is claimed). Otherwise return `Basis::Estimate` and do not claim the floor. Add strict startup handling (`due-1` or `margin >= 1 ns`) and check the u128 rate product in `steps_for_rate` (debt.rs:33 uses unchecked `(owed as u128)*(den as u128)`; reject out-of-domain rates).
6. **Keep regression tests non-weakened:** B06/D88 tests remain as-is; add floor tests for offer-token inclusion/ramp length, missed-step preservation, slot-cap omission included/defer, no forced fallback grant when guard fails, strict startup equality, headroom progress separation and faster-producer negative control, and bursty acceptance-drop vs guaranteed rate. Do not change defaults/resource limits or deploy here.

## 5. Exactness, limitations, verification

- All replay/Lean arithmetic is integer `Nat`/ns; no floating point. Lean proof uses no custom axioms/`sorry`; `#print axioms` listed above. The Python checker uses integer division/ceil and an independent brute-force window count; replay's 3,431-pair scaled sweep matches exact `deadlines_hold`.
- **Not verified/out of scope:** no Cargo/rustc compilation, no execution of a patched real scheduler, no services/devices/network/hardware measurements, no eight-session 409,600-token end-to-end simulation; no target timing or speedup claim. The correction in §4 is code-grounded design, not a compiled patch. B07 remains an L1/L2/L3 prototype; `cycle/d88` independently verifies B06 participation, but neither covers the offer-token, slot-scope, headroom, or forced-fallback findings here. Torque/finite-precision domains: Lean theorem assumes bounded Nat; Rust `u64`/`u128` callers must enforce domain checks above. Producer acceleration beyond `c_cheap` cannot prove B07 progress by itself; future delivery/recheck assumptions are mandatory.
- **Artifacts and checksums** (relative):
  - `work/d96/PLAN.md` — sha256 `f6cef9b864b34e6a7c23f3390ab57fb404c079f2b9fee5068d4f049e13458658`
  - `work/d96/replay.py` — sha256 `8ad19fda16c0575031f37c6e6dc316998755533d8f2e1b851eff142b7a556283`
  - `work/d96/RollingCore.lean` — sha256 `0e43709b67bc90b3c6ba67b5f95fffecc02477b12a1e5a74dac2acceea060efe`
- **Commands run after final edits:**
  - `ulimit -f 16384; taskset -c 14 python3 -B work/d96/replay.py` → exit 0; all scenario assertions pass.
  - `ulimit -f 16384; taskset -c 14 lean -j1 work/d96/RollingCore.lean` → exit 0; only standard axioms on theorem proofs; separation theorems axiom-free.
