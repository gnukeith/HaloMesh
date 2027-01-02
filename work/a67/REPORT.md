# A67 • A deadline for every token

**Preliminary L1 proof and L2 synthetic falsification.** The v3d estimator cannot certify 400 tokens in every rolling ten seconds. Three distinct model traces produce 399. One has a complete ring, one has exact constant mixed-step estimates through 400 grants, and one shows why forgetting prior pure work can be permissive. No production code changed. No independent approval, Rust execution, hardware data, speedup, capacity bound or parity result.

## Exact test

Use a monotone clock, seconds, a fixed offer A, observation cutoff or legitimate end E and N delivered tokens in nondecreasing order t[0..N-1]. Count indices, including ties. Test every real start s with A ≤ s and s+10 ≤ E, using [s,s+10). In Rolling.lean, exact_criterion proves equivalence to both conditions below.

1. If A+10 ≤ E, token 400 must exist and t[399] < A+10.
2. For every i with t[i]+10 < E, its replacement must exist and t[i+400] ≤ t[i]+10.

For sufficiency, count n tokens strictly before s. When n is positive, t[n-1] < s, so its replacement falls strictly before s+10. Otherwise use startup. For necessity, if a replacement is late, start at the smaller of E−10 and the replacement time minus ten. If absent, use E−10. This also handles simultaneous expiries. Equality at the right endpoint never counts. Equality at a replacement deadline works because a window excluding its predecessor starts strictly later. No assumption of periodic sampling.

A short completed interval has no full window and gives no sustained qualification. At E=A+10 startup still applies. A predecessor exactly at E−10 needs no replacement. Count actual successful terminal tokens at their real timestamps. A terminal token at E cannot repair [E−10,E). Audit all earlier windows even on cancel, error or truncation, and separately report those outcomes as such. Never infer success from an early cutoff. Audit live silence through the current time, including before the next callback. A late failure stays a failure.

Use the actual service offer for A. If the contract is decode-only, record the externally defined decode eligibility instant separately from request arrival and prefill. If it starts at request submission, all waiting and prefill count, and a first delivery at or after ten seconds already fails for a live stream. Do not reset at first measurement, first mixed step, cohort change, or queue stall. Run separately at producer, arrival and visible boundaries, with separately defined eligible token identities. Output events, reasoning-only traces, successful completion and verified tools are distinct. A stalled client has no finite guaranteed arrival bound without additional assumptions.

## What the source measures

Paths below are relative to reference-wave8/control-plane/src. The supplied v3d gateway is the only scheduler modeled.

- scheduler.rs 651–744 keeps the latest 400 repeated timestamps. begin_step clears on discontinuity. record checks the *previous* oldest and gap and returns a Boolean, then drains and extends. slack uses a clamped EMA to forecast steps, subtracts pace before the first observation and reserves up to two extra tool costs. It does consider individual ties. The tests at 1405–1440 address local deadlines. The input to grant at 756–840 is an estimate, with no original decoder offer.
- ffi.rs 1793–1858 increments step_count on accepted sink events, including potentially empty text. http.rs 1715–1735 handles visible content, reasoning and pending tool events separately. ffi.rs 2708–2743 measures a synchronous engine call after the fabric gate, updates EMAs and advances the step id. The mixed EMA subtracts fixed and decode estimates, and the count EMA uses integer smoothing (2537–2571). Neither bounds the next step, the full wall gap or delivery.
- ffi.rs 3750–3754, 3768 starts with empty history and a reserved tool. The prefill path applies output without a window record (4572–4583, also 4382–4389). Standalone pure decode takes a new step id and calls record_if_active without begin_step (3878–3912, 3960–3981). After mixed, a normal pure step therefore skips recording. On mixed reentry the discontinuity clears the ring. In contrast, adaptive yield at 4180–4207 has already called begin_step for that same step, so it can record. See also worker selection at 4843–4863.
- ffi.rs 4046–4078, 4095–4130 and 4171–4242 select the primary, sometimes refresh the cold progress clock and attempt the adaptive grant. A failed grant may yield pure decode or still carry a clamped cold chunk. Nonadaptive work has another path. At 4390–4408 only adaptive nonterminal decoders record and the Boolean goes unused. See 3839–3875 for terminal handling. A fresh estimate gives minimum 96,030 µs × 400 = 38.412 s, so the grant fails, yet the cold fallback can advance 16 rows. This is progress policy, not admission rejection or a runtime measurement.
- d57/REPORT.md §§1.2, 2 item 5 and d57/rust/d57_red_window_gap.rs describe the skipped pure record. I agree on the omission and disagree with treating it as uniformly conservative. The 51-row case below demonstrates the opposite direction. d57/rust/d57_tests.rs 699–725 provides fresh and warm controls. I read these inputs and did not run their Cargo harness.

## Falsification

All examples are conditional scheduling states with a pending long cold request, one nonterminal decoder, reserve enabled, 250 ms budget, cap 512, cold chosen, and age zero or nonbinding. Times and EMAs are synthetic. The tests use integer µs where the source's duration operations are exact for these inputs, with no overflow. For a rejected grant in the burst case, positive age only decreases the already insufficient limit. No claim of reachability from fresh firmware, real wall timing or measured frequency.

| Case | Source arithmetic and outcome | Control |
|---|---|---|
| Missing first token | A prefill delivers at zero. First mixed decision at 1 ms, then 400 one-token steps exactly 25 ms apart with no further gaps. Decode 6 ms, row 1 ms, token EMA 100. Fixed 9 ms, minimum and tool 25 ms. Every grant is 16 rows. EMA samples stay constant. The initial token is absent from the ring, and every recorded step passes the pre-update check. [1 ms,10001 ms) has 399. | Start mixed at zero and the first full window has 400. |
| Pure to mixed | 400 tokens at 0,25,…,9975 ms. At 9976 ms, decode 10 ms, row 250 µs, token EMA 100. With the cleared ring, 51 rows cost exactly 25 ms, finishing at 10001 ms. [1 ms,10001 ms) has 399. | Same full history denies the grant. Finishing by 10000 ms passes. Empty-ring EMA 400 grants 351 rows, matching d57. |
| Burst loss with intact history | Four simultaneous tokens every 100 ms from 0 through 9900 ms. At 9954.350 ms with decode 8 ms, row 25 µs, token EMA 400, the grant is 512. It costs 22.825 ms and returns one. The next three grants fail and immediate 8 ms pure steps each return one. Last four times in µs are 9977175, 9985175, 9993175, 10001175. All four replacements were due at 10000000. [1175,10001175) µs has 399. | Four tokens returned by the first grant pass. The proposed guard with 8 ms recovery and one guaranteed token rejects the 512 rows. |

Lean choices and missed check the restricted empty-ring arithmetic, the concrete violating real-time trace and rejection by the guard. mixed_deadlines proves the startup and per-occurrence arithmetic for every prior mixed count below 400 in the first case. delayed_first_mixed proves failure on the corresponding time sequence. check.py runs all grants and controls, including the intact-ring counterexample. The source connection is manual. No Lean refinement of Rust, floating point, Instant, callback order or physical service is asserted.

## Proposed guard

Keep the original offer plus a per-stream absolute token count and last 400 timestamps across all paths. Include final prefill output. Preserve a sticky violation and a watchdog for missing output. Use an absolute deadline for each required cumulative token count k. Startup has k=400 and deadline A+10−margin for a positive margin. Each observed index i creates k=i+401 by t[i]+10. Only unpaid obligations remain active. Tied times retain their multiplicity. For n already delivered, candidate finish upper bound U and guaranteed additional count b, require for every unpaid obligation

    U + max(0, k−n−b) × p ≤ deadline

Here p is a certified time for one recovery token per protected stream under joint load. Require 400p+margin ≤ 10 and 400p+J ≤ 10, with J bounding the time from any token in a batch to its recorded finish. Every producer, queue, prefill, unrelated dispatch, tool interruption, wait and tail interval must be charged. Use b=0 for an unserved stream or uncertain delivery, b=1 only where guaranteed, and credit actual larger bursts after verification. A new offer joins before committing interfering work. Test all incumbents and the newcomer together. Apply the same check to fallback and nonadaptive paths. A pure step is a recovery option only if its joint bound really holds. Unknown capacity means no hard promise. Refuse or defer new interference explicitly, expose overload, and measure starvation and queue delay. Never silently drop an existing obligation, change token selection or count a rejected offer as a successful run.

Rolling.all_steps proves this by induction on finite guarded runs through E. initial establishes the reserve. advance covers zero work and arbitrary bursts. recovery shows a one-token step bounded by now+p fits existing obligations. certified converts the final ledger to every full window. error_guard allows a prior deadline estimate late by e if U includes the future error and a further e is charged. With symmetric timestamp uncertainty on both endpoints, charge both sides. Round costs up and deadlines down, use checked arithmetic and fail closed on overflow. The proof uses real times and natural counts. It assumes conservative bounds hold. EMA and p99 cannot supply deterministic bounds. A known genuine terminal can instead be checked with the exact criterion, which is less restrictive than maintaining prospective reserve through the end. No proof of schedulability, stream liveness, aggregate success or finite resource costs follows.

## Reproduction and checks

From work/a67, with the supplied cached workspace and no downloads, use the pinned compiler directly. The shell default Lean is a different version.

```sh
export LEAN_NUM_THREADS=1
export LEAN_PATH=$(printf '%s:' "$MATHLIB_DIR"/.lake/packages/*/.lake/build/lib/lean)
taskset -c 4 "$HOME/.elan/toolchains/leanprover--lean4---v4.36.0/bin/lean" -j1 -M2048 Rolling.lean
taskset -c 4 python3 -B check.py
```

Lean 4.36.0 checked all declarations. All 14 printed dependencies are subsets of propext, Classical.choice and Quot.sound. choices needs none. Python 3.15.2 passed controls and 194,476 scaled trace/threshold comparisons against direct integer and midpoint counts, widths 4, thresholds 1–4, end and token count 0–8. Six in-memory mutations of startup, replacement, terminal, right edge, grant slack and guard rank failed checks. No generated output retained. ML scan clean. Performance scan flags only the five offline result prints in check.py. PLAN.md is required by the brief.

SHA-256 for work/a67 artifacts and the three source files, in order.

```
c7476340877834987eacb16c1e346644a40799099792ee02474fd8152775f125  PLAN.md
260b1bdf9102b6b5dc7ee115f0f6cbb58c9850199a536bb5acfd808ac8a2cb91  Rolling.lean
387446618161970777311efaff81815817cc567a581a7e977395fe045a87a91f  check.py
7f115609e94dd11e87c0b2a1aec3838d22efe4dac5cfae27856ee18e78baf0e9  scheduler.rs
f1dc4ff072cbd9303dfd8a8c9d7fe11e43bd46aa3d268cb1cec582355290985b  ffi.rs
e8f5b2e82cb68bb314d00a4b89fb5cdc84b7986b8375c4a33ded6ac59aba5460  http.rs
f097dcee699b7d50d42a2f8c544db94226dfe7e7ebe95a9be2b82cfc8f9746d7  d57/REPORT.md
```

The next independent check is a deterministic clock and mock-backend reproduction against the unchanged gateway, followed by joint service-bound testing only after separate review and authorization. See PLAN.md for the eight-stream hardware protocol. No network, deployment, target access or engine edits.
