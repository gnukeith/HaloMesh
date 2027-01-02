# B07 — realized-earliness debt policy for indivisible minimum cold chunks

**Level: L2 simulation with an L3 host decision core.** Every number below is produced
by a deterministic simulation over an explicit cost model, on CPU 15, with no engine,
no GPU, no network, no cargo and no commits. None of it is a hardware speed.

## 1. Verdict

Per-step duty pacing does defer a minimum 16-row cold chunk forever, and the
consequence is worse than "slow cold prefill": **sessions never start at all.** With
one accepted token per step and eight 409,600-token sessions arriving while others
decode, B05's exact core grants **zero** mixed chunks over a 309,720-step horizon,
leaves 2,867,200 rows of cold work unfinished, and **7 of 8 sessions never produce a
single visible token** — while reporting **zero floor violations**, because a stream
that never starts cannot violate anything.

The debt policy banks only realized early deliveries inside each stream's own
400-token window and spends them on indivisible minimum chunks. On the identical
scenario and horizon it completes **all eight** cold histories, holds the worst
window at exactly **400** tokens, and records **zero violations**.

| Policy (8 sessions, 1 tok/step, 500 s stagger, 309,720 steps) | mixed grants | cold rows left | sessions never started | violations | worst window | max silence |
|---|---:|---:|---:|---:|---:|---:|
| B05 exact core | 0 | 2,867,200 | 7 | 0 | 796 | 12 ms |
| B07 debt, thrifty (min chunk) | 179,200 | 0 | 0 | 0 | 400 | 30 ms |
| B07 debt, greedy (max admissible) | 19,573 | 0 | 0 | 0 | 400 | 247 ms |

B05's silence number is the best in the table **because it never does the work**. A
policy that refuses to prefill has perfect inter-token gaps.

## 2. What the policy is

Per stream, per step, in integer nanoseconds (`src/debt.rs`, 276 lines, no `unsafe`,
no floats, no heap):

* **`t_max`** — B05's exact past obligation (`rolling::stream_t_max`), unchanged.
  Necessary and sufficient for this step given what has already landed.
* **`debt_max`** — latest admissible landing if **every later step is the cheapest
  certified step** `c_cheap = decode + err` delivering tokens at the stream's
  **realized** rate. The charge is step-quantized, `ceil(owed * den / num) * c_cheap`,
  which is exact for the step model and never smaller than A67's per-token form.
* **`bank`** — `debt_max - (now + p_max * b)`: realized earliness against the committed
  pace line, in nanoseconds, signed so a stream in debt is visibly negative.
* **Spend** — `rows = min(rows_before(t_max), rows_before(debt_max),
  rows_before(MIXED_GAP), rows_before(step_budget), cap)`; grant only if
  `rows >= min_rows`. `Thrifty` grants exactly `min_rows`; `Greedy` grants the maximum.

Three properties make the "banked" claim true rather than decorative:

1. `debt_max` reads only `ring[0..len]`, the stream's own last ≤ 400 commits, so
   credit older than the window is structurally unspendable.
2. The planning rate is the **realized** tokens/steps over that same window,
   `(num, den)`. An unobserved rate is `(0,0)`, which is refused, not assumed.
3. A decision whose rate was never observed is labelled `Basis::Estimate`, never
   `Certified` — including for a stream that has just been offered.

Gates preserved: exact past ledger, 400 tokens / 10 s, `CHUNK_MIN = 16`,
`CHUNK_MAX = 512`, `MIXED_GAP = 250 ms`, step budget, typed refusals, and two
independent checkers that must agree.

## 3. Repeated deferrals terminate

The clearest single number in this lane. Same scenario, same horizon:

| policy | 2 sessions | 4 sessions | 8 sessions |
|---|---:|---:|---:|
| B05 exact — longest run of consecutive futile deferrals | 56,876 | 58,556 | 61,916 |
| B07 thrifty | **35** | **35** | **35** |
| B07 greedy | **35** | **35** | **35** |

B05's run equals its total waiting steps: the deferral never ends. The debt policy's
longest futile run is 35 steps at every session count.

## 4. Cold and tool progress

| scenario (8 sessions, 1 tok/step) | policy | mixed grants | cold rows left | sessions never started |
|---|---|---:|---:|---:|
| arrivals staggered 500 s | B05 exact | 0 | 2,867,200 | 7 |
| arrivals staggered 500 s | B07 thrifty | 42,774 | 2,182,816 (horizon) | 6 |
| arrivals staggered 500 s | B07 greedy | 4,844 | 2,107,923 (horizon) | 6 |
| all admitted at once | B05 exact | 0 | 1,176 | 7 |
| all admitted at once | B07 thrifty | 77 | 0 | 0 |

The second block is a second, sharper failure that does not need staggered arrivals:
with all eight sessions admitted together, the first to finish prefill becomes a
decoder, after which every other session needs the mixed path for its **final 168
rows**. Per-step pacing never grants them, so seven sessions are stuck 168 rows short
of their first token.

Tool continuation (a 128-row cold continuation admitted at 450 s while session 0
decodes, 2 accepted tokens per step): B05 192 ms, B07 thrifty 250 ms, B07 greedy
149 ms. All inside the 500 ms target, and the ordering is the real finding: thrifty
buys its 30 ms decode silence by spending eight 16-row chunks, so it serves a short
urgent continuation more slowly than greedy does.

## 5. Uncertified bounds: thrifty is the robust mode

The debt guard is applied only when the bounds are certified, exactly as B05 applies
its own guard. With an uncertified 20 ms step error (2 sessions):

| policy | worst window | violations | decisions labelled uncertified |
|---|---:|---:|---:|
| v3d shipped heuristic | 426 | 0 | — |
| B05 exact core | 398 | **1** | 3,140 |
| B07 thrifty | 406 | 0 | 1,524 |
| B07 greedy | 398 | **1** | 128 |
| B07 oracle (true costs) | 400 | 0 | — |

Spending the largest admissible chunk on an estimate overshoots, and the exact past
ledger cannot catch it. Spending only the indivisible minimum bounds the overshoot.
This reproduces B05's own negative result (the exact core loses to v3d's conservative
heuristic on estimates) and shows the loss is a property of *how much* is spent, not of
exactness.

## 6. Honest overload, and what cannot be prevented

A forced acceptance collapse (one token every third step, 33.2 ms per token against a
25 ms budget) makes the floor unreachable for that stream. The debt policy:

* refuses to add prefill work once the realized rate makes the floor infeasible
  (`deny` = 2,485–6,962 steps), and
* the exact checker still reports the miss (`violated_streams` = 1, worst window 265).

The violation is **reported, not prevented** — credit already spent cannot be
un-spent, and no policy can foresee an unpredicted rate collapse. The refusal is
present even when no cold work is pending; an earlier version of this lane stayed
silent there and the checker caught it.

`impossible_service` (shipped default 70.4 ms decode, 1 token/step) is refused as a
*chunk* decision (`deny` = 143) but the stream still violates, because a chunk-granting
policy cannot stop the engine from decoding below the floor. Refusing admission or
renegotiating the floor is an engine-level decision outside this core.

## 7. Two findings in the shipped code, from read-only inspection

1. **The shipped engine does not defer forever — it forces an unchecked chunk.**
   When `MixedBudget::grant` returns `None` and the cold stream's age reaches
   `MIXED_GAP`, `run_mixed_batch` falls back to
   `remaining.min(cap).clamp(1, HM_MIXED_PREFILL_CHUNK_MIN)` — up to 16 rows with **no
   rolling-window check at all** (`ffi.rs:4195-4230`; independently confirmed by
   `cycle/d57/REPORT.md` §1.2). At the shipped default EMA the minimum step is 96.03 ms
   and `96.03 ms × 400 = 38.4 s > 10 s`, so this path is the normal path, not the
   exception. The debt policy replaces an unchecked forced chunk with a checked grant;
   it does not replace the fallback's *existence*.
2. **`row * n_decode` in `MixedBudget::fixed_and_min` is an allowance, not a cost.**
   `scheduler.rs:769-773` adds one marginal row per decoder "until measured upper
   bounds exist", but B05's harness never spends it, so every policy that ports the
   formula carries a hidden `n × row` safety margin. This lane keeps the charge for
   comparability and exposes it as a switch.

## 8. Controls

* **Harness fidelity.** `harness_reproduces_b05_on_b05_matrix` compares this lane's
  harness against B05's own `sim::run` on 96 (scenario, sessions, policy)
  combinations — steps, clock, grants, defers, denials, refusals, uncertified counts,
  violations and every per-stream field. All equal. The comparison is only reported
  because this control passes.
* **Criterion cross-check.** 194,476 (trace, end, k) verdicts emitted by the Rust
  checkers and re-derived independently in Python from a67's `deadlines`/`count`
  semantics (`xcheck.py`), using a67's half-integer window starts against this lane's
  integer starts: **0 deadline mismatches, 0 window mismatches** over 191,620
  comparable rows.
* **Domain.** Overflow, non-monotone rings, out-of-domain counts and zero rates all
  return typed refusals; nothing wraps and nothing panics.

## 9. Limitations

* Simulation only. The costs (11.06 ms decode, 1 ms/row, 2 ms fixed, 2 ms error) are
  B05's parameters taken from archived client observations, not measurements made here.
* The future bound is **sufficient, not necessary**; it assumes every later step is
  cheap. It is re-validated every step, so a grant cannot outlive its justification,
  but it is not an optimality result.
* The per-stream p99 and max silence reported in the matrix are the **worst** stream's
  values, which is the meaningful aggregate; the full per-stream detail is in
  `out/matrix.txt`.
* The 4- and 8-session staggered rows are horizon-truncated, not completion results.
  The long-horizon test is the completion result.
* The `never_offered` counter exists because `violated_streams` is blind to a session
  that never starts. Any comparison that reports only violations will mis-report this
  failure mode as success.
* No engine change, no hardware claim, no independent review. independent reviewer review still
  required.

## 10. Command and artifacts

```
taskset -c 15 rustc --edition 2024 -O --test work/b07/src/b07.rs -o work/b07/b07_test
ulimit -v 393216 && taskset -c 15 work/b07/b07_test --nocapture
python3 work/b07/xcheck.py work/b07/out/criterion_vectors.txt
```

12 tests, all passing. Peak RSS **20,636 KiB** (bound 384 MiB), wall clock 15.25 s,
one core (CPU 15), no cargo. The build is reproducible: recompiling from source gives a
byte-identical binary, and `out/matrix.txt` and `out/criterion_vectors.txt` are
byte-stable across runs.

| artifact | sha256 |
|---|---|
| `src/b07.rs` (tests, 855 lines) | `ce5d098fc1351e5e338a3e63a9f209d9eab67928b61ae0426acd870069b7dfd7` |
| `src/debt.rs` (decision core, 276 lines) | `8780ab80c80998a19dd3a8f4b78354969ba89327359dacf02b97ccb52b392da7` |
| `src/sim2.rs` (harness, 759 lines) | `f8a33866f87afc4b144a39c0914fe7929be16c67503bc4685810031c0ea6d043` |
| `xcheck.py` (independent criterion, 70 lines) | `b40a477c6b1c5eb35aef0bec33726b13739d8cba13190ea14d8c963861342d79` |
| `b05src/{check,rolling,sim,v3d}.rs` (unmodified copies) | `fb98c2a9…`, `4cb83b85…`, `6e5b8677…`, `c5bf1a02…` |
| `out/full_run.txt` (contains the run's own timing line) | `48665e987ecb04b79a46dd6f8be0b236e00a0dece9ec49ac60683b7eb7a81a7b` |
| `out/matrix.txt` | `88a2ed5fc055fc53c3970f9a43388594542a3ba8ef570f25d033ddb4a67bd4e7` |
| `out/criterion_vectors.txt` | `d399240b3af2b5d20429c12d2f846c931f20e7274a92430aa3d21e9cdfe6dee1` |

The `b05src/` copies are byte-identical to `cycle/b05/src` and were never modified;
`src/b07.rs` includes them by `#[path]` so the comparison runs B05's actual decision
core and checkers, not a re-implementation.

## 11. Next

1. The bank is only as good as the cheap-step bound. Promote to L4 only with a
   **certified** per-step cost bound from the real engine; the EMA in `EmaState` is a
   point estimate and must not be passed where a bound is claimed.
2. Replay recorded mixed-step costs through this core and check the visible trace with
   the same two checkers.
3. Decide thrifty vs greedy per step, not per deployment: thrifty when the cost bound
   is uncertified or a tool continuation is not waiting, greedy when a short cold
   continuation is queued. Both are already implemented and both hold the floor.
4. The engine-level refusal that `impossible_service` needs is not a chunk decision.
   It belongs to admission.