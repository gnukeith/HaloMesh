# D192 REPORT — exact finite-bin speculative sampler (handoff to F)

**Decision for coordinator F.** An exact speculative sampler exists on the finite
`M = 2^53` uniform grid using integer masses, left-closed/right-open inverse-CDF
intervals, an integer-mass acceptance coupling, and state-mixed residual correction:
exhaustive enumeration over 38,268 `(P,Q)` pairs across six grids gives zero target-count
failures (`17,014,149` draw triples). The current engine's strict U2-only acceptance
`u*q_d < p_d` is **not** an exact coupling on this grid: its `ceil` boundary accepts
`q_t*ceil(p_t*M/q_t)` pairs, overshooting target `p_t*M` whenever `p_t<q_t` and
`p_t*M mod q_t != 0` (15,316 pairs in the suite; 22,719 pairs mismatched overall,
including 7,403 with no acceptance overshoot caused by single-draw residual quantization).
The supplied zero-residual witness is reproduced exactly; it is an unnormalized
device/double mismatch, not a normalized finite-bin distribution. No engine file was
modified; CPU/dev-only evidence. **MF9 separately characterizes the current law; this
report does not duplicate that.**

## 1. Inputs, hashes, reproduction

Inputs were read-only and unchanged before/after (`sha256sum -c inputs.sha256`; all OK):

- V = `/tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`:
  - `runtime/src/spec.cpp` `3c601545...31bf3c`
  - `runtime/src/forward.cpp` `49c99a73...dd718`
  - `runtime/src/math.cpp` `ce7a3619...54711`
  - `runtime/src/runtime_internal.hpp` `aeea9068...ef6f7c`
  - `runtime/src/collectives.cpp` `db5700ca...a356`
  - `runtime/src/runtime_ops.hip` `891af0af...13cf3`
- Q/a150 (`compare-v1/a150`): manifest `e74b4597...c8e7eb`; REPORT
  `2fa5dfba...4569`; controls.cpp `0c29a922...755`; oracle.py
  `b290d32e...c23427`; results.txt `be9cffdf...7297d`.
- Common briefs: compare-v1/wave-b.md `157dab62...10017`, compare-v1/brief.md
  `1e3076fa...75b26`, cycle/brief.md `c309e637...7f0a7`, review policy
  `2ff5730f...a81d`, frontier.md `f3d4e9a6...4afb5`, events.md
  `98144eae...f03d`.

Artifacts in `work/d192`: `PLAN.md`, `d192.cpp`, `oracle.py`, `run.sh`,
`inputs.sha256`, `results.txt`, `REPORT.md`, `manifest.sha256`.
Reproduce (core 9 exclusive lock, one job, `ulimit -c 0 -f 16384 -v 665600`,
`TMPDIR=$PWD`, `PYTHONDONTWRITEBYTECODE=1`, no retained binaries):

```sh
cd work/d192 && bash run.sh > results.txt
```

`run.sh` verifies `inputs.sha256`, compiles standalone `d192.cpp` with GCC 16.2.1 and
Clang 23.1.8 (`-std=c++20 -O2 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math
-ffp-contract=off`), runs positive and negative modes, requires byte-identical
compiler output, runs independent `oracle.py`, and re-verifies inputs. Observed:
`RESULT checks=19732936 failures=0`, `CROSS_COMPILER_IDENTICAL g++=clang++`,
`ORACLE RESULT PASS`, `RUN_OK`. No upstream code was executed.

## 2. Boundary semantics read from V

- Uniform grid: `Rng::uniform01()` is `double(next()>>11)*2^-53`
  (`math.cpp:191-199`), i.e. `k/M`, `M=2^53`, `k in [0,M)`, exact binary64.
- Dense inverse CDF: `u = uniform01()*total; acc += p_i; if (u < acc) return i;`
  with `last` positive fallback (`math.cpp:674-687`). In integer mass units this is
  left-closed/right-open `[C_{i-1}, C_i)`, boundary `k=C_i` goes to the next positive
  token, zero-mass tokens are skipped.
- Sharded local scan: `inc > local_target` (`runtime_ops.hip:1800-1872`), fallback
  last positive; residual scan identical (`runtime_ops.hip:1893-1970`). With integer
  prefix `C_i` and `local_target=k` this is the same `[C_{i-1}, C_i)` partition.
- Sharded owner selection: strict `rem < w[r]`, fallback last positive, then
  `local_target = frac * local_sum[owner]` (`collectives.cpp:956-977`). On the grid,
  global boundary `k=W_r` goes to the next positive rank; the combined owner+local
  ranges reproduce the flat left-closed/right-open token intervals (verified for all
  `k` in `BOUNDARIES PASS`).
- Acceptance: strict `u*q_d < p_d` (`forward.cpp:2493-2540` sharded;
  `forward.cpp:3139-3200` dense filtered); equality rejects; second verify draw
  `vrng.uniform01()` is taken on rejection. Residual is `max(p-q,0)`
  (`forward.cpp:2639-2677` CPU fallback; `runtime_ops.hip:1874-1970` GPU) and zero
  residual returns `HM_ENGINE_E_PROTOCOL` (`forward.cpp:2655`).
- RNG seeds: sharded draft `mix64_noadd(seed ^ step*gamma ^ seq<<32 ^
  (emitted*131+1000+depth))` (`spec.cpp:10-17,129-136`); verifier
  `mix64_add(seed ^ step*gamma ^ seq<<32 ^ (emitted+r) ^ 0xD1B54A32D192ED03)`
  (`forward.cpp:496-501,2493-2501`); `Rng` adds gamma before splitmix
  (`math.cpp:191-194`).

## 3. Exact finite-bin construction

State: integer masses `p_t,q_t >= 0` with `sum p_t = sum q_t = M`; intervals
`I^Q_t=[Q_{t-1},Q_t)`, `I^P_t=[P_{t-1},P_t)`; `U1,U2,U3` independent uniform on
`{0,...,M-1}`.

1. **Proposal.** `X = token whose Q-interval contains U1`; offset
   `r = U1 - Q_{X-1} in [0,q_X)`.
2. **Integer-mass acceptance.** Accept iff
   `U2*q_X + r < min(p_X,q_X)*M` (strict; equality rejects). For each token `t`,
   `(U2,r)` ranges over `q_t*M` equiprobable pairs and exactly
   `min(p_t,q_t)*M` are accepted, so accepted mass is `min(p_t,q_t)/M`.
   Relative to the engine rule: for `p_t<q_t`, let `p_t*M = A*q_t + rem`
   (`0 <= rem < q_t`). Engine accepts all `q_t` offsets at `U2=A` when `rem>0`
   (count `ceil`); exact accepts only `r<rem` at `U2=A` and rejects `r=rem`
   equality. When `p_t>=q_t`, both accept all `U2`.
3. **Rejection state.** Only tokens with `q_t>p_t` reject; token `x` has
   `(q_x-p_x)*M` rejection pairs. With `prefix_e[x] = sum_{t<x} max(q_t-p_t,0)`
   and `idx = (U2*q_x+r) - p_x*M`, define
   `j = prefix_e[x]*M + idx in [0,D*M)`, `D = sum max(p_t-q_t,0) =
   sum max(q_t-p_t,0)`. `j` is uniform on `[0,D*M)` given rejection.
4. **Correction.** `W = (j + U3) mod D` is uniform on `[0,D)` (because
   `j mod D` is uniform on `Z_D` and adding independent `U3` mod D leaves it uniform).
   Select `Y` from residual intervals of integer sizes `d_t = max(p_t-q_t,0)`,
   left-closed/right-open, using `W`. Output is `X` on accept, `Y` on reject.
5. **Proof of target preservation.**
   `Pr(out=t) = min(p_t,q_t)/M + (D/M)*(d_t/D) = min(p_t,q_t)/M +
   (p_t-q_t)_+/M = p_t/M`. Target masses are copied and never mutated (`target_unchanged=1`,
   `Q==P` implies `D=0` and all proposals accept, `QeqP_accept_all=1`).
   Draws: proposal `U1`; verify accept uses `U2` only (1 draw); reject uses `U2,U3`
   (2 draws), matching the engine's acceptance-then-residual draw count.
6. **Target-only comparator.** Draw target token `Y` directly from `I^P` with `U2`;
   accept iff `Y==X`; output `Y` always. Exact for any `Q` (including non-normalized
   `Q`), storage = target masses only, one verify draw per row, no residual vector or
   zero-residual error path. Acceptance probability `sum p_t q_t / M^2` versus
   `sum min(p_t,q_t)/M` for full residual.

## 4. Exhaustive finite-grid evidence

`d192.cpp` enumerates every composition of `M` into `N` nonnegative masses for both
`P` and `Q`, then every `(U1,U2,U3)` draw triple for exact/engine and `(U1,U2)` for
target-only, comparing exact integer counts to independent target counts
(`p_t*M^2` for `M^3` draws; `p_t*M` for `M^2` target-only draws). All exact and
target-only counts match; every engine mismatch is recorded.

| M,N | pairs | exact draws | exact fail | target fail | engine mismatch pairs | neg-def pairs | engine error draws |
|---|---:|---:|---:|---:|---:|---:|---:|
| 4,3 | 225 | 14,400 | 0 | 0 | 60 | 42 | 0 |
| 5,3 | 441 | 55,125 | 0 | 0 | 264 | 198 | 0 |
| 6,4 | 7,056 | 1,524,096 | 0 | 0 | 2,460 | 1,368 | 0 |
| 7,3 | 1,296 | 444,528 | 0 | 0 | 975 | 780 | 0 |
| 8,3 | 2,025 | 1,036,800 | 0 | 0 | 1,188 | 936 | 0 |
| 8,4 | 27,225 | 13,939,200 | 0 | 0 | 17,772 | 11,992 | 0 |
| **total** | **38,268** | **17,014,149** | **0** | **0** | **22,719** | **15,316** | **0** |

Accepted-count identities also match predictions exactly:
exact `8,268,645 = sum min(p,q)*M^2`, engine `8,569,295 =
sum M*q_t*ceil(p_t*M/q_t)`, target-only `568,347 = sum p_t*q_t`.
Acceptance rates across the suite: exact full residual `0.485986`, target-only
`0.257854` (`1.885x` lower acceptance), engine `0.503657` (inflated by ceil
overshoot). Non-negative-deficit engine mismatches: `22,719 - 15,316 = 7,403`
(residual single-grid denominator quantization even when acceptance counts align).

Independent Python oracle (`oracle.py`) enumerates all pairs for `(4,3)`, `(5,3)`,
`(8,3)`: `exact_ok = pairs` for all three (`225/225`, `441/441`, `2025/2025`), and
reproduces the engine counterexample `P=(1,7), Q=(3,5), M=8` counts `[72,440]` vs
target `[64,448]`.

## 5. Boundary ties, witnesses, seeded replay

Boundary tests (`BOUNDARIES PASS`, `ACCEPTANCE_BOUNDARIES PASS`):

- CDF endpoints/zero masses: `P=(0,1,0,2,0,5)/8` selects tokens
  `1,3,3,5,5,5,5,5` for `k=0..7`; `k=1` and `k=3` boundaries go to next positive
  tokens; `k=8` / unterminated sums fall back to last positive token; flat strict
  `<`, sharded strict `>`, and owner strict `<` agree for all `k`.
- Acceptance equality: `P=(1,7),Q=(3,5),M=8`, token 0 `p=1,q=3`: `U2=2,r=2` gives
  `2*3+2 = 8 = p*M` and rejects; engine accepts 9 pairs, exact 8 pairs.
  Exact divisibility `P=(2,6),Q=(4,4),M=8`: `U2=4` equality rejects; both engine
  and exact counts match target here (`[128,384]` vs `[16,48]` for M^3/M^2).
- Overshoot pair `P=(1,7),Q=(3,5)`: exact matches `[64,448]`; engine gives
  `[72,440]`, not target.

Supplied Q/a150 witnesses reproduced by source-bound RNG arithmetic
(`WITNESS PASS`):

- Seed `51669520`, Q=(-9.6875,-7.75), P=(-9.9375,-8), T=.6:
  draft `0.028968129040111368` selects token 0; verify
  `0.99999979197750588`; base `q0=0.038082751902985185`,
  `p0=0.038082765770597285` accepts; candidate
  `q0=0.038082785667895025`, `p0=0.038082750732448316` rejects with conditional
  mass `9.1735533780390455e-07`. Device weights `q=(0.0380827859,0.9619172215)`,
  `p=(0.03808274865,0.9619172215)`; device sum `q=1.0000000074505806`,
  `sum p=0.99999997019767761`; GPU residual `0`; CPU canonical ratio
  `wq=wp=0.039590482189855294`, CPU residual `0`. Rejection therefore has no
  correction support (`HM_ENGINE_E_PROTOCOL` branch). On the M=2^53 normalized
  masses derived from the device values (`p_lo=343018905272320`,
  `q_lo=343019240816640`, `D=335544320`, floor `9007190443822567`, rem
  `4272485826560`, engine A `9007190443822568`), both exact residual and
  target-only output token 1 at this seed; engine continues to reject with zero
  residual.
- Seed `5104757`: draft `0.54926578814769855`, verify `0.50000014840466678`;
  `oldp=0.50000023841863594`, `oldq=0.99999952316295548` (base accepts token 0);
  candidate/P=0.5/Q=1 rejects token 0; exact finite-bin and target-only both reject
  token 0 and output token 1 (`exact_accept=0 exact_y=1 target_y=1`).
- Seed `8`: draft `0.73402406744796722`, verify `0.99023844177140885`; exact
  half-open tie at `k=M/2` selects token 1 (token 0 at `M/2-1`).
- Non-normalized witness input is rejected by exact validation
  (`nonnormalized_zero_residual detected=1`).

Separate seeded replay tests (`SEEDED_REPLAY PASS`): source-bound RNG draws reproduce
the listed Q/a150 seed values and the additional seed-8 verify draw; exact sampler
replays identical traces for seeds 42/43 (`traces=8`), M=2^53 replay matches, boundary
equality rejection deterministically corrects to tokens 1 and 3 for `U3=2/3` on the
4-token example, and target input vectors remain unchanged.

## 6. Work and storage: full residual vs target-only

Measured bytes (from `COST` lines; `N = kVocab = 129280`, `M = 2^53`; synthetic
full-support masses, no real weights):

| Strategy | Verifier storage | Residual work | Verify draws | Acceptance law / measured rate |
|---|---|---:|---:|---|
| Exact full residual (compact) | `3*N*8 = 3,102,720 B` (P,Q,residual masses) | O(N) residual build + lookup/scan per reject | 1 accept, 2 reject | `sum min/M`; 0.485986 |
| Exact full residual (this C++ `Prepared`) | `10,342,424 B` measured: P+Q 2,068,480 + interval vectors 6,205,464 + prefix_e 1,034,240 + d_mass 1,034,240 | intervals/prefix built O(N); linear residual lookup in large path (binary search possible with extra cumulative 8N) | 1 accept, 2 reject | same |
| Exact target-only | `1*N*8 = 1,034,240 B` (P masses; +8N optional cumulative) | none (one target inverse-CDF draw per row) | 1 per row | `sum p_t q_t / M^2`; 0.257854 |
| V engine sharded full residual | `p_probs_buf` 1,034,240 B + `residual_buf` 1,034,240 B; `pending_q_probs` 1,034,240 B/row; `spec_q_logits` slab `64*43104*4 = 11,034,624 B/rank` | residual sum + residual sample kernels scan local vocab twice + 3-float sum exchange + owner/token exchanges (`runtime_ops.hip:1874-1970`, `collectives.cpp:956-977,1104-1127`) | 1 accept, 2 reject | current quantized/float law (MF9 scope) |

Small measured pair `P=(3,5),Q=(4,4),M=8`: full exact accepts `56/64` `(U1,U2)`
pairs; engine accepts `56/64`; target-only accepts `32/64`. Full-residual CPU fallback
also gathers two FP32 full rows (`1,034,240 B` logical) and builds P/Q/residual
doubles (`3*1,034,240 B`) (`forward.cpp:2644-2657`, `runtime_internal.hpp:1388-1392`).
Target-only needs only target masses at verification and never computes or stores a
residual, but acceptance can be substantially lower than min-coupling acceptance
(always `sum p q <= sum min`, equality only when degenerate one-hot-like cases).

## 7. Impossible requirements

1. **Exact target under engine strict U2-only acceptance + nonnegative residual.**
   For `p_t<q_t`, engine accepts `A_t=ceil(p_t*M/q_t)` U2 values, so accepted pairs
   `q_t*A_t = p_t*M + s_t` with `s_t>0` whenever `p_t*M mod q_t != 0`. Accepted mass
   already exceeds target `p_t/M`; no nonnegative correction can remove it. Explicit
   counterexample `P=(1,7),Q=(3,5),M=8` gives engine counts `[72,440]` vs `[64,448]`.
   In the suite 15,316/38,268 pairs have negative deficit; no correction strategy
   (full residual or target-only) can be exact while keeping that acceptance rule.
2. **Zero-residual rejection cannot preserve target.** In normalized finite bins
   `P<=Q` componentwise forces `P=Q` (`D=0`) and there is no rejection under either
   rule. In the supplied witness, device `P,Q` are not normalized (`sum_p != 1`,
   `sum_q != 1`), `P<=Q` on both active tokens, and GPU/CPU residual sums are exactly
   0; any rejection has no correction mass and preserving "unchanged target" is
   impossible without changing/normalizing P. Exact model must reject the invalid
   tuple (`nonnormalized_zero_residual detected=1`).
3. **Exact residual sampling from one fresh M-grid uniform.** If `D` does not divide
   `M` (or `M*d_t/D` is non-integer), a single `M`-point inverse-CDF draw cannot
   realize `d_t/D` exactly: negative control `M=8,D=3` gives counts `3,3,2`, not
   `1/3` each. Our state-mixed `W=(j+U3) mod D` is exactly uniform on `[0,D)`
   marginally over uniform `j in [0,D*M)`, hence exact target; conditional on a
   fixed rejection pair `j`, `U3 mod D` is biased when `D` does not divide `M`.
   Conditional residual exactness per fixed rejection pair would require variable
   rejection sampling (unbounded draws) or another random grid; fixed single-draw
   conditional exactness is impossible.
4. **Exact integer coupling without engine state/protocol changes.** V stores only
   `dq.q_d` per sharded proposal row (`spec.cpp:170-183`) and exchanges token+raw
   logit (`collectives.cpp:1034-1087`); no proposal offset `r` or integer masses are
   carried. Reproducing the exact coupling in V requires extra per-row state or
   wire fields and integer/u128 arithmetic, so it is not achievable under "do not
   modify engine".
5. **Exact target plus byte-identical current seeded replay.** Engine boundary ceil,
   float/double differences, and zero-residual fallback change decisions at known
   seeds (`51669520`: base accepts token 0, candidate rejects with protocol error;
   `5104757`: base accepts token 0, exact/candidate output token 1; equality
   `U2*q+r = pM` rejects only in exact coupling). Exactness and identical current
   seeded replay cannot both hold without pinning a new quantized contract.

## 8. Scope, limits, disposition

- Evidence level: **L1 math + L2 exhaustive CPU simulation + L3 host compiled
  (GCC/Clang) tests**. No HIP/GPU device, no model weights/checkpoints, no network,
  no cluster/hardware/timing/speed claim, no Rust/Cargo.
- Current engine-law characterization (rounding, real-data incidence, TV) is owned
  by MF9 and not claimed here. The M=2^53 witness masses are a stated nearest-integer
  normalization of Q/a150 device weights; exhaustive enumeration covers only
  `M<=8,N<=4`; large-grid identity is checked algebraically and by seeded traces.
- Disposition: hand exact construction, exhaustive counts, witness/seed evidence,
  impossible requirements and full-residual/target-only work-storage comparison to
  coordinator F. Retain as reference oracle; fallback is current pinned V unchanged.
  No promotion, engine edit, deployment, or self-approval; any future engine contract
  needs independent paired review and matched guarded hardware trials.
