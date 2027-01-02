# D95 review report: A79 fast decision enclosure and bounded exact repair

[Local workflow details omitted.]

## Verdict

The A79 decision enclosure and exact-repair logic in `cycle/a79/check.cpp` match the extracted dense binary64 host reference in all directed tests I ran, including boundaries, ties, subnormal values, zero support, protocol errors, and RNG traces. I found no token, acceptance, status, or draw-trace counterexample under the stated scope.

I do not accept A79's cost claims or a default deployment from this study. `cost.py` omits or undercounts host staging, exact-repair serial handoffs (the residual replay case needs more phases than the opaque `a79 upper`), flag/status field packing, and device fallback/mixed-reject rounds. A79 also compares against the FP32 sharded device path that D86 showed is not output-equivalent to the dense reference, and even in A79's own optimistic all-hit model A79 uses more exchange phases and bytes than the device path at S8 (18 calls / 6528 bytes vs 11 calls / 4608 bytes). Against the dense parity baseline, A79 reduces bytes dramatically in the model, but its exchange and host-staging cost has not been measured against any native parity-qualified baseline.

Assumptions that must hold and were narrowed:
- Bitwise matching scalar host `std::exp`, IEEE binary64 round-to-nearest, no fast-math, and no FMA contraction. `check.cpp` uses the same scalar expression as extracted `math.cpp`. Production `exact_exp_into` uses `ExpPool` threads for `n >= 4096`; source inspection shows identical per-element expression and scalar summation order, but I did not link-build/run the real shared runtime to replay it.
- Unfiltered full support (`top_k == 0`, `top_p == 1`), finite logits, finite temperature > 0, fixed `kVocab = 129280`, `count = 4` (3 drafts + bonus), and `n >= 3`. Greedy (`temperature <= 0`), filtered hot-set `top_k`/`top_p`, nonfinite logits or temperature, other counts or vocab sizes, prefill single-row paths, and device FP32 sharded sampling are not covered by A79's model or tests.
- Candidate parity is with the dense host path (`build_distribution`/`sample_distribution`/`verify_one_row`), not with current production device FP32 outputs. Replacing the device path changes behavior relative to current v8 device outputs (it removes D86's divergences); that is a contract decision, not a pure cost win.

## What I ran and observed

Commands ran with the supplied inputs' digests checked first (`sha256sum -c` passed), release FP flags `-std=c++20 -O2/-O3 -fno-fast-math -ffp-contract=off`, assertions enabled, and `taskset -c 7`.

1. A79 baseline, compiled unmodified in scratch with the same sed extraction as `a79/run.sh`:
   `cycles=24616 errors=3 eager_verify_rows=73888 draws_including_drafts=186125 audited_prefixes=52338688 stops rejection0/1/2/bonus/EOS-cap=14888 2414 527 2944 3840`
   This matches A79's reported counts. Executable size 119704 bytes, max RSS 28 MiB, wall 1.5 s.
2. UBSan trap build of the same `check.cpp` (`-fsanitize=undefined -fsanitize-trap=undefined`): identical output, exit 0, max RSS 28 MiB.
3. Blind directed harness `directed.cpp` includes the actual candidate `check.cpp` verbatim via `#define main` and extracted production `ref.hpp`/`oracle.hpp`. It ran:
   - `BOUNDS cases=134 sum_viol=0 box_viol=0 prefix_viol=0 total_viol=0 res_viol=0 max_sum_rel=9.56746e-12 max_prefix_g=0.657471 max_tot_g=0.0914459 max_res_g=0.330765 max_box_abs=0`
   - `MAXFLOAT checked=1600 bad=0 monobad=0`
   - `SYNTH_DIRECT checked=6848 bad=0`
   - `DIFF rows=17156 drafts=12867 audit_checks=58316907 audit_viol=0 fails=0`
   - `STAT rows=30170 sameMax=563 extraExp=22031924 acc=12866 accFix=58 repair=132 zero=2 early=2 tries=12867,4289,65 miss=0,12,2`
   Directed cases covered small n=3/6/12 grids including -1000, -745, -744, -120, -104, -88, -37, -1, +/-0; full V flat, one-hot, near-boundary tail seeds, 256-mass hostile row, rank-boundary mass, subnormal double exp, forced invalid/zero/subnormal qd, zero/small residual, different draft/target temperatures, extreme finite floats (float max/min, subnormals, 1e38), and random small/full rows. Every run compared token, accepted flag, status, draw trace, and final RNG state against extracted production code.
4. Negative controls: two mutants compiled from copies in `mutants/` failed the harness as expected. `m1_guard` replaced the interval guard with unconditional `return i;` and failed 25 assertions (first: flat direct u=0.5 got 64640, want 64639). `m2_accept` widened fast accept by `1e-9` and failed 2 acceptance cases (`forced_zero_pd`, `tiny_residual_rej`).
5. Cost audit `cost_audit.py` compared `a79/cost.py` with source-faithful call shapes from `collectives.cpp`, `forward.cpp`, and `runtime_ops.hip`. Results are below and in `build_run/cost_audit.log`.

Reproduce with `taskset -c 7 bash run_review.sh` from `work/d95`. A79 baseline can be rebuilt the same way as `run_review.sh` (extraction commands) and compiled directly from `cycle/a79/check.cpp`. A79's own `run.sh` was not executed in its input directory because it creates temp files there; I reproduced its extraction in scratch and ran its baseline and my own mutants.

## Mathematical and correctness review

### Bounds and constants

Let `S_dense` be the production sequential sum of unnormalized `w_i = exp(double(x_i)*inv_t - maxv)` and `S_g` the candidate's three-rank grouped sum. Each is a summation tree of `n <= 129280` nonnegative terms with `w_i <= 1` and at least one `w_i = 1`, so `S >= 1`. Unit roundoff `u = 2^-53`; Higham bound `gamma_{n-1} = (n-1)u/(1-(n-1)u) = 1.435e-11`. Both trees have at most `n-1` additions, so `|S_dense - S_g| <= 2*gamma*S_exact = 2.87e-11*S`, below the 4g radius `4*2^-36 = 5.82e-11` with about 2x margin, and `nextafter` adds ulp margin. This proves the `at(i)` box assumptions for finite inputs in this class:
- Lower bound uses `w_i / z.hi` where `z.hi >= S_dense`; upper bound uses `w_i / max(z.lo, w_i)` where `z.lo <= S_dense` and `w_i <= S_dense`. Round-to-nearest monotonicity makes both bounds conservative, including subnormal underflow (lo can clamp to 0; repair handles it).
- Exact dense normalized probabilities use `fl(w_i * fl(1/S_dense))`; production multiplies by `inv_sum` in the same order. Observed worst synthetic `S` relative difference was 9.57e-12, box violations 0.

Normalized production total and grouped prefix error budget 16g = 2.33e-10:
- Each `p_i` relative rounding plus reciprocal error gives total deviation from 1 bounded by roughly `(n+2)u ~ 1.44e-11`, far below 16g.
- Grouped normalized prefix differs from dense normalized prefix by grouped/dense sum difference and reciprocal/multiply rounding, roughly <= 5e-11 (< 4g), well inside 16g. Observed maxima: prefix 0.657g, total 0.091g.

Residual budget 32g = 4.66e-10:
- Candidate residual weights `max(0, p.w_i*p.inv_g - q.w_i*q.inv_g)` differ from production `max(0, p_i_dense - q_i_dense)` by L1 error bounded by `|S_g-S_d|/S` terms for p and q (about 2*2.87e-11) plus subtraction/multiply rounding, and grouped versus sequential residual prefix adds at most about `gamma_n`, total roughly <= 7.2e-11 (< 5g). Observed max 0.331g.
- `around(idx.sum(), 32g).lo > 0` therefore implies production dense residual `z > 0`; when the condition fails, the candidate skips the fast residual draw and exact repair reproduces production's `z <= 0` error behavior.

### Strict comparisons, ties, boundaries, subnormals, zero support

- Production acceptance is `u * q_d < p_d` (strict). Fast accept `u*b.hi < a.lo` implies strict accept because `q_d <= b.hi` and `a.lo <= p_d`. Fast reject `u*b.lo >= a.hi` implies `u*q_d >= p_d`, so it rejects including equality ties. Ambiguous boxes (`valid == false` or neither fast condition) go to exact repair.
- Production draw selects the first `i` with `u_run < acc` (strict), else the last positive token. Candidate guard requires the cut interval to be separated from both neighbor intervals; equality and near-boundary cases return `-1` and fall back to replay, which computes `target = u*z` and tests `s > target`, equivalent to `u < acc`. Rank selection uses `<= target` which matches skipping equal cumulative boundaries; near boundaries the guard falls back. Synthetic and directed boundary tests found no false hit.
- Subnormal qd: when `q_d` underflows to 0, production returns `HM_ENGINE_E_PROTOCOL` before drawing `u`; candidate repair checks exact `q_d` before drawing and matched. When `q_d` is positive subnormal and `fl(u*q_d) == q_d` on a tie, production rejects and then either samples a positive residual or errors; candidate matched token, error, and draw count (including `stat.zero = 2` in directed runs).
- Zero support: finite logits always give `w_max = exp(0) = 1` and positive sum; all-zero-support residual paths return error before the second draw in both production and candidate. Tested with `-1000`, `-745`, `-744`, subnormal residual, and forced invalid draft.
- Residual uses no division by `z`; it compares unnormalized residual prefixes to `u * sum`. That scale matches production `sample_distribution(residual, rng)` (`u_rng * total`) for both fast and exact paths.
- RNG trace: one draw for draw/accept paths; second draw only after exact `z > 0` check; no draw on invalid qd or d >= vocab; exact repair on fast residual miss reuses the already drawn `v` (`drawn == true`). All directed and baseline trace comparisons matched, including `rng.state == trace.back() + phi`.

### Max exchange field

A 4-byte local max float is sufficient for the binary64 max, not an undercount. For positive finite `inv_t`, `double(x)` is exact and `fl(double(x)*inv_t)` is monotone in float `x` under round-to-nearest. Therefore `max_i fl(double(x_i)*inv_t) == fl(double(max_i x_i)*inv_t)`. Extreme float pairs, subnormals, signed zeros, and temperatures 1e-8 to 3e38 checked bitwise against production maxv with 0 mismatches (`MAXFLOAT checked=1600`). Signed-zero tie behavior can differ only in max sign, not weights, and may cause unnecessary speculation recompute, not a decision change.

## Findings and undercharged cost

### 1. A79 exact repair is not fully charged (high for any cost claim)

`check.cpp`'s fast path avoids ordered handoff, but `exact()`/`replay()` on a repair or miss compute the production sequential dense sum and residual scan. In a distributed implementation, the grouped local sums exchanged in the 8s/32b phases cannot reconstruct `S_dense`; sequential rounding across rank slices requires ordered handoff:
- p and q dense sequential sums can ride together in 3 ordered all-peer phases of 16 bytes (rank0 partial -> rank1 continuation -> rank2 final and broadcast): 48 bytes payload per rank. Accept-only repair plus decision/status vote is at least 4 phases / 52 bytes.
- Residual fast-miss repair also needs exact residual `z` sequential fold (3 phases / 24 bytes), then sequential scan handoff (worst 2 phases / 16 bytes) plus final token/status (1 phase / 4 bytes), for at least 9 phases / 92 bytes per verify row (10 / 96 if status vote is separate).
- `cost.py` only charges `8*h` residual sum bytes and `4*(b+h)` token votes on all-reject paths; it has no conditional repair/miss phase model. The extra `a79 upper` adds opaque constants `3*52+44+3*60` phase-bytes and `35*s` calls (5 phases per row if read as 7 rows) with no field or phase derivation. Assuming `3*60` corresponds to three verify rows, 5 phases / 60 bytes is short of the ~9 phases / 92 bytes needed for exact residual replay, by at least 4 phases / 32 bytes per verify repair row. Even the base all-reject tables assume fast residual hits.
- Directed evidence: 58 `accFix` and 132 `repair()` calls occurred in boundary/subnormal/forced cases, 12 Q/bonus/residual misses; accepted repair rows also require exact sequential sums. Ordinary uniform draws hit repair rarely, but the contract requires every case and cost must charge the fallback when triggered.

### 2. Exchange field coverage is ambiguous or incomplete (high before implementation)

- Draft phases `[4s, 8s, 12s]`: 4s max float and 8s local sum double are sufficient. The 12 bytes/stream has no field map. Candidate `verify` uses the q interval `q.at(d)` from `q.w[d]` and the grouped q sum, not exact normalized `q_d`; broadcasting exact `q_d` as a double would require the dense sequential q sum (ordered handoff) during every draft draw, contradicting the fast path. If the double is `q.w[d]` (token 4 + double 8), all ranks can form the interval; if it is exact `q_d`, cost is undercharged by the draft exact-sum handoff.
- Target phases `[28b, 32b]`: 28 bytes/stream = 4 bytes for each of 4 target rows (16 bytes, max floats) plus 3*4 = 12 unexplained bytes for drafts. If those 12 bytes are draft token IDs already carried in the draft 12s phase, they are double-counted; if they are per-row decisions/status, the field sizes and packing are unspecified. 32 bytes/stream covers four 8-byte local sums; sufficient for grouped rank offsets.
- Token votes `4*(b+h)` provide 4 bytes per stream plus 4 bytes per rejected row. `kVocab=129280 < 2^17` leaves 15 bits in a 32-bit word for accept/reject/error/rollback flags, so packing is possible, but `cost.py` never states it. Device `cyclic_verify_exchange` uses an 8-byte `RowDecision` (token + flags). If flags are not packed into these 4 bytes, or if per-eager-row status/TTL/EOS stop consensus needs separate fields beyond `b+h`, the model undercharges. Protocol errors (invalid d, invalid qd, zero/nonfinite residual) must reach all ranks before rollback and are not in the packet budget.
- Eager per-row decisions for all 3 draft rows are model behavior; how many decision fields are exchanged after the first rejection is not specified. The model charges h residual tokens and b final tokens but not explicit accept bits for accepted draft rows, status bits, or per-row post-stop decisions.

### 3. Device path cost is undercharged in mixed/fallback cases and idealized in others (medium-high)

Source-faithful audit results at S8:
- Mixed reject/hit (`h=1`): `cost.py` reports `(4800, 12)`, source call shapes give `(4632, 13)`. It undercharges one synchronous round (separate residual-token and bonus-token `exchange_sharded_samples` calls) and overcharges bytes by treating residual sums as `4*s` instead of `4*h`. Same one-round undercount for `h=4` (`(4800,12)` vs `(4704,13)`).
- `verify_sharded_unfiltered_batch` groups stats, residual sums, residual tokens, and bonus tokens by `chunk_first`; cross-chunk task sets add extra serial exchange rounds that `cost.py` does not model.
- If float residual sum is `<= 0` or nonfinite, the device path runs the CPU fallback (`forward.cpp:2586,2637-2674`): two `gather_full_logits` calls per fallback stream, each doing local D2H plus RDMA gather, then two host `build_distribution` passes. D86 section 6 proved this is reachable with `-120` logit residual. `cost.py` charges none of this.
- Per-chunk D2H readbacks, `sync_producer`, kernel launches, and EOS/remaining early stops are not modeled. Draft stage fits S8's 96-byte exchange only for `s <= 12`; target stats packing also assumes all rows fall in one head chunk.

### 4. Host staging, compute, and memory are outside the comparison (medium)

`cost.py` prints `staged D2H = 7*V*4 = 3,619,840` bytes per stream, `A79 vector exp = 7*V = 904,960` per stream, and S8 Q memory `24*W*8 = 8,275,968` bytes for A79 host weights versus device active `24*W*4 = 4,137,984` bytes and pool `64*W*4 = 11,034,624` bytes. None of these are included in the bytes/calls comparison or measured in wall time. A79's host binary64 weights require moving sharded logits to host and computing scalar exp; device does FP32 on GPU. The comparison also treats a 7V*8 dense cyclic wire formula as baseline without an end-to-end measured decomposition; no phase fraction or 3x condition is established.

### 5. Comparison baseline has different output semantics (high)

D86 documented FP32 device sharded divergences from the dense binary64 reference (flat draft/bonus mismatches, hostile reduction row, residual underflow, acceptance flip). A79's correctness reference is the dense host path. Thus A79's cost comparison against the device path compares different categorical decisions. The same-contract baseline for A79 is the dense host/cyclic path (huge bytes but similar call count: 19 calls at S8 vs A79 18), or a repaired device path that carries binary64-exact fields and pays corresponding extra bytes/rounds. A79's all-hit model already uses 18 calls/6528 bytes vs device 11/4608 at S8, so A79 loses on rounds and bytes even before host staging and repair; against lossless dense parity it saves bytes in the model but has no measured speed evidence.

### 6. A77 comparison retained negative

A77's model at S8 all-hit is 36 calls / 13440 bytes versus A79 18 / 6528 in the same cost model. A79 does reduce A77 rounds and bytes, but still exceeds the device model in rounds and bytes, and owner-preserving A79 is worse (21 / 7296 all-hit, 27 / 9408 all-reject). A79's own PLAN already rejects local-max speculation as default (`extraExp` 22,031,924 over directed builds; baseline random fraction 0.418656) and reports no hardware qualification. That negative result is preserved.

## Artifacts and checksums

All paths relative to `work/d95`. Inputs verified with `sha256sum -c`: `cycle/a79/inputs.sha256` and `cycle/a77/inputs.sha256` both passed.

```
c2602878e8d471087e0ef7dd2f1d0c9c24e6455d41f695e0651ed378001efe6f  PLAN.md
6fd464680180af896dffc625bb03e851b789ab1afa506843f858dcacaaa836e2  directed.cpp
7f0eb68421b84e32a57e386fd2e7eabd96c5707efc73b172c562d396a9f3e9db  cost_audit.py
226d9c5f47e1465b887a7851724bc1c06e0110c5ca5b841105e56d5a7c385852  run_review.sh
31d60049198f5ac7012914f410a352a6057ec848429040085ff5e903d7728d6b  build/a79_baseline.log
31d60049198f5ac7012914f410a352a6057ec848429040085ff5e903d7728d6b  build/a79_ubsan.log
f90ef232d2e608108f6570d55748e7627673fa8f6e4b631d5e93b22b4cd61b49  build_run/directed.log
5eb37e0e22eb34edb0bfc000ac263a7b5de37f94e2d5773ea4db49f3113317f1  build_run/cost_audit.log
471dcccfe1a363af66d1a2e2a51adf8d9a46b8f9db988755d7a35a4625d37705  build/m1_guard.log
81a34ed80c4e93eba510feb92595cbd18892313327fe3d0b9b7e14a31468e0c6  build/m2_accept.log
```

## Limitations, retention, fallback

No production runtime build, HIP device, network, or real libm cross-version replay was run. The real `ExpPool` threaded path was source-inspected, not linked; the assumption remains that the shipped build uses matched libm and identical FP flags on all ranks. The `a79 upper` split into per-row 52/44/60 bytes is inferred from the constants; its true phase map is undocumented and needs correction or removal. No wall-clock ceiling, 3x condition, or hardware qualification is claimed. Retain A79 only as a sound dense-host enclosure study with honest negative cost against device and unpaid repair/host cost. Any future implementation needs an explicit packet field map, a charged ordered-handoff repair path, matched libm/FP replay, EOS/error/rollback replay, and measured warm controls across solo and 8-stream 409600-token contexts before any default decision.
