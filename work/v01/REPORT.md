# V01 REPORT | Reachability of the D86 sharded-sampling mismatches

Verification lead V01. Lane: correctness of the sharded speculative sampling path in
`reference-v8/kernels`. Owns `work/v01/`. CPU 8, one job. No device, no weights, no
network, no approvals, no repo edits, no writes outside `work/v01/`.

## Verdict in one paragraph

D86's four claimed full-vocabulary mismatch classes are real, and none of them is a
harness or launch-order artifact. Two of them need a deliberately hostile row to be
exhibited at a high rate, and I say which and why; the mechanism behind each is general.
But they are not four defects: they are **two**, and D86 does not separate them. **RC1** is a single round-to-nearest `double -> float`
cast of `local_target` at `collectives.cpp:974`; it explains D86's draft, bonus and
residual mismatches and it has a provably exact, zero-device-cost correction. **RC2** is
the FP32 per-thread reduction losing mass in `sum_v`; it explains D86's reduction-hostile
bonus mismatch and its acceptance flip, it is *not* fixable by any rounding change, and
it is systematically biased. I reproduce three of D86's witnesses bit-for-bit with an
independently written harness (`seed=261` draft, `seed=398` bonus, `seed=28`
reduction-hostile, `seed=799926` acceptance). D86's test 6 is **not** a mismatch at all:
the production CPU fallback returns the correct token, so it is a latency cliff, not a
correctness defect. D86's test 7 audits a proposed certificate from `a77`, which is
outside my inputs and outside v8.

---

## 1. What I actually verified, and how

**Production host code is extracted verbatim, not retyped.** `extract.sh` pulls exact
line ranges out of `reference-v8/kernels/runtime/src` after checking the SHA256 of each
source file, and writes `prod_extract.hpp`:

| Extracted | Source | Lines |
|---|---|---|
| `SampleParams`, `Rng`, `spec_unfiltered`, `spec_inv_temp`, `ShardedSoftmaxGlobal` | `runtime_internal.hpp` | 106, 375-381, 388-396, 1621-1626, 2001-2009 |
| `split32_extents`, `split32_offset`, `Rng::next/uniform01/exponential`, `build_distribution`, `sample_distribution` | `math.cpp` | 19-27, 191-204, 428-672, 674-687 |
| `combine_sharded_softmax_stats`, `select_sharded_owner` | `collectives.cpp` | 928-979 |
| `mix64` (add / splitmix variant) | `forward.cpp` | 496-501 |
| `mix64` (no-add variant) | `spec.cpp` | 12-19 |

**One deliberate deviation.** Production `math.cpp:418-425` `exact_exp_into` dispatches to
a thread pool when `n >= 4096`. Each `out[i]` is the same independent expression
`std::exp(double(logits[i]) * inv_t - maxv)`, so threading cannot change any value. I
substituted the serial form and **asserted** value equality (`T0
exact_exp_into_serial_equals_formula=1`). No other production host function is altered.

**The four HIP kernels are re-derived from source, not copied from D86.** Launch geometry
is `blockDim.x = 256` (`runtime_ops.hip:5466-5497`). My emulation cites its source line:
`block_sum`/`block_max`/`block_any` (`runtime_ops.hip:76-110`), the stats body
(`1717-1799`), the shard sampler (`1800-1873`), the residual sum (`1874-1892`) and the
residual sampler (`1893-1975`). `__shfl_down` is emulated with the HIP clamp-to-self
rule, so `new[i] = old[i] OP (lane+o < 32 ? old[base+lane+o] : old[i])`.

**Self-checks that make the harness trustworthy (`T0`).**

- My rounding-mode variant of `select_sharded_owner` is bit-identical to the extracted
  production function on 50,000 pseudo-random `(w, local_sum, u)` triples: 0 mismatches.
- My thread-level kernel emulation and my per-tile precomputation agree on 700
  `local_target` values over a mixed weight vector: 0 mismatches.
- With all weights exactly `1.0`, `inc[t] = t+1` exactly, so the sampler must return
  `floor(local_target)`: 0 mismatches in 10,000 checks.

**I read D86's harness and found it faithful.** `PrecompSampler` reproduces the kernel's
warp-scan order, `warp_off` accumulation order, `tile_total` order, the `sh_last`
highest-positive-lane rule, the `last_pos` fallback and the `min`-over-warps of
`ctz(hit_mask)`. `combine_stats` and `select_owner` match `collectives.cpp` exactly.
`prod_draft`/`prod_bonus` match the production seed expressions exactly. **D86 has no
launch-order artifact.** I found one weakness and one deviation:

- D86's residual test seeds a bare `Rng(seed)` instead of the production
  `mix64_fwd(seed ^ step*PHI ^ seq<<32 ^ (emitted+r) ^ DOM)`, so its residual seed is not
  a production seed. My `T4` uses the production stream and still finds the mismatch.
- D86's `ref_indep.hpp` replaces the threaded `exact_exp_into` with a serial loop. As
  above this is value-preserving, and D86's `ref_vs_scalar_full equal=1` check plus my own
  `T0` confirm it.

**Ownership and launch-order checks I ran and cleared.** These are the places a
harness-level artifact could have hidden, so I state them explicitly:

- `bt.local_max_me` is captured as `ps.local_max[me]` (`forward.cpp:2549`) but is only
  consumed when `bt.owner == me` (`forward.cpp:2707-2711`), so it always equals
  `ps.local_max[owner]`. Same for the draft path (`spec.cpp:133-136`).
- In `k_logits_sample_shard` the tile gate `running_sum + tile_total > p.local_target`
  (`runtime_ops.hip:1840`) is block-uniform: every thread computes the identical
  `running_sum` and the identical `tile_total` from the shared `warp_sums`, so the
  `__syncthreads()` inside the branch cannot diverge.
- `warp_sums[warp]` (lane 31) and `sh_last[warp]` (lane 0) are both written before the
  same `__syncthreads()` (`1824-1831`), and the trailing `__syncthreads()` at `1848`
  prevents a fast warp from overwriting them before a slow warp reads them on the next
  tile.
- `sh_hit` is written before its own `__syncthreads()` (`1841-1847`), and the
  `if (best == 256u && h < 256u) best = h;` reduction plus `__builtin_ctz` yields the
  lowest tile-local index, matching a linear scan.
- `kSpecQMaxHeadRows = 43104` (`runtime_internal.hpp:133`) admits rank 2's
  `head_rows = 43072`, so the `head_rows <= kSpecQMaxHeadRows` guard in `spec_q_reserve`
  does not exclude any rank.

**Independent confirmation.** I compiled D86's `review_test.cpp` read-only into
`work/v01/d86run` and recorded its output. It exits `REVIEW_TEST_OK`, and its witnesses
are *identical* to mine:

| Class | D86 | V01 (independent) |
|---|---|---|
| flat draft | `seed=261 dense=7931 prod=7932` | `T1 seed=261 dense=7931 prod_rn=7932` |
| flat bonus | `seed=398 dense=17913 prod=17914` | `T3 seed=398 dense=17913 prod_rn=17914` |
| reduction-hostile bonus | `seed=28 dense=215 prod=214` | `T11 seed=28 dense=215 prod_rn=214` |
| acceptance | `seed=799926 tok=129 dense=0 prod=1` | `T6 seed=799926 tok=129 dense=0 prod=1` |

Two independently written harnesses landing on the same seeds is strong evidence that
the effect is a property of the source, not of either harness.

---

## 2. Reachability: the gate chain is open for every class

The sharded route is enabled by `spec_q_reserve` (`spec.cpp:47-66`) iff
`spec_unfiltered(sp)` holds, which is `temperature > 0 && top_k == 0 &&
!(top_p > 0 && top_p < 1)` (`runtime_internal.hpp:1621-1623`, verified `T7`), plus a
free Q-slab row, `1 <= count <= kMaxDraftBlock`, `head_rows <= kSpecQMaxHeadRows = 43104`
and `rank < 3`. `verify_sharded_unfiltered_batch` (`forward.cpp:2354-2403`) additionally
needs `run.count > 1`, `!pending_q_deterministic`, and
`pending_q_sharded_count >= run.count - 1`.

Every one of those is a *default* for unfiltered temperature sampling. **The sharded path
is the ordinary path for `temperature > 0, top_k = 0, top_p = 1` with a speculative run of
more than one row.** No fixture is needed to reach it.

The contract being violated is the repo's own dense host law, and it uses the *same*
seed and the *same* draw indices:

- draft: `spec.cpp:641-650` - `build_distribution` + `sample_distribution` with
  `mix64_spec(seed ^ step*PHI ^ seq<<32 ^ (emitted*131+1000+depth))`;
- verify: `forward.cpp:3133-3199` - `Rng vrng(mix64_fwd(seed ^ step*PHI ^ seq<<32 ^
  (emitted+r) ^ DOM))`, acceptance on draw 1, residual on draw 2, bonus on draw 1.

The sharded path consumes exactly those draws in exactly those positions. So a
disagreement is a genuine same-seed, same-draw divergence, not a stream misalignment.

---

## 3. The two root causes, with arithmetic-only witnesses

### RC1 - round-to-nearest cast of `local_target` (`collectives.cpp:974`)

```
local_target = float(frac * double(local_sum[owner]));   // round-to-nearest
```

The kernel then tests `inc > p.local_target` (`runtime_ops.hip:1843`) and
`running_sum + tile_total > p.local_target` (`1840`), where `inc`, `running_sum` and
`tile_total` are all binary32. Round-to-nearest can place `local_target` **above** the
exact target, which moves the strict `>` test across a bucket boundary.

**Arithmetic-only witness (no transcendental library involved).** Flat row: every logit
`0`, so every kernel weight is `expf(0) = 1` exactly and every FP32 tile prefix is an
exact integer. `T=1`, `V=129280`, shards `43104/43104/43072`. Production parameters
`step_id=1, seq_id=1, emitted=1, depth=0`, user `seed=261`:

```
u                = 0x3faf69f2c5fd40f0
exact target     = 0x40befbfff4484a8e  = 7931.999821203424
local_target RN  = 0x45f7e000          = 7932.0          <-- rounded UP across the boundary
local_target flr = 0x45f7dfff          = 7931.99951171875
dense reference  = 7931
production RN    = 7932
production flr   = 7931
```

`7932 - 7931.99982 = 1.79e-4`, which is under half an ulp of `7932`
(`ulp(7932) = 2^-11 = 4.88e-4`), so round-to-nearest lands exactly on `7932.0` and the
strict `>` test picks token 7932. Nothing here depends on `expf` or `exp` beyond
`expf(0) = 1`.

**A non-flat, non-uniform arithmetic-exact witness.** `T8`: logits `0` on a stride-15
lattice of 8192 tokens, `-1000` elsewhere. Every weight is exactly `1.0` or `0.0`
(0 violations over all 129280 entries). `seed=8656`: exact target `1260.9999621930674`,
`lt_rn = 1261.0`, dense `18900`, production RN `18915`, production floor `18900`. The
15-token delta is exactly one lattice step.

**Rates, and the discriminating controls.** All rows are arithmetic-exact, so RC1 is the
*only* error source and the floor correction must drive the count to zero:

| Row / draw | RN (production) | FLOOR | CEIL | EPS (wrong fix) | NOCAST |
|---|---|---|---|---|---|
| flat draft (`T2`, 400k) | **371** (9.275e-4) | **0** | 734 | 1097 | 0 |
| flat bonus (`T3`, 400k) | **374** (9.35e-4) | **0** | - | - | 0 |
| power-of-two residual (`T4`, 400k) | **14** (3.5e-5) | **0** | - | - | 0 |
| stride-15 lattice draft (`T8`, 400k) | **26** (6.5e-5) | **0** | 45 | - | 0 |

`CEIL` is worse than `RN` and `EPS` (a one-ulp upward nudge, i.e. the shape of a naive
"add an epsilon" fix) is worse still. `NOCAST` - keeping the target in double - is 0,
which isolates the cast as the sole cause on these rows.

**The correction is provably exact for its own step.** The floor lemma: for any binary32
`b` and any real `y >= 0`, `b > floor32(y)` iff `b > y`, because `floor32(y)` is the
largest binary32 not exceeding `y`. Therefore with `local_target = floor32(x)` both
kernel predicates become exactly the double comparisons `inc > x` and
`running_sum + tile_total > x`. `T10` checks it: `floor_above_exact = 0 / 2,000,000` and
`floor_lemma_violations = 0` over 400,000 targets x 9 neighbouring floats (3.6M pairs).
`T10` also shows round-to-nearest rounds **up** on 1,000,036 of 2,000,000 uniform targets,
i.e. the failure direction is reached half the time.

### RC2 - FP32 per-thread reduction loses mass in `sum_v`

`k_logits_softmax_stats` (`runtime_ops.hip:1748-1752`) and `k_logits_verify_stats`
(`1785-1789`) accumulate `sum += expf(row[c]*inv_t - m)` per thread in FP32 over a
stride-256 loop, then `block_sum`. A thread whose running sum is large absorbs small
terms. `combine_sharded_softmax_stats` then forms `sum_v` from those three FP32 sums in
double (`collectives.cpp:945-953`), so `sum_v` inherits the loss, and `sum_v` scales both
the owner selection and `local_target`, and normalises `p_d` and `q_d`.

**Witness (`T11`).** 256 tokens at logit `0`, the rest at `-17.32868` (so
`expf(-17.32868) = 2.98e-8 < 2^-24`, robust to any libm within 2^-22 relative). Shard 0's
per-thread sums are `1.0 + 2.98e-8 -> 1.0`, so `local_sum[0] = 256` exactly and
`sum_v = 256.0025682435872` against a true double sum of `256.00384521484375`
(relative loss `4.988e-6`). Production parameters `step_id=2, seq_id=1, emitted=1, r=3`,
`seed=28`: dense `215`, production `214`, production-floor `214`, production-nocast `214`.

**The discriminating control that separates RC1 from RC2:**

| Row / draw | RN | FLOOR | CEIL | NOCAST |
|---|---|---|---|---|
| reduction-hostile bonus (`T11`, 400k) | **278** | **279** | 274 | **279** |

`FLOOR` and `NOCAST` do **not** help. This class is not the cast. The direction is also
systematic, not random: production picks one token *earlier* in every witness
(215->214, 61->60, 126->125), because `sum_v` is too small so `rem = u * sum_v` is too
small so `local_target` is too small.

**Acceptance (`T6`) is the same root cause.** `p_d` and `q_d` are both `1/sum_v`-scaled
(`spec.cpp:171-180`, `forward.cpp:2510-2516`). On the two-row hostile fixture,
`q_sum_v` is low by `2.494e-6` and `p_sum_v` by `4.988e-6`, so the acceptance ratio moves
from `0.9999924899275623` to `0.9999949839471644` - a flip window of `2.494e-6`. Measured:
**7 acceptance flips in 3,999,971 eligible draws (1.75e-6)**, every one in the direction
dense=reject / production=accept. That is not a rounding artifact; it is a biased
acceptance probability, and accepting where the reference rejects changes the emitted
token stream.

---

## 4. RC3 - FP32 tile-prefix absorption, which D86 does not claim but which dominates

This is not one of D86's four classes, but it is the largest term on a realistic row and
it is a *distribution bias*, not an identical-draw disagreement.

**Exact characterisation.** Token `t` inside a tile is selectable iff
`inc[t] > inc[prev_pos(t)]`, where `prev_pos(t)` is the largest positive index below `t`
in the same tile. When `w[t]` is smaller than the local binary32 ulp of the prefix,
`inc[t] == inc[prev_pos(t)]` and the token can **never** be the smallest hit, so it can
never be emitted. Its mass is silently handed to its left tile-mate.

| Row | unreachable tokens | lost weight (shard 0) | relative |
|---|---|---|---|
| flat (`T5`) | **0** / 43104 | 0 | 0 |
| hostile 256+tail (`T5`) | 42848 / 43104 in shard 0; 0 in shards 1,2 | `1.276969224647928e-3` | 4.988e-6 of shard 0 |
| synthetic 30-nat geometric decay, `T=0.7` (`T5`) | **45049 / 129280 (34.8%)** | `0.3660489009282628` | **1.213e-4** of `sum_v` |

The flat row giving exactly 0 is the control that proves the measurement itself is sound.
The hostile row's `4.988e-6` matches the `T11` `sum_v` loss exactly, which cross-validates
both measurements as the same phenomenon seen twice.

**Consequence for the cast fix on a realistic row (`T9`).** On the same geometric row:

| Comparison | RN | FLOOR | NOCAST |
|---|---|---|---|
| vs dense double law (200k) | 519 (2.595e-3) | 398 (1.99e-3) | 398 |
| vs same-weights exact arithmetic (200k) | 317 (1.585e-3) | 360 (1.8e-3) | - |

Read honestly: on this row the cast is **not** the dominant term, and `FLOOR` is a modest
win against the dense law and a slight loss against the same-weights exact reference. The
mechanism is that the FP32 prefixes are systematically *below* the exact prefixes, so a
target biased slightly upward (round-to-nearest) partially compensates the absorption.
Removing the cast removes that accidental compensation. **The cast is still a defect and
the fix is still correct for its own step; it simply does not buy exact parity on a row
whose prefixes are not exact.**

---

## 5. Separation: identical-draw disagreement vs distribution bias vs test contract

**Identical-draw disagreement (real, measured).** Same seed, same draw index, different
token. RC1 on arithmetic-exact rows: 9.275e-4 (flat draft), 9.35e-4 (flat bonus),
3.5e-5 (power-of-two residual), 6.5e-5 (lattice draft). RC2: 6.95e-4
(reduction-hostile bonus), 1.75e-6 (acceptance). RC3-dominated: 2.595e-3 vs dense on the
synthetic geometric row. **All of these are genuine contract violations of the repo's own
dense host law.**

**Distribution bias (real, measured, and the more serious of the two kinds).** RC2 is
one-sided: production picks earlier (all three `T11` witnesses) and over-accepts (all
seven `T6` flips). RC3 is one-sided: 34.8% of tokens on the synthetic geometric row can
never be emitted, carrying 1.213e-4 of the mass, which is handed to their left tile-mates.
A one-sided error does not average out over a long run; it is a permanent tilt of the
sampled law.

**Test-contract claims (not v8 defects).**

- D86 test 6 (`UNDERFLOW_RESIDUAL`): the FP32 residual sums are all exactly 0 while the
  double residual is `7.6676e-53`, so production takes the CPU all-gather fallback at
  `forward.cpp:2583-2609`. I read that path: it rebuilds both distributions with
  `build_distribution`, forms the residual, and samples with the *same* `rt.u_res` draw,
  returning the correct token. **Not a mismatch.** It is a latency cliff: two 517120-byte
  all-gathers plus two full `build_distribution` calls on the critical path. It also needs
  the entire FP32 residual to be exactly zero, i.e. residual mass below ~1e-38, which is
  not a realistic-model condition. Reachability: yes in principle; incidence: unknown and
  probably nil.
- D86 test 7 (`CERT_GUARD`): audits a proposed ideal-binary64 certificate from `a77`.
  `a77` is outside my assigned inputs, so I do not verify D86's fidelity to it and I make
  no claim about it. It is not a v8 defect.
- D86's `assert(max_err < 0x1p-29)` and its `hits=2096/2640` are properties of a
  *proposal*, not of the shipped path.

**A contract observation that matters.** The sharded sampler implements a *well-defined*
discrete law: "the FP32-tile-prefix bucket containing `u * sum_v`". Once RC1 is fixed,
that law is exact and reproducible. What it is *not* is the dense double law. So the repo
faces a choice it should make explicitly: either declare the FP32 bucket structure as the
contract (and make the host reference a device-equivalent float-prefix reference, which
would make the existing tolerance-based host tests meaningful), or raise the prefix
precision. Today the tests compare against a reference the implementation was never
capable of matching bit-for-bit, which is why they need tolerances.

---

## 6. Highest-impact error: correction, controls, first stage, device test

**Highest-impact defect: RC1, the round-to-nearest cast at `collectives.cpp:974`.** It is
the only one of D86's claimed classes that is an outright implementation error rather than
a declared-precision consequence; it has a provably exact correction at zero device cost;
and it is the common root cause of three of D86's four classes, so D86's four
"mismatches" are two bugs and one of them is trivial. **It is not the highest-impact
disagreement source on a realistic row** - that is RC3, and I say so above rather than
claiming the fix delivers parity.

**Precise correction** (`collectives.cpp:974`, inside `select_sharded_owner`):

```cpp
// before
local_target = float(frac * double(local_sum[owner]));

// after
const double x = frac * double(local_sum[owner]);
float lt = float(x);
if (double(lt) > x) lt = std::nextafter(lt, 0.f);   // floor to binary32
local_target = lt;
```

`frac >= 0` and `local_sum >= 0` are guaranteed by the preceding clamp and by
`combine_sharded_softmax_stats` rejecting `local_sum < 0`, so `x >= 0` and the guard only
fires when round-to-nearest went up. When `frac == 1.0`, `x == local_sum[owner]` is
already a binary32, no adjustment occurs, and the sampler's `last_pos` fallback is
unchanged. Cost: one host `nextafterf` per sharded row. **No kernel change, no extra
launch, no extra bytes on the wire** (`local_target` is already a `float` in
`SampleShardParams`).

**Distinguishing controls, all present in `work/v01/v01_probe.cpp`.**

1. RN / FLOOR / CEIL / EPS / NOCAST on four arithmetic-exact rows. FLOOR and NOCAST must
   both be 0; CEIL must exceed RN; EPS must exceed CEIL. (`T2`, `T3`, `T4`, `T8`)
2. Floor lemma: `b > floor32(y)` iff `b > y` for binary32 `b`. 0 violations in 3.6M pairs.
   (`T10`)
3. `floor32` never exceeds the exact target. 0 violations in 2M. (`T10`)
4. RC2 must be *immune* to the fix: on the reduction-hostile row, FLOOR and NOCAST must
   not drop to zero. (`T11` - this is the control that keeps the two root causes apart)
5. Unreachable-token count must be 0 on the flat row and non-zero on the hostile and
   geometric rows, so the RC3 measurement is provably not a false positive. (`T5`)
6. My variant must be bit-identical to the extracted production function in RN mode.
   (`T0`)

**First stage to instrument: host, `select_sharded_owner` at `collectives.cpp:974`,**
after `exchange_softmax_stats` and before the `logits_sample_shard` launch. RC1 is
entirely host-side, so **its fix and its verification need no device at all** - the
existing CPU emulation is sufficient. RC2 and RC3 live in the device kernels
(`runtime_ops.hip:1748-1752`, `1785-1789`, `1811-1846`) and do need a device.

**Proposed device test (staged, read-only, no approval from me).**

- *Stage 0, host only.* Apply the correction, rerun `v01_probe`. Expect `T2/experiment/T4/T8`
  FLOOR = 0, `T11` unchanged (278/279/279), `T5` unchanged. No device needed.
- *Stage 1, device bit-level.* Pin binary, libm, ISA, wave32 mode, no FMA contraction.
  Replay the four witnesses (`T1 seed=261` draft, `T3 seed=398` bonus, `T4 seed=16166`
  residual, `T8 seed=8656` draft) and compare `out_tokens` against my emulator's RN value
  bit-for-bit. This validates the *emulation*, not the fix.
- *Stage 2, device prefix structure.* Sweep `local_target` over a dense grid on one shard
  and compare the device token to `sample_precomp`. This validates the RC3 characterisation
  directly.
- *Stage 3, device expf.* Compare device `expf(row*inv_t - local_max)` bits against host
  `expf` on the witness rows and on a real model row. This bounds the exp contribution I
  could not separate on the host.
- *Stage 4, incidence.* A real model row at the production temperature, at least 1e6 draws,
  measuring the RC1 / RC2 / RC3 rates. Only this stage converts "reachable" into
  "measured incidence".

**Smallest next implementation.** Stage 0 plus the three-line correction. It is
same-contract, costs nothing on the device, and is provably exact for the step it
changes. It should not be presented as delivering dense-law parity; that requires the
RC3 decision.

---

## 7. What I could not establish

- Real-model incidence of any class. No weights, no device.
- Whether device `expf` matches host `expf`. No device.
- Whether the device compiler contracts the FP32 reductions. I did not read
  `reference-v8/kernels/runtime/CMakeLists.txt`, so the device flags behind the reduction
  order are unverified from my side. This is a gap for Stage 1, not an assumption.
- Actual wave width on gfx1151. I assumed wave32 throughout; `blockDim.x = 256` is
  confirmed at `runtime_ops.hip:5466-5497`.
- D86's fidelity to `a77` for its test 7 (`a77` is not an input).
- The host-test tolerance claim that the supplied checks allow absolute/L1 errors and
  "90 of 100 matching picks". I did not read
  `reference-v8/kernels/runtime/tests/test_runtime.cpp`, so I do not confirm or deny it.
  If true, it would mean the existing suite cannot detect any of RC1/RC2/RC3 - worth
  checking, but unverified here.
- RC2's real-model magnitude. My `T11` fixture is chosen so `expf(-17.32868) < 2^-24`,
  which makes the loss clean and libm-robust, but it is a fixture. The *mechanism*
  (per-thread FP32 accumulation absorbing small terms) is general; the *rate* is not.

## 8. Negative findings retained

- D86 test 6 is not a correctness defect. The CPU fallback is correct.
- D86 test 7 is out of scope for v8.
- RC1's fix does not reduce disagreement on a realistic row against a same-weights exact
  reference (317 -> 360 of 200k). Recorded rather than omitted.
- D86's residual test uses a non-production seed; my `T4` uses the production stream and
  still reproduces the class.
- No launch-order, race, stale-buffer or shared-memory-reuse artifact was found in
  `k_logits_sample_shard` or `k_logits_sample_residual`. I checked the `__syncthreads()`
  placement around `warp_sums` / `sh_last` / `sh_hit`, the uniformity of the tile gate
  across threads, and the `min`-over-warps reduction.

## 9. Reproduction

```
cd work/v01
bash extract.sh                       # verifies src.sha256, writes prod_extract.hpp
g++ -O2 -std=c++20 -Wall -Wextra -Wno-unused-parameter -o v01_probe v01_probe.cpp
ulimit -f 16384; ulimit -v 4600000
taskset -c 8 ./v01_probe > probe.out 2> probe.err
# D86's own test, compiled read-only, for the record:
cd d86run && g++ -O2 -std=c++20 -I. -o review_test review_test.cpp && taskset -c 8 ./review_test
```

GCC 16.2.1, one job, CPU 8. Both runs exited 0. `probe.err` is empty.

**Determinism check.** I rebuilt from source and ran the whole probe a second time. All 56
output lines were byte-identical to `probe.out`; the only difference was the `exit=0` line
I append to `probe.out` by hand. There is no hidden randomness, no threading in the
measured path, and no dependence on wall-clock or memory layout.


**SHA256 of retained artifacts**

```
a974ac857da30bc7d68d6e5cbe43d0154787fbfbcd9f9ce95e12ad8018b23932  v01_probe.cpp
eedd3f45bfb72daf7b52620b241c5d4f8c455c0130070d167e1e0808d71bbcfa  prod_extract.hpp
8a1567bde5235bdc6a43bb0e24c44e6d50d50276a291839eb498df20485c8575  extract.sh
3ab099c960467177d9fc533996d0340da7a7c67846134dfc13209463a8b00d6a  probe.out
748b197f057abd6d1c1529edd445ce1359cb0c9357da8a5d636d86cd0739bcec  d86run/d86.out
```

**SHA256 of read-only inputs (unchanged)**

```
891af0af8897c3b757b8dd909f43ba1d3b7467be61fe0ba15da0b31056213cf3  runtime_ops.hip
db5700ca38c1e8fe116a91acafdd25becccc9a254ee1882e1dfca899abeda356  collectives.cpp
3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c  spec.cpp
49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718  forward.cpp
ce7a3619a374b1409b6b5b7fb9348360ed0d0d0e574ec2ef470564c4e2544711  math.cpp
aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7c  runtime_internal.hpp
f4b4a5447f7bbcc76c3ccc8ff2f30d878a27209ea78674153f537250024fcb2e  d86/review_test.cpp
96f8929ef8ebcd23b62b04c7ec7c482f4332fad9a4d9d40cc83f6267bcb73442  d86/ref_indep.hpp
```

**Limitations.** Every rate above is a host-reconstructed rate on a synthetic or
arithmetic-exact row. It bounds the mechanism, not the incidence in a loaded model.
No timing, throughput, memory or hardware claim is made anywhere in this report.
