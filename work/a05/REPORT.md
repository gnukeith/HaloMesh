# A05 report — exact discrete-mass overlap coupling for the reference-v8 sampled verify row

[Local workflow details omitted.]
Inputs read-only: `../reference-v8`, `../d52-sampling`.
Command: `bash work/a05/run.sh` (builds with `-fno-fast-math -ffp-contract=off
-fexcess-precision=standard -mfpmath=sse`, runs `taskset -c 4 ./a05 all`, exits 0 with
`failures=0`). Law and exhaustive sections are byte-identical across runs; bench timings are not.

## Verdict

**The overlap coupling is exactly law-equal to the unmodified sampler, and it buys nothing.**
The engine already *is* the maximal overlap coupling, evaluated lazily: it accepts with
`min(1, p_d/q_d)` — the largest probability compatible with the emitted law — and only then
builds the residual. An eager fused coupling therefore converts a conditional cost into an
unconditional one and is a net loss on accepted rows. What the work does buy is an exact
audit instrument, and it exposes a real defect: the FP32 sharded path's emitted law differs
from the FP64 path's law by 2^-26 to 2^-22 depending on the row, and its conditional residual
law can be O(1) away — eight to fourteen orders of magnitude larger than the RNG lattice
granularity the coupling question is about.

## 1. What the sampler actually is

Per verify row the engine re-seeds a **row-local** SplitMix64 stream
(`forward.cpp:3141` CPU path, `forward.cpp:2516` sharded path);
`uniform01 = double(next() >> 11) * 0x1.0p-53` (`math.cpp:197-199`). Because the seed is a
pure function of (step, seq, position), a row's draws do not depend on how many draws any
other row consumed — so changing a row's draw count cannot desynchronise anything else. This
is the structural fact that makes any per-row coupling safe to consider.

Two paths, both step functions of one draw:

* CPU FP64 (`forward.cpp:3135-3205`): `build_distribution` then `sample_distribution`
  (`math.cpp:674-687`) — first index with `u < acc_i`, else `last` (terminal mass).
  Draft rows consume two draws; bonus rows one. `top_k`/`top_p` penalties reach only here.
* Sharded FP32 (`forward.cpp:2352-2745`): `select_sharded_owner` (`collectives.cpp:956-978`,
  FP64 over FP32 sums) then `k_logits_sample_shard` / `k_logits_sample_residual`
  (`runtime_ops.hip:1800-2030`) — 256-column tiles, warp `__shfl_up` scans, warp offsets
  accumulated in ascending warp order, gate on `running_sum + tile_total`, first hit in the
  first warp that has one, terminal fallback to the last positive column. Requires
  `spec_unfiltered`.

Host model (`src/fp32_model.hpp`) mirrors every operation order, including the 24-lane
zero/-inf padding in `block_sum`/`block_max` (`runtime_ops.hip:76-101`).

**The model reproduces d52 bit-for-bit on the designated counterexamples.** caseA:
`p_d=0.49948678415651626 q_d=0.49948678788180262`, `r_sums={2.98023224e-08, 2.98023224e-08, 0}`,
FP32 conditional residual masses `0.5/0.5/0` against exact `0/0.997949256458/0.0020507435424`
— all identical to `d52-result.log`. caseB likewise: FP32 picks token 1 where the exact law
picks token 0.

## 2. Exact laws (integer counts, no floating-point probability comparisons)

Both maps are monotone non-decreasing in the draw, verified exhaustively on reduced lattices
and by `law_by_runs` on the real 2^53 lattice. That makes exact counting possible by
bisection: one 53-probe bisection per **distinct** token. The CPU path additionally has an
independent method (`cpu_scan_law`: one scalar bisection per token boundary against the FP64
prefix array, no monotonicity assumption); the two agree exactly on the small row.

Two-draw law over the composite lattice `L^2`: `N_i = A*L*[i==d] + (L-A)*B_i`.
Validated against **direct enumeration** of the composite lattice.

## 3. The coupling

`FusedCoupled` materialises one prefix array over the composite lattice (`K = k1*L + k2`),
with the whole draft-token atom pulled to the front — the maximal overlap block — then the
remaining tokens in index order. One binary search emits a token; there is no accept/reject
branch.

Exhaustive results (`out/a05-all.txt`, V=768, shard and CPU rows):

| check | 2^8 | 2^10 |
|---|---|---|
| factorised law == direct enumeration | yes | yes |
| overlap coupling == unmodified law | yes | yes |
| residual map monotone over the lattice | yes | yes |
| one-draw fused TV vs unmodified | 3.021240e-03 | 8.392334e-04 |
| ... lower bound no one-draw scheme can beat | 1.953125e-03 | 4.577637e-04 |

**Distribution equality holds exactly. Bitwise replay does not.** For the same `(k1,k2)` the
coupled sampler emits the same token on 0.817505 / 0.815888 / 0.815426 of the draw space at
2^8 / 2^10 / 2^12, while the count vectors are identical at every size. The reason is
structural: the unmodified residual is a function of `k2` alone, so its region for a token is
a stripe `{K : K mod L in R_i}`, while the coupling makes it one contiguous block. The two
coincide exactly when `A == 0`, `A == L`, or the residual has a single atom; that prediction
is asserted and passes.

## 4. The one-draw obstruction

A two-draw law has atoms in `L^-2 Z`; a one-draw scheme can only realise `L^-1 Z`. The exact
lower bound `1/2 * sum_i dist(N_i/L^2, L^-1 Z)` on the real 2^53 lattice is **3.564e-17**
(shard) and **5.551e-17** (CPU) for the small row, and **exactly 0** for caseA and caseB —
those configurations are degenerate (`A == 0`, or `B_d = L/2`), so a one-draw scheme *can*
match them. The obstruction is generic, not universal. The natural fused one-draw construction
sits about 1.5-2.4x above the bound and its gap scales as `1/L` (3.02e-3 at 2^8, 8.39e-4 at
2^10), i.e. ~1e-16 at the real lattice.

## 5. What the exactness budget is actually dominated by

TV between the sharded FP32 law and the CPU FP64 law, exact counts, real 2^53 lattice:

| configuration | emitted row | conditional residual | bonus row |
|---|---|---|---|
| caseA (d52) | 3.729114e-09 | **5.000000e-01** | 0.000000e+00 |
| caseB (d52) | 1.490116e-08 | 1.490116e-08 | 1.490116e-08 |
| small V=768 | 5.348005e-08 | 1.002265e-07 | 3.190503e-08 |
| worst over 678 searched V=96 rows (three different rows, one per column) | 1.595543e-07 | 3.298969e-01 | 4.183802e-08 |

The dominant term is FP32 arithmetic — chiefly the FP32 rounding of `local_target`
(`collectives.cpp:977`), which in caseB shifts the 0.5 boundary by 2^27 lattice points and
moves 2^-26 of the row's mass to the wrong token. The support defect in caseA is worse in kind:
the FP32 residual puts half its mass on the rejected draft token, where the exact residual has
**zero** — but it is scaled by a 7.46e-09 rejection probability, so the emitted defect is
3.73e-09. **The emitted defect is bounded by ~2^-22 in every configuration measured, and the
conditional defect can be O(1).**

Two further exactness facts found in the reference code:

* `spec_inv_temp` (`runtime_internal.hpp:1624-1626`) returns an **FP32** reciprocal, while
  `build_distribution` (`math.cpp:441`) uses an FP64 reciprocal of the same temperature. The
  sharded path and the CPU path therefore sample different laws for the same temperature, and
  the CPU residual fallback (`forward.cpp:2696`) mixes the two inside one row.
* The law is **expf-dependent**. Under a uniform -1 ulp probe, caseB gives
  `q_d = 1.0000000596046483`, which `spec.cpp:177` (`qd <= 1.0`) rejects as
  `HM_ENGINE_E_PROTOCOL`. The device `expf` is not correctly rounded, so exact law equality
  on the FP32 path is not portable across transcendental implementations. (The +1 ulp probe
  also turns `expf` underflow into denormals and so manufactures a terminal-mass atom at
  column 43103 of mass 2^-24; that magnitude is a probe artifact, the mechanism is not.)

## 6. Terminal mass

Measured **exactly 0** on the real lattice for the CPU path (residual and bonus) on caseA,
caseB and the small row. On the sharded path the fallback is reachable only when
`local_target >= the scan's own FP32 total`; since `local_target = float(frac * local_sum_o)`
with `frac < 1`, that needs the two FP32 reduction orders to disagree. Measured relative gap
`(local_sum_o - scan_total_o)/local_sum_o` is **exactly 0.000e+00** for every owner of every
tested row, so the fallback is unreachable there. It is not unreachable in general.

## 7. Cost and viability

Host CPU, core 4, V=129280, dense pseudo-random rows, 20 reps — **host model costs, not device
costs**:

| operation | ms |
|---|---|
| FP32 stats pass, 3 shards | 0.400 |
| FP32 residual sum, 3 shards | 0.519 |
| FP32 residual scan, owner | 0.267 |
| FP32 bonus scan, owner | 0.022 |
| FP64 `build_distribution` | 0.523 |
| FP64 residual scan | 0.045 |
| fused coupling prefix build (u128, V+1) | 0.534 |
| fused coupling emit (binary search) | 0.000008 |
| **exact 2^53 CPU residual law (audit)** | **30.228** |
| exact 2^53 shard law, one 53-probe bisection | 0.193 |

Memory: fused prefix array 2,068,496 bytes (129281 x u128).

* **Exact audit at production V is not per-token viable.** The CPU path is 30 ms per row. The
  FP32 path needs one bisection per *distinct* residual token, each probe a full shard scan:
  37496 atoms x 0.193 ms ≈ **7.2 s per row**. Exact discrete masses are a small-support
  instrument, not a runtime structure.
* **The coupling is a net loss.** The fused prefix build (0.534 ms) is more expensive than the
  FP32 residual scan it would replace (0.267 ms), and it must be paid on accepted rows too,
  where the engine currently pays nothing beyond the accept test. Crossover requires a
  rejection rate above ~1 and a cheaper prefix representation than u128; a production form
  would use a uint64 residual prefix plus a two-step lookup, which I did **not** measure.
* **The coupling cannot raise the acceptance rate.** Given draft token `d`, the marginal law
  forces `a_d <= p_d/q_d`, and `min(1, p_d/q_d)` is what the engine already uses.

## 8. Negative findings retained

1. The exact overlap coupling is a re-parameterisation of the existing scheme, not an
   improvement. Its value is proof and audit, not speed.
2. One-draw reuse is not exactly law-equal (gap ~1e-16 at the real lattice), though it is eight
   orders of magnitude *below* the FP32 defect the sampler already carries.
3. The FP32 terminal fallback is unreachable on every tested row.
4. The reduced-lattice exhaustive tests are structural, not magnitude: a 2^b lattice cannot
   resolve a configuration whose accept threshold is within 2^-b of 1. The pathological row
   demonstrates this — at 2^8 it accepts on every point (`A = 256/256`) and is therefore
   bitwise identical to the coupling, which would not hold at 2^53.

## 9. d52 fixture vs reference-v8

`d52/sampler_helpers.hpp` is a faithful copy of *db0143e*, not of reference-v8. Verified
identical against reference-v8: `Rng`, `split32_extents`, `mix64` (forward variant),
`combine_sharded_softmax_stats`, `select_sharded_owner`, the ops parameter struct layouts,
and the FP32 stats / residual-sum / tile-scan models. **One mismatch:** `draft_rng_seed_for`
uses the forward.cpp `mix64` (which pre-adds the golden gamma), while `spec.cpp:129` uses
spec.cpp's own `mix64` (`spec.cpp:12-19`, no pre-add). The cited line numbers also differ
(e.g. `runtime_internal.hpp:334-340` vs 375-381). My prototype takes the draft token as an
input, so no result here depends on it.

## 10. Limitations

* Host CPU only; no device, no RDMA, no model, no inference. The bench numbers are host model
  costs and say nothing about GPU kernel time.
* `exact_exp_into`'s `n >= 4096` thread-pool branch is replaced by the identical per-element
  expression (`math.cpp:418-425`); arithmetically identical, single-threaded.
* The FP32 model's transcendental is host `expf`, not the device `expf`. Structure is exact;
  values are not.
* Exhaustive enumeration covers V=768 at reduced lattices 2^8 and 2^10 (law checks) and
  2^8/2^10/2^12 (replay); the real-lattice laws are exact but obtained by bisection, not
  enumeration.
* No acceptance-rate, TTFT, decode-rate or concurrency claim is made or supported here.

## 11. Dependencies and dissent

* **F01 (correctness) owns the contract question this raises:** is the contract "the law the
  code realises" or "the mathematical softmax"? They differ by up to ~2^-22 in the emitted row
  and by O(1) in the conditional residual. I have measured the gap; I have not decided which
  side is authoritative.
* **D01 (hardware) owns the device `expf` question.** Any exact-law claim on the FP32 path is
  conditional on pinning that transcendental.
* I dissent from any reading of this work as a decode-speed lever. It is not one.

## 12. Artifacts (relative to `work/a05/`, sha256)

`PLAN.md` 0c69490fafc7ea2e8fc1a289919733454b007bcbe648890cf8fb51747d1e7057
`run.sh` (reproduction; rebuilds and re-runs, deletes the binary)
`src/a05.cpp` 0f36c0aa54a1746c6fd4a9ecdb1cf9604f7817624f26a74afa1f916efb47e261
`src/rows.hpp` fe751ab00e00a3c135a6143e955298e408dd275d75baccab3e3c828610177052
`src/coupling.hpp` 58f54797e548c2cc85f8368d6e80b3bf2cd438ebbcef2394b9f9c2b232edb5bb
`src/fp32_model.hpp` 3ed1d288e18a77f65e3981901dd401d6def49e7f7a6963622e3e2d15a4befede
`src/ref_v8.hpp` 370639c43c64754bcbee5a818cca5266dac938571621849727063660bfa71ebf
`src/ref_math_build_sample.inc` 9791b8845af04986f77527f67ec865c48dce43c10a980fa42be5490a5cb83bb4
`src/ref_math_rng.inc` 6cbc9530d4e5f37bab05fa0f7fcde268d59862dde012534047476b46550ee61a
`src/ref_forward_mix64.inc` 0f8802ac5ffd352eef58f0721f6615e5af79c740ca677de101c585938e369abb
`src/ref_spec_mix64.inc` 74e5d3cdb27770b0f4f19d9dfec7d2ee120c967d179a984f3558e8738318da8f
`src/ref_collectives_owner.inc` 81f477ea144726e0c890cdde9366919c8ce6be4b798aa6d9c51aff09fd32bcac
`out/a05-all.txt` — full run log; law and exhaustive sections deterministic, bench timings vary

Source inputs (sha256, prefix `review/` stripped):
`reference-v8/kernels/runtime/src/math.cpp` ce7a3619a374b1409b6b5b7fb9348360ed0d0d0e574ec2ef470564c4e2544711
`reference-v8/kernels/runtime/src/forward.cpp` 49c99a732e3fc027f06b29b3f3ef09ea1f3099652b137bc9bc00fff9d03dd718
`reference-v8/kernels/runtime/src/spec.cpp` 3c6015452226f34a06930da2110dcbd975be32d2e4e0b40410b6f6c37931bf3c
`reference-v8/kernels/runtime/src/collectives.cpp` db5700ca38c1e8fe116a91acafdd25becccc9a254ee1882e1dfca899abeda356
`reference-v8/kernels/runtime/src/runtime_ops.hip` 891af0af8897c3b757b8dd909f43ba1d3b7467be61fe0ba15da0b31056213cf3
`reference-v8/kernels/runtime/src/runtime_internal.hpp` aeea90688448b1ba5e5c7384c640a66b749a0ae18deed24f28e2567748ef6f7
`d52-sampling/sampler_helpers.hpp` c773e7ec15e488188b08d60bbff37ee173e8e3ddf4f487e916ecc5c91eea09fe
`d52-sampling/test_sampling.cpp` bf09295d13df8edd6ae8c281479ddfe1b3f2f7531ca7026265bf69c6b9b692a3
