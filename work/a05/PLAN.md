# A05 plan — exact discrete-mass overlap coupling for the reference-v8 sampled verify row

[Local workflow details omitted.]
Inputs (read-only): `../reference-v8` (proposed v8 kernels), `../d52-sampling` (counterexample fixture).
Source checksums (sha256, prefix stripped):
`math.cpp ce7a3619…4711`, `forward.cpp 49c99a73…d718`, `spec.cpp 3c601545…bf3c`,
`collectives.cpp db5700ca…a356`, `runtime_ops.hip 891af0af…3cf3`, `runtime_internal.hpp aeea9068…f6f7`,
`d52/sampler_helpers.hpp c773e7ec…9fe`, `d52/test_sampling.cpp bf09295d…2a3`.

## 1. Current full path and its cost

Per verify row `r` the engine re-seeds a **row-local** SplitMix64 stream
(`forward.cpp:3141` CPU path, `forward.cpp:2516` sharded path):
`mix64(sp.seed ^ step_id*GAMMA ^ (seq_id<<32) ^ (emitted+r) ^ 0xD1B54A32D192ED03)`,
`uniform01 = double(next()>>11) * 2^-53`. Draft rows consume **two** draws (accept, then
residual); bonus rows consume **one**. Because the seed is a pure function of
(step, seq, position), a row's draws are independent of how many draws any other row used.

* accept: `u * q_d < p_d` (FP64) → emit draft token. Cost: two scalars already available.
* reject: one extra draw, then `logits_residual_sum` (FP32, 2 expf per local column, tree
  reduction) on **every** rank + 3-float exchange, then `logits_sample_residual` (FP32 tile
  scan) on the owner rank. CPU fallback when the residual total is not finite: two full-vocab
  gathers, two FP64 `build_distribution` calls, one FP64 residual CDF scan.
* bonus: `select_sharded_owner` (FP64) + `logits_sample_shard` (FP32 tile scan) on the owner.

Both samplers are **step functions of one draw**: FP64 `sample_distribution` returns the first
index with `u < acc_i` and falls back to `last`; the FP32 tile scan returns the first lane with
`inc > local_target` and falls back to `last_pos`. That fallback is the **terminal mass**.

## 2. Work to remove (hypothesis)

Fuse the accept decision and the residual decision onto **one composite draw and one fused CDF**
("overlap coupling"): a row becomes a single unconditional decision, removing the reject branch and
the second draw, while the emitted-token law stays *exactly* the unmodified law on the engine's own
draw lattice. Explicitly **not** claimed: bitwise replay of the unmodified token stream.

## 3. Assumptions, each with a check

1. The contract is the law induced by the **actual code path** (FP32 shard or FP64 CPU), not the
   mathematical softmax. *Check:* show the FP32 and FP64 paths realise different laws for the same
   logits (FP32 `inv_t`, FP32 `expf`, FP32 tree sums).
2. Row-local reseeding makes per-row draw counts safe to change. *Check:* cite both seed sites.
3. Emitted token is monotone non-decreasing in the draw. *Check:* empirical monotonicity control;
   this is what makes exact lattice counting possible by bisection/inversion.
4. `d52/sampler_helpers.hpp` is a copy of *db0143e*, not of reference-v8. *Check:* diff each
   helper against reference-v8 and report mismatches.

## 4. Conditional end-to-end opportunity

Only if the fused coupling is exactly law-equal **and** cheaper. Upper bound is control flow and one
kernel launch/RDMA exchange per rejected row, i.e. tens of microseconds, not a decode-rate
multiplier. No claim beyond measurement.

## 5. Counterargument (the reason this may be dead)

The fused CDF needs the residual law on **every** row, converting a conditional cost (rejected rows
only) into an unconditional one. On accepted rows — the common case — it is strictly more work.
Exact discrete masses also need lattice inversion; on the FP32 path the draw→token map is not
analytically invertible, so counting costs bisection.

## 6. Minimal disproof

* A one-draw (53-bit) coupling cannot match a two-draw law: the two-draw atoms are multiples of
  2^-106 and generically not of 2^-53. Compute the exact total-variation gap of the best one-draw law.
* A coupling built from ideal double masses must disagree with the FP32 sampler on the d52
  counterexamples. Quantify the disagreement exactly.

## 7. Exactness and independent validation

Exact integer lattice counts only; no floating-point probability comparisons. Validation by
exhaustive enumeration of reduced lattices, by two independent exact-law methods (inversion vs
bisection), and by a monotonicity control that can falsify the counting method.

## 8. Future isolated hardware protocol (not authorised here)

A device-side fused scan, only after the owner-selection and FP32 quantisation semantics are pinned
bit-for-bit, including the device `expf`.

## 9. Retention and fallback

The unmodified sampler stays the fallback. If any small-case law check fails, the coupling is dead
and the negative result is retained.
