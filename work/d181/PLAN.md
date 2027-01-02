# d181 plan — blind source review of f16 (two host exponent float-rounding fixes)

Inputs (read-only): `cycle/pinned/f16` manifest sha256 `9888746...85ef`, patch sha256
`94b6b58...f1d8`; only `runtime/src/{spec.cpp,forward.cpp}` differ (base→candidate).
Pinned evidence: host `q_d` in `draft_sample_sharded_depth` (spec.cpp:172-181) and host `p_d` in
`verify_sharded_unfiltered_batch` (forward.cpp:2503-2512) now round the logit×inv_t product in
float before the double exponent, matching the GPU max/sum kernels (runtime_ops.hip:1717-1879;
hipcc host+device built `-fno-fast-math -ffp-contract=off`, runtime/CMakeLists.txt:63-103).

Hypothesis vs rival:
- H: old double `logit*inv_t - max_v` can exceed float max (`float(x*inv_t)`) by up to 0.5 ulp,
  so exp(P_double-m)/sum_v >1 on dominant low-tail logits (t=.6 L=20, t=.01 L=.1) -> qd guard
  E_PROTOCOL / p_d >1; float product repair gives 0<q,p<=1 and matches kernel weight at token.
- Rival: failure is sum_v<1 (kernel FMA/expf rounding) or residual/accept mismatch; patch cannot
  fix if so. Check with/without FMA contraction, multi-rank max ties, sign, subnormal, inf/NaN.

Minimal disproof: exact block-order sim of k_logits_{softmax,verify}_stats, sample_shard,
residual_sum/sample (no GPU), quantiles/u from Rng; scan temperatures/logits/placement; build
base-q vs cand-q, range, sample-law TV, residual mass vs accept complement, seeded accept flips.

Executable artifacts in this dir: `verify.sh` (hashes, manifest, replay patch), `probe.cpp` +
`run.sh` (counterexamples, scan, FMA variant, law mass, seed flip, multi-rank). Negative control:
base tree formulas `old_q/old_p` must fail examples and pass ordinary cases; FMA variant must
re-open range if contraction enabled; headless guard `-ffp-contract=off` must close it.

Separate narrow fix (range/product identity) from end-to-end eligibility (host double exp vs
kernel expf/inv_z TV, owner/CDF float quantization, slab/rank/temp guards, seeded identity old vs
new, fallback paths, regression test coverage). Report line evidence + verdict.
