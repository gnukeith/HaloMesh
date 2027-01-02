# D162 | V sampled rejection and correction vs target-only

Private development research. Lane F01 correctness/implementation. Core 1, work/d162 only.
Inputs: V = `review/reference-v8/kernels`, `compare-v1/{a110,a117,mf1}`, `pinned/v03`,
`pinned/d106`, and the parent cycle briefs/events. No hardware, HIP, network, services,
agents, checkout edits or commits.

## 1. Current full path and cost
V decode sampling has three paths after a target head row exists:
* greedy: argmax (`sample_logits` temperature 0 / greedy verify),
* target-only sampled: `sample_row` -> filtered `sample_logits` or unfiltered
  `logits_local_gumbel`,
* speculative sampled verification:
  - one-hot/suffix (`verify_one_hot` -> target-only sample per row),
  - filtered dense/sparse (`verify_one_row`: target `build_distribution` P, draft Q from
    `pending_q_probs`/`pending_q_sparse`, accept `u*qd < p_d`, residual `max(P-Q,0)`,
    bonus row samples P),
  - unfiltered sharded (`verify_sharded_unfiltered_batch`: FP32 sharded stats,
    `combine_sharded_softmax_stats`, `select_sharded_owner`, sharded `sample_shard` for
    bonus, FP32 residual sum/sampler for correction, `p_d`/`q_d` computed on host in
    double from raw logits and FP32 stats),
  - accepted-prefix rollback in `forward_execute`: `spec_valid_rows`, window/comp/journal/
    page/history rollback past `valid_rows`.

Prior pinned artifacts d106/v03 already proved one finite-precision floor defect in
`select_sharded_owner` (float narrowing of `local_target`) and documented a remaining
float-accumulation witness. This study does not re-prove that floor witness.

## 2. Work to remove
Remove the unmeasured assumption that V's speculative sampled path is either
distribution-identical or only RNG-coupled to V target-only. Produce one source-bound host
harness that holds logits and prefix fixed and traces, per checkpoint: draw counter/seed,
CDF/top ordering, correction mass, bonus, accepted-prefix rollback (valid rows/positions),
and next-token law. Separate RNG replay from law. Search for the smallest finite-precision
difference beyond the known v03/d106 floor witness. If a real difference is found, write
the smallest isolated source patch plus a discriminating negative control.

## 3. Assumptions
A1: A fixed deterministic PRNG stream is a coupling, not a law. Two couplings with the same
probabilities are distribution-equal; RNG replay equality is checked separately.
A2: Host models of GPU kernels mirror V kernel operation order (256-thread block tree for
stats, shfl_up prefix scan for sharded sampler, strided reduction for residual sum) and
are labelled L2; compiled V host functions (`sample_logits`, `build_distribution`,
`sample_distribution`, `Rng`, `combine_sharded_softmax_stats`, `select_sharded_owner`,
`spec_valid_rows`, `verify_one_hot`, etc.) are L3 host bindings and are labelled as such.
A3: Synthetic bounded logits/vocab fixtures isolate one decision; they do not establish
model-level acceptance or workload parity. Native weights, BF16 projections and real
prompts are out of scope.
A4: A tiny vocab fixture is used only for exact rational/float proofs; the kVocab=129280
fixture checks real shard geometry (43104/43104/43072) and bounded memory.

## 4. Conditional end-to-end opportunity and counterargument
This is a correctness discriminator, not a speed claim. If the smallest difference is only
RNG coupling, retain the existing path and document the required seeded-replay fields. If
the difference is a law/consistency defect, the smallest fix preserves target law, greedy
IDs, one-hot parity, native precision and guard; no throughput claim is made because no
hardware phase fraction is measured. Counterargument: any finite-precision sampler differs
from an ideal double reference; the study must show a defect beyond the known floor
witness (for example an internal inconsistency between acceptance mass and correction mass,
a seed/draw collision, a wrong kept-set order affecting law, a wrong bonus, or wrong
rollback) and must not relabel a finite rounding residual as a structural bug.

## 5. Minimal disproof
A candidate finding is disproved if:
* a single factor change (same logits/prefix, same draw coupling) restores V target-only
  output/law, or
* the apparent mismatch disappears under exact/ideal arithmetic and under a matched
  finite implementation order, or
* it is only the already-documented d106/v03 float-collapse/floor witness, or
* the predicted distribution difference is within a provable rounding bound.
For any candidate fix, a negative control mutating the fix back (or omitting one term)
must fail the exact law/consistency assertion at a named checkpoint.

## 6. Exactness
Distinguish (a) exact integer/rollback invariants (`valid_rows`, positions, draw counts),
(b) exact finite double host laws against V target-only functions, (c) FP32 kernel-order
simulations, and (d) empirical seeded sweeps (bounded, deterministic). Never infer law
equality from one seed or RNG replay equality from law equality. No unknown future target
tokens select proposals.

## 7. Independent validation
Self-check only here: compile with GCC and Clang, run negative-control mutations that must
fail, verify source manifest hashes before/after, and retain findings. Independent paired
[Local workflow details omitted.]

## 8. Future isolated hardware protocol (not run)
Only after an authorized matched twin run with identical prompt/seed/step/rank/row mapping:
record per-ordinal logits/target row, draw counter, kept-set order, residual mass, bonus,
accepted prefix and rollback valid_rows; compare against target-only twin. This study only
defines the host discriminator and smallest candidate patch.

## 9. Retention and fallback experiment
Keep: harness source, run script, manifests, outputs, REPORT.md, and isolated patch if any.
Fallback if no non-floor distribution defect is found: report the RNG-vs-law split, the
one-hot exact control, and any negative results; keep all inputs unchanged and do not
propose a production patch. Delete temporary builds and scratch copies.
