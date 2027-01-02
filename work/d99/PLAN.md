# D99 review plan: DSpine2 predecessor-table transfer

## Scope and allowed inputs
[Local workflow details omitted.]
- Inputs read: `cycle/frontier.md`, `cycle/brief.md`, `reference-v8/kernels` (DSpine2/spec/math/dense/linear/collectives/loader/forward/runtime headers), and `cycle/y03/y03_predtable.cpp`.
- Writable destination: `work/d99` in this checkout only. Single CPU (`taskset -c 1`), 450 MiB RAM cap, finite deterministic runs, `ulimit -f 16384`.

## Current actual path and cost (source-derived, not measured)
- Stock DSpine2 tail is serialized over depth `j=1..target_k-1` (`kDspine2Block=8`, so max 7 tail steps). For each active slot `b`, depth `j`:
  1. `prev_tok = pending_drafts[j-1]` selects `ge/ue` from load-time `tail_gu_e_cache` (`[kVocab, 2*local_inter]` BF16, per-rank 893.6/877.0/877.0 MB).
  2. `act[b,c] = bf16(silu(bf16(gh_j[b,c]+ge[prev,c])) * bf16(uh_j[b,c]+ue[prev,c]))` (FP32 exp/sigmoid, BF16 boundaries).
  3. `down = bf16(allreduce_f32(sum_r W_down_r @ act_r))` (rank-col split `[1728,1696,1696]`), then BF16 residual `bf16(h_base[b,j] + tail_scale1*down)`, BF16 RMS alignment with FP32 floor `max(mean_sq,1e-8)` and scalar `rms_base/rms_corr`, BF16 `z`.
  4. Candidates are `e.dspine2_merged_ids_pin` row `j` (1024 Pass-1 top-k from merged 3-rank local top-1024). Scores are per-rank FP32 partial head dots (head row split `[43104,43104,43072]`) summed by `F32HostReduction`; host `dspine2_select_token` picks token or builds sparse q over the valid 1024-entry shortlist via `build_distribution`.
  5. Per depth there is one down reduction (`1` round for `bs<=3`, `2` for `bs>=4` by 64 KiB threshold), one score reduction (`1` for `bs<=15`, `2` for `bs==16`), and one 72-byte inline agreement exchange (`dspine2_agree_error_and_payload`). Host work plus `sync_producer` stays serial.
- Pass-1 (not removed by a tail table): full row batch `bs*8` against all local head rows per rank (~3.53 GFLOP/rank for bs=1) plus `allgather_equal_bytes` of `bs*8*1024*8` bytes/rank and host merge. Hoisted hidden-side GU GEMMs (`tail_gu_h`) are also outside the per-depth serial loop.
- Y03 factorized table model differs structurally from this source: it assumes `m=sigmoid(q+G[sid]+bias)*Vv[sid]`, `y=x+aWm`, `z=y/sqrt(mean(y^2)+eps)*norm`, and a factorized `Gram=W^T W`, `TG=W^T(head*norm)`. Actual v8 has hidden+token gate/up sums with BF16 rounding, full-rank 5120x5120 down projection split across 3 ranks, BF16 `down_out`, BF16 residual/z and scalar RMS floor; there is no elementwise norm vector after the residual.

## Work to remove / challenge
- Challenge Y03 T2/T4/T5 transfer claims: synthetic `H=96,R=24,K=8` equality and binary64 guard do not certify native BF16/FP32 scores, argmax parity, sampled q parity, legal stopping, or rank/traffic.
- Remove from consideration as "exact" any algebraic factorization that omits intermediate BF16 roundings, cross-rank Gram/TG obligations, full predecessor support, or candidate-order mapping.
- No engine patch; artifacts only in `work/d99`.

## Assumptions and finite-precision contract
- Emulate native binary32 rounding via `struct` and BF16 round-to-nearest-even bit rounding; use exact rational/float64 controls where algebra is claimed. GPU `expf`/WMMA reduction order may differ by ULPs from CPU emulation; counterexamples are constructed at BF16 boundaries and order effects, not a single ULP.
- Treat candidate order from `dspine2_topk_local` atomic writes and `dspine2_merge_topk(..., ordered=false)` as unspecified, not sorted. `build_distribution` breaks logit ties by input array index; `sample_distribution` accumulates q in input order.
- No claim of measured speed; source counts and FLOP/byte formulas only.

## Conditional end-to-end opportunity and counterargument
- Opportunity: if proposals are allowed to differ and q is rebuilt from actual proposal scores, a predecessor table can compute all causal predecessor rows in parallel without waiting for realized tokens, reducing 7 serial host/collective rounds to 1 batched phase.
- Counterargument: no factorized closed form matches native BF16/FP32 semantics; evaluating all 1024 predecessor candidates multiplies down/score work ~1024x and requires either p*H*4 down collective or cross-rank Gram/TG; Pass-1/backbone/hoist are untouched and likely dominate; without measured phase timing no 3x claim is valid.
- Falsifiable 3x condition: with measured old time `T_old = T_non_tail + T_tail` and new time `T_new = T_non_tail + T_table + T_extra_verify`, 3x requires `T_tail - T_table - T_extra >= 2*T_old/3`; i.e. serialized tail must be at least 2/3 of the complete critical path and table overhead small. Measure every phase separately on target hardware, not just tail.

## Minimal disproof and executable artifact
- `work/d99/d99_review.py` with deterministic bounded tests:
  1. Source stats: split32 extents, per-rank caches, Pass-1/tail FLOPs, collective rounds and bytes for `bs=1..16`, `kDspine2` depths, y03 T4 omissions; stream-scaled `min_cum_prob` values.
  2. Finite native-vs-factorized counterexamples: BF16 intermediate/down/y/z rounding flips candidate order/argmax while FP64 factorized scores are close; cancellation denominator counterexample and RMS floor; structural mismatch of Y03 `m` vs actual v8 act.
  3. Candidate order / q: tie/cutoff and `sample_distribution` permutation counterexample; compact slot mapping; rank/shape order effects.
  4. Permissibility: exact rational proof of speculative residual target equivalence with stored q; failure with stale q/non-unit q; greedy proposal-independence vs illegal stopping/future-token proposals; sampled Pass-1 stopping vs greedy shortlist-stopping examples.
  5. Certified conditions and control tests: bitwise native parity requires every BF16 round point/shard order/row shape/candidate order; dropping any control breaks equality.
- All tests have negative controls; exit nonzero on failed control.

## Exactness and independent validation
- Every claimed counterexample prints concrete inputs/outputs and a control that passes under the unperturbed native reference.
- Separate source-derived facts from unmeasured assumptions in `REPORT.md`; no sign-off.

## Future isolated hardware protocol (not executed here)
- First gate: CPU bitwise native reference vs candidate table row on deterministic slices and candidate orders; fail on any mismatch.
- If testing different proposals: leave target verifier untouched, rebuild `pending_q_sparse` from actual proposal distribution, fix `target_k` from Pass-1 before draws, keep owner-rank agreement, verify greedy target token-for-token parity and sampled residual exactness; fail fast on protocol error and fall back to stock walk.
- Measure complete path phases (TTFT, decode, prefill, verify, host, rounds, bytes), including extra speculation/draft length and fallback frequency; no threshold weakening.

## Retention and fallback experiment
- Retain stock serial walk as the only qualified exact path. Any experimental table path must be isolated, bounded, default off, and fall back to stock on guard/mismatch/out-of-support; record failure and fallback counts. No merge/deploy.
