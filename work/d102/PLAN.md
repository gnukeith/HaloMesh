# D102 plan: single distributed decision for DSpine2 greedy/sampled tail

## Scope and inputs

- Assignment: replace DSpine2's per-depth tail score exchange plus step agreement with one distributed decision, without duplicating model weights, for greedy and/or sampled, preserving exact behavior even if only a narrow configuration qualifies.
[Local workflow details omitted.]
- Writable destination: `work/d102/` only. No network, HIP build, Cargo build, device access, agents, or original-source edits.
- True source for the delta: `reference-v8/kernels/runtime/src/dspine2.cpp`, `collectives.cpp`, `math.cpp`, `runtime_internal.hpp`, `runtime_ops.hip`, `forward.cpp`, `spec.cpp`, and the tests in `runtime/tests/test_runtime.cpp`. The Python `dspine-source` files are the semantic origin; they replicate the full tail LM head, which is disallowed here.

## Current full path and cost

Geometry from `runtime_internal.hpp:37-100`: 3 ranks, `kVocab=129280`, `kDspine2Block=8`, `kDspine2Pass1TopK=1024`, `kDspine2Slots=16`, `kHidden=5120`, `kPrefillModeBytes=65536`, `HM_RDMA_INLINE_MAX_BYTES=96`, `KVOCAB` split by `split32_extents` (`math.cpp:19-25`) into vocab ownership 43104 / 43104 / 43072 tokens.

The DSpine2 batch path in `dspine2.cpp:1514-2082` has these stages:

1. Entry fusion and 3-stage backbone with spine hops. Pass-1 Top-1024 exchange runs once per batch over `rows = bs * 8` depths: `per_rank_bytes = rows * 1024 * 8` bytes (64 KiB at `bs=1`, 1 MiB at `bs=16`) via `dspine2_allgather_topk` (`dspine2.cpp:33-67`, `1787-1792`). It returns unordered candidates because `ordered=false` is used; real output order is the true `dspine2_merge_topk` unsorted order (`dspine2.cpp:624-...`), not sorted by score.
2. Slot 0 is selected from the merged Pass-1 row (`dspine2.cpp:1848-1869`) and agreed with one inline `StepAgree` exchange.
3. For each tail depth `j=1..eff_max_count-1` (`dspine2.cpp:1968-2079`):
   - Local GPU candidate scoring writes rank-owned partial scores into the mapped `F32HostReduction` tx (or device fallback), with invalid IDs set to `-INFINITY` and non-owned candidates contributing `0.0f` (`runtime_ops.hip:4526-4595`, `dspine2.cpp:1995-2023`).
   - `F32HostReduction::finish` (`collectives.cpp:504-535`) does a canonical `((p0+p1)+p2)` FP32 allreduce over `bs * 1024` floats (`4096 * bs` bytes; one-round for `bs<=15`, two-round at `bs=16` because `payload_bytes >= 65536`) and copies the full merged scores to host `dspine2_step_scores_pin`.
   - Each rank runs `dspine2_select_token` (`dspine2.cpp:323-380`) on the full unsorted score array for every sequence:
     - greedy: skips `id >= kVocab` and non-finite scores; highest finite score wins, ties break by lower global token id; if `min_cum_prob > 0`, computes `out_prob = 1 / sum_i exp(double(score_i) - double(best_v))` with the double sum taken sequentially over valid candidates in candidate-array order.
     - sampled: builds the full sparse distribution with `build_distribution` (`math.cpp:428-673`), copies all valid ids and double probabilities into `pending_q_sparse`, draws with the seeded host RNG, and returns one token. For `top_k=1` the distribution is one-hot, but the sparse Q row still contains all valid ids in candidate order with zeros except `1.0` at the winner.
   - Active-mask stopping updates from `step_probs` (`dspine2.cpp:426-439`, `441-466`).
   - A second exchange, `dspine2_agree_error_and_payload` (`dspine2.cpp:592-622`), carries the 4-byte error/status plus `StepAgree` (`4 + 16*4 = 68` bytes, `72` bytes total at `bs=16`), assigns owner rank 0 for greedy or `j % 3` for sampled, and returns the minimum numeric nonzero status across ranks plus the owner's token/active-mask payload.
4. Default `dspine2_min_cum_prob` is `0.30f` (`runtime_internal.hpp:1518`), so default greedy does use the sequential denominator and early stop. Sampled default filtering generally uses `top_k=0/top_p=1` or `top_k>1`, so sparse Q has many positive entries.

Per-depth serialized cost at `bs=1..16`:
- Score exchange logical payload per rank: `4096 * bs` bytes; `bs<=15` one-round, `bs=16` two-round; one blocking allreduce host wait.
- Agreement exchange payload per rank: 72 bytes; one inline blocking exchange wait.
- Local GPU producer wait: one `sync_producer` wait.
- Host selection cost: full `bs * 1024` scan plus allocations/softmax for sampled, or sequential double exp sum for greedy with early stop.

Pass-1 allgather remains outside this replacement: it is one per-batch exchange needed to obtain the global candidate ids, and its host merge cost is not removed by a tail decision rewrite.

## Work to remove

In a qualified configuration, replace both the tail `F32HostReduction` score allreduce and the tail `dspine2_agree_error_and_payload` exchange with one 3-rank inline decision exchange:

- Each rank scans only its own candidate scores (or a device-local reduction produces the same local winner).
- Each rank sends one local winner record per sequence and its local status.
- All ranks combine the three records and decode the global winner identically, reconstruct sparse Q where needed, and update the active mask.
- No model weights are copied or replicated; all scoring still uses the existing rank-sharded head rows (`head_off`, `head_rows`). No new per-weight memory.

Qualification is deliberately narrow and explicit:

- Greedy: `min_cum_prob == 0.0` (the non-default `HALOMESH_DSPINE2_MIN_CUM_PROB=0` setting), so `out_prob` and the sequential denominator are not part of the contract. If all candidates except one are invalid, a data-dependent degenerate case also has denominator `1.0`, but it is not the production qualification.
- Sampled: `top_k == 1` for every sampled sequence in the batch. `build_distribution` then always yields one-hot probability `1.0` at the winner independent of `top_p`, temperature, and valid count, so sparse Q is reconstructable exactly from the candidate id list and the winner slot. A wider `top_p <= 1/n` shortcut is not assumed in the implementation; it becomes a separate qualification only after an exact proof and threshold tests.
- Precondition for sampled exact sparse Q: every rank-owned valid candidate score is finite. The real source GPU scoring kernel already reports non-finite dots through `hm::reject`; the candidate fails closed with a consensus error instead of fabricating a sparse Q list when this precondition is violated.

Proposed single decision payload, fixed 92 bytes <= 96-byte inline limit:

- 4-byte local `hm_engine_status_t` (or zero).
- 16 records of 44 bits each = 88 bytes: 32-bit exact FP32 score, 10-bit candidate slot (`0..1023`), 1-bit local-valid, 1-bit active-mask membership. This packs 16 sequences while a naive 6-byte record plus status would be 100 bytes and overflow the inline limit.
- Each rank validates slot bounds, candidate-id bounds, score finiteness, and ownership by the sending rank before use. Status consensus follows `dspine2_agree_error_and_payload`'s sorted minimum nonzero code rule. Malformed records fail closed with `HM_ENGINE_E_PROTOCOL`; owner active-mask validation matches the existing `allowed` check.

## Assumptions and exactness

- World size 3, physical peer links can arrive in either order; all combine logic must address ranks by link map, never peer-array index.
- Transports preserve the existing canonical reduction and inline exchange semantics. Candidate comparisons use exact FP32 values or the source's `double(score) * inv_t` key where applicable; no reassociation of score arrays is introduced. For `top_k=1`, distinct finite floats preserve their strict order under positive `inv_t` in double arithmetic; `temperature=+inf` gives `inv_t=0`, so key-equality tie handling (earliest candidate slot) is required.
- Candidate sparse Q must match bitwise: valid count excludes `id >= kVocab`; ids stay in candidate-array order; probabilities are exactly `0.0` everywhere except `1.0` at the winner.
- Error behavior: local selection/protocol errors are agreed; if a rank-owned valid score is non-finite, sampled fails closed. Greedy can skip non-finite scores like `dspine2_select_token` as long as a finite winner exists; if no rank has a finite winner, all ranks return `HM_ENGINE_E_HIP`.
- Floating sum warnings: combining per-rank partial `exp` sums in rank order changes the addition order of the baseline's candidate-order double sum and therefore can change `out_prob` and the greedy `cum_prob < min_cum_prob` stop decision. No such combined-sum candidate is accepted for exact behavior.
- No new speculation, no extra drafts, no weight duplication, no change to pending Q sizes or lifetimes beyond the selected decision fields; active masks/tokens/statuses are written only after successful exchange validation.

## Minimal disproof and negative controls

The CPU differential must include controls that make a bad “single decision” fail:

1. Naive greedy single exchange with rank-ordered partial exp sums: find a threshold where baseline candidate-order sum and naive rank-order sum give different `out_prob` and opposite active-mask decisions.
2. Naive sampled partial-distribution normalization for `top_k > 1` or unfiltered sampling: show probability/token divergence near a cumulative-draw boundary and sparse-Q probability divergence.
3. Sampled `top_k=1` using token-id tie-breaking instead of candidate-slot order on an unsorted candidate array: must mismatch when equal keys favor a later/lower-id candidate.
4. `top_k=1` with `temperature=+inf`: naive max-logit selection must mismatch the baseline tie rule.
5. Valid candidate id with a non-finite score: baseline skips it from sparse Q; a naive id-only reconstruction must be rejected by the fail-closed precondition.
6. Naive 6-byte/sequence payload plus status for `bs=16`: exceeds 96 bytes and is invalid.
7. Assuming peer-array order equals rank order under reversed physical links: must select the wrong record or error.
8. Omitting status consensus when one rank fails: must not emit tokens on peers.
9. Near-threshold greedy stopping equality (`cum_prob == min_cum_prob` continues) and sampled pass-1 stopping equality/one-ULP boundary must both be checked.

## Conditional end-to-end opportunity, counterargument, and net-gain conditions

The candidate removes, per active tail depth, a full `4096*bs`-byte allreduce and a separate inline exchange, replacing them with one 92-byte inline exchange plus a local winner readback/decision. The local scoring kernel work is unchanged. It does not remove Pass-1 allgather, spine-hop gather, tail projection allreduces, backbone compute, or target verification.

Let `T_total` be the complete decode step including target verification, and let `Delta` be the sum over active qualified tail depths of:
`(score_allreduce + agreement_exchange + baseline_select_cost) - (local_winner_readback + candidate_select_cost + inline_decision_exchange)`.
The exact per-depth isolated speedup is `(baseline decision path) / (candidate decision path)`. An isolated 3x requires `baseline_decision_path >= 3 * candidate_decision_path`. An end-to-end 3x requires `Delta >= (2/3) * T_total`; if any untouched component (target pass, tail projections, other collectives, pass-1 exchange) is at least `T_total/3`, a 3x overall speedup is impossible from this change alone. No phase fraction or hardware speed is claimed before measurement.

Counterargument: the tail decision may be a small fraction of DSpine2 and an even smaller fraction of full target verification. At `bs=1`, the candidate must still make local scores visible to the host or compute an 8-byte local decision on device; a plain 4 KiB D2H copy plus host scan could cost more than the removed 4 KiB allreduce at small batch. At `bs=16`, the baseline score exchange is two-round 64 KiB while the candidate payload is 92 bytes, so payload and phase reduction is largest there, but local score collection still costs `64 KiB` unless fused to 8 bytes per sequence on device. The strongest candidate delta therefore should fuse local winner selection with the existing compact scoring kernel and transfer only `8*bs` bytes to host; this is a required condition for net gain at small batch, not an assumption.

Default operation is not qualified: default greedy has `min_cum_prob=0.30`, and common sampled configs have `top_k != 1`; those keep the baseline allreduce and agreement path. Any dispatch must be explicit and fail closed, never silently approximate.

## Validation and artifacts

1. `work/d102/PLAN.md` (this file).
2. `work/d102/dspine2_decision_proto.cpp`: self-contained CPU differential implementing faithful baseline replicas (`split32_extents`, unordered `dspine2_merge_topk`, canonical FP32 score allreduce, greedy/sampled `dspine2_select_token`, `build_distribution`, `sample_distribution`, pass-1 prefix lengths, greedy active update, status consensus, inline exchange simulation with link permutations, byte/round/wait counters) and the qualified single-decision candidate, plus the negative controls above.
3. `work/d102/proposed_delta.diff`: concrete unbuilt delta against `reference-v8/kernels/runtime/src/dspine2.cpp` and related helpers for the qualified path only, or an explicit statement if the safe delta cannot be expressed without an unverified device change. Source tree remains unchanged.
4. `work/d102/RESULTS.txt` and `work/d102/REPORT.md`: commands, checksums, observed case counts, failures/counterexamples, payload/hop/wait table, CPU microbenchmark on assigned core 15, net-gain conditions, and limitations.

Verification discipline: compile with CPU `g++` only, strict FP flags (`-O2` without fast-math, no FP contraction), run pinned with `taskset -c 15`, one job, bounded output and finite timeouts; no HIP, Cargo, network, device, or source-tree edits. Clean throwaway build artifacts after extracting evidence; keep plan, prototype, delta, results, and report in `work/d102/`.

## Future isolated hardware protocol (not executed here)

After CPU differential passes, build on the dev machine for gfx1151 (not compute nodes) and run an isolated 3-rank interleaved A/B on identical prompts, weights, clocks, power profile, and sampling: baseline vs qualified dispatch, warmed, at least 5 measured runs per side (10+ for sub-2% changes), covering solo `bs=1` and max `bs=16`, greedy `min_cum_prob=0` and sampled `top_k=1`. Require exact token parity, exact sparse-Q/acceptance parity, zero non-finite/error injection regressions, then measure TTFT, solo/aggregate decode, slowest stream, tail-step latency, host wait time, RDMA bytes, and acceptance. Reject if any metric regresses beyond the gate or if the isolated score/agreement savings do not exceed the added local readback cost. Do not deploy or merge; independent reviewer review remains mandatory.

## Retention and fallback experiment

Retain the candidate only if CPU differential proves bit-exact behavior for the narrow qualified configs and hardware A/B shows a net reduction in the complete critical path with no regression in any tracked shape. Otherwise keep the baseline path unchanged and report the negative result. Runtime dispatch must select the candidate only for exact static/dynamic qualifications and use the existing score-allreduce plus agreement path otherwise; no silent fallback and no contract weakening.
