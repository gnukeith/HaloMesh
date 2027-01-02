# D102 report: single distributed decision for DSpine2 tail

## Result

A narrow, exact single-decision replacement exists without duplicating model weights:

- Greedy with `min_cum_prob == 0.0` (non-default `HALOMESH_DSPINE2_MIN_CUM_PROB=0`) can replace the per-depth FP32 score allreduce and the separate `StepAgree` exchange with one 92-byte inline exchange of local winners.
- Sampled with `top_k == 1` for every sequence in the sampled batch can do the same. The distribution is exactly one-hot, so sparse Q is reconstructable bitwise from the shared candidate list and the winning candidate slot.
- Default greedy (`min_cum_prob=0.30`) and sampled configurations with `top_k != 1` do **not** qualify. Their score-dependent normalization/early-stop and sparse-Q probabilities cannot be reconstructed from compact local winners without changing floating addition order or exceeding the 92-byte payload.
- Pass-1 Top-1024 allgather, Pass-1 prefix-length/target-size agreement, slot-0 agreement, and all model compute remain unchanged. This is a tail-decision optimization only, not an end-to-end 3x claim.

CPU differential: 318 checks, 318 passed, 0 failed, including production-shaped unsorted candidate arrays, all 8 peer-link permutations, `bs=1..16`, ties, invalid IDs, non-finite scores, extreme temperatures, temperature `+inf`, early-stop equality/one-ULP boundaries, transport failure, and malformed records.

No HIP build, Cargo build, device access, network access, or original-source edit occurred. No approval or deployment is claimed.

## True source and current path

Read-only source inputs: `reference-v8/kernels/runtime/src/dspine2.cpp`, `collectives.cpp`, `math.cpp`, `runtime_internal.hpp`, `runtime_ops.hip`, `forward.cpp`, `spec.cpp`, `runtime/tests/test_runtime.cpp`; semantic origin in `cycle/dspine-source`.

The current distributed DSpine2 path in `dspine2.cpp`:

- Pass-1 Top-1024 allgather (`dspine2.cpp:1787-1792`, helper `33-67`) exchanges local top-1024 IDs and FP32 scores for `bs * 8` depths. `per_rank_bytes = bs * 8 * 1024 * 8` bytes, 64 KiB at `bs=1` and 1 MiB at `bs=16`. The unordered merge (`ordered=false`) retains the true unsorted winner order (`dspine2.cpp:624-...`); slot order is not score-sorted.
- Per tail depth `j=1..eff_max_count-1` (`dspine2.cpp:1968-2079`):
  - `ops::dspine2_cand_score_shard[_compact]` computes rank-owned candidate dots (`runtime_ops.hip:4526-4595`).
  - `F32HostReduction::finish` (`collectives.cpp:504-535`) runs canonical rank-major FP32 reduction `((p0+p1)+p2)` over `bs * 1024` floats, `4096 * bs` bytes, one-round for `bs<=15`, two-round at `bs=16` because payload is exactly 65536 bytes, then copies all scores to host.
  - `dspine2_select_token` (`dspine2.cpp:323-380`) scans the unsorted array:
    - greedy: finite-score/ID filtering, highest score, ties lower global ID; if `out_prob` requested, sequential candidate-order double sum of `exp(score_i - best_v)` and `p = 1/denom`;
    - sampled: `build_distribution` (`math.cpp:428-673`), sparse Q copy of valid IDs/double probabilities in candidate order, seeded RNG draw.
  - `dspine2_agree_error_and_payload` (`dspine2.cpp:592-622`) exchanges 4-byte status plus 68-byte `StepAgree`, 72 bytes total, with owner rank 0 for greedy and `j % 3` for sampled, and sorted minimum nonzero status precedence.
- `dspine2_min_cum_prob` defaults to `0.30f` (`runtime_internal.hpp:1518`).
- Geometry: vocab split by `split32_extents` (`math.cpp:19-25`) is 43104 / 43104 / 43072; core split is 2752 / 2720 / 2720; `kDspine2Slots=16`, `kDspine2Pass1TopK=1024`, `kVocab=129280`, inline maximum 96 bytes.

Per-depth baseline versus qualified candidate counters (modeled and checked by the prototype; per rank):

| quantity | baseline | candidate |
|---|---:|---:|
| score allreduce payload | `4096 * bs` bytes | removed |
| allreduce protocol rounds | 1 at `bs<=15`, 2 at `bs=16` | 0 |
| agreement / decision inline payload | 72 bytes | 92 bytes |
| inline exchange calls | 1 | 1 |
| allreduce calls | 1 | 0 |
| transport calls per depth | 2 | 1 |
| serialized transport phases | 2 at `bs<=15`, 3 at `bs=16` | 1 |
| explicit host waits per depth | 3 (GPU producer + allreduce + inline) | 2 (GPU producer + inline) |
| local score readback (host-scan variant) | baseline uses mapped RDMA slot | `4096 * bs` bytes new D2H in minimal patch |
| local readback if winner fused on device | n/a | `8 * bs` bytes |

The full table for `bs=1..16` is in `work/d102/RESULTS.txt`. Total host stage capacity is unchanged at 3,080,192 bytes; `kDspine2MaxP1=131072`, `kDspine2MaxTail=114688`, `kDspine2MaxScores=16384`.

## Candidate protocol

Payload is fixed 92 bytes, little-endian, no padding, `<= 96` inline limit:

- bytes `0..3`: local `hm_engine_status_t`;
- bytes `4..67`: 16 raw FP32 local-winner scores;
- bytes `68..87`: 16 x 10-bit candidate slots;
- bytes `88..89`: active mask;
- bytes `90..91`: valid mask.

A naive record layout of 4-byte score + 2-byte slot for 16 sequences plus 4-byte status is 100 bytes and overflows the inline limit. The implemented layout packs slots into 20 bytes total (160 bits).

Qualification and logic:

- Greedy: run only when `min_cum_prob == 0.0`; local scan skips invalid IDs, non-owned slots, and non-finite scores; highest FP32 score wins, ties lower global ID.
- Sampled: run only when every sequence in the sampled batch has `top_k == 1`; local scan computes `inv_t = 1 / double(max(temperature, 1e-5f))` and compares `double(score) * inv_t` higher, ties lower candidate slot. A valid owned non-finite score sets local status `HM_ENGINE_E_HIP` and fails closed. Temperature `+inf` yields `inv_t=0`, all keys equal, earliest valid slot wins, matching the source tie rule.
- Exchange: one `exchange_inline`; peer payloads are looked up by `e.fabric.peer_link[rank]`, never by peer-array index.
- Combine: sorted minimum nonzero status code (matching baseline); validate slot bounds, candidate ID bounds, sender-shard ownership, finite score, equal active bits, owner active mask subset of `ran_mask & (depth+1 < target_k)`; malformed records return `HM_ENGINE_E_PROTOCOL`. Winners combine greedily by score desc/global ID asc or sampled by key desc/slot asc. No finite winner returns `HM_ENGINE_E_HIP`.
- Sparse Q for sampled is reconstructed as one-hot: valid IDs in candidate order, probability `1.0` at winning slot and `0.0` elsewhere. The baseline's one-hot probability is exact, including extreme temperatures and `top_p` values; verified bitwise in differential cases.
- Commit drafts, `pending_draft_count`, deterministic flag, active mask, and sparse row only after exchange/validation success.

The concrete unbuilt delta against `reference-v8/kernels/runtime/src/dspine2.cpp` is in `work/d102/proposed_delta.md`: qualified branch reuses `e.dspine2_cand_vals` and pinned `e.dspine2_step_scores_pin`, avoids `F32HostReduction::begin`, does one D2H score readback and one 92-byte inline exchange, and leaves unqualified paths untouched. It adds no replicated weights and no new persistent allocation for the minimal host-scan version.

## Exactness argument and tested edge cases

Exactness for qualified configurations follows from these checked facts:

1. Each valid candidate ID belongs to exactly one vocab shard. The baseline canonical FP32 reduction `((p0+p1)+p2)` produces the owner's finite dot plus zeros, which is bitwise the finite dot except signed zero (`-0.0 + +0.0 = +0.0`). Signed zero does not affect greedy ordering, `double(score)*inv_t` ordering (both compare equal), or one-hot result. Invalid IDs are `-INFINITY` on all ranks and skipped; non-finite owner dots are skipped by baseline selection and either skipped by qualified greedy or rejected fail-closed by sampled.
2. Greedy argmax is a total order (higher score, lower ID), so distributed combination across ranks is independent of rank/link ordering.
3. `top_k=1` always produces exactly one positive probability `1.0`. Baseline comparator order is `double(logit)*inv_t` descending with ties by valid-candidate index; valid-candidate order is candidate-slot order after invalid filtering. Candidate slot ties therefore reproduce baseline order, including unsorted candidate positions and `temperature=+inf`. For positive finite `inv_t`, distinct finite FP32 scores preserve strict order when multiplied in double; `-0.0` and `+0.0` tie as required.
4. Sparse Q count/order/probabilities are reconstructed exactly when every owned valid score is finite. Non-finite valid scores are rejected instead of fabricating a sparse Q mask.
5. Active mask is independent of score values in qualified configs (`min_cum_prob=0` greedy, or `target_k` capped sampled `top_k=1`), so all honest ranks produce identical active bits. Owner bits are validated against the allowed mask.
6. Error precedence is sorted minimum nonzero status code, matching `dspine2_agree_error_and_payload`.

Tests in `dspine2_decision_proto.cpp` cover:

- real unordered `dspine2_merge_topk` output order (not score-sorted), ordered reference set equality, signed-zero bit preservation, invalid/sentinel filtering, production-shaped rows for `bs=1,2,4,8,16`;
- greedy `min_cum_prob=0` differential over uniform/quantized-ties/extreme/narrow patterns, varied target sizes (`{2,8,1,5}` at `bs=4`), all 8 link-order masks;
- sampled `top_k=1` differential over temperatures `{0.05, 0.7, 1, 2.5, 1e5, +inf}` and `top_p` `{1, 0, 0.95, 0.5, 1e-3}`, min-cum thresholds `0` and `0.30`, all 8 link masks, bitwise sparse-Q equality;
- injected invalid IDs (`UINT32_MAX`, `kVocab`, `kVocab+9`) and invalid scores at invalid slots; valid nonfinite score fail-closed sampled behavior; greedy skip behavior; all-invalid `HM_ENGINE_E_HIP`;
- ties on unsorted arrays where token-ID tie breaking would choose a different token; temperature `+inf` where naive max-logit choice differs; sampled tie sparse Q;
- Pass-1 `top_k=1` prefix length max-p exactly `1.0` over random/extreme rows and thresholds `0, 0.30, 0.5, 0.999999, 1.0`; Pass-1 threshold equality continues, just above stops; `top_p=1/n` boundary one-hot versus just-above not one-hot;
- statuses `{HIP, OK, PROTOCOL}` consensus, out-of-range slot, wrong-shard owner, wrong peer-array order, transport failure with no commit;
- capacity: `bs=17` rejected, `k_cand=1025` rejected, 92-byte roundtrip for all batch sizes and special raw FP32 bits (NaN, infinities, signed zero, subnormal, max float), naive 100-byte payload rejected.

## Negative controls and counterexamples

All negative controls were executed in the same CPU binary:

1. **Naive greedy rank-block summation changes stopping.** On real unsorted candidate data (trial 1), candidate-order double denominator gives `p_base = 0.013630734996173764`; rank-block order gives `p_naive = 0.01363073499617375`. At threshold `0.013630734996173762`, baseline active mask is `1` (continue) and naive is `0` (stop). This is why greedy with `min_cum_prob > 0`, including default `0.30`, is rejected by candidate dispatch.
2. **Naive sampled partial normalization changes distribution and draw.** Unfiltered sampled distribution over the same candidate set: baseline and rank-block normalized probabilities differ bitwise; at first differing prefix index 107, baseline cumulative `0.11787149470766119` versus naive `0.11787149470766117`; a draw between them selects token indices 107 versus 108. This is why sampled `top_k != 1` is rejected.
3. **Token-ID tie breaking is wrong for sampled `top_k=1`.** Unsorted IDs `{900,100,500}` with equal scores: baseline and candidate select slot 0 token 900; naive lower-ID selection returns 100.
4. **Temperature `+inf`.** IDs `{10,20}`, scores `{1,5}`, `top_k=1`: baseline and candidate select token 10 (all keys equal, earliest slot); naive max-score selects 20.
5. **Non-finite valid score and sparse Q.** IDs `{10,50000}`, scores `{NaN,1}`: baseline optimized select skips NaN and returns sparse count 1 with ID 50000; naive ID-only reconstruction would produce count 2. Candidate fails closed with `HM_ENGINE_E_HIP` consensus for sampled; qualified greedy skips NaN and matches token 50000. In the real source the scoring kernel also calls `hm::reject` for a non-finite dot, so fail-closed preserves the no-silent-success contract.
6. **Payload overflow.** 4-byte status + 16 x (4-byte score + 2-byte slot) = 100 bytes > 96; bit-packed candidate is 92 bytes.
7. **Topology.** Reversed peer-link maps and the wrong peer-array order are tested; candidate passes all 8 permutations and wrong-order control is rejected.

## Host CPU microbenchmark and interpretation

From `work/d102/RESULTS.txt`, section `CPU microbenchmark (host decision path only, core pinned externally)`, median of 5 trials, `clang++ -O2` build, `taskset -c 15`, no transport/GPU delay included:

| shape | mode | baseline ns | candidate host-scan ns | candidate fused floor ns | host-scan ratio | fused floor ratio |
|---|---|---:|---:|---:|---:|---:|
| bs=1 | greedy `min_cum=0` | 710.2 | 904.1 | 230.2 | 0.785 | 3.085 |
| bs=1 | sampled `top_k=1` | 3247.0 | 1683.8 | 899.3 | 1.928 | 3.611 |
| bs=8 | greedy `min_cum=0` | 5956.9 | 5708.0 | 284.7 | 1.044 | 20.924 |
| bs=8 | sampled `top_k=1` | 32332.5 | 12097.6 | 5311.5 | 2.673 | 6.087 |
| bs=16 | greedy `min_cum=0` | 12379.0 | 10860.4 | 304.0 | 1.140 | 40.724 |
| bs=16 | sampled `top_k=1` | 63359.6 | 24076.7 | 10694.0 | 2.632 | 5.925 |

Spreads on the final run were 11.1/11.2/1.5 ns (bs=1 greedy), 90.5/141.4/198.1 ns (bs=1 sampled), up to 4854.4 ns baseline spread at bs=16 sampled; these are rough host-only repetitions, not statistically controlled hardware benchmarks. Earlier identical runs differed by several percent (bs=1 greedy fused ratio around 2.9x to 3.1x), so do not treat the 3.085x row as a qualified 3x result.

Interpretation:

- The host-scan candidate is slower than baseline for greedy at `bs=1` (0.785x) because it still scans all 1024 candidate slots and performs encode/decode/combine, while baseline greedy `min_cum_prob=0` only scans and compares. At larger `bs`, host-scan greedy is about 1.04x to 1.14x faster.
- Sampled `top_k=1` host-scan is 1.93x to 2.67x faster because baseline allocates/sorts and copies sparse probabilities; it still does not reach 3x on the host decision alone.
- The fused-floor column assumes a device-local winner reduction removes the host scan (still paying one small readback and one inline exchange); it is a host-CPU floor, not measured GPU/D2H/RDMA speed. It reaches or exceeds 3x in this run except greedy bs=1 is borderline/noisy. No hardware phase fraction is assumed.

## Conditions for net gain and 3x

Let `B_j` be baseline cost for qualified tail depth `j` (`score_allreduce + agreement_exchange + baseline_select`), `C_j` candidate cost (`local_score_readback + candidate_select + inline_exchange`), and `T_total` the complete decode step including target verification and untouched phases.

- Isolated decision-path speedup is `sum(B_j) / sum(C_j)`. Isolated 3x requires `sum(B_j) >= 3 * sum(C_j)`.
- End-to-end speedup after removing `Delta = sum(B_j - C_j)` is `T_total / (T_total - Delta)`. End-to-end 3x requires `Delta >= (2/3) * T_total`.
- If the unmodified work `U` (target model pass, tail projections, other collectives, Pass-1 allgather, slot-0 agreement, scheduler, etc.) satisfies `U > T_total / 3`, then even eliminating all modified tail work caps speedup below 3x. At `U == T_total / 3`, 3x requires removing essentially all remaining work.
- At `bs=1`, the minimal host-scan patch adds a 4096-byte D2H score readback and host scan; the removed score allreduce is also 4096 bytes one-round plus 72-byte inline agreement. Net gain therefore needs measured `T_allreduce + T_agree + T_select_base > T_D2H_4K + T_inline_92 + T_select_cand`; the CPU result shows `T_select_base < T_select_cand` for greedy, so the allreduce/agreement waits must exceed the added copy/host cost, or the device-fused `8*bs` readback variant is required.
- At `bs=16`, the baseline score allreduce is two-round 65536 bytes plus 72-byte inline exchange, replacing it with a 92-byte inline decision is the strongest payload/phase reduction. The candidate still needs either the 64 KiB local readback or the fused 128-byte readback; the fused variant is the practical net-gain candidate.
- Exactness is independent of these timings: all qualified paths preserve outputs; unqualified inputs remain on baseline.

No hardware speedup is claimed. All transport and GPU phase times above are unmeasured on target hardware; only host CPU decision logic and modeled logical counters were measured.

## Verification commands and artifacts

Final CPU build and run (core 15, finite timeout, file-size cap; no network/HIP/Cargo):

```sh
ulimit -f 16384
taskset -c 15 clang++ -O2 -std=c++20 -Wall -Wextra -Werror \
  -fno-fast-math -ffp-contract=off \
  work/d102/dspine2_decision_proto.cpp -o work/d102/dspine2_decision_proto_clang
timeout 120 taskset -c 15 ./work/d102/dspine2_decision_proto_clang work/d102/RESULTS.txt
```

Observed result: `D102 prototype checks=318 failures=0 results=work/d102/RESULTS.txt`; exit 0. Compiler used: `clang++` 23.1.8 (CPU only). A CPU `g++` attempt was blocked by the session's 450 MiB virtual-memory limit before final binary build; final evidence is the clang++ build above.

Artifacts and SHA-256 (all under `work/d102/`):

| artifact | sha256 |
|---|---|
| `dspine2_decision_proto.cpp` | `fcc8af49c0072a71e33c222c4c0e691e27c1520bb67df4674aaba1431890c102` |
| `RESULTS.txt` | `43b251dc01407b81bd0d79c32d1759965c349418e5ea7e3fb7d4f495beed16c8` |
| `PLAN.md` | `2aadf7939fab9cdff5d9f35f0befb1ba05767fc0ab8a41efb08ceb6b3ee6d533` |
| `proposed_delta.md` | `d05e7a9f37805c07be9204b848990ed99cf58cebed684700417ba5fd831e0839` |

All checks in `RESULTS.txt` passed. No original test file or reference source was edited. No model weights, private data, logs, or unrelated checkouts were read.

## Limitations and retention

- No target hardware measurement, HIP build, Cargo build, device run, or cluster access. `gfx1151` behavior, real RDMA latency, D2H copy cost, and GPU local-reduction cost are unknown.
- Default greedy (`0.30`) and sampled `top_k != 1` are unqualified and retain baseline. The default configuration therefore gets **no** benefit from this delta.
- Pass-1 Top-1024 allgather (64 KiB per rank at `bs=1`, 1 MiB at `bs=16`) and target-size agreement remain; they are not removed by this work.
- Minimal host-scan delta adds a full local score D2H readback per qualified depth; only the proposed device-local winner fusion reduces that to `8*bs` bytes and needs its own correctness and timing gate.
- Sampled non-finite valid scores fail closed earlier than the synthetic `dspine2_select_token` helper would skip them; the real scoring kernel already flags non-finite dots, but the host-scan delta returns error before emitting an intermediate token.
- Candidate rejects malformed/inconsistent peer active bits and wrong-owner records more strictly than the baseline owner-copy agreement; honest successful inputs are identical.
- Fused host-microbenchmark ratios near 3x at bs=1 greedy are noisy and insufficient for a 3x claim. Retention requires exact CPU differential on the final patch plus measured target A/B showing net reduction in the complete critical path without regressions; otherwise keep baseline.

Retention/fallback decision: keep this as a qualified narrow-path candidate only. Do not enable by default or deploy. Fall back to the existing baseline path for all unqualified configurations; no silent approximation.
