# D86 independent review report — Department A (first independent review)

Scope: read-only review of `a77/{test.cpp,run.sh,cost.py,inputs.sha256}` and `../reference-v8/kernels`.
Original hypothesis: ordered rank hand-off or interval certificates can recover exact full-support temperature draws and speculative correction without all-gather of per-rank vocabulary logits.
Verdict: **not substantiated for the real production sharded path**. The ideal binary64 certificate/ordered-CDF core is sound for its stated domain, but the candidate test never runs or models the production sharded kernels, and concrete hostile full-size inputs produce draft, bonus, speculative-acceptance, and residual token mismatches vs the scalar dense reference. Reachability/cost evidence omits exactness-critical host/D2H compute and relies on a new binary64 protocol that does not exist in `reference-v8`.

## Inputs and checksums

All inputs read-only; `(cd reference-v8/kernels; sha256sum -c -) < a77/inputs.sha256` passed for all 9 files.

Input sha256:
- `a77/test.cpp`: `50e06e58a3848b7688c26752f69ef6bc64e0d4e3f69d225dcaa0c861697ecf65`
- `a77/run.sh`: `d953c541a2e8fbdfd77c8c957df30b3f492e87b249b3c6f14e98cf2ebe3f0f2d`
- `a77/cost.py`: `1d0cbdf8c070a0a4a84128590ddc19b5b1f6569918adad50ad53903e79c70de3`
- `a77/inputs.sha256`: `aa3231c674075e3409dd86aba41cbd8cdd3715c84da46460a3fab5b752233850`

Own artifacts under `work/d86/`:
- `PLAN.md` `7ef3977352da3af91dee078dea2f2aea5d9bf5409c02129676563766db5c5abf`
- `review_test.cpp` `f4b4a5447f7bbcc76c3ccc8ff2f30d878a27209ea78674153f537250024fcb2e`
- `review_output.txt` `1b56d458ce892aff4060bd2e66dd2e9e1472291d8f34e8600b2a793a13cb551d`
- `ref_indep.hpp` `96f8929ef8ebcd23b62b04c7ec7c482f4332fad9a4d9d40cc83f6267bcb73442`
- `cost_output.txt` `d636a6fbccc45e17a885cbe18487c48cb8972456e5785b252f0cb357f1320fe2`
- `candidate_run_output.txt` `3bd6bb45dfee1a9f939d22d562bbfaf3592d40bd589d3205c264d30ebed68e21`

## Commands run

Candidate (copy of `test.cpp` plus run.sh sed extraction under `work/d86/cand`, then run; original inputs untouched):
```
cd work/d86
# sed extraction identical to a77/run.sh into cand/tmp/{ref.hpp,verify.inc,commit.inc,draft.inc}
taskset -c 12 bash -c 'ulimit -v 524288; g++ -std=c++20 -O3 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I"$tmp" test.cpp -o "$tmp/test"'
taskset -c 12 bash -c 'ulimit -v 524288; time "$tmp/test"'
```
Candidate test passed its own assertions: `cycles=32807 full=35 errors=3 EOS/cap=4814 rejection0/1/2/bonus=20796 2861 636 3697`, `certificate hit/miss Q,residual,bonus 98420/1 24293/1 3695/4`. Output in `candidate_run_output.txt`.

Independent review test (production scalar code extracted directly into `ref_indep.hpp`; source-faithful CPU simulation of GPU kernels):
```
taskset -c 12 g++ -std=c++20 -O3 -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off -I. review_test.cpp -o review_test
taskset -c 12 bash -c 'ulimit -v 524288; /usr/bin/time -v ./review_test'
```
Result `REVIEW_TEST_OK`, 1.60 s, single core, max RSS 10,060 KiB; output in `review_output.txt`.
`cost_copy.py` run (identical to input) under `taskset -c 12 python3`; output in `cost_output.txt`.

## 1. Extracted reference agreement (production dense scalar path)

Verified extraction line ranges against `reference-v8/kernels`:
- `include/halomesh_engine.h:29-41`
- `runtime/src/runtime_internal.hpp:375-381,1671-1676`
- `runtime/src/math.cpp:19-27` (`split32_extents/offset`), `191-199` (`Rng::next/uniform01`), `418,420-421,425` (scalarized `exact_exp_into`), `428-687` (`build_distribution` + `sample_distribution`)
- `runtime/src/forward.cpp:496-501` (`mix64` additive splitmix), `3133-3201` (`verify_one_row`), `3216-3235` (non-cyclic commit loop)
- `runtime/src/spec.cpp:12-19` (`mix64` finalizer without additive phi), `648-650` (non-sharded draft seed + `sample_distribution`)

Findings:
- Production `exact_exp_into` uses `ExpPool` for `n>=4096 && hardware_concurrency()>1` (`math.cpp:338-425`), but `ExpPool::chunk` computes exactly `std::exp(double(logits[i]) * inv_t - maxv)` per element; all summation/normalization stays scalar sequential in `build_distribution` (`math.cpp:451-463`). Scalarizing it in `run.sh` is bitwise equivalent on a fixed host libm. Production CMake uses `-fno-fast-math -ffp-contract=off` (`runtime/CMakeLists.txt:45-168`), matching candidate flags.
- Independent full-size check (`ref_vs_scalar_full`, 2 hostile full rows × temps 1.0/0.7/1e-8) matched extracted `build_distribution` bitwise (`equal=1`). Extracted hot-set code vs full-sort brute (`maxdiff=0`) on configs `{t=1,k=0,p=1}`, `{t=.6,k=40,p=.95}`, `{t=1,k=40,p=1}`. Candidate only invokes the full-support branch (`top_k=0,top_p=1`); it does not exercise hot-set or filtered branches.
- **Important scope gap**: extraction agrees with the *dense host scalar* draft/verify path, not with production sharded kernels. Production sharded path is FP32/float-reduction based: `collectives.cpp:928-978` (`combine_sharded_softmax_stats` float `local_max/local_sum`, float `local_target`), `collectives.cpp:1004-1010` exchange packs 8 bytes/row (float max+sum) or 12 with draft logit, `1054-1075` token+FP32 logit stride 8, `1108-1122` float residual sums; GPU kernels `runtime_ops.hip:1717-1965` (`expf`, 256-thread tree reductions, Hillis-Steele warp scan, FP32). Production `test_runtime.cpp:6569-6799` itself only requires `max_abs_err<1e-6`, `l1_err<1e-5`, `exact_matches>=90/100`, residual total diff `<1e-5`.
- Production single-row/prefill unfiltered sampling uses `sample_row` → `logits_local_gumbel` (`forward.cpp:550-567`, `runtime_ops.hip:1667-1716`), not `build_distribution/sample_distribution`; candidate test does not model this surface. Production `verify_sharded_unfiltered_batch`/`draft_sample_sharded_depth` are only for `spec_unfiltered` (`runtime_internal.hpp:1621-1623`).

## 2. Exact counterexamples (source-faithful production kernel simulation vs scalar dense reference)

All full-size V=129280, split widths `[43104,43104,43072]` (`split32_extents`). Production path simulation follows `runtime_ops.hip` 256-thread block reductions via exact `__shfl_down` tree order, Hillis-Steele `__shfl_up` warp scan, `collectives.cpp` combine/select, and `spec.cpp`/`forward.cpp` formulas. Where noted, inputs are robust to device `expf` ULP differences (`expf(0)=1` exact, `expf(-1000)=expf(-120)=0`, tiny mass below half-ulp).

### 2a. Flat full-support draft draw (production float `local_target` cast)
All logits `0.0f`, temp 1.0, step 1, seq 1, emitted 1, depth 0:
- `seed=261`, `u=0x1.f69f2c5fd40fp-5`: dense scalar `sample_distribution` token `7931`; production `draft_sample_sharded_depth` token `7932`, owner 0, `local_target=0x1.efcp+12`, `qd=7.7351485148514852e-06`.
- Mechanism: `select_owner` casts `local_target` to float (`collectives.cpp:977`), rounding the CDF cut; all weights are exact `1.0`, local sums exact integers, so expf ULP cannot change this.

### 2b. Flat full-support bonus draw (verify row 3)
All logits `0.0f`, step 2, seq 1, emitted 1, r=3:
- `seed=398`, `u=0x1.1bc93ff358a08p-3`: dense token `17913`; production sharded token `17914`, owner 0, `local_target=0x1.17e8p+14`.

### 2c. Full-size optimized reduction loss (256-thread float per-thread sums)
Row: tokens 0..255 logit `0.0f`; tokens 256..V-1 logit `-17.32868f` (`expf` ≈ `2.9802306400483758e-08 < half-ulp(1)=5.9604644775390625e-08`). Each of the 256 threads starts with one big token `1.0` then adds ~168 tiny terms; every tiny addition rounds back to `1.0`. Shard 0 float `local_sum=256`, missing `42848*2^-25≈0.001277` mass; combine `sum_v=256.00256824358718` vs true double `256.00384521484375`, relative error `4.98809404796681e-06`.
- Verify bonus row seed `28`, `u=0x1.adfe7bda0c601p-1`: dense token `215`; production token `214`, owner 0, `local_target=0x1.adff96p+7`.

### 2d. Residual correction mismatch (GPU path, total>0)
`p`: logits `0` on A={i*15, i=0..8191}, `-1000` elsewhere; `q`: logits `0` on disjoint B={A+7}, `-1000` elsewhere. Scalar dense residual is exactly `2^-13` on A, `z=1`, total `1`; production `logits_residual_sum` returns exact float `r_sums=[0.350830078125,0.350830078125,0.29833984375]`, total `1` (GPU path, not CPU fallback). Residual weights are exact powers of two and `expf(0)=1`, `expf(-1000)=0`.
- Seed `18821` (after one acceptance draw), `u_res=0x1.20efffe682b5fp-1`: dense residual token `69330` (A[4622]); production `logits_sample_residual` token `69345` (A[4623]), owner 1, `local_target=0x1.b54p-3`. Cause: float `local_target` rounding in `select_sharded_owner` vs double scalar CDF.

### 2e. Speculative acceptance flip (`u*qd < p_d`)
Draft row `q`: 256 tokens `0`, rest `-18.021827f`; target row `p`: 256 tokens `0`, rest `-17.32868f`. Production float sharded normalization loses shard-0 tiny mass: `q_sum_v=256.0012841211788`, scalar `q_sum_true=256.00192260742188`; `p_sum_v=256.00256824358718`, scalar `p_sum_true=256.00384521484375`.
- Seed `799926` (candidate convention draft step 1, verify step 2, seq 1, emitted+r=1), draft token `129` (dense and production agree), verify `u=0x1.ffff32d565de5p-1`: dense accept `0`, production accept `1`; `dense_ratio=0x1.ffff0400f80fp-1`, `prod_ratio=0x1.ffff57b06f29dp-1`.

### 2f. Underflow residual → hidden dense all-gather fallback
`p[0]=0, p[T=43210]=-120`, others `-1000`; `q[0]=0`, others `-1000`. Scalar dense residual has `z=7.6676480737219997e-53 >0` at T (double `exp(-120)`), and scalar token is `43210`. Production float `expf(-120)=0`, all `r_sums=0`, total `0`. Production `verify_sharded_unfiltered_batch` routes `total<=0` to `cpu_idx` dense CPU path (`forward.cpp:2584-2609`, then `2639-2674`: `gather_full_logits` p and q, `build_distribution`, scalar residual sampling). Scalar parity is preserved **only by falling back to all-gather**, contradicting “without all-gather” reachability/cost; candidate test models zero residual as error (`pick` returns -1), not this production fallback with scalar-positive residual.

### 2g. Ideal binary64 certificate/ordered model (candidate's own abstraction)
Hostile nonnegative vectors (sum up to 2, extreme dynamic range, subnormal-heavy, alternating powers of two), 60 trials, 2640 checks, 2096 certificate hits:
- Max grouped-vs-sequential boundary error `3.6441960560296138e-12`; guard `2^-29=1.862645149230957e-09`; ratio `0.001956`.
- Analytic worst-case: for N≤129280, S≤2, difference ≤ `2*γ_N*S` with `γ_N≈N*2^-53/(1-N*2^-53)` ≈ `2.87e-11*S` → ≤`5.74e-11`, about 1/32 of guard. All hits matched ordered; no counterexample found **inside the ideal binary64 model**.
- Caveat: when total is below guard (e.g., subnormal residual), certificate can never hit (`prev+guard<=cut` impossible) → always ordered fallback; candidate cost.py assumes hit/miss frequencies and does not model mandatory fallback frequency under tiny-total residuals.

## 3. Transport cost and reachability audit (`cost.py`)

Reproduced outputs (`cost_output.txt`):
- S1 dense `(7239776,5)`; device bonus `(576,8)` reject `(600,9)`; ordered `(2064,32)` ratio `3507.64`; hit `(1680,24)` ratio `4309.39`; miss `(2304,36)` ratio `3142.26`.
- S8 dense `(57918208,19)`; device `(4608,11)` reject `(4800,12)`; ordered `(16512,48)` ratio `3507.64`; hit `(13440,36)` ratio `4309.39`; miss `(18432,54)` ratio `3142.26`.
- D2H per stream `3,619,840` B; Q S8 max-shard/dense `8,275,968 / 24,821,760`.

What is correct/credible:
- Dense formula matches production: 7 rows (4 p +3 q) × V floats over 6 directed links = `7*V*8`; cyclic decision exchange `6 links*16 B/stream = 96 B = 6*16`; phases `3 draft-depth gathers + 2*S` (verify gather + cyclic decision per run); `HM_RDMA_INLINE_MAX_BYTES=96` (`halomesh_transport.h:73`).
- Device baseline matches production sharded exchanges for S≤8: per depth 8 B stats +8 B token/FP32-logit sample =16 B ×3 depths; verify stats 44 B/stream (3×12 draft rows +8 bonus); bonus sample 4 B; reject replaces bonus sample with residual sample (4 B) plus residual-sum exchange 4 B → `+24*S` network bytes and `+1` synchronous phase. Phase packing (verify stats 44*S bytes at 96 cap; sample exchange 12 samples/call) matches `ceil` values tested.
- Proposed protocol model is coherent with candidate test's abstraction: `4*(rows+drafts)` max-logit/known-draft exchange, 3 binary64 sequential rank-handoff phases for exact normalization, 1 local-sum phase + vote for certificate hit, 3 phases+vote for ordered; `vote=12` for q (token+double q_d) vs 4 for bonus. Minor error: `miss` adds `[8*final]*2+[vote]` after the hit path's `[8*final,vote]`, counting a wasted initial vote phase (5 final phases); reusing rank0's local sum from the first packet needs only 2 more handoff phases + final vote =4 phases (same as ordered). This overestimates misses by one vote phase (conservative, not optimistic).

Fatal reachability/cost gaps:
1. **No production implementation of the hypothesized protocol.** `reference-v8` has no binary64 exchange (`exchange_softmax_stats`/`exchange_residual_sums` send FP32; `exchange_sharded_samples` fixed stride 8 token+FP32 logit). Candidate test models centralized `Shards` with all local shard vectors present; it does not implement or verify the distributed 3-phase ordered handoff for exact normalization (`Shards::fold` assumes all shards available and exact global sequential fold), saved double q normalization stats/probs, or new wire formats. Production slab state stores only `max_q` float, `sum_q`/`q_d` double (`runtime_internal.hpp:691-696`); no exact per-token double q probs stored.
2. **Exactness requires host-libm-identical double math on GPU FP32 logits.** Head projection runs on GPU FP32 (`HeadProjection::load`/`linear_bf16_to_f32`, `forward.cpp:2270-2285`). Scalar dense reference uses host `std::exp(double(logit)*double(inv)-double(max))` and sequential double sums. Production sharded kernels use device `expf`, float products/tree sums/scan (`runtime_ops.hip:1717-1965`). Matching scalar bitwise on GPU would require device double `exp` bit-identical to host libm (not established; vendor `exp` ULP differs) and exact sequential summation order (parallel tree/scan changes rounding). Otherwise local logits must be copied D2H and processed on host: per rank 7 rows × local width ×4 B = `7*43104*4 = 1,206,912 B` per stream (cluster total `3,619,840 B` = `7*V*4`, exactly the number cost.py prints at the bottom). That D2H payload equals the dense busiest-link payload per stream and is half the dense cluster network bytes; it is excluded from the byte-ratio table. Host double exp work is ~`7*V=905k` exp/stream/step across cluster (≈301,728 per rank), sequentially summed per shard handoff, competing with CPU Control Plane/Armor. None of this latency/compute appears in cost.py.
3. **Phase latency not measured.** Proposed exact protocol needs 24–54 synchronous `exchange_inline` round trips per step vs dense 5–19 and current approximate device 8–12 (S1–S8). Inline payloads are ≤96 B; cost is dominated by per-round-trip latency, not bytes. `cost.py` explicitly states “No headers, credit or timing”; `saved busiest-link B/extra phase` is a byte ratio per added phase, not a time bound. Without hardware timing, even the transport-only win is unproven; with D2H/host compute included, end-to-end win is doubtful.
4. **Reachability gates/limits.** Sharded paths require `spec_unfiltered` (`temp>0, top_k==0, !(0<top_p<1)`, `runtime_internal.hpp:1621-1623`), `count<=kMaxDraftBlock=8`, `head_rows<=43104`, rank<3, 64 q slabs (`spec.cpp:47-65`); verify handles only non-prefill `count>1`, `pending_q_sharded_count>=count-1`, ≤64 qruns/≤128 vrows, mixing dense/cyclic fallback otherwise (`forward.cpp:2352-2403,3047-3102`). Candidate test covers only 4 verify rows/3 drafts/single stream/full vocab (`full=35` cycles); does not cover filtered paths (still all-gather), single-row/prefill Gumbel path, multi-stream batching, sparse Q, or fallback triggers. Underflow/zero residual routes to dense all-gather (`forward.cpp:2584-2609,2639-2674`).

## 4. Findings summary

1. Candidate test and extracted reference are self-consistent with the **dense host scalar** draft/verify path for full-support; extraction fidelity verified (including scalarized `exact_exp_into` equivalence and independent 0-ULP checks).
2. The ideal binary64 certificate/ordered CDF math is sound for N≤129280, nonnegative probs, sum≤2 with a 2^-29 guard (~32× analytic margin; observed max boundary discrepancy 3.6e-12).
3. The claim does **not** hold for real production sharded code: concrete full-size mismatches exist in draft draws (`seed=261`), bonus draws (`seed=398`), float-reduction-sensitive rows (`seed=28`), residual correction (`seed=18821`), and acceptance (`seed=799926`). Production's own sharded test tolerates these differences (`test_runtime.cpp:6727,6749,6778`).
4. Underflow residual (`z=7.6676e-53` scalar, float sum 0) shows production silently falls back to dense all-gather, not exact sharded sampling; candidate test models error, not fallback.
5. Cost.py's baseline and proposed payload/phase bookkeeping are mostly sound, but (a) miss mode overcounts one vote phase, (b) proposed protocol has no implementation/validation, (c) exactness requires host scalar double computation/D2H of 3,619,840 B per stream (excluded from ratio), and (d) 24–54 inline round trips vs 5–19 dense/8–12 device have no latency measurement.

Recommendation: reject “exact full-support draws and correction without all-gather” for the current production sharded path. Keep dense scalar all-gather for exact parity, or keep sharded path explicitly approximate (as current tests do). Any follow-up exact protocol must implement and test binary64 ordered handoff/exchanges against the real dense reference, prove host-libm double parity or run exact double host math, account for D2H/host latency, and measure phases on hardware before claiming lossless end-to-end wins.

## Limitations
- No GPU/device/network/hardware access; production GPU kernels were simulated on CPU from source with host `expf`/float arithmetic. Counterexamples were designed hardware-ULP-robust (exact `expf(0)=1`, float underflow to 0, tiny mass below half-ulp) and reductions depend only on IEEE float summation order/rounding, but actual device execution was not run.
- Did not test dspine2/sparse Q paths, filtered top-k/top-p, multi-stream physical scheduling, RDMA latency, or full engine integration; source inspection of those paths only.
- No candidate/input files modified; no builds of reference runtime; single core `taskset -c 12`, one job, max RSS 10,060 KiB; no network/devices/deployment/commits/children.
