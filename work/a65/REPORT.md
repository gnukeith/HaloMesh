# A65 | Compute once at an existing rounding boundary

**Preliminary, L3 host arithmetic and L2 counts.** Test moving the existing Engram activation conversion to its producer first. This removes repeated work even for unrelated rows. The best actual linear identity across verification positions is a fixed vocabulary table for layer zero, before position enters. The best contextual identity is the Engram projection of a four-symbol window, before the hidden-state gate. None establishes a 3× engine gain. Reject a general cross-user activation dictionary.

## Scope and evidence

The following paths refer to the supplied reference-wave8 tree (v3d gateway and v7b kernels) unless marked V for reference-v8. R means kernels/runtime/src and H means kernels/hip. No gateway behavior is inferred from V.

* control-plane/src/http.rs:1028–1035 authenticates. scheduler.rs:547–587 allocates verification and prefill. ffi.rs:2696,5265 leads to R/engine.cpp:2413–2418,1932–1955 for plan construction, broadcast and execution. R/forward.cpp:2855–2887 advances per-sequence history and starts NVMe work behind embedding. Lines 2096–2134 cover capture and ordered execution, 1774–1814 and 1835–1859 cover residual mixing, normalization, attention and FFN. Attention reads position and private KV before output projection and reduction at 1393–1425. Sampling, verification and callbacks remain downstream at 3017–3031,3105–3133,3256–3277. HTTP output and Armor remain separate obligations (http.rs:657–672,1702–1735).
* V/R/forward.cpp:378–449 adds an optional gathered-embedding path. V/R/engine.cpp:1148–1161 initializes it off, with a default minimum of 64 if enabled. V/R/engram_allgather.hpp:15–39,53–56,137–150 specifies three ranks, up to 256 rows and no captured execution. V/R/collectives.cpp:688–717 stages and gathers, including the non-pipe producer sync and copy out. V runs three projections per rank and adds rank 0 then 1 then 2. Wave8 projects locally then reduces (R/forward.cpp:383–416). Do not mix the measurements or count V as an existing Wave8 saving.
* No target profile is available. Brief observations of 39.37 solo and 8.64 slowest at eight imply illustrative service time cuts of 60.63% and 78.4% to reach 100 and 40 at fixed work. These runs do not qualify. The supplied cold first-event and cached follow-up numbers establish neither component share nor tool latency. Stock greedy differences and unresolved sampled behavior block parity claims.

## 1. First experiment, fixed work per row

R/runtime_ops.hip:17–36,730–748 checks the capture guard and expands eight 256-value columns from E4M3 and per-32 exponents through BF16. R/loader.cpp:638–643 and R/forward.cpp:395–407 give local K=2048, N=25600 with FP32 output. H/linear.hip:70–85,179–225,347–404,494–559,590–649,675–677 and H/formats.hpp:32–37,172–196 show the next conversion repeats for every output tile. These linear sections match V. The 32-input group peak, scale and rounded values depend on no output column, weight, peer or other user.

**Candidate, same contract conditional on device proof.** In the producing wave preserve FP8 expansion, exponent multiplication and BF16 rounding, then execute the existing peak validation, floor, scale and E4M3 rounding exactly once. Store the already-rounded operand as 32 signed E4M3 codes and one biased exponent. Use separate contiguous planes for aligned loads. Decode to exactly the former BF16 fragments or half pairs in each consumer, preserving both signs of zero. Keep identical FMA, WMMA, partial sums, final casts, rank order, guards and status propagation. No extra launch or lookup is intrinsic. Use per-lane, per-chunk scratch and erase on cancellation/reassignment. A packed attention input overload still re-quantizes (H/linear.hip:264–270,509–558), so merely changing the pointer type is insufficient.

For finite groups p=max(1e−4f,max |x|). The source picks the smallest power of two s with 448s ≥ p. Its exponent byte ranges from 105 to 247. In the host RNE model the bias trick rounds magnitudes on the E4M3 grid, with spacing 2⁻⁹ below 2⁻⁶. Every resulting value fits BF16 and half exactly. The packet represents the existing **consumer operands**, not the intermediate BF16 row for arbitrary readers. Retain original error semantics for nonfinite inputs, including weight checks. Never use raw storage codes as the operands. A constant 2⁻⁴⁰ survives BF16 yet rounds to zero after the peak floor. Scale-free equality also fails. Constant 1 and 2 produce equal codes and different scales.

### Scorecard per rank and projection

Full live unpadded launches. Counts are logical input bytes before caches and transactions. Packet reads assume one scale fetch per group per tile, ideal coalescing, no broadcast duplication. Pack writes replace 4096 bytes per row in the fused version.

| Rows | Repeated conversions per group → candidate | BF16 reads | Packet reads | Packet writes |
|---:|---:|---:|---:|---:|
| 1 | 3200 → 1 | 13,107,200 | 6,758,400 | 2,112 |
| 4 | 1600 → 1 | 26,214,400 | 13,516,800 | 8,448 |
| 32 | 1600 → 1 | 209,715,200 | 108,134,400 | 67,584 |
| 64 | 400 → 1 | 104,857,600 | 54,067,200 | 135,168 |
| 256 | 200 → 1 | 209,715,200 | 108,134,400 | 540,672 |

N divided by 8 GEMV columns, 16 small GEMM columns or 64/128 wide columns gives the factors. All 52,480,000 native weight and scale bytes and 2mKN nominal FLOPs remain per local projection. Cold compulsory weight traffic alone can dominate solo. A 4096-byte row might already stay on chip. Compare actual changes in DRAM and cache traffic separately from reductions, shuffles and register use. Let C be measured per-group conversion cost, D unpack cost, P producer/pack cost including one conversion, t tiles. The operation budget wins only if t(C−D)>P plus exposed extra memory and scheduling cost in matching units. Test an unpack-free control using 32 BF16 operands and FP32 scale (68 bytes per group) to isolate this trade-off.

V only, later experiment. An exact packed allgather would shrink the three-slice 256-row buffer from 3,145,728 to 1,622,016 bytes (48.4375% less payload). This requires new peer agreement, offsets, capacities, alignment for ragged chunks, padded zero rows and collective error propagation. Never send the new format to an old peer. It saves no round trips. V still reads up to three cold matrices (157,440,000 bytes per rank) and executes three GEMMs. First compare with unmodified V, then separately with local projection plus reduction. No transfer savings are attributed to Wave8.

## 2. Two exact linear identities

**All plain text tokens, even at unrelated positions.** R/loader.cpp:485–489,538–564 shards the embedding and optionally replicates the first projections. R/forward.cpp:1997–2029 combines the embedding and expands it four times. R/engine.cpp:836–840 and R/runtime_ops.hip:594–630,3042–3053 show a fixed initial selector and per-row normalization. Layer zero has no Engram, index source or compressor (R/runtime_internal.hpp:323–348). Thus for a fixed implementation and shape the reduced text embedding, its normalization and raw Wq-A and Wkv projections are functions of the token alone. Precompute these two output vectors for the entire public vocabulary before any requests, with the original device graph through those exact cuts. Keep the embedding residual and HC/Sinkhorn branch live. Leave q_norm, Wq-B, KV normalization, RoPE, packing, windows and attention in order (R/forward.cpp:875–896,941–993). Exclude images, substitutions and custom embeddings.

| Cut, one arithmetic class | Bytes per token | Resident bytes per rank | Nominal build MACs if Wq-A and Wkv replicated |
|---|---:|---:|---:|
| Raw Q-A and KV | 3,584 | 463,339,520 | 1,186,149,171,200 |
| Extend through local Q-B, keep raw KV, two groups | 17,408 | 2,250,506,240 | 2,541,748,224,000 |
| Same, three groups | 25,600 | 3,309,568,000 | 3,219,547,750,400 |

R/runtime_internal.hpp:36–55 and R/math.cpp:34–50 give vocabulary 129280, hidden 5120, latent 1280+512 and 2/3/3 local groups of 4096. The narrow table adds one direct read per token plus output writes, 1,468,006,400 lookup bytes for 409600 tokens. It replaces at most one cold 18,350,080-byte replicated dense BF16 matrix pair per ideal single-read launch, with a read-only crossover of 5120 rows. FP8, compressed weights, sharding, caches and repeated tiles change that comparison. Building once costs 31.5625% of one 409600-token pass through that pair in row work, excluding initialization and synchronization. At equal cost per row the build alone needs over 129280 served rows to amortize. In a full 40-layer pass with one logical copy, even extending through all Q-B removes only 3.047% of the MAC count of the 40 Q-B projections alone. This is a local decode experiment, not a large prefill forecast.

Require a separate table or a proof of equivalence for every arithmetic class including original launch shape, padding, reduction, lane, precision, weight layout, rank, model epoch and compiler flags. R/forward.cpp:41–71 and R/runtime_internal.hpp:1848–1861 explicitly preserve launch boundaries. Build with the actual rank assembly including signed zeros. Fail closed on integrity or status mismatch. No prompt-driven population, shared hits, eviction state or private values. Even immutable lookup creates token-indexed cache traffic. Restrict to isolated execution unless cache observation is ruled out or partitioned. No gain justifies weaker isolation.

**Within one request, across disjoint positions.** R/math.cpp:170–189,689–697 maps the current compressed token and three predecessors, including dead/pad semantics, to 24 bucket rows for each layer. Equality of that tuple suffices for all ranks. Equality of one head does not. R/loader.cpp:1976–1986,1999–2017 allows different ordered column maps. Compare full keys after any hash, bind to the same immutable model, layer and launch. Keep prefetch success, every row's validation, history advancement and rollback. Within one isolated 256-row chunk, compute one projection per unique tuple. Agree on the same representatives on all ranks, reduce in original rank order and index the result from the unchanged per-row gate, which still needs private x and mask (R/forward.cpp:379–382). Never reuse gated output. Avoid copying 51,200 BF16 bytes per duplicate by indexing at the gate. Preserve collective partitioning or restore order before reduction if size changes semantics. Graph capture and mixed users are excluded.

The synthetic history test uses identity token mapping, 1600 consecutive chunks with history carried across boundaries, and no cross-chunk retention. It pads below 65 to keep the original wide dispatch. At 256 rows a drop to 192 unique rows saves one of four 64-row tiles. Reducing 256 to 255 saves none. The map needs 8192 bytes of four-int64 keys plus indices and collision handling per chunk. Charge comparison, compaction, gather/scatter, additional barriers and any lost overlap. Misses still pay construction. Per-request hit rates on representative data remain unknown.

| Synthetic period | Unique rows summed | 64-row tiles vs 6400 |
|---:|---:|---:|
| 1 | 1603 | 3200 |
| 64 | 102403 | 3200 |
| 65 | 104003 | 3200 |
| 192 | 307203 | 4801 |
| 256 | 409600 | 6400 |
| 409600 | 409600 | 6400 |

## 3. Why arbitrary fragments lose

For independent symbols with collision probability q, expected equal unordered pairs at aligned K32 offsets are 64 × choose(m,2) × q³². For 256 synthetic rows, uniform alphabets 2, 16 and 256 gave zero hits each, with expectations 0.0004864, 6.139e−33 and 1.804e−71. These are controls, not real entropy estimates. Correlated, sparse and repeated rows can reverse the result. A BF16 hash scan costs 4096 bytes per row. Full pairwise comparisons at m=32 read up to 4,063,232 logical bytes. Storing every K32 FP32 partial for one row costs 6,553,600 bytes before tags. A duplicate within a still-live WMMA tile rarely removes a weight fetch. For miss overhead M, net saved time H on each usable hit after lookup and scatter, break-even hit fraction exceeds M/(M+H) when both are positive.

H/dense.hip:137–155 carries FP32 accumulators. A fragment evaluated at zero cannot generally be spliced into one. In binary32, starting at −2²⁴ then adding 2²⁴ and 1 returns 1. Adding their rounded subtotal returns 0. H/linear.hip:381–404,472–490 does reset the two-half K32 part, allowing reuse of that exact subtree with identical operand bits, weight block and instruction semantics. Apply each original scale and add in its own order. H/wave.hpp:50–60 and H/linear.hip:245–258 use a different GEMV tree. No automatic cross-shape, cross-position or cross-layer equivalence follows. Neither equal decoded values without sign nor a hash is a bitwise key. Cross-user hit timing is itself private information. Reject mutable cross-user comparisons even with full equality checks.

## Independent source checks

Offline supplied snapshots only, read 2026-12-30. Repository URLs from the snapshots, revisions from REVISION. No online freshness, dates of publication or external performance claims verified.

* [DeepInfer](https://github.com/deepseek-ai/DeepInfer) cdd32f0ce5827ccdb817745d961d27c5353ec61e, deepinfer/model_executor/models/v4_modules/v41f_projections.py:125–154 accepts an already converted tuple or casts once before fused projection, position and cache handling. Transfer the operand lifetime only. Test local packing independently of position-dependent state.
* [Gufo](https://github.com/gufo-org/gufo) cc8a9bf5b535a0092a792d7c1238849bcbdcc888, src/models/qwen/hip/prefill_chunk.cpp:311–347 produces a shared scratch activation only for consumers that need it. Test producer fusion versus separate staging on HIP. Its Q8 and FP32-direct branches cannot replace the BF16 rounding point here.
* [Atlas](https://github.com/Atlas-Inf/atlas.git) 2d67d6f829d963a5cfe90fe5be197fabc1358ba4, kernels/strix-hip/common/w4a16_gemv_dp4a.cu:15–23,128–153 separates activation preparation and explicitly introduces int8 activation error. Reject this arithmetic. Use only the once-per-input comparison. None of these three inspected functions establishes prompt-fragment reuse rates.

## Reproduction and decision gate

From the assigned worktree run the following on the development CPU.

    cd work/a65
    taskset -c 11 python3 -I -B reuse.py
    sha256sum PLAN.md reuse.py

Python 3.15.2, seeds 65, 650, 651, 652. The printed model counts appear above. Main checks completed with this output.

    BF16 singleton peaks 65536 scale codes 105 247
    mixed finite groups 4576
    constant payloads valid/rejected/different from raw 64210 1326 61698
    projection bit checks 256 counterexamples order/scale/shape PASS

Singleton groups sweep all BF16 bit patterns with 31 zeros including rejection of nonfinite values. The constant-payload sweep classifies invalid encodings and overflow analytically, then compares every finite case. Different encodings need not imply different numerical products. The synthetic table test uses three K=2048 rows, 16 weight columns, two request orders and two FP32 schedules. It tests reuse at the operand boundary, not device WMMA internals, actual RMSNorm, rank collectives, real activations or logits. The first host validator incorrectly rejected exponent 105. The zero peak floor and direct source formula established the correct bound. In-memory mutants dropping zero sign, aliasing table rows, flattening the two schedules or trusting a single hash bucket all failed.

SHA-256 of PLAN.md is 935012dd397a1da123c412165b659818191bdf60605f75c762a981df55effce1 and reuse.py is e43316dad989b65bbf6828d475e651148bf3903ba1ade83d9005f35bff7e104d. Source SHA-256 prefixes for H/linear.hip and R/forward.cpp are 16a0af62a71f and 7b773c1d7311 in Wave8, d9f3d8da8575 and 49c99a732e3f in V. H/formats.hpp matches at 345477d29bb5.

The local ml_redflag_scan.py and perf_redflag_scan.py with --files reuse.py found zero high alerts. Three subset flags are false positives for a constant packet component, comparisons between output schedules and sliding history. All 13 prints are justified offline results. The two cleanup flags are the mandated plan and report. No unused imports or unreferenced functions were found by a local AST check. Ruff and Vulture were unavailable. No production patch, generated data, service, hardware run or approval. Independent review including independent reviewer remains outstanding.

**Falsification protocol after authorization and mandatory independent review.** Freeze exact source, native weights, memory budget, compiler, device clocks, graphs, RDMA and power conditions. Keep a verified rollback build. Compare the stock control, separate pack, fused producer, and expanded 68-byte control one change at a time. Test immutable lookup and history compaction separately. Use single-rank arithmetic first, then three ranks. Measure sustained BW, relevant matrix rate, link throughput and latency, exposed waits, physical bytes, cache hit rate, LDS conflicts, spills, occupancy, conversions and launch counts. Inspect generated ISA. At each rank compare max(actual bytes/BW, required operations/rate) plus unhidden serial work to observed stage time. No measured ceiling percentage is available here.

Use zero-bit tolerance on packed operands, FP32 partials, rank sums, BF16 gates, errors, output logits, greedy tokens and seeded sampled probabilities, RNG advancement, rejection and rollback. Cover 1/4/8/16/17/32/33/64/65/255/256 rows, clipped tiles, cold masks, signed zeros, subnormals, invalid bytes, stale model epoch, rank disagreement, mixed images, cancellations, eviction, two isolated principals and miss-only workload. Abort on divergence, new leakage, timeout or memory pressure. Keep control if a stage fails to save 20% with a positive paired confidence bound or any full-path metric regresses.

Warm up then run at least ten interleaved control/candidate/control trials, report paired 95% intervals and p50/p99. Separate engine production, client arrival, visible output and verified completion. Record cold, warm-prefix and queued TTFT, real tool continuation under 500 ms, cold prefill from short to 409600, solo and 2/4/8 independent 409600-token sessions, aggregate and slowest sustained decode, ITL p99, starvation, every rolling ten seconds and task success. Require 100 solo, 40 each and 400 each rolling, independent 3× decode and prefill, no reasoning-only or repetitive substitutes. If exposed fraction f accelerates by g and extra overhead costs h of baseline, 3× needs f(1−1/g)−h ≥ 2/3. No evidence here establishes that fraction. Only independent sustained replication could qualify.
