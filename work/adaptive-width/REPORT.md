# How wide should verification be on each round?

**These are analytical and simulated solo decode ceilings for Mistral 5 Flash 422B on three gfx1151 nodes. No GPU throughput was measured.** The 636 GB/s aggregate bandwidth, packing factors, routing extrapolations and acceptance profiles are assumptions. Confidence is high in the arithmetic under those assumptions. Actual performance and calibration remain unknown.

**Trim verification to available proposals first.** At 0.75× shared bytes, live width selection raised the median editing rate from 48.87 at M=4 to 61.84 tokens/s for Zipf routing and 59.95 for sticky routing. A simple cap of 28 trimmed to available proposals already gave 61.72 and 59.87. On unfamiliar prose the same controller produced 41.70 and 41.73. A perfect drafter extending MTP-3 at 0.5 ms/token still missed 100. A drafter replacing all three proposals could cross 100 with sufficiently high sustained acceptance.

## Which stopping rule is exact?

M counts the root plus M−1 proposals, at most 32 verified positions. Let qⱼ be the conditional chance of matching proposal j **given all earlier matches** and the information available when choosing width. Let S₀=1 and Sⱼ=∏ᵢ₌₁ʲ qᵢ. One target token always commits. The tail-sum identity gives expected commits A(M)=Σⱼ₌₀ᴹ⁻¹ Sⱼ. This needs conditional calibration, without an independence assumption.

For stationary exogenous round states x, a policy π achieves long-run rate E[Aπ]/E[Tπ]. At trial rate R define F(R)=E[max_M {Aₓ(M)−R Tₓ(M)}]. Maximizing separately in each state maximizes this expectation. For any policy the expected score equals E[Tπ] × (rateπ − R). Positive finite costs make F strictly decreasing, and its unique zero is the optimal rate R*. Dinkelbach iteration selects the best widths at R, then replaces R with their total expected reward divided by total expected time. For finite states and widths, starting at zero increases the rate at every nonzero residual and terminates at the optimum in exact arithmetic.

Adding proposal m moves width m to m+1. The adjacent score strictly improves exactly when

    S_m > R* ΔT(m)
    ΔT(m) = [0.421134336 ΔU(m) + Δdraft_GB(m)] / 636 + Δdraft_seconds(m).

The right side is in tokens. Charge incremental draft work once. Compare the **whole prefix** against stopping now. Stop at width m if every feasible extension through k≥m has Σⱼ₌ₘᵏ [Sⱼ−R*ΔT(j)] ≤ 0. Scanning all feasible widths and taking the earliest maximum implements this in at most 31 increments. The first failed inequality suffices only with a single crossing, for example if Sⱼ/ΔT(j) never increases. At R=1, q=(.5,.8) and times (1,1.6,1.7), scores are 0, −.1, +.2. Stopping at the first loss misses width 3. Forecasts are assumed available before paying for proposals. If confidence is revealed only after drafting, deciding to continue requires the expected value of that information and any sunk cost.

**Live** uses committed tokens divided by elapsed modeled seconds through the preceding round, initialized to zero, and scans the current q vector. It never sees later states or random outcomes. This running estimate differs from knowing R*. Even a perfect R* cannot make the exogenous-state proof apply to an arbitrary token stream. A wide decision can skip the start of the next template. Equal current q and suffix length can then require different decisions depending on what comes next.

**DP** gives an exact finite-session benchmark for a stated information set. It minimizes expected total time to emit N tokens. Let J(i) be that time before observing the next confidence at position i, with J(N)=0. Conditioned on the current vector, minimize

    T(M) + J(i+1) + Σⱼ₌₁ᴹ⁻¹ Sⱼ [J(i+j+1) − J(i+j)].

This follows by telescoping the future cost over each possible committed prefix, then averaging the minimum over the current confidence draw. Every transition advances at least one position, so backward induction is exact. If each extra token saves 1/R* seconds the adjacent comparison above follows. For prose the state is remaining length and the controller sees only the current confidence bin, averaging over future draws. For b–d it also knows the public repeating template schedule. It uses a precomputed width by position, with no access to match outcomes. This extra schedule information makes it a benchmark for predictable spans. A general online optimum from q and L alone is underdetermined without transition assumptions.

## Workloads and matched replay

Each mix emits exactly 50,000 tokens per seed. Six runs use seeds 422–427 for confidence and seed+10,000 for independent uniforms indexed by absolute output position. Each policy sees the same underlying tape, even after round boundaries diverge. At each visited position the true q determines the match against that position's uniform. A mismatch emits one correction and ends the round. All matches emit one additional target token at the leaf. Width is clipped at session end. This is a coupled simulation of acceptance events, without token identities or target logits.

| Mix | Token schedule | Conditional survival |
| --- | --- | --- |
| a, unfamiliar prose | No suffix. Fresh Beta(15,5) at each possible start, rounded to .05 for a finite state space | One draw shared by the three conditional MTP probabilities. Mean .750001, analytical A(4)=2.76367, replay median 2.7643 |
| b, structured code | 20% template tokens in 4–16 token spans, 40 novel tokens after each | .94 on templates, .80 novel |
| c, file editing | 25,000 copied and 25,000 novel tokens. Copy spans 8–32, then 20 novel tokens | .96 copied, .78 novel |
| d, tool calls | 10 schema tokens followed by 40 reasoning tokens, repeating | .98 schema, .75 novel |

For b and c, cycle through each allowed length and pair it with its complement about the midpoint. Shares are by **output token**, never by round. These are synthetic scenarios. The first three proposals are MTP for every policy, assumed as predictable as the template while inside its remaining length L. If L<3 the rest of the MTP vector uses the novel rate. A round starting outside a template keeps the novel MTP rate even if it crosses into a template. Beyond three, only a matching suffix is available, through proposal min(L,31). After a mismatch another lookup can recover the remaining span. This is optimistic about lookup, alignment and MTP confidence on copies. It supplies no invented fourth prose proposal.

A lossless implementation must emit the full target argmax or draw once from the full target law at each visited prefix, continuing on a match. By conditioning on each committed prefix, this preserves the target law if verification, positions, masks, rollback and sampling are exact. The confidence score only selects work. The simulation does not establish engine parity.

## Results in simulated tokens/s

Z and S denote Zipf and sticky routing. The number is the shared-byte factor. M4/8/16/28 charge the literal full width every round, including unused slots. Their rewards equal those of the corresponding trimmed cap. Full-width padding is a cost stress test. Mean M is the live controller's average verified positions per round. Replay columns show medians over six seeds. DP expected is N/J(0), so random replay medians can exceed it.

| Mix | M4 | M8 | M16 | M28 | Live | Mean M | DP replay | DP expected |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a Z0.75 | 41.65 | 33.85 | 25.95 | 20.32 | 41.70 | 3.95 | 41.70 | 41.69 |
| a Z1.00 | 35.39 | 29.60 | 23.38 | 18.70 | 35.42 | 3.95 | 35.42 | 35.41 |
| a S0.75 | 41.65 | 32.76 | 23.54 | 17.25 | 41.73 | 3.89 | 41.73 | 41.71 |
| a S1.00 | 35.39 | 28.76 | 21.41 | 16.07 | 35.43 | 3.95 | 35.43 | 35.41 |
| b Z0.75 | 46.19 | 39.75 | 31.23 | 24.45 | 48.88 | 4.47 | 48.89 | 48.82 |
| b Z1.00 | 39.25 | 34.76 | 28.13 | 22.51 | 41.70 | 4.47 | 41.70 | 41.62 |
| b S0.75 | 46.19 | 38.47 | 28.33 | 20.76 | 48.61 | 4.47 | 48.63 | 48.54 |
| b S1.00 | 39.25 | 33.78 | 25.76 | 19.34 | 41.50 | 4.47 | 41.51 | 41.42 |
| c Z0.75 | 48.87 | 48.19 | 41.21 | 33.55 | 61.84 | 6.46 | 62.05 | 61.91 |
| c Z1.00 | 41.53 | 42.14 | 37.12 | 30.88 | 53.38 | 6.46 | 53.51 | 53.39 |
| c S0.75 | 48.87 | 46.64 | 37.38 | 28.48 | 59.95 | 6.46 | 60.06 | 59.92 |
| c S1.00 | 41.53 | 40.95 | 33.99 | 26.54 | 51.98 | 6.46 | 52.02 | 51.91 |
| d Z0.75 | 43.77 | 37.74 | 29.71 | 23.26 | 46.67 | 4.39 | 46.94 | 46.84 |
| d Z1.00 | 37.19 | 33.00 | 26.76 | 21.41 | 39.79 | 4.39 | 39.97 | 39.89 |
| d S0.75 | 43.77 | 36.52 | 26.95 | 19.74 | 46.47 | 4.39 | 46.69 | 46.59 |
| d S1.00 | 37.19 | 32.06 | 24.50 | 18.40 | 39.64 | 4.39 | 39.79 | 39.71 |

### Stronger fixed caps and calibration sensitivity

C4/8/16/28 pay for min(cap, available width). Forecast errors are additive probability points clipped to [0,1], applied only to the live controller. The range is the calibrated live minimum and maximum across seeds. It measures simulation variability conditional on these scenarios.

| Mix | C4 | C8 | C16 | C28 | −.10 | −.05 | Live | +.05 | +.10 | Live range |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| a Z0.75 | 41.65 | 41.65 | 41.65 | 41.65 | 41.54 | 41.72 | 41.70 | 41.68 | 41.66 | 41.66–41.78 |
| a Z1.00 | 35.39 | 35.39 | 35.39 | 35.39 | 35.24 | 35.40 | 35.42 | 35.41 | 35.40 | 35.38–35.48 |
| a S0.75 | 41.65 | 41.65 | 41.65 | 41.65 | 41.29 | 41.63 | 41.73 | 41.71 | 41.68 | 41.65–41.85 |
| a S1.00 | 35.39 | 35.39 | 35.39 | 35.39 | 35.27 | 35.41 | 35.43 | 35.41 | 35.40 | 35.39–35.49 |
| b Z0.75 | 46.19 | 48.10 | 48.88 | 48.88 | 48.59 | 48.88 | 48.88 | 48.88 | 48.88 | 48.68–49.09 |
| b Z1.00 | 39.25 | 40.98 | 41.69 | 41.70 | 41.52 | 41.70 | 41.70 | 41.70 | 41.70 | 41.52–41.87 |
| b S0.75 | 46.19 | 47.96 | 48.61 | 48.61 | 48.26 | 48.60 | 48.61 | 48.61 | 48.61 | 48.41–48.82 |
| b S1.00 | 39.25 | 40.88 | 41.50 | 41.50 | 41.26 | 41.50 | 41.50 | 41.50 | 41.50 | 41.33–41.67 |
| c Z0.75 | 48.87 | 56.08 | 60.34 | 61.72 | 58.92 | 60.98 | 61.84 | 61.84 | 61.84 | 61.36–62.16 |
| c Z1.00 | 41.53 | 48.04 | 51.96 | 53.27 | 51.10 | 52.78 | 53.38 | 53.38 | 53.38 | 52.98–53.67 |
| c S0.75 | 48.87 | 55.55 | 59.04 | 59.87 | 57.02 | 59.03 | 59.95 | 59.95 | 59.95 | 59.49–60.24 |
| c S1.00 | 41.53 | 47.66 | 50.99 | 51.89 | 49.54 | 51.23 | 51.98 | 51.98 | 51.98 | 51.58–52.24 |
| d Z0.75 | 43.77 | 45.74 | 46.67 | 46.67 | 46.67 | 46.67 | 46.67 | 46.67 | 46.67 | 46.43–46.76 |
| d Z1.00 | 37.19 | 38.95 | 39.79 | 39.79 | 39.79 | 39.79 | 39.79 | 39.79 | 39.79 | 39.58–39.86 |
| d S0.75 | 43.77 | 45.62 | 46.47 | 46.47 | 46.47 | 46.47 | 46.47 | 46.47 | 46.47 | 46.23–46.56 |
| d S1.00 | 37.19 | 38.87 | 39.64 | 39.64 | 39.64 | 39.64 | 39.64 | 39.64 | 39.64 | 39.43–39.72 |

On editing at 0.75×, a −.10 bias cost 2.92–2.93 tokens/s relative to calibrated live selection. Overconfidence had little effect because suffix availability already capped the width. This asymmetry may disappear with a paid drafter. For any per-position error bounded by ε, telescoping a product of probabilities bounds |ΔSⱼ| by min(1,jε), hence |ΔA(M)| ≤ ε M(M−1)/2. A bound on throughput loss would also need to account for the changed policy. Small differences between caps and live selection do not establish a hardware win.

## Auxiliary drafter on unfamiliar prose

The baseline is the exact stationary MTP-only optimum under the rounded Beta law. Let X be its per-round confidence and p the auxiliary conditional match probability. Latency d charges every drafted token, including rejected proposals. No overlap or extra contention is assumed.

* **Append** preserves MTP-3 and charges d(M−4) beyond width four. For M≥5 expected commits are E[1+X+X²+X³]+E[X³] Σⱼ₌₁ᴹ⁻⁴ pʲ. “Append p” is the crossing for the best fixed extended width, M=5 at every listed break-even. An optional adaptive extension can help earlier by choosing only promising rounds. “At .75” and “At 1” give rates for that adaptive choice over all 32 widths via Dinkelbach.
* **Replace** removes MTP draft bytes and charges d(M−1) for a standalone drafter with A(M)=Σⱼ₌₀ᴹ⁻¹ pʲ. “Replace p” breaks even at M=6. “100 p / M” gives the threshold and width for 100 with replacement. A strict win needs p above the unrounded crossing. The script bisects each threshold for 50 iterations.

| Cost | ms | Base | Append p | At .75 | At 1 | Replace p | 100 p / M |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Z0.75 | 0.0 | 41.69 | 0.3939 | 45.87 | 108.50 | 0.7104 | 0.9362 / 22 |
| Z0.75 | 0.5 | 41.69 | 0.4411 | 45.15 | 99.70 | 0.7257 | 0.9459 / 23 |
| Z0.75 | 1.0 | 41.69 | 0.4882 | 44.54 | 92.64 | 0.7404 | 0.9544 / 24 |
| Z0.75 | 1.5 | 41.69 | 0.5354 | 44.02 | 86.74 | 0.7545 | 0.9619 / 25 |
| Z1.00 | 0.0 | 35.41 | 0.3321 | 39.81 | 99.22 | 0.7046 | 0.9457 / 28 |
| Z1.00 | 0.5 | 35.41 | 0.3721 | 39.17 | 91.83 | 0.7179 | 0.9539 / 28 |
| Z1.00 | 1.0 | 35.41 | 0.4122 | 38.61 | 85.47 | 0.7307 | 0.9611 / 30 |
| Z1.00 | 1.5 | 35.41 | 0.4522 | 38.13 | 80.00 | 0.7430 | 0.9674 / 32 |
| S0.75 | 0.0 | 41.71 | 0.4440 | 45.01 | 92.55 | 0.7177 | 0.9518 / 21 |
| S0.75 | 0.5 | 41.71 | 0.4912 | 44.44 | 86.66 | 0.7327 | 0.9599 / 23 |
| S0.75 | 1.0 | 41.71 | 0.5383 | 43.96 | 81.49 | 0.7471 | 0.9670 / 25 |
| S0.75 | 1.5 | 41.71 | 0.5855 | 43.55 | 76.91 | 0.7609 | 0.9731 / 28 |
| S1.00 | 0.0 | 35.41 | 0.3734 | 39.01 | 85.34 | 0.7108 | 0.9598 / 28 |
| S1.00 | 0.5 | 35.41 | 0.4135 | 38.49 | 79.93 | 0.7239 | 0.9664 / 30 |
| S1.00 | 1.0 | 35.41 | 0.4536 | 38.04 | 75.52 | 0.7365 | 0.9721 / 32 |
| S1.00 | 1.5 | 35.41 | 0.4936 | 37.65 | 71.58 | 0.7486 | 0.9772 / 32 |

For a strictly positive gain of **any size** with optional extension, compare the best extended score in each confidence bin against that bin's best M≤4 score at the baseline rate R₀. Across the paid cases, the first crossing is in the X=1 bin at M=5, so p must exceed R₀[T(5)−T(4)+d]. Checking all extensions and bins on either side of each crossing (±.000001) gave thresholds .1629–.2545. That bin has probability only .0000847 under the rounded law. The fixed-width crossing and the rates at .75 are more useful for judging material gains.

At 0.5–1.5 ms/token **no appended drafter reaches 100** under these assumptions. Monotonicity in p and cost makes p=1 at the lowest latency the most favorable case. The best adaptive extension reaches 99.70. With perfect extensions, the Z0.75 break-even latency for 100 is about 0.482 ms/token (bisect `extension_rate` from 0 to .0005 seconds). Using the unrounded Beta law instead, 4,096 intervals with exact binomial-tail masses bound the 0.5 ms result between 99.5929 and 99.6725. Replacing each interval by its lower or upper endpoint bounds every width's reward pointwise and thus the optimized rate. Replacement requires about 94.59%–97.72% conditional acceptance across the paid scenarios. No evidence here establishes that a small model can achieve that.

## Costs, checks and limits

The read-only LA-OPT1 reference supplied the chain and cost assumptions (`model_tree_width.py`, lines 12–18, 44–82 and 100–116, and its report's acceptance and byte accounting). With decimal GB and seconds,

    T(M) = .005 + [29.85 f + 2 + .421134336 U(M) + 1.38940244608 min(M−1,3)/3] / 636.

The expert coefficient covers 36 sparse layers. Zipf inclusion probabilities are min(1,c i⁻ˢ) over 512 experts, summing to ten, with exponent fitted to U(4)=31.47 and U(M)=Σ[1−(1−pᵢ)ᴹ]. Sticky uses U(M)=512−502[(512−31.47)/502]^((M−1)/3). At M=28 they predict 136.72 and 173.27 distinct experts per layer. All 128 times matched the baseline within 1.2×10⁻¹⁶ seconds. At constant .95 and f=.75 the chain peaks reproduce 112.03 at M=28 and 96.85 at M=21. With 2.88 commits, M=4 gives 43.39 at .75× including KV and overhead. The 49.46 case omits both. Real shared scans, routing locality, extra KV, compute, communication and draft cost could change the ranking.

Run locally in this directory with Python 3 and the standard library. The study ran on Python 3.15.2.

```sh
taskset -c 14 python3 -B -m unittest -v
taskset -c 14 python3 -B sim_adaptive.py
```

Nine study tests and nine reference tests passed. Study checks cover constant and two-state joint width enumeration, residuals, a later profitable prefix, exhaustive small-horizon transitions, Beta bins, calibration clipping and outcomes, auxiliary crossings, renewal accounting and token conservation. Eight in-memory perturbations each triggered a failure. The simulation tables reproduced on a second run. This analysis used the supplied local reference, derivations and CPU runs only. No weights or compute nodes were accessed.

The integrity scan flagged six intentional test tolerances covering the grid optimum, zero residual, Bellman value, renewal identity, rounded Beta mean and two-token boundary. The performance scan flagged five print statements for offline output. The cleanup scan flagged the requested report and test file. No checks were weakened.

**Next measurement.** Collect per-position conditional survival, suffix availability, realized expert unions and charged proposal times on representative traces. Compare against trimmed caps first. Cold, warm and queued TTFT, concurrent decode, slowest stream, p99 inter-token latency, cold prefill, greedy equality and sampled parity remain unmeasured. There is no measured GPU rate here from which to estimate the gap to these ceilings.
