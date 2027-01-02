# Can wider verification reach 100 solo tokens/s?

**Conditionally yes. The four-token trace cannot establish that it will.** These are analytical and Monte Carlo ceilings for Mistral 5 Flash 422B under assumed costs, with no GPU timing or measured draft acceptance. At 636 GB/s the answer changes with both routing locality and the chance of surviving the first three proposals. With the supplied 2.88-commit scenario and even 95% extension acceptance, the Zipf and sticky models peak at **69.04 and 60.51 tokens/s**.

## Where wider verification pays

The reference case assumes 0.75× shared bytes, 2 GB of KV reads per round, 5 ms of overhead and the draft budget below. Each cell shows **optimal M / committed tokens per second** across every integer width 1–32, counting the root. Trees allow at most four children. For the two central fits below, extending the search to 128 leaves all six constant-rate optima unchanged.

| Conditional p throughout | Zipf chain | Zipf optimal tree | Sticky optimal tree |
|---:|---:|---:|---:|
| 0.50 | 3 / 28.56 | 8 / 30.61 | 4 / 30.14 |
| 0.65 | 5 / 35.84 | 8 / 37.33 | 6 / 36.46 |
| 0.75 | 7 / 44.39 | 8 / 44.74 | 6 / 43.55 |
| 0.85 | 11 / 60.55 | 11 / 60.55 | 9 / 57.74 |
| 0.90 | 15 / 76.58 | 15 / 76.58 | 12 / 70.78 |
| 0.95 | 28 / 112.03 | 28 / 112.03 | 21 / 96.85 |

At p=0.75 the eight-node Zipf tree has a six-edge main path and one root alternative. At p≥0.85 the winning trees in both central fits are chains. At each width, another node helps only if its reach probability exceeds the current tokens/s times the extra seconds it costs. The script checks every width because a later drop in incremental bytes can change the answer.

## Frontier at 636 GB/s

For the same KV and overhead, each entry gives **M at the lowest constant p reaching 100 / that p**. Bisection uses 48 iterations. At equality a width qualifies when its shared-byte factor satisfies
`f ≤ [BW × (E[τ]/100 − overhead_seconds) − routed_GB − draft_GB − KV_GB] / 29.85`.
The best factor allowance is the maximum over widths. This also defines the frontier between sampled factors.

| Routing | Raw 1.00× | 0.75× | 0.65× |
|---|---:|---:|---:|
| Zipf | 29 / .947114 | 23 / .938270 | 21 / .933565 |
| Sticky | 29 / .960865 | 22 / .953625 | 20 / .949561 |
| Restricted uniform pool | 32 / .900986 | 32 / .881320 | 32 / .871004 |
| Uniform over 512 | 32 / .972941 | 32 / .968774 | 30 / .966983 |

At constant p=.95 Zipf first reaches 100 at M=14 in the reference case. Sticky requires f≤.659868. At .65× it peaks at 100.36 at M=20, leaving only 0.46 ms for omitted costs. Charging another 0.5 GB per node beyond four drops the reference Zipf peak to 99.29 and sticky to 88.59. With zero drafting bytes they reach 113.88 and 98.43. None of these packing ratios or bandwidths has been demonstrated here.

**Two regimes.** Solving `1+a+a²+a³=2.88` gives a=.783876165 under equal conditional MTP rates. This is one possible rate profile. At extension p=.95, Zipf peaks at M=27 and sticky at M=18. To reach 100 with M≤32, Zipf needs extension p≥.989264 at M=32. Sticky peaks at 94.63 even for perfect extensions. The restricted pool crosses at .929831 at M=32. A stress test through M=128 lowers the Zipf and sticky thresholds to .980412 and .987622, both at the search boundary. Treat boundary optima as unresolved beyond the range.

## What the trace constrains

Each token selects ten different experts per sparse layer. The 1,133 layer-expert reads give U(4)=31.4722, rounded to 31.47 for calibration. The range 25–37 is a layer sensitivity, not a confidence interval.

| Model | U(4) | U(8) | U(16) | U(32) | U(32) fitting 25 / 37 |
|---|---:|---:|---:|---:|---:|
| Uniform over 512 | 38.84 | 74.74 | 138.57 | 239.64 | impossible |
| Restricted pool | 31.47 | 47.27 | 59.20 | 62.96 | 32.41 / 157.92 |
| Zipf | 31.47 | 54.57 | 92.10 | 149.56 | 97.26 / 201.45 |
| Sticky | 31.47 | 58.68 | 108.55 | 192.45 | 145.09 / 228.47 |

* Uniform independent sets give `U=N[1−(1−10/N)^M]`. N=512 has no free parameter. The fitted variant selects an active pool once per layer-round, mixing N=63 and 64 with probability .217671 on 64. Its early saturation is optimistic and unverified. Its optimum keeps moving to the largest width tested.
* Zipf uses per-token inclusion probabilities `q_i=min(1,c i^(−s))` with sum 10 and s=.933032. Independent tokens give `U=Σ[1−(1−q_i)^M]`. A random offset on a unit-spaced grid draws exactly ten distinct experts with these marginals.
* Sticky routing keeps each previous expert with probability r=.273881 and fills vacancies uniformly from the previous set's complement. An unseen expert enters with probability `h=10(1−r)/502`, giving `U=512−502(1−h)^(M−1)`. On a tree each node can use its parent's set with independent transition randomness. Conditional on no earlier hit, the same h applies.

## Acceptance and byte accounting

Draw once from the full target distribution at each visited prefix, or take the target argmax for greedy decoding. Follow a matching child if present, otherwise emit that target token and stop. A leaf also emits one token. With exact ancestor masks, positions, KV rollback and target logits, this preserves the target law by conditioning on the committed prefix. The simulation models matches, without implementing an engine or checking its numerical parity.

For a chain, `E[τ]=Σ a^min(i,3) b^max(i−3,0)` for i=0…M−1. For a tree, p alone cannot determine alternate coverage. Assume distinct children have disjoint conditional masses `p(1−p)^j` for zero-based rank j, leaving the rest uncovered. The chain is the case of no alternate coverage. Each verified node contributes its path probability to the expectation. Since descendants cannot outweigh ancestors, taking the M largest products with parents first is prefix-closed and optimal for fixed M and equal costs. Increasing p increases cumulative mass for every leading set of siblings. Assigning larger subtrees by expected yield to higher ranks therefore makes the optimal yield monotone, allowing bisection. Known prefix-specific probabilities, branch costs or correlations can change the optimal shape.

Use decimal GB and `T=(29.85 f + 0.421134336 U + draft + KV)/BW + overhead`. The expert coefficient covers 36 sparse layers with native 11,698,176-byte experts. All 52 blocks share the fixed term. The supplied components sum to 29.548085248 GB. The requested 29.85 GB gives 34.061 GB at M=1 and 43.104 GB for the observed grouped pass, close to the 136.23 GB serial and 43.10 GB grouped traces. The separate 34.77 GB figure remains unexplained.

Assigning the 37.03 GB hybrid pass to f=.75 and zero KV leaves 1.389402 GB for drafting. This decomposition is assumed. Charge one third per proposal up to three, then assume free suffix/edit proposals unless otherwise stated. This reproduces 58.22 ms and 49.46 tokens/s at 2.88 commits before KV and overhead, or 43.39 with both. Width-only costs assume one read per distinct expert, a shared KV scan and balanced nodes. Compute, extra attention, packing, routing imbalance and synchronization beyond the fixed allowance could erase the margin. No weights were read or changed.

## Reproduce locally

Run in this directory with Python 3.10+ and the standard library.

```sh
python3 -B model_tree_width.py
python3 -B model_tree_width.py --full
python3 -B -m unittest -v
```

The CSV contains 116,640 optima across 10 curves, three factors, KV 0/1/2/4 GB, bandwidth 500/636/750 GB/s, overhead 2/5/10 ms, arities 1/2/4 and all 36 MTP/extension pairs. Equal-rate rows include the continuous frontier. All nine tests passed, including binary subtree enumeration and checks within five standard errors for 2,000 layer-rounds per curve (seed 512) and 20,000 rounds per acceptance case (seed 422). At p=.95 with analytical round times, simulated Zipf and sticky peaks at the chosen widths were 111.38 ± 0.51 and 96.50 ± 0.38 tokens/s (one standard error). This measures simulation noise only.

The offline scans flagged the two seeds, two numeric tolerances, the width limit and sampling ten experts. All six are intentional. The 23 print calls produce offline tables. The cleanup scan mistook the calibration function for a focused test and flagged the requested test file.

**Next evidence needed.** Collect U(8/16/24/32) and conditional prefix survival plus sibling coverage on representative code and non-code traces. Compare the same branches and costs. Verify greedy and sampled parity and measure solo, concurrent and tail decode, cold/warm/queued first-token latency and prefill before treating any ceiling as a deployment result. This study uses only the supplied inputs and local derivations.
