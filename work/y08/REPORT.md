# y08 — DSpine2 greedy-default decision certificate

## Outcome

The compact 92-byte winner exchange loses the exact early-stop comparison because
`denom` is a *specific sequential double sum of* `std::exp` over every valid candidate in
merged order (`dspine2.cpp:323-380`). This lane delivers a rigorous, implementable
**decision certificate** that decides `cum_prob * step_prob < min_cum_prob` bit-identically
to reference-v8 **without** the per-depth `bs * k_cand` FP32 score allreduce.

Built from the actual source: 14 reference-v8 functions are extracted verbatim
(`tools/extract_v8.py`, sha256/16 manifest in `gen/v8_extracted.manifest`) and compiled
unmodified against a CPU shim. The certificate side is `src/y08_cert.hpp`.

Measured over 48 blocks (S ∈ {1,8,16} × K ∈ {3,8} × 8 score patterns), 66 tail depths,
457 certificate decisions:

| | baseline (verbatim v8) | certificate | ratio |
|---|---|---|---|
| bulk FP32 allreduce rounds | 86 | **0** | — |
| bulk score bytes | 2,101,248 B | **0 B** | — |
| inline exchange bytes | 8,208 B | 13,288 B | 1.62× **more** |
| **total wire bytes** | 2,109,456 B | **13,288 B** | **158.7×** |
| messages / waits | 200 / 180 | 160 / 160 | 1.25× / 1.12× |
| device→host syncs | 66 | 66 | 1.00× |
| host `std::exp` per rank | 877,568 | 514,510 | **1.71×** |
| readback (dense model) | 2,101,248 B | 2,101,248 B | 1.00× |
| readback (zero-copy path) | 2,101,248 B | **0 B** | — |

Correctness: **0 decision mismatches, 0 unsound intervals, 0 rank disagreements**;
191/191 checks pass; output is byte-identical across runs.

**The honest ceiling.** The score allreduce is only **16.67%** of the per-depth FP32 RDMA
payload (`kDspine2Pass1TopK`=1024 vs `kHidden`=5120 columns), so deleting it entirely
cannot give more than ~1.2× on an RDMA-bound depth. The certificate removes a
**serialization point** in front of the host decision, not most of the bytes. No timing was
measured — this lane has no hardware, and every counter below is an analytic byte/round
count derived from the v8 source, never a speed claim.

## Reproduce

```
cd work/y08
python3 tools/extract_v8.py gen                    # verbatim v8 functions + manifest
g++ -O2 -std=c++20 -Wall -Wextra -fno-fast-math -ffp-contract=off -o y08_bin src/y08_main.cpp
ulimit -v 786432 && ulimit -f 16384 && taskset -c 15 ./y08_bin RESULTS.txt
```

`run.sh` wraps the same steps. 0.50 s wall, 24 MiB peak RSS, one core.

## Artifacts (relative to `work/y08`)

| file | sha256 |
|---|---|
| `RESULTS.txt` | 347c6b01b5936290e8f9464254d0b8634b75326c3eb621d06f33a10eeace7de3 |
| `src/y08_cert.hpp` | 38663ce741e08dcad79d269cbaa35b51671613fec3be548b5cf09e72523560bf |
| `src/y08_block.inc` | b65ed95a8e192bd1a9022e835d2794a6a1eb702d6fb439ce778654b8e16f90bc |
| `src/y08_ce.inc` | 992576af3ede1207bbf1f96a24b1fa3eae792d0b1c5c4f4353de8cfbd0ebd6cb |
| `src/y08_main.cpp` | 7f40153bbbae2ea7310672fc8264c8e4c0717b3db01f9922306b99ee3fce6f30 |
| `src/y08_shim.hpp` | c8ca68cb127077df01d580c389a2a7e0e02ad2f5c30b7cd8df9ac1afeb4514d0 |
| `gen/v8_extracted.inc` | aa983baa2a9e71b4aace82ece56b219736d3d12bfd8dd7e97f8e9fd08700d02f |
| `gen/v8_extracted.manifest` | 5d74037132fd3d8daf1ac66788f39e903c7d0638eda58d9bad287dbd1aee6b76 |
| `patch/0001-dspine2-cert-seam.patch` | fe18df478637660c867d91f0afea7fd91a2b778faaf0422a3094fb37d007193c |
| `y08_bin` | 5c0882b71665bce892f864202894e6c7760fda07c72821bfe802235d6b17eacc |

## The certificate: a four-tier ladder

Known-exact information is never re-derived. Depth 0 uses the replicated Pass-1 rows, so
`cum_prob` after depth 0 is **exact**; `best_v`, the winning token and `e_max = exp(0) = 1`
are exact at every depth; the tie rule (`score desc, id asc`) and the non-finite filter are
reproduced, not approximated.

| Tier | Wire | What it decides |
|---|---|---|
| 0 | 92 B allgather, the **existing** compact winner payload byte for byte | exact token, exact `best_v`, rigorous *lower* bound on `denom` from the three per-rank best terms → can certify **Deactivate** only |
| 1 | 72 B allgather of per-rank float32 partial sums taken at the **exact global** `best_v` | outward-rounded box on `denom` → `step_prob` → `cum_prob` |
| 2 | 92 B allgather of raw doubles for the ambiguous set (≤ 11 sequences) | removes the float32 transport width |
| 3 | per-depth row journal | exact repair, or **fail closed** with `E_PROTOCOL` when there is no journal |

Every interval is rigorous under IEEE-754 arithmetic with explicit outward rounding
(`dn`/`up`, `(1±u)^k` factors). **Nothing is assumed about `std::exp`** — not correct
rounding, not monotonicity, not any accuracy bound. Every `std::exp` value is evaluated by
the rank that owns the candidate, with the identical expression the baseline uses, so only
determinism of the same call on the same machine is relied on.

## Structural result: why two rounds, not one

Any **one**-round certificate whose receiver must bound `std::exp` at arguments it does not
hold needs a property of `std::exp` beyond determinism — monotonicity at minimum. The
two-round design needs only determinism plus IEEE arithmetic, which is why tier 1 is a
second round. This is a structural argument, not an empirical one.

## Counterexamples

Random probing cannot find knife edges (the window is ~1e-7 wide for a float32 score grid,
~1e-16 for a 1-ULP perturbation), so the suite does both: 1800 random row probes **and** a
constructed knife edge per variant (a vernier cascade that places the baseline exactly on
the threshold, then finds where each variant's own decision flips).

| variant | random flips | knife edge | why it is wrong |
|---|---|---|---|
| CE-A winner-payload-only | 243/1800 | flip | tier 0 gives only a *lower* bound, so "stay unless proven to stop" is wrong on flat rows |
| CE-B local-best shift | 874/1800 | flip | partial sums at each rank's **own** best overestimate `denom` by `exp(best_v - local_best)` |
| CE-C assume-sorted tail | 534/1800 | flip | the Pass-1 merge is unordered (`dspine2_merge_topk(..., false)`) |
| CE-D device-style exp | 0/1800 | flip | a GPU libm is not the host libm that defines the value |
| CE-D′ 1-ULP perturbation | 0/1800 | flip | one term off by 1 ULP moves the prob across θ: `base=0.30000001192092896` (== θ) vs `naive=0.30000001192092884` |
| CE-F interval midpoint | 0/1800 | flip | carrying the midpoint of the enclosure as a point loses the boundary |
| CE-G no non-finite filter | 0/1800 | flip | the baseline skips non-finite scores |
| CE-H float32 accumulation | 0/1800 | flip | float32 accumulation loses real precision |
| CE-K per-rank exp divergence | 0/1800 | **flip at 1 ULP** | the certificate sums three per-rank partial sums; the baseline is immune (rank 0 alone defines `denom`) |

Two library facts, measured not assumed:

* **CE-E**: `std::exp` is **not** correctly rounded — 155/200000 mismatches against a
  long-double reference, first at `x = -633.68071295450363`.
* **CE-J**: 0 monotonicity violations in 4,000,001 samples over [-745, 0]. **Evidence, not
  proof** — and the certificate does not rely on it.

## Forced ambiguity, repair cost, and the tier ladder

A vernier row puts the baseline `cum` after depth 1 exactly where asked:

| landing | `cum1` vs θ | tiers 0/1/2/3 | amb groups | repair | journal |
|---|---|---|---|---|---|
| 1e-11 relative | +9.99996e-12 | 1/0/**1**/0 | 1 | 0 B, 0 rounds | 8,192 B |
| on the threshold | 0 (bit-exact) | 1/0/0/**1** | 1 | 4,096 B, 1 round | 8,192 B |

Both reproduce the baseline decision. With the journal removed, the ambiguous depth
**fails closed** (`E_PROTOCOL`), never guesses. Tier 2 resolves a 1e-11 knife edge without a
repair; only a bit-exact landing reaches tier 3.

## Per-shape counts (K3/K8 × S1/S8/S16)

| shape | tier-0 decisions | tier-1 decisions | ambiguous groups |
|---|---|---|---|
| S=1 K=3 | 4 | 4 | 0 |
| S=1 K=8 | 5 | 12 | 0 |
| S=8 K=3 | 25 | 24 | 0 |
| S=8 K=8 | 24 | 72 | 0 |
| S=16 K=3 | 50 | 51 | 0 |
| S=16 K=8 | 47 | 139 | 0 |
| **total** | **155 (33.9%)** | **302 (66.1%)** | **0** |

66 tier-0 rounds and 46 tier-1 rounds over 66 tail depths. Three of the eight patterns
(flat, ties, extremes) stop at depth 0 and exercise no certificate tier at all — they are
in the matrix for parity, not for coverage.

## Negative findings and dissent

* **Readback is not reduced on the dense model (1.00×).** The certificate needs each rank's
  own scores on the host, because the denominator is *defined* by host `std::exp` and
  cannot move to the device. On the zero-copy path (`collectives.cpp:504-533`) it is free:
  `slot.tx` is already host-visible after `sync_producer`, so readback drops to **0 B**
  while the baseline still pays `bs*k_cand*4` B of host `memcpy` out of `slot.result`.
* **Inline traffic goes up** (8,208 → 13,288 B, 1.62× more) because the certificate needs
  a second round. Message count still falls (200 → 160).
* **The ambiguous/repair paths never fire on the 48-block matrix** (0 ambiguous groups).
  They are exercised only by the constructed knife edges. Coverage of tiers 2 and 3 on real
  traffic is unmeasured.
* **Pipelining tier 1 with the next depth's Pass-1 work was rejected**: the device payload
  per depth (`bs*5120*4` B tail `down_proj`) is ~5× the score payload, so over-computing a
  depth costs far more than the allreduce saved.
* **CE-K initially found no flip** — which exposed a defect in *my own* case construction:
  `dspine2_merge_topk` returns a row **blocked by rank**, and the knife-edge builder
  assigned scores in slot order, handing rank 0 the entire denominator (rank 1's terms
  summed to 3.2e-50). With the pattern permuted, CE-K flips at 1 ULP. The 48-block matrix
  was never affected (it shuffles scores), but the knife-edge rows were not production-shaped
  until this was fixed.
* **Defects found and fixed in the certificate itself**, each caught by the differential:
  `std::nextafter(float, double)` silently resolving to the double overload (the float32
  transport box was far too narrow at the top); a missing `(1±u)^2` factor for the two FP
  additions in `denom_box`; and `decide` advancing the `cum` box when `min_cum_prob <= 0`
  and skipping it on the depth it drops a sequence — the baseline does neither.

## Limitations

* All counters are **modelled** from source constants and code paths. No timing, no
  hardware, no HIP.
* The **exp-parity precondition** is checked as a value (`exp_parity_digest`,
  `0x911b7ccf8dd59643` on this host), not exercised for failure — a single process has one
  libm. CE-K is the substitute evidence, and it is a counterexample, not a proof.
* `double(0.30f)` is the real threshold (`dspine2.cpp:1803` passes a **float**), so θ(S=1)
  is `0.30000001192092896`, not `0.30`. The harness mirrors the real call site.
* Tiers 2 and 3 are reached only on constructed knife edges; their real-world rate is unknown.
* The journal repair's worst case is **not** bounded by the baseline: repairs at several
  depths cost `Σ j` rows per sequence, so a pathological stream could reach ~K/2× the
  baseline's score traffic. See the recommended fallback below.

## Falsifiable conditions for ≥3×

The certificate is worth ≥3× on the DSpine2 tail critical path only if **all** hold:

1. **The score reduction's round-trip is ≥ 2/3 of the per-depth tail latency** (producer
   sync + RDMA allreduce + host memcpy + the host argmax/exp scan). Structurally the score
   payload is 1/6 of the per-depth FP32 payload, so this requires the `down_proj` reduction
   to overlap with compute while the score reduction cannot. *Falsify by* instrumenting the
   tail loop per phase on the cluster. If the share is < 1/3, the certificate gives < 1.5×.
2. **The ambiguous-group rate stays near zero** (0/457 here). *Falsify by* counting tier-2/3
   events on real traffic. If `|A| * j > bs` for a depth, the fallback costs more than the
   baseline would have.
3. **`std::exp` is bit-identical on all three ranks.** *Falsify by* exchanging
   `exp_parity_digest()` at startup. CE-K shows 1 ULP is enough to flip a decision.
4. **The host is not already the bottleneck in a way the certificate worsens**: 1.62× more
   inline bytes, and the same 66 device→host syncs.

Falsifiers for *correctness*: any decision mismatch, any box that fails to contain the
baseline `cum`, any rank disagreement. All three are 0 across 48 blocks.

## First failure, and the cost of failure

* **First failure: exp parity.** Silent, and it changes a stop/continue decision — a
  different token sequence with no error. Mitigation: the digest exchange at startup, with
  the certificate disabled on mismatch (the baseline then runs).
* **Second: a malformed payload** → `E_PROTOCOL`, loud. Checked: out-of-range slot,
  wrong-owner record, disagreeing active flag, status consensus.
* **Third: no journal** → `E_PROTOCOL`, loud, never a guess.

Cost of failure: disabling the certificate costs **exactly the baseline** — zero semantic
change. A per-depth fallback costs the baseline's price for that depth plus ≤172 B of
inline traffic.

[Local workflow details omitted.]

Applies to any early-stop or speculative loop where (a) the candidate set is sharded by a
deterministic owner function with **replicated ids**, (b) the threshold quantity is a
product of per-step probabilities, and (c) each step's probability is a host-defined
sequential double sum over the merged candidate order. It does **not** apply when the
denominator is defined on the device, when ids are not replicated (per-rank partial sums
cannot be combined), or when the threshold is not monotone in the denominator. Sampled mode
and the drafting draws are untouched by construction: the certificate is guarded on
`greedy && min_cum_prob > 0.0`, exactly when the baseline requests `out_prob`.

## Smallest next implementation

1. Exchange `exp_parity_digest()` across the three ranks at engine start; disable the
   certificate on mismatch.
2. Implement `dspine2_greedy_cert_step` for tiers 0–2 with `cert_done = false` as tier 3 —
   **no journal**, no extra RAM, worst case = the baseline's own cost for that depth. Contract
   in `patch/ADAPTER.md`; reference implementation is `run_cert()` in `src/y08_block.inc`.
3. Add a per-block governor driven by the previous block's ambiguous rate.
4. Measure condition (1). If the score reduction is < 1/3 of the tail latency, stop.

## Patch status

`patch/0001-dspine2-cert-seam.patch` is a **seam**, not a change: it adds the vendored
certificate header (namespace lines and a provenance banner are the only differences from
the tested `src/y08_cert.hpp`), the `dspine2_inline_allgather` helper (the same text is
compiled and tested in the harness — 92 B round trip on all three ranks, inline-cap
rejection, status propagation, fail-fast on a down fabric), `F32HostReduction::host_visible()`,
and a comment marking the insertion point. It **does not** define `dspine2_greedy_cert_step`.

It applies cleanly to the read-only reference-v8 tree (`patch -p1 --dry-run`, verified). It
is **not buildable and not deployable** as shipped, and nothing here has been built against
HIP. Shipping ~70 lines of unbuilt hot-loop glue would hand the mandatory pre-deploy review
gate something it cannot trust.
