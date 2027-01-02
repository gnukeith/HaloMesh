# d144 REPORT: archived W2 dense-vs-sparse audit (development CPU)

## Scope, inputs, and pin

- Assignment: E neuron D3 lead comparison. Development CPU only, one writer, core 2,
  output strictly under `work/d144/`.
- Allowed inputs: `neurons/{src,runs,*.txt}`, plus `manifest.sha256` and `params.json`
  for model geometry, under
  `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/neurons`.
- Pin verified: `sha256(manifest.sha256) = d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`.
  Harness verified 57/57 assigned files (root `*.txt`, `src/**`, `runs/**`) against the
  manifest, zero mismatches. Non-assigned manifest entries (including `prior/`) were not read.
- Evidence level: L1 math and L2/L3 host audit of archived summaries. No hardware, network,
  services, checkpoint payloads, upstream execution, or writes outside `work/d144/`.
  Archived timings are reported as observations, never as reproduced hardware speed.

## Command and artifacts

Run from the isolated worktree root with resource limits and the assigned core lock:

```bash
ulimit -c 0 -f 16384
PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/work/d144/tmp \
  flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 taskset -c 2 \
  python3 work/d144/audit.py \
  --inputs /tmp/hm-delivery-study.CoKUaGGX/review/cycle/neurons --summary
```

Self-tests and planted-fault negative controls:

```bash
ulimit -c 0 -f 16384
PYTHONDONTWRITEBYTECODE=1 TMPDIR=$PWD/work/d144/tmp \
  flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 taskset -c 2 \
  python3 work/d144/test_audit.py
```

Artifacts (relative to `work/d144/`):

- `PLAN.md`
- `audit.py` (executable Python 3 stdlib harness)
- `test_audit.py` (31 tests)
- `REPORT.md`

Artifact checksums at report time:

```
76eda638b584e01a17d38ade14d34dd343ab1748ca33a008e214e5d1e2cce428  PLAN.md
5f99dd1cd2a21dd8f24f5735095b5f0f05b4679219638d054c0fe124a96fa269  audit.py
c446fb98e6a545d63bc83c16b8a0727b3145103e0bd5cba18f826edc97ed6407  test_audit.py
```

Last verification after the final edit: audit exits 0 with 0 errors (expected quality
warnings only); `test_audit.py` passes 31/31 in 0.07 s.

## Verdict: fastest strictly compatible dense vs sparse

Strict compatibility here means: same run/binary SHA, same operator and weight format,
same layout and arithmetic law on both arms, same token-pass schedule, same parity
definition, same clock scope, same route population and same charged recurring costs.
Only within-run pairs can be ranked; cross-run/cross-version ranking is rejected.

Strict-compatible fastest point per family (charged = dense / (sparse + build) for W2;
sparse already includes build for BF16):

| Family | Operator / format | Fastest strict nondegenerate point | Raw speedup | Charged speedup | Recurring build | Status |
|---|---|---|---|---:|---:|---:|---|
| `w2_v4` | routed MXFP4 W2 | M=1 U=10 s=0.95 | 12.298x (0.7506 / 0.0610 ms) | 10.068x (build 0.01355 ms) | 18.2% of gated+build | strict within run; run anomalies flagged |
| `w2_v3` | routed MXFP4 W2 | M=1 U=10 s=0.95 | 4.412x (0.1773 / 0.0402 ms) | 3.329x (build 0.01306 ms) | 24.5% | strict within run; dense/gated C-pass schedule |
| `w2_v2` | routed MXFP4 W2 | M=4 U=36 s=0.90 | 3.503x (0.8954 / 0.2556 ms) | 2.740x (build 0.07113 ms) | 21.8% | strict within run; no canonical oracle in summary |
| `w2_v1` | routed MXFP4 W2 | M=4 U=36 s=0.90 | 3.791x (2.0824 / 0.5493 ms) | 3.568x (build 0.03434 ms) | 5.9% | NOT strict: dense SwizzlePanel16 row-major vs gated neuron-major; no build_err; no s=1.0; no gbps |
| `bf16_v1` | BF16 trunk W2 | K=7552 T=1 s=0.85 rho=0.70 | 5.620x (3.30641 / 0.588377 ms) | 5.620x (build included in sparse) | not separated in summary | strict within v1 single-chain law; `bf12` excluded (different CSR layout) |
| `bf16_v2` | BF16 trunk W2 | K=7552 T=1 s=0.90 rho=0.50 | 3.022x (0.388205 / 0.128481 ms) | 3.022x (build 0.07482 ms included) | 58.2% of gated | strict within v2 Split-K law; oracle only 32/5632 rows |
| `w1_fused_v3` | W1 up + relu2 + masks | not dense vs sparse | n/a | n/a | fused includes mask; unfused=W1+builder | different operator; `SWEEP_END parity=FAIL` is speed_ok failure, not numerical parity |

- Fastest archived strictly compatible routed MXFP4 dense-vs-sparse pair: **v4, M=1 U=10,
  s=0.95, raw 12.298x, charged 10.068x**. This is a within-run result only; the v4 run has
  a mean/median outlier and nonmonotonic gated timings (below), so it needs paired
  re-measurement before any hardware claim. v4 M=4 s=0.95 is raw 7.802x / charged 7.114x.
[Local workflow details omitted.]
  on different weights/precision/shapes/laws. `fastest_strict_any_family` is reported by
  the harness only with that warning.
- Degenerate `s=1.0` (`active_neurons=0`, no weight reads) is excluded from strict winners:
  v2 M=4 raw 71.531x but charged 10.794x (build 84.9% of gated+build); v4 M=4 raw 93.895x
  but charged 44.930x; v3 M=4 raw 39.833x / charged 18.754x. These are launch/build floors,
  not weight-read sparsity speedups.

## Recurring and excluded costs

- W2 v1/v2/v3/v4 (`src/relu2_w2*`):
  - Reported `speedup = dense_ms / gated_ms`; dense_ms/gated_ms are medians of 10 AB/BA
    repeats with a 64 MiB cold flush before each timed launch
    (`relu2_w2_v2_bench.hip:9,474,607`; v3 `:830,939`; v4 `:919,1020`).
  - `build_ms` is a separate cold-flushed mean (`v2:565-601`; v3 `:911-933`; v4 `:994-1017`)
    and is excluded from raw speedup. Charged speedup adds it: `dense_us / (gated_us + build_us)`.
    It is a best-available approximation from separately printed mean/median statistics and
    double cold flushes, not a measured sequential path.
  - Excluded from both timings: flush kernel, synchronizations, parity checks, memsets,
    host-device copies, upload/allocation/process startup, host validation, cleanup and
    failure/replay/escalation paths. v1/v2 summaries omit peak/allocation budget and traffic
    bytes; v1 omits gbps and build_err; v2/v3/v4 summaries omit canonical oracle results
    from the sweep (v3/v4 have separate small-shape VERIFY lines in source, but the archived
    summary lines for v3/v4 also omit VERIFY_RESULT; inspect source only).
  - v3 `traffic_bytes`: C-weighted weight passes, no output bytes
    (`relu2_w2_v3_bench.hip:751,837-854`). v4 `traffic_bytes`: logical bytes + output bytes
    (`relu2_w2_v4_bench.hip:841-847,935-936`). These definitions are not interchangeable.
  - v1 dense is row-major SwizzlePanel16 (`relu2_bitmask_w2_gfx1151.hip:63,144-145`) while
    gated reads neuron-major (`:263,382-383`), so v1 speedup mixes layout/coalescing change
    with sparsity skipping.
  - v3 dense and gated both process one token per full pass (`v3_kernel_impl:236`, `C passes`),
    so C=2 entries re-read weights twice in both arms; v2 and v4 process C=2 in one weight
    pass (`v2_spec:26,821`; `v4_spec:46-47`, `v4_gfx1151:671-675`). v3 vs v2/v4 dense
    controls are not the same baseline.
- BF16 v1 (`bf16_relu2_w2_bench.hip:9,100-146`): source warm=4, reps=12, 64 MiB flush;
  summary omits reps/warmup/flush. Sparse and bf12 timing includes a cold
  `build_active_neurons_kernel` launch plus projection (`ms = elapsed(); ...; ms += elapsed()`),
  with host readback/validation between the two timers excluded; dense has projection only.
  Two cold flushes for sparse/bf12 (one before build, one before projection) vs one for
  dense. `bf12` uses a different CSR/decode layout (escape CSR, LUT) so is not the same
  compatibility class as dense/sparse.
- BF16 v2 (`bf16_relu2_w2_v2_bench.hip:270-282,502-599`): every stage is cold-flushed;
  dense_ms median(proj+reduce), gated_ms median(build+proj+reduce); build is included in
  gated, so no extra build charge. Median-of-sums vs sum-of-medians differs only 0.047%
  (dense) and 0.062% (gated) on the fastest point. Partial/reduce/output/build-list bytes
  are omitted from `dense_bytes`/`gated_bytes` (`:587-588`): at K=7552 T=1 s=0.90 rho=0.50,
  weight-only reduction is 90.625% vs full logical 89.770%, omitting 773,632 dense bytes
  and 806,676 gated bytes; at T=4 s=0.90 rho=0.85, 85.977% vs 82.817%, omitting 3,094,528
  and 3,219,600 bytes. Summary omits SHARD device/partial/peak lines present in source.
- W1 fused v3 (`w1_relu2_fused_v3_bench.hip:1230-1334`): v2/v3 arms are fused W1+relu+mask;
  unfused arm is W1 + standalone builder in one event with one cold flush before the pair
  (second launch sees mid hot), while build_ms is separately cold-timed. `saved_ms` is
  `unfused_med - v3_med`. `speed_ok = v3_med < v2_med`; `point_ok = parity_ok && speed_ok`;
  `all_parity_ok` is set false by speed failures (`:1332-1335`). All 8 sweep points have
  zero diff fields and zero err, but 6 have `speed_ok=0`, producing `SWEEP_END parity=FAIL`.
  This is a speed-gate failure mislabeled as parity. SPECIAL lines pass with expected error
  bits `0x0e` (`kErrScaleNaN | kErrNonFiniteInput | kErrNonFiniteCompute`). W1 is a
  different operator and not a W2 dense-vs-sparse pair.

## Reproduced route populations, byte accounting, and BF16 indexing

Harness reimplemented the deterministic fixtures without executing upstream code and matched
every archived point exactly.

- W2 route fixtures: M=4 U=36 has 32 C=1 entries + 4 C=2 entries (40 selections/rows);
  M=1 U=10 has 10 C=1 entries (10 rows). Entry C=2 rows are token rows e and 36+e.
  Zero pattern is the exact symmetric permutation of `make_mid` (seed `0xB0000000 ^ (M<<20) ^
  (si*0x10001)`); active mask per entry is the union over its active rows. Reproduced
  zero_frac, dense_bytes, gated_bytes, byte_reduction for v1 (12/12), v2/v3/v4 (14/14 each),
  and v3/v4 traffic bytes all exact. v2/v3/v4 gated bytes agree per point and equal v1 for
  all shared s points.
- Active route population examples (all matched archived bytes):

| M | s | active neurons | active groups | gated bytes | dense bytes | v3 dense traffic | v3 gated traffic | v4 dense traffic | v4 gated traffic |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 4 | 0.00 | 86,400 | 2,700 | 70,591,104 | 70,502,400 | 78,336,000 | 77,963,904 | 70,748,160 | 70,836,864 |
| 4 | 0.70 | 27,820 | 2,655 | 25,473,964 | 70,502,400 | 78,336,000 | 29,145,004 | 70,748,160 | 25,719,724 |
| 4 | 0.85 | 14,188 | 2,580 | 14,875,756 | 70,502,400 | 78,336,000 | 16,924,780 | 70,748,160 | 15,121,516 |
| 4 | 0.90 | 9,505 | 2,547 | 11,223,841 | 70,502,400 | 78,336,000 | 12,625,441 | 70,748,160 | 11,469,601 |
| 4 | 0.95 | 4,786 | 2,345 | 7,284,658 | 70,502,400 | 78,336,000 | 8,011,186 | 70,748,160 | 7,530,418 |
| 1 | 0.00 | 24,000 | 750 | 19,608,640 | 19,584,000 | 19,584,000 | 19,608,640 | 19,645,440 | 19,670,080 |
| 1 | 0.70 | 7,200 | 714 | 6,634,144 | 19,584,000 | 19,584,000 | 6,634,144 | 19,645,440 | 6,695,584 |
| 1 | 0.85 | 3,600 | 750 | 3,921,040 | 19,584,000 | 19,584,000 | 3,921,040 | 19,645,440 | 3,982,480 |
| 1 | 0.90 | 2,400 | 690 | 2,906,080 | 19,584,000 | 19,584,000 | 2,906,080 | 19,645,440 | 2,967,520 |
| 1 | 0.95 | 1,200 | 700 | 1,998,640 | 19,584,000 | 19,584,000 | 1,998,640 | 19,645,440 | 2,060,080 |

- BF16 route populations: reimplemented `mix32`, `draw` sequence (seed 187, shared branch
  consumes no predicate draws, active values consume one draw), and `activations(K,T,s,rho)`.
  All 44 v1 active counts and all 48 v2 active counts matched exactly; 12 overlapping
  (K,T,s,rho) points matched active counts across v1 and v2. v1/v2 dense/gated byte totals
  match `K*5632*2` and `active*5632*2`.
- W1 fixture: zero_frac = active_frac complement and active_count = 2400 - round(s*2400)
  exact for all 8 points; W1 layout pack/unpack round-trips exactly.
- Layouts and indexing self-tests (all pass):
  - v2/v3/v4 packed layouts and scales invert exactly on synthetic dense arrays including
    special scales; v3 16-byte and v4 64-byte tile offsets verified aligned; W1 tile
    pack/unpack round-trips.
  - BF16 v1 encode/decode/validate round-trip exact on synthetic row/column data including
    zeros, -0.0, nonfinite exponent, escapes (5039 CSR escapes); negative bitset index
    `k*N+r` exact; gap sign rule verified (-0 cleared by a skipped positive-sign weight,
    kept by negative-sign weight).
  - BF16 v2 uint4 low-halfword-first indexing exact; row coverage covers all 5632 rows once;
    Split-K ranges cover K=7552 and 2432 exactly; 16-step lower-bound matches bisect on 100
    random sorted lists.

## Clock scopes and parity definitions (reproduced)

| Family | Clock scope | Parity definition in archived run/source |
|---|---|---|
| w2_v1 | Cold flush before dense/gated launch; AB/BA median of 10; build mean separate and excluded; no traffic bytes; no gbps printed | Dense-vs-gated bitwise over 40*1536 outputs + err=0; no build_err field (`relu2_bitmask_w2_bench.hip:443-485`); no canonical CPU oracle; no s=1.0 |
| w2_v2 | Same; dense/gated share v2 layout and token chunks CT<=2; build excluded | Dense-vs-gated bitwise + err=0 + build_err=0 (`relu2_w2_v2_bench.hip:432-477`); no canonical CPU oracle in sweep/summary |
| w2_v3 | Same; C passes (one token per pass); build excluded; traffic C-weighted weight passes, no output bytes | Small-shape CPU canonical vs GPU dense/gated (`relu2_w2_v3_bench.hip:354-612`) plus sweep dense-vs-gated + err/build_err=0; summary lacks VERIFY lines |
| w2_v4 | Same; C=2 paired fast pass on normal scales; build excluded; traffic logical+out bytes | SPECIAL+FAST canonical vs GPU dense/gated (`relu2_w2_v4_bench.hip:392-702`) plus sweep dense-vs-gated + err/build_err=0; summary lacks VERIFY lines |
| bf16_v1 | Warm=4, reps=12, 64 MiB; sparse/bf12 include cold build kernel; host readback excluded; summary omits reps/flush/build separation | Full CPU reference vs GPU dense/sparse/bf12 bitwise memcmp on synthetic positives (`bf16_relu2_w2_bench.hip:140-143`); no special-values run |
| bf16_v2 | Each stage cold-flushed; dense=median(proj+reduce), gated=median(build+proj+reduce); build included | Full dense-vs-gated bitwise + list comparison + build_err/parity_err/timed_err=0 + host oracle on 32 of 5632 rows (16 each edge) (`bf16_relu2_w2_v2_bench.hip:36-37,305-346,441-459`) |
| w1_fused_v3 | Cold flush per arm; v2/v3 fused median; unfused W1+builder single event; separate cold build mean | CPU oracle vs v2/v3/unfused on mid+active/force masks+err, v2 vs v3 and unfused vs fused bitwise, W2 v2 mask contract, poisoned outputs, SPECIAL zero/NaN/Inf/subnormal/scales (`w1_relu2_fused_v3_bench.hip:1040-1444`); `SWEEP_END parity` conflates speed_ok |

## Same numerical law?

- Routed MXFP4 W2 v1-v4: **yes, same canonical dense numerical law** on synthetic validation.
  Contract: per-neuron strict FMA over g ascending, then fixed 32-lane tree reduce 16,8,4,2,1
  (lower operand first); canonical E2M1/E8M0 decode with nibble 0/8 -> +0, scale 0 applied
  as two-step `(e*2^-64)*2^-63`, scale 255 -> canonical qNaN
  (`relu2_w2_v2_spec.hpp:17-26`; v3 `:6-8,31-36`; v4 `:11-14`).
  - Exhaustive 4096 (scale,nibble) decode checks: 0 mismatches for v2/v3/v4 slow paths and
    for v2/v3/v4 fast paths over scales 1..252 against canonical `weight_from_panel`.
  - `scale_word_bad` bit trick matched scalar predicate on 4096 combinations; 0 mismatches.
  - Tree order bits `0x4d3ebc24` vs sequential `0x4d3ebc20`; exact tree order verified.
  - Guard mechanisms differ but produce bit-identical dense results on synthetic fixtures:
    v1/v2 runtime dense replay on zero leaf with active nonzero input or NaN; v3/v4 offline
    safe_min_exp escalation (threshold product >= 2^-100) ORed into all groups for unsafe
    neuron entries. Signed-zero underflow fixture: dense/v2/v3/v4 all `0x00000000` (+0.0);
    naive no-guard `0x80000000` (-0.0); random mixed special fixture dense == v2 == v34.
  - v1 dense layout differs (SwizzlePanel16 row-major) and v3 dense uses C token passes;
    arithmetic law is same but dense controls/layout/clock differ across versions.
- BF16 v1 vs BF16 v2: **no, different numerical law**. v1 is one ascending-k FMA chain per
  output row (`bf16_relu2_w2_spec.hpp` / `bf16_relu2_w2_gfx1151.hip:44-68`); v2 is fixed
  Split-K=16 with per-split chains and balanced 16-way tree reduce
  (`bf16_relu2_w2_v2_spec.hpp:10-15,229-243`). Synthetic example with weight 1.0 and
  x[0]=2^24, x[1..255]=1.0 gives v1 bits `0x4b800000` (16,777,216.0) and v2 bits
  `0x4b800078` (16,777,456.0). Cross-version output parity and speed comparison are invalid.
- Research kernels vs published ML5 path: **not the same numerical law**. Published
  `clamped_relu2` computes `clamped = clamp_scale * tanh(x.float()/clamp_scale)`, casts
  `clamped` to input dtype (BF16 for Flash trunk), then squares (`official-moe.txt:196-200`);
  ML5 Flash is BF16 trunk + MXFP4 routed experts served as MXFP4 x MXFP8 with online dynamic
  MXFP8 activation (`official-mxfp4_routed_experts.txt:3,50-56,161`;
  `reference-readme.txt:54,212`). Research W1 fused v3 computes FP32 tanh-clamped square
  with a shared polynomial tangent (max observed 1 ULP vs glibc tanhf) and no BF16 rounding
  point (`w1_relu2_fused_v3_spec.hpp:57-58,316-318,396-400`), and W2 kernels consume F32
  activations (`relu2_w2_v2_spec.hpp:5-6`). At y=1.0, clamped F32 bits `0x3f7faacd` round to
  BF16 `0x3f800000`; research FP32 relu2 is `0x3f7f55b6`, while published BF16 relu2 is
  `0x3f800000`. Internal dense-vs-sparse bit parity does not establish published-path
  greedy/sampled parity.

## Misleading comparisons rejected, anomalies, and limitations

Harness `evaluate_claim` and planted-fault tests reject with explicit codes:

- Cross-run absolute times and cross-version speedup ranking: v1/v2/v3/v4 have four different
  REMOTE_SHA; same M=4,U=36,s=0 dense_ms is 2.0808 (v1), 0.8984 (v2), 0.5412 (v3),
  1.3810 (v4) ms; M=1 is 0.6089/0.3142/0.1774/0.7503 ms despite identical logical bytes.
  No GPU clock/power/thermal data is recorded. Rejected: CROSS_RUN_SHA_MISMATCH,
  CROSS_RUN_ABSOLUTE_OR_RANK_FORBIDDEN_WITHOUT_SAME_CLOCK_CONTROLS, CLOCK_SCOPE_MISMATCH,
  LAYOUT_OR_DENSE_CONTROL_MISMATCH, DENSE_CONTROL_OR_TRAFFIC_ACCOUNTING_MISMATCH,
  DIFFERENT_CONFIG_POINT.
- v3 vs v4 traffic bytes: v3 dense traffic 78,336,000 at M=4 (C-weighted, no output) vs v4
  70,748,160 (logical+output); at M=1 19,584,000 vs 19,645,440. Rejected:
  TRAFFIC_BYTE_DEFINITION_MISMATCH.
- v1 as strict layout control: dense SwizzlePanel16 row-major vs gated neuron-major;
  no build_err, no gbps, no s=1.0; rejected LAYOUT_CONTROL_MISMATCH,
  LAYOUT_OR_DENSE_CONTROL_MISMATCH, PARITY_WEAK_NO_BUILD_ERR.
- Omitted recurring build: raw v2 M=4 s=0.90 3.503x claimed full path rejected
  OMITTED_RECURRING_BUILD_COST and CLAIMED_SPEEDUP_OMITS_OR_MISSTATES_CHARGED_COST
  (charged 2.740x); v4 M=1 s=0.95 raw 12.298x rejected (charged 10.068x).
- Degenerate s=1.0 claimed as weight-read sparsity speed rejected
  DEGENERATE_ALL_ZERO_NO_WEIGHT_READS and GATED_TIMING_EXCLUDES_BUILD_MS.
- Missing oracle / weak parity claims: v2 canonical-oracle claim rejected
  PARITY_NO_CANONICAL_ORACLE_IN_RUN; BF16 v2 oracle subset-only and BF16 v1 synthetic-positive
  only warnings; v1 no build_err warning.
- BF16 byte omission: weight-only reduction claimed as full-path rejected
  OMITTED_PARTIAL_REDUCE_AND_OUTPUT_BYTES and BYTE_REDUCTION_MISMATCH; bandwidth-scope
  claims rejected WEIGHT_ONLY_BYTES_OMIT_PARTIAL_REDUCE_AND_OUTPUT for bf16 v2,
  V3_TRAFFIC_IS_C_WEIGHTED_PASSES_WITHOUT_OUTPUT_BYTES for v3,
  V4_TRAFFIC_IS_LOGICAL_PLUS_OUTPUT_NOT_SECTOR_TRAFFIC for v4.
- W1 parity misattribution rejected
  MISATTRIBUTED_PARITY_LABEL_W1_SWEEP_END_PARITY_FAIL_IS_SPEED_GATE.
- W1 vs W2 comparison rejected DIFFERENT_OPERATOR_W1_VS_W2; BF16 vs W2 rejected
  WEIGHT_FORMAT_OR_STACK_MISMATCH; BF16 v1 vs v2 rejected NUMERICAL_LAW_MISMATCH,
  PARITY_DEFINITION_MISMATCH, CLOCK_SCOPE_MISMATCH.
- Measurement-quality anomalies flagged:
  - w2_v4 M=1 s=0.70 dense_mean=1.5988 vs dense_ms=0.7684 (single huge outlier).
  - Nonmonotonic gated times with increasing sparsity: v2 M=4 s=0.90->0.95 +70.7%,
    M=1 +48.3%; v4 M=1 s=0.85->0.90 +30.1%, M=4 +5.3%; v1 M=4 +8.5%, M=1 +17.1%;
    v3 M=4 s=0.0->0.5 +6.9%.
  - v4 winning point is in a single run with no per-rep spread; treat as provisional.
- Limitations: no timing reproduction, no hardware, no real router/activation traces,
  no full checkpoint or real payloads, no whole-step/full-model/cold-prefill/per-session
  numbers; source code was read, not executed; all tests use own synthetic data. Charged
  speedup combines printed median and mean build cost and double cold flushes; it is an
  accounting estimate, not a measured sequential step. v3/v4 archived summaries omit their
  source VERIFY_RESULT lines; only source presence is cited.

## Negative controls and test evidence

`test_audit.py` passes 31/31 tests (0.07 s after deterministic cache warm-up). Controls
include:

- Real summaries: audit exits 0 with 0 errors; route/byte reproduction exact; 44 v1 and 48
  v2 BF16 active counts exact; 12/12 overlap; decode 4096 pairs 0 mismatch; layouts and
  indexing round-trip; guards distinguish naive skip; BF16 v1/v2 law example differs;
  manifest pin verified 57/57.
- Planted summary faults rejected with named codes: missing run, parity_diffs=1, planted
  verdict FAIL, v1 planted build_err=1, speedup tamper, missing/zero build_ms, gated_bytes
  tamper, zero_frac tamper, v4 traffic tamper, byte_reduction tamper, gbps tamper,
  unexpected traffic field in v2, header K/N tamper, W1 speed_ok/SWEEP_END/SPECIAL tamper,
  BF16 active/diffs/header/oracle/dense_vs_gated tamper, noise mean tamper.
- Planted claim faults rejected: cross-version absolute dense comparison, cross-version
  speedup rank, v3/v4 traffic swap, v1 layout control, BF16 v1-v2 comparison, W1-vs-W2
  comparison, W1 parity misattribution, omitted build cost, degenerate s=1.0 claim, parity
  oracle claims, BF16 byte-scope omission, bandwidth-scope claims, noisy point claim.

## Missing measurements: handoff to coordinators E and D

To E (portability/correctness):
1. Same-binary/REMOTE_SHA paired dense-vs-gated v2/v3/v4 runs on identical shapes with
   per-rep samples, median/mean/min/max/p95/bootstrap CI, and GPU clock/power/temperature.
2. Full-output CPU canonical oracle on every sweep point, with SPECIAL scales
   (0/253/254/255), signed-zero underflow, subnormals, NaN payloads, Inf, -0 inputs and
   error-bit parity; v2/v3/v4 sweeps currently have no canonical oracle line and v1 has no
   build_err; bf16 v2 oracle covers only 32/5632 rows; bf16 v1 sweep is synthetic positive.
3. Sequential build->gated single cold-flush timing plus hot-mask variant; charge launch,
   build, reads, metadata, sync, host validation, cleanup, failure/replay/escalation and
   peak packing separately (v1/v2 lack alloc budget; bf16 v2 summary lacks SHARD lines).
4. BF16 numerical-law decision: publish full-output diffs for v1 single-chain vs v2
   Split-K=16 tree, choose one canonical law or report both; include partial/reduce/output
   bytes, warm-pipeline reduce time, and all TP3 shards (7552/7552/7424 and 2432/2432/2304).
5. Reconcile research kernels with published ML5 path: published clamped_relu2 BF16 rounding
   point and MXFP4 x MXFP8 online activation quantization vs research F32 activations and
   custom 1-ULP tanh; measure greedy/sampled model parity end to end.
6. Real route populations: 512 experts, top_k=10, M=1..4, actual router overlap/C=1..4
   distribution, per-layer/per-expert ReLU^2 active fraction and rho; replace fixed
   M=4/U=36 and M=1/U=10 fixtures and iid/permutation zeros.
7. Whole-step/full-model/cold-prefill/per-session measurements: W1+relu+W2 dense vs sparse,
   W1 fused masks -> W2 gated, S=1,2,4,8, TTFT, decode/prefill tok/s, ITL p99, slowest-stream
   floor, failure costs; min conditions for 3x whole-step cannot be established from microbench.
8. Fix W1 summary labels: separate numerical parity from speed gate; rerun v3 vs v2 with
   CIs; add s=0.5,0.95,1.0; never compare W1 ms to W2 ms as the same operator.

To D (hardware):
1. Measured gfx1151 memory bandwidth under cold-MALL flush and actual HBM/L2 traffic counters;
   validate v3 C-weighted traffic vs v4 logical+output accounting; explain the 0.54-1.38 ms
   dense spread across archived runs via clock/power/driver state.
2. Measure empty-kernel/event launch, host sync/readback and cold small-read floor; build_ms
   0.013-0.075 ms for tiny masks suggests a launch/cold-read floor.
3. Measure sector amplification and cache reuse: v2/v3/v4 16-byte/64-byte aligned layouts,
   C>1 cached vs streaming loads, v3 two-pass C=2 vs v4 paired C=2, v4 balanced pair order.
4. Verify actual peak GPU+host packing residency for all versions (v3/v4 report 140.27 MiB
   under 200 MiB logical; W1 reports 199.18 MiB; bf16 v2 peak lines omitted; v1/v2 no budget).
5. Measure failure/replay/escalation costs: v1/v2 runtime dense replay, v3/v4 safe_min_exp
   full-group escalation, v4 checked slow path, atomicOr error paths, cleanup latency.
6. Measure M=2,3 and C=3,4 route populations, real expert overlap, and S=1,2,4,8 whole-step
   fairness; cold prefill and true per-session speed with complete matched work.
