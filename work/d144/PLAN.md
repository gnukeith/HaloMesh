# PLAN d144: archived W2 dense-vs-sparse comparison audit

## Scope and evidence level

[Local workflow details omitted.]
- Allowed inputs: `/tmp/hm-delivery-study.CoKUaGGX/review/cycle/neurons/{src,runs,*.txt}` plus
  `manifest.sha256`/`params.json` for model geometry. Pinned manifest hash:
  `d2a8eb2204ef2342c0fbec7a64480effebb3e3731ae1fbc487a89e4920334a59`
  (`manifest.sha256` is the hash of the manifest; assigned file hashes verified from it).
- No hardware, network, services, upstream execution, checkpoint payloads, or writes outside
  `work/d144/`.
- Evidence level: L1 math / L2 simulation / L3 host audit of archived summaries. The archived
  timings are remote gfx1151 event measurements; this harness does not reproduce timings and
  never converts a simulated count into hardware speed.

## Decision

Determine from the archived sanitized summaries which dense-vs-sparse W2 comparison is
strictly compatible, what its recurring and excluded costs are, what route populations and
byte formulas reproduce from source-defined synthetic generators, and whether v1-v4 / BF16
v1-v2 / W1 fused v3 share one numerical law. Deliver an executable audit harness with
planted-fault negative controls that rejects misleading cross-version comparisons and
omissions, and a handoff of missing measurements to coordinators E and D.

## Current full path and cost (archived observations only)

- W2 routed MXFP4 expert kernel: `relu2_w2` v1-v4, shard N=1536, K=2400, G=75, top_k=10,
  M<=4, expert arena 36. Per-expert weight bytes = 1,958,400; U=36 logical dense bytes =
  70,502,400; M=1,U=10 logical dense bytes = 19,584,000.
- Fixed route fixtures: M=4,U=36 has 32 C=1 entries + 4 C=2 entries (40 selections, 40 rows);
  M=1,U=10 has 10 C=1 entries (10 rows). `make_mid` gives exact per-row zero rate s over
  K=2400 using a seeded modular permutation; each entry's neuron mask is the union over its
  active token rows, so the active work is not exactly s at C=2 entries.
- W2 benches report cold-L2 event timings: dense_ms and gated_ms are medians of 10 AB/BA
  alternate repeats with a 64 MiB flush before each timed launch; `build_ms` is a separately
  timed mean (flush before every build launch). `speedup = dense_ms / gated_ms` excludes
  `build_ms`, excludes flush/parity/sync/host copies, and does not measure a whole step.
- v1 dense reads row-major `SwizzlePanel16` (one wave per output row, grid N/4 * U); v1 gated
  reads neuron-major layout. v2 dense/gated share v2 layout and chunk up to 2 tokens per
  weight pass (C=2 one pass). v3 dense/gated share v3 layout but process one token per full
  pass (C passes; C=2 re-reads weights twice). v4 dense/gated share v4 layout and process
  C=2 in one weight pass on normal scales, C=3/4 one token per pass.
- v2/v3/v4 `dense_bytes`/`gated_bytes` are logical unique bytes; v3 adds `traffic_bytes`
  with C-weighted weight passes and no output bytes; v4 adds output bytes (`out_bytes`) to
  both logical and traffic. v1/v2 have no traffic fields.
- BF16 trunk W2 (dense 4 layers + shared-expert 36 layers, N=5632, K=7552/2432 per TP3
  shard): v1 single ascending-k FMA chain per row; sparse/bf12 timings include a cold
  `build_active_neurons_kernel` launch plus host list readback (not timed) and a second
  cold flush; dense has projection only. bf12 is a different CSR escape layout, not the same
  layout as dense/sparse. v2 uses fixed Split-K=16 partials plus a balanced 16-way tree
  reduce; dense_ms = median(proj+reduce), gated_ms = median(build+proj+reduce), each stage
  preceded by its own cold flush; weight-only byte formulas omit partial/reduce traffic.
- W1 fused v3 (N=2400,K=1536) is a different operator (up_proj + activation + mask), not a
  W2 dense-vs-sparse pair even though per-expert bytes match. Its `SWEEP_END parity=FAIL`
  is caused by `speed_ok=0` points, not numerical parity (all diff fields are 0).
- Published ML5 path (root official/vllm texts): BF16 trunk + MXFP4 routed experts served
  as MXFP4 x MXFP8 with online dynamic MXFP8 activation (`official-mxfp4_routed_experts.txt`),
  and `clamped_relu2` rounds the clamped value to input dtype before square
  (`official-moe.txt:196-200`); research kernels use F32 activations/output, custom
  canonical FP32 arithmetic, and W1 fused v3 computes tanh-clamped square in FP32 without
  the BF16 rounding point. Different numerical contract; distinguish throughout.

## Work to remove

- Remove any ranking based on cross-run absolute `dense_ms`/`gated_ms` (different REMOTE_SHA,
  unrecorded clock/power, different dense baseline/token schedule/layout).
- Remove uncharged recurring `build_ms` from speed claims; report both reported speedup and
  charged `dense/(gated+build)` speedup with the double-cold-flush caveat.
- Remove v1 as a "strict layout control" (dense SwizzlePanel16 row-major vs gated
  neuron-major; missing build_err check and s=1.0).
- Remove cross-version traffic/byte comparisons (v3 vs v4 definitions differ).
- Remove BF16 v1-v2 same-law comparison (single-chain vs Split-K=16 tree) and partial/reduce
  byte omissions.
- Remove W1 fused v2/v3/unfused timing comparisons as W2 dense-vs-sparse or as evidence
  that the misleading `parity=FAIL` label means numerical mismatch.
- Remove degenerate s=1.0 speedup claims as weight-read sparsity speed (zero active neurons,
  no weight reads; only build + launch remain).

## Assumptions

- Archived summaries are materialized from the supplied source semantics; the manifest hash
  is the pin. No checkpoint or real route trace is supplied.
- The source-defined synthetic generators (make_mid / activations seed 187 / route fixtures)
  reproduce the archived route populations and byte totals; we test this exactly.
- Event elapsed times are GPU stream durations including launch/stream gap but excluding
  host-side flush, sync wait, parity check, uploads, allocation and process startup.
- `build_ms` means and median dense/gated times cannot be combined into an exact sequential
  distribution from archived summaries; the charged speedup uses the printed means/medians
  as the best available estimate and is labeled approximate, not a measured path.

## Conditional end-to-end opportunity and counterargument

- Opportunity: skipping provably inactive W2 neuron groups can cut W2 weight traffic; at
  high synthetic zero fraction (s=0.85-0.95) charged microbench speedups are several-fold
  in v2/v3/v4 and in BF16 v1/v2 (details from harness). If activation zeros are real,
  provable from exact sparse ReLU^2 outputs, and mask emission is fused into W1, the W2
  phase fraction could shrink substantially. A 3x whole-step gain requires
  `1 / (1 - f + f/s + h) >= 3`, conditional on fixed overlap, charged exposure f of W2,
  speed ratio s, and added recurring cost h; archived runs do not supply f or whole-step
  time and cannot establish it.
- Counterargument: synthetic route populations are fixed (M=4/U=36 or M=1/U=10) or iid
  binomial with rho correlation (BF16), not real ML5 router/pre-activation distributions;
  masks are built separately in W2 v1-v4 and excluded from reported speedups; v3/v4 runs
  show large clock-state and noise anomalies; BF16 v1 and v2 use different summation laws;
  published ML5 rounds clamped activation to BF16 and uses MXFP8 activation quantization
  while research kernels use F32 activations and custom tanh, so full-model greedy/sampled
  parity is unproven; BF16 v2's Split-K reassociation changes outputs relative to v1.

## Minimal disproof and exactness

- Disproof: a strict pair fails (parity/diff/err nonzero, missing oracle, layout/clock/
  route mismatch), or charging recurring `build_ms` and comparing only same-layout/
  same-law controls removes the claimed gain, or the real route population has lower
  active fraction than the claimed fixture, or the published rounding/quantization law
  changes model outputs.
- Exactness: W2 relu2 v1-v4 claim bit-exact dense-vs-gated and canonical reference; fast and
  slow weight decoders must be bit-identical over all 4096 (scale,nibble) pairs; tree order
  must be exact 16,8,4,2,1; skipping guards (v1/v2 runtime dense replay; v3/v4 offline
  safe_min_exp escalation) must preserve signed zero/NaN/Inf/subnormal semantics. No
  tolerance is allowed. BF16 v2's Split-K tree is exact for its own law but different from
  BF16 v1's single chain. The harness only checks these definitions on synthetic data and
  never executes upstream kernel code.

## Independent validation

- Reimplement the deterministic route/activation generators and byte formulas in Python
  from source and require exact archived-value matches for every point (zero_frac, active
  counts, dense/gated/traffic bytes, byte reduction, route C distribution).
- Re-derive all printed derived fields (speedup, gbps, speed_ok, saved_ms, parity/err/verdict
  consistency) within printed precision bounds.
- Exhaustively test weight fast/slow/canonical decode equivalence in Python float32
  arithmetic (own synthetic values, not upstream execution).
- Planted-fault negative controls mutate copies of summaries (parity, cross-version compare,
  omitted build, missing field, route tamper, geometry tamper, traffic swap, law mismatch,
  label conflation, W1-vs-W2 confusion, degenerate s=1, noisy outlier) and assert rejection
  with a named code. Original passed points must still classify valid strict pairs.

## Future isolated hardware protocol (handoff to E/D)

Same REMOTE_SHA/binary, single dev build host, fixed clock/power profile, GPU clock/power/
temperature logged per run; interleaved AB/BA with >=10 samples, median, mean, min/max,
bootstrap CI; full-output canonical CPU oracle plus special scales/inputs and build_err
checked on every run; sequential build->gated with one cold flush and a hot-mask variant;
W1 fused mask emission -> W2 gated end-to-end; real router traces (512 experts, top_k=10,
M=1..4, overlap distribution, real ReLU^2 sparsity) plus synthetic sweeps; report W2-only,
whole-step, full-model, cold prefill and true per-session S=1,2,4,8 separately; charge
launch, mask build, reads, metadata, sync, cleanup, failure/replay/escalation paths, peak
packing separately; BF16 v1-v2 law decision and full-output comparison; no cross-version
ranking without same-run controls.

## Retention and fallback experiment

- Dense remains the reference and shipped fallback; sparse never silently falls back.
- Retain parity/error guards and escalated/replay paths; measure their cost and failure
  rate on special inputs and real activations; a failed guard must fail fast with an
  explicit dense replay/fallback cost, never a suppressed error.
- Keep dense path compiled in the same binary and benchmark both sides on identical shapes;
  if sparse cannot beat dense after charged build/launch costs at real sparsity, retain
  dense and record the negative result.

## Deliverables (only in `work/d144/`)

- `PLAN.md` (this file)
- `audit.py` executable audit/comparison harness (stdlib Python 3, CPU-only)
- `test_audit.py` self-tests + planted-fault negative controls
- `REPORT.md` findings, exact command, checksums, inputs/ranges, negative controls, limits,
  explicit handoff to E/D
- No other reports; no changes outside `work/d144/`.
