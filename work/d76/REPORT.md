# D76 report — fair per-session speculative row allocation (CPU-only, L2)

Owned lane `work/d76`; all runs `taskset -c 3`; no network/target/agents.
Artifacts (relative to `work/d76/`): `PLAN.md`, `refmodel.py`, `model.py`,
`alloc.py`, `sim.py`, `source_check.py`, `tests.py`, `run_experiments.py`,
`results/source_check.json`, `results/experiments.json`, `results/tables.md`.

Reproduce:
```
cd work/d76
taskset -c 3 python3 source_check.py      # 60/60 source checks
taskset -c 3 python3 tests.py             # 24 tests, ~1 s
taskset -c 3 python3 run_experiments.py   # 835 runs, ~27 s
```

## 1. Reference-wave8 verification (what b02 got right and what changed)

`source_check.py` reads the alias trees read-only and checks every ported
constant/formula: **60/60 ok**. Confirmed lines (`../reference-wave8`):
`runtime_internal.hpp:102/110/123/133/134/653/622/1507/1512/1520`,
`spec.cpp:202/978/994/1105/1118/1188`, `engine.cpp:1475/1526/1594/1629/1775`,
`forward.cpp:3038`, `scheduler.rs:32-43/315/657`, `budget.rs:185`.
Port matches `draft_cap`, `observe` (incl. censored `rows==2 && emitted==2 &&
ema>2`), `allocate_drafts` tie order, `spec_verify_plan`, `ngram_graded_cap`,
`batch_draft_counts` (`576 - prefill - decodes`, `n<2` early return), scheduler
`adaptive_k_star`.

Aliases are not conflated: `spec.cpp` is byte-identical wave8↔v8
(`sha256 3c601545…bf3c`); `engine.cpp/runtime_internal/forward.cpp` differ only
in Engram allgather; `scheduler.rs` differs in DecodeWindow pacing
(`record_if_active/slack/tok_per_step` in wave8 vs older `grant` in v8) while
draft/floor constants match. `batch_draft_counts` text same in v8.

Corrections/refinements made to the b02 draft:
- **q fallback gate**: `spec_q_reserve` rejects `count > kMaxDraftBlock (8)`
  *before* looking at the 64-row slab; `dense_q_rows` models both per-seq≤8
  and first-fit slab. b02 only checked total slab.
- **exact rolling windows**: replaced 50 ms grid metric with full event-boundary
  sweep (`exact_window_stats`, exits at `s`, entries at `s-W`, exact below-floor
  time/max deficit). Grid kept only for comparison.
- **source rule**: S:1188 uses `n` = available copy count (`suffix_len`), not
  backward match length; equivalent on b02 pmf but now explicit.
- **short-suffix ema feedback**: for chain 4..5, emitting k+1≥chain+1 crosses
  `ema_accept < chain` and disables the suffix branch next step (json L=5
  observed). Allocator caps chain 4..5 at `chain-1` (stable ema→chain from
  below); Reference/Uniform left exact to expose the oscillation.
- **finish/transient handling**: streams drop from active set at max_tokens;
  `win` is computed over stream lifetime; exact window stats include cold start.
- **dense groups / per-step probe cost** and `StreamCfg.cap` applied uniformly
  (Reference, Uniform, Allocator, run_sim) so slot ceiling is apples-to-apples.

## 2. Allocator

`Allocator` drives `alloc.allocate` each step:
- feasible set: `k_i∈[0,cap_i]`, `rows=n+Σk_i≤576`, `Σ_{q}k_i≤64`, anchors 1
  row each; caps clip by chain, `spec_verify_plan` ctx/out-rem, sampled learned≤8.
- objective leximin (`sorted(E_i(k_i)/(req_i*T(rows)))`) or aggregate; outer scan
  visits every prefix of the raise-lowest / marginal greedy path, so every total
  row count is priced with its own `T` (and short-suffix stable cap).
- estimator: independent per (stream, depth) Beta(1,1) conditional counts with
  0.75σ LCB; censored beyond `k`, failure only at `accepted+1`.
- exploration: sequential root/frontier probe (`root_min 24`, `root_max 96`,
  frontier 4 trials, stop when `mean_survival(d-1) < gate =
  n*avg_E/T(rows)`); root keeps sampling while `mean+1.5σ ≥ gate` (fixes
  unlucky survivors without over-probing hopeless streams).
- `suffix_known` uses observed chain `1+min(k,round(rho*chain))` directly;
  plain `fair` estimates suffix from data (honest but slower, reported below).
- requirement `req_i = clamp(max(40, (400-in_window)/time_to_oldest_expiry),
  8*40)`; below-floor steady states saturate at 320 (all equal), above-floor
  activates urgency; `window_aware=False` tested.

## 3. Validation

- **Exhaustive**: 2400 randomized instances (n 2–5, concave/step/tied tables,
  caps, q flags/slab, req, rows_cap, 3 cost shapes) — `allocate` == brute-force
  lex key within 1e-9 **0 mismatches**, all outputs feasible; edge/error cases
  tested.
- **Windows**: 150 random stamp sets exact==brute min and below-time; boundary
  ties correct; crafted 0.03 s dip (500@.02, 500@.65, W=.6) exact min 0 /
  below .03 s while 0.05-grid sees 500 everywhere. Across 835 runs grid
  overestimated min in **153 runs (max +13 tokens)**.
- **24/24 tests** incl. draft_cap/observe/allocate port, Uniform K=1..8, adaptive
  (SchedAdaptive, Reference adaptive/nonadaptive), NoSpec, n=1/n=2 minimum
  stream, drift+finish, rho=.5, q slab/block, cost shapes, cliff/survivor,
  pooled/unpooled, estimator MC recovery, unlucky-survivor confidence probe.
- Zero row/slot/over-block violations across all 835 runs; 56 dense-slab steps
  only where policies intentionally overflow (uniform8/ref_tuned sampled12).

## 4. Results (all tok/s CONDITIONAL on assumed T; see §6)

Primary cost fit to archived slowest prose 2/4/8 (22.16/13.89/8.64) via this
port's rows: **phi=2.75, t_row=.01077** (pred 22.69/13.76/8.64, log-sq err
6.5e-4). Seed-0 main table (seed-avg in `results/tables.md`):

| scen | none | u1 | u4 | ref | schedAD | fair | fair_chain | fair_oracle | fair_agg |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| prose8 | 8.65 | 8.33 | 4.67 | 8.65 | 3.59 | 8.44 | 8.44 | 8.65 | 7.61 |
| code8 | 8.65 | 9.05 | 5.55 | 8.65 | 2.77 | 9.01 | 9.01 | 9.05 | 6.17 |
| edit8 | 8.65 | 9.29 | 9.29 | 10.60 | 8.77 | 8.86 | 10.60 | 10.94 | 8.25 |
| json8 | 8.65 | 9.93 | 10.94 | 9.26 | 8.42 | 9.94 | 10.89 | 8.86* | 9.94 |
| math8 | 8.65 | 7.82 | 4.45 | 8.65 | 3.82 | 8.64 | 8.64 | 8.65 | 8.64 |
| mixed8 | 8.65 | 6.24 | 2.84 | 2.99 | 2.93 | 8.50 | 8.57 | 8.65 | 5.20 |
| pe4_4 | 8.65 | 8.37 | 4.93 | 1.58 | 2.08 | 8.42 | 8.47 | 8.65 | 4.79 |
| accept8 | 8.65 | 7.80 | 4.37 | 2.65 | 2.51 | 8.56 | 8.57 | 8.65 | 5.10 |

- **Reference default collapses worst streams at 8**: mixed8 2.99 (-65%),
  pe4_4 1.58 (-82%), accept8 2.65 (-69%) by weighting suffix ema_accept=k and
  learned ema (~3) with zero learned cap at active>3; aggregate is high (85–92)
  so aggregate rate hides starvation. Uniform K≥3 generally loses worst rate;
  Uniform1 wins prose/code/pe4 at anchor-fit only on code (9.05), loses prose
  (8.33) and pe4 (8.37). `sched_adapt8` is worse than none everywhere (2.1–8.8)
  because its prior/empirical kstar drives deep rows without shared-cost guard.
- `fair_oracle` matches: code8 +4.6%, edit8 +26.5%, json uniform-like 10.94*,
  otherwise none (prose/math/mixed/pe4/accept are leximin no-spec under this
  cost). `fair_est`/`fair_chain`: code8 +4.2%, edit8 fair_chain +22.6% (oracle
  +26.5%), json fair_chain +25.9%, mixed/pe4 within 1–3% of none. `fair_agg`
  raises aggregate (mixed 77.6, pe4 78.9, accept 77.6) but lowers worst
  (5.2–6.2 vs 8.5) — aggregate and fair trade off cleanly.
- **b02 cost phi5.44/t_row.008**: prose none 9.30 → fair 9.80 / oracle 9.85;
  code 9.30→10.61; edit 9.30→fair_chain 13.44/oracle 13.67 (ref13.31);
  mixed/pe4 oracle returns none 9.30 (fair_chain 9.25/9.67). Same ordering,
  different thresholds (prose k1 becomes barely profitable).
- **phi sweep** (seed0, 40 s): at phi=0 none dominates all (12.53; edit fair
  12.22 < none); phi=20 prose u1 4.67/fair 4.65 > none 3.59; edit ref 9.41 >
  fair 7.09 (estimated suffix under-alloc; chain 7.45 > oracle 7.94? oracle
  short-run variance/oscillation). Cost shape changes which rows win; no
  universal gain.
- **stream scaling n=1/2/4/8** (`tables.md`): min stream n=1 prose none 24.8,
  u1 34.1, ref 19.8 (drops to K=8 9 rows!), fair 34.1, oracle 34.7; edit1 ref
  78.5 > fair_chain77.2 ~ oracle77.3; prose4 fair 14.79 vs none13.76/ref13.76;
  edit4 fair_chain20.81 vs ref20.39; at 8 the shared-row tax trims fair to 0–5%
  over none except edit/json.
- **transients**: drift@20 s mixed fair 8.42 vs none8.65 (probe cost) / ref 2.99;
  finite outputs 15/60/120 tokens: none/oracle finish fastest rows6.6, uniform8
  rows36 (2.7x step time), fair rows8.5; rho sweep edit8 worst: rho.25 none8.64
  fair_chain9.45 oracle9.85 ref4.05; rho.5 fair_chain9.85 ref6.88 (matches
  archived edit8 6.53 qualitatively); rho1 fair_chain10.58 ref10.35 oracle10.76.
- **sampled 12 streams**: uniform8 0.51 tok/s (11 dense steps/352 dense rows),
  ref_tuned 3.21 (2 dense steps), ref default 6.31 (no learned), uniform1 6.27,
  fair 5.37 (slab 64, no dense, still probing), fair_oracle/u1 6.27;
  fair wins only by avoiding dense cliff, not by beating uniform1 here.
- **adversarial censored survivors** (4 streams, anchorfit):
  cliff1 fair rows8.05/worst17.32 ≈ oracle17.29 (flat same; true cliff1 stops);
  cliff2 fair18.97 ≈ oracle18.93 (flat18.94); cliff4 fair19.69 rows14.1 vs oracle
  20.52 rows20 (flat18.92, mean19.89) — under-specs deep; cliff8 fair19.69/hidden
  oracle21.62 rows36 (flat18.92) — probe stops at frontier belief; steady95 fair
  16.78 rows8.2 vs oracle18.06 rows20/optimal uniform4 17.87 — probe gate accepts
  only ~k1 under LCB, leaves deep gain on table (negative). Estimator MC (40k)
  recovers per-depth conditionals within .02 under censored exposure; unit
  censoring/clamp/flat-bias/no-pooling all pass; pooled vs unpooled sim at n=4
  anchorfit is indistinguishable (both near none) — "never assume equal"
  argument holds in estimator math but **not demonstrated as a sim win** here.
- **estimator/probe sensitivity**: prior (1,1) σ.5/.75/1.0: prose/code near
  identical under anchorfit (probe cost dominates); prior(1,3) fails to unlock
  code8 (8.18–8.42 vs 9.05); proof root/rmax table shows probe cost up to -5%.

## 5. Negative / falsified claims (kept)

1. "Fair allocation gives large worst-rate gains at 8" is **false under the
   archived-prose-fit cost**: 8 anchors already cost 8 rows; 8+rows tax means
   only code (+4%), suffix edit/json (+23–26%) and high-phi regimes win; weak/
   mixed clusters have no-spec optimum and fair_est loses 1–5% to probe cost.
   What fair *does* fix is Reference starvation (worst 1.6–3.0 → 8.4–8.6) and
   uniform K over-deepening (u4 2.8–5.5).
2. "Unpooled estimate beats pooled on worst stream" — estimator unit property
   holds, but sim shows no meaningful separation at n=4/no-spec optimum.
3. "Probing/pessimism is free": deep suffix needs triangular probes; plain
   `fair` edit8 8.86 < none8.65 (suffix unknown), chain tin 10.60; prior(1,3)
   stuck; cliff4/8 and steady95 leave 25–45% rows on table; seed0 prose b02
   needed 96 root trials at unlucky stream (rmax48 loses ~2–5%).
4. **Short-suffix ema oscillation**: json8 L=5 brute oracle leximin rows14.3
   worst8.86 vs uniform4 10.94; at fast t_row fair_oracle 95.7 vs u4 117.2.
   Reason: emitting >5 raises `ema_accept`, disables L=5 short suffix next step;
   fixed stability cap (chain-1) makes fair_chain 10.89/114.4 ≈ u4.
5. **Rolling-window formula saturation**: below floor all streams req=320
   (identical), so belief "window-aware req differentiates" only activates
   when some streams exceed 400/10s — verified at t_row=.001/.002 (all minwin
   ≥400, below_sec 0, exact==rates*10). Grid metric overstates min in 153 runs;
   never used for reported numbers.
6. **40 tok/s / 400-per-10s is cost-side**: at anchor-fit max worst is ~11
   (edit9.26/json10.94); reaching 40 needs t_row ≈0.001–0.002 (2.9–5.8× faster)
   or much less row tax; allocator ordering is t_row-scale invariant.

## 6. Conditional speed vs hardware (L2 only)

All `tok/s` = `tokens_per_step / (t_row*(phi+rows+dense_penalty))` under stated
assumption; `rows/step`, `tokens/row`, `T(rows)/T(n)` are hardware-independent
comparables. Anchor-fit residuals: prose2 +2.4%, prose4 −0.9%, prose8 0%;
edit8 predicted ref 10.6 vs archived 6.53 — profile `edit` acceptance is likely
too optimistic (rho≈0.5 gives ref6.88 ≈6.53), so edit absolute numbers are a
sensitivity bracket, not calibration. No hardware claim, no L6/7.

## 7. Limitations / next hardware protocol

Assumes homogeneous per-row cost, independent depths, no prefill/queue/TTFT,
logit/vocab ignored, suffix chain sampled as acceptance run, ema feedback only
approximated via stable cap (oracle still oscillates on json), no dspine2 hybrid
row growth. Workload profiles are illustrative shapes.
Hardware protocol (after gate): log per-step rows, per-slot k/source/accepted/
emitted/ema; fit T(rows)+dense penalty; replay 8-session trace Reference vs
Allocator(stable cap, window req); assert greedy+sampled parity, no TTFT change,
worst/ITL p99/exact windows; ship behind env switch with per-window fallback.

## 8. Checksums (sha256, this workspace)

```
9a4901f46320ce2a2e8f5d1ee09b1ef22775ffc2e02815f1858f8c5ccff7c4b8  alloc.py
1d5f1835e3767260f4a88684b3d61dcc0e62b9346c4573a2a04b1da89ac5fe0b  model.py
fd254312d96fead4078c4cf393a6623f9c10d801634e140705e1b2b73524ff43  refmodel.py
25825813282ba23da55d380c12d7a5ad297afba9b9506efc29e088734eb027e8  run_experiments.py
b1135275034c1070d905749674576e68976630ad2bf21b74c02809c29e8a9230  sim.py
c72339b091c69536d0f8df8be942594d02e1b9997fcc0c9ae2e0806926b8652a  source_check.py
3e84d796c5d4167f9a4420bd67e24cc98d0f5014fe4dc52f0363fba9d7fef1cd  tests.py
220055684e65fe17ade7826fb70db5838b77d9a72f12e2c17c367b41ef0529b6  PLAN.md
a161e4e83d4d00d4141021fde1a8b0268ed23923ace043726f21fc8801b5a059  results/experiments.json
96f9e16b2ee275ef9938ed63ea929aae60f8824bd5b3bc47c1c2fc3e4f1e8167  results/source_check.json
2b874ddf960e22803626b06780a8892a23ab0853e0154fdf3a411e1f01345026  results/tables.md
```
Code/results unchanged since these runs; REPORT itself not self-hashed.
