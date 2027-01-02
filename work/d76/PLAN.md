# D76 — verified fair per-session speculative row allocation (steady decode)

[Local workflow details omitted.]
Inputs: `cycle/b02` draft (preserved), `../reference-wave8` (primary: v3d control
plane + v7b kernels), `../reference-v8` (alias check only). Read-only refs.

## Current full path / cost (verified against source)
Steady multi-slot decode is decided in the engine, not the gateway:
`E:1594 batch_draft_counts` -> per slot `min(available_drafts, draft_cap(K:653))`
-> `S:202 spec_verify_plan` (V=min(K+1,513,ctx_rem,out_rem)) -> `S:1105 allocate_drafts`
(one row each, then argmax weight/(1+granted) with budget `576 - prefill - decodes`).
`valid_spec_batch` (E:1475) bounds sum rows<=576, per slot<=513; `parse_words`
(E:1526) 1-slot<=513 else<=576. q path: rough-unfiltered sampled drafts reserve a
64-row engine slab, per-seq count<=8 (`S:47-64`); overflow (>8 block or no slab
row) falls back to dense `pending_q_probs` `(V-1)*kVocab` doubles (`F:3038`,
`S:1126`). Suffix rule: `ngram_draft` (S:978) backward match gives graded cap
(>=10:512/[6,9]:48/[4,5]:24), count=min(limit128,cap,h.end-source); short match
4..5 used only if `ema_accept < n` (S:1188), so k>=L on L=5 can cross ema>=5 and
flip the branch next step (path-dependent feedback we now model).
Defaults (K:1507-1520): suffix_limit128/min4, dspark5/dspine2 8,
spec_max_active3, spec_multi_k2, adaptive true. At 8 streams learned streams get
draft_cap 0; suffix streams get 16. Cost T is shared by all slots.

## Work to remove / replace
Static/EMA depth + equal-increment allocate_drafts weights. New Allocator:
per-step exact leximin (or aggregate) over the discrete feasible set with
requirement-normalised expected tokens, per-stream censored conditional
acceptance estimator, cost-aware sequential probe, q-slab block/slab caps, and
short-suffix stability cap. Port kept separately (`Reference`) for comparison.

## Assumptions (falsifiable)
1. Shared affine step cost `T=t_row*(phi+rows(+dense_q_row*dense_rows)+gamma*groups)`.
   Primary fit: phi=2.75, t_row=0.01077 (grid fit to archived slowest prose
   2/4/8 anchors 22.16/13.89/8.64; predicts 22.69/13.76/8.64). b02 cost
   phi=5.44,t_row=.008 and phi sweeps reported as sensitivity. Not a measured
   breakdown; edit anchor suggests rho~0.5 of exact copy (pred ref6.88 vs obs6.53).
2. Learned conditional acceptance independent per depth; suffix profile = drawn
   available copy chain L; exact-copy rho=1 accepts min(k,L), rho<1 round(rho L).
   `suffix_known` uses observable chain directly; `fair` estimates suffix too.
3. Short-suffix rule (S:1188) is upstream of allocation; allocator caps chain
   4..5 at chain-1 so emitted<=L stays on the stable side (ema->L from below).
4. 8 sessions, ctx 409,600, no prefill/EOS, homogeneous per-row cost.
5. Window requirement: exact rollout floor 400/10s -> per-stream required rate
   capped at req_cap*target; report saturation (below-floor all at cap=8x).
6. Sampled q: per-seq<=8 and total<=64; dense penalty default 8 rows, swept.

## Opportunity vs counterargument
Opportunity: worst-stream row move improves heterogeneous steady rates without
touching weights/sampling: code8 +4% (oracle), edit8 +27% vs none (oracle; +24%
vs base ref), json8 stable cap ~uniform4; cliff survivors match oracle cliff1/2;
sampled12 slab-respecting fair avoids dense cliff of uniform8/ref_tuned.
Counterargument (confirmed): at n=8 each extra row raises shared T; if the
weakest stream is below the marginal cost (prose/math/mixed/pe4_4 at anchor-fit),
leximin oracle is no-spec and estimation/probe overhead is pure loss (prose fair
-5%); reference default over-allocates suffix and collapses worst streams; fair
only recovers base, not a win. Absolute 40 tok/s/400-per-10s is cost-bound
(worst <=11 at anchor-fit; needs ~3.6x step-cost reduction), not allocation-bound.

## Minimal disproof (tests)
- exhaustive oracle over 2400 random concave/tie/slab/cost cases vs allocate.
- exact all-boundary windows vs brute force + grid-miss crafted case; grid gap
  measured over 835 runs (148 runs, max 13).
- uniform K 1/3/4/6/8, adaptive (SchedAdaptive/ref adaptive/ref nonadaptive),
  non-spec, fair/fair_chain/fair_agg/oracle, seeds 0..2, n=1/2/4/8 scaling.
- transient drift, finite-output finish, rho sweep, phi/concavity sweep, sampled
  12 slab/block, cliff1/2/4/8, survivor95, pooled/unpooled, estimator sigma/prior
  and probe sensitivity.

## Future isolated hardware protocol
Instrument per-step rows, per-slot k/source/accepted/emitted/ema_accept and
step latency on one dev node; fit T(rows)/dense-q; replay 8-session trace with
Reference vs Allocator stable-cap; require exact greedy+sampled parity, no TTFT
change, p99/ITL/window check; engine change behind env switch + per-window
fallback; mandatory pre-deploy review gate. Not in this lane.
