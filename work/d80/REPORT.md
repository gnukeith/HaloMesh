# D80 counterstudy: a04 causal competing proposals (department A, CPU 12)

## Verdict (preliminary, L1 synthetic only)

Do **not** retain a04's CCP selection as an established win. On my independent
held-out synthetic generator, its real advantage is small and fragile:

- With a04's oracle-access drafter (`DraftSource` calls `target.dist` to build
  its proposal distribution), tuned `ccp` raises `tau` from 5.669 to 5.941 on
  held-out (4.8%) and from 5.521 to 5.678 after a regime/mixture shift (2.8%).
  Nearly all of that is the drafter; `ccp_prior` (no labels) is 5.873/5.616 and
  calibrated labels add only ~0.06–0.12 `tau`.
- Replacing that peek with a causal blind drafter collapses `ccp` to 1.530
  held-out / 1.392 shifted. Best tuned single sources are comparable or better
  on raw `tau` (`single:lm` 1.516/1.363; `single:copy` 1.363/1.247 with only
  1.66/1.49 rows and no draft tokens). Cost-aware, `single:copy` beats `ccp` by
  0.38–0.75 normalized throughput at every tested cost scenario; serial decode
  wins at high row cost.
- Under the favorable oracle drafter, `ccp` barely beats the best tuned single
  oracle drafter in normalized throughput (+0.042 to +0.157 depending on cost
  and shift), its break-even marginal verify-row cost is only
  `beta ≈ 0.67–0.71` at zero draft cost and `0.61–0.65` at draft cost
  `alpha=0.05`; at high row cost (`beta=0.7`) held throughput is 1.008 vs
  serial 1.0 (barely above), while shifted throughput is 0.964 (below serial).
- a04's evidence also has concrete artifacts: horizon overrun (up to 47 extra
  tokens per 1,200 requested), oracle-access drafter, constant-argmax
  NOVEL/PROSE/DECOY runs exploited by recycle/LM, fixed cross-task templates
  exploited by the bank, a no-op `ccp_mislabel` control, and uncharged draft
  generation/target rows.

Exact greedy and sampled semantics held in my capped harness (0 greedy
mismatches; sampled path TV 0.00254 over 20,000 draws; 1,220 causality checks
with 0 mismatches). This is a proposal-selection challenge, not hardware
evidence and not a proof that all competing-proposal designs fail.

## Inputs and commands

Inputs were read-only `cycle/a04/{ccp.py,run.py,sweep.py,tests.py}` (checksums in
`work/d80/inputs.sha256`, unchanged). No prompts/repo tasks, network, hardware,
approval, global edits, builds, or listeners were used.

Read-only a04 baseline (run from a private copy; outputs removed afterward):

```
PYTHONDONTWRITEBYTECODE=1 taskset -c 12 python3 tests.py
PYTHONDONTWRITEBYTECODE=1 taskset -c 12 python3 run.py dev 6
PYTHONDONTWRITEBYTECODE=1 taskset -c 12 python3 sweep.py
```

All a04 tests passed: T1 prefix, T2 36 greedy runs 0 mismatches, T3a sampled TV
0.0119, T3b chi2 25.3 (df 23), T3c worst TV 0.0186, T4 7/12 diverged under
window-dependent numerics, T6 null 0.0000 accepted/step. a04 dev 6: `ccp` tau
4.982 vs `ccp_prior` 4.798, `ccp_mislabel` 4.982 (identical), `single:draft`
3.494, `oracle` 5.247; heldout sweep: `ccp` 5.037, `ccp_prior` 4.920,
`single:draft` 3.518, `oracle` 5.188, bank accepted 0.917/step, overhead
22.85 us (excluding drafter).

Runnable counterstudy (final run, ~37 s on core 12):

```
cd work/d80
PYTHONDONTWRITEBYTECODE=1 taskset -c 12 python3 counterstudy.py \
  --a04 "$A04" --seeds 6 --emit 120 --json-out results.json
```

`$A04` is the read-only a04 directory. Results are in `work/d80/results.json`.

## Independent generator, target, oracle, and cost model

`counterstudy.py` defines an original 64-token synthetic vocabulary and five
families with no a04/repo prompts or templates: `unfamiliar_coding`,
`debugging`, `math`, `tool_planning`, `repetitive_copying`. Six causal regimes
(`novel` context-table, `copy` from prompt, `repeat` from emitted context,
`calc` task-salted recurrence, `schema` task-random templates with prompt slots,
`prose` rotated task-specific support) are scheduled by static position; target
`p(.|ctx)` reads only committed context + static task parameters, never future
emitted tokens. Prompts are small synthetic sequences; `tool_planning` embeds
its own task schema, `repetitive_copying` repeats a base block, `debugging`
duplicates an 8-token trace block.

The **causal oracle** has two parts: serial greedy decoding queries only
`p(.|ctx)` at committed prefixes and supplies exact output references; the
pool ceiling follows the target argmax path through the current proposal trie
using only target queries on constructed prefixes, and is reported separately
with both its small-tree accounting and equal-budget charge.

Cost model (normalized to one serial target step): a step with `R` allocated
rows, `N` generated draft tokens, and CPU fraction `c` costs
`1 + beta*(R-1) + alpha*N + c`; throughput is `tau / cost`. `R` is allocated
tree size (batched tree verification, matching a04 `st["rows"] += len(tree)`).
Visited-row count is tracked separately. No hardware speed is claimed.

## Requested challenges and findings

### 1. Future leakage
- Prefix-causality test: same task family/seed with horizon 40 vs 80; compare
  `p(.|ctx)` and proposals from copy/lm/bank/recycle/oracle-draft/blind-draft
  while probes stay inside shared prefix; also mutate future schedule entries
  after position 30 and recheck earlier distributions. **1,220 checks, 0
  mismatches.**
- Static audit: a04 sources see only `ctx`; `Calibrator` labels update inside
  `verify` after selection; `RecycleSource.observe_rows` runs after verification.
  No direct future-token leak found in the selector/sources.
- However `DraftSource.q` (`ccp.py:384-417`) calls `target.dist(ctx)` directly,
  giving exact target support and argmax (favorable oracle information, not
  future tokens). `oracle_tree` (`run.py:43`) deliberately peeks at the target
  argmax path; it is not a causal selector ceiling. a04's target scripts future
  segments in `Task` and `Target.dist` consults `seg_at(i)` at the current
  position; all methods share this nonstationary synthetic target.

### 2. Unrealistic correlation / favorable surrogates
- **Oracle drafter.** `DraftSource.q` is constructed from the exact target
  distribution and argmax; it cannot miss the target's support. Dev tuning
  selects fidelity 0.9: oracle single-draft tau 5.634 vs my causal blind draft
  1.374; `ccp` oracle 5.854 vs blind 1.541. Per-step accepted tokens are 4.60
  from draft under `ccp` oracle; blind draft contributes 0.06.
- **Constant-argmax a04 target.** a04 `NOVEL`/`PROSE`/`DECOY` return fixed
  distributions (`ccp.py:133-143`), so greedy target argmax is constant for an
  entire segment/task. Self-loop fraction of a04 greedy tokens: code 0.874,
  debug 0.326, reason 0.295, tools 0.116. My generator avoids this (self-loop:
  debugging 0.062, math 0.055, repetitive 0.160, tool 0.048, unfamiliar 0.091).
  This makes recycle last-token adjacency and online LM lookup artificially
  strong in a04.
- **Cross-task template bank.** a04 `TEMPLATES` is fixed globally (`ccp.py:26`);
  `BankSource` is built from greedy rollouts of the same generator/family
  weights, sharing exact schema 3-grams with scored tasks. Its heldout bank
  averages 0.917 accepted/step. My task-random templates/keys drop bank to tau
  1.015 dev, 1.032 heldout, 1.032 shifted (essentially no transfer).
- **No-op mislabel control.** `run.py:86` `PERM` is a bijection over source IDs;
  `Calibrator` has identical priors per source, so relabeling every chain is
  exactly invariant. My `ccp_mislabel` outputs are identical to `ccp` on all
  tested tasks (`a04_mislabel.all_outputs_identical=true`), matching the a04
  dev result where `ccp_mislabel == ccp` (4.982). a04 computed and printed this
  control without flagging the invariance.
- **LM baseline bug.** a04 `LmSource` builds `tables[0]` from 1-token contexts
  but `propose` queries `()` for order 0; the first nonempty order breaks
  before lower-order fallback. Corrected `FixedLmSource` raises dev tau from
  1.426 to 1.542; best single and `ccp_bestpool` use the corrected variant.

### 3. Row-budget, cost, and horizon mismatch
- `run_task` charges `st["rows"] += len(tree)` (`run.py:130`), while
  `verify` returns only visited rows (`ccp.py:569-617`) and `RecycleSource`
  observes only those. E.g., held-out oracle-draft `ccp`: allocated rows 8.00,
  visited rows 5.94/step; blind `ccp`: allocated 8.00, visited 1.53/step;
  `single:draft` oracle allocated 8.00, visited 5.67. Either interpretation is
  inconsistent: if target rows are batched, byproducts of ~2–6 charged rows are
  not used; if rows mean actual target calls, the `rows` metric overstates cost.
- `oracle_tree` builds only the true argmax path (heldout 6.20 rows vs budget 8),
  so a04's `beta_max` reports ~1.0 for a non-causal oracle while a causal
  selector at equal budget gets ~0.71. Equal-budget oracle row charge gives
  `be0=0.7149` heldout / 0.6778 shifted, close to `ccp`.
- **Horizon overrun.** a04 `verify` has no remaining-horizon cap; target
  returns `{0:1.0}` past `task.total` and a step can accept extra zeros. On my
  tasks in faithful a04-loop replication (`n_emit=120`, 10 tasks = 1,200
  requested tokens), `ccp` emitted 1,244 dev tokens (10/10 tasks overshot, 44
  extra) and 1,247 held tokens (8/10 tasks, 47 extra). `single:draft` emitted
  +31/+47 extra; `fixed` +4/+15; `oracle` +36/+25; `nospec` 0. Prefix outputs
  matched serial greedy in every case (`exact_prefix_bad=0`) because a04 T2
  slices to `len(ref)` (`tests.py:67`), masking the overrun and inflating `tau`
  by ~3–4%.
- `run_task` computes all source chains before the single/fixed branch
  (`run.py:107-108`) and calls the chosen single source's `propose` a second
  time (DraftSource advances RNG twice); single modes therefore pay extra
  generation in a04's loop. `overhead()` excludes `SRC_DRAFT` (`run.py:232-233`).
- My harness caps emission at horizon, calls only the needed source for single
  modes, and charges draft tokens and allocated rows in the cost model.
  Measured Python CPU on core 12: all sources 59.7 us + selector 21.2 us per
  step; a `c=0.005` step sensitivity changes throughput by ~0.003 and does not
  flip any blind comparison (oracle-shift margins are ~0.04–0.10).

### 4. Ties
My instrumented `select_replica` matches a04 `select` exactly (36/36 checks,
0 mismatches). On calibrated `ccp`, top-score ties are essentially absent
(dev oracle: 0 tied admissions of 4,305 admissions; `ccp_prior`: 1/4,361), and
reversed-token tie-breaking leaves `ccp` tau unchanged (5.854 vs 5.854). For
`ccp_flat` ties decide most admissions (5,014/7,280 dev oracle; 11,603/17,332
held blind), and reversing the token tie-break changes tau from 3.462 to 2.956
(-14.6%) dev oracle and 1.454 to 1.435 held blind. Therefore token-id
tie-breaking is a material hidden assumption for uncalibrated/flat selection,
even though the calibrated oracle-drafter path happens to avoid ties on my
generator.

### 5. High/low acceptance and task-family separation
Held-out blind-draft per-family `tau` (tasks are equal-size; family mix shift
reweights aggregation):

| family | ccp held | ccp shift | single:copy held | single:lm held | oracle-draft single held |
|---|---:|---:|---:|---:|---:|
| unfamiliar_coding | 1.457 | 1.321 | 1.341 | 1.443 | 5.64 |
| debugging | 1.481 | 1.336 | 1.364 | 1.491 | 5.65 |
| math | 1.261 | 1.286 | 1.096 | 1.158 | 4.80 |
| tool_planning | 1.457 | 1.316 | 1.268 | 1.478 | 5.64 |
| repetitive_copying | 2.338 | 1.823 | 2.051 | 2.535 | 5.33 |

Held-out blind `ccp` acceptance by emitted token kind (accepted/emitted):
copy 0.727, repeat 0.731, novel 0.242, schema 0.184, calc 0.106, prose 0.081.
Shifted blind `ccp`: copy 0.718, repeat 0.715, novel 0.193, schema 0.183, calc
0.182, prose 0.056. Oracle-draft heldout acceptance is ~0.8 across every kind
(e.g., `single:draft_oracle` calc 0.797, prose 0.806, novel 0.818, schema
0.851), showing the high acceptance is target access, not proposal selection.
Repetitive copying is the high-acceptance family; math/unfamiliar/prose are low.

### 6. Cost-aware reevaluation against tuned singles and calibrated competitor
Best tuned single configs selected on dev (`tau` dev): copy n=3 (`1.367`),
fixed LM order 3 (`1.542`), bank (`1.015`), recycle (`1.221`), blind draft
fidelity 0.9 (`1.374`), oracle draft fidelity 0.9 (`5.634`). All-source methods
also had drafter fidelity tuned on dev (oracle: 0.9 for all; blind: ccp/prior
0.7, cal/ceilings 0.9).

Representative dev-selected best-single comparisons (normalized throughput;
`nospec=1.0`; `beta`/`alpha` as defined above; `single:oracle` means
`single:draft_oracle`):

| scenario (`beta`,`alpha`) | oracle held ccp | oracle held single:draft_oracle | oracle shift ccp[_bestpool] | oracle shift single:draft_oracle | blind held ccp | blind held single:copy | blind shift ccp | blind shift single:copy |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| low row (`0.10, 0`) | 3.497 | 3.340 | 3.346 [3.351] | 3.242 | 0.941 | 1.323 | 0.803 | 1.177 |
| mid (`0.25, 0.02`) | 2.043 | 1.951 | 1.955 [1.958] | 1.894 | 0.550 | 1.196 | 0.469 | 1.108 |
| high row (`0.70, 0`) | 1.008 | 0.962 | 0.964 [0.966] | 0.934 | 0.271 | 0.928 | 0.231 | 0.942 |
| high gen (`0.25, 0.10`) | 1.675 | 1.599 | 1.602 [1.605] | 1.553 | 0.450 | 1.196 | 0.385 | 1.108 |
| combined (`0.40, 0.05`) | 1.416 | 1.352 | 1.354 [1.356] | 1.312 | 0.381 | 1.091 | 0.325 | 1.047 |

- Blind drafter: `single:copy` wins every held/shift cost scenario; serial
  decode (`nospec`) wins high-row scenarios; `ccp` trails by 0.38–0.75
  throughput and `ccp_prior`/`cal_single_decay` are also below copy/LM after
  costs. `cal_single_decay` is the simple calibrated competitor (deterministic
  warmup, decayed empirical token acceptance, periodic exploration); it is
  slightly better than `ccp` in some rows but still loses to single copy on
  throughput. Even ignoring draft generation (`alpha=0`), blind `ccp`
  break-even beta is only 0.052–0.086 vs copy 0.526–0.556; at `alpha=0.05`
  shifted blind ccp break-even is slightly negative (-0.005).
- Oracle-draft: `ccp` beats the best single oracle drafter by only ~0.04–0.16
  throughput, and `ccp_bestpool` is best on shift; at high row cost on shift
  `ccp` 0.964 < serial 1.0, so serial fallback wins. `ccp_prior` is within
  ~0.03 of `ccp` in break-even beta (e.g., shift `0.6657` vs `0.6698` at
  alpha=0), confirming labels contribute little.
- Break-even beta at `alpha=0` (held/shift): blind `ccp` 0.0856/0.0521;
  `ccp_prior` 0.0772/0.0480; `single:draft_blind` 0.0603/0.0388; `single:copy`
  0.5558/0.5264; `single:lm` 0.1094/0.0577. Oracle `ccp` 0.7065/0.6698;
  `single:draft_oracle` 0.6683/0.6446; oracle-tree a04-style break-even
  0.9608/0.9646 collapses to 0.7149/0.6778 when charged equal budget.

## Exactness verification

- Greedy: every reported mode output matched `serial_greedy` exactly on all
  dev/held/shift tasks (30 tasks x 3 splits per mode; `exact_bad=0`), with
  capped horizon and no overshoot.
- Sampled: enumerated exact path distribution on a tool-planning context with
  horizon 3 vs 20,000 draws from `verify_capped`; TV = **0.002538** (13 exact
  paths, 10 observed). a04's own `verify_q` tests also passed in the baseline
  run (chi2 25.3/df 23, conditional worst TV 0.0186).
- My `select_replica` (instrumented tie/counter version) matched `a04.select`
  on 36 configurations; `test_prefix_causality` 0/1,220 mismatches.

## Limitations

- Synthetic 64-token tasks are a stress test, not natural-language/model data;
  no model weights or real prompts were used, and no hardware/network/target
  measurements exist. This is L0/L1 only.
- My blind drafter is a causal heuristic stand-in, not a trained neural draft
  model; actual drafter quality/calibration lies somewhere between my blind
  model and a04's oracle-access stand-in. Cost parameters `beta`/`alpha` are
  normalized scenarios, not measured engine costs; CPU us are Python prototype
  timings on core 12.
- I tested a04's source pool, not every possible proposal mechanism. A future
  design with genuinely independent drafter, better source features/calibration,
  or a non-tree selection policy could still pay off; this study only rejects
  a04's current evidence and default configuration as sufficient.

## Retention and fallback

Retain no hardware/engine change from a04. Fallback: serial decode (`nospec`)
at high verify-row cost, or best tuned single `copy`/`fixed LM` for cheap
source-only use; keep exact checks and cost accounting. Preserve negative
findings; independent review (including independent reviewer) remains required before any
future work, and no target deployment is authorized.

## Artifacts and checksums

- `work/d80/PLAN.md` (plan; sha256 `8cf9e88699dfd435668dfd1c22417148fbf6267ae10787e3598c2b294b55ac7f`)
- `work/d80/counterstudy.py` (runnable; sha256 `9840d71fa4bbd411312aab9c60018441741ca1f12fb0b165c5d45c8b40a8c1b7`)
- `work/d80/results.json` (final run data; sha256 `b68c6559885bded9c88835d1f1a9f06b625a75467a46eb5cfefc970a3db6d4fb`)
- `work/d80/inputs.sha256` (read-only input checksums; ccp.py `21633947...`,
  run.py `91ec6e47...`, sweep.py `3027ee7a...`, tests.py `dc19324f...`)
- `work/d80/REPORT.md` (this file)
