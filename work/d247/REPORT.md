# D247 REPORT — Production activation and path-frequency census for y20 unordered fast pass1

**Decision for coordinator A (hardware-arm selector).** No live configuration is inferred.
Counterfactual source-plus-host census only (L1 source math, L2 deterministic host planner simulation;
no hardware, model weights, HIP build, target, timing uplift, or parity claim).

Key result for eight active decode sessions:
- **Default H (`HALOMESH_SPEC_ENABLED` absent/false) has zero exposure.** Planner never receives
  learned proposals, so zero unordered pass1 calls on all tested steps.
- **H with spec enabled but runtime defaults (`adaptive=1, spec_max_active=3, spec_multi_k=2,
  dspine2_k=8`) has zero exposure when all eight are in one decode batch.** `batch_draft_counts`
  computes `active` from decode slots in that rank's engine batch (`active=8 > 3`), so
  `draft_cap` returns 0 for every learned session on every 15-step and 51-step test.
- **The same eight-user workload DOES reach pass1 on early per-rank batches of size 1..3 while the
  other users are still prefilling (warm-prefix / mixed transitions).** With eight active users and
  warm tails finishing one prefill per step, per-rank calls occur at bs=1, 2, 3 (3 of 9 steps) and
  then stop at bs=4..8. Thus "eight active users" does not imply an eight-session decode batch.
- **Explicit `HALOMESH_SPEC_MULTI_K=3` alone does not lift the cap:** zero calls at 8 decode-ready
  sessions. **`SPEC_MULTI_K=3` with `SPEC_MAX_ACTIVE=8`** reaches bs=8 at depth 3. **Nonadaptive
  (`HALOMESH_BATCH_SPEC_ADAPTIVE=0`)** reaches bs=8 at depth 8 (or depth 3 if `DSPINE2_K=3`), with
  the expected first-step cold-offer delay (14/15 calls; step 1 has no prior proposal).
- **`HALOMESH_DSPINE2_K=3` alone** still has zero calls at 8 decode-ready sessions.
- **Graph combinations do not change planner activation or call signature** across nine
  source-legal combinations; illegal graph/env/sampling combinations are rejected.
- **No-drafting controls (default H, DFly-only/no DSpine2, `SPEC_MULTI_K=0`) are zero.**
  Clean stock V/base/W has no y20 fast function: planner may still invoke the generic pass1 merge
  under spec-on/nonadaptive, but y20 fast-path exposure is zero.
- **Suffix hits exclude the hitting session from DSpine2** and recovery on the following step was
  observed for external seeds and for actual runtime `ngram_draft` hits over 15 steps; over 51 steps
  nonadaptive bs=8, one-lane seed reduces the step to bs=7, all-lane seed makes that step 0 calls,
  and both recover to bs=8 next step.

## 1. Inputs, pins, and accessibility

Verified at outset and by `run.sh` before and after execution (all `sha256sum -c --quiet`, rc=0):

| Input | Verification | Status |
|---|---|---|
| `Q/d220/{manifest,supplement,inputs}.sha256` | all three verify; d220 source/report read | PASS |
| `Q/p7/manifest.sha256` | verifies; source/scripts read as context; timing archive not re-run | PASS |
| `Q/agreement/manifest.sha256` | verifies; extraction pattern/15-51 history read | PASS |
| `cycle/pinned/y20/manifest.sha256` | verifies; base/candidate/patch present | PASS |
| `V=reference-v8/kernels`, `W=reference-wave8/kernels` | present; `spec.cpp` byte-identical V/W/y20; planner lines in W checked | PASS |
| `H=reference-v8/control-plane`, `G=reference-wave8/control-plane` | present; H/G `wire.rs` identical; default spec false in both | PASS |
| `work/d247/inputs.sha256` | 46 read-only inputs, verified before/after | PASS |

No missing referenced input. No other workspace, private log, model weight, target, or service accessed.
`p7` and `agreement` archived claims were not treated as measurements; no p7 timing was re-run.

Source pins observed:
- y20 candidate `runtime/src/dspine2.cpp`: `32d1685fa78009bb1aa58cce11a5be99acf3ba224972db52615ec23366c75c10`.
- y20 base / V / W `runtime/src/dspine2.cpp`: `6484628161e11b5bd3a3a088d5879bcc0aed65bb79b8f83731a9fc933b1e0cab`.
- Planner files identical y20 base/candidate/V (`spec.cpp` also identical in W):
  `spec.cpp` `3c601545...`, `runtime_internal.hpp` `aeea9068...`, `engine.cpp` `eb9c89ef...`,
  `forward.cpp` `49c99a73...`.
- H `main.rs` `7c8e6f9f...`, `ffi.rs` `f4f33493...`; G `main.rs` `5c4298d4...`, `ffi.rs` `f1dc4ff0...`;
  H/G `wire.rs` `6f5e14bd...`.

## 2. Executable artifact and command

Artifacts retained in `work/d247`:
`PLAN.md`, `REPORT.md`, `d247.cpp`, `extract.py`, `run.sh`, `inputs.sha256`, `results.txt`,
`manifest.sha256` (final manifest written after report). Build directory is a `mktemp -d` under
`work/d247` and is removed by `run.sh` trap.

Command run:

```sh
cd work/d247
bash run.sh
```

`run.sh` verifies pinned manifests and `inputs.sha256`; extracts verified source slices with
`extract.py`; compiles with:

```sh
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5 taskset -c 5 \
  g++ -std=c++20 -O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off ...
```

and runs the binary under the same lock/core. `run.sh` sets `ulimit -c 0 -f 16384 -v 665600`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=$PWD`, `LC_ALL=C`. Observed run: exit 0,
`CHECKS failures=0; RESULT: PASS`, `results.txt` sha256
`d08a17c38f1d8aec29075993d3c53de8263c395250bd5e25eb17c66f7f17bb6c`. Two independent runs
produced the byte-identical results hash; elapsed wall time was 34.75 s including compile/extraction/
checks and 43.99 s on the repeat under the same core/lock (host CPU; no hardware claim).

### What is actually reproduced from production C++ (not a test reimplementation)

`extract.py` pins full source hashes and line-checks exact first/last lines, then emits slices:
- `runtime/src/spec.cpp` lines 12-19 (`mix64`), 24-38 (`spec_greedy`, `spec_q_release`),
  188-216 (`spec_verify_mode`, `spec_verify_plan`), 944-1076 (`TokenHistory`, `ngram_draft`,
  `ngram_draft_extended`), 1078-1091 (`apply_external_seed`), 1096-1472 (`allocate_drafts`,
  `pack_drafts`, `plan_drafts`, `propose_batch`, `resolve_drafts`, `run_drafts_budgeted`).
- `runtime/src/engine.cpp` lines 1688-1726 (`batch_draft_counts`) and 1866-1894 (production slot-plan
  branch; single-slot and multi-slot paths).
- Full pinned `runtime_internal.hpp` supplies actual `SeqState::observe`, `backed_off`, `draft_cap`;
  `types.inc` extracts Engine default field initializers from lines 1515-1520.
- Only type-boundary renames `Engine & -> Fixture &` and `DraftRunner & -> FixtureRunner &` are applied.
  `dspine2_draft_batch` is an explicit hook that records the actual production batch call and fills
  protocol-valid synthetic draft payload/Q shape; it is not a GPU/inference implementation and does
  not claim merge parity or timing. No planner predicate or cap is reimplemented in the fixture.

Fast-path shape verified from pinned y20 candidate source:
`dspine2_draft_batch` unconditionally calls `dspine2_allgather_topk(..., rows, k_cand=1024, ..., false, true)`
(`dspine2.cpp:1987`) for every nonempty batch, with `rows=8*bs` from `Dspine2Batch::rows()`
(`runtime_internal.hpp:810`). y20 fast guard is `ordered || k_out <= 64u || start == rows`
(`dspine2.cpp:775`) and width eligibility is `k_per_rank <= 1024 && k_out <= 1024 && k_out < 3*k_per_rank`
(`dspine2.cpp:630`). Under normal finite rows and `bs>0`, production `k_per_rank=k_out=1024` is
fast-eligible; `head_rows<1024` sentinel-padded rows take generic fallback (d220 scope), and ordered
spine merge remains generic. Clean stock V/base has no `dspine2_merge_topk_unordered_fast` symbol
(checked by `extract.py`).

## 3. Production activation path and controls

Source path (H = reference-v8/control-plane, y20 candidate = pinned runtime):

1. H `HALOMESH_SPEC_ENABLED` defaults false (`H/src/main.rs:292`; G same default at
   `G/src/main.rs:292`). The worker sets `SampleParams.flags = u32::from(self.spec_enabled)`
   (`H/src/ffi.rs:2820`), so with default H every request has flags bit0 clear.
2. H `run_decode_batch` includes every `prefill_done` active sequence up to `HM_STEP_MAX_SLOTS=256`
   (`H/src/ffi.rs:3858-3866`); `run_mixed_batch` carries one prefill slot plus every other ready
   decode (`H/src/ffi.rs:4038-4060`). Therefore `active` in runtime `batch_draft_counts` is decode
   slots in that engine batch (`engine.cpp:1693-1694`), not total active users and not prefill slots.
3. `plan_drafts` skips sessions unless `sp.flags & 1` and resets `suffix_hit=false` at propose
   (`spec.cpp:1151`). For suffix mode it tries `apply_external_seed` and `ngram_draft`; a hit sets
   `suffix_hit=true` and pending drafts (`spec.cpp:1158-1176`). `pack_drafts` skips any `suffix_hit`
   session (`spec.cpp:1124`), so suffix hits never enter DSpine2; recovery happens when the next
   propose has no seed/match and the session is eligible again.
4. `draft_cap` (`runtime_internal.hpp:657-678`): nonadaptive (`!adaptive`) or `active<=1` returns
   `kSpecMaxDrafts=512`; adaptive `active > spec_max_active` returns 0; suffix-hit branch returns
   `active <= max_active ? 512 : 16`; otherwise `limit=min(8, spec_multi_k)` and EMA low/mid/high
   selects 1/2/≥2; backoff probes every 4 steps (`kDraftProbeSteps=4`). `plan_drafts` then caps by
   `dspine2_k` default 8 (`spec.cpp:1179-1180`).
5. `propose_batch` (`spec.cpp:1203-1223`) defers offers when `suffix_limit!=0`; `resolve_drafts`
   (`spec.cpp:1228-1429`) validates offers and calls `run_drafts_budgeted`; the latter splits greedy
   vs sampled temperature groups and calls `dspine2_draft_batch` per group (`spec.cpp:1431-1469`).
   `forward.cpp:2771-2772` resolves at step start; `forward.cpp:3036` proposes at step end with
   `next_active = decodes + prefill_ready`. On the first decode step with no prior offer, no DSpine2
   call occurs; the offer created at that step's end can be resolved on the next step. A prefill step
   can emit/propose a first offer, so a following first decode step can already have one.
6. Sampling validation: H `wire.rs:237-252` accepts temperature in `[0,2]` (default 1.0), top_p in
   `(0,1]` (default 1.0), top_k in `[0,129280]` (default 0). Temperature is used only for
   greedy/sampled group split (`spec_greedy`: `!(temperature > 0.f)`); top_k does not affect planner
   eligibility or call shape. Boundary/valid combinations were tested; invalid values rejected.

## 4. Counterfactual census (observed vs expected)

All rows below are from `results.txt` produced by actual extracted planner functions. "calls" are
per-rank `dspine2_draft_batch` invocations, each corresponding to one unordered pass1 call; world
rank invocations are `3 * per_rank_calls` only if plans match across all three ranks (not assumed
for live configuration; agreement's worker-admission issue is separate).

| Scenario (counterfactual) | Users | Decode batch / steps | Observed | Expected | Disposition |
|---|---:|---|---:|---:|---|
| Clean stock V/H, default H spec off | 8 | bs=8, 15 steps | 0 calls | 0 | unreachable; clean stock also lacks y20 fast symbol |
| Default H (`SPEC_ENABLED=false`), y20 present | 8 | bs=8, 15 steps | 0 calls | 0 | unreachable, spec flags clear |
| H spec on, defaults (`max_active=3, multi_k=2`) | 8 | bs=8, 15 steps | 0 calls | 0 | unreachable, active 8>3 |
| H spec on, defaults | 8 | bs=8, 51 steps | 0 calls | 0 | unreachable all 51 steps |
| H spec on, defaults | 3 | bs=3, 15 steps | 14 calls (step 1 no prior offer; steps 2-15 one each, depths 2) | >0 | reachable per-rank bs≤3 |
| H spec on, defaults | 4 | bs=4, 15 steps | 0 calls | 0 | boundary blocked (active 4>3) |
| Warm prefix, 8 active users, mixed transitions | 8 | steps 1..9: bs 0,1,2,3,4,5,6,7,8 | 3 calls: bs1 depth8; bs2 depths 2,2; bs3 depths 2,2,2; bs≥4 zero | bs≤3 only | reachable only during early mixed steps |
| Warm prefix + mixed temp at bs=3 | 8 | steps 1..8 | 5 calls over 3 steps; bs3 splits 2+1 greedy/sampled groups | split groups | reachable, 2 per-rank groups at bs3 |
| `SPEC_MULTI_K=3` alone | 8 | bs=8, 15 steps | 0 calls | 0 | unreachable; active cap still 3 |
| `DSPINE2_K=3` alone | 8 | bs=8, 15 steps | 0 calls | 0 | unreachable; active cap still 3 |
| `SPEC_MULTI_K=3, SPEC_MAX_ACTIVE=8` | 8 | bs=8, 15 steps | 14 calls, depth 3, max bs 8 (step1 no offer) | >0 | reachable |
| `BATCH_SPEC_ADAPTIVE=0` | 8 | bs=8, 15 steps | 14 calls, depth 8, max bs 8 | >0 | reachable |
| `BATCH_SPEC_ADAPTIVE=0, DSPINE2_K=3` | 8 | bs=8, 15 steps | 14 calls, depth 3 | >0 | reachable |
| 15-step two-lane history `222231122321212` | 2 | bs=2, 15 measured steps after warmup | 15/15 calls, depths 2;2 until final step depths 1;1 | >0 | reachable active 2≤3 |
| Valid greedy temp0 top_k 0/max | 2 | bs=2, 15 measured steps | 15 calls each, identical | same | valid sampling invariance |
| Valid sampled temp2 top_k 40/max | 2 | bs=2, 15 measured steps | 15 calls each, identical | same | valid sampling invariance |
| Valid mixed temp0/temp1 top_k max | 2 | bs=2, 15 measured steps | 30 calls (2 groups/step), max group bs1 | split | valid sampling, sum groups=2 |
| 15-step suffix seed lane0 | 2 | bs=2, step 7 hit | hit step suffix_hits=1, groups bs1, suffix_in_dspine2=0; next step recovers bs2 | exclude + recover | suffix hit excluded, recovered |
| 15-step suffix seed all lanes | 2 | bs=2, step 7 hit | hit step 0 calls, suffix_hits=2; next step recovers | 0 then recover | all-suffix step zero, recovered |
| 15-step runtime ngram suffix | 2 | bs=2, nonadaptive, step 8 hit | actual ngram hit suffix_hits=1, groups bs1, suffix_in_dspine2=0; step9 recovers bs2 | exclude + recover | runtime ngram verified |
| 51-step default 8-lane | 8 | bs=8, 51 steps | 0 calls | 0 | unreachable |
| 51-step nonadaptive 8-lane, suffix seeds | 8 | bs=8, 51 steps | single-lane hit bs7; all-lane hit 0; next steps bs8; 50 calls over 50 nonzero steps | exclude + recover | reachable with suffix frequency reductions |
| 51-step K3+max_active8 8-lane | 8 | bs=8, 51 steps | 50 calls (cold step1 no offer), depth3, max bs8 | >0 | reachable |
| DFly loaded only (no DSpine2) | 8 | bs=8, 15 steps | 0 calls | 0 | unreachable, no DSpine2 path |
| `SPEC_MULTI_K=0` | 2 | bs=2, 15 steps | 0 calls | 0 | unreachable, cap zero |
| Clean stock (V/base) spec on, nonadaptive | 8 | bs=8, 5 steps | 4 calls to generic planner path; fast-eligible calls 0 | 0 fast | clean stock has no y20 fast implementation |

Graph controls: all nine valid combinations (`hip_graphs` 0/1, `cp_graph` 0/1 with required
`hip_graphs=1 && rdma_zero_copy=1`, `rdma_zero_copy` 0/1, `multirun_ffn_graphs` 0/1/2) produced
identical nonadaptive planner signature `5008189` (5 calls, max bs 8) and default-spec-on active-8
zero calls. Invalid `cp_graph` without `hip_graphs`, `cp_graph` without `rdma_zero_copy`,
`SPEC_MULTI_K=9`, `DSPINE2_K=9`, `SUFFIX_MAX_K=513`, and `MULTIRUN_FFN_GRAPHS=3` were rejected by
source predicates. `cp_graph` also requires active replicated decode and >=2 fabric slots in
`engine.cpp:1303-1305`; these host fixtures assume those structural conditions when cp_graph is
listed valid. Graph controls are kernel/launch-graph controls; they do not feed the extracted planner
state, and this census is not a claim about graph speed.

## 5. Controls, negative cases, exactness

- `NEGATIVE_CONTROLS_REJECTED=21 FAILURES=0`; `CHECKS failures=0; RESULT: PASS`.
- Rejected graph/env cases: 6; rejected sampling cases: 7 (temp -0.01, 2.01, NaN, inf; top_p 0,
  1.01; top_k 129281); rejected unreachable claims: 8 (default-H 8-decode reach, default-adaptive
  8-decode reach, `MULTI_K=3` alone reach, `DSPINE2_K=3` alone reach, narrow k_out=128, ordered
  spine fast path, unordered rows=7*bs, head_rows<1024 fast-all-rows).
- Valid sampling boundaries accepted: temp 0/2, top_k 0/129280, top_p 1 and 1e-6, temp 0.7/top_p 0.9.
- Positive controls all observed: bs=3 default spec-on; K3+max_active8 bs8 depth3; nonadaptive bs8
  depth8; warm-prefix bs1..3; suffix exclusion and recovery; graph signature invariant.
- Planner calls are exact integer counts from actual source functions; expected values are asserted
  against source-derived conditions, not computed from fixture output. Synthetic token IDs/Q
  payloads only satisfy protocol validation and do not represent model logits, acceptance law, or
  native weights.
- `extract.py` aborts on any missing/changed source line, changed hash, planner mismatch, or
  candidate/base fast-symbol mismatch; `run.sh` re-verifies input manifests after execution.
- No command output was silently truncated in the artifact; `results.txt` is the complete run log.
- `ml_redflag_scan.py --files d247.cpp extract.py run.sh PLAN.md`: 6 hits. **Justified**: `run.sh`
  `trap 'rm -rf "$B"' EXIT` deletes only the `mktemp -d` build directory created inside `work/d247`
  (required cleanup); four NAN_MASK hits are H-wire finite/range validation checks, no rows are
  dropped; one SEED hit is a deterministic synthetic fixture token seed (`sp.seed = 0x1234 + i`),
  not training or evaluation output. No shortcuts hidden.
- `find_litter.py --system`: only requested `PLAN.md`, `REPORT.md`, `results.txt` and pre-existing
  repository worktrees are listed; no temporary build/run files remain in `work/d247`.

## 6. Cost, uncertainty, and gaps

- Host run cost: ~34.75-44.0 s wall clock for full extraction, compile and census; tiny persistent
  text artifacts, build directory removed. No GPU/HIP/RDMA/native weight computation was performed.
- Not modeled: actual H/G Rust worker execution, prefix cache implementation behavior beyond the
  modeled warm-tail mixed composition, exact `SuffixSpeculator` hit rate, DSpine2 kernel execution,
  RDMA collectives, target acceptance distribution, graph launch behavior, and live configuration.
- `warm_prefix` is a counterfactual schedule where remaining prefix tails finish one prefill step and
  H enters mixed batch transitions; it is not a measured production trace.
- `active` in `batch_draft_counts` is decode-attributed slots in one engine batch; it excludes
  prefill slots but includes suffix-hit/disabled sessions. Three-rank replication is only multiplied
  logically; per-rank plan agreement is not proven here (agreement packet addresses rank admission).
- `head_rows >= 1024` normal finite local top-k rows assumed for fast-eligible accounting; sentinel
  padding and exceptional rows remain generic fallback scope (d220). Peak RSS was not separately
  instrumented; the run uses bounded small synthetic buffers and the pinned manifest checks cover
  all persistent inputs/artifacts.
- `p7` timing archive and `agreement` logs were input contexts, not rerun; no timing or protocol
  agreement claim is derived from them.

## 7. Integration and named next test for coordinator A

- **Integration:** use the exposure constraints, not a live configuration guess: default H has no
  learned drafting; H spec-on default adaptive exposes only bs≤3 per-rank batches (including warm
  mixed transitions while eight users are active) and zero bs≥4; bs=8 requires an explicit
  counterfactual (`SPEC_MAX_ACTIVE>=8` with `MULTI_K=3` or nonadaptive), and clean stock has no y20
  fast function. For a three-rank arm, multiply per-rank counts by 3 only after confirming identical
  plans across ranks. Treat suffix-hit steps as reduced/zero DSpine2 steps, not steady-state frequency.
- **Named next test:** after independent review/authorization, run a dev-machine A/B of pinned V
  vs y20 candidate on the complete step at the reachable shapes and frequencies found here:
  (a) default H spec-on warm-prefix/mixed bs=1..3 and bs=4..8 zero; (b) explicit K3+max_active8 and
  nonadaptive bs=8 for comparison; include first-step offer warmup, suffix hit/miss/recovery over
  15 and 51 steps, valid greedy/sampled/mixed top-k/temperature, and all nine graph combinations,
  measuring host merge/collective bytes, full-step time, native parity and peak memory. Do not
  extrapolate from this host call table or from p7 timing.
