# PLAN D247 — Make the production activation and path-frequency controls explicit

Destination: `work/d247` only. Lock/core: `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/5 taskset -c 5`.
[Local workflow details omitted.]
Coordinator A is the integration owner and consumer; this is an L2/L3 host planner census, not hardware timing.

## 0. Input accessibility checked at outset

All referenced inputs are accessible without reading any other workspace:

- `Q/d220`: `manifest.sha256`, `supplement.sha256`, and `inputs.sha256` verify (`sha256sum -c --quiet`, rc=0).
- `Q/p7`: `manifest.sha256` verifies (rc=0); timing archive is context only, not re-run.
- `Q/agreement`: `manifest.sha256` verifies (rc=0); 15/51-step history and actual-planner extraction pattern are context.
- `cycle/pinned/y20`: `manifest.sha256` verifies (rc=0); base/candidate present, candidate.patch present.
- `V = reference-v8/kernels` and `W = reference-wave8/kernels`, `H = reference-v8/control-plane` and
  `G = reference-wave8/control-plane` are present. No missing referenced input.

Source pins observed:
- `y20/candidate/runtime/src/dspine2.cpp` sha256 `32d1685f...` (fast merge); `base/V` `64846281...`.
- `spec.cpp`, `runtime_internal.hpp`, `engine.cpp`, `forward.cpp` planner logic is identical between y20
  base and candidate; `spec.cpp` is also byte-identical between V and W. W differs in non-planner
  Engram/runtime handling, and G differs in H scheduler/adaptive-mixed work, not the C++ planner formulas.
- H `HALOMESH_SPEC_ENABLED` defaults false (`H/src/main.rs:292`), sets `SampleParams.flags` bit0
  (`H/src/ffi.rs:2820`). H default `HALOMESH_MAX_BATCH_SEQS=64`, `mixed_batch=true`, `suffix_max_k=128`.
- H sampling validation: temperature `[0,2]` default 1.0, top_p `(0,1]` default 1.0, top_k
  `[0,129280]` default 0 (`H/src/wire.rs:237-252`).

## 1. Decision and full production path

A must know whether y20's unordered fast pass1 is exposed in production-like eight-active-session
counterfactuals, and at what per-rank batch frequency, before choosing a hardware arm. Path:
H decode/mixed slot -> `SampleParams.flags bit0` (H spec_enabled) -> runtime `forward_execute`
decodes + prefill_ready -> `step_plan_build`/`batch_draft_counts` active count = decode slots only
-> `plan_drafts` per-session cap and suffix/seed exclusion -> `pack_drafts` (skips `suffix_hit`)
-> `run_drafts_budgeted` greedy/sampled split -> `dspine2_draft_batch` -> `dspine2_allgather_topk`
unordered pass1 (`ordered=false`, `k=1024`, `rows=8*bs`) -> y20 fast merge if normal finite inputs
and width predicate holds. `dspine2_draft_batch` is reached only with DSpine2 loaded and spec enabled.

Costs/invariants under test are source-exact activation counts and path frequency; not wall-clock,
GPU, RDMA, acceptance, or hardware speed. d220 already established the fast merge call domain
(`k_per_rank=k_out=1024`, `rows=8*bs`, `ordered=false`); d220's planner was a reimplementation.
This task reproduces the planner with extracted production C++ functions.

## 2. Work to remove / explicit controls

- Remove reliance on d220's hand-modeled `derive_depth`/validation for exposure claims: compile actual
  `SeqState::draft_cap`/`observe`, `plan_drafts`, `pack_drafts`, `allocate_drafts`, `propose_batch`,
  `resolve_drafts`, `run_drafts_budgeted`, `batch_draft_counts`, `ngram_draft`, `apply_external_seed`
  and slot-plan source slices from pinned y20 candidate.
- Remove implicit assumptions about live configuration: report all configurations as counterfactuals.
- Explicitly test: clean stock/no drafting; default H (spec off); H spec on with runtime defaults;
  explicit K3 settings (`HALOMESH_SPEC_MULTI_K=3` alone and with `HALOMESH_SPEC_MAX_ACTIVE=8`,
  plus `HALOMESH_DSPINE2_K=3`); nonadaptive control; valid top-k/temperature greedy/sampled/mixed;
  suffix hit -> miss -> recovery over 15-step and 51-step histories; per-rank batch vs active user
  count; warm-prefix mixed steps; graph combinations (`HIP_GRAPHS`, `CP_GRAPH`, `MULTIRUN_FFN_GRAPHS`,
  `RDMA_ZEROCOPY`, `DSPINE2_BATCH_SAVE`, `MIN_CUM_PROB`).
- Explicitly reject every unreachable/illegal claim in executable negative controls, including invalid
  top-k/temperature, graph constraints, batch shapes, and claimed reachability under no-drafting configs.

## 3. Assumptions

- Counterfactuals are synthetic host scenarios; no live config is inferred.
- Eight active user sessions is distinct from per-rank decode batch size (`bs`): H `run_decode_batch`
  puts all ready decodes in one batch, while `run_mixed_batch` carries one prefill plus all other
  ready decodes; later prefill-ready users can enter smaller decode batches while eight users are active.
  Three ranks each run the same planner call; mixed greedy/sampled temperature splits each rank into
  two `run_drafts_budgeted` groups, so per-rank calls can be 2 while active users are 8.
- `active` in `batch_draft_counts` is the number of decode-attributed slots (`!slot.kind`), not total
  active users or prefill slots. `propose_batch` `next_active` is decodes + prefill_ready.
- Suffix hits (runtime ngram or external seed) set `suffix_hit`, are excluded by `pack_drafts`, and
  can miss/recover on subsequent steps; learned EMA/backoff state evolves only through actual `observe`.
- Valid input sampling means temperature in `[0,2]`, top_k in `[0,129280]`, top_p in `(0,1]`;
  temperature 0 is greedy, temperature >0 sampled. top_k does not alter planner grouping/eligibility.
- Synthetic target completion counts drive actual `observe`; proposal token IDs/Q shapes are synthetic
  fixture payloads only to pass protocol validation. No arithmetic parity or machine speed is claimed.
- Planner source is identical across y20 base/candidate and V/W for the extracted functions; the
  candidate hash is pinned separately. Graph env controls are checked to leave planner call signature
  invariant where source shows no planner use; invalid graph combinations are rejected.

## 4. Hypothesis, rival, falsifier

Hypothesis:
1. Default H (`HALOMESH_SPEC_ENABLED` false) and clean stock/no-drafting controls have zero
   unordered pass1 calls on every step.
2. With H spec enabled and runtime defaults (`adaptive=1, spec_max_active=3, spec_multi_k=2,
   dspine2_k=8`), an engine decode batch with `bs=8` decode-ready sessions never reaches learned
   pass1 because `active=8 > 3` gives `draft_cap=0`; smaller per-rank batches (bs=1..3) do reach it
   on eligible steps, including warm-prefix mixed-step transitions while eight users are active.
3. Explicit `HALOMESH_SPEC_MULTI_K=3` alone does not lift that block; `spec_max_active>=8` with
   `spec_multi_k=3` (K3 active) or `HALOMESH_BATCH_SPEC_ADAPTIVE=0` reaches bs=8 pass1 at depth 3/8;
   `HALOMESH_DSPINE2_K=3` alone still does not lift the default active cap.
4. Valid sampled/greedy/mixed requests reach the same per-session eligibility; mixed temperature
   splits each rank's batch into two calls whose sizes sum to participating non-suffix sessions.
5. Runtime suffix hits exclude hitting sessions from DSpine2 and can recover after misses if EMA/backoff
   and active cap allow; external seed hits are one-step and recover similarly.
6. Graph combinations do not change planner pass1 counts; invalid graph/env combinations are rejected.

Rival: a narrow or alternate runtime path (e.g., `spec_max_active=8` with `multi_k=2`, or a
suffix-hit session, or a single rank) is claimed to make eight-session pass1 reachable; or warm-prefix
mixed steps are conflated with eight simultaneous decode slots. The census must separate these and
report exact conditions.

Falsifier (must abort/fail):
- any pass1 call under clean stock/no-drafting/default H spec-off or an all-suffix-hit step;
- any pass1 call with ks=8 under default adaptive max_active=3 for genuinely non-suffix participants;
- absence of pass1 for any source-legal reachable scenario (nonadaptive, `spec_max_active=8`+K3,
  or per-rank bs<=3 with H spec on) when eligible;
- any suffix-hit session included in a DSpine2 batch;
- any graph mutation changing a planner call signature, or any illegal/unreachable counterfactual
  accepted by the census (non-zero exit required);
- source/pin verification failure before or after run; non-deterministic output between two runs.

## 5. Exactness and independent validation

- C++20, `-O3 -DNDEBUG -Wall -Wextra -Werror -fno-fast-math -ffp-contract=off`, one core/lock,
  no suppressions. Extract actual source line ranges with exact literal checks and pin hashes.
- Counts are exact integers from actual planner functions. Expected outcomes come from source-derived
  conditions and are asserted; no expected values recomputed from the fixture.
- Negative controls must fail (invalid sampling, env ranges, graph constraints, wrong batch sizes,
  suffix/hit claims, default-H claim). Positive controls must pass (nonadaptive reachable, bs<=3
  default spec-on reachable, K3+max_active8 reachable).
- Repeat run and compare byte-identical `results.txt`; verify pinned inputs before and after.
- Independent archived checks (d220/p7/agreement) are claims only; cited by hash, not timed or
  substituted for this artifact. Source pin checks cover V/W/H/G/y20 planner inputs.

## 6. Conditional end-to-end opportunity and counterargument

Only if an allowed deployment arm reaches pass1 at meaningful frequency could y20's fast merge
reduce host merge time on the complete step. Counterargument: default H has spec off; default
adaptive cap blocks bs=8, and suffix hits remove work; any claimed speedup must use the actual
observed path frequency, include warmup/misses/extra calls, and retain native parity. No unmeasured
phase fraction or hardware speed is assumed here; P7/A owns timing.

## 7. Future isolated hardware protocol (not run)

After independent review and separate authorization, build pinned V vs y20 candidate on a dev machine
and measure actual full-step and host merge time/readback/wire bytes/peak memory/parity at the
source-legal shapes and frequencies found here (bs=1..3 default spec-on mixed transitions; bs=8 only
under explicit nonadaptive/max_active/K3 counterfactuals), including suffix misses/recovery and
warm/cold prefixes, with native weights and exact greedy/sampled parity. No target or HIP build here.

## 8. Retention and fallback

Retain only `PLAN.md`, `REPORT.md`, `d247.cpp`, `extract.py`, `run.sh`, `inputs.sha256`,
`results.txt`, and manifest in `work/d247`; generated build directory is removed by `run.sh`.
No engine/tracked/pinned edits. Fallback is stock V/H behavior; if extraction or validation fails,
preserve the concise failure evidence and report the missing input rather than weakening checks.
