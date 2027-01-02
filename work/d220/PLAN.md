# PLAN d220 — Bind the repaired merge to attainable runtime shortlist widths

Destination: `work/d220` only. Lock/core: `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/10 taskset -c 10`.
[Local workflow details omitted.]
Coordinator A is the integration owner and consumer; P7 owns timing.

## 0. Input accessibility (checked at outset)
- `cycle/pinned/y20/manifest.sha256` sha256 = `8d4acbe2ecc0dee8768435ad846d61fd8ce0e0d446a82f07952c72d67cbca1e1`,
  `sha256sum -c --quiet manifest.sha256` rc=0.
- `Q/d179`: files present, `sha256sum -c --quiet manifest.sha256` rc=0. Its `run.sh`
  references `inputs.sha256`, which is **not present** in the delivered `d179` directory;
  d179 outputs are archived claims only and are not re-executed here.
- `Q/y12`: PLAN.md, source.sha256, summary.csv, check.log, mutations.log present; no
  manifest. Its `source.sha256` base dspine2 hash `648462...` equals pinned y20 base and
  V `runtime/src/dspine2.cpp`; its candidate hash `65f119...` differs from y20 candidate
  `32d168...`. y12 is therefore a different candidate/benchmark, not Y20 timing.
- `V = /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/kernels`; `diff -qr V
  cycle/pinned/y20/base` rc=0 (V is the y20 base tree; y20 candidate differs only in
  `runtime/src/dspine2.cpp` and `runtime/tests/test_runtime.cpp`).
- `H = /tmp/hm-delivery-study.CoKUaGGX/review/reference-v8/control-plane`; all sources read
  are present. Missing input reported: d179 `inputs.sha256` (does not block this task).

## 1. Decision, current path and cost
Y20 adds an unordered-only histogram fast path in `dspine2_merge_topk` and TLS/fallback
wipe guards. The only production entry is `dspine2_allgather_topk` (`dspine2.cpp:64`),
called from two sites:
1. `dspine2_spine_hop` (`dspine2.cpp:236`, ordered=true default, `k = kDspine2TopM = 16`,
   `rows = snd_rows = bs * 7`), executed twice per `dspine2_draft_batch` call (stages 1,2).
2. `dspine2_draft_batch` pass 1 (`dspine2.cpp:1987`, ordered=false, `k_cand =
   kDspine2Pass1TopK = 1024`, `rows = batch.rows() = bs * 8`), executed once per
   `dspine2_draft_batch` call.
`Dspine2Batch::rows()` is always `size * 8` (`runtime_internal.hpp:810`), independent of
per-session draft depth. `dspine2_draft_batch` is reached only when the loaded drafter is
DSpine2 (mutually exclusive with DFly at `loader.cpp:2038`), the session's sample flags
bit0 is set (control-plane `HALOMESH_SPEC_ENABLED`, default false), and the draft planner
grants nonzero drafts (`plan_drafts`/`run_drafts_budgeted`, `spec.cpp:1134-1473`).

Current cost under test is only the host merge + gather call table and its bytes; GPU
projection/scoring, RDMA latency, target verification, acceptance, rollback, and client
delivery are outside this task (A integrates with P7 timing). No hardware speed is claimed.

## 2. Work to remove / scope
No engine code is changed. The artifact is a standalone C++20 host call-table generator
that reads pinned source, extracts the production constants/predicates (failing on any
mismatch), enumerates attainable runtime shapes, reports gather bytes/transitions, and
rejects illegal synthetic shapes. No timing harness, no model weights, no HIP build.

## 3. Assumptions
- Source aliases: V = reference-v8/kernels (= y20 base), H = reference-v8/control-plane,
  Y20 = cycle/pinned/y20/candidate.
- `head_rows` (per-rank pass-1 head width) and `core_local_rows` are model-index inputs,
  not source constants. Production `k_dspine2_topk_local` pads sentinel rows only when
  `n_local < k` (`runtime_ops.hip:4094,4129-4131`), so both `head_rows >= 1024` and
  `< 1024` classes are reported; no default is guessed.
- "depth" = per-session granted draft count from the runtime planner (`DraftBatch` slot
  `count`, 0..8). H `DraftNode.depth`/EcoSpec is checked separately: `eco_spec_select` has
  no live backend caller in H (only definition/tests) and does not reach `dspine2.cpp`.
- Unequal levels = unequal per-session depths in the same batch (source allocator and
  grouping preserve per-slot counts; DSpine2Batch rows still pad each slot to 8 rows).

## 4. Hypothesis, counterargument, falsifier
Hypothesis: Y20's fast path is reachable at runtime only for the unordered pass-1 merge
at fixed `k_per_rank = k_out = 1024`, `rows = 8*bs` (bs=1..16); ordered spine merges are
always generic (`k=16`, `rows=7*bs`); narrow y12-style shortlist widths (e.g. k_out 128..512)
are not runtime-attainable; per-row exceptional inputs (sentinel/high-id/nonfinite/subnormal)
cause fast->generic->fast transitions.
Counterargument: if runtime had a knob or another caller changing `k_cand`/`k_out` or
ordered flag, narrow widths could be reachable; if `k_out=1024` fast path gives no host
saving at full width, reachability alone gives no ~0.35ms scope.
Falsifier (must make the artifact fail): a production call with different
`k_per_rank/k_out/rows` than the extracted sites, an ordered call entering the fast path,
a fast-eligible unordered call that never enters the fast function, a narrow k_out reaching
Y20, or the generator accepting any listed illegal synthetic shape. If the claimed
~0.35ms path requires unreachable widths/ordered path or full-width fast path has no scope,
disposition is REJECT (reachability evidence still delivered to A/P7).

## 5. Exactness, validation, negative controls
- Source pin: `sha256sum -c` on y20 manifest and our `inputs.sha256` before and after.
- Generator aborts on any missing/changed source line, constant, env default/range, or
  call-site argument.
- Exact arithmetic only (integer bytes/rows/counts); no floating-point performance claim.
- Built-in negative controls must fail: invalid sessions (0, >256), negative/depth>8,
  depth>planner cap for profile, k_per_rank>1024, k_out>1024, k_out>=3*k_per_rank,
  k_out<=64 fast request, ordered fast request, rows=0, rows not 8*bs for unordered /
  not 7*bs for ordered, cp_graph with hip_graphs=0, both dspine2+dfly loaded,
  spec_multi_k>8, temperature outside [0,2], top_k>129280, top_p outside (0,1].
- Controls: unchanged base/V and strongest relevant competitor (y12 candidate different
  hash) are not conflated; both ordered/unordered call sites and both finite/exceptional
  input classes are included.

## 6. Conditional end-to-end opportunity and counterargument
Only if the reachable production call table shows a path whose host merge cost matters on
the P7 critical path, and full-width k=1024 fast path is faster than generic on the same
bytes, could Y20 matter end-to-end. Counterargument: y12's large gains were at narrow
depth (depth 8/full-width ratio ~1.0 in y12 summary), and runtime fixes k=1024; therefore
a ~0.35ms claim must be checked against reachable widths, not synthetic narrow ones.

## 7. Future isolated hardware protocol (not run)
After independent review and separate authorization: pinned V vs Y20 candidate on dev
build, same model/native weights, S=1/2/4/8 decode batches with real head geometry, measure
complete step elapsed time, host merge/gather phase, bytes, transitions, and parity; no
hardware run in this task.

## 8. Retention and fallback
Retain source, results, hashes and report in `work/d220`. No engine change; fallback is
unchanged V/base. All generated binaries removed by `run.sh`; only text artifacts remain.
