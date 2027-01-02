# B08 — learned draft counts under concurrency: path, cliff, and a cliff-free planner

Scope: `../reference-v8/kernels` and `../reference-wave8` only. Nothing outside `work/b08` was
written; no cluster, service, network, HIP or Cargo build was used. Every number below is a
**count of draft opportunities and rows produced by the real planner code on a CPU**, never a
speed measurement.

## 1. Answer

- All three decoder architectures (DSpark, DFly2, DSpine2) share **one** learned-draft path, and
  it contains a hard concurrency cliff: with source defaults, **every** stream gets **zero**
  learned drafts as soon as more than `spec_max_active = 3` streams are active
  (`runtime_internal.hpp:665`). A lone user gets 5 (DSpark/DFly2) or 8 (DSpine2) drafts per step.
- The cliff is a **policy**, not a capacity wall: 576 verification rows admit `N*(1+k) <= 576`,
  i.e. `k >= 1` for up to 256 concurrent slots and `k >= 8` for up to 63. The trace confirms the
  real allocator would have had 568 spare rows at S8 and granted none.
- A deterministic alternate planner (per-stream credits + rotation) removes the cliff **without
  touching target precision, output or the verification code**: at S8 it grants 961 learned drafts
  over 95 speculative steps (default: 0) with worst per-stream starvation of 3 steps (default: 95),
  Jain fairness 0.986, and every capacity/frozen-plan invariant still enforced by shipped code.
- Cost side, stated plainly: for DFly2 and DSpine2 the drafter works on a **fixed block per slot**
  (6 and 8 rows), so granting 1-2 drafts to 8 streams costs 5,922 drafter rows for 961 drafts
  (DSpark, which scales with the count, costs 961 rows for the same 961 drafts). Whether that pays
  off is a hardware question this host cannot answer.

## 2. What actually determines learned draft counts

Production path (identical in both references; the planner files are byte-identical between
`reference-wave8` and `reference-v8`, only Engram code differs):

1. `forward.cpp:3350-3358` builds one `DraftRequest` per emitted decode row (and per finishing
   prefill) and calls `propose_batch(e, {requests,pending}, next_active, plan.step_id)` where
   `next_active = decodes + prefill_ready` (`forward.cpp:3035`).
2. `propose_batch` -> `plan_drafts` (`spec.cpp:1134`) resets each stream, then
   `k = min(remaining, draft_cap(active, adaptive, spec_max_active, spec_multi_k), drafter_k)`
   (`spec.cpp:1179`), `allocate_drafts` (`spec.cpp:1096`) shares `kSpecBatchRows - max(active,
   requests)`, and `pack_drafts` (`spec.cpp:1119`) packs only non-suffix slots with `granted > 0`.
3. `SeqState::draft_cap` (`runtime_internal.hpp:657`) is the policy: lone user -> `kSpecMaxDrafts`
   (512, later clamped by the drafter's own k); `active <= spec_max_active` -> `min(8, multi_k)`
   with an EMA band (1 below 1.75, 2 up to 2.3, else `min(limit, max(2, 2*ema))`);
   **`active > spec_max_active` -> 0**; backed-off streams get one probe draft every 4 steps.
4. With `suffix_limit != 0` (default 128) the offer is deferred: `plan_drafts` only records
   `offer{step, anchor, k, sp}`. `batch_draft_counts` (`engine.cpp:1688`) then re-decides at
   verification time with `active` = decode slots of the *incoming* batch:
   `min(available_drafts(), draft_cap(...))` -> `spec_verify_plan` (`spec.cpp:202`) ->
   `allocate_drafts(kSpecBatchRows - prefill - decodes)`.
5. `resolve_drafts` (`spec.cpp:1228`) runs the drafter against the frozen plan and enforces
   `pending_draft_count == granted` (DSpark/DFly2) or `1 <= count <= max_allowed` (DSpine2).

Per architecture the only differences are the drafter cap and the group limits:

| architecture | lone-user cap | group | concurrency-dependent cutoff |
|---|---|---|---|
| DSpark (MTP) | `dspark_k = 5` | 64 slots, work = granted rows | none |
| DFly2 | `kDflyRows-1 = 5` | 16 slots, greedy then sampled, work = 6 rows/slot | none |
| DSpine2 | `dspine2_k = 8` | 16 slots, work = 8 rows/slot + tail steps | `dspine2_stream_min_cum_prob` (`dspine2.cpp:441`) raises the early-stop threshold with active streams: 0.300 (1) -> 0.398 (2) -> 0.442 (3) -> 0.464 (4) -> 0.481 (8 and 16) |

Two more concurrency effects found in the same path:

- `active` is **not** the same at the two stages. The offer stage counts `decodes + prefill_ready`
  of the previous step; the verify stage counts decode slots of the new batch. A single user with
  one finishing prefill therefore drops from 8 drafts to 2, and three decoders plus one finishing
  prefill switch learned drafting off entirely.
- A mixed batch **without** the prefill-ring flag makes `batch_draft_counts` return before
  allocating (`engine.cpp:1699-1706`), so any step that carries a prefill loses engine-side
  speculation for that step. With the ring flag the trace keeps speculating (S8 stagger: 18
  speculative steps with the ring, 15 without).

## 3. S8 versus a lone user (single step, source defaults)

Counts are learned drafts granted / verification rows. Eager and deferred give the same counts;
the deferred path additionally resolves them against the frozen plan.

| sessions | DSpark | DFly2 | DSpine2 | alternate planner (any arch) |
|---|---|---|---|---|
| 1 | 5 / 6 | 5 / 6 | 8 / 9 | unchanged (5, 5, 8) |
| 2 | 4 / 6 | 4 / 6 | 4 / 6 | unchanged |
| 3 | 6 / 9 | 6 / 9 | 6 / 9 | unchanged |
| 4 | **0** / 4 | **0** / 4 | **0** / 4 | 8 / 12 |
| 8 | **0** / 8 | **0** / 8 | **0** / 8 | 16 / 24 |
| 16 | **0** / 16 | **0** / 16 | **0** / 16 | 32 / 48 |

Closed loop, 96 steps, synthetic acceptance p = 0.6 (drives `observe()` only):

| scenario (DSpine2) | spec steps | learned drafts | drafter rows | min/stream | worst zero run | Jain |
|---|---|---|---|---|---|---|
| steady-1 default | 95 | 760 | 760 | 760 | 0 | 1.000 |
| steady-2 default | 95 | 255 | 1,454 | 119 | 3 | 0.996 |
| steady-3 default | 95 | 371 | 2,016 | 116 | 3 | 0.995 |
| steady-4 default | **0** | **0** | 0 | 0 | **95** | 0.000 |
| steady-8 default | **0** | **0** | 0 | 0 | **95** | 0.000 |
| steady-16 default | **0** | **0** | 0 | 0 | **95** | 0.000 |
| steady-4 alternate | 95 | 518 | 2,968 | 116 | 3 | 0.991 |
| steady-8 alternate | 95 | 961 | 5,922 | 100 | 3 | 0.986 |
| steady-16 alternate | 95 | 1,873 | 11,574 | 79 | 3 | 0.973 |
| steady-8 always-on (`adaptive=0`) | 95 | 4,560 | 11,400 | 570 | 0 | 1.000 |
| steady-8 configured `max_active=8` | 95 | 961 | 5,922 | 100 | 3 | 0.986 |
| stagger-8 default (128 steps) | 15 | 89 | 240 | 0 | 110 | 0.249 |
| stagger-8 alternate (128 steps) | 120 | 1,064 | 6,402 | 98 | 7 | 0.958 |

`min/stream` is the least-learned-drafts any stream received; `worst zero run` is the longest run
of consecutive eligible steps with no learned draft. Slowest-stream opportunities (the stream with
the fewest model-emitted tokens) track `min/stream` closely, e.g. 100 of 961 at S8 alternate.

## 4. Source defaults versus configured variants

Source defaults (`runtime_internal.hpp:1515-1530`): `suffix_limit=128`, `suffix_min=4`,
`dspark_k=5`, `dspine2_k=8`, `spec_max_active=3`, `spec_multi_k=2`, `adaptive=true`.
Everything else in this report is a *named variant*, run explicitly:

- `multi_k=3` ("k3-multik"): no effect at 8 sessions, because the cliff fires first.
- `max_active=8`: restores S8 (961 drafts) but is a fixed guess; at 16 sessions it is off again.
- `dspine2_k=3`: only changes the lone-user cap (8 -> 3); irrelevant at 8 sessions.
- `adaptive=0` (always-on): 4,560 drafts at S8, 11,400 drafter rows, no backoff and no cliff.
- `suffix_limit=0` (eager): same counts, but the drafter runs before the verification decision,
  so some produced drafts are never verified (S8 alternate DSpark: 971 produced, 961 verified).
  The deferred path produced exactly what it verified in every scenario measured.

The archived client label **"K3" is not documented in either reference**; I did not assume what it
means. If it was `HALOMESH_SPEC_MULTI_K=3`, it cannot have changed S8 behaviour, because the cliff
is upstream of `multi_k`. Separately, `runtime/PERF_LEDGER.md` records a *historical* policy
("four to seven slots can use one draft above the acceptance threshold; at eight or more slots only
suffix matches propose drafts") that the current source no longer implements: today's source is
stricter (zero learned drafts from four slots upward). Historical behaviour is not source behaviour.

## 5. The alternate planner

Policy object (`src/b08_policy.cpp`), no engine edits:

- It only fills the hole the cliff leaves. For every stream where the source would grant > 0 it
  changes nothing; for a stream the source refused *only* because `active > spec_max_active` it
  proposes `min(ema_band, min(8, multi_k), drafter_k, remaining)` and, at the verify stage,
  `min(..., available_drafts())`. Backed-off streams keep the source's probe behaviour, and a
  stream with a suffix hit gets no learned drafts (the suffix already covers it).
- Ordering is credits first (a stream that was eligible and got nothing banks credit, capped at 8,
  and spends it when it is served), then a rotation cursor, then plan order. Deterministic.
- Capacity is never decided by the policy. Every proposal is re-run through the **real**
  `allocate_drafts` (`source` callback) and kept only if the stream gains a draft **and no other**
  **stream loses one**. That gives two hard properties, both checked every step:
  (i) `sum(granted) <= budget` for the frozen plan, because the shipped allocator enforces it, and
  (ii) **dominance**: no stream ever receives fewer learned drafts than the source plan would have
  given it in the same state. The policy's own counter reports `dominance_violations=0` in all 48
  alternate scenarios (`policy:` lines in `build_alt/all_alt.out`).
- The patch that makes the policy reachable is 17 added lines in a private scratch copy
  (`make_scratch.sh`, diffs in `build/patch_*.diff`): a `seq` pointer on `DraftQuota`, a wrapper
  that runs the verbatim source allocator and then the policy, zero-limit quotas so cliff-hole
  streams stay visible, and one guard so an all-zero batch is still allocated when the policy has
  a candidate. With the policy disabled the patched binary reproduces the reference binary
  **byte for byte** on every source-arm line (probe and closed loop).

## 6. What this does not establish

- No throughput, latency or TTFT claim. `model_emit` in the artifacts is a synthetic acceptance
  process used only to drive the real `observe()`; it is not a measurement of anything.
- Device paths are not executed: every HIP entry point in the host build is a loud trap, and the
  drafter itself is a host stand-in that fills deterministic tokens and models the DSpine2 early
  stop with a fixed drafter confidence (0.9) applied to the **real** threshold function.
- The DSpine2 group/budget arithmetic (`run_drafts_budgeted` + `dspine2_draft_batch::finish_hybrid`)
  is mirrored in the harness, because the real function cannot run without a device; the real
  `dspine2_hybrid_suffix_extend` runs on top of the mirror, and `resolve_drafts`' own frozen-plan
  checks still run afterwards.
- The trace is not a proof that the cliff is wrong. It shows the cliff is not forced by capacity
  and quantifies the extra drafter rows and cutoffs a cliff-free policy would cost.

## 7. Controls

- Fidelity: source-arm output identical between the reference build and the patched build
  (probe and closed loop).
- Negative controls (all pass, `run.sh ... controls`): a well-formed plan is accepted; a 600-row
  plan and a 600-row single slot are rejected by the real `valid_spec_batch`; an accepted plan
  survives `plan_build_words -> plan_parse_words`; a drafter that returns fewer drafts than the
  frozen plan promised is rejected with `HM_ENGINE_E_PROTOCOL`, and the same plan resolves when
  the drafter is exact.
- Causality: the scorer is never called before the plan is frozen (`scorer_before_freeze = 0` in
  every run); planners read only state from previous steps.
- Adversarial histories (no history, shorter than `suffix_min + 6`, `begin == end` as after a cold
  prefix restore, all-zero tokens, mixed across streams): no crash, no out-of-range draft token,
  all invariants hold.
- Invariants checked per step: row totals, `kSpecMaxRows`, `valid_spec_batch`, wire round trip,
  `resolve_drafts` status, and post-resolution row bounds. Reference run 39,969 checks, 0 failures;
  alternate run 82,587 checks, 0 failures.

## 8. Falsifiable conditions for a 3x or better end-to-end gain

The cliff removal is worth 3x at S8 only if all of the following hold on hardware; each is
measurable and each can kill the claim:

1. Mean accepted drafts per stream per step at `k = 1..2` is at least 0.5 (otherwise the extra
   drafter rows buy nothing).
2. The added drafter work (5,922 rows per 95 steps at S8 for DSpine2, 961 for DSpark) costs less
   than the target-pass time it saves; for DFly2/DSpine2 this is the fixed 6/8-row block per slot.
3. Verification of 24 rows instead of 8 at S8 does not dominate the step (the 576-row budget is not
   the binding constraint, but the target pass is).
4. The slowest stream's floor is not already limited by something else (queueing, prefill).

[Local workflow details omitted.]

The mechanism is architecture-independent: it is a per-stream limit policy, not a kernel change.
It applies to any drafter that shares one row budget, including a future MTP/DSpark-only build.
Smallest next implementation on the engine side: replace the `active > max_active -> 0` line with
a call into a policy that returns `min(ema_band, limit, drafter_k, remaining)` for healthy streams,
keep the existing `allocate_drafts` as the only capacity arbiter, and add the same dominance
assertion the trace uses. That is a five-line change plus one test; the trace in `work/b08` is the
regression harness for it.

## 10. Flags for other lanes

- B01 (concurrency): the two stages use different `active` (offer counts finishing prefills,
  verify counts decode slots). Any S8 measurement should state which one it exercised.
- B01/F01: a mixed batch without the prefill-ring flag silently drops engine-side speculation for
  that step.
- F01: `share_prefix` sets `history.begin = history.end = token_end - tail.size()` from checkpoint
  data; if a restored checkpoint ever had `tail.size() > token_end` the subtraction would wrap.
  I did not find a path that produces such a checkpoint, but the guard is worth a look.
- C01: the deferred path produced exactly what it verified; the eager path produced ~1% more
  drafter rows than it verified. Worth measuring on hardware.

## 11. Reproduce

```sh
cd work/b08
bash make_scratch.sh                 # private patched copy + diffs in build/patch_*.diff
bash build.sh && bash build_alt.sh   # verifies pinned source hashes first
bash run.sh build/b08_trace all              # reference behaviour
bash run.sh build_alt/b08_trace_alt all      # alternate planner + source arm
bash run.sh build/b08_trace controls         # negative controls
```

Artifacts: `build/all_ref.out`, `build_alt/all_alt.out`, `build/binary.sha256`, `pins.sha256`.
Binaries: `build/b08_trace`, `build_alt/b08_trace_alt` (host, no HIP, one job on core 9, 800 MiB
address-space cap, 16 MiB file cap).
