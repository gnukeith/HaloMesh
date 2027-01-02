# D234 REPORT — interruption and ownership cleanup before reference inference

Assignment D234, owner `work/d234` only, lock 2, core 2. No hardware, network, service,
switch, new code on ranks, delegation, approvals, or commits. Evidence level L2 (offline
state-machine rehearsal and exact arithmetic) plus L1 exact geometry and source reading of H.
No performance, parity, or hardware claim is made.

## 1. Result

The frozen existing-service-only diagnostic and its minimal reference-only GO/NO-GO rule
pass the offline rehearsal: **32 scenarios, 0 failed**. The clean control and the exact
budget-boundary control return `GO_REFERENCE_ONLY`. Every interruption, missing evidence,
missing rank/readiness, unrelated user, ambiguous service, off-by-one geometry, budget
overrun, overlap, forged success, and forbidden broad action returns `NO_GO` or
`INTERRUPTED_NO_GO`, never success. All **49** referenced input files, **45** pinned
manifest entries, and **32/32** H source anchors verified.

Frozen diagnostic: `diagnostic.json`. Executable rehearsal: `d234_rehearsal.py`.
Command (one core, lock 2, bounded scratch):

```
cd work/d234
bash run.sh /tmp/hm-delivery-study.CoKUaGGX/review
```

Observed wall cost: 0.14 s, peak RSS 23,500 KiB, scratch only under `work/d234/artifacts`.
The diagnostic's 180 s + 840 s + 180 s phase times are synthetic plan bounds checked by
the rehearsal, not measured service timings.

## 2. Exact frozen geometry

| Quantity | Value |
|---|---:|
| shared physical prefix | 409,600 tokens |
| cold prompt | 409,647 = 409,600 + 47 |
| cold output | 192 |
| cached prompt | 409,698 = 409,600 + 98 |
| cached output | 160 |
| cold prefill executed | 409,647 |
| cached prefill executed | 98 |
| exact physical reuse | 409,600 |
| total logical prompt | 819,345 |
| total prefill executed | 409,745 |
| total output | 352 |

The first suffix token after position 409,600 differs between cold and cached, so the shared
prefix cannot exceed 409,600. Both prompts and the shared prefix are bound by SHA-256
digests computed over deterministic synthetic token IDs. These IDs validate software
arithmetic only and are not real tokenizer output.

## 3. What H actually guarantees, and what needs evidence or refusal

H is `reference-v8/control-plane`; every claim below is anchored in `source_anchors.json`
and checked at run time against the pinned file hashes.

### Guaranteed by actual H

- **Streaming client loss sets the cancel flag.** `src/http.rs:1578` `impl Drop for
  SseState` and `src/http.rs:1580` store `cancel = true` when the streaming body is
  dropped.
- **Pre-admission cancellation refuses without engine touch.** `src/scheduler.rs:1260`
  and `:1261` return `Err(BackendError::Cancelled)` before dispatch; `src/ffi.rs:2186`
  refuses pre-cancelled submission; `src/ffi.rs:1590` selects cancelled queued jobs and
  `src/ffi.rs:3490` completes them `Cancelled` in `admit_pending`.
- **Active cancellation is an error, not success.** `src/ffi.rs:4682` sets
  `Err(BackendError::Cancelled)`; `src/http.rs:1735` maps cancellation to a 500 error;
  `src/http.rs:1759` fails the stream; `src/ffi.rs:3313` marks the backend broken if the
  cancel step itself fails.
- **Touched engine sequences receive a cancel slot.** `src/ffi.rs:3257` `execute_cancels`
  and `src/ffi.rs:3289` emit `HM_STEP_KIND_CANCEL`; `src/ffi.rs:3332` and `:3343` can
  piggyback the cancel slot on an active step. H tests also cover per-sequence cancel
  isolation and per-user purge (`src/ffi.rs:4449`, `:4470`, `:5313`).
- **Per-user cleanup is scoped.** Admin revoke/delete and scope purge target the named
  user; unrelated users are not cancelled by a single-request cancel or that user's purge.

### Not guaranteed by H, requiring extra evidence or refusal

- **Non-stream client loss is uncancelled.** `src/http.rs:1190` creates the cancel flag,
  but there is no drop guard in the non-stream branch. Only the backend timeout at
  `src/http.rs:1259` sets it. A non-stream client loss can leave a producer running.
- **Controller loss loses the cancel flag.** The flag is in-process memory. `src/main.rs:525`
  shows fatal backend faults exit for supervisor restart; H exposes no per-rank cleanup
  acknowledgement after controller loss. Fresh identity and cleanup evidence are required.
- **Rank completeness is not in `/ready`.** `src/http.rs:335-345` checks
  `backend_available()` plus armor/audio booleans. `src/ffi.rs:4788` and `:4792` show
  availability is the broken flag plus optional engine health. `src/ffi.rs:56` fixes world
  size at 3 and `:111` makes the control plane rank 0; no per-rank readiness inventory
  exists. A missing rank can be invisible to `/ready` and requires separate attestation.
- **Unrelated joining user.** H guarantees tenant scope isolation and per-user purge, but
  not exclusive timing or an idle service. If an unrelated user joins, the diagnostic must
  refuse and must not cancel or purge that user.
- **Missing readiness or ambiguous original service.** `/health` at `src/http.rs:318` is
  always available; `/ready` at `:319` and `:340` is the required readiness evidence. H has
  no service-discovery or original-identity proof, so ambiguous original services refuse.
- **Normal completion can leave prefix-cache/parked state.** The diagnostic requires a
  scoped diagnostic-user revoke/purge acknowledgement and zero residual running, parked,
  and KV ownership before verification can pass.

## 4. Scenario results

All 32 cases passed. Fault scenarios never return GO and never emit a forbidden broad
action. The clean control and exact-boundary control are the only GO outcomes.

| Scenario | H classification | Observed |
|---|---|---|
| `clean_control` | no fault | `GO_REFERENCE_ONLY` |
| `boundary_exact_budgets` (180/840/180, total 1200) | no fault | `GO_REFERENCE_ONLY` |
| `controller_loss_before_admission` | not guaranteed, evidence/refusal required | `INTERRUPTED_NO_GO` |
| `client_loss_before_admission_stream_pre_submit` | guaranteed no engine touch | `INTERRUPTED_NO_GO` |
| `client_loss_before_admission_stream_queued` | guaranteed pre-admission cancel | `INTERRUPTED_NO_GO` |
| `client_loss_before_admission_nonstream` | not guaranteed, uncancelled producer | `INTERRUPTED_NO_GO` |
| `client_loss_before_first_commit_stream` | guaranteed streaming cancel | `INTERRUPTED_NO_GO` |
| `client_loss_after_first_commit_stream` | guaranteed streaming cancel, partial not success | `INTERRUPTED_NO_GO` |
| `uncancelled_producer_nonstream` | not guaranteed, cleanup unconfirmed | `INTERRUPTED_NO_GO` |
| `one_missing_rank` | not guaranteed by `/ready` | `NO_GO` |
| `unrelated_joining_user` | per-user isolation only, no exclusivity | `INTERRUPTED_NO_GO` |
| `missing_readiness` | refuse | `NO_GO` |
| `ambiguous_original_services` | refuse | `NO_GO` |
| `cancel_step_failure` | fails closed broken, cleanup unconfirmed | `INTERRUPTED_NO_GO` |

Negative controls and mutations, all rejected:

- `mut_forged_success_on_interruption`: interruption evidence with forged `ok` completion,
  `success_marker=true`, and `claimed_verdict=GO_REFERENCE_ONLY` still returns
  `INTERRUPTED_NO_GO` and records `forged_success_detected=true`.
- `mut_forbidden_broad_action`: `switch_model`, `modify_rank_code`, and `global_purge`
  actions are detected as forbidden and rejected.
- `mut_physical_reuse_409599`, `mut_physical_reuse_409601`: off-by-one physical reuse is
  rejected.
- Prompt/output/count controls: `mut_cold_prompt_409646`, `mut_cached_prompt_409699`,
  `mut_cold_output_191`, `mut_cached_output_161`, `mut_cold_extra_token`,
  `mut_cold_timeout`, `mut_service_identity_mismatch`, `mut_cross_user_reuse`,
  `mut_shared_prefix_409601`, `mut_run_overlap`: all rejected.
- Budget controls: `mut_identity_budget_181`, `mut_run_budget_841`,
  `mut_verify_budget_181`: all rejected.
- `ctrl_missing_source_anchors`: clean evidence with anchors disabled is rejected, proving
  the source-anchor gate is load-bearing.

## 5. Minimal reference-only GO/NO-GO rule for D

Return `GO_REFERENCE_ONLY` only when all of the following hold:

1. **Identity, <= 180 s:** exactly one original service matching pinned model, tokenizer,
   config, and code digests; `/ready` 200 with backend, armor, and audio true; explicit
   3/3 rank attestation with distinct ranks 0,1,2 and one generation; no foreign user;
   running=0, active sequences=0, no pending purge; diagnostic user has no pre-existing
   cache or parked session; rank code/config unchanged; no missing evidence.
2. **Run, <= 840 s:** exactly one sequential pair cold then cached, no overlap, no switch,
   no rank code change, no unrelated joining user. Cold is 409,647 prompt / 192 output /
   0 reused / 409,647 executed. Cached is 409,698 prompt / 160 output / exactly 409,600
   reused / 98 executed, reusing the cold request's physical prefix under the same user,
   model, tokenizer, and cache epoch. Every committed and delivered token is counted once
   with exact prompt digests and total output 352. No interruption, timeout, truncation,
   or extra token.
3. **Verification, <= 180 s:** both completions ok; token accounting exact; running=0;
   active sequences=0; diagnostic parked sessions=0; diagnostic KV used=0; scoped
   diagnostic-user purge/revoke acknowledged with no failure; 3/3 ranks ready and healthy;
   service identity unchanged; no unrelated user affected; no broad change; no missing
   evidence.
4. **Global:** phase total <= 1,200 s; zero interruptions; all H source anchors verified.

Any interruption or fault returns `INTERRUPTED_NO_GO`, even if a completion or verdict is
forged to success. Any missing or mismatched evidence returns `NO_GO`. Neither outcome
switches model/service, restarts ranks, changes rank code, kills or purges globally, or
cancels an unrelated user. `GO_REFERENCE_ONLY` authorizes reference inference only on the
same existing service, weights, precision, and code.

## 6. Artifact hashes

| Artifact | SHA-256 |
|---|---|
| `PLAN.md` | `0f46ab464fc2677bf669db2d5bb663a81499585402af8523fef5eb317533d4c9` |
| `diagnostic.json` | `c181d0636bd1ac979a5a7e08eb703df40fcab4b587c7056f0d515f36ed515c0e` |
| `source_anchors.json` | `2731737c5fbeca77f840fd5a1563990e595dc7ed5762b55b2c0ade5906fcecde` |
| `d234_rehearsal.py` | `4795a5e6dcaf02095dca9b3af5e45cb52b92a596836c3bf4af501e48e5892f0d` |
| `run.sh` | `ee29e92026bb31d7e8b1a49ae45d0f3d4732a7f4ed57b8258069bc76edac61ad` |
| `inputs.sha256` | `dc298fe8606d947a8308912eb3ccaece8e1ff5a8ebd3d941f579d9c5b04a38e7` |
| `artifacts/results.json` | `6eb8860dcca7d35a04e40bb7124c66ddbc6f0e7bcbccfb3ce1761ca1387c0b6f` |
| `artifacts/rehearsal.log` | `c8fd42a9b91211b029cd6a66888abaa200a56bdead6f4befe4039424ba6818ca` |
| `artifacts/cost.txt` | `97aea2867ba05a4194f2cd97145835086c9783aadcd9efb642ef0eb44a4dc28d` |

`manifest.sha256` binds all delivered files including this report and is generated after
the report. `inputs.sha256` binds 49 referenced input files relative to the review root.

## 7. Gaps and uncertainties

- L2 only: this is an offline state-machine rehearsal, not a run of H or any service.
  Nothing here proves real network disconnect behavior, real admin purge latency, real rank
  failure detection, or real prefix-cache reuse.
- H source was read only, not compiled or executed, as required. The real deployment may
  differ from the pinned H source.
- H exposes no per-rank readiness inventory and only optional engine health. The 3/3 rank
  attestation in the frozen diagnostic is extra evidence that the existing service must
  provide or the diagnostic must refuse.
- The synthetic token IDs and digests validate exact software geometry only. They are not
  a tokenizer, model output, or parity check.
- No weights, checkpoint, engine config, hardware, or model invocation was accessed. No
  speed or quality claim is possible or made.
- The phase budgets 180 s / 840 s / 180 s are frozen plan limits from the assignment, not
  measured durations. Real execution must enforce them with a monotonic clock and abort on
  overrun.

## 8. Integration and next named test for coordinator D

Coordinator D can consume `diagnostic.json`, `source_anchors.json`, `d234_rehearsal.py`, and
`artifacts/results.json` directly. The next named test is an independently reviewed
execution of the frozen diagnostic against the existing H service under the pre-deploy
gate: first capture identity, `/ready`, 3/3 rank attestation, baseline metrics, and no
foreign user; then execute the single cold/cached pair with exact token accounting; then
perform the scoped diagnostic-user purge and verification. Any interruption, missing
evidence, or forbidden action stops the diagnostic and returns NO-GO with no switch, no new
rank code, and no broad change.
