# REPORT.md — F1 comparison intake (work/mf1)

Lane F01 correctness. Private development research in an isolated worktree. Nothing was
committed, no engine file was edited, no upstream code was executed, and no hardware,
service, network, model file or real log was touched.

## Result

The intake and comparison interface exist, run, and discriminate: 50 controls pass, and
each guard was shown to turn red when removed. The historical question stays open and is
now stated precisely: with only the aggregate facts in the packet, the intake returns
MISSING_DATA and names the nine evidence classes that are absent, so no stage and no cause
can be attributed to the stock disagreement at cold 165 or cached 120.

## Decision this artifact supports

Whether a first divergence between two arms is real, and at which stage it is first
observed, on a verified identical prior prefix. It does not support any statement about
why the archived stock run diverged.

## Command

    bash work/mf1/run.sh

Runs under the assigned core and lock, with ulimit -c 0 -f 16384,
PYTHONDONTWRITEBYTECODE=1 and TMPDIR set to work/mf1/out. Exit code 0 means every control
and every host binding passed.

## Core results

| case | verdict |
|---|---|
| cold 165 (synthetic pair) | FIRST_MISMATCH, ordinal 165, stage target, stages differing target and delivery, identical prior identity through 165 |
| cached 120 (synthetic pair) | FIRST_MISMATCH, ordinal 120, stage target |
| 864 equal positions | NO_DIVERGENCE over 864 compared ordinals |
| decision-stage case | FIRST_MISMATCH, ordinal 40, stage decision |
| delivery-stage case | FIRST_MISMATCH, ordinal 60, stage delivery |
| label base shifted by one | REJECTED OFF_BY_ONE, offset -1 |
| different prompt, identical tokens | REJECTED DIFFERENT_PREFIX |
| state control dropped | REJECTED MISSING_STATE_CONTROL |
| target token dropped | REJECTED MISSING_DATA |
| cold arm paired with cached arm | REJECTED STATE_CONTROL_MISMATCH |
| temperature 0.7 under greedy | REJECTED MODE_CONTROL_MISMATCH |
| corrupted prior digest | REJECTED RECORDER_INCONSISTENT |
| dropped ordinal | REJECTED ORDINAL_GAP |
| duplicated commit | REJECTED DUPLICATE_COMMIT |
| token recorded without logits | REJECTED MISSING_DATA |
| sampled law without distributions | REJECTED MISSING_DATA |
| seeded replay, equal rng | NO_DIVERGENCE |
| seeded replay, different rng seed | REJECTED MODE_CONTROL_MISMATCH |
| aggregate facts only | REJECTED MISSING_DATA with nine named gaps |

Guards proven load-bearing: removing offset detection turns the shifted pair into a
MISSING_DATA rejection; removing the state control turns a cold-versus-cached pair into
NO_DIVERGENCE; removing intake validation turns a duplicated commit into NO_DIVERGENCE and
a corrupted digest into DIFFERENT_PREFIX. Repairing only the prior digests of a
different-prefix pair moves the verdict to STATE_CONTROL_MISMATCH, which shows the prior
guard and the state guard read different fields. The causal-vocabulary guard raises on a
deliberately causal sentence.

## Host binding

All 22 tap anchors resolve in both assigned trees, for example HeadProjection::load at
V forward.cpp:2270 and W forward.cpp:2205, sample_row at V:550 and W:485,
greedy_verify_picks at V:527 and W:462, TokenSink::emit at V:2732 and W:2667,
find_prefix at V prefix.cpp:704 and W:700, and the opt-in gate
HALOMESH_DECODE_TELEMETRY at V engine.cpp:1166 and W:1081. Full list in
out/tap_binding.json.

## Negative results

1. The assigned patch frontier-review/init-logits.patch does not apply cleanly to either
   assigned tree. Hunk 1 matches by content at offset -97 in V and -162 in W, hunk 3 at
   -214 in V and -279 in W, and hunk 2 matches only 2 of its 7 pre-image lines because its
   context requires a step_profile::StageScope line that exists in neither tree.
2. step_profile and StageScope appear nowhere in V or W, so the profiling hook that patch
   assumes is not available in either assigned revision.
3. The existing decode telemetry fires on step_counter % 256, which cannot support a
   first-divergence comparison; a paired recorder must record every compared ordinal.
4. The host TokenHistory is a 65536-entry ring, so a 409600-token history cannot be
   reconstructed from host state. Prior identity must be carried as a running chain digest
   recorded at ingest.
5. The synthetic replay establishes nothing about the archived runs. Its stage assignment
   is a property of the construction.

## Hypothesis and rival

H: the archived stock disagreement is a genuine first divergence on an identical prior
prefix. Rival: it is an artifact of label offset, a different prompt, a cold-versus-cached
pairing, or a recorder gap. The intake discriminates these once a paired run exists; with
the present packet it can only report that the evidence is absent.

## Conditions for total improvement

The artifact becomes useful only when a paired run records the fields in INTERFACE.md and
tap_plan.json. No throughput, latency or speed claim is made or measurable here, and the
four-dimensional performance contract is untouched.

## Overhead and limits

Comparison is linear in compared ordinals with a bounded offset window (|s| <= 8, confirm
3). Arms are materialised in memory, which suits the packet's aggregate checks and the
bounded synthetic cases (at most 864 ordinals). A full 409600-ordinal paired run would
exceed the memory limit in this form and needs a streaming variant that carries only the
running chain digest per arm; that is the smallest next implementation.

## Evidence level

L1 for the comparison rules (exact integer and digest equality, closed vocabulary, fixed
control order). L2 for the replay, the negative controls and the mutation checks. Not L3:
host anchors were verified by reading source, no host code was executed and no engine edit
was made. Nothing here qualifies as a reproduced improvement.

## Next named consumer

[Local workflow details omitted.]

## Deviations from the request

None in scope. The rolling-window delivery floor was left to the existing d64 harness
rather than duplicated here; this interface compares delivery records, not throughput.

## Red-flag scan

ml_redflag_scan.py over the six Python modules: 37 hits, 0 HIGH.

* 34 SEED hits, all in f1_replay.py: each synthetic arm is built from an explicit
  deterministic generator seed. Justified: every one of the 50 controls is reported,
  nothing is selected, and two consecutive runs produced byte-identical artifacts.
* 3 SUBSET hits: the verdict keeps the first 20 problems and the first 8 differing
  ordinals, and the binder keeps the first 8 anchor lines. Fixed in part, justified in the
  rest: the verdict now also carries problem_classes, the deduplicated set of every
  distinct code, kind and field across all problems, together with problem_count, the two
  ordinal-coverage counts and match_count per anchor, so the display truncation cannot
  hide a distinct missing field.

## Artifacts

    PLAN.md            plan written before implementation
    INTERFACE.md       A117 contract
    tap_plan.json      anchors, record kinds, missing rules, opt-in gate
    f1_intake.py       schema, arm validation, missing-data detection
    f1_compare.py      comparison interface, verdicts, clock guard
    f1_replay.py       synthetic arms and negative controls
    f1_mutants.py      guard-removal and sensitivity checks
    f1_tapplan.py      host binder and patch context check
    f1_run.py          suite runner
    run.sh             reproducible command
    out/               verdicts, controls, gaps, tap binding, SHA256SUMS

## Checksums (sha256)

    31419c9581877e1b1a5dbc7b9d9790b09f7de3850f5a29de3d6cc6f4a767e37b  tap_plan.json
    5140d17bd7c651981a21db2270703f63137bdbb6443138bd49f7c4a75e845b36  f1_intake.py
    9f3cdea3e693391571b04a65f64991f731bbe3191458997c1e971c82360798f7  f1_compare.py
    cce28ce9e9f9cd208e6eca9f181a08f8985f3a5b198294da4bcf57ac63fa403c  f1_replay.py
    ce83f7dc46ae18310330e58bd2e2c4d8650ac6059b8fc70e26b2fd56f5e00ba6  f1_mutants.py
    e4aa177492c4e204c4ff9a486e9a7c8ddf3d7a2fa61d27177715ff14c3ae6c60  f1_tapplan.py
    bc03113c7972791e6016f5116aa7370417ed6114d2968429689cd2e2b3ba7cf2  f1_run.py
    c30a500e212fd1b7710386d5fc4c53f9d08119eb2cff2f55178d4f8df091e22d  run.sh
    68fbfb2e95e9cadc5cbf51e05387f0b23ed476afd7f66f6ec3e8c675833fa317  PLAN.md

The full list, including the generated outputs and this report, is regenerated by run.sh
into out/SHA256SUMS.
