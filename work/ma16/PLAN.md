# MA16 PLAN.md — preregistration, 2026-12-30 14:2x UTC

Assignment: find an exact way to spend one useful target pass at eight sessions.
Owner work/ma16, lock 4, core 4. L1 math + L2 simulation + L3 host dispatch only.
No network, no target, no HIP, no Cargo, no approvals, no commits.

## Premise under test (to be corrected, not assumed)
Brief premise: "default spec_max_active=3 excludes learned drafts at S8, so lift the cap."
Two corrections to check against source before any experiment:
 C1. V draft_cap() receives the *batch-level* active count, so no per-slot subset can
     lower it. If true, "rotate a legal subset of learned drafts" is not expressible.
 C2. H may not merely limit speculation, it may switch it off. If H's default is
     spec off, the engine cap is not the binding constraint at all.
 C3. If a stateless source is *not* gated by spec_max_active, then an exact rival
     exists that never touches the cap.

## Falsifier (this is what would kill the rival)
F1. If, with spec enabled and all 8 sessions active, every stateless proposal source
    is ineligible at S8, the rival collapses to ordinary and is rejected.
F2. If greedy committed streams are not byte-identical across arms, the rival is not
    lossless and is rejected.
F3. If, at equal target rows, the rival commits no more tokens than ordinary on the
    held-out mix, the rival is rejected.
F4. If the sampled (temperature>0) stream diverges from ordinary, that is NOT a
    falsifier of the rival; it is a property of V's step-keyed sampling RNG and is
    reported as the exact next native integration surface.

## Experiment
One executable, ma16.cpp: transcribe the production predicates (draft_cap, observe,
backed_off, allocate_drafts, ngram_draft, spec_verify_plan, H adaptive_k_star,
H spec_enabled default), drive 8 always-active sessions through held-out synthetic
code-novel / edit / prose / reasoning streams with bursty rejection, and compare
ordinary, s8_default (production gating), s8_multi3 (cap lifted, multi_k=3),
best2, rotate (rival) and norepeat at equal target rows.

## Controls
Original unchanged control: ordinary (all 8 active, 1 row each, no proposals).
Strongest competitor: best2 under a lifted cap.
Negative control: norepeat / code-novel, where the stateless source must find nothing.
Mutation control: flip active>max_active to active>max_active+1 and show the gating
witness changes.

## Deliver
REPORT.md, ma16.cpp, run.sh, results.txt, inputs.sha256, manifest.sha256.
