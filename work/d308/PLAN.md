# D308 PLAN — reject missing delivery and termination evidence

Owner `work/d308` only; lock/core 0; one job; coordinator F integration owner/consumer.
Synthetic CPU only; no instrumentation/service/HIP/target/network/delegation/commits.
Inputs verified at outset (all manifests/supplements rc=0): Q/d307, d294, d289, d278,
d263, d266, d272, d241, md6, cycle/pinned/f20 (manifest 5f8cee64...); no missing input.
Baseline D307 reproduced from coord.sh in own scratch with lock/core retargeted to 0:
INTEGRATED 23/5950/0, D307 29/13350/0, 29/29 non-timing rows match Q/d307.

## Decision / falsifier
D307 confirmed false EQUAL on shared vs independent callbacks (56/1/10 vs 65/1/1),
EOS parameter difference (eos_id), and refused 55-decision frame marker (parse empty).
D308 binds, in `integrated.hpp` plus fixture adapters only:
1. ordered per-output callback outcome (accepted/refused/suppressed/unattempted/unknown);
2. per-decision stop settings (`max_tokens`, `eos_id`, `eos_hit`) and per-stream `stop`;
3. per-stream final state (`finished`, `emitted`, `outcome`, `stop`);
4. frame completeness + stream record completeness + explicit `decisions_refused` marker
   and truncated-frame status.
Missing or refused evidence must return UNKNOWN (never EQUAL), never default to zero.
Two known complete-frame differences stay separately marked: Delivery callback outcomes
(shared vs independent) and StopSettings (EOS parameter). History checks unchanged (D309).
Keep all D307 29 and integrated 23 regression controls. Add missing, same-count
permutation, EOS after refusal, shared instances and empty-vs-zero controls.
Raw IDs, frames and scores stay in memory; artifacts carry only verdict/coordinates/counts.

## Disproof
Any EQUAL on two arms differing in ordered callback outcomes, stop settings, final state,
completeness or marker; any EQUAL on missing/refused evidence; any change to the D309
history cases; or any regression in the 29+23 controls. Report first witness, exact counts,
baseline/candidate overhead and remaining extraction gap if any.
