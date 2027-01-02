# D318 PLAN — bind both MD7 scoring entries to one trial identity

Assignment D318, critical D engineering, owner `work/d318` only, lock/core 11
[Local workflow details omitted.]
commits, network, service, target, hardware, real payload or input edits. Evidence
level L1/L2 synthetic CPU. Coordinator D is integration owner and consumer.

## 0. Inputs verified at outset

Verified read-only with `sha256sum -c --quiet`: `Q/d286`, `Q/d280`, `Q/md7`, `Q/md9`,
`Q/d290`, `Q/d261`, `Q/d271`, `Q/d239`, `cycle/pinned/md5d` — all OK; none missing;
no other workspace opened. Base MD7 copy is D286's patched `md7_compare.py`
(`bfa57ac55ea15c6b484f47e73405e0d14462093681208d73fc3801fdd6fff81c`).

## 1. Decision and current gap

MD7 trusts two genuine local scoring entries separately:
- **Path A**: `md1_controller.run_comparison` (negative + candidate run and journal).
- **Path B**: `md4_gate.run_attempt` + independent `md4_gate.replay` + D239 observer.

D286 bound the D239 observer close exactly to one sealed md4 attempt (`sealed_identity`
and `joined_identity`), but only path B artifacts carry that binding. Path A is run
with derived call-site parameters and compared only by outcome/direction and pair
projection digest. It is not forced to carry the same run group, reference/strongest/
candidate pins, ordered attempt sequence, arm epoch, matching workload, ownership,
timing axis or rollback context. A valid proof from another arm/trial could be
substituted on one path while the other path remains valid.

## 2. Minimal composable delta

Keep D286's observer binding and D261's exact delivery gate. Add one additive trial
identity gate on the D286 `md7_compare.py` copy:

- `trial_plan(...)` / sequence validation: ordered attempts `1..N`, contiguous unique
  sequence, epoch==position, all earlier attempts interrupted with linked observer
  receipts and cuts, only the final attempt may be complete; duplicate, missing,
  late/extra and incomplete sequences are refused before any scorer runs.
- `trial_identity(...)`: one canonical digest over run group, reference/strongest/
  candidate tree pins and frozen manifest/rules/events/vendor pins, normalized attempt
  sequence, workload (profile, pairs, recipe, work target, stream counts), ownership
  (history ids, seeds, cache keys/epochs, disjointness), timing axis (half-open local
  integer-ns pair spans, order schedule, interruptions, single-domain gates) and
  rollback (sealed md4 rollback/restored/readback chain, recovery proof/cut, observer
  prerequisite/previous cut, closed path-A journals).
- Path A proof: validate the actual `mc.run_comparison` decisions/journals and emit a
  path-A proof carrying the same trial identity digest.
- Path B proof: validate the actual `md4_gate.run_attempt`/replay evidence and D286
  joined observer receipt; emit the path-B proof carrying the same trial identity digest.
- `check_trial_proofs(...)`: both proofs must be present, valid, and carry identical
  normalized identities; a stale or replaced proof on either path denies.
- `run_eligible(..., trial=None)` keeps legacy behavior byte-compatible when no trial is
  supplied; with a trial it prechecks before scoring, binds both entries, and emits no
  entry unless the final attempt is complete and both proofs agree.

Delta is a single patch on D286's MD7 copy; pinned MD1/MD4/D239/MD6 files stay untouched.

## 3. Hypothesis vs rival / falsifier

H1: binding both genuine scorer entries to one canonical trial identity rejects an
arm/trial substitution on either path while preserving a valid completed trial.
Rival R1: D286 observer binding plus path-A/B equal observations already prevents
substitution; R2: a receipt label is enough without re-reading scorer artifacts.

Falsifiers:
- F1: valid trial (including a valid repeated pair and epoch-2 aborted restart) is denied.
- F2: across-arm replacement of one valid proof, stale proof on only one path, or
  candidate against wrong reference is accepted.
- F3: duplicate, missing, late/extra or incomplete attempt sequence invokes a scorer or
  yields an entry.
- F4: original MD7 15-case suite decisions/entries or D286 joined-identity suite drift.
- F5: patch does not apply `fuzz=0` to D286 base or pinned inputs change.

## 4. Independent control matrix

Use real pinned scorers and independently generated synthetic fixtures:
1. valid single-attempt FAST trial with 10 AB/BA pairs (valid repeated pair/order) ->
   both genuine entries run, both proofs match, eligible; repeated evaluation stable.
2. across-arm replacement: valid c13 proof substituted into y12 trial in either path ->
   deny (`trial_identity`/pin or arm).
3. aborted restart: interrupted epoch 1 (observer interrupt) + epoch 2 recovery with
   cut/recovery proof -> valid; same-epoch restart or missing recovery link -> deny.
4. duplicate sequence entry, missing sequence number, late/extra attempt after a
   sealed attempt, incomplete final attempt -> deny with zero scorer time and no entry.
5. stale receipt on only path A or only path B (different trial digest/ownership/timing
   or valid other-trial proof) -> deny.
6. candidate y12 against wrong reference (c13 or non-original baseline) -> deny.
7. negative controls: original MD7 unmodified suite vs D318 patched suite scrub-equal;
   D286 harness unchanged; patch apply `fuzz=0` hash match.

## 5. Cost and retention

Pure Python, one core/lock 11, `ulimit -c 0 -f 16384`, private TMPDIR in `work/d318`.
Real scorer controls plus suite preservation expected under ~10 min; peak RSS measured
with `/usr/bin/time -v`. Retain PLAN/REPORT, patched `md7_compare.py`, delta patch,
harness, `run.sh`, input hashes, manifest, summary and bounded outputs. No service.
