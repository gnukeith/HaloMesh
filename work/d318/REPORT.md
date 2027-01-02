# REPORT.md — D318: protect both eligibility paths with one trial identity

[Local workflow details omitted.]
approvals, commits, network, service, target, hardware, real payload or input edits.
Evidence level L1 source/integer checks and L2 synthetic host only. Coordinator D is
[Local workflow details omitted.]

## 1. Result

The D286 observer-only binding is extended to an additive **trial identity gate** over
both genuine MD7 scoring entries:

- **Path A** — `md1_controller.run_comparison` negative + candidate runs and journals.
- **Path B** — `md4_gate.run_attempt` + independent `md4_gate.replay` + D239 observer
  close through D286 `sealed_identity`/`joined_identity`.

`run_eligible(..., trial=None)` is unchanged for legacy callers. When `trial` is supplied,
the same canonical identity is checked before scoring and against both scorer outputs
and both emitted proofs. Observed: **32/32 independent controls passed**; 10 malformed or
incomplete trials were denied at `gate=trial_identity` with `score_s=0.0`, no entry and
no trial root created. Original MD7 15-case suite decisions and entries are equal before
and after the delta; D286 joined-identity compatibility is **42/42**; D261 results are
byte-equal to the pinned file (22,484-case oracle); D280 is **51/51**. The patch applies
to the D286 base with `patch --fuzz=0` and reproduces the tested hash.

No speed, parity, hardware, model, service or real-run claim is made. Eight-stream MD10
task work was not used or modified.

## 2. Delta and composable API

Base: D286 `md7_compare.py`
`bfa57ac55ea15c6b484f47e73405e0d14462093681208d73fc3801fdd6fff81c`.
Patched file hash:
`05d32d239aed475ebfd37a769893ddd0729a3c9862c7975ee1ae7134ce32f659`.
Patch: `md7_trial_identity_delta.patch`
(`8f660baae2519c4840b3feab0f2066666700ca43e794d2e6acd1205dbaa92315`).

```
cp Q/d286/md7_compare.py md7_compare.py
patch -p1 --batch --fuzz=0 < md7_trial_identity_delta.patch
```

Single-file delta; no pinned MD1, MD4, D239, MD6, D261 or MD7 input is edited. Added
functions:

- `trial_pins` — reference `original.tree_sha256`, strongest supplied alternative
  (`c13` for primary `y12`, `y12` for `c13`), candidate tree pin/role, plus frozen
  manifest self/file, rules, events, y12, vendor and a114 pins.
- `trial_topology` / `trial_precheck` — ordered attempt sequence and arm epoch,
  duplicate/missing/reordered/late/extra sequence and incomplete final refusal before
  any scorer call; verifies each interrupted predecessor's real md4 journal, marker,
  receipt bytes and observer interrupt record, and chains md4 cut plus observer
  prerequisite/previous-cut.
- `_workload_from_sealed` / `_validate_decision_workload` — profile, pair count, AB/BA
  schedule and balance, interruptions, work target, steps, streams, history tokens,
  delivered/committed stream work and sealed results digest.
- `_ownership_from_decision` — per-pair arm history ids, seeds, cache keys, cache epochs
  and tree pins; requires within-arm uniqueness, cross-arm disjointness and no reuse
  across the trial.
- `_timing_from_decision` — local monotonic integer-ns axis: single-domain gates,
  AB/BA order, declared interruption gaps, non-overlap, per-stream active intervals and
  pair placement.
- `_rollback_from_sealed` — exact md4 `rollback`/`restored`×3/`readback`×3/`sealed`/
  `close` chain digest, recovery proof lines, md4 previous cut, D239 prerequisite and
  previous cut; path A journals must be closed with no aborted-attempt marker.
- `_build_trial_core` / `_path_a_proof` / `_path_b_proof` — canonical core and separate
  proofs from the genuine path A and path B artifacts, both carrying the same
  `core_digest`/identity digests.
- `check_trial_proofs` — recomputes the final identity from core plus both path artifact
  digests; either proof missing, stale, cross-arm or carrying a different trial identity
  refuses.

When `trial` is supplied, the returned entry adds `trial_identity_digest` and a compact
`trial_identity` summary; `case.trial_state` holds the full core and both proofs. Without
`trial`, the entry schema and behavior are unchanged.

## 3. Command, runtime and peak

One-command main run:

```
bash work/d318/run.sh
```

Runs under `flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/11 taskset -c 11`,
`ulimit -c 0`, file-size limit 16384, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d318/tmp`.
Input manifests and `inputs.sha256` are checked before and after; all OK.

Observed full `run.sh` wall: **319.211 s**, exit 0. Stage costs (GNU time, KiB):

| stage | wall | peak RSS | result |
|---|---:|---:|---|
| D318 harness | 41.45 s | 73,316 | 32/32 passed |
| Original MD7 15-case suite | 102.38 s | 73,596 | 15/15 expectations |
| Patched MD7 15-case suite | 97.87 s | 77,960 | 15/15 expectations |
| D286 compatibility harness on patched copy | 77.04 s | 72,808 | 42/42 passed |
| aggregation check | 0.02 s | 12,824 | failures=none |

Additional post-run checks (exact same patched MD7 copy, lock 11):

| stage | wall | peak RSS | result |
|---|---:|---:|---|
| D261 exact-boundary check | 10.89 s | 72,876 | results byte-equal to pinned `d718dae8…` |
| D280 unchanged test | 0.12 s | 37,384 | 51/51 passed |

Total of all checked stages: **330.22 s**; maximum peak RSS **77,960 KiB (76.1 MiB)**
under the 650 MiB ceiling. Retained `work/d318/out` is **12,385,674 B (11.8 MiB)**,
under the 64 MiB scratch cap; `work/d318/tmp` is empty. No compiler, network, service,
target, hardware, or real payload was used.

## 4. Inputs and hashes

All named inputs were accessible and `sha256sum -c --quiet manifest.sha256` returned OK
before and after: `Q/d286`, `Q/d280`, `Q/md7`, `Q/md9`, `Q/d290`, `Q/d261`, `Q/d271`,
`Q/d239`, `Q/md6`, `cycle/pinned/md5d`. `inputs.sha256` binds 30 input files; no pinned
or tracked input changed (`git status --short` shows only untracked `work/`).

Key input hashes:

```
bfa57ac55ea15c6b484f47e73405e0d14462093681208d73fc3801fdd6fff81c  Q/d286/md7_compare.py (base)
79ab94b5e7e4cafdc8f0e1552c2e285cfaad1a0aa61b3aab12cd07292fc0b277  Q/d261/md7_compare.py
5aa936691b37635ef3777f7e8d1102b0eaf1591ee2738c9606e99999a9100107  Q/md7/md7_compare.py
fc696db6d77e13f6240bbb71b9edbd3995394f15a71cc2b62e8614e8a958fb3a  Q/d239/d239_adapter.py
849523b6f65feaaff886d864077d2d12fb134686fe55c10e311f31708694659c  Q/d239/d239_observer_fixture.py
d28fd20204deacc48741a093248e92baecb97127bf13356be6a5ad8b6cfba021  cycle/pinned/md5d/manifest.sha256
```

## 5. Expected vs observed controls (32/32, `out/cases.json`)

| control | expected | observed |
|---|---|---|
| valid y12 FAST trial, 10 pairs AB/BA | eligible; both proofs share identity | eligible; `b57bc72d…`; 20 ownership rows/40 stream owners, 10 timing pairs; repeated evaluation stable |
| valid c13 trial | eligible; pin triplet rotated | eligible; reference V, strongest y12, candidate c13; own proofs agree; `632b510f…` |
| aborted restart (E2 candidate stop → E4 epoch 2) | interruption denied; epoch-2 recovery eligible | denied interruption then eligible; sequence `interrupted@1, sealed@2`; cut/prerequisite/observer-cut bound; repeated pair workload/ownership/timing equal y12, identity differs (`f82955fe…`) |
| across-arm replacement, one valid proof | refused | path A c13 proof on y12 trial refused `path_a.core_digest`; path B c13 proof refused `path_b.core_digest` |
| stale receipt only on one path | refused | epoch-2 proof substituted on path A only refused `path_a.core_digest`; on path B only refused `path_b.core_digest`; zeroed one-path digest refused `path_a` / `path_b` |
| missing prior / same-epoch abort / wrong recovery cut | refuse before scoring | all `gate=trial_identity`, `score_s=0.0`, no root created; `attempt_sequence` / `rollback` |
| duplicate, missing, late, late-after-sealed, missing-last, incomplete-final | refuse before scoring | all `gate=trial_identity`, `score_s=0.0`, no root created; exact field named |
| candidate vs wrong reference plan | refuse before scoring | `pins.reference` mismatch; `score_s=0.0`, no root |
| candidate vs wrong reference actual artifacts | refuse both genuine entries | tampered path A decision pins refused `pins.reference`; tampered sealed path B candidate decision refused `pins.reference` |
| original MD7 suite | decisions/entries unchanged | 15 orig vs 15 patched, scrub-equal; E1/E4 floor 1122; 0 expectation failures |
| D286 compatibility | 42/42 | 42/42 on patched copy; M11 first mismatch `arm`; E1/E4 eligible |
| D261 boundary oracle | equal pinned results | byte-equal `d718dae8…`; 22,484 exhaustive cases 0 mismatches; derived `(True, 1122, None)` |
| D280 unchanged test | 51/51 | 51/51; summary byte-equal `490b5550…` |
| patch composability | `fuzz=0`, exact hash | `PATCH_APPLY_OK`, `HASH_MATCH 05d32d23…` |

## 6. Unresolved evidence and gaps

1. **MD1 has no explicit trial/attempt fields.** Path A `decision.json`/`journal.jsonl`
   carry `run_id`, arm/tree pins, plan and pair results, but no epoch, attempt sequence
   number or separate rollback chain. Epoch/sequence/rollback binding is therefore through
   the canonical trial identity digest over sealed md4 evidence, D239 records and prior
   interrupted attempts; a reused path-A byte artifact cannot be told apart from its
   original epoch without that proof. A production pin can add explicit fields to MD1
   later; this delta does not edit pinned MD1.
2. **Strongest pin is the supplied alternative, not a qualified reference.** The frozen
   manifest has no qualified full-model strongest reference (`md4` claims say so); the
   `strongest` field binds manifest arm `c13` (`independent_alternative`, or `y12` when
   candidate is `c13`). Do not promote this label to a measured baseline claim.
3. **Ownership/timing are derived from sealed decision analyses.** MD4 evidence has no
   separate ownership/timing fields; the sealed attempt digest, independent replay and
   path proof digest bind the derived values. The three-rank MD6 cohort remains a separate
   eligibility check (MD7 G4/D286 gap), not bound into the trial core.
4. **Path A rollback is an artifact-closure check.** MD1 journals carry no
   rollback/restored/readback records; path A proves closed negative/candidate journals
   with no aborted marker and shares the trial rollback digest. The concrete rollback and
   readback chain is verified from the sealed md4 attempt journal and D239 receipt.
5. **Trial plan and predecessor list are supplied by the caller.** The scorer re-reads
   every supplied attempt directory, receipt directory and observer ledger record and
   refuses mismatches, but run-group discovery/storage policy, and a production manifest
   for locating prior attempts, remain coordinator integration work.
6. **D239 schema is unchanged.** Its 1024-byte record bound and closed record shape stay
   untouched; the trial identity is not stored in an observer record. It is bound through
   D286 exact observer binding plus the path-A/path-B proof digests; adding direct
   digest/sequence fields to observer records would require a new D239 pin and bound.
7. **Synthetic only.** All artifacts are L2 synthetic fixtures; no live client, service,
   model weights, engine run, hardware, native timing or parity was exercised. No claim is
   made that synthesized metadata proves a real run.

## 7. Integration and named next test for coordinator D

Apply `md7_trial_identity_delta.patch` after D286; keep D261 delivery checks and D286
`sealed=` observer binding intact. Call `run_eligible(..., trial={...})` with
`run_group`, `arm`, `strongest_arm`, matching `epoch`/`attempt_seq`/`last_attempt_seq`,
and ordered prior `attempt_dir`/`receipt_dir` entries. Require `case.entry` to carry
`trial_identity_digest` and `case.trial_state["check"]["ok"] is True`; do not ignore
`case.trial_state` failures. Legacy callers without `trial` keep old behavior.

Named next test: run the same trial plan against one authorized real sealed md4 attempt,
real D239 ledger close, real path-A journals and a real prior interruption chain; add
explicit epoch/attempt sequence fields to a future MD1 pin and direct identity fields to
D239 (with raised record bound), then re-run all 32 controls plus the original 15-case
[Local workflow details omitted.]
assignment requests no review and claims no approval.

## 8. Checksums

Top artifacts (full out-tree binding in `manifest.sha256`):

```
faf19f8e88191138cef44824a295a787c26663eef513c4eda70009e1e37266ca  PLAN.md
05d32d239aed475ebfd37a769893ddd0729a3c9862c7975ee1ae7134ce32f659  md7_compare.py
8f660baae2519c4840b3feab0f2066666700ca43e794d2e6acd1205dbaa92315  md7_trial_identity_delta.patch
ff622e112318f734db5be481613abdd5e6c369e030da042740e5c0782f8b21c8  d318_harness.py
924168969182c1b64b95840bafa0e823a21a3899512f8d2cf201113100306245  run.sh
6645c6c78a4c54e534640d97aef246e2c4f97e140368720fd17b225b7abb5af3  check_results.py
93f7a26abc5e727158b80f989350b03a255ab5bd62bbe09d005c244fc9bd7f7d  inputs.sha256
ffa3041426eb81e661a2f304714b0c12bbe9fb507ee126875a6fbe81600af4dc  out/cases.json
26b78be179f6f025a738f7b19787396d50a4058d45749fc53bed54964a8d6b9f  out/run_summary.json
93b849495d60a5ad23a3d8aed88d39b4c322a7eb5fe5801f871cf1463cd9efd7  out/summary.txt
55f009b24bc5dfecb7ce25fa63bdf020afb737b37ba7ff46755e354ffb5b5b97  out/suite_orig/cases.json
51d4e588ca541e75649748710cd6a476d22d692124c23a1cb9a07a75654a9944  out/suite_patch/cases.json
7517bf0a0adc516996396db30ad3b34367cd2b1c76a8360c446a3832b0d9f780  out/d286_compat/out/cases.json
d718dae840e87a5574b712b81cb66c7ea311f9b049c35ba3f17e65704e1fb5d7  out/d261_extra/results.json
490b5550ed1abc792311a54d05e29613be577849ff2a8da182d0094309a37143  out/d280_extra/summary.txt
```
