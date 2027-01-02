# D238 REPORT — per-stream restore, prefill, visibility and completion validation

[Local workflow details omitted.]
network, target, service, weight or real-workload access. Coordinator D is the
integration owner and consumer; MD5B integration is D's job.

## 1. Decision and result

Fail-closed per-stream validation in `md1_controller.analyse_arm` closes all named
D224 stream-evidence false positives while preserving legitimate synthetic warm and
cold workflows and every prior D188 gate. The minimal delta is `analyse_arm` stream
validation only; `md4_gate.py`, `md4_rehearse.py`, manifests, vendor modules and
fixtures are byte-identical to the pinned MD5B candidate.

- Input access verified at outset; no missing input. Every supplied manifest verified:
  `d224` manifest+extra, `d188` manifest, `cycle/pinned/md5b` manifest
  (`fbf3d8b08b4160ad906dc521123303f5d0115c8bb4df20e4084e443d2f91a782`).
- Baseline `md1_controller.py` SHA256 `7ad555b4…e7d` accepted 12 named defects with
  pair status `ok` and a finite ratio; it also lacked explicit gates for missing
  completion / failure evidence.
- Patched `md1_controller.py` SHA256 `c143fb2e…a51` rejects every named defect with
  pair status `invalid` or `incomplete` and `ratio = log_ratio = null`; no pair is
  scored or performance-eligible. Valid warm, valid cold and actual
  `md4_gate.derive` fixture paths pass. D188 16/16 and pinned md1 self-test 41/41 pass.

Status classification: missing evidence is `incomplete` (missing restore, missing
visible answer, reasoning-only, missing completion); contradictory, duplicated or
malformed evidence is `invalid` (wrong restore key/epoch, duplicate restore, cold
restore, wrong prefill division, invalid visible timing/status, wrong completion
status/time, duplicate completion, failure event). Existing legacy precedence
`restoration failed -> status "failed"` is preserved.

## 2. Gap in the baseline and minimal delta

Baseline `analyse_arm` validated aggregate cache key sets, prefill sum/input
conservation, and restoration failure status, but did not bind:

1. each stream's declared cache key to that stream's own `prefix_lookup` and
   `restore` key/epoch, or restore count/status to lookup `hit`;
2. prefill `reused`/`executed` division to the observed warm/cold path (full reuse on
   a warm hit, zero reuse on a cold hit) or require `prefill_begin < prefill_end`;
3. exactly one `first_visible_answer` per stream inside the active interval;
4. exactly one successful terminal `completion` (`status="ok"`) after the first
   engine token, first visible answer and last client receipt, with no failure event.

The patched delta changes only `analyse_arm`:

- moved the existing `declared_cache_ok` check above per-stream validation (reused by
  the old `cache_identities` gate; no duplicate rule);
- added one stream-bucketed validation pass with gates `cache_stream_binding`,
  `prefill_division`, `visible_answer`, `task_completion`;
- extended `evidence_complete` with stream-evidence presence;
- extended the invalid-arm condition with the new contradiction predicates;
- hardened `epochs`/`cache_keys` extraction against absent fields (`and "key" in e`,
  `and "epoch" in e`) so malformed run data refuses instead of raising.

No public function signature, return field, pair gate or existing gate name changed.
Existing `restoration` remains the failed-restoration-status gate; failed restoration
still produces status `failed`.

## 3. Executable command and artifacts

Run from the checkout under `work/d238` on locked core 7:

```
cd work/d238
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C TMPDIR=$PWD/artifacts/tmp
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/7 taskset -c 7 \
  python3 -B test_d238.py baseline/scratch/md1 --out artifacts/baseline_d238.json
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/7 taskset -c 7 \
  python3 -B test_d238.py patched/scratch/md1 --out artifacts/patched_d238.json
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/7 taskset -c 7 \
  python3 -B /tmp/hm-delivery-study.CoKUaGGX/review/cycle/compare-v1/d188/test_d188.py \
  patched/scratch/md1
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/7 taskset -c 7 \
  python3 -B -m unittest -v src/md1_selftest.py   # cwd patched/scratch/md1
```

Artifacts:

- `test_d238.py` — independent bounded warm/cold generator, mutation matrix and
  actual-scorer checks.
- `md1_controller_delta.patch` — unified delta against pinned MD5B candidate
  `scratch/md1/src/md1_controller.py`; round-trip verified against a disposable copy.
- `baseline/scratch/` — retained pinned MD5B candidate copy (negative witness).
- `patched/scratch/` — pinned copy with only `md1_controller.py` changed.
- `artifacts/baseline_d238.json`, `artifacts/patched_d238.json` — all observed cases.
- `artifacts/negative_witness.json` — retained one-field `pfx-cand-0-1` ->
  `pfx-cand-0-0` witness.
- `logs/*.log` — raw command records.
- `SHA256SUMS` — checksums of deliverables.

## 4. Expected vs observed

### Valid controls (must remain accepted)

| Case | Expected | Baseline observed | Patched observed |
|---|---|---|---|
| `valid_warm_pair` | arm/pair `ok`, ratio `25/23` | `ok`, `ok`, `1.0869565217391304` | `ok`, `ok`, `1.0869565217391304` |
| `valid_cold_pair` | arm/pair `ok`, ratio `25/23` | `ok`, `ok`, `1.0869565217391304` | `ok`, `ok`, `1.0869565217391304` |
| `valid_md4_derive_fixture` | `G.derive` failures `[]`, 10 `ok` results, all pair gates true | pass | pass (40 rows, 10 results) |

### Defect matrix (must reject; pair ratio null)

| Defect | Expected status | Baseline | Patched | Failing patched gate(s) |
|---|---|---|---|---|
| `restore_key_substitution` (stream 1 `restore.key` `pfx-cand-0-1` -> `pfx-cand-0-0`) | `invalid` | `ok`/scored | `invalid`/`null` | `cache_stream_binding` |
| `missing_restore` (warm stream 0 restore removed) | `incomplete` | `ok`/scored | `incomplete`/`null` | `cache_stream_binding`, `evidence_complete` |
| `duplicated_restore` | `invalid` | `ok`/scored | `invalid`/`null` | `cache_stream_binding`, `evidence_complete` |
| `warm_labeled_cold_both_arms` | `invalid` | `ok`/scored | `invalid`/`null` | `cache_stream_binding`, `evidence_complete`, `prefill_division` |
| `warm_labeled_cold_one_arm` | `invalid` | `ok`/scored | `invalid`/`null` | `cache_stream_binding`, `evidence_complete`, `prefill_division` |
| `wrong_prefill_division_both_arms` (2048/2048 warm split) | `invalid` | `ok`/scored | `invalid`/`null` | `prefill_division` |
| `missing_first_visible` | `incomplete` | `ok`/scored | `incomplete`/`null` | `evidence_complete`, `visible_answer` |
| `invalid_first_visible_before_token` | `invalid` | `ok`/scored | `invalid`/`null` | `visible_answer` |
| `invalid_first_visible_at_completion` | `invalid` | `ok`/scored | `invalid`/`null` | `task_completion`, `visible_answer` |
| `reasoning_only` (reasoning event retained, no visible answer) | `incomplete` | `ok`/scored | `incomplete`/`null` | `evidence_complete`, `visible_answer` |
| `wrong_task_completion_status` (`status="failed"`) | `invalid` | `ok`/scored | `invalid`/`null` | `task_completion` |
| `missing_completion` | `incomplete` | `incomplete`/`null` but no gate | `incomplete`/`null` | `evidence_complete`, `task_completion` |
| `completion_before_visible` | `invalid` | `incomplete`/`null` but no gate | `invalid`/`null` | `evidence_complete`, `task_completion`, `visible_answer` |
| `task_failure_event` | `invalid` | `ok`/scored | `invalid`/`null` | `evidence_complete`, `task_completion` |

### Prior gates and actual scorer paths

| Check | Expected | Observed |
|---|---|---|
| `test_d238.py` baseline | controls pass; defects visible (negative witness) | 17 total: 3 controls pass, 14 defect expectations fail; 12 defects have pair `ok` and finite ratio |
| `test_d238.py` patched | all controls pass, every defect rejected | 17/17 pass, 0 failed; elapsed 1.762 s, peak RSS 293,732 KiB |
| D188 `test_d188.py` patched | 16/16 fail-closed prior gates | 16/16 passed, 0 failed; 10.87 s |
| MD5B `md1_selftest.py` patched | 41/41 prior tests | 41/41 OK; 7.718 s |
| `md4_gate.derive` valid fixture | accepts, all gates true | `failures=[]`, 10/10 pair results `ok`, all pair gates true |

Every patched defect case has `pair["status"] != "ok"` and both `ratio` and
`log_ratio` null; the actual `md4_gate` contract helpers and `md1_controller`
scorer cannot emit a performance direction from those arms.

## 5. Negative witness retained

`artifacts/negative_witness.json` records the one-field D224 case:

- path: `candidate.events[stream=1, kind=restore].key`
- change: `pfx-cand-0-1` -> `pfx-cand-0-0`
- baseline (`7ad555b4…`): pair `ok`, ratio `1.0869565217391304`, no failed gate
- patched (`c143fb2e…`): pair `invalid`, ratio `null`,
  `cache_stream_binding=false`

`artifacts/baseline_d238.json` and `logs/baseline-d238.log` retain the complete
pre-fix matrix. No baseline or pinned file was edited.

## 6. Fixture scope deficit (explicit, diagnostic only)

The pinned `md1_fixture.py` violation vocabulary
(`shared_history`, `cross_arm_cache`, `overrun`, `short_headroom`, `restore_failed`,
`censored`, `missing_field`, `stall`, `identity_mismatch`, `domain_mix`,
`no_completion`) cannot express restore key substitution, duplicated/missing warm
restore with preserved evidence, warm-labeled-cold, partial/wrong prefill division,
missing/invalid first visible answer, reasoning-only output, or wrong completion
status/failure event. Pinned `md4_gate.py` recipe mutations
(`reverse_stream`, `drop_kind`, `dup_kind`, `set_domain`, `set_observation`) also do
not renumber ordinals and cannot express the field substitutions or path/split
changes. Therefore D238 uses bounded independent synthetic vectors mutated directly
but scored by the actual `md1_controller`/`md4_gate` functions. This is a separate
diagnostic status: **L2 synthetic software validation only**, never performance
qualification, primary evidence or hardware speed. If the owner later requires the
pinned fixture itself to generate these cases, the fixture vocabulary must be extended
by its owner; D238 did not edit it.

## 7. Hypothesis, rival, conditions and disproof

- Hypothesis: enforcing per-stream cache/restore/prefill/visible/completion bindings
  in `analyse_arm` closes the D224 false positives without weakening legitimate
  workflows.
- Rival: the validation may be too strict for partial warm reuse, restore attempts on
  cold paths, or streams without a visible answer. Current pinned fixture and D224
  synthetic workflows use full warm reuse and no cold restore; partial split is
  rejected as wrong prefill division by this task's requirement. Any future contract
  allowing partial reuse would need an explicit evidence rule, not silent acceptance.
- Conditions for total improvement: every named defect rejected through the actual
  scorer with null score; valid warm/cold and actual MD4 derive accepted; D188 and
  md1 self-tests preserved; no performance direction for defects.
- Falsifier/disproof attempted: baseline reproduced 12 accepted defects with finite
  score; patched passed all 17 D238 cases, 16/16 D188 and 41/41 self-tests. No
  falsifier observed in this scope.

## 8. Cost, uncertainty, gaps and integration

- Measured cost: `test_d238.py` patched 1.762 s / 293,732 KiB peak RSS; baseline
  1.624 s / 293,672 KiB; D188 10.87 s; self-test 7.718 s; `work/d238` tree ~840 KiB
  after cleanup. All runs used core 7 lock, bounded synthetic data, no bytecode, no
  external network or services.
- Added validation is one extra stream-bucketed pass per arm over fixture events;
  no engine, hardware, model or runtime performance claim is made.
- Not run / uncertainty: no full `md4_gate.run_attempt`/replay after this delta, no
  real workload or target, no native weight/hardware parity. The actual `md4_gate`
  `derive` valid path was run and passed; full sealed attempt/replay integration and
  hash regeneration belong to coordinator D with MD5B. D224's unmodified test asserts
  an old one-arm cold-mislabel acceptance (`obs_mis1["md1"]["all_ok"] is True`), so
  it is not a regression expectation after this repair; its defect outcomes should be
  re-evaluated through the updated scorer.
- Integration: apply `md1_controller_delta.patch` (or cherry-pick the one-file
  `analyse_arm` delta) to the MD5B candidate, preserve all other files.
- Named next test for coordinator D: rerun D224's injection vectors and full
  `md4_gate.run_attempt` + external replay on the integrated MD5B pin, verify all
  named defects refuse before scoring/performance eligibility, valid warm/cold and
  fixture controls pass, regenerate sealed evidence hashes for the new controller,
  and inspect whether the report's fixture-scope deficit requires fixture-owner work.

## 9. Checksums

| Artifact | SHA256 |
|---|---|
| `PLAN.md` | `91d68bc0c2dc9b27cc020bf85d317f0cddb920ce314289e0fc393cb467188872` |
| `test_d238.py` | `9037d57a205f3fbf2155b455e5eacea0d9437f9f7a20be2ce5efae1318b08875` |
| `md1_controller_delta.patch` | `0dca663c391547b98942dda31dd9e63d201cf74cc326c5bee88a0c1a60750cf1` |
| `baseline/scratch/md1/src/md1_controller.py` | `7ad555b4a3f446e7ce8e9ee5812db0c888422f343f54621a018f149f10940e7d` |
| `patched/scratch/md1/src/md1_controller.py` | `c143fb2e7dfa3b577abb1dc7d5ec5a44eb1c55cd5efbb98d6efe79649b507a51` |
| `baseline/scratch/md1/src/md4_gate.py` | `3568ae2659714a2a6d3f1a6ab219157b245c86c01e956dc4f789710f1e45ca55` |
| `patched/scratch/md1/src/md4_gate.py` | `3568ae2659714a2a6d3f1a6ab219157b245c86c01e956dc4f789710f1e45ca55` |
| `artifacts/baseline_d238.json` | `dca7fee408ee4cf24678cd39138a9679ef8b00f7b5ac5ccb6fe2b83669082227` |
| `artifacts/patched_d238.json` | `b09f3dc143479cbb98ef520cc4e6d7836981ddc53aaf8ad8c83ded2c54772e8b` |
| `artifacts/negative_witness.json` | `ae3b851d0ed3660e0225ffda7df3e60673d198f88025c1ac9f6af9d7446e2cd3` |
| `logs/baseline-d238.log` | `997929dd803ab82a5c3f7d1a839881f9fee2211790aa09e362bad94bbb7b264c` |
| `logs/patched-d238.log` | `9dc23cd615c2990918642d817d1b7f454bc62db98f701603e545f5e814fe508c` |
| `logs/patched-d188.log` | `ba1ff2cab7350e5c866f5495f1c320e2013c4b086cad543bed095fb84350adef` |
| `logs/patched-selftest.log` | `303ca0bfb8fa6959a110a5a3d7f1156614cd230ca3989312c4f564d87354cd5a` |
