# d188 REPORT — md1_controller pair predicates fail closed (D department, core 1)

Scope: only `md1_controller.py` delta against `cycle/pinned/md4/candidate` plus standalone
regressions in `work/d188`. No production file outside that delta was edited. Inputs were
read-only (`cycle/pinned/md4/candidate`, `Q/a146`, `Q/md4`, `Q/events.md`). Dev CPU only,
[Local workflow details omitted.]

## Core result

Pinned candidate `md1_controller.py` (SHA256 `80254210…6e`) reproduced all 11 original
failure/regression cases in `logs/baseline-d188.log` (11 failed, 5 passed controls). The
patched scratch `md1_controller.py` (SHA256 `7ad555b4…e7d`) passes `16/16` standalone
regressions (`logs/patched-d188.log`) and all `41/41` pinned md1 tests
(`logs/patched-selftest.log`).

Reproduced original failures on baseline (see `logs/baseline-d188.log`):

| Case | Baseline behavior | Patched behavior |
|---|---|---|
| `shared_history` (fast profile) | `change`, improvement, 10/10 usable | `inconclusive`, 0 usable, 10 invalid, `independent_histories=false`, null score |
| `cross_arm_cache` | `change`, improvement, 10/10 usable | rejected, `cache_separation=false`, null score |
| `interruption_ns=0` candidate | `change`, improvement, 10 usable | rejected, `interruption=false`, null score |
| `interruption_ns=0` negative control | `no_change`, 10 usable | rejected; `run_full` outcome `void`, no direction |
| `interruption_ns=-1e9` overlap | `change`, improvement, 10 usable | rejected, `no_overlap=false`, `interruption=false` |
| `history_tokens=1` vs 4096 warm | `change`, improvement, 10 usable | rejected, `history_counts=false` |
| `streams=1` vs 2 mismatch | `change`, 10 usable | rejected, `history_counts=false` |
| negative path `shared_history` | `change`, 10 usable | rejected, `independent_histories=false` |
| arm declared history length mismatch | status `ok` | status `invalid`, `history_declared=false` |
| direct `pair_result` clean gates | lacked `order_schedule`/`history_counts`; unordered/zero/shared still scored | schedule, temporal order, interruption, isolation all reject with null score |
| between-pair layout | every pair started at 0 ns, overlap | pair 1 starts >= interruption after pair 0 ends |

Preserved valid controls on patched: default negative control `no_change` with 10/10 usable
and all gates true; `base_period_ns=18_000_000` improvement; `22_000_000` regression;
`missing_field` remains `incomplete` (not reclassified); overrun/restoration gate semantics
unchanged; all 41 prior md1 tests pass.

## Patch content (md1_controller.py only)

- `analyse_arm`: validates declared `history_tokens` count/positivity per stream, unique
  `history_ids`/`seeds`/declared `cache_keys` counts, event cache-key agreement, and
  per-stream `prefill_begin.input_count` / `prefill_end.input_count,reused,executed`
  conservation against declared history; adds gates `history_declared`,
  `history_identities`, `cache_identities`, `prefill_evidence`, `prefill_counts`,
  `primary_history`; returns `declared_history_tokens`, `declared_streams`,
  `prefill_counts`. Missing prefill fields stay evidence-incomplete, not invalid.
- `pair_result`: adds frozen `order_schedule` parity gate, count/uniqueness and cross-arm
  disjointness for histories, cache counts/separation, ordered arm extents for
  `no_overlap` and `interruption`, and `history_counts` matching declared history and
  per-stream `input_count`/`reused`/`executed` across arms. Any failed pair gate makes the
  pair `invalid` and sets `ratio`/`log_ratio` to `null` before scoring; arm `incomplete`
  precedence is preserved for existing incomplete fixtures.
- `build_pair` / `run_comparison`: deterministic whole-pair stride from conservative arm
  duration upper bounds places pair `p` after pair `p-1` with >= declared interruption;
  `run_comparison` checks between-pair gaps before scoring and rejects invalid pairs
  (`len(invalid) > max_incomplete_pairs`) without producing `change`/`no_change`. Negative
  control uses the same pair checks.

## Commands (core 1, isolated copy, no production write)

```
cd /workspace/HaloMesh
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C
mkdir -p work/d188/tmp
export TMPDIR=$PWD/work/d188/tmp
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1 taskset -c 1 \
  python3 -B work/d188/test_d188.py work/d188/baseline/md1
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1 taskset -c 1 \
  python3 -B work/d188/test_d188.py work/d188/scratch/md1
mkdir -p work/d188/scratch/md1/artifacts
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/1 taskset -c 1 \
  python3 -B -m unittest -v work/d188/scratch/md1/src/md1_selftest.py
# patch round trip on disposable copy (ran forward/reverse/forward, equal baseline/scratch)
```

Patch round trip verified `patch -p1 --batch --fuzz=0` forward = scratch, reverse =
baseline, forward = scratch. Exactly one file differs in `scratch/md1` vs pinned candidate:
`src/md1_controller.py`.

## Checksums / artifacts

| Artifact | SHA256 |
|---|---|
| `md1_controller_delta.patch` | `0db2bb0dda3e8936e5f69584e9adcb659b5719663252c7bab5b285b291a02620` |
| `scratch/md1/src/md1_controller.py` | `7ad555b4a3f446e7ce8e9ee5812db0c888422f343f54621a018f149f10940e7d` |
| `baseline/md1/src/md1_controller.py` (= pinned) | `80254210c95856ff5bbf126f3069466647eb27ee95b1a8887de99cca0fcaa60e` |
| `test_d188.py` | `4c4d7ca0b45cd14cc94cdb40ae78f243d95057d0bddb0d307f7b6be4e2b2e4f2` |
| `logs/baseline-d188.log` | `a48d674a372bbfcd237c4ca33e9396d8ebe2056e66a1f57ba3f2de261b6f7815` |
| `logs/patched-d188.log` | `ba1ff2cab7350e5c866f5495f1c320e2013c4b086cad543bed095fb84350adef` |
| `logs/patched-selftest.log` | `bfe5343e87a3ff5963aedfd5d686101337394344a4a0006f95dca8408f5b43bc` |
| `logs/md4-schema-compat.log` | `7e74ebde90f14956f9a7700a9fc1f638c6a078a73fbd4b96f299c51a5c400683` |

`logs/md4-schema-compat.log` calls pinned `md4_gate.derive_pair` (read-only module) for
pairs 0 and 1 against patched md1; `results_projection` matched direct
`mc.evaluate_pair` and new gate keys are present (`cache_separation`, `history_counts`,
`independent_histories`, `interruption`, `no_overlap`, `order_schedule`).

## Cost / evidence level

Measured compute only: baseline standalone suite 7.99 s; patched standalone suite 10.06 s;
patched 41-test md1 suite 7.86 s; one-pair md4 compatibility check 5.91 s (earlier lock wait
excluded). No model, hardware timing, bytes, or physical ceiling measured; L2 fixture only.

## Gaps / handoff to coordinator D

1. **md4_gate.py is untouched (separate author).** Because md1 now rejects cross-arm
   prefill count mismatch before returning a decision, `md4_rehearse.py`'s
   `CTRL observer cross-arm-path` (`candidate_profile={"prefix_hit": False}`) now stops at
   `md1_outcome` rather than reaching md4_gate's `cross_arm_path` gate; the
   md4 author must reorder/adapt that check or expected gate when merging. Pair arm event
   digests for pair > 0 change due to between-pair placement; md4 sealed recipe hashes
   must be regenerated on the new pin. `cross_arm_domain` remains an md4 gate (not added to
   md1, so md4 gate still fires as before).
2. **Journal schedule/negative slot finding (a146 finding 4) remains unchanged** in this
   delta: `journal.jsonl` still records baseline then candidate slots regardless of pair
   order and negative candidate slot arm; not part of the requested fail-closed scoring
   repair. No between-pair journal record was added (event layout/gap is enforced in
   `run_comparison`).
3. No full md4 rehearsal run (explicitly bounded); only the one-pair `derive_pair`
   projection check and md1 suites were run.
4. All 23 pinned input files were read only; no input changed. Only `work/d188` is new.
