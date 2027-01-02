# D224 REPORT — independent valid and injected pairs through both scoring entries

Assignment D224, core 2. Sole writable destination `work/d224`. No scorer wave edited,
[Local workflow details omitted.]

## 1. Inputs and private pin

All referenced inputs were accessible at outset; every supplied `manifest.sha256`
verified before work and re-verified after work:

| Input | Manifest check |
|---|---|
| `Q/d188` | OK |
| `Q/md4` | OK |
| `Q/md1` | OK |
| `Q/a146` | OK |
| `cycle/pinned/md4` | OK |

Private copy: `work/d224/private/scratch` copied from `cycle/pinned/md4/candidate/scratch`.
Only `src/md1_controller.py` differs from the pinned candidate after applying
`Q/d188/md1_controller_delta.patch` with `patch -p1 --batch --fuzz=0`:
`80254210…6e` -> `7ad555b4…7d`. `md4_gate.py` remains `2f2fcd2b…a3`, and
`md4_rehearse.py`, fixture, inputs, manifest, rules and vendor modules are unchanged.

## 2. Executable command and artifacts

Run from the checkout under `work/d224`:

```
cd work/d224
ulimit -c 0 -f 16384
export PYTHONDONTWRITEBYTECODE=1 LC_ALL=C TMPDIR=$PWD/artifacts
flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/2 taskset -c 2 \
  python3 -B test_d224.py 2>&1 | tee artifacts/test_d224.log
```

Measured on locked core 2: elapsed 38.705 s, peak RSS 305,156 KiB (`298 MiB`),
artifact tree 2.7 MiB, no bytecode or stray files. A zero exit means the experiment
completed, not approval.

Artifacts:
- `test_d224.py` — independent generator, exact client timing oracle, injection matrix,
  both scoring entries, fixture entry/replay/interruption/flip checks.
- `artifacts/vectors.json` — all observed/expected results and raw structured summaries.
- `artifacts/valid_pair_oracle.json` — valid pair exact oracle evidence.
- `artifacts/smallest_unhandled_vector.json` — smallest unhandled input.
- `artifacts/test_d224.log` — console record.
- `artifacts/md1_*`, `artifacts/md4/*` — bounded synthetic decision/attempt files.

## 3. Independent valid pair and exact client timing oracle

Independently constructed synthetic pair (not `md1_fixture.make_arm`):
2 streams, 50 steps, 12 commits/step/stream, 600 matched client tokens/stream,
base step period 250,000,000 ns, candidate 230,000,000 ns, interruption 2,000,000,000 ns,
warm hit with `reused=4096, executed=0`, unique histories/cache keys/epochs.
Every stage timestamp is an integer fraction of the period, so the client elapsed time
scales exactly by 230/250 = 23/25, and the step-time total scales identically.

Expected and observed:
- md1 step-commit ratio `c/(b*r)` = `25/23` = `1.0869565217391304`;
  log ratio `0.083381608939051`; pair status `ok`; all six pair gates true.
- Independent direct client-timing oracle: base elapsed 12.5 s, candidate 11.5 s,
  speed ratio `25/23` = `1.0869565217391304`; delivery floors 480 (base) and 516
  (candidate) tokens per 10 s window; rates 48.0 and 52.17 tok/s; both >= 400/40.
- d133 client oracle on the same pair: ratio `1.0869565217391304`, delivery_ok true,
  issues []. (One pair alone reports `rejected` only because `n_pairs=1 < MIN_PAIRS=5`;
  this is not a pair failure. On ten pairs `paired_gate` reports `n_pairs=10`,
  verdict `faster`, ratio `1.0869565217391304`, delivery_ok true.)
- Ten independent valid pairs through both entries: md1 all 10 pairs `ok` with exact
  ratio; d133 `faster`; `combine` -> `improvement`.
- Actual fixture entry (`md1_controller.run_full`, candidate `base_period_ns=18ms`):
  `change / improvement`, 10/10 usable, 0 invalid, 0 incomplete, negative control
  `no_change` with 10/10 usable.
- Actual md4 sealed entry (`md4_gate.run_attempt` + external `replay`, same profile):
  verdict `improvement`, paired `faster`, ratio `1.110859761086557`, delivery_ok true;
  external replay verdict `improvement` and same paired result.

Valid result availability is confirmed through both entries.

## 4. Injection matrix (expected vs observed)

Status legend: `PASS` = rejected as contract requires (or valid accepted);
`UNHANDLED` = expected reject but accepted through at least one scoring entry or
observed false positive; `GAP` = intermediate entry accepts while another rejects.

| Injection | Expected | md1 scorer | md4 / d133 scorer | Status |
|---|---|---|---|---|
| truncated/interrupted arm (steps 0–9, no completion) | reject/incomplete | candidate & all pairs `incomplete`, ratio null | `derive` matched_work failure; arm_rows missing lifecycle | PASS |
| cache generation change within arm (stream 0 epoch changed) | reject | candidate `invalid` `single_epoch=false`, ratio null | matched_work failure | PASS |
| cache generation same across arms | reject | pair `invalid` `cache_separation=false`, ratio null | direct derive ignores pair gate and pairs faster; combined `inconclusive` | PASS (md1) / derive gap noted |
| cache keys shared across arms | reject | pair `invalid` `cache_separation=false` | direct derive ignores pair gate; combined `inconclusive` | PASS (md1) |
| warm attach mislabeled cold, one arm only (hit=false, reused=4096) | reject | md1 accepts all pairs `ok`, ratio 25/23 | md4 precheck `cross_arm_path` fails; paired refused | PASS (md4), md1 gap |
| warm attach mislabeled cold, both arms (stream 0 hit=false, restore ok, reused=4096) | reject | all pairs `ok`, ratio 25/23 | derive accepts, d133 paths agree `cold`, paired faster, combined `improvement` | **UNHANDLED** |
| shared history (candidate stream 0 id+seed = base) | reject | pair `invalid` `independent_histories=false`, ratio null; actual run `inconclusive`, 0 usable, 10 invalid | full `run_attempt` refuses `md1_outcome`; direct `derive` returns failures [] and paired faster | PASS (full) / derive gap |
| prefill conservation mismatch (`reused+executed != input_count`) | reject | candidate `invalid` `prefill_counts=false` | matched_work failure | PASS |
| prefill input/divisor mismatch (`input_count` halved) | reject | candidate `invalid` `prefill_counts=false` | matched_work failure | PASS |
| prefill split candidate only (2048/2048 vs base 4096/0) | reject | pair `invalid` `history_counts=false` | direct derive ignores pair gate, paired faster; combined `inconclusive` | PASS (md1) |
| prefill split both arms (both 2048/2048 on warm hit) | reject if hit requires full reuse | all pairs `ok`, ratio 25/23 | paired faster, combined `improvement` | **UNHANDLED (semantic)** |
| missing completion (candidate stream 0) | reject/incomplete | all pairs `incomplete`, ratio null; actual fixture `inconclusive`, 0 usable, 10 incomplete | matched_work/lifecycle refusal; full attempt refuses `md1_outcome` | PASS |
| no visible event (candidate stream 0 `first_visible_answer` absent, ordinals contiguous) | reject/task success not established | all pairs `ok`, ratio 25/23 | derive/event_contract pass, paired faster, combined `improvement` | **UNHANDLED** |
| stale restore old epoch | reject | candidate `invalid` `single_epoch=false` | matched_work failure | PASS |
| stale restore wrong key (one field: stream 1 restore key -> stream 0 key) | reject | all pairs `ok`, ratio 25/23 | derive accepts, d133 path warm, paired faster, combined `improvement` | **UNHANDLED** |
| missing restore on warm stream | reject | all pairs `ok`, ratio 25/23 | derive accepts, paired faster, combined `improvement` | **UNHANDLED** |
| shortened rolling window (30 steps, span 7.5 s base / 6.9 s cand) | reject/incomplete | all arms `incomplete` (`evidence_complete=false`, below 10 s), ratio null | md4 derive rejects via matched_work; **d133 directly on rows accepts `faster` with `delivery_ok=true` because floor is `None` (censored)** | **GAP (d133-only)** |
| per-stream gap (candidate stream 0 last 40 receipts moved to completion-1) | reject | candidate `invalid` floor false; all pairs `invalid`, ratio null | d133 direct: verdict `rejected`, `delivery_ok=false`, 10 per-pair stream-0 floor=48 issues; derive matched_work failure | PASS |
| one zero gap in pair 4 (0 ns; others 2 s) | reject pair 4 | pair 4 `invalid` `interruption=false`, ratio null; other 9 `ok`; md1 run would have invalid_pairs=1 -> inconclusive | direct derive ignores pair results and pairs faster; full `run_attempt` with interruption 0 refuses `negative_control` | PASS (md1/full) / derive gap |
| 0.93837 vs 1.11086 flip | reject mismatched profile/recipe | md1 both runs `change/improvement` 10/10, noise band 0.0005664 | honest slow: verdict `inconclusive`, paired `slower` 0.9383733980248908; good: `improvement` paired faster 1.110859761086557; resealed one-field profile change replay **accepted improvement paired faster 1.110859761086557** | **UNHANDLED** |

### 4.1 Actual entry/replay/interruption checks

All 11 contract expectations checked in `fixture_entry_checks` passed (`status=PASS`):
- md1 valid full run: change/improvement, 10 usable, 0 invalid, 0 incomplete;
  negative control no_change, 10 usable, noise band 0.0005664187.
- md1 shared history, zero gap and no_completion: `inconclusive`, direction null,
  `usable_pairs=0`, ratios present 0; gates `independent_histories=false`,
  `interruption=false`, and `incomplete_pairs=10` respectively.
- md1 interrupted (`interrupt_after=0` on negative control): outcome `interrupted`,
  `pairs_completed=1`, no `decision.json`, journal not closed, last record
  `attempt_interrupted`.
- md4 valid attempt: `synthetic_only`, verdict `improvement`, external replay
  `improvement`, paired ratio 1.110859761086557.
- md4 interrupted at candidate stage: status `interrupted`, `authorized=false`, no
  `evidence.json`, journal ends `attempt_interrupted`; replay refused `replay` (no
  sealed evidence); resume refused `no_resume`.
- md4 full refusals: zero gap -> `negative_control`; shared history, no completion and
  cross-arm prefix/warm-cold mismatch -> `md1_outcome`.
- md4 direct `derive` (not sealed replay): `failures=[]`, `paired=faster` ratio
  1.110859761086557 while every `pair_result` in the derived result list is `invalid`
  for zero-gap and shared-history recipes. `derive` never checks `res["status"]` or
  pair gates; full `run_attempt` currently catches these earlier via `md1_outcome`.
- Flip is reachable exactly as reported in `a146`: honest slow ratio
  `0.9383733980248908` (CI `[0.9382006566, 0.9385461713]`, md1 change/improvement,
  overall inconclusive); editing only sealed `candidate_profile.prefill_ns` to 2 s
  while leaving the 12 ms recipe and resealing gives external replay
  `accepted=true`, verdict `improvement`, paired faster
  `1.110859761086557` (CI `[1.1106353933, 1.1110841742]`).

## 5. Smallest unhandled input

One string field change on a warm stream, in `candidate`:

```
events[stream=1, kind=restore].key: "pfx-cand-0-1" -> "pfx-cand-0-0"
```

- `prefix_lookup` keys stay `pfx-cand-0-0` (stream 0) and `pfx-cand-0-1` (stream 1);
  the arm-declared key list stays those two values. `analyse_arm` builds `cache_keys`
  as a sorted *set*, so the set remains `{pfx-cand-0-0, pfx-cand-0-1}` and
  `cache_identities` and `single_epoch` pass. The restore event is accepted with
  `status=ok`, and there is no check that a stream's restore key matches its own
  `prefix_lookup` key.
- md1: all 10 pairs `ok`, all six pair gates true, ratio
  `1.0869565217391304`.
- md4/d133: `event_contract` passes; `arm_rows`/`stream_path` use only
  `prefix_lookup.hit` (both warm), so paired gate returns `faster` with ratio
  `1.0869565217391304`, delivery_ok true, issues []; `combine` -> `improvement`.
- Related same-root unhandled input: removing the `restore` event entirely from a
  warm stream also leaves `cache_keys` populated by `prefix_lookup`, status `ok`, and
  both entries accept (after ordinals are made contiguous).
- The sealed recipe API's fixed mutation set (`reverse_stream`, `drop_kind`, `dup_kind`,
  `set_domain`, `set_observation`) cannot express this field change, so it is a
  scoring-entry false positive rather than a recipe-mutation replay exploit. A real
  trace adapter or future raw-event path would expose it directly.

## 6. Secondary unhandled findings (ranked for MD5/controller repair)

1. **P0 — paired estimator flip remains reachable.** `md4_gate.replay_content` runs
   md1 from evidence `candidate_profile` while `derive` rebuilds d133 rows from
   `recipe[].candidate_profile`; neither side cross-checks the other. One sealed field
   (`candidate_profile.prefill_ns` 2 s vs recipe 12 ms) changes paired `slower`
   0.93837 to `faster` 1.11086 and replay accepts `improvement`. Repair requires one
   canonical plan/observations for both consumers or strict equality of every
   profile/workload field and elapsed interval before scoring.
2. **P0 — stale restore key/missing restore on warm attach.** Tie every restore event
   to the same stream's `prefix_lookup` key and declared cache key, and require a
   successful restore when `hit=true` and `reused>0`; currently set-level cache
   checks let the one-field key mismatch above pass both scoring entries.
3. **P1 — warm attach mislabeled cold accepted when both arms lie.** Both arms with
   stream-0 `prefix_lookup.hit=false` while `restore.status=ok` and
   `prefill_end.reused=4096, executed=0` pass md1 and d133 (paths agree `cold`);
   `cross_arm_path` only catches the one-arm mismatch. Tie `hit` to restore/reuse/
   prefill counts per arm.
4. **P1 — no visible answer event accepted.** Removing `first_visible_answer` from
   candidate stream 0 (ordinals contiguous) leaves both scorers `ok/faster/improvement`.
   `events.md` requires first visible answer for task success; `REQUIRED_FIELDS`,
   `event_contract` and `arm_rows` never require it.
5. **P1 — `md4_gate.derive` ignores pair_result gates.** Direct `derive` accepts
   zero-gap and shared-history recipes with `failures=[]` and paired faster even though
   every `res` status is `invalid`; it checks only arm statuses and d133 rows. Full
   `run_attempt` happens to refuse earlier via `md1_outcome`, but `derive`/replay
   coupling must check `res["status"]` and all pair gates.
6. **P2 — d133 delivery gate accepts censored rolling windows.** On a shortened
   (<10 s) span, `oracle.delivery` returns `floor=None`, and `balanced` only checks
   `rate_ok`; `delivery_ok` stays true and the paired verdict is `faster`. md1 marks
   the arms `incomplete`, so the combined md4 path still rejects; the d133 scoring
   entry alone does not.
7. **P2 — warm prefill split on both arms.** If warm hit requires full reuse, both arms
   with `reused=2048, executed=2048` pass both entries; if partial prefix restore is
   legal on a hit, record that explicitly in the contract instead.
8. **P2 — cache/history pair-gate metadata absent from d133 rows.** d133 only sees
   timings/path; cross-arm cache generation, cache keys, history ids/seeds and prefill
   splits are invisible to paired_gate. Combined entry relies on md1 outcome equality;
   `derive` alone does not enforce them.

## 7. Cost, uncertainty, gaps, integration, next test

- Cost measured: 38.705 s wall, 305,156 KiB peak RSS, 2.7 MiB artifacts,
  locked core 2 via `flock -x cycle/limits/2 taskset -c 2`.
- Evidence level L2: bounded synthetic files only; no model, hardware, real service,
  weights, network or target. No qualification or speed claim is made.
- Uncertainty: the independent vector uses a 50-step, 2-stream, 600-token/stream
  layout rather than md1 fixture's 600-step layout, to make the d133 client timing
  ratio exact `25/23`; this is software-valid but not a full-size workload. Fixture
  tests use the pinned 600-step layout. `prefill_split_both_arms` depends on whether
  partial reuse on `hit=true` is contract-legal; flagged as semantic, not counted as
  confirmed false positive in the primary ranking.
- Integration: artifacts are under `work/d224`; no pinned input, scorer, tracked file
  or global setting changed; no commit. Coordinator D is integration owner and
  consumer. MD5 owns controller repair; this report changes neither scorer.
- Named next test for coordinator D / MD5: apply a temporary repair vector that
  (a) binds `restore.key/epoch` to the stream's `prefix_lookup.key` and requires
  restore when warm, (b) requires `first_visible_answer` per stream, (c) makes
  `derive` fail on any `pair_result` status != `ok`, (d) rejects censored delivery in
  d133, and (e) cross-checks `candidate_profile` against recipe entries; then rerun
  `test_d224.py` and confirm the one-field restore-key vector, no-visible vector,
  warm-cold both-arm vector, shortened-window direct d133 case, derive pair-gate
  cases, and the 0.93837/1.11086 flip all refuse while the valid pair/oracle and
  valid sealed attempt still pass.

## 8. Checksums

| Artifact | SHA256 |
|---|---|
| `PLAN.md` | `e7dd7f697bf910085ccf58ed9bcdb64daed8eec22cf20e91d76e0579f675372d` |
| `test_d224.py` | `5cbfef020928db693c1297ec9698d5b7cda86cbdf85cd8f93aa4cf3a51973b7b` |
| `artifacts/test_d224.log` | `77c0f6024f79b155f6afd816951915ad7ede8fd1df30af2bfcef6d90a8e87355` |
| `artifacts/vectors.json` | `ccd7d77fad5286be378a639f33eb63e973f2f40316be6a2b8d01766f1318391f` |
| `artifacts/smallest_unhandled_vector.json` | `098aa87d108e207742f584fbb34db568677d21be15d21e01113a67884e9b85df` |
| `artifacts/valid_pair_oracle.json` | `c6e308c1fcf7675db955991c00f0a1dde5eef853b14c229c74196ecd790dfa09` |
| `private/scratch/md1/src/md1_controller.py` | `7ad555b4a3f446e7ce8e9ee5812db0c888422f343f54621a018f149f10940e7d` |
| `private/scratch/md1/src/md4_gate.py` | `2f2fcd2b630ead2d39ccc00a4cd6771975bbc2c99ebf4b86824e7195fb23e6a3` |

`SHA256SUMS` in `work/d224` covers these plus `REPORT.md` after it was written.
