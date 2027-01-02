# d194 — MF7 consumer repair: exit statuses, clean telemetry vs task success/eligibility, MF8 v2-key refusal

Lane F consumer (assigned lock 1, core 1), sole writable dest `work/d194` in the
isolated worktree. Inputs read-only (`compare-v1/{mf7,mf3,d140,mf8,mf6c,mf2,d165}`,
`cycle/pinned/f15`, `cycle/d90`); every input manifest still verifies OK after the
run. No network, devices, services, model weights, tracked edits, or commits.
Dev CPU only; evidence level **L3 host / L2 source inspection** (no inference or
speed claim).

## Decision

Deliver `candidate/consumer/validate_frames_v4.py` (delta `patch/consumer_v4_delta.patch`
from MF7 v3: 10 hunks, +64/−14, 7,516 bytes) plus the repaired harness in
`candidate/tests/`:

1. **Wrapper exit statuses are no longer masked.** `tests/run_all.sh` folds both
   mf3 suite exit codes and every other step into its own exit code.
2. **`verdict` describes telemetry validity only** (`errors > loss > clean`).
   UNKNOWN findings still exist, keep every unknown quantity `null` (never zero),
   never downgrade the telemetry verdict, and block `eligibility.performance_eligible`
   with explicit block reasons and `required_independent_record`. `task_success`
   is always `null` and stdout prints `task_success=unknown`. This restores mf3's
   original 37 expectations (`cancelled_failed`, `combined` = clean / exit 0)
   without accepting absent information, and keeps D140's 65 controls closed.
3. **MF8 v2 facts are refused on the v1 reader path.** A v1 frame carrying an MF8
   v2 key is `v2_key_on_v1`; a v1 snapshot carrying v2 keys is
   `v2_key_on_v1_snapshot`; a v2-schema frame is `bad_schema` (existing check).
   Measured as a real gap on MF7 v3: coherently injecting `interrupted` into a
   normal step or `interrupted_streams` into its snapshot read `clean`, exit 0.
4. **Strict regressions added.** `tests/strict_regression.py` (18 rows: clean
   telemetry vs eligibility vs task success, invalid success, unknown-as-zero,
   v2-key rejection, --allow-loss exit statuses) and
   `tests/wrapper_exit_control.sh` (a failing mf3 suite must make the wrapper exit
   nonzero).

Hand to **coordinator F** for independent paired review. No approval claimed.

## 1. Reproduced original MF7 defect

Copy `compare-v1/mf7` to `work/d194/mf7_orig`, change only resource pins
(`limits/3`→`limits/1`, `CORE=3`→`CORE=1`) in the two runner scripts, run
`bash tests/run_all.sh`. Log: `out/mf7_orig_run_all.txt`.

Result: **wrapper exit 0** while both suites failed:

```
wrapped_rc=0
paired_repro_rc=0 mf3_suite_base_rc=1 mf3_suite_patched_rc=1 compact_rc=0 ...
cancelled_failed ... verdict=unknown exit=1 ... FAIL
combined         ... verdict=unknown exit=1 ... FAIL
```

Two causes, both verified:
- `run_all.sh` stored `base_rc` and `patched_rc` but never folded them into `rc`;
  `exit "$rc"` stayed 0.
- MF7 v3 included `UNKNOWN` in the verdict chain, so the `unknown_record_counts`
  finding on healthy histories containing failed/cancelled records produced
  `verdict=unknown` / exit 1 where mf3's original expectations are clean / exit 0.

## 2. Frames and MF8 schema inspection — contract boundary

**No v1 field distinguishes the failed-record cases.** Real frames generated in
this run for mf3 `cancelled_failed`, `combined` and D140 `throw` all carry failed
records with the same v1 vocabulary: `K`/`M`/`planned_proposed`/`planned_verify_rows`
are uints; `reached`, `accepted`, `committed`, `verified_rows`, `delivered_*`
are `null`; `stop="unknown"`. Cancelled records are the same with plan fields
possibly null (producer cancellation without a plan). In D140 `throw` the host
committed 6 tokens while the frame totals only 4; a planned-never-completed
failed stream may have committed 0. The frame does not say which. Therefore:

- **Irreconcilable at the single-verdict level on v1.** mf3 requires
  `verdict=clean` for `cancelled_failed`/`combined`; MF7's old
  `pair_repro.py` required `verdict != clean` for `throw` and
  `throw_rebuild_control == "unknown"`. Both histories contain the same
  failed-record null class and no v1 bit separates them. No reader can satisfy
  both literals without an unjustified shape heuristic (e.g. step status), which
  would still be guessing absent information.
- **Resolved by the separation the assignment names:** telemetry cleanliness
  (`verdict`, `capture_validity`), task success (`task_success`, always unknown
  from frames; D140: "clean is capture validity, not task success"), and
  performance qualification (`eligibility.performance_eligible`) are separate
  fields. The unknowns stay `null`, are reported as findings, and block
  eligibility; they are never zero-filled.
- **What v1 cannot supply is supplied only by MF8's v2 schema.** Inspected
  `compare-v1/mf8/patch/mf8_producer_repair.patch`, `mf8/REPORT.md`, and
  `mf6c/interface/INTERFACE_F.md` (source-only; MF8 suite was not rebuilt/run
  here). MF6/MF8 v2 adds step/summary/end `interrupted` and `prefill` censuses,
  failed-record `observed`, `accepted_uncommitted` inside those census blocks,
  and snapshot `interrupted_*`/`prefill_*`; schema is `halomesh.spec_telemetry.v2`.
  INTERFACE_F §2 says a reader that does not implement §3 must reject a v2 frame
  visibly; §5 also requires rejecting a v2 key on a v1 frame or a v2 frame
  without a v2 key. MF8's next-consumer rules (adopt
  `committed + accepted_uncommitted == a+r+s+u`; null identity = unattributable;
  `interrupted == sum(failed observed)`; detail/end always v1) are v2 consumer
  work, not implemented here; the v1 reader refuses v2 facts instead of ignoring
  them.

## 3. Minimal reader delta (v3 → v4)

- Verdict chain: `errors > loss > clean`; exit status restored to v2 convention:
  1 on any ERROR; 1 on any LOSS unless `--allow-loss`; 0 otherwise (telemetry
  gate, not qualification gate).
- `UNKNOWN` severity retained in `findings` and `unknown_findings`; accounting
  unknown slots remain `null`; `eligibility()` continues to add
  `unknown_accounting` and per-run blocks (`unknown_record_counts`,
  `steps_without_telemetry_record`, `callback_time_unaccounted`) plus
  `required_independent_record`.
- `task_success: null` added to JSON; stdout prints `task_success=unknown`; a new
  UNPROVEN bullet states frames cannot establish task completion/client receipt.
- New fail-closed v1-vs-v2 guards: recursive `V2_FRAME_KEYS =
  {interrupted, prefill, observed, accepted_uncommitted}` on a v1 frame →
  `v2_key_on_v1`; snapshot keys starting `interrupted_`/`prefill_`, equal
  `accepted_uncommitted`, or ending `_accepted_uncommitted` →
  `v2_key_on_v1_snapshot`. No v2 fact is read or folded into v1 totals.
- Every existing check, code, count-type rule, record-plan rule,
  `unknown_as_value`, compact-alias handling and 4096/65536-byte gate is
  preserved unchanged. No producer value field was added to the reader
  (field inventory unchanged: 103 read names, 21 residue reader-internal).

## 4. Wrapper fix

`tests/run_all.sh` now:

- records `base_rc` and `patched_rc` and marks `rc=1` on either being nonzero
  (original build failure still exits 2);
- keeps all original steps and exit statuses (pair repro, both 37-case suites,
  compact alias, field inventory + injection, overhead, unknown-key control,
  patch verification), adds strict regression (step 9), patch v3/v4 verify
  (step 10), and wrapper invalid-success control (step 11);
- prints every step's rc and `overall_rc`, exiting nonzero on any failure.

## 5. Verification (run after the final code state)

Candidate run: `bash work/d194/candidate/tests/run_all.sh` (core 1, lock 1,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=candidate/out`).
Clean full run exit **0** (`out/candidate_run_all.txt`, 289 s wall):

```
paired_repro_rc=0 mf3_suite_base_rc=0 mf3_suite_patched_rc=0 compact_rc=0
field_inventory_rc=0 no_invented_fields_rc=0 overhead_rc=0
unknown_key_control_rc=0 strict_regression_rc=0 patch_rc=0 wrapper_control_rc=0
overall_rc=0
```

| Check | Result | Evidence |
|---|---|---|
| MF3 37-case suite, pinned f15 | `cases=37`, `all checks passed`, exit 0; `cancelled_failed`/`combined` verdict clean exit 0; all 27 negatives rejected with expected codes; `d90_missed_discriminating=24` | `out/candidate/mf3_suite_base.txt` |
| MF3 37-case suite, MF2-patched | identical `cases=37`, `all checks passed`, exit 0 | `out/candidate/mf3_suite_patched.txt` |
| D140 65 controls | base harness reproduces D140 (`failures: 0`, 65/65); v4: 29/29 previously rejected kept (nonzero exit), 33/33 mutated gaps now `errors` exit 1, 3 unmutated rebuild controls clean telemetry; positives `normal/split/reuse` clean+valid+eligible; `throw` clean/valid/exit0 with `unknown_record_counts`, `unattributed_commits_unknown=null`, `committed_tokens_run_total=null`, eligible false; `prefill` clean/valid/exit0, 2 unknown findings, run total null, callback measured 4e-5 s, eligible false; `incomplete` errors exit1 | `out/candidate/paired_repro.txt`, `results_paired.json` |
| Compact split summary | unchanged compact clean (`cb` from terminal); accepted+1 `errors` (`run_delivery,snapshot_delivery,total_regression`), base clean | `out/candidate/compact_alias_control.txt/json` |
| No invented fields | 103 read names, 908 observed, 21 residue (all reader-internal); 1,722 injection trials (777 normal + 945 throw), 0 report changes, failures 0 | `out/candidate/field_inventory.txt/json`, `no_invented_fields.txt/json` |
| Unknown-key origin | snapshot string `count_type` new; census string inherited; unknown snapshot uint unchanged; failures 0 | `out/candidate/unknown_key_control.txt/json` |
| Validation overhead | median of 7 process runs: normal 1.167x, split 1.208x, reuse 1.191x, throw 1.163x, prefill 1.139x v4/base; worst 1.208x; interpreter-startup dominated, validation cost only | `out/candidate/overhead.txt/json` |
| Patch verify | original mf7 patch: mf3 v2 (940f8406…) → candidate v3 (cccc936b…, byte-identical); d194 delta: pristine v3 → v4 (ebca5d0a…, byte-identical); unrelated d90 reader rejects delta; v4 10 hunks +64/−14 | `out/candidate/patch_verify.txt` |
| Wrapper invalid-success control | forced failing suite flow with all other steps real/0: wrapper rc **1**, summary `mf3_suite_base_rc=1 mf3_suite_patched_rc=1`, other steps 0; control itself passes | `out/candidate/wrapper_exit_control.txt`, `wrapper_control_result.txt`, `wrapper_control_inner_run_all.txt` |
| Strict regression | 18 rows, failures 0 (below) | `out/candidate/strict_regression.txt/json` |

Strict rows (all `task_success=null`; exit/verdict/validity/eligible/unknown):

- `mf3suite_{cancelled_failed,combined}` and both patched variants: exit 0,
  `clean`, valid, ineligible, unknown_findings 1 (`unknown_record_counts`);
  accounting has `unknown_records >= 1`, `accounting_complete=false`,
  `committed_tokens_run_total=null`, `unattributed_commits_unknown=null`,
  `unattributed_commits_recorded=0`, measured `committed_tokens` uint;
  block reasons include `unknown_accounting`, `unknown_record_counts`,
  `accounted_failure`; `required_independent_record` non-empty.
- `mf3_healthy_inline` (clean, complete, exit 0) and `mf3_delivery_refused`
  (clean, complete, exit 0, ineligible with `delivery_incomplete`): clean
  telemetry does not imply performance eligibility.
- `d140_normal` clean/valid/exit0/eligible; `d140_throw` clean/valid/exit0/
  ineligible with unknown nulls; `d140_prefill` clean/valid/exit0, unrecorded
  step + measured callback, run total null, ineligible.
- **Invalid success refused:** `cancelled_failed_committed_zero` (null→0 coherent
  mutation) `errors` exit 1 with `unknown_as_value`;
  `v1_frame_with_v2_key` (`interrupted` on a v1 step) `errors` exit 1 with
  `v2_key_on_v1`; `v1_snapshot_with_v2_key` (`interrupted_streams`)
  `errors` exit 1 with `v2_key_on_v1_snapshot`; `v2_schema_without_key`
  `errors` exit 1 `bad_schema`; real `mf6c/fixtures/throw6` v2 capture+final
  `errors` exit 1 with `bad_schema,snapshot_schema,unknown_record_counts,v2_key_on_v1_snapshot`.
- **Exit statuses preserved:** `generation_overflow` `loss` exit 1 normally,
  exit 0 with `--allow-loss` (verdict stays loss, WARNING printed, ineligible);
  `incomplete` `errors` exit 1 with and without `--allow-loss`.

Input manifests (pinned/f15, mf7, mf3, d140, mf8, mf6c, mf2, d165) reverified
OK after the run. `d90/validate_frames.py` sha256
`6ca2a7dcb1963a33a6902e1388667a22c1484253826953901dd3ace413c86ea9`, untouched.

## 6. Disproof

| Falsifier | Observed |
|---|---|
| wrapper still returns 0 when a suite fails | wrapper control: failing suites + all other steps 0 → rc 1 |
| any original mf3 expectation or exit status changes | 37/37 pass both producers; clean exit 0, errors/loss exit 1; 27 negatives rejected |
| any D140 mutated inconsistency accepted clean or exit 0 | 33/33 `errors`, exit 1; 29/29 negatives kept; base harness still reproduces D140 |
| unknown rendered as number / eligible / task success | throw/cancelled/combined `null` + ineligible; null→0 `unknown_as_value`; `task_success=null` everywhere |
| v1 frame/snapshot carrying MF8 v2 facts accepted | `v2_key_on_v1` / `v2_key_on_v1_snapshot`, exit 1; real mf6c v2 fixture rejected |
| reader depends on an invented field | 103 read names, 21 residue reader-internal, 1,722 injections no change |
| patch does not reproduce reader | v3 and v4 both byte-identical at fuzz 0; unrelated reader rejected |
| `--allow-loss` relaxes an ERROR | incomplete errors exit 1 with allow-loss |

## 7. Negative results, changes to MF7-internal expectations, limits

- **MF7-internal `pair_repro.py` expectations changed deliberately** (none of
  mf3's 37 or D140's 65 expectations were changed): `throw` and `prefill` now
  require clean telemetry + valid + exit 0 with unknown findings/null accounting
  and ineligibility instead of `verdict != clean`; `throw_rebuild_control`
  requires clean telemetry + unknown record counts/null/ineligible instead of
  `verdict == "unknown"`; the 33 mutated gaps now require `errors` + exit 1
  (stronger than "not clean"). If the coordinator requires those old literals in
  addition to mf3's clean/exit 0, the contract is irreconcilable on v1 frames
  (see §2).
- **Decision for callers:** clean telemetry with unknown accounting exits 0
  under the restored v2 exit convention. Qualification must read
  `eligibility.performance_eligible` / `block_reasons` / null accounting, not
  exit status alone. This is asserted by strict regression.
- **v1 limits stay explicit:** failed/cancelled commits and delivery are
  unknowable from v1; only MF8 v2 (`observed`/`interrupted`) or an independent
  per-record ledger resolves them. A pure-prefill step has no v1 record; v4
  keeps run total null, `accounting_complete=false`, `scope=recorded_steps_only`,
  callback measured from terminal, and `unattributed_commits_unknown=0` over the
  recorded (zero) steps while the run total stays null (unchanged from v3).
- **v2 consumption not implemented:** v1 reader fails closed on v2 schemas/keys;
  adopting MF8's rules (a)–(d) and `accepted_uncommitted` identity is a separate
  consumer task.
- MF8 source was inspected, not executed; the real v2 fixture used is the
  assigned `mf6c/fixtures/throw6` capture/final. No model, weights, GPU, cluster,
  network, or task-success claim. Transient runner output grows to ~109 MiB
  during injection/wrapper control (1,722 trial captures + a full harness copy);
  the delivered `work/d194` tree was pruned to ~604 KiB of source and summary
  evidence. Validation cost table above is process-level only.

## 8. Artifacts and hashes

| Path (relative to `work/d194`) | SHA-256 / note |
|---|---|
| `PLAN.md` | pre-implementation plan |
| `REPORT.md` | this report |
| `candidate/consumer/validate_frames_v2.py` | `940f84060c9c5116f77e1b65cc0b015fa7c6c8f5f067c8773ecf75fb9a985b07` (mf3 base) |
| `candidate/consumer/validate_frames_v3.py` | `cccc936b68ed6edd3a2cf220299e2ae457ae96894007870a79468cd4edfe8140` (mf7 v3) |
| `candidate/consumer/validate_frames_v4.py` | `ebca5d0ac92d8d866a6423b96e50f3e6007ce8c5602c0181ca41055c3a65623d` (repaired) |
| `candidate/patch/consumer_v3.patch` | `d2dfcf45798abf86c9a8f283fb80139cadf597236ed6fc45aa0420db4c69c532` (mf7 input patch) |
| `candidate/patch/consumer_v4_delta.patch` | `498f278a71ed003ed767b9f56595a5576fe391b5bbffa13c4db926b827646d29` |
| `candidate/tests/strict_regression.py` | `fcf9db07294d3f3b94ede3261dde06cba171c4e5e5bc6a3ed89701250f33a528` |
| `candidate/tests/wrapper_exit_control.sh` | `53fe87dd65f260260f8190d8da3c677f16ccd0f4b2cb6b3c73ac9d87a1ed229f` |
| `candidate/tests/run_all.sh` | `df893ae3f4f3abeb8cbae574e47c1f44f4a629cff8e46d994fda9465b3f01b81` |
| `out/mf7_orig_run_all.txt` | original MF7 wrapper reproduction (exit 0, suites rc 1) |
| `out/candidate_run_all.txt` | clean candidate run (exit 0) |
| `out/candidate/*` | per-step logs and JSON evidence |
| `checksums.txt` | SHA-256 of every candidate source, tests, PLAN/REPORT, evidence |

Reproduce: `bash work/d194/candidate/tests/run_all.sh` (writes into
`candidate/out`; rerun regenerates all captures/reports; prune `candidate/out`
afterward to keep the tree small). Nothing is committed.
