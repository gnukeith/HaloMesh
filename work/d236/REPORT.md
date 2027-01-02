# d236 — v2 consumer delta over d194 v4 (MF8 interrupted/prefill/observed/accepted_uncommitted)

Core/lock 4, one job, sole output `work/d236`. Inputs read-only: `compare-v1/{mf8,mf6c,d194/candidate,d140,mf3,d165}`, `cycle/pinned/f15` (all manifests re-verified OK). Evidence: L3 host slices + L2 synthetic mutations + L1 fold identities; no engine/HIP/cluster/speed claim.

## Direct command for F

```sh
cd /workspace/HaloMesh/work/d236
ulimit -c 0 -f 16384; bash run.sh          # locks limits/4, taskset -c 4; exit 0 = all gates
```
Deliver to F: `consumer/validate_frames_v5.py` (+ `patch/consumer_v5_delta.patch`, v4→v5). Full run exit **0**:
`mf3_rc=0 pair_rc=0 v1_rc=0 v2_rc=0 overall_rc=0`. Evidence `out/{mf3_suite,paired_repro,v1_controls,v2_controls}.txt`, `out/{v1ctl,v2ctl}/summary.json`, `checksums.txt`.

## Decision

`validate_frames_v5.py` is the minimal v2 delta on d194 v4 (sha256 `ebca5d0a…` v4 untouched; v5 `dda0f186…`). It keeps every v1 path/assertion (v4==v5 exact on all 37 mf3 histories; d140 8 modes + 65 controls unchanged), accepts the real MF8 v2 producer with host-truth totals, and refuses malformed/truncated/mis-keyed v2 instead of ignoring it.

### Earliest incompatible field (v4 → v5)
| # | field / site | v4 (v1-only) | v5 |
|---|---|---|---|
| 1 | line 1 step `schema:"halomesh.spec_telemetry.v2"` (real MF8 `throw_mid`/`prefill`/`split_throw`) | first ERROR `bad_schema`, exit 1 (then `snapshot_schema`, `v2_key_on_v1_snapshot` on compact snapshot) | schema validated, v2 keys parsed; clean/exit0 if coherent |
| 2 | v1 frame + `interrupted`/`prefill`/`observed`/`accepted_uncommitted` | `v2_key_on_v1` ERROR | still `v2_key_on_v1` (schema must match keys) |
| 3 | v2 schema, zero v2 keys | `bad_schema` | still `bad_schema` |
| 4 | v2 census top-level `interrupted`/`prefill`; failed slot `observed` | ignored/rejected by schema | keys closed, types uint, placement `v2_key_misplaced`, unknown key `v2_census_key`, missing `v2_census_missing`, identity `v2_census_identity` (`committed+accepted_uncommitted == a+r+s+u`), `v2_census_facts_without_stream` |
| 5 | failed record `observed` + step `interrupted` | unknown token counts | fold state→record/step; mismatch `observed_without_interrupted`/`interrupted_record_sum`/`unrecorded_interrupted_streams`; `invalid.unmatched` disclosure → UNKNOWN `unattributed_interrupted`; verify-side `reached/accepted/verified_rows` and per-record delivery stay null |
| 6 | drain totals `committed+interrupted.committed+prefill.committed` | unknown/null | `total_committed`; drain-vs-steps `run_interrupted`/`run_prefill`/`prefill_without_step`/`drain_*_missing`; a110 `run_a110_identity`; snapshot `snapshot_v2`/`snapshot_v2_missing`/`snapshot_key`/`snapshot_v2_unknown`/`snapshot_prefill_slot` (disclosed unmatched → UNKNOWN `prefill_slot_unattributed`) |
| 7 | compact MF6/MF8 snapshot (no `schema`, has `diagnostics_ok`) with complete all-zero v2 block on v1 capture | `snapshot_schema` | accepted; any nonzero/partial v2 block → `v2_key_on_v1_snapshot` |
| 8 | `accepted_uncommitted` (MF8 append-throw) | absent | counted separately; identity `committed+au==a+r+s+u`; never folded into committed; blocks eligibility |
| 9 | null-identity failed record (`slot/alloc_gen/K/M/planned_*` null, `observed` present, dup/malformed) | schema reject | clean telemetry, UNKNOWN `null_record_identity` + `unknown_record_counts`, aggregates may carry internal keys only within null-record count |

### Exact verdict / exit / eligibility mapping
- **errors** (exit 1 always, also with `--allow-loss`): any ERROR — schema/key/type/identity/fold/ledger/truncation/empty/wrong generation/toolarge. `capture_validity=invalid`, `performance_eligible=false`, `task_success=null`.
- **loss** (exit 1; exit 0 with `--allow-loss` + WARNING, verdict stays `loss`): disclosed drop/missing frame/incomplete drain/generation_overflow. invalid & ineligible.
- **clean** (exit 0): consistent telemetry (including accounted interruptions, unknown callbacks, cancelled records). Still ineligible when any unknown/interruption/cancel/fail/accepted_uncommitted/delivery-incomplete; `task_success` always null.
- **Eligibility blocks added for v2:** `interrupted_streams` (blocks even when `delivery_accepted_total == total_committed`, i.e. everything delivered), `unknown_callbacks` (threw → outcome unknown), `accepted_uncommitted`, `v2_delivery_loss`→`delivery_incomplete`. Prefill alone is a separate accounted category: reported real `prefill`/`mixed` are clean+eligible; `prefill_throw`/`refuse_prefill`/`mixed_decode_throw` are ineligible.

## Expected vs observed tests (all exit codes from subprocess)
- **v1 separately**: mf3 suite 37/37 pass (`cases=37`, `d90_missed_discriminating=24`); d140 base reproduced, v5 matches on 8 modes + 65 mutations (29 negatives kept, 33 gaps closed errors, 3 rebuild clean); v4==v5 differential on all 37 histories: 1049 checks 0 fail (verdict/codes/validity/eligibility/old accounting/run keys identical); strict v1 null→0 `unknown_as_value`, snapshot v2 key `v2_key_on_v1_snapshot`, v2 schema no key `bad_schema`, loss→allow-loss; real compact v1 normal/split/cancel clean exit0. (V1 run total/callback stay null on failed/cancelled; snapshot_ledger_absent GAP on compact snapshots missing records/bytes counters, no eligibility effect.)
- **v2 separately** (`tests/v2_controls.py`, 71 cases, **733 checks, 0 fail**):
  - mf6c EXPECTED all 11 fixtures read exact `consumer_must_read`: throw6 4+2=6/7 callbacks/unk1; throw0 0+0=0/1/unk1; prefill 0+1=1/1; replay 4/4; reentry6 4+2/7; v1 normal/split/missing/refuse2 unchanged.
  - real MF8 host (d165 `host.cpp`, rebuilt f15+mf2+mf6c+mf8; 26 modes): every v2 case totals == host `history/calls/ack/refused`, e.g. throw_mid 6/7/6/0, throw_early 0/1/0/0, prefill 1/1/1/0, mixed 13/13/13/0, split_throw 93/94/93/0 (split details/end schema v1, drain v2), mixed_decode_throw 5/6/5/0, append_throw5 5/6/6/0 with au=1, append_throw0 0/1/1/0 au=1, malformed_slot 8/8/8/0 null-identity record, dup_slot_throw 6/7/6/0 both null identity, prefill_throw 0/1/0/0, refuse_prefill 1/1/0/1 refused total, cancel/cancel_emit v1 clean+unknown, overflow_cap loss producer_drop, malformed_prefill clean+UNKNOWN prefill_slot_unattributed, manygens_prefill loss+generation_overflow.
  - adversarial coherent-ledger cases: truncated final line `invalid_json` errors; lost final newline `truncated_line`; dropped step `frames_missing`+snapshot deltas; zero-length & blank `empty`; wrong generation `generation_identity`; wrong detail key `detail_identity`; inconsistent counter `run_interrupted`+`snapshot_v2`; inconsistent snapshot `snapshot_v2`; observed fold `interrupted_record_sum`; identity break `v2_census_identity`; v2 key on v1 `v2_key_on_v1`; v2 schema no key `bad_schema`; unknown census key `v2_census_key`; misplaced top-level au `v2_key_misplaced`; failed committed null→0 `unknown_as_value`; disclosed drop loss exit1/allow-loss exit0 WARNING; combined split detail drop `end_counts`; missing snapshot v2 `snapshot_v2_missing`; extra snapshot key `snapshot_key`; frame >65536 `frame_too_large`; bytes ledger `byte_ledger`.

## Cost / uncertainty
Validation process median (7 runs, core 4): mf3 healthy v4 27.3 ms, v5 31.1 ms (+3.8 ms, ~1.14x, interpreter-startup dominated); v2 throw_mid v5 28.9 ms. Full `run.sh` ~ under 2 min (rebuild hosts + mf3 37 + d140 73 + 71 v2 cases). Limitations: single rank host slices, no linked engine/real logits/RNG; MF6 compact snapshot lacks records_written/bytes (GAP); MF8 d165 snapshot omits `*_accepted_uncommitted` wire fields (MF8 REPORT #8) so snapshot AU compare only when present; MF6 snapshots omit `slot_prefill` (sums uncheckable; totals still checked); per-record verify actuals remain unknown even with observed (by design).

## Gaps / next named test
- No real multi-step v2 capture with accepted_uncommitted + cancelled + unknown callback + prefill in one run; next test for **F**: feed v5 a 2-step combined MF8 capture (append_throw + prefill + cancel) and cross `total_committed/au/callbacks` against an independent per-record ledger; then swap `validate_frames_v4.py`→v5 in the full d140/mf8 integration path.
- No approval claimed; paired independent review remains F/coordinator.
