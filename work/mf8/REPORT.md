# mf8 — MF6 producer delta repair (producer side; consumer = coordinator F)

Core 10, one job, `flock -x .../limits/10 taskset -c 10`. Inputs read-only: `pinned/f15`,
`compare-v1/{a110,mf2,mf3,mf6c,d140,d165}`. Everything written is under `work/mf8`.
[Local workflow details omitted.]
nothing committed.

## Decision

The five producer-side defects D165 named on the MF6 producer are repaired in **one delta**
(`patch/mf8_producer_repair.patch`, 2 files, 27 hunks) on the exact MF6 pin. With D165's
oracle, host and mutation suite **unchanged**, the repaired tree clears 11 previously flagged
cases, keeps all 25 clean cases clean, keeps every capacity and contract limit, and leaves the
v1 frame stream byte-identical on a clean run.

## Pin under repair (rebuilt from source + patches, `patch --fuzz=0`, rc=0)

| tree | composition | role |
|---|---|---|
| `mf2tree` | `pinned/f15/candidate` + `mf2/patch/mf2_producer_accounting.patch` | negative control |
| `mf6tree` | `mf2tree` + `mf6c/patch/mf6_producer_observation.patch` | failing old repro |
| `mf8tree` | `mf6tree` + `patch/mf8_producer_repair.patch` | this delta |

## What changed, and why it is the minimum

1. **v2 split schema + sticky state** — `write_aggregate_end`, `write_by_s_detail`,
   `write_slot_detail`, `write_gen_detail` declared `schema_id(run_v2())` while writing no
   v2 key, and `run_v2()` is run-sticky, so one interrupted step poisoned every later
   aggregate's details and terminator. They now declare the schema of the keys they actually
   carry (`schema_id_no_v2_key()`). No run-wide flag decides a frame's schema any more.
2. **Malformed slot attribution** — `note_stream_observed` folded facts into `interrupted`
   with no record and no `invalid.unmatched` increment. An observation with no planned record
   is now counted in `invalid.unmatched` **and** attributed to a record whose identity and
   planned work are `null`: `slot:null, alloc_gen:null, K:null, M:null, planned_*:null`,
   verify-side actuals still `null`, `stop:"unknown"`, plus the `observed` census. Impossible
   attribution is null, never a plausible key and never a plausible zero. When the record table
   is full the record cannot be created; the facts stay unattributed and are disclosed by
   `invalid.unmatched`.
3. **Duplicate (slot, alloc_gen)** — `add_stream` marks every record sharing an identity as
   identity-unknown and the frame publishes `"slot":null,"alloc_gen":null` for them. Internal
   attribution (deterministic in plan order) and per-slot aggregates are unchanged; a reader can
   no longer be handed two records with one key.
4. **Interrupted append** — `accepted` was counted before `history.append`, so an append that
   threw left a census claiming a delivery that never became a commit and broke the a110
   identity silently. A new `accepted_uncommitted` bucket (callback returned 0, token never
   appended) keeps both facts, inside the existing v2 census blocks, so
   `committed + accepted_uncommitted == accepted + refused + suppressed + unattempted`.
   No fact is erased and no existing key changes meaning.
5. **Kind-3 cancellation** — the plain path classified `meta.kind != 0` as prefill while the
   callback flag uses `kind == 1`, so a cancelled row carrying a token was booked as prefill
   work. The real plan builder never creates rows for a kind-3 slot
   (`engine.cpp:1915 plan.slots.push_back(meta); continue;`) and the run builder rejects a
   cancelled sequence, so a kind-3 row is a malformed plan: it is now rejected with
   `HM_ENGINE_E_PROTOCOL` **before** any token is emitted and **before** any census is armed,
   through the real `hm_engine_step_batch` status boundary. The remaining classification is
   `meta.kind == 1`, identical to the callback flag.

Not changed: any v1 key, meaning, order or formatting; the 4096-byte split-piece bound; the
65536-byte record bound; `kMaxSlots` (256) record table; the 256-row generation table;
`runtime.map`; public headers; exported symbols; model/token path; weights; sampler. No
activation switch, env knob or secondary flag was added — every repair is unconditional.

## Corrected vs failing old repro (D165 matrix, unchanged oracle, 42 cases x 3 trees)

| case | MF6 (old repro) | MF8 (this delta) |
|---|---|---|
| malformed_slot / malformed_oob / malformed_plain | unrecorded_interrupted_streams, unattributed_interrupted_committed, interrupted_record_sum_accepted | **strict clean** |
| malformed_slot_throw | + unmatched_not_counted, interrupted_record_sum_unknown | **strict clean** |
| dup_slot / dup_slot_throw | duplicate_record_identity | **strict clean** |
| cancel_emit | host_prefill_callbacks_mismatch, host_prefill_committed_mismatch, host_step_prefill_* | **strict clean** (status 3, no token, no prefill census) |
| split_throw / split_mixed | v2_without_v2_key (49 details + end) | **strict clean** |
| reentry_orphan | unrecorded + unattributed | **strict clean** |
| reentry_orphan_split | unrecorded + unattributed + sticky v2 detail poison | **strict clean** |
| manygens_prefill | generation_overflow + v2_without_v2_key | generation_overflow only |
| overflow_cap | 6 codes incl. v2_without_v2_key | 5 codes, v2 one gone; drop/missing-step kept |
| 25 clean cases | clean | clean (unchanged) |

Full table: `out/mf8_evidence.txt`, `out/mf8_results.json`. `test/mf8_summary.py` asserts all
of the above and reports `failures: 0`.

## Negative controls and disproof

- **MF2 tree** (no observation) still fails exactly the missing-fact cases; it is the control
  that the fixture and the oracle discriminate against.
- **D165 pinpoint mutations**: 11/11 pass on MF6 **and** on MF8, base capture strict clean on
  both (`logs/mutations_mf6.log`, `logs/mutations_mf8.log`). The mutation definitions and the
  oracle are the input files, unmodified; only the tree under test and the output directory are
  redirected (`test/mf8_mutations.py`).
- **Producer-side fixture** (`test/mf8_fixture.py`, driven through `hm_engine_step_batch`
  return codes): `mf2 checks=1783 failures=7`, `mf6 checks=1784 failures=729`,
  `mf8 checks=1787 failures=0`. It asserts the kind-3 status boundary, strict null on
  unattributable records, no duplicate record identity, the append bucket and its identity, and
  the frame-local schema rule on split and sticky-state cases.
- **Prior suites**: `mf2_telemetry_controls` 587 checks / 0 failures and `mf2_step_controls`
  90 / 0 on all three trees; upstream `test_spec_telemetry` 108440 / 0,
  `test_spec_telemetry_f10` 173 / 0, `test_step_profile` 28 run / 0 failed on the repaired tree.
- **v1 strictness**: clean-run frame stream `cmp`-identical, `mf2` vs `mf8`, 11576 bytes.

## Overhead (host microbench, 5 reps, core 10, thread-CPU clock; observed delta only)

| harness | telemetry | MF6 median | MF8 median | delta |
|---|---:|---:|---:|---:|
| `TokenSink::emit` 4-token streams (5M tok) | off | 3.89 ns/tok | 3.76 ns/tok | -0.13 (-3.3%) |
| same | on | 5.51 ns/tok | 5.33 ns/tok | -0.18 (-3.3%) |
| full synthetic step 2 slots x 4 (30k, /dev/null) | off | 273.40 ns/step | 249.80 ns/step | -23.60 (-8.6%) |
| same | on | 5906.90 ns/step | 6050.20 ns/step | +143.30 (+2.4%) |

The only per-token change is one exception landing pad around `history.append`; it is not
measurable (emit delta negative in both of two independent 5-rep runs). The step-on figure is
noise-dominated — min/max spread in that run is 5720..10063 ns/step against a 143 ns delta, and
an earlier independent run gave +0.21% for the same cell, i.e. the sign flips. **No speed claim
is made and no hot-path work was added beyond the landing pad.** The plan-time duplicate scan is
O(records) once per stream per step, never per token; in the real engine that is <= 496
comparisons per step.

## Known limitations (kept on purpose, not papered over)

1. **Append-throw stays flagged by the unchanged D165 oracle.** The oracle checks the old
   identity `committed == a+r+s+u`; the repaired producer publishes the exact reason
   (`accepted_uncommitted: 1`) and the new identity
   `committed + accepted_uncommitted == a+r+s+u`. A v3 consumer must adopt it; the case is now
   named and quantified instead of silent.
2. **`malformed_prefill`** keeps `prefill_slot_unattributed`: an out-of-range prefill slot has
   no per-slot home, and `slot_prefill_census(s)` has no index for it. The totals keep the
   facts and `invalid.unmatched` now discloses the loss.
3. **`overflow_cap`** keeps its drop/missing-step codes: the 256-record table and the 65536-byte
   record bound are contract, so an oversized step frame is still dropped and accounted.
4. **`manygens` / `manygens_prefill`** keep `generation_overflow` (256-row generation table,
   d124 B3).
5. **Spec-path kind-3** cannot be exercised by the D165 harness (the spec slice's `prefill` flag
   is computed outside the extracted region) and is unreachable from the real plan builder. If a
   host injects one, the orphan repair gives a null-identity record instead of a hard reject.
6. **`invalid.unmatched` counts events, not streams**: an orphan stream that both attempts
   completion and publishes counts twice. Stream counts must come from `interrupted.streams` or
   from record-level `observed`.
7. **Consumer-visible v2 shape change**: the `interrupted`, `prefill` and record `observed`
   blocks gain `accepted_uncommitted`, always present. `mf6c/fixtures/EXPECTED.json` encodes the
   pre-repair v2 shape and was not edited (input); its owner must regenerate it.
8. **Snapshot wire**: two words (`W_INT_UNCOMMITTED`, `W_PRE_UNCOMMITTED`) are appended before
   `W_COUNT`, so existing word indices are unchanged; `d165/host.cpp` does not print them, so
   they are absent from the D165 snapshot comparison.

## Hypothesis vs rival

H: all five defects are producer-side and repairable without touching v1 keys or consumers.
Rival: the malformed-slot and duplicate facts need a new v1 field. Rejected: null identity and
null planned work are already the v1 vocabulary for an unidentifiable record
(`note_cancel_impl`), and `invalid.unmatched` already exists for "no planned record".

## Evidence level

L3 host slices of the real producer units (d165 `extract.py` verbatim regions plus the whole
`spec_telemetry.hpp`) + L2 synthetic matrix + L1 fold equations. No HIP, no real logits or RNG,
no workload, no multi-rank snapshot race, no linked engine binary, no cluster. Malformed slot,
kind-3 and duplicate plans are host-injected; the real engine caps 32 slots and cannot reach
them.

## Next named consumer

**Coordinator F**, for the consumer side: (a) adopt
`committed + accepted_uncommitted == a+r+s+u`; (b) treat a record with null identity as
unattributable rather than as slot 0; (c) keep requiring `interrupted` to equal the sum of
failed-record `observed`; (d) treat `aggregate_detail` / `aggregate_end` as v1 always.
No approval is claimed here: paired independent review under `review policy` remains the
coordinator's.

## Reproduce

```sh
bash work/mf8/run.sh
```

Stages: input manifests -> rebuild the three pins -> extract + build -> prior suites and v1
identity -> upstream telemetry tests -> D165 matrix -> corrected-vs-old summary -> producer
fixture -> mutations -> overhead -> checksums. Exit 0 only when every gate passes.
