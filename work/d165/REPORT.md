# d165 — independent MF6 observation challenge (Consumer F)

F independent challenger, core 4 (`limits/4`, one job), own tree only. Inputs read-only:
`pinned/f15` + `mf2/mf3/mf6c/a110/d140`; working copies built from `pinned/f15` + MF2 patch
(`src/mf2tree`, negative control) and + MF6 producer patch (`src/mf6tree`). Host slices are verbatim
(`extract.py`); compiler `-std=c++20 -O3 -DNDEBUG -fno-fast-math -ffp-contract=off -Wall -Wextra -Werror`.

## Decision

MF6's per-event census is **exact for the normal/interrupted/prefill/reentry core**: 25/25 intended
clean cases strict-clean vs host truth; 42 cases × 2 trees, 11/11 pinpoint mutations. The oracle
found **8 named edges** where a totals-only reader (`mf6_account` view) says clean but a strict
consumer must not: split detail/end schema, unrecorded `interrupted` streams (worse when the throw
path skips `invalid.unmatched`), malformed prefill slot, kind-3 cancel row classified prefill,
append-throw a110 break, capacity-overflow step loss, generation overflow, duplicate slot/gen.
No `sink.stream` leak or next-step count poisoning; only sticky `run_v2()` poisons a later split
aggregate's detail/end (and that is defect F1).

Reproduce from repo root:

```sh
bash work/d165/run.sh
```

Outputs: `out/results.json`, `out/evidence.txt`, `out/mutations.json`, `logs/bench_summary.txt`,
`logs/oracle_mf6/<case>.log`; checksums in `checksums.txt`.

## Source-derived invariants the oracle checks

1. Per commit one bucket: callback absent/refused/suppressed/accepted/unknown; `committed` only after
   `history.append` (forward.cpp:2904-2907); throw increments `unknown` only (2861-2871).
2. Stream census `committed = a+r+s+u` (spec_telemetry.hpp:224-229); `callbacks = a+r+unknown`
   summed over completed delivery + `interrupted` + `prefill`; unknown never folded into commit.
3. Step record fold (`write_slot`/`build_step` 2200-2350): completed sums = step committed/proposed/
   reached/accepted/verify_rows/wasted/outcomes; failed keeps nulls + optional `observed`; cancelled
   nulls; `S = completed+failed`; delivery fold only completed; `unverified.failed/cancelled` fold.
4. `interrupted` = failed-record `observed` sum **plus** orphan streams (`note_stream_observed`
   always `add_stream`, 1725-1739); diff = unattributed streams/facts. `invalid.unmatched` should
   count unmatched completion (1844); note throw path never calls `complete_stream`, so destructor
   `note_stream_observed` has no unmatched increment.
5. Schema local: v1 no v2 key; v2 >=1 of `interrupted`/`prefill`/failed `observed` (`run_v2` 1747;
   `step_v2` 1749; detail/end writers 2530/2545/2557/2573 use `run_v2` but write no v2 key).
6. Drain/periodic cumulative vs step fold; snapshot equals drain + host callback_ns exact; split
   end counts/details scoped by aggregate id; generation_overflow/invalid loss disclosed.
7. Pure prefill status 0 early return has no step frame, folds `prefill` into run (build_step early
   path ~2688-2696); throw/refuse prefill (status!=0) emits a step frame with prefill block.
8. Plain path classifies any `meta.kind != 0` as prefill (forward.cpp:3763), while callback flag
   `prefill = kind==1` (2845); kind 3 (cancel) row therefore diverges.

## Results (full 42×2 table in `out/evidence.txt`)

25 MF6 cases strict clean: normal, spec1, spec4, split, plain, plain3, mixed, mixed_decode_throw,
mixed_prefill_throw, prefill, prefill_plain, prefill_throw, refuse_spec/plain/prefill, cancel,
cancel_throw, reentry_throw/prefill_throw/plain_throw, nocb_spec/nocb_prefill, tok_throw,
throw_early, throw_mid. Exact examples:
- `throw_mid` (4 spec slots, throw call 6): host hist6/calls7/ack6; frame step committed4 + I
  `{s1,c2,a2,unknown1}`, failed slot1 `observed` c2/a2/u1, slots2-3 failed null; drain/snapshot 6/7/1.
- `cancel_throw`: cancel null + slot0 plain1 + slot1 failed observed unknown1; host 1/2/1.
- `reentry_throw`: step1 survives; step2 E_RDMA returns 2, no frame, no counts; drain once.
- `tok_throw`: append/callback never ran; failed observed all zero, host 0/0; clean (zero is true).

| case | host h/calls/ack/ref | frame completed + I/P | strict codes / totals-only |
|---|---|---|---|
| normal | 8/8/8/0 | 8 + 0/0 | clean / clean |
| throw_mid | 6/7/6/0 | 4 + c2,u1 /0 | clean / clean |
| prefill / nocb_prefill | 1/1/1/0, 1/0/0/0 | 0 + P c1 | clean / clean |
| cancel_emit | 3/3/3/0 (prefill_calls 0) | 2 + P c1,a1 | host_prefill_cb+committed / **clean** |
| malformed_slot (s->slot=-1) | 8/8/8/0 | 4 + I c4,a4 | unrecorded+unattributed / **clean** |
| malformed_slot_throw (fault5) | 5/6/5/0 | 4 + I c1,a1,u1 | + unmatched_not_counted / **clean** |
| malformed_prefill | 1/1/1/0 | 0 + P c1,a1 | prefill_slot_unattributed / **clean** |
| dup_slot_throw (both slot0 gen1) | 6/7/6/0 | 4 + I c2,a2,u1 | duplicate_record_identity / **clean** |
| append_throw5 (append throws after ack) | 5/6/6/0 | 4 + I c1,**a2** | observed/drain/global identity / **false** |
| manygens (257 steps) | 257/257/257/0 | 257 | generation_overflow / **clean** |
| split_throw / split_mixed | 93/94/93, 97/97/97 | 92+I1 or 96+P1 | v2_without_v2_key / false |
| manygens_prefill | 258/258/258/0 | 257 + P1 | gen_overflow + v2_without_v2_key / false |
| overflow_cap (256 fillers+refuse) | 4/4/4/0 | 0 frames, drain 0+**I4** | drop+missing step+drain mismatch+v2 / false |
| reentry_orphan (step1 orphan4, step2 normal8) | 16/16/16/0 | step1 4+I4, step2 8 | step1 orphan only / **clean** |
| reentry_orphan_split (step1 orphan, step2 split24) | 104/104/104/0 | 4+I4 then 96 | orphan + **v2 detail/end poisoned** |

## Findings, priority

1. **Split detail/end declare v2 with zero v2 keys** (`spec_telemetry.hpp:2530,2545,2557,2573` use
   `schema_id(run_v2())`; only summary writes `interrupted/prefill` 2415-2416). Any run with
   interrupted/prefill + split aggregate violates INTERFACE §2/§5: `split_throw` 49 details+end all
   v2/no-key, `split_mixed`, `manygens_prefill`, `overflow_cap`, and clean step2 in
   `reentry_orphan_split` (sticky `run_v2`). Fix: keep detail/end v1 or declare schema only from
   keys actually written (preferred: per-frame `has_v2_key`, not run sticky).
2. **Orphan `interrupted` streams look totals-clean.** If `add_stream` refused (slot -1/300,
   capacity) or `complete_stream` missed, frames carry `I` but no failed record with `observed`;
   totals-only matches host. `malformed_slot`/`oob`/`plain` and `reentry_orphan` have
   `invalid.unmatched=1` (from complete_stream 1844), but **throw path** (`malformed_slot_throw`)
   has `invalid.unmatched=0`: `note_stream_observed` itself never calls `note_unmatched_completion`.
   `reentry_orphan_split` shows no count poison into step2, only sticky v2 detail poison. Fix:
   increment unmatched in `note_stream_observed` when loop didn't match, and consumer must require
   `sum(failed observed) == interrupted` fields or report unattributed committed.
3. **Malformed prefill slot loses slot attribution silently** (`note_prefill_stream` guards
   `slot < kMaxSlots`, 1741-1745; no invalid/unmatched marker; standard final snapshot has no
   per-slot field). Frames+drain+snapshot totals are clean; `slot_prefill_census` sum=0 vs P=1.
   Fix: count malformed prefill slot in invalid; expose slot_prefill or keep only totals honestly.
4. **Kind-3 cancelled row emitted via plain path is booked as prefill** (`meta.kind!=0` at
   forward.cpp:3763 vs callback `kind==1` at 2845). `cancel_emit`: 2 completed plain + P1/a1 while
   host prefill_calls=0/prefill_history=0; totals-only clean. Also cancel record + P same slot.
   Real engine emits no kind3 rows; harden meta.kind==1 and reject row+kind3.
5. **Append escaping error breaks a110 identity** (`TokenSink::emit`: accepted++ before
   `history.append`, committed++ after 2905-2907). Simulated bad_alloc in history append:
   observed `{committed:1,accepted:2}` (`append_throw5`), host history5/calls6. MF6 improves MF2
   (MF2 loses 1 accepted callback), but census has no bucket for "callback accepted, append failed";
   server should either roll back accepted accounting on append failure or add explicit
   accepted-uncommitted/unknown count. Consumer must compare `committed >= deliveries` too.
6. **Capacity overflow (256 records) loses the step frame** (`write_step_line` >64k; finalize drops,
   snapshot `unsubmitted_unknown_records=1, frames_dropped=1`); drain split still shows
   `steps=1, committed=0, interrupted4`, `invalid.capacity1,unmatched1,unverified.failed256`, host4.
   Consumer must gate `drain.steps == step_frames == snapshot.steps` and snapshot drops; totals-only
   misses missing step if detail schema fixed.
7. **Generation overflow 257** still gap (known d124 B3): `manygens` totals clean, per-gen table 256
   rows for 257 steps, `generation_overflow=1`; `manygens_prefill` additionally hits F1.
8. **Duplicate slot/gen** (malformed plan): two records same (slot,gen), one completed one failed
   observed; totals/observed match host but key cannot disambiguate (`note_stream_observed` first
   pending match). Consumer reject duplicate identities inside step records (not only detail keys).

## Negative controls / mutations

- **MF2 tree** (no observation): fails exactly missing facts — throw `throw_mid` 4 vs host6 (6 codes),
  prefill 0 vs 1, prefill_throw unknown lost, reentry step2 preserved but step1 4 vs6, malformed slot
  4 vs8, append_throw5 4 vs5, nocb_prefill 0 vs1; clean cases normal/split/plain/refuse/nocb_spec/
  cancel/tok_throw stay clean. Full table in `out/evidence.txt`.
- **11 single-field mutations** (`mutate.py`, `out/mutations.json`, base `throw_mid` clean): step
  committed+1→`step_record_fold_committed`; observed accepted+1→`observed_delivery_identity`;
  drop observed→orphan codes; drain unknown−1→`drain_interrupted_vs_steps`+host; snapshot I+1→
  `snapshot_interrupted_committed`; split detail schema v2→`v2_without_v2_key`; step schema v1→
  `v1_with_v2_key`; step I.streams=0→`interrupted_facts_without_stream`+drain; prefill unattempted0→
  `drain_prefill_identity`; snapshot committed+1→`snapshot_committed`; cancel committed0→
  `cancel_unknown_lost`. 11/11 pass, base strict clean.
- Totals-only ("mf6_account") says clean on 10/42 MF6 cases including all three malformed prefixes,
  cancel_emit, dup both, manygens, reentry_orphan; strict oracle names each.

## Observation overhead (host microbench, `logs/bench_summary.txt`, 5 reps thread-CPU clock)

| harness | telemetry | MF2 median | MF6 median | delta |
|---|---:|---:|---:|---:|
| `TokenSink::emit` 4-token streams (5M tok) | off | 6.25 ns/tok | 6.92 ns/tok | +0.67 (+10.7%) |
| same | on | 8.47 ns/tok | 9.56 ns/tok | +1.09 (+12.9%) |
| full synthetic step 2 slots×4 (30k, /dev/null) | off | 452 ns/step | 458 ns/step | +6 (+1.4%) |
| same | on | 9630 ns/step | 9855 ns/step | +225 (+2.3%) |

Within-tree enabled-minus-disabled: emit MF2 2.22 vs MF6 2.64 ns/tok → incremental census
≈0.42 ns/tok (~1.7 ns/stream: arm reset 28 B + complete clear); MF6's off-path +0.67 ns/tok is code
layout/branch, not observation. Full-step active is dominated by JSONL formatting (~9.6 µs) and is
noisy across runs (earlier rep showed +1.5%..+7% sign flips); no speed claim. L3 host only.

## Limits / evidence level

L3 host slices (real TokenSink/emit/StreamObservation/plan/emit/tail/run_step/StepLock/ABI) + L2
synthetic matrix + L1 fold equations; no HIP, real logits/RNG/workload, multi-rank snapshot race,
or linked engine binary. 256-record/capacity and malformed slot/kind3 plans are host-injected valid
slices; real engine caps 32 slots so natural capacity overflow only via direct plan; 257 gens real.
Append bad_alloc models `TokenHistory::grow` reserve/resize throw but custom History vector stands in.
Standard final snapshot has no `slot_prefill`; our host snapshot prints the producer accessor (marked).

## Next smallest implementation (Consumer F / producer)

1. Producer schema: detail/end `schema_id` from keys written (or force v1 when no keys).
2. `note_stream_observed`: increment unmatched when no record matched; consumer check
   `failed_observed.streams/facts == interrupted`.
3. Consumer (mf7 v3+ / v2 support): reject `v2_without_v2_key`, `interrupted>observed sum`,
   `committed<delivery`, duplicate step slot/gen, missing step frame vs snapshot/drops,
   `generation_overflow`, `invalid.unmatched`/capacity, prefill slot malformed (if accessor exposed).
4. Append-throw: choose explicit bucket (accepted_uncommitted) or roll back accepted; test retained.
5. Keep MF2 control + 11 mutations as regression gates; no approval claim here (paired review is
   coordinator's).
