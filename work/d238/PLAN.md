# D238 PLAN — stream restore, prefill, visibility and completion validation

Assignment D238 (critical D engineering). Owner scope: `md1_controller.py` stream
validation functions only, plus separate tests under `work/d238`. Assigned core 7.
[Local workflow details omitted.]
Coordinator D is integration owner and consumer; MD5B integration is D's job.

## Inputs verified at outset

All supplied manifests verified before work (no missing input):

- `Q/d224`: manifest `6716ca74107f7b41351679d498863f74e5ecf8e228ac5e0028b3d7c6fb3bbe67`;
  `extra.sha256` `ba2b542b060f7e5189fae93f8269f67d0607f937da91531ba996748363781826`;
  `smallest_unhandled_vector.json` `098aa87d108e207742f584fbb34db568677d21be15d21e01113a67884e9b85df`.
- `Q/d188`: manifest `3a95a8fc9243c45076436d7c9636f0269cc46eded2dc926e2577bced3da093a5`.
- `cycle/pinned/md5b`: manifest
  `fbf3d8b08b4160ad906dc521123303f5d0115c8bb4df20e4084e443d2f91a782`;
  baseline `md1_controller.py` `7ad555b4a3f446e7ce8e9ee5812db0c888422f343f54621a018f149f10940e7d`;
  `md4_gate.py` `3568ae2659714a2a6d3f1a6ab219157b245c86c01e956dc4f789710f1e45ca55`;
  `md1_fixture.py` `01a8a7d3d31da49d553505ad0d0e2a0bce87e95b8935a731559386784530fe68`.

## Decision and falsifier

Decision: does fail-closed per-stream validation in `md1_controller.py` reject
D224's restore-key substitution (`pfx-cand-0-1` -> `pfx-cand-0-0`), missing and
duplicated restore, warm-labeled-cold, wrong prefill reused/executed division,
missing/invalid first visible answer, reasoning-only output and wrong task
completion through the actual pinned MD5B scorers, while preserving legitimate
synthetic warm/cold workflows and every D188 gate?

Falsifier: the baseline copy accepts any named defect through md1/d133; the patched
copy rejects any named defect but rejects or marks incomplete a legitimate warm/cold
workflow; any D188 regression fails; any scoring path emits a non-null ratio, usable
pair, performance direction or `improvement` for a defect; or a defect remains
scored in `md4_gate`/`md1_controller`.

## Current gap (baseline, to be proven by test)

`analyse_arm` checks aggregate cache key sets, prefill sum/input conservation, and
restoration status but does not bind:
- each stream's declared cache key to its own `prefix_lookup`/`restore` key and epoch;
- restore presence/count to lookup `hit`, or reject warm reuse/restore hidden behind
  `hit=false`;
- prefill `reused`/`executed` split to the observed warm/cold path;
- exactly one valid `first_visible_answer` per stream (reasoning alone is not output);
- a successful terminal `completion` after visible answer.

At present md1 accepts the one-field restore key substitution and both-arm warm
mislabeling and scores them; md4_gate cannot repair an arm md1 marks `ok`.

## Minimal change plan

1. Create private baseline and patched copies from `pinned/md5b/candidate/scratch`
   under `work/d238`; leave pinned inputs untouched.
2. Add focused per-stream helpers in `md1_controller.py` and gates:
   - lookup/restore key, epoch, hit, count, success binding (`cache_stream_binding`);
   - hit-consistent prefill division using existing `prefill_counts` plus strict
     cold/warm split and prefill begin/end causal order;
   - exactly one `first_visible_answer` within the stream's active interval
     (`visible_answer`), with reasoning-only leaving the gate false/incomplete;
   - exactly one terminal `completion` with `status="ok"` after visible answer
     (`task_completion`).
   Missing evidence is incomplete; contradictory/duplicated/invalid evidence is
   invalid and never scored. Preserve existing gate names/semantics and public
   function signatures.
3. Keep negative witness: baseline private copy must reproduce each defect through
   actual `md1_controller`/`md4_gate` scorers and stay saved under `work/d238`.
4. Write separate `test_d238.py` using bounded synthetic vectors and the actual
   pinned scorer copies. Include valid warm/cold controls and all named defects.
5. Apply minimal delta to patched copy only; run D238 tests on baseline (expected
   failures retained) and patched (expected pass), then run D188's standalone suite
   and the pinned 41-test md1 self-test against the patched copy.
6. Produce `md1_controller_delta.patch`, executables, logs, checksums, `REPORT.md`
   and the smallest retained negative witness. No qualification or speed claim.

## Assumptions and scope limits

- Synthetic fixture schema only; no real weights, workload, network, hardware or
  service. L2 software evidence only.
- The pinned fixture has no violation vocabulary for restore key substitution,
  duplicate restore, warm-labeled-cold, wrong prefill division, missing/invalid
  visible answer, reasoning-only or wrong completion; tests mutate bounded synthetic
  runs directly and record that fixture-scope deficit separately. No fixture file is
  edited.
- Legitimate warm path = one lookup hit, one successful matching restore, full
  `reused=input_count, executed=0`; legitimate cold path = one lookup miss, no
  restore, `reused=0, executed=input_count`; both as generated by pinned
  `md1_fixture.make_arm` and D224 custom vectors.
- If any legacy synthetic workflow legitimately uses partial warm reuse or a
  non-`ok` completion, the test/report will name it rather than silently weaken the
  check.

## Cost and retention

Core-7 locked CPU Python runs only; expected seconds to tens of seconds, peak RSS
well below 650 MiB, scratch under 64 MiB. Retain `PLAN.md`, `test_d238.py`, baseline
and patched private copies, logs, raw results, delta patch, negative witness and
`REPORT.md` under `work/d238`. No tracked or pinned file is modified.
