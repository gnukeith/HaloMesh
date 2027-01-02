# REPORT.md — D271: exercise the comparison controller at real scoring limits

Assignment D271, critical D engineering, lock/core 3, owner `work/d271` only.
Development-only synthetic CPU evidence (L2); no service, target, hardware, real
payload, commit, approval, or existing input write. Coordinator D is integration
owner and consumer.

## 1. Result

Both frozen scoring paths and the joined MD7 receipt adapter pass, agree exactly, and
fail closed on the **smaller valid fixture** (default 10 pairs x 2 streams x 600
steps, 3-rank attempt/cohort chain, active span 10.7966818 s). The requested
**full 10-pair three-rank 8-stream sustained-length** profile does not reach
generation or receipt validation: `md4_gate.run_attempt`/`derive` reject every
non-default streams/steps/commit-cycle profile at `matched_work` before build
(`declared_work` pins the frozen `DEFAULT_PROFILE`). That is the smallest observed
limit and is delivered as a bounded repro; scaling was stopped there.

Two findings are preserved:

1. **Hard limit / failure-status disagreement:** schema bounds accept 8 streams and
   4096 steps (`profile_problems=[]`, `fx._check_profile` accepts), but MD4 rejects
   them before scoring; path A (`md1_controller.evaluate_pair`) accepts the same
   8-stream candidate profile and returns an `invalid` pair (base arm remains
   2-stream `DEFAULT_PROFILE`) instead of refusing at a profile gate.
2. **UNHANDLED receipt arm disagreement:** MD7's `attempt_identity` binds the md4
   attempt-directory/evidence digests and controller/attempt IDs, but the D239
   receipt metadata `arm` is caller-supplied and not bound into that identity. A
   fresh observer ledger receipt carrying the E1 md4 attempt identity with
   `arm="c13"` validates as `eligible=True` even though the sealed md4 evidence arm
   is `y12`. MD4 replay with `expect_arm="c13"` correctly refuses
   (`recipe_binding`). The normal MD7 entry hardcodes `ARM="y12"`, so this is a
   receipt-consumer/replay gap, not a reachable success entry through the current
   `run_eligible` call path.

All other 18 expectations (including E1/E4 eligibility, 2 interruptions, all MD7
mutations, rank replay, legitimate BA pair, partial replays, integer-time probe)
passed. Harness exit code is `1` solely because the M11 receipt-arm swap is flagged
as an unhandled disagreement, not because of a crash.

## 2. Input verification

Verified read-only at outset and again by `run.sh`; all `sha256sum -c --quiet`
returned OK, none missing: `Q/md7`, `Q/d239`, `Q/md6`, `Q/d235`, `Q/d224`
(+ `extra.sha256`), `Q/d238`, `Q/d240`, `cycle/pinned/md5d`. No other workspace was
opened. Input check record: `out/input_check.txt`.

## 3. Command and artifacts

```
bash work/d271/run.sh
```

One job, `flock -x .../review/cycle/limits/3 taskset -c 3 bash -c ...`,
`ulimit -c 0 -f 16384`, `PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d271/tmp`.
The standalone observer-only measurement runs first in its own process under the
same lock/core, then the main harness. Outputs: `out/cases.json`,
`out/metrics.json`, `out/summary.txt`, `out/run/...` (preserved sealed, interrupted,
mutated and limit artifacts), `out/observer_only/`. Artifact tree after run:
5,589,290 B (5.33 MiB).

## 4. Valid fixture: both frozen paths + receipt adapter

E1 (`D271_E1_default_valid_10pair_2stream_3rank`, `FAST` 18 ms, 10 pairs, 2 streams,
600 steps, 3-rank MD6 cohort): **eligible**.

- Path A outcome/direction `change/improvement` equals path B; full pair
  observations are strictly equal (`md7_compare.G.strict_equal`); pair projection
  digest `c8482f36bf9551722eb3b05265033659a065a06af31b1d4d5111b1e3403aa000`.
- Sealed evidence: `pairs=10`, `work_target=1350`, `n_records=40`,
  `stream_counts=[[0,27000,27000,12000],[1,27000,27000,12000]]`
  (engine/client/callback ticks over 20 arm rows per stream), 20 arm digests.
- Paired estimator: verdict `faster`, ratio `1.110859761086557`, CI
  `[1.1106353933319697, 1.1110841741673505]`, n_pairs 10, delivery_ok true.
  Per-pair `r_step_time_ratio`, `ratio = c/(b*r)` and `log_ratio` recomputed
  exactly; all ten pairs `status=ok`, gates true.
- Every pair placement matches the integer-nanosecond formula
  `2*p*(span_ub + 2_000_000_000)`; second arm starts at first
  `declared_duration_ns + 2_000_000_000`; observed interruption is exactly
  `2_000_000_000` ns; all time fields are Python `int`.
- Per-stream floor: frozen `md1_controller.rolling_10s` matched the independent D235
  integer-ns oracle on all 40 stream rows of E1 and all 200 rows across E1/E4/M1/M2/M8
  (0 mismatches); minimum floor 1122 tokens/10 s (floor 400), minimum active span
  10,796,681,800 ns >= 10 s (D261 sub-ten-second eligibility not exercised).
- Three-rank attempt receipts in E1 `attempt.jsonl`: 23 records, labels include
  `stage/ready/restored/readback` ranks `[0,1,2]`, max record 177 B (limit 512 B),
  evidence 5918 B, terminal close present, no interruption marker.
- Receipt binding: observer close record 890 B (limit 1024 B); one close for the
  attempt ID; close digest/artifact/evidence digests all match recomputation.
- E4 epoch-2 recovery on fresh cohort histories/scenario: **eligible**; 29 attempt
  records (6 recovery-proof receipts), three-rank receipts `[0,1,2]`, ledger max
  record 1018 B (margin 6 B below the 1024 B bound).

## 5. Real scoring limits (8 streams, sustained lengths)

All profiles below pass `md4_gate.profile_problems` and `fx._check_profile`, then are
denied by MD7/MD4 before generation at
`path_b_run_attempt: matched_work: a candidate may not move the declared matched work
(streams, steps or commit cycle)`:

| profile override | schema | MD4 result |
|---|---|---|
| `streams=8` | accepted | `matched_work` refusal before build |
| `streams=3` | accepted | `matched_work` refusal before build |
| `steps=608` (smallest >600 multiple of cycle) | accepted | `matched_work` refusal before build |
| `steps=4096` (`MAX_STEPS`) | accepted | `matched_work` refusal before build |

- **Smallest observed limit:** `md4_gate.declared_work` pins `(streams, steps,
  commits_cycle)` to `fx.DEFAULT_PROFILE` (2 streams, 600 steps, default 8-cycle).
  No 10-pair 8-stream or sustained-length candidate can pass path B.
- Path A response to the same 8-stream profile (one pair): builds and returns
  `status=invalid` with `independent_histories=false`, `history_counts=false`,
  `cache_separation=false` (the canonical pair builder always uses the 2-stream
  default for the base arm). This is a different failure status/type from path B's
  pre-build `Invalid(matched_work)`, though the integrated MD7 entry denies.
- Bounded generator probe: `fx.make_arm` accepts `streams=8, steps=8`, emitting 672
  events and 144 client tokens, all `time_ns` integers. Capacity arithmetic from the
  frozen bounds: at `MAX_STEPS=4096`, default cycle yields 9,216 tokens/stream
  (303,184 events for 8 streams, below `MAX_EVENTS=400000`) versus
  `PRIMARY_HISTORY_TOKENS=409600`; reaching 409,600 tokens/stream at the default
  cycle needs 182,048 steps (> `MAX_STEPS=4096`). Full 8-stream materialization was
  **not** performed after the MD4 gate refusal (per bounded-before-scaling rule).
- `history_tokens=409600` passes schema and leaves `declared_work`/`matched_work`
  at 1350; the default 600-step fixture still generates only 1350 tokens/stream.

## 6. Integer time arithmetic

T1 large-ns control (`base_period_ns=1_000_000_000_000`, pair 9, BA):
`profile_problems=[]`; expected first-arm start `10,908,036,270,036,000` ns equals
observed; second arm start `11,508,160,185,038,000` ns equals first
`declared_duration_ns + 2e9`; largest event `11,508,172,201,530,000` ns exceeds
2^53; observed interruption exactly `2,000,000,000` ns; all times are `int`; frozen
rolling floor 0 equals D235 exact floor 0 on the huge-period candidate stream.
Candidate status is invalid because the 10 s floor is 0 (expected; arithmetic probe
only).

## 7. Cost and counts (scoring vs observation)

Measured across all 19 cases (hardware-style timers only via `time.perf_counter_ns`
inside the harness; no target timing claimed):

| metric | scoring | observation |
|---|---:|---:|
| exclusive wall time | 98.941076 s | 0.012636 s |
| bytes read via pathlib artifact reads | 6,730,644 B | 1,990,316 B |
| process peak RSS (parent) | 81,588 KiB (79.68 MiB) | — |
| standalone observer-only process peak RSS | — | 23,436 KiB (22.89 MiB) |

Setup 0.040419 s / 497,709 B read; verification 0.089179 s. Scratch 5.33 MiB
(limit 256 MiB); parent peak 79.68 MiB (assumed RAM ceiling 450 MiB). Observer-only
incremental peak over post-import baseline: 520 KiB; standalone observation wall
1,746,784 ns for one receipt write/open/close/evaluate; ledger record 880 B.

E1 alone: scoring 13.055715 s, observation 0.001560 s, scoring bytes 922,089,
observation bytes 222,532; 8 `md1_controller.run_comparison` calls, 80
`evaluate_pair`, 120 `build_pair`, 120 `pair_result`, 240 `analyse_arm`, 40
`md4_gate.derive_pair`, 4 `paired_gate`, 20 MD6 arm builds, 10 `md6_compare`, 1
MD4 attempt + 1 replay.

Global call counts (all cases + extras): `md1.evaluate_pair=641`,
`md1.pair_result=952`, `md1.build_pair=952`, `md1.analyse_arm=1904`,
`md1.run_comparison=64`; `md4.run_attempt=19`, `md4.replay=12`,
`md4.derive=31`, `md4.derive_pair=310`, `md4.paired_gate=25`, `md6.compare=46`.

## 8. Preserved controls, mutations and replays

All artifacts remain under `out/run/` (no cleanup of failures):

- Sealed: `cases/e1` (eligible, 10 pairs, 3 ranks, 2 streams), `cases/e4` (epoch-2
  recovery eligible).
- Interrupted: `cases/e2` (stop after candidate) and `cases/e3` (stop after seal)
  both denied; replay refuses; observer records interruption and refuses close on
  seal-only receipt.
- MD7 mutations all denied with first gate: M1 rank order (`rank_cohort`), M2 missing
  receipt (`observer_receipt`), M3 relabelled histories (`matched_work`), M4 cache
  restore (`matched_work`), M5 first visible (`event_ordinals`), M6 missing
  completion (`event_order`), M7 censored stall (`event_ordinals`/`event_order`),
  M7b stall no masking (`matched_work`), M8 replayed receipt (`observer_receipt`),
  M9 stale readiness (`path_b_replay: chain`), F1 profile/recipe flip
  (`path_b_replay: recipe_binding`).
- Rank replay across arms (M10): baseline rank-1 record at ordinal 50 replayed into
  candidate arm -> `REJECTED MIXED_ARMS`; mutated arm retained at
  `cases/m10_mutated_candidate.json`.
- Attempt replay across arms (M11): MD4 replay with `expect_arm=c13` on sealed y12
  attempt -> `rejected recipe_binding`; receipt with same controller/attempt IDs
  and `arm=c13` in a fresh observer ledger -> `eligible=true` (UNHANDLED, above);
  artifacts `cases/m11_arm_swap_ledger.jsonl`, `cases/m11_receipt_c13/`.
- Legitimately reversed pair (P1): E1 pair 1 is a valid BA pair (`candidate` runs
  first, gap 2,000,000,000 ns, status ok, ratio 1.1108717237950685); MD6 comparisons
  with arms swapped both return `NO_DIVERGENCE` for identical content and
  `FIRST_DIVERGENCE at ordinal 165 rank 0 decision_vector` for divergent content.
- Partial replay (P2): `cases/p2a_truncated_evidence` rejected `replay: not strict
  JSON`; `cases/p2b_missing_close_record` rejected `chain: short by 1 record(s); it
  is not closed`; original E1 attempt digest unchanged.

## 9. Streaming alternative decision

Not needed at this first limit. The blocking condition is the frozen MD4
`declared_work` gate before fixture generation; the largest admissible fixture
peaked at 79.68 MiB parent RSS and 5.33 MiB scratch with no materialization failure.
If coordinator D relaxes the matched-work pin for 8-stream/sustained campaigns, the
next measurable risk is generator/comparator materialisation: MD6 holds full
decision vectors and growing `prior_ids` tuples per record, and `md1_fixture` is
capped at 4096 steps (9216 tokens/stream at default cycle, far below the 409,600
primary-history target). Only after that relaxation should a minimal exact streaming
comparator be compared on a bounded fixture.

## 10. Gaps and uncertainty

- L2 synthetic fixture only; no model weights, hardware, service, target, speed or
  parity claim.
- D261 sub-ten-second eligibility and D267 SSE are out of scope; all valid fixtures
  here have active span >=10 s. M7's censored fixture is part of MD7's existing
  mutation set.
- Default valid path uses 2 streams and 600 steps; no full 8-stream/sustained
  materialization was attempted after the pre-build refusal.
- `bytes read` counts pathlib `read_bytes`/`read_text` artifact reads; Python module
  imports are excluded. Parent peak RSS includes all 19 cases; observer-only peak
  RSS is from a separate fresh process. Standalone observer wall excludes parent
  imports; integrated observation wall is the exclusive 0.012636 s figure.
- MD7's existing gaps G1–G7 remain; this run confirms G1b (epoch-2 close 1018 B,
  margin 6 B), G2 (M5/M7 ordinal-first denials), and G4 (cohort not bound to scored
  arms); no claim of fixing them.

## 11. Integration and named next test for coordinator D

Integration: use `work/d271/d271_exercise.py` (read-only imports of pinned md5d,
d239, md6, d235; writes only under `work/d271/out`). Named next tests:

1. Decide whether `md4_gate.declared_work` default pin is intentional. If full
   comparison is required, bind a canonical plan profile for streams=8/steps=4096
   in both MD1 base/candidate builders and MD4, then rerun this harness and require
   path A and path B to agree on eligibility or failure status before any large
   materialization.
2. Bind the sealed arm into MD7 attempt identity or receipt metadata validation
   (e.g., include arm in `attempt_identity` digest input and/or cross-check receipt
   arm against sealed md4 evidence) so the M11 arm-swap receipt is refused; rerun
   M11 and confirm MD4 and the receipt adapter both report `recipe_binding`/receipt
   refusal.
3. Before extending MD6 cohorts to sustained lengths, measure generator memory/time
   at increasing decision counts under the 450 MiB ceiling; if materialisation fails
   first, implement and compare the minimal exact streaming comparator carrying
   running digests and full decision-vector checks without retaining all `prior_ids`.

## 12. Checksums (sha256)

Key artifacts (full list in `manifest.sha256`):

```
f8a2d8dc6fccd2b5c9bf7de04b0776b0e79613100f9870d8126807405f713fba  PLAN.md
74c01998a9c988c225a2cec9bb6035398779cbc4e9e1033af023794991f19cc5  d271_exercise.py
6a68d4ad0b8b38bcd53c3cb97caae81a4978809e5c571570323928ab5341d760  run.sh
0dfca970c4a9f1c83c51c4c1a42afe60a8203994bd51711389f1a172a7c07dfc  out/cases.json
83bd6efdb04ae689316ef6de60819606db667ae3df866e52eafe1fe808b5217d  out/metrics.json
9db2dd650ae6bfe4b9da9c503f08dd0f87ac5168e697d848248cfddf82edef42  out/summary.txt
f1e9852d4c8278d18a60b883aa8bf80d16f425b9ee5f18a80d166be15a53b816  out/input_check.txt
4874ed7f0d5649c941e9cfd502084b18531e6130c76829162a5f4a43461b353b  out/observer_only/metrics.json
f6b6501da6e01ed101d7ce8087525259d620f650c043305ba9a0f545c9aa500b  out/run/cases/e1/attempt/evidence.json
486dda4c4ab34f79310795d1d5bb666684dd884ed0a638812c2a1618d1dec144  out/run/cases/e1/attempt/attempt.jsonl
6332c23a2f066cabf2939c48ba0a97a551e624be5704cae11584bb836c80ab24  out/run/cases/e4/attempt/attempt.jsonl
d3ca53e1d1a79de97290d0207b509768e6eb198db1c569d6a20826fe1f9333a3  out/run/cases/m11_arm_swap_ledger.jsonl
36ce68704edb50fa8f57366728f438999a19fd3d347f4fa978223cae8d874576  out/run/cases/m11_receipt_c13/evidence.json
```

`manifest.sha256` binds every file under `work/d271` except itself, including
`REPORT.md`; the preserved E1/E4 sealed attempts, E2/E3 interruptions, all
mutations, M10/M11/P2 artifacts and observer ledger are retained.
