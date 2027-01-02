# HALO-12 handoff: matched Spellbreak/NemoChonk comparison harness (PKT-17)

Status: **PKT-17 dev-qualified, frozen for fresh blind review**. PKT-02 and
PKT-08 were both closed NOT CLEARED; their frozen mirrors at
`project-halomesh/docs/pkt-02-matched-harness/` and
`project-halomesh/docs/pkt-08-matched-harness/` are left untouched. PKT-17 is
a **new packet ID** (never a revision of PKT-02 or PKT-08) for the fixed
harness. Revision: worktree branch `experiment/halo-12-matched-harness`, base commit
`b57436c5`; deliverable lives under `work/halo-12/` (untracked; no commit,
push or PR was requested). Contract: `divergence-record/1` at Frieren
revision **2026-12-31T05:45Z**, contract sha256
`bfab46c1e6e317003b3ae88c8ebdb1b22532c52d83d8efd742a8a9b5ba8fd755`.

Scope: review-only Track F dev qualification; no hardware, cluster, network,
benchmark, phase clearance or parity claim. 0 of the 54 canonical
prior-finding rows are closed by PKT-17; controller/cohort21 items are out of
scope; the external controller review gate remains explicitly open (not
approved by PKT-02/PKT-08/PKT-17).

## What is delivered

- `matched_harness/` — runner-agnostic harness: schema/validator with semantic
  cross-field binding and JSON Schema export (7 root `allOf` branches plus a
  stdlib exported-schema validator), 12 held-out workloads with independent
  answer keys, P5 descriptors, confined private prompt-file materialization,
  first-divergent-token isolation and classifier, greedy comparison with
  `tokens_committed` mismatch detection, diagnostic positive-temp probes with
  per-sample provenance and lane/cell/slot seed strides, interleaved
  counterbalanced study runner with observed env/controls binding, global
  receipt freshness, retention/fallback records and private 0600/0700 outputs,
  four-dimension statistics with centralized `cold_eligible`, verified
  matched-pair filtering and explicit exclusion accounting, degraded
  `hm-matched-v2` bridge with matched kinds/budgets, ordered arms/lane
  grouping/unknown controls/preserved lane evidence, fail-closed NemoChonk
  PKT-03 gateway adapter with observed evidence and strict smoke
  certification, CLI.
- `tests/` — 210 unit tests, synthetic/fake fixtures only (no cluster,
  hardware or network), including 22 new `test_pkt17.py` regression tests and
  updated existing tests for all 12 PKT-08 objections and the R1 non-blocking
  note; bwrap-dependent answer-key tests skip with explicit reasons on
  bwrap-less hosts.
- `scripts/` — `static_checks.py`, `privacy_scan.py` (package + handoff
  including `.log` files), `qualify.py`, `make_manifest.py`,
  `verify_forensics.py`.
- `schema/divergence-record-v1.schema.json` — exported schema for rev 05:45Z
  (sha256 `8295dd59bda3d1460b579bb02e03192448c54a1a4e97f4cddf6ad1f839f89352`).
  Shared copy for HALO-11: `~/.local/share/halomesh/work/HALO-12/shared/divergence-record-v1.schema.json`.
- `CONTRACT-PIN.json` — contract rev/sha, schema export sha, PKT-02/PKT-08
  decision-record sha256s, evidence-index sha, 0/54 closure status.
- `prior-findings/PRIOR_OBJECTIONS.md` — first 54 canonical prior-finding rows
  (evidence-index sha `fb62214d…`) verbatim + accurate PKT-17 disposition
  (0 of 54 closed; review-only Track F dev qualification; controller/cohort21
  out of scope; no P0 rehearsal, re-freeze or approval claim).
- `prior-findings/PKT-02-OBJECTIONS.md` — all 17 PKT-02 objections
  (`PKT02-R2-01..10`, `PKT02-OBJ-1..7`) and R1 non-blocking note verbatim from
  decision-record sha256
  `c22ae6fa64dc11342673fc4167ca1502eb537995cdd54e55fd2ebe727452832d`,
  with a separate per-item PKT-17 resolution map.
- `prior-findings/PKT-08-OBJECTIONS.md` — all 12 PKT-08 objections
  (`PKT08-OBJ-1..4`, `PKT08-SOL-01..08`), R1 non-blocking note and reviewer
  prior-findings notes verbatim from decision-record sha256
  `7ffc7cdff2ff12f378fc50497e6cd94a3c4dcd1c04d9635d5c353889bafc908f`,
  with a separate per-item PKT-17 resolution map.
- PKT-17 review mirror: `project-halomesh/docs/pkt-17-matched-harness/`
  (complete credential-free bundle with sources, tests, schema, sanitized
  forensics, public qualification summary/log, both-mode qualification
  evidence, all prior-findings files, `CONTRACT-PIN.json`, and
  `MANIFEST.sha256`). Private raw qualification study records are excluded
  from the mirror.
- `forensics/attempts-03-06-18-and-concurrent.md` and
  `forensics/evidence.json` — privacy-safe, hash-verified facts; no
  low-entropy response fingerprint values, request hashes, prompts or
  responses; preimage recovery details removed from shareable outputs.
- `qualification/dev-run/qualification-summary.json` and `qualify.log` —
  public qualification summary/log; raw studies stay private under
  `qualification/dev-run/private/` and are excluded from the handoff.
- `README.md`, `REQUIREMENTS-TRACE.md`, `HANDOFF.md`.

## Qualification results (dev, synthetic + fake NemoChonk transport)

Run command: `TMPDIR=<private scratch> python3 work/halo-12/scripts/qualify.py work/halo-12/qualification/dev-run --schema-out work/halo-12/schema/divergence-record-v1.schema.json`.

Host requirement: answer-key Python evaluation and self-test require a working
`bwrap` binary and verified isolation. Fedora (bwrap present): all 14 checks
pass, 210 unit tests pass with 0 skipped, answer-key self-test 12/12. On a
bwrap-less host (verified by simulating the cloud host with `bwrap` hidden
from `PATH`): production evaluation returns `correct: None, unverified: True`;
210 tests run with 202 passed and 8 bwrap-dependent tests skipped with explicit
`bwrap not installed` reasons (0 failures); qualification records
`answer_keys_selftest` as `unavailable`/`skipped`
(`skipped_checks: ["answer_keys_selftest"]`,
`host_requirements.answer_key_bwrap_sandbox.available: false`, reason
`bwrap not installed`) and still reports `overall: PASS` / `ok: true` because
all other checks pass; real failures still fail qualification.

All 14 checks pass on fedora (bwrap present):

- static checks: 28 Python files, schema revision 05:45Z, no errors.
- privacy scan package: clean (28 files).
- answer-key self-test: 12/12 tasks (unavailable/skipped with explicit reason
  on bwrap-less hosts).
- unit tests: 210 passed / 0 skipped (bwrap host); 202 passed + 8 skipped /
  0 failed on bwrap-less hosts.
- schema export: rev 2026-12-31T05:45Z, sha256
  `8295dd59bda3d1460b579bb02e03192448c54a1a4e97f4cddf6ad1f839f89352`.
- greedy study: 120 measured host_fixture pairs (2 pairings x 12 workloads x
  5), 24 warmups, AB 72 / BA 48, parity fields null / `not_run`, fixture
  synthetic equality 120 in extras, null runtime pins, reset cleared 144 /
  not_reset 0, runtime dimensions missing/excluded (host fixtures excluded
  from runtime parity/timing), all 144 emitted records validated against both
  semantic validator and exported schema, all files 0600 and dirs 0700.
- positive-temp pass study: 5 host_fixture records with fixture probe verdict
  pass only in extras, `comparison.positive_temp` null, parity `not_run`;
  `equivalence_established` 0; distinct predeclared seeds across schedule,
  per-side seeds distinct, fresh refs distinct, all sample resets confirmed,
  sample binding ok, runtime dimensions missing/excluded, all 6 records
  exported-schema valid.
- positive-temp bias study: 5 host_fixture records with fixture probe verdict
  fail only in extras, parity `not_run`, `equivalence_established` 0; same
  provenance checks pass, all 6 records exported-schema valid.
- verify_row_count boundary study: 25 host_fixture pairs; fixture classifier
  results in extras: 20 `arithmetic:proven`, 5 `undetermined:unverified` (the
  4-vs-8 identical-row-count control matched); parity not_run, runtime
  dimensions missing/excluded, 30 records exported-schema valid.
- state-mismatch diagnostic: 5 host_fixture pairs with
  `state_restoration:proven` in fixture extras, rollback accounting recorded,
  no rollback-clobber classification; parity not_run, 6 records
  exported-schema valid.
- P5 prefill_cold_131072: private prompt file materialized and verified
  (0600/0700, bytes/count/sha256/prompt_sha, observed consumption 131072),
  cold cache, answer-key field populated; host_fixture parity not_run and
  runtime dimensions missing/excluded; support only, not cleared; 6 records
  exported-schema valid.
- P5 tool_return_warm_8192: private prompt file materialized and verified,
  guarded warm hit 4096 tokens, warm prefix not counted as cold, <500 ms
  synthetic; host_fixture parity not_run and runtime dimensions
  missing/excluded; support only, not cleared; 6 records exported-schema
  valid.
- controller bridge sample: ordered ref/nospec width-1 record valid, raw token
  IDs false, result `length_divergence`, positive_temp null, parity incomplete,
  keyed index in extras/missing evidence, unknown controls retained, lanes
  grouped under one invocation, 7 contract rejections correct
  (`unsupported_width`, `unsupported_matched_arm_pair`,
  `positive_temp_unsupported`, `lane_coverage_invalid`), external controller
  review gate open (not approved by PKT-02/PKT-08/PKT-17).
- NemoChonk adapter study: 5 host_fixture pairs under the fake in-process
  gateway transport (no network), null runtime pins, parity not_run, fixture
  equality only in extras, standardized identity, reference extras, observed
  env/controls providers, steps not instrumented, missing instrumentation
  evidence recorded, runtime dimensions missing/excluded, 6 records
  exported-schema valid.

## PKT-08 objections fixed in PKT-17 (12/12 + R1 note, with regression tests)

| ID | Fix |
|---|---|
| PKT08-OBJ-1 | Exported JSON Schema aligned to rev 05:45Z: matched_pair missing-raw null/incomplete parity; token divergence raw-only; length raw/missing-raw conditional (differing `tokens_committed` or lane divergence + termination mismatch); finish raw-conditional (termination true + actual stop/count difference); equal-count contradictions rejected; stdlib exported-schema validator used by tests and qualification. |
| PKT08-OBJ-2 | Positive-temp seeds parameterized by lane/cell/slot/side/sample with disjoint lane/cell strides; multi-cell schedule covered; observed arm env/controls bound; global receipt freshness across warmups and measured pairs/samples. |
| PKT08-OBJ-3 | Fail-closed semantic binding: reset/scope/blocking missing evidence, arm labels, budget, matched sampling, `not_run` raw streams; `tokens_committed` mismatch preserved + flagged + incomplete; greedy reset receipt A/B independence; observed env/controls and matched summary required for established. |
| PKT08-OBJ-4 | Centralized `cold_eligible` requires completed, `truncated_input is False`, cold cache, int `warm_prefix_tokens` 0, int `cached_tokens` 0, `prefill_truncated is False`, finite cold rate; translate sets `prefill_truncated` on truncated input; paired estimates require verified matched attempts; parity status measured only for matched_pair; cell key includes `record_type`. |
| PKT08-SOL-01 | Reported `tokens_committed` preserved with mismatch marker and incomplete verdict in normalize/translate/compare_greedy; schema rejects established; semantic binding rejects contradictory established. |
| PKT08-SOL-02 | Observed env/controls bound in harness; NemoChonk never copies requested settings as observed; receipt references globally unique including warmups; reset receipt independence enforced. |
| PKT08-SOL-03 | Semantic validator rejects equal-count length/finish contradictions, missing-raw finish without termination/count difference, missing-raw length without differing counts or lane divergence; exported schema coherent; unreachable keyed branch removed. |
| PKT08-SOL-04 | Paired decode/cold estimates exclude incomplete/binding-missing/truncated/blocking-missing/non-matched records; exclusions counted explicitly; cold stats centralized; cold arm flags disabled for unverified sides. |
| PKT08-SOL-05 | Failed/held paths retain schema-valid incomplete records/index; `_fallback_record` assembly; non-finite telemetry sanitized to missing/null; NemoChonk failed reference allowed; secrets scrubbed in all exception paths; bwrap-unavailable `answer_key_match` null. |
| PKT08-SOL-06 | NemoChonk smoke requires native drafting-off greedy request, completed clean nonempty raw-bound completion, observed prompt consumption/IDs, readiness, raw-ID source, reset/restoration/controller receipts; negative tests added. |
| PKT08-SOL-07 | Bridge enforces controller kinds `code|edit|reason|prose|mix`, budgets `256|512|1024`, lane kind binding, prose-in-code rejection, one record per invocation, preserved lane evidence for cancelling width-4 length divergences. |
| PKT08-SOL-08 | Prompt-file confinement validates relative path/no traversal/no symlink escape before any mkdir/open/chmod; exclusive 0600 creation; dirs inside root only; harness never chmods ancestors. |
| R1 non-blocking | bwrap containment probe compares parent/child `/proc/self/ns/net` directly; unavailable sandbox `answer_key_match` None; NemoChonk token 63-bit bound; `finish_reason_unmapped` for non-string; custom transport exceptions scrubbed; unreachable schema branch and dead stats lines removed; explicit empty `token_ids: []` retained empty unless `raw_token_ids_retained is False`; parity status measured only for matched_pair; cell key includes `record_type`; width-4 cancelling lane evidence preserved. |

## Rev 05:45Z and inherited PKT-02 fixes folded

- `draft_source` adds explicit `unknown` for legacy wire value 3 (pool
  origin), with raw wire evidence required in `extras`, `draft_source` in
  missing evidence, never supporting `established`, and rejected in strict
  modes; exported enum includes `unknown`.
- Semantic validator and exported schema reject contradictory/missing-raw
  parity claims; non-synthetic null `runtime_tree_sha256` auto-appends
  missing evidence; host_fixture records keep null runtime pins, flags and
  parity fields; NemoChonk identity/selector/step rules unchanged.
- All 17 PKT-02 objections remain fixed with regression tests and verbatim
  carry-forward in `prior-findings/PKT-02-OBJECTIONS.md`: cold eligibility,
  observed binding, NemoChonk fail-closed behavior, held-attempt retention,
  prompt-file confinement, positive-temp provenance, bridge ordering/lane
  validation, bwrap containment/limits and accurate disposition.

## Contract conformance and Frieren coverage

- (a) Pair ordering/interleaving: one invocation = one pair; >=5 measured
  pairs after warmup; AB/BA counterbalanced per cell; warmups excluded;
  failed/held retained; duplicate workload/pairing rejected.
- (b) Reset/restore: `controls.draft_state_reset`, `controls.reset_evidence`,
  per-step draft source and suffix-store hits; missing reset recorded as
  `not_reset`, never assumed; 0 cached not treated as equal draft history;
  non-synthetic binding requires observed prompt IDs/consumption, observed
  env/controls and globally distinct receipts/resets.
- (c) Positive-temp: separate diagnostic `positive_temp_probe` record type;
  never establishes parity or distributional equivalence; per-sample
  provenance and aggregate reset; lane/cell/slot seed schedule; matched-pair
  and host-fixture `comparison.positive_temp` null.
- (d) Receipt schema: controller fields and degraded `hm-matched-v2` mapping
  with explicit interface gaps, matched kinds/budgets, ordered arms, grouped
  lanes and unknown controls; matched contract accepts ordered width 1
  `{ref,nospec}` and width 4/8 `{ref,max8}` only.
- Rev 05:45Z contract pin recorded in `CONTRACT-PIN.json`; exported schema
  sha256 `8295dd59…`; rev 03:57Z NemoChonk adapter rules retained.

## Forensics summary

- Attempts 03 and 06 used the same greedy request but returned different
  lengths (360 vs 264) and different withheld response fingerprints, and
  assertion counts (5 vs 4); both structurally valid Python is not parity.
  Attempt 06 also failed post-run memory qualification (3,130.83 MiB below
  3,136 MiB). Raw token IDs and step logs were not retained, so records are
  incomplete. Low-entropy response fingerprint values and recovery details
  are withheld from shareable outputs.
- Attempt 18 returned a 2-token wrong answer; attempts 08 and 11 (different
  reasoning prompts) returned the same 2-token response fingerprint (compared
  internally; values withheld). Raw IDs/step logs absent.
- Archived 28/28 concurrent mismatches: raw per-pair records were not found
  in inspected summaries; archive aggregates and launch-1820 REPORT.md are
  documented. Rias row-count boundary arithmetic is recorded as hypothesis;
  HALO-16 host-model witness is context only; the >128 rollback clobber claim
  is withdrawn and not used.
- Options provenance: HIP_GRAPHS=0 explicit; CP_GRAPH omitted/default 0.

## Known gaps and next steps

1. Fresh dual blind review from scratch on the identical frozen PKT-17
   revision; no prior review or verdict carries forward. PKT-02 and PKT-08
   remain closed NOT CLEARED and their mirrors untouched.
2. Re-pin the workload suite with the installed tokenizer before any hardware
   run; dev suite uses `dev-byte-v1`.
3. Real controller/NemoChonk runs need fresh launch/restoration/reset receipts,
   matched-summary digest, trace-sink or receipt raw-ID capture, observed
   env/controls, and installed gateway; the dev adapter/qualification uses a
   fake transport and emits host_fixture/not_run.
4. Raw per-pair records for the 28/28 concurrent mismatches are missing from
   the inspected archive; if found, run them through `Matched20Bridge` and
   the row-count diagnostic study.
5. P5 cold-prefill/tool-return are schema/harness support only; no cleared
   hardware workloads or timing claims.
6. Answer-key evaluation needs `bwrap`; on a bwrap-less host production
   evaluation fails closed/unverified, bwrap-dependent tests skip with
   explicit reasons, and qualification records the answer-key self-test as
   unavailable/skipped with that reason while still failing on real failures.
7. Contract rulings and remaining notes are in `REQUIREMENTS-TRACE.md`
   sections 6-8.

## Handoff locations

- Captain artifacts: `captain-zero-two/handoffs/HALO-12/` (this packet plus
  `MANIFEST.sha256`) and `captain-zero-two/reports/HALO-12.md`.
- Shared schema for HALO-11: `~/.local/share/halomesh/work/HALO-12/shared/divergence-record-v1.schema.json`.
- PKT-17 review mirror: `project-halomesh/docs/pkt-17-matched-harness/`
  (complete credential-free bundle + `MANIFEST.sha256`).
- Frozen PKT-02 and PKT-08 mirrors (do not touch):
  `project-halomesh/docs/pkt-02-matched-harness/` and
  `project-halomesh/docs/pkt-08-matched-harness/`.
- Raw private qualification studies remain in the worktree
  `work/halo-12/qualification/dev-run/private/` (0600/0700) and are not
  copied into artifacts or the mirror.
