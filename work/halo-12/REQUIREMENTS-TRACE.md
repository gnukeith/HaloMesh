# HALO-12 requirements trace (PKT-17 fixed harness)

Contract source: Frieren `project-halomesh/docs/divergence-record-schema.md`
revision **2026-12-31T05:45Z** (size 22,536 bytes; sha256
`bfab46c1e6e317003b3ae88c8ebdb1b22532c52d83d8efd742a8a9b5ba8fd755`);
HALO-9 frozen `INTERFACE_CONTRACT.md`; evidence-index sha256 prefix
`fb62214d`; PKT-03 `smoke-and-parity-criteria.md`. Machine-readable pins are
in `CONTRACT-PIN.json`.

PKT-17 is a new packet ID for the fixed Track F matched harness after PKT-08
closed NOT CLEARED. It is review-only Track F dev qualification; no hardware,
cluster, network, benchmark, phase clearance or parity claim is made. PKT-02
and PKT-08 frozen mirrors are untouched. All 12 PKT-08 objections and the R1
non-blocking note are fixed with regression tests and carried verbatim with
pinned decision-record sha256s in `prior-findings/PKT-08-OBJECTIONS.md`; all
17 PKT-02 objections and its R1 non-blocking note remain verbatim in
`prior-findings/PKT-02-OBJECTIONS.md`; the 54 canonical prior-finding rows
remain verbatim in `prior-findings/PRIOR_OBJECTIONS.md` with an accurate
PKT-17 disposition (0 of 54 closed; controller/cohort21 out of scope).

## 1. Schema revisions

| Revision | Requirement | Implementation | Verification |
|---|---|---|---|
| 03:20Z | Missing raw IDs, termination mismatch, routing alignment edge cases | `schema.py` comparison rules, `parity.compare_greedy`, `parity.classify_divergence` | `test_schema.py`, `test_parity.py` |
| 03:28Z | `track` A/B/C/E/F, required `target` spellbreak/nemochonk, model fields in `extras.identity` | `schema.py`, `runner.py`, `harness.py` target-specific arms | `test_schema.py`, `test_harness.py`, `test_nemochonk.py` |
| 03:31Z | Per-step `verify_row_count`, `verify_count`, `rejected_count`, `journal_restore_count`, `kernel_path` | `schema.py` step validation, `runner.py` synthetic/diagnostic step fields, `parity.py` classifier | `test_schema.py`, `test_parity.py`, `test_harness.py`, qualification diagnostic studies |
| 03:34Z | `controls.draft_state_reset`, per-step `draft_source`/`suffix_store_hits`, reset both stores | `schema.py`, `harness.py` reset protocol/evidence, `runner.py` reset protocol | `test_schema.py`, `test_harness.py`, qualification reset counts |
| 03:36Z | Draft source labels `none|template|suffix_store|native_ngram|learned|mixed`; withdrawn >128 clobber rule | `schema.DRAFT_SOURCES`, `runner.py` draft source logging, `parity.py` state-restoration classification only on measured state mismatch | `test_schema.py`, `test_parity.py`, `test_harness.py` state diagnostic |
| 03:45Z | P5 prefill_cold/tool_return_warm, file-backed prompt IDs, per-side prompt consumption/truncation/answer key, cache state | `workloads.py` P5 descriptors and prompt files, `harness.py` private prompt-file materialization/cache validation, `schema.py` cache/side rules, `answer_keys.py` prompt-derived key | `test_workloads.py`, `test_harness.py` P5 tests, qualification P5 demos |
| 03:53Z | `record_type`; controller arm/kind/width/budget/temperature/receipt/summary/fresh-launch/restoration fields; reset evidence; 1-based ordinal and result; matched-pair positive_temp null; probe diagnostic-only; privacy rule | `schema.py` controls/comparison validation, `parity.build_record` record type and probe handling, `harness.py` controls/private modes, `controller_bridge.py` mapping, `stats.py` diagnostic counts | `test_schema.py`, `test_parity.py`, `test_harness.py`, `test_controller_bridge.py`, `test_stats.py`, qualification |
| 03:57Z | NemoChonk endpoint/identity addendum, raw IDs only from trace sink/receipt, no per-step instrumentation, drafting-off baseline, reference extras, smoke vs parity | `nemochonk.py` adapter (fail-closed reset/receipts/prompt binding/fresh readiness/observed evidence), `schema.py` NemoChonk identity/instrumentation validation, `runner.py` NemoChonk arms | `test_nemochonk.py`, `test_pkt17.py`, qualification NemoChonk fake-transport host_fixture study |
| 04:11Z–04:13Z | Revision encoding (`runtime_git_tree_id`, `runtime_commit` null unless verified commit, `base_pin`/`base_pin_type`, `diff_sha256`, real `runtime_tree_sha256` or null); `record_type: host_fixture` with null runtime pins/flags/null parity fields/`not_run`; `extras.step_meta` parallel-array alignment; missing-raw result restrictions; matched-pair/host-fixture `positive_temp` null | `schema.py` revision/record-type/comparison/step_meta/semantic validation, `parity.build_record` host-fixture branch + runtime_tree auto-missing, `harness.py` host-fixture revision default + binding, `stats.py` host-fixture exclusion, `controller_bridge.py` ordered/grouped mapping | `test_schema.py`, `test_parity.py`, `test_harness.py`, `test_controller_bridge.py`, `test_stats.py`, qualification |
| 05:45Z | `draft_source` adds explicit `unknown` for legacy wire value 3 (pool origin) with raw wire preserved in extras; strict modes never emit `unknown` | `schema.py` enum/strict-mode/raw-wire/missing-evidence/established checks, exported schema enum, `runner.py` raw wire preservation, `static_checks.py` enum check | `test_schema.test_draft_source_enum_matches_rev_0545`, `test_pkt17.test_draft_source_unknown_rules`, exported schema tests |
| PKT-17 fixes | All 12 PKT-08 objections (`PKT08-OBJ-1..4`, `PKT08-SOL-01..08`) plus R1 non-blocking note; inherited PKT-02 fixes retained | `schema.py`, `parity.py`, `harness.py`, `runner.py`, `nemochonk.py`, `controller_bridge.py`, `stats.py`, `workloads.py`, `answer_keys.py`, `qualify.py`, `privacy_scan.py`, `prior-findings/`, `CONTRACT-PIN.json` | 210 unit tests, 14/14 qualification checks both host modes, static checks, package/handoff privacy scan, forensics verifier |

## 2. HALO-9 INTERFACE_CONTRACT coverage (Frieren questions a/b/c)

**(a) Pair ordering and interleaving — covered.** One invocation equals one
pair; left/baseline = side A, right/candidate = side B; harness composes 5
measured pairs per cell after warmup with AB/BA alternation, records pair
index, order, arm per launch, fresh scope key per pair, and retains failed
and held pairs. Warmups are written under `warmup/` and excluded from
statistics. Duplicate workload IDs/pairings are rejected up front; pair IDs
are collision-safe. Qualification greedy study: 120 measured host_fixture
pairs, 24 warmups, AB 72 / BA 48, reset cleared 144 / not_reset 0; held/failed
retention and paired-estimate exclusion covered by unit tests.

**(b) Reset and restore evidence — covered.** `controls.draft_state_reset`
(suffix store, template history, scope key), `controls.reset_evidence`
(mechanism, observed result, per-step draft-source logged), per-step
`draft_source`/`suffix_store_hits`, controller `fresh_launch_ref`,
`restoration_receipt_ref`, `receipt_ref`, reset receipt. Missing/unconfirmed
reset is recorded as `not_reset` with `reset_protocol_unconfirmed` in missing
evidence; it is never assumed. The gateway-shared suffix store and template
history are reset between sides and runs; 0 cached is not treated as proof of
equal history. Non-synthetic studies bind observed prompt IDs/consumption,
observed arm env and observed controls (budget, sampling, revision, selectors,
cache state), globally distinct receipt references across warmups and
measured pairs/samples, greedy reset receipt A/B independence, matched summary
and (for Spellbreak) nonempty aligned step/draft-source evidence; absent or
contradictory evidence yields `incomplete`.

**(c) Positive-temperature probe support — covered as separate diagnostic.**
`record_type: positive_temp_probe`, pre-registered test parameters with
contract temperature 0.7 / top_p 0.95, distinct predeclared seeds per
lane/cell/slot/side/sample (lane stride `cells_count*slots_per_cell*2*n`,
cell stride `slots_per_cell*2*n`, compact slot indexing), per-sample fresh
launch/restoration/receipt/reset evidence, per-sample isolated scope keys and
`probe_sample_index`, per-sample controller evidence preserved and validated,
aggregate reset `not_reset` if any sample is unconfirmed. Probes are never
matched parity pairs: `parity_verdict` stays `not_run`/`incomplete`,
`positive_temp_details.equivalence_established` is always false,
`equivalence_test_passed` preserves the statistical result separately, and
missing independence/controls yields `not_run`/`incomplete`. Matched pairs
have `comparison.positive_temp: null`. The existing matched20-dev controller
cannot run probes; `Matched20Bridge.positive_temp_spec()` raises
`positive_temp_unsupported` and capabilities record
`positive_temp_probe_diagnostic_only`.

**(d) Receipt schema mapping — covered with explicit gaps.** The bridge
converts `hm-matched-v2` into degraded records: raw token IDs null, keyed
first-divergence results in extras, `matched_summary_sha256` set from the
summary digest, invocation/receipt/fresh-launch/restoration references marked
`unrecorded:...` where absent, unknown controls retained as `unrecorded`, and
interface gaps listed. Matched contract acceptance: ordered width 1
`{ref,nospec}`, width 4/8 `{ref,max8}` with complete matching greedy shapes;
controller kinds `code|edit|reason|prose|mix`; budgets `256|512|1024`;
per-request kind present/valid/equal across summary and both arms; anything
else raises `unsupported_width` / `unsupported_matched_arm_pair` /
`positive_temp_unsupported` / `lane_coverage_invalid` / `unsupported_kind` /
`unsupported_budget` / `malformed_summary` / `lane_kind_mismatch` (workload
budget mismatches remain `budget_mismatch`). Lanes are exact coverage
`0..width-1` and grouped under one invocation record, never counted as
independent matched attempts; one record/lane evidence is preserved even for
cancelling width-4 length divergences. The bridge docstring/capabilities label
`matched20-dev` archived/unfinished with the external controller review gate
explicitly open (not approved by PKT-02/PKT-08/PKT-17).

## 3. Held-out workloads and answer keys

12 independent held-out tasks across coding, edits and prose, plus P5
descriptors. Answer keys are derived from task specifications only, never
from model outputs; self-test passes 12/12 tasks with reference sources
accepted and mutated outputs rejected. Model-generated Python runs only in
verified `bwrap` isolation away from operator resources, with RLIMITs applied
before execution (CPU 2 s, AS 256 MiB, core 0, fsize 0, nofile 16), bounded
stdin cap 1,048,576 bytes (above `MAX_CODE_BYTES` + JSON envelope), direct
`/proc/self/ns/net` parent-vs-child network-namespace containment probe, and
fail-closed `sandbox unavailable` when isolation is not available (returns
`correct: None`, `unverified: True`); >256 MiB allocation fails closed and
valid code up to `MAX_CODE_BYTES` succeeds. `dev-byte-v1` tokenization is
documented dev-only; re-pin with the installed tokenizer before hardware runs.
Host requirement: a working `bwrap` binary and verified isolation are needed
for answer-key Python evaluation and self-test; on bwrap-less hosts production
evaluation remains fail-closed/unverified, bwrap-dependent unit tests skip
with explicit reasons, and qualification records `answer_keys_selftest` as
unavailable/skipped with the reason while still failing on real failures.

Qualification under PKT-17: **fedora with bwrap: 210 unit tests pass (0
skipped), 14/14 qualification checks pass, static checks pass (28 Python
files), package privacy scan clean; bwrap-less simulation: 202 passed / 8
skipped / 0 failed, qualification PASS with `answer_keys_selftest`
unavailable/skipped (`bwrap not installed`)**. All emitted qualification
records are validated against both the semantic validator and the exported
JSON Schema: greedy study 144 records (120 measured + 24 warmups), each
positive-temp study 6 records (5 measured + 1 warmup), diagnostic boundary 30
records (25 + 5), state diagnostic 6 records (5 + 1), P5 studies 6 records
each (5 + 1), NemoChonk study 6 records (5 + 1). Greedy synthetic study:
120 measured host_fixture records (24 warmups, AB 72 / BA 48, fixture
synthetic equality 120 in extras, parity fields null, parity_verdict not_run,
runtime dimensions missing/excluded). Synthetic positive-temp pass/bias
studies: 5 host_fixture each, fixture probe verdict pass/fail only in extras,
per-sample seeds distinct across schedule, fresh refs distinct, all sample
resets confirmed, sample binding ok, parity not_run, runtime dimensions
missing/excluded, `equivalence_established` 0. Non-synthetic
positive_temp_probe semantics are covered by unit tests (diagnostic only,
parity not_run/incomplete, equivalence_established false, per-sample
controller evidence/reset aggregation). Diagnostic boundary/state studies:
25/5 host_fixture pairs with classifier results in extras (20 arithmetic
proven / 5 undetermined unverified; 5 state_restoration proven with rollback
accounting), parity not_run, runtime dimensions excluded. Bridge sample:
ordered ref/nospec, one grouped width-1 record, 7 contract rejections,
unknown controls retained, external controller gate open. P5
prefill_cold_131072 and tool_return_warm_8192: private prompt files
materialized and verified (bytes/count/sha256/prompt_sha, 0600/0700), observed
prompt consumption verified, warm prefix 4096 cached not counted as cold,
runtime dimensions missing/excluded for host_fixture. NemoChonk
fake-transport study: 5 host_fixture records, null runtime pins, parity
not_run, fixture equality only in extras, runtime dimensions excluded,
observed env/controls providers, identity/reference/steps evidence recorded.

## 4. Evidence-index objections accounting

The harness does not modify the evidence-index and **closes 0 of its 54
canonical prior-finding rows**. All 54 rows are retained verbatim in
`prior-findings/PRIOR_OBJECTIONS.md` with a PKT-17 disposition stating
NOT CLOSED (out of scope for review-only Track F dev qualification;
controller/cohort21 items out of scope; no P0 rehearsal, re-freeze or approval
claim). The 17 PKT-02 objections and 12 PKT-08 objections are carried verbatim
with pinned decision-record sha256s and separate PKT-17 resolution maps in
`prior-findings/PKT-02-OBJECTIONS.md` and
`prior-findings/PKT-08-OBJECTIONS.md`. Relevant items:

| Item | Relationship to this deliverable |
|---|---|
| G1 | 28/28 archived concurrent mismatches remain unresolved; harness provides first-divergent-token isolation and a separate verify_row_count diagnostic study; raw per-pair records were not found in inspected summaries |
| G2 | Attempts 03/06/18 preserved as incomplete evidence; no token IDs inferred from visible text; positive-temp distribution evidence kept separate and diagnostic-only |
| G3 | NemoChonk end-to-end cluster generation still unverified; adapter is dev-qualified with fake transport as host_fixture only; identity fields standardized per PKT-03; drafting-off baseline enforced; observed env/controls required |
| G4 | 409,600-token cold prefill remains unverified; P5 is schema/harness support only, no timing claim |
| G5 | matched20-dev still unfinished; bridge records its interface gaps, labels external controller gate open, and does not claim a frozen/approved controller packet |
| G6 | Cohort21 freeze gap unchanged; out of scope for PKT-17 |
| G7 | profiler live-01 patch gap unchanged; not touched |
| P1–P6 | profiler/archive objections remain open or informational; no profiler runs or claims here |
| U1–U6 | no historical unsafe fixtures or real restore hooks used; synthetic/fake fixtures only; no cluster/SSH/hardware/network calls; no credentials or retired stock models; no historical root deletion |

## 5. Safety and privacy checks

- `scripts/static_checks.py`: AST parse, stdlib import allowlist, no shell or
  process calls outside the bounded answer-key child sandbox, no network
  outside the NemoChonk urllib adapter, no personal or tmp paths, no
  credential patterns, JSON Schema export consistency, rev 05:45Z/`unknown`
  enum checks.
- `scripts/privacy_scan.py --mode package|handoff`: credential/path scan and
  structured private-data scan for handoff JSON/Markdown/text/log files;
  shipped `.log` files are covered; low-entropy response fingerprints and
  recovery details are excluded from shareable forensics outputs. Verbatim
  prior-findings files under `prior-findings/` are exempt from marker checks
  (and the canonical ledger from historical evidence-path checks) so exact
  decision-record/ledger wording is preserved; credential checks still apply.
- Harness writes study records, artifacts, index, summary and prompt files
  with 0700 directories and 0600 files; qualification verifies modes on every
  study and verifies private prompt files; prompt paths are confined to the
  study root with no traversal/symlink escape and no ancestor chmod.
- Reports, handoff docs and forensics omit token IDs, prompts, responses,
  request hashes, keyed digests and low-entropy response fingerprints;
  exception/error text is scrubbed of credential-like material; non-finite
  telemetry is sanitized to null with `non_finite_metric`.

## 6. Contract rulings folded (rev 05:45Z and inherited)

1. `draft_source` adds explicit `unknown` for legacy wire value 3 (pool
   origin), with raw wire preserved in extras (`wire_draft_source` or
   `native_sources_raw`), `draft_source` in missing evidence, never supporting
   `established`, and rejected in strict draft modes.
2. Missing-raw records (`greedy_exact_match: null`) may carry `result: null`,
   `length_divergence` or `finish_divergence` with null index/ordinal and
   `incomplete` parity; `identical`/`token_divergence` are rejected without
   raw IDs. Missing-raw `length_divergence` requires differing
   `tokens_committed` or `extras.controller_bridge.lanes` divergence plus
   `termination_mismatch: true`; missing-raw `finish_divergence` requires
   `termination_mismatch: true` plus an actual stop/count difference.
   `token_divergence` requires retained raw IDs on both sides and a raw index.
   Equal-count length/finish contradictions are rejected.
3. Synthetic dev fixtures are `record_type: host_fixture` with
   `extras.fixture_model: true`, `reached_runtime_branches: false`,
   `timing_measured: false`, all runtime pins null, source anchors in
   `extras.fixture_anchors`, null parity fields and `parity_verdict: not_run`;
   synthetic equality/probe results live only in extras. Non-synthetic
   `positive_temp_probe` records keep diagnostic-only semantics.
4. Degraded bridge records derive `result` from observed counts/finish
   (`length_divergence` when `tokens_committed` differ, `finish_divergence`
   when `stop_reason` differs, else null), leave first index/ordinal null,
   keep keyed result in extras, list `keyed_divergence_index` in missing
   evidence, enforce matched kinds/budgets and lane-kind binding, and preserve
   per-lane evidence even for cancelling length divergences.
5. NemoChonk non-synthetic records require the exact standardized PKT-03
   identity key set (optional `tokenizer_hash_blake3`), drafting-off selectors,
   no per-step instrumentation, and `undetermined`/`unverified` divergence.
   Observed env/controls must come from providers or explicit gateway fields;
   requested settings are never copied as observed. Smoke requires native
   drafting-off greedy request, completed clean nonempty raw-bound completion,
   observed prompt IDs/consumption, gateway readiness, raw-ID source and
   confirmed lifecycle/reset receipts.
6. `controls.controller` fields are mandatory for matched-pair records; the
   adapter accepts a configured matched-summary digest and fresh-launch/
   restoration receipt references and fails closed without them. Receipt
   references are globally fresh across warmups and measured pairs/samples;
   greedy reset receipts require A/B independence.
7. Revision typing follows rev 04:13Z: `runtime_git_tree_id` is a 40-hex Git
   tree id, `runtime_commit` is null unless a separately verified commit
   exists, `base_pin_type` is `commit|tree|unknown`, and `runtime_tree_sha256`
   is a real content digest or null with missing evidence. Statistics require
   `stats.cold_eligible` (completed, `truncated_input is False`, cold cache,
   int warm-prefix 0, int cached-token 0, `prefill_truncated is False`, finite
   cold rate) and verified matched pairs for paired estimates.

## 7. PKT-08 objection resolution trace (PKT-17)

All 12 objections plus the R1 non-blocking note are reproduced verbatim in
`prior-findings/PKT-08-OBJECTIONS.md`; each is addressed in PKT-17 pending
fresh blind review.

| ID | Fix summary | Primary regression tests |
|---|---|---|
| PKT08-OBJ-1 | Exported schema rev 05:45Z allOf branches for matched_pair raw/missing-raw, token raw-only, length/finish conditional, identical raw-true; stdlib exported-schema validator; every emitted qualification record validated against both | `test_pkt17.ExportedSchemaRev0545Tests`, `test_schema.test_exported_json_schema_has_enforceable_cross_field_rules`, `test_qualify` schema checks |
| PKT08-OBJ-2 | Positive-temp lane/cell/slot seed strides, multi-cell study, observed arm env binding, global receipt freshness | `test_pkt17.test_positive_temp_seed_schedule_is_lane_cell_slot_disjoint`, `test_multi_cell_positive_temp_study_runs_and_records_scheme`, `test_observed_arm_env_binding`, `test_receipt_freshness_global_and_reset_pair_independence` |
| PKT08-OBJ-3 | Fail-closed semantic binding (reset/scope/blocking evidence, arm labels/budget/sampling, not_run raw, established contradictions, greedy reset A/B independence) | `test_pkt17.test_semantic_binding_rejects_contradictions`, `test_schema.test_established_contradictions_are_rejected`, `test_harness` binding tests |
| PKT08-OBJ-4 | `stats.cold_eligible` complete condition set; translate sets `prefill_truncated`; verified matched-pair filtering; parity status only matched_pair; `record_type` in cell key | `test_pkt17.test_cold_eligibility_requires_all_conditions`, `test_translate_marks_prefill_truncated_when_input_truncated`, `test_paired_estimates_require_verified_matched_attempts`, `test_record_type_in_cell_key_and_positive_temp_parity_not_measured` |
| PKT08-SOL-01 | Preserve reported `tokens_committed` with mismatch marker and incomplete verdict; schema/semantic rejection of contradictory established | `test_pkt17.test_tokens_committed_mismatch_preserved_and_downgrades`, `test_runner`/`test_parity`/`test_schema` mismatch tests |
| PKT08-SOL-02 | Observed env/controls binding; NemoChonk observed providers; global receipt freshness including warmups; reset receipt independence | `test_pkt17.test_observed_arm_env_binding`, `test_nemochonk_evidence_does_not_copy_requested_settings`, `test_receipt_freshness_global_and_reset_pair_independence` |
| PKT08-SOL-03 | Reject equal-count length/finish contradictions, missing-raw finish without termination/count difference, missing-raw length without differing counts or lane divergence; exported schema coherent; unreachable keyed branch removed | `test_pkt17.ExportedSchemaRev0545Tests.test_exported_schema_and_semantic_reject_contradictions`, `test_schema.test_divergence_ordinal_and_count_conflicts_are_rejected` |
| PKT08-SOL-04 | Paired estimates exclude incomplete/binding-missing/truncated/blocking-missing/non-matched; explicit exclusions; cold flags disabled for unverified | `test_pkt17.test_paired_estimates_require_verified_matched_attempts`, `test_stats.test_paired_deltas_exclude_held_and_failed_sides` |
| PKT08-SOL-05 | Held/failed retention via `_fallback_record`; non-finite telemetry sanitized and retained; failed NemoChonk reference retained; exception secrets scrubbed; bwrap unavailable `answer_key_match` None | `test_pkt17.test_held_nonfinite_metric_is_sanitized_and_retained`, `test_nemochonk_failed_reference_attempt_still_retained`, `test_exception_secrets_are_scrubbed`, `test_answer_key_sandbox_unavailable_is_unverified_none` |
| PKT08-SOL-06 | Smoke certifies native drafting-off greedy request, clean nonempty raw-bound completion, observed prompt consumption/IDs, readiness, raw source, lifecycle/reset receipts; shortcuts rejected | `test_pkt17.test_smoke_certifies_native_greedy_lifecycle_and_rejects_shortcuts` |
| PKT08-SOL-07 | Bridge matched kinds/budgets, per-request/lane kind binding, prose-in-code rejection, one record per invocation, preserved cancelling lane evidence | `test_pkt17.test_bridge_rejects_kind_budget_and_lane_kind_violations`, `test_controller_bridge` |
| PKT08-SOL-08 | Prompt-file confinement before mkdir/open/chmod, traversal/symlink refusal, exclusive 0600, nested dirs inside root only, no ancestor chmod | `test_pkt17.test_prompt_file_traversal_and_symlink_escape_refused_before_touching_outside`, `test_nested_prompt_file_is_private_and_does_not_chmod_ancestors`, `test_workloads` |
| R1 non-blocking | Direct network-namespace containment probe; unavailable sandbox unverified None; 63-bit token bound; non-string finish unmapped; transport exception scrubbing; dead lines/unreachable branch removed; empty `token_ids: []` retained; parity status/cell key fixed; cancelling lane evidence preserved | `test_pkt17` tests above, `test_answer_keys`, `test_nemochonk`, `test_controller_bridge`, `test_runner`, `test_stats` |

## 8. Inherited PKT-02 objection resolution trace

All 17 PKT-02 objections and the R1 non-blocking note remain verbatim in
`prior-findings/PKT-02-OBJECTIONS.md`; the fixes from PKT-08 are retained in
PKT-17 with regression coverage.

| ID | Fix summary | Primary regression tests |
|---|---|---|
| PKT02-R2-01 | Semantic validation of retained streams/counts/stops/divergence/ordinal; JSON Schema allOf cross-field rules; CLI semantic validation | `test_schema.SchemaSemanticBindingTests`, `test_cli.test_validate_record`, `test_parity` |
| PKT02-R2-02 | Fake-transport NemoChonk qualification host_fixture/not_run with null pins; host fixtures excluded from runtime parity/timing | `test_nemochonk.test_fake_transport_synthetic_study_is_host_fixture_not_run`, `test_stats.test_host_fixtures_are_excluded_from_runtime_parity_timing_and_paired_stats`, `test_harness.StudyRunTests` |
| PKT02-R2-03 | Harness binds observed prompt IDs/count, observed env/controls, budget, sampling, revision, selectors, cache, reset, distinct receipts, matched summary and step/draft-source evidence; pinned workloads consumable; duplicates rejected | `test_harness.HarnessBindingRegressionTests`, `test_schema.SchemaSemanticBindingTests`, `test_pkt17` |
| PKT02-R2-04 | NemoChonk fail-closed reset/receipts/prompt IDs/count/finish mapping/fresh readiness/observed env/controls/smoke completion | `test_nemochonk.NemoChonkAdapterTests`, `NemoChonkHarnessIntegrationTests`, `test_pkt17` |
| PKT02-R2-05 | Held/failed attempts retained without success summary; duplicate configs rejected; collision-safe pair IDs; paired stats exclude non-completed | `test_harness.HarnessBindingRegressionTests.test_held_attempts_without_success_summary_are_retained`, `test_stats.test_paired_deltas_exclude_held_and_failed_sides`, `test_pkt17` |
| PKT02-R2-06 | Private confined prompt files materialized/verified; cold rate/status/paired eligibility filters; warm-only cold_prefill missing | `test_harness.P5PrefillSupportTests`, `test_stats` cold/warm tests, `test_pkt17`, qualification P5 checks |
| PKT02-R2-07 | Bridge ordered arms, matched greedy shapes/kinds/budgets, exact lane coverage, grouped invocation record, unknown controls retained | `test_controller_bridge.BridgeDegradeTests`, `test_pkt17` |
| PKT02-R2-08 | Positive-temp contract 0.7/0.95, distinct predeclared schedule seeds with lane/cell strides, per-sample evidence/scopes/probe index, aggregate reset, controller evidence preserved | `test_harness.PositiveTempStudyTests`, `test_parity.PositiveTempTests`, `test_pkt17` |
| PKT02-R2-09 | Verified bwrap isolation with process limits, direct netns check and bounded stdin; fail-closed unavailable; `.log` privacy scanning; low-entropy fingerprints/preimage recovery check withheld/removed | `test_answer_keys` sandbox tests, `test_pkt17`, `scripts/privacy_scan.py`, `scripts/verify_forensics.py` |
| PKT02-R2-10 | Accurate PKT-17 disposition (0 of 54 closed; review-only dev qualification; controller/cohort21 out of scope); bridge gate explicitly open | `prior-findings/PRIOR_OBJECTIONS.md`, `prior-findings/PKT-02-OBJECTIONS.md`, `controller_bridge.py` |
| PKT02-OBJ-1 | 54 canonical rows retained verbatim with accurate PKT-17 disposition; PKT-02/PKT-08 objections verbatim with pinned decision-record hashes | `prior-findings/*`, `CONTRACT-PIN.json` |
| PKT02-OBJ-2 | Cold-prefill eligibility and paired completed filtering; cold_prefill.status measured only with valid_n > 0 | `test_stats` cold/paired tests, `test_pkt17` |
| PKT02-OBJ-3 | runtime_tree_sha256 auto-appended to missing_evidence for non-host records; null runtime_tree non-synthetic studies complete | `test_harness.HarnessBindingRegressionTests.test_obj3_non_synthetic_study_with_null_runtime_tree_sha256` |
| PKT02-OBJ-4 | Established matched_pair semantic invariants; extras.synthetic bypass forbidden; JSON Schema allOf rules | `test_schema.SchemaSemanticBindingTests`, `test_cli.test_validate_record`, `test_pkt17` |
| PKT02-OBJ-5 | NemoChonk reset boundary/receipts/fresh readiness/reference prompt IDs/unmapped finish/observed evidence; fake qualification host_fixture | `test_nemochonk` adapter/integration tests, `test_pkt17`, qualification nemochonk_adapter_study |
| PKT02-OBJ-6 | Positive-temp reset aggregation across all samples; controller evidence preserved/validated; distinct scopes; probe_sample_index | `test_harness.PositiveTempStudyTests` later-sample reset/evidence tests, `test_pkt17` |
| PKT02-OBJ-7 | Answer-key child limits called before execution; stdin cap > MAX_CODE_BYTES envelope; direct netns containment; allocation/limit tests | `test_answer_keys` sandbox tests, `test_pkt17` |

### JSON Schema vs semantic validator boundary

The exported JSON Schema enforces shape/types and these cross-field rules via
`allOf` (7 root branches): host_fixture null runtime pins/flags/null parity
fields/not_run; matched_pair greedy temperature 0, positive_temp null and
boolean/nullable greedy_exact_match with missing-raw result restrictions;
positive_temp_probe contract 0.7/0.95 and parity not_run/incomplete;
result-specific ordinal/termination rules (token divergence raw-only integer
ordinal, length divergence null ordinal with raw/missing-raw conditional
rules, finish divergence null index/ordinal and termination true with
raw/missing-raw conditional rules, identical raw-true null index/ordinal and
termination false); side raw-token/steps conditional nullability; and
`draft_source` enum including `unknown`. The semantic validator additionally
enforces evidence-vs-verdict consistency that JSON Schema cannot express from
retained data: retained token equality/counts, `tokens_committed` mismatch
preservation, stop-reason cleanliness, divergence token IDs vs retained
streams, ordinal equality to index + 1, strict-prefix length evidence,
equal-count contradiction rejection, per-step draft-source value alignment,
`unknown` raw-wire/missing-evidence/strict-mode/established rules, observed
arm env/controls and global receipt freshness, recorded (non-placeholder)
controller references and summary for established parity,
`extras.synthetic: true` only on host_fixture, `runtime_tree_sha256` missing
evidence, and NemoChonk identity/selector/step semantics.
