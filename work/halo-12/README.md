# HALO-12 matched comparison harness (Track F, Spellbreak + NemoChonk) — PKT-17

Runner-agnostic matched-pair comparison harness implementing Frieren's
`divergence-record/1` contract at revision **2026-12-31T05:45Z** (contract
sha256 `bfab46c1e6e317003b3ae88c8ebdb1b22532c52d83d8efd742a8a9b5ba8fd755`).
One harness serves both model targets; model-specific adapters plug in through
the `RunnerRequest -> SideResult` boundary. Standard library only.

PKT-17 is a **new packet ID** for the fixed Track F matched harness after the
PKT-08 blind review closed PKT-08 NOT CLEARED. It is not "PKT-08 rev 2" and
not a revision of PKT-02; the frozen PKT-02 and PKT-08 mirrors are untouched.
All 12 PKT-08 blind-review objections (4 R1 + 8 R2) and the R1 non-blocking
note are fixed here with regression tests, and the exact decision-record
objections are carried verbatim with pinned sha256s in
`prior-findings/PKT-08-OBJECTIONS.md`. The 17 PKT-02 decision-record
objections and R1 non-blocking note remain verbatim in
`prior-findings/PKT-02-OBJECTIONS.md`. The 54 canonical prior-finding rows
remain verbatim in `prior-findings/PRIOR_OBJECTIONS.md` with an accurate
PKT-17 disposition (0 of 54 closed; review-only Track F dev qualification;
controller/cohort21 out of scope). PKT-17 is review-only dev qualification:
no hardware, cluster, network, benchmark, phase clearance or parity claim.

## Layout

| Path | Purpose |
|---|---|
| `matched_harness/schema.py` | Contract constants, strict record validation with semantic cross-field binding, exported JSON Schema (7 root `allOf` branches), stdlib exported-schema validator, NemoChonk identity validation |
| `matched_harness/answer_keys.py` | Independent held-out answer keys (12 tasks) and bounded pure-Python evaluator in verified bwrap isolation with direct network-namespace containment probe and process limits |
| `matched_harness/workloads.py` | Held-out workload suite with pinned token IDs, histories, answer keys, P5 descriptors, confined prompt-file writer |
| `matched_harness/parity.py` | First-divergent-token isolation, divergence classifier, greedy comparison (including `tokens_committed` mismatch detection), diagnostic positive-temp probe test, record builder |
| `matched_harness/runner.py` | Runner boundary, Spellbreak and NemoChonk arm/selector tables, `SyntheticRunner` with observed env/controls, `RecoveryControllerRunner`, observed prompt-ID binding, non-finite telemetry sanitization and error scrubbing |
| `matched_harness/nemochonk.py` | NemoChonk gateway adapter (PKT-03 endpoint/identity/raw-ID rules; observed env/controls providers or gateway readiness; fail-closed reset/receipts/prompt binding/fresh readiness; strict smoke certification) |
| `matched_harness/harness.py` | Study schedule (warmup, interleaved counterbalanced AB/BA), per-sample positive-temp provenance with lane/cell/slot seed strides, observed arm env/controls binding, global receipt freshness tracking, confined prompt-file materialization, retention/fallback records, private record writing |
| `matched_harness/stats.py` | Descriptive statistics, bootstrap 95% CI, four-dimension aggregation, centralized `cold_eligible`, verified matched-pair filtering, host-fixture exclusion, explicit pair exclusion accounting |
| `matched_harness/controller_bridge.py` | Degraded `hm-matched-v2` summary adapter with ordered arm/lane validation, matched kinds `code|edit|reason|prose|mix`, matched budgets `256|512|1024`, per-lane kind binding, grouped invocation lanes, preserved lane evidence, unknown controls and explicit interface gaps |
| `matched_harness/cli.py` | CLI: version, answer-key self-test, schema/manifest export, validate, synthetic study, bridge capabilities |
| `tests/` | 210 unit tests (synthetic/fake fixtures only; no cluster, hardware or network; bwrap-dependent answer-key tests skip with explicit reasons on bwrap-less hosts) |
| `scripts/` | Static checks, privacy scan, qualification driver, manifest builder, forensics verifier |
| `schema/divergence-record-v1.schema.json` | Exported JSON Schema for the frozen contract rev 05:45Z (sha256 `8295dd59bda3d1460b579bb02e03192448c54a1a4e97f4cddf6ad1f839f89352`) |
| `CONTRACT-PIN.json` | Machine-readable pins: contract rev/sha, schema export sha, decision-record sha256s, canonical ledger sha, 0/54 closure status |
| `forensics/` | Privacy-safe attempt 03/06/18 and 28/28 concurrent-mismatch evidence and report (no visible fingerprints or preimage values) |
| `prior-findings/PRIOR_OBJECTIONS.md` | 54 canonical prior-finding rows verbatim + accurate PKT-17 disposition (0 of 54 closed) |
| `prior-findings/PKT-02-OBJECTIONS.md` | All 17 PKT-02 objections + R1 non-blocking note verbatim from decision-record sha256 `c22ae6fa…` + per-item PKT-17 resolution map |
| `prior-findings/PKT-08-OBJECTIONS.md` | All 12 PKT-08 objections + R1 non-blocking note + reviewer prior-findings notes verbatim from decision-record sha256 `7ffc7cdff…` + per-item PKT-17 resolution map |
| `qualification/dev-run/` | Public qualification summary and log (private raw studies excluded) |

## What the harness guarantees

- **Matched pairs:** one invocation = one pair; left/baseline side A and
  right/candidate side B; at least 5 interleaved counterbalanced measured
  pairs (AB/BA) after warmup; warmups retained but excluded from statistics;
  failed and held runs retained and counted, never dropped; duplicate
  workload IDs/pairings rejected up front; pair IDs collision-safe. Failed or
  held attempts produce schema-valid incomplete records/index entries via
  `_fallback_record` rather than aborting retention.
- **Pinned controls and binding:** revision hashes, mode selectors, requested
  and **observed** arm environment, prompt token IDs (file-backed for large P5
  prompts; private 0600 files under 0700 dirs with verified
  bytes/count/sha256/prompt_sha), history, budget, sampling, cache state,
  scope key, controller invocation/receipt/fresh-launch/restoration/reset
  references, reset evidence. Non-synthetic studies bind observed prompt IDs
  and consumption count, observed arm env (`arm_env_unobserved` /
  `arm_env_binding_mismatch` when missing or mismatched), observed controls
  (budget, sampling, selectors, revision, cache state) and the matched
  summary; absent or contradictory evidence yields `incomplete`, never parity.
- **Receipt freshness:** global receipt-reference tracking spans warmups and
  measured pairs/samples; a reused launch, restoration, controller or reset
  receipt is rejected (`fresh_launch_not_independent`,
  `restoration_not_independent`, `controller_receipt_not_independent`,
  `reset_receipt_not_independent`), and greedy reset receipts require A/B
  independence.
- **Semantic validation:** `schema.validate_record` verifies retained raw
  streams, counts, stop reasons, first-divergence index/token IDs and the
  1-based ordinal rule; `established` requires identical retained streams,
  clean equal stops, matching counts, recorded controller refs and summary,
  observed arm env/controls, bound resets and no blocking missing evidence.
  Contradictory claims, equal-count length/finish contradictions, missing-raw
  token divergence, missing-raw finish without termination/count difference,
  missing-raw length without differing `tokens_committed` or controller-bridge
  lane divergence, unbound arm labels/budget/sampling, `not_run` with retained
  raw streams, `not_reset`/unrecorded scope/reset evidence for `established`,
  and `extras.synthetic: true` outside `host_fixture` are rejected.
- **`draft_source` rev 05:45Z:** `DRAFT_SOURCES` includes `unknown` for legacy
  wire value 3 (pool origin); `unknown` must preserve raw wire evidence in
  `extras` (`wire_draft_source` or `native_sources_raw`), must list
  `draft_source` in missing evidence, cannot support `established`, and is
  rejected in strict draft modes (`off`, `suffix_only`,
  `learned_dspine2_only`, `hybrid`, `drafting_off`, `learned_dspine2_b8`).
- **JSON Schema alignment:** the exported schema keeps 7 root `allOf`
  branches: matched-pair raw-conditional branch, token raw-only branch,
  length raw/missing-raw conditional branch, finish raw-conditional branch,
  identical raw-true branch, and record-type branches. Missing-raw matched
  pairs allow `null`, `length_divergence` or `finish_divergence` with null
  index/ordinal and `incomplete` parity; missing-raw length requires differing
  `tokens_committed` or controller-bridge lane divergence with
  `termination_mismatch: true`; missing-raw finish requires
  `termination_mismatch: true` plus an actual stop/count difference. A stdlib
  `validate_exported_schema` checker supports the Draft 2020-12 keywords used
  here; unit tests and qualification validate every emitted record with both
  the semantic validator and the exported schema.
- **Greedy parity:** exact committed raw-token-ID equality with matching
  termination. Similar text is never parity; visible text is never used to
  infer token IDs. First divergent index is 0-based; `first_divergent_ordinal`
  is 1-based; `result` is `identical | token_divergence | length_divergence |
  finish_divergence`. Strict-prefix length divergence has null ordinal; token
  divergence requires ordinal == index + 1 and retained raw IDs on both sides.
  Reported `tokens_committed` that conflicts with retained IDs is preserved,
  flagged with `tokens_committed_mismatch`, and downgrades the verdict to
  `incomplete` in normalize, translate and greedy comparison. Explicit empty
  `token_ids: []` stays empty unless `raw_token_ids_retained is False`.
- **Record types:** `matched_pair`, `positive_temp_probe`, and `host_fixture`.
  Host fixtures set `extras.fixture_model: true`,
  `reached_runtime_branches: false`, `timing_measured: false`, null runtime
  pins in `controls.revision`, source anchors in `extras.fixture_anchors`,
  null parity fields and `parity_verdict: "not_run"`; synthetic
  equality/probe results live only in extras. Synthetic dev studies (greedy,
  positive-temp and fake-transport NemoChonk qualification) are host fixtures
  and are excluded from runtime parity, timing cells and paired estimates;
  `positive_temp_probe` records are used for non-synthetic probe invocations.
- **Revision encoding:** `controls.revision` carries `manifest_sha256`,
  `runtime_git_tree_id`, `runtime_commit` (null unless a separate verified
  commit exists), `base_pin`, `base_pin_type` (`commit|tree|unknown`),
  `diff_sha256`, `runtime_tree_sha256` (real content digest only, else null
  with `runtime_tree_sha256` auto-appended to `missing_evidence` for
  non-host records), and `overlay`.
- **Step metadata:** `extras.step_meta` is accepted as an additive
  parallel-array layout only when every array aligns 1:1 with `steps[]`;
  `per_step_draft_source_logged: true` requires nonempty steps on both sides
  and aligned `draft_source_by_step` values matching each step.
- **Positive-temperature probes:** contract temperature 0.7 and top_p 0.95;
  pre-registered test parameters; predeclared schedule uses distinct seeds per
  lane/cell/slot/side/sample with lane stride
  `cells_count*slots_per_cell*2*n`, cell stride `slots_per_cell*2*n` and
  compact slot indexing; per-sample fresh launch/restoration/receipt/reset
  evidence, per-sample isolated scope keys, populated `probe_sample_index`,
  per-sample controller evidence preserved and validated; aggregate reset is
  `not_reset` if any sample is unconfirmed; missing independence/controls
  yields `not_run`/`incomplete`. Probes are diagnostic only: `parity_verdict`
  is `not_run` or `incomplete`, never `established`/`failed`;
  `equivalence_established` is always false and `equivalence_test_passed`
  preserves the statistical result separately.
- **Statistics eligibility:** centralized `stats.cold_eligible` requires a
  completed side, `truncated_input is False`, cold cache state,
  `warm_prefix_tokens` integer 0, `cached_tokens` integer 0,
  `prefill_truncated is False`, and a finite cold rate. Paired decode and
  cold estimates require verified matched pairs: `matched_pair` record type,
  completed sides, `truncated_input is False`, no missing pair binding,
  matching prompt consumption, non-incomplete/not_run verdict, and no blocking
  missing evidence. Unverified matched pairs increment
  `pairs_incomplete` and are excluded explicitly in
  `paired_estimates.exclusions` (`pairs_excluded_non_matched_pair`,
  `pairs_excluded_...`); cold arm flags are disabled for unverified sides.
  `cold_prefill.status` is `measured` only when `cold_prefill_valid_n > 0`,
  else `missing`; `dimensions.parity.status` is `measured` only when a
  matched_pair is present, else `not_run`/`missing`; cell keys include
  `record_type`. Host fixtures are excluded from runtime parity/timing
  results.
- **Reset evidence:** explicit suffix-store and template-history reset state,
  recorded scope key, and per-step draft-source logging
  (`none|template|suffix_store|native_ngram|learned|mixed|unknown`, never
  counting a template as learned or a suffix-store hit). Missing/unconfirmed
  reset is recorded as `not_reset` with reset evidence, never assumed.
- **Prompt-file confinement:** prompt paths must be relative, contain no
  `..`, and resolve inside the study root without symlink escape; directories
  are created/chmodded only inside the resolved root; files are opened
  exclusively with `O_CREAT|O_EXCL|O_NOFOLLOW` at 0600; ancestors are never
  chmodded.
- **Privacy and telemetry hygiene:** divergence records are written with 0700
  directories and 0600 files; reports and handoff documents omit token IDs,
  prompts, responses, request hashes, keyed digests and low-entropy response
  fingerprints; handoff privacy scanning covers `.log` files as well as
  JSON/Markdown/text; exception/error text is scrubbed of credential-like
  material in runner, NemoChonk and bridge paths; non-finite telemetry is
  sanitized to null with `non_finite_metric` markers; failed reference-token
  evidence is retained.

## Quick start

Run from the worktree root with a private scratch directory:

```bash
export TMPDIR="$HOME/.local/share/halomesh/work/HALO-12/tmp"
mkdir -p "$TMPDIR"
export PYTHONPATH="work/halo-12:work/halo-12/tests"
python3 -m unittest discover -s work/halo-12/tests
python3 work/halo-12/scripts/static_checks.py
python3 work/halo-12/scripts/privacy_scan.py --mode package
python3 work/halo-12/scripts/qualify.py work/halo-12/qualification/dev-run \
  --schema-out work/halo-12/schema/divergence-record-v1.schema.json
```

Host requirement: full answer-key evaluation and self-test need a working
`bwrap` binary and verified isolation. On a bwrap-less host, production
evaluation returns `correct: None` with `unverified: True` (so studies record
`answer_key_match: null` rather than a false failure), bwrap-dependent unit
tests skip with an explicit reason, and `qualify.py` records
`answer_keys_selftest` as unavailable/skipped while still passing if all other
checks pass. On fedora with bwrap, all 210 unit tests pass with 0 skipped and
qualification is 14/14 PASS.

`synthetic-study` CLI example:

```bash
PYTHONPATH=work/halo-12 python3 -m matched_harness.cli synthetic-study \
  work/halo-12/qualification/demo --workload coding_merge_spans --pairs 5 --resamples 100
```

## NemoChonk adapter (PKT-03, fail-closed)

`matched_harness/nemochonk.py` implements the PKT-03 gateway contract:

- Gateway base URL from `HALOMESH_BIND` (default `127.0.0.1:8080`), model id
  from `HALOMESH_MODEL_ID` (default `halomesh-model`), optional API key from
  `HALOMESH_API_KEY` (never recorded or logged). Routes used: `/health`,
  `/ready`, `/v1/models`, `/v1/chat/completions`; Armor must report true.
  Health/ready/model checks run fresh on every request (never cached).
  Transport exceptions in readiness/chat calls are caught and scrubbed so
  secrets in exception text never enter artifacts or records.
- Observed evidence comes from `observed_env_provider` /
  `observed_controls_provider` or explicit gateway `/ready` / chat
  `observed_env` / `observed_controls` / `observed` fields. The adapter never
  copies requested max_new_tokens, sampling, selectors, revision or cache
  state as observed evidence; missing observation fails closed (binding errors
  and incomplete records).
- `build_nemochonk_identity(served_model, kv_pool_pages, tokenizer_hash_blake3=None)`
  emits the standardized `extras.identity` fields and split digests; runtime
  values such as `kv_pool_pages` are never guessed.
- Raw token IDs are accepted **only** from an explicit trace-sink /
  private-completion-receipt provider or explicit token-ID fields in a private
  response. Visible text is never used to infer IDs; missing prompt token IDs
  or unreported/mismatched `prompt_tokens_consumed` fail closed (never
  inferred); reference tokens are bounded to 63 bits and flagged when invalid;
  non-string `finish_reason` is mapped to `finish_reason_unmapped`. Failed
  reference evidence is retained in the failed record.
- Reset protocol reports `cleared`/`reset` only when an actual reset boundary
  is confirmed and recorded fresh-launch and reset receipts exist; otherwise
  it reports `not_reset` with `reset_protocol_unconfirmed`/missing receipt
  evidence. Failed health/ready requests never claim reset. Missing fresh
  launch/restoration/controller/reset receipts are recorded as missing
  evidence and cannot establish parity.
- No per-step instrumentation exists in this revision:
  `steps_instrumented: false`, `steps: null`, and missing evidence lists
  `step_logs`, `routing_fingerprint`, `state_hash`, `logits`, `draft_source`.
- Drafting-off baseline: both sides pin `drafting: off`, `spec_enabled: false`,
  `vision_enabled: false`, `prefix_cache: disabled`, `output_head:
  gguf_output.weight`; selectors differ only in `runtime`
  (`native_drafting_off` vs `reference_runtime`). Reference-runtime comparisons
  require explicit prompt token IDs, explicit `prompt_tokens_consumed` equal to
  the prompt length, and recorded `extras.reference` (`binary`, `revision`,
  `flags`).
- `run_smoke(request)` is smoke-only and fails closed: `smoke_complete`
  requires a native drafting-off greedy request (not a reference-only stub),
  a completed clean nonempty raw-bound completion with observed prompt
  token IDs and consumption, fresh gateway readiness, recorded raw-ID source,
  lifecycle/reset receipts confirmed, and no blocking missing evidence;
  `parity_verdict` is always `not_run`; `smoke_errors` lists failed criteria.

The dev suite and qualification use an injected fake transport (no network, no
hardware) as `host_fixture` records with `parity_verdict: not_run`; a real run
needs the installed gateway, trace-sink/receipt capture, fresh
launch/restoration/reset receipts, and a 64-hex matched-summary hash.

## Spellbreak controller bridge

`Matched20Bridge` converts archived `hm-matched-v2` summaries into degraded
`divergence-record/1` records: raw token IDs stay null, keyed first-divergence
results stay in `extras.controller_bridge`, and interface gaps are recorded
explicitly. The matched contract accepts only ordered width 1 `{ref, nospec}`
and width 4/8 `{ref, max8}` with complete matching greedy shapes; reversed
arms, repeated arms, non-greedy temperatures, unsupported widths/arms,
duplicate/missing lanes and prompt mismatches raise
`ControllerInterfaceGap`. Controller kinds are restricted to
`code|edit|reason|prose|mix` and budgets to `256|512|1024`; per-request kind
must be present, valid and equal across the summary and both arms
(`malformed_summary` / `unsupported_kind` / `lane_kind_mismatch`), and
workload/controller budget mismatches remain `budget_mismatch` while
unsupported budgets are `unsupported_budget`. Lanes are validated as exact
coverage of `0..width-1` and grouped under **one** invocation record (never
counted as independent matched attempts); one record/lane evidence is
preserved even for cancelling width-4 length divergences; unknown controls are
retained as `unrecorded`. The bridge docstring/capabilities label
`matched20-dev` archived/unfinished with the external controller review gate
explicitly open (not approved by PKT-02/PKT-08/PKT-17); the bridge never
launches hardware.

## Known limitations and contract assumptions

- Dev qualification pins prompt token IDs with the documented `dev-byte-v1`
  tokenizer. Before any hardware run the suite must be re-pinned with the
  authorized installed tokenizer (`pin_suite_with_tokenizer`).
- Synthetic dev fixtures (`synthetic: true`) are `host_fixture` records with
  null runtime pins and null parity fields; synthetic equality and synthetic
  probe results live only in extras. Non-synthetic `matched_pair` and
  `positive_temp_probe` records enforce the full frozen contract (binding
  evidence, observed env/controls, controller summary hash for matched pairs,
  NemoChonk identity strictness, diagnostic-only probes).
- Answer-key evaluation runs model-generated Python only inside verified
  `bwrap` isolation (`--unshare-all`, cleared env, read-only `/usr`, tmpfs
  `/tmp`, no `/home`, network blocked) with RLIMITs applied before execution
  and a direct `/proc/self/ns/net` parent-vs-child containment check; if
  verified isolation is unavailable it fails closed with `correct: None`,
  `unverified: True` and zero passed cases. Host requirement: a working
  `bwrap` binary and verified isolation are required for answer-key Python
  evaluation and its self-test. On a bwrap-less host, production evaluation
  stays fail-closed/unverified, bwrap-dependent unit tests skip with explicit
  `bwrap not installed` / isolation-unavailable reasons, and `qualify.py`
  records `answer_keys_selftest` as `unavailable`/`skipped` with that reason
  (overall qualification still passes when all other checks pass; real
  failures still fail). On fedora with bwrap, all 210 unit tests pass with
  zero skips and qualification is 14/14 PASS; bwrap-less simulation gives 202
  passed + 8 skipped / 0 failed and qualification PASS with
  `answer_keys_selftest` skipped.
- For matched-pair records whose raw token IDs are missing
  (`greedy_exact_match: null`), `result` is null, `length_divergence` or
  `finish_divergence` with null index/ordinal and incomplete parity;
  `identical`/`token_divergence` are rejected without token IDs. Missing-raw
  length divergence requires differing `tokens_committed` or controller-bridge
  lane divergence plus `termination_mismatch: true`; missing-raw finish
  divergence requires `termination_mismatch: true` plus an actual stop/count
  difference.
- P5 `prefill_cold` (131,072 / 262,144 / 409,600) and `tool_return_warm`
  workloads are schema/harness support only; they are not cleared hardware
  workloads and no P5 timing claim is made. Private prompt files are
  materialized and verified; host-fixture P5 studies report runtime dimensions
  missing/not_run and are excluded from runtime statistics.
- `hm-matched-v2` raw per-pair records for the archived 28/28 concurrent
  mismatches were not available; see `forensics/`.
