# D44 offline replay checker revision (D48)

Inputs verified: `d44-replay.patch` = `837ef1de...b89872`, `J58-review.md` = `dd289a97...eb1cd`. No raw logs used.

Files: `replay_gate.py` (revised), `test_replay_gate.py` (59 tests), `SHA256SUMS`.

## What changed (minimum schema additions)

- **Expected contract is external**: `verify_evidence(doc, expected)`; CLI takes `evidence.json expected.json`. Expected keys: `kind`, `intended_differences`, `min_repeats`, `repeats`, `vocab_size`, `prompts` (`prompt_id/history_id/prompt_token_ids`). Recipe, exact repeat count, vocab bound, prompt inventory/order are checked independently of the document's self-declaration.
- **Tokenizer vocab bound (F1)**: tokenizer requires `vocab_size`; prompts/completions/traces/history tokens must be `< vocab_size`; logprob vectors must cover exactly `0..vocab_size-1` (`token_out_of_vocab`, `invalid_logprob_support`).
- **Committed step spans + draft limits (F2/F11)**: each step has `committed_start/end` (half-open); spans must partition `completion_token_ids`; each step commits `1 + accepted` (first/target token included, accepted drafts added; final span equals response length). `drafts <= backend.effective.spec_max_drafts` when spec is on (`spec_draft_limit_exceeded`, `committed_span_mismatch`).
- **Shape checks (F3)**: repeat signatures include batch membership/order/row, paths, `drafts`, committed span. Cross-run compare uses only shape-relevant effective keys (`spec_mode`, `spec_max_drafts`, `mixed_batch`, `suffix_max_k`, `batch_spec_adaptive`, `scheduler`), so intended `hip_graphs`/build/`tier1_fusions` changes do not disable it.
- **Coincident witnesses (F4)**: concurrent witness requires complete full batch; concurrent spec witness additionally requires spec active on every row. Per-(prompt,repeat) spec coverage is enforced and reported in sanitized `spec_coverage` by prompt ordinal; `measured` adds `*_concurrent_spec_witness_steps` and `solo_verified`.
- **Solo scope + lifetimes (F5)**: `stream_count=1` rejects overlapping request step ranges (`solo_request_overlap`); `solo_verified` true only for clean non-overlapping stream-1 evidence, false for `(2,2)` (limitation states scope).
- **Repeat anchor (F6)**: deterministic repeat comparison anchors at the first available complete repeat (skipping missing repeat 0); later repeats still fail on divergence while missing evidence stays in `missing_evidence`.
- **Compact histories/offsets/work (F8)**: logprobs store `history_token_ids` once (prompt+completion, validated), each position has `prefix_offset == len(prompt)+i` and compact ordered `logprobs` vector; vectors accumulate into one `array('d')`. Work counts history once + vector elements (cap 8,000,000; `evidence_too_large`). 8 x 409,600 prompt at 1/2 positions PASS ~linear JSON growth; out-of-cap returns INVALID.
- **Numeric strictness (F9)**: JSON floats parsed via `Decimal` guard (underflow/overflow/large precision loss -> `number_unrepresentable` / `non_finite_number`); big ints rejected without `OverflowError`; penalties domain `[-2,2]` (`sampling_invalid`); exact float compare after normalisation.
- **Sampled scope + per-row rollback**: sampled `termination_check` compares paired `finish_reason` and length (`paired_termination_mismatch`); `completion_check` reports `unassessed` with null counts; conditional note separates conditional/completion/termination. Batch conflict compares execution paths (excluding `spec_rollback`) and drafts, while accepted/rejected/rollback/span stay per-row.

## Verification (CPU one core)

`PYTHONDONTWRITEBYTECODE=1 taskset -c 0 python3 -B -m unittest -v test_replay_gate.py`

- 59/59 OK in ~1.8s: all adapted original strict tests + red regressions F1-F11 + 111-case single-record mutation sweep (deterministic + sampled).
- Large case: 8 histories x 409,600 prompt, 1 and 2 positions PASS; JSON delta < 100 KB; 1M-prompt work-cap case returns INVALID `evidence_too_large` <15s.
- Sanitized CLI/redaction tests pass (no raw IDs/tokens/digests in output).

## Limitations

Offline comparator only; sampled conditional agreement is finite recorded conditionals (no distribution claim); sampled completion token identity is reported unassessed; solo equivalence only when `measured.solo_verified`; explicit caps (`MAX_EVIDENCE_BYTES` 64 MiB, `MAX_TOKENS` 1M, `MAX_STEPS` 200k, `MAX_LOGPROB_WORK` 8M) return INVALID/INCONCLUSIVE rather than skip. `(2,2)` establishes same-shape concurrent equivalence only.
