# REPORT.md — D280: Join the existing stream reader to the independent observer

Assignment D280, critical D engineering, owner `work/d280` only, lock 4, core 4.
[Local workflow details omitted.]
network, services, credentials, target/hardware access, live client, raw traces, or
controller changes. Evidence level L1 source reading + L2 offline synthetic
byte/state simulation only. Nothing here is qualified, authorized, or a speed/parity
claim.

## 1. Result

`work/d280/d280_join.py` produces one synthetic source-bound **joined client
receipt** from the unmodified D267 H-shape SSE reader plus an optional D239
independent observer close and optional explicitly synthetic enrichment.

The joined receipt preserves:

- **completion** — client terminal state, finish reason/count, DONE/finish
  conditions, counts/errors, stream SHA-256, chunk/frame/keepalive/coalesced
  counts, partial trailing bytes, and independent observer eligibility;
- **receipt ordinal** — explicit 1-based `receipt_ordinal` (cold first = 1,
  cached followup = 2), bound into the D239 `attempt_id`/`controller_id` derivation
  and into the observer ledger close; observer open/close ledger `seq` ordinals are
  preserved separately;
- **local reasoning vs visible timing** — client-monotonic nanoseconds for first
  role/reasoning/content/visible/tool/finish/usage/DONE and an explicit
  `reasoning_visible_order` (`reasoning_first`, `visible_first`,
  `same_receipt_time`, `unknown`) that is preserved, never rewritten.

It keeps three absent-evidence classes separate at every level:

| Class | Client status | Recorded absence reasons | Necessary existing source field (refusal) |
|---|---|---|---|
| `rank_identity` | `ABSENT` | `no_rank_field_in_sse`, model echo, server-generated ID, rank-0-only callback with no rank | `Engine.cfg.rank` (V `runtime_internal.hpp:1576`; `HmTokenEvent` has no rank at H `ffi.rs:275`) |
| `physical_prefix` | `PARTIAL_SERVER_CLAIM_UNCACHED` / `_CACHED` / `ABSENT` | executed rows, physical restore rows, prompt digest, token count, ambiguous cached header | `BatchResult.cache_hit_tokens`, `PrefixAttach.matched_tokens`, `ActiveSeq.prefix_tokens` (H `ffi.rs:1140,982,2288`); no existing field carries executed/physical rows |
| `resumed_callback` | `ABSENT` | no callback ordinal/base/seq/step/engine time in SSE; `cached_tokens` is prefix metadata | `ActiveSeq.emitted_base`, `SeqTrack.emitted_base`, `HmTokenEvent.seq_id/step_id/index/flags/slot_index` (H `ffi.rs:1707,2282,3499,275`) |

The adapter invokes actual predicates read-only:

- **D239** `d239_adapter.evaluate_attempt` on the bounded local attempt directory
  and observer ledger, with expected arm/epoch/controller/attempt identities derived
  from the client receipt + receipt ordinal binding.
- **MD7 compatible predicate** `md7_compare.evaluate_receipt` (its observer gate)
  and `md7_compare.pins_agree(md7_compare.build_ctx())`. MD7's full entry predicate
  is not compatible with a single client receipt; the receipt records that refusal
  with the missing fields (`md4 sealed evidence.json`, per-stream `client_ticks`,
  `md6 per-rank decision records`).
- **D267** `sse_client_adapter.evaluate_sse_stream` and
  `evaluate_extra_recorder` remain unmodified and are called directly. A service or
  arbitrary observer string is never proof: the enrichment `observer_close` is
  overridden with the actual D239 predicate result before the D267 extra-recorder
  adapter is called.

## 2. Command and observed cost

```
cd <isolated checkout>
bash work/d280/run.sh
```

`run.sh` verifies `inputs.sha256` from `compare-v1`, then runs under
`flock -x .../cycle/limits/4 taskset -c 4`, `ulimit -c 0 -f 16384`,
`PYTHONDONTWRITEBYTECODE=1`, `TMPDIR=work/d280/out`.

Observed: exit 0, **51/51 checks passed**, wall 0.12 s, user 0.11 s, sys 0.01 s,
peak RSS 37,588 KiB, retained output 332 KiB (`out/joined_receipts.json` 331,849 B,
`out/summary.txt` 2,115 B; max single receipt 14,359 B). Generated observer fixture
tree was removed on success. One core, one job, no compiler, no network, no service,
no model.

## 3. Inputs and hashes

All named inputs were accessible at outset; nothing missing; no other workspace
opened or modified. `Q/d267`, `Q/d239`, `Q/md7`, `Q/md6`, `Q/d235`, `Q/d234`
manifests verified OK before work. `inputs.sha256` (19 entries) binds the read-only
inputs used, including `d267/sse_client_adapter.py`
(`55fc6203…b511a4`), `d239/d239_adapter.py` (`fc696db6…58fb3a`),
`md7/md7_compare.py` (`5aa93669…100107`), `H/src/{http,ffi,wire,prefix}.rs`,
`V/runtime/src/{engine.cpp,forward.cpp,runtime_internal.hpp}`, `events.md`, and
`pinned/md5d/manifest.sha256`. No pinned input was modified.

## 4. Expected vs observed (51/51 checks)

| Required case | Expected | Observed |
|---|---|---|
| Unmodified D267 baseline clean no-evidence stream | `COMPLETE`, `DENY_INSUFFICIENT_OBSERVABLE`, C12–C16 false | exact |
| Unmodified D267 health-only evidence | `DENY_SERVICE_HEALTH_ONLY` | exact |
| Joined no-evidence run (no observer, no enrichment) | deny; observer/enrichment not invoked; refusal names all 3 classes and fields | `DENY_NO_OBSERVER_CLOSE`, exact |
| Service/string observer + synthetic enrichment | deny; string not accepted | `DENY_NO_OBSERVER_CLOSE`, enrichment not eligible |
| Completion vs disconnection at same final byte | complete `\n\n` -> `COMPLETE`; cut to one `\n` (same last byte `\n`) -> `DISCONNECTED` + incomplete trailing reason | exact |
| Coalesced deltas in one byte chunk | `COMPLETE`; coalesced count >= 1; first reasoning/visible share time; reason recorded; text/counts preserved | exact |
| No text / reasoning-only | both `MISSING_VISIBLE`; only reasoning-only has `reasoning_only_cap` | exact |
| Legal zero counts (cached=0, reasoning=0) | `COMPLETE`, no count errors | exact |
| Zero completion / duplicate usage | `COUNT_ERROR`; `completion_tokens_zero` / `duplicate_usage` | exact |
| First cold/followup pair | cold ordinal 1 + cached followup ordinal 2 -> `ELIGIBLE_SYNTHETIC_PAIR_ONLY`, `cold_then_cached` | exact |
| Cold/followup reversal | reversed ordinals and/or reversed cold/cached geometry -> deny with precise reasons | exact |
| Visible-before-reasoning timing reversal | preserved as `visible_first`, not rewritten | exact |
| Output mismatch (enrichment vs SSE) | deny; `mismatch_content_text` + `enrichment_content_text_mismatch` | exact |
| Geometry mismatch / enrichment-vs-client mismatch | deny; `executed_rows_mismatch` / `enrichment_cold_geometry_prompt_tokens_mismatch` | exact |
| Missing rank / duplicate rank | deny; `missing_rank_1` / `duplicate_rank_0`; refusal names `Engine.cfg.rank` | exact |
| Observer open without close | deny; `observer:ledger: attempt has no terminal close` | exact |
| Observer binding mismatch (ordinal 1 observer used for ordinal 2) | deny; `binding_matches_evidence=false` | exact |
| Synthetic enriched valid cold case | `ELIGIBLE_SYNTHETIC_JOINED_ONLY`, claims synthetic-only, D239 + MD7 predicates eligible, enrichment all attested, client-only refusal retained | exact |
| Bounded evidence / no raw trace | no raw reasoning/content/SSE bytes in receipt; single receipt < 32 KiB | max 14,359 B; raw strings absent |
| Pair observer ledger | 4 records, 2 closes; close ordinals 1 and 3 | exact |

## 5. Negative and edge controls

- `completion_same_final_byte` and `disconnection_same_final_byte` share final
  byte value `\n`; only the complete `\n\n` frame boundary separates them.
- Coalesced deltas preserve exact text/counts and mark shared client receipt time.
- No-text and reasoning-only streams are denied separately.
- Legal zeros are accepted; zero completion and duplicate usage are rejected.
- Cold/followup order and geometry reversals are denied; timing order is preserved.
- Output, geometry, enrichment-vs-client, missing/duplicate rank, open-only observer,
  and ordinal-binding mismatches all deny with bounded reasons.
- A service string in `observer_close.receipt_id` never passes; only the D239 ledger
  predicate can set `closed=true`.

## 6. Gaps, uncertainty, and disposition

- L2 only: synthetic bytes, clocks, IDs, and observer records. No live client,
  service, network, engine, model, weights, tokenizer, or hardware was touched.
- `md7_compare.evaluate_receipt` and `pins_agree(build_ctx())` were invoked; MD7's
  full entry predicate was not invoked because it requires an md4 sealed attempt,
  paired scoring, and a three-rank cohort absent from a single client receipt. The
  refusal names those missing fields.
- `d239_observer_fixture` local attempt evidence remains the closed D239 schema;
  binding is via the client-receipt-derived `attempt_id`/`controller_id` and the
  observer close digest. No new key, signature, or cryptographic design is invented.
- Synthetic enrichment is not a production recorder; the receipt keeps
  `synthetic_only=true`, `authorized=false`, `qualified=false`.
- No raw traces are emitted; only hashes, counts, bounded statuses, and refusal
  reasons.

## 7. Integration and named next test for coordinator D

Artifacts in `work/d280`: `d280_join.py`, `test_d280.py`, `run.sh`,
`inputs.sha256`, `PLAN.md`, `REPORT.md`, `out/joined_receipts.json`,
`out/summary.txt`.

Coordinator D can import `d280_join.evaluate_joined_receipt` and
`evaluate_joined_pair`, or read `out/joined_receipts.json`. Named next test: run
the joined adapter on one authorized real client SSE capture plus one real
independent observer ledger close bound to the client receipt digest; require the
three absence/refusal classes and named existing source fields (`Engine.cfg.rank`,
`BatchResult.cache_hit_tokens` / `PrefixAttach.matched_tokens`,
`ActiveSeq.emitted_base` / `HmTokenEvent.seq_id, step_id, index`) to remain
explicit until real instrumentation exposes them. Do not promote this L2 synthetic
result to reference eligibility or speed/parity claims.

## 8. Checksums

```
e4ed1449ad67df59ad3135c191371b3de459b8434a4bfe16a3529f0ab13016ba  PLAN.md
04079c9fb8601dae562c39963645de82ac2a63d32b4b80229c1b4413dd08064e  d280_join.py
f264315ea1d71667337edafc2102ded761c4a0b06345b44b16f37d23a6501edf  test_d280.py
08bed72d90749d625f31657f42a181561bebd2e5645e552386e2c916cfed4c4a  run.sh
d703627f0f8c499d4e8c21af8f1b6f9ab9c4547a227c4952136f3184b7f75220  inputs.sha256
9bd4e481206293d359241221184d4a4b2e3bbbcb5c6287fb2ce8ff1d57f78013  out/joined_receipts.json
490b5550ed1abc792311a54d05e29613be577849ff2a8da182d0094309a37143  out/summary.txt
```
