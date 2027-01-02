# D222 PLAN — earliest comparable boundary + minimal capture delta

Lock 0 (`flock -x /tmp/hm-delivery-study.CoKUaGGX/review/cycle/limits/0 taskset -c 0`).
Inputs bound by sha256 in `out/inputs.sha256`: compare-v1/{events.md,wave-c.md,mf1,mf2,mf6c},
reference-v8/{kernels(V),control-plane(H)}, reference-wave8/{kernels(W),control-plane(G)},
pinned/f15 candidate + mf2/mf6 patches. No private traces, no raw prompts.

## Falsifier

- Claim 1 (existing traces): earliest verifiable difference in stock traces is the rank-0
  `HmTokenEvent`/`TokenSlot` token at the first differing generated ordinal (165 cold, 120
  cached), tagged by step/slot/stream `spec_telemetry` counts. Falsified if any existing
  v1/v2 frame carries a token/input/logit field that differs earlier.
- Claim 2 (delta is needed): no approved callback (`HmTokenEvent`, `TokenSlot`, `TracePayload`,
  `HmRuntimeParkedState`) or telemetry v1/v2 record carries the emitting row's input
  (history chain, token/pos/kind/mask), cache pages, prefix attach tuple, full sampler/EOS, or
  per-rank pick/logit identity. Falsified if one of them reconstructs all of those at ordinal i.
- Claim 3 (minimal delta): rank-0 reusing `inline_pick_batch`'s already-exchanged per-rank
  `(token, score_bits)` + row/prefix/cache/sampler/token binding locates the earliest differing
  boundary (same token hidden score drift; different cache same ranking) with zero wire growth.
  Tier B adds per-rank shard XOR (4 B/rank/pick) for non-top-logit drift. Falsified if a lower
  nibble drift at fixed top-1 token/score escapes Tier A and Tier B does not catch it.
- Claim 4 (caller equivalence): `run_decode_batch` and `run_mixed_batch` produce identical
  decision input/vector contract fields for the same ordinal; only layout (row_index, rows,
  nslots, step_id, source) differs. Falsified if any row token/offset/pos/mask differs.

## Fixture (bounded, real structs)

- 3 logical ranks, real vocab split 43094/43093/43093 (`split32_extents`), kPickBytes=6,
  128-token cache window pages (pages per ordinal folded), history chain 128-bit across
  prompt+committed (also tested at prior_len=409601 > ring 65536).
- Arms: A stock baseline, B drifts at ordinal h (same token, +1 ULP owner score),
  h2 (same top1s, one non-top logit +1 ULP), cache page swap at hc, token flip at 165/120.
- Callers: H decode slot layout vs H mixed slot layout (prefill chunk + decode slot 1),
  cached/resumed with emitted_base=40 so engine emitted vs relative ordinal checked.
- Negative controls: stock token-only observer → 165/120 only (misses h/h2/hc); Tier A →
  h + hc; Tier B → h2; rank missing/duplicate; truncated; EOS; sampler mismatch; mask/kind;
  prefix cut; static tie-break rank winner; same-arm repeat.

## Delta

New `decision_capture.hpp` + hooks: `TokenHistory` 128-bit chain; `inline_pick_batch` fills
`PickTrace`; `HeadProjection::prepare` stores per-row trace; both emit sites build one
`DecisionRecord` per emitted token; `step` frame carries v2 `decisions[]` (reuses existing
`HALOMESH_SPEC_TELEMETRY` fd; no new switch). Patch against f15+mf2+mf6.

## Outputs

`capture_delta.patch`, `src/`, `test/` (extract/bind/fixture/run.sh), `out/` (binding, frames,
verdicts, sizes, hashes), `REPORT.md`. Rollback = revert 6 hunks; no ABI/header/weights change.
