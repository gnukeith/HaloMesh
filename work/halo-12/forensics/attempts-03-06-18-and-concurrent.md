# HALO-12 forensics: attempts 03/06/18 and the archived 28/28 concurrent mismatches

Scope: primary logs only, verified by `scripts/verify_forensics.py` against the
source SHA-256 table in `forensics/evidence.json`. This report is privacy-safe:
it contains source-file SHA-256 digests, withheld visible-output fingerprints,
counts, timings, memory samples and hold frames, but no token IDs, prompts,
responses, request hashes or keyed digests. Divergence records themselves are
private 0600 evidence.

## 1. Sources and integrity

| Source | SHA-256 |
|---|---|
| observed-03.jsonl | 5b599ed0acb05c449030f822f728604b720eb3e5b79fe5e941032b2c1e1f6b91 |
| observed-04.jsonl | 28170330a8c9ecdee156456257c81831b0c04dcedeed416876d1a5039a7eb125 |
| observed-05.jsonl | b61b158e54dfc88aaee2f82bffe335565f5a881465bf691e2e0c7b79beacaa94 |
| observed-06.jsonl | 2744488220ce70eec47c0ee0989aaff671caf95bf7e5da24af4cea39a0025c2f |
| observed-18.jsonl | 32e95515b44ce0dce1229ace9cfa09b70fcb081fa0b21984b9ee6f8c37861c82 |
| ordinary-03.py | dcd7153444f823b6bd1bc23ef8c1a788aa5790a110622a8c651085f0b847937b |
| ordinary-06.py | 31e15fbb4130b81843932d8a03a2972b9b26913b7868046072a044a30f054bf0 |
| ordinary-12.py | e5c8d4817d2614dcbd05a454723c620cbcf3d0b9f71b327f81742af6fdc547dc |
| ordinary-13.py | 398d868519304f310b38b1813270d5cebf0f4295fd89a702137ed1f0ae472ce7 |
| ordinary-14.py | e71eb0ff0a0d05b9e3311081b570a32d4d5ec6b2ad3036e2b1a3cb74859f8a25 |
| delivery.json (archive) | 43f7bcccbaba05a731745096725989bd6809056f56b3f1e54586ed6f8fe8ac90 |
| delivery-r4.json (archive) | a71071c7e4d87a8561934e84a35b16c3fb4a46cc0d8923ad5fee5747a3c2ac4b |
| solo-pairs.json (archive) | 2df8c2f75e9c48efbb24480352d62c591fb6e06776fb6a2c8aec9559923d4700 |
| cycle1/records/launch-1820/REPORT.md | 0e01125a2fcec1fedca3218b58223eac3482e223b600cc5b3399fcdf296db6a0 |

All observed attempts share target revision prefix `afcf9059` and draft
revision prefix `d5ccbc3d`.

## 2. Attempt 03 (code, prompt 82 tokens, limit 512)

- Greedy completion: 360 tokens, 356 visible events, finish `stop`, cached 0,
  reasoning 0; withheld visible-output fingerprint `[withheld: low-entropy response fingerprint]`.
- Fact flags: Python syntax true, has function true, docstring true, 5
  assertions, ValueError true; `correct` null (not scored against the held-out
  key).
- Timing: first visible 342.340 ms, last visible 8400.626 ms, longest gap
  274.420 ms, p95 111.850 ms, p99 187.080 ms, done 8506.279 ms, eof
  8506.360 ms, 42.321 tok/s client rate.
- Memory status `ok`: rank 0 low 3,318,493,184 B (3,164.77 MiB), high
  3,418,537,984 B; rank 1 low 4,768,067,584 B; rank 2 low 4,927,168,512 B.
- Released with same units and 9 original mappings.
- Raw token IDs, prompt text and per-step logs were not retained in the
  observed log: the record is `parity_verdict: incomplete` with
  `raw_token_ids` and `step_logs` in `missing_evidence`.

## 3. Attempt 04/05/06 (same 82-token request; retries around attempt 03)

Attempts 03, 04 and 06 carry the same request identity (compared internally,
hash withheld). Attempt 05 never reached the start event.

- **Attempt 04:** started, no observation, released after ~9 s. Memory status
  `memory rank 0`; rank 0 low 3,275,800,576 B (3,124.00 MiB, below the
  3,136 MiB floor = 3,288,334,336 B), high 3,353,579,520 B. Hold
  `IncompleteRead` at ordinary-02.py 148/127/99 and client.py 77/712/753/616.
- **Attempt 05:** pre-send hold, no start event. Memory status `ok`, rank 0 low
  3,315,707,904 B (3,162.09 MiB, above the floor). Hold `TimeoutError` at
  ordinary-03.py 156/135/98 while waiting on memory qualification.
- **Attempt 06:** greedy completion: 264 tokens, 261 visible events, finish
  `stop`, cached 0, reasoning 0; withheld visible-output fingerprint
  `[withheld: low-entropy response fingerprint]`.
  Fact flags: Python syntax true, has function true, docstring true, 4
  assertions, ValueError true; `correct` null.
- Timing (06): first visible 338.129 ms, last visible 5790.817 ms, longest gap
  1060.920 ms, p95 114.406 ms, p99 298.442 ms, done 5912.039 ms, eof
  5912.111 ms, 44.654 tok/s.
- Memory (06): status `memory rank 0`; rank 0 low 3,282,857,984 B
  (3,130.83 MiB, below the 3,136 MiB floor), high 3,425,972,224 B. Hold
  `RuntimeError` at ordinary-04.py 163/155 and localio.py 158.
- **Finding:** the identical greedy request produced different lengths
  (360 vs 264) and different withheld visible-output fingerprints, while both outputs were structurally valid Python with a
  `coalesce_0` function, docstring and ValueError. Similar structure is not
  parity. Because raw token IDs and step logs are absent, the divergence
  record is incomplete (missing `raw_token_ids`, `step_logs`); the first
  divergent token cannot be isolated from visible text. `ordinary-06.py` was
  modified after attempt 06 and no longer contains the 82-token code prompt;
  `observed-06.jsonl` is authoritative. Attempt 06 also failed post-run
  memory qualification (3,130.83 MiB < 3,136 MiB).

## 4. Attempt 18 and the repeated wrong 2-token reasoning answer

- **Attempt 18** (reason, prompt 62 tokens, limit 16): completion 2 tokens in
  1 visible event, finish `stop`, cached 0, reasoning 0; withheld visible-output fingerprint
  `[withheld: low-entropy response fingerprint]`.
  `exact_format_and_value` false, `correct` null. First visible = last visible =
  362.339 ms, done 499.140 ms, eof 499.213 ms, 4.006 tok/s. Memory status `ok`,
  rank 0 low 3,311,271,936 B (3,157.88 MiB); released same units, 9 mappings.
- **Attempts 08 and 11** (reason, prompt 69 tokens, limit 16) both returned 2
  tokens with finish `stop` and the SAME withheld visible-output fingerprint
  `[withheld: low-entropy response fingerprint]` as
  attempt 18. Two different reasoning prompts therefore produced the same
  wrong 2-token answer; the response fingerprint and recovery details are
  withheld from shareable outputs. Because raw token IDs and step logs are absent, these records are
  incomplete and no first divergent token is isolated.
- **Attempt 15** (reason, prompt 71 tokens, limit 16) returned 16 tokens with
  finish `length` (budget truncation), withheld visible fingerprint
  `[withheld: low-entropy response fingerprint]`,
  `exact_format_and_value` false.
- **Attempt 17:** pre-send hold, no start event; memory status `ok`, rank 0 low
  3,303,047,168 B; hold `TimeoutError` at ordinary-09.py 172/149/104.

## 5. The archived 28/28 concurrent mismatches

The raw per-pair records for the 28/28 concurrent mismatches were **not
found** in the inspected `cycle1/records` summaries; only aggregate archive
summaries and `launch-1820/REPORT.md` are available. What those records state:

- `delivery.json`: 36 files, 26 traces, 779 traced requests, 742 matched, 37
  unmatched, 686 stream rows (all length-terminated), 564 reasoning-only
  length rows, 420 chunk mismatches, 10 ambiguous slots, 36 unmatched
  eight-token responses; 147 cases across `concurrent` (51), `prose_steady`
  (48) and `edit_steady` (48) at 2/4/8 streams (49 each); 96 comparisons
  (48 `prose_steady` + 48 `edit_steady`), all with non-null first differences.
- `delivery-r4.json`: exploratory; 486 same-size comparisons, 485 with
  changed text, 1 with all-null first differences, 30 with changed
  completion-incomplete flags; pair exclusions 234 `different_model_or_mode`.
  Scope caveat: model/mode/graph settings are labels; weights, build,
  execution shape and actual sampling path are unverified; chunk gaps are not
  token timings.
- `solo-pairs.json`: 4 archived paired comparisons; `build_attested: false`,
  `distribution_verified: false`. Prose and repeat-edit matched in all four;
  cold first differences 165 and 163; warm-sample first differences 3 and 48;
  cached-followup first difference 120 in the one pair that diverged; all
  sides length-limited; reasoning-only visible false on most sides.
- `launch-1820/REPORT.md`: the fixed-projection-row-grouping development build
  passed 14 kernel, 3 transport and 10 runtime tests; ISA audit reported
  1,050 wave32 kernels; it is "a candidate for diagnosing the 28 greedy
  mismatches"; "No live attribution or approval follows from these tests."

### Attribution status (separate observation, hypothesis and witness)

- **Measured (archive):** the counts above and the absence of raw per-pair
  records for the 28 mismatches in the inspected summaries.
- **Hypothesis (Rias, HALO-7/HALO-13):** row-count kernel-selection arithmetic
  boundaries at 1/2, 16/17, 32/33, 48/64/65 can change FP accumulation order;
  collectives/RDMA were ruled out as the explanation for the 28/28 pattern.
  The harness therefore carries a separate `verify_row_count_diagnostic`
  study kind (pairs (1,2), (16,17), (32,33), (48,65), (4,8)) and classifies
  boundary crossings with routing/state otherwise equal as `arithmetic`.
- **Witness context (HALO-16, host model, not GPU-observed):** baseline m=1
  GEMV row0 vs baseline small_gemm row0 differ by 1 ULP at 2^24 (XOR 1), and a
  random census differs in ~70% of sequences (1,080/1,528). This supports the
  arithmetic class as plausible, not a live attribution of the archived 28.
- **Withdrawn claim:** HALO-11 withdrew the `min(rejected,128)` journal
  rollback clobber claim after a 180/180 host symbolic check (restore correct
  up to V=513). The harness does not classify `verify_count > 128` plus a
  rejection as `state_restoration`; only a recorded state-hash mismatch at the
  step boundary supports `state_restoration`. Residual unproven risks to
  record when present: prefix-capture copy inside speculative rows
  (`forward.cpp:946-953`) and kept-page stale groups when a reader layer
  precedes its kv source.

## 6. Draft history, reset and options provenance

- Lucy (HALO-8/HALO-11) found the gateway-shared scope-keyed suffix store
  (`ffi.rs:2647-2712`) is fed by previously emitted tokens; `cached 0` does not
  prove equal draft history. Attempts 03/06 lack raw token IDs and step logs,
  so their draft sources cannot be reconstructed; the harness requires
  per-step `draft_source` (`none|template|suffix_store|native_ngram|learned|mixed`),
  `suffix_store_hits`, explicit suffix-store/template-history reset between
  sides and runs, and a recorded scope key. It never assumes
  speculation-on == learned-only and never counts a template as learned or as
  a suffix-store hit.
- Installed options provenance: `HIP_GRAPHS=0` is explicit in `options.json`;
  `CP_GRAPH` is omitted and treated as 0 (`ordinary-14.py:141`);
  `SPEC_ENABLED=1`, `SPEC_MAX_ACTIVE=3`, `SPEC_MULTI_K=4`,
  `DSPINE2_MIN_CUM_PROB=0.30`, no `DSPINE2_K`.

## 7. What the harness records for these attempts

Attempts 03/06/18 and 08/11/15 are represented as degraded/incomplete
evidence: no token IDs or prompts are inferred from visible text; `tokens`
stay null, `greedy_exact_match` stays null, `first_divergent_index` stays
null, `parity_verdict` is `incomplete`, and `missing_evidence` includes
`raw_token_ids`, `step_logs`, `routing_fingerprint`, `state_hash` and
`logits`. The archived `hm-matched-v2` summaries are converted by
`controller_bridge.py` with raw token IDs null and every interface gap
recorded explicitly; keyed comparison results stay in extras and never become
raw token indices.
