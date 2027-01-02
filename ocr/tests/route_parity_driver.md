# Reference-Token & Edit-Distance Parity Driver Design

Status: design only, with algorithm/manifest checks in
`control-plane/tests/ocr_parity.rs`. No live model, reference output, or measured
accuracy numbers have been produced; all fixture runs below are pending until the
paired native engine and golden references exist. No Python runtime is used at
runtime; the driver is in-process Rust (or links the C ABI directly on the dev host).

## 1. Inputs and immutable pins

- Recognition model: PaddleOCR-VL-1.8 `7ce6ff8e4aac449e61f6086641912161b09216ae`
  (exact native BF16 weights; never re-quantized or cast).
- Layout model: PP-DocLayoutV4_safetensors `129c3f7aa406953441d56d443ac6883733d69f24`
  (exact native F32; never cast to BF16).
- Tokenizer: pinned `tokenizer.json` SHA-256
  `c8a215a59183d0d0781adc33bacd3ce6162716f7fd568fb30234a74d69803a7d`.
- Prompt reference token IDs below are the D1-verified BPE sequences from that
  tokenizer (none are invented here). The single image placeholder ID expands at
  runtime to `V = grid_t * grid_h * grid_w / 4` repetitions of `<|IMAGE_PLACEHOLDER|>`
  (`100295`) with `grid_t = 1` for still images; the driver compares the unexpanded
  template IDs and separately asserts `V` from smart_resize (`factor = 28`,
  `min_pixels = 112896`, `max_pixels = 1003520`, spotting override `1605632`).

Prompt text tokens (unexpanded):

| task | prompt text | text tokens |
|---|---|---:|
| ocr | `OCR:` | 13 |
| table | `Table Recognition:` | 13 |
| formula | `Formula Recognition:` | 13 |
| chart | `Chart Recognition:` | 13 |
| spotting | `Spotting:` | 13 |
| seal | `Seal Recognition:` | 14 |

Reference prompt IDs (`[begin, User:, :, _, <IMAGE_START>, placeholder, <IMAGE_END>, ...]`):

- ocr: `[100273, 2969, 93963, 93919, 101305, 100295, 101306, 93972, 2497, 93963, 23, 92267, 93963, 23]`
- table: `[100273, 2969, 93963, 93919, 101305, 100295, 101306, 2567, 93514, 93963, 23, 92267, 93963, 23]`
- formula: `[100273, 2969, 93963, 93919, 101305, 100295, 101306, 59352, 93514, 93963, 23, 92267, 93963, 23]`
- chart: `[100273, 2969, 93963, 93919, 101305, 100295, 101306, 17720, 93514, 93963, 23, 92267, 93963, 23]`
- spotting: `[100273, 2969, 93963, 93919, 101305, 100295, 101306, 4844, 31422, 93963, 23, 92267, 93963, 23]`
- seal: `[100273, 2969, 93963, 93919, 101305, 100295, 101306, 1244, 286, 93514, 93963, 23, 92267, 93963, 23]`

OTSL structural tokens: `<ecel>=101308`, `<fcel>=101309`, `<xcel>=101310`,
`<lcel>=101311`, `<ucel>=101312`, `<nl>=101313`. `skip_special_tokens=false` for
`table` and `spotting`; greedy decoding (`T=0`); `use_cache=true` (override the
checkpoint's `use_cache=false` default); `max_new_tokens=512` default test case plus
`4096` boundary case.

## 2. Fixture layout (committed, immutable)

```text
ocr/tests/fixtures/parity/
  manifest.json
  <case-id>/
    source.png            # or .jpg, exact bytes, sha256 recorded
    layout_reference.json # golden F32 layout regions
    tokens_reference.json # golden prompt/generated token IDs
    text_reference.txt    # golden raw model text (OTSL for table)
    ground_truth.json     # human/benchmark ground truth, separate from golden
    metadata.json         # category, task, transform recipe, dims
```

`manifest.json` schema (validated by `validate_manifest` in `ocr_parity.rs`):

```json
{
  "schema": 1,
  "engine_pins": {"abi": 1, "rec": "7ce6ff8e...", "layout": "129c3f7a...", "tokenizer_sha256": "c8a215a5..."},
  "cases": [{
    "id": "dense-clean-001",
    "category": "dense_text|table|formula|chart|rotated_skewed",
    "task": "ocr|table|formula|chart|spotting|seal",
    "source": "dense-clean-001/source.png",
    "source_sha256": "<64 hex>",
    "width": 0, "height": 0,
    "rotation_deg": 0.0, "skew_deg": 0.0,
    "reference_present": false
  }]
}
```

Rules enforced before any run:

- All five categories must be present: `dense_text`, `table`, `formula`, `chart`,
  `rotated_skewed`. Empty/missing category or duplicate/empty case ID fails closed.
- `source_sha256` must be 64 hex characters and match the file; `source.png`/`.jpg`
  dims must match metadata and satisfy the route's pixel/aspect bounds.
- `table` category requires task `table`; `formula` requires `formula`.
- `rotated_skewed` cases cannot have both `rotation_deg == 0` and `skew_deg == 0`.
  Transform bins: rotations `0, ±5, ±10, ±15, ±30, 90, 180, 270` degrees; skew
  `±2, ±5` degrees. Images are generated once offline on the dev host with a recorded
  tool/version/recipe in `metadata.json`, then committed; the runtime driver never
  generates or mutates images and never invokes Python.
- `reference_present == false` marks pending golden outputs; the live parity gate
  refuses to run a pending case (`reference output is pending`) rather than inventing
  expectations.

## 3. Reference-token parity driver

Pure Rust driver (no Python runtime). It drives the engine through the C ABI or the
`OcrEngine` seam and writes a JSON evidence file; it never logs image bytes or raw
text.

### Phase A — prompt token parity

1. Build the exact template:
   `<|begin_of_sentence|>User: <|IMAGE_START|><V x <|IMAGE_PLACEHOLDER|>><|IMAGE_END|>{task_prompt}\nAssistant:\n`.
2. Tokenize with the pinned tokenizer; compare the unexpanded template ID vector
   exactly against the manifest table above (first mismatch reports
   `index/expected/actual`, e.g. `check_prompt_tokens`).
3. Assert non-image text token counts (13; 14 for seal), placeholder count == 1 at
   index 5, image start/end adjacent, and visual token count `V` from smart_resize.
4. Any token mismatch or placeholder/visual count mismatch fails the case.

### Phase B — F32 layout parity (parse cases)

1. Require the layout provider to be attached; a missing/failed layout is a hard
   fail (`HM_OCR_ERR_UNSUPPORTED`/`HM_OCR_ERR_LAYOUT` -> parse fails closed, no
   recognition-only fallback).
2. Compare region count, exact `reading_order` permutation, exact `class_id` (0..24),
   exact `suggested_task`, and `is_rectified`.
3. Compare `bbox_xyxy` and `quad_xy` elementwise: report `max_abs_diff`; gate is
   `max_abs_diff <= 1e-4` against the golden native F32 provider output (same
   contract as D1 G2), plus identical class/order permutation.
4. Record `score` absolute difference; gate requires it to be finite/in [0,1] (golden
   score parity reported, not used to hide order/class mismatches).

### Phase C — output token parity (all cases)

1. Run greedy `T=0`, `use_cache=true`, `max_new_tokens` as in metadata, and compare
   generated IDs token-for-token against `tokens_reference.json`:
   exact equality through EOS or max length; first mismatch reports index/expected/
   actual and all preceding IDs count. Zero mismatches is required.
2. For a fixed set of reference crops, also run the single-step `use_cache=false`
   check from D1 G2 and require identical next-token IDs to the cached pass.
3. Spotting: `<|LOC_...|>` IDs compared exactly; table: OTSL tokens
   `101308..101313` kept (`skip_special_tokens=false`).

### Phase D — edit-distance metrics (reported vs golden and vs ground truth)

Canonical text normalization (`canonical_text`): CRLF/CR -> LF; strip trailing ASCII
space/tab per line; preserve leading/internal spacing; inputs are NFC-normalized
UTF-8 (the Rust driver fails closed if a fixture is not NFC; no runtime Python
normalizer). All distances are Unicode scalar-value Levenshtein (`chars`, not
bytes). Definition: `CER = edits(ref,hyp) / max(1, ref_chars)`; empty ref with empty
hyp is 0.0, empty ref with nonempty hyp is 1.0. `WER` applies the same DP over
whitespace-split tokens (`split_whitespace`) with `max(1, ref_tokens)`.

- **dense_text:** `CER`, `WER`, exact-match flag; parity gate is 0 edits vs golden;
  benchmark CER/WER vs ground truth reported separately with raw counts.
- **table:** tokenize raw OTSL into structural events (`<ecel>`, `<fcel>`, `<xcel>`,
  `<lcel>`, `<ucel>`, `<nl>`) and cell text; check grid shape `(rows, cols)` exactly;
  structural edit distance over cell/row event shapes (text excluded, then cell text
  compared by CER per cell); parity gate: 0 structural edits and 0 cell edits vs
  golden. HTML conversion (`convert_otsl_to_html`) is checked by canonical HTML
  comparison only against the converted golden, never as a substitute for OTSL parity.
- **formula:** raw LaTeX scalar Levenshtein and exact match; parity gate 0 edits vs
  golden after canonical normalization; benchmark reports exact-match and CER vs
  ground truth without macro rewriting.
- **chart:** exact output token parity + strict structured comparison when the
  golden text is JSON (parse both, compare object keys, array order, strings/numbers
  exactly; parity has no numeric tolerance). Chart values against ground truth are
  reported as exact-match count and numeric relative error per field.
- **rotated_skewed:** same metrics per case plus layout Phase B checks; aggregate by
  rotation bin (`0, ±5, ±10, ±15, ±30, 90, 180, 270`) and skew bin (`0, ±2, ±5`);
  parity gate is 0 token/edits vs golden for every bin; gate fails if any required
  bin is missing or any case fails.

### Phase E — evidence output schema

`--evidence <path>` writes JSON (never committed as a result unless produced):

```json
{
  "status": "pending|measured",
  "engine": {"abi": 1, "rec_pin": "...", "layout_pin": "...", "tokenizer_sha256": "..."},
  "fixture_manifest_sha256": "...",
  "environment": {"cpu": true, "gpu": false, "npu": false},
  "cases": [{
    "id": "...", "category": "...",
    "prompt_token_mismatches": 0,
    "layout_order_match": true, "layout_max_abs_diff": 0.0,
    "output_token_mismatches": 0,
    "golden_edits": 0, "golden_cer": 0.0, "golden_wer": 0.0,
    "ground_truth_cer": null, "ground_truth_wer": null,
    "status": "pending"
  }],
  "aggregate": {"cases_total": 0, "cases_measured": 0}
}
```

Rules: missing fixtures, pending references, hash mismatches, tokenizer mismatch,
missing categories, or non-CPU execution fail the run; `null` metrics mean not
measured (never 0-filled). No live/reference numbers are generated by this design
document.

## 4. Current verification status

- `control-plane/tests/ocr_parity.rs` verifies the edit-distance/CER/WER math, OTSL
  structural parsing/shape, reference prompt token tables/mismatch reporting, and
  manifest category/metadata validation.
- Live engine parity, golden reference token files, and measured accuracy/latency
  results are **not run** in this checkout: the native OCR library/weights and golden
  fixtures are not present. These remain open gates for the integration host.
