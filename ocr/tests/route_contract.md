# Native CPU OCR Route Contract (Pod 11 DeepSeek)

Status: contract implemented in Rust (`control-plane/src/ocr.rs`) and tested against a
CPU-only synthetic engine and a mock of the paired C ABI. No live OCR engine, model
weights, or hardware results are claimed here.

## 1. HTTP surface

Both routes require `Authorization: Bearer <API key>` verified by the existing
`KeyStore`, plus `KeyStore::dispatch_gate` before body parsing and again at admission,
purge, and delivery. Revoked/deleted keys fail `401 authentication_error` before any
queue or engine access.

- `POST /v1/ocr/parse` — page layout + recognition (requires native F32 layout provider)
- `POST /v1/ocr/crop` — single crop recognition (native BF16 recognizer)

`Content-Type` must be `application/json` (parameters after `;` allowed).

### Request JSON (strict, unknown fields rejected)

```json
{
  "model": "configured-model-id",
  "task": "ocr|table|formula|chart|spotting|seal",
  "image_base64": "<standard padded base64 of PNG or JPEG>",
  "max_new_tokens": 512
}
```

- `model` is optional; when present it must equal the configured model identity
  exactly (1..128 printable ASCII, no request-derived model hashing).
- `task` defaults to `ocr`. Task prompt strings match the pinned chat template:
  `OCR:`, `Table Recognition:`, `Formula Recognition:`, `Chart Recognition:`,
  `Spotting:`, `Seal Recognition:`.
- `max_new_tokens` defaults to the configured default (512); must be in
  `1..=configured max_new_tokens` (4096 default).
- Only PNG and JPEG are accepted. Dimensions are parsed from PNG `IHDR` / JPEG SOF
  headers before decode; zero dimensions, `width/height > max_dimension`, total pixels
  `> max_source_pixels`, or `max(width,height) >= min * max_aspect_ratio_exclusive`
  (default 200, so ratio must be strictly `< 200`) are rejected before the engine
  sees bytes. The engine must still reject incomplete/corrupt images and enforce the
  same pixel/aspect bounds during decode.

### Response JSON

Parse:

```json
{
  "object": "ocr.parse",
  "model": "configured-model-id",
  "task": "ocr",
  "page": {"width": 16, "height": 16},
  "engine": {
    "execution": "cpu",
    "layout_precision": "f32",
    "recognition_precision": "bf16",
    "native_weights": true
  },
  "regions": [{
    "reading_order": 0,
    "class_id": 0,
    "suggested_task": "ocr",
    "score": 0.95,
    "bbox_xyxy": [0.0, 0.0, 29.0, 10.0],
    "quad_xy": [0.0, 0.0, 29.0, 0.0, 29.0, 10.0, 0.0, 10.0],
    "is_rectified": true,
    "text": "...",
    "token_ids": [13, 14]
  }],
  "markdown": "region-0 text\n\nregion-1 text",
  "usage": {"input_tokens": 5, "visual_tokens": 2, "output_tokens": 4}
}
```

Regions are sorted by `reading_order`; duplicate `reading_order`, `class_id > 24`,
non-finite/negative geometry, non-finite/out-of-range score, oversized text regions,
non-finite token counts, or inconsistent usage/token counts reject the result
(`500`) and scrub it.

Crop:

```json
{
  "object": "ocr.crop",
  "model": "configured-model-id",
  "task": "ocr",
  "engine": {
    "execution": "cpu",
    "layout_precision": "f32",
    "recognition_precision": "bf16",
    "native_weights": true
  },
  "text": "...",
  "token_ids": [21, 22],
  "usage": {"input_tokens": 3, "visual_tokens": 1, "output_tokens": 2}
}
```

### Status mapping (fail-closed)

| Condition | HTTP |
|---|---:|
| Missing/invalid/revoked/undeliverable key | 401 |
| Malformed JSON, unknown field, bad model/task/tokens, malformed image, pixel/dimension/aspect bound | 400 |
| Body larger than `min(AppConfig.max_body_bytes, OcrLimits.max_body_bytes)` or image larger than `max_image_bytes` | 413 |
| Non-JSON content type | 415 |
| Per-owner or global in-flight quota exceeded | 429 |
| No service configured; engine unavailable; execution != CPU; layout != F32; recognition != BF16; non-native weights; purge unsupported; model mismatch; page parse without F32 layout provider; service latched after purge failure; engine `IO/WEIGHTS/MODEL/OOM/BUSY` | 503 |
| Request deadline exceeded or engine timeout/cancel | 504 |
| Engine `INVALID`, unsupported crop task, output validation failure, engine `NUMERIC/PURGE` or unknown nonzero status, panic/join failure | 400/500 (fail closed) |

Error bodies use `{"error":{"message","type","code"}}` with no image text, engine
paths, or internal details.

## 2. Bounds, isolation, and scheduling

Default `OcrLimits` (all configurable, validated at construction):

- `max_body_bytes = 12 MiB`, `max_image_bytes = 8 MiB`
- `max_source_pixels = 40_000_000`, `max_dimension = 16_384`, aspect `< 200`
- `default_max_new_tokens = 512`, `max_new_tokens = 4096`
- `max_regions = 1024`, `max_output_bytes = 2 MiB`, `max_total_output_tokens = 16_384`
- `max_workers = 1`, `max_owner_running = 1`, `max_owner_in_flight = 4`,
  `max_global_in_flight = 32`
- `request_timeout = 120 s`

`max_body_bytes` is enforced by both a router `DefaultBodyLimit` and a streaming read
that stops before appending over the cap; on overflow the partial buffer is scrubbed.

- Owner identity is the authenticated `auth.user_id`; `owner_id` must be nonzero.
- Requests are queued per owner with round-robin owner service and a hard
  `max_owner_running` cap; one owner cannot occupy every worker.
- Identical in-flight `(owner, scope, model, route, task, image, max_tokens)` requests
  from the same owner coalesce onto one engine call (singleflight). Different owners
  never coalesce even with byte-identical images, and results are never cached after
  completion.
- `ocr_scope_hash(owner, model, tokenizer_fingerprint)` is SHA-256 over length-prefixed
  fields, truncated to 64 bits and remapped `0 -> 1`; flight digests are length-prefixed
  SHA-256 domain-separated hashes including owner and scope.

## 3. Engine seam and paired C ABI

`control-plane/src/ocr.rs` defines:

- `OcrEngine` trait: synchronous `capabilities`, `parse_page`, `recognize_crop`,
  `purge_owner`. Engines poll `OcrCall::cancel`/`deadline`, never panic/unwind across
  the seam, and return owned buffers that Rust wraps in scrubbed types.
- `OcrCapabilities { available, model, execution, layout_precision,
  recognition_precision, native_weights, purge_supported, layout_attached, tasks }`.
  Only CPU + F32 layout + BF16 recognizer + native weights + purge support + exact
  model match is routable. `layout_attached == false` makes `/v1/ocr/parse` fail
  closed with 503; it never falls back to crop recognition.
- `NativeOcrEngine` matching `wave17/ocr-abi/halomesh_ocr.h` ABI v1:
  `pub mod abi` carries exact `#[repr(C)]` structs/constants/function signatures;
  `NativeOcrSymbols` resolves every symbol via `dlopen`/`dlsym`; `NativeOcrEngine::open`
  validates ABI version, vtable shape, model info (`total_tensors > 0`,
  `bf16_tensors == preserved_tensors == total_tensors`, non-zero architecture fields),
  and config flags before use.

### C ABI mapping requirements for the Neon library

- `hm_ocr_abi_version()` must return `1`; `hm_ocr_open` must set and validate
  `abi_version`/`struct_size` for `hm_ocr_config_t` and any attached
  `hm_ocr_layout_vtable_t`.
- `hm_ocr_validate_model` and `hm_ocr_model_info` must report all native BF16
  recognition tensors preserved (`preserved_tensors == total_tensors == bf16_tensors`,
  zero discarded). Rust rejects otherwise.
- `hm_ocr_parse_page` must return `HM_OCR_ERR_UNSUPPORTED` when no layout provider is
  attached and `HM_OCR_ERR_LAYOUT` on any layout failure. Rust maps both to
  `OcrEngineError::LayoutUnavailable` -> HTTP 503 for page requests only (never falls
  back). `hm_ocr_recognize_crops` is not called as a substitute.
- Every nonzero `hm_ocr_status_t` (negative or positive) is an error. Rust maps:
  `TIMEOUT/CANCELLED -> 504`, `INVALID/UNSUPPORTED(crop) -> 400`,
  `LAYOUT/UNSUPPORTED(page) -> 503`, `IO/WEIGHTS/MODEL/OOM/BUSY -> 503`,
  `NUMERIC/PURGE/unknown -> 500`, `PURGE -> 500` (latches service broken).
- `owner_id` is `u64::from(auth.user_id)`; zero is rejected on Rust and C sides.
- `hm_ocr_recognize_crops`/`hm_ocr_parse_page` receive one `hm_ocr_crop_input_t` with
  `struct_size = 56`, `format = HM_OCR_PIXFMT_ENCODED`, `width = height = 0` for encoded
  input, `max_pixels_override = HM_OCR_SPOTTING_MAX_PIXELS` only for `spotting`,
  otherwise 0, and `timeout_ms` derived from the job deadline.
- Results: `hm_ocr_result_count` must match requested crop count (crop: exactly 1;
  page: number of layout regions). Per-index text must be valid UTF-8; token IDs must
  be nonnegative; `hm_ocr_crop_stats_t.status` must be 0 and `generated_tokens` must
  equal the copied token count; page usage sums per-region `prompt_tokens`,
  `visual_tokens`, `generated_tokens`. Results are always freed by Rust on success and
  failure paths.
- `hm_ocr_purge_owner` must cancel/drain all in-flight calls for the owner, call the
  layout provider's `purge_owner` when attached, scrub all owner state, and return 0
  only after completion. Rust calls it before waiting for worker counters to drain and
  then validates the purge; any error or invalid acknowledgement latches the service
  broken and returns HTTP 500 from admin revoke/delete while retaining scopes.

## 4. Revocation, lease, and scrub paths (A4 SEC-1..8 parity)

- **SEC-1 / SEC-2:** model identity is fixed config (request model must equal it);
  scopes are recorded per owner without a silent 64-entry drop; revocation bumps the
  owner epoch, rejects admission while revoking, drains queued jobs back to waiters
  with `401`, cancels active calls, calls the engine purge barrier, waits for active
  worker slices to leave, and only then clears scopes. `admin_delete_key` (last key)
  and `admin_revoke_key` call the same OCR purge helper `purge_ocr_owner`; both return
  HTTP 500 if OCR purge fails.
- **SEC-3:** every engine/purge status is checked for nonzero; nonzero purge returns
  500 and latches `broken` so all OCR routes fail closed until restart.
- **SEC-4 / scrub:** HTTP bodies, decoded image bytes, output text, region text,
  markdown, and token IDs use volatile zeroing + compiler fence on drop; queued
  cancelled inputs are scrubbed before purge ack; timed-out and errored jobs scrub
  inputs/outputs; success paths scrub internal buffers after response serialization.
  `OcrStatsSnapshot.live_secret_bytes` is observable and must return to 0.
- **SEC-5 / SEC-6:** per-owner running/in-flight quotas prevent one owner from
  consuming all workers or maintaining a shared global victim cache; all required
  capability flags (including purge) must be present or the route fails closed.
- **SEC-7:** scope hash remaps 0 -> 1 and length-prefixes every hash field; flight
  digests are domain-separated and include owner + scope.
- **SEC-8:** same-owner identical concurrent requests coalesce; revoke barrier is:
  (1) bump epoch + mark revoking under state lock, (2) remove/scrub queued jobs and
  cancel active flags, (3) call engine owner purge which cancels/drains C-side work,
  (4) wait for Rust worker counters, (5) validate ack and clear/retain scopes.
  Results revoked or stale after purge are discarded and scrubbed (handlers also
  re-check epoch/gate before serialization).

## 5. Registration patch and limitations

- Owned files: `control-plane/src/ocr.rs`, `control-plane/tests/ocr*.rs`,
  `ocr/tests/route*`.
- Separate registration patch adds `pub mod ocr;` (`control-plane/src/lib.rs`) and,
  in `control-plane/src/http.rs`: `AppConfig.ocr: Option<Arc<OcrService>>` (default
  `None` -> routes present and failing closed 503), router merge, and
  `purge_ocr_owner` hooks in `admin_delete_key` / `admin_revoke_key`. It does not
  touch vision, armor, or audio code. `main.rs` should construct
  `NativeOcrEngine::open(...)` and set `config.ocr = Some(Arc::new(OcrService::new(
  keys, model, tokenizer_fingerprint, limits, engine)?))` when OCR is configured;
  leaving it `None` is fail-closed.
- Limitation: the live Neon shared library/model files are not present in this
  checkout, so the C adapter is tested against a mock C ABI implementing the header;
  no real model/page parity or latency is claimed. A context/event loop hazard: the
  response bytes are handed to axum after internal buffers are scrubbed; the HTTP
  response copy itself is owned by the caller and cannot be zeroed after transmission.
  In-flight HTTP delivery concurrent with purge is bounded by the handler delivery
  re-check but a response already serialized just before revoke is outside the
  server's control.
