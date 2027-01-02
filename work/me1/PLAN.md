# ME1 PLAN — four-track checkpoint coverage test (E01 portability lane)

Assignment: E1 critical. Work only in `work/me1`; core 10 only; one job; read-only
inputs P (cycle/public), M (cycle/e09/kernels/runtime/src/hm_ml5 + its tests),
e08, e10, e11, d65, V (review/reference-v8/kernels) plus the common briefs.
No network, no hardware, no services, no listeners, no installs, no Cargo/HIP,
no execution of upstream code, no model payloads, no disk search for models.
Deliverable: an executable, source-backed coverage test + REPORT.md + checksums.

## 1. Current full path and cost (what exists today)

Four candidate checkpoint tracks, each with a different container, a different
consumer, and a different amount of supplied evidence.

| track | container | declared artifacts | consumer source | supplied evidence |
|---|---|---|---|---|
| A DeepSeek stock | safetensors, 48 shards | 96,085 names, 510,286,023,000 B | v8 `runtime/src/loader.cpp` — reads a per-rank **HMIDX** binary + JSON manifest (sections text/mtp/vision/dfly/dspine2), not safetensors | index only (names + shard map + total); no headers, no hmidx, no manifest |
| A' drafters | safetensors, 4 (dfly2) / 2 (dspine2) shards | 2,392 / 2,456 names | v8 `dfly_table` / `dspine2_table` | index only |
| B Spellbreak | — | — | — | **none** |
| C native Mistral (ML5) | safetensors, 13 shards | 77,432 tensors, 258,257,436,246 B | E09 `hm_ml5_loader.{h,cpp}` stages 0–4 | params.json + 13 **header-only** captures (0 payload bytes) |
| D OBLITERATUS NemoChonk GGUF | GGUF v3, 6 text + 1 mmproj | 1,348 text tensors (506 BF16 / 770 F32 / 72 MXFP4), 277 mmproj | D65 `obl_gguf_manifest.hpp` (fail-closed parser + admission) | 7 **header-only** captures (file size == pinned data offset) |

Cost of the gap, in the only unit this lane may use (bytes/counts, never
speed): the two tracks that can actually be reconciled from supplied evidence
(C and D) stop before payload; the DeepSeek track stops before the loader's
own container exists; track B has no artifact at all.

## 2. Work this increment does

One executable test (`coverage_test.py`, stdlib only, one core) that, per
track, reconciles:

1. **expected shards** — declared by the track's own manifest/index/pin vs the
   shards actually supplied;
2. **declared tensors** — the published census vs the expected/pinned table,
   per shard where per-shard evidence exists;
3. **verified available stage** — which pipeline stage is actually proved by
   supplied evidence, and which stage the source itself refuses;
4. **bindable keys vs unsupported operators and limits** — the closed name
   grammar and the hard limits, each carrying a `file:line` citation;
5. **three fail cases** — missing shard, header-only, misclassified MTP — each
   executed as a mutation with a baseline, so the check is shown to discriminate;
6. **exact next dependency** to E integration, per track.

Track identity is asserted pairwise-distinct (container, architecture string,
name grammar, geometry, quantisation), and the two loaders' mutual refusals are
recorded as evidence (E09 rejects GGUF magic; v8 rejects non-hmidx input).

## 3. Assumptions and their status

| # | assumption | status | source |
|---|---|---|---|
| A1 | ML5 expected table is exactly `build_expected()` | READ | `hm_ml5_loader.cpp:290-625` |
| A2 | E09 header-only rule: file_size == data_base ⇒ `header_only`, `fetch` ⇒ `ST_ERR_STATE` | READ | `hm_ml5_loader.cpp:826-834,1283` |
| A3 | ML5 MTP block carries no wide-residual glue and no shortcut reader | READ | `hm_ml5_loader.cpp:495-500` |
| A4 | v8 manifest name gate is `resolve_layout`; unknown name ⇒ `HM_ENGINE_E_LOAD` | READ | `loader.cpp:425-676,917` |
| A5 | v8 `resolve_layout` does **not** bound-check the layer index | READ | `loader.cpp:520-527` (`atoi`, no range test) |
| A6 | v8 geometry constants equal the published ds-stock geometry | TO VERIFY | `runtime_internal.hpp:36-67` vs `public/ds-stock-config.json` |
| A7 | OBLITERATUS contract is `--no-mtp`; any mtp/nextn/blk.52 ident is rejected | READ | `obl_gguf_manifest.hpp:49-56,557-582` |
| A8 | supplied GGUF captures are header-only (file size == pinned data offset) | TO VERIFY | `obl_gguf_manifest.hpp:115-119` vs capture sizes |
| A9 | "Spellbreak" is a distinct track | **UNVERIFIABLE from inputs** | no supplied artifact names it |

Unproven items default to UNKNOWN, never to a silent pass.

## 4. Minimal disproof

- ML5: my derived expected table must reproduce all 77,432 published names with
  identical dtype/rank/shape; a single mismatch is a disproof of A1-as-read.
- DeepSeek: every published name must classify against the extracted v8
  grammar; an unexplained unbound name is a coverage gap, not a rounding error.
- GGUF: the parsed census must equal D65's pinned counts; the zero-splicing rule
  must fire on injected MTP idents and must not fire on the real captures.

## 5. Negative controls (must fail)

- ML5: treat `mtp_layers.*` as trunk layers ⇒ reconciliation must fail.
- ML5: declare `mtp.n_layers = 0` against the real headers ⇒ ERR_EXTRA.
- ML5: publish MTP wide-residual glue ⇒ ERR_EXTRA (source comment).
- GGUF: inject `blk.52.*` / `nextn` / `block_count=53` ⇒ zero-splicing reject.
- GGUF: relax the zero-splicing rule ⇒ the same injection passes, proving the
  rule is the discriminator.
- DeepSeek: rename `mtp.0.*` ⇒ `layers.40.*` ⇒ grammar accepts, layer bound
  rejects (the finding is that the manifest gate alone does not catch it).

## 6. Exactness

Counts, byte totals and name sets only. No timing, no tok/s, no prefill, no
TTFT, no concurrency, no GPU, no RDMA. No arithmetic claim about model output
is made or supported. No payload byte is read from any input.

## 7. Independent validation

Every rule is extracted from the assigned source text and carries a
`file:line`; the extracted grammars are validated against the real published
names (a grammar covering zero names would be an extraction bug, and the test
asserts non-trivial coverage). The test reads only headers/indexes/configs and
writes only inside `work/me1`.

## 8. Future isolated hardware protocol

None. This lane needs no hardware; the payload stage remains unavailable for
every track and no device step is proposed here.

## 9. Retention and fallback

`run.sh` reruns the whole test under the assigned core and limits and rewrites
`report.json`; `SHA256SUMS` covers every artifact. If a future loader
revision changes the expected table or the grammar, the reconciliation fails
loudly instead of degrading into a partial pass.

## 10. Blockers

Track B (Spellbreak) has no artifact in the supplied input set; it is reported
UNRESOLVED and fail-closed rather than merged into track A.
